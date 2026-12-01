"""Detector pipeline check on a global index with injected anomalies.

Trains the LSTM autoencoder on raw returns and on GARCH-standardized residuals with the
same architecture, data and seeds, adds the baselines, and scores everything on a test
block with injected anomalies (thesis Sections 3.7.3 to 3.11).

This is a check that the pipeline runs end to end and behaves sensibly. It is not a thesis
result: the source data, window length and network size are not final, and the labelling
rules for the DSE are not yet fixed.

Usage (from the repo root):  python scripts/02_ae_pipeline_check.py
Writes to reports/ae_pipeline_check/.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_prices, log_returns, split_by_date  # noqa: E402
from src.garch import diagnostics, fit_on_train, refilter, select_on_validation, std_t_threshold  # noqa: E402
from src.inject import inject  # noqa: E402
from src.lstm_ae import score, train_ae  # noqa: E402
from src.metrics import all_scores, runs  # noqa: E402
from src.seeds import set_seed  # noqa: E402
from src.windows import windows_ending_in  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
set_seed(cfg["seed"])
ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default=cfg["data"]["ticker"], help="Yahoo Finance symbol, e.g. ^FTSE")
ap.add_argument("--bundled", action="store_true",
                help="use the S&P 500 copy bundled with arch (reproduces the thesis numbers)")
args = ap.parse_args()
D, g = cfg["detector"], cfg["garch"]

# 1. Data and volatility model (same as scripts/01_first_garch.py) -------
d = cfg["data"]
prices, source = load_prices(args.ticker, d["start"], d["end"], d["allow_offline_fallback"], args.bundled)
# The bundled S&P 500 run (the thesis preliminary results) writes to reports/ae_pipeline_check/;
# a run on downloaded data writes to reports/ae_pipeline_check/<TICKER>/.
OUT = ROOT / "reports" / "ae_pipeline_check"
if source != "offline_fallback":
    OUT = OUT / args.ticker.strip("^")
OUT.mkdir(parents=True, exist_ok=True)
ret = log_returns(prices, g["returns_scale"])
sp = cfg["splits"][source]
split = split_by_date(ret, sp["train_end"], sp["val_end"])
is_train, is_val, is_test = split == "train", split == "val", split == "test"

fits, diag_rows = {}, []
for name in g["models"]:
    tr, full = fit_on_train(ret, is_train, name, g["mean"], g["dist"])
    fits[name] = (tr, full)
    for blk in ["train", "val", "test"]:
        diag_rows.append({"model": name, "block": blk,
                          **diagnostics(full.std_resid[split == blk], g["diag_lags"])})
diag = pd.DataFrame(diag_rows).set_index(["model", "block"])
vol_name, _ = select_on_validation(diag, g["select_alpha"])
tr, full = fits[vol_name]
sigma_clean = full.conditional_volatility
mu = float(tr.params["mu"])
print(f"[data] source={source} n={len(ret)}  volatility model={vol_name}")

# 2. Inject anomalies into the test block --------------------------------
inj_cfg = cfg["injection"]
ret_inj, label, events = inject(ret, sigma_clean, is_test, inj_cfg, cfg["seed"] + inj_cfg["seed_offset"])
full_inj = refilter(ret_inj, tr, vol_name, g["mean"], g["dist"])
events.to_csv(OUT / "injected_events.csv", index=False)
print(f"[inject] {len(events)} events, {int(label.sum())} anomalous days of {int(is_test.sum())} test days")

# 3. Inputs: identical except for standardization ------------------------
m_tr, s_tr = ret[is_train].mean(), ret[is_train].std()
inputs = {
    # clean series for train/val windows, injected series for test windows
    "raw": ((ret - m_tr) / s_tr, (ret_inj - m_tr) / s_tr),
    "std": (full.std_resid, full_inj.std_resid),
}
w = D["window"]
test_days = windows_ending_in(ret, w, is_test)[1]
y = label.reindex(test_days).to_numpy()

# Regimes from the clean conditional volatility, cut-off from the training block
cut = float(sigma_clean[is_train].quantile(cfg["regimes"]["volatile_quantile"]))
volatile = (sigma_clean.reindex(test_days) > cut).to_numpy()


def regime_rows(pred, method, seed):
    rows = []
    for reg, m in (("calm", ~volatile), ("volatile", volatile)):
        normal = m & ~y
        ev_in = [i for i, (a, b) in enumerate(runs(y)) if m[a]]
        hit = sum(pred[a:b + 1].any() for i, (a, b) in enumerate(runs(y)) if i in ev_in)
        rows.append({"method": method, "seed": seed, "regime": reg, "days": int(m.sum()),
                     "false_alarm_rate": pred[normal].mean() if normal.any() else np.nan,
                     "events": len(ev_in), "event_recall": hit / len(ev_in) if ev_in else np.nan})
    return rows


results, regimes, scores_seed0 = [], [], {}

# 4. Statistical baselines (no training, fixed cut-offs) -----------------
tp = cfg["labels_first_look"]["tail_prob"]
z_raw_inj = inputs["raw"][1].reindex(test_days).to_numpy()
pred = np.abs(z_raw_inj) > stats.norm.ppf(1 - tp / 2)
results.append({"method": "raw z-score rule", "seed": None, **all_scores(pred, y)})
regimes += regime_rows(pred, "raw z-score rule", None)

thr = std_t_threshold(float(tr.params["nu"]), tp)
pred = np.abs(full_inj.std_resid.reindex(test_days).to_numpy()) > thr
results.append({"method": f"{vol_name} residual rule", "seed": None, **all_scores(pred, y)})
regimes += regime_rows(pred, f"{vol_name} residual rule", None)

# 5. Isolation forest and the two autoencoders, five seeds ---------------
q = D["threshold_quantile"]
x_raw_clean, x_raw_inj = inputs["raw"]
if_tr = windows_ending_in(x_raw_clean, w, is_train)[0][..., 0]
if_va = windows_ending_in(x_raw_clean, w, is_val)[0][..., 0]
if_te = windows_ending_in(x_raw_inj, w, is_test)[0][..., 0]
log_rows = []
for seed in D["model_seeds"]:
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(if_tr)
    tau = np.quantile(-iso.score_samples(if_va), q)
    pred = -iso.score_samples(if_te) > tau
    results.append({"method": "isolation forest (raw)", "seed": seed, **all_scores(pred, y)})
    regimes += regime_rows(pred, "isolation forest (raw)", seed)

    for key, (clean, injected) in inputs.items():
        t0 = time.time()
        xtr = windows_ending_in(clean, w, is_train)[0]
        xva = windows_ending_in(clean, w, is_val)[0]
        xte = windows_ending_in(injected, w, is_test)[0]
        model, log = train_ae(xtr, xva, seed, D["hidden"], D["layers"], D["lr"], D["batch"],
                              D["max_epochs"], D["patience"])
        s_val, s_test = score(model, xva), score(model, xte)
        tau = np.quantile(s_val, q)
        pred = s_test > tau
        method = f"LSTM-AE ({key})"
        results.append({"method": method, "seed": seed, **all_scores(pred, y)})
        regimes += regime_rows(pred, method, seed)
        best = min(log, key=lambda r: r[2])
        log_rows.append({"method": method, "seed": seed, "epochs": len(log), "best_epoch": best[0],
                         "val_loss": best[2], "seconds": round(time.time() - t0, 1)})
        if seed == D["model_seeds"][0]:
            scores_seed0[key] = (s_test, tau)
        print(f"[{method} seed {seed}] epochs={len(log)} event_f1={results[-1]['event_f1']:.3f} "
              f"f1_pa={results[-1]['f1_pa']:.3f} ({time.time() - t0:.0f}s)")

# 6. Tables ---------------------------------------------------------------
res = pd.DataFrame(results)
res.to_csv(OUT / "results_per_seed.csv", index=False)
pd.DataFrame(log_rows).to_csv(OUT / "training_log.csv", index=False)
cols = ["event_f1", "event_precision", "event_recall", "point_f1", "f1_pa", "pa_k_auc", "flags"]
summary = res.groupby("method", sort=False)[cols].agg(["mean", "std"])
summary.to_csv(OUT / "summary.csv")
reg = pd.DataFrame(regimes).groupby(["method", "regime"], sort=False)[
    ["days", "events", "false_alarm_rate", "event_recall"]].mean()
reg.to_csv(OUT / "regimes.csv")

pd.set_option("display.width", 200, "display.precision", 3)
print("\n[summary] mean and std over seeds\n", summary)
print("\n[regimes] mean over seeds\n", reg)

# Per-type recall for seed 0 (which kinds of anomaly each autoencoder finds)
rows = []
for key, (s_test, tau) in scores_seed0.items():
    pred = pd.Series(s_test > tau, index=test_days)
    for e in events.itertuples():
        rows.append({"input": key, "type": e.type, "hit": bool(pred.loc[e.start:e.end].any())})
per_type = pd.DataFrame(rows).groupby(["input", "type"]).hit.mean().unstack()
per_type.to_csv(OUT / "recall_by_type_seed0.csv")
print("\n[seed 0] event recall by anomaly type\n", per_type)

# 7. Figure (seed 0) ------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
r_te = ret_inj.reindex(test_days)
ax[0].plot(r_te, lw=0.6, color="#333")
for a in ax:
    for e in events.itertuples():
        a.axvspan(e.start - pd.Timedelta(days=1), e.end + pd.Timedelta(days=1), color="#f4c7b8", zorder=0)
ax[0].set_ylabel("log return (%)")
ax[0].set_title(f"Test block with {len(events)} injected anomalies (shaded)")
for a, key, title in ((ax[1], "raw", "raw returns"), (ax[2], "std", f"{vol_name}-standardized residuals")):
    s_test, tau = scores_seed0[key]
    a.plot(test_days, s_test, lw=0.6, color="#1f5fa8")
    a.axhline(tau, ls="--", lw=0.8, color="#c0392b")
    a.plot(test_days[s_test > tau], s_test[s_test > tau], "o", ms=3, color="#c0392b")
    a.set_yscale("log")
    a.set_ylabel("score")
    a.set_title(f"LSTM-AE on {title}, seed 0: reconstruction error and threshold")
fig.tight_layout()
fig.savefig(OUT / "ae_pipeline_check.png", dpi=130)
print(f"\n[done] outputs in {OUT.relative_to(ROOT)}")
