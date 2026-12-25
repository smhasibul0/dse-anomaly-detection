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
from src.evaluate import evaluate, regime_mask  # noqa: E402
from src.garch import std_t_threshold  # noqa: E402
from src.lstm_ae import score, train_ae  # noqa: E402
from src.market import load_returns, prepare  # noqa: E402
from src.seeds import set_seed  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
set_seed(cfg["seed"])
ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default=cfg["data"]["ticker"], help="Yahoo Finance symbol, e.g. ^FTSE")
ap.add_argument("--bundled", action="store_true",
                help="use the S&P 500 copy bundled with arch (reproduces the thesis numbers)")
args = ap.parse_args()
D = {**cfg["detector"], "hidden": 8, "max_epochs": 100}   # size used for the untuned runs in thesis Sections 4.3 and 4.4

# 1. Data, volatility model and injected test block ---------------------
ret, split, source = load_returns(args.ticker, cfg, args.bundled)
# The bundled S&P 500 run (the thesis preliminary results) writes to reports/ae_pipeline_check/;
# a run on downloaded data writes to reports/ae_pipeline_check/<TICKER>/.
OUT = ROOT / "reports" / "ae_pipeline_check"
if source != "offline_fallback":
    OUT = OUT / args.ticker.strip("^")
OUT.mkdir(parents=True, exist_ok=True)

m = prepare(args.ticker, ret, split, source, cfg, inject_seed=cfg["seed"] + cfg["injection"]["seed_offset"])
vol_name, events = m.vol_name, m.events
events.to_csv(OUT / "injected_events.csv", index=False)
print(f"[data] source={source} n={len(ret)}  volatility model={vol_name}")
print(f"[inject] {len(events)} events, {int(m.label.sum())} anomalous days of {int(m.mask('test').sum())} test days")

w = D["window"]
test_days = m.windows("raw", "test", w)[1]
y = m.label.reindex(test_days).to_numpy()
volatile = regime_mask(m, test_days, cfg["regimes"]["volatile_quantile"])
results, regimes, scores_seed0 = [], [], {}


def record(pred, method, seed):
    row, reg = evaluate(pred, y, volatile, method=method, seed=seed)
    results.append(row)
    regimes.extend(reg)


# 2. Statistical baselines (no training, fixed cut-offs) -----------------
tp = cfg["labels_first_look"]["tail_prob"]
record(np.abs(m.inputs_inj["raw"].reindex(test_days).to_numpy()) > stats.norm.ppf(1 - tp / 2),
       "raw z-score rule", None)
record(np.abs(m.inputs_inj["std"].reindex(test_days).to_numpy()) > std_t_threshold(m.nu, tp),
       f"{vol_name} residual rule", None)

# 3. Isolation forest and the two autoencoders, five seeds ---------------
q = D["threshold_quantile"]
if_tr = m.windows("raw", "train", w)[0][..., 0]
if_va = m.windows("raw", "val", w)[0][..., 0]
if_te = m.windows("raw", "test", w, injected=True)[0][..., 0]
log_rows = []
for seed in D["model_seeds"]:
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(if_tr)
    tau = np.quantile(-iso.score_samples(if_va), q)
    record(-iso.score_samples(if_te) > tau, "isolation forest (raw)", seed)

    for key in ("raw", "std"):
        t0 = time.time()
        xtr, xva = m.windows(key, "train", w)[0], m.windows(key, "val", w)[0]
        xte = m.windows(key, "test", w, injected=True)[0]
        model, log = train_ae(xtr, xva, seed, D["hidden"], D["layers"], D["lr"], D["batch"],
                              D["max_epochs"], D["patience"])
        s_val, s_test = score(model, xva), score(model, xte)
        tau = np.quantile(s_val, q)
        method = f"LSTM-AE ({key})"
        record(s_test > tau, method, seed)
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
r_te = m.ret_inj.reindex(test_days)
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
