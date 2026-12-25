"""Transfer from global indices to a target market (thesis Section 3.9).

For each input (raw returns and GARCH-standardized residuals) and each model seed:
  source    train one autoencoder on the pooled training windows of the source indices,
            early-stopped on their pooled validation windows
  zero-shot apply it to the target unchanged
  fine-tuned continue training it on the target training block, early-stopped on the
            target validation block
  target-only train the same network from scratch on the target
Every target model gets its threshold from the target validation block and is scored on
the target test block with injected anomalies. Each market gets its own volatility model,
fitted on its own training block; GARCH parameters are never transferred.

Also reports how far apart source and target inputs are (Kolmogorov-Smirnov and
Wasserstein distances between the pooled source and target training inputs), which shows
whether standardization makes markets look more alike.

Usage (from the repo root):
    python scripts/03_transfer.py --target ^NSEI                  # sources from config.yaml
    python scripts/03_transfer.py --target ^NSEI --sources ^GSPC ^FTSE
    python scripts/03_transfer.py --target DSE                    # after splits.dse is set
    python scripts/03_transfer.py --bundled-source --simulated-target   # offline code check
Writes to reports/transfer/<TARGET>/.
"""
import argparse
import copy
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import evaluate, regime_mask  # noqa: E402
from src.garch import std_t_threshold  # noqa: E402
from src.lstm_ae import score, train_ae  # noqa: E402
from src.market import load_dsex, load_returns, prepare, simulated_target  # noqa: E402
from src.seeds import set_seed  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
set_seed(cfg["seed"])
D, T = cfg["detector"], cfg["transfer"]
ap = argparse.ArgumentParser()
ap.add_argument("--sources", nargs="*", default=cfg["data"]["global_indices"])
ap.add_argument("--target", default=cfg["data"]["fallback_index"],
                help="Yahoo Finance symbol, or DSE for DSEX from scripts/fetch_dse.py")
ap.add_argument("--bundled-source", action="store_true",
                help="use only the S&P 500 copy bundled with arch as the source (no download)")
ap.add_argument("--simulated-target", action="store_true",
                help="use a simulated target series (code check only, not a result)")
ap.add_argument("--seeds", nargs="*", type=int, default=D["model_seeds"])
ap.add_argument("--hidden", type=int, default=D["hidden"], help="8 reproduces the untuned run in thesis Section 4.4")
args = ap.parse_args()
D = {**D, "hidden": args.hidden}

# 1. Markets ---------------------------------------------------------------
sources = []
for t in (["^GSPC"] if args.bundled_source else args.sources):
    ret, split, src = load_returns(t, cfg, bundled=args.bundled_source)
    sources.append(prepare(t, ret, split, src, cfg))
    print(f"[source] {t}: {src}, {len(ret)} days, volatility model {sources[-1].vol_name}")

if args.simulated_target:
    tname, (ret, split, src) = "SIMULATED", simulated_target(cfg)
elif args.target.upper() == "DSE":
    tname, (ret, split, src) = "DSEX", load_dsex(cfg)
else:
    tname, (ret, split, src) = args.target, load_returns(args.target, cfg)
tgt = prepare(tname, ret, split, src, cfg, inject_seed=cfg["seed"] + cfg["injection"]["seed_offset"])
print(f"[target] {tname}: {src}, {len(ret)} days, volatility model {tgt.vol_name}, "
      f"{len(tgt.events)} injected events")

OUT = ROOT / "reports" / "transfer" / tname.strip("^")
OUT.mkdir(parents=True, exist_ok=True)
tgt.events.to_csv(OUT / "injected_events.csv", index=False)
pd.DataFrame([{"market": m.name, "role": "source", "data": m.source, "days": len(m.ret),
               "first": m.ret.index[0].date(), "last": m.ret.index[-1].date(), "vol_model": m.vol_name}
              for m in sources] +
             [{"market": tgt.name, "role": "target", "data": tgt.source, "days": len(tgt.ret),
               "first": tgt.ret.index[0].date(), "last": tgt.ret.index[-1].date(), "vol_model": tgt.vol_name}]
             ).to_csv(OUT / "markets.csv", index=False)

# 2. How alike are source and target inputs? -------------------------------
w = D["window"]
shift = []
for key in ("raw", "std"):
    src_x = np.concatenate([m.inputs[key][m.mask("train")].to_numpy() for m in sources])
    tgt_x = tgt.inputs[key][tgt.mask("train")].to_numpy()
    shift.append({"input": key, "ks": stats.ks_2samp(src_x, tgt_x).statistic,
                  "wasserstein": stats.wasserstein_distance(src_x, tgt_x),
                  "kurtosis_source": stats.kurtosis(src_x), "kurtosis_target": stats.kurtosis(tgt_x)})
shift = pd.DataFrame(shift)
shift.to_csv(OUT / "input_shift.csv", index=False)
print("\n[shift] source vs target training inputs\n", shift.round(3).to_string(index=False))

# 3. Target evaluation set ---------------------------------------------------
test_days = tgt.windows("raw", "test", w)[1]
y = tgt.label.reindex(test_days).to_numpy()
volatile = regime_mask(tgt, test_days, cfg["regimes"]["volatile_quantile"])
q = D["threshold_quantile"]
results, regimes, log_rows = [], [], []


def record(pred, setting, inp, seed):
    row, reg = evaluate(pred, y, volatile, setting=setting, input=inp, seed=seed)
    results.append(row)
    regimes.extend(reg)


tp = cfg["labels_first_look"]["tail_prob"]
record(np.abs(tgt.inputs_inj["raw"].reindex(test_days).to_numpy()) > stats.norm.ppf(1 - tp / 2),
       "threshold rule", "raw", None)
record(np.abs(tgt.inputs_inj["std"].reindex(test_days).to_numpy()) > std_t_threshold(tgt.nu, tp),
       "threshold rule", "std", None)

# Magnitude score: x_t^2 with the autoencoders' validation-quantile threshold. This is what an
# autoencoder that reconstructs nothing would do (thesis Section 3.8.1).
for key in ("raw", "std"):
    mag_va = tgt.windows(key, "val", w)[0][:, -1, 0] ** 2
    mag_te = tgt.windows(key, "test", w, injected=True)[0][:, -1, 0] ** 2
    record(mag_te > np.quantile(mag_va, q), "magnitude", key, None)


def fit(xtr, xva, seed, model=None, fine_tune=False):
    lr, epochs, patience = ((T["fine_tune_lr"], T["fine_tune_max_epochs"], T["fine_tune_patience"])
                            if fine_tune else (D["lr"], D["max_epochs"], D["patience"]))
    return train_ae(xtr, xva, seed, D["hidden"], D["layers"], lr, D["batch"], epochs, patience, model=model)


def run_target(model, key, setting, seed, log):
    xva = tgt.windows(key, "val", w)[0]
    xte = tgt.windows(key, "test", w, injected=True)[0]
    tau = np.quantile(score(model, xva), q)
    record(score(model, xte) > tau, setting, key, seed)
    best = min(log, key=lambda r: r[2])
    log_rows.append({"setting": setting, "input": key, "seed": seed, "epochs": len(log),
                     "best_epoch": best[0], "val_loss": best[2]})


# 4. Source, zero-shot, fine-tuned and target-only models -------------------
for seed in args.seeds:
    for key in ("raw", "std"):
        t0 = time.time()
        # pooled source windows: windows are cut per market, so none spans two markets
        s_tr = np.concatenate([m.windows(key, "train", w)[0] for m in sources])
        s_va = np.concatenate([m.windows(key, "val", w)[0] for m in sources])
        t_tr, t_va = tgt.windows(key, "train", w)[0], tgt.windows(key, "val", w)[0]

        src_model, src_log = fit(s_tr, s_va, seed)
        run_target(src_model, key, "zero-shot", seed, src_log)
        ft_model, ft_log = fit(t_tr, t_va, seed, model=copy.deepcopy(src_model), fine_tune=True)
        run_target(ft_model, key, "fine-tuned", seed, ft_log)
        own_model, own_log = fit(t_tr, t_va, seed)
        run_target(own_model, key, "target-only", seed, own_log)
        last = {r["setting"]: r["event_f1"] for r in results[-3:]}
        print(f"[seed {seed} {key}] event F1 zero-shot {last['zero-shot']:.3f}  fine-tuned "
              f"{last['fine-tuned']:.3f}  target-only {last['target-only']:.3f}  ({time.time() - t0:.0f}s)")

# 5. Tables and figure ------------------------------------------------------
res = pd.DataFrame(results)
res.to_csv(OUT / "results_per_seed.csv", index=False)
pd.DataFrame(log_rows).to_csv(OUT / "training_log.csv", index=False)
cols = ["event_f1", "event_precision", "event_recall", "point_f1", "f1_pa", "pa_k_auc", "flags"]
summary = res.groupby(["setting", "input"], sort=False)[cols].agg(["mean", "std"])
summary.to_csv(OUT / "summary.csv")
reg = pd.DataFrame(regimes).groupby(["setting", "input", "regime"], sort=False)[
    ["days", "events", "false_alarm_rate", "event_recall"]].mean()
reg.to_csv(OUT / "regimes.csv")
pd.set_option("display.width", 200, "display.precision", 3)
print("\n[summary] mean and std over seeds\n", summary)
print("\n[regimes] mean over seeds\n", reg)

order = ["threshold rule", "magnitude", "zero-shot", "fine-tuned", "target-only"]
mean = res.groupby(["setting", "input"]).event_f1.mean().unstack().reindex(order)
sd = res.groupby(["setting", "input"]).event_f1.std().unstack().reindex(order).fillna(0)
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(order))
for i, (key, label, color) in enumerate((("raw", "raw returns", "#9aa5b1"),
                                         ("std", f"standardized ({tgt.vol_name} on target)", "#1f5fa8"))):
    ax.bar(x + (i - 0.5) * 0.38, mean[key], 0.38, yerr=sd[key], capsize=3, label=label, color=color)
ax.set_xticks(x, order)
ax.set_ylabel("event-based F1 (mean over seeds)")
ax.set_title(f"Transfer to {tname} from {', '.join(m.name for m in sources)}")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "transfer.png", dpi=130)
print(f"\n[done] outputs in {OUT.relative_to(ROOT)}")
