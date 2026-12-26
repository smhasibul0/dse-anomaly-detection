"""Transfer from global indices to a target market (thesis Section 3.9).

For each input (raw returns and GARCH-standardized residuals, each also with trading volume as a
second input) and each model seed:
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

The magnitude score, a linear autoencoder and an isolation forest are scored on the same windows. Inputs with volume
are run only if the target and at least one source have volume (scripts/fetch_global.py); a source
with too many missing volume days is left out of them.

For the DSE every score is given twice, on all test days and without the days under BSEC floor
prices (regimes.dse_floor_price in config.yaml), and floor-price days are a third regime next to
calm and volatile. Training and thresholds are the same in both: only the scoring changes.

Every detector is also run on the clean test series and scored against real labels: statistical
labels for any target and, for the DSE, known market events. Events caught are compared with what
the same flags would catch by chance (src/evaluate.py, against_chance). The DSE test block is
locked until known_events.final is true in config.yaml, that is, until the team accepts the event list.

Usage (from the repo root):
    python scripts/03_transfer.py --target ^NSEI                  # sources from config.yaml
    python scripts/03_transfer.py --target ^NSEI --sources ^GSPC ^FTSE
    python scripts/03_transfer.py --target DSE                    # after splits.dse is set
    python scripts/03_transfer.py --bundled-source --simulated-target   # offline code check
    python scripts/03_transfer.py --bundled-source --simulated-target --simulated-dse   # and the DSE-only scores
Writes to reports/transfer/<TARGET>/, including the flagged days of every detector (flags.csv), and the daily
scores to data/interim/ (not in git), so that no later question needs a second run on the test block.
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
from src.baselines import LinearAE, forest_score, magnitude_errors, on_scale  # noqa: E402
from src.data import load_volume  # noqa: E402
from src.evaluate import evaluate, period_mask, real_label_rows, regime_mask, restrict  # noqa: E402
from src.garch import std_t_threshold  # noqa: E402
from src.labels import real_labels  # noqa: E402
from src.lstm_ae import last_day_errors, train_ae  # noqa: E402
from src.market import load_dsex, load_dsex_volume, load_returns, prepare, simulated_target  # noqa: E402
from src.metrics import all_scores, event_f1  # noqa: E402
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
ap.add_argument("--simulated-dse", action="store_true",
                help="score the simulated target with the DSE floor-price periods and known events (code check only)")
ap.add_argument("--seeds", nargs="*", type=int, default=D["model_seeds"])
ap.add_argument("--hidden", type=int, default=D["hidden"], help="the untuned run in thesis Section 4.4 used 8 and at most 100 epochs")
args = ap.parse_args()
D = {**D, "hidden": args.hidden}
if args.target.upper() == "DSE" and not args.simulated_target and not cfg["known_events"]["final"]:
    sys.exit("The DSE test block is locked: the team has not yet accepted the known-event list. Set known_events.final to "
             "true in config.yaml only after that (docs/labeling_rules.md).")

# 1. Markets ---------------------------------------------------------------
def yahoo_volume(ticker, ret):
    """Volume of an index, or None if it cannot be had or has too many missing days."""
    if args.bundled_source:
        import arch.data.sp500

        v = arch.data.sp500.load()["Volume"].astype(float)
    else:
        try:
            v = load_volume(ticker, cfg["data"]["start"], cfg["data"]["end"], cfg["volume"]["yahoo_max_ratio"])
        except Exception as exc:
            print(f"[volume] {ticker}: not available ({exc})")
            return None
    v = v.reindex(ret.index.union(v.index[v.index < ret.index[0]]))
    missing = float((~(v.reindex(ret.index) > 0)).mean())
    if missing > cfg["volume"]["max_missing"]:
        print(f"[volume] {ticker}: {missing:.1%} of days without volume, not used with two inputs")
        return None
    return v


sources = []
for t in (["^GSPC"] if args.bundled_source else args.sources):
    ret, split, src = load_returns(t, cfg, bundled=args.bundled_source)
    sources.append(prepare(t, ret, split, src, cfg, volume=yahoo_volume(t, ret)))
    print(f"[source] {t}: {src}, {len(ret)} days, volatility model {sources[-1].vol_name}")

if args.simulated_target:
    tname, (ret, split, src) = "SIMULATED", simulated_target(cfg)
    e = np.random.default_rng(8).normal(0, 0.2, len(ret))            # log volume, persistent
    volume = pd.Series(np.exp(15 + pd.Series(e).ewm(alpha=0.2).mean().to_numpy() * 5), index=ret.index)
elif args.target.upper() == "DSE":
    tname, (ret, split, src) = "DSEX", load_dsex(cfg)
    volume = load_dsex_volume()
else:
    tname, (ret, split, src) = args.target, load_returns(args.target, cfg)
    volume = yahoo_volume(args.target, ret)
tgt = prepare(tname, ret, split, src, cfg, inject_seed=cfg["seed"] + cfg["injection"]["seed_offset"],
              volume=volume)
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

KEYS = [k for k in ("raw", "std", "raw+vol", "std+vol") if k in tgt.inputs and any(k in m.inputs for m in sources)]
src_of = {k: [m for m in sources if k in m.inputs] for k in KEYS}
for k in KEYS:
    print(f"[input] {k}: sources {', '.join(m.name for m in src_of[k])}")

# 2. How alike are source and target inputs? -------------------------------
w = D["window"]
shift = []
for key, col in (("raw", None), ("std", None), ("std+vol", "volume")):
    if key not in KEYS:
        continue
    pull = lambda m: (m.inputs[key] if col is None else m.inputs[key][col])[m.mask("train")].dropna().to_numpy()
    src_x, tgt_x = np.concatenate([pull(m) for m in src_of[key]]), pull(tgt)
    shift.append({"input": col or key, "ks": stats.ks_2samp(src_x, tgt_x).statistic,
                  "wasserstein": stats.wasserstein_distance(src_x, tgt_x),
                  "kurtosis_source": stats.kurtosis(src_x), "kurtosis_target": stats.kurtosis(tgt_x)})
shift = pd.DataFrame(shift)
shift.to_csv(OUT / "input_shift.csv", index=False)
print("\n[shift] source vs target training inputs\n", shift.round(3).to_string(index=False))

# 3. Target evaluation set ---------------------------------------------------
test_days = tgt.windows("raw", "test", w)[1]
if any(len(tgt.windows(k, "test", w)[1]) != len(test_days) for k in KEYS):
    sys.exit("the target has test days without volume: the inputs would be scored on different days")
y = tgt.label.reindex(test_days).to_numpy()
volatile = regime_mask(tgt, test_days, cfg["regimes"]["volatile_quantile"])
is_dse = tgt.source == "dse" or (args.simulated_target and args.simulated_dse)
floor = period_mask(test_days, cfg["regimes"]["dse_floor_price"] if is_dse else [])
tp = cfg["labels_first_look"]["tail_prob"]
labels = real_labels(tgt, test_days, tp, known_events=is_dse)
real = []
q = D["threshold_quantile"]
results, regimes, log_rows, halves, no_floor = [], [], [], [], []
moved = pd.Series(False, index=tgt.ret.index)       # days of events that also raise volume
if "with_volume" in tgt.events:
    for e in tgt.events[tgt.events.with_volume].itertuples():
        moved[e.start:e.end] = True
moved = moved.reindex(test_days).to_numpy()
flag_rows, scores = [], {}


def keep_flags(pred, series, setting, inp, seed):
    flag_rows.extend({"series": series, "setting": setting, "input": inp, "seed": seed, "date": d.date()} for d in test_days[pred])


def record(pred, setting, inp, seed):
    row, reg = evaluate(pred, y, volatile, floor, setting=setting, input=inp, seed=seed)
    results.append(row)
    regimes.extend(reg)
    if floor.any():
        no_floor.append({"setting": setting, "input": inp, "seed": seed, **all_scores(*restrict(pred, y, ~floor))})
    if moved.any():
        for name, own, other in (("price only", y & ~moved, moved), ("with volume", moved, y & ~moved)):
            e = event_f1(pred & ~other, own)
            halves.append({"setting": setting, "input": inp, "seed": seed, "events_kind": name,
                           "events": e["events"], "event_recall": e["recall"], "event_f1": e["f1"]})


for key, cut in (("raw", stats.norm.ppf(1 - tp / 2)), ("std", std_t_threshold(tgt.nu, tp))):
    on_inj = np.abs(tgt.inputs_inj[key].reindex(test_days).to_numpy()) > cut
    on_clean = np.abs(tgt.inputs[key].reindex(test_days).to_numpy()) > cut
    record(on_inj, "threshold rule", key, None)
    real += real_label_rows(on_clean, labels, floor, "threshold rule", key, None)
    keep_flags(on_inj, "injected", "threshold rule", key, None)
    keep_flags(on_clean, "clean", "threshold rule", key, None)


def run_target(score, key, setting, seed):
    """`score` gives one number per window. The threshold comes from the target's validation block.
    Injected labels are scored on the injected copy, real labels on the clean series."""
    tau = np.quantile(score(tgt.windows(key, "val", w)[0]), q)
    s_inj, s_clean = score(tgt.windows(key, "test", w, injected=True)[0]), score(tgt.windows(key, "test", w)[0])
    record(s_inj > tau, setting, key, seed)
    real.extend(real_label_rows(s_clean > tau, labels, floor, setting, key, seed))
    keep_flags(s_inj > tau, "injected", setting, key, seed)
    keep_flags(s_clean > tau, "clean", setting, key, seed)
    scores.update({f"{setting}|{key}|{seed}|{n}": v for n, v in (("injected", s_inj), ("clean", s_clean), ("tau", tau))})


for key in KEYS:
    xtr = tgt.windows(key, "train", w)[0]
    run_target(on_scale(magnitude_errors, xtr), key, "magnitude", None)
    run_target(on_scale(LinearAE(xtr, D["hidden"]).errors, xtr), key, "linear AE", None)
    for seed in args.seeds:
        run_target(forest_score(xtr, seed), key, "isolation forest", seed)


def fit(xtr, xva, seed, model=None, fine_tune=False):
    lr, epochs, patience = ((T["fine_tune_lr"], T["fine_tune_max_epochs"], T["fine_tune_patience"])
                            if fine_tune else (D["lr"], D["max_epochs"], D["patience"]))
    return train_ae(xtr, xva, seed, D["hidden"], D["layers"], lr, D["batch"], epochs, patience, model=model)


def run_model(model, key, setting, seed, log):
    # errors are put on the target's own scale
    run_target(on_scale(lambda x: last_day_errors(model, x), tgt.windows(key, "train", w)[0]), key, setting, seed)
    best = min(log, key=lambda r: r[2])
    log_rows.append({"setting": setting, "input": key, "seed": seed, "epochs": len(log),
                     "best_epoch": best[0], "val_loss": best[2]})


# 4. Source, zero-shot, fine-tuned and target-only models -------------------
for seed in args.seeds:
    for key in KEYS:
        t0 = time.time()
        # pooled source windows: windows are cut per market, so none spans two markets
        s_tr = np.concatenate([m.windows(key, "train", w)[0] for m in src_of[key]])
        s_va = np.concatenate([m.windows(key, "val", w)[0] for m in src_of[key]])
        t_tr, t_va = tgt.windows(key, "train", w)[0], tgt.windows(key, "val", w)[0]

        src_model, src_log = fit(s_tr, s_va, seed)
        run_model(src_model, key, "zero-shot", seed, src_log)
        ft_model, ft_log = fit(t_tr, t_va, seed, model=copy.deepcopy(src_model), fine_tune=True)
        run_model(ft_model, key, "fine-tuned", seed, ft_log)
        own_model, own_log = fit(t_tr, t_va, seed)
        run_model(own_model, key, "target-only", seed, own_log)
        last = {r["setting"]: r["event_f1"] for r in results[-3:]}
        print(f"[seed {seed} {key}] event F1 zero-shot {last['zero-shot']:.3f}  fine-tuned "
              f"{last['fine-tuned']:.3f}  target-only {last['target-only']:.3f}  ({time.time() - t0:.0f}s)")

# 5. Tables and figure ------------------------------------------------------
pd.DataFrame(flag_rows).to_csv(OUT / "flags.csv", index=False)
pd.DataFrame({"date": test_days.date, "floor_price": floor, "volatile": volatile, "injected": y, **labels}).to_csv(
    OUT / "test_days.csv", index=False)
(ROOT / "data" / "interim").mkdir(parents=True, exist_ok=True)
np.savez_compressed(ROOT / "data" / "interim" / f"transfer_scores_{tname.strip('^')}.npz", dates=test_days.to_numpy(), **scores)
res = pd.DataFrame(results)
res.to_csv(OUT / "results_per_seed.csv", index=False)
pd.DataFrame(log_rows).to_csv(OUT / "training_log.csv", index=False)
if halves:
    pd.DataFrame(halves).to_csv(OUT / "events_by_kind.csv", index=False)
cols = ["event_f1", "event_precision", "event_recall", "point_f1", "f1_pa", "pa_k_auc", "flags"]
summary = res.groupby(["setting", "input"], sort=False)[cols].agg(["mean", "std"])
summary.to_csv(OUT / "summary.csv")
if no_floor:
    nf = pd.DataFrame(no_floor)
    nf.to_csv(OUT / "results_without_floor_days.csv", index=False)
    nf_summary = nf.groupby(["setting", "input"], sort=False)[cols].agg(["mean", "std"])
    nf_summary.to_csv(OUT / "summary_without_floor_days.csv")
real = pd.DataFrame(real)
real.to_csv(OUT / "real_labels_per_seed.csv", index=False)
real_summary = real.groupby(["source", "days", "setting", "input"], sort=False)[
    ["events", "flags", "caught", "expected", "excess", "p_shift", "expected_scattered", "event_f1", "point_f1", "f1_pa", "pa_k_auc"]].mean()
real_summary.to_csv(OUT / "real_labels_summary.csv")
reg = pd.DataFrame(regimes).groupby(["setting", "input", "regime"], sort=False)[
    ["days", "events", "false_alarm_rate", "event_recall"]].mean()
reg.to_csv(OUT / "regimes.csv")
pd.set_option("display.width", 200, "display.precision", 3)
print("\n[summary] mean and std over seeds\n", summary)
if no_floor:
    print(f"\n[without the {int(floor.sum())} floor-price days of {len(floor)}]\n", nf_summary)
print("\n[regimes] mean over seeds\n", reg)
print("\n[real labels] events caught against chance, mean over seeds\n", real_summary.to_string())

order = ["threshold rule", "magnitude", "linear AE", "isolation forest", "zero-shot", "fine-tuned", "target-only"]
mean = res.groupby(["setting", "input"]).event_f1.mean().unstack().reindex(order)
sd = res.groupby(["setting", "input"]).event_f1.std().unstack().reindex(order).fillna(0)
fig, ax = plt.subplots(figsize=(10, 4))
x, bw = np.arange(len(order)), 0.8 / len(KEYS)
look = {"raw": ("raw returns", "#9aa5b1"), "std": (f"standardized ({tgt.vol_name} on target)", "#1f5fa8"),
        "raw+vol": ("raw returns and volume", "#d9a441"), "std+vol": ("standardized and volume", "#7a3e9d")}
for i, key in enumerate(KEYS):
    ax.bar(x + (i - (len(KEYS) - 1) / 2) * bw, mean[key], bw, yerr=sd[key], capsize=2, label=look[key][0], color=look[key][1])
ax.set_xticks(x, order)
ax.set_ylabel("event-based F1 (mean over seeds)")
ax.set_title(f"Transfer to {tname} from {', '.join(m.name for m in sources)}")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "transfer.png", dpi=130)
print(f"\n[done] outputs in {OUT.relative_to(ROOT)}")
