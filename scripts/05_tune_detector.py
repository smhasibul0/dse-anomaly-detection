"""Choose the autoencoder's window length and hidden size (thesis Section 3.8.2).

Every (window, hidden) pair in config.yaml (tuning) is trained on the clean DSEX training
block with each model seed, thresholded on clean validation scores, and scored by event F1
on copies of the validation block with injected anomalies. The magnitude score, a linear
autoencoder with the same code size and an isolation forest are scored the same way. Test returns and volumes are
dropped after loading. The copies_ and runs_ files also hold the scores inside and outside the
floor-price periods; the choice of window and hidden size does not use them.

    python scripts/05_tune_detector.py --input raw+vol               # decides
    python scripts/05_tune_detector.py --input std+vol               # check only
    python scripts/05_tune_detector.py --input raw --pairs 20,2      # returns only, for comparison
    python scripts/05_tune_detector.py --input raw --max-epochs 100 --tag returns_only  # first tuning
    python scripts/05_tune_detector.py --input <each> --pairs 20,2 --tag floor_price  # for scripts/09
    python scripts/05_tune_detector.py --input <each> --pairs 20,2 --no-network --tag forest  # baselines only
Writes runs_<input>, copies_<input> and summary_<input> to reports/tuning/ (with --tag, to a
subfolder of that name).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.market as market  # noqa: E402
from src.baselines import LinearAE, forest_score, magnitude_errors, on_scale  # noqa: E402
from src.evaluate import period_mask, regime_mask, regime_rows, restrict  # noqa: E402
from src.garch import refilter  # noqa: E402
from src.inject import inject  # noqa: E402
from src.lstm_ae import last_day_errors, train_ae  # noqa: E402
from src.metrics import event_f1, runs as segments  # noqa: E402
from src.volume import deviation, inject_volume, step_sd  # noqa: E402
from src.windows import windows_ending_in  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D, U, V, g = cfg["detector"], cfg["tuning"], cfg["volume"], cfg["garch"]
ap = argparse.ArgumentParser()
ap.add_argument("--input", choices=["raw", "std", "raw+vol", "std+vol"], default="raw+vol")
ap.add_argument("--pairs", nargs="*", help="window,hidden pairs; default: the whole grid")
ap.add_argument("--max-epochs", type=int, default=D["max_epochs"])
ap.add_argument("--seeds", nargs="*", type=int, default=D["model_seeds"])
ap.add_argument("--no-network", action="store_true", help="score the baselines only and choose nothing")
ap.add_argument("--tag", default="")
args = ap.parse_args()
torch.set_num_threads(1)
OUT = ROOT / "reports" / "tuning" / args.tag
OUT.mkdir(parents=True, exist_ok=True)
name = args.input.replace("+", "_")
grid = ([tuple(map(int, p.split(","))) for p in args.pairs] if args.pairs else
        [(w, h) for w in U["windows"] for h in U["hidden"] if h < w])
assert max(w for w, _ in grid) <= cfg["injection"]["min_gap"], "a window could hold two events"
assert cfg["seed"] + cfg["injection"]["seed_offset"] not in U["injection_seeds"]

ret, split, src = market.load_dsex(cfg)
keep = split != "test"
ret, split = ret[keep], split[keep]
volume = market.load_dsex_volume()[:ret.index[-1]]
market.BLOCKS = ("train", "val")                 # prepare() has no test block to report on here
m = market.prepare("DSEX", ret, split, src, cfg, volume=volume)
val, is_train = m.mask("val"), split == "train"
print(f"[data] train {int(m.mask('train').sum())} days, val {int(val.sum())} days, last {m.ret.index[-1].date()}, {m.vol_name}")

# Injected copies of the validation block. Price events depend on the seed alone, so they are
# the same for every input; `half` marks the events that also raise volume.
spec = {k: ({**v, "n": U["events_per_type"]} if isinstance(v, dict) else v)
        for k, v in cfg["injection"].items() if k != "seed_offset"}
tr = ret[is_train]
sigma = m.sigma.reindex(ret.index).bfill()       # only the first (training) day lacks a value
dev = deviation(volume, V["baseline_days"], V["min_days"])
sd = step_sd(dev[is_train.reindex(dev.index, fill_value=False)])
copies = []
for s in U["injection_seeds"]:
    r, label, ev = inject(ret, sigma, split == "val", spec, s)
    raw = (r - tr.mean()) / tr.std()
    z = refilter(r, m.vol_fit, m.vol_name, g["mean"], g["dist"], g["dse_mean_lags"]).std_resid
    v, ev = inject_volume(volume, ev, sd, V["inject_k"], s)
    x = {"raw": raw, "std": z} | market.with_volume(raw, z, v, is_train, cfg, ref=volume)
    half = pd.Series(False, index=ret.index)
    for e in ev[ev.with_volume].itertuples():
        half[e.start:e.end] = True
    copies.append((x[args.input].reindex(m.ret.index), label, half, ev))
allev = pd.concat([c[3] for c in copies])
print(f"[events] {len(allev)} over {len(copies)} copies, {int(allev.with_volume.sum())} with volume, factors "
      f"{allev[allev.with_volume].volume_factor.min():.2f} to {allev[allev.with_volume].volume_factor.max():.2f} (sd {sd:.3f})")


def evaluate(score, w, tests, xva, tags):
    """Threshold on clean validation scores, then one row per injected copy. The scores for one
    half of the events leave out the days of the other half; false alarms count in both."""
    clean = score(xva)
    tau = np.quantile(clean, D["threshold_quantile"])
    rows = []
    for i, (x, y, h, volatile, floor) in enumerate(tests):
        flag = score(x) > tau
        nf, fl = event_f1(*restrict(flag, y, ~floor)), event_f1(*restrict(flag, y, floor))
        reg = {r["regime"].replace(" price", ""): r["false_alarm_rate"] for r in regime_rows(flag, y, volatile, floor)}
        a, p, v = event_f1(flag, y), event_f1(flag & ~(y & h), y & ~h), event_f1(flag & ~(y & ~h), y & h)
        after = np.zeros(len(y), dtype=bool)         # the window still holds an event that is over
        for start, end in segments(y):
            after[end + 1:end + w] = True
        rows.append({**tags, "window": w, "copy": i, "event_f1": a["f1"], "recall": a["recall"], "precision": a["precision"],
                     "f1_price_only": p["f1"], "recall_price_only": p["recall"], "events_price_only": p["events"],
                     "f1_with_volume": v["f1"], "recall_with_volume": v["recall"], "events_with_volume": v["events"],
                     "flags": int(flag.sum()), "flags_on_events": int((flag & y).sum()),
                     "flags_after_events": int((flag & after & ~y & ~(clean > tau)).sum()),
                     "f1_no_floor": nf["f1"], "recall_no_floor": nf["recall"], "precision_no_floor": nf["precision"],
                     "events_no_floor": nf["events"], "f1_floor": fl["f1"], "recall_floor": fl["recall"],
                     "precision_floor": fl["precision"], "events_floor": fl["events"],
                     **{f"false_alarms_{k}": v for k, v in reg.items()}})
    return rows


rows, logs, t0 = [], [], time.time()
for w in sorted({w for w, _ in grid}):
    xtr, xva = m.windows(args.input, "train", w)[0], m.windows(args.input, "val", w)[0]
    tests = []
    for x, y, half, _ in copies:
        xt, days = windows_ending_in(x, w, val)
        tests.append((xt, y.reindex(days).to_numpy(), half.reindex(days).to_numpy(),
                      regime_mask(m, days, cfg["regimes"]["volatile_quantile"]),
                      period_mask(days, cfg["regimes"]["dse_floor_price"])))
    rows += evaluate(on_scale(magnitude_errors, xtr), w, tests, xva, {"model": "magnitude", "hidden": 0, "seed": -1})
    for seed in args.seeds:
        rows += evaluate(forest_score(xtr, seed), w, tests, xva, {"model": "isolation forest", "hidden": 0, "seed": seed})
    for h in (h for ww, h in grid if ww == w):
        rows += evaluate(on_scale(LinearAE(xtr, h).errors, xtr), w, tests, xva, {"model": "linear AE", "hidden": h, "seed": -1})
        if args.no_network:
            continue
        for seed in args.seeds:
            net, log = train_ae(xtr, xva, seed, h, D["layers"], D["lr"], D["batch"], args.max_epochs, D["patience"])
            rows += evaluate(on_scale(lambda a: last_day_errors(net, a), xtr), w, tests, xva, {"model": "LSTM AE", "hidden": h, "seed": seed})
            with torch.no_grad():
                e = (net(torch.from_numpy(xva)).numpy() - xva) ** 2
            share = 1 - e.mean(axis=(0, 1)) / (xva ** 2).mean(axis=(0, 1))
            logs.append({"window": w, "hidden": h, "seed": seed, "epochs": len(log), "val_loss": min(q[2] for q in log),
                         "rec_return": share[0], "rec_volume": share[1] if len(share) > 1 else np.nan})
        c = pd.DataFrame(rows)
        c = c[(c.window == w) & (c.hidden == h)].groupby("model").event_f1.mean()
        print(f"[w {w:2d} h {h:2d}] event F1 LSTM {c['LSTM AE']:.3f}  linear {c['linear AE']:.3f}  "
              f"epochs {np.mean([q['epochs'] for q in logs[-len(args.seeds):]]):.0f}  ({time.time() - t0:.0f}s)", flush=True)

per_copy = pd.DataFrame(rows)
per_copy.round(5).to_csv(OUT / f"copies_{name}.csv", index=False)
if args.no_network:
    print(per_copy.groupby(["model", "window", "hidden", "seed"])[["event_f1", "recall", "precision", "f1_no_floor", "flags", "flags_on_events",
                                                                         "flags_after_events"]].mean().round(3))
    sys.exit()
val_cols = [c for c in per_copy.columns if c.startswith(("event_f1", "recall", "precision", "f1_", "flags", "false_alarms"))]
runs = per_copy.groupby(["model", "window", "hidden", "seed"])[val_cols].mean().reset_index()
runs = runs.merge(pd.DataFrame(logs).assign(model="LSTM AE"), how="left", on=["model", "window", "hidden", "seed"])
runs.round(5).to_csv(OUT / f"runs_{name}.csv", index=False)
grp = runs.groupby(["model", "window", "hidden"])
s = grp[val_cols + ["epochs", "val_loss", "rec_return", "rec_volume"]].mean()
s.insert(1, "sd", grp.event_f1.std())
s = s.reset_index()
s["se"] = s.sd / np.sqrt(len(args.seeds))
net = s[s.model == "LSTM AE"]
best = net.loc[net.event_f1.idxmax()]
s["within_1se"] = (s.model == "LSTM AE") & (s.event_f1 >= best.event_f1 - best.se)
pick = s[s.within_1se].sort_values(["hidden", "window"]).iloc[0]
s["chosen"] = (s.model == "LSTM AE") & (s.window == pick.window) & (s.hidden == pick.hidden)
s.round(5).to_csv(OUT / f"summary_{name}.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 40)
print("\n", s[["model", "window", "hidden", "event_f1", "sd", "se", "f1_price_only", "f1_with_volume", "recall_price_only",
               "recall_with_volume", "epochs", "val_loss", "rec_return", "rec_volume", "chosen"]].round(3).to_string(index=False))
print(f"\n[{'decision' if args.input == 'raw+vol' and not args.pairs else 'not a decision'}] "
      f"window {int(pick.window)}, hidden {int(pick.hidden)}")
