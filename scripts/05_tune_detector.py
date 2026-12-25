"""Choose the autoencoder's window length and hidden size (thesis Section 3.8.2).

Every (window, hidden) pair in config.yaml (tuning) is trained on the clean DSEX training
block with each model seed, thresholded on clean validation scores, and scored by event F1
on copies of the validation block with injected anomalies. Test returns are dropped after
loading.

    python scripts/05_tune_detector.py --input raw   # decides
    python scripts/05_tune_detector.py --input std   # check only, never decides
Writes to reports/tuning/.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.garch import refilter, std_t_threshold  # noqa: E402
from src.inject import inject  # noqa: E402
from src.lstm_ae import score, train_ae  # noqa: E402
from src.market import load_dsex, prepare  # noqa: E402
from src.metrics import event_f1  # noqa: E402
from src.windows import windows_ending_in  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--input", choices=["raw", "std"], default="raw")
args = ap.parse_args()
torch.set_num_threads(1)
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D, U, g = cfg["detector"], cfg["tuning"], cfg["garch"]
OUT = ROOT / "reports" / "tuning"
OUT.mkdir(parents=True, exist_ok=True)
assert max(U["windows"]) <= cfg["injection"]["min_gap"], "a window could hold two events"
assert cfg["seed"] + cfg["injection"]["seed_offset"] not in U["injection_seeds"]

ret, split, src = load_dsex(cfg)
keep = split != "test"
ret, split = ret[keep], split[keep]
# prepare() reports diagnostics for every block, so give it a two-block view of the config
import src.market as market  # noqa: E402

market.BLOCKS = ("train", "val")
m = prepare("DSEX", ret, split, src, cfg)
val = m.mask("val")
print(f"[data] train {int(m.mask('train').sum())} days, val {int(val.sum())} days, last {m.ret.index[-1].date()}, {m.vol_name}")

# Injected copies of the validation block
spec = {k: ({**v, "n": U["events_per_type"]} if isinstance(v, dict) else v)
        for k, v in cfg["injection"].items() if k != "seed_offset"}
tr = ret[split == "train"]
sigma = m.sigma.reindex(ret.index).bfill()       # only the first (training) day lacks a value
copies = []
for s in U["injection_seeds"]:
    r, label, _ = inject(ret, sigma, split == "val", spec, s)
    raw = (r - tr.mean()) / tr.std()
    z = refilter(r, m.vol_fit, m.vol_name, g["mean"], g["dist"], g["dse_mean_lags"]).std_resid
    copies.append(({"raw": raw, "std": z}[args.input].reindex(m.ret.index), label.reindex(m.ret.index)))

# Reference: the fixed threshold rule on the same copies
tp = cfg["labels_first_look"]["tail_prob"]
cut = stats.norm.ppf(1 - tp / 2) if args.input == "raw" else std_t_threshold(m.nu, tp)
ref = np.mean([event_f1((x[val].abs() > cut).to_numpy(), y[val].to_numpy())["f1"] for x, y in copies])

rows, t0 = [], time.time()
for w in U["windows"]:
    xtr, xva = m.windows(args.input, "train", w)[0], m.windows(args.input, "val", w)[0]
    tests = [(windows_ending_in(x, w, val), y) for x, y in copies]
    for h in (h for h in U["hidden"] if h < w):
        for seed in D["model_seeds"]:
            model, log = train_ae(xtr, xva, seed, h, D["layers"], D["lr"], D["batch"], D["max_epochs"], D["patience"])
            tau = np.quantile(score(model, xva), D["threshold_quantile"])
            res = [event_f1(score(model, xt) > tau, y.reindex(days).to_numpy()) for (xt, days), y in tests]
            rows.append({"window": w, "hidden": h, "seed": seed, "event_f1": np.mean([r["f1"] for r in res]),
                         "recall": np.mean([r["recall"] for r in res]), "precision": np.mean([r["precision"] for r in res]),
                         "epochs": len(log), "val_loss": min(r[2] for r in log)})
        r = pd.DataFrame(rows[-len(D["model_seeds"]):])
        print(f"[w {w:2d} h {h:2d}] event F1 {r.event_f1.mean():.3f}  val loss {r.val_loss.mean():.3f}  "
              f"epochs {r.epochs.mean():.0f}  ({time.time() - t0:.0f}s)", flush=True)

runs = pd.DataFrame(rows)
runs.round(5).to_csv(OUT / f"runs_{args.input}.csv", index=False)
s = runs.groupby(["window", "hidden"]).agg(event_f1=("event_f1", "mean"), sd=("event_f1", "std"),
    recall=("recall", "mean"), precision=("precision", "mean"), epochs=("epochs", "mean"),
    val_loss=("val_loss", "mean")).reset_index()
s["se"] = s.sd / np.sqrt(len(D["model_seeds"]))
best = s.loc[s.event_f1.idxmax()]
s["within_1se"] = s.event_f1 >= best.event_f1 - best.se
pick = s[s.within_1se].sort_values(["hidden", "window"]).iloc[0]
s["chosen"] = (s.window == pick.window) & (s.hidden == pick.hidden)
s.round(4).to_csv(OUT / f"summary_{args.input}.csv", index=False)
print("\n", s.round(3).to_string(index=False))
print(f"\n[reference] fixed threshold rule on {args.input}: event F1 {ref:.3f}")
print(f"[{'decision' if args.input == 'raw' else 'check only'}] window {int(pick.window)}, hidden {int(pick.hidden)}")
