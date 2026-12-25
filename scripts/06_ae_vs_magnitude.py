"""Does the autoencoder do more than measure how large a day's input is? (thesis Section 4.6)

An autoencoder that always outputs zero scores day t by x_t^2. This script compares each
network size at the chosen window with that magnitude score, on the same DSEX validation
copies as scripts/05_tune_detector.py and with the same 99th-percentile threshold.
Follow-up check, run after the tuning decision; it does not change it. Test returns dropped.

    python scripts/06_ae_vs_magnitude.py     # writes reports/tuning/returns_only/magnitude_check.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.market as market  # noqa: E402
from src.garch import refilter  # noqa: E402
from src.inject import inject  # noqa: E402
from src.lstm_ae import score, train_ae  # noqa: E402
from src.metrics import event_f1  # noqa: E402
from src.windows import windows_ending_in  # noqa: E402

torch.set_num_threads(2)
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D, U, g = {**cfg["detector"], "max_epochs": 100}, cfg["tuning"], cfg["garch"]   # as run for the thesis
W, SEED = 20, 0
ret, split, src = market.load_dsex(cfg)
ret, split = ret[split != "test"], split[split != "test"]
market.BLOCKS = ("train", "val")
m = market.prepare("DSEX", ret, split, src, cfg)
val, tr = m.mask("val"), ret[split == "train"]
spec = {k: ({**v, "n": U["events_per_type"]} if isinstance(v, dict) else v)
        for k, v in cfg["injection"].items() if k != "seed_offset"}
sigma = m.sigma.reindex(ret.index).bfill()
copies = []
for s in U["injection_seeds"]:
    r, y, _ = inject(ret, sigma, split == "val", spec, s)
    z = refilter(r, m.vol_fit, m.vol_name, g["mean"], g["dist"], g["dse_mean_lags"]).std_resid
    copies.append(({"raw": ((r - tr.mean()) / tr.std()).reindex(m.ret.index), "std": z.reindex(m.ret.index)}, y[split == "val"].to_numpy()))

rows = []
for key in ("raw", "std"):
    xtr, xva = m.windows(key, "train", W)[0], m.windows(key, "val", W)[0]
    tests = [(windows_ending_in(c[key], W, val)[0], y) for c, y in copies]
    mag = lambda x: x[:, -1, 0] ** 2
    q = D["threshold_quantile"]
    tau0 = np.quantile(mag(xva), q)
    f0 = [event_f1(mag(x) > tau0, y)["f1"] for x, y in tests]
    rows.append({"input": key, "model": "magnitude", "event_f1": np.mean(f0)})
    for h in U["hidden"]:
        net, _ = train_ae(xtr, xva, SEED, h, D["layers"], D["lr"], D["batch"], D["max_epochs"], D["patience"])
        sv = score(net, xva)
        tau = np.quantile(sv, q)
        f = [event_f1(score(net, x) > tau, y)["f1"] for x, y in tests]
        both = [((score(net, x) > tau) & (mag(x) > tau0)).sum() / max(((score(net, x) > tau) | (mag(x) > tau0)).sum(), 1) for x, _ in tests]
        with torch.no_grad():
            err = ((net(torch.from_numpy(xva)).numpy() - xva) ** 2).mean()
        rows.append({"input": key, "model": f"AE hidden {h}", "event_f1": np.mean(f),
                     "rank_corr_with_magnitude": stats.spearmanr(sv, mag(xva))[0],
                     "flag_overlap": np.mean(both), "share_of_val_reconstructed": 1 - err / (xva ** 2).mean()})
        print(rows[-1], flush=True)
t = pd.DataFrame(rows)
t.round(4).to_csv(ROOT / "reports" / "tuning" / "returns_only" / "magnitude_check.csv", index=False)
print(t.round(3).to_string(index=False))
