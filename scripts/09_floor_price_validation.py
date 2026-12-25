"""Validation scores with and without floor-price days (thesis Section 4.6.5).

Reads reports/tuning/floor_price/copies_<input>.csv, written by scripts/05_tune_detector.py with
--pairs 20,2 --tag floor_price for each of the four inputs, and counts where the clean flagged days
of the magnitude score and the linear autoencoder fall. Only counts are printed, not dates, so that
the known-event list can still be checked without having seen detector output.

    python scripts/09_floor_price_validation.py    # writes scores.csv, network_vs_baselines.csv, periods.csv, clean_flags.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.market as market  # noqa: E402
from src.baselines import LinearAE, day_score, magnitude_errors  # noqa: E402
from src.evaluate import period_mask, regime_mask  # noqa: E402

OUT = ROOT / "reports" / "tuning" / "floor_price"
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D, periods = cfg["detector"], cfg["regimes"]["dse_floor_price"]
INPUTS = ("raw", "std", "raw+vol", "std+vol")
pd.set_option("display.width", 200, "display.max_columns", 30)

# Scores per detector, and the rule for whether the network adds anything
scores, rule = [], []
for key in INPUTS:
    c = pd.read_csv(OUT / f"copies_{key.replace('+', '_')}.csv")
    for model, g in c.groupby("model"):
        m = g.groupby("seed").mean(numeric_only=True).mean()
        scores.append({"input": key, "model": model, **m[[f"{a}{b}" for b in ("", "_no_floor", "_floor") for a in
                                                         ("event_f1" if not b else "f1", "precision", "recall")]]})
    for col, days in (("event_f1", "all"), ("f1_no_floor", "without floor price")):
        s = c[c.model == "LSTM AE"].groupby("seed")[col].mean()
        for base in ("magnitude", "linear AE"):
            d, two_se = s.mean() - c[c.model == base][col].mean(), 2 * s.std() / np.sqrt(len(s))
            rule.append({"input": key, "days": days, "baseline": base, "difference": d, "two_se": two_se, "passes": d > two_se})
scores, rule = pd.DataFrame(scores), pd.DataFrame(rule)
scores.round(5).to_csv(OUT / "scores.csv", index=False)
rule.round(5).to_csv(OUT / "network_vs_baselines.csv", index=False)
print(scores.round(3).to_string(index=False), "\n\n", rule.round(4).to_string(index=False))

# Where the clean flags fall. Test returns and volumes are dropped after loading.
ret, split, src = market.load_dsex(cfg)
ret, split = ret[split != "test"], split[split != "test"]
volume = market.load_dsex_volume()[:ret.index[-1]]
market.BLOCKS = ("train", "val")
m = market.prepare("DSEX", ret, split, src, cfg, volume=volume)
days = m.windows("raw", "val", D["window"])[1]
in_period = [period_mask(days, [p]) for p in periods]
groups = {"floor 1": in_period[0], "floor 2": in_period[1], "outside": ~(in_period[0] | in_period[1])}
volatile = regime_mask(m, days, cfg["regimes"]["volatile_quantile"])
r = m.ret.reindex(days)
per = pd.DataFrame([{"group": k, "first": days[g][0].date(), "last": days[g][-1].date(), "days": int(g.sum()),
                     "annual_volatility": r[g].std() * np.sqrt(252), "volatile_share": volatile[g].mean()} for k, g in groups.items()])
per.round(4).to_csv(OUT / "periods.csv", index=False)
flags = []
for key in INPUTS:
    xtr, xva = m.windows(key, "train", D["window"])[0], m.windows(key, "val", D["window"])[0]
    for name, err in (("magnitude", magnitude_errors), ("linear AE", LinearAE(xtr, D["hidden"]).errors)):
        s = day_score(err(xva), err(xtr))
        f = s > np.quantile(s, D["threshold_quantile"])
        flags.append({"input": key, "model": name, "flags": int(f.sum()), **{k: int((f & g).sum()) for k, g in groups.items()}})
flags = pd.DataFrame(flags)
flags.to_csv(OUT / "clean_flags.csv", index=False)
print("\n", per.round(2).to_string(index=False), "\n\n", flags.to_string(index=False))
