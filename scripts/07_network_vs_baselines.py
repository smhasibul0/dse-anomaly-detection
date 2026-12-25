"""Does the network add anything over simple detectors on the same inputs? (thesis Section 4.6)

Applies the rule in config.yaml (tuning) to the outputs of scripts/05_tune_detector.py at the
chosen window and hidden size: the network adds something for an input only if its mean event
F1 beats both the magnitude score and the linear autoencoder by more than two standard errors
over model seeds. Also reports the differences copy by copy, which shows how much they depend
on where the injected events fall. Nothing is trained here. A second table describes how
predictable returns and volume are on the DSEX training block.

    python scripts/07_network_vs_baselines.py    # writes network_vs_baselines.csv and volume_structure.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.market import load_dsex, load_dsex_volume  # noqa: E402
from src.volume import deviation  # noqa: E402

OUT = ROOT / "reports" / "tuning"
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D = cfg["detector"]
W, H = D["window"], D["hidden"]

rows, table = [], []
for key in ("raw", "std", "raw_vol", "std_vol"):
    c = pd.read_csv(OUT / f"copies_{key}.csv")
    c = c[(c.window == W) & (c.hidden.isin([0, H]))]
    net = c[c.model == "LSTM AE"]
    seed_f1 = net.groupby("seed").event_f1.mean()
    se = seed_f1.std() / np.sqrt(len(seed_f1))
    for name, g in c.groupby("model"):
        table.append({"input": key, "model": name, **g[["event_f1", "f1_price_only", "f1_with_volume", "recall_price_only",
                                                        "recall_with_volume", "precision"]].mean()})
    for base in ("magnitude", "linear AE"):
        b = c[c.model == base].set_index("copy").event_f1
        d = net.groupby("copy").event_f1.mean() - b
        rows.append({"input": key, "baseline": base, "network_f1": seed_f1.mean(), "baseline_f1": b.mean(),
                     "difference": seed_f1.mean() - b.mean(), "two_se": 2 * se,
                     "passes": seed_f1.mean() - b.mean() > 2 * se,
                     "copies_network_ahead": int((d > 0).sum()), "copies": len(d), "sd_over_copies": d.std()})
r = pd.DataFrame(rows)
r["network_adds"] = r.groupby("input").passes.transform("all")
r.round(5).to_csv(OUT / "network_vs_baselines.csv", index=False)
pd.set_option("display.width", 200, "display.max_columns", 30)
print(f"window {W}, hidden {H}\n", r.round(4).to_string(index=False))
print("\n", pd.DataFrame(table).round(3).to_string(index=False))


# How much structure do the two inputs have? Training block only.
def r2_from_past(x: pd.Series, lags: int = 5) -> float:
    """Share of the variance of x explained by a linear regression on its last `lags` values."""
    z = pd.concat([x] + [x.shift(k) for k in range(1, lags + 1)], axis=1).dropna().to_numpy()
    X = np.c_[np.ones(len(z)), z[:, 1:]]
    e = z[:, 0] - X @ np.linalg.lstsq(X, z[:, 0], rcond=None)[0]
    return float(1 - e.var() / z[:, 0].var())


ret, split, _ = load_dsex(cfg)
ret = ret[split == "train"]
vol = load_dsex_volume()
dev = deviation(vol[:ret.index[-1]], cfg["volume"]["baseline_days"], cfg["volume"]["min_days"])
st = pd.Series({"r2_return_from_5_lags": r2_from_past(ret), "r2_volume_from_5_lags": r2_from_past(dev),
                "spearman_volume_abs_return": dev.corr(ret.abs(), method="spearman"),
                "days_without_volume_all_blocks": int((~(vol > 0)).sum()), "days_all_blocks": len(vol)})
st.round(4).to_csv(OUT / "volume_structure.csv", header=["value"])
print("\n[training block]\n", st.round(3).to_string())
