"""Check of the scoring against real labels on the DSEX validation block (thesis Section 4.6.6).

All detectors at the chosen window and hidden size are fitted on the training block, thresholded on
the clean validation block and scored on that same block against known market events and statistical
labels (src/evaluate.py, real_label_rows). The threshold therefore fixes the number of flags at about
five, and only their position is informative. Test returns and volumes are dropped after loading.

Only totals are printed and saved, never which events were caught or when a detector flagged: the
event list is still being checked, and whoever checks it should not see detector output. The total
with market reports is left out because this block has only one, so the total would give it away.

    python scripts/10_real_labels_validation.py [--jobs 2]    # writes to reports/real_labels_validation/
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.market as market  # noqa: E402
from src.baselines import LinearAE, forest_score, magnitude_errors, on_scale  # noqa: E402
from src.evaluate import period_mask, real_label_rows  # noqa: E402
from src.garch import std_t_threshold  # noqa: E402
from src.labels import real_labels  # noqa: E402
from src.lstm_ae import last_day_errors, train_ae  # noqa: E402

OUT = ROOT / "reports" / "real_labels_validation"
INPUTS = ("raw", "std", "raw+vol", "std+vol")
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D, tp = cfg["detector"], cfg["labels_first_look"]["tail_prob"]


def load():
    ret, split, src = market.load_dsex(cfg)
    ret, split = ret[split != "test"], split[split != "test"]
    market.BLOCKS = ("train", "val")
    m = market.prepare("DSEX", ret, split, src, cfg, volume=market.load_dsex_volume()[:ret.index[-1]])
    days = m.windows("raw", "val", D["window"])[1]
    labels = real_labels(m, days, tp, known_events=True)
    del labels["known events and market reports"]
    return m, days, labels, period_mask(days, cfg["regimes"]["dse_floor_price"])


def one_input(key: str) -> list[dict]:
    torch.set_num_threads(1)
    m, days, labels, floor = load()
    xtr, xva = m.windows(key, "train", D["window"])[0], m.windows(key, "val", D["window"])[0]
    rows = []
    if "+" not in key:
        cut = {"raw": stats.norm.ppf(1 - tp / 2), "std": std_t_threshold(m.nu, tp)}[key]
        rows += real_label_rows(np.abs(m.inputs[key].reindex(days).to_numpy()) > cut, labels, floor, "threshold rule", key, None)

    def add(score, setting, seed=None):
        s = score(xva)
        rows.extend(real_label_rows(s > np.quantile(s, D["threshold_quantile"]), labels, floor, setting, key, seed))

    add(on_scale(magnitude_errors, xtr), "magnitude")
    add(on_scale(LinearAE(xtr, D["hidden"]).errors, xtr), "linear AE")
    for seed in D["model_seeds"]:
        add(forest_score(xtr, seed), "isolation forest", seed)
        net, _ = train_ae(xtr, xva, seed, D["hidden"], D["layers"], D["lr"], D["batch"], D["max_epochs"], D["patience"])
        add(on_scale(lambda a: last_day_errors(net, a), xtr), "LSTM AE", seed)
    print(f"[{key}] done", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    with ProcessPoolExecutor(ap.parse_args().jobs) as pool:
        res = pd.DataFrame([r for rows in pool.map(one_input, INPUTS) for r in rows])
    OUT.mkdir(parents=True, exist_ok=True)
    res.round(5).to_csv(OUT / "scores_per_seed.csv", index=False)
    s = res.groupby(["source", "days", "setting", "input"], sort=False)[
        ["days_scored", "events", "flags", "caught", "expected", "excess", "p_shift", "expected_scattered", "event_f1", "point_f1"]].mean()
    s.round(5).to_csv(OUT / "summary.csv")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(s.round(3).to_string())
