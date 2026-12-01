"""Score flagged days against injected labels, overall and by volatility regime
(thesis Sections 3.10 and 3.11)."""
import numpy as np
import pandas as pd

from src.metrics import all_scores, runs


def regime_mask(m, test_days: pd.DatetimeIndex, quantile: float) -> np.ndarray:
    """True on test days whose clean conditional volatility is above the given quantile of
    training-block volatility (the cut-off comes from training data only)."""
    cut = float(m.sigma[m.mask("train")].quantile(quantile))
    return (m.sigma.reindex(test_days) > cut).to_numpy()


def regime_rows(pred: np.ndarray, y: np.ndarray, volatile: np.ndarray, **tags) -> list[dict]:
    """False-alarm rate on non-anomalous days and event recall, for calm and volatile days.
    An event belongs to the regime of its first day."""
    rows, events = [], runs(y)
    for reg, m in (("calm", ~volatile), ("volatile", volatile)):
        normal = m & ~y
        ev = [(a, b) for a, b in events if m[a]]
        hit = sum(pred[a:b + 1].any() for a, b in ev)
        rows.append({**tags, "regime": reg, "days": int(m.sum()),
                     "false_alarm_rate": pred[normal].mean() if normal.any() else np.nan,
                     "events": len(ev), "event_recall": hit / len(ev) if ev else np.nan})
    return rows


def evaluate(pred: np.ndarray, y: np.ndarray, volatile: np.ndarray, **tags):
    """Return (one row of overall scores, regime rows), both tagged with `tags`."""
    return {**tags, **all_scores(pred, y)}, regime_rows(pred, y, volatile, **tags)
