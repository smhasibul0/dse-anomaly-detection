"""Score flagged days against injected labels: overall, by regime, and without the days under
BSEC floor prices (thesis Sections 3.10 and 3.11)."""
import numpy as np
import pandas as pd

from src.metrics import all_scores, runs


def regime_mask(m, test_days: pd.DatetimeIndex, quantile: float) -> np.ndarray:
    """True on test days whose clean conditional volatility is above the given quantile of
    training-block volatility (the cut-off comes from training data only)."""
    cut = float(m.sigma[m.mask("train")].quantile(quantile))
    return (m.sigma.reindex(test_days) > cut).to_numpy()


def period_mask(days: pd.DatetimeIndex, periods) -> np.ndarray:
    """True on days inside any of the [first, last] date pairs, both ends included."""
    out = np.zeros(len(days), dtype=bool)
    for a, b in periods:
        out |= (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
    return out


def restrict(pred: np.ndarray, y: np.ndarray, keep: np.ndarray):
    """Flags and labels for the days in `keep` only. An event belongs to the group of its first
    day and stays whole. Days left out are set to "no flag, no anomaly" rather than deleted, so
    days on the two sides of a gap are never joined into one segment."""
    own = keep.copy()
    for a, b in runs(y):
        own[a:b + 1] = keep[a]
    return pred & own, y & own


def regime_rows(pred: np.ndarray, y: np.ndarray, volatile: np.ndarray, floor: np.ndarray | None = None,
                **tags) -> list[dict]:
    """False-alarm rate on non-anomalous days and event recall, for calm and volatile days and,
    if `floor` marks any, for floor-price days, which then count as neither calm nor volatile.
    An event belongs to the regime of its first day."""
    rows, events = [], runs(y)
    if floor is None or not floor.any():
        parts = (("calm", ~volatile), ("volatile", volatile))
    else:
        parts = (("calm", ~volatile & ~floor), ("volatile", volatile & ~floor), ("floor price", floor))
    for reg, m in parts:
        normal = m & ~y
        ev = [(a, b) for a, b in events if m[a]]
        hit = sum(pred[a:b + 1].any() for a, b in ev)
        rows.append({**tags, "regime": reg, "days": int(m.sum()),
                     "false_alarm_rate": pred[normal].mean() if normal.any() else np.nan,
                     "events": len(ev), "event_recall": hit / len(ev) if ev else np.nan})
    return rows


def evaluate(pred: np.ndarray, y: np.ndarray, volatile: np.ndarray, floor: np.ndarray | None = None, **tags):
    """Return (one row of overall scores, regime rows), both tagged with `tags`."""
    return {**tags, **all_scores(pred, y)}, regime_rows(pred, y, volatile, floor, **tags)
