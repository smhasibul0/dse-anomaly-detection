"""Score flagged days: against injected labels overall, by regime and without the days under BSEC
floor prices, and against real labels in comparison with chance (thesis Sections 3.10 and 3.11)."""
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


def against_chance(pred: np.ndarray, y: np.ndarray, keep: np.ndarray | None = None) -> dict:
    """Events caught, compared with what the same flags would catch by chance.

    The whole sequence of flags is moved by every possible number of days, the end wrapping round
    to the start, and the events caught are counted each time. This keeps the number of flags and
    the way they cluster. With `keep`, only those days are used (an event belongs to its first
    day's group and stays whole) and the shifts run over them.
      caught    events with at least one flagged day
      expected  mean over all shifts
      excess    caught - expected
      expected_scattered  mean if the same number of flags were scattered over the days at random
      p_shift   share of shifts, the actual position included, that catch at least as many
    """
    events, own = runs(y), np.ones(len(y), dtype=bool)
    if keep is not None:
        own = keep.copy()
        for a, b in events:
            own[a:b + 1] = keep[a]
        events = [(a, b) for a, b in events if keep[a]]
    f, n, pos = pred[own], int(own.sum()), np.cumsum(own) - 1
    out = {"days_scored": n, "events": len(events), "flags": int(f.sum()), "flags_on_events": int((pred & y & own).sum())}
    if not events:
        return {**out, "caught": np.nan, "expected": np.nan, "excess": np.nan, "p_shift": np.nan,
                "expected_scattered": np.nan}
    miss = lambda length: np.prod([(n - f.sum() - i) / (n - i) for i in range(length)])
    scattered = sum(1 - miss(int(own[a:b + 1].sum())) for a, b in events)
    hits, shift = np.zeros(n, dtype=int), np.arange(n)
    for a, b in events:
        hit = np.zeros(n, dtype=bool)
        for d in range(pos[a], pos[b] + 1):
            hit |= f[(d - shift) % n]
        hits += hit
    return {**out, "caught": int(hits[0]), "expected": hits.mean(), "excess": hits[0] - hits.mean(),
            "p_shift": (hits >= hits[0]).mean(), "expected_scattered": scattered}


# The standardized threshold rule is the statistical label rule itself, and the magnitude score on
# standardized returns is the same rule with another cut-off, so neither is scored against it.
SAME_AS_STATISTICAL_LABEL = {("threshold rule", "std"), ("magnitude", "std")}


def real_label_rows(pred: np.ndarray, labels: dict, floor: np.ndarray, setting: str, inp: str, seed) -> list[dict]:
    """One row per label source in `labels` and per set of days, for flags on the clean series."""
    rows = []
    for source, y in labels.items():
        if source == "statistical" and (setting, inp) in SAME_AS_STATISTICAL_LABEL:
            continue
        for days, keep in (("all", None), ("without floor price", ~floor)):
            if keep is not None and not floor.any():
                continue
            c = against_chance(pred, y, keep)
            s = all_scores(*(restrict(pred, y, keep) if keep is not None else (pred, y))) if c["events"] else {}
            rows.append({"source": source, "days": days, "setting": setting, "input": inp, "seed": seed, **c,
                         **{k: v for k, v in s.items() if k != "flags"}})
    return rows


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
