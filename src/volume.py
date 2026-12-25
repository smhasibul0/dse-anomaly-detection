"""Trading volume as a second detector input (thesis Sections 3.7.3 and 3.8.2).

The input is log volume minus its mean over the previous `baseline_days` trading days, so
trends in market size and differences in units between markets drop out. It is scaled with
the training block's mean and standard deviation. Day t uses volume up to day t only.
"""
import numpy as np
import pandas as pd


def deviation(volume: pd.Series, days: int, min_days: int) -> pd.Series:
    """Log volume minus the mean log volume of the previous `days` days (NaN until at least
    `min_days` of them exist). Zero or missing volume gives NaN."""
    lv = np.log(volume.where(volume > 0))
    return lv - lv.shift(1).rolling(days, min_periods=min_days).mean()


def step_sd(dev: pd.Series, lags: int = 5) -> float:
    """Standard deviation of the part of `dev` that its last `lags` values do not explain
    (least squares). Fit on the training block only."""
    z = pd.concat([dev] + [dev.shift(k) for k in range(1, lags + 1)], axis=1).dropna().to_numpy()
    X = np.c_[np.ones(len(z)), z[:, 1:]]
    e = z[:, 0] - X @ np.linalg.lstsq(X, z[:, 0], rcond=None)[0]
    return float(e.std(ddof=X.shape[1]))


def inject_volume(volume: pd.Series, events: pd.DataFrame, sd: float, k: list, seed: int):
    """Raise volume on every day of about half of the price events, and mark those events.

    Within each event type half are chosen at random; with an odd number a coin decides the
    extra one. Volume on a chosen event's days is multiplied by exp(k * sd), with one k per
    event. Uses its own generator, so the price events are the same with or without volume.
    """
    rng = np.random.default_rng([seed, 1])
    v, ev = volume.astype(float).copy(), events.copy()
    ev["with_volume"], ev["volume_factor"] = False, 1.0
    for _, idx in ev.groupby("type").groups.items():
        idx = rng.permutation(np.asarray(idx))
        n = len(idx) // 2 + (int(rng.integers(2)) if len(idx) % 2 else 0)
        for i in idx[:n]:
            f = float(np.exp(rng.uniform(*k) * sd))
            v.loc[ev.at[i, "start"]:ev.at[i, "end"]] *= f
            ev.at[i, "with_volume"], ev.at[i, "volume_factor"] = True, f
    return v, ev
