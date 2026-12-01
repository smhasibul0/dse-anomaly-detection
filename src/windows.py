"""Sliding windows over a daily series.

Each window ends on the day it scores, so the score of day t uses days t-w+1 .. t only
(no look-ahead). The first w-1 days of a series get no score.
"""
import numpy as np
import pandas as pd


def make_windows(x: pd.Series, w: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Return (windows of shape (n, w, 1), index of the last day of each window)."""
    v = x.to_numpy(dtype=np.float32)
    if len(v) < w:
        return np.empty((0, w, 1), dtype=np.float32), x.index[:0]
    win = np.lib.stride_tricks.sliding_window_view(v, w)[..., None].copy()
    return win, x.index[w - 1:]


def windows_ending_in(x: pd.Series, w: int, mask: pd.Series) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Windows whose last day is in `mask` (e.g. the test block).

    Earlier days may come from the previous block: that is past data, so it is allowed,
    and it means the first test day gets a score.
    """
    win, end = make_windows(x, w)
    keep = mask.reindex(end).to_numpy(dtype=bool)
    return win[keep], end[keep]
