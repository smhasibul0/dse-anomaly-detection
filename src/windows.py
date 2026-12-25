"""Sliding windows over a daily series.

Each window ends on the day it scores, so the score of day t uses days t-w+1 .. t only
(no look-ahead). The first w-1 days of a series get no score.
"""
import numpy as np
import pandas as pd


def make_windows(x: pd.Series | pd.DataFrame, w: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Return (windows of shape (n, w, inputs), index of the last day of each window).
    A Series is one input; a DataFrame has one input per column."""
    v = x.to_numpy(dtype=np.float32).reshape(len(x), -1)
    if len(v) < w:
        return np.empty((0, w, v.shape[1]), dtype=np.float32), x.index[:0]
    win = np.lib.stride_tricks.sliding_window_view(v, w, axis=0).transpose(0, 2, 1).copy()
    return win, x.index[w - 1:]


def windows_ending_in(x: pd.Series | pd.DataFrame, w: int, mask: pd.Series) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Windows whose last day is in `mask` (e.g. the test block).

    Earlier days may come from the previous block: that is past data, so it is allowed,
    and it means the first test day gets a score. Windows with a missing value are left out.
    """
    win, end = make_windows(x, w)
    keep = mask.reindex(end).to_numpy(dtype=bool) & np.isfinite(win).all(axis=(1, 2))
    return win[keep], end[keep]
