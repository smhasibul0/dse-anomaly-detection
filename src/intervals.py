"""Error ranges that respect days: counts per calendar month, and bootstraps over months or over
stocks and months together (thesis Section 3.13). Works on saved flags only.

An event or a predicted segment belongs to the month of its first day. Every stock uses the same
drawn months, so a bad month hits all stocks at once, as it does in the market.
"""
import numpy as np
import pandas as pd

from src.metrics import runs

COLS = ("events", "hit", "segments", "good", "normal_calm", "false_calm", "normal_volatile", "false_volatile")


def month_counts(pred, y, volatile, block, n_blocks: int, neither=None) -> np.ndarray:
    """Counts of COLS per block (rows). `block` is the block number of each day. Days marked in
    `neither` (floor-price days of the index) are in no regime but stay in the event counts."""
    pred, y, volatile, block = (np.asarray(a) for a in (pred, y, volatile, block))
    free = np.ones(len(y), bool) if neither is None else ~np.asarray(neither, bool)
    out = np.zeros((n_blocks, len(COLS)))
    for a, b in runs(y):
        out[block[a], 0] += 1
        out[block[a], 1] += bool(pred[a:b + 1].any())
    for a, b in runs(pred):
        out[block[a], 2] += 1
        out[block[a], 3] += bool(y[a:b + 1].any())
    for j, m in ((4, ~volatile), (6, volatile)):
        out[:, j] = np.bincount(block, (m & free & ~y).astype(float), n_blocks)
        out[:, j + 1] = np.bincount(block, (m & free & ~y & pred).astype(float), n_blocks)
    return out


def beyond_chance(pred, y, block, n_blocks: int) -> np.ndarray:
    """Per block: events, events caught, and events that the same flags would catch by chance, where
    chance is every shift of the flags with the end wrapped round (src.panel.shift_hits, per event)."""
    pred, n, out = np.asarray(pred, bool), len(y), np.zeros((n_blocks, 3))
    for a, b in runs(y):
        h = np.any([pred[(d - np.arange(n)) % n] for d in range(a, b + 1)], axis=0)
        out[block[a]] += [1, h[0], h.mean()]
    return out


def draw_weights(n: int, draws: int, rng) -> np.ndarray:
    """How often each of `n` units is drawn when `n` are drawn with replacement (draws x n)."""
    return rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)


def resampled(tab: np.ndarray, w_stock: np.ndarray | None, w_block: np.ndarray | None) -> np.ndarray:
    """Summed counts of every draw. `tab` is stocks x blocks x counts; None keeps that side as it is.
    With both, a stock-month counts (times its stock was drawn) x (times its month was drawn)."""
    if w_block is None:
        return w_stock @ tab.sum(axis=1)
    if w_stock is None:
        return w_block @ tab.sum(axis=0)
    return np.einsum("ds,db,sbc->dc", w_stock, w_block, tab, optimize=True)


def event_f1(c: np.ndarray) -> np.ndarray:
    """2PR/(P+R) from summed counts in the order of COLS."""
    div = lambda a, b: np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)
    p, r = div(c[..., 3], c[..., 2]), div(c[..., 1], c[..., 0])
    return div(2 * p * r, p + r)


def alarms(c: np.ndarray, regime: str) -> np.ndarray:
    j = COLS.index("normal_" + regime)
    return np.where(c[..., j] > 0, c[..., j + 1] / np.where(c[..., j] > 0, c[..., j], 1), 0.0)


def number(dates, every: str) -> tuple[np.ndarray, int]:
    """Block number of each date (calendar months 'M' or quarters 'Q') and the number of blocks."""
    p = pd.PeriodIndex(pd.DatetimeIndex(dates), freq=every)
    k = pd.factorize(p, sort=True)
    return k[0], len(k[1])
