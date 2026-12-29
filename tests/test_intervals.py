"""Made-up cases for the error ranges of thesis Section 3.13.   python tests/test_intervals.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import intervals as iv  # noqa: E402
from src.metrics import event_f1  # noqa: E402
from src.panel import counts, scores, shift_hits  # noqa: E402

rng = np.random.default_rng(0)
for _ in range(200):
    n = 120
    pred, y, vol = rng.random(n) < 0.1, rng.random(n) < 0.08, rng.random(n) < 0.3
    block = np.repeat(np.arange(6), 20)
    t = iv.month_counts(pred, y, vol, block, 6)
    c = counts(pred, y, vol)
    assert dict(zip(iv.COLS, t.sum(axis=0))) == {k: c[k] for k in iv.COLS}              # blocks add up to the whole
    assert np.isclose(iv.event_f1(t.sum(axis=0)), event_f1(pred, y)["f1"])
    assert np.isclose(iv.alarms(t.sum(axis=0), "volatile"), scores(c)["false_alarms_volatile"])
    b, h = iv.beyond_chance(pred, y, block, 6).sum(axis=0), shift_hits(pred, y)
    assert b[1] == h[0] and np.isclose(b[2], h.mean())                                  # per event = all at once

# An event that starts on the last day of a block belongs to that block only.
y, pred = np.zeros(40, bool), np.zeros(40, bool)
y[19:22] = True
pred[21] = True
t = iv.month_counts(pred, y, np.zeros(40, bool), np.repeat([0, 1], 20), 2)
assert t[0, :2].tolist() == [1, 1] and t[1, :2].tolist() == [0, 0] and t[1, 2:4].tolist() == [1, 1]

# Days in neither regime leave the false-alarm counts and nothing else.
out = iv.month_counts(pred, y, np.zeros(40, bool), np.repeat([0, 1], 20), 2, neither=np.arange(40) < 20)
assert out[0, 4] == 0 and out[1, 4] == 18 and (out[:, :4] == t[:, :4]).all()

# Weights of one give back the plain sums, and both sides together multiply.
tab = rng.integers(0, 5, (3, 4, len(iv.COLS))).astype(float)
one = lambda k: np.ones((1, k))
assert np.allclose(iv.resampled(tab, one(3), one(4)), tab.sum((0, 1)))
assert np.allclose(iv.resampled(tab, one(3), None), tab.sum((0, 1))) and np.allclose(iv.resampled(tab, None, one(4)), tab.sum((0, 1)))
ws, wb = np.array([[2., 0, 1]]), np.array([[0., 3, 1, 0]])
assert np.allclose(iv.resampled(tab, ws, wb)[0], sum(ws[0, i] * wb[0, j] * tab[i, j] for i in range(3) for j in range(4)))
w = iv.draw_weights(7, 500, rng)
assert (w.sum(axis=1) == 7).all() and w.shape == (500, 7)

k, n = iv.number(["2024-03-11", "2024-03-31", "2024-04-01", "2025-01-02"], "M")
assert k.tolist() == [0, 0, 1, 2] and n == 3
print("all checks passed")
