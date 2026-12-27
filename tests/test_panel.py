"""Made-up cases with known answers for src/panel.py and src/stocks.py. No market data needed.

    python tests/test_panel.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import against_chance  # noqa: E402
from src.panel import bootstrap, counts, cut_series, frozen, limits, notice_days, scores, shift_hits  # noqa: E402
from src.stocks import bonus_days, corrected  # noqa: E402

days = pd.bdate_range("2020-01-01", periods=60)
B = lambda s: np.array([c == "x" for c in s])

# a run of 10 equal closes is frozen, 9 are not; a missing day does not break a run
c = pd.Series(np.arange(60.0) + 100, index=days)
c.iloc[10:20] = 50; c.iloc[30:39] = 60; c.iloc[45:56] = 70; c.iloc[50] = np.nan
f = frozen(c, 10)
assert f.iloc[10:20].all() and not f.iloc[30:39].any() and f.iloc[45:50].all() and f.iloc[51:56].all() and f.sum() == 20

# no return crosses a cut, and pos counts days since the cut
cut = pd.Series(False, index=days); cut.iloc[20:25] = True
p = pd.Series(np.exp(np.arange(60) / 100), index=days)
d = cut_series(p, cut)
assert np.allclose(d.ret, 1.0) and days[25] not in d.index and days[0] not in d.index and len(d) == 60 - 5 - 2
assert d.pos[days[26]] == 1 and d.pos[days[59]] == 34 and d.pos[days[19]] == 19

# price limits: the band follows the previous close, a narrower lower limit applies inside its dates only
spec = {"price_limits": [[200, .10], [500, .0875], [1e9, .0375]], "lower_limits": [["2020-01-06", "2020-01-07", .02]]}
L = limits(pd.Series([200.0, 200.1, 100, 6000], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])), spec)
assert np.allclose(np.expm1(L.hi / 100), [.10, .0875, .10, .0375]) and np.allclose(np.expm1(L.lo / 100), [-.10, -.0875, -.02, -.02])

# a 10% bonus on day 30 is found and undone; a one-day error in the adjusted file is not a bonus
true = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, .01, 60))), index=days)
raw = true.copy(); raw.iloc[30:] /= 1.1
adj = true / 1.1; adj.iloc[40] *= 1.03
b = bonus_days(raw, adj)
assert len(b) == 1 and b.day[0] == days[30] and abs(b.factor[0] - 1.1) < 1e-9 and np.allclose(corrected(raw, b), true)

# counts and pooled scores by hand: 2 events, 1 hit; 3 segments, 1 good; volatile = second half
y, q = B("..xxx.....x......"), B(".x.x......... .x.".replace(" ", "."))
v = np.arange(17) >= 9
k = counts(q, y, v)
assert (k["events"], k["hit"], k["segments"], k["good"]) == (2, 1, 3, 1) and (k["tp"], k["fp"], k["fn"]) == (1, 2, 3)
assert (k["pa_tp"], k["pa_fp"], k["pa_fn"]) == (3, 2, 1) and (k["false_calm"], k["normal_calm"], k["false_volatile"], k["normal_volatile"]) == (1, 6, 1, 7)
assert (k["events_calm"], k["hit_calm"], k["events_volatile"], k["hit_volatile"]) == (1, 1, 1, 0)
s = scores(k)
assert abs(s["event_f1"] - 2 * (1 / 3) * .5 / (1 / 3 + .5)) < 1e-12 and abs(s["point_f1"] - 2 / 7) < 1e-12 and abs(s["f1_pa"] - 6 / 9) < 1e-12

# bootstrap: identical stocks give no spread; a detector equal to another gives a zero difference in every draw
rows = [{"setting": a, "input": "raw", "seed": sd, "stock": st, **counts(q if (a != "C" or i % 2) else ~q, y, v)}
        for a in "ABC" for sd in (0, 1) for i, st in enumerate("pqrs")]
bs = bootstrap(pd.DataFrame(rows), 500, 1)
assert np.ptp(bs[("A", "raw")]["event_f1"]) < 1e-12 and np.allclose(bs[("A", "raw")]["event_f1"], s["event_f1"])
assert np.ptp(bs[("C", "raw")]["event_f1"]) > 0 and np.allclose(bs[("A", "raw")]["flags"], bs[("B", "raw")]["flags"])

# notices caught: the shift count agrees with the one used for the index, and with a count by hand
rng = np.random.default_rng(3)
for _ in range(200):
    n = int(rng.integers(30, 80))
    pr, lab = rng.random(n) < .1, rng.random(n) < .08
    h, ref = shift_hits(pr, lab), against_chance(pr, lab)
    if lab.any():
        assert h[0] == ref["caught"] and abs(h.mean() - ref["expected"]) < 1e-12 and abs((h >= h[0]).mean() - ref["p_shift"]) < 1e-12
h = shift_hits(B("x...."), B("xx..."))          # one flag, one two-day event, five shifts: two of them hit
assert h[0] == 1 and h.sum() == 2

# notice days: the notice and the next trading day; nothing if the notice itself is not scored; the
# second day is dropped if it is not scored
cal = days[:30]
got = notice_days(cal[5:20], [cal[7], cal[3], cal[19]], cal)
assert list(np.flatnonzero(got)) == [2, 3, 14]
got = notice_days(cal[[5, 6, 9]], [cal[6]], cal)
assert list(np.flatnonzero(got)) == [1]
try:
    notice_days(cal, [pd.Timestamp("2020-01-04")], cal)
    raise SystemExit("a Saturday was accepted as a trading day")
except KeyError:
    pass
print("all cases pass")
