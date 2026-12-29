"""Made-up cases for the daily detector (no DSE data).   python tests/test_daily.py"""
import csv
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import daily  # noqa: E402
from src.volume import deviation  # noqa: E402

S = json.loads((ROOT / "daily" / "settings.json").read_text())
assert S["start"] is None, "these cases assume that the later days are still locked"
rng = np.random.default_rng(0)

# A made-up market: 400 trading days from Sunday to Thursday, with some very large moves.
days = [d for d in pd.date_range("2021-03-07", periods=600) if d.dayofweek not in daily.WEEKEND][:400]
r = pd.Series(rng.standard_t(4, 400) * 0.7, index=days)
r.iloc[[60, 150, 151, 300]] = [9.5, -9.8, 9.0, -7.0]
volume = pd.Series(np.round(np.exp(19 + 0.4 * rng.standard_normal(400))), index=days)
volume.iloc[[90, 91, 200]] = np.nan
close = 5000 * np.exp(r.cumsum() / 100)

# ---- the recursion against `arch` and the thesis volume code ----
p = S["volatility"]
par = [p["const"], p["ar1"], p["omega"], p["alpha"], p["gamma"], p["beta"], 5.0]
full = arch_model(r, mean="AR", lags=1, vol="EGARCH", p=1, o=1, q=1, dist="t").fix(par)
k = 40
state = {"date": f"{days[k]:%Y-%m-%d}", "close": close.iloc[k], "ret": r.iloc[k], "z": full.std_resid.iloc[k],
         "log_var": 2 * np.log(full.conditional_volatility.iloc[k]),
         "log_volumes": [None if np.isnan(x) else float(np.log(x)) for x in volume.iloc[k - 19:k + 1]]}
start, rows = state, []
for t in days[k + 1:]:
    state, row = daily.advance(state, S, float(close[t]), None if np.isnan(volume[t]) else float(volume[t]), f"{t:%Y-%m-%d}")
    rows.append(daily.score(row, S))
got = pd.DataFrame(rows, index=days[k + 1:])
assert np.allclose(got.sigma, full.conditional_volatility.iloc[k + 1:], rtol=1e-9)
assert np.allclose(got.z, full.std_resid.iloc[k + 1:], rtol=1e-9)
want = (deviation(volume, 20, 15).iloc[k + 1:] - S["volume"]["mean"]) / S["volume"]["sd"]
assert np.allclose(got.volume_input.astype(float), want, rtol=1e-9, equal_nan=True) and want.isna().sum() == 3
assert got.score.isna().sum() == 3 and got.alarm[got.score.isna()].isna().all() and got.alarm.eq(True).sum() > 3

# Too few volumes among the last 20 days: no volume input.
few = start | {"log_volumes": [None] * 6 + start["log_volumes"][6:]}
assert daily.advance(few, S, 5000.0, 1e8, "x")[1]["volume_input"] is None

# ---- what a day has to pass ----
sun = {"date": "2022-01-02", "close": 5000.0, "ret": 0.1, "z": 0.1, "log_var": -0.5, "log_volumes": [float(np.log(1e8))] * 20}
late = datetime(2022, 6, 1, 18, 0, tzinfo=daily.DHAKA)


def refused(why, day, c=5010.0, v=1.1e8, now=late, s=S, **kw):
    try:
        daily.check_day(sun, s, day, c, v, now=now, **kw)
    except daily.Refused as e:
        assert why in str(e), (why, str(e))
        return True
    raise AssertionError(f"not refused: {why}")


daily.check_day(sun, S, "2022-01-03", 5010.0, 1.1e8, now=late)
refused("not a date", "03-01-2022")
refused("not a date", "20220103")
refused("had not closed", "2022-01-03", now=datetime(2022, 1, 3, 14, 29, tzinfo=daily.DHAKA))
daily.check_day(sun, S, "2022-01-03", 5010.0, 1.1e8, now=datetime(2022, 1, 3, 14, 30, tzinfo=daily.DHAKA))
refused("not after the last day", "2022-01-02")
refused("not after the last day", "2021-12-30")
refused("above zero", "2022-01-03", c=0.0)
refused("above zero", "2022-01-03", c=float("nan"))
refused("above zero", "2022-01-03", v=0.0)
refused("same as on", "2022-01-03", c=5000.0, v=1e8)
refused("Mon 2022-01-03, Tue 2022-01-04", "2022-01-05")
daily.check_day(sun, S, "2022-01-05", 5010.0, 1.1e8, closed=True, now=late)
refused("is a Friday", "2022-01-07", closed=True)
refused("moved -90.0%", "2022-01-03", c=501.0)
refused("times its 20-day average", "2022-01-03", v=1.1e8 / 1000)
daily.check_day(sun, S, "2022-01-03", 501.0, 1.1e5, confirm=True, now=late)
refused("no start date", "2023-01-02", closed=True)
refused("no start date", "2026-12-29", closed=True, now=datetime(2027, 1, 1, tzinfo=daily.DHAKA))
opened = S | {"start": "2027-01-03"}
refused("starts on 2027-01-03", "2026-12-31", closed=True, s=opened, now=datetime(2027, 6, 1, tzinfo=daily.DHAKA))
daily.check_day(sun, opened, "2027-01-03", 5010.0, 1.1e8, closed=True, now=datetime(2027, 6, 1, tzinfo=daily.DHAKA))

# ---- the script itself, on made-up prices that start from the frozen first state ----
f0 = S["first_state"]["date"]
hist = [d for d in pd.date_range("2020-12-01", f0) if d.dayofweek not in daily.WEEKEND]
later = [d for d in pd.date_range("2020-12-31", periods=60) if d.dayofweek not in daily.WEEKEND]
idx = hist + later
px = 5000 * np.exp(rng.normal(0, 0.008, len(idx)).cumsum())
vo = np.round(np.exp(19 + 0.3 * rng.standard_normal(len(idx))))
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    with (tmp / "p.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "DSEX Index", "Total Volume"])
        w.writerows([f"{d:%Y-%m-%d}", repr(float(a)), int(b)] for d, a, b in zip(idx, px, vo))

    def tool(folder, *a):
        q = subprocess.run([sys.executable, "-S", str(ROOT / "scripts" / "daily_detector.py"), "--folder", str(tmp / folder), *a],
                           capture_output=True, text=True)
        return q.returncode, (q.stdout + q.stderr).strip()

    def one(folder, i, *extra):
        return tool(folder, "day", f"{idx[i]:%Y-%m-%d}", "--close", repr(float(px[i])), "--volume", str(int(vo[i])), *extra)

    n = len(hist)
    assert tool("a", "status")[0] == 2                                                     # nothing without a state
    code, text = tool("a", "warm-up", str(tmp / "p.csv"), "--until", f0)
    assert code == 0 and "(0 days" in text and "Nothing was scored" in text
    assert tool("a", "warm-up", str(tmp / "p.csv"), "--until", f0)[0] == 2                 # never twice
    for i in range(n, n + 20):
        assert one("a", i)[0] == 0
    # Warm-up over the same days gives the same next score as scoring them.
    assert tool("b", "warm-up", str(tmp / "p.csv"), "--until", f"{idx[n + 19]:%Y-%m-%d}")[0] == 0
    a, b = (json.loads(one(x, n + 20, "--json")[1]) for x in "ab")
    assert a["score"] == b["score"] and not (tmp / "b" / "log.csv").read_text().count("\n") > 2

    # The same day twice: same answer, one line in the log. Other numbers for a scored day: refused.
    log = lambda x: (tmp / x / "log.csv").read_text().splitlines()
    m = len(log("a"))
    assert one("a", n + 20)[0] == 0 and len(log("a")) == m
    code, text = tool("a", "day", f"{idx[n + 20]:%Y-%m-%d}", "--close", "5000", "--volume", "100000000")
    assert code == 2 and "already" in text and len(log("a")) == m

    # A refused day changes nothing.
    before = (tmp / "a" / "state.json").read_bytes()
    assert one("a", n + 23)[0] == 2 and tool("a", "day", "2026-12-29", "--close", "5000", "--volume", "1e8")[0] == 2
    assert (tmp / "a" / "state.json").read_bytes() == before and len(log("a")) == m

    # A crash after the state was saved and before the log was written: the next run completes the log.
    lines = log("a")
    (tmp / "a" / "log.csv").write_text("\n".join(lines[:-1]) + "\n")
    assert one("a", n + 21)[0] == 0 and log("a")[:-1] == lines and len(log("a")) == m + 1

    # A day without volume keeps the state going and gives no score.
    code, text = tool("a", "day", f"{idx[n + 22]:%Y-%m-%d}", "--close", repr(float(px[n + 22])), "--no-volume")
    assert code == 0 and "NOT SCORED" in text and one("a", n + 23)[0] == 0
    assert tool("a", "day", f"{idx[n + 24]:%Y-%m-%d}", "--close", "5000")[0] == 2           # forgotten volume
    assert "Days scored" in tool("a", "status")[1]
print("daily detector: all cases passed")
