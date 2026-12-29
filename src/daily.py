"""The magnitude score on volatility-adjusted returns and volume, one trading day at a time.

This is the "std+vol" magnitude score of the thesis (Sections 3.6 to 3.8), written so that it needs
one new day's close and volume and a small saved state instead of the whole price history. Every
number it uses was fixed on training and validation data by scripts/19_daily_replay.py and is read
from daily/settings.json. Only the standard library is needed.

    state    what has to be remembered from one day to the next: last close, last return, last
             residual, last volatility and the last 20 log volumes. It holds DSE data: keep it private.
    advance  moves the state forward by one day and gives the two inputs of that day
    score    turns the two inputs into a score; above the alarm limit is an alarm
"""
import math
from datetime import date, datetime, timedelta, timezone

DHAKA = timezone(timedelta(hours=6))
WEEKEND = (4, 5)                       # Friday and Saturday
ABS_MEAN = math.sqrt(2 / math.pi)      # the constant that `arch` uses in its EGARCH


class Refused(ValueError):
    """The day cannot be scored as given. Nothing has been changed."""


def advance(state: dict, s: dict, close: float, volume: float | None, day: str):
    """One step of the AR(1) mean, the EGARCH(1,1,1) volatility and the volume average.

    The volatility of a day depends on earlier days only. Without a volume the state still moves
    on, but the day has no volume input."""
    p, v = s["volatility"], s["volume"]
    ret = s["returns_scale"] * math.log(close / state["close"])
    log_var = p["omega"] + p["alpha"] * (abs(state["z"]) - ABS_MEAN) + p["gamma"] * state["z"] + p["beta"] * state["log_var"]
    sigma = math.exp(log_var / 2)
    z = (ret - p["const"] - p["ar1"] * state["ret"]) / sigma

    past = [x for x in state["log_volumes"] if x is not None]
    lv = math.log(volume) if volume else None
    dev = lv - math.fsum(past) / len(past) if lv is not None and len(past) >= v["min_days"] else None
    row = {"date": day, "ret": ret, "sigma": sigma, "z": z,
           "volume_ratio": None if dev is None else math.exp(dev),
           "volume_input": None if dev is None else (dev - v["mean"]) / v["sd"]}
    new = {"date": day, "close": close, "ret": ret, "z": z, "log_var": log_var,
           "log_volumes": (state["log_volumes"] + [lv])[-v["baseline_days"]:]}
    return new, row


def score(row: dict, s: dict) -> dict:
    """Each squared input divided by its training mean, added up."""
    if row["volume_input"] is None:
        return row | {"return_part": None, "volume_part": None, "score": None, "limit": s["score"]["limit"], "alarm": None}
    a = row["z"] ** 2 / s["score"]["return_mean"]
    b = row["volume_input"] ** 2 / s["score"]["volume_mean"]
    return row | {"return_part": a, "volume_part": b, "score": a + b, "limit": s["score"]["limit"],
                  "alarm": a + b > s["score"]["limit"]}


def weekdays_between(a: date, b: date) -> list[date]:
    """Sundays to Thursdays after `a` and before `b`."""
    return [d for i in range(1, (b - a).days) if (d := a + timedelta(days=i)).weekday() not in WEEKEND]


def check_day(state: dict, s: dict, day: str, close: float, volume: float | None,
              closed: bool = False, confirm: bool = False, now: datetime | None = None) -> None:
    """Raise Refused if the numbers look wrong or the day may not be scored.

    `closed` says that the weekdays missing since the last day were market holidays; `confirm`
    says that an unusual close or volume has been checked."""
    c = s["checks"]
    try:
        d = date.fromisoformat(day)
        if day != d.isoformat():
            raise ValueError
    except ValueError:
        raise Refused(f"'{day}' is not a date in the form 2027-01-31.") from None
    if not may_score(s, day):
        raise Refused(f"{day} may not be scored: " + (f"scoring starts on {s['start']}." if s["start"] else
                      "no start date is set (daily.start in config.yaml). Write the rules of the fresh test first."))
    last = date.fromisoformat(state["date"])
    now = now or datetime.now(DHAKA)
    shut = datetime.combine(d, datetime.strptime(c["market_close"], "%H:%M").time(), DHAKA)
    if now < shut:
        raise Refused(f"The market had not closed on {day} yet. Wait until {c['market_close']} Dhaka time: "
                      "the detector needs the volume of the whole day.")
    if d <= last:
        raise Refused(f"{day} is not after the last day on file, {state['date']}.")
    if not (math.isfinite(close) and close > 0):
        raise Refused("The close has to be a number above zero.")
    if volume is not None and not (math.isfinite(volume) and volume > 0):
        raise Refused("The volume has to be a number above zero. If the source has none, say so with --no-volume.")
    lv = state["log_volumes"][-1]
    if close == state["close"] and volume is not None and lv is not None and math.isclose(math.log(volume), lv, rel_tol=1e-12):
        raise Refused(f"Close and volume are the same as on {state['date']}. The source probably still shows the "
                      "earlier day, for example because the market was closed.")
    gap = weekdays_between(last, d)
    if gap and not closed:
        raise Refused(f"No data for {', '.join(f'{x:%a %Y-%m-%d}' for x in gap)}. If the market was open, enter those days first. "
                      "If it was closed, run this day again with --closed.")
    if not confirm:
        if d.weekday() in WEEKEND:
            raise Refused(f"{day} is a {d:%A}, when the DSE is normally closed. Check the date, then add --confirm.")
        move = 100 * (close / state["close"] - 1)
        if abs(move) > c["max_move"]:
            raise Refused(f"The index would have moved {move:+.1f}% since {state['date']}. Check the close, then add --confirm.")
        past = [x for x in state["log_volumes"] if x is not None]
        if volume is not None and past:
            ratio = math.exp(math.log(volume) - math.fsum(past) / len(past))
            if not 1 / c["max_volume_ratio"] < ratio < c["max_volume_ratio"]:
                raise Refused(f"The volume is {ratio:.3g} times its 20-day average. Check it (and its unit), then add --confirm.")


def may_score(s: dict, day: str) -> bool:
    """Replay days (training and validation data) always; later days only from the agreed start date."""
    return day <= s["replay_until"] or bool(s["start"] and day >= s["start"])


def sentence(r: dict) -> str:
    """One line for a person."""
    move = f"Index return {r['ret']:+.2f}%, {abs(r['z']):.1f} times its usual size"
    if r["score"] is None:
        return f"{r['date']}: NOT SCORED, volume is missing. {move}."
    word = "ALARM" if r["alarm"] else "no alarm"
    why = f" Mostly from the {'return' if r['return_part'] > r['volume_part'] else 'volume'}." if r["alarm"] else ""
    return (f"{r['date']}: {word}. Score {r['score']:.2f}, limit {r['limit']:.2f}.{why} {move}; "
            f"volume {r['volume_ratio']:.2f} times its 20-day average.")
