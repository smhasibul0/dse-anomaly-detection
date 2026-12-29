"""Score one DSE trading day, after the market has closed. Needs Python only, no other packages.

    python scripts/daily_detector.py day 2027-01-31 --close 5123.45 --volume 412345678
    python scripts/daily_detector.py warm-up dsex.csv --until 2027-01-28      # once, before the first day
    python scripts/daily_detector.py status

The folder data/interim/daily/ keeps the state and the log of every scored day. Both hold DSE data and
stay out of git. `day` prints one line, or JSON with --json, for a job that sends the alarm on.
Exit code 0: scored. 2: refused, nothing changed, the reason is printed.

No day after 2022 is scored until daily.start is set in config.yaml. Set it only when the rules of the
fresh test are written down: from that date every scored day is part of that test.
"""
import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.daily import DHAKA, Refused, advance, check_day, score, sentence  # noqa: E402

LOG = ["date", "close", "volume", "ret", "sigma", "z", "volume_ratio", "volume_input", "return_part",
       "volume_part", "score", "limit", "alarm", "closed_before", "confirmed", "run_at"]


def save_state(path: Path, state: dict) -> None:
    """Write next to the old file, then swap, so that a crash leaves either the old or the new state."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, path)


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def add_to_log(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, LOG)
        if new:
            w.writeheader()
        w.writerow({k: "" if row[k] is None else row[k] for k in LOG})


def load_state(folder: Path) -> dict:
    p = folder / "state.json"
    if not p.exists():
        raise Refused("There is no saved state yet. Run warm-up first.")
    state = json.loads(p.read_text())
    # A run that stopped after saving the state but before writing the log is completed here.
    row = state.get("last_row")
    if row and row["date"] not in {r["date"] for r in read_log(folder / "log.csv")[-1:]}:
        add_to_log(folder / "log.csv", row)
    return state


def run_day(a, s: dict) -> dict:
    state = load_state(a.folder)
    volume = None if a.no_volume else a.volume
    if volume is None and not a.no_volume:
        raise Refused("Give the day's volume with --volume, or say --no-volume.")
    if a.day == state["date"] and state.get("last_row"):
        r = state["last_row"]
        if (r["close"], r["volume"]) == (a.close, volume):
            return r                                                      # the same run twice changes nothing
        raise Refused(f"{a.day} has been scored already, with other numbers. A scored day is not changed.")
    check_day(state, s, a.day, a.close, volume, a.closed, a.confirm)
    new, row = advance(state, s, a.close, volume, a.day)
    row = score(row, s) | {"close": a.close, "volume": volume, "closed_before": a.closed, "confirmed": a.confirm,
                           "run_at": datetime.now(DHAKA).isoformat(timespec="seconds")}
    save_state(a.folder / "state.json", new | {"last_row": row})
    add_to_log(a.folder / "log.csv", row)
    return row


def warm_up(a, s: dict) -> str:
    """Bring the state up to --until without scoring: no score is calculated, printed or saved."""
    p = a.folder / "state.json"
    if p.exists():
        raise Refused(f"{p} exists already. A running detector is not warmed up again.")
    with a.file.open(newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r[a.close_column] and float(r[a.close_column]) > 0), key=lambda r: r["date"])
    first = s["first_state"]
    state, n = {k: first[k] for k in ("date", "ret", "z", "log_var")}, 0
    before = [r for r in rows if r["date"] <= first["date"]]
    if not before or before[-1]["date"] != first["date"]:
        raise Refused(f"The file has to contain {first['date']}, the last training day, and the 20 days before it.")
    log = lambda r: math.log(float(r[a.volume_column])) if r[a.volume_column] and float(r[a.volume_column]) > 0 else None
    state |= {"close": float(before[-1][a.close_column]), "log_volumes": [log(r) for r in before[-s["volume"]["baseline_days"]:]]}
    for r in rows:
        if first["date"] < r["date"] <= a.until:
            v = log(r)
            state, _ = advance(state, s, float(r[a.close_column]), None if v is None else float(r[a.volume_column]), r["date"])
            n += 1
    a.folder.mkdir(parents=True, exist_ok=True)
    save_state(p, state)
    return f"State ready up to {state['date']} ({n} days after the training data). Nothing was scored."


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, default=ROOT / "data" / "interim" / "daily")
    ap.add_argument("--settings", type=Path, default=ROOT / "daily" / "settings.json")
    sub = ap.add_subparsers(dest="what", required=True)
    d = sub.add_parser("day", help="score one day")
    d.add_argument("day", help="for example 2027-01-31")
    d.add_argument("--close", type=float, required=True, help="DSEX closing value")
    d.add_argument("--volume", type=float, help="shares traded on the DSE that day")
    d.add_argument("--no-volume", action="store_true", help="the source has no volume: keep the state going, score nothing")
    d.add_argument("--closed", action="store_true", help="the weekdays missing since the last day were holidays")
    d.add_argument("--confirm", action="store_true", help="an unusual close or volume has been checked")
    d.add_argument("--json", action="store_true")
    w = sub.add_parser("warm-up", help="bring the state up to date from a price file, without scoring")
    w.add_argument("file", type=Path)
    w.add_argument("--until", required=True)
    w.add_argument("--close-column", default="DSEX Index")
    w.add_argument("--volume-column", default="Total Volume")
    sub.add_parser("status", help="last day on file and whether scoring is allowed")
    a = ap.parse_args(argv)
    s = json.loads(a.settings.read_text())
    try:
        if a.what == "day":
            r = run_day(a, s)
            print(json.dumps(r) if a.json else sentence(r))
        elif a.what == "warm-up":
            print(warm_up(a, s))
        else:
            st, log = load_state(a.folder), read_log(a.folder / "log.csv")
            print(f"Last day on file: {st['date']}. Days scored: {len(log)}, alarms: {sum(r['alarm'] == 'True' for r in log)}. "
                  f"Start date: {s['start'] or 'not set, later days are locked'}.")
    except Refused as e:
        print(json.dumps({"refused": str(e)}) if getattr(a, "json", False) else f"REFUSED: {e}", file=sys.stdout if getattr(a, "json", False) else sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
