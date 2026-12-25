"""Turn the known-event list into labelled trading days (docs/labeling_rules.md, section 2).

Reads labels/dse_events.csv and the DSEX trading calendar. Only dates are used: no price,
return, volume or detector output is read, so the labels cannot depend on them.

    python scripts/08_event_labels.py     # writes labels/dse_event_days.csv and labels/dse_event_groups.csv
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import RAW  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
cal = pd.read_csv(RAW / "dse" / "dsex.csv", usecols=["date", "DSEX Index"], parse_dates=["date"])
cal = pd.DatetimeIndex(cal.loc[cal["DSEX Index"] > 0, "date"].sort_values())
sp = cfg["splits"]["dse"]


def block(d):
    return "train" if d <= pd.Timestamp(sp["train_end"]) else "val" if d <= pd.Timestamp(sp["val_end"]) else "test"


def floor(d):
    return any(pd.Timestamp(a) <= d <= pd.Timestamp(b) for a, b in cfg["regimes"]["dse_floor_price"])


ev = pd.read_csv(ROOT / "labels" / "dse_events.csv", parse_dates=["event_date"], keep_default_na=False)
assert ev.id.is_unique and ev.after_close.isin(["yes", "no"]).all() and (ev.source.str.startswith("http")).all()
rows = []
for e in ev.itertuples():
    i = cal.searchsorted(e.event_date, side="right" if e.after_close == "yes" else "left")
    if i >= len(cal):
        sys.exit(f"{e.id}: no trading day after {e.event_date.date()}")
    n = 1 if e.type == "market_report" else 2
    rows.append({"id": e.id, "type": e.type, "event": e.event, "event_date": e.event_date.date(), "reaction_day": cal[i].date(),
                 "last_day": cal[min(i + n - 1, len(cal) - 1)].date(), "pos": i, "end": min(i + n - 1, len(cal) - 1),
                 "block": block(cal[i]), "floor_price": floor(cal[i])})
d = pd.DataFrame(rows).sort_values(["pos", "end"]).reset_index(drop=True)
d.drop(columns=["pos", "end"]).to_csv(ROOT / "labels" / "dse_event_days.csv", index=False)


def groups(x):
    """Join events whose labelled days overlap or follow each other directly."""
    out = []
    for e in x.itertuples():
        if out and e.pos <= out[-1]["end"] + 1:
            out[-1]["end"] = max(out[-1]["end"], e.end)
            out[-1]["ids"].append(e.id)
        else:
            out.append({"start": e.pos, "end": e.end, "ids": [e.id]})
    return pd.DataFrame([{"first_day": cal[g["start"]].date(), "last_day": cal[g["end"]].date(), "days": g["end"] - g["start"] + 1,
                          "events": " ".join(g["ids"]), "block": block(cal[g["start"]]), "floor_price": floor(cal[g["start"]])} for g in out])


main, full = groups(d[d.type != "market_report"]), groups(d)
pd.concat([main.assign(list="main"), full.assign(list="with market reports")]).to_csv(ROOT / "labels" / "dse_event_groups.csv", index=False)
print(d[["id", "type", "event_date", "reaction_day", "last_day", "block", "floor_price", "event"]].to_string(index=False))
for name, g in (("main list", main), ("with market reports", full)):
    t = g.groupby("block").agg(events=("days", "size"), days=("days", "sum"), in_floor_period=("floor_price", "sum")).reindex(["train", "val", "test"])
    print(f"\n[{name}]\n{t.to_string()}")
gap = (pd.DatetimeIndex(d.reaction_day) - pd.DatetimeIndex(d.event_date)).days
print("\nreaction more than 4 calendar days after the event:", d.id[gap > 4].tolist())
