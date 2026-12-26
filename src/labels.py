"""Real labels for scoring detectors on the clean series (thesis Section 3.7).

known events   labels/dse_event_groups.csv, written by scripts/08_event_labels.py
statistical    days on which the standardized residual passes the two-sided Student-t cut-off
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.garch import std_t_threshold

GROUPS = Path(__file__).resolve().parents[1] / "labels" / "dse_event_groups.csv"


def known_event_days(days: pd.DatetimeIndex, with_reports: bool = False) -> np.ndarray:
    """True on the labelled days of known market events. `with_reports` adds the days that the
    press reported as record or multi-year moves, which are kept out of the main list."""
    g = pd.read_csv(GROUPS, parse_dates=["first_day", "last_day"])
    g = g[g["list"] == ("with market reports" if with_reports else "main")]
    out = np.zeros(len(days), dtype=bool)
    for e in g.itertuples():
        out |= (days >= e.first_day) & (days <= e.last_day)
    return out


def real_labels(m, days: pd.DatetimeIndex, tail_prob: float, known_events: bool) -> dict:
    """Label arrays by source for the given days of market `m`."""
    z = m.inputs["std"].reindex(days).to_numpy()
    out = {"statistical": np.abs(z) > std_t_threshold(m.nu, tail_prob)}
    if known_events:
        out = {"known events": known_event_days(days),
               "known events and market reports": known_event_days(days, with_reports=True)} | out
    return out
