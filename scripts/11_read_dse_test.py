"""Apply the reading rules of thesis Section 4.5 to the saved results of the DSE test run.

Reads only the CSV files that scripts/03_transfer.py wrote to reports/transfer/DSEX/. Nothing is
trained or scored again. The rules are in config.yaml under test_reading, fixed before the run.

    python scripts/11_read_dse_test.py      # writes reports/transfer/DSEX/reading.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "transfer" / "DSEX"
rule = yaml.safe_load((ROOT / "config.yaml").read_text())["test_reading"]
BASE = ["threshold rule", "magnitude", "linear AE", "isolation forest"]

inj = {"all": pd.read_csv(OUT / "results_per_seed.csv"),
       "without floor price": pd.read_csv(OUT / "results_without_floor_days.csv")}
real = pd.read_csv(OUT / "real_labels_per_seed.csv")
known = real[real.source == "known events"]
reg = pd.read_csv(OUT / "regimes.csv")


def stat(df, setting, inp, col):
    """Mean over seeds and its standard error (0 for a detector without seeds)."""
    x = df[(df.setting == setting) & (df.input == inp)][col]
    assert len(x), (setting, inp)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def lead(df, a, b, col):
    """How far detector `a` is ahead of `b`, both (setting, input), and the standard error of the difference."""
    (ma, sa), (mb, sb) = stat(df, *a, col), stat(df, *b, col)
    return ma, mb, ma - mb, float(np.hypot(sa, sb))


def verdict(diff, se, kind):
    big = (diff >= rule["min_f1_gap"] and diff > 2 * se) if kind == "f1" else diff >= rule["min_event_gap"]
    small = (-diff >= rule["min_f1_gap"] and -diff > 2 * se) if kind == "f1" else -diff >= rule["min_event_gap"]
    return "ahead" if big else "behind" if small else "no difference"


rows = []
for main, inputs in ((True, rule["main_inputs"]), (False, ["raw", "std"])):
    for days in ("all", "without floor price"):
        for labels, df, col, kind in (("injected", inj[days], "event_f1", "f1"),
                                      ("known events", known[known.days == days], "excess", "events")):
            raw, std = inputs
            pairs = [("H1 standardized vs raw", ("target-only", std), ("target-only", raw))]
            for i in inputs:
                ret_only = i.split("+")[0]
                cand = [(b, ret_only if b == "threshold rule" else i) for b in BASE]
                best = max(cand, key=lambda c: stat(df, *c, col)[0])
                pairs += [("H2 zero-shot vs best baseline", ("zero-shot", i), best),
                          ("H2 fine-tuned vs zero-shot", ("fine-tuned", i), ("zero-shot", i)),
                          ("DSE-only vs best baseline", ("target-only", i), best)]
            for name, a, b in pairs:
                ma, mb, d, se = lead(df, a, b, col)
                rows.append({"question": name, "labels": labels, "days": days, "main": main,
                             "a": " / ".join(a), "b": " / ".join(b), "a_mean": ma, "b_mean": mb, "difference": d, "se": se,
                             "verdict": verdict(d, se, kind)})
r = pd.DataFrame(rows)
r.to_csv(OUT / "reading.csv", index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 40)
for (main, labels, days), g in r.groupby(["main", "labels", "days"], sort=False):
    print(f"\n[{'main inputs' if main else 'returns alone'} | {labels} | {days}]")
    print(g[["question", "a", "b", "a_mean", "b_mean", "difference", "se", "verdict"]].round(3).to_string(index=False))

print("\n[H1, second part] false-alarm rate of the DSE-only autoencoder by regime, injected copy")
print(reg[reg.setting == "target-only"].pivot(index="regime", columns="input", values="false_alarm_rate").round(4).to_string())
m = inj["all"].groupby(["setting", "input"], sort=False)[["event_f1", "f1_pa", "point_f1"]].mean()
m["pa_minus_event"] = m.f1_pa - m.event_f1
print("\n[H3] point-adjusted against event-based F1, injected events\n", m.round(3).to_string())
print(f"point-adjusted is higher for {(m.pa_minus_event > 0).sum()} of {len(m)} detectors")
