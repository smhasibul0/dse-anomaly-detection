"""Error ranges for both DSE tests that respect days (thesis Section 3.13), from the saved flags.

Nothing is trained, scored or chosen here. Reads reports/transfer/DSEX/ and reports/stocks/test/.
Settings: config.yaml under "intervals", written after both tests had been read.

    python scripts/18_interval_check.py      # writes reports/intervals/

  detectors.csv     event F1 and false alarms on volatile days of every detector, with 95% ranges
  comparisons.csv   the comparisons of both reading rules, with the old verdict and the new ranges
  labels.csv        known events and DSE notices caught beyond chance, with 95% ranges
  coverage.csv      how often each kind of range holds the true false-alarm rate in simulated data
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import intervals as iv  # noqa: E402
from src.panel import notice_days  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
C = cfg["intervals"]
OUT = ROOT / "reports" / "intervals"
KEY = ["setting", "input"]
BASE = ["threshold rule", "magnitude", "linear AE", "isolation forest"]
IDX, STK = ROOT / "reports" / "transfer" / "DSEX", ROOT / "reports" / "stocks" / "test"


def span(x):
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(lo), float(hi)


def simple(inp):
    return [(b, inp.split("+")[0] if b == "threshold rule" else inp) for b in BASE]


def flagged(folder, series, by):
    f = pd.read_csv(folder / "flags.csv", parse_dates=["date"])
    f = f[f.series == series].assign(seed=lambda d: d.seed.fillna(-1))
    return {k: pd.DatetimeIndex(g.date) for k, g in f.groupby(by)}


def runs_of(folder):
    """Every (setting, input) with its seeds, from the saved scores: a seed that flagged nothing still counts."""
    r = pd.read_csv(folder / "results_per_seed.csv").assign(seed=lambda d: d.seed.fillna(-1))
    return {k: sorted(g.seed) for k, g in r.groupby(KEY, sort=False)}, r.set_index(KEY + ["seed"])


# --- one table per detector and seed: stocks x blocks x counts -------------------------------------
def index_tables(every):
    d = pd.read_csv(IDX / "test_days.csv", parse_dates=["date"])
    block, n = iv.number(d.date, every)
    seeds, saved = runs_of(IDX)
    fl, clean = flagged(IDX, "injected", KEY + ["seed"]), flagged(IDX, "clean", KEY + ["seed"])
    inj, known = {}, {}
    for k, ss in seeds.items():
        for s in ss:
            pred = d.date.isin(fl.get((*k, s), [])).to_numpy()
            inj[(*k, s)] = iv.month_counts(pred, d.injected, d.volatile, block, n, d.floor_price)[None]
            p2 = d.date.isin(clean.get((*k, s), [])).to_numpy()
            known[(*k, s)] = iv.beyond_chance(p2, d["known events"].to_numpy(), block, n)[None]
    return seeds, saved, inj, known


def stock_tables(every):
    days = pd.read_csv(STK / "days.csv", parse_dates=["date"])
    allblock, n = iv.number(days.date, every)                      # the same months for every stock
    names = list(dict.fromkeys(days.stock))
    parts = {s: (days.index[days.stock == s], days[days.stock == s]) for s in names}
    notices = pd.read_csv(ROOT / "labels" / "stock_notices.csv", parse_dates=["notice_day"])
    dsex = pd.read_csv(ROOT / "data" / "raw" / "dse" / "dsex.csv", parse_dates=["date"]).drop_duplicates("date")
    cal = pd.DatetimeIndex(dsex[dsex["DSEX Index"].fillna(0) > 0].date.sort_values())
    seeds, saved = runs_of(STK)
    fl, clean = flagged(STK, "injected", KEY + ["seed", "stock"]), flagged(STK, "clean", KEY + ["seed", "stock"])
    inj, known = {}, {}
    lab = {s: notice_days(pd.DatetimeIndex(d.date), notices[notices.stock == s].notice_day, cal) for s, (_, d) in parts.items()}
    for k, ss in seeds.items():
        for sd in ss:
            a, b = [], []
            for s, (i, d) in parts.items():
                blk = allblock[i]
                a.append(iv.month_counts(d.date.isin(fl.get((*k, sd, s), [])).to_numpy(), d.injected, d.volatile, blk, n))
                b.append(iv.beyond_chance(d.date.isin(clean.get((*k, sd, s), [])).to_numpy(), lab[s], blk, n))
            inj[(*k, sd)], known[(*k, sd)] = np.stack(a), np.stack(b)
    return seeds, saved, inj, known


def check(saved, inj):
    """The counts built here must give the saved scores."""
    for k, t in inj.items():
        assert np.isclose(iv.event_f1(t.sum((0, 1))), saved.loc[k, "event_f1"]), k


def over_seeds(seeds, tabs, fn, *w):
    """Point value and draws of a score, averaged over the seeds of each detector."""
    out = {}
    for k, ss in seeds.items():
        point = np.mean([fn(tabs[(*k, s)].sum((0, 1))) for s in ss])
        out[k] = (float(point), np.mean([fn(iv.resampled(tabs[(*k, s)], *w)) for s in ss], axis=0))
    return out


def beyond(c):
    return c[..., 1] - c[..., 2]


def share(c):
    return np.where(c[..., 0] > 0, (c[..., 1] - c[..., 2]) / np.where(c[..., 0] > 0, c[..., 0], 1), 0.0)


def pairs(inputs):
    """(question, a, candidates for b): the comparisons of the two reading rules."""
    raw, std = inputs
    out = [("standardized vs raw", ("local", std), [("local", raw)])]
    for i in inputs:
        out += [("zero-shot vs best simple", ("zero-shot", i), simple(i)), ("fine-tuned vs zero-shot", ("fine-tuned", i), [("zero-shot", i)]),
                ("local vs best simple", ("local", i), simple(i)), ("zero-shot vs local", ("zero-shot", i), [("local", i)])]
    return out


def coverage(runs=600, draws=1000, stocks=20, months=23, days=20):
    """Simulated false alarms: the log-odds of a flag is -3.2 plus a normal term per month that all stocks
    share and one per stock. The truth is the average over many months and stocks."""
    rng, rows = np.random.default_rng(C["seed"]), []
    logit = lambda x: 1 / (1 + np.exp(-x))
    for case, m_sd, s_sd in (("stocks independent", 0.0, 0.5), ("stocks share bad months", 0.8, 0.3)):
        z = rng.normal(size=(2_000_000, 2))
        truth, hit = logit(-3.2 + m_sd * z[:, 0] + s_sd * z[:, 1]).mean(), np.zeros(3)
        for _ in range(runs):
            rate = logit(-3.2 + rng.normal(0, m_sd, months)[None] + rng.normal(0, s_sd, stocks)[:, None])
            t = np.zeros((stocks, months, len(iv.COLS)))
            t[..., 6], t[..., 7] = days, rng.binomial(days, rate)
            ws, wb = iv.draw_weights(stocks, draws, rng), iv.draw_weights(months, draws, rng)
            for j, w in enumerate(((ws, None), (None, wb), (ws, wb))):
                lo, hi = span(iv.alarms(iv.resampled(t, *w), "volatile"))
                hit[j] += lo <= truth <= hi
        rows.append({"case": case, "month_sd": m_sd, "stock_sd": s_sd, "runs": runs, **dict(zip(("stocks", "months", "stocks_and_months"), hit / runs))})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det, comp, lab = [], [], []
    old = {"index": pd.read_csv(IDX / "reading.csv").query("days == 'all' and labels == 'injected'"), "stocks": pd.read_csv(STK / "reading.csv").query("labels == 'injected'")}
    for every in (C["block"], C["check_block"]):
        for test, build, local in (("index", index_tables, "target-only"), ("stocks", stock_tables, "stock-trained")):
            seeds, saved, inj, known = build(every)
            check(saved, inj)
            n_stock, n_block = next(iter(inj.values())).shape[:2]
            rng = np.random.default_rng(C["seed"])
            wb, ws = iv.draw_weights(n_block, C["draws"], rng), iv.draw_weights(n_stock, C["draws"], rng)
            ways = {"months": (None, wb)} if test == "index" else {"stocks": (ws, None), "months": (None, wb), "stocks and months": (ws, wb)}
            for way, w in ways.items():
                f1 = over_seeds(seeds, inj, iv.event_f1, *w)
                fa, fc = (over_seeds(seeds, inj, lambda c, r=r: iv.alarms(c, r), *w) for r in ("volatile", "calm"))
                tag = {"test": test, "block": every, "blocks": n_block, "resampled": way}
                for k in seeds:
                    det.append({**tag, "setting": k[0], "input": k[1], "event_f1": f1[k][0], "f1_low": span(f1[k][1])[0], "f1_high": span(f1[k][1])[1],
                                "false_alarms_volatile": fa[k][0], "fa_low": span(fa[k][1])[0], "fa_high": span(fa[k][1])[1]})
                name = lambda k: (local if k[0] == "local" else k[0], k[1])
                for inputs in (["raw+vol", "std+vol"], ["raw", "std"]):
                    for q, a, cand in pairs(inputs):
                        a, b = name(a), max((name(c) for c in cand), key=lambda k: f1[k][0])
                        o = old[test][(old[test].a == " / ".join(a)) & (old[test].b == " / ".join(b))]
                        o = o[~o.question.str.contains("false alarms")]
                        lo, hi = span(f1[a][1] - f1[b][1])
                        comp.append({**tag, "measure": "event F1", "question": q, "a": " / ".join(a), "b": " / ".join(b), "difference": f1[a][0] - f1[b][0],
                                     "low": lo, "high": hi, "verdict_by_rule": o.verdict.iloc[0] if len(o) else "", "zero_in_range": lo <= 0 <= hi})
                    a, b = (local, inputs[1]), (local, inputs[0])
                    for measure, x in (("false alarms, volatile days", fa), ("false alarms, calm days", fc)):
                        lo, hi = span(x[a][1] - x[b][1])
                        comp.append({**tag, "measure": measure, "question": "standardized vs raw", "a": " / ".join(a), "b": " / ".join(b),
                                     "difference": x[a][0] - x[b][0], "low": lo, "high": hi, "verdict_by_rule": "", "zero_in_range": lo <= 0 <= hi})
                for k in seeds:                                    # what trading volume adds, same detector
                    if k[1].endswith("+vol"):
                        b = (k[0], k[1][:-4])
                        lo, hi = span(f1[k][1] - f1[b][1])
                        comp.append({**tag, "measure": "event F1", "question": "with vs without volume", "a": " / ".join(k), "b": " / ".join(b),
                                     "difference": f1[k][0] - f1[b][0], "low": lo, "high": hi, "verdict_by_rule": "", "zero_in_range": lo <= 0 <= hi})
                fn = beyond if test == "index" else share
                kn = over_seeds(seeds, known, fn, *w)
                for k in seeds:
                    tot = np.mean([known[(*k, s)].sum((0, 1)) for s in seeds[k]], axis=0)
                    lab.append({**tag, "labels": "known events" if test == "index" else "DSE notices", "setting": k[0], "input": k[1], "events": tot[0], "caught": tot[1],
                                "expected": tot[2], "beyond_chance": kn[k][0], "low": span(kn[k][1])[0], "high": span(kn[k][1])[1]})
    for name, rows in (("detectors", det), ("comparisons", comp), ("labels", lab)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")
    cov = coverage()
    cov.to_csv(OUT / "coverage.csv", index=False, float_format="%.4f")
    return pd.DataFrame(det), pd.DataFrame(comp), pd.DataFrame(lab), cov


if __name__ == "__main__":
    d, c, l, cov = main()
    pd.set_option("display.width", 220, "display.max_colwidth", 60, "display.max_rows", 500)
    for (t, w), g in c[c.block == C["block"]].groupby(["test", "resampled"], sort=False):
        print(f"\n[{t} | {w}]\n" + g.drop(columns=["test", "block", "blocks", "resampled"]).round(3).to_string(index=False))
    print("\n[share of simulated runs whose 95% range holds the truth]\n" + cov.to_string(index=False))
