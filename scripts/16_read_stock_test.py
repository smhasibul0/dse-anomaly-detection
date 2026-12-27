"""Read the saved results of the test on 20 stocks by the rules of thesis Section 3.12.

Reads only what scripts/15_stock_test.py wrote to reports/stocks/<step>/ and labels/stock_notices.csv.
Nothing is trained or scored again. The rules are in config.yaml under stocks.reading, fixed before the run.

    python scripts/16_read_stock_test.py [test|dry]

Writes to the same folder:
  summary.csv        every detector: means over seeds, with 95% intervals over stocks
  reading.csv        the pre-set comparisons and their verdicts
  notices.csv        DSE notices caught, per detector, seed and stock
  notices_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.panel import bootstrap, notice_days, scores, shift_hits  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
rule = cfg["stocks"]["reading"]
BASE = ["threshold rule", "magnitude", "linear AE", "isolation forest"]
KEY = ["setting", "input"]
DRAWS, SEED = rule["bootstrap"], rule["bootstrap_seed"]


def interval(x):
    return np.quantile(x, [0.025, 0.975])


def simple(inp):
    """The four simple detectors for an input; the threshold rule has no volume version."""
    return [(b, inp.split("+")[0] if b == "threshold rule" else inp) for b in BASE]


def compare(point, boot, col, need, a, b, lower_is_better=False):
    d, (lo, hi) = point[a] - point[b], interval(boot[a][col] - boot[b][col])
    ahead, behind = d >= need and lo > 0, -d >= need and hi < 0
    if lower_is_better:
        ahead, behind = hi < 0, lo > 0
    return {"a": " / ".join(a), "b": " / ".join(b), "a_score": point[a], "b_score": point[b], "difference": d, "low": lo, "high": hi,
            "verdict": "ahead" if ahead else "behind" if behind else "no difference"}


def notice_table(out, flags, combos, notices):
    """One row per detector, seed and stock: notices caught and what chance would give."""
    days = pd.read_csv(out / "days.csv", parse_dates=["date"])
    dsex = pd.read_csv(ROOT / "data" / "raw" / "dse" / "dsex.csv", parse_dates=["date"]).drop_duplicates("date")
    cal = pd.DatetimeIndex(dsex[dsex["DSEX Index"].fillna(0) > 0].date.sort_values())
    flags = flags[flags.series == "clean"].assign(seed=lambda d: d.seed.fillna(-1))
    flagged = {k: set(g.date) for k, g in flags.groupby(["setting", "input", "seed", "stock"])}
    rows, dist = [], {}
    for labels, known in (("all notices", notices), ("notice text seen", notices[notices.basis == "notice"])):
        lab = {}
        for s, d in days.groupby("stock", sort=False):
            idx = pd.DatetimeIndex(d.date)
            lab[s] = (idx, notice_days(idx, known[known.stock == s].notice_day, cal))
        for setting, inp, seed in combos:
            total = np.ones(1)
            for s, (idx, y) in lab.items():
                pred = idx.isin(list(flagged.get((setting, inp, seed, s), ())))
                h = shift_hits(pred, y)
                events = int((y & ~np.r_[False, y[:-1]]).sum())
                rows.append({"labels": labels, "setting": setting, "input": inp, "seed": seed, "stock": s, "days": len(y), "events": events,
                             "flags": int(pred.sum()), "caught": int(h[0]), "expected": h.mean()})
                total = np.convolve(total, np.bincount(h) / len(h))          # stocks shifted independently
            dist[labels, setting, inp, seed] = total
    n = pd.DataFrame(rows)
    p = n.groupby(["labels", "setting", "input", "seed"], sort=False).caught.sum()
    return n, {k: float(dist[k][int(v):].sum()) for k, v in p.items()}


def read(out, notices):
    c = pd.read_csv(out / "counts.csv")
    per_seed = c.assign(seed=c.seed.fillna(-1)).groupby(KEY + ["seed"], sort=False).sum(numeric_only=True)
    f = pd.DataFrame(scores(per_seed.reset_index())).set_index(per_seed.index)
    wide = pd.read_csv(out / "results_per_seed.csv").assign(seed=lambda d: d.seed.fillna(-1)).set_index(KEY + ["seed"]).loc[f.index]
    for a in ("event_f1", "point_f1", "f1_pa"):
        assert np.allclose(f[a], wide[a]), a                   # two routes to the same score
    f["pa_k_auc"] = wide.pa_k_auc
    mean, sd = f.groupby(level=KEY, sort=False).mean(), f.groupby(level=KEY, sort=False).std(ddof=1)
    boot = bootstrap(c, DRAWS, SEED)
    summ = mean.copy()
    summ.insert(1, "event_f1_sd_seeds", sd.event_f1)
    for k in ("event_f1", "false_alarms_volatile"):
        lohi = {i: interval(boot[i][k]) for i in summ.index}
        summ[k + "_low"], summ[k + "_high"] = [lohi[i][0] for i in summ.index], [lohi[i][1] for i in summ.index]

    combos = list(per_seed.index)
    n, p = notice_table(out, pd.read_csv(out / "flags.csv", parse_dates=["date"]), combos, notices)
    n.to_csv(out / "notices.csv", index=False)
    names = sorted(n.stock.unique())
    pick = np.random.default_rng(SEED).integers(0, len(names), (DRAWS, len(names)))
    times = np.stack([(pick == i).sum(axis=1) for i in range(len(names))], axis=1).astype(float)
    nrows, nboot = [], {}
    for (labels, setting, inp), g in n.groupby(["labels"] + KEY, sort=False):
        g = g.assign(over=g.caught - g.expected).groupby("stock")[["events", "flags", "caught", "expected", "over"]].sum() / g.seed.nunique()
        g = g.loc[names]
        ev = times @ g.events.to_numpy()
        nboot[labels, setting, inp] = {"share": np.where(ev > 0, times @ g.over.to_numpy() / np.where(ev > 0, ev, 1), 0.0)}
        tot = g.sum()
        ps = [v for k, v in p.items() if k[:3] == (labels, setting, inp)]
        lo, hi = interval(nboot[labels, setting, inp]["share"])
        nrows.append({"labels": labels, "setting": setting, "input": inp, **tot.to_dict(), "share_beyond_chance": tot.over / tot.events if tot.events else np.nan,
                      "low": lo, "high": hi, "largest_p_over_seeds": max(ps)})
    ns = pd.DataFrame(nrows)
    ns.to_csv(out / "notices_summary.csv", index=False)
    summ.to_csv(out / "summary.csv")

    rows = []
    for main, (raw, std) in ((True, rule["main_inputs"]), (False, ["raw", "std"])):
        sources = [("injected", mean.event_f1.to_dict(), boot, "event_f1", rule["min_f1_gap"])]
        for labels in ns.labels.unique():
            t = ns[ns.labels == labels].set_index(KEY)
            if t.events.sum():
                sources.append((labels, t.share_beyond_chance.to_dict(), {k[1:]: v for k, v in nboot.items() if k[0] == labels}, "share", rule["min_notice_gap"]))
        for labels, point, bt, col, need in sources:
            pairs = [("S1 standardized vs raw, stock-trained", ("stock-trained", std), ("stock-trained", raw))]
            for i in (raw, std):
                best = max(simple(i), key=lambda k: point[k])
                pairs += [("S2 zero-shot vs best simple", ("zero-shot", i), best), ("S2 fine-tuned vs zero-shot", ("fine-tuned", i), ("zero-shot", i)),
                          ("stock-trained vs best simple", ("stock-trained", i), best), ("zero-shot vs stock-trained", ("zero-shot", i), ("stock-trained", i)),
                          ("fine-tuned vs stock-trained", ("fine-tuned", i), ("stock-trained", i))]
            rows += [{"question": q, "labels": labels, "main": main, **compare(point, bt, col, need, a, b)} for q, a, b in pairs]
        rows.append({"question": "S1 false alarms on volatile days, stock-trained", "labels": "injected", "main": main,
                     **compare(mean.false_alarms_volatile.to_dict(), boot, "false_alarms_volatile", 0, ("stock-trained", std), ("stock-trained", raw), lower_is_better=True)})
    r = pd.DataFrame(rows)
    r.to_csv(out / "reading.csv", index=False)
    return summ, ns, r


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "test"
    folder = ROOT / "reports" / "stocks" / step
    s, ns, r = read(folder, pd.read_csv(ROOT / "labels" / "stock_notices.csv", parse_dates=["notice_day"]))
    pd.set_option("display.width", 230, "display.max_colwidth", 44, "display.max_columns", 40)
    print(s[["event_f1", "event_f1_sd_seeds", "event_f1_low", "event_f1_high", "event_precision", "event_recall", "point_f1", "f1_pa", "pa_k_auc", "flags",
             "false_alarms_calm", "false_alarms_volatile"]].round(3).to_string())
    print("\n[DSE notices]\n", ns.round(3).to_string(index=False))
    for (main, labels), g in r.groupby(["main", "labels"], sort=False):
        print(f"\n[{'main inputs' if main else 'returns alone'} | {labels}]\n" + g.drop(columns=["main", "labels"]).round(3).to_string(index=False))
    gap = s.f1_pa - s.event_f1
    print(f"\n[S3] point-adjusted F1 is higher than event-based F1 for {(gap > 0).sum()} of {len(gap)} detectors, by {gap.mean():.3f} on average "
          f"(largest {gap.max():.3f}, smallest {gap.min():.3f}); rank correlation {spearmanr(s.f1_pa, s.event_f1)[0]:.2f}")
