"""Quality of the stock data (thesis Section 3.3.2): Mendeley end-of-day dataset, version 4.

Compares it with our own DSE files (scripts/fetch_dse.py), counts missing days against the DSEX
calendar, finds bonus issues and checks them against announced ones (labels/bonus_checks.csv).
No volatility model and no detector is fitted or scored here.

    python scripts/14_stock_data_check.py     # writes reports/stocks/, no prices in it
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import period_mask  # noqa: E402
from src.paths import RAW  # noqa: E402
from src.stocks import BAD_DAYS, Y19, bonus_days, corrected, instrument_types, read_version, traded_returns  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
OUT = ROOT / "reports" / "stocks"
OUT.mkdir(parents=True, exist_ok=True)
START, LIMIT, MAX_MISSING, MAX_JUMPS = "2013-01-28", 0.105, 0.02, 2
facts = {}

dsex = pd.read_csv(RAW / "dse" / "dsex.csv", parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index()["DSEX Index"]
dsex = dsex.replace(0, np.nan).dropna()
raw, adj, kind = read_version("UnAdjusted"), read_version("Adjusted"), instrument_types()
last = raw["Close"].index.max()
cal = dsex[START:last].index
floor = pd.Series(period_mask(cal, cfg["regimes"]["dse_floor_price"]), index=cal)
facts |= {"instruments": raw["Close"].shape[1], "equities": int((kind == "Equity").sum()), "first_day": raw["Close"].index.min().date(),
          "last_day": last.date(), "dsex_days": len(cal)}

# 1. Our own files
ix = raw["Close"]["00DSEX"].reindex(cal)
both = ix.notna()
diff = (ix[both] / dsex[cal][both] - 1).abs()
facts |= {"dsex_days_in_dataset": int(both.sum()), "dsex_within_0.01pct": int((diff <= 1e-4).sum()), "dsex_differs_0.1pct": int((diff > 1e-3).sum())}
n = same = ycp_moves = days = 0
for p in sorted((RAW / "dse").glob("*.csv")):
    if p.stem == "dsex":
        continue
    d = pd.read_csv(p, parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index()
    c = raw["Close"][p.stem].dropna()
    k = d.index.intersection(c.index)
    n, same = n + len(k), same + int(np.isclose(d.close[k], c[k], rtol=1e-6).sum())
    m = (d.ycp / d.close.shift()).dropna()
    ycp_moves, days = ycp_moves + int(((m - 1).abs() > 1e-6).sum()), days + len(m)
facts |= {"closes_compared": n, "closes_identical": same, "days_with_previous_close": days, "days_previous_close_was_reset": ycp_moves}

# 2. Completeness
close = raw["Close"].reindex(cal)
close = close.where(close > 0)
eq = [s for s in close if kind.get(s) == "Equity"]
missing = close[eq][~floor].isna().mean()
listed = [s for s in eq if close[s].first_valid_index() <= pd.Timestamp("2013-01-31") and close[s].last_valid_index() >= pd.Timestamp("2026-01-01")]
full = [s for s in listed if missing[s] < MAX_MISSING]
facts |= {"listed_throughout": len(listed), "complete": len(full)}

# 3. Bonus issues
close.loc[close.index.isin(BAD_DAYS)] = np.nan
adjc = adj["Close"].reindex(cal)
adjc = adjc.where(adjc > 0)
bonus = pd.concat([bonus_days(close[s], adjc[s]).assign(stock=s) for s in full], ignore_index=True)
bonus["day"] = pd.to_datetime(bonus.day)
prev = [cal[cal.get_loc(d) - 1] for d in bonus.day]
after_gap = np.array([np.isnan(close.at[p, s]) for p, s in zip(prev, bonus.stock)])
in19 = (bonus.day > Y19[0]) & (bonus.day < Y19[1])
facts |= {"bonus_days": len(bonus), "stocks_with_bonus": bonus.stock.nunique(), "bonus_after_day_without_trading_share": round(float(after_gap[~in19].mean()), 3)}
known = pd.read_csv(ROOT / "labels" / "bonus_checks.csv", parse_dates=["record_date"])
hits = 0
for a in known.itertuples():
    b = bonus_days(close[a.stock], adjc[a.stock])
    nxt = cal[cal > a.record_date][0]
    hits += bool(((b.day == nxt) & ((b.factor - 1 - a.bonus_percent / 100).abs() < 0.001)).any())
facts |= {"announced_bonuses_checked": len(known), "announced_bonuses_matched": hits}

# 4. Moves beyond the daily limit, before and after the correction
rows, jumps = [], {"raw": 0, "corrected": 0}
adj19 = raw19 = 0
for s in full:
    r0, ra = traded_returns(close[s]), traded_returns(adjc[s])
    r = traded_returns(corrected(close[s], bonus[bonus.stock == s]))
    big = lambda x: np.expm1(x / 100).abs() > LIMIT
    left = big(r) & (r.index != pd.Timestamp("2020-03-19"))      # the day the first floor prices were set
    raw19, adj19 = raw19 + int(big(r0)["2019"].sum()), adj19 + int(big(ra)["2019"].sum())
    t = (raw["Close"][s] * raw["Volume"][s] / 1e6).reindex(cal)[:cfg["splits"]["dse"]["train_end"]].median()
    flat = lambda a, b: float((r[a:b] == 0).mean())
    rows.append({"stock": s, "days": int(close[s].notna().sum()), "missing_outside_floor": missing[s], "bonus_days": int((bonus.stock == s).sum()),
                 "unexplained_jumps": int(left.sum()), "median_turnover_train_mn_taka": t,
                 "unchanged_train": flat(None, "2020-12-31"), "unchanged_val": flat("2021-01-01", "2022-12-31"), "unchanged_test": flat("2023-01-01", None)})
q = pd.DataFrame(rows).sort_values("median_turnover_train_mn_taka", ascending=False)
q["passes"] = q.unexplained_jumps <= MAX_JUMPS
facts |= {"pass_all": int(q.passes.sum()), "moves_beyond_limit_2019_raw": raw19, "moves_beyond_limit_2019_adjusted": adj19}
q.round(4).to_csv(OUT / "stock_quality.csv", index=False)
bonus.assign(day=bonus.day.dt.date)[["stock", "day", "factor", "raw_return"]].round(4).to_csv(OUT / "bonus_days.csv", index=False)
f = pd.Series(facts, name="value").rename_axis("fact")
f.to_csv(OUT / "facts.csv")
print(f.to_string())
