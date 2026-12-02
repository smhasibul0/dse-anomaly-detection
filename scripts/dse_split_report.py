"""Facts about the DSEX series needed to choose the DSE split dates (thesis Section 3.5).

Run after scripts/fetch_dse.py (Colab or laptop):
    python scripts/dse_split_report.py

Reads data/raw/dse/dsex.csv and writes small tables to data/interim/dse_report/ (in Drive
when PROJECT_DATA_DIR points there):
  yearly.csv      days, annualised volatility, largest move, share of near-flat days,
                  median traded value, per calendar year
  monthly.csv     the same per month, to locate floor-price spells
  gaps.csv        breaks of more than 7 calendar days between trading days
  big_moves.csv   days with |log return| above 4%
  candidates.csv  candidate (train_end, val_end) splits with block sizes and how volatile and
                  how flat each block is relative to the training block
  dsex_overview.png
A day is near-flat when |DSEX log return| < 0.05%. Floor prices froze many stocks, so long
runs of near-flat index days and collapsed traded value mark those periods.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import INTERIM, RAW  # noqa: E402

FLAT = 0.05      # % log return below which an index day counts as near-flat
BIG = 4.0        # % log return reported as a big move
OUT = INTERIM / "dse_report"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW / "dse" / "dsex.csv", parse_dates=["date"]).sort_values("date").set_index("date")
level = df["DSEX Index"].replace(0, np.nan)
level = level.loc[level.first_valid_index():].dropna()
ret = 100 * np.log(level).diff().dropna()
value = df["Total Value in Taka(mn)"].reindex(ret.index)
print(f"[dsex] {len(level)} days with a DSEX value, {level.index[0].date()} to {level.index[-1].date()}")


def describe(r: pd.Series) -> dict:
    return {"days": len(r), "ann_vol_pct": r.std() * np.sqrt(245) if len(r) > 1 else np.nan,
            "max_abs_ret_pct": r.abs().max(), "near_flat_share": (r.abs() < FLAT).mean(),
            "median_value_mn": value.reindex(r.index).median()}


yearly = pd.DataFrame({y: describe(r) for y, r in ret.groupby(ret.index.year)}).T
yearly.index.name = "year"
yearly.round(4).to_csv(OUT / "yearly.csv")
monthly = pd.DataFrame({p.strftime("%Y-%m"): describe(r) for p, r in ret.groupby(ret.index.to_period("M"))}).T
monthly.index.name = "month"
monthly.round(4).to_csv(OUT / "monthly.csv")

d = pd.Series(level.index, index=level.index).diff().dt.days
gaps = pd.DataFrame({"last_day_before": [level.index[level.index.get_loc(i) - 1].date() for i in d[d > 7].index],
                     "first_day_after": [i.date() for i in d[d > 7].index], "calendar_days": d[d > 7].astype(int).values})
gaps.to_csv(OUT / "gaps.csv", index=False)
big = ret[ret.abs() > BIG].round(2).rename("log_return_pct").to_frame()
big.to_csv(OUT / "big_moves.csv")

# Candidate splits: training always starts at the beginning; test must keep at least two years.
rows = []
last = ret.index[-1]
for tr_end in range(2017, 2023):
    for val_years in (2, 3):
        va_end = tr_end + val_years
        if pd.Timestamp(f"{va_end}-12-31") > last - pd.DateOffset(years=2):
            continue
        blocks = {"train": ret[:f"{tr_end}-12-31"], "val": ret[f"{tr_end + 1}-01-01":f"{va_end}-12-31"],
                  "test": ret[f"{va_end + 1}-01-01":]}
        info = {k: describe(v) for k, v in blocks.items()}
        rows.append({
            "train_end": f"{tr_end}-12-31", "val_end": f"{va_end}-12-31",
            **{f"{k}_days": info[k]["days"] for k in blocks},
            **{f"{k}_vol": round(info[k]["ann_vol_pct"], 2) for k in blocks},
            "val_over_train_vol": round(info["val"]["ann_vol_pct"] / info["train"]["ann_vol_pct"], 2),
            "test_over_val_vol": round(info["test"]["ann_vol_pct"] / info["val"]["ann_vol_pct"], 2),
            **{f"{k}_flat": round(info[k]["near_flat_share"], 3) for k in blocks},
        })
cand = pd.DataFrame(rows)
cand.to_csv(OUT / "candidates.csv", index=False)

fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
ax[0].plot(level, lw=0.8, color="#333")
ax[0].set_ylabel("DSEX")
ax[1].plot(ret, lw=0.5, color="#333")
ax[1].set_ylabel("log return (%)")
ax[2].plot(ret.rolling(60).std() * np.sqrt(245), color="#1f5fa8")
ax[2].set_ylabel("60-day vol (% a.)")
flat = (ret.abs() < FLAT).rolling(20).mean()
ax[3].plot(flat, color="#c0392b")
ax[3].set_ylabel("near-flat share (20 d)")
for g in gaps.itertuples():
    for a in ax:
        a.axvspan(pd.Timestamp(g.last_day_before), pd.Timestamp(g.first_day_after), color="#ddd", zorder=0)
ax[0].set_title("DSEX: level, returns, volatility and near-flat days (grey: trading breaks > 7 days)")
fig.tight_layout()
fig.savefig(OUT / "dsex_overview.png", dpi=120)

pd.set_option("display.width", 200)
print("\n[yearly]\n", yearly.round(3).to_string())
print("\n[gaps > 7 calendar days]\n", gaps.to_string(index=False))
print(f"\n[moves above {BIG}%]\n", big.to_string())
print("\n[candidate splits]\n", cand.to_string(index=False))
print(f"\n[done] tables in {OUT}")
