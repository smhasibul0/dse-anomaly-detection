"""Single DSE stocks from the Mendeley end-of-day dataset, version 4 (thesis Sections 3.3.2 and 3.4).

The dataset has a raw and an adjusted version. The raw closes agree with the DSE archive. The
adjusted closes do not hold in 2019 and use the last trade on some days, so only the ratio of a
bonus issue or split is taken from them, and it is applied to the raw closes.
"""
import zipfile

import numpy as np
import pandas as pd

from src.paths import RAW

ZIP = RAW / "dse_mendeley_v4" / "Dhaka_Stock_Exchange_End-of-Day_Financial_Dataset.zip"
TOP = "Dhaka Stock Exchange End-of-Day Financial Dataset"
BAD_DAYS = pd.to_datetime(["2015-03-22"])      # the raw file holds adjusted prices for some stocks on this day
Y19 = pd.to_datetime(["2018-12-31", "2020-01-02"])      # between these days the adjusted file is wrong
MIN_RATIO = 0.015                              # a smaller change of the adjustment ratio is not a bonus issue


def read_version(name: str) -> dict:
    """{"Close": days x stocks, "Volume": days x stocks} of the "UnAdjusted" or "Adjusted" file."""
    with zipfile.ZipFile(ZIP) as z, z.open(f"{TOP}/Full Raw Data/{name}.csv") as f:
        d = pd.read_csv(f, usecols=["Date", "Ticker", "Close", "Volume"], parse_dates=["Date"])
    return {c: d.pivot(index="Date", columns="Ticker", values=c) for c in ("Close", "Volume")}


def instrument_types() -> pd.Series:
    with zipfile.ZipFile(ZIP) as z, z.open(f"{TOP}/metadata/company_metadata.csv") as f:
        return pd.read_csv(f).set_index("Ticker").Instrument_Type


def bonus_days(raw: pd.Series, adj: pd.Series) -> pd.DataFrame:
    """Days on which a bonus issue or split takes effect, with the factor by which later prices are multiplied.

    A bonus issue changes adjusted / raw once and for good. Outside 2019 such a lasting change is
    read off day by day. In 2019 the adjusted file is wrong, so the change over the whole year is
    taken and placed on the day, right after a day without trading (the record date), whose raw
    return fits it best."""
    k = raw.dropna().index.intersection(adj.dropna().index)
    if len(k) < 20:
        return pd.DataFrame(columns=["day", "factor", "raw_return"])
    f, r = (adj[k] / raw[k]).to_numpy(), raw[k].pct_change().to_numpy()
    in19 = (k > Y19[0]) & (k < Y19[1])
    out = []
    for i in range(1, len(k)):
        g = f[i] / f[i - 1]
        if in19[i] or abs(g - 1) < MIN_RATIO:
            continue
        before = np.arange(max(0, i - 10), i)
        if k[i] >= Y19[1] and not in19[before].all():
            before = before[~in19[before]]
        lasting = np.median(f[i:i + 10]) / np.median(f[before])
        if abs(lasting / g - 1) < 0.01:
            out.append((k[i], lasting, r[i]))
    before, after = np.flatnonzero(k <= Y19[0])[-10:], np.flatnonzero(k >= Y19[1])[:10]
    if len(before) and len(after):
        year = np.median(f[after]) / np.median(f[before])
        cand = np.flatnonzero(in19)
        gap = np.array([i for i in cand if i and (raw.index.get_loc(k[i]) - raw.index.get_loc(k[i - 1])) > 1], dtype=int)
        cand = gap if len(gap) else cand
        if abs(year - 1) >= MIN_RATIO and len(cand):
            i = cand[np.argmin(np.abs((1 + r[cand]) * year - 1))]
            out.append((k[i], year, r[i]))
    return pd.DataFrame(out, columns=["day", "factor", "raw_return"]).sort_values("day", ignore_index=True)


def corrected(raw: pd.Series, bonus: pd.DataFrame) -> pd.Series:
    """Raw closes with every later price multiplied by the factors of the bonus days before it."""
    c = raw.copy()
    for b in bonus.itertuples():
        c[c.index >= b.day] *= b.factor
    return c


def traded_returns(close: pd.Series) -> pd.Series:
    """Percent log returns between trading days of the stock."""
    return 100 * np.log(close.dropna()).diff()
