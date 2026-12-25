"""Price download and return computation."""
import numpy as np
import pandas as pd

from src.paths import RAW


def load_bundled_sp500():
    """S&P 500 adjusted close, 1999 to 2018, bundled with the `arch` package (no network)."""
    import arch.data.sp500

    return arch.data.sp500.load()["Adj Close"].rename("close"), "offline_fallback"


def load_prices(ticker: str, start: str, end: str, allow_offline_fallback: bool = True,
                force_bundled: bool = False):
    """Return (adjusted close Series, source name). Caches the raw download in data/raw/.

    force_bundled=True skips the download and uses the S&P 500 copy bundled with `arch`,
    which reproduces the preliminary results in the thesis (only valid for ^GSPC).
    """
    if force_bundled:
        if ticker != "^GSPC":
            raise ValueError("the bundled copy is the S&P 500 only (^GSPC)")
        return load_bundled_sp500()
    cache = RAW / f"{ticker.strip('^')}_{start}_{end}.csv"
    if cache.exists():
        s = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        return s, "yfinance"
    try:
        import yfinance as yf

        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            raise RuntimeError("yfinance returned no rows")
        s = df["Close"].squeeze().rename("close")
        RAW.mkdir(parents=True, exist_ok=True)
        s.to_csv(cache)
        return s, "yfinance"
    except Exception as exc:  # network blocked, rate limited, etc.
        if not allow_offline_fallback:
            raise
        if ticker != "^GSPC":
            raise RuntimeError(f"download of {ticker} failed ({exc}); no offline copy exists") from exc
        print(f"[data] yfinance failed ({exc}); using arch's bundled S&P 500 copy")
        return load_bundled_sp500()


def drop_bad_volume(v: pd.Series, max_ratio: float, days: int = 20, min_days: int = 15) -> pd.Series:
    """Set a day's volume to missing if it is zero, or more than `max_ratio` times above or below
    the median of the previous `days` days. Yahoo has a few days recorded at about 1% of their
    real volume (FTSE and DAX, 16 and 17 March 2021; DAX, 4 March 2024); half-day sessions stay
    above 8%. Uses past values only."""
    x = v.astype(float).where(v > 0)
    ratio = x / x.shift(1).rolling(days, min_periods=min_days).median()
    return x.mask((ratio > max_ratio) | (ratio < 1 / max_ratio))


def load_volume(ticker: str, start: str, end: str, max_ratio: float) -> pd.Series:
    """Daily volume of a Yahoo Finance index, cached next to the prices as
    <TICKER>_<start>_<end>_volume.csv. Units differ between exchanges; the detectors only use
    volume relative to its own recent level (src/volume.py). The cache holds the values as
    downloaded; zeros and recording errors are set to missing on reading (drop_bad_volume)."""
    cache = RAW / f"{ticker.strip('^')}_{start}_{end}_volume.csv"
    if cache.exists():
        return drop_bad_volume(pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0], max_ratio)
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"yfinance returned no rows for {ticker}")
    s = df["Volume"].squeeze().rename("volume")
    RAW.mkdir(parents=True, exist_ok=True)
    s.to_csv(cache)
    return drop_bad_volume(s, max_ratio)


def log_returns(prices: pd.Series, scale: float = 100.0) -> pd.Series:
    """Daily log returns, scaled (100 = percent). Drops the first NaN."""
    r = scale * np.log(prices).diff().dropna()
    return r.rename("ret")


def split_by_date(s: pd.Series, train_end: str, val_end: str) -> pd.Series:
    """Label each row train/val/test by calendar date. Never shuffle."""
    split = pd.Series("test", index=s.index)
    split[s.index <= val_end] = "val"
    split[s.index <= train_end] = "train"
    return split
