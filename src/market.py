"""Load one market and build everything the detectors need from it.

For each market: daily log returns, date splits, GARCH-family fits on the training block,
the volatility model chosen on validation (thesis Section 3.6), the two detector inputs
(raw returns scaled by this market's training mean and sd, and standardized residuals),
and a copy of the test block with injected anomalies (Section 3.7.3).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import load_prices, log_returns, split_by_date
from src.garch import diagnostics, fit_on_train, refilter, select_on_validation
from src.inject import inject
from src.paths import RAW
from src.volume import deviation, inject_volume, step_sd
from src.windows import windows_ending_in

BLOCKS = ("train", "val", "test")


@dataclass
class Market:
    name: str
    source: str
    ret: pd.Series
    ret_inj: pd.Series           # returns with injected anomalies in the test block
    split: pd.Series
    vol_name: str
    vol_fit: object              # arch result fitted on the training block
    sigma: pd.Series             # conditional volatility of the clean series
    inputs: dict                 # key -> clean input: "raw", "std" and, with volume,
                                 # "raw+vol", "std+vol" (two columns: return, volume)
    inputs_inj: dict             # key -> input series with injected anomalies in the test block
    label: pd.Series             # injected anomalous days
    events: pd.DataFrame         # one row per injected event
    nu: float

    def mask(self, block: str) -> pd.Series:
        return self.split == block

    def windows(self, key: str, block: str, w: int, injected: bool = False):
        """Windows whose last day is in `block`, and those days. Test windows can use the
        injected copy; training and validation always use the clean series."""
        src = self.inputs_inj[key] if injected else self.inputs[key]
        return windows_ending_in(src, w, self.mask(block))


def load_returns(ticker: str, cfg: dict, bundled: bool = False):
    """Return (returns, split labels, source name) for a Yahoo Finance index."""
    d = cfg["data"]
    prices, source = load_prices(ticker, d["start"], d["end"], d["allow_offline_fallback"], bundled)
    ret = log_returns(prices, cfg["garch"]["returns_scale"])
    sp = cfg["splits"][source]
    return ret, split_by_date(ret, sp["train_end"], sp["val_end"]), source


def load_dsex(cfg: dict):
    """DSEX daily closes from scripts/fetch_dse.py output, split by the dates in config.

    The DSE split dates are fixed after the pull (thesis Section 3.5). Until they are in
    config.yaml under splits.dse this raises, so no DSE detector runs on guessed dates.
    """
    sp = cfg["splits"].get("dse")
    if not sp or not sp.get("train_end") or not sp.get("val_end"):
        raise ValueError("set splits.dse.train_end and splits.dse.val_end in config.yaml first")
    df = pd.read_csv(RAW / "dse" / "dsex.csv", parse_dates=["date"]).sort_values("date")
    close = df.set_index("date")["DSEX Index"].replace(0, np.nan).dropna()
    ret = log_returns(close, cfg["garch"]["returns_scale"])
    return ret, split_by_date(ret, sp["train_end"], sp["val_end"]), "dse"


def load_dsex_volume() -> pd.Series:
    """Shares traded on the DSE per day, on days with a DSEX value."""
    df = pd.read_csv(RAW / "dse" / "dsex.csv", parse_dates=["date"]).sort_values("date").set_index("date")
    return df.loc[df["DSEX Index"].replace(0, np.nan).notna(), "Total Volume"].rename("volume")


def with_volume(raw: pd.Series, std: pd.Series, volume: pd.Series, is_train: pd.Series, cfg: dict,
                ref: pd.Series | None = None) -> dict:
    """The two-input versions of the raw and standardized inputs. The volume input is scaled
    on the training days of `ref` (the clean volume series), default `volume` itself."""
    c = cfg["volume"]
    dev = deviation(volume, c["baseline_days"], c["min_days"])
    clean = dev if ref is None else deviation(ref, c["baseline_days"], c["min_days"])
    tr = clean[is_train.reindex(clean.index, fill_value=False)]
    v = ((dev - tr.mean()) / tr.std()).rename("volume")
    return {f"{k}+vol": pd.concat([x.rename("return"), v.reindex(x.index)], axis=1)
            for k, x in (("raw", raw), ("std", std))}


def simulated_target(cfg: dict, seed: int = 7):
    """A simulated market for testing the transfer code where no target data can be
    downloaded. GJR-GARCH with Student-t errors, higher persistence than the S&P 500 and
    daily moves capped at +/-10%, on 2010 to 2025 business days with the yfinance splits.
    It checks code paths only; it is not a model of the DSE.
    """
    from arch.univariate import GARCH, ConstantMean, StudentsT

    idx = pd.bdate_range("2010-01-04", "2025-12-30")
    params = [0.03, 0.02, 0.08, 0.08, 0.86, 6.0]  # mu, omega, alpha, gamma, beta, nu
    model = ConstantMean(None, volatility=GARCH(1, 1, 1),
                         distribution=StudentsT(seed=np.random.default_rng(seed)))
    sim = model.simulate(params, len(idx), burn=500)
    ret = pd.Series(np.clip(sim["data"].to_numpy(), -10, 10), index=idx, name="ret")
    sp = cfg["splits"]["yfinance"]
    return ret, split_by_date(ret, sp["train_end"], sp["val_end"]), "simulated"


def prepare(name: str, ret: pd.Series, split: pd.Series, source: str, cfg: dict,
            inject_seed: int | None = None, volume: pd.Series | None = None) -> Market:
    """Fit the volatility models, choose one on validation, build both inputs and (if
    inject_seed is given) a test block with injected anomalies. With `volume` the two-input
    versions are added, and about half of the injected events also raise volume."""
    g = cfg["garch"]
    lags = g["dse_mean_lags"] if source == "dse" else 0
    is_train = split == "train"
    fits, diag_rows = {}, []
    for vol in g["models"]:
        tr, full = fit_on_train(ret, is_train, vol, g["mean"], g["dist"], lags)
        fits[vol] = (tr, full)
        for blk in BLOCKS:
            diag_rows.append({"model": vol, "block": blk,
                              **diagnostics(full.std_resid[split == blk], g["diag_lags"])})
    diag = pd.DataFrame(diag_rows).set_index(["model", "block"])
    vol_name, _ = select_on_validation(diag, g["select_alpha"])
    tr, full = fits[vol_name]
    sigma = full.conditional_volatility

    m_tr, s_tr = ret[is_train].mean(), ret[is_train].std()
    if inject_seed is not None:
        ret_inj, label, events = inject(ret, sigma, split == "test", cfg["injection"], inject_seed)
        z_inj = refilter(ret_inj, tr, vol_name, g["mean"], g["dist"], lags).std_resid
    else:
        ret_inj, label, events, z_inj = ret, pd.Series(False, index=ret.index), pd.DataFrame(), full.std_resid
    raw, raw_inj = (ret - m_tr) / s_tr, (ret_inj - m_tr) / s_tr
    inputs, inputs_inj = {"raw": raw, "std": full.std_resid}, {"raw": raw_inj, "std": z_inj}
    if volume is not None:
        inputs |= with_volume(raw, full.std_resid, volume, is_train, cfg)
        vol_inj = volume
        if inject_seed is not None:
            c = cfg["volume"]
            dev = deviation(volume, c["baseline_days"], c["min_days"])
            sd = step_sd(dev[is_train.reindex(dev.index, fill_value=False)])
            vol_inj, events = inject_volume(volume, events, sd, c["inject_k"], inject_seed)
        inputs_inj |= with_volume(raw_inj, z_inj, vol_inj, is_train, cfg, ref=volume)

    # an AR mean leaves the first `lags` days without a residual; drop them from every series
    k = slice(lags, None)
    return Market(
        name=name, source=source, ret=ret.iloc[k], ret_inj=ret_inj.iloc[k], split=split.iloc[k],
        vol_name=vol_name, vol_fit=tr, sigma=sigma.iloc[k],
        inputs={key: x.iloc[k] for key, x in inputs.items()},
        inputs_inj={key: x.iloc[k] for key, x in inputs_inj.items()},
        label=label.iloc[k], events=events, nu=float(tr.params["nu"]),
    )
