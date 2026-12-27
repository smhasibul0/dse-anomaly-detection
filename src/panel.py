"""The 20 DSE stocks of the second test: series, inputs, injected anomalies and pooled scoring
(thesis Section 3.12). Settings: config.yaml under "stocks"; the rest is shared with the index test.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.baselines import day_score
from src.evaluate import period_mask
from src.garch import diagnostics, fit_on_train, refilter, select_on_validation
from src.inject import inject
from src.market import with_volume
from src.metrics import adjust, runs
from src.paths import RAW
from src.stocks import BAD_DAYS, bonus_days, corrected, read_version
from src.volume import deviation, inject_volume, step_sd
from src.windows import make_windows

KEYS = ("raw", "std", "raw+vol", "std+vol")


def frozen(close: pd.Series, n: int) -> pd.Series:
    """True on the days of every run of at least `n` equal closes (missing days do not break a run)."""
    c = close.dropna()
    run = (c != c.shift()).cumsum()
    return (run.map(run.value_counts()) >= n).reindex(close.index, fill_value=False)


def cut_series(close: pd.Series, cut: pd.Series) -> pd.DataFrame:
    """Percent log returns on the days that are left, never across a cut. `pos` counts the traded
    days since the last cut (the first of them, which has no return, is 0 and is dropped)."""
    c = close.where(~cut)
    stretch = cut.cumsum()[c.notna()]
    c = c.dropna()
    d = pd.DataFrame({"ret": 100 * np.log(c).groupby(stretch).diff(), "pos": c.groupby(stretch).cumcount()})
    return d.dropna()


def limits(prev_close: pd.Series, spec: dict) -> pd.DataFrame:
    """Lowest and highest percent log return that the daily price limit allows on each day."""
    edges = [a for a, _ in spec["price_limits"]]
    band = np.array([b for _, b in spec["price_limits"]])[np.searchsorted(edges, prev_close.to_numpy())]
    low = band.copy()
    for a, b, x in spec["lower_limits"]:
        low[(prev_close.index >= a) & (prev_close.index <= b)] = x
    return pd.DataFrame({"lo": 100 * np.log1p(-np.minimum(low, band)), "hi": 100 * np.log1p(band)}, index=prev_close.index)


@dataclass
class Stock:
    name: str
    ret: pd.Series
    split: pd.Series
    scored: pd.Series            # days a detector may score: far enough from a cut
    volume: pd.Series            # on the full calendar, NaN on cut days
    limit: pd.DataFrame
    vol_name: str = ""
    fit: object = None
    sigma: pd.Series = None
    nu: float = np.nan
    min_p: pd.Series = None
    inputs: dict = field(default_factory=dict)

    def days(self, block: str) -> pd.DatetimeIndex:
        return self.ret.index[(self.split == block) & self.scored]

    def windows(self, inputs: dict, key: str, block: str, w: int) -> np.ndarray:
        x = inputs[key]
        win, end = make_windows(x, w)
        got = win[end.isin(self.days(block))]
        assert len(got) == len(self.days(block)) and np.isfinite(got).all(), (self.name, key, block)
        return got


def load_stocks(cfg: dict, blocks=("train", "val")) -> list[Stock]:
    """Series, volatility model and clean inputs of every stock. Days of blocks not named are dropped
    before anything is fitted or filtered."""
    c, sp, g = cfg["stocks"], cfg["splits"]["dse"], cfg["garch"]
    dsex = pd.read_csv(RAW / "dse" / "dsex.csv", parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index()
    cal = dsex.index[(dsex["DSEX Index"].fillna(0) > 0) & (dsex.index >= "2013-01-28") & (dsex.index <= c["last_day"])]
    raw, adj = read_version("UnAdjusted"), read_version("Adjusted")
    floor = pd.Series(period_mask(cal, cfg["regimes"]["dse_floor_price"]), index=cal)
    out = []
    for name in c["names"]:
        p = raw["Close"][name].reindex(cal)
        p = p.where((p > 0) & ~cal.isin(BAD_DAYS))
        a = adj["Close"][name].reindex(cal)
        close = corrected(p, bonus_days(p, a.where(a > 0)))
        cut = floor | frozen(close.where(~floor), c["frozen_run"])
        d = cut_series(close, cut)
        split = pd.Series(np.where(d.index <= sp["train_end"], "train", np.where(d.index <= sp["val_end"], "val", "test")), index=d.index)
        keep = split.isin(blocks)
        d, split = d[keep], split[keep]
        last = d.index[-1]
        v = raw["Volume"][name].reindex(cal).astype(float).where(~cut & p.notna())[:last]
        prev = p.ffill().shift().reindex(d.index)
        s = Stock(name, d.ret, split, d.pos >= c["settle_days"], v, limits(prev, c))
        dev = deviation(v, cfg["volume"]["baseline_days"], cfg["volume"]["min_days"]).reindex(d.index)
        s.scored &= dev.rolling(cfg["detector"]["window"]).count() == cfg["detector"]["window"]

        is_train = split == "train"
        fits, rows = {}, []
        for m in g["models"]:
            tr, full = fit_on_train(d.ret, is_train, m, g["mean"], g["dist"], g["dse_mean_lags"])
            fits[m] = (tr, full)
            rows += [{"model": m, "block": b, **diagnostics(full.std_resid[(split == b) & s.scored], g["diag_lags"])} for b in ("train", "val")]
        s.vol_name, s.min_p = select_on_validation(pd.DataFrame(rows).set_index(["model", "block"]), g["select_alpha"])
        s.fit, full = fits[s.vol_name]
        s.sigma, s.nu = full.conditional_volatility, float(s.fit.params["nu"])
        s.inputs = make_inputs(s, s.ret, full.std_resid, v, cfg)
        out.append(s)
    return out


def make_inputs(s: Stock, ret: pd.Series, z: pd.Series, volume: pd.Series, cfg: dict) -> dict:
    is_train = s.split == "train"
    raw = (ret - s.ret[is_train].mean()) / s.ret[is_train].std()
    return {"raw": raw, "std": z} | with_volume(raw, z, volume, is_train, cfg, ref=s.volume)


def injected(s: Stock, block: str, n: int, seed: int, cfg: dict):
    """A copy of the stock with `n` events of each type on the scored days of `block`, held inside the
    daily price limit. Returns (inputs, labels on those days, event table)."""
    g, V = cfg["garch"], cfg["volume"]
    spec = {k: ({**v, "n": n} if isinstance(v, dict) else v) for k, v in cfg["injection"].items() if k != "seed_offset"}
    mask = (s.split == block) & s.scored
    r, label, ev = inject(s.ret, s.sigma.bfill(), mask, spec, seed)
    lo, hi = np.minimum(s.limit.lo, s.ret), np.maximum(s.limit.hi, s.ret)
    capped = (r < lo) | (r > hi)
    r = r.where(~label, r.clip(lo, hi))
    ev["capped_days"] = [int(capped[e.start:e.end].sum()) for e in ev.itertuples()]
    is_train = s.split == "train"
    dev = deviation(s.volume, V["baseline_days"], V["min_days"])
    sd = step_sd(dev[is_train.reindex(dev.index, fill_value=False)])
    v, ev = inject_volume(s.volume, ev, sd, V["inject_k"], seed)
    z = refilter(r, s.fit, s.vol_name, g["mean"], g["dist"], g["dse_mean_lags"]).std_resid
    return make_inputs(s, r, z, v, cfg), label.reindex(s.days(block)).to_numpy(), ev.assign(stock=s.name)


def pooled(stocks, inputs, key, block, w):
    return np.concatenate([s.windows(x, key, block, w) for s, x in zip(stocks, inputs)])


def own_scale(errors, stocks, key, w):
    """score(i, x): the day scores of windows x of stock i, each input's error divided by its mean
    over that stock's own training windows."""
    ref = [errors(s.windows(s.inputs, key, "train", w)) for s in stocks]
    return lambda i, x: day_score(errors(x), ref[i])


# Counts per stock, from which every pooled score and the bootstrap follow -----------------------
def counts(pred: np.ndarray, y: np.ndarray, volatile: np.ndarray) -> dict:
    ev, seg, pa = runs(y), runs(pred), adjust(pred, y, 0)
    out = {"events": len(ev), "hit": sum(bool(pred[a:b + 1].any()) for a, b in ev),
           "segments": len(seg), "good": sum(bool(y[a:b + 1].any()) for a, b in seg), "flags": int(pred.sum()),
           "tp": int((pred & y).sum()), "fp": int((pred & ~y).sum()), "fn": int((~pred & y).sum()),
           "pa_tp": int((pa & y).sum()), "pa_fp": int((pa & ~y).sum()), "pa_fn": int((~pa & y).sum())}
    for name, m in (("calm", ~volatile), ("volatile", volatile)):
        out |= {f"normal_{name}": int((m & ~y).sum()), f"false_{name}": int((pred & m & ~y).sum()),
                f"events_{name}": sum(bool(m[a]) for a, _ in ev), f"hit_{name}": sum(bool(m[a] and pred[a:b + 1].any()) for a, b in ev)}
    return out


def shift_hits(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Events caught when the whole sequence of flags is moved by 0, 1, ..., n-1 days, the end
    wrapping round to the start. Entry 0 is the real count; the mean is what chance would give
    (the same rule as src.evaluate.against_chance)."""
    n, hits = len(y), np.zeros(len(y), dtype=int)
    for a, b in runs(y):
        hits += np.any([pred[(d - np.arange(n)) % n] for d in range(a, b + 1)], axis=0)
    return hits


def notice_days(days: pd.DatetimeIndex, notices, calendar: pd.DatetimeIndex) -> np.ndarray:
    """True on every notice day that is scored and, if scored too, on the trading day after it."""
    y = np.zeros(len(days), dtype=bool)
    for d in pd.DatetimeIndex(notices):
        i = calendar.get_loc(d)                       # raises if the notice is not on a trading day
        if d in days:
            y |= days.isin(calendar[i:i + 2])
    return y


def scores(c) -> dict:
    """Pooled scores from summed counts (a Series, or a DataFrame with one row per case)."""
    div = lambda a, b: np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)
    p, r = div(c["good"], c["segments"]), div(c["hit"], c["events"])
    f = lambda tp, fp, fn: div(2 * tp, 2 * tp + fp + fn)
    return {"event_f1": div(2 * p * r, p + r), "event_precision": p, "event_recall": r, "point_f1": f(c["tp"], c["fp"], c["fn"]),
            "f1_pa": f(c["pa_tp"], c["pa_fp"], c["pa_fn"]), "flags": c["flags"],
            **{f"false_alarms_{k}": div(c[f"false_{k}"], c[f"normal_{k}"]) for k in ("calm", "volatile")},
            **{f"recall_{k}": div(c[f"hit_{k}"], c[f"events_{k}"]) for k in ("calm", "volatile")}}


def bootstrap(per_stock: pd.DataFrame, draws: int, seed: int) -> dict:
    """{(setting, input): {score: array of `draws` values}}: stocks drawn with replacement, the same
    draws for every detector; scores are averaged over model seeds inside each draw."""
    names = sorted(per_stock.stock.unique())
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(names), (draws, len(names)))
    times = np.stack([(pick == i).sum(axis=1) for i in range(len(names))], axis=1).astype(float)      # draws x stocks
    out = {}
    for key, g in per_stock.groupby(["setting", "input"], sort=False):
        parts = []
        for _, h in g.groupby("seed", dropna=False):
            h = h.set_index("stock").loc[names].select_dtypes("number").drop(columns="seed", errors="ignore")
            parts.append(scores(pd.DataFrame(times @ h.to_numpy(float), columns=h.columns)))
        out[key] = {k: np.mean([np.asarray(p[k], float) for p in parts], axis=0) for k in parts[0]}
    return out
