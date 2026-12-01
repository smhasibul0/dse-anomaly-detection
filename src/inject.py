"""Synthetic anomaly injection for controlled tests (thesis Section 3.7.3).

Anomalies are added to a copy of the return series, only on days inside `mask` (the test
block). Sizes are multiples of the local conditional standard deviation sigma_t of the clean
series, so an injected anomaly is as hard to find in a calm period as in a volatile one.
Injection uses its own generator (base seed + 1000), so model seeds never change it.

Types
- spike:       one day,      r_t += sign * k * sigma_t
- level_shift: L days,       r_t += sign * m * sigma_t on each day
- vol_burst:   L days,       r_t += sqrt(f^2 - 1) * sigma_t * e_t, e_t ~ N(0, 1),
                             so the day's variance becomes about f^2 * sigma_t^2
"""
import numpy as np
import pandas as pd


def inject(ret: pd.Series, sigma: pd.Series, mask: pd.Series, spec: dict, seed: int):
    """Return (injected returns, point labels, event table).

    spec example:
      {"min_gap": 30,
       "spike":       {"n": 8, "k": [3.0, 6.0]},
       "level_shift": {"n": 8, "m": [1.0, 2.0], "len": [3, 5]},
       "vol_burst":   {"n": 8, "f": [2.0, 3.0], "len": [5, 10]}}
    min_gap is the number of clean days kept between events, at least the window length,
    so that no window holds two events.
    """
    rng = np.random.default_rng(seed)
    r = ret.copy()
    days = np.flatnonzero(mask.reindex(ret.index).to_numpy(dtype=bool))
    lo, hi = days.min(), days.max()

    plan = []
    for kind in ("spike", "level_shift", "vol_burst"):
        cfg = spec.get(kind)
        if not cfg:
            continue
        for _ in range(cfg["n"]):
            length = 1 if kind == "spike" else int(rng.integers(cfg["len"][0], cfg["len"][1] + 1))
            plan.append((kind, length))
    rng.shuffle(plan)

    gap = spec["min_gap"]
    taken = np.zeros(len(r), dtype=bool)
    events = []
    for kind, length in plan:
        for _ in range(10_000):
            start = int(rng.integers(lo, hi - length + 2))
            a, b = max(lo, start - gap), min(hi, start + length - 1 + gap)
            if not taken[a:b + 1].any():
                break
        else:
            raise RuntimeError("could not place all events; lower n or min_gap")
        idx = np.arange(start, start + length)
        taken[idx] = True
        s = sigma.iloc[idx].to_numpy()
        cfg = spec[kind]
        sign = rng.choice([-1.0, 1.0])
        if kind == "spike":
            size = rng.uniform(*cfg["k"])
            r.iloc[idx] += sign * size * s
        elif kind == "level_shift":
            size = rng.uniform(*cfg["m"])
            r.iloc[idx] += sign * size * s
        else:
            size = rng.uniform(*cfg["f"])
            sign = np.nan
            r.iloc[idx] += np.sqrt(size**2 - 1) * s * rng.standard_normal(length)
        events.append({"type": kind, "start": r.index[start], "end": r.index[start + length - 1],
                       "length": length, "size": size, "sign": sign})

    labels = pd.Series(False, index=r.index, name="injected")
    ev = pd.DataFrame(events).sort_values("start").reset_index(drop=True)
    for e in ev.itertuples():
        labels.loc[e.start:e.end] = True
    return r, labels, ev
