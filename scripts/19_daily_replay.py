"""Freeze one detector for daily use and replay the validation days one at a time.

    python scripts/19_daily_replay.py            # needs data/raw/dse/dsex.csv

Detector: the magnitude score on volatility-adjusted returns and volume. It was the highest on the
index test and level with the other simple detectors on the stocks, and it needs no network.

1. Freeze: the price file is cut at the end of the validation block before anything is calculated.
   The volatility model is fitted on the training days, the scales come from the training days and the
   alarm limit from the validation days, all by the thesis rules. The limit has to agree with the one
   saved by the test run of 27 December 2026 (11.3526). The numbers go to daily/settings.json; later runs refuse to
   change them.
2. Replay: scripts/daily_detector.py is started once for every day of 2021 and 2022. Each run gets
   that day's close and volume only. Scores and alarms are compared with the thesis code, which
   works on the whole series at once.
3. The same comparison on the 20 altered copies of the validation block used for tuning
   (returns and volume changed on purpose), so that more than a handful of alarms is compared.

This checks that the daily version does the same as the thesis version. It says nothing new about how
good the detector is: the limit was set on these same days.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import daily  # noqa: E402
from src.baselines import day_score, magnitude_errors  # noqa: E402
from src.garch import fit_on_train, refilter  # noqa: E402
from src.inject import inject  # noqa: E402
from src.market import load_dsex, load_dsex_volume, with_volume  # noqa: E402
from src.volume import deviation, inject_volume, step_sd  # noqa: E402
from src.windows import windows_ending_in  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
G, V, D, U, LIVE = cfg["garch"], cfg["volume"], cfg["detector"], cfg["tuning"], cfg["daily"]
W, END = D["window"], cfg["splits"]["dse"]["val_end"]
SETTINGS = ROOT / "daily" / "settings.json"
OUT = ROOT / "reports" / "daily"
WORK = ROOT / "data" / "interim" / "daily_replay"
MODEL = "EGARCH"                       # chosen on validation by scripts/04_dse_volatility.py

ret, split, _ = load_dsex(cfg)
ret, split = ret[:END], split[:END]    # nothing after the validation block is used below
volume = load_dsex_volume()[:END].astype(float)
is_train, is_val = split == "train", split == "val"
assert set(split) == {"train", "val"} and str(ret.index[-1].date()) <= END
mk = pd.read_csv(ROOT / "reports" / "transfer" / "DSEX" / "markets.csv").set_index("market").vol_model
assert mk["DSEX"] == MODEL

# ---- 1. freeze ----
fit, full = fit_on_train(ret, is_train, MODEL, G["mean"], G["dist"], G["dse_mean_lags"])
z = full.std_resid
raw = (ret - ret[is_train].mean()) / ret[is_train].std()


def thesis_scores(z, vol, block):
    """Scores of the thesis code for every day of a block, from the whole series at once."""
    win, days = windows_ending_in(with_volume(raw, z, vol, is_train, cfg, ref=volume)["std+vol"], W, block)
    return pd.Series(day_score(magnitude_errors(win), train_err), index=days)


train_err = magnitude_errors(windows_ending_in(with_volume(raw, z, volume, is_train, cfg)["std+vol"], W, is_train)[0])
batch = thesis_scores(z, volume, is_val)
limit = float(np.quantile(batch, D["threshold_quantile"]))
saved = float(np.load(ROOT / "data" / "interim" / "transfer_scores_DSEX.npz")["magnitude|std+vol|None|tau"])
print(f"[freeze] alarm limit {limit:.9f}, saved by the test run {saved:.9f}")
# Not equal to the last digit: `arch` takes the start value of the volatility filter from the whole series
# (thesis Section 3.14), and here the series ends in 2022. Only residuals up to March 2013 change, by at
# most 0.0024. The saved test score nearest to the limit is 0.6% away from it, so no decision changes.
assert abs(limit / saved - 1) < 1e-5

dev = deviation(volume, V["baseline_days"], V["min_days"])[is_train.reindex(volume.index, fill_value=False)]
p, last = fit.params, ret.index[is_train][-1]
frozen = {
    "detector": "magnitude score on volatility-adjusted return and volume",
    "market": "DSEX", "returns_scale": G["returns_scale"],
    "volatility": {k: float(p[n]) for k, n in (("const", "Const"), ("ar1", "ret[1]"), ("omega", "omega"),
                                               ("alpha", "alpha[1]"), ("gamma", "gamma[1]"), ("beta", "beta[1]"))},
    "volume": {"baseline_days": V["baseline_days"], "min_days": V["min_days"], "mean": float(dev.mean()), "sd": float(dev.std())},
    "score": {"return_mean": float(train_err[:, 0].mean()), "volume_mean": float(train_err[:, 1].mean()), "limit": limit},
    "first_state": {"date": f"{last:%Y-%m-%d}", "ret": float(ret[last]), "z": float(z[last]),
                    "log_var": float(2 * np.log(full.conditional_volatility[last]))},
    "fitted_on": f"{ret.index[0]:%Y-%m-%d} to {last:%Y-%m-%d}", "limit_from": f"{batch.index[0]:%Y-%m-%d} to {batch.index[-1]:%Y-%m-%d}",
    "replay_until": END}
if SETTINGS.exists():
    old = json.loads(SETTINGS.read_text())
    near = lambda a, b: (all(near(a[k], b[k]) for k in a) and a.keys() == b.keys()) if isinstance(a, dict) else \
        abs(a - b) <= 1e-6 * max(1, abs(a)) if isinstance(a, float) else a == b
    if not all(near(v, old.get(k)) for k, v in frozen.items()):
        sys.exit("daily/settings.json holds other numbers. A frozen detector is not changed; delete the file only for a new one.")
    frozen = {k: old[k] for k in frozen}                                  # keep the first version to the last digit
start = None if LIVE["start"] is None else str(LIVE["start"])
assert start is None or start > END
s = frozen | {"start": start, "checks": {k: LIVE[k] for k in ("market_close", "max_move", "max_volume_ratio")}}
SETTINGS.parent.mkdir(exist_ok=True)
SETTINGS.write_text(json.dumps(s, indent=2) + "\n")
print(f"[freeze] {SETTINGS.relative_to(ROOT)}: fitted on {s['fitted_on']}, limit from {s['limit_from']}, start {start}")

# ---- 2. replay, one process per day ----
shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir(parents=True)
src = pd.read_csv(ROOT / "data" / "raw" / "dse" / "dsex.csv", dtype=str).sort_values("date")
src = src[(src.date <= END) & (pd.to_numeric(src["DSEX Index"]) > 0)].set_index("date")
src[["DSEX Index", "Total Volume"]].to_csv(WORK / "until_training.csv")
tool = [sys.executable, "-S", str(ROOT / "scripts" / "daily_detector.py"), "--folder", str(WORK)]     # -S: standard library only
run = lambda *a: subprocess.run([*tool, *a], capture_output=True, text=True)
r = run("warm-up", str(WORK / "until_training.csv"), "--until", s["first_state"]["date"])
assert r.returncode == 0, r.stderr
rows, asked, before = [], 0, s["first_state"]["date"]
for t in batch.index:
    day = f"{t:%Y-%m-%d}"
    cmd = ["day", day, "--close", src.at[day, "DSEX Index"], "--volume", src.at[day, "Total Volume"], "--json"]
    r = run(*cmd)
    if r.returncode == 2:                                                 # holidays before this day: answer and run again
        gap = daily.weekdays_between(pd.Timestamp(before).date(), t.date())
        assert gap and "No data for" in r.stdout and not any(f"{x}" in src.index for x in gap), r.stdout
        r, asked = run(*cmd, "--closed"), asked + 1
    assert r.returncode == 0, (r.stdout, r.stderr)
    rows.append(json.loads(r.stdout))
    before = day
live = pd.DataFrame(rows).set_index("date")
live.index = pd.to_datetime(live.index)
log = pd.read_csv(WORK / "log.csv", parse_dates=["date"], float_precision="round_trip")
assert len(log) == len(live) == len(batch) == is_val.sum() and np.array_equal(log.score, live.score)
diff = (live.score - batch).abs()
same = live.alarm == (batch > limit)
print(f"[replay] {len(live)} runs, asked about holidays {asked} times; largest score difference {diff.max():.1e}; "
      f"alarms {int(live.alarm.sum())} against {int((batch > limit).sum())}, days decided differently {int((~same).sum())}")
assert diff.max() < 1e-4 and same.all()
demo = ROOT / "data" / "interim" / "demo_models.json"
if demo.exists():                                                         # scores saved on 27 December 2026
    d = np.abs(live.score.to_numpy() - np.array(json.loads(demo.read_text())["std"]["mag"]["val"])).max()
    print(f"[replay] largest difference from the scores saved for the demo page {d:.1e}")
    assert d < 1e-4

# ---- 3. altered copies ----
spec = {k: ({**v, "n": U["events_per_type"]} if isinstance(v, dict) else v) for k, v in cfg["injection"].items() if k != "seed_offset"}
sd = step_sd(dev)
worst, alarms, wrong, total = 0.0, [0, 0], 0, 0
first = s["first_state"]
base = float(src.at[first["date"], "DSEX Index"])
for seed in U["injection_seeds"]:
    r2, _, ev = inject(ret, full.conditional_volatility, is_val, spec, seed)
    v2, _ = inject_volume(volume, ev, sd, V["inject_k"], seed)
    want = thesis_scores(refilter(r2, fit, MODEL, G["mean"], G["dist"], G["dse_mean_lags"]).std_resid, v2, is_val)
    close = base * np.exp(r2[want.index].cumsum() / G["returns_scale"])
    st = {k: first[k] for k in ("date", "ret", "z", "log_var")} | {
        "close": base, "log_volumes": np.log(volume[:last].iloc[-V["baseline_days"]:]).tolist()}
    got = []
    for t in want.index:
        st, row = daily.advance(st, s, float(close[t]), float(v2[t]), f"{t:%Y-%m-%d}")
        got.append(daily.score(row, s)["score"])
    got = pd.Series(got, index=want.index)
    worst = max(worst, float(((got - want).abs() / want.clip(lower=1)).max()))
    alarms[0] += int((got > limit).sum())
    alarms[1] += int((want > limit).sum())
    wrong += int(((got > limit) != (want > limit)).sum())
    total += len(want)
print(f"[copies] {len(U['injection_seeds'])} altered copies, {total} days: largest difference {worst:.1e} (relative above 1), "
      f"alarms {alarms[0]} against {alarms[1]}, days decided differently {wrong}")
assert worst < 1e-4 and wrong == 0

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"daily_score": live.score.round(6), "thesis_score": batch.round(6), "daily_alarm": live.alarm,
              "thesis_alarm": batch > limit}).rename_axis("date").to_csv(OUT / "replay.csv")
pd.DataFrame([
    {"check": "2021 and 2022, one run per day", "days": len(live), "alarms_daily": int(live.alarm.sum()),
     "alarms_thesis": int((batch > limit).sum()), "decided_differently": int((~same).sum()), "largest_difference": float(f"{diff.max():.2g}")},
    {"check": "20 altered copies", "days": total, "alarms_daily": alarms[0], "alarms_thesis": alarms[1],
     "decided_differently": wrong, "largest_difference": float(f"{worst:.2g}")}]).to_csv(OUT / "checks.csv", index=False)
print("[alarms]")
for r in live[live.alarm].reset_index().to_dict("records"):
    print("  " + daily.sentence(r | {"date": f"{r['date']:%Y-%m-%d}"}))
