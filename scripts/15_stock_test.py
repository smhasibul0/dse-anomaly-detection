"""Second test: 20 single DSE stocks (thesis Sections 3.12 and 4.9). Rules: config.yaml, "stocks".

    python scripts/15_stock_test.py tune     # network size, on injected copies of the validation days
    python scripts/15_stock_test.py dry      # every step of the test, but on validation days (code check)
    python scripts/15_stock_test.py test     # the test days, once

`tune` and `dry` drop the test days before anything is fitted. `test` refuses to run if the network
size is not in config.yaml (stocks.chosen_hidden), if config.yaml, src/, labels/ or this script differ
from the last commit, or if it has already been run.

Writes to reports/stocks/<tune|dry|test>/: counts per stock, from which every score follows, the
flagged days and the injected events. Scores and trained networks go to data/interim/ (not in git).
The networks see training and validation days only, so `test` takes those of the dry run if the
training data, the settings and the seeds are exactly the same (checked by a hash).

In `test` everything is fitted on inputs that were built without the test days. This matters for the
first weeks of 2013 only: the volatility filter takes its starting value from the whole series it is given.
"""
import argparse
import hashlib
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import LinearAE, forest_score, magnitude_errors  # noqa: E402
from src.data import load_volume  # noqa: E402
from src.garch import std_t_threshold  # noqa: E402
from src.lstm_ae import LSTMAutoencoder, last_day_errors, train_ae  # noqa: E402
from src.market import load_returns, prepare  # noqa: E402
from src.metrics import all_scores  # noqa: E402
from src.panel import KEYS, counts, injected, load_stocks, own_scale, pooled, scores  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D, T, C = cfg["detector"], cfg["transfer"], cfg["stocks"]
W, SEEDS = D["window"], D["model_seeds"]
INTERIM = ROOT / "data" / "interim"
LABEL = {"own": "stock-trained", "global": "zero-shot", "tuned": "fine-tuned"}


def sources():
    """The four global indices, prepared as in scripts/03_transfer.py."""
    out = []
    for t in cfg["data"]["global_indices"]:
        ret, split, src = load_returns(t, cfg)
        v = load_volume(t, cfg["data"]["start"], cfg["data"]["end"], cfg["volume"]["yahoo_max_ratio"])
        v = v.reindex(ret.index.union(v.index[v.index < ret.index[0]]))
        assert float((~(v.reindex(ret.index) > 0)).mean()) <= cfg["volume"]["max_missing"], t
        out.append(prepare(t, ret, split, src, cfg, volume=v))
    return out


def net_job(job):
    """Train one network in a worker process. `start` is a state to continue from (fine-tuning)."""
    name, xtr, xva, seed, hidden, start, tune = job
    torch.set_num_threads(1)
    lr, ep, pa = (T["fine_tune_lr"], T["fine_tune_max_epochs"], T["fine_tune_patience"]) if tune else (D["lr"], D["max_epochs"], D["patience"])
    model = None
    if start is not None:
        model = LSTMAutoencoder(xtr.shape[2], hidden, D["layers"])
        model.load_state_dict(start)
    t0 = time.time()
    net, log = train_ae(xtr, xva, seed, hidden, D["layers"], lr, D["batch"], ep, pa, model=model)
    best = min(log, key=lambda r: r[2])
    print(f"  [{'/'.join(map(str, name))}] {len(log)} epochs, best {best[0]}, validation loss {best[2]:.4f}, {time.time() - t0:.0f}s", flush=True)
    return name, net.state_dict(), {"epochs": len(log), "best_epoch": best[0], "val_loss": best[2]}


def network(state, features, hidden):
    m = LSTMAutoencoder(features, hidden, D["layers"])
    m.load_state_dict(state)
    return lambda x: last_day_errors(m, x)


def limit(score, stocks, key):
    """One alarm limit for all stocks: the 99th percentile of their validation scores together."""
    return float(np.quantile(np.concatenate([score(i, s.windows(s.inputs, key, "val", W)) for i, s in enumerate(stocks)]), D["threshold_quantile"]))


def volatile_days(s, block, fitted=None):
    f = fitted or s
    cut = float(f.sigma[f.split == "train"].quantile(cfg["regimes"]["volatile_quantile"]))
    return (s.sigma.reindex(s.days(block)) > cut).to_numpy()


def tune(stocks):
    out = ROOT / "reports" / "stocks" / "tune"
    out.mkdir(parents=True, exist_ok=True)
    key, clean = cfg["tuning"].get("decides", "raw+vol"), [s.inputs for s in stocks]
    xtr, xva = pooled(stocks, clean, key, "train", W), pooled(stocks, clean, key, "val", W)
    copies = []
    for seed in C["tuning_seeds"]:
        made = [injected(s, "val", C["tuning_events_per_type"], seed * 1000 + i, cfg) for i, s in enumerate(stocks)]
        copies.append((seed, [m[0] for m in made], [m[1] for m in made]))
    vola = [volatile_days(s, "val") for s in stocks]
    rows = []

    def run(errors, model, hidden, seed):
        score = own_scale(errors, stocks, key, W)
        tau = limit(score, stocks, key)
        for c, inp, lab in copies:
            for i, s in enumerate(stocks):
                rows.append({"setting": model, "input": key, "hidden": hidden, "seed": seed, "copy": c, "stock": s.name,
                             **counts(score(i, s.windows(inp[i], key, "val", W)) > tau, lab[i], vola[i])})

    run(magnitude_errors, "magnitude", 0, -1)
    for h in C["hidden"]:
        run(LinearAE(xtr, h).errors, "linear AE", h, -1)
    jobs = [((h, seed), xtr, xva, seed, h, None, False) for seed in SEEDS for h in C["hidden"]]
    logs = []
    with mp.get_context("fork").Pool(2) as pool:
        for (h, seed), state, log in pool.imap_unordered(net_job, jobs):
            run(network(state, xtr.shape[2], h), "LSTM AE", h, seed)
            logs.append({"hidden": h, "seed": seed, **log})
    c = pd.DataFrame(rows)
    c.to_csv(out / "counts.csv", index=False)
    pd.DataFrame(logs).sort_values(["hidden", "seed"]).to_csv(out / "training_log.csv", index=False)
    s = c.groupby(["setting", "hidden", "seed", "copy"]).sum(numeric_only=True)
    f = pd.DataFrame(scores(s.reset_index()))[["event_f1", "event_precision", "event_recall", "flags"]].set_index(s.index)
    per = f.groupby(["setting", "hidden", "seed"]).mean()
    summ = per.groupby(["setting", "hidden"]).agg(["mean", "sem"])
    summ.to_csv(out / "summary.csv")
    print(summ.round(4).to_string())
    m = per.event_f1.loc["LSTM AE"].groupby("hidden").agg(["mean", "sem"])
    best = m["mean"].idxmax()
    ok = m.index[m["mean"] >= m["mean"].max() - m["sem"][best]]
    print(f"best mean event F1 at hidden {best}; within one standard error: {list(ok)}; the rule takes {min(ok)}")


def train_networks(train, pool_src, hidden):
    """The 60 networks of the test: 3 ways of training x 4 inputs x 5 seeds."""
    h = hashlib.sha256(repr((hidden, SEEDS, sorted(D.items()), sorted(T.items()))).encode())
    for part in (train, pool_src):
        for k in KEYS:
            for a in part[k]:
                h.update(np.ascontiguousarray(a).tobytes())
    digest, store = h.hexdigest(), INTERIM / "stock_nets.pt"
    if store.exists():
        saved = torch.load(store, weights_only=False)
        if saved["digest"] == digest:
            print(f"[networks] the saved ones fit this training data ({digest[:12]})", flush=True)
            return saved["states"], saved["logs"]
    logs, states = [], {}
    first = [(("own", k, s), *train[k], s, hidden, None, False) for s in SEEDS for k in KEYS] + \
            [(("global", k, s), *pool_src[k], s, hidden, None, False) for s in SEEDS for k in KEYS]
    with mp.get_context("fork").Pool(2) as pool:
        for jobs in (first, None):
            if jobs is None:
                jobs = [(("tuned", k, s), *train[k], s, hidden, states[("global", k, s)], True) for s in SEEDS for k in KEYS]
            for name, state, log in pool.imap_unordered(net_job, jobs):
                states[name] = state
                logs.append({"setting": LABEL[name[0]], "input": name[1], "seed": name[2], **log})
    torch.save({"digest": digest, "states": states, "logs": logs}, store)
    print(f"[networks] trained and saved ({digest[:12]})", flush=True)
    return states, logs


def run_all(stocks, fitted, block, n, base_seed, out):
    """Fit every detector on the training and validation days of `fitted` and score the days of
    `block` in `stocks` (the same stocks in the same order, with that block)."""
    for a, b in zip(stocks, fitted, strict=True):
        assert a.name == b.name and a.vol_name == b.vol_name and np.array_equal(a.fit.params, b.fit.params)
        assert b.split.isin(["train", "val"]).all()
    out.mkdir(parents=True, exist_ok=True)
    H = C["chosen_hidden"]
    clean, fit_clean = [s.inputs for s in stocks], [s.inputs for s in fitted]
    made = [injected(s, block, n, base_seed * 1000 + i, cfg) for i, s in enumerate(stocks)]
    inp, lab = [m[0] for m in made], [m[1] for m in made]
    pd.concat([m[2] for m in made]).to_csv(out / "injected_events.csv", index=False)
    vola = [volatile_days(s, block, f) for s, f in zip(stocks, fitted)]
    rows, flags, tau_rows, keep, wide = [], [], [], {}, []

    def record(pred_inj, pred_clean, setting, key, seed):
        for i, s in enumerate(stocks):
            rows.append({"setting": setting, "input": key, "seed": seed, "stock": s.name, **counts(pred_inj[i], lab[i], vola[i])})
            for series, p in (("injected", pred_inj[i]), ("clean", pred_clean[i])):
                flags.extend({"series": series, "setting": setting, "input": key, "seed": seed, "stock": s.name, "date": d.date()} for d in s.days(block)[p])
        gap = np.zeros(1, dtype=bool)            # keeps the stocks apart when they are strung together
        join = lambda parts: np.concatenate([a for p in parts for a in (p, gap)])
        wide.append({"setting": setting, "input": key, "seed": seed, **all_scores(join(pred_inj), join(lab))})

    def run(score, setting, key, seed):
        tau = limit(score, fitted, key)
        a = [score(i, s.windows(inp[i], key, block, W)) for i, s in enumerate(stocks)]
        b = [score(i, s.windows(clean[i], key, block, W)) for i, s in enumerate(stocks)]
        record([x > tau for x in a], [x > tau for x in b], setting, key, seed)
        tau_rows.append({"setting": setting, "input": key, "seed": seed, "limit": tau})
        keep.update({f"{setting}|{key}|{seed}|injected": np.concatenate(a), f"{setting}|{key}|{seed}|clean": np.concatenate(b)})

    tp = cfg["labels_first_look"]["tail_prob"]
    for key in ("raw", "std"):
        cut = [stats.norm.ppf(1 - tp / 2) if key == "raw" else std_t_threshold(s.nu, tp) for s in stocks]
        a, b = ([np.abs(x[i][key].reindex(s.days(block)).to_numpy()) > cut[i] for i, s in enumerate(stocks)] for x in (inp, clean))
        record(a, b, "threshold rule", key, None)
    train = {k: (pooled(fitted, fit_clean, k, "train", W), pooled(fitted, fit_clean, k, "val", W)) for k in KEYS}
    for key in KEYS:
        xtr = train[key][0]
        run(own_scale(magnitude_errors, fitted, key, W), "magnitude", key, None)
        run(own_scale(LinearAE(xtr, H).errors, fitted, key, W), "linear AE", key, None)
        for seed in SEEDS:
            f = forest_score(xtr, seed)
            run(lambda i, x: f(x), "isolation forest", key, seed)
    print("[baselines] done", flush=True)

    src = sources()
    pool_src = {k: tuple(np.concatenate([m.windows(k, b, W)[0] for m in src]) for b in ("train", "val")) for k in KEYS}
    states, logs = train_networks(train, pool_src, H)
    for (kind, key, seed), state in sorted(states.items()):
        run(own_scale(network(state, train[key][0].shape[2], H), fitted, key, W), LABEL[kind], key, seed)

    pd.DataFrame(rows).to_csv(out / "counts.csv", index=False)
    pd.DataFrame(wide).to_csv(out / "results_per_seed.csv", index=False)
    pd.DataFrame(flags).to_csv(out / "flags.csv", index=False)
    pd.DataFrame(tau_rows).to_csv(out / "alarm_limits.csv", index=False)
    pd.DataFrame(logs).sort_values(["setting", "input", "seed"]).to_csv(out / "training_log.csv", index=False)
    days = pd.concat([pd.DataFrame({"stock": s.name, "date": s.days(block).date, "volatile": v, "injected": y}) for s, v, y in zip(stocks, vola, lab)])
    days.to_csv(out / "days.csv", index=False)
    pd.DataFrame([{"stock": s.name, "volatility_model": s.vol_name, "smallest_validation_p": s.min_p[s.vol_name], "nu": s.nu,
                   "days_train": len(s.days("train")), "days_val": len(s.days("val")), "days_scored": len(s.days(block)),
                   "sd_train": s.ret[s.split == "train"].std(), "sd_scored": s.ret[s.days(block)].std()} for s in stocks]).to_csv(out / "stocks.csv", index=False)
    np.savez_compressed(INTERIM / f"stock_scores_{out.name}.npz", stock=days.stock.to_numpy(str), date=days.date.astype(str).to_numpy(str), **keep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tune", "dry", "test"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    INTERIM.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.step == "test":
        out = ROOT / "reports" / "stocks" / "test"
        if not C.get("chosen_hidden"):
            sys.exit("stocks.chosen_hidden is not set: run `tune` first")
        if out.exists():
            sys.exit("the stock test has been run; use the saved files in reports/stocks/test/")
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "config.yaml", "src", "labels", "scripts/15_stock_test.py"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout
        if dirty:
            sys.exit("commit the rules and the code first:\n" + dirty)
        stocks = load_stocks(cfg, ("train", "val", "test"))
        run_all(stocks, load_stocks(cfg), "test", C["test_events_per_type"], cfg["seed"] + cfg["injection"]["seed_offset"], out)
    else:
        stocks = load_stocks(cfg)
        assert max(s.ret.index[-1] for s in stocks) <= pd.Timestamp(cfg["splits"]["dse"]["val_end"])
        if a.step == "tune":
            tune(stocks)
        else:
            run_all(stocks, stocks, "val", C["tuning_events_per_type"], 3042, ROOT / "reports" / "stocks" / "dry")
    print(f"[done] {time.time() - t0:.0f}s")
