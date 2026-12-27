"""Build the live demo page for the thesis defence.

The page runs the detectors in the browser on the 2021 to 2022 validation days, so that a day can
be changed and scored again. The test days are shown from the saved results only: no detector is
run on the DSE test block here.

Steps: train the seed 0 networks on training data and check that their alarm limits equal the ones
saved by scripts/03_transfer.py; write the numbers the page needs; put them into demo/template.html;
then run the page's own JavaScript and compare its scores with the Python scores, on every
validation day and on changed days.

    python scripts/13_demo_page.py --font font.woff2      # writes data/processed/demo/dsex-demo.html

The page holds DSE returns and volume, so it stays out of git (data/README.md). The trained networks are
kept in data/interim/demo_models.json; delete that file to train them again.
"""
import argparse
import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import LinearAE, day_score, magnitude_errors  # noqa: E402
from src.data import load_volume  # noqa: E402
from src.evaluate import period_mask  # noqa: E402
from src.garch import refilter, std_t_threshold  # noqa: E402
from src.lstm_ae import last_day_errors, train_ae  # noqa: E402
from src.market import load_dsex, load_dsex_volume, load_returns, prepare, with_volume  # noqa: E402
from src.windows import windows_ending_in  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
D, W = cfg["detector"], cfg["detector"]["window"]
RES = ROOT / "reports" / "transfer" / "DSEX"
SCORES = ROOT / "data" / "interim" / "transfer_scores_DSEX.npz"
MODELS = ROOT / "data" / "interim" / "demo_models.json"
OUT = ROOT / "data" / "processed" / "demo"
KEYS = {"raw": "raw+vol", "std": "std+vol"}
NAMES = {"mag": "magnitude", "lin": "linear AE", "dse": "target-only", "glo": "zero-shot"}
LEAD_IN = 45        # days before the first shown day, enough for the 20-day volume mean and the window

# The buttons of the live view: day, return in %, volume as a multiple of the 20-day mean.
PRESETS = json.loads((ROOT / "demo" / "presets.json").read_text())
STORIES = [["2024-01-21", "Jan 2024: floor prices lifted"], ["2026-04-08", "Apr 2026: Iran ceasefire"],
           ["2023-10-30", "Oct 2023: blockade"]]


def target():
    ret, split, src = load_dsex(cfg)
    vol = load_dsex_volume()
    return prepare("DSEX", ret, split, src, cfg, volume=vol), vol


def sources():
    out = []
    for t in cfg["data"]["global_indices"]:
        ret, split, src = load_returns(t, cfg)
        v = load_volume(t, cfg["data"]["start"], cfg["data"]["end"], cfg["volume"]["yahoo_max_ratio"])
        v = v.reindex(ret.index.union(v.index[v.index < ret.index[0]]))
        if float((~(v.reindex(ret.index) > 0)).mean()) > cfg["volume"]["max_missing"]:
            continue
        out.append(prepare(t, ret, split, src, cfg, volume=v))
    return out


def pack(model):
    """Weights of one network as lists. PyTorch keeps two bias vectors per layer; only their sum matters."""
    s = {k: v.cpu().double().numpy() for k, v in model.state_dict().items()}
    layer = lambda p: {"i": s[f"{p}.weight_ih_l0"].tolist(), "h": s[f"{p}.weight_hh_l0"].tolist(),
                       "b": (s[f"{p}.bias_ih_l0"] + s[f"{p}.bias_hh_l0"]).tolist()}
    return {"enc": layer("encoder"), "dec": layer("decoder"), "ow": s["out.weight"].tolist(), "ob": s["out.bias"].tolist()}


def detectors(tgt, nets=None):
    """The four trained detectors on both inputs. `nets` can hand over trained networks, by (name, input)."""
    src = None if nets else sources()
    saved, det = np.load(SCORES), {}
    for short, key in KEYS.items():
        tr, va = tgt.windows(key, "train", W)[0], tgt.windows(key, "val", W)[0]
        lin = LinearAE(tr, D["hidden"])
        fit = lambda a, b: train_ae(a, b, 0, D["hidden"], D["layers"], D["lr"], D["batch"], D["max_epochs"], D["patience"])[0]
        if nets:
            net = {n: nets[(NAMES[n], key)] for n in ("dse", "glo")}
        else:
            pool = lambda blk: np.concatenate([m.windows(key, blk, W)[0] for m in src])
            net = {"dse": fit(tr, va), "glo": fit(pool("train"), pool("val"))}
        err = {"mag": magnitude_errors, "lin": lin.errors, "dse": lambda x: last_day_errors(net["dse"], x),
               "glo": lambda x: last_day_errors(net["glo"], x)}
        det[short] = {}
        for n, f in err.items():
            e_tr, seed = f(tr), None if n in ("mag", "lin") else 0
            val = day_score(f(va), e_tr)
            tau = float(np.quantile(val, D["threshold_quantile"]))
            old = float(saved[f"{NAMES[n]}|{key}|{seed}|tau"])
            assert abs(tau - old) < 1e-6 * old, (n, key, tau, old)
            d = {"ref": e_tr.mean(axis=0).tolist(), "tau": tau, "val": val.tolist()}
            d |= {"mean": lin.mean.tolist(), "comp": lin.comp.tolist()} if n == "lin" else pack(net[n]) if n in net else {}
            det[short][n] = d
    MODELS.write_text(json.dumps(det))
    return det


def rounded(x, d):
    return [round(float(v), d) for v in x]


def known_events(days, ret, flags):
    """Known events of the main list on `days`, with the largest move on their days and whether any
    detector but the isolation forest flagged one of them in the test run."""
    g = pd.read_csv(ROOT / "labels" / "dse_event_groups.csv", parse_dates=["first_day", "last_day"])
    name = pd.read_csv(ROOT / "labels" / "dse_events.csv").set_index("id").event
    pos, out = {d: i for i, d in enumerate(days)}, []
    for e in g[g["list"].eq("main") & g.first_day.isin(days)].itertuples():
        x = ret[e.first_day:e.last_day]
        row = {"t": pos[e.first_day], "n": "; ".join(name[i] for i in e.events.split()), "m": round(float(x.abs().max()), 2)}
        if flags is not None:
            row["c"] = bool(flags.between(e.first_day, e.last_day).any())
        out.append(row)
    return out


def page_data(tgt, vol, det):
    p, tp = tgt.vol_fit.params, cfg["labels_first_look"]["tail_prob"]
    tr = tgt.mask("train")
    c = cfg["volume"]
    lv = np.log(vol)
    dev = (lv - lv.shift(1).rolling(c["baseline_days"], min_periods=c["min_days"]).mean())
    is_tr = tr.reindex(dev.index, fill_value=False)
    full, split, _ = load_dsex(cfg)                     # the scale of the raw input uses every training day
    x = full[split == "train"]
    par = {"mu": p["Const"], "phi": p["ret[1]"], "om": p["omega"], "al": p["alpha[1]"], "ga": p["gamma[1]"], "be": p["beta[1]"],
           "rm": x.mean(), "rs": x.std(), "vm": dev[is_tr].mean(), "vs": dev[is_tr].std(),
           "cr": stats.norm.ppf(1 - tp / 2), "cz": std_t_threshold(tgt.nu, tp)}
    par = {k: float(v) for k, v in par.items()}

    # live view: validation days, with some days before them to start the filter and the 20-day mean
    n0 = int(np.flatnonzero(tgt.mask("val"))[0]) - LEAD_IN
    n1 = int(np.flatnonzero(tgt.mask("val"))[-1]) + 1
    days = tgt.ret.index[n0:n1]
    v = lv.reindex(days)
    assert np.isfinite(v).all() and (np.diff(vol.index.get_indexer(days)) == 1).all()
    floors = cfg["regimes"]["dse_floor_price"]
    live = {"first": LEAD_IN, "dates": [f"{d:%Y-%m-%d}" for d in days], "r": rounded(tgt.ret[days], 5),
            "lv": rounded(v - v.iloc[0], 5), "sig0": float(tgt.sigma[days[0]]), "z0": float(tgt.inputs["std"][days[0]]),
            "fl": period_mask(days, floors).astype(int).tolist(),
            "ev": [e for e in known_events(days, tgt.ret, None) if e["t"] >= LEAD_IN]}

    # test view: saved scores divided by their limits
    f = pd.read_csv(RES / "flags.csv", parse_dates=["date"])
    f = f[f.series == "clean"]
    s = np.load(SCORES)
    td = pd.DatetimeIndex(s["dates"])
    z, raw = tgt.inputs["std"][td], tgt.inputs["raw"][td]
    q = {"thr": {"raw": raw.abs() / par["cr"], "std": z.abs() / par["cz"]}}
    for n, name in NAMES.items():
        seed = None if n in ("mag", "lin") else 0
        q[n] = {k: s[f"{name}|{key}|{seed}|clean"] / s[f"{name}|{key}|{seed}|tau"] for k, key in KEYS.items()}
    for n in q:
        for k in q[n]:
            q[n][k] = rounded(q[n][k], 4)
            name, inp = ("threshold rule", k) if n == "thr" else (NAMES[n], KEYS[k])
            g = f[(f.setting == name) & (f.input == inp) & (f.seed.isna() if n in ("thr", "mag", "lin") else f.seed.eq(0))]
            assert set(td[np.array(q[n][k]) > 1]) == set(g.date), (n, k)
    ours = f[f.setting != "isolation forest"].date
    test = {"dates": [f"{d:%Y-%m-%d}" for d in td], "r": rounded(tgt.ret[td], 3), "sig": rounded(tgt.sigma[td], 3), "z": rounded(z, 3),
            "cm": rounded(tgt.ret[td] - z * tgt.sigma[td], 3), "raw": rounded(raw, 3), "v": rounded(tgt.inputs["std+vol"]["volume"][td], 3),
            "fl": period_mask(td, floors).astype(int).tolist(), "ev": known_events(td, tgt.ret, ours), "q": q}

    # results view: straight from the result tables
    reg = pd.read_csv(RES / "regimes.csv")
    own = reg[(reg.setting == "target-only") & (reg.regime == "volatile")].groupby("input").false_alarm_rate.mean()
    t = pd.read_csv(RES / "test_days.csv")
    normal = int((t.volatile & ~t.injected).sum())
    m = pd.read_csv(RES / "results_per_seed.csv").groupby(["setting", "input"]).event_f1.mean()
    pairs = [("Threshold rule", "threshold rule", "raw", "std")] + [(a, b, "raw+vol", "std+vol") for a, b in (
        ("Magnitude score", "magnitude"), ("Linear autoencoder", "linear AE"), ("Isolation forest", "isolation forest"),
        ("LSTM trained on the DSE", "target-only"), ("LSTM trained on global markets", "zero-shot"),
        ("Global LSTM, fine-tuned on the DSE", "fine-tuned"))]
    res = {"fan": normal, "fa": [round(own[k] * normal, 2) for k in ("raw+vol", "std+vol")],
           "f1": [[a, round(m[(b, i)], 4), round(m[(b, j)], 4)] for a, b, i, j in pairs]}
    slim = {k: {n: {a: b for a, b in d.items() if a != "val"} for n, d in v.items()} for k, v in det.items()}
    return {"p": par, "det": slim, "live": live, "test": test, "pre": PRESETS, "story": STORIES, "res": res}


def python_scores(tgt, vol, nets, det, day=None, r=None, mult=None):
    """Score/limit of every detector on the validation days, computed with the thesis code. With `day`, that
    day's return is replaced by `r` and its volume by `mult` times the exponent of the 20-day mean log volume."""
    ret, v = tgt.ret.copy(), vol.astype(float).copy()
    if r is not None:
        ret[day] = r
    if mult is not None:
        i = v.index.get_loc(day)
        v.iloc[i] = np.exp(np.log(v.iloc[i - 20:i]).mean()) * mult
    full, split, _ = load_dsex(cfg)
    f2 = full.copy()
    f2[ret.index] = ret
    g = cfg["garch"]
    z = refilter(f2, tgt.vol_fit, tgt.vol_name, g["mean"], g["dist"], g["dse_mean_lags"]).std_resid
    x = full[split == "train"]
    raw = (f2 - x.mean()) / x.std()
    inp = with_volume(raw, z, v, split == "train", cfg, ref=vol)
    out = {"thr": {"raw": (raw.abs() / D_CUT["raw"]), "std": (z.abs() / D_CUT["std"])}}
    val = split == "val"
    out["thr"] = {k: a[val].tolist() for k, a in out["thr"].items()}
    for short, key in KEYS.items():
        w = windows_ending_in(inp[key], W, val)[0]
        for n in NAMES:
            d = det[short][n]
            e = (magnitude_errors(w) if n == "mag" else linear_errors(d, w) if n == "lin" else last_day_errors(nets[(short, n)], w))
            out.setdefault(n, {})[short] = ((e / np.array(d["ref"])).sum(axis=1) / d["tau"]).tolist()
    return out


def linear_errors(d, x):
    lin = LinearAE.__new__(LinearAE)
    lin.mean, lin.comp = np.array(d["mean"]), np.array(d["comp"])
    return lin.errors(x)


def unpack(d):
    """A network from the saved weights, to score with PyTorch."""
    import torch
    from src.lstm_ae import LSTMAutoencoder

    m = LSTMAutoencoder(2, D["hidden"], D["layers"])
    s = m.state_dict()
    for part, p in (("encoder", "enc"), ("decoder", "dec")):
        s[f"{part}.weight_ih_l0"], s[f"{part}.weight_hh_l0"] = torch.tensor(d[p]["i"]), torch.tensor(d[p]["h"])
        s[f"{part}.bias_ih_l0"], s[f"{part}.bias_hh_l0"] = torch.tensor(d[p]["b"]), torch.zeros(4 * D["hidden"])
    s["out.weight"], s["out.bias"] = torch.tensor(d["ow"]), torch.tensor(d["ob"])
    m.load_state_dict(s)
    return m


JS = """
const fs=require('fs');const h=fs.readFileSync(process.argv[2],'utf8');const cases=JSON.parse(fs.readFileSync(process.argv[3]));
const part=id=>h.split('<script id="'+id+'">')[1].split('</'+'script>')[0];
const run=new Function(part('data')+part('core')+`return cases=>cases.map(c=>{const L=D.live,S=series(L,c&&{[L.dates.indexOf(c.day)]:{r:c.r,m:c.m}});
const o={};for(const d of ['thr','mag','lin','dse','glo'])for(const k of ['raw','std']){o[d]??={};o[d][k]=[];for(let t=L.first;t<S.n;t++)o[d][k].push(ratio(d,k,S,t))}return o})`)();
process.stdout.write(JSON.stringify(run(cases)));
"""


def check(page, tgt, vol, det):
    """The page's JavaScript against the thesis code: unchanged days, the presets and 30 random changes."""
    rng = np.random.default_rng(0)
    days = tgt.ret.index[tgt.mask("val")]
    cases = [None] + [{"day": p["d"], "r": p.get("r"), "m": p.get("m")} for p in PRESETS]
    cases += [{"day": f"{days[i]:%Y-%m-%d}", "r": round(float(rng.uniform(-8, 8)), 1), "m": round(float(2 ** rng.uniform(-2, 2.6)), 3)}
              for i in rng.integers(0, len(days), 30)]
    (OUT / "check.js").write_text(JS)
    (OUT / "cases.json").write_text(json.dumps(cases))
    js = json.loads(subprocess.run(["node", OUT / "check.js", page, OUT / "cases.json"], capture_output=True, text=True, check=True).stdout)
    nets = {(k, n): unpack(det[k][n]) for k in KEYS for n in ("dse", "glo")}
    worst, differ, total = 0.0, 0, 0
    for c, got in zip(cases, js):
        want = python_scores(tgt, vol, nets, det, *( (pd.Timestamp(c["day"]), c["r"], c["m"]) if c else ()))
        for n in want:
            for k in want[n]:
                a, b = np.array(want[n][k]), np.array(got[n][k])
                assert len(a) == len(b) == len(days)
                worst = max(worst, float((np.abs(a - b) / np.maximum(1, a)).max()))
                differ += int(((a > 1) != (b > 1)).sum())
                total += len(a)
    for f in ("check.js", "cases.json"):
        (OUT / f).unlink()
    print(f"[check] {len(cases)} cases, {total} scores: largest difference {worst:.1e} (relative above 1, absolute below), {differ} decisions differ")
    assert worst < 1e-3 and differ == 0


D_CUT = {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True, help="Libre Franklin variable font (woff2), put into the page so that it needs no internet")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tgt, vol = target()
    det = json.loads(MODELS.read_text()) if MODELS.exists() else detectors(tgt)
    data = page_data(tgt, vol, det)
    D_CUT |= {"raw": data["p"]["cr"], "std": data["p"]["cz"]}
    html = (ROOT / "demo" / "template.html").read_text()
    font = "data:font/woff2;base64," + base64.b64encode(Path(a.font).read_bytes()).decode()
    html = html.replace("__FONT__", font).replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c"))
    assert not re.search(r"__[A-Z]+__", html)
    page = OUT / "dsex-demo.html"
    page.write_text(html)
    print(f"[page] {page.relative_to(ROOT)}, {page.stat().st_size / 1024:.0f} KB, {len(data['live']['dates']) - LEAD_IN} live days, "
          f"{len(data['test']['dates'])} test days, {sum(e['c'] for e in data['test']['ev'])} of {len(data['test']['ev'])} events caught")
    if not a.no_check:
        check(page, tgt, vol, det)
