"""Choose the DSE volatility model and re-estimation scheme (thesis Sections 3.6 and 4.5).

Uses the training and validation blocks only. Test-block returns are dropped straight after
loading, so no fit or choice here can depend on them; only the test calendar is counted.

    python scripts/04_dse_volatility.py

1. Fits each model with a constant mean and with AR(1) to AR(5) means on the training block;
   the lag with the lowest training BIC must match garch.dse_mean_lags in config.yaml. Then
   picks GARCH, EGARCH or GJR with the validation rule already used for the other markets (src.garch.select_on_validation).
2. For every model compares the frozen filter with expanding and rolling re-fits on the
   validation block; the decision is taken for the chosen model with the rule in
   config.yaml (garch.refit).
3. Counts first-look statistical flags on training and validation days.
Writes to reports/dse_volatility/.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from arch import arch_model
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.garch import diagnostics, fit_on_train, model_kw, select_on_validation, std_t_threshold  # noqa: E402
from src.market import load_dsex  # noqa: E402
from src.seeds import set_seed  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
set_seed(cfg["seed"])
g, R = cfg["garch"], cfg["garch"]["refit"]
OUT = ROOT / "reports" / "dse_volatility"
OUT.mkdir(parents=True, exist_ok=True)

ret, split, _ = load_dsex(cfg)
floor = pd.Series(False, index=ret.index)
for a, b in cfg["regimes"]["dse_floor_price"]:
    floor[a:b] = True
blocks = pd.crosstab(split, floor).reindex(["train", "val", "test"])
blocks.columns = ["normal_days", "floor_price_days"]
blocks.to_csv(OUT / "block_days.csv")
print("[blocks]\n", blocks)
ret, split = ret[split != "test"], split[split != "test"]
is_train, is_val = split == "train", split == "val"
n_tr = int(is_train.sum())
print(f"[data] DSEX train {n_tr} days to {ret[is_train].index[-1].date()}, val {int(is_val.sum())} "
      f"days to {ret.index[-1].date()} (test returns dropped)")


def log_score(z, sigma, nu):
    """Log density of each return under a unit-variance Student-t with volatility sigma."""
    s = np.sqrt((nu - 2) / nu)
    return stats.t.logpdf(z / s, nu) - np.log(s) - np.log(sigma)


def dm_test(d: np.ndarray, lags: int):
    """Mean of d over its Newey-West standard error; one-sided p-value for mean > 0."""
    n, e = len(d), d - d.mean()
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    t = d.mean() / np.sqrt(v / n)
    return t, 1 - stats.norm.cdf(t)


# 1a. Mean equation ------------------------------------------------------------
# hold_back=5 fits every lag length on the same observations, so BICs are comparable.
MAX_LAG, rows = 5, []
for name in g["models"]:
    for p in range(MAX_LAG + 1):
        kw = model_kw(name, g["mean"], g["dist"], p)
        fit = arch_model(ret[is_train], hold_back=MAX_LAG, **kw).fit(disp="off")
        z = arch_model(ret, hold_back=MAX_LAG, **kw).fix(fit.params).std_resid
        dt, dv = diagnostics(z[is_train], g["diag_lags"]), diagnostics(z[is_val], g["diag_lags"])
        rows.append({"model": name, "ar_lags": p, "train_BIC": fit.bic, "phi1": fit.params.iloc[1] if p else np.nan,
                     "train_LB_z_p10": dt["LB_z_p@10"], "val_LB_z_p10": dv["LB_z_p@10"],
                     "train_LB_z2_p10": dt["LB_z2_p@10"], "val_LB_z2_p10": dv["LB_z2_p@10"],
                     "val_min_p": min(v for k, v in dv.items() if k.startswith(("LB_", "ARCH_LM")))})
mean_eq = pd.DataFrame(rows).set_index(["model", "ar_lags"])
mean_eq.to_csv(OUT / "mean_equation.csv")
LAGS = int(mean_eq.train_BIC.idxmin()[1])
print("\n[mean equation]\n", mean_eq)
if LAGS != g["dse_mean_lags"]:
    sys.exit(f"training BIC picks AR({LAGS}) but config.yaml has dse_mean_lags {g['dse_mean_lags']}")

# 1b. Frozen fits and model choice -------------------------------------------
params, diag, frozen = [], [], {}
for name in g["models"]:
    tr, full = fit_on_train(ret, is_train, name, g["mean"], g["dist"], LAGS)
    frozen[name] = (tr, full)
    params.append({"model": name, "loglik": tr.loglikelihood, "BIC": tr.bic, "converged": tr.convergence_flag == 0,
                   **tr.params})
    for blk, m in (("train", is_train), ("val", is_val)):
        diag.append({"model": name, "block": blk, **diagnostics(full.std_resid[m], g["diag_lags"])})
params = pd.DataFrame(params).set_index("model")
diag = pd.DataFrame(diag).set_index(["model", "block"])
params.to_csv(OUT / "params_train.csv")
diag.to_csv(OUT / "residual_diagnostics.csv")
best, min_p = select_on_validation(diag, g["select_alpha"])


# 2. Re-estimation schemes ----------------------------------------------------
def refit_path(name: str, scheme: str):
    """z, sigma and nu on validation days. Every re-fit uses returns before its re-fit day;
    its parameters are then run over the series up to the end of its segment."""
    z, sig, nu = [], [], []
    for start in range(n_tr, len(ret), R["every"]):
        stop = min(start + R["every"], len(ret))
        first = max(0, start - R["rolling_window"]) if scheme == "rolling" else 0
        kw = model_kw(name, g["mean"], g["dist"], LAGS)
        fit = arch_model(ret.iloc[first:start], **kw).fit(disp="off")
        if fit.convergence_flag != 0:
            print(f"[warn] {name} {scheme} re-fit at {ret.index[start].date()} did not converge")
        f = arch_model(ret.iloc[first:stop], **kw).fix(fit.params)
        k = stop - start
        z.append(f.std_resid.iloc[-k:])
        sig.append(f.conditional_volatility.iloc[-k:])
        nu.append(pd.Series(fit.params["nu"], index=ret.index[start:stop]))
    return pd.concat(z), pd.concat(sig), pd.concat(nu)


rows, paths = [], {}
for name in g["models"]:
    tr, full = frozen[name]
    paths[name, "frozen"] = (full.std_resid[is_val], full.conditional_volatility[is_val],
                             pd.Series(tr.params["nu"], index=ret.index[is_val]))
    for scheme in ("expanding", "rolling"):
        paths[name, scheme] = refit_path(name, scheme)
    base = log_score(*paths[name, "frozen"])
    for scheme in ("frozen", "expanding", "rolling"):
        z, sig, nu = paths[name, scheme]
        dg = diagnostics(z, g["diag_lags"])
        ls = log_score(z, sig, nu)
        t, p = (np.nan, np.nan) if scheme == "frozen" else dm_test((ls - base).to_numpy(), R["hac_lags"])
        cut = np.array([std_t_threshold(v, cfg["labels_first_look"]["tail_prob"]) for v in nu])
        rows.append({"model": name, "scheme": scheme, "min_diag_p": min(v for k, v in dg.items()
                     if k.startswith(("LB_", "ARCH_LM"))), "std_z": dg["std_z"], "log_score": ls.mean(),
                     "dm_t": t, "dm_p": p, "flags": int((z.abs() > cut).sum())})
schemes = pd.DataFrame(rows).set_index(["model", "scheme"])
schemes.to_csv(OUT / "refit_comparison.csv")
c = schemes.loc[best]
ok = c[(c.min_diag_p > g["select_alpha"]) & (c.dm_p < R["alpha"])]
scheme = ok.log_score.idxmax() if len(ok) else "frozen"

# 3. First-look flags -----------------------------------------------------------
tr, full = frozen[best]
nu, tp = float(tr.params["nu"]), cfg["labels_first_look"]["tail_prob"]
cut = std_t_threshold(nu, tp)
z_raw = (ret - ret[is_train].mean()) / ret[is_train].std()
f = pd.DataFrame({"ret": ret, "sigma": full.conditional_volatility, "z": full.std_resid, "z_raw": z_raw, "block": split})
f["flag_z"], f["flag_raw"] = f.z.abs() > cut, f.z_raw.abs() > stats.norm.ppf(1 - tp / 2)
f[f.flag_z | f.flag_raw].round(3).to_csv(OUT / "flagged_days.csv")
by_year = f.groupby(f.index.year)[["flag_z", "flag_raw"]].sum()
by_year.to_csv(OUT / "flags_per_year.csv")
pd.Series({"model": best, "ar_lags": LAGS, "scheme": scheme, "bic_winner": params.BIC.idxmin(), "min_val_p": min_p[best], "nu": nu,
           "cutoff_z": cut, "flags_z": int(f.flag_z.sum()), "flags_raw": int(f.flag_raw.sum()),
           "expected_flags": tp * len(f)}).to_csv(OUT / "summary.csv", header=["value"])

fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
for a in ax:
    a.axvspan(ret.index[n_tr], ret.index[-1], color="#e3ecf7", zorder=0)
ax[0].plot(f.ret, lw=0.5, color="#333")
ax[0].plot(f.ret[f.flag_raw], "o", ms=3, color="#c0392b")
ax[0].set_ylabel("log return (%)")
ax[1].plot(f.sigma, lw=0.8, color="#1f5fa8")
ax[1].set_ylabel("cond. volatility (%)")
ax[2].plot(f.z, lw=0.5, color="#333")
ax[2].plot(f.z[f.flag_z], "o", ms=3, color="#c0392b")
for s in (cut, -cut):
    ax[2].axhline(s, ls="--", lw=0.8, color="#c0392b")
ax[2].set_ylabel("standardized residual")
fig.tight_layout()
fig.savefig(OUT / "dse_volatility.png", dpi=130)

pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 4)
print("\n[params]\n", params, "\n\n[diag]\n", diag, "\n\n[min val p]\n", min_p, "\n\n[schemes]\n", schemes)
print(f"\n[decision] model {best} (BIC winner {params.BIC.idxmin()}), scheme {scheme}, cutoff |z| > {cut:.2f}")
print(by_year.T, "\n", f[f.flag_z | f.flag_raw].round(2).to_string())
