"""GARCH-family fitting and residual diagnostics.

Leakage rule: parameters are estimated on the training block only. Val/test
volatility is produced by running the fixed training parameters forward through
the full series (a one-step-ahead filter), so no future data touches estimation.
"""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

SPECS = {
    "GARCH": dict(vol="GARCH", p=1, o=0, q=1),
    "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1),
    "GJR": dict(vol="GARCH", p=1, o=1, q=1),  # o=1 adds the GJR leverage term
}


def model_kw(name: str, mean="Constant", dist="t", lags: int = 0) -> dict:
    """Arguments for arch_model. lags > 0 replaces the constant mean with an AR(lags) mean;
    the first `lags` residuals and volatilities are then NaN."""
    kw = dict(mean=mean, dist=dist, **SPECS[name])
    if lags:
        kw.update(mean="AR", lags=lags)
    return kw


def fit_on_train(ret: pd.Series, is_train: pd.Series, name: str, mean="Constant", dist="t", lags: int = 0):
    """Fit on train rows, then filter the whole series with the frozen params."""
    kw = model_kw(name, mean, dist, lags)
    train_res = arch_model(ret[is_train], **kw).fit(disp="off")
    full_model = arch_model(ret, **kw)
    full_res = full_model.fix(train_res.params)
    return train_res, full_res


def diagnostics(std_resid: pd.Series, lags=(10, 20)) -> dict:
    """Ljung-Box on z and z^2, ARCH-LM on z. Large p-values = model adequate."""
    z = std_resid.dropna()
    out = {}
    lb = acorr_ljungbox(z, lags=list(lags))
    lb2 = acorr_ljungbox(z**2, lags=list(lags))
    for L in lags:
        out[f"LB_z_p@{L}"] = lb.loc[L, "lb_pvalue"]
        out[f"LB_z2_p@{L}"] = lb2.loc[L, "lb_pvalue"]
    with warnings.catch_warnings():  # statsmodels 0.15 return-type FutureWarning
        warnings.simplefilter("ignore", FutureWarning)
        lm_stat, lm_p, _, _ = het_arch(z, nlags=lags[0])
    out[f"ARCH_LM_p@{lags[0]}"] = lm_p
    out["JB_p"] = stats.jarque_bera(z).pvalue
    out["mean_z"] = z.mean()
    out["std_z"] = z.std()
    return out


def std_t_threshold(nu: float, tail_prob: float) -> float:
    """|z| cutoff for a two-sided tail prob under a unit-variance Student-t."""
    q = stats.t.ppf(1 - tail_prob / 2, df=nu)
    return float(q * np.sqrt((nu - 2) / nu))


def refilter(ret: pd.Series, train_res, name: str, mean="Constant", dist="t", lags: int = 0):
    """Run frozen training parameters over another return series (e.g. one with injected
    anomalies). sigma_t still depends only on returns up to t-1."""
    return arch_model(ret, **model_kw(name, mean, dist, lags)).fix(train_res.params)


def select_on_validation(diag: pd.DataFrame, alpha: float = 0.05) -> tuple[str, pd.Series]:
    """Validation-only model choice (thesis Section 3.6).

    `diag` is indexed by (model, block) with the columns returned by `diagnostics`. A model
    passes if every Ljung-Box and ARCH-LM p-value on the validation block exceeds alpha;
    among passing models the largest smallest p-value wins. If none pass, the largest
    smallest p-value wins anyway. Returns (chosen model, smallest p-value per model).
    """
    cols = [c for c in diag.columns if c.startswith(("LB_", "ARCH_LM"))]
    min_p = diag.xs("val", level="block")[cols].min(axis=1)
    passing = min_p[min_p > alpha]
    return (passing if not passing.empty else min_p).idxmax(), min_p
