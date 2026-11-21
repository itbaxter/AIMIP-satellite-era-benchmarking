"""trend_sig_ar1.py -- OLS trend significance with an AR(1) effective sample size.

Test (two-sided, H0: OLS slope = 0):
  slope b from OLS of y on t; residuals e = y - (a + b t);
  r1 = lag-1 autocorrelation of e;
  n_eff = n (1 - r1) / (1 + r1), clipped to [3, n];
  SE(b) = sqrt( sum(e^2) / (n_eff - 2) / sum((t - tbar)^2) );
  p = 2 * (1 - T_cdf(|b| / SE, dof = n_eff - 2)).
Used for the filled (p<0.05) / open (p>=0.05) member markers (2026-10-09).
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import numpy as np
from scipy import stats

ALPHA = 0.05


def ar1_trend_test(y, t=None):
    """Return (slope_per_unit_t, p, n_eff, r1) for a 1-D series; NaNs dropped."""
    y = np.asarray(y, dtype=float)
    t = np.arange(y.size, dtype=float) if t is None else np.asarray(t, dtype=float)
    ok = np.isfinite(y) & np.isfinite(t)
    y, t = y[ok], t[ok]
    n = y.size
    if n < 4:
        return np.nan, np.nan, np.nan, np.nan
    tm = t - t.mean()
    sxx = float(np.sum(tm ** 2))
    b = float(np.sum(tm * (y - y.mean())) / sxx)
    a = y.mean() - b * t.mean()
    e = y - (a + b * t)
    e0 = e - e.mean()
    den = float(np.sum(e0 ** 2))
    r1 = float(np.sum(e0[1:] * e0[:-1]) / den) if den > 0 else 0.0
    n_eff = n * (1.0 - r1) / (1.0 + r1)
    n_eff = float(np.clip(n_eff, 3.0, n))
    dof = n_eff - 2.0
    se = np.sqrt(np.sum(e ** 2) / dof / sxx)
    if se == 0:
        return b, 0.0, n_eff, r1
    p = float(2.0 * stats.t.sf(abs(b) / se, dof))
    return b, p, n_eff, r1


def is_sig(y, t=None, alpha=ALPHA):
    p = ar1_trend_test(y, t)[1]
    return bool(np.isfinite(p) and p < alpha)
