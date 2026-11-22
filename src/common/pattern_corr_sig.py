"""
Significance of a spatial pattern correlation between two gridded fields.

Neighbouring gridpoints of a trend map are far from independent, so a t-test
on the raw gridpoint count (scipy.stats.pearsonr) is badly optimistic: with
450-60000 points almost any |r| > 0.1 comes out "significant". This module
replaces n with an effective sample size (Bretherton et al. 1999, J. Climate
12, 1990-2009, eq. 30) computed from the sample spatial autocorrelation
functions of both fields, applied separably along lat and lon:

    n_eff / n = prod_d  1 / (1 + 2 sum_{k>=1} (1 - k/n_d) ra_d(k) rb_d(k)),

with each sum truncated at the first lag where ra_d(k) rb_d(k) <= 0.

The AR(1) shortcut (lag-1 autocorrelation only) is deliberately NOT used:
these trend fields are smooth, lag-1 autocorrelation is ~0.99 on a 1-deg
grid, and AR(1) extrapolates that to a decorrelation length longer than the
domain (n_eff < 1). Longitude is not treated as periodic, which errs on the
conservative side for global fields.

Used by plot_fig12_eswj_reordered*.py, figS7_va250_trend_maps*.py,
plot_fig6_streamfunction_reordered.py, plot_fig_colQ*_spatial.py,
figS2_huss_trend_maps.py.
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

CAPTION = ("'*' marks pattern correlations with ERA5 significant at 5% "
           "(two-sided t-test) using an effective sample size from the spatial "
           "autocorrelation of both fields in lat and lon (Bretherton et al. 1999).")


def _lagged_corr(x, axis, k):
    n = x.shape[axis]
    x0 = np.take(x, np.arange(n - k), axis=axis)
    x1 = np.take(x, np.arange(k, n), axis=axis)
    ok = np.isfinite(x0) & np.isfinite(x1)
    if ok.sum() < 3:
        return np.nan
    a, b = x0[ok], x1[ok]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def neff_factor(a, b):
    """n_eff / n for 2-D (lat, lon) arrays a and b; NaN marks invalid points."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a = np.where(ok, a - np.nanmean(np.where(ok, a, np.nan)), np.nan)
    b = np.where(ok, b - np.nanmean(np.where(ok, b, np.nan)), np.nan)
    fac = 1.0
    for axis in (0, 1):
        nd = a.shape[axis]
        s = 0.0
        for k in range(1, nd - 2):
            rr = _lagged_corr(a, axis, k) * _lagged_corr(b, axis, k)
            if not np.isfinite(rr) or rr <= 0:
                break
            s += (1.0 - k / nd) * rr
        fac *= 1.0 / (1.0 + 2.0 * s)
    return fac


def corr_pvalue(r, a, b):
    """Two-sided p for correlation r of 2-D fields a, b with n_eff dof.

    Returns (p, n_eff, n). p is NaN when n_eff <= 3 (too few independent
    samples to test).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = int((np.isfinite(a) & np.isfinite(b)).sum())
    if not np.isfinite(r) or n < 4:
        return np.nan, np.nan, n
    n_eff = float(min(n * neff_factor(a, b), n))
    if not np.isfinite(n_eff) or n_eff <= 3:
        return np.nan, n_eff, n
    if abs(r) >= 1.0:
        return 0.0, n_eff, n
    t = r * np.sqrt((n_eff - 2) / (1.0 - r * r))
    return float(2.0 * stats.t.sf(abs(t), df=n_eff - 2)), n_eff, n


def pattern_corr(a, b):
    """Unweighted Pearson r of 2-D fields a, b and its n_eff p-value.

    Drop-in replacement for scipy.stats.pearsonr on flattened fields.
    Returns (r, p, n_eff, n).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan, int(ok.sum())
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    p, n_eff, n = corr_pvalue(r, np.where(ok, a, np.nan), np.where(ok, b, np.nan))
    return r, p, n_eff, n
