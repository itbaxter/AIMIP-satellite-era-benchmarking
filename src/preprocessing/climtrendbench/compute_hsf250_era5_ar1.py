#!/usr/bin/env python
"""
Per-grid-point AR(1) significance of the ERA5 1981-2014 eddy 250 hPa streamfunction trend (Fig. 6a stippling).

Same loader as compute_hsf250_member_trends.py (plot_fig6_streamfunction_reordered._prepare_annual_hsf), so the
annual means are identical to those behind the trend map. The zonal mean of each annual field is removed (eddy
component, as plot_fig6_wavepath_profiles.load does to the trend), then at every grid point the OLS trend is tested
with trend_sig_ar1's test: lag-1 autocorrelation r1 of the residuals, n_eff = n(1-r1)/(1+r1) clipped to [3, n],
two-sided t with n_eff-2 dof. Vectorised copy of trend_sig_ar1.ar1_trend_test, checked against it at sample points.

    python compute_hsf250_era5_ar1.py
Writes data/hsf250_member_trends/era5_hsf250_eddy_trend_ar1_p_1981_2014.nc (p, slope per 34 yr, n_eff).
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import os
import sys

import numpy as np
import xarray as xr
from scipy import stats

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)
import plot_fig6_streamfunction_reordered as f6  # noqa: E402
from trend_sig_ar1 import ar1_trend_test  # noqa: E402

OUT = os.path.join(BASE_DIR, "data", "hsf250_member_trends", "era5_hsf250_eddy_trend_ar1_p_1981_2014.nc")
ds = xr.open_dataset(os.path.join(f6.DATA_DIR, "hsf_va_era5_monthly_1981_2014.nc"))
annual = f6._prepare_annual_hsf(f6._chunk_dataset(ds)).isel(member_id=0).load()
annual = annual - annual.mean("lon")                       # eddy component
y = annual.values.astype(np.float64)                       # (year, lat, lon)
t = annual["year"].values.astype(np.float64)
n = t.size
tm = t - t.mean()
sxx = np.sum(tm ** 2)
ym = y.mean(0)
b = np.tensordot(tm, y - ym, axes=(0, 0)) / sxx
a = ym - b * t.mean()
e = y - (a[None] + b[None] * t[:, None, None])
e0 = e - e.mean(0)
den = np.sum(e0 ** 2, 0)
with np.errstate(invalid="ignore", divide="ignore"):
    r1 = np.where(den > 0, np.sum(e0[1:] * e0[:-1], 0) / den, 0.0)
    neff = np.clip(n * (1 - r1) / (1 + r1), 3.0, n)
    dof = neff - 2.0
    se = np.sqrt(np.sum(e ** 2, 0) / dof / sxx)
    p = np.where(se > 0, 2.0 * stats.t.sf(np.abs(b) / se, dof), 0.0)
# check the vectorised test against the reference implementation at a few points
rng = np.random.default_rng(0)
for _ in range(20):
    i, j = rng.integers(y.shape[1]), rng.integers(y.shape[2])
    ref = ar1_trend_test(y[:, i, j], t)
    assert np.isclose(ref[1], p[i, j], rtol=1e-6, atol=1e-12), (i, j, ref[1], p[i, j])
co = {"lat": annual["lat"], "lon": annual["lon"]}
out = xr.Dataset({"p": (("lat", "lon"), p.astype("float32")),
                  "slope": (("lat", "lon"), (b * n).astype("float32")),
                  "n_eff": (("lat", "lon"), neff.astype("float32"))}, coords=co)
out["slope"].attrs["units"] = f"m2 s-1 per {n} yr"
out.attrs = {"test": "OLS trend, AR(1) n_eff (trend_sig_ar1), two-sided", "years": f"{int(t[0])}-{int(t[-1])}",
             "field": "eddy (zonal mean removed) annual-mean 250 hPa streamfunction, ERA5",
             "script": os.path.abspath(__file__)}
out.to_netcdf(OUT)
sig = p < 0.05
w = np.cos(np.deg2rad(annual["lat"].values))[:, None] * np.ones(y.shape[2])
print(f"saved {OUT}; area fraction p<0.05: {np.sum(w * sig) / np.sum(w):.3f}; median n_eff {np.median(neff):.1f}")
