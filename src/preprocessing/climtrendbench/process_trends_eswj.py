#!/usr/bin/env python
"""
Eurasian southwesterly jet (ESWJ) index and JJA trends.

Index definition follows Dong, Sutton & Shaffrey (2022), "Recent decadal
weakening of the summer Eurasian westerly jet attributable to anthropogenic
aerosol emissions", Nature Communications 13:1148, doi:10.1038/s41467-022-28816-5
(also implemented in
../../../for-tiffany/IPCC_figure/lesfmip_figures/scripts/compute_jet_indices.py):

    ESWJ = cos(lat)-weighted mean of u200 over 35-45N, 30-120E, JJA mean.

VALIDATION against that paper (reproduced with this pipeline)
-------------------------------------------------------------
    quantity                        paper            here
    ERA5 climatology                27.1 m/s         26.3
    ERA5 trend 1979-2019            -0.43 +/- 0.36   -0.443
    JRA-3Q trend 1979-2019          -0.40 (JRA-55)   -0.495
    MERRA-2 trend 1980-2019         -0.63 +/- 0.37   -0.638
    hist-aer MMM 1979-2014          -0.36 +/- 0.04   -0.393 +/- 0.091
    hist-GHG MMM 1979-2014          +0.12 +/- 0.04   +0.068 +/- 0.043
    (trends m/s/decade; the paper's +/- is a 90% CI, ours is sigma/sqrt(N)
     across models. JRA-3Q supersedes the paper's JRA-55, so it differs.)

CAUTION ON THE TREND WINDOW. The paper's headline weakening is for 1979-2019.
The same ERA5 data gives only -0.231 for 1979-2014 and -0.233 for 1981-2014:
the weakening is concentrated in 2015-2019. The ClimTrendBench figures use
1981-2014 and 1981-2020 to stay consistent with the rest of the benchmark, so
their ERA5 trend is roughly half the published value. That is a window
difference, not a disagreement, and should be said so in any caption.

Two other deliberate departures from the paper: the multi-model mean here pools
members rather than weighting by model (so large ensembles such as CanESM5 carry
more weight), and there is no piControl baseline, so the comparison with the
forced ensembles is descriptive rather than a formal detection result.

Outputs, one file per dataset (restartable — existing files are skipped):

    data/eswj/ua_<key>_eswj_jja_1981_2014.nc          yearly index time series
    data/eswj_trends/ua_<key>_eswj_jja_trend_1981_2014.nc   per-member trend + clim

VERTICAL LEVEL — read this before trusting the numbers
------------------------------------------------------
200 hPa is the target (Dong et al.). No single level is native to every archive,
so `--levels` gives an order of preference — default 200 then 250 — and the
first natively present level wins. Interpolation is OFF by default: reaching
200 hPa from the 250/100 hPa pair straddles the jet core and put ERA5's
climatology 5.5 m/s low, so a dataset with no preferred level is reported as
missing rather than fabricated. The level actually used is recorded per file in
the `level_method` attribute, and a fallback says so explicitly.

  native 200 hPa (9)
    amip, amip_piforcing, ace2_37, ace2_fixed, ngcm, ACE2-ERA5, cBottle-1-3,
    hist-aer, hist-GHG, and era5 via the LESFMIP copy

  falls back to 250 hPa — 200 hPa would need new data (6)
    era5 if read from /project/tas1/AIMIP/data/ERA5 (250/100 only),
    NeuralGCM, NeuralGCM-HRD, ArchesWeather, ArchesWeatherGen, MD-1p5
    — the AIMIP submissions carry 1000/850/700/500/250/100/50 hPa only

  dropped from the DAMIP ensembles
    hist-aer and hist-GHG CNRM-CM6-1 and IPSL-CM6A-LR store 250 hPa despite
    being named `ua_200mb_*`. They are excluded rather than mixed in, because a
    mixed-level ensemble corrupts the spread the map stippling is built on.
    Getting their 200 hPa ua from ESGF would restore them.

ERA5 has two copies on disk and they carry different levels, so --era5-source
picks between them; "auto" (default) follows the level preference, which means
the LESFMIP copy when 200 hPa is wanted.

Usage
-----
    python process_trends_eswj.py                       # 200 hPa, 250 fallback
    python process_trends_eswj.py --levels 250          # 250 hPa only
    python process_trends_eswj.py --allow-interp        # re-enable interpolation
    python process_trends_eswj.py --datasets era5 amip hist-aer
    python process_trends_eswj.py --start 1979 --end 2024
    python process_trends_eswj.py --force               # overwrite existing
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import argparse
import gc
import glob
import hashlib
import os
import re
import sys
import time

import dask
import numpy as np
import xarray as xr

# Midway3 login/compute nodes report 64 cores, so dask's default thread pool
# would hold ~64 chunks of a 5 GB ACE2 member in flight at once and OOM the
# node. The work here is I/O-bound reduction, so a small pool is no slower.
dask.config.set(scheduler="threads", num_workers=int(os.environ.get("ESWJ_DASK_WORKERS", "4")))
dask.config.set({"array.chunk-size": "64MiB", "array.slicing.split-large-chunks": True})

BASE_DIR = paths.CTB_DIR
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.aimip_utils import detect_var_name, get_season

# Reuse the monthly-normalisation quirks handling (valid_time, sample dim,
# duplicate/non-datetime times) already shared by the rest of this pipeline.
from process_trends_main_atl import (
    _close_xarray_obj,
    _ensure_member_id_dim,
    _extract_ace2_full_member_id,
    _prepare_monthly_data,
)

xr.set_options(file_cache_maxsize=4)

# =============================================================================
# Configuration
# =============================================================================
SEASON_LABEL = "JJA"
SEASON_SUFFIX = "jja"
START_YEAR = 1981
END_YEAR = 2014
N_YEARS = END_YEAR - START_YEAR + 1

# Members covering less than this fraction of the period get no trend, so that a
# short-window fit is never compared against a full-period one.
MIN_COVERAGE_FRAC = 0.9

# ESWJ box, Dong et al. (2024). Dong et al. use 200 hPa; 250 hPa is the default
# here because it is native to 12 of the 14 archives instead of 9 (see module
# docstring). Override with --plev.
ESWJ_LAT = (35.0, 45.0)
ESWJ_LON = (30.0, 120.0)
ESWJ_PLEV_HPA = 200.0

# Level policy: take the first of these that the archive carries natively, and
# never interpolate. 200 hPa is the Dong et al. definition and is what we want;
# 250 hPa is the fallback for the five AIMIP emulators and the AIMIP ERA5 copy,
# whose submissions jump straight from 250 to 100 hPa. Interpolating across that
# gap damps the jet core (it put ERA5's climatology 5.5 m/s low), so a dataset
# with neither level is reported as missing rather than fabricated.
LEVEL_PREFERENCE = (200.0, 250.0)
ALLOW_INTERP = False

# Level of the precomputed LESFMIP DAMIP indices — fixed by what was extracted.
DAMIP_INDEX_PLEV_HPA = 200.0
STRICT_LEVEL = False

# Which ERA5 copy to read: "aimip" (the ClimTrendBench archive — 250 and 100 hPa,
# no 200), "lesfmip" (native 200 hPa, 1979-2023), or "auto". Default "auto" so
# the level preference decides: wanting 200 hPa exactly means reading the LESFMIP
# copy, since the AIMIP one would only reach 200 hPa by interpolation.
ERA5_SOURCE = "auto"

TS_DIR = os.path.join(BASE_DIR, "data", "eswj")
TREND_DIR = os.path.join(BASE_DIR, "data", "eswj_trends")

LESFMIP_DIR = os.path.join(paths.CMIP6_DIR, "IPCC_figure/lesfmip_figures")

VAR_ALIASES = ["ua", "u", "u_component_of_wind", "U", "ugrd-pres-an-gauss"]

# Individual AMIP members are 6-21 GB, so reads have to stay chunked. `chunks={}`
# hands back a single dask chunk and exhausts memory; "auto" caps chunk size and
# does not assume a dimension name (ERA5 files dimension time as `valid_time`).
OPEN_CHUNKS = "auto"

# AIMIP models carried by the recent ace2_fixed figures (see plot_fig10_atl_jet_ace2_fixed.py)
AIMIP_MODELS = [
    "ACE2-ERA5",
    "NeuralGCM",
    "NeuralGCM-HRD",
    "ArchesWeather",
    "ArchesWeatherGen",
    "MD-1p5",
    "cBottle-1-3",
]

# DAMIP single-forcing ESWJ indices precomputed by the LESFMIP repo, keyed by the
# pressure level they were extracted at. Only 200 hPa exists today because that
# is the only upper-level ua the LESFMIP archive holds for hist-aer. When a
# 250 hPa index is produced (needs an ESGF pull, see module docstring), register
# it here as `250: <path>` and it is picked up automatically at --plev 250.
#
# Only hist-aer is active; the other two forcings are one uncomment away.
DAMIP_INDEX_FILES = {
    "hist-aer": {
        200: f"{LESFMIP_DIR}/processed_data/hist-aer_eswj_JJA_2.5deg.nc",
    },
    "hist-GHG": {
        200: f"{LESFMIP_DIR}/processed_data/hist-GHG_eswj_JJA_2.5deg.nc",
    },
    # "hist-nat": {200: f"{LESFMIP_DIR}/processed_data/hist-nat_eswj_JJA_2.5deg.nc"},
}

# Restrict every DAMIP forcing to the members present in all of them. As stored,
# hist-aer has 85 members and hist-GHG 100, overlapping in 57: hist-aer carries 7
# MIROC6 members hist-GHG lacks, and hist-GHG carries 21 extra CanESM5 members.
# Comparing the raw ensembles would partly measure which models dominate each
# one rather than the forcing response, so the intersection is used instead.
DAMIP_COMMON_MEMBERS = True

# Restrict the DAMIP ensembles to the models Dong et al. (2022) used, so the
# comparison is a replication rather than a loose analogue. Of their eight, five
# are reachable here: CNRM-CM6-1 and IPSL-CM6A-LR are stored at 250 hPa despite
# `ua_200mb_*` filenames, and GISS-E2-1-G has no hist-aer file at all. Set to
# None to use every model on disk.
DAMIP_MODEL_SUBSET = (
    "BCC-CSM2-MR", "CanESM5", "CNRM-CM6-1", "GISS-E2-1-G",
    "HadGEM3-GC31-LL", "IPSL-CM6A-LR", "MIROC6", "MRI-ESM2-0",
)

# Cap members per model. Without it CanESM5's 30 members are 53% of the pool, so
# the ensemble percentile is mostly one model's internal variability. Members are
# kept in realisation order (r1, r2, ...), which is deterministic and matches how
# DAMIP submissions are numbered. None disables the cap.
DAMIP_MAX_MEMBERS_PER_MODEL = 5


# =============================================================================
# Vertical level: native selection, else log-p interpolation
# =============================================================================
_LEVEL_NAMES = ("plev", "lev_p", "level", "pressure_level", "lev", "pressure")


def _level_coord_name(da):
    for name in _LEVEL_NAMES:
        if name in da.dims or name in da.coords:
            return name
    return None


def _levels_in_hpa(da, name):
    """Return the level coordinate converted to hPa."""
    vals = np.asarray(da[name].values, dtype=float)
    units = str(da[name].attrs.get("units", "")).strip().lower()
    if units in {"pa", "pascal", "pascals"}:
        return vals / 100.0
    if units in {"hpa", "hectopascal", "hectopascals", "mbar", "mb", "millibar"}:
        return vals
    # Unitless: ACE2/NGCM store hPa, CMIP-style files store Pa.
    return vals / 100.0 if np.nanmax(vals) >= 10000.0 else vals


def select_level(da, target_hpa=None, tol_hpa=1.0, preference=None):
    """Take the first natively-present level in `preference`, else fail.

    Returns (DataArray, method_string). Nearest-neighbour selection is never
    used, and interpolation only when ALLOW_INTERP is set: a silent 50 hPa
    substitution, or a value interpolated across the 250-100 hPa gap that
    straddles the jet core, is worse than an explicit gap in the figure.
    """
    prefs = tuple(preference) if preference is not None else (
        (float(target_hpa),) if target_hpa is not None else tuple(LEVEL_PREFERENCE)
    )
    primary = prefs[0]

    name = _level_coord_name(da)
    if name is not None and (da[name].ndim > 0 and da.sizes.get(name, 1) > 1):
        lev_hpa = _levels_in_hpa(da, name)
        for want in prefs:
            hit = np.where(np.abs(lev_hpa - want) <= tol_hpa)[0]
            if hit.size:
                i = int(hit[0])
                note = "" if want == primary else f" ({primary:g} hPa absent from archive)"
                return da.isel({name: i}, drop=True), f"native {lev_hpa[i]:g} hPa{note}"
        if not ALLOW_INTERP:
            raise ValueError(
                f"none of {', '.join(f'{p:g}' for p in prefs)} hPa present; "
                f"archive has {', '.join(f'{v:g}' for v in lev_hpa)} hPa "
                "(rerun with --allow-interp to interpolate instead)"
            )

    target_hpa = primary
    name = _level_coord_name(da)
    if name is None:
        return da, "no vertical coordinate (assumed single level)"

    if da[name].ndim == 0 or da.sizes.get(name, 1) == 1:
        lev = float(np.atleast_1d(_levels_in_hpa(da, name))[0])
        if abs(lev - target_hpa) > tol_hpa:
            raise ValueError(f"single level {lev} hPa != target {target_hpa} hPa")
        return da.squeeze(name, drop=True) if name in da.dims else da, f"native {lev:g} hPa"

    # Work on the level coordinate in its stored order and only ever pull out
    # the one or two single-level slabs needed. Sorting or interpolating the
    # full 4-D array first would rechunk several GB per member before the
    # reduction that makes it small.
    lev_hpa = _levels_in_hpa(da, name)

    exact = np.where(np.abs(lev_hpa - target_hpa) <= tol_hpa)[0]
    if exact.size:
        i = int(exact[0])
        return da.isel({name: i}, drop=True), f"native {lev_hpa[i]:g} hPa"

    if target_hpa < lev_hpa.min() or target_hpa > lev_hpa.max():
        raise ValueError(
            f"{target_hpa} hPa outside available levels "
            f"[{lev_hpa.min():g}, {lev_hpa.max():g}] hPa — would be extrapolation"
        )

    # Bracketing levels, then a manual linear-in-log(p) blend of two slabs.
    i_below = int(np.argmin(np.where(lev_hpa < target_hpa, target_hpa - lev_hpa, np.inf)))
    i_above = int(np.argmin(np.where(lev_hpa > target_hpa, lev_hpa - target_hpa, np.inf)))
    p_below, p_above = float(lev_hpa[i_below]), float(lev_hpa[i_above])

    w = (np.log(target_hpa) - np.log(p_below)) / (np.log(p_above) - np.log(p_below))
    out = da.isel({name: i_below}, drop=True) * (1.0 - w) + da.isel({name: i_above}, drop=True) * w
    return out, f"log-p interpolated to {target_hpa:g} hPa from {p_below:g} and {p_above:g} hPa"


# =============================================================================
# ESWJ index
# =============================================================================
def _rename_lat_lon(da):
    ren = {}
    for cand, std in (("latitude", "lat"), ("longitude", "lon")):
        if cand in da.dims or cand in da.coords:
            ren[cand] = std
    return da.rename(ren) if ren else da


def eswj_index(da, lat_bounds=ESWJ_LAT, lon_bounds=ESWJ_LON):
    """cos(lat)-weighted box mean of u over the ESWJ domain."""
    da = _rename_lat_lon(da)
    if "lat" not in da.dims or "lon" not in da.dims:
        raise ValueError(f"need lat/lon dims, got {da.dims}")

    # Box is 30-120E, so work in a 0-360 longitude convention.
    if float(da["lon"].min()) < 0.0:
        da = da.assign_coords(lon=(da["lon"] % 360.0))

    # sortby reindexes the whole array, so only pay for it where the axis is
    # not already ascending (ERA5 latitude descends; wrapped longitudes jump).
    for axis in ("lon", "lat"):
        vals = np.asarray(da[axis].values, dtype=float)
        if vals.size > 1 and not np.all(np.diff(vals) > 0):
            da = da.sortby(axis)

    box = da.sel(lat=slice(*lat_bounds), lon=slice(*lon_bounds))
    if box.sizes.get("lat", 0) == 0 or box.sizes.get("lon", 0) == 0:
        raise ValueError(
            f"empty ESWJ box: lat={lat_bounds} lon={lon_bounds} on grid "
            f"lat[{float(da.lat.min()):g},{float(da.lat.max()):g}] "
            f"lon[{float(da.lon.min()):g},{float(da.lon.max()):g}]"
        )

    weights = np.cos(np.deg2rad(box["lat"]))
    idx = box.weighted(weights).mean(("lat", "lon"), skipna=True)
    idx.name = "eswj"
    idx.attrs["long_name"] = "Eurasian southwesterly jet index"
    idx.attrs["units"] = "m s-1"
    idx.attrs["domain"] = (
        f"{lat_bounds[0]:g}-{lat_bounds[1]:g}N, {lon_bounds[0]:g}-{lon_bounds[1]:g}E, "
        f"{ESWJ_PLEV_HPA:g} hPa, {SEASON_LABEL} mean, cos(lat)-weighted"
    )
    idx.attrs["n_gridpoints"] = int(box.sizes["lat"] * box.sizes["lon"])
    return idx


# Spatial reduction applied to each member after level selection. Swapping this
# lets process_trends_eswj_spatial.py reuse every loader below to return
# regional u fields instead of the collapsed box-mean index.
REDUCE_FN = eswj_index


def _reduce(da):
    return REDUCE_FN(da)


# =============================================================================
# Trend with AR(1)-adjusted significance
# =============================================================================
def _trend_1d(x, y):
    """OLS slope plus a lag-1-autocorrelation-adjusted p-value.

    Returns slope, intercept, r, p_ols, p_eff, stderr, n_eff, n_used.
    The effective sample size follows the standard AR(1) reduction
    n_eff = n * (1 - r1) / (1 + r1) applied to the regression residuals
    (Bretherton et al. 1999), which is the appropriate correction for a
    trend in an autocorrelated series.

    Members covering less than MIN_COVERAGE_FRAC of the period return NaN
    rather than a trend over a shorter, non-comparable sub-period: one AMIP
    member (CESM2-WACCM-FV2_r2i) has only 15 of 34 valid JJA seasons, and its
    short-window trend was a factor of five larger than the ensemble mean.
    """
    nan8 = (np.nan,) * 8
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    n_required = max(5, int(np.ceil(MIN_COVERAGE_FRAC * x.size)))
    if good.sum() < n_required:
        return nan8
    x, y = x[good], y[good]
    n = x.size

    from scipy import stats as _st

    slope, intercept, r, p_ols, stderr = _st.linregress(x, y)

    resid = y - (slope * x + intercept)
    if np.std(resid) <= 0:
        return slope, intercept, r, p_ols, p_ols, stderr, float(n), float(n)
    r1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    r1 = 0.0 if not np.isfinite(r1) else min(max(r1, 0.0), 0.95)
    n_eff = n * (1.0 - r1) / (1.0 + r1)
    n_eff = max(n_eff, 3.0)

    # Rescale the OLS standard error by sqrt(n/n_eff) and retest on n_eff-2 dof.
    stderr_eff = stderr * np.sqrt(n / n_eff)
    t_eff = slope / stderr_eff if stderr_eff > 0 else np.nan
    p_eff = float(2.0 * _st.t.sf(abs(t_eff), df=n_eff - 2.0)) if np.isfinite(t_eff) else np.nan

    return slope, intercept, r, p_ols, p_eff, stderr, float(n_eff), float(n)


def reindex_to_period(da, dim="time"):
    """Pad the series onto the full START_YEAR..END_YEAR axis.

    Without this the coverage rule is judged against however many years the
    archive happens to contain, not the period asked for, so a record ending
    early (amip-piForcing stops in 2015) silently yields a short-window trend
    under a 1981-2020 label.
    """
    if dim not in da.dims:
        return da
    return da.reindex({dim: np.arange(START_YEAR, END_YEAR + 1)})


def compute_trend(idx, dim="time"):
    """Per-member trend of an ESWJ index series. Slope is per year."""
    idx = reindex_to_period(idx, dim)
    res = xr.apply_ufunc(
        _trend_1d,
        idx[dim].astype(float),
        idx,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], [], [], [], [], [], [], []],
        vectorize=True,
        output_dtypes=[float] * 8,
    )
    names = ["slope", "intercept", "r", "p_ols", "p_ar1", "stderr", "n_eff", "n_used"]
    ds = xr.Dataset({n: v for n, v in zip(names, res)})

    ds["slope"].attrs = {"long_name": "ESWJ linear trend", "units": "m s-1 yr-1"}
    ds["slope_per_decade"] = ds["slope"] * 10.0
    ds["slope_per_decade"].attrs = {
        "long_name": "ESWJ linear trend per decade",
        "units": "m s-1 decade-1",
    }
    ds["p_ols"].attrs = {"long_name": "two-sided p-value, OLS, no autocorrelation correction"}
    ds["p_ar1"].attrs = {
        "long_name": "two-sided p-value using AR(1) effective sample size of residuals"
    }
    ds["n_eff"].attrs = {"long_name": "AR(1) effective sample size"}
    ds["n_used"].attrs = {
        "long_name": "number of valid seasons used in the fit",
        "comment": (
            f"NaN slope means coverage fell below {MIN_COVERAGE_FRAC:.0%} of the "
            f"{N_YEARS}-season period, so no trend was fit"
        ),
    }
    ds["climatology"] = idx.mean(dim, skipna=True)
    ds["climatology"].attrs = {
        "long_name": f"{START_YEAR}-{END_YEAR} mean ESWJ",
        "units": "m s-1",
    }
    return ds


# =============================================================================
# I/O — float32, compressed, atomic temp-then-rename
# =============================================================================
def _script_fingerprint():
    """Hash of the source as loaded, snapshotted at import.

    Read once rather than per write, so editing the file mid-run cannot stamp
    outputs with a hash of code that did not produce them.
    """
    global _SCRIPT_SHA
    if _SCRIPT_SHA is None:
        with open(os.path.abspath(__file__), "rb") as fh:
            _SCRIPT_SHA = hashlib.sha256(fh.read()).hexdigest()[:12]
    return _SCRIPT_SHA


_SCRIPT_SHA = None


def _provenance(source_desc, level_method, extra=None):
    attrs = {
        "title": f"ESWJ index ({SEASON_LABEL}) — Dong et al. (2024) definition",
        "eswj_domain": (
            f"lat {ESWJ_LAT[0]:g}-{ESWJ_LAT[1]:g}N, lon {ESWJ_LON[0]:g}-{ESWJ_LON[1]:g}E, "
            f"{ESWJ_PLEV_HPA:g} hPa"
        ),
        "spatial_average": "cos(lat)-weighted mean over the box",
        "season": SEASON_LABEL,
        "period": f"{START_YEAR}-{END_YEAR}",
        "level_method": level_method,
        "source_inputs": source_desc,
        "created_by": os.path.abspath(__file__),
        "code_version": f"sha256:{_script_fingerprint()}",
        "command": " ".join([sys.executable] + sys.argv),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        attrs.update(extra)
    return attrs


def write_nc(ds, out_path, attrs):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ds = ds.copy()
    ds.attrs.update(attrs)

    encoding = {}
    for name, var in ds.variables.items():
        if np.issubdtype(var.dtype, np.floating):
            encoding[name] = {"dtype": "float32", "zlib": True, "complevel": 4}
        elif np.issubdtype(var.dtype, np.integer):
            encoding[name] = {"zlib": True, "complevel": 4}

    tmp = f"{out_path}.tmp{os.getpid()}"
    ds.to_netcdf(tmp, encoding=encoding)
    os.replace(tmp, out_path)
    print(f"    wrote {os.path.relpath(out_path, BASE_DIR)}", flush=True)


# =============================================================================
# Loaders — each returns (index_da, source_desc, level_method)
# =============================================================================
def _index_from_member_files(files, member_id_fn, source_desc, decode_kw=None):
    """Open one file per member, take u200, reduce to the ESWJ index, concat."""
    members, level_method = [], None
    for mid, path in enumerate(files, start=1):
        ds = None
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks=OPEN_CHUNKS, **(decode_kw or {}))
            var = detect_var_name(ds, VAR_ALIASES)
            if var is None:
                print(f"    warning: no u variable in {os.path.basename(path)}", flush=True)
                continue

            da = _prepare_monthly_data(ds[var], yrstart=START_YEAR, yrend=END_YEAR, plev=None)
            da = da.squeeze(drop=True) if "bnds" in da.dims else da
            da, method = select_level(da)
            level_method = level_method or method
            if method != level_method:
                raise ValueError(f"inconsistent level method across members: {method} vs {level_method}")

            idx = _reduce(da)
            idx = get_season(idx, season=SEASON_LABEL)
            idx = idx.sel(time=slice(START_YEAR, END_YEAR)).compute()
            members.append(_ensure_member_id_dim(idx, member_id_fn(path, mid)))
        except Exception as exc:
            print(f"    warning: {os.path.basename(path)}: {exc}", flush=True)
        finally:
            _close_xarray_obj(ds)
            gc.collect()

    if not members:
        return None, source_desc, level_method
    # expand_dims gives each member a <U{len(id)} coord and the concat casts them
    # all to the FIRST member's width, which silently truncated amip-piForcing to
    # 14 characters: 'HadGEM3-GC31-LL_r1i1p1f3' became 'HadGEM3-GC31-L'. Any
    # downstream split("_")[0] then reads a model name matching nothing, which
    # quietly drops a model from paired comparisons. Widen every member's coord to
    # the longest id present BEFORE concatenating. Done per member rather than from
    # a collected list because a member may already carry a multi-element
    # member_id dim, in which case the counts would not line up.
    width = max(
        max((len(str(v)) for v in np.atleast_1d(m["member_id"].values)), default=1)
        for m in members
    )
    members = [
        m.assign_coords(
            member_id=np.array([str(v) for v in np.atleast_1d(m["member_id"].values)],
                               dtype=f"<U{width}")
        )
        for m in members
    ]
    out = xr.concat(members, dim="member_id")
    return out.sortby("member_id"), source_desc, level_method


ERA5_AIMIP_GLOB = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/ua/*.nc")
ERA5_LESFMIP_FILE = (
    f"{LESFMIP_DIR}/raw_data/Reanalysis/era5_monthly_u_component_of_wind_200_850hPa.nc"
)


def _era5_source_path():
    """Pick the ERA5 copy to read.

    Two exist and they carry different levels:
      aimip   /project/tas1/AIMIP/data/ERA5 — 1940-2024, 0.25deg, levels
              10/50/100/250/500/700/850/1000 hPa. Used by the rest of
              ClimTrendBench, but has no 200 hPa, so a 200 hPa target is
              log-p interpolated across the 250-100 hPa gap.
      lesfmip  the LESFMIP reanalysis file — 1979-2023, 0.25deg, native
              200 and 850 hPa only.
      auto    whichever carries the target level natively.
    """
    aimip = sorted(glob.glob(ERA5_AIMIP_GLOB))
    aimip = aimip[0] if aimip else None

    if ERA5_SOURCE == "aimip":
        return aimip or ERA5_LESFMIP_FILE
    if ERA5_SOURCE == "lesfmip":
        return ERA5_LESFMIP_FILE
    # auto: whichever copy carries the primary preferred level natively.
    if abs(float(LEVEL_PREFERENCE[0]) - 200.0) < 1.0:
        return ERA5_LESFMIP_FILE
    return aimip or ERA5_LESFMIP_FILE


# Reanalyses beyond ERA5. Dong et al. (2022) establish observational uncertainty
# from four products; these two are the ones held locally, both at native
# 200 hPa. JRA-3Q supersedes the paper's JRA-55; NCEP is not on disk.
REANALYSIS_FILES = {
    "jra3q": f"{LESFMIP_DIR}/raw_data/Reanalysis/jra3q_monthly_u_component_of_wind_200_850hPa.nc",
    "merra2": f"{LESFMIP_DIR}/raw_data/Reanalysis/merra2_monthly_u_component_of_wind_200_850hPa.nc",
}


def _load_reanalysis_file(path):
    """Single-file reanalysis -> ESWJ reduction. Shared by ERA5, JRA-3Q, MERRA-2."""
    if not os.path.isfile(path):
        return None, path, None
    ds = xr.open_dataset(path, chunks=OPEN_CHUNKS)
    var = detect_var_name(ds, VAR_ALIASES)
    if var is None:
        _close_xarray_obj(ds)
        return None, path, None
    da = ds[var]
    # ERA5 CDS files dimension time as `valid_time`; make it the indexed `time`
    # dim so the year subsetting below has something to select on.
    if "valid_time" in da.dims:
        da = da.rename({"valid_time": "time"})
    da = _prepare_monthly_data(da, yrstart=START_YEAR, yrend=END_YEAR, plev=None)
    da, method = select_level(da)
    idx = _reduce(da)
    idx = get_season(idx, season=SEASON_LABEL).sel(time=slice(START_YEAR, END_YEAR)).compute()
    _close_xarray_obj(ds)
    return _ensure_member_id_dim(idx, 1), path, method


def load_era5():
    return _load_reanalysis_file(_era5_source_path())


def load_amip():
    base = os.path.join(paths.CMIP6_DIR, "amip/180x360/ua")
    return _index_from_member_files(
        sorted(glob.glob(os.path.join(base, "*.nc"))), lambda p, m: m, f"{base}/*.nc"
    )


def load_amip_piforcing():
    base = os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/ua")
    return _index_from_member_files(
        sorted(glob.glob(os.path.join(base, "*.nc"))), lambda p, m: m, f"{base}/*.nc"
    )


def load_ace2_37():
    base = os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/ua")
    return _index_from_member_files(
        sorted(glob.glob(os.path.join(base, "*.nc"))),
        lambda p, m: _extract_ace2_full_member_id(p),
        f"{base}/*.nc",
    )


def load_ace2_fixed():
    base = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/ua")
    return _index_from_member_files(
        sorted(glob.glob(os.path.join(base, "*.nc"))),
        lambda p, m: _extract_ace2_full_member_id(p),
        f"{base}/*.nc",
    )


def load_ngcm():
    base = os.path.join(paths.NGCM_RAW_DIR, "u_component_of_wind")
    return _index_from_member_files(
        sorted(glob.glob(os.path.join(base, "*.nc"))), lambda p, m: m, f"{base}/*.nc"
    )


def load_aimip(source_id):
    # ACE2-ERA5's gn copy is on native model layers; only gr carries pressure levels.
    grid = "gr" if source_id == "ACE2-ERA5" else None
    pat = os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/ua/Amon/ua_Amon_{source_id}*")
    pat += f"{grid}*.nc" if grid else ".nc"
    files = sorted(glob.glob(pat))
    return _index_from_member_files(files, lambda p, m: m, pat)


def _damip_files_preferring_amon(forcing, plev_mb=None):
    # plev_mb was defaulted to int(DAMIP_INDEX_PLEV_HPA), which Python binds ONCE
    # at import. Overriding the module global afterwards (as process_eswj_forcings
    # does for 850 hPa) left this pinned at 200 and silently globbed ua_200mb_*,
    # so every member failed the level check. Resolve at call time instead.
    if plev_mb is None:
        plev_mb = int(DAMIP_INDEX_PLEV_HPA)
    """One LESFMIP source file per model for `forcing`, preferring Amon over day.

    Several models ship both an `_Amon_` and a `_day_` file for the same
    members. The LESFMIP reader globs `ua_200mb*nc` and takes both, which is why
    its precomputed indices carry each such member twice under one id. Keeping a
    single file per model removes the double-count at the source. A few models
    (CNRM-CM6-1, IPSL-CM6A-LR) exist only as day, so day is kept where Amon is
    absent rather than dropped.
    """
    pattern = f"{LESFMIP_DIR}/raw_data/{forcing}/71x144/ua/ua_{plev_mb:g}mb_CMIP6_*_{forcing}_*.nc"
    by_model = {}
    for path in sorted(glob.glob(pattern)):
        m = re.match(
            rf"^ua_{plev_mb:g}mb_CMIP6_(.+?)_(Amon|day)_{re.escape(forcing)}_.*\.nc$",
            os.path.basename(path),
        )
        if m is None:
            continue
        model, freq = m.group(1), m.group(2)
        if model not in by_model or (freq == "Amon" and by_model[model][1] == "day"):
            by_model[model] = (path, freq)
    return {m: p for m, (p, _f) in sorted(by_model.items())}


def _damip_member_ids(forcing):
    """Member ids actually usable for `forcing` — i.e. those on the right level.

    Some files named `ua_200mb_*` in fact store 250 hPa (CNRM-CM6-1 and
    IPSL-CM6A-LR), so membership is decided by the stored `plev`, not the name.
    """
    ids = set()
    for path in _damip_files_preferring_amon(forcing).values():
        with xr.open_dataset(path) as ds:
            if "member_id" not in ds.coords:
                continue
            lev = ds["plev"] if "plev" in ds.coords else None
            if lev is not None:
                lev_hpa = float(np.atleast_1d(_levels_in_hpa(ds, "plev"))[0])
                if abs(lev_hpa - DAMIP_INDEX_PLEV_HPA) > 1.0:
                    continue
            ids |= {str(m) for m in ds["member_id"].values}
    return ids


def _realisation_number(member_id):
    """Numeric realisation index from e.g. 'CanESM5_r10i1p1f1' -> 10.

    Needed because sorting the ids as strings puts r10 before r2.
    """
    m = re.search(r"_r(\d+)", str(member_id))
    return int(m.group(1)) if m else 10**6


def _apply_damip_selection(ids):
    """Restrict to the paper's models and cap members per model."""
    keep = []
    by_model = {}
    for mid in ids:
        model = str(mid).split("_")[0]
        if DAMIP_MODEL_SUBSET is not None and model not in DAMIP_MODEL_SUBSET:
            continue
        by_model.setdefault(model, []).append(str(mid))
    for model, mids in by_model.items():
        mids = sorted(mids, key=_realisation_number)
        if DAMIP_MAX_MEMBERS_PER_MODEL is not None:
            mids = mids[:DAMIP_MAX_MEMBERS_PER_MODEL]
        keep.extend(mids)
    return keep


def _damip_common_members(cache={}):
    """Members shared by every enabled DAMIP forcing, so the forcings are paired."""
    if not DAMIP_COMMON_MEMBERS or len(DAMIP_INDEX_FILES) < 2:
        return None
    if "ids" in cache:
        return cache["ids"]
    sets = [s for s in (_damip_member_ids(f) for f in DAMIP_INDEX_FILES) if s]
    cache["ids"] = sorted(set.intersection(*sets)) if len(sets) >= 2 else None
    return cache["ids"]


def load_damip(forcing):
    """DAMIP single-forcing fields from the LESFMIP raw tree, reduced by REDUCE_FN.

    Computed from the gridded 200 hPa files rather than LESFMIP's precomputed
    index, so that the index and the maps describe exactly the same ensemble and
    neither inherits the duplicate members or the mislabelled-level files.

    Only 200 and 850 mb exist for these forcings, so 200 hPa is used whatever the
    target level is, and the difference is recorded in `level_method`.
    """
    files = _damip_files_preferring_amon(forcing)
    if not files:
        return None, f"{forcing}: no files under {LESFMIP_DIR}/raw_data", None

    members = []
    for model, path in files.items():
        ds = None
        try:
            ds = xr.open_dataset(path, chunks=OPEN_CHUNKS)
            var = detect_var_name(ds, VAR_ALIASES) or "ua"
            da = _prepare_monthly_data(ds[var], yrstart=START_YEAR, yrend=END_YEAR, plev=None)
            da, _method = select_level(da, target_hpa=DAMIP_INDEX_PLEV_HPA)
            red = _reduce(da)
            red = get_season(red, season=SEASON_LABEL).sel(time=slice(START_YEAR, END_YEAR))
            members.append(red.compute())
        except Exception as exc:
            print(f"    warning: {os.path.basename(path)}: {exc}", flush=True)
        finally:
            _close_xarray_obj(ds)
            gc.collect()

    if not members:
        return None, f"{forcing}: no usable members", None

    out = xr.concat(members, dim="member_id")
    out = out.assign_coords(member_id=[str(m) for m in out["member_id"].values])
    out = out.drop_duplicates("member_id", keep="first")

    common = _damip_common_members()
    if common:
        n_before = out.sizes["member_id"]
        out = out.sel(member_id=[m for m in common if m in set(out["member_id"].values)])
        print(
            f"    {forcing}: {n_before} -> {out.sizes['member_id']} members "
            f"(common to {', '.join(DAMIP_INDEX_FILES)})",
            flush=True,
        )

    sel = _apply_damip_selection(out["member_id"].values)
    if sel and len(sel) < out.sizes["member_id"]:
        n_before = out.sizes["member_id"]
        out = out.sel(member_id=sel)
        mods = sorted({str(m).split("_")[0] for m in out["member_id"].values})
        print(
            f"    {forcing}: {n_before} -> {out.sizes['member_id']} members after "
            f"Dong et al. model subset + max {DAMIP_MAX_MEMBERS_PER_MODEL}/model "
            f"({len(mods)} models: {', '.join(mods)})",
            flush=True,
        )

    src = f"{LESFMIP_DIR}/raw_data/{forcing}/71x144/ua/ (Amon preferred over day)"
    if abs(DAMIP_INDEX_PLEV_HPA - ESWJ_PLEV_HPA) <= 1.0:
        method = f"native {DAMIP_INDEX_PLEV_HPA:g} hPa (LESFMIP 2.5deg grid)"
    else:
        method = (
            f"LEVEL MISMATCH: {DAMIP_INDEX_PLEV_HPA:g} hPa, not the "
            f"{ESWJ_PLEV_HPA:g} hPa target — LESFMIP holds these forcings only at "
            "200 and 850 mb, so they cannot be put on the target level without an "
            "ESGF download (LESFMIP 2.5deg grid)"
        )
        if STRICT_LEVEL:
            raise ValueError(method)
        print(
            f"    NOTE: {forcing} is at {DAMIP_INDEX_PLEV_HPA:g} hPa, "
            f"target is {ESWJ_PLEV_HPA:g} hPa",
            flush=True,
        )
    return out, src, method


DATASETS = {
    "era5": load_era5,
    "jra3q": lambda: _load_reanalysis_file(REANALYSIS_FILES["jra3q"]),
    "merra2": lambda: _load_reanalysis_file(REANALYSIS_FILES["merra2"]),
    "amip": load_amip,
    "amip_piforcing": load_amip_piforcing,
    "ngcm": load_ngcm,
    "ace2_37": load_ace2_37,
    "ace2_fixed": load_ace2_fixed,
}
for _m in AIMIP_MODELS:
    DATASETS[_m] = (lambda mm: (lambda: load_aimip(mm)))(_m)
for _k in DAMIP_INDEX_FILES:
    DATASETS[_k] = (lambda kk: (lambda: load_damip(kk)))(_k)


# =============================================================================
# Driver
# =============================================================================
def paths_for(key):
    stem = f"ua_{key}_eswj{ESWJ_PLEV_HPA:g}_{SEASON_SUFFIX}_{START_YEAR}_{END_YEAR}"
    ts = os.path.join(TS_DIR, f"{stem}.nc")
    tr = os.path.join(TREND_DIR, f"{stem.replace('_' + SEASON_SUFFIX, '_' + SEASON_SUFFIX + '_trend', 1)}.nc")
    return ts, tr


def process(key, force=False, trends_only=False):
    ts_path, tr_path = paths_for(key)
    if not force and not trends_only and os.path.exists(ts_path) and os.path.exists(tr_path):
        print(f"  {key}: skip (outputs exist)", flush=True)
        return True

    # Recomputing a trend does not need the raw archive again — the saved index
    # is the only input — so reuse it rather than re-reading tens of GB.
    if trends_only and os.path.exists(ts_path):
        with xr.open_dataset(ts_path) as ds:
            idx = ds["eswj"].load()
            source_desc = ds.attrs.get("source_inputs", ts_path)
            level_method = ds.attrs.get("level_method", "")
        print(f"  {key}: trends from existing index", flush=True)
    else:
        print(f"  {key}: loading", flush=True)
        idx, source_desc, level_method = DATASETS[key]()
        if idx is None:
            print(f"  {key}: no input found ({source_desc})", flush=True)
            return False

    n_mem = idx.sizes.get("member_id", 1)
    n_time = idx.sizes.get("time", 0)
    print(f"  {key}: {n_mem} member(s), {n_time} years, level = {level_method}", flush=True)
    if n_time < N_YEARS:
        print(
            f"  {key}: WARNING only {n_time} of {N_YEARS} years present in "
            f"{START_YEAR}-{END_YEAR}; trend uses what is available",
            flush=True,
        )

    attrs = _provenance(source_desc, level_method, extra={"n_members": int(n_mem)})
    trend = compute_trend(idx)

    dropped = int(np.sum(~np.isfinite(np.atleast_1d(trend["slope"].values))))
    if dropped:
        print(
            f"  {key}: {dropped} member(s) dropped for <{MIN_COVERAGE_FRAC:.0%} coverage",
            flush=True,
        )

    if not trends_only or not os.path.exists(ts_path):
        write_nc(xr.Dataset({"eswj": idx}), ts_path, attrs)
    if os.path.exists(tr_path):
        os.remove(tr_path)
    write_nc(trend, tr_path, attrs)
    _close_xarray_obj(idx)
    gc.collect()
    return True


def main():
    global ESWJ_PLEV_HPA, STRICT_LEVEL, START_YEAR, END_YEAR, N_YEARS, ERA5_SOURCE
    global LEVEL_PREFERENCE, ALLOW_INTERP

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--datasets", nargs="*", default=None, help="subset of dataset keys")
    ap.add_argument(
        "--plev",
        type=float,
        default=ESWJ_PLEV_HPA,
        help=f"target pressure level in hPa (default {ESWJ_PLEV_HPA:g}; 200 = Dong et al.)",
    )
    ap.add_argument(
        "--levels", type=float, nargs="+", default=list(LEVEL_PREFERENCE),
        help="levels in hPa to try, in order of preference (default %(default)s)",
    )
    ap.add_argument(
        "--allow-interp", action="store_true",
        help="log-p interpolate when no preferred level is native (off by default)",
    )
    ap.add_argument(
        "--strict-level",
        action="store_true",
        help="fail instead of emitting a dataset that is only available on another level",
    )
    ap.add_argument("--force", action="store_true", help="recompute and overwrite existing outputs")
    ap.add_argument(
        "--trends-only",
        action="store_true",
        help="recompute trends from the saved index files, without re-reading the raw archives",
    )
    ap.add_argument(
        "--era5-source",
        choices=["aimip", "lesfmip", "auto"],
        default=ERA5_SOURCE,
        help="which ERA5 copy to read (default %(default)s; see _era5_source_path)",
    )
    ap.add_argument(
        "--start", type=int, default=START_YEAR, help=f"first year (default {START_YEAR})"
    )
    ap.add_argument(
        "--end", type=int, default=END_YEAR, help=f"last year (default {END_YEAR})"
    )
    args = ap.parse_args()

    ESWJ_PLEV_HPA = float(args.plev)
    STRICT_LEVEL = args.strict_level
    ERA5_SOURCE = args.era5_source
    LEVEL_PREFERENCE = tuple(float(x) for x in args.levels)
    ALLOW_INTERP = args.allow_interp

    # Widening the window is how the display time series is produced: the trend
    # figure stays on 1981-2014 while figS6 shows the full record. Output paths
    # carry the years, so the two never collide.
    START_YEAR = int(args.start)
    END_YEAR = int(args.end)
    N_YEARS = END_YEAR - START_YEAR + 1

    keys = args.datasets or list(DATASETS)
    unknown = [k for k in keys if k not in DATASETS]
    if unknown:
        ap.error(f"unknown datasets {unknown}; available: {list(DATASETS)}")

    os.makedirs(TS_DIR, exist_ok=True)
    os.makedirs(TREND_DIR, exist_ok=True)

    print("=" * 72, flush=True)
    print(f"ESWJ index + trends — {SEASON_LABEL} {START_YEAR}-{END_YEAR}", flush=True)
    print(
        f"  box: {ESWJ_LAT[0]:g}-{ESWJ_LAT[1]:g}N, {ESWJ_LON[0]:g}-{ESWJ_LON[1]:g}E, "
        f"{ESWJ_PLEV_HPA:g} hPa",
        flush=True,
    )
    print(f"  datasets ({len(keys)}): {', '.join(keys)}", flush=True)
    print("=" * 72, flush=True)

    ok, failed = [], []
    for i, key in enumerate(keys, start=1):
        print(f"\n[{i}/{len(keys)}] {key}", flush=True)
        try:
            good = process(key, force=args.force, trends_only=args.trends_only)
            (ok if good else failed).append(key)
        except Exception as exc:
            print(f"  {key}: FAILED — {exc}", flush=True)
            failed.append(key)
            gc.collect()

    print("\n" + "=" * 72, flush=True)
    print(f"done: {len(ok)} ok, {len(failed)} failed", flush=True)
    if failed:
        print(f"  failed/missing: {', '.join(failed)}", flush=True)
    print(f"  time series: {TS_DIR}", flush=True)
    print(f"  trends:      {TREND_DIR}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
