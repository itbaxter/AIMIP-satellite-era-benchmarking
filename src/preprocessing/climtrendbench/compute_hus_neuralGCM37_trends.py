#!/usr/bin/env python3
"""
Compute hus annual and DJF trend_clim files for the 37-member NeuralGCM ensemble.

Input:   /project/tas1/climate_2.8_csp_pe/*.zarr (37 members, sorted by start date)
         variable: specific_humidity
         dims: (time=64000, level=37, longitude=128, latitude=64) at 6-hourly
         level: standard pressure levels in hPa (1–1000)

Output:  hus_NeuralGCM37_{ann,djf}_aimip_trend_clim_1981_2014.nc
         dims: (member_id=37, plev=37, lat=64), plev in hPa

Processing strategy: one zarr at a time with dask synchronous scheduler.
Peak memory per member ≈ 1 native time chunk × full spatial = 24 MB.
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import sys
import gc
from pathlib import Path

import numpy as np
import xarray as xr
import dask
from scipy import stats

ZARR_DIR = Path(paths.NGCM_RAW_DIR)
DATA_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/main_trends")
)
START_YEAR, END_YEAR = 1981, 2014
N_YEARS = END_YEAR - START_YEAR + 1


# ---------------------------------------------------------------------------
# OLS fit
# ---------------------------------------------------------------------------

def ols_vectorized(data: np.ndarray, years: np.ndarray):
    """Vectorized OLS along axis 0.  data: (n, lev, lat)  → 5 arrays (lev, lat)."""
    n = len(years)
    xc = years - years.mean()
    ss_x = (xc ** 2).sum()
    data_c = data - data.mean(axis=0, keepdims=True)
    slope = (xc[:, None, None] * data_c).sum(axis=0) / ss_x
    intercept = data.mean(axis=0) - slope * years.mean()
    denom = np.sqrt(ss_x) * np.sqrt((data_c ** 2).sum(axis=0) + 1e-30)
    r = (xc[:, None, None] * data_c).sum(axis=0) / denom
    df = n - 2
    se = np.sqrt((1 - r ** 2) * (data_c ** 2).sum(axis=0) / (ss_x * df + 1e-30))
    t_stat = slope / (se + 1e-30)
    p_val = 2 * stats.t.sf(np.abs(t_stat), df=df).astype(np.float32)
    return (slope.astype(np.float32), intercept.astype(np.float32),
            r.astype(np.float32), p_val, se.astype(np.float32))


# ---------------------------------------------------------------------------
# Seasonal aggregation
# ---------------------------------------------------------------------------

def annual_means(zm: np.ndarray, times) -> tuple[np.ndarray, np.ndarray]:
    """zm: (time, lev, lat) monthly.  Returns (years_arr, data_arr)."""
    years = np.array([t.year for t in times], dtype=int)
    unique = np.arange(START_YEAR, END_YEAR + 1)
    out = np.zeros((len(unique), zm.shape[1], zm.shape[2]), dtype=np.float32)
    for i, yr in enumerate(unique):
        sel = years == yr
        if sel.any():
            out[i] = zm[sel].mean(axis=0)
        else:
            out[i] = np.nan
    return unique.astype(float), out


def djf_means(zm: np.ndarray, times) -> tuple[np.ndarray, np.ndarray]:
    """zm: (time, lev, lat) monthly.  Returns (djf_years, data_arr).
    DJF year Y = {Dec Y-1, Jan Y, Feb Y}. Dec 1980 present in all zarr
    members except the very last few (starting late Dec 1980); those members
    produce a 2-month DJF 1981 mean instead of 3-month — acceptable."""
    months = np.array([t.month for t in times], dtype=int)
    years = np.array([t.year for t in times], dtype=int)
    djf_year = years.copy()
    djf_year[months == 12] += 1

    djf_mask = np.isin(months, [12, 1, 2])
    zm_djf = zm[djf_mask]
    dy = djf_year[djf_mask]

    unique = np.arange(START_YEAR, END_YEAR + 1)
    out = np.zeros((len(unique), zm.shape[1], zm.shape[2]), dtype=np.float32)
    for i, yr in enumerate(unique):
        sel = dy == yr
        if sel.sum() >= 2:  # need at least Jan+Feb
            out[i] = zm_djf[sel].mean(axis=0)
        else:
            out[i] = np.nan
    return unique.astype(float), out


# ---------------------------------------------------------------------------
# Main: single pass over zarr members, derive both seasons at once
# ---------------------------------------------------------------------------

def _make_arrays(n_members, n_lev, n_lat):
    return {k: np.zeros((n_members, n_lev, n_lat), dtype=np.float32)
            for k in ("slope", "intercept", "r", "p", "stderr", "climatology")}


def _fit_season(arrs, m, zm_np, times, season):
    if season == "ann":
        years, data = annual_means(zm_np, times)
    else:
        years, data = djf_means(zm_np, times)

    valid = np.all(np.isfinite(data), axis=(1, 2))
    if valid.sum() < 10:
        print(f"    WARNING [{season}]: only {valid.sum()} valid years — NaN fill")
        for k in arrs:
            arrs[k][m] = np.nan
        return

    sl, ic, r, pv, se = ols_vectorized(data[valid].astype(np.float64), years[valid])
    arrs["slope"][m]       = sl
    arrs["intercept"][m]   = ic
    arrs["r"][m]           = r
    arrs["p"][m]           = pv
    arrs["stderr"][m]      = se
    arrs["climatology"][m] = np.nanmean(data, axis=0)


def _write_trend(arrs, season, n_members, level_vals, lat_vals):
    out = xr.Dataset(
        {k: (["member_id", "plev", "lat"], arrs[k]) for k in arrs},
        coords={
            "member_id": np.arange(n_members, dtype=np.int64),
            "plev":      level_vals,
            "lat":       lat_vals,
        },
        attrs={
            "source":         str(ZARR_DIR),
            "n_zarr_members": n_members,
            "season":         season,
            "start_year":     START_YEAR,
            "end_year":       END_YEAR,
            "units":          "kg kg-1 yr-1 (slope), kg kg-1 (climatology)",
        },
    )
    fname = f"hus_NeuralGCM37_{season}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    tmp = DATA_DIR / f".{fname}.tmp"
    out_path = DATA_DIR / fname
    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in out.data_vars}
    out.to_netcdf(tmp, encoding=enc)
    tmp.rename(out_path)
    print(f"  ✓ {out_path}")


def compute_all_trends(seasons=("ann", "djf")):
    zarr_files = sorted(ZARR_DIR.glob("*.zarr"))
    n_members = len(zarr_files)
    print(f"=== NeuralGCM-37 hus trends ({'/'.join(s.upper() for s in seasons)})  "
          f"{n_members} members ===")

    ds0 = xr.open_zarr(zarr_files[0])
    level_vals = ds0["level"].values.astype(np.float32)
    lat_vals   = ds0["latitude"].values
    ds0.close()

    n_lev, n_lat = len(level_vals), len(lat_vals)
    arrs = {s: _make_arrays(n_members, n_lev, n_lat) for s in seasons}

    for m, zf in enumerate(zarr_files):
        print(f"  [{m+1:02d}/{n_members}] {zf.name} ...", flush=True)

        with dask.config.set(scheduler="synchronous"):
            ds = xr.open_zarr(zf)
            da = ds["specific_humidity"]
            t_mask = (da["time"].dt.year >= START_YEAR - 1) & (da["time"].dt.year <= END_YEAR)
            da = da.isel(time=t_mask)
            da_zm = da.mean("longitude", skipna=True)
            monthly = da_zm.resample(time="MS").mean(skipna=True).compute()

        times  = monthly["time"].to_index().to_pydatetime()
        zm_np  = monthly.values

        for s in seasons:
            _fit_season(arrs[s], m, zm_np, times, s)

        ds.close()
        del ds, da, da_zm, monthly, zm_np
        gc.collect()

    for s in seasons:
        _write_trend(arrs[s], s, n_members, level_vals, lat_vals)


if __name__ == "__main__":
    seasons = ["ann", "djf"]
    if len(sys.argv) > 1:
        seasons = [s for s in sys.argv[1:] if s in ("ann", "djf")]

    compute_all_trends(seasons)
    print("\nDone.")
