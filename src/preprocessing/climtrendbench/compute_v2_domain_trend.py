#!/usr/bin/env python3
"""
compute_v2_domain_trend.py
==========================
Compute the 1981-2014 trend in domain-mean JJA V² (meridional wind kinetic energy)
at 250 hPa over the EU EOF domain [20-80°N, 60°W-120°E] for all datasets used
in plot_fig11_vwinds_eofs_pcs_mode1.py.

V²(year) = area_weighted_mean[ V(lat,lon,year_JJA)² ] over domain
Trend = OLS slope of V²(year) over 1981-2014 × 10  →  m²/s²/decade

Output: one .npz file per dataset under data/plev_trends/:
  cache_v2trend_{DATASET_KEY}_jja_250hPa.npz
  Keys: v2_trends (n_members,) m²/s²/decade
        member_ids (n_members,) str labels

Usage:
  python compute_v2_domain_trend.py [--recompute] [--era5-only]

Run via Slurm for full AMIP run:
  sbatch slurm_v2_domain_trend.sh
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import argparse
import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE       = Path(paths.CTB_DIR)
CACHE_DIR  = BASE / "data" / "plev_trends"

ERA5_FILE  = Path(os.path.join(paths.AIMIP_RAW_DIR, "ERA5/va/ERA5_v_component_of_wind_mon_full_plev8_1940-2024.nc"))
AMIP_DIR   = Path(os.path.join(paths.CMIP6_DIR, "amip/180x360/va"))
AMIP_PI_DIR = Path(os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/va"))
NGCM_DIR   = Path(os.path.join(paths.NGCM_RAW_DIR, "v_component_of_wind"))
ACE2_37_DIR = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs"))
ACE2_FIX_DIR = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs"))
AIMIP_BASE = Path(paths.AIMIP_RAW_DIR)

# ── Constants ─────────────────────────────────────────────────────────────────
TARGET_PLEV_HPA = 250.0
YEARS      = list(range(1981, 2015))   # 34-year period
N_YR       = len(YEARS)
JJA_MONTHS = [6, 7, 8]

# EOF domain (must match process_europe_vwind_eofs.py exactly)
LAT_MIN, LAT_MAX = 20.0, 80.0
LON_MIN, LON_MAX = -60.0, 120.0   # degrees (-180 to 180 convention)

# AIMIP models (5 members each)
AIMIP_MODELS = [
    "ACE2-ERA5",
    "NeuralGCM",
    "NeuralGCM-HRD",
    "ArchesWeather",
    "ArchesWeatherGen",
    "MD-1p5",
    "cBottle-1-3",
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def ols_slope_10yr(y_arr):
    """OLS slope for 1-D array y over YEARS, scaled to per decade."""
    x  = np.arange(N_YR, dtype=float)
    xb = x.mean()
    yb = y_arr.mean()
    ssxx = ((x - xb) ** 2).sum()
    slope = ((x - xb) * (y_arr - yb)).sum() / ssxx
    return slope * 10.0   # per decade


def select_plev(da, target_hpa=250.0):
    """Select the pressure level closest to target_hpa.
    Handles Pa or hPa coordinate named plev/lev/level/isobaricInhPa."""
    for dim in ("plev", "lev", "level", "pressure_level", "isobaricInhPa",
                "lev_p", "pressure"):
        if dim in da.dims or dim in da.coords:
            coord = da[dim].values
            # Convert Pa → hPa if values are clearly in Pa
            if coord.max() > 2000:
                coord_hpa = coord / 100.0
            else:
                coord_hpa = coord
            idx = int(np.argmin(np.abs(coord_hpa - target_hpa)))
            return da.isel({dim: idx})
    raise ValueError(f"Cannot find pressure-level dimension in {da.dims}")


def jja_annual_mean(da):
    """Annual JJA mean. Returns DataArray with year as time coordinate."""
    jja = da.where(da["time"].dt.month.isin(JJA_MONTHS), drop=True)
    return jja.groupby("time.year").mean("time")


def domain_v2(v_annual):
    """
    Area-weighted domain-mean V² for each year.

    Parameters
    ----------
    v_annual : (year, lat, lon) numpy array

    Returns
    -------
    v2 : (year,) numpy array  m²/s²
    """
    # Get lat from calling context — passed separately
    raise NotImplementedError("Use domain_v2_from_array instead")


def domain_v2_from_array(v_arr, lat_arr):
    """
    v_arr : (n_yr, nlat, nlon)  or  (nlat, nlon)  (already annual mean)
    lat_arr : (nlat,)  degrees
    Returns V2 : (n_yr,) or scalar
    """
    w = np.cos(np.deg2rad(lat_arr))   # (nlat,)
    if v_arr.ndim == 3:
        # (n_yr, nlat, nlon)
        w3 = w[np.newaxis, :, np.newaxis]
        return (v_arr ** 2 * w3).sum(axis=(-2, -1)) / (w3.sum(axis=(-2, -1)) * v_arr.shape[-1])
    else:
        w2 = w[:, np.newaxis]
        return ((v_arr ** 2) * w2).sum() / (w2.sum() * v_arr.shape[-1])


def domain_mask_lat_lon(lat, lon):
    """Return boolean masks for the EU domain given 1-D lat and lon arrays."""
    # lon can be 0-360 or -180-180
    lon_norm = lon.copy()
    if lon_norm.max() > 180:
        lon_norm = np.where(lon_norm > 180, lon_norm - 360, lon_norm)
    lat_ok = (lat >= LAT_MIN) & (lat <= LAT_MAX)
    lon_ok = (lon_norm >= LON_MIN) & (lon_norm <= LON_MAX)
    return lat_ok, lon_ok


def v2_trend_from_da(da, member_label="ERA5"):
    """
    Compute V² domain-mean trend from a DataArray.

    Parameters
    ----------
    da : xr.DataArray  dims = (time, [member_id,] lat, lon) or similar
         time should be monthly (will compute JJA annual mean inside)

    Returns
    -------
    trends : (n_members,) np.ndarray  m²/s²/decade
    member_ids : list of str
    """
    # Select pressure level
    da_p = select_plev(da, TARGET_PLEV_HPA)

    # Detect lat/lon dim names
    lat_dim = next((d for d in ("lat", "latitude") if d in da_p.dims), None)
    lon_dim = next((d for d in ("lon", "longitude") if d in da_p.dims), None)
    if lat_dim is None or lon_dim is None:
        raise ValueError(f"Cannot find lat/lon in {da_p.dims}")

    lat_all = da_p[lat_dim].values
    lon_all = da_p[lon_dim].values

    # Spatial domain mask
    lat_ok, lon_ok = domain_mask_lat_lon(lat_all, lon_all)
    if lat_ok.sum() == 0 or lon_ok.sum() == 0:
        print(f"  Warning: empty domain mask for {member_label}")
        return np.array([np.nan]), [member_label]

    # Restrict to domain
    da_dom = da_p.isel({lat_dim: np.where(lat_ok)[0],
                        lon_dim: np.where(lon_ok)[0]})
    lat_dom = lat_all[lat_ok]

    # Prepare time coordinate
    if not np.issubdtype(da_dom["time"].dtype, np.datetime64):
        # numeric time — try to detect year
        pass
    else:
        pass  # datetime64 OK

    # Restrict to 1981-2014 monthly
    da_dom = da_dom.sel(time=da_dom["time"].dt.year.isin(YEARS))
    if da_dom.sizes["time"] == 0:
        print(f"  Warning: no data in 1981-2014 for {member_label}")
        return np.array([np.nan]), [member_label]

    # Handle member_id dimension
    def _extract_v_arr(da_m):
        """JJA annual mean → (n_yr, nlat_dom, nlon_dom) with canonical dim order."""
        da_jja = jja_annual_mean(da_m)
        yr_ok  = np.isin(da_jja["year"].values, YEARS)
        da_sub = da_jja.isel(year=yr_ok)
        # Ensure (year, lat_dim, lon_dim) order regardless of source convention
        da_sub = da_sub.transpose("year", lat_dim, lon_dim)
        return da_sub.values   # (n_yr, nlat_dom, nlon_dom)

    if "member_id" in da_dom.dims:
        members = da_dom["member_id"].values
        trends = []
        for mid in members:
            da_m  = da_dom.sel(member_id=mid)
            v_arr = _extract_v_arr(da_m)
            v2_ts = domain_v2_from_array(v_arr, lat_dom)
            trends.append(ols_slope_10yr(v2_ts))
        return np.array(trends), [str(m) for m in members]
    else:
        v_arr = _extract_v_arr(da_dom)
        v2_ts = domain_v2_from_array(v_arr, lat_dom)
        return np.array([ols_slope_10yr(v2_ts)]), [member_label]


def save_cache(key, trends, member_ids):
    out = CACHE_DIR / f"cache_v2trend_{key}_jja_250hPa.npz"
    np.savez_compressed(out,
                        v2_trends=np.asarray(trends, dtype=float),
                        member_ids=np.array(member_ids, dtype=str))
    print(f"  Saved: {out.name}  ({len(trends)} members)", flush=True)


def load_cache(key):
    f = CACHE_DIR / f"cache_v2trend_{key}_jja_250hPa.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True)
        return d["v2_trends"], list(d["member_ids"])
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Dataset processors
# ─────────────────────────────────────────────────────────────────────────────

def process_era5(recompute):
    key = "ERA5"
    if not recompute and load_cache(key)[0] is not None:
        print(f"  {key}: cache exists, skipping", flush=True)
        return
    print(f"Processing {key}...", flush=True)
    if not ERA5_FILE.exists():
        print(f"  ERA5 file not found: {ERA5_FILE}", flush=True)
        return
    ds = xr.open_dataset(ERA5_FILE)
    var_name = next((v for v in ("va", "v", "v_component_of_wind", "V")
                     if v in ds), None)
    if var_name is None:
        print(f"  Cannot find V variable in ERA5 file. Vars: {list(ds.data_vars)}", flush=True)
        ds.close()
        return
    da = ds[var_name]
    trends, mids = v2_trend_from_da(da, member_label="ERA5")
    ds.close()
    save_cache(key, trends, mids)


def process_aimip_model(source_id, recompute):
    key = source_id
    if not recompute and load_cache(key)[0] is not None:
        print(f"  {key}: cache exists, skipping", flush=True)
        return
    print(f"Processing {key}...", flush=True)
    files = sorted((AIMIP_BASE / source_id / "va" / "Amon").glob(f"va_Amon_{source_id}*.nc"))
    if not files:
        print(f"  No files found for {source_id}", flush=True)
        return
    ds = xr.open_mfdataset(files, combine="nested", concat_dim="time")
    var_name = next((v for v in ("va", "v", "v_component_of_wind", "V")
                     if v in ds), None)
    if var_name is None:
        print(f"  Cannot find V variable for {source_id}. Vars: {list(ds.data_vars)}", flush=True)
        ds.close()
        return
    da = ds[var_name]
    trends, mids = v2_trend_from_da(da, member_label=source_id)
    ds.close()
    save_cache(key, trends, mids)


def process_amip(recompute):
    key = "AMIP"
    if not recompute and load_cache(key)[0] is not None:
        print(f"  {key}: cache exists, skipping", flush=True)
        return
    print(f"Processing {key} (121 members — I/O intensive)...", flush=True)
    files = sorted(AMIP_DIR.glob("*.nc"))
    if not files:
        print(f"  No AMIP files found in {AMIP_DIR}", flush=True)
        return
    trends = []
    mids   = []
    for i, fp in enumerate(files):
        print(f"    AMIP member {i+1}/{len(files)}: {fp.name}", flush=True)
        try:
            ds = xr.open_dataset(fp)
            var_name = next((v for v in ("va", "v", "v_component_of_wind", "V")
                             if v in ds), None)
            if var_name is None:
                ds.close()
                continue
            da = ds[var_name]
            t, mid = v2_trend_from_da(da, member_label=fp.stem)
            trends.extend(t.tolist())
            mids.extend(mid)
            ds.close()
        except Exception as exc:
            print(f"    Warning: {fp.name}: {exc}", flush=True)
    if trends:
        save_cache(key, trends, mids)


def process_amip_piforcing(recompute):
    key = "AMIP_PIFORCING"
    if not recompute and load_cache(key)[0] is not None:
        print(f"  {key}: cache exists, skipping", flush=True)
        return
    print(f"Processing {key}...", flush=True)
    files = sorted(AMIP_PI_DIR.glob("*.nc"))
    if not files:
        print(f"  No AMIP-piForcing files found in {AMIP_PI_DIR}", flush=True)
        return
    trends = []
    mids   = []
    for fp in files:
        try:
            ds = xr.open_dataset(fp)
            var_name = next((v for v in ("va", "v", "v_component_of_wind", "V")
                             if v in ds), None)
            if var_name is None:
                ds.close()
                continue
            da = ds[var_name]
            t, mid = v2_trend_from_da(da, member_label=fp.stem)
            trends.extend(t.tolist())
            mids.extend(mid)
            ds.close()
        except Exception as exc:
            print(f"  Warning: {fp.name}: {exc}", flush=True)
    if trends:
        save_cache(key, trends, mids)


def process_ngcm(recompute):
    key = "NGCM"
    if not recompute and load_cache(key)[0] is not None:
        print(f"  {key}: cache exists, skipping", flush=True)
        return
    print(f"Processing {key}...", flush=True)
    files = sorted(NGCM_DIR.glob("*.nc"))
    if not files:
        print(f"  No NGCM files found in {NGCM_DIR}", flush=True)
        return
    trends = []
    mids   = []
    for i, fp in enumerate(files):
        try:
            ds = xr.open_dataset(fp)
            var_name = next((v for v in ("va", "v", "v_component_of_wind", "V")
                             if v in ds), None)
            if var_name is None:
                ds.close()
                continue
            da = ds[var_name]
            t, mid = v2_trend_from_da(da, member_label=f"ngcm_{i+1}")
            trends.extend(t.tolist())
            mids.extend(mid)
            ds.close()
        except Exception as exc:
            print(f"  Warning: {fp.name}: {exc}", flush=True)
    if trends:
        save_cache(key, trends, mids)


def process_ace2_37(recompute):
    key = "ACE2_37"
    if not recompute and load_cache(key)[0] is not None:
        print(f"  {key}: cache exists, skipping", flush=True)
        return
    print(f"Processing {key}...", flush=True)
    files = sorted(ACE2_37_DIR.glob("*.nc"))
    if not files:
        print(f"  No ACE2-37 files found in {ACE2_37_DIR}", flush=True)
        return
    trends = []
    mids   = []
    for i, fp in enumerate(files):
        try:
            ds = xr.open_dataset(fp)
            var_name = next((v for v in ("va", "v", "v_component_of_wind", "V")
                             if v in ds), None)
            if var_name is None:
                ds.close()
                continue
            da = ds[var_name]
            t, mid = v2_trend_from_da(da, member_label=f"ace2_37_{i+1}")
            trends.extend(t.tolist())
            mids.extend(mid)
            ds.close()
        except Exception as exc:
            print(f"  Warning: {fp.name}: {exc}", flush=True)
    if trends:
        save_cache(key, trends, mids)


def process_ace2_fixed(recompute):
    key = "ACE2_FIXED"
    if not recompute and load_cache(key)[0] is not None:
        print(f"  {key}: cache exists, skipping", flush=True)
        return
    print(f"Processing {key}...", flush=True)
    files = sorted(ACE2_FIX_DIR.glob("*.nc"))
    if not files:
        print(f"  No ACE2-fixed files found in {ACE2_FIX_DIR}", flush=True)
        return
    trends = []
    mids   = []
    for i, fp in enumerate(files):
        try:
            ds = xr.open_dataset(fp)
            var_name = next((v for v in ("va", "v", "v_component_of_wind", "V")
                             if v in ds), None)
            if var_name is None:
                ds.close()
                continue
            da = ds[var_name]
            t, mid = v2_trend_from_da(da, member_label=f"ace2_fixed_{i+1}")
            trends.extend(t.tolist())
            mids.extend(mid)
            ds.close()
        except Exception as exc:
            print(f"  Warning: {fp.name}: {exc}", flush=True)
    if trends:
        save_cache(key, trends, mids)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true",
                        help="Ignore caches and recompute all datasets")
    parser.add_argument("--era5-only", action="store_true",
                        help="Process only ERA5 (fast sanity check)")
    args = parser.parse_args()

    print("=== V² domain-mean JJA trend at 250 hPa ===", flush=True)
    print(f"Domain: [{LAT_MIN}-{LAT_MAX}N, {LON_MIN}-{LON_MAX}E]  Years: {YEARS[0]}-{YEARS[-1]}", flush=True)

    process_era5(args.recompute)
    if args.era5_only:
        print("Done (ERA5 only).")
        return

    for model in AIMIP_MODELS:
        process_aimip_model(model, args.recompute)

    process_ngcm(args.recompute)
    process_ace2_37(args.recompute)
    process_ace2_fixed(args.recompute)
    process_amip_piforcing(args.recompute)
    process_amip(args.recompute)   # slowest — last

    print("\nAll datasets complete.", flush=True)
    # Print summary
    all_keys = ["ERA5", "AMIP", "AMIP_PIFORCING", "NGCM"] + AIMIP_MODELS + ["ACE2_37", "ACE2_FIXED"]
    print(f"\n{'Dataset':>20}  {'N members':>10}  {'ERA5=':>12}")
    era5_trends, _ = load_cache("ERA5")
    era5_ref = float(np.nanmean(era5_trends)) if era5_trends is not None else np.nan
    for k in all_keys:
        t, _ = load_cache(k)
        if t is not None:
            print(f"  {k:>20}  {len(t):>10}  {np.nanmean(t):>+12.4f}  m²/s²/dec")


if __name__ == "__main__":
    main()
