#!/usr/bin/env python
"""
Compute spatial column water vapour (CWV) trend 1981-2014 for the 37-member
NeuralGCM 2.8° climate ensemble at /project/tas1/climate_2.8_csp_pe/.

Each zarr member has 6-hourly specific_humidity on 37 IFS pressure levels
(hPa: 1,2,3,...1000) on a T63 Gaussian grid (128 lon × 64 lat).

Steps per member:
  1. Resample 6-hourly → monthly mean (dask-lazy)
  2. Select 1981-2014
  3. Annual mean per year
  4. Column integral (trapezoid) for TOT/LT/FT
  5. OLS slope per grid cell
  6. Regrid T63 Gaussian → 180×360 (linear interp)

Usage:
    # Single member (for Slurm job array):
    python compute_colQ_ngcm37.py --member_idx 0
    # All members sequentially (for login-node testing):
    python compute_colQ_ngcm37.py --all

Output: surface_trends/hus_layerQ_{layer}_NeuralGCM37_annual_aimip_trend_1981_2014.nc
"""

from __future__ import annotations
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import argparse
import gc
import os
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ZARR_ROOT  = Path(paths.NGCM_RAW_DIR)
OUTPUT_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/surface_trends")
)
CKPT_DIR = OUTPUT_DIR / "colQ_ngcm37_checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

G = 9.81
START_YEAR, END_YEAR = 1981, 2014

# Target 180×360 grid
LAT_180  = np.linspace(-89.5, 89.5, 180)
LON_360  = np.linspace(0.5, 359.5, 360)

LAYER_BOUNDS_HPA = {
    "TOT": (1000.0, 250.0),
    "LT":  (1000.0, 850.0),
    "FT":  (850.0,  250.0),
}

MEMBER_ZARRS = sorted(ZARR_ROOT.glob("1980-*.zarr"))


def _ols_slope(years: np.ndarray, stack: np.ndarray) -> np.ndarray:
    """Vectorized OLS slope. stack: (nyear, ...) Returns (...) shaped array."""
    x = years.astype(float) - years.astype(float).mean()
    y = stack - np.nanmean(stack, axis=0)
    denom = (x ** 2).sum()
    return np.nansum(x[(slice(None),) + (None,) * (stack.ndim - 1)] * y, axis=0) / denom


def _colQ_from_hus(hus_ann: np.ndarray, plev_hpa: np.ndarray,
                   p_bot_hpa: float, p_top_hpa: float) -> np.ndarray:
    """
    Trapezoid rule colQ integral.
    hus_ann: (nyear, nplev, nlat, nlon)   [OR (nplev, nlat, nlon)]
    plev_hpa: (nplev,) ascending (top → bottom)
    Returns kg m-2, shape (nyear, nlat, nlon) [OR (nlat, nlon)].
    """
    plev_pa  = plev_hpa * 100.0
    p_top_pa = p_top_hpa * 100.0
    p_bot_pa = p_bot_hpa * 100.0
    nplev = len(plev_hpa)

    out = np.zeros(hus_ann.shape[:-3] + hus_ann.shape[-2:], dtype=np.float64)
    for k in range(nplev - 1):
        p0, p1 = plev_pa[k], plev_pa[k + 1]
        dp = min(p1, p_bot_pa) - max(p0, p_top_pa)
        if dp <= 0:
            continue
        q_mid = 0.5 * (hus_ann[..., k, :, :] + hus_ann[..., k + 1, :, :])
        out += q_mid * dp / G
    return out.astype(np.float32)


def _regrid_to_180x360(data: np.ndarray,
                       lat_src: np.ndarray,
                       lon_src: np.ndarray) -> np.ndarray:
    """Bilinear regrid (lat, lon) → (180, 360). data: (nlat_src, nlon_src)."""
    rgi = RegularGridInterpolator(
        (lat_src, lon_src), data,
        method="linear", bounds_error=False, fill_value=None,
    )
    pts = np.stack(np.meshgrid(LAT_180, LON_360, indexing="ij"), axis=-1)
    return rgi(pts).astype(np.float32)


def process_member(zarr_path: Path) -> dict[str, np.ndarray] | None:
    """
    Returns {layer: (64,128) slope} at T63 native res, or None on failure.
    Checkpoint saved to CKPT_DIR.
    """
    label = zarr_path.stem  # e.g. "1980-01-01"
    ckpt  = CKPT_DIR / f"colQ_ngcm37_{label}.npz"
    if ckpt.exists():
        print(f"  {label}: loading checkpoint")
        d = np.load(ckpt)
        return {k: d[k] for k in d.files if k in LAYER_BOUNDS_HPA}

    print(f"  {label}: opening zarr ...")
    ds = xr.open_zarr(zarr_path, consolidated=False)

    # standardise dim names
    rename = {}
    for d in ds.dims:
        if d.lower() == "level":    rename[d] = "plev"
        if d.lower() == "latitude": rename[d] = "lat"
        if d.lower() == "longitude":rename[d] = "lon"
    if rename:
        ds = ds.rename(rename)

    hus = ds["specific_humidity"]  # (time, plev, lon, lat) — Gaussian lon,lat order
    lat_src = ds["lat"].values
    lon_src = ds["lon"].values

    # plev: level values 1..1000 hPa already ascending; convert if Pa
    plev_raw = ds["plev"].values.astype(float)
    plev_hpa = plev_raw / 100.0 if plev_raw.max() > 2000 else plev_raw.copy()
    # Ensure ascending (TOA → surface) and data matches
    hus = hus.assign_coords(plev=plev_hpa).sortby("plev")
    plev_hpa = hus["plev"].values  # ascending hPa

    # Resample 6-hourly → monthly; do lazily before computing
    print(f"  {label}: resampling to monthly ...")
    hus_mon = hus.resample(time="ME").mean()          # (nmon, plev, lon, lat)
    hus_mon = hus_mon.sel(time=hus_mon.time.dt.year.isin(
        range(START_YEAR, END_YEAR + 1)))

    # Compute to reduce memory pressure
    print(f"  {label}: computing monthly means ...")
    hus_mon = hus_mon.compute()

    # Annual means
    yrs_da = hus_mon.time.dt.year
    uniq_yrs = np.unique(yrs_da.values)
    ann_list, yr_list = [], []
    for yr in uniq_yrs:
        mask = (yrs_da == yr).values
        if mask.sum() < 10:
            continue
        ann_list.append(hus_mon.isel(time=mask).mean("time").values)  # (plev, lon, lat)
        yr_list.append(yr)

    del hus_mon
    gc.collect()

    if len(yr_list) < 30:
        print(f"  {label}: only {len(yr_list)} years — skip")
        ds.close()
        return None

    # stack → (nyear, nplev, nlon, nlat) — note Gaussian dim order (lon,lat)
    stack = np.stack(ann_list, axis=0).astype(np.float32)
    yrs   = np.array(yr_list, dtype=float)
    # Transpose to (nyear, nplev, nlat, nlon) for standard processing
    stack = stack.transpose(0, 1, 3, 2)  # (nyear, nplev, nlat, nlon)
    lat_src_sorted = np.sort(lat_src)
    # Sort lat if needed
    if lat_src[0] > lat_src[-1]:
        stack = stack[:, :, ::-1, :]
        lat_src_sorted = lat_src[::-1]

    result = {}
    for layer, (p_bot, p_top) in LAYER_BOUNDS_HPA.items():
        colQ  = _colQ_from_hus(stack, plev_hpa, p_bot, p_top)  # (nyear, nlat, nlon)
        slope = _ols_slope(yrs, colQ.astype(np.float64))          # (nlat, nlon)
        result[layer] = slope.astype(np.float32)

    np.savez_compressed(
        ckpt,
        lat=lat_src_sorted, lon=lon_src,
        **result,
    )
    ds.close()
    print(f"  {label}: {len(yr_list)} years, slope saved")
    return result


def combine_and_save(member_paths: list[Path]):
    """Load all checkpoints, regrid, ensemble-mean, write output files."""
    all_slopes: dict[str, list[np.ndarray]] = {k: [] for k in LAYER_BOUNDS_HPA}
    lat_src = lon_src = None

    for zp in member_paths:
        label = zp.stem
        ckpt  = CKPT_DIR / f"colQ_ngcm37_{label}.npz"
        if not ckpt.exists():
            continue
        d = np.load(ckpt)
        if lat_src is None:
            lat_src = d["lat"]
            lon_src = d["lon"]
        for k in LAYER_BOUNDS_HPA:
            if k in d:
                all_slopes[k].append(d[k])

    n = len(all_slopes["TOT"])
    if n == 0:
        print("No checkpoints found — run per-member processing first")
        return

    print(f"\nRegridding and combining {n} members ...")
    for layer in LAYER_BOUNDS_HPA:
        slopes = np.stack(all_slopes[layer], axis=0)  # (n, nlat, nlon)
        ensmean = slopes.mean(axis=0)                  # (nlat, nlon)
        regrid  = _regrid_to_180x360(ensmean, lat_src, lon_src)  # (180, 360)

        ds_out = xr.Dataset(
            {"slope": xr.DataArray(
                regrid, coords={"lat": LAT_180, "lon": LON_360},
                dims=["lat", "lon"],
                attrs={"units": "kg m-2 yr-1",
                       "long_name": f"hus column trend {layer}"},
            )},
            attrs={
                "description": f"NeuralGCM 37-mem spatial colQ trend "
                               f"{START_YEAR}-{END_YEAR}, layer={layer}, "
                               f"n_members={n}",
                "layer_bounds_hPa": str(LAYER_BOUNDS_HPA[layer]),
                "source_grid": "T63 Gaussian → 180x360 bilinear",
            },
        )
        out = OUTPUT_DIR / f"hus_layerQ_{layer}_NeuralGCM37_annual_aimip_trend_1981_2014.nc"
        tmp = out.with_suffix(f".tmp{os.getpid()}.nc")
        ds_out.to_netcdf(
            tmp,
            encoding={"slope": {"zlib": True, "complevel": 4, "dtype": "float32"}},
        )
        os.replace(tmp, out)
        print(f"  ✓ {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member_idx", type=int, default=None,
                    help="0-based index into sorted zarr list (for Slurm job array)")
    ap.add_argument("--all", action="store_true",
                    help="Process all members sequentially")
    ap.add_argument("--combine", action="store_true",
                    help="Combine checkpoints and write output (run after all members done)")
    args = ap.parse_args()

    if args.combine:
        combine_and_save(MEMBER_ZARRS)
        return

    if args.all:
        for zp in MEMBER_ZARRS:
            process_member(zp)
        combine_and_save(MEMBER_ZARRS)
        return

    if args.member_idx is not None:
        if args.member_idx >= len(MEMBER_ZARRS):
            print(f"member_idx {args.member_idx} out of range (0-{len(MEMBER_ZARRS)-1})")
            return
        process_member(MEMBER_ZARRS[args.member_idx])
        # Combine once all checkpoints present
        done = sum(1 for zp in MEMBER_ZARRS
                   if (CKPT_DIR / f"colQ_ngcm37_{zp.stem}.npz").exists())
        print(f"  {done}/{len(MEMBER_ZARRS)} members checkpointed")
        if done == len(MEMBER_ZARRS):
            print("All members done — combining ...")
            combine_and_save(MEMBER_ZARRS)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
