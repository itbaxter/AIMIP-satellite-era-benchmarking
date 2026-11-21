#!/usr/bin/env python
"""
Compute spatial column water vapour (CWV) trend 1981-2014 for the CMIP6
AMIP multi-model ensemble.

Reads 37 model files from for-tiffany/amip/180x360/hus/:
  - Monthly hus on standard 19 CMIP6 pressure levels (Pa)
  - 180×360 lat/lon already regridded
  - Multiple members per file

Per-member checkpoints under surface_trends/colQ_amip_checkpoints/.
Final output: surface_trends/hus_layerQ_{layer}_AMIP_annual_aimip_trend_1981_2014.nc
  dims: (lat, lon); slope in kg m-2 yr-1.
"""

from __future__ import annotations
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import gc
import glob
import os
import re
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

AMIP_DIR   = Path(os.path.join(paths.CMIP6_DIR, "amip/180x360/hus"))
OUTPUT_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/surface_trends")
)
CKPT_DIR = OUTPUT_DIR / "colQ_amip_checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

G = 9.81  # m/s²
START_YEAR, END_YEAR = 1981, 2014

LAYER_BOUNDS_HPA = {
    "TOT": (1000.0, 250.0),
    "LT":  (1000.0, 850.0),
    "FT":  (850.0,  250.0),
}


def _ols_slope(years: np.ndarray, stack: np.ndarray) -> np.ndarray:
    """
    Vectorized OLS slope.  stack: (nyear, ...) — arbitrary trailing shape.
    Returns slope array with same trailing shape.
    """
    x = years.astype(float) - years.astype(float).mean()
    y = stack - np.nanmean(stack, axis=0)
    denom = (x ** 2).sum()
    return np.nansum(x[(slice(None),) + (None,) * (stack.ndim - 1)] * y, axis=0) / denom


def _colQ_from_hus(hus_ann: np.ndarray, plev_hpa: np.ndarray,
                   p_bot_hpa: float, p_top_hpa: float) -> np.ndarray:
    """
    Trapezoid rule column integral of q over [p_top, p_bot] hPa.

    hus_ann: (..., nplev, nlat, nlon) or (nplev, nlat, nlon) in any shape
             with plev as the first axis of those last dims.
    plev_hpa: (nplev,) sorted ascending (low→high hPa = top→bottom)
    Returns (..., nlat, nlon) in kg m-2.
    """
    nplev = len(plev_hpa)
    plev_pa = plev_hpa * 100.0
    p_bot_pa = p_bot_hpa * 100.0
    p_top_pa = p_top_hpa * 100.0

    out_shape = hus_ann.shape[:-3] + hus_ann.shape[-2:]  # (..., nlat, nlon)
    integral = np.zeros(out_shape, dtype=np.float64)

    for k in range(nplev - 1):
        p0, p1 = plev_pa[k], plev_pa[k + 1]  # ascending: p0 < p1
        # effective dp within [p_top_pa, p_bot_pa]
        p_lo = min(p1, p_bot_pa)
        p_hi = max(p0, p_top_pa)
        dp = p_lo - p_hi
        if dp <= 0:
            continue
        q_mid = 0.5 * (hus_ann[..., k, :, :] + hus_ann[..., k + 1, :, :])
        integral += q_mid * dp / G

    return integral.astype(np.float32)


def process_file(fpath: Path) -> dict[str, list[np.ndarray]] | None:
    """
    Returns per-member trends {layer: [(nlat,nlon), ...]} or None on failure.
    Results are cached per file in CKPT_DIR.
    """
    model_name = re.sub(r"^hus_CMIP6_|_Amon_amip_.*$", "", fpath.name)
    ckpt = CKPT_DIR / f"colQ_amip_{model_name}.npz"
    if ckpt.exists():
        print(f"  {model_name}: loading checkpoint")
        d = np.load(ckpt, allow_pickle=True)
        return {k: list(d[k]) for k in LAYER_BOUNDS_HPA}

    print(f"  {model_name}: opening ...")
    ds = xr.open_dataset(fpath, chunks={"member_id": 1, "time": 60})
    # Standardise plev to hPa ascending (low→high pressure)
    plev_raw = ds.plev.values.copy()
    plev_hpa = plev_raw / 100.0 if plev_raw.max() > 2000 else plev_raw.copy()
    # Assign hPa coords and sort ascending so k=0 → TOA, k=-1 → surface
    ds = ds.assign_coords(plev=plev_hpa).sortby("plev")
    plev_hpa = ds["plev"].values  # now ascending hPa

    n_members = ds.sizes.get("member_id", 1)
    has_members = "member_id" in ds.dims

    member_slopes: dict[str, list[np.ndarray]] = {k: [] for k in LAYER_BOUNDS_HPA}

    for m in range(n_members):
        tag = f"{model_name}[{m}]"
        if has_members:
            hus_mon = ds["hus"].isel(member_id=m)
        else:
            hus_mon = ds["hus"]

        # Select period
        try:
            hus_mon = hus_mon.sel(time=hus_mon.time.dt.year.isin(
                range(START_YEAR, END_YEAR + 1)))
        except Exception:
            # integer years
            hus_mon = hus_mon.sel(time=slice(START_YEAR, END_YEAR))

        if hus_mon.sizes["time"] < 30 * 12:
            # Might need resampling if time is not monthly
            pass
        if hus_mon.sizes["time"] < 10:
            print(f"    {tag}: too few months — skip")
            continue

        # Annual mean per year
        yrs_da = hus_mon.time.dt.year
        uniq_yrs = np.unique(yrs_da.values)
        ann_list = []
        yr_list  = []
        for yr in uniq_yrs:
            mask = (yrs_da == yr).values
            if mask.sum() < 10:
                continue
            ann_list.append(hus_mon.isel(time=mask).mean("time").values)
            yr_list.append(yr)

        if len(yr_list) < 30:
            print(f"    {tag}: only {len(yr_list)} years — skip")
            continue

        # stack → (nyear, nplev, nlat, nlon)
        stack = np.stack(ann_list, axis=0).astype(np.float32)
        yrs   = np.array(yr_list, dtype=float)

        for layer, (p_bot, p_top) in LAYER_BOUNDS_HPA.items():
            colQ = _colQ_from_hus(stack, plev_hpa, p_bot, p_top)  # (nyear, nlat, nlon)
            slope = _ols_slope(yrs, colQ.astype(np.float64))        # (nlat, nlon)
            member_slopes[layer].append(slope.astype(np.float32))

        del stack, ann_list
        gc.collect()
        print(f"    {tag}: {len(yr_list)} years OK")

    ds.close()

    if not member_slopes["TOT"]:
        return None

    # Save checkpoint: store list as object array
    save_dict = {}
    for k, slopes in member_slopes.items():
        arr = np.stack(slopes, axis=0)  # (nmembers, nlat, nlon)
        save_dict[k] = arr
    np.savez_compressed(ckpt, **save_dict)
    return {k: list(save_dict[k]) for k in LAYER_BOUNDS_HPA}


def main():
    files = sorted(AMIP_DIR.glob("hus_CMIP6_*.nc"))
    print(f"AMIP colQ spatial trend {START_YEAR}-{END_YEAR}")
    print(f"  Found {len(files)} model files")

    all_slopes: dict[str, list[np.ndarray]] = {k: [] for k in LAYER_BOUNDS_HPA}
    lat_vals = lon_vals = None

    for f in files:
        print(f"\n[{f.name}]")
        res = process_file(f)
        if res is None:
            continue
        for k in LAYER_BOUNDS_HPA:
            all_slopes[k].extend(res[k])

    # Get lat/lon from any file
    if lat_vals is None:
        ds_tmp = xr.open_dataset(files[0])
        lat_vals = ds_tmp.lat.values
        lon_vals = ds_tmp.lon.values
        ds_tmp.close()

    n_total = len(all_slopes["TOT"])
    if n_total == 0:
        print("ERROR: no member trends computed")
        return

    print(f"\nCombining {n_total} member trends ...")
    for layer in LAYER_BOUNDS_HPA:
        ensmean = np.stack(all_slopes[layer], axis=0).mean(axis=0)
        ds_out = xr.Dataset(
            {"slope": xr.DataArray(
                ensmean, coords={"lat": lat_vals, "lon": lon_vals},
                dims=["lat", "lon"],
                attrs={"units": "kg m-2 yr-1",
                       "long_name": f"hus column trend {layer}"},
            )},
            attrs={
                "description": f"AMIP CMIP6 multi-model spatial colQ trend "
                               f"{START_YEAR}-{END_YEAR}, layer={layer}, "
                               f"n_member_model_combos={n_total}",
                "layer_bounds_hPa": str(LAYER_BOUNDS_HPA[layer]),
            },
        )
        out = OUTPUT_DIR / f"hus_layerQ_{layer}_AMIP_annual_aimip_trend_1981_2014.nc"
        tmp = out.with_suffix(f".tmp{os.getpid()}.nc")
        ds_out.to_netcdf(
            tmp,
            encoding={"slope": {"zlib": True, "complevel": 4, "dtype": "float32"}},
        )
        os.replace(tmp, out)
        print(f"  ✓ {out.name}")

    # Clean up checkpoints
    for f in CKPT_DIR.glob("colQ_amip_*.npz"):
        f.unlink(missing_ok=True)
    try:
        CKPT_DIR.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
