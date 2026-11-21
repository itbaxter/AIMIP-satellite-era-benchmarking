#!/usr/bin/env python
"""
Compute spatial column water vapour (CWV) trend 1981-2014 for the
ACE2-ERA5 fixed-CO2 ensemble (ACE2_rs2_co2_clima) from native sigma levels.

Three layers (consistent with compute_hus_layerQ_trends.py):
  TOT: 1000-250 hPa
  LT:  1000-850 hPa
  FT:   850-250 hPa

Bypasses the broken NCL plevs files — reads specific_total_water_{0-7} and
PRESsfc from monthly_mean_predictions.nc, computes interface pressures from
AK_INT/BK_INT, integrates q over pressure with trapezoid rule per column.

Output: surface_trends/hus_layerQ_{layer}_ACE2-fixed_annual_aimip_trend_1981_2014.nc
  dims: (lat, lon); slope in kg m-2 yr-1.

Per-member checkpointing under surface_trends/colQ_ace2_fixed_checkpoints/.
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
import os
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import linregress

warnings.filterwarnings("ignore", category=RuntimeWarning)

ACE2_ROOT  = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima"))
OUTPUT_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/surface_trends")
)
CKPT_DIR = OUTPUT_DIR / "colQ_ace2_fixed_checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

G = 9.81   # m/s²

# ACE2 hybrid-sigma interface coefficients (9 interfaces → 8 layers)
_AK_INT = np.array([0., 5119.9, 13881.3, 19343.5, 20087.1,
                    15596.7, 8880.45, 3057.27, 0.], dtype=np.float64)
_BK_INT = np.array([0., 0., 0.00537781, 0.0597284, 0.203491,
                    0.438391, 0.680643, 0.873929, 1.0], dtype=np.float64)

START_YEAR, END_YEAR = 1981, 2014

MEMBER_LABELS = [
    "01-01", "01-11", "01-21", "01-31", "02-10", "02-20", "03-01", "03-11",
    "03-21", "03-31", "04-10", "04-20", "04-30", "05-10", "05-20", "05-30",
    "06-09", "06-19", "06-29", "07-09", "07-19", "07-29", "08-08", "08-18",
    "08-28", "09-07", "09-17", "09-27", "10-07", "10-17", "10-27", "11-06",
    "11-16", "11-26", "12-06", "12-16", "12-26",
]

LAYER_BOUNDS_HPA = {
    "TOT": (1000.0, 250.0),
    "LT":  (1000.0, 850.0),
    "FT":  (850.0,  250.0),
}


def _interface_pressures(ps: np.ndarray) -> np.ndarray:
    """ps: (nlat, nlon) in Pa. Returns P_int (9, nlat, nlon) in Pa."""
    return (_AK_INT[:, None, None] + _BK_INT[:, None, None] * ps[None, :, :])


def _layer_colQ(q_layers: np.ndarray, p_int: np.ndarray,
                p_bot_hpa: float, p_top_hpa: float) -> np.ndarray:
    """
    Trapezoid-rule column integral of q over [p_top, p_bot] hPa.

    q_layers: (8, nlat, nlon) — specific humidity at each model level
    p_int:    (9, nlat, nlon) — interface pressures in Pa (decreasing from sfc)
    Returns (nlat, nlon) in kg m-2.
    """
    p_bot_pa = p_bot_hpa * 100.0
    p_top_pa = p_top_hpa * 100.0
    nlev = q_layers.shape[0]
    nlat, nlon = q_layers.shape[1], q_layers.shape[2]
    integral = np.zeros((nlat, nlon), dtype=np.float64)

    for k in range(nlev):
        p_upper = p_int[k]      # upper interface of level k (lower pressure)
        p_lower = p_int[k + 1]  # lower interface of level k (higher pressure)
        # Effective pressure contribution within [p_top_pa, p_bot_pa]
        p_lo = np.minimum(p_lower, p_bot_pa)
        p_hi = np.maximum(p_upper, p_top_pa)
        dp = np.maximum(p_lo - p_hi, 0.0)  # Pa; zero outside bounds
        integral += q_layers[k] * dp / G

    return integral.astype(np.float32)


def _resolve_years(ds: xr.Dataset, label: str) -> np.ndarray:
    """Return array of years for each time step."""
    try:
        t = ds["time"].values
        yr0 = getattr(t[0], "year", None)
        if yr0 is not None:
            return np.array([x.year for x in t])
        if np.issubdtype(t.dtype, np.datetime64):
            return t.astype("datetime64[Y]").astype(int) + 1970
    except Exception:
        pass
    # Integer month-index fallback (e.g. ACE2 time in months)
    mm, _ = label.split("-")
    start_yr, start_mo = 1980, int(mm)
    nmon = len(ds["time"])
    return np.array([start_yr + (start_mo - 1 + i) // 12 for i in range(nmon)])


def process_member(label: str) -> dict[str, np.ndarray] | None:
    """Returns dict {layer: (nlat, nlon) slope} or None on failure."""
    ckpt = CKPT_DIR / f"colQ_member_{label}.npz"
    if ckpt.exists():
        print(f"  {label}: loading checkpoint", flush=True)
        d = np.load(ckpt)
        return {k: d[k] for k in d.files}

    native = ACE2_ROOT / f"1980-{label}" / "monthly_mean_predictions.nc"
    if not native.exists():
        print(f"  {label}: native file missing — skip")
        return None

    print(f"  {label}: loading {native.name} ...", flush=True)
    import netCDF4 as nc4
    ncf = nc4.Dataset(native, "r")
    Q_vars = [ncf.variables[f"specific_total_water_{k}"] for k in range(8)]
    PS_var = ncf.variables["PRESsfc"]
    lat = ncf.variables["lat"][:]
    lon = ncf.variables["lon"][:]

    # Determine year index for each month
    ds_tmp = xr.open_dataset(native, engine="netcdf4")
    years_all = _resolve_years(ds_tmp, label)
    ds_tmp.close()

    mask_period = (years_all >= START_YEAR) & (years_all <= END_YEAR)
    yrs_in_period = sorted(set(years_all[mask_period]))

    ann_cols: dict[str, list[np.ndarray]] = {layer: [] for layer in LAYER_BOUNDS_HPA}
    valid_years = []

    for yr in yrs_in_period:
        t_idxs = np.where(years_all == yr)[0]
        if len(t_idxs) < 10:
            continue

        # Load (nmon, 8, nlat, nlon) q and (nmon, nlat, nlon) ps
        Q_mon = np.stack(
            [Q_vars[k][0, t_idxs, :, :] for k in range(8)], axis=1
        ).astype(np.float64)  # (nmon, 8, nlat, nlon)
        PS_mon = PS_var[0, t_idxs, :, :].astype(np.float64)

        # Annual mean
        Q_ann = Q_mon.mean(axis=0)   # (8, nlat, nlon)
        PS_ann = PS_mon.mean(axis=0)  # (nlat, nlon)

        p_int = _interface_pressures(PS_ann)  # (9, nlat, nlon) in Pa

        for layer, (p_bot, p_top) in LAYER_BOUNDS_HPA.items():
            col = _layer_colQ(Q_ann, p_int, p_bot, p_top)
            ann_cols[layer].append(col)

        valid_years.append(yr)
        del Q_mon, PS_mon, Q_ann, PS_ann, p_int
        gc.collect()

    ncf.close()

    if len(valid_years) < 30:
        print(f"  {label}: only {len(valid_years)} years — skip")
        return None

    print(f"  {label}: {len(valid_years)} years, computing trend ...", flush=True)
    yrs = np.array(valid_years, dtype=float)
    result = {}
    for layer in LAYER_BOUNDS_HPA:
        stack = np.stack(ann_cols[layer], axis=0)  # (nyear, nlat, nlon)
        ny, nlat_, nlon_ = stack.shape
        slope = np.full((nlat_, nlon_), np.nan, np.float32)
        for i in range(nlat_):
            for j in range(nlon_):
                y = stack[:, i, j]
                ok = np.isfinite(y)
                if ok.sum() < 4:
                    continue
                slope[i, j] = linregress(yrs[ok], y[ok]).slope
        result[layer] = slope

    np.savez_compressed(ckpt, lat=np.asarray(lat), lon=np.asarray(lon), **result)
    return result


def main():
    print(f"ACE2-fixed spatial colQ trend {START_YEAR}-{END_YEAR}")
    print(f"  Members: {len(MEMBER_LABELS)}")

    member_results: dict[str, list[np.ndarray]] = {layer: [] for layer in LAYER_BOUNDS_HPA}
    lat_saved = lon_saved = None

    for label in MEMBER_LABELS:
        print(f"\n[{label}]")
        res = process_member(label)
        if res is None:
            continue
        # Load lat/lon from checkpoint if not yet set
        if lat_saved is None:
            d = np.load(CKPT_DIR / f"colQ_member_{label}.npz")
            lat_saved = d["lat"]
            lon_saved = d["lon"]
        for layer in LAYER_BOUNDS_HPA:
            member_results[layer].append(res[layer])

    n_ok = len(member_results["TOT"])
    if n_ok == 0:
        print("ERROR: no members processed")
        return

    print(f"\nCombining {n_ok} members ...")
    for layer in LAYER_BOUNDS_HPA:
        ensmean = np.stack(member_results[layer], axis=0).mean(axis=0)
        ds_out = xr.Dataset(
            {"slope": xr.DataArray(
                ensmean, coords={"lat": lat_saved, "lon": lon_saved},
                dims=["lat", "lon"],
                attrs={"units": "kg m-2 yr-1",
                       "long_name": f"hus column trend {layer}"},
            )},
            attrs={
                "description": f"ACE2-fixed spatial colQ trend {START_YEAR}-{END_YEAR}, "
                               f"layer={layer}, n_members={n_ok}",
                "layer_bounds_hPa": str(LAYER_BOUNDS_HPA[layer]),
            },
        )
        out = OUTPUT_DIR / f"hus_layerQ_{layer}_ACE2-fixed_annual_aimip_trend_1981_2014.nc"
        tmp = out.with_suffix(f".tmp{os.getpid()}.nc")
        ds_out.to_netcdf(tmp, encoding={"slope": {"zlib": True, "complevel": 4, "dtype": "float32"}})
        os.replace(tmp, out)
        print(f"  ✓ {out.name}")

    # Clean up checkpoints
    for f in CKPT_DIR.glob("colQ_member_*.npz"):
        f.unlink(missing_ok=True)
    try:
        CKPT_DIR.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
