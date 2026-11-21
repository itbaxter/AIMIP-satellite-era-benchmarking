#!/usr/bin/env python
"""
Compute vertically-integrated column water vapour (CWV) trends for AIMIP models.

Three layers:
  LT  (lower troposphere):  1000–850 hPa
  FT  (free troposphere):   850–250 hPa
  TOT (full column):        1000–250 hPa

For each model × member:
  1. Read hus(time, plev, lat, lon) from raw AIMIP files
  2. Restrict to 1981-01 through 2014-12 and compute annual means
  3. Vertically integrate via trapezoid rule:  W = Σ (q_i+q_{i+1})/2 × |Δp|/g
  4. Fit OLS linear trend per grid cell
  5. Save ensemble-mean spatial trend to surface_trends/

Output files: hus_layerQ_{layer}_{model}_annual_aimip_trend_1981_2014.nc

AIMIP models processed: those with hus/Amon/ and regular lat/lon grid.
cBottle-1-3 is skipped (healpix; handle separately if needed).
"""

from __future__ import annotations
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import os
import glob
import warnings
import numpy as np
import xarray as xr
from pathlib import Path
from scipy.stats import linregress

warnings.filterwarnings("ignore", category=RuntimeWarning)

AIMIP_DATA_ROOT = Path(paths.AIMIP_RAW_DIR)
OUTPUT_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/surface_trends")
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

G = 9.81  # m/s²

LAYER_BOUNDS_HPA = {
    "LT":  (1000, 850),   # lower troposphere
    "FT":  (850, 250),    # free troposphere
    "TOT": (1000, 250),   # full column
}

# Models with regular lat/lon grids.
# cBottle-1-3 has both gn (HEALPix) and gr (regular lat/lon); use gr.
MODELS = [
    "ACE2-ERA5",
    "ACE2-1-ERA5",
    "ArchesWeather",
    "ArchesWeatherGen",
    "cBottle-1-3",
    "MD-1p5",
    "NeuralGCM",
    "NeuralGCM-HRD",
]

# These models' gn grid is non-standard (HEALPix or sigma-level); use gr instead.
PREFER_GR = {"cBottle-1-3", "ACE2-ERA5", "ACE2-1-ERA5"}


def _find_hus_files(model: str) -> list[Path]:
    amon_dir = AIMIP_DATA_ROOT / model / "hus" / "Amon"
    if not amon_dir.is_dir():
        return []
    # Some models have an extra nested Amon/Amon/ level
    files = sorted(amon_dir.rglob("hus_Amon_*.nc"))
    # Skip superseded releases and keep one copy per file name, preferring the shallowest path
    # (flat files are symlinks to the newest vYYYYMMDD/ copy).
    files = [f for f in files if not any(q.startswith("superseded") for q in f.parts)]
    by_name = {}
    for f in sorted(files, key=lambda f: len(f.parts)):
        by_name.setdefault(f.name, f)
    files = sorted(by_name.values())
    aimip = [f for f in files if "_aimip_" in f.name and "aimip-" not in f.name]
    gn = [f for f in aimip if "_gn_" in f.name]
    gr = [f for f in aimip if "_gr_" in f.name]
    if model in PREFER_GR:
        return gr if gr else gn
    return gn if gn else gr


def _compute_annual_means_1981_2014(ds: xr.Dataset) -> xr.DataArray:
    hus = ds["hus"]
    # Direct slice works for numpy datetime64-encoded files
    try:
        hus_sliced = hus.sel(time=slice("1981-01", "2014-12"))
        if len(hus_sliced["time"]) >= 300:
            return hus_sliced.groupby("time.year").mean("time")
    except Exception:
        pass

    # Fallback: rebuild cftime coordinate (for files with non-decodable or integer time)
    import cftime
    nmon = len(ds["time"])
    start_yr, start_mo = 1978, 10
    times = [cftime.DatetimeGregorian(
        start_yr + (start_mo - 1 + i) // 12,
        (start_mo - 1 + i) % 12 + 1, 15)
        for i in range(nmon)]
    hus = hus.assign_coords(time=times)
    hus_sliced = hus.sel(time=slice("1981-01-01", "2014-12-31"))
    return hus_sliced.groupby("time.year").mean("time")  # (year, plev, lat, lon)


def _to_hpa(plev_arr: np.ndarray) -> np.ndarray:
    if plev_arr.max() > 2000:  # Pa
        return plev_arr / 100.0
    return plev_arr  # already hPa


def _layer_integral(hus_ann: xr.DataArray, plev_hpa: np.ndarray,
                    p_bot: float, p_top: float) -> xr.DataArray:
    """Trapezoid-rule integral over selected pressure levels (kg m⁻²)."""
    # select levels within bounds (inclusive)
    mask = (plev_hpa >= p_top) & (plev_hpa <= p_bot)
    plevs_sel = plev_hpa[mask]
    if len(plevs_sel) < 2:
        raise ValueError(f"Fewer than 2 levels in {p_bot}–{p_top} hPa: {plevs_sel}")

    # Sort descending (high pressure = low altitude first for sign convention)
    order = np.argsort(plevs_sel)[::-1]
    plevs_sel = plevs_sel[order]

    # Pull out the plev coordinate name
    plev_dim = [d for d in hus_ann.dims if "plev" in d.lower() or d == "lev"][0]
    hus_sorted = hus_ann.sel({plev_dim: plevs_sel * 100 if hus_ann[plev_dim].max() > 2000
                               else plevs_sel})

    # Trapezoidal integration over pressure (convert hPa → Pa → divide by g)
    integral = xr.zeros_like(hus_sorted.isel({plev_dim: 0}, drop=True))
    for i in range(len(plevs_sel) - 1):
        dp = abs(plevs_sel[i] - plevs_sel[i + 1]) * 100  # Pa
        q_hi = hus_sorted.isel({plev_dim: i})
        q_lo = hus_sorted.isel({plev_dim: i + 1})
        integral = integral + (q_hi + q_lo) / 2.0 * dp / G

    return integral  # kg/m² per year


def _ols_trend(arr: np.ndarray) -> np.ndarray:
    """OLS slope along first axis (year). arr: (nyear, nlat, nlon)."""
    ny, nlat, nlon = arr.shape
    x = np.arange(ny, dtype=np.float64)
    xm = x - x.mean()
    denom = (xm ** 2).sum()
    slope = np.einsum("t,tij->ij", xm, arr) / denom
    return slope.astype(np.float32)


def process_model(model: str) -> None:
    files = _find_hus_files(model)
    if not files:
        print(f"  {model}: no hus files found")
        return

    print(f"  {model}: {len(files)} member(s)")
    member_slopes = {layer: [] for layer in LAYER_BOUNDS_HPA}

    for f in files:
        print(f"    Processing {f.name} ...", flush=True)
        try:
            ds = xr.open_dataset(f)
            hus_ann = _compute_annual_means_1981_2014(ds)
            ds.close()

            if len(hus_ann["year"]) < 30:
                print(f"    Skipping — only {len(hus_ann['year'])} years after slicing")
                continue

            plev_dim = [d for d in hus_ann.dims if "plev" in d.lower() or d == "lev"][0]
            lat_dim  = next(d for d in hus_ann.dims
                            if "lat" in d.lower() and "lon" not in d.lower())
            lon_dim  = next(d for d in hus_ann.dims if "lon" in d.lower())
            # Guarantee canonical (year, plev, lat, lon) — AIMIP files store as (plev, lon, lat)
            hus_ann  = hus_ann.transpose("year", plev_dim, lat_dim, lon_dim)
            plev_hpa = _to_hpa(hus_ann[plev_dim].values)
            lat = hus_ann[lat_dim].values
            lon = hus_ann[lon_dim].values

            for layer, (p_bot, p_top) in LAYER_BOUNDS_HPA.items():
                col = _layer_integral(hus_ann, plev_hpa, p_bot, p_top)  # (year, lat, lon)
                slope = _ols_trend(col.values.astype(np.float64))  # (lat, lon)
                member_slopes[layer].append(slope)

        except Exception as e:
            print(f"    ERROR: {e}")
            continue

    if not member_slopes["LT"]:
        print(f"  {model}: no members processed")
        return

    for layer in LAYER_BOUNDS_HPA:
        ensmean_slope = np.stack(member_slopes[layer], axis=0).mean(axis=0)  # (lat, lon)
        ds_out = xr.Dataset(
            {"slope": xr.DataArray(
                ensmean_slope,
                coords={"lat": lat, "lon": lon},
                dims=["lat", "lon"],
                attrs={"units": "kg m-2 yr-1", "long_name": f"hus column trend {layer}"},
            )},
            attrs={
                "description": f"Column water vapour trend 1981-2014, layer={layer}, "
                               f"model={model}, n_members={len(member_slopes[layer])}",
                "layer_bounds_hPa": str(LAYER_BOUNDS_HPA[layer]),
            },
        )
        out_path = OUTPUT_DIR / f"hus_layerQ_{layer}_{model}_annual_aimip_trend_1981_2014.nc"
        tmp_path = out_path.with_suffix(f".tmp{os.getpid()}.nc")
        ds_out.to_netcdf(tmp_path, encoding={"slope": {"zlib": True, "complevel": 4,
                                                        "dtype": "float32"}})
        os.replace(tmp_path, out_path)
        print(f"    ✓ {out_path.name}")


def main():
    print("Computing vertically-integrated hus layer trends for AIMIP models")
    for model in MODELS:
        print(f"\n[{model}]")
        process_model(model)
    print("\nDone.")


if __name__ == "__main__":
    main()
