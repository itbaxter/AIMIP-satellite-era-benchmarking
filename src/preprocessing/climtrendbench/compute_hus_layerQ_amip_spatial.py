#!/usr/bin/env python
"""
Compute spatial (lat-lon) column water vapour trend maps for:
  --source amip            → CMIP6 AMIP models (multi-model mean)
  --source amip-piforcing  → CMIP6 AMIP-piForcing models (multi-model mean)

Layers: LT (1000-850 hPa), FT (850-250 hPa), TOT (1000-250 hPa)

Output: hus_layerQ_{layer}_{source}_annual_aimip_trend_1981_2014.nc
  in /project/tas1/itbaxter/aimip/.../scripts/aimip/data/surface_trends/

AMIP raw files:
  /project/tas1/itbaxter/for-tiffany/amip/180x360/hus/Amon/
  hus_CMIP6_{model}_Amon_amip_{years}.nc
  dims: (member_id, time, plev, lat, lon), plev in Pa, time numpy datetime64

AMIP-piForcing raw files:
  /project/tas1/itbaxter/for-tiffany/amip-piForcing/180x360/hus/
  hus_CMIP6_{model}_Amon_amip-piForcing_{years}.nc
  dims: (member_id, time, plev, lat, lon), plev in Pa, time cftime NoLeap

Memory strategy: process one member at a time using dask; materialise only the
pressure-level subset needed for each layer.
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
import os
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import linregress

warnings.filterwarnings("ignore", category=RuntimeWarning)

AMIP_DIR    = Path(os.path.join(paths.CMIP6_DIR, "amip/180x360/hus/Amon"))
AMIP_PIF_DIR = Path(os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/hus"))
OUTPUT_DIR   = Path(
    os.path.join(paths.AIMIP_DIR, "data/surface_trends")
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

G = 9.81  # m s⁻²
START_YEAR = 1981
END_YEAR   = 2014

LAYER_BOUNDS_HPA = {
    "LT":  (1000, 850),
    "FT":  (850,  250),
    "TOT": (1000, 250),
}


def _to_hpa(plev_arr: np.ndarray) -> np.ndarray:
    return plev_arr / 100.0 if plev_arr.max() > 2000 else plev_arr


def _unique_plev_sorted(da: xr.DataArray, plev_dim: str) -> np.ndarray:
    """Return unique pressure-level values (hPa), sorted descending (surface first)."""
    p = _to_hpa(da[plev_dim].values)
    unique = np.unique(p)[::-1]   # descending
    return unique


def _select_layer(da: xr.DataArray, plev_dim: str,
                  p_bot: float, p_top: float) -> xr.DataArray:
    """Select levels in [p_top, p_bot] hPa, deduplicating and sorting surface-first."""
    p_all = _to_hpa(da[plev_dim].values)
    unique_p = np.unique(p_all)[::-1]           # descending: 1000 → 250
    mask = (unique_p >= p_top) & (unique_p <= p_bot)
    plevs_sel = unique_p[mask]
    if len(plevs_sel) < 2:
        raise ValueError(f"Fewer than 2 levels in {p_bot}-{p_top} hPa: {plevs_sel}")
    # Select using Pa values that match the coordinate
    pa_sel = plevs_sel * 100 if da[plev_dim].max() > 2000 else plevs_sel
    # isel by index to handle duplicated coordinate values
    idx = []
    seen = set()
    for pval in pa_sel:
        matches = np.where(np.isclose(da[plev_dim].values, pval))[0]
        if len(matches) > 0 and matches[0] not in seen:
            idx.append(int(matches[0]))
            seen.add(int(matches[0]))
    return da.isel({plev_dim: idx})


def _trapz_integral(da_layer: xr.DataArray, plev_dim: str, plev_hpa: np.ndarray
                    ) -> xr.DataArray:
    """Trapezoid-rule integral of specific humidity over pressure (kg m⁻²)."""
    integral = xr.zeros_like(da_layer.isel({plev_dim: 0}, drop=True))
    for i in range(len(plev_hpa) - 1):
        dp = abs(plev_hpa[i] - plev_hpa[i + 1]) * 100  # Pa
        q_hi = da_layer.isel({plev_dim: i})
        q_lo = da_layer.isel({plev_dim: i + 1})
        integral = integral + (q_hi + q_lo) / 2.0 * dp / G
    return integral  # kg m⁻²


def _ols_trend(arr: np.ndarray) -> np.ndarray:
    """OLS slope (yr⁻¹) along first axis (year). arr: (nyear, nlat, nlon)."""
    ny, nlat, nlon = arr.shape
    x = np.arange(ny, dtype=np.float64)
    xm = x - x.mean()
    denom = (xm ** 2).sum()
    return (np.einsum("t,tij->ij", xm, arr) / denom).astype(np.float32)


def _annual_mean_1981_2014(da: xr.DataArray) -> xr.DataArray:
    """Annual means for 1981-2014 from a (time, ...) DataArray."""
    # Try standard datetime slice first
    try:
        sliced = da.sel(time=slice("1981-01", "2014-12"))
        if len(sliced["time"]) >= 300:
            return sliced.groupby("time.year").mean("time")
    except Exception:
        pass
    # Fallback: cftime — use numeric comparison
    import cftime
    t_idx = da.indexes["time"]
    years = np.array([t.year for t in t_idx])
    keep = (years >= START_YEAR) & (years <= END_YEAR)
    sliced = da.isel(time=keep)
    if len(sliced["time"]) < 300:
        return None
    # groupby on cftime
    year_coord = xr.DataArray(
        [t.year for t in sliced.indexes["time"]],
        dims=["time"], name="year"
    )
    return sliced.assign_coords(year=year_coord).groupby("year").mean("time")


def process_member(da_mem: xr.DataArray, plev_dim: str,
                   lat_dim: str, lon_dim: str) -> dict[str, np.ndarray] | None:
    """Compute LT/FT/TOT OLS slope (lat, lon) for one member."""
    ann = _annual_mean_1981_2014(da_mem)
    if ann is None or len(ann["year"]) < 30:
        return None

    # Canonical (year, plev, lat, lon)
    ann = ann.transpose("year", plev_dim, lat_dim, lon_dim)

    result = {}
    for layer, (p_bot, p_top) in LAYER_BOUNDS_HPA.items():
        da_layer = _select_layer(ann, plev_dim, p_bot, p_top)
        plev_hpa = _to_hpa(da_layer[plev_dim].values)
        col = _trapz_integral(da_layer, plev_dim, plev_hpa).compute()
        result[layer] = _ols_trend(col.values.astype(np.float64))
    return result


def process_file(fpath: Path, member_dim: str = "member_id"
                 ) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Process all members from a single file; return list of (member_label, slopes)."""
    print(f"  {fpath.name}", flush=True)
    ds = xr.open_dataset(fpath, chunks={"time": 12}, use_cftime=True)
    if "hus" not in ds:
        print(f"    no 'hus' variable — skip")
        ds.close()
        return []

    hus = ds["hus"]
    plev_dim = next((d for d in hus.dims if "plev" in d.lower() or d == "lev"), None)
    lat_dim  = next((d for d in hus.dims
                     if "lat" in d.lower() and "lon" not in d.lower()), None)
    lon_dim  = next((d for d in hus.dims if "lon" in d.lower()), None)
    if None in (plev_dim, lat_dim, lon_dim):
        print(f"    cannot find plev/lat/lon dims — skip")
        ds.close()
        return []

    members = []
    if member_dim in hus.dims:
        for i in range(hus.sizes[member_dim]):
            da_mem = hus.isel({member_dim: i})
            mid = str(da_mem[member_dim].values) if member_dim in da_mem.coords else f"m{i}"
            try:
                slopes = process_member(da_mem, plev_dim, lat_dim, lon_dim)
                if slopes is not None:
                    members.append((mid, slopes))
                    print(f"    member {mid}: OK")
                else:
                    print(f"    member {mid}: insufficient years — skip")
            except Exception as e:
                print(f"    member {mid}: ERROR {e}")
    else:
        try:
            slopes = process_member(hus, plev_dim, lat_dim, lon_dim)
            if slopes is not None:
                members.append(("r1", slopes))
                print(f"    r1: OK")
        except Exception as e:
            print(f"    r1: ERROR {e}")

    ds.close()
    return members


def save_ensemble_mean(all_slopes: list[dict[str, np.ndarray]],
                       lat: np.ndarray, lon: np.ndarray,
                       source_label: str, n_members: int) -> None:
    """Average slopes across members and save each layer."""
    for layer in LAYER_BOUNDS_HPA:
        stack = np.stack([s[layer] for s in all_slopes], axis=0)  # (n, lat, lon)
        ensmean = stack.mean(axis=0).astype(np.float32)
        ds_out = xr.Dataset(
            {"slope": xr.DataArray(
                ensmean,
                coords={"lat": lat, "lon": lon},
                dims=["lat", "lon"],
                attrs={"units": "kg m-2 yr-1",
                       "long_name": f"column WV trend {layer} ({source_label})"},
            )},
            attrs={
                "description": (f"Column water vapour spatial trend 1981-2014, "
                                f"layer={layer}, source={source_label}, "
                                f"n_members={n_members}"),
                "layer_bounds_hPa": str(LAYER_BOUNDS_HPA[layer]),
            },
        )
        fname = f"hus_layerQ_{layer}_{source_label}_annual_aimip_trend_1981_2014.nc"
        out_path = OUTPUT_DIR / fname
        tmp_path = out_path.with_suffix(f".tmp{os.getpid()}.nc")
        ds_out.to_netcdf(tmp_path, encoding={"slope": {"zlib": True, "complevel": 4,
                                                        "dtype": "float32"}})
        os.replace(tmp_path, out_path)
        print(f"  ✓ {out_path.name}")


def main():
    ap = argparse.ArgumentParser(description="Spatial colQ trends for AMIP or AMIP-piForcing")
    ap.add_argument("--source", choices=["amip", "amip-piforcing"],
                    default="amip-piforcing", help="Which experiment to process")
    ap.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    args = ap.parse_args()

    if args.source == "amip-piforcing":
        label = "AMIP-piForcing"
        files = sorted(AMIP_PIF_DIR.glob("hus_CMIP6_*.nc"))
    else:
        label = "AMIP"
        files = sorted(AMIP_DIR.glob("hus_CMIP6_*.nc"))

    # Skip if all three layer outputs exist
    existing = all(
        (OUTPUT_DIR / f"hus_layerQ_{lyr}_{label}_annual_aimip_trend_1981_2014.nc").exists()
        for lyr in LAYER_BOUNDS_HPA
    )
    if existing and not args.force:
        print(f"All {label} colQ outputs exist — skip (use --force to recompute)")
        return

    print(f"\nSource: {label} ({len(files)} files)")

    all_slopes: list[dict[str, np.ndarray]] = []
    lat_ref: np.ndarray | None = None
    lon_ref: np.ndarray | None = None

    for f in files:
        members = process_file(f)
        if not members:
            continue
        for mid, slopes in members:
            if lat_ref is None:
                # Recover lat/lon from file
                ds_tmp = xr.open_dataset(f)
                hus_tmp = ds_tmp["hus"]
                lat_dim = next(d for d in hus_tmp.dims
                               if "lat" in d.lower() and "lon" not in d.lower())
                lon_dim = next(d for d in hus_tmp.dims if "lon" in d.lower())
                lat_ref = hus_tmp[lat_dim].values.astype(np.float32)
                lon_ref = hus_tmp[lon_dim].values.astype(np.float32)
                ds_tmp.close()
            all_slopes.append(slopes)

    if not all_slopes:
        print(f"ERROR: no members processed for {label}")
        return

    print(f"\n{label}: {len(all_slopes)} members processed → computing ensemble mean")
    save_ensemble_mean(all_slopes, lat_ref, lon_ref, label, len(all_slopes))
    print(f"\nDone — {label} colQ spatial trends written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
