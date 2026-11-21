#!/usr/bin/env python
"""
Compute ERA5 column water vapour (CWV) spatial trend 1981–2014 for three layers:
  TOT: 1000–250 hPa
  LT:  1000–850 hPa
  FT:  850–250  hPa

Reads annual uvtq GRIB files from the ERA5 archive, integrates q over pressure
via trapezoid rule, computes annual means, then fits OLS trend per grid cell.

Outputs (to surface_trends/):
  hus_layerQ_TOT_ERA5_annual_aimip_trend_1981_2014.nc
  hus_layerQ_LT_ERA5_annual_aimip_trend_1981_2014.nc
  hus_layerQ_FT_ERA5_annual_aimip_trend_1981_2014.nc

Skips layers whose output already exists (safe to re-run to add missing layers).

Usage (login node, ~20 min first run; ~10 min if TOT already exists):
  setsid /project/tas1/itbaxter/conda-envs/genpy3/bin/python \\
    /project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/compute_colQ_era5.py \\
    > .../logs/colQ_era5.log 2>&1 &

  or via Slurm: sbatch slurm_colQ_era5.sh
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
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

GRIB_DIR  = Path(os.path.join(paths.PROJECT_DIR, "abacus/data1/tas/archive/Reanalysis/ERA5/analysis_forecast_monthlymean"))
OUTPUT_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/surface_trends")
)

START_YEAR = 1981
END_YEAR   = 2014
G          = 9.81   # m s-2

LAYER_BOUNDS_HPA = {
    "TOT": (1000.0, 250.0),
    "LT":  (1000.0, 850.0),
    "FT":  (850.0,  250.0),
}


def _out_path(layer: str) -> Path:
    return OUTPUT_DIR / f"hus_layerQ_{layer}_ERA5_annual_aimip_trend_1981_2014.nc"


def _load_q_year(year: int) -> xr.DataArray | None:
    grib_path = GRIB_DIR / f"uvtq_an_{year}.grib"
    if not grib_path.exists():
        print(f"  {year}: GRIB not found — skip")
        return None
    try:
        ds = xr.open_dataset(str(grib_path), engine="cfgrib",
                             indexpath="",
                             backend_kwargs={"filter_by_keys": {"shortName": "q"}})
        if "q" not in ds:
            print(f"  {year}: q not in dataset — skip")
            return None
        return ds["q"]   # (time, isobaricInhPa, latitude, longitude)
    except Exception as e:
        print(f"  {year}: ERROR reading GRIB — {e}")
        return None


def _layer_colQ(q: xr.DataArray, p_bot: float, p_top: float) -> xr.DataArray:
    """Trapezoid-rule vertical integral of q over [p_top, p_bot] hPa → kg m⁻²."""
    lev_dim = next(d for d in q.dims if "isob" in d.lower() or d in ("level", "lev", "plev"))
    lev_vals = q[lev_dim].values  # hPa, descending from 1000
    mask = (lev_vals >= p_top) & (lev_vals <= p_bot)
    psel = np.sort(lev_vals[mask])[::-1]  # descending: p_bot → p_top
    q_sel = q.sel({lev_dim: psel})
    integral = xr.zeros_like(q_sel.isel({lev_dim: 0}, drop=True))
    for i in range(len(psel) - 1):
        dp = abs(psel[i] - psel[i + 1]) * 100   # Pa
        q_hi = q_sel.isel({lev_dim: i},   drop=True)
        q_lo = q_sel.isel({lev_dim: i+1}, drop=True)
        integral = integral + (q_hi + q_lo) / 2.0 * dp / G
    return integral   # (time, lat, lon) kg m-2


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Determine which layers still need to be computed
    todo = {layer: bounds for layer, bounds in LAYER_BOUNDS_HPA.items()
            if not _out_path(layer).exists()}
    if not todo:
        print("All ERA5 colQ outputs exist — nothing to do.")
        return

    print(f"Computing ERA5 column WV trend {START_YEAR}–{END_YEAR}")
    print(f"  Layers to compute: {list(todo.keys())}")
    print(f"  GRIB dir: {GRIB_DIR}")

    # Accumulate one list of annual-mean column-WV arrays per layer
    ann_stack: dict[str, list[np.ndarray]] = {layer: [] for layer in todo}
    valid_years: list[int] = []
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None

    for year in range(START_YEAR, END_YEAR + 1):
        print(f"  {year} ...", flush=True)
        q = _load_q_year(year)
        if q is None:
            continue

        year_ok = True
        year_slices: dict[str, np.ndarray] = {}
        for layer, (p_bot, p_top) in todo.items():
            try:
                colwv = _layer_colQ(q, p_bot, p_top)   # (time, lat, lon)
                ann_spatial = colwv.mean(colwv.dims[0]) # (lat, lon)
                if lat is None:
                    lat = colwv[colwv.dims[1]].values
                    lon = colwv[colwv.dims[2]].values
                year_slices[layer] = ann_spatial.values.astype(np.float32)
                if "TOT" in layer:
                    print(f"    TOT annual mean = {float(ann_spatial.mean()):.2f} kg/m²")
            except Exception as e:
                print(f"    {layer}: ERROR — {e}")
                year_ok = False
                break
        if year_ok:
            valid_years.append(year)
            for layer in todo:
                ann_stack[layer].append(year_slices[layer])

    if len(valid_years) < 30:
        print(f"Only {len(valid_years)} valid years — abort")
        return

    years_idx = np.array(valid_years, dtype=np.float64)
    xm    = years_idx - years_idx.mean()
    denom = (xm ** 2).sum()

    for layer in todo:
        stack = np.stack(ann_stack[layer], axis=0)   # (nyear, nlat, nlon)
        slope = (np.einsum("t,tij->ij", xm, stack) / denom).astype(np.float32)

        p_bot, p_top = LAYER_BOUNDS_HPA[layer]
        ds_out = xr.Dataset(
            {"slope": xr.DataArray(
                slope,
                coords={"lat": lat, "lon": lon},
                dims=["lat", "lon"],
                attrs={"units": "kg m-2 yr-1",
                       "long_name": f"ERA5 precipitable water trend {p_bot}-{p_top} hPa"},
            )},
            attrs={
                "description": (f"ERA5 column water vapour trend {START_YEAR}-{END_YEAR}, "
                                f"layer={layer} ({p_bot}-{p_top} hPa)"),
                "layer_bounds_hPa": f"({p_bot}, {p_top})",
                "n_years": len(valid_years),
            },
        )
        out = _out_path(layer)
        tmp = out.with_suffix(f".tmp{os.getpid()}.nc")
        ds_out.to_netcdf(tmp, encoding={"slope": {"zlib": True, "complevel": 4,
                                                   "dtype": "float32"}})
        os.replace(tmp, out)
        print(f"\n  ✓ {out.name}")

    print(f"\nDone — ERA5 colQ written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
