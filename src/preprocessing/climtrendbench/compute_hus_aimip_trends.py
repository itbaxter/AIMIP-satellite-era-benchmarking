"""Compute seasonal zonal-mean specific-humidity (hus) trend_clim files (1981-2014).

Reads raw monthly AIMIP hus files from /project/tas1/AIMIP/data/, computes
seasonal means, zonally-averages, then fits a per-(plev, lat) linear trend.
Also handles AMIP-piForcing, standard CMIP6 AMIP, and ACE2-ERA5 fixed-CO2 hus.

Output (one file per model):
  {TRENDS_DIR}/hus_{model}_{season}_aimip_trend_clim_1981_2014.nc
  {TRENDS_DIR}/hus_amip_piforcing_{season}_trend_clim_1981_2014.nc
  {TRENDS_DIR}/hus_ACE2-fixed_{season}_aimip_trend_clim_1981_2014.nc
  dimensions: (member_id, plev, lat)
  variables:  slope, intercept, r, p, stderr, climatology

Usage:
    python compute_hus_aimip_trends.py [--season ann|djf] [--force]
                                       [--amip-piforcing] [--amip] [--ace2-fixed]
    --season         ann (default) or djf
    --force          overwrite existing output files
    --amip-piforcing compute AMIP-piForcing trend
    --ace2-fixed     compute ACE2-ERA5 fixed-CO2 trend
    (AMIP: use /project/tas1/itbaxter/process_CMIP6/get_hus_plev.py instead)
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
from scipy import stats
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

AIMIP_ROOT = Path(paths.AIMIP_RAW_DIR)
TRENDS_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/main_trends")
)

START_YEAR = 1981
END_YEAR = 2014
N_YEARS = END_YEAR - START_YEAR + 1

# ---------------------------------------------------------------------------
# Model registry
# (dir_name, grid_suffix, output_model_key)
# grid_suffix: "_gr_" = regridded to standard CMIP plev; "_gn_" = native grid
# ACE2 models: prefer _gr_ (native _gn_ uses model_layer, not plev)
# ---------------------------------------------------------------------------

MODELS = [
    ("ACE2-ERA5",          "_gr_", "ACE2-ERA5"),
    ("ACE2-1-ERA5",        "_gr_", "ACE2-1-ERA5"),
    ("NeuralGCM",          "_gn_", "NeuralGCM"),
    ("NeuralGCM-HRD",      "_gn_", "NeuralGCM-HRD"),
    ("MD-1p5",             "_gr_", "MD-1p5"),
    ("ArchesWeather-V2",   "_gn_", "ArchesWeather"),
    ("ArchesWeatherGen-V2","_gn_", "ArchesWeatherGen"),
    ("cBottle-1-3",        "_gn_", "cBottle-1-3"),
]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _glob_member_files(model_dir: str, grid: str) -> list[Path]:
    amon = AIMIP_ROOT / model_dir / "hus" / "Amon"
    files = sorted(amon.glob(f"*{grid}*.nc"))
    files = [Path(p) for p in unique_member_files(files, context=f"{model_dir}/{grid}")]  # 2026-10-09 dedup guard
    return files


def _member_id_from_path(p: Path) -> str:
    """Extract rNiNpNfN token from filename."""
    for part in p.stem.split("_"):
        if part.startswith("r") and "i" in part:
            return part
    return p.stem


def _save(ds: xr.Dataset, path: Path) -> None:
    encoding = {v: {"zlib": True, "complevel": 4, "dtype": "float32"}
                for v in ds.data_vars}
    tmp = Path(f"{path}.tmp{os.getpid()}")
    try:
        ds.to_netcdf(tmp, encoding=encoding)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(f"  ✓ {path.name}")


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def _zonal_mean_unstructured(da: xr.DataArray, lat_dim: str = "i") -> xr.DataArray:
    """Bin unstructured grid to 1° latitude bands, return (time, plev, lat)."""
    lat_vals = da["latitude"].values  # (i,)
    lat_centers = np.arange(-89.5, 90.0, 1.0)  # 180 bands
    bins = np.arange(-90.0, 91.0, 1.0)
    lat_idx = np.digitize(lat_vals, bins) - 1  # 0..179
    lat_idx = np.clip(lat_idx, 0, len(lat_centers) - 1)

    # da shape: (time, plev, i) — iterate over lat bands
    data = da.values  # (time, plev, i)
    out = np.full((*data.shape[:2], len(lat_centers)), np.nan, dtype=np.float32)
    for k, _ in enumerate(lat_centers):
        mask_k = lat_idx == k
        if mask_k.sum() == 0:
            continue
        out[:, :, k] = np.nanmean(data[:, :, mask_k], axis=2)

    coords = {"time": da["time"], "plev": da["plev"],
              "lat": ("lat", lat_centers)}
    return xr.DataArray(out, dims=("time", "plev", "lat"), coords=coords)


def _zonal_mean_structured(da: xr.DataArray) -> xr.DataArray:
    """Average over longitude for regular grids."""
    for lon_dim in ("lon", "longitude"):
        if lon_dim in da.dims:
            return da.mean(lon_dim, skipna=True)
    return da


def _annual_zonal_mean(da: xr.DataArray) -> xr.DataArray:
    """Annual mean → zonal mean (lon averaged away). Returns (year, plev, lat)."""
    if "i" in da.dims and "latitude" in da.coords:
        da = _zonal_mean_unstructured(da)
    else:
        da = _zonal_mean_structured(da)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ann = da.groupby("time.year").mean("time", skipna=True)
    return ann.rename({"year": "time"})


def _djf_zonal_mean(da: xr.DataArray) -> xr.DataArray:
    """DJF mean → zonal mean. Returns (djf_year, plev, lat).

    DJF year = the Jan/Feb year (Dec is shifted forward: Dec 1980 belongs to DJF 1981).
    """
    if "i" in da.dims and "latitude" in da.coords:
        da = _zonal_mean_unstructured(da)
    else:
        da = _zonal_mean_structured(da)

    months = da["time"].dt.month.values
    years  = da["time"].dt.year.values

    # DJF year: Dec → year+1, Jan/Feb keep their year
    djf_year = years.copy()
    djf_year[months == 12] += 1

    djf_mask = (months == 12) | (months == 1) | (months == 2)
    da_djf = da.isel(time=djf_mask)
    djf_year_sel = djf_year[djf_mask]

    da_djf = da_djf.assign_coords(djf_year=("time", djf_year_sel))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        djf_mean = da_djf.groupby("djf_year").mean("time", skipna=True)
    return djf_mean.rename({"djf_year": "time"})


def _linregress_field(ann: xr.DataArray) -> xr.Dataset:
    """
    Fit per-(plev, lat) linear trend over the time axis.
    ann: (time, plev, lat) with integer year coords.

    Returns Dataset(slope, intercept, r, p, stderr, climatology).
    """
    # Ensure canonical dimension order before extracting values
    ann = ann.transpose("time", "plev", "lat")
    years = ann["time"].values.astype(float)
    data = ann.values  # (time, plev, lat)

    shape = data.shape[1:]  # (plev, lat)
    slope     = np.full(shape, np.nan)
    intercept = np.full(shape, np.nan)
    r_val     = np.full(shape, np.nan)
    p_val     = np.full(shape, np.nan)
    stderr    = np.full(shape, np.nan)

    for i in range(shape[0]):
        for j in range(shape[1]):
            y = data[:, i, j]
            mask = np.isfinite(y)
            if mask.sum() < 4:
                continue
            res = stats.linregress(years[mask], y[mask])
            slope[i, j]     = res.slope
            intercept[i, j] = res.intercept
            r_val[i, j]     = res.rvalue
            p_val[i, j]     = res.pvalue
            stderr[i, j]    = res.stderr

    coords = {k: ann.coords[k] for k in ann.dims[1:]}  # plev, lat
    clim = ann.mean("time", skipna=True).values.astype("float32")

    return xr.Dataset(
        {
            "slope":       (list(ann.dims[1:]), slope.astype("float32")),
            "intercept":   (list(ann.dims[1:]), intercept.astype("float32")),
            "r":           (list(ann.dims[1:]), r_val.astype("float32")),
            "p":           (list(ann.dims[1:]), p_val.astype("float32")),
            "stderr":      (list(ann.dims[1:]), stderr.astype("float32")),
            "climatology": (list(ann.dims[1:]), clim),
        },
        coords=coords,
    )


def _seasonal_mean(da: xr.DataArray, season: str) -> xr.DataArray:
    """Dispatch to annual or DJF seasonal mean function."""
    if season == "ann":
        return _annual_zonal_mean(da)
    elif season == "djf":
        return _djf_zonal_mean(da)
    else:
        raise ValueError(f"Unknown season: {season!r}")


def process_model(model_dir: str, grid: str, out_key: str,
                  season: str = "ann", force: bool = False) -> bool:
    out_path = TRENDS_DIR / f"hus_{out_key}_{season}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    if out_path.exists() and not force:
        print(f"  skip {out_key} (exists)")
        return True

    files = _glob_member_files(model_dir, grid)
    if not files:
        print(f"  SKIP {out_key}: no {grid} files in {AIMIP_ROOT/model_dir/'hus/Amon'}")
        return False

    print(f"  {out_key}: {len(files)} members, grid={grid}")

    member_results = []
    member_ids = []

    for f in files:
        mid = _member_id_from_path(f)
        ds = xr.open_dataset(f, use_cftime=True)

        da = ds["hus"].squeeze(drop=True)
        if "bnds" in da.dims:
            da = da.isel(bnds=0, drop=True)

        seas = _seasonal_mean(da, season)

        seas = seas.sel(time=slice(START_YEAR, END_YEAR))
        if len(seas["time"]) < N_YEARS * 0.8:
            print(f"    WARNING: {mid} only has {len(seas['time'])} years — skipping")
            continue

        for alias in ("pressure", "level"):
            if alias in seas.dims and "plev" not in seas.dims:
                seas = seas.rename({alias: "plev"})

        result_ds = _linregress_field(seas)
        member_results.append(result_ds)
        member_ids.append(mid)
        ds.close()

    if not member_results:
        print(f"  SKIP {out_key}: no usable members")
        return False

    combined = xr.concat(member_results, dim="member_id")
    combined["member_id"] = np.arange(1, len(member_results) + 1)
    combined.attrs["member_labels"] = ",".join(member_ids)

    _save(combined, out_path)
    return True


# ---------------------------------------------------------------------------
# AMIP-piForcing
# ---------------------------------------------------------------------------

AMIP_PIF_DIR   = Path(os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/hus"))
ACE2_FIXED_HUS_DIR = Path(
    os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/hus")
)
ACE2_37_HUS_DIR = Path(
    os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/hus")
)


def process_amip_piforcing(season: str = "ann", force: bool = False) -> bool:
    out_path = TRENDS_DIR / f"hus_amip_piforcing_{season}_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    if out_path.exists() and not force:
        print(f"  skip amip_piforcing (exists)")
        return True

    files = sorted(AMIP_PIF_DIR.glob("hus_CMIP6_*.nc"))
    if not files:
        print(f"  SKIP amip_piforcing: no files in {AMIP_PIF_DIR}")
        return False

    print(f"  amip_piforcing: {len(files)} files")

    member_results = []
    member_ids = []

    for f in files:
        # chunks={"time": 1} limits peak memory per dask thread to ~(members × 1 × plev × lat × lon)
        ds = xr.open_dataset(f, chunks={"time": 1}, use_cftime=True)

        if "hus" not in ds:
            print(f"    {f.name}: no 'hus' variable — skip")
            ds.close()
            continue

        da = ds["hus"]

        # plev is in Pa — convert to hPa
        if float(da["plev"].max()) > 2000:
            da = da.assign_coords(plev=da["plev"] / 100.0)

        # Pre-filter time before loading to minimise memory.
        # ds.indexes["time"] is a CFTimeIndex (always eagerly loaded), not dask-backed.
        t_idx = ds.indexes["time"]
        months_arr = np.array(t_idx.month)
        years_arr  = np.array(t_idx.year)
        if season == "djf":
            # DJF 1981-2014 needs Dec-1980 through Feb-2014
            keep = (np.isin(months_arr, [12, 1, 2]) &
                    (years_arr >= START_YEAR - 1) &
                    (years_arr <= END_YEAR))
        else:
            keep = (years_arr >= START_YEAR) & (years_arr <= END_YEAR)
        da = da.isel(time=keep)

        if da.sizes["time"] == 0:
            print(f"    {f.name}: no timesteps in target window — skip")
            ds.close()
            continue

        # Zonal mean lazily (reduces lon dimension before materialising)
        for lon_dim in ("lon", "longitude"):
            if lon_dim in da.dims:
                da = da.mean(lon_dim, skipna=True)
                break

        # .load() materialises data AND all coordinate arrays (including time).
        # .compute() would leave coordinate arrays dask-backed, breaking .dt accessors.
        da = da.load()

        seas = _seasonal_mean(da, season)

        seas = seas.sel(time=slice(START_YEAR, END_YEAR))
        if len(seas["time"]) < N_YEARS * 0.8:
            print(f"    WARNING: {f.name} only has {len(seas['time'])} years — skipping")
            ds.close()
            del da, seas
            gc.collect()
            continue

        for alias in ("pressure", "level"):
            if alias in seas.dims and "plev" not in seas.dims:
                seas = seas.rename({alias: "plev"})

        # Handle member_id dimension if present
        if "member_id" in seas.dims:
            for m_idx in range(seas.sizes["member_id"]):
                s_m = seas.isel(member_id=m_idx, drop=True)
                mid = str(seas["member_id"].values[m_idx])
                result_ds = _linregress_field(s_m)
                member_results.append(result_ds)
                member_ids.append(f"{f.stem}_{mid}")
        else:
            result_ds = _linregress_field(seas)
            member_results.append(result_ds)
            member_ids.append(f.stem)

        ds.close()
        del da, seas
        gc.collect()

    if not member_results:
        print("  SKIP amip_piforcing: no usable members")
        return False

    combined = xr.concat(member_results, dim="member_id")
    combined["member_id"] = np.arange(1, len(member_results) + 1)
    combined.attrs["member_labels"] = ",".join(member_ids)

    _save(combined, out_path)
    return True


# ---------------------------------------------------------------------------
# ACE2-ERA5 fixed CO2
# ---------------------------------------------------------------------------

def process_ace2_fixed(season: str = "ann", force: bool = False) -> bool:
    out_path = TRENDS_DIR / f"hus_ACE2-fixed_{season}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    if out_path.exists() and not force:
        print("  skip ACE2-fixed (exists)")
        return True

    files = sorted(ACE2_FIXED_HUS_DIR.glob("ace2-era5.1980-*.hus_mon.plevs.nc"))
    if not files:
        print(f"  SKIP ACE2-fixed: no files in {ACE2_FIXED_HUS_DIR}")
        return False

    print(f"  ACE2-fixed: {len(files)} members")

    member_results = []
    member_ids = []

    for f in files:
        ds = xr.open_dataset(f, use_cftime=True)
        da = ds["Q"]   # (time, lev_p, lat, lon)

        if "lev_p" in da.dims:
            da = da.rename({"lev_p": "plev"})

        # Zonal mean
        for lon_dim in ("lon", "longitude"):
            if lon_dim in da.dims:
                da = da.mean(lon_dim, skipna=True)
                break

        seas = _seasonal_mean(da, season)
        seas = seas.sel(time=slice(START_YEAR, END_YEAR))

        if len(seas["time"]) < N_YEARS * 0.8:
            print(f"    WARNING: {f.name} only has {len(seas['time'])} years — skipping")
            ds.close()
            continue

        result_ds = _linregress_field(seas)
        member_results.append(result_ds)
        member_ids.append(f.stem)
        ds.close()

    if not member_results:
        print("  SKIP ACE2-fixed: no usable members")
        return False

    combined = xr.concat(member_results, dim="member_id")
    combined["member_id"] = np.arange(1, len(member_results) + 1)
    combined.attrs["member_labels"] = ",".join(member_ids)

    _save(combined, out_path)
    return True


# ---------------------------------------------------------------------------
# ACE2-ERA5 full-forcing 37-member
# ---------------------------------------------------------------------------

def process_ace2_37(season: str = "ann", force: bool = False) -> bool:
    """Process ACE2-ERA5 full-forcing (37-member) hus from plevs/hus/.

    Reads  ace2-era5.1980-MMDD.hus_mon.plevs.nc  (variable Q, dim lev_p)
    produced by hus_vinthp.ncl + combine_v2.py in ACE2_37_full/interp/.
    Writes hus_ace2_37_{season}_trend_clim_{START_YEAR}_{END_YEAR}.nc.
    """
    out_path = TRENDS_DIR / f"hus_ace2_37_{season}_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    if out_path.exists() and not force:
        print("  skip ACE2-37 (exists)")
        return True

    files = sorted(ACE2_37_HUS_DIR.glob("ace2-era5.1980-*.hus_mon.plevs.nc"))
    if not files:
        print(f"  SKIP ACE2-37: no files in {ACE2_37_HUS_DIR}")
        return False

    print(f"  ACE2-37: {len(files)} members")

    member_results = []
    member_ids = []

    for f in files:
        ds = xr.open_dataset(f, use_cftime=True)
        da = ds["Q"]   # (time, lev_p, lat, lon)

        if "lev_p" in da.dims:
            da = da.rename({"lev_p": "plev"})

        for lon_dim in ("lon", "longitude"):
            if lon_dim in da.dims:
                da = da.mean(lon_dim, skipna=True)
                break

        seas = _seasonal_mean(da, season)
        seas = seas.sel(time=slice(START_YEAR, END_YEAR))

        if len(seas["time"]) < N_YEARS * 0.8:
            print(f"    WARNING: {f.name} only has {len(seas['time'])} years — skipping")
            ds.close()
            continue

        result_ds = _linregress_field(seas)
        member_results.append(result_ds)
        member_ids.append(f.stem)
        ds.close()

    if not member_results:
        print("  SKIP ACE2-37: no usable members")
        return False

    combined = xr.concat(member_results, dim="member_id")
    combined["member_id"] = np.arange(1, len(member_results) + 1)
    combined.attrs["member_labels"] = ",".join(member_ids)

    _save(combined, out_path)
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", choices=["ann", "djf"], default="ann",
                    help="Season: ann (default) or djf")
    ap.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    ap.add_argument("--amip-piforcing", action="store_true",
                    help="Process AMIP-piForcing hus")
    ap.add_argument("--ace2-fixed", action="store_true",
                    help="Process ACE2-ERA5 fixed-CO2 hus from plevs/hus/")
    ap.add_argument("--ace2-37", action="store_true",
                    help="Process ACE2-ERA5 full-forcing 37-member hus from ACE2_37_full/plevs/hus/")
    args = ap.parse_args()

    TRENDS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {TRENDS_DIR}")
    print(f"Season: {args.season}\n")

    ok = failed = 0

    if args.amip_piforcing:
        print("Processing AMIP-piForcing ...")
        if process_amip_piforcing(season=args.season, force=args.force):
            ok += 1
        else:
            failed += 1
    elif args.ace2_fixed:
        print("Processing ACE2-ERA5 fixed-CO2 ...")
        if process_ace2_fixed(season=args.season, force=args.force):
            ok += 1
        else:
            failed += 1
    elif args.ace2_37:
        print("Processing ACE2-ERA5 full-forcing 37-member ...")
        if process_ace2_37(season=args.season, force=args.force):
            ok += 1
        else:
            failed += 1
    else:
        for model_dir, grid, out_key in MODELS:
            print(f"Processing {model_dir} ({out_key}) ...")
            if process_model(model_dir, grid, out_key,
                             season=args.season, force=args.force):
                ok += 1
            else:
                failed += 1

    print(f"\nDone: {ok} written, {failed} skipped/failed.")


if __name__ == "__main__":
    main()
