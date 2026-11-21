"""Compute annual zonal-mean temperature (ta) trend_clim files (1981-2014).

Reads raw monthly AIMIP ta files from /project/tas1/AIMIP/data/, computes
annual means, zonally-averages, then fits a per-(plev, lat) linear trend.
Also handles AMIP-piForcing ta from /project/tas1/itbaxter/for-tiffany/.

Output (one file per model):
  {TRENDS_DIR}/ta_{model}_ann_aimip_trend_clim_1981_2014.nc
  {TRENDS_DIR}/ta_amip_piforcing_ann_trend_clim_1981_2014.nc
  dimensions: (member_id, plev, lat)
  variables:  slope, intercept, r, p, stderr, climatology

Grid policy:
  ACE2-ERA5/ACE2-1-ERA5: use _gr_ (pressure levels).  The _gn_ files use
    model_layer (sigma coordinates) and cannot give T at pressure levels.
  NeuralGCM, NeuralGCM-HRD, ArchesWeather-V2, ArchesWeatherGen-V2: _gn_
  MD-1p5: _gr_  (no gn files available)
  cBottle-1-3: _gn_ (healpix — handled by _zonal_mean_unstructured)

Usage:
    python compute_ta_aimip_trends.py [--force]
                                      [--amip-piforcing]
    --force          overwrite existing output files
    --amip-piforcing compute AMIP-piForcing ta trend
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
END_YEAR   = 2014
N_YEARS    = END_YEAR - START_YEAR + 1  # 34

# ---------------------------------------------------------------------------
# Model registry: (dir_name, grid_suffix, output_key)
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

AMIP_PIF_TA_DIR = Path(os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/ta"))


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _glob_member_files(model_dir: str, grid: str) -> list[Path]:
    amon = AIMIP_ROOT / model_dir / "ta" / "Amon"
    files = sorted(amon.glob(f"*{grid}*.nc"))
    files = [Path(p) for p in unique_member_files(files, context=f"{model_dir}/{grid}")]  # 2026-10-09 dedup guard
    return files


def _member_id_from_path(p: Path) -> str:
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
# Core computation  (shared with compute_hus_aimip_trends.py)
# ---------------------------------------------------------------------------

def _zonal_mean_unstructured(da: xr.DataArray) -> xr.DataArray:
    """Bin healpix/unstructured grid to 1° latitude bands. Returns (time, plev, lat)."""
    lat_vals = da["latitude"].values  # (i,)
    lat_centers = np.arange(-89.5, 90.0, 1.0)
    bins = np.arange(-90.0, 91.0, 1.0)
    lat_idx = np.clip(np.digitize(lat_vals, bins) - 1, 0, len(lat_centers) - 1)

    data = da.values  # (time, plev, i)
    out = np.full((*data.shape[:2], len(lat_centers)), np.nan, dtype=np.float32)
    for k in range(len(lat_centers)):
        mask_k = lat_idx == k
        if mask_k.sum() == 0:
            continue
        out[:, :, k] = np.nanmean(data[:, :, mask_k], axis=2)

    coords = {"time": da["time"], "plev": da["plev"], "lat": ("lat", lat_centers)}
    return xr.DataArray(out, dims=("time", "plev", "lat"), coords=coords)


def _zonal_mean_structured(da: xr.DataArray) -> xr.DataArray:
    for lon_dim in ("lon", "longitude"):
        if lon_dim in da.dims:
            return da.mean(lon_dim, skipna=True)
    return da


def _annual_zonal_mean(da: xr.DataArray) -> xr.DataArray:
    """Annual mean → zonal mean. Returns (year, plev, lat)."""
    if "i" in da.dims and "latitude" in da.coords:
        da = _zonal_mean_unstructured(da)
    else:
        da = _zonal_mean_structured(da)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ann = da.groupby("time.year").mean("time", skipna=True)
    return ann.rename({"year": "time"})


def _linregress_field(ann: xr.DataArray) -> xr.Dataset:
    """Per-(plev, lat) OLS trend over time. ann: (time, plev, lat)."""
    ann = ann.transpose("time", "plev", "lat")
    years = ann["time"].values.astype(float)
    data  = ann.values  # (time, plev, lat)

    shape = data.shape[1:]
    slope     = np.full(shape, np.nan, dtype=np.float64)
    intercept = np.full(shape, np.nan, dtype=np.float64)
    r_val     = np.full(shape, np.nan, dtype=np.float64)
    p_val     = np.full(shape, np.nan, dtype=np.float64)
    stderr    = np.full(shape, np.nan, dtype=np.float64)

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


# ---------------------------------------------------------------------------
# Per-model processing
# ---------------------------------------------------------------------------

def process_model(model_dir: str, grid: str, out_key: str,
                  force: bool = False) -> bool:
    out_path = TRENDS_DIR / f"ta_{out_key}_ann_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    if out_path.exists() and not force:
        print(f"  skip {out_key} (exists)")
        return True

    files = _glob_member_files(model_dir, grid)
    if not files:
        print(f"  SKIP {out_key}: no {grid} files in {AIMIP_ROOT/model_dir/'ta/Amon'}")
        return False

    print(f"  {out_key}: {len(files)} member(s), grid={grid}")

    member_results = []
    member_ids     = []

    for f in files:
        mid = _member_id_from_path(f)
        print(f"    {mid}: {f.name}", flush=True)
        try:
            ds = xr.open_dataset(f, use_cftime=True)
            da = ds["ta"].squeeze(drop=True)
            if "bnds" in da.dims:
                da = da.isel(bnds=0, drop=True)

            # Normalise plev dimension name
            for alias in ("pressure", "level", "model_layer"):
                if alias in da.dims and "plev" not in da.dims:
                    da = da.rename({alias: "plev"})

            # Ensure plev values are in Pa (some _gr_ files use hPa)
            plev_vals = da["plev"].values.astype(float)
            if plev_vals.max() < 2000:   # hPa → Pa
                da = da.assign_coords(plev=plev_vals * 100.0)

            ann = _annual_zonal_mean(da)
            ann = ann.sel(time=slice(START_YEAR, END_YEAR))

            if len(ann["time"]) < N_YEARS * 0.8:
                print(f"      WARNING: only {len(ann['time'])} years — skipping")
                ds.close()
                continue

            result_ds = _linregress_field(ann)
            member_results.append(result_ds)
            member_ids.append(mid)
            ds.close()

        except Exception as exc:
            print(f"      ERROR: {exc}")
            continue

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

def process_amip_piforcing(force: bool = False) -> bool:
    out_path = TRENDS_DIR / f"ta_amip_piforcing_ann_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    if out_path.exists() and not force:
        print("  skip amip_piforcing (exists)")
        return True

    files = sorted(AMIP_PIF_TA_DIR.glob("ta_CMIP6_*.nc"))
    if not files:
        print(f"  SKIP amip_piforcing: no files in {AMIP_PIF_TA_DIR}")
        return False

    print(f"  amip_piforcing: {len(files)} model files")

    member_results = []
    member_ids     = []

    for f in files:
        print(f"    {f.name}", flush=True)
        try:
            ds = xr.open_dataset(f, chunks={"time": 12}, use_cftime=True)
            da = ds["ta"]

            # plev in Pa — may need normalisation
            plev_vals = da["plev"].values.astype(float)
            if plev_vals.max() < 2000:   # hPa → Pa
                da = da.assign_coords(plev=plev_vals * 100.0)

            # Pre-filter to target years
            t_idx  = ds.indexes["time"]
            years_arr = np.array(t_idx.year)
            keep = (years_arr >= START_YEAR) & (years_arr <= END_YEAR)
            da = da.isel(time=keep)

            if da.sizes["time"] == 0:
                print(f"      no timesteps in {START_YEAR}–{END_YEAR} — skip")
                ds.close()
                continue

            # Zonal mean before loading (reduces lon dimension in memory)
            for lon_dim in ("lon", "longitude"):
                if lon_dim in da.dims:
                    da = da.mean(lon_dim, skipna=True)
                    break

            da = da.load()
            ds.close()

            # Handle member_id dimension (files may have member_id=1)
            if "member_id" in da.dims:
                for m_idx in range(da.sizes["member_id"]):
                    da_m = da.isel(member_id=m_idx, drop=True)
                    ann_m = _annual_zonal_mean(da_m)
                    ann_m = ann_m.sel(time=slice(START_YEAR, END_YEAR))
                    if len(ann_m["time"]) < N_YEARS * 0.8:
                        continue
                    result_ds = _linregress_field(ann_m)
                    member_results.append(result_ds)
                    member_ids.append(f"{f.stem}_m{m_idx+1}")
            else:
                ann = _annual_zonal_mean(da)
                ann = ann.sel(time=slice(START_YEAR, END_YEAR))
                if len(ann["time"]) < N_YEARS * 0.8:
                    print(f"      only {len(ann['time'])} years — skip")
                    del da, ann
                    gc.collect()
                    continue
                result_ds = _linregress_field(ann)
                member_results.append(result_ds)
                member_ids.append(f.stem)

            del da
            gc.collect()

        except Exception as exc:
            print(f"      ERROR: {exc}")
            continue

    if not member_results:
        print("  SKIP amip_piforcing: no usable members")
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
    ap.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    ap.add_argument("--amip-piforcing", action="store_true",
                    help="Process AMIP-piForcing ta only")
    args = ap.parse_args()

    TRENDS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {TRENDS_DIR}")
    print(f"Period: {START_YEAR}–{END_YEAR}\n")

    ok = failed = 0

    if args.amip_piforcing:
        print("Processing AMIP-piForcing ta ...")
        if process_amip_piforcing(force=args.force):
            ok += 1
        else:
            failed += 1
    else:
        for model_dir, grid, out_key in MODELS:
            print(f"Processing {model_dir} ({out_key}) ...")
            if process_model(model_dir, grid, out_key, force=args.force):
                ok += 1
            else:
                failed += 1

    print(f"\nDone: {ok} written, {failed} skipped/failed.")


if __name__ == "__main__":
    main()
