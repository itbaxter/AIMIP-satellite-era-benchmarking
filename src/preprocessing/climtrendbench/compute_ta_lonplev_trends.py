#!/usr/bin/env python
"""
compute_ta_lonplev_trends.py
Compute tropical-mean (20S-20N) lon-plev temperature (ta) trend 1981-2014
for ERA5, ACE2-ERA5 (full and fixed-CO2), and AIMIP models.

Outputs (plev, lon) OLS slope fields in K / 34yr.

Run from ClimTrendBench/main/:
  /project/tas1/itbaxter/conda-envs/genpy3/bin/python \
    /project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/compute_ta_lonplev_trends.py
"""

from __future__ import annotations
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import numpy as np
import xarray as xr
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
START_YEAR, END_YEAR = 1981, 2014
N_YEARS = END_YEAR - START_YEAR + 1  # 34

LAT_S, LAT_N = -20.0, 20.0   # tropical band for meridional mean

OUT_DIR = Path(
    os.path.join(paths.CTB_DIR, "data/plev_trends/lonplev_trends")
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PLEV_TRENDS = Path(
    os.path.join(paths.CTB_DIR, "data/plev_trends")
)
AIMIP_DIR = Path(paths.AIMIP_RAW_DIR)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_dim(da, candidates):
    for c in candidates:
        if c in da.dims:
            return c
    return None


def _normalize_coords(da):
    """Rename latitude/longitude/pressure_level to lat/lon/plev if needed."""
    renames = {}
    for old, new in [("latitude", "lat"), ("longitude", "lon"),
                     ("pressure_level", "plev"), ("valid_time", "time"),
                     ("lev_p", "plev")]:
        if old in da.dims or old in da.coords:
            renames[old] = new
    if renames:
        da = da.rename(renames)
    return da


def _to_hpa(da):
    """Convert plev from Pa to hPa if needed."""
    plev = da["plev"].values.astype(float)
    if plev.max() > 1100:
        da["plev"] = plev / 100.0
    return da


def _annual_mean(da, time_dim="time"):
    """Resample to annual means; handles both datetime64 and cftime."""
    try:
        return da.resample({time_dim: "YE"}).mean()
    except Exception:
        return da.groupby(f"{time_dim}.year").mean()


def _trop_lat_mean(da, lat_dim="lat"):
    """Area-weighted mean over LAT_S to LAT_N."""
    da = da.sortby(lat_dim)
    sub = da.sel({lat_dim: slice(LAT_S, LAT_N)})
    cos_w = np.cos(np.deg2rad(sub[lat_dim]))
    return (sub * cos_w).sum(lat_dim) / cos_w.sum()


def _ols_trend(arr_tl):
    """
    arr_tl: (time, ...) numpy array, first dim is time.
    Returns slope in units/yr * N_YEARS.
    """
    nt = arr_tl.shape[0]
    x = np.arange(nt, dtype=float)
    xbar = x.mean()
    sxx = float(np.sum((x - xbar) ** 2))
    resid = arr_tl - np.nanmean(arr_tl, axis=0, keepdims=True)
    slope_per_yr = np.nansum(
        resid * (x - xbar).reshape((-1,) + (1,) * (arr_tl.ndim - 1)), axis=0
    ) / sxx
    return slope_per_yr * N_YEARS


def _normalize_lon(da):
    """Normalize longitude to 0-360 if it is in -180 to 180 convention."""
    if "lon" not in da.dims:
        return da
    if float(da["lon"].values.min()) < -90:
        da = da.assign_coords(lon=(da["lon"] % 360)).sortby("lon")
    return da


def _save_lonplev(slopes_plev_lon, plev_vals, lon_vals, model_key,
                  member_labels=None, n_members=None):
    """Save (plev, lon) slope array to NetCDF in lonplev_trends/."""
    out_path = OUT_DIR / f"ta_{model_key}_ann_lonplev_trend_{START_YEAR}_{END_YEAR}.nc"
    ds = xr.Dataset(
        {"slope": (["plev", "lon"], slopes_plev_lon.astype("float32"))},
        coords={"plev": plev_vals.astype("float32"),
                "lon":  lon_vals.astype("float32")},
        attrs={
            "description": (f"{model_key} ta tropical-mean (20S-20N) lon-plev "
                            f"trend {START_YEAR}-{END_YEAR}"),
            "units": "K / 34yr",
            "lat_band": f"{LAT_S}–{LAT_N}°N",
            "n_years": N_YEARS,
        }
    )
    if member_labels:
        ds.attrs["member_labels"] = ",".join(member_labels)
    if n_members is not None:
        ds.attrs["n_members"] = n_members
    tmp = out_path.with_suffix(".nc.tmp")
    ds.to_netcdf(tmp)
    tmp.rename(out_path)
    print(f"  → {out_path.name}")


def _save_lonplev_with_members(slopes_mean, all_slopes, plev_vals, lon_vals,
                                model_key, labels):
    """Save ensemble-mean + per-member slopes to NetCDF."""
    out_path = OUT_DIR / f"ta_{model_key}_ann_lonplev_trend_{START_YEAR}_{END_YEAR}.nc"
    ds_out = xr.Dataset(
        {"slope":         (["plev", "lon"], slopes_mean.astype("float32")),
         "slope_members": (["member", "plev", "lon"],
                           np.array(all_slopes).astype("float32"))},
        coords={"plev":   plev_vals.astype("float32"),
                "lon":    lon_vals.astype("float32"),
                "member": np.arange(len(all_slopes))},
        attrs={
            "description": (f"{model_key} ta tropical-mean (20S-20N) lon-plev "
                            f"trend {START_YEAR}-{END_YEAR}"),
            "units": "K / 34yr",
            "lat_band": f"{LAT_S}–{LAT_N}°N",
            "n_years": N_YEARS,
            "n_members": len(all_slopes),
            "member_labels": ",".join(labels),
        }
    )
    tmp = out_path.with_suffix(".nc.tmp")
    ds_out.to_netcdf(tmp); tmp.rename(out_path)
    print(f"  → {out_path.name}  (n_members={len(all_slopes)})")


# ── ERA5 ──────────────────────────────────────────────────────────────────────

def process_era5():
    """Use precomputed annual slope (K/yr). Take tropical lat mean × 34."""
    print("ERA5...")
    src = PLEV_TRENDS / "ta_era5_annual_trend_clim_1981_2014.nc"
    if not src.exists():
        print(f"  NOT FOUND: {src}"); return

    ds = xr.open_dataset(src)
    slope = ds["slope"].isel(member_id=0)   # (plev, lat, lon), slope in K/yr
    slope = _normalize_coords(slope)
    slope = _to_hpa(slope)

    # Tropical lat mean (area-weighted)
    slope = slope.sortby("lat")
    trop = slope.sel(lat=slice(LAT_S, LAT_N))
    cos_w = np.cos(np.deg2rad(trop["lat"].values))
    slope_trop = (trop.values * cos_w[None, :, None]).sum(axis=1) / cos_w.sum()
    # shape: (plev, lon)
    slope_34 = slope_trop * N_YEARS   # K/yr → K/34yr

    plev_vals = slope["plev"].values.astype(float)
    lon_vals  = slope["lon"].values.astype(float)
    ds.close()

    _save_lonplev(slope_34, plev_vals, lon_vals, "era5")


# ── ACE2-ERA5 (dims: plev, time, lat, lon) ────────────────────────────────────

def _process_ace2_transposed(model_key, gr_files, n_members_max=5):
    """Process ACE2-style gr files where dims are (plev, time, lat, lon)."""
    print(f"{model_key}...")
    all_slopes = []
    labels = []
    plev_vals = lon_vals = None

    for fi, f in enumerate(sorted(gr_files)[:n_members_max]):
        ds = xr.open_dataset(f, chunks={"time": 12})
        da = ds["ta"]   # (plev, time, lat, lon)
        da = _normalize_coords(da)

        # Transpose to (time, plev, lat, lon)
        da = da.transpose("time", "plev", "lat", "lon")
        da = _to_hpa(da)

        # Sort lat ascending
        if float(da["lat"].values[0]) > float(da["lat"].values[-1]):
            da = da.isel(lat=slice(None, None, -1))

        # Select 1981-2014
        try:
            da = da.sel(time=slice(str(START_YEAR), str(END_YEAR)))
        except Exception:
            years = da["time"].dt.year.values
            da = da.isel(time=(years >= START_YEAR) & (years <= END_YEAR))

        # Annual mean
        try:
            da_ann = da.resample(time="YE").mean().compute()
        except Exception:
            da_ann = da.groupby("time.year").mean().compute()
            da_ann = da_ann.rename({"year": "time"})

        n_t = da_ann.sizes.get("time", da_ann.sizes.get("year", 0))
        if n_t < 10:
            print(f"  member {fi}: insufficient years ({n_t}), skipping")
            ds.close(); continue

        # Tropical lat mean
        da_trop = _trop_lat_mean(da_ann, "lat")  # (time, plev, lon)

        if plev_vals is None:
            plev_vals = da_trop["plev"].values.astype(float)
            lon_vals  = da_trop["lon"].values.astype(float)

        arr = da_trop.values.astype(float)   # (time, plev, lon), K
        slopes_pl = _ols_trend(arr)           # (plev, lon), K/34yr
        all_slopes.append(slopes_pl)
        labels.append(f"m{fi+1}")

        ds.close()
        print(f"  member {fi+1}: T850 tropical mean trend = "
              f"{slopes_pl[int(np.argmin(np.abs(plev_vals-850))), :].mean():.3f} K/34yr")

    if not all_slopes:
        print(f"  No data for {model_key}, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    _save_lonplev_with_members(slopes_mean, all_slopes, plev_vals, lon_vals,
                               model_key, labels)


def process_ace2_full():
    gr_files = sorted((AIMIP_DIR / "ACE2-ERA5/ta/Amon").glob("*_gr_*.nc"))
    if not gr_files:
        print("ACE2-ERA5: no gr files found"); return
    _process_ace2_transposed("ACE2-ERA5", gr_files, n_members_max=5)


def process_ace2_fixed():
    """ACE2-ERA5 fixed CO2 (rs2_co2_clima) 36-member large ensemble."""
    print("ACE2-ERA5-fixed (co2_clima, 36-member)...")
    ta_dir = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/ta"))
    files = sorted(ta_dir.glob("*.nc"))
    if not files:
        print(f"  no files in {ta_dir}"); return

    all_slopes = []
    labels = []
    plev_vals = lon_vals = None

    for fi, f in enumerate(files):
        ds = xr.open_dataset(f, chunks={"time": 12})
        da = ds["T"]
        da = _normalize_coords(da)   # lev_p → plev
        da = _to_hpa(da)

        if "lat" in da.dims and float(da["lat"].values[0]) > float(da["lat"].values[-1]):
            da = da.isel(lat=slice(None, None, -1))

        da = da.sel(time=slice(str(START_YEAR), str(END_YEAR)),
                    lat=slice(LAT_S, LAT_N))
        da_ann = da.resample(time="YE").mean().compute()

        n_t = da_ann.sizes.get("time", 0)
        if n_t < 10:
            print(f"  member {fi+1}: only {n_t} years, skipping")
            ds.close(); continue

        da_trop = _trop_lat_mean(da_ann, "lat")
        da_trop = da_trop.transpose("time", "plev", "lon")

        if plev_vals is None:
            plev_vals = da_trop["plev"].values.astype(float)
            lon_vals  = da_trop["lon"].values.astype(float)

        arr = da_trop.values.astype(float)
        slopes_pl = _ols_trend(arr)
        all_slopes.append(slopes_pl)
        labels.append(f"m{fi+1}")
        ds.close()

        i250 = int(np.argmin(np.abs(plev_vals - 250)))
        print(f"  member {fi+1}: T250 trend = {slopes_pl[i250, :].mean():.3f} K/34yr")

    if not all_slopes:
        print("  ACE2-ERA5-fixed: no usable data, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    _save_lonplev_with_members(slopes_mean, all_slopes, plev_vals, lon_vals,
                               "ACE2-ERA5-fixed", labels)


# ── Generic AIMIP model (time, plev, lat, lon) ────────────────────────────────

def process_aimip_model(model_key, ta_files, n_members_max=5):
    """Process AIMIP model ta files. Each file = one member."""
    print(f"{model_key}...")
    all_slopes = []
    labels     = []
    plev_vals = lon_vals = None

    for fi, f in enumerate(sorted(ta_files)[:n_members_max]):
        ds = xr.open_dataset(f, chunks={"time": 12})
        da = ds["ta"]
        da = _normalize_coords(da)
        da = _to_hpa(da)

        # Sort lat ascending
        if float(da["lat"].values[0]) > float(da["lat"].values[-1]):
            da = da.isel(lat=slice(None, None, -1))

        # Normalize lon to 0-360
        da = _normalize_lon(da)

        # Select 1981-2014
        try:
            da = da.sel(time=slice(str(START_YEAR), str(END_YEAR)))
        except Exception:
            years = da["time"].dt.year.values
            da = da.isel(time=(years >= START_YEAR) & (years <= END_YEAR))

        # Annual means
        try:
            da_ann = da.resample(time="YE").mean().compute()
        except Exception:
            da_ann = da.groupby("time.year").mean().compute()
            da_ann = da_ann.rename({"year": "time"})

        if da_ann.sizes.get("time", da_ann.sizes.get("year", 0)) < 10:
            print(f"  member {fi}: insufficient years, skipping")
            ds.close(); continue

        # Tropical lat mean → ensure (time, plev, lon) ordering
        da_trop = _trop_lat_mean(da_ann, "lat")
        time_dim = [d for d in da_trop.dims if d in ("time", "year")][0]
        lon_dim  = "lon"
        plev_dim = [d for d in da_trop.dims if d not in (time_dim, lon_dim)][0]
        da_trop = da_trop.transpose(time_dim, plev_dim, lon_dim)

        if plev_vals is None:
            plev_vals = da_trop[plev_dim].values.astype(float)
            lon_vals  = da_trop[lon_dim].values.astype(float)

        arr = da_trop.values.astype(float)   # K
        slopes_pl = _ols_trend(arr)           # (plev, lon), K/34yr
        all_slopes.append(slopes_pl)
        labels.append(f"m{fi+1}")
        ds.close()
        print(f"  member {fi+1}: T850 trend = "
              f"{slopes_pl[int(np.argmin(np.abs(plev_vals-850))), :].mean():.3f} K/34yr")

    if not all_slopes:
        print(f"  No data for {model_key}, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    _save_lonplev_with_members(slopes_mean, all_slopes, plev_vals, lon_vals,
                               model_key, labels)


# ── ACE2-ERA5 37-member large ensemble (monthly pressure-level nc) ────────────

def process_ace2_37():
    """ACE2-ERA5 37-member LE from monthly pressure-level nc files."""
    print("ACE2-ERA5-37...")
    ta_dir = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/ta"))
    files = sorted(ta_dir.glob("*.nc"))
    if not files:
        print(f"  no files found in {ta_dir}"); return

    all_slopes = []
    labels = []
    plev_vals = lon_vals = None

    for fi, f in enumerate(files):
        ds = xr.open_dataset(f, chunks={"time": 12})
        da = ds["T"]
        da = _normalize_coords(da)   # lev_p → plev, latitude → lat, longitude → lon
        da = _to_hpa(da)             # lev_p already hPa; no-op but safe

        # Sort lat ascending
        if "lat" in da.dims and float(da["lat"].values[0]) > float(da["lat"].values[-1]):
            da = da.isel(lat=slice(None, None, -1))

        da = da.sel(time=slice(str(START_YEAR), str(END_YEAR)),
                    lat=slice(LAT_S, LAT_N))
        da_ann = da.resample(time="YE").mean().compute()

        n_t = da_ann.sizes.get("time", 0)
        if n_t < 10:
            print(f"  member {fi+1}: only {n_t} years, skipping")
            ds.close(); continue

        da_trop = _trop_lat_mean(da_ann, "lat")  # (time, plev, lon)
        da_trop = da_trop.transpose("time", "plev", "lon")

        if plev_vals is None:
            plev_vals = da_trop["plev"].values.astype(float)
            lon_vals  = da_trop["lon"].values.astype(float)

        arr = da_trop.values.astype(float)
        slopes_pl = _ols_trend(arr)
        all_slopes.append(slopes_pl)
        labels.append(f"m{fi+1}")
        ds.close()

        i250 = int(np.argmin(np.abs(plev_vals - 250)))
        print(f"  member {fi+1}: T250 trend = {slopes_pl[i250, :].mean():.3f} K/34yr")

    if not all_slopes:
        print("  ACE2-ERA5-37: no usable data, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    _save_lonplev_with_members(slopes_mean, all_slopes, plev_vals, lon_vals,
                               "ACE2-ERA5-37", labels)


# ── NeuralGCM 37-member large ensemble (precomputed monthly nc) ───────────────

def process_neuralgcm_37():
    """NeuralGCM 37-member LE from precomputed monthly temperature nc file.

    File: tmp_monthly_1981-2023_csp_pe.nc
    Vars: '0', '1', ..., '36' — each is one member, dims (time, level, lon, lat)
    Level: ERA5 37 pressure levels in hPa.
    """
    print("NeuralGCM-37...")
    src = Path(os.path.join(paths.NGCM_RAW_DIR, "tmp_monthly_1981-2023_csp_pe.nc"))
    if not src.exists():
        print(f"  NOT FOUND: {src}"); return

    ds = xr.open_dataset(src)
    member_vars = sorted([v for v in ds.data_vars if v.isdigit()], key=int)
    if not member_vars:
        print("  no member variables found"); return

    # Get coordinates once
    lev = ds["level"].values.astype(float)
    lat = ds["latitude"].values.astype(float)
    lon = ds["longitude"].values.astype(float)

    # Sort lat ascending
    if lat[0] > lat[-1]:
        lat_asc = lat[::-1]
        lat_idx = slice(None, None, -1)
    else:
        lat_asc = lat
        lat_idx = slice(None)

    # Tropical lat mask
    trop_mask = (lat_asc >= LAT_S) & (lat_asc <= LAT_N)
    lat_trop = lat_asc[trop_mask]
    cos_w = np.cos(np.deg2rad(lat_trop))

    all_slopes = []
    labels = []

    for mi, vname in enumerate(member_vars):
        da = ds[vname]   # (time, level, longitude, latitude)
        da = da.sel(time=slice(str(START_YEAR), str(END_YEAR)))
        da_ann = da.resample(time="YE").mean().load()

        n_t = da_ann.sizes.get("time", 0)
        if n_t < 10:
            print(f"  member {mi+1}: only {n_t} years, skipping"); continue

        arr = da_ann.values.astype(float)              # (time, level, lon, lat)
        arr = arr[:, :, :, lat_idx]                    # sort lat ascending
        arr_trop = arr[:, :, :, trop_mask]             # (time, level, lon, n_trop)
        arr_mean = (arr_trop * cos_w[None, None, None, :]).sum(axis=3) / cos_w.sum()
        # shape: (time, level, lon)

        slopes_pl = _ols_trend(arr_mean)               # (level, lon), K/34yr
        all_slopes.append(slopes_pl)
        labels.append(f"ic{mi+1}")

        i250 = int(np.argmin(np.abs(lev - 250)))
        print(f"  member {mi+1}: T250 trend = {slopes_pl[i250, :].mean():.3f} K/34yr")

    ds.close()
    if not all_slopes:
        print("  NeuralGCM-37: no usable data, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    _save_lonplev_with_members(slopes_mean, all_slopes, lev, lon,
                               "NeuralGCM-37", labels)


# ── AMIP-style ensembles (member_id, time, plev, lat, lon) ────────────────────

def _process_amip_dir(ta_dir, model_key, label_prefix="AMIP"):
    """Process (member_id, time, plev, lat, lon) multi-model archives."""
    print(f"{label_prefix}...")
    ta_dir = Path(ta_dir)
    files = sorted(ta_dir.glob("ta_CMIP6_*.nc"))
    if not files:
        print(f"  no files found in {ta_dir}"); return

    all_slopes = []
    labels = []
    plev_vals = lon_vals = None

    for f in files:
        model_name = f.stem.split("_")[2]
        ds_probe = xr.open_dataset(f)
        da_probe = ds_probe["ta"]
        n_members = da_probe.sizes.get("member_id", 1)
        if plev_vals is None:
            da_tmp = _to_hpa(da_probe)
            plev_vals = da_tmp["plev"].values.astype(float)
            lon_vals  = da_tmp["lon"].values.astype(float)
        ds_probe.close()

        model_slopes = []
        for mi in range(n_members):
            ds = xr.open_dataset(f)
            da = ds["ta"].isel(member_id=mi)  # (time, plev, lat, lon)
            da = _to_hpa(da)

            if float(da["lat"].values[0]) > float(da["lat"].values[-1]):
                da = da.isel(lat=slice(None, None, -1))

            da = da.sel(lat=slice(LAT_S, LAT_N))
            try:
                da = da.sel(time=slice(str(START_YEAR), str(END_YEAR)))
            except Exception:
                years = da["time"].dt.year.values
                da = da.isel(time=(years >= START_YEAR) & (years <= END_YEAR))

            da = da.load()
            ds.close()

            if da.sizes.get("time", 0) < 12:
                continue

            try:
                da_ann = da.resample(time="YE").mean()
            except Exception:
                da_ann = da.groupby("time.year").mean()
                da_ann = da_ann.rename({"year": "time"})

            n_t = da_ann.sizes.get("time", da_ann.sizes.get("year", 0))
            if n_t < 10:
                continue

            lat_sub = da_ann["lat"].values
            cos_w   = np.cos(np.deg2rad(lat_sub))
            arr_ann = da_ann.values.astype(float)   # (time, plev, lat, lon)
            arr_trop = (np.sum(arr_ann * cos_w[None, None, :, None], axis=2)
                        / cos_w.sum())              # (time, plev, lon)

            slopes_pl = _ols_trend(arr_trop)   # (plev, lon), K/34yr
            all_slopes.append(slopes_pl)
            labels.append(f"{model_name}_m{mi+1}")
            model_slopes.append(slopes_pl)

        print(f"  {model_name}: {len(model_slopes)} members")

    if not all_slopes:
        print(f"  {label_prefix}: no usable data, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    out_path = OUT_DIR / f"ta_{model_key}_ann_lonplev_trend_{START_YEAR}_{END_YEAR}.nc"
    ds_out = xr.Dataset(
        {"slope":         (["plev", "lon"], slopes_mean.astype("float32")),
         "slope_members": (["member", "plev", "lon"],
                           np.array(all_slopes).astype("float32"))},
        coords={"plev":   plev_vals.astype("float32"),
                "lon":    lon_vals.astype("float32"),
                "member": np.arange(len(all_slopes))},
        attrs={
            "description": (f"{label_prefix} ta tropical-mean (20S-20N) "
                            f"lon-plev trend {START_YEAR}-{END_YEAR}"),
            "units": "K / 34yr",
            "lat_band": f"{LAT_S}–{LAT_N}°N",
            "n_years": N_YEARS,
            "n_members": len(all_slopes),
            "member_labels": ",".join(labels),
        }
    )
    tmp = out_path.with_suffix(".nc.tmp")
    ds_out.to_netcdf(tmp); tmp.rename(out_path)
    print(f"  → {out_path.name}  (n_members={len(all_slopes)})")


# ── Model dispatch ────────────────────────────────────────────────────────────

def main():
    # ERA5 from precomputed slope file
    process_era5()

    # ACE2-ERA5 full forcing (plev, time, lat, lon) → transpose
    process_ace2_full()

    # ACE2-1-ERA5 fixed CO2 (same structure, 4 members)
    process_ace2_fixed()

    # Standard AIMIP models (time, plev, lat, lon)
    model_configs = [
        ("ArchesWeather",
         sorted((AIMIP_DIR / "ArchesWeather/ta/Amon").glob("*.nc"))),
        ("ArchesWeatherGen",
         sorted((AIMIP_DIR / "ArchesWeatherGen/ta/Amon").glob("*.nc"))),
        ("MD-1p5",
         sorted((AIMIP_DIR / "MD-1p5/ta/Amon").glob("*_gr_*.nc"))),
        # cBottle-1-3: gr files, lon -180 to 180 (_normalize_lon fixes it)
        ("cBottle-1-3",
         sorted((AIMIP_DIR / "cBottle-1-3/ta/Amon").glob("*_gr_*.nc"))[:5]),
    ]

    for model_key, files in model_configs:
        if not files:
            print(f"{model_key}: no files found")
            continue
        process_aimip_model(model_key, files, n_members_max=5)

    # NeuralGCM: dims (time, plev, lon, lat) → transpose handled in process_aimip_model
    ngcm_files = sorted((AIMIP_DIR / "NeuralGCM/ta/Amon").glob("*.nc"))
    if not ngcm_files:
        # Fall back to versioned subdir
        ngcm_files = sorted((AIMIP_DIR / "NeuralGCM/ta/Amon/v20260304").glob("*.nc"))
    process_aimip_model("NeuralGCM", ngcm_files, n_members_max=5)

    # ACE2-ERA5 37-member large ensemble (monthly pressure-level nc)
    process_ace2_37()

    # NeuralGCM 37-member large ensemble (6-hourly zarr)
    process_neuralgcm_37()

    # CMIP6 AMIP multi-model ensemble
    _process_amip_dir(
        os.path.join(paths.CMIP6_DIR, "amip/180x360/ta"),
        model_key="AMIP", label_prefix="AMIP ensemble")

    # CMIP6 AMIP-piForcing (SST-only forcing)
    _process_amip_dir(
        os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/ta"),
        model_key="AMIP-piForcing", label_prefix="AMIP-piForcing")

    print("\nDone. Outputs in:")
    print(f"  {OUT_DIR}")


if __name__ == "__main__":
    main()
