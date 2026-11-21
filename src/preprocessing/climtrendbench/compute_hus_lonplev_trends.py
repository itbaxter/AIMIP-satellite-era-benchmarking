#!/usr/bin/env python
"""
compute_hus_lonplev_trends.py
Compute tropical-mean (20S-20N) lon-plev specific humidity trend 1981-2014
for ERA5 and AIMIP models.

Outputs (plev, lon) OLS slope fields in g/kg / 34yr.
Also extracts Warm Pool Q850 (120-180E, 20S-20N) trend per member.

Run from ClimTrendBench/main/:
  /project/tas1/itbaxter/conda-envs/genpy3/bin/python \
    /project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/compute_hus_lonplev_trends.py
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

LAT_S, LAT_N   = -20.0, 20.0          # tropical band for meridional mean
WP_LON0, WP_LON1 = 120.0, 180.0       # Pacific Warm Pool longitude range
Q850_HPA        = 850.0

OUT_DIR = Path(
    os.path.join(paths.CTB_DIR, "data/plev_trends/lonplev_trends")
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ERA5_HUS_DIR = Path(os.path.join(paths.PROJECT_DIR, "itbaxter/derived/ERA5/hus"))
AIMIP_HUS    = Path(paths.AIMIP_RAW_DIR)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_dim(da, candidates):
    for c in candidates:
        if c in da.dims:
            return c
    return None


def _normalize_coords(da):
    """Rename latitude/longitude/pressure_level to lat/lon/plev if needed."""
    renames = {}
    existing = set(da.dims) | set(da.coords)
    for old, new in [("latitude", "lat"), ("longitude", "lon"),
                     ("pressure_level", "plev"), ("valid_time", "time"),
                     ("lev_p", "plev")]:
        if old in existing and new not in existing:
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


def _select_plev(da, target_hpa):
    plev = da["plev"].values.astype(float)
    idx = int(np.argmin(np.abs(plev - target_hpa)))
    return da.isel(plev=idx)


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
    # vectorised OLS
    resid = arr_tl - np.nanmean(arr_tl, axis=0, keepdims=True)
    slope_per_yr = np.nansum(resid * (x - xbar).reshape((-1,) + (1,) * (arr_tl.ndim - 1)),
                              axis=0) / sxx
    return slope_per_yr * N_YEARS


def _wp_mean(da_lon, lon_dim="lon"):
    """Area-weighted mean over Warm Pool longitude range (lat already averaged)."""
    da = da_lon.sortby(lon_dim)
    lon = da[lon_dim].values
    # 120-180°E is positive in both 0-360 and -180-180 conventions
    mask = (lon >= WP_LON0) & (lon <= WP_LON1)
    sub = da.isel({lon_dim: mask})
    return float(sub.mean(lon_dim).values)


def _normalize_lon(da):
    """Normalize longitude to 0-360 if it is in -180 to 180 convention."""
    if "lon" not in da.dims:
        return da
    if float(da["lon"].values.min()) < -90:
        da = da.assign_coords(lon=(da["lon"] % 360)).sortby("lon")
    return da


def save_lonplev(slopes_plev_lon, plev_vals, lon_vals, model_key,
                 member_labels=None, warm_pool_q850=None):
    """Save (plev, lon) slope array and scalar Warm Pool Q850 to NetCDF."""
    out_path = OUT_DIR / f"hus_{model_key}_ann_lonplev_trend_{START_YEAR}_{END_YEAR}.nc"
    ds = xr.Dataset(
        {"slope": (["plev", "lon"], slopes_plev_lon.astype("float32"))},
        coords={"plev": plev_vals.astype("float32"),
                "lon":  lon_vals.astype("float32")},
        attrs={
            "description": (f"{model_key} hus tropical-mean (20S-20N) lon-plev "
                            f"trend {START_YEAR}-{END_YEAR}"),
            "units": "g/kg / 34yr",
            "lat_band": f"{LAT_S}–{LAT_N}°N",
            "n_years": N_YEARS,
        }
    )
    if member_labels:
        ds.attrs["member_labels"] = ",".join(member_labels)
    if warm_pool_q850 is not None:
        ds["warm_pool_q850"] = float(warm_pool_q850)
        ds["warm_pool_q850"].attrs = {
            "units": "g/kg / 34yr",
            "lon_range": f"{WP_LON0}–{WP_LON1}°E",
        }
    tmp = out_path.with_suffix(".nc.tmp")
    ds.to_netcdf(tmp)
    tmp.rename(out_path)
    print(f"  → {out_path.name}")


# ── ERA5 ──────────────────────────────────────────────────────────────────────

def process_era5():
    print("ERA5...")
    files = sorted(ERA5_HUS_DIR.glob("era5_hus_Amon_*.nc"))
    files = [f for f in files if START_YEAR <= int(f.stem[-4:]) <= END_YEAR]
    if not files:
        print("  ERA5 files not found, skipping")
        return

    ds_list = []
    for f in files:
        ds = xr.open_dataset(f)
        da = _normalize_coords(ds["q"])
        # Take annual mean (already monthly, 12 per file → take mean)
        da_ann = da.mean("time")   # one year per file → already annual
        da_ann = da_ann.expand_dims({"year": [int(f.stem[-4:])]})
        ds_list.append(da_ann)
        ds.close()

    da_all = xr.concat(ds_list, dim="year")  # (year, plev, lat, lon)
    da_all = _to_hpa(da_all)

    # Flip lat if needed
    if float(da_all["lat"].values[0]) > float(da_all["lat"].values[-1]):
        da_all = da_all.isel(lat=slice(None, None, -1))

    # 20S-20N lat mean → (year, plev, lon)
    da_trop = _trop_lat_mean(da_all, "lat")

    # Trend at each (plev, lon)
    arr = da_trop.values.astype(float) * 1e3   # kg/kg → g/kg
    slopes_pl = _ols_trend(arr)               # (plev, lon)

    plev_vals = da_all["plev"].values.astype(float)
    lon_vals  = da_all["lon"].values.astype(float)

    # Warm Pool Q850
    da_850 = _select_plev(da_trop, Q850_HPA) * 1e3
    wp = _wp_mean(da_850.mean("year"), "lon")   # climatological mean (not trend)
    # Trend at Warm Pool
    wp_trend = _ols_trend(da_850.sel(lon=slice(WP_LON0, WP_LON1)).mean("lon").values.astype(float) * 1)
    # actually wp_trend is a scalar here since we already averaged over lon and plev
    wp_slope = float(_ols_trend(
        (da_850.sel(lon=slice(WP_LON0, WP_LON1)) *
         np.cos(np.deg2rad(np.ones(da_850.sel(lon=slice(WP_LON0, WP_LON1))["lon"].size)))).mean("lon").values.astype(float).reshape(-1)
    ))
    # Simpler: just weighted mean over WP lons then OLS
    da_850_wp = da_850.sel(lon=slice(WP_LON0, WP_LON1)).mean("lon")  # (year,)
    wp_slope = float(_ols_trend(da_850_wp.values.astype(float).reshape(-1)))

    save_lonplev(slopes_pl, plev_vals, lon_vals, "era5",
                 warm_pool_q850=wp_slope)


# ── Generic AIMIP model (plev, lat, lon, time) ────────────────────────────────

def process_aimip_model(model_key, hus_files, q_varname="hus",
                        plev_pa=True, n_members_max=5):
    """Process AIMIP model hus files. Each file = one member."""
    print(f"{model_key}...")
    all_slopes = []
    all_wp     = []
    labels     = []

    for fi, f in enumerate(sorted(hus_files)[:n_members_max]):
        ds = xr.open_dataset(f, chunks={"time": 12})
        da = ds[q_varname]
        da = _normalize_coords(da)
        if plev_pa:
            da = _to_hpa(da)

        # Sort lat ascending
        if float(da["lat"].values[0]) > float(da["lat"].values[-1]):
            da = da.isel(lat=slice(None, None, -1))

        # Normalize lon to 0-360
        da = _normalize_lon(da)

        # Filter to 1981-2014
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

        # Convert to g/kg
        arr = da_trop.values.astype(float) * 1e3
        slopes_pl = _ols_trend(arr)               # (plev, lon)

        all_slopes.append(slopes_pl)
        labels.append(f"m{fi+1}")

        # Warm Pool Q850 trend
        da_850 = _select_plev(da_trop, Q850_HPA) * 1e3
        da_850_wp = da_850.sel(lon=slice(WP_LON0, WP_LON1)).mean("lon")
        wp_slope = float(_ols_trend(da_850_wp.values.astype(float).reshape(-1)))
        all_wp.append(wp_slope)

        ds.close()
        print(f"  member {fi+1}: WP Q850 trend = {wp_slope:.3f} g/kg/34yr")

    if not all_slopes:
        print(f"  No data for {model_key}, skipping")
        return

    # Ensemble mean slope for the panels; individual for scatter
    slopes_mean = np.mean(all_slopes, axis=0)
    plev_vals = da_trop[plev_dim].values.astype(float)
    lon_vals  = da_trop[lon_dim].values.astype(float)

    # Save ensemble-mean lon-plev trend + all member WP Q850
    ds_out = xr.Dataset(
        {"slope":        (["plev", "lon"], slopes_mean.astype("float32")),
         "slope_members":(["member", "plev", "lon"],
                          np.array(all_slopes).astype("float32"))},
        coords={"plev":   plev_vals.astype("float32"),
                "lon":    lon_vals.astype("float32"),
                "member": np.arange(len(all_slopes))},
        attrs={
            "description": (f"{model_key} hus tropical-mean (20S-20N) lon-plev "
                            f"trend {START_YEAR}-{END_YEAR}"),
            "units": "g/kg / 34yr",
            "lat_band": f"{LAT_S}–{LAT_N}°N",
            "n_years": N_YEARS,
            "member_labels": ",".join(labels),
            "warm_pool_q850_members": ",".join(f"{v:.4f}" for v in all_wp),
        }
    )
    out_path = OUT_DIR / f"hus_{model_key}_ann_lonplev_trend_{START_YEAR}_{END_YEAR}.nc"
    tmp = out_path.with_suffix(".nc.tmp")
    ds_out.to_netcdf(tmp); tmp.rename(out_path)
    print(f"  → {out_path.name}  (n_members={len(all_slopes)}, "
          f"WP Q850 mean={np.mean(all_wp):.3f})")


# ── NeuralGCM ─────────────────────────────────────────────────────────────────

def process_neuralgcm():
    files = sorted(Path(os.path.join(paths.AIMIP_RAW_DIR, "NeuralGCM/hus/Amon")).glob("*.nc"))
    if not files:
        print("NeuralGCM: no files found"); return
    # dims (time, plev, lon, lat) — lat/lon swapped, but process_aimip_model handles
    # it via the transpose step after _trop_lat_mean reduces lat.
    process_aimip_model("NeuralGCM", files, q_varname="hus", plev_pa=True,
                        n_members_max=len(files))


# ── cBottle-1-3 ───────────────────────────────────────────────────────────────

def process_cbottle():
    files = sorted(Path(os.path.join(paths.AIMIP_RAW_DIR, "cBottle-1-3/hus/Amon"))
                   .glob("*_gr_*.nc"))
    if not files:
        print("cBottle-1-3: no gr files found"); return
    # gr files are 180x360 regular grid; lon is -180 to 180 → _normalize_lon fixes it.
    process_aimip_model("cBottle-1-3", files, q_varname="hus", plev_pa=True,
                        n_members_max=len(files))


# ── AMIP-style ensembles (AMIP and AMIP-piForcing share same file structure) ───

def _process_amip_dir(hus_dir, model_key, label_prefix="AMIP"):
    """Core processor for (member_id, time, plev, lat, lon) multi-model archives."""
    print(f"{label_prefix}...")
    hus_dir = Path(hus_dir)
    files = sorted(hus_dir.glob("hus_CMIP6_*.nc"))
    if not files:
        print(f"  no files found in {hus_dir}"); return
    files = sorted(hus_dir.glob("hus_CMIP6_*.nc"))
    if not files:
        print("  no AMIP files found"); return

    all_slopes = []
    all_wp = []
    labels = []
    plev_vals = lon_vals = None

    for f in files:
        model_name = f.stem.split("_")[2]
        # Probe dims without loading
        ds_probe = xr.open_dataset(f)
        da_probe = ds_probe["hus"]
        n_members = da_probe.sizes.get("member_id", 1)
        if plev_vals is None:
            da_tmp = _to_hpa(da_probe)
            plev_vals = da_tmp["plev"].values.astype(float)
            lon_vals  = da_tmp["lon"].values.astype(float)
        ds_probe.close()

        model_wp = []
        for mi in range(n_members):
            # Open fresh per member to keep peak memory low (~300 MB per member)
            ds = xr.open_dataset(f)
            da = ds["hus"].isel(member_id=mi)  # (time, plev, lat, lon)
            da = _to_hpa(da)

            # Sort lat ascending
            if float(da["lat"].values[0]) > float(da["lat"].values[-1]):
                da = da.isel(lat=slice(None, None, -1))

            # Select tropical band + time before loading
            da = da.sel(lat=slice(LAT_S, LAT_N))
            try:
                da = da.sel(time=slice(str(START_YEAR), str(END_YEAR)))
            except Exception:
                years = da["time"].dt.year.values
                da = da.isel(time=(years >= START_YEAR) & (years <= END_YEAR))

            da = da.load()   # now ~280 MB for one member
            ds.close()

            if da.sizes.get("time", 0) < 12:   # skip files with no 1981-2014 coverage
                continue

            try:
                da_ann = da.resample(time="YE").mean()
            except Exception:
                da_ann = da.groupby("time.year").mean()
                da_ann = da_ann.rename({"year": "time"})

            n_t = da_ann.sizes.get("time", da_ann.sizes.get("year", 0))
            if n_t < 10:
                continue

            # Area-weighted lat mean → (time, plev, lon)
            lat_sub = da_ann["lat"].values
            cos_w   = np.cos(np.deg2rad(lat_sub))
            arr_ann = da_ann.values.astype(float)   # (time, plev, lat, lon)
            arr_trop = (np.sum(arr_ann * cos_w[None, None, :, None], axis=2)
                        / cos_w.sum())              # (time, plev, lon)

            arr_gkg = arr_trop * 1e3                # kg/kg → g/kg
            slopes_pl = _ols_trend(arr_gkg)         # (plev, lon)
            all_slopes.append(slopes_pl)
            labels.append(f"{model_name}_m{mi+1}")

            # WP Q850 trend
            i_850 = int(np.argmin(np.abs(plev_vals - 850.0)))
            arr_850 = arr_gkg[:, i_850, :]          # (time, lon)
            wp_mask = (lon_vals >= WP_LON0) & (lon_vals <= WP_LON1)
            arr_850_wp = arr_850[:, wp_mask].mean(axis=1)
            wp_slope = float(_ols_trend(arr_850_wp.reshape(-1)))
            all_wp.append(wp_slope)
            model_wp.append(wp_slope)

        print(f"  {model_name}: {len(model_wp)} members, "
              f"WP Q850 mean = {np.mean(model_wp) if model_wp else float('nan'):.3f}")

    if not all_slopes:
        print(f"  {label_prefix}: no usable data, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    n_total = len(all_slopes)

    out_path = OUT_DIR / f"hus_{model_key}_ann_lonplev_trend_{START_YEAR}_{END_YEAR}.nc"
    ds_out = xr.Dataset(
        {"slope":         (["plev", "lon"], slopes_mean.astype("float32")),
         "slope_members": (["member", "plev", "lon"],
                           np.array(all_slopes).astype("float32"))},
        coords={"plev":   plev_vals.astype("float32"),
                "lon":    lon_vals.astype("float32"),
                "member": np.arange(n_total)},
        attrs={
            "description": (f"{label_prefix} hus tropical-mean (20S-20N) "
                            f"lon-plev trend {START_YEAR}-{END_YEAR}"),
            "units": "g/kg / 34yr",
            "lat_band": f"{LAT_S}–{LAT_N}°N",
            "n_years": N_YEARS,
            "n_members": n_total,
            "member_labels": ",".join(labels),
            "warm_pool_q850_members": ",".join(f"{v:.4f}" for v in all_wp),
        }
    )
    tmp = out_path.with_suffix(".nc.tmp")
    ds_out.to_netcdf(tmp); tmp.rename(out_path)
    print(f"  → {out_path.name}  (n_members={n_total}, "
          f"WP Q850 mean={np.mean(all_wp):.3f})")


def process_ace2_fixed_hus():
    """ACE2-ERA5 fixed CO2 (rs2_co2_clima) hus from pressure-level nc files.

    Each file has variable Q (kg/kg), dims (time, lev_p, lat, lon), lev_p in hPa.
    """
    print("ACE2-ERA5-fixed (co2_clima) hus...")
    hus_dir = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/hus"))
    files = sorted(hus_dir.glob("*.nc"))
    if not files:
        print(f"  no files in {hus_dir}"); return

    all_slopes = []
    all_wp     = []
    labels     = []
    plev_vals = lon_vals = None

    for fi, f in enumerate(files):
        ds = xr.open_dataset(f, chunks={"time": 12})
        da = ds["Q"]                          # kg/kg
        da = _normalize_coords(da)            # lev_p → plev
        da = _to_hpa(da)                      # already hPa, but safe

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

        arr = da_trop.values.astype(float) * 1e3  # kg/kg → g/kg
        slopes_pl = _ols_trend(arr)

        # Warm Pool Q850 trend for this member
        i850 = int(np.argmin(np.abs(plev_vals - Q850_HPA)))
        lon = lon_vals
        wp_mask = (lon >= WP_LON0) & (lon <= WP_LON1)
        wp_slope = float(np.nanmean(slopes_pl[i850, wp_mask]))

        all_slopes.append(slopes_pl)
        all_wp.append(wp_slope)
        labels.append(f"m{fi+1}")
        ds.close()
        print(f"  member {fi+1}: WP Q850 = {wp_slope:.3f} g/kg/34yr")

    if not all_slopes:
        print("  ACE2-ERA5-fixed hus: no usable data, skipping"); return

    slopes_mean = np.mean(all_slopes, axis=0)
    out_path = OUT_DIR / f"hus_ACE2-ERA5-fixed_ann_lonplev_trend_{START_YEAR}_{END_YEAR}.nc"
    ds_out = xr.Dataset(
        {"slope":         (["plev", "lon"], slopes_mean.astype("float32")),
         "slope_members": (["member", "plev", "lon"],
                           np.array(all_slopes).astype("float32"))},
        coords={"plev":   plev_vals.astype("float32"),
                "lon":    lon_vals.astype("float32"),
                "member": np.arange(len(all_slopes))},
        attrs={
            "description": (f"ACE2-ERA5 fixed CO2 (co2_clima) hus tropical-mean (20S-20N) "
                            f"lon-plev trend {START_YEAR}-{END_YEAR}"),
            "units": "g/kg / 34yr",
            "lat_band": f"{LAT_S}–{LAT_N}°N",
            "n_years": N_YEARS,
            "n_members": len(all_slopes),
            "member_labels": ",".join(labels),
            "warm_pool_q850_members": ",".join(f"{v:.4f}" for v in all_wp),
        }
    )
    tmp = out_path.with_suffix(".nc.tmp")
    ds_out.to_netcdf(tmp); tmp.rename(out_path)
    print(f"  → {out_path.name}  (n_members={len(all_slopes)}, "
          f"WP Q850 mean={np.mean(all_wp):.3f})")


def process_amip_ensemble():
    _process_amip_dir(
        os.path.join(paths.CMIP6_DIR, "amip/180x360/hus"),
        model_key="AMIP", label_prefix="AMIP ensemble")


def process_amip_piforcing():
    _process_amip_dir(
        os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/hus"),
        model_key="AMIP-piForcing", label_prefix="AMIP-piForcing")


# ── Model dispatch ────────────────────────────────────────────────────────────

def main():
    # ERA5
    process_era5()

    # AIMIP 5-member models (standard lat/lon grids)
    model_configs = [
        ("ACE2-ERA5",
         sorted(Path(os.path.join(paths.AIMIP_RAW_DIR, "ACE2-ERA5/hus/Amon"))
                .glob("*_gr_*.nc")),
         True),
        # ACE2-1-ERA5 (fixed CO2) handled separately via process_ace2_fixed_hus()
        ("ArchesWeather",
         sorted(Path(os.path.join(paths.AIMIP_RAW_DIR, "ArchesWeather/hus"))
                .rglob("*.nc")),
         True),
        ("ArchesWeatherGen",
         sorted(Path(os.path.join(paths.AIMIP_RAW_DIR, "ArchesWeatherGen/hus"))
                .rglob("*.nc")),
         True),
        ("MD-1p5",
         sorted(Path(os.path.join(paths.AIMIP_RAW_DIR, "MD-1p5/hus"))
                .rglob("*.nc")),
         True),
    ]

    for model_key, files, plev_pa in model_configs:
        if not files:
            print(f"{model_key}: no files found")
            continue
        process_aimip_model(model_key, files, plev_pa=plev_pa)

    # ACE2-ERA5 fixed CO2 large ensemble
    process_ace2_fixed_hus()

    # NeuralGCM: regular Gaussian grid, 5 members, dims (time, plev, lon, lat)
    process_neuralgcm()

    # cBottle-1-3: gr files on 180x360 regular grid (lon -180 to 180)
    process_cbottle()

    # CMIP6 AMIP multi-model ensemble
    process_amip_ensemble()

    # CMIP6 AMIP-piForcing (SST-only forcing)
    process_amip_piforcing()

    print("\nDone. Outputs in:")
    print(f"  {OUT_DIR}")


if __name__ == "__main__":
    main()
