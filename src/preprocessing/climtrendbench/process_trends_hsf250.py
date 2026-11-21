"""
Process horizontal streamfunction (hsf) trends for core products and AIMIP datasets.

This script:
1. loads ua and va,
2. extracts DJF/JJA means,
3. computes horizontal streamfunction at all available vertical levels using windspharm,
4. saves trend + climatology files and individual-member trend files in data/main_trends.
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import os
import glob
import gc
import traceback
import numpy as np
import xarray as xr
from windspharm.xarray import VectorWind

from utils.aimip_utils import (
    detect_lat_dim,
    detect_lon_dim,
    detect_lev_dim,
    detect_var_name,
    get_season,
    compute_trend,
    is_unstructured_grid,
    regrid_to_latlon,
)
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

xr.set_options(file_cache_maxsize=4)

try:
    import healpix as hp
    import easygems.remap as egr
    import easygems.healpix as egh
    HEALPIX_AVAILABLE = True
except ImportError:
    HEALPIX_AVAILABLE = False
    print("Warning: healpix/easygems not available, cBottle remapping will be skipped")


def _save_trend_and_clim(out_path, trend_ds, climatology_da):
    if os.path.exists(out_path):
        print(f"  Skip (exists): {os.path.basename(out_path)}")
        return False
    out = trend_ds.copy()
    out["climatology"] = climatology_da
    out.to_netcdf(out_path)
    _close_xarray_obj(out)
    return True


def _save_itrend(out_path, trend_ds):
    if os.path.exists(out_path):
        print(f"  Skip (exists): {os.path.basename(out_path)}")
        return False
    trend_ds.to_netcdf(out_path)
    return True


def _close_xarray_obj(obj):
    if obj is None:
        return
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _find_coord_like(ds, names):
    for name in names:
        if name in ds.coords:
            return ds[name]
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None


def _remap_healpix_to_latlon(ds, var_name=None):
    """
    Remap HEALPix data to a regular 1x1 lat/lon grid.
    Supports data with optional time and member_id dimensions.

    Mirrors the surface-processing workflow: detect a usable variable,
    remap time/member combinations explicitly, and fall back to native
    HEALPix pixel centers when source lon/lat coordinates are absent.
    """
    if not HEALPIX_AVAILABLE:
        print("  Cannot remap HEALPix data: easygems not installed")
        return None

    try:
        if var_name is None or var_name not in ds.data_vars:
            for candidate in ["slope", "polyfit_coefficients", "hsf", "ua", "va", "u", "v", "var"]:
                if candidate in ds.data_vars:
                    var_name = candidate
                    break
            else:
                var_name = list(ds.data_vars)[0] if ds.data_vars else None
        if var_name is None:
            print("  No variable found to remap")
            return None

        data = ds[var_name]
        if var_name == "polyfit_coefficients" and "degree" in data.dims:
            data = data.sel(degree=1, drop=True)

        target_lon = np.arange(-180, 180, 1.0)
        target_lat = np.arange(-89.5, 90.0, 1.0)
        lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)

        src_lon = _find_coord_like(ds, ["longitude", "lon", "clon", "x"])
        src_lat = _find_coord_like(ds, ["latitude", "lat", "clat", "y"])
        if src_lon is None or src_lat is None:
            spatial_dims = [d for d in data.dims if d not in ("time", "member_id", "plev", "lev", "level")]
            if len(spatial_dims) == 1:
                spatial_size = data.sizes[spatial_dims[0]]
                try:
                    nside = hp.npix2nside(spatial_size)
                    src_lon_vals, src_lat_vals = hp.pix2ang(
                        nside=nside,
                        ipix=np.arange(spatial_size),
                        lonlat=True,
                        nest=True,
                    )
                    src_lon = xr.DataArray(src_lon_vals, dims=[spatial_dims[0]])
                    src_lat = xr.DataArray(src_lat_vals, dims=[spatial_dims[0]])
                    print(f"  Using inferred HEALPix pixel centers for remap ({spatial_dims[0]}={spatial_size})")
                except Exception:
                    print("  Could not find source lon/lat for HEALPix remap")
                    print(f"    Available dims: {list(data.dims)}")
                    print(f"    Available coords: {list(ds.coords)}")
                    print(f"    Available data_vars: {list(ds.data_vars)}")
                    return None
            else:
                print("  Could not find source lon/lat for HEALPix remap")
                print(f"    Available dims: {list(data.dims)}")
                print(f"    Available coords: {list(ds.coords)}")
                print(f"    Available data_vars: {list(ds.data_vars)}")
                return None

        # Ensure we have 1D arrays
        if src_lon.ndim > 1:
            src_lon = src_lon.values.ravel()
        else:
            src_lon = src_lon.values
        if src_lat.ndim > 1:
            src_lat = src_lat.values.ravel()
        else:
            src_lat = src_lat.values

        weights = egr.compute_weights_delaunay(
            points=(src_lon, src_lat),
            xi=(lon_grid.ravel(), lat_grid.ravel()),
        )

        has_time = "time" in data.dims
        has_member = "member_id" in data.dims

        if has_time and has_member:
            times = data["time"].values
            members = data["member_id"].values
            remapped_t = []
            for t in times:
                remapped_m = []
                for m in members:
                    sl = data.sel(time=t, member_id=m)
                    r = egr.apply_weights(sl, **weights)
                    remapped_m.append(np.asarray(r).reshape(lat_grid.shape))
                remapped_t.append(np.stack(remapped_m, axis=0))
            arr = np.stack(remapped_t, axis=0)
            remapped_da = xr.DataArray(
                arr,
                coords={"time": times, "member_id": members, "lat": target_lat, "lon": target_lon},
                dims=["time", "member_id", "lat", "lon"],
            )
        elif has_member:
            members = data["member_id"].values
            remapped_m = []
            for m in members:
                sl = data.sel(member_id=m)
                r = egr.apply_weights(sl, **weights)
                remapped_m.append(np.asarray(r).reshape(lat_grid.shape))
            arr = np.stack(remapped_m, axis=0)
            remapped_da = xr.DataArray(
                arr,
                coords={"member_id": members, "lat": target_lat, "lon": target_lon},
                dims=["member_id", "lat", "lon"],
            )
        elif has_time:
            times = data["time"].values
            remapped_t = []
            for t in times:
                sl = data.sel(time=t)
                r = egr.apply_weights(sl, **weights)
                remapped_t.append(np.asarray(r).reshape(lat_grid.shape))
            arr = np.stack(remapped_t, axis=0)
            remapped_da = xr.DataArray(
                arr,
                coords={"time": times, "lat": target_lat, "lon": target_lon},
                dims=["time", "lat", "lon"],
            )
        else:
            r = egr.apply_weights(data, **weights)
            arr = np.asarray(r).reshape(lat_grid.shape)
            remapped_da = xr.DataArray(
                arr,
                coords={"lat": target_lat, "lon": target_lon},
                dims=["lat", "lon"],
            )

        return xr.Dataset({var_name: remapped_da})
    except Exception as exc:
        print(f"  HEALPix remap failed: {exc}")
        traceback.print_exc()
        return None


def _maybe_remap_healpix_da(da, var_name=None):
    """Remap HEALPix-like DataArray to lat/lon when unstructured dims are present."""
    if not any(d in da.dims for d in ["i", "cell", "ncol", "pix", "face"]):
        return da

    target_name = var_name or da.name or "var"
    ds_remapped = _remap_healpix_to_latlon(da.to_dataset(name=target_name), var_name=target_name)
    if ds_remapped is None or target_name not in ds_remapped.data_vars:
        raise ValueError(f"Could not remap HEALPix data for variable {target_name}")
    return ds_remapped[target_name]


def _normalize_latlon_dims(da):
    """Detect non-standard lat/lon dim names and rename to 'lat'/'lon' for windspharm."""
    lat_dim = detect_lat_dim(da)
    lon_dim = detect_lon_dim(da)
    if lat_dim is None or lon_dim is None:
        raise ValueError(
            f"Could not detect lat/lon dimensions. "
            f"Available dims: {list(da.dims)}. "
            f"Available coords: {list(da.coords)}."
        )
    rename_map = {}
    if lat_dim != "lat":
        rename_map[lat_dim] = "lat"
    if lon_dim != "lon":
        rename_map[lon_dim] = "lon"
    if rename_map:
        da = da.rename(rename_map)
    return da, lat_dim, lon_dim


def _standardize_latlon_order(da):
    """Rename to standard lat/lon, order lat N->S, wrap longitudes to [-180,180]."""
    da, orig_lat, orig_lon = _normalize_latlon_dims(da)

    # windspharm expects latitude ordered north->south
    da = da.sortby("lat", ascending=False)
    if float(da["lon"].max()) > 180:
        da = da.assign_coords(lon=(((da["lon"] + 180) % 360) - 180)).sortby("lon")

    return da, orig_lat, orig_lon


def _compute_hsf(ua_da, va_da):
    lat_dim = detect_lat_dim(ua_da)
    lon_dim = detect_lon_dim(ua_da)

    if lat_dim is None or lon_dim is None:
        raise ValueError(
            f"Could not detect lat/lon dimensions in data. "
            f"Available dims: {list(ua_da.dims)}. "
            f"Available coords: {list(ua_da.coords)}. "
            f"Data may need remapping from unstructured/HEALPix grid."
        )

    ua, orig_lat_ua, orig_lon_ua = _standardize_latlon_order(ua_da)
    va, _, _ = _standardize_latlon_order(va_da)

    ua, va = xr.align(ua, va, join="inner")

    dim_order = [d for d in ua.dims if d not in ("lat", "lon")] + ["lat", "lon"]
    wind = VectorWind(ua.transpose(*dim_order), va.transpose(*dim_order))
    #hsf = wind.streamfunction()
    hsf = wind.velocitypotential()

    # Restore original lat/lon names if they were renamed
    restore_map = {}
    if orig_lat_ua != "lat":
        restore_map["lat"] = orig_lat_ua
    if orig_lon_ua != "lon":
        restore_map["lon"] = orig_lon_ua
    if restore_map:
        hsf = hsf.rename(restore_map)

    hsf.name = "hsf"
    hsf.attrs["long_name"] = "Horizontal streamfunction"
    hsf.attrs["units"] = "m2 s-1"
    return hsf


def extract_seasonal_data(da, season="DJF"):
    try:
        if season == "ANNUAL":
            annual_mean = da.groupby("time.year").mean("time")
            return annual_mean.rename({"year": "time"})
        return get_season(da, season=season)
    except Exception:
        if season == "DJF":
            seasonal_data = da.where(da.time.dt.month.isin([12, 1, 2]), drop=True)
        elif season == "JJA":
            seasonal_data = da.where(da.time.dt.month.isin([6, 7, 8]), drop=True)
        else:
            raise ValueError(f"Season {season} not supported")

        seasonal_mean = seasonal_data.groupby("time.year").mean("time")
        seasonal_mean = seasonal_mean.rename({"year": "time"})
        return seasonal_mean


def load_aimip_datasets(variable):
    files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"*/{variable}/Amon/*.nc*")))
    try:
        files = [f for f in files if '_gr_' in f]
    except Exception:
        pass
    if not files:
        return {}, []

    source_ids = []
    grids = {}
    for fpath in files:
        parts = os.path.normpath(fpath).split(os.sep)
        try:
            data_idx = parts.index("data")
            source_id = parts[data_idx + 1]
        except Exception:
            continue
        if source_id not in source_ids:
            source_ids.append(source_id)
        # Grid labels are often encoded in filenames, but may be absent/non-standard.
        # Keep this as best-effort metadata and do not depend on it for discovery.
        stem_parts = os.path.basename(fpath).split("_")
        if len(stem_parts) >= 2:
            grid = stem_parts[-2].split(".")[0]
            grids.setdefault(source_id, set()).add(grid)
        else:
            grids.setdefault(source_id, set()).add("unknown")

    source_ids = sorted(source_ids)
    grids = {k: sorted(v) for k, v in grids.items()}
    return grids, source_ids


def _concat_preserving_member(files):
    """Concatenate AIMIP files along member_id.

    Files that already carry a member_id dimension are kept as-is.
    Files without member_id are treated as individual members and expanded
    with an integer member_id (1-based, in file-sorted order).
    All datasets are then concatenated along member_id.
    """
    datasets = []
    next_id = 1
    for path in files:
        ds = None
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            if "member_id" in ds.dims:
                datasets.append(ds)
                next_id += ds.sizes["member_id"]
            else:
                datasets.append(ds.expand_dims(member_id=[next_id]))
                next_id += 1
        except Exception as exc:
            print(f"    Warning: could not load {path}: {exc}")
            _close_xarray_obj(ds)

    if not datasets:
        return None

    if len(datasets) == 1:
        return datasets[0]

    try:
        return xr.concat(
            datasets,
            dim="member_id",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            combine_attrs="override",
        )
    except Exception as exc:
        print(f"    Warning: member_id concat failed: {exc}")
        for ds in datasets:
            _close_xarray_obj(ds)
        return None


def load_single_aimip_dataset(source_id, variable, grid=None):
    base_dir = os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon")
    files = sorted(glob.glob(os.path.join(base_dir, "*.nc*")))

    # Optional grid filter retained, but independent of strict naming templates.
    if grid is not None:
        filtered = []
        token = str(grid).lower()
        for fpath in files:
            name = os.path.basename(fpath).lower()
            if f"_{token}_" in name or f"_{token}." in name or name.endswith(f"_{token}"):
                filtered.append(fpath)
        if filtered:
            files = filtered
    files = unique_member_files(files, context=f"{source_id}/{variable}")  # 2026-10-09 dedup guard

    if not files:
        return None
    return _concat_preserving_member(files)


def _compute_hsf_member_field(ua_da, va_da):
    ua_da, va_da = xr.align(ua_da, va_da, join="inner")

    if "member_id" in ua_da.dims and "member_id" in va_da.dims:
        hsf_members = []
        members = ua_da["member_id"].values
        for member in members:
            ua_member = ua_da.sel(member_id=member, drop=True)
            va_member = va_da.sel(member_id=member, drop=True)
            hsf_members.append(_compute_hsf(ua_member, va_member))
        hsf = xr.concat(hsf_members, dim="member_id").assign_coords(member_id=members)
    else:
        hsf = _compute_hsf(ua_da, va_da)

    return hsf


def _load_core_ua_va(season, data_dir, time_slice):
    if season in {"DJF", "ANNUAL"}:
        ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
        ua_amip = xr.open_dataset(os.path.join(data_dir, "ua_amip.nc"), engine="netcdf4", chunks={"time": 120})["ua"].sel(time=time_slice)
        ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
        ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

        va_era5 = xr.open_dataset(os.path.join(data_dir, "va_era5.nc"), engine="netcdf4", chunks={"time": 120})["v"].sel(time=time_slice)
        va_amip = xr.open_dataset(os.path.join(data_dir, "va_amip.nc"), engine="netcdf4", chunks={"time": 120})["va"].sel(time=time_slice)
        va_ace2 = xr.open_dataset(os.path.join(data_dir, "va_ace2.nc"), engine="netcdf4", chunks={"time": 120})["V"].sel(time=time_slice)
        va_ngcm = xr.open_dataset(os.path.join(data_dir, "va_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["v_component_of_wind"].sel(time=time_slice)
    elif season == "JJA":
        ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
        ua_amip = xr.open_dataset(os.path.join(data_dir, "ua_amip_jja.nc"), engine="netcdf4", chunks={"time": 120})["ua"].sel(time=time_slice)
        ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
        ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

        va_era5 = xr.open_dataset(os.path.join(data_dir, "va_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["v"].sel(time=time_slice)
        va_amip = xr.open_dataset(os.path.join(data_dir, "va_amip_jja.nc"), engine="netcdf4", chunks={"time": 120})["va"].sel(time=time_slice)
        va_ace2 = xr.open_dataset(os.path.join(data_dir, "va_ace2.jja.nc"), engine="netcdf4", chunks={"time": 120})["V"].sel(time=time_slice)
        va_ngcm = xr.open_dataset(os.path.join(data_dir, "va_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["v_component_of_wind"].sel(time=time_slice)
    else:
        raise ValueError(f"Unsupported season: {season}")

    return {
        "era5": (ua_era5, va_era5),
        "amip": (ua_amip, va_amip),
        "ace2": (ua_ace2, va_ace2),
        "ngcm": (ua_ngcm, va_ngcm),
    }


def _load_aimip_pair(source_id):
    grid = "gr" if source_id == "ACE2-ERA5" else None
    ua_ds = load_single_aimip_dataset(source_id, "ua", grid=grid)
    va_ds = load_single_aimip_dataset(source_id, "va", grid=grid)
    if ua_ds is None or va_ds is None:
        _close_xarray_obj(ua_ds)
        _close_xarray_obj(va_ds)
        return None, None

    ua_var = detect_var_name(ua_ds, ["ua", "u", "eastward_wind"]) or list(ua_ds.data_vars)[0]
    va_var = detect_var_name(va_ds, ["va", "v", "northward_wind"]) or list(va_ds.data_vars)[0]
    ua = ua_ds[ua_var]
    va = va_ds[va_var]
    return ua, va


def common_aimip_source_ids(var_list):
    if not var_list:
        return []
    id_sets = []
    for var_name in var_list:
        _, ids = load_aimip_datasets(var_name)
        id_sets.append(set(ids))
    return sorted(set.intersection(*id_sets))


# =============================================================================
# USER CONFIG
# =============================================================================
OUTPUT_DIR = None
YRSTART = 1981
YREND = 2014
SEASONS = ["ANNUAL", "JJA", "DJF"]

PROCESS_CORE = True
CORE_SOURCES = ["era5", "amip", "ace2", "ngcm"]

PROCESS_AIMIP = True
AIMIP_MODELS = None
INCLUDE_ERA5_AIMIP = True


def build_processing_config(base_dir):
    out_dir = OUTPUT_DIR or os.path.join(base_dir, "data", "main_trends")
    seasons = list(SEASONS) if SEASONS is not None else ["ANNUAL", "JJA", "DJF"]
    core_sources = list(CORE_SOURCES) if CORE_SOURCES is not None else ["era5", "amip", "ace2", "ngcm"]
    aimip_models = set(AIMIP_MODELS) if AIMIP_MODELS is not None else None

    if not seasons:
        raise ValueError("SEASONS must be non-empty")

    return {
        "out_dir": out_dir,
        "yrstart": int(YRSTART),
        "yrend": int(YREND),
        "seasons": seasons,
        "process_core": bool(PROCESS_CORE),
        "core_sources": core_sources,
        "process_aimip": bool(PROCESS_AIMIP),
        "aimip_models": aimip_models,
        "include_era5_aimip": bool(INCLUDE_ERA5_AIMIP),
    }


def _maybe_regrid_if_unstructured(da, source_id=None):
    remap_sources = {"cbottle", "cbottle-1-3", "dlesym"}
    source_key = str(source_id).lower() if source_id is not None else ""
    should_remap = source_key in remap_sources

    if isinstance(da, xr.DataArray):
        ds = da.to_dataset(name="var")
    else:
        ds = da

    if should_remap:
        try:
            return _maybe_remap_healpix_da(da, var_name=getattr(da, "name", None))
        except Exception as exc:
            print(f"  {source_id}: HEALPix remap path failed ({exc})")

        # Check if data already has proper lat/lon dimensions
        has_latlon_dims = (detect_lat_dim(ds) is not None) and (detect_lon_dim(ds) is not None)
        
        if has_latlon_dims:
            # Already in lat/lon format, no remapping needed
            return da
        
        # Detect HEALPix-like grids by dimension names
        healpix_like = any(tok in d.lower() for d in ds.dims for tok in ["i", "cell", "ncol", "pix", "face"])
        
        # If we have HEALPix-like dims or it's an unstructured grid, try remapping
        if healpix_like or is_unstructured_grid(ds):
            print(f"  {source_id}: Attempting HEALPix/unstructured remap...")
            
            # Try dedicated HEALPix remap first
            ds_hp = _remap_healpix_to_latlon(ds, var_name="var")
            if ds_hp is not None and "var" in ds_hp.data_vars:
                print(f"  {source_id}: Successfully remapped to lat/lon")
                return ds_hp["var"]
            
            # # Fallback: try generic unstructured grid remap
            # try:
            #     ds_rg = regrid_to_latlon(ds, dlat=1.0, dlon=1.0)
            #     if "var" in ds_rg.data_vars:
            #         print(f"  {source_id}: Remapped via regrid_to_latlon")
            #         return ds_rg["var"]
            # except Exception as exc:
            #     print(f"  {source_id}: regrid_to_latlon also failed ({exc})")
            
            # As last resort, check if any coordinate arrays can serve as lat/lon
            print(f"  {source_id}: Warning - could not remap HEALPix grid, trying raw data")

    return da


def main():
    cfg = build_processing_config(paths.CTB_DIR)

    base_dir = paths.CTB_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, os.path.join(paths.PROCESS_AI_DIR, "data")))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    yrstart = cfg["yrstart"]
    yrend = cfg["yrend"]
    seasons = cfg["seasons"]
    core_sources = cfg["core_sources"]
    time_slice = slice(yrstart, yrend)

    print("=" * 70)
    print("process_trends_hsf250: horizontal streamfunction trend/climatology")
    print(f"  Input (core):   {data_dir}")
    print(f"  Output:         {out_dir}")
    print(f"  Year range:     {yrstart}-{yrend}")
    print(f"  Seasons:        {seasons}")
    print(f"  Process core:   {cfg['process_core']}")
    if cfg["process_core"]:
        print(f"  Core sources:   {core_sources}")
    print(f"  Process AIMIP:  {cfg['process_aimip']}")
    if cfg["process_aimip"]:
        mstr = sorted(cfg["aimip_models"]) if cfg["aimip_models"] is not None else "(all common)"
        print(f"  AIMIP models:   {mstr}")
        print(f"  Include ERA5:   {cfg['include_era5_aimip']}")
    print("=" * 70)

    if cfg["process_core"]:
        for season in seasons:
            season_suffix = season.lower()
            print("\n" + "=" * 70)
            print(f"Processing core datasets for {season}")
            print("=" * 70)

            core_data = _load_core_ua_va(season, data_dir, time_slice)
            output_files = {
                "hsf_era5": os.path.join(out_dir, f"hsf_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                "hsf_amip": os.path.join(out_dir, f"hsf_amip_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                "hsf_ace2": os.path.join(out_dir, f"hsf_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                "hsf_ngcm": os.path.join(out_dir, f"hsf_ngcm_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            }
            itrend_output_files = {
                "itrend_hsf_amip": os.path.join(out_dir, f"hsf_amip_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
                "itrend_hsf_ace2": os.path.join(out_dir, f"hsf_ace2_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
                "itrend_hsf_ngcm": os.path.join(out_dir, f"hsf_ngcm_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
            }

            hsf_fields = {}
            for source_id in core_sources:
                try:
                    ua, va = core_data[source_id]
                    ua = _maybe_regrid_if_unstructured(ua, source_id=source_id)
                    va = _maybe_regrid_if_unstructured(va, source_id=source_id)
                    if season == "ANNUAL":
                        ua = extract_seasonal_data(ua, season=season)
                        va = extract_seasonal_data(va, season=season)
                    hsf_fields[source_id] = _compute_hsf_member_field(ua, va)
                except Exception as exc:
                    print(f"  {source_id}: failed ({exc})")
                    hsf_fields[source_id] = None

            print(f"Computing {season} trends...")
            for source_id in core_sources:
                key = f"hsf_{source_id}"
                field = hsf_fields.get(source_id)
                if field is None:
                    continue
                out_file = output_files[key]
                if os.path.exists(out_file):
                    print(f"  {key}: Already exists, skipping...")
                    continue

                trend = None
                clim = None
                try:
                    field_mean = field.mean("member_id") if "member_id" in field.dims else field
                    trend = compute_trend(field_mean, time_dim="time")
                    clim = field_mean.mean("time")
                    _save_trend_and_clim(out_file, trend, clim)
                finally:
                    _close_xarray_obj(trend)
                    _close_xarray_obj(clim)

            print(f"Computing {season} individual member trends...")
            for source_id in ["amip", "ace2", "ngcm"]:
                field = hsf_fields.get(source_id)
                if field is None or "member_id" not in field.dims:
                    continue

                it_key = f"itrend_hsf_{source_id}"
                out_file = itrend_output_files[it_key]
                if os.path.exists(out_file):
                    print(f"  {it_key}: Already exists, skipping...")
                    continue

                itrend = None
                try:
                    itrend = compute_trend(field, time_dim="time")
                    _save_itrend(out_file, itrend)
                finally:
                    _close_xarray_obj(itrend)

            for source_id in core_sources:
                _close_xarray_obj(hsf_fields.get(source_id))
            hsf_fields = None
            gc.collect()

    if cfg["process_aimip"]:
        print("\n" + "=" * 70)
        print("Processing AIMIP datasets")
        print("=" * 70)

        aimip_ids = common_aimip_source_ids(["ua", "va"])
        if cfg["aimip_models"] is not None:
            aimip_ids = [m for m in aimip_ids if m in cfg["aimip_models"]]

        if cfg["include_era5_aimip"] and "ERA5" not in aimip_ids:
            _, ua_ids = load_aimip_datasets("ua")
            _, va_ids = load_aimip_datasets("va")
            if "ERA5" in set(ua_ids) and "ERA5" in set(va_ids):
                aimip_ids.append("ERA5")
                aimip_ids = sorted(set(aimip_ids))

        print(f"Found {len(aimip_ids)} AIMIP models with ua/va: {aimip_ids}")

        for season in seasons:
            season_suffix = season.lower()
            print(f"\n--- AIMIP {season} ---")

            for source_id in aimip_ids:
                out_file = os.path.join(out_dir, f"hsf_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc")
                if os.path.exists(out_file):
                    print(f"  {source_id}: skip existing")
                    continue

                ua = va = hsf = trend = clim = None
                try:
                    ua, va = _load_aimip_pair(source_id)
                    if ua is None or va is None:
                        print(f"  {source_id}: missing ua/va")
                        continue

                    ua = _maybe_regrid_if_unstructured(ua, source_id=source_id)
                    va = _maybe_regrid_if_unstructured(va, source_id=source_id)

                    ua = extract_seasonal_data(ua, season=season).sel(time=slice(yrstart, yrend))
                    va = extract_seasonal_data(va, season=season).sel(time=slice(yrstart, yrend))

                    hsf = _compute_hsf_member_field(ua, va)
                    hsf_mean = hsf.mean("member_id") if "member_id" in hsf.dims else hsf
                    trend = compute_trend(hsf_mean, time_dim="time")
                    clim = hsf_mean.mean("time")
                    _save_trend_and_clim(out_file, trend, clim)
                    print(f"  {source_id}: saved")
                except ValueError as exc:
                    if "Could not detect lat/lon dimensions" in str(exc):
                        print(f"  {source_id}: failed - {exc}")
                    else:
                        print(f"  {source_id}: failed ({exc})")
                except Exception as exc:
                    print(f"  {source_id}: failed ({exc})")
                finally:
                    _close_xarray_obj(clim)
                    _close_xarray_obj(trend)
                    _close_xarray_obj(hsf)
                    _close_xarray_obj(ua)
                    _close_xarray_obj(va)
                    gc.collect()

    print("\nDone: hsf trend/climatology processing complete.")


if __name__ == "__main__":
    main()
