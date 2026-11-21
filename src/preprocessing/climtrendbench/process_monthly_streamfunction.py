"""
Compute and save monthly horizontal streamfunction from u and v components.

This script:
1. Loads monthly ua and va for each dataset (baselines + AIMIP models)
2. Detects and normalizes lat/lon coordinates
3. Computes streamfunction using windspharm.VectorWind
4. Saves monthly streamfunction output for each dataset
5. Uses memory-safe chunking and early cleanup patterns

Key optimizations:
- Stream processing: no ensemble averaging before computation
- Lazy xarray with explicit chunking
- Per-member/dataset files, no large intermediate arrays
- Early file handle closure and garbage collection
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
import numpy as np
import xarray as xr
from windspharm.xarray import VectorWind

from utils.aimip_utils import (
    detect_lat_dim,
    detect_lon_dim,
    detect_var_name,
    is_unstructured_grid,
    regrid_to_latlon,
)
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

# Keep xarray's file cache small to avoid accumulation of open file handles/memory.
xr.set_options(file_cache_maxsize=4)

# =============================================================================
# USER CONFIG — edit here only
# =============================================================================
OUTPUT_DIR = (
    os.path.join(paths.CTB_DIR, "data/monthly_streamfunction")
)

# Baselines to process: va_* products (u and v wind pairs)
BASELINE_KEYS = ["va_ngcm", "va_era5", "ua_amip_piforcing", "va_ace2_37", "va_ace2_fixed", "va_amip"]

# AIMIP models to process (set to None for all)
PROCESS_AIMIP = True
AIMIP_KEYS = ["va_aimip"]
AIMIP_MODELS = {'ACE2-ERA5','NeuralGCM','NeuralGCM-HRD','ArchesWeather','ArchesWeatherGen','MD-1p5', 'cBottle-1-3'}

# Time period
PRESSURE_LEVEL = 250  # hPa level
YEAR_START = 1981
YEAR_END = 2014


def _close_xarray_obj(obj):
    """Best-effort close for xarray-backed objects to release file handles/memory."""
    if obj is None:
        return
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _extract_ace2_full_member_id(path):
    """Extract member ID from ACE2 filename (e.g., 'ua.0001.nc' -> '0001')."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split(".")
    if len(parts) >= 2:
        return parts[1]
    return stem


def _ensure_member_id_dim(da, member_value):
    """Add member_id only when missing; preserve existing member_id dimensions."""
    if "member_id" in da.dims:
        return da
    return da.expand_dims(member_id=[member_value])


def _resolve_pressure_selection_value(arr, plev_name, target_hpa):
    """Return the selection value matching the coordinate units for a target pressure in hPa."""
    coord = arr[plev_name]

    units = str(coord.attrs.get("units", "")).strip().lower()
    if units in {"pa", "pascal", "pascals"}:
        return float(target_hpa) * 100.0
    if units in {"hpa", "hectopascal", "hectopascals", "mbar", "mb"}:
        return float(target_hpa)

    try:
        coord_max = float(np.nanmax(np.asarray(coord.values, dtype=float)))
    except Exception:
        coord_max = np.nan

    if np.isfinite(coord_max) and coord_max >= 10000:
        return float(target_hpa) * 100.0
    return float(target_hpa)


def _prepare_monthly_data(da, yrstart=1981, yrend=2014, plev=None):
    """Prepare monthly data: select pressure level, handle time coordinates, subset period."""
    arr = da
    # Select pressure level if specified
    if plev is not None:
        for plev_name in ["lev_p", "lev", "level", "plev", "pressure_level", "pressure"]:
            if plev_name in arr.dims or plev_name in arr.coords:
                try:
                    selection_value = _resolve_pressure_selection_value(arr, plev_name, plev)
                    arr = arr.sel({plev_name: selection_value}, method="nearest")
                    break
                except Exception:
                    pass
    
    # Handle sample/member_id naming
    if "sample" in arr.dims and "member_id" not in arr.dims:
        if arr.sizes["sample"] == 1:
            arr = arr.isel(sample=0, drop=True)
        else:
            arr = arr.rename({"sample": "member_id"})
    
    # Handle time coordinate variants
    if "valid_time" in arr.coords:
        valid_time = arr["valid_time"]
        if "sample" in valid_time.dims:
            valid_time = valid_time.isel(sample=0, drop=True)
        if "member_id" in valid_time.dims:
            valid_time = valid_time.isel(member_id=0, drop=True)
        arr = arr.assign_coords(time=valid_time)
    elif "time" not in arr.coords:
        raise ValueError("Monthly data needs either valid_time or time coordinate")
    
    # Normalize time values to datetime64
    try:
        time_values = np.asarray(arr["time"].values)
        if time_values.size > 0 and not np.issubdtype(time_values.dtype, np.datetime64):
            normalized_time = np.asarray([np.datetime64(str(t)) for t in time_values])
            arr = arr.assign_coords(time=normalized_time)
    except Exception:
        pass

    # Normalize all timestamps to month-start to avoid cross-member day-offset unions.
    try:
        if "time" in arr.coords and arr.sizes.get("time", 0) > 0:
            monthly_time = arr["time"].values.astype("datetime64[M]").astype("datetime64[ns]")
            arr = arr.assign_coords(time=monthly_time)
    except Exception:
        pass
    
    # Sort and deduplicate time
    arr = arr.sortby("time")
    if "time" in arr.dims:
        _, unique_idx = np.unique(arr["time"].values, return_index=True)
        if len(unique_idx) < arr.sizes["time"]:
            arr = arr.isel(time=np.sort(unique_idx))
    
    # Subset to time period
    if yrstart is not None or yrend is not None:
        start = None if yrstart is None else np.datetime64(f"{int(yrstart)}-01-01")
        end = None if yrend is None else np.datetime64(f"{int(yrend)}-12-31")
        arr = arr.sel(time=slice(start, end))
    
    return arr


def _require_selected_pressure_level(arr, target_hpa):
    """Ensure a single pressure level is selected before downstream computation."""
    out = arr
    for plev_name in ["lev_p", "lev", "level", "plev", "pressure_level", "pressure"]:
        if plev_name in out.dims or plev_name in out.coords:
            selection_value = _resolve_pressure_selection_value(out, plev_name, target_hpa)
            out = out.sel({plev_name: selection_value}, method="nearest", drop=True)
            break

    remaining_plev_dims = [
        dim for dim in ("lev", "level", "plev", "pressure_level", "pressure") if dim in out.dims
    ]
    if remaining_plev_dims:
        raise ValueError(
            f"Expected pressure level {target_hpa} hPa to be selected, but remaining pressure dims are {remaining_plev_dims}"
        )   
    return out


def load_ace2_full_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/"), plev=None):
    """Load ACE2 full-forcing upper-air monthly files as a member ensemble."""
    files = sorted(glob.glob(os.path.join(base_dir, variable, '*.nc')))
    members = []

    for path in files:
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120}).sel(lev_p = 250, method="nearest")
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue

            member_id = _extract_ace2_full_member_id(path)
            da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev)
            print(da)
            members.append(_ensure_member_id_dim(da, member_id))
        except Exception as exc:
            print(f"  Warning: Could not load ACE2 full-forcing file {path}: {exc}")

    if not members:
        return None

    return xr.concat(members, dim="member_id").sortby("member_id")


def load_ngcm_plev_monthly(variable, var_aliases, base_root=paths.NGCM_RAW_DIR, plev=None):
    """Load NGCM upper-air monthly files as a member ensemble."""
    var_dir_map = {
        "ua": "u_component_of_wind",
        "va": "v_component_of_wind",
        "ta": "temperature",
        "u_component_of_wind": "u_component_of_wind",
        "v_component_of_wind": "v_component_of_wind",
        "temperature": "temperature",
    }
    ngcm_var_dir = var_dir_map.get(variable)
    if ngcm_var_dir is None:
        return None

    files = sorted(glob.glob(os.path.join(base_root, ngcm_var_dir, "*.nc")))
    members = []
    for mid, path in enumerate(files, start=1):
        ds = None
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue

            da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev)
            da = da.compute()
            members.append(_ensure_member_id_dim(da, mid))
        except Exception as exc:
            print(f"  Warning: Could not load NGCM file {path}: {exc}")
        finally:
            _close_xarray_obj(ds)

    if not members:
        return None

    return xr.concat(members, dim="member_id")


def load_amip_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.CMIP6_DIR, "amip/180x360"), plev=None):
    """Load AMIP upper-air monthly files as a member ensemble."""
    files = sorted(glob.glob(os.path.join(base_dir, variable, '*.nc')))
    members = []

    for mid, path in enumerate(files, start=1):
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue
            da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev)
            members.append(_ensure_member_id_dim(da, mid))
        except Exception as exc:
            print(f"  Warning: Could not load AMIP file {path}: {exc}")

    if not members:
        return None
    return xr.concat(members, dim="member_id")


def load_amip_piforcing_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360"), plev=None):
    """Load amip-piForcing upper-air monthly files as a member ensemble.
    
    Skips members with >50% NaN coverage to avoid computation issues.
    """
    candidate_variables = [variable]
    members = []
    next_member_id = 1

    for candidate_var in candidate_variables:
        files = sorted(glob.glob(os.path.join(base_dir, candidate_var, '*.nc')))
        if not files:
            continue
        for path in files:
            try:
                ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
                var_name = detect_var_name(ds, var_aliases)
                if var_name is None:
                    print(f"  Warning: Could not detect requested variable in {path}")
                    continue
                da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev)
                
                # Check NaN coverage; skip if >50% NaN
                total_size = da.size
                nan_count = int(np.isnan(da.values).sum())
                nan_pct = 100.0 * nan_count / total_size if total_size > 0 else 0.0
                
                if nan_pct > 50.0:
                    print(f"  Warning: Skipping {os.path.basename(path)}: {nan_pct:.1f}% NaN values")
                    continue
                
                if nan_pct > 0:
                    print(f"  Note: {os.path.basename(path)} has {nan_pct:.1f}% NaN values")
                
                members.append(_ensure_member_id_dim(da, next_member_id))
                next_member_id += 1
            except Exception as exc:
                print(f"  Warning: Could not load amip-piForcing file {path}: {exc}")

    if not members:
        return None
    return xr.concat(members, dim="member_id")


def load_era5_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.AIMIP_RAW_DIR, "ERA5"), plev=None):
    """Load ERA5 upper-air monthly files as a single-member ensemble."""
    files = sorted(glob.glob(os.path.join(base_dir, variable, '*.nc')))
    members = []

    for mid, path in enumerate(files, start=1):
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue
            da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev)
            members.append(_ensure_member_id_dim(da, 1))
        except Exception as exc:
            print(f"  Warning: Could not load ERA5 file {path}: {exc}")

    if not members:
        return None
    return xr.concat(members, dim="member_id") if len(members) > 1 else members[0]


def load_single_aimip_dataset(source_id, variable, grid=None):
    """Load AIMIP model files one-per-member and concatenate along member_id.

    Each file is opened individually to avoid the memory and file-handle overhead
    of open_mfdataset.
    """
    if grid is None:
        files = sorted(glob.glob(
            os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*.nc")
        ))
    else:
        files = sorted(glob.glob(
            os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*{grid}*.nc")
        ))
    files = unique_member_files(files, context=f"{source_id}/{variable}")  # 2026-10-09 dedup guard
    if not files:
        return None

    members = []
    for mid, path in enumerate(files, start=1):
        ds = None
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, [variable])
            if var_name is None:
                print(f"    Warning: Could not detect {variable} in {path}")
                continue

            da = _prepare_monthly_data(
                ds[var_name],
                yrstart=YEAR_START,
                yrend=YEAR_END,
                plev=PRESSURE_LEVEL,
            )
            if da.sizes.get("time", 0) == 0:
                print(f"    Warning: skipping member with empty time axis: {os.path.basename(path)}")
                continue
            members.append(_ensure_member_id_dim(da, mid))
        except Exception as exc:
            print(f"    Warning: could not load member {path}: {exc}")
        finally:
            _close_xarray_obj(ds)

    if not members:
        return None

    combined = xr.concat(
        members,
        dim="member_id",
        join="inner",
        coords="minimal",
        compat="override",
        combine_attrs="override",
    )
    if combined.sizes.get("time", 0) == 0:
        print(f"    Warning: no common time across members for {source_id}")
        return None
    return combined


def load_aimip_datasets(variable):
    """Scan AIMIP data directory to find available models for a given variable."""
    files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"*/{variable}/Amon/{variable}_Amon_*nc")))
    if not files:
        return [], []
    
    source_ids = list(np.unique([f.split('_')[2] for f in files]))
    grids = {}
    for source_id in source_ids:
        grids[source_id] = list(np.unique([f.split('_')[-2].split('.')[0] for f in files if source_id in f]))
    
    return source_ids, grids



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
    """Normalize to standard lat/lon: latitude N->S, longitude [-180,180]."""
    da, orig_lat, orig_lon = _normalize_latlon_dims(da)

    # windspharm expects latitude ordered north->south
    da = da.sortby("lat", ascending=False)
    if float(da["lon"].max()) > 180:
        da = da.assign_coords(lon=(((da["lon"] + 180) % 360) - 180)).sortby("lon")

    return da, orig_lat, orig_lon


def _remap_unstructured_for_windspharm(da, field_name):
    """Remap unstructured wind fields (e.g., cBottle with dim `i`) to regular lat/lon."""
    ds = da.to_dataset(name=field_name)
    if not is_unstructured_grid(ds):
        return da

    print("    Detected unstructured grid; remapping to regular 1x1 lat/lon...")
    try:
        ds_rg = regrid_to_latlon(ds, dlat=1.0, dlon=1.0, method="bilinear")
    except Exception as exc:
        print(f"    Bilinear remap failed ({exc}); retrying nearest-neighbor...")
        ds_rg = regrid_to_latlon(ds, dlat=1.0, dlon=1.0, method="nearest_s2d")

    da_rg = ds_rg[field_name]
    chunk_map = {}
    if "member_id" in da_rg.dims:
        chunk_map["member_id"] = min(da_rg.sizes["member_id"], 8)
    if "time" in da_rg.dims:
        chunk_map["time"] = 120
    if "lat" in da_rg.dims:
        chunk_map["lat"] = min(da_rg.sizes["lat"], 180)
    if "lon" in da_rg.dims:
        chunk_map["lon"] = min(da_rg.sizes["lon"], 360)
    if chunk_map:
        da_rg = da_rg.chunk(chunk_map)

    return da_rg


def compute_streamfunction(ua_da, va_da):
    """Compute streamfunction from u and v components.
    
    Parameters
    ----------
    ua_da : xr.DataArray
        Eastward wind component
    va_da : xr.DataArray
        Northward wind component
    
    Returns
    -------
    xr.DataArray
        Horizontal streamfunction
    """
    ua_da = _remap_unstructured_for_windspharm(ua_da, "ua")
    va_da = _remap_unstructured_for_windspharm(va_da, "va")

    ua, orig_lat_ua, orig_lon_ua = _standardize_latlon_order(ua_da)
    va, _, _ = _standardize_latlon_order(va_da)

    ua, va = xr.align(ua, va, join="inner")

    if ua.sizes.get("time", 0) == 0 or va.sizes.get("time", 0) == 0:
        raise ValueError("u and v have empty time dimension after alignment")

    # windspharm does not support missing values: fill missing u/v pairs with zero.
    missing_mask = np.isnan(ua) | np.isnan(va)
    try:
        missing_fraction = float(missing_mask.mean().compute())
    except Exception:
        missing_fraction = np.nan
    if np.isfinite(missing_fraction) and missing_fraction > 0:
        print(f"    Filling missing u/v pairs: {100.0 * missing_fraction:.3f}%")
    ua = ua.where(~missing_mask, 0.0)
    va = va.where(~missing_mask, 0.0)

    dim_order = [d for d in ua.dims if d not in ("lat", "lon")] + ["lat", "lon"]
    wind = VectorWind(ua.transpose(*dim_order), va.transpose(*dim_order))
    hsf = wind.streamfunction()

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


def _compute_hsf_per_member(
    ua_files: list,
    va_files: list,
    var_aliases: dict,
    plev: float,
    get_member_id_fn=None,
    enforce_plev_selection=False,
) -> xr.DataArray | None:
    """Compute streamfunction one member at a time and concatenate results.

    Processes each (ua_path, va_path) pair independently to avoid loading the
    full ensemble into memory before the VectorWind computation.
    """
    hsf_members = []
    for mid, (ua_path, va_path) in enumerate(zip(ua_files, va_files), start=1):
        ua_ds = va_ds = hsf = None
        try:
            ua_ds = xr.open_dataset(ua_path, engine="netcdf4", chunks={"time": 120}).sel(lev_p=250, method="nearest")
            va_ds = xr.open_dataset(va_path, engine="netcdf4", chunks={"time": 120}).sel(lev_p=250, method="nearest")

            ua_var = detect_var_name(ua_ds, var_aliases["ua"])
            va_var = detect_var_name(va_ds, var_aliases["va"])

            if ua_var is None or va_var is None:
                print(f"      Warning: could not detect u/v for member {mid}, skipping")
                continue

            ua_da = _prepare_monthly_data(
                ua_ds[ua_var], yrstart=YEAR_START, yrend=YEAR_END, plev=plev
            )
            va_da = _prepare_monthly_data(
                va_ds[va_var], yrstart=YEAR_START, yrend=YEAR_END, plev=plev
            )

            if enforce_plev_selection and plev is not None:
                ua_da = _require_selected_pressure_level(ua_da, plev)
                va_da = _require_selected_pressure_level(va_da, plev)

            member_id = get_member_id_fn(ua_path) if get_member_id_fn is not None else mid
            print(f"      Member {member_id}: computing streamfunction...")
            hsf = compute_streamfunction(ua_da, va_da)
            hsf_member = _ensure_member_id_dim(hsf, member_id).compute()
            hsf_members.append(hsf_member)
        except Exception as exc:
            print(f"      Warning: member {mid} failed: {exc}")
        finally:
            _close_xarray_obj(hsf)
            _close_xarray_obj(ua_ds)
            _close_xarray_obj(va_ds)
            gc.collect()

    if not hsf_members:
        return None

    return xr.concat(
        hsf_members,
        dim="member_id",
        coords="minimal",
        compat="override",
        combine_attrs="override",
    )


def load_aimip_ua_va(source_id, base_path=paths.AIMIP_RAW_DIR):
    """Load AIMIP ua and va, preserving member_id structure."""
    ua_files = sorted(glob.glob(f"{base_path}/{source_id}/ua/Amon/*.nc"))
    va_files = sorted(glob.glob(f"{base_path}/{source_id}/va/Amon/*.nc"))
    
    try:
        ua_files = [f for f in ua_files if '_gr_' in f]
        va_files = [f for f in va_files if '_gr_' in f]
    except Exception:
        pass

    if not ua_files or not va_files:
        return None, None
    
    ua_members = []
    va_members = []
    
    for mid, (ua_path, va_path) in enumerate(zip(ua_files, va_files), start=1):
        try:
            ua_ds = xr.open_dataset(ua_path, engine="netcdf4", chunks={"time": 120})
            va_ds = xr.open_dataset(va_path, engine="netcdf4", chunks={"time": 120})
            
            ua_var = detect_var_name(ua_ds, ["ua", "u", "u_component_of_wind", "U"])
            va_var = detect_var_name(va_ds, ["va", "v", "v_component_of_wind", "V"])
            
            if ua_var is None or va_var is None:
                print(f"    Warning: could not detect u/v in {source_id} member {mid}")
                continue
            
            ua_da = ua_ds[ua_var]
            va_da = va_ds[va_var]
            
            # Add member_id if not present
            if "member_id" not in ua_da.dims:
                ua_da = ua_da.expand_dims(member_id=[mid])
                va_da = va_da.expand_dims(member_id=[mid])
            
            ua_members.append(ua_da)
            va_members.append(va_da)
            
            _close_xarray_obj(ua_ds)
            _close_xarray_obj(va_ds)
        except Exception as exc:
            print(f"    Warning: could not load AIMIP member {mid}: {exc}")
    
    if not ua_members or not va_members:
        return None, None
    
    ua = xr.concat(ua_members, dim="member_id", coords="minimal", 
                   compat="override", combine_attrs="override")
    va = xr.concat(va_members, dim="member_id", coords="minimal",
                   compat="override", combine_attrs="override")
    
    return ua, va


def save_monthly_hsf(out_path, hsf_da):
    """Save monthly streamfunction to NetCDF."""
    if os.path.exists(out_path):
        print(f"  Skip (exists): {os.path.basename(out_path)}")
        return False
    
    out_ds = hsf_da.to_dataset(name="hsf")
    print(f"  Writing: {out_path}")
    out_ds.to_netcdf(out_path)
    _close_xarray_obj(out_ds)
    return True


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 70)
    print("process_monthly_streamfunction: monthly HSF from u,v")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Baselines: {', '.join(BASELINE_KEYS)}")
    print(f"  AIMIP: {'yes' if PROCESS_AIMIP else 'no'}")
    print("=" * 70)
    
    var_aliases = {
        "ua": ["ua", "u", "u_component_of_wind", "U"],
        "va": ["va", "v", "v_component_of_wind", "V"],
    }
    
    yrstart = YEAR_START
    yrend = YEAR_END
    
    # Process baselines
    print("\n--- BASELINE DATASETS ---")
    baseline_products = {
        "va_ngcm": ("ngcm", "va"),
        "va_era5": ("era5", "va"),
        "va_ace2_37": ("ace2_37", "va"),
        "va_ace2_fixed": ("ace2_fixed", "va"),
        "va_amip": ("amip", "va"),
        "ua_amip_piforcing": ("amip_piforcing", "ua"),
    }
    
    for key in BASELINE_KEYS:
        if key not in baseline_products:
            print(f"\n  {key}: skipped (unknown dataset)")
            continue
        
        dataset_id, var = baseline_products[key]
        out_file = os.path.join(OUTPUT_DIR, f"hsf_{key}_monthly_{yrstart}_{yrend}.nc")
        print(f"\n  {key}")
        if os.path.exists(out_file):
            print(f"    Skip (exists): {os.path.basename(out_file)}")
            continue
        
        ua = None
        va = None
        
        try:
            if dataset_id in ("amip", "ace2_37", "ace2_fixed"):
                # Compute streamfunction per member to avoid loading the full ensemble at once.
                if dataset_id == "amip":
                    amip_base = os.path.join(paths.CMIP6_DIR, "amip/180x360")
                    ua_files = sorted(glob.glob(os.path.join(amip_base, "ua", "*.nc")))
                    va_files = sorted(glob.glob(os.path.join(amip_base, "va", "*.nc")))
                    print(f"    Loading AMIP per-member ({len(ua_files)} members)...")
                    get_mid_fn = None
                elif dataset_id == "ace2_fixed":
                    ace2_base = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs")
                    ua_files = sorted(glob.glob(os.path.join(ace2_base, "ua", "*.nc")))
                    va_files = sorted(glob.glob(os.path.join(ace2_base, "va", "*.nc")))
                    print(f"    Loading ACE2 fixed-CO2 per-member ({len(ua_files)} members)...")
                    get_mid_fn = _extract_ace2_full_member_id                    
                else:
                    ace2_base = os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs")
                    ua_files = sorted(glob.glob(os.path.join(ace2_base, "ua", "*.nc")))
                    va_files = sorted(glob.glob(os.path.join(ace2_base, "va", "*.nc")))
                    print(f"    Loading ACE2-37 per-member ({len(ua_files)} members)...")
                    get_mid_fn = _extract_ace2_full_member_id

                if not ua_files or not va_files:
                    print(f"    Skipped: no files found")
                    continue

                hsf = _compute_hsf_per_member(
                    ua_files, va_files, var_aliases, PRESSURE_LEVEL,
                    get_member_id_fn=get_mid_fn,
                    enforce_plev_selection=(dataset_id == "ace2_37" or dataset_id == "ace2_fixed"),
                )
                if hsf is None:
                    print(f"    Skipped: per-member compute returned nothing")
                else:
                    save_monthly_hsf(out_file, hsf)
                    _close_xarray_obj(hsf)
                gc.collect()
                continue  # skip the generic ua/va block below

            if dataset_id == "era5":
                print(f"    Loading ERA5...")
                ua = load_era5_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
                va = load_era5_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            elif dataset_id == "ngcm":
                print(f"    Loading NGCM...")
                ua = load_ngcm_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
                va = load_ngcm_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            elif dataset_id == "amip_piforcing":
                print(f"    Loading amip-piForcing...")
                ua = load_amip_piforcing_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
                va = load_amip_piforcing_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            
            if ua is not None and va is not None:
                try:
                    print(f"    Computing streamfunction...")
                    hsf = compute_streamfunction(ua, va)
                    save_monthly_hsf(out_file, hsf)
                    _close_xarray_obj(hsf)
                except Exception as exc:
                    print(f"    Error computing streamfunction: {exc}")
                finally:
                    _close_xarray_obj(ua)
                    _close_xarray_obj(va)
                    gc.collect()
            else:
                print(f"    Skipped: could not load u/v")
        except Exception as exc:
            print(f"    Error: {exc}")
            _close_xarray_obj(ua)
            _close_xarray_obj(va)
            gc.collect()
    
    # Process AIMIP models
    if PROCESS_AIMIP:
        print("\n--- AIMIP MODELS ---")
        aimip_va_ids, aimip_grids = load_aimip_datasets("va")
        
        if not aimip_va_ids:
            print("  No AIMIP va data found")
        else:
            # Filter by configured models if specified
            if AIMIP_MODELS is not None:
                aimip_va_ids = [m for m in aimip_va_ids if m in AIMIP_MODELS]
            
            for source_id in aimip_va_ids:
                out_file = os.path.join(OUTPUT_DIR, f"hsf_aimip_{source_id}_monthly_{yrstart}_{yrend}.nc")
                print(f"\n  {source_id}")
                if os.path.exists(out_file):
                    print(f"    Skip (exists): {os.path.basename(out_file)}")
                    continue
                ua = None
                va = None
                
                try:
                    print(f"    Loading AIMIP u/v...")
                    ua = load_single_aimip_dataset(source_id, "ua", grid=aimip_grids.get(source_id))
                    va = load_single_aimip_dataset(source_id, "va", grid=aimip_grids.get(source_id))
                    
                    if ua is not None and va is not None:
                        try:
                            print(f"    Computing streamfunction...")
                            hsf = compute_streamfunction(ua, va)
                            save_monthly_hsf(out_file, hsf)
                            _close_xarray_obj(hsf)
                        except Exception as exc:
                            print(f"    Error computing streamfunction: {exc}")
                        finally:
                            _close_xarray_obj(ua)
                            _close_xarray_obj(va)
                            gc.collect()
                    else:
                        print(f"    Skipped: could not load u/v")
                except Exception as exc:
                    print(f"    Error: {exc}")
                    _close_xarray_obj(ua)
                    _close_xarray_obj(va)
                    gc.collect()
    
    print("\n" + "=" * 70)
    print("All processing complete.")
    print(f"Outputs under: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
