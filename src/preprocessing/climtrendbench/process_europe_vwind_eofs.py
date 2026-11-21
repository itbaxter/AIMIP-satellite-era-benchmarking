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
import importlib
import numpy as np
import xarray as xr
from scipy.stats import linregress as _linregress
from utils.aimip_utils import (
    detect_var_name,
    get_season,
    detect_lat_dim,
    detect_lon_dim,
)
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

# Keep xarray's file cache small to avoid accumulation of open file handles/memory.
xr.set_options(file_cache_maxsize=4)

try:
    import healpix as hp
    import easygems.remap as egr
    HEALPIX_AVAILABLE = True
except ImportError:
    HEALPIX_AVAILABLE = False
    print("Warning: healpix/easygems not available; HEALPix remap disabled", flush=True)


# EOF preprocessing guideline:
# 1) Normalize time dim (year -> time)
# 2) Attempt HEALPix/unstructured remap for source datasets (e.g., cBottle)
# 3) Only then require lat/lon coordinates for EOF computation


def _linregress_safe_1d(x, y):
    """NaN-safe 1D linear regression for apply_ufunc vectorization.

    Returns NaNs for vectors that do not have enough valid points or have
    degenerate x values (all identical after masking).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    xv = x[valid]
    yv = y[valid]
    if np.unique(xv).size < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    try:
        res = _linregress(xv, yv)
        return res.slope, res.intercept, res.rvalue, res.pvalue, res.stderr
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan


def _linregress_1d(x, y):
    """Thin wrapper around scipy linregress that returns a plain tuple of 5 floats.

    apply_ufunc with vectorize=True uses np.vectorize internally; np.vectorize
    treats a namedtuple return as a single scalar output rather than 5 separate
    outputs.  Returning a plain tuple avoids that misinterpretation.
    """
    res = _linregress(x, y)
    return res.slope, res.intercept, res.rvalue, res.pvalue, res.stderr


def linregress(da_y, da_x, dim=None, safe=False):
    # Regression axis must always be time-like.
    if dim is None:
        if "time" in da_y.dims:
            dim = "time"
        elif "year" in da_y.dims:
            dim = "year"
        else:
            raise ValueError(f"No time-like regression dimension found in dims={da_y.dims}")

    if dim not in {"time", "year"}:
        raise ValueError(f"Regression dim must be 'time' or 'year'; got '{dim}'")

    # Be flexible when caller requests time but data has year (or vice versa).
    if dim not in da_y.dims:
        if dim == "time" and "year" in da_y.dims:
            dim = "year"
        elif dim == "year" and "time" in da_y.dims:
            dim = "time"
        else:
            raise ValueError(f"Regression dimension '{dim}' not found in data dims {da_y.dims}")

    # Prefer coordinate attached to da_y regression dimension; fall back to provided da_x.
    if dim in da_y.coords:
        x_values = np.asarray(da_y[dim].values)
    else:
        x_values = da_x.values if isinstance(da_x, xr.DataArray) else np.asarray(da_x)

    if x_values.ndim != 1:
        raise ValueError(f"Regression coordinate must be 1D; got shape={x_values.shape}")
    if x_values.size != da_y.sizes[dim]:
        raise ValueError(
            f"Regression axis mismatch: len(x)={x_values.size}, len({dim})={da_y.sizes[dim]}"
        )

    # Handle different coordinate types.
    try:
        if np.issubdtype(x_values.dtype, np.datetime64):
            x_numeric = (x_values - np.datetime64('1970-01-01T00:00:00', 'ns')) / np.timedelta64(1, 'D')
        else:
            try:
                x_numeric = np.array([(t - x_values[0]).days for t in x_values], dtype=float)
            except Exception:
                x_numeric = np.array(x_values, dtype=float)
    except Exception:
        x_numeric = np.arange(len(x_values), dtype=float)

    x_da = xr.DataArray(x_numeric, dims=[dim], coords={dim: da_y[dim].values})

    # Use dask-parallelized gufunc behavior so regression is applied along only the
    # core time/year dimension, regardless of whether member_id exists.
    slope, intercept, r, p, stderr = xr.apply_ufunc(
        _linregress_safe_1d if safe else _linregress_1d,
        x_da,
        da_y,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], [], [], [], []],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True},
        output_dtypes=[float, float, float, float, float],
    )

    slope.attrs["long_name"] = "slope of the linear regression"
    intercept.attrs["long_name"] = "intercept of the linear regression"
    r.attrs["long_name"] = "correlation coefficient"
    p.attrs["long_name"] = "p-value"
    stderr.attrs["long_name"] = "standard error of the estimated gradient"

    return xr.Dataset(
        dict(slope=slope, intercept=intercept, r=r, p=p, stderr=stderr)
    )


# ── member provenance ────────────────────────────────────────────────────────
def _stash_member_labels(ds):
    """Record string member_id values in attrs before they become integers.

    Derived products previously kept only an integer member_id, so the CMIP6
    variant (ripf) of each member was unrecoverable downstream -- "which of
    these are f1?" could not be answered at plot time, and the selection is a
    data-dependent subset so it cannot be reconstructed after the fact.
    """
    try:
        if "member_id" in getattr(ds, "coords", {}) and "member_labels" not in ds.attrs:
            v = ds["member_id"].values
            if getattr(v, "dtype", None) is not None and v.dtype.kind in "US":
                ds.attrs["member_labels"] = ",".join(str(x) for x in v)
    except Exception:
        pass
    return ds


def _concat_members(parts, dim="member_id"):
    """xr.concat over members, carrying member_labels through the join."""
    labels = []
    for p in parts:
        lab = p.attrs.get("member_labels")
        if lab:
            labels += [x for x in lab.split(",") if x]
        else:
            try:
                v = p[dim].values
                labels += ([str(x) for x in v] if v.ndim else [str(v)])
            except Exception:
                pass
    out = xr.concat(parts, dim=dim)
    if labels:
        out.attrs["member_labels"] = ",".join(labels)
    return out

def _normalize_member_ids(ds, expected=None):
    if "member_id" not in ds.dims:
        return ds
    ds = _stash_member_labels(ds)
    try:
        coord = ds["member_id"]
        if coord.size != ds.sizes["member_id"]:
            raise ValueError("member_id coord size mismatch")
        return ds
    except Exception:
        n_members = ds.sizes.get("member_id", 0)
        if expected is not None:
            n_members = expected
        if n_members <= 0:
            return ds
        return ds.assign_coords(member_id=np.arange(1, n_members + 1))


def _strip_nonnetcdf_attrs(ds):
    """Remove attributes with types that NetCDF cannot serialize (e.g. dict)."""
    valid_attr_types = (str, bytes, int, float, np.ndarray, np.number, list, tuple)
    for var in list(ds.data_vars) + list(ds.coords):
        obj = ds[var]
        bad_keys = [k for k, v in obj.attrs.items() if not isinstance(v, valid_attr_types)]
        if bad_keys:
            ds[var].attrs = {k: v for k, v in obj.attrs.items() if k not in bad_keys}
    bad_global = [k for k, v in ds.attrs.items() if not isinstance(v, valid_attr_types)]
    if bad_global:
        ds.attrs = {k: v for k, v in ds.attrs.items() if k not in bad_global}
    return ds


def _eof_output_paths(out_path):
    """Derive sibling output paths for EOFs/PCs and global projections."""
    base, ext = os.path.splitext(out_path)
    # Strip a trailing _eofs suffix so we can rebuild consistently
    stem = base[:-5] if base.endswith('_eofs') else base
    eofs_pcs_path = stem + '_eofs_pcs' + ext
    global_proj_path = stem + '_global_proj' + ext
    return eofs_pcs_path, global_proj_path


def eof_baseline_output_path(out_dir, key, season_suffix, yrstart, yrend):
    return os.path.join(out_dir, f"{key}_{season_suffix}_europe_vwind_eofs_{yrstart}_{yrend}.nc")


def pending_baseline_keys(baseline_keys, periods, out_dir, yrstart, yrend):
    """Keys that still have at least one period output missing.

    Reading an ensemble costs minutes of I/O per variable, so resolve which
    products are actually outstanding before deciding what to load -- otherwise a
    rerun re-reads everything only to skip every write.
    """
    pending = []
    for key in baseline_keys:
        for _label, season_suffix in periods:
            out_path = eof_baseline_output_path(out_dir, key, season_suffix, yrstart, yrend)
            eofs_pcs_path, global_proj_path = _eof_output_paths(out_path)
            if not (os.path.exists(eofs_pcs_path) and os.path.exists(global_proj_path)):
                pending.append(key)
                break
    return pending


def _save_eof_products(out_path, eof_ds):
    eofs_pcs_path, global_proj_path = _eof_output_paths(out_path)
    both_exist = os.path.exists(eofs_pcs_path) and os.path.exists(global_proj_path)
    if both_exist:
        print(f"  Files already exist: {os.path.basename(eofs_pcs_path)}, "
              f"{os.path.basename(global_proj_path)}", flush=True)
        return False
    if eof_ds is None:
        print("  No EOF products to write", flush=True)
        return False

    eofs_pcs_ds = _strip_nonnetcdf_attrs(
        eof_ds[['eof', 'pc', 'explained_variance_ratio']].copy()
    )
    global_proj_ds = _strip_nonnetcdf_attrs(
        eof_ds[['global_proj_on_pc']].copy()
    )

    if not os.path.exists(eofs_pcs_path):
        print(f"  Writing NetCDF: {eofs_pcs_path}", flush=True)
        eofs_pcs_ds.to_netcdf(eofs_pcs_path)
    if not os.path.exists(global_proj_path):
        print(f"  Writing NetCDF: {global_proj_path}", flush=True)
        global_proj_ds.to_netcdf(global_proj_path)

    _close_xarray_obj(eofs_pcs_ds)
    _close_xarray_obj(global_proj_ds)
    return True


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


def _find_coord_like(ds, names):
    for name in names:
        if name in ds.coords:
            return ds[name]
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None


def _remap_healpix_to_latlon(ds, var_name):
    """Remap HEALPix-like data to a regular 1x1 lat/lon grid."""
    if not HEALPIX_AVAILABLE:
        return None

    try:
        data = ds[var_name]

        target_lon = np.arange(-180, 180, 1.0)
        target_lat = np.arange(-89.5, 90.0, 1.0)
        lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)

        src_lon = _find_coord_like(ds, ["longitude", "lon", "clon", "x"])
        src_lat = _find_coord_like(ds, ["latitude", "lat", "clat", "y"])

        if src_lon is None or src_lat is None:
            spatial_dims = [d for d in data.dims if d not in ("time", "member_id", "year")]
            if len(spatial_dims) == 1:
                spatial_size = data.sizes[spatial_dims[0]]
                nside = hp.npix2nside(spatial_size)
                src_lon_vals, src_lat_vals = hp.pix2ang(
                    nside=nside,
                    ipix=np.arange(spatial_size),
                    lonlat=True,
                    nest=True,
                )
                src_lon = xr.DataArray(src_lon_vals, dims=[spatial_dims[0]])
                src_lat = xr.DataArray(src_lat_vals, dims=[spatial_dims[0]])
            else:
                return None

        src_lon_vals = np.asarray(src_lon.values).ravel()
        src_lat_vals = np.asarray(src_lat.values).ravel()

        weights = egr.compute_weights_delaunay(
            points=(src_lon_vals, src_lat_vals),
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
            remapped = xr.DataArray(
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
            remapped = xr.DataArray(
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
            remapped = xr.DataArray(
                arr,
                coords={"time": times, "lat": target_lat, "lon": target_lon},
                dims=["time", "lat", "lon"],
            )
        else:
            r = egr.apply_weights(data, **weights)
            arr = np.asarray(r).reshape(lat_grid.shape)
            remapped = xr.DataArray(arr, coords={"lat": target_lat, "lon": target_lon}, dims=["lat", "lon"])

        return remapped
    except Exception:
        return None


def _is_healpix_or_unstructured(da):
    spatial_tokens = ("i", "cell", "ncol", "pix", "face")
    return any(any(tok in d.lower() for tok in spatial_tokens) for d in da.dims)


def _maybe_remap_for_eof(da, source_id=None):
    """Attempt remap before lat/lon checks for sources like cBottle HEALPix data."""
    source_key = str(source_id).lower() if source_id is not None else ""
    needs_remap = source_key in {"cbottle", "cbottle-1-3", "dlesym"} or _is_healpix_or_unstructured(da)
    if not needs_remap:
        return da

    var_name = da.name or "var"
    remapped = _remap_healpix_to_latlon(da.to_dataset(name=var_name), var_name=var_name)
    if remapped is not None:
        print(f"      Remapped to lat/lon for source={source_id}", flush=True)
        return remapped

    return da


def _extract_ace2_full_member_id(path):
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
    arr = da
    # Select pressure level if specified (handles various coord names: lev, level, plev, etc.)
    if plev is not None:
        # ACE2 pressure-level files name the vertical dim "lev_p"; without it the
        # level selection silently no-ops and all 37 levels are carried through.
        for plev_name in ["lev_p", "lev", "level", "plev", "pressure_level", "pressure"]:
            if plev_name in arr.dims or plev_name in arr.coords:
                try:
                    selection_value = _resolve_pressure_selection_value(arr, plev_name, plev)
                    arr = arr.sel({plev_name: selection_value}, method="nearest")
                    break
                except Exception:
                    pass
    if "sample" in arr.dims and "member_id" not in arr.dims:
        if arr.sizes["sample"] == 1:
            arr = arr.isel(sample=0, drop=True)
        else:
            arr = arr.rename({"sample": "member_id"})
    if "valid_time" in arr.coords:
        valid_time = arr["valid_time"]
        if "sample" in valid_time.dims:
            valid_time = valid_time.isel(sample=0, drop=True)
        if "member_id" in valid_time.dims:
            valid_time = valid_time.isel(member_id=0, drop=True)
        arr = arr.assign_coords(time=valid_time)
    elif "time" not in arr.coords:
        raise ValueError("Monthly data needs either valid_time or time coordinate")
    try:
        time_values = np.asarray(arr["time"].values)
        if time_values.size > 0 and not np.issubdtype(time_values.dtype, np.datetime64):
            normalized_time = np.asarray([np.datetime64(str(t)) for t in time_values])
            arr = arr.assign_coords(time=normalized_time)
    except Exception:
        pass
    arr = arr.sortby("time")
    if "time" in arr.dims:
        _, unique_idx = np.unique(arr["time"].values, return_index=True)
        if len(unique_idx) < arr.sizes["time"]:
            arr = arr.isel(time=np.sort(unique_idx))
    if yrstart is not None or yrend is not None:
        start = None if yrstart is None else np.datetime64(f"{int(yrstart)}-01-01")
        end = None if yrend is None else np.datetime64(f"{int(yrend)}-12-31")
        arr = arr.sel(time=slice(start, end))
    return arr


def load_ace2_fixed_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs"), plev=None):
    """Load ACE2 fixed-CO2 upper-air monthly files as a member ensemble."""
    files = sorted(glob.glob(os.path.join(base_dir, variable, '*.nc')))
    members = []
    for path in files:
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue

            member_id = _extract_ace2_full_member_id(path)
            da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev)
            members.append(_ensure_member_id_dim(da, member_id))
        except Exception as exc:
            print(f"  Warning: Could not load ACE2 fixed-CO2 file {path}: {exc}")

    if not members:
        return None

    return _concat_members(members, dim="member_id").sortby("member_id")


def load_ace2_full_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/"), plev=None):
    """Load ACE2 full-forcing upper-air monthly files as a member ensemble."""
    files = sorted(glob.glob(os.path.join(base_dir, variable, '*.nc')))
    members = []

    for path in files:
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120}).sel(lev_p = plev)
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue

            member_id = _extract_ace2_full_member_id(path)
            da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev)
            members.append(_ensure_member_id_dim(da, member_id))
        except Exception as exc:
            print(f"  Warning: Could not load ACE2 full-forcing file {path}: {exc}")

    if not members:
        return None

    return _concat_members(members, dim="member_id").sortby("member_id")


def load_ngcm_plev_monthly(variable, var_aliases, base_root=paths.NGCM_RAW_DIR, plev=None):
    """Load NGCM upper-air monthly files as a member ensemble.

    Mirrors ACE2-37 loading style: open each member file, prepare monthly time,
    compute zonal mean, then concatenate on member_id.
    """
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


def load_amip_piforcing_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360"), plev=None):
    """Load amip-piForcing upper-air monthly files as a member ensemble.

    Mirrors process_trends_surface.py loading style, but preserves vertical levels.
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
                members.append(da)
                next_member_id += 1
            except Exception as exc:
                print(f"  Warning: Could not load amip-piForcing file {path}: {exc}")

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


def extract_seasonal_data(da, season='DJF'):
    """
    Extract seasonal mean data from a DataArray.
    
    Parameters:
    -----------
    da : xr.DataArray
        Input data with time dimension
    season : str
        Season to extract ('DJF' or 'JJA')
    
    Returns:
    --------
    xr.DataArray with seasonal means
    """
    try:
        # Use the imported get_season function if available
        return get_season(da, season=season)
    except:
        # Fallback: manual seasonal extraction
        if season == 'DJF':
            # December, January, February (months 12, 1, 2)
            seasonal_data = da.where(da.time.dt.month.isin([12, 1, 2]), drop=True)
        elif season == 'JJA':
            # June, July, August (months 6, 7, 8)
            seasonal_data = da.where(da.time.dt.month.isin([6, 7, 8]), drop=True)
        else:
            raise ValueError(f"Season {season} not supported. Use 'DJF' or 'JJA'")
        
        # Group by year and compute seasonal mean
        # For DJF, assign December to the following year
        if season == 'DJF':
            # Shift December to next year for proper DJF grouping
            time_shifted = seasonal_data.time.copy()
            time_shifted = xr.where(
                seasonal_data.time.dt.month == 12,
                seasonal_data.time + np.timedelta64(31, 'D'),  # Shift Dec to next year
                seasonal_data.time
            )
            seasonal_data = seasonal_data.assign_coords(time=time_shifted)
        
        # Group by year and take mean
        seasonal_mean = seasonal_data.groupby('time.year').mean('time')
        # Rename 'year' back to 'time' for consistency
        seasonal_mean = seasonal_mean.rename({'year': 'time'})
        
        return seasonal_mean


def extract_annual_data(da):
    """Annual mean time series (one value per calendar year) from monthly data."""
    if da is None:
        return None
    annual = da.groupby("time.year").mean("time", skipna=True)
    return annual.rename({"year": "time"})


def _open_baseline_field(data_dir, filename, var_name, time_slice):
    path = os.path.join(data_dir, filename)
    if not os.path.isfile(path):
        return None
    return xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})[var_name].sel(time=time_slice)


def _prepare_monthly_member_ts(da, time_slice,):
    if da is None:
        return None
    return da.sel(time=time_slice)


def build_period_bundle(
    period,
    data_dir,
    time_slice,
    ua_ace2_m,
    va_ace2_m,
    ta_ace2_m,
    ua_amip_m,
    va_amip_m,
    ta_amip_m,
    ua_ngcm_m,
    va_ngcm_m,
    ta_ngcm_m,
    ua_ace2_fixed_m,
    va_ace2_fixed_m,
    ta_ace2_fixed_m,
    ua_pif_m,
    va_pif_m,
    ta_pif_m,
    ua_era5_m=None,
    va_era5_m=None,
    ta_era5_m=None,
):
    """
    Build dict of DataArrays (yearly time index) for one period: JJA, DJF, or ANN.
    Ensemble arrays keep member_id; no ensemble mean is applied here.
    """
    b = {}
    ts = time_slice

    def from_monthly_seasonal(da, season):
        da = _prepare_monthly_member_ts(da, ts)
        if da is None:
            return None
        return extract_seasonal_data(da, season=season)

    def from_monthly_annual(da):
        da = _prepare_monthly_member_ts(da, ts)
        if da is None:
            return None
        return extract_annual_data(da)

    if period == "JJA":
        b["ua_era5"] = from_monthly_seasonal(ua_era5_m, "JJA") if ua_era5_m is not None else _open_baseline_field(data_dir, "ua_era5_jja.nc", "u", ts)
        b["ua_amip"] = from_monthly_seasonal(ua_amip_m, "JJA") if ua_amip_m is not None else _open_baseline_field(data_dir, "ua_amip_jja.nc", "ua", ts)
        b["ua_ngcm"] = from_monthly_seasonal(ua_ngcm_m, "JJA") if ua_ngcm_m is not None else _open_baseline_field(data_dir, "ua_ngcm_jja.nc", "u_component_of_wind", ts)
        b["va_era5"] = from_monthly_seasonal(va_era5_m, "JJA") if va_era5_m is not None else _open_baseline_field(data_dir, "va_era5_jja.nc", "v", ts)
        b["va_amip"] = from_monthly_seasonal(va_amip_m, "JJA") if va_amip_m is not None else _open_baseline_field(data_dir, "va_amip_jja.nc", "va", ts)
        b["va_ace2"] = _open_baseline_field(data_dir, "va_ace2.jja.nc", "V", ts)
        b["va_ngcm"] = from_monthly_seasonal(va_ngcm_m, "JJA") if va_ngcm_m is not None else _open_baseline_field(data_dir, "va_ngcm_jja.nc", "v_component_of_wind", ts)
        b["ta_era5"] = from_monthly_seasonal(ta_era5_m, "JJA") if ta_era5_m is not None else _open_baseline_field(data_dir, "ta_era5_jja.nc", "t", ts)
        b["ta_amip"] = from_monthly_seasonal(ta_amip_m, "JJA") if ta_amip_m is not None else _open_baseline_field(data_dir, "ta_amip_jja.nc", "ta", ts)
        b["ta_ngcm"] = from_monthly_seasonal(ta_ngcm_m, "JJA") if ta_ngcm_m is not None else _open_baseline_field(data_dir, "ta_ngcm_jja.nc", "temperature", ts)
        b["ua_ace2_37"] = from_monthly_seasonal(ua_ace2_m, "JJA")
        b["va_ace2_37"] = from_monthly_seasonal(va_ace2_m, "JJA")
        b["ta_ace2_37"] = from_monthly_seasonal(ta_ace2_m, "JJA")
    elif period == "DJF":
        b["ua_era5"] = from_monthly_seasonal(ua_era5_m, "DJF") if ua_era5_m is not None else _open_baseline_field(data_dir, "ua_era5.nc", "u", ts)
        b["ua_amip"] = from_monthly_seasonal(ua_amip_m, "DJF") if ua_amip_m is not None else _open_baseline_field(data_dir, "ua_amip.nc", "ua", ts)
        b["ua_ngcm"] = from_monthly_seasonal(ua_ngcm_m, "DJF") if ua_ngcm_m is not None else _open_baseline_field(data_dir, "ua_ngcm.nc", "u_component_of_wind", ts)
        b["va_era5"] = from_monthly_seasonal(va_era5_m, "DJF") if va_era5_m is not None else _open_baseline_field(data_dir, "va_era5.nc", "v", ts)
        b["va_amip"] = from_monthly_seasonal(va_amip_m, "DJF") if va_amip_m is not None else _open_baseline_field(data_dir, "va_amip.nc", "va", ts)
        b["va_ace2"] = _open_baseline_field(data_dir, "va_ace2.nc", "V", ts)
        b["va_ngcm"] = from_monthly_seasonal(va_ngcm_m, "DJF") if va_ngcm_m is not None else _open_baseline_field(data_dir, "va_ngcm.nc", "v_component_of_wind", ts)
        b["ta_era5"] = from_monthly_seasonal(ta_era5_m, "DJF") if ta_era5_m is not None else _open_baseline_field(data_dir, "ta_era5_djf.nc", "t", ts)
        b["ta_amip"] = from_monthly_seasonal(ta_amip_m, "DJF") if ta_amip_m is not None else _open_baseline_field(data_dir, "ta_amip.nc", "ta", ts)
        b["ta_ngcm"] = from_monthly_seasonal(ta_ngcm_m, "DJF") if ta_ngcm_m is not None else _open_baseline_field(data_dir, "ta_ngcm.nc", "temperature", ts)
        b["ua_ace2_37"] = from_monthly_seasonal(ua_ace2_m, "DJF")
        b["va_ace2_37"] = from_monthly_seasonal(va_ace2_m, "DJF")
        b["ta_ace2_37"] = from_monthly_seasonal(ta_ace2_m, "DJF")
    else:  # ANN — monthly inputs → annual means
        b["ua_era5"] = from_monthly_annual(ua_era5_m) if ua_era5_m is not None else extract_annual_data(_open_baseline_field(data_dir, "ua_era5.nc", "u", ts))
        b["ua_amip"] = from_monthly_annual(ua_amip_m) if ua_amip_m is not None else extract_annual_data(_open_baseline_field(data_dir, "ua_amip.nc", "ua", ts))
        b["ua_ngcm"] = from_monthly_annual(ua_ngcm_m) if ua_ngcm_m is not None else extract_annual_data(_open_baseline_field(data_dir, "ua_ngcm.nc", "u_component_of_wind", ts))
        b["va_era5"] = from_monthly_annual(va_era5_m) if va_era5_m is not None else extract_annual_data(_open_baseline_field(data_dir, "va_era5.nc", "v", ts))
        b["va_amip"] = from_monthly_annual(va_amip_m) if va_amip_m is not None else extract_annual_data(_open_baseline_field(data_dir, "va_amip.nc", "va", ts))
        b["va_ace2"] = extract_annual_data(_open_baseline_field(data_dir, "va_ace2.nc", "V", ts))
        b["va_ngcm"] = from_monthly_annual(va_ngcm_m) if va_ngcm_m is not None else extract_annual_data(_open_baseline_field(data_dir, "va_ngcm.nc", "v_component_of_wind", ts))
        b["ta_era5"] = from_monthly_annual(ta_era5_m) if ta_era5_m is not None else from_monthly_annual(ta_era5_m) if ta_era5_m is not None else extract_annual_data(_open_baseline_field(data_dir, "ta_era5.nc", "t", ts))
        b["ta_amip"] = from_monthly_annual(ta_amip_m) if ta_amip_m is not None else extract_annual_data(_open_baseline_field(data_dir, "ta_amip.nc", "ta", ts))
        b["ta_ngcm"] = from_monthly_annual(ta_ngcm_m) if ta_ngcm_m is not None else extract_annual_data(_open_baseline_field(data_dir, "ta_ngcm.nc", "temperature", ts))
        b["ua_ace2_37"] = from_monthly_annual(ua_ace2_m)
        b["va_ace2_37"] = from_monthly_annual(va_ace2_m)
        b["ta_ace2_37"] = from_monthly_annual(ta_ace2_m)

    # ace2_fixed (ACE2 climatological-CO2 run) and amip-piForcing from shared monthly ensembles
    for fixed_key, fixed_m in (
        ("ua_ace2_fixed", ua_ace2_fixed_m),
        ("va_ace2_fixed", va_ace2_fixed_m),
        ("ta_ace2_fixed", ta_ace2_fixed_m),
    ):
        if fixed_m is None:
            continue
        if period in ("JJA", "DJF"):
            b[fixed_key] = from_monthly_seasonal(fixed_m, period)
        else:
            b[fixed_key] = from_monthly_annual(fixed_m)
    if ua_pif_m is not None:
        b["ua_amip_piforcing"] = from_monthly_seasonal(ua_pif_m, period) if period in ("JJA", "DJF") else from_monthly_annual(ua_pif_m)
    if va_pif_m is not None:
        b["va_amip_piforcing"] = from_monthly_seasonal(va_pif_m, period) if period in ("JJA", "DJF") else from_monthly_annual(va_pif_m)
    if ta_pif_m is not None:
        b["ta_amip_piforcing"] = from_monthly_seasonal(ta_pif_m, period) if period in ("JJA", "DJF") else from_monthly_annual(ta_pif_m)

    return b


def _align_clim_to_trend_coords(clim_da, trend_ds):
    if clim_da is None or trend_ds is None:
        return clim_da
    if "member_id" in trend_ds.dims and "member_id" in clim_da.dims:
        clim_da = clim_da.assign_coords(member_id=trend_ds["member_id"])
    return clim_da


def _maybe_normalize_members(trend_ds, clim_da, expected):
    if trend_ds is None:
        return trend_ds, clim_da
    if "member_id" not in trend_ds.dims:
        return trend_ds, clim_da
    trend_ds = _normalize_member_ids(trend_ds, expected=expected)
    clim_da = _align_clim_to_trend_coords(clim_da, trend_ds)
    return trend_ds, clim_da


def _find_coord_name(da, candidates):
    for name in candidates:
        if name in da.coords or name in da.dims:
            return name
    return None


def _maybe_normalize_longitude(da, lon_name, lon_min, lon_max):
    """Convert 0-360 longitudes to -180/180 only if the requested domain needs it.

    No new grid points are ever created; only the coordinate labels are relabeled.
    If the data is already in the right range, it is returned unchanged.
    """
    lon_vals = da[lon_name].values
    data_has_negative = bool(np.any(lon_vals < 0))
    domain_needs_negative = lon_min < 0 or lon_max < 0
    if domain_needs_negative and not data_has_negative:
        lon_norm = (((lon_vals.astype(float) + 180.0) % 360.0) - 180.0)
        return da.assign_coords({lon_name: lon_norm}).sortby(lon_name)
    return da


def _subset_lon_range(da, lon_name, lon_min, lon_max):
    """Subset da to [lon_min, lon_max]. Assumes coordinates are already in the
    correct convention (call _maybe_normalize_longitude first if needed)."""
    if lon_min <= lon_max:
        return da.sel({lon_name: slice(lon_min, lon_max)})
    # Wrap-around (e.g., 350 to 10 in 0-360 space)
    left = da.sel({lon_name: slice(lon_min, da[lon_name].max().item())})
    right = da.sel({lon_name: slice(da[lon_name].min().item(), lon_max)})
    return xr.concat([left, right], dim=lon_name)


def _to_mode_time_order(pcs):
    out = pcs
    if "mode" not in out.dims:
        for cand in ("component", "eof", "mode_id"):
            if cand in out.dims:
                out = out.rename({cand: "mode"})
                break
    if "time" not in out.dims:
        for cand in ("sample", "year"):
            if cand in out.dims:
                out = out.rename({cand: "time"})
                break
    if "mode" in out.dims and "time" in out.dims:
        out = out.transpose("mode", "time", ...)
    return out


def _to_mode_lat_lon_order(eofs):
    out = eofs
    if "mode" not in out.dims:
        for cand in ("component", "eof", "mode_id"):
            if cand in out.dims:
                out = out.rename({cand: "mode"})
                break
    return out


def _ensure_time_dim(da):
    """Normalize time-like dimension name so EOF computation can run on yearly series."""
    if "time" in da.dims:
        return da
    if "year" in da.dims:
        return da.rename({"year": "time"})
    return da


def _fit_xeofs_modes(field_domain_anom, n_modes):
    xarray_mod = None
    xeofs_mod = None
    try:
        xarray_mod = importlib.import_module("xeofs.xarray")
    except Exception:
        xarray_mod = None
    try:
        xeofs_mod = importlib.import_module("xeofs")
    except Exception:
        xeofs_mod = None

    xarray_eof_cls = getattr(xarray_mod, "EOF", None) if xarray_mod is not None else None
    if xarray_eof_cls is not None:
        model = xarray_eof_cls(n_modes=n_modes, standardize=False, use_coslat=True)
        model.fit(field_domain_anom, dim="time")
        eofs = model.components()
        pcs = model.scores()
        evr = model.explained_variance_ratio()
        return eofs, pcs, evr

    legacy_single = getattr(xeofs_mod, "single", None) if xeofs_mod is not None else None
    legacy_eof_cls = getattr(legacy_single, "EOF", None) if legacy_single is not None else None
    if legacy_eof_cls is not None:
        # Legacy xeofs expects n_modes in __init__, with data passed to fit/solve.
        model = legacy_eof_cls(n_modes=n_modes, standardize=False, use_coslat=True)
        if hasattr(model, "fit"):
            model.fit(field_domain_anom, dim="time")
        elif hasattr(model, "solve"):
            try:
                model.solve(field_domain_anom, dim="time")
            except TypeError:
                model.solve(field_domain_anom)
        else:
            raise RuntimeError("legacy xeofs EOF model has neither fit nor solve")
        eofs = model.components() if hasattr(model, "components") else model.eofs()
        pcs = model.scores() if hasattr(model, "scores") else model.pcs()
        evr = model.explained_variance_ratio()
        return eofs, pcs, evr

    raise ImportError("xeofs is not available. Install xeofs to enable EOF/PC outputs.")


def _compute_single_field_eof_products(field, lon_name, lat_name, lon_min, lon_max, lat_min, lat_max, n_modes):
    """Compute EOF/PC/global projection products for one field (single member)."""
    if hasattr(field.data, "chunks"):
        field = field.chunk({"time": -1})

    field_global_anom = field - field.mean("time", skipna=True)
    # Normalize longitudes on the full global field before any subsetting so that
    # the EOF domain and the global projection share the same coordinate system.
    field_global_anom = _maybe_normalize_longitude(field_global_anom, lon_name, lon_min, lon_max)
    field_domain = _subset_lon_range(field_global_anom, lon_name, lon_min, lon_max)
    field_domain = field_domain.sortby(lat_name).sel({lat_name: slice(lat_min, lat_max)})

    if field_domain.sizes.get("time", 0) < 3:
        print("      EOF skipped: not enough time samples", flush=True)
        return None
    if field_domain.sizes.get(lat_name, 0) < 2 or field_domain.sizes.get(lon_name, 0) < 2:
        print("      EOF skipped: domain subset too small", flush=True)
        return None

    try:
        eofs, pcs, evr = _fit_xeofs_modes(field_domain, n_modes=n_modes)
    except Exception as exc:
        print(f"      EOF skipped: xeofs failure: {exc}", flush=True)
        return None

    eofs = _to_mode_lat_lon_order(eofs).rename("eof")
    pcs = _to_mode_time_order(pcs).rename("pc")

    # Regress global anomalies onto each PC time series to obtain one map per mode.
    proj_maps = []
    mode_values = np.asarray(pcs["mode"].values)
    for mode_value in mode_values:
        pc_1d = pcs.sel(mode=mode_value)
        pc_anom = pc_1d - pc_1d.mean("time", skipna=True)
        pc_var = (pc_anom ** 2).mean("time", skipna=True)
        proj = ((field_global_anom * pc_anom).mean("time", skipna=True) / pc_var).rename("global_proj_on_pc")
        proj = proj.expand_dims(mode=[mode_value])
        proj_maps.append(proj)

    proj_da = xr.concat(proj_maps, dim="mode")
    if "mode" in eofs.coords:
        proj_da = proj_da.assign_coords(mode=eofs["mode"])

    return xr.Dataset(
        {
            "eof": eofs,
            "pc": pcs,
            "global_proj_on_pc": proj_da,
            "explained_variance_ratio": evr,
        }
    )


def compute_vwind_eof_products(
    ts_da,
    target_plev_hpa,
    lon_min,
    lon_max,
    lat_min,
    lat_max,
    n_modes=3,
    source_id=None,
):
    """Compute leading EOFs/PCs over domain and global projection maps onto each PC."""
    if ts_da is None:
        return None

    ts_da = _ensure_time_dim(ts_da)
    if "time" not in ts_da.dims:
        print("      EOF skipped: no time/year dimension found", flush=True)
        return None

    # Remap HEALPix/unstructured sources before requiring lat/lon dimensions.
    ts_da = _maybe_remap_for_eof(ts_da, source_id=source_id)

    lat_name = _find_coord_name(ts_da, ["lat", "latitude", "nav_lat"])
    lon_name = _find_coord_name(ts_da, ["lon", "longitude", "nav_lon"])
    if lat_name is None:
        lat_name = detect_lat_dim(ts_da)
    if lon_name is None:
        lon_name = detect_lon_dim(ts_da)
    if lat_name is None or lon_name is None:
        print("      EOF skipped: could not detect latitude/longitude coordinates (after remap attempt)", flush=True)
        return None

    field = ts_da
    if "member_id" in field.dims:
        member_products = []
        member_values = np.asarray(field["member_id"].values)
        for member_value in member_values:
            print(f"      EOF member: {member_value}", flush=True)
            print(field)
            field_member = field.sel(member_id=member_value)
            member_ds = _compute_single_field_eof_products(
                field_member,
                lon_name=lon_name,
                lat_name=lat_name,
                lon_min=lon_min,
                lon_max=lon_max,
                lat_min=lat_min,
                lat_max=lat_max,
                n_modes=n_modes,
            )
            if member_ds is None:
                print(f"      Member skipped: {member_value}", flush=True)
                continue
            member_products.append(member_ds.expand_dims(member_id=[member_value]))

        if not member_products:
            print("      EOF skipped: all members failed", flush=True)
            return None

        out = xr.concat(
            member_products,
            dim="member_id",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            combine_attrs="override",
        )
    else:
        out = _compute_single_field_eof_products(
            field,
            lon_name=lon_name,
            lat_name=lat_name,
            lon_min=lon_min,
            lon_max=lon_max,
            lat_min=lat_min,
            lat_max=lat_max,
            n_modes=n_modes,
        )
        if out is None:
            return None

    out.attrs["target_plev_hpa"] = float(target_plev_hpa)
    out.attrs["eof_domain_lon_min"] = float(lon_min)
    out.attrs["eof_domain_lon_max"] = float(lon_max)
    out.attrs["eof_domain_lat_min"] = float(lat_min)
    out.attrs["eof_domain_lat_max"] = float(lat_max)
    out.attrs["eof_n_modes"] = int(n_modes)
    print(out)
    return out


def process_baseline_array(
    ts_da,
    out_path,
    normalize_expected=None,
    safe_regression=False,
    compute_vwind_eofs=False,
    target_plev_hpa=None,
    domain_lon_min=None,
    domain_lon_max=None,
    domain_lat_min=None,
    domain_lat_max=None,
    n_eof_modes=3,
    source_id=None,
):
    """
    Save EOF-only products (PCs/EOFs/global projections) to one NetCDF.
    """
    if ts_da is None:
        return
    if not compute_vwind_eofs:
        print(f"  Skip (EOF disabled): {os.path.basename(out_path)}", flush=True)
        return
    fname = os.path.basename(out_path)
    eofs_pcs_path, global_proj_path = _eof_output_paths(out_path)
    if os.path.exists(eofs_pcs_path) and os.path.exists(global_proj_path):
        print(f"  Skip (exists): {fname}", flush=True)
        return
    mem_info = ""
    if "member_id" in ts_da.dims:
        mem_info = f", {ts_da.sizes['member_id']} members"
    print(f"    EOF products: {fname} (time={ts_da.sizes.get('time', '?')}{mem_info})", flush=True)
    eof_ds = None
    try:
        # Keep computation lazy; only ensure a single chunk along the time axis.
        ts_work = ts_da
        if hasattr(ts_work.data, "chunks") and "time" in ts_work.dims:
            ts_work = ts_work.chunk({"time": -1})
        eof_ds = compute_vwind_eof_products(
            ts_work,
            target_plev_hpa=target_plev_hpa,
            lon_min=domain_lon_min,
            lon_max=domain_lon_max,
            lat_min=domain_lat_min,
            lat_max=domain_lat_max,
            n_modes=n_eof_modes,
            source_id=source_id,
        )
        _save_eof_products(out_path, eof_ds)
        print(f"    Done: {fname}", flush=True)
    finally:
        _close_xarray_obj(eof_ds)
        gc.collect()


def load_cfmip_datasets(variable, base_path=os.path.join(paths.CMIP6_DIR, ".esgf/CMIP6/CFMIP")):
    """Load all CFMIP amip-piForcing datasets for a given variable (ua, va, or ta)"""
    pattern = f'{base_path}/*/*/amip-piForcing/*/Amon/{variable}/*/*/*.nc'
    files = sorted(glob.glob(pattern))
    
    if not files:
        print(f"Warning: No files found for variable {variable} with pattern: {pattern}")
        return {}, []
    
    print(f"Found {len(files)} files for {variable}")
    
    # Extract model IDs from file paths
    source_ids = []
    for f in files:
        parts = f.split('/')
        cfmip_idx = parts.index('CFMIP')
        model_id = parts[cfmip_idx + 2]
        source_ids.append(model_id)
    
    source_ids = list(np.unique(source_ids))
    
    # Create grids dict (variant labels)
    grids = {}
    for source_id in source_ids:
        grids[source_id] = []
        for f in files:
            if source_id in f:
                parts = f.split('/')
                cfmip_idx = parts.index('CFMIP')
                variant = parts[cfmip_idx + 4]
                if variant not in grids[source_id]:
                    grids[source_id].append(variant)
    
    return grids, source_ids


def load_single_cfmip_dataset(source_id, variable, base_path=os.path.join(paths.CMIP6_DIR, ".esgf/CMIP6/CFMIP")):
    """Load a single CFMIP dataset file for a given source_id and variable"""
    pattern = f'{base_path}/*/{source_id}/amip-piForcing/*/Amon/{variable}/*/*/*.nc'
    files = sorted(glob.glob(pattern))
    
    if not files:
        print(f"    No files found with pattern: {pattern}")
        return None
    
    print(f"    Found {len(files)} files for {source_id}/{variable}")
    
    try:
        ds = xr.open_mfdataset(files, combine='by_coords', data_vars='minimal', 
                              coords='minimal', compat='override')
        return ds
    except Exception as e:
        print(f"    Error loading {source_id}/{variable}: {e}")
        try:
            ds = xr.open_dataset(files[0])
            print(f"    Loaded only first file: {files[0]}")
            return ds
        except Exception as e2:
            print(f"    Error loading even single file: {e2}")
            return None


def load_aimip_datasets(variable):
    """Load all AIMIP datasets for a given variable (ua, va, or ta)"""
    files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"*/{variable}/Amon/{variable}_Amon_*nc")))
    if not files:
        print(f"Warning: No files found for variable {variable}")
        return {}, []
    
    source_ids = list(np.unique([f.split('_')[2] for f in files]))
    grids = {}
    for source_id in source_ids:
        grids[source_id] = list(np.unique([f.split('_')[-2].split('.')[0] for f in files if source_id in f]))
    
    return grids, source_ids


def load_single_aimip_dataset(source_id, variable, grid=None):
    """Load AIMIP model files one-per-member and concatenate along member_id.

    Each file is opened individually (like load_ace2_full_plev_monthly) to
    avoid the memory and file-handle overhead of open_mfdataset.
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
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            members.append(_ensure_member_id_dim(ds, mid))
        except Exception as exc:
            print(f"    Warning: could not load member {path}: {exc}", flush=True)

    if not members:
        return None

    return xr.concat(members, dim="member_id", data_vars="minimal",
                     coords="minimal", compat="override", combine_attrs="override")


ALL_BASELINE_KEYS = [
    "ua_era5", "ua_amip", "ua_ace2_37",  "va_ace2_37", "ua_ngcm",
    "va_era5", "va_amip", "va_ace2", "va_ngcm",
    "ta_era5", "ta_amip", "ta_ace2_37", "ta_ngcm",
    "ua_ace2_fixed", "va_ace2_fixed", "ta_ace2_fixed",
    "ua_amip_piforcing", "va_amip_piforcing", "ta_amip_piforcing",
]

ALL_AIMIP_KEYS = [
    "ua_aimip", "va_aimip", "ta_aimip",
]

ALL_PERIODS = [("ANN", "annual"), ("JJA", "jja"), ("DJF", "djf")]

# =============================================================================
# USER CONFIG — edit here only (no argparse)
# =============================================================================
# NetCDF output directory
OUTPUT_DIR = (
    os.path.join(paths.CTB_DIR, "data/plev_trends")
)

# Baselines: either set BASELINE_KEYS to an explicit list, or leave None and use
# PROCESS_VARIABLES + PROCESS_DATASETS to filter ALL_BASELINE_KEYS.
BASELINE_KEYS = ["va_ngcm", "va_era5", "va_ace2_37", "va_ace2_fixed", "va_amip_piforcing", "va_amip"] #, "ta_era5", "ta_ace2_37", "ta_ace2_fixed", "ta_amip", "ta_amip_piforcing"]  # e.g. ["ua_era5", "ta_amip", "ta_era5"]
PROCESS_VARIABLES = frozenset({"va"})  # e.g. frozenset({"ua", "va", "ta"}) — None = all variables
# Dataset ids: era5, amip, ace2_37, ngcm, ace2 (va_ace2 only), ace2_fixed, amip_piforcing
PROCESS_DATASETS = frozenset({"ngcm", "era5", "ace2_37", "amip"})  # e.g. frozenset({"era5", "amip"}) — None = all datasets

PROCESS_AIMIP = True    
AIMIP_KEYS = ["va_aimip"]  # e.g. ["ua_aimip", "ta_aimip"]
AIMIP_MODELS = ({'ACE2-ERA5','NeuralGCM','NeuralGCM-HRD','ArchesWeather','ArchesWeatherGen','MD-1p5','cBottle-1-3'})  # e.g. frozenset({"ACE2-ERA5", "NeuralGCM"}) — None = all common models

# None = run ALL_PERIODS; else a non-empty list of (label, file_suffix) tuples
PERIODS = [("JJA", "jja")]  # e.g. [("JJA", "jja"), ("DJF", "djf")]

# Pressure level selection: None = all levels, or specify a single level in hPa (e.g., 250)
PRESSURE_LEVEL = 250  # Select only 250 hPa level for v250 trends

# EOF settings for vwind (va)
EOF_N_MODES = 3
TARGET_PLEV_HPA = 250
DOMAIN_LON_MIN = -60
DOMAIN_LON_MAX = 120
DOMAIN_LAT_MIN = 20
DOMAIN_LAT_MAX = 80


def _parse_baseline_key_parts(key):
    """Return (variable, dataset_id) for filtering, e.g. ('ua','era5'), ('ta','ace2_fixed')."""
    if key.endswith("_ace2_fixed"):
        return key.split("_", 1)[0], "ace2_fixed"
    if key.endswith("_amip_piforcing"):
        return key.split("_", 1)[0], "amip_piforcing"
    parts = key.split("_", 1)
    if len(parts) != 2:
        return None, None
    var, rest = parts
    if var not in ("ua", "va", "ta"):
        return None, None
    return var, rest


def _dataset_id_from_key(key):
    _, dataset_id = _parse_baseline_key_parts(key)
    return dataset_id


def filter_baseline_keys(all_keys, variables, datasets):
    """
    variables: None or collection of {'ua','va','ta'}
    datasets: None or collection of {'era5','amip','ace2_37','ngcm','ace2','ace2_fixed','amip_piforcing'}
    """
    out = []
    for key in all_keys:
        v, d = _parse_baseline_key_parts(key)
        if v is None:
            continue
        if variables is not None and v not in variables:
            continue
        if datasets is not None and d not in datasets:
            continue
        out.append(key)
    return out


def monthly_inputs_for_baseline_keys(keys):
    """Which lazy-loaded monthly ensembles are required for the given baseline keys."""
    flags = {
        "ua_ace2_37": False,
        "ua_amip": False,
        "ta_ace2_37": False,
        "ta_amip": False,
        "va_ace2_37": False,
        "va_amip": False,
        "ua_ngcm": False,
        "va_ngcm": False,
        "ta_ngcm": False,
        "ua_ace2_fixed": False,
        "va_ace2_fixed": False,
        "ta_ace2_fixed": False,
        "ua_amip_piforcing": False,
        "va_amip_piforcing": False,
        "ta_amip_piforcing": False,
    }
    for k in keys:
        if k in flags:
            flags[k] = True
    return flags


def aimip_variables_from_baseline_keys(keys):
    """Variables appearing in baseline keys (used to set AIMIP scope when BASELINE_KEYS is set)."""
    vs = set()
    for k in keys:
        v, _ = _parse_baseline_key_parts(k)
        if v:
            vs.add(v)
    return sorted(vs)


def parse_aimip_key(key):
    """Return variable name for AIMIP selection keys like 'ua_aimip'."""
    if not key.endswith("_aimip"):
        return None
    var = key[:-6]
    if var not in ("ua", "va", "ta"):
        return None
    return var


def normalize_aimip_keys(keys):
    """Validate explicit AIMIP selection keys and preserve order."""
    if keys is None:
        return None
    ordered = []
    for key in keys:
        if key not in ALL_AIMIP_KEYS:
            raise ValueError(f"Unknown AIMIP_KEYS entries: {key}. Valid keys: {ALL_AIMIP_KEYS}")
        if key not in ordered:
            ordered.append(key)
    return ordered


def aimip_variables_from_keys(keys):
    """Variables selected by AIMIP_KEYS, preserving key order."""
    if keys is None:
        return None
    return [parse_aimip_key(key) for key in keys]


def build_processing_config():
    """Build run configuration from module-level USER CONFIG constants."""
    out_dir = OUTPUT_DIR
    aimip_keys = normalize_aimip_keys(AIMIP_KEYS)

    if BASELINE_KEYS is not None:
        baseline_keys = list(BASELINE_KEYS)
        unknown = set(baseline_keys) - set(ALL_BASELINE_KEYS)
        if unknown:
            raise ValueError(f"Unknown BASELINE_KEYS entries: {sorted(unknown)}. Valid keys: {ALL_BASELINE_KEYS}")
        variables = None
        datasets = None
        explicit_baselines = True
    else:
        explicit_baselines = False
        if PROCESS_VARIABLES is not None:
            variables = frozenset(PROCESS_VARIABLES)
            bad = variables - frozenset({"ua", "va", "ta"})
            if bad:
                raise ValueError(f"Invalid PROCESS_VARIABLES: {bad}")
        else:
            variables = None
        datasets = frozenset(PROCESS_DATASETS) if PROCESS_DATASETS is not None else None
        baseline_keys = filter_baseline_keys(ALL_BASELINE_KEYS, variables, datasets)

    # This script is v-wind EOF-only: keep only non-AIMIP/baseline va products.
    baseline_keys = [k for k in baseline_keys if k.startswith("va_")]

    if PERIODS is not None:
        if not PERIODS:
            raise ValueError("PERIODS must be None (all) or a non-empty list of (label, suffix) tuples.")
        periods = []
        for idx, item in enumerate(PERIODS):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    f"Invalid PERIODS entry at index {idx}: {item!r}. "
                    "Each entry must be a 2-item tuple/list like ('DJF', 'djf')."
                )
            label, suffix = item
            periods.append((label, suffix))
    else:
        periods = list(ALL_PERIODS)

    process_aimip = bool(PROCESS_AIMIP)
    aimip_models = frozenset(AIMIP_MODELS) if AIMIP_MODELS is not None else None

    if not process_aimip:
        aimip_var_list = []
    elif aimip_keys is not None:
        aimip_var_list = aimip_variables_from_keys(aimip_keys)
    elif explicit_baselines:
        vs = aimip_variables_from_baseline_keys(baseline_keys)
        aimip_var_list = vs if vs else ["ua", "va", "ta"]
    elif variables is not None:
        aimip_var_list = sorted(variables)
    else:
        aimip_var_list = ["ua", "va", "ta"]

    return {
        "out_dir": out_dir,
        "baseline_keys": baseline_keys,
        "variables": variables,
        "datasets": datasets,
        "periods": periods,
        "process_aimip": process_aimip,
        "aimip_keys": aimip_keys,
        "aimip_models": aimip_models,
        "aimip_variables": aimip_var_list,
    }


def common_aimip_source_ids(var_list):
    """Models that have data for every variable in var_list."""
    if not var_list:
        return []
    sets = []
    for v in var_list:
        _, ids = load_aimip_datasets(v)
        sets.append(set(ids))
    return sorted(set.intersection(*sets))


def main():
    cfg = build_processing_config()

    base_dir = paths.CTB_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, "../process_AI/data"))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2014
    time_slice = slice(f"{yrstart}-01-01", f"{yrend}-12-31")
    periods = cfg["periods"]
    requested_keys = cfg["baseline_keys"]

    # Drop keys whose outputs already exist so their inputs are never read.
    baseline_keys = pending_baseline_keys(requested_keys, periods, out_dir, yrstart, yrend)
    already_done = [k for k in requested_keys if k not in baseline_keys]
    if already_done:
        print(
            f"Already complete ({len(already_done)}, inputs not read): "
            f"{', '.join(sorted(already_done))}",
            flush=True,
        )

    var_aliases = {
        "ua": ["ua", "u", "u_component_of_wind", "U"],
        "va": ["va", "v", "v_component_of_wind", "V"],
        "ta": ["ta", "t", "temperature", "T"],
    }
    normalize_member_37_keys = {
        "ua_ace2_37", "ta_ace2_37", "va_ace2_37",
        "ua_ace2_fixed", "va_ace2_fixed", "ta_ace2_fixed",
        "ua_ngcm", "va_ngcm", "ta_ngcm",
    }

    print("=" * 70, flush=True)
    print("process_europe_vwind_eofs: pressure-level EOF products", flush=True)
    print(f"  Input (baselines): {data_dir}", flush=True)
    print(f"  Output:            {out_dir}", flush=True)
    print("  Scope:", flush=True)
    print(f"    Periods:           {[p[0] for p in periods]}", flush=True)
    print(f"    Baseline products ({len(baseline_keys)}): {', '.join(sorted(baseline_keys))}", flush=True)
    v_str = ", ".join(sorted(cfg["variables"])) if cfg["variables"] else "(all)"
    d_str = ", ".join(sorted(cfg["datasets"])) if cfg["datasets"] else "(all)"
    print(f"    Variable filter:   {v_str}", flush=True)
    print(f"    Dataset filter:    {d_str}", flush=True)
    print(f"    AIMIP:             {'yes' if cfg['process_aimip'] else 'no'}", flush=True)
    if cfg["process_aimip"]:
        if cfg["aimip_keys"] is not None:
            print(f"    AIMIP products:    {cfg['aimip_keys']}", flush=True)
        print(f"    AIMIP variables:   {cfg['aimip_variables']}", flush=True)
        mstr = ", ".join(sorted(cfg["aimip_models"])) if cfg["aimip_models"] else "(all common)"
        print(f"    AIMIP models:      {mstr}", flush=True)
    print("=" * 70, flush=True)

    need = monthly_inputs_for_baseline_keys(baseline_keys)

    ua_ace2_37 = ta_ace2_37 = va_ace2_37 = None
    ua_ace2_fixed = va_ace2_fixed = ta_ace2_fixed = None
    ua_amip = va_amip = ta_amip = None
    ua_ngcm = va_ngcm = ta_ngcm = None
    ua_amip_piforcing = va_amip_piforcing = ta_amip_piforcing = None
    ua_era5 = va_era5 = ta_era5 = None

    if any(k in baseline_keys for k in ["ua_era5", "va_era5", "ta_era5"]):
        print("\nLoading ERA5 monthly plev ensemble...", flush=True)
        if "ua_era5" in baseline_keys:
            ua_era5 = load_era5_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
            print(
                f"  ua_era5: {'dims=' + str(dict(ua_era5.sizes)) if ua_era5 is not None else 'missing'}",
                flush=True,
            )
        if "va_era5" in baseline_keys:
            va_era5 = load_era5_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            print(
                f"  va_era5: {'dims=' + str(dict(va_era5.sizes)) if va_era5 is not None else 'missing'}",
                flush=True,
            )
        if "ta_era5" in baseline_keys:
            ta_era5 = load_era5_plev_monthly("ta", var_aliases["ta"], plev=PRESSURE_LEVEL)
            print(
                f"  ta_era5: {'dims=' + str(dict(ta_era5.sizes)) if ta_era5 is not None else 'missing'}",
                flush=True,
            )
    else:
        print("\nSkipping ERA5 ensemble load (not in baseline selection).", flush=True)

    if need["ua_amip"] or need["va_amip"] or need["ta_amip"]:
        print("\nLoading AMIP monthly zonal-mean plev ensembles (as needed)...", flush=True)
        if need["ua_amip"]:
            ua_amip = load_amip_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
            print(
                f"  ua_amip: {'dims=' + str(dict(ua_amip.sizes)) if ua_amip is not None else 'missing'}",
                flush=True,
            )
        if need["va_amip"]:
            va_amip = load_amip_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            print(
                f"  va_amip: {'dims=' + str(dict(va_amip.sizes)) if va_amip is not None else 'missing'}",
                flush=True,
            )
        if need["ta_amip"]:
            ta_amip = load_amip_plev_monthly("ta", var_aliases["ta"], plev=PRESSURE_LEVEL)
            print(
                f"  ta_amip: {'dims=' + str(dict(ta_amip.sizes)) if ta_amip is not None else 'missing'}",
                flush=True,
            )
    else:
        print("\nSkipping AMIP ensemble load (not in baseline selection).", flush=True)

    if need["ua_ace2_37"] or need["ta_ace2_37"] or need["va_ace2_37"]:
        print("\nLoading ACE2-37 monthly zonal-mean plev ensembles (as needed)...", flush=True)
        if need["ua_ace2_37"]:
            ua_ace2_37 = load_ace2_full_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
            print(
                f"  ua_ace2_37: {'dims=' + str(dict(ua_ace2_37.sizes)) if ua_ace2_37 is not None else 'missing'}",
                flush=True,
            )
        if need["va_ace2_37"]:
            va_ace2_37 = load_ace2_full_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            print(
                f"  va_ace2_37: {'dims=' + str(dict(va_ace2_37.sizes)) if va_ace2_37 is not None else 'missing'}",
                flush=True,
            )
        if need["ta_ace2_37"]:
            ta_ace2_37 = load_ace2_full_plev_monthly("ta", var_aliases["ta"], plev=PRESSURE_LEVEL)
            print(
                f"  ta_ace2_37: {'dims=' + str(dict(ta_ace2_37.sizes)) if ta_ace2_37 is not None else 'missing'}",
                flush=True,
            )
    else:
        print("\nSkipping ACE2-37 ensemble load (not in baseline selection).", flush=True)

    if need["ua_ngcm"] or need["va_ngcm"] or need["ta_ngcm"]:
        print("\nLoading NGCM monthly zonal-mean plev ensembles (as needed)...", flush=True)
        if need["ua_ngcm"]:
            ua_ngcm = load_ngcm_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
            print(
                f"  ua_ngcm: {'dims=' + str(dict(ua_ngcm.sizes)) if ua_ngcm is not None else 'missing'}",
                flush=True,
            )
        if need["va_ngcm"]:
            va_ngcm = load_ngcm_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            print(
                f"  va_ngcm: {'dims=' + str(dict(va_ngcm.sizes)) if va_ngcm is not None else 'missing'}",
                flush=True,
            )
        if need["ta_ngcm"]:
            ta_ngcm = load_ngcm_plev_monthly("ta", var_aliases["ta"], plev=PRESSURE_LEVEL)
            print(
                f"  ta_ngcm: {'dims=' + str(dict(ta_ngcm.sizes)) if ta_ngcm is not None else 'missing'}",
                flush=True,
            )
    else:
        print("\nSkipping NGCM ensemble load (not in baseline selection).", flush=True)

    if need["ua_ace2_fixed"] or need["va_ace2_fixed"] or need["ta_ace2_fixed"]:
        print("\nLoading ACE2 fixed-CO2 monthly plev ensembles (as needed)...", flush=True)
        for _fx_var in ("ua", "va", "ta"):
            if not need[f"{_fx_var}_ace2_fixed"]:
                continue
            _fx = load_ace2_fixed_plev_monthly(_fx_var, var_aliases[_fx_var], plev=PRESSURE_LEVEL)
            if _fx_var == "ua":
                ua_ace2_fixed = _fx
            elif _fx_var == "va":
                va_ace2_fixed = _fx
            else:
                ta_ace2_fixed = _fx
            print(
                f"  {_fx_var}_ace2_fixed: "
                + (f"dims={dict(_fx.sizes)}" if _fx is not None else "missing"),
                flush=True,
            )
    else:
        print("\nSkipping ACE2 fixed-CO2 load (not in baseline selection).", flush=True)

    if need["ua_amip_piforcing"] or need["va_amip_piforcing"] or need["ta_amip_piforcing"]:
        print("\nLoading amip-piForcing monthly ensembles (as needed)...", flush=True)
        if need["ua_amip_piforcing"]:
            ua_amip_piforcing = load_amip_piforcing_plev_monthly("ua", var_aliases["ua"], plev=PRESSURE_LEVEL)
            print(
                f"  ua_amip_piforcing: {'dims=' + str(dict(ua_amip_piforcing.sizes))}",
                flush=True,
            )
        if need["va_amip_piforcing"]:
            va_amip_piforcing = load_amip_piforcing_plev_monthly("va", var_aliases["va"], plev=PRESSURE_LEVEL)
            print(
                f"  va_amip_piforcing: {'dims=' + str(dict(va_amip_piforcing.sizes)) if va_amip_piforcing is not None else 'missing'}",
                flush=True,
            )
        if need["ta_amip_piforcing"]:
            ta_amip_piforcing = load_amip_piforcing_plev_monthly("ta", var_aliases["ta"], plev=PRESSURE_LEVEL)
            print(
                f"  ta_amip_piforcing: {'dims=' + str(dict(ta_amip_piforcing.sizes))}",
                flush=True,
            )
    else:
        print("\nSkipping amip-piForcing ensemble load (not in baseline selection).", flush=True)

    if not baseline_keys:
        print("\nNo baseline products selected; skipping baseline loop.", flush=True)
    else:
        for period_label, season_suffix in periods:
            print("\n" + "=" * 70, flush=True)
            print(f"BASELINES — period {period_label} ({season_suffix})", flush=True)
            print("=" * 70, flush=True)

            print(f"  Building yearly time series for {period_label}...", flush=True)
            bundle = build_period_bundle(
                period_label,
                data_dir,
                time_slice,
                ua_ace2_37,
                va_ace2_37,
                ta_ace2_37,
                ua_amip,
                va_amip,
                ta_amip,
                ua_ngcm,
                va_ngcm,
                ta_ngcm,
                ua_ace2_fixed,
                va_ace2_fixed,
                ta_ace2_fixed,
                ua_amip_piforcing,
                va_amip_piforcing,
                ta_amip_piforcing,
                ua_era5,
                va_era5,
                ta_era5,
            )
            to_run = [k for k in baseline_keys if bundle.get(k) is not None]
            skipped_sel = [k for k in baseline_keys if bundle.get(k) is None]
            if skipped_sel:
                print(f"  No input for (skipped): {', '.join(skipped_sel)}", flush=True)
            n_run = len(to_run)
            print(f"  Products to compute this period: {n_run}", flush=True)

            for j, key in enumerate(to_run, start=1):
                da = bundle[key]
                out_path = eof_baseline_output_path(out_dir, key, season_suffix, yrstart, yrend)
                exp = 37 if key in normalize_member_37_keys else None
                print(f"  [{j}/{n_run}] {key}", flush=True)
                process_baseline_array(da, out_path, normalize_expected=exp,
                                       safe_regression=(key in {"ua_ngcm", "va_ngcm", "ta_ngcm"}),
                                       compute_vwind_eofs=True,
                                       target_plev_hpa=TARGET_PLEV_HPA,
                                       domain_lon_min=DOMAIN_LON_MIN,
                                       domain_lon_max=DOMAIN_LON_MAX,
                                       domain_lat_min=DOMAIN_LAT_MIN,
                                       domain_lat_max=DOMAIN_LAT_MAX,
                                       n_eof_modes=EOF_N_MODES,
                                       source_id=_dataset_id_from_key(key))
                _close_xarray_obj(da)
                bundle[key] = None
                gc.collect()

            print(f"✓ Baselines finished: {period_label}", flush=True)
            bundle = None
            gc.collect()

    if cfg["process_aimip"] and cfg["aimip_variables"]:
        print("\n" + "=" * 70, flush=True)
        print("AIMIP — scanning models and writing per-model EOF products", flush=True)
        print("=" * 70, flush=True)

        common_aimip_ids = common_aimip_source_ids(cfg["aimip_variables"])
        if cfg["aimip_models"] is not None:
            common_aimip_ids = [m for m in common_aimip_ids if m in cfg["aimip_models"]]
            extra = cfg["aimip_models"] - set(common_aimip_ids)
            if extra:
                print(f"  Note: AIMIP_MODELS not in intersection (ignored): {sorted(extra)}", flush=True)

        n_models = len(common_aimip_ids)
        n_periods = len(periods)
        n_aimip_vars = len(cfg["aimip_variables"])
        aimip_slots = n_periods * n_models * n_aimip_vars
        print(f"  AIMIP variables: {cfg['aimip_variables']}", flush=True)
        print(f"  Models ({n_models}): {common_aimip_ids}", flush=True)
        print(
            f"  Max AIMIP jobs ({n_aimip_vars} vars × {n_periods} periods × {n_models} models): {aimip_slots}",
            flush=True,
        )

        aimip_done = 0
        for period_label, season_suffix in periods:
            print(f"\n--- AIMIP period {period_label} ({season_suffix}) ---", flush=True)
            for mi, source_id in enumerate(common_aimip_ids, start=1):
                print(f"  Model [{mi}/{n_models}] {source_id}", flush=True)
                try:
                    for var_name in cfg["aimip_variables"]:
                        ds = None
                        var_data = None
                        var_ts = None
                        aimip_done += 1
                        out_file = os.path.join(
                            out_dir,
                            f"{var_name}_{source_id}_{season_suffix}_aimip_europe_vwind_eofs_{yrstart}_{yrend}.nc",
                        )
                        print(
                            f"    AIMIP [{aimip_done}/{aimip_slots}] {period_label} {source_id} {var_name}",
                            flush=True,
                        )
                        if os.path.exists(out_file):
                            print(f"      Skip (exists): {os.path.basename(out_file)}", flush=True)
                            continue

                        try:
                            gc.collect()
                            grid = "gr" if source_id == "ACE2-ERA5" else None
                            ds = load_single_aimip_dataset(source_id, var_name, grid=grid)
                            if ds is None:
                                print("      Could not load dataset", flush=True)
                                continue

                            var_detected = detect_var_name(ds, var_aliases[var_name])
                            if var_detected is None:
                                print("      Could not detect variable", flush=True)
                                continue

                            var_data = ds[var_detected]
                            # Drop singleton dimensions early to reduce graph size.
                            var_data = var_data.squeeze(drop=True)
                            if period_label == "ANN":
                                var_ts = extract_annual_data(var_data)
                            else:
                                var_ts = extract_seasonal_data(var_data, season=period_label)
                            var_ts = var_ts.sel(time=slice(yrstart, yrend))
                            print(var_ts)
                            process_baseline_array(
                                var_ts,
                                out_file,
                                compute_vwind_eofs=(var_name == "va"),
                                target_plev_hpa=TARGET_PLEV_HPA,
                                domain_lon_min=DOMAIN_LON_MIN,
                                domain_lon_max=DOMAIN_LON_MAX,
                                domain_lat_min=DOMAIN_LAT_MIN,
                                domain_lat_max=DOMAIN_LAT_MAX,
                                n_eof_modes=EOF_N_MODES,
                                source_id=source_id,
                            )
                        finally:
                            _close_xarray_obj(var_ts)
                            _close_xarray_obj(var_data)
                            _close_xarray_obj(ds)
                            gc.collect()
                except Exception as e:
                    print(f"  Error processing {source_id}: {e}", flush=True)
                    continue
    elif cfg["process_aimip"]:
        print("\nAIMIP skipped: no variables in scope.", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("All processing complete.", flush=True)
    print(f"Outputs under: {out_dir}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
