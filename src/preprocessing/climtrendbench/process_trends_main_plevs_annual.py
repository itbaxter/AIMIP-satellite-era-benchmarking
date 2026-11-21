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
from scipy.stats import linregress as _linregress
from utils.aimip_utils import (
    detect_var_name,
    get_season,
)
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

# Keep xarray's file cache small to avoid accumulation of open file handles/memory.
xr.set_options(file_cache_maxsize=4)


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


def _normalize_member_ids(ds, expected=None):
    if "member_id" not in ds.dims:
        return ds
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


def _save_trend_and_clim(out_path, trend_ds, climatology_da):
    if os.path.exists(out_path):
        print(f"  File already exists: {out_path}", flush=True)
        return False
    out = trend_ds.copy()
    out["climatology"] = climatology_da
    print(f"  Writing NetCDF: {out_path}", flush=True)
    out.to_netcdf(out_path)
    _close_xarray_obj(out)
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
        for plev_name in ["lev", "level", "plev", "pressure_level", "pressure"]:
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

    return xr.concat(members, dim="member_id").sortby("member_id")


def load_ace2_full_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/"), plev=None):
    """Load ACE2 full-forcing upper-air monthly files as a member ensemble."""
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
            print(f"  Warning: Could not load ACE2 full-forcing file {path}: {exc}")

    if not members:
        return None

    return xr.concat(members, dim="member_id").sortby("member_id")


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
            ds = None
            try:
                ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
                var_name = detect_var_name(ds, var_aliases)
                if var_name is None:
                    print(f"  Warning: Could not detect requested variable in {path}")
                    continue
                # Detach member data from the source file before closing ds.
                da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev).load()
                members.append(_ensure_member_id_dim(da, next_member_id))
                next_member_id += 1
            except Exception as exc:
                print(f"  Warning: Could not load amip-piForcing file {path}: {exc}")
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
        ds = None
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue
            # Detach member data from the source file before closing ds.
            da = _prepare_monthly_data(ds[var_name], yrstart=1981, yrend=2014, plev=plev).load()
            members.append(_ensure_member_id_dim(da, mid))
        except Exception as exc:
            print(f"  Warning: Could not load AMIP file {path}: {exc}")
        finally:
            _close_xarray_obj(ds)

    if not members:
        return None
    return xr.concat(members, dim="member_id")


def load_era5_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.AIMIP_RAW_DIR, "ERA5/"), plev=None):
    """Load ERA5 upper-air monthly files as a single-member ensemble."""
    #base_dir = os.path.join(paths.AIMIP_RAW_DIR, "ERA5")
    files = sorted(glob.glob(os.path.join(base_dir, variable, '*.nc')))
    if variable == 'ta':
        files = sorted(glob.glob(os.path.join(base_dir, variable, 'era5*.nc')))
    members = []

    for mid, path in enumerate(files, start=1):
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            if 'valid_time' in ds.dims:
                ds = ds.rename({
                    'valid_time':'time',
                    'latitude':'lat',
                    'longitude':'lon',
                }).sortby('lat')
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


def _zonal_mean_if_lon(da):
    """Return zonal mean if a longitude dimension exists."""
    if da is None:
        return None
    for lon_name in ("lon", "longitude"):
        if lon_name in da.dims:
            return da.mean(lon_name, skipna=True)
    return da


def _open_baseline_field(data_dir, filename, var_name, time_slice):
    path = os.path.join(data_dir, filename)
    if not os.path.isfile(path):
        return None
    return xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})[var_name].sel(time=time_slice)


def _prepare_monthly_member_ts(da, time_slice):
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

    # ta_ace2_fixed and amip-piForcing from shared monthly ensembles
    if ta_ace2_fixed_m is not None:
        if period in ("JJA", "DJF"):
            b["ta_ace2_fixed"] = from_monthly_seasonal(ta_ace2_fixed_m, period)
        else:
            b["ta_ace2_fixed"] = from_monthly_annual(ta_ace2_fixed_m)
    if ua_pif_m is not None:
        pif_ua = from_monthly_seasonal(ua_pif_m, period) if period in ("JJA", "DJF") else from_monthly_annual(ua_pif_m)
        b["ua_amip_piforcing"] = _zonal_mean_if_lon(pif_ua)
    if va_pif_m is not None:
        b["va_amip_piforcing"] = from_monthly_seasonal(va_pif_m, period) if period in ("JJA", "DJF") else from_monthly_annual(va_pif_m)
    if ta_pif_m is not None:
        pif_ta = from_monthly_seasonal(ta_pif_m, period) if period in ("JJA", "DJF") else from_monthly_annual(ta_pif_m)
        b["ta_amip_piforcing"] = _zonal_mean_if_lon(pif_ta)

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


def process_baseline_array(ts_da, out_path, normalize_expected=None, safe_regression=False):
    """
    Per-member (or single-series) trend + time-mean climatology; one NetCDF.
    Does not average over member_id.
    """
    if ts_da is None:
        return
    fname = os.path.basename(out_path)
    if os.path.exists(out_path):
        print(f"  Skip (exists): {fname}", flush=True)
        return
    mem_info = ""
    if "member_id" in ts_da.dims:
        mem_info = f", {ts_da.sizes['member_id']} members"
    print(f"    Regression + clim: {fname} (time={ts_da.sizes.get('time', '?')}{mem_info})", flush=True)
    trend_ds = None
    clim_da = None
    try:
        # Keep regression lazy; only ensure a single chunk along regression axis.
        ts_work = ts_da
        if hasattr(ts_work.data, "chunks") and "time" in ts_work.dims:
            ts_work = ts_work.chunk({"time": -1})
        trend_ds = linregress(ts_work, ts_work["time"], dim="time", safe=safe_regression)
        clim_da = ts_work.mean("time")
        if normalize_expected is not None:
            trend_ds, clim_da = _maybe_normalize_members(trend_ds, clim_da, normalize_expected)
        _save_trend_and_clim(out_path, trend_ds, clim_da)
        print(f"    Done: {fname}", flush=True)
    finally:
        _close_xarray_obj(trend_ds)
        _close_xarray_obj(clim_da)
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


def list_aimip_member_files(source_id, variable, grid=None):
    """List AIMIP member files for one model/variable, optionally constrained by grid.
    One file per variant label (utils.variant_files, 2026-10-09)."""
    if grid is None:
        files = sorted(glob.glob(
            os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*.nc")
        ))
    else:
        files = sorted(glob.glob(
            os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*{grid}*.nc")
        ))
    return unique_member_files(files, context=f"{source_id}/{variable}")  # 2026-10-09 dedup guard


ALL_BASELINE_KEYS = [
    "ua_era5", "ua_amip", "ua_ace2_37",  "va_ace2_37", "ua_ngcm",
    "va_era5", "va_amip", "va_ace2", "va_ngcm",
    "ta_era5", "ta_amip", "ta_ace2_37", "ta_ngcm",
    "ta_ace2_fixed",
    "ua_amip_piforcing", "va_amip_piforcing", "ta_amip_piforcing",
]

ALL_AIMIP_KEYS = [
    "ua_aimip", "va_aimip", "ta_aimip",
]

ALL_PERIODS = [("ANN", "annual")]

# =============================================================================
# USER CONFIG — edit here only (no argparse)
# =============================================================================
# NetCDF output directory
OUTPUT_DIR = (
    os.path.join(paths.CTB_DIR, "data/plev_trends")
)

# Tropical ta domain time-series output directory
DOMAIN_TS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "domain_timeseries")

# If True, skip trend/climatology files and compute only tropical ta domain time series.
DOMAIN_TIMESERIES_ONLY = True

# Baselines: either set BASELINE_KEYS to an explicit list, or leave None and use
# PROCESS_VARIABLES + PROCESS_DATASETS to filter ALL_BASELINE_KEYS.
BASELINE_KEYS = [ "ta_amip_piforcing", "ta_era5", "ta_ace2_fixed", "ta_ace2_37", "ta_amip", "ta_ngcm"]   # e.g. ["ua_era5", "ta_amip", "ta_era5"]
PROCESS_VARIABLES = frozenset({"ua", "ta"})  # e.g. frozenset({"ua", "va", "ta"}) — None = all variables
# Dataset ids: era5, amip, ace2_37, ngcm, ace2 (va_ace2 only), ace2_fixed, amip_piforcing
PROCESS_DATASETS = frozenset({"amip_piforcing"})  # e.g. frozenset({"era5", "amip"}) — None = all datasets

PROCESS_AIMIP = False
AIMIP_KEYS = ["ua_aimip", "ta_aimip"]  # e.g. ["ua_aimip", "ta_aimip"]
AIMIP_MODELS = ({'ACE2-ERA5','NeuralGCM','NeuralGCM-HRD','ArchesWeather','ArchesWeatherGen','MD-1p5','cBottle-1-3'})  # e.g. frozenset({"ACE2-ERA5", "NeuralGCM"}) — None = all common models

# None = run ALL_PERIODS; else a non-empty list of (label, file_suffix) tuples
PERIODS = [("ANN", "annual")]  # e.g. [("ANN", "annual")] or None for all periods

# Pressure level selection: None = all levels, or specify a single level in hPa (e.g., 250)
PRESSURE_LEVEL = None  # Keep full pressure structure for lat-pressure trends


def _find_lat_name(da):
    for lat_name in ("lat", "latitude"):
        if lat_name in da.dims or lat_name in da.coords:
            return lat_name
    return None


def _find_lon_name(da):
    for lon_name in ("lon", "longitude"):
        if lon_name in da.dims:
            return lon_name
    return None


def _select_lat_band(da, lat_name, lat_min=-20.0, lat_max=20.0):
    lat_vals = np.asarray(da[lat_name].values)
    if lat_vals.size < 2:
        return da
    if lat_vals[0] <= lat_vals[-1]:
        return da.sel({lat_name: slice(lat_min, lat_max)})
    return da.sel({lat_name: slice(lat_max, lat_min)})


def tropical_area_weighted_mean(da, lat_min=-20.0, lat_max=20.0):
    """Cos(lat)-weighted tropical mean over latitude and mean over longitude if present."""
    if da is None:
        return None
    lat_name = _find_lat_name(da)
    if lat_name is None:
        return None

    da_trop = _select_lat_band(da, lat_name, lat_min=lat_min, lat_max=lat_max)
    if da_trop.sizes.get(lat_name, 0) == 0:
        return None

    lat_vals = xr.DataArray(da_trop[lat_name], dims=[lat_name], coords={lat_name: da_trop[lat_name]})
    weights = np.cos(np.deg2rad(lat_vals))
    out = da_trop.weighted(weights).mean(lat_name, skipna=True)

    lon_name = _find_lon_name(out)
    if lon_name is not None:
        out = out.mean(lon_name, skipna=True)
    return out


def save_domain_timeseries(ts_da, out_path, var_name="ta_domain_mean"):
    if ts_da is None:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        print(f"  Skip domain ts (exists): {os.path.basename(out_path)}", flush=True)
        return
    out_ds = xr.Dataset({var_name: ts_da})
    out_ds[var_name].attrs["long_name"] = "tropical area-weighted mean"
    out_ds[var_name].attrs["lat_band"] = "-20S to 20N"
    out_ds[var_name].attrs["weighting"] = "cos(latitude)"
    out_ds.to_netcdf(out_path)
    _close_xarray_obj(out_ds)


def _period_from_monthly(da_monthly, period_label, time_slice):
    if da_monthly is None:
        return None
    da = _prepare_monthly_member_ts(da_monthly, time_slice)
    if period_label in ("DJF", "JJA"):
        return extract_seasonal_data(da, season=period_label)
    return extract_annual_data(da)


def _legacy_baseline_for_key(key, period_label, data_dir, time_slice):
    """Fallback to precomputed baseline files when monthly loaders are unavailable."""
    if period_label == "JJA":
        mapping = {
            "ua_era5": ("ua_era5_jja.nc", "u"),
            "ua_amip": ("ua_amip_jja.nc", "ua"),
            "ua_ngcm": ("ua_ngcm_jja.nc", "u_component_of_wind"),
            "va_era5": ("va_era5_jja.nc", "v"),
            "va_amip": ("va_amip_jja.nc", "va"),
            "va_ace2": ("va_ace2.jja.nc", "V"),
            "va_ngcm": ("va_ngcm_jja.nc", "v_component_of_wind"),
            "ta_era5": ("ta_era5_jja.nc", "t"),
            "ta_amip": ("ta_amip_jja.nc", "ta"),
            "ta_ngcm": ("ta_ngcm_jja.nc", "temperature"),
        }
        item = mapping.get(key)
        return _open_baseline_field(data_dir, item[0], item[1], time_slice) if item else None

    if period_label == "DJF":
        mapping = {
            "ua_era5": ("ua_era5.nc", "u"),
            "ua_amip": ("ua_amip.nc", "ua"),
            "ua_ngcm": ("ua_ngcm.nc", "u_component_of_wind"),
            "va_era5": ("va_era5.nc", "v"),
            "va_amip": ("va_amip.nc", "va"),
            "va_ace2": ("va_ace2.nc", "V"),
            "va_ngcm": ("va_ngcm.nc", "v_component_of_wind"),
            "ta_era5": ("ta_era5_djf.nc", "t"),
            "ta_amip": ("ta_amip.nc", "ta"),
            "ta_ngcm": ("ta_ngcm.nc", "temperature"),
        }
        item = mapping.get(key)
        return _open_baseline_field(data_dir, item[0], item[1], time_slice) if item else None

    # ANN
    mapping = {
        "ua_era5": ("ua_era5.nc", "u"),
        "ua_amip": ("ua_amip.nc", "ua"),
        "ua_ngcm": ("ua_ngcm.nc", "u_component_of_wind"),
        "va_era5": ("va_era5.nc", "v"),
        "va_amip": ("va_amip.nc", "va"),
        "va_ace2": ("va_ace2.nc", "V"),
        "va_ngcm": ("va_ngcm.nc", "v_component_of_wind"),
        "ta_era5": ("ta_era5.nc", "t"),
        "ta_amip": ("ta_amip.nc", "ta"),
        "ta_ngcm": ("ta_ngcm.nc", "temperature"),
    }
    item = mapping.get(key)
    if item is None:
        return None
    return extract_annual_data(_open_baseline_field(data_dir, item[0], item[1], time_slice))


def load_monthly_for_baseline_key(key, var_aliases, plev=None):
    """Load one monthly ensemble/series only for the requested baseline key."""
    if key == "ua_era5":
        return load_era5_plev_monthly("ua", var_aliases["ua"], plev=plev)
    if key == "va_era5":
        return load_era5_plev_monthly("va", var_aliases["va"], plev=plev)
    if key == "ta_era5":
        print('Here!!!!!')
        return load_era5_plev_monthly("ta", var_aliases["ta"], plev=plev)

    if key == "ua_amip":
        return load_amip_plev_monthly("ua", var_aliases["ua"], plev=plev)
    if key == "va_amip":
        return load_amip_plev_monthly("va", var_aliases["va"], plev=plev)
    if key == "ta_amip":
        return load_amip_plev_monthly("ta", var_aliases["ta"], plev=plev)

    if key == "ua_ace2_37":
        return load_ace2_full_plev_monthly("ua", var_aliases["ua"], plev=plev)
    if key == "va_ace2_37":
        return load_ace2_full_plev_monthly("va", var_aliases["va"], plev=plev)
    if key == "ta_ace2_37":
        return load_ace2_full_plev_monthly("ta", var_aliases["ta"], plev=plev)

    if key == "ua_ngcm":
        return load_ngcm_plev_monthly("ua", var_aliases["ua"], plev=plev)
    if key == "va_ngcm":
        return load_ngcm_plev_monthly("va", var_aliases["va"], plev=plev)
    if key == "ta_ngcm":
        return load_ngcm_plev_monthly("ta", var_aliases["ta"], plev=plev)

    if key == "ta_ace2_fixed":
        return load_ace2_fixed_plev_monthly("ta", var_aliases["ta"], plev=plev)

    if key == "ua_amip_piforcing":
        return load_amip_piforcing_plev_monthly("ua", var_aliases["ua"], plev=plev)
    if key == "va_amip_piforcing":
        return load_amip_piforcing_plev_monthly("va", var_aliases["va"], plev=plev)
    if key == "ta_amip_piforcing":
        return load_amip_piforcing_plev_monthly("ta", var_aliases["ta"], plev=plev)

    return None


def get_period_data_for_baseline_key(key, period_label, monthly_da, data_dir, time_slice):
    if monthly_da is not None:
        da = _period_from_monthly(monthly_da, period_label, time_slice)
        if key in {"ua_amip_piforcing", "ta_amip_piforcing"}:
            da = _zonal_mean_if_lon(da)
        return da
    return _legacy_baseline_for_key(key, period_label, data_dir, time_slice)


def _stream_amip_member_files_for_key(key):
    """Return (files, variable, aliases, needs_zonal_mean) for streamable AMIP keys."""
    mapping = {
        "ua_amip": (os.path.join(paths.CMIP6_DIR, "amip/180x360"), "ua", "ua", False),
        "va_amip": (os.path.join(paths.CMIP6_DIR, "amip/180x360"), "va", "va", False),
        "ta_amip": (os.path.join(paths.CMIP6_DIR, "amip/180x360"), "ta", "ta", False),
        "ua_amip_piforcing": (os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360"), "ua", "ua", True),
        "va_amip_piforcing": (os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360"), "va", "va", False),
        "ta_amip_piforcing": (os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360"), "ta", "ta", True),
    }
    item = mapping.get(key)
    if item is None:
        return None, None, None, False
    base_dir, subdir, var_name, needs_zonal = item
    files = sorted(glob.glob(os.path.join(base_dir, subdir, "*.nc")))
    return files, var_name, var_name, needs_zonal


def get_period_data_for_amip_key_streamed(
    key,
    period_label,
    time_slice,
    var_aliases,
    plev=None,
    yrstart=1981,
    yrend=2014,
):
    """Build one period ensemble for AMIP-like keys by streaming member files one by one."""
    files, _, alias_key, needs_zonal = _stream_amip_member_files_for_key(key)
    if not files:
        return None

    period_members = []
    aliases = var_aliases.get(alias_key, [alias_key])
    for mid, path in enumerate(files, start=1):
        ds = None
        da = None
        period_da = None
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_detected = detect_var_name(ds, aliases)
            if var_detected is None:
                print(f"    Member skip (var not found): {os.path.basename(path)}", flush=True)
                continue
            da = _prepare_monthly_data(ds[var_detected], yrstart=yrstart, yrend=yrend, plev=plev)
            da = _ensure_member_id_dim(da, mid)
            period_da = _period_from_monthly(da, period_label, time_slice)
            if needs_zonal:
                period_da = _zonal_mean_if_lon(period_da)
            # Materialize reduced period data before closing the source file.
            period_members.append(period_da.load())
        except Exception as exc:
            print(f"    Warning: Could not stream member {os.path.basename(path)}: {exc}", flush=True)
        finally:
            _close_xarray_obj(period_da)
            _close_xarray_obj(da)
            _close_xarray_obj(ds)
            gc.collect()

    if not period_members:
        return None
    return xr.concat(period_members, dim="member_id")


def _parse_baseline_key_parts(key):
    """Return (variable, dataset_id) for filtering, e.g. ('ua','era5'), ('ta','ace2_fixed')."""
    if key == "ta_ace2_fixed":
        return "ta", "ace2_fixed"
    if key.endswith("_amip_piforcing"):
        return key.split("_", 1)[0], "amip_piforcing"
    parts = key.split("_", 1)
    if len(parts) != 2:
        return None, None
    var, rest = parts
    if var not in ("ua", "va", "ta"):
        return None, None
    return var, rest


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

    # Explicit AIMIP_KEYS imply AIMIP processing should run.
    process_aimip = bool(PROCESS_AIMIP or (aimip_keys is not None and len(aimip_keys) > 0))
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
        "domain_ts_only": bool(DOMAIN_TIMESERIES_ONLY),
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
    domain_ts_out_dir = DOMAIN_TS_OUTPUT_DIR
    os.makedirs(domain_ts_out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2014
    time_slice = slice(f"{yrstart}-01-01", f"{yrend}-12-31")
    periods = cfg["periods"]
    baseline_keys = cfg["baseline_keys"]
    domain_ts_only = cfg["domain_ts_only"]

    var_aliases = {
        "ua": ["ua", "u", "u_component_of_wind", "U"],
        "va": ["va", "v", "v_component_of_wind", "V"],
        "ta": ["ta", "t", "temperature", "T"],
    }
    normalize_member_37_keys = {
        "ua_ace2_37", "ta_ace2_37", "va_ace2_37", "ta_ace2_fixed",
        "ua_ngcm", "va_ngcm", "ta_ngcm",
    }

    print("=" * 70, flush=True)
    mode_label = "domain_timeseries only" if domain_ts_only else "pressure-level trends + climatology"
    print(f"process_trends_main_new: {mode_label}", flush=True)
    print(f"  Input (baselines): {data_dir}", flush=True)
    print(f"  Output:            {out_dir}", flush=True)
    print(f"  Domain ts output:  {domain_ts_out_dir}", flush=True)
    print("  Scope:", flush=True)
    print(f"    Periods:           {[p[0] for p in periods]}", flush=True)
    print(f"    Baseline products ({len(baseline_keys)}): {', '.join(sorted(baseline_keys))}", flush=True)
    v_str = ", ".join(sorted(cfg["variables"])) if cfg["variables"] else "(all)"
    d_str = ", ".join(sorted(cfg["datasets"])) if cfg["datasets"] else "(all)"
    print(f"    Variable filter:   {v_str}", flush=True)
    print(f"    Dataset filter:    {d_str}", flush=True)
    print(f"    Domain ts only:    {'yes' if domain_ts_only else 'no'}", flush=True)
    print(f"    AIMIP:             {'yes' if cfg['process_aimip'] else 'no'}", flush=True)
    if cfg["process_aimip"]:
        if cfg["aimip_keys"] is not None:
            print(f"    AIMIP products:    {cfg['aimip_keys']}", flush=True)
        print(f"    AIMIP variables:   {cfg['aimip_variables']}", flush=True)
        mstr = ", ".join(sorted(cfg["aimip_models"])) if cfg["aimip_models"] else "(all common)"
        print(f"    AIMIP models:      {mstr}", flush=True)
    print("=" * 70, flush=True)

    if not baseline_keys:
        print("\nNo baseline products selected; skipping baseline loop.", flush=True)
    else:
        streamed_amip_keys = {
            "ua_amip", "va_amip", "ta_amip",
            "ua_amip_piforcing", "va_amip_piforcing", "ta_amip_piforcing",
        }
        monthly_cache = {}
        for period_label, season_suffix in periods:
            print("\n" + "=" * 70, flush=True)
            print(f"BASELINES — period {period_label} ({season_suffix})", flush=True)
            print("=" * 70, flush=True)
            n_run = len(baseline_keys)
            print(f"  Products to compute this period: {n_run}", flush=True)

            for j, key in enumerate(baseline_keys, start=1):
                da = None
                out_path = os.path.join(out_dir, f"{key}_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc")
                ts_out = os.path.join(
                    domain_ts_out_dir,
                    f"{key}_{season_suffix}_domain_ts_{yrstart}_{yrend}.nc",
                )
                exp = 37 if key in normalize_member_37_keys else None
                print(f"  [{j}/{n_run}] {key}", flush=True)

                if domain_ts_only and not key.startswith("ta_"):
                    print("    Skip (domain-only mode, non-ta key).", flush=True)
                    continue
                if domain_ts_only and os.path.exists(ts_out):
                    print(f"    Skip domain ts (exists): {os.path.basename(ts_out)}", flush=True)
                    continue

                try:
                    use_cache = not domain_ts_only
                    use_streamed = key in streamed_amip_keys

                    if use_streamed:
                        loaded = None
                        print(f"    Using streamed member processing for {key}...", flush=True)
                    elif use_cache and key not in monthly_cache:
                        print(f"    Loading monthly source for {key}...", flush=True)
                        monthly_cache[key] = load_monthly_for_baseline_key(key, var_aliases, plev=PRESSURE_LEVEL)
                        loaded = monthly_cache[key]
                        if loaded is not None:
                            print(f"    Loaded dims: {dict(loaded.sizes)}", flush=True)
                        else:
                            print("    No monthly input found; trying legacy baseline file.", flush=True)
                    elif not use_cache:
                        print(f"    Loading monthly source for {key} (no-cache mode)...", flush=True)
                        loaded = load_monthly_for_baseline_key(key, var_aliases, plev=PRESSURE_LEVEL)
                        if loaded is not None:
                            print(f"    Loaded dims: {dict(loaded.sizes)}", flush=True)
                        else:
                            print("    No monthly input found; trying legacy baseline file.", flush=True)

                    if use_streamed:
                        da = get_period_data_for_amip_key_streamed(
                            key,
                            period_label,
                            time_slice,
                            var_aliases,
                            plev=PRESSURE_LEVEL,
                            yrstart=yrstart,
                            yrend=yrend,
                        )
                    else:
                        da = get_period_data_for_baseline_key(
                            key,
                            period_label,
                            monthly_cache.get(key) if use_cache else loaded,
                            data_dir,
                            time_slice,
                        )
                    if da is None:
                        print(f"    No input for {key}; skipped.", flush=True)
                        continue

                    process_baseline_array(
                        da,
                        out_path,
                        normalize_expected=exp,
                        safe_regression=(key in {"ua_ngcm", "va_ngcm", "ta_ngcm"}),
                    ) if not domain_ts_only else None

                    if key.startswith("ta_"):
                        ta_domain_ts = None
                        try:
                            ta_domain_ts = tropical_area_weighted_mean(da)
                            save_domain_timeseries(ta_domain_ts, ts_out)
                        finally:
                            _close_xarray_obj(ta_domain_ts)
                finally:
                    _close_xarray_obj(da)
                    if not domain_ts_only:
                        pass
                    else:
                        _close_xarray_obj(loaded if 'loaded' in locals() else None)
                    gc.collect()

            print(f"✓ Baselines finished: {period_label}", flush=True)
            gc.collect()

        for key, monthly_da in monthly_cache.items():
            _close_xarray_obj(monthly_da)
            monthly_cache[key] = None
        monthly_cache = None
        gc.collect()

    if cfg["process_aimip"] and cfg["aimip_variables"]:
        print("\n" + "=" * 70, flush=True)
        print("AIMIP — scanning models and writing per-model trend+clim", flush=True)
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
                        var_data = None
                        var_ts = None
                        trend_parts = []
                        clim_parts = []
                        domain_parts = []
                        aimip_done += 1
                        out_file = os.path.join(
                            out_dir,
                            f"{var_name}_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc",
                        )
                        print(
                            f"    AIMIP [{aimip_done}/{aimip_slots}] {period_label} {source_id} {var_name}",
                            flush=True,
                        )
                        ts_out = os.path.join(
                            domain_ts_out_dir,
                            f"ta_{source_id}_{season_suffix}_aimip_domain_ts_{yrstart}_{yrend}.nc",
                        )

                        if domain_ts_only and var_name != "ta":
                            print("      Skip (domain-only mode, non-ta variable).", flush=True)
                            continue
                        if domain_ts_only and var_name == "ta" and os.path.exists(ts_out):
                            print(f"      Skip domain ts (exists): {os.path.basename(ts_out)}", flush=True)
                            continue
                        if (not domain_ts_only) and os.path.exists(out_file):
                            print(f"      Skip (exists): {os.path.basename(out_file)}", flush=True)
                            continue

                        try:
                            gc.collect()
                            grid = "gr" if source_id == "ACE2-ERA5" or source_id == 'cBottle-1-3' else None
                            member_files = list_aimip_member_files(source_id, var_name, grid=grid)
                            if not member_files:
                                print("      Could not find AIMIP member files", flush=True)
                                continue

                            for mid, fpath in enumerate(member_files, start=1):
                                ds_member = None
                                var_data = None
                                var_ts = None
                                member_trend = None
                                member_clim = None
                                member_domain = None
                                try:
                                    ds_member = xr.open_dataset(fpath, engine="netcdf4", chunks={"time": 120})
                                    var_detected = detect_var_name(ds_member, var_aliases[var_name])
                                    if var_detected is None:
                                        print(f"      Member skip (var not found): {os.path.basename(fpath)}", flush=True)
                                        continue

                                    var_data = ds_member[var_detected].squeeze(drop=True)
                                    var_data = _ensure_member_id_dim(var_data, mid)
                                    if period_label == "ANN":
                                        var_ts = extract_annual_data(var_data)
                                    else:
                                        var_ts = extract_seasonal_data(var_data, season=period_label)
                                    var_ts = var_ts.sel(time=slice(yrstart, yrend))

                                    if not domain_ts_only:
                                        ts_work = var_ts
                                        if hasattr(ts_work.data, "chunks") and "time" in ts_work.dims:
                                            ts_work = ts_work.chunk({"time": -1})
                                        member_trend = linregress(ts_work, ts_work["time"], dim="time")
                                        member_clim = ts_work.mean("time")
                                        trend_parts.append(member_trend)
                                        clim_parts.append(member_clim)

                                    if var_name == "ta":
                                        member_domain = tropical_area_weighted_mean(var_ts)
                                        if member_domain is not None:
                                            domain_parts.append(member_domain)
                                finally:
                                    _close_xarray_obj(member_domain)
                                    _close_xarray_obj(member_clim)
                                    _close_xarray_obj(member_trend)
                                    _close_xarray_obj(var_ts)
                                    _close_xarray_obj(var_data)
                                    _close_xarray_obj(ds_member)
                                    gc.collect()

                            if (not domain_ts_only) and trend_parts and clim_parts:
                                trend_all = None
                                clim_all = None
                                try:
                                    trend_all = xr.concat(trend_parts, dim="member_id")
                                    clim_all = xr.concat(clim_parts, dim="member_id")
                                    _save_trend_and_clim(out_file, trend_all, clim_all)
                                finally:
                                    _close_xarray_obj(clim_all)
                                    _close_xarray_obj(trend_all)

                            if var_name == "ta" and domain_parts:
                                ta_domain_ts = None
                                try:
                                    ta_domain_ts = xr.concat(domain_parts, dim="member_id")
                                    save_domain_timeseries(ta_domain_ts, ts_out)
                                finally:
                                    _close_xarray_obj(ta_domain_ts)
                        finally:
                            for obj in trend_parts:
                                _close_xarray_obj(obj)
                            for obj in clim_parts:
                                _close_xarray_obj(obj)
                            for obj in domain_parts:
                                _close_xarray_obj(obj)
                            _close_xarray_obj(var_ts)
                            _close_xarray_obj(var_data)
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
