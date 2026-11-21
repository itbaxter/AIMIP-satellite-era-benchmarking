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
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr
from scipy.stats import linregress as _linregress
from aimip_utils import (
    detect_var_name,
    get_season, compute_zonal_mean,
)

# Keep xarray's file cache small to avoid accumulation of open file handles/memory.
xr.set_options(file_cache_maxsize=4)

# ACE2 fixed-CO2 (climatological-CO2) experiment: ua/va/ta on pressure levels.
ACE2_FIXED_PLEV_DIR = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs")

# Parallel-read tuning for the ACE2 pressure-level ensembles (~4.8 GB x 37 members
# per variable). See _load_ace2_plev_ensemble for the memory formula; defaults are
# sized for a compute node with >=32 GB.
YRSTART = int(os.environ.get("TREND_YRSTART", "1981"))
YREND = int(os.environ.get("TREND_YREND", "2014"))

ACE2_LOAD_WORKERS = int(os.environ.get("ACE2_LOAD_WORKERS", "8"))
ACE2_TIME_CHUNK = int(os.environ.get("ACE2_TIME_CHUNK", "120"))


def _linregress_safe_1d(x, y):
    """NaN-safe 1D linear regression for apply_ufunc vectorization."""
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
    """Return a plain tuple of 5 floats for vectorized apply_ufunc."""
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

    # Create a DataArray with numeric regression coordinates aligned to da_y.
    x_da = xr.DataArray(x_numeric, dims=[dim], coords={dim: da_y[dim].values})

    # Apply regression only along the selected time-like core dimension.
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

    # float32 + compression, written to a temp file and renamed into place. If the
    # job dies mid-write (these runs have been OOM-killed before), the destination
    # never appears half-written -- which matters because a truncated output would
    # be silently treated as "already done" on the next run.
    encoding = {}
    for name, var in out.data_vars.items():
        if np.issubdtype(var.dtype, np.floating):
            out[name] = var.astype("float32")
        encoding[name] = {"zlib": True, "complevel": 4, "dtype": "float32"}

    out.attrs.setdefault("source_script", os.path.basename(__file__))
    out.attrs.setdefault("source_data", ACE2_FIXED_PLEV_DIR)

    tmp_path = f"{out_path}.tmp{os.getpid()}"
    print(f"  Writing NetCDF: {out_path}", flush=True)
    try:
        out.to_netcdf(tmp_path, encoding=encoding)
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    finally:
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


def _prepare_monthly_data(da, yrstart=YRSTART, yrend=YREND):
    arr = da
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


def _load_ace2_member_zonal_mean(task):
    """Read one ACE2 member file and return its (time, lev, lat) zonal mean.

    Runs in a worker process, so it takes/returns only picklable values and does
    its own imports via the module import that spawn performs.
    """
    path, var_aliases, yrstart, yrend, time_chunk = task
    ds = None
    try:
        # The source files are uncompressed and HDF5-chunked one month at a time,
        # so any time chunk reads cleanly; time_chunk only sets the memory ceiling.
        ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": time_chunk})
        var_name = detect_var_name(ds, var_aliases)
        if var_name is None:
            return path, None, f"could not detect requested variable in {os.path.basename(path)}"

        da = _prepare_monthly_data(ds[var_name], yrstart=yrstart, yrend=yrend)
        # Reduce over longitude before materializing: the result is ~11 MB, versus
        # ~4 GB for the member's full time-sliced field.
        da = compute_zonal_mean(da).compute(scheduler="synchronous")
        return path, da, None
    except Exception as exc:
        return path, None, str(exc)
    finally:
        _close_xarray_obj(ds)
        gc.collect()


def _load_ace2_plev_ensemble(base_dir, variable, var_aliases, label,
                             yrstart=YRSTART - 1, yrend=YREND):
    """Load an ACE2 pressure-level ensemble as zonal means concatenated on member_id.

    Members are read in parallel worker processes. Reads here are pure I/O against
    uncompressed files, and netCDF4-python serializes reads behind a module-level
    lock, so processes (not threads) are what actually overlaps the I/O.

    Tunables (env):
      ACE2_LOAD_WORKERS  parallel member readers      (default 8)
      ACE2_TIME_CHUNK    months held per read buffer  (default 120)

    Peak read memory is roughly workers * time_chunk * 37 lev * 180 lat * 360 lon
    * 4 B -- about 9 GB at the defaults. Lower either value on a small node.
    """
    files = sorted(glob.glob(os.path.join(base_dir, variable, '*.nc')))
    if not files:
        print(f"  Warning: no {label} files found under {os.path.join(base_dir, variable)}")
        return None

    workers = max(1, min(ACE2_LOAD_WORKERS, len(files)))
    tasks = [(path, list(var_aliases), yrstart, yrend, ACE2_TIME_CHUNK) for path in files]
    print(
        f"  Reading {len(files)} {label} {variable} members "
        f"({workers} parallel readers, {ACE2_TIME_CHUNK}-month chunks)...",
        flush=True,
    )

    def _run_serial(todo, results):
        for idx, task in enumerate(todo, start=1):
            path, da, err = _load_ace2_member_zonal_mean(task)
            if err is not None:
                print(f"    Warning: {label} {os.path.basename(path)}: {err}", flush=True)
            else:
                results[path] = da
            print(f"    [{idx}/{len(todo)}] {os.path.basename(path)}", flush=True)

    results = {}
    if workers == 1:
        _run_serial(tasks, results)
    else:
        # "spawn" avoids inheriting open HDF5/netCDF handles, which can deadlock
        # forked children.
        ctx = multiprocessing.get_context("spawn")
        completed = 0
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                futures = {pool.submit(_load_ace2_member_zonal_mean, t): t[0] for t in tasks}
                for future in as_completed(futures):
                    completed += 1
                    path = futures[future]
                    try:
                        path, da, err = future.result()
                    except Exception as exc:
                        print(f"    Warning: {label} {os.path.basename(path)} failed: {exc}", flush=True)
                        continue
                    if err is not None:
                        print(f"    Warning: {label} {os.path.basename(path)}: {err}", flush=True)
                        continue
                    results[path] = da
                    print(f"    [{completed}/{len(files)}] {os.path.basename(path)}", flush=True)
        except Exception as exc:
            print(f"    Warning: {label} parallel read pool failed: {exc}", flush=True)

        # A dead pool fails every member at once; fall back rather than silently
        # dropping the whole product.
        missing = [t for t in tasks if t[0] not in results]
        if missing:
            print(
                f"    Retrying {len(missing)} {label} member(s) serially...",
                flush=True,
            )
            _run_serial(missing, results)

    # Rebuild in filename order so member_id ordering does not depend on which
    # worker happened to finish first.
    members = [
        results[path].expand_dims(member_id=[_extract_ace2_full_member_id(path)])
        for path in files
        if path in results
    ]
    if not members:
        return None

    return xr.concat(members, dim="member_id").sortby("member_id")


def load_ace2_fixed_plev_monthly(variable, var_aliases, base_dir=ACE2_FIXED_PLEV_DIR):
    """Load ACE2 fixed-CO2 (climatological-CO2) upper-air monthly files as a member ensemble.

    Works for ua, va and ta; each initialization date under ``base_dir/<variable>``
    becomes one member.
    """
    return _load_ace2_plev_ensemble(base_dir, variable, var_aliases, "ACE2 fixed-CO2")


def load_ace2_full_plev_monthly(variable, var_aliases, dir=os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs")):
    """Load ACE2 full-forcing upper-air monthly files as a member ensemble."""
    return _load_ace2_plev_ensemble(dir, variable, var_aliases, "ACE2 full-forcing")


def load_amip_piforcing_plev_monthly(variable, var_aliases, base_dir=os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360")):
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
                # One-year lead-in so DJF(YRSTART) has its December; the
                # complete-season filter drops the rest of the lead-in year.
                da = _prepare_monthly_data(ds[var_name], yrstart=YRSTART - 1, yrend=YREND)
                da = compute_zonal_mean(da)
                members.append(da)
                next_member_id += 1
            except Exception as exc:
                print(f"  Warning: Could not load amip-piForcing file {path}: {exc}")

    if not members:
        return None
    return xr.concat(members, dim="member_id")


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


SEASON_MONTHS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}


def extract_seasonal_complete(da, season, yrstart=YRSTART, yrend=YREND):
    """Seasonal means over [yrstart, yrend], using only complete seasons.

    DJF straddles the year boundary: DJF(Y) = Dec(Y-1) + Jan(Y) + Feb(Y). With a
    plain Jan-yrstart..Dec-yrend monthly window the first DJF is missing its
    December (2 months) and a spurious final DJF is a lone December (1 month).
    Those partial means land exactly where a linear trend has the most leverage,
    biasing the endpoints. Callers load a one-year lead-in so DJF(yrstart) is
    complete; any season still short of all three months is dropped.

    JJA/MAM/SON never straddle a year boundary and are unaffected, but go through
    the same path so every product is built identically.
    """
    if da is None:
        return None
    months = SEASON_MONTHS[season]
    sub = da.where(da["time"].dt.month.isin(months), drop=True)
    if sub.sizes.get("time", 0) == 0:
        return None

    year = sub["time"].dt.year.values.astype(int).copy()
    if season == "DJF":
        year[sub["time"].dt.month.values == 12] += 1

    uniq, counts = np.unique(year, return_counts=True)
    keep = set(uniq[(counts == len(months)) & (uniq >= yrstart) & (uniq <= yrend)].tolist())
    dropped = sorted(set(uniq.tolist()) - keep)
    if dropped:
        detail = ", ".join(
            f"{y}({int(counts[list(uniq).index(y)])}mo)" for y in dropped
            if yrstart - 1 <= y <= yrend + 1
        )
        if detail:
            print(f"      {season}: dropped incomplete/out-of-range seasons {detail}", flush=True)

    mask = np.array([y in keep for y in year])
    if not mask.any():
        return None
    sub = sub.isel(time=mask)
    sub = sub.assign_coords(season_year=("time", year[mask]))
    out = sub.groupby("season_year").mean("time")
    return out.rename({"season_year": "time"})


def extract_annual_data(da):
    """Annual mean time series (one value per calendar year) from monthly data."""
    if da is None:
        return None
    if da['time'].dt.is_month_end.all():
        annual = da.groupby("time.year").mean("time", skipna=True)
        return annual.rename({"year": "time"})
    else:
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


def build_period_bundle(period, data_dir, time_slice, ua_ace2_m, ta_ace2_m, ta_ace2_fixed_m, ua_pif_m, va_pif_m, ta_pif_m,
                        ua_ace2_fixed_m=None, va_ace2_fixed_m=None, va_ace2_m=None):
    """
    Build dict of DataArrays (yearly time index) for one period: JJA, DJF, or ANN.
    Ensemble arrays keep member_id; no ensemble mean is applied here.
    """
    b = {}
    ts = time_slice

    def from_monthly_seasonal(da, season):
        # Deliberately not sliced to `ts` first: DJF(yrstart) needs Dec(yrstart-1),
        # which that slice would remove. extract_seasonal_complete does the year
        # selection itself and keeps only whole seasons.
        if da is None:
            return None
        return extract_seasonal_complete(da, season)

    def from_monthly_annual(da):
        da = _prepare_monthly_member_ts(da, ts)
        if da is None:
            return None
        return extract_annual_data(da)

    if period == "JJA":
        b["ua_era5"] = _open_baseline_field(data_dir, "ua_era5_jja.nc", "u", ts)
        b["ua_amip"] = _open_baseline_field(data_dir, "ua_amip_jja.nc", "ua", ts)
        b["ua_ngcm"] = _open_baseline_field(data_dir, "ua_ngcm_jja.nc", "u_component_of_wind", ts)
        b["va_era5"] = _open_baseline_field(data_dir, "va_era5_jja.nc", "v", ts)
        b["va_amip"] = _open_baseline_field(data_dir, "va_amip_jja.nc", "va", ts)
        b["va_ace2"] = _open_baseline_field(data_dir, "va_ace2.jja.nc", "V", ts)
        b["va_ngcm"] = _open_baseline_field(data_dir, "va_ngcm_jja.nc", "v_component_of_wind", ts)
        b["ta_era5"] = _open_baseline_field(data_dir, "ta_era5_jja.nc", "t", ts)
        b["ta_amip"] = _open_baseline_field(data_dir, "ta_amip_jja.nc", "ta", ts)
        b["ta_ngcm"] = _open_baseline_field(data_dir, "ta_ngcm_jja.nc", "temperature", ts)
        b["ua_ace2_37"] = from_monthly_seasonal(ua_ace2_m, "JJA")
        b["va_ace2_37"] = from_monthly_seasonal(va_ace2_m, "JJA")
        b["ta_ace2_37"] = from_monthly_seasonal(ta_ace2_m, "JJA")
    elif period == "DJF":
        b["ua_era5"] = _open_baseline_field(data_dir, "ua_era5.nc", "u", ts)
        b["ua_amip"] = _open_baseline_field(data_dir, "ua_amip.nc", "ua", ts)
        b["ua_ngcm"] = _open_baseline_field(data_dir, "ua_ngcm.nc", "u_component_of_wind", ts)
        b["va_era5"] = _open_baseline_field(data_dir, "va_era5.nc", "v", ts)
        b["va_amip"] = _open_baseline_field(data_dir, "va_amip.nc", "va", ts)
        b["va_ace2"] = _open_baseline_field(data_dir, "va_ace2.nc", "V", ts)
        b["va_ngcm"] = _open_baseline_field(data_dir, "va_ngcm.nc", "v_component_of_wind", ts)
        b["ta_era5"] = _open_baseline_field(data_dir, "ta_era5_djf.nc", "t", ts)
        b["ta_amip"] = _open_baseline_field(data_dir, "ta_amip.nc", "ta", ts)
        b["ta_ngcm"] = _open_baseline_field(data_dir, "ta_ngcm.nc", "temperature", ts)
        b["ua_ace2_37"] = from_monthly_seasonal(ua_ace2_m, "DJF")
        b["va_ace2_37"] = from_monthly_seasonal(va_ace2_m, "DJF")
        b["ta_ace2_37"] = from_monthly_seasonal(ta_ace2_m, "DJF")
    else:  # ANN — monthly inputs → annual means
        b["ua_era5"] = extract_annual_data(_open_baseline_field(data_dir, "ua_era5.nc", "u", ts))
        b["ua_amip"] = extract_annual_data(_open_baseline_field(data_dir, "ua_amip.nc", "ua", ts))
        b["ua_ngcm"] = extract_annual_data(_open_baseline_field(data_dir, "ua_ngcm.nc", "u_component_of_wind", ts))
        b["va_era5"] = extract_annual_data(_open_baseline_field(data_dir, "va_era5.nc", "v", ts))
        b["va_amip"] = extract_annual_data(_open_baseline_field(data_dir, "va_amip.nc", "va", ts))
        b["va_ace2"] = extract_annual_data(_open_baseline_field(data_dir, "va_ace2.nc", "V", ts))
        b["va_ngcm"] = extract_annual_data(_open_baseline_field(data_dir, "va_ngcm.nc", "v_component_of_wind", ts))
        b["ta_era5"] = extract_annual_data(_open_baseline_field(data_dir, "ta_era5.nc", "t", ts))
        b["ta_amip"] = extract_annual_data(_open_baseline_field(data_dir, "ta_amip.nc", "ta", ts))
        b["ta_ngcm"] = extract_annual_data(_open_baseline_field(data_dir, "ta_ngcm.nc", "temperature", ts))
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


def process_baseline_array(ts_da, out_path, normalize_expected=None):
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
        # Keep regression lazy; ensure a single chunk along the time-like regression axis.
        ts_work = ts_da
        if "time" in ts_work.dims:
            reg_dim = "time"
        elif "year" in ts_work.dims:
            reg_dim = "year"
        else:
            raise ValueError(f"No time-like dimension found for regression in dims={ts_work.dims}")

        if hasattr(ts_work.data, "chunks") and reg_dim in ts_work.dims:
            ts_work = ts_work.chunk({reg_dim: -1})
        trend_ds = linregress(ts_work, ts_work[reg_dim], dim=reg_dim)
        clim_da = ts_work.mean(reg_dim)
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
    if not files:
        return None

    members = []
    for mid, path in enumerate(files, start=1):
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            members.append(ds.expand_dims(member_id=[mid]))
        except Exception as exc:
            print(f"    Warning: could not load member {path}: {exc}", flush=True)

    if not members:
        return None

    return xr.concat(members, dim="member_id", data_vars="minimal",
                     coords="minimal", compat="override", combine_attrs="override")


ALL_BASELINE_KEYS = [
    "ua_era5", "ua_amip", "ua_ace2_37", "va_ace2_37", "ua_ngcm",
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
# This script writes ZONAL-MEAN (lat x plev) products, which is what the fig1
# scripts read. Spatial (lat x lon) products of the same name are produced by
# process_trends_main_plevs.py and live in plev_trends -- keeping the two
# families in separate trees avoids same-name/different-shape collisions.
OUTPUT_DIR = os.environ.get(
    "TREND_OUTPUT_DIR",
    os.path.join(paths.AIMIP_DIR, "data/main_trends"),
)

# Baselines: either set BASELINE_KEYS to an explicit list, or leave None and use
# PROCESS_VARIABLES + PROCESS_DATASETS to filter ALL_BASELINE_KEYS.
# Comma-separated TREND_BASELINE_KEYS lets one variable be processed per
# process, which is how this is run when memory is tight (each ACE2 ensemble
# is ~0.5 GB in memory once zonal-meaned).
BASELINE_KEYS = [
    k.strip() for k in os.environ.get(
        "TREND_BASELINE_KEYS", "ua_ace2_fixed,va_ace2_fixed,ta_ace2_fixed"
    ).split(",") if k.strip()
]  # e.g. ["ua_era5", "ta_amip", "ta_era5"]
PROCESS_VARIABLES = frozenset({"ua", "va", "ta"})  # e.g. frozenset({"ua", "ta"}) — None = all variables
# Dataset ids: era5, amip, ace2_37, ngcm, ace2 (va_ace2 only), ace2_fixed, amip_piforcing
PROCESS_DATASETS = ({"era5", "ace2_37","ace2_fixed", "amip_piforcing", "amip"})  # e.g. frozenset({"era5", "amip"}) — None = all datasets

PROCESS_AIMIP = False
AIMIP_KEYS = ["ta_aimip"]  # e.g. ["ua_aimip", "ta_aimip"]
AIMIP_MODELS = ({'ACE2-ERA5','NeuralGCM','NeuralGCM-HRD','ArchesWeather','ArchesWeatherGen','MD-1p5','cBottle-1-3'})  # e.g. frozenset({"ACE2-ERA5", "NeuralGCM"}) — None = all common models

# None = run ALL_PERIODS; else a non-empty list of (label, file_suffix) tuples
PERIODS = [("JJA", "jja"), ("DJF", "djf")]  # e.g. [("JJA", "jja"), ("DJF", "djf")]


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


def baseline_output_path(out_dir, key, season_suffix, yrstart, yrend):
    return os.path.join(out_dir, f"{key}_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc")


def pending_baseline_keys(baseline_keys, periods, out_dir, yrstart, yrend):
    """Keys that still have at least one period output missing.

    Reading an ensemble costs minutes of I/O per variable, so resolve which
    products are actually outstanding before deciding what to load -- otherwise a
    rerun re-reads everything only to skip every write.
    """
    pending = []
    for key in baseline_keys:
        for _label, season_suffix in periods:
            if not os.path.exists(baseline_output_path(out_dir, key, season_suffix, yrstart, yrend)):
                pending.append(key)
                break
    return pending


def monthly_inputs_for_baseline_keys(keys):
    """Which lazy-loaded monthly ensembles are required for the given baseline keys."""
    flags = {
        "ua_ace2_37": False,
        "va_ace2_37": False,
        "ta_ace2_37": False,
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

    if PERIODS is not None:
        if not PERIODS:
            raise ValueError("PERIODS must be None (all) or a non-empty list of (label, suffix) tuples.")
        periods = list(PERIODS)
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

    base_dir = paths.AIMIP_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, "../process_AI/data"))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    yrstart = YRSTART
    yrend = YREND
    time_slice = slice(f"{yrstart}-01-01", f"{yrend}-12-31")
    periods = cfg["periods"]
    requested_keys = cfg["baseline_keys"]

    # Drop keys whose outputs already exist so their inputs are never read.
    baseline_keys = pending_baseline_keys(requested_keys, periods, out_dir, yrstart, yrend)
    already_done = [k for k in requested_keys if k not in baseline_keys]

    var_aliases = {
        "ua": ["ua", "u", "u_component_of_wind", "U"],
        "va": ["va", "v", "v_component_of_wind", "V"],
        "ta": ["ta", "t", "temperature", "T"],
    }
    normalize_member_37_keys = {
        "ua_ace2_37", "va_ace2_37", "ta_ace2_37",
        "ua_ace2_fixed", "va_ace2_fixed", "ta_ace2_fixed",
        "ua_ngcm", "va_ngcm", "ta_ngcm",
    }

    print("=" * 70, flush=True)
    print("process_trends_main_new: pressure-level trends + climatology", flush=True)
    print(f"  Input (baselines): {data_dir}", flush=True)
    print(f"  Output:            {out_dir}", flush=True)
    print("  Scope:", flush=True)
    print(f"    Periods:           {[p[0] for p in periods]}", flush=True)
    print(f"    Baseline products ({len(baseline_keys)}): {', '.join(sorted(baseline_keys))}", flush=True)
    if already_done:
        print(
            f"    Already complete ({len(already_done)}, inputs not read): "
            f"{', '.join(sorted(already_done))}",
            flush=True,
        )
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

    ua_ace2_37 = va_ace2_37 = ta_ace2_37 = None
    ua_ace2_fixed = va_ace2_fixed = ta_ace2_fixed = None
    ua_amip_piforcing = va_amip_piforcing = ta_amip_piforcing = None

    if need["ua_ace2_37"] or need["va_ace2_37"] or need["ta_ace2_37"]:
        print("\nLoading ACE2-37 monthly zonal-mean plev ensembles (as needed)...", flush=True)
        if need["ua_ace2_37"]:
            ua_ace2_37 = load_ace2_full_plev_monthly("ua", var_aliases["ua"])
            print(
                f"  ua_ace2_37: {'dims=' + str(dict(ua_ace2_37.sizes)) if ua_ace2_37 is not None else 'missing'}",
                flush=True,
            )
        if need["va_ace2_37"]:
            va_ace2_37 = load_ace2_full_plev_monthly("va", var_aliases["va"])
            print(
                f"  va_ace2_37: {'dims=' + str(dict(va_ace2_37.sizes)) if va_ace2_37 is not None else 'missing'}",
                flush=True,
            )
        if need["ta_ace2_37"]:
            ta_ace2_37 = load_ace2_full_plev_monthly("ta", var_aliases["ta"])
            print(
                f"  ta_ace2_37: {'dims=' + str(dict(ta_ace2_37.sizes)) if ta_ace2_37 is not None else 'missing'}",
                flush=True,
            )
    else:
        print("\nSkipping ACE2-37 ensemble load (not in baseline selection).", flush=True)

    if need["ua_ace2_fixed"] or need["va_ace2_fixed"] or need["ta_ace2_fixed"]:
        print("\nLoading ACE2 fixed-CO2 monthly zonal-mean plev ensembles (as needed)...", flush=True)
        if need["ua_ace2_fixed"]:
            ua_ace2_fixed = load_ace2_fixed_plev_monthly("ua", var_aliases["ua"])
            print(
                f"  ua_ace2_fixed: {'dims=' + str(dict(ua_ace2_fixed.sizes)) if ua_ace2_fixed is not None else 'missing'}",
                flush=True,
            )
        if need["va_ace2_fixed"]:
            va_ace2_fixed = load_ace2_fixed_plev_monthly("va", var_aliases["va"])
            print(
                f"  va_ace2_fixed: {'dims=' + str(dict(va_ace2_fixed.sizes)) if va_ace2_fixed is not None else 'missing'}",
                flush=True,
            )
        if need["ta_ace2_fixed"]:
            ta_ace2_fixed = load_ace2_fixed_plev_monthly("ta", var_aliases["ta"])
            print(
                f"  ta_ace2_fixed: {'dims=' + str(dict(ta_ace2_fixed.sizes)) if ta_ace2_fixed is not None else 'missing'}",
                flush=True,
            )
    else:
        print("\nSkipping ACE2 fixed-CO2 load (not in baseline selection).", flush=True)

    if need["ua_amip_piforcing"] or need["va_amip_piforcing"] or need["ta_amip_piforcing"]:
        print("\nLoading amip-piForcing monthly ensembles (as needed)...", flush=True)
        if need["ua_amip_piforcing"]:
            ua_amip_piforcing = load_amip_piforcing_plev_monthly("ua", var_aliases["ua"])
            print(
                f"  ua_amip_piforcing: {'dims=' + str(dict(ua_amip_piforcing.sizes))}",
                flush=True,
            )
        if need["va_amip_piforcing"]:
            va_amip_piforcing = load_amip_piforcing_plev_monthly("va", var_aliases["va"])
            print(
                f"  va_amip_piforcing: {'dims=' + str(dict(va_amip_piforcing.sizes)) if va_amip_piforcing else 'missing'}",
                flush=True,
            )
        if need["ta_amip_piforcing"]:
            ta_amip_piforcing = load_amip_piforcing_plev_monthly("ta", var_aliases["ta"])
            print(
                f"  ta_amip_piforcing: {'dims=' + str(dict(ta_amip_piforcing.sizes))}",
                flush=True,
            )
    else:
        print("\nSkipping amip-piForcing ensemble load (not in baseline selection).", flush=True)

    if not baseline_keys:
        if already_done:
            print("\nAll requested baseline products already exist; nothing to load.", flush=True)
        else:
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
                ta_ace2_37,
                ta_ace2_fixed,
                ua_amip_piforcing,
                va_amip_piforcing,
                ta_amip_piforcing,
                ua_ace2_fixed,
                va_ace2_fixed,
                va_ace2_37,
            )
            to_run = [k for k in baseline_keys if bundle.get(k) is not None]
            skipped_sel = [k for k in baseline_keys if bundle.get(k) is None]
            if skipped_sel:
                print(f"  No input for (skipped): {', '.join(skipped_sel)}", flush=True)
            n_run = len(to_run)
            print(f"  Products to compute this period: {n_run}", flush=True)

            for j, key in enumerate(to_run, start=1):
                da = bundle[key]
                out_path = baseline_output_path(out_dir, key, season_suffix, yrstart, yrend)
                exp = 37 if key in normalize_member_37_keys else None
                print(f"  [{j}/{n_run}] {key}", flush=True)
                process_baseline_array(da, out_path, normalize_expected=exp)
                _close_xarray_obj(da)
                bundle[key] = None
                gc.collect()

            print(f"✓ Baselines finished: {period_label}", flush=True)
            bundle = None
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
                        ds = None
                        var_data = None
                        var_ts = None
                        aimip_done += 1
                        out_file = os.path.join(
                            out_dir,
                            f"{var_name}_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc",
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

                            var_data = compute_zonal_mean(ds, var_name=var_detected)
                            # Drop singleton dimensions early to reduce graph size.
                            var_data = var_data.squeeze(drop=True)
                            if period_label == "ANN":
                                var_ts = extract_annual_data(var_data)
                            else:
                                var_ts = extract_seasonal_data(var_data, season=period_label)
                            var_ts = var_ts.sel(time=slice(yrstart, yrend))
                            process_baseline_array(var_ts, out_file)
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
