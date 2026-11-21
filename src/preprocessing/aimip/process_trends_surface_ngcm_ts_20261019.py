# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
# 2026-10-19 copy B: as process_trends_surface_ngcm_20261019.py but full-span 1978-2024 tas series (Fig 1 reads it under the _1981_2020 name).
# time series, NeuralGCM and NeuralGCM-HRD only. Run by /project/tas1/itbaxter/aimip/tools/ngcm_remake_20261019.sh.
import os
import glob
import numpy as np
import xarray as xr
import re
from scipy.stats import linregress as _linregress
from aimip_utils import (
    detect_var_name,
    get_season,
    compute_trend,  
)
import xesmf as xe

try:
    import regionmask
    REGIONMASK_AVAILABLE = True
except ImportError:
    REGIONMASK_AVAILABLE = False
    print("Warning: regionmask not available. Land/ocean masks will not be computed.")

try:
    import healpy as hp
    import easygems.remap as egr
    import easygems.healpix as egh
    HEALPIX_AVAILABLE = True
except ImportError:
    try:
        import healpix as hp
        import easygems.remap as egr
        import easygems.healpix as egh
        HEALPIX_AVAILABLE = True
    except ImportError:
        HEALPIX_AVAILABLE = False
        print("Warning: healpix/healpy/easygems not available, cBottle remapping will be skipped")

def linregress(da_y, da_x, dim=None):
    if dim is None:
        dim = [d for d in da_y.dims if d in da_x.dims][0]

    # Convert time coordinate to numeric values (suitable for scipy linregress)
    x_values = da_x if isinstance(da_x, np.ndarray) else np.asarray(da_x)
    
    # Handle different time types
    try:
        if np.issubdtype(x_values.dtype, np.datetime64):
            # Convert datetime64 to numeric (days since epoch)
            x_numeric = (x_values - np.datetime64('1970-01-01T00:00:00', 'ns')) / np.timedelta64(1, 'D')
        else:
            # Try to handle cftime objects
            try:
                # For cftime objects, calculate days from start
                x_numeric = np.array([(t - x_values[0]).days for t in x_values], dtype=float)
            except:
                # Fallback: already numeric
                x_numeric = np.array(x_values, dtype=float)
    except:
        # If all else fails, use index
        x_numeric = np.arange(len(x_values), dtype=float)

    # Create a DataArray with the numeric time values using the same dimension as da_y
    x_da = xr.DataArray(x_numeric, dims=[dim])

    slope, intercept, r, p, stderr = xr.apply_ufunc(
        _linregress,
        x_da,
        da_y,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], [], [], [], []],
        vectorize=True,
        dask="allowed",
    )
    print(slope.mean().values)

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

def _regrid(ds, target_grid):
    regridder = xe.Regridder(ds, target_grid, method='bilinear', reuse_weights=True)
    return regridder(ds)

def _save_trend_and_clim(out_path, trend_ds, climatology_da):
    if os.path.exists(out_path):
        print(f"File already exists: {out_path}")
    else:
        out = trend_ds.copy()
        out["climatology"] = climatology_da
        out.to_netcdf(out_path)

def _find_coord_like(ds, names):
    for name in names:
        if name in ds.coords:
            return ds[name]
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None


def _add_latlon_to_dlesym(ds, nside=64):
    """Attach lat/lon to DLESyM face-height-width fields and stack to a cell dimension."""
    if not HEALPIX_AVAILABLE:
        print("  Warning: healpix not available; cannot add DLESyM lat/lon coordinates")
        return ds

    required_dims = {'face', 'width', 'height'}
    if not required_dims.issubset(ds.dims):
        return ds

    face_dim = 'face'
    width_dim = 'width'
    height_dim = 'height'

    if ds.sizes[face_dim] != 12 or ds.sizes[width_dim] != nside or ds.sizes[height_dim] != nside:
        print("  Warning: Unexpected DLESyM grid shape; skipping lat/lon attachment")
        return ds

    face_coord, y_coord, x_coord = xr.broadcast(ds[face_dim], ds[height_dim], ds[width_dim])

    def _part1by1(values):
        values = np.asarray(values, dtype=np.int64)
        values = (values | (values << 16)) & 0x0000FFFF0000FFFF
        values = (values | (values << 8)) & 0x00FF00FF00FF00FF
        values = (values | (values << 4)) & 0x0F0F0F0F0F0F0F0F
        values = (values | (values << 2)) & 0x3333333333333333
        values = (values | (values << 1)) & 0x5555555555555555
        return values

    x_vals = x_coord.values.astype(np.int64)
    y_vals = y_coord.values.astype(np.int64)
    face_vals = face_coord.values.astype(np.int64)
    ipix_nest = face_vals * (nside * nside) + _part1by1(x_vals) + (_part1by1(y_vals) << 1)
    ipix = hp.nest2ring(nside, ipix_nest)
    lon, lat = hp.pix2ang(nside, ipix, lonlat=True, nest=False)

    lon = lon[:, ::-1, ::-1]
    lat = lat[:, ::-1, ::-1]

    ds_out = ds.copy()
    ds_out['lon'] = xr.DataArray(lon, dims=[face_dim, width_dim, height_dim])
    ds_out['lat'] = xr.DataArray(lat, dims=[face_dim, width_dim, height_dim])
    ds_out['i'] = xr.DataArray(ipix, dims=[face_dim, width_dim, height_dim])
    ds_out = ds_out.set_coords(['lon', 'lat', 'i'])
    ds_out = ds_out.stack({'cell': [face_dim, width_dim, height_dim]})
    ds_out = ds_out.sortby('i')
    ds_out = ds_out.swap_dims({'cell': 'i'})
    ds_out = ds_out.drop_vars(['cell', face_dim, width_dim, height_dim], errors='ignore')
    return ds_out

def _remap_healpix_to_latlon(ds, var_name=None):
    """
    Remap healpix data to regular lat/lon grid, handling time and member_id dimensions.
    """
    if not HEALPIX_AVAILABLE:
        print(f"  Cannot remap healpix data: easygems not installed")
        return None
    
    try:
        # Find the data variable
        if var_name is None or var_name not in ds.data_vars:
            # Try to detect it
            for v in ["slope", "polyfit_coefficients", "tas", "huss", "pr", "trend"]:
                if v in ds.data_vars:
                    var_name = v
                    break
            else:
                var_name = list(ds.data_vars)[0] if ds.data_vars else None
        
        if var_name is None:
            print(f"  No variable found to remap")
            return None
            
        data = ds[var_name]
        if var_name == "polyfit_coefficients" and "degree" in data.dims:
            data = data.sel(degree=1, drop=True)
        
        # Healpix parameters
        order = zoom = 6
        nside = hp.order2nside(order)
        pixels = np.arange(hp.nside2npix(nside))
        hp_lon, hp_lat = hp.pix2ang(nside=nside, ipix=pixels, lonlat=True, nest=True)
        
        # Create target lat/lon grid
        target_lon = np.arange(-180, 180, 1.0)
        target_lat = np.arange(-89.5, 90.0, 1.0)
        lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)
        
        # Compute weights
        src_lon = _find_coord_like(ds, ["longitude", "lon", "clon"])
        src_lat = _find_coord_like(ds, ["latitude", "lat", "clat"])
        if src_lon is None or src_lat is None:
            print(f"  Cannot find longitude/latitude in dataset")
            return None
        
        weights = egr.compute_weights_delaunay(
            points=(src_lon, src_lat),
            xi=(lon_grid.ravel(), lat_grid.ravel())
        )
        
        # Handle different dimension combinations
        has_time = 'time' in data.dims
        has_member = 'member_id' in data.dims
        
        if has_time and has_member:
            # Both time and member_id: nested loop
            times = data['time'].values
            members = data['member_id'].values
            remapped_list = []
            for t in times:
                member_slices = []
                for m in members:
                    data_slice = data.sel(time=t, member_id=m)
                    remapped = egr.apply_weights(data_slice, **weights)
                    member_slices.append(np.asarray(remapped).reshape(lat_grid.shape))
                remapped_list.append(np.stack(member_slices))
            remapped = np.stack(remapped_list)
            # Shape: (time, member_id, lat, lon)
            remapped_da = xr.DataArray(
                remapped,
                coords={'time': times, 'member_id': members, 'lat': target_lat, 'lon': target_lon},
                dims=['time', 'member_id', 'lat', 'lon']
            )
        elif has_member:
            # Only member_id: loop over members
            members = data['member_id'].values
            remapped_list = []
            for m in members:
                data_slice = data.sel(member_id=m)
                remapped = egr.apply_weights(data_slice, **weights)
                remapped_list.append(np.asarray(remapped).reshape(lat_grid.shape))
            remapped = np.stack(remapped_list)
            # Shape: (member_id, lat, lon)
            remapped_da = xr.DataArray(
                remapped,
                coords={'member_id': members, 'lat': target_lat, 'lon': target_lon},
                dims=['member_id', 'lat', 'lon']
            )
        elif has_time:
            # Only time: loop over time steps
            times = data['time'].values
            remapped_list = []
            for t in times:
                data_t = data.sel(time=t)
                remapped_t = egr.apply_weights(data_t, **weights)
                remapped_list.append(np.asarray(remapped_t).reshape(lat_grid.shape))
            remapped = np.stack(remapped_list)
            # Shape: (time, lat, lon)
            remapped_da = xr.DataArray(
                remapped,
                coords={'time': times, 'lat': target_lat, 'lon': target_lon},
                dims=['time', 'lat', 'lon']
            )
        else:
            # No time or member dimensions: simple case
            remapped = egr.apply_weights(data, **weights)
            remapped_2d = np.asarray(remapped).reshape(lat_grid.shape)
            remapped_da = xr.DataArray(
                remapped_2d,
                coords={'lat': target_lat, 'lon': target_lon},
                dims=['lat', 'lon']
            )
        
        # Create new dataset with proper variable name
        new_ds = xr.Dataset({var_name: remapped_da})
        
        # Handle p variable if present (remap using same logic)
        if 'p' in ds.data_vars:
            p_data = ds['p']
            p_has_time = 'time' in p_data.dims
            p_has_member = 'member_id' in p_data.dims
            
            if p_has_time and p_has_member:
                p_times = p_data['time'].values
                p_members = p_data['member_id'].values
                p_remapped_list = []
                for t in p_times:
                    p_member_slices = []
                    for m in p_members:
                        p_slice = p_data.sel(time=t, member_id=m)
                        p_remapped = egr.apply_weights(p_slice, **weights)
                        p_member_slices.append(np.asarray(p_remapped).reshape(lat_grid.shape))
                    p_remapped_list.append(np.stack(p_member_slices))
                p_remapped = np.stack(p_remapped_list)
                new_ds['p'] = xr.DataArray(
                    p_remapped,
                    coords={'time': p_times, 'member_id': p_members, 'lat': target_lat, 'lon': target_lon},
                    dims=['time', 'member_id', 'lat', 'lon']
                )
            elif p_has_member:
                p_members = p_data['member_id'].values
                p_remapped_list = []
                for m in p_members:
                    p_slice = p_data.sel(member_id=m)
                    p_remapped = egr.apply_weights(p_slice, **weights)
                    p_remapped_list.append(np.asarray(p_remapped).reshape(lat_grid.shape))
                p_remapped = np.stack(p_remapped_list)
                new_ds['p'] = xr.DataArray(
                    p_remapped,
                    coords={'member_id': p_members, 'lat': target_lat, 'lon': target_lon},
                    dims=['member_id', 'lat', 'lon']
                )
            elif p_has_time:
                p_times = p_data['time'].values
                p_remapped_list = []
                for t in p_times:
                    p_t = p_data.sel(time=t)
                    p_remapped_t = egr.apply_weights(p_t, **weights)
                    p_remapped_list.append(np.asarray(p_remapped_t).reshape(lat_grid.shape))
                p_remapped = np.stack(p_remapped_list)
                new_ds['p'] = xr.DataArray(
                    p_remapped,
                    coords={'time': p_times, 'lat': target_lat, 'lon': target_lon},
                    dims=['time', 'lat', 'lon']
                )
            else:
                p_remapped = egr.apply_weights(p_data, **weights)
                p_remapped_2d = np.asarray(p_remapped).reshape(lat_grid.shape)
                new_ds['p'] = xr.DataArray(
                    p_remapped_2d,
                    coords={'lat': target_lat, 'lon': target_lon},
                    dims=['lat', 'lon']
                )
        
        return new_ds
        
    except Exception as e:
        print(f"  Error remapping healpix data: {e}")
        import traceback
        traceback.print_exc()
        return None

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
    """
    Extract annual mean data from a DataArray.
    
    Parameters:
    -----------
    da : xr.DataArray
        Input data with time dimension (typically monthly means)
    
    Returns:
    --------
    xr.DataArray with annual means
    """
    # Group by year and compute annual mean
    annual_mean = da.groupby('time.year').mean('time')
    # Rename 'year' back to 'time' for consistency
    annual_mean = annual_mean.rename({'year': 'time'})
    return annual_mean


def _prepare_monthly_data(da, yrstart=None, yrend=None):
    """Standardize monthly data to use a proper time coordinate and optional time slice."""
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

    # Drop duplicate time steps (can arise when multiple files overlap)
    if "time" in arr.dims:
        _, unique_idx = np.unique(arr["time"].values, return_index=True)
        if len(unique_idx) < arr.sizes["time"]:
            arr = arr.isel(time=unique_idx)

    if yrstart is not None or yrend is not None:
        start = None if yrstart is None else f"{yrstart}-01-01"
        end = None if yrend is None else f"{yrend}-12-31"
        arr = arr.sel(time=slice(start, end))

    return arr


def prepare_ace2_fixed_monthly(da, yrstart=None, yrend=None):
    """Convert ACE2 fixed 6-hourly data to monthly means and standardize dims."""
    arr = da

    if "sample" in arr.dims and "member_id" not in arr.dims:
        arr = arr.rename({"sample": "member_id"})

    if "valid_time" in arr.coords:
        vt = arr["valid_time"]
        if "member_id" in vt.dims:
            vt = vt.isel(member_id=0)
        arr = arr.assign_coords(time=vt)
    elif "time" not in arr.coords:
        raise ValueError("ACE2 fixed data needs either valid_time or time coordinate")

    arr = arr.sortby("time")
    arr = arr.resample(time="MS").mean(skipna=True)

    if yrstart is not None or yrend is not None:
        start = None if yrstart is None else f"{yrstart}-01-01"
        end = None if yrend is None else f"{yrend}-12-31"
        arr = arr.sel(time=slice(start, end))

    return arr


def _convert_precip_mm_to_m(da):
    units = str(da.attrs.get("units", "")).strip().lower()
    if units == "mm":
        out = da / 1000.0
        out.attrs.update(da.attrs)
        out.attrs["units"] = "m"
        return out
    return da


def _convert_pressure_to_pa(da):
    units = str(da.attrs.get("units", "")).strip().lower()
    if units in {"millibars", "millibar", "mbar", "mb", "hpa"}:
        out = da * 100.0
        out.attrs.update(da.attrs)
        out.attrs["units"] = "Pa"
        return out
    return da


def _load_single_field_dataset(path, var_aliases, chunks=None, unit_converter=None):
    if chunks is None:
        chunks = {"time": 120}

    ds = xr.open_dataset(path, chunks=chunks)
    if 'valid_time' in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    var_name = detect_var_name(ds, var_aliases)
    if var_name is None:
        raise ValueError(f"Could not detect variable in {path}")

    da = _prepare_monthly_data(ds[var_name])
    if unit_converter is not None:
        da = unit_converter(da)
    return da


def _concat_members(members):
    """Concatenate members while tolerating non-shared auxiliary coordinates."""
    if not members:
        raise ValueError("Cannot concatenate empty member list")
    return xr.concat(
        members,
        dim="member_id",
        coords="minimal",
        compat="override",
        join="outer",
    )


def load_ace2_full_monthly(var_aliases):
    """Load ACE2 full-forcing monthly files as a member ensemble."""
    files = sorted(glob.glob(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/*/monthly_mean_predictions.nc")))
    members = []

    for member_id, path in enumerate(files, start=1):
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue

            da = _prepare_monthly_data(ds[var_name])
            members.append(da.expand_dims(member_id=[member_id]))
        except Exception as exc:
            print(f"  Warning: Could not load ACE2 full-forcing file {path}: {exc}")

    if not members:
        return None

    return xr.concat(members, dim="member_id")

def load_ace2_fixedco2_monthly(var_aliases):
    """Load ACE2 full-forcing monthly files as a member ensemble."""
    files = sorted(glob.glob(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/1980-*/monthly_mean_predictions.nc")))
    members = []

    for member_id, path in enumerate(files, start=1):
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue

            da = _prepare_monthly_data(ds[var_name])
            members.append(da.expand_dims(member_id=[member_id]))
        except Exception as exc:
            print(f"  Warning: Could not load ACE2 full-forcing file {path}: {exc}")

    if not members:
        return None

    return xr.concat(members, dim="member_id")

def load_amip_monthly(variable, var_aliases):
    """Load AMIP monthly data from mixed-resolution folders and layouts."""
    candidate_variables = [variable]
    if variable == 'ps':
        candidate_variables.append('psl')

    # AMIP files are stored in mixed folder layouts in this workspace:
    #   - {res}/{var}/Amon/*.nc
    #   - {res}/{var}/*.nc
    # so we search both patterns for each resolution.

    for resolution in ['121x240', '192x288', '180x360', '64x128']:
        members = []
        next_member_id = 1

        for candidate_var in candidate_variables:
            files = []
            files.extend(sorted(glob.glob(os.path.join(paths.CMIP6_DIR, f"amip/{resolution}/{candidate_var}/Amon/*.nc"))))
            files.extend(sorted(glob.glob(os.path.join(paths.CMIP6_DIR, f"amip/{resolution}/{candidate_var}/*.nc"))))
            # Deduplicate while preserving order
            files = list(dict.fromkeys(files))
            if not files:
                continue

            for path in files:
                try:
                    ds = xr.open_dataset(path, chunks={"time": 120})
                    var_name = detect_var_name(ds, var_aliases)
                    if var_name is None:
                        print(f"  Warning: Could not detect {variable} in AMIP file {path}")
                        continue

                    da = ds[var_name].reset_coords(drop=True)
                    da = _prepare_monthly_data(da, yrstart=1979)
                    # Multiply pr by 86400 for correct units
                    if variable == 'pr':
                        da = da * 86400
                        da.attrs['units'] = 'kg m-2 day-1'
                    if "member_id" in da.dims:
                        da = _normalize_member_ids(da)
                        n_members = da.sizes["member_id"]
                        da = da.assign_coords(member_id=np.arange(next_member_id, next_member_id + n_members))
                        next_member_id += n_members
                    else:
                        da = da.expand_dims(member_id=[next_member_id])
                        next_member_id += 1

                    members.append(da)
                except Exception as exc:
                    print(f"  Warning: Could not load AMIP file {path}: {exc}")

        if members:
            print(f"Loaded AMIP {variable} from {resolution} with {next_member_id - 1} members")
            return _concat_members(members)

    print(f"Warning: No AMIP files found for variable {variable}")
    return None


# --- AMIP-piForcing loader (mirrors AMIP logic, fixed path) ---
def load_amip_piforcing_monthly(variable, var_aliases):
    """Load amip-piForcing monthly data from fixed 180x360 layout."""
    candidate_variables = [variable]
    if variable == 'ps':
        candidate_variables.append('psl')

    members = []
    next_member_id = 1
    for candidate_var in candidate_variables:
        files = sorted(glob.glob(os.path.join(paths.CMIP6_DIR, f"amip-piForcing/180x360/{candidate_var}/*.nc")))
        if not files:
            continue
        for path in files:
            try:
                ds = xr.open_dataset(path, chunks={"time": 120})
                var_name = detect_var_name(ds, var_aliases)
                if var_name is None:
                    print(f"  Warning: Could not detect {variable} in amip-piForcing file {path}")
                    continue
                da = ds[var_name].reset_coords(drop=True)
                da = _prepare_monthly_data(da, yrstart=1979)
                # Multiply pr by 86400 for correct units
                if variable == 'pr':
                    da = da * 86400
                    da.attrs['units'] = 'kg m-2 day-1'
                if "member_id" in da.dims:
                    da = _normalize_member_ids(da)
                    n_members = da.sizes["member_id"]
                    da = da.assign_coords(member_id=np.arange(next_member_id, next_member_id + n_members))
                    next_member_id += n_members
                else:
                    da = da.expand_dims(member_id=[next_member_id])
                    next_member_id += 1
                members.append(da)
            except Exception as exc:
                print(f"  Warning: Could not load amip-piForcing file {path}: {exc}")
    if members:
        print(f"Loaded amip-piForcing {variable} with {next_member_id - 1} members")
        return _concat_members(members)
    print(f"Warning: No amip-piForcing files found for variable {variable}")
    return None


def _discover_neuralgcm_zarr_paths(base_dir=paths.NGCM_RAW_DIR):
    """Return sorted NeuralGCM zarr stores that match YYYY-MM-DD.zarr shards."""
    pattern = re.compile(r"\d{4}-\d{2}-\d{2}\.zarr$")
    all_paths = sorted(glob.glob(os.path.join(base_dir, '*.zarr')))
    return [p for p in all_paths if pattern.search(os.path.basename(p))]


def _load_neuralgcm_monthly_level1000(var_name):
    """Load 6-hourly NeuralGCM Zarr and return monthly means at level=1000 hPa."""
    zarr_paths = _discover_neuralgcm_zarr_paths()
    if not zarr_paths:
        print("Warning: No NeuralGCM zarr files found")
        return None

    try:
        ds = xr.open_mfdataset(
            zarr_paths,
            engine='zarr',
            combine='by_coords',
            chunks={'time': 240},
            data_vars='minimal',
            coords='minimal',
            compat='override',
            parallel=False,
        )
    except Exception as exc:
        print(f"Warning: Could not open NeuralGCM zarr files: {exc}")
        return None

    if var_name not in ds.data_vars:
        print(f"Warning: NeuralGCM variable {var_name} not found")
        return None

    da = ds[var_name]
    if 'level' in da.dims:
        da = da.sel(level=1000, method='nearest', drop=True)

    if 'latitude' in da.dims or 'longitude' in da.dims:
        rename_map = {}
        if 'latitude' in da.dims:
            rename_map['latitude'] = 'lat'
        if 'longitude' in da.dims:
            rename_map['longitude'] = 'lon'
        da = da.rename(rename_map)

    da = _prepare_monthly_data(da, yrstart=1979)
    da = da.resample(time='MS').mean(skipna=True)
    return da


def load_neuralgcm_monthly():
    """Build tas/huss-like monthly fields from NeuralGCM pressure-level data."""
    tas = _load_neuralgcm_monthly_level1000('temperature')
    huss = _load_neuralgcm_monthly_level1000('specific_humidity')
    return {
        'tas': tas,
        'huss': huss,
        'pr': None,
        'ps': None,
    }


def _report_amip_availability(amip_vars, out_dir, yrstart, yrend):
    """Print AMIP input/output availability for tas/huss/pr."""
    for var_name in ['tas', 'huss', 'pr']:
        input_available = amip_vars.get(var_name) is not None
        existing_outputs = sorted(glob.glob(os.path.join(out_dir, f"{var_name}_amip_*_timeseries_{yrstart}_{yrend}.nc")))
        status = "available" if input_available else "MISSING"
        print(f"AMIP {var_name} input: {status}")
        if existing_outputs:
            print(f"AMIP {var_name} outputs found: {len(existing_outputs)} files")
        else:
            print(f"AMIP {var_name} outputs found: none")


def load_observation_monthly(source_name, path, var_aliases, unit_converter=None):
    """Load a single observation product as monthly data."""
    try:
        da = _load_single_field_dataset(path, var_aliases, unit_converter=unit_converter)
        return da.sel(time=slice('1979-01-01', None))
    except Exception as exc:
        print(f"Warning: Could not load {source_name} from {path}: {exc}")
        return None


def _save_surface_products(
    source_name,
    var_name,
    period_name,
    data,
    out_dir,
    trend_yrstart,
    trend_yrend,
    ts_yrstart,
    ts_yrend,
    land_mask,
    ocean_mask,
):
    if data is None:
        return

    out_file = os.path.join(out_dir, f"{var_name}_{source_name}_{period_name}_trend_clim_{trend_yrstart}_{trend_yrend}.nc")
    ts_file = os.path.join(out_dir, f"{var_name}_{source_name}_{period_name}_timeseries_{ts_yrstart}_{ts_yrend}.nc")

    if os.path.exists(out_file) and os.path.exists(ts_file):
        print(f"  {var_name}_{source_name}_{period_name}: Already exists, skipping...")
        return

    if not os.path.exists(ts_file):
        ts_input = _slice_time_years(data, ts_yrstart, ts_yrend)
        print(f"  Computing {var_name}/{source_name} {period_name} timeseries...")
        if var_name == 'ps':
            ts = _compute_ps_pacific_timeseries(ts_input.compute())
            _save_ps_pacific_timeseries(ts_file, ts)
        else:
            ts = _compute_timeseries(ts_input.compute(), land_mask, ocean_mask)
            _save_timeseries(ts_file, ts)

    if os.path.exists(out_file):
        return

    trend_input = _slice_time_years(data, trend_yrstart, trend_yrend)
    if trend_input.sizes.get('time', 0) < 2:
        print(f"  Warning: Not enough {period_name} samples for {var_name}/{source_name} in {trend_yrstart}-{trend_yrend}")
        return

    print(f"  Computing {var_name}/{source_name} {period_name} trend and climatology...")
    trend = linregress(trend_input.compute(), trend_input["time"].values, dim="time")
    climatology = trend_input.mean("time")
    _save_trend_and_clim(out_file, trend, climatology)


def _slice_time_years(da, start_year=None, end_year=None):
    """Slice DataArray by year range across datetime64, cftime, or numeric year axes."""
    if "time" not in da.coords or (start_year is None and end_year is None):
        return da

    time_vals = np.asarray(da["time"].values)
    if time_vals.size == 0:
        return da

    first = time_vals[0]

    # Datetime-like coordinates (numpy datetime64).
    if np.issubdtype(time_vals.dtype, np.datetime64):
        start = None if start_year is None else f"{start_year}-01-01"
        end = None if end_year is None else f"{end_year}-12-31"
        return da.sel(time=slice(start, end))

    # cftime-like coordinates expose a year attribute.
    if hasattr(first, "year"):
        years = np.array([t.year for t in time_vals], dtype=np.int64)
    else:
        # Numeric time axis already representing year values.
        years = np.asarray(time_vals, dtype=np.int64)

    mask = np.ones(years.shape, dtype=bool)
    if start_year is not None:
        mask &= years >= int(start_year)
    if end_year is not None:
        mask &= years <= int(end_year)
    return da.isel(time=np.where(mask)[0])


def load_aimip_datasets(variable):
    """Load all AIMIP datasets for a given variable (tas, huss, or pr)"""
    files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"*/{variable}/Amon/{variable}_Amon_*aimip*nc")))
    era5_files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"ERA5/{variable}/*.nc")))
    if era5_files:
        files.extend(era5_files)

    if not files:
        print(f"Warning: No files found for variable {variable}")
        return {}, []
    
    source_ids = []
    for f in files:
        if '/ERA5/' in f:
            source_ids.append('ERA5')
        else:
            print(f"Processing file: {f}")
            source_ids.append(f.split('/')[5])
    source_ids = list(np.unique(source_ids))
    grids = {}
    for source_id in source_ids:
        if source_id == 'ERA5':
            grids[source_id] = ['native']
        else:
            grids[source_id] = list(np.unique([f.split('_')[-2].split('.')[0] for f in files if source_id in f]))
    
    print(source_ids)
    return grids, source_ids


def load_single_aimip_dataset(source_id, variable, grid=None):
    """Load a single AIMIP dataset file for a given source_id and variable"""
    # Some models store surface pressure as `ps`, others as `psl`.
    candidate_variables = [variable]
    if variable == 'ps':
        candidate_variables.append('psl')

    for candidate_var in candidate_variables:
        if source_id == 'ERA5':
            files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"ERA5/{candidate_var}/*.nc")))
            if not files:
                continue
            try:
                ds = xr.open_dataset(files[0], chunks={'time': 120})
                return ds
            except Exception as e:
                print(f"    Error loading {source_id}/{candidate_var}: {e}")
                continue

        if grid is None:
            files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{candidate_var}/Amon/{candidate_var}_Amon_*_aimip_*.nc")))
        else:
            files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{candidate_var}/Amon/{candidate_var}_Amon_*_aimip_*{grid}*.nc")))
        if not files:
            continue
        try:
            ds = xr.open_mfdataset(files, combine='nested', concat_dim='member_id', chunks={'time': 120})
            ds = _normalize_member_ids(ds)
            if source_id == 'DLESyM':
                ds = _add_latlon_to_dlesym(ds)
            return ds
        except Exception as e:
            print(f"    Error loading {source_id}/{candidate_var}: {e}")
            continue

    return None


def detect_var_name(ds, var_aliases):
    """Detect variable name from a list of possible aliases"""
    for alias in var_aliases:
        if alias in ds.data_vars or alias in ds:
            return alias
    return None


def _get_coord_name(da, candidates):
    """Find coordinate name from list of candidates"""
    for c in candidates:
        if c in da.coords or c in da.dims:
            return c
    for d in da.dims:
        for c in candidates:
            if c in d.lower():
                return d
    raise ValueError(f"Could not find coordinate among {candidates}")


def _build_land_ocean_masks(lat, lon):
    """
    Build land and ocean masks using regionmask Natural Earth v5.0.0 land boundaries.
    
    Returns:
    --------
    land_mask, ocean_mask : tuple of xr.DataArray
        Boolean masks for land and ocean grid points
    """
    # if not REGIONMASK_AVAILABLE:
    #     print("Warning: regionmask not available, cannot create land/ocean masks")
    #     return None, None

    mask = xr.open_dataset(os.path.join(paths.ACE2_RAW_DIR, "ACE2_12/ACE2-ERA5/forcing_data/forcing_2007.nc"))

    # Keep masks strictly spatial to avoid alignment against data time coordinates.
    ocean_src = mask['ocean_fraction']
    land_src = mask['land_fraction']
    if 'time' in ocean_src.dims:
        ocean_src = ocean_src.isel(time=0, drop=True)
    if 'time' in land_src.dims:
        land_src = land_src.isel(time=0, drop=True)

    ocean_mask = xr.ones_like(ocean_src).where(ocean_src >= 0.75)
    land_mask = xr.ones_like(land_src).where(land_src >= 0.75)
    return land_mask, ocean_mask

    # try:
    #     # # Use Natural Earth land regions at 110m resolution
    #     # land_mask_raw = regionmask.defined_regions.natural_earth_v5_0_0.land_110.mask(lon, lat)
    #     # land_mask = land_mask_raw.notnull()
    #     # ocean_mask = ~land_mask
    #     # return land_mask, ocean_mask

    # except Exception as e:
    #     print(f"Warning: Could not create land/ocean masks: {e}")
    #     return None, None


def _area_mean(da, mask=None):
    """
    Compute area-weighted mean of DataArray.
    
    Parameters:
    -----------
    da : xr.DataArray
        Input data with lat/lon coordinates
    mask : xr.DataArray or None
        Boolean/fractional mask to apply before averaging
        
    Returns:
    --------
    xr.DataArray
        Area-weighted mean timeseries
    """
    lat_name = _get_coord_name(da, ["lat", "latitude"])
    lon_name = _get_coord_name(da, ["lon", "longitude"])
    
    # Convert longitude to -180 to 180 if needed
    arr = da
    if arr[lon_name].max() > 180:
        arr = arr.assign_coords({lon_name: (((arr[lon_name] + 180) % 360) - 180)}).sortby(lon_name)
    
    # Regrid data to mask grid if needed
    if mask is not None:
        # Ensure mask is spatial-only (drop any non-spatial dims like time/member_id).
        mask = mask.squeeze(drop=True)
        for d in list(mask.dims):
            if d.lower() not in ['lat', 'latitude', 'lon', 'longitude']:
                mask = mask.isel({d: 0}, drop=True)

        # Get mask coordinate names
        mask_lat_name = _get_coord_name(mask, ["lat", "latitude"])
        mask_lon_name = _get_coord_name(mask, ["lon", "longitude"])

        # Standardize coordinate names to 'lat' and 'lon' for robust regridding/alignment.
        arr_std = arr.rename({lat_name: 'lat', lon_name: 'lon'}) if lat_name != 'lat' or lon_name != 'lon' else arr
        mask_std = mask.rename({mask_lat_name: 'lat', mask_lon_name: 'lon'}) if mask_lat_name != 'lat' or mask_lon_name != 'lon' else mask

        same_shape = (
            arr_std.sizes['lat'] == mask_std.sizes['lat'] and
            arr_std.sizes['lon'] == mask_std.sizes['lon']
        )
        same_coords = (
            same_shape and
            np.array_equal(np.asarray(arr_std['lat'].values), np.asarray(mask_std['lat'].values)) and
            np.array_equal(np.asarray(arr_std['lon'].values), np.asarray(mask_std['lon'].values))
        )

        if not same_coords:
            print(
                f"    Regridding data from {arr_std.sizes['lat']}x{arr_std.sizes['lon']} "
                f"to mask grid {mask_std.sizes['lat']}x{mask_std.sizes['lon']}..."
            )
            try:
                # Regrid data to mask grid so masking is exact on the target land/ocean definition.
                regridder = xe.Regridder(arr_std, mask_std, method='bilinear', reuse_weights=False)
                arr_std = regridder(arr_std)
            except Exception as e:
                print(f"    Warning: Could not regrid data to mask grid: {e}")
                return None

        # Apply mask on the mask grid (preserve values where mask is valid and > 0)
        arr_std = arr_std.where(mask_std.notnull() & (mask_std > 0))

        # Rename back to original data coordinate names so downstream code remains unchanged.
        if lat_name != 'lat' or lon_name != 'lon':
            arr = arr_std.rename({'lat': lat_name, 'lon': lon_name})
        else:
            arr = arr_std
    
    # Compute area weights (cosine of latitude)
    weights = np.cos(np.deg2rad(arr[lat_name]))
    
    # Compute weighted mean
    return arr.weighted(weights).mean((lat_name, lon_name), skipna=True)


def _compute_timeseries(da, land_mask=None, ocean_mask=None):
    """
    Compute global, land, and ocean area-weighted mean timeseries.
    
    Parameters:
    -----------
    da : xr.DataArray
        Input data with time, lat, lon dimensions
    land_mask : xr.DataArray or None
        Boolean land mask
    ocean_mask : xr.DataArray or None
        Boolean ocean mask
        
    Returns:
    --------
    dict with keys 'global', 'land', 'ocean' containing timeseries DataArrays
    """
    result = {}
    
    if 'i' in da.dims or 'cell' in da.dims:
        ds_remapped = _remap_healpix_to_latlon(da.to_dataset(name='data'), var_name='data')
        if ds_remapped is None or 'data' not in ds_remapped.data_vars:
            return {'global': None, 'land': None, 'ocean': None}
        da = ds_remapped['data']
    # Global mean
    result['global'] = _area_mean(da, mask=None)
    
    # Land and ocean means (if masks available)
    if land_mask is not None:
        result['land'] = _area_mean(da, mask=land_mask)
    else:
        result['land'] = None
        
    if ocean_mask is not None:
        result['ocean'] = _area_mean(da, mask=ocean_mask)
    else:
        result['ocean'] = None
    
    return result


def _compute_regional_mean(da, lat_bounds, lon_bounds):
    """Compute area-weighted mean over a lat/lon box."""
    lat_name = _get_coord_name(da, ["lat", "latitude"])
    lon_name = _get_coord_name(da, ["lon", "longitude"])

    arr = da
    if arr[lon_name].max() > 180:
        arr = arr.assign_coords({lon_name: (((arr[lon_name] + 180) % 360) - 180)}).sortby(lon_name)

    lat_mask = (arr[lat_name] >= lat_bounds[0]) & (arr[lat_name] <= lat_bounds[1])

    lon_min, lon_max = lon_bounds
    if lon_min <= lon_max:
        lon_mask = (arr[lon_name] >= lon_min) & (arr[lon_name] <= lon_max)
    else:
        lon_mask = (arr[lon_name] >= lon_min) | (arr[lon_name] <= lon_max)

    regional = arr.sel({lat_name: arr[lat_name][lat_mask], lon_name: arr[lon_name][lon_mask]})
    weights = np.cos(np.deg2rad(regional[lat_name]))
    return regional.weighted(weights).mean((lat_name, lon_name), skipna=True)


def _compute_ps_pacific_timeseries(da):
    """Compute east and west equatorial Pacific pressure timeseries."""
    return {
        'eastern_pacific': _compute_regional_mean(da, (-5, 5), (-160, -80)),
        'western_pacific': _compute_regional_mean(da, (-5, 5), (80, 160)),
    }


def _save_timeseries(out_path, timeseries_dict):
    """
    Save timeseries dict to netCDF file.
    
    Parameters:
    -----------
    out_path : str
        Output file path
    timeseries_dict : dict
        Dictionary with 'global', 'land', 'ocean' timeseries
    """
    if os.path.exists(out_path):
        print(f"  Timeseries file already exists: {out_path}")
        return
    
    ds_out = xr.Dataset()
    if timeseries_dict['global'] is not None:
        ds_out['global_mean'] = timeseries_dict['global']
    if timeseries_dict['land'] is not None:
        ds_out['land_mean'] = timeseries_dict['land']
    if timeseries_dict['ocean'] is not None:
        ds_out['ocean_mean'] = timeseries_dict['ocean']
    
    ds_out.to_netcdf(out_path)
    print(f"  Saved timeseries: {out_path}")


def _save_ps_pacific_timeseries(out_path, timeseries_dict):
    """Save eastern/western equatorial Pacific pressure timeseries."""
    if os.path.exists(out_path):
        print(f"  Timeseries file already exists: {out_path}")
        return

    ds_out = xr.Dataset()
    if timeseries_dict['eastern_pacific'] is not None:
        ds_out['eastern_pacific_mean'] = timeseries_dict['eastern_pacific']
    if timeseries_dict['western_pacific'] is not None:
        ds_out['western_pacific_mean'] = timeseries_dict['western_pacific']

    ds_out.to_netcdf(out_path)
    print(f"  Saved timeseries: {out_path}")


def _audit_required_outputs(
    out_dir,
    source_names,
    variables,
    period_name,
    trend_yrstart,
    trend_yrend,
    ts_yrstart,
    ts_yrend,
):
    """Report missing required outputs for key sources/variables/periods."""
    missing = []
    for source_name in source_names:
        for var_name in variables:
            trend_file = os.path.join(out_dir, f"{var_name}_{source_name}_{period_name}_trend_clim_{trend_yrstart}_{trend_yrend}.nc")
            ts_file = os.path.join(out_dir, f"{var_name}_{source_name}_{period_name}_timeseries_{ts_yrstart}_{ts_yrend}.nc")

            has_ts = os.path.exists(ts_file)
            has_trend = os.path.exists(trend_file)
            if not (has_ts and has_trend):
                missing.append((source_name, var_name, period_name, has_ts, has_trend))

    if missing:
        print("\nWARNING: Missing required ERA5/ACE2 outputs:")
        for source_name, var_name, period_name, has_ts, has_trend in missing:
            print(
                f"  {source_name}/{var_name}/{period_name}: "
                f"timeseries={'yes' if has_ts else 'NO'}, trend_clim={'yes' if has_trend else 'NO'}"
            )
    else:
        print(f"All required ERA5/ACE2 outputs present for period={period_name}.")


def main():
    base_dir = paths.AIMIP_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, "../process_AI/data"))
    out_dir = os.path.join(base_dir, "data", "surface_trends")
    os.makedirs(out_dir, exist_ok=True)

    vars = ['tas']
    compute_non_aimip = False 

    # Ensure masks are always defined, even when compute_non_aimip is False.
    land_mask = None
    ocean_mask = None

    trend_yrstart = 1981
    trend_yrend = 2014
    ts_yrstart = 1978
    ts_yrend = 2024
    
    # Process seasons and annual means
    seasons = ['ANNUAL']

    var_aliases = {
        'tas': ['tas', 't2m', 'temp', 'temperature', 'T2M', 'TMP2m'],
        'huss': ['huss', 'q', 'specific_humidity', 'Q', 'Q2m'],
        'pr': ['pr', 'tp', 'precip', 'precipitation', 'PRECT', 'PRATEsfc'],
        'ps': ['ps', 'psl', 'sp', 'mslp', 'surface_pressure', 'mean_sea_level_pressure', 'MSL', 'PRESsfc']
    }

    if compute_non_aimip:
        print("Loading monthly input data...")

        tas_era5_monthly = None
        huss_era5_monthly = _load_single_field_dataset(
            os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_huss.1979-2024.192x288.nc"),
            var_aliases['huss'],
        )
        pr_era5_monthly = None

        ps_era5_monthly = None
        era5_pressure_candidates = [
            (os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_ps.1979-2024.192x288.nc"), ['ps', 'sp', 'surface_pressure']),
            (os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_mslp.1979-2024.192x288.nc"), ['mslp', 'psl', 'msl', 'mean_sea_level_pressure']),
        ]
        for pressure_file, pressure_aliases in era5_pressure_candidates:
            if not os.path.exists(pressure_file):
                continue
            try:
                ps_era5_monthly = _load_single_field_dataset(pressure_file, pressure_aliases)
                break
            except Exception as exc:
                print(f"Warning: Could not load ERA5 pressure from {pressure_file}: {exc}")
        if ps_era5_monthly is None:
            print("Warning: Could not load ERA5 ps/mslp data; ps processing for ERA5 baseline will be skipped.")

        # ace2_fixed_ds = xr.open_dataset(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/1980-01-01/autoregressive_predictions.nc"), engine="netcdf4")
        # tas_ace2_fixed_monthly = prepare_ace2_fixed_monthly(ace2_fixed_ds['TMP2m'])
        # huss_ace2_fixed_monthly = prepare_ace2_fixed_monthly(ace2_fixed_ds['Q2m'])
        # ps_ace2_fixed_var = detect_var_name(ace2_fixed_ds, ['PRESsfc', 'ps', 'psl'])
        # ps_ace2_fixed_monthly = None if ps_ace2_fixed_var is None else prepare_ace2_fixed_monthly(ace2_fixed_ds[ps_ace2_fixed_var])


        tas_ace2_fixed_monthly = None
        huss_ace2_fixed_monthly = load_ace2_fixedco2_monthly(var_aliases['huss'])
        pr_ace2_fixed_monthly = None
        ps_ace2_fixed_monthly = None

        tas_amip_monthly = None
        huss_amip_monthly = load_amip_monthly('huss', var_aliases['huss'])
        pr_amip_monthly = None
        ps_amip_monthly = None

        tas_amip_piforcing_monthly = None
        huss_amip_piforcing_monthly = load_amip_piforcing_monthly('huss', var_aliases['huss'])
        pr_amip_piforcing_monthly = None
        ps_amip_piforcing_monthly = None

        neuralgcm_monthly = load_neuralgcm_monthly()

        # tas_ace2_37_monthly = load_ace2_full_monthly(var_aliases['tas'])
        # huss_ace2_37_monthly = load_ace2_full_monthly(var_aliases['huss'])
        # pr_ace2_37_monthly = load_ace2_full_monthly(var_aliases['pr'])
        # ps_ace2_37_monthly = load_ace2_full_monthly(var_aliases['ps'])

        # tas_amip_monthly = load_amip_monthly('tas', var_aliases['tas'])
        # huss_amip_monthly = None
        # pr_amip_monthly = load_amip_monthly('pr', var_aliases['pr'])
        # ps_amip_monthly = load_amip_monthly('ps', var_aliases['ps'])

        # # AMIP-piForcing (all except psl)
        # tas_amip_piforcing_monthly = load_amip_piforcing_monthly('tas', var_aliases['tas'])
        # huss_amip_piforcing_monthly = load_amip_piforcing_monthly('huss', var_aliases['huss'])
        # pr_amip_piforcing_monthly = load_amip_piforcing_monthly('pr', var_aliases['pr'])
        # ps_amip_piforcing_monthly = load_amip_piforcing_monthly('ps', var_aliases['ps'])

        # neuralgcm_monthly = load_neuralgcm_monthly()

        # pr_obs_monthly = load_observation_monthly(
        #     'observed_precip',
        #     '/scratch/midway3/itbaxter/MAPP_HumidityTrends/land_humidity_trends/data/precip.monitor.mon.total.1x1.v2020.nc',
        #     ['precip', 'pr'],
        #     unit_converter=_convert_precip_mm_to_m,
        # )
        # ps_icoads_monthly = load_observation_monthly(
        #     'ICOADS',
        #     os.path.join(paths.CMIP6_DIR, "ICOADS/slp.mean.nc"),
        #     ['slp', 'psl', 'ps', 'mslp'],
        #     unit_converter=_convert_pressure_to_pa,
        # )
        # pr_gpcp_monthly = load_observation_monthly(
        #     'GPCP',
        #     os.path.join(paths.AIMIP_RAW_DIR, "GPCP/pr/Amon/OBS_GPCP-SG_atmos_2.3_Amon_pr_1979-2024.nc"),
        #     var_aliases['pr'],
        #     unit_converter=_convert_precip_mm_to_m,
        # )

        monthly_sources = {
            'era5': {
                'tas': tas_era5_monthly,
                'huss': huss_era5_monthly,
                'pr': pr_era5_monthly,
                'ps': ps_era5_monthly,
            },
            'ace2': {
                'tas': tas_ace2_fixed_monthly,
                'huss': huss_ace2_fixed_monthly,
                'pr': None,
                'ps': ps_ace2_fixed_monthly,
            },
            'amip': {
                'tas': tas_amip_monthly,
                'huss': huss_amip_monthly,
                'pr': pr_amip_monthly,
                'ps': ps_amip_monthly,
            },
            'amip_piForcing': {
                'tas': tas_amip_piforcing_monthly,
                'huss': huss_amip_piforcing_monthly,
                'pr': pr_amip_piforcing_monthly,
                'ps': ps_amip_piforcing_monthly,
            },
            'neuralgcm': neuralgcm_monthly,
            # 'obs_pr': {
            #     'pr': pr_obs_monthly,
            # },
            # 'icoads': {
            #     'ps': ps_icoads_monthly,
            # },
            # 'gpcp': {
            #     'pr': pr_gpcp_monthly,
            # },
        }

        # Report AMIP availability explicitly for tas/huss/pr and existing outputs.
        # _report_amip_availability(monthly_sources['amip'], out_dir, yrstart, yrend)

        # if monthly_sources['amip'].get('pr') is None:
        #     print("Warning: AMIP precipitation input is missing; AMIP pr timeseries/trends will not be created.")
        # if monthly_sources['amip'].get('huss') is None:
        #     print("Warning: AMIP huss input is intentionally skipped for now; AMIP huss timeseries/trends will not be created.")
        # if monthly_sources['ace2_37'].get('pr') is None:
        #     print("Warning: ACE2 full-forcing precipitation input is missing; ACE2_37 pr timeseries/trends will not be created.")

        # Create land/ocean masks once using ERA5 grid
        print("\nCreating land/ocean masks...")
        lat = huss_era5_monthly['lat']
        lon = huss_era5_monthly['lon']
        land_mask, ocean_mask = _build_land_ocean_masks(lat, lon)
        if land_mask is not None:
            print(f"  Land points: {land_mask.sum().values} / {land_mask.size}")
            print(f"  Ocean points: {ocean_mask.sum().values} / {ocean_mask.size}")

        # Process annual means
        print("\n" + "="*70)
        print("Processing annual means...")
        print("="*70)
        for source_name, source_vars in monthly_sources.items():
            print(f"Processing {source_name} annual data...")
            for var_name in vars:
                monthly_da = source_vars.get(var_name)
                if monthly_da is None:
                    continue

                try:
                    annual_da = extract_annual_data(monthly_da)
                    _save_surface_products(
                        source_name,
                        var_name,
                        'annual',
                        annual_da,
                        out_dir,
                        trend_yrstart,
                        trend_yrend,
                        ts_yrstart,
                        ts_yrend,
                        land_mask,
                        ocean_mask,
                    )
                except Exception as exc:
                    print(f"  Error processing {var_name}/{source_name} for annual: {exc}")
        
        print(f"✓ Completed annual processing")
        _audit_required_outputs(
            out_dir=out_dir,
            source_names=['era5', 'ace2'],
            variables=['huss'],
            period_name='annual',
            trend_yrstart=trend_yrstart,
            trend_yrend=trend_yrend,
            ts_yrstart=ts_yrstart,
            ts_yrend=ts_yrend,
        )

        for season in seasons:
            print("\n" + "="*70)
            print(f"Processing {season} season...")
            print("="*70)
            season_suffix = season.lower()
            for source_name, source_vars in monthly_sources.items():
                print(f"Processing {source_name} {season_suffix} data...")
                for var_name in vars:
                    monthly_da = source_vars.get(var_name)
                    if monthly_da is None:
                        continue

                    try:
                        seasonal_da = extract_seasonal_data(monthly_da, season=season)
                        _save_surface_products(
                            source_name,
                            var_name,
                            season_suffix,
                            seasonal_da,
                            out_dir,
                            trend_yrstart,
                            trend_yrend,
                            ts_yrstart,
                            ts_yrend,
                            land_mask,
                            ocean_mask,
                        )
                    except Exception as exc:
                        print(f"  Error processing {var_name}/{source_name} for {season_suffix}: {exc}")

            print(f"✓ Completed {season} season processing")
            _audit_required_outputs(
                out_dir=out_dir,
                source_names=['era5', 'ace2'],
                variables=['huss'],
                period_name=season_suffix,
                trend_yrstart=trend_yrstart,
                trend_yrend=trend_yrend,
                ts_yrstart=ts_yrstart,
                ts_yrend=ts_yrend,
            )

    # Build masks for AIMIP timeseries even when non-AIMIP branch is skipped.
    if land_mask is None or ocean_mask is None:
        try:
            print("\nCreating land/ocean masks for AIMIP processing...")
            land_mask, ocean_mask = _build_land_ocean_masks(None, None)
            if land_mask is not None:
                print(f"  Land points: {land_mask.sum().values} / {land_mask.size}")
                print(f"  Ocean points: {ocean_mask.sum().values} / {ocean_mask.size}")
        except Exception as exc:
            print(f"Warning: Could not create AIMIP land/ocean masks: {exc}")
            land_mask, ocean_mask = None, None

    # Process AIMIP datasets for both seasons
    print("\n" + "="*70)
    print("Processing AIMIP datasets...")
    print("="*70)
    
    _, huss_aimip_ids = load_aimip_datasets('huss')
    _, pr_aimip_ids = load_aimip_datasets('pr')
    all_aimip_ids = sorted(set(huss_aimip_ids) | set(pr_aimip_ids))
    print(f"Found {len(all_aimip_ids)} total AIMIP models: {all_aimip_ids}")
    common_aimip_ids = [m for m in all_aimip_ids if m in ('NeuralGCM', 'NeuralGCM-HRD')]

    # Cache model-variable fields so we do not repeatedly open/remap the same data.
    aimip_var_cache = {}

    def _get_aimip_var_data(source_id, var_name):
        cache_key = (source_id, var_name)
        if cache_key in aimip_var_cache:
            return aimip_var_cache[cache_key]

        ds = load_single_aimip_dataset(source_id, var_name)
        if ds is None:
            print(f"  Warning: Could not load {var_name}")
            aimip_var_cache[cache_key] = None
            return None

        var_detected = detect_var_name(ds, var_aliases[var_name])
        if var_detected is None:
            print(f"  Warning: Could not detect {var_name} variable")
            aimip_var_cache[cache_key] = None
            return None

        var_data = ds[var_detected]

        # Remap HEALPix models once and reuse.
        if 'i' in var_data.dims or 'cell' in var_data.dims:
            print(f"    Remapping HEALPix data to lat/lon grid...")
            ds_to_remap = var_data.to_dataset(name=var_detected)
            ds_remapped = _remap_healpix_to_latlon(ds_to_remap, var_name=var_detected)
            if ds_remapped is not None and var_detected in ds_remapped.data_vars:
                var_data = ds_remapped[var_detected]
            else:
                print(f"    Warning: Could not remap HEALPix data for {var_name}")
                aimip_var_cache[cache_key] = None
                return None

        aimip_var_cache[cache_key] = var_data
        return var_data
    
    # Process AIMIP datasets for annual means
    print("\n" + "="*70)
    print("Processing AIMIP annual means...")
    print("="*70)
    
    for source_id in common_aimip_ids:
        print(f"\nProcessing AIMIP model: {source_id} (annual)")
        for var_name in vars:
            try:
                # Check if output already exists
                out_file = os.path.join(out_dir, f"{var_name}_{source_id}_annual_aimip_trend_clim_{trend_yrstart}_{trend_yrend}.nc")
                ts_file = os.path.join(out_dir, f"{var_name}_{source_id}_annual_aimip_timeseries_{ts_yrstart}_{ts_yrend}.nc")
                if os.path.exists(out_file) and os.path.exists(ts_file):
                    print(f"  {var_name}: Already exists, skipping...")
                    continue

                print(f"  Processing {var_name}...")

                var_data = _get_aimip_var_data(source_id, var_name)
                if var_data is None:
                    continue

                # Extract annual data
                print(f"    Extracting annual mean data...")
                var_annual = extract_annual_data(var_data)

                # Compute and save timeseries if not already done
                if not os.path.exists(ts_file):
                    print(f"    Computing timeseries...")
                    var_annual_ts = _slice_time_years(var_annual, ts_yrstart, ts_yrend)
                    if var_name == 'ps':
                        ts = _compute_ps_pacific_timeseries(var_annual_ts.compute())
                        _save_ps_pacific_timeseries(ts_file, ts)
                    else:
                        ts = _compute_timeseries(var_annual_ts.compute(), land_mask, ocean_mask)
                        _save_timeseries(ts_file, ts)
                else:
                    print(f"    Timeseries already exists, skipping computation...")

                # Compute and save trend if not already done
                if not os.path.exists(out_file):
                    print(f"    Computing trend...")
                    trend_da = _slice_time_years(var_annual, trend_yrstart, trend_yrend)
                    trend = compute_trend(trend_da, time_dim="time")

                    # Compute climatology
                    print(f"    Computing climatology...")
                    try:
                        clim = trend_da.mean("time")
                    except:
                        clim = var_annual.mean("time")

                    # Save
                    print(f"    Saving to {out_file}")
                    _save_trend_and_clim(out_file, trend, clim)
                else:
                    print(f"    Trend/climatology already exists, skipping computation...")

                print(f"  ✓ Completed {var_name}")

            except Exception as e:
                print(f"  Error processing {source_id}/{var_name} (annual): {e}")
                continue

    for season in seasons:
        if str(season).upper() == 'ANNUAL':
            # Annual is already handled above.
            print("\n--- Skipping duplicate ANNUAL season loop ---")
            continue

        print(f"\n--- Processing AIMIP {season} season ---")
        season_suffix = season.lower()
        
        for source_id in common_aimip_ids:
            print(f"\nProcessing AIMIP model: {source_id} ({season})")
            for var_name in vars:        
                try:
                    # Check if output already exists
                    out_file = os.path.join(out_dir, f"{var_name}_{source_id}_{season_suffix}_aimip_trend_clim_{trend_yrstart}_{trend_yrend}.nc")
                    ts_file = os.path.join(out_dir, f"{var_name}_{source_id}_{season_suffix}_aimip_timeseries_{ts_yrstart}_{ts_yrend}.nc")
                    if os.path.exists(out_file) and os.path.exists(ts_file):
                        print(f"  {var_name}: Already exists, skipping...")
                        continue
                    
                    print(f"  Processing {var_name}...")
                    
                    var_data = _get_aimip_var_data(source_id, var_name)
                    if var_data is None:
                        continue
                    
                    # Extract seasonal data
                    print(f"    Extracting {season} seasonal data...")
                    var_seasonal = extract_seasonal_data(var_data, season=season)
                    
                    # Compute and save timeseries if not already done
                    if not os.path.exists(ts_file):
                        print(f"    Computing timeseries...")
                        var_seasonal_ts = _slice_time_years(var_seasonal, ts_yrstart, ts_yrend)
                        if var_name == 'ps':
                            ts = _compute_ps_pacific_timeseries(var_seasonal_ts.compute())
                            _save_ps_pacific_timeseries(ts_file, ts)
                        else:
                            ts = _compute_timeseries(var_seasonal_ts.compute(), land_mask, ocean_mask)
                            _save_timeseries(ts_file, ts)
                    else:
                        print(f"    Timeseries already exists, skipping computation...")
                    
                    # Compute and save trend if not already done
                    if not os.path.exists(out_file):
                        print(f"    Computing trend...")
                        trend_da = _slice_time_years(var_seasonal, trend_yrstart, trend_yrend)
                        trend = compute_trend(trend_da, time_dim="time")
                        
                        # Compute climatology
                        print(f"    Computing climatology...")
                        try:
                            clim = trend_da.mean("time")
                        except:
                            clim = var_seasonal.mean("time")
                        
                        # Save
                        print(f"    Saving to {out_file}")
                        _save_trend_and_clim(out_file, trend, clim)
                    else:
                        print(f"    Trend/climatology already exists, skipping computation...")
                    
                    print(f"  ✓ Completed {var_name}")
                    
                except Exception as e:
                    print(f"  Error processing {source_id}/{var_name} ({season}): {e}")
                    continue
    
    print("\n" + "="*70)
    print("All processing complete!")
    print("="*70)


if __name__ == "__main__":
    main()
