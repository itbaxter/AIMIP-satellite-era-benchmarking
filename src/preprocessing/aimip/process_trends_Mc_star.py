# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import os
import glob
import importlib
import numpy as np
import xarray as xr
from scipy.stats import linregress as _linregress
from aimip_utils import (
    detect_var_name,
    get_season,
    compute_trend,  
)
import xesmf as xe

try:
    regionmask = importlib.import_module("regionmask")
    REGIONMASK_AVAILABLE = True
except ImportError:
    REGIONMASK_AVAILABLE = False
    print("Warning: regionmask not available. Land/ocean masks will not be computed.")

try:
    import healpix as hp
    import easygems.remap as egr
    import easygems.healpix as egh
    HEALPIX_AVAILABLE = True
except ImportError:
    HEALPIX_AVAILABLE = False
    print("Warning: healpix/easygems not available, cBottle remapping will be skipped")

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
            for v in ["slope", "polyfit_coefficients", "tas", "hus", "pr", "trend"]:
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


def prepare_ace2_fixed_monthly(da, yrstart=1981, yrend=2020):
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
    arr = arr.sel(time=slice(f"{yrstart}-01-01", f"{yrend}-12-31"))
    return arr


def load_aimip_datasets(variable):
    """Load all AIMIP datasets for a given variable (tas, huss, or pr)"""
    files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"*/{variable}/Amon/{variable}_Amon_*aimip*nc")))
    era5_files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"ERA5/{variable}/*.nc")))
    if era5_files:
        files.extend(era5_files)

    if not files:
        print(f"Warning: No files found for variable {variable}")
        return {}, []
    
    print(files)
    source_ids = []
    for f in files:
        if '/ERA5/' in f:
            source_ids.append('ERA5')
        else:
            source_ids.append(f.split('_')[2])
    source_ids = list(np.unique(source_ids))
    grids = {}
    for source_id in source_ids:
        if source_id == 'ERA5':
            grids[source_id] = ['native']
        else:
            grids[source_id] = list(np.unique([f.split('_')[-2].split('.')[0] for f in files if source_id in f]))
    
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
            files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{candidate_var}/Amon/{candidate_var}_Amon_{source_id}_aimip_*.nc")))
        else:
            files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{candidate_var}/Amon/{candidate_var}_Amon_{source_id}_aimip_*{grid}*.nc")))
        if not files:
            continue
        try:
            ds = xr.open_mfdataset(files, combine='nested', concat_dim='member_id', 
                                  )
            ds = ds.assign_coords({'member_id':np.arange(1,6,1)})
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
        da = _remap_healpix_to_latlon(da)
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


def _safe_fraction(data, clim, eps=1e-12):
    return xr.where(np.abs(clim) > eps, data / clim, np.nan)


def _build_mc_star_timeseries(pr_da, huss_da, eps_pr=1e-12, eps_q=1e-12):
    pr_clim = pr_da.mean("time")
    q_clim = huss_da.mean("time")

    pr_frac = _safe_fraction(pr_da, pr_clim, eps=eps_pr) - 1.0
    q_frac = _safe_fraction(huss_da, q_clim, eps=eps_q) - 1.0
    mc_ts = pr_frac - q_frac
    mc_ts.attrs["long_name"] = "Mc* timeseries"
    mc_ts.attrs["formula"] = "Mc* = (P/P_clim) - (q/q_clim)"
    mc_ts.attrs["units"] = "dimensionless"
    return mc_ts


def _save_mc_star_products(
    out_dir,
    source_label,
    suffix,
    mc_ts,
    land_mask,
    ocean_mask,
    yrstart,
    yrend,
):
    name_parts = ["mc_star", source_label]
    if suffix:
        name_parts.append(suffix)
    stem = "_".join(name_parts)
    trend_file = os.path.join(out_dir, f"{stem}_trend_clim_{yrstart}_{yrend}.nc")
    ts_file = os.path.join(out_dir, f"{stem}_timeseries_{yrstart}_{yrend}.nc")

    if not os.path.exists(ts_file):
        ts = _compute_timeseries(mc_ts, land_mask, ocean_mask)
        _save_timeseries(ts_file, ts)
    else:
        print(f"  Mc* timeseries already exists: {ts_file}")

    if not os.path.exists(trend_file):
        trend = linregress(mc_ts, mc_ts["time"].values, dim="time")
        clim = mc_ts.mean("time")
        _save_trend_and_clim(trend_file, trend, clim)
    else:
        print(f"  Mc* trend/clim already exists: {trend_file}")


def _prepare_monthly_pr_q(ds, source_name, yrstart, yrend):
    pr_var = detect_var_name(ds, ["pr", "tp", "PRECT", "PRATEsfc", "rain", "RAIN"])
    q_var = detect_var_name(ds, ["huss", "q", "Q", "Q2m", "specific_humidity"])
    if pr_var is None or q_var is None:
        print(f"Warning: Missing pr or q for {source_name}; skipping source")
        return None, None

    pr = prepare_ace2_fixed_monthly(ds[pr_var], yrstart=yrstart, yrend=yrend)
    q = prepare_ace2_fixed_monthly(ds[q_var], yrstart=yrstart, yrend=yrend)
    return pr, q


def _prepare_aimip_pr_q(source_id):
    ds_pr = load_single_aimip_dataset(source_id, "pr")
    ds_q = load_single_aimip_dataset(source_id, "huss")
    if ds_pr is None or ds_q is None:
        return None, None

    pr_var = detect_var_name(ds_pr, ["pr", "tp", "PRECT", "PRATEsfc", "rain", "RAIN"])
    q_var = detect_var_name(ds_q, ["huss", "q", "Q", "Q2m", "specific_humidity"])
    if pr_var is None or q_var is None:
        return None, None

    pr = ds_pr[pr_var]
    q = ds_q[q_var]

    if "i" in pr.dims or "cell" in pr.dims:
        remapped = _remap_healpix_to_latlon(pr.to_dataset(name=pr_var), var_name=pr_var)
        if remapped is None or pr_var not in remapped:
            return None, None
        pr = remapped[pr_var]

    if "i" in q.dims or "cell" in q.dims:
        remapped = _remap_healpix_to_latlon(q.to_dataset(name=q_var), var_name=q_var)
        if remapped is None or q_var not in remapped:
            return None, None
        q = remapped[q_var]

    return pr, q


def main():
    base_dir = paths.AIMIP_DIR
    out_dir = os.path.join(base_dir, "data", "surface_trends")
    os.makedirs(out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2020
    modes = [("seasonal", "JJA"), ("seasonal", "DJF"), ("annual", None)]

    print("Loading ERA5 monthly pr and q...")
    q_era5_monthly = xr.open_dataset(
        os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_q2m_hourly_to_monthly.1979-2024.192x288.nc"),
        engine="netcdf4",
        chunks={"time": 120},
    )["q"]
    pr_era5_monthly = xr.open_dataset(
        os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_pr.1979-2024.192x288.nc"),
        engine="netcdf4",
        chunks={"time": 120},
    )["tp"]

    # Reference grid for land/ocean mask alignment.
    tas_era5_monthly = xr.open_dataset(
        os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_t2m.1979-2024.192x288.nc"),
        engine="netcdf4",
        chunks={"time": 120},
    )["t2m"].rename({'valid_time': 'time'})

    print("Loading ACE2 datasets...")
    ace2_fixed_ds = xr.open_dataset(
        os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/1980-01-01/autoregressive_predictions.nc"),
        engine="netcdf4",
    )
    ace2_37_ds = xr.open_dataset(
        os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/1980-01-01/autoregressive_predictions.nc"),
        engine="netcdf4",
    )

    pr_ace2_fixed_monthly, q_ace2_fixed_monthly = _prepare_monthly_pr_q(
        ace2_fixed_ds,
        "ACE2_fixedCO2",
        yrstart,
        yrend,
    )
    pr_ace2_37_monthly, q_ace2_37_monthly = _prepare_monthly_pr_q(
        ace2_37_ds,
        "ACE2_37_full",
        yrstart,
        yrend,
    )

    # Create land/ocean masks once using ERA5 grid
    print("\nCreating land/ocean masks...")
    lat = tas_era5_monthly['lat']
    lon = tas_era5_monthly['lon']
    land_mask, ocean_mask = _build_land_ocean_masks(lat, lon)
    sources = {
        "era5": (pr_era5_monthly, q_era5_monthly),
        "ACE2_fixedCO2": (pr_ace2_fixed_monthly, q_ace2_fixed_monthly),
        "ACE2_37_full": (pr_ace2_37_monthly, q_ace2_37_monthly),
    }

    for mode, season in modes:
        suffix = season.lower() if season is not None else "annual"
        print("\n" + "=" * 70)
        print(f"Processing Mc* ({suffix})")
        print("=" * 70)

        for source_name, (pr_monthly, q_monthly) in sources.items():
            if pr_monthly is None or q_monthly is None:
                print(f"  Skipping {source_name}: missing pr or q")
                continue

            if mode == "annual":
                pr_mode = extract_annual_data(pr_monthly)
                q_mode = extract_annual_data(q_monthly)
            else:
                pr_mode = extract_seasonal_data(pr_monthly, season=season)
                q_mode = extract_seasonal_data(q_monthly, season=season)

            pr_mode = pr_mode.sel(time=slice(yrstart, yrend)).compute()
            q_mode = q_mode.sel(time=slice(yrstart, yrend)).compute()

            mc_ts = _build_mc_star_timeseries(pr_mode, q_mode)
            _save_mc_star_products(
                out_dir,
                source_name,
                suffix,
                mc_ts,
                land_mask,
                ocean_mask,
                yrstart,
                yrend,
            )

    print("\n" + "=" * 70)
    print("Processing AIMIP Mc*")
    print("=" * 70)

    _, huss_aimip_ids = load_aimip_datasets("huss")
    _, pr_aimip_ids = load_aimip_datasets("pr")
    aimip_ids = sorted(set(huss_aimip_ids) | set(pr_aimip_ids))
    print(f"Found {len(aimip_ids)} AIMIP sources")

    aimip_cache = {}
    for mode, season in modes:
        suffix = season.lower() if season is not None else "annual"
        print("\n" + "=" * 70)
        print(f"Processing AIMIP Mc* ({suffix})")
        print("=" * 70)

        for source_id in aimip_ids:
            trend_file = os.path.join(out_dir, f"mc_star_{source_id}_{suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc")
            ts_file = os.path.join(out_dir, f"mc_star_{source_id}_{suffix}_aimip_timeseries_{yrstart}_{yrend}.nc")
            if os.path.exists(trend_file) and os.path.exists(ts_file):
                print(f"  Skipping {source_id} ({suffix}): outputs exist")
                continue

            if source_id not in aimip_cache:
                aimip_cache[source_id] = _prepare_aimip_pr_q(source_id)

            pr_monthly, q_monthly = aimip_cache[source_id]
            if pr_monthly is None or q_monthly is None:
                print(f"  Skipping {source_id}: missing AIMIP pr or huss")
                continue

            try:
                if mode == "annual":
                    pr_mode = extract_annual_data(pr_monthly)
                    q_mode = extract_annual_data(q_monthly)
                else:
                    pr_mode = extract_seasonal_data(pr_monthly, season=season)
                    q_mode = extract_seasonal_data(q_monthly, season=season)

                pr_mode = pr_mode.sel(time=slice(yrstart, yrend)).compute()
                q_mode = q_mode.sel(time=slice(yrstart, yrend)).compute()
                mc_ts = _build_mc_star_timeseries(pr_mode, q_mode)

                _save_mc_star_products(
                    out_dir,
                    source_id,
                    f"{suffix}_aimip",
                    mc_ts,
                    land_mask,
                    ocean_mask,
                    yrstart,
                    yrend,
                )
            except Exception as e:
                print(f"  Error processing AIMIP {source_id} ({suffix}): {e}")
                continue
    
    print("\n" + "="*70)
    print("Mc* processing complete!")
    print("="*70)


if __name__ == "__main__":
    main()
