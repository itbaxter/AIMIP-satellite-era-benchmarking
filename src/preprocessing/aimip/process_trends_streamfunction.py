# %%
"""
Process Stream Function Trends for AIMIP and CMIP6 Datasets
Computes mass stream function from meridional wind (va) and calculates trends
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import os
import sys
import glob
import numpy as np
import xarray as xr
from scipy.stats import linregress as _linregress
from aimip_utils import (
    detect_var_name,
    get_season, compute_zonal_mean,
    detect_lat_dim, detect_lev_dim,
    compute_trend, compute_mass_stream_function as compute_mass_streamfunction
)

# %%
# Constants for stream function calculation
EARTH_RADIUS = 6.371e6  # m
GRAVITY = 9.81  # m/s^2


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
        da_y['time'],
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


def compute_mass_streamfunction2(va_zm, lat_dim=None, lev_dim=None, time_dim='time'):
    """
    Compute mass stream function from zonal mean meridional wind.
    
    Parameters:
    -----------
    va_zm : xr.DataArray
        Zonal mean meridional wind [m/s]
    lat_dim : str
        Name of latitude dimension
    lev_dim : str
        Name of pressure level dimension
    time_dim : str
        Name of time dimension
        
    Returns:
    --------
    psi : xr.DataArray
        Mass stream function in units of 10^9 kg/s
    """
    # Get coordinates
    time = va_zm[time_dim]
    if lat_dim is None:
        lat_dim = detect_lat_dim(va_zm)
    if lev_dim is None:
        lev_dim = detect_lev_dim(va_zm)
    lat = va_zm[lat_dim]
    lev = va_zm[lev_dim]
    
    # Convert pressure from Pa to hPa if needed
    if lev.max() > 1500:
        lev = lev / 100.0
        va_zm = va_zm.assign_coords({lev_dim: lev})
    
    # Sort by pressure (descending)
    va_zm = va_zm.sortby(lev_dim, ascending=False)
    lev = va_zm[lev_dim]
    
    # Compute cos(latitude)
    coslat = np.cos(np.deg2rad(lat))
    
    # Multiply va by cos(lat)
    va_weighted = va_zm * coslat
    
    # Integrate from top to each level (cumulative sum from top)
    # dp in Pa (convert hPa to Pa)
    dp = np.diff(lev.values) * 100  # Convert hPa to Pa
    
    # Create pressure intervals at each level
    # For integration, we use trapezoidal rule
    psi_values = []
    
    for i in range(len(lev)):
        if i == 0:
            # At top, no integration yet
            psi_val = 0 * va_weighted.isel({lev_dim: 0})
        else:
            # Integrate from top to this level
            va_slice = va_weighted.isel({lev_dim: slice(0, i+1)})
            lev_slice = lev.isel({lev_dim: slice(0, i+1)})
            
            # Trapezoidal integration
            dlev = lev_slice.diff(lev_dim).values * 100  # hPa to Pa
            va_avg = (va_slice.isel({lev_dim: slice(0, -1)}).values + 
                     va_slice.isel({lev_dim: slice(1, None)}).values) / 2
            
            # Sum up the integral
            integral = np.sum(va_avg * dlev[..., np.newaxis], axis=va_slice.dims.index(lev_dim))
            psi_val = xr.DataArray(integral, coords={time_dim: time, lat_dim: lat}, dims=[time_dim, lat_dim])
        
        psi_values.append(psi_val)
    
    # Stack along pressure dimension
    psi = xr.concat(psi_values, dim=lev)
    # psi = psi.rename({psi.dims[-1]: lev_dim})
    
    # Apply constant factor: 2*pi*a/g
    factor = 2 * np.pi * EARTH_RADIUS / GRAVITY
    psi = psi * factor
    
    # Convert to units of 10^9 kg/s
    psi = psi / 1e9
    
    # Add attributes
    psi.attrs['long_name'] = 'Mass stream function'
    psi.attrs['units'] = '10^9 kg/s'
    
    return psi


def _normalize_member_ids(ds, expected=None):
    """Normalize member_id coordinates"""
    if "member_id" not in ds.dims:
        return ds
    try:
        coord = ds["member_id"]
        if coord.size != ds.sizes["member_id"]:
            pass
        return ds
    except Exception:
        n_members = ds.sizes.get("member_id", 0)
        if expected is not None:
            pass
        if n_members <= 0:
            pass
        return ds.assign_coords(member_id=np.arange(1, n_members + 1))


def _prepare_monthly_data(da, yrstart=None, yrend=None):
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

    arr = arr.sortby("time")
    if yrstart is not None or yrend is not None:
        start = None if yrstart is None else f"{yrstart}-01-01"
        end = None if yrend is None else f"{yrend}-12-31"
        arr = arr.sel(time=slice(start, end))
    return arr


def load_amip_monthly(variable, var_aliases, yrstart=None, yrend=None):
    for resolution in ["121x240", "180x360"]:
        members = []
        next_member_id = 1
        files = sorted(glob.glob(os.path.join(paths.CMIP6_DIR, f"amip/{resolution}/{variable}/Amon/*.nc")))
        if not files:
            continue

        for path in files:
            try:
                ds = xr.open_dataset(path, chunks={"time": 120})
                var_name = detect_var_name(ds, var_aliases)
                if var_name is None:
                    print(f"  Warning: Could not detect {variable} in AMIP file {path}")
                    continue

                da = _prepare_monthly_data(ds[var_name], yrstart=yrstart, yrend=yrend)
                da = _normalize_member_ids(da)
                if "member_id" in da.dims:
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
            return xr.concat(members, dim="member_id")

    print(f"Warning: No AMIP files found for variable {variable}")
    return None


def _save_trend_and_clim(out_path, trend_ds, climatology_da):
    """Save trend dataset with climatology"""
    out = trend_ds.copy()
    out["climatology"] = climatology_da
    out.to_netcdf(out_path)


def _save_timeseries(out_path, ts_da, attrs=None):
    """Save precomputed streamfunction metric time series"""
    out = xr.Dataset(dict(timeseries=ts_da))
    if attrs is not None:
        out["timeseries"].attrs.update(attrs)
    out.to_netcdf(out_path)


def extract_seasonal_data(da, season='DJF'):
    """Extract seasonal mean data from a DataArray"""
    try:
        return get_season(da, season=season)
    except:
        if season == 'DJF':
            seasonal_data = da.where((da['time.month'] == 12) | 
                                    (da['time.month'] == 1) | 
                                    (da['time.month'] == 2), drop=True)
        elif season == 'JJA':
            seasonal_data = da.where((da['time.month'] == 6) | 
                                    (da['time.month'] == 7) | 
                                    (da['time.month'] == 8), drop=True)
        else:
            raise ValueError(f"Season {season} not supported")
        
        if season == 'DJF':
            seasonal_mean = seasonal_data.groupby('time.year').mean('time')
        else:
            seasonal_mean = seasonal_data.groupby('time.year').mean('time')
        
        seasonal_mean = seasonal_mean.rename({'year': 'time'})
        return seasonal_mean


def _hadley_edge_from_profile(lat, psi_profile, hemisphere='NH', season='JJA'):
    """Estimate Hadley-cell edge latitude from zero crossing at 500 hPa."""
    lat = np.asarray(lat, dtype=float)
    psi_profile = np.asarray(psi_profile, dtype=float)

    if season == 'DJF':
        if hemisphere == 'NH':
            mask = (lat >= 0) & (lat <= 40)
        else:
            mask = (lat <= 0) & (lat >= -30)
    elif season == 'JJA':
        if hemisphere == 'NH':
            mask = (lat >= 0) & (lat <= 25)
        else:
            mask = (lat <= 0) & (lat >= -40)

    lat_sub = lat[mask]
    psi_sub = psi_profile[mask]
    valid = np.isfinite(lat_sub) & np.isfinite(psi_sub)
    lat_sub = lat_sub[valid]
    psi_sub = psi_sub[valid]
    if lat_sub.size < 2:
        return np.nan

    sign = np.sign(psi_sub)
    crossing_idx = np.where(sign[:-1] * sign[1:] <= 0)[0]
    if crossing_idx.size == 0:
        return np.nan

    if hemisphere == 'NH':
        idx = crossing_idx[-1]
    else:
        idx = crossing_idx[0]

    x0, x1 = lat_sub[idx], lat_sub[idx + 1]
    y0, y1 = psi_sub[idx], psi_sub[idx + 1]
    if y1 == y0:
        return float(x0)
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))


def compute_hadley_edge_series(psi, hemisphere='NH', target_level=500.0):
    """Compute Hadley-edge latitude time series from streamfunction DataArray."""
    if 'member_id' in psi.dims:
        members = []
        member_vals = np.asarray(psi['member_id'].values)
        for member in member_vals:
            psi_member = psi.sel(member_id=member, drop=True)
            ts_member = compute_hadley_edge_series(psi_member, hemisphere=hemisphere, target_level=target_level)
            members.append(ts_member)
        ts = xr.concat(members, dim='member_id')
        ts = ts.assign_coords(member_id=member_vals)
        ts.name = 'timeseries'
        ts.attrs['long_name'] = f"{hemisphere} Hadley edge latitude"
        ts.attrs['units'] = 'degrees_north'
        ts.attrs['diagnostic'] = 'zero_crossing_streamfunction_at_500hPa'
        return ts

    lat_dim = detect_lat_dim(psi) 
    lev_dim = detect_lev_dim(psi)

    arr = psi.sortby(lat_dim).sortby(lev_dim)
    if float(arr[lev_dim].max()) > 2000:
        arr = arr.assign_coords({lev_dim: arr[lev_dim] / 100.0})

    lev_vals = np.asarray(arr[lev_dim].values, dtype=float)
    lev_idx = int(np.argmin(np.abs(lev_vals - float(target_level))))
    psi_level = arr.isel({lev_dim: lev_idx})

    lat_vals = np.asarray(psi_level[lat_dim].values, dtype=float)
    edge_vals = []
    for t in range(psi_level.sizes['time']):
        prof = np.asarray(psi_level.isel(time=t).values, dtype=float)
        edge_vals.append(_hadley_edge_from_profile(lat_vals, prof, hemisphere=hemisphere))

    ts = xr.DataArray(
        np.asarray(edge_vals, dtype=float),
        coords={'time': psi_level['time']},
        dims=['time'],
        name='timeseries',
    )
    ts.attrs['long_name'] = f"{hemisphere} Hadley edge latitude"
    ts.attrs['units'] = 'degrees_north'
    ts.attrs['diagnostic'] = 'zero_crossing_streamfunction_at_500hPa'
    return ts


def compute_hadley_strength_series(psi, hemisphere='NH', season='JJA', target_level=500.0):
    """Compute Hadley-cell strength time series from max streamfunction at 500 hPa."""
    if 'member_id' in psi.dims:
        members = []
        member_vals = np.asarray(psi['member_id'].values)
        for member in member_vals:
            psi_member = psi.sel(member_id=member, drop=True)
            ts_member = compute_hadley_strength_series(psi_member, hemisphere=hemisphere, season=season, target_level=target_level)
            members.append(ts_member)
        ts = xr.concat(members, dim='member_id')
        ts = ts.assign_coords(member_id=member_vals)
        ts.name = 'timeseries'
        ts.attrs['long_name'] = f"{hemisphere} Hadley strength at 500 hPa"
        ts.attrs['units'] = '10^9 kg/s'
        ts.attrs['diagnostic'] = 'max_streamfunction_at_500hPa'
        return ts

    lat_dim = detect_lat_dim(psi)
    lev_dim = detect_lev_dim(psi)

    arr = psi.sortby(lat_dim).sortby(lev_dim)
    if float(arr[lev_dim].max()) > 2000:
        arr = arr.assign_coords({lev_dim: arr[lev_dim] / 100.0})

    lev_vals = np.asarray(arr[lev_dim].values, dtype=float)
    lev_idx = int(np.argmin(np.abs(lev_vals - float(target_level))))
    psi_level = arr.isel({lev_dim: lev_idx})

    lat_vals = np.asarray(psi_level[lat_dim].values, dtype=float)
    if hemisphere == 'NH':
        mask = (lat_vals >= -30) & (lat_vals <= 30)
    else:
        mask = (lat_vals <= 30) & (lat_vals >= -30)

    psi_sub = psi_level.isel({lat_dim: np.where(mask)[0]})
    
    # For each time step, get the maximum absolute value (preserving sign)
    # NH streamfunction is typically positive, SH is typically negative
    if season == 'DJF':
        # For NH, find maximum (most positive) value at each time step
        strength = psi_sub.max(dim=lat_dim, skipna=True)
    elif season == 'JJA':
        # For SH, find minimum (most negative) value at each time step
        # Then take absolute value to get strength as positive number
        strength = (psi_sub.min(dim=lat_dim, skipna=True))
    
    print('Mean strength: ', strength.mean().values)

    strength.name = 'timeseries'
    strength.attrs['long_name'] = f"{hemisphere} Hadley strength at 500 hPa"
    strength.attrs['units'] = '10^9 kg/s'
    strength.attrs['diagnostic'] = 'max_absolute_streamfunction_at_500hPa'
    return strength


def load_cfmip_datasets(variable, base_path=os.path.join(paths.CMIP6_DIR, ".esgf/CMIP6/CFMIP")):
    """Load all CFMIP amip-piForcing datasets for a given variable"""
    pattern = f'{base_path}/*/*/amip-piForcing/*/Amon/{variable}/*/*/*.nc'
    files = sorted(glob.glob(pattern))
    
    if not files:
        print(f"Warning: No files found for variable {variable} with pattern: {pattern}")
        return {}, []
    
    print(f"Found {len(files)} files for {variable}")
    
    source_ids = []
    for f in files:
        parts = f.split('/')
        cfmip_idx = parts.index('CFMIP')
        model_id = parts[cfmip_idx + 2]
        source_ids.append(model_id)
    
    source_ids = list(np.unique(source_ids))
    
    grids = {}
    for source_id in source_ids:
        grids[source_id] = []
        for f in files:
            if source_id in f:
                variant = f.split('/')[-2]
                if variant not in grids[source_id]:
                    grids[source_id].append(variant)
    
    return grids, source_ids


def load_single_cfmip_dataset(source_id, variable, base_path=os.path.join(paths.CMIP6_DIR, ".esgf/CMIP6/CFMIP")):
    """Load a single CFMIP dataset file"""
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
            ds = xr.open_mfdataset(files[0])
            return ds
        except Exception as e2:
            print(f"    Error with single file: {e2}")
            return None


def load_aimip_datasets(variable):
    """Load all AIMIP datasets for a given variable"""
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
    """Load a single AIMIP dataset file"""
    if grid is None:
        files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*.nc")))
    else:
        files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*gr*.nc")))
    if not files:
        return None
    try:
        ds = xr.open_mfdataset(files, combine='nested', concat_dim='member_id')
        ds = ds.assign_coords({'member_id': np.arange(1, 6, 1)})
        return ds
    except Exception as e:
        print(f"    Error loading {source_id}/{variable}: {e}")
        return None


def detect_var_name(ds, var_aliases):
    """Detect variable name from a list of possible aliases"""
    for alias in var_aliases:
        if alias in ds.data_vars or alias in ds:
            return alias
    return None


def main():
    base_dir = paths.AIMIP_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, "../process_AI/data"))
    out_dir = os.path.join(base_dir, "data", "main_trends")
    ts_out_dir = os.path.join(out_dir, "domain_timeseries")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ts_out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2020
    time_slice = slice(yrstart, yrend)
    
    # Process both DJF and JJA seasons
    seasons = ['DJF', 'JJA']

    var_aliases = {
        'va': ['va', 'v', 'v_component_of_wind', 'V'],
    }

    for season in seasons:
        print("\n" + "="*70)
        print(f"Processing {season} season - Stream Function")
        print("="*70)
        
        # Load va data for each product
        if season == 'DJF':
            season_str = 'djf'
        elif season == 'JJA':
            season_str = 'jja'
        
        print(f"Loading {season} meridional wind data...")
    

        # ERA5

        if season_str == 'jja':
            va_era5 = xr.open_dataset(os.path.join(data_dir, f"va_era5_{season_str}.nc"))
            var_name = detect_var_name(va_era5, var_aliases['va'])
            va_era5 = va_era5[var_name].sel(time=time_slice)
            
            # AMIP
            va_amip = load_amip_monthly('va', var_aliases['va'], yrstart=yrstart, yrend=yrend)
            if va_amip is not None:
                va_amip = extract_seasonal_data(va_amip, season=season)
            
            # ACE2-ERA5
            va_ace2 = xr.open_dataset(os.path.join(data_dir, f"va_ace2.{season_str}.nc"))
            var_name = detect_var_name(va_ace2, var_aliases['va'])
            va_ace2 = va_ace2[var_name].sel(time=time_slice)
            
            # NeuralGCM
            va_ngcm = xr.open_dataset(os.path.join(data_dir, f"va_ngcm_{season_str}.nc"))
            var_name = detect_var_name(va_ngcm, var_aliases['va'])
            va_ngcm = va_ngcm[var_name].sel(time=time_slice)
        else:
            va_era5 = xr.open_dataset(os.path.join(data_dir, f"va_era5.nc"))
            var_name = detect_var_name(va_era5, var_aliases['va'])
            va_era5 = va_era5[var_name].sel(time=time_slice)
            va_era5 = va_era5.sel(time=time_slice)
            
            # AMIP
            va_amip = load_amip_monthly('va', var_aliases['va'], yrstart=yrstart, yrend=yrend)
            if va_amip is not None:
                va_amip = extract_seasonal_data(va_amip, season=season)
            
            # ACE2-ERA5
            va_ace2 = xr.open_dataset(os.path.join(data_dir, f"va_ace2.nc"))
            var_name = detect_var_name(va_ace2, var_aliases['va'])
            va_ace2 = va_ace2[var_name].sel(time=time_slice)
            
            # NeuralGCM
            va_ngcm = xr.open_dataset(os.path.join(data_dir, f"va_ngcm.nc"))
            var_name = detect_var_name(va_ngcm, var_aliases['va'])
            va_ngcm = va_ngcm[var_name].sel(time=time_slice)     
        
        season_suffix = season.lower()
        
        # Define output files
        output_files = {
            'psi_era5': os.path.join(out_dir, f"psi_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            'psi_amip': os.path.join(out_dir, f"psi_amip_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            'psi_ace2': os.path.join(out_dir, f"psi_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            'psi_ngcm': os.path.join(out_dir, f"psi_ngcm_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
        }

        itrend_output_files = {
            'itrend_psi_amip': os.path.join(out_dir, f"psi_amip_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
            'itrend_psi_ace2': os.path.join(out_dir, f"psi_ace2_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
            'itrend_psi_ngcm': os.path.join(out_dir, f"psi_ngcm_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
        }

        ts_output_files = {
            'psi_era5_nh': os.path.join(ts_out_dir, f"psi_era5_{season_suffix}_nh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_era5_sh': os.path.join(ts_out_dir, f"psi_era5_{season_suffix}_sh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_amip_nh': os.path.join(ts_out_dir, f"psi_amip_{season_suffix}_nh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_amip_sh': os.path.join(ts_out_dir, f"psi_amip_{season_suffix}_sh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ace2_nh': os.path.join(ts_out_dir, f"psi_ace2_{season_suffix}_nh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ace2_sh': os.path.join(ts_out_dir, f"psi_ace2_{season_suffix}_sh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ngcm_nh': os.path.join(ts_out_dir, f"psi_ngcm_{season_suffix}_nh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ngcm_sh': os.path.join(ts_out_dir, f"psi_ngcm_{season_suffix}_sh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
            'psi_era5_nh_strength': os.path.join(ts_out_dir, f"psi_era5_{season_suffix}_nh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            'psi_era5_sh_strength': os.path.join(ts_out_dir, f"psi_era5_{season_suffix}_sh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            'psi_amip_nh_strength': os.path.join(ts_out_dir, f"psi_amip_{season_suffix}_nh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            'psi_amip_sh_strength': os.path.join(ts_out_dir, f"psi_amip_{season_suffix}_sh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ace2_nh_strength': os.path.join(ts_out_dir, f"psi_ace2_{season_suffix}_nh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ace2_sh_strength': os.path.join(ts_out_dir, f"psi_ace2_{season_suffix}_sh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ngcm_nh_strength': os.path.join(ts_out_dir, f"psi_ngcm_{season_suffix}_nh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            'psi_ngcm_sh_strength': os.path.join(ts_out_dir, f"psi_ngcm_{season_suffix}_sh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
        }
        
        # Check which files already exist
        existing_files = [k for k, v in output_files.items() if os.path.exists(v)]
        existing_itrend_files = [k for k, v in itrend_output_files.items() if os.path.exists(v)]
        existing_ts_files = [k for k, v in ts_output_files.items() if os.path.exists(v)]
        
        print(f"Computing {season} stream functions...")
        
        # Compute stream functions (already zonal mean) - skip if files exist
        # Detect dimension names
        lat_dim_era5 = detect_lat_dim(va_era5)
        lev_dim_era5 = detect_lev_dim(va_era5)

        lat_dim_amip = None if va_amip is None else detect_lat_dim(va_amip)
        lev_dim_amip = None if va_amip is None else detect_lev_dim(va_amip)
        
        need_psi_era5 = ('psi_era5' not in existing_files) or ('psi_era5_nh' not in existing_ts_files) or ('psi_era5_sh' not in existing_ts_files) or ('psi_era5_nh_strength' not in existing_ts_files) or ('psi_era5_sh_strength' not in existing_ts_files)
        need_psi_amip = va_amip is not None and (('psi_amip' not in existing_files) or ('psi_amip_nh' not in existing_ts_files) or ('psi_amip_sh' not in existing_ts_files) or ('psi_amip_nh_strength' not in existing_ts_files) or ('psi_amip_sh_strength' not in existing_ts_files))
        need_psi_ace2 = ('psi_ace2' not in existing_files) or ('psi_ace2_nh' not in existing_ts_files) or ('psi_ace2_sh' not in existing_ts_files) or ('psi_ace2_nh_strength' not in existing_ts_files) or ('psi_ace2_sh_strength' not in existing_ts_files)
        need_psi_ngcm = ('psi_ngcm' not in existing_files) or ('psi_ngcm_nh' not in existing_ts_files) or ('psi_ngcm_sh' not in existing_ts_files) or ('psi_ngcm_nh_strength' not in existing_ts_files) or ('psi_ngcm_sh_strength' not in existing_ts_files)

        psi_era5 = compute_mass_streamfunction(va_era5) if need_psi_era5 else None

        psi_amip_members = None
        if need_psi_amip:
            psi_members = []
            for member in va_amip['member_id']:
                va_member = va_amip.sel(member_id=member, drop=True)
                psi_member = compute_mass_streamfunction(va_member)
                psi_members.append(psi_member)
            psi_amip_members = xr.concat(psi_members, dim='member_id')
            psi_amip_members = psi_amip_members.assign_coords(member_id=va_amip['member_id'])
        psi_amip = psi_amip_members.mean('member_id') if psi_amip_members is not None else None

        psi_ace2_members = None
        if need_psi_ace2:
            psi_members = []
            for member in va_ace2['member_id']:
                va_member = va_ace2.sel(member_id=member, drop=True)
                psi_member = compute_mass_streamfunction(va_member)
                psi_members.append(psi_member)
            psi_ace2_members = xr.concat(psi_members, dim='member_id')
            psi_ace2_members = psi_ace2_members.assign_coords(member_id=va_ace2['member_id'])
        psi_ace2 = psi_ace2_members.mean('member_id') if psi_ace2_members is not None else None

        psi_ngcm_members = None
        if need_psi_ngcm:
            psi_members = []
            for member in va_ngcm['member_id']:
                va_member = va_ngcm.sel(member_id=member, drop=True)
                psi_member = compute_mass_streamfunction(va_member)
                psi_members.append(psi_member)
            psi_ngcm_members = xr.concat(psi_members, dim='member_id')
            psi_ngcm_members = psi_ngcm_members.assign_coords(member_id=va_ngcm['member_id'])
        psi_ngcm = psi_ngcm_members.mean('member_id') if psi_ngcm_members is not None else None
        
        print(f"Computing {season} trends...")
        
        # Compute trends (only if not already saved)
        trend_psi_era5 = None if 'psi_era5' in existing_files else linregress(psi_era5.compute(), psi_era5["time"].values, dim="time")
        if 'psi_era5' in existing_files:
            print("  psi_era5: Already exists, skipping...")
        
        trend_psi_amip = None if ('psi_amip' in existing_files or psi_amip is None) else linregress(psi_amip.compute(), psi_amip["time"].values, dim="time")
        if 'psi_amip' in existing_files:
            print("  psi_amip: Already exists, skipping...")
        elif psi_amip is None:
            print("  psi_amip: Missing AMIP raw data, skipping...")
        
        trend_psi_ace2 = None if 'psi_ace2' in existing_files else linregress(psi_ace2.compute(), psi_ace2["time"].values, dim="time")
        if 'psi_ace2' in existing_files:
            print("  psi_ace2: Already exists, skipping...")
        
        trend_psi_ngcm = None if 'psi_ngcm' in existing_files else linregress(psi_ngcm.compute(), psi_ngcm["time"].values, dim="time")
        if 'psi_ngcm' in existing_files:
            print("  psi_ngcm: Already exists, skipping...")
        
        # Compute climatologies (only if not already saved)
        print(f"Computing {season} climatologies...")
        psi_clim_era5 = psi_era5.mean("time") if 'psi_era5' not in existing_files else None
        psi_clim_amip = psi_amip.mean("time") if ('psi_amip' not in existing_files and psi_amip is not None) else None
        psi_clim_ace2 = psi_ace2.mean("time") if 'psi_ace2' not in existing_files else None
        psi_clim_ngcm = psi_ngcm.mean("time") if 'psi_ngcm' not in existing_files else None
        
        # Save trend and climatology files with season suffix (only if computed)
        print(f"Saving {season} stream function trend and climatology files...")
        if 'psi_era5' not in existing_files and trend_psi_era5 is not None:
            _save_trend_and_clim(output_files['psi_era5'], trend_psi_era5, psi_clim_era5)
        if 'psi_amip' not in existing_files and trend_psi_amip is not None:
            _save_trend_and_clim(output_files['psi_amip'], trend_psi_amip, psi_clim_amip)
        if 'psi_ace2' not in existing_files and trend_psi_ace2 is not None:
            _save_trend_and_clim(output_files['psi_ace2'], trend_psi_ace2, psi_clim_ace2)
        if 'psi_ngcm' not in existing_files and trend_psi_ngcm is not None:
            _save_trend_and_clim(output_files['psi_ngcm'], trend_psi_ngcm, psi_clim_ngcm)

        # Save individual-member streamfunction trends for ensemble products
        print(f"Saving {season} stream function individual-member trends...")
        if psi_amip_members is not None and 'itrend_psi_amip' not in existing_itrend_files:
            itrend_psi_amip = linregress(psi_amip_members.compute(), psi_amip_members["time"].values, dim="time")
            itrend_psi_amip.to_netcdf(itrend_output_files['itrend_psi_amip'])
        if psi_ace2_members is not None and 'itrend_psi_ace2' not in existing_itrend_files:
            itrend_psi_ace2 = linregress(psi_ace2_members.compute(), psi_ace2_members["time"].values, dim="time")
            itrend_psi_ace2.to_netcdf(itrend_output_files['itrend_psi_ace2'])
        if psi_ngcm_members is not None and 'itrend_psi_ngcm' not in existing_itrend_files:
            itrend_psi_ngcm = linregress(psi_ngcm_members.compute(), psi_ngcm_members["time"].values, dim="time")
            itrend_psi_ngcm.to_netcdf(itrend_output_files['itrend_psi_ngcm'])

        # Save precomputed Hadley-edge time series (NH and SH)
        print(f"Saving {season} stream function Hadley-edge time series files...")
        ts_specs = [
            ('psi_era5', psi_era5, 'era5'),
            ('psi_amip', psi_amip_members if psi_amip_members is not None else psi_amip, 'amip'),
            ('psi_ace2', psi_ace2_members if psi_ace2_members is not None else psi_ace2, 'ace2'),
            ('psi_ngcm', psi_ngcm_members if psi_ngcm_members is not None else psi_ngcm, 'ngcm'),
        ]
        for key, psi_data, source_name in ts_specs:
            if psi_data is None:
                continue

            if f'{key}_nh' not in existing_ts_files:
                ts_nh = compute_hadley_edge_series(psi_data, hemisphere='NH', target_level=500.0)
                _save_timeseries(
                    ts_output_files[f'{key}_nh'],
                    ts_nh,
                    attrs={
                        'source': source_name,
                        'season': season,
                        'hemisphere_domain': 'NH',
                        'metric': 'hadley_edge_latitude',
                        'target_level_hpa': 500.0,
                    },
                )

            if f'{key}_sh' not in existing_ts_files:
                ts_sh = compute_hadley_edge_series(psi_data, hemisphere='SH', target_level=500.0)
                _save_timeseries(
                    ts_output_files[f'{key}_sh'],
                    ts_sh,
                    attrs={
                        'source': source_name,
                        'season': season,
                        'hemisphere_domain': 'SH',
                        'metric': 'hadley_edge_latitude',
                        'target_level_hpa': 500.0,
                    },
                )

            if f'{key}_nh_strength' not in existing_ts_files:
                ts_nh_strength = compute_hadley_strength_series(psi_data, hemisphere='NH', season=season, target_level=500.0)
                _save_timeseries(
                    ts_output_files[f'{key}_nh_strength'],
                    ts_nh_strength,
                    attrs={
                        'source': source_name,
                        'season': season,
                        'hemisphere_domain': 'NH',
                        'metric': 'hadley_strength',
                        'target_level_hpa': 500.0,
                    },
                )

            if f'{key}_sh_strength' not in existing_ts_files:
                ts_sh_strength = compute_hadley_strength_series(psi_data, hemisphere='SH', season=season, target_level=500.0)
                _save_timeseries(
                    ts_output_files[f'{key}_sh_strength'],
                    ts_sh_strength,
                    attrs={
                        'source': source_name,
                        'season': season,
                        'hemisphere_domain': 'SH',
                        'metric': 'hadley_strength',
                        'target_level_hpa': 500.0,
                    },
                )
        
        print(f"{season} stream function processing complete!")
    
    # Process AIMIP datasets for both seasons
    print("\n" + "="*70)
    print("Processing AIMIP stream function datasets...")
    print("="*70)
    
    _, va_aimip_ids = load_aimip_datasets('va')
    print(f"Found {len(va_aimip_ids)} AIMIP models: {va_aimip_ids}")
    
    for season in seasons:
        print(f"\n--- Processing AIMIP {season} season ---")
        season_suffix = season.lower()
        
        for source_id in va_aimip_ids:
            print(f"\nProcessing AIMIP model: {source_id} ({season})")
            try:
                # Check if output already exists
                out_file = os.path.join(out_dir, f"psi_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc")
                out_file_ts_nh = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_nh_aimip_hadley_edge_timeseries_{yrstart}_{yrend}.nc")
                out_file_ts_sh = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_sh_aimip_hadley_edge_timeseries_{yrstart}_{yrend}.nc")
                out_file_ts_nh_strength = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_nh_aimip_hadley_strength_timeseries_{yrstart}_{yrend}.nc")
                out_file_ts_sh_strength = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_sh_aimip_hadley_strength_timeseries_{yrstart}_{yrend}.nc")

                if os.path.exists(out_file) and os.path.exists(out_file_ts_nh) and os.path.exists(out_file_ts_sh) and os.path.exists(out_file_ts_nh_strength) and os.path.exists(out_file_ts_sh_strength):
                    print(f"  Already exists (trend/clim + NH/SH edge+strength timeseries), skipping...")
                    continue

                if os.path.exists(out_file):
                    print(f"  Trend/climatology file already exists; computing only missing timeseries if needed...")
                
                print(f"  Processing va...")
                ds = load_single_aimip_dataset(source_id, 'va')
                if ds is None:
                    print(f"  Warning: Could not load va")
                    continue
                
                # Detect variable name
                var_detected = detect_var_name(ds, var_aliases['va'])
                if var_detected is None:
                    print(f"  Warning: Could not detect va variable")
                    continue
                
                # Extract variable
                # var_data = ds[var_detected]
                # if 'i' in var_data.dims:
                #     var_data = var_data.assign_coords({'latitude':ds['latitude'].values, 'longtitude':ds['longitude'].values})
                
                # Extract seasonal data
                print(f"    Extracting {season} seasonal data...")
                var_seasonal = extract_seasonal_data(ds, season=season)
                
                # Detect dimension names
                lat_dim = detect_lat_dim(var_seasonal) 
                lev_dim = detect_lev_dim(var_seasonal)
                
                # Compute stream function for each member
                print(f"    Computing stream function...")
                if 'member_id' in var_seasonal.dims:
                    psi_members = []
                    for member in var_seasonal['member_id']:
                        va_member = var_seasonal.sel(member_id=member, drop=True)
                        psi_member = compute_mass_streamfunction(va_member, lat_dim=lat_dim, lev_dim=lev_dim)
                        psi_members.append(psi_member)
                    psi = xr.concat(psi_members, dim='member_id')
                    psi = psi.assign_coords(member_id=var_seasonal['member_id'])
                    psi_mean = psi.mean('member_id')
                    psi_for_ts = psi  # Use full ensemble for time series
                else:
                    psi_mean = compute_mass_streamfunction(var_seasonal, lat_dim=lat_dim, lev_dim=lev_dim)
                    psi_for_ts = psi_mean  # No ensemble dimension
                
                # Compute trend
                print(f"    Computing trend...")
                trend = linregress(psi_mean.compute(), psi_mean["time"].values, dim="time")
                # trend = compute_trend(psi_mean, time_dim='time')

                # Compute climatology
                print(f"    Computing climatology...")
                try:
                    clim = psi_mean.sel(time=slice(1981, 2020)).mean("time")
                except:
                    clim = psi_mean.mean("time")
                
                # Save trend/climatology
                if not os.path.exists(out_file):
                    print(f"    Saving to {out_file}")
                    _save_trend_and_clim(out_file, trend, clim)

                # Save NH/SH Hadley-edge time series (with all ensemble members)
                if not os.path.exists(out_file_ts_nh):
                    ts_nh = compute_hadley_edge_series(psi_for_ts, hemisphere='NH', target_level=500.0)
                    _save_timeseries(
                        out_file_ts_nh,
                        ts_nh,
                        attrs={
                            'source': source_id,
                            'dataset_family': 'AIMIP',
                            'season': season,
                            'hemisphere_domain': 'NH',
                            'metric': 'hadley_edge_latitude',
                            'target_level_hpa': 500.0,
                        },
                    )

                if not os.path.exists(out_file_ts_sh):
                    ts_sh = compute_hadley_edge_series(psi_for_ts, hemisphere='SH', target_level=500.0)
                    _save_timeseries(
                        out_file_ts_sh,
                        ts_sh,
                        attrs={
                            'source': source_id,
                            'dataset_family': 'AIMIP',
                            'season': season,
                            'hemisphere_domain': 'SH',
                            'metric': 'hadley_edge_latitude',
                            'target_level_hpa': 500.0,
                        },
                    )

                if not os.path.exists(out_file_ts_nh_strength):
                    ts_nh_strength = compute_hadley_strength_series(psi_for_ts, hemisphere='NH', season=season, target_level=500.0)
                    _save_timeseries(
                        out_file_ts_nh_strength,
                        ts_nh_strength,
                        attrs={
                            'source': source_id,
                            'dataset_family': 'AIMIP',
                            'season': season,
                            'hemisphere_domain': 'NH',
                            'metric': 'hadley_strength',
                            'target_level_hpa': 500.0,
                        },
                    )

                if not os.path.exists(out_file_ts_sh_strength):
                    ts_sh_strength = compute_hadley_strength_series(psi_for_ts, hemisphere='SH', season=season, target_level=500.0)
                    _save_timeseries(
                        out_file_ts_sh_strength,
                        ts_sh_strength,
                        attrs={
                            'source': source_id,
                            'dataset_family': 'AIMIP',
                            'season': season,
                            'hemisphere_domain': 'SH',
                            'metric': 'hadley_strength',
                            'target_level_hpa': 500.0,
                        },
                    )
                print(f"  ✓ Completed psi")
                
            except Exception as e:
                print(f"  Error processing {source_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*70)
    print("All stream function processing complete!")
    print("="*70)

# %%
if __name__ == "__main__":
    main()

# %%
