"""
Shared utilities for DJF/JJA plotting of AIMIP datasets.
Includes trend computation, seasonal filtering, variable auto-detection, MSF calculation.
"""

import xarray as xr
import numpy as np
import pandas as pd
from copy import deepcopy
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import linregress as _linregress

try:
    import healpy as hp
    HAS_HEALPY = True
except ImportError:
    HAS_HEALPY = False
    hp = None

try:
    import xesmf as xe
    HAS_XESMF = True
except ImportError:
    HAS_XESMF = False
    print("Warning: xesmf not available. Regridding from unstructured grids will not work.")


def build_diverging_cmap(cmap_neg, cmap_pos):
    """Build diverging colormap from two sequential colormaps (Blue-Orange style)."""
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    white = np.ones((20, 4))
    return LinearSegmentedColormap.from_list('custom_div', np.vstack((colors2, white, colors1)))


def linregress(da_y, da_x, dim=None):
    """xarray-wrapped function of scipy.stats.linregress.
    Note: order of input arguments x, y is reversed to original scipy function."""
    if dim is None:
        dim = [d for d in da_y.dims if d in da_x.dims][0]

    # Broadcast da_x to match da_y dimensions
    da_x_broadcast = da_x.broadcast_like(da_y)
    print(da_x_broadcast)

    slope, intercept, r, p, stderr = xr.apply_ufunc(_linregress, da_x, da_y,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], [], [], [], []],
        vectorize=True,
        dask='allowed')
    predicted = da_x_broadcast * slope + intercept

    slope.attrs['long_name'] = 'slope of the linear regression'
    intercept.attrs['long_name'] = 'intercept of the linear regression'
    r.attrs['long_name'] = 'correlation coefficient'
    p.attrs['long_name'] = 'p-value'
    stderr.attrs['long_name'] = 'standard error of the estimated gradient'
    predicted.attrs['long_name'] = 'predicted values by the linear regression model'

    return xr.Dataset(dict(slope=slope, intercept=intercept,
        r=r, p=p, stderr=stderr, predicted=predicted))


def detect_var_name(ds, expected_vars):
    """Auto-detect variable name in dataset.
    
    Parameters:
    - ds: xarray Dataset
    - expected_vars: list of possible variable names
    
    Returns:
    - first matching variable name, or None
    """
    for var in expected_vars:
        if var in ds.data_vars:
            return var
    return None


def detect_lat_dim(ds):
    """Detect latitude dimension name."""
    for dim in ds.dims:
        if 'lat' in dim.lower():
            return dim
    return None


def detect_lon_dim(ds):
    """Detect longitude dimension name."""
    for dim in ds.dims:
        if 'lon' in dim.lower():
            return dim
    return None


def detect_lev_dim(ds):
    """Detect vertical level dimension name."""
    for dim in ds.dims:
        if any(x in dim.lower() for x in ['level', 'lev', 'plev', 'model_layer']):
            return dim
    return None


def detect_time_dim(ds):
    """Detect time dimension name."""
    for dim in ds.dims:
        if 'time' in dim.lower():
            return dim
    return None


def is_unstructured_grid(ds):
    """Check if dataset has unstructured grid.
    
    Returns True if:
    - lat/lon are 2D coordinates (cubed sphere, some spectral element grids)
    - lat/lon are 1D coordinates indexed by unstructured dimension like 'i', 'ncells' (HEALPix, etc.)
    """
    lat_dim = detect_lat_dim(ds)
    lon_dim = detect_lon_dim(ds)
    
    # Case 1: Check dimension-based lat/lon (cubed sphere, etc.)
    if lat_dim is not None and lon_dim is not None:
        if lat_dim in ds.coords and lon_dim in ds.coords:
            lat_coord = ds[lat_dim]
            lon_coord = ds[lon_dim]
            
            # If lat/lon have more than 1 dimension, it's unstructured
            if lat_coord.ndim > 1 or lon_coord.ndim > 1:
                return True
    
    # Case 2: Check for coordinate variables 'latitude' and 'longitude' 
    # that are not dimensions (HEALPix, some unstructured grids)
    if 'latitude' in ds.coords and 'longitude' in ds.coords:
        lat_coord = ds['latitude']
        lon_coord = ds['longitude']
        
        # If latitude/longitude exist but are not dimensions, it's unstructured
        if 'latitude' not in ds.dims and 'longitude' not in ds.dims:
            # Check if they share an unstructured dimension (like 'i', 'ncells', etc.)
            if lat_coord.dims == lon_coord.dims and len(lat_coord.dims) > 0:
                # The dimension should not be 'lat' or 'lon'
                unstructured_dim = lat_coord.dims[0]
                if unstructured_dim not in ['lat', 'lon', 'latitude', 'longitude']:
                    return True
    
    return False


def add_latlon_to_dlesym(
    dlesm_ds: xr.Dataset,
    nside: int = 64,
    face_dim: str = 'face',
    width_dim: str = 'width',
    height_dim: str = 'height',
    lat_name: str = 'lat',
    lon_name: str = 'lon',
    ipix_name: str = 'i',
) -> xr.Dataset:
    """Add lat/lon variables and stacked HEALPix index to a DLESyM dataset.

    DLESyM datasets can be stored on face/width/height HEALPix layout without
    explicit lat/lon variables. This function computes lat/lon and ipix, adds
    them as variables, and stacks to a single cell dimension for regridding.
    """
    if not HAS_HEALPY:
        raise ImportError("healpy is required for add_latlon_to_dlesym")

    dlesm_ds_out = deepcopy(dlesm_ds)

    assert face_dim in dlesm_ds_out.dims, f"Missing required dim: {face_dim}"
    assert width_dim in dlesm_ds_out.dims, f"Missing required dim: {width_dim}"
    assert height_dim in dlesm_ds_out.dims, f"Missing required dim: {height_dim}"
    assert dlesm_ds_out.sizes[height_dim] == nside, "height dim size"
    assert dlesm_ds_out.sizes[width_dim] == nside, "width dim size"
    assert dlesm_ds_out.sizes[face_dim] == 12, "face dim size"

    F, Y, X = xr.broadcast(
        dlesm_ds_out[face_dim],
        dlesm_ds_out[height_dim],
        dlesm_ds_out[width_dim],
    )
    ipix = hp.xyf2pix(nside, X.values, Y.values, F.values, nest=False)
    lon, lat = hp.pix2ang(nside, ipix, lonlat=True, nest=False)

    # Required orientation fix for DLESyM face/xy ordering.
    lon = lon[:, ::-1, ::-1]
    lat = lat[:, ::-1, ::-1]

    dlesm_ds_out[lon_name] = xr.DataArray(lon, dims=[face_dim, width_dim, height_dim])
    dlesm_ds_out[lat_name] = xr.DataArray(lat, dims=[face_dim, width_dim, height_dim])
    dlesm_ds_out[ipix_name] = xr.DataArray(ipix, dims=[face_dim, width_dim, height_dim])

    dlesm_ds_out = dlesm_ds_out.stack({"cell": [face_dim, width_dim, height_dim]})
    dlesm_ds_out = dlesm_ds_out.sortby(ipix_name)
    dlesm_ds_out = dlesm_ds_out.drop_vars([face_dim, width_dim, height_dim], errors='ignore')
    dlesm_ds_out = dlesm_ds_out.rename({"cell": ipix_name})
    return dlesm_ds_out


def regrid_to_latlon(ds, ds_out=None, dlat=1.0, dlon=1.0, method='bilinear'):
    """Regrid unstructured grid dataset to regular lat/lon grid using xesmf.
    
    Parameters:
    - ds: xarray Dataset with unstructured grid
    - ds_out: Target grid Dataset (if None, creates regular grid with dlat/dlon spacing)
    - dlat: latitude resolution in degrees (default: 1.0, used only if ds_out is None)
    - dlon: longitude resolution in degrees (default: 1.0, used only if ds_out is None)
    - method: regridding method ('bilinear', 'conservative', 'nearest')
    
    Returns:
    - Regridded xarray Dataset with regular lat/lon grid
    """
    if not HAS_XESMF:
        raise ImportError("xesmf is required for regridding. Install with: pip install xesmf")
    
    # Detect original coordinate names
    lat_name = detect_lat_dim(ds)
    lon_name = detect_lon_dim(ds)
    
    # Handle case where lat/lon are coordinate variables but not dimensions (HEALPix, etc.)
    if lat_name is None and 'latitude' in ds.coords:
        lat_name = 'latitude'
    if lon_name is None and 'longitude' in ds.coords:
        lon_name = 'longitude'
    
    if lat_name is None or lon_name is None:
        raise ValueError("Cannot find latitude/longitude coordinates in dataset")
    
    # Rename to standard names for xesmf
    rename_dict = {}
    if lat_name != 'lat':
        rename_dict[lat_name] = 'lat'
    if lon_name != 'lon':
        rename_dict[lon_name] = 'lon'
    
    if rename_dict:
        ds = ds.rename(rename_dict)
    
    # If no target grid provided, create one with specified spacing
    if ds_out is None:
        print(f"    Regridding unstructured grid to {dlat}°x{dlon}° regular grid...")
        lat_out = np.arange(-90 + dlat/2, 90, dlat)
        lon_out = np.arange(0, 360, dlon)
        
        ds_out = xr.Dataset({
            'lat': (['lat'], lat_out),
            'lon': (['lon'], lon_out),
        })
    else:
        # Ensure target grid has standard names
        ds_out_renamed = {}
        
        # Find lat coordinate in ds_out
        lat_out_name = None
        if 'lat' in ds_out.coords:
            lat_out_name = 'lat'
        elif 'latitude' in ds_out.coords:
            lat_out_name = 'latitude'
        else:
            for coord in ds_out.coords:
                if 'lat' in coord.lower():
                    lat_out_name = coord
                    break
        
        # Find lon coordinate in ds_out
        lon_out_name = None
        if 'lon' in ds_out.coords:
            lon_out_name = 'lon'
        elif 'longitude' in ds_out.coords:
            lon_out_name = 'longitude'
        else:
            for coord in ds_out.coords:
                if 'lon' in coord.lower():
                    lon_out_name = coord
                    break
        
        # Rename if necessary
        if lat_out_name != 'lat' or lon_out_name != 'lon':
            rename_out = {}
            if lat_out_name and lat_out_name != 'lat':
                rename_out[lat_out_name] = 'lat'
            if lon_out_name and lon_out_name != 'lon':
                rename_out[lon_out_name] = 'lon'
            ds_out = ds_out.rename(rename_out)
        
        print(f"    Regridding unstructured grid to target grid ({ds_out['lat'].size}×{ds_out['lon'].size} points)...")
    
    # Try regridding with error handling for memory issues
    try:
        # Create regridder
        regridder = xe.Regridder(ds, ds_out, method=method, periodic=True)
        
        # Regrid each variable separately to avoid memory issues
        ds_regridded_vars = {}
        for var in ds.data_vars:
            print(f"      Regridding variable: {var}")
            ds_regridded_vars[var] = regridder(ds[var])
        
        # Combine regridded variables
        ds_regridded = xr.Dataset(ds_regridded_vars)
        
        # Preserve attributes
        ds_regridded.attrs = ds.attrs
        for var in ds_regridded.data_vars:
            if var in ds.data_vars:
                ds_regridded[var].attrs = ds[var].attrs
        
        # Clean up
        regridder.clean_weight_file()
        
        print(f"    ✓ Regridding complete")
        
        return ds_regridded
        
    except MemoryError as e:
        print(f"    ✗ Memory error during regridding: {e}")
        print(f"    → Trying with nearest-neighbor method (lower memory)...")
        
        try:
            # Fallback to nearest neighbor which uses less memory
            regridder = xe.Regridder(ds, ds_out, method='nearest_s2d', periodic=True)
            
            ds_regridded_vars = {}
            for var in ds.data_vars:
                print(f"      Regridding variable: {var} (nearest-neighbor)")
                ds_regridded_vars[var] = regridder(ds[var])
            
            ds_regridded = xr.Dataset(ds_regridded_vars)
            ds_regridded.attrs = ds.attrs
            for var in ds_regridded.data_vars:
                if var in ds.data_vars:
                    ds_regridded[var].attrs = ds[var].attrs
            
            regridder.clean_weight_file()
            print(f"    ✓ Regridding complete (nearest-neighbor fallback)")
            
            return ds_regridded
            
        except Exception as e2:
            print(f"    ✗ Nearest-neighbor also failed: {e2}")
            print(f"    → Returning data on original unstructured grid")
            return ds
    
    except Exception as e:
        print(f"    ✗ Regridding error: {e}")
        print(f"    → Returning data on original unstructured grid")
        return ds


def seasonal(da, season='DJF'):
    if season == 'DJF':
        # DJF mean for December
        va_djf = da.resample(time='QS-DEC').mean('time')
        va_djf = va_djf.sel(time=va_djf['time.month'] == 12)
        va_djf = va_djf.assign_coords(time=va_djf['time.year'])
    elif season == 'JJA':
        va_djf = da.resample(time='QS-JUN').mean('time')
        va_djf = va_djf.sel(time=va_djf['time.month'] == 6)
        va_djf = va_djf.assign_coords(time=va_djf['time.year'])
    elif season == 'ANNUAL':
        va_djf = da.resample(time='1YS').mean('time')
        va_djf = va_djf.assign_coords(time=va_djf['time.year'])
    else:
        raise ValueError(f"Unsupported season: {season}")
    return va_djf

def get_season(ds, season='DJF'):
    """Extract season from xarray Dataset using xarray season accessor.
    
    Parameters:
    - ds: xarray Dataset with time dimension
    - season: 'DJF', 'MAM', 'JJA', or 'SON'
    
    Returns:
    - Subset of ds for the specified season with one mean value per year
    """
    time_dim = detect_time_dim(ds)
    if time_dim is None:
        raise ValueError("Could not detect time dimension")

    return seasonal(ds, season=season)

def compute_cBottle_zmean(ds, lats, hist_opts=dict(bins=181, range=(-90, 90))):
    varsum_per_bin, _ = np.histogram(
        lats, weights=ds, **hist_opts
    )

    cells_per_bin, lat_bins = np.histogram(lats, **hist_opts)

    zonal_mean = varsum_per_bin / cells_per_bin

    return zonal_mean

def compute_zonal_mean(ds, var_name=None):
    """Compute zonal mean by averaging over longitude.
    
    Parameters:
    - ds: xarray Dataset or DataArray
    - var_name: variable name (if ds is Dataset)
    
    Returns:
    - Zonal mean DataArray
    """
    if isinstance(ds, xr.Dataset):
        da = ds[var_name].compute()
    else:
        da = ds

    if 'i' in ds.dims:
        hist_opts = dict(bins=181, range=(-90, 90))
        cells_per_bin, lat_bins = np.histogram(ds.latitude, **hist_opts)

        zonal_mean = xr.apply_ufunc(
            compute_cBottle_zmean,
            da,
            ds.latitude.compute(),
            input_core_dims=[['i'], ['i']],
            output_core_dims=[["lat"]],
            vectorize=True,
        )
        zonal_mean = zonal_mean.assign_coords(lat=0.5 * (lat_bins[1:] + lat_bins[:-1]))
        return zonal_mean

    else:     
        try:
            lon_dim = detect_lon_dim(da)
            if lon_dim is None:
                raise ValueError("Could not detect longitude dimension")


            return da.mean(dim=lon_dim)
        except:
            # print("Error computing zonal mean, returning original data")
            return da


def compute_climatology(ds, var_name=None, time_dim=None):
    """Compute temporal mean (climatology).
    
    Parameters:
    - ds: xarray Dataset or DataArray
    - var_name: variable name (if ds is Dataset)
    - time_dim: time dimension name (auto-detect if None)
    
    Returns:
    - Climatology DataArray
    """
    if isinstance(ds, xr.Dataset):
        da = ds[var_name]
    else:
        da = ds
    
    if time_dim is None:
        time_dim = detect_time_dim(da)
    
    if time_dim is None:
        raise ValueError("Could not detect time dimension")
    
    # Use skipna=True to handle NaN values robustly
    return da.mean(dim=time_dim, skipna=True)


def compute_trend(ds, var_name=None, time_dim=None):
    """Compute linear trend of a variable over time with statistical significance.
    
    Uses scipy.stats.linregress to compute trends and p-values.
    Properly handles NaN values by dropping along time dimension.
    
    Parameters:
    - ds: xarray Dataset or DataArray
    - var_name: variable name (if ds is Dataset)
    - time_dim: time dimension name (auto-detect if None)
    
    Returns:
    - xarray Dataset with slope, intercept, r, p, stderr, predicted
    """
    if isinstance(ds, xr.Dataset):
        da = ds[var_name]
    else:
        da = ds
    
    if time_dim is None:
        time_dim = detect_time_dim(da)
    
    if time_dim is None:
        raise ValueError("Could not detect time dimension")
    
    # Drop NaN values along time dimension only, preserving spatial dimensions
    # This allows for missing data at different times for different spatial points
    da = da.dropna(dim=time_dim, how='all')  # Drop times where ALL points are NaN
    
    # Create a numeric time coordinate (years from start)
    # This gives us the x-axis for linear regression
    time_values = da[time_dim].values
    # if hasattr(time_values[0], 'year'):
    #     # If it's a datetime-like object, extract years
    #     years = np.array([t.year if hasattr(t, 'year') else int(t) for t in time_values])
    # else:
    #     # If it's already numeric (year values)
    #     years = time_values.astype(float)
    
    # # Normalize years to start from 0 for numerical stability
    # # (avoids precision loss when fitting with large year numbers like 1981-2014)
    # years_normalized = years - years[0]
    
    # # Create DataArray for x-axis (time in years since start)
    # time_da = xr.DataArray(years_normalized, dims=[time_dim], coords={time_dim: da[time_dim]})

    if time_dim == 'year':
        time_da = da[time_dim]
    else:
        try:
            time_da = da[time_dim].dt.year
        except Exception as e:
            print(f"Error extracting year from time dimension: {e}")
            time_da = da[time_dim].astype(float)  # Fallback to numeric if not datetime-like

    print(da)
    # Use linregress function to compute trend with p-values
    trend_ds = linregress(da.compute(), time_da, dim=time_dim)
    
    # Add units and metadata
    trend_ds['slope'].attrs['units'] = 'units/year'
    
    return trend_ds


def compute_mass_stream_function(va_ds, lat_dim=None, lev_dim=None):
    """Compute mass stream function from meridional wind.
    
    PSI = (2πa cos(lat) / g) ∫[p_top to p] va dp
    
    Note: This function expects ZONAL-MEAN meridional wind. If va_ds contains
    longitude dimension, it will be automatically averaged.
    
    Parameters:
    - va_ds: xarray DataArray of meridional wind (m/s)
    - lat_dim: latitude dimension name (auto-detect if None)
    - lev_dim: level dimension name (auto-detect if None)
    
    Returns:
    - Mass stream function DataArray in units of 10^10 kg/s
    """
    # Compute zonal mean if longitude dimension exists
    #lon_dim = detect_lon_dim(va_ds)
    #if lon_dim is not None and lon_dim in va_ds.dims:
    #    print(f"    Computing zonal mean before MSF calculation...")
    va_ds = compute_zonal_mean(va_ds, var_name='va')


    if lat_dim is None:
        lat_dim = detect_lat_dim(va_ds)
    if lev_dim is None:
        lev_dim = detect_lev_dim(va_ds)
    
    if lat_dim is None or lev_dim is None:
        raise ValueError("Could not detect lat and/or lev dimensions")
    
    # Physical constants
    earth_radius = 6.371e6  # meters
    gravity = 9.81  # m/s^2
    
    # Get latitude and level values
    lat_vals = va_ds[lat_dim].values
    lev_vals = va_ds[lev_dim].values
    
    # Convert latitude to radians
    lat_rad = np.deg2rad(lat_vals)
    cos_lat = np.cos(lat_rad)
    
    # Ensure level is in Pa, convert if necessary
    if lev_vals.max() < 1000:
        # Assuming hPa
        lev_pa = lev_vals * 100.0
    else:
        lev_pa = lev_vals
    
    # Validate pressure values are physical
    if np.any(lev_pa < 0) or np.any(lev_pa > 110000):
        raise ValueError(f"Pressure values out of physical range: {lev_pa.min():.1f} - {lev_pa.max():.1f} Pa")
    
    # Compute pressure thickness (dp) using centered differences with edge handling
    # This ensures all levels contribute to the integral
    dp = np.zeros_like(lev_pa)
    if len(lev_pa) == 1:
        dp[0] = lev_pa[0]  # Single level case
    elif len(lev_pa) == 2:
        dp[0] = abs(lev_pa[1] - lev_pa[0]) / 2
        dp[1] = abs(lev_pa[1] - lev_pa[0]) / 2
    else:
        # First level: half-distance to next level
        dp[0] = abs(lev_pa[1] - lev_pa[0]) / 2
        # Middle levels: centered difference
        dp[1:-1] = abs(lev_pa[2:] - lev_pa[:-2]) / 2
        # Last level: half-distance to previous level
        dp[-1] = abs(lev_pa[-1] - lev_pa[-2]) / 2
    
    # Convert dp to xarray DataArray
    dp_da = xr.DataArray(dp, dims=[lev_dim], coords={lev_dim: va_ds[lev_dim]})
    
    factor = (2 * np.pi * earth_radius * cos_lat / gravity)
    factor_da = xr.DataArray(factor, dims=[lat_dim], coords={lat_dim: va_ds[lat_dim]})

    # Integrate va over pressure levels from TOA (low pressure) to surface (high pressure)
    # Sort by pressure level ASCENDING (TOA to surface: low pressure to high pressure)
    # PSI(p) = (2π a cos(lat) / g) * ∫[p_top to p] va dp
    # cumsum will integrate from first element (TOA) downward
    va_sorted = va_ds.sortby(lev_dim, ascending=True)  # Low to high pressure (TOA to surface)
    dp_sorted = dp_da.sortby(lev_dim, ascending=True)
    
    # Cumulative sum integrates from TOA (low pressure) downward to surface
    psi = factor_da * (va_sorted * dp_sorted).cumsum(dim=lev_dim)
    
    # Verify boundary condition: PSI should be ~0 at TOA (first level)
    # Note: Not enforcing this strictly as some numerical error is expected
    
    # Convert to 10^10 kg/s (standard units for stream function)
    psi = psi / 1e10
    
    psi.attrs['long_name'] = 'Mass Stream Function'
    psi.attrs['units'] = '10^10 kg/s'
    
    return psi


def get_vertical_coordinate_type(ds):
    """Detect vertical coordinate type (plev-based or model_layer-based).
    
    Returns:
    - 'plev': if pressure-based coordinate exists
    - 'model_layer': if model_layer coordinate exists
    - None: if neither found
    """
    lev_dim = detect_lev_dim(ds)
    if lev_dim is None:
        return None
    
    if 'model_layer' in lev_dim.lower():
        return 'model_layer'
    else:
        return 'plev'


def standardize_dim_names(ds, mapping=None):
    """Standardize dimension names across datasets.
    
    Parameters:
    - ds: xarray Dataset
    - mapping: dict of {current_name: standard_name} (auto-detect if None)
    
    Returns:
    - Dataset with standardized dimension names
    """
    if mapping is None:
        mapping = {}
        
        # Auto-detect and map
        lat_dim = detect_lat_dim(ds)
        if lat_dim and lat_dim != 'lat':
            mapping[lat_dim] = 'lat'
        
        lon_dim = detect_lon_dim(ds)
        if lon_dim and lon_dim != 'lon':
            mapping[lon_dim] = 'lon'
        
        lev_dim = detect_lev_dim(ds)
        if lev_dim and lev_dim not in ['level', 'model_layer']:
            mapping[lev_dim] = 'level'
        
        time_dim = detect_time_dim(ds)
        if time_dim and time_dim != 'time':
            mapping[time_dim] = 'time'
    
    if mapping:
        return ds.rename(mapping)
    return ds


def subset_time_range(ds, start_year=1980, end_year=2014):
    """Subset dataset to a specific time range.
    
    Parameters:
    - ds: xarray Dataset
    - start_year: start year (inclusive)
    - end_year: end year (inclusive)
    
    Returns:
    - Subset Dataset
    """
    time_dim = detect_time_dim(ds)
    if time_dim is None:
        raise ValueError("Could not detect time dimension")
    
    return ds.sel({time_dim: slice(f'{start_year}-01-01', f'{end_year}-12-31')})
