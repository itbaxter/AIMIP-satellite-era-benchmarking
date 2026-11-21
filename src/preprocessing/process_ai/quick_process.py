# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
# %%
import xarray as xr
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import glob as glob

from scipy.stats import linregress as _linregress

import psutil

# %%
def linregress(da_y, da_x, dim=None):
    '''xarray-wrapped function of scipy.stats.linregress.
    Note the order of the input arguments x, y is reversed to the original scipy function.'''
    if dim is None:
        dim = [d for d in da_y.dims if d in da_x.dims][0]

    slope, intercept, r, p, stderr = xr.apply_ufunc(_linregress, da_x, da_y,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], [], [], [], []],
        vectorize=True,
        dask='allowed')
    predicted = da_x * slope + intercept

    slope.attrs['long_name'] = 'slope of the linear regression'
    intercept.attrs['long_name'] = 'intercept of the linear regression'
    r.attrs['long_name'] = 'correlation coefficient'
    p.attrs['long_name'] = 'p-value'
    stderr.attrs['long_name'] = 'standard error of the estimated gradient'
    predicted.attrs['long_name'] = 'predicted values by the linear regression model'

    return xr.Dataset(dict(slope=slope, intercept=intercept,
        r=r, p=p, stderr=stderr, predicted=predicted))

def area_weighted_ave(ds):
    if 'lat' not in ds.dims:
        ds = ds.rename({'latitude':'lat','longitude':'lon'})
    coslat = np.cos(np.deg2rad(ds.lat))
    ds,coslat = xr.broadcast(ds,coslat)
    ds = ds * coslat
    #return ds.mean(('lat','lon'),skipna=True)
    return ds.sum(('lat','lon'),skipna=True)/((ds/ds)*coslat).sum(('lat','lon'),skipna=True)

# %%
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
def build_diverging_cmap(cmap_neg, cmap_pos):
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    white = np.ones((20, 4))
    return LinearSegmentedColormap.from_list('custom_div', np.vstack((colors2, white, colors1)))

# === Plot Q2m trends (left column) ===
new_cmap = build_diverging_cmap('Blues', 'Oranges')

# %%
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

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

def preprocess(ds):
    if 'bnds' in ds.coords:
        ds = ds.drop_vars('bnds')
    if 'plev_bnds' in ds.coords:
        ds = ds.drop_vars('plev_bnds')
    
    ds['plev'] = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 5, 1]
    return ds

def process_djf_trend(filepath, varname, season='DJF', mean_dim='lon', mod='other', chunks={'time': 120}, level=None):
    """
    Open a NetCDF file, compute DJF mean and trend for December, and plot.
    
    Parameters
    ----------
    filepath : str or list
        Path to file or list of files (for open_mfdataset)
    varname : str
        Variable name in the file (e.g., 'T', 't')
    mean_dim : str
        Dimension to average over (default 'lon')
    chunks : dict
        Dask chunking for xarray
    level : int or None
        If not None, select this level index before processing
    
    Returns
    -------
    va_djf : xarray.DataArray
        DJF mean for December
    trend : xarray.DataArray
        Linear trend (slope) for December DJF mean
    """
    # Open dataset (single or multi-file) using dask-backed xarray so data stays lazy
    print(filepath)
    if mod == 'era5':
        ds = xr.open_mfdataset(filepath, combine='nested', concat_dim='time', engine='netcdf4', coords='minimal', preprocess=preprocess)
    else:
        if isinstance(filepath, list):
            # Open without specifying chunks first — then rechunk to align with on-disk layout.
            # Enable use_cftime to keep time objects consistent across files (avoids calendar mixing warnings).
            ds = xr.open_mfdataset(filepath, combine='nested', concat_dim='member_id', engine='netcdf4', coords='minimal',preprocess=preprocess)
        else:
            ds = xr.open_dataset(filepath, engine='netcdf4', coords='minimal')


    # Rechunk after opening to avoid the 'specified chunks separate the stored chunks' warning
    # and to keep chunk-count reasonable. Choose chunk sizes that are divisors/multiples
    # of the on-disk chunking when possible.
    try:
        ds = ds.chunk(chunks)
    except Exception:
        # If chunking fails for any reason, continue with the original ds (lazy)
        pass

    # Only cast the variable of interest to float32 to reduce memory use
    da = ds[varname].sortby('time').astype('float32')
    # close the dataset object (data remains dask-backed in `da`)
    try:
        ds.close()
    except Exception:
        pass
    del ds
    if level is not None:
        da = da.isel(level=level)
    
    # Mean over longitude (or other dim)
    if mean_dim in da.dims:
        da = da.mean(mean_dim)
    else:
        da = da.mean('longitude')
    
    va_djf = seasonal(da, season=season)
    del da

    # Rechunk adaptively to avoid exploding the number of dask chunks
    # - combine the full `time` axis into one chunk when short (polyfit operates along time)
    # - tile `lat`/`lon` into a small number of reasonably-sized blocks

    return va_djf

# %%
directories = {
    'ACE2':'',
    'NGCM':'',
    'ERA5':'',
    }

# %%
# Collect file list once and open lazily as a combined dataset to reduce memory use
files = sorted(glob.glob(os.path.join(paths.NGCM_RAW_DIR, "temperature/*nc")))
if not files:
    raise RuntimeError('No files found for pattern')

# Use a dask-friendly chunking strategy; tune these values to your available memory/VRAM
chunks = {'time': 120, 'lat': 32, 'lon': 32}

va_djf = process_djf_trend(files, season='JJA', varname='temperature', chunks=chunks)

print(va_djf)
# Stream results to disk (these operations will compute in chunks, not all at once)
va_djf.to_netcdf('./data/ta_ngcm_jja_test.nc',mode='w')


# %%

# Collect file list once and open lazily as a combined dataset to reduce memory use
files = sorted(glob.glob(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/ta/*nc")))
#files = sorted(glob.glob('./*plevs.nc'))
if not files:
    raise RuntimeError('No files found for pattern')

# Use a dask-friendly chunking strategy; tune these values to your available memory/VRAM
chunks = {'time': 120, 'lat': 32, 'lon': 32}

va_djf = process_djf_trend(files, varname='T', chunks=chunks)

print(va_djf)
# Stream results to disk (these operations will compute in chunks, not all at once)
va_djf.to_netcdf('./data/ta_ace2_test.nc',mode='w')
# trend.to_netcdf('./trend_va_amip.nc')

# %%
# Collect file list once and open lazily as a combined dataset to reduce memory use
files = sorted(glob.glob(os.path.join(paths.NGCM_RAW_DIR, "temperature/*nc")))
if not files:
    raise RuntimeError('No files found for pattern')

# Use a dask-friendly chunking strategy; tune these values to your available memory/VRAM
chunks = {'time': 120, 'lat': 32, 'lon': 32}

va_djf = process_djf_trend(files, season='JJA', varname='temperature', chunks=chunks)

print(va_djf)
# Stream results to disk (these operations will compute in chunks, not all at once)
va_djf.to_netcdf('./data/ta_ngcm_jja_test.nc',mode='w')



# %%
# Collect file list once and open lazily as a combined dataset to reduce memory use
#files = sorted(glob.glob(os.path.join(paths.PROCESS_AI_DIR, "data/ERA5/era5_v_*monmean.nc")))
files = sorted(glob.glob(os.path.join(paths.SCRATCH_DIR, 'NeuralGCM_Decadal_Simulations/ERA5/ta/*monmean.nc')))

if not files:
    raise RuntimeError('No files found for pattern')

# Use a dask-friendly chunking strategy; tune these values to your available memory/VRAM
chunks = {'time': 120, 'lat': 32, 'lon': 32}

va_djf = process_djf_trend(files, varname='t', mod='era5', chunks=chunks)

print(va_djf)
# Stream results to disk (these operations will compute in chunks, not all at once)
va_djf.to_netcdf('./data/ta_era5_jja.nc',mode='w')


# %%
# Collect file list once and open lazily as a combined dataset to reduce memory use
files = sorted(glob.glob(os.path.join(paths.PROJECT_DIR, "AMIP6/ta/Amon/64x128/*nc")))
if not files:
    raise RuntimeError('No files found for pattern')

# Use a dask-friendly chunking strategy; tune these values to your available memory/VRAM
chunks = {'time': 120, 'lat': 32, 'lon': 32}

va_djf = process_djf_trend(files, varname='ta', chunks=chunks)

print(va_djf)
# Stream results to disk (these operations will compute in chunks, not all at once)
va_djf.to_netcdf('./data/ta_amip_jja.nc',mode='w')


