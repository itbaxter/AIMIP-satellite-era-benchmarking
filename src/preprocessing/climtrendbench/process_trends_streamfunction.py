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
import gc
import numpy as np
import xarray as xr
from scipy.stats import linregress as _linregress
from utils.aimip_utils import (
    detect_var_name,
    get_season, compute_zonal_mean,
    detect_lat_dim, detect_lev_dim,
    compute_trend, compute_mass_stream_function as compute_mass_streamfunction
)

# %%
# Constants for stream function calculation
EARTH_RADIUS = 6.371e6  # m
GRAVITY = 9.81  # m/s^2

# Keep xarray's open-file cache bounded for lower memory/file-handle pressure.
xr.set_options(file_cache_maxsize=4)


def _linregress_safe_1d(x, y):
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


def linregress(da_y, da_x, dim=None, safe=False):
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
        _linregress_safe_1d if safe else _linregress,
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


def _save_trend_and_clim(out_path, trend_ds, climatology_da):
    """Save trend dataset with climatology"""
    out = trend_ds.copy()
    out["climatology"] = climatology_da
    out.to_netcdf(out_path)


def _close_xarray_obj(obj):
    if obj is None:
        return
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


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


def extract_annual_data(da):
    annual_mean = da.groupby('time.year').mean('time', skipna=True)
    return annual_mean.rename({'year': 'time'})


def _compute_psi_products(va_data):
    """Return (psi_mean, psi_for_timeseries, psi_memberwise_or_none)."""
    if va_data is None:
        return None, None, None
    if 'member_id' in va_data.dims:
        members = []
        member_vals = np.asarray(va_data['member_id'].values)
        for member in member_vals:
            va_member = va_data.sel(member_id=member, drop=True)
            members.append(compute_mass_streamfunction(va_member))
        psi_members = xr.concat(members, dim='member_id').assign_coords(member_id=member_vals)
        psi_mean = psi_members.mean('member_id')
        return psi_mean, psi_members, psi_members
    psi = compute_mass_streamfunction(va_data)
    return psi, psi, None


def _load_va_for_period(data_dir, period_label, source_name, var_aliases, time_slice):
    if period_label == 'JJA':
        file_map = {
            'era5': 'va_era5_jja.nc',
            'amip': 'va_amip_jja.nc',
            'ace2': 'va_ace2.jja.nc',
            'ngcm': 'va_ngcm_jja.nc',
        }
    else:
        file_map = {
            'era5': 'va_era5.nc',
            'amip': 'va_amip.nc',
            'ace2': 'va_ace2.nc',
            'ngcm': 'va_ngcm.nc',
        }

    path = os.path.join(data_dir, file_map[source_name])
    if not os.path.exists(path):
        return None

    ds = xr.open_dataset(path, engine='netcdf4', chunks={'time': 120})
    var_name = detect_var_name(ds, var_aliases['va'])
    if var_name is None:
        _close_xarray_obj(ds)
        return None

    da = ds[var_name].sel(time=time_slice)
    if period_label == 'ANN':
        da = extract_annual_data(da)
    _close_xarray_obj(ds)
    return da


# =============================================================================
# USER CONFIG (aligned style with process_trends_main_new.py)
# =============================================================================
OUTPUT_DIR = (
    os.path.join(paths.CTB_DIR, "data/plev_trends")
)
BASELINE_KEYS = ['psi_era5', 'psi_amip', 'psi_ace2', 'psi_ngcm']
PROCESS_AIMIP = True
AIMIP_MODELS = None
PERIODS = [('ANN', 'annual'), ('JJA', 'jja'), ('DJF', 'djf')]


def main():
    cfg = {
        'out_dir': OUTPUT_DIR,
        'baseline_keys': list(BASELINE_KEYS),
        'process_aimip': bool(PROCESS_AIMIP),
        'aimip_models': frozenset(AIMIP_MODELS) if AIMIP_MODELS is not None else None,
        'periods': list(PERIODS),
    }

    base_dir = paths.CTB_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, '../process_AI/data'))
    out_dir = cfg['out_dir']
    ts_out_dir = os.path.join(out_dir, 'domain_timeseries')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ts_out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2014
    time_slice = slice(f'{yrstart}-01-01', f'{yrend}-12-31')
    var_aliases = {'va': ['va', 'v', 'v_component_of_wind', 'V']}

    print("=" * 70)
    print("process_trends_streamfunction: HSF trends + Hadley diagnostics")
    print(f"  Input:  {data_dir}")
    print(f"  Output: {out_dir}")
    print(f"  Periods: {[p[0] for p in cfg['periods']]}")
    print(f"  Baselines: {cfg['baseline_keys']}")
    print(f"  AIMIP: {'yes' if cfg['process_aimip'] else 'no'}")
    print("=" * 70)

    baseline_source_map = {
        'psi_era5': 'era5',
        'psi_amip': 'amip',
        'psi_ace2': 'ace2',
        'psi_ngcm': 'ngcm',
    }

    for period_label, season_suffix in cfg['periods']:
        print("\n" + "=" * 70)
        print(f"BASELINES — period {period_label} ({season_suffix})")
        print("=" * 70)

        baseline_products = {}
        for key in cfg['baseline_keys']:
            src = baseline_source_map.get(key)
            if src is None:
                continue
            baseline_products[key] = _load_va_for_period(data_dir, period_label, src, var_aliases, time_slice)

        for key in cfg['baseline_keys']:
            if key not in baseline_products or baseline_products[key] is None:
                print(f"  Missing input for {key}; skipping")
                continue

            psi_out = os.path.join(out_dir, f"{key}_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc")
            itrend_out = os.path.join(out_dir, f"{key}_{season_suffix}_itrend_{yrstart}_{yrend}.nc")
            source_short = key.replace('psi_', '')
            ts_files = {
                'nh': os.path.join(ts_out_dir, f"{key}_{season_suffix}_nh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
                'sh': os.path.join(ts_out_dir, f"{key}_{season_suffix}_sh_hadley_edge_timeseries_{yrstart}_{yrend}.nc"),
                'nh_strength': os.path.join(ts_out_dir, f"{key}_{season_suffix}_nh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
                'sh_strength': os.path.join(ts_out_dir, f"{key}_{season_suffix}_sh_hadley_strength_timeseries_{yrstart}_{yrend}.nc"),
            }

            need_any = (not os.path.exists(psi_out)) or any(not os.path.exists(v) for v in ts_files.values())
            if not need_any:
                print(f"  Skip (exists): {key}")
                _close_xarray_obj(baseline_products[key])
                baseline_products[key] = None
                continue

            psi_mean = psi_for_ts = psi_members = None
            try:
                print(f"  Computing HSF for {key}...")
                psi_mean, psi_for_ts, psi_members = _compute_psi_products(baseline_products[key])

                if psi_mean is not None and not os.path.exists(psi_out):
                    trend = linregress(psi_mean.chunk({'time': -1}), psi_mean['time'].values, dim='time', safe=('ngcm' in key))
                    clim = psi_mean.mean('time')
                    _save_trend_and_clim(psi_out, trend, clim)
                    _close_xarray_obj(trend)
                    _close_xarray_obj(clim)

                if psi_members is not None and not os.path.exists(itrend_out):
                    itrend = linregress(psi_members.chunk({'time': -1}), psi_members['time'].values, dim='time', safe=('ngcm' in key))
                    itrend.to_netcdf(itrend_out)
                    _close_xarray_obj(itrend)

                season_for_metric = 'JJA' if period_label in ('ANN', 'JJA') else 'DJF'
                if not os.path.exists(ts_files['nh']):
                    ts_nh = compute_hadley_edge_series(psi_for_ts, hemisphere='NH', target_level=500.0)
                    _save_timeseries(ts_files['nh'], ts_nh, attrs={'source': source_short, 'period': period_label, 'metric': 'hadley_edge_latitude'})
                if not os.path.exists(ts_files['sh']):
                    ts_sh = compute_hadley_edge_series(psi_for_ts, hemisphere='SH', target_level=500.0)
                    _save_timeseries(ts_files['sh'], ts_sh, attrs={'source': source_short, 'period': period_label, 'metric': 'hadley_edge_latitude'})
                if not os.path.exists(ts_files['nh_strength']):
                    ts_nh_s = compute_hadley_strength_series(psi_for_ts, hemisphere='NH', season=season_for_metric, target_level=500.0)
                    _save_timeseries(ts_files['nh_strength'], ts_nh_s, attrs={'source': source_short, 'period': period_label, 'metric': 'hadley_strength'})
                if not os.path.exists(ts_files['sh_strength']):
                    ts_sh_s = compute_hadley_strength_series(psi_for_ts, hemisphere='SH', season=season_for_metric, target_level=500.0)
                    _save_timeseries(ts_files['sh_strength'], ts_sh_s, attrs={'source': source_short, 'period': period_label, 'metric': 'hadley_strength'})
            finally:
                _close_xarray_obj(psi_mean)
                _close_xarray_obj(psi_for_ts)
                _close_xarray_obj(psi_members)
                _close_xarray_obj(baseline_products[key])
                baseline_products[key] = None
                gc.collect()

    if cfg['process_aimip']:
        print("\n" + "=" * 70)
        print("AIMIP — streamfunction products")
        print("=" * 70)
        _, va_aimip_ids = load_aimip_datasets('va')
        if cfg['aimip_models'] is not None:
            va_aimip_ids = [m for m in va_aimip_ids if m in cfg['aimip_models']]
        print(f"Models: {va_aimip_ids}")

        for period_label, season_suffix in cfg['periods']:
            for source_id in va_aimip_ids:
                out_file = os.path.join(out_dir, f"psi_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc")
                out_nh = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_nh_aimip_hadley_edge_timeseries_{yrstart}_{yrend}.nc")
                out_sh = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_sh_aimip_hadley_edge_timeseries_{yrstart}_{yrend}.nc")
                out_nh_s = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_nh_aimip_hadley_strength_timeseries_{yrstart}_{yrend}.nc")
                out_sh_s = os.path.join(ts_out_dir, f"psi_{source_id}_{season_suffix}_sh_aimip_hadley_strength_timeseries_{yrstart}_{yrend}.nc")

                if os.path.exists(out_file) and os.path.exists(out_nh) and os.path.exists(out_sh) and os.path.exists(out_nh_s) and os.path.exists(out_sh_s):
                    continue

                ds = var_da = var_ts = psi_mean = psi_for_ts = psi_members = None
                try:
                    ds = load_single_aimip_dataset(source_id, 'va')
                    if ds is None:
                        continue
                    var_detected = detect_var_name(ds, var_aliases['va'])
                    if var_detected is None:
                        continue
                    var_da = ds[var_detected]
                    if period_label == 'ANN':
                        var_ts = extract_annual_data(var_da.sel(time=time_slice))
                    else:
                        var_ts = extract_seasonal_data(var_da.sel(time=time_slice), season=period_label)

                    psi_mean, psi_for_ts, psi_members = _compute_psi_products(var_ts)

                    if psi_mean is not None and not os.path.exists(out_file):
                        trend = linregress(psi_mean.chunk({'time': -1}), psi_mean['time'].values, dim='time')
                        clim = psi_mean.mean('time')
                        _save_trend_and_clim(out_file, trend, clim)
                        _close_xarray_obj(trend)
                        _close_xarray_obj(clim)

                    season_for_metric = 'JJA' if period_label in ('ANN', 'JJA') else 'DJF'
                    if not os.path.exists(out_nh):
                        _save_timeseries(out_nh, compute_hadley_edge_series(psi_for_ts, hemisphere='NH', target_level=500.0))
                    if not os.path.exists(out_sh):
                        _save_timeseries(out_sh, compute_hadley_edge_series(psi_for_ts, hemisphere='SH', target_level=500.0))
                    if not os.path.exists(out_nh_s):
                        _save_timeseries(out_nh_s, compute_hadley_strength_series(psi_for_ts, hemisphere='NH', season=season_for_metric, target_level=500.0))
                    if not os.path.exists(out_sh_s):
                        _save_timeseries(out_sh_s, compute_hadley_strength_series(psi_for_ts, hemisphere='SH', season=season_for_metric, target_level=500.0))
                except Exception as e:
                    print(f"  Error processing AIMIP {source_id} {period_label}: {e}")
                finally:
                    _close_xarray_obj(ds)
                    _close_xarray_obj(var_da)
                    _close_xarray_obj(var_ts)
                    _close_xarray_obj(psi_mean)
                    _close_xarray_obj(psi_for_ts)
                    _close_xarray_obj(psi_members)
                    gc.collect()

    print("\n" + "=" * 70)
    print("All stream function processing complete!")
    print("=" * 70)

# %%
if __name__ == "__main__":
    main()

# %%
