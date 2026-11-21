# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import os
import glob
import numpy as np
import xarray as xr
from scipy.stats import linregress as _linregress
from aimip_utils import (
    detect_var_name,
    get_season, compute_zonal_mean,
    compute_trend,  
)
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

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


def _save_trend_and_clim(out_path, trend_ds, climatology_da):
    if os.path.exists(out_path):
        print(f"File already exists: {out_path}")
    else:
        out = trend_ds.copy()
        out["climatology"] = climatology_da
        out.to_netcdf(out_path)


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
    """Load a single AIMIP dataset file for a given source_id and variable"""
    if grid is None:
        files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*.nc")))
    else:
        files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*{grid}*.nc")))
    files = unique_member_files(files, context=f"{source_id}/{variable}")  # 2026-10-09 dedup guard
    if not files:
        return None
    try:
        ds = xr.open_mfdataset(files, combine='nested', concat_dim='member_id',
                              )
        # was np.arange(1,6,1): hard-coded 5 members, silently wrong for any
        # model with a different ensemble size, and it discarded the variant.
        ds = ds.assign_coords({'member_id': np.arange(1, len(files) + 1)})
        ds.attrs["member_labels"] = ",".join(os.path.basename(f) for f in files)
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
    base_dir = paths.CTB_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, os.path.join(paths.PROJECT_DIR, "itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/")))
    out_dir = os.path.join(base_dir, "data", "plev_trends")
    os.makedirs(out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2014
    time_slice = slice(yrstart, yrend)
    
    # Process both DJF and JJA seasons
    seasons = ['JJA', 'DJF']

    var_aliases = {
        'ua': ['ua', 'u', 'u_component_of_wind', 'U'],
        'va': ['va', 'v', 'v_component_of_wind', 'V'],
        'ta': ['ta', 't', 'temperature', 'T']
    }

    # for season in seasons:
    #     print("\n" + "="*70)
    #     print(f"Processing {season} season...")
    #     print("="*70)
        
    #     if season == 'DJF':
    #         # Load data
    #         print("Loading data...")
    #         ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
    #         ua_amip = xr.open_dataset(os.path.join(data_dir, "ua_amip.nc"), engine="netcdf4", chunks={"time": 120})["ua"].sel(time=time_slice)
    #         ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
    #         ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

    #         va_era5 = xr.open_dataset(os.path.join(data_dir, "va_era5.nc"), engine="netcdf4", chunks={"time": 120})["v"].sel(time=time_slice)
    #         va_amip = xr.open_dataset(os.path.join(data_dir, "va_amip.nc"), engine="netcdf4", chunks={"time": 120})["va"].sel(time=time_slice)
    #         va_ace2 = xr.open_dataset(os.path.join(data_dir, "va_ace2.nc"), engine="netcdf4", chunks={"time": 120})["V"].sel(time=time_slice)
    #         va_ngcm = xr.open_dataset(os.path.join(data_dir, "va_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["v_component_of_wind"].sel(time=time_slice)

    #         ta_era5 = xr.open_dataset(os.path.join(data_dir, "ta_era5_djf.nc"), engine="netcdf4", chunks={"time": 120})["t"].sel(time=time_slice)
    #         ta_amip = xr.open_dataset(os.path.join(data_dir, "ta_amip.nc"), engine="netcdf4", chunks={"time": 120})["ta"].sel(time=time_slice)
    #         ta_ace2 = xr.open_dataset(os.path.join(data_dir, "ta_ace2.nc"), engine="netcdf4", chunks={"time": 120})["T"].sel(time=time_slice)
    #         ta_ngcm = xr.open_dataset(os.path.join(data_dir, "ta_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["temperature"].sel(time=time_slice)
    #     elif season == 'JJA':
    #         # Load data
    #         print("Loading data...")
    #         ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
    #         ua_amip = xr.open_dataset(os.path.join(data_dir, "ua_amip_jja.nc"), engine="netcdf4", chunks={"time": 120})["ua"].sel(time=time_slice)
    #         ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
    #         ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

    #         va_era5 = xr.open_dataset(os.path.join(data_dir, "va_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["v"].sel(time=time_slice)
    #         va_amip = xr.open_dataset(os.path.join(data_dir, "va_amip_jja.nc"), engine="netcdf4", chunks={"time": 120})["va"].sel(time=time_slice)
    #         va_ace2 = xr.open_dataset(os.path.join(data_dir, "va_ace2.jja.nc"), engine="netcdf4", chunks={"time": 120})["V"].sel(time=time_slice)
    #         va_ngcm = xr.open_dataset(os.path.join(data_dir, "va_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["v_component_of_wind"].sel(time=time_slice)

    #         ta_era5 = xr.open_dataset(os.path.join(data_dir, "ta_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["t"].sel(time=time_slice)
    #         ta_amip = xr.open_dataset(os.path.join(data_dir, "ta_amip_jja.nc"), engine="netcdf4", chunks={"time": 120})["ta"].sel(time=time_slice)
    #         ta_ace2 = xr.open_dataset(os.path.join(data_dir, "ta_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["T"].sel(time=time_slice)
    #         ta_ngcm = xr.open_dataset(os.path.join(data_dir, "ta_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["temperature"].sel(time=time_slice)

    #     season_suffix = season.lower()
        
    #     # Define output file paths
    #     output_files = {
    #         'ua_era5': os.path.join(out_dir, f"ua_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'ua_amip': os.path.join(out_dir, f"ua_amip_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'ua_ace2': os.path.join(out_dir, f"ua_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'ua_ngcm': os.path.join(out_dir, f"ua_ngcm_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'va_era5': os.path.join(out_dir, f"va_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'va_amip': os.path.join(out_dir, f"va_amip_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'va_ace2': os.path.join(out_dir, f"va_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'va_ngcm': os.path.join(out_dir, f"va_ngcm_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'ta_era5': os.path.join(out_dir, f"ta_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'ta_amip': os.path.join(out_dir, f"ta_amip_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'ta_ace2': os.path.join(out_dir, f"ta_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #         'ta_ngcm': os.path.join(out_dir, f"ta_ngcm_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
    #     }
        
    #     itrend_output_files = {
    #         'itrend_ua_era5': os.path.join(out_dir, f"ua_era5_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #         'itrend_ua_amip': os.path.join(out_dir, f"ua_amip_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #         'itrend_ua_ace2': os.path.join(out_dir, f"ua_ace2_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #         'itrend_ua_ngcm': os.path.join(out_dir, f"ua_ngcm_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #         'itrend_ta_era5': os.path.join(out_dir, f"ta_era5_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #         'itrend_ta_amip': os.path.join(out_dir, f"ta_amip_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #         'itrend_ta_ace2': os.path.join(out_dir, f"ta_ace2_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #         'itrend_ta_ngcm': os.path.join(out_dir, f"ta_ngcm_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
    #     }
        
    #     # Check which files already exist
    #     existing_files = [k for k, v in output_files.items() if os.path.exists(v)]
    #     existing_itrend_files = [k for k, v in itrend_output_files.items() if os.path.exists(v)]
        
    #     # Compute trends only if not already saved
    #     print(f"Computing {season} trends...")
    #     trend_ua_era5 = None if 'ua_era5' in existing_files else linregress(ua_era5.compute(), ua_era5["time"].values, dim="time")
    #     if 'ua_era5' in existing_files:
    #         print("  ua_era5: Already exists, skipping...")
        
    #     trend_ua_amip = None if 'ua_amip' in existing_files else linregress(ua_amip.mean("member_id").compute(), ua_amip["time"].values, dim="time")
    #     if 'ua_amip' in existing_files:
    #         print("  ua_amip: Already exists, skipping...")
        
    #     trend_ua_ace2 = None if 'ua_ace2' in existing_files else linregress(ua_ace2.mean("member_id").compute(), ua_ace2["time"].values, dim="time")
    #     if 'ua_ace2' in existing_files:
    #         print("  ua_ace2: Already exists, skipping...")
        
    #     trend_ua_ngcm = None if 'ua_ngcm' in existing_files else linregress(ua_ngcm.mean("member_id").compute(), ua_ngcm["time"].values, dim="time")
    #     if 'ua_ngcm' in existing_files:
    #         print("  ua_ngcm: Already exists, skipping...")

    #     trend_va_era5 = None if 'va_era5' in existing_files else linregress(va_era5.compute(), va_era5["time"].values, dim="time")
    #     if 'va_era5' in existing_files:
    #         print("  va_era5: Already exists, skipping...")
        
    #     trend_va_amip = None if 'va_amip' in existing_files else linregress(va_amip.mean("member_id").compute(), va_amip["time"].values, dim="time")
    #     if 'va_amip' in existing_files:
    #         print("  va_amip: Already exists, skipping...")
        
    #     trend_va_ace2 = None if 'va_ace2' in existing_files else linregress(va_ace2.mean("member_id").compute(), va_ace2["time"].values, dim="time")
    #     if 'va_ace2' in existing_files:
    #         print("  va_ace2: Already exists, skipping...")
        
    #     trend_va_ngcm = None if 'va_ngcm' in existing_files else linregress(va_ngcm.mean("member_id").compute(), va_ngcm["time"].values, dim="time")
    #     if 'va_ngcm' in existing_files:
    #         print("  va_ngcm: Already exists, skipping...")

    #     trend_ta_era5 = None if 'ta_era5' in existing_files else linregress(ta_era5.compute(), ta_era5["time"].values, dim="time")
    #     if 'ta_era5' in existing_files:
    #         print("  ta_era5: Already exists, skipping...")
        
    #     trend_ta_amip = None if 'ta_amip' in existing_files else linregress(ta_amip.mean("member_id").compute(), ta_amip["time"].values, dim="time")
    #     if 'ta_amip' in existing_files:
    #         print("  ta_amip: Already exists, skipping...")
        
    #     trend_ta_ace2 = None if 'ta_ace2' in existing_files else linregress(ta_ace2.mean("member_id").compute(), ta_ace2["time"].values, dim="time")
    #     if 'ta_ace2' in existing_files:
    #         print("  ta_ace2: Already exists, skipping...")
        
    #     trend_ta_ngcm = None if 'ta_ngcm' in existing_files else linregress(ta_ngcm.mean("member_id").compute(), ta_ngcm["time"].values, dim="time")
    #     if 'ta_ngcm' in existing_files:
    #         print("  ta_ngcm: Already exists, skipping...")

    #     # Compute climatologies (only for non-existing files)
    #     print(f"Computing {season} climatologies...")
    #     ua_clim_era5 = ua_era5.mean("time") if 'ua_era5' not in existing_files else None
    #     ua_clim_amip = ua_amip.mean("member_id").mean("time") if 'ua_amip' not in existing_files else None
    #     ua_clim_ace2 = ua_ace2.mean("member_id").mean("time") if 'ua_ace2' not in existing_files else None
    #     ua_clim_ngcm = ua_ngcm.mean("member_id").mean("time") if 'ua_ngcm' not in existing_files else None

    #     va_clim_era5 = va_era5.mean("time") if 'va_era5' not in existing_files else None
    #     va_clim_amip = va_amip.mean("member_id").mean("time") if 'va_amip' not in existing_files else None
    #     va_clim_ace2 = va_ace2.mean("member_id").mean("time") if 'va_ace2' not in existing_files else None
    #     va_clim_ngcm = va_ngcm.mean("member_id").mean("time") if 'va_ngcm' not in existing_files else None

    #     ta_clim_era5 = ta_era5.mean("time") if 'ta_era5' not in existing_files else None
    #     ta_clim_amip = ta_amip.mean("member_id").mean("time") if 'ta_amip' not in existing_files else None
    #     ta_clim_ace2 = ta_ace2.mean("member_id").mean("time") if 'ta_ace2' not in existing_files else None
    #     ta_clim_ngcm = ta_ngcm.mean("member_id").mean("time") if 'ta_ngcm' not in existing_files else None

    #     # Save trend and climatology files with season suffix
    #     print(f"Saving {season} trend and climatology files...")
    #     if 'ua_era5' not in existing_files:
    #         _save_trend_and_clim(output_files['ua_era5'], trend_ua_era5, ua_clim_era5)
    #     if 'ua_amip' not in existing_files:
    #         _save_trend_and_clim(output_files['ua_amip'], trend_ua_amip, ua_clim_amip)
    #     if 'ua_ace2' not in existing_files:
    #         _save_trend_and_clim(output_files['ua_ace2'], trend_ua_ace2, ua_clim_ace2)
    #     if 'ua_ngcm' not in existing_files:
    #         _save_trend_and_clim(output_files['ua_ngcm'], trend_ua_ngcm, ua_clim_ngcm)

    #     if 'va_era5' not in existing_files:
    #         _save_trend_and_clim(output_files['va_era5'], trend_va_era5, va_clim_era5)
    #     if 'va_amip' not in existing_files:
    #         _save_trend_and_clim(output_files['va_amip'], trend_va_amip, va_clim_amip)
    #     if 'va_ace2' not in existing_files:
    #         _save_trend_and_clim(output_files['va_ace2'], trend_va_ace2, va_clim_ace2)
    #     if 'va_ngcm' not in existing_files:
    #         _save_trend_and_clim(output_files['va_ngcm'], trend_va_ngcm, va_clim_ngcm)

    #     if 'ta_era5' not in existing_files:
    #         _save_trend_and_clim(output_files['ta_era5'], trend_ta_era5, ta_clim_era5)
    #     if 'ta_amip' not in existing_files:
    #         _save_trend_and_clim(output_files['ta_amip'], trend_ta_amip, ta_clim_amip)
    #     if 'ta_ace2' not in existing_files:
    #         _save_trend_and_clim(output_files['ta_ace2'], trend_ta_ace2, ta_clim_ace2)
    #     if 'ta_ngcm' not in existing_files:
    #         _save_trend_and_clim(output_files['ta_ngcm'], trend_ta_ngcm, ta_clim_ngcm)

    #     # Compute individual member trends (skip if already saved)
    #     print(f"Computing {season} individual member trends...")
        
    #     itrend_ua_amip = None if 'itrend_ua_amip' in existing_itrend_files else linregress(ua_amip.compute(), ua_amip["time"].values, dim="time")
    #     if 'itrend_ua_amip' in existing_itrend_files:
    #         print("  ua_amip (individual): Already exists, skipping...")
        
    #     itrend_ua_ace2 = None if 'itrend_ua_ace2' in existing_itrend_files else linregress(ua_ace2.compute(), ua_ace2["time"].values, dim="time")
    #     if 'itrend_ua_ace2' in existing_itrend_files:
    #         print("  ua_ace2 (individual): Already exists, skipping...")
        
    #     itrend_ua_ngcm = None if 'itrend_ua_ngcm' in existing_itrend_files else linregress(ua_ngcm.compute(), ua_ngcm["time"].values, dim="time")
    #     if 'itrend_ua_ngcm' in existing_itrend_files:
    #         print("  ua_ngcm (individual): Already exists, skipping...")

    #     itrend_ta_era5 = None if 'itrend_ta_era5' in existing_itrend_files else linregress(ta_era5.compute(), ta_era5["time"].values, dim="time")
    #     if 'itrend_ta_era5' in existing_itrend_files:
    #         print("  ta_era5 (individual): Already exists, skipping...")
        
    #     itrend_ta_amip = None if 'itrend_ta_amip' in existing_itrend_files else linregress(ta_amip.compute(), ta_amip["time"].values, dim="time")
    #     if 'itrend_ta_amip' in existing_itrend_files:
    #         print("  ta_amip (individual): Already exists, skipping...")
        
    #     itrend_ta_ace2 = None if 'itrend_ta_ace2' in existing_itrend_files else linregress(ta_ace2.compute(), ta_ace2["time"].values, dim="time")
    #     if 'itrend_ta_ace2' in existing_itrend_files:
    #         print("  ta_ace2 (individual): Already exists, skipping...")
        
    #     itrend_ta_ngcm = None if 'itrend_ta_ngcm' in existing_itrend_files else linregress(ta_ngcm.compute(), ta_ngcm["time"].values, dim="time")
    #     if 'itrend_ta_ngcm' in existing_itrend_files:
    #         print("  ta_ngcm (individual): Already exists, skipping...")

    #     # Normalize member IDs where needed
    #     if itrend_ua_ace2 is not None:
    #         itrend_ua_ace2 = _normalize_member_ids(itrend_ua_ace2, expected=37)
    #     if itrend_ua_ngcm is not None:
    #         itrend_ua_ngcm = _normalize_member_ids(itrend_ua_ngcm, expected=37)
    #     if itrend_ta_ace2 is not None:
    #         itrend_ta_ace2 = _normalize_member_ids(itrend_ta_ace2, expected=37)
    #     if itrend_ta_ngcm is not None:
    #         itrend_ta_ngcm = _normalize_member_ids(itrend_ta_ngcm, expected=37)

    #     # Save individual member trends with season suffix (only if computed)
    #     print(f"Saving {season} individual member trends...")
    #     if itrend_ua_amip is not None:
    #         itrend_ua_amip.to_netcdf(itrend_output_files['itrend_ua_amip'])
    #     if itrend_ua_ace2 is not None:
    #         itrend_ua_ace2.to_netcdf(itrend_output_files['itrend_ua_ace2'])
    #     if itrend_ua_ngcm is not None:
    #         itrend_ua_ngcm.to_netcdf(itrend_output_files['itrend_ua_ngcm'])

    #     if itrend_ta_era5 is not None:
    #         itrend_ta_era5.to_netcdf(itrend_output_files['itrend_ta_era5'])
    #     if itrend_ta_amip is not None:
    #         itrend_ta_amip.to_netcdf(itrend_output_files['itrend_ta_amip'])
    #     if itrend_ta_ace2 is not None:
    #         itrend_ta_ace2.to_netcdf(itrend_output_files['itrend_ta_ace2'])
    #     if itrend_ta_ngcm is not None:
    #         itrend_ta_ngcm.to_netcdf(itrend_output_files['itrend_ta_ngcm'])

    #     print(f"✓ Completed {season} season processing")

    # # Process CFMIP datasets for both seasons
    # print("\n" + "="*70)
    # print("Processing CFMIP datasets...")
    # print("="*70)
    
    # _, ua_cfmip_ids = load_cfmip_datasets('ua')
    # _, va_cfmip_ids = load_cfmip_datasets('va')
    # _, ta_cfmip_ids = load_cfmip_datasets('ta')
    
    # common_cfmip_ids = sorted(set(ua_cfmip_ids) & set(va_cfmip_ids) & set(ta_cfmip_ids))
    # print(f"Found {len(common_cfmip_ids)} common CFMIP models: {common_cfmip_ids}")

    # for season in seasons:
    #     print(f"\n--- Processing CFMIP {season} season ---")
    #     season_suffix = season.lower()
    #     
    #     for source_id in common_cfmip_ids:
    #         print(f"\nProcessing CFMIP model: {source_id} ({season})")
    #         try:
    #             for var_name in ['ua', 'va', 'ta']:
    #                 # Check if output already exists
    #                 out_file = os.path.join(out_dir, f"{var_name}_{source_id}_{season_suffix}_cfmip_trend_clim.nc")
    #                 if os.path.exists(out_file):
    #                     print(f"  {var_name}: Already exists, skipping...")
    #                     continue
    #                 
    #                 print(f"  Processing {var_name}...")
    #                 ds = load_single_cfmip_dataset(source_id, var_name)
    #                 if ds is None:
    #                     print(f"  Warning: Could not load {var_name}")
    #                     continue
    #                 
    #                 # Detect variable name
    #                 var_detected = detect_var_name(ds, var_aliases[var_name])
    #                 if var_detected is None:
    #                     print(f"  Warning: Could not detect {var_name} variable")
    #                     continue
    #                 
    #                 # Extract variable
    #                 var_data = ds[var_detected]
    #                 
    #                 # Extract seasonal data
    #                 print(f"    Extracting {season} seasonal data...")
    #                 var_seasonal = extract_seasonal_data(var_data, season=season)
    #                 
    #                 # Compute trend
    #                 print(f"    Computing trend...")
    #                 trend = linregress(var_seasonal.compute(), var_seasonal["time"].values, dim="time")
    #                 
    #                 # Compute climatology
    #                 print(f"    Computing climatology...")
    #                 try:
    #                     clim = var_seasonal.sel(time=slice(1981, 2014)).mean("time")
    #                 except:
    #                     clim = var_seasonal.mean("time")
    #                 
    #                 # Save
    #                 print(f"    Saving to {out_file}")
    #                 _save_trend_and_clim(out_file, trend, clim)
    #                 print(f"  ✓ Completed {var_name}")
    #                 
    #         except Exception as e:
    #             print(f"  Error processing {source_id}: {e}")
    #             continue
    
    # Process AIMIP datasets for both seasons
    print("\n" + "="*70)
    print("Processing AIMIP datasets...")
    print("="*70)
    
    _, ua_aimip_ids = load_aimip_datasets('ua')
    _, va_aimip_ids = load_aimip_datasets('va')
    _, ta_aimip_ids = load_aimip_datasets('ta')
    
    common_aimip_ids = sorted(set(ua_aimip_ids) & set(va_aimip_ids) & set(ta_aimip_ids))
    print(f"Found {len(common_aimip_ids)} common AIMIP models: {common_aimip_ids}")
    
    for season in seasons:
        print(f"\n--- Processing AIMIP {season} season ---")
        season_suffix = season.lower()
        
        for source_id in common_aimip_ids:
            print(f"\nProcessing AIMIP model: {source_id} ({season})")
            try:
                for var_name in ['ua', 'va', 'ta']:
                    # Check if output already exists
                    out_file = os.path.join(out_dir, f"{var_name}_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc")
                    if os.path.exists(out_file):
                        print(f"  {var_name}: Already exists, skipping...")
                        continue
                    
                    print(f"  Processing {var_name}...")
                    
                    # Load dataset
                    grid = 'gr' if source_id == 'ACE2-ERA5' else None
                    if source_id == 'cBottle-1-3':
                        grid = '_gn_'  # 2026-10-09: native HEALPix files only (top level also holds gr copies)
                    ds = load_single_aimip_dataset(source_id, var_name, grid=grid)
                    if ds is None:
                        print(f"  Warning: Could not load {var_name}")
                        continue
                    
                    # Detect variable name
                    var_detected = detect_var_name(ds, var_aliases[var_name])
                    if var_detected is None:
                        print(f"  Warning: Could not detect {var_name} variable")
                        continue
                    
                    # Extract variable
                    var_data = compute_zonal_mean(ds, var_name=var_detected)
                    
                    # Extract seasonal data
                    print(f"    Extracting {season} seasonal data...")
                    var_seasonal = extract_seasonal_data(var_data, season=season)
                    
                    # Compute trend
                    print(f"    Computing trend...")
                    trend = compute_trend(var_seasonal.sel(time=slice(yrstart, yrend)), time_dim="time")
                    
                    # Compute climatology
                    print(f"    Computing climatology...")
                    try:
                        clim = var_seasonal.sel(time=slice(yrstart, yrend)).mean("time")
                    except:
                        clim = var_seasonal.mean("time")
                    
                    # Save
                    print(f"    Saving to {out_file}")
                    _save_trend_and_clim(out_file, trend, clim)
                    print(f"  ✓ Completed {var_name}")
                    
            except Exception as e:
                print(f"  Error processing {source_id}: {e}")
                continue
    
    print("\n" + "="*70)
    print("All processing complete!")
    print("="*70)


if __name__ == "__main__":
    main()
