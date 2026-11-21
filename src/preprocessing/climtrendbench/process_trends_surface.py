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
from utils.aimip_utils import (
    detect_var_name,
    get_season,
    compute_trend,
    add_latlon_to_dlesym,
)
import xesmf as xe
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

try:
    import regionmask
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

# Set variables here to force recomputation and overwrite existing outputs.
# Example: REDO_VARIABLES = {"pr"}
REDO_VARIABLES = set({'pr'})

# Optionally restrict redo mode to specific periods.
# Allowed values: "jja", "djf", "annual"
# Example: REDO_PERIODS = {"annual"}
REDO_PERIODS = set()


def _should_redo(var_name):
    return var_name in REDO_VARIABLES


def _normalize_period_name(period):
    return str(period).strip().lower()


def _normalized_redo_periods():
    return {_normalize_period_name(p) for p in REDO_PERIODS}


def _should_process_period(period):
    """Return True when the requested period should be processed."""
    periods = _normalized_redo_periods()
    if not periods:
        return True
    return _normalize_period_name(period) in periods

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

def _regrid(ds, target_grid):
    regridder = xe.Regridder(ds, target_grid, method='bilinear', reuse_weights=True)
    return regridder(ds)

def _save_trend_and_clim(out_path, trend_ds, climatology_da, overwrite=False):
    if os.path.exists(out_path) and not overwrite:
        print(f"File already exists: {out_path}")
        return
    if os.path.exists(out_path) and overwrite:
        os.remove(out_path)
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


def _maybe_remap_healpix_da(da, var_name=None):
    """Remap HEALPix-like DataArray to lat/lon when unstructured dims are present."""
    if not any(d in da.dims for d in ["i", "cell"]):
        return da

    target_name = var_name or da.name or "var"
    ds_remapped = _remap_healpix_to_latlon(da.to_dataset(name=target_name), var_name=target_name)
    if ds_remapped is None or target_name not in ds_remapped.data_vars:
        raise ValueError(f"Could not remap HEALPix data for variable {target_name}")
    return ds_remapped[target_name]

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


def prepare_ace2_fixed_monthly(da, yrstart=1981, yrend=2014):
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
    # arr = arr.resample(time="MS").mean(skipna=True)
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
    def _maybe_prepare_dlesym(ds_in):
        sid = str(source_id).lower()
        if 'dlesym' not in sid and 'dlesm' not in sid:
            return ds_in
        try:
            print("    Detected DLESyM source; adding lat/lon and stacking HEALPix cells...")
            return add_latlon_to_dlesym(ds_in)
        except Exception as e:
            print(f"    Warning: DLESyM conversion failed for {source_id}: {e}")
            return ds_in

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
                return _maybe_prepare_dlesym(ds)
            except Exception as e:
                print(f"    Error loading {source_id}/{candidate_var}: {e}")
                continue

        if grid is None:
            files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{candidate_var}/Amon/{candidate_var}_Amon_*_aimip_*.nc")))
        else:
            files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{candidate_var}/Amon/{candidate_var}_Amon_*_aimip_*{grid}*.nc")))
        files = unique_member_files(files, context=f"{source_id}/{candidate_var}")  # 2026-10-09 dedup guard
        if not files:
            continue
        try:
            ds = xr.open_mfdataset(files, combine='nested', concat_dim='member_id', 
                                  )
            ds = ds.assign_coords({'member_id':np.arange(1,6,1)})
            return _maybe_prepare_dlesym(ds)
        except Exception as e:
            print(f"    Error loading {source_id}/{candidate_var}: {e}")
            continue

    return None


def _discover_amip_files(variable):
    """Return [(model_id, filepath)] for AMIP files without opening them.
    Searches 192x288, 121x240, and 180x360 subdirs; when a model appears in
    multiple resolutions the first (highest-res) match is kept."""
    base = os.path.join(paths.CMIP6_DIR, "amip")
    seen = {}  # model_id -> filepath, first-win per resolution priority
    for subdir in ['192x288', '121x240', '180x360']:
        found = sorted(glob.glob(f'{base}/{subdir}/**/*{variable}*.nc', recursive=True))
        if not found:
            found = sorted(glob.glob(f'{base}/{subdir}/*{variable}*.nc'))
        for f in found:
            bname = os.path.basename(f).replace('.nc', '')
            parts = bname.split('_')
            model_id = parts[2] if len(parts) >= 3 else bname
            if model_id not in seen:
                seen[model_id] = f
    return list(seen.items())


def _discover_amip_piforcing_files(variable):
    """Return [(model_id, [filepaths...])] for AMIP-piForcing files."""
    base = os.path.join(paths.CMIP6_DIR, f"amip-piForcing/180x360/{variable}")
    files = sorted(glob.glob(f'{base}/*.nc'))
    if not files:
        files = sorted(glob.glob(f'{base}/**/*.nc', recursive=True))
    grouped = {}
    for f in files:
        bname = os.path.basename(f).replace('.nc', '')
        parts = bname.split('_')
        model_id = parts[2] if len(parts) >= 3 else bname
        grouped.setdefault(model_id, []).append(f)
    return [(model_id, grouped[model_id]) for model_id in sorted(grouped.keys())]


def _open_file_for_var(filepath, var_aliases_list):
    """Open a single file and return the target DataArray, or None on failure."""
    try:
        ds = xr.open_dataset(filepath, chunks={'time': 120})
        vname = detect_var_name(ds, var_aliases_list)
        if vname is None:
            print(f'  Warning: Could not detect variable in {filepath}')
            return None
        return ds[vname]
    except Exception as e:
        print(f'  Warning: Could not open {filepath}: {e}')
        return None


def _open_concat_member_files_for_var(filepaths, var_aliases_list, source_label):
    """Open files and concatenate existing member_id slices without creating new member dims."""
    members = []
    for filepath in sorted(filepaths):
        da = _open_file_for_var(filepath, var_aliases_list)
        if da is None:
            continue
        if 'member_id' not in da.dims:
            print(f"  Warning: {source_label} file lacks member_id dimension, skipping: {filepath}")
            continue
        members.append(da)

    if not members:
        print(f"  Warning: No {source_label} files with member_id were loaded")
        return None
    if len(members) == 1:
        return members[0]

    try:
        return xr.concat(members, dim='member_id', coords='minimal', compat='override', join='outer')
    except Exception as e:
        print(f"  Warning: Could not concatenate {source_label} members: {e}")
        return None


def load_amip_models(variable, var_aliases_list):
    """Load all AMIP models. Returns [(model_id, DataArray)]."""
    results = []
    for model_id, fpath in _discover_amip_files(variable):
        da = _open_file_for_var(fpath, var_aliases_list)
        if da is not None:
            results.append((model_id, da))
    if not results:
        print(f'  Warning: No AMIP files found for {variable}')
    return results


def load_amip_piforcing_models(variable, var_aliases_list):
    """Load all AMIP-piForcing models. Returns [(model_id, DataArray)]."""
    results = []
    for model_id, filepaths in _discover_amip_piforcing_files(variable):
        da = _open_concat_member_files_for_var(
            filepaths,
            var_aliases_list,
            f"amip_piforcing/{model_id}/{variable}",
        )
        if da is not None:
            results.append((model_id, da))
    if not results:
        print(f'  Warning: No AMIP-piForcing files found for {variable}')
    return results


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

    da = _maybe_remap_healpix_da(da, var_name=da.name)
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


def _compute_pr_regional_timeseries(da):
    """Compute requested latitude-band precipitation means."""
    da = _maybe_remap_healpix_da(da, var_name=da.name)

    lat_name = _get_coord_name(da, ["lat", "latitude"])
    lon_name = _get_coord_name(da, ["lon", "longitude"])

    arr = da
    if arr[lon_name].max() > 180:
        arr = arr.assign_coords({lon_name: (((arr[lon_name] + 180) % 360) - 180)}).sortby(lon_name)

    def _band_mean(lat_min, lat_max):
        band = arr.sel({lat_name: slice(lat_min, lat_max)})
        weights = np.cos(np.deg2rad(band[lat_name]))
        return band.weighted(weights).mean((lat_name, lon_name), skipna=True)

    return {
        'tropical': _band_mean(-15, 15),
        'subtropical_nh': _band_mean(15, 30),
        'subtropical_sh': _band_mean(-30, -15),
        'extratropical_nh': _band_mean(30, 60),
        'extratropical_sh': _band_mean(-60, -30),
    }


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
    da = _maybe_remap_healpix_da(da, var_name=da.name)

    return {
        'eastern_pacific': _compute_regional_mean(da, (-5, 5), (-160, -80)),
        'western_pacific': _compute_regional_mean(da, (-5, 5), (80, 160)),
    }


def _save_timeseries(out_path, timeseries_dict, overwrite=False):
    """
    Save timeseries dict to netCDF file.
    
    Parameters:
    -----------
    out_path : str
        Output file path
    timeseries_dict : dict
        Dictionary with 'global', 'land', 'ocean' timeseries
    """
    if os.path.exists(out_path) and not overwrite:
        print(f"  Timeseries file already exists: {out_path}")
        return
    if os.path.exists(out_path) and overwrite:
        os.remove(out_path)
    
    ds_out = xr.Dataset()
    if timeseries_dict['global'] is not None:
        ds_out['global_mean'] = timeseries_dict['global']
    if timeseries_dict['land'] is not None:
        ds_out['land_mean'] = timeseries_dict['land']
    if timeseries_dict['ocean'] is not None:
        ds_out['ocean_mean'] = timeseries_dict['ocean']
    
    ds_out.to_netcdf(out_path)
    print(f"  Saved timeseries: {out_path}")


def _save_pr_regional_timeseries(out_path, timeseries_dict, overwrite=False):
    if os.path.exists(out_path) and not overwrite:
        print(f"  Timeseries file already exists: {out_path}")
        return
    if os.path.exists(out_path) and overwrite:
        os.remove(out_path)

    ds_out = xr.Dataset()
    ds_out['tropical'] = timeseries_dict['tropical']
    ds_out['subtropical_nh'] = timeseries_dict['subtropical_nh']
    ds_out['subtropical_sh'] = timeseries_dict['subtropical_sh']
    ds_out['extratropical_nh'] = timeseries_dict['extratropical_nh']
    ds_out['extratropical_sh'] = timeseries_dict['extratropical_sh']
    ds_out.to_netcdf(out_path)
    print(f"  Saved timeseries: {out_path}")


def _save_ps_pacific_timeseries(out_path, timeseries_dict, overwrite=False):
    """Save eastern/western equatorial Pacific pressure timeseries."""
    if os.path.exists(out_path) and not overwrite:
        print(f"  Timeseries file already exists: {out_path}")
        return
    if os.path.exists(out_path) and overwrite:
        os.remove(out_path)

    ds_out = xr.Dataset()
    if timeseries_dict['eastern_pacific'] is not None:
        ds_out['eastern_pacific_mean'] = timeseries_dict['eastern_pacific']
    if timeseries_dict['western_pacific'] is not None:
        ds_out['western_pacific_mean'] = timeseries_dict['western_pacific']

    ds_out.to_netcdf(out_path)
    print(f"  Saved timeseries: {out_path}")


def main():
    base_dir = paths.CTB_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, "../process_AI/data"))
    out_dir = os.path.join(base_dir, "data", "surface_trends")
    os.makedirs(out_dir, exist_ok=True)

    land_mask = None
    ocean_mask = None

    vars = ['tas']
    if REDO_VARIABLES:
        vars = [v for v in vars if v in REDO_VARIABLES]
        print(f"Redo mode active. Only processing variables: {vars}")
        if not vars:
            print("No variables selected after applying REDO_VARIABLES; exiting.")
            return
    compute_non_aimip = False

    yrstart = 1981
    yrend = 2014
    time_slice = slice(yrstart, yrend)
    
    # Process seasons and annual means
    seasons = ['ANNUAL'] #, 'JJA', 'DJF']
    redo_periods = _normalized_redo_periods()
    selected_seasons = [s for s in seasons if _should_process_period(s)]
    process_annual = _should_process_period('annual')

    if redo_periods:
        selected_periods = selected_seasons + (['annual'] if process_annual else [])
        print(f"Redo period filter active. Only processing periods: {selected_periods}")

    var_aliases = {
        'tas': ['tas', 't2m', 'temp', 'temperature', 'T2M'],
        'huss': ['huss', 'q', 'specific_humidity', 'Q'],
        'pr': ['pr', 'precip', 'precipitation', 'PRECT', 'tp'],
        'ps': ['ps', 'psl', 'sp', 'mslp', 'surface_pressure', 'mean_sea_level_pressure', 'MSL', 'PRESsfc']
    }

    if compute_non_aimip:
        # Load monthly data once (input is monthly means)
        print("Loading monthly input data...")
        def _era5_time(da):
            """Rename valid_time → time if needed, leaving files that already use time unchanged."""
            if 'valid_time' in da.dims:
                return da.rename({'valid_time': 'time'})
            if 'valid_time' in da.coords and 'time' not in da.dims:
                return da.assign_coords(time=da['valid_time']).swap_dims({'valid_time': 'time'})
            return da

        tas_era5_monthly = _era5_time(xr.open_dataset(os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_t2m.1979-2024.192x288.nc"), engine="netcdf4", chunks={"time": 120})["t2m"])
        huss_era5_monthly = _era5_time(xr.open_dataset(os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_q2m_hourly_to_monthly.1979-2024.192x288.nc"), engine="netcdf4", chunks={"time": 120})["q"])
        pr_era5_monthly = _era5_time(xr.open_dataset(os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_pr.1979-2024.192x288.nc"), engine="netcdf4", chunks={"time": 120})["tp"])

        # ERA5 pressure can be stored either as surface pressure (`ps`) or mean sea-level pressure (`mslp`).
        ps_era5_monthly = None
        era5_pressure_candidates = [
            (os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_ps.1979-2024.192x288.nc"), ['ps', 'sp', 'surface_pressure']),
            (os.path.join(paths.PROJECT2_DIR, "itbaxter/MAPP_HumidityTrends/data/Reanalysis/Reanalysis/ERA5/era5_mslp.1979-2024.192x288.nc"), ['mslp', 'psl', 'msl', 'mean_sea_level_pressure']),
        ]
        for pressure_file, pressure_aliases in era5_pressure_candidates:
            if not os.path.exists(pressure_file):
                continue
            era5_pressure_ds = xr.open_dataset(pressure_file, engine="netcdf4", chunks={"time": 120})
            pressure_var = detect_var_name(era5_pressure_ds, pressure_aliases)
            if pressure_var is not None:
                ps_era5_monthly = _era5_time(era5_pressure_ds[pressure_var])
                break
        if ps_era5_monthly is None:
            print("Warning: Could not load ERA5 ps/mslp data; ps processing for ERA5/ACE2 baseline will be skipped.")

        ace2_fixed_ds = xr.open_dataset(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/1980-01-01/autoregressive_predictions.nc"), engine="netcdf4")
        tas_ace2_fixed_monthly = prepare_ace2_fixed_monthly(ace2_fixed_ds["TMP2m"], yrstart=yrstart, yrend=yrend)
        huss_ace2_fixed_monthly = prepare_ace2_fixed_monthly(ace2_fixed_ds["Q2m"], yrstart=yrstart, yrend=yrend)
        ps_ace2_fixed_var = detect_var_name(ace2_fixed_ds, ['PRESsfc', 'ps', 'psl'])
        ps_ace2_fixed_monthly = None if ps_ace2_fixed_var is None else prepare_ace2_fixed_monthly(ace2_fixed_ds[ps_ace2_fixed_var], yrstart=yrstart, yrend=yrend)

        ace2_37_ds = xr.open_dataset(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/1980-01-01/autoregressive_predictions.nc"), engine="netcdf4")
        # tas_ace2_37_monthly = prepare_ace2_fixed_monthly(ace2_37_ds["TMP2m"], yrstart=yrstart, yrend=yrend)
        huss_ace2_37_monthly = prepare_ace2_fixed_monthly(ace2_37_ds["Q2m"], yrstart=yrstart, yrend=yrend)
        ps_ace2_37_var = detect_var_name(ace2_37_ds, ['PRESsfc', 'ps', 'psl'])
        ps_ace2_37_monthly = None if ps_ace2_37_var is None else prepare_ace2_fixed_monthly(ace2_37_ds[ps_ace2_37_var], yrstart=yrstart, yrend=yrend)

        # Create land/ocean masks once using ERA5 grid
        print("\nCreating land/ocean masks...")
        lat = tas_era5_monthly['lat']
        lon = tas_era5_monthly['lon']
        land_mask, ocean_mask = _build_land_ocean_masks(lat, lon)
        if land_mask is not None:
            print(f"  Land points: {land_mask.sum().values} / {land_mask.size}")
            print(f"  Ocean points: {ocean_mask.sum().values} / {ocean_mask.size}")

        for season in selected_seasons:
            season_suffix = season.lower()
            # Skip this season entirely if all its outputs already exist
            _season_keys = [
                'tas_era5', 'tas_ace2', 'tas_ace2_37',
                'huss_era5', 'huss_ace2', 'huss_ace2_37',
                'pr_era5', 'ps_era5', 'ps_ace2', 'ps_ace2_37',
            ]
            if all(
                os.path.exists(os.path.join(out_dir, f"{k}_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"))
                and os.path.exists(os.path.join(out_dir, f"{k}_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"))
                for k in _season_keys
            ):
                print(f"  All {season} outputs already exist, skipping season.")
                continue

            print("\n" + "="*70)
            print(f"Processing {season} season...")
            print("="*70)

        #     # Extract seasonal means from monthly data
            print(f"Extracting {season} seasonal means from monthly data...")
            tas_era5 = extract_seasonal_data(tas_era5_monthly, season=season)
            # tas_ace2 = extract_seasonal_data(tas_ace2_fixed_monthly, season=season)
            tas_ace2_37 = extract_seasonal_data(tas_ace2_37_monthly, season=season)
            huss_era5 = extract_seasonal_data(huss_era5_monthly, season=season)
            huss_ace2 = extract_seasonal_data(huss_ace2_fixed_monthly, season=season)
            huss_ace2_37 = extract_seasonal_data(huss_ace2_37_monthly, season=season)
            pr_era5 = extract_seasonal_data(pr_era5_monthly, season=season)
            ps_era5 = extract_seasonal_data(ps_era5_monthly, season=season) if ps_era5_monthly is not None else None
            ps_ace2 = extract_seasonal_data(ps_ace2_fixed_monthly, season=season) if ps_ace2_fixed_monthly is not None else None
            ps_ace2_37 = extract_seasonal_data(ps_ace2_37_monthly, season=season) if ps_ace2_37_monthly is not None else None
            
            season_suffix = season.lower()
            
        #     # Define output file paths
            output_files = {
                'tas_era5': os.path.join(out_dir, f"tas_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'tas_ace2': os.path.join(out_dir, f"tas_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'tas_ace2_37': os.path.join(out_dir, f"tas_ace2_37_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'huss_era5': os.path.join(out_dir, f"huss_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'huss_ace2': os.path.join(out_dir, f"huss_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'huss_ace2_37': os.path.join(out_dir, f"huss_ace2_37_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'pr_era5': os.path.join(out_dir, f"pr_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                    'ps_era5': os.path.join(out_dir, f"ps_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                    'ps_ace2': os.path.join(out_dir, f"ps_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                    'ps_ace2_37': os.path.join(out_dir, f"ps_ace2_37_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            }
            
            itrend_output_files = {
                'itrend_tas_era5': os.path.join(out_dir, f"tas_era5_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
                'itrend_huss_era5': os.path.join(out_dir, f"huss_era5_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
                'itrend_pr_era5': os.path.join(out_dir, f"pr_era5_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
            }
            
            # Check which files already exist
            existing_files = [k for k, v in output_files.items() if os.path.exists(v)]
            existing_itrend_files = [k for k, v in itrend_output_files.items() if os.path.exists(v)]
            if _should_redo('pr') and 'pr_era5' in existing_files:
                existing_files.remove('pr_era5')
            
        #     # Compute trends only if not already saved
            print(f"Computing {season} trends...")
            trend_tas_era5 = None if 'tas_era5' in existing_files else linregress(tas_era5.compute(), tas_era5["time"].values, dim="time")
            if 'tas_era5' in existing_files:
                print("  tas_era5: Already exists, skipping...")

            trend_tas_ace2 = None if 'tas_ace2' in existing_files else linregress(tas_ace2.compute(), tas_ace2["time"].values, dim="time")
            if 'tas_ace2' in existing_files:
                print("  tas_ace2: Already exists, skipping...")

            trend_tas_ace2_37 = None if 'tas_ace2_37' in existing_files else linregress(tas_ace2_37.compute(), tas_ace2_37["time"].values, dim="time")
            if 'tas_ace2_37' in existing_files:
                print("  tas_ace2_37: Already exists, skipping...")
            
            trend_huss_era5 = None if 'huss_era5' in existing_files else linregress(huss_era5.compute(), huss_era5["time"].values, dim="time")
            if 'huss_era5' in existing_files:
                print("  huss_era5: Already exists, skipping...")

            trend_huss_ace2 = None if 'huss_ace2' in existing_files else linregress(huss_ace2.compute(), huss_ace2["time"].values, dim="time")
            if 'huss_ace2' in existing_files:
                print("  huss_ace2: Already exists, skipping...")

            trend_huss_ace2_37 = None if 'huss_ace2_37' in existing_files else linregress(huss_ace2_37.compute(), huss_ace2_37["time"].values, dim="time")
            if 'huss_ace2_37' in existing_files:
                print("  huss_ace2_37: Already exists, skipping...")
            
            trend_pr_era5 = None if 'pr_era5' in existing_files else linregress(pr_era5.compute(), pr_era5["time"].values, dim="time")
            if 'pr_era5' in existing_files:
                print("  pr_era5: Already exists, skipping...")

            trend_ps_era5 = None
            if ps_era5 is not None:
                trend_ps_era5 = None if 'ps_era5' in existing_files else linregress(ps_era5.compute(), ps_era5["time"].values, dim="time")
                if 'ps_era5' in existing_files:
                    print("  ps_era5: Already exists, skipping...")

            trend_ps_ace2 = None
            if ps_ace2 is not None:
                trend_ps_ace2 = None if 'ps_ace2' in existing_files else linregress(ps_ace2.compute(), ps_ace2["time"].values, dim="time")
                if 'ps_ace2' in existing_files:
                    print("  ps_ace2: Already exists, skipping...")

            trend_ps_ace2_37 = None
            if ps_ace2_37 is not None:
                trend_ps_ace2_37 = None if 'ps_ace2_37' in existing_files else linregress(ps_ace2_37.compute(), ps_ace2_37["time"].values, dim="time")
                if 'ps_ace2_37' in existing_files:
                    print("  ps_ace2_37: Already exists, skipping...")
            
        #     # Compute climatologies (only for non-existing files)
            print(f"Computing {season} climatologies...")
            tas_clim_era5 = tas_era5.mean("time") if 'tas_era5' not in existing_files else None
            tas_clim_ace2 = tas_ace2.mean("time") if 'tas_ace2' not in existing_files else None
            tas_clim_ace2_37 = tas_ace2_37.mean("time") if 'tas_ace2_37' not in existing_files else None

            huss_clim_era5 = huss_era5.mean("time") if 'huss_era5' not in existing_files else None
            huss_clim_ace2 = huss_ace2.mean("time") if 'huss_ace2' not in existing_files else None
            huss_clim_ace2_37 = huss_ace2_37.mean("time") if 'huss_ace2_37' not in existing_files else None

            pr_clim_era5 = pr_era5.mean("time") if 'pr_era5' not in existing_files else None
            ps_clim_era5 = ps_era5.mean("time") if (ps_era5 is not None and 'ps_era5' not in existing_files) else None
            ps_clim_ace2 = ps_ace2.mean("time") if (ps_ace2 is not None and 'ps_ace2' not in existing_files) else None
            ps_clim_ace2_37 = ps_ace2_37.mean("time") if (ps_ace2_37 is not None and 'ps_ace2_37' not in existing_files) else None

            # Compute and save timeseries for global, land, and ocean means
            print(f"Computing and saving {season} timeseries (global, land, ocean)...")
            timeseries_files = {
                'tas_era5': os.path.join(out_dir, f"tas_era5_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'tas_ace2': os.path.join(out_dir, f"tas_ace2_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'tas_ace2_37': os.path.join(out_dir, f"tas_ace2_37_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'huss_era5': os.path.join(out_dir, f"huss_era5_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'huss_ace2': os.path.join(out_dir, f"huss_ace2_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'huss_ace2_37': os.path.join(out_dir, f"huss_ace2_37_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'pr_era5': os.path.join(out_dir, f"pr_era5_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'ps_era5': os.path.join(out_dir, f"ps_era5_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'ps_ace2': os.path.join(out_dir, f"ps_ace2_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
                'ps_ace2_37': os.path.join(out_dir, f"ps_ace2_37_{season_suffix}_timeseries_{yrstart}_{yrend}.nc"),
            }
            
            if not os.path.exists(timeseries_files['tas_era5']):
                ts = _compute_timeseries(tas_era5.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files['tas_era5'], ts)
            
            if not os.path.exists(timeseries_files['tas_ace2']):
                ts = _compute_timeseries(tas_ace2.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files['tas_ace2'], ts)
            
            if not os.path.exists(timeseries_files['tas_ace2_37']):
                ts = _compute_timeseries(tas_ace2_37.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files['tas_ace2_37'], ts)
            
            if not os.path.exists(timeseries_files['huss_era5']):
                ts = _compute_timeseries(huss_era5.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files['huss_era5'], ts)
            
            if not os.path.exists(timeseries_files['huss_ace2']):
                ts = _compute_timeseries(huss_ace2.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files['huss_ace2'], ts)
            
            if not os.path.exists(timeseries_files['huss_ace2_37']):
                ts = _compute_timeseries(huss_ace2_37.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files['huss_ace2_37'], ts)
            
            if _should_redo('pr') or not os.path.exists(timeseries_files['pr_era5']):
                ts = _compute_pr_regional_timeseries(pr_era5.compute())
                _save_pr_regional_timeseries(timeseries_files['pr_era5'], ts, overwrite=_should_redo('pr'))

            if ps_era5 is not None and not os.path.exists(timeseries_files['ps_era5']):
                ts = _compute_ps_pacific_timeseries(ps_era5.compute())
                _save_ps_pacific_timeseries(timeseries_files['ps_era5'], ts)

            if ps_ace2 is not None and not os.path.exists(timeseries_files['ps_ace2']):
                ts = _compute_ps_pacific_timeseries(ps_ace2.compute())
                _save_ps_pacific_timeseries(timeseries_files['ps_ace2'], ts)

            if ps_ace2_37 is not None and not os.path.exists(timeseries_files['ps_ace2_37']):
                ts = _compute_ps_pacific_timeseries(ps_ace2_37.compute())
                _save_ps_pacific_timeseries(timeseries_files['ps_ace2_37'], ts)

        #     # Save trend and climatology files with season suffix
            print(f"Saving {season} trend and climatology files...")
            if 'tas_era5' not in existing_files:
                _save_trend_and_clim(output_files['tas_era5'], trend_tas_era5, tas_clim_era5)
            if 'tas_ace2' not in existing_files:
                _save_trend_and_clim(output_files['tas_ace2'], trend_tas_ace2, tas_clim_ace2)
            if 'tas_ace2_37' not in existing_files:
                _save_trend_and_clim(output_files['tas_ace2_37'], trend_tas_ace2_37, tas_clim_ace2_37)

            if 'huss_era5' not in existing_files:
                _save_trend_and_clim(output_files['huss_era5'], trend_huss_era5, huss_clim_era5)
            if 'huss_ace2' not in existing_files:
                _save_trend_and_clim(output_files['huss_ace2'], trend_huss_ace2, huss_clim_ace2)
            if 'huss_ace2_37' not in existing_files:
                _save_trend_and_clim(output_files['huss_ace2_37'], trend_huss_ace2_37, huss_clim_ace2_37)

            if 'pr_era5' not in existing_files:
                _save_trend_and_clim(output_files['pr_era5'], trend_pr_era5, pr_clim_era5, overwrite=_should_redo('pr'))

            if ps_era5 is not None and 'ps_era5' not in existing_files:
                _save_trend_and_clim(output_files['ps_era5'], trend_ps_era5, ps_clim_era5)
            if ps_ace2 is not None and 'ps_ace2' not in existing_files:
                _save_trend_and_clim(output_files['ps_ace2'], trend_ps_ace2, ps_clim_ace2)
            if ps_ace2_37 is not None and 'ps_ace2_37' not in existing_files:
                _save_trend_and_clim(output_files['ps_ace2_37'], trend_ps_ace2_37, ps_clim_ace2_37)

            # Compute individual member trends (skip if already saved)
            print(f"Computing {season} individual member trends...")
            
            itrend_huss_era5 = None if 'itrend_huss_era5' in existing_itrend_files else linregress(huss_era5.compute(), huss_era5["time"].values, dim="time")
            if 'itrend_huss_era5' in existing_itrend_files:
                print("  huss_era5 (individual): Already exists, skipping...")
            
            print(f"✓ Completed {season} season processing")

        if process_annual:
            # Process annual means
            print("\n" + "="*70)
            print("Processing annual means...")
            print("="*70)

            print("Extracting annual means from monthly data...")
            tas_era5_annual = extract_annual_data(tas_era5_monthly)
            tas_ace2_annual = extract_annual_data(tas_ace2_fixed_monthly)
            tas_ace2_37_annual = extract_annual_data(tas_ace2_37_monthly)
            huss_era5_annual = extract_annual_data(huss_era5_monthly)
            huss_ace2_annual = extract_annual_data(huss_ace2_fixed_monthly)
            huss_ace2_37_annual = extract_annual_data(huss_ace2_37_monthly)
            pr_era5_annual = extract_annual_data(pr_era5_monthly)
            ps_era5_annual = extract_annual_data(ps_era5_monthly) if ps_era5_monthly is not None else None
            ps_ace2_annual = extract_annual_data(ps_ace2_fixed_monthly) if ps_ace2_fixed_monthly is not None else None
            ps_ace2_37_annual = extract_annual_data(ps_ace2_37_monthly) if ps_ace2_37_monthly is not None else None

            season_suffix = "annual"

            # Define output file paths for annual data
            output_files_annual = {
                'tas_era5': os.path.join(out_dir, f"tas_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'tas_ace2': os.path.join(out_dir, f"tas_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'tas_ace2_37': os.path.join(out_dir, f"tas_ace2_37_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'huss_era5': os.path.join(out_dir, f"huss_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'huss_ace2': os.path.join(out_dir, f"huss_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'huss_ace2_37': os.path.join(out_dir, f"huss_ace2_37_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'pr_era5': os.path.join(out_dir, f"pr_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'ps_era5': os.path.join(out_dir, f"ps_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'ps_ace2': os.path.join(out_dir, f"ps_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
                'ps_ace2_37': os.path.join(out_dir, f"ps_ace2_37_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            }

            itrend_output_files_annual = {
                'itrend_huss_era5': os.path.join(out_dir, f"huss_era5_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
            }

            # Check which files already exist
            existing_files_annual = [k for k, v in output_files_annual.items() if os.path.exists(v)]
            existing_itrend_files_annual = [k for k, v in itrend_output_files_annual.items() if os.path.exists(v)]
            if _should_redo('pr') and 'pr_era5' in existing_files_annual:
                existing_files_annual.remove('pr_era5')

            # Compute trends for annual data
            print(f"Computing annual trends...")
            trend_tas_era5_annual = None if 'tas_era5' in existing_files_annual else linregress(tas_era5_annual.compute(), tas_era5_annual["time"].values, dim="time")
            if 'tas_era5' in existing_files_annual:
                print("  tas_era5 (annual): Already exists, skipping...")

            trend_tas_ace2_annual = None if 'tas_ace2' in existing_files_annual else linregress(tas_ace2_annual.compute(), tas_ace2_annual["time"].values, dim="time")
            if 'tas_ace2' in existing_files_annual:
                print("  tas_ace2 (annual): Already exists, skipping...")

            trend_tas_ace2_37_annual = None if 'tas_ace2_37' in existing_files_annual else linregress(tas_ace2_37_annual.compute(), tas_ace2_37_annual["time"].values, dim="time")
            if 'tas_ace2_37' in existing_files_annual:
                print("  tas_ace2_37 (annual): Already exists, skipping...")

            trend_huss_era5_annual = None if 'huss_era5' in existing_files_annual else linregress(huss_era5_annual.compute(), huss_era5_annual["time"].values, dim="time")
            if 'huss_era5' in existing_files_annual:
                print("  huss_era5 (annual): Already exists, skipping...")

            trend_huss_ace2_annual = None if 'huss_ace2' in existing_files_annual else linregress(huss_ace2_annual.compute(), huss_ace2_annual["time"].values, dim="time")
            if 'huss_ace2' in existing_files_annual:
                print("  huss_ace2 (annual): Already exists, skipping...")

            trend_huss_ace2_37_annual = None if 'huss_ace2_37' in existing_files_annual else linregress(huss_ace2_37_annual.compute(), huss_ace2_37_annual["time"].values, dim="time")
            if 'huss_ace2_37' in existing_files_annual:
                print("  huss_ace2_37 (annual): Already exists, skipping...")

            trend_pr_era5_annual = None if 'pr_era5' in existing_files_annual else linregress(pr_era5_annual.compute(), pr_era5_annual["time"].values, dim="time")
            if 'pr_era5' in existing_files_annual:
                print("  pr_era5 (annual): Already exists, skipping...")

            trend_ps_era5_annual = None
            if ps_era5_annual is not None:
                trend_ps_era5_annual = None if 'ps_era5' in existing_files_annual else linregress(ps_era5_annual.compute(), ps_era5_annual["time"].values, dim="time")
                if 'ps_era5' in existing_files_annual:
                    print("  ps_era5 (annual): Already exists, skipping...")

            trend_ps_ace2_annual = None
            if ps_ace2_annual is not None:
                trend_ps_ace2_annual = None if 'ps_ace2' in existing_files_annual else linregress(ps_ace2_annual.compute(), ps_ace2_annual["time"].values, dim="time")
                if 'ps_ace2' in existing_files_annual:
                    print("  ps_ace2 (annual): Already exists, skipping...")

            trend_ps_ace2_37_annual = None
            if ps_ace2_37_annual is not None:
                trend_ps_ace2_37_annual = None if 'ps_ace2_37' in existing_files_annual else linregress(ps_ace2_37_annual.compute(), ps_ace2_37_annual["time"].values, dim="time")
                if 'ps_ace2_37' in existing_files_annual:
                    print("  ps_ace2_37 (annual): Already exists, skipping...")

            # Compute annual climatologies
            print(f"Computing annual climatologies...")
            tas_clim_era5_annual = tas_era5_annual.mean("time") if 'tas_era5' not in existing_files_annual else None
            tas_clim_ace2_annual = tas_ace2_annual.mean("time") if 'tas_ace2' not in existing_files_annual else None
            tas_clim_ace2_37_annual = tas_ace2_37_annual.mean("time") if 'tas_ace2_37' not in existing_files_annual else None
            huss_clim_era5_annual = huss_era5_annual.mean("time") if 'huss_era5' not in existing_files_annual else None
            huss_clim_ace2_annual = huss_ace2_annual.mean("time") if 'huss_ace2' not in existing_files_annual else None
            huss_clim_ace2_37_annual = huss_ace2_37_annual.mean("time") if 'huss_ace2_37' not in existing_files_annual else None
            pr_clim_era5_annual = pr_era5_annual.mean("time") if 'pr_era5' not in existing_files_annual else None
            ps_clim_era5_annual = ps_era5_annual.mean("time") if (ps_era5_annual is not None and 'ps_era5' not in existing_files_annual) else None
            ps_clim_ace2_annual = ps_ace2_annual.mean("time") if (ps_ace2_annual is not None and 'ps_ace2' not in existing_files_annual) else None
            ps_clim_ace2_37_annual = ps_ace2_37_annual.mean("time") if (ps_ace2_37_annual is not None and 'ps_ace2_37' not in existing_files_annual) else None

            # Compute and save annual timeseries for global, land, and ocean means
            print(f"Computing and saving annual timeseries (global, land, ocean)...")
            timeseries_files_annual = {
                'tas_era5': os.path.join(out_dir, f"tas_era5_annual_timeseries_{yrstart}_{yrend}.nc"),
                'tas_ace2': os.path.join(out_dir, f"tas_ace2_annual_timeseries_{yrstart}_{yrend}.nc"),
                'tas_ace2_37': os.path.join(out_dir, f"tas_ace2_37_annual_timeseries_{yrstart}_{yrend}.nc"),
                'huss_era5': os.path.join(out_dir, f"huss_era5_annual_timeseries_{yrstart}_{yrend}.nc"),
                'huss_ace2': os.path.join(out_dir, f"huss_ace2_annual_timeseries_{yrstart}_{yrend}.nc"),
                'huss_ace2_37': os.path.join(out_dir, f"huss_ace2_37_annual_timeseries_{yrstart}_{yrend}.nc"),
                'pr_era5': os.path.join(out_dir, f"pr_era5_annual_timeseries_{yrstart}_{yrend}.nc"),
                'ps_era5': os.path.join(out_dir, f"ps_era5_annual_timeseries_{yrstart}_{yrend}.nc"),
                'ps_ace2': os.path.join(out_dir, f"ps_ace2_annual_timeseries_{yrstart}_{yrend}.nc"),
                'ps_ace2_37': os.path.join(out_dir, f"ps_ace2_37_annual_timeseries_{yrstart}_{yrend}.nc"),
            }

            if not os.path.exists(timeseries_files_annual['tas_era5']):
                ts = _compute_timeseries(tas_era5_annual.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files_annual['tas_era5'], ts)

            if not os.path.exists(timeseries_files_annual['tas_ace2']):
                ts = _compute_timeseries(tas_ace2_annual.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files_annual['tas_ace2'], ts)

            if not os.path.exists(timeseries_files_annual['tas_ace2_37']):
                ts = _compute_timeseries(tas_ace2_37_annual.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files_annual['tas_ace2_37'], ts)

            if not os.path.exists(timeseries_files_annual['huss_era5']):
                ts = _compute_timeseries(huss_era5_annual.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files_annual['huss_era5'], ts)

            if not os.path.exists(timeseries_files_annual['huss_ace2']):
                ts = _compute_timeseries(huss_ace2_annual.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files_annual['huss_ace2'], ts)

            if not os.path.exists(timeseries_files_annual['huss_ace2_37']):
                ts = _compute_timeseries(huss_ace2_37_annual.compute(), land_mask, ocean_mask)
                _save_timeseries(timeseries_files_annual['huss_ace2_37'], ts)

            if _should_redo('pr') or not os.path.exists(timeseries_files_annual['pr_era5']):
                ts = _compute_pr_regional_timeseries(pr_era5_annual.compute())
                _save_pr_regional_timeseries(timeseries_files_annual['pr_era5'], ts, overwrite=_should_redo('pr'))

            if ps_era5_annual is not None and not os.path.exists(timeseries_files_annual['ps_era5']):
                ts = _compute_ps_pacific_timeseries(ps_era5_annual.compute())
                _save_ps_pacific_timeseries(timeseries_files_annual['ps_era5'], ts)

            if ps_ace2_annual is not None and not os.path.exists(timeseries_files_annual['ps_ace2']):
                ts = _compute_ps_pacific_timeseries(ps_ace2_annual.compute())
                _save_ps_pacific_timeseries(timeseries_files_annual['ps_ace2'], ts)

            if ps_ace2_37_annual is not None and not os.path.exists(timeseries_files_annual['ps_ace2_37']):
                ts = _compute_ps_pacific_timeseries(ps_ace2_37_annual.compute())
                _save_ps_pacific_timeseries(timeseries_files_annual['ps_ace2_37'], ts)

            # Save annual trend and climatology files
            print(f"Saving annual trend and climatology files...")
            if 'tas_era5' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['tas_era5'], trend_tas_era5_annual, tas_clim_era5_annual)
            if 'tas_ace2' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['tas_ace2'], trend_tas_ace2_annual, tas_clim_ace2_annual)
            if 'tas_ace2_37' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['tas_ace2_37'], trend_tas_ace2_37_annual, tas_clim_ace2_37_annual)
            if 'huss_era5' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['huss_era5'], trend_huss_era5_annual, huss_clim_era5_annual)
            if 'huss_ace2' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['huss_ace2'], trend_huss_ace2_annual, huss_clim_ace2_annual)
            if 'huss_ace2_37' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['huss_ace2_37'], trend_huss_ace2_37_annual, huss_clim_ace2_37_annual)
            if 'pr_era5' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['pr_era5'], trend_pr_era5_annual, pr_clim_era5_annual, overwrite=_should_redo('pr'))
            if ps_era5_annual is not None and 'ps_era5' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['ps_era5'], trend_ps_era5_annual, ps_clim_era5_annual)
            if ps_ace2_annual is not None and 'ps_ace2' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['ps_ace2'], trend_ps_ace2_annual, ps_clim_ace2_annual)
            if ps_ace2_37_annual is not None and 'ps_ace2_37' not in existing_files_annual:
                _save_trend_and_clim(output_files_annual['ps_ace2_37'], trend_ps_ace2_37_annual, ps_clim_ace2_37_annual)

            # Compute and save individual yearly trends for huss (optional)
            print(f"Computing annual individual trends...")
            itrend_huss_era5_annual = None if 'itrend_huss_era5' in existing_itrend_files_annual else linregress(huss_era5_annual.compute(), huss_era5_annual["time"].values, dim="time")
            if 'itrend_huss_era5' in existing_itrend_files_annual:
                print("  huss_era5 (annual individual): Already exists, skipping...")

            if itrend_huss_era5_annual is not None:
                itrend_huss_era5_annual.to_netcdf(itrend_output_files_annual['itrend_huss_era5'])

            print(f"✓ Completed annual processing")

    # Process AIMIP datasets for selected seasons
    print("\n" + "="*70)
    print("Processing AIMIP datasets...")
    print("="*70)
    
    # _, tas_aimip_ids = load_aimip_datasets('tas')
    # _, huss_aimip_ids = load_aimip_datasets('huss')
    # _, pr_aimip_ids = load_aimip_datasets('pr')
    aimip_id_sets = []
    if 'ps' in vars:
        _, ps_aimip_ids = load_aimip_datasets('ps')
        _, psl_aimip_ids = load_aimip_datasets('psl')
        aimip_id_sets.append(set(ps_aimip_ids))
        aimip_id_sets.append(set(psl_aimip_ids))
    if 'pr' in vars:
        _, pr_aimip_ids = load_aimip_datasets('pr')
        aimip_id_sets.append(set(pr_aimip_ids))

    all_aimip_ids = sorted(set().union(*aimip_id_sets)) if aimip_id_sets else []
    print(f"Found {len(all_aimip_ids)} total AIMIP models: {all_aimip_ids}")
    if not all_aimip_ids:
        print("No AIMIP models found for selected variables.")
        return
    common_aimip_ids = all_aimip_ids
    
    for season in selected_seasons:
        print(f"\n--- Processing AIMIP {season} season ---")
        season_suffix = season.lower()
        
        for source_id in common_aimip_ids:
            print(f"\nProcessing AIMIP model: {source_id} ({season})")
            for var_name in vars:        
                try:
                    # Check if output already exists
                    out_file = os.path.join(out_dir, f"{var_name}_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc")
                    ts_file = os.path.join(out_dir, f"{var_name}_{source_id}_{season_suffix}_aimip_timeseries_{yrstart}_{yrend}.nc")
                    if os.path.exists(out_file) and os.path.exists(ts_file) and not _should_redo(var_name):
                        print(f"  {var_name}: Already exists, skipping...")
                        continue
                    
                    print(f"  Processing {var_name}...")
                    
                    # Load dataset
                    # grid = 'gr' if source_id == 'ACE2-ERA5' else None
                    ds = load_single_aimip_dataset(source_id, var_name)
                    if ds is None:
                        print(f"  Warning: Could not load {var_name}")
                        continue
                    
                    # Detect variable name
                    var_detected = detect_var_name(ds, var_aliases[var_name])
                    if var_detected is None:
                        print(f"  Warning: Could not detect {var_name} variable")
                        continue
                    
                    # Extract variable (keeping full spatial patterns, no zonal mean)
                    var_data = ds[var_detected]

                    try:
                        var_data = _maybe_remap_healpix_da(var_data, var_name=var_detected)
                    except Exception as e:
                        print(f"    Warning: Could not remap HEALPix data for {var_name}: {e}")
                        continue
                    
                    # Extract seasonal data
                    print(f"    Extracting {season} seasonal data...")
                    var_seasonal = extract_seasonal_data(var_data, season=season)
                    
                    # Compute and save timeseries if needed (or forced by redo mode)
                    if _should_redo(var_name) or not os.path.exists(ts_file):
                        print(f"    Computing timeseries...")
                        if var_name == 'ps':
                            ts = _compute_ps_pacific_timeseries(var_seasonal.compute())
                            _save_ps_pacific_timeseries(ts_file, ts, overwrite=_should_redo(var_name))
                        elif var_name == 'pr':
                            ts = _compute_pr_regional_timeseries(var_seasonal.compute())
                            _save_pr_regional_timeseries(ts_file, ts, overwrite=_should_redo(var_name))
                        else:
                            ts = _compute_timeseries(var_seasonal.compute(), land_mask, ocean_mask)
                            _save_timeseries(ts_file, ts, overwrite=_should_redo(var_name))
                    else:
                        print(f"    Timeseries already exists, skipping computation...")
                    
                    # Compute and save trend if needed (or forced by redo mode)
                    if _should_redo(var_name) or not os.path.exists(out_file):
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
                        _save_trend_and_clim(out_file, trend, clim, overwrite=_should_redo(var_name))
                    else:
                        print(f"    Trend/climatology already exists, skipping computation...")
                    
                    print(f"  ✓ Completed {var_name}")
                    
                except Exception as e:
                    print(f"  Error processing {source_id}/{var_name} ({season}): {e}")
                    continue
    
    if process_annual:
        # Process AIMIP datasets for annual means
        print("\n" + "="*70)
        print("Processing AIMIP annual means...")
        print("="*70)

        for source_id in common_aimip_ids:
            print(f"\nProcessing AIMIP model: {source_id} (annual)")
            for var_name in vars:
                try:
                    # Check if output already exists
                    out_file = os.path.join(out_dir, f"{var_name}_{source_id}_annual_aimip_trend_clim_{yrstart}_{yrend}.nc")
                    ts_file = os.path.join(out_dir, f"{var_name}_{source_id}_annual_aimip_timeseries_{yrstart}_{yrend}.nc")
                    if os.path.exists(out_file) and os.path.exists(ts_file) and not _should_redo(var_name):
                        print(f"  {var_name}: Already exists, skipping...")
                        continue

                    print(f"  Processing {var_name}...")

                    # Load dataset
                    # grid = 'gr' if source_id == 'ACE2-ERA5' else None
                    ds = load_single_aimip_dataset(source_id, var_name)
                    if ds is None:
                        print(f"  Warning: Could not load {var_name}")
                        continue

                    # Detect variable name
                    var_detected = detect_var_name(ds, var_aliases[var_name])
                    if var_detected is None:
                        print(f"  Warning: Could not detect {var_name} variable")
                        continue

                    # Extract variable (keeping full spatial patterns, no zonal mean)
                    var_data = ds[var_detected]

                    try:
                        var_data = _maybe_remap_healpix_da(var_data, var_name=var_detected)
                    except Exception as e:
                        print(f"    Warning: Could not remap HEALPix data for {var_name}: {e}")
                        continue

                    # Extract annual data
                    print(f"    Extracting annual mean data...")
                    var_annual = extract_annual_data(var_data)

                    # Compute and save timeseries if needed (or forced by redo mode)
                    if _should_redo(var_name) or not os.path.exists(ts_file):
                        print(f"    Computing timeseries...")
                        if var_name == 'ps':
                            ts = _compute_ps_pacific_timeseries(var_annual.compute())
                            _save_ps_pacific_timeseries(ts_file, ts, overwrite=_should_redo(var_name))
                        elif var_name == 'pr':
                            ts = _compute_pr_regional_timeseries(var_annual.compute())
                            _save_pr_regional_timeseries(ts_file, ts, overwrite=_should_redo(var_name))
                        else:
                            ts = _compute_timeseries(var_annual.compute(), land_mask, ocean_mask)
                            _save_timeseries(ts_file, ts, overwrite=_should_redo(var_name))
                    else:
                        print(f"    Timeseries already exists, skipping computation...")

                    # Compute and save trend if needed (or forced by redo mode)
                    if _should_redo(var_name) or not os.path.exists(out_file):
                        print(f"    Computing trend...")
                        trend = compute_trend(var_annual.sel(time=slice(yrstart, yrend)), time_dim="time")

                        # Compute climatology
                        print(f"    Computing climatology...")
                        try:
                            clim = var_annual.sel(time=slice(yrstart, yrend)).mean("time")
                        except:
                            clim = var_annual.mean("time")

                        # Save
                        print(f"    Saving to {out_file}")
                        _save_trend_and_clim(out_file, trend, clim, overwrite=_should_redo(var_name))
                    else:
                        print(f"    Trend/climatology already exists, skipping computation...")

                    print(f"  ✓ Completed {var_name}")

                except Exception as e:
                    print(f"  Error processing {source_id}/{var_name} (annual): {e}")
                    continue
    
    # Process AMIP and AMIP-piForcing raw models
    for dataset_family, discover_fn in [
        ('amip', _discover_amip_files),
        ('amip_piforcing', _discover_amip_piforcing_files),
    ]:
        print("\n" + "="*70)
        print(f"Processing {dataset_family} datasets...")
        print("="*70)

        for var_name in vars:
            discoveries = discover_fn(var_name)
            if not discoveries:
                print(f"  No {dataset_family} files found for {var_name}, skipping.")
                continue
            print(f"  Found {len(discoveries)} {dataset_family} candidate files for {var_name}")

            for model_id, source_files in discoveries:
                # Check whether ALL outputs (all seasons + annual) already exist.
                # Only open the file if at least one output is missing.
                all_periods = list(selected_seasons) + (['annual'] if process_annual else [])
                needs_work = any(
                    not os.path.exists(os.path.join(
                        out_dir,
                        f"{var_name}_{model_id}_{p.lower()}_{dataset_family}_trend_clim_{yrstart}_{yrend}.nc",
                    ))
                    or not os.path.exists(os.path.join(
                        out_dir,
                        f"{var_name}_{model_id}_{p.lower()}_{dataset_family}_timeseries_{yrstart}_{yrend}.nc",
                    ))
                    for p in all_periods
                )
                if not needs_work and not _should_redo(var_name):
                    print(f"  {model_id}/{var_name}: All outputs exist, skipping.")
                    continue

                # Open file only now that we know work is needed
                if dataset_family == 'amip_piforcing':
                    var_data = _open_concat_member_files_for_var(
                        source_files,
                        var_aliases[var_name],
                        f"{dataset_family}/{model_id}/{var_name}",
                    )
                else:
                    var_data = _open_file_for_var(source_files, var_aliases[var_name])
                if var_data is None:
                    continue

                # --- Seasonal ---
                for season in selected_seasons:
                    season_suffix = season.lower()
                    out_file = os.path.join(
                        out_dir,
                        f"{var_name}_{model_id}_{season_suffix}_{dataset_family}_trend_clim_{yrstart}_{yrend}.nc",
                    )
                    ts_file = os.path.join(
                        out_dir,
                        f"{var_name}_{model_id}_{season_suffix}_{dataset_family}_timeseries_{yrstart}_{yrend}.nc",
                    )
                    if os.path.exists(out_file) and os.path.exists(ts_file) and not _should_redo(var_name):
                        print(f"  {model_id}/{var_name} ({season}): Already exists, skipping...")
                        continue
                    try:
                        var_seasonal = extract_seasonal_data(var_data, season=season)
                        try:
                            var_seasonal = var_seasonal.sel(time=slice(yrstart, yrend))
                        except Exception:
                            pass

                        if _should_redo(var_name) or not os.path.exists(ts_file):
                            if var_name == 'ps':
                                ts_dict = _compute_ps_pacific_timeseries(var_seasonal.compute())
                                _save_ps_pacific_timeseries(ts_file, ts_dict, overwrite=_should_redo(var_name))
                            elif var_name == 'pr':
                                ts_dict = _compute_pr_regional_timeseries(var_seasonal.compute())
                                _save_pr_regional_timeseries(ts_file, ts_dict, overwrite=_should_redo(var_name))
                            else:
                                ts_dict = _compute_timeseries(var_seasonal.compute(), land_mask, ocean_mask)
                                _save_timeseries(ts_file, ts_dict, overwrite=_should_redo(var_name))

                        if _should_redo(var_name) or not os.path.exists(out_file):
                            trend = compute_trend(
                                var_seasonal.sel(time=slice(yrstart, yrend)), time_dim="time"
                            )
                            clim = var_seasonal.sel(time=slice(yrstart, yrend)).mean("time")
                            _save_trend_and_clim(out_file, trend, clim, overwrite=_should_redo(var_name))

                        print(f"  {model_id}/{var_name} ({season})")
                    except Exception as e:
                        print(f"  Error processing {model_id}/{var_name} ({season}): {e}")
                        continue

                # --- Annual ---
                if process_annual:
                    out_file_ann = os.path.join(
                        out_dir,
                        f"{var_name}_{model_id}_annual_{dataset_family}_trend_clim_{yrstart}_{yrend}.nc",
                    )
                    ts_file_ann = os.path.join(
                        out_dir,
                        f"{var_name}_{model_id}_annual_{dataset_family}_timeseries_{yrstart}_{yrend}.nc",
                    )
                    if os.path.exists(out_file_ann) and os.path.exists(ts_file_ann) and not _should_redo(var_name):
                        print(f"  {model_id}/{var_name} (annual): Already exists, skipping...")
                        continue
                    try:
                        var_annual = extract_annual_data(var_data)
                        try:
                            var_annual = var_annual.sel(time=slice(yrstart, yrend))
                        except Exception:
                            pass

                        if _should_redo(var_name) or not os.path.exists(ts_file_ann):
                            if var_name == 'ps':
                                ts_dict = _compute_ps_pacific_timeseries(var_annual.compute())
                                _save_ps_pacific_timeseries(ts_file_ann, ts_dict, overwrite=_should_redo(var_name))
                            elif var_name == 'pr':
                                ts_dict = _compute_pr_regional_timeseries(var_annual.compute())
                                _save_pr_regional_timeseries(ts_file_ann, ts_dict, overwrite=_should_redo(var_name))
                            else:
                                ts_dict = _compute_timeseries(var_annual.compute(), land_mask, ocean_mask)
                                _save_timeseries(ts_file_ann, ts_dict, overwrite=_should_redo(var_name))

                        if _should_redo(var_name) or not os.path.exists(out_file_ann):
                            trend = compute_trend(
                                var_annual.sel(time=slice(yrstart, yrend)), time_dim="time"
                            )
                            clim = var_annual.sel(time=slice(yrstart, yrend)).mean("time")
                            _save_trend_and_clim(out_file_ann, trend, clim, overwrite=_should_redo(var_name))

                        print(f"  {model_id}/{var_name} (annual)")
                    except Exception as e:
                        print(f"  Error processing {model_id}/{var_name} (annual): {e}")
                        continue

    print("\n" + "="*70)
    print("All processing complete!")
    print("="*70)


if __name__ == "__main__":
    main()
