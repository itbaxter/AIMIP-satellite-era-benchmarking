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
from aimip_utils import (
    get_season,
    compute_zonal_mean,
)
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard


def _get_coord_name(da, candidates):
    for candidate in candidates:
        if candidate in da.coords or candidate in da.dims:
            return candidate
    for dim in da.dims:
        for candidate in candidates:
            if candidate in dim.lower():
                return dim
    raise ValueError(f"Could not find coordinate among {candidates}")


def _save_timeseries(out_path, ts_da, attrs=None):
    if os.path.exists(out_path):
        print(f"File already exists: {out_path}")
        return

    out = xr.Dataset(dict(timeseries=ts_da))
    if attrs is not None:
        out["timeseries"].attrs.update(attrs)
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
        return get_season(da, season=season)
    except Exception:
        if season == 'DJF':
            seasonal_data = da.where(da.time.dt.month.isin([12, 1, 2]), drop=True)
        elif season == 'JJA':
            seasonal_data = da.where(da.time.dt.month.isin([6, 7, 8]), drop=True)
        else:
            raise ValueError(f"Season {season} not supported. Use 'DJF' or 'JJA'")

        if season == 'DJF':
            time_shifted = seasonal_data.time.copy()
            time_shifted = xr.where(
                seasonal_data.time.dt.month == 12,
                seasonal_data.time + np.timedelta64(31, 'D'),
                seasonal_data.time
            )
            seasonal_data = seasonal_data.assign_coords(time=time_shifted)

        seasonal_mean = seasonal_data.groupby('time.year').mean('time')
        seasonal_mean = seasonal_mean.rename({'year': 'time'})

        return seasonal_mean


def compute_domain_timeseries(da, lat1, lat2, lev_range):
    lat_name = _get_coord_name(da, ["latitude", "lat"])
    lev_name = _get_coord_name(da, ["lev_p", "level", "plev", "lev"])

    arr = da.sortby(lat_name)
    lev = arr[lev_name]
    if float(lev.max()) > 2000:
        arr = arr.assign_coords({lev_name: lev / 100.0})
    arr = arr.sortby(lev_name)
    arr = arr.sortby(lat_name)

    band1 = arr.sel({lat_name: slice(lat1[0], lat1[1]), lev_name: slice(lev_range[0], lev_range[1])})
    band2 = arr.sel({lat_name: slice(lat2[0], lat2[1]), lev_name: slice(lev_range[0], lev_range[1])})

    w1 = np.cos(np.deg2rad(band1[lat_name]))
    w2 = np.cos(np.deg2rad(band2[lat_name]))
    v1 = band1.weighted(w1).mean(lat_name).mean(lev_name)
    v2 = band2.weighted(w2).mean(lat_name).mean(lev_name)
    return v1 - v2


def load_aimip_datasets(variable):
    """Load all AIMIP datasets for a given variable (ua or ta)"""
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
    base_dir = paths.CTB_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, "../process_AI/data"))
    out_dir = os.path.join(base_dir, "data", "main_trends")
    ts_out_dir = os.path.join(out_dir, "domain_timeseries")
    os.makedirs(ts_out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2020
    time_slice = slice(yrstart, yrend)

    seasons = ['JJA', 'DJF']

    var_aliases = {
        'ua': ['ua', 'u', 'u_component_of_wind', 'U'],
        'ta': ['ta', 't', 'temperature', 'T']
    }

    domain_configs = {
        "NH": {
            "ta": ((0, 20), (40, 60), (200, 350)),
            "ua": ((40, 50), (20, 30), (450, 550)),
        },
        "SH": {
            "ta": ((-40, -20), (-80, -60), (125, 255)),
            "ua": ((-60, -50), (-40, -30), (450, 550)),
        },
    }

    for season in seasons:
        print("\n" + "="*70)
        print(f"Processing {season} season domain time series...")
        print("="*70)

        if season == 'DJF':
            print("Loading data...")
            ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
            ua_amip = xr.open_dataset(os.path.join(data_dir, "ua_amip.nc"), engine="netcdf4", chunks={"time": 120})["ua"].sel(time=time_slice)
            ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
            ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

            ta_era5 = xr.open_dataset(os.path.join(data_dir, "ta_era5_djf.nc"), engine="netcdf4", chunks={"time": 120})["t"].sel(time=time_slice)
            ta_amip = xr.open_dataset(os.path.join(data_dir, "ta_amip.nc"), engine="netcdf4", chunks={"time": 120})["ta"].sel(time=time_slice)
            ta_ace2 = xr.open_dataset(os.path.join(data_dir, "ta_ace2.nc"), engine="netcdf4", chunks={"time": 120})["T"].sel(time=time_slice)
            ta_ngcm = xr.open_dataset(os.path.join(data_dir, "ta_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["temperature"].sel(time=time_slice)
        elif season == 'JJA':
            print("Loading data...")
            ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
            ua_amip = xr.open_dataset(os.path.join(data_dir, "ua_amip_jja.nc"), engine="netcdf4", chunks={"time": 120})["ua"].sel(time=time_slice)
            ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
            ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

            ta_era5 = xr.open_dataset(os.path.join(data_dir, "ta_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["t"].sel(time=time_slice)
            ta_amip = xr.open_dataset(os.path.join(data_dir, "ta_amip_jja.nc"), engine="netcdf4", chunks={"time": 120})["ta"].sel(time=time_slice)
            ta_ace2 = xr.open_dataset(os.path.join(data_dir, "ta_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["T"].sel(time=time_slice)
            ta_ngcm = xr.open_dataset(os.path.join(data_dir, "ta_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["temperature"].sel(time=time_slice)
        else:
            raise ValueError(f"Season {season} not supported")

        data_by_source = {
            "era5": {"ua": ua_era5, "ta": ta_era5},
            "amip": {"ua": ua_amip, "ta": ta_amip},
            "ace2": {"ua": ua_ace2, "ta": ta_ace2},
            "ngcm": {"ua": ua_ngcm, "ta": ta_ngcm},
        }

        season_suffix = season.lower()

        print(f"Computing {season} NH/SH domain time series for ERA5/AMIP/ACE2/NGCM...")
        for source, var_map in data_by_source.items():
            for var_name in ["ua", "ta"]:
                da = var_map[var_name]
                try:
                    da_seasonal = extract_seasonal_data(da, season=season)
                    da_seasonal = da_seasonal.sel(time=slice(yrstart, yrend))
                except Exception:
                    da_seasonal = da.sel(time=slice(yrstart, yrend))

                for hemi in ["NH", "SH"]:
                    lat1, lat2, lev_range = domain_configs[hemi][var_name]
                    ts = compute_domain_timeseries(da_seasonal, lat1, lat2, lev_range)
                    ts.name = "timeseries"

                    out_file = os.path.join(
                        ts_out_dir,
                        f"{var_name}_{source}_{season_suffix}_{hemi.lower()}_domain_timeseries_{yrstart}_{yrend}.nc",
                    )
                    attrs = {
                        "source": source,
                        "variable": var_name,
                        "season": season,
                        "hemisphere_domain": hemi,
                        "lat1": f"{lat1[0]}:{lat1[1]}",
                        "lat2": f"{lat2[0]}:{lat2[1]}",
                        "lev_range_hpa": f"{lev_range[0]}:{lev_range[1]}",
                    }
                    _save_timeseries(out_file, ts, attrs=attrs)

        print("\n" + "="*70)
        print(f"Processing AIMIP {season} season domain time series...")
        print("="*70)

        _, ua_aimip_ids = load_aimip_datasets('ua')
        _, ta_aimip_ids = load_aimip_datasets('ta')
        common_aimip_ids = sorted(set(ua_aimip_ids) & set(ta_aimip_ids))
        print(f"Found {len(common_aimip_ids)} common AIMIP models: {common_aimip_ids}")

        for source_id in common_aimip_ids:
            print(f"\nProcessing AIMIP model: {source_id} ({season})")
            try:
                grid = 'gr' if source_id == 'ACE2-ERA5' else None

                ds_ua = load_single_aimip_dataset(source_id, 'ua', grid=grid)
                ds_ta = load_single_aimip_dataset(source_id, 'ta', grid=grid)
                if ds_ua is None or ds_ta is None:
                    print("  Warning: Could not load ua/ta")
                    continue

                ua_detected = detect_var_name(ds_ua, var_aliases['ua'])
                ta_detected = detect_var_name(ds_ta, var_aliases['ta'])
                if ua_detected is None or ta_detected is None:
                    print("  Warning: Could not detect ua/ta variables")
                    continue

                ua_data = compute_zonal_mean(ds_ua, var_name=ua_detected)
                ta_data = compute_zonal_mean(ds_ta, var_name=ta_detected)

                ua_seasonal = extract_seasonal_data(ua_data, season=season)
                ta_seasonal = extract_seasonal_data(ta_data, season=season)
                try:
                    ua_seasonal = ua_seasonal.sel(time=slice(yrstart, yrend))
                    ta_seasonal = ta_seasonal.sel(time=slice(yrstart, yrend))
                except Exception:
                    pass

                for hemi in ["NH", "SH"]:
                    for var_name, da in [('ua', ua_seasonal), ('ta', ta_seasonal)]:
                        lat1, lat2, lev_range = domain_configs[hemi][var_name]
                        ts = compute_domain_timeseries(da, lat1, lat2, lev_range)
                        ts.name = "timeseries"

                        out_file = os.path.join(
                            ts_out_dir,
                            f"{var_name}_{source_id}_{season_suffix}_{hemi.lower()}_aimip_domain_timeseries_{yrstart}_{yrend}.nc",
                        )
                        attrs = {
                            "source": source_id,
                            "variable": var_name,
                            "season": season,
                            "hemisphere_domain": hemi,
                            "dataset_family": "AIMIP",
                            "lat1": f"{lat1[0]}:{lat1[1]}",
                            "lat2": f"{lat2[0]}:{lat2[1]}",
                            "lev_range_hpa": f"{lev_range[0]}:{lev_range[1]}",
                        }
                        _save_timeseries(out_file, ts, attrs=attrs)

            except Exception as e:
                print(f"  Error processing {source_id}: {e}")
                continue

        print(f"✓ Completed {season} domain time series processing")

    print("\n" + "="*70)
    print("All domain time series processing complete!")
    print("="*70)


if __name__ == "__main__":
    main()
