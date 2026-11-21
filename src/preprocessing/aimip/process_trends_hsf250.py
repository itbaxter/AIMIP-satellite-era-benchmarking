"""
Process horizontal streamfunction (hsf) trends for core products and AIMIP datasets.

This script:
1. loads ua and va,
2. extracts DJF/JJA means,
3. computes horizontal streamfunction at all available vertical levels using windspharm,
4. saves trend + climatology files and individual-member trend files in data/main_trends.
"""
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
from windspharm.xarray import VectorWind

from aimip_utils import (
    detect_lat_dim,
    detect_lon_dim,
    detect_lev_dim,
    detect_var_name,
    get_season,
    compute_trend,
    is_unstructured_grid,
    regrid_to_latlon,
)

try:
    import healpix as hp
    import easygems.remap as egr
    import easygems.healpix as egh
    HEALPIX_AVAILABLE = True
except ImportError:
    HEALPIX_AVAILABLE = False
    print("Warning: healpix/easygems not available, cBottle remapping will be skipped")


def _save_trend_and_clim(out_path, trend_ds, climatology_da):
    out = trend_ds.copy()
    out["climatology"] = climatology_da
    out.to_netcdf(out_path)


def _save_itrend(out_path, trend_ds):
    trend_ds.to_netcdf(out_path)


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
    Remap HEALPix data to a regular 1x1 lat/lon grid.
    Supports data with optional time and member_id dimensions.
    """
    if not HEALPIX_AVAILABLE:
        print("  Cannot remap HEALPix data: easygems not installed")
        return None

    try:
        if var_name is None or var_name not in ds.data_vars:
            var_name = list(ds.data_vars)[0] if ds.data_vars else None
        if var_name is None:
            return None

        data = ds[var_name]

        target_lon = np.arange(-180, 180, 1.0)
        target_lat = np.arange(-89.5, 90.0, 1.0)
        lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)

        src_lon = _find_coord_like(ds, ["longitude", "lon", "clon", "x"])
        src_lat = _find_coord_like(ds, ["latitude", "lat", "clat", "y"])
        if src_lon is None or src_lat is None:
            print(f"  Could not find source lon/lat for HEALPix remap")
            print(f"    Available coords: {list(ds.coords)}")
            print(f"    Available data_vars: {list(ds.data_vars)}")
            return None

        # Ensure we have 1D arrays
        if src_lon.ndim > 1:
            src_lon = src_lon.values.ravel()
        else:
            src_lon = src_lon.values
        if src_lat.ndim > 1:
            src_lat = src_lat.values.ravel()
        else:
            src_lat = src_lat.values

        weights = egr.compute_weights_delaunay(
            points=(src_lon, src_lat),
            xi=(lon_grid.ravel(), lat_grid.ravel()),
        )

        has_time = "time" in data.dims
        has_member = "member_id" in data.dims

        if has_time and has_member:
            times = data["time"].values
            members = data["member_id"].values
            remapped_t = []
            for t in times:
                remapped_m = []
                for m in members:
                    sl = data.sel(time=t, member_id=m)
                    r = egr.apply_weights(sl, **weights)
                    remapped_m.append(np.asarray(r).reshape(lat_grid.shape))
                remapped_t.append(np.stack(remapped_m, axis=0))
            arr = np.stack(remapped_t, axis=0)
            remapped_da = xr.DataArray(
                arr,
                coords={"time": times, "member_id": members, "lat": target_lat, "lon": target_lon},
                dims=["time", "member_id", "lat", "lon"],
            )
        elif has_member:
            members = data["member_id"].values
            remapped_m = []
            for m in members:
                sl = data.sel(member_id=m)
                r = egr.apply_weights(sl, **weights)
                remapped_m.append(np.asarray(r).reshape(lat_grid.shape))
            arr = np.stack(remapped_m, axis=0)
            remapped_da = xr.DataArray(
                arr,
                coords={"member_id": members, "lat": target_lat, "lon": target_lon},
                dims=["member_id", "lat", "lon"],
            )
        elif has_time:
            times = data["time"].values
            remapped_t = []
            for t in times:
                sl = data.sel(time=t)
                r = egr.apply_weights(sl, **weights)
                remapped_t.append(np.asarray(r).reshape(lat_grid.shape))
            arr = np.stack(remapped_t, axis=0)
            remapped_da = xr.DataArray(
                arr,
                coords={"time": times, "lat": target_lat, "lon": target_lon},
                dims=["time", "lat", "lon"],
            )
        else:
            r = egr.apply_weights(data, **weights)
            arr = np.asarray(r).reshape(lat_grid.shape)
            remapped_da = xr.DataArray(
                arr,
                coords={"lat": target_lat, "lon": target_lon},
                dims=["lat", "lon"],
            )

        return xr.Dataset({var_name: remapped_da})
    except Exception as exc:
        print(f"  HEALPix remap failed: {exc}")
        return None


def _standardize_latlon_order(da):
    lat_dim = detect_lat_dim(da)
    lon_dim = detect_lon_dim(da)
    if lat_dim is None or lon_dim is None:
        raise ValueError("Could not detect lat/lon dimensions")

    # windspharm expects latitude ordered north->south
    da = da.sortby(lat_dim, ascending=False)
    if float(da[lon_dim].max()) > 180:
        da = da.assign_coords({lon_dim: (((da[lon_dim] + 180) % 360) - 180)}).sortby(lon_dim)

    return da, lat_dim, lon_dim


def _compute_hsf(ua_da, va_da):
    lat_dim = detect_lat_dim(ua_da)
    lon_dim = detect_lon_dim(ua_da)
    
    if lat_dim is None or lon_dim is None:
        raise ValueError(
            f"Could not detect lat/lon dimensions in data. "
            f"Available dims: {list(ua_da.dims)}. "
            f"Available coords: {list(ua_da.coords)}. "
            f"Data may need remapping from unstructured/HEALPix grid."
        )
    
    ua, lat_dim, lon_dim = _standardize_latlon_order(ua_da)
    va, _, _ = _standardize_latlon_order(va_da)

    ua, va = xr.align(ua, va, join="inner")

    dim_order = [d for d in ua.dims if d not in (lat_dim, lon_dim)] + [lat_dim, lon_dim]
    wind = VectorWind(ua.transpose(*dim_order), va.transpose(*dim_order))
    #hsf = wind.streamfunction()
    hsf = wind.velocitypotential()
    hsf.name = "hsf"
    hsf.attrs["long_name"] = "Horizontal streamfunction"
    hsf.attrs["units"] = "m2 s-1"
    return hsf


def extract_seasonal_data(da, season="DJF"):
    try:
        if season == "ANNUAL":
            annual_mean = da.groupby("time.year").mean("time")
            return annual_mean.rename({"year": "time"})
        return get_season(da, season=season)
    except Exception:
        if season == "DJF":
            seasonal_data = da.where(da.time.dt.month.isin([12, 1, 2]), drop=True)
        elif season == "JJA":
            seasonal_data = da.where(da.time.dt.month.isin([6, 7, 8]), drop=True)
        elif season == "ANNUAL":
            seasonal_mean = da.groupby("time.year").mean("time")
            return seasonal_mean.rename({"year": "time"})
        else:
            raise ValueError(f"Season {season} not supported")

        seasonal_mean = seasonal_data.groupby("time.year").mean("time")
        seasonal_mean = seasonal_mean.rename({"year": "time"})
        return seasonal_mean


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


def _normalize_member_ids(da, start_member_id=1):
    if "member_id" in da.dims:
        n_members = da.sizes["member_id"]
        return da.assign_coords(member_id=np.arange(start_member_id, start_member_id + n_members)), n_members
    return da.expand_dims(member_id=[start_member_id]), 1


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
                da, n_members = _normalize_member_ids(da, start_member_id=next_member_id)
                next_member_id += n_members
                members.append(da)
            except Exception as exc:
                print(f"  Warning: Could not load AMIP file {path}: {exc}")

        if members:
            print(f"Loaded AMIP {variable} from {resolution} with {next_member_id - 1} members")
            return xr.concat(members, dim="member_id")

    print(f"Warning: No AMIP files found for variable {variable}")
    return None


def load_aimip_datasets(variable):
    files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"*/{variable}/Amon/{variable}_Amon_*nc")))
    if not files:
        return {}, []

    source_ids = list(np.unique([f.split("_")[2] for f in files]))
    grids = {}
    for source_id in source_ids:
        grids[source_id] = list(np.unique([f.split("_")[-2].split(".")[0] for f in files if source_id in f]))

    return grids, source_ids


def load_single_aimip_dataset(source_id, variable, grid=None):
    if grid is None:
        files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*.nc")))
    else:
        files = sorted(glob.glob(os.path.join(paths.AIMIP_RAW_DIR, f"{source_id}/{variable}/Amon/{variable}_Amon_{source_id}*{grid}*.nc")))
    if not files:
        return None
    try:
        ds = xr.open_mfdataset(files, combine="nested", concat_dim="member_id")
        if "member_id" in ds.dims:
            ds = ds.assign_coords({"member_id": np.arange(1, ds.sizes["member_id"] + 1)})
        return ds
    except Exception as exc:
        print(f"    Error loading {source_id}/{variable}: {exc}")
        return None


def _compute_hsf_member_field(ua_da, va_da):
    ua_da, va_da = xr.align(ua_da, va_da, join="inner")

    if "member_id" in ua_da.dims and "member_id" in va_da.dims:
        hsf_members = []
        members = ua_da["member_id"].values
        for member in members:
            ua_member = ua_da.sel(member_id=member, drop=True)
            va_member = va_da.sel(member_id=member, drop=True)
            hsf_members.append(_compute_hsf(ua_member, va_member))
        hsf = xr.concat(hsf_members, dim="member_id").assign_coords(member_id=members)
    else:
        hsf = _compute_hsf(ua_da, va_da)

    return hsf


def _load_core_ua_va(season, data_dir, time_slice):
    if season in {"DJF", "ANNUAL"}:
        ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
        ua_amip = load_amip_monthly("ua", ["ua", "u", "u_component_of_wind", "U"], yrstart=time_slice.start, yrend=time_slice.stop)
        ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
        ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

        va_era5 = xr.open_dataset(os.path.join(data_dir, "va_era5.nc"), engine="netcdf4", chunks={"time": 120})["v"].sel(time=time_slice)
        va_amip = load_amip_monthly("va", ["va", "v", "v_component_of_wind", "V"], yrstart=time_slice.start, yrend=time_slice.stop)
        va_ace2 = xr.open_dataset(os.path.join(data_dir, "va_ace2.nc"), engine="netcdf4", chunks={"time": 120})["V"].sel(time=time_slice)
        va_ngcm = xr.open_dataset(os.path.join(data_dir, "va_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["v_component_of_wind"].sel(time=time_slice)
    elif season == "JJA":
        ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["u"].sel(time=time_slice)
        ua_amip = load_amip_monthly("ua", ["ua", "u", "u_component_of_wind", "U"], yrstart=time_slice.start, yrend=time_slice.stop)
        ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["U"].sel(time=time_slice)
        ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"].sel(time=time_slice)

        va_era5 = xr.open_dataset(os.path.join(data_dir, "va_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["v"].sel(time=time_slice)
        va_amip = load_amip_monthly("va", ["va", "v", "v_component_of_wind", "V"], yrstart=time_slice.start, yrend=time_slice.stop)
        va_ace2 = xr.open_dataset(os.path.join(data_dir, "va_ace2.jja.nc"), engine="netcdf4", chunks={"time": 120})["V"].sel(time=time_slice)
        va_ngcm = xr.open_dataset(os.path.join(data_dir, "va_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["v_component_of_wind"].sel(time=time_slice)
    else:
        raise ValueError(f"Unsupported season: {season}")

    return {
        "era5": (ua_era5, va_era5),
        "amip": (ua_amip, va_amip),
        "ace2": (ua_ace2, va_ace2),
        "ngcm": (ua_ngcm, va_ngcm),
    }


def _load_aimip_pair(source_id):
    grid = "gr" if source_id == "ACE2-ERA5" else None
    ua_ds = load_single_aimip_dataset(source_id, "ua", grid=grid)
    va_ds = load_single_aimip_dataset(source_id, "va", grid=grid)
    if ua_ds is None or va_ds is None:
        return None, None

    ua_var = detect_var_name(ua_ds, ["ua", "u", "eastward_wind"]) or list(ua_ds.data_vars)[0]
    va_var = detect_var_name(va_ds, ["va", "v", "northward_wind"]) or list(va_ds.data_vars)[0]
    return ua_ds[ua_var], va_ds[va_var]


def _maybe_regrid_if_unstructured(da, source_id=None):
    remap_sources = {"cbottle", "cbottle-1-3", "dlesym"}
    source_key = str(source_id).lower() if source_id is not None else ""
    should_remap = source_key in remap_sources

    if isinstance(da, xr.DataArray):
        ds = da.to_dataset(name="var")
    else:
        ds = da

    if should_remap:
        # Check if data already has proper lat/lon dimensions
        has_latlon_dims = (detect_lat_dim(ds) is not None) and (detect_lon_dim(ds) is not None)
        
        if has_latlon_dims:
            # Already in lat/lon format, no remapping needed
            return da
        
        # Detect HEALPix-like grids by dimension names
        healpix_like = any(tok in d.lower() for d in ds.dims for tok in ["i", "cell", "ncol", "pix", "face"])
        
        # If we have HEALPix-like dims or it's an unstructured grid, try remapping
        if healpix_like or is_unstructured_grid(ds):
            print(f"  {source_id}: Attempting HEALPix/unstructured remap...")
            
            # Try dedicated HEALPix remap first
            ds_hp = _remap_healpix_to_latlon(ds, var_name="var")
            if ds_hp is not None and "var" in ds_hp.data_vars:
                print(f"  {source_id}: Successfully remapped to lat/lon")
                return ds_hp["var"]
            
            # # Fallback: try generic unstructured grid remap
            # try:
            #     ds_rg = regrid_to_latlon(ds, dlat=1.0, dlon=1.0)
            #     if "var" in ds_rg.data_vars:
            #         print(f"  {source_id}: Remapped via regrid_to_latlon")
            #         return ds_rg["var"]
            # except Exception as exc:
            #     print(f"  {source_id}: regrid_to_latlon also failed ({exc})")
            
            # As last resort, check if any coordinate arrays can serve as lat/lon
            print(f"  {source_id}: Warning - could not remap HEALPix grid, trying raw data")

    return da


def main():
    base_dir = paths.AIMIP_DIR
    data_dir = os.path.abspath(os.path.join(base_dir, "../process_AI/data"))
    out_dir = os.path.join(base_dir, "data", "main_trends")
    os.makedirs(out_dir, exist_ok=True)

    yrstart = 1981
    yrend = 2020
    seasons = ["ANNUAL", "JJA", "DJF"]
    core_sources = ["era5", "amip", "ace2", "ngcm"]
    time_slice = slice(yrstart, yrend)

    for season in seasons:
        season_suffix = season.lower()
        print("\n" + "=" * 70)
        print(f"Processing core datasets for {season}")
        print("=" * 70)

        core_data = _load_core_ua_va(season, data_dir, time_slice)

        output_files = {
            "hsf_era5": os.path.join(out_dir, f"hsf_era5_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            "hsf_amip": os.path.join(out_dir, f"hsf_amip_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            "hsf_ace2": os.path.join(out_dir, f"hsf_ace2_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
            "hsf_ngcm": os.path.join(out_dir, f"hsf_ngcm_{season_suffix}_trend_clim_{yrstart}_{yrend}.nc"),
        }
        itrend_output_files = {
            "itrend_hsf_amip": os.path.join(out_dir, f"hsf_amip_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
            "itrend_hsf_ace2": os.path.join(out_dir, f"hsf_ace2_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
            "itrend_hsf_ngcm": os.path.join(out_dir, f"hsf_ngcm_{season_suffix}_itrend_{yrstart}_{yrend}.nc"),
        }

        existing_files = [k for k, v in output_files.items() if os.path.exists(v)]
        existing_itrend_files = [k for k, v in itrend_output_files.items() if os.path.exists(v)]

        hsf_fields = {}
        for source_id in core_sources:
            key = f"hsf_{source_id}"
            try:
                ua, va = core_data[source_id]
                if ua is None or va is None:
                    raise ValueError("missing input data")
                ua = _maybe_regrid_if_unstructured(ua, source_id=source_id)
                va = _maybe_regrid_if_unstructured(va, source_id=source_id)
                if source_id == "amip" and season in {"DJF", "JJA"}:
                    ua = extract_seasonal_data(ua, season=season)
                    va = extract_seasonal_data(va, season=season)
                if season == "ANNUAL":
                    ua = extract_seasonal_data(ua, season=season)
                    va = extract_seasonal_data(va, season=season)
                hsf_fields[source_id] = _compute_hsf_member_field(ua, va)
            except Exception as exc:
                print(f"  {source_id}: failed ({exc})")
                hsf_fields[source_id] = None

        print(f"Computing {season} trends...")
        for source_id in core_sources:
            key = f"hsf_{source_id}"
            if key in existing_files or hsf_fields[source_id] is None:
                if key in existing_files:
                    print(f"  {key}: Already exists, skipping...")
                continue

            field = hsf_fields[source_id]
            field_mean = field.mean("member_id") if "member_id" in field.dims else field
            trend = compute_trend(field_mean, time_dim="time")
            clim = field_mean.mean("time")
            _save_trend_and_clim(output_files[key], trend, clim)

        print(f"Computing {season} individual member trends...")
        for source_id in ["amip", "ace2", "ngcm"]:
            it_key = f"itrend_hsf_{source_id}"
            if it_key in existing_itrend_files:
                print(f"  {it_key}: Already exists, skipping...")
                continue
            field = hsf_fields.get(source_id)
            if field is None or "member_id" not in field.dims:
                continue
            itrend = compute_trend(field, time_dim="time")
            _save_itrend(itrend_output_files[it_key], itrend)

    print("\n" + "=" * 70)
    print("Processing AIMIP datasets")
    print("=" * 70)

    _, ua_aimip_ids = load_aimip_datasets("ua")
    _, va_aimip_ids = load_aimip_datasets("va")
    aimip_ids = sorted(set(ua_aimip_ids) & set(va_aimip_ids))
    print(f"Found {len(aimip_ids)} common AIMIP models: {aimip_ids}")

    for season in seasons:
        season_suffix = season.lower()
        print(f"\n--- AIMIP {season} ---")

        for source_id in aimip_ids:
            out_file = os.path.join(out_dir, f"vp_{source_id}_{season_suffix}_aimip_trend_clim_{yrstart}_{yrend}.nc")
            print(out_file)
            if os.path.exists(out_file):
                continue

            try:
                ua, va = _load_aimip_pair(source_id)
                if ua is None or va is None:
                    continue

                ua = _maybe_regrid_if_unstructured(ua, source_id=source_id)
                va = _maybe_regrid_if_unstructured(va, source_id=source_id)

                ua = extract_seasonal_data(ua, season=season).sel(time=slice(yrstart, yrend))
                va = extract_seasonal_data(va, season=season).sel(time=slice(yrstart, yrend))

                hsf = _compute_hsf_member_field(ua, va)
                hsf_mean = hsf.mean("member_id") if "member_id" in hsf.dims else hsf
                trend = compute_trend(hsf_mean, time_dim="time")
                clim = hsf_mean.mean("time")
                _save_trend_and_clim(out_file, trend, clim)
                print(f"  {source_id}: saved")

            except ValueError as exc:
                # Better error reporting for dimension issues
                if "Could not detect lat/lon dimensions" in str(exc):
                    print(f"  {source_id}: failed - {exc}")
                else:
                    print(f"  {source_id}: failed ({exc})")
            except Exception as exc:
                print(f"  {source_id}: failed ({exc})")

    print("\nDone: hsf trend/climatology processing complete.")


if __name__ == "__main__":
    main()
