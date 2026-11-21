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


TARGET_YEAR_START = 1981
TARGET_YEAR_END = 2020
TROPICAL_LAT_MIN = -20
TROPICAL_LAT_MAX = 20
CFMIP_BASE_PATH = os.environ.get('AIMIP_CFMIP_BASE_PATH', os.path.join(paths.CMIP6_DIR, ".esgf/CMIP6/CFMIP"))
ACE2_FIXED_AUTOREGRESSIVE_PATH = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/1980-01-01/autoregressive_predictions.nc")
# ACE2 fixed-CO2 (climatological-CO2) experiment: ua/va/ta on pressure levels.
ACE2_FIXED_PLEV_DIR = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs")
TEMPERATURE_LEVEL_PRODUCTS = {
    "ta300": 300,
    "ta850": 850,
}

# Keep AMIP ingestion lean before concatenation.
AMIP_TIME_CHUNK = 60


def domain_outputs_complete(ts_out_dir, var_name, source, seasons, hemis=("nh", "sh"), aimip=False):
    """True when every domain-timeseries file this (var, source) would write exists.

    Output filenames embed the *actual* year range, which is only known after the
    data is read, so match on any year range rather than the requested one. Used
    to skip loading an ensemble whose products are all already on disk.
    """
    marker = "aimip_" if aimip else ""
    for season in seasons:
        for hemi in hemis:
            pattern = os.path.join(
                ts_out_dir,
                f"{var_name}_{source}_{season.lower()}_{hemi}_{marker}domain_timeseries_*.nc",
            )
            if not glob.glob(pattern):
                return False

    if var_name == "ta":
        # ta additionally fans out to the tropical ta300/ta850 products.
        for product_name in TEMPERATURE_LEVEL_PRODUCTS:
            for season in seasons:
                pattern = os.path.join(
                    ts_out_dir,
                    f"{product_name}_{source}_{season.lower()}_{marker}tropical_timeseries_*.nc",
                )
                if not glob.glob(pattern):
                    return False
    return True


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
    merged_attrs = dict(attrs or {})
    if "member_id" in ts_da.dims and "member_count" not in merged_attrs:
        merged_attrs["member_count"] = int(ts_da.sizes["member_id"])
        merged_attrs["memberwise_processing"] = True
    if merged_attrs:
        out["timeseries"].attrs.update(merged_attrs)
    out.to_netcdf(out_path)


def _extract_time_years(da):
    time = da["time"]
    try:
        return np.asarray(time.dt.year.values, dtype=int)
    except Exception:
        return np.asarray(time.values, dtype=int)


def _subset_to_available_years(da, target_start, target_end):
    years = _extract_time_years(da)
    valid_idx = np.where((years >= target_start) & (years <= target_end))[0]
    if valid_idx.size == 0:
        raise ValueError(f"No data available between {target_start} and {target_end}")

    subset = da.isel(time=valid_idx)
    actual_start = int(years[valid_idx].min())
    actual_end = int(years[valid_idx].max())
    return subset, actual_start, actual_end


def _make_unique(labels):
    counts = {}
    unique_labels = []
    for label in labels:
        count = counts.get(label, 0)
        if count == 0:
            unique_labels.append(label)
        else:
            unique_labels.append(f"{label}_part{count + 1}")
        counts[label] = count + 1
    return unique_labels


def _infer_member_ids_from_files(files):
    member_ids = []
    for file_path in files:
        stem = os.path.splitext(os.path.basename(file_path))[0]
        tokens = stem.split("_")

        member_id = None
        for token in tokens:
            if token.startswith("r") and "i" in token and "p" in token:
                member_id = token
                break

        if member_id is None and len(tokens) >= 5:
            member_id = tokens[4]

        if member_id is None:
            member_id = f"member_{len(member_ids) + 1}"

        member_ids.append(member_id)

    return _make_unique(member_ids)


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

    try:
        time_values = np.asarray(arr["time"].values)
        if time_values.size > 0 and not np.issubdtype(time_values.dtype, np.datetime64):
            normalized_time = np.asarray([np.datetime64(str(t)) for t in time_values])
            arr = arr.assign_coords(time=normalized_time)
    except Exception:
        pass

    if "time" not in arr.dims:
        # Some products expose time as an auxiliary coordinate; align it as a real dimension.
        for dim in arr.dims:
            if arr.sizes.get(dim, -1) == arr["time"].size:
                arr = arr.swap_dims({dim: "time"})
                break

    arr = arr.sortby("time")

    # Drop duplicate timestamps before any selection/concat operations.
    if "time" in arr.dims:
        _, unique_idx = np.unique(arr["time"].values, return_index=True)
        if len(unique_idx) < arr.sizes["time"]:
            arr = arr.isel(time=np.sort(unique_idx))

    if yrstart is not None or yrend is not None:
        start = None if yrstart is None else np.datetime64(f"{int(yrstart)}-01-01")
        end = None if yrend is None else np.datetime64(f"{int(yrend)}-12-31")
        arr = arr.sel(time=slice(start, end))

    return arr


def _reset_coords_keep_time(da):
    """Drop auxiliary coords while preserving the working time coordinate."""
    time_coord = da["time"] if "time" in da.coords else None
    out = da.reset_coords(drop=True)
    if "time" not in out.coords and time_coord is not None:
        out = out.assign_coords(time=time_coord)
    return out


def _subset_vertical_for_metrics(da, variable):
    """Reduce vertical payload to only levels needed by downstream domain metrics."""
    level_name = None
    for candidate in ["level", "plev", "lev"]:
        if candidate in da.coords or candidate in da.dims:
            level_name = candidate
            break
    if level_name is None:
        return da

    arr = da
    try:
        if float(arr[level_name].max()) > 2000.0:
            arr = arr.assign_coords({level_name: arr[level_name] / 100.0})
    except Exception:
        pass

    arr = arr.sortby(level_name)
    if variable == "ua":
        return arr.sel({level_name: slice(400.0, 600.0)})
    if variable == "ta":
        return arr.sel({level_name: slice(100.0, 900.0)})
    return arr


def _normalize_member_ids(da, start_member_id=1):
    if "member_id" in da.dims:
        n_members = da.sizes["member_id"]
        return da.assign_coords(member_id=np.arange(start_member_id, start_member_id + n_members)), n_members
    return da.expand_dims(member_id=[start_member_id]), 1


def _assign_member_labels(da, prefix):
    if "member_id" in da.dims:
        n_members = da.sizes["member_id"]
        labels = [f"{prefix}_{idx + 1}" for idx in range(n_members)]
        return da.assign_coords(member_id=labels)
    return da.expand_dims(member_id=[prefix])


def _ensure_memberwise_timeseries(input_da, output_da, context):
    """Fail loudly if a member ensemble is accidentally reduced to its mean."""
    if "member_id" not in input_da.dims:
        return output_da
    if "member_id" not in output_da.dims:
        raise ValueError(f"{context} collapsed member_id; expected per-member timeseries output")
    if output_da.sizes.get("member_id") != input_da.sizes.get("member_id"):
        raise ValueError(
            f"{context} changed member count from {input_da.sizes.get('member_id')} "
            f"to {output_da.sizes.get('member_id')}"
        )
    return output_da


def _compute_lat_band_difference(da, lat1, lat2):
    """Compute weighted difference between two latitude bands from zonal-mean data."""
    lat_name = _get_coord_name(da, ["latitude", "lat"])
    arr = da.sortby(lat_name)

    band1 = arr.sel({lat_name: slice(lat1[0], lat1[1])})
    band2 = arr.sel({lat_name: slice(lat2[0], lat2[1])})

    w1 = np.cos(np.deg2rad(band1[lat_name]))
    w2 = np.cos(np.deg2rad(band2[lat_name]))
    v1 = band1.weighted(w1).mean(lat_name)
    v2 = band2.weighted(w2).mean(lat_name)
    return v1 - v2


def load_ace2_fixed_temperature_components(path=ACE2_FIXED_AUTOREGRESSIVE_PATH):
    """Load ACE2 fixed-CO2 temperature components used by scorecard metrics."""
    if not os.path.exists(path):
        print(f"Warning: ACE2 fixed autoregressive file not found: {path}")
        return {}

    ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
    out = {}
    for var_name in ["air_temperature_1", "air_temperature_2", "TMP850"]:
        if var_name not in ds.data_vars:
            continue

        da = _prepare_monthly_data(ds[var_name], yrstart=TARGET_YEAR_START, yrend=TARGET_YEAR_END)
        da = da.resample(time="MS").mean(skipna=True)
        da = compute_zonal_mean(da)
        out[var_name] = da

    if not out:
        print("Warning: No ACE2 fixed temperature components found (air_temperature_1/2, TMP850)")
    return out


def _save_ace2_fixed_tropical_temperature_products(ts_out_dir, season, components, yrstart, yrend):
    """Save ta300/ta850 using requested ACE2 fixed variables."""
    season_suffix = season.lower()
    tropical_map = {
        "ta300": ("air_temperature_2", 300),
        "ta850": ("TMP850", 850),
    }

    for product_name, (component_name, pressure_level) in tropical_map.items():
        field = components.get(component_name)
        if field is None:
            print(f"  Warning: Missing ACE2 fixed component {component_name} for {product_name}")
            continue

        ts = _compute_lat_band_difference(field, (TROPICAL_LAT_MIN, TROPICAL_LAT_MAX), (0, 0))
        # Convert band-mean minus zero-width equator band back to a plain tropical weighted mean.
        # This keeps implementation simple and preserves dims/time behavior.
        ts = field.sel({ _get_coord_name(field, ['latitude', 'lat']): slice(TROPICAL_LAT_MIN, TROPICAL_LAT_MAX) })
        lat_name = _get_coord_name(ts, ["latitude", "lat"])
        weights = np.cos(np.deg2rad(ts[lat_name]))
        ts = ts.weighted(weights).mean(lat_name)
        ts.name = "timeseries"

        out_file = os.path.join(
            ts_out_dir,
            f"{product_name}_ace2_{season_suffix}_tropical_timeseries_{yrstart}_{yrend}.nc",
        )
        attrs = {
            "source": "ace2",
            "variable": product_name,
            "base_variable": component_name,
            "season": season,
            "domain": "tropical",
            "requested_year_start": TARGET_YEAR_START,
            "requested_year_end": TARGET_YEAR_END,
            "actual_year_start": yrstart,
            "actual_year_end": yrend,
            "lat_range": f"{TROPICAL_LAT_MIN}:{TROPICAL_LAT_MAX}",
            "pressure_level_hpa": pressure_level,
        }
        _save_timeseries(out_file, ts, attrs=attrs)


def _concat_members(members):
    # Keep coordinate handling permissive across mixed AMIP files while
    # preserving shared dimension coordinates used downstream.
    if not members:
        raise ValueError("Cannot concatenate empty member list")

    first = members[0]
    if isinstance(first, xr.Dataset):
        return xr.concat(
            members,
            dim="member_id",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            join="outer",
        )

    # For DataArray concat, `data_vars` is not a valid kwarg.
    return xr.concat(
        members,
        dim="member_id",
        coords="minimal",
        compat="override",
        join="outer",
    )


def load_amip_monthly(variable, var_aliases, dir='project/tas1/itbaxter/for-tiffany/amip/'):
    """Load AMIP monthly data, preferring 192x288 before lower-resolution grids."""
    allowed_member_keys = _discover_amip_piforcing_member_keys(variable)
    if not allowed_member_keys:
        print(f"Warning: No amip-piForcing member keys found for variable {variable}; shared-member AMIP load skipped")
        return None

    for resolution in ["180x360", "192x288", "121x240"]:
        members = []
        files = sorted(glob.glob(f'{dir}/{resolution}/{variable}/Amon/*.nc'))
        if not files:
            continue

        grouped_files = {}
        skipped_nonshared = 0
        skipped_unparsed = 0
        for path in files:
            metadata = _parse_amip_member_path(path)
            if metadata is None:
                skipped_unparsed += 1
                continue
            if metadata not in allowed_member_keys:
                skipped_nonshared += 1
                continue
            grouped_files.setdefault(metadata, []).append(path)

        if not grouped_files:
            print(
                f"No shared AMIP/{variable} members found in {resolution} "
                f"(skipped {skipped_nonshared} non-overlapping, {skipped_unparsed} unparsed files)"
            )
            continue

        for (model_id, variant), group_paths in sorted(grouped_files.items()):
            try:
                ds = xr.open_mfdataset(
                    group_paths,
                    combine='by_coords',
                    data_vars='minimal',
                    coords='minimal',
                    compat='override',
                    chunks={"time": AMIP_TIME_CHUNK},
                )
                var_name = detect_var_name(ds, var_aliases)
                if var_name is None:
                    print(f"  Warning: Could not detect {variable} in AMIP files for {model_id}_{variant}")
                    continue

                da = ds[var_name]
                da = _reset_coords_keep_time(da)
                if np.issubdtype(da.dtype, np.floating):
                    da = da.astype(np.float32)
                da = _prepare_monthly_data(da, yrstart=TARGET_YEAR_START, yrend=TARGET_YEAR_END)
                da = _subset_vertical_for_metrics(da, variable)
                da = _assign_member_labels(da, f"{model_id}_{variant}")
                members.append(da)
            except Exception as exc:
                print(f"  Warning: Could not load AMIP files for {model_id}_{variant}: {exc}")

        if members:
            print(
                f"Loaded AMIP {variable} from {resolution} with {len(grouped_files)} shared members "
                f"(skipped {skipped_nonshared} non-overlapping, {skipped_unparsed} unparsed files)"
            )
            return _concat_members(members).sortby('member_id')

    print(f"Warning: No shared AMIP files found for variable {variable}")
    return None


def _parse_cfmip_amip_piforcing_path(path, variable):
    parts = path.split(os.sep)
    try:
        cfmip_idx = parts.index('CFMIP')
    except ValueError:
        return None

    if len(parts) <= cfmip_idx + 8:
        return None

    model_id = parts[cfmip_idx + 2]
    experiment = parts[cfmip_idx + 3]
    variant = parts[cfmip_idx + 4]
    table_id = parts[cfmip_idx + 5]
    variable_id = parts[cfmip_idx + 6]
    grid = parts[cfmip_idx + 7]

    if experiment != 'amip-piForcing' or table_id != 'Amon' or variable_id != variable:
        return None

    return model_id, variant, grid


def _parse_amip_member_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    tokens = stem.split("_")

    variant = None
    for token in tokens:
        if token.startswith("r") and "i" in token and "p" in token:
            variant = token
            break

    if variant is None or "amip" not in tokens:
        return None

    experiment_idx = tokens.index("amip")
    if experiment_idx <= 0:
        return None

    model_id = tokens[experiment_idx - 1]
    if not model_id:
        return None

    return model_id, variant


def _discover_amip_piforcing_member_keys(variable, base_path=CFMIP_BASE_PATH):
    pattern = os.path.join(base_path, '*', '*', 'amip-piForcing', '*', 'Amon', variable, '*', '*', '*.nc')
    files = sorted(glob.glob(pattern))
    member_keys = set()

    for path in files:
        metadata = _parse_cfmip_amip_piforcing_path(path, variable)
        if metadata is None:
            continue
        model_id, variant, _grid = metadata
        member_keys.add((model_id, variant))

    return member_keys



# Simplified amip-piForcing loader: same as AMIP, but fixed path
def load_amip_piforcing_monthly(variable, var_aliases):
    """Load amip-piForcing monthly data from fixed 180x360 layout."""
    candidate_variables = [variable]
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
                da = _prepare_monthly_data(da, yrstart=TARGET_YEAR_START, yrend=TARGET_YEAR_END)
                if "member_id" in da.dims:
                    da = _normalize_member_ids(da)[0]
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


def _extract_ace2_full_member_id(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split(".")
    if len(parts) >= 2:
        return parts[1]
    return stem


def load_ace2_full_plev_monthly(variable, var_aliases, dir=os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs")):
    """Load ACE2 full-forcing upper-air monthly files as a member ensemble."""
    files = sorted(glob.glob(f'{dir}/{variable}/*.nc'))
    members = []

    for path in files:
        try:
            ds = xr.open_dataset(path, engine="netcdf4", chunks={"time": 120})
            var_name = detect_var_name(ds, var_aliases)
            if var_name is None:
                print(f"  Warning: Could not detect requested variable in {path}")
                continue

            member_id = _extract_ace2_full_member_id(path)
            da = _prepare_monthly_data(ds[var_name])
            da = compute_zonal_mean(da)
            members.append(da.expand_dims(member_id=[member_id]))
        except Exception as exc:
            print(f"  Warning: Could not load ACE2 full-forcing file {path}: {exc}")

    if not members:
        return None

    return xr.concat(members, dim="member_id").sortby("member_id")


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
    lev_name = _get_coord_name(da, ["level", "plev", "lev"])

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


def compute_tropical_level_timeseries(da, pressure_level, lat_range=(TROPICAL_LAT_MIN, TROPICAL_LAT_MAX)):
    lat_name = _get_coord_name(da, ["latitude", "lat"])
    lev_name = _get_coord_name(da, ["level", "plev", "lev"])

    arr = compute_zonal_mean(da)
    arr = arr.sortby(lat_name)
    lev = arr[lev_name]
    if float(lev.max()) > 2000:
        arr = arr.assign_coords({lev_name: lev / 100.0})
    arr = arr.sortby(lev_name)

    tropical = arr.sel({lat_name: slice(lat_range[0], lat_range[1])})
    level_slice = tropical.sel({lev_name: pressure_level}, method="nearest")
    weights = np.cos(np.deg2rad(level_slice[lat_name]))
    return level_slice.weighted(weights).mean(lat_name)


def _save_tropical_temperature_products(ts_out_dir, source, season, ta_window, yrstart, yrend, aimip=False, member_count=None):
    season_suffix = season.lower()
    for product_name, pressure_level in TEMPERATURE_LEVEL_PRODUCTS.items():
        ts = compute_tropical_level_timeseries(ta_window, pressure_level)
        ts = _ensure_memberwise_timeseries(ta_window, ts, f"{source} {season} {product_name} tropical")
        ts.name = "timeseries"

        effective_member_count = member_count
        if "member_id" in ts.dims:
            effective_member_count = int(ts.sizes["member_id"])

        if aimip:
            out_file = os.path.join(
                ts_out_dir,
                f"{product_name}_{source}_{season_suffix}_aimip_tropical_timeseries_{yrstart}_{yrend}.nc",
            )
            attrs = {
                "source": source,
                "variable": product_name,
                "base_variable": "ta",
                "season": season,
                "domain": "tropical",
                "dataset_family": "AIMIP",
                "requested_year_start": TARGET_YEAR_START,
                "requested_year_end": TARGET_YEAR_END,
                "actual_year_start": yrstart,
                "actual_year_end": yrend,
                "member_count": int(effective_member_count) if effective_member_count is not None else 0,
                "lat_range": f"{TROPICAL_LAT_MIN}:{TROPICAL_LAT_MAX}",
                "pressure_level_hpa": pressure_level,
            }
        else:
            out_file = os.path.join(
                ts_out_dir,
                f"{product_name}_{source}_{season_suffix}_tropical_timeseries_{yrstart}_{yrend}.nc",
            )
            attrs = {
                "source": source,
                "variable": product_name,
                "base_variable": "ta",
                "season": season,
                "domain": "tropical",
                "requested_year_start": TARGET_YEAR_START,
                "requested_year_end": TARGET_YEAR_END,
                "actual_year_start": yrstart,
                "actual_year_end": yrend,
                "member_count": int(effective_member_count) if effective_member_count is not None else 0,
                "lat_range": f"{TROPICAL_LAT_MIN}:{TROPICAL_LAT_MAX}",
                "pressure_level_hpa": pressure_level,
            }

        _save_timeseries(out_file, ts, attrs=attrs)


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
    if not files:
        return None
    try:
        ds = xr.open_mfdataset(
            files,
            combine='nested',
            concat_dim='member_id',
            data_vars='minimal',
            coords='minimal',
            compat='override',
            chunks={"time": 120},
        )
        member_ids = _infer_member_ids_from_files(files)
        if ds.sizes.get("member_id") == len(member_ids):
            ds = ds.assign_coords({'member_id': member_ids})
        else:
            ds = ds.assign_coords({'member_id': np.arange(ds.sizes.get("member_id", 0))})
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
    os.makedirs(ts_out_dir, exist_ok=True)

    target_yrstart = TARGET_YEAR_START
    target_yrend = TARGET_YEAR_END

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

    # Every ensemble below costs minutes of I/O to read, so only read the ones
    # that still have products to write. Sources whose domain timeseries are all
    # on disk stay None and are reported as missing-but-skipped in the loop.
    def _load_if_needed(source, var_name, loader, *args, **kwargs):
        if domain_outputs_complete(ts_out_dir, var_name, source, seasons):
            print(f"  Skip {source} {var_name}: domain timeseries already exist (not loaded)")
            return None
        print(f"  Loading {source} {var_name}...")
        return loader(*args, **kwargs)

    print("Loading raw upper-air ensembles (only what is still outstanding)...")
    ua_ace2_37 = _load_if_needed('ace2_37', 'ua', load_ace2_full_plev_monthly, 'ua', var_aliases['ua'])
    ta_ace2_37 = _load_if_needed('ace2_37', 'ta', load_ace2_full_plev_monthly, 'ta', var_aliases['ta'])
    ua_ace2_fixed = _load_if_needed('ace2_fixed', 'ua', load_ace2_full_plev_monthly,
                                    'ua', var_aliases['ua'], dir=ACE2_FIXED_PLEV_DIR)
    ta_ace2_fixed = _load_if_needed('ace2_fixed', 'ta', load_ace2_full_plev_monthly,
                                    'ta', var_aliases['ta'], dir=ACE2_FIXED_PLEV_DIR)
    ua_amip_monthly = _load_if_needed('amip', 'ua', load_amip_monthly, 'ua', var_aliases['ua'])
    ta_amip_monthly = _load_if_needed('amip', 'ta', load_amip_monthly, 'ta', var_aliases['ta'])
    ua_amip_piforcing_monthly = _load_if_needed('amip-piforcing', 'ua', load_amip_piforcing_monthly,
                                                'ua', var_aliases['ua'])
    ta_amip_piforcing_monthly = _load_if_needed('amip-piforcing', 'ta', load_amip_piforcing_monthly,
                                                'ta', var_aliases['ta'])

    for season in seasons:
        print("\n" + "="*70)
        print(f"Processing {season} season domain time series...")
        print("="*70)

        if season == 'DJF':
            print("Loading data...")
            ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5.nc"), engine="netcdf4", chunks={"time": 120})["u"]
            ua_amip = ua_amip_monthly
            ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2.nc"), engine="netcdf4", chunks={"time": 120})["U"]
            ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"]

            ta_era5 = xr.open_dataset(os.path.join(data_dir, "ta_era5_djf.nc"), engine="netcdf4", chunks={"time": 120})["t"]
            ta_amip = ta_amip_monthly
            ta_ace2 = xr.open_dataset(os.path.join(data_dir, "ta_ace2.nc"), engine="netcdf4", chunks={"time": 120})["T"]
            ta_ngcm = xr.open_dataset(os.path.join(data_dir, "ta_ngcm.nc"), engine="netcdf4", chunks={"time": 120})["temperature"]
        elif season == 'JJA':
            print("Loading data...")
            ua_era5 = xr.open_dataset(os.path.join(data_dir, "ua_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["u"]
            ua_amip = ua_amip_monthly
            ua_ace2 = xr.open_dataset(os.path.join(data_dir, "ua_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["U"]
            ua_ngcm = xr.open_dataset(os.path.join(data_dir, "ua_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["u_component_of_wind"]

            ta_era5 = xr.open_dataset(os.path.join(data_dir, "ta_era5_jja.nc"), engine="netcdf4", chunks={"time": 120})["t"]
            ta_amip = ta_amip_monthly
            ta_ace2 = xr.open_dataset(os.path.join(data_dir, "ta_ace2_jja.nc"), engine="netcdf4", chunks={"time": 120})["T"]
            ta_ngcm = xr.open_dataset(os.path.join(data_dir, "ta_ngcm_jja.nc"), engine="netcdf4", chunks={"time": 120})["temperature"]
        else:
            raise ValueError(f"Season {season} not supported")

        data_by_source = {
            "era5": {"ua": ua_era5, "ta": ta_era5},
            "amip": {"ua": ua_amip, "ta": ta_amip},
            "amip-piforcing": {"ua": ua_amip_piforcing_monthly, "ta": ta_amip_piforcing_monthly},
            "ace2": {"ua": ua_ace2, "ta": ta_ace2},
            "ace2_37": {"ua": ua_ace2_37, "ta": ta_ace2_37},
            "ace2_fixed": {"ua": ua_ace2_fixed, "ta": ta_ace2_fixed},
            "ngcm": {"ua": ua_ngcm, "ta": ta_ngcm},
        }

        season_suffix = season.lower()

        print(f"Computing {season} NH/SH domain time series for ERA5/AMIP/AMIP-piForcing/ACE2/ACE2_37/ACE2_fixed/NGCM...")
        for source, var_map in data_by_source.items():
            for var_name in ["ua", "ta"]:
                da = var_map[var_name]

                if da is None:
                    if domain_outputs_complete(ts_out_dir, var_name, source, seasons):
                        print(f"  Skip {source} {var_name}: outputs already exist")
                    else:
                        print(f"  Warning: missing {var_name} data for {source}, skipping")
                    continue
                try:
                    da_seasonal = extract_seasonal_data(da, season=season)
                except Exception:
                    da_seasonal = da

                try:
                    da_window, actual_yrstart, actual_yrend = _subset_to_available_years(
                        da_seasonal,
                        target_yrstart,
                        target_yrend,
                    )
                except ValueError:
                    print(
                        f"  Warning: no {var_name} data for {source} in {season} between "
                        f"{target_yrstart}-{target_yrend}"
                    )
                    continue

                for hemi in ["NH", "SH"]:
                    lat1, lat2, lev_range = domain_configs[hemi][var_name]
                    ts = compute_domain_timeseries(da_window, lat1, lat2, lev_range)
                    ts = _ensure_memberwise_timeseries(da_window, ts, f"{source} {season} {var_name} {hemi} domain")
                    ts.name = "timeseries"

                    out_file = os.path.join(
                        ts_out_dir,
                        f"{var_name}_{source}_{season_suffix}_{hemi.lower()}_domain_timeseries_{actual_yrstart}_{actual_yrend}.nc",
                    )
                    attrs = {
                        "source": source,
                        "variable": var_name,
                        "season": season,
                        "hemisphere_domain": hemi,
                        "requested_year_start": target_yrstart,
                        "requested_year_end": target_yrend,
                        "actual_year_start": actual_yrstart,
                        "actual_year_end": actual_yrend,
                            "member_count": int(ts.sizes["member_id"]) if "member_id" in ts.dims else 0,
                        "lat1": f"{lat1[0]}:{lat1[1]}",
                        "lat2": f"{lat2[0]}:{lat2[1]}",
                        "lev_range_hpa": f"{lev_range[0]}:{lev_range[1]}",
                    }
                    _save_timeseries(out_file, ts, attrs=attrs)

                if var_name == "ta":
                    _save_tropical_temperature_products(
                        ts_out_dir=ts_out_dir,
                        source=source,
                        season=season,
                        ta_window=da_window,
                        yrstart=actual_yrstart,
                        yrend=actual_yrend,
                        aimip=False,
                    )

        print("\n" + "="*70)
        print(f"Processing AIMIP {season} season domain time series...")
        print("="*70)

        _, ua_aimip_ids = load_aimip_datasets('ua')
        _, ta_aimip_ids = load_aimip_datasets('ta')
        common_aimip_ids = sorted(set(ua_aimip_ids) & set(ta_aimip_ids))
        print(f"Found {len(common_aimip_ids)} common AIMIP models: {common_aimip_ids}")

        for source_id in common_aimip_ids:
            # Same reasoning as the baselines: check before opening the files.
            if all(
                domain_outputs_complete(ts_out_dir, var_name, source_id, [season], aimip=True)
                for var_name in ('ua', 'ta')
            ):
                print(f"\nSkip AIMIP model {source_id} ({season}): outputs already exist")
                continue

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
                    ta_window_tropical, ta_yrstart_tropical, ta_yrend_tropical = _subset_to_available_years(
                        ta_seasonal,
                        target_yrstart,
                        target_yrend,
                    )
                    _save_tropical_temperature_products(
                        ts_out_dir=ts_out_dir,
                        source=source_id,
                        season=season,
                        ta_window=ta_window_tropical,
                        yrstart=ta_yrstart_tropical,
                        yrend=ta_yrend_tropical,
                        aimip=True,
                        member_count=int(ds_ta.sizes.get("member_id", 0)),
                    )
                except ValueError:
                    print(
                        f"  Warning: no ta data for tropical products for {source_id} in {season} between "
                        f"{target_yrstart}-{target_yrend}"
                    )

                for hemi in ["NH", "SH"]:
                    for var_name, da in [('ua', ua_seasonal), ('ta', ta_seasonal)]:
                        try:
                            da_window, actual_yrstart, actual_yrend = _subset_to_available_years(
                                da,
                                target_yrstart,
                                target_yrend,
                            )
                        except ValueError:
                            print(
                                f"  Warning: no {var_name} data for {source_id} in {season} between "
                                f"{target_yrstart}-{target_yrend}"
                            )
                            continue

                        lat1, lat2, lev_range = domain_configs[hemi][var_name]
                        ts = compute_domain_timeseries(da_window, lat1, lat2, lev_range)
                        ts = _ensure_memberwise_timeseries(da_window, ts, f"{source_id} {season} {var_name} {hemi} AIMIP domain")
                        ts.name = "timeseries"

                        out_file = os.path.join(
                            ts_out_dir,
                            f"{var_name}_{source_id}_{season_suffix}_{hemi.lower()}_aimip_domain_timeseries_{actual_yrstart}_{actual_yrend}.nc",
                        )
                        attrs = {
                            "source": source_id,
                            "variable": var_name,
                            "season": season,
                            "hemisphere_domain": hemi,
                            "dataset_family": "AIMIP",
                            "requested_year_start": target_yrstart,
                            "requested_year_end": target_yrend,
                            "actual_year_start": actual_yrstart,
                            "actual_year_end": actual_yrend,
                            "member_count": int(ts.sizes["member_id"]) if "member_id" in ts.dims else 0,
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
