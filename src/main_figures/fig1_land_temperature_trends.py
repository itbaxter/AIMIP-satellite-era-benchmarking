# %%
#!/usr/bin/env python
"""
Figure 4: Land-sea warming contrast metrics (tas).
Main-figure style with timeseries and trend boxplots.
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import os
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
# import seaborn as sns

import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.5
mpl.rcParams['hatch.color'] = 'gray'
# mpl.rcParams['font.family'] = 'sans-serif'
# mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.size'] = 9

# Global font scale to match updated figure sizing.
FONT_SCALE = 1.15

def fs(size):
    return size * FONT_SCALE

try:
    import easygems.remap as egr
    REMAP_AVAILABLE = True
except ImportError:
    REMAP_AVAILABLE = False

try:
    import healpix as hp
    import easygems.remap as egr
    import easygems.healpix as egh
    HEALPIX_AVAILABLE = True
except ImportError:
    HEALPIX_AVAILABLE = False
    print("Warning: healpix/easygems not available, cBottle remapping will be skipped")

BASE_DIR = paths.AIMIP_V01_DIR
PARENT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PARENT_DIR, "data", "surface_trends")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

VAR = "tas"
SEASON = "annual"
START_YEAR = 1981
END_YEAR = 2020

START_YEAR2 = 1981
END_YEAR2 = 2021
N_YEARS = END_YEAR - START_YEAR + 1
# 2026-10-11: panel trends are fitted over 1981-2014 (compute_trends_from_timeseries) and labelled K/34 yr;
# END_YEAR = 2020 only names the input files, so the slope must be scaled by the fitted 34 years, not N_YEARS = 40.
TREND_START, TREND_END = 1981, 2014
TREND_NYEARS = TREND_END - TREND_START + 1

colors = [
    "#0072B2",  # strong blue
    "#56B4E9",  # sky blue
    "#332288",  # indigo
    "#A37AEA",  # light blue (still visible, not yellowish)
    "#E69F00",  # orange
    "#D55E00",  # vermillion
    "#CC6677",  # muted red
    "#882255",  # wine
    "#AA4499",  # deep magenta
    "#CC79A7",  # pink-magenta
    "#994455",  # dusty rose
    "#661100",  # dark brown-red
    "#AA7744",  # warm brown-orange
]

colors = [
    "#1F77B4",
    "#AEC7E8",
    "#FF7F0E",
    "#FFBB78",
    "#2CA02C",
    "#98DF8A",
    "#D62728",
    "#FF9896",
    "#9467BD",
    "#C5B0D5",
    "#8C564B",
    "#C49C94",
    "#E377C2",
    "#F7B6D2",
    "#7F7F7F",
    "#C7C7C7",
    "#BCBD22",
    "#DBDB8D",
    "#17BECF",
    "#9EDAE5",
    ]

colors = [
    "#B80058", 
    "#FF5CAA",
    "#EBAC23",
    "#B24502",
    "#008CF9",
    "#5954D6",
    "#00C6F8",
    "#00A76C",
    "#65FFC8",
    "#FEAE7C",
    "#EDC1F5",
    "#D163E6",
    "#00BBAD",
    "#878500",
    "#006E00",
    "#FF9287",
    "#F6DA9C",
    "#4BFF4B",
    "#6EFFF4",
    "#8ACCFF",
    "#FFC8C3",
    "#BDBBEF",
    "#BDF2FF",
    "#FFFC43",
    "#AAAAAA",
    ]

# colors = mpl.colormaps['colorblind'].resample(20).colors #.resampled(14).colors
# colors = sns.color_palette("hls", 20)

# 2026-10-09: colours follow Fig. 6 (figS6_va250_trend_maps._VIOLIN_COLORS) for every dataset
# except DLESyM (not in Fig. 6): amip silver -> lightgray, ace2 (fixed CO2) silver -> #5954D6,
# MD-1p5 #FEAE7C -> tab:orange; the others were already identical.
MODEL_COLORS2 = {
    "era5": "k",
    "amip": 'lightgray',
    "amip_piForcing": colors[1],
    "NeuralGCM": colors[2],
    "NeuralGCM-HRD": colors[3],
    "ace2_37": colors[4],
    "ace2": "#5954D6",
    "ACE2-1-ERA5": colors[6],
    #"ACE2-ERA5": colors[7],
    "MD-1p5": "tab:orange",
    "ArchesWeather": colors[10],
    "ArchesWeatherGen": colors[11],
    "cBottle-1-3": colors[12],
    "DLESyM": colors[13],
}
# 2026-11-04: colour-blind-safe palette, one colour per model in every figure (aimip_palette.py)
import sys as _sys
import aimip_palette  # noqa: E402
import matplotlib as _mpl  # noqa: E402
aimip_palette.recolor(MODEL_COLORS2, "fig1")
_mpl.rcParams["legend.handlelength"] = aimip_palette.LEGEND_HANDLELENGTH

def _get_name(da, candidates):
    for c in candidates:
        if c in da.coords or c in da.dims:
            return c
    for d in da.dims:
        for c in candidates:
            if c in d.lower():
                return d
    raise ValueError(f"Could not find coordinate among {candidates}")


def _find_coord_like(ds, names):
    for name in names:
        if name in ds.coords:
            return ds[name]
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None

def _remap_healpix_to_latlon(ds, var_name=None):
    """Remap healpix data to regular lat/lon grid, handling time and member_id dimensions."""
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
            # No time or member dimensions
            remapped = egr.apply_weights(data, **weights)
            remapped_2d = np.asarray(remapped).reshape(lat_grid.shape)
            remapped_da = xr.DataArray(
                remapped_2d,
                coords={'lat': target_lat, 'lon': target_lon},
                dims=['lat', 'lon']
            )
        
        # Create new dataset
        new_ds = xr.Dataset({var_name: remapped_da})
        
        # Handle p variable if present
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

def _has_coord_or_dim(da, candidates):
    for c in candidates:
        if c in da.coords or c in da.dims:
            return True
    for d in da.dims:
        for c in candidates:
            if c in d.lower():
                return True
    return False


def _to_yearly(da):
    return da.groupby("time.year").mean("time").rename({"year": "time"})


def _linear_slope(y, x):
    if np.all(~np.isfinite(y)):
        return np.nan
    p = np.polyfit(x[np.isfinite(y)], y[np.isfinite(y)], 1)
    return p[0] * TREND_NYEARS


def _ar1_p(y, x):
    """Two-sided p of the OLS trend with an AR(1) n_eff from the detrended residuals
    (ClimTrendBench/main/trend_sig_ar1.py; 2026-10-09, filled/open markers)."""
    import sys as _sys
    _main = _os.path.join(_SRC_DIR, "common")
    if _main not in _sys.path:
        _sys.path.insert(0, _main)
    from trend_sig_ar1 import ar1_trend_test
    return ar1_trend_test(y, x)[1]


def _bootstrap_trend_1d(y, x, n_boot=1000, seed=42):
    """Bootstrap CI for 1D trend (returns low/high percentiles and samples)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = np.full(n_boot, np.nan, dtype=float)
    for b in range(n_boot):
        xb = x[idx[b]]
        yb = y[idx[b]]
        samples[b] = _linear_slope(yb, xb)
    lo, hi = np.nanpercentile(samples, [5, 95])
    return lo, hi, samples


def _build_land_mask_default(lat, lon):
    try:
        import regionmask
        mask = regionmask.defined_regions.natural_earth_v5_0_0.land_110.mask(lon, lat)
        return mask.notnull()
    except Exception:
        lon2d, lat2d = xr.broadcast(lon, lat)
        return (lon2d < 0).transpose("lat", "lon")


def _build_land_ocean_masks_placeholder(lat, lon):
    """Placeholder hook for custom land/ocean masks.

    Return `(land_mask, ocean_mask)` as boolean DataArrays on `(lat, lon)`,
    or return `(None, None)` to use the default fallback mask.
    """
    return None, None


def _regrid_to_180x360(da):
    lat_name = _get_name(da, ["lat", "latitude"])
    lon_name = _get_name(da, ["lon", "longitude"])

    arr = da.sortby(lat_name)
    if arr[lon_name].max() > 180:
        arr = arr.assign_coords({lon_name: (((arr[lon_name] + 180) % 360) - 180)}).sortby(lon_name)

    lon_vals = np.asarray(arr[lon_name].values, dtype=float)
    _, unique_idx = np.unique(np.round(lon_vals, 10), return_index=True)
    if unique_idx.size != lon_vals.size:
        arr = arr.isel({lon_name: np.sort(unique_idx)})

    target_lat = xr.DataArray(np.linspace(-89.5, 89.5, 180), dims=("lat",), name="lat")
    target_lon = xr.DataArray(np.linspace(-179.5, 179.5, 360), dims=("lon",), name="lon")

    regridded = arr.interp({lat_name: target_lat, lon_name: target_lon}, method="linear")
    rename_map = {}
    if lat_name != "lat":
        rename_map[lat_name] = "lat"
    if lon_name != "lon":
        rename_map[lon_name] = "lon"
    if rename_map:
        regridded = regridded.rename(rename_map)
    return regridded


def _remap_unstructured_to_latlon(field, ds):
    if not REMAP_AVAILABLE:
        return None

    src_lon = _find_coord_like(ds, ["longitude", "lon", "clon"])
    src_lat = _find_coord_like(ds, ["latitude", "lat", "clat"])
    if src_lon is None or src_lat is None:
        return None

    spatial_dims = [d for d in field.dims if d not in ["member_id", "time", "lat", "latitude", "lon", "longitude"]]
    if not spatial_dims:
        return field
    src_dim = spatial_dims[-1]

    target_lon = np.arange(-179.5, 180.0, 1.0)
    target_lat = np.arange(-89.5, 90.0, 1.0)
    lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)
    n_target = target_lat.size * target_lon.size

    pts_lon = np.asarray(src_lon.values if hasattr(src_lon, "values") else src_lon, dtype=float)
    pts_lat = np.asarray(src_lat.values if hasattr(src_lat, "values") else src_lat, dtype=float)

    weights = egr.compute_weights_delaunay(
        points=(pts_lon, pts_lat),
        xi=(lon_grid.ravel(), lat_grid.ravel())
    )

    ordered_dims = [d for d in field.dims if d != src_dim] + [src_dim]
    field_ord = field.transpose(*ordered_dims)
    remapped = egr.apply_weights(field_ord, **weights)

    remapped_np = np.asarray(remapped)
    new_shape = remapped_np.shape[:-1] + (target_lat.size, target_lon.size)
    remapped_np = remapped_np.reshape(new_shape)

    new_dims = [d for d in ordered_dims if d != src_dim] + ["lat", "lon"]
    new_coords = {d: field_ord[d] for d in ordered_dims if d != src_dim}
    new_coords["lat"] = target_lat
    new_coords["lon"] = target_lon
    return xr.DataArray(remapped_np, dims=new_dims, coords=new_coords)


def _area_mean(da, mask=None):
    lat_name = _get_name(da, ["lat", "latitude"])
    lon_name = _get_name(da, ["lon", "longitude"])

    arr = da
    if arr[lon_name].max() > 180:
        arr = arr.assign_coords({lon_name: (((arr[lon_name] + 180) % 360) - 180)}).sortby(lon_name)

    weights = np.cos(np.deg2rad(arr[lat_name]))
    if mask is not None:
        arr = arr.where(mask)
    return arr.weighted(weights).mean((lat_name, lon_name), skipna=True)


def _standard_sources():
    out = {}
    source_label = {
        "era5": "ERA5",
        # "amip": "AMIP",
        "amip_piForcing": "AMIP-piForcing",
        "ace2": "ACE2-ERA5",
        "ngcm": "NeuralGCM",
    }
    for src in ["era5", "amip_piForcing", "ace2", "ngcm"]:
        path = os.path.join(DATA_DIR, f"{VAR}_{src}_{SEASON}_trend_clim_{START_YEAR}_{END_YEAR}.nc")
        if os.path.exists(path):
            try:
                out[source_label[src]] = xr.open_dataset(path)
            except Exception as e:
                print(f"  Error loading {src}: {e}")
    return out

# 2026-10-11: AMIP and AMIP-piForcing read the labelled CMIP6 f1 rebuild
# (ClimTrendBench/main/compute_surface_amip_f1_members.py); the old integer-indexed files are unchanged.
F1_TIMESERIES = {
    'amip': f"{VAR}_amip_f1_{SEASON}_timeseries_1979_2014.nc",
    'amip_piForcing': f"{VAR}_amip_piForcing_f1_{SEASON}_timeseries_1979_2014.nc",
}

def _all_timeseries():
    out = {}
    datasets = ['era5', 'amip', 'amip_piForcing',  'NeuralGCM', 'NeuralGCM-HRD', 'ace2_37', 'ace2', 'ACE2-1-ERA5', 'MD-1p5', 'DLESyM',  'ArchesWeather', 'ArchesWeatherGen', 'cBottle-1-3']
    for dataset in datasets:
        file_path = os.path.join(DATA_DIR, f"{VAR}_{dataset}_{SEASON}_timeseries_{START_YEAR}_{END_YEAR}.nc")
        if dataset in F1_TIMESERIES:
            file_path = os.path.join(DATA_DIR, F1_TIMESERIES[dataset])
        if not os.path.exists(file_path):
            try:
                file_path = os.path.join(DATA_DIR, f"{VAR}_{dataset}_{SEASON}_aimip_timeseries_{START_YEAR}_{END_YEAR}.nc")
            except:
                print(f"  Warning: {file_path} not found, skipping...") 
                continue
        try:
            out[dataset] = xr.open_dataset(file_path)
        except Exception as e:
            print(f"  Error loading {dataset}: {e}")
    return out

def _aimip_sources():
    out = {}
    pattern = os.path.join(DATA_DIR, f"{VAR}_*_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc")
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)
        model = base.replace(f"{VAR}_", "").replace(
            f"_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc", ""
        )
        try:
            if 'cBottle' in model:
                out[model] = _remap_healpix_to_latlon(xr.open_dataset(path))
            else:
                out[model] = xr.open_dataset(path)

        except Exception as e:
            print(f"  Error loading {model}: {e}")
    
    return out


def _extract_annual_field(ds):
    years = np.arange(START_YEAR, END_YEAR + 1)

    if "predicted" in ds.data_vars:
        field = ds["predicted"]
        if "time" in field.dims:
            if field.sizes["time"] == years.size:
                field = field.assign_coords(time=years)
            else:
                field = field.isel(time=slice(0, years.size)).assign_coords(time=years[:field.sizes["time"]])
        else:
            raise ValueError("'predicted' found but no time dimension present")
        return field

    if "slope" in ds.data_vars and "intercept" in ds.data_vars:
        slope = ds["slope"]
        intercept = ds["intercept"]
        t = xr.DataArray(np.arange(years.size, dtype=float), dims=("time",), coords={"time": years})
        field = intercept + slope * t
    elif "slope" in ds.data_vars:
        slope = ds["slope"]
        t = xr.DataArray(np.arange(years.size, dtype=float), dims=("time",), coords={"time": years})
        field = slope * t

    else:
        raise ValueError("Dataset does not contain yearly fields ('predicted') or slope/intercept")

    has_latlon = _has_coord_or_dim(field, ["lat", "latitude"]) and _has_coord_or_dim(field, ["lon", "longitude"])
    if not has_latlon:
        remapped = _remap_unstructured_to_latlon(field, ds)
        if remapped is None:
            raise ValueError("Could not remap unstructured grid to lat/lon")
        field = remapped

    return field


def compute_metrics_for_dataset(ds):
    try:
        ann = _extract_annual_field(ds)
        ann = _regrid_to_180x360(ann)
    except Exception as e:
        print(f"  Error extracting annual field: {e}")
        return None
    lat = ann["lat"]
    lon = ann["lon"]

    land_mask, ocean_mask = _build_land_ocean_masks_placeholder(lat, lon)
    if land_mask is None or ocean_mask is None:
        land_mask = _build_land_mask_default(lat, lon)
        ocean_mask = ~land_mask

    land_ts = _area_mean(ann, land_mask)
    ocean_ts = _area_mean(ann, ocean_mask)
    contrast_ts = land_ts - ocean_ts

    years = np.asarray(land_ts["time"].values, dtype=float)

    if "member_id" in land_ts.dims:
        land_trends = []
        ocean_trends = []
        contrast_trends = []
        for m in land_ts["member_id"].values:
            l = np.asarray(land_ts.sel(member_id=m).values, dtype=float)
            o = np.asarray(ocean_ts.sel(member_id=m).values, dtype=float)
            c = np.asarray(contrast_ts.sel(member_id=m).values, dtype=float)
            land_trends.append(_linear_slope(l, years))
            ocean_trends.append(_linear_slope(o, years))
            contrast_trends.append(_linear_slope(c, years))
        land_trends = np.asarray(land_trends)
        ocean_trends = np.asarray(ocean_trends)
        contrast_trends = np.asarray(contrast_trends)
    else:
        land_trends = np.asarray([_linear_slope(np.asarray(land_ts.values, dtype=float), years)])
        ocean_trends = np.asarray([_linear_slope(np.asarray(ocean_ts.values, dtype=float), years)])
        contrast_trends = np.asarray([_linear_slope(np.asarray(contrast_ts.values, dtype=float), years)])

    return {
        "years": years,
        "land_ts": land_ts,
        "ocean_ts": ocean_ts,
        "contrast_ts": contrast_ts,
        "land_trends": land_trends,
        "ocean_trends": ocean_trends,
        "contrast_trends": contrast_trends,
    }


def compute_trends_from_timeseries(ts_ds, start_year=1981, end_year=2014):
    """Compute trends from timeseries dataset with global_mean, land_mean, ocean_mean."""
    try:
        ts_ds = ts_ds.sel(time=slice(start_year, end_year))
        years = np.asarray(ts_ds["time"].values, dtype=float)
        
        # Extract land and ocean means
        land_ts = ts_ds["land_mean"]
        ocean_ts = ts_ds["ocean_mean"]
        contrast_ts = land_ts - ocean_ts
        
        # Compute trends
        if "member_id" in land_ts.dims:
            land_trends = []
            ocean_trends = []
            contrast_trends = []
            land_p = []
            for m in land_ts["member_id"].values:
                l = np.asarray(land_ts.sel(member_id=m).values, dtype=float)
                o = np.asarray(ocean_ts.sel(member_id=m).values, dtype=float)
                c = np.asarray(contrast_ts.sel(member_id=m).values, dtype=float)
                land_trends.append(_linear_slope(l, years))
                land_p.append(_ar1_p(l, years))
                ocean_trends.append(_linear_slope(o, years))
                contrast_trends.append(_linear_slope(c, years))
            land_trends = np.asarray(land_trends)
            land_p = np.asarray(land_p)
            ocean_trends = np.asarray(ocean_trends)
            contrast_trends = np.asarray(contrast_trends)
        else:
            land_trends = np.asarray([_linear_slope(np.asarray(land_ts.values, dtype=float), years)])
            land_p = np.asarray([_ar1_p(np.asarray(land_ts.values, dtype=float), years)])
            ocean_trends = np.asarray([_linear_slope(np.asarray(ocean_ts.values, dtype=float), years)])
            contrast_trends = np.asarray([_linear_slope(np.asarray(contrast_ts.values, dtype=float), years)])
        
        return {
            "land_trends": land_trends,
            "ocean_trends": ocean_trends,
            "contrast_trends": contrast_trends,
            "land_trends_p": land_p,
        }
    except Exception as e:
        print(f"  Error computing trends from timeseries: {e}")
        return None


def _plot_box(ax, trend_dict, key, ylabel, panel_title, label_map):
    model_names, vals, colors = [], [], []
    sigs = []   # filled marker if the member trend has AR(1)-n_eff p<0.05 (2026-10-09)
    for name, d in trend_dict.items():
        if name == 'era5':
            continue
        else:
            arr = d[key]
            pk = d.get(key + "_p", np.zeros(arr.size))
            pk = pk[abs(arr) > 0.0001]
            arr = arr[abs(arr) > 0.0001]  # Filter out near-zero trends that may be artifacts
            pk = pk[np.isfinite(arr)]
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                continue
            print(name, np.mean(arr))
            print(f"  {name}: {int((pk < 0.05).sum())}/{pk.size} member trends p<0.05 (AR(1) n_eff)")
            sigs.append(pk < 0.05)
            model_names.append(name)
            vals.append(arr)
            colors.append(MODEL_COLORS2.get(name, "0.5"))

    if label_map is not None:
        display_labels = [label_map.get(name, name) for name in model_names]
    else:
        display_labels = model_names   

    # bp = ax.boxplot(vals, tick_labels=display_labels, patch_artist=True, widths=0.6,
    #                 showmeans=True, meanline=True,
    #                 meanprops=dict(color="darkblue", linestyle="--", linewidth=1.2),
    #                 whis=[0.05,0.95],
    #                 medianprops=dict(color="red", linewidth=1.3))

    # for b, c in zip(bp["boxes"], colors):
    #     b.set_facecolor(c)
    #     b.set_alpha(0.7)

    vp = ax.violinplot(vals, showmeans=True, widths=0.7, 
        showextrema=False, showmedians=False)

    for pc, c in zip(vp["bodies"], colors):
        pc.set_facecolor(c)
        pc.set_edgecolor("k")
        pc.set_linewidth(0.5)
        pc.set_alpha(0.4)
    vp["cmeans"].set_color("k")
    vp["cmeans"].set_linewidth(1.5)


    for i, (v, c, sg) in enumerate(zip(vals, colors, sigs)):
        x = np.random.normal(i + 1, 0.04, size=len(v))
        # grey edge on all members; fill = violin colour if the member trend is
        # significant (p<0.05, AR(1) n_eff), no fill otherwise (2026-10-09)
        if sg.any():
            ax.scatter(x[sg], v[sg], facecolor=mpl.colors.to_rgba(c, 0.85), edgecolor="0.4", linewidth=0.6, s=40)
        if (~sg).any():
            ax.scatter(x[~sg], v[~sg], facecolor="none", edgecolor="0.4", linewidth=0.6, s=40)
        # ax.scatter(i, np.mean(v), color=c, alpha=1.0, edgecolor="k", linewidth=0.7, s=65)
        lower_err = np.mean(v) - np.quantile(v, 0.05)
        upper_err = np.quantile(v, 0.95) - np.mean(v)
        yerr = np.array([[lower_err], [upper_err]])
        ax.errorbar(i + 1, np.mean(v), yerr=yerr, color='k', alpha=0.8, linewidth=1.0, capsize=5, capthick=1.5)


    if "era5" in trend_dict and np.isfinite(trend_dict["era5"][key]).any():
        era5_val = float(trend_dict["era5"][key][0])
        print('ERA5: ', era5_val)
        if key + "_p" in trend_dict["era5"]:
            print(f"  ERA5 {key} AR(1) n_eff p = {float(trend_dict['era5'][key + '_p'][0]):.4g}")
        ax.axhline(era5_val, color="k", linewidth=2.0, label="ERA5")

    ax.axhline(0, color="k", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_ylabel(ylabel)
    ax.set_title(panel_title, fontsize=11, weight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.tick_params(axis="x", rotation=0, labelsize=10)
    # ax.set_ylim(-0.25, 1.85)
    ax.set_xlim(0.5, len(display_labels) + 0.5)
    ax.set_xticks(np.arange(1, len(display_labels) + 1))
    ax.set_xticklabels(display_labels, rotation=0, fontsize=fs(8))
    plt.legend(fontsize=8, frameon=False, loc='lower left')

def main():
    results = {}

    data = {}
    data.update(_standard_sources())
    data.update(_aimip_sources())

    timeseries = {}
    timeseries.update(_all_timeseries())
    
    # Compute trends from timeseries data
    timeseries_trends = {}
    for name, ts_ds in timeseries.items():
        print(f"Computing trends from timeseries: {name}...")
        trends = compute_trends_from_timeseries(ts_ds)
        if trends is not None:
            timeseries_trends[name] = trends
        else:
            print(f"  Warning: Could not compute trends for {name}")

    preferred = ["ERA5", "ACE2_37", "ACE2", "ACE2-ERA5", "ACE2-1-ERA5", "MD-1p5", "DELSyM", "cBottle-1-3", "ArchesWeather", "ArchesWeatherGen", "NeuralGCM", "NeuralGCM-HRD"]
    ordered_names = [name for name in preferred if name in data] #+ [name for name in data if name not in preferred]

    for name in ordered_names:
        ds = data[name]
        print(f"Loading {name} {VAR} ({SEASON})...")
        try:
            results[name] = compute_metrics_for_dataset(ds)
        except Exception as e:
            print(f"  Skipping {name}: {e}")

    if len(results) < 1:
        raise ValueError("No valid datasets available for tas metrics")

    # Bootstrap uncertainty for ERA5 trends from timeseries data
    era5_boot = {}
    if "era5" in timeseries_trends:
        era5_ts = timeseries["era5"].sel(time=slice(1980,2014))
        years = np.asarray(era5_ts["time"].values, dtype=float)

        land_era5 = np.asarray(era5_ts["land_mean"].values, dtype=float)
        l_lo, l_hi, _ = _bootstrap_trend_1d(land_era5, years, n_boot=1000, seed=42)
        era5_boot["land_trend_lo"] = l_lo
        era5_boot["land_trend_hi"] = l_hi

        ocean_era5 = np.asarray(era5_ts["ocean_mean"].values, dtype=float)
        o_lo, o_hi, _ = _bootstrap_trend_1d(ocean_era5, years, n_boot=1000, seed=43)
        era5_boot["ocean_trend_lo"] = o_lo
        era5_boot["ocean_trend_hi"] = o_hi

        contrast_era5 = (era5_ts["land_mean"] - era5_ts["ocean_mean"]).values
        c_lo, c_hi, _ = _bootstrap_trend_1d(contrast_era5, years, n_boot=1000, seed=44)
        era5_boot["contrast_trend_lo"] = c_lo
        era5_boot["contrast_trend_hi"] = c_hi

    labels = {'era5': 'ERA5',
            'ace2': 'ACE2-\nERA5\n(fixed\nCO2)',
            'ace2_37': 'ACE2-\nERA5\n(full\nforcing)',
            'amip': 'AMIP',
            'amip_piForcing': 'AMIP-\npiForcing',
            'NeuralGCM': 'Neural\nGCM\n(AIMIP)',
            'NeuralGCM-HRD': 'Neural\nGCM-HRD',
            'ArchesWeather': 'Arches\nWeather\n-V2',
            'ArchesWeatherGen': 'Arches\nWeather\nGen-V2',
            'cBottle-1-3': 'cBottle-1-3',
            'DLESyM': 'DLESyM',
            'ACE2-ERA5': 'ACE2-\nERA5',
            "ACE2-1-ERA5": "ACE2-1-\nERA5\n(AIMIP)",
            'MD-1p5':'MD-1p5',
    }

    labels_ts = {'era5': 'ERA5',
            'ace2': 'ACE2-ERA5\n(fixed CO2)',
            'ace2_37': 'ACE2-ERA5\n(full forcing)',
            'amip': 'AMIP',
            'amip_piForcing': 'AMIP-piForcing',
            'NeuralGCM': 'NeuralGCM (AIMIP)',
            'NeuralGCM-HRD': 'NeuralGCM-HRD',
            'ArchesWeather': 'ArchesWeather-V2',
            'ArchesWeatherGen': 'ArchesWeatherGen-V2',
            'cBottle-1-3': 'cBottle-1-3',
            'DLESyM': 'DLESyM',
            'ACE2-ERA5': 'ACE2-ERA5',
            "ACE2-1-ERA5": "ACE2-1-ERA5\n(AIMIP)",
            'MD-1p5':'MD-1p5',
    }

    fig = plt.figure(figsize=(8, 10))
    gs = GridSpec(3, 2, figure=fig, left=0.08, right=0.97, bottom=0.06, top=0.95, wspace=0.25, hspace=0.30)

    ax1 = fig.add_subplot(gs[0, 0])
    for name, d in timeseries.items():
        if name in ['era5', 'amip', 'amip_piForcing']:
            if name == 'ace2_37' or name == 'ace2':
                d = d.sel(time=slice(1980,2021))
            elif name == 'DLESyM':
                d = d.sel(time=slice(1984,2024))
            elif name == 'amip_piForcing' or name == 'amip':
                d = d.sel(time=slice(1980,2014)).dropna("member_id").where(lambda x: abs(x) > 0, drop=True)
            else:
                d = d.sel(time=slice(1980,2024))
            years = d["time"]
            land = (d["land_mean"])
            land_clim = d["land_mean"].sel(time=slice(1980,1999)).mean('time')
            land = land - land_clim
            land = np.asarray(land.values, dtype=float)
            if name == "era5":
                ax1.plot(years, land, color="k", lw=2.2, zorder=10, label="ERA5")
            else:
                color = MODEL_COLORS2.get(name, "0.5")
                for i in range(land.shape[0]):
                    ax1.plot(years, land[i,:], color=color, lw=1.2, 
                             label = labels.get(name, name) if i == 0 else None,
                             alpha=0.9)
        else:
            continue

    ax1.axvline(2014, ls='--', c='k', lw=0.8)
    ax1.axhline(0, ls='--', c='k', lw=0.8)
    ax1.set_title("Physics-based Models", fontsize=11, weight="bold")
    ax1.set_ylabel("Land Temp anomaly (K)", fontsize=9)
    ax1.set_xlabel("Year",fontsize=9)
    ax1.grid(alpha=0.3, linestyle=":")
    ax1.legend(ncol=4, fontsize=8, handlelength=0.9,
               frameon=True, facecolor='white',
               framealpha=0.85,
               edgecolor='white', 
               )
    ax1.set_ylim(-1.2, 1.6)
    ax1.text(-0.13, 1.05, "a", transform=ax1.transAxes, fontsize=13, weight="bold")

    ax1 = fig.add_subplot(gs[0, 1])
    for name, d in timeseries.items():
        if name in ['era5', 'NeuralGCM', 'NeuralGCM-HRD']:
            if name == 'ace2_37' or name == 'ace2':
                d = d.sel(time=slice(1980,2021))
            elif name == 'DLESyM':
                d = d.sel(time=slice(1980,2024))
            elif name == 'amip_piForcing' or name == 'amip':
                d = d.sel(time=slice(1980,2014)).dropna("member_id").where(lambda x: abs(x) > 0, drop=True)
            else:
                d = d.sel(time=slice(1980,2024))
            years = d["time"]
            land = (d["land_mean"])
            land_clim = d["land_mean"].sel(time=slice(1980,1999)).mean('time')
            land = land - land_clim
            if name == "era5":
                ax1.plot(years, land, color="k", lw=2.2, zorder=10, label="ERA5")
            else:
                color = MODEL_COLORS2.get(name, "0.5")
                for i in range(d["member_id"].size):
                    ax1.plot(years, land.isel(member_id=i), color=color, lw=1.2, 
                             label = labels_ts.get(name, name) if i == 0 else None,
                            #  markersize=4, marker='o' if 'HRD' in name else 's', markevery=5,
                             ls = '--' if 'HRD' in name else '-',
                             alpha=0.9)
        else:
            continue

    ax1.axhline(0, ls='--', c='k', lw=0.8)
    ax1.axvline(2014, ls='--', c='k', lw=0.8)
    ax1.set_title("Hybrid Models", fontsize=11, weight="bold")
    ax1.set_ylabel("Land Temp anomaly (K)",fontsize=9)
    ax1.set_xlabel("Year",fontsize=9)
    ax1.grid(alpha=0.3, linestyle=":")
    ax1.legend(ncol=2, fontsize=8, handlelength=0.9,
               frameon=True, facecolor='white',
               framealpha=0.85,
               edgecolor='white',     
    )
    ax1.set_ylim(-1.2, 1.6)
    ax1.text(-0.13, 1.05, "b", transform=ax1.transAxes, fontsize=13, weight="bold")

    ax1 = fig.add_subplot(gs[1, 0])
    for name, d in timeseries.items():
        if name in ['era5', 'ace2', 'ace2_37', 'ACE2-1-ERA5']:
            if name == 'ace2_37' or name == 'ace2':
                d = d.sel(time=slice(1981,2021))
            elif name == 'DLESyM':
                d = d.sel(time=slice(1984,2024))
            elif name == 'amip_piForcing' or name == 'amip':
                d = d.sel(time=slice(1980,2014)).dropna("member_id").where(lambda x: abs(x) > 0, drop=True)
            else:
                d = d.sel(time=slice(1980,2024))
            years = d["time"]
            land = (d["land_mean"])
            land_clim = d["land_mean"].sel(time=slice(1981,1999)).mean('time')
            land = land - land_clim
            if name == "era5":
                ax1.plot(years, land, color="k", lw=2.2, zorder=10, label="ERA5")
            else:
                color = MODEL_COLORS2.get(name, "0.5")
                for i in range(d["member_id"].size):
                    ax1.plot(years, land.isel(member_id=i), color=color, 
                             lw=1.2, 
                             label = labels_ts.get(name, name) if i == 0 else None,
                             alpha=0.9)
        else:
            continue

    ax1.axhline(0, ls='--', c='k', lw=0.8)
    ax1.axvline(2014, ls='--', c='k', lw=0.8)
    ax1.set_title("ACE2-ERA5 (SFNO)", fontsize=11, weight="bold")
    ax1.set_ylabel("Land Temp anomaly (K)",fontsize=9)
    ax1.set_xlabel("Year",fontsize=9)
    ax1.grid(alpha=0.3, linestyle=":")
    ax1.legend(ncol=2, fontsize=8, handlelength=0.9, 
               frameon=True, facecolor='white',
               framealpha=0.85,
               edgecolor='white', 
               loc='lower left')
    ax1.set_ylim(-1.2, 1.6)
    ax1.text(-0.13, 1.05, "c", transform=ax1.transAxes, fontsize=13, weight="bold")

    ax1 = fig.add_subplot(gs[1, 1])
    for name, d in timeseries.items():
        if name in ['era5', 'ArchesWeather', 'ArchesWeatherGen', 'cBottle-1-3', 'DLESyM', 'MD-1p5']:
            # cBottle-1-3 (training-period overfitting) and the ArchesWeather jumps are drawn above the other models, ERA5 on top;
            # MD-1p5 and DLESyM sit behind, thinner and fainter.
            zorder_lib = {
                'ArchesWeather': 11,
                'ArchesWeatherGen': 12,
                'cBottle-1-3': 13,
                'DLESyM': 6,
                'MD-1p5': 5,
                'era5': 14,
                }
            back = name in ('DLESyM', 'MD-1p5')
            if name == 'ace2_37' or name == 'ace2':
                d = d.sel(time=slice(1980,2021))
            elif name == 'DLESyM':
                d = d.sel(time=slice(1984,2024))
            elif name == 'amip_piForcing' or name == 'amip':
                d = d.sel(time=slice(1980,2014)).dropna("member_id").where(lambda x: abs(x) > 0, drop=True)
            else:
                d = d.sel(time=slice(1980,2024))
            years = d["time"]
            land = (d["land_mean"])
            land_clim = d["land_mean"].sel(time=slice(1980,1999)).mean('time')
            land = land - land_clim
            if name == "era5":
                ax1.plot(years, land, color="k", lw=2.2, zorder=14, label="ERA5")
            else:
                color = MODEL_COLORS2.get(name, "0.5")
                for i in range(d["member_id"].size):
                    ax1.plot(years, land.isel(member_id=i), color=color, 
                             lw=0.8 if back else 1.2, 
                             zorder = zorder_lib.get(name, 5),
                             label = labels_ts.get(name, name) if i == 0 else None,
                             alpha=0.45 if back else 0.95)
        else:
            continue

    ax1.axhline(0, ls='--', c='k', lw=0.8)
    ax1.axvline(2014, ls='--', c='k', lw=0.8)
    ax1.set_title("AIMIP data-driven Models", fontsize=11, weight="bold")
    ax1.set_ylabel("Land Temp anomaly (K)",fontsize=9)
    ax1.set_xlabel("Year",fontsize=9)
    ax1.set_ylim(-1.2, 1.6)
    ax1.grid(alpha=0.3, linestyle=":")
    # handles, panel_labels = ax1.get_legend_handles_labels()
    # leg1 = ax1.legend(handles[:3], panel_labels[:3], ncol=2, fontsize=7, frameon=False, loc="upper left")
    # ax1.add_artist(leg1)
    # ax1.legend(handles[3:], panel_labels[3:], ncol=2, fontsize=7, frameon=False, loc="lower right")
    h, l = ax1.get_legend_handles_labels()
    # Two legends: ERA5 and cBottle-1-3 in the empty upper left, the other four in the
    # empty lower right, both above the lines.
    top = ['ERA5', labels_ts.get('cBottle-1-3', 'cBottle-1-3')]
    rest = [labels_ts.get(k, k) for k in ('ArchesWeather', 'ArchesWeatherGen', 'MD-1p5', 'DLESyM')]
    kw = dict(fontsize=8, frameon=True, facecolor='white', framealpha=0.85, edgecolor='white', handlelength=0.9)
    leg_top = ax1.legend([h[l.index(x)] for x in top if x in l], [x for x in top if x in l], ncol=1, loc='upper left', **kw)
    leg_top.set_zorder(20)
    ax1.add_artist(leg_top)
    leg_d = ax1.legend([h[l.index(x)] for x in rest if x in l], [x for x in rest if x in l], ncol=2, loc='lower right', **kw)
    leg_d.set_zorder(20)
    ax1.text(-0.13, 1.05, "d", transform=ax1.transAxes, fontsize=13, weight="bold")

    ax3 = fig.add_subplot(gs[2, :])
    _plot_box(ax3, timeseries_trends, "land_trends", f"Land 2m Temp trend (K/34 yr)", "Land temperature trends (1981-2014)", label_map=labels)
    # if "land_trend_lo" in era5_boot and "land_trend_hi" in era5_boot:
    #     ax3.axhspan(era5_boot["land_trend_lo"], era5_boot["land_trend_hi"], color="k", alpha=0.12, zorder=0)
    ax3.text(-0.05, 1.05, "e", transform=ax3.transAxes, fontsize=13, weight="bold")
    ax3.set_ylim(-0.5, 2.8)

    ax3.annotate('Physics-based\nmodels', xy=(1.5, 2.0), xytext=(1.5, 2.2),
                 xycoords='data', textcoords='data', fontsize=fs(8), 
             arrowprops=dict(arrowstyle='-[, widthB=4, lengthB=0.7', lw=1.5, color='k'), ha='center')

    ax3.annotate('Hybrid models', xy=(3.5, 1.7), xytext=(3.5, 1.9),
                 xycoords='data', textcoords='data', fontsize=fs(8),
             arrowprops=dict(arrowstyle='-[, widthB=4, lengthB=0.7', lw=1.5, color='k'), ha='center')

    ax3.annotate('Neural Operator (SFNO)', xy=(6.5, 2.1), xytext=(6.5, 2.3),
                 xycoords='data', textcoords='data', fontsize=fs(8),
             arrowprops=dict(arrowstyle='-[, widthB=9, lengthB=0.7', lw=1.5, color='k'), ha='center')
    
    ax3.annotate('VAE +\nDiffusion', xy=(8, 1.5), xytext=(8, 1.7),
                 xycoords='data', textcoords='data', fontsize=fs(8),
             arrowprops=dict(arrowstyle='-[, widthB=2, lengthB=0.7', lw=1.5, color='k'), ha='center')

    ax3.annotate('2D+1D Attention\nTransformers', xy=(10.5, 2.2), xytext=(10.5, 2.4),
                 xycoords='data', textcoords='data', fontsize=fs(8),
             arrowprops=dict(arrowstyle='-[, widthB=4, lengthB=0.7', lw=1.5, color='k'), ha='center')

    ax3.annotate('CNN+GRU', xy=(9, 2.2), xytext=(9, 2.4),
                 xycoords='data', textcoords='data', fontsize=fs(8),
             arrowprops=dict(arrowstyle='-[, widthB=2, lengthB=0.7', lw=1.5, color='k'), ha='center')

    ax3.annotate('Diffusion', xy=(11.5, 1.7), xytext=(11.5, 1.9),
                 xycoords='data', textcoords='data', fontsize=fs(8),
             arrowprops=dict(arrowstyle='-[, widthB=4, lengthB=0.7', lw=1.5, color='k'), ha='center')

    out_png = os.path.join(OUTPUT_DIR, "fig4_tas_land_sea_main_split.png")
    out_pdf = os.path.join(OUTPUT_DIR, "fig4_tas_land_sea_main_split.pdf")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


# %%
main()

# %%
