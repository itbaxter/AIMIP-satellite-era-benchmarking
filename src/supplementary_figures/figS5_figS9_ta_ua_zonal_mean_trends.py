#!/usr/bin/env python
"""
Figure 1: Poleward Jet Shift
Uses already-processed trend products in scripts/aimip/data/main_trends.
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
from matplotlib.gridspec import GridSpec

import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.5  # thinner hatching lines
mpl.rcParams['hatch.color'] = 'gray'
mpl.rcParams['font.size'] = 10

from matplotlib.colors import LinearSegmentedColormap

def build_diverging_cmap(cmap_neg, cmap_pos):
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    white = np.ones((20, 4))
    return LinearSegmentedColormap.from_list("custom_div", np.vstack((colors2, white, colors1)))

# ============================================================================
# Configuration
# ============================================================================

BASE_DIR = paths.CTB_DIR
PARENT_DIR = os.path.dirname(BASE_DIR)  # scripts/aimip
DATA_DIR = os.path.join("/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/aimip", "data", "main_trends")
# Write into a separate subdirectory so the ace2_fixed versions never
# overwrite the previously published figures in data/figures.
# DJF products were rebuilt after the partial-season fix; keep these apart
# from the pre-fix ace2_fixed figures rather than overwriting them.
# Shared output folder for the ACE2 panel-reordered figure set
# (fig01 jet shift ta/ua, figS5 va maps, fig12 ESWJ u250 maps). Kept separate
# from data/figures so the reordered panel set travels as one directory.
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "figures", "reordered_panels")

# ace2_fixed (and other recent products) are written to the ClimTrendBench
# plev_trends tree, while the older baselines live in aimip/data/main_trends.
# Search both, preferring the configured figure years in whichever tree has them.
PLEV_TRENDS_DIR = os.path.join(
    "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main",
    "data",
    "plev_trends",
)
DATA_DIRS = [DATA_DIR, PLEV_TRENDS_DIR]


# plev_trends also holds single-level (lat/lon) products under the SAME filenames
# as the zonal-mean lat-plev products in main_trends -- e.g.
# ua_era5_djf_trend_clim_1981_2014.nc there is (member_id, lat, lon) at one level,
# not (level, latitude). Those are not interchangeable, so only consult
# plev_trends for sources main_trends does not carry at all.
PLEV_TRENDS_ONLY_SOURCES = ("ace2_fixed", "amip_piforcing")


def _first_existing(*rel_parts):
    """First existing path for a product name.

    Searches main_trends only, except for sources that live exclusively in the
    plev_trends tree (see PLEV_TRENDS_ONLY_SOURCES).
    """
    _name = rel_parts[-1]
    _dirs = DATA_DIRS if any(_s in _name for _s in PLEV_TRENDS_ONLY_SOURCES) else [DATA_DIR]
    for _base in _dirs:
        _candidate = os.path.join(_base, *rel_parts)
        if os.path.exists(_candidate):
            return _candidate
    return None


def _glob_all(*rel_parts):
    """Glob matches from main_trends.

    Deliberately not multi-directory: the AIMIP products in plev_trends use the
    same names but a different shape.
    """
    return sorted(glob.glob(os.path.join(DATA_DIR, *rel_parts)))


os.makedirs(OUTPUT_DIR, exist_ok=True)

SEASON = "djf"
START_YEAR = 1981
END_YEAR = 2020
N_YEARS = END_YEAR - START_YEAR + 1
# 2026-10-16: slopes (per year) are expressed per 34 yr, matching the colorbar label "K / 34 yr" and the rest of the
# paper. Previously multiplied by N_YEARS (40), which inflated every panel by 40/34 relative to its label.
PER_NYEARS = 34

# Figure 4 palette and ordering reused here for consistent model styling.
FIG4_COLORS = [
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
]

MODEL_COLORS = {
    "era5": "k",
    "amip": "silver",
    "amip_piforcing": FIG4_COLORS[1],
    "amip_piForcing": FIG4_COLORS[1],
    "ngcm": FIG4_COLORS[2],
    "NeuralGCM": FIG4_COLORS[2],
    "NeuralGCM-HRD": FIG4_COLORS[3],
    "ACE2-ERA5": FIG4_COLORS[6],
    "ACE2-1-ERA5": FIG4_COLORS[6],
    "ace2_37": FIG4_COLORS[4],
    "ace2_fixed": FIG4_COLORS[5],
    "MD-1p5": FIG4_COLORS[9],
    "ArchesWeather": FIG4_COLORS[10],
    "ArchesWeatherGen": FIG4_COLORS[11],
    "cBottle-1-3": FIG4_COLORS[12],
    "DLESyM": FIG4_COLORS[13],
}

MODEL_ORDER_FIG4 = [
    "amip",
    "amip_piforcing",
    "ngcm",
    "NeuralGCM",
    "MD-1p5",
    "ArchesWeather",
    "ArchesWeatherGen",
    "cBottle-1-3",
    "ACE2-ERA5",
    "ace2_37",
    "ace2_fixed",
    "DLESyM",
    "ACE2-1-ERA5",
    "NeuralGCM-HRD",
]

DISPLAY_NAME_MAP = {
    "era5": "ERA5",
    "amip": "AMIP",
    "amip_piforcing": "AMIP-piForcing",
    "amip_piForcing": "AMIP-piForcing",
    "ngcm": "NeuralGCM",
    "NeuralGCM": "NeuralGCM\n(AIMIP)",
    "NeuralGCM-HRD": "NeuralGCM-HRD\n(AIMIP)",
    "ACE2-ERA5": "ACE2-1-ERA5",
    "ACE2-1-ERA5": "ACE2-1-ERA5\n(AIMIP)",
    "ace2_37": "ACE2-ERA5",
    "ace2_fixed": "ACE2-ERA5\n(fixed CO$_2$)",
    "MD-1p5": "MD-1p5 (AIMIP)",
    "DLESyM": "DLESyM (AIMIP)",
    "ArchesWeather": "ArchesWeather-V2\n(AIMIP)",
    "ArchesWeatherGen": "ArchesWeatherGen-V2\n(AIMIP)",
    "cBottle-1-3": "cBottle-1-3 (AIMIP)",
}

SOURCE_ALIASES = {
    "era5": ["era5"],
    "amip": ["amip"],
    "amip_piforcing": ["amip_piforcing", "amip-piforcing", "amip_piForcing"],
    "ace2_37": ["ace2_37"],
    "ace2_fixed": ["ace2_fixed"],
    "ace2": ["ace2"],
    "ngcm": ["ngcm"],
}


def _source_year_pairs(canonical_source):
    # Default: use configured figure years.
    # For AMIP-piForcing, prioritize 1981-2014 naming (even when figure years
    # differ), then try configured years, then legacy 1981-2015.
    pairs = [(START_YEAR, END_YEAR)]
    if canonical_source == "amip_piforcing":
        ordered = [(1981, 2014)] + pairs + [(1981, 2015)]
        out = []
        seen = set()
        for p in ordered:
            if p not in seen:
                out.append(p)
                seen.add(p)
        return out
    return pairs


def _display_name(model_key):
    return DISPLAY_NAME_MAP.get(model_key, model_key)

# ============================================================================
# Data Loading
# ============================================================================

def _get_coord_name(da, candidates):
    for candidate in candidates:
        if candidate in da.coords or candidate in da.dims:
            return candidate
    for dim in da.dims:
        for candidate in candidates:
            if candidate in dim.lower():
                return dim
    raise ValueError(f"Could not find coordinate among {candidates}")


def _zonal_mean_if_lon(field):
    """Average over longitude when a lon/longitude dimension is present."""
    for lon_name in ["lon", "longitude"]:
        if lon_name in field.dims:
            return field.mean(lon_name, skipna=True)
    return field


def _member_trends_from_timeseries(timeseries_da, start_year=1981, end_year=2014):
    """Compute per-member linear trends from a timeseries DataArray over a fixed year window."""
    y = _zonal_mean_if_lon(timeseries_da)

    if "time" not in y.dims:
        vals = np.asarray(y.values, dtype=float).reshape(-1)
        vals = vals[np.isfinite(vals)]
        return vals

    if hasattr(y["time"], "dt"):
        y = y.sel(time=slice(f"{start_year}", f"{end_year}"))
        years = np.asarray(y["time"].dt.year.values, dtype=float)
    else:
        y = y.sel(time=slice(start_year, end_year))
        years = np.asarray(y["time"].values, dtype=float)

    if years.size < 2:
        return np.asarray([], dtype=float)

    def _fit_1d(series, x):
        mask = np.isfinite(series) & np.isfinite(x)
        if mask.sum() < 2:
            return np.nan
        slope, _ = np.polyfit(x[mask], series[mask], 1)
        return float(slope * (end_year - start_year + 1))

    if "member_id" in y.dims:
        out = []
        for member in y["member_id"].values:
            series = np.asarray(y.sel(member_id=member).values, dtype=float)
            out.append(_fit_1d(series, years))
        out = np.asarray(out, dtype=float)
        return out[np.isfinite(out)]

    single = _fit_1d(np.asarray(y.values, dtype=float), years)
    if np.isfinite(single):
        return np.asarray([single], dtype=float)
    return np.asarray([], dtype=float)


def load_trend_clim_data(var):
    data = {}
    for canonical_source in ["era5", "amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ngcm"]:
        for source in SOURCE_ALIASES.get(canonical_source, [canonical_source]):
            found = False
            for yr_start, yr_end in _source_year_pairs(canonical_source):
                print(f"Looking for {var} trend_clim data: source={source}, years={yr_start}-{yr_end}...")
                if source == "amip_piforcing":
                    path = _first_existing(f"{var}_{source}_{SEASON}_trend_clim_1981_2014.nc")
                else:
                    path = _first_existing(f"{var}_{source}_{SEASON}_trend_clim_{yr_start}_{yr_end}.nc")
                if path is not None:
                    data[canonical_source] = xr.open_dataset(path)
                    found = True
                    break
            if found:
                break
    return data


def load_itrend_data(var):
    data = {}
    for canonical_source in ["era5", "amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ngcm"]:
        for source in SOURCE_ALIASES.get(canonical_source, [canonical_source]):
            found = False
            for yr_start, yr_end in _source_year_pairs(canonical_source):
                path = _first_existing(f"{var}_{source}_{SEASON}_itrend_{yr_start}_{yr_end}.nc")
                if path is not None:
                    data[canonical_source] = xr.open_dataset(path)
                    found = True
                    break
            if found:
                break
    return data


def load_aimip_trend_data(var):
    """Load individual AIMIP trend_clim files (one per model)."""
    out = {}
    candidates = _glob_all(f"{var}_*_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc")
    for path in candidates:
        model = os.path.basename(path).replace(f"{var}_", "").replace(
            f"_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc", ""
        )
        print(model)
        print(xr.open_dataset(path)['climatology'].mean(dim=['lat']).sel(plev=50000,method='nearest'))
        if 'cBottle' in model:
            print(f'Dropped for {model}.')
            out[model] = xr.open_dataset(path).drop_sel(member_id=2)
        else:
            out[model] = xr.open_dataset(path)
    return out


def load_aimip_itrend_data(var):
    """Load individual AIMIP itrend files (one per model)."""
    out = {}
    candidates = _glob_all(f"{var}_*_{SEASON}_aimip_itrend_{START_YEAR}_{END_YEAR}.nc")
    for path in candidates:
        model = os.path.basename(path).replace(f"{var}_", "").replace(
            f"_{SEASON}_aimip_itrend_{START_YEAR}_{END_YEAR}.nc", ""
        )
        print(model)
        if 'cBottle' in model:
            out[model] = xr.open_dataset(path).drop_sel(member_id=2)
        else:
            out[model] = xr.open_dataset(path)
    return out


def load_domain_timeseries_data(var, hemisphere):
    """Load precomputed domain timeseries files for standard sources."""
    data = {}
    season_suffix = SEASON.lower()
    hemi_suffix = hemisphere.lower()
    for canonical_source in ["era5", "amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ace2", "ngcm"]:
        for source in SOURCE_ALIASES.get(canonical_source, [canonical_source]):
            found = False
            for yr_start, yr_end in _source_year_pairs(canonical_source):
                path = _first_existing("domain_timeseries", f"{var}_{source}_{season_suffix}_{hemi_suffix}_domain_timeseries_{yr_start}_{yr_end}.nc")
                if path is not None:
                    data[canonical_source] = xr.open_dataset(path)
                    print(data[canonical_source])
                    found = True
                    break
            if found:
                break
    return data


def load_aimip_domain_timeseries_data(var, hemisphere):
    """Load precomputed domain timeseries files for individual AIMIP models."""
    out = {}
    season_suffix = SEASON.lower()
    hemi_suffix = hemisphere.lower()
    candidates = _glob_all("domain_timeseries", f"{var}_*_{season_suffix}_{hemi_suffix}_aimip_domain_timeseries_{START_YEAR}_{END_YEAR}.nc")
    for path in candidates:
        base = os.path.basename(path)
        tail = f"_{season_suffix}_{hemi_suffix}_aimip_domain_timeseries_{START_YEAR}_{END_YEAR}.nc"
        model = base.replace(f"{var}_", "").replace(tail, "")
        out[model] = xr.open_dataset(path)
    return out


# ============================================================================
# Plotting
# ============================================================================

def _regional_metric(field, lat1, lat2, lev_range):
    field = _zonal_mean_if_lon(field)
    lat_name = _get_coord_name(field, ["latitude", "lat"])
    lev_name = _get_coord_name(field, ["level", "plev", "lev"])
    
    arr = field.sortby(lat_name)
    lev = arr[lev_name]
    if float(lev.max()) > 2000:
        arr = arr.assign_coords({lev_name: lev / 100.0})
    arr = arr.sortby(lev_name)
    arr = arr.sortby(lat_name)  # Sort by latitude before slicing
    
    band1 = arr.sel({lat_name: slice(lat1[0], lat1[1]), lev_name: slice(lev_range[0], lev_range[1])})
    band2 = arr.sel({lat_name: slice(lat2[0], lat2[1]), lev_name: slice(lev_range[0], lev_range[1])})
    
    w1 = np.cos(np.deg2rad(band1[lat_name]))
    w2 = np.cos(np.deg2rad(band2[lat_name]))
    v1 = band1.weighted(w1).mean(lat_name).mean(lev_name)
    v2 = band2.weighted(w2).mean(lat_name).mean(lev_name)
    return v1 - v2


def plot_zonal_mean_trend(ax, ds, title, var, is_left=True, is_bottom=True):
    slope = _zonal_mean_if_lon(ds["slope"]) * PER_NYEARS
    clim = _zonal_mean_if_lon(ds["climatology"]) if "climatology" in ds.data_vars else None
    p_val = _zonal_mean_if_lon(ds["p"]) if "p" in ds.data_vars else None

    # ace2_fixed is the only baseline that keeps its 37 members, and the panel is
    # Collapse ensemble dimension. Average p-values over members: a grid point
    # where the mean p < 0.05 indicates most members show a significant trend,
    # which is the relevant quantity for ensemble-mean stippling.
    if "member_id" in slope.dims:
        slope = slope.mean("member_id")
        if clim is not None and "member_id" in clim.dims:
            clim = clim.mean("member_id")
        if p_val is not None and "member_id" in p_val.dims:
            p_val = p_val.mean("member_id")

    # Single-level products (lat/lon at one pressure, from plev_trends) cannot
    # be rendered as a lat-lev cross-section.  Show a placeholder instead.
    # Also match non-standard names like "lev_p" used by ace2_37/ace2_fixed.
    lev_dim = next((d for d in slope.dims if d in ("level", "plev", "lev", "lev_p") or "lev" in d.lower()), None)
    if lev_dim is None:
        ax.axis("off")
        ax.text(0.5, 0.5, f"{title}\n(lat-lev data\nnot available)",
                ha="center", va="center", transform=ax.transAxes, fontsize=10)
        ax.set_title(title, fontsize=12, weight="bold")
        return None

    lat_name = _get_coord_name(slope, ["latitude", "lat"])
    lev_name = lev_dim

    # Some products retain auxiliary dimensions (e.g., member_id); collapse them
    # so contourf always receives a 2D (lev x lat) field.
    extra_dims = [d for d in slope.dims if d not in (lev_name, lat_name)]
    if extra_dims:
        slope = slope.mean(extra_dims, skipna=True)
    if clim is not None:
        clim_extra = [d for d in clim.dims if d not in (lev_name, lat_name)]
        if clim_extra:
            clim = clim.mean(clim_extra, skipna=True)
    if p_val is not None:
        p_extra = [d for d in p_val.dims if d not in (lev_name, lat_name)]
        if p_extra:
            p_val = p_val.mean(p_extra, skipna=True)
    
    slope = slope.sortby(lat_name)
    if float(slope[lev_name].max()) > 2000:
        slope = slope.assign_coords({lev_name: slope[lev_name] / 100.0})
    slope = slope.sortby(lev_name)
    slope = slope.transpose(lev_name, lat_name)
    
    vmax = 4.0 if var == "ta" else 3.0
    im = ax.contourf(
        slope[lat_name], slope[lev_name], slope.values,
        levels=np.arange(-5,5.1, 0.5), cmap = build_diverging_cmap("Blues", "Oranges"), extend="both"
    )
    
    # Add stippling for p < 0.05
    if p_val is not None:
        p_val = p_val.sortby(lat_name)
        if float(p_val[lev_name].max()) > 2000:
            p_val = p_val.assign_coords({lev_name: p_val[lev_name] / 100.0})
        p_val = p_val.sortby(lev_name).transpose(lev_name, lat_name)
        sig = p_val.values < 0.05
        if np.any(sig):
            ax.contourf(p_val[lat_name], p_val[lev_name], sig.astype(float),
                       levels=[0.5, 1.5], colors='none', hatches=['...'], alpha=0.0)
    
    if clim is not None:
        clim = clim.sortby(lat_name)
        if float(clim[lev_name].max()) > 2000:
            clim = clim.assign_coords({lev_name: clim[lev_name] / 100.0})
        clim = clim.sortby(lev_name)
        clim = clim.transpose(lev_name, lat_name)
        if var in ['T','t','ta']:
            c_levels = np.arange(205, 296, 15)
            # c_levels = np.arange(np.round(float(clim.min())), np.round(float(clim.max()))+0.1, 10)
        elif var in ['U','ua','u']:
            c_levels = [5,15,25,35,45]
        if np.unique(np.round(c_levels, 8)).size > 2:
            c1 = ax.contour(clim[lat_name], clim[lev_name], clim.values, levels=c_levels, colors="k", linewidths=0.5, alpha=0.6)

    labels = ax.clabel(c1, fmt="%1.0f",
              fontsize=8) if clim is not None and np.unique(np.round(c_levels, 8)).size > 2 else None

    # 2. Define your box settings
    box_settings = dict(
        boxstyle="round,pad=0.3", 
        fc="white", 
        #ec="gray", 
        alpha=0.4, 
        lw=0
    )

    # 3. Manually apply the box to each text object returned by clabel
    if labels is not None:
        for txt in labels:
            txt.set_bbox(box_settings)
            txt.set_rotation(0)  # Change 0 to any angle you want (e.g., 45)

    # ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xticks(np.arange(-90, 91, 30))
    if is_bottom:
        ax.set_xlabel("Latitude",fontsize=12)
    else:
        ax.set_xticklabels([])
    if is_left:
        ax.set_ylabel("Pressure (hPa)",fontsize=12)
    else:
        ax.set_yticklabels([])
    ax.set_title(title, fontsize=12, weight="bold")
    return im

def plot_time_series_comparison(ax, timeseries_data, aimip_timeseries_data, var, dom_config):
    lat1, lat2, lev_range, ylabel = dom_config[var]
    colors = {
        "era5": MODEL_COLORS["era5"],
        "amip": MODEL_COLORS["amip"],
        "amip_piforcing": MODEL_COLORS["amip_piforcing"],
        "ace2_37": MODEL_COLORS["ace2_37"],
        "ngcm": MODEL_COLORS["ngcm"],
    }
    labels = {"era5": "ERA5", "amip": "AMIP", "amip_piforcing": "AMIP-piForcing", "ace2_37": "ACE2-ERA5\n(full forcing)", "ace2_fixed": "ACE2-ERA5\n(fixed CO$_2$)", "ngcm": "NeuralGCM"}

    # Generate domain string with proper hemisphere notation
    if lat1[0] < 0:
        lat_str1 = f"({abs(lat1[0])}-{abs(lat1[1])}°S"
        lat_str2 = f"minus {abs(lat2[0])}-{abs(lat2[1])}°S)"
    else:
        lat_str1 = f"({lat1[0]}-{lat1[1]}°N"
        lat_str2 = f"minus {lat2[0]}-{lat2[1]}°N)"
    
    if var == "ta":
        domain_str = f"({lat_str1} {lat_str2}, 250 hPa)" if "minus" not in lat_str1 else f"{lat_str1} {lat_str2} 250 hPa)"
        domain_str = f"{lat_str1} {lat_str2}, 250 hPa)"
    elif var == "ua":
        domain_str = f"{lat_str1} {lat_str2}, 500 hPa)"
    
    # Plot standard sources from precomputed domain timeseries
    for source in ["era5", "amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ngcm"]:
        if source not in timeseries_data:
            continue
        ds = timeseries_data[source]
        if "timeseries" not in ds.data_vars:
            continue
        y = _zonal_mean_if_lon(ds["timeseries"])
        if source == "amip_piforcing":
            y = y.sel(time=slice(1981, 2014))
        if source == "amip":
            y = y - y.isel(time=0)
            ax.fill_between(y['time'], y.quantile(0.05, dim="member_id"), y.quantile(0.95, dim="member_id"), 
            color='silver', 
            alpha=0.4, 
            zorder=0,
            label="AMIP 5-95% range")
        if "member_id" in y.dims:
            y = y.mean("member_id")
        if "time" in y.coords:
            years = np.asarray(y["time"].values)
        else:
            years = np.arange(START_YEAR, START_YEAR + y.size)
        y = np.asarray(y.values, dtype=float)
        if y.size == 0 or not np.isfinite(y).any():
            continue
        y = y - y[0]
        ax.plot(years, y, lw=1.8, color=colors[source], label=labels[source])


    # Plot AIMIP as one ensemble from precomputed domain timeseries
    if aimip_timeseries_data:
        aimip_series = []
        years_ref = None
        for model_name, ds in sorted(aimip_timeseries_data.items()):
            if "timeseries" not in ds.data_vars:
                continue
            y = _zonal_mean_if_lon(ds["timeseries"])
            if "member_id" in y.dims:
                y = y.mean("member_id")
            if "time" in y.coords:
                years = np.asarray(y["time"].values)
            else:
                years = np.arange(START_YEAR, START_YEAR + y.size)
            y = np.asarray(y.values, dtype=float)
            if y.size == 0 or not np.isfinite(y).any():
                continue
            y = y - y[0]
            if years_ref is None:
                years_ref = years
                aimip_series.append(y)
            elif y.size == aimip_series[0].size and np.array_equal(years, years_ref):
                aimip_series.append(y)

        if aimip_series and years_ref is not None:
            arr = np.asarray(aimip_series, dtype=float)
            mean_vals = np.nanmean(arr, axis=0)
            q05 = np.nanquantile(arr, 0.05, axis=0)
            q95 = np.nanquantile(arr, 0.95, axis=0)
            ax.plot(years_ref, mean_vals, lw=2.0, color="0.25", label="AIMIP")
            ax.fill_between(years_ref, q05, q95, color='tab:blue', alpha=0.6, linewidth=0, label="AIMIP 5-95% range")
    
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlim(START_YEAR, END_YEAR)
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Time Series {domain_str}", fontsize=9, weight="bold")
    ax.grid(alpha=0.25, linestyle=":")
    handles, labels_list = ax.get_legend_handles_labels()
    if handles and labels_list:
        ax.legend(fontsize=7, frameon=False, loc="best", ncol=4)


def plot_model_comparison_boxplot(ax, var, itrend_data, aimip_data, trend_data, dom_config, timeseries_data=None):
    lat1, lat2, lev_range, ylabel = dom_config[var]
    
    # Generate domain string with proper hemisphere notation
    if lat1[0] < 0:
        domain_str = f"({abs(lat1[0])}-{abs(lat1[1])}°S minus {abs(lat2[0])}-{abs(lat2[1])}°S)"
    else:
        domain_str = f"({lat1[0]}-{lat1[1]}°N minus {lat2[0]}-{lat2[1]}°N)"
    
    # Plot order and styling aligned with Figure 4.
    plot_order = MODEL_ORDER_FIG4

    display_name_map = {
        "amip": "AMIP",
        "amip_piforcing": "AMIP-piForcing",
        "ngcm": "NeuralGCM",
        "NeuralGCM": "NGCM\n(AIMIP)",
        "NeuralGCM-HRD": "NeuralGC-HRD\n(AIMIP)",
        "ACE2-ERA5": "ACE2-1-ERA5",
        "ace2_37": "ACE2-ERA5",
        "ace2_fixed": "ACE2-ERA5\n(fixed CO$_2$)",
        "MD-1p5": "MD-1p5\n(AIMIP)",
        "DLESyM": "DLESyM\n(AIMIP)",
        "ArchesWeather": "ArchesWeather-\nV2\n(AIMIP)",
        "ArchesWeatherGen": "ArchesWeather\nGen-V2\n(AIMIP)",
        "cBottle-1-3": "cBottle-1-3\n(AIMIP)",
    }

    metrics_by_model = {}

    # Standard sources
    for source in ["amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ngcm"]:
        if source not in itrend_data or "slope" not in itrend_data[source].data_vars:
            continue
        metric = _regional_metric(itrend_data[source]["slope"], lat1, lat2, lev_range) * PER_NYEARS
        vals = np.ravel(metric.values)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            metrics_by_model[source] = vals

    # Ensure AMIP-piForcing is included from domain timeseries trends over 1981-2014.
    if timeseries_data is not None and "amip_piforcing" in timeseries_data:
        ds_ts = timeseries_data["amip_piforcing"]
        if "timeseries" in ds_ts.data_vars:
            vals = _member_trends_from_timeseries(ds_ts["timeseries"], start_year=1981, end_year=2014)
            if vals.size:
                metrics_by_model["amip_piforcing"] = vals

    # Individual AIMIP models from trend_clim data
    if aimip_data:
        for model_name, ds in aimip_data.items():
            if "slope" not in ds.data_vars:
                continue
            metric = _regional_metric(ds["slope"], lat1, lat2, lev_range) * PER_NYEARS
            vals = np.ravel(metric.values)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                metrics_by_model[model_name] = vals

    plot_data = []
    labels = []
    colors = []
    for model_name in plot_order:
        if model_name not in metrics_by_model:
            continue
        plot_data.append(metrics_by_model[model_name])
        labels.append(display_name_map.get(model_name, model_name))
        colors.append(MODEL_COLORS.get(model_name, "0.5"))
    if plot_data:
        vp = ax.violinplot(
            plot_data,
            showmeans=True,
            widths=0.7,
            showextrema=False,
            showmedians=False,
        )

        for pc, c in zip(vp["bodies"], colors):
            pc.set_facecolor(c)
            pc.set_edgecolor("k")
            pc.set_linewidth(0.6)
            pc.set_alpha(0.4)
        vp["cmeans"].set_color("k")
        vp["cmeans"].set_linewidth(1.5)

        # Overlay individual members and 5-95% spread around the mean.
        for i, (vals, c) in enumerate(zip(plot_data, colors)):
            x = np.random.normal(i + 1, 0.04, size=len(vals))
            ax.scatter(x, vals, color=c, alpha=0.45, edgecolor="k", linewidth=0.5, s=30, zorder=3)

            mean_v = np.mean(vals)
            lower_err = mean_v - np.quantile(vals, 0.05)
            upper_err = np.quantile(vals, 0.95) - mean_v
            yerr = np.array([[lower_err], [upper_err]])
            ax.errorbar(
                i + 1,
                mean_v,
                yerr=yerr,
                color="k",
                alpha=0.85,
                linewidth=1.0,
                capsize=4,
                capthick=1.2,
                zorder=4,
            )
    
    # Add ERA5 reference line
    if "era5" in trend_data:
        era5_metric = _regional_metric(trend_data["era5"]["slope"], lat1, lat2, lev_range) * PER_NYEARS
        era5_val = float(np.ravel(era5_metric.values)[0])
        if np.isfinite(era5_val):
            ax.axhline(era5_val, color="k", linewidth=2.0, label="ERA5", zorder=10)
            # Shade region around ERA5
            ylim = ax.get_ylim()
            y_range = ylim[1] - ylim[0]
            ax.axhspan(era5_val - 0.02*y_range, era5_val + 0.02*y_range,
                       color="gray", alpha=0.2, zorder=0)
    
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f"{ylabel} {domain_str}", fontsize=9, weight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.tick_params(labelsize=8)
    
    # Rotate x-axis labels if many models
    if len(labels) > 5:
        ax.tick_params(axis="x", rotation=0, labelsize=7)
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels, ha='center')
    else:
        ax.tick_params(axis="x", rotation=0, labelsize=7)
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels, ha='center')
    
    # Add legend
    if "era5" in trend_data:
        ax.legend(fontsize=7, frameon=False, loc="best")


# ============================================================================
# AIMIP ensemble helpers
# ============================================================================

def _strip_member_id(ds):
    """Average over member_id dimension if present."""
    out_vars = {}
    for var in ds.data_vars:
        da = ds[var]
        if "member_id" in da.dims:
            da = da.mean("member_id")
        out_vars[var] = da
    return xr.Dataset(out_vars, attrs=ds.attrs)


def _compute_aimip_mean_ds(aimip_data):
    """Compute ensemble-mean slope across all AIMIP models.

    Returns a Dataset with 'slope' (and 'climatology' if available).
    Each model's member_id is averaged first; then models are averaged.
    Interpolates to the first model's grid when coordinates differ.
    """
    slope_list = []
    clim_list = []
    for ds in aimip_data.values():
        if "slope" not in ds.data_vars:
            continue
        s = ds["slope"]
        if "member_id" in s.dims:
            s = s.mean("member_id")
        s = _zonal_mean_if_lon(s)
        slope_list.append(s)
        if "climatology" in ds.data_vars:
            c = ds["climatology"]
            if "member_id" in c.dims:
                c = c.mean("member_id")
            c = _zonal_mean_if_lon(c)
            clim_list.append(c)
    if not slope_list:
        return None
    try:
        ref = slope_list[0]
        aligned = [ref] + [s.interp_like(ref) for s in slope_list[1:]]
        mean_slope = xr.concat(aligned, dim="_model").mean("_model")
        out = xr.Dataset({"slope": mean_slope})
        if clim_list:
            aligned_c = [clim_list[0]] + [c.interp_like(clim_list[0]) for c in clim_list[1:]]
            out["climatology"] = xr.concat(aligned_c, dim="_model").mean("_model")
        return out
    except Exception as exc:
        print(f"Warning: AIMIP mean computation failed: {exc}")
        return xr.Dataset({"slope": slope_list[0]})


def plot_combined_variable_figure(var, standard_data, aimip_mean_ds, aimip_sensitivity_row, aimip_individual):
    """Create a single figure for one variable (ta or ua) combining all sources.

    Layout:
    - Row 0: Standard sources (ERA5, AMIP, ACE2-37) 
    - Row 1: AIMIP ensemble mean, AMIP-piForcing, NeuralGCM
    - Rows 2+: Individual AIMIP models (3 per row)
    """
    def _clean_title_label(text):
        return "\n".join(line for line in text.splitlines() if line.strip()).strip()

    excluded_models = {"ACE2-ERA5", "NeuralGCM-HRD"}
    _aimip_panel_order = ["ngcm", "NeuralGCM", "MD-1p5", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"]
    aimip_model_names = [
        m for m in _aimip_panel_order
        if m in aimip_individual and m not in excluded_models
    ]

    std_sources = ["era5", "amip", "amip_piforcing"]
    std_labels = [_display_name(source) for source in std_sources]
    
    sensitivity_labels = [item[0] for item in aimip_sensitivity_row]
    
    n_cols = 3
    n_standard_rows = 1
    n_sensitivity_rows = 1
    n_aimip_rows = int(np.ceil(len(aimip_model_names) / n_cols)) if aimip_model_names else 0
    n_rows = n_standard_rows + n_aimip_rows + n_sensitivity_rows

    fig = plt.figure(figsize=(8.5, 11.5))
    gs = GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        hspace=0.34,
        wspace=0.20,
        left=0.08,
        right=0.93,
        top=0.95,
        bottom=0.08,
    )

    map_axes = []
    im = None
    panel_labels = "abcdefghijklmnopqrstuvwxyz"
    panel_idx = 0

    print(f"  Plotting {var.upper()} figure (all sources)...")

    # Row 0: Standard sources
    for col, (src, lbl) in enumerate(zip(std_sources, std_labels)):
        ax = fig.add_subplot(gs[0, col])
        ax.text(-0.1, 1.05, panel_labels[panel_idx], transform=ax.transAxes,
                fontsize=12, weight="bold")
        panel_idx += 1
        map_axes.append(ax)
        if src in standard_data:
            im = plot_zonal_mean_trend(
                ax, standard_data[src], lbl, var,
                is_left=(col == 0), is_bottom=False)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{lbl}\n(not available)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(lbl, fontsize=12, weight="bold")

    # Rows 1+: Individual AIMIP models
    for idx, model_name in enumerate(aimip_model_names):
        row = 1 + (idx // n_cols)
        col = idx % n_cols
        ax = fig.add_subplot(gs[row, col])
        
        label = _display_name(model_name)
        title_label = _clean_title_label(label)
        
        ax.text(-0.1, 1.05, panel_labels[panel_idx], transform=ax.transAxes,
                fontsize=12, weight="bold")
        panel_idx += 1
        map_axes.append(ax)
        
        ds = aimip_individual.get(model_name)
        if ds is not None and "slope" in ds.data_vars:
            is_bottom = False  # sensitivity row always sits below
            im = plot_zonal_mean_trend(
                ax,
                _strip_member_id(ds),
                title_label,
                var,
                is_left=(col == 0),
                is_bottom=is_bottom,
            )
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{label}\n{var.upper()} not available", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(title_label, fontsize=12, weight="bold")

    # Last row: ACE2 sensitivity panels
    for col, (lbl, ta_ds, ua_ds) in enumerate(aimip_sensitivity_row):
        ax = fig.add_subplot(gs[n_rows - 1, col])
        ax.text(-0.1, 1.05, panel_labels[panel_idx], transform=ax.transAxes,
                fontsize=12, weight="bold")
        panel_idx += 1
        map_axes.append(ax)

        ds = ta_ds if var == "ta" else ua_ds
        if ds is not None:
            im = plot_zonal_mean_trend(
                ax, ds, lbl, var,
                is_left=(col == 0), is_bottom=True)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{lbl}\n(not available)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(lbl, fontsize=12, weight="bold")

    if im is not None and map_axes:
        var_label = "T" if var == "ta" else "U"
        units = "K / 34 yr" if var == "ta" else "m s$^{-1}$ / 34 yr"
        cbar = fig.colorbar(im, ax=map_axes, fraction=0.03, drawedges=True, pad=0.01)
        cbar.set_label(f"{SEASON.upper()} {var_label} trend ({units})", fontsize=12)

    out_png = os.path.join(
        OUTPUT_DIR,
        f"fig01_poleward_jet_shift_{var}_{SEASON}_{START_YEAR}-{END_YEAR}_ace2_fixed_reordered.png",
    )
    out_pdf = out_png.replace(".png", ".pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {out_png}")
    print(f"  ✓ Saved: {out_pdf}")


# ============================================================================
# Main Figure Creation
# ============================================================================

def main():
    print("Loading processed trend products for Figure 1...")

    ta_trend = load_trend_clim_data("ta")
    ua_trend = load_trend_clim_data("ua")
    ta_aimip = load_aimip_trend_data("ta")
    ua_aimip = load_aimip_trend_data("ua")

    if not ta_trend or not ua_trend:
        print("ERROR: Required processed files were not found in data/main_trends")
        return

    # ── AIMIP ensemble mean (kept for the colorbar/reference plumbing) ───────
    ta_aimip_mean = _compute_aimip_mean_ds(ta_aimip)
    ua_aimip_mean = _compute_aimip_mean_ds(ua_aimip)

    # Inject ngcm from standard trend data into aimip dicts so it can be
    # placed in row 2 of the panel grid alongside the AIMIP individual models.
    if "ngcm" in ta_trend:
        ta_aimip["ngcm"] = ta_trend["ngcm"]
    if "ngcm" in ua_trend:
        ua_aimip["ngcm"] = ua_trend["ngcm"]

    # ── Sensitivity row: (label, ta_ds, ua_ds) ──────────────────────────────
    # Last row: (j) ACE2-1-ERA5 (AIMIP), (k) ACE2 full forcing, (l) ACE2 fixed-CO2
    aimip_sensitivity_row = [
        (
            "ACE2-1-ERA5\n(AIMIP)",
            _strip_member_id(ta_aimip["ACE2-ERA5"]) if "ACE2-ERA5" in ta_aimip else None,
            _strip_member_id(ua_aimip["ACE2-ERA5"]) if "ACE2-ERA5" in ua_aimip else None,
        ),
        (
            "ACE2-ERA5\n(full forcing)",
            _strip_member_id(ta_trend["ace2_37"]) if "ace2_37" in ta_trend else None,
            _strip_member_id(ua_trend["ace2_37"]) if "ace2_37" in ua_trend else None,
        ),
        (
            _display_name("ace2_fixed"),
            _strip_member_id(ta_trend["ace2_fixed"]) if "ace2_fixed" in ta_trend else None,
            _strip_member_id(ua_trend["ace2_fixed"]) if "ace2_fixed" in ua_trend else None,
        ),
    ]

    print("\nCreating Figure 1: Poleward Jet Shift (all temperature trends)")
    plot_combined_variable_figure("ta", ta_trend, ta_aimip_mean, aimip_sensitivity_row, ta_aimip)

    print("\nCreating Figure 2: Poleward Jet Shift (all U wind trends)")
    plot_combined_variable_figure("ua", ua_trend, ua_aimip_mean, aimip_sensitivity_row, ua_aimip)

    print("\n" + "=" * 70)
    print("Figures 1-2 complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
