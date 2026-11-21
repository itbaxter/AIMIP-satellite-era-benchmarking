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
from matplotlib.patches import Ellipse

try:
    from scipy.stats import linregress
except Exception:
    linregress = None

import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.5  # thinner hatching lines
mpl.rcParams['hatch.color'] = 'gray'
mpl.rcParams['font.size'] = 11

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
# Reordered ACE2 panel set -- see data/figures/reordered_panels/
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
PLEV_TRENDS_ONLY_SOURCES = ("ace2_fixed",)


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
END_YEAR = 2014
N_YEARS = END_YEAR - START_YEAR + 1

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
    "tab:orange", #"#FEAE7C",
    "#EDC1F5",
    "#D163E6",
    "tab:green", #"#00BBAD",
    "#878500",
    "#006E00",
]

MODEL_COLORS = {
    "era5": "k",
    "AMIP": "lightgray",
    "AMIP-piForcing": FIG4_COLORS[1],
    "AMIP_piForcing": FIG4_COLORS[1],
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
    "NeuralGCM-HRD",
    "NeuralGCM",
    "ACE2-ERA5",
    "ACE2-1-ERA5",
    "ace2_37",
    "ace2_fixed",
    "MD-1p5",
    "DLESyM",
    "ArchesWeather",
    "ArchesWeatherGen",
    "cBottle-1-3",
]

DISPLAY_NAME_MAP = {
    "amip": "AMIP",
    "amip_piforcing": "AMIP-piForcing",
    "amip_piForcing": "AMIP-piForcing",
    "ngcm": "NeuralGCM",
    "NeuralGCM": "NeuralGCM\n(AIMIP)",
    "NeuralGCM-HRD": "NeuralGCM-HRD\n(AIMIP)",
    "ACE2-ERA5": "ACE2-1-ERA5\n(AIMIP)",
    "ACE2-1-ERA5": "ACE2-1-ERA5\n(AIMIP)",
    "ace2_37": "ACE2-ERA5\n(full forcing)",
    "ace2_fixed": "ACE2-ERA5\n(fixed CO$_2$)",
    "MD-1p5": "MD-1p5\n(AIMIP)",
    "DLESyM": "DLESyM\n(AIMIP)",
    "ArchesWeather": "ArchesWeather-V2\n(AIMIP)",
    "ArchesWeatherGen": "ArchesWeatherGen-V2\n(AIMIP)",
    "cBottle-1-3": "cBottle-1-3\n(AIMIP)",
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

FALLBACK_YEAR_RANGES = [
    (START_YEAR, END_YEAR),
    (1981, 2020),
]


def _source_year_pairs(canonical_source):
    # Default: use configured figure years. For AMIP-piForcing also allow
    # historical files written with a 1981-2015 suffix.
    pairs = [(START_YEAR, END_YEAR)]
    if (1981, 2020) not in pairs:
        pairs.append((1981, 2020))
    if canonical_source == "amip_piforcing":
        pairs.append((1981, 2015))
    return pairs


def _unique_year_pairs(pairs):
    out = []
    seen = set()
    for p in pairs:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out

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
    slope = _zonal_mean_if_lon(ds["slope"]) * N_YEARS
    clim = _zonal_mean_if_lon(ds["climatology"]) if "climatology" in ds.data_vars else None
    p_val = _zonal_mean_if_lon(ds["p"]) if "p" in ds.data_vars else None

    # ace2_fixed is the only baseline that keeps its 37 members, and the panel is
    # a single 2-D field, so collapse the ensemble here. p is NOT averaged: the
    # mean of per-member p-values is not a significance test, so stippling is
    # dropped for ensemble inputs rather than shown misleadingly.
    if "member_id" in slope.dims:
        slope = slope.mean("member_id")
        if clim is not None and "member_id" in clim.dims:
            clim = clim.mean("member_id")
        p_val = None
    
    lat_name = _get_coord_name(slope, ["latitude", "lat"])
    lev_name = _get_coord_name(slope, ["level", "plev", "lev"])
    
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
        p_val = p_val.sortby(lat_name).sortby(lev_name).transpose(lev_name, lat_name)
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
        c_levels = np.arange(np.round(float(clim.min())), np.round(float(clim.max()))+0.1, 10)
        if np.unique(np.round(c_levels, 8)).size > 2:
            c1 = ax.contour(clim[lat_name], clim[lev_name], clim.values, levels=c_levels, colors="k", linewidths=0.5, alpha=0.6)
    
    ax.clabel(c1, fmt="%1.0f", fontsize=7) if clim is not None and np.unique(np.round(c_levels, 8)).size > 2 else None

    # ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xticks(np.arange(-90, 91, 30))
    if is_bottom:
        ax.set_xlabel("Latitude")
    if is_left:
        ax.set_ylabel("Pressure (hPa)")
    ax.set_title(title, fontsize=12, weight="bold")
    return im

def plot_time_series_comparison(ax, timeseries_data, aimip_timeseries_data, var, dom_config):
    lat1, lat2, lev_range, ylabel = dom_config[var]
    colors = {
        "era5": MODEL_COLORS["era5"],
        "amip": MODEL_COLORS["amip"],
        "amip_piforcing": MODEL_COLORS["amip_piforcing"],
        "ace2_37": MODEL_COLORS["ace2_37"],
        "ace2_fixed": MODEL_COLORS["ace2_fixed"],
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
        ax.legend(fontsize=10, frameon=False, bbox_to_anchor=(1.0, 1.0), ncol=4)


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
        "amip_piforcing": "AMIP-\npiForcing",
        "ngcm": "NGCM",
        "NeuralGCM": "NGCM\n(AIMIP)",
        "NeuralGCM-HRD": "NGCM-\nHRD\n(AIMIP)",
        "ACE2-ERA5": "ACE2-1-\nERA5\n(AIMIP)",
        "ace2_37": "ACE2-\nERA5\n(full\nforcing)",
        "ace2_fixed": "ACE2-\nERA5\n(fixed\nCO$_2$)",
        "MD-1p5": "MD-1p5\n(AIMIP)",
        "DLESyM": "DLESyM\n(AIMIP)",
        "ArchesWeather": "Arches\nWeather-\nV2\n(AIMIP)",
        "ArchesWeatherGen": "Arches\nWeather\nGen-V2\n(AIMIP)",
        "cBottle-1-3": "cBottle-\n1-3\n(AIMIP)",
    }

    metrics_by_model = {}

    # Standard sources
    for source in ["amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ngcm"]:
        if source not in itrend_data or "slope" not in itrend_data[source].data_vars:
            continue
        metric = _regional_metric(itrend_data[source]["slope"], lat1, lat2, lev_range) * N_YEARS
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
            metric = _regional_metric(ds["slope"], lat1, lat2, lev_range) * N_YEARS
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
        era5_metric = _regional_metric(trend_data["era5"]["slope"], lat1, lat2, lev_range) * N_YEARS
        era5_val = float(np.ravel(era5_metric.values)[0])
        if np.isfinite(era5_val):
            ax.axhline(era5_val, color="k", linewidth=2.0, label="ERA5", zorder=10)
            # Shade region around ERA5
            ylim = ax.get_ylim()
            y_range = ylim[1] - ylim[0]
            ax.axhspan(era5_val - 0.02*y_range, era5_val + 0.02*y_range,
                       color="gray", alpha=0.2, zorder=0)
    
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylabel(ylabel, fontsize=9)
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
# Main Figure Creation
# ============================================================================


def load_trend_clim_data_for_season(var, season):
    data = {}
    season = season.lower()
    for canonical_source in ["era5", "amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ngcm"]:
        for source in SOURCE_ALIASES.get(canonical_source, [canonical_source]):
            found = False
            year_pairs = list(FALLBACK_YEAR_RANGES)
            if canonical_source == "amip_piforcing":
                year_pairs.append((1981, 2015))
            for yr_start, yr_end in _unique_year_pairs(year_pairs):
                path = _first_existing(f"{var}_{source}_{season}_trend_clim_{yr_start}_{yr_end}.nc")
                if path is not None:
                    data[canonical_source] = xr.open_dataset(path)
                    found = True
                    break
            if found:
                break
    return data


def load_itrend_data_for_season(var, season):
    data = {}
    season = season.lower()
    for canonical_source in ["era5", "amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ngcm"]:
        for source in SOURCE_ALIASES.get(canonical_source, [canonical_source]):
            found = False
            year_pairs = list(FALLBACK_YEAR_RANGES)
            if canonical_source == "amip_piforcing":
                year_pairs.append((1981, 2015))
            for yr_start, yr_end in _unique_year_pairs(year_pairs):
                path = _first_existing(f"{var}_{source}_{season}_itrend_{yr_start}_{yr_end}.nc")
                if path is not None:
                    data[canonical_source] = xr.open_dataset(path)
                    found = True
                    break
            if found:
                break
    return data


def load_aimip_trend_data_for_season(var, season):
    out = {}
    season = season.lower()
    candidate_pairs = _unique_year_pairs(list(FALLBACK_YEAR_RANGES))
    for yr_start, yr_end in candidate_pairs:
        candidates = _glob_all(f"{var}_*_{season}_aimip_trend_clim_{yr_start}_{yr_end}.nc")
        for path in candidates:
            model = os.path.basename(path).replace(f"{var}_", "").replace(
                f"_{season}_aimip_trend_clim_{yr_start}_{yr_end}.nc", ""
            )
            if model not in out:
                out[model] = xr.open_dataset(path)
    return out


def load_domain_timeseries_data_for_season(var, hemisphere, season):
    """Load standard-source domain timeseries for a specific season/hemisphere."""
    data = {}
    season_suffix = season.lower()
    hemi_suffix = hemisphere.lower()
    for canonical_source in ["era5", "amip", "amip_piforcing", "ace2_37", "ace2_fixed", "ace2", "ngcm"]:
        for source in SOURCE_ALIASES.get(canonical_source, [canonical_source]):
            found = False
            year_pairs = list(FALLBACK_YEAR_RANGES)
            if canonical_source == "amip_piforcing":
                year_pairs.append((1981, 2015))
            for yr_start, yr_end in _unique_year_pairs(year_pairs):
                path = _first_existing("domain_timeseries", f"{var}_{source}_{season_suffix}_{hemi_suffix}_domain_timeseries_{yr_start}_{yr_end}.nc")
                if path is not None:
                    data[canonical_source] = xr.open_dataset(path)
                    found = True
                    break
            if found:
                break
    return data


def load_aimip_domain_timeseries_data_for_season(var, hemisphere, season):
    """Load AIMIP domain timeseries for a specific season/hemisphere."""
    out = {}
    season_suffix = season.lower()
    hemi_suffix = hemisphere.lower()
    candidate_pairs = _unique_year_pairs(list(FALLBACK_YEAR_RANGES))
    for yr_start, yr_end in candidate_pairs:
        candidates = _glob_all("domain_timeseries", f"{var}_*_{season_suffix}_{hemi_suffix}_aimip_domain_timeseries_{yr_start}_{yr_end}.nc")
        for path in candidates:
            base = os.path.basename(path)
            tail = f"_{season_suffix}_{hemi_suffix}_aimip_domain_timeseries_{yr_start}_{yr_end}.nc"
            model = base.replace(f"{var}_", "").replace(tail, "")
            if model not in out:
                out[model] = xr.open_dataset(path)
    return out


def _domain_metric_members(ds, var, dom_config):
    """Return domain-trend values keyed by member label from trend_clim dataset."""
    if ds is None or "slope" not in ds.data_vars:
        return {}

    field = ds["slope"]
    lat1, lat2, lev_range, _ = dom_config[var]
    val = _regional_metric(field, lat1, lat2, lev_range) * N_YEARS

    if "member_id" in val.dims:
        out = {}
        for mid in val["member_id"].values:
            arr = np.asarray(val.sel(member_id=mid).values, dtype=float).reshape(-1)
            arr = arr[np.isfinite(arr)]
            if arr.size > 0:
                out[str(mid)] = float(np.nanmean(arr))
        return out

    arr = np.asarray(val.values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {}
    return {"single": float(np.nanmean(arr))}


def _domain_metric_members_from_timeseries(ds):
    """Return domain-trend values keyed by member label from domain_timeseries dataset."""
    if ds is None or "timeseries" not in ds.data_vars:
        return {}

    y = _zonal_mean_if_lon(ds["timeseries"])
    y = y.sel(time=slice(START_YEAR, END_YEAR))

    if "member_id" in y.dims:
        out = {}
        for mid in y["member_id"].values:
            vals = _member_trends_from_timeseries(
                y.sel(member_id=mid), start_year=START_YEAR, end_year=END_YEAR
            )
            if vals.size > 0:
                out[str(mid)] = float(np.nanmean(vals))
        return out

    vals = _member_trends_from_timeseries(y, start_year=START_YEAR, end_year=END_YEAR)
    if vals.size == 0:
        return {}
    return {"single": float(np.nanmean(vals))}


def _pair_member_metrics(x_members, y_members):
    """Pair x/y member dictionaries into aligned member-wise points."""
    if not x_members or not y_members:
        return []

    x_keys = set(x_members.keys())
    y_keys = set(y_members.keys())
    common = sorted(x_keys & y_keys)
    if common:
        return [(k, x_members[k], y_members[k]) for k in common]

    if len(x_members) == 1:
        x_val = next(iter(x_members.values()))
        return [(k, x_val, y_members[k]) for k in sorted(y_members.keys())]

    if len(y_members) == 1:
        y_val = next(iter(y_members.values()))
        return [(k, x_members[k], y_val) for k in sorted(x_members.keys())]

    return []


def _resolve_model_style(name):
    """Return canonical color key and display label for standard/AIMIP model names."""
    key = name
    if isinstance(name, str) and name.startswith("aimip_"):
        key = name[len("aimip_"):]

    if key == "ERA5":
        color_key = "era5"
        label = "ERA5"
    else:
        color_key = key
        label = DISPLAY_NAME_MAP.get(key, key)

    color = MODEL_COLORS.get(color_key)
    return color, label


def _resolve_marker(name, is_era5):
    """Marker policy: ERA5 star, AIMIP square, non-AIMIP ngcm/ace2_37 diamond, else circle."""
    if is_era5:
        return "*"
    if isinstance(name, str) and name.startswith("aimip_"):
        return "s"
    if name in {"ngcm", "ace2_37", "ace2_fixed"}:
        return "d"
    return "o"


def _extract_group_xy(points, matcher):
    """Return Nx2 finite array for points satisfying matcher(name, is_era5)."""
    rows = []
    for name, x_val, y_val, is_era5 in points:
        if matcher(name, is_era5) and np.isfinite(x_val) and np.isfinite(y_val):
            rows.append((float(x_val), float(y_val)))
    if not rows:
        return np.empty((0, 2), dtype=float)
    return np.asarray(rows, dtype=float)


def _add_mahalanobis_ellipse(ax, xy, *, chi2_value=9.21034037197618, **ellipse_kwargs):
    """Add a 2D Mahalanobis-distance confidence ellipse to ax.

    chi2_value defaults to the 99% quantile of chi-square(df=2).
    """
    if xy.shape[0] < 3:
        return None

    center = np.nanmean(xy, axis=0)
    cov = np.cov(xy, rowvar=False)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return None

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    if np.any(eigvals <= 0):
        return None

    width, height = 2.0 * np.sqrt(eigvals * chi2_value)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

    ellipse = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        fill=False,
        **ellipse_kwargs,
    )
    ax.add_patch(ellipse)
    return ellipse


def _add_requested_ellipses(ax, points):
    """Draw requested 99% Mahalanobis ellipses for key ensembles."""
    ellipse_specs = [
        (
            lambda name, is_era5: name == "AMIP",
            {"edgecolor": "0.80", "linewidth": 1.8, "linestyle": "-", "zorder": 1},
        ),
        (
            lambda name, is_era5: name == "ace2_37",
            {"edgecolor": "0.65", "linewidth": 1.8, "linestyle": "--", "zorder": 1},
        ),
        (
            lambda name, is_era5: name == "ngcm",
            {"edgecolor": "0.45", "linewidth": 1.8, "linestyle": ":", "zorder": 1},
        ),
        (
            lambda name, is_era5: isinstance(name, str) and name.startswith("aimip_"),
            {"edgecolor": "0.25", "linewidth": 2.0, "linestyle": "-", "zorder": 2},
        ),
    ]

    ellipses = []
    for matcher, style in ellipse_specs:
        xy = _extract_group_xy(points, matcher)
        # ellipse = _add_mahalanobis_ellipse(ax, xy, **style)
        # if ellipse is not None:
        #     ellipses.append((ellipse, xy))
    return ellipses


def _compute_points_for_domain(season, hemisphere, dom_config):
    del hemisphere  # Domain trends here are derived from slope fields, not domain_timeseries files.

    ta_std_trend = load_trend_clim_data_for_season("ta", season)
    ua_std_trend = load_trend_clim_data_for_season("ua", season)
    ta_std_itrend = load_itrend_data_for_season("ta", season)
    ua_std_itrend = load_itrend_data_for_season("ua", season)
    ta_std = load_trend_clim_data_for_season("ta", season)
    ua_std = load_trend_clim_data_for_season("ua", season)
    ta_aimip = load_aimip_trend_data_for_season("ta", season)
    ua_aimip = load_aimip_trend_data_for_season("ua", season)

    points = []

    # ERA5 reference from trend_clim, matching the reference Figure 1 logic.
    x_members = _domain_metric_members(ta_std_trend.get("era5"), "ta", dom_config)
    y_members = _domain_metric_members(ua_std_trend.get("era5"), "ua", dom_config)
    for _, x_val, y_val in _pair_member_metrics(x_members, y_members):
        if np.isfinite(x_val) and np.isfinite(y_val):
            points.append(("ERA5", x_val, y_val, True))

    # Standard model spreads from itrend slope fields.
    std_models = [
        ("AMIP", "amip"),
        ("AMIP-piForcing", "amip_piforcing"),
        ("ace2_37", "ace2_37"),
        ("ace2_fixed", "ace2_fixed"),
        ("ngcm", "ngcm"),
    ]
    for label, key in std_models:
        x_members = _domain_metric_members(ta_std_itrend.get(key), "ta", dom_config)
        y_members = _domain_metric_members(ua_std_itrend.get(key), "ua", dom_config)

        # Conservative fallback when itrend is unavailable.
        if not x_members:
            x_members = _domain_metric_members(ta_std.get(key), "ta", dom_config)
        if not y_members:
            y_members = _domain_metric_members(ua_std.get(key), "ua", dom_config)

        for _, x_val, y_val in _pair_member_metrics(x_members, y_members):
            if np.isfinite(x_val) and np.isfinite(y_val):
                points.append((label, x_val, y_val, False))

    # AIMIP model spreads from aimip_trend_clim slope fields.
    common_aimip_models = sorted(set(ta_aimip.keys()) & set(ua_aimip.keys()))
    for model in common_aimip_models:
        x_members = _domain_metric_members(ta_aimip.get(model), "ta", dom_config)
        y_members = _domain_metric_members(ua_aimip.get(model), "ua", dom_config)

        for _, x_val, y_val in _pair_member_metrics(x_members, y_members):
            if np.isfinite(x_val) and np.isfinite(y_val):
                points.append((f"aimip_{model}", x_val, y_val, False))

    return points


def _fmt_lat(lat_tuple):
    """Format a (lo, hi) lat tuple as e.g. '0–20°N' or '20–40°S'."""
    lo, hi = lat_tuple
    if lo < 0 or hi < 0:
        return f"{abs(lo)}–{abs(hi)}°S"
    return f"{lo}–{hi}°N"


def _build_axis_label(dom_cfg, var, unit, n_years):
    """Build an axis label including lat1, lat2, and pressure range."""
    lat1, lat2, lev_range, _ = dom_cfg[var]
    lat_str = f"({_fmt_lat(lat1)}) − ({_fmt_lat(lat2)})"
    lev_str = f"{lev_range[0]}–{lev_range[1]} hPa"
    if var == "ua":
        lev_str = f"500 hPa"
    elif var == "ta":
        if lev_range[0] == 200:
            lev_str = f"250 hPa"
        else:
            lev_str = f"150 hPa"
    return f"Δ{var.upper()[0]} [{lat_str}, {lev_str}]\n({unit} / {n_years} yr)"


def _plot_domain_scatter(ax, points, title, panel_label, show_xlabel, show_ylabel, dom_cfg=None):
    ellipse_data = _add_requested_ellipses(ax, points)

    for name, x, y, is_era5 in points:
        color, _ = _resolve_model_style(name)
        marker = _resolve_marker(name, is_era5)
        size = 200 if is_era5 else 50
        if is_era5:
            zorder = 10
        elif isinstance(name, str) and name.endswith("HRD"):
            zorder = 6
        elif isinstance(name, str) and name.startswith("aimip_"):
            zorder = 7
        elif isinstance(name, str) and name in {"AMIP-piForcing"}:
            zorder = 6
        else: 
            zorder = 5
        edge = None if name == "AMIP" or name == 'ace2_37' or name == 'ngcm' else "k"
        alpha = 0.6 if name == 'ace2_37' or name == 'ace2_fixed' or name == 'ngcm' else 1.0
        lw = 0.8 if is_era5 else 0.5
        ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors=edge, linewidths=lw, alpha=alpha, zorder=zorder)

    ax.axhline(0.0, color="0.35", lw=0.8, ls="--")
    ax.axvline(0.0, color="0.35", lw=0.8, ls="--")
    ax.grid(alpha=0.25, linestyle=":")
    ax.set_title(title, fontsize=12, weight="bold")
    if show_xlabel:
        if dom_cfg is not None:
            ax.set_xlabel(_build_axis_label(dom_cfg, "ta", "K", N_YEARS))
        else:
            ax.set_xlabel(f"ΔT domain trend (K {N_YEARS} $\mathrm{{yr^{{-1}}}}$)", fontsize=12)
    if show_ylabel:
        if dom_cfg is not None:
            ax.set_ylabel(_build_axis_label(dom_cfg, "ua", r"m s$^{-1}$", N_YEARS))
        else:
            ax.set_ylabel(f"ΔU domain trend (m s$^{{-1}}$ {N_YEARS} $\mathrm{{yr^{{-1}}}}$)", fontsize=12)
    ax.text(-0.08, 1.05, panel_label, transform=ax.transAxes, fontsize=14, weight="bold")

    if points or ellipse_data:
        xs = [p[1] for p in points]
        ys = [p[2] for p in points]
        for _, xy in ellipse_data:
            if xy.size:
                xs.extend(xy[:, 0].tolist())
                ys.extend(xy[:, 1].tolist())
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        xpad = max(0.1, 0.12 * (np.nanmax(xs) - np.nanmin(xs) + 1e-6))
        ypad = max(0.1, 0.12 * (np.nanmax(ys) - np.nanmin(ys) + 1e-6))
        ax.set_xlim(np.nanmin(xs) - xpad, np.nanmax(xs) + xpad)
        ax.set_ylim(np.nanmin(ys) - ypad, np.nanmax(ys) + ypad)


def _build_legend_handles(points):
    seen = set()
    handles = []
    for name, _, _, is_era5 in points:
        color, label = _resolve_model_style(name)
        if label in seen:
            continue
        seen.add(label)
        marker = _resolve_marker(name, is_era5)
        size = 11 if is_era5 else 7
        h = plt.Line2D(
            [], [], linestyle="None", marker=marker,
            markersize=size, markerfacecolor=color,
            markeredgecolor="k", markeredgewidth=0.6, label=label,
        )
        handles.append(h)
    return handles


def _print_dataset_xy_stats(points, panel_label, hemi, season):
    """Print x-y regression diagnostics per dataset for one scatter panel."""
    grouped = {}
    for name, x_val, y_val, _ in points:
        if not (np.isfinite(x_val) and np.isfinite(y_val)):
            continue
        grouped.setdefault(name, []).append((float(x_val), float(y_val)))

    print("\n" + "-" * 70)
    print(f"Panel {panel_label} ({hemi}, {season.upper()}): x-y dataset statistics")
    if linregress is None:
        print("Warning: scipy.stats.linregress unavailable; regression slope/r/p-value set to NA")
    print("dataset\tn\tr\tslope(y/x)\tp-value")

    for name in sorted(grouped.keys()):
        arr = np.asarray(grouped[name], dtype=float)
        n = arr.shape[0]
        label = DISPLAY_NAME_MAP.get(name.replace("aimip_", ""), name)

        if n < 2:
            print(f"{label}       \t{n}\tNA\tNA\tNA")
            continue

        if linregress is None:
            print(f"{label}       \t{n}\tNA\tNA\tNA")
            continue

        x = arr[:, 0]
        y = arr[:, 1]
        reg = linregress(x, y)
        print(
            f"{label}\t{n}\t{reg.rvalue:.3f}\t{reg.slope:.3f}\t{reg.pvalue:.3e}"
        )

    print("-" * 70)

def main():
    print("Loading processed trend products for scatter panels...")

    domain_cfg = {
        "NH": {
            "ta": ((0, 20), (40, 60), (200, 350), "NH ΔT"),
            "ua": ((40, 50), (20, 30), (450, 550), "NH ΔU"),
        },
        "SH": {
            "ta": ((-40, -20), (-80, -60), (125, 255), "SH ΔT"),
            "ua": ((-60, -50), (-40, -30), (450, 550), "SH ΔU"),
        },
    }

    panel_specs = [
        ("a", "NH", "djf", 0, 0),
        ("b", "NH", "jja", 0, 1),
        ("c", "SH", "djf", 1, 0),
        ("d", "SH", "jja", 1, 1),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 9.5))
    all_points = []
    for panel_label, hemi, season, r, c in panel_specs:
        pts = _compute_points_for_domain(season, hemi, domain_cfg[hemi])
        all_points.extend(pts)
        _print_dataset_xy_stats(pts, panel_label, hemi, season)
        title = f"{hemi}, {season.upper()} ({START_YEAR}-{END_YEAR})"
        _plot_domain_scatter(
            axes[r, c],
            pts,
            title,
            panel_label,
            show_xlabel=True,
            show_ylabel=True,
            dom_cfg=domain_cfg[hemi],
        )

    legend_handles = _build_legend_handles(all_points)
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="center left",
            ncol=6,
            frameon=False,
            fontsize=10,
            handletextpad=0.3,
            bbox_to_anchor=(-0.06, 0.12),
        )

    fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.22, wspace=0.35, hspace=0.3)

    output_file = os.path.join(
        OUTPUT_DIR, f"fig01_poleward_jet_shift_scatter_{START_YEAR}-{END_YEAR}.png"
    )
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved: {output_file}")

    output_file_pdf = output_file.replace(".png", "no_ellipses.pdf")
    plt.savefig(output_file_pdf, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved: {output_file_pdf}")

    plt.close()

    print("\n" + "=" * 70)
    print("Scatter figure complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
