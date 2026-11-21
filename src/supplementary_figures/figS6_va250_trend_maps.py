#!/usr/bin/env python
"""
Figure S5: JJA meridional wind (va) spatial trends at 250 hPa.
Uses processed trend products in data/plev_trends and selects 250 hPa with nearest matching.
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
import sys
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['hatch.linewidth'] = 0.4
mpl.rcParams['hatch.color'] = 'gray'
mpl.rcParams['figure.dpi'] = 300
mpl.rcParams['savefig.dpi'] = 300
mpl.rcParams['font.size'] = 7

from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io import shapereader
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr
from pattern_corr_sig import pattern_corr, CAPTION as CORR_CAPTION
from shapely.ops import unary_union
from shapely import vectorized
import utils.aimip_utils as aimip_utils

try:
    import xesmf as xe
    XESMF_AVAILABLE = True
except ImportError:
    XESMF_AVAILABLE = False

import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.8
mpl.rcParams['hatch.color'] = 'gray'

try:
    import easygems.remap as egr
    EASYGEMS_AVAILABLE = True
except ImportError:
    EASYGEMS_AVAILABLE = False
    print("Warning: easygems not available, cBottle remapping will be skipped")

BASE_DIR = paths.CTB_DIR
DATA_DIR = os.path.join(BASE_DIR, "data", "plev_trends")
# Shared output folder for the ACE2 panel-reordered figure set
# (fig01 jet shift ta/ua, figS5 va maps, fig12 ESWJ u250 maps). Kept separate
# from data/figures so the reordered panel set travels as one directory.
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "figures", "reordered_panels")
WITH_PC1_PANEL = "--with-pc1" in sys.argv  # 2026-10-16: PC1 violin (old panel m) off by default
os.makedirs(OUTPUT_DIR, exist_ok=True)

VAR = "va"
SEASON = "jja"
START_YEAR = 1981
END_YEAR = 2014
N_YEARS = END_YEAR - START_YEAR + 1

# Vertical and regional focus for this figure.
TARGET_PLEV_HPA = 250
DOMAIN_LON_MIN = -60
DOMAIN_LON_MAX = 120
DOMAIN_LAT_MIN = 20
DOMAIN_LAT_MAX = 80

# Optional model curation for plotting.
# - Set SELECTED_MODELS to None to plot all available models.
# - Set SELECTED_MODELS to a list of model names to plot only that subset.
# - MODEL_PLOT_ORDER controls panel ordering; models not listed are appended alphabetically.
SELECTED_MODELS = [
    "ERA5",
    "AMIP",
    "AMIP_PIFORCING",
    "NGCM",         # d — NeuralGCM (37-member)
    "NeuralGCM",    # e — NeuralGCM (AIMIP)
    "MD-1p5",       # f
    "ArchesWeather", # g
    "ArchesWeatherGen", # h
    "cBottle-1-3",  # i
    "ACE2-ERA5",    # j — ACE2-1-ERA5 (AIMIP)
    "ACE2_37",      # k — ACE2-ERA5 full forcing
    "ACE2_FIXED",   # l — ACE2-ERA5 fixed CO2
    # NeuralGCM-HRD excluded from map panels per figures_fixes.md
]

MODEL_PLOT_ORDER = [
    "ERA5",          # a
    "AMIP",          # b
    "AMIP_PIFORCING", # c
    "NGCM",          # d — NeuralGCM (37-member)
    "NeuralGCM",     # e — NeuralGCM (AIMIP)
    "MD-1p5",        # f
    "ArchesWeather",  # g
    "ArchesWeatherGen", # h
    "cBottle-1-3",   # i
    "ACE2-ERA5",     # j — ACE2-1-ERA5 (AIMIP)
    "ACE2_37",       # k — ACE2-ERA5 full forcing
    "ACE2_FIXED",    # l — ACE2-ERA5 fixed CO2
    "DLESyM",
]

MODEL_PLOT_NEW_ORDER = [
        "ERA5",

        "AMIP",
        "AMIP_PIFORCING",
        "NGCM",
        "NeuralGCM",
        "NeuralGCM-HRD",
        "MD-1p5",
        "ArchesWeather",
        "ArchesWeatherGen",
        "cBottle-1-3",
        "ACE2-ERA5",
        "ACE2_37",
        "ACE2_FIXED",
        "DLESyM",
    ]

# ---------------------------------------------------------------------------
# Violin panel helpers (panel m from va_mode1_maps_pc1_trend_violin_reordered)
# ---------------------------------------------------------------------------
EOF_INPUT_GLOB  = os.path.join(BASE_DIR, "data", "plev_trends", "va*eofs_pcs.nc")
ERA5_VTREND_PATH = os.path.join(BASE_DIR, "data", "plev_trends", "va_era5_jja_trend_clim_1981_2014.nc")
_TARGET_PLEV_PA = 25_000.0
_VIOLIN_KEY_MAP = {
    "era5": "ERA5", "amip": "AMIP", "amip_piforcing": "AMIP_PIFORCING",
    "ace2_37": "ACE2_37", "ace2_fixed": "ACE2_FIXED", "ngcm": "NGCM",
    "neuralgcm": "NeuralGCM", "neuralgcm-hrd": "NeuralGCM-HRD",
    "md-1p5": "MD-1p5", "ace2-era5": "ACE2-ERA5",
    "archesweather": "ArchesWeather", "archesweathergen": "ArchesWeatherGen",
    "cbottle-1-3": "cBottle-1-3", "dlesym": "DLESyM",
}
_VIOLIN_ORDER = [
    "ERA5", "AMIP", "AMIP_PIFORCING", "NGCM", "NeuralGCM", "NeuralGCM-HRD",
    "ACE2-ERA5", "ACE2_37", "ACE2_FIXED", "MD-1p5",
    "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3", "DLESyM",
]
_VIOLIN_DISPLAY = {
    "AMIP_PIFORCING": "AMIP-\npiForcing", "ACE2_37": "ACE2-\nERA5\n(full)",
    "ACE2_FIXED": "ACE2-\nERA5\n(fixed)", "ACE2-ERA5": "ACE2-\nERA5",
    "NGCM": "Neural\nGCM", "NeuralGCM": "Neural\nGCM\n(AIMIP)",
    "NeuralGCM-HRD": "Neural\nGCM-\nHRD",
    "ArchesWeather": "Arches\nWeather\n-V2", "ArchesWeatherGen": "Arches\nWeather\nGen-V2",
    "cBottle-1-3": "cBottle\n-1-3",
}
_VIOLIN_COLORS = {
    "ERA5": "k", "AMIP": "lightgray", "AMIP_PIFORCING": "#FF5CAA",
    "NGCM": "#EBAC23", "NeuralGCM": "#EBAC23", "NeuralGCM-HRD": "#B24502",
    "ACE2_37": "#008CF9", "ACE2_FIXED": "#5954D6", "ACE2-ERA5": "#00C6F8",
    "MD-1p5": "tab:orange", "ArchesWeather": "#EDC1F5",
    "ArchesWeatherGen": "#D163E6", "cBottle-1-3": "#00BBAD", "DLESyM": "#878500",
}
# 2026-11-04: colour-blind-safe palette, one colour per model in every figure (aimip_palette.py)
import sys as _sys
import aimip_palette  # noqa: E402
import matplotlib as _mpl  # noqa: E402
aimip_palette.recolor(_VIOLIN_COLORS, "s5")
_mpl.rcParams["legend.handlelength"] = aimip_palette.LEGEND_HANDLELENGTH


def _violin_dataset_key(nc_path):
    raw = os.path.basename(nc_path).replace("_eofs_pcs.nc", "").removeprefix("va_")
    raw = raw.replace("_jja_aimip_europe_vwind_eofs_1981_2014", "")
    raw = raw.replace("_jja_europe_vwind_eofs_1981_2014", "")
    return _VIOLIN_KEY_MAP.get(raw.lower(), raw)


def _pc_slope_decade(y, years):
    valid = np.isfinite(y) & np.isfinite(years)
    if valid.sum() < 3:
        return np.nan
    return float(np.polyfit(years[valid], y[valid], 1)[0] * 10.0)


def _load_era5_v250_trend():
    with xr.open_dataset(ERA5_VTREND_PATH) as ds:
        sl = ds["slope"]
        if "member_id" in sl.dims:
            sl = sl.mean("member_id")
        for lev_name in ("plev", "lev", "level"):
            if lev_name in sl.dims:
                lv = sl[lev_name].values
                tgt = _TARGET_PLEV_PA if np.nanmax(np.abs(lv)) > 2000 else _TARGET_PLEV_PA / 100.0
                sl = sl.sel({lev_name: tgt}, method="nearest").drop_vars(lev_name, errors="ignore")
                break
        if float(sl["lon"].max()) > 180:
            sl = sl.assign_coords(lon=(((sl["lon"] + 180) % 360) - 180)).sortby("lon")
        sl = sl.sortby("lat")
        return sl.load()


def _load_eof_pc1_trends(era5_v250):
    MAP_LAT = (20.0, 80.0)
    MAP_LON = (-60.0, 120.0)
    result = {}
    for nc_path in sorted(glob.glob(EOF_INPUT_GLOB)):
        key = _violin_dataset_key(nc_path)
        try:
            with xr.open_dataset(nc_path) as ds:
                if key in ("AMIP", "AMIP_PIFORCING"):   # 2026-10-12: same member screen as the maps
                    ds = screen_amip_members(ds, key + " PC1", var="pc")
                eof = ds["eof"]
                pc  = ds.get("pc", ds.get("pcs"))
                if pc is None:
                    continue
                if "member_id" in eof.dims:
                    eof = eof.mean("member_id")
                mode_dim    = next(d for d in eof.dims if "mode" in d.lower())
                pc_mode_dim = next(d for d in pc.dims  if "mode" in d.lower())
                eof0 = eof.isel({mode_dim: 0})
                pc0  = pc.isel({pc_mode_dim: 0})
                if "plev" in eof0.dims:
                    lv  = eof0["plev"].values
                    tgt = _TARGET_PLEV_PA if np.nanmax(np.abs(lv)) > 2000 else _TARGET_PLEV_PA / 100.0
                    eof0 = eof0.sel(plev=tgt, method="nearest").drop_vars("plev", errors="ignore")
                vmax = float(np.nanmax(np.abs(eof0.values))) if np.isfinite(eof0.values).any() else 0.0
                if vmax > 0:
                    eof0 = eof0 / vmax
                    pc0  = pc0 * vmax
                lat_dim = next(d for d in eof0.dims if "lat" in d.lower())
                lon_dim = next(d for d in eof0.dims if "lon" in d.lower())
                # Ensure (lat, lon) order before indexing
                eof0 = eof0.transpose(lat_dim, lon_dim)
                raw_lons = eof0[lon_dim].values
                std_lons = (raw_lons + 180) % 360 - 180 if raw_lons.max() > 180 else raw_lons
                era5_interp = era5_v250.interp(lat=eof0[lat_dim].values, lon=std_lons, method="linear")
                mask = (
                    (eof0[lat_dim].values >= MAP_LAT[0]) & (eof0[lat_dim].values <= MAP_LAT[1])
                )[:, None] & (
                    (std_lons >= MAP_LON[0]) & (std_lons <= MAP_LON[1])
                )[None, :]
                ef = eof0.values[mask]; er = era5_interp.values[mask]
                valid = np.isfinite(ef) & np.isfinite(er)
                if valid.sum() >= 5:
                    r = np.corrcoef(ef[valid], er[valid])[0, 1]
                    if np.isfinite(r) and r < 0:
                        pc0 = -pc0
                t = pc0["time"].values
                try:
                    years = pc0["time"].dt.year.values.astype(float)
                except AttributeError:
                    years = np.array([getattr(tt, "year", float(str(tt).split("-")[0])) for tt in t], dtype=float)
                if "member_id" in pc0.dims:
                    slopes = [_pc_slope_decade(np.asarray(pc0.sel(member_id=m).values, dtype=float), years)
                              for m in pc0["member_id"].values]
                    result[key] = np.array(slopes, dtype=float)
                else:
                    result[key] = np.array([_pc_slope_decade(np.asarray(pc0.values, dtype=float), years)],
                                           dtype=float)
        except Exception as e:
            print(f"  violin: {key}: skip ({e})")
    return result


def _draw_violin_panel(ax, trend_samples, panel_label,
                       ylabel="European wavetrain\nPC1 trend (m s$^{-1}$ decade$^{-1}$)",
                       title="European Wavetrain PC1 Trends (1981-2014)", keys=None,
                       sig=None, sig_label=None, marker_style=None):
    # keys: fixed category order/slots (e.g. shared across stacked panels); a
    # key with no data leaves an empty slot instead of shifting the others.
    # sig (2026-10-09): optional dict key -> boolean array aligned with
    # trend_samples[key]; True -> filled marker (current style), False -> open
    # marker (facecolor none, edgecolor = model colour). sig=None is unchanged.
    # marker_style (2026-10-09): None = model-coloured markers (default, unchanged);
    # "gray_sig" = grey edge ("0.4", lw 0.6) on every member, grey fill ("0.5", alpha 0.8)
    # where sig is True, no fill where False; "gray_open" = grey edge, no fill, for all.
    # "edge_sig" = grey edge on every member, fill = the violin colour where sig is True,
    # no fill where False; "edge_fill" = grey edge, violin-colour fill for all members.
    # sig_label: optional legend text for the filled marker (default none; the
    # filled/open meaning is stated in the captions).
    if keys is None:
        keys = [k for k in _VIOLIN_ORDER if k in trend_samples and k != "ERA5"
                and trend_samples[k].size and np.isfinite(trend_samples[k]).any()]
    empty = np.array([])
    vals   = [trend_samples.get(k, empty)[np.isfinite(trend_samples.get(k, empty))] for k in keys]
    if sig is not None:
        sigs = [np.asarray(sig.get(k, np.ones(trend_samples.get(k, empty).size, bool)),
                           dtype=bool)[np.isfinite(trend_samples.get(k, empty))] for k in keys]
    colors = [_VIOLIN_COLORS.get(k, "0.5") for k in keys]
    multi  = [i for i, v in enumerate(vals) if v.size > 1]
    if multi:
        vp = ax.violinplot([vals[i] for i in multi], positions=[i + 1 for i in multi],
                           showmeans=True, showextrema=False, showmedians=False, widths=0.7)
        for body, i in zip(vp["bodies"], multi):
            body.set_facecolor(colors[i]); body.set_edgecolor("k")
            body.set_linewidth(0.5); body.set_alpha(0.4)
        vp["cmeans"].set_color("k"); vp["cmeans"].set_linewidth(1.5)
    rng = np.random.default_rng(123)
    for i, (arr, c) in enumerate(zip(vals, colors), start=1):
        if arr.size == 0:
            continue
        x = rng.normal(i, 0.04, size=arr.size) if arr.size > 1 else np.array([i])
        if marker_style in ("edge_sig", "edge_fill"):
            sg = (np.ones(arr.size, bool) if marker_style == "edge_fill"
                  else (sigs[i - 1] if sig is not None else np.zeros(arr.size, bool)))
            if sg.any():
                ax.scatter(x[sg], arr[sg], facecolor=mpl.colors.to_rgba(c, 0.85),
                           edgecolor="0.4", linewidth=0.6, s=22, zorder=3)
            if (~sg).any():
                ax.scatter(x[~sg], arr[~sg], facecolor="none", edgecolor="0.4",
                           linewidth=0.6, s=22, zorder=3)
        elif marker_style in ("gray_sig", "gray_open"):
            sg = (sigs[i - 1] if (sig is not None and marker_style == "gray_sig")
                  else np.zeros(arr.size, bool))
            if sg.any():
                ax.scatter(x[sg], arr[sg], facecolor="0.5", alpha=0.8, edgecolor="0.4",
                           linewidth=0.6, s=22, zorder=3)
            if (~sg).any():
                ax.scatter(x[~sg], arr[~sg], facecolor="none", edgecolor="0.4",
                           linewidth=0.6, s=22, zorder=3)
        elif sig is None:
            ax.scatter(x, arr, color=c, alpha=0.55, edgecolor="k", linewidth=0.4, s=22, zorder=3)
        else:
            sg = sigs[i - 1]
            if sg.any():
                ax.scatter(x[sg], arr[sg], color=c, alpha=0.55, edgecolor="k", linewidth=0.4,
                           s=22, zorder=3)
            if (~sg).any():
                ax.scatter(x[~sg], arr[~sg], facecolor="none", edgecolor=c, alpha=0.9,
                           linewidth=0.9, s=22, zorder=3)
        if arr.size > 1:
            m  = float(np.nanmean(arr))
            lo = m - float(np.nanpercentile(arr, 5))
            hi = float(np.nanpercentile(arr, 95)) - m
            ax.errorbar(i, m, yerr=[[lo], [hi]], color="k", alpha=0.85,
                        lw=1.0, capsize=4, capthick=1.2, zorder=4)
    era5 = trend_samples.get("ERA5")
    if era5 is not None and era5.size:
        ax.axhline(float(np.nanmean(era5[np.isfinite(era5)])),
                   color="k", lw=1.6, alpha=0.85, label="ERA5", zorder=2)
        if sig_label is None:
            ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    if sig is not None and sig_label is not None:
        ax.scatter([], [], color="0.5", alpha=0.55, edgecolor="k", linewidth=0.4, s=22,
                   label=sig_label)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax.axhline(0.0, color="k", lw=0.8, ls=":", alpha=0.6)
    ax.set_xlim(0.5, len(keys) + 0.5)
    ax.set_xticks(np.arange(1, len(keys) + 1))
    ax.set_xticklabels([_VIOLIN_DISPLAY.get(k, k) for k in keys], fontsize=8.5)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.grid(axis="y", alpha=0.3, ls=":")
    ax.text(-0.045, 1.04, panel_label, transform=ax.transAxes, fontsize=11, weight="bold")
# ---------------------------------------------------------------------------


def _curate_model_names(data, selected_models=None, model_plot_order=None):
    available = list(data.keys())
    if selected_models is None:
        selected = available
    else:
        selected_set = set(selected_models)
        selected = [name for name in available if name in selected_set]
        missing = [name for name in selected_models if name not in data]
        if missing:
            print(f"Warning: requested models not found and will be skipped: {missing}")

    if model_plot_order is None:
        return sorted(selected)

    selected_set = set(selected)
    ordered = [name for name in model_plot_order if name in selected_set]
    leftovers = sorted([name for name in selected if name not in set(model_plot_order)])
    return ordered + leftovers


def build_diverging_cmap(cmap_neg, cmap_pos):
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    white = np.ones((20, 4))
    return LinearSegmentedColormap.from_list("custom_div", np.vstack((colors2, white, colors1)))


def _get_name(da, candidates):
    for c in candidates:
        if c in da.coords or c in da.dims:
            return c
    for d in da.dims:
        for c in candidates:
            if c in d.lower():
                return d
    return None  # Return None instead of raising error


def _is_healpix(ds):
    """Check if dataset uses healpix grid (like cBottle)"""
    has_latlon = (_get_name(ds, ["lat", "latitude"]) is not None and
                  _get_name(ds, ["lon", "longitude"]) is not None)
    if has_latlon:
        return False

    healpix_tokens = ("cell", "ncell", "ncol", "face", "vertex", "pix", "i")
    for dim in ds.dims:
        d = dim.lower()
        if any(tok in d for tok in healpix_tokens):
            return True
    return False


def _find_coord_like(ds, names):
    for name in names:
        if name in ds.coords:
            return ds[name]
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None


def _remap_healpix_to_latlon(ds, var_name=None):
    """Remap healpix data to regular lat/lon grid, handling time dimension if present"""
    if not EASYGEMS_AVAILABLE:
        print(f"  Cannot remap healpix data: easygems not installed")
        return None
    
    try:
        if var_name is None or var_name not in ds.data_vars:
            for v in ["slope", "polyfit_coefficients", "tas", "trend"]:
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
            
        member_coord = None
        if 'member_id' in data.dims:
            member_coord = data['member_id'].values
        
        # Create target lat/lon grid
        target_lon = np.arange(-180, 180, 1.0)
        target_lat = np.arange(-89.5, 90.0, 1.0)
        lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)
        
        src_lon = _find_coord_like(ds, ["longitude", "lon", "clon"])
        src_lat = _find_coord_like(ds, ["latitude", "lat", "clat"])
        if src_lon is None or src_lat is None:
            print(f"  Cannot find longitude/latitude in dataset")
            return None
        
        weights = egr.compute_weights_delaunay(
            points=(src_lon, src_lat),
            xi=(lon_grid.ravel(), lat_grid.ravel())
        )
        
        # Handle time/member dimensions if present.
        if 'member_id' in data.dims:
            member_remapped = []
            for midx in range(data.sizes['member_id']):
                data_m = data.isel(member_id=midx)
                if 'time' in data_m.dims:
                    time_coord = data_m['time'].values
                    remapped_t_list = []
                    for tidx in range(data_m.sizes['time']):
                        data_t = data_m.isel(time=tidx)
                        remapped_t = egr.apply_weights(data_t, **weights)
                        remapped_t_list.append(np.asarray(remapped_t).reshape(lat_grid.shape))
                    member_remapped.append(np.stack(remapped_t_list, axis=0))
                else:
                    remapped_m = egr.apply_weights(data_m, **weights)
                    member_remapped.append(np.asarray(remapped_m).reshape(lat_grid.shape))

            if 'time' in data.dims:
                remapped = np.stack(member_remapped, axis=0)
                remapped_da = xr.DataArray(
                    remapped,
                    coords={'member_id': member_coord, 'time': time_coord, 'lat': target_lat, 'lon': target_lon},
                    dims=['member_id', 'time', 'lat', 'lon']
                )
            else:
                remapped = np.stack(member_remapped, axis=0)
                remapped_da = xr.DataArray(
                    remapped,
                    coords={'member_id': member_coord, 'lat': target_lat, 'lon': target_lon},
                    dims=['member_id', 'lat', 'lon']
                )
        elif 'time' in data.dims:
            time_coord = data['time'].values
            remapped_list = []
            for tidx in range(data.sizes['time']):
                data_t = data.isel(time=tidx)
                remapped_t = egr.apply_weights(data_t, **weights)
                remapped_list.append(np.asarray(remapped_t))
            remapped = np.stack([arr.reshape(lat_grid.shape) for arr in remapped_list], axis=0)
            remapped_da = xr.DataArray(
                remapped,
                coords={'time': time_coord, 'lat': target_lat, 'lon': target_lon},
                dims=['time', 'lat', 'lon']
            )
        else:
            remapped = egr.apply_weights(data, **weights)
            remapped_2d = np.asarray(remapped).reshape(lat_grid.shape)
            remapped_da = xr.DataArray(
                remapped_2d,
                coords={'lat': target_lat, 'lon': target_lon},
                dims=['lat', 'lon']
            )
        
        # Create new dataset with proper variable name
        new_ds = xr.Dataset({var_name: remapped_da})
        
        # Handle p variable if present
        if 'p' in ds.data_vars:
            p_data = ds['p']
            if 'member_id' in p_data.dims:
                p_member_remapped = []
                for midx in range(p_data.sizes['member_id']):
                    p_m = p_data.isel(member_id=midx)
                    if 'time' in p_m.dims:
                        p_t_list = []
                        for tidx in range(p_m.sizes['time']):
                            p_t = p_m.isel(time=tidx)
                            p_remapped_t = egr.apply_weights(p_t, **weights)
                            p_t_list.append(np.asarray(p_remapped_t).reshape(lat_grid.shape))
                        p_member_remapped.append(np.stack(p_t_list, axis=0))
                    else:
                        p_remapped_m = egr.apply_weights(p_m, **weights)
                        p_member_remapped.append(np.asarray(p_remapped_m).reshape(lat_grid.shape))

                if 'time' in p_data.dims:
                    p_remapped = np.stack(p_member_remapped, axis=0)
                    new_ds['p'] = xr.DataArray(
                        p_remapped,
                        coords={'member_id': p_data['member_id'].values, 'time': p_data['time'].values, 'lat': target_lat, 'lon': target_lon},
                        dims=['member_id', 'time', 'lat', 'lon']
                    )
                else:
                    p_remapped = np.stack(p_member_remapped, axis=0)
                    new_ds['p'] = xr.DataArray(
                        p_remapped,
                        coords={'member_id': p_data['member_id'].values, 'lat': target_lat, 'lon': target_lon},
                        dims=['member_id', 'lat', 'lon']
                    )
            elif 'time' in p_data.dims:
                p_list = []
                for tidx in range(p_data.sizes['time']):
                    p_t = p_data.isel(time=tidx)
                    p_remapped_t = egr.apply_weights(p_t, **weights)
                    p_list.append(np.asarray(p_remapped_t))
                p_remapped = np.stack([arr.reshape(lat_grid.shape) for arr in p_list], axis=0)
                new_ds['p'] = xr.DataArray(
                    p_remapped,
                    coords={'time': p_data['time'].values, 'lat': target_lat, 'lon': target_lon},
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


def _detect_plot_var(ds):
    for v in ["slope", "polyfit_coefficients", "va", "trend"]:
        if v in ds.data_vars:
            arr = ds[v]
            if v == "polyfit_coefficients" and "degree" in arr.dims:
                arr = arr.sel(degree=1, drop=True)
            return arr
    if len(ds.data_vars) > 0:
        return ds[list(ds.data_vars)[0]]
    return None


def _target_grid_180x360():
    target_lon = np.arange(-179.5, 180.0, 1.0)
    target_lat = np.arange(-89.5, 90.0, 1.0)
    return xr.Dataset(
        {
            "lon": ("lon", target_lon),
            "lat": ("lat", target_lat),
        }
    )


def _select_250_hpa(da):
    """Select the nearest 250 hPa level if a vertical level dimension exists."""
    lev_name = _get_name(da, ["plev", "level", "lev"])
    if lev_name is None or lev_name not in da.dims:
        return da

    lev = da[lev_name]
    if float(lev.max()) > 2000:
        da = da.assign_coords({lev_name: lev / 100.0})
    return da.sel({lev_name: TARGET_PLEV_HPA}, method="nearest", drop=True)


def _prepare_regular_latlon(ds, title):
    work = ds
    main_var = _detect_plot_var(work)
    if main_var is None:
        raise ValueError("Could not find slope variable")

    keep_vars = [main_var.name]
    if "p" in work.data_vars and "p" not in keep_vars:
        keep_vars.append("p")
    work = work[keep_vars]

    if title == "DLESyM" or ({"face", "width", "height"}.issubset(work.dims) ):
        work = aimip_utils._add_latlon_to_dlesym(work)
        print(work)

    if title in ["cBottle", "cBottle-1-3"]:
        # Pre-select level and average members before remapping the unstructured grid.
        slope_raw = _detect_plot_var(work)
        slope_raw = _select_250_hpa(slope_raw)
        work_for_remap = xr.Dataset({main_var.name: slope_raw})
        if "p" in work.data_vars:
            p_raw = work["p"]
            p_raw = _select_250_hpa(p_raw)
            work_for_remap["p"] = p_raw
        print(f"  Remapping healpix data for {title}...")
        work = _remap_healpix_to_latlon(work_for_remap)
        if work is None:
            raise ValueError("Healpix remapping failed")
        slope = _detect_plot_var(work)
    else:
        slope = _detect_plot_var(work)
        slope = _select_250_hpa(slope)

    lat_name = _get_name(slope, ["lat", "latitude"])
    lon_name = _get_name(slope, ["lon", "longitude"])
    slope = slope.rename({lat_name: "lat", lon_name: "lon"}).sortby("lat")
    if slope["lon"].max() > 180:
        slope = slope.assign_coords({"lon": (((slope["lon"] + 180) % 360) - 180)}).sortby("lon")

    out = xr.Dataset({"slope": slope})
    if "p" in work.data_vars:
        p = work["p"]
        if title not in ["cBottle", "cBottle-1-3"]:
            p = _select_250_hpa(p)
        plat = _get_name(p, ["lat", "latitude"])
        plon = _get_name(p, ["lon", "longitude"])
        if plat is not None and plon is not None:
            p = p.rename({plat: "lat", plon: "lon"}).sortby("lat")
            if p["lon"].max() > 180:
                p = p.assign_coords({"lon": (((p["lon"] + 180) % 360) - 180)}).sortby("lon")
            out["p"] = p
    return out


def _regrid_to_180x360(ds_latlon, target_grid):
    reg_slope = xe.Regridder(ds_latlon[["slope"]], target_grid, "bilinear", periodic=True, ignore_degenerate=True)
    slope_rg = reg_slope(ds_latlon[["slope"]])["slope"]
    out = xr.Dataset({"slope": slope_rg})

    if "p" in ds_latlon.data_vars:
        reg_p = xe.Regridder(ds_latlon[["p"]], target_grid, "nearest_s2d", periodic=True, ignore_degenerate=True)
        out["p"] = reg_p(ds_latlon[["p"]])["p"]

    return out


def _build_land_mask_180x360(lat, lon):
    shpfilename = shapereader.natural_earth(resolution="110m", category="physical", name="land")
    geoms = list(shapereader.Reader(shpfilename).geometries())
    land_geom = unary_union(geoms)
    lon2d, lat2d = np.meshgrid(np.asarray(lon), np.asarray(lat))
    return vectorized.contains(land_geom, lon2d, lat2d) | vectorized.touches(land_geom, lon2d, lat2d)


def _safe_corr_with_era5_land_60s60n(model_name, model_slope, era5_slope):
    try:
        return _spatial_corr_land_60s60n(model_slope, era5_slope,  var=VAR, domain_bounds=(DOMAIN_LAT_MIN, DOMAIN_LAT_MAX, DOMAIN_LON_MIN, DOMAIN_LON_MAX), label=model_name)
    except Exception as e:
        print(f"  Warning: correlation failed for {model_name}: {e}")
        return np.nan, np.nan


def _safe_pairwise_corr_land_60s60n(name_a, slope_a, name_b, slope_b):
    try:
        return _spatial_corr_land_60s60n(slope_a, slope_b, var=VAR, domain_bounds=(DOMAIN_LAT_MIN, DOMAIN_LAT_MAX, DOMAIN_LON_MIN, DOMAIN_LON_MAX))
    except Exception as e:
        print(f"  Warning: pairwise correlation failed for {name_a} vs {name_b}: {e}")
        return np.nan, np.nan


def _spatial_corr_land_60s60n(slope_a, slope_b, var="tas", domain_bounds=None, label=None):
    """Compute spatial correlation, optionally restricted to a domain.
    
    Parameters:
    -----------
    var : str
        Variable name. Domain restriction only applies when var == 'va'.
    domain_bounds : tuple, optional
        (lat_min, lat_max, lon_min, lon_max) for domain restriction.
    """
    lat = np.asarray(slope_a["lat"].values)
    lon = np.asarray(slope_a["lon"].values)
    
    # Only apply domain restriction for va (meridional wind), which has a regional focus
    if var == "va" and domain_bounds is not None:
        lat_min, lat_max, lon_min, lon_max = domain_bounds
        lat_mask = (lat >= lat_min) & (lat <= lat_max)
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
    else:
        # Global correlation for other variables
        lat_mask = np.ones(lat.shape, dtype=bool)
        lon_mask = np.ones(lon.shape, dtype=bool)

    valid = (
        #land_mask
        lat_mask[:, None]
        & lon_mask[None, :]
        & np.isfinite(np.asarray(slope_a.values))
        & np.isfinite(np.asarray(slope_b.values))
    )

    if valid.sum() < 3:
        return np.nan, np.nan

    # n_eff-corrected p (pattern_corr_sig): raw-N pearsonr p is far too small
    # for spatially autocorrelated trend fields.
    A = np.where(valid, np.asarray(slope_a.values, float), np.nan)
    B = np.where(valid, np.asarray(slope_b.values, float), np.nan)
    r, p, n_eff, n = pattern_corr(A[lat_mask][:, lon_mask], B[lat_mask][:, lon_mask])
    if label is not None:
        print(f"  {label:18s} r={r:+.2f}  p={p:.3f}  n_eff={n_eff:.1f} of {n}")
    return float(r), float(p)


def _title_with_corr(name, r, p):
    if name == "ACE2":
        base = "ACE2-ERA5 (fixed CO2)"
    elif name == "ACE2_37":
        base = "ACE2-ERA5 (full forcing)"
    elif name == "ACE2-ERA5":
        base = "ACE2-1-ERA5"
    elif name == "ACE2_FIXED":
        base = "ACE2-ERA5 (fixed CO$_2$)"
    elif name == "AMIP_PIFORCING":
        base = "AMIP-piForcing"
    elif name == "NGCM":
        base = "NeuralGCM"
    elif name == "NeuralGCM":
        base = "NeuralGCM (AIMIP)"
    elif name == "ArchesWeather":
        base = "ArchesWeather-V2"
    elif name == "ArchesWeatherGen":
        base = "ArchesWeatherGen-V2"
    else:
        base = name

    if name in ["ERA5"]:
        return base
    else:
        if np.isfinite(r):
            star = "*" if (np.isfinite(p) and p < 0.05) else ""
            return f"{base}\n(r={r:.2f}{star})"
    return f"{base} (r=nan)"


def _display_name(name):
    mapping = {
        "AMIP_PIFORCING": "AMIP-piForcing",
        "ACE2_37": "ACE2-ERA5\n(full forcing)",
        "ACE2-ERA5": "ACE2-1-ERA5",
        "NGCM": "NeuralGCM",
        "NeuralGCM": "NeuralGCM (AIMIP)",
        "ArchesWeather": "ArchesWeather-V2",
        "ArchesWeatherGen": "ArchesWeatherGen-V2",
        "NeuralGCM-HRD": "NeuralGCM-HRD",
    }
    return mapping.get(name, name)


def _compute_pairwise_corr_matrix(summary_fields, ordered_names):
    n_names = len(ordered_names)
    corr_matrix = np.full((n_names, n_names), np.nan, dtype=float)

    for i, name_i in enumerate(ordered_names):
        for j, name_j in enumerate(ordered_names):
            if j < i:
                corr_matrix[i, j] = corr_matrix[j, i]
                continue

            r_val, _ = _safe_pairwise_corr_land_60s60n(
                name_i,
                summary_fields[name_i],
                name_j,
                summary_fields[name_j],
            )
            corr_matrix[i, j] = r_val
            corr_matrix[j, i] = r_val

    return corr_matrix


def _plot_pairwise_corr_matrix(ax, corr_matrix, ordered_names):
    if corr_matrix.size == 0:
        ax.text(0.5, 0.5, "No correlations available", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return None

    labels = [_display_name(name) for name in ordered_names]
    n_names = len(ordered_names)
    x_edges = np.arange(n_names + 1)
    y_edges = np.arange(n_names + 1)
    corr_matrix_masked = np.ma.masked_where(np.triu(np.ones_like(corr_matrix, dtype=bool), k=1), corr_matrix)

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        corr_matrix_masked,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        shading="flat",
        edgecolors="white",
        linewidth=0.6,
    )

    ax.set_xlim(0, n_names)
    ax.set_ylim(n_names, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n_names) + 0.5)
    ax.set_yticks(np.arange(n_names) + 0.5)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("European meridional wind trend spatial correlation", fontsize=10, weight="bold")

    for i in range(n_names):
        for j in range(i + 1):
            value = corr_matrix[i, j]
            if not np.isfinite(value):
                text = "nan"
                text_color = "black"
            else:
                text = f"{value:.2f}"
                text_color = "white" if abs(value) >= 0.6 else "black"
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=7, color=text_color)

    return mesh


# ---------------------------------------------------------------------------
# 2026-10-12: AMIP / AMIP-piForcing member screening for S7 (this script) and S8
# (figS7_va250_trend_maps_best_member.py imports it). run_f1.py keeps forcing variant f1 minus
# amip_member_filter.EXCLUDE_MEMBERS when the file is opened, but it applied neither
# plot_fig6_wavepath_profiles.EXCLUDE nor a test for empty members, so the 118-member f1 va
# ensemble still held 15 GISS-E2-1-G members with an all-NaN trend and the broken
# CESM2-WACCM-FV2_r2i1p1f1 run. This is the screen plot_va_jja_pattern_corr.load applies for
# Figure 5 and S9: keep a member only if it is f1, is not in wp.EXCLUDE or amf.EXCLUDE_MEMBERS,
# and its field is neither all-NaN nor all-zero. Counts are printed by model.
# ---------------------------------------------------------------------------
def screen_amip_members(ds, name, var="slope"):
    import amip_member_filter as amf
    from plot_fig6_wavepath_profiles import EXCLUDE as WP_EXCLUDE
    if "member_id" not in ds.dims:
        return ds
    labels = amf.labels_for(ds)
    if labels is None:
        raise ValueError(f"{name}: member labels unrecoverable; cannot screen members")
    field = ds[var]
    keep, dropped = [], []
    for i, lab in enumerate(labels):
        x = np.asarray(field.isel(member_id=i).values, dtype=float)
        if amf.forcing_index(lab) != 1:
            why = "not f1"
        elif lab in WP_EXCLUDE or amf.excluded(lab):
            why = "EXCLUDE"
        elif not np.isfinite(x).any():
            why = "all-NaN"
        elif np.nanmax(np.abs(x)) == 0:
            why = "all-zero"
        else:
            keep.append(i)
            continue
        dropped.append((lab, why))
    models = sorted({str(l).split("_")[0] for l in labels})
    print(f"  [screen] {name} ({var}): kept {len(keep)} of {len(labels)} members")
    for m in models:
        k = sum(1 for i in keep if str(labels[i]).split("_")[0] == m)
        d = [w for l, w in dropped if str(l).split("_")[0] == m]
        if d:
            why = ", ".join(f"{d.count(w)} {w}" for w in sorted(set(d)))
            print(f"    {m:<20} kept {k:>3}  dropped {len(d):>3} ({why})")
        else:
            print(f"    {m:<20} kept {k:>3}")
    out = ds.isel(member_id=keep)
    out.attrs["member_labels"] = ",".join(str(labels[i]) for i in keep)
    out.attrs["member_screen"] = ("f1, minus plot_fig6_wavepath_profiles.EXCLUDE and "
                                  "amip_member_filter.EXCLUDE_MEMBERS, minus all-NaN/all-zero fields")
    return out


def _standard_sources():
    out = {}
    source_candidates = {
        "ERA5": ["era5"],
        "AMIP": ["amip"],
        "AMIP_PIFORCING": ["amip_piforcing"],
        "ACE2_37": ["ace2_37"],
        "ACE2_FIXED": ["ace2_fixed"],
        "NGCM": ["ngcm"],
    }
    for display_name, candidates in source_candidates.items():
        loaded = False
        for src in candidates:
            p = os.path.join(DATA_DIR, f"{VAR}_{src}_{SEASON}_trend_clim_{START_YEAR}_{END_YEAR}.nc")
            print(p)
            if os.path.exists(p):
                try:
                    out[display_name] = xr.open_dataset(p)
                    if display_name in ("AMIP", "AMIP_PIFORCING"):   # 2026-10-12 member screen
                        out[display_name] = screen_amip_members(out[display_name], display_name)
                    loaded = True
                    break
                except Exception as e:
                    print(f"Error loading {src}: {e}")
        if not loaded:
            print(f"Warning: no baseline file found for {display_name} (tried: {candidates})")
    return out


def _aimip_sources():
    out = {}
    pattern = os.path.join(DATA_DIR, f"{VAR}_*_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc")
    for p in sorted(glob.glob(pattern)):
        base = os.path.basename(p)
        model = base.replace(f"{VAR}_", "").replace(f"_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc", "")
        try:
            out[model] = xr.open_dataset(p)
        except Exception as e:
            print(f"Error loading {model}: {e}")
    return out


def _plot_map(ax, ds, title, panel_label, cmap, era5_rank_mask=None, use_era5_p_stipple=False):
    try:
        slope_field = ds["slope"]
        if "member_id" in slope_field.dims:
            slope_field = slope_field.mean("member_id")
        slope = slope_field * 34 #N_YEARS
        lat = "lat"
        lon = "lon"

        if VAR == "huss":
            slope = slope * 1000
            vmax = 1.0
        elif VAR == "tas":
            vmax = 2.5
        elif VAR == "va":
            # vmax = np.nanpercentile(np.abs(slope.values), 95)
            # vmax = float(np.clip(vmax, 0.3, 4.0))
            vmax = 5.0
        else:
            vmax = np.nanpercentile(np.abs(slope.values), 95)
            vmax = float(np.clip(vmax, 0.3, 4.0))
        print(title, len(slope[lat]), len(slope[lon]))
        im = ax.contourf(
            slope[lon], slope[lat], slope.transpose(lat, lon).values,
            levels=np.arange(-np.round(vmax, 1), np.round(vmax, 1) + 0.01, vmax / 10),
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            extend="both",
        )

        if era5_rank_mask is not None:
            mask = era5_rank_mask
            if "member_id" in mask.dims:
                mask = mask.any("member_id")
            sig = xr.where(mask, 1.0, 0.0)
            ax.contourf(
                sig[lon], sig[lat], sig.transpose(lat, lon).values,
                levels=[0.5, 1.5],
                colors="none",
                hatches=["....."],
                transform=ccrs.PlateCarree(),
                alpha=0.0,
            )
        elif use_era5_p_stipple and "p" in ds.data_vars:
            p = ds["p"]
            if "member_id" in p.dims:
                p = p.mean("member_id")
            p = p.sortby(lat)
            if p[lon].max() > 180:
                p = p.assign_coords({lon: (((p[lon] + 180) % 360) - 180)}).sortby(lon)
            sig = xr.where(p < 0.05, 1.0, 0.0)
            ax.contourf(
                p[lon], p[lat], sig.transpose(lat, lon).values,
                levels=[0.5, 1.5],
                colors="none",
                hatches=["....."],
                transform=ccrs.PlateCarree(),
                alpha=0.0,
            )

        ax.coastlines(linewidth=0.6)
        # ax.add_feature(cfeature.BORDERS, linewidth=0.2, alpha=0.4)
        if VAR == "va":
            ax.set_extent([DOMAIN_LON_MIN, DOMAIN_LON_MAX, DOMAIN_LAT_MIN, DOMAIN_LAT_MAX], crs=ccrs.PlateCarree())
            ax.set_aspect(1.5)
        else:
            ax.set_global()
        ax.set_title(title, fontsize=11, weight="bold")
        ax.grid(axis="y", alpha=0.3, linestyle=":")

        ax.text(-0.08, 1.1, panel_label, transform=ax.transAxes, fontsize=12, weight="bold")
        return im
        
    except Exception as e:
        print(f"  Error plotting {title}: {e}")
        ax.text(0.5, 0.5, f"{title}\n(plot failed)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.text(-0.08, 1.1, panel_label, transform=ax.transAxes, fontsize=12, weight="bold")
        ax.axis('off')
        return None


def main():
    if not XESMF_AVAILABLE:
        raise ImportError("xesmf is required for this script. Install xesmf to run regridding and correlations.")

    data = {}
    data.update(_standard_sources())
    data.update(_aimip_sources())

    if not data:
        raise ValueError(f"No {VAR} files found for {SEASON} in {DATA_DIR}")

    names = _curate_model_names(
        data,
        selected_models=SELECTED_MODELS,
        model_plot_order=MODEL_PLOT_ORDER,
    )
    if not names:
        raise ValueError("No models selected for plotting after applying SELECTED_MODELS")

    target_grid = _target_grid_180x360()
    regridded = {}
    for name in names:
        print(f"Preparing + regridding {name} to 180x360...")
        ds_latlon = _prepare_regular_latlon(data[name], name)
        regridded[name] = _regrid_to_180x360(ds_latlon, target_grid)

    if "ERA5" not in regridded:
        raise ValueError("ERA5 is required to compute spatial correlations")

    corr_stats = {}
    summary_fields = {}
    era5_slope = regridded["ERA5"]["slope"]
    if "member_id" in era5_slope.dims:
        era5_slope = era5_slope.mean("member_id")

    era5_rank_masks = {}
    for name in names:
        if name == "ERA5":
            continue
        slope_model = regridded[name]["slope"]
        if "member_id" in slope_model.dims and slope_model.sizes.get("member_id", 0) >= 2:
            q05 = slope_model.quantile(0.05, dim="member_id", skipna=True)
            q95 = slope_model.quantile(0.95, dim="member_id", skipna=True)
            era5_rank_masks[name] = (era5_slope < q05) | (era5_slope > q95)
        else:
            era5_rank_masks[name] = None

    for name in names:
        # corr_member = {}
        model_slope = regridded[name]["slope"]
        if "member_id" in model_slope.dims:
            model_slope_mean = model_slope.mean("member_id")
        else:
            model_slope_mean = model_slope

        summary_fields[name] = model_slope_mean
        corr_stats[name] = _safe_corr_with_era5_land_60s60n(name, model_slope_mean, era5_slope)

        # if "member_id" in model_slope.dims and model_slope.sizes.get("member_id", 0) >= 2:
        #     corr_max = -1
        #     j = 0
        #     for i, member in enumerate(model_slope.coords.get("member_id", []).values):
        #         corr_member = _safe_corr_with_era5_land_60s60n(name, model_slope.sel(member_id=member), era5_slope)[0]
        #         if (corr_member) >= (corr_max):
        #             corr_max = corr_member
        #             j = i
        #     corr_stats[name] = _safe_corr_with_era5_land_60s60n(name, model_slope.isel(member_id=j), era5_slope)
        #     model_slope_mean = model_slope.isel(member_id=j) if "member_id" in model_slope.dims else model_slope
        # else:
        #     corr_stats[name] = _safe_corr_with_era5_land_60s60n(name, model_slope_mean, era5_slope)

    # has_era5_top_row = len(names) > 0 and names[0] == "ERA5"
    has_era5_top_row = False
    if has_era5_top_row:
        names_rest = names[1:]
        n_rest = len(names_rest)
        ncols = max(1, int(np.round(np.sqrt(max(n_rest, 1)))))
        nrows_rest = int(np.ceil(max(n_rest, 1) / ncols))
        nrows_total = 1 + nrows_rest
        fig = plt.figure(figsize=(8, 8))
        gs = GridSpec(
            nrows_total,
            ncols,
            figure=fig,
            left=0.04,
            right=0.94,
            top=0.94,
            bottom=0.08,
            wspace=0.12,
            hspace=0.12,
        )
    else:
        names_rest = names
        n = len(names_rest)
        ncols = max(1, int(np.round(np.sqrt(n))))
        nrows_rest = int(np.ceil(n / ncols))
        # Extra row at bottom for the PC1 violin panel (panel m) only with --with-pc1
        # (2026-10-16, user: panel m removed from the manuscript SI; Fig. 5b supersedes it).
        _extra = 1 if (WITH_PC1_PANEL and VAR == "va") else 0
        fig = plt.figure(figsize=(8, 8 + 3.5 * _extra))
        gs = GridSpec(
            nrows_rest + _extra,
            ncols,
            figure=fig,
            height_ratios=[1] * nrows_rest + [1.5] * _extra,
            left=0.04,
            right=0.94,
            top=0.93,
            bottom=0.06,
            wspace=0.12,
            hspace=0.20,
        )

    if VAR == "tas" or VAR == 'va':
        cmap = build_diverging_cmap("Blues", "OrRd")
    else:
        cmap = build_diverging_cmap("YlOrBr", "GnBu")
    panel_labels = "abcdefghijklmnopqrstuvwxyz"

    im = None
    successful_plots = []
    panel_idx = 0

    if has_era5_top_row:
        era5_name = names[0]
        ax = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
        print(f"Plotting {era5_name}...")
        r_val, p_val = corr_stats[era5_name]
        title = _title_with_corr(era5_name, r_val, p_val)
        result = _plot_map(
            ax,
            regridded[era5_name],
            title,
            panel_labels[panel_idx],
            cmap,
            era5_rank_mask=None,
            use_era5_p_stipple=True,
        )
        panel_idx += 1
        if result is not None:
            im = result
            successful_plots.append(ax)

        for i, name in enumerate(names_rest):
            r, c = divmod(i, ncols)
            ax = fig.add_subplot(gs[r + 1, c], projection=ccrs.PlateCarree())
            print(f"Plotting {name}...")
            r_val, p_val = corr_stats[name]
            title = _title_with_corr(name, r_val, p_val)
            result = _plot_map(
                ax,
                regridded[name],
                title,
                panel_labels[panel_idx],
                cmap,
                era5_rank_mask=era5_rank_masks.get(name),
                use_era5_p_stipple=False,
            )
            panel_idx += 1
            if result is not None:
                im = result
                successful_plots.append(ax)

        for j in range(len(names_rest), nrows_rest * ncols):
            r, c = divmod(j, ncols)
            ax = fig.add_subplot(gs[r + 1, c])
            ax.axis("off")
    else:
        for i, name in enumerate(names_rest):
            r, c = divmod(i, ncols)
            ax = fig.add_subplot(gs[r, c], projection=ccrs.PlateCarree())
            print(f"Plotting {name}...")
            r_val, p_val = corr_stats[name]
            title = _title_with_corr(name, r_val, p_val)
            result = _plot_map(
                ax,
                regridded[name],
                title,
                panel_labels[panel_idx],
                cmap,
                era5_rank_mask=era5_rank_masks.get(name),
                use_era5_p_stipple=(name == "ERA5"),
            )
            xticks = np.arange(-60, 121, 30)
            yticks = np.arange(20, 81, 20)
            ax.set_xticks(xticks, crs=ccrs.PlateCarree())
            ax.set_yticks(yticks, crs=ccrs.PlateCarree())
            ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            show_lat_labels = (c == 0)  # show lat labels only on left column
            show_lon_labels = (r == nrows_rest - 1)  # show lon labels only on bottom row
            ax.tick_params(
                labelsize=9,
                width=0.4,
                length=2,
                labelleft=show_lat_labels,
                labelbottom=show_lon_labels,
                labelright=False,
                labeltop=False,
            )
            # For bottom-row panels, blank the rightmost lon label on non-last columns
            # and the leftmost on non-first columns to prevent inter-panel overlap.
            if show_lon_labels:
                lon_formatter = LongitudeFormatter(zero_direction_label=True)
                tick_labels = [lon_formatter(float(v)) for v in xticks]
                # if c > 0:
                    # tick_labels[0] = ""          # suppress 60W on non-first columns
                # if c < ncols - 1:
                    # tick_labels[-1] = ""         # suppress 120E on non-last columns
                if c == 1:
                    tick_labels[0] = ""          # suppress 60W on middle column
                    tick_labels[-1] = ""         # suppress 120E on middle column
                ax.set_xticklabels(tick_labels, fontsize=9)
            ax.gridlines(
                crs=ccrs.PlateCarree(),
                draw_labels=False,
                linewidth=0.4,
                color="0.4",
                alpha=0.6,
                linestyle="--",
                xlocs=xticks,
                ylocs=yticks,
            )

            panel_idx += 1
            if result is not None:
                im = result
                successful_plots.append(ax)

        for j in range(len(names_rest), nrows_rest * ncols):
            r, c = divmod(j, ncols)
            ax = fig.add_subplot(gs[r, c])
            ax.axis("off")

    # Add colorbar only if we have at least one successful plot
    if im is not None and successful_plots:
        cax = fig.add_axes([0.945, 0.30, 0.012, 0.55] if has_era5_top_row else [0.945, 0.36, 0.012, 0.50])
        cb = plt.colorbar(im, cax=cax, drawedges=True)
        if VAR == "tas":
            cb.set_label(f"2m Temperature trend (K / 34 yr)", fontsize=11)
        elif VAR == "va":
            cb.set_label(f"{SEASON.upper()} {TARGET_PLEV_HPA} hPa meridional wind trend (m s$^{{-1}}$ / {N_YEARS} yr)", fontsize=11)
        elif VAR == "huss":
            cb.set_label(f"{VAR.lower()} trend (g/kg / 34 yr)", fontsize=11)
        cb.ax.tick_params(labelsize=11)

    # Panel m: violin of PC1 trends (moved from va_mode1_maps_pc1_trend_violin_reordered)
    if not has_era5_top_row and VAR == "va" and WITH_PC1_PANEL:
        try:
            print("Loading ERA5 v250 trend for violin orientation ...")
            era5_v250 = _load_era5_v250_trend()
            print("Computing PC1 trends from EOF files ...")
            violin_trends = _load_eof_pc1_trends(era5_v250)
            if violin_trends:
                ax_violin = fig.add_subplot(gs[nrows_rest, :])
                _draw_violin_panel(ax_violin, violin_trends, panel_labels[panel_idx])
            else:
                print("  No violin data available — skipping violin panel")
        except Exception as e:
            print(f"  Violin panel failed: {e}")

    out_png = os.path.join(OUTPUT_DIR, f"figS5_{VAR}_{SEASON}_{TARGET_PLEV_HPA}hPa_300E_120E_20_80N_spatial_trends_reordered.png")
    out_pdf = os.path.join(OUTPUT_DIR, f"figS5_{VAR}_{SEASON}_{TARGET_PLEV_HPA}hPa_300E_120E_20_80N_spatial_trends_reordered.pdf")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


    # Pairwise correlation matrix

    names = _curate_model_names(
        data,
        selected_models=SELECTED_MODELS,
        model_plot_order=MODEL_PLOT_NEW_ORDER,
    )
    if not names:
        raise ValueError("No models selected for plotting after applying SELECTED_MODELS")

    corr_matrix = _compute_pairwise_corr_matrix(summary_fields, names)
    fig_corr, ax_corr = plt.subplots(figsize=(max(7, 0.85 * len(names)), max(6, 0.75 * len(names))))
    corr_mesh = _plot_pairwise_corr_matrix(ax_corr, corr_matrix, names)
    if corr_mesh is not None:
        cb_corr = fig_corr.colorbar(corr_mesh, ax=ax_corr, shrink=0.9, pad=0.02)
        cb_corr.set_label("Spatial correlation", fontsize=8)
        cb_corr.ax.tick_params(labelsize=8)
    out_corr_png = os.path.join(OUTPUT_DIR, f"figS5_{VAR}_{SEASON}_{TARGET_PLEV_HPA}hPa_pairwise_spatialcorr_matrix.png")
    out_corr_pdf = os.path.join(OUTPUT_DIR, f"figS5_{VAR}_{SEASON}_{TARGET_PLEV_HPA}hPa_pairwise_spatialcorr_matrix.pdf")
    fig_corr.savefig(out_corr_png, dpi=300, bbox_inches="tight")
    fig_corr.savefig(out_corr_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig_corr)
    print(f"Saved: {out_corr_png}")
    print(f"Saved: {out_corr_pdf}")


if __name__ == "__main__":
    main()
