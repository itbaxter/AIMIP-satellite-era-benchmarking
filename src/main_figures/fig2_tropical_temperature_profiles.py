#!/usr/bin/env python
"""
Figure 3: Tropical Temperature Trends (20S-20N)

Four consolidated profile panels (a–d) + two violin-scatter rows (e: 250 hPa, f: 850 hPa).
Data read from the plev_trends directory produced by process_trends_main_new.py.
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
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import linregress as _linregress
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trend_sig_ar1 import ar1_trend_test  # noqa: E402

import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.5
mpl.rcParams['hatch.color'] = 'gray'
# mpl.rcParams['font.family'] = 'sans-serif'
# mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.size'] = 8
# ============================================================================
# Configuration
# ============================================================================

DATA_DIR = (
    "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/data/plev_trends/domain_timeseries"
)

BASE_DIR = paths.CTB_DIR
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEASON = "annual"
START_YEAR = 1981
END_YEAR = 2014
N_YEARS = END_YEAR - START_YEAR + 1

# Tropical domain
LAT_MIN = -20
LAT_MAX = 20

# Global font scale to match updated figure sizing.
FONT_SCALE = 1.15


def fs(size):
    return size * FONT_SCALE

# Set True to draw AIMIP models in profile panels (b–d) as mean scatter
# points with horizontal errorbars instead of lines + fill_betweenx.
AIMIP_SCATTER_PROFILES = True

# Labels that originate from AIMIP data files (used to split rendering path).
_AIMIP_LABELS = frozenset({
    "ACE2-1-ERA5-AIMIP",
    "NeuralGCM-AIMIP",
    "NeuralGCM-HRD",
    "ArchesWeather",
    "ArchesWeatherGen",
    "MD-1p5",
    "cBottle-1-3",
})

# ============================================================================
# Colour registry  (palette matched to fig4)
# ============================================================================

_PALETTE = [
    "#B80058",  # 0 — AMIP
    "#FF5CAA",  # 1 — AMIP-piForcing
    "#EBAC23",  # 2 — NeuralGCM
    "#B24502",  # 3 — NeuralGCM-HRD
    "#008CF9",  # 4 — ACE2-ERA5-37
    "#5954D6",  # 5 — ACE2-ERA5-fixed
    "#00C6F8",  # 6 — ACE2-ERA5-AIMIP
    "#EDC1F5",  # 7 — ArchesWeather
    "#D163E6",  # 8 — ArchesWeatherGen
    # "#00A76C",  # 7 — ArchesWeather
    # "#65FFC8",  # 8 — ArchesWeatherGen
    "#FEAE7C",  # 9 — MD-1p5
    "#00BBAD",  # 10 - cBottle-1-3
    # "#D163E6",  # 10 — cBottle-1-3
]

# 2026-10-09: colours follow Fig. 6 (figS6_va250_trend_maps._VIOLIN_COLORS) for every dataset
# except DLESyM (Fig. 1 colour): AMIP gray -> lightgray, NeuralGCM (37 members) gray -> #EBAC23
# (identical to NeuralGCM-AIMIP, as in Fig. 6), ACE2 fixed CO2 gray -> #5954D6, MD-1p5 -> tab:orange.
COLORS = {
    "ERA5":             "black",
    "AMIP":             "lightgray", #_PALETTE[0],
    "AMIP-piForcing":   _PALETTE[1],
    "NeuralGCM":        "#EBAC23",
    "NeuralGCM-AIMIP":  _PALETTE[2],
    "NeuralGCM-HRD":    _PALETTE[3],
    "ACE2-ERA5-37":     _PALETTE[4],
    "ACE2-ERA5-fixed":  "#5954D6", #_PALETTE[5],
    "ACE2-1-ERA5-AIMIP":  _PALETTE[6],
    "ArchesWeather":    _PALETTE[7],
    "ArchesWeatherGen": _PALETTE[8],
    "MD-1p5":           "tab:orange",
    "cBottle-1-3":      _PALETTE[10],
    "DLESyM":           "#878500",   # matches fig4_tas_land_sea_main_split
}
# 2026-11-04: colour-blind-safe palette, one colour per model in every figure (aimip_palette.py)
import sys as _sys
import aimip_palette  # noqa: E402
import matplotlib as _mpl  # noqa: E402
aimip_palette.recolor(COLORS, "fig2")
_mpl.rcParams["legend.handlelength"] = aimip_palette.LEGEND_HANDLELENGTH

LEGEND_DISPLAY = {
    "AMIP":             "AMIP",
    "AMIP-piForcing":   "AMIP\npiForcing",
    "NeuralGCM":       "NeuralGCM",
    "NeuralGCM-AIMIP":        "NeuralGCM\n(AIMIP)",
    "NeuralGCM-HRD":    "NeuralGCM-\nHRD",
    "ACE2-ERA5-37":     "ACE2-ERA5\n(full forcing)",
    "ACE2-ERA5-fixed":  "ACE2-ERA5\n(fixed CO2)",
    "ACE2-1-ERA5-AIMIP":  "ACE2-1-ERA5\n(AIMIP)",
    "MD-1p5":           "MD-1p5",
    "ArchesWeather":    "Arches\nWeather-V2",
    "ArchesWeatherGen": "Arches\nWeatherGen\n-V2",
    "cBottle-1-3":      "cBottle-1-3",
    "DLESyM":           "DLESyM",
}

# Short display labels used on the violin x-axis
TICK_DISPLAY = {
    "AMIP":             "AMIP",
    "AMIP-piForcing":   "AMIP\npiForcing",
    "NeuralGCM":       "Neural\nGCM",
    "NeuralGCM-AIMIP":        "Neural\nGCM\n(AIMIP)",
    "NeuralGCM-HRD":    "Neural\nGCM-HRD",
    "ACE2-ERA5-37":     "ACE2-\nERA5\n(full\nforcing)",
    "ACE2-ERA5-fixed":  "ACE2-\nERA5\n(fixed\nCO2)",
    "ACE2-1-ERA5-AIMIP":  "ACE2-1-\nERA5\n(AIMIP)",
    "MD-1p5":           "MD-1p5",
    "ArchesWeather":    "Arches\nWeather\n-V2",
    "ArchesWeatherGen": "Arches\nWeather\nGen-V2",
    "cBottle-1-3":      "cBottle-1-3",
}

LEGEND_POS = {
    "Physics-based\nmodels": "lower right",
    "Hybrid Models": "upper right",
    "ACE2-ERA5": "lower right",
    "AIMIP data\ndriven models": "upper right",
}

# Canonical ordering for violin x-axis
# Set from the CLI in main(). False reproduces the original published figure
# (12 categories, no DLESyM) in data/figures/; True adds DLESyM at 850 hPa with
# the fig4-panel-(e) bracket styling and writes to data/figures/reordered_panels/.
INCLUDE_DLESYM = False

VIOLIN_ORDER = [
    "AMIP", "AMIP-piForcing",
    "NeuralGCM", "NeuralGCM-AIMIP", "NeuralGCM-HRD",
    "ACE2-ERA5-37", "ACE2-ERA5-fixed", "ACE2-1-ERA5-AIMIP",
    "MD-1p5", "DLESyM", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3",
]

# ============================================================================
# Helpers
# ============================================================================

# ── DLESyM: 850 hPa only ─────────────────────────────────────────────────────
# DLESyM carries temperature at 850 hPa ONLY (cmortize_dlesym_1978.py:
# "only available at 850hPa level"), so it appears in panel f and not panel e.
# Files are HEALPix level 6 (12x64x64) with no lat/lon; the face/height/width
# layout is earth2grid XY(origin=N), established empirically -- that ordering
# gives corr(T, cos lat)=0.96 (tropics 290.7 K, poles 255.9 K) where NEST/RING
# give scrambled or inverted profiles, and puts 33.9% of cells in 20S-20N
# against sin(20 deg)=34.2% expected for an equal-area grid.
# HEALPix cells are equal area => UNWEIGHTED mean over selected cells.
DLESYM_DIR = "/project/tas1/AIMIP/data/DLESyM/ta/Amon/v20260406"
DLESYM_CACHE = os.path.join(BASE_DIR, "data", "figures", "dlesym_t850_trop_trend.json")


def _dlesym_t850_members():
    import json
    if os.path.exists(DLESYM_CACHE):
        return np.asarray(json.load(open(DLESYM_CACHE))["trends"], float)
    try:
        import glob as _glob
        from scipy import stats as _stats
        from earth2grid import healpix as _hpx
        from earth2grid.healpix import XY as _XY, Compass as _Compass
        g = _hpx.Grid(level=6, pixel_order=_XY(origin=_Compass.N))
        trop = np.abs(np.asarray(g.lat)) <= 20.0
        out = []
        for f in sorted(_glob.glob(f"{DLESYM_DIR}/*.nc")):
            d = xr.open_dataset(f, chunks={"time": 60})
            t = d["ta"].isel(plev=0).sel(time=slice(f"{START_YEAR}-01", f"{END_YEAR}-12"))
            ann = t.groupby("time.year").mean("time").compute()
            v = ann.values.reshape(ann.sizes["year"], -1)[:, trop].mean(axis=1)
            out.append(float(_stats.linregress(ann["year"].values.astype(float), v).slope * N_YEARS))
            d.close()
        os.makedirs(os.path.dirname(DLESYM_CACHE), exist_ok=True)
        json.dump({"trends": out, "units": f"K per {N_YEARS} yr", "level_hPa": 850},
                  open(DLESYM_CACHE, "w"), indent=1)
        return np.asarray(out, float)
    except Exception as e:
        print(f"  DLESyM unavailable: {e}")
        return np.array([])


DLESYM_SERIES = os.path.join(BASE_DIR, "data", "figures", "dlesym_t850_trop_series.json")


def _dlesym_t850_sig():
    """Member trend significance (AR(1) n_eff, p<0.05) for DLESyM T850, from the annual
    series cached by compute_dlesym_t850_trop_series.py, aligned with
    _dlesym_t850_members(). All True (filled) if the cache is missing."""
    import json
    tr = _dlesym_t850_members()
    if not os.path.exists(DLESYM_SERIES):
        print("  DLESyM series cache missing: markers drawn filled (no test)")
        return np.ones(tr.size, bool), np.full(tr.size, np.nan)
    c = json.load(open(DLESYM_SERIES))
    yrs = np.asarray(c["years"], float)
    res = [ar1_trend_test(np.asarray(v, float), yrs) for v in c["series"]]
    slopes = np.array([r[0] * N_YEARS for r in res])
    if not np.allclose(slopes, tr, rtol=1e-6):
        raise RuntimeError("DLESyM series cache does not reproduce the plotted trends")
    p = np.array([r[1] for r in res])
    return p < 0.05, p


def _get_coord_name(da, candidates):
    for candidate in candidates:
        if candidate in da.coords or candidate in da.dims:
            return candidate
    for dim in da.dims:
        for candidate in candidates:
            if candidate in dim.lower():
                return dim
    raise ValueError(f"Could not find coordinate among {candidates}")


def _normalise_plev(da, lev_name):
    """Convert Pa → hPa when max level value suggests Pa units."""
    lev = da[lev_name]
    if float(lev.max()) > 2000:
        da = da.assign_coords({lev_name: lev / 100.0})
    return da


def _load(fname):
    path = os.path.join(DATA_DIR, fname)
    return xr.open_dataset(path) if os.path.exists(path) else None


def _fname_baseline(var, suffix):
    # ta_ace2_37_annual_domain_ts_1981_2014.nc
    return f"{var}_{suffix}_{SEASON}_domain_ts_{START_YEAR}_{END_YEAR}.nc"


def _fname_aimip(var, model_id):
    # ta_ace2_37_annual_domain_ts_1981_2014.nc
    return f"{var}_{model_id}_{SEASON}_aimip_domain_ts_{START_YEAR}_{END_YEAR}.nc"


# ============================================================================
# Data loading — all labelled datasets in one dict
# ============================================================================

def load_all_ta():
    """Return {label: xr.Dataset} for every available ta product."""
    out = {}
    for label, suffix in [
        ("ERA5",            "era5"),
        ("AMIP",            "amip"),
        ("AMIP-piForcing",  "amip_piforcing"),
        ("ACE2-ERA5-37",    "ace2_37"),
        ("ACE2-ERA5-fixed", "ace2_fixed"),
        ("NeuralGCM",       "ngcm"),
    ]:
        ds = _load(_fname_baseline("ta", suffix))
        if ds is not None:
            out[label] = ds

    for label, model_id in [
        ("ACE2-1-ERA5-AIMIP",  "ACE2-ERA5"),
        ("NeuralGCM-AIMIP",        "NeuralGCM"),
        ("NeuralGCM-HRD",    "NeuralGCM-HRD"),
        ("ArchesWeather",    "ArchesWeather"),
        ("ArchesWeatherGen", "ArchesWeatherGen"),
        ("MD-1p5",           "MD-1p5"),
        ("cBottle-1-3",      "cBottle-1-3"),
    ]:
        ds = _load(_fname_aimip("ta", model_id))
        if ds is not None:
            out[label] = ds

    return out


# ============================================================================
# Tropical mean helpers
# ============================================================================

def tropical_mean(field, lat_min=LAT_MIN, lat_max=LAT_MAX):
    """Cosine latitude-weighted mean over [lat_min, lat_max]."""
    lat_name = _get_coord_name(field, ["latitude", "lat"])
    arr = field.sortby(lat_name)
    tropical = arr.sel({lat_name: slice(lat_min, lat_max)})
    weights = np.cos(np.deg2rad(tropical[lat_name]))
    return tropical.weighted(weights).mean(lat_name)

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


def _trop_profile(ds):
    """
    Return (mean, lo, hi, lev_name) as numpy arrays + string.
    lo/hi are min/max across member_id if present; equal to mean otherwise.
    Levels in hPa.
    """
    slope = linregress(ds["ta_domain_mean"], ds["time"], dim='time')['slope'] * N_YEARS
    lev_name = _get_coord_name(slope, ["level", "plev", "lev", "lev_p"])
    slope = _normalise_plev(slope, lev_name)
    trop = slope # tropical_mean(slope)
    lev_name = _get_coord_name(trop, ["level", "plev", "lev", "lev_p"])
    if "member_id" in trop.dims:
        mean = trop.mean("member_id")
        # 2026-10-11 (user): shading = 5th-95th percentile of the ensemble (was min-max)
        lo   = trop.quantile(0.05, dim="member_id").drop_vars("quantile")
        hi   = trop.quantile(0.95, dim="member_id").drop_vars("quantile")
    else:
        mean = lo = hi = trop

    return mean.values, lo.values, hi.values, mean[lev_name].values


def _trop_sig_at_lev(ds, pressure_level):
    """AR(1)-n_eff trend p<0.05 per member, aligned with _trop_vals_at_lev output
    (same series ta_domain_mean at the nearest level; same finite-slope filter)."""
    da = ds["ta_domain_mean"]
    lev_name = _get_coord_name(da, ["level", "plev", "lev", "lev_p", "pressure_level"])
    da = _normalise_plev(da, lev_name).sel({lev_name: pressure_level}, method="nearest")
    if "member_id" not in da.dims:
        da = da.expand_dims(member_id=[0])
    yrs = np.asarray(ds["time"].values, dtype=float)
    out_b, out_p, out_s = [], [], []
    for m in range(da.sizes["member_id"]):
        y = np.asarray(da.isel(member_id=m).transpose("time").values, dtype=float)
        b, p, _, _ = ar1_trend_test(y, yrs)
        slope = _linregress(yrs, y).slope * N_YEARS if np.all(np.isfinite(y)) else np.nan
        if np.isfinite(slope):
            out_b.append(slope); out_p.append(p); out_s.append(b * N_YEARS)
    if not np.allclose(out_b, out_s, rtol=1e-6):
        raise RuntimeError("significance series do not reproduce the plotted trends")
    out_p = np.asarray(out_p)
    return out_p < 0.05, out_p


def _trop_vals_at_lev(ds, pressure_level):
    """1-D finite numpy array of tropical mean trend at pressure_level."""
    slope = linregress(ds["ta_domain_mean"], ds["time"], dim='time')['slope']  * N_YEARS
    lev_name = _get_coord_name(slope, ["level", "plev", "lev", "lev_p"])
    slope = _normalise_plev(slope, lev_name)
    slope_at = slope.sel({lev_name: pressure_level}, method="nearest")
    trop = slope_at #tropical_mean(slope_at)
    vals = np.ravel(trop.values)
    return vals[np.isfinite(vals)]


# ============================================================================
# AIMIP scatter-profile helper
# ============================================================================

def plot_aimip_scatter_profiles(ax, aimip_datasets, offset_fraction=0.35):
    """
    Overlay AIMIP model profiles as mean scatter points with horizontal
    errorbars spanning the full member_id spread (min → max).

    Points are drawn only at the pressure levels present in each dataset.
    When multiple models are plotted together, a small y-offset is applied
    to prevent overlap, centred on the true level value.

    Parameters
    ----------
    ax : matplotlib Axes
        Profile panel (x = trend, y = pressure hPa, inverted).
    aimip_datasets : dict {label: xr.Dataset}
        AIMIP datasets, each expected to carry a member_id dimension.
        If member_id is absent the errorbars have zero length (dot only).
    offset_fraction : float
        Fraction of the median adjacent-level spacing used as the total
        spread of y-offsets across all models.
    """
    n_models = len(aimip_datasets)
    if n_models == 0:
        return

    labels = list(aimip_datasets.keys())

    # Gather (mean, lo, hi, lev) numpy arrays for every model
    model_data = {}
    for label, ds in aimip_datasets.items():
        mean, lo, hi, lev = _trop_profile(ds)
        model_data[label] = (mean, lo, hi, lev)

    # Estimate median level spacing from the union of all model levels
    all_levs = np.unique(np.concatenate([v[3] for v in model_data.values()]))
    print(all_levs)
    if all_levs.size > 7:
        median_spacing = np.median(np.diff(np.sort(all_levs)))*1.6
    else:
        median_spacing = 50.0  # hPa fallback

    # Evenly spaced y-offsets centred on 0
    if n_models == 1:
        y_offsets = np.array([0.0])
    else:
        y_offsets = (
            np.linspace(-0.5, 0.5, n_models) * offset_fraction * median_spacing
        )

    for i, label in enumerate(labels):
        mean, lo, hi, lev = model_data[label]
        color = COLORS.get(label, "tab:gray")
        # Apply offset then clamp so no point is pushed below 1000 hPa.
        lev_shifted = np.minimum(lev + y_offsets[i], 999.0)
        # lev_shifted = np.maximum(lev_shifted, 105.0) if lev <= 100.0 else lev_shifted  # also clamp above 100 hPa for aesthetics

        # Asymmetric horizontal errorbars centred on the ensemble mean
        xerr_lo = mean - lo   # distance below mean
        xerr_hi = hi - mean   # distance above mean

        ax.errorbar(
            mean,
            lev_shifted,
            xerr=np.array([xerr_lo, xerr_hi]),
            fmt="o",
            color=color,
            markersize=3,
            linewidth=1.2,
            capsize=3,
            capthick=1.2,
            label=LEGEND_DISPLAY.get(label, label),
            zorder=6,
        )


# ============================================================================
# Profile panel
# ============================================================================

def plot_profile_panel(ax, datasets, title, show_ylabel=True, show_xlabel=True, aimip_scatter=False):
    """
    datasets: dict {label: xr.Dataset}. ERA5 always plotted last (on top).
    Shading = min/max across member_id (or nothing for single-member).

    aimip_scatter : bool
        When True, datasets whose labels are in _AIMIP_LABELS are drawn via
        plot_aimip_scatter_profiles (mean dot + horizontal member-spread errorbars
        with n_models-aware y-offsets) instead of line + fill_betweenx.
    """
    if aimip_scatter:
        line_ds  = {k: v for k, v in datasets.items() if k not in _AIMIP_LABELS}
        aimip_ds = {k: v for k, v in datasets.items() if k in _AIMIP_LABELS}
    else:
        line_ds  = datasets
        aimip_ds = {}

    # non-ERA5 first so ERA5 line draws on top
    draw_order = [k for k in line_ds if k != "ERA5"] + (["ERA5"] if "ERA5" in line_ds else [])
    for label in draw_order:
        ds = line_ds[label]
        color = COLORS.get(label, "tab:gray")
        lw    = 1.5 if label == "ERA5" else 1.8
        zord  = 10  if label == "ERA5" else 5
        ls    = "k-" if label == "ERA5" else None

        print(label)
        mean, lo, hi, lev = _trop_profile(ds)
        print(mean)
        # 2026-10-11 (user): darker shading; light grey (AMIP) is drawn in mid grey so it stays visible
        shade = "0.55" if color in ("lightgray", "lightgrey", "silver") else color
        ax.fill_betweenx(lev, lo, hi, color=shade, alpha=0.35, linewidth=0)
        if ls:
            ax.plot(mean, lev, ls, linewidth=lw, label=LEGEND_DISPLAY.get(label, label), zorder=zord)
        else:
            line_c = "0.35" if color in ("lightgray", "lightgrey", "silver") else color   # visible on the grey band
            ax.plot(mean, lev, color=line_c, linewidth=lw, label=LEGEND_DISPLAY.get(label, label), zorder=zord)

    # AIMIP: offsets sized automatically to the number of models in this panel
    if aimip_ds:
        plot_aimip_scatter_profiles(ax, aimip_ds)

    ax.axvline(0, color="k", linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)
    ax.axhline(850, color="k", linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)
    ax.axhline(250, color="k", linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)
    ax.set_ylim([100, 1000])
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_yticks([100, 200, 250, 300, 400, 500, 600, 700, 850, 1000])
    ax.set_title(title, fontsize=fs(7), weight="bold")
    if show_ylabel:
        ax.set_ylabel("Pressure (hPa)", fontsize=fs(8))
        ax.set_yticklabels([100, 200, 250, 300, 400, 500, 600, 700, 850, 1000], fontsize=fs(7))
    else:
        ax.set_yticklabels([])
    if show_xlabel:
        ax.set_xlabel(f"T trend (K / {N_YEARS} yr)", fontsize=fs(8))
    ax.set_xlim(-0.1, 1.5)
    ax.set_xticks(np.arange(0., 1.51, 0.5))
    ax.set_xticklabels([0, 0.5, 1.0, 1.5], fontsize=fs(7))
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(fontsize=fs(6), frameon=True, framealpha=0.4, handlelength=0.7, loc=LEGEND_POS[title])


# ============================================================================
# Violin + scatter panel
# ============================================================================

def plot_violin_scatter(ax, all_data, pressure_level, show_ylabel=True):
    """
    Violin (≥4 members) + scatter + CI error bars per dataset.
    ERA5 drawn as a horizontal reference line.
    Aesthetics matched to fig4 (_plot_box).
    """
    rng = np.random.default_rng(42)
    items = []  # (xi, label, vals, color)
    sigs = {}   # label -> member trend p<0.05 (AR(1) n_eff); filled vs open markers
    xi = 1
    for label in VIOLIN_ORDER:
        if label == "DLESyM":
            if not INCLUDE_DLESYM:
                continue
            # 850 hPa is the only level this model has
            vals = (_dlesym_t850_members() if int(pressure_level) == 850
                    else np.array([]))
            sig = (_dlesym_t850_sig()[0] if int(pressure_level) == 850
                   else np.array([], bool))
        elif label not in all_data:
            continue
        else:
            vals = _trop_vals_at_lev(all_data[label], pressure_level)
            sig = _trop_sig_at_lev(all_data[label], pressure_level)[0]
        if vals.size == 0:
            continue
        if sig.size != vals.size:
            raise RuntimeError(f"{label}: significance flags not aligned with trends")
        print(f"    {pressure_level} hPa {label:<20} {int(sig.sum()):>3}/{sig.size} member trends p<0.05")
        items.append((xi, label, vals, COLORS.get(label, "0.5")))
        sigs[label] = sig
        xi += 1

    if not items:
        return

    # ── violin (≥4 members) ──────────────────────────────────────────────────
    violin_items = [(xi, vals, col) for xi, lbl, vals, col in items if vals.size >= 4]
    if violin_items:
        vp = ax.violinplot(
            [v for _, v, _ in violin_items],
            positions=[x for x, _, _ in violin_items],
            widths=0.7, showmeans=True, showextrema=False, showmedians=False,
        )
        for body, col in zip(vp["bodies"], [c for _, _, c in violin_items]):
            body.set_facecolor(col)
            body.set_edgecolor("k")
            body.set_linewidth(0.5)
            body.set_alpha(0.4)
        vp["cmeans"].set_color("k")
        vp["cmeans"].set_linewidth(1.0)

    # ── scatter + 5–95 % CI error bar ────────────────────────────────────────
    for xi, label, vals, color in items:
        x_jitter = rng.normal(xi, 0.04, size=vals.size)
        sg = sigs[label]
        # grey edge on all members; fill = violin colour if the member trend is
        # significant (p<0.05, AR(1) n_eff), no fill otherwise (2026-10-09)
        if sg.any():
            ax.scatter(x_jitter[sg], vals[sg], facecolor=mpl.colors.to_rgba(color, 0.85),
                       edgecolor="0.4", linewidths=0.6, s=20, zorder=7)
        if (~sg).any():
            ax.scatter(x_jitter[~sg], vals[~sg], facecolor="none",
                       edgecolor="0.4", linewidths=0.6, s=20, zorder=7)
        lo_err = np.mean(vals) - np.quantile(vals, 0.05)
        hi_err = np.quantile(vals, 0.95) - np.mean(vals)
        ax.errorbar(xi, np.mean(vals),
                    yerr=np.array([[lo_err], [hi_err]]),
                    color="k", alpha=0.8, linewidth=1.0,
                    capsize=5, capthick=1.0, zorder=8)

    # ── ERA5 reference line ──────────────────────────────────────────────────
    if "ERA5" in all_data:
        era5_vals = _trop_vals_at_lev(all_data["ERA5"], pressure_level)
        if era5_vals.size:
            ax.axhline(float(np.nanmean(era5_vals)), color="k",
                       linewidth=2.0, zorder=10, label="ERA5")
            _ep = _trop_sig_at_lev(all_data["ERA5"], pressure_level)[1]
            print(f"    {pressure_level} hPa ERA5 trend AR(1) n_eff p = {_ep[0]:.4g}")

    present_xs     = [x for x, _, _, _ in items]
    present_labels = [TICK_DISPLAY.get(lbl, lbl) for _, lbl, _, _ in items]
    n = len(present_xs)
    ax.set_xticks(np.arange(1, n + 1))
    ax.set_xticklabels(present_labels, rotation=0,
                       fontsize=fs(7) if n > 12 else fs(8))
    ax.set_xlim(0.5, n + 0.5)
    ax.axhline(0, color="k", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    if show_ylabel:
        ax.set_ylabel(f"T trend (K / {N_YEARS} yr)", fontsize=fs(8))
    ax.set_title(
        f"{pressure_level} hPa tropical mean (20°S–20°N)",
        fontsize=fs(8), weight="bold",
    )
    if "ERA5" in all_data:
        ax.legend(fontsize=fs(7), frameon=False, loc="upper right") if pressure_level == 250 else ax.legend(fontsize=fs(7), frameon=False, loc="lower left")


# ============================================================================
# Main figure
# ============================================================================

def main():
    global INCLUDE_DLESYM, OUTPUT_DIR
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-dlesym", action="store_true",
                    help="add DLESyM (850 hPa only) to panel f and write to "
                         "data/figures/reordered_panels/")
    INCLUDE_DLESYM = ap.parse_args().with_dlesym
    if INCLUDE_DLESYM:
        OUTPUT_DIR = os.path.join(BASE_DIR, "data", "figures", "reordered_panels")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"INCLUDE_DLESYM={INCLUDE_DLESYM}  ->  {OUTPUT_DIR}")
    print(f"Loading ta products from:\n  {DATA_DIR}\n", flush=True)
    all_data = load_all_ta()
    present = sorted(all_data)
    print(f"Loaded {len(present)} datasets: {present}\n")

    if "ERA5" not in all_data:
        print("WARNING: ERA5 not found — reference line will be absent.")

    # ── Layout: row 0 = 4 profile panels, rows 1–2 = violin-scatter ──────────
    fig = plt.figure(figsize=(8, 10))
    gs = GridSpec(
        3, 4, figure=fig,
        hspace=0.35, wspace=0.2,
        left=0.07, right=0.98, top=0.96, bottom=0.05,
        height_ratios=[2, 1, 1],
    )

    # ── Profile panels (a–d) ─────────────────────────────────────────────────
    panel_groups = [
        (
            "a", "Physics-based\nmodels",
            {k: all_data[k] for k in ["ERA5", "AMIP", "AMIP-piForcing"] if k in all_data},
        ),
        (
            "b", "Hybrid Models",
            {k: all_data[k] for k in ["ERA5", "NeuralGCM", "NeuralGCM-AIMIP", "NeuralGCM-HRD"] if k in all_data},
        ),
        (
            "c", "ACE2-ERA5",
            {k: all_data[k] for k in ["ERA5", "ACE2-ERA5-37", "ACE2-ERA5-fixed", "ACE2-1-ERA5-AIMIP"]
             if k in all_data},
        ),
        (
            "d", "AIMIP data\ndriven models",
            {k: all_data[k] for k in ["ERA5", "ArchesWeather", "ArchesWeatherGen",
                                       "MD-1p5", "cBottle-1-3"] if k in all_data},
        ),
    ]

    print("  Plotting profile panels (a–d)...", flush=True)
    for col, (panel_lbl, title, datasets) in enumerate(panel_groups):
        ax = fig.add_subplot(gs[0, col])
        ax.text(-0.1, 1.05, panel_lbl, transform=ax.transAxes,
            fontsize=fs(8), weight="bold")
        if datasets:
            plot_profile_panel(
                ax, datasets, title,
                show_ylabel=(col == 0),
                show_xlabel=True,
                aimip_scatter=(AIMIP_SCATTER_PROFILES and col > 0),
            )
        else:
            ax.text(0.5, 0.5, f"{title}\n(no data)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=fs(9))
            ax.set_title(title, fontsize=fs(8), weight="bold")

    # ── Violin-scatter rows (e: 250 hPa, f: 850 hPa) ────────────────────────
    ylims = {
        "jja": {250: (-0.1, 1.4), 850: (-0.1, 0.9)},
        "djf": {250: (-0.3, 2.5), 850: (-0.3, 2.0)},
        "annual": {250: (-0.05, 1.3), 850: (-0.1, 0.9)}
    }
    row_lims = ylims.get(SEASON, {250: (None, None), 850: (None, None)})

    print("  Plotting violin-scatter rows (e: 250 hPa, f: 850 hPa)...", flush=True)
    for row, (plev, panel_lbl) in enumerate([(250, "e"), (850, "f")], start=1):
        ax = fig.add_subplot(gs[row, :])
        ax.text(-0.02, 1.05, panel_lbl, transform=ax.transAxes,
            fontsize=fs(8), weight="bold")
        plot_violin_scatter(ax, all_data, plev, show_ylabel=True)
        lo, hi = row_lims.get(plev, (None, None))
        if lo is not None:
            ax.set_ylim(lo, hi)
        if row == 2:
            # (text, x, y_tip, y_text, widthB)
            if INCLUDE_DLESYM:
                # 13 categories; wording/lw matched to panel (e) of
                # aimip/version_01/fig1_land_temperature_trends.py.
                # widthB is in POINTS, not data units, so the reference values
                # cannot be copied verbatim -- they are retuned for this axis.
                specs = [
                    # 2026-10-12 (user): restacked so bracket labels no longer overlap; each bracket sits
                    # just above its own group's members and the SFNO label wraps onto two lines.
                    ('Physics-based\nmodels',        1.5, 0.60, 0.68, 4),
                    ('Hybrid models',                4.0, 0.66, 0.74, 6.5),
                    ('Neural Operator\n(SFNO)',    7.5, 0.54, 0.62, 8.6),
                    ('VAE +\nDiffusion',             9.0, 0.30, 0.34, 2),
                    ('CNN +\nGRU',                  10.0, 0.36, 0.44, 1.6),
                    ('2D+1D Attention\nTransformers', 11.5, 0.62, 0.70, 4),
                    ('Diffusion',                   12.5, 0.42, 0.48, 4),
                ]
                lw = 1.5
            else:
                specs = [
                    ('Physics-based\nmodels',        1.5, 0.60, 0.75, 4),
                    ('Hybrid models',                4.0, 0.62, 0.75, 6.5),
                    ('Neural Operator\n(SFNO)',     7.5, 0.45, 0.60, 9),
                    ('VAE +\nDiffusion',             9.0, 0.55, 0.70, 1.5),
                    ('2D+1D Attention\nTransformers', 10.5, 0.60, 0.75, 4),
                    ('Diffusion',                   11.5, 0.52, 0.67, 4),
                ]
                lw = 1.0
            for txt, x, y_tip, y_txt, wb in specs:
                ax.annotate(txt, xy=(x, y_tip), xytext=(x, y_txt),
                            xycoords='data', textcoords='data', fontsize=fs(8),
                            arrowprops=dict(arrowstyle=f'-[, widthB={wb}, lengthB=0.7',
                                            lw=lw, color='k'), ha='center')

    # ── Save ─────────────────────────────────────────────────────────────────
    for ext in ("png", "pdf"):
        out = os.path.join(
            OUTPUT_DIR,
            f"fig03_tropical_trends_{SEASON}_{START_YEAR}-{END_YEAR}.{ext}",
        )
        plt.savefig(out, dpi=300, bbox_inches="tight")
        print(f"  ✓ Saved: {out}")

    plt.close()
    print("\nFigure 3 complete.")


if __name__ == "__main__":
    main()

