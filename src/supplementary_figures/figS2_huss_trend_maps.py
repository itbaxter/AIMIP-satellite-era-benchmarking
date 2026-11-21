#!/usr/bin/env python
"""
Land moistening companion figure: huss (2 m specific humidity) annual spatial trend maps.

Styling matches plot_fig6_streamfunction_reordered.py:
  - Horizontal colorbar at bottom with explicit ticks
  - Robinson projection, central_longitude=210
  - add_cyclic_point to close the date-line gap
  - set_aspect(1.2) per panel
  - Panel title = bold model name + ERA5 spatial correlation on second line
  - N/A panels: axes off (no text)

Layout (3 rows × 3 cols) — models without huss output removed:
  Row 0: ERA5, AMIP, AMIP-piForcing
  Row 1: NeuralGCM (AIMIP), MD-1p5, cBottle-1-3
  Row 2: ACE2-ERA5 (full forcing 37-mem), ACE2-ERA5 (fixed CO₂), ACE2-1-ERA5
"""

from __future__ import annotations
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
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from cartopy.util import add_cyclic_point
from scipy.stats import pearsonr
from pattern_corr_sig import pattern_corr, CAPTION as CORR_CAPTION
import cartopy.crs as ccrs
import cartopy.feature as cfeature

mpl.rcParams["font.size"] = 9
mpl.rcParams["hatch.linewidth"] = 0.5
mpl.rcParams["hatch.color"]     = "gray"

SURFACE_TRENDS_DIR = os.path.join(
    "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends"
    "/scripts/aimip/data/surface_trends"
)
OUTPUT_DIR = os.path.join(
    "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends"
    "/scripts/ClimTrendBench/main/data/figures/ace2_fixed_djffix"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_YEAR = 1981
END_YEAR   = 2014
N_YEARS    = END_YEAR - START_YEAR + 1  # 34

PLOT_VMAX   = 1.0                                                 # g kg⁻¹ per 34 yr
PLOT_LEVELS = np.arange(-PLOT_VMAX, PLOT_VMAX + 0.001, PLOT_VMAX / 10.0)
CBAR_TICKS  = np.arange(-PLOT_VMAX, PLOT_VMAX + 0.001, 0.2)     # every 0.2 g/kg

# (panel_key, filename_or_None, display_name)
# Models without huss output are omitted entirely (no N/A placeholders).
PANELS = [
    # Row 0
    ("era5",           "huss_era5_annual_trend_clim_1981_2014.nc",                 "ERA5"),
    ("amip",           "huss_amip_f1_annual_trend_clim_1981_2014.nc",              "AMIP"),  # labelled f1 rebuild 2026-10-11
    ("amip_piforcing", "huss_amip_piForcing_f1_annual_trend_clim_1981_2014.nc",    "AMIP-piForcing"),  # labelled f1 rebuild 2026-10-11
    # Row 1 — NeuralGCM + MD + cBottle
    ("NeuralGCM",      "huss_NeuralGCM_annual_aimip_trend_clim_1981_2014.nc",      "NeuralGCM-AIMIP"),
    ("MD-1p5",         "huss_MD-1p5_annual_aimip_trend_clim_1981_2014.nc",         "MD-1p5"),
    ("cBottle-1-3",    "huss_cBottle-1-3_annual_aimip_trend_clim_1981_2014.nc",    "cBottle-1-3"),
    # Row 2 — ACE2
    ("ACE2-1-ERA5",    "huss_ACE2-1-ERA5_annual_aimip_trend_clim_1981_2014.nc",    "ACE2-1-ERA5"),
    ("ACE2-ERA5-full", "huss_ACE2-ERA5-37full_annual_trend_clim_1981_2014.nc",     "ACE2-ERA5\n(full forcing)"),
    ("ACE2-fixed",     "huss_ACE2-ERA5-fixedCO2_annual_trend_clim_1981_2014.nc",   "ACE2-ERA5\n(fixed CO₂)"),
]

N_COLS = 3
N_ROWS = len(PANELS) // N_COLS  # 4


def build_brown_blue_cmap():
    hex_nodes = [
        "#543005", "#8C510A", "#BF812D", "#DFC27D",
        "#FFFFFF", "#FFFFFF", "#FFFFFF",
        "#CCEBC5", "#7BCCC4", "#4EB3D3", "#2B8CBE", "#084081",
    ]
    positions = [0.00, 0.10, 0.22, 0.38, 0.44, 0.50, 0.56, 0.62, 0.72, 0.82, 0.91, 1.00]
    rgb = [tuple(int(h.lstrip("#")[i:i+2], 16) / 255 for i in (0, 2, 4)) for h in hex_nodes]
    return LinearSegmentedColormap.from_list("brown_blue", list(zip(positions, rgb)), N=256)


HUSS_CMAP = build_brown_blue_cmap()


def _get_name(da, candidates):
    for c in candidates:
        if c in da.coords or c in da.dims:
            return c
    for d in da.dims:
        for c in candidates:
            if c in d.lower():
                return d
    return None


def load_slope(fname: str) -> xr.DataArray | None:
    path = os.path.join(SURFACE_TRENDS_DIR, fname)
    if not os.path.exists(path):
        print(f"  NOT FOUND: {path}")
        return None
    ds = xr.open_dataset(path)
    slope = ds["slope"]
    if "member_id" in slope.dims:
        slope = slope.mean("member_id")
    if "time" in slope.dims:
        slope = slope.isel(time=0, drop=True)
    # Units → g/kg per 34 yr
    slope = slope * 1e3 * N_YEARS
    lat_name = _get_name(slope, ["lat", "latitude"])
    lon_name = _get_name(slope, ["lon", "longitude"])
    slope = slope.sortby(lat_name).rename({lat_name: "lat", lon_name: "lon"})
    if float(slope["lon"].max()) > 180:
        slope = slope.assign_coords(
            lon=(((slope["lon"] + 180) % 360) - 180)
        ).sortby("lon")
    return slope


def load_pval(fname: str) -> xr.DataArray | None:
    path = os.path.join(SURFACE_TRENDS_DIR, fname)
    if not os.path.exists(path):
        return None
    ds = xr.open_dataset(path)
    if "p" not in ds:
        return None
    p = ds["p"]
    if "member_id" in p.dims:
        p = p.mean("member_id")
    if "time" in p.dims:
        p = p.isel(time=0, drop=True)
    lat_name = _get_name(p, ["lat", "latitude"])
    lon_name = _get_name(p, ["lon", "longitude"])
    p = p.sortby(lat_name).rename({lat_name: "lat", lon_name: "lon"})
    if float(p["lon"].max()) > 180:
        p = p.assign_coords(lon=(((p["lon"] + 180) % 360) - 180)).sortby("lon")
    return p


def _corr_with_era5(model_slope: xr.DataArray, era5_slope: xr.DataArray):
    try:
        era5_on_model = era5_slope.interp(lat=model_slope["lat"], lon=model_slope["lon"], method="linear")
        # Align dim order before comparing .values (some files store lon×lat not lat×lon)
        # n_eff-corrected p (pattern_corr_sig): raw-N pearsonr p is far too
        # small for spatially autocorrelated trend fields.
        r, p, n_eff, n = pattern_corr(
            era5_on_model.transpose("lat", "lon").values,
            model_slope.transpose("lat", "lon").values,
        )
        print(f"  r={r:+.2f}  p={p:.3f}  n_eff={n_eff:.1f} of {n}")
        return float(r), float(p)
    except Exception as exc:
        print(f"Warning: correlation failed: {exc}")
        return np.nan, np.nan


def _title_with_corr(name: str, r: float, p: float) -> str:
    if np.isfinite(r):
        star = "*" if (np.isfinite(p) and p < 0.05) else ""
        return f"{name}\n(r={r:.2f}{star})"
    return name


def _plot_map(ax, slope, p_val, title, panel_label):
    try:
        field = slope.transpose("lat", "lon").values
        lons  = slope["lon"].values
        cyclic_field, cyclic_lons = add_cyclic_point(field, coord=lons)

        im = ax.contourf(
            cyclic_lons, slope["lat"].values, cyclic_field,
            levels=PLOT_LEVELS, cmap=HUSS_CMAP, extend="both",
            transform=ccrs.PlateCarree(),
        )

        if p_val is not None:
            sig = xr.where(p_val < 0.05, 1.0, 0.0).transpose("lat", "lon").values
            sig_cyc, lons_cyc = add_cyclic_point(sig, coord=p_val["lon"].values)
            ax.contourf(
                lons_cyc, p_val["lat"].values, sig_cyc,
                levels=[0.5, 1.5], colors="none", hatches=["..."],
                transform=ccrs.PlateCarree(), alpha=0.0,
            )

        ax.coastlines(linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.2, alpha=0.4)
        ax.set_global()
        ax.set_aspect(1.2)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.text(-0.08, 1.05, panel_label, transform=ax.transAxes,
                fontsize=12, weight="bold")
        return im

    except Exception as e:
        print(f"  Error plotting {title}: {e}")
        ax.axis("off")
        ax.set_title(title, fontsize=10, weight="bold")
        ax.text(-0.08, 1.05, panel_label, transform=ax.transAxes,
                fontsize=12, weight="bold")
        return None


def make_figure():
    # Load all slopes
    print("Loading huss surface trend files...")
    slopes, pvals = {}, {}
    for _, fname, name in PANELS:
        if fname is None or name is None:
            continue
        if name not in slopes:
            s = load_slope(fname)
            if s is not None:
                slopes[name] = s
                pvals[name]  = load_pval(fname)

    # Spatial correlation with ERA5
    era5_slope = slopes.get("ERA5")
    corr_stats = {}
    for name, slope in slopes.items():
        if name == "ERA5":
            corr_stats[name] = (1.0, 0.0)
        elif era5_slope is not None:
            print(f"  {name:18s}", end="")
            corr_stats[name] = _corr_with_era5(slope, era5_slope)
        else:
            corr_stats[name] = (np.nan, np.nan)

    fig = plt.figure(figsize=(12, 9))
    gs  = GridSpec(
        N_ROWS, N_COLS, figure=fig,
        left=0.04, right=0.99, top=0.93, bottom=0.19,
        wspace=0.05, hspace=0.30,
    )

    panel_labels = "abcdefghijklmnopqrstuvwxyz"
    all_axes = []
    last_im  = None
    label_idx = 0     # only count panels that have data

    for idx, (_, fname, name) in enumerate(PANELS):
        row = idx // N_COLS
        col = idx % N_COLS

        if fname is None or name is None or name not in slopes:
            ax = fig.add_subplot(gs[row, col])
            ax.axis("off")
            continue

        ax = fig.add_subplot(gs[row, col], projection=ccrs.Robinson(central_longitude=210))
        all_axes.append(ax)

        r, p = corr_stats.get(name, (np.nan, np.nan))
        title = _title_with_corr(name, r, p)
        im = _plot_map(ax, slopes[name], pvals.get(name), title, panel_labels[label_idx])
        label_idx += 1
        if im is not None:
            last_im = im

    if last_im is not None:
        cax = fig.add_axes([0.19, 0.13, 0.65, 0.02])
        cb  = plt.colorbar(last_im, cax=cax, drawedges=True, orientation="horizontal")
        cb.set_ticks(CBAR_TICKS)
        cb.set_label(
            f"1981–2014 annual mean huss trend (g kg$^{{-1}}$ / {N_YEARS} yr)",
            fontsize=11,
        )
        cb.ax.tick_params(labelsize=9)

    out_base = os.path.join(
        OUTPUT_DIR,
        f"fig_huss_spatial_{START_YEAR}-{END_YEAR}_aimip_reordered",
    )
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_base}.png")
    print(f"  ✓ {out_base}.pdf")


if __name__ == "__main__":
    make_figure()
