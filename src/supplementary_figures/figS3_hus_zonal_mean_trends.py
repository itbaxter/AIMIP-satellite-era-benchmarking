#!/usr/bin/env python
"""
Figure 1 (hus): Annual-mean specific humidity (Q) zonal-mean trends 1981–2014.

Layout (3 rows × 3 cols, ACE2 models at bottom):
  Row 0: NeuralGCM-37 (as "NeuralGCM"), NeuralGCM (AIMIP), MD-1p5
  Row 1: ArchesWeather-V2, ArchesWeatherGen-V2, cBottle-1-3
  Row 2: ACE2-ERA5 (full forcing, 37-mem mean), ACE2-ERA5 (fixed CO2), ACE2-1-ERA5 (AIMIP)

Reads pre-computed trend_clim files from scripts/aimip/data/main_trends/:
  hus_{model}_ann_aimip_trend_clim_1981_2014.nc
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

mpl.rcParams["hatch.linewidth"] = 0.5
mpl.rcParams["hatch.color"] = "gray"
mpl.rcParams["font.size"] = 10

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(
    "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends"
    "/scripts/aimip/data/main_trends"
)
# Reordered ACE2 panel set -- see data/figures/reordered_panels/
OUTPUT_DIR = "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/data/figures/reordered_panels"
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_YEAR = 1981
END_YEAR   = 2014
N_YEARS    = END_YEAR - START_YEAR + 1  # 34

# ---------------------------------------------------------------------------
# Panel layout  (label, file_key, display_title)
# None file_key  →  "not available" placeholder
# ---------------------------------------------------------------------------

# Each entry: (panel_key, file_key, naming_convention, display_title)
# naming_convention: "aimip" → hus_{key}_ann_aimip_trend_clim_YYYY_YYYY.nc
#                    "std"   → hus_{key}_ann_trend_clim_YYYY_YYYY.nc
#                    None    → "not available" placeholder
_QLL_REPORT = []   # (panel title, tropical Q_LL) -> stdout report

PANELS = [
    # Row 0 — standard sources
    ("era5",              "era5",              "std",    "ERA5"),
    ("amip",              "amip",              "std",    "AMIP"),
    ("amip_piforcing",    "amip_piforcing",    "std",    "AMIP-piForcing"),
    # Row 1
    ("NeuralGCM37",       "NeuralGCM37",       "aimip",  "NeuralGCM"),
    ("NeuralGCM",         "NeuralGCM",         "aimip",  "NeuralGCM\n(AIMIP)"),
    ("MD-1p5",            "MD-1p5",            "aimip",  "MD-1p5\n(AIMIP)"),
    # Row 2
    ("ArchesWeather",     "ArchesWeather",      "aimip",  "ArchesWeather-V2\n(AIMIP)"),
    ("ArchesWeatherGen",  "ArchesWeatherGen",   "aimip",  "ArchesWeatherGen-V2\n(AIMIP)"),
    ("cBottle-1-3",       "cBottle-1-3",        "aimip",  "cBottle-1-3\n(AIMIP)"),
    # Row 3 — ACE2 at bottom
    ("ACE2-1-ERA5",       "ACE2-1-ERA5",         "aimip",  "ACE2-1-ERA5\n(AIMIP)"),
    ("ACE2-ERA5-full",    "ace2_37",             "std",    "ACE2-ERA5\n(full forcing)"),
    ("ACE2-fixed",        "ACE2-fixed",           "aimip",  "ACE2-ERA5\n(fixed CO$_2$)"),
]

N_COLS = 3
N_ROWS  = len(PANELS) // N_COLS  # 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_brown_blue_cmap():
    """Brown-white-green-blue diverging colormap.
    Explicit positions give a wide pure-white centre band.
    """
    hex_nodes = [
        "#543005",  # darkest brown
        "#8C510A",
        "#BF812D",
        "#DFC27D",  # light brown
        "#FFFFFF",  # white — start of centre band
        "#FFFFFF",  # white — centre
        "#FFFFFF",  # white — end of centre band
        "#CCEBC5",  # light green
        "#7BCCC4",  # green-teal
        "#4EB3D3",  # teal-blue
        "#2B8CBE",  # medium blue
        "#084081",  # darkest blue
    ]
    positions = [0.00, 0.10, 0.22, 0.38, 0.44, 0.50, 0.56, 0.62, 0.72, 0.82, 0.91, 1.00]
    rgb = [tuple(int(h.lstrip("#")[i:i+2], 16) / 255 for i in (0, 2, 4))
           for h in hex_nodes]
    return LinearSegmentedColormap.from_list("brown_blue", list(zip(positions, rgb)), N=256)


def _get_coord_name(da, candidates):
    for c in candidates:
        if c in da.coords or c in da.dims:
            return c
    for dim in da.dims:
        for c in candidates:
            if c in dim.lower():
                return dim
    raise ValueError(f"Could not find coordinate among {candidates} in {da.dims}")


def _zonal_mean_if_lon(field):
    for lon in ("lon", "longitude"):
        if lon in field.dims:
            return field.mean(lon, skipna=True)
    return field


def _clean_title_label(text):
    return "\n".join(line for line in text.splitlines() if line.strip()).strip()


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_hus(file_key: str, convention: str) -> xr.Dataset | None:
    if convention == "aimip":
        fname = f"hus_{file_key}_ann_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    else:  # "std"
        fname = f"hus_{file_key}_ann_trend_clim_{START_YEAR}_{END_YEAR}.nc"
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print(f"  NOT FOUND: {path}")
        return None
    ds = xr.open_dataset(path)
    # Collapse member_id → ensemble mean
    if "member_id" in ds["slope"].dims:
        ds = xr.Dataset(
            {v: ds[v].mean("member_id") for v in ds.data_vars},
            attrs=ds.attrs,
        )
    return ds


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

HUS_CMAP   = build_brown_blue_cmap()
TREND_LEVS = np.arange(-0.5, 0.55, 0.05)  # g kg⁻¹ per 34 yr
CLIM_LEVS  = [1, 2, 4, 6, 8, 10, 12, 14, 16]  # g kg⁻¹


def compute_tropical_qll(ds) -> float | None:
    """Area- and pressure-weighted mean hus trend (g/kg/34yr) over 15°S–15°N, 1000–700 hPa."""
    slope = _zonal_mean_if_lon(ds["slope"]) * N_YEARS * 1e3  # → g/kg/34yr
    extra = [d for d in slope.dims if d not in ("plev", "lat", "lev", "level", "lev_p")]
    if extra:
        slope = slope.mean(extra, skipna=True)

    lat_name = _get_coord_name(slope, ["lat", "latitude"])
    lev_dim  = next(
        (d for d in slope.dims
         if d in ("plev", "lev", "level", "lev_p") or "lev" in d.lower()),
        None,
    )
    if lev_dim is None:
        return None

    slope = slope.sortby(lat_name)
    if float(slope[lev_dim].max()) > 2000:
        slope = slope.assign_coords({lev_dim: slope[lev_dim] / 100.0})
    slope = slope.sortby(lev_dim)  # ascending pressure (lower p = higher altitude)

    # Select tropical latitudes and low-troposphere pressure levels
    lat_vals = slope[lat_name].values
    p_vals   = slope[lev_dim].values
    slope_ll = slope.sel(
        {lat_name: slope[lat_name][(lat_vals >= -15) & (lat_vals <= 15)],
         lev_dim:  slope[lev_dim][(p_vals >= 700) & (p_vals <= 1000)]}
    )

    lv = slope_ll[lev_dim].values  # e.g. [700, 850, 925, 1000] ascending
    la = slope_ll[lat_name].values

    if lv.size == 0 or la.size == 0:
        return None

    # Weights: cos(lat) × Δp (midpoint spacing)
    cos_lat = np.cos(np.deg2rad(la))
    dp      = np.abs(np.gradient(lv)) if lv.size > 1 else np.array([1.0])

    # Ensure (lev, lat) order
    vals = slope_ll.values
    if slope_ll.dims[0] == lat_name:
        vals = vals.T  # → (nlev, nlat)

    w = dp[:, np.newaxis] * cos_lat[np.newaxis, :]
    denom = np.sum(np.where(np.isfinite(vals), w, 0.0))
    if denom == 0:
        return None
    return float(np.nansum(vals * w) / denom)


def plot_hus_panel(ax, ds, title, is_left=True, is_bottom=True, qll=None):
    """Render one hus lat-lev trend panel. Returns the QuadContourSet or None."""
    slope = _zonal_mean_if_lon(ds["slope"]) * N_YEARS * 1e3   # → g kg⁻¹/34yr
    clim  = _zonal_mean_if_lon(ds["climatology"]) * 1e3        # → g kg⁻¹

    # Collapse any remaining extra dims
    extra = [d for d in slope.dims if d not in ("plev", "lat", "lev", "level", "lev_p")]
    if extra:
        slope = slope.mean(extra, skipna=True)
    extra = [d for d in clim.dims if d not in ("plev", "lat", "lev", "level", "lev_p")]
    if extra:
        clim = clim.mean(extra, skipna=True)

    lat_name = _get_coord_name(slope, ["lat", "latitude"])
    lev_dim  = next(
        (d for d in slope.dims
         if d in ("plev", "lev", "level", "lev_p") or "lev" in d.lower()),
        None,
    )
    if lev_dim is None:
        ax.axis("off")
        ax.text(0.5, 0.5, f"{title}\n(lat-lev data not available)",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_title(_clean_title_label(title), fontsize=12, weight="bold")
        return None

    lev_name = lev_dim
    slope = slope.sortby(lat_name)
    if float(slope[lev_name].max()) > 2000:
        slope = slope.assign_coords({lev_name: slope[lev_name] / 100.0})
    slope = slope.sortby(lev_name).transpose(lev_name, lat_name)

    im = ax.contourf(
        slope[lat_name], slope[lev_name], slope.values,
        levels=TREND_LEVS, cmap=HUS_CMAP, extend="both",
    )

    # Stippling: p < 0.05
    if "p" in ds.data_vars:
        p_val = _zonal_mean_if_lon(ds["p"])
        extra_p = [d for d in p_val.dims if d not in (lev_name, lat_name)]
        if extra_p:
            p_val = p_val.mean(extra_p, skipna=True)
        p_val = p_val.sortby(lat_name)
        if float(p_val[lev_name].max()) > 2000:
            p_val = p_val.assign_coords({lev_name: p_val[lev_name] / 100.0})
        p_val = p_val.sortby(lev_name).transpose(lev_name, lat_name)
        sig = p_val.values < 0.05
        if np.any(sig):
            ax.contourf(
                p_val[lat_name], p_val[lev_name], sig.astype(float),
                levels=[0.5, 1.5], colors="none", hatches=["..."], alpha=0.0,
            )

    # Climatology contours
    clim = clim.sortby(lat_name)
    if float(clim[lev_name].max()) > 2000:
        clim = clim.assign_coords({lev_name: clim[lev_name] / 100.0})
    clim = clim.sortby(lev_name).transpose(lev_name, lat_name)
    clim_vals = np.clip(clim.values, 0, None)  # remove tiny negatives
    try:
        c1 = ax.contour(
            clim[lat_name], clim[lev_name], clim_vals,
            levels=CLIM_LEVS, colors="k", linewidths=0.5, alpha=0.6,
        )
        labels = ax.clabel(c1, fmt="%g", fontsize=7)
        box_kw = dict(boxstyle="round,pad=0.2", fc="white", alpha=0.4, lw=0)
        for txt in labels:
            txt.set_bbox(box_kw)
            txt.set_rotation(0)
    except Exception:
        pass

    ax.invert_yaxis()
    ax.set_xticks(np.arange(-90, 91, 30))
    if is_bottom:
        ax.set_xlabel("Latitude", fontsize=11)
    else:
        ax.set_xticklabels([])
    if is_left:
        ax.set_ylabel("Pressure (hPa)", fontsize=11)
    else:
        ax.set_yticklabels([])
    ax.set_title(_clean_title_label(title), fontsize=12, weight="bold")

    # The tropical Q_LL value was previously drawn in-panel as boxed text.
    # Project figure standard: the canvas carries data, panel letters, axis
    # labels, legends and colourbar labels only. The values are printed to
    # stdout at the end of the run instead of being discarded.

    return im


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------

def make_figure():
    print("Loading hus trend files...")
    datasets = {}
    for _panel_key, file_key, convention, _ in PANELS:
        if file_key is not None and file_key not in datasets:
            datasets[file_key] = load_hus(file_key, convention)

    fig = plt.figure(figsize=(8.5, 11.5))
    gs  = GridSpec(
        N_ROWS, N_COLS, figure=fig,
        hspace=0.34, wspace=0.20,
        left=0.08, right=0.93, top=0.95, bottom=0.08,
    )

    panel_labels = "abcdefghijklmnopqrstuvwxyz"
    all_axes     = []
    last_im      = None

    for idx, (_panel_key, file_key, convention, title) in enumerate(PANELS):
        row = idx // N_COLS
        col = idx % N_COLS
        ax  = fig.add_subplot(gs[row, col])
        ax.text(
            -0.1, 1.05, panel_labels[idx],
            transform=ax.transAxes, fontsize=12, weight="bold",
        )
        all_axes.append(ax)
        is_left   = col == 0
        is_bottom = row == N_ROWS - 1

        if file_key is None or datasets.get(file_key) is None:
            ax.axis("off")
            ax.text(
                0.5, 0.5, f"{_clean_title_label(title)}\n(not available)",
                ha="center", va="center", transform=ax.transAxes, fontsize=9,
            )
            ax.set_title(_clean_title_label(title), fontsize=12, weight="bold")
        else:
            qll = compute_tropical_qll(datasets[file_key])
            _QLL_REPORT.append((_clean_title_label(title), qll))
            im = plot_hus_panel(
                ax, datasets[file_key], title,
                is_left=is_left, is_bottom=is_bottom, qll=qll,
            )
            if im is not None:
                last_im = im

    if last_im is not None:
        cbar = fig.colorbar(
            last_im, ax=all_axes,
            fraction=0.03, drawedges=True, pad=0.01,
        )
        cbar.set_label(
            f"Annual Mean Q Trend (g kg$^{{-1}}$ / {N_YEARS} yr)",
            fontsize=12,
        )

    out_base = os.path.join(
        OUTPUT_DIR,
        f"fig01_hus_ann_{START_YEAR}-{END_YEAR}_aimip_reordered",
    )
    print("\nTropical Q_LL (g/kg per 34 yr) -- formerly drawn in-panel:")
    for _t, _v in _QLL_REPORT:
        _t1 = _t.replace("\n", " ")
        print(f"   {_t1:<34} " + (f"{_v:+.3f}" if _v is not None else "n/a"))
    print("CAPTION MUST STATE: tropical Q_LL is the 20S-20N lower-tropospheric")
    print("  specific-humidity trend; values listed above, not drawn on the figure.")

    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_base}.png")
    print(f"  ✓ {out_base}.pdf")


if __name__ == "__main__":
    make_figure()
