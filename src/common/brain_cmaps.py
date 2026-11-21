"""brain_cmaps: Ian's default map colormaps, importable on every host from ~/brain/tooling/plotting.

    import sys, os; sys.path.insert(0, os.path.expanduser("~/brain/tooling/plotting"))
    from brain_cmaps import CMAP_DIV, CMAP_MOIST, cmap_for, levels

Two colormaps, both diverging with white at zero:

CMAP_DIV ("aimip_div"), the default for every signed map (temperature, wind, stream function, geopotential,
    radiation and anything else that is not moisture). Blues reversed, a 20-step white band, then Oranges,
    128 + 20 + 128 entries. This is the colormap of the maps in the AIMIP circulation-trends manuscript
    (mac:/Users/ianbaxter/Documents/Projects/AIMIP/benchmarking_circulation_trends/manuscript/
    overleaf_AIMIP_trends/figures/fig6_hsf250_gill_summary_1981_2014_raw.pdf and
    figS_va_jja_250hPa_wavetrain_summary_1981_2014.pdf). Those maps use contourf on 20 symmetric levels with
    extend="both", the two levels either side of zero white; contourf(levels=levels(vmax), cmap=CMAP_DIV,
    extend="both") reproduces all 22 colourbar blocks to within 0.007 in RGB (checked 2026-10-17).

CMAP_MOIST ("simpson_moist"), for humidity and moisture maps (specific and relative humidity, vapour
    pressure, precipitable water, precipitation, evaporation, P-E, soil moisture). Drying is brown, orange and
    yellow; moistening is green, cyan and blue. The 33 colours are sampled from the Fig. 1A,B colourbar of
    Simpson et al. (2024), "Observed humidity trends in dry regions contradict climate models", PNAS 121(1),
    e2302480120, doi:10.1073/pnas.2302480120, rendered from the Zotero PDF at 300 dpi (2026-10-17). The
    paper's bar has 16 colours each side of one white centre block.
CMAP_MOIST_DISCRETE is the same 33 colours as a ListedColormap, for a bar with exactly that structure.

cmap_for(name) returns CMAP_MOIST when the variable name looks like moisture and CMAP_DIV otherwise.
levels(vmax, n=20) gives symmetric contour levels with zero on a boundary, as the AIMIP maps use; plot with
contourf(..., levels=levels(vmax), cmap=..., extend="both").
Standard library plus numpy and matplotlib only.
"""
from __future__ import annotations

import re

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

__all__ = ["CMAP_DIV", "CMAP_MOIST", "CMAP_MOIST_DISCRETE", "SIMPSON_COLORS", "cmap_for", "levels",
           "build_diverging_cmap"]


def build_diverging_cmap(neg="Blues", pos="Oranges", n_half=128, n_white=20, name="aimip_div"):
    """Reversed `neg` + white band + `pos`, the 128 + 20 + 128 structure of aimip_figure_templates.py."""
    lo = mpl.colormaps[neg](np.linspace(0, 1, n_half))[::-1]
    hi = mpl.colormaps[pos](np.linspace(0, 1, n_half))
    white = np.ones((n_white, 4))
    return LinearSegmentedColormap.from_list(name, np.vstack((lo, white, hi)), N=2 * n_half + n_white)


# Fig. 1A,B colourbar of Simpson et al. (2024), left (most negative) to right (most positive).
SIMPSON_COLORS = [
    "#762000", "#972900", "#b43200", "#d74200", "#ef5000", "#ff6800", "#ff7e00", "#ff950c",
    "#ffad28", "#ffc246", "#ffd56a", "#ffe58e", "#fff0aa", "#fff8c2", "#fffdd9", "#fffff3",
    "#ffffff",
    "#f9fdf6", "#ebf9e9", "#ddf4dd", "#ceefd1", "#beebc6", "#a5e4bc", "#86dcb8", "#5dd3c0",
    "#14c8c8", "#00bad1", "#00a9cf", "#0092c4", "#007eba", "#0069b0", "#00529a", "#003e84",
]

CMAP_DIV = build_diverging_cmap()
CMAP_MOIST = LinearSegmentedColormap.from_list("simpson_moist", SIMPSON_COLORS, N=256)
CMAP_MOIST_DISCRETE = ListedColormap(SIMPSON_COLORS, name="simpson_moist_discrete")

_MOIST_STEM = re.compile(r"humid|moist|vapou?r|precip|evap|prate|lhtfl|lhflx|hfls|rhum|soilw|swvl", re.I)
_MOIST_TOKEN = re.compile(r"^(q|q\d+|q2m|qv|qrefht|hus|huss|rh|rh\d*|hurs|hur|tcwv|pwat|prw|tmq|pr|prect|prc|prl|"
                          r"mrso|mrsos|pme|p-e|vp|vpd|evspsbl|e-p)$", re.I)


def cmap_for(name: str):
    """Moisture colormap for humidity, vapour, precipitation, evaporation and soil-moisture names; else default."""
    tokens = re.split(r"[\s_./]+", name)
    if _MOIST_STEM.search(name) or any(_MOIST_TOKEN.match(t) for t in tokens):
        return CMAP_MOIST
    return CMAP_DIV


def levels(vmax: float, n: int = 20):
    """n + 1 symmetric contour boundaries from -vmax to vmax (n even keeps zero on a boundary)."""
    return np.linspace(-vmax, vmax, n + 1)


for _c in (CMAP_DIV, CMAP_MOIST, CMAP_MOIST_DISCRETE):
    if _c.name not in mpl.colormaps:
        mpl.colormaps.register(_c)
