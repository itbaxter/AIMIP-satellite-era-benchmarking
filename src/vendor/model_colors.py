"""model_colors: the user's standard colour-blind-safe model palette (adopted 2026-11-03, positional scheme 2026-11-04).

One colour per model, the same in every figure. Colours follow each model's position in its Figure 1
panel legend (user, 2026-11-04): first silver, then blue, orange, salmon-rose, brown. Models absent
from Figure 1 take the next colour in their family's order (the 37-member NeuralGCM is orange). ERA5
and other references stay black. No greens or purples: the user's PI cannot see greens, and purples
turn into the same blue as the second colour under red-green colour-vision deficiency.

Checked with the Machado et al. (2009) colour-vision-deficiency model at full severity (colorspacious,
CAM02-UCS Delta E'): in the five-model Figure 1 panel the closest pair is 15.1, and it involves the
salmon-rose; the brown is at least 18.2 from every other colour and 46-52 from the blue.
Because a colour is shared by models in different panels, violins rely on their x labels.
Test scripts: mac:/Users/ianbaxter/Documents/Projects/AIMIP/benchmarking_circulation_trends/scripts/
(recolor_pdf_preview.py --positional, palette_search.py, cvd_palette_test.py).

Keys are the display names used on the AIMIP trends manuscript figures. Map a script's internal
keys onto these names rather than defining new colours.
"""
from __future__ import annotations

ERA5_COLOR = "#000000"

SILVER, BLUE, ORANGE, SALMON, BROWN = "#BBBBBB", "#0072B2", "#E69F00", "#CC6677", "#8C510A"
POSITION_COLORS = [SILVER, BLUE, ORANGE, SALMON, BROWN]

MODEL_COLORS = {
    # Figure 1a
    "AMIP": SILVER,
    "AMIP-piForcing": BLUE,
    # Figure 1b, then the 37-member NeuralGCM that Figure 1 does not show
    "NeuralGCM (AIMIP)": SILVER,
    "NeuralGCM-HRD": BLUE,
    "NeuralGCM": ORANGE,
    # Figure 1c
    "ACE2-ERA5 (full forcing)": SILVER,
    "ACE2-ERA5 (fixed CO2)": BLUE,
    "ACE2-1-ERA5 (AIMIP)": ORANGE,
    # Figure 1d
    "MD-1p5": SILVER,
    "DLESyM": BLUE,
    "ArchesWeather-V2": ORANGE,
    "ArchesWeatherGen-V2": SALMON,
    "cBottle-1-3": BROWN,
}

MODEL_FAMILY = {
    "AMIP": "Physics", "AMIP-piForcing": "Physics",
    "NeuralGCM": "Hybrid", "NeuralGCM (AIMIP)": "Hybrid", "NeuralGCM-HRD": "Hybrid",
    "ACE2-1-ERA5 (AIMIP)": "SFNO", "ACE2-ERA5 (full forcing)": "SFNO", "ACE2-ERA5 (fixed CO2)": "SFNO",
    "MD-1p5": "Data-driven", "DLESyM": "Data-driven", "ArchesWeather-V2": "Data-driven",
    "ArchesWeatherGen-V2": "Data-driven", "cBottle-1-3": "Data-driven",
}

# Line style per member of a family in time-series panels, by position within the family.
LINE_STYLES = ["-", (0, (5, 2)), (0, (1, 1.2)), (0, (6, 1.5, 1, 1.5)), (0, (9, 2.5))]


def linestyle_for(model: str):
    """Line style for a model: its position within its family in MODEL_COLORS."""
    fam = MODEL_FAMILY[model]
    members = [m for m in MODEL_COLORS if MODEL_FAMILY[m] == fam]
    return LINE_STYLES[members.index(model)]


def color_for(model: str) -> str:
    """Colour for a display name; raises KeyError so a missing model is never given an ad hoc colour."""
    if model == "ERA5":
        return ERA5_COLOR
    return MODEL_COLORS[model]
