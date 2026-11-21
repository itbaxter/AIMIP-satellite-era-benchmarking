"""model_colors: model palette for the AIMIP trends figures.

2026-11-13, third revision (user): back to the pre-2026-11-03 palette, the colours of the figures before
any colour-blind change. Values read from the vector fills of the Overleaf figure PDFs at commit 1648630
(Figs. 1-4) and the 2026-11-03 record in brain inbox/2026-11-03-mac-aimip-figure-colorblind-plan.md.
NeuralGCM (37 members) and NeuralGCM (AIMIP) share #EBAC23, as they did then. This palette is not
colour-blind safe and contains a teal (cBottle-1-3) and an olive (DLESyM). The revisions below are kept
for the record.

2026-11-13, second revision (user): no greens, no browns, preferably no reds, AMIP silver again. The 13 colours
(blues, cyans, golds, orange, purples, greys from the Tol/Okabe-Ito pools) were assigned to maximise the closest
pair among models that share a family panel: 18.7 CAM02-UCS Delta E' worst case over normal vision and the three
deficiency types; the closest pair over all 13 is 7.7 (only the labelled violins show all at once). Families no
longer share a hue. Search scripts /tmp/pal13/search_nogreen.py, search_amipgrey.py; preview
mac:/Users/ianbaxter/local_data/fig4_t100250/palette13c_preview.png.

First revision the same day (superseded): every ensemble gets its own colour, colour-blind safe for all three deficiency types.
The 13 colours were chosen from Paul Tol's (bright, vibrant, muted, light, contrast) and Okabe-Ito palettes
to maximise the smallest CAM02-UCS Delta E' between any two under normal vision and Machado et al. (2009)
protanopia, deuteranopia and tritanopia at full severity, keeping each colour away from ERA5 black and the
white background (search: /tmp/pal13/search13.py, preview mac:/Users/ianbaxter/local_data/fig4_t100250/
palette13_preview.png). Closest pairs: normal 15.3 (NeuralGCM (AIMIP)/MD-1p5), protanopia 12.4
(NeuralGCM/ArchesWeather-V2), deuteranopia 11.5 (NeuralGCM (AIMIP)/MD-1p5), tritanopia 10.5
(AMIP/ArchesWeather-V2). This supersedes the no-greens rule below for model colours: the teal and
yellow-green stay distinct under red-green deficiency, so the PI sees them as distinct grey-blue and yellow.
Without greens and purples the best achievable closest pair was 8.3. The pale colours (NeuralGCM-HRD sand,
fixed-CO2 pink, DLESyM pale cyan) need thicker lines in time-series panels.

Previous scheme (2026-11-04, kept for the record):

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
    # 2026-11-13 third revision (user): the original pre-2026-11-03 palette.
    "AMIP": "#D3D3D3",
    "AMIP-piForcing": "#FF5CAA",
    "NeuralGCM": "#EBAC23",
    "NeuralGCM (AIMIP)": "#EBAC23",
    "NeuralGCM-HRD": "#B24502",
    "ACE2-ERA5 (full forcing)": "#008CF9",
    "ACE2-ERA5 (fixed CO2)": "#5954D6",
    "ACE2-1-ERA5 (AIMIP)": "#00C6F8",
    "MD-1p5": "#FF7F0E",
    "DLESyM": "#878500",
    "ArchesWeather-V2": "#EDC1F5",
    "ArchesWeatherGen-V2": "#D163E6",
    "cBottle-1-3": "#00BBAD",
}
# Second revision 2026-11-13 (superseded): AMIP #BBBBBB, AMIP-piForcing #0077BB, NeuralGCM #AA3377,
# NeuralGCM (AIMIP) #EECC66, NeuralGCM-HRD #CC79A7, ACE2-ERA5 (full forcing) #33BBEE, ACE2-ERA5 (fixed CO2)
# #AA4499, ACE2-1-ERA5 (AIMIP) #EE8866, MD-1p5 #6699CC, DLESyM #004488, ArchesWeather-V2 #888888,
# ArchesWeatherGen-V2 #DDAA33, cBottle-1-3 #99DDFF.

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
