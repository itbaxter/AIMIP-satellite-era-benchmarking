"""Colour-blind-safe model colours for the AIMIP trends manuscript figures (2026-11-04).

Wraps ~/brain/tooling/plotting/model_colors.py, which gives one colour per model, the same in every
figure, and maps each plotting script's internal dataset keys onto the display names used there.
The key maps are per script because "NeuralGCM" means the AIMIP NeuralGCM in Fig. 1, Fig. 3 and the
plot_figS5_V200_trends violins, but the 37-member NeuralGCM ensemble in Fig. 2.
"""
import os
import sys

sys.path.insert(0, os.path.expanduser("~/brain/tooling/plotting"))
# code release: prefer the copy bundled in src/vendor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vendor"))
from model_colors import MODEL_COLORS, color_for  # noqa: E402,F401

LEGEND_HANDLELENGTH = 3.5  # user, 2026-11-03: longer legend lines (matplotlib default 2.0)

_SHARED = {
    "MD-1p5": "MD-1p5", "DLESyM": "DLESyM", "cBottle-1-3": "cBottle-1-3",
    "ArchesWeather": "ArchesWeather-V2", "ArchesWeatherGen": "ArchesWeatherGen-V2",
    "NeuralGCM-HRD": "NeuralGCM-HRD",
}
KEYS = {
    # aimip/version_01/plot_fig4_land_sea_warming_main_split.py, MODEL_COLORS2
    "fig1": dict(_SHARED, era5="ERA5", amip="AMIP", amip_piForcing="AMIP-piForcing",
                 NeuralGCM="NeuralGCM (AIMIP)", ace2_37="ACE2-ERA5 (full forcing)",
                 ace2="ACE2-ERA5 (fixed CO2)", **{"ACE2-1-ERA5": "ACE2-1-ERA5 (AIMIP)"}),
    # plot_fig3_tropical_trends_annual.py, COLORS
    "fig2": dict(_SHARED, ERA5="ERA5", AMIP="AMIP", NeuralGCM="NeuralGCM",
                 **{"AMIP-piForcing": "AMIP-piForcing", "NeuralGCM-AIMIP": "NeuralGCM (AIMIP)",
                    "ACE2-ERA5-37": "ACE2-ERA5 (full forcing)", "ACE2-ERA5-fixed": "ACE2-ERA5 (fixed CO2)",
                    "ACE2-1-ERA5-AIMIP": "ACE2-1-ERA5 (AIMIP)"}),
    # plot_tropical_q850_t250_split.py, COLORS
    "fig3": dict(_SHARED, amip="AMIP", amip_piforcing="AMIP-piForcing", NeuralGCM="NeuralGCM (AIMIP)",
                 NeuralGCM37="NeuralGCM", ACE2_37="ACE2-ERA5 (full forcing)",
                 ACE2_FIXED="ACE2-ERA5 (fixed CO2)", **{"ACE2-ERA5": "ACE2-1-ERA5 (AIMIP)"}),
    # plot_figS5_V200_trends.py, _VIOLIN_COLORS (violins of Figs. 4, 5 and 6)
    "s5": dict(_SHARED, ERA5="ERA5", AMIP="AMIP", AMIP_PIFORCING="AMIP-piForcing", NGCM="NeuralGCM",
               NeuralGCM="NeuralGCM (AIMIP)", ACE2_37="ACE2-ERA5 (full forcing)",
               ACE2_FIXED="ACE2-ERA5 (fixed CO2)", **{"ACE2-ERA5": "ACE2-1-ERA5 (AIMIP)"}),
}


def recolor(colors, script):
    """Overwrite, in place, every entry of a script's colour dict that maps to a model display name."""
    km = KEYS[script]
    for k in list(colors):
        if k in km:
            colors[k] = color_for(km[k])
    return colors
