"""Figure 5. Equatorial 50 hPa zonal wind (QBO index) in the AIMIP emulators and ACE2-ERA5 fixed CO2 against ERA5,
1980-2024.

Inputs, in <data>/aimip_qbo/ (see src/common/paths.py):
- aimip_qbo_u50_series_1980_2024.npz, from src/preprocessing/qbo_u50_aimip_era5.py: monthly zonal-mean u at 50 hPa,
  cos(lat)-weighted over 10S-10N, for ERA5 and the 5 members of each AIMIP emulator that publishes ua (newest version
  folders, file list in src/preprocessing/qbo_u50_aimip_files.json). Raw monthly values, no climatology removed.
- ace2_co2clim5_qbo_u50_1981_2021.npz, from src/preprocessing/qbo_u50_ace2_fixed_co2.py: the same index for the first
  5 members (initial dates 1980-01-01 to 1980-02-10) of the ACE2-ERA5 fixed-CO2 ensemble, complete years 1981-2021.
Output: <data>/ClimTrendBench/main/figures/fig_qbo_u50_10S10N_1980-2024.{png,pdf}. Correlations of monthly anomalies
with ERA5 are printed (for ACE2-ERA5 fixed CO2 the two windows are 1981-2014 and 2015-2021).
DLESyM publishes no ua.
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402


import matplotlib.pyplot as plt
import numpy as np

from model_colors import color_for  # noqa: E402

QBO_DIR = _os.path.join(paths.DATA_ROOT, "aimip_qbo")
OUT_DIR = _os.path.join(paths.CTB_DIR, "figures")
d = np.load(_os.path.join(QBO_DIR, "aimip_qbo_u50_series_1980_2024.npz"))
# display names as in the AIMIP trends manuscript (ACE2-ERA5 there is the 37-member ensemble, so the AIMIP run is ACE2-1-ERA5)
# model names, font and panel-label style as in the manuscript's Fig. 4 (fig_sh_djf_jet_shift_ua_ta_violin_era5zm_strat):
# DejaVu Sans, bold lowercase panel letter outside the top-left corner, bold centred panel title
ORDER = [("NeuralGCM", "NeuralGCM (AIMIP)", "NeuralGCM (AIMIP)"), ("NeuralGCM-HRD", "NeuralGCM-HRD", "NeuralGCM-HRD"),
         ("ACE2-1-ERA5", "ACE2-1-ERA5 (AIMIP)", "ACE2-1-ERA5 (AIMIP)"),
         ("ACE2-ERA5-fixedCO2", "ACE2-ERA5 (fixed CO2)", "ACE2-ERA5 (fixed CO2)"), ("MD-1p5", "MD-1p5", "MD-1p5"),
         ("ArchesWeather-V2", "ArchesWeather-V2", "ArchesWeather-V2"),
         ("ArchesWeatherGen-V2", "ArchesWeatherGen-V2", "ArchesWeatherGen-V2"), ("cBottle-1-3", "cBottle-1-3", "cBottle-1-3")]
t = 1980 + (np.arange(540) + 0.5) / 12
# ACE2-ERA5 fixed CO2 (not an AIMIP submission; CO2 held at its climatology): the first 5 members (initial dates
# 1980-01-01 to 1980-02-10), 1981-2021 only, from
# ace2_co2clim5_qbo_u50_1981_2021.npz (U on pressure levels interpolated from the model's 8 layers)
d2 = np.load(_os.path.join(QBO_DIR, "ace2_co2clim5_qbo_u50_1981_2021.npz"))
SER = {k: (t, d[k]) for k in d.files}
t2 = 1981 + (np.arange(492) + 0.5) / 12
SER.update({k: (t2, d2[k]) for k in d2.files if k != "years"})
era = d["ERA5|ERA5"]
anom = lambda x: (x.reshape(45, 12) - x.reshape(45, 12).mean(0)).ravel()    # 1980-2024 monthly climatology
IN, OUT = slice(0, 420), slice(420, 540)                                     # 1980-2014 and 2015-2024

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(len(ORDER), 1, figsize=(7.2, 10.6), sharex=True, sharey=True)
print("Correlation of monthly anomalies with ERA5 per member, 1980-2014 | 2015-2024:")
for ax, (key, ckey, name), letter in zip(axs, ORDER, "abcdefgh"):
    mems = sorted(k for k in SER if k.startswith(key + "|"))
    col = color_for(ckey)
    for i, k in enumerate(mems):
        ax.plot(SER[k][0], SER[k][1], color=col, lw=0.9 if i == 0 else 0.6, alpha=0.9 if i == 0 else 0.5,
                label=f"{len(mems)} members" if i == 0 else None)
    ax.plot(t, era, color="black", lw=1.0, label="ERA5")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.axvline(2015, color="black", lw=0.9, ls="--")      # end of the AIMIP training period (ERA5 1979-2014)
    ax.set_title(name, fontsize=9, fontweight="bold")
    ax.text(-0.075, 1.12, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2)
    ax.set_ylabel("u (m s$^{-1}$)")
    if key == "ACE2-ERA5-fixedCO2":                          # 1981-2021: compare over its own months
        ea = anom(era)[12:12 + 492]
        a2 = lambda x: (x.reshape(41, 12) - x.reshape(41, 12).mean(0)).ravel()
        r1 = [float(np.corrcoef(a2(SER[k][1])[:408], ea[:408])[0, 1]) for k in mems]       # 1981-2014
        r2 = [float(np.corrcoef(a2(SER[k][1])[408:], ea[408:])[0, 1]) for k in mems]       # 2015-2021
    else:
        r1 = [float(np.corrcoef(anom(SER[k][1])[IN], anom(era)[IN])[0, 1]) for k in mems]
        r2 = [float(np.corrcoef(anom(SER[k][1])[OUT], anom(era)[OUT])[0, 1]) for k in mems]
    print(f"  {name:17s} " + ", ".join(f"{x:+.2f}" for x in r1) + " | " + ", ".join(f"{x:+.2f}" for x in r2))
axs[-1].set_xlim(1980, 2025)
axs[-1].set_xlabel("Year")
fig.tight_layout(h_pad=0.4)
_os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(_os.path.join(OUT_DIR, "fig_qbo_u50_10S10N_1980-2024.png"), dpi=300)
fig.savefig(_os.path.join(OUT_DIR, "fig_qbo_u50_10S10N_1980-2024.pdf"))
print("CAPTION MUST STATE: monthly zonal-mean zonal wind at 50 hPa averaged over 10S-10N (cos-latitude weights), "
      "1980-2024; thin coloured lines are the members of each AIMIP emulator (aimip experiment), black is ERA5; the dashed "
      "line separates the training period (to 2014) from the test period (2015-2024).")
print("METHODS (not caption): newest published version of each ua file; DLESyM publishes no ua.")
