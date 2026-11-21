#!/usr/bin/env python3
"""Figure S4: SH DJFM 250 hPa transient eddy momentum flux convergence against latitude and angular
phase speed, 1981-2014 trend (shading) and climatology (contours), following Chen and Held (2007, GRL) (2026-11-05).

Input: <data>/emfc_cospectra/<source>_DJFM_ch07.nc from src/preprocessing/emfc_cospectra.py (co-spectral density S of
transient [u'v'] for zonal wavenumbers 3-19 in m2 s-2 per (m s-1), angular phase speed c_A = c/cos(lat), season Y =
Dec(Y-1) to Mar(Y), Y = 1981-2014). EMFC = -1/(a cos^2 phi) d/dphi (cos^2 phi S), converted to m s-1 day-1 per (m s-1).
Trend: OLS over the 34 seasons, times 34 yr. Since 2026-11-06 (user request) shading is the trend, levels(0.03, 12) from brain_cmaps (every 0.005 m/s/day per m/s
per 34 yr), and black contours are the climatology at the Chen and Held (2007) Fig. 1 levels (every 0.02, zero omitted,
negative dashed), labelled at +-0.04 and +-0.08. Purple line, thicker than the contours: DJFM-mean zonal-mean 250 hPa u
divided by cos(lat), the critical line in angular phase speed. Panels: ERA5, CESM2-WACCM AMIP r1 (the SI's AMIP example), ACE2-ERA5 full forcing member
1980-01-01, NeuralGCM-37 member 1980-01-01, ArchesWeather-V2 member mx4_m00, ArchesWeatherGen-V2 member gen_m00 (added
2026-11-06) and, when its spectra file exists, ACE2-ERA5 member 1980-04-20, the ACE2-ERA5 member with the largest SH DJF
jet-shift trend (6.96 m/s per 34 yr; added 2026-11-06). Shading CMAP_DIV (brain_cmaps). Styling follows the Fig. 4 scripts.
Output: <data>/ClimTrendBench/main/figures/fig_emfc_ch07_DJFM_SH_1981-2014.{png,pdf}
--end YEAR (added 2026-11-06): seasons 1981..YEAR from <source>_DJFM_ch07_1981-YEAR.nc, except AMIP (CESM2-WACCM ends
in 2014), which keeps its 1981-2014 file and says so in its panel title; trends are still scaled to 34 yr so that
the shading compares with the 1981-2014 figure; output FS_emfc_ch07_1981-YEAR.{png,pdf}.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from brain_cmaps import CMAP_DIV, levels  # noqa: E402

D = os.path.join(paths.DATA_ROOT, "emfc_cospectra")
OUT_DIR = os.path.join(paths.CTB_DIR, "figures")
A_E = 6.371e6
PANELS = [("era5", "ERA5"), ("amip", "AMIP (CESM2-WACCM)"), ("ace2", "ACE2-ERA5"), ("ngcm", "NeuralGCM"),
          ("arches", "ArchesWeather-V2"), ("arches_gen", "ArchesWeatherGen-V2"),
          ("ace2_max", "ACE2-ERA5 (largest jet shift)")]
# Chen and Held (2007) Fig. 1 levels: shading every 0.02 with white between -0.02 and 0.02 (colour bar -0.08..0.1), trend
# contours every 0.01 m/s/day per 40 yr for ERA-40 (0.004 for their models); here 0.005 per 34 yr, labels every 0.01.
SHADE = [-0.1, -0.08, -0.06, -0.04, -0.02, 0.02, 0.04, 0.06, 0.08, 0.1]
TSTEP = 0.005        # trend shading step, finer than CH07's 0.01 per 40 yr (ERA5 trend max about 0.028)
TLEV = levels(0.03, 12)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13})  # 2026-11-06


def emfc(S):
    phi = np.deg2rad(S["lat"])
    c2 = np.cos(phi) ** 2
    d = (S * c2).differentiate("lat") * (180.0 / np.pi)          # d/dphi in radians
    return -d / (A_E * c2) * 86400.0


END = int(sys.argv[sys.argv.index("--end") + 1]) if "--end" in sys.argv else None


def path(src):
    if END and src != "amip":
        return f"{D}/{src}_DJFM_ch07_1981-{END}.nc"
    return f"{D}/{src}_DJFM_ch07.nc"


def main():
    panels = [(s_, t_) for s_, t_ in PANELS if os.path.exists(path(s_))]
    nrow = (len(panels) + 1) // 2
    fig = plt.figure(figsize=(10, 4.65 * nrow))
    gs = GridSpec(nrow, 2, wspace=0.3, hspace=0.36, top=0.96, bottom=0.11 if nrow == 3 else 0.085, left=0.1,
                  right=0.97)
    years = None
    for n, (src, title) in enumerate(panels):
        ds = xr.open_dataset(path(src))
        years = ds.year.values
        E = emfc(ds["S"])
        clim = E.mean("year")
        t = years - years.mean()
        tr = (E * xr.DataArray(t, dims="year")).sum("year") / np.sum(t ** 2) * 34.0     # per 34 yr for every window
        ax = fig.add_subplot(gs[n // 2, n % 2])
        lat, c = ds.lat.values, ds.c.values
        sel = (lat >= -82) & (lat <= -8)
        cf = ax.contourf(c, lat[sel], tr.values[sel], levels=TLEV, cmap=CMAP_DIV, extend="both")
        cl = [x for x in SHADE if not np.isclose(x, 0)]
        cc = ax.contour(c, lat[sel], clim.values[sel], levels=cl, colors="k", linewidths=0.7,
                        linestyles=["--" if x < 0 else "-" for x in cl])
        ax.clabel(cc, levels=[x for x in cc.levels if np.isclose(abs(x), [0.04, 0.08]).any()], fmt="%.2f",
                  fontsize=11, colors="k", inline_spacing=2)
        ub = (ds["U"].mean("year") / np.cos(np.deg2rad(ds.lat))).values
        ok = sel & (ub < 45)
        ax.plot(ub[ok], lat[ok], color="purple", lw=2.4)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlim(-10, 40)
        ax.set_ylim(-80, -10)
        ax.set_yticks([-80, -60, -40, -20])
        ax.set_yticklabels(["80°S", "60°S", "40°S", "20°S"])
        ax.set_xlabel("Angular phase speed (m s$^{-1}$)", fontsize=14)
        if n % 2 == 0:
            ax.set_ylabel("Latitude", fontsize=14)
        ax.set_title(f"CESM2-WACCM ({years[0]}-{years[-1]})" if END and src == "amip" else title, fontsize=15, weight="bold")
        ax.text(-0.14, 1.04, "abcdefgh"[n], transform=ax.transAxes, fontsize=16, weight="bold")
        ax.tick_params(labelsize=13, direction="out")
        print(f"{src}: clim EMFC max {float(clim.where(abs(ds.c) >= 1).max()):.3f} min {float(clim.where(abs(ds.c) >= 1).min()):.3f};"
              f" trend max {float(tr.max()):.4f} min {float(tr.min()):.4f}; peak convergence at c = "
              f"{float(ds.c[int(clim.where(ds.lat < -30).max('lat').argmax())]):.1f} m/s")
    cax = fig.add_axes([0.3, 0.045 if nrow == 3 else 0.04, 0.45, 0.012 if nrow == 3 else 0.009])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=[-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03])
    cb.set_label("EMFC trend (m s$^{-1}$ day$^{-1}$ per m s$^{-1}$ per 34 yr)", fontsize=14)
    cb.ax.tick_params(labelsize=13)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_DIR}/fig_emfc_ch07_DJFM_SH_1981-{END or 2014}.{ext}", dpi=300, bbox_inches="tight")
    print(f"CAPTION MUST STATE: OLS trend {years[0]}-{years[-1]} per 34 yr (shading, every {TSTEP} m/s/day per m/s of angular "
          f"phase speed) of DJFM 250 hPa transient eddy momentum flux convergence and its climatology (black contours every "
          "0.02 m/s/day per m/s, negative dashed), from daily u and v with each season's time mean removed, zonal wavenumbers 3-19, "
          "Hanning taper, Gaussian frequency smoothing (sigma 15 bins); purple line [u]/cos(lat) at 250 hPa; one member per "
          "model (ArchesWeather-V2 mx4_m00, ArchesWeatherGen-V2 gen_m00, run by the authors); ACE2 interpolated to 250 hPa "
          "in log p; AMIP is CESM2-WACCM r1.")


if __name__ == "__main__":
    main()
