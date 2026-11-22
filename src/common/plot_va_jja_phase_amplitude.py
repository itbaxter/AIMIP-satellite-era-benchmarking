#!/usr/bin/env python
"""
Phase-amplitude diagram of the JJA 250 hPa meridional-wind trend wave train, 1981-2014 (2026-10-11).

Prototype replacement for Figure 5c (pattern correlation), which cannot separate a wave train with
misplaced action centres from a missing one.

Method
- Trend maps: plot_va_jja_pattern_corr.load(key) (2-deg grid, same members as Figure 5b).
- Waveguide profile: cos(lat)-weighted mean of the v250 trend over LAT0-LAT1, for 60W-120E.
- One zonal wave fitted by least squares, p(lon) = a cos(k lon) + b sin(k lon) + c, k = 2 pi / L.
  L is the wavelength that maximises the ERA5 fit R^2 (scan 50-140 deg) and is then fixed for every
  member. Z = a + i b; the crest sits at arg(Z)/k.
- Each member is plotted at angle arg(Z / Z_ERA5) and radius |Z| / |Z_ERA5|. ERA5 is at angle 0,
  radius 1. Angle 180 deg is a half-wavelength shift, i.e. the ERA5 pattern with reversed sign.
  Positive angles are eastward shifts. The ensemble-mean marker is the mean of Z over members,
  which equals the fit to the ensemble-mean profile.
- Rayleigh test of uniform phase for AMIP members and for AMIP model means (members of one model
  are not independent, so the model-mean test is the honest one).

CAPTION MUST STATE: band LAT0-LAT1 and 60W-120E; fitted wavelength L and the ERA5 fit R^2; angle =
zonal shift of the fitted wave relative to ERA5 (tick labels in degrees longitude, east positive);
radius = amplitude relative to ERA5; grey dots = AMIP members (repeated in every panel); large
marker = ensemble mean; points beyond the outer ring are drawn on it.

    python plot_va_jja_phase_amplitude.py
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
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import plot_va_jja_pattern_corr as v
import figS7_va250_trend_maps as s5

LAT0, LAT1 = 44.0, 64.0
LON_W, LON_E = -60.0, 120.0
CENTRES_LON = [-40, 4, 54, 82]      # Figure 5 box centres
NY = 34
NAMES = {"AMIP": "AMIP", "AMIP_PIFORCING": "AMIP-piForcing", "NGCM": "NeuralGCM", "NeuralGCM": "NeuralGCM (AIMIP)",
         "NeuralGCM-HRD": "NeuralGCM-HRD", "ACE2-ERA5": "ACE2-1-ERA5 (AIMIP)", "ACE2_37": "ACE2-ERA5 (full forcing)",
         "ACE2_FIXED": "ACE2-ERA5 (fixed CO$_2$)", "MD-1p5": "MD-1p5", "ArchesWeather": "ArchesWeather-V2",
         "ArchesWeatherGen": "ArchesWeatherGen-V2", "cBottle-1-3": "cBottle-1-3"}
STEM = os.path.join(v.OUT, "figS_va_jja_phase_amplitude_1981_2014")

LON = np.where(v.GLON > 180, v.GLON - 360, v.GLON)
O = np.argsort(LON)
X = LON[O][(LON[O] >= LON_W) & (LON[O] <= LON_E)]


def profile(m, lat0=LAT0, lat1=LAT1):
    sl = (v.GLAT >= lat0) & (v.GLAT <= lat1)
    x = m[sl][:, O][:, (LON[O] >= LON_W) & (LON[O] <= LON_E)]
    w = np.cos(np.radians(v.GLAT[sl]))[:, None] * np.isfinite(x)
    return np.nansum(w * x, axis=0) / w.sum(axis=0)


def fit(p, L):
    k = 2 * np.pi / L
    A = np.column_stack([np.cos(k * X), np.sin(k * X), np.ones_like(X)])
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    r2 = 1 - np.sum((p - A @ coef) ** 2) / np.sum((p - p.mean()) ** 2)
    return coef[0] + 1j * coef[1], coef[2], r2


def rayleigh(theta):
    """Rayleigh test of circular uniformity; p from Zar (1999) eq. 27.4."""
    n = theta.size
    rbar = np.abs(np.mean(np.exp(1j * theta)))
    R = n * rbar
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - R ** 2)) - (1 + 2 * n))
    return rbar, min(p, 1.0)


def main():
    era = v.load("ERA5")[0][0]
    p_era = profile(era)
    Ls = np.arange(50, 141, 1.0)
    r2s = np.array([fit(p_era, L)[2] for L in Ls])
    L = float(Ls[np.argmax(r2s)])
    z_era, c_era, r2_era = fit(p_era, L)
    k = 2 * np.pi / L
    print(f"ERA5 profile {LAT0:.0f}-{LAT1:.0f}N: best wavelength L = {L:.0f} deg lon, fit R^2 = {r2_era:.2f}, "
          f"amplitude {abs(z_era):.2f} m/s per {NY} yr")

    data, labels, Z, R2 = {}, {}, {}, {}
    for key in v.ORDER:
        data[key], labels[key] = v.load(key)
        res = [fit(profile(m), L) for m in data[key]]
        Z[key] = np.array([r[0] for r in res]) / z_era
        R2[key] = np.array([r[2] for r in res])

    deg = lambda z: np.degrees(np.angle(z)) / 360 * L   # noqa: E731  shift in deg lon, east positive
    print(f"\n  {'ensemble':<18}{'n':>4}{'mean-wave amp':>14}{'mean-wave shift':>16}{'median amp':>11}"
          f"{'phase Rbar':>11}{'within +/-L/4':>14}{'median R2':>10}")
    for key in v.ORDER:
        z = Z[key]
        zm = z.mean()
        rbar = np.abs(np.mean(np.exp(1j * np.angle(z))))
        near = np.mean(np.abs(np.angle(z)) <= np.pi / 2)
        print(f"  {key:<18}{z.size:>4}{abs(zm):>14.2f}{deg(zm):>+15.1f}°{np.median(np.abs(z)):>11.2f}"
              f"{rbar:>11.2f}{100 * near:>13.0f}%{np.median(R2[key]):>10.2f}")

    th = np.angle(Z["AMIP"])
    rb, pr = rayleigh(th)
    models = sorted({l.split("_")[0] for l in labels["AMIP"]})
    zmod = np.array([Z["AMIP"][[i for i, l in enumerate(labels["AMIP"]) if l.split("_")[0] == m]].mean() for m in models])
    rbm, prm = rayleigh(np.angle(zmod))
    print(f"\nAMIP phase uniformity (Rayleigh): members n={th.size} Rbar={rb:.2f} p={pr:.2g} (members not independent); "
          f"model means n={zmod.size} Rbar={rbm:.2f} p={prm:.2g}; mean model-mean shift {deg(zmod.mean()):+.1f} deg")

    print("\nSensitivity to the latitude band (L refitted to ERA5 in each band):")
    for la0, la1 in ((40, 60), (44, 64), (48, 68), (40, 70)):
        pe = profile(era, la0, la1)
        Lb = float(Ls[np.argmax([fit(pe, x)[2] for x in Ls])])
        ze, _, r2e = fit(pe, Lb)
        zz = {key: np.array([fit(profile(m, la0, la1), Lb)[0] for m in data[key]]) / ze for key in v.ORDER}
        zmb = np.array([zz["AMIP"][[i for i, l in enumerate(labels["AMIP"]) if l.split("_")[0] == m]].mean() for m in models])
        _, pb = rayleigh(np.angle(zmb))
        sh = lambda z: np.degrees(np.angle(z)) / 360 * Lb   # noqa: E731
        print(f"  {la0}-{la1}N: L={Lb:.0f} R2={r2e:.2f}; AMIP model-mean Rayleigh p={pb:.2g}; ensemble-mean shift/amp: "
              + ", ".join(f"{key} {sh(zz[key].mean()):+.0f}/{abs(zz[key].mean()):.2f}" for key in v.ORDER))

    # ---------------- figure ----------------
    allr = np.concatenate([np.abs(z) for z in Z.values()])
    rmax = float(min(2.5, max(1.25, np.ceil(np.percentile(allr, 99) * 4) / 4)))   # keep ERA5 (r=1) inside the ring
    print(f"\nouter ring r = {rmax}; {int(np.sum(allr > rmax))} of {allr.size} members beyond it, drawn on the ring")

    fig = plt.figure(figsize=(14.6, 15.2))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.8, 3.0], hspace=0.30)
    dials = outer[1].subgridspec(3, 4, hspace=0.42, wspace=0.34)
    ax = fig.add_subplot(outer[0])
    amp = np.array([profile(m) for m in data["AMIP"]])
    ax.fill_between(X, *np.percentile(amp, [5, 95], axis=0), color="0.85", lw=0, label="AMIP members (5-95%)")
    ax.plot(X, amp.mean(0), color="0.45", lw=1.8, label="AMIP ensemble mean")
    ax.plot(X, p_era, color="k", lw=2.2, label="ERA5")
    ax.plot(X, (z_era * np.exp(-1j * k * X)).real + c_era, color="k", lw=1.4, ls="--", label=f"ERA5 fitted wave (L = {L:.0f}°)")
    for j, c in enumerate(CENTRES_LON):
        ax.axvline(c, color="0.5", lw=0.8, ls=":", label="Figure 5 box centres" if j == 0 else None)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlim(LON_W, LON_E)
    ax.set_xticks(np.arange(-60, 121, 30))
    ax.set_xticklabels([f"{abs(t)}°{'W' if t < 0 else ('E' if t > 0 else '')}" for t in np.arange(-60, 121, 30)])
    ax.set_ylabel(f"JJA v$_{{250}}$ trend\n(m s$^{{-1}}$ / {NY} yr)", fontsize=12)
    ax.set_title(f"JJA v$_{{250}}$ trend along the waveguide ({LAT0:.0f}-{LAT1:.0f}°N mean, 1981-2014)",
                 fontsize=13, weight="bold")
    ax.legend(fontsize=10, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.13))
    ax.text(-0.06, 1.06, "a", transform=ax.transAxes, fontsize=13, weight="bold")
    ax.tick_params(labelsize=11)

    tick_th = np.radians([0, 90, 180, 270])
    q = L / 4
    tick_lab = ["0°", f"{q:.0f}° E", f"±{2 * q:.0f}°", f"{q:.0f}° W"]
    za = Z["AMIP"]
    for i, key in enumerate(v.ORDER):
        pax = fig.add_subplot(dials[i // 4, i % 4], projection="polar")
        pax.set_theta_zero_location("N")
        pax.set_theta_direction(-1)
        clip = lambda z: np.minimum(np.abs(z), rmax)   # noqa: E731
        pax.scatter(np.angle(za), clip(za), s=10, color="0.72", edgecolor="none", zorder=2)
        z = Z[key]
        col = s5._VIOLIN_COLORS.get(key, "0.5")
        if key != "AMIP":
            pax.scatter(np.angle(z), clip(z), s=26, color=col, edgecolor="0.3", lw=0.5, zorder=3)
        zm = z.mean()
        pax.scatter([np.angle(zm)], [min(abs(zm), rmax)], s=150, color=col if key != "AMIP" else "0.45",
                    edgecolor="k", lw=1.2, zorder=5, marker="o")
        pax.scatter([0], [1], s=230, marker="*", color="k", zorder=6)
        pax.plot(np.linspace(0, 2 * np.pi, 200), np.ones(200), color="k", lw=0.9, ls="--", zorder=1)
        pax.set_ylim(0, rmax)
        pax.set_yticks(np.arange(0.5, rmax + 0.01, 0.5))
        pax.set_yticklabels([f"{t:g}" for t in np.arange(0.5, rmax + 0.01, 0.5)], fontsize=8, color="0.35")
        pax.set_rlabel_position(135)
        pax.set_xticks(tick_th)
        pax.set_xticklabels(tick_lab, fontsize=9)
        pax.tick_params(axis="x", pad=1)
        pax.grid(color="0.6", lw=0.4, alpha=0.6)
        pax.set_title(NAMES.get(key, key), fontsize=11.5, weight="bold", pad=14)
        if i == 0:
            pax.text(-0.25, 1.16, "b", transform=pax.transAxes, fontsize=13, weight="bold")

    for ext in ("png", "pdf"):
        fig.savefig(f"{STEM}.{ext}", dpi=250, bbox_inches="tight")
    print(f"saved {STEM}.png/.pdf")


if __name__ == "__main__":
    main()
