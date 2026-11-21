#!/usr/bin/env python
"""
Condensed Figure 6: Matsuno-Gill response in the 1981-2014 250 hPa streamfunction trends.

(a) ERA5 eddy (zonal-mean removed) psi250 trend, Robinson, with the two central Pacific
    cyclone boxes (ERA5 centres +/-10 deg lat, +/-25 deg lon; tropical boxes clipped 3 deg
    from the equator), as in psi_node_percentiles_box.py.
(b) Gill couplet strength per member: G = [box mean S - box mean N] / 2 (both cyclonic, so G>0),
    divided by ERA5's G. ERA5 = 1.
(c) Area-weighted centred pattern correlation of each member's eddy psi250 trend with ERA5's,
    tropics (30S-30N) and extratropics (30-80 deg, both hemispheres), on the common NeuralGCM
    2.8-deg grid (conservative regridding, plot_fig6_wavepath_profiles.regrid28; 2026-10-10).
    Panel b (Gill couplet G) is computed from the native-grid fields, unchanged.
    Grey bands: perfect-model range, the mean pairwise member-member correlation within single
    models (NeuralGCM37, ACE2 full, ACE2 fixed CO2, AMIP models with >= 5 f1 members).

Member trend maps: data/hsf250_member_trends/ (compute_hsf250_member_trends.py). AMIP and
AMIP-piForcing restricted to f1 with the two defective members excluded
(plot_fig6_wavepath_profiles.EXCLUDE). Violin style, category order, names and colours as Fig. 4.

    python fig7_matsuno_gill.py
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import itertools
import sys
import os

import numpy as np
import xarray as xr
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import cartopy.crs as ccrs

import plot_fig6_wavepath_profiles as wp
import plot_sh_djf_jet_shift_violin_era5zm as e5   # sets the manuscript ACE2 display names
import figS6_va250_trend_maps as s5
import psi_node_percentiles_box as pb

OUT_DIR = wp.OUT_DIR
NY = 34
TROP = None   # set after argv parsing
RAW = "--raw" in sys.argv
TPAC = "--whole-tropics" not in sys.argv   # panel c over the tropical Pacific (default); --whole-tropics for 30S-30N all longitudes
TPAC_BOX = (-30, 30, 120, 280)
# 2026-10-11 (user): panel d (extratropical pattern r) removed from the manuscript version; --with-extra restores it.
WITH_EXTRA = "--with-extra" in sys.argv
# 2026-10-11 (user): --sst replaces panel c (tropical Pacific pattern r) with the year-to-year SST sensitivity vs trend
# scatter of the couplet (fig6_sst_panel.py, Figure 3e style). Output gets the suffix _sst.
SST = "--sst" in sys.argv
# 2026-10-11 (user): main-text Figure 6 has panels a and b only. Manuscript build: python fig7_matsuno_gill.py --raw --ab
# (same output name as before, so main.tex is unchanged). Without --ab, panel c (tropical Pacific pattern r) returns.
AB = "--ab" in sys.argv
# 2026-10-13 (user): --lobes splits panel b into the two gyres of the couplet: (b) northern cyclone box mean,
# (c) southern cyclone box mean, both signed so cyclonic > 0 and in 1e6 m2/s per 34 yr (G is their average).
# Candidate figure, output suffix _lobes; implies --raw and the a-b layout otherwise.
LOBES = "--lobes" in sys.argv
if LOBES:
    RAW = AB = True
TROP = "tpac" if TPAC else "tropics"   # panel b in 1e6 m2/s per 34 yr instead of relative to ERA5
# wave-path/member-trend keys -> Fig. 4 violin keys (same category order as Fig. 4)
KEYMAP = {"amip": "AMIP", "amip_piforcing": "AMIP_PIFORCING", "NeuralGCM37": "NGCM",
          "NeuralGCM": "NeuralGCM", "NeuralGCM-HRD": "NeuralGCM-HRD", "ACE2-ERA5": "ACE2-ERA5",
          "ACE2_37": "ACE2_37", "ACE2_FIXED": "ACE2_FIXED", "MD-1p5": "MD-1p5",
          "ArchesWeather": "ArchesWeather", "ArchesWeatherGen": "ArchesWeatherGen",
          "cBottle-1-3": "cBottle-1-3"}
ORDER = ["AMIP", "AMIP_PIFORCING", "NGCM", "NeuralGCM", "NeuralGCM-HRD", "ACE2-ERA5", "ACE2_37",
         "ACE2_FIXED", "MD-1p5", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"]


SERIES_DIR = os.path.join(paths.CTB_DIR, "data", "gill_series")
A_EARTH = 6.371e6   # m


# 2026-10-11 (user: remove the extreme outlier members). Screen: Tukey fences on the 103-member AMIP
# ensemble for G/G_ERA5 and both pattern correlations. All three MPI-ESM-1-2-HAM members lie beyond 3xIQR in the
# tropical-Pacific r (0.460, 0.508, 0.464 vs median 0.901, IQR 0.054) and beyond 1.5xIQR in G (0.34-0.40 vs
# median 0.89), so the whole model is dropped. No other model has all its members beyond 3xIQR. The 5-member AI
# ensembles are not screened because their IQR is not meaningful. The model has 3 members, so the band is unchanged.
# CAPTION MUST STATE: MPI-ESM-1-2-HAM (3 AMIP members) is excluded as an outlier; AMIP shows 99 members (100 before CMCC-CM2-HR4_r1i1p1f1 was added to wp.EXCLUDE on 2026-10-11).
DROP_MODELS = {"amip": ("MPI-ESM-1-2-HAM",)}


def series_p(key, labels, g_raw):
    """AR(1)-n_eff OLS trend p per plotted member, from the yearly raw G series cached by
    compute_gill_g_series.py, matched by member label (2026-10-09). Members without a
    series get p=NaN (drawn unfilled). Stops if a series does not reproduce the plotted G."""
    from trend_sig_ar1 import ar1_trend_test
    ds = xr.open_dataset(os.path.join(SERIES_DIR, f"{key}_G_psi250_1981_2014.nc"))
    labs = [str(x) for x in ds["member_label"].values]
    yrs = ds["year"].values.astype(float)
    p = np.full(len(labels), np.nan)
    for i, lab in enumerate(labels):
        if lab in labs:
            b, p[i], _, _ = ar1_trend_test(ds["G"].values[labs.index(lab)], yrs)
            if not np.isclose(b * NY, g_raw[i], rtol=1e-4, atol=1e-4):
                raise RuntimeError(f"{key} {lab}: series slope {b * NY:+.4f} vs plotted {g_raw[i]:+.4f}")
    miss = int(np.isnan(p).sum())
    print(f"  {key:<18} {int(np.sum(p < 0.05)):>3}/{len(labels)} member G trends p<0.05"
          + (f"  ({miss} without series)" if miss else ""))
    return p


def wp_labels(key):
    """Member labels in wp.load(key) order (same file and f1/EXCLUDE filter as wp.load)."""
    labs = [str(x) for x in xr.open_dataset(os.path.join(wp.IN_DIR, f"{key}_hsf250_trend_1981_2014.nc"))["member_label"].values]
    if key in ("amip", "amip_piforcing"):
        labs = [l for l in labs if wp.F1.search(l.split("_")[-1]) and l not in wp.EXCLUDE]
    return labs


def rotational_wind(psi, lat, lon):
    """Rotational wind of a streamfunction on a regular global lat-lon grid (psi in m2/s):
    u = -(1/a) dpsi/dphi, v = 1/(a cos phi) dpsi/dlambda; centred differences, periodic in lon."""
    phi, lam = np.radians(lat), np.radians(lon)
    dlam = float(np.mean(np.diff(lam)))
    assert np.allclose(np.diff(lam), dlam) and abs(lon[-1] + np.degrees(dlam) - lon[0] - 360) < 1e-6
    dpsi_dphi = np.gradient(psi, phi, axis=0)
    dpsi_dlam = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2 * dlam)
    return -dpsi_dphi / A_EARTH, dpsi_dlam / (A_EARTH * np.cos(phi)[:, None])


def legend_clear(ax, leg, band):
    """True if the legend box (data coords) contains no scatter offset, no violin / errorbar
    vertex, does not sit inside a violin body and does not cross the grey band edges."""
    from matplotlib.collections import PathCollection, PolyCollection, LineCollection
    ax.figure.canvas.draw()
    bb = leg.get_window_extent().transformed(ax.transData.inverted())
    pts, bodies = [], []
    for c in ax.collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()):
            pts.append(np.asarray(c.get_offsets(), float))
        elif isinstance(c, (PolyCollection, LineCollection)):
            for pth in c.get_paths():
                pts.append(pth.vertices)
                if isinstance(c, PolyCollection):
                    bodies.append(pth)
    pts = np.vstack(pts)
    n_in = int(np.sum((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)))
    corners = [(bb.x0, bb.y0), (bb.x0, bb.y1), (bb.x1, bb.y0), (bb.x1, bb.y1), ((bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2)]
    in_body = any(b.contains_point(c) for b in bodies for c in corners)
    crosses = any(bb.y0 <= e <= bb.y1 for e in band)
    return n_in == 0 and not in_body and not crosses, (bb, n_in, in_body, crosses)


def place_band_legend(ax, band, label):
    """Place the perfect-model-range legend at the first inside location that covers no data
    (2026-10-09: the lower-left legend covered the low AMIP tail)."""
    kw = dict(fontsize=8 * e5.FONT_SCALE + e5.FONT_ADD, frameon=True, facecolor="white", framealpha=0.9, edgecolor="white")
    for loc in ("lower right", "lower center", "upper center", "upper right", "upper left", "lower left"):
        leg = ax.legend(loc=loc, **kw)
        ok, (bb, n_in, in_body, crosses) = legend_clear(ax, leg, band)
        print(f"  legend panel {label} at '{loc}': box x {bb.x0:.2f}-{bb.x1:.2f}, y {bb.y0:.3f}-{bb.y1:.3f}; "
              f"points inside {n_in}, inside a violin {in_body}, crosses band edge {crosses} -> {'OK' if ok else 'reject'}")
        if ok:
            return leg
    raise RuntimeError(f"no empty legend location in panel {label}")


def region_r(m, e, region):
    """Area-weighted centred pattern r; 'tpac' = TPAC_BOX, else wp.region_metrics. Works on the
    2-deg grid or the 2.8-deg grid (wp.grid_of, from the map shape)."""
    if region != "tpac":
        return wp.region_metrics(m, e, region)[0]
    glat, glon = wp.grid_of(m)
    la0, la1, lo0, lo1 = TPAC_BOX
    sl = (glat >= la0) & (glat <= la1)
    so = (glon >= lo0) & (glon <= lo1)
    x, y = m[np.ix_(sl, so)], e[np.ix_(sl, so)]
    w = np.broadcast_to(np.cos(np.radians(glat[sl]))[:, None], x.shape)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, w = x[ok], y[ok], w[ok]
    xm, ym = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
    return np.sum(w * (x - xm) * (y - ym)) / np.sqrt(np.sum(w * (x - xm) ** 2) * np.sum(w * (y - ym) ** 2))


def box_line(ax, lo0, lo1, la0, la1):
    lons = np.r_[np.linspace(lo0, lo1, 50), np.full(20, lo1), np.linspace(lo1, lo0, 50), np.full(20, lo0)]
    lats = np.r_[np.full(50, la0), np.linspace(la0, la1, 20), np.full(50, la1), np.linspace(la1, la0, 20)]
    ax.plot(lons, lats, color="k", lw=1.6, transform=ccrs.PlateCarree(), zorder=6)


def gill_index(da, nodes):
    (_, lan, lon_n, _, _), sn = nodes["C. Pacific N (cyclone)"]
    (_, las, lon_s, _, _), ss = nodes["C. Pacific S (cyclone)"]
    mn, _, bn = pb.box_stats(da, lan, lon_n, sn)
    ms, _, bs = pb.box_stats(da, las, lon_s, ss)
    return 0.5 * (ms - mn), (lon_n, bn), (lon_s, bs)


def lobe_strengths(da, nodes):
    """Cyclonic strength of each gyre (box mean, signed so cyclonic > 0): NH cyclone psi < 0, SH cyclone psi > 0."""
    (_, lan, lon_n, _, _), sn = nodes["C. Pacific N (cyclone)"]
    (_, las, lon_s, _, _), ss = nodes["C. Pacific S (cyclone)"]
    mn, _, _ = pb.box_stats(da, lan, lon_n, sn)
    ms, _, _ = pb.box_stats(da, las, lon_s, ss)
    return -mn, ms


def main():
    era = wp.load("era5").isel(member_id=0)
    nodes = pb.nodes
    g_era, (lon_n, bn), (lon_s, bs) = gill_index(era, nodes)
    g_era = float(g_era[0])
    e_map = wp.regrid28(era).values   # 2026-10-10: correlations on the 2.8-deg NeuralGCM grid

    gill, rt, rx, grids = {}, {}, {}, {}
    lobeN, lobeS = {}, {}
    gsig = {}
    print("G trend significance (OLS, AR(1) n_eff, two-sided p<0.05):")
    p_era = series_p("era5", wp_labels("era5")[:1], np.array([g_era]))
    print(f"  ERA5 G trend p = {p_era[0]:.4g}")
    for key, vk in KEYMAP.items():
        da = wp.load(key)
        g, _, _ = gill_index(da, nodes)
        labs = wp_labels(key)
        assert len(labs) == np.asarray(g).size, key
        gsig[vk] = series_p(key, labs, np.asarray(g)) < 0.05
        gill[vk] = g if RAW else g / g_era
        if LOBES:
            lobeN[vk], lobeS[vk] = (np.asarray(x) for x in lobe_strengths(da, nodes))
        grids[key] = wp.regrid28(da).values
        m = np.array([region_r(x, e_map, r) for x in grids[key] for r in (TROP, "extratropics")])
        rt[vk], rx[vk] = m[0::2], m[1::2]
        keep = np.array([l.split("_")[0] not in DROP_MODELS.get(key, ()) for l in labs])
        if not keep.all():   # grids[key] stays complete: the perfect-model band indexes it by label
            print(f"  {key}: dropped {int((~keep).sum())} outlier members of {sorted(DROP_MODELS[key])}; {int(keep.sum())} plotted")
            gill[vk], gsig[vk], rt[vk], rx[vk] = (np.asarray(a)[keep] for a in (gill[vk], gsig[vk], rt[vk], rx[vk]))
            if LOBES:
                lobeN[vk], lobeS[vk] = lobeN[vk][keep], lobeS[vk][keep]
    gill["ERA5"] = np.array([g_era if RAW else 1.0])
    if LOBES:
        n_era, s_era = (float(np.asarray(x)[0]) for x in lobe_strengths(era, nodes))
        lobeN["ERA5"], lobeS["ERA5"] = np.array([n_era]), np.array([s_era])
        print(f"ERA5 lobes: N {n_era:+.2f}, S {s_era:+.2f}, mean {0.5 * (n_era + s_era):+.2f} (= G {g_era:+.2f}) 1e6 m2/s per {NY} yr")
        print(f"  {'ensemble':<18}{'n':>4}{'N mean':>8}{'N/ERA5':>8}{'S mean':>8}{'S/ERA5':>8}{'S/N':>6}")
        for vk in ORDER:
            nm_, sm_ = lobeN[vk].mean(), lobeS[vk].mean()
            print(f"  {vk:<18}{lobeN[vk].size:>4}{nm_:>8.2f}{nm_ / n_era:>8.2f}{sm_:>8.2f}{sm_ / s_era:>8.2f}{sm_ / nm_:>6.2f}")
        print(f"  {'ERA5':<18}{1:>4}{n_era:>8.2f}{1:>8.2f}{s_era:>8.2f}{1:>8.2f}{s_era / n_era:>6.2f}")

    # perfect-model range (pairwise member r within one model)
    sets = {}   # AMIP single-model ensembles only (>= 5 f1 members): internal variability within a physics model
    labs = [str(x) for x in xr.open_dataset(os.path.join(wp.IN_DIR, "amip_hsf250_trend_1981_2014.nc"))["member_label"].values]
    labs = [l for l in labs if wp.F1.search(l.split("_")[-1]) and l not in wp.EXCLUDE]
    for model in sorted({l.split("_")[0] for l in labs}):
        idx = [i for i, l in enumerate(labs) if l.split("_")[0] == model]
        if len(idx) >= 5:
            sets["AMIP:" + model] = grids["amip"][idx]
    ceil = {r: [np.mean([region_r(a, b, r if r != "tropics" else TROP) for a, b in itertools.combinations(m, 2)])
                for m in sets.values()] for r in ("tropics", "extratropics")}

    print(f"ERA5 Gill index G = {g_era:+.2f} (1e6 m2/s per {NY} yr)")
    print(f"perfect-model range: tropics {min(ceil['tropics']):.2f}-{max(ceil['tropics']):.2f}, "
          f"extratropics {min(ceil['extratropics']):.2f}-{max(ceil['extratropics']):.2f} ({len(sets)} ensembles)")
    print(f"  {'ensemble':<18}{'n':>4}{'G/G_ERA5':>10}{'5-95% / range':>16}{'ERA5 inside':>12}{'r trop':>8}{'r extra':>9}")
    for vk in ORDER:
        g = gill[vk] / (g_era if RAW else 1.0)
        lo, hi = (np.percentile(g, [5, 95]) if g.size >= 10 else (g.min(), g.max()))
        print(f"  {vk:<18}{g.size:>4}{g.mean():>10.2f}{f'{lo:.2f}-{hi:.2f}':>16}{'yes' if lo <= 1 <= hi else 'no':>12}"
              f"{rt[vk].mean():>8.2f}{rx[vk].mean():>9.2f}")

    fig = plt.figure(figsize=(14.6, 10.2 if AB else (15.6 if SST else (17.5 if WITH_EXTRA else 14.2))))   # 2026-10-11: map ~25% larger (user)
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0 if WITH_EXTRA else 1.3, 3.3 if WITH_EXTRA else (1.0 if AB else (2.6 if SST else 2.2))], hspace=0.22 if AB else 0.10)
    inner = (outer[1].subgridspec(1, 1) if AB else outer[1].subgridspec(2, 1, hspace=0.48, height_ratios=[1.0, 1.4]) if SST
             else outer[1].subgridspec(3 if WITH_EXTRA else 2, 1, hspace=0.55))
    gs = [outer[0]] + [inner[i] for i in range(1 if AB else (3 if WITH_EXTRA else 2))]
    if LOBES:   # map plus two violin rows
        plt.close(fig)
        fig = plt.figure(figsize=(14.6, 14.6))
        outer = GridSpec(2, 1, figure=fig, height_ratios=[1.3, 2.1], hspace=0.16)
        inner = outer[1].subgridspec(2, 1, hspace=0.55)
        gs = [outer[0], inner[0], inner[1]]

    ax = fig.add_subplot(gs[0], projection=ccrs.Robinson(central_longitude=200))
    core = era.sel(lon=slice(0, 359.99)).coarsen(lat=4, lon=4, boundary="trim").mean()
    cmap = wp.build_diverging_cmap("Blues", "Oranges")
    norm = mpl.colors.BoundaryNorm(wp.PLOT_LEVELS, ncolors=cmap.N, extend="both")
    cf = ax.pcolormesh(core["lon"], core["lat"], core.values, cmap=cmap, norm=norm, shading="nearest",
                       transform=ccrs.PlateCarree(), rasterized=True)
    # stippling: ERA5 eddy psi250 trend significant at p<0.05 (OLS, AR(1) n_eff, two-sided), from
    # compute_hsf250_era5_ar1.py; dots on a 3-degree grid where most underlying cells are significant (2026-10-09)
    sp = xr.open_dataset(os.path.join(wp.IN_DIR, "era5_hsf250_eddy_trend_ar1_p_1981_2014.nc"))["p"]
    fsig = (sp < 0.05).astype(float).coarsen(lat=12, lon=12, boundary="trim").mean()
    la2, lo2 = np.meshgrid(fsig["lat"].values, fsig["lon"].values, indexing="ij")
    k = fsig.values >= 0.5
    ax.scatter(lo2[k], la2[k], s=4.0, c="k", marker=".", linewidths=0, transform=ccrs.PlateCarree(), zorder=3,
               rasterized=True)
    print(f"stippled {int(k.sum())} of {k.size} 3-degree cells")
    # rotational eddy wind trend implied by the plotted eddy psi trend (2026-10-09)
    psi_si = core.values * wp.SCALE   # back to m2/s per 34 yr
    ur, vr = rotational_wind(psi_si, core["lat"].values, core["lon"].values)
    clat, clon = core["lat"].values, core["lon"].values
    for nm, hemi in (("C. Pacific N (cyclone)", 1), ("C. Pacific S (cyclone)", -1)):
        (_, la_c, lo_c, _, _), _ = nodes[nm]
        i_lo = int(np.argmin(np.abs(clon - lo_c)))
        un = ur[int(np.argmin(np.abs(clat - (la_c + 6)))), i_lo]
        us = ur[int(np.argmin(np.abs(clat - (la_c - 6)))), i_lo]
        # cyclonic: NH counterclockwise (u<0 to the north, u>0 to the south); SH clockwise
        ok = (un < 0 < us) if hemi == 1 else (un > 0 > us)
        print(f"  rotational wind sign check {nm}: u north {un:+.2f}, u south {us:+.2f} m/s per {NY} yr "
              f"-> {'cyclonic' if ok else 'NOT cyclonic'}")
        if not ok:
            raise RuntimeError(f"rotational wind sign check failed at {nm}")
    QSTEP = 8                                     # arrows every 8 deg
    th = (slice(1, None, QSTEP), slice(3, None, QSTEP))
    LO, LA = np.meshgrid(clon[th[1]], clat[th[0]])
    uq, vq = ur[th], vr[th]
    spd = np.hypot(uq, vq)
    keep = (np.abs(LA) <= 75) & np.isfinite(spd)
    smax = float(np.nanmax(spd[keep]))
    keep &= spd >= 0.10 * smax
    ref = min((0.5, 1.0, 2.0, 3.0, 5.0), key=lambda r: abs(r - float(np.percentile(spd[keep], 75))))
    print(f"  rotational wind trend: max {float(np.nanmax(np.hypot(ur, vr)[np.abs(clat) <= 75])):.2f} m/s per {NY} yr "
          f"(1-deg field, |lat|<=75); plotted max {smax:.2f}; {int(keep.sum())} arrows; key {ref:g} m/s per {NY} yr")
    # longest arrow about 1.6 grid spacings (the extra factor 3 compensates for cartopy's
    # rescaling of vectors in the Robinson projection, checked on the rendered figure)
    qscale = smax / (1.6 * QSTEP / 360.0) / 3.0 * 1.33   # x1.33: arrows ~25% shorter (user, 2026-10-09)
    q = ax.quiver(LO[keep], LA[keep], uq[keep], vq[keep], color="k", transform=ccrs.PlateCarree(),
                  scale=qscale, scale_units="width", width=0.0011, headwidth=4.55, headlength=5.2,
                  headaxislength=4.55, zorder=5)   # heads ~30% larger than 3.5/4/3.5 (user, 2026-10-09)
    # key in the empty lower-left corner of the Robinson axes, outside the globe
    ax.quiverkey(q, X=0.03, Y=0.02, U=ref, label=f"{ref:g} m s$^{{-1}}$ / {NY} yr", labelpos="E",
                 coordinates="axes", fontproperties={"size": 9})
    ax.coastlines(lw=0.6)
    ax.set_global()
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, lw=0.35, color="0.6", alpha=0.35, ls="--",
                      xlocs=np.arange(-180, 181, 60), ylocs=np.arange(-60, 61, 30))
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 9}
    for lo, (a, b) in ((lon_n, bn), (lon_s, bs)):
        box_line(ax, lo - pb.DLON, lo + pb.DLON, a, b)
    ax.set_anchor("S")
    ax.apply_aspect()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0 + 0.08 * pos.height, 0.011, 0.84 * pos.height])
    cb = fig.colorbar(cf, cax=cax, orientation="vertical", drawedges=True)
    cb.set_ticks(wp.CBAR_TICKS)
    cb.set_label(f"10$^6$ m$^2$ s$^{{-1}}$ / {NY} yr", fontsize=10)
    ax.set_title("ERA5 eddy $\\psi_{250}$ trend (1981-2014)", fontsize=12, weight="bold")
    ax.text(-0.06, 1.03, "a", transform=ax.transAxes, fontsize=11, weight="bold")

    ax = fig.add_subplot(gs[1])
    s5._draw_violin_panel(ax, gill, "b", ylabel=(f"Rossby gyre couplet strength\n(10$^6$ m$^2$ s$^{{-1}}$ / {NY} yr)" if RAW else "Rossby gyre couplet strength\n(relative to ERA5)"),
                          title="Matsuno-Gill response in 250 hPa eddy $\\psi_{250}$ trend (1981-2014)", keys=ORDER,
                          sig=gsig, marker_style="edge_sig")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    violin_axes = [ax]
    if LOBES:
        ax.remove()
        violin_axes = []
        (_, lan, lon_n, _, _), _ = nodes["C. Pacific N (cyclone)"]
        (_, las, lon_s, _, _), _ = nodes["C. Pacific S (cyclone)"]
        def _lon(x):
            x = (x + 180) % 360 - 180
            return f"{abs(x):.0f}°{'E' if x >= 0 else 'W'}"
        for i, (vals, letter, nm, (a, b), lo) in enumerate(((lobeN, "b", "Northern", bn, lon_n), (lobeS, "c", "Southern", bs, lon_s))):
            ax = fig.add_subplot(gs[1 + i])
            latr = f"{abs(a):g}-{abs(b):g}°N" if b > 0 else f"{abs(b):g}-{abs(a):g}°S"
            s5._draw_violin_panel(ax, vals, letter,
                                  ylabel=f"Cyclonic gyre strength\n(10$^6$ m$^2$ s$^{{-1}}$ / {NY} yr)",
                                  title=f"{nm} gyre of the Matsuno-Gill couplet ({latr}, {_lon(lo - pb.DLON)}-{_lon(lo + pb.DLON)})",
                                  keys=ORDER, marker_style="edge_fill")
            ax.legend(frameon=False, fontsize=8, loc="upper right")
            violin_axes.append(ax)
    for row, (r, vals, letter, label) in enumerate((("tropics", rt, "c", ("Tropical Pacific (30°S-30°N, 120°E-80°W)" if TPAC else "Tropical (30°S-30°N)")),
                                                    ("extratropics", rx, "d", "Extratropical (30-80°N/S)"))[:0 if (SST or AB) else (2 if WITH_EXTRA else 1)], start=2):
        ax = fig.add_subplot(gs[row])
        ax.axhspan(min(ceil[r]), max(ceil[r]), color="0.85", zorder=0, lw=0, label="AMIP perfect-model range\n(correlation between members\nof the same AMIP model)")
        s5._draw_violin_panel(ax, vals, letter, ylabel="Eddy $\\psi_{250}$ pattern\ncorrelation with ERA5",
                              title=f"{label} pattern correlation with ERA5", keys=ORDER,
                              marker_style="edge_fill")
        ax.set_ylim(-0.3 if r == "extratropics" else min(0.5, np.floor(10 * min(v.min() for v in vals.values())) / 10), 1.0)
        ax.legend(fontsize=8, loc="lower left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="white")
        ax._band = (min(ceil[r]), max(ceil[r]))   # for place_band_legend after font scaling
        violin_axes.append(ax)

    if SST:
        import fig6_sst_panel as fsp
        ax_s = fsp.draw(fig.add_subplot(gs[2]), DROP_MODELS, letter="c")
    e5.scale_fonts(fig, e5.FONT_SCALE)
    for a_ in fig.axes:   # raise panel letters clear of the top tick labels
        for t in a_.texts:
            if t.get_text() in ("a", "b", "c", "d"):
                x0, _ = t.get_position()
                t.set_position((x0, 1.09 if t.get_text() != "a" else 1.05))
    for a in violin_axes:
        for t in a.get_xticklabels():
            t.set_fontsize(12)
    for a, lab in zip(violin_axes[1:] if not LOBES else [], "cd"):   # perfect-model-range legends, checked against the data
        place_band_legend(a, a._band, lab)
    if SST:
        for t in ax_s.get_xticklabels():
            t.set_fontsize(12)
        fsp.place_legend(fig, ax_s)
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, "fig6_hsf250_gill_summary_1981_2014" + ("_raw" if RAW else "") + ("" if TPAC else "_wholetropics") + ("_sst" if SST else "") + ("_lobes" if LOBES else ""))
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {stem}.png/.pdf")


if __name__ == "__main__":
    main()
