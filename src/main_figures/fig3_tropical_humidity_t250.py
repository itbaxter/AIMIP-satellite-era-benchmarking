#!/usr/bin/env python
"""
Tropical (20S-20N) q850 time series in the layout and colours of fig4
(aimip/version_01/fig1_land_temperature_trends.py), with a bottom
scatter of the 1981-2014 tropical-mean q850 trend (x) against the tropical-mean
T250 trend (y). Fonts about 20% larger than fig4.

Inputs: data/tropical_q850_t250/<key>_tropical_q850_t250_annual.nc from
compute_tropical_q850_t250_timeseries.py (fixed ERA5 topography mask, ps < 875 hPa
removed; fixed land-sea mask). MASK selects which q850 series is plotted
(q850_ocean, q850_all or q850_land); the stats for all three are printed.

AMIP and AMIP-piForcing are restricted to forcing variant f1 from the member
labels. Physics-based models are shown to 2014, as in fig4.

    python fig3_tropical_humidity_t250.py [q850_ocean|q850_all|q850_land]
Output: data/figures/reordered_panels_f1/fig_tropical_q850_t250_split_<mask>.{png,pdf}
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
import re
import sys

import numpy as np
import xarray as xr
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy import stats

from trend_sig_ar1 import ar1_trend_test
# 2026-10-11: shared AMIP member exclusions (CMCC-CM2-HR4_r1i1p1f1 SST defect, CESM2-WACCM-FV2_r2i1p1f1,
# GISS-E2-1-G_r1i1p1f1 piForcing), as in Figures 5 and 6
from plot_fig6_wavepath_profiles import EXCLUDE

BASE_DIR = paths.CTB_DIR
IN_DIR = os.path.join(BASE_DIR, "data", "tropical_q850_t250")
OUT_DIR = os.path.join(BASE_DIR, "data", "figures", "reordered_panels_f1")
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
MASK = ARGS[0] if ARGS else "q850_ocean"
ELLIPSES = "--ellipses" in sys.argv
MASK_TEXT = {"q850_ocean": "ocean", "q850_all": "land + ocean", "q850_land": "land"}
Q_NAME = {"q850_ocean": "Tropical ocean-only q850", "q850_all": "Tropical q850",
          "q850_land": "Tropical land-only q850"}
Y0, Y1 = 1981, 2014
NY = Y1 - Y0 + 1
CLIM = (1981, 1999)
PHYSICS_END = 2014

mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 11})
FS_TITLE, FS_LABEL, FS_TICK, FS_LEG, FS_LETTER = 13, 11.5, 10.5, 9.5, 15

# fig4 palette (MODEL_COLORS2)
_C = ["#B80058", "#FF5CAA", "#EBAC23", "#B24502", "#008CF9", "#5954D6", "#00C6F8",
      "#00A76C", "#65FFC8", "#FEAE7C", "#EDC1F5", "#D163E6", "#00BBAD", "#878500"]
# 2026-10-09: colours follow Fig. 6 (figS6_va250_trend_maps._VIOLIN_COLORS) for every dataset
# except DLESyM (Fig. 1 colour): amip silver -> lightgray, ACE2_FIXED silver -> #5954D6,
# MD-1p5 #FEAE7C -> tab:orange, DLESyM #6A9AC8 -> #878500 (not plotted here).
COLORS = {"amip": "lightgray", "amip_piforcing": _C[1], "NeuralGCM": _C[2], "NeuralGCM37": _C[2], "NeuralGCM-HRD": _C[3],
          "ACE2_37": _C[4], "ACE2_FIXED": "#5954D6", "ACE2-ERA5": _C[6], "MD-1p5": "tab:orange",
          "DLESyM": "#878500", "ArchesWeather": _C[10], "ArchesWeatherGen": _C[11], "cBottle-1-3": "#00BBAD"}
SCATTER_EDGE = {"ACE2_FIXED": "#5954D6"}   # silver points need a distinguishing edge in panel e
# 2026-11-04: colour-blind-safe palette, one colour per model in every figure (aimip_palette.py)
import sys as _sys
import aimip_palette  # noqa: E402
import matplotlib as _mpl  # noqa: E402
aimip_palette.recolor(COLORS, "fig3")
SCATTER_EDGE = {"ACE2_FIXED": COLORS["ACE2_FIXED"]}
_mpl.rcParams["legend.handlelength"] = aimip_palette.LEGEND_HANDLELENGTH
LABELS = {"amip": "AMIP", "amip_piforcing": "AMIP-\npiForcing", "NeuralGCM": "NeuralGCM (AIMIP)",
          "NeuralGCM37": "NeuralGCM",
          "NeuralGCM-HRD": "NeuralGCM-HRD", "ACE2_37": "ACE2-ERA5\n(full forcing)",
          "ACE2_FIXED": "ACE2-ERA5\n(fixed CO$_2$)", "ACE2-ERA5": "ACE2-1-ERA5\n(AIMIP)",
          "MD-1p5": "MD-1p5", "DLESyM": "DLESyM", "ArchesWeather": "ArchesWeather-V2",
          "ArchesWeatherGen": "ArchesWeatherGen-V2", "cBottle-1-3": "cBottle-1-3"}
PANELS = [
    ("a", "Physics-based Models", ["amip", "amip_piforcing"], dict(ncol=3)),
    ("b", "Hybrid Models", ["NeuralGCM37", "NeuralGCM", "NeuralGCM-HRD"], dict(ncol=2)),
    ("c", "ACE2-ERA5 (SFNO)", ["ACE2_37", "ACE2_FIXED", "ACE2-ERA5"], dict(ncol=2)),
    ("d", "AIMIP data-driven Models",
     ["MD-1p5", "DLESyM", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"], dict(ncol=2)),
]
ZORDER = {"ArchesWeather": 8, "ArchesWeatherGen": 9, "cBottle-1-3": 7, "DLESyM": 6, "MD-1p5": 5,
          "ACE2_FIXED": 3, "ACE2_37": 4, "ACE2-ERA5": 5}
SCATTER_ORDER = ["amip", "amip_piforcing", "NeuralGCM37", "NeuralGCM", "NeuralGCM-HRD", "ACE2_37", "ACE2_FIXED",
                 "ACE2-ERA5", "MD-1p5", "DLESyM", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"]
AI_KEYS = ["NeuralGCM37", "NeuralGCM", "NeuralGCM-HRD", "ACE2-ERA5", "MD-1p5", "DLESyM", "ArchesWeather",
           "ArchesWeatherGen", "cBottle-1-3"]
F1 = re.compile(r"r\d+i\d+p\d+f1$")
PHYS_KEYS = ("amip", "amip_piforcing")
# panel e dashed ellipse (user, 2026-11-05): the pooled AIMIP submissions as in Methods, i.e. without the 37-member
# NeuralGCM and ACE2-ERA5 runs, ACE2-ERA5 fixed CO2 and MD-1p5
AIMIP_POOL = [k for k in AI_KEYS if k not in ("NeuralGCM37", "MD-1p5")]
# panel e: one marker shape per panel group of a-d (user, 2026-10-09); colours stay per model
GROUP_MARKER = {"a": "o", "b": "D", "c": "s", "d": "^"}
MARKER = lambda key: next(GROUP_MARKER[l] for l, _, ks, _ in PANELS if key in ks)  # noqa: E731
# NeuralGCM (37) shares the NeuralGCM colour (Fig. 6 scheme): thin, lighter lines and down-triangles distinguish it
CHI2_95 = 5.991  # 95% contour of a 2-D Gaussian
# panel e reanalysis markers (user, 2026-11-03; JRA-3Q thick plus 2026-11-04): MERRA-2 and JRA-3Q next to ERA5. q850 from
# /project/tas1/itbaxter/aimip/tools/reanalysis_q850_tropical.py (same masks as this figure), T250 from
# reanalysis_t250_tropical.py (full 20S-20N band, as t250 here).
REAN_DIR = "/project/tas1/itbaxter/aimip/reanalysis_q850"
REAN = {"merra2": dict(label="MERRA-2", marker="X", s=190, lw=0.5, ms=10),
        "jra3q": dict(label="JRA-3Q", marker="P", s=190, lw=0.5, ms=10)}


def reanalysis_trends():
    """{product: (q trend, T250 trend)} per NY yr over Y0-Y1 for MASK; products with incomplete years omitted."""
    import pandas as pd
    q = pd.read_csv(os.path.join(REAN_DIR, "tropical_q850_annual_era5_merra2_jra3q.csv"), comment="#").set_index("year")
    tp = os.path.join(REAN_DIR, "tropical_t250_annual_merra2_jra3q.csv")
    if not os.path.exists(tp):
        print(f"  reanalysis T250 file missing, MERRA-2/JRA-3Q not plotted: {tp}")
        return {}
    t = pd.read_csv(tp).set_index("year")
    yrs = np.arange(Y0, Y1 + 1)
    out = {}
    for p in REAN:
        qs, ts = q[f"{p}_{MASK}"].reindex(yrs).values, t[p].reindex(yrs).values
        if not (np.isfinite(qs).all() and np.isfinite(ts).all()):
            print(f"  {p}: incomplete {Y0}-{Y1} series, not plotted")
            continue
        out[p] = (np.polyfit(yrs, qs, 1)[0] * NY, np.polyfit(yrs, ts, 1)[0] * NY)
        print(f"  {REAN[p]['label']}: {MASK} {out[p][0]:+.3f} g/kg, T250 {out[p][1]:+.3f} K per {NY} yr")
    return out


def load(key):
    path = os.path.join(IN_DIR, f"{key}_tropical_q850_t250_annual.nc")
    if not os.path.exists(path):
        return None
    ds = xr.open_dataset(path)
    labs = [str(x) for x in (ds["member_label"].values if "member_label" in ds
                             else ds.attrs.get("member_label", "").split(","))]
    if key in ("amip", "amip_piforcing"):
        for lab in labs:
            if lab in EXCLUDE:
                print(f"  {key}: dropped {lab} ({EXCLUDE[lab]})")
        keep = [i for i, lab in enumerate(labs) if F1.search(lab.split("_")[-1]) and lab not in EXCLUDE]
        print(f"  {key}: kept {len(keep)} of {len(labs)} members with variant f1 (EXCLUDE removed)")
        ds = ds.isel(member_id=keep)
        ds = ds.sel(year=slice(None, PHYSICS_END))
    if key in ("ACE2_37", "ACE2_FIXED"):
        # final 2022 year is corrupt in some members (e.g. ACE2_37_1980-11-16: q850 -1 g/kg,
        # T250 missing); fig4 also stops these runs at 2021
        ds = ds.sel(year=slice(None, 2021))
    return ds


def trend(ds, var):
    """Per-member trend per NY yr; NaN for members without all NY years."""
    s = ds[var].sel(year=slice(Y0, Y1))
    if s.sizes["year"] != NY:
        raise ValueError(f"{var}: {s.sizes['year']} of {NY} years present")
    y = s.values.astype(float).reshape(-1, NY)
    t = np.arange(Y0, Y1 + 1, dtype=float)
    out = np.full(y.shape[0], np.nan)
    ok = np.isfinite(y).all(axis=1)
    out[ok] = [np.polyfit(t, v, 1)[0] * NY for v in y[ok]]
    return out, ok


def trend_p(ds, var):
    """Per-member AR(1)-n_eff two-sided p of the Y0-Y1 OLS trend (trend_sig_ar1)."""
    s = ds[var].sel(year=slice(Y0, Y1))
    y = s.values.astype(float).reshape(-1, NY)
    t = np.arange(Y0, Y1 + 1, dtype=float)
    return np.array([ar1_trend_test(v, t)[1] if np.isfinite(v).all() else np.nan for v in y])


def corr_report(pts, label):
    """Across-ensemble correlation of ensemble-mean trends."""
    if len(pts) < 4:
        return
    x, y = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
    r, p = stats.pearsonr(x, y)
    slope = np.polyfit(x, y, 1)[0]
    print(f"    {label}: r={r:+.2f} p={p:.3f} n={len(pts)} slope={slope:.2f} K per g/kg")


def group_ids(keys, labels):
    """One group per model: AMIP members by model name, other ensembles by key."""
    return [lab.split("_")[0] if k in PHYS_KEYS else k for k in keys for lab in labels[k]]


def group_points(keys, xs, ys, labels):
    """Members pooled, each weighted 1/(members in its model), so every model counts once."""
    px = np.concatenate([xs[k] for k in keys])
    py = np.concatenate([ys[k] for k in keys])
    g = np.array(group_ids(keys, labels))
    counts = {u: np.sum(g == u) for u in set(g)}
    return px, py, np.array([1.0 / counts[u] for u in g])


def weighted_cov(x, y, w):
    w = w / w.sum()
    mu = np.array([np.sum(w * x), np.sum(w * y)])
    d = np.vstack([x - mu[0], y - mu[1]])
    cov = (w * d) @ d.T / (1 - np.sum(w ** 2))
    return mu, cov


# 2026-10-10 (user): legends of the time-series panels a-d must not overlap any plotted line
# (members, ERA5, the 2014 dashed line, the zero line). Checked on the rendered figure: the legend
# box (display coordinates) against every Line2D of the axes, each line densified by linear
# interpolation between its vertices (so segments crossing the box are caught).
TS_LEG_LOCS = ("upper left", "upper right", "lower left", "lower right", "upper center", "lower center")
TS_LEG_SIZES = (FS_LEG, 9.0, 8.5, 8.0)


def _legend_hits(ax, leg, nsub=40):
    """Number of densified line points of ax inside the legend box (display coordinates)."""
    bb = leg.get_window_extent()
    hits = 0
    for ln in ax.lines:
        x = np.asarray(ln.get_xdata(orig=False), float)
        y = np.asarray(ln.get_ydata(orig=False), float)
        xy = ln.get_transform().transform(np.c_[x, y])
        ok = np.isfinite(xy).all(1)
        for a, b, oa, ob in zip(xy[:-1], xy[1:], ok[:-1], ok[1:]):
            if not (oa and ob):
                continue
            t = np.linspace(0.0, 1.0, nsub)[:, None]
            seg = a + t * (b - a)
            hits += int(np.sum((seg[:, 0] >= bb.x0) & (seg[:, 0] <= bb.x1) &
                               (seg[:, 1] >= bb.y0) & (seg[:, 1] <= bb.y1)))
    return hits


def _free_legend(fig, ax, leg_kw):
    """First legend placement (font size, location, ncol) of the time-series panel that covers no line."""
    pref = leg_kw.get("ncol", 1)
    for fs in TS_LEG_SIZES:
        for loc in TS_LEG_LOCS:
            for ncol in [pref] + [n for n in (1, 2, 3) if n != pref]:
                leg = ax.legend(fontsize=fs, handlelength=aimip_palette.LEGEND_HANDLELENGTH, columnspacing=0.8,
                                loc=loc, ncol=ncol,
                                frameon=True, facecolor="white", framealpha=0.85, edgecolor="white")
                fig.canvas.draw()
                if _legend_hits(ax, leg) == 0:
                    return leg, (fs, loc, ncol)
                leg.remove()
    return None, None


def place_ts_legends(fig, ts_axes, lo, hi):
    """Place each panel legend at a free spot; if a panel has none, raise the common y-axis top in
    0.05 g/kg steps (same scale in all four panels) until every panel has one."""
    top = hi
    while True:
        for _, ax, _ in ts_axes:
            ax.set_ylim(lo, top)
        found = {}
        for letter, ax, leg_kw in ts_axes:
            leg, how = _free_legend(fig, ax, leg_kw)
            if leg is None:
                break
            found[letter] = how
        else:
            break
        for _, ax, _ in ts_axes:
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        top = round(top + 0.05, 2)
        if top > hi + 1.0:
            raise RuntimeError("no free legend placement even with the y-axis top raised by 1 g/kg")
    if top != hi:
        print(f"  panels a-d: y-axis top raised from {hi} to {top} g/kg so that every legend is free")
    for letter, (fs, loc, ncol) in found.items():
        print(f"  panel {letter} legend: '{loc}', ncol {ncol}, {fs:g} pt, no line inside (y {lo} to {top})")


def main():
    data = {k: load(k) for k in ["era5"] + SCATTER_ORDER}
    era5 = data.pop("era5")
    if era5 is None:
        raise SystemExit("ERA5 input missing")
    data = {k: v for k, v in data.items() if v is not None}

    # trends for panel e, and the statistics for every mask
    VARS = ("q850_ocean", "q850_all", "q850_land", "t250")
    trends = {v: {} for v in VARS}
    pvals = {v: {} for v in VARS}
    labels = {}
    for k, ds in list(data.items()) + [("era5", era5)]:
        tr = {v: trend(ds, v)[0] for v in VARS}
        both = np.all([np.isfinite(tr[v]) for v in VARS], axis=0)
        if (~both).any():
            print(f"  {k}: {int((~both).sum())} member(s) without complete q and T dropped from trends")
        for v in VARS:
            trends[v][k] = tr[v][both]
            pvals[v][k] = trend_p(ds, v)[both]
        labs = np.array([str(x) for x in ds["member_label"].values]) if "member_label" in ds else np.array([k] * both.size)
        labels[k] = labs[both]
    print("\n1981-2014 trends (ensemble means), per 34 yr:")
    print(f"  {'dataset':<16}{'n':>4}{'q_ocean':>9}{'q_all':>8}{'q_land':>8}{'T250':>8}")
    for k in ["era5"] + list(data):
        print(f"  {k:<16}{trends['t250'][k].size:>4}" + "".join(
            f"{np.mean(trends[v][k]):>+8.3f} " for v in ("q850_ocean", "q850_all", "q850_land", "t250")))
    print("\nAR(1) n_eff trend significance (p<0.05), members significant / total:")
    print(f"  {'dataset':<16}" + "".join(f"{v:>12}" for v in VARS) + f"{'both(' + MASK + ')':>22}")
    for k in ["era5"] + list(data):
        both_s = (pvals[MASK][k] < 0.05) & (pvals["t250"][k] < 0.05)
        print(f"  {k:<16}" + "".join(f"{int((pvals[v][k] < 0.05).sum()):>6}/{pvals[v][k].size:<5}"
                                     for v in VARS) + f"{int(both_s.sum()):>14}/{both_s.size}")
    print("  ERA5 p: " + ", ".join(f"{v}={pvals[v]['era5'][0]:.4g}" for v in VARS))
    print("\nAcross-ensemble correlation of ensemble-mean q850 and T250 trends:")
    for var in ("q850_ocean", "q850_all", "q850_land"):
        print(f"  {var}")
        mk = lambda keys: [(k, np.mean(trends[var][k]), np.mean(trends["t250"][k])) for k in keys  # noqa: E731
                           if k in data]
        corr_report(mk(list(data)), "all ensembles")
        corr_report(mk([k for k in AI_KEYS + ["ACE2_37", "ACE2_FIXED"]]), "AI models incl. ACE2 runs")
        corr_report(mk([k for k in AI_KEYS + ["ACE2_37", "ACE2_FIXED"] if k != "MD-1p5"]),
                    "AI models without MD-1p5")
        corr_report(mk(AIMIP_POOL), "AIMIP pool (5-member submissions without MD-1p5)")
        corr_report(mk(AIMIP_POOL + ["MD-1p5"]), "AIMIP submissions incl. MD-1p5")
        corr_report(mk(list(PHYS_KEYS)), "physics-based (AMIP, AMIP-piForcing)")

    fig = plt.figure(figsize=(9.2, 11.6))
    gs = GridSpec(3, 2, figure=fig, left=0.09, right=0.97, bottom=0.06, top=0.96,
                  wspace=0.27, hspace=0.36, height_ratios=[1, 1, 1.05])
    anom = lambda ds: ds[MASK] - ds[MASK].sel(year=slice(*CLIM)).mean("year")  # noqa: E731
    era_a = anom(era5)
    if "member_id" in era_a.dims:
        era_a = era_a.isel(member_id=0)
    allv = np.concatenate([anom(ds).values.ravel() for ds in data.values()] + [era_a.values])
    lo, hi = -0.4, 0.6   # fixed by the user (2026-10-09)
    print(f"panels a-d y-range fixed at {lo} to {hi}; data range {np.nanmin(allv):.3f} to {np.nanmax(allv):.3f} g/kg")
    ts_axes = []
    for idx, (letter, title, keys, leg) in enumerate(PANELS):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        ax.plot(era_a["year"], era_a, color="k", lw=2.2, zorder=10, label="ERA5")
        for key in keys:
            if key not in data:
                continue
            a = anom(data[key])
            for i in range(a.sizes["member_id"]):
                ax.plot(a["year"], a.isel(member_id=i), color=COLORS[key],
                        lw=0.7 if key == "NeuralGCM37" else 1.2, alpha=0.4 if key == "NeuralGCM37" else 0.9,
                        ls="--" if key == "NeuralGCM-HRD" else "-",
                        zorder=2 if key == "NeuralGCM37" else ZORDER.get(key, 5),
                        label=LABELS[key] if i == 0 else None)
        ax.axhline(0, ls="--", c="k", lw=0.8)
        ax.axvline(2014, ls="--", c="k", lw=0.8)
        ax.set_xlim(1978.5, 2025.5)
        ax.set_ylim(lo, hi)
        ax.set_title(title, fontsize=FS_TITLE, weight="bold")
        ax.set_ylabel(f"{Q_NAME[MASK]}\nanomaly (g kg$^{{-1}}$)", fontsize=FS_LABEL)
        ax.set_xlabel("Year", fontsize=FS_LABEL)
        ax.tick_params(labelsize=FS_TICK)
        ax.grid(alpha=0.3, linestyle=":")
        ax.text(-0.14, 1.05, letter, transform=ax.transAxes, fontsize=FS_LETTER, weight="bold")
        ts_axes.append((letter, ax, leg))
    place_ts_legends(fig, ts_axes, lo, hi)

    ax = fig.add_subplot(gs[2, :])
    xs, ys = trends[MASK], trends["t250"]
    handles = []
    for key in SCATTER_ORDER:
        if key not in data:
            continue
        c, ec = COLORS[key], "0.4"
        # 2026-10-09 (user): grey edge and model-colour fill on every member; no significance-based
        # unfilling in this panel (the AR(1) n_eff p values are still printed above)
        sg = np.ones(xs[key].size, bool)
        if sg.any():
            ax.scatter(xs[key][sg], ys[key][sg], s=52, marker=MARKER(key), facecolor=mpl.colors.to_rgba(c, 0.85),
                       edgecolor=ec, linewidth=0.6, zorder=ZORDER.get(key, 5) + 10)
        if (~sg).any():
            ax.scatter(xs[key][~sg], ys[key][~sg], s=52, marker=MARKER(key), facecolor="none",
                       edgecolor=ec, linewidth=0.6, zorder=ZORDER.get(key, 5) + 10)
        handles.append(Line2D([], [], ls="", marker=MARKER(key), ms=7.5, mfc=c, mec=ec, mew=0.6, alpha=0.9,
                              label=LABELS[key].replace("-\n", "-").replace("\n", " ")))
    if ELLIPSES:
        # 2026-10-09: thin unfilled outlines and a mean marker per group, after the user's reference scatter
        for name, keys, ec, ls in (("Physics-based models", [k for k in PHYS_KEYS if k in data], "0.65", "-"),
                                   ("AIMIP models", [k for k in AIMIP_POOL if k in data], "0.4", "--")):
            px, py, w = group_points(keys, xs, ys, labels)
            mu, cov = weighted_cov(px, py, w)
            vals, vecs = np.linalg.eigh(cov)
            ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
            wd, ht = 2 * np.sqrt(CHI2_95 * vals[1]), 2 * np.sqrt(CHI2_95 * vals[0])
            ax.add_patch(Ellipse(mu, wd, ht, angle=ang, fill=False, edgecolor=ec, lw=1.0, ls=ls, zorder=40))
            print(f"  {name}: weighted member r {cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]):+.2f}")
            handles.append(Line2D([], [], color=ec, lw=1.0, ls=ls, label=f"{name} 95% ellipse"))  # one line (user, 2026-11-05)
            print(f"  {name}: {len(px)} members in {len(set(group_ids(keys, labels)))} groups; weighted mean "
                  f"q={mu[0]:+.3f} T={mu[1]:+.3f}; sd q={np.sqrt(cov[0, 0]):.3f} T={np.sqrt(cov[1, 1]):.3f}; "
                  f"ellipse area {np.pi * np.sqrt(np.linalg.det(cov)) * CHI2_95:.4f}")
        # not drawn: the same ellipse statistics for the wider pools, for the text
        for name, keys in (("AMIP only", [k for k in ("amip",) if k in data]),
                           ("AIMIP incl. MD-1p5", [k for k in AIMIP_POOL + ["MD-1p5"] if k in data]),
                           ("all AI runs (old dashed ellipse)", [k for k in SCATTER_ORDER if k in data and k not in PHYS_KEYS])):
            px, py, w = group_points(keys, xs, ys, labels)
            mu, cov = weighted_cov(px, py, w)
            r_w = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
            print(f"  [not drawn] {name}: {len(px)} members in {len(set(group_ids(keys, labels)))} groups; "
                  f"ellipse area {np.pi * np.sqrt(np.linalg.det(cov)) * CHI2_95:.4f}; weighted member r {r_w:+.2f}")
    ax.scatter(xs["era5"], ys["era5"], marker="s", s=190, color="k", zorder=30)
    handles.insert(0, Line2D([], [], ls="", marker="s", ms=10, color="k", label="ERA5"))
    rean = reanalysis_trends()
    for p, (rx, ry) in rean.items():
        ax.scatter([rx], [ry], marker=REAN[p]["marker"], s=REAN[p]["s"], color="k", linewidths=REAN[p]["lw"],
                   zorder=31)
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel(f"{Q_NAME[MASK]} trend (g kg$^{{-1}}$ / {NY} yr)", fontsize=FS_LABEL)
    ax.set_ylabel(f"Tropical T250 trend (K / {NY} yr)", fontsize=FS_LABEL)
    ax.set_title(f"Tropical moistening and upper-level warming ({Y0}-{Y1})",
                 fontsize=FS_TITLE, weight="bold")
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(alpha=0.3, linestyle=":")
    ax.set_xlim(right=0.4)   # user, 2026-10-09
    # panel e legend (user, 2026-10-09): one entry per panel group, labelled with the a-d panel titles; marker
    # shape = group, neutral grey fill (colours are per model, as in a-d). Placed lower right with the largest
    # font (<= 9 pt) and smallest y-floor lowering for which the box contains no point, star or ellipse vertex.
    # 2026-11-05 (user): legend markers drawn smaller than the plotted ones, so none reaches its label
    ghandles = [Line2D([], [], ls="", marker="s", ms=7, color="k", label="ERA5")]
    ghandles += [Line2D([], [], ls="", marker=REAN[p]["marker"], ms=7.5, color="k",
                        mew=0.5, label=REAN[p]["label"]) for p in rean]
    for l, title, ks, _ in PANELS:
        ghandles.append(Line2D([], [], ls="", marker=GROUP_MARKER[l], ms=6.5, mfc="0.75", mec="0.3", mew=0.7,
                               label=title))
    ghandles += [h for h in handles if "ellipse" in h.get_label()]
    pts = np.vstack([np.c_[xs[k], ys[k]] for k in SCATTER_ORDER if k in data] + [np.c_[xs["era5"], ys["era5"]]]
                    + [np.array([v]) for v in rean.values()])
    ell = [ax.transData.inverted().transform(np.asarray(pt.get_verts())) for pt in ax.patches]
    y_data_min = min(pts[:, 1].min(), min((e[:, 1].min() for e in ell), default=pts[:, 1].min()))
    leg, done = None, False
    for extra in np.arange(0.05, 1.6, 0.05):
        for fsz in (9, 8.5, 8, 7.5, 7):
            ax.set_ylim(bottom=y_data_min - extra)
            if leg is not None:
                leg.remove()
            leg = ax.legend(handles=ghandles, fontsize=fsz, ncol=2, loc="lower right", frameon=True,
                            facecolor="white", framealpha=0.95, edgecolor="0.8", handletextpad=0.7,
                            columnspacing=1.2, labelspacing=0.5, borderpad=0.5, handlelength=2.0)
            fig.canvas.draw()
            ell = [ax.transData.inverted().transform(np.asarray(pt.get_verts())) for pt in ax.patches]
            bb = leg.get_window_extent().transformed(ax.transData.inverted())
            inside = lambda q: ((q[:, 0] >= bb.x0) & (q[:, 0] <= bb.x1) & (q[:, 1] >= bb.y0) & (q[:, 1] <= bb.y1)).any()  # noqa: E731
            if not inside(pts) and not any(inside(e) for e in ell):
                print(f"  panel e group legend: font {fsz} pt, y floor {y_data_min - extra:.2f}, no data inside")
                done = True
                break
        if done:
            break
    leg.set_zorder(100)
    ax.text(-0.07, 1.05, "e", transform=ax.transAxes, fontsize=FS_LETTER, weight="bold")

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, f"fig_tropical_q850_t250_split_{MASK}" + ("_ellipses" if ELLIPSES else ""))
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {stem}.png/.pdf")
    print(f"""
CAPTION MUST STATE:
  - (a-d) Annual-mean 20S-20N {MASK_TEXT[MASK]} q850, anomalies from each member's
    {CLIM[0]}-{CLIM[1]} mean; dashed line = end of AIMIP training (2014).
  - (e, --ellipses) 95% ellipses of the member trends, each model weighted equally.
  - Grid points with ERA5 {Y0}-{Y1} mean surface pressure below 875 hPa removed in every
    dataset (fixed mask); fixed land-sea mask.
  - (e) {Y0}-{Y1} OLS trends per {NY} yr; one point per ensemble member, star = ERA5,
    open star = MERRA-2, grey star = JRA-3Q (monthly means of 6-hourly analyses on their
    native grids, same masks). T250 is the full 20S-20N mean.""" + ("" if rean else """
  - MERRA-2 / JRA-3Q NOT plotted (inputs missing).""") + f"""
  - AMIP and AMIP-piForcing restricted to forcing variant f1; physics models end 2014.""")


if __name__ == "__main__":
    main()
