#!/usr/bin/env python
"""
SH DJF jet-shift violins (plot_sh_djf_jet_shift_violin.py) with the ERA5 DJF
zonal-mean trend cross-section beside each row.

Left column: ERA5 DJF zonal-mean u (row a) and T (row b), OLS trend over DJF
1981-2014 (Dec 1980 - Feb 2014, 34 seasons) per 34 yr, Southern Hemisphere,
1000-100 hPa. Contours are the 1981-2014 DJF climatology. The two boxes are the
index regions of the violin on the right: solid box = the region added, dashed
box = the region subtracted. Stippling marks local significance at p < 0.05
(t-test on the OLS slope with an AR(1) effective sample size from the detrended
residuals), as in the fig01 cross-sections. The fraction of points surviving
Benjamini-Hochberg FDR at q = 0.10 is printed for the caption, not plotted.

Right column: unchanged violins and member scatter from
plot_sh_djf_jet_shift_violin.py (same inputs, same member matching). The ACE2
category labels follow the manuscript naming: ACE2-1-ERA5 (AIMIP), ACE2-ERA5
(full forcing), ACE2-ERA5 (fixed CO2).

Inputs for the left column: process_AI/data/ua_era5.nc and ta_era5_djf.nc
(DJF zonal means, 0.25 deg, 37 levels). Their integer time labels are the
December year (checked 2026-10-07: they reproduce
domain_timeseries/{ua,ta}_era5_djf_sh_domain_timeseries_1979_2022.nc to 4e-6 at
zero shift), so label L is season year L+1, as in the violin script. The script
stops if the box mean of the cross-section trend does not reproduce the ERA5
violin value, which ties the two columns to the same numbers.

Run through run_f1.py so AMIP / AMIP-piForcing are restricted to f1:
    python run_f1.py plot_sh_djf_jet_shift_violin_era5zm.py
Output (redirected by run_f1): data/figures/reordered_panels_f1/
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

import numpy as np
import xarray as xr
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)

import plot_sh_djf_jet_shift_violin as base  # noqa: E402
import figS7_va250_trend_maps as s5  # noqa: E402
from figS4_figS5_ua_ta_zonal_mean_trends import build_diverging_cmap  # noqa: E402
from trend_sig_ar1 import ar1_trend_test  # noqa: E402

ERA5_ZM_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "process_AI", "data"))
ERA5_ZM = {"ua": ("ua_era5.nc", "u"), "ta": ("ta_era5_djf.nc", "t")}
LABEL_OFFSET = 1  # December-year label -> season year
START_YEAR, END_YEAR, N_YEARS = base.START_YEAR, base.END_YEAR, base.N_YEARS
ALPHA = 0.05   # local significance for stippling
FDR_Q = 0.10   # field significance, reported only

# Manuscript names for the ACE2 runs (this figure only; the shared dict in
# figS7_va250_trend_maps is not changed on disk).
s5._VIOLIN_DISPLAY = {**s5._VIOLIN_DISPLAY,
                      "ACE2-ERA5": "ACE2-1-\nERA5\n(AIMIP)",
                      "ACE2_37": "ACE2-\nERA5\n(full\nforcing)",
                      "ACE2_FIXED": "ACE2-\nERA5\n(fixed\nCO$_2$)"}

ZM_STYLE = {
    "ua": dict(levels=np.arange(-3, 3.01, 0.25), clim_levels=[5, 15, 25, 35],
               cbar="m s$^{-1}$ / 34 yr", title="ERA5 DJF U trend"),
    "ta": dict(levels=np.arange(-3, 3.01, 0.25), clim_levels=np.arange(205, 296, 15),
               cbar="K / 34 yr", title="ERA5 DJF T trend"),
}


def _parse_domain(var):
    plus, minus, lev = base.VARS[var]["domain"]
    f = lambda s: tuple(float(x) for x in s.split(":"))  # noqa: E731
    return f(plus), f(minus), f(lev)


def era5_zm_trend(var):
    fname, name = ERA5_ZM[var]
    path = os.path.join(ERA5_ZM_DIR, fname)
    da = xr.open_dataset(path)[name]
    da = da.assign_coords(time=da["time"].astype(int) + LABEL_OFFSET)
    years = np.arange(START_YEAR, END_YEAR + 1)
    missing = sorted(set(years) - set(da["time"].values))
    if missing:
        raise ValueError(f"{fname}: season years {missing[:3]}... missing")
    da = da.sel(time=years).sortby("latitude").sel(latitude=slice(-90, 0), level=slice(100, 1000))
    y = da.values.astype(float)                                  # (time, lev, lat)
    t = years.astype(float) - years.mean()
    slope = np.tensordot(t, y - y.mean(0), axes=(0, 0)) / np.sum(t ** 2)
    resid = y - y.mean(0) - slope[None] * t[:, None, None]
    r1 = np.sum(resid[1:] * resid[:-1], 0) / np.sum(resid ** 2, 0)
    n = len(years)
    n_eff = np.clip(n * (1 - r1) / (1 + r1), 3, n)
    se = np.sqrt(np.sum(resid ** 2, 0) / (n_eff - 2) / np.sum(t ** 2))
    p = 2 * stats.t.sf(np.abs(slope / se), n_eff - 2)
    sig = p < ALPHA
    sig_fdr = _fdr(p, FDR_Q)
    coords = dict(level=da["level"], latitude=da["latitude"])
    mk = lambda a: xr.DataArray(a, dims=("level", "latitude"), coords=coords)  # noqa: E731
    return mk(slope * N_YEARS), mk(y.mean(0)), mk(sig), mk(sig_fdr), path


def _fdr(p, q):
    flat = p.ravel()
    ok = np.isfinite(flat)
    order = np.argsort(flat[ok])
    ranked = flat[ok][order]
    m = ranked.size
    below = ranked <= q * np.arange(1, m + 1) / m
    out = np.zeros(m, bool)
    if below.any():
        out[order[: np.nonzero(below)[0].max() + 1]] = True
    full = np.zeros(flat.size, bool)
    full[np.nonzero(ok)[0]] = out
    return full.reshape(p.shape)


def box_index(field, var):
    """Index from a (level, lat) field exactly as the domain time series: cos(lat)-weighted
    lat mean, then plain mean over the levels in the layer, plus box minus minus box."""
    plus, minus, lev = _parse_domain(var)
    def mean(b):
        s = field.sel(latitude=slice(b[0], b[1]), level=slice(*lev))
        return float(s.weighted(np.cos(np.deg2rad(s.latitude))).mean("latitude").mean("level"))
    return mean(plus) - mean(minus)


def draw_zm(ax, var, trend, clim, sig, label):
    st = ZM_STYLE[var]
    lat, lev = trend["latitude"].values, trend["level"].values
    cf = ax.contourf(lat, lev, trend.values, levels=st["levels"],
                     cmap=build_diverging_cmap("Blues", "Oranges"), extend="both")
    if sig.values.any():
        ax.contourf(lat, lev, sig.values.astype(float), levels=[0.5, 1.5],
                    colors="none", hatches=["..."])
    c = ax.contour(lat, lev, clim.values, levels=st["clim_levels"], colors="k",
                   linewidths=0.5, alpha=0.6)
    for txt in ax.clabel(c, fmt="%1.0f", fontsize=7):
        txt.set_bbox(dict(boxstyle="round,pad=0.2", fc="white", alpha=0.5, lw=0))
    plus, minus, layer = _parse_domain(var)
    for (la, lb), ls in ((plus, "-"), (minus, "--")):
        ax.add_patch(Rectangle((la, layer[0]), lb - la, layer[1] - layer[0], fill=False,
                               ec="k", lw=1.4, ls=ls, zorder=5))
    ax.set_ylim(1000, 100)
    ax.set_yticks([1000, 800, 600, 400, 200])
    ax.set_xlim(-90, 0)
    ax.set_xticks(np.arange(-90, 1, 30))
    ax.set_xticklabels(["90°S", "60°S", "30°S", "0°"])
    ax.set_ylabel("Pressure (hPa)", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.set_title(st["title"], fontsize=12, weight="bold")
    ax.text(-0.16, 1.04, label, transform=ax.transAxes, fontsize=11, weight="bold")
    cb = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.13, fraction=0.06, aspect=30,
                      ticks=st["levels"][::4])
    cb.set_label(st["cbar"], fontsize=9)
    cb.ax.tick_params(labelsize=8)


FONT_SCALE = 1.2
FONT_ADD = 2.0          # points added to every text element after scaling
CATEGORY_ADD = 0.5      # model names under the violins (stacked, narrow columns)


CATEGORY_SCALE = 1.05   # multi-line model names on the violin axes have little room to grow


def scale_fonts(fig, factor):
    """Scale every text element (titles, labels, ticks, legends, annotations, colorbars) by one
    factor so the figure keeps its proportions."""
    for ax in fig.axes:
        items = [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        items += ax.get_yticklabels() + ax.texts
        leg = ax.get_legend()
        if leg is not None:
            items += leg.get_texts()
        for t in items:
            t.set_fontsize(t.get_fontsize() * factor + FONT_ADD)
        xt = ax.get_xticklabels()
        categorical = any(any(ch.isalpha() and ch not in "SNEW" for ch in t.get_text()) for t in xt)
        for t in xt:
            t.set_fontsize(t.get_fontsize() * CATEGORY_SCALE + CATEGORY_ADD if categorical
                           else t.get_fontsize() * factor + FONT_ADD)


def member_pvals(var):
    """AR(1)-n_eff OLS trend p per member label, from the same files, offsets and 34
    complete seasons as base.load_trends (2026-10-09; for filled/open markers).
    Also returns the slope per N_YEARS so the caller can check it against the violin."""
    years = np.arange(START_YEAR, END_YEAR + 1)
    out = {}
    for key, (d, pattern, offset) in base.SOURCES.items():
        path = os.path.join(d, pattern.format(v=var))
        if not os.path.exists(path):
            continue
        ds = xr.open_dataset(path)
        da = ds["timeseries"]
        labs = base._labels(ds, da)
        da = da.assign_coords(time=da["time"].astype(int) + offset)
        if "member_id" not in da.dims:
            da = da.expand_dims(member_id=[0])
        sub = da.sel(time=years).transpose("member_id", "time").values
        out[key] = {}
        for lab, y in zip(labs, sub):
            if np.all(np.isfinite(y)):
                b, pv, neff, _ = ar1_trend_test(y, years.astype(float))
                out[key][lab] = (pv, b * N_YEARS, neff)
    return out


def main():
    rows = ["ua", "ta"]
    results = {}
    for var in rows:
        print(f"\nSH DJF {var} index trends, DJF {START_YEAR}-{END_YEAR}:")
        trends, members, dropped, files = base.load_trends(var)
        results[var] = (trends, members, files)

    # same member matching as plot_sh_djf_jet_shift_violin.main
    for k in base.SOURCES:
        common = set.intersection(*[set(results[v][1].get(k, [])) for v in rows])
        for v in rows:
            tr, mem, _ = results[v]
            if k not in tr:
                continue
            keep = [i for i, lab in enumerate(mem[k]) if lab in common]
            tr[k] = tr[k][keep]
            mem[k] = [mem[k][i] for i in keep]

    # AR(1) n_eff significance per member, aligned with the matched members
    member_sig = {}
    print("\nMember trend significance (OLS, AR(1) n_eff, two-sided p<0.05):")
    for var in rows:
        pv = member_pvals(var)
        tr, mem, _ = results[var]
        member_sig[var] = {}
        for k in tr:
            arr = np.array([pv[k][lab][0] for lab in mem[k]])
            slp = np.array([pv[k][lab][1] for lab in mem[k]])
            if not np.allclose(slp, tr[k], rtol=1e-6, atol=1e-9):
                raise RuntimeError(f"{var} {k}: significance series do not reproduce the violin trends")
            member_sig[var][k] = arr < ALPHA
            extra = f"  p={arr[0]:.4g} n_eff={pv[k][mem[k][0]][2]:.1f}" if k == "ERA5" else ""
            print(f"  {var} {k:<18} {int(member_sig[var][k].sum()):>3}/{arr.size:<3}{extra}")

    zm = {}
    for var in rows:
        trend, clim, sig, sig_fdr, path = era5_zm_trend(var)
        from_zm = box_index(trend, var)
        from_ts = float(results[var][0]["ERA5"][0])
        print(f"  ERA5 {var}: box mean of cross-section trend {from_zm:+.4f}, "
              f"violin ERA5 line {from_ts:+.4f}  ({path})")
        if not np.isclose(from_zm, from_ts, atol=1e-3):
            raise RuntimeError(f"ERA5 {var} cross-section does not reproduce the violin ERA5 value")
        print(f"  ERA5 {var}: {sig.values.mean() * 100:.1f}% of plotted points stippled (local p<{ALPHA}); "
              f"{sig_fdr.values.mean() * 100:.1f}% survive BH FDR q={FDR_Q}")
        zm[var] = (trend, clim, sig)

    keys = [k for k in base.SOURCES if k != "ERA5"]
    fig = plt.figure(figsize=(14.6, 11.25))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 2.6], wspace=0.30, hspace=0.42)
    for i, var in enumerate(rows):
        ax_zm = fig.add_subplot(gs[i, 0])
        ax_v = fig.add_subplot(gs[i, 1])
        draw_zm(ax_zm, var, *zm[var], "abcd"[2 * i])
        s5._draw_violin_panel(ax_v, results[var][0], "abcd"[2 * i + 1],
                              ylabel=base.VARS[var]["ylabel"],
                              title=f"{base.VARS[var]['title']} ({START_YEAR}-{END_YEAR})", keys=keys,
                              sig=member_sig[var], marker_style="edge_sig")
        if i == 0:
            ax_v.legend(frameon=False, fontsize=8, loc="upper right")
        else:
            ax_v.get_legend().remove()

    scale_fonts(fig, FONT_SCALE)
    os.makedirs(base.OUTPUT_DIR, exist_ok=True)
    stem = os.path.join(base.OUTPUT_DIR,
                        f"fig_sh_djf_jet_shift_ua_ta_violin_era5zm_{START_YEAR}-{END_YEAR}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n" + base.CAPTION)
    print(f"""  - Left column (a, c): ERA5 DJF zonal-mean u and T trends over the same
    34 seasons, per {N_YEARS} yr; contours = DJF climatology (m s-1, K). Solid box =
    region added, dashed box = region subtracted in the index on the right.
    Stippling: local p < {ALPHA}, t-test on the OLS slope with AR(1) effective
    sample size from the detrended residuals. Not corrected for multiple testing;
    state the FDR (q = {FDR_Q}) fraction printed above.""")


if __name__ == "__main__":
    main()
