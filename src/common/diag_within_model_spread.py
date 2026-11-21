#!/usr/bin/env python
"""
Within-model spread of 1981-2014 trend metrics (2026-10-11): each AI/hybrid ensemble versus single AMIP models with
>= 5 f1 members (members of one physics model differ only through internal variability).

For each metric: SD (ddof=1) of member trends per ensemble; reference = the SDs of single AMIP models with >= 5
members (median and range) and their pooled within-model variance; F-test of each ensemble's variance against the
pooled AMIP within-model variance (two-sided p). AMIP-piForcing is multi-model and is shown for context only.
Land tas (Fig. 1) is skipped: the surface trend files lost the AMIP model labels (brain: cmip6-amip6-archives.md).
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
import pandas as pd
import xarray as xr
from scipy import stats

sys.argv = [sys.argv[0]]
import plot_va_jja_pattern_corr as v
import fig3_tropical_humidity_t250 as f3
import fig6_jja_wave_train as ws

BASE = paths.CTB_DIR
F3_TO_V = {"amip": "AMIP", "amip_piforcing": "AMIP_PIFORCING", "NeuralGCM37": "NGCM"}
ORDER = v.ORDER
DROP = ("MPI-ESM-1-2-HAM",)   # Figure 6 outlier; dropped from the couplet metric only


def from_f3(var):
    out = {}
    for k3 in f3.SCATTER_ORDER:
        ds = f3.load(k3)
        if ds is None:
            continue
        t, ok = f3.trend(ds, var)
        labs = [str(x) for x in ds["member_label"].values] if "member_label" in ds else [k3] * t.size
        out[F3_TO_V.get(k3, k3)] = (t[ok], [l for l, o in zip(labs, ok) if o])
    return out


def from_fig4(var):
    d = pd.read_csv(os.path.join(BASE, "data/figures/reordered_panels_f1/fig_sh_djf_jet_shift_ua_ta_violin_1981-2014.csv"),
                    comment="#")
    d = d[d["variable"] == var]
    return {k: (g["trend_per_34yr"].values, [str(m) for m in g["member"].values]) for k, g in d.groupby("dataset")
            if k != "ERA5"}


def from_fig5():
    era = v.load("ERA5")[0][0]
    signs = [np.sign(ws.box_mean(era, la, lo)) for la, lo in ws.CENTRES]
    W, F = {}, {}
    for k in ORDER:
        maps, labs = v.load(k)
        W[k] = (np.array([np.mean([s * ws.box_mean(m, la, lo) for s, (la, lo) in zip(signs, ws.CENTRES)]) for m in maps]), labs)
        F[k] = (np.array([ws.waf_terms(m)[0] for m in maps]), labs)
    return W, F


def from_gill():
    out = {}
    for k3 in f3.SCATTER_ORDER:
        p = os.path.join(BASE, "data/gill_series", f"{k3}_G_psi250_1981_2014.nc")
        if not os.path.exists(p):
            continue
        G = xr.open_dataset(p)["G"]
        if "member" not in G.dims:
            G = G.expand_dims(member=[0])
        labs = [str(x) for x in G["member_label"].values] if "member_label" in G.coords else [k3] * G.sizes["member"]
        g = G.sel(year=slice(1981, 2014)).values
        keep = np.isfinite(g).all(1) & (np.abs(g).sum(1) > 0) & np.array([l.split("_")[0] not in DROP for l in labs])
        yrs = np.arange(1981, 2015)
        out[F3_TO_V.get(k3, k3)] = (np.array([np.polyfit(yrs, x, 1)[0] * 34 for x in g[keep]]),
                                    [l for l, kk in zip(labs, keep) if kk])
    return out


def evaluate(name, data):
    vals, labs = data["AMIP"]
    models = {}
    for x, l in zip(vals, labs):
        models.setdefault(l.split("_")[0], []).append(x)
    big = {m: np.array(x) for m, x in models.items() if len(x) >= 5}
    sds = np.array([x.std(ddof=1) for x in big.values()])
    dfp = sum(len(x) - 1 for x in big.values())
    pooled = sum(((x - x.mean()) ** 2).sum() for x in big.values()) / dfp
    print(f"\n{name}: AMIP single-model SD median {np.median(sds):.3g} (range {sds.min():.3g}-{sds.max():.3g}, "
          f"{len(big)} models), pooled {np.sqrt(pooled):.3g}")
    rows = []
    for k in ORDER:
        if k == "AMIP" or k not in data:
            continue
        x = np.asarray(data[k][0], float)
        x = x[np.isfinite(x)]
        if x.size < 3:
            continue
        sd = x.std(ddof=1)
        F = sd ** 2 / pooled
        p = 2 * min(stats.f.cdf(F, x.size - 1, dfp), stats.f.sf(F, x.size - 1, dfp))
        where = "below range" if sd < sds.min() else ("above range" if sd > sds.max() else "within range")
        verdict = ("smaller" if F < 1 else "larger") if p < 0.05 else "n.s."
        rows.append((k, x.size, sd, sd / np.median(sds), where, p, verdict))
        print(f"  {k:<18}{x.size:>4}  SD {sd:>8.3g}  ratio {sd / np.median(sds):>5.2f}  {where:<13}  p {p:>7.3f}  {verdict}")
    return rows


def main():
    metrics = {}
    q = from_f3("q850_ocean")
    metrics["Tropical ocean q850 trend (Fig. 3)"] = q
    metrics["Tropical T250 trend (Figs. 2-3)"] = from_f3("t250")
    metrics["SH DJF jet shift dU (Fig. 4)"] = from_fig4("ua")
    metrics["SH DJF temperature gradient dT (Fig. 4)"] = from_fig4("ta")
    W, F = from_fig5()
    metrics["Wave-train index W (Fig. 5b)"] = W
    metrics["Eastward wave-activity flux (Fig. 5c)"] = F
    metrics["Gill couplet trend (Fig. 6b)"] = from_gill()
    summary = {}
    for name, data in metrics.items():
        for k, n, sd, ratio, where, p, verdict in evaluate(name, data):
            summary.setdefault(k, []).append((name, ratio, verdict))
    print("\nSummary: ratio of ensemble SD to the median single-AMIP-model SD; F-test verdict vs pooled AMIP within-model")
    names = list(metrics)
    print(f"  {'ensemble':<18}" + "".join(f"{n.split(' (')[0][:14]:>16}" for n in names))
    for k in ORDER:
        if k not in summary:
            continue
        d = {n: (r, vd) for n, r, vd in summary[k]}
        cells = []
        for n in names:
            if n in d:
                r, vd = d[n]
                cells.append(f"{r:.2f}{'-' if vd == 'smaller' else ('+' if vd == 'larger' else ' ')}")
            else:
                cells.append("-")
        print(f"  {k:<18}" + "".join(f"{c:>16}" for c in cells))
    print("  ('-' suffix = significantly smaller, '+' = significantly larger, p < 0.05)")


if __name__ == "__main__":
    main()
