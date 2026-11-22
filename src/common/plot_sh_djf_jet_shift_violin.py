#!/usr/bin/env python
"""
SH DJF jet-shift indices as two violin + scatter rows (figS5 panel-m style).

(a) the y-axis of fig01_poleward_jet_shift_scatter panel c,
    dU = [u](60-50S) - [u](40-30S), 450-550 hPa mean, cos(lat)-weighted;
(b) its x-axis, dT = [T](40-20S) - [T](80-60S), 125-255 hPa mean;
each as an OLS trend over DJF 1981-2014 (season year Y = Dec(Y-1)+Jan(Y)+Feb(Y),
so Dec 1980 - Feb 2014), per 34 yr. One dot per member; violins for
ensembles; ERA5 as a horizontal line. Panel styling is shared with figS5 panel m
through figS7_va250_trend_maps._draw_violin_panel.

Why not panel c's numbers: the files behind panel c are mostly 1981-2020 fits
(ERA5, NeuralGCM, both ACE2 ensembles, all AIMIP models; n=40 from r/stderr),
AMIP-piForcing is a 35-season fit, and every product built with
aimip_utils.seasonal (resample QS-DEC) labels DJF by its December year, so
AMIP's "1981-2014" is Dec 1981 - Dec 2014 with a lone December as its last
season. Here every source is refitted over the same 34 complete seasons:
  - AMIP: data/sh_djf_jet_index/*_amip_* from the combined 180x360 monthly files.
  - main_trends domain_timeseries (QS-DEC labels, verified member-by-member
    against the slope files and against monthly recomputation): label L -> L+1.
  - data/sh_djf_jet_index/ (compute_sh_djf_jet_index.py, from monthly ua):
    ace2_37, ace2_fixed, amip_piforcing, cBottle-1-3.
  - Old ta and ua series were verified to reproduce panel c's slope files.
A member is used only if all 34 seasons are finite.

Run through run_f1.py so AMIP / AMIP-piForcing are restricted to f1:
    python run_f1.py plot_sh_djf_jet_shift_violin.py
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

import csv
import os
import sys

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)

import plot_fig1_poleward_jet_shift_scatter as f1s  # noqa: E402
from figS7_va250_trend_maps import _draw_violin_panel  # noqa: E402

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "figures", "reordered_panels")
OLD_TS_DIR = os.path.join(f1s.DATA_DIR, "domain_timeseries")
NEW_TS_DIR = os.path.join(BASE_DIR, "data", "sh_djf_jet_index")
START_YEAR, END_YEAR = 1981, 2014
N_YEARS = END_YEAR - START_YEAR + 1

# violin key (figS5 naming) -> (directory, file pattern, label offset to season year).
# {v} is the variable (ua/ta).
SOURCES = {
    "ERA5":             (OLD_TS_DIR, "{v}_era5_djf_sh_domain_timeseries_1979_2022.nc", 1),
    "AMIP":             (NEW_TS_DIR, "{v}_amip_djf_sh_jet_index_1979_2022.nc", 0),
    "AMIP_PIFORCING":   (NEW_TS_DIR, "{v}_amip_piforcing_djf_sh_jet_index_1979_2022.nc", 0),
    "NGCM":             (OLD_TS_DIR, "{v}_ngcm_djf_sh_domain_timeseries_1979_2023.nc", 1),
    "NeuralGCM":        (OLD_TS_DIR, "{v}_NeuralGCM_djf_sh_aimip_domain_timeseries_1979_2024.nc", 1),
    "NeuralGCM-HRD":    (OLD_TS_DIR, "{v}_NeuralGCM-HRD_djf_sh_aimip_domain_timeseries_1979_2024.nc", 1),
    "ACE2-ERA5":        (OLD_TS_DIR, "{v}_ACE2-ERA5_djf_sh_aimip_domain_timeseries_1979_2024.nc", 1),
    "ACE2_37":          (NEW_TS_DIR, "{v}_ace2_37_djf_sh_jet_index_1979_2022.nc", 0),
    "ACE2_FIXED":       (NEW_TS_DIR, "{v}_ace2_fixed_djf_sh_jet_index_1979_2022.nc", 0),
    "MD-1p5":           (OLD_TS_DIR, "{v}_MD-1p5_djf_sh_aimip_domain_timeseries_1979_2024.nc", 1),
    "ArchesWeather":    (OLD_TS_DIR, "{v}_ArchesWeather_djf_sh_aimip_domain_timeseries_1979_2024.nc", 1),
    "ArchesWeatherGen": (OLD_TS_DIR, "{v}_ArchesWeatherGen_djf_sh_aimip_domain_timeseries_1979_2024.nc", 1),
    "cBottle-1-3":      (NEW_TS_DIR, "{v}_cBottle-1-3_djf_sh_jet_index_1979_2022.nc", 0),
}
# panel c domains (lat1, lat2, layer hPa) and axis text
VARS = {
    "ua": dict(domain=("-60:-50", "-40:-30", "450:550"), units="m s$^{-1}$",
               ylabel="$\\Delta$U [(60–50°S) − (40–30°S), 500 hPa]\n(m s$^{-1}$ / 34 yr)",
               title="SH DJF jet shift"),
    "ta": dict(domain=("-40:-20", "-80:-60", "125:255"), units="K",
               ylabel="$\\Delta$T [(40–20°S) − (80–60°S), 150 hPa]\n(K / 34 yr)",
               title="SH DJF upper-level temperature contrast"),
}

AIMIP_KEYS = ["NeuralGCM", "NeuralGCM-HRD", "ACE2-ERA5", "MD-1p5",
              "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"]
SCATTER_KEY = {"ERA5": "ERA5", "AMIP": "AMIP", "AMIP-piForcing": "AMIP_PIFORCING",
               "ngcm": "NGCM", "ace2_37": "ACE2_37", "ace2_fixed": "ACE2_FIXED",
               **{f"aimip_{k}": k for k in AIMIP_KEYS}}

CAPTION = f"""CAPTION MUST STATE:
  - (a) DJF zonal-mean u, cos(lat)-weighted (60-50S) minus (40-30S), averaged over
    the model levels in 450-550 hPa; positive = poleward shift/strengthening of the
    SH jet (the y-axis of fig01 panel c).
  - (b) DJF zonal-mean T, (40-20S) minus (80-60S), averaged over the model levels in
    125-255 hPa; positive = increased upper-level equator-to-pole contrast (the
    x-axis of fig01 panel c).
  - OLS trend over DJF {START_YEAR}-{END_YEAR} (Dec {START_YEAR - 1} - Feb {END_YEAR}, 34 complete
    seasons), per {N_YEARS} yr; one dot per ensemble member.
  - Violins: kernel density of members; black bar = ensemble mean; whiskers = 5-95th
    percentile of members. Horizontal black line = ERA5.
  - AMIP and AMIP-piForcing restricted to CMIP6 forcing variant f1 (see run_f1 log).
  - Values differ from fig01 panel c, whose inputs are mostly 1981-2020 fits.
  - Both rows use the same members: those with 34 complete seasons of BOTH ua and
    ta (matched by member label).
  - Member spread is internal variability (plus model spread for AMIP); no
    significance test is applied."""


def _labels(ds, da):
    if "member_id" not in da.dims:
        return ["single"]
    labs = ds.attrs.get("member_labels", "")
    labs = labs.split(",") if labs else []
    if len(labs) != da.sizes["member_id"]:
        labs = [str(m) for m in da["member_id"].values]
    return labs


def load_trends(var):
    years = np.arange(START_YEAR, END_YEAR + 1)
    trends, members, dropped, files = {}, {}, {}, {}
    domain = VARS[var]["domain"]
    for key, (d, pattern, offset) in SOURCES.items():
        fname = pattern.format(v=var)
        path = os.path.join(d, fname)
        files[key] = path
        if not os.path.exists(path):
            print(f"  {key:<18} MISSING INPUT, omitted from figure: {path}")
            continue
        ds = xr.open_dataset(path)
        da = ds["timeseries"]
        a = da.attrs
        if (str(a.get("lat1")), str(a.get("lat2")), str(a.get("lev_range_hpa"))) != domain:
            raise ValueError(f"{fname}: domain attrs do not match {domain}")
        labs = _labels(ds, da)
        da = da.assign_coords(time=da["time"].astype(int) + offset)
        if "member_id" not in da.dims:
            da = da.expand_dims(member_id=[0])
        missing = sorted(set(years) - set(da["time"].values))
        if missing:
            raise ValueError(f"{fname}: season years {missing[:3]}... not in file")
        sub = da.sel(time=years).transpose("member_id", "time").values
        vals, keep, bad = [], [], []
        for lab, y in zip(labs, sub):
            if np.all(np.isfinite(y)):
                vals.append(np.polyfit(years.astype(float), y, 1)[0] * N_YEARS)
                keep.append(lab)
            else:
                bad.append(lab)
        trends[key] = np.array(vals)
        members[key] = keep
        dropped[key] = bad
        print(f"  {key:<18} n={len(vals):>3}  mean={np.mean(vals):+6.2f}"
              + (f"  dropped {len(bad)} incomplete" if bad else "") + f"  ({fname})")
    return trends, members, dropped, files


def panel_c_means(var):
    cfg = {"ta": ((-40, -20), (-80, -60), (125, 255), "SH dT"),
           "ua": ((-60, -50), (-40, -30), (450, 550), "SH dU")}
    agg = {}
    for name, x, y, _ in f1s._compute_points_for_domain("djf", "SH", cfg):
        k = SCATTER_KEY.get(name)
        if k is not None:
            agg.setdefault(k, []).append(y if var == "ua" else x)
    return {k: (float(np.mean(v)), len(v)) for k, v in agg.items()}


def main():
    rows = ["ua", "ta"]
    results = {}
    for var in rows:
        print(f"\nSH DJF {var} index trends, DJF {START_YEAR}-{END_YEAR}:")
        trends, members, dropped, files = load_trends(var)
        results[var] = (trends, members, files)
        print(f"Comparison with fig01 panel c {'y' if var == 'ua' else 'x'}-values (mostly 1981-2020 fits):")
        pc = panel_c_means(var)
        print(f"  {'dataset':<18}{'this fig':>10}{'n':>5}{'panel c':>10}{'n':>5}")
        for k, v in trends.items():
            m, n = pc.get(k, (np.nan, 0))
            print(f"  {k:<18}{np.mean(v):>+10.2f}{len(v):>5}{m:>+10.2f}{n:>5}")
        for k, bad in dropped.items():
            if bad:
                print(f"  dropped (incomplete {START_YEAR}-{END_YEAR}) {k}: {', '.join(bad)}")

    # Same members in both rows: keep only members with a complete trend for
    # every variable (matched by label), so the ua and ta violins compare the
    # same ensembles.
    for k in SOURCES:
        common = set.intersection(*[set(results[v][1].get(k, [])) for v in rows])
        for v in rows:
            tr, mem, _ = results[v]
            if k not in tr:
                continue
            keep = [i for i, lab in enumerate(mem[k]) if lab in common]
            if len(keep) != len(mem[k]):
                print(f"  {v} {k}: {len(mem[k]) - len(keep)} member(s) without the other variable dropped")
            tr[k] = tr[k][keep]
            mem[k] = [mem[k][i] for i in keep]
        print(f"  {k:<18} common members in both rows: {len(common)}")

    # one shared category list so a dataset missing from one row leaves a gap
    # rather than shifting every later violin under the wrong tick label
    keys = [k for k in SOURCES if k != "ERA5"]
    missing = {var: [k for k in keys if results[var][0].get(k, np.array([])).size == 0] for var in rows}
    if any(missing.values()):
        print(f"  EMPTY SLOTS (no data): {missing}")
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 3.9 * len(rows)), sharex=True)
    for i, (ax, var) in enumerate(zip(axes, rows)):
        _draw_violin_panel(ax, results[var][0], "abcdefgh"[i],
                           ylabel=VARS[var]["ylabel"],
                           title=f"{VARS[var]['title']} ({START_YEAR}-{END_YEAR})", keys=keys)
        # panel m's upper-left ERA5 legend sits on the AMIP violin here
        if i == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper right")
        else:
            ax.get_legend().remove()
    # category labels on every row (sharex would hide them on the top row)
    axes[0].tick_params(axis="x", labelbottom=True)
    fig.align_ylabels(axes)
    fig.subplots_adjust(hspace=0.45)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = os.path.join(OUTPUT_DIR, f"fig_sh_djf_jet_shift_ua_ta_violin_{START_YEAR}-{END_YEAR}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Per-member values alongside the figure. run_f1 only redirects savefig, so
    # mirror its directory choice: under run_f1, xr.open_dataset is its wrapper.
    under_f1 = getattr(xr.open_dataset, "__name__", "") == "_open_dataset"
    csv_dir = OUTPUT_DIR + "_f1" if under_f1 else OUTPUT_DIR
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, os.path.basename(stem) + ".csv")
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        fh.write(f"# script: {os.path.abspath(__file__)}\n")
        fh.write(f"# SH DJF indices as fig01 panel c; OLS over DJF {START_YEAR}-{END_YEAR} "
                 f"(Dec {START_YEAR - 1}-Feb {END_YEAR}), per {N_YEARS} yr\n")
        w = csv.writer(fh)
        w.writerow(["variable", "dataset", "member", "trend_per_34yr", "units", "file"])
        for var in rows:
            trends, members, files = results[var]
            for k, v in trends.items():
                for lab, val in zip(members[k], v):
                    w.writerow([var, k, lab, f"{val:.4f}", VARS[var]["units"].replace("$", ""), files[k]])
    os.replace(tmp, csv_path)
    print(f"  saved {csv_path}")

    print("\n" + CAPTION)


if __name__ == "__main__":
    main()
