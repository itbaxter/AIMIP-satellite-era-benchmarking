#!/usr/bin/env python
"""
Fig. 4 (plot_sh_djf_jet_shift_violin_era5zm.py) with a fifth panel below panel d:
DJF global-mean temperature trend at 50 hPa, per member, against ERA5.

Panels a-d are drawn by the same code and inputs as
plot_sh_djf_jet_shift_violin_era5zm.py, unchanged. Panel e reads
data/glob_strat_ta/ta50_*_djf_glob_1979_2022.nc (compute_glob_strat_ta_index.py):
zonal mean, cos(lat)-weighted global mean at 50 hPa, OLS trend over DJF
1981-2014 (34 complete seasons) per 34 yr. 50 hPa is the AIMIP output level that
is in the stratosphere at every latitude and that every Fig. 4 source provides
(cBottle-1-3 has no 100 hPa). The 100 hPa trends are printed for the caption and
the robustness check, not plotted. Filled markers: member trend significant at
p < 0.05 (OLS t-test with AR(1) effective sample size), as in b and d. Panel e
uses every member with 34 complete seasons at 50 hPa; it is not restricted to
the members matched between b and d.

Run through run_f1.py so AMIP / AMIP-piForcing are restricted to f1:
    python run_f1.py fig4_sh_jet_shift.py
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)

import plot_sh_djf_jet_shift_violin_era5zm as ez  # noqa: E402  (also sets the ACE2 display names)
import compute_glob_strat_ta_index as gs  # noqa: E402
from trend_sig_ar1 import ar1_trend_test  # noqa: E402

base, s5 = ez.base, ez.s5
START_YEAR, END_YEAR, N_YEARS = base.START_YEAR, base.END_YEAR, base.N_YEARS
STRAT_LEV = 50
STRAT_YLABEL = f"Global-mean T, {STRAT_LEV} hPa\n(K / 34 yr)"
STRAT_TITLE = f"DJF global-mean {STRAT_LEV} hPa temperature"


def load_strat(lev):
    """{key: per-member OLS trend per N_YEARS}, {key: significance}, {key: path} from glob_strat_ta."""
    years = np.arange(START_YEAR, END_YEAR + 1)
    trends, sig, files = {}, {}, {}
    for key in base.SOURCES:
        path = gs.out_path(key, lev)
        if not os.path.exists(path):
            print(f"  {key:<18} no {lev} hPa series, omitted: {path}")
            continue
        ds = xr.open_dataset(path)
        da = ds["timeseries"]
        if da.attrs.get("lev_hpa") != str(lev):
            raise ValueError(f"{path}: lev_hpa {da.attrs.get('lev_hpa')} != {lev}")
        sub = da.sel(time=years).transpose("member_id", "time").values
        tr, sg = [], []
        for y in sub:
            if np.all(np.isfinite(y)):
                b, p, _, _ = ar1_trend_test(y, years.astype(float))
                tr.append(b * N_YEARS)
                sg.append(p < ez.ALPHA)
        trends[key], sig[key], files[key] = np.array(tr), np.array(sg, bool), path
        print(f"  {key:<18} n={len(tr):>3}  mean={np.mean(tr):+6.2f} K  "
              f"5-95%=[{np.percentile(tr, 5):+.2f}, {np.percentile(tr, 95):+.2f}]  sig {int(np.sum(sg))}/{len(sg)}")
    return trends, sig, files


def main():
    rows = ["ua", "ta"]
    results = {}
    for var in rows:
        print(f"\nSH DJF {var} index trends, DJF {START_YEAR}-{END_YEAR}:")
        trends, members, dropped, files = base.load_trends(var)
        results[var] = (trends, members, files)
    for k in base.SOURCES:   # same member matching as ez.main
        common = set.intersection(*[set(results[v][1].get(k, [])) for v in rows])
        for v in rows:
            tr, mem, _ = results[v]
            if k not in tr:
                continue
            keep = [i for i, lab in enumerate(mem[k]) if lab in common]
            tr[k] = tr[k][keep]
            mem[k] = [mem[k][i] for i in keep]
    member_sig = {}
    for var in rows:
        pv = ez.member_pvals(var)
        tr, mem, _ = results[var]
        member_sig[var] = {}
        for k in tr:
            arr = np.array([pv[k][lab][0] for lab in mem[k]])
            slp = np.array([pv[k][lab][1] for lab in mem[k]])
            if not np.allclose(slp, tr[k], rtol=1e-6, atol=1e-9):
                raise RuntimeError(f"{var} {k}: significance series do not reproduce the violin trends")
            member_sig[var][k] = arr < ez.ALPHA
    zm = {}
    for var in rows:
        trend, clim, sig, sig_fdr, path = ez.era5_zm_trend(var)
        if not np.isclose(ez.box_index(trend, var), float(results[var][0]["ERA5"][0]), atol=1e-3):
            raise RuntimeError(f"ERA5 {var} cross-section does not reproduce the violin ERA5 value")
        zm[var] = (trend, clim, sig)

    print(f"\nDJF global-mean T trends, {START_YEAR}-{END_YEAR}, per {N_YEARS} yr:")
    strat = {}
    for lev in gs.LEVELS:
        print(f" {lev} hPa:")
        strat[lev] = load_strat(lev)
    s_tr, s_sig, _ = strat[STRAT_LEV]

    keys = [k for k in base.SOURCES if k != "ERA5"]
    fig = plt.figure(figsize=(14.6, 16.6))
    grid = GridSpec(3, 2, figure=fig, width_ratios=[1, 2.6], wspace=0.30, hspace=0.42)
    for i, var in enumerate(rows):
        ax_zm = fig.add_subplot(grid[i, 0])
        ax_v = fig.add_subplot(grid[i, 1])
        ez.draw_zm(ax_zm, var, *zm[var], "abcd"[2 * i])
        s5._draw_violin_panel(ax_v, results[var][0], "abcd"[2 * i + 1],
                              ylabel=base.VARS[var]["ylabel"],
                              title=f"{base.VARS[var]['title']} ({START_YEAR}-{END_YEAR})", keys=keys,
                              sig=member_sig[var], marker_style="edge_sig")
        if i == 0:
            ax_v.legend(frameon=False, fontsize=8, loc="upper right")
        else:
            ax_v.get_legend().remove()
    ax_e = fig.add_subplot(grid[2, 1])
    s5._draw_violin_panel(ax_e, s_tr, "e", ylabel=STRAT_YLABEL,
                          title=f"{STRAT_TITLE} ({START_YEAR}-{END_YEAR})", keys=keys,
                          sig=s_sig, marker_style="edge_sig")
    if ax_e.get_legend() is not None:
        ax_e.get_legend().remove()

    ez.scale_fonts(fig, ez.FONT_SCALE)
    os.makedirs(base.OUTPUT_DIR, exist_ok=True)
    stem = os.path.join(base.OUTPUT_DIR,
                        f"fig_sh_djf_jet_shift_ua_ta_violin_era5zm_strat_{START_YEAR}-{END_YEAR}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n" + base.CAPTION)
    print(f"""  - Left column (a, c) as in plot_sh_djf_jet_shift_violin_era5zm.py.
  - (e) DJF global-mean (zonal mean, cos(lat)-weighted) temperature at {STRAT_LEV} hPa,
    OLS trend over the same 34 seasons per {N_YEARS} yr; one dot per member, every member
    with 34 complete seasons (not the b/d matched subset). {STRAT_LEV} hPa is used because it is an
    AIMIP output level in the stratosphere at all latitudes and available from every
    source (cBottle-1-3 has no 100 hPa output). Filled markers: p < {ez.ALPHA}, OLS t-test
    with AR(1) effective sample size. 100 hPa values are printed above.""")


if __name__ == "__main__":
    main()
