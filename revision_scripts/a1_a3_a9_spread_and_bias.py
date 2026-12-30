"""Revision analysis A1, A3 and A9 (response to the Stevens review, 2026-12-30).

A1  Spread ratios against AMIP and AMIP-piForcing separately. The released table (src/text_numbers/
    kp2_p5_95_table_noMD_20261104.py) pools AMIP and AMIP-piForcing members into one "physics-based" reference. Here
    the 5th-95th percentile width of the pooled AIMIP members is divided by the width of AMIP alone, AMIP-piForcing
    alone and the pooled reference, with and without MD-1p5.
A3  Per-model bias. For every model and ensemble, the ensemble-mean 1981-2014 trend minus ERA5, the ERA5 percentile
    within the model's own members, and whether ERA5 lies inside the model's 5th-95th percentile range.
A9  MD-1p5 robustness. The AIMIP and all-AI pools are summarised with and without MD-1p5 so that the text can state
    which results depend on it.

Metrics and member lists are those of the released figures (1981-2014 trends per 34 yr, members pooled with equal
weight). Run on Midway3 from this directory with
    export AIMIP_TRENDS_DATA=/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts MPLBACKEND=Agg
    /project/tas1/itbaxter/conda-envs/genpy3/bin/python a1_a3_a9_spread_and_bias.py [OUTDIR]
The released code must be importable; the default is ../src relative to this file.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("AIMIP_SRC", os.path.join(os.path.dirname(HERE), "src"))
for sub in ("supplementary_figures", "main_figures", "common"):
    sys.path.insert(0, os.path.join(SRC, sub))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
sys.argv = [sys.argv[0]]
os.makedirs(OUT, exist_ok=True)

import paths  # noqa: E402,F401
import diag_mip_spread_table as t  # noqa: E402
import diag_within_model_spread as d  # noqa: E402

AMIP = {"AMIP", "amip"}
PIF = {"AMIP_PIFORCING", "amip_piforcing"}
BIG = {"NGCM", "NeuralGCM37", "ACE2_37", "ACE2_FIXED"}
DROP = {"MD-1p5", "MD1P5", "md-1p5"}


def arr(data, k):
    x = np.asarray(data[k][0], float)
    return x[np.isfinite(x)]


def pool(data, keys):
    return np.concatenate([arr(data, k) for k in keys])


def width(x):
    lo, hi = np.percentile(x, [5, 95])
    return lo, hi, hi - lo


def era5_f3(var):
    ds = d.f3.load("era5")
    t_, ok = d.f3.trend(ds, var)
    return float(np.nanmean(t_[ok]))


def era5_fig4(var):
    c = d.pd.read_csv(os.path.join(d.BASE, "data/figures/reordered_panels_f1/"
                                   "fig_sh_djf_jet_shift_ua_ta_violin_1981-2014.csv"), comment="#")
    return float(c[(c["dataset"] == "ERA5") & (c["variable"] == var)]["trend_per_34yr"].mean())


def land_fig1():
    """Land 2 m temperature as in Fig. 1 (includes AMIP-piForcing), loaded as in text_numbers/fig1_pct_20261014.py."""
    path = os.path.join(SRC, "main_figures", "fig1_land_temperature_trends.py")
    src = open(path).read().rsplit("\nmain()", 1)[0]
    g = {"__name__": "fig1mod", "__file__": path}
    exec(compile(src, "fig1mod", "exec"), g)
    out, era = {}, np.nan
    for name, ds in g["_all_timeseries"]().items():
        a = np.asarray(g["compute_trends_from_timeseries"](ds, 1981, 2014)["land_trends"], float)
        a = a[np.isfinite(a) & (np.abs(a) > 1e-3)]
        key = {"amip": "AMIP", "amip_piForcing": "AMIP_PIFORCING", "ace2_37": "ACE2_37", "ace2": "ACE2_FIXED",
               "ACE2-1-ERA5": "ACE2-ERA5"}.get(name, name)
        if name.lower() == "era5":
            era = float(a.mean())
        else:
            out[key] = (a, [name] * a.size)
    return out, era


def _try(f, *a):
    try:
        return f(*a)
    except Exception as e:  # report and continue; the bias table then has no ERA5 reference for this metric
        print("  ERA5 unavailable", f.__name__, a, repr(e)[:100])
        return np.nan


land, land_era = land_fig1()
W, F = d.from_fig5()
era_map = d.v.load("ERA5")[0][0]
signs = [np.sign(d.ws.box_mean(era_map, la, lo)) for la, lo in d.ws.CENTRES]
era_W = float(np.mean([s * d.ws.box_mean(era_map, la, lo) for s, (la, lo) in zip(signs, d.ws.CENTRES)]))
era_F = float(d.ws.waf_terms(era_map)[0])
metrics = [("Land 2 m T", land, land_era),
           ("Tropical T250", d.from_f3("t250"), _try(era5_f3, "t250")),
           ("Tropical T850", t.t850(), np.nan),  # no AMIP-piForcing or ERA5 series in the released loader
           ("Tropical ocean q850", d.from_f3("q850_ocean"), _try(era5_f3, "q850_ocean")),
           ("SH DJF jet", d.from_fig4("ua"), _try(era5_fig4, "ua")),
           ("SH DJF gradient", d.from_fig4("ta"), _try(era5_fig4, "ta")),
           ("Wave-train W", W, era_W), ("Wave-activity flux", F, era_F),
           ("Gill couplet", d.from_gill(), np.nan)]

ratio_rows, bias_rows = [], []
for name, data, era in metrics:
    keys = [k for k in data if k.upper() != "ERA5"]
    A = [k for k in keys if k in AMIP]
    P = [k for k in keys if k in PIF]
    B = [k for k in keys if k in BIG]
    S = [k for k in keys if k not in AMIP | PIF | BIG]
    Sx = [k for k in S if k not in DROP]
    refs = {"AMIP": A, "AMIP-piForcing": P, "AMIP+piForcing pooled": A + P}
    cands = {"AIMIP": S, "AIMIP no MD-1p5": Sx, "all AI": S + B, "all AI no MD-1p5": Sx + B}
    for rl, rk in refs.items():
        if not rk:
            continue
        rlo, rhi, rw = width(pool(data, rk))
        for cl, ck in cands.items():
            lo, hi, w = width(pool(data, ck))
            ratio_rows.append([name, rl, cl, len(pool(data, rk)), len(pool(data, ck)), f"{rlo:.3f}", f"{rhi:.3f}",
                               f"{lo:.3f}", f"{hi:.3f}", f"{rw:.3f}", f"{w:.3f}", f"{w / rw:.2f}"])
    for k in keys:
        x = arr(data, k)
        lo, hi = np.percentile(x, [5, 95]) if x.size > 1 else (np.nan, np.nan)
        grp = "AMIP" if k in AMIP else "AMIP-piForcing" if k in PIF else "AI large ensemble" if k in B else "AIMIP"
        bias_rows.append([name, k, grp, x.size, f"{x.mean():.3f}", f"{era:.3f}", f"{x.mean() - era:+.3f}",
                          f"{100 * np.mean(x < era):.0f}", "yes" if lo <= era <= hi else "no"])

for fn, head, rows in (
        ("a1_a9_spread_ratios.csv", ["metric", "reference", "candidate", "n_ref", "n_cand", "ref_p5", "ref_p95",
                                     "cand_p5", "cand_p95", "ref_width", "cand_width", "ratio"], ratio_rows),
        ("a3_model_bias.csv", ["metric", "model", "group", "n_members", "ens_mean", "era5", "bias",
                               "era5_percentile_in_members", "era5_inside_p5_p95"], bias_rows)):
    with open(os.path.join(OUT, fn), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    print("wrote", os.path.join(OUT, fn), len(rows), "rows")

print("\nSpread ratio of the AIMIP pool (with MD-1p5; without in brackets), by reference ensemble")
for name, _, _ in metrics:
    parts = []
    for rl in ("AMIP", "AMIP-piForcing", "AMIP+piForcing pooled"):
        a = [r for r in ratio_rows if r[0] == name and r[1] == rl and r[2] == "AIMIP"]
        b = [r for r in ratio_rows if r[0] == name and r[1] == rl and r[2] == "AIMIP no MD-1p5"]
        if a and b:
            parts.append(f"{rl} x{a[0][-1]} (x{b[0][-1]})")
    print(f"  {name:<22s} " + " | ".join(parts))
