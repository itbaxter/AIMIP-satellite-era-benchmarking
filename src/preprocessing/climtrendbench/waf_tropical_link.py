#!/usr/bin/env python
"""
Does the 1981-2014 JJA Greenland height trend come from the tropical Pacific? (2026-10-11)

Greenland index: box 60-80N, 80-20W, cos(lat)-weighted (waf_greenland_z.py): balanced eddy height Zbal250* from the
250 hPa winds (all ensembles) and the model's own eddy height Zedd500 where zg is on disk.
Tropical indices (one observed series for every run, since all runs see observed SST; CMIP6 AMIP used PCMDI SST):
    N34_JJA   ERA5 JJA Nino3.4 SST (5S-5N, 190-240E)
    GRAD_JJA  ERA5 JJA warm pool (5S-5N, 120-160E) minus Nino3.4 SST
    G_ann     the model's own annual Gill couplet series (data/gill_series/<key>_G_psi250_1981_2014.nc)
    G_JJA     JJA couplet from the cached 250 hPa winds: eddy streamfunction psi* (psi = lap^-1 zeta, zonal mean
              removed), G = [box mean S - box mean N] / 2 over the Figure 6 boxes (N: 7-27N, 174.75-224.75E;
              S: 23.5-3.5S, 187.25-237.25E), 1e6 m2 s-1.
Tests
    (1) AMIP ensemble-mean Greenland trend (members pooled, and models weighted equally) versus ERA5.
    (2) Interannual OLS slope and correlation of the detrended Greenland index on each detrended tropical index,
        1981-2014, per member; ERA5 value with its 95% interval and percentile within each ensemble.
    (3) Within AMIP members: correlation across members of the couplet trend with the Greenland trend.
Outputs: data/waf_diagnostics/waf_tropical_link.csv, figure data/figures/candidates/figS_waf_greenland_tropical_link.png
    python waf_tropical_link.py
CAPTION MUST STATE: Greenland box and index; detrended 1981-2014; tropical indices from ERA5 SST applied to all runs;
G_JJA from the 250 hPa eddy streamfunction in the Figure 6 boxes; ERA5 whisker = 95% interval of the slope.
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import glob
import os
import sys

import numpy as np
import xarray as xr
from scipy import stats
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = paths.CTB_DIR
sys.path.insert(0, HERE)
import waf_common as c  # noqa: E402
import plot_va_jja_pattern_corr as v  # noqa: E402
import fig3_tropical_humidity_t250 as f3  # noqa: E402

YRS = np.arange(1981, 2015)
SST_FILE = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/sst/ERA5_sea_surface_temperature_mon_full_sfc_1940-2024.nc")
SST_CACHE = os.path.join(c.OUT, "era5_sst_jja_indices_1979_2024.npz")
GKEY = {"ERA5": "era5", "AMIP": "amip", "AMIP_PIFORCING": "amip_piforcing", "NGCM": "NeuralGCM37"}
KEY3 = {"AMIP": "amip", "AMIP_PIFORCING": "amip_piforcing", "NGCM": "NeuralGCM37"}
NBOX, SBOX = (7.0, 27.0, 174.75, 224.75), (-23.5, -3.5, 187.25, 237.25)


def sst_indices():
    if os.path.exists(SST_CACHE):
        z = np.load(SST_CACHE)
        return {k: z[k] for k in z.files}
    ds = xr.open_dataset(SST_FILE)
    da = ds[[n for n in ds.data_vars if ds[n].ndim >= 3][0]]
    da = da.rename({a: b for a, b in (("latitude", "lat"), ("longitude", "lon"), ("valid_time", "time")) if a in da.dims})
    da = da.sortby("lat").sel(lat=slice(-6, 6), time=slice("1979-01", "2024-12"))
    da = da.assign_coords(lon=da.lon % 360).sortby("lon")
    jja = da.where(da["time.month"].isin([6, 7, 8]), drop=True)

    def box(lo0, lo1):
        x = jja.sel(lat=slice(-5, 5), lon=slice(lo0, lo1))
        return x.weighted(np.cos(np.radians(x.lat))).mean(("lat", "lon")).groupby("time.year").mean()
    n34, wp = box(190, 240), box(120, 160)
    out = {"years": n34["year"].values, "N34_JJA": n34.values, "GRAD_JJA": (wp - n34).values}
    np.savez(SST_CACHE, **out)
    return out


def detr(y, t=YRS):
    return y - np.polyval(np.polyfit(t, y, 1), t)


def reg(y, x):
    """OLS slope, its 95% interval and r of detrended y on detrended x."""
    yd, xd = detr(y), detr(x)
    r = stats.linregress(xd, yd)
    tq = stats.t.ppf(0.975, len(xd) - 2)
    return r.slope, r.slope - tq * r.stderr, r.slope + tq * r.stderr, r.rvalue


def psi_eddy(u, v_):
    psi = c.inv_laplacian(c.vorticity(u, v_))
    return psi - psi.mean(axis=-1, keepdims=True)


def g_jja(key):
    out = {}
    for p in sorted(glob.glob(os.path.join(c.CACHE, key, "*.npz"))):
        z = np.load(p)
        yr = z["years"]
        s = (yr >= 1981) & (yr <= 2014)
        if s.sum() != 34:
            continue
        ps = psi_eddy(z["u"][s].astype(float), z["v"][s].astype(float))
        gN = c.box_mean(ps, *NBOX)
        gS = c.box_mean(ps, *SBOX)
        out[os.path.basename(p)[:-4]] = (gS - gN) / 2 / 1e6
    return out


def g_ann(key):
    p = os.path.join(HERE, "data", "gill_series", f"{GKEY.get(key, key)}_G_psi250_1981_2014.nc")
    if not os.path.exists(p):
        return {}
    with xr.open_dataset(p) as ds:
        labs = [str(x) for x in ds["member_label"].values]
        return {l: g for l, g in zip(labs, ds["G"].values)}


def greenland(key):
    p = os.path.join(c.OUT, "greenland_z", f"{key}.npz")
    z = np.load(p, allow_pickle=True)
    s = (z["years"] >= 1981) & (z["years"] <= 2014)
    out = {}
    for i, lab in enumerate(z["labels"]):
        out[str(lab)] = {k: z[k][i, s] for k in ("Zbal250", "Zedd500", "Zabs500")}
    return out


def main():
    sst = sst_indices()
    ys = sst["years"]
    idx = {k: sst[k][(ys >= 1981) & (ys <= 2014)] for k in ("N34_JJA", "GRAD_JJA")}
    keys = ["ERA5"] + v.ORDER
    rows = ["key,label,greenland_index,tropical_index,slope,lo95,hi95,r,Zgreen_trend34,G_trend34"]
    R = {}
    for k in keys:
        gr = greenland(k)
        if k == "ERA5":
            plotted = list(gr)
        else:
            plotted = [l for l in v.load(k)[1] if l in gr]
        ga, gj = g_ann(k), g_jja(k)
        if k == "ERA5" and "1" not in ga and len(ga) == 1:
            ga = {"1": list(ga.values())[0]}
        R[k] = []
        for lab in plotted:
            for gi in ("Zbal250", "Zedd500"):
                y = gr[lab][gi]
                if not np.isfinite(y).all():
                    continue
                ztr = np.polyfit(YRS, y, 1)[0] * 34
                ser = dict(idx)
                if lab in ga:
                    ser["G_ann"] = ga[lab]
                if lab in gj:
                    ser["G_JJA"] = gj[lab]
                for ti, x in ser.items():
                    b, lo, hi, r = reg(y, x)
                    gtr = np.polyfit(YRS, x, 1)[0] * 34 if ti.startswith("G") else np.nan
                    R[k].append((lab, gi, ti, b, lo, hi, r, ztr, gtr))
                    rows.append(f"{k},{lab},{gi},{ti},{b:.4f},{lo:.4f},{hi:.4f},{r:.3f},{ztr:.3f},{gtr:.4f}")
    with open(os.path.join(c.OUT, "waf_tropical_link.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    def get(k, gi, ti, j):
        return np.array([t[j] for t in R[k] if t[1] == gi and t[2] == ti])

    print("(2) detrended JJA Greenland index regressed on tropical indices, 1981-2014")
    for gi in ("Zbal250", "Zedd500"):
        for ti in ("N34_JJA", "GRAD_JJA", "G_ann", "G_JJA"):
            e = [t for t in R["ERA5"] if t[1] == gi and t[2] == ti]
            if not e:
                continue
            e = e[0]
            print(f"  {gi} on {ti}: ERA5 slope {e[3]:+.2f} [{e[4]:+.2f}, {e[5]:+.2f}] r {e[6]:+.2f}")
            for k in v.ORDER:
                b, r = get(k, gi, ti, 3), get(k, gi, ti, 6)
                if b.size == 0:
                    continue
                print(f"     {k:<18} n={b.size:>3} slope mean {b.mean():+.2f} (5-95% {np.percentile(b, 5):+.2f}..{np.percentile(b, 95):+.2f}) "
                      f"r mean {r.mean():+.2f}; ERA5 slope pct {100 * np.mean(b < e[3]):.0f}")
    print("(1) Greenland trend, members and ensemble means (m per 34 yr)")
    for gi in ("Zbal250", "Zedd500"):
        e = [t for t in R["ERA5"] if t[1] == gi]
        if not e:
            continue
        print(f"  {gi}: ERA5 {e[0][7]:+.1f}")
        for k in v.ORDER:
            rows_k = {t[0]: t[7] for t in R[k] if t[1] == gi}
            if not rows_k:
                continue
            x = np.array(list(rows_k.values()))
            msg = f"     {k:<18} n={x.size:>3} mean {x.mean():+.1f} +/- {x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0:.1f} (se)"
            if k in ("AMIP", "AMIP_PIFORCING"):
                mods = np.array([l.split("_")[0] for l in rows_k])
                mm = np.array([x[mods == m].mean() for m in sorted(set(mods))])
                msg += f"; models weighted equally {mm.mean():+.1f} +/- {mm.std(ddof=1) / np.sqrt(mm.size):.1f} ({mm.size} models)"
            print(msg)
    print("(3) across AMIP members: correlation of couplet trend with Greenland trend")
    for gi in ("Zbal250",):
        for ti in ("G_ann", "G_JJA"):
            a = [(t[8], t[7]) for t in R["AMIP"] if t[1] == gi and t[2] == ti]
            if len(a) > 3:
                g, z = np.array(a).T
                r = stats.pearsonr(g, z)
                print(f"  {gi} vs {ti} trend: r = {r[0]:+.2f} (p = {r[1]:.2g}, n = {g.size}); ERA5 G trend "
                      f"{[t[8] for t in R['ERA5'] if t[1] == gi and t[2] == ti][0]:+.3f}")
            for k in ("NGCM", "ACE2_37"):
                a = [(t[8], t[7]) for t in R[k] if t[1] == gi and t[2] == ti]
                if len(a) > 3:
                    g, z = np.array(a).T
                    r = stats.pearsonr(g, z)
                    print(f"    {k}: r = {r[0]:+.2f} (p = {r[1]:.2g}, n = {g.size})")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    lab = lambda k: f3.LABELS.get(KEY3.get(k, k), k).replace("-\n", "-").replace("\n", " ")
    col = lambda k: f3.COLORS.get(KEY3.get(k, k), "0.5")
    rng = np.random.default_rng(3)
    for ax, ti, title, letter, unit in ((axs[0], "N34_JJA", "Greenland Z$^*_{250}$ on JJA Niño3.4", "a", "m K$^{-1}$"),
                                        (axs[1], "G_JJA", "Greenland Z$^*_{250}$ on JJA Gill couplet", "b", "m per 10$^6$ m$^2$ s$^{-1}$")):
        e = [t for t in R["ERA5"] if t[1] == "Zbal250" and t[2] == ti][0]
        for i, k in enumerate(v.ORDER):
            b = get(k, "Zbal250", ti, 3)
            ax.scatter(np.full(b.size, i) + rng.uniform(-0.15, 0.15, b.size), b, s=9, color=col(k), alpha=0.7)
            ax.plot([i - 0.28, i + 0.28], [b.mean()] * 2, color="k", lw=1.6)
        ax.axhspan(e[4], e[5], color="0.88", zorder=0, label="ERA5 95% interval")
        ax.axhline(e[3], color="k", lw=1.4, label="ERA5")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xticks(range(len(v.ORDER)))
        ax.set_xticklabels([lab(k) for k in v.ORDER], rotation=40, ha="right", fontsize=7)
        ax.set_ylabel(f"Regression slope ({unit})", fontsize=9)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.text(-0.12, 1.04, letter, transform=ax.transAxes, weight="bold", fontsize=12)
        if letter == "a":
            ax.legend(fontsize=7, frameon=False)
    ax = axs[2]
    a = [(t[8], t[7]) for t in R["AMIP"] if t[1] == "Zbal250" and t[2] == "G_JJA"]
    g, z = np.array(a).T
    ax.scatter(g, z, s=12, color=col("AMIP"), label="AMIP members")
    e = [t for t in R["ERA5"] if t[1] == "Zbal250" and t[2] == "G_JJA"][0]
    ax.scatter([e[8]], [e[7]], color="k", marker="*", s=120, label="ERA5", zorder=5)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel("JJA couplet trend (10$^6$ m$^2$ s$^{-1}$ per 34 yr)", fontsize=9)
    ax.set_ylabel("Greenland Z$^*_{250}$ trend (m per 34 yr)", fontsize=9)
    ax.set_title("Couplet trend versus Greenland trend", fontsize=10, weight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.text(-0.12, 1.04, "c", transform=ax.transAxes, weight="bold", fontsize=12)
    fig.tight_layout()
    out = os.path.join(c.FIG, "figS_waf_greenland_tropical_link.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)
    print("CAPTION MUST STATE: Greenland box 60-80N, 80-20W, balanced eddy height at 250 hPa; detrended 1981-2014 JJA; "
          "Nino3.4 from ERA5 SST applied to all runs; couplet = JJA eddy streamfunction in the Figure 6 boxes.")


if __name__ == "__main__":
    main()
