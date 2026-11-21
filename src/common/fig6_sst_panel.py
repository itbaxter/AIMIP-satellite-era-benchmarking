"""
Figure 6c candidate (2026-10-11): year-to-year sensitivity of the Gill-type Rossby gyre couplet to the tropical
Pacific zonal SST gradient against the couplet's 1981-2014 trend, one point per member, styled as Figure 3e.

- Couplet index G(t): annual series in data/gill_series/<key>_G_psi250_1981_2014.nc (same boxes and units as
  Figure 6b, 1e6 m2 s-1). MPI-ESM-1-2-HAM is dropped from AMIP as in Figure 6 (fig7_matsuno_gill.DROP_MODELS).
- SST index (2026-10-11, user: simplified from warm pool minus Nino3.4): ERA5 annual-mean Nino3.4 SST (5S-5N,
  190-240E), 1981-2014 (2026-10-11, user: x-axis "Regression coefficient of couplet onto Nino3.4", so the sign is
  no longer reversed; slopes are negative because the couplet strengthens as Nino3.4 cools). The same observed index is used for
  every run; CMIP6 AMIP runs were forced by PCMDI SST, so this is an approximation for them. The gradient version
  is kept as fig6_sst_panel_gradient.py.
- Sensitivity beta: OLS slope of detrended G(t) on the detrended Nino3.4 index (1e6 m2 s-1 per K).
- Trend: OLS trend of G(t) over 1981-2014, per 34 yr.
- Ellipses: 95% of member points, each model weighted equally (fig3_tropical_humidity_t250.group_points).

CAPTION MUST STATE: SST index = annual Nino3.4 from ERA5, applied to all runs (slopes negative); beta = interannual regression of the
detrended annual couplet index on the detrended index; ERA5 whisker = 95% interval of beta; ellipses weight models
equally; MPI-ESM-1-2-HAM excluded; across-ensemble correlation printed by this module.
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import glob
import os

import numpy as np
import matplotlib as mpl
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy import stats

import fig3_tropical_humidity_t250 as f3

BASE = paths.CTB_DIR
SER = os.path.join(BASE, "data", "gill_series")
SST_FILE = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/sst/ERA5_sea_surface_temperature_mon_full_sfc_1940-2024.nc")
SST_CACHE = os.path.join(SER, "era5_sst_nino34_1981_2014.npz")
YRS = np.arange(1981, 2015)
NY = 34
WP_BOX, N34_BOX = (-5, 5, 120, 160), (-5, 5, 190, 240)


def sst_index():
    if os.path.exists(SST_CACHE):
        return np.load(SST_CACHE)["index"]
    ds = xr.open_dataset(SST_FILE)
    da = ds[[v for v in ds.data_vars if ds[v].ndim >= 3][0]]
    da = da.rename({c: n for c, n in (("latitude", "lat"), ("longitude", "lon"), ("valid_time", "time")) if c in da.dims})
    da = da.sel(time=slice("1981-01", "2014-12"))
    if da.lat[0] > da.lat[-1]:
        da = da.sortby("lat")
    da = da.assign_coords(lon=da.lon % 360).sortby("lon")

    def box(la0, la1, lo0, lo1):
        x = da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
        return x.weighted(np.cos(np.radians(x.lat))).mean(("lat", "lon")).groupby("time.year").mean().values

    idx = box(*N34_BOX)
    assert idx.size == NY and np.isfinite(idx).all()
    np.savez(SST_CACHE, index=idx, years=YRS)
    return idx


def _detr(y):
    return y - np.polyval(np.polyfit(YRS, y, 1), YRS)


def member_stats(drop_models):
    s = sst_index()
    sd = _detr(s)
    out, labels = {}, {}
    for key in f3.SCATTER_ORDER + ["era5"]:
        p = os.path.join(SER, f"{key}_G_psi250_1981_2014.nc")
        if not os.path.exists(p):
            continue
        G = xr.open_dataset(p)["G"]
        if "member" not in G.dims:
            G = G.expand_dims(member=[0])
        labs = [str(x) for x in G["member_label"].values] if "member_label" in G.coords else [key] * G.sizes["member"]
        Gv = G.sel(year=slice(1981, 2014)).values
        keep = np.array([l.split("_")[0] not in drop_models.get(key, ()) for l in labs])
        keep &= np.isfinite(Gv).all(1) & (np.abs(Gv).sum(1) > 0)
        Gv, labs = Gv[keep], [l for l, k in zip(labs, keep) if k]
        res = [stats.linregress(sd, _detr(g)) for g in Gv]
        out[key] = dict(beta=np.array([r.slope for r in res]), se=np.array([r.stderr for r in res]),
                        r=np.array([r.rvalue for r in res]),
                        trend=np.array([np.polyfit(YRS, g, 1)[0] * NY for g in Gv]))
        labels[key] = labs
    return out, labels, float(np.polyfit(YRS, s, 1)[0] * NY)


def draw(ax, drop_models, letter="c"):
    st, labels, s_tr = member_stats(drop_models)
    print(f"Fig 6c (--sst): SST index Nino3.4 trend {s_tr:+.2f} K/{NY} yr")
    print(f"  {'ensemble':<18}{'n':>4}{'beta':>8}{'r_yr':>7}{'trend':>8}")
    for k, d in st.items():
        print(f"  {k:<18}{d['beta'].size:>4}{d['beta'].mean():>+8.2f}{d['r'].mean():>+7.2f}{d['trend'].mean():>+8.2f}")
    keys = [k for k in f3.SCATTER_ORDER if k in st]
    B = np.array([st[k]["beta"].mean() for k in keys])
    T = np.array([st[k]["trend"].mean() for k in keys])
    r_all, p_all = stats.pearsonr(B, T)
    m = np.array([k != "MD-1p5" for k in keys])
    r_nm, p_nm = stats.pearsonr(B[m], T[m])
    xs = {k: st[k]["beta"] for k in keys}
    ys = {k: st[k]["trend"] for k in keys}
    pb, pt_, pw = f3.group_points(["amip", "amip_piforcing"], xs, ys, labels)
    r_amip = stats.pearsonr(xs["amip"], ys["amip"])
    print(f"  across ensembles r(beta, trend) = {r_all:+.2f} (p={p_all:.2g}, n={len(keys)}); "
          f"without MD-1p5 {r_nm:+.2f} (p={p_nm:.2g}); within AMIP members r = {r_amip[0]:+.2f} (p={r_amip[1]:.2g})")

    handles = []
    for key in keys:
        c = f3.COLORS[key]
        ax.scatter(xs[key], ys[key], s=52, marker=f3.MARKER(key), facecolor=mpl.colors.to_rgba(c, 0.85),
                   edgecolor="0.4", linewidth=0.6, zorder=f3.ZORDER.get(key, 5) + 10)
    ells = []
    for name, ks, ec, ls in (("Physics-based models", [k for k in f3.PHYS_KEYS if k in st], "0.65", "-"),
                             ("AI models", [k for k in keys if k not in f3.PHYS_KEYS], "0.4", "--")):
        px, py, w = f3.group_points(ks, xs, ys, labels)
        mu, cov = f3.weighted_cov(px, py, w)
        vals, vecs = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        e = Ellipse(mu, 2 * np.sqrt(f3.CHI2_95 * vals[1]), 2 * np.sqrt(f3.CHI2_95 * vals[0]), angle=ang, fill=False,
                    edgecolor=ec, lw=1.0, ls=ls, zorder=40)
        ax.add_patch(e)
        ells.append(e)
        handles.append(Line2D([], [], color=ec, lw=1.0, ls=ls, label=f"{name}\n95% ellipse"))
        print(f"  {name}: weighted mean beta {mu[0]:+.2f}, trend {mu[1]:+.2f}")
    era = st["era5"]
    b, se, tr = float(era["beta"][0]), float(era["se"][0]), float(era["trend"][0])
    ax.errorbar([b], [tr], xerr=[[1.96 * se], [1.96 * se]], fmt="none", ecolor="k", elinewidth=1.4, capsize=4, zorder=29)
    ax.scatter([b], [tr], marker="*", s=380, color="k", zorder=30)
    print(f"  ERA5 beta {b:+.2f} (95% {b - 1.96 * se:+.2f} to {b + 1.96 * se:+.2f}), trend {tr:+.2f}")
    ghandles = [Line2D([], [], ls="", marker="*", ms=12, color="k", label="ERA5")]
    for l, title, ks, _ in f3.PANELS:
        ghandles.append(Line2D([], [], ls="", marker=f3.GROUP_MARKER[l], ms=7, mfc="0.75", mec="0.3", mew=0.7,
                               label=title))
    ghandles += handles
    ax.set_xlabel("Regression coefficient of couplet onto Ni\u00f1o3.4\n(10$^6$ m$^2$ s$^{-1}$ per K)",
                  fontsize=10)
    ax.set_ylabel(f"Rossby gyre couplet trend\n(10$^6$ m$^2$ s$^{{-1}}$ / {NY} yr)", fontsize=10)
    ax.set_title("Year-to-year SST sensitivity and trend of the Rossby gyre couplet (1981-2014)",
                 fontsize=12, weight="bold")
    ax.grid(alpha=0.3, linestyle=":")
    ax.text(-0.06, 1.03, letter, transform=ax.transAxes, fontsize=11, weight="bold")
    ax._sst_legend = ghandles
    ax._sst_pts = np.vstack([np.c_[xs[k], ys[k]] for k in keys] + [[[b - 1.96 * se, tr], [b + 1.96 * se, tr]]])
    return ax


def place_legend(fig, ax):
    """Group legend at the first inside location (largest font first) whose box holds no point, star or ellipse."""
    pts = ax._sst_pts
    for fsz in (11.5, 10.5, 9.5, 9, 8.5):
        for loc in ("lower right", "upper left", "lower left", "upper right", "center right", "center left"):
            leg = ax.legend(handles=ax._sst_legend, fontsize=fsz, ncol=2, loc=loc, frameon=True, facecolor="white",
                            framealpha=0.95, edgecolor="0.8", handletextpad=0.3, columnspacing=0.8, labelspacing=0.3,
                            borderpad=0.4, handlelength=1.4)
            fig.canvas.draw()
            bb = leg.get_window_extent().transformed(ax.transData.inverted())
            ell = [ax.transData.inverted().transform(np.asarray(p.get_verts())) for p in ax.patches]
            inside = lambda q: ((q[:, 0] >= bb.x0) & (q[:, 0] <= bb.x1) & (q[:, 1] >= bb.y0) & (q[:, 1] <= bb.y1)).any()  # noqa: E731
            if not inside(pts) and not any(inside(e) for e in ell):
                leg.set_zorder(100)
                print(f"  panel c legend: '{loc}', {fsz:g} pt, no data inside")
                return leg
            leg.remove()
    raise RuntimeError("no free legend location in the SST scatter")
