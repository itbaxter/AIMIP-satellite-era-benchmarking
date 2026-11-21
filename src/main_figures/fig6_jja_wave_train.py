#!/usr/bin/env python
"""
Condensed summary of the JJA 250 hPa meridional-wind trends over the North Atlantic-Eurasia
(Figure 5 domain, 20-80N, 60W-120E), 1981-2014, in the layout of the Gill summary figure.

(a) ERA5 v250 JJA trend map with the four wave-train boxes.
(b) Wave-train index per member: W = (1/4) sum_k s_k * <v trend>_box_k, with s_k the sign of the
    ERA5 trend at centre k and <> the cos(lat)-weighted box mean of the member's OWN trend.
    ERA5 fixes only box positions and signs; nothing is regressed onto ERA5's pattern.
    Units m/s per 34 yr; ERA5 shown as a line.
(c) Pattern correlation with ERA5 over the domain with the AMIP perfect-model range (range over
    AMIP models with >= 5 f1 members of the mean within-model member-pair correlation), computed
    on the common NeuralGCM 2.8-deg grid (plot_va_jja_pattern_corr.load(key, grid="28"),
    conservative regridding; 2026-10-10). Panel b stays on the 2-deg grid.

Centres (ERA5 extrema): 56N 40W (-), 56N 4E (+), 60N 54E (-), 48N 82E (+); boxes +/-8 lat,
+/-12 lon. Inputs and member handling as plot_va_jja_pattern_corr.py.

    python fig6_jja_wave_train.py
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
import os
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams["hatch.linewidth"] = 1.1
mpl.rcParams["hatch.color"] = "0.1"
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs

import plot_va_jja_pattern_corr as v
import plot_sh_djf_jet_shift_violin_era5zm as e5
import figS6_va250_trend_maps as s5
import plot_fig6_wavepath_profiles as wp

# 2026-10-11 (user): panel c (pattern r with ERA5) removed from the manuscript version; --with-corr restores it.
WITH_CORR = "--with-corr" in sys.argv
# 2026-10-11 (user): --xsec gives a candidate version with waveguide cross sections (44-64N mean v250 trend vs
# longitude) in the four Figure 3 group panels (b-e), styled like the Figure 3 time series; the violin becomes f.
XSEC = "--xsec" in sys.argv
# 2026-10-11 (user): --rms gives a candidate panel c with the position-free strength of the trend pattern, the
# cos(lat)-weighted root-mean-square of the JJA v250 trend over 40-65N, 60W-120E, per member (m/s per 34 yr).
RMS = "--rms" in sys.argv
RMS_LAT = (40.0, 65.0)
# 2026-10-11 (user): --waf (manuscript build) replaces the RMS in panel c by the eastward wave-activity flux of the trend
# pattern, Plumb (1985) stationary-wave flux F_x = (p/p0) cos(lat) [v*^2 - (1/(2 Omega a sin 2lat)) d(v* Phi*)/dlon],
# v* = trend minus its zonal mean (full circle). Averaged over the sector, the derivative term reduces to boundary
# values; it is evaluated with the geostrophic Phi* (dPhi*/dlon = f a cos(lat) v*) and reported, not plotted.
# Panel c = mean over 40-65N (unweighted in latitude: cos(lat) is in F_x) and 60W-120E of (p/p0) cos(lat) v*^2.
WAF = "--waf" in sys.argv
P_OVER_P0 = 250.0 / 1000.0
OMEGA, A_EARTH = 7.292e-5, 6.371e6


def waf_terms(m):
    """Return (sector-mean (p/p0) cos(lat) v*^2, sector-mean derivative term) in m2 s-2."""
    sl = (v.GLAT >= RMS_LAT[0]) & (v.GLAT <= RMS_LAT[1])
    lat = np.radians(v.GLAT[sl])
    x = m[sl]                                            # (lat, 0..358 lon)
    vs = x - np.nanmean(x, axis=1, keepdims=True)
    main = P_OVER_P0 * np.cos(lat)[:, None] * vs ** 2
    lam = np.radians(v.GLON)
    dl = lam[1] - lam[0]
    f = 2 * OMEGA * np.sin(lat)
    integrand = (f * A_EARTH * np.cos(lat))[:, None] * np.nan_to_num(vs)
    phi = np.cumsum(integrand, axis=1) * dl
    phi -= phi.mean(axis=1, keepdims=True)
    flux = vs * phi
    # sector 60W-120E = lon 300 -> 360 -> 120; mean of d(flux)/dlon over it = (flux(120E) - flux(60W)) / sector width
    i_w, i_e = int(np.argmin(np.abs(v.GLON - 300))), int(np.argmin(np.abs(v.GLON - 120)))
    width = np.radians(180.0)
    term = P_OVER_P0 * np.cos(lat) / (2 * OMEGA * A_EARTH * np.sin(2 * lat)) * (flux[:, i_e] - flux[:, i_w]) / width
    return float(np.nanmean(main[:, v.IN_DOMAIN])), float(np.nanmean(term))


def rms_amp(m):
    sl = (v.GLAT >= RMS_LAT[0]) & (v.GLAT <= RMS_LAT[1])
    x = m[sl][:, v.IN_DOMAIN]
    w = np.broadcast_to(np.cos(np.radians(v.GLAT[sl]))[:, None], x.shape)
    ok = np.isfinite(x)
    return float(np.sqrt(np.sum(w[ok] * x[ok] ** 2) / np.sum(w[ok])))

ERA5_MON = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/va/ERA5_v_component_of_wind_mon_full_plev8_1940-2024.nc")
SIG_CACHE = os.path.join(v.BASE, "data", "plev_trends", "va_era5_jja250_sig_1deg_1981_2014.npz")
Q_FDR = 0.10
CENTRES = [(56, -40), (56, 4), (60, 54), (48, 82)]   # (lat, lon) of ERA5 wave-train extrema
DLAT, DLON = 8.0, 12.0
NY = 34
SERIES_DIR = os.path.join(v.BASE, "data", "wavetrain_series")   # compute_wavetrain_w_series.py

# 2026-11-03 (user): JRA-3Q and MERRA-2 drawn as horizontal lines next to ERA5 in panels b and c. Yearly JJA-mean v250 on
# the 2-deg grid of waf3d_reanalysis_wave.py (JRA-3Q and MERRA-2 6-hourly analyses, bilinear to 2 deg; ERA5 2-deg block
# means of daily means), OLS trend 1981-2014 per 34 yr, then linear interpolation to GLAT/GLON as v.load does for the
# model trend files. The ERA5 field from the same cache is put through the same path and printed as a grid check against
# the plotted ERA5 line (1-deg trend file); only JRA-3Q and MERRA-2 are drawn from the cache.
REAN_NPZ = os.path.join(v.BASE, "data", "waf_diagnostics", "v250_jja_{}.npz")
REAN_STYLE = {"JRA-3Q": dict(color="0.45", lw=1.5, ls="--"), "MERRA-2": dict(color="k", lw=1.5, ls=":")}
LAT2 = 89.125 - 2.0 * np.arange(44)
LON2 = 0.375 + 2.0 * np.arange(180)


def rean_trend_map(name):
    """1981-2014 JJA v250 OLS trend (m/s per 34 yr) of a reanalysis on GLAT x GLON."""
    import xarray as xr
    z = np.load(REAN_NPZ.format(name))
    ys = list(range(1981, 2015))
    missing = [y for y in ys if str(y) not in z.files]
    assert not missing, f"{name}: years missing {missing}"
    x = np.stack([z[str(y)] for y in ys]).astype(float)
    assert x.shape[1:] == (LAT2.size, LON2.size), (name, x.shape)
    t = np.array(ys, float) - np.mean(ys)
    tr = np.tensordot(t, x - x.mean(0), axes=(0, 0)) / np.sum(t ** 2) * NY
    da = xr.DataArray(tr, dims=("lat", "lon"), coords={"lat": LAT2, "lon": LON2}).sortby("lat")
    da = xr.concat([da.isel(lon=-1).assign_coords(lon=da.lon.values[-1] - 360.0), da,
                    da.isel(lon=0).assign_coords(lon=da.lon.values[0] + 360.0)], "lon")
    return da.interp(lat=v.GLAT, lon=v.GLON).values


def draw_rean_lines(ax, vals):
    for name, y in vals.items():
        ax.axhline(y, label=name, zorder=2, alpha=0.9, **REAN_STYLE[name])


def member_sig(key, labels, w_plotted):
    """AR(1)-n_eff OLS trend p<0.05 for each plotted member, from the yearly W series
    cached by compute_wavetrain_w_series.py, matched by member label (2026-10-09).
    Returns (sig bool array, p array); members without a series get p=NaN, sig=False."""
    import xarray as xr
    from trend_sig_ar1 import ar1_trend_test
    path = os.path.join(SERIES_DIR, f"{key}_W_jja_v250_1981_2014.nc")
    p = np.full(len(labels), np.nan)
    if os.path.exists(path):
        ds = xr.open_dataset(path)
        labs = [str(x) for x in ds["member_label"].values]
        yrs = ds["year"].values.astype(float)
        for i, lab in enumerate(labels):
            if lab in labs:
                b, p[i], _, _ = ar1_trend_test(ds["W"].values[labs.index(lab)], yrs)
                if not np.isclose(b * NY, w_plotted[i], rtol=0.05, atol=0.05 * 0.2):
                    print(f"    WARNING {key} {lab}: series slope {b * NY:+.3f} vs plotted {w_plotted[i]:+.3f}")
    miss = int(np.isnan(p).sum())
    print(f"  {key:<18} {int(np.sum(p < 0.05)):>3}/{len(labels)} member W trends p<0.05"
          + (f"  ({miss} without series: drawn open)" if miss else ""))
    return p < 0.05, p


def era5_significance():
    """ERA5 JJA-mean v250 1981-2014 on a 1-deg grid (4x4 coarsening of 0.25 deg): OLS slope, AR(1)
    effective-sample-size t-test, Benjamini-Hochberg FDR at Q_FDR over the plotted domain."""
    if os.path.exists(SIG_CACHE):
        z = np.load(SIG_CACHE)
        return z["lat"], z["lon"], z["slope"], z["p"], z["sig"]
    import xarray as xr
    from scipy import stats
    da = xr.open_dataset(ERA5_MON)["V"].sel(plev=25000)
    years = np.arange(1981, 2015)
    ann = []
    for y in years:
        m = da.sel(time=slice(f"{y}-06-01", f"{y}-08-31"))
        assert m.sizes["time"] == 3, y
        ann.append(m.mean("time").coarsen(lat=4, lon=4, boundary="trim").mean().values)
    lat = da["lat"].coarsen(lat=4, boundary="trim").mean().values
    lon = da["lon"].coarsen(lon=4, boundary="trim").mean().values
    y_ = np.array(ann, dtype=np.float64)
    t = years - years.mean()
    b = np.tensordot(t, y_ - y_.mean(0), axes=(0, 0)) / np.sum(t ** 2)
    resid = y_ - y_.mean(0) - b[None] * t[:, None, None]
    r1 = np.sum(resid[1:] * resid[:-1], 0) / np.sum(resid ** 2, 0)
    n_eff = np.clip(years.size * (1 - r1) / (1 + r1), 3, years.size)
    se = np.sqrt(np.sum(resid ** 2, 0) / (n_eff - 2) / np.sum(t ** 2))
    p = 2 * stats.t.sf(np.abs(b / se), n_eff - 2)
    dom = ((lat[:, None] >= 20) & (lat[:, None] <= 80)) & (((lon[None, :] % 360) >= 300) | ((lon[None, :] % 360) <= 120))
    pd_ = np.where(dom, p, np.nan).ravel()
    ok = np.isfinite(pd_)
    order = np.argsort(pd_[ok])
    ranked = pd_[ok][order]
    below = ranked <= Q_FDR * np.arange(1, ranked.size + 1) / ranked.size
    rej = np.zeros(ranked.size, bool)
    if below.any():
        rej[order[: np.nonzero(below)[0].max() + 1]] = True
    sig = np.zeros(pd_.size, bool)
    sig[np.nonzero(ok)[0]] = rej
    sig = sig.reshape(p.shape)
    w = np.cos(np.radians(lat))[:, None] * dom
    print(f"ERA5 significance: median n_eff {np.median(n_eff[dom]):.1f}; domain area p<0.05 "
          f"{100 * np.sum(w * (p < 0.05)) / w.sum():.1f}%, after BH FDR q={Q_FDR} {100 * np.sum(w * sig) / w.sum():.1f}%")
    np.savez_compressed(SIG_CACHE, lat=lat, lon=lon, slope=b * NY, p=p, sig=sig)
    return lat, lon, b * NY, p, sig


def box_mean(m, la, lo):
    lo360 = lo % 360
    sl = (v.GLAT >= la - DLAT) & (v.GLAT <= la + DLAT)
    d = (v.GLON - lo360 + 180) % 360 - 180
    so = np.abs(d) <= DLON
    x = m[np.ix_(sl, so)]
    w = np.broadcast_to(np.cos(np.radians(v.GLAT[sl]))[:, None], x.shape)
    ok = np.isfinite(x)
    return np.sum(w[ok] * x[ok]) / np.sum(w[ok])


def main():
    era = v.load("ERA5")[0][0]
    signs = [np.sign(box_mean(era, la, lo)) for la, lo in CENTRES]
    windex = lambda m: np.mean([s * box_mean(m, la, lo) for s, (la, lo) in zip(signs, CENTRES)])  # noqa: E731
    w_era = windex(era)
    data, labels = {}, {}
    for k in v.ORDER:
        data[k], labels[k] = v.load(k)
    W = {k: np.array([windex(m) for m in data[k]]) for k in v.ORDER}
    W["ERA5"] = np.array([w_era])
    REANMAP = {n: rean_trend_map(n) for n in ("ERA5", "JRA-3Q", "MERRA-2")}
    W_rean = {n: float(windex(m)) for n, m in REANMAP.items() if n != "ERA5"}
    print(f"wave-train index, reanalyses (ERA5 box signs): plotted ERA5 {w_era:+.2f}; same-path ERA5 "
          f"{windex(REANMAP['ERA5']):+.2f}; " + "; ".join(f"{n} {x:+.2f}" for n, x in W_rean.items()) + f" m/s per {NY} yr")
    if WAF:
        FT = {k: np.array([waf_terms(m) for m in data[k]]) for k in v.ORDER}
        F = {k: FT[k][:, 0] for k in v.ORDER}
        fe, te = waf_terms(era)
        F["ERA5"] = np.array([fe])
        F_rean = {n: waf_terms(m)[0] for n, m in REANMAP.items() if n != "ERA5"}
        print(f"wave-activity flux, reanalyses: plotted ERA5 {fe:.3f}; same-path ERA5 {waf_terms(REANMAP['ERA5'])[0]:.3f}; "
              + "; ".join(f"{n} {x:.3f}" for n, x in F_rean.items()) + " m2/s2")
        print(f"Eastward wave-activity flux of the trend, 40-65N 60W-120E: ERA5 {fe:.3f} m2/s2; "
              f"derivative term {te:+.3f} ({100 * te / fe:+.0f}% of the v*^2 term)")
        print(f"  {'ensemble':<18}{'n':>4}{'mean F':>8}{'/ERA5':>7}{'max':>7}{'>=ERA5':>8}{'term/F (median)':>17}")
        for k in v.ORDER:
            x = F[k]
            print(f"  {k:<18}{x.size:>4}{x.mean():>8.3f}{x.mean() / fe:>7.2f}{x.max():>7.3f}"
                  f"{int((x >= fe).sum()):>5}/{x.size:<3}{100 * np.median(FT[k][:, 1] / FT[k][:, 0]):>+15.0f}%")
    if RMS:
        R = {k: np.array([rms_amp(m) for m in data[k]]) for k in v.ORDER}
        R["ERA5"] = np.array([rms_amp(era)])
        re_ = R["ERA5"][0]
        print(f"RMS v250 trend {RMS_LAT[0]:.0f}-{RMS_LAT[1]:.0f}N, 60W-120E: ERA5 {re_:.2f} m/s per {NY} yr "
              f"(1/2 v^2 = {0.5 * re_ ** 2:.2f} m2/s2)")
        print(f"  {'ensemble':<18}{'n':>4}{'mean RMS':>9}{'/ERA5':>7}{'max':>7}{'>=ERA5':>8}{'r(W,RMS)':>10}")
        for k in v.ORDER:
            x = R[k]
            rr = np.corrcoef(W[k], x)[0, 1] if x.size > 2 else np.nan
            print(f"  {k:<18}{x.size:>4}{x.mean():>9.2f}{x.mean() / re_:>7.2f}{x.max():>7.2f}"
                  f"{int((x >= re_).sum()):>5}/{x.size:<3}{rr:>+9.2f}")
    print("W trend significance (OLS, AR(1) n_eff, two-sided p<0.05):")
    Wsig = {k: member_sig(k, labels[k], W[k])[0] for k in v.ORDER}
    _, p_era = member_sig("ERA5", v.load("ERA5")[1][:1], W["ERA5"])
    print(f"  ERA5 W trend p = {p_era[0]:.4g}")
    # pattern correlations and perfect-model band on the 2.8-deg NeuralGCM grid (2026-10-10)
    era28 = v.load("ERA5", grid="28")[0][0]
    data28 = {}
    for k in v.ORDER:
        data28[k], lab28 = v.load(k, grid="28")
        assert lab28 == labels[k], k
    r = {k: np.array([v.pcorr(m, era28)[0] for m in data28[k]]) for k in v.ORDER}
    within = []
    for model in sorted({l.split("_")[0] for l in labels["AMIP"]}):
        idx = [i for i, l in enumerate(labels["AMIP"]) if l.split("_")[0] == model]
        if len(idx) >= 5:
            within.append(np.mean([v.pcorr(data28["AMIP"][a], data28["AMIP"][b])[0] for a, b in itertools.combinations(idx, 2)]))
    lo_b, hi_b = min(within), max(within)

    print(f"box signs {signs}; ERA5 W = {w_era:+.2f} m/s per {NY} yr; perfect-model range {lo_b:.2f}-{hi_b:.2f}")
    print(f"  {'ensemble':<18}{'n':>4}{'W mean':>8}{'W/W_ERA5':>10}{'5-95/range':>16}{'ERA5 inside':>12}{'r':>7}")
    for k in v.ORDER:
        x = W[k]
        a, b = (np.percentile(x, [5, 95]) if x.size >= 10 else (x.min(), x.max()))
        print(f"  {k:<18}{x.size:>4}{x.mean():>+8.2f}{x.mean() / w_era:>10.2f}{f'{a:+.2f}..{b:+.2f}':>16}"
              f"{'yes' if a <= w_era <= b else 'no':>12}{r[k].mean():>7.2f}")

    if XSEC:
        fig = plt.figure(figsize=(14.6, 20.5))
        outer = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.75, 1.0], hspace=0.17)
        xsg = outer[1].subgridspec(2, 2, hspace=0.42, wspace=0.14)
        inner = outer[2].subgridspec(1, 1)
    else:
        TWO = WITH_CORR or RMS or WAF
        fig = plt.figure(figsize=(14.6, 15.0 if TWO else 10.4))
        outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 2.2 if TWO else 1.0], hspace=0.12 if TWO else 0.16)
        inner = outer[1].subgridspec(2 if TWO else 1, 1, hspace=0.55)

    ax = fig.add_subplot(outer[0], projection=ccrs.PlateCarree(central_longitude=30))
    lon = np.where(v.GLON > 180, v.GLON - 360, v.GLON)
    o = np.argsort(lon)
    cmap = wp.build_diverging_cmap("Blues", "Oranges")
    levels = np.arange(-6, 6.01, 0.6)
    norm = mpl.colors.BoundaryNorm(levels, ncolors=cmap.N, extend="both")
    cf = ax.contourf(lon[o], v.GLAT, era[:, o], levels=levels, cmap=cmap, extend="both",
                     transform=ccrs.PlateCarree())
    # 2026-10-11 (user): ERA5 1981-2014 JJA climatological v250 contours, removed from the manuscript version the same
    # day (user); --clim-contours restores them.
    if "--clim-contours" in sys.argv:
      clim = v.load("ERA5", field="climatology")[0][0]
      CLIM_LEVELS = [-8, -6, -4, -2, 2, 4, 6, 8]
      cs = ax.contour(lon[o], v.GLAT, clim[:, o], levels=CLIM_LEVELS, colors="0.15", linewidths=0.9,
                    transform=ccrs.PlateCarree(), zorder=3)
      ax.clabel(cs, fmt="%d", fontsize=7, inline=True)
      print(f"ERA5 JJA v250 climatology over the map: {np.nanmin(clim):.1f} to {np.nanmax(clim):.1f} m/s; contours {CLIM_LEVELS}")
    slat, slon, sslope, pval, sig = era5_significance()
    # Stipple local p < 0.05 (AR(1) n_eff t-test). No point survives BH FDR at q = 0.10, so the
    # FDR mask (sig) is empty; the caption must say so.
    stip = pval < 0.05
    stored = v.load("ERA5")[0][0]
    chk = np.array([[sslope[np.argmin(np.abs(slat - la)), np.argmin(np.abs(slon - lo))] for lo in (4.0, 82.0, 320.0)]
                    for la in (48.0, 56.0, 60.0)])
    ref = np.array([[stored[np.argmin(np.abs(v.GLAT - la)), np.argmin(np.abs(v.GLON - lo))] for lo in (4.0, 82.0, 320.0)]
                    for la in (48.0, 56.0, 60.0)])
    print("slope check (recomputed vs stored, m/s per 34 yr):", np.round(chk, 2).tolist(), np.round(ref, 2).tolist())
    slo = np.where(slon > 180, slon - 360, slon)
    so = np.argsort(slo)
    # stippling as explicit dots on every other 1-deg point (2-deg spacing)
    LL, AA = np.meshgrid(slo[so], slat)
    mk = stip[:, so].copy()
    mk[1::2, :] = False
    mk[:, 1::2] = False
    mk &= (AA >= 20) & (AA <= 80) & (LL >= -60) & (LL <= 120)
    ax.scatter(LL[mk], AA[mk], s=4.5, c="k", marker="o", lw=0, transform=ccrs.PlateCarree(), zorder=4)
    ax.coastlines(lw=0.6)
    ax.set_extent([-60, 120, 20, 80], crs=ccrs.PlateCarree())
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, lw=0.35, color="0.6", alpha=0.35, ls="--",
                      xlocs=np.arange(-60, 121, 30), ylocs=np.arange(20, 81, 20))
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 9}
    for la, lo in CENTRES:
        xs = [lo - DLON, lo + DLON, lo + DLON, lo - DLON, lo - DLON]
        ys = [la - DLAT, la - DLAT, la + DLAT, la + DLAT, la - DLAT]
        ax.plot(xs, ys, color="k", lw=1.6, transform=ccrs.PlateCarree())
    if XSEC or RMS or WAF:   # band used for the cross sections or for panel c
        import plot_va_jja_phase_amplitude as pa
        for la in ((pa.LAT0, pa.LAT1) if XSEC else RMS_LAT):
            ax.plot([-60, 120], [la, la], color="0.25", lw=1.2, ls="--", transform=ccrs.PlateCarree(), zorder=5)
    ax.apply_aspect()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0 + 0.08 * pos.height, 0.011, 0.84 * pos.height])
    cb = fig.colorbar(cf, cax=cax, drawedges=True)
    cb.set_ticks(np.arange(-6, 6.01, 1.2))
    cb.set_label(f"m s$^{{-1}}$ / {NY} yr", fontsize=10)
    ax.set_title("ERA5 JJA v$_{250}$ trend (1981-2014)", fontsize=12, weight="bold")
    ax.text(-0.06, 1.05, "a", transform=ax.transAxes, fontsize=11, weight="bold")

    xs_axes = draw_xsec(fig, xsg, era, data) if XSEC else []
    ax = fig.add_subplot(inner[0])
    s5._draw_violin_panel(ax, W, "f" if XSEC else "b", ylabel=f"JJA |v$_{{250}}$| trend\n(m s$^{{-1}}$ / {NY} yr)",
                          title="North Atlantic-Eurasia JJA wave-train trend (1981-2014)", keys=v.ORDER,
                          sig=Wsig, marker_style="edge_sig")
    draw_rean_lines(ax, W_rean)
    ax.set_ylim(None, 1.32 * max([w_era] + list(W_rean.values())))   # room for a one-row legend above the reanalysis lines
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)   # (2026-11-03)
    if WITH_CORR:
        ax = fig.add_subplot(inner[1])
        ax.axhspan(lo_b, hi_b, color="0.85", zorder=0, lw=0, label="AMIP perfect-model range\n(correlation between members\nof the same AMIP model)")
        s5._draw_violin_panel(ax, r, "c", ylabel="v$_{250}$ trend pattern\ncorrelation with ERA5",
                              title="North Atlantic-Eurasia (20-80°N, 60°W-120°E) pattern correlation with ERA5", keys=v.ORDER,
                              marker_style="edge_fill")
        ax.set_ylim(min(-0.2, np.floor(10 * min(x.min() for x in r.values())) / 10), 1.0)
        ax_c = ax
    if WAF:
        ax = fig.add_subplot(inner[1])
        s5._draw_violin_panel(ax, F, "c", ylabel="$(p/p_0)\\,\\cos\\phi\\,v^{*2}$\n(m$^2$ s$^{-2}$)",
                              title=f"Eastward wave-activity flux of the JJA v$_{{250}}$ trend pattern\n"
                                    f"({RMS_LAT[0]:.0f}-{RMS_LAT[1]:.0f}°N, 60°W-120°E, 1981-2014)",
                              keys=v.ORDER, marker_style="edge_fill")
        draw_rean_lines(ax, F_rean)
        ax.set_ylim(0, 1.25 * max([fe] + list(F_rean.values()) + [x.max() for x in F.values()]))
        ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)   # one row above the reanalysis lines (2026-11-03)
    if RMS:
        ax = fig.add_subplot(inner[1])
        s5._draw_violin_panel(ax, R, "c", ylabel=f"RMS JJA v$_{{250}}$ trend\n(m s$^{{-1}}$ / {NY} yr)",
                              title=f"Strength of the JJA v$_{{250}}$ trend pattern ({RMS_LAT[0]:.0f}-{RMS_LAT[1]:.0f}°N, "
                                    f"60°W-120°E, 1981-2014)", keys=v.ORDER, marker_style="edge_fill")
        ax.set_ylim(0, None)
        ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.90))

    e5.scale_fonts(fig, e5.FONT_SCALE)
    for a_ in fig.axes:
        if a_.name != "cartopy.geoaxes" and a_ is not cax:
            for t in a_.get_xticklabels():
                t.set_fontsize(12)
        for t in a_.texts:
            if t.get_text() in ("a", "b", "c", "d", "e", "f"):
                t.set_position((t.get_position()[0], 1.09 if t.get_text() != "a" else 1.05))
    if XSEC:
        place_xsec_legends(fig, xs_axes)
    if WITH_CORR:
        _place_free_legend(fig, ax_c, fontsize=8 * e5.FONT_SCALE + e5.FONT_ADD)
    stem = os.path.join(v.OUT, "figS_va_jja_250hPa_wavetrain_summary_1981_2014" + ("_xsec" if XSEC else "") + ("_rms" if RMS else ""))   # --waf is the manuscript build (2026-10-11)
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {stem}.png/.pdf")


def _place_free_legend(fig, ax, fontsize=8):
    """Put the band legend where its box covers no violin body, marker or error bar."""
    from matplotlib.collections import PolyCollection, PathCollection
    cands = [("upper left", (x0, 1.0)) for x0 in np.arange(0.0, 0.76, 0.025)]
    for loc, anchor in cands:
        leg = ax.legend(fontsize=fontsize, loc=loc, bbox_to_anchor=anchor, frameon=True, facecolor="white",
                        framealpha=0.9, edgecolor="white")
        fig.canvas.draw()
        bb = leg.get_window_extent().expanded(1.02, 1.04)
        hit = False
        for c in ax.collections:
            if isinstance(c, PathCollection):
                pts = c.get_offset_transform().transform(c.get_offsets())
                hit |= bool(np.any(bb.contains(pts[:, 0], pts[:, 1]) if hasattr(bb.contains(0, 0), '__len__') else
                                   [bb.contains(x, y) for x, y in pts]))
            elif isinstance(c, PolyCollection):
                for pth in c.get_paths():
                    v_ = c.get_transform().transform(pth.vertices)
                    if v_[:, 1].max() - v_[:, 1].min() > 0.5 * ax.bbox.height:
                        continue  # the band itself
                    hit |= any(bb.contains(x, y) for x, y in v_)
                    if not hit and bb.overlaps(pth.get_extents(c.get_transform())):
                        ext = pth.get_extents(c.get_transform())
                        hit |= ext.y1 > bb.y0 and ext.x1 > bb.x0 and ext.x0 < bb.x1
        for ln in ax.lines:
            xy = ln.get_transform().transform(ln.get_xydata())
            if len(xy) == 2 and abs(xy[0, 1] - xy[1, 1]) < 1e-6 and abs(xy[1, 0] - xy[0, 0]) > 0.5 * ax.bbox.width:
                continue  # zero line
            hit |= any(bb.contains(x, y) for x, y in xy)
            if len(xy) == 2:  # vertical error bar segment crossing the box
                xm = xy[:, 0].mean()
                hit |= bb.x0 < xm < bb.x1 and max(xy[:, 1]) > bb.y0 and min(xy[:, 1]) < bb.y1
        print(f"  legend panel c at {loc} anchor x={anchor[0]:.3f}: {'overlap' if hit else 'OK'}")
        if not hit:
            return leg
    print("  WARNING: no free legend placement found in panel c")
    return leg


KEY3 = {"AMIP": "amip", "AMIP_PIFORCING": "amip_piforcing", "NGCM": "NeuralGCM37"}   # Figure 5 key -> Figure 3 key


def draw_xsec(fig, xsg, era, data):
    """Panels b-e: cos(lat)-weighted 44-64N mean JJA v250 trend vs longitude, one thin line per member, grouped
    and coloured as the Figure 3 time series (fig3_tropical_humidity_t250.PANELS / COLORS)."""
    import plot_va_jja_phase_amplitude as pa
    import fig3_tropical_humidity_t250 as f3
    p_era = pa.profile(era)
    prof = {k: np.array([pa.profile(m) for m in data[k]]) for k in v.ORDER}
    lim = float(np.ceil(np.nanmax(np.abs(np.concatenate([x.ravel() for x in prof.values()] + [p_era])))))
    print(f"cross sections {pa.LAT0:.0f}-{pa.LAT1:.0f}N: common y-range +/-{lim:g} m/s per {NY} yr")
    axes = []
    for idx, (_, title, keys3, _) in enumerate(f3.PANELS):
        ax = fig.add_subplot(xsg[idx // 2, idx % 2])
        ax.plot(pa.X, p_era, color="k", lw=2.2, zorder=10, label="ERA5")
        for k in v.ORDER:
            k3 = KEY3.get(k, k)
            if k3 not in keys3:
                continue
            thin = k3 == "NeuralGCM37"
            name = f3.LABELS[k3].replace("-\n", "-").replace("\n", " ")
            for i, pr in enumerate(prof[k]):
                ax.plot(pa.X, pr, color=f3.COLORS[k3], lw=0.7 if thin else 1.2, alpha=0.4 if thin else 0.9,
                        ls="--" if k3 == "NeuralGCM-HRD" else "-", zorder=2 if thin else f3.ZORDER.get(k3, 5),
                        label=name if i == 0 else None)
        ax.axhline(0, ls="--", c="k", lw=0.8)
        for c in pa.CENTRES_LON:
            ax.axvline(c, color="0.45", lw=0.8, ls=":", gid="guide")   # legends may cover these guides
        ax.set_xlim(pa.LON_W, pa.LON_E)
        ticks = np.arange(-60, 121, 30)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{abs(t)}°{'W' if t < 0 else ('E' if t > 0 else '')}" for t in ticks])
        ax.set_ylim(-lim, lim)
        ax.set_title(title, fontsize=11, weight="bold")
        if idx % 2 == 0:
            ax.set_ylabel(f"JJA v$_{{250}}$ trend\n(m s$^{{-1}}$ / {NY} yr)", fontsize=10)
        ax.grid(alpha=0.3, linestyle=":")
        ax.text(-0.06 if idx % 2 else -0.14, 1.05, "bcde"[idx], transform=ax.transAxes, fontsize=11, weight="bold")
        axes.append(ax)
    return axes


def place_xsec_legends(fig, axes):
    """Free legend per cross-section panel (no line inside, Figure 3 rule); raise the common y top in 1 m/s steps
    if some panel has no free spot."""
    import fig3_tropical_humidity_t250 as f3
    lo, top = axes[0].get_ylim()
    while True:
        found = {}
        for ax in axes:
            ax.set_ylim(lo, top)
        for j, ax in enumerate(axes):
            hit = None
            for fs in (11.0, 10.0, 9.0, 8.5):
                for loc in f3.TS_LEG_LOCS:
                    for ncol in (2, 3, 1):
                        leg = ax.legend(fontsize=fs, handlelength=0.9, columnspacing=0.8, loc=loc, ncol=ncol,
                                        frameon=True, facecolor="white", framealpha=0.85, edgecolor="white")
                        fig.canvas.draw()
                        guides = [ln for ln in ax.lines if ln.get_gid() == "guide"]
                        for ln in guides:
                            ln.remove()
                        free = f3._legend_hits(ax, leg) == 0
                        for ln in guides:
                            ax.add_line(ln)
                        if free:
                            hit = (fs, loc, ncol)
                            break
                        leg.remove()
                    if hit:
                        break
                if hit:
                    break
            if hit is None:
                break
            found["bcde"[j]] = hit
        else:
            break
        for ax in axes:
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        top += 1.0
        if top > -lo + 6:
            raise RuntimeError("no free legend placement in the cross sections")
    for k, (fs, loc, ncol) in found.items():
        print(f"  panel {k} legend: '{loc}', ncol {ncol}, {fs:g} pt, no line inside (y {lo:g} to {top:g})")


if __name__ == "__main__":
    main()
