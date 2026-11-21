#!/usr/bin/env python
"""
Figure 6 (250 hPa streamfunction trend maps, 1981-2014) with significance that accounts for
temporal autocorrelation and multiple testing across spatially correlated grid points.

Same layout, colour scale, panels and n_eff pattern correlations as
plot_fig6_streamfunction_reordered.py. Changes to the stippling:

  ERA5 panel   local OLS t-test with an AR(1) effective sample size from the detrended
               residuals at each grid point, then Benjamini-Hochberg FDR at q = 0.10.
               q = 2 alpha keeps field significance near alpha = 0.05 for spatially
               correlated fields (Wilks 2016, BAMS).
  model panels p-value that the ERA5 trend is drawn from the member distribution
               (t prediction interval, mean +/- t_{n-1} s sqrt(1 + 1/n)), then BH FDR
               at q = 0.10 within each panel. Stippling = ERA5 inconsistent with the
               ensemble after FDR. (The previous version stippled ERA5 outside the
               interpolated 5-95th percentile of members, with no multiplicity control.)

Member trend maps come from data/hsf250_member_trends/ (compute_hsf250_member_trends.py,
same loaders as Figure 6). AMIP and AMIP-piForcing restricted to forcing variant f1; the
broken AMIP member CESM2-WACCM-FV2_r2i1p1f1 and the all-zero AMIP-piForcing GISS-E2-1-G
member are excluded (see plot_fig6_wavepath_profiles.EXCLUDE). ERA5 annual means are read
one year at a time.

    python figS8_psi250_trend_maps.py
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

import numpy as np
import xarray as xr
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
from scipy import stats

import plot_fig6_streamfunction_reordered as f6
from plot_fig6_wavepath_profiles import EXCLUDE, F1

BASE_DIR = paths.CTB_DIR
TREND_DIR = os.path.join(BASE_DIR, "data", "hsf250_member_trends")
OUT_DIR = os.path.join(BASE_DIR, "data", "figures", "reordered_panels_f1")
Q_FDR = 0.10
PANELS = [  # (title as in Figure 6, member-trend key)
    ("ERA5", "era5"), ("AMIP", "amip"), ("AMIP-piForcing", "amip_piforcing"),
    ("NeuralGCM", "NeuralGCM37"), ("NeuralGCM (AIMIP)", "NeuralGCM"), ("MD-1p5", "MD-1p5"),
    ("ArchesWeather-V2", "ArchesWeather"), ("ArchesWeatherGen-V2", "ArchesWeatherGen"),
    ("cBottle-1-3", "cBottle-1-3"), ("ACE2-1-ERA5", "ACE2-ERA5"),
    ("ACE2-ERA5 (full forcing)", "ACE2_37"), ("ACE2-ERA5 (fixed CO$_2$)", "ACE2_FIXED"),
]


def bh_reject(p, q):
    """Benjamini-Hochberg over all finite p; returns a boolean array of p's shape."""
    flat = p.ravel()
    ok = np.isfinite(flat)
    order = np.argsort(flat[ok])
    ranked = flat[ok][order]
    m = ranked.size
    below = ranked <= q * np.arange(1, m + 1) / m
    rej = np.zeros(m, bool)
    if below.any():
        rej[order[: np.nonzero(below)[0].max() + 1]] = True
    out = np.zeros(flat.size, bool)
    out[np.nonzero(ok)[0]] = rej
    return out.reshape(p.shape)


def area_frac(mask, lat):
    w = np.broadcast_to(np.cos(np.radians(lat))[:, None], mask.shape)
    return float(np.sum(w * mask) / np.sum(w))


def load_members(key):
    ds = xr.open_dataset(os.path.join(TREND_DIR, f"{key}_hsf250_trend_1981_2014.nc"))
    da = ds["hsf250_trend"]
    labs = [str(x) for x in ds["member_label"].values]
    if key in ("amip", "amip_piforcing"):
        keep = [i for i, lab in enumerate(labs) if F1.search(lab.split("_")[-1]) and lab not in EXCLUDE]
        da = da.isel(member_id=keep)
        print(f"  {key}: {len(keep)} of {len(labs)} members (f1, exclusions applied)")
    return da / f6.N_YEARS          # per-year slope, m2/s per yr (what f6._plot_map expects)


def era5_annual():
    """ERA5 annual-mean psi250, 1981-2014, read one year at a time; lon -180..180 as in Figure 6."""
    ds = xr.open_dataset(os.path.join(f6.DATA_DIR, "hsf_va_era5_monthly_1981_2014.nc"))
    da = f6._select_250_hpa(f6._extract_hsf_var(ds))
    if "member_id" in da.dims:
        da = da.isel(member_id=0)
    lat = f6._get_name(da, ["lat", "latitude"])
    lon = f6._get_name(da, ["lon", "longitude"])
    da = da.rename({lat: "lat", lon: "lon"}).sortby("lat")
    if float(da["lon"].max()) > 180:
        da = da.assign_coords(lon=((da["lon"] + 180) % 360) - 180).sortby("lon")
    years = np.arange(f6.START_YEAR, f6.END_YEAR + 1)
    arr = np.empty((years.size, da.sizes["lat"], da.sizes["lon"]), np.float32)
    for i, y in enumerate(years):
        arr[i] = da.sel(time=str(y)).mean("time").values
    return years, arr, da["lat"].values, da["lon"].values


def ar1_trend_p(years, y):
    """Per-grid-point OLS slope and two-sided p with AR(1) n_eff from detrended residuals."""
    t = (years - years.mean()).astype(np.float64)
    n = years.size
    ym = y.mean(0, dtype=np.float64)
    b = np.tensordot(t, y - ym, axes=(0, 0)) / np.sum(t ** 2)
    resid = y - ym - b[None] * t[:, None, None]
    r1 = np.sum(resid[1:] * resid[:-1], 0) / np.sum(resid ** 2, 0)
    n_eff = np.clip(n * (1 - r1) / (1 + r1), 3, n)
    se = np.sqrt(np.sum(resid ** 2, 0) / (n_eff - 2) / np.sum(t ** 2))
    p = 2 * stats.t.sf(np.abs(b / se), n_eff - 2)
    return b, p, n_eff


def consistency_p(era_on_model, members):
    """Two-sided p that ERA5 comes from the member distribution (t prediction interval)."""
    m = members.mean("member_id").values
    s = members.std("member_id", ddof=1).values
    n = members.sizes["member_id"]
    with np.errstate(invalid="ignore", divide="ignore"):
        tt = (era_on_model - m) / (s * np.sqrt(1 + 1 / n))
    return 2 * stats.t.sf(np.abs(tt), n - 1)


# --- pattern correlation on the common NeuralGCM 2.8-deg grid (area weighted, n_eff p) ---
NGCM_FILE = os.path.join(f6.DATA_DIR, "hsf_va_ngcm_monthly_1981_2014.nc")
_REGRIDDERS = {}


def _bounds(c, lo, hi):
    c = np.asarray(c, float)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.r_[max(lo, c[0] - (mid[0] - c[0])), mid, min(hi, c[-1] + (c[-1] - mid[-1]))]


def _target_grid():
    ds = xr.open_dataset(NGCM_FILE)
    lat = np.sort(ds["latitude"].values.astype(float))
    lon = np.sort(((ds["longitude"].values.astype(float) + 180) % 360) - 180)
    dlon = np.diff(lon).mean()
    return xr.Dataset(coords={"lat": lat, "lon": lon,
                              "lat_b": _bounds(lat, -90, 90),
                              "lon_b": np.r_[lon - dlon / 2, lon[-1] + dlon / 2]})


def to_common(da):
    """Conservative regrid of a (lat, lon) field to the NeuralGCM grid."""
    import xesmf as xe
    da = da.sortby("lat").sortby("lon")
    key = (da.sizes["lat"], da.sizes["lon"], float(da["lat"][0]), float(da["lon"][0]))
    if key not in _REGRIDDERS:
        lat, lon = da["lat"].values.astype(float), da["lon"].values.astype(float)
        dlon = np.diff(lon).mean()
        src = xr.Dataset(coords={"lat": lat, "lon": lon, "lat_b": _bounds(lat, -90, 90),
                                 "lon_b": np.r_[lon - dlon / 2, lon[-1] + dlon / 2]})
        _REGRIDDERS[key] = xe.Regridder(src, _target_grid(), "conservative_normed", periodic=True)
    return _REGRIDDERS[key](da.transpose("lat", "lon"))


def weighted_pattern_corr(a, b):
    """cos(lat)-weighted centred pattern correlation on the common grid; p from the spatial
    effective sample size of pattern_corr_sig.corr_pvalue (Bretherton et al. 1999)."""
    from pattern_corr_sig import corr_pvalue
    x, y = a.values, b.values
    w = np.broadcast_to(np.cos(np.radians(a["lat"].values))[:, None], x.shape)
    ok = np.isfinite(x) & np.isfinite(y)
    xm, ym = np.sum(w[ok] * x[ok]) / w[ok].sum(), np.sum(w[ok] * y[ok]) / w[ok].sum()
    r = float(np.sum(w[ok] * (x[ok] - xm) * (y[ok] - ym)) /
              np.sqrt(np.sum(w[ok] * (x[ok] - xm) ** 2) * np.sum(w[ok] * (y[ok] - ym) ** 2)))
    pval, n_eff, n = corr_pvalue(r, np.where(ok, x, np.nan), np.where(ok, y, np.nan))
    return r, pval, n_eff, n


def main():
    years, ann, lat, lon = era5_annual()
    b, p_loc, n_eff = ar1_trend_p(years, ann)
    era_slope = xr.DataArray(b, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    stored = load_members("era5").isel(member_id=0)
    if not np.allclose(stored.values, b, rtol=1e-3, atol=1e-3 * np.nanmax(np.abs(b))):
        raise RuntimeError("ERA5 slope from annual means does not match the stored member-trend file")
    era_sig = bh_reject(p_loc, Q_FDR)
    print(f"\nERA5: median n_eff {np.median(n_eff):.1f} of {years.size}; area with local p<0.05: "
          f"{100 * area_frac(p_loc < 0.05, lat):.1f}%; after BH FDR q={Q_FDR}: {100 * area_frac(era_sig, lat):.1f}%")

    products, stipple = {}, {}
    print("\nModel panels: area where ERA5 is inconsistent with the ensemble")
    print(f"  {'panel':<26}{'n':>4}{'old 5-95% rule':>16}{'local p<0.10':>14}{'FDR q=0.10':>12}")
    for title, key in PANELS:
        if key == "era5":
            products[title] = xr.Dataset({"slope": era_slope})
            stipple[title] = xr.DataArray(era_sig, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
            continue
        mem = load_members(key)
        products[title] = xr.Dataset({"slope": mem.mean("member_id")})
        e_on = era_slope.interp(lat=mem["lat"], lon=mem["lon"]).values
        p = consistency_p(e_on, mem)
        rej = bh_reject(p, Q_FDR)
        stipple[title] = xr.DataArray(rej, dims=("lat", "lon"), coords={"lat": mem["lat"], "lon": mem["lon"]})
        lo, hi = mem.quantile(0.05, "member_id").values, mem.quantile(0.95, "member_id").values
        old = (e_on < lo) | (e_on > hi)
        mlat = mem["lat"].values
        print(f"  {title.replace('$', ''):<26}{mem.sizes['member_id']:>4}{100 * area_frac(old, mlat):>15.1f}%"
              f"{100 * area_frac(p < 0.10, mlat):>13.1f}%{100 * area_frac(rej, mlat):>11.1f}%")

    print("\nPattern correlations with ERA5 on the common 2.8-deg NeuralGCM grid (area weighted, n_eff p):")
    era_c = to_common(era_slope)
    corr = {}
    for t, _ in PANELS:
        old_r, old_p = f6._safe_corr_with_era5(t, products[t]["slope"], era_slope)
        r, pv, ne, n = weighted_pattern_corr(to_common(products[t]["slope"]), era_c)
        corr[t] = (r, pv)
        print(f"  {t.replace('$', ''):<26} new r={r:+.2f} p={pv:.3f} n_eff={ne:.1f} of {n}   (old native-grid unweighted r={old_r:+.2f} p={old_p:.3f})")

    fig = plt.figure(figsize=(8, 11))
    gs = GridSpec(4, 3, figure=fig, left=0.04, right=0.99, top=0.95, bottom=0.12, wspace=0.05, hspace=0.05)
    cmap = f6.build_diverging_cmap("Blues", "Oranges")
    im = None
    for i, (title, _) in enumerate(PANELS):
        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs[r, c], projection=ccrs.Robinson(central_longitude=210))
        res = f6._plot_map(ax, products[title], f6._title_with_corr(title, *corr[title]), "abcdefghijkl"[i], cmap,
                           stipple_mask=stipple[title])
        im = res if res is not None else im
    cax = fig.add_axes([0.19, 0.11, 0.65, 0.02])
    cb = plt.colorbar(im, cax=cax, drawedges=True, orientation="horizontal")
    cb.set_ticks(f6.CBAR_TICKS)
    cb.set_label(f"1981-2014 $\\psi$250 trend ($\\mathrm{{10^6\\ m^2\\ s^{{-1}}}}$ / {f6.N_YEARS} yr)", fontsize=11)
    cb.ax.tick_params(labelsize=9)
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, "fig6_hsf250_annual_1981_2014_spatial_trends_reordered_fdr")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"\nsaved {stem}.png/.pdf")
    print(f"""
CAPTION MUST STATE:
  - (a) stippling: ERA5 trend significant after a t-test with AR(1) effective sample size and
    Benjamini-Hochberg false discovery rate control at q = {Q_FDR} (Wilks 2016).
  - (b-l) stippling: ERA5 trend inconsistent with the ensemble (two-sided t prediction interval
    from the members, n-1 dof) after FDR control at q = {Q_FDR} within each panel.
  - r in titles: cos(lat)-weighted pattern correlation with ERA5 on the common 2.8-deg NeuralGCM grid
    (conservative regridding); * p<0.05 with a spatial effective sample size (Bretherton et al. 1999).
  - AMIP and AMIP-piForcing restricted to f1; two defective members excluded.""")


if __name__ == "__main__":
    main()
