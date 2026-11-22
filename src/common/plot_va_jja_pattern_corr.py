#!/usr/bin/env python
"""
JJA 250 hPa meridional-wind trend (1981-2014) over the North Atlantic-Europe-Eurasia domain of
Figure 5 (20-80N, 60W-120E): per-member pattern correlation with ERA5 against the AMIP
perfect-model range, and per-member amplitude (regression of member on ERA5 pattern).

Inputs: data/plev_trends/va_<src>_jja[_aimip]_trend_clim_1981_2014.nc (the per-member trend maps
behind figS7_va250_trend_maps.py). 250 hPa selected where a level dimension exists; cBottle-1-3
(no 250 hPa level, HEALPix cells with lat/lon) is interpolated linearly in ln(p) between 300 and
200 hPa and then onto the grid. All fields linearly interpolated to a common 2-deg grid (GLAT/GLON;
used for the box indices). Since 2026-10-10 the pattern correlations, amplitudes and the
perfect-model range are computed on the common NeuralGCM 2.8-deg grid instead (load(key, grid="28"):
conservative area-weighted regridding with plot_fig6_wavepath_profiles.regrid28; cBottle-1-3 is
first interpolated from its HEALPix cells to a global 1-deg grid with the same griddata step).
AMIP and AMIP-piForcing restricted to forcing variant f1, defective members excluded
(plot_fig6_wavepath_profiles.EXCLUDE, plus any member with an all-zero/NaN trend).

Perfect-model range: range over AMIP models with >= 5 f1 members of the mean pattern
correlation between pairs of members of the same model.

    python plot_va_jja_pattern_corr.py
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

import numpy as np
import xarray as xr
from scipy.interpolate import griddata
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import plot_sh_djf_jet_shift_violin_era5zm as e5   # manuscript display names, font scaling
import figS7_va250_trend_maps as s5
from plot_fig6_wavepath_profiles import EXCLUDE, F1

BASE = paths.CTB_DIR
D = os.path.join(BASE, "data", "plev_trends")
OUT = os.path.join(BASE, "data", "figures", "reordered_panels_f1")
NY = 34
GLAT = np.arange(20, 80.1, 2.0)
GLON = np.arange(0, 360, 2.0)
IN_DOMAIN = (GLON >= 300) | (GLON <= 120)
FILES = {"ERA5": "va_era5_jja_trend_clim_1981_2014.nc", "AMIP": "va_amip_jja_trend_clim_1981_2014.nc",
         "AMIP_PIFORCING": "va_amip_piforcing_jja_trend_clim_1981_2014.nc", "NGCM": "va_ngcm_jja_trend_clim_1981_2014.nc",
         "NeuralGCM": "va_NeuralGCM_jja_aimip_trend_clim_1981_2014.nc",
         "NeuralGCM-HRD": "va_NeuralGCM-HRD_jja_aimip_trend_clim_1981_2014.nc",
         "ACE2-ERA5": "va_ACE2-ERA5_jja_aimip_trend_clim_1981_2014.nc", "ACE2_37": "va_ace2_37_jja_trend_clim_1981_2014.nc",
         "ACE2_FIXED": "va_ace2_fixed_jja_trend_clim_1981_2014.nc", "MD-1p5": "va_MD-1p5_jja_aimip_trend_clim_1981_2014.nc",
         "ArchesWeather": "va_ArchesWeather_jja_aimip_trend_clim_1981_2014.nc",
         "ArchesWeatherGen": "va_ArchesWeatherGen_jja_aimip_trend_clim_1981_2014.nc",
         "cBottle-1-3": "va_cBottle-1-3_jja_aimip_trend_clim_1981_2014.nc"}
ORDER = [k for k in FILES if k != "ERA5"]


def _lev(da):
    for n in ("plev", "lev_p", "level", "lev"):
        if n in da.dims:
            return n
    return None


def _labels(ds, da):
    if "member_id" not in da.dims:
        return ["single"]
    lab = ds.attrs.get("member_labels", "")
    lab = lab.split(",") if lab else []
    return lab if len(lab) == da.sizes["member_id"] else [str(m) for m in da["member_id"].values]


_G28 = {}


def grid28():
    """(lat, lon, domain mask) of the NeuralGCM 2.8-deg grid used for pattern correlations."""
    if not _G28:
        import plot_fig6_wavepath_profiles as wp
        g = wp.grid28()
        lat, lon = g["lat"].values, g["lon"].values
        dom = ((lat >= 20) & (lat <= 80))[:, None] & ((lon >= 300) | (lon <= 120))[None, :]
        _G28.update(lat=lat, lon=lon, dom=dom)
    return _G28["lat"], _G28["lon"], _G28["dom"]


def _to28(da_latlon):
    import plot_fig6_wavepath_profiles as wp
    return wp.regrid28(da_latlon).transpose("member_id", "lat", "lon").values


def load(key, grid="2deg", field="slope"):
    """Member trend maps (member, lat, lon) and labels. grid="2deg": linear interpolation to
    GLAT/GLON (box indices). grid="28": conservative regridding to the NeuralGCM 2.8-deg grid
    (pattern correlations, 2026-10-10). Member selection is identical for both grids."""
    ds = xr.open_dataset(os.path.join(D, FILES[key]))
    # 2026-10-11: field="climatology" returns the 1981-2014 JJA mean (m/s) through the same member selection and regridding
    da = ds[field] * (NY if field == "slope" else 1.0)
    labs = _labels(ds, da)
    if "member_id" not in da.dims:
        da = da.expand_dims(member_id=[0])
    lev = _lev(da)
    if key == "cBottle-1-3":
        p = da[lev].values
        w = np.log(25000 / 30000) / np.log(20000 / 30000)
        da = (1 - w) * da.sel({lev: 30000}) + w * da.sel({lev: 20000})
        lat, lon = ds["latitude"].values, ds["longitude"].values % 360
        lon_ext = np.r_[lon, lon - 360, lon + 360]
        lat_ext = np.r_[lat, lat, lat]
        gx, gy = np.meshgrid(GLON, GLAT)
        maps = np.stack([griddata((lon_ext, lat_ext), np.tile(v, 3), (gx, gy), method="linear")
                         for v in da.transpose("member_id", "i").values])
        if grid == "28":
            glat1, glon1 = np.arange(-89.5, 90, 1.0), np.arange(0.5, 360, 1.0)
            hx, hy = np.meshgrid(glon1, glat1)
            m1 = np.stack([griddata((lon_ext, lat_ext), np.tile(v, 3), (hx, hy), method="linear")
                           for v in da.transpose("member_id", "i").values])
            maps28 = _to28(xr.DataArray(m1, dims=("member_id", "lat", "lon"),
                                        coords={"member_id": np.arange(m1.shape[0]), "lat": glat1, "lon": glon1}))
    else:
        if lev is not None:
            pv = da[lev].values
            target = 25000 if np.nanmax(pv) > 2000 else 250
            da = da.sel({lev: target}, method="nearest")
            assert abs(float(da[lev]) - target) < 1e-6 * target + 1, f"{key}: no 250 hPa level"
        la = "lat" if "lat" in da.dims else "latitude"
        lo = "lon" if "lon" in da.dims else "longitude"
        da = da.rename({la: "lat", lo: "lon"})
        da = da.assign_coords(lon=da["lon"] % 360).sortby("lon").sortby("lat")
        if grid == "28":
            maps28 = _to28(da.transpose("member_id", "lat", "lon"))
        da = xr.concat([da.isel(lon=[-1]).assign_coords(lon=da["lon"][-1:] - 360), da,
                        da.isel(lon=[0]).assign_coords(lon=da["lon"][:1] + 360)], dim="lon")
        maps = da.interp(lat=GLAT, lon=GLON).transpose("member_id", "lat", "lon").values
    keep = []
    for i, lab in enumerate(labs):
        if key in ("AMIP", "AMIP_PIFORCING") and (not F1.search(lab.split("_")[-1]) or lab in EXCLUDE):
            continue
        dom = maps[i][:, IN_DOMAIN]
        if not np.isfinite(dom).any() or np.nanmax(np.abs(dom)) == 0:
            print(f"  {key} {lab}: empty/zero trend, dropped")
            continue
        keep.append(i)
    if grid == "28":
        return maps28[keep], [labs[i] for i in keep]
    return maps[keep], [labs[i] for i in keep]


def pcorr(m, e):
    """cos(lat)-weighted centred pattern r and regression amplitude over the Fig. 5 domain, on the
    2-deg GLAT/GLON grid or the 2.8-deg grid (detected from the map shape)."""
    if m.shape[-2:] == (GLAT.size, GLON.size):
        x, y = m[:, IN_DOMAIN], e[:, IN_DOMAIN]
        w = np.broadcast_to(np.cos(np.radians(GLAT))[:, None], x.shape)
    else:
        lat28, _, dom = grid28()
        x, y = m[dom], e[dom]
        w = np.broadcast_to(np.cos(np.radians(lat28))[:, None], m.shape)[dom]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, w = x[ok], y[ok], w[ok]
    xm, ym = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
    cov = np.sum(w * (x - xm) * (y - ym))
    return cov / np.sqrt(np.sum(w * (x - xm) ** 2) * np.sum(w * (y - ym) ** 2)), cov / np.sum(w * (y - ym) ** 2)


def main():
    era, _ = load("ERA5", grid="28")   # 2026-10-10: correlations on the 2.8-deg NeuralGCM grid
    era = era[0]
    data, labels = {}, {}
    for k in ORDER:
        data[k], labels[k] = load(k, grid="28")
    r = {k: np.array([pcorr(m, era)[0] for m in data[k]]) for k in ORDER}
    amp = {k: np.array([pcorr(m, era)[1] for m in data[k]]) for k in ORDER}
    amp["ERA5"] = np.array([1.0])

    within = {}
    for model in sorted({l.split("_")[0] for l in labels["AMIP"]}):
        idx = [i for i, l in enumerate(labels["AMIP"]) if l.split("_")[0] == model]
        if len(idx) >= 5:
            within[model] = np.mean([pcorr(data["AMIP"][a], data["AMIP"][b])[0] for a, b in itertools.combinations(idx, 2)])
    lo, hi = min(within.values()), max(within.values())
    disp = {k: (np.mean([pcorr(a, b)[0] for a, b in itertools.combinations(data[k], 2)]) if len(data[k]) > 1 else np.nan)
            for k in ORDER}
    print(f"AMIP perfect-model range {lo:.2f}-{hi:.2f} ({len(within)} models: " +
          ", ".join(f"{m} {v:.2f}" for m, v in within.items()) + ")")
    print(f"  {'ensemble':<18}{'n':>4}{'r mean':>8}{'r 5-95/range':>15}{'vs band':>10}{'amp':>7}{'member-pair r':>15}")
    for k in ORDER:
        v = r[k]
        a, b = (np.percentile(v, [5, 95]) if v.size >= 10 else (v.min(), v.max()))
        pos = "above" if v.mean() > hi else ("inside" if v.mean() >= lo else "below")
        print(f"  {k:<18}{v.size:>4}{v.mean():>8.2f}{f'{a:.2f}-{b:.2f}':>15}{pos:>10}{amp[k].mean():>7.2f}{disp[k]:>15.2f}")

    fig = plt.figure(figsize=(14.6, 9.6))
    gs = GridSpec(2, 1, figure=fig, hspace=0.55)
    ax = fig.add_subplot(gs[0])
    ax.axhspan(lo, hi, color="0.85", zorder=0, lw=0, label="AMIP perfect-model range\n(within-model member pairs)")
    s5._draw_violin_panel(ax, r, "a", ylabel="v$_{250}$ trend pattern\ncorrelation with ERA5",
                          title="North Atlantic-Eurasia (20-80°N, 60°W-120°E) JJA pattern correlation with ERA5", keys=ORDER,
                          marker_style="edge_fill")   # 2026-10-09: grey edge, violin-colour fill (correlation panel)
    ax.set_ylim(min(-0.2, np.floor(10 * min(v.min() for v in r.values())) / 10), 1.0)
    ax.legend(fontsize=8, loc="lower left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="white")
    ax = fig.add_subplot(gs[1])
    s5._draw_violin_panel(ax, amp, "b", ylabel="Trend amplitude\n(regression on ERA5 pattern)",
                          title="JJA v$_{250}$ trend amplitude relative to ERA5 (1981-2014)", keys=ORDER)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    e5.scale_fonts(fig, e5.FONT_SCALE)
    for a_ in fig.axes:
        for t in a_.get_xticklabels():
            t.set_fontsize(12)
        for t in a_.texts:
            if t.get_text() in ("a", "b"):
                t.set_position((t.get_position()[0], 1.09))
    os.makedirs(OUT, exist_ok=True)
    stem = os.path.join(OUT, "figS_va_jja_250hPa_natl_eurasia_pattern_corr_1981_2014")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {stem}.png/.pdf")


if __name__ == "__main__":
    main()
