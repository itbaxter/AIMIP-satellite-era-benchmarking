#!/usr/bin/env python
"""
Figure 6 alternative: the 1981-2014 250 hPa streamfunction trend sampled along the two
Rossby wave paths that leave the central Pacific, instead of global maps.

Field: eddy (zonal-mean removed) psi250 trend per member, from
data/hsf250_member_trends/ (compute_hsf250_member_trends.py, same loaders as Figure 6).

Paths: each centre of action is the ERA5 extremum (stated sign) inside a fixed search box;
the path starts on the equator below the first centre and joins the centres with
great-circle segments, sampled every ~200 km. Because the centres are ERA5's, a model
whose wave train is displaced shows a phase shift or reduced amplitude along the path.

Layout: (a) ERA5 eddy trend map with both paths; (b-i) profiles along the northern
(left) and southern (right) path for the fig4 groupings. AMIP and AMIP-piForcing
restricted to forcing variant f1. Prints, per ensemble, the along-path correlation with
ERA5 and the projection amplitude (regression of member on ERA5 profile).

    python plot_fig6_wavepath_profiles.py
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
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import itertools
from scipy.interpolate import CubicSpline
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BASE_DIR = paths.CTB_DIR
IN_DIR = os.path.join(BASE_DIR, "data", "hsf250_member_trends")
OUT_DIR = os.path.join(BASE_DIR, "data", "figures", "reordered_panels_f1")
SCALE = 1e6
NY = 34

mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 11})
FS_TITLE, FS_LABEL, FS_TICK, FS_LEG, FS_LETTER = 13, 11.5, 10.5, 9.5, 15

# (name, lat range, lon range 0-360, sign of ERA5 extremum, C/A in that hemisphere)
NH_CENTRES = [("Central Pacific", (5, 30), (160, 230), -1, "C"),
              ("North Pacific", (35, 60), (160, 200), +1, "A"),
              ("NW North America", (45, 65), (215, 250), -1, "C"),
              ("Labrador", (50, 75), (280, 330), +1, "A")]
SH_CENTRES = [("Central Pacific", (-30, -5), (170, 240), +1, "C"),
              ("Subtropical S. Pacific", (-45, -30), (190, 225), -1, "A"),
              ("Amundsen Sea", (-70, -50), (230, 280), +1, "C"),
              ("South Atlantic", (-60, -40), (310, 345), -1, "A")]

_C = ["#B80058", "#FF5CAA", "#EBAC23", "#B24502", "#008CF9", "#5954D6", "#00C6F8",
      "#00A76C", "#65FFC8", "#FEAE7C", "#EDC1F5", "#D163E6", "#00BBAD", "#878500"]
COLORS = {"amip": "silver", "amip_piforcing": _C[1], "NeuralGCM": _C[2], "NeuralGCM-HRD": _C[3], "NeuralGCM37": _C[3],
          "ACE2_37": _C[4], "ACE2_FIXED": "silver", "ACE2-ERA5": _C[6], "MD-1p5": _C[9],
          "ArchesWeather": _C[10], "ArchesWeatherGen": _C[11], "cBottle-1-3": "#1B3A8A"}
LABELS = {"amip": "AMIP", "amip_piforcing": "AMIP-piForcing", "NeuralGCM": "NeuralGCM (AIMIP)",
          "NeuralGCM37": "NeuralGCM (37 members)",
          "NeuralGCM-HRD": "NeuralGCM-HRD", "ACE2_37": "ACE2-ERA5 (full forcing)",
          "ACE2_FIXED": "ACE2-ERA5 (fixed CO$_2$)", "ACE2-ERA5": "ACE2-1-ERA5 (AIMIP)",
          "MD-1p5": "MD-1p5", "ArchesWeather": "ArchesWeather-V2",
          "ArchesWeatherGen": "ArchesWeatherGen-V2", "cBottle-1-3": "cBottle-1-3"}
GROUPS = [("Physics-based Models", ["amip", "amip_piforcing"]),
          ("Hybrid Models", ["NeuralGCM37", "NeuralGCM"]),
          ("ACE2-ERA5 (SFNO)", ["ACE2_37", "ACE2_FIXED", "ACE2-ERA5"]),
          ("AIMIP data-driven Models", ["MD-1p5", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"])]
ZORDER = {"ACE2_FIXED": 3, "ACE2_37": 4, "ArchesWeather": 6, "ArchesWeatherGen": 7, "cBottle-1-3": 5}
F1 = re.compile(r"r\d+i\d+p\d+f1$")
# colour scale copied from plot_fig6_streamfunction_reordered.py (current Figure 6)
PLOT_VMAX = 6.0
PLOT_LEVELS = np.arange(-PLOT_VMAX, PLOT_VMAX + 0.001, PLOT_VMAX / 10.0)
CBAR_TICKS = np.arange(-PLOT_VMAX, PLOT_VMAX + 0.001, 1.2)


def build_diverging_cmap(cmap_neg="Blues", cmap_pos="Oranges"):
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    return mpl.colors.LinearSegmentedColormap.from_list("custom_div", np.vstack((colors2, np.ones((20, 4)), colors1)))
# members removed by name, with the reason (checked 2026-10-08 from global eddy-trend rms)
EXCLUDE = {"CESM2-WACCM-FV2_r2i1p1f1": "short broken run; eddy-trend rms 8.6 vs AMIP median 1.7",
           "GISS-E2-1-G_r1i1p1f1": "AMIP-piForcing archive holds only 1950-1971; trend identically 0",
           # 2026-10-11 (user approved): CMCC-CM2-HR4 amip does not follow the prescribed SST in 2013-2014
           "CMCC-CM2-HR4_r1i1p1f1": "AMIP run does not follow the prescribed SST in 2013-2014 (tropical-mean tas anomaly vs 2006-2010 -0.39 K in 2013 and -0.44 K in 2014, other AMIP models +0.03 to +0.26 K); Fig. 2 tropical T250 trend 0.381 vs AMIP median 0.885 K/34yr"}


def load(key):
    ds = xr.open_dataset(os.path.join(IN_DIR, f"{key}_hsf250_trend_1981_2014.nc"))
    da = ds["hsf250_trend"] / SCALE
    labs = [str(x) for x in ds["member_label"].values]
    if key in ("amip", "amip_piforcing"):
        for lab in labs:
            if lab in EXCLUDE:
                print(f"  {key}: dropped {lab} ({EXCLUDE[lab]})")
        keep = [i for i, lab in enumerate(labs) if F1.search(lab.split("_")[-1]) and lab not in EXCLUDE]
        da = da.isel(member_id=keep)
        print(f"  {key}: kept {len(keep)} of {len(labs)} members with variant f1")
    lat = "lat" if "lat" in da.dims else "latitude"
    lon = "lon" if "lon" in da.dims else "longitude"
    da = da.rename({lat: "lat", lon: "lon"})
    da = da.assign_coords(lon=da["lon"] % 360).sortby("lon").sortby("lat")
    da = da - da.mean("lon")                                   # eddy component
    # cyclic padding so interpolation works across 0/360
    da = xr.concat([da.isel(lon=[-1]).assign_coords(lon=da["lon"][-1:] - 360), da,
                    da.isel(lon=[0]).assign_coords(lon=da["lon"][:1] + 360)], dim="lon")
    return da


def find_centres(era, centres):
    out = []
    for name, (la0, la1), (lo0, lo1), sign, ca in centres:
        sub = era.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
        idx = np.unravel_index(np.nanargmax(sign * sub.values), sub.shape)
        out.append((name, float(sub["lat"][idx[0]]), float(sub["lon"][idx[1]]), ca,
                    float(sub.values[idx])))
    return out


def gc_points(p0, p1, step_km=200.0):
    """Great-circle points from p0 to p1 (lat, lon in degrees), excluding p1."""
    la0, lo0, la1, lo1 = map(np.radians, (*p0, *p1))
    v0 = np.array([np.cos(la0) * np.cos(lo0), np.cos(la0) * np.sin(lo0), np.sin(la0)])
    v1 = np.array([np.cos(la1) * np.cos(lo1), np.cos(la1) * np.sin(lo1), np.sin(la1)])
    om = np.arccos(np.clip(v0 @ v1, -1, 1))
    n = max(2, int(np.ceil(om * 6371 / step_km)))
    f = np.linspace(0, 1, n, endpoint=False)
    v = (np.sin((1 - f) * om)[:, None] * v0 + np.sin(f * om)[:, None] * v1) / np.sin(om)
    return np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1]))), np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360, om * 6371


def _haversine_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def build_path(centres, eq_lon, step_km=200.0):
    """Smooth path from the equator through the centres: cubic spline in (lat, lon) against
    cumulative chord length, resampled every step_km along the curve. Returns lats, lons,
    distance (1000 km) and the distance of each centre."""
    pts = np.array([(0.0, eq_lon)] + [(c[1], c[2]) for c in centres])
    chord = np.concatenate([[0], np.cumsum(_haversine_km(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]))])
    spl_la, spl_lo = CubicSpline(chord, pts[:, 0]), CubicSpline(chord, pts[:, 1])
    tt = np.linspace(0, chord[-1], 4000)
    la, lo = spl_la(tt), spl_lo(tt)
    arc = np.concatenate([[0], np.cumsum(_haversine_km(la[:-1], lo[:-1], la[1:], lo[1:]))])
    dist = np.arange(0, arc[-1], step_km)
    dist = np.append(dist, arc[-1])
    t_at = np.interp(dist, arc, tt)
    ticks = np.interp(chord, tt, arc)
    return spl_la(t_at), spl_lo(t_at) % 360, dist / 1000.0, ticks / 1000.0


def sample(da, lats, lons):
    p = xr.DataArray(np.arange(lats.size), dims="pt")
    return da.interp(lat=xr.DataArray(lats, dims="pt"), lon=xr.DataArray(lons, dims="pt")).assign_coords(pt=p)


GRID_LAT = np.arange(-80, 80.1, 2.0)
GRID_LON = np.arange(0, 360, 2.0)
REGIONS = {"tropics": [(-30, 30)], "extratropics": [(30, 80), (-80, -30)],
           "NH extratropics": [(30, 80)], "SH extratropics": [(-80, -30)]}
PHYS = ("amip", "amip_piforcing")


def regrid(da):
    return da.interp(lat=GRID_LAT, lon=GRID_LON)


# 2026-10-10: pattern correlations (Fig. 6c-d, their AMIP perfect-model bands, member-pair
# dispersion) are computed on the common NeuralGCM 2.8-deg grid (64 Gaussian lat x 128 lon, read
# from data/monthly_streamfunction/hsf_va_ngcm_monthly_1981_2014.nc) after conservative
# area-weighted regridding (xesmf "conservative_normed", periodic=True; cell edges at coordinate
# midpoints, as figS9_psi250_trend_maps.to_common). Box indices (Gill couplet G,
# node percentiles) stay on the native grids and GRID above.
NGCM_GRID_FILE = os.path.join(BASE_DIR, "data", "monthly_streamfunction", "hsf_va_ngcm_monthly_1981_2014.nc")
_G28 = {}


def _cell_bounds(c, lo=-90.0, hi=90.0):
    c = np.asarray(c, float)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.r_[max(lo, c[0] - (mid[0] - c[0])), mid, min(hi, c[-1] + (c[-1] - mid[-1]))]


def grid28():
    """Target grid (lat ascending, lon 0-360 ascending) with cell bounds."""
    if "target" not in _G28:
        with xr.open_dataset(NGCM_GRID_FILE) as ds:
            lat = np.sort(ds["latitude"].values.astype(float))
            lon = np.sort(ds["longitude"].values.astype(float) % 360)
        dlon = float(np.diff(lon).mean())
        _G28["target"] = xr.Dataset(coords={"lat": lat, "lon": lon, "lat_b": _cell_bounds(lat),
                                            "lon_b": np.r_[lon - dlon / 2, lon[-1] + dlon / 2]})
    return _G28["target"]


def regrid28(da):
    """Conservative regrid of a regular (..., lat, lon) field to the NeuralGCM 2.8-deg grid. The
    cyclic padding added by load() is removed first (only 0 <= lon < 360 is used)."""
    import xesmf as xe
    da = da.assign_coords(lon=da["lon"].astype(float))
    da = da.isel(lon=np.nonzero((da["lon"].values >= 0) & (da["lon"].values < 360))[0])
    da = da.sortby("lat").sortby("lon")
    lat, lon = da["lat"].values.astype(float), da["lon"].values.astype(float)
    key = (lat.size, lon.size, round(lat[0], 6), round(lon[0], 6), round(lat[-1], 6))
    if key not in _G28:
        dlon = float(np.diff(lon).mean())
        src = xr.Dataset(coords={"lat": lat, "lon": lon, "lat_b": _cell_bounds(lat),
                                 "lon_b": np.r_[lon - dlon / 2, lon[-1] + dlon / 2]})
        _G28[key] = xe.Regridder(src, grid28(), "conservative_normed", periodic=True)
    dims = [d for d in da.dims if d not in ("lat", "lon")] + ["lat", "lon"]
    return _G28[key](da.transpose(*dims))


def grid_of(m):
    """(lat, lon) coordinates of a 2-D map on GRID (2 deg) or on the 2.8-deg grid, by shape."""
    shp = np.shape(m)[-2:]
    if shp == (GRID_LAT.size, GRID_LON.size):
        return GRID_LAT, GRID_LON
    g = grid28()
    if shp == (g["lat"].size, g["lon"].size):
        return g["lat"].values, g["lon"].values
    raise ValueError(f"map shape {shp} matches neither the 2-deg nor the 2.8-deg grid")


def region_metrics(m, e, region):
    """Area-weighted centred pattern correlation and regression amplitude of member map m on ERA5 map e
    (2-deg GRID or the 2.8-deg grid, detected from the map shape)."""
    glat, glon = grid_of(m)
    sel = np.zeros(glat.size, bool)
    for a, b in REGIONS[region]:
        sel |= (glat >= a) & (glat <= b)
    w = np.broadcast_to(np.cos(np.radians(glat[sel]))[:, None], (sel.sum(), glon.size))
    x, y = m[sel], e[sel]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, w = x[ok], y[ok], w[ok]
    xm, ym = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
    cov = np.sum(w * (x - xm) * (y - ym))
    return cov / np.sqrt(np.sum(w * (x - xm) ** 2) * np.sum(w * (y - ym) ** 2)), cov / np.sum(w * (y - ym) ** 2)


def main():
    era = load("era5").isel(member_id=0)
    nh, sh = find_centres(era, NH_CENTRES), find_centres(era, SH_CENTRES)
    eq_lon = 0.5 * (nh[0][2] + sh[0][2])   # one shared equatorial start, between the two Gill cyclones
    print(f"\nShared equatorial start: 0.0N {eq_lon:.1f}E")
    paths = {}
    for hemi, cen in (("NH", nh), ("SH", sh)):
        print(f"\n{hemi} centres (ERA5 eddy psi250 trend, 1e6 m2/s per {NY} yr):")
        for name, la, lo, ca, v in cen:
            print(f"  {name:<24} {ca}  {la:+6.1f} {lo:6.1f}E  {v:+.2f}")
        paths[hemi] = (cen, *build_path(cen, eq_lon))

    keys = [k for _, ks in GROUPS for k in ks]
    prof, grid = {}, {}
    for key in ["era5"] + keys:
        da = era.expand_dims(member_id=[0]) if key == "era5" else load(key)
        prof[key] = {h: sample(da, p[1], p[2]).values for h, p in paths.items()}
        grid[key] = regrid(da).values
    e_map = grid["era5"][0]
    metr = {k: {r: np.array([region_metrics(m, e_map, r) for m in grid[k]]) for r in REGIONS} for k in keys}
    # perfect-model ceiling: mean pairwise member-member correlation within one model
    ceil_sets = {"NeuralGCM37": regrid(load("NeuralGCM37")).values, "ACE2_37": grid["ACE2_37"],
                 "ACE2_FIXED": grid["ACE2_FIXED"]}
    amip_labs = [lab for lab in (str(x) for x in xr.open_dataset(os.path.join(IN_DIR, "amip_hsf250_trend_1981_2014.nc"))["member_label"].values)
                 if F1.search(lab.split("_")[-1]) and lab not in EXCLUDE]
    for model in sorted({lab.split("_")[0] for lab in amip_labs}):
        idx = [i for i, lab in enumerate(amip_labs) if lab.split("_")[0] == model]
        if len(idx) >= 5:
            ceil_sets["AMIP:" + model] = grid["amip"][idx]
    ceiling = {r: [] for r in ("tropics", "extratropics")}
    print("\nPerfect-model ceiling (mean pairwise member r):")
    for name, maps in ceil_sets.items():
        vals = {r: np.mean([region_metrics(a, b, r)[0] for a, b in itertools.combinations(maps, 2)])
                for r in ceiling}
        for r in ceiling:
            ceiling[r].append(vals[r])
        print(f"  {name:<20} n={len(maps):>2}  tropics {vals['tropics']:+.2f}  extratropics {vals['extratropics']:+.2f}")
    print("\nRegional pattern correlation / amplitude vs ERA5 (member mean +/- sd):")
    print(f"  {'ensemble':<18}{'n':>4}" + "".join(f"{r:>26}" for r in REGIONS))
    for k in keys:
        print(f"  {k:<18}{len(grid[k]):>4}" + "".join(
            f"   r={metr[k][r][:, 0].mean():+.2f}+/-{metr[k][r][:, 0].std():.2f} a={metr[k][r][:, 1].mean():.2f}"
            for r in REGIONS))

    print("\nAlong-path agreement with ERA5 (member mean +/- sd): r, projection amplitude")
    for h in ("NH", "SH"):
        e = prof["era5"][h][0]
        ec = e - e.mean()
        print(f"  {h}")
        for key in keys:
            m = prof[key][h]
            r = [np.corrcoef(x, e)[0, 1] for x in m]
            amp = [np.sum((x - x.mean()) * ec) / np.sum(ec ** 2) for x in m]
            print(f"    {key:<18} n={m.shape[0]:>3}  r={np.mean(r):+.2f}+/-{np.std(r):.2f}  "
                  f"amp={np.mean(amp):+.2f}+/-{np.std(amp):.2f}")

    fig = plt.figure(figsize=(11, 15))
    gs = GridSpec(5, 1, figure=fig, height_ratios=[1.75, 1, 1, 1, 1], hspace=0.6,
                  left=0.08, right=0.98, top=0.97, bottom=0.05)
    proj = ccrs.Robinson(central_longitude=200)
    ax = fig.add_subplot(gs[0], projection=proj)
    core = era.sel(lon=slice(0, 359.99)).coarsen(lat=4, lon=4, boundary="trim").mean()
    cmap = build_diverging_cmap("Blues", "Oranges")
    norm = mpl.colors.BoundaryNorm(PLOT_LEVELS, ncolors=cmap.N, extend="both")
    cf = ax.pcolormesh(core["lon"], core["lat"], core.values, cmap=cmap, norm=norm, shading="nearest",
                       transform=ccrs.PlateCarree(), rasterized=True)
    ax.coastlines(lw=0.6)
    ax.set_global()
    for h, (cen, la, lo, d, tk) in paths.items():
        ax.plot(lo, la, color="k", lw=2.0, transform=ccrs.PlateCarree(), zorder=5)
        ax.plot([c[2] for c in cen], [c[1] for c in cen], "o", ms=5.5, mfc="white", mec="k", mew=1.0,
                transform=ccrs.PlateCarree(), zorder=6)
    # colorbar in its own axes, placed against the map's drawn (aspect-adjusted) box
    ax.set_anchor("S")    # map sits at the bottom of its row so the colorbar fills the gap below
    ax.apply_aspect()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.1 * pos.width, pos.y0 - 0.016, 0.8 * pos.width, 0.009])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", drawedges=True)
    cb.set_ticks(CBAR_TICKS)
    cb.set_label(f"1981-2014 eddy $\\psi$250 trend ($\\mathrm{{10^6\\ m^2\\ s^{{-1}}}}$ / {NY} yr)", fontsize=11)
    cb.ax.tick_params(labelsize=9)
    ax.set_title("ERA5 eddy $\\psi_{250}$ trend (1981-2014)", fontsize=FS_TITLE, weight="bold")
    ax.text(-0.05, 1.04, "a", transform=ax.transAxes, fontsize=FS_LETTER, weight="bold")

    # one continuous profile: southern path reversed (left), equator, northern path (right)
    cen_n, la_n, _, d_n, tk_n = paths["NH"]
    cen_s, la_s, _, d_s, tk_s = paths["SH"]
    x_s, x_n = -d_s, d_n
    ticks = list(-tk_s[1:][::-1]) + [0.0] + list(tk_n[1:])
    short = {"Central Pacific": "C. Pacific", "North Pacific": "N. Pacific", "NW North America": "NW N. America",
             "Subtropical S. Pacific": "Subtrop.\nS. Pacific", "Amundsen Sea": "Amundsen\nSea",
             "South Atlantic": "S. Atlantic", "Labrador": "Labrador"}
    tlabels = ([f"{short[c[0]]}\n({c[3]})" for c in cen_s][::-1] + ["EQ"] +
               [f"{short[c[0]]}\n({c[3]})" for c in cen_n])
    edge_n = d_n[np.argmax(np.abs(la_n) >= 30)]
    edge_s = d_s[np.argmax(np.abs(la_s) >= 30)]
    allv = np.concatenate([prof[k][h].ravel() for k in prof for h in prof[k]])
    lim = float(np.nanpercentile(np.abs(allv), 99.5))
    for row, ((gname, gkeys), letter) in enumerate(zip(GROUPS, "bcde"), start=1):
        ax = fig.add_subplot(gs[row])
        ax.axvspan(-edge_s, edge_n, color="0.88", zorder=0, lw=0)
        for key in gkeys:
            for i in range(prof[key]["NH"].shape[0]):
                kw = dict(color=COLORS[key], lw=1.0, alpha=0.8, zorder=ZORDER.get(key, 5),
                          ls="--" if key == "NeuralGCM-HRD" else "-")
                ax.plot(x_s, prof[key]["SH"][i], label=LABELS[key] if i == 0 else None, **kw)
                ax.plot(x_n, prof[key]["NH"][i], **kw)
        ax.plot(x_s, prof["era5"]["SH"][0], color="k", lw=2.2, zorder=10, label="ERA5")
        ax.plot(x_n, prof["era5"]["NH"][0], color="k", lw=2.2, zorder=10)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        for t in ticks:
            ax.axvline(t, color="0.5", lw=0.7, ls=":")
        ax.set_xticks(ticks)
        ax.set_xticklabels(tlabels, fontsize=FS_TICK - 0.5)
        ax.set_xlim(x_s[-1], x_n[-1])
        ax.set_ylim(-lim, lim * 1.55)
        ax.tick_params(axis="y", labelsize=FS_TICK)
        ax.set_ylabel(f"Eddy $\\psi_{{250}}$ trend\n(10$^6$ m$^2$ s$^{{-1}}$ / {NY} yr)", fontsize=FS_LABEL)
        ax.set_title(gname, fontsize=FS_TITLE, weight="bold")
        ax.grid(alpha=0.3, ls=":", axis="y")
        ax.legend(fontsize=FS_LEG, ncol=5, loc="upper left", frameon=True, facecolor="white",
                  framealpha=0.85, edgecolor="white", handlelength=1.2, columnspacing=0.9)
        ax.text(-0.07, 1.05, letter, transform=ax.transAxes, fontsize=FS_LETTER, weight="bold")

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, "fig6_hsf250_wavepath_profiles_1981_2014")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {stem}.png/.pdf")
    print("""
CAPTION MUST STATE:
  - Eddy (zonal-mean removed) 250 hPa streamfunction trend, OLS of annual means 1981-2014,
    per 34 yr. NH: negative = cyclonic; SH: positive = cyclonic (C/A labels on the x-axis).
  - Profile runs along a smooth cubic-spline path through the ERA5 centres of action (extrema in fixed
    search boxes), southern path reversed on the left, northern path on the right, both from
    the equator below the central Pacific couplet; every dataset sampled on the same path.
    Grey shading = path equatorward of 30 deg.
  - Thin lines = ensemble members; ERA5 black. AMIP/AMIP-piForcing restricted to f1.""")


if __name__ == "__main__":
    main()
