#!/usr/bin/env python
"""
Per-member yearly series of the JJA 250 hPa North Atlantic-Eurasia wave-train index W, 1981-2014.

Purpose
    Panel b of fig6_jja_wave_train.py plots, per member, the wave-train index of the
    1981-2014 JJA v250 TREND map (slope*34, m/s per 34 yr). Trend-significance markers need the
    underlying yearly series. This script builds W(member, year) such that the OLS slope*34 of
    the series reproduces the plotted W, and caches it.

Method
    W(t) = (1/4) sum_k s_k * box_mean_k( interp( v_JJA(t) ) ), where
      v_JJA(t)   yearly JJA mean of monthly v at 250 hPa (mean of months 6, 7, 8; unweighted, as in
                 utils.aimip_utils.seasonal and compute_ace2_fixed_va_trend.py), built from the same
                 raw files and on the same native grid as the trend files in data/plev_trends;
      interp     the regridding of plot_va_jja_pattern_corr.load(): lon to 0-360, sort, one-column
                 periodic padding, xarray linear interp to GLAT=20..80 / GLON=0..358 step 2. For
                 cBottle-1-3 (HEALPix, no 250 hPa level): ln(p) interpolation between 300 and 200
                 hPa, then linear Delaunay interpolation (identical to scipy griddata 'linear') from
                 cell lat/lon with lon tiled three times;
      box_mean   cos(lat)-weighted mean over lat +/-8 and lon +/-12 (wrapped) of CENTRES, taken from
                 fig6_jja_wave_train.box_mean;
      s_k        sign of ERA5's own trend box means, recomputed from v.load("ERA5").
    Every step is linear in v, so slope*34 of W(t) equals the plotted W when the yearly fields
    match those behind the trend files.

Inputs (raw monthly v; member order and labels follow the trend-file producers
process_trends_main_plevs.py and compute_ace2_fixed_va_trend.py)
    ERA5            /project/tas1/AIMIP/data/ERA5/va/ERA5_v_component_of_wind_mon_full_plev8_1940-2024.nc
                    (native 0.25 deg; the trend file is on 0.25 deg, so no coarsening)
    AMIP            /project/tas1/itbaxter/for-tiffany/amip/180x360/va/va_CMIP6_*.nc (member by label)
    AMIP_PIFORCING  /project/tas1/itbaxter/for-tiffany/amip-piForcing/180x360/va/va_CMIP6_*.nc
    NGCM            /project/tas1/climate_2.8_csp_pe/v_component_of_wind/*.nc (sorted, labels 1..37)
    ACE2_37         /project/tas1/ACE2-ERA5/ACE2_37_full/plevs/va/*.nc (label = IC date)
    ACE2_FIXED      /project/tas1/ACE2-ERA5/ACE2_experiments/ACE2_rs2_co2_clima/plevs/va/*.nc
    AIMIP models    /project/tas1/AIMIP/data/<id>/va/Amon/va_Amon_<id>*.nc (sorted, labels 1..n;
                    ACE2-ERA5 uses the *_gr_* files; cBottle-1-3 uses the HEALPix files in gn/, one per variant label
                    (2026-10-09: r1i1p5f1 197810-202501 dropped; 5 members, 49152 cells))
    Plotted W values come from plot_va_jja_pattern_corr.load() on data/plev_trends/*.nc.

Outputs
    data/wavetrain_series/<key>_W_jja_v250_1981_2014.nc   W(member, year) float64, m/s
    data/wavetrain_series/check_slopes.csv                 (with --check)
    data/wavetrain_series/.parts/<key>/<label>.npy         per-member restart cache

Usage (login node is fine; peak RSS well under 2 GB; one member read at a time)
    python compute_wavetrain_w_series.py --key AMIP
    python compute_wavetrain_w_series.py --key ERA5
    python compute_wavetrain_w_series.py --check        # compare slope*34 with plotted W
    add --force to rebuild an existing output.
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import argparse
import datetime
import glob
import os
import subprocess
import sys

import numpy as np
import xarray as xr

HERE = paths.CTB_DIR
sys.path.insert(0, HERE)
import plot_va_jja_pattern_corr as v  # noqa: E402
from utils.variant_files import unique_member_files  # 2026-10-09 dedup guard

try:
    import fig6_jja_wave_train as ws  # noqa: E402
    box_mean, CENTRES, DLAT, DLON = ws.box_mean, ws.CENTRES, ws.DLAT, ws.DLON
    BOXSRC = "fig6_jja_wave_train.box_mean"
except Exception as exc:  # identical copy, used only if the figure module cannot be imported
    print(f"note: could not import fig6_jja_wave_train ({exc}); using local copy of box_mean")
    CENTRES = [(56, -40), (56, 4), (60, 54), (48, 82)]
    DLAT, DLON = 8.0, 12.0
    BOXSRC = "local copy of fig6_jja_wave_train.box_mean"

    def box_mean(m, la, lo):
        lo360 = lo % 360
        sl = (v.GLAT >= la - DLAT) & (v.GLAT <= la + DLAT)
        d = (v.GLON - lo360 + 180) % 360 - 180
        so = np.abs(d) <= DLON
        x = m[np.ix_(sl, so)]
        w = np.broadcast_to(np.cos(np.radians(v.GLAT[sl]))[:, None], x.shape)
        ok = np.isfinite(x)
        return np.sum(w[ok] * x[ok]) / np.sum(w[ok])

Y0, Y1 = 1981, 2014
YEARS = np.arange(Y0, Y1 + 1)
NY = 34
LAT_MIN = 10.0  # band read from disk; covers GLAT 20..80 with interpolation neighbours
OUT_DIR = os.path.join(HERE, "data", "wavetrain_series")
PART_DIR = os.path.join(OUT_DIR, ".parts")

ERA5_FILE = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/va/ERA5_v_component_of_wind_mon_full_plev8_1940-2024.nc")
AMIP_DIR = os.path.join(paths.CMIP6_DIR, "amip/180x360/va")
AMIP_PI_DIR = os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/va")
NGCM_DIR = os.path.join(paths.NGCM_RAW_DIR, "v_component_of_wind")
ACE2_37_DIR = os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/va")
ACE2_FIX_DIR = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/va")
AIMIP_ROOT = paths.AIMIP_RAW_DIR
AIMIP_IDS = ["NeuralGCM", "NeuralGCM-HRD", "ACE2-ERA5", "MD-1p5", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"]
VNAMES = ("va", "V", "v", "v_component_of_wind")


# ── member registry: key -> list of (label, path, member_selector or None) ──────────────────────
def members_for(key):
    if key == "ERA5":
        return [("1", ERA5_FILE, None)]
    if key in ("AMIP", "AMIP_PIFORCING"):
        d = AMIP_DIR if key == "AMIP" else AMIP_PI_DIR
        out = []
        for p in sorted(glob.glob(os.path.join(d, "va_CMIP6_*.nc"))):
            with xr.open_dataset(p, decode_times=False) as ds:
                for m in ds["member_id"].values:
                    out.append((str(m), p, str(m)))
        return out
    if key == "NGCM":
        return [(str(i), p, None) for i, p in enumerate(sorted(glob.glob(os.path.join(NGCM_DIR, "*.nc"))), 1)]
    if key in ("ACE2_37", "ACE2_FIXED"):
        d = ACE2_37_DIR if key == "ACE2_37" else ACE2_FIX_DIR
        out = [(os.path.splitext(os.path.basename(p))[0].split(".")[1], p, None) for p in sorted(glob.glob(os.path.join(d, "*.nc")))]
        return sorted(out, key=lambda t: t[0])
    if key in AIMIP_IDS:
        if key == "cBottle-1-3":
            pat = os.path.join(AIMIP_ROOT, key, "va", "Amon", "gn", f"va_Amon_{key}*.nc")
        elif key == "ACE2-ERA5":
            pat = os.path.join(AIMIP_ROOT, key, "va", "Amon", f"va_Amon_{key}*gr*.nc")
        else:
            pat = os.path.join(AIMIP_ROOT, key, "va", "Amon", f"va_Amon_{key}*.nc")
        files = unique_member_files(sorted(glob.glob(pat)), context=f"{key}/va")  # 2026-10-09 dedup guard
        return [(str(i), p, None) for i, p in enumerate(files, 1)]
    raise KeyError(key)


# ── raw read: yearly JJA means of one member at the needed level(s) ──────────────────────────────
def _levdim(da):
    for n in ("plev", "lev_p", "level", "lev"):
        if n in da.dims:
            return n
    raise ValueError(f"no level dim in {da.dims}")


def _pick_level(da, hpa):
    lev = _levdim(da)
    pv = np.asarray(da[lev].values, dtype=float)
    target = hpa * 100.0 if np.nanmax(pv) > 2000 else float(hpa)
    i = int(np.argmin(np.abs(pv - target)))
    assert abs(pv[i] - target) < 1e-6 * target + 1e-3, f"no {hpa} hPa level in {pv}"
    return da.isel({lev: i}, drop=True)


def yearly_jja(path, sel_member, levels_hpa):
    """Return {hpa: ndarray (34, ...)} plus coords. Reads 3 months per year, one year at a time."""
    ds = xr.open_dataset(path)  # lazy, no dask
    vn = next(n for n in VNAMES if n in ds.data_vars)
    da = ds[vn]
    if sel_member is not None:
        da = da.sel(member_id=sel_member)
    # time handling as process_trends_main_plevs._prepare_monthly_data: sort, drop duplicate stamps
    t = da["time"]
    order = np.argsort(t.values, kind="stable")
    tv = t.values[order]
    _, uniq = np.unique(tv, return_index=True)
    order = order[np.sort(uniq)]
    yrs = np.asarray(t.dt.year.values)[order]
    mons = np.asarray(t.dt.month.values)[order]
    unstructured = "i" in da.dims
    if not unstructured:
        la = "lat" if "lat" in da.dims else "latitude"
        lo = "lon" if "lon" in da.dims else "longitude"
        latv = da[la].values
        lat_idx = np.nonzero(latv >= LAT_MIN)[0]
        da = da.isel({la: slice(lat_idx.min(), lat_idx.max() + 1)})
    lev_da = {h: _pick_level(da, h) for h in levels_hpa}
    out = {h: [] for h in levels_hpa}
    for y in YEARS:
        idx = order[(yrs == y) & np.isin(mons, [6, 7, 8])]
        if idx.size != 3:
            ds.close()
            raise ValueError(f"{os.path.basename(path)} {sel_member}: year {y} has {idx.size} JJA months")
        for h in levels_hpa:
            a = lev_da[h].isel(time=np.sort(idx)).values.astype(np.float64)
            out[h].append(a.mean(axis=0))
    res = {h: np.stack(out[h]) for h in levels_hpa}
    if unstructured:
        coords = dict(kind="healpix", lat=ds["latitude"].values, lon=ds["longitude"].values % 360)
    else:
        d0 = lev_da[levels_hpa[0]].isel(time=0)
        coords = dict(kind="grid", dims=[d for d in d0.dims], lat=d0[la].values, lon=d0[lo].values,
                      la=la, lo=lo)
    ds.close()
    return res, coords


# ── regridding identical to plot_va_jja_pattern_corr.load() ──────────────────────────────────────
_TRI_CACHE = {}


def to_grid(fields, coords, key):
    if key == "cBottle-1-3":
        w = np.log(25000 / 30000) / np.log(20000 / 30000)
        f = (1 - w) * fields[300] + w * fields[200]                       # (34, ncell)
        lat, lon = coords["lat"], coords["lon"]
        lon_ext = np.r_[lon, lon - 360, lon + 360]
        lat_ext = np.r_[lat, lat, lat]
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import Delaunay
        ck = (lat.size, float(lat.sum()), float(lon.sum()))
        if ck not in _TRI_CACHE:
            _TRI_CACHE[ck] = Delaunay(np.c_[lon_ext, lat_ext])
        gx, gy = np.meshgrid(v.GLON, v.GLAT)
        itp = LinearNDInterpolator(_TRI_CACHE[ck], np.tile(f, 3).T)       # values (3*ncell, 34)
        return np.moveaxis(itp(gx, gy), -1, 0)                             # (34, nlat, nlon)
    f = fields[250]
    dims = ["year"] + coords["dims"]
    da = xr.DataArray(f, dims=dims, coords={"year": YEARS, coords["la"]: coords["lat"], coords["lo"]: coords["lon"]})
    da = da.rename({coords["la"]: "lat", coords["lo"]: "lon"})
    da = da.assign_coords(lon=da["lon"] % 360).sortby("lon").sortby("lat")
    da = xr.concat([da.isel(lon=[-1]).assign_coords(lon=da["lon"][-1:] - 360), da,
                    da.isel(lon=[0]).assign_coords(lon=da["lon"][:1] + 360)], dim="lon")
    return da.interp(lat=v.GLAT, lon=v.GLON).transpose("year", "lat", "lon").values


# ── index ────────────────────────────────────────────────────────────────────────────────────────
def era5_signs():
    era = v.load("ERA5")[0][0]
    return [float(np.sign(box_mean(era, la, lo))) for la, lo in CENTRES]


def windex(m, signs):
    return float(np.mean([s * box_mean(m, la, lo) for s, (la, lo) in zip(signs, CENTRES)]))


def slope34(y):
    t = YEARS - YEARS.mean()
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return float(np.sum(t[ok] * (y[ok] - y[ok].mean())) / np.sum(t[ok] ** 2) * NY)


def code_version():
    try:
        return subprocess.check_output(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def out_path(key):
    return os.path.join(OUT_DIR, f"{key}_W_jja_v250_1981_2014.nc")


def build(key, force=False):
    op = out_path(key)
    if os.path.exists(op) and not force:
        print(f"{key}: exists, skip ({op})")
        return
    signs = era5_signs()
    _, plotted = v.load(key)                    # plotted member labels, in plotted order
    reg = {lab: (p, s) for lab, p, s in members_for(key)}
    missing = [lab for lab in plotted if lab not in reg]
    if missing:
        print(f"{key}: plotted members with no raw source: {missing}")
    labs = [lab for lab in plotted if lab in reg]
    levels = (300, 200) if key == "cBottle-1-3" else (250,)
    pdir = os.path.join(PART_DIR, key)
    os.makedirs(pdir, exist_ok=True)
    W = np.full((len(labs), YEARS.size), np.nan)
    srcs = []
    for i, lab in enumerate(labs):
        path, sel = reg[lab]
        srcs.append(path + (f"[member_id={sel}]" if sel else ""))
        part = os.path.join(pdir, lab.replace("/", "_") + ".npy")
        if os.path.exists(part) and not force:
            W[i] = np.load(part)
            continue
        fields, coords = yearly_jja(path, sel, levels)
        maps = to_grid(fields, coords, key)
        assert maps.shape == (YEARS.size, v.GLAT.size, v.GLON.size), maps.shape
        W[i] = [windex(m, signs) for m in maps]
        tmp = part + ".tmp.npy"
        np.save(tmp, W[i])
        os.replace(tmp, part)
        print(f"  {key} {lab}: slope34 {slope34(W[i]):+.3f}", flush=True)
    ds = xr.Dataset(
        {"W": (("member", "year"), W, {"units": "m s-1", "long_name":
               "JJA 250 hPa wave-train index: mean over 4 boxes of sign_k * cos(lat)-weighted box-mean v"})},
        coords={"member": np.arange(len(labs)), "year": YEARS.astype(np.int32),
                "member_label": ("member", np.array(labs, dtype=object))})
    ds.attrs.update({
        "title": f"{key} per-member yearly JJA v250 wave-train index W, {Y0}-{Y1}",
        "source_files": "; ".join(srcs),
        "trend_file_reproduced": os.path.join(v.D, v.FILES[key]),
        "box_centres_lat_lon": str(CENTRES),
        "box_half_width_lat_lon_deg": f"{DLAT}, {DLON}",
        "box_signs": str(signs),
        "signs_from": "sign of ERA5 trend box means (plot_va_jja_pattern_corr.load('ERA5'))",
        "box_mean": BOXSRC,
        "grid": "GLAT 20..80 step 2, GLON 0..358 step 2, as plot_va_jja_pattern_corr.load()",
        "season": "JJA = unweighted mean of months 6,7,8 per year",
        "level": "250 hPa" + (" (ln p interp 300-200 hPa)" if key == "cBottle-1-3" else ""),
        "missing_plotted_members": ",".join(missing),
        "script": os.path.abspath(__file__),
        "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
        "code_version_git": code_version(),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = op + ".tmp"
    ds.to_netcdf(tmp, encoding={"W": {"zlib": True, "complevel": 4, "dtype": "float64"},
                                "member_label": {"dtype": str}})
    os.replace(tmp, op)
    print(f"{key}: wrote {op} ({len(labs)} members)")


def check():
    import csv
    signs = era5_signs()
    w_era = windex(v.load("ERA5")[0][0], signs)
    rows = []
    print(f"signs {signs}; plotted ERA5 W {w_era:+.4f}")
    print(f"{'key':<18}{'built/plotted':>14}{'max rel':>10}{'median rel':>12}{'max |d|/|W_E|':>15}")
    for key in v.ORDER + ["ERA5"]:
        maps, labs = v.load(key)
        wp = {lab: windex(m, signs) for m, lab in zip(maps, labs)}
        ws_ = {}
        if os.path.exists(out_path(key)):
            with xr.open_dataset(out_path(key)) as ds:
                for lab, y in zip(ds["member_label"].values, ds["W"].values):
                    ws_[str(lab)] = slope34(y)
        rel, ab = [], []
        for lab in labs:
            s = ws_.get(lab, np.nan)
            d = abs(s - wp[lab])
            r = d / abs(wp[lab]) if wp[lab] != 0 else np.inf
            rows.append([key, lab, wp[lab], s, d, r])
            if np.isfinite(s):
                rel.append(r)
                ab.append(d / abs(w_era))
        nb = sum(np.isfinite(ws_.get(lab, np.nan)) for lab in labs)
        if rel:
            print(f"{key:<18}{f'{nb}/{len(labs)}':>14}{np.max(rel):>10.2e}{np.median(rel):>12.2e}{np.max(ab):>15.2e}")
        else:
            print(f"{key:<18}{f'{nb}/{len(labs)}':>14}{'-':>10}{'-':>12}{'-':>15}")
        miss = [lab for lab in labs if not np.isfinite(ws_.get(lab, np.nan))]
        if miss:
            print(f"    not built: {miss}")
    op = os.path.join(OUT_DIR, "check_slopes.csv")
    tmp = op + ".tmp"
    with open(tmp, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["key", "member_label", "W_plotted", "W_series_slope34", "abs_diff", "rel_diff"])
        for r in rows:
            wr.writerow([r[0], r[1]] + [f"{x:.8g}" for x in r[2:]])
    os.replace(tmp, op)
    print(f"wrote {op}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", action="append", help="ensemble key (repeatable): " + ", ".join(v.ORDER + ["ERA5"]))
    ap.add_argument("--all", action="store_true", help="build every key in v.ORDER plus ERA5")
    ap.add_argument("--check", action="store_true", help="write check_slopes.csv and print the summary")
    ap.add_argument("--force", action="store_true", help="rebuild outputs and per-member caches")
    a = ap.parse_args()
    keys = (["ERA5"] + v.ORDER) if a.all else (a.key or [])
    for k in keys:
        build(k, force=a.force)
    if a.check:
        check()
