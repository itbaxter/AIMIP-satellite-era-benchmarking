#!/usr/bin/env python
"""
Per-member yearly series of the 250 hPa central Pacific Gill couplet index G, 1981-2014.

Purpose
    Supplies G(member, year) so that trend significance of the Fig. 6b Gill index
    (fig7_matsuno_gill.py, panel b, --raw) can be assessed. The OLS slope * 34 of
    each yearly series reproduces the plotted per-member G, because every step is linear
    and is applied to the same annual-mean fields from which the trend maps were made.

Inputs
    data/monthly_streamfunction/hsf_*_monthly_1981_2014.nc (file per key from
    compute_hsf250_member_trends.SOURCES), read with the Figure 6 loaders
    plot_fig6_streamfunction_reordered._chunk_dataset and ._prepare_annual_hsf
    (250 hPa level, Jan-Dec annual means 1981-2014), one member at a time.
    data/hsf250_member_trends/<key>_hsf250_trend_1981_2014.nc supplies the member list
    (member_label, after the NaN and duplicate drops of compute_hsf250_member_trends.py)
    and, through plot_fig6_wavepath_profiles.load, the plotted trend maps for the check.

Method (mirrors compute_hsf250_member_trends.py + plot_fig6_wavepath_profiles.load +
psi_node_percentiles_box.box_stats + fig7_matsuno_gill.gill_index)
    1. Annual-mean psi250 per member, divided by 1e6 (wp.SCALE), lon -> 0-360, sorted.
    2. Eddy field each year: subtract the zonal mean over all longitudes (skipna), per
       latitude row. The field is restricted to 45S-45N first, which does not change the
       zonal mean of any row and covers both boxes.
    3. Box means with cos(lat) weights over the two boxes below; G = 0.5 * (mean_S - mean_N).
    AMIP and AMIP-piForcing: only members with variant f1 and not in wp.EXCLUDE, exactly
    as wp.load. Members are matched by label to the trend-file member_label.

Box constants (copied from psi_node_percentiles_box.py, which is NOT imported because it
loads every ensemble at import time)
    DLAT = 10, DLON = 25. Centres are ERA5 extrema of the eddy psi250 trend map found with
    plot_fig6_wavepath_profiles.find_centres on wp.load("era5"): first entry of
    wp.NH_CENTRES (Central Pacific, 5-30N, 160-230E, sign -1) for the N cyclone box and
    first entry of wp.SH_CENTRES (Central Pacific, 30-5S, 170-240E, sign +1) for the S box.
    Box = centre +/- DLAT lat, +/- DLON lon; NH box lower edge clipped to >= 3N, SH box
    upper edge clipped to <= 3S (as box_stats). This is the same as pb.nodes.

Output
    data/gill_series/<key>_G_psi250_1981_2014.nc, G(member, year) float64 in 1e6 m2/s,
    raw (not divided by ERA5's G). Written to a .tmp file and renamed. Existing outputs are
    skipped unless --force.
    data/gill_series/check_slopes.csv from --check: slope*34 of each series against the
    plotted raw G.

Usage
    python compute_gill_g_series.py [key ...] [--force]    # build (default: all keys)
    python compute_gill_g_series.py --check                 # compare with plotted G
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import csv
import datetime
import gc
import os
import subprocess
import sys

import numpy as np
import xarray as xr

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)
import plot_fig6_streamfunction_reordered as f6  # noqa: E402
import plot_fig6_wavepath_profiles as wp  # noqa: E402
from compute_hsf250_member_trends import SOURCES  # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "data", "gill_series")
DLAT, DLON = 10.0, 25.0          # copied from psi_node_percentiles_box.py
LAT_PAD = (-45.0, 45.0)          # latitude rows retained before the zonal mean (covers both boxes)
KEYS = ["era5", "amip", "amip_piforcing", "NeuralGCM37", "NeuralGCM", "NeuralGCM-HRD",
        "ACE2-ERA5", "ACE2_37", "ACE2_FIXED", "MD-1p5", "ArchesWeather",
        "ArchesWeatherGen", "cBottle-1-3"]
YEARS = np.arange(f6.START_YEAR, f6.END_YEAR + 1)


def box_bounds(la):
    """Latitude bounds as psi_node_percentiles_box.box_stats."""
    a, b = la - DLAT, la + DLAT
    if la > 0:
        a = max(a, 3.0)
    else:
        b = min(b, -3.0)
    return a, b


def get_boxes():
    """(lat0, lat1, lon0, lon1) for the N and S cyclone boxes, from the ERA5 trend map."""
    era = wp.load("era5").isel(member_id=0)
    nh = wp.find_centres(era, wp.NH_CENTRES)[0]
    sh = wp.find_centres(era, wp.SH_CENTRES)[0]
    boxes = {}
    for name, c in (("N", nh), ("S", sh)):
        la, lo = c[1], c[2]
        a, b = box_bounds(la)
        boxes[name] = (a, b, lo - DLON, lo + DLON)
        assert 0 <= lo - DLON and lo + DLON < 360, "box crosses 0/360; cyclic padding needed"
    return boxes


def box_mean(da, box):
    """cos(lat)-weighted box mean, identical selection to pb.box_stats (mean part)."""
    a, b, lo0, lo1 = box
    sub = da.sel(lat=slice(a, b), lon=slice(lo0, lo1))
    w = np.cos(np.radians(sub["lat"]))
    return sub.weighted(w).mean(["lat", "lon"])


def gill(da, boxes):
    return 0.5 * (box_mean(da, boxes["S"]) - box_mean(da, boxes["N"]))


def to_eddy(annual):
    """Annual (year, lat, lon) from f6 -> eddy field on 0-360, as wp.load does to the trend map."""
    da = annual / wp.SCALE
    da = da.assign_coords(lon=da["lon"] % 360).sortby("lon").sortby("lat")
    da = da.sel(lat=slice(*LAT_PAD)).astype("float64")
    return da - da.mean("lon")


def plotted_labels(key):
    """Member labels wp.load(key) returns, in order."""
    ds = xr.open_dataset(os.path.join(wp.IN_DIR, f"{key}_hsf250_trend_1981_2014.nc"))
    labs = [str(x) for x in ds["member_label"].values]
    ds.close()
    if key in ("amip", "amip_piforcing"):
        labs = [l for l in labs if wp.F1.search(l.split("_")[-1]) and l not in wp.EXCLUDE]
    return labs


def code_version():
    try:
        return subprocess.run(["git", "-C", BASE_DIR, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "no git"
    except Exception:
        return "no git"


def run(key, boxes, force=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    dst = os.path.join(OUT_DIR, f"{key}_G_psi250_{f6.START_YEAR}_{f6.END_YEAR}.nc")
    if os.path.exists(dst) and not force:
        print(f"{key}: exists, skipped ({dst})", flush=True)
        return
    src = os.path.join(f6.DATA_DIR, SOURCES[key])
    labs = plotted_labels(key)
    ds = xr.open_dataset(src)
    mlabs = [str(m) for m in ds["member_id"].values]
    G = np.full((len(labs), YEARS.size), np.nan)
    for j, lab in enumerate(labs):
        if lab not in mlabs:
            print(f"  {key} {lab}: not in monthly file, left NaN", flush=True)
            continue
        i = mlabs.index(lab)   # first occurrence, as the duplicate drop keeps the first
        sub = f6._chunk_dataset(ds.isel(member_id=[i]))
        annual = f6._prepare_annual_hsf(sub).isel(member_id=0)
        eddy = to_eddy(annual).load()
        g = gill(eddy, boxes)
        assert list(g["year"].values) == list(YEARS)
        G[j] = g.values
        print(f"  {key} {lab}: done ({j + 1}/{len(labs)})", flush=True)
        del sub, annual, eddy
        gc.collect()
    ds.close()

    bn, bs = boxes["N"], boxes["S"]
    out = xr.Dataset(
        {"G": (("member", "year"), G, {
            "units": "1e6 m2 s-1",
            "long_name": "Gill couplet index G = 0.5*(boxmean_S - boxmean_N) of annual-mean eddy psi250",
            "note": "raw, not divided by ERA5 G"})},
        coords={"member": np.arange(len(labs)), "year": YEARS,
                "member_label": ("member", np.array(labs, dtype=str))})
    out.attrs = {
        "source_file": src,
        "member_list_file": os.path.join(wp.IN_DIR, f"{key}_hsf250_trend_1981_2014.nc"),
        "box_N_cyclone": f"lat {bn[0]:.2f} to {bn[1]:.2f}, lon {bn[2]:.2f} to {bn[3]:.2f} E",
        "box_S_cyclone": f"lat {bs[0]:.2f} to {bs[1]:.2f}, lon {bs[2]:.2f} to {bs[3]:.2f} E",
        "box_definition": "psi_node_percentiles_box.py constants (DLAT=10, DLON=25, 3 deg equator clip) "
                          "around ERA5 eddy-trend centres from plot_fig6_wavepath_profiles.find_centres",
        "member_selection": "wp.load: f1 and not wp.EXCLUDE for amip/amip_piforcing",
        "script": os.path.abspath(__file__),
        "command": " ".join([sys.executable] + sys.argv),
        "code_version": code_version(),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    tmp = dst + ".tmp"
    out.to_netcdf(tmp, encoding={"G": {"zlib": True, "complevel": 4, "dtype": "float64"}}, engine="netcdf4")
    os.replace(tmp, dst)
    print(f"{key}: {len(labs)} members -> {dst}", flush=True)


def slope34(y):
    t = YEARS.astype(float)
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return np.polyfit(t[ok], y[ok], 1)[0] * f6.N_YEARS


def check(boxes):
    rows, summary = [], []
    g_era = float(gill(wp.load("era5").isel(member_id=0), boxes))
    for key in KEYS:
        da = wp.load(key)
        gp = np.atleast_1d(gill(da, boxes).values)
        plabs = plotted_labels(key)
        f = os.path.join(OUT_DIR, f"{key}_G_psi250_{f6.START_YEAR}_{f6.END_YEAR}.nc")
        if not os.path.exists(f):
            summary.append((key, 0, len(plabs), np.nan, np.nan, np.nan))
            continue
        ds = xr.open_dataset(f)
        slabs = [str(x) for x in ds["member_label"].values]
        rel, nmatch = [], 0
        for j, lab in enumerate(plabs):
            if lab not in slabs:
                rows.append((key, lab, gp[j], np.nan, np.nan, np.nan))
                continue
            s = slope34(ds["G"].values[slabs.index(lab)])
            if np.isfinite(s):
                nmatch += 1
            ad = abs(s - gp[j])
            rd = ad / abs(gp[j]) if gp[j] != 0 else np.nan
            rows.append((key, lab, gp[j], s, ad, rd))
            rel.append((rd, ad))
        ds.close()
        r = np.array(rel)
        summary.append((key, nmatch, len(plabs), np.nanmax(r[:, 0]), np.nanmedian(r[:, 0]),
                        np.nanmax(r[:, 1]) / abs(g_era)))
    dst = os.path.join(OUT_DIR, "check_slopes.csv")
    with open(dst + ".tmp", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "member_label", "G_plotted_raw", "G_series_slope34", "abs_diff", "rel_diff"])
        for row in rows:
            w.writerow([row[0], row[1]] + [f"{v:.6g}" for v in row[2:]])
    os.replace(dst + ".tmp", dst)
    print(f"\nplotted ERA5 G = {g_era:+.4f} (1e6 m2/s per 34 yr)")
    print(f"{'key':<18}{'matched/plotted':>16}{'max rel':>10}{'median rel':>12}{'max abs/|G_ERA5|':>18}")
    for k, nm, npl, mx, md, ma in summary:
        print(f"{k:<18}{f'{nm}/{npl}':>16}{mx:>10.4f}{md:>12.4f}{ma:>18.4f}")
    print(f"wrote {dst}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    boxes = get_boxes()
    print("boxes:", {k: tuple(round(v, 3) for v in b) for k, b in boxes.items()}, flush=True)
    if "--check" in sys.argv:
        check(boxes)
    else:
        for k in (args or KEYS):
            run(k, boxes, force="--force" in sys.argv)
