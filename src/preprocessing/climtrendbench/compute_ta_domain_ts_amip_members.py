#!/usr/bin/env python
"""
Rebuild the AMIP and AMIP-piForcing tropical temperature domain series read by
Figure 2 (fig2_tropical_temperature_profiles.py, run through run_f1.py), with the
member set used by Figures 3-6 (written 2026-10-11).

Why
---
The previous data/plev_trends/domain_timeseries/ta_amip_annual_domain_ts_1981_2014.nc
(process_trends_main_plevs_annual.py, ta_amip key) held only 39 members from 10
models, so Figure 2 did not show the AMIP ensemble used by Figures 3-6.

Member discovery (identical to compute_tropical_q850_t250_timeseries._amip_members,
the Figure 3 producer)
  files   <AMIP_DIR>/ta/ta_CMIP6_*_Amon_<exp>_*.nc, one file per model, passed through
          utils.variant_files.unique_member_files (one file per variant label)
  file    kept only if its time axis covers 1981 and 2014
  member  label = <model>_<ripf> from the member_id string
Screens (same as the other figures)
  - every one of the 34 years 1981-2014 must have 12 monthly time steps
  - the domain series must be finite in every year at 250 and 850 hPa and at every
    level the member provides; a level missing in all years is left NaN (CAMS-CSM1-0
    has no 5 and 1 hPa data).  This drops members whose 1981-2014 data are missing or
    all-NaN, e.g. GISS-E2-1-G AMIP ta
  - members whose domain series is identically zero are dropped
  - plot_fig6_wavepath_profiles.EXCLUDE (CMCC-CM2-HR4_r1i1p1f1 amip, which does not follow the
    prescribed SST in 2013-2014, added 2026-10-11; CESM2-WACCM-FV2_r2i1p1f1 short broken run,
    GISS-E2-1-G_r1i1p1f1 piForcing 1950-1971 only)
All variants are written (with member_is_f1 flags, as in the previous file); run_f1.py
then keeps the f1 members.

Domain computation (identical to the previous producer)
  1. calendar-year mean of the monthly values at each grid point, months equally
     weighted, NaN skipped (process_trends_main_plevs_annual.extract_annual_data)
  2. AMIP: cos(lat)-weighted mean over 20S-20N then mean over longitude, NaN skipped
     (tropical_area_weighted_mean).  AMIP-piForcing: mean over longitude first
     (_zonal_mean_if_lon, as get_period_data_for_amip_key_streamed did for this key),
     then the cos(lat)-weighted mean.
  All 19 pressure levels of the 180x360 archive are kept (Pa).

One member is read at a time (20S-20N, 1981-2014 only); a per-member cache under
domain_timeseries/work_20261011/<exp>/ makes the run restartable.

Usage
  python compute_ta_domain_ts_amip_members.py --exp amip [--max-members 1]
  python compute_ta_domain_ts_amip_members.py --exp amip_piforcing
  python compute_ta_domain_ts_amip_members.py --exp amip --assemble OUTFILE
"""
from __future__ import annotations
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import argparse
import datetime as _dt
import glob
import hashlib
import os
import re
import resource
import sys
import time

import numpy as np
import xarray as xr

BASE = paths.CTB_DIR
sys.path.insert(0, BASE)
from utils.variant_files import unique_member_files  # noqa: E402
from process_trends_main_plevs_annual import (  # noqa: E402
    extract_annual_data, tropical_area_weighted_mean, _zonal_mean_if_lon)
import amip_member_filter as amf  # noqa: E402

AMIP_DIRS = {"amip": (os.path.join(paths.CMIP6_DIR, "amip/180x360"), "amip"),
             "amip_piforcing": (os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360"),
                                "amip-piForcing")}
OUT_DIR = os.path.join(BASE, "data", "plev_trends", "domain_timeseries")
WORK = os.path.join(OUT_DIR, "work_20261011")
Y0, Y1 = 1981, 2014
NY = Y1 - Y0 + 1
VARIANT_RE = re.compile(r"r\d+i\d+p\d+f\d+")
# copied from plot_fig6_wavepath_profiles.EXCLUDE (importing that module pulls in cartopy)
EXCLUDE = {"CESM2-WACCM-FV2_r2i1p1f1": "short broken run; eddy-trend rms 8.6 vs AMIP median 1.7",
           "GISS-E2-1-G_r1i1p1f1": "AMIP-piForcing archive holds only 1950-1971; trend identically 0",
           # 2026-10-11 (user approved): CMCC-CM2-HR4 amip does not follow the prescribed SST in 2013-2014
           "CMCC-CM2-HR4_r1i1p1f1": "AMIP run does not follow the prescribed SST in 2013-2014 (tropical-mean tas anomaly vs 2006-2010 -0.39 K in 2013 and -0.44 K in 2014, other AMIP models +0.03 to +0.26 K); Fig. 2 tropical T250 trend 0.381 vs AMIP median 0.885 K/34yr"}
TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


def log(msg):
    print(f"[{_dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def list_members(exp):
    base, tag = AMIP_DIRS[exp]
    files = sorted(glob.glob(f"{base}/ta/ta_CMIP6_*_Amon_{tag}_*.nc"))
    files = unique_member_files(files, context=f"{exp}/ta")
    out = []
    for f in files:
        model = os.path.basename(f).split("_")[2]
        with xr.open_dataset(f, decode_times=TIME_CODER) as ds:
            if "ta" not in ds.variables:
                log(f"  skip file (no ta): {f}")
                continue
            yrs = np.array([t.year for t in ds["time"].values])
            if yrs.max() < Y1 or yrs.min() > Y0:
                log(f"  skip file (time {yrs.min()}-{yrs.max()} does not cover {Y0}-{Y1}): "
                    f"{os.path.basename(f)}")
                continue
            mids = [str(x) for x in ds["member_id"].values]
        for idx, mid in enumerate(mids):
            vm = VARIANT_RE.search(mid)
            if vm is None:
                raise RuntimeError(f"cannot parse variant from {mid!r} in {f}")
            out.append(dict(label=f"{model}_{vm.group(0)}", model=model, file=f, idx=idx))
    labs = [m["label"] for m in out]
    if len(labs) != len(set(labs)):
        raise RuntimeError("duplicate member labels")
    return out


def process_member(exp, mem, force=False):
    cache = os.path.join(WORK, exp, mem["label"] + ".nc")
    if os.path.exists(cache) and not force:
        return cache, "cached"
    t0 = time.time()
    with xr.open_dataset(mem["file"], decode_times=TIME_CODER) as ds:
        da = ds["ta"].isel(member_id=mem["idx"])
        yrs = np.array([t.year for t in ds["time"].values])
        ti = np.where((yrs >= Y0) & (yrs <= Y1))[0]
        if ti.size == 0 or np.any(np.diff(ti) != 1):
            raise RuntimeError("1981-2014 time steps missing or not contiguous")
        lat = ds["lat"].values
        if not np.all(np.diff(lat) > 0):
            raise RuntimeError("latitude not ascending")
        bi = np.where((lat >= -20.0) & (lat <= 20.0))[0]
        sub = da.isel(time=slice(int(ti[0]), int(ti[-1]) + 1),
                      lat=slice(int(bi[0]), int(bi[-1]) + 1)).load()
    nmon = {y: int((yrs[ti] == y).sum()) for y in range(Y0, Y1 + 1)}
    ann = extract_annual_data(sub)                                   # (time=year, plev, lat, lon)
    ann = ann.reindex(time=np.arange(Y0, Y1 + 1))
    bad_years = [y for y, n in nmon.items() if n != 12]
    if bad_years:
        ann.loc[dict(time=bad_years)] = np.nan
    if exp == "amip_piforcing":
        ts = tropical_area_weighted_mean(_zonal_mean_if_lon(ann))
    else:
        ts = tropical_area_weighted_mean(ann)
    ts = ts.transpose("time", "plev").astype(np.float32)
    out = xr.Dataset({"ta_domain_mean": ts.drop_vars([c for c in ts.coords if c not in ("time", "plev")])})
    out.attrs = dict(label=mem["label"], model=mem["model"], source=f"{mem['file']}[member_id index {mem['idx']}]",
                     years_not_12_months=",".join(map(str, bad_years)), elapsed_s=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + f".tmp{os.getpid()}"
    out.to_netcdf(tmp)
    os.replace(tmp, cache)
    del sub, ann
    return cache, f"{time.time() - t0:.1f}s, maxrss {maxrss_mb():.0f} MB"


def screen(cache):
    with xr.open_dataset(cache) as d:
        v = d["ta_domain_mean"].values
        lab = d.attrs["label"]
    if lab in EXCLUDE:
        return f"EXCLUDE ({EXCLUDE[lab]})"
    if not np.isfinite(v).any():
        return "all-NaN in 1981-2014"
    if np.nanmax(np.abs(v)) == 0:
        return "identically zero"
    fin = np.isfinite(v)                       # (year, plev)
    partial = fin.any(axis=0) & ~fin.all(axis=0)
    if partial.any():
        nb = int((~fin[:, partial].all(axis=1)).sum())
        return f"incomplete: {nb} of {NY} years with NaN at {int(partial.sum())} level(s)"
    with xr.open_dataset(cache) as d:
        plev = d["plev"].values
    for p in (25000.0, 85000.0):
        k = int(np.argmin(np.abs(plev - p)))
        if not fin[:, k].all():
            return f"no data at {p / 100:.0f} hPa"
    if np.nanmin(v) < 150 or np.nanmax(v) > 350:
        return f"implausible range {np.nanmin(v):.1f}-{np.nanmax(v):.1f} K"
    return None


def assemble(exp, caches, out_path):
    dss = [xr.open_dataset(c).load() for c in caches]
    labels = [d.attrs["label"] for d in dss]
    plev = dss[0]["plev"].values
    for d in dss:
        if not np.array_equal(d["plev"].values, plev):
            raise RuntimeError(f"plev mismatch in {d.attrs['label']}")
    data = np.stack([d["ta_domain_mean"].values for d in dss]).astype(np.float32)
    f1 = ["1" if amf.forcing_index(l) == 1 else "0" for l in labels]
    width = max(len(l) for l in labels)
    da = xr.DataArray(data, dims=("member_id", "time", "plev"),
                      coords={"member_id": np.array(labels, dtype=f"<U{width}"),
                              "time": np.arange(Y0, Y1 + 1, dtype=np.int64),
                              "plev": plev.astype(np.float64)},
                      attrs={"long_name": "tropical area-weighted mean", "lat_band": "-20S to 20N",
                             "weighting": "cos(latitude)", "units": "K"})
    ds = xr.Dataset({"ta_domain_mean": da})
    order = ("cos(lat)-weighted 20S-20N mean then longitude mean" if exp == "amip"
             else "longitude mean then cos(lat)-weighted 20S-20N mean")
    with open(os.path.abspath(__file__), "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    ds.attrs = {
        "member_labels": ",".join(labels),
        "member_is_f1": ",".join(f1),
        "title": f"{exp}: annual tropical-mean (20S-20N) air temperature on 19 pressure levels, {Y0}-{Y1}",
        "method": ("calendar-year mean of monthly values (months equally weighted, NaN skipped) at each "
                   f"grid point, then {order}, NaN skipped"),
        "member_screen": ("12 monthly steps in every year 1981-2014; finite in every year at 250 and 850 hPa "
                          "and at every level the member provides (a level absent in all years stays NaN: "
                          "CAMS-CSM1-0 5 and 1 hPa); not identically zero; not in "
                          "plot_fig6_wavepath_profiles.EXCLUDE"),
        "source_files": ";".join(sorted({os.path.basename(d.attrs['source'].split('[')[0]) for d in dss})),
        "script": os.path.abspath(__file__),
        "script_md5": md5,
        "command": " ".join(sys.argv),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "history": ("2026-10-11 rebuilt with the Figures 3-6 member discovery; previous file moved to "
                    "domain_timeseries/archive_2026-10-11/"),
    }
    enc = {"ta_domain_mean": {"dtype": "float32", "_FillValue": np.float32(np.nan)}}
    tmp = out_path + f".tmp{os.getpid()}"
    ds.to_netcdf(tmp, encoding=enc)
    with xr.open_dataset(tmp) as chk:
        back = [str(x) for x in chk["member_id"].values]
        if back != labels:
            raise RuntimeError("member_id labels did not survive the write")
    os.replace(tmp, out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(AMIP_DIRS))
    ap.add_argument("--max-members", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--assemble", default=None, help="write the assembled file to this path")
    a = ap.parse_args()
    mems = list_members(a.exp)
    log(f"{a.exp}: {len(mems)} members in {len({m['model'] for m in mems})} models")
    if a.max_members:
        mems = mems[:a.max_members]
    caches, failed = [], []
    for i, m in enumerate(mems):
        try:
            c, how = process_member(a.exp, m, force=a.force)
            caches.append(c)
            log(f"  [{i + 1}/{len(mems)}] {m['label']}: {how}")
        except Exception as e:
            failed.append(m["label"])
            log(f"  [{i + 1}/{len(mems)}] {m['label']}: FAILED {type(e).__name__}: {e}")
    kept = []
    for c in caches:
        why = screen(c)
        if why:
            log(f"  screen: dropped {os.path.basename(c)[:-3]}: {why}")
        else:
            kept.append(c)
    n_f1 = sum(amf.forcing_index(os.path.basename(c)[:-3]) == 1 for c in kept)
    models_f1 = {os.path.basename(c).split("_")[0] for c in kept
                 if amf.forcing_index(os.path.basename(c)[:-3]) == 1}
    log(f"{a.exp}: kept {len(kept)} members ({n_f1} f1 from {len(models_f1)} models); failed {failed}")
    if a.assemble:
        p = assemble(a.exp, kept, a.assemble)
        log(f"wrote {p}")


if __name__ == "__main__":
    main()
