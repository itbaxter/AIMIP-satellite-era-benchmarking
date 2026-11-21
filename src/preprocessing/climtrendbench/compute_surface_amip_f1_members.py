#!/usr/bin/env python
"""
Rebuild the AMIP and AMIP-piForcing 2 m temperature (tas) and 2 m specific humidity (huss)
surface products read by manuscript Figure 1 (version_01/fig1_land_temperature_trends.py),
SI Figure S1 (version_01/figS1_tas_trend_maps.py) and SI Figure S2
(ClimTrendBench/main/figS2_huss_trend_maps.py), with labelled CMIP6 f1 members
(written 2026-10-11; follows compute_ta_domain_ts_amip_members.py, the Figure 2 fix).

Why
---
The previous files in aimip/data/surface_trends/ (process_trends_surface.py) store member_id as
bare integers 1..N (_normalize_member_ids), apply no forcing-variant filter, count
MPI-ESM1-2-LR twice (the 121x240 tree holds a top-level copy and an Amon/ copy), and carry the
wrong label r1i1p1f1 for the single-member CNRM-CM6-1, CNRM-CM6-1-HR, CNRM-ESM2-1 (true f2) and
UKESM1-0-LL (true f4) files.  The tas trend files named 1981_2020 hold all-NaN slopes for every
member whose data end before the last year of the outer-joined ensemble.

Sources (the trees the old producer read; same grids)
  tas  amip            /project/tas1/itbaxter/for-tiffany/amip/121x240/tas/{Amon/,}*.nc
  huss amip            /project/tas1/itbaxter/for-tiffany/amip/192x288/huss/*.nc
  tas, huss piForcing  /project/tas1/itbaxter/for-tiffany/amip-piForcing/180x360/<var>/*.nc
Member label = <model>_<ripf> from the member_id string; for a single-member file whose global
variant_label attribute differs from member_id the attribute is used (logged).  One file per
variant label: utils.variant_files.unique_member_files on the file list, then a label-level
de-duplication (Amon/ copy kept, top-level duplicate dropped; logged).

Computation (the old producer's own functions, imported from aimip/process_trends_surface.py)
  monthly data from 1979 (_prepare_monthly_data), calendar-year means with months equally weighted
  (extract_annual_data); a year with fewer than 12 monthly steps is set to NaN.
  timeseries 1979-2014: global, land, ocean cos(lat)-weighted means (_compute_timeseries; data are
  bilinearly regridded to the ACE2 forcing grid and masked with land/ocean fraction >= 0.75,
  _build_land_ocean_masks).
  trend_clim 1981-2014: grid-point OLS on the annual means against the year (linregress: slope per
  year, intercept, r, p, stderr) and the 1981-2014 mean (climatology).

Screens
  - 12 monthly steps in every year 1981-2014
  - annual field not all-NaN, not identically zero, same set of finite cells in every year
    1981-2014, global/land/ocean series finite in every year 1981-2014
  - physical range of the median land mean with exact zeros masked: tas 250-305 K, huss 2-20 g/kg
  - exclusions: AMIP CESM2-WACCM-FV2_r2i1p1f1 (short broken run) and CMCC-CM2-HR4_r1i1p1f1
    (does not follow the prescribed SST in 2013-2014; added 2026-10-11);
    AMIP-piForcing GISS-E2-1-G_r1i1p1f1 (archive covers only 1950-1971)
  - CMIP6 forcing index f1 only (amip_member_filter.forcing_index)
Every member is cached (all variants) under aimip/data/surface_trends/work_20261011/<var>_<exp>/;
the assembled files hold the members that pass every screen, i.e. f1 members only, with string
member_id labels, a model coordinate, and attrs member_labels / member_is_f1 (as in the Figure 2
files).

Usage
  python compute_surface_amip_f1_members.py --var tas --exp amip [--max-members 1]
  python compute_surface_amip_f1_members.py --var tas --exp amip --assemble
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
from collections import OrderedDict

import numpy as np
import xarray as xr

BASE = paths.CTB_DIR
AIMIP_DIR = os.path.abspath(os.path.join(BASE, "..", "..", "aimip"))
sys.path.insert(0, BASE)
from utils.variant_files import unique_member_files  # noqa: E402
import amip_member_filter as amf  # noqa: E402
sys.path.insert(1, AIMIP_DIR)
# The old products came from aimip/process_trends_surface.py; ClimTrendBench/main holds a later
# copy of the same name, so the aimip file is loaded explicitly by path.
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("pts_aimip", os.path.join(AIMIP_DIR, "process_trends_surface.py"))
pts = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(pts)

FT = paths.CMIP6_DIR
SOURCES = {
    ("tas", "amip"): [f"{FT}/amip/121x240/tas/Amon/*.nc", f"{FT}/amip/121x240/tas/*.nc"],
    ("huss", "amip"): [f"{FT}/amip/192x288/huss/Amon/*.nc", f"{FT}/amip/192x288/huss/*.nc"],
    ("tas", "amip_piforcing"): [f"{FT}/amip-piForcing/180x360/tas/*.nc"],
    ("huss", "amip_piforcing"): [f"{FT}/amip-piForcing/180x360/huss/*.nc"],
}
OUT_TAG = {"amip": "amip", "amip_piforcing": "amip_piForcing"}
OUT_DIR = os.path.join(AIMIP_DIR, "data", "surface_trends")
WORK = os.path.join(OUT_DIR, "work_20261011")
TS0, TS1 = 1979, 2014
Y0, Y1 = 1981, 2014
NY = Y1 - Y0 + 1
VARIANT_RE = re.compile(r"r\d+i\d+p\d+f\d+")
EXCLUDE = {
    "amip": {"CESM2-WACCM-FV2_r2i1p1f1": "short broken run (eddy-trend rms 8.6 vs AMIP median 1.7)",
             # 2026-10-11 (user approved), as plot_fig6_wavepath_profiles.EXCLUDE
             "CMCC-CM2-HR4_r1i1p1f1": "AMIP run does not follow the prescribed SST in 2013-2014 (tropical-mean tas anomaly vs 2006-2010 -0.39 K in 2013 and -0.44 K in 2014, other AMIP models +0.03 to +0.26 K); Fig. 2 tropical T250 trend 0.381 vs AMIP median 0.885 K/34yr"},
    "amip_piforcing": {"GISS-E2-1-G_r1i1p1f1": "AMIP-piForcing archive covers only 1950-1971"},
}
GATE = {"tas": (250.0, 305.0, 1.0, "K"), "huss": (2.0, 20.0, 1e3, "g/kg")}
ALIASES = {"tas": ["tas", "t2m", "TMP2m"], "huss": ["huss", "q", "Q2m"]}
TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)
_MASKS = {}


def log(msg):
    print(f"[{_dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def masks():
    if not _MASKS:
        lm, om = pts._build_land_ocean_masks(None, None)
        _MASKS["land"], _MASKS["ocean"] = lm.load(), om.load()
    return _MASKS["land"], _MASKS["ocean"]


def list_members(var, exp):
    files = []
    for p in SOURCES[(var, exp)]:
        files += sorted(glob.glob(p))
    files = list(dict.fromkeys(files))
    files = unique_member_files(files, context=f"{exp}/{var}", log=log)
    out, seen = [], OrderedDict()
    for f in files:
        model = os.path.basename(f).split("_")[2]
        with xr.open_dataset(f, decode_times=TIME_CODER) as ds:
            vname = pts.detect_var_name(ds, ALIASES[var])
            if vname is None:
                log(f"  skip file (no {var}): {f}")
                continue
            yrs = np.array([t.year for t in ds["time"].values])
            mids = [str(x) for x in ds["member_id"].values]
            attr_vl = ds.attrs.get("variant_label")
        cover = f"{yrs.min()}-{yrs.max()}"
        for idx, mid in enumerate(mids):
            vm = VARIANT_RE.search(mid)
            if vm is None:
                raise RuntimeError(f"cannot parse variant from {mid!r} in {f}")
            ripf = vm.group(0)
            note = ""
            if len(mids) == 1 and attr_vl and VARIANT_RE.fullmatch(str(attr_vl)) and attr_vl != ripf:
                note = f"member_id says {ripf}, global variant_label says {attr_vl}; label corrected"
                ripf = str(attr_vl)
            label = f"{model}_{ripf}"
            mem = dict(label=label, model=model, file=f, idx=idx, var=vname, cover=cover, note=note)
            if label in seen:
                prev = seen[label]
                same_size = os.path.getsize(prev["file"]) == os.path.getsize(f)
                log(f"  duplicate variant {label}: kept {prev['file']}, dropped {f} "
                    f"(same file size: {same_size})")
                continue
            seen[label] = mem
            out.append(mem)
            if note:
                log(f"  {os.path.basename(f)}: {note}")
    return out


def cache_path(var, exp, label):
    return os.path.join(WORK, f"{var}_{exp}", label + ".nc")


def process_member(var, exp, mem, force=False):
    cache = cache_path(var, exp, mem["label"])
    if os.path.exists(cache) and not force:
        return cache, "cached"
    t0 = time.time()
    with xr.open_dataset(mem["file"], decode_times=TIME_CODER) as ds:
        yrs = np.array([t.year for t in ds["time"].values])
        ti = np.where((yrs >= TS0) & (yrs <= TS1))[0]
        if ti.size == 0:
            raise RuntimeError(f"no time steps in {TS0}-{TS1}")
        da = ds[mem["var"]].isel(member_id=mem["idx"], time=slice(int(ti[0]), int(ti[-1]) + 1))
        da = da.reset_coords(drop=True).load()
    nmon = {y: int((yrs[ti] == y).sum()) for y in range(TS0, TS1 + 1)}
    da = pts._prepare_monthly_data(da, yrstart=TS0)
    ann = pts.extract_annual_data(da)
    ann = ann.reindex(time=np.arange(TS0, TS1 + 1))
    short = [y for y, n in nmon.items() if n != 12]
    if short:
        ann.loc[dict(time=short)] = np.nan
    land_mask, ocean_mask = masks()
    ts = pts._compute_timeseries(ann, land_mask, ocean_mask)
    tr_in = pts._slice_time_years(ann, Y0, Y1)
    trend = pts.linregress(tr_in, tr_in["time"].values, dim="time")
    clim = tr_in.mean("time")
    nfin = np.isfinite(tr_in.values).reshape(NY, -1).sum(axis=1)
    nzero = (tr_in.values == 0).reshape(NY, -1).sum(axis=1)
    out = xr.Dataset({
        "global_mean": ts["global"].astype(np.float64),
        "land_mean": ts["land"].astype(np.float64),
        "ocean_mean": ts["ocean"].astype(np.float64),
        "slope": trend["slope"], "intercept": trend["intercept"], "r": trend["r"],
        "p": trend["p"], "stderr": trend["stderr"], "climatology": clim.astype(np.float32),
        "n_finite_cells": xr.DataArray(nfin, dims=("trend_year",), coords={"trend_year": np.arange(Y0, Y1 + 1)}),
        "n_zero_cells": xr.DataArray(nzero, dims=("trend_year",), coords={"trend_year": np.arange(Y0, Y1 + 1)}),
    })
    for v in ("slope", "intercept", "r", "p", "stderr"):
        out[v].attrs = dict(trend[v].attrs)
    out.attrs = dict(label=mem["label"], model=mem["model"], variable=var, experiment=exp,
                     source=f"{mem['file']}[member_id index {mem['idx']}]", file_coverage=mem["cover"],
                     label_note=mem["note"], years_not_12_months=",".join(map(str, short)),
                     n_cells=int(tr_in.isel(time=0).size), elapsed_s=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + f".tmp{os.getpid()}"
    out.to_netcdf(tmp)
    os.replace(tmp, cache)
    del da, ann, tr_in
    return cache, f"{time.time() - t0:.1f}s, maxrss {maxrss_mb():.0f} MB"


def screen(var, exp, cache):
    with xr.open_dataset(cache) as d:
        lab = d.attrs["label"]
        short = [int(y) for y in d.attrs["years_not_12_months"].split(",") if y]
        nfin = d["n_finite_cells"].values
        nzero = d["n_zero_cells"].values
        ncell = int(d.attrs["n_cells"])
        sub = d[["global_mean", "land_mean", "ocean_mean"]].sel(time=slice(Y0, Y1)).load()
    if lab in EXCLUDE[exp]:
        return f"EXCLUDE ({EXCLUDE[exp][lab]})"
    bad = [y for y in short if Y0 <= y <= Y1]
    if bad:
        return f"incomplete: {len(bad)} of {NY} years without 12 monthly steps ({bad[0]}-{bad[-1]})"
    if nfin.max() == 0:
        return "all-NaN in 1981-2014"
    if np.all(nzero == nfin):
        return "identically zero"
    if np.any(nzero == ncell):
        return "a year with an all-zero field"
    if nfin.min() != nfin.max():
        return f"incomplete: finite cells vary across years ({nfin.min()}-{nfin.max()} of {ncell})"
    for v in ("global_mean", "land_mean", "ocean_mean"):
        if not np.isfinite(sub[v].values).all():
            return f"{v} not finite in every year 1981-2014"
    lo, hi, fac, unit = GATE[var]
    lm = sub["land_mean"].values
    lm = lm[lm != 0]
    med = float(np.median(lm)) * fac
    if not (lo <= med <= hi):
        return f"median land mean {med:.2f} {unit} outside {lo}-{hi}"
    if amf.forcing_index(lab) != 1:
        return f"not f1 ({lab.split('_')[-1]})"
    return None


def assemble(var, exp, caches):
    dss = [xr.open_dataset(c).load() for c in caches]
    labels = [d.attrs["label"] for d in dss]
    models = [d.attrs["model"] for d in dss]
    lat, lon = dss[0]["lat"].values, dss[0]["lon"].values
    for d in dss:
        if not (np.array_equal(d["lat"].values, lat) and np.array_equal(d["lon"].values, lon)):
            raise RuntimeError(f"grid mismatch in {d.attrs['label']}")
    width = max(len(l) for l in labels)
    mid = np.array(labels, dtype=f"<U{width}")
    coords = {"member_id": mid, "model": ("member_id", np.array(models, dtype=f"<U{max(map(len, models))}"))}
    with open(os.path.abspath(__file__), "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    common = {
        "member_labels": ",".join(labels),
        "member_is_f1": ",".join("1" for _ in labels),
        "member_screen": ("CMIP6 forcing index f1; 12 monthly steps in every year 1981-2014; annual field not "
                          "all-NaN, not identically zero, same finite cells in every year 1981-2014; global, land "
                          "and ocean means finite 1981-2014; median land mean within "
                          f"{GATE[var][0]}-{GATE[var][1]} {GATE[var][3]}; excluded: "
                          + "; ".join(f"{k} ({v})" for k, v in EXCLUDE[exp].items())),
        "source_files": ";".join(sorted({d.attrs["source"].split("[")[0] for d in dss})),
        "label_corrections": "; ".join(f"{d.attrs['label']}: {d.attrs['label_note']}" for d in dss
                                       if d.attrs.get("label_note")) or "none",
        "script": os.path.abspath(__file__), "script_md5": md5, "command": " ".join(sys.argv),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "history": ("2026-10-11 rebuilt with labelled f1 members for Figure 1, S1 and S2; replaces the "
                    "integer-indexed process_trends_surface.py products for those figures only"),
    }
    tag = OUT_TAG[exp]
    # timeseries
    ts = xr.Dataset(coords={**coords, "time": np.arange(TS0, TS1 + 1, dtype=np.int64)})
    for v in ("global_mean", "land_mean", "ocean_mean"):
        ts[v] = (("member_id", "time"), np.stack([d[v].values for d in dss]))
        ts[v].attrs = {"units": "K" if var == "tas" else "kg kg-1",
                       "long_name": f"cos(lat)-weighted {v.split('_')[0]} mean of annual {var}"}
    ts.attrs = dict(common, title=f"{exp} annual {var} global/land/ocean means {TS0}-{TS1}",
                    method=("calendar-year means of monthly values (months equally weighted), regridded "
                            "bilinearly to the ACE2 forcing grid, land/ocean fraction >= 0.75 masks, "
                            "cos(lat) weights (process_trends_surface._compute_timeseries)"))
    # trend_clim
    tr = xr.Dataset(coords={**coords, "lat": lat, "lon": lon})
    for v in ("slope", "intercept", "r", "p", "stderr", "climatology"):
        tr[v] = (("member_id", "lat", "lon"), np.stack([d[v].values for d in dss]))
        tr[v].attrs = dict(dss[0][v].attrs)
    tr["slope"].attrs["units"] = ("K" if var == "tas" else "kg kg-1") + " per year"
    tr.attrs = dict(common, title=f"{exp} annual {var} grid-point trends and climatology {Y0}-{Y1}",
                    method=("OLS of calendar-year means on the year at each grid point "
                            "(process_trends_surface.linregress), climatology = 1981-2014 mean"))
    paths = []
    for ds, name in ((ts, f"{var}_{tag}_f1_annual_timeseries_{TS0}_{TS1}.nc"),
                     (tr, f"{var}_{tag}_f1_annual_trend_clim_{Y0}_{Y1}.nc")):
        path = os.path.join(OUT_DIR, name)
        if os.path.exists(path):
            raise RuntimeError(f"refusing to overwrite {path}")
        tmp = path + f".tmp{os.getpid()}"
        ds.to_netcdf(tmp)
        with xr.open_dataset(tmp) as chk:
            if [str(x) for x in chk["member_id"].values] != labels:
                raise RuntimeError("member_id labels did not survive the write")
        os.replace(tmp, path)
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", required=True, choices=["tas", "huss"])
    ap.add_argument("--exp", required=True, choices=["amip", "amip_piforcing"])
    ap.add_argument("--max-members", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    mems = list_members(a.var, a.exp)
    log(f"{a.var}/{a.exp}: {len(mems)} members in {len({m['model'] for m in mems})} models")
    if a.list_only:
        for m in mems:
            print(m["label"], m["cover"], os.path.basename(m["file"]))
        return
    if a.max_members:
        mems = mems[:a.max_members]
    caches, failed = [], []
    for i, m in enumerate(mems):
        try:
            c, how = process_member(a.var, a.exp, m, force=a.force)
            caches.append(c)
            log(f"  [{i + 1}/{len(mems)}] {m['label']}: {how}")
        except Exception as e:
            failed.append(m["label"])
            log(f"  [{i + 1}/{len(mems)}] {m['label']}: FAILED {type(e).__name__}: {e}")
    kept = []
    for c in caches:
        why = screen(a.var, a.exp, c)
        lab = os.path.basename(c)[:-3]
        if why:
            log(f"  screen: dropped {lab}: {why}")
        else:
            kept.append(c)
    models = sorted({os.path.basename(c).split("_")[0] for c in kept})
    log(f"{a.var}/{a.exp}: kept {len(kept)} f1 members from {len(models)} models; failed {failed}")
    for mdl in models:
        n = sum(os.path.basename(c).split("_")[0] == mdl for c in kept)
        log(f"    {mdl}: {n}")
    if a.assemble:
        for p in assemble(a.var, a.exp, kept):
            log(f"wrote {p}")


if __name__ == "__main__":
    main()
