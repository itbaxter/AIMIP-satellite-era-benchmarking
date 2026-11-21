#!/usr/bin/env python
"""
fig01 jet-shift domain indices (ta and ua; NH and SH; DJF and JJA) from monthly
data, for sources whose precomputed products cannot give a 1981-2014 fit.

Indices (identical to plot_fig1_poleward_jet_shift_scatter._regional_metric):
zonal mean, cos(lat)-weighted mean over lat band 1 minus band 2, then the mean
over the pressure levels inside the layer:
    ta NH: (0-20N)   - (40-60N),  200-350 hPa
    ta SH: (40-20S)  - (80-60S),  125-255 hPa
    ua NH: (40-50N)  - (20-30N),  450-550 hPa
    ua SH: (60-50S)  - (40-30S),  450-550 hPa

Season year: DJF Y = Dec(Y-1)+Jan(Y)+Feb(Y); JJA Y = Jun-Aug(Y). Complete
seasons only. The old main_trends domain_timeseries were built with
aimip_utils.seasonal (resample QS-DEC / QS-JUN), whose DJF label is the
DECEMBER year: old DJF label L == our Y = L+1; JJA labels agree. Checked
against the old ace2_37 series on every run (check_convention).

Why these sources:
  ace2_37, ace2_fixed : main_trends slope files are 40-season (1981-2020) fits;
                        old ace2_fixed series do not reproduce the rebuilt files.
  amip_piforcing      : slope file is a 35-season fit; old series unlabelled.
  amip                : old ta series cover 18 models (partial temp_ta_* inputs);
                        MIROC6 all-NaN in both old series.
  cBottle-1-3         : old series start at label 1981 (no DJF 1981) and predate
                        the v20260323 release.

Output: data/sh_djf_jet_index/{var}_{source}_{season}_{hemi}_jet_index_1979_2022.nc
(variable `timeseries`, member_id x season year), float32, compressed, atomic.
A source/variable is skipped when all four of its outputs exist.

    python compute_sh_djf_jet_index.py [--sources ...] [--variables ta ua]
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import argparse
import glob
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import xarray as xr
from utils.variant_files import unique_member_files, aimip_member_files  # 2026-10-09 dedup guard

BASE_DIR = paths.CTB_DIR
OUT_DIR = os.path.join(BASE_DIR, "data", "sh_djf_jet_index")
MAIN_TS_DIR = ("/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/"
               "scripts/aimip/data/main_trends/domain_timeseries")
YEAR0, YEAR1 = 1979, 2022          # season years retained in output

DOMAINS = {                        # (var, hemi): (band1, band2, layer hPa)
    ("ta", "nh"): ((0, 20), (40, 60), (200, 350)),
    ("ta", "sh"): ((-40, -20), (-80, -60), (125, 255)),
    ("ua", "nh"): ((40, 50), (20, 30), (450, 550)),
    ("ua", "sh"): ((-60, -50), (-40, -30), (450, 550)),
}
SEASON_MONTHS = {"djf": (12, 1, 2), "jja": (6, 7, 8)}

ACE2_FULL = "/project/tas1/ACE2-ERA5/ACE2_37_full/plevs"
ACE2_FIXED = "/project/tas1/ACE2-ERA5/ACE2_experiments/ACE2_rs2_co2_clima/plevs"
PIF = "/project/tas1/itbaxter/for-tiffany/amip-piForcing/180x360"
CBOT = "/project/tas1/AIMIP/data/cBottle-1-3"
AMIP = "/project/tas1/itbaxter/for-tiffany/amip/180x360"
SOURCES = {   # source: ({var: (glob, varname)}, level coord, scale to hPa)
    "ace2_37": (dict(ta=(f"{ACE2_FULL}/ta/*.nc", "T"), ua=(f"{ACE2_FULL}/ua/*.nc", "U")), "lev_p", 1.0),
    "ace2_fixed": (dict(ta=(f"{ACE2_FIXED}/ta/*.nc", "T"), ua=(f"{ACE2_FIXED}/ua/*.nc", "U")), "lev_p", 1.0),
    "amip_piforcing": (dict(ta=(f"{PIF}/ta/*.nc", "ta"), ua=(f"{PIF}/ua/*.nc", "ua")), "plev", 0.01),
    # AMIP from the combined 180x360 monthly files (one file per model, member_id
    # dim). Replaces the old main_trends AMIP series: their ta was built from 18
    # models of partial temp_ta_* files, and MIROC6 was all-NaN in both.
    "amip": (dict(ta=(f"{AMIP}/ta/ta_CMIP6_*_Amon_amip_*.nc", "ta"),
                  ua=(f"{AMIP}/ua/ua_CMIP6_*_Amon_amip_*.nc", "ua")), "plev", 0.01),
    "cBottle-1-3": (dict(ta=(f"{CBOT}/ta/Amon/ta_Amon_cBottle-1-3_aimip_*_gr_197810-202412.nc", "ta"),
                         ua=(f"{CBOT}/ua/Amon/ua_Amon_cBottle-1-3_aimip_*_gr_197810-202412.nc", "ua")), "plev", 0.01),
}


def out_path(var, source, season, hemi):
    return os.path.join(OUT_DIR, f"{var}_{source}_{season}_{hemi}_jet_index_{YEAR0}_{YEAR1}.nc")


def _member_id_from_path(path):
    base = os.path.basename(path)
    m = re.search(r"_(r\d+i\d+p\d+f\d+)_", base) or re.search(r"(\d{4}-\d{2}-\d{2})", base)
    return m.group(1) if m else base


def _sel_range(da, dim, lo, hi):
    v = da[dim].values
    return da.sel({dim: slice(lo, hi)}) if v[0] < v[-1] else da.sel({dim: slice(hi, lo)})


def _band(zm, band):
    b = _sel_range(zm, "lat", *band)
    return b.weighted(np.cos(np.deg2rad(b.lat))).mean("lat")


def monthly_indices(da, var, lev, lev_scale):
    """{hemi: monthly index} from one member's (time, lev, lat, lon) DataArray.

    Never expand_dims or load the full array: a 5 GB lazy file otherwise lands
    in memory (OOM on the login node). Peak ~1-2 GB per member for ta.
    """
    da = da.assign_coords({lev: da[lev] * lev_scale}).rename({lev: "lev"})
    yrs = da["time"].dt.year
    da = da.isel(time=np.flatnonzero(((yrs >= YEAR0 - 1) & (yrs <= YEAR1)).values))
    if da.sizes["time"] == 0:
        return None   # e.g. GISS-E2-1-G amip-piForcing file ends in 1970
    # one read per member: the union lat/lev block of both hemispheres
    doms = [DOMAINS[(var, h)] for h in ("nh", "sh")]
    lev_lo, lev_hi = min(d[2][0] for d in doms), max(d[2][1] for d in doms)
    lat_lo = min(min(d[0][0], d[1][0]) for d in doms) - 1
    lat_hi = max(max(d[0][1], d[1][1]) for d in doms) + 1
    block = _sel_range(_sel_range(da, "lev", lev_lo, lev_hi), "lat", lat_lo, lat_hi)
    zm = block.load().mean("lon")
    out = {}
    for hemi, (b1, b2, layer) in zip(("nh", "sh"), doms):
        sub = _sel_range(zm, "lev", *layer)
        if sub.sizes["lev"] == 0:
            raise ValueError(f"no levels in {layer} hPa")
        out[hemi] = (_band(sub, b1) - _band(sub, b2)).mean("lev")
    return out


def seasonal_complete(monthly, season):
    months = monthly["time"].dt.month.values
    years = monthly["time"].dt.year.values
    keep = np.isin(months, SEASON_MONTHS[season])
    syear = (np.where(months == 12, years + 1, years) if season == "djf" else years)[keep]
    vals = monthly.values[keep]
    return {int(y): float(vals[syear == y].mean()) for y in np.unique(syear)
            if (syear == y).sum() == 3 and np.all(np.isfinite(vals[syear == y]))}


def _git_rev():
    try:
        return subprocess.check_output(["git", "-C", _SRC_DIR, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "no-git"


def write(var, source, season, hemi, per_member, labels, files):
    years = np.arange(YEAR0, YEAR1 + 1)
    arr = np.full((len(labels), years.size), np.nan, dtype=np.float32)
    for i, lab in enumerate(labels):
        for y, v in per_member[lab].items():
            if YEAR0 <= y <= YEAR1:
                arr[i, y - YEAR0] = v
    b1, b2, layer = DOMAINS[(var, hemi)]
    fmt = lambda t: f"{t[0]}:{t[1]}"
    conv = "year Y = Dec(Y-1)+Jan(Y)+Feb(Y)" if season == "djf" else "year Y = Jun-Aug(Y)"
    da = xr.DataArray(arr, dims=("member_id", "time"),
                      coords={"member_id": np.arange(1, len(labels) + 1), "time": years},
                      attrs=dict(units="K" if var == "ta" else "m s-1",
                                 long_name=f"{season.upper()} {var} band1 - band2, zonal mean, cos-lat weighted",
                                 season_convention=conv + "; complete seasons only",
                                 lat1=fmt(b1), lat2=fmt(b2), lev_range_hpa=fmt(layer)))
    ds = da.to_dataset(name="timeseries")
    ds.attrs.update(member_labels=",".join(labels), source=source, input_files=";".join(files),
                    script=os.path.abspath(__file__), code_version=_git_rev(),
                    command=" ".join([sys.executable] + sys.argv),
                    created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = out_path(var, source, season, hemi)
    tmp = out + ".tmp"
    ds.to_netcdf(tmp, encoding={"timeseries": {"zlib": True, "complevel": 4, "dtype": "float32"}})
    os.replace(tmp, out)
    n_ok = sum(all(y in per_member[l] for y in range(1981, 2015)) for l in labels)
    print(f"  wrote {os.path.basename(out)}  ({n_ok}/{len(labels)} members complete 1981-2014)")


def build(source, var):
    globs, lev, scale = SOURCES[source]
    pattern, vname = globs[var]
    files = unique_member_files(sorted(glob.glob(pattern)), context=f"{source}/{var}")  # 2026-10-09 dedup guard
    series = {(s, h): {} for s in SEASON_MONTHS for h in ("nh", "sh")}
    labels = []
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    for path in files:
        with xr.open_dataset(path, decode_times=coder) as ds:
            if vname not in ds:
                # e.g. ua_CMIP6_GISS-E2-1-G_Amon_amip_1850-2015.nc: coordinates only
                print(f"  SKIP {os.path.basename(path)}: no variable {vname!r}")
                continue
            da = ds[vname]
            if "member_id" in da.dims:
                mids = [str(m) for m in da["member_id"].values]
                if any(m == "" for m in mids):
                    print(f"  SKIP {os.path.basename(path)}: empty member_id labels")
                    continue
                parts = [da.isel(member_id=j) for j in range(len(mids))]
            else:
                mids, parts = [_member_id_from_path(path)], [da]
            for mid, part in zip(mids, parts):
                idx = monthly_indices(part, var, lev, scale)
                labels.append(mid)
                for (s, h) in series:
                    series[(s, h)][mid] = {} if idx is None else seasonal_complete(idx[h], s)
    for (s, h), per_member in series.items():
        write(var, source, s, h, per_member, labels, files)


def check_convention(var):
    """ace2_37: our series must equal the old QS-DEC series (DJF label +1)."""
    worst = 0.0
    for s in SEASON_MONTHS:
        for h in ("nh", "sh"):
            old = sorted(glob.glob(os.path.join(MAIN_TS_DIR, f"{var}_ace2_37_{s}_{h}_domain_timeseries_19*.nc")))
            ref = xr.open_dataset(old[0])["timeseries"]
            ref = ref.assign_coords(time=ref["time"] + (1 if s == "djf" else 0))
            new = xr.open_dataset(out_path(var, "ace2_37", s, h))["timeseries"]
            yrs = np.intersect1d(np.arange(1981, 2015), ref["time"].values)
            d = float(np.nanmax(np.abs(new.sel(time=yrs).values - ref.sel(time=yrs).values)))
            print(f"  convention check {var} {s} {h} vs {os.path.basename(old[0])}: max|diff| = {d:.2e}")
            worst = max(worst, d)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--variables", nargs="+", default=["ta", "ua"])
    args = ap.parse_args()
    for source in args.sources:
        for var in args.variables:
            outs = [out_path(var, source, s, h) for s in SEASON_MONTHS for h in ("nh", "sh")]
            if all(os.path.exists(o) for o in outs):
                print(f"{source} {var}: all outputs exist, skipping")
            else:
                print(f"{source} {var}: building")
                build(source, var)
            if source == "ace2_37":
                check_convention(var)


if __name__ == "__main__":
    main()
