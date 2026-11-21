#!/usr/bin/env python
"""
Reviewer analysis R1c (pre-PI review 2026-11-02): SH DJF upper-level temperature contrast at single pressure levels.

The Fig. 4d index averages the model levels inside 125-255 hPa, which are 125-250 hPa (6 levels) for ERA5,
NeuralGCM-37 and the 37-level ACE2-ERA5 runs, 150/200/250 hPa for CMIP6 AMIP, AMIP-piForcing and ACE2-1-ERA5,
250 hPa only for NeuralGCM, NeuralGCM-HRD, MD-1p5 and ArchesWeather(Gen)-V2, and 200 hPa only for cBottle-1-3.
This script builds the same contrast, cos(lat)-weighted zonal-mean T over 40-20S minus 80-60S, at one level per
file (250, 200 and 300 hPa where present), from the same inputs and readers as compute_glob_strat_ta_index.py
(Fig. 4e), whose build_files is reused by patching its per-member reducer and writer.
Check: for the 250-only sources the 250 hPa series must reproduce the Fig. 4d series (printed by the R1 script).
Season year Y = Dec(Y-1)+Jan(Y)+Feb(Y); complete seasons only.
Output: data/sh_gradient_single_lev/ta{lev}grad_{source}_djf_sh_1979_2022.nc (variable timeseries, member_id x
season year, attrs member_labels). Read-only on all inputs.

    python compute_sh_gradient_single_level.py [--sources ...] [--levels 250 200 300]
2026-11-05: --levels added (default unchanged) for the 100 hPa contrast of the 100-250 hPa Fig. 4 variant.
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import argparse
import glob
import os
import sys
from datetime import datetime, timezone

import numpy as np
import xarray as xr

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)
import compute_glob_strat_ta_index as gs  # noqa: E402
from utils.variant_files import unique_member_files, aimip_member_files  # noqa: E402

LEVELS = (250, 200, 300)
OUT_DIR = os.path.join(BASE_DIR, "data", "sh_gradient_single_lev")


def out_path(key, lev):
    return os.path.join(OUT_DIR, f"ta{lev}grad_{gs.FILE_KEY.get(key, key)}_djf_sh_{gs.YEAR0}_{gs.YEAR1}.nc")


def contrast(zm):
    lat = gs._lat_name(zm)
    zm = zm.sortby(lat)
    band = lambda a, b: gs.glob_mean(zm.sel({lat: slice(a, b)}))  # noqa: E731
    return band(-40, -20) - band(-80, -60)


def write(key, lev, per_member, labels, files, note=""):
    years = np.arange(gs.YEAR0, gs.YEAR1 + 1)
    arr = np.full((len(labels), years.size), np.nan, dtype=np.float32)
    for i, lab in enumerate(labels):
        for y, v in per_member[lab].items():
            if gs.YEAR0 <= y <= gs.YEAR1:
                arr[i, y - gs.YEAR0] = v
    da = xr.DataArray(arr, dims=("member_id", "time"),
                      coords={"member_id": np.arange(1, len(labels) + 1), "time": years},
                      attrs=dict(units="K", long_name=f"DJF zonal-mean ta (40-20S) minus (80-60S) at {lev} hPa, "
                                 "cos-lat weighted band means", lev_hpa=str(lev), note=note,
                                 season_convention="year Y = Dec(Y-1)+Jan(Y)+Feb(Y); complete seasons only"))
    ds = da.to_dataset(name="timeseries")
    ds.attrs.update(member_labels=",".join(labels), source=key, input_files=";".join(files),
                    script=os.path.abspath(__file__), command=" ".join([sys.executable] + sys.argv),
                    created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = out_path(key, lev)
    ds.to_netcdf(out + ".tmp", encoding={"timeseries": {"zlib": True, "complevel": 4, "dtype": "float32"}})
    os.replace(out + ".tmp", out)
    n_ok = sum(all(y in per_member[l] for y in range(1981, 2015)) for l in labels)
    print(f"  wrote {os.path.basename(out)}  ({n_ok}/{len(labels)} members complete 1981-2014)", flush=True)


def member_series(da, levname, scale):
    da = da.assign_coords({levname: np.round(da[levname].values * scale, 3)})
    yrs = da["time"].dt.year
    da = da.isel(time=np.flatnonzero(((yrs >= gs.YEAR0 - 1) & (yrs <= gs.YEAR1)).values))
    if da.sizes["time"] == 0:
        return None
    out = {}
    for lev in LEVELS:
        if lev not in da[levname].values:
            continue
        sl = da.sel({levname: lev})
        lon = [d for d in sl.dims if d in ("lon", "longitude")]
        out[lev] = gs.jet.seasonal_complete(contrast(sl.load().mean(lon[0])), "djf")
    return out


def build_zonal(key):
    fname, vname, _ = gs.ZONAL[key]
    path = os.path.join(gs.ZM_DIR, fname)
    da = xr.open_dataset(path)[vname]
    off = gs._offset_from_panel_d(key, da)
    da = da.assign_coords(time=da["time"].astype(int) + off)
    if "member_id" not in da.dims:
        da = da.expand_dims(member_id=[0])
        labels = ["single"]
    else:
        labels = [str(m) for m in da["member_id"].values]
    for lev in LEVELS:
        if lev not in da["level"].values:
            continue
        g = contrast(da.sel(level=lev))
        per = {lab: {int(y): float(v) for y, v in zip(g["time"].values, g.isel(member_id=i).values)
                     if np.isfinite(v)} for i, lab in enumerate(labels)}
        write(key, lev, per, labels, [path], note=f"time label offset {off} to season year")


def main():
    global LEVELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(gs.ZONAL) + list(gs.MONTHLY) + list(gs.AIMIP))
    ap.add_argument("--levels", nargs="+", type=int, default=list(LEVELS))
    args = ap.parse_args()
    LEVELS = tuple(args.levels)
    gs.LEVELS, gs._member_series, gs.write = LEVELS, member_series, write
    for key in args.sources:
        print(f"{key}: building", flush=True)
        if key in gs.ZONAL:
            build_zonal(key)
        elif key in gs.MONTHLY:
            pat, vname, levname, scale = gs.MONTHLY[key]
            gs.build_files(key, unique_member_files(sorted(glob.glob(pat)), context=f"{key}/ta"), vname, levname, scale)
        else:
            sid, grid = gs.AIMIP[key]
            gs.build_files(key, aimip_member_files(sid, "ta", grid=grid), "ta", "plev", 0.01)


if __name__ == "__main__":
    main()
