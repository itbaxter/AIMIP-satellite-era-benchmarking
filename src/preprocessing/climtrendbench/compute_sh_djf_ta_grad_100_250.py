#!/usr/bin/env python
"""
SH DJF upper-level meridional temperature contrast on matched pressure levels (default 100 and
250 hPa; --levels 250 gives the 250 hPa-only index, user request 2026-11-12), for the
Figure 4 jet-shift/temperature-gradient comparison (user request 2026-11-11).

Index: zonal mean, cos(lat)-weighted mean over 40-20S minus that over 80-60S, then the
plain mean of the 100 hPa and 250 hPa values. Every source uses these same two levels,
so ERA5, AMIP and the AIWCMs sample identical levels (most AIMIP submissions output only
100 and 250 hPa inside 100-250 hPa; averaging every level in the band would weight ERA5
and AMIP towards 150-200 hPa). cBottle-1-3 has no 100 or 250 hPa output (its levels are
1000, 850, 700, 500, 300, 200, 50, 10 hPa), so its index uses 200 hPa alone as a proxy
(user choice 2026-11-11); the output file records this in `levels_used`.

The old Figure 4 index (all levels inside 125-255 hPa) is recomputed from the same inputs
and compared with the series the current figure reads, member trend by member trend over
1981-2014, before the new index is written. A source whose recomputed old index does not
reproduce the figure inputs stops the script.

Season year Y = Dec(Y-1)+Jan(Y)+Feb(Y), complete seasons only (as
compute_sh_djf_jet_index.py). Output:
    data/sh_djf_ta_grad_100_250/ta_{source}_djf_sh_grad_100_250_1979_2022.nc
(variable `timeseries`, member_id x season year, labels in attrs member_labels).

    python compute_sh_djf_ta_grad_100_250.py [--sources ...] [--check-only]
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
import compute_sh_djf_jet_index as cj  # noqa: E402
from utils.variant_files import unique_member_files  # noqa: E402

OUT_ROOT = os.path.join(BASE_DIR, "data")
BAND1, BAND2 = (-40, -20), (-80, -60)
LEVELS = (100.0, 250.0)          # default; --levels 250 gives the 250 hPa-only index
OUT_DIR = None                   # set in main from the levels
PROXY_LEVELS = {"cBottle-1-3": (200.0,)}
OLD_LAYER = (125, 255)
YEAR0, YEAR1 = cj.YEAR0, cj.YEAR1
TREND_YEARS = np.arange(1981, 2015)

AIMIP = paths.AIMIP_RAW_DIR
ZM_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "process_AI", "data"))
OLD_TS_DIR = cj.MAIN_TS_DIR

# DJF zonal-mean inputs: (file, variable, label offset to season year)
ZM_SOURCES = {
    "ERA5": (os.path.join(ZM_DIR, "ta_era5_djf.nc"), "t", 1),
    "NGCM": (os.path.join(ZM_DIR, "ta_ngcm.nc"), "temperature", 1),
}
# monthly inputs: (glob, variable, level coord, scale to hPa)
MONTHLY_SOURCES = {
    "amip": (cj.SOURCES["amip"][0]["ta"][0], "ta", "plev", 0.01),
    "amip_piforcing": (cj.SOURCES["amip_piforcing"][0]["ta"][0], "ta", "plev", 0.01),
    "ace2_37": (cj.SOURCES["ace2_37"][0]["ta"][0], "T", "lev_p", 1.0),
    "ace2_fixed": (cj.SOURCES["ace2_fixed"][0]["ta"][0], "T", "lev_p", 1.0),
    "cBottle-1-3": (cj.SOURCES["cBottle-1-3"][0]["ta"][0], "ta", "plev", 0.01),
    "NeuralGCM": (f"{AIMIP}/NeuralGCM/ta/Amon/ta_Amon_NeuralGCM_aimip_r*_gn_*.nc", "ta", "plev", 0.01),
    "NeuralGCM-HRD": (f"{AIMIP}/NeuralGCM-HRD/ta/Amon/ta_Amon_NeuralGCM-HRD_aimip_r*_gn_*.nc", "ta", "plev", 0.01),
    "ACE2-ERA5": (f"{AIMIP}/ACE2-ERA5/ta/Amon/ta_Amon_ACE2-ERA5_aimip_r*_gr_*.nc", "ta", "plev", 0.01),
    "MD-1p5": (f"{AIMIP}/MD-1p5/ta/Amon/ta_Amon_MD-1p5_aimip_r*_gr_*.nc", "ta", "plev", 0.01),
    "ArchesWeather": (f"{AIMIP}/ArchesWeather/ta/Amon/ta_Amon_ArchesWeather_aimip_r*_gn_*.nc", "ta", "plev", 0.01),
    "ArchesWeatherGen": (f"{AIMIP}/ArchesWeatherGen/ta/Amon/ta_Amon_ArchesWeatherGen_aimip_r*_gn_*.nc",
                         "ta", "plev", 0.01),
}
# series the current Figure 4 reads (plot_sh_djf_jet_shift_violin.SOURCES): (path, offset)
FIG4_INPUT = {
    "ERA5": (f"{OLD_TS_DIR}/ta_era5_djf_sh_domain_timeseries_1979_2022.nc", 1),
    "NGCM": (f"{OLD_TS_DIR}/ta_ngcm_djf_sh_domain_timeseries_1979_2023.nc", 1),
    "amip": (cj.out_path("ta", "amip", "djf", "sh"), 0),
    "amip_piforcing": (cj.out_path("ta", "amip_piforcing", "djf", "sh"), 0),
    "ace2_37": (cj.out_path("ta", "ace2_37", "djf", "sh"), 0),
    "ace2_fixed": (cj.out_path("ta", "ace2_fixed", "djf", "sh"), 0),
    "cBottle-1-3": (cj.out_path("ta", "cBottle-1-3", "djf", "sh"), 0),
    **{k: (f"{OLD_TS_DIR}/ta_{k}_djf_sh_aimip_domain_timeseries_1979_2024.nc", 1)
       for k in ("NeuralGCM", "NeuralGCM-HRD", "ACE2-ERA5", "MD-1p5", "ArchesWeather", "ArchesWeatherGen")},
}


def tag(levels):
    return "_".join(f"{x:g}" for x in levels)


def out_path(source):
    return os.path.join(OUT_DIR, f"ta_{source}_djf_sh_grad_{TAG}_{YEAR0}_{YEAR1}.nc")


def _contrast(zm):
    return cj._band(zm, BAND1) - cj._band(zm, BAND2)


def _at_levels(zm, levels):
    """Mean of the band contrast at exactly these levels (error if one is missing)."""
    got = zm["lev"].values
    parts = []
    for lev in levels:
        hit = np.flatnonzero(np.isclose(got, lev, atol=0.01))
        if hit.size != 1:
            raise ValueError(f"level {lev} hPa not in {got.tolist()}")
        parts.append(_contrast(zm.isel(lev=int(hit[0]))))
    return sum(parts) / len(parts)


def _old_layer(zm):
    lev = zm["lev"].values
    sub = zm.isel(lev=np.flatnonzero((lev >= OLD_LAYER[0]) & (lev <= OLD_LAYER[1])))
    return _contrast(sub).mean("lev")


def _season_dict_from_labels(da, offset):
    """{season year: value} from a DJF series with integer labels."""
    return {int(t) + offset: float(v) for t, v in zip(da["time"].values, da.values) if np.isfinite(v)}


def zm_source(source):
    path, vname, offset = ZM_SOURCES[source]
    ds = xr.open_dataset(path, decode_times=False)
    da = ds[vname].rename({"latitude": "lat", "level": "lev"})
    levels = PROXY_LEVELS.get(source, LEVELS)
    if "member_id" not in da.dims:
        da = da.expand_dims(member_id=[0])
    new, old, labels = {}, {}, []
    for j in range(da.sizes["member_id"]):
        m = da.isel(member_id=j).load()
        lab = str(da["member_id"].values[j]) if da.sizes["member_id"] > 1 else "single"
        labels.append(lab)
        new[lab] = _season_dict_from_labels(_at_levels(m, levels), offset)
        old[lab] = _season_dict_from_labels(_old_layer(m), offset)
    return labels, new, old, [path], levels


def _monthly_member(da, lev, scale, levels):
    da = da.assign_coords({lev: da[lev] * scale}).rename({lev: "lev"})
    yrs = da["time"].dt.year
    da = da.isel(time=np.flatnonzero(((yrs >= YEAR0 - 1) & (yrs <= YEAR1)).values))
    if da.sizes["time"] == 0:
        return None, None
    need = sorted(set(levels) | {float(x) for x in da["lev"].values if OLD_LAYER[0] <= x <= OLD_LAYER[1]})
    sel = [int(np.flatnonzero(np.isclose(da["lev"].values, x, atol=0.01))[0]) for x in need]
    block = cj._sel_range(da.isel(lev=sel), "lat", -81, -19)
    zm = block.load().mean("lon")
    return (cj.seasonal_complete(_at_levels(zm, levels), "djf"),
            cj.seasonal_complete(_old_layer(zm), "djf"))


def monthly_source(source):
    pattern, vname, lev, scale = MONTHLY_SOURCES[source]
    files = unique_member_files(sorted(glob.glob(pattern)), context=f"{source}/ta")
    if not files:
        raise FileNotFoundError(pattern)
    levels = PROXY_LEVELS.get(source, LEVELS)
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    new, old, labels = {}, {}, []
    for path in files:
        with xr.open_dataset(path, decode_times=coder) as ds:
            if vname not in ds:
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
                mids, parts = [cj._member_id_from_path(path)], [da]
            for mid, part in zip(mids, parts):
                n, o = _monthly_member(part, lev, scale, levels)
                labels.append(mid)
                new[mid] = n or {}
                old[mid] = o or {}
    return labels, new, old, files, levels


def _trends(per_member):
    out = []
    for lab, d in per_member.items():
        y = [d.get(int(t), np.nan) for t in TREND_YEARS]
        if np.all(np.isfinite(y)):
            out.append(np.polyfit(TREND_YEARS.astype(float), y, 1)[0] * TREND_YEARS.size)
    return np.sort(np.array(out))


def _fig4_trends(source):
    path, offset = FIG4_INPUT[source]
    ds = xr.open_dataset(path, decode_times=False)
    da = ds["timeseries"]
    if da.attrs.get("lev_range_hpa") != "125:255":
        raise ValueError(f"{path}: lev_range_hpa {da.attrs.get('lev_range_hpa')}")
    if "member_id" not in da.dims:
        da = da.expand_dims(member_id=[0])
    per = {}
    for j in range(da.sizes["member_id"]):
        per[j] = _season_dict_from_labels(da.isel(member_id=j), offset)
    return _trends(per), path


def check_old(source, old):
    mine = _trends(old)
    ref, path = _fig4_trends(source)
    if mine.size != ref.size:
        print(f"  {source}: recomputed old index has {mine.size} complete members, Figure 4 input {ref.size}")
        n = min(mine.size, ref.size)
        ok = False
    else:
        n, ok = mine.size, True
    diff = float(np.max(np.abs(mine[:n] - ref[:n]))) if n else np.nan
    ok = ok and diff < 5e-3
    print(f"  {source:<16} old-index check vs {os.path.basename(path)}: n={mine.size}/{ref.size}, "
          f"max |d trend| = {diff:.2e} K/34yr, mean {np.mean(mine):+.3f} vs {np.mean(ref):+.3f}  "
          f"{'OK' if ok else 'MISMATCH'}")
    return ok


def write(source, labels, per_member, files, levels):
    years = np.arange(YEAR0, YEAR1 + 1)
    arr = np.full((len(labels), years.size), np.nan, dtype=np.float32)
    for i, lab in enumerate(labels):
        for y, v in per_member[lab].items():
            if YEAR0 <= y <= YEAR1:
                arr[i, y - YEAR0] = v
    da = xr.DataArray(arr, dims=("member_id", "time"),
                      coords={"member_id": np.arange(1, len(labels) + 1), "time": years},
                      attrs=dict(units="K",
                                 long_name="DJF ta (40-20S) - (80-60S), zonal mean, cos-lat weighted, "
                                           "mean over levels_used",
                                 season_convention="year Y = Dec(Y-1)+Jan(Y)+Feb(Y); complete seasons only",
                                 lat1="-40:-20", lat2="-80:-60", lev_range_hpa="+".join(f"{x:g}" for x in LEVELS),
                                 levels_used="+".join(f"{x:g}" for x in levels),
                                 proxy=("200 hPa only: no 100 or 250 hPa output" if source in PROXY_LEVELS
                                        else "none")))
    ds = da.to_dataset(name="timeseries")
    ds.attrs.update(member_labels=",".join(labels), source=source, input_files=";".join(files),
                    script=os.path.abspath(__file__), command=" ".join([sys.executable] + sys.argv),
                    created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = out_path(source)
    ds.to_netcdf(out + ".tmp", encoding={"timeseries": {"zlib": True, "complevel": 4, "dtype": "float32"}})
    os.replace(out + ".tmp", out)
    tr = _trends(per_member)
    print(f"  wrote {os.path.basename(out)}  levels {levels}  n={tr.size}  "
          f"mean trend {np.mean(tr):+.3f} K/34yr")


def main():
    global LEVELS, OUT_DIR, TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(ZM_SOURCES) + list(MONTHLY_SOURCES))
    ap.add_argument("--check-only", action="store_true", help="run the old-index check, write nothing")
    ap.add_argument("--levels", type=float, nargs="+", default=list(LEVELS),
                    help="pressure levels (hPa) averaged in the index; default 100 250")
    args = ap.parse_args()
    LEVELS = tuple(args.levels)
    TAG = tag(LEVELS)
    OUT_DIR = os.path.join(OUT_ROOT, f"sh_djf_ta_grad_{TAG}")
    bad = []
    for source in args.sources:
        print(f"\n{source}")
        fn = zm_source if source in ZM_SOURCES else monthly_source
        labels, new, old, files, levels = fn(source)
        if not check_old(source, old):
            bad.append(source)
            continue
        if not args.check_only:
            write(source, labels, new, files, levels)
    if bad:
        sys.exit(f"old-index check failed for {bad}; nothing written for them")


if __name__ == "__main__":
    main()
