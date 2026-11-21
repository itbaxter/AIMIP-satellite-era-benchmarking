#!/usr/bin/env python
"""
DJF global-mean temperature at the AIMIP stratospheric levels (100 and 50 hPa),
one series per ensemble member, for the Fig. 4 stratospheric panel.

Global mean = zonal mean, then cos(lat)-weighted mean over all latitudes, on
each source's own grid. Only the AIMIP output levels are used (Henn et al. 2026
protocol: 1000, 850, 700, 500, 250, 100, 50 hPa); for sources with more levels
(ERA5, NeuralGCM-37, ACE2-ERA5 37-level runs, CMIP6 AMIP) only 100 and 50 hPa
are read. cBottle-1-3 has no 100 hPa output (levels 1000, 850, 700, 500, 300,
200, 50, 10 hPa), so it has a 50 hPa series only. DLESyM has only 850 hPa and
is not in Fig. 4.

Season year Y = Dec(Y-1)+Jan(Y)+Feb(Y); complete seasons only (monthly
sources). ERA5 and NeuralGCM-37 come as DJF zonal means
(process_AI/data/ta_era5_djf.nc, ta_ngcm.nc); their label offset to season
year is not assumed: each is found by reproducing the Fig. 4 panel d series
(SH 125-255 hPa (40-20S)-(80-60S)) in main_trends/domain_timeseries, and the
script stops if neither offset 0 nor 1 reproduces it.

Output: data/glob_strat_ta/ta{100,50}_{source}_djf_glob_1979_2022.nc
(variable `timeseries`, member_id x season year, attrs member_labels), the
format read by plot_sh_djf_jet_shift_violin.load_trends, so run_f1 can filter
AMIP members to f1.

    python compute_glob_strat_ta_index.py [--sources ...] [--force]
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
import sys
from datetime import datetime, timezone

import numpy as np
import xarray as xr

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)
import compute_sh_djf_jet_index as jet  # noqa: E402
from utils.variant_files import unique_member_files, aimip_member_files  # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "data", "glob_strat_ta")
YEAR0, YEAR1 = 1979, 2022
LEVELS = (100, 50)                  # hPa, AIMIP stratospheric output levels
ZM_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "process_AI", "data"))
TS_DIR = jet.MAIN_TS_DIR

# key (as in plot_sh_djf_jet_shift_violin.SOURCES) -> how to read it
MONTHLY = {
    "AMIP":           (f"{jet.AMIP}/ta/ta_CMIP6_*_Amon_amip_*.nc", "ta", "plev", 0.01),
    "AMIP_PIFORCING": (f"{jet.PIF}/ta/*.nc", "ta", "plev", 0.01),
    "ACE2_37":        (f"{jet.ACE2_FULL}/ta/*.nc", "T", "lev_p", 1.0),
    "ACE2_FIXED":     (f"{jet.ACE2_FIXED}/ta/*.nc", "T", "lev_p", 1.0),
}
AIMIP = {  # key -> (source_id, grid)
    "NeuralGCM": ("NeuralGCM", None), "NeuralGCM-HRD": ("NeuralGCM-HRD", None),
    "ACE2-ERA5": ("ACE2-ERA5", "gr"), "MD-1p5": ("MD-1p5", None),
    "ArchesWeather": ("ArchesWeather", None), "ArchesWeatherGen": ("ArchesWeatherGen", None),
    "cBottle-1-3": ("cBottle-1-3", "gr"),
}
ZONAL = {  # key -> (file, variable, panel d domain series used to fix the label offset)
    "ERA5": ("ta_era5_djf.nc", "t", "ta_era5_djf_sh_domain_timeseries_1979_2022.nc"),
    "NGCM": ("ta_ngcm.nc", "temperature", "ta_ngcm_djf_sh_domain_timeseries_1979_2023.nc"),
}
FILE_KEY = {"AMIP": "amip", "AMIP_PIFORCING": "amip_piforcing", "ACE2_37": "ace2_37",
            "ACE2_FIXED": "ace2_fixed", "NGCM": "ngcm", "ERA5": "era5"}


def out_path(key, lev):
    return os.path.join(OUT_DIR, f"ta{lev}_{FILE_KEY.get(key, key)}_djf_glob_{YEAR0}_{YEAR1}.nc")


def _lat_name(da):
    return "lat" if "lat" in da.dims else "latitude"


def glob_mean(zm):
    lat = _lat_name(zm)
    return zm.weighted(np.cos(np.deg2rad(zm[lat]))).mean(lat)


def write(key, lev, per_member, labels, files, note=""):
    years = np.arange(YEAR0, YEAR1 + 1)
    arr = np.full((len(labels), years.size), np.nan, dtype=np.float32)
    for i, lab in enumerate(labels):
        for y, v in per_member[lab].items():
            if YEAR0 <= y <= YEAR1:
                arr[i, y - YEAR0] = v
    da = xr.DataArray(arr, dims=("member_id", "time"),
                      coords={"member_id": np.arange(1, len(labels) + 1), "time": years},
                      attrs=dict(units="K", long_name=f"DJF global-mean ta at {lev} hPa, cos-lat weighted",
                                 season_convention="year Y = Dec(Y-1)+Jan(Y)+Feb(Y); complete seasons only",
                                 lev_hpa=str(lev), note=note))
    ds = da.to_dataset(name="timeseries")
    ds.attrs.update(member_labels=",".join(labels), source=key, input_files=";".join(files),
                    script=os.path.abspath(__file__), code_version=jet._git_rev(),
                    command=" ".join([sys.executable] + sys.argv),
                    created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = out_path(key, lev)
    ds.to_netcdf(out + ".tmp", encoding={"timeseries": {"zlib": True, "complevel": 4, "dtype": "float32"}})
    os.replace(out + ".tmp", out)
    n_ok = sum(all(y in per_member[l] for y in range(1981, 2015)) for l in labels)
    print(f"  wrote {os.path.basename(out)}  ({n_ok}/{len(labels)} members complete 1981-2014)")


def _member_series(da, levname, scale):
    """{lev: {season year: value}} for one member's (time, lev, lat, lon) array; reads 2 levels only."""
    da = da.assign_coords({levname: np.round(da[levname].values * scale, 3)})
    yrs = da["time"].dt.year
    da = da.isel(time=np.flatnonzero(((yrs >= YEAR0 - 1) & (yrs <= YEAR1)).values))
    if da.sizes["time"] == 0:
        return None
    out = {}
    for lev in LEVELS:
        if lev not in da[levname].values:
            continue
        sl = da.sel({levname: lev})
        lon = [d for d in sl.dims if d in ("lon", "longitude")]
        m = glob_mean(sl.load().mean(lon[0]))
        out[lev] = jet.seasonal_complete(m, "djf")
    return out


def build_files(key, files, vname, levname, scale):
    series = {lev: {} for lev in LEVELS}
    labels = {lev: [] for lev in LEVELS}
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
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
                mids, parts = [jet._member_id_from_path(path)], [da]
            for mid, part in zip(mids, parts):
                s = _member_series(part, levname, scale)
                for lev in LEVELS:
                    if s is None or lev in s:
                        labels[lev].append(mid)
                        series[lev][mid] = {} if s is None else s[lev]
    for lev in LEVELS:
        if labels[lev]:
            write(key, lev, series[lev], labels[lev], files)
        else:
            print(f"  {key}: no {lev} hPa level, no output")


def _offset_from_panel_d(key, da):
    """Label offset (0 or 1) that reproduces the Fig. 4 panel d series from this DJF zonal-mean file."""
    ref_ds = xr.open_dataset(os.path.join(TS_DIR, ZONAL[key][2]))
    ref = ref_ds["timeseries"]
    ref = ref.assign_coords(time=ref["time"].astype(int) + 1)       # QS-DEC label -> season year
    lev = "level"
    lat = _lat_name(da)
    da = da.sortby(lat)
    sub = da.sel({lev: [l for l in da[lev].values if 125 <= l <= 255]})
    band = lambda a, b: glob_mean(sub.sel({lat: slice(a, b)}))  # noqa: E731
    idx = (band(-40, -20) - band(-80, -60)).mean(lev)
    if "member_id" not in idx.dims:
        idx = idx.expand_dims(member_id=[0])
        ref = ref if "member_id" in ref.dims else ref.expand_dims(member_id=[0])
    best = {}
    for off in (0, 1):
        t = idx.assign_coords(time=idx["time"].astype(int) + off)
        yrs = np.intersect1d(np.arange(1981, 2015), t["time"].values)
        best[off] = float(np.nanmax(np.abs(t.sel(time=yrs).values - ref.sel(time=yrs).values)))
    print(f"  {key}: max|diff| vs {ZONAL[key][2]}: offset 0 {best[0]:.2e}, offset 1 {best[1]:.2e}")
    off = min(best, key=best.get)
    if best[off] > 1e-3:
        raise RuntimeError(f"{key}: neither offset reproduces the panel d series")
    return off


def build_zonal(key):
    fname, vname, _ = ZONAL[key]
    path = os.path.join(ZM_DIR, fname)
    da = xr.open_dataset(path)[vname]
    off = _offset_from_panel_d(key, da)
    da = da.assign_coords(time=da["time"].astype(int) + off)
    if "member_id" not in da.dims:
        da = da.expand_dims(member_id=[0])
        labels = ["single"]
    else:
        labels = [str(m) for m in da["member_id"].values]
    for lev in LEVELS:
        g = glob_mean(da.sel(level=lev))
        per = {lab: {int(y): float(v) for y, v in zip(g["time"].values, g.isel(member_id=i).values)
                     if np.isfinite(v)} for i, lab in enumerate(labels)}
        write(key, lev, per, labels, [path], note=f"time label offset {off} to season year, "
              "fixed by reproducing the Fig. 4 panel d series")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(ZONAL) + list(MONTHLY) + list(AIMIP))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for key in args.sources:
        outs = [out_path(key, l) for l in LEVELS if not (key == "cBottle-1-3" and l == 100)]
        if not args.force and all(os.path.exists(o) for o in outs):
            print(f"{key}: outputs exist, skipping")
            continue
        print(f"{key}: building")
        if key in ZONAL:
            build_zonal(key)
        elif key in MONTHLY:
            pat, vname, levname, scale = MONTHLY[key]
            build_files(key, unique_member_files(sorted(glob.glob(pat)), context=f"{key}/ta"), vname, levname, scale)
        else:
            sid, grid = AIMIP[key]
            build_files(key, aimip_member_files(sid, "ta", grid=grid), "ta", "plev", 0.01)


if __name__ == "__main__":
    main()
