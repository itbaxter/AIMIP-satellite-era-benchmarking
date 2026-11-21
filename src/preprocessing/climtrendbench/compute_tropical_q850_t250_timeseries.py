#!/usr/bin/env python
"""
Annual, per-member, tropical-mean (20S-20N) q850 and T250 time series for the
AIMIP benchmarking figure.

For every dataset and member this script

  1. reads monthly 850 hPa specific humidity and 250 hPa temperature on the
     native grid, restricted to the 20S-20N band at read time (one level, one
     member at a time, so the login-node RSS stays well under 2 GB);
  2. forms calendar-year annual means at each grid point from 12 complete
     months only (month-length weighted, using the dataset's own calendar);
  3. averages the annual-mean field over the band with cos(lat) weights
     (equal weights on the equal-area HEALPix grid of cBottle-1-3 gn):
        q850_all     topography mask (ERA5 1981-2014 mean sp >= 875 hPa)
        q850_ocean   topography mask and ERA5 land fraction < 0.5
        q850_land    topography mask and ERA5 land fraction >= 0.5
        q850_nomask  no mask, NaN skipped (validation against trend products)
        t250         no mask, NaN skipped
  4. writes one restartable cache per member, then one NetCDF per dataset,
     float32, zlib, atomically (temp file then os.replace).

The topography and land masks are built once on a 1x1 degree grid (cell
centres -89.5..89.5, 0.5..359.5) as exact box means of the 0.25 degree ERA5
fields, then mapped to each native grid point by nearest 1-degree cell
(the cell that contains the point).

Usage
  python compute_tropical_q850_t250_timeseries.py --datasets era5,amip
  python compute_tropical_q850_t250_timeseries.py --datasets all
  python compute_tropical_q850_t250_timeseries.py --validate
Options
  --force          recompute member caches and outputs
  --max-members N  only the first N members (testing)
  --assemble-only  rebuild dataset files from existing member caches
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
import subprocess
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import cftime
import numpy as np
import xarray as xr
from utils.variant_files import unique_member_files  # 2026-10-09 dedup guard

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
SCRIPT = Path(__file__).resolve()
MAIN = Path(paths.CTB_DIR)
OUT_DIR = MAIN / "data" / "tropical_q850_t250"
WORK = OUT_DIR / "work"
TREND_DIR = Path(os.path.join(paths.AIMIP_DIR, "data/main_trends"))
PLEV_TREND_DIR = MAIN / "data" / "plev_trends"

ERA5_SP = os.path.join(paths.PROJECT_DIR, "itbaxter/MAPP_HumidityTrends/data/ERA5/era5_ps_2mtd.nc")
ERA5_LSM = os.path.join(paths.PROJECT2_DIR, "abacus/data1/tas/archive/Reanalysis/ERA5/lsm/lsm.nc")
ERA5_P2 = os.path.join(paths.PROJECT2_DIR, "abacus/data1/tas/archive/Reanalysis/ERA5")
ERA5_Q_MON = ERA5_P2 + "/q/monthlymean_of_6hourly/era5_q_{y}_{m:02d}.mon.nc"
ERA5_Q_6H = ERA5_P2 + "/q/era5_q_{y}_{m:02d}.6hrly.nc"
ERA5_T_MON = ERA5_P2 + "/t/monthlymean_of_6hourly/era5_t_{y}_{m:02d}.mon.nc"

AMIP_DIR = os.path.join(paths.CMIP6_DIR, "amip/180x360")
AMIPPI_DIR = os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360")
NGCM37_DIR = paths.NGCM_RAW_DIR
ACE2_37_DIR = os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs")
ACE2_FIX_DIR = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs")
AIMIP_ROOT = paths.AIMIP_RAW_DIR

Y0, Y1 = 1979, 2024          # output year span (each dataset covers what it has)
LAT_S, LAT_N = -20.0, 20.0
Q_HPA, T_HPA = 850.0, 250.0
TOPO_HPA = 875.0             # exclude points with ERA5 1981-2014 mean sp below this
LAND_THRESH = 0.5
TREND_Y0, TREND_Y1 = 1981, 2014

# AIMIP models: key -> (directory, source_id in filename, grid tag, notes)
AIMIP_MODELS = OrderedDict([
    ("NeuralGCM",        ("NeuralGCM",           "NeuralGCM",        "gn")),
    ("NeuralGCM-HRD",    ("NeuralGCM-HRD",       "NeuralGCM-HRD",    "gn")),
    # ACE2-ERA5 gn is on native model layers, so gr (13 plevs) is used.  The
    # ACE2-1-ERA5 directory holds byte-identical copies and a truncated
    # ta r5 gn file; it is not read.
    ("ACE2-ERA5",        ("ACE2-ERA5",           "ACE2-ERA5",        "gr")),
    ("MD-1p5",           ("MD-1p5",              "MD-1p5",           "gr")),
    ("ArchesWeather",    ("ArchesWeather-V2",    "ArchesWeather",    "gn")),
    ("ArchesWeatherGen", ("ArchesWeatherGen-V2", "ArchesWeatherGen", "gn")),
    # cBottle gn is HEALPix nside 64 (equal area); read natively.
    ("cBottle-1-3",      ("cBottle-1-3",         "cBottle-1-3",      "gn")),
])

ALL_KEYS = ["era5", "amip", "amip_piforcing", "NeuralGCM37", "ACE2_37",
            "ACE2_FIXED"] + list(AIMIP_MODELS)

VARIANT_RE = re.compile(r"r\d+i\d+p\d+f\d+")
VALID_RANGE = {"q": (-1e-4, 0.1), "t": (100.0, 400.0)}   # kg/kg and K, native units


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def log(msg):
    print(f"[{_dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def atomic_to_netcdf(ds: xr.Dataset, path: Path, encoding=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        ds.to_netcdf(tmp, encoding=encoding, format="NETCDF4")
        with xr.open_dataset(tmp) as chk:   # reopen to confirm a readable file
            _ = list(chk.data_vars)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def git_version():
    try:
        h = subprocess.run(["git", "-C", str(SCRIPT.parent), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(SCRIPT.parent), "status", "--porcelain",
                                str(SCRIPT)], capture_output=True, text=True,
                               timeout=20).stdout.strip()
        return f"{h}{' (script modified/untracked vs HEAD)' if dirty else ''}"
    except Exception:
        return "unknown"


def script_md5():
    return hashlib.md5(SCRIPT.read_bytes()).hexdigest()


def days_in_month(y, m, cal):
    cal = (cal or "standard").lower()
    if cal in ("360_day",):
        return 30.0
    if cal in ("noleap", "365_day"):
        return float([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1])
    if cal in ("all_leap", "366_day"):
        return float([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1])
    d0 = cftime.datetime(y, m, 1, calendar=cal)
    d1 = cftime.datetime(y + (m == 12), m % 12 + 1, 1, calendar=cal)
    return float((d1 - d0).days)


def decode_time(ds, name="time"):
    """Return (years, months, calendar) using cftime, never pandas coercion."""
    t = ds[name]
    units = t.attrs.get("units") or t.encoding.get("units")
    cal = t.attrs.get("calendar") or t.encoding.get("calendar") or "standard"
    vals = cftime.num2date(np.asarray(t.values), units, calendar=cal,
                           only_use_cftime_datetimes=True)
    return (np.array([v.year for v in vals]), np.array([v.month for v in vals]), cal)


def nearest_level(levels, target_hpa):
    lev = np.asarray(levels, dtype=float)
    lev_hpa = lev / 100.0 if lev.max() > 2000 else lev
    k = int(np.argmin(np.abs(lev_hpa - target_hpa)))
    if abs(lev_hpa[k] - target_hpa) > 0.5:
        raise ValueError(f"level {target_hpa} hPa not found in {lev_hpa}")
    return k


def level_weights(levels, target_hpa):
    """[(k, w)] for the exact level, or linear-in-ln(p) interpolation between
    the two bracketing levels when the target level is absent."""
    lev = np.asarray(levels, dtype=float)
    lev_hpa = lev / 100.0 if lev.max() > 2000 else lev
    try:
        return [(nearest_level(levels, target_hpa), 1.0)], "exact"
    except ValueError:
        pass
    above = np.where(lev_hpa < target_hpa)[0]
    below = np.where(lev_hpa > target_hpa)[0]
    ka = above[np.argmax(lev_hpa[above])]
    kb = below[np.argmin(lev_hpa[below])]
    wa = np.log(target_hpa / lev_hpa[kb]) / np.log(lev_hpa[ka] / lev_hpa[kb])
    note = (f"{target_hpa:g} hPa absent; linear in ln(p) between {lev_hpa[kb]:g} and "
            f"{lev_hpa[ka]:g} hPa (weight {wa:.4f} on {lev_hpa[ka]:g})")
    return [(int(kb), 1.0 - wa), (int(ka), wa)], note


def band_index(lat):
    lat = np.asarray(lat, dtype=float)
    return np.where((lat >= LAT_S - 1e-6) & (lat <= LAT_N + 1e-6))[0]


# ---------------------------------------------------------------------------
# Masks on 1x1 degree, mapped by nearest cell
# ---------------------------------------------------------------------------
def _box1deg(a):
    """Exact 1-degree box mean of a 0.25 degree field with lat ascending
    -90..90 (721) and lon 0..359.75 (1440); trapezoid weights on box edges."""
    a = np.asarray(a, dtype=np.float64)
    r = (0.5 * (a[0:720:4] + a[4:721:4]) + a[1:720:4] + a[2:720:4] + a[3:720:4]) / 4.0
    rr = np.roll(r, -4, axis=1)
    return (0.5 * (r[:, 0::4] + rr[:, 0::4]) + r[:, 1::4] + r[:, 2::4] + r[:, 3::4]) / 4.0


def build_masks(force=False):
    path = WORK / "masks_1deg.nc"
    if path.exists() and not force:
        with xr.open_dataset(path) as ds:
            return ds.load()
    log("building 1-degree topography and land masks from ERA5")
    import dask
    with dask.config.set(scheduler="threads", num_workers=4):
        ds = xr.open_dataset(ERA5_SP, chunks={"valid_time": 92})
        sp = ds["sp"].sel(valid_time=slice("1981-01-01", "2014-12-31"))
        if sp.sizes["valid_time"] != 408:
            raise RuntimeError(f"expected 408 months of ERA5 sp, got {sp.sizes['valid_time']}")
        spm = sp.mean("valid_time").compute()
    spm = spm.sortby("latitude")
    if not (spm.latitude.size == 721 and spm.longitude.size == 1440
            and float(spm.longitude[0]) == 0.0):
        raise RuntimeError("unexpected ERA5 sp grid")
    lsm = xr.open_dataset(ERA5_LSM)["lsm"].isel(time=0).sortby("latitude")
    ps1 = _box1deg(spm.values) / 100.0
    lf1 = _box1deg(lsm.values)
    lat1 = np.arange(-89.5, 90.0, 1.0)
    lon1 = np.arange(0.5, 360.0, 1.0)
    out = xr.Dataset(
        {
            "ps_clim": (("lat", "lon"), ps1.astype(np.float32),
                        {"units": "hPa", "long_name": "ERA5 1981-2014 mean surface pressure, 1-degree box mean"}),
            "land_frac": (("lat", "lon"), lf1.astype(np.float32),
                          {"units": "1", "long_name": "ERA5 land-sea mask (lsm), 1-degree box mean"}),
            "topo_ok": (("lat", "lon"), (ps1 >= TOPO_HPA).astype(np.int8),
                        {"long_name": f"1 where ERA5 1981-2014 mean sp >= {TOPO_HPA} hPa (kept)"}),
            "land": (("lat", "lon"), (lf1 >= LAND_THRESH).astype(np.int8),
                     {"long_name": f"1 where ERA5 land fraction >= {LAND_THRESH}"}),
        },
        coords={"lat": lat1, "lon": lon1},
        attrs={"source_sp": ERA5_SP, "source_lsm": ERA5_LSM, "script": str(SCRIPT),
               "created": _dt.datetime.now().isoformat(timespec="seconds")},
    )
    atomic_to_netcdf(out, path, encoding={v: {"zlib": True} for v in out.data_vars})
    return out


def mask_stats(masks):
    lat = masks.lat.values
    b = band_index(lat)
    w = np.cos(np.deg2rad(lat[b]))[:, None] * np.ones((1, masks.lon.size))
    topo_ok = masks.topo_ok.values[b].astype(bool)
    land = masks.land.values[b].astype(bool)
    lf = masks.land_frac.values[b]
    ps = masks.ps_clim.values[b]
    W = w.sum()
    return {
        "topo_removed_pct": 100 * w[~topo_ok].sum() / W,
        "land_pct_landmask": 100 * w[land].sum() / W,
        "land_frac_mean_pct": 100 * (w * lf).sum() / W,
        "land_pct_after_topo": 100 * w[land & topo_ok].sum() / w[topo_ok].sum(),
        "below850_pct": 100 * w[ps < 850].sum() / W,
    }


class Grid:
    """Band points of one native grid, with weights and mapped masks."""

    def __init__(self, lat_pts, lon_pts, masks, equal_area=False, desc=""):
        self.lat = np.asarray(lat_pts, dtype=float)
        self.lon = np.asarray(lon_pts, dtype=float)
        self.w = (np.ones_like(self.lat) if equal_area
                  else np.cos(np.deg2rad(self.lat)))
        i = np.clip(np.floor(self.lat + 90.0).astype(int), 0, 179)
        j = np.floor(np.mod(self.lon, 360.0)).astype(int) % 360
        self.topo_ok = masks.topo_ok.values[i, j].astype(bool)
        self.land = masks.land.values[i, j].astype(bool)
        self.below850 = masks.ps_clim.values[i, j] < 850.0
        self.desc = desc
        W = self.w.sum()
        self.topo_removed_pct = 100 * self.w[~self.topo_ok].sum() / W
        self.land_pct = 100 * self.w[self.land].sum() / W

    @classmethod
    def regular(cls, lat1d, lon1d, masks, desc=""):
        la, lo = np.meshgrid(np.asarray(lat1d, float), np.asarray(lon1d, float), indexing="ij")
        return cls(la.ravel(), lo.ravel(), masks, desc=desc)


# ---------------------------------------------------------------------------
# Reduction of a monthly stream to annual band means
# ---------------------------------------------------------------------------
def _annual_point_mean(block, days):
    """block (12, npts), days (12,) -> month-length-weighted mean, NaN skipped."""
    f = np.isfinite(block)
    wd = days[:, None] * f
    s = (np.where(f, block, 0.0).astype(np.float64) * days[:, None]).sum(0)
    sw = wd.sum(0)
    out = np.full(block.shape[1], np.nan)
    ok = sw > 0
    out[ok] = s[ok] / sw[ok]
    return out


def _wmean(a, w, sel=None):
    ok = np.isfinite(a) if sel is None else (sel & np.isfinite(a))
    if not ok.any():
        return np.nan
    return float((a[ok] * w[ok]).sum() / w[ok].sum())


def reduce_stream(stream, grid: Grid, kind: str):
    """stream yields (year, month, field(npts) float, complete(bool), calendar).
    Returns dict year -> dict of band means, plus NaN diagnostics."""
    pending = {}
    out = {}
    W = grid.w.sum()
    stats = dict(n_months=0, nan_w=0.0, nan_w_topo_ok=0.0, nan_w_below850=0.0,
                 w_topo_ok=0.0, w_below850=0.0, all_nan_months=0, incomplete_months=0,
                 invalid_w=0.0, invalid_w_below850=0.0)
    # physical-range screen: undeclared fill values (e.g. CMOR -1e30 blended
    # into neighbouring cells by an earlier regridding) are set to NaN and
    # counted separately from declared NaN
    lo, hi = VALID_RANGE[kind]
    for (y, m, x, complete, cal) in stream:
        if y < Y0 or y > Y1:
            continue
        inval = None
        if x is not None:
            x = np.array(x, dtype=np.float32).ravel()
            if x.size != grid.w.size:
                raise RuntimeError(f"field size {x.size} != grid {grid.w.size}")
            with np.errstate(invalid="ignore"):
                inval = np.isfinite(x) & ((x < lo) | (x > hi))
            if inval.any():
                x[inval] = np.nan
            if not np.isfinite(x).any():
                stats["all_nan_months"] += 1
                complete = False
        if not complete or x is None:
            stats["incomplete_months"] += 1
            pending.setdefault(y, {})[m] = None
            continue
        ym = pending.setdefault(y, {})
        if m in ym:
            raise RuntimeError(f"duplicate month {y}-{m:02d}")
        ym[m] = (x, days_in_month(y, m, cal), inval)
        # drop stale partial years to bound memory
        for yy in [k for k in pending if k < y - 1]:
            del pending[yy]
        if len(ym) == 12:
            if any(ym[mm] is None for mm in range(1, 13)):
                del pending[y]
                continue
            blk = np.stack([ym[mm][0] for mm in range(1, 13)])
            days = np.array([ym[mm][1] for mm in range(1, 13)])
            inv_list = [ym[mm][2] for mm in range(1, 13)]
            del pending[y]
            invm = np.stack([ym_inv for ym_inv in inv_list])
            nanm = ~np.isfinite(blk) & ~invm
            stats["n_months"] += 12
            stats["invalid_w"] += float((invm * grid.w).sum() / W)
            if grid.below850.any():
                stats["invalid_w_below850"] += float((invm[:, grid.below850] * grid.w[grid.below850]).sum()
                                                     / grid.w[grid.below850].sum())
            stats["nan_w"] += float((nanm * grid.w).sum() / W)
            if grid.topo_ok.any():
                stats["nan_w_topo_ok"] += float((nanm[:, grid.topo_ok] * grid.w[grid.topo_ok]).sum()
                                                / grid.w[grid.topo_ok].sum())
            if grid.below850.any():
                stats["nan_w_below850"] += float((nanm[:, grid.below850] * grid.w[grid.below850]).sum()
                                                 / grid.w[grid.below850].sum())
            ann = _annual_point_mean(blk, days)
            if kind == "q":
                out[y] = {
                    "q850_all": _wmean(ann, grid.w, grid.topo_ok),
                    "q850_ocean": _wmean(ann, grid.w, grid.topo_ok & ~grid.land),
                    "q850_land": _wmean(ann, grid.w, grid.topo_ok & grid.land),
                    "q850_nomask": _wmean(ann, grid.w),
                }
            else:
                out[y] = {"t250": _wmean(ann, grid.w)}
    n = max(stats["n_months"], 1)
    diag = {
        "nan_frac": stats["nan_w"] / n,
        "nan_frac_topo_ok": stats["nan_w_topo_ok"] / n,
        "nan_frac_below850": stats["nan_w_below850"] / n,
        "invalid_frac": stats["invalid_w"] / n,
        "invalid_frac_below850": stats["invalid_w_below850"] / n,
        "n_months_used": stats["n_months"],
        "n_months_skipped": stats["incomplete_months"],
        "all_nan_months": stats["all_nan_months"],
    }
    return out, diag


def monthly_stream_from_array(arr, years, months, cal, drop_idx=()):
    """arr (nt, npts); yields per time step."""
    drop = set(int(i) % len(years) for i in drop_idx)
    for k in range(len(years)):
        yield (int(years[k]), int(months[k]), arr[k], k not in drop, cal)


# ---------------------------------------------------------------------------
# Readers.  Each returns a list of member dicts:
#   {label, model, variant, q: (grid, stream_factory, src) or None,
#    t: (grid, stream_factory, src) or None}
# stream_factory() is called lazily so only one member is in memory.
# ---------------------------------------------------------------------------
def _read_regular_level(path, var, target_hpa, masks, lev_names=("plev", "lev_p", "level"),
                        member_sel=None, y0=Y0, y1=Y1, drop_first_last=False):
    """Generic monthly regular-grid reader. Returns (grid, stream)."""
    ds = xr.open_dataset(path, decode_times=False, mask_and_scale=True)
    da = ds[var]
    if member_sel is not None:
        da = da.isel(member_id=member_sel)
    lev = next(n for n in lev_names if n in da.dims)
    kw, note = level_weights(ds[lev].values, target_hpa)
    latn = "lat" if "lat" in da.dims else "latitude"
    lonn = "lon" if "lon" in da.dims else "longitude"
    years, months, cal = decode_time(ds)
    tsel = np.where((years >= y0) & (years <= y1))[0]
    b = band_index(ds[latn].values)
    arr = None
    for k, wk in kw:
        sub = da.isel({lev: k, latn: b, "time": slice(int(tsel[0]), int(tsel[-1]) + 1)})
        sub = sub.transpose("time", latn, lonn)
        a = np.asarray(sub.values, dtype=np.float32 if wk == 1.0 else np.float64) * wk
        arr = a if arr is None else arr + a
    arr = arr.astype(np.float32)
    lat = ds[latn].values[b]
    lon = ds[lonn].values
    grid = Grid.regular(lat, lon, masks)
    grid.level_note = note
    yy, mm = years[tsel[0]:tsel[-1] + 1], months[tsel[0]:tsel[-1] + 1]
    drop = ()
    if drop_first_last:
        # first and last months of these runs are partial (IC month, run end)
        drop = (0 - tsel[0], len(years) - 1 - tsel[0])
        drop = tuple(d for d in drop if 0 <= d < len(yy))
    ds.close()
    return grid, monthly_stream_from_array(arr.reshape(arr.shape[0], -1), yy, mm, cal, drop)


def _era5_iter(var, masks):
    """Yield (grid, (y, m, field, complete, cal)) for ERA5 monthly means.
    q: monthly means of 6-hourly data from 1980; for 1979 (absent from the
    monthly product) the same monthly mean is formed from the 6-hourly files.
    t: monthly means of 6-hourly data, 1979 onward."""
    grid = None
    lev = Q_HPA if var == "q" else T_HPA
    for y in range(Y0, Y1 + 1):
        for m in range(1, 13):
            if var == "q":
                cands = [(ERA5_Q_MON.format(y=y, m=m), False), (ERA5_Q_6H.format(y=y, m=m), True)]
            else:
                cands = [(ERA5_T_MON.format(y=y, m=m), False)]
            hit = next(((p, s) for p, s in cands if os.path.exists(p)), None)
            if hit is None:
                yield grid, (y, m, None, False, "standard")
                continue
            path, sixh = hit
            with xr.open_dataset(path) as ds:
                b = band_index(ds.latitude.values)
                da = ds[var].isel(latitude=b).sel(level=lev)
                if grid is None:
                    grid = Grid.regular(ds.latitude.values[b], ds.longitude.values, masks)
                if sixh:
                    if da.sizes["time"] != 4 * days_in_month(y, m, "standard"):
                        raise RuntimeError(f"{path}: {da.sizes['time']} steps")
                    x = np.asarray(da.mean("time").values, dtype=np.float32)
                else:
                    x = np.asarray(da.isel(time=0).values, dtype=np.float32)
            yield grid, (y, m, x.ravel(), True, "standard")


def members_era5(masks):
    src_q = ("q 1980-2024: " + ERA5_Q_MON.replace("{y}_{m:02d}", "YYYY_MM")
             + "; q 1979: monthly mean of " + ERA5_Q_6H.replace("{y}_{m:02d}", "1979_MM"))
    src_t = ERA5_T_MON.replace("{y}_{m:02d}", "YYYY_MM")
    return [dict(label="ERA5", model="ERA5", variant="",
                 q=("era5gen", lambda: _era5_iter("q", masks), src_q),
                 t=("era5gen", lambda: _era5_iter("t", masks), src_t))]


def _amip_members(base, exp_tag, masks):
    files = {}
    for var in ("hus", "ta"):
        for f in sorted(glob.glob(f"{base}/{var}/{var}_CMIP6_*_Amon_{exp_tag}_*.nc")):
            model = os.path.basename(f).split("_")[2]
            files.setdefault(model, {})[var] = f
    members = OrderedDict()
    for model in sorted(files):
        for var, f in files[model].items():
            with xr.open_dataset(f, decode_times=False) as ds:
                if var not in ds.variables:
                    continue
                years, _, _ = decode_time(ds)
                if years.max() < TREND_Y1 or years.min() > TREND_Y0:
                    continue
                mids = [str(x) for x in ds["member_id"].values]
            for idx, mid in enumerate(mids):
                vm = VARIANT_RE.search(mid)
                if vm is None:
                    raise RuntimeError(f"cannot parse variant from {mid} in {f}")
                label = f"{model}_{vm.group(0)}"
                d = members.setdefault(label, dict(label=label, model=model,
                                                   variant=vm.group(0), q=None, t=None))
                key = "q" if var == "hus" else "t"
                if d[key] is not None:
                    raise RuntimeError(f"duplicate {label} {var}")
                tgt = Q_HPA if var == "hus" else T_HPA
                d[key] = ("regular", (f, var, tgt, idx), f"{f}[member_id={mid}]")
    return list(members.values())


def members_ngcm37(masks):
    zs = sorted(glob.glob(f"{NGCM37_DIR}/1980-*.zarr"))
    out = []
    for z in zs:
        ic = os.path.basename(z).replace(".zarr", "")
        out.append(dict(label=f"NeuralGCM37_{ic}", model="NeuralGCM37", variant=ic,
                        q=("ngcm", (z, "specific_humidity", Q_HPA), z + ":specific_humidity"),
                        t=("ngcm", (z, "temperature", T_HPA), z + ":temperature")))
    return out


def _ngcm_both(z, masks):
    """Read a NeuralGCM37 zarr once, chunk-aligned, returning monthly means for
    q850 and T250 on the band plus completeness (all 4*ndays 6-hourly steps)."""
    import zarr
    g = zarr.open_group(z, mode="r")
    lev = np.asarray(g["level"][:])
    kq, kt = nearest_level(lev, Q_HPA), nearest_level(lev, T_HPA)
    lat = np.asarray(g["latitude"][:]); lon = np.asarray(g["longitude"][:])
    b = band_index(lat); b0, b1 = int(b[0]), int(b[-1]) + 1
    if not np.array_equal(b, np.arange(b0, b1)):
        raise RuntimeError("non-contiguous band")
    tv = g["time"]
    units, cal = tv.attrs["units"], tv.attrs.get("calendar", "proleptic_gregorian")
    times = cftime.num2date(np.asarray(tv[:]), units, calendar=cal, only_use_cftime_datetimes=True)
    yrs = np.array([t.year for t in times]); mos = np.array([t.month for t in times])
    hrs = np.array([t.hour for t in times])
    if not set(np.unique(hrs)) <= {0, 6, 12, 18}:
        raise RuntimeError(f"unexpected hours {np.unique(hrs)}")
    Q, T = g["specific_humidity"], g["temperature"]
    if tuple(Q.attrs.get("_ARRAY_DIMENSIONS", [])) not in ((), ("time", "level", "longitude", "latitude")):
        raise RuntimeError(f"unexpected dims {Q.attrs.get('_ARRAY_DIMENSIONS')}")
    nt = Q.shape[0]; ch = Q.chunks[0]
    acc = OrderedDict()
    for s in range(0, nt, ch):
        e = min(nt, s + ch)
        qb = np.asarray(Q[s:e, kq, :, b0:b1], dtype=np.float64)   # (n, lon, latb)
        tb = np.asarray(T[s:e, kt, :, b0:b1], dtype=np.float64)
        qb = qb.transpose(0, 2, 1).reshape(e - s, -1)
        tb = tb.transpose(0, 2, 1).reshape(e - s, -1)
        ym = yrs[s:e] * 100 + mos[s:e]
        for key in np.unique(ym):
            sel = ym == key
            a = acc.get(key)
            if a is None:
                a = acc[key] = [np.zeros(qb.shape[1]), np.zeros(tb.shape[1]), 0]
            a[0] += qb[sel].sum(0); a[1] += tb[sel].sum(0); a[2] += int(sel.sum())
    grid = Grid.regular(lat[b], lon, masks)
    qrec, trec = [], []
    for key, (sq, st, n) in acc.items():
        y, m = divmod(int(key), 100)
        complete = n == 4 * int(days_in_month(y, m, cal))
        qrec.append((y, m, (sq / n).astype(np.float32), complete, cal))
        trec.append((y, m, (st / n).astype(np.float32), complete, cal))
    return grid, qrec, trec


def members_ace2(base, ta_glob, hus_glob, model):
    out = OrderedDict()
    for key, gl, var, tgt in (("q", hus_glob, "Q", Q_HPA), ("t", ta_glob, "T", T_HPA)):
        for f in sorted(glob.glob(f"{base}/{gl}")):
            m = re.search(r"(1980-\d\d-\d\d)", os.path.basename(f))
            ic = m.group(1)
            d = out.setdefault(ic, dict(label=f"{model}_{ic}", model=model, variant=ic, q=None, t=None))
            if d[key] is not None:
                raise RuntimeError(f"duplicate {ic} {key}")
            d[key] = ("ace2", (f, var, tgt), f)
    return list(out.values())


def members_aimip(key):
    mdir, sid, grid_tag = AIMIP_MODELS[key]
    out = OrderedDict()
    for var, k in (("hus", "q"), ("ta", "t")):
        files = sorted(glob.glob(f"{AIMIP_ROOT}/{mdir}/{var}/Amon/{var}_Amon_{sid}_aimip_*_{grid_tag}_*.nc"))
        all_files = list(files)
        # 2026-10-09: one file per variant label (utils.variant_files). cBottle r1i1p5f1 has a
        # 197810-202412 (issue 2026-03-23) and a 197810-202501 (issue 2026-01-20) ta file; the
        # most recent issue is kept. The hus file exists only as 197810-202501 and is used.
        files = unique_member_files(files, context=f"{key}/{var}")  # 2026-10-09 dedup guard
        byvar = OrderedDict()
        for f in files:
            v = VARIANT_RE.search(os.path.basename(f)).group(0)
            byvar.setdefault(v, []).append(f)
        for v, fl in byvar.items():
            f = fl[0]
            fl = [p for p in all_files if VARIANT_RE.search(os.path.basename(p)).group(0) == v and p != f] + [f]
            d = out.setdefault(v, dict(label=f"{key}_{v}", model=key, variant=v, q=None, t=None))
            tgt = Q_HPA if var == "hus" else T_HPA
            d[k] = ("healpix" if (key == "cBottle-1-3" and grid_tag == "gn") else "regular",
                    (f, var, tgt, None), f + (f" (also present, not used: {fl[:-1]})" if len(fl) > 1 else ""))
    return list(out.values())


def _read_healpix(path, var, target_hpa, masks):
    ds = xr.open_dataset(path, decode_times=False, mask_and_scale=True)
    kw, note = level_weights(ds["plev"].values, target_hpa)
    lat = ds["latitude"].values; lon = ds["longitude"].values
    b = band_index(lat)
    years, months, cal = decode_time(ds)
    tsel = np.where((years >= Y0) & (years <= Y1))[0]
    arr = None
    for k, wk in kw:
        a = np.asarray(ds[var].isel(plev=k, time=slice(int(tsel[0]), int(tsel[-1]) + 1)).values,
                       dtype=np.float64)[:, b] * wk
        arr = a if arr is None else arr + a
    arr = arr.astype(np.float32)
    grid = Grid(lat[b], lon[b], masks, equal_area=True)
    grid.level_note = note
    ds.close()
    return grid, monthly_stream_from_array(arr, years[tsel[0]:tsel[-1] + 1],
                                           months[tsel[0]:tsel[-1] + 1], cal)


def member_streams(kind, spec, masks, which):
    """Return (grid, stream) for one member variable."""
    if kind == "regular":
        f, var, tgt, idx = spec
        return _read_regular_level(f, var, tgt, masks, member_sel=idx)
    if kind == "healpix":
        f, var, tgt, _ = spec
        return _read_healpix(f, var, tgt, masks)
    if kind == "ace2":
        f, var, tgt = spec
        return _read_regular_level(f, var, tgt, masks, lev_names=("lev_p",), drop_first_last=True)
    raise ValueError(kind)


def list_members(key, masks):
    if key == "era5":
        return members_era5(masks)
    if key == "amip":
        return _amip_members(AMIP_DIR, "amip", masks)
    if key == "amip_piforcing":
        return _amip_members(AMIPPI_DIR, "amip-piForcing", masks)
    if key == "NeuralGCM37":
        return members_ngcm37(masks)
    if key == "ACE2_37":
        return members_ace2(ACE2_37_DIR, "ta/ace2-era5.1980-*.ta_mon.plevs.nc",
                            "hus/ace2-era5.1980-*.hus_mon.plevs.nc", "ACE2_37")
    if key == "ACE2_FIXED":
        return members_ace2(ACE2_FIX_DIR, "ta/ace2-era5_rs2_co2_clima.1980-*.ta_mon.plevs.nc",
                            "hus/ace2-era5.1980-*.hus_mon.plevs.nc", "ACE2_FIXED")
    if key in AIMIP_MODELS:
        return members_aimip(key)
    raise ValueError(key)


# ---------------------------------------------------------------------------
# Per-member processing with restartable cache
# ---------------------------------------------------------------------------
QVARS = ["q850_all", "q850_ocean", "q850_land", "q850_nomask"]


def _to_gkg(res):
    """Convert kg/kg to g/kg after checking magnitude."""
    vals = np.array([v["q850_nomask"] for v in res.values()], dtype=float)
    if vals.size == 0:
        return res, "none"
    med = np.nanmedian(vals)
    if 1e-3 < med < 0.05:
        fac = 1e3
    elif 1.0 < med < 50:
        fac = 1.0
    else:
        raise RuntimeError(f"implausible tropical q850 magnitude {med}")
    for y in res:
        for k in QVARS:
            res[y][k] = res[y][k] * fac
    return res, ("kg/kg -> g/kg (x1000)" if fac == 1e3 else "already g/kg")


def process_member(key, mem, masks, force=False):
    cache = WORK / key / (re.sub(r"[^A-Za-z0-9_.-]", "_", mem["label"]) + ".nc")
    if cache.exists() and not force:
        return cache, "cached"
    t0 = time.time()
    res_q, res_t, dq, dt_ = {}, {}, {}, {}
    gq = gt = None
    if mem["q"] is not None and mem["q"][0] == "ngcm":
        grid, qrec, trec = _ngcm_both(mem["q"][1][0], masks)
        res_q, dq = reduce_stream(iter(qrec), grid, "q")
        res_t, dt_ = reduce_stream(iter(trec), grid, "t")
        gq = gt = grid
    elif mem["q"] is not None and mem["q"][0] == "era5gen":
        gen = mem["q"][1]()
        first = next(gen)
        gq = first[0]
        def s():
            yield first[1]
            for _, r in gen:
                yield r
        res_q, dq = reduce_stream(s(), gq, "q")
        gen_t = mem["t"][1]()
        first_t = next(gen_t)
        gt = first_t[0]
        def st():
            yield first_t[1]
            for _, r in gen_t:
                yield r
        res_t, dt_ = reduce_stream(st(), gt, "t")
    else:
        if mem["q"] is not None:
            gq, sq = member_streams(mem["q"][0], mem["q"][1], masks, "q")
            res_q, dq = reduce_stream(sq, gq, "q")
        if mem["t"] is not None:
            gt, stt = member_streams(mem["t"][0], mem["t"][1], masks, "t")
            res_t, dt_ = reduce_stream(stt, gt, "t")
    units_note = "none"
    if res_q:
        res_q, units_note = _to_gkg(res_q)
    years = np.arange(Y0, Y1 + 1)
    data = {k: np.full(years.size, np.nan) for k in QVARS + ["t250"]}
    for i, y in enumerate(years):
        if y in res_q:
            for k in QVARS:
                data[k][i] = res_q[y][k]
        if y in res_t:
            data["t250"][i] = res_t[y]["t250"]
    attrs = dict(label=mem["label"], model=mem["model"], variant=mem["variant"],
                 source_q=mem["q"][2] if mem["q"] else "none",
                 source_t=mem["t"][2] if mem["t"] else "none",
                 q_units_conversion=units_note, elapsed_s=round(time.time() - t0, 1))
    for pre, d in (("q_", dq), ("t_", dt_)):
        for k, v in d.items():
            attrs[pre + k] = float(v)
    for pre, g in (("q_", gq), ("t_", gt)):
        if g is not None:
            attrs[pre + "level"] = getattr(g, "level_note", "exact")
    if gq is not None:
        attrs["q_grid_npts_band"] = int(gq.w.size)
        attrs["q_grid_topo_removed_pct"] = float(gq.topo_removed_pct)
        attrs["q_grid_land_pct"] = float(gq.land_pct)
    ds = xr.Dataset({k: ("year", v) for k, v in data.items()}, coords={"year": years}, attrs=attrs)
    atomic_to_netcdf(ds, cache)
    return cache, f"{time.time() - t0:.1f}s"


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def assemble(key, caches, masks, mstats):
    dss = [xr.open_dataset(c).load() for c in caches]
    for d in dss:
        d.close()
    labels = [d.attrs["label"] for d in dss]
    # keep only years where at least one member has data in either variable
    stack = {k: np.stack([d[k].values for d in dss]) for k in QVARS + ["t250"]}
    years = dss[0].year.values
    have = np.zeros(years.size, bool)
    for k in stack:
        have |= np.isfinite(stack[k]).any(0)
    yi = np.where(have)[0]
    years = years[yi]
    n = len(dss)
    attrs_q = {"units": "g kg-1"}
    out = xr.Dataset(coords={"member_id": np.arange(n, dtype=np.int32), "year": years.astype(np.int32)})
    out["member_label"] = ("member_id", np.array(labels, dtype=object))
    out["model"] = ("member_id", np.array([d.attrs["model"] for d in dss], dtype=object))
    out["variant"] = ("member_id", np.array([d.attrs["variant"] for d in dss], dtype=object))
    long = {
        "q850_all": f"20S-20N cos(lat)-weighted mean of annual-mean 850 hPa specific humidity, points with ERA5 1981-2014 mean sp >= {TOPO_HPA:.0f} hPa",
        "q850_ocean": f"as q850_all, ERA5 land fraction < {LAND_THRESH}",
        "q850_land": f"as q850_all, ERA5 land fraction >= {LAND_THRESH}",
        "q850_nomask": "20S-20N cos(lat)-weighted mean of annual-mean 850 hPa specific humidity, no mask, NaN skipped",
        "t250": "20S-20N cos(lat)-weighted mean of annual-mean 250 hPa air temperature, no mask, NaN skipped",
    }
    for k in QVARS + ["t250"]:
        out[k] = (("member_id", "year"), stack[k][:, yi].astype(np.float32),
                  {"units": "K" if k == "t250" else "g kg-1", "long_name": long[k]})
    diag_keys = ["q_nan_frac", "q_nan_frac_topo_ok", "q_nan_frac_below850", "q_invalid_frac",
                 "q_invalid_frac_below850", "q_n_months_used", "q_all_nan_months",
                 "t_nan_frac", "t_invalid_frac", "t_n_months_used", "t_all_nan_months"]
    for k in diag_keys:
        out[k] = ("member_id", np.array([d.attrs.get(k, np.nan) for d in dss], dtype=np.float32))
    out["q_nan_frac"].attrs["long_name"] = "area-weighted fraction of 20S-20N 850 hPa points that are NaN in the raw data, over months used"
    out["q_nan_frac_topo_ok"].attrs["long_name"] = "as q_nan_frac, restricted to points kept by the topography mask (residual NaN, skipped)"
    out["q_nan_frac_below850"].attrs["long_name"] = "as q_nan_frac, restricted to points where ERA5 1981-2014 mean sp < 850 hPa (850 hPa below ground)"
    out["q_invalid_frac"].attrs["long_name"] = ("area-weighted fraction of 20S-20N 850 hPa values outside the range "
                                               f"{VALID_RANGE['q']} kg/kg, set to NaN and skipped")
    out["q_invalid_frac"].attrs["comment"] = (
        "Targets undeclared fill: in the AMIP 180x360 archive GISS-E2-2-G hus carries the CMOR -1e30 below-ground "
        "fill blended into neighbouring cells (values near -1e27 over the Andes). Some AI models (NeuralGCM, "
        "NeuralGCM-HRD, NeuralGCM37, ACE2-ERA5, cBottle-1-3) have rare genuine negative q (to -0.4 g/kg, "
        "<2e-5 of band-months) that the same screen removes; tested effect on 1981-2014 trends < 3e-5 g/kg per 34 yr.")
    out["q_invalid_frac_below850"].attrs["long_name"] = "as q_invalid_frac, restricted to points where ERA5 1981-2014 mean sp < 850 hPa"
    out["t_invalid_frac"].attrs["long_name"] = f"as q_invalid_frac for 250 hPa T, range {VALID_RANGE['t']} K"
    out["source_q"] = ("member_id", np.array([d.attrs["source_q"] for d in dss], dtype=object))
    out["source_t"] = ("member_id", np.array([d.attrs["source_t"] for d in dss], dtype=object))
    g_rm = [d.attrs.get("q_grid_topo_removed_pct", np.nan) for d in dss]
    out.attrs = {
        "title": f"{key}: annual tropical-mean (20S-20N) q850 and T250 per member",
        "dataset_key": key,
        "member_labels": ",".join(labels),
        "years": "calendar-year means from 12 complete months (month-length weighted, native calendar); years with any incomplete month are NaN",
        "area_weighting": "cos(lat) on regular and Gaussian grids; equal weights on the HEALPix (equal-area) cBottle-1-3 gn grid",
        "topography_mask": f"exclude points where ERA5 1981-2014 mean surface pressure < {TOPO_HPA:.0f} hPa; built on a 1x1 degree grid as exact box means of 0.25 degree ERA5 sp ({ERA5_SP}), mapped to native points by the containing 1-degree cell",
        "land_sea_mask": f"land = ERA5 lsm ({ERA5_LSM}) 1-degree box mean >= {LAND_THRESH}; same mapping",
        "mask_stats_1deg": "; ".join(f"{k}={v:.2f}" for k, v in mstats.items()),
        "native_grid_topo_removed_pct_range": f"{np.nanmin(g_rm):.2f}-{np.nanmax(g_rm):.2f}" if np.isfinite(g_rm).any() else "n/a",
        "q_units_conversion": ";".join(sorted({d.attrs.get("q_units_conversion", "") for d in dss})),
        "q850_level_selection": ";".join(sorted({d.attrs.get("q_level", "exact") for d in dss})),
        "t250_level_selection": ";".join(sorted({d.attrs.get("t_level", "exact") for d in dss})),
        "script": str(SCRIPT),
        "script_md5": script_md5(),
        "code_version": f"ClimTrendBench git {git_version()}",
        "command": " ".join(sys.argv),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "host": os.uname().nodename,
    }
    enc = {k: {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(np.nan)}
           for k in QVARS + ["t250"] + diag_keys}
    for k in ("member_label", "model", "variant", "source_q", "source_t"):
        enc[k] = {"dtype": str}
    path = OUT_DIR / f"{key}_tropical_q850_t250_annual.nc"
    atomic_to_netcdf(out, path, encoding=enc)
    return path


def run_dataset(key, masks, mstats, force=False, max_members=None, assemble_only=False):
    mems = list_members(key, masks)
    if max_members:
        mems = mems[:max_members]
    log(f"{key}: {len(mems)} members")
    caches = []
    for i, mem in enumerate(mems):
        cache = WORK / key / (re.sub(r"[^A-Za-z0-9_.-]", "_", mem["label"]) + ".nc")
        if assemble_only:
            if cache.exists():
                caches.append(cache)
            continue
        try:
            c, how = process_member(key, mem, masks, force=force)
            caches.append(c)
            log(f"  [{i + 1}/{len(mems)}] {mem['label']}: {how}")
        except Exception as e:
            log(f"  [{i + 1}/{len(mems)}] {mem['label']}: FAILED {type(e).__name__}: {e}")
    # screen: AMIP-style members must cover the 1981-2014 trend window in every
    # variable they provide (entire-missing-year screen, not any-NaN)
    kept = []
    for c in caches:
        with xr.open_dataset(c) as d:
            sel = d.sel(year=slice(TREND_Y0, TREND_Y1))
            ok = True
            for k in ("q850_nomask", "t250"):
                src = d.attrs["source_q" if k.startswith("q") else "source_t"]
                if src != "none" and np.isnan(sel[k].values).any():
                    ok = False
                    log(f"  screen: {d.attrs['label']} {k} has missing years in {TREND_Y0}-{TREND_Y1}: "
                        f"{sel.year.values[np.isnan(sel[k].values)].tolist()}")
            if key in ("amip", "amip_piforcing") and not ok:
                continue
            kept.append(c)
    if not kept:
        log(f"{key}: nothing to assemble")
        return None
    p = assemble(key, kept, masks, mstats)
    log(f"{key}: wrote {p} ({len(kept)} members)")
    return p


# ---------------------------------------------------------------------------
# Validation against the existing zonal-mean trend products
# ---------------------------------------------------------------------------
VALID_FILES = {
    # key: (hus trend file, [ta trend candidates])
    "era5": ("hus_era5_ann_trend_clim_1981_2014.nc",
             ["plev_trends/ta_era5_annual_trend_clim_1981_2014.nc", "ta_era5_itrend.nc"]),
    "amip": ("hus_amip_ann_trend_clim_1981_2014.nc", ["ta_amip_itrend.nc"]),
    "amip_piforcing": ("hus_amip_piforcing_ann_trend_clim_1981_2014.nc",
                       ["ta_amip_piforcing_ann_trend_clim_1981_2014.nc",
                        "plev_trends/ta_amip_piforcing_annual_trend_clim_1981_2014.nc"]),
    "NeuralGCM37": ("hus_NeuralGCM37_ann_aimip_trend_clim_1981_2014.nc", ["ta_ngcm_itrend.nc"]),
    "ACE2_37": ("hus_ace2_37_ann_trend_clim_1981_2014.nc", ["ta_ace2_37_itrend.nc"]),
    "ACE2_FIXED": ("hus_ACE2-fixed_ann_aimip_trend_clim_1981_2014.nc",
                   ["ta_ace2_fixed_ann_trend_clim_1981_2014.nc",
                    "plev_trends/ta_ace2_fixed_annual_trend_clim_1981_2014.nc"]),
}
for _k in AIMIP_MODELS:
    VALID_FILES[_k] = (f"hus_{_k}_ann_aimip_trend_clim_1981_2014.nc",
                       [f"ta_{_k}_ann_aimip_trend_clim_1981_2014.nc"])
# secondary T250 references: 20S-20N lon-plev trend products (K per 34 yr)
LONPLEV_DIR = MAIN / "data" / "plev_trends" / "lonplev_trends"
VALID_LONPLEV = {"era5": "ta_era5_ann_lonplev_trend_1981_2014.nc",
                 "amip": "ta_AMIP_ann_lonplev_trend_1981_2014.nc",
                 "amip_piforcing": "ta_AMIP-piForcing_ann_lonplev_trend_1981_2014.nc",
                 "NeuralGCM37": "ta_NeuralGCM-37_ann_lonplev_trend_1981_2014.nc",
                 "ACE2_37": "ta_ACE2-ERA5-37_ann_lonplev_trend_1981_2014.nc",
                 "ACE2_FIXED": "ta_ACE2-ERA5-fixed_ann_lonplev_trend_1981_2014.nc",
                 "NeuralGCM": "ta_NeuralGCM_ann_lonplev_trend_1981_2014.nc",
                 "ACE2-ERA5": "ta_ACE2-ERA5_ann_lonplev_trend_1981_2014.nc"}


def _lonplev_ref(path, target_hpa):
    ds = xr.open_dataset(path)
    lev = "plev" if "plev" in ds.dims else next(d for d in ds.dims if "lev" in d)
    kw, note = level_weights(ds[lev].values, target_hpa)
    v = ds["slope_members"] if "slope_members" in ds else ds["slope"]
    v = sum(v.isel({lev: k}) * wk for k, wk in kw).mean("lon", skipna=True)
    vals = np.atleast_1d(v.values)
    units = ds.attrs.get("units", "")
    ds.close()
    if "34" not in units:
        vals = vals * 34.0
    n_nan = int(np.isnan(vals).sum())
    return float(np.nanmean(vals)), len(vals), n_nan, units


def _trend_file_band(path, target_hpa, kind):
    """Member values of the 20S-20N cos-weighted band mean of the slope at a
    level, converted to g/kg or K per 34 years. Returns (vals, labels, note)."""
    ds = xr.open_dataset(path)
    sl = ds["slope"]
    lev = next(d for d in sl.dims if d in ("plev", "lev", "level", "lev_p"))
    latn = next(d for d in sl.dims if d in ("lat", "latitude"))
    kw, lnote = level_weights(ds[lev].values, target_hpa)
    s = sum(sl.isel({lev: k}) * wk for k, wk in kw)
    levv = np.asarray(ds[lev].values, float)
    levh = levv / 100 if levv.max() > 2000 else levv
    kfig1 = int(np.argmin(np.abs(levh - target_hpa)))     # plot_fig1 _sel_level choice
    s_fig1 = sl.isel({lev: kfig1})
    for d in list(s_fig1.dims):
        if d in ("lon", "longitude"):
            s_fig1 = s_fig1.mean(d, skipna=True)
    for d in list(s.dims):
        if d in ("lon", "longitude"):
            s = s.mean(d, skipna=True)
    s = s.sortby(latn)
    b = band_index(s[latn].values)
    s = s.isel({latn: b})
    w = np.cos(np.deg2rad(s[latn].values))
    arr = np.atleast_2d(s.transpose(..., latn).values)
    f = np.isfinite(arr)
    vals = np.nansum(arr * w, -1) / np.sum(w * f, -1)
    # as in plot_fig1_* (_sel_level nearest level, _trop_mean without NaN renormalisation)
    s_fig1 = s_fig1.sortby(latn).isel({latn: b})
    arr1 = np.atleast_2d(s_fig1.transpose(..., latn).values)
    vals_fig1 = np.nansum(arr1 * w, -1) / w.sum()
    if lnote != "exact":
        lnote = f"ref {lnote}; fig1-style uses {levh[kfig1]:g} hPa"
    raw = ds.attrs.get("member_labels", "")
    labels = [l.strip() for l in raw.split(",") if l.strip()]
    if not labels and "member_id" in ds.coords and ds["member_id"].dtype.kind in "USO":
        labels = [str(x) for x in ds["member_id"].values]
    ds.close()
    med = np.nanmedian(np.abs(vals))
    if kind == "q":
        if med < 1e-3:
            fac, note = 1e3 * 34, "kg/kg/yr"
        else:
            fac, note = 34.0, "g/kg/yr"
    else:
        fac, note = 34.0, "K/yr"
        if med < 2e-3:
            note = "K/yr? (suspiciously small)"
    if lnote != "exact":
        note += "; " + lnote
    return vals * fac, vals_fig1 * fac, labels, note


def _ols34(y, yrs):
    ok = np.isfinite(y)
    if ok.sum() < len(yrs):
        return np.nan
    return np.polyfit(yrs, y, 1)[0] * 34.0


def _norm_label(l):
    v = VARIANT_RE.search(l)
    d = re.search(r"1980-\d\d-\d\d", l)
    if d:
        return d.group(0)
    if v:
        model = l[:v.start()].strip("_").split("_")[0]
        return f"{model}_{v.group(0)}" if model else v.group(0)
    return l


def validate(keys):
    rows = []
    for key in keys:
        p = OUT_DIR / f"{key}_tropical_q850_t250_annual.nc"
        if not p.exists():
            print(f"{key}: no output"); continue
        ds = xr.open_dataset(p).load(); ds.close()
        sel = ds.sel(year=slice(TREND_Y0, TREND_Y1))
        yrs = sel.year.values.astype(float)
        if len(yrs) != 34:
            print(f"{key}: trend window incomplete ({len(yrs)} years)")
        res = {"key": key, "n": ds.sizes["member_id"],
               "years": f"{int(ds.year.min())}-{int(ds.year.max())}"}
        per_member = {}
        for v in QVARS + ["t250"]:
            arr = sel[v].values
            full = np.isfinite(arr).all(1)
            per_member[v] = np.array([_ols34(a, yrs) for a in arr])
            mm = np.nanmean(arr[full], 0) if full.any() else np.full(len(yrs), np.nan)
            res[v] = _ols34(mm, yrs)
            res[v + "_n"] = int(full.sum())
        labels = [str(x) for x in ds.member_label.values]
        if key in ("amip", "amip_piforcing"):
            # also an f1-only member mean, as the plotting step will use
            f1 = np.array([str(v).endswith("f1") for v in ds.variant.values])
            for v in ("q850_nomask", "t250"):
                a = sel[v].values[f1]
                full = np.isfinite(a).all(1)
                res[v + "_f1"] = _ols34(np.nanmean(a[full], 0), yrs) if full.any() else np.nan
        hf, tcands = VALID_FILES[key]
        for v, fname_list, tgt, kind in (("q850_nomask", [hf], Q_HPA, "q"), ("t250", tcands, T_HPA, "t")):
            for fname in fname_list:
                fp = (MAIN / "data" / fname) if fname.startswith("plev_trends") else TREND_DIR / fname
                if not fp.exists():
                    res.setdefault(v + "_ref", []).append(f"{fname}: missing")
                    continue
                vals, vals_f1, lbls, note = _trend_file_band(fp, tgt, kind)
                ref = np.nanmean(vals)
                ref_fig1 = np.nanmean(vals_f1)
                mine = res[v]
                diff = 100 * (mine - ref) / abs(ref) if ref else np.nan
                s = (f"{fname} [{note}, n={len(vals)}]: ref={ref:.4f} (fig1-style {ref_fig1:.4f}) "
                     f"mine={mine:.4f} diff={diff:+.1f}%")
                # member-matched comparison where labels allow it
                if lbls and len(lbls) == len(vals):
                    variant_only = all(_norm_label(l) == (VARIANT_RE.search(l).group(0) if VARIANT_RE.search(l) else None)
                                       for l in lbls)
                    nl = ((lambda l: VARIANT_RE.search(l).group(0) if VARIANT_RE.search(l) else l)
                          if variant_only else _norm_label)
                    mine_map, refm, dup_ref = {}, {}, []
                    for l, t in zip(labels, per_member[v]):
                        mine_map.setdefault(nl(l), t)
                    for l, t in zip(lbls, vals):
                        if nl(l) in refm:
                            dup_ref.append(l)
                        refm.setdefault(nl(l), t)
                    if dup_ref:
                        s += f" | DUPLICATE labels in ref: {dup_ref}"
                    common = sorted(set(mine_map) & set(refm))
                    if common:
                        a = np.nanmean([mine_map[c] for c in common])
                        bb = np.nanmean([refm[c] for c in common])
                        s += (f" | matched n={len(common)}: ref={bb:.4f} mine={a:.4f} "
                              f"diff={100 * (a - bb) / abs(bb):+.1f}%")
                        only_ref = sorted(set(refm) - set(mine_map))
                        only_mine = sorted(set(mine_map) - set(refm))
                        if only_ref or only_mine:
                            s += f" | only_ref={only_ref[:12]} only_mine={only_mine[:12]}"
                elif len(vals) == len(labels) and len(vals) > 1:
                    a = np.nanmean(per_member[v]); s += f" | same-order n={len(vals)} (no labels)"
                res.setdefault(v + "_ref", []).append(s)
        if key in VALID_LONPLEV and (LONPLEV_DIR / VALID_LONPLEV[key]).exists():
            ref, nref, nnan, u = _lonplev_ref(LONPLEV_DIR / VALID_LONPLEV[key], T_HPA)
            res.setdefault("t250_ref", []).append(
                f"lonplev_trends/{VALID_LONPLEV[key]} [{u}, n={nref}, all-NaN members={nnan}]: ref={ref:.4f} "
                f"mine={res['t250']:.4f} diff={100 * (res['t250'] - ref) / abs(ref):+.1f}%")
        res["q_nan_frac"] = float(np.nanmean(ds.q_nan_frac.values))
        res["q_nan_frac_max"] = float(np.nanmax(ds.q_nan_frac.values)) if np.isfinite(ds.q_nan_frac.values).any() else np.nan
        res["q_nan_frac_below850"] = float(np.nanmean(ds.q_nan_frac_below850.values))
        res["q_nan_frac_topo_ok"] = float(np.nanmean(ds.q_nan_frac_topo_ok.values))
        res["q_invalid_frac"] = float(np.nanmean(ds.q_invalid_frac.values))
        res["q_invalid_frac_max"] = float(np.nanmax(ds.q_invalid_frac.values))
        nz = [str(l) for l, v in zip(ds.member_label.values, ds.q_invalid_frac.values) if v > 0]
        rows.append(res)
        print(f"\n=== {key}: n={res['n']} years {res['years']}")
        print("  trends 1981-2014 (per 34 yr), member mean over members complete in window:")
        print("   " + "  ".join(f"{v}={res[v]:+.4f}(n={res[v + '_n']})" for v in QVARS + ["t250"]))
        if "q850_nomask_f1" in res:
            print(f"   f1-only: q850_nomask={res['q850_nomask_f1']:+.4f} t250={res['t250_f1']:+.4f}")
        for v in ("q850_nomask", "t250"):
            for s in res.get(v + "_ref", []):
                print(f"  {v}: {s}")
        print(f"  raw NaN frac at 850 in band: mean {res['q_nan_frac']:.4f} max {res['q_nan_frac_max']:.4f}; "
              f"where ERA5 ps<850: {res['q_nan_frac_below850']:.3f}; residual inside topo mask: {res['q_nan_frac_topo_ok']:.5f}")
        print(f"  undeclared-fill (out-of-range) frac at 850: mean {res['q_invalid_frac']:.5f} max {res['q_invalid_frac_max']:.5f}; "
              f"members affected: {sorted(set(l.rsplit('_', 1)[0] for l in nz))} ({len(nz)})")
        # per-model NaN summary for multi-model ensembles
        if key in ("amip", "amip_piforcing"):
            mods = OrderedDict()
            for mdl, nf, nb, iv in zip(ds.model.values, ds.q_nan_frac.values, ds.q_nan_frac_below850.values, ds.q_invalid_frac.values):
                mods.setdefault(str(mdl), []).append((nf, nb, iv))
            print("  per-model q850 band NaN frac / NaN frac where ERA5 ps<850 / invalid frac:")
            print("   " + "; ".join(f"{m}:{np.nanmean([a for a, _, _ in v]):.4f}/{np.nanmean([b for _, b, _ in v]):.2f}/{np.nanmean([c for _, _, c in v]):.4f}"
                               for m, v in mods.items()))
    return rows


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-members", type=int, default=None)
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--rebuild-masks", action="store_true")
    a = ap.parse_args()
    keys = ALL_KEYS if a.datasets in ("all", "") else a.datasets.split(",")
    masks = build_masks(force=a.rebuild_masks)
    mstats = mask_stats(masks)
    log("1-degree mask stats (20S-20N, cos-weighted): "
        + ", ".join(f"{k}={v:.2f}" for k, v in mstats.items()))
    if a.validate:
        validate(keys)
        return
    if not a.datasets:
        ap.error("--datasets required (or --validate)")
    for k in keys:
        if k not in ALL_KEYS:
            raise SystemExit(f"unknown dataset {k}; choose from {ALL_KEYS}")
        run_dataset(k, masks, mstats, force=a.force, max_members=a.max_members,
                    assemble_only=a.assemble_only)


if __name__ == "__main__":
    main()
