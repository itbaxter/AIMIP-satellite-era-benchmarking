#!/usr/bin/env python
"""compute_hus_ace2_fixed_trend.py

Compute hus(plev, lat) annual zonal-mean trend 1981-2014 for the
ACE2-ERA5 fixed-CO2 37-member ensemble (ACE2_rs2_co2_clima).

Bypasses the broken NCL plevs files — reads native sigma-level
monthly_mean_predictions.nc and interpolates internally, identical to
compute_hus_ace2_37_trend.py.

Output: {TRENDS_DIR}/hus_ACE2-fixed_ann_aimip_trend_clim_1981_2014.nc
  dims: (member_id, plev, lat)
  vars: slope [kg kg-1 yr-1], intercept, r, p, stderr, climatology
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
import gc
import os
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

ACE2_ROOT  = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima"))
TRENDS_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/main_trends")
)
OUT_PATH       = TRENDS_DIR / "hus_ACE2-fixed_ann_aimip_trend_clim_1981_2014.nc"
CHECKPOINT_DIR = TRENDS_DIR / "hus_ace2_fixed_checkpoints"

_AK_INT = np.array([0., 5119.9, 13881.3, 19343.5, 20087.1,
                    15596.7, 8880.45, 3057.27, 0.], dtype=np.float64)
_BK_INT = np.array([0., 0., 0.00537781, 0.0597284, 0.203491,
                    0.438391, 0.680643, 0.873929, 1.0], dtype=np.float64)
AK_MID = 0.5 * (_AK_INT[:-1] + _AK_INT[1:])
BK_MID = 0.5 * (_BK_INT[:-1] + _BK_INT[1:])

PLEVS_HPA = np.array([1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200,
                       225, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750,
                       775, 800, 825, 850, 875, 900, 925, 950, 975, 1000],
                      dtype=np.float32)
PLEVS_PA  = PLEVS_HPA.astype(np.float64) * 100.0

START_YEAR = 1981
END_YEAR   = 2014
N_YEARS    = END_YEAR - START_YEAR + 1

MEMBER_LABELS = [
    "01-01", "01-11", "01-21", "01-31", "02-10", "02-20", "03-01", "03-11",
    "03-21", "03-31", "04-10", "04-20", "04-30", "05-10", "05-20", "05-30",
    "06-09", "06-19", "06-29", "07-09", "07-19", "07-29", "08-08", "08-18",
    "08-28", "09-07", "09-17", "09-27", "10-07", "10-17", "10-27", "11-06",
    "11-16", "11-26", "12-06", "12-16", "12-26",
]


def _interp_to_plevs_chunk(Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    nmonth, nlev, nlat, nlon = Q.shape
    n_plevs = len(PLEVS_PA)
    out = np.full((nmonth, n_plevs, nlat, nlon), np.nan, dtype=np.float32)
    t_idx   = np.arange(nmonth)[:, None, None]
    lat_idx = np.arange(nlat)[None, :, None]
    lon_idx = np.arange(nlon)[None, None, :]
    for ip, p_tgt in enumerate(PLEVS_PA):
        n_above = (P < p_tgt).sum(axis=1)
        valid   = (n_above >= 1) & (n_above <= nlev - 1)
        if not valid.any():
            continue
        i_lo = np.clip(n_above - 1, 0, nlev - 2)
        i_hi = i_lo + 1
        p_lo = P[t_idx, i_lo, lat_idx, lon_idx]
        p_hi = P[t_idx, i_hi, lat_idx, lon_idx]
        q_lo = Q[t_idx, i_lo, lat_idx, lon_idx]
        q_hi = Q[t_idx, i_hi, lat_idx, lon_idx]
        dp   = p_hi - p_lo
        frac = np.where(dp > 0, (p_tgt - p_lo) / dp, 0.0)
        out[:, ip, :, :] = np.where(valid, q_lo + frac * (q_hi - q_lo), np.nan)
    return out


def _resolve_time(ds: xr.Dataset, label: str):
    try:
        t = ds["time"].values
        yr = getattr(t[0], "year", None)
        if yr is not None:
            return t
        return t.astype("datetime64[M]")
    except Exception:
        pass
    import cftime
    mm, _ = label.split("-")
    start_yr, start_mo = 1980, int(mm)
    nmon = len(ds["time"])
    return np.array([
        cftime.DatetimeGregorian(
            start_yr + (start_mo - 1 + i) // 12,
            (start_mo - 1 + i) % 12 + 1, 15)
        for i in range(nmon)
    ])


def _year_of(t):
    if hasattr(t, "year"):
        return t.year
    return int(str(t).split("-")[0])


def _linregress_field(ann_data: np.ndarray, years: np.ndarray):
    ny, nplev, nlat = ann_data.shape
    slope  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    intcp  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    r_val  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    p_val  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    stderr = np.full((nplev, nlat), np.nan, dtype=np.float32)
    yr_f = years.astype(float)
    for i in range(nplev):
        for j in range(nlat):
            y    = ann_data[:, i, j]
            mask = np.isfinite(y)
            if mask.sum() < 4:
                continue
            res = stats.linregress(yr_f[mask], y[mask])
            slope[i, j]  = res.slope
            intcp[i, j]  = res.intercept
            r_val[i, j]  = res.rvalue
            p_val[i, j]  = res.pvalue
            stderr[i, j] = res.stderr
    return slope, intcp, r_val, p_val, stderr


def process_member(label: str) -> xr.Dataset | None:
    ckpt = CHECKPOINT_DIR / f"hus_member_{label}.nc"
    if ckpt.exists():
        print(f"  {label}: loading checkpoint ...", flush=True)
        return xr.open_dataset(ckpt).load()

    native = ACE2_ROOT / f"1980-{label}" / "monthly_mean_predictions.nc"
    if not native.exists():
        print(f"  {label}: native file missing — skip")
        return None

    print(f"  {label}: opening {native.name} ...", flush=True)

    ds_raw = xr.open_dataset(native, engine="netcdf4")
    times  = _resolve_time(ds_raw, label)
    lat    = ds_raw["lat"].values
    lon    = ds_raw["lon"].values
    ds_raw.close()

    years_all = np.array([_year_of(t) for t in times])
    mask_period = (years_all >= START_YEAR) & (years_all <= END_YEAR)
    if mask_period.sum() < 12 * 10:
        print(f"  {label}: only {mask_period.sum()} months in {START_YEAR}–{END_YEAR} — skip")
        return None

    yrs_present = sorted(set(years_all[mask_period]))
    ann_means   = []
    valid_years = []

    import netCDF4 as nc4
    ncf = nc4.Dataset(native, "r")
    Q_vars = [ncf.variables[f"specific_total_water_{k}"] for k in range(8)]
    PS_var = ncf.variables["PRESsfc"]

    for yr in yrs_present:
        t_idxs = np.where(years_all == yr)[0]
        nmon   = len(t_idxs)
        if nmon < 10:
            continue

        Q_mon = np.stack(
            [Q_vars[k][0, t_idxs, :, :] for k in range(8)],
            axis=1
        ).astype(np.float32)
        PS_mon = PS_var[0, t_idxs, :, :].astype(np.float32)

        P_mon = (AK_MID[:, None, None, None] +
                 BK_MID[:, None, None, None] * PS_mon[None, :, :, :]).transpose(1, 0, 2, 3)
        P_mon = P_mon.astype(np.float32)

        Q_plev = _interp_to_plevs_chunk(Q_mon, P_mon)
        Q_zm   = np.nanmean(Q_plev, axis=3)
        Q_ann  = np.nanmean(Q_zm, axis=0)

        ann_means.append(Q_ann)
        valid_years.append(yr)

        del Q_mon, PS_mon, P_mon, Q_plev, Q_zm, Q_ann
        gc.collect()

    ncf.close()

    if len(valid_years) < 30:
        print(f"  {label}: only {len(valid_years)} valid years — skip")
        return None

    print(f"  {label}: {len(valid_years)} years, computing trend ...", flush=True)

    ann_arr = np.stack(ann_means, axis=0).astype(np.float64)
    yrs_arr = np.array(valid_years)

    slope, intcp, r_val, p_val, stderr = _linregress_field(ann_arr, yrs_arr)
    clim = np.nanmean(ann_arr, axis=0).astype(np.float32)

    result = xr.Dataset(
        {
            "slope":       (["plev", "lat"], slope),
            "intercept":   (["plev", "lat"], intcp),
            "r":           (["plev", "lat"], r_val),
            "p":           (["plev", "lat"], p_val),
            "stderr":      (["plev", "lat"], stderr),
            "climatology": (["plev", "lat"], clim),
        },
        coords={"plev": PLEVS_HPA, "lat": lat},
    )
    del ann_arr, ann_means
    gc.collect()

    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in result.data_vars}
    tmp_ckpt = CHECKPOINT_DIR / f"hus_member_{label}.nc.tmp{os.getpid()}"
    try:
        result.to_netcdf(tmp_ckpt, encoding=enc)
        os.replace(tmp_ckpt, ckpt)
    except Exception as e:
        tmp_ckpt.unlink(missing_ok=True)
        print(f"  {label}: checkpoint write failed ({e}), continuing anyway")

    return result


def main(force: bool = False) -> None:
    if OUT_PATH.exists() and not force:
        print(f"Output already exists: {OUT_PATH}")
        print("Use --force to recompute.")
        return

    TRENDS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"ACE2-ERA5 fixed-CO2 hus trend computation")
    print(f"  Source : {ACE2_ROOT}")
    print(f"  Output : {OUT_PATH}")
    print(f"  Period : {START_YEAR}–{END_YEAR}")
    print(f"  Members: {len(MEMBER_LABELS)}")
    print()

    member_results = []
    member_ids     = []

    for label in MEMBER_LABELS:
        print(f"[{label}]", flush=True)
        result = process_member(label)
        if result is not None:
            member_results.append(result)
            member_ids.append(f"1980-{label}")
        print()

    if not member_results:
        print("ERROR: no members processed — check data paths")
        return

    print(f"Combining {len(member_results)} members ...")
    combined = xr.concat(member_results, dim="member_id")
    combined["member_id"] = np.arange(1, len(member_results) + 1)
    combined.attrs["member_labels"] = ",".join(member_ids)
    combined.attrs["description"] = (
        f"ACE2-ERA5 fixed-CO2 hus annual zonal-mean trend "
        f"{START_YEAR}-{END_YEAR}. Slope units: kg kg-1 yr-1."
    )

    encoding = {v: {"zlib": True, "complevel": 4, "dtype": "float32"}
                for v in combined.data_vars}
    tmp = Path(f"{OUT_PATH}.tmp{os.getpid()}")
    try:
        combined.to_netcdf(tmp, encoding=encoding)
        os.replace(tmp, OUT_PATH)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    print(f"\n✓  {OUT_PATH}")
    print(f"  dims: {dict(combined.dims)}")
    print(f"  members written: {len(member_results)}")

    for ck in CHECKPOINT_DIR.glob("hus_member_*.nc"):
        ck.unlink(missing_ok=True)
    try:
        CHECKPOINT_DIR.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Overwrite existing output")
    args = ap.parse_args()
    main(force=args.force)