#!/usr/bin/env python
"""compute_hus_ace2_37_djf_trend.py

Compute hus(plev, lat) DJF zonal-mean trend 1981-2014 for the
ACE2-ERA5 full-forcing 37-member ensemble.

DJF year Y = Dec(Y-1) + Jan(Y) + Feb(Y).  Period: DJF 1981-2014 (34 winters).

Pipeline per member:
  1. Read specific_total_water_{0-7} + PRESsfc from monthly_mean_predictions.nc
  2. For each DJF year: load 3 months, compute hybrid-sigma pressures,
     interpolate to 37 standard pressure levels, zonal mean, DJF mean.
  3. OLS slope per (plev, lat) across the 34-year DJF record.

Output: {TRENDS_DIR}/hus_ace2_37_djf_trend_clim_1981_2014.nc
  dims: (member_id, plev, lat)
  vars: slope, intercept, r, p, stderr, climatology

Run via Slurm (see slurm_hus_ace2_37_djf.sh) or login-node background:
  setsid /project/tas1/itbaxter/conda-envs/genpy3/bin/python \\
      scripts/ClimTrendBench/main/compute_hus_ace2_37_djf_trend.py \\
      > scripts/ClimTrendBench/main/logs/hus_ace2_37_djf_$(date +%Y%m%d_%H%M%S).log 2>&1 &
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

# ── Paths ─────────────────────────────────────────────────────────────────────

ACE2_ROOT      = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full"))
TRENDS_DIR     = Path(
    os.path.join(paths.AIMIP_DIR, "data/main_trends")
)
OUT_PATH       = TRENDS_DIR / "hus_ace2_37_djf_trend_clim_1981_2014.nc"
CHECKPOINT_DIR = TRENDS_DIR / "hus_ace2_37_djf_checkpoints"

# ── ACE2 hybrid-sigma constants ────────────────────────────────────────────────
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
PLEVS_PA = PLEVS_HPA.astype(np.float64) * 100.0

START_YEAR = 1981
END_YEAR   = 2014
N_YEARS    = END_YEAR - START_YEAR + 1   # 34 DJF years

MEMBER_LABELS = [
    "01-01", "01-11", "01-21", "01-31", "02-10", "02-20", "03-01", "03-11",
    "03-21", "03-31", "04-10", "04-20", "04-30", "05-10", "05-20", "05-30",
    "06-09", "06-19", "06-29", "07-09", "07-19", "07-29", "08-08", "08-18",
    "08-28", "09-07", "09-17", "09-27", "10-07", "10-17", "10-27", "11-06",
    "11-16", "11-26", "12-06", "12-16", "12-26",
]


# ── Interpolation ─────────────────────────────────────────────────────────────

def _interp_to_plevs_chunk(Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Q, P: (nmonth, 8, nlat, nlon) → (nmonth, n_plevs, nlat, nlon)"""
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


# ── Time helpers ───────────────────────────────────────────────────────────────

def _resolve_time(ds: xr.Dataset, label: str):
    try:
        t = ds["time"].values
        if hasattr(t[0], "year"):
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


def _year_month_of(t):
    if hasattr(t, "year"):
        return t.year, t.month
    s = str(t)
    parts = s.split("-")
    return int(parts[0]), int(parts[1])


def _linregress_field(data: np.ndarray, years: np.ndarray):
    ny, nplev, nlat = data.shape
    slope  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    intcp  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    r_val  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    p_val  = np.full((nplev, nlat), np.nan, dtype=np.float32)
    stderr = np.full((nplev, nlat), np.nan, dtype=np.float32)
    yr_f = years.astype(float)
    for i in range(nplev):
        for j in range(nlat):
            y    = data[:, i, j]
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


# ── Per-member DJF processing ─────────────────────────────────────────────────

def process_member(label: str) -> xr.Dataset | None:
    ckpt = CHECKPOINT_DIR / f"hus_djf_member_{label}.nc"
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
    nlat, nlon = len(lat), len(lon)
    ds_raw.close()

    # Build mapping: (year, month) → time index
    ym_to_idx = {}
    for i, t in enumerate(times):
        y, m = _year_month_of(t)
        ym_to_idx[(y, m)] = i

    import netCDF4 as nc4
    ncf    = nc4.Dataset(native, "r")
    Q_vars = [ncf.variables[f"specific_total_water_{k}"] for k in range(8)]
    PS_var = ncf.variables["PRESsfc"]

    djf_means  = []
    valid_years = []

    # DJF year Y: Dec(Y-1), Jan(Y), Feb(Y)
    for djf_yr in range(START_YEAR, END_YEAR + 1):
        needed = [(djf_yr - 1, 12), (djf_yr, 1), (djf_yr, 2)]
        idxs   = [ym_to_idx.get(ym) for ym in needed]
        if any(i is None for i in idxs):
            continue

        # Load 3 months
        Q_3mon = np.stack(
            [np.stack([Q_vars[k][0, idx, :, :] for idx in idxs], axis=0)
             for k in range(8)],
            axis=1,
        ).astype(np.float32)   # (3, 8, nlat, nlon)
        PS_3mon = np.stack(
            [PS_var[0, idx, :, :] for idx in idxs], axis=0
        ).astype(np.float32)   # (3, nlat, nlon)

        P_3mon = (AK_MID[:, None, None, None] +
                  BK_MID[:, None, None, None] * PS_3mon[None, :, :, :]).transpose(1, 0, 2, 3)
        P_3mon = P_3mon.astype(np.float32)

        Q_plev = _interp_to_plevs_chunk(Q_3mon, P_3mon)        # (3, 37, nlat, nlon)
        Q_zm   = np.nanmean(Q_plev, axis=3)                  # (3, 37, nlat)
        Q_djf  = np.nanmean(Q_zm, axis=0)                    # (37, nlat)

        djf_means.append(Q_djf)
        valid_years.append(djf_yr)

        del Q_3mon, PS_3mon, P_3mon, Q_plev, Q_zm, Q_djf
        gc.collect()

    ncf.close()

    if len(valid_years) < 30:
        print(f"  {label}: only {len(valid_years)} DJF years — skip")
        return None

    print(f"  {label}: {len(valid_years)} DJF years, computing trend ...", flush=True)

    djf_arr = np.stack(djf_means, axis=0).astype(np.float64)   # (nyear, 37, nlat)
    yrs_arr = np.array(valid_years)

    slope, intcp, r_val, p_val, stderr = _linregress_field(djf_arr, yrs_arr)
    clim  = np.nanmean(djf_arr, axis=0).astype(np.float32)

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
    del djf_arr, djf_means
    gc.collect()

    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in result.data_vars}
    tmp_ckpt = CHECKPOINT_DIR / f"hus_djf_member_{label}.nc.tmp{os.getpid()}"
    try:
        result.to_netcdf(tmp_ckpt, encoding=enc)
        os.replace(tmp_ckpt, ckpt)
    except Exception as e:
        tmp_ckpt.unlink(missing_ok=True)
        print(f"  {label}: checkpoint write failed ({e}), continuing anyway")

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main(force: bool = False) -> None:
    if OUT_PATH.exists() and not force:
        print(f"Output already exists: {OUT_PATH}")
        print("Use --force to recompute.")
        return

    TRENDS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"ACE2-ERA5 full-forcing (ace2_37) hus DJF trend computation")
    print(f"  Source : {ACE2_ROOT}")
    print(f"  Output : {OUT_PATH}")
    print(f"  Period : DJF {START_YEAR}–{END_YEAR}")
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
        f"ACE2-ERA5 full-forcing (ace2_37) hus DJF zonal-mean trend "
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

    for ck in CHECKPOINT_DIR.glob("hus_djf_member_*.nc"):
        ck.unlink(missing_ok=True)
    try:
        CHECKPOINT_DIR.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="Overwrite existing output")
    args = ap.parse_args()
    main(force=args.force)
