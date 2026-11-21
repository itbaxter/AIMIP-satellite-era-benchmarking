#!/usr/bin/env python
"""
Compute Q2m (2m specific humidity) annual spatial trend for ACE2-ERA5
full-forcing (37-member) and ACE2-ERA5 fixed-CO2 ensembles.

Output format matches existing huss_*_annual_*_trend_clim_1981_2014.nc files:
  slope (member_id, lat, lon)  — kg kg⁻¹ yr⁻¹ (plot multiplies × 1e3 × 34)
  intercept, r, p, stderr, climatology — same shape

Usage:
  python /project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/compute_huss_ace2_trends.py
  python ... --force   # overwrite existing output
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
import os
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import t as t_dist

START_YEAR = 1981
END_YEAR   = 2014

SURFACE_TRENDS_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/surface_trends")
)

DATASETS = {
    "ace2_37full": {
        "root":    Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full")),
        "out":     "huss_ACE2-ERA5-37full_annual_trend_clim_1981_2014.nc",
        "label":   "ACE2-ERA5 full-forcing (37-member)",
    },
    "ace2_fixedco2": {
        "root":    Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima")),
        "out":     "huss_ACE2-ERA5-fixedCO2_annual_trend_clim_1981_2014.nc",
        "label":   "ACE2-ERA5 fixed-CO2",
    },
}


def _linregress_spatial(ann: np.ndarray, years: np.ndarray):
    """Vectorized linear regression: ann (nyear, nlat, nlon) vs years (nyear,).
    Returns slope, intercept, r, p, stderr — each (nlat, nlon)."""
    n   = len(years)
    sx  = years.sum()
    sxx = (years ** 2).sum()
    # sxy and sy over spatial dims
    sxy = np.einsum("t,tij->ij", years, ann)
    sy  = ann.sum(axis=0)
    syy = (ann ** 2).sum(axis=0)

    denom = n * sxx - sx ** 2
    slope     = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n

    ss_res = syy - slope * sxy - intercept * sy
    ss_tot = syy - (sy ** 2) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, 0.0)
    r2   = np.clip(r2, 0.0, 1.0)
    r    = np.sqrt(r2) * np.sign(slope)

    with np.errstate(invalid="ignore", divide="ignore"):
        t_stat = r * np.sqrt((n - 2) / np.where(1 - r2 > 0, 1 - r2, 1e-30))
    p    = 2.0 * t_dist.sf(np.abs(t_stat), df=n - 2)

    with np.errstate(invalid="ignore", divide="ignore"):
        stderr = np.sqrt(np.maximum(ss_res / (n - 2), 0) / denom * n)

    return slope.astype(np.float32), intercept.astype(np.float32), \
           r.astype(np.float32), p.astype(np.float32), stderr.astype(np.float32)


def process_dataset(key: str, cfg: dict, force: bool = False) -> bool:
    out_path = SURFACE_TRENDS_DIR / cfg["out"]
    if out_path.exists() and not force:
        print(f"  {key}: skip (exists) — use --force to recompute")
        return True

    root = cfg["root"]
    member_dirs = sorted(d for d in root.glob("1980-*") if d.is_dir())
    print(f"  {key}: {len(member_dirs)} members in {root}")

    slopes, intercepts, rs, ps, stderrs, clims = [], [], [], [], [], []
    years = np.arange(START_YEAR, END_YEAR + 1, dtype=float)

    for md in member_dirs:
        nc = md / "monthly_mean_predictions.nc"
        if not nc.exists():
            print(f"    {md.name}: missing monthly_mean_predictions.nc — skip")
            continue

        try:
            ds = xr.open_dataset(nc, engine="netcdf4")
            if "sample" in ds.dims:
                ds = ds.isel(sample=0, drop=True)

            q = ds["Q2m"]                              # (time, lat, lon)  kg/kg
            vt = ds["valid_time"].values               # datetime64

            years_all = vt.astype("datetime64[Y]").astype(int) + 1970
            mask = (years_all >= START_YEAR) & (years_all <= END_YEAR)
            q_sel = q.isel(time=mask).load().values    # (nmonth, lat, lon)
            yr_sel = years_all[mask]
            ds.close()

            # Annual means
            ann_list = []
            for yr in range(START_YEAR, END_YEAR + 1):
                ym = q_sel[yr_sel == yr]
                if len(ym) == 0:
                    ann_list.append(np.full(q_sel.shape[1:], np.nan))
                else:
                    ann_list.append(ym.mean(axis=0))
            ann = np.stack(ann_list, axis=0)           # (34, lat, lon)

            sl, ic, r, p, se = _linregress_spatial(ann, years)
            clim = ann.mean(axis=0).astype(np.float32)

            slopes.append(sl)
            intercepts.append(ic)
            rs.append(r)
            ps.append(p)
            stderrs.append(se)
            clims.append(clim)
            print(f"    {md.name}: done  (tropical mean slope = "
                  f"{np.nanmean(sl[45:135, :]) * 1e3 * 34:.3f} g/kg/34yr)")

        except Exception as e:
            print(f"    {md.name}: ERROR — {e}")
            continue

    if not slopes:
        print(f"  {key}: no members processed — abort")
        return False

    # Stack members
    lat = xr.open_dataset(member_dirs[0] / "monthly_mean_predictions.nc")["lat"].values
    lon = xr.open_dataset(member_dirs[0] / "monthly_mean_predictions.nc")["lon"].values

    ds_out = xr.Dataset(
        {
            "slope":       (["member_id", "lat", "lon"], np.stack(slopes,     axis=0)),
            "intercept":   (["member_id", "lat", "lon"], np.stack(intercepts, axis=0)),
            "r":           (["member_id", "lat", "lon"], np.stack(rs,         axis=0)),
            "p":           (["member_id", "lat", "lon"], np.stack(ps,         axis=0)),
            "stderr":      (["member_id", "lat", "lon"], np.stack(stderrs,    axis=0)),
            "climatology": (["member_id", "lat", "lon"], np.stack(clims,      axis=0)),
        },
        coords={
            "lat":  lat,
            "lon":  lon,
            "time": np.arange(START_YEAR, END_YEAR + 1, dtype=np.int64),
        },
    )
    ds_out.attrs["description"] = cfg["label"] + f" Q2m annual trend {START_YEAR}-{END_YEAR}"
    ds_out.attrs["units_slope"] = "kg kg-1 yr-1"
    ds_out.attrs["n_members"] = len(slopes)

    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"}
           for v in ["slope", "intercept", "r", "p", "stderr", "climatology"]}
    tmp = Path(f"{out_path}.tmp{os.getpid()}")
    try:
        ds_out.to_netcdf(tmp, encoding=enc)
        os.replace(tmp, out_path)
        print(f"  {key}: saved → {out_path}")
    except Exception as e:
        tmp.unlink(missing_ok=True)
        print(f"  {key}: write error — {e}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    args = ap.parse_args()

    SURFACE_TRENDS_DIR.mkdir(parents=True, exist_ok=True)

    for key, cfg in DATASETS.items():
        print(f"\n[{key}] {cfg['label']}")
        process_dataset(key, cfg, force=args.force)

    print("\nDone. Next: re-render figS2_huss_trend_maps.py")


if __name__ == "__main__":
    main()
