#!/usr/bin/env python
"""
Compute JJA 250 hPa meridional wind (va) trend for 1981-2014 from
ACE2-ERA5 fixed-CO2 ensemble (rs2_co2_clima).

Output: data/plev_trends/va_ace2_fixed_jja_trend_clim_1981_2014.nc
  dims: (member_id: 37, lat: 180, lon: 360)
  scalar coord: lev_p = 250
  vars: slope, intercept, r, p, stderr, climatology
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import os
import numpy as np
import xarray as xr
from pathlib import Path
from scipy.stats import t as student_t

RAW_DIR   = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/va"))
OUT_DIR   = Path(paths.CTB_DIR) / "data" / "plev_trends"
OUT_FILE  = OUT_DIR / "va_ace2_fixed_jja_trend_clim_1981_2014.nc"
TMP_FILE  = OUT_DIR / ".va_ace2_fixed_jja_trend_clim_1981_2014.nc.tmp"

START_YEAR    = 1981
END_YEAR      = 2014
TARGET_LEV_HPA = 250
JJA_MONTHS    = [6, 7, 8]


def _ols_trend(data_nyw):
    """Vectorized OLS trend over axis 0 (year axis).

    Parameters
    ----------
    data_nyw : ndarray, shape (n_years, ...)
        Annual JJA means.

    Returns
    -------
    slope, intercept, r, p, stderr : each shape (...)
    """
    n = data_nyw.shape[0]
    x = np.arange(START_YEAR, END_YEAR + 1, dtype=float)
    x -= x.mean()
    sxx = float(np.dot(x, x))

    # slope = (x · y) / sxx  over year axis
    slope = np.tensordot(x, data_nyw, axes=([0], [0])) / sxx      # (...)
    y_mean = data_nyw.mean(axis=0)                                  # (...)
    intercept = y_mean - slope * x.mean()                          # (note x.mean()=0)

    # residuals and derived stats
    pred = slope[np.newaxis, ...] * x[:, np.newaxis, np.newaxis] + intercept[np.newaxis, ...]
    resid = data_nyw - pred
    sse = (resid**2).sum(axis=0)

    dof = n - 2
    se = np.sqrt(np.maximum(sse / dof / sxx, 0.0))

    with np.errstate(invalid="ignore", divide="ignore"):
        t_stat = np.where(se > 0, slope / se, np.nan)
        p_val  = np.where(np.isfinite(t_stat),
                          2.0 * student_t.sf(np.abs(t_stat), dof),
                          np.nan)
        syy    = ((data_nyw - y_mean[np.newaxis, ...])**2).sum(axis=0)
        r_val  = np.where(sxx * syy > 0, slope * np.sqrt(sxx / syy), np.nan)

    return slope, intercept, r_val, p_val, se


def main():
    files = sorted(RAW_DIR.glob("*.nc"))
    print(f"Found {len(files)} member files")

    all_slopes      = []
    all_intercepts  = []
    all_rs          = []
    all_ps          = []
    all_stderrs     = []
    all_clims       = []
    member_ids      = []

    lat_coord = lon_coord = None

    for fpath in files:
        member_id = fpath.stem.split(".")[1]   # '1980-01-01'
        print(f"  {member_id} …", flush=True)

        ds = xr.open_dataset(fpath, chunks={"time": 120})
        va = ds["V"]   # meridional wind; dims (time, lev_p, lat, lon)

        # Select 250 hPa
        lev_vals = ds["lev_p"].values.astype(float)
        idx250   = int(np.argmin(np.abs(lev_vals - TARGET_LEV_HPA)))
        va250    = va.isel(lev_p=idx250, drop=True)   # (time, lat, lon)

        # JJA 1981-2014
        va_jja = va250.sel(
            time=(va250.time.dt.month.isin(JJA_MONTHS)) &
                 (va250.time.dt.year >= START_YEAR) &
                 (va250.time.dt.year <= END_YEAR)
        )

        # Annual JJA means → (n_years, lat, lon)
        annual = va_jja.groupby("time.year").mean("time")
        annual = annual.sel(year=slice(START_YEAR, END_YEAR))

        data = annual.values.astype(np.float64)   # (34, 180, 360)

        if lat_coord is None:
            lat_coord = annual["lat"].values
            lon_coord = annual["lon"].values

        slope, intercept, r, p, se = _ols_trend(data)
        clim = data.mean(axis=0).astype(np.float32)

        all_slopes.append(slope.astype(np.float64))
        all_intercepts.append(intercept.astype(np.float64))
        all_rs.append(r.astype(np.float64))
        all_ps.append(p.astype(np.float64))
        all_stderrs.append(se.astype(np.float64))
        all_clims.append(clim)
        member_ids.append(member_id)

        ds.close()

    print("Assembling output …")
    ds_out = xr.Dataset(
        {
            "slope":       (["member_id", "lat", "lon"], np.stack(all_slopes)),
            "intercept":   (["member_id", "lat", "lon"], np.stack(all_intercepts)),
            "r":           (["member_id", "lat", "lon"], np.stack(all_rs)),
            "p":           (["member_id", "lat", "lon"], np.stack(all_ps)),
            "stderr":      (["member_id", "lat", "lon"], np.stack(all_stderrs)),
            "climatology": (["member_id", "lat", "lon"], np.stack(all_clims)),
        },
        coords={
            "member_id": member_ids,
            "lat":       lat_coord,
            "lon":       lon_coord,
            "lev_p":     int(lev_vals[idx250]),
        },
    )
    ds_out.attrs.update({
        "source":     str(RAW_DIR),
        "variable":   "V (meridional wind, ACE2-ERA5 fixed-CO2 / rs2_co2_clima)",
        "level_hpa":  TARGET_LEV_HPA,
        "season":     "JJA",
        "period":     f"{START_YEAR}-{END_YEAR}",
    })

    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"}
           for v in ["slope", "intercept", "r", "p", "stderr", "climatology"]}

    ds_out.to_netcdf(TMP_FILE, encoding=enc)
    TMP_FILE.rename(OUT_FILE)
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
