#!/usr/bin/env python
"""
Compute missing ua JJA zonal-mean trend (plev × lat) NetCDF files.

Adds:
  ua_ngcm_jja_trend_clim_1981_2014.nc        (missing for all-dataset 1981-2014 plot)
  ua_era5_jja_trend_clim_1981_2019.nc         (for 1981-2019 version)
  ua_ace2_37_jja_trend_clim_1981_2019.nc      (for 1981-2019 version)
  ua_ngcm_jja_trend_clim_1981_2019.nc         (for 1981-2019 version)

Source data in process_AI/data/ are already annual JJA zonal means (no lon dim).
Ensemble mean is taken before regression.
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
from scipy import stats

BASE_DIR   = paths.CTB_DIR
DATA_DIR   = os.path.join(BASE_DIR, "..", "..", "process_AI", "data")
PLEV_DIR   = os.path.join(BASE_DIR, "data", "plev_trends")
os.makedirs(PLEV_DIR, exist_ok=True)

SOURCES = {
    "era5": {"file": "ua_era5_jja.nc",  "var": "u",                     "has_members": False},
    "ace2": {"file": "ua_ace2_jja.nc",  "var": "U",                     "has_members": True},
    "ngcm": {"file": "ua_ngcm_jja.nc",  "var": "u_component_of_wind",   "has_members": True},
}

TARGETS = [
    # (source_key, start_year, end_year, out_stem)
    ("ngcm", 1981, 2014, "ua_ngcm_jja_trend_clim_1981_2014.nc"),
    ("era5", 1981, 2019, "ua_era5_jja_trend_clim_1981_2019.nc"),
    ("ace2", 1981, 2019, "ua_ace2_37_jja_trend_clim_1981_2019.nc"),
    ("ngcm", 1981, 2019, "ua_ngcm_jja_trend_clim_1981_2019.nc"),
]


def _linregress_field(data, years):
    """data: (nyear, nplev, nlat). Returns trend Dataset."""
    ny, np_, nl = data.shape
    slope = np.full((np_, nl), np.nan, np.float32)
    intcp = np.full((np_, nl), np.nan, np.float32)
    pval  = np.full((np_, nl), np.nan, np.float32)
    yf = years.astype(float)
    for i in range(np_):
        for j in range(nl):
            y = data[:, i, j]
            ok = np.isfinite(y)
            if ok.sum() < 4:
                continue
            r = stats.linregress(yf[ok], y[ok])
            slope[i, j] = r.slope
            intcp[i, j] = r.intercept
            pval[i, j]  = r.pvalue
    return slope, intcp, pval


def compute_target(src_key, yr1, yr2, out_name):
    out_path = os.path.join(PLEV_DIR, out_name)
    if os.path.exists(out_path):
        print(f"  {out_name}: already exists — skip")
        return

    info = SOURCES[src_key]
    src  = os.path.join(DATA_DIR, info["file"])
    if not os.path.exists(src):
        print(f"  {out_name}: source {src} not found — skip")
        return

    print(f"  {out_name}: loading {info['file']} ...")
    da = xr.open_dataset(src)[info["var"]]

    if info["has_members"]:
        da = da.mean("member_id")

    # time axis is integer years
    da = da.sel(time=slice(yr1, yr2)).load()
    years = da.time.values.astype(int)

    # Standardise dim names → (time, plev, lat)
    rename = {}
    for d in da.dims:
        if d.lower() in ("level", "lev", "lev_p", "pressure", "isobaricinhpa"):
            rename[d] = "plev"
        elif d.lower() in ("latitude",):
            rename[d] = "lat"
    if rename:
        da = da.rename(rename)
    da = da.sortby("lat")
    if "plev" in da.coords:
        pv = da.plev.values
        if pv.max() > 2000:
            da = da.assign_coords(plev=pv / 100.0)
        da = da.sortby("plev")

    data_arr = da.values.astype(np.float64)  # (nyear, nplev, nlat)
    slope, intcp, pval = _linregress_field(data_arr, years)
    clim = np.nanmean(data_arr, axis=0).astype(np.float32)

    plev_vals = da.plev.values if "plev" in da.coords else da.coords[list(da.dims)[1]].values
    lat_vals  = da.lat.values  if "lat"  in da.coords else da.coords[list(da.dims)[2]].values

    ds = xr.Dataset(
        {"slope":       (["plev", "lat"], slope),
         "intercept":   (["plev", "lat"], intcp),
         "p":           (["plev", "lat"], pval),
         "climatology": (["plev", "lat"], clim)},
        coords={"plev": plev_vals, "lat": lat_vals},
    )
    ds.attrs["source"] = src_key
    ds.attrs["period"] = f"{yr1}-{yr2}"
    ds.attrs["units_slope"] = "m s-1 yr-1"

    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds.data_vars}
    tmp = out_path + f".tmp{os.getpid()}"
    try:
        ds.to_netcdf(tmp, encoding=enc)
        os.replace(tmp, out_path)
        print(f"  {out_name}: saved {dict(ds.dims)}")
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"  {out_name}: FAILED — {e}")


def main():
    for src_key, yr1, yr2, out_name in TARGETS:
        compute_target(src_key, yr1, yr2, out_name)
    print("Done.")


if __name__ == "__main__":
    main()
