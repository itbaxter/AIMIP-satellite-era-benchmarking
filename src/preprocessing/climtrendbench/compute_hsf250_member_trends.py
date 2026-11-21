#!/usr/bin/env python
"""
Per-member 1981-2014 trend maps of the 250 hPa horizontal streamfunction, from the
same monthly inputs and loaders as Figure 6 (plot_fig6_streamfunction_reordered.py).

One member at a time (login-node memory). Annual means of 1981-2014, OLS slope per
grid point, stored as the integrated change over 34 yr (m2/s per 34 yr), float32,
on each source's native grid. Identical member maps (duplicated members) are dropped.

    python compute_hsf250_member_trends.py [source ...]
Writes data/hsf250_member_trends/<key>_hsf250_trend_1981_2014.nc
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import gc
import os
import sys

import numpy as np
import xarray as xr

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)
import plot_fig6_streamfunction_reordered as f6  # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "data", "hsf250_member_trends")
SOURCES = {  # key -> monthly file in data/monthly_streamfunction
    "era5": "hsf_va_era5_monthly_1981_2014.nc",
    "amip": "hsf_va_amip_monthly_1981_2014.nc",
    "amip_piforcing": "hsf_ua_amip_piforcing_monthly_1981_2014.nc",
    "NeuralGCM37": "hsf_va_ngcm_monthly_1981_2014.nc",
    "NeuralGCM": "hsf_aimip_NeuralGCM_monthly_1981_2014.nc",
    "NeuralGCM-HRD": "hsf_aimip_NeuralGCM-HRD_monthly_1981_2014.nc",
    "ACE2_37": "hsf_va_ace2_37_monthly_1981_2014.nc",
    "ACE2_FIXED": "hsf_va_ace2_fixed_monthly_1981_2014.nc",
    "ACE2-ERA5": "hsf_aimip_ACE2-ERA5_monthly_1981_2014.nc",
    "MD-1p5": "hsf_aimip_MD-1p5_monthly_1981_2014.nc",
    "ArchesWeather": "hsf_aimip_ArchesWeather_monthly_1981_2014.nc",
    "ArchesWeatherGen": "hsf_aimip_ArchesWeatherGen_monthly_1981_2014.nc",
    "cBottle-1-3": "hsf_aimip_cBottle-1-3_monthly_1981_2014.nc",
}


def member_slope(annual):
    """annual: (year, lat, lon) -> slope * N_YEARS."""
    t = annual["year"].astype(float)
    tc = t - t.mean()
    return ((annual - annual.mean("year")) * tc).sum("year") / (tc ** 2).sum() * f6.N_YEARS


def run(key):
    path = os.path.join(f6.DATA_DIR, SOURCES[key])
    ds = xr.open_dataset(path)
    labels = [str(m) for m in ds["member_id"].values]
    maps, kept = [], []
    for i, lab in enumerate(labels):
        sub = f6._chunk_dataset(ds.isel(member_id=[i]))
        annual = f6._prepare_annual_hsf(sub).isel(member_id=0).load()
        s = member_slope(annual).astype("float32")
        if not np.isfinite(s.values).any():
            print(f"  {key} {lab}: all NaN, dropped")
            continue
        if any(np.array_equal(s.values, m.values, equal_nan=True) for m in maps):
            print(f"  {key} {lab}: identical to an earlier member, dropped")
            continue
        maps.append(s)
        kept.append(lab)
        del annual, sub
        gc.collect()
    out = xr.concat(maps, dim="member_id").assign_coords(member_id=np.arange(len(kept)))
    out = out.to_dataset(name="hsf250_trend")
    out["member_label"] = ("member_id", np.array(kept, dtype=object))
    out["hsf250_trend"].attrs = {"units": f"m2 s-1 per {f6.N_YEARS} yr",
                                 "long_name": f"OLS trend of annual-mean 250 hPa streamfunction, {f6.START_YEAR}-{f6.END_YEAR}"}
    out.attrs = {"source_file": path, "script": os.path.abspath(__file__),
                 "loader": "plot_fig6_streamfunction_reordered._prepare_annual_hsf"}
    os.makedirs(OUT_DIR, exist_ok=True)
    dst = os.path.join(OUT_DIR, f"{key}_hsf250_trend_{f6.START_YEAR}_{f6.END_YEAR}.nc")
    out.to_netcdf(dst + ".tmp", encoding={"hsf250_trend": {"zlib": True, "complevel": 4}}, engine="netcdf4")
    os.replace(dst + ".tmp", dst)
    print(f"  {key}: {len(kept)} of {len(labels)} members -> {os.path.basename(dst)}")
    ds.close()


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(SOURCES)):
        run(k)
