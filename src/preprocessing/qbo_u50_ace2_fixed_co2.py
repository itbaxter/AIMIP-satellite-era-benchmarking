"""ACE2-ERA5 fixed-CO2 ensemble (CO2 held at its climatology, ACE2_rs2_co2_clima), first 5 members (the 5 earliest
initial dates, 1980-01-01 to 1980-02-10): monthly zonal-mean u at 50 hPa, cos(lat)-weighted over 10S-10N, complete
years 1981-2021, for the QBO figure (Figure 5 of the AIMIP trends paper, user request 2026-11-20). Same recipe as
ace2_37_qbo_u50_1981_2021.py. Input /project/tas1/ACE2-ERA5/ACE2_experiments/ACE2_rs2_co2_clima/plevs/ua/
ace2-era5.<IC>.ua_mon.plevs.nc (variable U on 37 pressure levels). Output
/project/tas1/itbaxter/aimip/tools/ace2_co2clim5_qbo_u50_1981_2021.npz (keys ACE2-ERA5-fixedCO2|<IC>, 492 monthly
values, and years)."""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_SRC_DIR, "common"))
import paths  # noqa: E402
import glob, os
import numpy as np, xarray as xr
D = os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/ua")
files = sorted(glob.glob(f"{D}/ace2-era5.1980-*.ua_mon.plevs.nc"))[:5]
out = {}
for f in files:
    ic = os.path.basename(f).split(".")[1]
    ds = xr.open_dataset(f)
    u = ds["U"].sel(lev_p=50)
    yrs = np.array([x.year for x in ds.indexes["time"]])
    u = u.isel(time=np.where((yrs >= 1981) & (yrs <= 2021))[0])
    assert u.sizes["time"] == 492, (ic, u.sizes["time"])
    u = u.sel(lat=slice(-10, 10)) if u.lat[0] < u.lat[-1] else u.sel(lat=slice(10, -10))
    out[f"ACE2-ERA5-fixedCO2|{ic}"] = u.mean("lon").weighted(np.cos(np.deg2rad(u.lat))).mean("lat").values
    print(ic, float(out[f"ACE2-ERA5-fixedCO2|{ic}"].mean()), float(out[f"ACE2-ERA5-fixedCO2|{ic}"].std()))
out["years"] = np.array([1981, 2021])
np.savez(os.path.join(paths.QBO_DIR, "ace2_co2clim5_qbo_u50_1981_2021.npz"), **out)
print("members", len(out) - 1)
