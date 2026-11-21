"""Monthly zonal-mean u at 50 hPa, cos(lat)-weighted over 10S-10N, 1980-2024, for ERA5 and every member of the AIMIP
emulators that publish ua (same files as aimip_qbo_20261106.py), for the QBO time-series figure
(src/main_figures/fig5_qbo_u50.py). Runs on Midway3 next to the AIMIP archive; the member files are listed in
qbo_u50_aimip_files.json.
ERA5: /project/tas1/AIMIP/data/ERA5/ua/ERA5_u_component_of_wind_mon_full_plev8_1940-2024.nc (variable U, 0.25 deg).
Output: /project/tas1/itbaxter/aimip/tools/aimip_qbo_u50_series_1980_2024.npz (keys <model>|<member>, 540 monthly values)."""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_SRC_DIR, "common"))
import paths  # noqa: E402
import json
import os
import numpy as np
import xarray as xr

def index(u, yrs):
    u = u.isel(time=np.where((yrs >= 1980) & (yrs <= 2024))[0])
    latn = [x for x in u.dims if x.startswith("lat")][0]
    u = u.sel({latn: slice(-10, 10)}) if u[latn][0] < u[latn][-1] else u.sel({latn: slice(10, -10)})
    x = u.mean([x for x in u.dims if x.startswith("lon")]).weighted(np.cos(np.deg2rad(u[latn]))).mean(latn).values
    assert x.size == 540, x.size
    return x

out = {}
e = xr.open_dataset(os.path.join(paths.AIMIP_RAW_DIR, "ERA5/ua/ERA5_u_component_of_wind_mon_full_plev8_1940-2024.nc"))
yrs = np.array([t.year for t in e.indexes["time"]])
out["ERA5|ERA5"] = index(e["U"].sel(plev=5000.0), yrs)
print("ERA5 std %.2f mean %.2f" % (out["ERA5|ERA5"].std(), out["ERA5|ERA5"].mean()), flush=True)
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qbo_u50_aimip_files.json")))
for m, mems in d.items():
    for mem, r in mems.items():
        ds = xr.open_dataset(r["file"], use_cftime=True); u = ds["ua"]
        pn = [x for x in u.dims if "plev" in x][0]; pv = ds[pn].values * (0.01 if ds[pn].values.max() > 2000 else 1.0)
        yrs = np.array([t.year for t in ds.indexes["time"]])
        out[f"{m}|{mem}"] = index(u.isel({pn: int(np.argmin(np.abs(pv - 50)))}), yrs)
    print(m, len(mems), flush=True)
np.savez(os.path.join(paths.QBO_DIR, "aimip_qbo_u50_series_1980_2024.npz"), **out)
print("wrote")
