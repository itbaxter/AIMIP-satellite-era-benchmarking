"""process_era5_jet_timeseries.py

Compute North Atlantic jet speed and latitude time series for ERA5, 1951-2024.

Method
------
- Reads monthly ERA5 U at 700 hPa from the full-period file.
- For each period (ANN, DJF, JJA) computes seasonal/annual means, yielding one
  2-D (lat, lon) field per year.
- At each longitude in 60W-0 and each year, fits a parabola over 5 lat points
  centred on the wind-speed maximum between 15N and 75N.  The parabola vertex
  gives the jet speed and latitude for that longitude.
- The zonal mean of those per-longitude estimates is the final time series.

Output
------
  data/jet_timeseries/era5_atl_jet_<period>_1951_2024.nc
  Variables: jet_speed  (year)  [m s-1]
             jet_latitude (year) [degrees_north]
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

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
ERA5_UA_FILE = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/ua/ERA5_u_component_of_wind_mon_full_plev8_1940-2024.nc")
UA_VAR       = "U"
PLEV_HPA     = 700          # hPa; stored as Pa in the file → 7e4 Pa
YR_START     = 1951
YR_END       = 2024
PERIODS      = [("ANN", "annual"), ("DJF", "djf"), ("JJA", "jja")]

SCRIPT_DIR = paths.CTB_DIR
OUT_DIR    = os.path.join(SCRIPT_DIR, "data", "jet_timeseries")


# ---------------------------------------------------------------------------
# Jet detection helpers (identical algorithm to process_trends_main_atl.py)
# ---------------------------------------------------------------------------

def _parabola_peak_five_points(values, lat_vals):
    """Return (speed, latitude) from a 5-point parabolic fit around the max."""
    y = np.asarray(values, dtype=float)
    x = np.asarray(lat_vals, dtype=float)

    valid = np.isfinite(y) & np.isfinite(x)
    if valid.sum() < 5:
        return np.nan, np.nan

    idx = int(np.nanargmax(y))
    if idx < 2 or idx > (y.size - 3):
        return np.nan, np.nan

    x5 = x[idx - 2:idx + 3]
    y5 = y[idx - 2:idx + 3]
    if not (np.all(np.isfinite(x5)) and np.all(np.isfinite(y5))):
        return np.nan, np.nan

    try:
        a, b, c = np.polyfit(x5, y5, 2)
    except Exception:
        return np.nan, np.nan

    if (not np.isfinite(a)) or a >= 0:
        return np.nan, np.nan

    lat_peak   = -b / (2.0 * a)
    speed_peak = a * lat_peak ** 2 + b * lat_peak + c
    if not (np.isfinite(lat_peak) and np.isfinite(speed_peak)):
        return np.nan, np.nan
    return float(speed_peak), float(lat_peak)


def compute_atl_jet_metrics(ua_2d):
    """Compute zonal-mean North Atlantic jet speed/latitude from U700 fields.

    Parameters
    ----------
    ua_2d : xr.DataArray
        Shape (..., lat, lon) — any leading dims (e.g. year) are preserved.

    Returns
    -------
    jet_speed, jet_latitude : xr.DataArray each with the leading dims of ua_2d.
    """
    da = ua_2d.copy()

    # Rename to standard names if needed
    for old, new in [("latitude", "lat"), ("longitude", "lon")]:
        if old in da.dims and new not in da.dims:
            da = da.rename({old: new})

    # Normalise longitudes to [-180, 180]
    if da["lon"].max() > 180:
        da = da.assign_coords(lon=((da["lon"] + 180) % 360) - 180)
    da = da.sortby("lon").sortby("lat")

    # Atlantic box: 15-75N, 60W-0
    da = da.sel(lat=slice(15, 75), lon=slice(-60, 0))

    if da.sizes.get("lat", 0) < 5 or da.sizes.get("lon", 0) < 1:
        raise ValueError("Insufficient Atlantic domain points (need >=5 lat, >=1 lon).")

    speed_lon, lat_lon = xr.apply_ufunc(
        _parabola_peak_five_points,
        da,
        da["lat"],
        input_core_dims=[["lat"], ["lat"]],
        output_core_dims=[[], []],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True},
        output_dtypes=[float, float],
    )

    jet_speed = speed_lon.mean("lon", skipna=True)
    jet_lat   = lat_lon.mean("lon",   skipna=True)

    jet_speed.name = "jet_speed"
    jet_speed.attrs.update(long_name="North Atlantic jet speed at 700 hPa",
                           units=ua_2d.attrs.get("units", "m s-1"))
    jet_lat.name = "jet_latitude"
    jet_lat.attrs.update(long_name="North Atlantic jet latitude at 700 hPa",
                         units="degrees_north")

    return jet_speed, jet_lat


# ---------------------------------------------------------------------------
# Seasonal helpers
# ---------------------------------------------------------------------------

def _annual_mean(da_monthly):
    """Monthly → annual mean, returning year coordinate."""
    ann = da_monthly.groupby("time.year").mean("time")
    return ann.rename({"year": "time"})


def _djf_mean(da_monthly):
    """Monthly → DJF seasonal mean (Dec attributed to next year), year coord."""
    # Shift Dec to following year via a +1 month offset on the time coordinate
    time = da_monthly["time"]
    # Create a 'season_year' coordinate: Dec → year+1, else year
    season_year = xr.where(time.dt.month == 12, time.dt.year + 1, time.dt.year)
    da = da_monthly.assign_coords(season_year=("time", season_year.values))
    da = da.where(da["time"].dt.month.isin([12, 1, 2]), drop=True)
    djf = da.groupby("season_year").mean("time")
    return djf.rename({"season_year": "time"})


def _jja_mean(da_monthly):
    """Monthly → JJA seasonal mean, year coord."""
    da = da_monthly.where(da_monthly["time"].dt.month.isin([6, 7, 8]), drop=True)
    jja = da.groupby("time.year").mean("time")
    return jja.rename({"year": "time"})


PERIOD_FN = {
    "ANN": _annual_mean,
    "DJF": _djf_mean,
    "JJA": _jja_mean,
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading ERA5 ua at 700 hPa ...", flush=True)
    ds = xr.open_dataset(ERA5_UA_FILE, engine="netcdf4", chunks={"time": 120})
    ua = ds[UA_VAR]

    # Select 700 hPa (stored in Pa)
    plev_val = float(PLEV_HPA) * 100.0  # → 70000 Pa
    ua = ua.sel(plev=plev_val, method="nearest").drop_vars("plev", errors="ignore")

    # Restrict to 1951–2024
    ua = ua.sel(time=slice(f"{YR_START}-01-01", f"{YR_END}-12-31"))
    print(f"  ua shape after time slice: {dict(ua.sizes)}", flush=True)

    for period_label, period_suffix in PERIODS:
        out_path = os.path.join(OUT_DIR, f"era5_atl_jet_{period_suffix}_{YR_START}_{YR_END}.nc")

        if os.path.exists(out_path):
            print(f"  Skip (exists): {os.path.basename(out_path)}", flush=True)
            continue

        print(f"\nComputing {period_label} jet metrics ...", flush=True)

        seasonal_fn = PERIOD_FN[period_label]
        ua_seasonal = seasonal_fn(ua)

        # Trim to YR_START–YR_END (DJF year-labelling may add an extra year)
        ua_seasonal = ua_seasonal.sel(time=slice(YR_START, YR_END))
        print(f"  {period_label} years: {ua_seasonal.sizes['time']} "
              f"({int(ua_seasonal['time'].values[0])}–{int(ua_seasonal['time'].values[-1])})",
              flush=True)

        jet_speed, jet_lat = compute_atl_jet_metrics(ua_seasonal)

        # Compute (materialise from dask)
        jet_speed = jet_speed.compute()
        jet_lat   = jet_lat.compute()

        ds_out = xr.Dataset({
            "jet_speed":    jet_speed,
            "jet_latitude": jet_lat,
        })
        ds_out.attrs["description"] = (
            f"North Atlantic eddy-driven jet speed and latitude from ERA5 "
            f"U700, period={period_label}, {YR_START}–{YR_END}. "
            "Atlantic box: 15–75N, 60W–0. "
            "Method: per-longitude 5-point parabolic fit, then zonal mean."
        )
        ds_out.attrs["source_file"] = ERA5_UA_FILE

        print(f"  Writing: {out_path}", flush=True)
        ds_out.to_netcdf(out_path)
        print(f"  Done: {os.path.basename(out_path)}", flush=True)

    ds.close()
    print("\nAll periods complete.", flush=True)
    print(f"Outputs in: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
