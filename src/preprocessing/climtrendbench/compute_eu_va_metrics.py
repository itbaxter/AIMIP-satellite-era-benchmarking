#!/usr/bin/env python3
"""
compute_eu_va_metrics.py

Alternative scalar metrics for the European JJA 250 hPa meridional wind trend.
Computes ERA5 trend, σ_int (from 141-member AMIP), and MDT for 4 methods:

  M1 – EU core box [45–70N, 10W–40E]
  M2 – QSW tripole  CWE – (NA + EE)  [Roldán-Gómez et al. 2026 GRL]
  M3 – SREX NEU box [48–75N, 10W–40E]
  M4 – ERA5-pattern projection (Deser 2020 approach)

Also extracts ensemble-mean trends for the 7 AIMIP models with va files.

Output: data/eu_va_mdt_comparison.csv
        data/eu_va_aimip_trends.csv
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import os, warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress

warnings.filterwarnings("ignore")

BASE_CTB = os.path.join(paths.CTB_DIR, "data")
PLEV_DIR = os.path.join(BASE_CTB, "plev_trends")

OUT_MDT   = os.path.join(BASE_CTB, "eu_va_mdt_comparison.csv")
OUT_AIMIP = os.path.join(BASE_CTB, "eu_va_aimip_trends.csv")

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
print("Loading va trend files...")

# ERA5: (member_id=1, lat=721, lon=1440), 0.25 deg, lat descending 90→-90
ds_e5 = xr.open_dataset(os.path.join(PLEV_DIR, "va_era5_jja_trend_clim_1981_2014.nc"))
era5_slope = ds_e5["slope"].squeeze()   # (lat, lon)
lat_e5 = era5_slope["lat"].values       # descending
lon_e5 = era5_slope["lon"].values       # 0..359.75

# AMIP: (member_id=141, lat=180, lon=360), 1 deg, lat ascending
ds_amip = xr.open_dataset(os.path.join(PLEV_DIR, "va_amip_jja_trend_clim_1981_2014.nc"))
amip_slope = ds_amip["slope"].values    # (141, 180, 360)  m/s/yr
lat_a = ds_amip["lat"].values           # ascending
lon_a = ds_amip["lon"].values           # 0.5..359.5

# ------------------------------------------------------------------
# Helper: area-weighted box mean
# ------------------------------------------------------------------
def _box_mask_ascending(lat, lon, lat_min, lat_max, lon_min, lon_max):
    la_mask = (lat >= lat_min) & (lat <= lat_max)
    lo_min360 = lon_min % 360
    lo_max360 = lon_max % 360
    if lo_min360 <= lo_max360:
        lo_mask = (lon >= lo_min360) & (lon <= lo_max360)
    else:                          # wraps around 0°
        lo_mask = (lon >= lo_min360) | (lon <= lo_max360)
    return la_mask, lo_mask

def box_mean_amip(lat, lon, slope_3d, lat_min, lat_max, lon_min, lon_max):
    """Returns (N_members,) array of area-weighted box-mean trends (m/s/dec)."""
    la, lo = _box_mask_ascending(lat, lon, lat_min, lat_max, lon_min, lon_max)
    sub = slope_3d[:, la, :][:, :, lo]   # (N, nlat, nlon)
    w = np.cos(np.deg2rad(lat[la]))
    v_lon = np.nanmean(sub, axis=2)       # (N, nlat)
    valid_lat = np.isfinite(v_lon[0])
    v_box = np.array([
        np.average(v_lon[m, valid_lat], weights=w[valid_lat])
        for m in range(sub.shape[0])
    ]) * 10   # m/s/yr → m/s/dec
    return v_box

def box_mean_era5(lat, lon, slope_2d, lat_min, lat_max, lon_min, lon_max):
    """ERA5 lat is descending: use slice(lat_max, lat_min)."""
    lo_min360 = lon_min % 360
    lo_max360 = lon_max % 360
    sub = slope_2d.sel(lat=slice(lat_max, lat_min))
    if lon_min < 0:
        p1 = sub.sel(lon=slice(lo_min360, 360))
        p2 = sub.sel(lon=slice(0, lo_max360))
        sub = xr.concat([p1, p2], dim="lon")
    else:
        sub = sub.sel(lon=slice(lo_min360, lo_max360))
    lw = np.cos(np.deg2rad(sub["lat"].values))
    v_lon = np.nanmean(sub.values, axis=1)
    return float(np.average(v_lon, weights=lw)) * 10

# ------------------------------------------------------------------
# M1: EU core box [45–70N, 10W–40E]
# Used in: Screen & Simmonds 2013; Shepherd 2014 review
# ------------------------------------------------------------------
M1_domain = (45, 70, -10, 40)
m1_amip = box_mean_amip(lat_a, lon_a, amip_slope, *M1_domain)
m1_era5 = box_mean_era5(lat_e5, lon_e5, era5_slope, *M1_domain)

# ------------------------------------------------------------------
# M2: QSW tripole (Roldán-Gómez et al. 2026 GRL)
# CWE [35-65N, 15W-30E] minus NA [35-65N, 60-15W] minus EE [35-65N, 30-60E]
# ------------------------------------------------------------------
# CWE: central & western Europe
m2_cwe_amip = box_mean_amip(lat_a, lon_a, amip_slope, 35, 65, -15, 30)
m2_cwe_era5 = box_mean_era5(lat_e5, lon_e5, era5_slope, 35, 65, -15, 30)
# NA: North Atlantic
m2_na_amip  = box_mean_amip(lat_a, lon_a, amip_slope, 35, 65, -60, -15)
m2_na_era5  = box_mean_era5(lat_e5, lon_e5, era5_slope, 35, 65, -60, -15)
# EE: eastern Europe
m2_ee_amip  = box_mean_amip(lat_a, lon_a, amip_slope, 35, 65, 30, 60)
m2_ee_era5  = box_mean_era5(lat_e5, lon_e5, era5_slope, 35, 65, 30, 60)

m2_amip = m2_cwe_amip - 0.5 * (m2_na_amip + m2_ee_amip)
m2_era5 = m2_cwe_era5 - 0.5 * (m2_na_era5 + m2_ee_era5)

# ------------------------------------------------------------------
# M3: SREX NEU [48–75N, 10W–40E]
# Used in: IPCC AR5/AR6, Shepherd 2014 Nat Geosci
# ------------------------------------------------------------------
M3_domain = (48, 75, -10, 40)
m3_amip = box_mean_amip(lat_a, lon_a, amip_slope, *M3_domain)
m3_era5 = box_mean_era5(lat_e5, lon_e5, era5_slope, *M3_domain)

# ------------------------------------------------------------------
# M4: ERA5-pattern projection (Deser et al. 2020 J. Climate approach)
# Project each model's va250 JJA trend onto ERA5's trend pattern
# Scalar = <model, era5> / <era5, era5>  (over EU EOF domain)
# ------------------------------------------------------------------
# Project domain: same as EOF domain [20-80N, 60W-120E]
la_proj = (lat_a >= 20) & (lat_a <= 80)
lo_min360, lo_max360 = (-60) % 360, 120 % 360   # 300, 120

# Build lon mask for 300–360 U 0–120 (wraps)
lo_proj = (lon_a >= lo_min360) | (lon_a <= lo_max360)

# ERA5 on 1-deg grid for projection (interpolate to AMIP grid)
era5_interp = era5_slope.interp(
    lat=xr.DataArray(lat_a[la_proj], dims="lat"),
    lon=xr.DataArray(lon_a[lo_proj], dims="lon"),
    method="linear"
).values  # (nlat_proj, nlon_proj)

# Convert to m/s/dec for consistency
era5_proj_vals = era5_interp * 10

amip_sub = amip_slope[:, la_proj, :][:, :, lo_proj] * 10  # (141, nlat_proj, nlon_proj)

w2d = np.outer(np.cos(np.deg2rad(lat_a[la_proj])),
               np.ones(lo_proj.sum()))  # (nlat, nlon)

def weighted_dot(a, b, w):
    return np.nansum(a * b * w) / np.nansum(w)

era5_norm2 = weighted_dot(era5_proj_vals, era5_proj_vals, w2d)
m4_amip = np.array([
    weighted_dot(amip_sub[m], era5_proj_vals, w2d) / era5_norm2
    for m in range(amip_sub.shape[0])
])
m4_era5 = float(weighted_dot(era5_proj_vals, era5_proj_vals, w2d) / era5_norm2)
# ERA5 projection onto itself = 1.0 by construction; but in m/s/dec units:
m4_era5_physical = float(weighted_dot(era5_proj_vals, era5_proj_vals, w2d)**0.5)

# ------------------------------------------------------------------
# MDT computation
# ------------------------------------------------------------------
def mdt_stats(trend_vec, era5_val):
    valid = np.isfinite(trend_vec)
    n_valid = valid.sum()
    sig  = float(np.std(trend_vec[valid], ddof=1))
    mdt5 = 1.96 * sig / np.sqrt(5)
    mdt37= 1.96 * sig / np.sqrt(37)
    if abs(era5_val) > 1e-6:
        n_min = int(np.ceil((1.96 * sig / era5_val) ** 2))
    else:
        n_min = 999
    return dict(sigma_int=sig, mdt_n5=mdt5, mdt_n37=mdt37, n_min=n_min, n_amip=n_valid)

rows = []
for name, label, units, amip_vec, era5_val in [
    ("M1", "EU core box [45–70N, 10W–40E]",               "m/s/dec", m1_amip, m1_era5),
    ("M2", "QSW tripole CWE-(NA+EE)/2 [Roldán-Gómez 2026]","m/s/dec", m2_amip, m2_era5),
    ("M3", "SREX NEU [48–75N, 10W–40E]",                   "m/s/dec", m3_amip, m3_era5),
    ("M4", "ERA5-pattern projection [EOF domain]",          "fraction", m4_amip, m4_era5),
]:
    st = mdt_stats(amip_vec, abs(era5_val))
    rows.append({
        "method": name, "label": label, "units": units,
        "era5_trend": round(era5_val, 5),
        **{k: round(v, 5) if isinstance(v, float) else v for k, v in st.items()}
    })

df_mdt = pd.DataFrame(rows)

# Also compute PC1 σ_int from AMIP EOF files
print("Computing PC1 σ_int from AMIP EOF files...")
era5_eof = xr.open_dataset(os.path.join(PLEV_DIR, "va_era5_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc"))
pc1_era5 = era5_eof["pc"].sel(mode=1).values
t_era5 = era5_eof["time"].values.astype(float) - era5_eof["time"].values[0]
era5_pc1_trend = linregress(t_era5, pc1_era5).slope * 10

amip_eof_file = os.path.join(PLEV_DIR, "va_amip_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc")
if os.path.exists(amip_eof_file):
    ds_amip_eof = xr.open_dataset(amip_eof_file)
    # pc: (member_id, mode, time)
    pcs = ds_amip_eof["pc"].sel(mode=1)   # (member_id, time)
    times = ds_amip_eof["time"].values.astype(float) - ds_amip_eof["time"].values[0]
    pc1_slopes = np.array([
        linregress(times, pcs.isel(member_id=m).values).slope * 10
        for m in range(pcs.sizes["member_id"])
    ])
    st_pc1 = mdt_stats(pc1_slopes, abs(era5_pc1_trend))
    rows_pc1 = [{
        "method": "PC1", "label": "PC1 of va250 JJA EOF [20-80N, 60W-120E] (current)",
        "units": "PC units/dec",
        "era5_trend": round(era5_pc1_trend, 5),
        **{k: round(v, 5) if isinstance(v, float) else v for k, v in st_pc1.items()}
    }]
    df_pc1 = pd.DataFrame(rows_pc1)
    df_mdt = pd.concat([df_mdt, df_pc1], ignore_index=True)
else:
    print("  AMIP EOF file not found — skipping PC1 σ_int")

df_mdt.to_csv(OUT_MDT, index=False)
print(f"\nMDT comparison:\n{df_mdt.to_string(index=False)}")

# ------------------------------------------------------------------
# AIMIP model trends for each method
# ------------------------------------------------------------------
print("\nComputing AIMIP model ensemble-mean trends...")

AIMIP_MODELS = {
    "ACE2-ERA5":          "ACE2-ERA5",
    "ArchesWeather-V2":   "ArchesWeather",
    "ArchesWeatherGen-V2":"ArchesWeatherGen",
    "cBottle-1-3":        "cBottle-1-3",
    "MD-1p5":             "MD-1p5",
    "NeuralGCM":          "NeuralGCM",
    "NeuralGCM-HRD":      "NeuralGCM-HRD",
}

def get_model_va_slope(model_key):
    fp = os.path.join(PLEV_DIR, f"va_{model_key}_jja_aimip_trend_clim_1981_2014.nc")
    if not os.path.exists(fp):
        return None, None, None
    ds = xr.open_dataset(fp)
    # plev in Pa; pick 25000 Pa = 250 hPa
    for pname in ("plev", "lev", "level"):
        if pname in ds.dims:
            pvals = ds[pname].values
            target = 25000.0 if pvals.max() > 1100 else 250.0
            idx = int(np.argmin(np.abs(pvals - target)))
            ds = ds.isel({pname: idx})
            break
    lat_name = next((n for n in ("lat", "latitude") if n in ds.coords), "lat")
    lon_name = next((n for n in ("lon", "longitude") if n in ds.coords), "lon")
    lat = ds[lat_name].values
    lon = ds[lon_name].values
    slope = ds["slope"]
    # average over members
    if "member_id" in slope.dims:
        slope = slope.mean("member_id")
    # unstructured (HEALPix etc.) — lat/lon are 1D auxiliary coords over cells
    if lat_name not in slope.dims and len(lat.shape) == 1 and lat.size > 1000:
        # unstructured: slope is (i,), lat/lon are (i,)
        return slope.values, lat, lon   # 1D (ncells,); lat/lon 1D same length
    # structured: force (lat, lon) order
    if lat_name in slope.dims and lon_name in slope.dims:
        arr = slope.transpose(lat_name, lon_name).values
    else:
        arr = slope.values
        if arr.ndim == 2 and arr.shape[0] == len(lon) and arr.shape[1] == len(lat):
            arr = arr.T
    return arr, lat, lon   # 2D (lat, lon) in m/s/yr

def box_mean_unstructured(slope1d, lat, lon, lat_min, lat_max, lon_min, lon_max):
    """Area-weighted box mean for unstructured grids (HEALPix etc.)."""
    lo_min360 = lon_min % 360
    lo_max360 = lon_max % 360
    lon360 = lon % 360
    la_mask = (lat >= lat_min) & (lat <= lat_max)
    if lo_min360 <= lo_max360:
        lo_mask = (lon360 >= lo_min360) & (lon360 <= lo_max360)
    else:
        lo_mask = (lon360 >= lo_min360) | (lon360 <= lo_max360)
    mask = la_mask & lo_mask
    if mask.sum() == 0:
        return np.nan
    w = np.cos(np.deg2rad(lat[mask]))
    return float(np.average(slope1d[mask], weights=w)) * 10

def model_metric(slope_in, lat, lon, method):
    """Compute scalar trend for a slope field (m/s/yr → m/s/dec).
    Handles both structured 2D (lat, lon) and unstructured 1D (ncells,) grids."""
    arr = np.asarray(slope_in)
    unstructured = (arr.ndim == 1)

    if unstructured:
        # 1D unstructured: lat and lon are (ncells,) auxiliary coords
        if method == "M1":
            return box_mean_unstructured(arr, lat, lon, 45, 70, -10, 40)
        elif method == "M2":
            cwe = box_mean_unstructured(arr, lat, lon, 35, 65, -15, 30)
            na  = box_mean_unstructured(arr, lat, lon, 35, 65, -60, -15)
            ee  = box_mean_unstructured(arr, lat, lon, 35, 65, 30, 60)
            return cwe - 0.5 * (na + ee)
        elif method == "M3":
            return box_mean_unstructured(arr, lat, lon, 48, 75, -10, 40)
        elif method == "M4":
            # projection for unstructured: same idea, cell-by-cell
            lo_mask = (lon % 360 >= 300) | (lon % 360 <= 120)
            la_mask = (lat >= 20) & (lat <= 80)
            mask = la_mask & lo_mask
            era5_vals_at_cells = xr.DataArray(
                era5_slope.values * 10,
                dims=["lat", "lon"],
                coords={"lat": era5_slope["lat"].values, "lon": era5_slope["lon"].values}
            ).interp(lat=xr.DataArray(lat[mask], dims="pts"),
                     lon=xr.DataArray(lon[mask] % 360, dims="pts"),
                     method="linear").values
            w = np.cos(np.deg2rad(lat[mask]))
            model_vals = arr[mask] * 10
            en2 = np.nansum(era5_vals_at_cells**2 * w) / np.nansum(w)
            proj = np.nansum(model_vals * era5_vals_at_cells * w) / np.nansum(w)
            return proj / en2
        return np.nan

    # structured 2D (lat, lon)
    if arr.ndim == 2:
        slope3d = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        slope3d = arr
    else:
        return np.nan
    # ascending lat
    if lat[0] > lat[-1]:
        slope3d = slope3d[:, ::-1, :]
        lat = lat[::-1]
    if method == "M1":
        return box_mean_amip(lat, lon, slope3d, 45, 70, -10, 40)[0]
    elif method == "M2":
        cwe = box_mean_amip(lat, lon, slope3d, 35, 65, -15, 30)[0]
        na  = box_mean_amip(lat, lon, slope3d, 35, 65, -60, -15)[0]
        ee  = box_mean_amip(lat, lon, slope3d, 35, 65, 30, 60)[0]
        return cwe - 0.5 * (na + ee)
    elif method == "M3":
        return box_mean_amip(lat, lon, slope3d, 48, 75, -10, 40)[0]
    elif method == "M4":
        la_proj = (lat >= 20) & (lat <= 80)
        lo_proj = (lon >= 300) | (lon <= 120)
        sub = slope3d[:, la_proj, :][:, :, lo_proj] * 10
        era5_interp_m = xr.DataArray(
            era5_slope.values * 10,
            dims=["lat", "lon"],
            coords={"lat": era5_slope["lat"].values, "lon": era5_slope["lon"].values}
        ).interp(
            lat=xr.DataArray(lat[la_proj], dims="lat"),
            lon=xr.DataArray(lon[lo_proj], dims="lon"),
            method="linear"
        ).values
        w2d_m = np.outer(np.cos(np.deg2rad(lat[la_proj])),
                         np.ones(lo_proj.sum()))
        en2 = weighted_dot(era5_interp_m, era5_interp_m, w2d_m)
        return weighted_dot(sub[0], era5_interp_m, w2d_m) / en2
    return np.nan

aimip_rows = []
for disp, key in AIMIP_MODELS.items():
    slope2d, lat_m, lon_m = get_model_va_slope(key)
    if slope2d is None:
        print(f"  {disp}: file not found")
        continue
    row = {"model": disp}
    for mth in ("M1", "M2", "M3", "M4"):
        val = model_metric(slope2d, lat_m, lon_m, mth)
        row[mth] = round(float(val), 5)
    aimip_rows.append(row)

df_aimip = pd.DataFrame(aimip_rows)
df_aimip.to_csv(OUT_AIMIP, index=False)
print(f"\nAIMIP model trends:\n{df_aimip.to_string(index=False)}")

# Print ERA5 row for reference
print(f"\nERA5 trends:")
print(f"  M1 EU core:   {m1_era5:+.3f} m/s/dec")
print(f"  M2 QSW trip:  {m2_era5:+.3f} m/s/dec")
print(f"  M3 SREX NEU:  {m3_era5:+.3f} m/s/dec")
print(f"  M4 proj:      {m4_era5:+.4f} (1.0 = ERA5 itself)")
