#!/usr/bin/env python
"""
compute_ace2_benchmark_table.py

Ensemble-mean trends for 8 atmospheric benchmarks across:
  ERA5 | ace2_37 (full forcing, 37 members) | ace2_fixed (fixed CO2) | ACE2-ERA5 (AIMIP, 5 members)

Ratios: fixed/ace2_37, AIMIP/ace2_37, ace2_37/ERA5, fixed/ERA5, AIMIP/ERA5
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress

warnings.filterwarnings("ignore")

BASE_AIMIP = os.path.join(paths.AIMIP_DIR, "data")
BASE_CTB   = os.path.join(paths.CTB_DIR, "data")
OUT_CSV    = os.path.join(BASE_CTB, "ace2_benchmark_trends.csv")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def lintrend_per_decade(ts):
    """OLS slope in units/decade; masks fill values (< 200 K or exactly 0)."""
    ts = np.asarray(ts, dtype=float)
    valid = np.isfinite(ts) & (ts > 100.0)   # screens fill values like 0 or 92
    if valid.sum() < 4:
        return np.nan
    x = np.where(valid)[0].astype(float)
    y = ts[valid]
    return linregress(x, y).slope * 10.0   # per step → per decade


def trop_mean_da(da, lat_name='lat', lat1=-20, lat2=20):
    """Cosine-weighted tropical mean, handling both ascending and descending lat."""
    lat = da[lat_name].values
    mask = (lat >= lat1) & (lat <= lat2)
    if mask.sum() == 0:
        return np.nan * np.ones(da.shape[:-1])
    w = np.cos(np.deg2rad(lat[mask]))
    vals = da.values[..., mask]    # last dim is lat after squeeze
    return np.average(vals, axis=-1, weights=w)


def lev_select_dim(ds, target_hPa, lev_dim=None):
    """Select nearest pressure DIMENSION; skip scalar coords. Returns DataArray."""
    if lev_dim is None:
        for name in ('lev_p', 'plev', 'lev', 'level', 'pressure'):
            if name in ds.dims:   # must be a dim, not just a scalar coord
                lev_dim = name
                break
    if lev_dim is None:
        return None, None
    vals = ds[lev_dim].values
    target = target_hPa * 100.0 if vals.max() > 1100 else float(target_hPa)
    idx = int(np.argmin(np.abs(vals - target)))
    return ds.isel({lev_dim: idx}), float(vals[idx])


def _slope_trop_ensmean(ds, lev_hPa):
    """
    From a trend_clim ds (lev x lat [x lon] [x member_id]), return
    ensemble-mean tropical-mean slope at lev_hPa in K/yr.
    """
    sub, lev_found = lev_select_dim(ds, lev_hPa)
    if sub is None:
        return np.nan
    slope = sub['slope']
    # zonal mean if lon present
    if 'lon' in slope.dims:
        slope = slope.mean('lon')
    # lat name
    lat_name = next((c for c in ('lat', 'latitude') if c in slope.dims), None)
    if lat_name is None:
        return np.nan
    # tropical mean — handle N→S and S→N lat
    lat = slope[lat_name].values
    mask = (lat >= -20) & (lat <= 20)
    w = np.cos(np.deg2rad(lat[mask]))
    vals = slope.values[..., mask] if slope.dims[-1] == lat_name else slope.values[mask]
    trop = np.average(vals, axis=-1, weights=w)   # shape (member_id,) or scalar
    return float(np.nanmean(trop))


# ---------------------------------------------------------------------------
# 1. Land warming (K / decade, 1981-2020, using pre-computed land_mean)
# ---------------------------------------------------------------------------

def metric_land_warming():
    rows = {}
    sources = {
        'era5':       f"{BASE_AIMIP}/surface_trends/tas_era5_annual_timeseries_1981_2020.nc",
        'ace2_37':    f"{BASE_AIMIP}/surface_trends/tas_ace2_37_annual_timeseries_1981_2020.nc",
        'ace2_fixed': f"{BASE_AIMIP}/surface_trends/tas_ace2_annual_timeseries_1981_2020.nc",
        'ACE2-ERA5':  f"{BASE_AIMIP}/surface_trends/tas_ACE2-ERA5_annual_aimip_timeseries_1981_2020.nc",
    }
    for label, fname in sources.items():
        if not os.path.exists(fname):
            rows[label] = np.nan
            continue
        try:
            ds = xr.open_dataset(fname)
            # Crop to the desired period; this eliminates end-of-series fill values
            lm = ds['land_mean'].sel(time=slice(1981, 2020)).values
            lm = np.atleast_2d(lm)   # → (N, time)
            slopes = []
            for i in range(lm.shape[0]):
                ts = lm[i]
                valid = np.isfinite(ts) & (ts > 100.0)
                if valid.sum() > 4:
                    x = np.arange(valid.sum(), dtype=float)
                    slopes.append(linregress(x, ts[valid]).slope * 10.0)
            rows[label] = float(np.nanmean(slopes)) if slopes else np.nan
        except Exception as e:
            print(f"  [warn] land {label}: {e}")
            rows[label] = np.nan
    return rows


# ---------------------------------------------------------------------------
# 2-4. Tropical ta at 250, 850, 50 hPa (K / decade)
# ace2_37: DJF + JJA average from CTB seasonal files, 1981-2014
# others: annual trend_clim files, 1981-2014
# ---------------------------------------------------------------------------

def metric_ta(lev_hPa):
    rows = {}

    # ace2_37: average DJF and JJA seasonal trend_clim (no annual file)
    vals = []
    for season in ('djf', 'jja'):
        fname = f"{BASE_CTB}/plev_trends/ta_ace2_37_{season}_trend_clim_1981_2014.nc"
        if os.path.exists(fname):
            try:
                v = _slope_trop_ensmean(xr.open_dataset(fname), lev_hPa)
                if np.isfinite(v):
                    vals.append(v)
            except Exception as e:
                print(f"  [warn] ta ace2_37 {season} {lev_hPa}hPa: {e}")
    rows['ace2_37'] = float(np.nanmean(vals)) * 10 if vals else np.nan  # K/yr → K/decade

    # ace2_fixed: annual CTB file is all-NaN; use DJF+JJA from BASE_AIMIP (already zonally avg'd)
    vals_fx = []
    for season in ('djf', 'jja'):
        fname = f"{BASE_AIMIP}/main_trends/ta_ace2_fixed_{season}_trend_clim_1981_2014.nc"
        if os.path.exists(fname):
            try:
                v = _slope_trop_ensmean(xr.open_dataset(fname), lev_hPa)
                if np.isfinite(v):
                    vals_fx.append(v)
            except Exception as e:
                print(f"  [warn] ta ace2_fixed {season} {lev_hPa}hPa: {e}")
    rows['ace2_fixed'] = float(np.nanmean(vals_fx)) * 10 if vals_fx else np.nan

    # ERA5: annual, CTB (plev in Pa, lat N→S, has lon)
    fname = f"{BASE_CTB}/plev_trends/ta_era5_annual_trend_clim_1981_2014.nc"
    if os.path.exists(fname):
        try:
            rows['era5'] = _slope_trop_ensmean(xr.open_dataset(fname), lev_hPa) * 10
        except Exception as e:
            print(f"  [warn] ta era5 {lev_hPa}hPa: {e}")
            rows['era5'] = np.nan
    else:
        rows['era5'] = np.nan

    # ACE2-ERA5 (AIMIP): annual, aimip main_trends
    fname = f"{BASE_AIMIP}/main_trends/ta_ACE2-ERA5_ann_aimip_trend_clim_1981_2014.nc"
    if os.path.exists(fname):
        try:
            rows['ACE2-ERA5'] = _slope_trop_ensmean(xr.open_dataset(fname), lev_hPa) * 10
        except Exception as e:
            print(f"  [warn] ta ACE2-ERA5 {lev_hPa}hPa: {e}")
            rows['ACE2-ERA5'] = np.nan
    else:
        rows['ACE2-ERA5'] = np.nan

    return rows


# ---------------------------------------------------------------------------
# 5. Tropical hus at 850 hPa (g kg⁻¹ / decade, 1981-2014)
# ---------------------------------------------------------------------------

def metric_hus():
    rows = {}
    sources = {
        'era5':       f"{BASE_AIMIP}/main_trends/hus_era5_ann_trend_clim_1981_2014.nc",
        'ace2_37':    f"{BASE_AIMIP}/main_trends/hus_ace2_37_ann_trend_clim_1981_2014.nc",
        'ace2_fixed': f"{BASE_AIMIP}/main_trends/hus_ACE2-fixed_ann_aimip_trend_clim_1981_2014.nc",
        'ACE2-ERA5':  f"{BASE_AIMIP}/main_trends/hus_ACE2-ERA5_ann_aimip_trend_clim_1981_2014.nc",
    }
    for label, fname in sources.items():
        if not os.path.exists(fname):
            rows[label] = np.nan
            continue
        try:
            val = _slope_trop_ensmean(xr.open_dataset(fname), 850)
            rows[label] = val * 1e3 * 10   # kg/kg/yr → g/kg/decade
        except Exception as e:
            print(f"  [warn] hus {label}: {e}")
            rows[label] = np.nan
    return rows


# ---------------------------------------------------------------------------
# 6. DJF SH jet shift — box shear (50–60°S) minus (30–40°S) at 450–550 hPa
# Matches scatter plot panel c domain_cfg exactly.
# Units: m/s/decade (slope in m/s/yr × 10).
# ---------------------------------------------------------------------------

def _box_shear(ds, lat1, lat2, lev_range_hPa):
    """
    Weighted-mean zonal wind over lat1 minus lat2, vertically averaged over
    lev_range_hPa.  Handles any combination of coordinate names and Pa/hPa units.
    Returns per-member array (or scalar for single-member datasets).
    """
    slope = ds['slope']
    # Zonal mean if lon present
    for lon_name in ('lon', 'longitude'):
        if lon_name in slope.dims:
            slope = slope.mean(lon_name)

    # Identify lat and lev coordinate names
    lat_name = next((c for c in slope.dims if 'lat' in c.lower()), None)
    lev_name = next((c for c in slope.dims if c in ('lev_p', 'plev', 'lev', 'level', 'pressure')), None)
    if lat_name is None or lev_name is None:
        return np.nan

    # Sort both coords ascending
    slope = slope.sortby(lat_name).sortby(lev_name)

    # Convert lev to hPa if in Pa
    lev = slope[lev_name].values.copy()
    if lev.max() > 2000:
        lev = lev / 100.0
        slope = slope.assign_coords({lev_name: lev})

    def _band_mean(la, lb):
        band = slope.sel({lat_name: slice(la, lb),
                          lev_name: slice(lev_range_hPa[0], lev_range_hPa[1])})
        w = np.cos(np.deg2rad(band[lat_name].values))
        # Average over lat then over lev; handle member_id if present
        wm = band.weighted(xr.DataArray(w, dims=[lat_name])).mean(lat_name)
        return float(wm.mean(lev_name).mean())   # collapse lev, then ensemble mean

    return _band_mean(*lat1) - _band_mean(*lat2)


def metric_jet_shift():
    """
    SH DJF jet metric matching scatter plot panel c:
      (ua at 50–60°S) − (ua at 30–40°S), 450–550 hPa average, m/s/decade.
    Positive = stronger shear (poleward-flank wind stronger relative to equatorward flank).
    """
    rows = {}
    sources = {
        'era5':       f"{BASE_AIMIP}/main_trends/ua_era5_djf_trend_clim_1981_2020.nc",
        'ace2_37':    f"{BASE_AIMIP}/main_trends/ua_ace2_37_djf_trend_clim_1981_2020.nc",
        'ace2_fixed': f"{BASE_AIMIP}/main_trends/ua_ace2_fixed_djf_trend_clim_1981_2020.nc",
        'ACE2-ERA5':  f"{BASE_AIMIP}/main_trends/ua_ACE2-ERA5_djf_aimip_trend_clim_1981_2020.nc",
    }
    lat1 = (-60, -50)   # poleward band (SH)
    lat2 = (-40, -30)   # equatorward band
    lev  = (450, 550)   # hPa

    for label, fname in sources.items():
        if not os.path.exists(fname):
            rows[label] = np.nan
            continue
        try:
            val = _box_shear(xr.open_dataset(fname), lat1, lat2, lev)
            rows[label] = float(val) * 10   # m/s/yr → m/s/decade
        except Exception as e:
            print(f"  [warn] jet {label}: {e}")
            rows[label] = np.nan
    return rows


# ---------------------------------------------------------------------------
# 7. Europe va PC1 trend (PC units / decade, JJA 1981-2014)
# Each member has its own EOF; trend computed per member then ensemble-averaged.
# ERA5: single PC, no member dim.
# ACE2-ERA5 AIMIP: no file → NaN.
# ---------------------------------------------------------------------------

def metric_vwind_pc1():
    """
    PC trends in σ/decade (normalized by own PC1 std) so they are comparable
    across datasets with different EOF normalizations.
    Note: each dataset's EOF is computed independently, so the underlying patterns
    may differ. Sign ambiguity is possible (EOF sign is arbitrary).
    """
    rows = {}
    sources = {
        'era5':       f"{BASE_CTB}/plev_trends/va_era5_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc",
        'ace2_37':    f"{BASE_CTB}/plev_trends/va_ace2_37_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc",
        'ace2_fixed': f"{BASE_CTB}/plev_trends/va_ace2_fixed_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc",
        'ACE2-ERA5':  None,
    }
    for label, fname in sources.items():
        if fname is None or not os.path.exists(fname):
            rows[label] = np.nan
            continue
        try:
            ds = xr.open_dataset(fname)
            pc = ds['pc']
            if 'member_id' in pc.dims:
                pc1 = pc.isel(mode=0).values   # (member_id, time)
                slopes = []
                for m in range(pc1.shape[0]):
                    ts = pc1[m]
                    pc_std = ts.std()
                    if pc_std > 0:
                        slopes.append(lintrend_per_decade(ts) / pc_std)
                rows[label] = float(np.nanmean(slopes)) if slopes else np.nan
            else:
                pc1 = pc.isel(mode=0).values   # (time,)
                pc_std = pc1.std()
                rows[label] = lintrend_per_decade(pc1) / pc_std if pc_std > 0 else np.nan
        except Exception as e:
            print(f"  [warn] vwind pc1 {label}: {e}")
            rows[label] = np.nan
    return rows


# ---------------------------------------------------------------------------
# 8. ESWJ u200 box-mean trend (m s⁻¹ / decade)
# Pre-computed ensemble means from eswj_skill_scorecard.csv (period 1979-2014).
# ---------------------------------------------------------------------------

def metric_eswj():
    csv = f"{BASE_CTB}/eswj_skill_scorecard.csv"
    if not os.path.exists(csv):
        return {k: np.nan for k in ('era5', 'ace2_37', 'ace2_fixed', 'ACE2-ERA5')}
    df = pd.read_csv(csv)
    mask = (df['plev_hpa'] == 200) & (df['period'] == '1979-2014') & (df['member_kind'] == 'ensemble_mean')
    sub = df[mask].set_index('dataset')
    rows = {}
    for label, key in [('era5','era5'), ('ace2_37','ace2_37'), ('ace2_fixed','ace2_fixed'), ('ACE2-ERA5','ACE2-ERA5')]:
        rows[label] = float(sub.loc[key, 'eswj_trend']) if key in sub.index else np.nan
    return rows


def metric_eswj_amip():
    """ESWJ ensemble-mean trend for AMIP and AMIP-piForcing from scorecard CSV."""
    csv = f"{BASE_CTB}/eswj_skill_scorecard.csv"
    if not os.path.exists(csv):
        return {'amip': np.nan, 'amip_pif': np.nan}
    df = pd.read_csv(csv)
    mask = (df['plev_hpa'] == 200) & (df['period'] == '1979-2014') & (df['member_kind'] == 'ensemble_mean')
    sub = df[mask].set_index('dataset')
    return {
        'amip':     float(sub.loc['amip',           'eswj_trend']) if 'amip'           in sub.index else np.nan,
        'amip_pif': float(sub.loc['amip_piforcing', 'eswj_trend']) if 'amip_piforcing' in sub.index else np.nan,
    }


def metric_land_warming_amip():
    """Land warming for AMIP (129-member) and AMIP-piForcing (9-member); 1981-2014 for both."""
    rows = {}
    sources = {
        'amip':     f"{BASE_AIMIP}/surface_trends/tas_amip_annual_timeseries_1981_2020.nc",
        'amip_pif': f"{BASE_AIMIP}/surface_trends/tas_amip_piForcing_annual_timeseries_1981_2020.nc",
    }
    for label, fname in sources.items():
        if not os.path.exists(fname):
            rows[label] = np.nan
            continue
        try:
            ds = xr.open_dataset(fname)
            lm = ds['land_mean'].sel(time=slice(1981, 2014)).values   # (N_members, 34yr)
            lm = np.atleast_2d(lm)
            slopes = []
            for i in range(lm.shape[0]):
                ts = lm[i]
                valid = np.isfinite(ts) & (ts > 100.0)
                if valid.sum() > 4:
                    x = np.arange(valid.sum(), dtype=float)
                    slopes.append(linregress(x, ts[valid]).slope * 10.0)
            rows[label] = float(np.nanmean(slopes)) if slopes else np.nan
        except Exception as e:
            print(f"  [warn] land amip {label}: {e}")
            rows[label] = np.nan
    return rows


def metric_ta_amip(lev_hPa):
    """
    Tropical ta trend for AMIP and AMIP-piForcing.
    AMIP: DJF+JJA ensemble-mean files from main_trends (1981-2020, no member_id).
    piForcing: DJF+JJA member files from CTB (1981-2014, member_id=9).
    Period mismatch is noted but the ratio pif/amip is still informative.
    """
    rows = {}
    # AMIP: ensemble-mean files already (no member_id dim)
    vals_amip = []
    for season in ('djf', 'jja'):
        fname = f"{BASE_AIMIP}/main_trends/ta_amip_{season}_trend_clim_1981_2020.nc"
        if os.path.exists(fname):
            try:
                v = _slope_trop_ensmean(xr.open_dataset(fname), lev_hPa)
                if np.isfinite(v):
                    vals_amip.append(v)
            except Exception as e:
                print(f"  [warn] ta amip {season} {lev_hPa}hPa: {e}")
    rows['amip'] = float(np.nanmean(vals_amip)) * 10 if vals_amip else np.nan

    # piForcing: member_id=9 files from CTB (1981-2014, plev in Pa)
    vals_pif = []
    for season in ('djf', 'jja'):
        fname = f"{BASE_CTB}/plev_trends/ta_amip_piforcing_{season}_trend_clim_1981_2014.nc"
        if os.path.exists(fname):
            try:
                v = _slope_trop_ensmean(xr.open_dataset(fname), lev_hPa)
                if np.isfinite(v):
                    vals_pif.append(v)
            except Exception as e:
                print(f"  [warn] ta amip_pif {season} {lev_hPa}hPa: {e}")
    rows['amip_pif'] = float(np.nanmean(vals_pif)) * 10 if vals_pif else np.nan
    return rows


def metric_hus_amip():
    """Tropical hus 850 hPa trend for AMIP (35-member) and piForcing (7-member); annual 1981-2014."""
    rows = {}
    sources = {
        'amip':     f"{BASE_AIMIP}/main_trends/hus_amip_ann_trend_clim_1981_2014.nc",
        'amip_pif': f"{BASE_AIMIP}/main_trends/hus_amip_piforcing_ann_trend_clim_1981_2014.nc",
    }
    for label, fname in sources.items():
        if not os.path.exists(fname):
            rows[label] = np.nan
            continue
        try:
            val = _slope_trop_ensmean(xr.open_dataset(fname), 850)
            rows[label] = val * 1e3 * 10   # kg/kg/yr → g/kg/decade
        except Exception as e:
            print(f"  [warn] hus amip {label}: {e}")
            rows[label] = np.nan
    return rows


def metric_jet_amip():
    """
    DJF SH jet box shear for AMIP; piForcing NaN (no multi-level ua file available).
    AMIP: ensemble-mean from main_trends (no member_id, no lon, plev in hPa).
    """
    rows = {'amip': np.nan, 'amip_pif': np.nan}
    fname = f"{BASE_AIMIP}/main_trends/ua_amip_djf_trend_clim_1981_2020.nc"
    if os.path.exists(fname):
        try:
            val = _box_shear(xr.open_dataset(fname), (-60, -50), (-40, -30), (450, 550))
            rows['amip'] = float(val) * 10
        except Exception as e:
            print(f"  [warn] jet amip: {e}")
    return rows


def metric_vwind_pc1_amip():
    """EU va PC1 trend for AMIP (121-member) and piForcing (8-member); JJA 1981-2014."""
    rows = {}
    sources = {
        'amip':     f"{BASE_CTB}/plev_trends/va_amip_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc",
        'amip_pif': f"{BASE_CTB}/plev_trends/va_amip_piforcing_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc",
    }
    for label, fname in sources.items():
        if fname is None or not os.path.exists(fname):
            rows[label] = np.nan
            continue
        try:
            ds = xr.open_dataset(fname)
            pc = ds['pc']
            if 'member_id' in pc.dims:
                pc1 = pc.isel(mode=0).values   # (member_id, time)
                slopes = []
                for m in range(pc1.shape[0]):
                    ts = pc1[m]
                    pc_std = ts.std()
                    if pc_std > 0:
                        slopes.append(lintrend_per_decade(ts) / pc_std)
                rows[label] = float(np.nanmean(slopes)) if slopes else np.nan
            else:
                pc1 = pc.isel(mode=0).values
                pc_std = pc1.std()
                rows[label] = lintrend_per_decade(pc1) / pc_std if pc_std > 0 else np.nan
        except Exception as e:
            print(f"  [warn] vwind pc1 amip {label}: {e}")
            rows[label] = np.nan
    return rows


def metric_eswj_skill():
    csv = f"{BASE_CTB}/eswj_skill_scorecard.csv"
    if not os.path.exists(csv):
        return []
    df = pd.read_csv(csv)
    mask = (df['plev_hpa'] == 200) & (df['period'] == '1979-2014') & (df['member_kind'] == 'ensemble_mean')
    sub = df[mask].set_index('dataset')
    skill_rows = []
    # Trend row first, then spatial skill metrics
    for metric, col in [('u250 trend (m/s/dec)', 'eswj_trend'),
                        ('Pattern r (box)', 'pattern_r_box'),
                        ('cRMSE (box, m/s/dec)', 'crmse_box'),
                        ('Std ratio (box)', 'std_ratio_box')]:
        row = {'Metric': metric}
        for label, key in [('era5','era5'), ('ace2_37','ace2_37'), ('ace2_fixed','ace2_fixed'), ('ACE2-ERA5','ACE2-ERA5')]:
            row[label] = float(sub.loc[key, col]) if (key in sub.index and col in sub.columns) else np.nan
        skill_rows.append(row)
    return skill_rows


# ---------------------------------------------------------------------------
# Minimum-detectable trend (MDT) from ace2_37 37-member internal variability
# σ_int = std of per-member 34-yr trends across the 37 members
# MDT(n) = 1.96 × σ_int / √n
# ---------------------------------------------------------------------------

def _per_member_trop_slopes(fname, lev_hPa, unit_factor=1.0):
    """Per-member tropical-mean slope at lev_hPa; returns shape (N,) × unit_factor."""
    ds = xr.open_dataset(fname)
    sub, _ = lev_select_dim(ds, lev_hPa)
    if sub is None:
        return np.array([np.nan])
    slope = sub['slope']
    lat_name = next((c for c in slope.dims if 'lat' in c.lower()), None)
    if lat_name is None:
        return np.array([np.nan])
    slope = slope.sortby(lat_name)
    lat = slope[lat_name].values
    mask = (lat >= -20) & (lat <= 20)
    w = np.cos(np.deg2rad(lat[mask]))
    if 'member_id' in slope.dims:
        out = []
        for m in range(slope.shape[0]):
            vals = slope.values[m, mask] if slope.dims[-1] == lat_name else slope.values[m][mask]
            out.append(float(np.average(vals, weights=w)))
        return np.array(out) * unit_factor
    vals = slope.values[..., mask] if slope.dims[-1] == lat_name else slope.values[mask]
    return np.array([float(np.nanmean(np.average(vals, axis=-1, weights=w)))]) * unit_factor


def _per_member_box_shear(fname, lat1, lat2, lev_range_hPa, unit_factor=1.0):
    """Per-member box-shear (lat1 minus lat2, lev_range_hPa mean); returns shape (N,)."""
    ds = xr.open_dataset(fname)
    slope = ds['slope']
    for lon_name in ('lon', 'longitude'):
        if lon_name in slope.dims:
            slope = slope.mean(lon_name)
    lat_name = next((c for c in slope.dims if 'lat' in c.lower()), None)
    lev_name = next((c for c in slope.dims if c in ('lev_p','plev','lev','level','pressure')), None)
    if lat_name is None or lev_name is None:
        return np.array([np.nan])
    slope = slope.sortby(lat_name).sortby(lev_name)
    lev = slope[lev_name].values.copy()
    if lev.max() > 2000:
        lev = lev / 100.0
        slope = slope.assign_coords({lev_name: lev})
    lev_mask = (lev >= lev_range_hPa[0]) & (lev <= lev_range_hPa[1])
    lat = slope[lat_name].values
    m1 = (lat >= lat1[0]) & (lat <= lat1[1])
    m2 = (lat >= lat2[0]) & (lat <= lat2[1])
    w1 = np.cos(np.deg2rad(lat[m1]))
    w2 = np.cos(np.deg2rad(lat[m2]))
    if 'member_id' in slope.dims:
        out = []
        for mem in range(slope.shape[0]):
            slab = slope.values[mem]          # (lev, lat) after sortby
            b1 = np.average(np.average(slab[np.ix_(lev_mask, m1)], axis=1, weights=w1))
            b2 = np.average(np.average(slab[np.ix_(lev_mask, m2)], axis=1, weights=w2))
            out.append(float(b1 - b2))
        return np.array(out) * unit_factor
    slab = slope.values   # (lev, lat)
    b1 = np.average(np.average(slab[np.ix_(lev_mask, m1)], axis=1, weights=w1))
    b2 = np.average(np.average(slab[np.ix_(lev_mask, m2)], axis=1, weights=w2))
    return np.array([float(b1 - b2)]) * unit_factor


def compute_sigma_int():
    """
    Return dict mapping metric short-name → (sigma_int, units) using ace2_37
    37-member spread of per-member trends.
    """
    sigs = {}

    # 1. Land warming (K/decade)
    fname = f"{BASE_AIMIP}/surface_trends/tas_ace2_37_annual_timeseries_1981_2020.nc"
    ds = xr.open_dataset(fname)
    lm = ds['land_mean'].sel(time=slice(1981, 2020)).values   # (37, 40)
    slopes = [lintrend_per_decade(lm[i]) for i in range(lm.shape[0])]
    sigs['land'] = np.nanstd(slopes, ddof=1)

    # 2-4. ta at 250, 850, 50 hPa (K/decade) — average DJF + JJA per member
    for lev_hPa in (250, 850, 50):
        per_m = []
        for season in ('djf', 'jja'):
            fname = f"{BASE_CTB}/plev_trends/ta_ace2_37_{season}_trend_clim_1981_2014.nc"
            per_m.append(_per_member_trop_slopes(fname, lev_hPa))
        # per_m[0] and per_m[1] are both shape (37,) in K/yr; average seasons then × 10
        avg = (per_m[0] + per_m[1]) / 2.0 * 10   # K/decade
        sigs[f'ta_{lev_hPa}'] = np.nanstd(avg, ddof=1)

    # 5. hus 850 hPa (g/kg/decade)
    fname = f"{BASE_AIMIP}/main_trends/hus_ace2_37_ann_trend_clim_1981_2014.nc"
    per_m = _per_member_trop_slopes(fname, 850, unit_factor=1e3 * 10)  # kg/kg/yr → g/kg/dec
    sigs['hus'] = np.nanstd(per_m, ddof=1)

    # 6. DJF SH jet box shear (m/s/decade)
    fname = f"{BASE_AIMIP}/main_trends/ua_ace2_37_djf_trend_clim_1981_2020.nc"
    per_m = _per_member_box_shear(fname, (-60,-50), (-40,-30), (450,550), unit_factor=10)
    sigs['jet'] = np.nanstd(per_m, ddof=1)

    # 7. EU va PC1 trend/σ — σ_int from per-member PC1 trend/std
    fname = f"{BASE_CTB}/plev_trends/va_ace2_37_jja_europe_vwind_eofs_1981_2014_eofs_pcs.nc"
    ds = xr.open_dataset(fname)
    pc1 = ds['pc'].isel(mode=0).values   # (37, time)
    slopes_norm = []
    for m in range(pc1.shape[0]):
        ts = pc1[m]
        pc_std = ts.std()
        if pc_std > 0:
            slopes_norm.append(lintrend_per_decade(ts) / pc_std)
    sigs['va_pc1'] = np.nanstd(slopes_norm, ddof=1)

    # 8. ESWJ u200 (m/s/decade) — per-member rows from scorecard CSV
    csv = f"{BASE_CTB}/eswj_skill_scorecard.csv"
    df = pd.read_csv(csv)
    mask = ((df['dataset'] == 'ace2_37') & (df['plev_hpa'] == 200) &
            (df['period'] == '1979-2014') & (df['member_kind'] == 'member'))
    per_m = df[mask]['eswj_trend'].values   # already in m/s/decade
    sigs['eswj'] = np.nanstd(per_m, ddof=1)

    return sigs


def compute_sigma_int_ngcm():
    """σ_int from NeuralGCM 37-member spread — cross-check against ACE2.
    Returns dict keyed by same names as compute_sigma_int(); NaN where files unavailable.
    NeuralGCM itrend files have dims (member_id, level, latitude), level in hPa, no lon dim.
    """
    sigs = {}
    BASE_NG = f"{BASE_AIMIP}/main_trends"
    BASE_NG_CTB = f"{BASE_CTB}/plev_trends"

    # ta at 250, 850, 50 hPa — annual itrend (member_id: 37, level: hPa, latitude: S→N)
    fname_ta = f"{BASE_NG}/ta_ngcm_itrend.nc"
    for lev_hPa in (250, 850, 50):
        per_m = _per_member_trop_slopes(fname_ta, lev_hPa, unit_factor=10.0)  # K/yr → K/dec
        sigs[f'ta_{lev_hPa}'] = np.nanstd(per_m, ddof=1) if len(per_m) > 1 else np.nan

    # hus 850 hPa (member_id: 37, plev: hPa, lat: S→N)
    fname_hus = f"{BASE_NG}/hus_NeuralGCM37_ann_aimip_trend_clim_1981_2014.nc"
    per_m = _per_member_trop_slopes(fname_hus, 850, unit_factor=1e3 * 10)  # kg/kg/yr → g/kg/dec
    sigs['hus'] = np.nanstd(per_m, ddof=1) if len(per_m) > 1 else np.nan

    # DJF SH jet box shear (member_id: 37, level: hPa, latitude: S→N)
    fname_ua = f"{BASE_NG}/ua_ngcm_djf_itrend_1981_2020.nc"
    per_m = _per_member_box_shear(fname_ua, (-60, -50), (-40, -30), (450, 550), unit_factor=10)
    sigs['jet'] = np.nanstd(per_m, ddof=1) if len(per_m) > 1 else np.nan

    # ESWJ u200 — per-member rows from scorecard CSV (ngcm, plev_hpa=200, 1979-2014)
    csv = f"{BASE_CTB}/eswj_skill_scorecard.csv"
    df = pd.read_csv(csv)
    mask = ((df['dataset'] == 'ngcm') & (df['plev_hpa'] == 200) &
            (df['period'] == '1979-2014') & (df['member_kind'] == 'member'))
    per_m = df[mask]['eswj_trend'].values
    sigs['eswj'] = np.nanstd(per_m, ddof=1) if len(per_m) > 1 else np.nan

    # land and va_pc1: no pre-computed NeuralGCM per-member files available
    sigs['land']   = np.nan
    sigs['va_pc1'] = np.nan

    return sigs


def mdt_table(df_trends):
    """
    Compute σ_int and MDT(n=5, n=37) for each row in df_trends.
    Cross-checks ACE2 σ_int against NeuralGCM37 σ_int; uses the larger (conservative) value
    for MDT and n_min.  NaN where NeuralGCM files are unavailable.
    """
    sigs_ace2 = compute_sigma_int()
    sigs_ngcm = compute_sigma_int_ngcm()

    # Map metric rows → sigma keys (order matches compute_all add() calls)
    metric_keys = ['land', 'ta_250', 'ta_850', 'ta_50', 'hus', 'jet', 'va_pc1', 'eswj']
    # ta_50 excluded: ACE2/NeuralGCM σ_int differ by 6× (ACE2 under-dispersive in stratosphere)
    skip_mdt = {'ta_50'}

    rows = []
    for key, (_, row) in zip(metric_keys, df_trends.iterrows()):
        if key in skip_mdt:
            sig_a, sig_n, sig = np.nan, np.nan, np.nan
        else:
            sig_a = sigs_ace2.get(key, np.nan)
            sig_n = sigs_ngcm.get(key, np.nan)
            # Use the larger σ_int (conservative MDT); fall back to whichever is available
            sig = float(np.nanmax([sig_a, sig_n])) if (np.isfinite(sig_a) or np.isfinite(sig_n)) else np.nan
        mdt37 = 1.96 * sig / np.sqrt(37) if np.isfinite(sig) else np.nan
        mdt5  = 1.96 * sig / np.sqrt(5)  if np.isfinite(sig) else np.nan
        trend37 = row['ace2_37']
        if np.isfinite(sig) and np.isfinite(trend37) and abs(trend37) > 0:
            n_min = int(np.ceil((1.96 * sig / abs(trend37)) ** 2))
        else:
            n_min = np.nan
        rows.append({
            'Metric':        row['Metric'],
            'Units':         row['Units'],
            'σ_int(ACE2)':   sig_a,
            'σ_int(NGCM)':   sig_n,
            'σ_int(max)':    sig,
            'MDT(n=37)':     mdt37,
            'MDT(n=5)':      mdt5,
            'ace2_37 trend': trend37,
            'n=37 ok':       '✓' if np.isfinite(mdt37) and abs(trend37) > mdt37 else '✗',
            'n=5 ok':        '✓' if np.isfinite(mdt5)  and abs(trend37) > mdt5  else '✗',
            'n_min':         n_min,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Build and print table
# ---------------------------------------------------------------------------

def compute_all():
    print("Computing benchmark trends...")
    DATASETS = ('era5', 'ace2_37', 'ace2_fixed', 'ACE2-ERA5', 'amip', 'amip_pif')

    metrics = []

    def add(name, units, data):
        row = {'Metric': name, 'Units': units}
        for d in DATASETS:
            row[d] = data.get(d, np.nan)
        metrics.append(row)

    print("  1. Land warming...")
    d = metric_land_warming(); d.update(metric_land_warming_amip())
    add('Land warming (land mean, ~1981-2020)', 'K/dec', d)

    print("  2. Tropical 250 hPa warming...")
    d = metric_ta(250); d.update(metric_ta_amip(250))
    add('Trop ta 250 hPa (ann, 1981-2014)', 'K/dec', d)

    print("  3. Tropical 850 hPa warming...")
    d = metric_ta(850); d.update(metric_ta_amip(850))
    add('Trop ta 850 hPa (ann, 1981-2014)', 'K/dec', d)

    print("  4. Stratospheric cooling 50 hPa...")
    d = metric_ta(50); d.update(metric_ta_amip(50))
    add('Trop ta 50 hPa (ann, 1981-2014)', 'K/dec', d)

    print("  5. Tropical hus 850 hPa...")
    d = metric_hus(); d.update(metric_hus_amip())
    add('Trop hus 850 hPa (ann, 1981-2014)', 'g/kg/dec', d)

    print("  6. DJF SH jet latitude shift...")
    d = metric_jet_shift(); d.update(metric_jet_amip())
    add('DJF SH jet (50-60S)-(30-40S) 500hPa (1981-2020)', 'm/s/dec', d)

    print("  7. Europe va PC1 trend...")
    d = metric_vwind_pc1(); d.update(metric_vwind_pc1_amip())
    add('EU va PC1 (JJA, 1981-2014; trend/σ)', 'σ/dec', d)

    print("  8. ESWJ u200 trend...")
    d = metric_eswj(); d.update(metric_eswj_amip())
    add('ESWJ u200 (JJA, 1979-2014)', 'm/s/dec', d)

    df = pd.DataFrame(metrics)

    # Ratios
    df['fixed/37']     = df['ace2_fixed'] / df['ace2_37']
    df['AIMIP/37']     = df['ACE2-ERA5']  / df['ace2_37']
    df['37/ERA5']      = df['ace2_37']    / df['era5']
    df['fixed/ERA5']   = df['ace2_fixed'] / df['era5']
    df['AIMIP/ERA5']   = df['ACE2-ERA5']  / df['era5']
    df['pif/amip']     = df['amip_pif']   / df['amip']

    fmt4 = '{:.4f}'.format
    fmt3 = '{:.3f}'.format

    trend_cols = ['Metric', 'Units', 'era5', 'ace2_37', 'ace2_fixed', 'ACE2-ERA5', 'amip', 'amip_pif', '37/ERA5']
    ratio_cols = ['Metric', 'fixed/37', 'AIMIP/37', '37/ERA5', 'fixed/ERA5', 'AIMIP/ERA5', 'pif/amip']

    print("\n" + "="*115)
    print("TRENDS")
    print("="*115)
    with pd.option_context('display.float_format', fmt4, 'display.max_colwidth', 50, 'display.width', 120):
        print(df[trend_cols].to_string(index=False))

    print("\n" + "="*105)
    print("RATIOS  (negative = opposite sign to reference)")
    print("="*105)
    with pd.option_context('display.float_format', fmt3, 'display.max_colwidth', 50, 'display.width', 115):
        print(df[ratio_cols].to_string(index=False))

    skill = metric_eswj_skill()
    if skill:
        print("\n" + "="*80)
        print("ESWJ SPATIAL SKILL (200 hPa, period 1979-2014)")
        print("="*80)
        df_sk = pd.DataFrame(skill)
        with pd.option_context('display.float_format', fmt3, 'display.width', 90):
            print(df_sk.to_string(index=False))

    print("\n  MDT...")
    df_mdt = mdt_table(df)
    print("\n" + "="*120)
    print("MINIMUM DETECTABLE TREND  (1.96 × σ_int(max) / √n; σ_int from ACE2 and NeuralGCM 37-member spreads)")
    print("  MDT uses max(σ_ACE2, σ_NGCM) as conservative bound; NaN where NGCM files unavailable")
    print("="*120)
    mdt_cols = ['Metric', 'Units', 'σ_int(ACE2)', 'σ_int(NGCM)', 'σ_int(max)',
                'MDT(n=37)', 'MDT(n=5)', 'ace2_37 trend', 'n=37 ok', 'n=5 ok', 'n_min']
    df_mdt_disp = df_mdt[mdt_cols].copy()
    df_mdt_disp['n_min'] = df_mdt_disp['n_min'].apply(
        lambda x: str(int(x)) if np.isfinite(x) else '—')
    with pd.option_context('display.float_format', fmt4, 'display.max_colwidth', 50, 'display.width', 160):
        print(df_mdt_disp.to_string(index=False))

    df.to_csv(OUT_CSV, index=False, float_format='%.6g')
    df_mdt.to_csv(OUT_CSV.replace('.csv', '_mdt.csv'), index=False, float_format='%.6g')
    print(f"\nSaved: {OUT_CSV}")
    return df


if __name__ == '__main__':
    compute_all()
