#!/usr/bin/env python3
"""Preprocessing for Figure S6: 250 hPa transient eddy momentum flux co-spectra in latitude and angular phase speed, DJFM, following
Chen and Held (2007, GRL, doi:10.1029/2007GL031200) (2026-11-05, user request; corrected method for the SI EMFC figure).

Chen and Held (2007): 120-day DJFM daily series per year at 250 hPa, Hanning taper, space-time co-spectra of (u, v)
transformed to (angular phase speed, wavenumber) following Randel and Held (1991) and summed over wavenumbers, OLS
trends; EMFC shown against latitude and angular phase speed with [u]/cos(lat) overlaid.

Differences from an earlier version of this calculation (CH07_trends/eddy_co_spectra_int.py):
  1. angular phase speed c_A = c / cos(lat) (equatorial grid spacing for every latitude), not linear phase speed;
  2. each season's time mean is removed at every grid point before the transform (transient eddies only), so stationary
     waves no longer leak into small |c| through the frequency smoothing;
  3. Parseval-consistent normalisation: S(lat, c) is the spectral density of [u'v'] in m2 s-2 per (m s-1), so that the
     sum over c of S dc equals the zonal-mean transient [u'v'] of zonal wavenumbers 3-19 (checked per season, printed);
  4. ACE2-ERA5 is interpolated to 250 hPa (linear in log p between layers 2 and 3) instead of using native layer 2,
     whose midpoint is near 199 hPa.
Kept from the production code: zonal wavenumbers 3-19, Gaussian smoothing over frequency with sigma = 15 bins (kernel
truncated at +-N/4 bins and normalised), the common 2.8-degree grid (64 Gaussian latitudes x 128 longitudes), daily data.
EMFC is computed in the plotting script as -1/(a cos^2) d/dphi (cos^2 S), in m s-1 day-1 per (m s-1).

Season label Y = Dec(Y-1) to Mar(Y) (121 days, Feb 29 dropped), Y = 1981-2014.
Sources: era5 (benchmarking_ai_variability .../era5/{u250,v250}), amip (CESM2-WACCM r1 121x240 daily, as in the SI figure),
ace2 (ACE2_37_full member 1980-01-01, 6-hourly), ngcm (NeuralGCM-37 member 1980-01-01 zarr, 6-hourly), arches (our member
mx4_m00, daily 24-h states), arches_gen (ArchesWeatherGen-V2 member gen_m00, daily states, added 2026-11-06). Out: /project/tas1/itbaxter/aimip/sh_vt/ch07/<source>_DJFM_ch07.nc with S (year, lat, c),
U (year, lat) DJFM-mean zonal-mean 250 hPa u, uv_cov (year, lat) transient [u'v'] k=3-19, uv_spec (year, lat) = sum S dc.
Runs on Midway3 next to the raw daily output (paths below).
Run: python emfc_cospectra.py <source> [--test] [--end YEAR]   (--test: season 1990 only, *_test.nc; --end: seasons
1981..YEAR written to <source>_DJFM_ch07_1981-YEAR.nc, added 2026-11-06)
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_SRC_DIR, "common"))
import paths  # noqa: E402
import os
import sys
import time

import netCDF4
import numpy as np
import xarray as xr

A_E = 6.371e6
K1, K2 = 3, 19
SMOOTH_SIGMA = 15.0
CMAX, NC = 60.0, 151                                  # angular phase speed grid -60..60 m/s, dc = 0.8 m/s
CGRID = np.linspace(-CMAX, CMAX, NC)
SEASONS = list(range(1981, 2015))
# 64 Gaussian latitudes, south to north (identical, to 2e-13 deg, to the grid of the earlier spectra files)
LAT64 = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(64)[0]))
LON128 = np.arange(128) * 2.8125
OUT = paths.EMFC_DIR
B = paths.ERA5_DAILY_DIR


def season_days(Y):
    t = np.arange(np.datetime64(f"{Y - 1}-12-01"), np.datetime64(f"{Y}-04-01"))
    return t[~((t.astype("datetime64[M]").astype(int) % 12 == 1) & ((t - t.astype("datetime64[M]")).astype(int) == 28))]


def to_grid(da):
    """Bilinear to the 2.8-degree grid; longitude wrapped periodically (ACE2 longitudes start at 0.5 degrees)."""
    da = da.sortby("lat").sortby("lon")
    da = xr.concat([da.isel(lon=[-1]).assign_coords(lon=da.lon[-1:] - 360.0), da,
                    da.isel(lon=[0]).assign_coords(lon=da.lon[:1] + 360.0)], "lon")
    return da.interp(lat=LAT64, lon=LON128)


# ------------------------------------------------------------------ readers: yield (Y, u (nday, lat, lon), v)
def daily_from_da(u, v, Y):
    days = season_days(Y)
    u = u.sel(time=slice(str(days[0]), f"{Y}-03-31T23:59")).resample(time="1D").mean()
    v = v.sel(time=slice(str(days[0]), f"{Y}-03-31T23:59")).resample(time="1D").mean()
    keep = ~((u.time.dt.month == 2) & (u.time.dt.day == 29))
    u, v = u.isel(time=np.flatnonzero(keep.values)), v.isel(time=np.flatnonzero(keep.values))
    assert u.sizes["time"] == days.size, (Y, u.sizes["time"])
    return to_grid(u).load().values, to_grid(v).load().values


def era5(seasons):
    u = xr.open_dataset(f"{B}/era5/u250/u250_era5_1958_2023.nc")["u"]
    v = xr.open_dataset(f"{B}/era5/v250/v250_era5_1961_2001.nc")["v"]     # spans 1959-2022 despite its name
    u, v = (x.isel(bnds=0) if "bnds" in x.dims else x for x in (u, v))
    for Y in seasons:
        yield (Y,) + daily_from_da(u.squeeze(), v.squeeze(), Y)


def amip(seasons):
    f = os.path.join(paths.CMIP6_DIR, "amip/121x240/{v}/{v}_CMIP6_CESM2-WACCM_day_amip_1950-2016.nc")
    u = xr.open_dataset(f.format(v="ua"))["ua"].sel(plev=25000).squeeze()
    v = xr.open_dataset(f.format(v="va"))["va"].sel(plev=25000).squeeze()
    if u.time.dtype == object:
        u, v = u.convert_calendar("standard", use_cftime=False), v.convert_calendar("standard", use_cftime=False)
    for Y in seasons:
        yield (Y,) + daily_from_da(u, v, Y)


def ace2(seasons, run=os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/1980-01-01")):
    with netCDF4.Dataset(f"{run}/initial_condition.nc") as d:
        ak, bk = np.asarray(d["ak"][:], float), np.asarray(d["bk"][:], float)
    d = netCDF4.Dataset(f"{run}/autoregressive_predictions.nc")
    import cftime
    vt = d["valid_time"]
    dates = cftime.num2date(vt[0, :] if vt.ndim == 2 else vt[:], vt.units, vt.calendar)
    t64 = np.array([np.datetime64(dt.isoformat()) for dt in dates])
    lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    lnL = np.log(25000.0)
    for Y in seasons:
        days = season_days(Y)
        i = np.flatnonzero((t64 >= days[0]) & (t64 < np.datetime64(f"{Y}-04-01")))
        sl = slice(i[0], i[-1] + 1)
        ps = np.asarray(d["PRESsfc"][0, sl], np.float64)
        p2 = 0.5 * (ak[2] + ak[3]) + 0.5 * (bk[2] + bk[3]) * ps                  # layer 2 midpoint
        p3 = 0.5 * (ak[3] + ak[4]) + 0.5 * (bk[3] + bk[4]) * ps                  # layer 3 midpoint
        w = (lnL - np.log(p2)) / (np.log(p3) - np.log(p2))
        uv = []
        for base in ("eastward_wind", "northward_wind"):
            x2 = np.asarray(d[f"{base}_2"][0, sl], np.float64)
            x3 = np.asarray(d[f"{base}_3"][0, sl], np.float64)
            uv.append(x2 + w * (x3 - x2))
        tt = t64[sl]
        da = [xr.DataArray(x, dims=("time", "lat", "lon"), coords=dict(time=tt, lat=lat, lon=lon)) for x in uv]
        yield (Y,) + daily_from_da(da[0], da[1], Y)
    d.close()


def ngcm(seasons):
    z = xr.open_zarr(os.path.join(paths.NGCM_RAW_DIR, "1980-01-01.zarr"))
    u = z["u_component_of_wind"].sel(level=250).rename(latitude="lat", longitude="lon").transpose("time", "lat", "lon")
    v = z["v_component_of_wind"].sel(level=250).rename(latitude="lat", longitude="lon").transpose("time", "lat", "lon")
    for Y in seasons:
        yield (Y,) + daily_from_da(u, v, Y)


def arches(seasons, R=os.path.join(paths.ARCHES_RAW_DIR, "mx4_m00")):
    for Y in seasons:
        ds = xr.concat([xr.open_dataset(f"{R}/daily_{y}.nc")[["ua250", "va250"]] for y in (Y - 1, Y)], "time")
        yield (Y,) + daily_from_da(ds["ua250"], ds["va250"], Y)


def arches_gen(seasons):
    """ArchesWeatherGen-V2 member gen_m00 (DeltaAI job 3537038, started 2026-11-05; daily files relayed to Midway)."""
    return arches(seasons, R=os.path.join(paths.ARCHES_RAW_DIR, "gen_m00"))


def ace2_max(seasons):
    """ACE2-ERA5 (ACE2_37_full) member 1980-04-20, the member with the largest SH DJF jet-shift trend (6.96 m/s per
    34 yr, fig_sh_djf_jet_shift_ua_ta_violin_1981-2014.csv; added 2026-11-06)."""
    return ace2(seasons, run=os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/1980-04-20"))


READERS = dict(era5=era5, amip=amip, ace2=ace2, ngcm=ngcm, arches=arches, arches_gen=arches_gen, ace2_max=ace2_max)


# ------------------------------------------------------------------ spectra
def gauss_kernel(n):
    half = n // 4
    x = np.arange(-half, half + 1)
    g = np.exp(-x ** 2 / (2 * SMOOTH_SIGMA ** 2))
    return g / g.sum()


def season_spectrum(u, v):
    """u, v (nday, nlat, nlon) daily. Returns S (nlat, NC) density of [u'v'] per (m/s), U (nlat), cov (nlat)."""
    U = u.mean((0, 2))
    ua = u - u.mean(0, keepdims=True)                  # transient: remove the season's time mean at each point
    va = v - v.mean(0, keepdims=True)
    N, nlat, nlon = ua.shape
    X = np.fft.rfft(ua, axis=2) / nlon                 # complex zonal coefficients, x = sum_k (X_k e^{ik lon} + cc)
    Yc = np.fft.rfft(va, axis=2) / nlon
    ks = np.arange(K1, K2 + 1)
    X, Yc = X[:, :, ks], Yc[:, :, ks]
    cov = (2.0 * np.real(X * np.conj(Yc))).mean(0).sum(-1)        # [u'v'] of k = 3-19
    w = np.hanning(N)[:, None, None]
    Xf = np.fft.fft(X * w, axis=0)
    Yf = np.fft.fft(Yc * w, axis=0)
    f = np.fft.fftfreq(N, d=1.0)                        # cycles per day
    df = 1.0 / N
    Sf = 2.0 * np.real(Xf * np.conj(Yf)) / (N * np.sum(w ** 2) * df)  # density in frequency, sum_f Sf df = cov_k
    order = np.argsort(f)
    f, Sf = f[order], Sf[order]
    g = gauss_kernel(N)
    Sf = np.apply_along_axis(lambda a: np.convolve(a, g, mode="same"), 0, Sf)
    S = np.zeros((nlat, NC))
    for j, k in enumerate(ks):
        c = -f / 86400.0 * 2 * np.pi * A_E / k          # angular phase speed (m/s), eastward positive
        jac = k * 86400.0 / (2 * np.pi * A_E)           # |df/dc| in (cycles/day) per (m/s)
        o = np.argsort(c)
        cs = c[o]
        for i in range(nlat):
            S[i] += np.interp(CGRID, cs, Sf[o, i, j] * jac, left=0.0, right=0.0)
    return S, U, cov


def main():
    src = sys.argv[1]
    test = "--test" in sys.argv
    end = int(sys.argv[sys.argv.index("--end") + 1]) if "--end" in sys.argv else None
    seasons = [1990] if test else (list(range(1981, end + 1)) if end else SEASONS)
    os.makedirs(OUT, exist_ok=True)
    nY = len(seasons)
    S = np.full((nY, LAT64.size, NC), np.nan)
    U = np.full((nY, LAT64.size), np.nan)
    cov = np.full((nY, LAT64.size), np.nan)
    t0 = time.time()
    for Y, u, v in READERS[src](seasons):
        i = seasons.index(Y)
        S[i], U[i], cov[i] = season_spectrum(u, v)
        spec = S[i].sum(1) * (CGRID[1] - CGRID[0])
        j = [int(np.argmin(abs(LAT64 - la))) for la in (-30, -40, -50)]
        print(f"{src} {Y}: [u'v'] k3-19 at 30/40/50S " + " ".join(f"{cov[i][x]:+6.1f}" for x in j)
              + "  sum S dc " + " ".join(f"{spec[x]:+6.1f}" for x in j) + f"  {time.time() - t0:.0f} s", flush=True)
    dc = CGRID[1] - CGRID[0]
    ds = xr.Dataset(dict(S=(("year", "lat", "c"), S, dict(units="m2 s-2 per (m s-1)", long_name="co-spectral density of transient [u'v'], k=3-19, angular phase speed")),
                         U=(("year", "lat"), U, dict(units="m s-1", long_name="DJFM zonal-mean 250 hPa u")),
                         uv_cov=(("year", "lat"), cov, dict(units="m2 s-2", long_name="transient [u'v'], k=3-19")),
                         uv_spec=(("year", "lat"), S.sum(2) * dc, dict(units="m2 s-2", long_name="sum over c of S dc"))),
                    coords=dict(year=seasons, lat=LAT64, c=CGRID))
    ds.attrs.update(source=src, script=os.path.abspath(__file__), description=__doc__.split("\n\n")[0])
    out = f"{OUT}/{src}_DJFM_ch07{'_test' if test else ''}{f'_1981-{end}' if end else ''}.nc"
    ds.to_netcdf(out)
    print("wrote", out, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
