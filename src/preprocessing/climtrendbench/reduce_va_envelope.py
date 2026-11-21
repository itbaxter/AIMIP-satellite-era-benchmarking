"""Hilbert envelope of the JJA 250 hPa meridional-wind trend (1981-2014) for ERA5, CMIP6 AMIP/AMIP-piForcing and the
AIMIP models, from the per-member trend products used by figS7_va250_trend_maps_best_member.py (data/plev_trends).

For each member: take the trend map (slope) at 250 hPa, remove the zonal mean at each latitude, and take the magnitude
of the analytic signal along longitude (scipy.signal.hilbert, periodic in longitude), which gives the local amplitude of
the trend wave train independent of its phase. Everything is interpolated to a common 1-degree grid, 20-80N.
Writes OUT/va_jja_envelope_1981_2014.nc with, per source: ens-mean trend map, envelope of the ens-mean trend, member
envelopes averaged over the North Atlantic-Europe box (40-70N, 330-60E), and the member trend pattern correlation with
ERA5 in that box. Runs on a Midway3 login node, one source at a time.

    python reduce_va_envelope.py OUTDIR
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import glob, os, sys
import numpy as np, xarray as xr
from scipy.signal import hilbert

D = os.path.join(paths.CTB_DIR, "data/plev_trends")
OUT = sys.argv[1]
SRC = {"ERA5": "era5", "AMIP": "amip", "AMIP_PIFORCING": "amip_piforcing", "ACE2_37": "ace2_37", "ACE2_FIXED": "ace2_fixed",
       "NGCM": "ngcm", "NeuralGCM": "NeuralGCM_jja_aimip", "MD-1p5": "MD-1p5_jja_aimip", "ArchesWeather": "ArchesWeather_jja_aimip",
       "ArchesWeatherGen": "ArchesWeatherGen_jja_aimip", "cBottle-1-3": "cBottle-1-3_jja_aimip", "ACE2-1-ERA5": "ACE2-ERA5_jja_aimip"}
LAT = np.arange(20.5, 80.0, 1.0); LON = np.arange(0.5, 360.0, 1.0)
BOX = dict(lat=(40, 70), lon=((330, 360), (0, 60)))


def path(tag):
    p = f"{D}/va_{tag}_trend_clim_1981_2014.nc" if tag.endswith("_aimip") else f"{D}/va_{tag}_jja_trend_clim_1981_2014.nc"
    return p


def slope250(ds):
    v = ds["slope"]
    for name in ("plev", "level", "lev", "lev_p"):
        if name in v.dims:
            lv = v[name].values.astype(float); target = 25000.0 if lv.max() > 2000 else 250.0
            v = v.isel({name: int(np.argmin(np.abs(lv - target)))}) if v.sizes[name] > 1 else v.isel({name: 0})
    if "i" in v.dims:                       # unstructured (cBottle HEALPix): interpolate to a regular 1-degree grid
        from scipy.interpolate import griddata
        la = (v["lat"] if "lat" in v.coords else v["latitude"]).values; lo = (v["lon"] if "lon" in v.coords else v["longitude"]).values % 360
        mem = [d for d in v.dims if d != "i"]
        vv = v.transpose(*(mem + ["i"])).values.reshape(-1, v.sizes["i"])
        glat = np.arange(-89.5, 90.0, 1.0); glon = np.arange(0.5, 360.0, 1.0); GL, GO = np.meshgrid(glat, glon, indexing="ij")
        pts = np.c_[np.r_[la, la, la], np.r_[lo - 360, lo, lo + 360]]
        arr = np.stack([griddata(pts, np.r_[x, x, x], (GL, GO), method="linear") for x in vv])
        return xr.DataArray(arr, dims=("member", "lat", "lon"), coords={"lat": glat, "lon": glon})
    latn = "lat" if "lat" in v.dims else "latitude"; lonn = "lon" if "lon" in v.dims else "longitude"
    mem = [d for d in v.dims if d not in (latn, lonn)]
    v = v.rename({latn: "lat", lonn: "lon"})
    if mem:
        v = v.rename({mem[0]: "member"})
    else:
        v = v.expand_dims(member=[0])
    v = v.transpose("member", "lat", "lon").sortby("lat").sortby("lon")
    return v.load()


def envelope(field):            # field (..., lat, lon) on a full longitude circle
    a = field - field.mean(-1, keepdims=True)
    return np.abs(hilbert(np.nan_to_num(a), axis=-1))


def to_grid(arr, lat, lon):     # arr (n, lat, lon) -> common grid, periodic lon
    da = xr.DataArray(arr, dims=("m", "lat", "lon"), coords={"lat": lat, "lon": lon})
    da = xr.concat([da.assign_coords(lon=lon - 360), da, da.assign_coords(lon=lon + 360)], "lon")
    return da.interp(lat=LAT, lon=LON).values


def boxmask():
    la = (LAT >= BOX["lat"][0]) & (LAT <= BOX["lat"][1])
    lo = ((LON >= 330) | (LON <= 60))
    return la[:, None] & lo[None, :]


bm = boxmask(); w = np.cos(np.deg2rad(LAT))[:, None] * np.ones(len(LON))
def boxmean(f): return float(np.nansum(f * w * bm) / np.sum(w * bm))
def pcorr(a, b):
    s = bm & np.isfinite(a) & np.isfinite(b); ww = w[s]; x = a[s] - np.sum(ww * a[s]) / ww.sum(); y = b[s] - np.sum(ww * b[s]) / ww.sum()
    return float(np.sum(ww * x * y) / np.sqrt(np.sum(ww * x * x) * np.sum(ww * y * y)))


out = xr.Dataset(coords={"lat": LAT, "lon": LON})
era = None; units = None
for name, tag in SRC.items():
    p = path(tag)
    if not os.path.exists(p):
        print("missing", name, p); continue
    ds = xr.open_dataset(p); units = units or ds["slope"].attrs.get("units")
    v = slope250(ds)
    lat, lon = v["lat"].values, v["lon"].values
    mem_trend = v.values                                         # (m, lat, lon) native grid
    keep = np.isfinite(mem_trend).reshape(mem_trend.shape[0], -1).mean(1) > 0.9   # drop empty or broken members
    mem_trend = mem_trend[keep]
    env_mem = to_grid(envelope(mem_trend), lat, lon)             # member envelopes
    trend_g = to_grid(mem_trend, lat, lon)
    ens = np.nanmean(trend_g, 0)
    env_ens = to_grid(envelope(np.nanmean(mem_trend, 0, keepdims=True)), lat, lon)[0]
    if name == "ERA5":
        era = ens
    out[f"trend_{name}"] = (("lat", "lon"), ens.astype(np.float32))
    out[f"env_ens_{name}"] = (("lat", "lon"), env_ens.astype(np.float32))
    out[f"env_memmean_{name}"] = (("lat", "lon"), env_mem.mean(0).astype(np.float32))
    out[f"box_env_members_{name}"] = ((f"m_{name}",), np.array([boxmean(e) for e in env_mem], np.float32))
    out[f"box_env_ens_{name}"] = boxmean(env_ens)
    if era is not None:
        out[f"box_r_members_{name}"] = ((f"m_{name}",), np.array([pcorr(t, era) for t in trend_g], np.float32))
    print(f"{name:16s} members {trend_g.shape[0]:3d}  box envelope: ens {boxmean(env_ens):.4g}  members mean {np.mean([boxmean(e) for e in env_mem]):.4g}")
out.attrs.update(slope_units=str(units), box="40-70N, 330-60E", note=__doc__.split("Writes")[0])
os.makedirs(OUT, exist_ok=True)
out.to_netcdf(f"{OUT}/va_jja_envelope_1981_2014.nc"); print("wrote", f"{OUT}/va_jja_envelope_1981_2014.nc", "slope units", units)
