#!/usr/bin/env python
"""
DJF tropopause and isentropic jet diagnostics for ERA5, CMIP6 AMIP and
AMIP-piForcing (austral-summer jet shift comparison).

Step "reduce" (batch): DJF zonal-mean ta and ua per member, all 19 CMIP6
levels, season year Y = Dec(Y-1)+Jan(Y)+Feb(Y), complete seasons only, for
season years 1980-2015 where available. Monthly fields are zonally averaged
with NaN (below-ground) points skipped and interpolated in latitude to a
common 1 deg grid (-89.5..89.5). Only members with both ta and ua are kept.
Output data/sh_djf_tp_isen/zm/{key}_{model}.nc.

Step "diag" (login node): reads the reduced files and the ERA5 DJF zonal means
(process_AI/data/ta_era5_djf.nc, ua_era5.nc, December-labelled, so label L is
season year L+1; checked 2026-11-12 against the raw daily files for
Dec 1990-Feb 1991 at 500 hPa, 50S). ERA5 is used on its 37 levels ("ERA5")
and subsampled to the 19 CMIP6 levels ("ERA5_L19").
  - WMO lapse-rate tropopause of each DJF zonal-mean profile: the lowest level
    in 550-75 hPa where the lapse rate falls below 2 K/km and the mean lapse
    rate over every layer from there up to 2 km above stays below 2 K/km.
    Lapse rates are taken between adjacent levels with hypsometric thickness
    and assigned to half levels; the 2 K/km crossing is interpolated linearly
    in ln p between half levels, and the 2-km means integrate the half-level
    lapse rates interpolated linearly in height (checking against the next
    model level alone fails on coarse levels when the crossing lies just
    below a level). The tropopause of the
    zonal- and seasonal-mean profile is not the mean of gridpoint monthly
    tropopauses; the same definition is applied to every source.
    Reported as pressure and log-pressure height z* = 7 km ln(1000/p).
  - u interpolated linearly in theta onto 280-380 K (5 K); theta = T (1000/p)^0.2857;
    surfaces below the lowest valid level are NaN.
  - Jet latitude and speed: maximum of u over 70S-20S refined by a parabola
    through the grid maximum and its two neighbours; NaN when the maximum
    touches the search edge or a NaN neighbour (surface intersecting the ground).
    Done on every theta surface and on 850, 500, 300, 250, 200 hPa.
  - OLS trends over season years 1981-2014, per 34 yr, and 1981-2014 climatology.
AMIP members are restricted to f1 with amip_member_filter.select_f1 (which also
drops EXCLUDE_MEMBERS); AMIP-piForcing is written with all members and an
is_f1 flag.
Output data/sh_djf_tp_isen/diag_{source}.nc.

    python compute_sh_djf_tropopause_isentropic.py reduce [--keys amip amip_piforcing] [--models ...] [--workers N]
    python compute_sh_djf_tropopause_isentropic.py diag
"""
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import xarray as xr

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)
import amip_member_filter as amf  # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "data", "sh_djf_tp_isen")
ZM_OUT = os.path.join(OUT_DIR, "zm")
ERA5_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "process_AI", "data"))
ROOTS = {"amip": os.path.join(paths.CMIP6_DIR, "amip/180x360"),
         "amip_piforcing": os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360")}
PATTERN = {"amip": "{v}_CMIP6_*_Amon_amip_*.nc", "amip_piforcing": "{v}_CMIP6_*_Amon_amip-piForcing_*.nc"}
SY0, SY1 = 1980, 2015            # season years kept in the reduction
TY0, TY1 = 1981, 2014            # trend and climatology window
LAT = np.arange(-89.5, 90.0, 1.0)
CMIP_LEVS = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100,
                      70, 50, 30, 20, 10, 5, 1], float)
THETA = np.arange(280.0, 381.0, 5.0)
JET_PLEVS = (850, 500, 300, 250, 200)
JET_BAND = (-70.0, -20.0)
RD, G, KAPPA = 287.04, 9.80665, 0.2857


# ----------------------------------------------------------------- reduce
def _model(path):
    return re.search(r"_CMIP6_(.+?)_Amon_", os.path.basename(path)).group(1)


def _labels(ds, model):
    if "member_id" not in ds.dims:
        return [model]
    out = []
    for m in ds["member_id"].values:
        m = str(m)
        out.append(m if m.startswith(model + "_") else f"{model}_{m}")
    return out


def _djf_zm(da, plev_scale):
    """(time, plev, lat, lon) one member -> (season year, plev, lat) DJF zonal mean on LAT."""
    mon = da["time"].dt.month.values
    yr = da["time"].dt.year.values
    sy = np.where(mon == 12, yr + 1, yr)
    idx = np.flatnonzero(np.isin(mon, (12, 1, 2)) & (sy >= SY0) & (sy <= SY1))
    if idx.size == 0:
        return None
    x = da.isel(time=idx).mean("lon", skipna=True).load()
    x = x.assign_coords(plev=np.round(x["plev"].values * plev_scale, 3))
    x = x.sortby("lat").interp(lat=LAT)
    sy = sy[idx]
    years, vals = [], []
    for y in np.unique(sy):
        sel = sy == y
        if sel.sum() == 3:
            years.append(int(y))
            vals.append(x.values[sel].mean(0))
    if not years:
        return None
    return xr.DataArray(np.stack(vals), dims=("year", "plev", "lat"),
                        coords={"year": years, "plev": x["plev"].values, "lat": LAT})


def reduce_model(args):
    key, model, fta, fua = args
    out = os.path.join(ZM_OUT, f"{key}_{model}.nc")
    if os.path.exists(out):
        return f"{model}: exists"
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(fta, decode_times=coder) as dt, xr.open_dataset(fua, decode_times=coder) as du:
        scale = 0.01 if float(dt["plev"].max()) > 2000 else 1.0
        lt, lu = _labels(dt, model), _labels(du, model)
        common = [m for m in lt if m in lu]
        if not common or any(m.endswith("_") for m in common):
            return f"{model}: no usable common members (ta {lt}, ua {lu})"
        ta, ua, labs = [], [], []
        for m in common:
            pt = dt["ta"].isel(member_id=lt.index(m)) if "member_id" in dt.dims else dt["ta"]
            pu = du["ua"].isel(member_id=lu.index(m)) if "member_id" in du.dims else du["ua"]
            a, b = _djf_zm(pt, scale), _djf_zm(pu, scale)
            if a is None or b is None:
                continue
            a, b = xr.align(a, b, join="inner")
            ta.append(a)
            ua.append(b)
            labs.append(m)
    if not labs:
        return f"{model}: no seasons in {SY0}-{SY1}"
    ds = xr.Dataset({"ta": xr.concat(ta, "member_id", join="outer"),
                     "ua": xr.concat(ua, "member_id", join="outer")})
    ds = ds.assign_coords(member_id=np.array(labs, dtype=object))
    ds.attrs.update(source_ta=fta, source_ua=fua, season="DJF, season year = Jan year",
                    note="zonal mean (NaN skipped), interpolated to 1 deg lat")
    os.makedirs(ZM_OUT, exist_ok=True)
    ds.to_netcdf(out + ".tmp", engine="netcdf4")
    os.replace(out + ".tmp", out)
    return f"{model}: {len(labs)} members, years {int(ds.year.min())}-{int(ds.year.max())}"


def cmd_reduce(a):
    jobs = []
    for key in a.keys:
        fta = {_model(f): f for f in glob.glob(os.path.join(ROOTS[key], "ta", PATTERN[key].format(v="ta")))}
        fua = {_model(f): f for f in glob.glob(os.path.join(ROOTS[key], "ua", PATTERN[key].format(v="ua")))}
        for m in sorted(set(fta) & set(fua)):
            if a.models and m not in a.models:
                continue
            jobs.append((key, m, fta[m], fua[m]))
        print(f"{key}: {len(jobs)} models with ta and ua; ta only {sorted(set(fta) - set(fua))}; "
              f"ua only {sorted(set(fua) - set(fta))}", flush=True)
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(reduce_model, jobs):
            print("  " + msg, flush=True)


# ------------------------------------------------------------------ diag
def tropopause(T, p):
    """WMO tropopause pressure (hPa) for profiles T[..., k] on pressures p[k] (any order)."""
    o = np.argsort(-p)
    p, T = p[o], T[..., o]
    flat = T.reshape(-1, p.size)
    out = np.full(flat.shape[0], np.nan)
    for i, prof in enumerate(flat):
        ok = np.isfinite(prof)
        if ok.sum() < 4:
            continue
        pp, tt = p[ok], prof[ok]
        lnp = np.log(pp)
        dz = RD / G * 0.5 * (tt[:-1] + tt[1:]) * (lnp[:-1] - lnp[1:])        # m
        z = np.concatenate([[0.0], np.cumsum(dz)])
        gam = -(tt[1:] - tt[:-1]) / dz * 1000.0                                 # K/km
        lph = 0.5 * (lnp[:-1] + lnp[1:])
        zh = 0.5 * (z[:-1] + z[1:])
        for k in range(gam.size):
            ph = np.exp(lph[k])
            if ph > 550 or ph < 75 or gam[k] >= 2.0:
                continue
            if k > 0 and gam[k - 1] > 2.0 and np.exp(lph[k - 1]) <= 550:
                f = (gam[k - 1] - 2.0) / (gam[k - 1] - gam[k])
                lpt = lph[k - 1] + f * (lph[k] - lph[k - 1])
            else:
                lpt = lph[k]
            # 2-km criterion on the same half-level lapse-rate profile, linear in z:
            # the mean lapse rate over [ztp, ztp + d] must stay below 2 K/km for d <= 2 km
            ztp = np.interp(-lpt, -lph, zh)
            if ztp + 2000.0 > zh[-1]:
                break
            zs = ztp + np.arange(0.0, 2000.1, 50.0)
            cum = np.cumsum(np.interp(zs, zh, gam)[1:]) / np.arange(1, zs.size)
            if np.all(cum < 2.0):
                out[i] = np.exp(lpt)
                break
    return out.reshape(T.shape[:-1])


def u_on_theta(T, U, p):
    """u interpolated to THETA for profiles [..., k]."""
    th = T * (1000.0 / p) ** KAPPA
    fT, fU = th.reshape(-1, p.size), U.reshape(-1, p.size)
    out = np.full((fT.shape[0], THETA.size), np.nan)
    o = np.argsort(-p)                                   # surface first
    for i in range(fT.shape[0]):
        t, u = fT[i, o], fU[i, o]
        ok = np.isfinite(t) & np.isfinite(u)
        if ok.sum() < 3:
            continue
        t, u = np.maximum.accumulate(t[ok]), u[ok]
        out[i] = np.interp(THETA, t, u, left=np.nan, right=np.nan)
    return out.reshape(T.shape[:-1] + (THETA.size,))


def jet(u, lat):
    """Jet latitude and speed over JET_BAND along the last axis (lat)."""
    sel = (lat >= JET_BAND[0]) & (lat <= JET_BAND[1])
    la, uu = lat[sel], u[..., sel]
    flat = uu.reshape(-1, la.size)
    jl = np.full(flat.shape[0], np.nan)
    js = np.full(flat.shape[0], np.nan)
    for i, row in enumerate(flat):
        if not np.isfinite(row).any():
            continue
        k = int(np.nanargmax(row))
        if k == 0 or k == la.size - 1 or not (np.isfinite(row[k - 1]) and np.isfinite(row[k + 1])):
            continue
        y0, y1, y2 = row[k - 1], row[k], row[k + 1]
        den = y0 - 2 * y1 + y2
        d = 0.0 if den == 0 else 0.5 * (y0 - y2) / den
        h = la[k + 1] - la[k]
        jl[i] = la[k] + d * h
        js[i] = y1 - 0.25 * (y0 - y2) * d
    return jl.reshape(uu.shape[:-1]), js.reshape(uu.shape[:-1])


def trend_clim(x, years):
    """OLS slope per 34 yr and mean over TY0-TY1 along axis 1 (year); NaN if any year missing."""
    sel = (years >= TY0) & (years <= TY1)
    y = x[:, sel]
    t = years[sel] - years[sel].mean()
    ok = np.all(np.isfinite(y), axis=1)
    slope = np.tensordot(y, t, axes=([1], [0])) / (t ** 2).sum() * 34.0
    slope = np.where(ok, slope, np.nan)
    clim = np.where(ok, y.mean(1), np.nan)
    return slope, clim


def diagnose(name, T, U, p, lat, years, labels, attrs):
    """T, U (member, year, plev, lat)."""
    T = np.moveaxis(T, 2, -1)            # member, year, lat, plev
    U = np.moveaxis(U, 2, -1)
    ptp = tropopause(T, p)                                        # m, y, lat
    uth = np.moveaxis(u_on_theta(T, U, p), -1, 2)                 # m, y, theta, lat
    jl_th, js_th = jet(uth, lat)                                  # m, y, theta
    upl = np.stack([U[..., int(np.argmin(np.abs(p - lv)))] for lv in JET_PLEVS], 2)
    jl_p, js_p = jet(upl, lat)                                    # m, y, plev
    zst = 7.0 * np.log(1000.0 / ptp)
    dv = {"ptp": (("member_id", "year", "lat"), ptp, "hPa"),
          "ztp": (("member_id", "year", "lat"), zst, "km (log-pressure, H = 7 km)"),
          "u_theta": (("member_id", "year", "theta", "lat"), uth, "m s-1"),
          "jetlat_theta": (("member_id", "year", "theta"), jl_th, "degrees_north"),
          "jetspd_theta": (("member_id", "year", "theta"), js_th, "m s-1"),
          "jetlat_p": (("member_id", "year", "jet_plev"), jl_p, "degrees_north"),
          "jetspd_p": (("member_id", "year", "jet_plev"), js_p, "m s-1")}
    ds = xr.Dataset(coords={"member_id": np.array(labels, dtype=object), "year": years,
                            "lat": lat, "theta": THETA, "jet_plev": np.array(JET_PLEVS, float)})
    for k, (dims, v, units) in dv.items():
        ds[k] = xr.DataArray(v, dims=dims, attrs={"units": units})
        s, c = trend_clim(v, years)
        ds[k + "_trend"] = xr.DataArray(s, dims=(dims[0],) + dims[2:], attrs={"units": units + " per 34 yr"})
        ds[k + "_clim"] = xr.DataArray(c, dims=(dims[0],) + dims[2:], attrs={"units": units})
    ds.attrs.update(attrs, window=f"season years {TY0}-{TY1}", season="DJF, season year = Jan year")
    out = os.path.join(OUT_DIR, f"diag_{name}.nc")
    ds.to_netcdf(out + ".tmp", engine="netcdf4")
    os.replace(out + ".tmp", out)
    print(f"  wrote {out}  ({len(labels)} members)")
    return ds


def load_cmip(key):
    # "amip_*" also matches "amip_piforcing_*"; keep only files whose remainder is a model name
    files = sorted(f for f in glob.glob(os.path.join(ZM_OUT, f"{key}_*.nc"))
                   if not (key == "amip" and os.path.basename(f).startswith("amip_piforcing_")))
    if not files:
        raise SystemExit(f"no reduced files for {key}")
    parts = []
    for f in files:
        d = xr.open_dataset(f).load()
        d = d.reindex(year=np.arange(SY0, SY1 + 1), plev=CMIP_LEVS)
        parts.append(d)
    return xr.concat(parts, "member_id")


def era5():
    t = xr.open_dataset(os.path.join(ERA5_DIR, "ta_era5_djf.nc"))["t"]
    u = xr.open_dataset(os.path.join(ERA5_DIR, "ua_era5.nc"))["u"]
    t = t.assign_coords(time=t["time"].values + 1).rename(time="year", level="plev", latitude="lat")
    u = u.assign_coords(time=u["time"].values + 1).rename(time="year", level="plev", latitude="lat")
    t, u = xr.align(t, u, join="inner")
    t, u = t.sortby("lat").load(), u.sortby("lat").load()
    return t, u


def check_jet_index(name, U, lat, years, ref_path, labels):
    """Compare the (60-50S)-(40-30S) index of U[member, year, lat] with an existing Fig. 4 series."""
    if not os.path.exists(ref_path):
        print(f"  check {name}: reference {ref_path} missing")
        return
    w = np.cos(np.deg2rad(lat))

    def band(a, b):
        s = (lat >= a) & (lat <= b)
        return (U[..., s] * w[s]).sum(-1) / w[s].sum()
    x = band(-60, -50) - band(-40, -30)
    ref = xr.open_dataset(ref_path)["timeseries"]
    print(f"  check {name} vs {os.path.basename(ref_path)}: ref dims {dict(ref.sizes)}")
    if "member_id" not in ref.dims:
        r = ref.sel(time=[y for y in years if y in ref["time"].values])
        mine = x[0, np.isin(years, r["time"].values)]
        print(f"    max |diff| {np.nanmax(np.abs(mine - r.values)):.3g} m/s, r {np.corrcoef(mine, r.values)[0, 1]:.4f}")


def cmd_diag(a):
    os.makedirs(OUT_DIR, exist_ok=True)
    t, u = era5()
    years = t["year"].values
    for name, levs in (("era5", t["plev"].values), ("era5_l19", CMIP_LEVS)):
        tt, uu = t.sel(plev=levs), u.sel(plev=levs)
        T = tt.transpose("year", "plev", "lat").values[None]
        U = uu.transpose("year", "plev", "lat").values[None]
        if name == "era5":
            ilev = (levs >= 450) & (levs <= 550)
            # the reference series is December-labelled, hence years - 1
            check_jet_index("ERA5 450-550 hPa", U[:, :, ilev, :].mean(2), tt["lat"].values, years - 1,
                            os.path.join(BASE_DIR, "..", "..", "aimip", "data", "main_trends", "domain_timeseries",
                                         "ua_era5_djf_sh_domain_timeseries_1979_2022.nc"), ["ERA5"])
        diagnose(name, T, U, levs.astype(float), tt["lat"].values, years, ["ERA5"],
                 {"source": "ERA5 DJF zonal means, " + ("37 levels" if name == "era5" else "19 CMIP6 levels")})
    for key in a.keys:
        ds = load_cmip(key)
        labels = [str(m) for m in ds["member_id"].values]
        _, _, bad = amf.classify(labels)
        is_f1 = np.isin(labels, [str(m) for m in amf.select_f1(ds, strict=True)["member_id"].values]) if not bad else None
        if key == "amip":
            ds = amf.select_f1(ds, strict=True)
            labels = [str(m) for m in ds["member_id"].values]
        T = ds["ta"].transpose("member_id", "year", "plev", "lat").values
        U = ds["ua"].transpose("member_id", "year", "plev", "lat").values
        out = diagnose(key, T, U, CMIP_LEVS, LAT, ds["year"].values, labels,
                       {"source": f"CMIP6 {key} DJF zonal means from {ROOTS[key]}",
                        "members": "f1 only (amip_member_filter.select_f1)" if key == "amip" else "all"})
        if key == "amip_piforcing" and is_f1 is not None:
            out["is_f1"] = xr.DataArray(is_f1.astype(int), dims="member_id")
            p = os.path.join(OUT_DIR, f"diag_{key}.nc")
            out.to_netcdf(p + ".tmp", engine="netcdf4")
            os.replace(p + ".tmp", p)
        summary(key, out)
    for name in ("era5", "era5_l19"):
        summary(name, xr.open_dataset(os.path.join(OUT_DIR, f"diag_{name}.nc")))


def _q(v):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "nan"
    if v.size == 1:
        return f"{v[0]:+.2f}"
    return f"{v.mean():+.2f} [{np.percentile(v, 5):+.2f}, {np.percentile(v, 95):+.2f}] n={v.size}"


def summary(name, ds):
    lat = ds["lat"].values
    w = np.cos(np.deg2rad(lat))
    print(f"\n== {name}: DJF {TY0}-{TY1}, trend per 34 yr, mean [5-95%] ==")
    for lab, (a, b) in (("40-20S", (-40, -20)), ("60-40S", (-60, -40)), ("80-60S", (-80, -60)), ("20S-20N", (-20, 20))):
        s = (lat >= a) & (lat <= b)
        for v in ("ztp", "ptp"):
            tr = (ds[v + "_trend"].values[:, s] * w[s]).sum(1) / w[s].sum()
            cl = (ds[v + "_clim"].values[:, s] * w[s]).sum(1) / w[s].sum()
            print(f"  {v} {lab}: clim {_q(cl)}  trend {_q(tr)}")
    for th in (300, 310, 320, 330, 340, 350):
        print(f"  jetlat theta {th} K: clim {_q(ds['jetlat_theta_clim'].sel(theta=th).values)}  "
              f"trend {_q(ds['jetlat_theta_trend'].sel(theta=th).values)}")
    for lv in JET_PLEVS:
        print(f"  jetlat {lv} hPa: clim {_q(ds['jetlat_p_clim'].sel(jet_plev=lv).values)}  "
              f"trend {_q(ds['jetlat_p_trend'].sel(jet_plev=lv).values)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("reduce", "diag"))
    ap.add_argument("--keys", nargs="+", default=["amip", "amip_piforcing"])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    (cmd_reduce if a.step == "reduce" else cmd_diag)(a)


if __name__ == "__main__":
    main()
