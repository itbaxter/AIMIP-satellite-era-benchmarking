#!/usr/bin/env python
"""
Model (structural) uncertainty across AMIP vs across AIMIP, 1981-2014 trend metrics (2026-10-11).

For each metric and model group:
  n            number of models (AMIP: models with >= 3 f1 members; emulators: ensembles)
  SD           standard deviation of model (ensemble) means
  noise        sqrt(mean over models of s_i^2 / n_i): sampling noise that internal variability puts into each mean
  struct       sqrt(max(SD^2 - noise^2, 0)): structural spread with that noise removed
Groups: AMIP; AIMIP submissions (ACE2-1-ERA5, NeuralGCM (AIMIP), NeuralGCM-HRD, MD-1p5, ArchesWeather-V2,
ArchesWeatherGen-V2, cBottle-1-3, and DLESyM where available); all emulators (AIMIP plus NeuralGCM 37, ACE2-ERA5 full
forcing and fixed CO2); one ensemble per family (ACE2 full, NeuralGCM 37, ArchesWeather, MD-1p5, cBottle, DLESyM).
Ratios are group SD / AMIP SD (raw and structural). The v250 field uses grid-point variances averaged over 20-80N,
60W-120E (cos-weighted) before the square root. Writes data/inventory/mip_spread_table_1981_2014.csv.
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.argv = [sys.argv[0]]
import plot_va_jja_pattern_corr as v
import diag_within_model_spread as d

BASE = paths.CTB_DIR
SURF = "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/aimip/data/surface_trends"
DOM = os.path.join(BASE, "data/plev_trends/domain_timeseries")
YRS = (1981, 2014)
AIMIP = ["ACE2-ERA5", "NeuralGCM", "NeuralGCM-HRD", "MD-1p5", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3", "DLESyM"]
EXTRA = ["NGCM", "ACE2_37", "ACE2_FIXED"]
FAMILY = ["ACE2_37", "NGCM", "ArchesWeather", "MD-1p5", "cBottle-1-3", "DLESyM"]


def trend34(ts):
    t = np.asarray(ts["time"].values, float) if "time" in ts.coords else np.arange(YRS[0], YRS[1] + 1)
    y = np.asarray(ts.values, float)
    ok = np.isfinite(y)
    return np.polyfit(t[ok], y[ok], 1)[0] * (YRS[1] - YRS[0] + 1) if ok.sum() > 10 else np.nan


def member_trends(da):
    da = da.sel(time=slice(*YRS))
    if "member_id" not in da.dims:
        return np.array([trend34(da)])
    return np.array([trend34(da.sel(member_id=m)) for m in da["member_id"].values])


def tas_land():
    files = {"AMIP": "tas_amip_f1_annual_timeseries_1979_2014.nc",
             "ACE2-ERA5": "tas_ACE2-1-ERA5_annual_aimip_timeseries_1981_2014.nc",
             "NeuralGCM": "tas_NeuralGCM_annual_aimip_timeseries_1981_2014.nc",
             "NeuralGCM-HRD": "tas_NeuralGCM-HRD_annual_aimip_timeseries_1981_2014.nc",
             "MD-1p5": "tas_MD-1p5_annual_aimip_timeseries_1981_2014.nc",
             "ArchesWeather": "tas_ArchesWeather_annual_aimip_timeseries_1981_2014.nc",
             "ArchesWeatherGen": "tas_ArchesWeatherGen_annual_aimip_timeseries_1981_2014.nc",
             "cBottle-1-3": "tas_cBottle-1-3_annual_aimip_timeseries_1981_2020.nc",
             "DLESyM": "tas_DLESyM_annual_aimip_timeseries_1981_2020.nc",
             "ACE2_37": "tas_ace2_37_annual_timeseries_1981_2020.nc",
             "ACE2_FIXED": "tas_ace2_annual_timeseries_1981_2014.nc"}
    out = {}
    for k, f in files.items():
        p = os.path.join(SURF, f)
        if not os.path.exists(p):
            print("  tas missing", k, f); continue
        ds = xr.open_dataset(p)
        x = member_trends(ds["land_mean"])
        labs = [str(m) for m in ds["member_id"].values] if "member_id" in ds.dims else [k]
        ok = np.isfinite(x) & (np.abs(x) > 0)
        out[k] = (x[ok], [l for l, o in zip(labs, ok) if o])
    return out


def t850():
    files = {"AMIP": "ta_amip_annual_domain_ts_1981_2014.nc", "NGCM": "ta_ngcm_annual_domain_ts_1981_2014.nc",
             "ACE2_37": "ta_ace2_37_annual_domain_ts_1981_2014.nc", "ACE2_FIXED": "ta_ace2_fixed_annual_domain_ts_1981_2014.nc"}
    for k in ["ACE2-ERA5", "NeuralGCM", "NeuralGCM-HRD", "MD-1p5", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"]:
        files[k] = f"ta_{k}_annual_aimip_domain_ts_1981_2014.nc"
    out = {}
    for k, f in files.items():
        ds = xr.open_dataset(os.path.join(DOM, f))
        da = ds["ta_domain_mean"]
        lev = [c for c in da.dims if c not in ("member_id", "time")][0]
        target = 85000 if float(da[lev].max()) > 2000 else 850
        da = da.sel({lev: target}, method="nearest")
        x = member_trends(da)
        if k == "AMIP":
            labs = ds.attrs["member_labels"].split(",")
            f1 = [int(z) for z in ds.attrs["member_is_f1"].split(",")]
            keep = np.array(f1, bool) & np.isfinite(x)
            out[k] = (x[keep], [l for l, kk in zip(labs, keep) if kk])
        else:
            ok = np.isfinite(x)
            out[k] = (x[ok], [k] * int(ok.sum()))
    return out


def stats_scalar(vals_by_group):
    """vals_by_group: list of 1-D arrays (one per model). Returns n, SD, noise, structural SD."""
    means = np.array([g.mean() for g in vals_by_group])
    noise2 = np.mean([g.var(ddof=1) / g.size if g.size > 1 else 0.0 for g in vals_by_group])
    sd = means.std(ddof=1)
    return len(vals_by_group), sd, np.sqrt(noise2), np.sqrt(max(sd ** 2 - noise2, 0.0))


def amip_groups(data, min_members=3):
    vals, labs = data["AMIP"]
    mods = {}
    for x, l in zip(vals, labs):
        mods.setdefault(str(l).split("_")[0], []).append(x)
    return [np.array(g) for g in mods.values() if len(g) >= min_members]


def scalar_rows(name, data):
    rows = []
    a = stats_scalar(amip_groups(data))
    for gname, keys in (("AIMIP submissions", AIMIP), ("AIMIP without MD-1p5", [k for k in AIMIP if k != "MD-1p5"]), ("All emulators", AIMIP + EXTRA), ("One per family", FAMILY)):
        gs = [np.asarray(data[k][0], float) for k in keys if k in data and np.size(data[k][0]) > 0]
        n, sd, nz, st = stats_scalar(gs)
        rows.append(dict(metric=name, group=gname, n_amip=a[0], sd_amip=a[1], noise_amip=a[2], struct_amip=a[3],
                         n=n, sd=sd, noise=nz, struct=st, ratio_raw=sd / a[1], ratio_struct=(st / a[3] if a[3] > 0 else np.nan)))
    return rows


def field_rows():
    SL = (v.GLAT >= 20) & (v.GLAT <= 80)
    W = np.broadcast_to(np.cos(np.radians(v.GLAT[SL]))[:, None], (SL.sum(), int(v.IN_DOMAIN.sum())))
    dom = lambda m: m[..., SL, :][..., v.IN_DOMAIN]   # noqa: E731
    wmean = lambda f: float(np.nansum(W * f) / np.sum(W * np.isfinite(f)))   # noqa: E731
    maps = {k: v.load(k) for k in v.ORDER}
    am, al = maps["AMIP"]
    mods = {}
    for m, l in zip(am, al):
        mods.setdefault(l.split("_")[0], []).append(m)

    def fstats(groups):
        means = np.array([np.nanmean(g, axis=0) for g in groups])
        var_means = np.nanvar(dom(means), axis=0, ddof=1)
        noise = np.nanmean([np.nanvar(dom(np.array(g)), axis=0, ddof=1) / len(g) for g in groups], axis=0)
        vm, nz = wmean(var_means), wmean(noise)
        return len(groups), np.sqrt(vm), np.sqrt(nz), np.sqrt(max(vm - nz, 0.0))
    a = fstats([np.array(g) for g in mods.values() if len(g) >= 3])
    rows = []
    for gname, keys in (("AIMIP submissions", AIMIP), ("AIMIP without MD-1p5", [k for k in AIMIP if k != "MD-1p5"]), ("All emulators", AIMIP + EXTRA), ("One per family", FAMILY)):
        gs = [maps[k][0] for k in keys if k in maps]
        n, sd, nz, st = fstats(gs)
        rows.append(dict(metric="JJA v250 trend field (Fig. 5a)", group=gname, n_amip=a[0], sd_amip=a[1], noise_amip=a[2],
                         struct_amip=a[3], n=n, sd=sd, noise=nz, struct=st, ratio_raw=sd / a[1],
                         ratio_struct=(st / a[3] if a[3] > 0 else np.nan)))
    return rows


def main():
    rows = []
    rows += scalar_rows("Land 2 m temperature (Fig. 1e), K", tas_land())
    rows += scalar_rows("Tropical T250 (Figs. 2e, 3e), K", d.from_f3("t250"))
    rows += scalar_rows("Tropical T850 (Fig. 2f), K", t850())
    rows += scalar_rows("Tropical ocean q850 (Fig. 3e), g/kg", d.from_f3("q850_ocean"))
    rows += scalar_rows("SH DJF jet shift (Fig. 4b), m/s", d.from_fig4("ua"))
    rows += scalar_rows("SH DJF temperature gradient (Fig. 4d), K", d.from_fig4("ta"))
    W, F = d.from_fig5()
    rows += scalar_rows("Wave-train index W (Fig. 5b), m/s", W)
    rows += scalar_rows("Eastward wave-activity flux (Fig. 5c), m2/s2", F)
    rows += field_rows()
    rows += scalar_rows("Gill couplet trend (Fig. 6b), 1e6 m2/s", d.from_gill())
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(BASE, "data/inventory"), exist_ok=True)
    out = os.path.join(BASE, "data/inventory/mip_spread_table_1981_2014.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
