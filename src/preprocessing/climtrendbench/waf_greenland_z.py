#!/usr/bin/env python
"""
High-latitude source test (2026-10-11): 1981-2014 JJA geopotential-height trend over Greenland and Baffin Bay in
ERA5 and in every ensemble, members versus ERA5.

Box: 60-80N, 80W-20W (Greenland Blocking Index style), cos(lat)-weighted (HEALPix cells equal-area, plain mean).
Indices per member (yearly JJA means, OLS trend 1981-2014, expressed as change per 34 yr in m):
  Zabs500, Zabs250  box-mean height from the model's own zg (absolute, includes the thickness rise from warming)
  Zedd500, Zedd250  box mean of the deviation from the 60-80N zonal mean (eddy height, the regional ridge)
  Zbal250*          eddy height from the 250 hPa winds of waf_cache_uv250 by linear balance,
                    Phi = lap^-1[div(f grad psi)], psi = lap^-1(zeta), divided by g, deviation from the zonal mean.
                    Available for every ensemble (also those without zg on disk); validated against Zedd250 for
                    ERA5 and the AIMIP ensembles.
Direct zg sources: ERA5 /project2/tas1/abacus/data1/tas/archive/Reanalysis/ERA5/z/mon_cj/era5_z_YYYY_MM.mon.nc
(geopotential, /g); AIMIP /project/tas1/AIMIP/data/<id>/zg/Amon (aimip experiment only, unique_member_files; values
above 15000 are geopotential and are divided by g); NeuralGCM 37 /project/tas1/climate_2.8_csp_pe/geopotential;
ACE2-ERA5 37 and fixed CO2 h500 from <IC>/monthly_mean_predictions.nc (500 hPa only); AMIP zg250 from daily files
/project/tas1/itbaxter/for-tiffany/amip/121x240/zg (one member per model, matched to the f1 labels; 250 hPa only).

Outputs: data/waf_diagnostics/greenland_z/<key>.npz (labels, years, yearly indices), waf_greenland_z_summary.csv,
figure data/figures/candidates/figS_waf_greenland_z_trend.png
    python waf_greenland_z.py --build KEY [--build KEY]     # yearly indices (login node, one member at a time)
    python waf_greenland_z.py --summary                       # trends, ERA5 percentiles, figure
CAPTION MUST STATE: box 60-80N, 80-20W; trends 1981-2014 JJA as change per 34 yr; eddy = deviation from the 60-80N
zonal mean; Zbal from linear balance of the 250 hPa winds; members (dots) versus ERA5 (line).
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
import sys

import numpy as np
import xarray as xr

HERE = paths.CTB_DIR
sys.path.insert(0, HERE)
import waf_common as c  # noqa: E402
import plot_va_jja_pattern_corr as v  # noqa: E402
from utils.variant_files import unique_member_files  # noqa: E402

G = 9.80665
BOX = (60.0, 80.0, -80.0, -20.0)
OUTD = os.path.join(c.OUT, "greenland_z")
Y0, Y1 = 1979, 2024
AIMIP_IDS = ["NeuralGCM", "NeuralGCM-HRD", "ACE2-ERA5", "MD-1p5", "ArchesWeather", "ArchesWeatherGen", "cBottle-1-3"]
IDX = ["Zabs500", "Zabs250", "Zedd500", "Zedd250", "Zbal250"]


# ── balanced eddy height from cached winds ─────────────────────────────────────────────────────
def zbal_eddy(u, v_):
    zeta = c.vorticity(u, v_)
    psi = c.inv_laplacian(zeta)
    gx, gy = c.FCOR * c.ddlam(psi) / (c.A * c.COS), c.FCOR * c.ddphi(psi) / c.A
    phi = c.inv_laplacian(c.divergence(gx, gy))
    z = phi / G
    return z - z.mean(axis=-1, keepdims=True)


def box_on_grid(f, lat, lon, eddy):
    """f (n, lat, lon) on a regular grid covering at least 56-84N; returns (n,) box mean (absolute or eddy)."""
    lon = lon % 360
    band = (lat >= BOX[0]) & (lat <= BOX[1])
    w = np.cos(np.radians(lat[band]))
    x = f[:, band, :]
    if eddy:
        x = x - x.mean(axis=-1, keepdims=True)
    so = (lon >= BOX[2] % 360) & (lon <= BOX[3] % 360)
    xb = x[:, :, so].mean(axis=-1)
    return (xb * w).sum(axis=1) / w.sum()


def box_healpix(f, lat, lon, eddy):
    lon = lon % 360
    band = (lat >= BOX[0]) & (lat <= BOX[1])
    box = band & (lon >= BOX[2] % 360) & (lon <= BOX[3] % 360)
    if not eddy:
        return f[:, box].mean(axis=1)
    # eddy: subtract the zonal mean of the same latitude ring (HEALPix rings share one latitude)
    out = np.zeros(f.shape[0])
    rings = np.unique(np.round(lat[box], 6))
    wsum = 0.0
    for r in rings:
        ring = np.isclose(lat, r, atol=1e-5)
        inb = ring & box
        out += (f[:, inb].mean(axis=1) - f[:, ring].mean(axis=1)) * inb.sum()
        wsum += inb.sum()
    return out / wsum


def jja_index(years_all, mons_all, read, y0=Y0, y1=Y1):
    """read(idx_array) -> (3, ...) fields. Returns years and list of JJA means."""
    yrs, out = [], []
    for y in range(y0, y1 + 1):
        ii = np.nonzero((years_all == y) & np.isin(mons_all, [6, 7, 8]))[0]
        if ii.size == 3:
            yrs.append(y)
            out.append(read(ii))
    return np.array(yrs), out


def _unit(z):
    return z / G if np.nanmedian(z) > 15000 else z


def direct_zg(key):
    """{label: {idx: (years, values)}} for the direct-zg indices of this key."""
    res = {}
    if key == "ERA5":
        files = {}
        for p in sorted(glob.glob(os.path.join(paths.PROJECT2_DIR, "abacus/data1/tas/archive/Reanalysis/ERA5/z/mon_cj/era5_z_*.mon.nc"))):
            b = os.path.basename(p).split("_")
            files[(int(b[2]), int(b[3][:2]))] = p
        yrs, vals = [], {k: [] for k in IDX[:4]}
        for y in range(Y0, Y1 + 1):
            if not all((y, m) in files for m in (6, 7, 8)):
                continue
            acc = {500: [], 250: []}
            for m in (6, 7, 8):
                with xr.open_dataset(files[(y, m)]) as ds:
                    z = ds["z"].isel(time=0).sel(latitude=slice(84, 56))
                    for h in (500, 250):
                        acc[h].append(z.sel(level=h).values.astype(float))
                    lat, lon = z["latitude"].values, z["longitude"].values
            yrs.append(y)
            for h in (500, 250):
                f = np.mean(acc[h], axis=0)[None] / G
                vals[f"Zabs{h}"].append(box_on_grid(f, lat, lon, False)[0])
                vals[f"Zedd{h}"].append(box_on_grid(f, lat, lon, True)[0])
        res["1"] = {k: (np.array(yrs), np.array(vals[k])) for k in vals}
        return res
    if key in AIMIP_IDS:
        pats = [os.path.join(paths.AIMIP_RAW_DIR, f"{key}/zg/Amon/zg_Amon_{key}_aimip_r*.nc"),
                os.path.join(paths.AIMIP_RAW_DIR, f"{key}/zg/Amon/v*/zg_Amon_{key}_aimip_r*.nc")]
        files = sorted(set(sum([glob.glob(p) for p in pats], [])))
        if key == "ACE2-ERA5":
            files = [f for f in files if "_gr_" in f]
        files = unique_member_files(files, context=f"{key}/zg")
        for i, p in enumerate(files, 1):
            ds = xr.open_dataset(p)
            z = ds["zg"]
            t = z["time"]
            ya, ma = t.dt.year.values, t.dt.month.values
            hp = "i" in z.dims
            if hp:
                lat, lon = ds["latitude"].values, ds["longitude"].values
            else:
                z = z.sortby("lat").sel(lat=slice(56, 84))
                lat, lon = z["lat"].values, z["lon"].values
            if not hp:
                z = z.transpose("time", ..., "lat", "lon")
            if "plev" not in z.dims:
                # ArchesWeather(Gen): 2-D zg, the 500 hPa geopotential (global mean ~54500 m2 s-2; checked 2026-10-11)
                z = z.expand_dims(plev=[50000.0], axis=1)
            pl = z["plev"].values
            sc = 100.0 if pl.max() > 2000 else 1.0
            d = {}
            for h in (500, 250):
                zz = z.sel(plev=h * sc, method="nearest")
                if abs(float(zz["plev"]) - h * sc) >= 1 and key != "cBottle-1-3":
                    continue   # MD-1p5 and ArchesWeather(Gen) provide 500 hPa only
                if abs(float(zz["plev"]) - h * sc) >= 1:
                    # cBottle-1-3 has no 250 hPa level: linear in ln(p) between 300 and 200 hPa, as for va
                    assert h == 250 and key == "cBottle-1-3", (key, h)
                    wl = np.log(250 / 300) / np.log(200 / 300)
                    zz = (1 - wl) * z.sel(plev=300 * sc) + wl * z.sel(plev=200 * sc)
                yrs, f = jja_index(ya, ma, lambda ii: zz.isel(time=ii).values.astype(float).mean(0))
                f = _unit(np.stack(f))
                fn = box_healpix if hp else box_on_grid
                args = (lat, lon) if hp else (lat, lon)
                d[f"Zabs{h}"] = (yrs, fn(f, *args, False))
                d[f"Zedd{h}"] = (yrs, fn(f, *args, True))
            ds.close()
            res[str(i)] = d
            print(f"  {key} {i}: {os.path.basename(p)}", flush=True)
        return res
    if key == "NGCM":
        for i, p in enumerate(sorted(glob.glob(os.path.join(paths.NGCM_RAW_DIR, "geopotential/*.nc"))), 1):
            ds = xr.open_dataset(p)
            z = ds["geopotential"].sortby("latitude").sel(latitude=slice(56, 84))
            ya, ma = z["time"].dt.year.values, z["time"].dt.month.values
            lat, lon = z["latitude"].values, z["longitude"].values
            d = {}
            for h in (500, 250):
                zz = z.sel(level=h).transpose("time", "latitude", "longitude")
                yrs, f = jja_index(ya, ma, lambda ii: zz.isel(time=ii).values.astype(float).mean(0))
                f = _unit(np.stack(f))
                d[f"Zabs{h}"] = (yrs, box_on_grid(f, lat, lon, False))
                d[f"Zedd{h}"] = (yrs, box_on_grid(f, lat, lon, True))
            ds.close()
            res[str(i)] = d
        return res
    if key in ("ACE2_37", "ACE2_FIXED"):
        root = os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full") if key == "ACE2_37" else \
            os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima")
        for p in sorted(glob.glob(os.path.join(root, "*", "monthly_mean_predictions.nc"))):
            lab = os.path.basename(os.path.dirname(p))
            ds = xr.open_dataset(p)
            vt = ds["valid_time"].isel(sample=0)
            ya, ma = vt.dt.year.values, vt.dt.month.values
            z = ds["h500"].isel(sample=0).sel(lat=slice(56, 84))
            lat, lon = z["lat"].values, z["lon"].values
            yrs, f = jja_index(ya, ma, lambda ii: z.isel(time=ii).values.astype(float).mean(0))
            f = _unit(np.stack(f))
            res[lab] = {"Zabs500": (yrs, box_on_grid(f, lat, lon, False)), "Zedd500": (yrs, box_on_grid(f, lat, lon, True))}
            ds.close()
        return res
    if key == "AMIP":
        _, labs = v.load("AMIP")
        for p in sorted(glob.glob(os.path.join(paths.CMIP6_DIR, "amip/121x240/zg/zg250_CMIP6_*_day_amip_*.nc"))):
            model = os.path.basename(p).split("_")[2]
            ds = xr.open_dataset(p)
            for mem in ds["member_id"].values:
                mem = str(mem)
                lab = mem if mem.startswith(model + "_") else f"{model}_{mem}"   # member_id already carries the model
                if lab not in labs:
                    continue
                z = ds["zg"].sel(member_id=mem).sortby("lat").sel(lat=slice(56, 84))
                t = z["time"]
                ya, ma = t.dt.year.values, t.dt.month.values
                lat, lon = z["lat"].values, z["lon"].values
                yrs, out = [], []
                for y in range(Y0, 2014 + 1):
                    ii = np.nonzero((ya == y) & np.isin(ma, [6, 7, 8]))[0]
                    if ii.size < 85:
                        continue
                    # mean of the three monthly means, as for the other sources
                    mm = ma[ii]
                    f = np.mean([z.isel(time=ii[mm == m]).values.astype(float).mean(0) for m in (6, 7, 8)], axis=0)
                    yrs.append(y)
                    out.append(f)
                f = _unit(np.stack(out))
                res[lab] = {"Zabs250": (np.array(yrs), box_on_grid(f, lat, lon, False)),
                            "Zedd250": (np.array(yrs), box_on_grid(f, lat, lon, True))}
                print(f"  AMIP {lab}", flush=True)
            ds.close()
        return res
    return res


def zbal_from_cache(key):
    res = {}
    d = os.path.join(c.CACHE, key)
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        lab = os.path.basename(p)[:-4]
        z = np.load(p)
        ze = zbal_eddy(z["u"].astype(float), z["v"].astype(float))
        res[lab] = {"Zbal250": (z["years"], c.box_mean(ze, BOX[0], BOX[1], BOX[2], BOX[3]))}
    return res


def build(key):
    res = zbal_from_cache(key)
    try:
        dz = direct_zg(key)
    except Exception as exc:
        print(f"{key}: direct zg failed: {exc}")
        dz = {}
    if key in AIMIP_IDS or key == "NGCM":
        # direct-zg labels are 1..n in sorted-file order, the same order as the va/ua registry labels
        pass
    for lab, d in dz.items():
        res.setdefault(lab, {}).update(d)
    os.makedirs(OUTD, exist_ok=True)
    labs = sorted(res)
    out = {"labels": np.array(labs)}
    for k in IDX:
        arr = np.full((len(labs), Y1 - 1940 + 1), np.nan)
        for i, lab in enumerate(labs):
            if k in res[lab]:
                yrs, val = res[lab][k]
                arr[i, np.asarray(yrs) - 1940] = val
        out[k] = arr
    out["years"] = np.arange(1940, Y1 + 1)
    np.savez(os.path.join(OUTD, f"{key}.npz"), **out)
    print(f"{key}: {len(labs)} members; indices with data: " +
          ", ".join(f"{k} {int(np.isfinite(out[k]).any(axis=1).sum())}" for k in IDX), flush=True)


def trend34(arr, years, y0=1981, y1=2014):
    s = (years >= y0) & (years <= y1)
    x = arr[:, s]
    t = years[s].astype(float)
    out = np.full(arr.shape[0], np.nan)
    for i, row in enumerate(x):
        ok = np.isfinite(row)
        if ok.sum() == s.sum():
            tt = t - t.mean()
            out[i] = np.sum(tt * (row - row.mean())) / np.sum(tt ** 2) * 34
    return out


def summary():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import fig3_tropical_humidity_t250 as f3
    keys = ["ERA5"] + v.ORDER
    tr = {}
    for k in keys:
        p = os.path.join(OUTD, f"{k}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        labs = list(z["labels"])
        if k != "ERA5":
            _, plotted = v.load(k)
            keep = [i for i, l in enumerate(labs) if l in plotted]
        else:
            keep = list(range(len(labs)))
        tr[k] = {ix: trend34(z[ix][keep], z["years"]) for ix in IDX}
    era = {ix: tr["ERA5"][ix][0] for ix in IDX}
    rows = ["key,index,n,mean,sd,min,max,ERA5,ERA5_pct,frac_members_ge_ERA5"]
    print("JJA 1981-2014 trend over 60-80N, 80-20W (m per 34 yr); ERA5 percentile within members")
    for ix in IDX:
        print(f" {ix}: ERA5 {era[ix]:+.1f}")
        for k in v.ORDER:
            if k not in tr:
                continue
            x = tr[k][ix]
            x = x[np.isfinite(x)]
            if x.size == 0:
                continue
            pct = 100 * np.mean(x < era[ix])
            ge = np.mean(x >= era[ix])
            print(f"   {k:<18} n={x.size:>3} mean {x.mean():+7.1f} sd {x.std(ddof=1) if x.size > 1 else 0:6.1f} "
                  f"range {x.min():+7.1f}..{x.max():+7.1f}  ERA5 pct {pct:5.1f}")
            rows.append(f"{k},{ix},{x.size},{x.mean():.2f},{x.std(ddof=1) if x.size > 1 else 0:.2f},{x.min():.2f},"
                        f"{x.max():.2f},{era[ix]:.2f},{pct:.1f},{ge:.3f}")
    # validation of the balanced eddy height
    for k in ["ERA5"] + [kk for kk in AIMIP_IDS if kk in tr] + (["NGCM"] if "NGCM" in tr else []) + ["AMIP"]:
        if k not in tr:
            continue
        a, b = tr[k]["Zbal250"], tr[k]["Zedd250"]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 1:
            r = np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 2 else np.nan
            print(f"  check {k}: Zbal250* vs Zedd250 trend, mean {a[ok].mean():+.1f} vs {b[ok].mean():+.1f}, r={r:.2f} (n={ok.sum()})")
    with open(os.path.join(c.OUT, "waf_greenland_z_summary.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    KEY3 = {"AMIP": "amip", "AMIP_PIFORCING": "amip_piforcing", "NGCM": "NeuralGCM37"}
    show = [("Zabs500", "Absolute height, 500 hPa"), ("Zedd500", "Eddy height, 500 hPa"),
            ("Zbal250", "Balanced eddy height from 250 hPa winds")]
    fig, axs = plt.subplots(3, 1, figsize=(13, 11))
    for j, (ix, title) in enumerate(show):
        ax = axs[j]
        ks = [k for k in v.ORDER if k in tr and np.isfinite(tr[k][ix]).any()]
        for i, k in enumerate(ks):
            x = tr[k][ix]
            x = x[np.isfinite(x)]
            col = f3.COLORS.get(KEY3.get(k, k), "0.5")
            ax.scatter(np.full(x.size, i) + np.random.default_rng(1).uniform(-0.15, 0.15, x.size), x, s=12, color=col, alpha=0.8)
            ax.plot([i - 0.25, i + 0.25], [x.mean()] * 2, color="k", lw=1.8)
        ax.axhline(era[ix], color="k", lw=1.5, label="ERA5")
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f3.LABELS.get(KEY3.get(k, k), k).replace("\n", " ") for k in ks], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Trend (m per 34 yr)")
        ax.set_title(f"{title}, 60-80°N, 80-20°W, JJA 1981-2014", fontsize=11, weight="bold")
        ax.text(-0.06, 1.04, "abc"[j], transform=ax.transAxes, weight="bold", fontsize=12)
        if j == 0:
            ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = os.path.join(c.FIG, "figS_waf_greenland_z_trend.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)
    print("CAPTION MUST STATE: box 60-80N, 80-20W, cos(lat)-weighted; 1981-2014 JJA OLS trend as change per 34 yr; eddy = "
          "deviation from the 60-80N zonal mean; panel c from linear balance of the 250 hPa winds; dots members, bars "
          "ensemble means, line ERA5; AMIP has no monthly zg on Midway (panel a,b omit it).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="append", default=[])
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    for k in a.build:
        build(k)
    if a.summary:
        summary()
