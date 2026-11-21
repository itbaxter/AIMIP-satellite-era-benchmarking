#!/usr/bin/env python
"""
Compute 30-120E regional-mean JJA ua trend (plev x lat) for all datasets.

Outputs: data/plev_trends/regional_30_120E/ua_{key}_jja_regional30_120E_trend_{period}.nc
  Variables: slope [m/s/yr], climatology [m/s]

Usage (login-node, ~20-40 min for non-zarr datasets):
    python compute_ua_jja_regional_all.py --dataset era5
    python compute_ua_jja_regional_all.py --dataset amip
    python compute_ua_jja_regional_all.py --dataset amip_piforcing
    python compute_ua_jja_regional_all.py --dataset aimip
    python compute_ua_jja_regional_all.py --dataset ace2_37
    python compute_ua_jja_regional_all.py --dataset ace2_fixed
    python compute_ua_jja_regional_all.py --dataset all

Slurm array for NeuralGCM-37 zarr:
    python compute_ua_jja_regional_all.py --dataset ngcm37 --member_idx N
    python compute_ua_jja_regional_all.py --dataset ngcm37_combine
"""
from __future__ import annotations
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import argparse, gc, os, warnings
from pathlib import Path
import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

BASE_DIR  = Path(paths.CTB_DIR)
PLEV_DIR  = BASE_DIR / "data" / "plev_trends"
OUT_DIR   = PLEV_DIR / "regional_30_120E"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AIMIP_ROOT    = Path(paths.AIMIP_RAW_DIR)
FOR_TIFFANY   = Path(paths.CMIP6_DIR)
ZARR_ROOT     = Path(paths.NGCM_RAW_DIR)
CKPT_DIR      = OUT_DIR / "ngcm37_checkpoints"
ERA5_UA_FILE  = Path(os.path.join(paths.AIMIP_RAW_DIR, "ERA5/ua/ERA5_u_component_of_wind_mon_full_plev8_1940-2024.nc"))
ACE2_37_DIR   = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/ua"))
ACE2_FIXED_DIR = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/ua"))

LON_MIN, LON_MAX = 30.0, 120.0
LAT_MIN, LAT_MAX = 10.0, 75.0


def _ols(years, stack):
    x = years.astype(float) - years.astype(float).mean()
    y = stack - np.nanmean(stack, axis=0)
    return np.nansum(x[(slice(None),) + (None,)*(stack.ndim-1)] * y, axis=0) / (x**2).sum()


def _standardise(ds):
    rename = {}
    for d in list(ds.dims):
        dl = d.lower()
        if dl in ("level","lev","lev_p","pressure","plev","pressure_level","isobaricinhpa"):
            rename[d] = "plev"
        elif dl == "latitude":  rename[d] = "lat"
        elif dl == "longitude": rename[d] = "lon"
    if rename: ds = ds.rename(rename)
    if "plev" in ds.coords:
        pv = ds["plev"].values.astype(float)
        if pv.max() > 2000: ds = ds.assign_coords(plev=pv/100.0)
        ds = ds.sortby("plev")
    for ax in ("lat","lon"):
        if ax in ds.coords: ds = ds.sortby(ax)
    return ds


def _regional_mean(da, lon_name="lon", lat_name="lat"):
    da = da.sel({lon_name: slice(LON_MIN, LON_MAX),
                 lat_name: slice(LAT_MIN, LAT_MAX)})
    return da.mean(lon_name)


def _annual_jja(da, sy, ey):
    da = da.sel(time=da.time.dt.month.isin([6,7,8]))
    da = da.sel(time=da.time.dt.year.isin(range(sy, ey+1)))
    return da.groupby("time.year").mean("time")


def _save(slope, clim, plev, lat, key, period_str, slopes_list=None):
    out = OUT_DIR / f"ua_{key}_jja_regional30_120E_trend_{period_str}.nc"
    tmp = out.with_suffix(f".tmp{os.getpid()}.nc")
    data_vars = {
        "slope": xr.DataArray(slope, coords={"plev": plev, "lat": lat},
                               dims=["plev","lat"], attrs={"units":"m s-1 yr-1"}),
        "climatology": xr.DataArray(clim, coords={"plev": plev, "lat": lat},
                                    dims=["plev","lat"], attrs={"units":"m s-1"})
    }
    if slopes_list is not None and len(slopes_list) > 1:
        members_arr = np.stack(slopes_list, axis=0).astype(np.float32)
        data_vars["slope_members"] = xr.DataArray(
            members_arr,
            coords={"member": np.arange(len(slopes_list)), "plev": plev, "lat": lat},
            dims=["member","plev","lat"],
            attrs={"units":"m s-1 yr-1"})
    ds_out = xr.Dataset(
        data_vars,
        attrs={"lon_bounds":f"{LON_MIN:.0f}-{LON_MAX:.0f}E",
               "lat_bounds":f"{LAT_MIN:.0f}-{LAT_MAX:.0f}N",
               "period":period_str})
    enc = {v:{"zlib":True,"complevel":4,"dtype":"float32"} for v in data_vars}
    ds_out.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, out)
    n = len(slopes_list) if slopes_list else 1
    print(f"  saved: {out.name} ({n} member{'s' if n!=1 else ''})")


def compute_era5(sy, ey, per):
    out = OUT_DIR / f"ua_era5_jja_regional30_120E_trend_{per}.nc"
    if out.exists(): print("ERA5: already done"); return
    print("ERA5: loading ...")
    ds = xr.open_dataset(ERA5_UA_FILE)
    ds = _standardise(ds)
    ua = next((ds[v] for v in ("U","u","ua") if v in ds), None)
    if ua is None: print("  no ua variable"); return
    ua_zm = _regional_mean(ua).compute()
    ann = _annual_jja(ua_zm, sy, ey)
    yrs = ann["year"].values.astype(float)
    slope = _ols(yrs, ann.values).astype(np.float32)
    clim  = ann.mean("year").values.astype(np.float32)
    ds.close()
    _save(slope, clim, ann["plev"].values, ann["lat"].values, "era5", per)


def _process_amip_dir(ua_dir, key, sy, ey, per):
    out = OUT_DIR / f"ua_{key}_jja_regional30_120E_trend_{per}.nc"
    if out.exists(): print(f"{key}: already done"); return
    files = sorted(ua_dir.glob("ua_CMIP6_*.nc"))
    if not files: print(f"{key}: no files in {ua_dir}"); return
    print(f"{key}: {len(files)} model files ...")
    all_slopes, clim_ref, plev_ref, lat_ref = [], None, None, None
    for f in files:
        model = f.stem.split("_")[2]
        print(f"  {model} ...", flush=True)
        try:
            ds = xr.open_dataset(f, chunks={"member_id":1,"time":60})
            ds = _standardise(ds)
            ua = next((ds[v] for v in ("ua","u") if v in ds), None)
            if ua is None: ds.close(); continue
            n_mem = ds.sizes.get("member_id", 1)
            has_m = "member_id" in ua.dims
            for m in range(n_mem):
                mb  = ua.isel(member_id=m) if has_m else ua
                mb  = _regional_mean(mb).compute()
                ann = _annual_jja(mb, sy, ey)
                if ann.sizes["year"] < 20: continue
                yrs = ann["year"].values.astype(float)
                all_slopes.append(_ols(yrs, ann.values).astype(np.float32))
                if clim_ref is None:
                    clim_ref = ann.mean("year").values.astype(np.float32)
                    plev_ref = ann["plev"].values; lat_ref = ann["lat"].values
            ds.close()
        except Exception as e:
            print(f"    ERROR ({model}): {e}")
        gc.collect()
    if not all_slopes: print(f"  {key}: no slopes"); return
    slope = np.stack(all_slopes, axis=0).mean(0).astype(np.float32)
    _save(slope, clim_ref, plev_ref, lat_ref, key, per, slopes_list=all_slopes)


def compute_amip(sy, ey, per):
    _process_amip_dir(FOR_TIFFANY/"amip"/"180x360"/"ua", "amip", sy, ey, per)

def compute_amip_piforcing(sy, ey, per):
    _process_amip_dir(FOR_TIFFANY/"amip-piForcing"/"180x360"/"ua",
                      "amip_piforcing", sy, ey, per)


AIMIP_MODELS = {
    "NeuralGCM":       ("NeuralGCM",         None),
    "NeuralGCM-HRD":   ("NeuralGCM-HRD",     None),
    "ArchesWeather":   ("ArchesWeather-V2",   None),
    "ArchesWeatherGen":("ArchesWeatherGen-V2",None),
    "MD-1p5":          ("MD-1p5",             None),
    "cBottle-1-3":     ("cBottle-1-3",        "gr"),
}


def compute_aimip(sy, ey, per):
    for key, (model_dir, grid_pref) in AIMIP_MODELS.items():
        out = OUT_DIR / f"ua_{key}_jja_regional30_120E_trend_{per}.nc"
        if out.exists(): print(f"  {key}: already done"); continue
        amon_dir = AIMIP_ROOT / model_dir / "ua" / "Amon"
        files = sorted(amon_dir.glob("ua_Amon_*.nc"))
        if grid_pref:
            pref = [f for f in files if f"_{grid_pref}_" in f.name]
            if pref: files = pref
        if not files: print(f"  {key}: no ua/Amon files"); continue
        print(f"  {key}: {len(files)} members ...", flush=True)
        all_slopes, clim_ref, plev_ref, lat_ref = [], None, None, None
        for f in files:
            try:
                ds  = xr.open_dataset(f, chunks={"time":60})
                ds  = _standardise(ds)
                ua  = next((ds[v] for v in ("ua","u") if v in ds), None)
                if ua is None: ds.close(); continue
                lon_n = "lon" if "lon" in ua.dims else "longitude"
                lat_n = "lat" if "lat" in ua.dims else "latitude"
                if lon_n not in ua.dims:
                    print(f"    {f.name}: no lon — skip"); ds.close(); continue
                mb = _regional_mean(ua, lon_name=lon_n, lat_name=lat_n).compute()
                if lat_n != "lat": mb = mb.rename({lat_n: "lat"})
                ann = _annual_jja(mb, sy, ey)
                if ann.sizes["year"] < 20: ds.close(); continue
                yrs = ann["year"].values.astype(float)
                all_slopes.append(_ols(yrs, ann.values).astype(np.float32))
                if clim_ref is None:
                    clim_ref = ann.mean("year").values.astype(np.float32)
                    plev_ref = ann["plev"].values; lat_ref = ann["lat"].values
                ds.close()
            except Exception as e:
                print(f"    ERROR ({f.name}): {e}")
            gc.collect()
        if not all_slopes: print(f"  {key}: no slopes"); continue
        slope = np.stack(all_slopes, axis=0).mean(0).astype(np.float32)
        _save(slope, clim_ref, plev_ref, lat_ref, key, per, slopes_list=all_slopes)


def _process_ace2_plev_dir(data_dir, key, sy, ey, per):
    """Process ACE2 pressure-level member files (variable 'U', dim 'lev_p')."""
    out = OUT_DIR / f"ua_{key}_jja_regional30_120E_trend_{per}.nc"
    if out.exists(): print(f"{key}: already done"); return
    files = sorted(f for f in data_dir.glob("*.nc") if f.is_file())
    if not files: print(f"{key}: no files in {data_dir}"); return
    print(f"{key}: {len(files)} members ...", flush=True)
    all_slopes, clim_ref, plev_ref, lat_ref = [], None, None, None
    for f in files:
        try:
            ds = xr.open_dataset(f)
            ua = next((ds[v] for v in ("U", "ua", "u") if v in ds), None)
            if ua is None: ds.close(); continue
            rename = {d: "plev" for d in list(ua.dims)
                      if d.lower() in ("lev_p", "level", "lev", "pressure")}
            if rename: ua = ua.rename(rename)
            if "plev" in ua.coords:
                pv = ua["plev"].values.astype(float)
                if pv.max() > 2000: ua = ua.assign_coords(plev=pv / 100.0)
                ua = ua.sortby("plev")
            for ax in ("lat", "lon"):
                if ax in ua.coords: ua = ua.sortby(ax)
            if ua.dims[0] != "time":
                ua = ua.transpose("time", ...)
            mb = _regional_mean(ua).compute()
            ann = _annual_jja(mb, sy, ey)
            if ann.sizes["year"] < 20: ds.close(); continue
            yrs = ann["year"].values.astype(float)
            all_slopes.append(_ols(yrs, ann.values).astype(np.float32))
            if clim_ref is None:
                clim_ref = ann.mean("year").values.astype(np.float32)
                plev_ref = ann["plev"].values; lat_ref = ann["lat"].values
            ds.close()
        except Exception as e:
            print(f"    ERROR ({f.name}): {e}")
        gc.collect()
    if not all_slopes: print(f"  {key}: no slopes"); return
    slope = np.stack(all_slopes, axis=0).mean(0).astype(np.float32)
    _save(slope, clim_ref, plev_ref, lat_ref, key, per, slopes_list=all_slopes)


def compute_ace2_37(sy, ey, per):
    _process_ace2_plev_dir(ACE2_37_DIR, "ace2_37", sy, ey, per)


def compute_ace2_fixed(sy, ey, per):
    _process_ace2_plev_dir(ACE2_FIXED_DIR, "ace2_fixed", sy, ey, per)


def compute_ace2_aimip(sy, ey, per):
    """ACE2-ERA5 AIMIP: use gr (pressure-level remapped) files."""
    key = "ACE2-ERA5"
    out = OUT_DIR / f"ua_{key}_jja_regional30_120E_trend_{per}.nc"
    if out.exists(): print(f"  {key}: already done"); return
    amon_dir = AIMIP_ROOT / "ACE2-ERA5" / "ua" / "Amon"
    files = sorted(f for f in amon_dir.glob("ua_Amon_*_gr_*.nc"))
    if not files: print(f"  {key}: no gr ua/Amon files"); return
    print(f"  {key}: {len(files)} gr members ...", flush=True)
    all_slopes, clim_ref, plev_ref, lat_ref = [], None, None, None
    for f in files:
        try:
            ds = xr.open_dataset(f)
            ua = ds["ua"]
            if float(ua["plev"].max()) > 2000:
                ua = ua.assign_coords(plev=ua["plev"].values.astype(float) / 100.0)
            ua = ua.sortby("plev").sortby("lat")
            if ua.dims[0] != "time":
                ua = ua.transpose("time", "plev", "lat", "lon")
            mb = _regional_mean(ua).compute()
            ann = _annual_jja(mb, sy, ey)
            if ann.sizes["year"] < 20: ds.close(); continue
            yrs = ann["year"].values.astype(float)
            all_slopes.append(_ols(yrs, ann.values).astype(np.float32))
            if clim_ref is None:
                clim_ref = ann.mean("year").values.astype(np.float32)
                plev_ref = ann["plev"].values; lat_ref = ann["lat"].values
            ds.close()
        except Exception as e:
            print(f"    ERROR ({f.name}): {e}")
        gc.collect()
    if not all_slopes: print(f"  {key}: no slopes"); return
    slope = np.stack(all_slopes, axis=0).mean(0).astype(np.float32)
    _save(slope, clim_ref, plev_ref, lat_ref, key, per, slopes_list=all_slopes)


ZARR_MEMBERS = sorted(ZARR_ROOT.glob("1980-*.zarr"))


def compute_ngcm37_member(member_idx, sy, ey, per):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if member_idx >= len(ZARR_MEMBERS):
        print(f"member_idx {member_idx} out of range"); return
    zarr_path = ZARR_MEMBERS[member_idx]
    label = zarr_path.stem
    ckpt  = CKPT_DIR / f"ngcm37_{label}_{per}.npz"
    if ckpt.exists(): print(f"  {label}: checkpoint exists"); return

    print(f"  {label}: opening zarr ...", flush=True)
    ds = xr.open_zarr(zarr_path, consolidated=False)
    ua = next((ds[v] for v in ("u_component_of_wind","ua","u") if v in ds), None)
    if ua is None: print(f"  {label}: no ua variable"); return

    rename = {}
    for d in list(ua.dims):
        dl = d.lower()
        if dl in ("level","lev","plev"): rename[d] = "plev"
        elif dl == "latitude":  rename[d] = "lat"
        elif dl == "longitude": rename[d] = "lon"
    if rename: ua = ua.rename(rename)
    if "plev" in ua.coords:
        pv = ua["plev"].values.astype(float)
        if pv.max() > 2000: ua = ua.assign_coords(plev=pv/100.0)
        ua = ua.sortby("plev")
    for ax in ("lat","lon"):
        if ax in ua.coords: ua = ua.sortby(ax)

    lon_n = "lon" if "lon" in ua.coords else "longitude"
    lat_n = "lat" if "lat" in ua.coords else "latitude"
    print(f"  {label}: restricting + computing JJA {sy}-{ey} ...", flush=True)
    ua_reg = ua.sel({lon_n: slice(LON_MIN, LON_MAX), lat_n: slice(LAT_MIN, LAT_MAX)})
    ua_jja = ua_reg.sel(time=ua_reg.time.dt.month.isin([6,7,8]))
    ua_jja = ua_jja.sel(time=ua_jja.time.dt.year.isin(range(sy, ey+1)))
    ua_zm  = ua_jja.mean(lon_n).compute()
    if lat_n != "lat": ua_zm = ua_zm.rename({lat_n:"lat"})

    ann  = ua_zm.groupby("time.year").mean("time")
    yrs  = ann["year"].values.astype(float)
    slope = _ols(yrs, ann.values).astype(np.float32)
    clim  = ann.mean("year").values.astype(np.float32)
    plev  = ann["plev"].values; lat = ann["lat"].values
    np.savez_compressed(ckpt, slope=slope, clim=clim, plev=plev, lat=lat)
    print(f"  {label}: saved {ckpt.name}")
    ds.close(); gc.collect()


def combine_ngcm37(per):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(CKPT_DIR.glob(f"ngcm37_*_{per}.npz"))
    if not ckpts: print("No checkpoints found"); return
    print(f"Combining {len(ckpts)} NeuralGCM-37 members ...")
    slopes, plev_ref, lat_ref, clim_ref = [], None, None, None
    for c in ckpts:
        d = np.load(c)
        slopes.append(d["slope"])
        if plev_ref is None:
            plev_ref=d["plev"]; lat_ref=d["lat"]; clim_ref=d["clim"]
    slope = np.stack(slopes,axis=0).mean(0).astype(np.float32)
    _save(slope, clim_ref, plev_ref, lat_ref, "ngcm37", per, slopes_list=slopes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--period", default="1981-2014", choices=["1981-2014","1981-2019"])
    ap.add_argument("--member_idx", type=int, default=None)
    args = ap.parse_args()
    sy  = int(args.period.split("-")[0])
    ey  = int(args.period.split("-")[1])
    per = f"{sy}_{ey}"
    ds  = args.dataset
    if ds in ("era5",          "all"): compute_era5(sy, ey, per)
    if ds in ("amip",          "all"): compute_amip(sy, ey, per)
    if ds in ("amip_piforcing","all"): compute_amip_piforcing(sy, ey, per)
    if ds in ("aimip",         "all"): compute_aimip(sy, ey, per)
    if ds in ("ace2_37",       "all"): compute_ace2_37(sy, ey, per)
    if ds in ("ace2_fixed",    "all"): compute_ace2_fixed(sy, ey, per)
    if ds in ("ace2_aimip",    "all"): compute_ace2_aimip(sy, ey, per)
    if ds == "ngcm37":
        if args.member_idx is None: ap.error("--member_idx N required")
        compute_ngcm37_member(args.member_idx, sy, ey, per)
    if ds == "ngcm37_combine": combine_ngcm37(per)

if __name__ == "__main__":
    main()
