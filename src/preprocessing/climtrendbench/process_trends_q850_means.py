#!/usr/bin/env python
"""
process_trends_q850_means.py -- global-mean and tropical-mean Q850 timeseries.

Produces the 850 hPa specific-humidity counterpart of the surface products in
process_trends_surface.py (which carry global_mean / land_mean / ocean_mean),
so the grouped-timeseries figure can show Q850 the way fig4 shows land warming.

Output, one file per source, into main_trends/domain_timeseries/:

    hus850_<key>_annual_means_timeseries_<y0>_<y1>.nc
        dims (member_id, time)
        global_mean    cos(lat)-weighted mean over the whole sphere
        tropical_mean  cos(lat)-weighted mean over 20S-20N

20S-20N matches the tropical band already used project-wide
(process_trends_main_plevs_annual.tropical_area_weighted_mean and the
ta850_*_tropical_timeseries products, whose lat_range attribute is '-20:20').

member_labels is written as a global attribute wherever the source provides
CMIP6 variants, so run_f1.py can filter AMIP and AMIP-piForcing on this product.
That is the step the existing domain_timeseries products skipped, which is why
no f1 version of the jet-shift timeseries figures could be written.

    python process_trends_q850_means.py --sources era5
    python process_trends_q850_means.py --sources aimip
    python process_trends_q850_means.py --all            # heavy; use Slurm

Restartable: an existing output is skipped unless --force.
"""

from __future__ import annotations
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
import subprocess
import sys
from pathlib import Path

import numpy as np
import xarray as xr

AIMIP_ROOT = Path(paths.AIMIP_RAW_DIR)
AMIP_DIR = Path(os.path.join(paths.CMIP6_DIR, "amip/180x360/hus"))
AMIP_PIF_DIR = Path(os.path.join(paths.CMIP6_DIR, "amip-piForcing/180x360/hus"))
ACE2_37_DIR = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_37_full/plevs/hus"))
ACE2_FIXED_DIR = Path(
    os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/hus"))
NGCM37_ZARRS = os.path.join(paths.NGCM_RAW_DIR, "*.zarr")
ERA5_DIR = Path(os.path.join(paths.PROJECT_DIR, "itbaxter/derived/ERA5/hus"))

OUT_DIR = Path(
    os.path.join(paths.AIMIP_DIR, "data/main_trends/domain_timeseries"))

PLEV_HPA = 850.0
TROPICS = 20.0          # |lat| <= 20, matching the rest of the project

#: (AIMIP dir, grid token, output key) -- grid token as in compute_hus_aimip_trends
AIMIP_MODELS = [
    ("ACE2-ERA5",           "_gr_", "ACE2-ERA5"),
    ("ACE2-1-ERA5",         "_gr_", "ACE2-1-ERA5"),
    ("NeuralGCM",           "_gn_", "NeuralGCM"),
    ("NeuralGCM-HRD",       "_gn_", "NeuralGCM-HRD"),
    ("MD-1p5",              "_gr_", "MD-1p5"),
    ("ArchesWeather-V2",    "_gn_", "ArchesWeather"),
    ("ArchesWeatherGen-V2", "_gn_", "ArchesWeatherGen"),
    ("cBottle-1-3",         "_gn_", "cBottle-1-3"),
    ("MPI-ESM1-2-LR",       "_gn_", "MPI-ESM1-2-LR"),
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _provenance(extra=None):
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True,
                             cwd=paths.CTB_DIR
                             ).stdout.strip()
    except Exception:
        rev = ""
    p = {"created_by": os.path.basename(__file__),
         "command": " ".join(sys.argv),
         "code_version": rev or "not a git repo",
         "plev_hpa": PLEV_HPA,
         "tropical_band": f"-{TROPICS:.0f}:{TROPICS:.0f}",
         "weighting": "cos(lat); unstructured grids are equal-area, unweighted"}
    if extra:
        p.update(extra)
    return p


def _save(ds: xr.Dataset, path: Path) -> None:
    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"}
           for v in ds.data_vars}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp{os.getpid()}")
    try:
        ds.to_netcdf(tmp, encoding=enc)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(f"  wrote {path.name}")


def _norm(da):
    """Rename the time axis to `time`. ERA5 uses valid_time, others time."""
    for c in ("time", "valid_time", "Time", "t"):
        if c in da.dims:
            return da.rename({c: "time"}) if c != "time" else da
    raise KeyError(f"no recognised time dim in {da.dims}")


def _lev_name(da):
    for c in ("plev", "lev_p", "pressure_level", "level", "lev", "pressure"):
        if c in da.dims or c in da.coords:
            return c
    return None


def _sel_850(da):
    """Select the 850 hPa level, converting Pa to hPa when needed."""
    lv = _lev_name(da)
    if lv is None:
        return da                      # already a single level
    vals = np.asarray(da[lv].values, dtype=float)
    scale = 100.0 if np.nanmax(vals) > 2000.0 else 1.0
    da = da.assign_coords({lv: vals / scale})
    return da.sel({lv: PLEV_HPA}, method="nearest").drop_vars(lv, errors="ignore")


def _annual(da):
    """Calendar-year mean, returning an integer `time` coordinate of years."""
    if np.issubdtype(np.asarray(da["time"].values).dtype, np.integer):
        return da
    out = da.groupby("time.year").mean("time")
    return out.rename({"year": "time"})


def _means(da):
    """-> (global_mean, tropical_mean), area-weighted, over any spatial dims."""
    if "lat" in da.dims or "latitude" in da.dims:
        latn = "lat" if "lat" in da.dims else "latitude"
        w = np.cos(np.deg2rad(da[latn]))
        spatial = [d for d in da.dims if d not in ("time", "member_id")]
        g = da.weighted(w).mean(spatial)
        band = da.where(np.abs(da[latn]) <= TROPICS)
        t = band.weighted(w).mean(spatial)
        return g, t
    # unstructured (HEALPix / cBottle): cells are equal-area, so no cos(lat)
    cell = [d for d in da.dims if d not in ("time", "member_id")]
    lat = da["latitude"]
    g = da.mean(cell)
    t = da.where(np.abs(lat) <= TROPICS).mean(cell)
    return g, t


def _write(key, years, gm, tm, labels, nsrc, extra=None):
    gm = np.atleast_2d(np.asarray(gm, dtype="float32"))
    tm = np.atleast_2d(np.asarray(tm, dtype="float32"))
    ds = xr.Dataset(
        {"global_mean": (("member_id", "time"), gm),
         "tropical_mean": (("member_id", "time"), tm)},
        coords={"member_id": np.arange(1, gm.shape[0] + 1),
                "time": np.asarray(years, dtype="int64")})
    for v, long_name in (("global_mean", "global cos(lat)-weighted mean Q850"),
                         ("tropical_mean",
                          f"{TROPICS:.0f}S-{TROPICS:.0f}N cos(lat)-weighted mean Q850")):
        ds[v].attrs = {"units": "kg kg-1", "long_name": long_name,
                       "variable": "hus850", "source": key}
    ds.attrs = _provenance(extra)
    ds.attrs["source_key"] = key
    ds.attrs["n_source_files"] = nsrc
    if labels:
        ds.attrs["member_labels"] = ",".join(labels)
    y0, y1 = int(min(years)), int(max(years))
    _save(ds, OUT_DIR / f"hus850_{key}_annual_means_timeseries_{y0}_{y1}.nc")


def _exists(key):
    return sorted(OUT_DIR.glob(f"hus850_{key}_annual_means_timeseries_*.nc"))


# ---------------------------------------------------------------------------
# per-source drivers
# ---------------------------------------------------------------------------

def do_era5(force=False):
    key = "era5"
    if _exists(key) and not force:
        print(f"  {key}: exists, skipping"); return
    files = sorted(ERA5_DIR.glob("era5_hus_Amon_*.nc"))
    if not files:
        print(f"  {key}: NO FILES"); return
    ds = xr.open_mfdataset(files, combine="by_coords", chunks={"time": 12})
    name = "hus" if "hus" in ds.data_vars else next(iter(ds.data_vars))
    da = _annual(_sel_850(_norm(ds[name])))
    g, t = _means(da)
    g = g.compute().values.ravel(); t = t.compute().values.ravel()
    years = da["time"].values.astype(int)
    ds.close()
    _write(key, years, g[None, :], t[None, :], [], len(files))


def do_aimip(force=False, only=None):
    for mdir, grid, key in AIMIP_MODELS:
        if only and key not in only:
            continue
        if _exists(key) and not force:
            print(f"  {key}: exists, skipping"); continue
        files = sorted((AIMIP_ROOT / mdir / "hus" / "Amon").glob(f"*{grid}*.nc"))
        if not files:
            print(f"  {key}: NO FILES under {mdir}/hus/Amon/*{grid}*"); continue
        gs, ts, labs, yrs = [], [], [], None
        for f in files:
            try:
                d = xr.open_dataset(f, chunks={"time": 12})
                nm = "hus" if "hus" in d.data_vars else next(iter(d.data_vars))
                da = _annual(_sel_850(_norm(d[nm])))
                g, t = _means(da)
                gs.append(np.asarray(g.compute().values).ravel())
                ts.append(np.asarray(t.compute().values).ravel())
                y = da["time"].values.astype(int)
                yrs = y if yrs is None else yrs
                if len(y) != len(yrs):
                    print(f"     {f.name}: {len(y)} yr vs {len(yrs)}, skipped")
                    gs.pop(); ts.pop(); d.close(); continue
                labs.append(next((p for p in f.stem.split("_")
                                  if p.startswith("r") and "i" in p), f.stem))
                d.close()
            except Exception as e:
                print(f"     {f.name}: {type(e).__name__} {e}")
        if gs:
            _write(key, yrs, np.vstack(gs), np.vstack(ts), labs, len(files))


def _do_tiffany(dirpath, key, force=False):
    if _exists(key) and not force:
        print(f"  {key}: exists, skipping"); return
    files = sorted(dirpath.glob("*.nc"))
    if not files:
        print(f"  {key}: NO FILES"); return
    gs, ts, labs, yrs = [], [], [], None
    for f in files:
        try:
            d = xr.open_dataset(f, chunks={"time": 12})
            nm = "hus" if "hus" in d.data_vars else next(iter(d.data_vars))
            da = _annual(_sel_850(_norm(d[nm])))
            g, t = _means(da)
            gv = np.atleast_2d(np.asarray(g.compute().values))
            tv = np.atleast_2d(np.asarray(t.compute().values))
            y = da["time"].values.astype(int)
            if yrs is None:
                yrs = y
            if len(y) != len(yrs):
                # align on the common years rather than dropping the model
                common = np.intersect1d(y, yrs)
                gv = gv[:, np.isin(y, common)]; tv = tv[:, np.isin(y, common)]
                keep = np.isin(yrs, common)
                gs = [a[keep] if a.ndim == 1 else a[:, keep] for a in gs]
                ts = [a[keep] if a.ndim == 1 else a[:, keep] for a in ts]
                yrs = common
            mids = ([str(x) for x in d["member_id"].values]
                    if "member_id" in d.coords
                    and d["member_id"].dtype.kind in "US" else None)
            for i in range(gv.shape[0]):
                gs.append(gv[i]); ts.append(tv[i])
                labs.append(mids[i] if mids else f"{f.stem}_m{i+1}")
            d.close()
        except Exception as e:
            print(f"     {f.name}: {type(e).__name__} {e}")
    if gs:
        _write(key, yrs, np.vstack(gs), np.vstack(ts), labs, len(files))


def _do_ace2(dirpath, key, force=False):
    if _exists(key) and not force:
        print(f"  {key}: exists, skipping"); return
    files = sorted(dirpath.glob("ace2-era5.1980-*.hus_mon.plevs.nc"))
    if not files:
        print(f"  {key}: NO FILES"); return
    gs, ts, labs, yrs = [], [], [], None
    for f in files:
        try:
            d = xr.open_dataset(f, chunks={"time": 12})
            nm = "Q" if "Q" in d.data_vars else (
                "hus" if "hus" in d.data_vars else next(iter(d.data_vars)))
            da = _annual(_sel_850(_norm(d[nm])))
            g, t = _means(da)
            y = da["time"].values.astype(int)
            if yrs is None:
                yrs = y
            if len(y) != len(yrs):
                print(f"     {f.name}: {len(y)} yr vs {len(yrs)}, skipped")
                d.close(); continue
            gs.append(np.asarray(g.compute().values).ravel())
            ts.append(np.asarray(t.compute().values).ravel())
            labs.append(f.stem.split(".")[1])
            d.close()
        except Exception as e:
            print(f"     {f.name}: {type(e).__name__} {e}")
    if gs:
        _write(key, yrs, np.vstack(gs), np.vstack(ts), labs, len(files))


def do_ngcm37(force=False):
    key = "ngcm"
    if _exists(key) and not force:
        print(f"  {key}: exists, skipping"); return
    zs = sorted(glob.glob(NGCM37_ZARRS))
    if not zs:
        print(f"  {key}: NO ZARRS"); return
    gs, ts, labs, yrs = [], [], [], None
    for z in zs:
        try:
            d = xr.open_zarr(z, consolidated=True)
            nm = next((v for v in ("specific_humidity", "hus", "q")
                       if v in d.data_vars), None)
            if nm is None:
                print(f"     {os.path.basename(z)}: no humidity var"); continue
            da = _annual(_sel_850(_norm(d[nm])))
            g, t = _means(da)
            y = da["time"].values.astype(int)
            if yrs is None:
                yrs = y
            if len(y) != len(yrs):
                print(f"     {os.path.basename(z)}: {len(y)} yr, skipped")
                continue
            gs.append(np.asarray(g.compute().values).ravel())
            ts.append(np.asarray(t.compute().values).ravel())
            labs.append(os.path.basename(z).replace(".zarr", ""))
        except Exception as e:
            print(f"     {os.path.basename(z)}: {type(e).__name__} {e}")
    if gs:
        _write(key, yrs, np.vstack(gs), np.vstack(ts), labs, len(zs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=None,
                    help="era5 aimip amip amip_piforcing ace2_37 ace2_fixed ngcm")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict --sources aimip to these output keys")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    want = set(a.sources or ([] if not a.all else
               ["era5", "aimip", "amip", "amip_piforcing",
                "ace2_37", "ace2_fixed", "ngcm"]))
    if not want:
        ap.error("give --sources or --all")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "era5" in want:
        print("ERA5:");            do_era5(a.force)
    if "aimip" in want:
        print("AIMIP models:");    do_aimip(a.force, a.only)
    if "amip" in want:
        print("AMIP:");            _do_tiffany(AMIP_DIR, "amip", a.force)
    if "amip_piforcing" in want:
        print("AMIP-piForcing:");  _do_tiffany(AMIP_PIF_DIR, "amip-piforcing", a.force)
    if "ace2_37" in want:
        print("ACE2-37:");         _do_ace2(ACE2_37_DIR, "ace2_37", a.force)
    if "ace2_fixed" in want:
        print("ACE2-fixed:");      _do_ace2(ACE2_FIXED_DIR, "ace2_fixed", a.force)
    if "ngcm" in want:
        print("NeuralGCM-37:");    do_ngcm37(a.force)


if __name__ == "__main__":
    main()
