#!/usr/bin/env python
"""
Subtropical (40-20S) and polar (80-60S) sides of the SH DJF 250 hPa temperature contrast used in
Fig. 4d (compute_sh_djf_ta_grad_100_250.py --levels 250), per member, 1981-2014 OLS trends per
34 yr. Same inputs, season convention and band means; the contrast recomputed from the two sides
is checked against data/sh_djf_ta_grad_250/ before anything is reported (user question
2026-11-12: why AMIP overestimates the contrast while capturing the jet shift).

    python compute_sh_djf_ta250_components.py --sources ERA5 amip_piforcing ...
Output: data/sh_djf_ta250_components/{source}.npz (labels, subtrop, polar trends).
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

BASE_DIR = paths.CTB_DIR
sys.path.insert(0, BASE_DIR)
import compute_sh_djf_jet_index as cj  # noqa: E402
import compute_sh_djf_ta_grad_100_250 as g  # noqa: E402
from utils.variant_files import unique_member_files  # noqa: E402

LEV = 250.0
YRS = np.arange(1981, 2015)
OUT = os.path.join(BASE_DIR, "data", "sh_djf_ta250_components")
REF = os.path.join(BASE_DIR, "data", "sh_djf_ta_grad_250")


def trend(d):
    y = [d.get(int(t), np.nan) for t in YRS]
    return np.polyfit(YRS.astype(float), y, 1)[0] * YRS.size if np.all(np.isfinite(y)) else np.nan


def zm_members(source):
    path, vname, offset = g.ZM_SOURCES[source]
    da = xr.open_dataset(path, decode_times=False)[vname].rename({"latitude": "lat", "level": "lev"})
    if "member_id" not in da.dims:
        da = da.expand_dims(member_id=[0])
    for j in range(da.sizes["member_id"]):
        m = da.isel(member_id=j).load()
        lev = m["lev"].values
        z = m.isel(lev=int(np.flatnonzero(np.isclose(lev, LEV))[0]))
        lab = str(da["member_id"].values[j]) if da.sizes["member_id"] > 1 else "single"
        yield lab, (g._season_dict_from_labels(cj._band(z, g.BAND1), offset),
                    g._season_dict_from_labels(cj._band(z, g.BAND2), offset))


def monthly_members(source):
    pattern, vname, lev, scale = g.MONTHLY_SOURCES[source]
    level = 200.0 if source in g.PROXY_LEVELS else LEV
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    for path in unique_member_files(sorted(glob.glob(pattern)), context=f"{source}/ta"):
        with xr.open_dataset(path, decode_times=coder) as ds:
            if vname not in ds:
                continue
            da = ds[vname]
            if "member_id" in da.dims:
                mids = [str(m) for m in da["member_id"].values]
                if any(m == "" for m in mids):
                    continue
                parts = [da.isel(member_id=j) for j in range(len(mids))]
            else:
                mids, parts = [cj._member_id_from_path(path)], [da]
            for mid, part in zip(mids, parts):
                part = part.assign_coords({lev: part[lev] * scale}).rename({lev: "lev"})
                yrs = part["time"].dt.year
                part = part.isel(time=np.flatnonzero(((yrs >= 1979) & (yrs <= 2022)).values))
                if part.sizes["time"] == 0:          # e.g. GISS-E2-1-G amip-piForcing ends in 1971
                    yield mid, ({}, {})
                    continue
                k = int(np.flatnonzero(np.isclose(part["lev"].values, level, atol=0.01))[0])
                zm = cj._sel_range(part.isel(lev=[k]), "lat", -81, -19).load().mean("lon").squeeze("lev", drop=True)
                yield mid, (cj.seasonal_complete(cj._band(zm, g.BAND1), "djf"),
                            cj.seasonal_complete(cj._band(zm, g.BAND2), "djf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for s in a.sources:
        gen = zm_members(s) if s in g.ZM_SOURCES else monthly_members(s)
        labs, sub, pol = [], [], []
        for lab, (d1, d2) in gen:
            labs.append(lab)
            sub.append(trend(d1))
            pol.append(trend(d2))
        sub, pol = np.array(sub), np.array(pol)
        ref = xr.open_dataset(os.path.join(REF, f"ta_{s}_djf_sh_grad_250_1979_2022.nc"))
        rv = ref["timeseries"].sel(time=YRS).values
        rt = np.array([np.polyfit(YRS.astype(float), y, 1)[0] * YRS.size if np.all(np.isfinite(y)) else np.nan
                       for y in rv])
        ok = np.isfinite(sub - pol) & np.isfinite(rt)
        if ok.sum() == 0 or len(rt) != len(sub) or np.nanmax(np.abs((sub - pol)[ok] - rt[ok])) > 1e-3:
            sys.exit(f"{s}: components do not reproduce data/sh_djf_ta_grad_250 ({ok.sum()} members)")
        np.savez(os.path.join(OUT, f"{s}.npz"), labels=np.array(labs), subtrop=sub, polar=pol)
        print(f"{s:<16} n={ok.sum():>3}  subtrop(40-20S) {np.nanmean(sub[ok]):+.2f} [{np.nanpercentile(sub[ok],5):+.2f},"
              f"{np.nanpercentile(sub[ok],95):+.2f}]  polar(80-60S) {np.nanmean(pol[ok]):+.2f} "
              f"[{np.nanpercentile(pol[ok],5):+.2f},{np.nanpercentile(pol[ok],95):+.2f}]  contrast "
              f"{np.nanmean((sub-pol)[ok]):+.2f}  (check vs Fig. 4d series OK)", flush=True)


if __name__ == "__main__":
    main()
