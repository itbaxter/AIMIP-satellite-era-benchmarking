#!/usr/bin/env python
"""
compute_ta_ace2_fixed_annual.py

Annual zonal-mean ta trends for ACE2-ERA5 fixed CO2, 1981-2014, per member.

Why this exists
---------------
`data/plev_trends/ta_ace2_fixed_annual_trend_clim_1981_2014.nc` exists but is
100% NaN in all 36 members. `_load_ta` in plot_fig01_hus_ann_combined.py
therefore silently falls through to the **JJA** file, and because that has 36
date-labelled members while the hus file has 37 integer-labelled ones, the
per-member pairing fails and the scatter collapses ACE2-fixed to a single
ensemble-mean point plotted with a JJA y-value.

The underlying plev data is fine (36 files, T on 37 levels, 1980-2022), so this
recomputes the annual trends from it.

Member indexing
---------------
Output carries member_id 1..37 matching the hus file's integer indexing, which
follows the sorted member-date order used by the NCL pipeline. The one date
present in hus but missing from ta is written as NaN, so n_ta == n_hus == 37 and
the scatter pairs members directly instead of guessing.

Output: data/../aimip/data/main_trends/ta_ace2_fixed_ann_trend_clim_1981_2014.nc
  (candidate 3 in _load_ta, so it wins over the all-NaN annual file and the
   JJA fallback)
"""

from __future__ import annotations
# Code-release layout: input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import os
import re
from pathlib import Path

import numpy as np
import xarray as xr
import dask
dask.config.set(scheduler="synchronous")

START_YEAR, END_YEAR = 1981, 2014
N_YEARS = END_YEAR - START_YEAR + 1

BASE = Path(paths.CTB_DIR)
TA_DIR = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/ta"))
HUS_DIR = Path(os.path.join(paths.ACE2_RAW_DIR, "ACE2_experiments/ACE2_rs2_co2_clima/plevs/hus"))
OUT = (BASE / ".." / ".." / "aimip" / "data" / "main_trends"
       / f"ta_ace2_fixed_ann_trend_clim_{START_YEAR}_{END_YEAR}.nc").resolve()

_DATE = re.compile(r"1980-(\d{2}-\d{2})")


def _label(p):
    m = _DATE.search(p.name)
    return m.group(1) if m else None


def main():
    # Canonical member order = sorted hus member dates (what member_id 1..N means)
    hus_labels = sorted({_label(p) for p in HUS_DIR.glob("*.nc") if _label(p)})
    ta_files = {_label(p): p for p in sorted(TA_DIR.glob("*.nc")) if _label(p)}
    print(f"hus members: {len(hus_labels)} | ta files: {len(ta_files)}")
    missing = [l for l in hus_labels if l not in ta_files]
    print(f"dates in hus but not ta (will be NaN): {missing}")

    slopes, lev, lat = [], None, None
    for i, lab in enumerate(hus_labels, start=1):
        p = ta_files.get(lab)
        if p is None:
            slopes.append(None)
            continue
        ds = xr.open_dataset(p, chunks={"time": 60})
        t = ds["T"].sel(time=slice(f"{START_YEAR}-01", f"{END_YEAR}-12"))
        # zonal-mean FIRST: collapses lon before anything is realised in memory
        zm = t.mean("lon")
        ann = zm.groupby("time.year").mean("time").compute()   # (year, lev_p, lat)
        ds.close()
        y = ann.values.astype(float)
        n = y.shape[0]
        tt = np.arange(n, dtype=float) - (n - 1) / 2.0
        denom = (tt ** 2).sum()
        sl = np.einsum("t,tkl->kl", tt, y - y.mean(axis=0)) / denom   # K per year
        slopes.append(sl)
        if lev is None:
            lev = ann["lev_p"].values
            lat = ann["lat"].values
        print(f"  member {i:>2} ({lab}): T250 trop-mean slope = "
              f"{np.nanmean(sl[np.argmin(np.abs(lev - 250.0))][np.abs(lat) <= 20]):+.5f} K/yr")

    shape = (len(hus_labels), lev.size, lat.size)
    arr = np.full(shape, np.nan)
    for i, sl in enumerate(slopes):
        if sl is not None:
            arr[i] = sl

    out = xr.Dataset(
        {"slope": (("member_id", "lev_p", "lat"), arr)},
        coords={"member_id": np.arange(1, len(hus_labels) + 1),
                "lev_p": lev, "lat": lat},
        attrs={
            "title": "ACE2-ERA5 fixed CO2 annual zonal-mean ta trend",
            "units": "K per year",
            "period": f"{START_YEAR}-{END_YEAR}",
            "source": str(TA_DIR),
            "note": ("member_id matches the hus file's integer indexing "
                     "(sorted member-date order); dates absent from the ta "
                     f"archive are NaN: {missing}"),
            "created_by": "compute_ta_ace2_fixed_annual.py",
        },
    )
    out["slope"].attrs["units"] = "K year-1"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".nc.tmp")
    out.to_netcdf(tmp, encoding={"slope": {"dtype": "float32", "zlib": True,
                                           "complevel": 4}})
    os.replace(tmp, OUT)
    print(f"\nWrote {OUT}")
    print(f"  members with data: {sum(s is not None for s in slopes)}/{len(hus_labels)}")


if __name__ == "__main__":
    main()
