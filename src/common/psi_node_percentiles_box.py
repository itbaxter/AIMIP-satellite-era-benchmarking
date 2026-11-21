"""ERA5 percentile within each ensemble at wave-train centres, using boxes instead of points.

Box = ERA5 centre +/- 10 deg lat, +/- 25 deg lon (tropical boxes clipped at 3 deg from the
equator). Two metrics, applied identically to ERA5 and every member:
  mean    area-weighted box mean
  extreme each field's own extremum of the centre's sign inside the box (position-free)
Out-of-range rule as in the manuscript: 5-95% for ensembles with >= 10 members, full range otherwise.
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import numpy as np
import plot_fig6_wavepath_profiles as f

DLAT, DLON = 10.0, 25.0
era = f.load("era5").isel(member_id=0)
nh, sh = f.find_centres(era, f.NH_CENTRES), f.find_centres(era, f.SH_CENTRES)
nodes = {"C. Pacific N (cyclone)": (nh[0], -1), "C. Pacific S (cyclone)": (sh[0], +1),
         "Labrador (anticyclone)": (nh[3], +1)}
keys = [k for _, ks in f.GROUPS for k in ks]
data = {k: f.load(k) for k in keys}


def box_stats(da, la, lo, sign):
    a, b = la - DLAT, la + DLAT
    if la > 0:
        a = max(a, 3.0)
    else:
        b = min(b, -3.0)
    sub = da.sel(lat=slice(a, b), lon=slice(lo - DLON, lo + DLON))
    w = np.cos(np.radians(sub["lat"]))
    mean = sub.weighted(w).mean(["lat", "lon"]).values
    ext = sign * (sign * sub).max(["lat", "lon"]).values
    return np.atleast_1d(mean), np.atleast_1d(ext), (a, b)


def pct_flag(v, e):
    pct = 100 * (np.sum(v < e) + 0.5 * np.sum(v == e)) / v.size
    lo_, hi_ = (np.percentile(v, [5, 95]) if v.size >= 10 else (v.min(), v.max()))
    return pct, (e < lo_ or e > hi_)


for name, ((_, la, lo, ca, _), sign) in nodes.items():
    em, ee, (a, b) = box_stats(era, la, lo, sign)
    print(f"\n{name}: box {a:+.1f} to {b:+.1f}N, {lo - DLON:.0f}-{lo + DLON:.0f}E; ERA5 mean {em[0]:+.2f}, extreme {ee[0]:+.2f}")
    print(f"  {'ensemble':<18}{'n':>4} | {'mean':>7}{'pct':>6}{'out':>5} | {'extreme':>8}{'pct':>6}{'out':>5}")
    for k in keys:
        m, x, _ = box_stats(data[k], la, lo, sign)
        pm, om = pct_flag(m, em[0])
        px, ox = pct_flag(x, ee[0])
        print(f"  {k:<18}{m.size:>4} | {m.mean():>+7.2f}{pm:>5.0f}%{'  *' if om else '':>5} | "
              f"{x.mean():>+8.2f}{px:>5.0f}%{'  *' if ox else '':>5}")
