# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import sys
import numpy as np
from scipy import stats
sys.argv = [sys.argv[0]]
import plot_sh_djf_jet_shift_violin as base
import plot_sh_djf_jet_shift_violin_era5zm   # applies the manuscript display/f1 settings
ua, um, _, _ = base.load_trends("ua")
ta, tm, _, _ = base.load_trends("ta")
print("keys ua:", list(ua)); print("keys ta:", list(ta))
def r(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    rr, p = stats.pearsonr(x[ok], y[ok]); return f"r={rr:+.2f} p={p:.3f} n={ok.sum()}"
keys = [k for k in ua if k in ta and k != "ERA5"]
mu = {k: np.nanmean(ua[k]) for k in keys}; mt = {k: np.nanmean(ta[k]) for k in keys}
AI = [k for k in keys if k not in ("AMIP", "AMIP_PIFORCING")]
sets = {"all ensembles": keys, "AI only": AI,
        "all w/o MD-1p5, ACE2_FIXED, ACE2-ERA5(1)": [k for k in keys if k not in ("MD-1p5", "ACE2_FIXED", "ACE2-ERA5")],
        "AI w/o MD-1p5, ACE2_FIXED, ACE2-ERA5(1)": [k for k in AI if k not in ("MD-1p5", "ACE2_FIXED", "ACE2-ERA5")]}
print("\nAcross ensemble means (ta gradient vs ua jet index):")
for n, ks in sets.items(): print(f"  {n:<42s}", r([mt[k] for k in ks], [mu[k] for k in ks]))
print("\nAcross members (matched by label):")
def matched(k):
    lu = [str(x) for x in um[k]]; lt = [str(x) for x in tm[k]]
    common = [l for l in lu if l in lt]
    return (np.array([ta[k][lt.index(l)] for l in common]), np.array([ua[k][lu.index(l)] for l in common]))
for k in keys:
    x, y = matched(k)
    if x.size >= 5: print(f"  within {k:<18s}", r(x, y))
X = np.concatenate([matched(k)[0] for k in ["AMIP"]]); Y = np.concatenate([matched(k)[1] for k in ["AMIP"]])
print("  AMIP pooled members       ", r(X, Y))
X = np.concatenate([matched(k)[0] for k in AI]); Y = np.concatenate([matched(k)[1] for k in AI])
print("  AI pooled members         ", r(X, Y))
print("\nERA5 ta, ua:", ta.get("ERA5"), ua.get("ERA5"))
