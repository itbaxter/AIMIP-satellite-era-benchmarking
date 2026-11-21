"""As kp2_p5_95_table_20261015.py, plus AIMIP and all-emulator pools without MD-1p5 (co-author question, 2026-11-04).
Pooled 5th-95th percentile member ranges (1981-2014 trends per 34 yr), members pooled with equal weight; width ratio is
relative to the physics-based pool of the same metric. Run from ClimTrendBench/main with PYTHONPATH=."""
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
sys.argv = [sys.argv[0]]
import diag_mip_spread_table as t
import diag_within_model_spread as d
PHYS = ["AMIP", "AMIP_PIFORCING", "amip", "amip_piforcing"]
BIG = ["NGCM", "NeuralGCM37", "ACE2_37", "ACE2_FIXED"]
DROP = {"MD-1p5", "MD1P5", "md-1p5"}
def arr(data, k):
    x = np.asarray(data[k][0], float); return x[np.isfinite(x)]
metrics = [("Land 2 m T", t.tas_land()), ("Tropical T250", d.from_f3("t250")), ("Tropical T850", t.t850()),
           ("Tropical ocean q850", d.from_f3("q850_ocean")), ("SH DJF jet", d.from_fig4("ua")), ("SH DJF gradient", d.from_fig4("ta"))]
W, F = d.from_fig5()
metrics += [("Wave-train W", W), ("Wave-activity flux", F), ("Gill couplet", d.from_gill())]
for name, data in metrics:
    keys = [k for k in data if k.upper() != "ERA5"]
    era = [k for k in data if k.upper() == "ERA5"]
    e = float(np.nanmean(arr(data, era[0]))) if era else np.nan
    P = [k for k in keys if k in PHYS]; B = [k for k in keys if k in BIG]; S = [k for k in keys if k not in P + B]
    Sx = [k for k in S if k not in DROP]
    out = []
    for lab, ks in (("phys", P), ("AIMIP", S), ("AIMIP-noMD", Sx), ("allAI", S + B), ("allAI-noMD", Sx + B)):
        x = np.concatenate([arr(data, k) for k in ks]); lo, hi = np.percentile(x, [5, 95])
        pc = 100 * np.mean(x < e) if np.isfinite(e) else np.nan
        out.append((lab, x.size, lo, hi, pc))
    wp_ = out[0][3] - out[0][2]
    print(f"{name}  ERA5 {e:+.3f}")
    for lab, n, lo, hi, pc in out:
        print(f"    {lab:<11s} n={n:3d}  {lo:+.3f} to {hi:+.3f}  width {hi-lo:.3f}  ratio x{(hi-lo)/wp_:.2f}  ERA5 pct {pc:.0f}")
    print("    AIMIP keys:", S, "| dropped:", sorted(set(S) - set(Sx)))
