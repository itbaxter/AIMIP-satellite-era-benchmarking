"""5th-95th percentile spreads of the Fig. 6 Gill couplet G and its two gyres (eddy psi250 trend, 1981-2014), per ensemble and
pooled by model class (members with equal weight). Same members as Fig. 6 (fig7_matsuno_gill, DROP_MODELS applied).
Run from ClimTrendBench/main with PYTHONPATH=. (2026-10-15)."""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import sys
sys.argv = [sys.argv[0], "--lobes"]
import numpy as np
import fig7_matsuno_gill as f6
wp, pb = f6.wp, f6.pb
nodes = pb.nodes
era = wp.load("era5").isel(member_id=0)
eN, eS = (float(np.asarray(x)[0]) for x in f6.lobe_strengths(era, nodes))
eG = 0.5 * (eN + eS)
print(f"ERA5 N {eN:.2f} S {eS:.2f} G {eG:.2f}")
def pct(v, e): return 100 * (np.sum(v < e) + 0.5 * np.sum(v == e)) / v.size
def row(name, G, e):
    p5, p50, p95 = np.percentile(G, [5, 50, 95])
    print(f"  {name:<34s} n={G.size:3d} mean {G.mean():5.2f} ({G.mean()/e:.2f})  5th {p5:5.2f}  median {p50:5.2f}  95th {p95:5.2f}  width {p95-p5:4.2f}  min {G.min():5.2f} max {G.max():5.2f}  ERA5 pct {pct(G, e):3.0f}")
out = {}
for key, vk in f6.KEYMAP.items():
    da = wp.load(key)
    N, S = (np.asarray(x) for x in f6.lobe_strengths(da, nodes))
    labs = f6.wp_labels(key)
    keep = np.array([l.split("_")[0] not in f6.DROP_MODELS.get(key, ()) for l in labs])
    out[vk] = 0.5 * (N[keep] + S[keep])
print("keys:", list(out))
print("G (1e6 m2/s per 34 yr)")
for k, G in out.items(): row(k, G, eG)
PHYS = [k for k in out if "amip" in k.lower() or "piforc" in k.lower()]
AI = [k for k in out if k not in PHYS]
BIG = [k for k in AI if k in ("NGCM", "ACE2_37", "ACE2_FIXED")]
SUB = [k for k in AI if k not in BIG]
print("phys:", PHYS, "| big:", BIG, "| sub:", SUB)
cat = lambda ks: np.concatenate([out[k] for k in ks])  # noqa: E731
row("POOLED physics", cat(PHYS), eG)
row("POOLED AIMIP submissions", cat(SUB), eG)
row("POOLED AIMIP w/o MD-1p5", cat([k for k in SUB if "MD" not in k]), eG)
row("POOLED all emulators", cat(AI), eG)
