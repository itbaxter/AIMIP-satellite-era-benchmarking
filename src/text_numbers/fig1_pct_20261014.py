# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
import os
import numpy as np
src = open(_os.path.join(_SRC_DIR, 'main_figures', 'fig1_land_temperature_trends.py')).read().rsplit('\nmain()', 1)[0]
g = {'__name__': 'fig1mod', '__file__': _os.path.join(_SRC_DIR, 'main_figures', 'fig1_land_temperature_trends.py')}
exec(compile(src, 'fig1mod', 'exec'), g)
ts = g['_all_timeseries']()
mem = {}
for name, ds in ts.items():
    t = g['compute_trends_from_timeseries'](ds, 1981, 2014)
    a = np.asarray(t['land_trends'], float)
    mem[name] = a[np.isfinite(a) & (np.abs(a) > 1e-3)]
AIMIP = ['NeuralGCM', 'NeuralGCM-HRD', 'ACE2-1-ERA5', 'MD-1p5', 'DLESyM', 'ArchesWeather', 'ArchesWeatherGen', 'cBottle-1-3']
ALLAI = AIMIP + ['ace2_37', 'ace2']
def rep(label, keys):
    x = np.concatenate([mem[k] for k in keys if k in mem]); m = np.array([mem[k].mean() for k in keys if k in mem])
    p5, p95 = np.percentile(x, [5, 95])
    print(f"{label:<42s} members n={x.size:3d}: 5-95% {p5:+.2f} to {p95:+.2f}  (min {x.min():+.2f}, max {x.max():+.2f}) | ensemble means n={m.size}: {m.min():+.2f} to {m.max():+.2f}")
rep('AIMIP submissions (5-member each)', AIMIP)
rep('AIMIP submissions without MD-1p5', [k for k in AIMIP if k != 'MD-1p5'])
rep('All emulators (incl. ACE2 37-member runs)', ALLAI)
rep('AMIP', ['amip'])
rep('AMIP + AMIP-piForcing', ['amip', 'amip_piForcing'])
