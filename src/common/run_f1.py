#!/usr/bin/env python
"""
run_f1.py -- render any ClimTrendBench figure with AMIP / AMIP-piForcing
restricted to CMIP6 variant f1, writing into data/figures/reordered_panels_f1/.

    python run_f1.py plot_fig01_hus_ann_combined.py [script args...]

Why a wrapper instead of editing each script
--------------------------------------------
All 17 figure scripts read AMIP, each through its own loader. Editing every one
is a large change with 17 chances to introduce a subtle, silent error. This
wrapper instead hooks two well-defined boundaries:

  1. xarray.open_dataset / open_mfdataset -- if the path is an AMIP or
     AMIP-piForcing source AND the dataset carries recoverable variant labels,
     drop every member whose variant is not f1.
  2. Figure.savefig -- redirect .../reordered_panels/... to
     .../reordered_panels_f1/....

Both are logged. Every filtered file prints "kept N of M", and a summary is
printed at exit, so the filtering is auditable rather than invisible -- which is
the usual objection to monkey-patching, and the reason the log is not optional.

Refusals are loud, never silent
-------------------------------
If a dataset is an AMIP source but its variants cannot be recovered (integer-only
member_id, or the empty member_id strings in ua_CMIP6_GISS-E2-1-G_*), it is left
UNFILTERED and reported under "could not filter". Such a figure is not f1-clean;
the exit summary lists them so they are not mistaken for filtered output.

AIMIP models, ACE2, NeuralGCM and ERA5 are untouched: 'aimip' does not contain
the substring 'amip', so the path test cannot confuse them.
"""

from __future__ import annotations
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import atexit
import os
import re
import runpy
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import xarray as xr  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

import amip_member_filter as amf  # noqa: E402

AMIP_PATH = re.compile(r"amip", re.I)          # 'aimip' does NOT contain 'amip'
SRC_DIR = "reordered_panels"
DST_DIR = "reordered_panels_f1"

_filtered = []      # (path, kept, total)
_refused = []       # (path, reason)
_written = []
_skipped = []
_already = []   # AMIP sources that were already all-f1 (nothing to drop)   # outputs suppressed because an AMIP source was unfilterable


def _looks_amip(path):
    return bool(path) and bool(AMIP_PATH.search(str(path)))


def _maybe_filter(ds, path):
    if not _looks_amip(path):
        return ds
    if "member_id" not in getattr(ds, "dims", {}):
        return ds
    labels = amf.labels_for(ds)
    if labels is None:
        _refused.append((str(path), "integer member_id, no member_labels"))
        return ds
    keep, other, bad = amf.classify(labels)
    # honour a recorded per-member f1 determination (member_is_f1), which
    # decides members whose exact variant is unresolvable but whose f1 status
    # is not -- otherwise the wrapper refuses where select_f1 would proceed
    flags = getattr(ds, "attrs", {}).get("member_is_f1")
    if bad and flags:
        fl = [x for x in str(flags).split(",") if x != ""]
        if len(fl) == len(labels):
            keep, other, bad = amf.classify_with_flags(labels, fl)
    if bad:
        # any unparseable variant -> cannot filter safely (see
        # amip_member_filter.select_f1); leave untouched and report loudly
        _refused.append((str(path),
                         f"{len(bad)}/{len(labels)} labels unparseable "
                         f"(e.g. {labels[bad[0]]!r}) - likely truncated member_id"))
        return ds
    if not other and not bad:
        # Already all f1. Recorded explicitly: otherwise "filtered 0 sources"
        # is ambiguous between "nothing needed dropping" and "the AMIP input
        # was never seen", and the figure's f1-cleanliness cannot be claimed.
        _already.append((str(path), len(labels)))
        return ds
    total = len(labels)
    out = amf.select_f1(ds, strict=False)
    _filtered.append((str(path), out.sizes.get("member_id", 0), total))
    print(f"  [f1] {os.path.basename(str(path))}: kept "
          f"{out.sizes.get('member_id', 0)} of {total}")
    return out


_orig_open = xr.open_dataset
_orig_mf = xr.open_mfdataset


def _open_dataset(path, *a, **k):
    return _maybe_filter(_orig_open(path, *a, **k), path)


def _open_mfdataset(paths, *a, **k):
    ds = _orig_mf(paths, *a, **k)
    p = paths[0] if isinstance(paths, (list, tuple)) and paths else paths
    return _maybe_filter(ds, p)


_orig_savefig = Figure.savefig


def _savefig(self, fname, *a, **k):
    try:
        s = str(fname)
        if f"/{SRC_DIR}/" in s and _refused:
            # A figure whose AMIP input could not be filtered is NOT f1-clean.
            # Writing it into reordered_panels_f1/ would label unfiltered data
            # as filtered, which is worse than producing nothing.
            _skipped.append(s.replace(f"/{SRC_DIR}/", f"/{DST_DIR}/"))
            print(f"  [f1] SKIPPED write ({len(_refused)} unfilterable source(s)): "
                  f"{os.path.basename(s)}")
            return None
        if f"/{SRC_DIR}/" in s:
            s = s.replace(f"/{SRC_DIR}/", f"/{DST_DIR}/")
            os.makedirs(os.path.dirname(s), exist_ok=True)
            _written.append(s)
            fname = s
    except Exception:
        pass
    return _orig_savefig(self, fname, *a, **k)


def _summary():
    print("\n" + "=" * 68)
    print("f1-only run summary")
    print("=" * 68)
    if _filtered:
        print(f"filtered {len(_filtered)} AMIP source(s):")
        for p, k, t in _filtered:
            print(f"   {os.path.basename(p)[:56]:<56} {k:>4} / {t}")
    else:
        print("filtered 0 AMIP sources")
    if _already:
        print(f"\nalready all-f1 ({len(_already)} source(s), nothing dropped):")
        for p_, n in _already:
            print(f"   {os.path.basename(p_)[:56]:<56} {n} member(s)")
    if _refused:
        print(f"\nCOULD NOT FILTER {len(_refused)} AMIP source(s) -- "
              f"these figures are NOT f1-clean:")
        for p, why in _refused:
            print(f"   {os.path.basename(p)[:56]:<56} {why}")
    if _skipped:
        print(f"\nSUPPRESSED {len(_skipped)} output(s): an AMIP source could not "
              f"be filtered, so no f1 figure was written:")
        for w in sorted(set(os.path.basename(x) for x in _skipped)):
            print(f"   {w}")
    if _written:
        print(f"\nwrote {len(_written)} file(s) to {DST_DIR}/:")
        for w in _written:
            print(f"   {os.path.basename(w)}")
    else:
        print(f"\nNOTHING written to {DST_DIR}/ -- the script's output path did "
              f"not contain /{SRC_DIR}/")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    target = sys.argv[1]
    if not os.path.isabs(target):
        for _d in ("main_figures", "supplementary_figures", "common"):
            if os.path.exists(os.path.join(_SRC_DIR, _d, target)):
                target = os.path.join(_SRC_DIR, _d, target)
                break
    xr.open_dataset = _open_dataset
    xr.open_mfdataset = _open_mfdataset
    Figure.savefig = _savefig
    atexit.register(_summary)
    sys.argv = [target] + sys.argv[2:]
    print(f"=== f1-only mode: {os.path.basename(target)} ===")
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
