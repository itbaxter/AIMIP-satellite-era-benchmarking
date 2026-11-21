"""One file per variant label for AIMIP / CMIP-style member files (added 2026-10-09).

cBottle-1-3 r1i1p5f1 exists as two files per variable (an issue of 2026-01-20 covering
197810-202501 and a re-issue of 2026-03-23 covering 197810-202412). Globbing both made the
pipeline count that realization twice. Every loader that builds an ensemble from a list of
member files should pass the list through unique_member_files() (selection followed by the
assert_unique_variants() guard).

Selection rule (user decision 2026-10-09), applied to files of one variant label whose time
coverage overlaps (consecutive time chunks of one run are not duplicates and are all kept):
  1. If the competing files carry an issue/version date, keep the most recent one. The date is a
     vYYYYMMDD path component, or for a top-level copy the newest vYYYYMMDD sibling directory
     holding a file of the same name.
  2. Otherwise keep the file whose time coverage matches the coverage of the other variant labels
     in the same group (the modal coverage).
  3. If neither rule picks exactly one file, raise.
Files without a variant label (ERA5, pre-merged ensembles) pass through unchanged. Data files are
never moved or modified; only the list of paths is filtered.
"""
from __future__ import annotations
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # src/common, for paths.py
import paths  # noqa: E402

import os
import re
from collections import Counter, OrderedDict

_VARIANT_RE = re.compile(r"_(r\d+i\d+p\d+f\d+)_")
_GRID_COV_RE = re.compile(r"_(g[a-z0-9]*)_(\d{6,8})-(\d{6,8})\.nc4?$")
_VERSION_RE = re.compile(r"(?:^|/)v(\d{8})(?:/|$)")


def variant_label(path):
    m = _VARIANT_RE.search(os.path.basename(str(path)))
    return m.group(1) if m else None


def _group_key(path):
    """(directory without version component, filename prefix before the variant, grid)."""
    p = str(path)
    base = os.path.basename(p)
    m = _VARIANT_RE.search(base)
    prefix = base[:m.start()] if m else base
    g = _GRID_COV_RE.search(base)
    grid = g.group(1) if g else ""
    d = _VERSION_RE.sub("/", os.path.dirname(p) + "/").rstrip("/")
    return (d, prefix, grid)


def _coverage(path):
    g = _GRID_COV_RE.search(os.path.basename(str(path)))
    return (g.group(2), g.group(3)) if g else None


def _version(path):
    """Issue date: a vYYYYMMDD path component, else the newest vYYYYMMDD sibling directory that
    holds a file with the same name."""
    p = str(path)
    m = _VERSION_RE.search(os.path.dirname(p) + "/")
    if m:
        return m.group(1)
    d, b = os.path.dirname(p), os.path.basename(p)
    found = []
    try:
        for sub in os.listdir(d or "."):
            mm = re.fullmatch(r"v(\d{8})", sub)
            if mm and os.path.exists(os.path.join(d, sub, b)):
                found.append(mm.group(1))
    except OSError:
        pass
    return max(found) if found else None


def _overlap(fa, fb):
    ca, cb = _coverage(fa), _coverage(fb)
    if ca is None or cb is None:
        return True  # unknown coverage: treat as competing copies
    a0, a1, b0, b1 = (x[:6] for x in (ca[0], ca[1], cb[0], cb[1]))
    return not (a1 < b0 or b1 < a0)


def _competing_sets(fs):
    """Split the files of one variant label into sets of mutually overlapping files."""
    sets = []
    for f in fs:
        for s_ in sets:
            if any(_overlap(f, g) for g in s_):
                s_.append(f)
                break
        else:
            sets.append([f])
    return sets


def select_one_per_variant(files, verbose=True, log=print):
    """Return files with at most one entry per (group, variant label, time chunk), order kept."""
    files = [str(f) for f in files]
    groups = OrderedDict()
    for f in files:
        lab = variant_label(f)
        if lab is None:
            continue
        groups.setdefault(_group_key(f), OrderedDict()).setdefault(lab, []).append(f)
    drop = set()
    for gkey, bylab in groups.items():
        single_cov = Counter(_coverage(fs[0]) for fs in bylab.values() if len(fs) == 1)
        modal = single_cov.most_common(1)[0][0] if single_cov else None
        for lab, allfs in bylab.items():
            for fs in _competing_sets(allfs):
                if len(fs) < 2:
                    continue
                vers = [_version(f) for f in fs]
                keep, rule = None, None
                if any(v is not None for v in vers):
                    vmax = max(v for v in vers if v is not None)
                    cand = [f for f, v in zip(fs, vers) if v == vmax]
                    if len(cand) > 1 and len({os.path.basename(f) for f in cand}) == 1:
                        cand = cand[:1]  # same file reached through a top-level copy and v-dir
                    if len(cand) == 1:
                        keep, rule = cand[0], f"most recent issue v{vmax}"
                if keep is None and modal is not None:
                    cand = [f for f in fs if _coverage(f) == modal]
                    if len(cand) == 1:
                        keep, rule = cand[0], f"coverage {modal[0]}-{modal[1]} matches the other members"
                if keep is None:
                    raise RuntimeError(f"cannot choose one file for variant {lab} among {fs}")
                drop.update(f for f in fs if f != keep)
                if verbose:
                    log(f"[variant_files] {lab}: kept {os.path.basename(keep)} ({rule}); dropped "
                        + ", ".join(os.path.basename(f) for f in fs if f != keep))
    return [f for f in files if f not in drop]


def assert_unique_variants(files, context=""):
    """Fail loudly if two files of one directory/variable share a variant label with overlapping
    coverage. The grid token is ignored here, so a gn and a gr copy of one realization in the same
    ensemble also fail."""
    seen = {}
    for f in map(str, files):
        lab = variant_label(f)
        if lab is None:
            continue
        k = _group_key(f)[:2] + (lab,)
        for g in seen.get(k, []):
            if _overlap(f, g):
                raise RuntimeError(f"duplicate variant label {lab} {context}: {g} and {f}")
        seen.setdefault(k, []).append(f)
    return files


def unique_member_files(files, context="", verbose=True, log=print):
    """select_one_per_variant followed by the assert_unique_variants guard."""
    out = select_one_per_variant(files, verbose=verbose, log=log)
    assert_unique_variants(out, context=context)
    return out


AIMIP_ROOT = paths.AIMIP_RAW_DIR


def aimip_member_files(source_id, variable, grid=None, root=AIMIP_ROOT, table="Amon"):
    """Member files <root>/<source_id>/<variable>/<table>/<variable>_<table>_<source_id>*[grid]*.nc,
    one per variant label (unique_member_files).

    cBottle-1-3 is special: its native HEALPix (gn) files of ua and va were moved into a gn/
    subdirectory on 2026-05-06 and its top level holds both gn and 1x1 remapped gr copies. For
    cBottle the grid defaults to gn (the grid the existing products were built on) and a gn/
    subdirectory is used when it exists."""
    d = os.path.join(root, source_id, variable, table)
    if source_id == "cBottle-1-3":
        grid = grid or "gn"
        if grid == "gn" and os.path.isdir(os.path.join(d, "gn")):
            d = os.path.join(d, "gn")
    import glob as _glob
    pat = f"{variable}_{table}_{source_id}*" + (f"_{grid}_*" if grid else "") + ".nc"
    files = sorted(_glob.glob(os.path.join(d, pat)))
    return unique_member_files(files, context=f"{source_id}/{variable}/{grid or 'any grid'}")
