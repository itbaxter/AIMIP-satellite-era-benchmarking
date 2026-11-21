#!/usr/bin/env python
"""
amip_member_filter.py

Select AMIP / AMIP-piForcing members by CMIP6 variant (ripf) at plot time.

Why this is not trivial
-----------------------
Only some derived products keep the variant. `main_trends/*_ann_trend_clim_*`
store a comma-separated `member_labels` global attribute aligned with the
integer `member_id`; the raw archives under
/project/tas1/itbaxter/for-tiffany/amip*/ carry string member_id values
directly. Everything else (`*_itrend*`, `surface_trends/*`,
`domain_timeseries/*`) stores integers only, and the member set is a
data-dependent subset of the raw archive, so the variant CANNOT be recovered
after the fact -- those products must be regenerated before they can be
filtered. `labels_for()` returns None in that case and callers must not guess.

Default rule (F1_ONLY)
----------------------
Keep only members whose variant ends in f1, so every retained member shares a
forcing implementation. Note this drops entire centres that never published an
f1 AMIP variant -- HadGEM3-GC31-LL/-MM and UKESM1-* (f3/f2), MIROC-ES2L and
CNRM-* (f2) -- which is a deliberate consequence, not an oversight:

    amip hus : 154 -> 128 members, 37 -> 29 models
    amip ta  : 154 -> 131 members, 34 -> 29 models
    amip ua  : 141 -> 104 members, 30 -> 24 models
    amip va  : 141 -> 119 members, 30 -> 25 models
    piForcing:  15 ->  13 members,  6 ->  5 models (HadGEM3-GC31-LL dropped)

Known bad input: ua_CMIP6_GISS-E2-1-G_Amon_amip_1850-2015.nc has six members
with EMPTY member_id strings. They carry no variant and are dropped by any
f-rule; `classify()` reports them separately rather than silently.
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

import re

import numpy as np

# Some products append a trailing index to the variant ("CESM2_r1i1p1f1_1"),
# so the variant is not always at the end of the string. An end-anchored
# pattern rejected 12 perfectly good products as "unparseable".
VARIANT_RE = re.compile(r"r(\d+)i(\d+)p(\d+)f(\d+)(?:_(?:\d+|g[nr]\d*))?\s*$")

#: Members dropped by name in addition to the f1 rule (applied in classify / classify_with_flags,
#: so run_f1.py, select_f1, f1_indices and filter_values all drop them). Added 2026-10-11 with user
#: approval; the same member is in plot_fig6_wavepath_profiles.EXCLUDE. Matched on the label with
#: any trailing index removed ("CMCC-CM2-HR4_r1i1p1f1_1" also matches).
EXCLUDE_MEMBERS = {
    "CMCC-CM2-HR4_r1i1p1f1": "AMIP run does not follow the prescribed SST in 2013-2014 (tropical-mean tas anomaly vs 2006-2010 -0.39 K in 2013 and -0.44 K in 2014, other AMIP models +0.03 to +0.26 K); Fig. 2 tropical T250 trend 0.381 vs AMIP median 0.885 K/34yr",
}
_EXCL_RE = re.compile(r"^(.*?r\d+i\d+p\d+f\d+)(?:_(?:\d+|g[nr]\d*))?\s*$")


def excluded(label):
    """True if the member label is in EXCLUDE_MEMBERS (trailing index ignored)."""
    if label is None:
        return False
    m = _EXCL_RE.match(str(label).strip())
    return (m.group(1) if m else str(label).strip()) in EXCLUDE_MEMBERS


#: figures that filter should apply to; other sources pass through untouched
AMIP_KEYS = {"amip", "AMIP", "amip_piforcing", "AMIP-piForcing",
             "amip-piForcing", "amip_piForcing"}


def forcing_index(label):
    """Return the f index of a variant label, or None if unparseable."""
    if label is None:
        return None
    m = VARIANT_RE.search(str(label).strip())
    return int(m.group(4)) if m else None


def labels_for(ds):
    """Variant labels aligned with member_id, or None if unrecoverable.

    Order of preference:
      1. string-valued member_id coordinate (raw archives)
      2. `member_labels` global attribute, length-checked against member_id
    Returns None when neither is available -- the caller must then refuse to
    filter rather than assume an ordering.
    """
    if "member_id" not in getattr(ds, "dims", {}) and "member_id" not in getattr(ds, "coords", {}):
        return None
    n = ds.sizes.get("member_id") if hasattr(ds, "sizes") else None
    coord_labels = None
    try:
        v = ds["member_id"].values
        if getattr(v, "dtype", None) is not None and v.dtype.kind in "US":
            coord_labels = [str(x) for x in np.atleast_1d(v)]
    except Exception:
        pass
    attr_labels = None
    lab = getattr(ds, "attrs", {}).get("member_labels")
    if lab:
        parts = [x for x in str(lab).split(",") if x != ""]
        if n is None or len(parts) == n:
            attr_labels = parts
    # Prefer whichever source actually yields variants. The coordinate is not
    # always the better one: ta_amip_piforcing_ann_trend_clim stores '1'..'8'
    # as STRINGS in the coord while the real labels live in member_labels, so a
    # coord-first rule returned unusable digits.
    def _has_variant(ls):
        return bool(ls) and any(VARIANT_RE.search(str(x)) for x in ls)
    if _has_variant(coord_labels):
        return coord_labels
    if _has_variant(attr_labels):
        return attr_labels
    return coord_labels if coord_labels is not None else attr_labels


def classify_with_flags(labels, flags):
    """classify() but using a recorded per-member f1 determination.

    `member_is_f1` ("1"/"0"/"?") is written by repair_member_labels.py for
    members whose variant could not be pinned to one label but whose f1 status
    is nonetheless decided (e.g. candidates f2 and f4 only). "?" stays
    unparseable so the caller still refuses.
    """
    f1, other, bad = [], [], []
    for i, fl in enumerate(flags):
        if excluded(labels[i]):
            other.append(i)            # EXCLUDE_MEMBERS: dropped like a non-f1 member
        elif fl == "1":
            f1.append(i)
        elif fl == "0":
            other.append(i)
        else:
            bad.append(i)
    return f1, other, bad


def classify(labels):
    """Split labels into (f1, other_f, unparseable) index lists."""
    f1, other, bad = [], [], []
    for i, l in enumerate(labels):
        f = forcing_index(l)
        if f is None:
            bad.append(i)
        elif excluded(l):
            other.append(i)            # EXCLUDE_MEMBERS: dropped like a non-f1 member
        elif f == 1:
            f1.append(i)
        else:
            other.append(i)
    return f1, other, bad


def f1_indices(ds, strict=True):
    """Indices of f1 members along member_id.

    strict=True  -> raise if the variant cannot be recovered (default; keeps a
                    silently-unfiltered figure from being written).
    strict=False -> return None, meaning "cannot filter, leave as-is".
    """
    labels = labels_for(ds)
    if labels is None:
        if strict:
            raise ValueError(
                "member variant unrecoverable: this product stores integer "
                "member_id with no member_labels attribute. Regenerate it with "
                "the patched process_trends_* writers before filtering.")
        return None
    return classify(labels)[0]


def select_f1(ds, strict=True, report=None):
    """Return ds with only f1 members along member_id."""
    labels = labels_for(ds)
    if labels is None:
        if strict:
            raise ValueError("member variant unrecoverable; cannot select f1")
        return ds
    keep, other, bad = classify(labels)
    flags = getattr(ds, "attrs", {}).get("member_is_f1")
    if bad and flags:
        fl = [x for x in str(flags).split(",") if x != ""]
        if len(fl) == len(labels):
            keep, other, bad = classify_with_flags(labels, fl)
    if bad:
        # ANY unparseable label means we cannot know that member's variant, so
        # it must not be silently discarded as "not f1". This bites on the
        # eswj_spatial products, whose member_id string dtype is fixed by the
        # FIRST label's length (<U14 / <U19), silently truncating every longer
        # label and stripping its trailing f# -- e.g. CanESM5_r1i1p2f1 ->
        # 'CanESM5_r1i1p2'. Dropping those would have left AMIP-piForcing with
        # 1 of 8 members and AMIP with 59 of 121, both wrong.
        msg = (f"{len(bad)} of {len(labels)} member label(s) carry no parseable "
               f"ripf variant (e.g. {labels[bad[0]]!r}) -- likely TRUNCATED "
               f"member_id; refusing to filter")
        if strict:
            raise ValueError(msg)
        print(f"  WARNING: {msg}; leaving members unfiltered")
        return ds
    if not keep and bad and not other:
        # Labels exist but none parse as a CMIP6 variant -- that means the
        # labels are not variants at all (e.g. bare filenames, or the empty
        # member_id strings in ua_CMIP6_GISS-E2-1-G_*). Returning an empty
        # ensemble here would silently blank a panel, so refuse instead.
        msg = (f"{len(bad)} member label(s) carry no ripf variant "
               f"(e.g. {labels[bad[0]]!r}); refusing to filter")
        if strict:
            raise ValueError(msg)
        print(f"  WARNING: {msg}; leaving members unfiltered")
        return ds
    if report is not None:
        report.update({"kept": len(keep), "dropped_nonf1": len(other),
                       "dropped_unparseable": len(bad),
                       "dropped_labels": [labels[i] for i in other + bad]})
    if not keep:
        return ds.isel(member_id=slice(0, 0))
    out = ds.isel(member_id=keep)
    out.attrs["member_labels"] = ",".join(labels[i] for i in keep)
    out.attrs["member_filter"] = ("f1-only (variant ...f1), minus EXCLUDE_MEMBERS: "
                                  + ",".join(sorted(EXCLUDE_MEMBERS)))
    return out


def filter_values(values, labels, strict=True):
    """Filter a plain 1-D array of per-member values using explicit labels."""
    values = np.asarray(values)
    if labels is None or len(labels) != values.size:
        if strict:
            raise ValueError(
                f"cannot filter: {values.size} values vs "
                f"{0 if labels is None else len(labels)} labels")
        return values
    keep = classify(list(labels))[0]
    return values[np.asarray(keep, dtype=int)] if keep else values[:0]
