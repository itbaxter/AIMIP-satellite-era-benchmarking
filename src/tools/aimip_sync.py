#!/usr/bin/env python
"""
aimip_sync.py: check, update and organize the local AIMIP archive against the DKRZ S3 bucket.

The DKRZ endpoint (https://s3.eu-dkrz-1.dkrz.cloud, bucket ai-mip, anonymous) refuses requests from
the Mac and from the Midway3 login nodes (HTTP 403, "administrative rules"); run --check/--download
on a Midway3 compute node (see aimip_sync.sbatch). --organize is local-only and runs anywhere.

Modes (combine as needed; nothing is written unless a writing mode is given with --apply):
  --check      list the newest issue (vYYYYMMDD) of every source/variable/table/member/grid on S3,
               compare with the local archive, write a report (CSV + text). Read-only.
  --download   fetch files that are missing locally, belong to a newer issue, or whose local size
               differs from S3 (truncated). Files go to the versioned store
               ROOT/<source>/<var>/<table>/_issues/<grid>/<version>/<file> via a .part file and a size check.
               Existing complete files are never overwritten. Requires --apply.
  --organize   move every data file into the versioned store ROOT/<source>/<var>/<table>/_issues/
               <grid>/<version>/ (or .../unversioned/ if no issue can be determined), then make the two
               views the analysis scripts glob, <table>/<file> and <table>/<grid>/<file>, hold exactly
               one issue per member and grid, the newest available locally, as symlinks into the store.
               Nothing is deleted; only stale symlinks in the views are replaced. Older issues stay in the store but drop
               out of the flat view, so a sorted glob can no longer pick up two issues of one member.
               Requires --apply.

Local layout assumed (as on midway3 /project/tas1/AIMIP/data): ROOT/<source_id>/<variable>/<table>/
with files directly in <table>/ and/or in <table>/<grid>/[<version>/]. S3 keys:
<institution>/<source_id>/<experiment>/<member>/<table>/<variable>/<grid>/<version>/<file>.

Every run writes ROOT/_sync_logs/<timestamp>_<mode>.{txt,csv}; --apply runs also write a MANIFEST
of every move, symlink and download.

Examples
  python aimip_sync.py --root /project/tas1/AIMIP/data --check
  python aimip_sync.py --root /project/tas1/AIMIP/data --check --download --apply --sources cBottle-1-3
  python aimip_sync.py --root /project/tas1/AIMIP/data --organize            # dry run, prints plan
  python aimip_sync.py --root /project/tas1/AIMIP/data --organize --apply
"""

import argparse
import csv
import datetime as dt
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from urllib.parse import quote
from urllib.request import Request, urlopen

ENDPOINT = "https://s3.eu-dkrz-1.dkrz.cloud"
BUCKET = "ai-mip"
DEFAULT_VARS = ["ta", "ua", "va", "hus", "huss", "tas", "pr", "psl", "ps", "zg"]
DEFAULT_TABLES = ["Amon"]
KEY_RE = re.compile(r"^(?P<inst>[^/]+)/(?P<src>[^/]+)/(?P<exp>[^/]+)/(?P<member>r\d+i\d+p\d+f\d+)/"
                    r"(?P<table>[^/]+)/(?P<var>[^/]+)/(?P<grid>[^/]+)/(?P<ver>v\d{8})/(?P<fname>[^/]+\.nc)$")
FNAME_RE = re.compile(r"^(?P<var>[^_]+)_(?P<table>[^_]+)_(?P<src>.+)_(?P<exp>[^_]+)_(?P<member>r\d+i\d+p\d+f\d+)_"
                      r"(?P<grid>g[a-z0-9]+)(?:_(?P<t0>\d{6,8})-(?P<t1>\d{6,8}))?\.nc$")
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
STORE = "_issues"   # versioned store: <table>/_issues/<grid>/<version>/<file>


# ----------------------------------------------------------------------------- S3
def _get(url, retries=4):
    for k in range(retries):
        try:
            with urlopen(Request(url, headers={"User-Agent": "aimip_sync/1.0"}), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if "403" in str(e):
                raise SystemExit(f"S3 refused the request (403): {url}\nRun --check/--download on a "
                                 f"Midway3 compute node (aimip_sync.sbatch).")
            if k == retries - 1:
                raise
            time.sleep(2 ** k)


def list_s3(prefix=""):
    """All object keys and sizes under prefix (ListObjectsV2, anonymous, paginated)."""
    out, token = [], None
    while True:
        url = f"{ENDPOINT}/{BUCKET}?list-type=2&max-keys=1000&prefix={quote(prefix)}"
        if token:
            url += f"&continuation-token={quote(token)}"
        root = ET.fromstring(_get(url))
        for c in root.iter(f"{NS}Contents"):
            out.append((c.find(f"{NS}Key").text, int(c.find(f"{NS}Size").text)))
        if root.findtext(f"{NS}IsTruncated") != "true":
            return out
        token = root.findtext(f"{NS}NextContinuationToken")


def remote_inventory(args):
    """{(src,var,table,member,grid): {ver: {fname: (key,size)}}} for the requested experiment."""
    inv = defaultdict(lambda: defaultdict(dict))
    keys = list_s3(args.prefix)
    for key, size in keys:
        m = KEY_RE.match(key)
        if not m or m["exp"] != args.experiment:
            continue
        if args.sources and m["src"] not in args.sources:
            continue
        if m["var"] not in args.vars or m["table"] not in args.tables:
            continue
        inv[(m["src"], m["var"], m["table"], m["member"], m["grid"])][m["ver"]][m["fname"]] = (key, size)
    return inv


# ----------------------------------------------------------------------------- local
def file_version(path):
    """Issue of a local file: vYYYYMMDD path component, else the netCDF 'version' attribute, else None."""
    for part in path.split(os.sep)[::-1]:
        if re.fullmatch(r"v\d{8}", part):
            return part
    try:
        import netCDF4
        with netCDF4.Dataset(path) as nc:
            v = getattr(nc, "version", None)
            if isinstance(v, str) and re.fullmatch(r"v\d{8}", v.strip()):
                return v.strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def local_inventory(args):
    """{(src,var,table,member,grid): [ {path, fname, ver, size, flat, link} ]} over ROOT."""
    inv = defaultdict(list)
    for src in sorted(os.listdir(args.root)):
        if src.startswith("_") or (args.sources and src not in args.sources):
            continue
        for var in args.vars:
            for table in args.tables:
                base = os.path.join(args.root, src, var, table)
                if not os.path.isdir(base):
                    continue
                for dirpath, _, files in os.walk(base):
                    for f in files:
                        m = FNAME_RE.match(f)
                        if not m or m["exp"] != args.experiment:
                            continue
                        p = os.path.join(dirpath, f)
                        islink = os.path.islink(p)
                        real = os.path.realpath(p)
                        rel = os.path.relpath(dirpath, base)
                        where = ("flat" if rel == "." else "grid" if rel == m["grid"] else
                                 "store" if rel.split(os.sep)[0] == STORE else "other")
                        inv[(src, var, table, m["member"], m["grid"])].append(dict(
                            path=p, fname=f, ver=file_version(real), size=os.path.getsize(real),
                            where=where, flat=(where == "flat"), link=islink, real=real))
    return inv


# ----------------------------------------------------------------------------- check
def compare(remote, local):
    rows = []
    for g in sorted(set(remote) | set(local)):
        rv = remote.get(g, {})
        newest = max(rv) if rv else None
        loc = [e for e in local.get(g, []) if not e["link"]]
        loc_vers = sorted({e["ver"] or "unversioned" for e in loc})
        status, detail = "", ""
        if not rv:
            status = "local-only"
        elif not loc:
            status = "missing"
        else:
            have = {(e["ver"], e["fname"]): e["size"] for e in loc}
            want = rv[newest]
            miss = [f for f in want if (newest, f) not in have and not any(
                e["fname"] == f and e["ver"] is None and e["size"] == want[f][1] for e in loc)]
            bad = [f for f in want for e in loc if e["fname"] == f and e["size"] != want[f][1]
                   and (e["ver"] in (newest, None))]
            if bad:
                status, detail = "size-mismatch", ";".join(sorted(set(bad)))
            elif miss:
                status = "outdated" if loc else "missing"
                detail = ";".join(miss)
            else:
                status = "up-to-date"
            if status == "up-to-date" and len(loc_vers) > 1:
                status = "up-to-date+older-issues"
        rows.append(dict(source=g[0], var=g[1], table=g[2], member=g[3], grid=g[4],
                         newest_remote=newest or "", remote_issues=",".join(sorted(rv)),
                         local_issues=",".join(loc_vers), status=status, detail=detail))
    return rows


# ----------------------------------------------------------------------------- download
def download(args, remote, rows, log):
    todo = [r for r in rows if r["status"] in ("missing", "outdated", "size-mismatch")]
    for r in todo:
        g = (r["source"], r["var"], r["table"], r["member"], r["grid"])
        ver = r["newest_remote"]
        for fname, (key, size) in remote[g][ver].items():
            dst = os.path.join(args.root, g[0], g[1], g[2], STORE, g[4], ver, fname)
            if os.path.exists(dst) and os.path.getsize(dst) == size:
                continue
            if os.path.exists(dst):
                log(f"SKIP existing file with wrong size (not overwritten): {dst}")
                continue
            log(f"{'GET ' if args.apply else 'would GET '}{key} -> {dst} ({size / 1e6:.1f} MB)")
            if not args.apply:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            part = dst + ".part"
            with urlopen(Request(f"{ENDPOINT}/{BUCKET}/{quote(key)}",
                                 headers={"User-Agent": "aimip_sync/1.0"}), timeout=600) as resp, \
                    open(part, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 22)
                    if not chunk:
                        break
                    fh.write(chunk)
            if os.path.getsize(part) != size:
                log(f"ERROR size mismatch after download, kept as .part: {part}")
                continue
            os.replace(part, dst)


# ----------------------------------------------------------------------------- organize
def organize(args, local, log, remote=None):
    for g, entries in sorted(local.items()):
        src, var, table, member, grid = g
        # an unversioned file whose name and size match a file of one S3 issue belongs to that issue
        for e in entries:
            if e["ver"] is None and remote and g in remote:
                hits = [v for v, files in remote[g].items() if e["fname"] in files and files[e["fname"]][1] == e["size"]]
                if len(hits) == 1:
                    e["ver"] = hits[0]
        base = os.path.realpath(os.path.join(args.root, src, var, table))
        real = [e for e in entries if not e["link"]]
        moved = set()
        # 1. move every real file that is not yet in the store into ROOT/.../<table>/_issues/<grid>/<version>/
        for e in real:
            if e["where"] == "store":
                continue
            dst = os.path.join(base, STORE, grid, e["ver"] or "unversioned", e["fname"])
            if os.path.exists(dst):
                log(f"SKIP move, target exists: {e['path']} -> {dst}")
                continue
            log(f"{'MOVE' if args.apply else 'would MOVE'} {e['path']} -> {dst}")
            if args.apply:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(e["path"], dst)
            moved.add(os.path.realpath(e["path"]) if not args.apply else e["path"])
            moved.add(os.path.join(base, e["fname"]))
            moved.add(os.path.join(base, grid, e["fname"]))
            e.update(path=dst, real=os.path.realpath(dst) if args.apply else dst, where="store", flat=False)
        # 2. newest local issue (unversioned files rank below any dated issue)
        by_ver = defaultdict(list)
        for e in real:
            by_ver[e["ver"] or "v00000000"].append(e)
        if not by_ver:
            continue
        chosen = by_ver[max(by_ver)]
        # 3. two views made only of symlinks to the chosen issue: <table>/<file> and <table>/<grid>/<file>;
        #    symlinks in those views pointing anywhere else are removed (symlinks only, never data)
        want = {e["fname"]: e["real"] for e in chosen}
        for view in (base, os.path.join(base, grid)):
            for e in entries:
                if e["link"] and os.path.dirname(os.path.abspath(e["path"])) in (view, os.path.abspath(view)) and \
                        (e["fname"] not in want or os.path.realpath(e["path"]) != want[e["fname"]]):
                    log(f"{'UNLINK' if args.apply else 'would UNLINK'} {e['path']} (symlink only)")
                    if args.apply and os.path.islink(e["path"]):
                        os.unlink(e["path"])
            for fname, target in want.items():
                link = os.path.join(view, fname)
                if os.path.islink(link) and os.path.realpath(link) == target:
                    continue
                if os.path.lexists(link) and not os.path.islink(link) and link not in moved:
                    log(f"SKIP link, a real file still occupies {link}")
                    continue
                rel = os.path.relpath(target, view)
                log(f"{'LINK' if args.apply else 'would LINK'} {link} -> {rel}")
                if args.apply:
                    os.makedirs(view, exist_ok=True)
                    os.symlink(rel, link)
        if len(by_ver) > 1:
            log(f"NOTE {src} {var} {table} {member} {grid}: issues {sorted(by_ver)}; flat view uses {max(by_ver)}")


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--organize", action="store_true")
    ap.add_argument("--apply", action="store_true", help="actually write (default is a dry run)")
    ap.add_argument("--sources", nargs="*", default=None, help="source_ids (default: all)")
    ap.add_argument("--vars", nargs="*", default=DEFAULT_VARS)
    ap.add_argument("--tables", nargs="*", default=DEFAULT_TABLES)
    ap.add_argument("--experiment", default="aimip")
    ap.add_argument("--prefix", default="", help="S3 key prefix to limit the listing (e.g. NVIDIA/)")
    args = ap.parse_args(argv)
    if not (args.check or args.download or args.organize):
        ap.error("give at least one of --check, --download, --organize")

    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    logdir = os.path.join(args.root, "_sync_logs")
    os.makedirs(logdir, exist_ok=True)
    mode = "_".join(m for m in ("check", "download", "organize") if getattr(args, m)) + ("" if args.apply else "_dryrun")
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    log(f"aimip_sync {stamp} root={args.root} mode={mode} sources={args.sources or 'all'} vars={args.vars}")
    local = local_inventory(args)
    if args.check or args.download:
        remote = remote_inventory(args)
        rows = compare(remote, local)
        with open(os.path.join(logdir, f"{stamp}_{mode}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["status"])
            w.writeheader()
            w.writerows(rows)
        counts = defaultdict(int)
        for r in rows:
            counts[r["status"]] += 1
        log("status counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        for r in rows:
            if r["status"] not in ("up-to-date",):
                log(f"  {r['status']:<24}{r['source']:<20}{r['var']:<6}{r['table']:<6}{r['member']:<12}{r['grid']:<4}"
                    f" local={r['local_issues'] or '-'} newest={r['newest_remote'] or '-'} {r['detail']}")
        if args.download:
            download(args, remote, rows, log)
    if args.organize:
        organize(args, local_inventory(args), log, remote if (args.check or args.download) else None)
    with open(os.path.join(logdir, f"{stamp}_{mode}.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"log: {os.path.join(logdir, stamp + '_' + mode + '.txt')}")


if __name__ == "__main__":
    sys.exit(main())
