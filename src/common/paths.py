"""Where the scripts read their inputs and write their figures.

The Zenodo archive unpacks into one data directory that keeps the layout of the original working directories
(`ClimTrendBench/main/data/...` and `aimip/version_01/...`). By default that directory is `data/` at the top of
this repository. Set AIMIP_TRENDS_DATA to use another location, for example on Midway3
`export AIMIP_TRENDS_DATA=/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts`.
"""
import os

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(SRC_DIR)
DATA_ROOT = os.environ.get("AIMIP_TRENDS_DATA", os.path.join(REPO_DIR, "data"))
# Inputs under data/, outputs under figures/, as in the original ClimTrendBench/main working directory.
CTB_DIR = os.path.join(DATA_ROOT, "ClimTrendBench", "main")
# Working directory of the Figure 1 script (land temperature series and trends).
AIMIP_V01_DIR = os.path.join(DATA_ROOT, "aimip", "version_01")
