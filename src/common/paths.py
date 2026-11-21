"""Where the scripts read their inputs and write their figures.

Every input and output location used by the released scripts is set here. Each one can be overridden with the
environment variable of the same name; the defaults are the locations on the University of Chicago Midway3 cluster
where the analysis was run, except DATA_ROOT, which defaults to data/ at the top of this repository.

DATA_ROOT (AIMIP_TRENDS_DATA)
    The unpacked Zenodo archive (doi:10.5281/zenodo.24414264). It keeps the layout of the original working
    directories: ClimTrendBench/main/data/..., aimip/data/..., aimip/version_01/..., process_AI/data/...,
    aimip_qbo/... and emfc_cospectra/.... Figures are written under ClimTrendBench/main/figures/ (Figure 1 under
    aimip/version_01/figures/). On Midway3 set
    export AIMIP_TRENDS_DATA=/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts

The other locations hold data that the archive does not redistribute; see docs/DATA.md for where to get them.

AIMIP_RAW_DIR      AIMIP submissions and the ERA5 files distributed with AIMIP (src/data_download/aimip_sync.py)
ACE2_RAW_DIR       raw ACE2-ERA5 output (full forcing in ACE2_37_full, fixed CO2 in ACE2_experiments/ACE2_rs2_co2_clima)
NGCM_RAW_DIR       raw NeuralGCM 37-member output (zarr, one store per initial date)
ARCHES_RAW_DIR     ArchesWeather-V2 and ArchesWeatherGen-V2 members run by the authors (daily states)
CMIP6_DIR          CMIP6 AMIP and AMIP-piForcing output regridded to 180x360 and 121x240
REANALYSIS_DIR     tropical-mean ERA5, MERRA-2 and JRA-3Q series (CSV) for Figure 3
ERA5_DAILY_DIR     daily ERA5 250 hPa u and v on the 2.8-degree grid, for the Figure S4 co-spectra
"""
import os


def _env(name, default):
    return os.environ.get(name, default)


SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(SRC_DIR)

DATA_ROOT = _env("AIMIP_TRENDS_DATA", os.path.join(REPO_DIR, "data"))
# Inputs under data/, outputs under figures/, as in the original ClimTrendBench/main working directory.
CTB_DIR = os.path.join(DATA_ROOT, "ClimTrendBench", "main")
# Older trend baselines (aimip/data/main_trends, aimip/data/surface_trends).
AIMIP_DIR = os.path.join(DATA_ROOT, "aimip")
# Working directory of the Figure 1 script (land temperature series and trends).
AIMIP_V01_DIR = os.path.join(AIMIP_DIR, "version_01")
PROCESS_AI_DIR = os.path.join(DATA_ROOT, "process_AI")
QBO_DIR = os.path.join(DATA_ROOT, "aimip_qbo")
EMFC_DIR = os.path.join(DATA_ROOT, "emfc_cospectra")

AIMIP_RAW_DIR = _env("AIMIP_RAW_DIR", "/project/tas1/AIMIP/data")
ACE2_RAW_DIR = _env("ACE2_RAW_DIR", "/project/tas1/ACE2-ERA5")
NGCM_RAW_DIR = _env("NGCM_RAW_DIR", "/project/tas1/climate_2.8_csp_pe")
ARCHES_RAW_DIR = _env("ARCHES_RAW_DIR", "/project/tas1/itbaxter/aimip/arches_ensemble")
CMIP6_DIR = _env("CMIP6_DIR", "/project/tas1/itbaxter/for-tiffany")
REANALYSIS_DIR = _env("REANALYSIS_DIR", "/project/tas1/itbaxter/aimip/reanalysis_q850")
ERA5_DAILY_DIR = _env("ERA5_DAILY_DIR", "/project/tas1/itbaxter/aimip/benchmarking_ai_variability/"
                      "Circulation-Benchmarking-AI-Emulators-data")
# Any other Midway3 project directory that a preprocessing script reads (raw reanalysis archives and older derived
# fields). Paths below these roots keep their Midway3 layout.
PROJECT_DIR = _env("PROJECT_DIR", "/project/tas1")
PROJECT2_DIR = _env("PROJECT2_DIR", "/project2/tas1")
SCRATCH_DIR = _env("SCRATCH_DIR", "/scratch/midway3/itbaxter")
