# Input and output locations

Every location that the scripts read from or write to is set in `src/common/paths.py`. No script contains an absolute
path. Each setting can be overridden with an environment variable of the same name.

| Setting | Environment variable | Default | Contents |
|---|---|---|---|
| `DATA_ROOT` | `AIMIP_TRENDS_DATA` | `data/` in this repository | the unpacked Zenodo archive (doi:10.5281/zenodo.24414264) |
| `AIMIP_RAW_DIR` | `AIMIP_RAW_DIR` | `/project/tas1/AIMIP/data` | AIMIP submissions and the ERA5 files distributed with AIMIP |
| `ACE2_RAW_DIR` | `ACE2_RAW_DIR` | `/project/tas1/ACE2-ERA5` | raw ACE2-ERA5 output |
| `NGCM_RAW_DIR` | `NGCM_RAW_DIR` | `/project/tas1/climate_2.8_csp_pe` | raw NeuralGCM output |
| `ARCHES_RAW_DIR` | `ARCHES_RAW_DIR` | `/project/tas1/itbaxter/aimip/arches_ensemble` | ArchesWeather members run by the authors |
| `CMIP6_DIR` | `CMIP6_DIR` | `/project/tas1/itbaxter/for-tiffany` | CMIP6 AMIP and AMIP-piForcing output |
| `REANALYSIS_DIR` | `REANALYSIS_DIR` | `/project/tas1/itbaxter/aimip/reanalysis_q850` | tropical-mean reanalysis series for Figure 3 |
| `ERA5_DAILY_DIR` | `ERA5_DAILY_DIR` | `/project/tas1/itbaxter/aimip/benchmarking_ai_variability/Circulation-Benchmarking-AI-Emulators-data` | daily ERA5 250 hPa winds for Figure S4 |

The defaults other than `DATA_ROOT` are the directories on the University of Chicago Midway3 cluster where the
analysis was run. Subdirectories of `DATA_ROOT` (`CTB_DIR`, `AIMIP_DIR`, `AIMIP_V01_DIR`, `PROCESS_AI_DIR`, `QBO_DIR`,
`EMFC_DIR`) follow the layout of the archive.

The figure scripts read only `DATA_ROOT`, apart from these:

| Script | Also reads |
|---|---|
| `main_figures/fig2_tropical_temperature_profiles.py` | `AIMIP_RAW_DIR` (DLESyM `ta`) |
| `main_figures/fig3_tropical_humidity_t250.py` | `REANALYSIS_DIR` |
| `main_figures/fig6_jja_wave_train.py`, `common/fig6_sst_panel.py` | `AIMIP_RAW_DIR` (ERA5 `va` and SST) |
| `common/compute_sh_djf_jet_index.py` | `ACE2_RAW_DIR`, `AIMIP_RAW_DIR`, `CMIP6_DIR` |
| `common/utils/variant_files.py` | `AIMIP_RAW_DIR` |

The scripts in `src/preprocessing/` read the raw output named in their docstrings and write into `DATA_ROOT`.
