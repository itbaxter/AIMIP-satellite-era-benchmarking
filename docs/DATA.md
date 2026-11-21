# Data for the AIMIP trends paper

## Archived on Zenodo (this study's own simulations)

Only the ensembles run for this study are archived: ACE2-ERA5 with full forcing (37 members), ACE2-ERA5 with fixed
CO2 (37 members) and NeuralGCM (37 members). The archive holds the processed fields that the figure and statistics
scripts read, not the raw model output: the raw pressure-level output is about 7.3 TB (ACE2-ERA5 full forcing) and
1.2 TB (fixed CO2), too large for a Zenodo record. `zenodo_manifest.csv` lists every file (path relative to the
scripts directory on Midway3, size in bytes, ensemble):

| Zenodo file | Contents | Files | Size unzipped |
|---|---|---|---|
| `ace2_era5_full_forcing.zip` | ACE2-ERA5 full forcing | 113 | 8.6 GB |
| `ace2_era5_fixed_co2.zip` | ACE2-ERA5 fixed CO2 | 77 | 8.9 GB |
| `neuralgcm_37member.zip` | NeuralGCM 37-member | 110 | 0.7 GB |
| `qbo_u50_series.zip` | 50 hPa equatorial wind series for Figure 5 (ERA5, AIMIP emulators, ACE2-ERA5 fixed CO2) | 2 | 0.2 MB |
| `emfc_cospectra.zip` | 250 hPa eddy momentum flux co-spectra for Figure S4 (ERA5, CESM2-WACCM AMIP, ACE2-ERA5, NeuralGCM, ArchesWeather-V2, ArchesWeatherGen-V2; one member each) | 6 | 16 MB |
| `md5sums.txt` | MD5 checksums of the five zips | | |

All zips unpack into the data directory (`AIMIP_TRENDS_DATA`). The record is at
https://doi.org/10.5281/zenodo.24414264.

Two directories hold most of the volume: `ClimTrendBench/main/data/plev_trends` (pressure-level trend fields) and
`ClimTrendBench/main/data/monthly_streamfunction` (monthly 250 hPa stream function). The models themselves are
available from their developers (see the paper's Open Research section).

## Downloaded by the user (not redistributed)

- **AIMIP submissions**: `data_download/aimip_sync.py` mirrors the AIMIP archive from the DKRZ S3 bucket `ai-mip`
  (endpoint `https://s3.eu-dkrz-1.dkrz.cloud`, anonymous access) into the local layout the scripts expect, for example
  `python aimip_sync.py --root /path/to/AIMIP/data --check` (read-only), then `--download --apply`. The endpoint
  refused requests from the authors' laptop and from Midway3 login nodes (HTTP 403), so run downloads from a compute
  node or another permitted host.
- **CMIP6 AMIP and AMIP-piForcing**: from ESGF, member lists in the paper's Table S1.
- **ERA5, JRA-3Q and MERRA-2**: from the providers listed in the Open Research section.

## To do

- [ ] Add the AMIP and AMIP-piForcing download and preprocessing steps.
