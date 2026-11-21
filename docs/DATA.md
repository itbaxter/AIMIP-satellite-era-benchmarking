# Data for the AIMIP trends paper

## Archived on Zenodo (this study's own simulations)

Only the ensembles run for this study are archived: ACE2-ERA5 with full forcing (37 members), ACE2-ERA5 with fixed
CO2 (36 members) and NeuralGCM (37 members). The archive holds the processed fields that the figure and statistics
scripts read, not the raw model output: the raw pressure-level output is about 7.3 TB (ACE2-ERA5 full forcing) and
1.2 TB (fixed CO2), too large for a Zenodo record. `zenodo_manifest.csv` lists every file (path relative to the
scripts directory on Midway3, size in bytes, ensemble):

| Ensemble | Files | Size |
|---|---|---|
| ACE2-ERA5 full forcing | 113 | 8.6 GB |
| ACE2-ERA5 fixed CO2 | 77 | 8.9 GB |
| NeuralGCM 37-member | 110 | 0.7 GB |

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

- [ ] Package the files in `zenodo_manifest.csv` (one archive per ensemble), add md5 checksums, upload, record the DOI.
- [ ] Add the AMIP and AMIP-piForcing download and preprocessing steps.
