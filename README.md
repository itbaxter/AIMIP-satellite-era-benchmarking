# Benchmarking AIMIP models over the satellite era: analysis code

Analysis and plotting code for Baxter, Rucker, Wu, Hassanzadeh and Shaw, *Benchmarking AIMIP models over the
satellite era: Reproducing the training record does not imply physical consistency* (submitted to the Journal of
Advances in Modeling Earth Systems). The scripts compute 1981-2014 trends (per 34 yr) in AIMIP emulators, the AMIP and
AMIP-piForcing archives of CMIP6, NeuralGCM and ACE2-ERA5 ensembles and ERA5, and draw the figures of the main text and
the Supporting Information.

![Figure 1 of the paper](docs/images/fig1_land_temperature_trends.png)

*Figure 1.* Annual mean near-surface (2 m) temperature anomalies over land (north of 60°S) relative to the 1981-1999
climatology in (a) AMIP and AMIP-piForcing models, (b) hybrid NeuralGCM models, (c) ACE2-ERA5 models and (d) the other
fully data-driven AIMIP models, with ERA5 in black, and (e) 1981-2014 land temperature trends of each ensemble member.
Made by `src/main_figures/fig1_land_temperature_trends.py`.

## Layout

| Directory | Contents |
|---|---|
| `src/main_figures/` | one script per main-text figure, named by figure number |
| `src/supplementary_figures/` | one script per Supporting Information figure |
| `src/common/` | shared modules: trend significance, pattern correlation, palette, member filters, jet and stratospheric indices, `paths.py` |
| `src/text_numbers/` | scripts that print the numbers quoted in the text |
| `src/data_download/` | `aimip_sync.py`, which mirrors the AIMIP archive |
| `src/preprocessing/` | scripts that build intermediate series from the raw model output (so far the QBO index) |
| `manuscript/` | arXiv version of the paper (source, figures, PDF) |
| `manuscript/supplementary/` | Supporting Information (source, figures, PDF) |
| `docs/` | data description, list of hard-coded input paths, Zenodo manifest |

## Data directory

All scripts read their inputs from, and write their figures to, one data directory set in `src/common/paths.py`.
Unpack the Zenodo archive into `data/` at the top of this repository, or point the environment variable
`AIMIP_TRENDS_DATA` at the directory that holds it:

```
export AIMIP_TRENDS_DATA=/path/to/zenodo/data
```

The archive keeps the layout of the original working directories, `ClimTrendBench/main/data/...` and
`aimip/version_01/...`, under that directory. Figures are written to `ClimTrendBench/main/figures/` (Figure 1 to
`aimip/version_01/figures/`). Some scripts still read raw AIMIP, CMIP6 and reanalysis files from absolute Midway3 paths;
these are listed in `docs/DATA_PATHS.md`.

## Figures and the scripts that make them

Run each script with Python from any directory; the scripts find `src/common` themselves. `src/common/run_f1.py`
restricts AMIP to f1 members before calling a plotting script, for example
`python src/common/run_f1.py fig2_tropical_temperature_profiles.py --with-dlesym`.

| Figure | Script | Options |
|---|---|---|
| 1 Land near-surface temperature | `main_figures/fig1_land_temperature_trends.py` | |
| 2 Tropical temperature profiles | `main_figures/fig2_tropical_temperature_profiles.py` | run through `run_f1.py`, `--with-dlesym` |
| 3 Tropical humidity and 250 hPa temperature | `main_figures/fig3_tropical_humidity_t250.py` | `q850_ocean --ellipses` |
| 4 SH DJF jet shift, gradient and stratosphere | `main_figures/fig4_sh_jet_shift.py` | see the docstring |
| 5 QBO | `main_figures/fig5_qbo_u50.py` | inputs from `src/preprocessing/qbo_u50_*.py` |
| 6 JJA wave train | `main_figures/fig6_jja_wave_train.py` | `--waf` |
| 7 Matsuno-Gill couplet | `main_figures/fig7_matsuno_gill.py` | `--raw --ab` |
| S1 Near-surface temperature maps | `supplementary_figures/figS1_tas_trend_maps.py` | |
| S2 Near-surface humidity maps | `supplementary_figures/figS2_huss_trend_maps.py` | |
| S3 Zonal-mean specific humidity | `supplementary_figures/figS3_hus_zonal_mean_trends.py` | run through `run_f1.py` |
| S4 Eddy momentum flux co-spectra | `supplementary_figures/figS4_emfc_cospectra.py` | earlier version; writes `CH07-v2_DJFM_SH-per34yr.pdf` |
| S5, S9 Zonal-mean temperature and zonal wind | `supplementary_figures/figS5_figS9_ta_ua_zonal_mean_trends.py` | run through `run_f1.py` |
| S6 JJA 250 hPa meridional wind maps | `supplementary_figures/figS6_va250_trend_maps.py` | run through `run_f1.py` |
| S7 As S6, best member | `supplementary_figures/figS7_va250_trend_maps_best_member.py` | run through `run_f1.py` |
| S8 250 hPa stream function maps | `supplementary_figures/figS8_psi250_trend_maps.py` | |

Numbers quoted in the text come from `src/text_numbers/`: `kp2_p5_95_table_noMD_20261104.py` (pooled 5th-95th
percentile ranges and width ratios), `fig1_pct_20261014.py` (land ranges), `gill_p5_95_20261015.py` (Gill couplet
ranges) and `fig4_corr_20261013.py` (jet-gradient correlations).

## Inputs

The processed fields of this study's own ensembles (ACE2-ERA5 full forcing and fixed CO2, NeuralGCM 37-member) are
archived on Zenodo. AIMIP output can be downloaded with `src/data_download/aimip_sync.py` from the DKRZ archive. CMIP6
and reanalysis data come from their providers. See `docs/DATA.md`. The preprocessing scripts that build the
intermediate files are not yet included.

## Manuscript

`manuscript/` holds the arXiv version of the paper: `main.tex`, `main.bbl`, `main.bib`, `arxiv.sty`, the seven
main-text figures in `manuscript/figures/` and the compiled `main.pdf`. `make_arxiv.py` builds `main.tex` from the
journal (AGU) source. To rebuild the PDF, run `pdflatex main`, `bibtex main` and `pdflatex main` twice in
`manuscript/`. `manuscript/supplementary/` holds the Supporting Information in the AGU format
(`si_template_2019.tex`, its figures and `supporting_information.pdf`); build it the same way.

## Licence

The code is released under the MIT licence (`LICENSE`).

## Environment

`environment.yml` lists the packages and the versions used (Python 3.12). `src/common/model_colors.py` is the model
palette used by `aimip_palette.py`.

## To do before release

- [ ] Add the current version of the eddy co-spectra script (Figure S4).
- [ ] Bring three scripts up to date with the Midway3 copies (`aimip_palette.py`, `fig3_tropical_humidity_t250.py`,
      `fig1_land_temperature_trends.py`).
- [ ] Add the preprocessing scripts that build the intermediate trend and time-series files.
- [ ] Move the remaining absolute input paths in `docs/DATA_PATHS.md` into `src/common/paths.py`.
- [ ] Archive a release on Zenodo and add the DOI to `CITATION.cff`, this README and the paper's Open Research section.

## Citation

See `CITATION.cff`.
