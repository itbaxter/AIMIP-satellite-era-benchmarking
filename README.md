# Benchmarking satellite-era temperature and circulation trends in AIMIP models: analysis code

Analysis and plotting code for Baxter, Rucker, Wu, Hassanzadeh and Shaw, *Benchmarking satellite-era temperature and
circulation trends in AI Model Intercomparison Project models* (submitted to the Journal of Advances in Modeling Earth
Systems). The scripts compute 1981-2014 trends (per 34 yr) in AIMIP emulators, the AMIP and AMIP-piForcing archives of
CMIP6, NeuralGCM and ACE2-ERA5 ensembles and ERA5, and draw the figures of the main text and the Supporting Information.

## Figures and the scripts that make them

Run the `ClimTrendBench/main` scripts from `src/ClimTrendBench/main` with `PYTHONPATH=.`; `run_f1.py` restricts AMIP to
f1 members before calling the plotting script.

| Figure | Script | Command |
|---|---|---|
| 1 Land near-surface temperature | `src/aimip/version_01/plot_fig4_land_sea_warming_main_split.py` | run from `src/aimip/version_01` |
| 2 Tropical temperature profiles | `plot_fig3_tropical_trends_annual.py` | `python run_f1.py plot_fig3_tropical_trends_annual.py --with-dlesym` |
| 3 Tropical humidity vs T250 | `plot_tropical_q850_t250_split.py` | `python plot_tropical_q850_t250_split.py q850_ocean --ellipses` |
| 4 SH DJF jet, gradient, stratosphere | `plot_sh_djf_jet_shift_violin_era5zm_strat.py` | see the script docstring |
| 5 JJA wave train | `plot_va_jja_wavetrain_summary.py` | `python plot_va_jja_wavetrain_summary.py --waf` |
| 6 Matsuno-Gill couplet | `plot_fig6_gill_summary.py` | `python plot_fig6_gill_summary.py --raw --ab` |
| SI stream-function maps | `plot_fig6_streamfunction_reordered_fdr.py` | `python plot_fig6_streamfunction_reordered_fdr.py` |
| SI humidity trends | `plot_fig1_hus_annual_reordered.py` | `python run_f1.py plot_fig1_hus_annual_reordered.py` |
| SI jet shift by variable | `plot_fig1_poleward_jet_shift_split_by_variable_reordered.py` | `python run_f1.py plot_fig1_poleward_jet_shift_split_by_variable_reordered.py` |
| SI v250 trends | `plot_figS5_V200_trends.py`, `plot_figS5_V200_trends_best.py` | `python run_f1.py <script>` |
| SI land/sea temperature maps | `plot_figS3_tas_land_sea_spatial.py` | `python plot_figS3_tas_land_sea_spatial.py` |
| SI near-surface humidity maps | `plot_fig_huss_spatial_reordered.py` | `python plot_fig_huss_spatial_reordered.py` |
| AIMIP download | `src/tools/aimip_sync.py` | see `docs/DATA.md` |
| SI eddy momentum flux spectra | `src/CH07_trends/plot_eddy_co_spectra_v3.py` | run from `src/CH07_trends` |

Numbers quoted in the text: `src/tools/kp2_p5_95_table_noMD_20261104.py` (pooled 5th-95th percentile ranges and
width ratios), `fig1_pct_20261014.py` (land ranges, run from `src/aimip/version_01`), `gill_p5_95_20261015.py` (Gill
couplet ranges) and `fig4_corr_20261013.py` (jet-gradient correlations). Run them from `src/ClimTrendBench/main` with
`PYTHONPATH=.` unless stated.

## Inputs

The processed fields of this study's own ensembles (ACE2-ERA5 full forcing and fixed CO2, NeuralGCM 37-member) are
archived on Zenodo. AIMIP output is not redistributed: `src/tools/aimip_sync.py` downloads it from the DKRZ archive.
CMIP6 and reanalysis data come from their providers. See `docs/DATA.md`; the paths the scripts read are listed in
`docs/DATA_PATHS.md`. The preprocessing scripts that build the intermediate files are not yet included.

## Manuscript

`manuscript/` holds the arXiv version of the paper: `main.tex`, `main.bbl`, `main.bib`, `arxiv.sty`, the seven
main-text figures in `manuscript/figures/` and the compiled `main.pdf`. `make_arxiv.py` builds `main.tex` from the
journal (AGU) source. To rebuild the PDF, run `pdflatex main`, `bibtex main` and `pdflatex main` twice in `manuscript/`.

## Licence

The code is released under the MIT licence (`LICENSE`).

## Environment

`environment.yml` lists the packages and the versions used (Python 3.12). `src/vendor/model_colors.py` is the
colour-blind-safe model palette used by `aimip_palette.py`.

## To do before release

- [ ] Add the preprocessing scripts that build the intermediate trend and time-series files.
- [ ] Replace the hard-coded paths with one configuration file.
- [ ] Archive a release on Zenodo and add the DOI to `CITATION.cff`, this README and the paper's Open Research section.

## Citation

See `CITATION.cff`.
