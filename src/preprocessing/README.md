# Preprocessing scripts

These scripts build the intermediate files in the Zenodo archive (doi:10.5281/zenodo.24414264) from the raw model,
reanalysis and CMIP6 output. They ran on Midway3 next to the raw data and read the raw-data locations set in
`src/common/paths.py`. Each subdirectory corresponds to one of the original working directories:
`climtrendbench/` to `ClimTrendBench/main` (writes under `paths.CTB_DIR`), `aimip/` to `aimip` (writes under
`paths.AIMIP_DIR`) and `process_ai/` to `process_AI`. The three scripts at the top level build the QBO and Figure S4
inputs.

The scripts are included as they were run. The list holds every script in those working directories that writes data
and names one of the archived folders. It therefore also contains some earlier or exploratory versions (for example
several `process_trends_surface*` variants). The figure scripts' docstrings name the files they read.

## top level

| Script | Archived folders it names | Description |
|---|---|---|
| `emfc_cospectra.py` | emfc_cospectra | Preprocessing for Figure S4: 250 hPa transient eddy momentum flux co-spectra in latitude and angular phase speed, DJFM, following |
| `qbo_u50_ace2_fixed_co2.py` | aimip_qbo | ACE2-ERA5 fixed-CO2 ensemble (CO2 held at its climatology, ACE2_rs2_co2_clima), first 5 members (the 5 earliest |
| `qbo_u50_aimip_era5.py` | aimip_qbo | Monthly zonal-mean u at 50 hPa, cos(lat)-weighted over 10S-10N, 1980-2024, for ERA5 and every member of the AIMIP |

## aimip/

| Script | Archived folders it names | Description |
|---|---|---|
| `aimip_utils.py` | module | Shared utilities for DJF/JJA plotting of AIMIP datasets. |
| `process_trends_Mc_star.py` | surface_trends |  |
| `process_trends_hsf250.py` | main_trends | Process horizontal streamfunction (hsf) trends for core products and AIMIP datasets. |
| `process_trends_main.py` | main_trends |  |
| `process_trends_main_domains.py` | domain_timeseries, main_trends |  |
| `process_trends_main_new.py` | main_trends, plev_trends |  |
| `process_trends_streamfunction.py` | domain_timeseries, main_trends | Process Stream Function Trends for AIMIP and CMIP6 Datasets |
| `process_trends_surface.py` | surface_trends |  |
| `process_trends_surface_+4k.py` | surface_trends |  |
| `process_trends_surface_ngcm_20261019.py` | surface_trends |  |
| `process_trends_surface_ngcm_ts_20261019.py` | surface_trends |  |
| `process_trends_surface_qsat.py` | surface_trends |  |
| `process_trends_vp250.py` | main_trends | Process velocity potential (vp) trends for core products and AIMIP datasets. |

## climtrendbench/

| Script | Archived folders it names | Description |
|---|---|---|
| `compute_ace2_benchmark_table.py` | main_trends, plev_trends, surface_trends | Ensemble-mean trends for 8 atmospheric benchmarks across: |
| `compute_ace2_fixed_va_trend.py` | plev_trends | Compute JJA 250 hPa meridional wind (va) trend for 1981-2014 from |
| `compute_colQ_ace2_fixed.py` | surface_trends | Compute spatial column water vapour (CWV) trend 1981-2014 for the |
| `compute_colQ_amip.py` | surface_trends | Compute spatial column water vapour (CWV) trend 1981-2014 for the CMIP6 |
| `compute_colQ_era5.py` | surface_trends | Compute ERA5 column water vapour (CWV) spatial trend 1981–2014 for three layers: |
| `compute_colQ_ngcm37.py` | surface_trends | Compute spatial column water vapour (CWV) trend 1981-2014 for the 37-member |
| `compute_eu_va_metrics.py` | plev_trends | Alternative scalar metrics for the European JJA 250 hPa meridional wind trend. |
| `compute_gill_g_series.py` | gill_series, hsf250_member_trends, monthly_streamfunction | Per-member yearly series of the 250 hPa central Pacific Gill couplet index G, 1981-2014. |
| `compute_glob_strat_ta_index.py` | domain_timeseries, glob_strat_ta, main_trends, sh_djf_jet_index | DJF global-mean temperature at the AIMIP stratospheric levels (100 and 50 hPa), |
| `compute_hsf250_era5_ar1.py` | hsf250_member_trends | Per-grid-point AR(1) significance of the ERA5 1981-2014 eddy 250 hPa streamfunction trend (Fig. 6a stippling). |
| `compute_hsf250_member_trends.py` | hsf250_member_trends, monthly_streamfunction | Per-member 1981-2014 trend maps of the 250 hPa horizontal streamfunction, from the |
| `compute_hus_ace2_37_djf_trend.py` | main_trends | Compute hus(plev, lat) DJF zonal-mean trend 1981-2014 for the |
| `compute_hus_ace2_37_trend.py` | main_trends | Compute hus(plev, lat) annual zonal-mean trend 1981-2014 for the |
| `compute_hus_ace2_fixed_trend.py` | main_trends | Compute hus(plev, lat) annual zonal-mean trend 1981-2014 for the |
| `compute_hus_aimip_trends.py` | main_trends | Compute seasonal zonal-mean specific-humidity (hus) trend_clim files (1981-2014). |
| `compute_hus_layerQ_amip_spatial.py` | surface_trends | Compute spatial (lat-lon) column water vapour trend maps for: |
| `compute_hus_layerQ_trends.py` | surface_trends | Compute vertically-integrated column water vapour (CWV) trends for AIMIP models. |
| `compute_hus_lonplev_trends.py` | plev_trends | Compute tropical-mean (20S-20N) lon-plev specific humidity trend 1981-2014 |
| `compute_hus_neuralGCM37_trends.py` | main_trends | Compute hus annual and DJF trend_clim files for the 37-member NeuralGCM ensemble. |
| `compute_huss_ace2_trends.py` | surface_trends | Compute Q2m (2m specific humidity) annual spatial trend for ACE2-ERA5 |
| `compute_sh_djf_jet_index.py` | domain_timeseries, main_trends, sh_djf_jet_index | fig01 jet-shift domain indices (ta and ua; NH and SH; DJF and JJA) from monthly |
| `compute_sh_djf_ta250_components.py` | sh_djf_jet_index | Subtropical (40-20S) and polar (80-60S) sides of the SH DJF 250 hPa temperature contrast used in |
| `compute_sh_djf_ta_grad_100_250.py` | domain_timeseries, sh_djf_jet_index | SH DJF upper-level meridional temperature contrast on matched pressure levels (default 100 and |
| `compute_sh_djf_tropopause_isentropic.py` | domain_timeseries, main_trends | DJF tropopause and isentropic jet diagnostics for ERA5, CMIP6 AMIP and |
| `compute_sh_gradient_single_level.py` | glob_strat_ta, sh_gradient_single_lev | Reviewer analysis R1c (pre-PI review 2026-11-02): SH DJF upper-level temperature contrast at single pressure levels. |
| `compute_surface_amip_f1_members.py` | surface_trends | Rebuild the AMIP and AMIP-piForcing 2 m temperature (tas) and 2 m specific humidity (huss) |
| `compute_ta_ace2_fixed_annual.py` | main_trends, plev_trends | Annual zonal-mean ta trends for ACE2-ERA5 fixed CO2, 1981-2014, per member. |
| `compute_ta_aimip_trends.py` | main_trends | Compute annual zonal-mean temperature (ta) trend_clim files (1981-2014). |
| `compute_ta_domain_ts_amip_members.py` | domain_timeseries, plev_trends, tropical_q850_t250 | Rebuild the AMIP and AMIP-piForcing tropical temperature domain series read by |
| `compute_ta_lonplev_trends.py` | plev_trends | Compute tropical-mean (20S-20N) lon-plev temperature (ta) trend 1981-2014 |
| `compute_tropical_q850_t250_timeseries.py` | main_trends, plev_trends, tropical_q850_t250 | Annual, per-member, tropical-mean (20S-20N) q850 and T250 time series for the |
| `compute_ua_jja_regional_all.py` | plev_trends, regional_30_120E | Compute 30-120E regional-mean JJA ua trend (plev x lat) for all datasets. |
| `compute_ua_zm_trends_extra.py` | plev_trends | Compute missing ua JJA zonal-mean trend (plev × lat) NetCDF files. |
| `compute_v2_domain_trend.py` | plev_trends | Compute the 1981-2014 trend in domain-mean JJA V² (meridional wind kinetic energy) |
| `compute_wavetrain_w_series.py` | plev_trends, wavetrain_series | Per-member yearly series of the JJA 250 hPa North Atlantic-Eurasia wave-train index W, 1981-2014. |
| `fig6_sst_panel.py` | gill_series | Figure 6c candidate (2026-10-11): year-to-year sensitivity of the Gill-type Rossby gyre couplet to the tropical |
| `fig6_sst_panel_gradient.py` | gill_series | Figure 6c candidate (2026-10-11): year-to-year sensitivity of the Gill-type Rossby gyre couplet to the tropical |
| `process_era5_jet_timeseries.py` | jet_timeseries | Compute North Atlantic jet speed and latitude time series for ERA5, 1951-2024. |
| `process_europe_vwind_eofs.py` | plev_trends |  |
| `process_hsf250_seasonal_annual.py` | main_trends | Process horizontal streamfunction (hsf250) annual/seasonal time series for core products and AIMIP datasets. |
| `process_monthly_streamfunction.py` | monthly_streamfunction | Compute and save monthly horizontal streamfunction from u and v components. |
| `process_trends_Mc_star.py` | surface_trends |  |
| `process_trends_eswj.py` | eswj_spatial, eswj_trends | Eurasian southwesterly jet (ESWJ) index and JJA trends. |
| `process_trends_hsf250.py` | main_trends | Process horizontal streamfunction (hsf) trends for core products and AIMIP datasets. |
| `process_trends_main.py` | plev_trends |  |
| `process_trends_main_atl.py` | jet_timeseries, plev_trends |  |
| `process_trends_main_domains.py` | domain_timeseries, main_trends |  |
| `process_trends_main_eof_vwind.py` | plev_trends |  |
| `process_trends_main_new.py` | plev_trends |  |
| `process_trends_main_plevs.py` | plev_trends |  |
| `process_trends_main_plevs_annual.py` | domain_timeseries, plev_trends |  |
| `process_trends_q850_means.py` | domain_timeseries, main_trends | global-mean and tropical-mean Q850 timeseries. |
| `process_trends_streamfunction.py` | domain_timeseries, plev_trends | Process Stream Function Trends for AIMIP and CMIP6 Datasets |
| `process_trends_surface.py` | surface_trends |  |
| `process_trends_surface_+4k.py` | surface_trends |  |
| `process_trends_surface_qsat.py` | surface_trends |  |
| `process_trends_vp250.py` | main_trends | Process velocity potential (vp) trends for core products and AIMIP datasets. |
| `reduce_va_envelope.py` | plev_trends | Hilbert envelope of the JJA 250 hPa meridional-wind trend (1981-2014) for ERA5, CMIP6 AMIP/AMIP-piForcing and the |
| `waf_common.py` | module | Shared helpers for the waf_* diagnostics of the JJA 250 hPa wave-activity deficit (2026-10-11). |
| `waf_greenland_z.py` | greenland_z | High-latitude source test (2026-10-11): 1981-2014 JJA geopotential-height trend over Greenland and Baffin Bay in |
| `waf_tropical_link.py` | gill_series, greenland_z | Does the 1981-2014 JJA Greenland height trend come from the tropical Pacific? (2026-10-11) |

## process_ai/

| Script | Archived folders it names | Description |
|---|---|---|
| `quick_process.py` | module |  |
