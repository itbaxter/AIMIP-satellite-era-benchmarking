# Hard-coded paths in the released scripts

The scripts were run on the University of Chicago Midway3 cluster and read inputs from the paths below. To run them elsewhere, point these paths at local copies of the inputs (`src/common/paths.py` sets the data directory; these paths remain to be moved there).

| Path | Used in |
|---|---|
| `/project/tas1/ACE2-ERA5/ACE2_37_full/plevs` | `common/compute_sh_djf_jet_index.py` |
| `/project/tas1/ACE2-ERA5/ACE2_experiments/ACE2_rs2_co2_clima/plevs` | `common/compute_sh_djf_jet_index.py` |
| `/project/tas1/AIMIP/data` | `ClimTrendBench/main/utils/variant_files.py` |
| `/project/tas1/AIMIP/data/DLESyM/ta/Amon/v20260406` | `main_figures/fig2_tropical_temperature_profiles.py` |
| `/project/tas1/AIMIP/data/ERA5/sst/ERA5_sea_surface_temperature_mon_full_sfc_1940-2024.nc` | `common/fig6_sst_panel.py` |
| `/project/tas1/AIMIP/data/ERA5/va/ERA5_v_component_of_wind_mon_full_plev8_1940-2024.nc` | `main_figures/fig6_jja_wave_train.py` |
| `/project/tas1/AIMIP/data/cBottle-1-3` | `common/compute_sh_djf_jet_index.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends` | `supplementary_figures/figS3_hus_zonal_mean_trends.py`, `supplementary_figures/figS2_huss_trend_maps.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/` | `common/compute_sh_djf_jet_index.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/data/ace2*u250.nc` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/data/ngcm*u250.nc` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main` | `common/plot_fig1_poleward_jet_shift_scatter.py`, `supplementary_figures/figS5_figS9_ta_ua_zonal_mean_trends.py`, `main_figures/fig2_tropical_temperature_profiles.py`, `supplementary_figures/figS6_va250_trend_maps.py`, `main_figures/fig3_tropical_humidity_t250.py`, `main_figures/fig1_land_temperature_trends.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/data/figures/reordered_panels` | `supplementary_figures/figS3_hus_zonal_mean_trends.py`, `common/plot_fig6_streamfunction_reordered.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/data/plev_trends/domain_timeseries` | `main_figures/fig2_tropical_temperature_profiles.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/aimip` | `common/plot_fig1_poleward_jet_shift_scatter.py`, `supplementary_figures/figS5_figS9_ta_ua_zonal_mean_trends.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/aimip/data/surface_trends` | `common/diag_mip_spread_table.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/process_AI/CH07-v2_DJFM_SH-per34yr.pdf` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/process_AI/Figure_2-CH07-v2_SH.pdf` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_variability/Circulation-Benchmarking-AI-Emulators-data/era5/` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/project/tas1/itbaxter/aimip/reanalysis_q850` | `main_figures/fig3_tropical_humidity_t250.py` |
| `/project/tas1/itbaxter/for-tiffany/amip-piForcing/180x360` | `common/compute_sh_djf_jet_index.py` |
| `/project/tas1/itbaxter/for-tiffany/amip/121x240/ua/ua_CMIP6_CESM2-WACCM_day_amip_1950-2016.nc` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/project/tas1/itbaxter/for-tiffany/amip/180x360` | `common/compute_sh_djf_jet_index.py` |
| `/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/plots/Figure_2-CH07-v2.png` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/plots/Figure_2-RH91-v2.png` | `supplementary_figures/figS4_emfc_cospectra.py` |
| `/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/scripts/circulation_variability/wavenumber_frequency/ace2/ace2_*_u250.nc` | `supplementary_figures/figS4_emfc_cospectra.py` |
