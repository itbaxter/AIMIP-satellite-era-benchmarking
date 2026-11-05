# Hard-coded paths in the released scripts

The scripts were run on the University of Chicago Midway3 cluster and read inputs from the paths below. To run them elsewhere, point these paths at local copies of the inputs (a single configuration file is planned; see README).

| Path | Used in |
|---|---|
| `/project/tas1/ACE2-ERA5/ACE2_37_full/plevs` | `ClimTrendBench/main/compute_sh_djf_jet_index.py` |
| `/project/tas1/ACE2-ERA5/ACE2_experiments/ACE2_rs2_co2_clima/plevs` | `ClimTrendBench/main/compute_sh_djf_jet_index.py` |
| `/project/tas1/AIMIP/data` | `ClimTrendBench/main/utils/variant_files.py` |
| `/project/tas1/AIMIP/data/DLESyM/ta/Amon/v20260406` | `ClimTrendBench/main/plot_fig3_tropical_trends_annual.py` |
| `/project/tas1/AIMIP/data/ERA5/sst/ERA5_sea_surface_temperature_mon_full_sfc_1940-2024.nc` | `ClimTrendBench/main/fig6_sst_panel.py` |
| `/project/tas1/AIMIP/data/ERA5/va/ERA5_v_component_of_wind_mon_full_plev8_1940-2024.nc` | `ClimTrendBench/main/plot_va_jja_wavetrain_summary.py` |
| `/project/tas1/AIMIP/data/cBottle-1-3` | `ClimTrendBench/main/compute_sh_djf_jet_index.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends` | `ClimTrendBench/main/plot_fig1_hus_annual_reordered.py`, `ClimTrendBench/main/plot_fig_huss_spatial_reordered.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/` | `ClimTrendBench/main/compute_sh_djf_jet_index.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/data/ace2*u250.nc` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/data/ngcm*u250.nc` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main` | `ClimTrendBench/main/plot_fig1_poleward_jet_shift_scatter.py`, `ClimTrendBench/main/plot_fig1_poleward_jet_shift_split_by_variable_reordered.py`, `ClimTrendBench/main/plot_fig3_tropical_trends_annual.py`, `ClimTrendBench/main/plot_figS5_V200_trends.py`, `ClimTrendBench/main/plot_tropical_q850_t250_split.py`, `aimip/version_01/plot_fig4_land_sea_warming_main_split.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/data/figures/reordered_panels` | `ClimTrendBench/main/plot_fig1_hus_annual_reordered.py`, `ClimTrendBench/main/plot_fig6_streamfunction_reordered.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/data/plev_trends/domain_timeseries` | `ClimTrendBench/main/plot_fig3_tropical_trends_annual.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/aimip` | `ClimTrendBench/main/plot_fig1_poleward_jet_shift_scatter.py`, `ClimTrendBench/main/plot_fig1_poleward_jet_shift_split_by_variable_reordered.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/aimip/data/surface_trends` | `ClimTrendBench/main/diag_mip_spread_table.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/process_AI/CH07-v2_DJFM_SH-per34yr.pdf` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/process_AI/Figure_2-CH07-v2_SH.pdf` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/project/tas1/itbaxter/aimip/benchmarking_ai_variability/Circulation-Benchmarking-AI-Emulators-data/era5/` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/project/tas1/itbaxter/aimip/reanalysis_q850` | `ClimTrendBench/main/plot_tropical_q850_t250_split.py` |
| `/project/tas1/itbaxter/for-tiffany/amip-piForcing/180x360` | `ClimTrendBench/main/compute_sh_djf_jet_index.py` |
| `/project/tas1/itbaxter/for-tiffany/amip/121x240/ua/ua_CMIP6_CESM2-WACCM_day_amip_1950-2016.nc` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/project/tas1/itbaxter/for-tiffany/amip/180x360` | `ClimTrendBench/main/compute_sh_djf_jet_index.py` |
| `/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/plots/Figure_2-CH07-v2.png` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/plots/Figure_2-RH91-v2.png` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
| `/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/scripts/circulation_variability/wavenumber_frequency/ace2/ace2_*_u250.nc` | `CH07_trends/plot_eddy_co_spectra_v3.py` |
