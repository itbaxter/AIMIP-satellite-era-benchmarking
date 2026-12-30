# Revision scripts

Additional analyses for the revision of the manuscript (response to reviewer comments, 2026-12-30). Each script
imports the released code in `../src` and the data layout described in `../src/common/paths.py`. Run on Midway3 with

    export AIMIP_TRENDS_DATA=/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts MPLBACKEND=Agg
    python <script> [OUTDIR]

| Script | Analysis | Output |
|---|---|---|
| `a1_a3_a9_spread_and_bias.py` | Spread ratios of the pooled AIMIP members against AMIP, AMIP-piForcing and the pooled reference, with and without MD-1p5; per-model bias against ERA5 | `results/a1_a9_spread_ratios.csv`, `results/a3_model_bias.csv` |
