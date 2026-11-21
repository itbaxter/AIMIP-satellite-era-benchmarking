#!/usr/bin/env python
"""
Figure 6: Horizontal streamfunction trend (hsf250) at 250 hPa for each model.

This script reads monthly HSF products in data/monthly_streamfunction,
computes annual means for 1981-2014, fits linear trends on those annual means,
and plots the integrated trend over the requested period using the fig S3 map
style.
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402

import os
import re
import glob
import gc
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import t as student_t
from scipy.stats import pearsonr
from pattern_corr_sig import pattern_corr, CAPTION as CORR_CAPTION

import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.5
mpl.rcParams['hatch.color'] = 'gray'

BASE_DIR = paths.CTB_DIR
DATA_DIR = os.path.join(BASE_DIR, "data", "monthly_streamfunction")
# Reordered ACE2 panel set -- see data/figures/reordered_panels/
OUTPUT_DIR = "/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/ClimTrendBench/main/data/figures/reordered_panels"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DIAG_NAME = "hsf250"
START_YEAR = 1981
END_YEAR = 2014
N_YEARS = END_YEAR - START_YEAR + 1

# Map-panel curation: the ACE2 fixed-CO2 run takes the NeuralGCM-HRD panel slot.
EXCLUDED_MODELS = {"NeuralGCM-HRD"}

MODEL_PLOT_ORDER = [
    "ERA5",             # a
    "AMIP",             # b
    "AMIP-piForcing",   # c
    "NeuralGCM",        # d — NeuralGCM (37-member, va_ngcm)
    "NeuralGCM (AIMIP)",  # e — NeuralGCM (AIMIP 5-member)
    "MD-1p5",           # f
    "ArchesWeather-V2",     # g
    "ArchesWeatherGen-V2",  # h
    "cBottle-1-3",      # i
    "ACE2-1-ERA5",      # j — ACE2-ERA5 AIMIP (aimip_ACE2-ERA5)
    "ACE2-ERA5 (full forcing)",  # k — ACE2-ERA5 full forcing (va_ace2_37)
    "ACE2-ERA5 (fixed CO$_2$)",  # l
]


def build_diverging_cmap(cmap_neg, cmap_pos):
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    white = np.ones((20, 4))
    return LinearSegmentedColormap.from_list("custom_div", np.vstack((colors2, white, colors1)))


# Match the fig S3 contour-spacing style while keeping the hsf250 range.
PLOT_VMAX = 6.0
PLOT_LEVELS = np.arange(-PLOT_VMAX, PLOT_VMAX + 0.001, PLOT_VMAX / 10.0)
CBAR_TICKS = np.arange(-PLOT_VMAX, PLOT_VMAX + 0.001, 1.2)


def _get_name(da, candidates):
    for c in candidates:
        if c in da.coords or c in da.dims:
            return c
    for d in da.dims:
        for c in candidates:
            if c in d.lower():
                return d
    return None


def _detect_var(ds, candidates):
    for v in candidates:
        if v in ds.data_vars:
            return ds[v]
    for v in ds.data_vars:
        if v.lower() in candidates:
            return ds[v]
    if len(ds.data_vars) == 1:
        return ds[list(ds.data_vars)[0]]
    return None


def _chunk_dataset(ds):
    chunk_map = {}
    for key in ["time", "lat", "latitude", "lon", "longitude", "member_id"]:
        if key not in ds.dims:
            continue
        if key == "time":
            chunk_map[key] = min(120, ds.sizes[key])
        elif key in ("lat", "latitude"):
            chunk_map[key] = min(180, ds.sizes[key])
        elif key in ("lon", "longitude"):
            chunk_map[key] = min(360, ds.sizes[key])
        else:
            chunk_map[key] = min(10, ds.sizes[key])
    if chunk_map:
        ds = ds.chunk(chunk_map)
    return ds


def _find_vertical_name(da):
    return _get_name(da, ["plev", "level", "lev", "pressure", "isobaricInhPa"])


def _select_250_hpa(da):
    lev_name = _find_vertical_name(da)
    if lev_name is None:
        if "model_layer" in da.dims:
            layer_index = min(2, da.sizes["model_layer"] - 1)
            return da.isel(model_layer=layer_index)
        return da

    lev = da[lev_name]
    lev_abs_max = float(np.nanmax(np.abs(lev.values)))
    target = 25000.0 if lev_abs_max > 2000 else 250.0
    return da.sel({lev_name: target}, method="nearest")


def _extract_hsf_var(ds):
    hsf = _detect_var(ds, ["hsf"])
    if hsf is not None:
        return hsf
    raise ValueError(f"Could not find HSF variable in dataset vars={list(ds.data_vars)}")


def _infer_model_name_from_hsf_file(path):
    base = os.path.basename(path)
    model = re.sub(r"^hsf_", "", base)
    model = re.sub(rf"_monthly_{START_YEAR}_{END_YEAR}\.nc$", "", model)

    mapping = {
        "va_era5": "ERA5",
        "va_amip": "AMIP",
        "va_ace2_37": "ACE2-ERA5 (full forcing)",
        "va_ace2_fixed": "ACE2-ERA5 (fixed CO$_2$)",
        "va_ngcm": "NeuralGCM",
        "ua_amip_piforcing": "AMIP-piForcing",
        "aimip_ACE2-ERA5": "ACE2-1-ERA5",
        "aimip_ArchesWeather": "ArchesWeather-V2",
        "aimip_ArchesWeatherGen": "ArchesWeatherGen-V2",
        "aimip_MD-1p5": "MD-1p5",
        "aimip_NeuralGCM": "NeuralGCM (AIMIP)",
        "aimip_NeuralGCM-HRD": "NeuralGCM-HRD",
        "aimip_cBottle-1-3": "cBottle-1-3",
    }
    return mapping.get(model, model)


def _model_sort_key(name):
    if name in MODEL_PLOT_ORDER:
        return (0, MODEL_PLOT_ORDER.index(name))
    return (1, name)


def _collect_hsf_sources():
    hsf_files = sorted(glob.glob(os.path.join(DATA_DIR, "hsf_*_monthly_*nc")))
    out = {}
    for hsf_path in hsf_files:
        model = _infer_model_name_from_hsf_file(hsf_path)
        if model in EXCLUDED_MODELS:
            continue
        out[model] = hsf_path
    return out


def _prepare_annual_hsf(ds):
    hsf = _extract_hsf_var(ds)
    hsf = _select_250_hpa(hsf)

    if "time" not in hsf.dims:
        raise ValueError("Monthly HSF dataset must include a time dimension")

    hsf = hsf.sel(time=slice(f"{START_YEAR}-01-01", f"{END_YEAR}-12-31"))
    if "member_id" not in hsf.dims:
        hsf = hsf.expand_dims(member_id=[1])

    lat = _get_name(hsf, ["lat", "latitude"])
    lon = _get_name(hsf, ["lon", "longitude"])
    if lat is None or lon is None:
        raise ValueError("Could not find lat/lon in HSF trend field")

    hsf = hsf.rename({lat: "lat", lon: "lon"}).sortby("lat")
    if float(hsf["lon"].max()) > 180:
        hsf = hsf.assign_coords({"lon": (((hsf["lon"] + 180) % 360) - 180)}).sortby("lon")

    annual = hsf.groupby("time.year").mean("time")
    annual = annual.sel(year=slice(START_YEAR, END_YEAR))
    if annual.sizes.get("year", 0) != N_YEARS:
        raise ValueError(
            f"Expected {N_YEARS} annual means from {START_YEAR}-{END_YEAR}, got {annual.sizes.get('year', 0)}"
        )

    annual.name = DIAG_NAME
    return annual


def _compute_trend_and_pvalue(annual_da):
    if annual_da.sizes.get("year", 0) < 3:
        raise ValueError("Need at least three annual means to compute a trend")

    x = annual_da["year"].astype(np.float64)
    x_mean = x.mean("year")
    x_anom = x - x_mean
    sxx = (x_anom ** 2).sum("year")

    y_mean = annual_da.mean("year")
    slope = ((annual_da - y_mean) * x_anom).sum("year") / sxx
    intercept = y_mean - slope * x_mean

    resid = annual_da - (slope * x + intercept)
    dof = annual_da.sizes["year"] - 2
    sse = (resid ** 2).sum("year")
    stderr = np.sqrt((sse / dof) / sxx)
    t_stat = xr.where(stderr > 0, slope / stderr, np.nan)
    p_value = xr.apply_ufunc(
        lambda z: 2.0 * student_t.sf(z, dof),
        np.abs(t_stat),
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    return slope, p_value


def _prepare_model_trend(path):
    ds = xr.open_dataset(path)
    ds = _chunk_dataset(ds)
    try:
        annual_hsf = _prepare_annual_hsf(ds)
        member_slope, _ = _compute_trend_and_pvalue(annual_hsf)
        slope = member_slope.mean("member_id")
        _, p_value = _compute_trend_and_pvalue(annual_hsf.mean("member_id"))
        # Keep per-member slopes for outside-spread stippling (task 6)
        result = xr.Dataset({"slope": slope, "p": p_value,
                              "member_slopes": member_slope}).load()
        return result
    finally:
        ds.close()
        gc.collect()


def _outside_spread_mask(era5_slope, member_slopes, model_lat, model_lon):
    """True where ERA5 trend falls outside the 5-95th pct of model member slopes.
    Uses 5-95th percentile for ensembles ≥ 2 members; full range for n=1."""
    if "member_id" not in member_slopes.dims or member_slopes.sizes["member_id"] < 2:
        return None
    # Regrid ERA5 to model grid for comparison
    era5_on_model = era5_slope.interp(lat=model_lat, lon=model_lon, method="linear")
    lo = member_slopes.quantile(0.05, dim="member_id", skipna=True).drop_vars("quantile")
    hi = member_slopes.quantile(0.95, dim="member_id", skipna=True).drop_vars("quantile")
    return (era5_on_model < lo) | (era5_on_model > hi)


def _safe_corr_with_era5(model_name, model_slope, era5_slope):
    try:
        era5_on_model = era5_slope.interp(
            lat=model_slope["lat"],
            lon=model_slope["lon"],
            method="linear",
        )
        # n_eff-corrected p (pattern_corr_sig): raw-N pearsonr p is far too
        # small for spatially autocorrelated trend fields.
        r, p, n_eff, n = pattern_corr(
            era5_on_model.transpose("lat", "lon").values,
            model_slope.transpose("lat", "lon").values,
        )
        print(f"  {model_name:18s} r={r:+.2f}  p={p:.3f}  n_eff={n_eff:.1f} of {n}")
        return float(r), float(p)
    except Exception as exc:
        print(f"Warning: correlation failed for {model_name}: {exc}")
        return np.nan, np.nan


def _title_with_corr(name, r, p):
    if np.isfinite(r):
        star = "*" if (np.isfinite(p) and p < 0.05) else ""
        return f"{name}\n(r={r:.2f}{star})"
    return f"{name} (r=nan)"


def _plot_map(ax, ds, title, panel_label, cmap, stipple_mask=None):
    try:
        hsf250_period = 1.0e-6 * ds["slope"] * N_YEARS
        field = hsf250_period.transpose("lat", "lon").values
        lons = hsf250_period["lon"].values
        cyclic_field, cyclic_lons = add_cyclic_point(field, coord=lons)

        print(title, len(hsf250_period["lat"]), len(hsf250_period["lon"]))
        im = ax.contourf(
            cyclic_lons, hsf250_period["lat"].values, cyclic_field,
            levels=PLOT_LEVELS,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            extend="both",
        )

        if stipple_mask is not None:
            sig = xr.where(stipple_mask, 1.0, 0.0)
            sig_field, sig_lons = add_cyclic_point(sig.transpose("lat", "lon").values, coord=sig["lon"].values)
            ax.contourf(
                sig_lons,
                sig["lat"].values,
                sig_field,
                levels=[0.5, 1.5],
                colors="none",
                hatches=["..."],
                transform=ccrs.PlateCarree(),
                alpha=0.0,
            )

        ax.coastlines(linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.2, alpha=0.4)
        ax.set_global()
        ax.set_aspect(1.2)

        ax.set_title(title, fontsize=10, weight="bold")

        ax.text(-0.08, 1.05, panel_label, transform=ax.transAxes, fontsize=12, weight="bold")
        return im
        
    except Exception as e:
        print(f"  Error plotting {title}: {e}")
        ax.text(0.5, 0.5, f"{title}\n(plot failed)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.text(-0.08, 1.05, panel_label, transform=ax.transAxes, fontsize=12, weight="bold")
        ax.axis('off')
        return None


def main():
    sources = _collect_hsf_sources()

    if not sources:
        raise ValueError(f"No monthly HSF files found with pattern hsf_*_monthly_*nc in {DATA_DIR}")

    names = sorted(sources.keys(), key=_model_sort_key)
    # has_era5_top_row = len(names) > 0 and names[0] == "ERA5"
    has_era5_top_row = False  # Disable special ERA5 top row for now to improve comparability across models
    if has_era5_top_row:
        names_rest = names[1:]
        n_rest = len(names_rest)
        ncols = max(1, int(np.round(np.sqrt(max(n_rest, 1)))))
        nrows_rest = int(np.ceil(max(n_rest, 1) / ncols))
        nrows_total = 1 + nrows_rest

        fig = plt.figure(figsize=(8.5, 9))
        gs = GridSpec(
            nrows_total,
            ncols,
            figure=fig,
            left=0.04,
            right=0.99,
            top=0.94,
            bottom=0.12,
            wspace=0.12,
            hspace=0.05,
        )
    else:
        names_rest = names
        n = len(names_rest)
        ncols = 3  # 3x4 layout for 12 datasets
        nrows_rest = int(np.ceil(n / ncols))
        fig = plt.figure(figsize=(8, 11))
        gs = GridSpec(
            nrows_rest,
            ncols,
            figure=fig,
            left=0.04,
            right=0.99,
            top=0.95,
            bottom=0.12,
            wspace=0.05,
            hspace=0.05,
        )

    cmap = build_diverging_cmap("Blues", "Oranges")
    panel_labels = "abcdefghijklmnopqrstuvwxyz"

    products = {}
    for name in names:
        print(f"Preparing trend product for {name}...")
        products[name] = _prepare_model_trend(sources[name])

    if "ERA5" not in products:
        raise ValueError("ERA5 is required to compute spatial correlations")

    era5_slope = products["ERA5"]["slope"]
    corr_stats = {}
    for name in names:
        corr_stats[name] = _safe_corr_with_era5(name, products[name]["slope"], era5_slope)

    def _get_stipple(name, ds):
        if name == "ERA5":
            # ERA5 panel: stipple where trend is locally significant at p<0.05
            if "p" in ds.data_vars:
                return xr.where(ds["p"] < 0.05, True, False)
            return None
        else:
            # Model panels: stipple where ERA5 trend falls outside the model's
            # 5-95th percentile of member slopes (=where model disagrees with obs)
            if "member_slopes" not in ds.data_vars:
                return None
            return _outside_spread_mask(
                era5_slope, ds["member_slopes"],
                ds["slope"]["lat"], ds["slope"]["lon"],
            )

    im = None
    successful_plots = []
    panel_idx = 0

    if has_era5_top_row:
        era5_name = names[0]
        ax = fig.add_subplot(gs[0, :], projection=ccrs.Robinson(central_longitude=210))
        print(f"Plotting {era5_name}...")
        r_val, p_val = corr_stats[era5_name]
        title = _title_with_corr(era5_name, r_val, p_val)
        stipple = _get_stipple(era5_name, products[era5_name])
        result = _plot_map(ax, products[era5_name], title, panel_labels[panel_idx], cmap,
                           stipple_mask=stipple)
        panel_idx += 1
        if result is not None:
            im = result
            successful_plots.append(ax)

        for i, name in enumerate(names_rest):
            r, c = divmod(i, ncols)
            ax = fig.add_subplot(gs[r + 1, c], projection=ccrs.Robinson(central_longitude=210))
            print(f"Plotting {name}...")
            r_val, p_val = corr_stats[name]
            title = _title_with_corr(name, r_val, p_val)
            stipple = _get_stipple(name, products[name])
            result = _plot_map(ax, products[name], title, panel_labels[panel_idx], cmap,
                               stipple_mask=stipple)
            panel_idx += 1
            if result is not None:
                im = result
                successful_plots.append(ax)

        for j in range(len(names_rest), nrows_rest * ncols):
            r, c = divmod(j, ncols)
            ax = fig.add_subplot(gs[r + 1, c])
            ax.axis("off")
    else:
        for i, name in enumerate(names_rest):
            r, c = divmod(i, ncols)
            ax = fig.add_subplot(gs[r, c], projection=ccrs.Robinson(central_longitude=210))
            print(f"Plotting {name}...")
            r_val, p_val = corr_stats[name]
            title = _title_with_corr(name, r_val, p_val)
            stipple = _get_stipple(name, products[name])
            result = _plot_map(ax, products[name], title, panel_labels[panel_idx], cmap,
                               stipple_mask=stipple)
            panel_idx += 1
            if result is not None:
                im = result
                successful_plots.append(ax)

        for j in range(len(names_rest), nrows_rest * ncols):
            r, c = divmod(j, ncols)
            ax = fig.add_subplot(gs[r, c])
            ax.axis("off")

    # Add colorbar only if we have at least one successful plot
    if im is not None and successful_plots:
        # cax = fig.add_axes([0.945, 0.12, 0.012, 0.72] if has_era5_top_row else [0.945, 0.18, 0.012, 0.64])
        cax = fig.add_axes([0.19, 0.11, 0.65, 0.02])
        cb = plt.colorbar(im, cax=cax, drawedges=True, orientation='horizontal')
        cb.set_ticks(CBAR_TICKS)
        cb.set_label(f"1981-2014 $\\psi$250 trend ($\mathrm{{10^6\ m^2\ s^{{-1}}}}$ / {N_YEARS} yr)", fontsize=11)
        cb.ax.tick_params(labelsize=9)

    out_png = os.path.join(OUTPUT_DIR, f"fig6_{DIAG_NAME}_annual_{START_YEAR}_{END_YEAR}_spatial_trends_reordered.png")
    out_pdf = os.path.join(OUTPUT_DIR, f"fig6_{DIAG_NAME}_annual_{START_YEAR}_{END_YEAR}_spatial_trends_reordered.pdf")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
