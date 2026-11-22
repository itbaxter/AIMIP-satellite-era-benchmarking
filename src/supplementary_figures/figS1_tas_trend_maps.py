#!/usr/bin/env python
"""
Figure S1: Surface air temperature (tas) spatial trends (lat x lon) for each model.
Uses processed trend products in scripts/aimip/data/surface_trends.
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
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap

import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.5
mpl.rcParams['hatch.color'] = 'gray'

try:
    import healpix as hp
    import easygems.remap as egr
    import easygems.healpix as egh
    HEALPIX_AVAILABLE = True
except ImportError:
    HEALPIX_AVAILABLE = False
    print("Warning: healpix/easygems not available, cBottle remapping will be skipped")

BASE_DIR = paths.CTB_DIR
PARENT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PARENT_DIR, "data", "surface_trends")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

VAR = "huss"
SEASON = "annual"
START_YEAR = 1981
END_YEAR = 2014
N_YEARS = END_YEAR - START_YEAR + 1


def build_diverging_cmap(cmap_neg, cmap_pos):
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    white = np.ones((20, 4))
    return LinearSegmentedColormap.from_list("custom_div", np.vstack((colors2, white, colors1)))


def _get_name(da, candidates):
    for c in candidates:
        if c in da.coords or c in da.dims:
            return c
    for d in da.dims:
        for c in candidates:
            if c in d.lower():
                return d
    return None  # Return None instead of raising error


def _is_healpix(ds):
    """Check if dataset uses healpix grid (like cBottle)"""
    has_latlon = (_get_name(ds, ["lat", "latitude"]) is not None and
                  _get_name(ds, ["lon", "longitude"]) is not None)
    if has_latlon:
        return False

    healpix_tokens = ("cell", "ncell", "ncol", "face", "vertex", "pix", "i")
    for dim in ds.dims:
        d = dim.lower()
        if any(tok in d for tok in healpix_tokens):
            return True
    return False


def _find_coord_like(ds, names):
    for name in names:
        if name in ds.coords:
            return ds[name]
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None

def _remap_healpix_to_latlon(ds, var_name=None):
    """Remap healpix data to regular lat/lon grid, handling time dimension if present"""
    if not HEALPIX_AVAILABLE:
        print(f"  Cannot remap healpix data: easygems not installed")
        return None
    
    try:
        # Find the data variable
        if var_name is None or var_name not in ds.data_vars:
            # Try to detect it
            for v in ["slope", "polyfit_coefficients", "tas", "trend"]:
                if v in ds.data_vars:
                    var_name = v
                    break
            else:
                var_name = list(ds.data_vars)[0] if ds.data_vars else None
        
        if var_name is None:
            print(f"  No variable found to remap")
            return None
            
        data = ds[var_name]
        if var_name == "polyfit_coefficients" and "degree" in data.dims:
            data = data.sel(degree=1, drop=True)
            
        if 'member_id' in data.dims:
            data = data.mean('member_id')
        
        # Healpix parameters
        order = zoom = 6
        nside = hp.order2nside(order)
        pixels = np.arange(hp.nside2npix(nside))
        hp_lon, hp_lat = hp.pix2ang(nside=nside, ipix=pixels, lonlat=True, nest=True)
        
        # Create target lat/lon grid
        target_lon = np.arange(-180, 180, 1.0)
        target_lat = np.arange(-89.5, 90.0, 1.0)
        lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)
        
        # Compute weights
        src_lon = _find_coord_like(ds, ["longitude", "lon", "clon"])
        src_lat = _find_coord_like(ds, ["latitude", "lat", "clat"])
        if src_lon is None or src_lat is None:
            print(f"  Cannot find longitude/latitude in dataset")
            return None
        
        weights = egr.compute_weights_delaunay(
            points=(src_lon, src_lat),
            xi=(lon_grid.ravel(), lat_grid.ravel())
        )
        
        # Handle time dimension if present
        time_coord = None
        if 'time' in data.dims:
            time_coord = data['time'].values
            n_time = len(time_coord)
            remapped_list = []
            for t in range(n_time):
                data_t = data.isel(time=t)
                remapped_t = egr.apply_weights(data_t, **weights)
                remapped_list.append(np.asarray(remapped_t))
            remapped = np.stack([arr.reshape(lat_grid.shape) for arr in remapped_list], axis=0)
            remapped_da = xr.DataArray(
                remapped,
                coords={'time': time_coord, 'lat': target_lat, 'lon': target_lon},
                dims=['time', 'lat', 'lon']
            )
        else:
            # Apply remapping (no time dimension)
            remapped = egr.apply_weights(data, **weights)
            remapped_2d = np.asarray(remapped).reshape(lat_grid.shape)
            remapped_da = xr.DataArray(
                remapped_2d,
                coords={'lat': target_lat, 'lon': target_lon},
                dims=['lat', 'lon']
            )
        
        # Create new dataset with proper variable name
        new_ds = xr.Dataset({var_name: remapped_da})
        
        # Handle p variable if present
        if 'p' in ds.data_vars:
            p_data = ds['p']
            if 'member_id' in p_data.dims:
                p_data = p_data.mean('member_id')
            
            if 'time' in p_data.dims:
                p_list = []
                for t in range(len(time_coord)):
                    p_t = p_data.isel(time=t)
                    p_remapped_t = egr.apply_weights(p_t, **weights)
                    p_list.append(np.asarray(p_remapped_t))
                p_remapped = np.stack([arr.reshape(lat_grid.shape) for arr in p_list], axis=0)
                new_ds['p'] = xr.DataArray(
                    p_remapped, 
                    coords={'time': time_coord, 'lat': target_lat, 'lon': target_lon}, 
                    dims=['time', 'lat', 'lon']
                )
            else:
                p_remapped = egr.apply_weights(p_data, **weights)
                p_remapped_2d = np.asarray(p_remapped).reshape(lat_grid.shape)
                new_ds['p'] = xr.DataArray(
                    p_remapped_2d, 
                    coords={'lat': target_lat, 'lon': target_lon}, 
                    dims=['lat', 'lon']
                )
        
        return new_ds
        
    except Exception as e:
        print(f"  Error remapping healpix data: {e}")
        import traceback
        traceback.print_exc()
        return None


def _detect_plot_var(ds):
    for v in ["slope", "polyfit_coefficients", "tas", "trend"]:
        if v in ds.data_vars:
            arr = ds[v]
            if v == "polyfit_coefficients" and "degree" in arr.dims:
                arr = arr.sel(degree=1, drop=True)
            return arr
    if len(ds.data_vars) > 0:
        return ds[list(ds.data_vars)[0]]
    return None


def _standard_sources():
    out = {}
    for src in ["era5", "amip", "ace2", "ngcm"]:
        p = os.path.join(DATA_DIR, f"{VAR}_{src}_{SEASON}_trend_clim_{START_YEAR}_{END_YEAR}.nc")
        if os.path.exists(p):
            try:
                out[src.upper() if src != "ngcm" else "NeuralGCM"] = xr.open_dataset(p)
            except Exception as e:
                print(f"Error loading {src}: {e}")
    return out


def _aimip_sources():
    out = {}
    pattern = os.path.join(DATA_DIR, f"{VAR}_*_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc")
    for p in sorted(glob.glob(pattern)):
        base = os.path.basename(p)
        model = base.replace(f"{VAR}_", "").replace(f"_{SEASON}_aimip_trend_clim_{START_YEAR}_{END_YEAR}.nc", "")
        try:
            out[model] = xr.open_dataset(p)
        except Exception as e:
            print(f"Error loading {model}: {e}")
    return out


def _plot_map(ax, ds, title, panel_label, cmap):
    try:
        # Check if healpix and remap if needed
        # if _is_healpix(ds):
        if title in ["cBottle", "cBottle-1-3"]:
            print(f"  Remapping healpix data for {title}...")
            ds = _remap_healpix_to_latlon(ds)
            if ds is None:
                ax.text(0.5, 0.5, f"{title}\n(remapping failed)", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(title, fontsize=10, weight="bold")
                ax.text(-0.08, 1.05, panel_label, transform=ax.transAxes, fontsize=12, weight="bold")
                ax.axis('off')
                return None
        
        slope = _detect_plot_var(ds)
        if slope is None:
            raise ValueError("Could not find slope variable")
            
        if 'member_id' in slope.dims:
            slope = slope.mean("member_id")
        slope = slope * N_YEARS

        lat = _get_name(slope, ["lat", "latitude"])
        lon = _get_name(slope, ["lon", "longitude"])
        
        if lat is None or lon is None:
            raise ValueError(f"Could not find lat/lon coordinates")

        slope = slope.sortby(lat)
        if slope[lon].max() > 180:
            slope = slope.assign_coords({lon: (((slope[lon] + 180) % 360) - 180)}).sortby(lon)

        
        if VAR == "huss":
            slope = slope * 1000
            vmax = 1.0
        elif VAR == "tas":
            vmax = 4.0
        print(title, len(slope[lat]), len(slope[lon]))
        im = ax.contourf(
            slope[lon], slope[lat], slope.transpose(lat, lon).values,
            levels=np.arange(-vmax, vmax + 0.01, vmax / 10),
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            extend="both",
        )

        if "p" in ds.data_vars:
            p = ds["p"]
            if "member_id" in p.dims:
                p = p.mean("member_id")
            p = p.sortby(lat)
            if p[lon].max() > 180:
                p = p.assign_coords({lon: (((p[lon] + 180) % 360) - 180)}).sortby(lon)
            sig = xr.where(p < 0.05, 1.0, 0.0)
            ax.contourf(
                p[lon], p[lat], sig.transpose(lat, lon).values,
                levels=[0.5, 1.5],
                colors="none",
                hatches=["..."],
                transform=ccrs.PlateCarree(),
                alpha=0.0,
            )

        ax.coastlines(linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.2, alpha=0.4)
        ax.set_global()
        if panel_label == "b":
            ax.set_title('ACE2-ERA5 (fixed CO2)', fontsize=10, weight="bold")
        else:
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
    data = {}
    data.update(_standard_sources())
    data.update(_aimip_sources())

    if not data:
        raise ValueError(f"No {VAR} files found for {SEASON} in {DATA_DIR}")

    names = list(data.keys())
    n = len(names)
    ncols = np.round(np.sqrt(n)).astype(int)
    nrows = int(np.ceil(n / ncols))

    fig = plt.figure(figsize=(12,10))
    gs = GridSpec(nrows, ncols, figure=fig, left=0.04, right=0.94, top=0.93, bottom=0.10, wspace=0.12, hspace=0.05)

    if VAR == "tas":
        cmap = build_diverging_cmap("Blues", "Oranges")
    else:
        cmap = build_diverging_cmap("YlOrBr", "GnBu")
    panel_labels = "abcdefghijklmnopqrstuvwxyz"

    im = None
    successful_plots = []
    for i, name in enumerate(names):
        r, c = divmod(i, ncols)
        ax = fig.add_subplot(gs[r, c], projection=ccrs.Robinson())
        print(f"Plotting {name}...")
        result = _plot_map(ax, data[name], name, panel_labels[i], cmap)
        if result is not None:
            im = result
            successful_plots.append(ax)

    # Turn off extra subplots
    for j in range(len(names), nrows * ncols):
        r, c = divmod(j, ncols)
        ax = fig.add_subplot(gs[r, c])
        ax.axis("off")

    # Add colorbar only if we have at least one successful plot
    if im is not None and successful_plots:
        cax = fig.add_axes([0.945, 0.18, 0.012, 0.64])
        cb = plt.colorbar(im, cax=cax)
        if VAR == "tas":
            cb.set_label(f"{VAR.lower()} trend (K / {N_YEARS} yr)", fontsize=9)
        elif VAR == "huss":
            cb.set_label(f"{VAR.lower()} trend (g/kg / {N_YEARS} yr)", fontsize=9)
        cb.ax.tick_params(labelsize=8)

    out_png = os.path.join(OUTPUT_DIR, f"figS3_{VAR}_{SEASON}_spatial_trends.png")
    out_pdf = os.path.join(OUTPUT_DIR, f"figS3_{VAR}_{SEASON}_spatial_trends.pdf")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
