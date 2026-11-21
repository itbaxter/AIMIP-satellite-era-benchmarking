# %%
"""
Adapted from code originally made by Nicholas Lutsko (EAPS department, MIT) 
Retrieved from Nick's website: https://nicklutsko.github.io/code/ 


Functions for calculating eddy flux co-spectra. Script follows technique of Hayashi (1971) 
(see also Randel and Held (1991)) and calculates spectra at a specific height.

Includes functions to calculate space-time cross-spectra and phase-speed cross-spectrum.

Updated May 30th 2018 -- fixed bug identified by Ben Toms
Updated March 14th 2019 -- fixed several bugs identified by Neil Lewis

Updated May 2024 -- adapted for Python3, xarray, and with some modifications to increase speed by Ian Baxter

Tested using Python 3.12
"""
# Code-release layout: shared modules in src/common, figure scripts in src/main_figures and
# src/supplementary_figures; input and output locations in src/common/paths.py.
import os as _os, sys as _sys  # noqa: E401
_SRC_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("supplementary_figures", "main_figures", "common"):
    if _os.path.join(_SRC_DIR, _d) not in _sys.path:
        _sys.path.insert(0, _os.path.join(_SRC_DIR, _d))
import paths  # noqa: E402
# %%
# Import required libraries for numerical computing, signal processing, interpolation, and plotting
import numpy as np
import xarray as xr
import scipy.signal as ss
import scipy.interpolate as si
import matplotlib.pyplot as plt
from scipy.signal import convolve2d, detrend
import glob as glob
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
import logging
import time
import gc
import os
import sys
import signal
try:
    import psutil
except Exception:
    psutil = None
import resource
try:
    import tracemalloc
    TRACEMALLOC_AVAILABLE = True
except Exception:
    TRACEMALLOC_AVAILABLE = False

#import wavenumber_frequency_functions as wf
#import logging

from scipy.stats import linregress as _linregress
def linregress(da_y, da_x, dim=None):
    '''xarray-wrapped function of scipy.stats.linregress.
    Note the order of the input arguments x, y is reversed to the original scipy function.'''
    if dim is None:
        dim = [d for d in da_y.dims if d in da_x.dims][0]

    slope, intercept, r, p, stderr = xr.apply_ufunc(_linregress, da_x, da_y,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], [], [], [], []],
        vectorize=True,
        dask='allowed')
    predicted = da_x * slope + intercept

    slope.attrs['long_name'] = 'slope of the linear regression'
    intercept.attrs['long_name'] = 'intercept of the linear regression'
    r.attrs['long_name'] = 'correlation coefficient'
    p.attrs['long_name'] = 'p-value'
    stderr.attrs['long_name'] = 'standard error of the estimated gradient'
    predicted.attrs['long_name'] = 'predicted values by the linear regression model'

    return xr.Dataset(dict(slope=slope, intercept=intercept,
        r=r, p=p, stderr=stderr, predicted=predicted))


# ---------------------------
# Memory / debugging helpers
# ---------------------------
_LOG = logging.getLogger('eddy_co_spectra')
if not _LOG.handlers:
    ch = logging.StreamHandler()
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    ch.setFormatter(fmt)
    _LOG.addHandler(ch)
_LOG.setLevel(logging.INFO)


def log_resource_limits():
    try:
        limits = {
            'RLIMIT_AS': resource.getrlimit(resource.RLIMIT_AS),
            'RLIMIT_DATA': resource.getrlimit(resource.RLIMIT_DATA),
            'RLIMIT_RSS': resource.getrlimit(resource.RLIMIT_RSS),
        }
    except Exception:
        limits = {'error': 'resource limits unavailable'}
    _LOG.info('resource limits: %s', limits)


def log_system_memory(prefix=''):
    # Process memory
    try:
        if psutil is not None:
            p = psutil.Process(os.getpid())
            mem = p.memory_info()
            _LOG.info('%s process memory: rss=%.2f MB, vms=%.2f MB, shared=%.2f MB', prefix,
                      mem.rss/1024/1024, mem.vms/1024/1024, getattr(mem, 'shared', 0)/1024/1024)
        else:
            # Fallback: read /proc/self/status (Linux)
            try:
                with open('/proc/self/status') as f:
                    text = f.read()
                # grep VmRSS and VmSize
                for line in text.splitlines():
                    if line.startswith('VmRSS') or line.startswith('VmSize'):
                        _LOG.info('%s %s', prefix, line.strip())
            except Exception as e:
                _LOG.info('psutil not available and /proc/self/status read failed: %s', e)
    except Exception as e:
        _LOG.exception('error logging process memory: %s', e)

    # System memory summary
    try:
        if os.path.exists('/proc/meminfo'):
            with open('/proc/meminfo') as f:
                meminfo = ''.join(f.readlines()[:6])
            _LOG.info('%s /proc/meminfo head:\n%s', prefix, meminfo)
    except Exception:
        _LOG.debug('could not read /proc/meminfo')

    # tracemalloc
    if TRACEMALLOC_AVAILABLE:
        try:
            current, peak = tracemalloc.get_traced_memory()
            _LOG.info('%s tracemalloc current=%.2fMB peak=%.2fMB', prefix, current/1024/1024, peak/1024/1024)
        except Exception:
            _LOG.debug('tracemalloc get_traced_memory failed')


def _sigterm_handler(sig, frame):
    _LOG.warning('Received signal %s, dumping memory info...', sig)
    log_resource_limits()
    log_system_memory(prefix='SIGTERM')
    # attempt a short sleep to flush logs
    time.sleep(0.5)
    sys.exit(1)


def setup_signal_handlers():
    try:
        signal.signal(signal.SIGTERM, _sigterm_handler)
        signal.signal(signal.SIGINT, _sigterm_handler)
        _LOG.debug('signal handlers registered')
    except Exception as e:
        _LOG.debug('could not register signal handlers: %s', e)


# Start tracemalloc if available (user can disable by setting env var)
if TRACEMALLOC_AVAILABLE and os.environ.get('EDDY_TRACEMALLOC', '1') == '1':
    try:
        tracemalloc.start()
        _LOG.debug('tracemalloc started')
    except Exception:
        _LOG.debug('failed to start tracemalloc')

# %%
import xarray as xr
#---ERA5
dir = '/project/tas1/itbaxter/aimip/benchmarking_ai_variability/Circulation-Benchmarking-AI-Emulators-data/era5/'
u_era5 = xr.open_dataset(dir + 'u250/u250_era5_1958_2023.nc')['u'].resample(time='1MS').mean('time').isel(bnds=0) 
u_era5

# %%
u_era5.close()  # Close dataset to free resources

# %%

#files = sorted(glob.glob('/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/scripts/circulation_variability/wavenumber_frequency/ace2/ace2_*_u250.nc'))
files = sorted(glob.glob('/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/data/ace2*u250.nc'))
print(files)

u_ace2 = xr.open_dataset(files[0])['eastward_wind_2'].resample(time='1MS').mean('time') #ACE_READER(files[10],'eastward_wind_2').read().compute()
u_ace2


# %%
files = sorted(glob.glob('/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/data/ngcm*u250.nc'))
files

u_ngcm = xr.open_dataset(files[0])['u_component_of_wind'].resample(time='1MS').mean('time') #.sel(level=250) #.mean('latitude')
u_ngcm

# %%
file = '/project/tas1/itbaxter/for-tiffany/amip/121x240/ua/ua_CMIP6_CESM2-WACCM_day_amip_1950-2016.nc'

u_amip = xr.open_dataset(file).sel(plev=25000)['ua'].resample(time='1MS').mean('time').squeeze()
u_amip

# %%
def get_winds(ds,season='DJFM'):
    if season == 'DJFM':
        ds_sel = ds.sel(time=ds.time.dt.month.isin([1,2,3,12])).mean('time') #.groupby('time.month').mean('time').mean('month')
    elif season == 'JJAS':
        ds_sel = ds.sel(time=ds.time.dt.month.isin([6,7,8,9])).mean('time') #.groupby('time.month').mean('time').mean('month')
    #ds_sel = ds_sel.sel(time=~((ds_sel.time.dt.month == 2) & (u_sel.time.dt.day == 29)))
    return ds_sel


# %%
p_spec = {}
p_spec['ERA5_DJFM'] = xr.open_dataset('./era5_DJFM_phase_speed_spectra.nc')['__xarray_dataarray_variable__']
p_spec['ERA5_JJAS'] = xr.open_dataset('./era5_JJAS_phase_speed_spectra.nc')['__xarray_dataarray_variable__']

p_spec['AMIP_DJFM'] = xr.open_dataset('./new/amip_DJFM_phase_speed_spectra.nc')['__xarray_dataarray_variable__']
p_spec['AMIP_JJAS'] = xr.open_dataset('./new/amip_JJAS_phase_speed_spectra.nc')['__xarray_dataarray_variable__']

p_spec['ACE2_DJFM'] = xr.open_dataset('./new/ace2_DJFM_phase_speed_spectra.nc')['__xarray_dataarray_variable__']
p_spec['ACE2_JJAS'] = xr.open_dataset('./new/ace2_JJAS_phase_speed_spectra.nc')['__xarray_dataarray_variable__']

p_spec['NGCM_DJFM'] = xr.open_dataset('./new/ngcm_DJFM_phase_speed_spectra.nc')['__xarray_dataarray_variable__']
p_spec['NGCM_JJAS'] = xr.open_dataset('./new/ngcm_JJAS_phase_speed_spectra.nc')['__xarray_dataarray_variable__']

# %%
C = p_spec['ERA5_DJFM']['c'] #.values
dc = xr.DataArray(np.gradient(C), coords={'c': C}, dims=['c'])
#C = C[C != 0]
# p_spec.coords['c'] = C
coslat = (np.cos(np.radians(u_era5['lat'])))

R = 6.371e6
dx = 2 * np.pi * R / float(128)  # meters per longitude grid point
dx_scaled = dx * np.cos(np.radians(u_era5['lat'])) #/ float(j)

data = (1000*p_spec['ERA5_DJFM'].sel(year=slice(1981,1987)).mean('year')/dc).where(abs(C) >= 1)
print(data)
p = data.plot.contourf(
    #levels=np.arange(-3.0,3.01,0.5), 
    levels=21,
    extend='both',
    cmap='RdBu_r')

contours = data.plot.contour(x='c', levels=p.levels, linewidths=0.6, colors='k')

plt.clabel(contours, inline=True, fontsize=8, fmt='%1.1f')

get_winds(u_era5.mean('lon'), season='DJFM').squeeze().plot(y='lat',c='k')
plt.axvline(0, color='k', linestyle='--', linewidth=0.5)

# %%


def compute_emfc_rh91_vectorized(uv_power_by_c):
    """Vectorized EMFC computation following RH91 Eq. 9"""
    a = 6.371e6
    lat = uv_power_by_c['lat']
    lat_rad = np.deg2rad(lat)
    coslat = np.cos(lat_rad)
    
    # Apply cos(lat) weighting
    flux_cos = uv_power_by_c * coslat
    
    # Compute derivative
    d_flux_cos = flux_cos.differentiate('lat') * (np.pi/180)
    
    # EMFC
    emfc = -1/(a * coslat) * d_flux_cos
    
    emfc.attrs['units'] = 'm/s^2'
    return emfc

# %%
def compute_emfc(uv_power, lat_name='lat'):
    """
    Compute eddy momentum flux convergence (EMFC) following Chen and Held (2007, JAS Eq. 1).

    Parameters
    ----------
    uv_power : xarray.DataArray
        Eddy momentum flux (e.g., sum of u'v' cospectrum over k and omega), shape (..., latitude)
    lat_name : str
        Name of the latitude coordinate in uv_power

    Returns
    -------
    emfc : xarray.DataArray
        Eddy momentum flux convergence (units: m/s^2), same shape as input minus latitude
    """
    # Earth's radius in meters
    a = 6.371e6
    lat = uv_power[lat_name]
    lat_rad = np.deg2rad(lat)
    coslat = np.cos(lat_rad)

    # Chen & Held (2007) Eq. 1: EMFC = -1/(a cos(phi)) * d/dphi (uv cos(phi))
    # phi in radians
    flux_cos = uv_power * coslat
    dphi = np.gradient(lat_rad)
    d_flux_cos_dphi = xr.apply_ufunc(
        np.gradient, flux_cos, dphi,
        input_core_dims=[[lat_name], [lat_name]],
        output_core_dims=[[lat_name]],
        vectorize=True
    )
    emfc = -1 / (a * coslat) * d_flux_cos_dphi 
    emfc.name = 'emfc'
    emfc.attrs['units'] = 'm/s^2'
    emfc.attrs['long_name'] = 'Eddy momentum flux convergence (Chen & Held 2007 Eq. 1)'
    return emfc * 86400

# %%
def compute_emfc_clean(uv_power, lat_name='lat'):
    """EMFC following Chen & Held (2007) with correct units
    
    Chen & Held (2007) Eq. 1: 
    EMFC = -1/(a*cos(phi)) * d/dphi [u'v'*cos(phi)]
    
    Input: u'v' in m^2/s^2
    Output: EMFC in m/s^2 (or m/s/day when multiplied by 86400)
    """
    a = 6.371e6  # Earth radius in meters
    lat = uv_power[lat_name]
    lat_rad = np.deg2rad(lat)
    coslat = np.cos(lat_rad)
    
    # Multiply by cos(lat) before taking derivative
    flux_cos = uv_power * coslat
    
    # Take derivative with respect to latitude in degrees, then convert to radians
    # differentiate('lat') gives d/d(lat_degrees), so multiply by (π/180) to get d/d(lat_radians)
    d_flux_cos = flux_cos.differentiate('lat') * (np.pi/180)
    
    # Apply EMFC formula: units are m/s^2
    emfc = -1 / (a * coslat) * d_flux_cos
    
    emfc.attrs['units'] = 'm/s^2'
    emfc.attrs['long_name'] = 'Eddy momentum flux convergence'
    return emfc

# %%
coslat = np.cos(np.deg2rad(u_amip['lat']))
emfc_ngcm = compute_emfc_clean(1000 * p_spec['ERA5_DJFM']) #, lat_name='lat')
emfc_ngcm

# %%
r = linregress(emfc_ngcm.sel(year=slice(1981,2013)), emfc_ngcm.sel(year=slice(1981,2013)).year,dim='year')
r

# %%
emfc_ngcm.sum('c').sel(lat=slice(-85,85)).plot()
# %%
fig = plt.figure(figsize=(5, 7.5))

ax = fig.add_subplot(211)
ax.set_xlim([-10, 40])

C = p_spec['AMIP_DJFM']['c'] #.values
dc = xr.DataArray(np.gradient(C), coords={'c': C}, dims=['c'])
#C = C[C != 0]
# p_spec.coords['c'] = C
coslat = (np.cos(np.radians(u_era5['lat'])))
levels = [-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0.5,1,1.5,2,2.5,3,3.5]
#(p_spec.mean('year')/dc/coslat).where(abs(p_spec['c']) >= 1).plot.contourf(x='c',levels=np.arange(-0.10,0.101,0.02), cmap='RdBu_r')
data = (1000*p_spec['ERA5_DJFM'].sel(year=slice(1981,2014)).mean('year')/dc).where(abs(p_spec['ERA5_DJFM']['c']) >= 1)
p = data.plot.contourf(
    #levels=np.arange(-3.0,3.01,0.5), 
    levels=levels,
    #levels=21,
    extend='both',
    cmap='BrBG')

contours = data.plot.contour(x='c', levels=[l for l in p.levels if l != 0], linewidths=0.6, colors='k')

plt.clabel(contours, inline=True, fontsize=8, fmt='%1.1f')

get_winds(u_era5.mean('lon'), season='DJFM').squeeze().plot(y='lat',c='k')
plt.axvline(0, color='k', linestyle='--', linewidth=0.5)
ax.set_title('UV Power Spectrum (DJFM): RH91')

ax = fig.add_subplot(212)
ax.set_xlim([-10, 40])

lat_range = (-85, 85)  # Adjusted latitude range for plotting

levels = [-0.1,-0.08,-0.06,-0.04,-0.02,0.02,0.04,0.06,0.08,0.1]
p = (1.0E06/100*emfc_ngcm.mean('year')).sel(lat=slice(*lat_range)).where(abs(emfc_ngcm['c']) >= 1).plot.contourf(x='c', 
    levels=21, 
    extend='both', cmap='BrBG')
# contours = (emfc_ngcm.mean('year')).sel(lat=slice(*lat_range)).where(abs(emfc_ngcm['c']) >= 1).plot.contour(x='c', 
    # levels=p.levels, linewidths=0.6, colors='k')

c1 = (1.0E06*r.slope.where(r.slope > 0)).where(abs(emfc_ngcm['c']) >= 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
    levels=[0.1, 0,2], 
    # levels=3, 
    colors='tab:red', linewidths=1.0)
c2 = (1.0E06*r.slope.where(r.slope < 0)).where(abs(emfc_ngcm['c']) >= 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
    levels = [-0.2, -0.1], 
    # levels=3, 
    colors='tab:blue', linewidths=1.0)

plt.clabel(c1, inline=True, fontsize=8,)# fmt='%1.2f')
plt.clabel(c2, inline=True, fontsize=8,) # fmt='%1.2f'

(get_winds(u_era5.mean('lon'), season='DJFM').squeeze()/coslat).plot(y='lat',c='k')


ax.set_title('EMFC (DJFM): CH07')

plt.tight_layout()
plt.savefig('./emfc_amip_djfm.png', dpi=300, bbox_inches='tight')
gc.collect()

# %%
def wrapper(ua,va,years=np.arange(1981, 2015, 1), season='DJFM'):
    if 'lon' not in ua.dims:
        ua = ua.rename({'longitude': 'lon','latitude': 'lat'})
        va = va.rename({'longitude': 'lon','latitude': 'lat'})
    p_spec, c = process(ua.squeeze(), va.squeeze(), years, season=season, apply_window=True)
    p_spec.coords['year'] = years

    C = c[0,:]
    dc = np.gradient(C)[0]
    #C = C[C != 0]
    p_spec.coords['c'] = C
    return p_spec / dc

# %%
# === Helper function for custom diverging colormap ===
def build_diverging_cmap(cmap_neg, cmap_pos):
    colors1 = plt.get_cmap(cmap_pos)(np.linspace(0, 1, 128))
    colors2 = plt.get_cmap(cmap_neg)(np.linspace(0, 1, 128))[::-1]
    white = np.ones((20, 4))
    return LinearSegmentedColormap.from_list('custom_div', np.vstack((colors2, white, colors1)))


def plot_panel(ax, data, winds, title, letter, season='DJFM', ckey='c', latkey='lat', lonkey='lon', year_range=None, c_range=(-10, 40), levels=None):
    ax.text(0.02, 0.9, letter, fontsize=28, fontweight='bold', transform=ax.transAxes)

    # Concatenate westward and eastward components along phase speed 
    K = data #xr.concat([data['West'].sortby(ckey), data['East']], dim=ckey)

    if year_range is not None:
        K = K.sel(year=slice(*year_range))

    # Apply contour plot
    coslat = np.sqrt(np.cos(np.deg2rad(K['lat'])))
    # Only apply coslat weight once - it's already applied during data processing
    # Filter out very low phase speeds and take the mean over years
    K_plot = (1.0E03*K).mean('year').where(abs(K[ckey]) >= 0.05).sel({ckey: slice(*c_range)}).squeeze()
    
    #r = 1.0E06*K.polyfit(deg=1,dim='year').polyfit_coefficients.sel(degree=1)
    #tlevels = np.linspace(-abs(r.max()),abs(r.max())+0.1,16)
    #r.where(abs(r['c']) > 0.01).plot.contourf(cmap='RdBu_r',levels=tlevels)
    #p = K_plot.plot.contour(x=ckey, y=latkey, ax=ax, colors='k', linewidths=0.8, levels=levels)

    colors = [
        '#0038a8',  # dark blue
        '#268bd2',  # medium blue
        '#7eb6ff',  # light blue
        '#ffffff',  # white (center)
        '#ffeb7f',  # light yellow
        '#ffa500',  # orange
        '#d30000'   # red
    ]

    new_cmap = build_diverging_cmap('Blues', 'OrRd')
    new_levels = np.arange(-1.6, 1.61, 0.1)

    # Create the colormap
    chen_held_cmap = LinearSegmentedColormap.from_list('chen_held', colors, N=256)
    
    # Register the colormap so it can be accessed by name
    #plt.register_cmap(cmap=chen_held_cmap)

    #levels = np.arange(-0.1, 0.11,0.02)
    levels = [-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5]
    p = K_plot.plot.contourf(x=ckey, y=latkey, ax=ax, 
                             cmap=new_cmap,
                             extend='both',
                             levels=levels,
                             add_colorbar=False,
                             )

    c = K_plot.plot.contour(x=ckey, y=latkey, ax=ax, 
                             colors='k', 
                             #extend='both',
                             linewidths=0.7,
                             levels=[-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0.5,1,1.5,2,2.5,3,3.5],
                             add_colorbar=False,
                             )

    # Overlay zonal wind
    if 'lat' not in winds.dims:
        winds = winds.rename({'latitude':'lat','longitude':'lon'})

    (get_winds(winds.sel(time=slice('1979-01-01','2013-12-31')),season=season).mean(lonkey)).plot(y=latkey, ax=ax, c='tab:purple', linewidth=2.5)

    pos = ax.get_position()
    panel_center = (pos.y1 + pos.y0) / 2
    
    # Use consistent positioning for all labels - horizontal offset and vertical center
    if letter in ['a', 'e']:
        ax.text(pos.x0-0.08, panel_center, season, 
                transform=fig.transFigure,  # Use figure coordinates for consistent positioning
                rotation=90, 
                va='center',  # Center vertically relative to panel
                ha='center',  # Center horizontally
                weight='bold', 
                fontsize=18)
    

    Kmax = K.mean('year').where(K.mean('year') == (K.mean('year').where(K['c'] >= 1).max()),drop=True)
    Kmin = K.mean('year').where(K.mean('year') == (K.mean('year').where(K['c'] >= 1).min()),drop=True)

    ax.axvline(0, linewidth=0.8, c='k')
    #if letter == 'a':
    #    ax.set_title('DJFM', weight='bold', fontsize=16)
    #elif letter == 'b':
    #    ax.set_title('JJAS', weight='bold', fontsize=16)
    if letter in ['a', 'b', 'c', 'd']:
        ax.set_title(f'{title}', weight='bold', fontsize=18)
    else:
        ax.set_title('', weight='bold', fontsize=16)
    
    if letter in ['a', 'e']:
        ax.set_ylabel('Latitude')
    else:
        ax.set_ylabel('')

    ax.set_xlim(c_range)
    ax.minorticks_on()
    ax.tick_params(axis='both', direction='in', length=5)
    if letter in ['a','b','c','d']:
        ax.set_xticks([-10, 0, 10, 20, 30, 40])
        ax.set_xticklabels([])
        ax.set_xlabel('')
    else:
        ax.set_xlabel('Phase speed (m/s)')
        ax.set_xticks([-10, 0, 10, 20, 30, 40])
        ax.set_xticklabels(['-10', '0', '10', '20', '30', '40'])
    ax.set_yticks([-80, -60, -40, -20, 0, 20, 40, 60, 80])
    ax.set_yticklabels(['80°S', '60°S', '40°S', '20°S', '0°', '20°N','40°N', '60°N', '80°N'])
    ax.set_ylim([-85,-5])

    return p, pos 

# %%
fig  = plt.figure(figsize=(15,10))

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.size'] = 16

gs = GridSpec(2, 4, wspace=0.25,hspace=0.07,top=0.95,bottom=0.07,left=0.1,right=0.9)

levels = [-3, -2.5, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 2.5, 3]

plot_panel(
    ax=fig.add_subplot(gs[0,0]),
    data=p_spec['ERA5_DJFM'],
    winds=u_era5,
    title='ERA5',
    letter='a',
    season='DJFM',
    year_range=(1981, 2014),
    levels=levels
)

plot_panel(
    ax=fig.add_subplot(gs[0,1]),
    data=p_spec['AMIP_DJFM'],
    winds=u_amip,
    title='AMIP',
    letter='b',
    season='DJFM',
    year_range=(1981, 2014),
    levels=levels
)

plot_panel(
    ax=fig.add_subplot(gs[0,2]),
    data=p_spec['ACE2_DJFM'],
    winds=u_ace2,
    title='ACE2-ERA5',
    letter='c',
    season='DJFM',
    year_range=(1981, 2014),
    levels=levels
)

p, pos1 = plot_panel(
    ax=fig.add_subplot(gs[0,3]),
    data=p_spec['NGCM_DJFM'],
    winds=u_ngcm,
    title='NGCM2.8',
    letter='d',
    season='DJFM',
    year_range=(1981, 2014),
    levels=levels,
)

# --- JJAS
plot_panel(
    ax=fig.add_subplot(gs[1,0]),
    data=p_spec['ERA5_JJAS'],
    winds=u_era5,
    title='',
    letter='e',
    season='JJAS',
    year_range=(1981, 2014),
    levels=levels
)

plot_panel(
    ax=fig.add_subplot(gs[1,1]),
    data=p_spec['AMIP_JJAS'],
    winds=u_amip,
    title='',
    letter='f',
    season='JJAS',
    year_range=(1981, 2014),
    levels=levels
)

plot_panel(
    ax=fig.add_subplot(gs[1,2]),
    data=p_spec['ACE2_JJAS'],
    winds=u_ace2,
    title='',
    letter='g',
    season='JJAS',
    year_range=(1981, 2014),
    levels=levels
)

p,pos0 = plot_panel(
    ax=fig.add_subplot(gs[1,3]),
    data=p_spec['NGCM_JJAS'],
    winds=u_ngcm,
    title='',
    letter='h',
    season='JJAS',
    year_range=(1981, 2014),
    levels=levels,
)

cax = fig.add_axes([pos1.x1 + 0.02, (pos0.y1 + pos0.y0)/3, 0.02,(pos1.y1 + pos1.y0)*0.55-(pos0.y1 + pos0.y0)*0.3])
cbar = fig.colorbar(p, cax=cax, drawedges=True, orientation='vertical')
cbar.set_label(r'$\mathrm{u^{\prime} v^{\prime}\ [m^{2}\ s^{-2} \cdot \Delta c^{-1}}]$', fontsize=16)
cbar.ax.tick_params(labelsize=16)

plt.savefig('/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/plots/Figure_2-RH91-v2.png', dpi=300)
# %%
def plot_emfc_panel(ax, data, winds, title, letter, season='DJFM', ckey='c', latkey='lat', lonkey='lon', lat_range=(-85,85), year_range=None, c_range=(-10, 40), levels=None):
    ax.text(0.01, 1.05, letter, fontsize=16, fontweight='bold', transform=ax.transAxes)

    # Apply contour plot
    coslat = np.sqrt(np.cos(np.deg2rad(data['lat'])))

    K = compute_emfc_clean(1000*data)
    C = data['c'] #.values
    # dc = xr.DataArray(np.gradient(C), coords={'c': C}, dims=['c'])
    dc = np.gradient(C)[0]

    if year_range is not None:
        K = K.sel(year=slice(*year_range))

    # Only apply coslat weight once - it's already applied during data processing
    # Filter out very low phase speeds and take the mean over years
    K_plot = (K).mean('year').where(abs(K[ckey]) >= 0.05).sel({ckey: slice(*c_range)}).squeeze()
    
    #r = 1.0E06*K.polyfit(deg=1,dim='year').polyfit_coefficients.sel(degree=1)
    #tlevels = np.linspace(-abs(r.max()),abs(r.max())+0.1,16)
    #r.where(abs(r['c']) > 0.01).plot.contourf(cmap='RdBu_r',levels=tlevels)
    #p = K_plot.plot.contour(x=ckey, y=latkey, ax=ax, colors='k', linewidths=0.8, levels=levels)

    colors = [
        '#0038a8',  # dark blue
        '#268bd2',  # medium blue
        '#7eb6ff',  # light blue
        '#ffffff',  # white (center)
        '#ffeb7f',  # light yellow
        '#ffa500',  # orange
        '#d30000'   # red
    ]

    # Create the colormap
    chen_held_cmap = LinearSegmentedColormap.from_list('chen_held', colors, N=256)
    
    new_cmap = build_diverging_cmap('Blues', 'OrRd')
    new_levels = np.arange(-1.6, 1.61, 0.1) 

    # Register the colormap so it can be accessed by name
    #plt.register_cmap(cmap=chen_held_cmap)

    #levels = np.arange(-0.1, 0.11,0.02)
    levels = [-0.1,-0.08,-0.06,-0.04,-0.02,0.02,0.04,0.06,0.08,0.1]
    p = (86400*K_plot).sel(lat=slice(*lat_range)).plot.contourf(x=ckey, y=latkey, ax=ax, cmap=new_cmap,
                             extend='both',
                             levels=21,
                             add_colorbar=False,
                             )

    r = linregress(K.sel(year=slice(1981,2014)), K.sel(year=slice(1981,2014)).year,dim='year')

    c1 = (86400*33*r.slope.where(r.slope > 0)).where(abs(emfc_ngcm['c']) >= 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
        levels=[0.1, 0.2], 
        # levels = 3, 
        colors='tab:red', linewidths=1.0)
    c2 = (86400*33*r.slope.where(r.slope < 0)).where(abs(emfc_ngcm['c']) >= 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
        levels=[-0.2, -0.1], 
        # levels = 3, 
        colors='tab:blue', linewidths=1.0)

    # Overlay zonal wind
    if 'lat' not in winds.dims:
        winds = winds.rename({'latitude':'lat','longitude':'lon'})

    coslat = (np.cos(np.deg2rad(winds['lat'])))
    (get_winds(winds,season=season).mean(lonkey)/coslat).plot(y=latkey, ax=ax,c='k')

    pos = ax.get_position()
    panel_center = (pos.y1 + pos.y0) / 2
    
    # Use consistent positioning for all labels - horizontal offset and vertical center
    if letter in ['a', 'c', 'e', 'g']:
        ax.text(pos.x0-0.1, panel_center, title, 
                transform=fig.transFigure,  # Use figure coordinates for consistent positioning
                rotation=90, 
                va='center',  # Center vertically relative to panel
                ha='center',  # Center horizontally
                weight='bold', 
                fontsize=16)
    

    Kmax = K.mean('year').where(K.mean('year') == (K.mean('year').where(K['c'] >= 1).max()),drop=True)
    Kmin = K.mean('year').where(K.mean('year') == (K.mean('year').where(K['c'] >= 1).min()),drop=True)

    ax.axvline(0, linewidth=0.8, c='k')
    if letter == 'a':
        ax.set_title('DJFM', weight='bold', fontsize=16)
    elif letter == 'b':
        ax.set_title('JJAS', weight='bold', fontsize=16)
    else:
        ax.set_title('', weight='bold', fontsize=16)
    ax.set_xlabel('Phase speed (m/s)')
    if letter in ['a', 'c', 'e', 'g']:
        ax.set_ylabel('Latitude')
    else:
        ax.set_ylabel('')
    ax.set_xlim(c_range)
    ax.minorticks_on()
    ax.tick_params(axis='both', direction='in')
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_yticks([-80, -60, -40, -20, 0, 20, 40, 60, 80])
    ax.set_yticklabels(['80°S', '60°S', '40°S', '20°S', '0°', '20°N','40°N', '60°N', '80°N'])
    ax.set_ylim([-85,85])

    return p, pos 

# %%
fig  = plt.figure(figsize=(7.5,12))

gs = GridSpec(4,2,wspace=0.2,hspace=0.35,top=0.95,bottom=0.08,left=0.15,right=0.85)

levels = [-0.1,-0.08,-0.06,-0.04,-0.02,0.02,0.04,0.06,0.08,0.1]

plot_emfc_panel(
    ax=fig.add_subplot(gs[0,0]),
    data=p_spec['ERA5_DJFM'],
    winds=u_era5,
    title='ERA5',
    letter='a',
    season='DJFM',
    year_range=(1981, 2014),
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[1,0]),
    data=p_spec['AMIP_DJFM'],
    winds=u_amip,
    title='AMIP',
    letter='c',
    season='DJFM',
    year_range=(1981, 2013),
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[2,0,]),
    data=p_spec['ACE2_DJFM'],
    winds=u_ace2,
    title='ACE2',
    letter='e',
    season='DJFM',
    year_range=(1981, 2014),
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[3,0]),
    data=p_spec['NGCM_DJFM'],
    winds=u_ngcm,
    title='NGCM',
    letter='g',
    season='DJFM',
    year_range=(1981, 2014),
    levels=levels,
)

# --- JJAS
p, pos0 = plot_emfc_panel(
    ax=fig.add_subplot(gs[0,1]),
    data=p_spec['ERA5_JJAS'],
    winds=u_era5,
    title='',
    letter='b',
    season='JJAS',
    year_range=(1991, 2014),
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[1,1]),
    data=p_spec['AMIP_JJAS'],
    winds=u_amip,
    title='',
    letter='d',
    season='JJAS',
    year_range=(1981, 2014),
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[2,1]),
    data=p_spec['ACE2_JJAS'],
    winds=u_ace2,
    title='',
    letter='f',
    season='JJAS',
    year_range=(1981, 2014),
    levels=levels
)

p, pos1 = plot_emfc_panel(
    ax=fig.add_subplot(gs[3,1]),
    data=p_spec['NGCM_JJAS'],
    winds=u_ngcm,
    title='',
    letter='h',
    season='JJAS',
    year_range=(1981, 2014),
    levels=levels,
)

cax = fig.add_axes([pos1.x1 + 0.02, (pos1.y1 + pos1.y0)/2, 0.02, pos0.y0 - pos1.y0])
cbar = fig.colorbar(p, cax=cax, orientation='vertical')
cbar.set_label(r'$\mathrm{u^{\prime}v^{\prime}}$ (m/s$^2$)', fontsize=16)
cbar.ax.tick_params(labelsize=16)


plt.savefig('/scratch/midway2/itbaxter/NeuralGCM_Decadal_Simulations/plots/Figure_2-CH07-v2.png', dpi=300)
# %%

(86400/100*p_spec['ERA5_JJAS'].mean('year')).plot()
# %%
emfc = {}
for key in p_spec.keys():
    emfc[key] = compute_emfc_clean(p_spec[key])
emfc
# %%
emfc_trend = {}
for key in emfc.keys():
    emfc_trend[key] = linregress(emfc[key].sel(year=slice(1981,2013)), emfc[key].sel(year=slice(1981,2013)).year,dim='year')    
emfc_trend

# %%
def plot_emfc_panel(ax, data, r, winds, title, letter, season='DJFM', ckey='c', latkey='lat', lonkey='lon', lat_range=(-85,85), year_range=None, c_range=(-10, 40), levels=None):
    ax.text(0.01, 1.05, letter, fontsize=16, fontweight='bold', transform=ax.transAxes)

    # Apply contour plot
    coslat = np.sqrt(np.cos(np.deg2rad(data['lat'])))

    C = data['c'] #.values
    
    #r = 1.0E06*K.polyfit(deg=1,dim='year').polyfit_coefficients.sel(degree=1)
    #tlevels = np.linspace(-abs(r.max()),abs(r.max())+0.1,16)
    #r.where(abs(r['c']) > 0.01).plot.contourf(cmap='RdBu_r',levels=tlevels)
    #p = K_plot.plot.contour(x=ckey, y=latkey, ax=ax, colors='k', linewidths=0.8, levels=levels)

    colors = [
        '#0038a8',  # dark blue
        '#268bd2',  # medium blue
        '#7eb6ff',  # light blue
        '#ffffff',  # white (center)
        '#ffeb7f',  # light yellow
        '#ffa500',  # orange
        '#d30000'   # red
    ]

    colors = [
        '#543005',  # dark brown
        '#8c510a',  # medium brown
        '#bf812d',  # light brown
        '#f5f5f5',  # white (center)
        '#80cdc1',  # light blue-green
        '#35978f',  # medium blue-green
        '#01665e'   # dark blue-green
    ]

    # Create the colormap
    chen_held_cmap = LinearSegmentedColormap.from_list('chen_held', colors, N=256)
    
    # new_cmap = build_diverging_cmap('Blues', 'OrRd')
    new_cmap = chen_held_cmap #build_diverging_cmap('Blues', 'OrRd')
    new_levels = np.arange(-1.6, 1.61, 0.1) 

    # Register the colormap so it can be accessed by name
    #plt.register_cmap(cmap=chen_held_cmap)

    #levels = np.arange(-0.1, 0.11,0.02)
    levels = [-0.1,-0.08,-0.06,-0.04,-0.02,0.02,0.04,0.06,0.08,0.1]
    # Convert m/s^2 to m/s/day by multiplying by 86400
    p = (86400*data.mean('year')).sel(lat=slice(*lat_range)).where(abs(data['c']) >= 1).plot.contourf(x=ckey, y=latkey, ax=ax, cmap=new_cmap,
                             extend='both',
                             levels=levels,
                             add_labels=False,
                             add_colorbar=False,
                             )

    # Trend in m/s/day per year, multiplied by number of years for total change
    c1 = (86400*33*r.slope.where(r.slope > 0)).where(abs(emfc_ngcm['c']) > 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
        levels=[0.01,0.02, 0.03], 
        # levels = 3, 
        add_labels=False,
        colors='tab:red', linewidths=1.0)
    c2 = (86400*33*r.slope.where(r.slope < 0)).where(abs(emfc_ngcm['c']) > 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
        levels=[-0.03, -0.02, -0.01], 
        # levels = 3, 
        add_labels=False,
        colors='tab:blue', linewidths=1.0)

    # Overlay zonal wind
    if 'lat' not in winds.dims:
        winds = winds.rename({'latitude':'lat','longitude':'lon'})

    coslat = (np.cos(np.deg2rad(winds['lat'])))
    (get_winds(winds.sel(time=slice('1981-01-01','2013-12-31')),season=season).mean(lonkey)/coslat).plot(y=latkey, ax=ax,c='k')

    pos = ax.get_position()
    panel_center = (pos.y1 + pos.y0) / 2
    
    # Use consistent positioning for all labels - horizontal offset and vertical center
    if letter in ['a', 'c', 'e', 'g']:
        ax.text(pos.x0-0.1, panel_center, title, 
                transform=fig.transFigure,  # Use figure coordinates for consistent positioning
                rotation=90, 
                va='center',  # Center vertically relative to panel
                ha='center',  # Center horizontally
                weight='bold', 
                fontsize=16)

    ax.axvline(0, linewidth=0.8, c='k')
    if letter == 'a':
        ax.set_title('DJFM', weight='bold', fontsize=16)
    elif letter == 'b':
        ax.set_title('JJAS', weight='bold', fontsize=16)
    else:
        ax.set_title('', weight='bold', fontsize=16)
    ax.set_xlabel('Phase speed (m/s)')
    if letter in ['a', 'c', 'e', 'g']:
        ax.set_ylabel('Latitude')
    else:
        ax.set_ylabel('')
    ax.set_xlim(c_range)
    ax.minorticks_on()
    ax.tick_params(axis='both', direction='in')
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_yticks([-80, -60, -40, -20]) #  0, 20, 40, 60, 80
    ax.set_yticklabels(['80°S', '60°S', '40°S', '20°S']) # , '0°', '20°N','40°N', '60°N', '80°N'
    ax.set_ylim([lat_range[0],lat_range[1]])

    return p, pos 

# %%
fig  = plt.figure(figsize=(10,15))

gs = GridSpec(4,2,wspace=0.2,hspace=0.35,top=0.95,bottom=0.08,left=0.15,right=0.85)

levels = [-0.1,-0.08,-0.06,-0.04,-0.02,0.02,0.04,0.06,0.08,0.1]
lat_range = (-85,-5)  # Southern Hemisphere

plot_emfc_panel(
    ax=fig.add_subplot(gs[0,0]),
    data=emfc['ERA5_DJFM'],
    r=emfc_trend['ERA5_DJFM'],
    winds=u_era5,
    title='ERA5',
    letter='a',
    season='DJFM',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[1,0]),
    data=emfc['AMIP_DJFM'],
    r=emfc_trend['AMIP_DJFM'],
    winds=u_amip,
    title='AMIP',
    letter='c',
    season='DJFM',
    year_range=(1981, 2013),
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[2,0,]),
    data=emfc['ACE2_DJFM'],
    r=emfc_trend['ACE2_DJFM'],
    winds=u_ace2,
    title='ACE2',
    letter='e',
    season='DJFM',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[3,0]),
    data=emfc['NGCM_DJFM'],
    r=emfc_trend['NGCM_DJFM'],
    winds=u_ngcm,
    title='NGCM',
    letter='g',
    season='DJFM',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels,
)

# --- JJAS
p, pos0 = plot_emfc_panel(
    ax=fig.add_subplot(gs[0,1]),
    data=emfc['ERA5_JJAS'],
    r=emfc_trend['ERA5_JJAS'],
    winds=u_era5,
    title='',
    letter='b',
    season='JJAS',
    year_range=(1991, 2014),
    lat_range=lat_range,
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[1,1]),
    data=emfc['AMIP_JJAS'],
    r=emfc_trend['AMIP_JJAS'],
    winds=u_amip,
    title='',
    letter='d',
    season='JJAS',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[2,1]),
    data=emfc['ACE2_JJAS'],
    r=emfc_trend['ACE2_JJAS'],
    winds=u_ace2,
    title='',
    letter='f',
    season='JJAS',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels
)

p, pos1 = plot_emfc_panel(
    ax=fig.add_subplot(gs[3,1]),
    data=emfc['NGCM_JJAS'],
    r=emfc_trend['NGCM_JJAS'],
    winds=u_ngcm,
    title='',
    letter='h',
    season='JJAS',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels,
)

cax = fig.add_axes([pos1.x1 + 0.02, (pos1.y1 + pos1.y0)/2, 0.02, pos0.y0 - pos1.y0])
cbar = fig.colorbar(p, cax=cax, orientation='vertical')
cbar.set_label(r'Eddy momentum flux convergence (m/s/day)', fontsize=16)
cbar.ax.tick_params(labelsize=16)


plt.savefig('/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/process_AI/Figure_2-CH07-v2_SH.pdf', dpi=300)
# %%
# %%
def plot_emfc_panel(ax, data, r, winds, title, letter, season='DJFM', ckey='c', latkey='lat', lonkey='lon', lat_range=(-85,85), year_range=None, c_range=(-10, 40), levels=None):
    ax.text(0.01, 1.05, letter, fontsize=16, fontweight='bold', transform=ax.transAxes)

    # Apply contour plot
    coslat = np.sqrt(np.cos(np.deg2rad(data['lat'])))

    C = data['c'] #.values
    
    #r = 1.0E06*K.polyfit(deg=1,dim='year').polyfit_coefficients.sel(degree=1)
    #tlevels = np.linspace(-abs(r.max()),abs(r.max())+0.1,16)
    #r.where(abs(r['c']) > 0.01).plot.contourf(cmap='RdBu_r',levels=tlevels)
    #p = K_plot.plot.contour(x=ckey, y=latkey, ax=ax, colors='k', linewidths=0.8, levels=levels)

    colors = [
        '#0038a8',  # dark blue
        '#268bd2',  # medium blue
        '#7eb6ff',  # light blue
        '#ffffff',  # white (center)
        '#ffeb7f',  # light yellow
        '#ffa500',  # orange
        '#d30000'   # red
    ]

    # colors = [
    #     '#543005',  # dark brown
    #     '#8c510a',  # medium brown
    #     '#bf812d',  # light brown
    #     '#f5f5f5',  # white (center)
    #     '#80cdc1',  # light blue-green
    #     '#35978f',  # medium blue-green
    #     '#01665e'   # dark blue-green
    # ]

    # Create the colormap
    chen_held_cmap = LinearSegmentedColormap.from_list('chen_held', colors, N=256)
    
    new_cmap = build_diverging_cmap('Blues', 'OrRd')
    new_levels = np.arange(-1.6, 1.61, 0.1) 

    # Register the colormap so it can be accessed by name
    #plt.register_cmap(cmap=chen_held_cmap)

    #levels = np.arange(-0.1, 0.11,0.02)
    if levels is None:
        levels = [-0.1,-0.08,-0.06,-0.04,-0.02,0.02,0.04,0.06,0.08,0.1] 

    # Convert m/s^2 to m/s/day
    p = (1.0E06*86400*data.mean('year')/coslat).sel(lat=slice(*lat_range)).where(abs(data['c']) >= 1).plot.contourf(x=ckey, y=latkey, ax=ax, cmap=new_cmap,
                             extend='neither',
                             levels=levels,
                             add_labels=False,
                             add_colorbar=False,
                             )

    # Trend in m/s/day per year, multiplied by number of years for total change
    c1 = (1.0E06*86400*34*r.slope.where(r.slope > 0)/coslat).where(abs(emfc_ngcm['c']) > 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
        levels=np.arange(0.005,0.03,0.005), 
        # levels = 3, 
        add_labels=False,
        colors='tab:red', linewidths=1.5)
    c2 = (1.0E06*86400*34*r.slope.where(r.slope < 0)/coslat).where(abs(emfc_ngcm['c']) > 1).sel(lat=slice(*lat_range)).plot.contour(x='c', y='lat', 
        levels=np.arange(-0.03,-0.005,0.005), 
        # levels = 3, 
        add_labels=False,
        colors='tab:blue', linewidths=1.5)

    ax.clabel(c1, fmt='%0.3f', colors='tab:red', fontsize=10)
    ax.clabel(c2, fmt='%0.3f', colors='tab:blue', fontsize=10)

    # Overlay zonal wind
    if 'lat' not in winds.dims:
        winds = winds.rename({'latitude':'lat','longitude':'lon'})

    coslat = (np.cos(np.deg2rad(winds['lat'])))
    (get_winds(winds.sel(time=slice('1981-01-01','2013-12-31')),season=season).mean(lonkey)/coslat).plot(y=latkey, ax=ax,c='k')

    pos = ax.get_position()
    panel_center = (pos.y1 + pos.y0) / 2
    
    # Use consistent positioning for all labels - horizontal offset and vertical center
    dset_name = {'a':'ERA5', 'b':'AMIP', 'c':'ACE2', 'd':'NGCM'}
    if letter in ['a', 'b', 'c', 'd']:
        # ax.text(pos.x0-0.1, panel_center, title, 
        #         transform=fig.transFigure,  # Use figure coordinates for consistent positioning
        #         rotation=90, 
        #         va='center',  # Center vertically relative to panel
        #         ha='center',  # Center horizontally
        #         weight='bold', 
        #         fontsize=16)
        ax.set_title(dset_name[letter], weight='bold', fontsize=16)

    ax.axvline(0, linewidth=0.8, c='k')
    ax.set_xlabel('Phase speed (m/s)')
    if letter in ['a', 'c', 'e', 'g']:
        ax.set_ylabel('Latitude')
    else:
        ax.set_ylabel('')
    ax.set_xlim(c_range)
    ax.minorticks_on()
    ax.tick_params(axis='both', direction='out', which='major', length=7, width=1.2)
    ax.tick_params(axis='both', direction='out', which='minor', length=4, width=0.8)
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_yticks([-80, -60, -40, -20]) #  0, 20, 40, 60, 80
    ax.set_yticklabels(['80°S', '60°S', '40°S', '20°S']) # , '0°', '20°N','40°N', '60°N', '80°N'
    ax.set_ylim([lat_range[0],lat_range[1]])

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)


    return p, pos 

# %%
fig  = plt.figure(figsize=(10,10))

gs = GridSpec(2,2,wspace=0.35,hspace=0.35,top=0.95,bottom=0.08,left=0.15,right=0.85)

levels = [-0.1, -0.08, -0.06, -0.04, -0.02, 0.02, 0.04, 0.06, 0.08, 0.1] 
lat_range = (-85,-5)  # Southern Hemisphere

plot_emfc_panel(
    ax=fig.add_subplot(gs[0,0]),
    data=emfc['ERA5_DJFM'],
    r=emfc_trend['ERA5_DJFM'],
    winds=u_era5,
    title='ERA5',
    letter='a',
    season='DJFM',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels
)

p, pos0 = plot_emfc_panel(
    ax=fig.add_subplot(gs[0,1]),
    data=emfc['AMIP_DJFM'],
    r=emfc_trend['AMIP_DJFM'],
    winds=u_amip,
    title='AMIP',
    letter='b',
    season='DJFM',
    year_range=(1981, 2013),
    lat_range=lat_range,
    levels=levels
)

plot_emfc_panel(
    ax=fig.add_subplot(gs[1,0,]),
    data=emfc['ACE2_DJFM'],
    r=emfc_trend['ACE2_DJFM'],
    winds=u_ace2,
    title='ACE2',
    letter='c',
    season='DJFM',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels
)

p, pos1 = plot_emfc_panel(
    ax=fig.add_subplot(gs[1,1]),
    data=emfc['NGCM_DJFM'],
    r=emfc_trend['NGCM_DJFM'],
    winds=u_ngcm,
    title='NGCM',
    letter='d',
    season='DJFM',
    year_range=(1981, 2014),
    lat_range=lat_range,
    levels=levels,
)

cax = fig.add_axes([pos1.x1 + 0.02, (pos1.y1 + pos1.y0)/2, 0.02, pos0.y0 - pos1.y0])
cbar = fig.colorbar(p, cax=cax, orientation='vertical')
cbar.set_label(r'Eddy momentum flux convergence (m/s/day)', fontsize=16)
cbar.ax.tick_params(labelsize=16)


plt.savefig('/project/tas1/itbaxter/aimip/benchmarking_ai_circulation_trends/scripts/process_AI/CH07-v2_DJFM_SH-per34yr.pdf', dpi=300)
# %%
(1.0E06*86400*emfc['ERA5_DJFM']).mean('year').sel(lat=slice(-85,-5)).plot()
# %%
