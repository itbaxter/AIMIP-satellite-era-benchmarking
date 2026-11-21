#!/usr/bin/env python
"""
Shared helpers for the waf_* diagnostics of the JJA 250 hPa wave-activity deficit (2026-10-11).

Contents
    Global 2-deg analysis grid  LATG = -88..88 step 2 (89 rows, no poles), LONG = 0..358 step 2. The rows
                                20..80N coincide with plot_va_jja_pattern_corr.GLAT, so the v trend on this
                                grid reproduces the Fig. 5c inputs exactly (same linear interpolation).
    Spherical operators         centred finite differences (periodic in longitude, np.gradient in latitude),
                                divergence, relative vorticity, Poisson inversion (FFT in longitude, dense
                                solve per zonal wavenumber in latitude, flux form with cos(lat) at half rows,
                                zero flux through the faces at +/-89), divergent wind, Rossby wave source
                                S = -zeta_a D - v_chi . grad(zeta_a) (Sardeshmukh and Hoskins 1988).
    Stationary wavenumber       Ks = a sqrt(beta_M / U_M) in the Mercator form of Hoskins and Ambrizzi (1993).
    Fig. 5c flux                fig5c_flux(map on GLAT/GLON) = plot_va_jja_wavetrain_summary.waf_terms(map)[0].
    Member registry             ua/va file paths for every ensemble key, derived from
                                compute_wavetrain_w_series.members_for (va) with a checked ua substitution.

validate() checks the Poisson solver against a spherical harmonic and the Helmholtz reconstruction of a
real ERA5 JJA wind field; run `python waf_common.py --validate`.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "common"))
import paths  # noqa: E402
import os
import sys

import numpy as np

HERE = paths.CTB_DIR
sys.path.insert(0, HERE)

A = 6.371e6
OMEGA = 7.292e-5
LATG = np.arange(-88.0, 88.1, 2.0)
LONG = np.arange(0.0, 360.0, 2.0)
PHI = np.radians(LATG)[:, None]
COS = np.cos(PHI)
DLAM = np.radians(2.0)
DPHI = np.radians(2.0)
FCOR = 2 * OMEGA * np.sin(PHI)
OUT = os.path.join(HERE, "data", "waf_diagnostics")
FIG = os.path.join(HERE, "data", "figures", "candidates")
CACHE = os.path.join(OUT, "cache_uv250")


# ── finite differences ─────────────────────────────────────────────────────────────────────────
def ddlam(f):
    return (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1)) / (2 * DLAM)


def ddphi(f):
    return np.gradient(f, DPHI, axis=-2)


def divergence(u, v):
    return (ddlam(u) + ddphi(v * COS)) / (A * COS)


def vorticity(u, v):
    return (ddlam(v) - ddphi(u * COS)) / (A * COS)


# ── Poisson inversion ──────────────────────────────────────────────────────────────────────────
_PINV = {}


def _poisson_matrices():
    if _PINV:
        return _PINV["M"]
    n = LATG.size
    phi = np.radians(LATG)
    ch = np.cos(phi + DPHI / 2)                       # face j+1/2
    cl = np.cos(phi - DPHI / 2)                       # face j-1/2
    ch[-1] = 0.0                                      # zero flux through the outer faces
    cl[0] = 0.0
    c = np.cos(phi)
    base = np.zeros((n, n))
    for j in range(n):
        base[j, j] = -(ch[j] + cl[j]) / (A ** 2 * c[j] * DPHI ** 2)
        if j + 1 < n:
            base[j, j + 1] = ch[j] / (A ** 2 * c[j] * DPHI ** 2)
        if j > 0:
            base[j, j - 1] = cl[j] / (A ** 2 * c[j] * DPHI ** 2)
    M = []
    for m in range(LONG.size // 2 + 1):
        Lm = base - np.diag(m ** 2 / (A ** 2 * c ** 2))
        if m == 0:
            M.append(np.linalg.pinv(Lm))              # null space = constant; pinv returns the zero-mean solution
        else:
            M.append(np.linalg.inv(Lm))
    _PINV["M"] = M
    return M


def inv_laplacian(rhs):
    """Solve lap(x) = rhs on the global grid; rhs (..., lat, lon). Constant of integration arbitrary."""
    M = _poisson_matrices()
    R = np.fft.rfft(rhs, axis=-1)
    X = np.empty_like(R)
    for m in range(R.shape[-1]):
        X[..., m] = np.einsum("ij,...j->...i", M[m], R[..., m])
    return np.fft.irfft(X, n=rhs.shape[-1], axis=-1)


def divergent_wind(u, v):
    D = divergence(u, v)
    chi = inv_laplacian(D)
    return ddlam(chi) / (A * COS), ddphi(chi) / A, D


def rossby_wave_source(u, v):
    """Return (S1, S2): S1 = -zeta_a D (stretching), S2 = -v_chi . grad(zeta_a) (advection), s^-2."""
    uc, vc, D = divergent_wind(u, v)
    za = vorticity(u, v) + FCOR
    s1 = -za * D
    s2 = -(uc * ddlam(za) / (A * COS) + vc * ddphi(za) / A)
    return s1, s2


# ── stationary wavenumber (Mercator, Hoskins and Ambrizzi 1993) ──────────────────────────────────
def ks_profile(U, lat_deg, umin=5.0):
    """U(lat) zonal (or sector) mean zonal wind; returns (Ks, beta_M) with Ks NaN where U<umin or beta_M<=0
    (beta_M<=0 returned separately so the reflecting/evanescent regions can be shown)."""
    phi = np.radians(lat_deg)
    c = np.cos(phi)
    um = U / c
    # d/dy = (cos(phi)/a) d/dphi on the Mercator coordinate
    ddy = lambda f: (c / A) * np.gradient(f, phi)
    beta_m = 2 * OMEGA * c ** 2 / A - ddy(ddy(c ** 2 * um) / c ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        ks = A * np.sqrt(beta_m / um)
    ks = np.where((U >= umin) & (beta_m > 0), ks, np.nan)
    return ks, beta_m


# ── Fig. 5c flux ─────────────────────────────────────────────────────────────────────────────
def fig5c_flux(m_glat):
    """m_glat: map on plot_va_jja_pattern_corr GLAT (20..80) x GLON. Returns the Fig. 5c value (m2 s-2)."""
    import plot_va_jja_wavetrain_summary as ws
    return ws.waf_terms(m_glat)[0]


def to_glat(m_global):
    """Cut a LATG x LONG map to the GLAT rows (20..80N)."""
    import plot_va_jja_pattern_corr as v
    j = np.searchsorted(LATG, v.GLAT)
    assert np.allclose(LATG[j], v.GLAT)
    return m_global[..., j, :]


def flux_vstar2_map(m_global, lat=(40.0, 65.0), p_over_p0=0.25):
    """(p/p0) cos(lat) v*^2 on LATG x LONG rows within lat (for maps/profiles); v* = deviation from zonal mean."""
    sl = (LATG >= lat[0]) & (LATG <= lat[1])
    x = m_global[..., sl, :]
    vs = x - np.nanmean(x, axis=-1, keepdims=True)
    return p_over_p0 * np.cos(np.radians(LATG[sl]))[:, None] * vs ** 2


def sector_mask(lon0, lon1):
    """Longitude mask on LONG for a sector given in -180..180 or 0..360 degrees (wraps)."""
    l0, l1 = lon0 % 360, lon1 % 360
    if l0 <= l1:
        return (LONG >= l0) & (LONG <= l1)
    return (LONG >= l0) | (LONG <= l1)


def box_mean(field, lat0, lat1, lon0, lon1):
    """cos(lat)-weighted mean of field (..., LATG, LONG) over a box."""
    sl = (LATG >= lat0) & (LATG <= lat1)
    so = sector_mask(lon0, lon1)
    x = field[..., sl, :][..., so]
    w = np.broadcast_to(np.cos(np.radians(LATG[sl]))[:, None], x.shape[-2:])
    return np.nansum(x * w, axis=(-2, -1)) / np.sum(w * np.isfinite(x), axis=(-2, -1))


def slope(y, years, axis=0):
    """OLS slope per year along axis (NaN-free input assumed)."""
    t = years - years.mean()
    t = t.reshape([-1 if i == axis else 1 for i in range(np.ndim(y))])
    ym = np.mean(y, axis=axis, keepdims=True)
    return np.sum(t * (y - ym), axis=axis) / np.sum(t ** 2)


# ── member registry ──────────────────────────────────────────────────────────────────────────
def members(key, var):
    """List of (label, path, member_selector) for var in ('va', 'ua'), following the va registry."""
    import compute_wavetrain_w_series as cw
    out = []
    for lab, p, sel in cw.members_for(key):
        if var == "va":
            out.append((lab, p, sel))
            continue
        d, b = os.path.split(p)
        if key == "NGCM":
            q = os.path.join(d.replace("v_component_of_wind", "u_component_of_wind"),
                             b.replace("v_component_of_wind", "u_component_of_wind"))
        elif key in ("ACE2_37", "ACE2_FIXED"):
            q = os.path.join(d[:-2] + "ua", b.replace(".va_mon.", ".ua_mon."))
            if not os.path.exists(q):   # ACE2_FIXED ua files are named ace2-era5.<IC>.ua_mon.plevs.nc (checked 2026-10-11)
                import glob as _g
                cand = _g.glob(os.path.join(d[:-2] + "ua", f"*.{lab}.ua_mon.plevs.nc"))
                q = cand[0] if len(cand) == 1 else q
        elif key == "ERA5":
            q = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/ua/ERA5_u_component_of_wind_mon_full_plev8_1940-2024.nc")
        else:
            q = os.path.join(d.replace("/va", "/ua"), b.replace("va_", "ua_", 1))
        if not os.path.exists(q):
            raise FileNotFoundError(f"{key} {lab}: no ua file {q}")
        out.append((lab, q, sel))
    return out


# ── validation ───────────────────────────────────────────────────────────────────────────────
def validate():
    from scipy.special import lpmv
    lam = np.radians(LONG)[None, :]
    mu = np.sin(PHI)
    ok = True
    for l, m in ((3, 2), (6, 4), (10, 5), (5, 0)):
        chi = lpmv(m, l, mu) * np.cos(m * lam)
        chi = chi / np.abs(chi).max()
        rhs = -l * (l + 1) / A ** 2 * chi
        x = inv_laplacian(rhs)
        mid = np.abs(LATG) <= 70
        d = (x - x.mean()) - (chi - chi.mean())
        rel = np.abs(d[mid]).max() / np.abs(chi[mid]).max()
        print(f"  Y_{l}^{m}: max rel error of inverse Laplacian within 70S-70N {rel:.2e}")
        ok &= rel < 2e-2
    # Helmholtz reconstruction of a real ERA5 JJA 250 hPa wind field
    import xarray as xr
    pu = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/ua/ERA5_u_component_of_wind_mon_full_plev8_1940-2024.nc")
    pv = os.path.join(paths.AIMIP_RAW_DIR, "ERA5/va/ERA5_v_component_of_wind_mon_full_plev8_1940-2024.nc")
    flds = []
    for p, n in ((pu, "U"), (pv, "V")):
        ds = xr.open_dataset(p)
        da = ds[n].sel(plev=25000, method="nearest").sel(time="2000-07").isel(time=0)
        da = da.sortby("lat").interp(lat=LATG, lon=LONG)
        flds.append(da.values.astype(float))
    u, v = flds
    uc, vc, D = divergent_wind(u, v)
    zeta = vorticity(u, v)
    psi = inv_laplacian(zeta)
    ur, vr = -ddphi(psi) / A, ddlam(psi) / (A * COS)
    mid = np.abs(LATG) <= 70
    for name, full, rec in (("u", u, ur + uc), ("v", v, vr + vc)):
        err = np.sqrt(np.mean((full - rec)[mid] ** 2)) / np.sqrt(np.mean(full[mid] ** 2))
        print(f"  ERA5 2000-07 250 hPa: rms({name} - (rot + div)) / rms({name}) within 70S-70N = {err:.3f}")
        ok &= err < 0.1
    dd = divergence(uc, vc)
    err = np.sqrt(np.mean((dd - D)[mid] ** 2)) / np.sqrt(np.mean(D[mid] ** 2))
    print(f"  div(v_chi) vs D rel rms within 70S-70N = {err:.3f}; |v_chi| rms {np.sqrt(np.mean(uc[mid]**2+vc[mid]**2)):.2f} m/s")
    s1, s2 = rossby_wave_source(u, v)
    print(f"  RWS rms 30-60N: S1 {np.sqrt(np.mean(s1[(LATG>=30)&(LATG<=60)]**2)):.2e}, S2 {np.sqrt(np.mean(s2[(LATG>=30)&(LATG<=60)]**2)):.2e} s^-2")
    print("validation", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if "--validate" in sys.argv:
        validate()
