"""Physics & numerical verification tests for ``feat/camb-mnu-cosmology``.

Oracles: (1) ``dln_tophat_window_dlnx`` identities, Taylor/asymptotics, NaN isolation &
1st/2nd/3rd-order AD + splice; (2) ``sigma_R_and_dln_sigma_dlnM`` FD, guards, analytic
power-law slope & ``scipy.integrate.quad``; (3) Tinker+2008 Table 2 knots, SciPy natural
spline, C^2 continuity, 3D grad/Hessian, boundaries/clamping, tiny/huge AD & NaN isolation,
Phase-2 HMF grads; (4) little-``h`` invariance; (5) CAMB Planck18 background, ``P_cb/P_mm``
limits, 2D ``dlnpk_dlnk``, massless parity, Castorina+14 shifts, custom ``b_h`` AD,
neutrino hierarchy overrides & ``w0waCDM`` PPF phantom crossing.
"""

from __future__ import annotations

import math
import warnings

from astropy import units as u
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM, Planck18
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import quad as scipy_quad
from scipy.interpolate import CubicSpline

from galCIB.cosmology import Cosmology
from galCIB.cosmology.cosmology import _extract_params_from_astropy
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import (
    compute_halo_structure, diemer_kravtsov_concentration, dln_tophat_window_dlnx,
    lagrangian_radius, peak_height_nu, r_delta, sigma_R, sigma_R_and_dln_sigma_dlnM,
    tinker08_hmf, tinker08_multiplicity, tophat_window,
)
from galCIB.halo.structure import _eval_tinker08_spline
from galCIB.numerics import enable_x64
from galCIB.physics.galaxy import ZHENG05_HOD_SPEC, effective_galaxy_bias, evaluate_hod, galaxy_summary

enable_x64()

# Tinker et al. (2008, ApJ 688, 709) Table 2: Delta_m -> (A0, a0, b0, c0)
_TINKER08_REF_TABLE2: dict[float, tuple[float, float, float, float]] = {
    200.0: (0.186, 1.47, 2.57, 1.19), 300.0: (0.200, 1.52, 2.25, 1.27), 400.0: (0.212, 1.56, 2.05, 1.34),
    600.0: (0.218, 1.61, 1.87, 1.45), 800.0: (0.248, 1.87, 1.59, 1.58), 1200.0: (0.255, 2.13, 1.51, 1.80),
    1600.0: (0.260, 2.30, 1.46, 1.97), 2400.0: (0.260, 2.53, 1.44, 2.24), 3200.0: (0.260, 2.66, 1.41, 2.44),
}


def _ref_tinker08_f_exact(sigma, z, delta_m, A0, a0, b0, c0):
    alpha = 10.0 ** (-((0.75 / math.log10(delta_m / 75.0)) ** 1.2))
    opz = 1.0 + z
    return (A0 * opz**-0.14) * ((sigma / (b0 * opz**-alpha)) ** (-(a0 * opz**-0.06)) + 1.0) * np.exp(-c0 / (sigma * sigma))


def _make_power_law_grid(n_slope: float, amplitude: float = 1.0e4, *, k_min: float = 1.0e-5, k_max: float = 2.0e3, nk: int = 6001) -> tuple[CosmologyGrid, np.ndarray]:
    ks, zs, rho0, radii = np.geomspace(k_min, k_max, nk), np.array([0.1, 0.5, 1.0]), 3.5e10, np.array([0.5, 1.0, 2.0])
    Mh = (4.0 * math.pi / 3.0) * rho0 * radii**3
    pk = amplitude * ks[:, None] ** n_slope * np.array([1.0, 0.75, 0.55])[None, :] ** 2
    grid = CosmologyGrid.from_arrays(
        z=zs, k=ks, Mh=Mh, chi=np.array([400.0, 1900.0, 3400.0]), Hz=np.array([71.0, 88.0, 120.0]),
        H0=67.66, Om0=0.31, Ode0=0.69, Ob_z=np.array([0.05, 0.08, 0.12]), Om_z=np.array([0.35, 0.55, 0.75]),
        rho_crit=np.array([1.4e11, 2.2e11, 4.0e11]), mean_density0=rho0, pk_grid=pk, pk_cb_grid=pk,
        dlnpk_dlnk=np.full_like(pk, n_slope), hmf_grid=np.ones((Mh.size, zs.size)), use_little_h=False,
    )
    return grid, radii


def _central_fd_vec(fn, theta: jax.Array, eps: float = 1.0e-6) -> np.ndarray:
    return np.array([(float(fn(theta + (e := jnp.zeros_like(theta).at[i].set(eps)))) - float(fn(theta - e))) / (2.0 * eps) for i in range(theta.size)], dtype=np.float64)


# Module-level JIT-compiled AD helpers (compiled once per session)
_dln_w_scalar = jax.jit(lambda x: dln_tophat_window_dlnx(x))
_dln_w_d1 = jax.jit(jax.grad(lambda x: dln_tophat_window_dlnx(x)))
_dln_w_d2 = jax.jit(jax.grad(jax.grad(lambda x: dln_tophat_window_dlnx(x))))
_dln_w_d3 = jax.jit(jax.grad(jax.grad(jax.grad(lambda x: dln_tophat_window_dlnx(x)))))
_w_d1 = jax.jit(jax.grad(lambda x: tophat_window(x)))
_t08_sig = lambda s: tinker08_multiplicity(s, jnp.float64(0.5), delta_h=200.0, delta_wrt="mean", _warn_interp=False)  # noqa: E731
_t08_sig_d1 = jax.jit(jax.grad(_t08_sig))
_t08_sig_vmap_d1 = jax.jit(jax.vmap(jax.grad(_t08_sig)))
_t08_sig_vmap_d2 = jax.jit(jax.vmap(jax.grad(jax.grad(_t08_sig))))
_t08_sig_vmap_d3 = jax.jit(jax.vmap(jax.grad(jax.grad(jax.grad(_t08_sig)))))
_t08_om = lambda om: tinker08_multiplicity(jnp.float64(1.1), jnp.float64(0.8), delta_h=200.0, delta_wrt="crit", Om_z=om, _warn_interp=False)  # noqa: E731
_t08_om_fn, _t08_om_d1, _t08_om_d2 = jax.jit(_t08_om), jax.jit(jax.grad(_t08_om)), jax.jit(jax.grad(jax.grad(_t08_om)))
_t08_vec = lambda t: tinker08_multiplicity(t[0], t[1], delta_h=200.0, delta_wrt="crit", Om_z=t[2], _warn_interp=False)  # noqa: E731
_t08_vec_fn, _t08_vec_d1, _t08_vec_hess = jax.jit(_t08_vec), jax.jit(jax.grad(_t08_vec)), jax.jit(jax.hessian(_t08_vec))
_t08_crit_all = lambda s, zv, omv: tinker08_multiplicity(s, zv, delta_h=200.0, delta_wrt="crit", Om_z=omv, _warn_interp=False)  # noqa: E731
_t08_crit_all_vg = jax.jit(jax.value_and_grad(_t08_crit_all, argnums=(0, 1, 2)))


@pytest.fixture(scope="module")
def camb_c30(camb_cosmo_mnu: Cosmology) -> tuple[Cosmology, np.ndarray]:
    """High-mnu (0.30 eV) cosmology on matching z endpoints to session Planck18."""
    z_idx = np.array([0, 5, 10, 15, 20], dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c30 = Cosmology(np.asarray(camb_cosmo_mnu.z)[z_idx], np.geomspace(1e-4, 10.0, 61), np.geomspace(1e10, 1e15, 51), astropy_cosmo=Planck18, mnu=0.30, camb_kmax=12.0)
    return c30, z_idx


# 1. dln_tophat_window_dlnx & sigma_R_and_dln_sigma_dlnM
def test_dln_tophat_identities_asymptotics_and_nan():
    """Exact identities, Taylor limit, even symmetry, splice, asymptotics & NaN isolation."""
    xs = np.array([0.0, 1e-8, 1e-4, 1e-2, 0.1, 0.5, 1.0 - 1e-12, 1.0, 1.0 + 1e-12, 2.0, 10.0, 100.0, 1e3, 1e4])
    vals, hi, xt = np.asarray(dln_tophat_window_dlnx(xs)), xs >= 0.1, 1.0e-4
    npt.assert_allclose(vals, [float(x * _w_d1(jnp.float64(x))) for x in xs], rtol=1e-13, atol=1e-14)
    npt.assert_allclose(vals[hi], 3.0 * (np.sin(xs[hi]) / xs[hi] - np.asarray(tophat_window(xs[hi]))), rtol=1e-13, atol=1e-14)
    npt.assert_allclose(float(dln_tophat_window_dlnx(xt)), -(xt**2) / 5.0 + xt**4 / 70.0, rtol=1e-14, atol=0.0)
    assert float(dln_tophat_window_dlnx(0.0)) == 0.0
    npt.assert_allclose(np.asarray(dln_tophat_window_dlnx(-xs)), vals, rtol=1e-15, atol=1e-15)
    v_at = float(dln_tophat_window_dlnx(1.0))
    for x_s in (1.0 - 1e-12, 1.0 + 1e-12):
        npt.assert_allclose(float(dln_tophat_window_dlnx(x_s)), v_at, rtol=1e-11, atol=1e-11)
    huge = np.array([1e150, -1e150, 1e200, 1e300, np.inf, -np.inf])
    npt.assert_array_equal(np.asarray(dln_tophat_window_dlnx(huge)), 0.0)
    for xh in huge:
        xj = jnp.float64(xh)
        assert float(_dln_w_d1(xj)) == 0.0 and float(_dln_w_d2(xj)) == 0.0 and float(_dln_w_d3(xj)) == 0.0
    out = np.asarray(dln_tophat_window_dlnx(jnp.array([0.5, jnp.nan, 2.0, jnp.inf, 1e160])))
    assert np.isnan(out[1]) and np.all(np.isfinite(out[[0, 2, 3, 4]])) and out[3] == 0.0 and out[4] == 0.0
    npt.assert_allclose(out[0], float(dln_tophat_window_dlnx(0.5)), rtol=1e-15)
    assert np.all(np.isfinite(np.asarray(jax.grad(lambda a: jnp.sum(jnp.where(jnp.isfinite(a), dln_tophat_window_dlnx(a), 0.0)))(jnp.array([0.5, 2.0, 1e160, jnp.inf])))))


def test_dln_tophat_higher_order_ad_and_splice():
    """1st/2nd/3rd-order AD vs Taylor at x=0, central FD & |x|=1 splice continuity."""
    x0, h1, h2, h3, eps = jnp.float64(0.0), 1e-6, 1e-4, 1e-3, 1e-12
    npt.assert_allclose([float(_dln_w_d1(x0)), float(_dln_w_d2(x0)), float(_dln_w_d3(x0))], [0.0, -0.4, 0.0], rtol=1e-14, atol=1e-15)
    f = lambda t: float(_dln_w_scalar(jnp.float64(t)))  # noqa: E731
    for x in (0.25, 0.75, 1.5, 4.0, 20.0):
        xj = jnp.float64(x)
        d1, d2, d3 = float(_dln_w_d1(xj)), float(_dln_w_d2(xj)), float(_dln_w_d3(xj))
        npt.assert_allclose(d1, (f(x + h1) - f(x - h1)) / (2 * h1), rtol=1e-8, atol=1e-10)
        npt.assert_allclose(d2, (f(x + h2) - 2 * f(x) + f(x - h2)) / h2**2, rtol=1e-6, atol=1e-8)
        npt.assert_allclose(d3, (f(x + 2 * h3) - 2 * f(x + h3) + 2 * f(x - h3) - f(x - 2 * h3)) / (2 * h3**3), rtol=1e-4, atol=1e-6)
        npt.assert_allclose(d3, (float(_dln_w_d2(jnp.float64(x + h1))) - float(_dln_w_d2(jnp.float64(x - h1)))) / (2 * h1), rtol=1e-8, atol=1e-10)
    for fn in (_dln_w_d1, _dln_w_d2, _dln_w_d3):
        v_at = float(fn(jnp.float64(1.0)))
        npt.assert_allclose([float(fn(jnp.float64(1.0 - eps))), float(fn(jnp.float64(1.0 + eps)))], v_at, rtol=1e-10, atol=1e-10)


def test_sigma_R_fd_and_zero_nan_guards(camb_grid_mnu: CosmologyGrid):
    """1D & 2D ``sigma_R_and_dln_sigma_dlnM`` match ``sigma_R`` & FD, plus zero/NaN guards."""
    eps = 1.0e-5
    for r in (lagrangian_radius(camb_grid_mnu, use_cb=True), r_delta(camb_grid_mnu, delta_h=200.0, comoving_radius=True)):
        sig, slp = sigma_R_and_dln_sigma_dlnM(r, camb_grid_mnu, use_cb=True)
        npt.assert_allclose(sig, sigma_R(r, camb_grid_mnu, use_cb=True), rtol=1e-15, atol=0.0)
        assert bool(jnp.all(slp < 0.0))
        fd = (jnp.log(sigma_R(r * math.exp(eps / 3.0), camb_grid_mnu, use_cb=True)) - jnp.log(sigma_R(r * math.exp(-eps / 3.0), camb_grid_mnu, use_cb=True))) / (2 * eps)
        npt.assert_allclose(slp, fd, rtol=1e-8, atol=1e-10)
    grid, radii = _make_power_law_grid(n_slope=-1.0, nk=101)
    sig0, slp0 = sigma_R_and_dln_sigma_dlnM(radii, grid.with_overrides(pk_grid=jnp.zeros_like(grid.pk_grid), pk_cb_grid=jnp.zeros_like(grid.pk_cb_grid)), use_cb=True)
    npt.assert_array_equal(np.asarray(sig0), 0.0)
    npt.assert_array_equal(np.asarray(slp0), 0.0)
    sn, sln = sigma_R_and_dln_sigma_dlnM(radii, grid.with_overrides(pk_cb_grid=grid.pk_cb_grid.at[5, 1].set(jnp.nan)), use_cb=True)
    assert bool(jnp.all(jnp.isnan(sn[:, 1])) and jnp.all(jnp.isnan(sln[:, 1])) and jnp.all(jnp.isfinite(sn[:, 0])) and jnp.all(jnp.isfinite(sln[:, 0])))


def test_sigma_R_analytic_power_law_and_quad():
    """For P(k)=A k^n: exact d ln sigma/d ln M = -(n+3)/6 and scipy.integrate.quad sigma(R)."""
    _w = lambda x: 1.0 - x * x / 10.0 + x**4 / 280.0 if x < 1e-3 else 3.0 * (math.sin(x) - x * math.cos(x)) / x**3  # noqa: E731
    amp = 1.0e4
    for n_slope in (-2.0, -1.5, -1.0):
        grid, radii = _make_power_law_grid(n_slope=n_slope, amplitude=amp)
        r_lag = lagrangian_radius(grid, use_cb=True)
        npt.assert_allclose(r_lag, radii, rtol=1e-14)
        sig, slp = sigma_R_and_dln_sigma_dlnM(r_lag, grid, use_cb=True)
        npt.assert_allclose(slp, -(n_slope + 3.0) / 6.0, rtol=1e-4, atol=1e-5, err_msg=f"n={n_slope}")
        R_mid = float(radii[1])
        breaks = [math.log(float(grid.k[0]) * R_mid), 0.0, math.log(10.0), math.log(100.0), math.log(float(grid.k[-1]) * R_mid)]
        tot = sum(scipy_quad(lambda u: math.exp(u) ** (n_slope + 3.0) * _w(math.exp(u)) ** 2, a, b, epsabs=0.0, epsrel=1e-9, limit=400)[0] for a, b in zip(breaks[:-1], breaks[1:]))
        npt.assert_allclose(float(sig[1, 0]), math.sqrt(amp / (2.0 * math.pi**2) * R_mid ** (-(n_slope + 3.0)) * tot), rtol=1e-5, err_msg=f"n={n_slope}")


# 2. tinker08_multiplicity & tinker08_hmf
def test_tinker08_table2_knots_and_scipy_spline():
    """All 9 Table 2 knots (mean & crit) and off-knot SciPy natural CubicSpline parity."""
    sigmas, zs = np.array([0.4, 1.0, 2.5])[:, None], np.array([0.0, 0.7, 2.0])[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for d_k, (A0, a0, b0, c0) in _TINKER08_REF_TABLE2.items():
            ref = _ref_tinker08_f_exact(sigmas, zs, d_k, A0, a0, b0, c0)
            npt.assert_allclose(np.asarray(tinker08_multiplicity(sigmas, zs, delta_h=d_k, delta_wrt="mean")), ref, rtol=1e-13, atol=1e-15)
            npt.assert_allclose(np.asarray(tinker08_multiplicity(sigmas, zs.ravel(), delta_h=200.0, delta_wrt="crit", Om_z=np.full(3, 200.0 / d_k))), ref, rtol=1e-13, atol=1e-15)
        knots = np.array(sorted(_TINKER08_REF_TABLE2))
        spl = [CubicSpline(np.log10(knots), [_TINKER08_REF_TABLE2[d][i] for d in knots], bc_type="natural") for i in range(4)]
        for d_m in (250.0, 500.0, 1000.0, 2000.0, 2800.0):
            ref_m = _ref_tinker08_f_exact(sigmas, zs, d_m, *(float(s(math.log10(d_m))) for s in spl))
            npt.assert_allclose(np.asarray(tinker08_multiplicity(sigmas, zs, delta_h=d_m, delta_wrt="mean")), ref_m, rtol=1e-13, atol=1e-15)


def test_tinker08_c2_smoothness_and_grad_hessian():
    """C^0/C^1/C^2 knot continuity and full 3D grad & symmetric Hessian vs central FD."""
    for d_k in (300.0, 400.0, 600.0, 800.0, 1200.0, 1600.0, 2400.0):
        om_lo, om_hi = jnp.float64((200.0 / d_k) * (1.0 - 1e-7)), jnp.float64((200.0 / d_k) * (1.0 + 1e-7))
        npt.assert_allclose(float(_t08_om_fn(om_lo)), float(_t08_om_fn(om_hi)), rtol=1e-6)
        npt.assert_allclose(float(_t08_om_d1(om_lo)), float(_t08_om_d1(om_hi)), rtol=1e-5)
        npt.assert_allclose(float(_t08_om_d2(om_lo)), float(_t08_om_d2(om_hi)), rtol=1e-4, atol=1e-6)
    theta0, eh = jnp.array([1.15, 0.75, 0.45], dtype=jnp.float64), 1.0e-4
    g_ad, h_ad = np.asarray(_t08_vec_d1(theta0)), np.asarray(_t08_vec_hess(theta0))
    assert np.all(np.isfinite(g_ad)) and np.all(np.isfinite(h_ad))
    npt.assert_allclose(h_ad, h_ad.T, rtol=1e-14, atol=1e-15)
    npt.assert_allclose(g_ad, _central_fd_vec(_t08_vec_fn, theta0, eps=1e-6), rtol=1e-8, atol=1e-10)
    basis = [jnp.zeros(3).at[i].set(eh) for i in range(3)]
    h_fd = np.array([[(float(_t08_vec_fn(theta0 + ei + ej)) - float(_t08_vec_fn(theta0 + ei - ej)) - float(_t08_vec_fn(theta0 - ei + ej)) + float(_t08_vec_fn(theta0 - ei - ej))) / (4 * eh * eh) for ej in basis] for ei in basis])
    npt.assert_allclose(h_ad, h_fd, rtol=1e-5, atol=1e-7)


def test_tinker08_boundaries_clamping_and_grad_safety():
    """Sigma/Delta_m/z boundary safety, valid-slice grads & Table 2 clamping warnings."""
    z0 = jnp.float64(0.5)
    f_out = np.asarray(tinker08_multiplicity(jnp.array([1e-10, 1e-3, 1.0, 1e3, 0.0, jnp.inf, -1.0, jnp.nan]), z0, delta_h=200.0, delta_wrt="mean"))
    assert f_out[0] == 0.0 and f_out[4] == 0.0 and np.all(np.isnan(f_out[6:])) and np.all(np.isfinite(f_out[1:4])) and f_out[1] >= 0.0 and np.all(f_out[2:4] > 0.0)
    npt.assert_allclose(f_out[5], 0.186 * 1.5**-0.14, rtol=1e-14)
    for sv in (1e-10, 1e-3, 1.0, 1e3, 0.0, math.inf):
        gv = float(_t08_sig_d1(jnp.float64(sv)))
        assert math.isfinite(gv) and (sv not in (1e-10, 0.0) or gv == 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert all(np.isnan(np.asarray(tinker08_multiplicity(jnp.float64(1.0), z0, delta_h=bd, delta_wrt="mean"))) for bd in (75.0, 50.0))
        f_om = np.asarray(tinker08_multiplicity(jnp.ones(4), jnp.full(4, 0.5), delta_h=200.0, delta_wrt="crit", Om_z=jnp.array([0.5, 200.0 / 75.0, 4.0, jnp.nan])))
    assert np.isfinite(f_om[0]) and f_om[0] > 0.0 and np.all(np.isnan(f_om[1:]))
    g_om = np.asarray(jax.grad(lambda om: tinker08_multiplicity(jnp.ones(4), jnp.full(4, 0.5), delta_h=200.0, delta_wrt="crit", Om_z=om, _warn_interp=False)[0])(jnp.array([0.5, 200.0 / 75.0, 4.0, 0.4])))
    assert np.all(np.isfinite(g_om)) and g_om[0] != 0.0
    f_z = np.asarray(tinker08_multiplicity(jnp.ones(5), jnp.array([-1.0, -1.5, jnp.nan, 0.0, 1.0]), delta_h=200.0, delta_wrt="mean"))
    assert np.all(np.isnan(f_z[:3])) and np.all(np.isfinite(f_z[3:])) and np.all(f_z[3:] > 0.0)
    assert np.all(np.isfinite(np.asarray(jax.grad(lambda zv: jnp.sum(tinker08_multiplicity(jnp.ones(4), zv, delta_h=200.0, delta_wrt="mean", _warn_interp=False)[2:]))(jnp.array([-1.0, -1.5, 0.0, 1.0])))))
    for d_out, d_ref in ((100.0, 200.0), (5000.0, 3200.0)):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", UserWarning)
            f_c = float(tinker08_multiplicity(1.0, 0.5, delta_h=d_out, delta_wrt="mean"))
        assert any("outside the calibrated Table 2 domain" in str(w.message) for w in rec)
        npt.assert_allclose(f_c, float(_ref_tinker08_f_exact(1.0, 0.5, d_out, *_TINKER08_REF_TABLE2[d_ref])), rtol=1e-13)


def test_tinker08_extreme_ad_and_nan_isolation():
    """1st/2nd/3rd fwd/rev AD at tiny/huge sigma and spline/multiplicity NaN isolation."""
    sig_vec = jnp.array([1.0, 1e-300, 1e-150, 1e-80, 0.0], dtype=jnp.float64)
    ones = jnp.ones_like(sig_vec)
    j1 = lambda x: jax.jvp(_t08_sig, (x,), (ones,))[1]  # noqa: E731
    j2 = lambda x: jax.jvp(j1, (x,), (ones,))[1]  # noqa: E731
    j3 = lambda x: jax.jvp(j2, (x,), (ones,))[1]  # noqa: E731
    for fwd_fn, rev_fn in ((j1, _t08_sig_vmap_d1), (j2, _t08_sig_vmap_d2), (j3, _t08_sig_vmap_d3)):
        fwd, rev = np.asarray(jax.jit(fwd_fn)(sig_vec)), np.asarray(rev_fn(sig_vec))
        assert np.all(np.isfinite(fwd)) and np.all(np.isfinite(rev))
        npt.assert_array_equal(fwd[1:], 0.0)
        npt.assert_array_equal(rev[1:], 0.0)
        npt.assert_allclose(rev, fwd, rtol=1e-13, atol=1e-15)
    v_h, grads_h = _t08_crit_all_vg(jnp.float64(1e300), jnp.float64(1e300), jnp.float64(0.5))
    assert math.isfinite(float(v_h)) and float(v_h) >= 0.0 and all(math.isfinite(float(g)) for g in grads_h)
    for p in ("A0", "a0", "b0", "c0"):
        assert math.isnan(float(jax.grad(lambda x, _p=p: _eval_tinker08_spline(x, _p))(jnp.float64(jnp.nan))))
    sp_b = jnp.array([math.log10(400.0), jnp.nan])
    sp_ref = float(jax.grad(lambda x: _eval_tinker08_spline(x, "A0"))(sp_b[0]))
    assert math.isfinite(float(_eval_tinker08_spline(sp_b, "A0")[0])) and math.isnan(float(_eval_tinker08_spline(sp_b, "A0")[1]))
    gv_sp, gs_sp = np.asarray(jax.vmap(jax.grad(lambda x: _eval_tinker08_spline(x, "A0")))(sp_b)), np.asarray(jax.grad(lambda x: _eval_tinker08_spline(x, "A0")[0])(sp_b))
    assert math.isnan(gv_sp[1]) and math.isfinite(gs_sp[0]) and gs_sp[0] != 0.0
    npt.assert_allclose([gv_sp[0], gs_sp[0]], sp_ref, rtol=1e-14)
    assert math.isnan(float(jax.grad(_t08_sig)(jnp.float64(jnp.nan))))
    assert math.isnan(float(jax.grad(lambda zv: tinker08_multiplicity(jnp.float64(1.0), zv, _warn_interp=False))(jnp.float64(jnp.nan))))
    assert math.isnan(float(jax.grad(lambda omv: _t08_crit_all(jnp.float64(1.0), jnp.float64(0.5), omv))(jnp.float64(jnp.nan))))
    sig_nan, ref0 = jnp.array([1.0, jnp.nan]), float(_t08_sig_d1(jnp.float64(1.0)))
    vm, sl = np.asarray(_t08_sig_vmap_d1(sig_nan)), np.asarray(jax.grad(lambda s: _t08_sig(s)[0])(sig_nan))
    assert math.isnan(vm[1]) and math.isfinite(sl[0]) and sl[0] != 0.0
    npt.assert_allclose([vm[0], sl[0]], ref0, rtol=1e-14)


def test_tinker08_hmf_phase2_gradients_vs_fd(camb_grid_mnu: CosmologyGrid):
    """Phase-2 ``jax.grad`` of ``tinker08_hmf`` w.r.t. ``pk_cb_grid``, ``mean_cb_density0`` & ``Ocb_z``."""
    g, m_sel = camb_grid_mnu, slice(0, int(np.sum(np.asarray(camb_grid_mnu.Mh) <= 1.0e14)))
    loss_pk = jax.jit(lambda pk: jnp.mean(jnp.log(tinker08_hmf(g.with_overrides(pk_cb_grid=pk), delta_h=200.0, delta_wrt="mean", use_cb=True)[m_sel, :])))
    g_pk = np.asarray(jax.jit(jax.grad(loss_pk))(g.pk_cb_grid))
    assert g_pk.shape == g.pk_cb_grid.shape and np.all(np.isfinite(g_pk))
    d_vec, eps_d = jnp.asarray(np.random.default_rng(42).normal(size=g.pk_cb_grid.shape) * np.asarray(g.pk_cb_grid)), 1.0e-5
    npt.assert_allclose(float(jnp.vdot(g_pk, d_vec)), (float(loss_pk(g.pk_cb_grid + eps_d * d_vec)) - float(loss_pk(g.pk_cb_grid - eps_d * d_vec))) / (2 * eps_d), rtol=1e-7)
    for ik, iz in ((15, 0), (45, 10), (65, 15)):
        s = 1.0e-5 * float(g.pk_cb_grid[ik, iz])
        npt.assert_allclose(g_pk[ik, iz], (float(loss_pk(g.pk_cb_grid.at[ik, iz].add(s))) - float(loss_pk(g.pk_cb_grid.at[ik, iz].add(-s)))) / (2 * s), rtol=1e-7, atol=1e-12)
    loss_rho = jax.jit(lambda r0: jnp.mean(jnp.log(tinker08_hmf(g.with_overrides(mean_cb_density0=r0), delta_h=200.0, delta_wrt="mean", use_cb=True)[m_sel, :])))
    g_rho, sr = float(jax.jit(jax.grad(loss_rho))(g.mean_cb_density0)), 1.0e-5 * float(g.mean_cb_density0)
    assert math.isfinite(g_rho) and g_rho != 0.0
    npt.assert_allclose(g_rho, (float(loss_rho(g.mean_cb_density0 + sr)) - float(loss_rho(g.mean_cb_density0 - sr))) / (2 * sr), rtol=1e-8)
    loss_ocb = jax.jit(lambda oz: jnp.mean(jnp.log(tinker08_hmf(g.with_overrides(Ocb_z=oz), delta_h=200.0, delta_wrt="crit", use_cb=True, _warn_interp=False)[m_sel, :])))
    g_ocb = np.asarray(jax.jit(jax.grad(loss_ocb))(g.Ocb_z))
    assert np.all(np.isfinite(g_ocb))
    npt.assert_allclose(g_ocb, _central_fd_vec(loss_ocb, g.Ocb_z, eps=1e-5), rtol=1e-7)


def test_strict_little_h_invariance_camb_and_halo(camb_grid_mnu: CosmologyGrid, camb_grid_mnu_h: CosmologyGrid):
    """Exact little-``h`` scaling across CosmologyGrid, ``sigma_R`` & ``tinker08_hmf``."""
    gp, gh, h = camb_grid_mnu, camb_grid_mnu_h, float(camb_grid_mnu.h)
    h3 = h**3
    npt.assert_allclose(gh.pk_grid / h3, gp.pk_grid, rtol=1e-13, atol=0.0)
    npt.assert_allclose(gh.pk_cb_grid / h3, gp.pk_cb_grid, rtol=1e-13, atol=0.0)
    npt.assert_allclose(gh.dlnpk_dlnk, gp.dlnpk_dlnk, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(gh.hmf_grid * h3, gp.hmf_grid, rtol=1e-13, atol=0.0)
    for use_cb in (True, False):
        rp, rh = lagrangian_radius(gp, use_cb=use_cb), lagrangian_radius(gh, use_cb=use_cb)
        npt.assert_allclose(rh / h, rp, rtol=1e-14, atol=0.0)
        sp, slp = sigma_R_and_dln_sigma_dlnM(rp, gp, use_cb=use_cb)
        sh, slh = sigma_R_and_dln_sigma_dlnM(rh, gh, use_cb=use_cb)
        npt.assert_allclose(sh, sp, rtol=1e-13, atol=0.0)
        npt.assert_allclose(slh, slp, rtol=1e-13, atol=0.0)
        for wrt in ("mean", "crit"):
            npt.assert_allclose(tinker08_hmf(gh, delta_h=200.0, delta_wrt=wrt, use_cb=use_cb, _warn_interp=False) * h3, tinker08_hmf(gp, delta_h=200.0, delta_wrt=wrt, use_cb=use_cb, _warn_interp=False), rtol=1e-13, atol=0.0)


# 3. Massive-neutrino physics (Castorina+2014 / Costanzi+2013 & Direct CAMB)
def test_camb_planck18_background_and_pk_cb_limits(camb_cosmo_mnu: Cosmology, camb_c30: tuple[Cosmology, np.ndarray]):
    """Astropy Planck18 background parity, Om0 vs Ocb0 & P_cb/P_mm asymptotic limits."""
    c06, (c30, z_idx) = camb_cosmo_mnu, camb_c30
    zs = c06.z
    npt.assert_allclose(c06.Hz, Planck18.H(zs).to_value(u.km / u.s / u.Mpc), rtol=1e-4)
    npt.assert_allclose(c06.chi, Planck18.comoving_distance(zs).to_value(u.Mpc), rtol=1e-4)
    npt.assert_allclose(c06.rho_crit, Planck18.critical_density(zs).to_value(u.Msun / u.Mpc**3), rtol=1e-4)
    npt.assert_allclose(c06.Ocb0, float(Planck18.Om0), rtol=1e-11)
    npt.assert_allclose(c06.Om0, c06.Ocb0 + c06.Onu0, rtol=1e-14)
    npt.assert_allclose(c06.Om_z, c06.Ocb_z + c06.Onu_z, rtol=1e-14)
    assert c06.Onu0 > 0.0 and c06.Om0 > float(Planck18.Om0) and abs((c06.Om0 + c06.Ode0) - 1.0) < 1e-3
    npt.assert_allclose(c06.Onu0, 0.06 / (93.14 * c06.h**2), rtol=1e-2)
    npt.assert_allclose(c06.Ode0, float(Planck18.Ode0), rtol=1e-4)
    for cosmo, mnu_ev, rtol_lo in ((c06, 0.06, 1.0e-3), (c30, 0.30, 5.0e-4)):
        npt.assert_allclose(cosmo.mnu, mnu_ev, rtol=1e-12)
        ratio = cosmo.pk_cb_grid / cosmo.pk_grid
        npt.assert_allclose(ratio[0, :], 1.0, rtol=rtol_lo, atol=rtol_lo, err_msg=f"mnu={mnu_ev}")
        npt.assert_allclose(ratio[-1, :], (1.0 - cosmo.Onu_z / cosmo.Om_z) ** -2.0, rtol=5e-4, err_msg=f"mnu={mnu_ev}")
        assert np.all(ratio[cosmo.k >= 0.1, :] > 1.0)
    r06, r30 = c06.pk_cb_grid[-1, z_idx] / c06.pk_grid[-1, z_idx], c30.pk_cb_grid[-1, :] / c30.pk_grid[-1, :]
    assert np.all(r30 > r06) and np.all(r30 > 1.04) and np.all((r06 > 1.008) & (r06 < 1.011))


def test_2d_dlnpk_dlnk_growth_and_camb_fd(camb_cosmo_massless: Cosmology, camb_cosmo_mnu: Cosmology, camb_c30: tuple[Cosmology, np.ndarray]):
    """Sub-horizon scale-dependent growth from massive neutrinos & CAMB interpolator FD parity."""
    c30, _ = camb_c30
    spreads, eps = {}, 1.0e-4
    for label, cosmo in (("c00", camb_cosmo_massless), ("c06", camb_cosmo_mnu), ("c30", c30)):
        assert cosmo.dlnpk_dlnk.shape == (cosmo.k.size, cosmo.z.size) and np.all(np.isfinite(cosmo.dlnpk_dlnk))
        sub = cosmo.k >= 1.0e-2
        spreads[label] = float(np.max(np.abs(cosmo.dlnpk_dlnk[sub, 0] - cosmo.dlnpk_dlnk[sub, -1])))
        var = "delta_nonu" if cosmo.mnu > 0.0 else "delta_tot"
        interp = cosmo.camb_results.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False, var1=var, var2=var, extrap_kmax=1e4, return_z_k=False)
        pk_p, pk_m = np.atleast_2d(interp.P(cosmo.z, cosmo.k * math.exp(eps))).T, np.atleast_2d(interp.P(cosmo.z, cosmo.k * math.exp(-eps))).T
        npt.assert_allclose(cosmo.dlnpk_dlnk, (np.log(pk_p) - np.log(pk_m)) / (2 * eps), rtol=1e-5, atol=1e-5, err_msg=label)
    assert spreads["c00"] < 1e-4 and spreads["c06"] > 50 * spreads["c00"] and spreads["c30"] > 200 * spreads["c00"] and spreads["c30"] > 3 * spreads["c06"]


def test_use_cb_massless_parity_and_castorina14(camb_cosmo_massless: Cosmology, camb_grid_massless: CosmologyGrid, camb_grid_mnu: CosmologyGrid, camb_c30: tuple[Cosmology, np.ndarray]):
    """Bit-identical ``use_cb`` at mnu=0 and Castorina+2014 / Costanzi+2013 signs at mnu>0."""
    c00, g00 = camb_cosmo_massless, camb_grid_massless
    assert c00.mnu == 0.0 and c00.Onu0 == 0.0 and c00.Ocb0 == c00.Om0 and c00.mean_cb_density0 == c00.mean_density0
    npt.assert_array_equal(c00.pk_cb_grid, c00.pk_grid)
    r0 = lagrangian_radius(g00, use_cb=True)
    npt.assert_array_equal(np.asarray(r0), np.asarray(lagrangian_radius(g00, use_cb=False)))
    npt.assert_array_equal(np.asarray(sigma_R(r0, g00, use_cb=True)), np.asarray(sigma_R(r0, g00, use_cb=False)))
    for a, b in zip(sigma_R_and_dln_sigma_dlnM(r0, g00, use_cb=True), sigma_R_and_dln_sigma_dlnM(r0, g00, use_cb=False)):
        npt.assert_array_equal(np.asarray(a), np.asarray(b))
    for fn in (peak_height_nu, tinker08_hmf, diemer_kravtsov_concentration):
        npt.assert_array_equal(np.asarray(fn(g00, use_cb=True)), np.asarray(fn(g00, use_cb=False)))
    hs_t, hs_f = compute_halo_structure(g00, use_cb=True), compute_halo_structure(g00, use_cb=False)
    for fld in ("r_delta", "c", "r_s", "nu", "b_h"):
        npt.assert_array_equal(np.asarray(getattr(hs_t, fld)), np.asarray(getattr(hs_f, fld)))

    c30, _ = camb_c30
    shifts = {}
    for key, g in (("g06", camb_grid_mnu), ("g30", c30.to_jax_grid())):
        r_cb, r_mm = np.asarray(lagrangian_radius(g, use_cb=True)), np.asarray(lagrangian_radius(g, use_cb=False))
        npt.assert_allclose(r_cb / r_mm, (1.0 - float(g.Onu0 / g.Om0)) ** (-1.0 / 3.0), rtol=1e-14)
        assert np.all(np.asarray(sigma_R(r_cb, g, use_cb=True)) > np.asarray(sigma_R(r_mm, g, use_cb=False)))
        sc, sm = compute_halo_structure(g, use_cb=True), compute_halo_structure(g, use_cb=False)
        hc, hm = np.asarray(tinker08_hmf(g, use_cb=True)), np.asarray(tinker08_hmf(g, use_cb=False))
        mh = np.asarray(g.Mh)
        assert np.all(np.asarray(sc.nu) < np.asarray(sm.nu)) and np.all(np.asarray(sc.b_h)[mh >= 1e12, :] < np.asarray(sm.b_h)[mh >= 1e12, :]) and np.all(hc[mh >= 1e14, :] > hm[mh >= 1e14, :])
        shifts[key] = (float(np.mean(hc[-1, :] / hm[-1, :])), float(np.mean(1.0 - np.asarray(sc.b_h)[-1, :] / np.asarray(sm.b_h)[-1, :])))
    assert shifts["g30"][0] > shifts["g06"][0] > 1.0 and shifts["g30"][1] > shifts["g06"][1] > 0.0


def test_custom_bh_propagation_and_grad(camb_grid_mnu: CosmologyGrid):
    """Constant/scaled custom ``b_h`` propagation, analytic array grad & joint HOD grad."""
    g, hod_p = camb_grid_mnu, dict(ZHENG05_HOD_SPEC.defaults())
    occ, st0 = evaluate_hod("Zheng05", g, hod_p), compute_halo_structure(g, use_cb=True)
    b0_eff, const_bh = effective_galaxy_bias(g, st0, occ), jnp.full((g.NMh, g.Nz), 2.345)
    st_c = compute_halo_structure(g, use_cb=True, b_h=const_bh)
    npt.assert_array_equal(np.asarray(st_c.b_h), np.asarray(const_bh))
    for fld in ("r_delta", "c", "r_s", "nu"):
        npt.assert_array_equal(np.asarray(getattr(st_c, fld)), np.asarray(getattr(st0, fld)))
    npt.assert_allclose(effective_galaxy_bias(g, st_c, occ), 2.345, rtol=1e-14)
    npt.assert_allclose(galaxy_summary(g, st_c, occ).b_eff, 2.345, rtol=1e-14)
    npt.assert_allclose(effective_galaxy_bias(g, compute_halo_structure(g, use_cb=True, b_h=1.75 * st0.b_h), occ), 1.75 * np.asarray(b0_eff), rtol=1e-14)
    g_bh = np.asarray(jax.jit(jax.grad(lambda bh: jnp.sum(effective_galaxy_bias(g, compute_halo_structure(g, use_cb=True, b_h=bh), occ))))(st0.b_h))
    weighted, wm = np.asarray(g.hmf_grid * occ.ntot), np.asarray(g.w_log10Mh)[:, None]
    npt.assert_allclose(g_bh, (wm * weighted) / np.sum(wm * weighted, axis=0, keepdims=True), rtol=1e-13, atol=1e-15)
    pivot = g.log10Mh[:, None] - 12.0
    loss_j = jax.jit(lambda t: jnp.sum(effective_galaxy_bias(g, compute_halo_structure(g, use_cb=True, b_h=t[0] + t[1] * pivot * jnp.ones((1, g.Nz))), evaluate_hod("Zheng05", g, {**hod_p, "log10Mmin": t[2]}))))
    t0 = jnp.array([1.2, 0.35, float(hod_p["log10Mmin"])], dtype=jnp.float64)
    g_ad = np.asarray(jax.jit(jax.grad(loss_j))(t0))
    assert np.all(np.isfinite(g_ad))
    npt.assert_allclose(g_ad, _central_fd_vec(loss_j, t0, eps=1e-6), rtol=1e-8, atol=1e-10)


def test_neutrino_hierarchy_and_w0wa_ppf():
    """Normal/inverted neutrino classification, override & ``w0waCDM`` PPF phantom crossing."""
    kw = dict(H0=67.66, Om0=0.30966, Ob0=0.04897, Tcmb0=2.7255, Neff=3.046)
    p_qdn = _extract_params_from_astropy(FlatLambdaCDM(**kw, m_nu=np.array([0.030, 0.0312, 0.0583]) * u.eV), mnu_override=None, n_massive_override=None)
    assert p_qdn["neutrino_hierarchy"] == "normal" and p_qdn["n_massive_neutrinos"] == 3
    npt.assert_allclose(p_qdn["mnu"], 0.1195, rtol=1e-12)
    astro_inv = FlatLambdaCDM(**kw, m_nu=np.array([0.0, 0.05, 0.051]) * u.eV)
    p_inv = _extract_params_from_astropy(astro_inv, mnu_override=None, n_massive_override=None)
    p_ovr = _extract_params_from_astropy(astro_inv, mnu_override=None, n_massive_override=1)
    assert p_inv["neutrino_hierarchy"] == "inverted" and p_inv["n_massive_neutrinos"] == 2 and p_ovr["neutrino_hierarchy"] == "degenerate" and p_ovr["n_massive_neutrinos"] == 1
    npt.assert_allclose(p_inv["mnu"], 0.101, rtol=1e-12)
    astro_w0wa, zs_w = Flatw0waCDM(**kw, w0=-0.8, wa=-0.6, m_nu=np.array([0.0, 0.0, 0.06]) * u.eV), np.array([0.2, 0.5, 1.5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c_ovr = Cosmology(np.array([0.5, 1.0]), np.geomspace(1e-3, 1.0, 15), np.geomspace(1e12, 1e14, 5), astropy_cosmo=astro_inv, n_massive_neutrinos=1, camb_kmax=2.0)
        c_w = Cosmology(zs_w, np.geomspace(1e-3, 2.0, 21), np.geomspace(1e12, 1e14, 7), astropy_cosmo=astro_w0wa, camb_kmax=5.0)
    assert c_ovr._cosmo_params["neutrino_hierarchy"] == "degenerate" and c_ovr.n_massive_neutrinos == 1 and c_ovr.camb_params.num_nu_massive == 1
    assert all(np.all(np.isfinite(a)) and np.all(a > 0.0) for a in (c_ovr.pk_grid, c_ovr.hmf_grid, c_w.pk_grid, c_w.pk_cb_grid, c_w.hmf_grid))
    npt.assert_allclose(c_w.Hz, astro_w0wa.H(zs_w).to_value(u.km / u.s / u.Mpc), rtol=2e-4)
    npt.assert_allclose(c_w.chi, astro_w0wa.comoving_distance(zs_w).to_value(u.Mpc), rtol=2e-4)
