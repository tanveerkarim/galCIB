"""Physics and numerical verification tests for ``feat/camb-mnu-cosmology``.

Covers first-principles astrophysics, exact analytic identities, literature table
reproduction, C^2 smoothness, strict little-h invariance, automatic
differentiation (1st/2nd/3rd-order ``jax.grad`` / ``jax.hessian`` vs. central
finite differences), Phase-2 cosmology differentiation, boundary NaN/Inf stress
tests, and Castorina+2014 / Costanzi+2013 massive-neutrino physics for:

1. ``dln_tophat_window_dlnx`` & ``sigma_R_and_dln_sigma_dlnM``
2. ``tinker08_multiplicity`` & ``tinker08_hmf``
3. Direct CAMB massive-neutrino backend, 2D ``dlnpk_dlnk``, ``use_cb`` parity
   and physical inequalities, and custom ``b_h`` propagation into
   ``effective_galaxy_bias`` and ``jax.grad``.
"""

from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM, Planck18
from scipy.integrate import quad as scipy_quad
from scipy.interpolate import CubicSpline

from galCIB.cosmology import Cosmology
from galCIB.cosmology.cosmology import _extract_params_from_astropy
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import (
    compute_halo_structure,
    diemer_kravtsov_concentration,
    dln_tophat_window_dlnx,
    lagrangian_radius,
    peak_height_nu,
    r_delta,
    sigma_R,
    sigma_R_and_dln_sigma_dlnM,
    tinker08_hmf,
    tinker08_multiplicity,
    tophat_window,
)
from galCIB.halo.structure import _eval_tinker08_spline
from galCIB.numerics import enable_x64
from galCIB.physics.galaxy import (
    ZHENG05_HOD_SPEC,
    effective_galaxy_bias,
    evaluate_hod,
    galaxy_summary,
)

enable_x64()


# -----------------------------------------------------------------------------
# Independent literature reference: Tinker et al. (2008, ApJ 688, 709) Table 2
# -----------------------------------------------------------------------------
_TINKER08_REF_TABLE2: dict[float, tuple[float, float, float, float]] = {
    200.0: (0.186, 1.47, 2.57, 1.19),
    300.0: (0.200, 1.52, 2.25, 1.27),
    400.0: (0.212, 1.56, 2.05, 1.34),
    600.0: (0.218, 1.61, 1.87, 1.45),
    800.0: (0.248, 1.87, 1.59, 1.58),
    1200.0: (0.255, 2.13, 1.51, 1.80),
    1600.0: (0.260, 2.30, 1.46, 1.97),
    2400.0: (0.260, 2.53, 1.44, 2.24),
    3200.0: (0.260, 2.66, 1.41, 2.44),
}


def _ref_tinker08_f_exact(
    sigma: np.ndarray,
    z: np.ndarray,
    delta_m: float,
    A0: float,
    a0: float,
    b0: float,
    c0: float,
) -> np.ndarray:
    """Direct textbook evaluation of Tinker+2008 Eqs. 3-8."""
    alpha = 10.0 ** (-((0.75 / math.log10(delta_m / 75.0)) ** 1.2))
    opz = 1.0 + z
    A = A0 * (opz ** (-0.14))
    a = a0 * (opz ** (-0.06))
    b = b0 * (opz ** (-alpha))
    return A * ((sigma / b) ** (-a) + 1.0) * np.exp(-c0 / (sigma * sigma))


def _make_power_law_grid(
    n_slope: float,
    amplitude: float = 1.0e4,
    *,
    k_min: float = 1.0e-5,
    k_max: float = 2.0e3,
    nk: int = 6001,
    radii: np.ndarray | None = None,
) -> tuple[CosmologyGrid, np.ndarray]:
    """Build a synthetic ``CosmologyGrid`` with exact power-law ``P(k) = A k^n``."""
    ks = np.geomspace(k_min, k_max, nk)
    zs = np.array([0.1, 0.5, 1.0], dtype=np.float64)
    # Choose mean_density0 so that R_L(Mh) equals the requested radii
    rho0 = 3.5e10  # Msun / Mpc^3
    if radii is None:
        radii = np.array([0.5, 1.0, 2.0], dtype=np.float64)
    Mh = (4.0 * math.pi / 3.0) * rho0 * (radii**3)
    growth = np.array([1.0, 0.75, 0.55], dtype=np.float64)
    pk = amplitude * (ks[:, None] ** n_slope) * (growth[None, :] ** 2)
    grid = CosmologyGrid.from_arrays(
        z=zs,
        k=ks,
        Mh=Mh,
        chi=np.array([400.0, 1900.0, 3400.0]),
        Hz=np.array([71.0, 88.0, 120.0]),
        H0=67.66,
        Om0=0.31,
        Ode0=0.69,
        Ob_z=np.array([0.05, 0.08, 0.12]),
        Om_z=np.array([0.35, 0.55, 0.75]),
        rho_crit=np.array([1.4e11, 2.2e11, 4.0e11]),
        mean_density0=rho0,
        pk_grid=pk,
        pk_cb_grid=pk,
        dlnpk_dlnk=np.full_like(pk, n_slope),
        hmf_grid=np.ones((Mh.size, zs.size)),
        use_little_h=False,
    )
    return grid, radii


# -----------------------------------------------------------------------------
# Module-scoped JIT-compiled AD helpers (compiled once per test session)
# -----------------------------------------------------------------------------
_dln_w_scalar = jax.jit(lambda x: dln_tophat_window_dlnx(x))
_dln_w_d1 = jax.jit(jax.grad(lambda x: dln_tophat_window_dlnx(x)))
_dln_w_d2 = jax.jit(jax.grad(jax.grad(lambda x: dln_tophat_window_dlnx(x))))
_dln_w_d3 = jax.jit(
    jax.grad(jax.grad(jax.grad(lambda x: dln_tophat_window_dlnx(x))))
)
_w_d1 = jax.jit(jax.grad(lambda x: tophat_window(x)))


# -----------------------------------------------------------------------------
# Module-scoped CAMB fixtures (shared across tests; total runtime well < 45s)
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def camb_grids():
    """Precompute shared CAMB cosmologies once for the entire test module."""
    zs = np.array([0.1, 0.5, 1.0, 2.0], dtype=np.float64)
    ks = np.geomspace(1.0e-4, 10.0, 121)
    # 101 bins over 5 dex => dlog10Mh = 0.05 dex (satisfies HOD resolution check)
    Mh = np.geomspace(1.0e10, 1.0e15, 101)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c06 = Cosmology(zs, ks, Mh, astropy_cosmo=Planck18)
        h = c06.h
        c06_h = Cosmology(
            zs, ks / h, Mh * h, astropy_cosmo=Planck18, use_little_h=True
        )
        c30 = Cosmology(zs, ks, Mh, astropy_cosmo=Planck18, mnu=0.30, camb_kmax=12.0)
    c00 = Cosmology(zs, ks, Mh, preset="planck18_massless", camb_kmax=12.0)

    return {
        "zs": zs,
        "ks": ks,
        "Mh": Mh,
        "c06": c06,
        "c06_h": c06_h,
        "c30": c30,
        "c00": c00,
        "g06": c06.to_jax_grid(),
        "g06_h": c06_h.to_jax_grid(),
        "g30": c30.to_jax_grid(),
        "g00": c00.to_jax_grid(),
    }


# =============================================================================
# 1. dln_tophat_window_dlnx & sigma_R_and_dln_sigma_dlnM
# =============================================================================
class TestDlnTophatAndSigmaR:
    """First-principles, splice, symmetry, AD, and analytic power-law checks."""

    def test_dln_tophat_exact_algebraic_identities_and_splice(self):
        xs = np.array(
            [
                0.0,
                1.0e-8,
                1.0e-4,
                1.0e-2,
                0.1,
                0.5,
                1.0 - 1.0e-12,
                1.0,
                1.0 + 1.0e-12,
                2.0,
                10.0,
                100.0,
                1.0e3,
                1.0e4,
            ],
            dtype=np.float64,
        )
        vals = np.asarray(dln_tophat_window_dlnx(xs))

        # Exact identity: dln_tophat_window_dlnx(x) == x * dW/dx
        x_dwdx = np.array([float(x * _w_d1(jnp.float64(x))) for x in xs])
        npt.assert_allclose(vals, x_dwdx, rtol=1.0e-13, atol=1.0e-14)

        # Exact algebraic identity: x W'(x) == 3 * (sin(x)/x - W(x)) for x >= 0.1
        # (for tiny x, sin(x)/x - W(x) loses precision by cancellation, so check Taylor below)
        mid_hi = xs >= 0.1
        npt.assert_allclose(
            vals[mid_hi],
            3.0 * (np.sin(xs[mid_hi]) / xs[mid_hi] - np.asarray(tophat_window(xs[mid_hi]))),
            rtol=1.0e-13,
            atol=1.0e-14,
        )

        # Small-x analytic Taylor limit: x W'(x) = -x^2 / 5 + x^4 / 70 + O(x^6)
        x_tiny = 1.0e-4
        expected_tiny = -(x_tiny**2) / 5.0 + (x_tiny**4) / 70.0
        npt.assert_allclose(
            float(dln_tophat_window_dlnx(x_tiny)),
            expected_tiny,
            rtol=1.0e-14,
            atol=0.0,
        )
        assert float(dln_tophat_window_dlnx(0.0)) == 0.0

        # Exact even symmetry: f(-x) == f(x)
        vals_neg = np.asarray(dln_tophat_window_dlnx(-xs))
        npt.assert_allclose(vals_neg, vals, rtol=1.0e-15, atol=1.0e-15)

        # Splice continuity at x = 1.0 +- 1e-12
        v_minus = float(dln_tophat_window_dlnx(1.0 - 1.0e-12))
        v_at = float(dln_tophat_window_dlnx(1.0))
        v_plus = float(dln_tophat_window_dlnx(1.0 + 1.0e-12))
        npt.assert_allclose(v_minus, v_at, rtol=1.0e-11, atol=1.0e-11)
        npt.assert_allclose(v_plus, v_at, rtol=1.0e-11, atol=1.0e-11)

    def test_dln_tophat_asymptotics_and_nan_propagation(self):
        huge = np.array([1.0e150, -1.0e150, 1.0e200, 1.0e300, np.inf, -np.inf])
        vals = np.asarray(dln_tophat_window_dlnx(huge))
        npt.assert_array_equal(vals, np.zeros_like(huge))

        # 1st/2nd/3rd derivatives must all be finite zero at |x| >= 1e150 and +-inf
        for xh in huge:
            xj = jnp.float64(xh)
            assert float(_dln_w_d1(xj)) == 0.0
            assert float(_dln_w_d2(xj)) == 0.0
            assert float(_dln_w_d3(xj)) == 0.0

        # NaN propagates cleanly and does not contaminate valid batch entries
        mixed = jnp.array([0.5, jnp.nan, 2.0, jnp.inf, 1.0e160], dtype=jnp.float64)
        out = np.asarray(dln_tophat_window_dlnx(mixed))
        assert np.isnan(out[1])
        assert np.all(np.isfinite(out[[0, 2, 3, 4]]))
        assert out[3] == 0.0 and out[4] == 0.0
        npt.assert_allclose(out[0], float(dln_tophat_window_dlnx(0.5)), rtol=1.0e-15)

        # Gradient of sum over valid subset must not be poisoned by NaN sibling
        def masked_loss(arr):
            y = dln_tophat_window_dlnx(arr)
            return jnp.sum(jnp.where(jnp.isfinite(arr), y, 0.0))

        g = np.asarray(jax.grad(masked_loss)(jnp.array([0.5, 2.0, 1.0e160, jnp.inf])))
        assert np.all(np.isfinite(g))

    def test_dln_tophat_1st_2nd_3rd_order_ad_and_splice_continuity(self):
        # Exact values at x = 0 from Taylor expansion -x^2/5 + x^4/70:
        # f'(0) = 0, f''(0) = -2/5, f'''(0) = 0
        x0 = jnp.float64(0.0)
        npt.assert_allclose(float(_dln_w_d1(x0)), 0.0, atol=1.0e-15)
        npt.assert_allclose(float(_dln_w_d2(x0)), -0.4, rtol=1.0e-14, atol=1.0e-15)
        npt.assert_allclose(float(_dln_w_d3(x0)), 0.0, atol=1.0e-15)

        test_points = [0.25, 0.75, 1.5, 4.0, 20.0]
        for x in test_points:
            xj = jnp.float64(x)
            d1_ad = float(_dln_w_d1(xj))
            d2_ad = float(_dln_w_d2(xj))
            d3_ad = float(_dln_w_d3(xj))

            # 1st derivative vs central FD
            h1 = 1.0e-6
            d1_fd = (
                float(_dln_w_scalar(jnp.float64(x + h1)))
                - float(_dln_w_scalar(jnp.float64(x - h1)))
            ) / (2.0 * h1)
            npt.assert_allclose(d1_ad, d1_fd, rtol=1.0e-8, atol=1.0e-10)

            # 2nd derivative vs 2nd-order central FD of primal
            h2 = 1.0e-4
            d2_fd = (
                float(_dln_w_scalar(jnp.float64(x + h2)))
                - 2.0 * float(_dln_w_scalar(xj))
                + float(_dln_w_scalar(jnp.float64(x - h2)))
            ) / (h2 * h2)
            npt.assert_allclose(d2_ad, d2_fd, rtol=1.0e-6, atol=1.0e-8)

            # 3rd derivative vs 3rd-order central FD of primal AND 1st-order FD of d2
            h3 = 1.0e-3
            d3_fd_primal = (
                float(_dln_w_scalar(jnp.float64(x + 2.0 * h3)))
                - 2.0 * float(_dln_w_scalar(jnp.float64(x + h3)))
                + 2.0 * float(_dln_w_scalar(jnp.float64(x - h3)))
                - float(_dln_w_scalar(jnp.float64(x - 2.0 * h3)))
            ) / (2.0 * h3**3)
            npt.assert_allclose(d3_ad, d3_fd_primal, rtol=1.0e-4, atol=1.0e-6)

            d3_fd_from_d2 = (
                float(_dln_w_d2(jnp.float64(x + h1)))
                - float(_dln_w_d2(jnp.float64(x - h1)))
            ) / (2.0 * h1)
            npt.assert_allclose(d3_ad, d3_fd_from_d2, rtol=1.0e-8, atol=1.0e-10)

        # Continuity of 1st, 2nd, 3rd derivatives across the |x| = 1.0 splice
        eps = 1.0e-12
        for deriv_fn in (_dln_w_d1, _dln_w_d2, _dln_w_d3):
            v_lo = float(deriv_fn(jnp.float64(1.0 - eps)))
            v_at = float(deriv_fn(jnp.float64(1.0)))
            v_hi = float(deriv_fn(jnp.float64(1.0 + eps)))
            npt.assert_allclose(v_lo, v_at, rtol=1.0e-10, atol=1.0e-10)
            npt.assert_allclose(v_hi, v_at, rtol=1.0e-10, atol=1.0e-10)

    def test_sigma_R_and_dln_sigma_dlnM_vs_fd_1d_and_2d(self, camb_grids):
        grid = camb_grids["g06"]
        eps = 1.0e-5

        # 1D Lagrangian radius
        r_lag = lagrangian_radius(grid, use_cb=True)
        sig, dln_sig_dlnM = sigma_R_and_dln_sigma_dlnM(r_lag, grid, use_cb=True)
        sig_ref = sigma_R(r_lag, grid, use_cb=True)
        npt.assert_allclose(sig, sig_ref, rtol=1.0e-15, atol=0.0)
        assert bool(jnp.all(dln_sig_dlnM < 0.0))

        # M -> M * exp(+-eps) corresponds to R -> R * exp(+-eps / 3)
        sig_p = sigma_R(r_lag * math.exp(eps / 3.0), grid, use_cb=True)
        sig_m = sigma_R(r_lag * math.exp(-eps / 3.0), grid, use_cb=True)
        fd_1d = (jnp.log(sig_p) - jnp.log(sig_m)) / (2.0 * eps)
        npt.assert_allclose(dln_sig_dlnM, fd_1d, rtol=1.0e-8, atol=1.0e-10)

        # 2D Eulerian/comoving radius R_200c(Mh, z)
        r_2d = r_delta(grid, delta_h=200.0, comoving_radius=True)
        sig_2d, dln_2d = sigma_R_and_dln_sigma_dlnM(r_2d, grid, use_cb=True)
        npt.assert_allclose(sig_2d, sigma_R(r_2d, grid, use_cb=True), rtol=1.0e-15)
        sig_2d_p = sigma_R(r_2d * math.exp(eps / 3.0), grid, use_cb=True)
        sig_2d_m = sigma_R(r_2d * math.exp(-eps / 3.0), grid, use_cb=True)
        fd_2d = (jnp.log(sig_2d_p) - jnp.log(sig_2d_m)) / (2.0 * eps)
        npt.assert_allclose(dln_2d, fd_2d, rtol=1.0e-8, atol=1.0e-10)

    @pytest.mark.parametrize("n_slope", [-2.0, -1.5, -1.0])
    def test_sigma_R_and_dln_sigma_dlnM_analytic_power_law_and_quad(self, n_slope):
        """For P(k) = A k^n (-3 < n < 1), exact analytic d ln sigma / d ln M = -(n+3)/6."""
        amplitude = 1.0e4
        grid, radii = _make_power_law_grid(n_slope=n_slope, amplitude=amplitude)
        r_lag = lagrangian_radius(grid, use_cb=True)
        npt.assert_allclose(r_lag, radii, rtol=1.0e-14)

        sig, dln_sig_dlnM = sigma_R_and_dln_sigma_dlnM(r_lag, grid, use_cb=True)

        # Exact analytic logarithmic mass derivative: -(n + 3) / 6
        exact_slope = -(n_slope + 3.0) / 6.0
        npt.assert_allclose(dln_sig_dlnM, exact_slope, rtol=1.0e-4, atol=1.0e-5)

        # Independent scipy.integrate.quad check of sigma(R, z=0.1) (growth=1.0)
        # Integral in x = k R over [k_min*R, k_max*R]:
        #   sigma^2(R) = (A / (2 pi^2)) * R^{-(n+3)} * int dx x^{n+2} W^2(x)
        def _w_scalar(x: float) -> float:
            if x < 1.0e-3:
                return 1.0 - (x * x) / 10.0 + (x**4) / 280.0
            return 3.0 * (math.sin(x) - x * math.cos(x)) / (x**3)

        # Integrate in u = ln(x) across piecewise intervals for high precision
        def _integrand_lnx(u: float) -> float:
            x = math.exp(u)
            return (x ** (n_slope + 3.0)) * (_w_scalar(x) ** 2)

        R_mid = float(radii[1])  # R = 1.0 Mpc
        lnx_lo = math.log(float(grid.k[0]) * R_mid)
        lnx_hi = math.log(float(grid.k[-1]) * R_mid)
        # Split around oscillations near x ~ 1..100 for tight quad accuracy
        breaks = [lnx_lo, math.log(1.0), math.log(10.0), math.log(100.0), lnx_hi]
        total_int = 0.0
        for a, b in zip(breaks[:-1], breaks[1:]):
            val, _ = scipy_quad(_integrand_lnx, a, b, epsabs=0.0, epsrel=1.0e-9, limit=400)
            total_int += val

        sig_quad = math.sqrt(
            (amplitude / (2.0 * math.pi * math.pi)) * (R_mid ** (-(n_slope + 3.0))) * total_int
        )
        npt.assert_allclose(float(sig[1, 0]), sig_quad, rtol=1.0e-5)

    def test_sigma_R_and_dln_sigma_dlnM_zero_and_nan_guards(self):
        grid, radii = _make_power_law_grid(n_slope=-1.0, nk=101)
        zero_grid = grid.with_overrides(
            pk_grid=jnp.zeros_like(grid.pk_grid),
            pk_cb_grid=jnp.zeros_like(grid.pk_cb_grid),
        )
        sig0, slope0 = sigma_R_and_dln_sigma_dlnM(radii, zero_grid, use_cb=True)
        npt.assert_array_equal(np.asarray(sig0), np.zeros_like(sig0))
        npt.assert_array_equal(np.asarray(slope0), np.zeros_like(slope0))

        pk_nan = grid.pk_cb_grid.at[5, 1].set(jnp.nan)
        nan_grid = grid.with_overrides(pk_cb_grid=pk_nan)
        sig_n, slope_n = sigma_R_and_dln_sigma_dlnM(radii, nan_grid, use_cb=True)
        assert bool(jnp.all(jnp.isnan(sig_n[:, 1])))
        assert bool(jnp.all(jnp.isnan(slope_n[:, 1])))
        assert bool(jnp.all(jnp.isfinite(sig_n[:, 0])))
        assert bool(jnp.all(jnp.isfinite(slope_n[:, 0])))


# =============================================================================
# 2. tinker08_multiplicity & tinker08_hmf
# =============================================================================
class TestTinker08MultiplicityAndHMF:
    """Table 2 knots, C^2 spline AD, boundary stress, h-invariance, Phase-2 AD."""

    def test_tinker08_table2_all_9_knots_and_scipy_natural_spline_parity(self):
        sigmas = np.array([0.4, 1.0, 2.5], dtype=np.float64)[:, None]
        zs = np.array([0.0, 0.7, 2.0], dtype=np.float64)[None, :]

        for delta_knot, (A0, a0, b0, c0) in _TINKER08_REF_TABLE2.items():
            ref = _ref_tinker08_f_exact(sigmas, zs, delta_knot, A0, a0, b0, c0)

            # Direct delta_wrt="mean"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                got_mean = np.asarray(
                    tinker08_multiplicity(
                        sigmas, zs, delta_h=delta_knot, delta_wrt="mean"
                    )
                )
            npt.assert_allclose(got_mean, ref, rtol=1.0e-13, atol=1.0e-15)

            # Via delta_wrt="crit" with Om_z = 200.0 / delta_knot
            om_z = np.full(zs.shape[1], 200.0 / delta_knot, dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                got_crit = np.asarray(
                    tinker08_multiplicity(
                        sigmas,
                        zs.ravel(),
                        delta_h=200.0,
                        delta_wrt="crit",
                        Om_z=om_z,
                    )
                )
            npt.assert_allclose(got_crit, ref, rtol=1.0e-13, atol=1.0e-15)

        # Off-knot comparison against independent SciPy natural cubic spline
        knots = np.array(sorted(_TINKER08_REF_TABLE2.keys()), dtype=np.float64)
        log10_knots = np.log10(knots)
        splines = {
            idx: CubicSpline(
                log10_knots,
                [_TINKER08_REF_TABLE2[d][idx] for d in knots],
                bc_type="natural",
            )
            for idx in range(4)
        }
        for delta_mid in (250.0, 500.0, 1000.0, 2000.0, 2800.0):
            l10 = math.log10(delta_mid)
            A0, a0, b0, c0 = (float(splines[i](l10)) for i in range(4))
            ref_mid = _ref_tinker08_f_exact(sigmas, zs, delta_mid, A0, a0, b0, c0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                got_mid = np.asarray(
                    tinker08_multiplicity(
                        sigmas, zs, delta_h=delta_mid, delta_wrt="mean"
                    )
                )
            npt.assert_allclose(got_mid, ref_mid, rtol=1.0e-13, atol=1.0e-15)

    def test_tinker08_c2_spline_smoothness_and_grad_hessian_vs_fd(self):
        # Verify C^0, C^1, C^2 continuity across every interior Table 2 knot
        def f_of_om(om_val):
            return tinker08_multiplicity(
                jnp.float64(1.1),
                jnp.float64(0.8),
                delta_h=200.0,
                delta_wrt="crit",
                Om_z=om_val,
                _warn_interp=False,
            )

        f_jit = jax.jit(f_of_om)
        g_jit = jax.jit(jax.grad(f_of_om))
        h_jit = jax.jit(jax.grad(jax.grad(f_of_om)))

        interior_knots = (300.0, 400.0, 600.0, 800.0, 1200.0, 1600.0, 2400.0)
        for d_knot in interior_knots:
            om_knot = 200.0 / d_knot
            eps = 1.0e-7 * om_knot
            om_lo = jnp.float64(om_knot - eps)
            om_hi = jnp.float64(om_knot + eps)

            npt.assert_allclose(float(f_jit(om_lo)), float(f_jit(om_hi)), rtol=1.0e-6)
            npt.assert_allclose(float(g_jit(om_lo)), float(g_jit(om_hi)), rtol=1.0e-5)
            # 2nd derivative of a natural cubic spline is C^0 (piecewise linear),
            # so left/right limits match across each knot to O(eps / knot_width).
            npt.assert_allclose(
                float(h_jit(om_lo)), float(h_jit(om_hi)), rtol=1.0e-4, atol=1.0e-6
            )

        # Full 3D jax.grad and 3x3 jax.hessian w.r.t. (sigma, z, Om_z) vs central FD
        def f_vec(theta):
            sig_v, z_v, om_v = theta[0], theta[1], theta[2]
            return tinker08_multiplicity(
                sig_v,
                z_v,
                delta_h=200.0,
                delta_wrt="crit",
                Om_z=om_v,
                _warn_interp=False,
            )

        theta0 = jnp.array([1.15, 0.75, 0.45], dtype=jnp.float64)  # Delta_m ~ 444.4
        grad_ad = np.asarray(jax.jit(jax.grad(f_vec))(theta0))
        hess_ad = np.asarray(jax.jit(jax.hessian(f_vec))(theta0))
        assert np.all(np.isfinite(grad_ad))
        assert np.all(np.isfinite(hess_ad))
        npt.assert_allclose(hess_ad, hess_ad.T, rtol=1.0e-14, atol=1.0e-15)

        f_vec_jit = jax.jit(f_vec)
        eps_g = 1.0e-6
        grad_fd = np.zeros(3, dtype=np.float64)
        for i in range(3):
            e = np.zeros(3, dtype=np.float64)
            e[i] = eps_g
            grad_fd[i] = (
                float(f_vec_jit(theta0 + e)) - float(f_vec_jit(theta0 - e))
            ) / (2.0 * eps_g)
        npt.assert_allclose(grad_ad, grad_fd, rtol=1.0e-8, atol=1.0e-10)

        eps_h = 1.0e-4
        hess_fd = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            ei = np.zeros(3, dtype=np.float64)
            ei[i] = eps_h
            for j in range(3):
                ej = np.zeros(3, dtype=np.float64)
                ej[j] = eps_h
                hess_fd[i, j] = (
                    float(f_vec_jit(theta0 + ei + ej))
                    - float(f_vec_jit(theta0 + ei - ej))
                    - float(f_vec_jit(theta0 - ei + ej))
                    + float(f_vec_jit(theta0 - ei - ej))
                ) / (4.0 * eps_h * eps_h)
        npt.assert_allclose(hess_ad, hess_fd, rtol=1.0e-5, atol=1.0e-7)

    def test_tinker08_extreme_boundaries_and_grad_safety(self):
        z0 = jnp.float64(0.5)
        A_expected = 0.186 * ((1.0 + 0.5) ** (-0.14))

        # Probe full sigma stress vector
        sig_probe = jnp.array(
            [1.0e-10, 1.0e-3, 1.0, 1.0e3, 0.0, jnp.inf, -1.0, jnp.nan],
            dtype=jnp.float64,
        )
        f_out = np.asarray(
            tinker08_multiplicity(sig_probe, z0, delta_h=200.0, delta_wrt="mean")
        )
        # No inf*0 = NaN at tiny sigma; exact 0 at sigma=0; exact A(z) at +inf
        assert f_out[0] == 0.0
        assert np.isfinite(f_out[1]) and f_out[1] >= 0.0
        assert np.isfinite(f_out[2]) and f_out[2] > 0.0
        assert np.isfinite(f_out[3]) and f_out[3] > 0.0
        assert f_out[4] == 0.0
        npt.assert_allclose(f_out[5], A_expected, rtol=1.0e-14)
        assert np.isnan(f_out[6])
        assert np.isnan(f_out[7])

        # Finite gradients on all valid sigma inputs including 1e-10, 1e-3, 1, 1e3, 0, inf
        df_dsig = jax.jit(
            jax.grad(
                lambda s: tinker08_multiplicity(
                    s, z0, delta_h=200.0, delta_wrt="mean", _warn_interp=False
                )
            )
        )
        for s_val in (1.0e-10, 1.0e-3, 1.0, 1.0e3, 0.0, math.inf):
            g_val = float(df_dsig(jnp.float64(s_val)))
            assert math.isfinite(g_val), f"Non-finite grad at sigma={s_val}: {g_val}"
        assert float(df_dsig(jnp.float64(1.0e-10))) == 0.0
        assert float(df_dsig(jnp.float64(0.0))) == 0.0

        # Delta_m <= 75 yields NaN cleanly without contaminating valid siblings
        for bad_delta in (75.0, 50.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                f_bad = np.asarray(
                    tinker08_multiplicity(
                        jnp.float64(1.0), z0, delta_h=bad_delta, delta_wrt="mean"
                    )
                )
            assert np.isnan(f_bad)

        om_batch = jnp.array([0.5, 200.0 / 75.0, 4.0, jnp.nan], dtype=jnp.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            f_om = np.asarray(
                tinker08_multiplicity(
                    jnp.ones(4),
                    jnp.full(4, 0.5),
                    delta_h=200.0,
                    delta_wrt="crit",
                    Om_z=om_batch,
                )
            )
        assert np.isfinite(f_om[0]) and f_om[0] > 0.0
        assert np.all(np.isnan(f_om[1:]))

        # Valid-slice gradient with bad Delta_m siblings must stay finite
        def valid_om_loss(om_arr):
            vals = tinker08_multiplicity(
                jnp.ones(4),
                jnp.full(4, 0.5),
                delta_h=200.0,
                delta_wrt="crit",
                Om_z=om_arr,
                _warn_interp=False,
            )
            return vals[0]

        g_om = np.asarray(jax.grad(valid_om_loss)(jnp.array([0.5, 200.0 / 75.0, 4.0, 0.4])))
        assert np.all(np.isfinite(g_om))
        assert g_om[0] != 0.0

        # z <= -1 yields NaN cleanly; valid z >= 0 unaffected
        z_batch = jnp.array([-1.0, -1.5, jnp.nan, 0.0, 1.0], dtype=jnp.float64)
        f_z = np.asarray(
            tinker08_multiplicity(
                jnp.ones(5), z_batch, delta_h=200.0, delta_wrt="mean"
            )
        )
        assert np.all(np.isnan(f_z[:3]))
        assert np.all(np.isfinite(f_z[3:])) and np.all(f_z[3:] > 0.0)

        def valid_z_loss(z_arr):
            vals = tinker08_multiplicity(
                jnp.ones(4), z_arr, delta_h=200.0, delta_wrt="mean", _warn_interp=False
            )
            return vals[2] + vals[3]

        g_z = np.asarray(jax.grad(valid_z_loss)(jnp.array([-1.0, -1.5, 0.0, 1.0])))
        assert np.all(np.isfinite(g_z))

        # Clamping outside [200, 3200] emits UserWarning and matches boundary Table 2 values
        with warnings.catch_warnings(record=True) as rec_low:
            warnings.simplefilter("always", UserWarning)
            f_low = float(
                tinker08_multiplicity(1.0, 0.5, delta_h=100.0, delta_wrt="mean")
            )
        assert any(
            "outside the calibrated Table 2 domain" in str(w.message) for w in rec_low
        )
        npt.assert_allclose(
            f_low,
            float(_ref_tinker08_f_exact(np.array(1.0), np.array(0.5), 100.0, *_TINKER08_REF_TABLE2[200.0])),
            rtol=1.0e-13,
        )
        with warnings.catch_warnings(record=True) as rec_high:
            warnings.simplefilter("always", UserWarning)
            f_high = float(
                tinker08_multiplicity(1.0, 0.5, delta_h=5000.0, delta_wrt="mean")
            )
        assert any(
            "outside the calibrated Table 2 domain" in str(w.message) for w in rec_high
        )
        npt.assert_allclose(
            f_high,
            float(_ref_tinker08_f_exact(np.array(1.0), np.array(0.5), 5000.0, *_TINKER08_REF_TABLE2[3200.0])),
            rtol=1.0e-13,
        )

    def test_strict_little_h_invariance_cosmology_and_halo(self, camb_grids):
        c_phys = camb_grids["c06"]
        c_h = camb_grids["c06_h"]
        g_phys = camb_grids["g06"]
        g_h = camb_grids["g06_h"]
        h = c_phys.h
        h3 = h**3

        # Cosmology grids: P_h = P_phys * h^3, HMF_h = HMF_phys / h^3, dlnpk_dlnk invariant
        npt.assert_allclose(c_h.pk_grid / h3, c_phys.pk_grid, rtol=1.0e-13, atol=0.0)
        npt.assert_allclose(c_h.pk_cb_grid / h3, c_phys.pk_cb_grid, rtol=1.0e-13, atol=0.0)
        npt.assert_allclose(c_h.dlnpk_dlnk, c_phys.dlnpk_dlnk, rtol=1.0e-13, atol=1.0e-13)
        npt.assert_allclose(c_h.hmf_grid * h3, c_phys.hmf_grid, rtol=1.0e-13, atol=0.0)

        # Pure-JAX sigma_R_and_dln_sigma_dlnM and tinker08_hmf
        for use_cb in (True, False):
            r_phys = lagrangian_radius(g_phys, use_cb=use_cb)
            r_h = lagrangian_radius(g_h, use_cb=use_cb)
            npt.assert_allclose(r_h / h, r_phys, rtol=1.0e-14, atol=0.0)

            sig_phys, slope_phys = sigma_R_and_dln_sigma_dlnM(
                r_phys, g_phys, use_cb=use_cb
            )
            sig_h, slope_h = sigma_R_and_dln_sigma_dlnM(r_h, g_h, use_cb=use_cb)
            npt.assert_allclose(sig_h, sig_phys, rtol=1.0e-13, atol=0.0)
            npt.assert_allclose(slope_h, slope_phys, rtol=1.0e-13, atol=0.0)

            for delta_wrt in ("mean", "crit"):
                hmf_phys = tinker08_hmf(
                    g_phys,
                    delta_h=200.0,
                    delta_wrt=delta_wrt,
                    use_cb=use_cb,
                    _warn_interp=False,
                )
                hmf_h = tinker08_hmf(
                    g_h,
                    delta_h=200.0,
                    delta_wrt=delta_wrt,
                    use_cb=use_cb,
                    _warn_interp=False,
                )
                npt.assert_allclose(hmf_h * h3, hmf_phys, rtol=1.0e-13, atol=0.0)

    def test_tinker08_hmf_phase2_gradients_vs_fd(self, camb_grids):
        grid = camb_grids["g06"]
        # Use a smooth scalar loss over a physical sub-range of masses where HMF > 0
        # Weight by log(HMF) to probe sensitivity across all mass decades evenly
        m_slice = slice(0, 81)  # 1e10 .. 1e14 Msun

        # 1. Gradient w.r.t. pk_cb_grid
        def loss_pk(pk_cb):
            g_mod = grid.with_overrides(pk_cb_grid=pk_cb)
            hmf = tinker08_hmf(g_mod, delta_h=200.0, delta_wrt="mean", use_cb=True)
            return jnp.mean(jnp.log(hmf[m_slice, :]))

        grad_pk = np.asarray(jax.jit(jax.grad(loss_pk))(grid.pk_cb_grid))
        assert grad_pk.shape == grid.pk_cb_grid.shape
        assert np.all(np.isfinite(grad_pk))

        # Directional derivative check + individual element FD checks
        rng = np.random.default_rng(42)
        direction = jnp.asarray(
            rng.normal(size=grid.pk_cb_grid.shape) * np.asarray(grid.pk_cb_grid),
            dtype=jnp.float64,
        )
        eps_dir = 1.0e-5
        loss_pk_jit = jax.jit(loss_pk)
        dir_fd = (
            float(loss_pk_jit(grid.pk_cb_grid + eps_dir * direction))
            - float(loss_pk_jit(grid.pk_cb_grid - eps_dir * direction))
        ) / (2.0 * eps_dir)
        dir_ad = float(jnp.vdot(grad_pk, direction))
        npt.assert_allclose(dir_ad, dir_fd, rtol=1.0e-7)

        for ik, iz in ((20, 0), (60, 1), (90, 2)):
            step = 1.0e-5 * float(grid.pk_cb_grid[ik, iz])
            pk_p = grid.pk_cb_grid.at[ik, iz].add(step)
            pk_m = grid.pk_cb_grid.at[ik, iz].add(-step)
            fd_elem = (float(loss_pk_jit(pk_p)) - float(loss_pk_jit(pk_m))) / (
                2.0 * step
            )
            npt.assert_allclose(grad_pk[ik, iz], fd_elem, rtol=1.0e-7, atol=1.0e-12)

        # 2. Gradient w.r.t. mean_cb_density0 (both explicit prefactor & implicit R_L)
        def loss_rho(rho_cb0):
            g_mod = grid.with_overrides(mean_cb_density0=rho_cb0)
            hmf = tinker08_hmf(g_mod, delta_h=200.0, delta_wrt="mean", use_cb=True)
            return jnp.mean(jnp.log(hmf[m_slice, :]))

        grad_rho = float(jax.jit(jax.grad(loss_rho))(grid.mean_cb_density0))
        assert math.isfinite(grad_rho) and grad_rho != 0.0
        step_rho = 1.0e-5 * float(grid.mean_cb_density0)
        loss_rho_jit = jax.jit(loss_rho)
        fd_rho = (
            float(loss_rho_jit(grid.mean_cb_density0 + step_rho))
            - float(loss_rho_jit(grid.mean_cb_density0 - step_rho))
        ) / (2.0 * step_rho)
        npt.assert_allclose(grad_rho, fd_rho, rtol=1.0e-8)

        # 3. Gradient w.r.t. Ocb_z under delta_wrt="crit" (differentiates spline & alpha)
        def loss_ocb(ocb_z):
            g_mod = grid.with_overrides(Ocb_z=ocb_z)
            hmf = tinker08_hmf(
                g_mod,
                delta_h=200.0,
                delta_wrt="crit",
                use_cb=True,
                _warn_interp=False,
            )
            return jnp.mean(jnp.log(hmf[m_slice, :]))

        grad_ocb = np.asarray(jax.jit(jax.grad(loss_ocb))(grid.Ocb_z))
        assert np.all(np.isfinite(grad_ocb))
        loss_ocb_jit = jax.jit(loss_ocb)
        eps_ocb = 1.0e-5
        fd_ocb = np.zeros_like(grad_ocb)
        for iz in range(grid.Nz):
            e = jnp.zeros(grid.Nz, dtype=jnp.float64).at[iz].set(eps_ocb)
            fd_ocb[iz] = (
                float(loss_ocb_jit(grid.Ocb_z + e))
                - float(loss_ocb_jit(grid.Ocb_z - e))
            ) / (2.0 * eps_ocb)
        npt.assert_allclose(grad_ocb, fd_ocb, rtol=1.0e-7)

    def test_tinker08_extreme_small_huge_and_nan_ad_regressions(self):
        """Regression tests for 1st/2nd/3rd fwd/rev AD at tiny/huge sigma & NaN grad."""
        z0 = jnp.float64(0.5)

        def f_sig(s):
            return tinker08_multiplicity(
                s, z0, delta_h=200.0, delta_wrt="mean", _warn_interp=False
            )

        # 1. Small sigma: [1.0, 1e-300, 1e-150, 1e-80, 0.0]
        # 1st/2nd/3rd forward (jvp) and reverse (grad) derivatives must be strictly
        # finite with zero 0 * Inf = NaN leakage.
        sig_vec = jnp.array([1.0, 1.0e-300, 1.0e-150, 1.0e-80, 0.0], dtype=jnp.float64)
        ones_vec = jnp.ones_like(sig_vec)

        def jvp1(x):
            return jax.jvp(f_sig, (x,), (ones_vec,))[1]

        def jvp2(x):
            return jax.jvp(jvp1, (x,), (ones_vec,))[1]

        def jvp3(x):
            return jax.jvp(jvp2, (x,), (ones_vec,))[1]

        fwd_d1 = np.asarray(jax.jit(jvp1)(sig_vec))
        fwd_d2 = np.asarray(jax.jit(jvp2)(sig_vec))
        fwd_d3 = np.asarray(jax.jit(jvp3)(sig_vec))
        for arr in (fwd_d1, fwd_d2, fwd_d3):
            assert np.all(np.isfinite(arr))
            npt.assert_array_equal(arr[1:], np.zeros(4, dtype=np.float64))

        rev_d1_fn = jax.jit(jax.vmap(jax.grad(f_sig)))
        rev_d2_fn = jax.jit(jax.vmap(jax.grad(jax.grad(f_sig))))
        rev_d3_fn = jax.jit(jax.vmap(jax.grad(jax.grad(jax.grad(f_sig)))))
        rev_d1 = np.asarray(rev_d1_fn(sig_vec))
        rev_d2 = np.asarray(rev_d2_fn(sig_vec))
        rev_d3 = np.asarray(rev_d3_fn(sig_vec))
        for fwd, rev in ((fwd_d1, rev_d1), (fwd_d2, rev_d2), (fwd_d3, rev_d3)):
            assert np.all(np.isfinite(rev))
            npt.assert_allclose(rev, fwd, rtol=1.0e-13, atol=1.0e-15)
            npt.assert_array_equal(rev[1:], np.zeros(4, dtype=np.float64))

        # 2. Huge sigma = 1e300, z = 1e300 under delta_wrt="crit" (no sigma / b overflow)
        def f_crit_all(s, z_v, om_v):
            return tinker08_multiplicity(
                s,
                z_v,
                delta_h=200.0,
                delta_wrt="crit",
                Om_z=om_v,
                _warn_interp=False,
            )

        val_huge, (g_s_huge, g_z_huge, g_om_huge) = jax.jit(
            jax.value_and_grad(f_crit_all, argnums=(0, 1, 2))
        )(jnp.float64(1.0e300), jnp.float64(1.0e300), jnp.float64(0.5))
        assert math.isfinite(float(val_huge)) and float(val_huge) >= 0.0
        assert math.isfinite(float(g_s_huge))
        assert math.isfinite(float(g_z_huge))
        assert math.isfinite(float(g_om_huge))

        # 3. NaN gradient propagation (scalar NaN -> grad NaN, not 0.0; zero sibling leak)
        for pname in ("A0", "a0", "b0", "c0"):
            sp_fn = lambda x, _p=pname: _eval_tinker08_spline(x, _p)  # noqa: E731
            g_sp_nan = float(jax.grad(sp_fn)(jnp.float64(jnp.nan)))
            assert math.isnan(g_sp_nan), f"_eval_tinker08_spline({pname}) grad at NaN was {g_sp_nan}"

        sp_batch = jnp.array([math.log10(400.0), jnp.nan], dtype=jnp.float64)
        sp_vals = np.asarray(_eval_tinker08_spline(sp_batch, "A0"))
        assert math.isfinite(sp_vals[0]) and math.isnan(sp_vals[1])
        sp_d1_ref = float(
            jax.grad(lambda x: _eval_tinker08_spline(x, "A0"))(
                jnp.float64(math.log10(400.0))
            )
        )
        g_sp_vmap = np.asarray(
            jax.vmap(jax.grad(lambda x: _eval_tinker08_spline(x, "A0")))(sp_batch)
        )
        assert math.isfinite(g_sp_vmap[0]) and math.isnan(g_sp_vmap[1])
        npt.assert_allclose(g_sp_vmap[0], sp_d1_ref, rtol=1.0e-14)
        g_sp_slice = np.asarray(
            jax.grad(lambda x: _eval_tinker08_spline(x, "A0")[0])(sp_batch)
        )
        assert math.isfinite(g_sp_slice[0]) and g_sp_slice[0] != 0.0
        npt.assert_allclose(g_sp_slice[0], sp_d1_ref, rtol=1.0e-14)

        # Scalar NaN gradients on tinker08_multiplicity w.r.t. sigma, z, and Om_z
        assert math.isnan(float(jax.grad(f_sig)(jnp.float64(jnp.nan))))
        assert math.isnan(
            float(
                jax.grad(
                    lambda zv: tinker08_multiplicity(
                        jnp.float64(1.0), zv, _warn_interp=False
                    )
                )(jnp.float64(jnp.nan))
            )
        )
        assert math.isnan(
            float(
                jax.grad(
                    lambda omv: f_crit_all(
                        jnp.float64(1.0), jnp.float64(0.5), omv
                    )
                )(jnp.float64(jnp.nan))
            )
        )

        # Vectorized [1.0, NaN] keeps index 0 finite with zero cross-element NaN leak
        sig_nan_vec = jnp.array([1.0, jnp.nan], dtype=jnp.float64)
        vmap_g = np.asarray(rev_d1_fn(sig_nan_vec))
        assert math.isfinite(vmap_g[0]) and math.isnan(vmap_g[1])
        npt.assert_allclose(vmap_g[0], fwd_d1[0], rtol=1.0e-14)

        slice_g = np.asarray(jax.grad(lambda s: f_sig(s)[0])(sig_nan_vec))
        assert math.isfinite(slice_g[0]) and slice_g[0] != 0.0
        npt.assert_allclose(slice_g[0], fwd_d1[0], rtol=1.0e-14)


# =============================================================================
# 3. Massive-neutrino physics (Castorina+2014 / Costanzi+2013 & Direct CAMB)
# =============================================================================
class TestMassiveNeutrinoPhysicsAndCAMB:
    """CAMB vs Astropy background, P_cb/P_mm limits, 2D dlnpk_dlnk, Castorina+14."""

    def test_camb_vs_astropy_planck18_background(self, camb_grids):
        c06 = camb_grids["c06"]
        zs = camb_grids["zs"]

        # H(z), chi(z), rho_crit(z) vs Astropy Planck18
        H_astro = Planck18.H(zs).to_value(u.km / u.s / u.Mpc)
        chi_astro = Planck18.comoving_distance(zs).to_value(u.Mpc)
        rho_c_astro = Planck18.critical_density(zs).to_value(u.Msun / u.Mpc**3)

        npt.assert_allclose(c06.Hz, H_astro, rtol=1.0e-4)
        npt.assert_allclose(c06.chi, chi_astro, rtol=1.0e-4)
        npt.assert_allclose(c06.rho_crit, rho_c_astro, rtol=1.0e-4)

        # Density parameter decomposition:
        # Astropy Planck18.Om0 = Ob0 + Odm0 = Ocb0 (excludes massive neutrinos!)
        npt.assert_allclose(c06.Ocb0, float(Planck18.Om0), rtol=1.0e-11)
        npt.assert_allclose(c06.Om0, c06.Ocb0 + c06.Onu0, rtol=1.0e-14)
        npt.assert_allclose(c06.Om_z, c06.Ocb_z + c06.Onu_z, rtol=1.0e-14)
        assert c06.Onu0 > 0.0
        assert c06.Om0 > float(Planck18.Om0)

        # Analytic neutrino density check: Omega_nu,0 ~ sum(m_nu) / (93.14 * h^2 eV)
        onu0_analytic = 0.06 / (93.14 * (c06.h**2))
        npt.assert_allclose(c06.Onu0, onu0_analytic, rtol=1.0e-2)

        # Dark energy density & spatial flatness
        npt.assert_allclose(c06.Ode0, float(Planck18.Ode0), rtol=1.0e-4)
        assert abs((c06.Om0 + c06.Ode0) - 1.0) < 1.0e-3

    @pytest.mark.parametrize("key,mnu_ev", [("c06", 0.06), ("c30", 0.30)])
    def test_pk_cb_over_pk_mm_asymptotic_limits(self, camb_grids, key, mnu_ev):
        """P_cb / P_mm -> 1 for k << k_fs and -> (1 - f_nu)^{-2} for k >> k_fs."""
        cosmo = camb_grids[key]
        npt.assert_allclose(cosmo.mnu, mnu_ev, rtol=1.0e-12)

        ratio = cosmo.pk_cb_grid / cosmo.pk_grid  # (Nk, Nz)
        f_nu_z = cosmo.Onu_z / cosmo.Om_z  # (Nz,)
        expected_high_k = (1.0 - f_nu_z) ** (-2.0)

        # Large-scale limit (k = 1e-4 Mpc^-1 << k_fs): neutrinos cluster with CDM+baryons
        npt.assert_allclose(ratio[0, :], 1.0, rtol=5.0e-4, atol=5.0e-4)

        # Small-scale limit (k = 10 Mpc^-1 >> k_fs): neutrinos free-stream (delta_nu -> 0)
        # => delta_m = (1 - f_nu) delta_cb => P_cb / P_mm = (1 - f_nu)^(-2)
        npt.assert_allclose(ratio[-1, :], expected_high_k, rtol=5.0e-4)

        # Ratio is strictly > 1 on halo/small scales (k >= 0.1 Mpc^-1)
        small_scales = cosmo.k >= 0.1
        assert np.all(ratio[small_scales, :] > 1.0)

    def test_pk_cb_boost_increases_with_mnu(self, camb_grids):
        r06 = camb_grids["c06"].pk_cb_grid[-1, :] / camb_grids["c06"].pk_grid[-1, :]
        r30 = camb_grids["c30"].pk_cb_grid[-1, :] / camb_grids["c30"].pk_grid[-1, :]
        assert np.all(r30 > r06)
        assert np.all(r30 > 1.04)  # ~4.6% boost at 0.30 eV
        assert np.all((r06 > 1.008) & (r06 < 1.011))  # ~0.9% boost at 0.06 eV

    def test_2d_dlnpk_dlnk_scale_dependent_growth(self, camb_grids):
        """2D dlnpk_dlnk captures scale-dependent sub-horizon neutrino free-streaming growth."""
        zs = camb_grids["zs"]
        ks = camb_grids["ks"]
        sub_horizon = ks >= 1.0e-2  # isolate sub-horizon free-streaming from GR horizon terms

        for key in ("c00", "c06", "c30"):
            cosmo = camb_grids[key]
            assert cosmo.dlnpk_dlnk.shape == (ks.size, zs.size)
            assert np.all(np.isfinite(cosmo.dlnpk_dlnk))

        spread_00 = float(
            np.max(
                np.abs(
                    camb_grids["c00"].dlnpk_dlnk[sub_horizon, 0]
                    - camb_grids["c00"].dlnpk_dlnk[sub_horizon, -1]
                )
            )
        )
        spread_06 = float(
            np.max(
                np.abs(
                    camb_grids["c06"].dlnpk_dlnk[sub_horizon, 0]
                    - camb_grids["c06"].dlnpk_dlnk[sub_horizon, -1]
                )
            )
        )
        spread_30 = float(
            np.max(
                np.abs(
                    camb_grids["c30"].dlnpk_dlnk[sub_horizon, 0]
                    - camb_grids["c30"].dlnpk_dlnk[sub_horizon, -1]
                )
            )
        )
        # Massless LCDM has virtually scale-independent sub-horizon growth (~1e-5);
        # massive neutrinos induce O(1e-3 .. 7e-3) scale-dependent slope evolution.
        assert spread_00 < 1.0e-4
        assert spread_06 > 50.0 * spread_00
        assert spread_30 > 200.0 * spread_00
        assert spread_30 > 3.0 * spread_06

    def test_2d_dlnpk_dlnk_matches_camb_fd(self, camb_grids):
        """Cosmology.dlnpk_dlnk (CAMB analytic RectBivariateSpline dy=1) matches FD < 1e-5."""
        zs = camb_grids["zs"]
        ks = camb_grids["ks"]
        eps = 1.0e-4

        for key in ("c00", "c06", "c30"):
            cosmo = camb_grids[key]
            var = "delta_nonu" if cosmo.mnu > 0.0 else "delta_tot"
            pk_interp = cosmo.camb_results.get_matter_power_interpolator(
                nonlinear=False,
                hubble_units=False,
                k_hunit=False,
                var1=var,
                var2=var,
                extrap_kmax=1.0e4,
                return_z_k=False,
            )
            pk_p = np.atleast_2d(pk_interp.P(zs, ks * math.exp(eps))).T
            pk_m = np.atleast_2d(pk_interp.P(zs, ks * math.exp(-eps))).T
            dlnp_fd = (np.log(pk_p) - np.log(pk_m)) / (2.0 * eps)

            npt.assert_allclose(cosmo.dlnpk_dlnk, dlnp_fd, rtol=1.0e-5, atol=1.0e-5)

    def test_use_cb_bit_identical_when_massless_and_castorina14_direction_when_massive(
        self, camb_grids
    ):
        # 1. Massless neutrinos (mnu == 0): use_cb=True and use_cb=False MUST be bit-identical
        c00 = camb_grids["c00"]
        g00 = camb_grids["g00"]
        assert c00.mnu == 0.0
        assert c00.Onu0 == 0.0
        assert c00.Ocb0 == c00.Om0
        assert c00.mean_cb_density0 == c00.mean_density0
        npt.assert_array_equal(c00.pk_cb_grid, c00.pk_grid)

        npt.assert_array_equal(
            np.asarray(lagrangian_radius(g00, use_cb=True)),
            np.asarray(lagrangian_radius(g00, use_cb=False)),
        )
        r_lag0 = lagrangian_radius(g00, use_cb=True)
        npt.assert_array_equal(
            np.asarray(sigma_R(r_lag0, g00, use_cb=True)),
            np.asarray(sigma_R(r_lag0, g00, use_cb=False)),
        )
        sig_t, slp_t = sigma_R_and_dln_sigma_dlnM(r_lag0, g00, use_cb=True)
        sig_f, slp_f = sigma_R_and_dln_sigma_dlnM(r_lag0, g00, use_cb=False)
        npt.assert_array_equal(np.asarray(sig_t), np.asarray(sig_f))
        npt.assert_array_equal(np.asarray(slp_t), np.asarray(slp_f))
        npt.assert_array_equal(
            np.asarray(peak_height_nu(g00, use_cb=True)),
            np.asarray(peak_height_nu(g00, use_cb=False)),
        )
        npt.assert_array_equal(
            np.asarray(tinker08_hmf(g00, use_cb=True)),
            np.asarray(tinker08_hmf(g00, use_cb=False)),
        )
        npt.assert_array_equal(
            np.asarray(diemer_kravtsov_concentration(g00, use_cb=True)),
            np.asarray(diemer_kravtsov_concentration(g00, use_cb=False)),
        )
        st_t = compute_halo_structure(g00, use_cb=True)
        st_f = compute_halo_structure(g00, use_cb=False)
        for field in ("r_delta", "c", "r_s", "nu", "b_h"):
            npt.assert_array_equal(
                np.asarray(getattr(st_t, field)), np.asarray(getattr(st_f, field))
            )

        # 2. Massive neutrinos (mnu > 0): Castorina+2014 / Costanzi+2013 physical signs
        shifts = {}
        for key in ("g06", "g30"):
            g = camb_grids[key]
            r_cb = np.asarray(lagrangian_radius(g, use_cb=True))
            r_mm = np.asarray(lagrangian_radius(g, use_cb=False))
            f_nu0 = float(g.Onu0 / g.Om0)
            npt.assert_allclose(r_cb / r_mm, (1.0 - f_nu0) ** (-1.0 / 3.0), rtol=1.0e-14)

            sig_cb = np.asarray(sigma_R(r_cb, g, use_cb=True))
            sig_mm = np.asarray(sigma_R(r_mm, g, use_cb=False))
            # P_cb boost outweighs slight R_L increase => sigma_cb > sigma_mm
            assert np.all(sig_cb > sig_mm)

            st_cb = compute_halo_structure(g, use_cb=True)
            st_mm = compute_halo_structure(g, use_cb=False)
            assert np.all(np.asarray(st_cb.nu) < np.asarray(st_mm.nu))

            # Massive halos (Mh >= 1e12 Msun): lower nu_cb => lower b_cb
            hi_bias = np.asarray(g.Mh) >= 1.0e12
            assert np.all(np.asarray(st_cb.b_h)[hi_bias, :] < np.asarray(st_mm.b_h)[hi_bias, :])

            # Exponential high-mass tail (Mh >= 1e14 Msun): higher sigma_cb => higher HMF_cb
            hmf_cb = np.asarray(tinker08_hmf(g, use_cb=True))
            hmf_mm = np.asarray(tinker08_hmf(g, use_cb=False))
            hi_mass = np.asarray(g.Mh) >= 1.0e14
            assert np.all(hmf_cb[hi_mass, :] > hmf_mm[hi_mass, :])

            shifts[key] = {
                "hmf_ratio_max": float(np.mean(hmf_cb[-1, :] / hmf_mm[-1, :])),
                "bias_frac_drop": float(
                    np.mean(1.0 - np.asarray(st_cb.b_h)[-1, :] / np.asarray(st_mm.b_h)[-1, :])
                ),
            }

        # Larger mnu produces strictly larger Castorina+2014 shifts
        assert shifts["g30"]["hmf_ratio_max"] > shifts["g06"]["hmf_ratio_max"] > 1.0
        assert shifts["g30"]["bias_frac_drop"] > shifts["g06"]["bias_frac_drop"] > 0.0

    def test_custom_bh_propagation_effective_galaxy_bias_and_grad(self, camb_grids):
        grid = camb_grids["g06"]
        hod_params = dict(ZHENG05_HOD_SPEC.defaults())
        occ = evaluate_hod("Zheng05", grid, hod_params)

        st_default = compute_halo_structure(grid, use_cb=True)
        b_eff_default = effective_galaxy_bias(grid, st_default, occ)

        # 1. Constant custom b_h = b0 => effective_galaxy_bias == b0 identically
        b0 = 2.345
        const_bh = jnp.full((grid.NMh, grid.Nz), b0, dtype=jnp.float64)
        st_const = compute_halo_structure(grid, use_cb=True, b_h=const_bh)
        npt.assert_array_equal(np.asarray(st_const.b_h), np.asarray(const_bh))
        for field in ("r_delta", "c", "r_s", "nu"):
            npt.assert_array_equal(
                np.asarray(getattr(st_const, field)),
                np.asarray(getattr(st_default, field)),
            )
        npt.assert_allclose(
            np.asarray(effective_galaxy_bias(grid, st_const, occ)),
            b0,
            rtol=1.0e-14,
        )
        npt.assert_allclose(
            np.asarray(galaxy_summary(grid, st_const, occ).b_eff),
            b0,
            rtol=1.0e-14,
        )

        # 2. Linear scaling of custom b_h scales b_eff linearly
        scale_factor = 1.75
        st_scaled = compute_halo_structure(
            grid, use_cb=True, b_h=scale_factor * st_default.b_h
        )
        npt.assert_allclose(
            np.asarray(effective_galaxy_bias(grid, st_scaled, occ)),
            scale_factor * np.asarray(b_eff_default),
            rtol=1.0e-14,
        )

        # 3. Exact jax.grad w.r.t. custom b_h array vs exact analytic derivative & central FD
        def sum_beff_of_bh(bh_arr):
            st = compute_halo_structure(grid, use_cb=True, b_h=bh_arr)
            return jnp.sum(effective_galaxy_bias(grid, st, occ))

        grad_bh = np.asarray(jax.jit(jax.grad(sum_beff_of_bh))(st_default.b_h))
        assert grad_bh.shape == (grid.NMh, grid.Nz)
        assert np.all(np.isfinite(grad_bh))

        # Exact analytic gradient: d(sum_z b_eff(z)) / d b_h(m, z)
        # = w_log10Mh[m] * hmf_grid[m, z] * ntot[m, z] / nbar_g[z]
        weighted = np.asarray(grid.hmf_grid * occ.ntot)
        w_m = np.asarray(grid.w_log10Mh)[:, None]
        nbar_g = np.sum(w_m * weighted, axis=0, keepdims=True)
        analytic_grad = (w_m * weighted) / nbar_g
        npt.assert_allclose(grad_bh, analytic_grad, rtol=1.0e-13, atol=1.0e-15)

        # 4. Joint jax.grad w.r.t. parameterized custom b_h(M, z; alpha, beta) & HOD log10Mmin
        logm_pivot = grid.log10Mh[:, None] - 12.0

        def loss_joint(theta):
            alpha_b, beta_b, log10Mmin = theta[0], theta[1], theta[2]
            bh_custom = alpha_b + beta_b * logm_pivot * jnp.ones((1, grid.Nz))
            st = compute_halo_structure(grid, use_cb=True, b_h=bh_custom)
            p = dict(hod_params)
            p["log10Mmin"] = log10Mmin
            o = evaluate_hod("Zheng05", grid, p)
            return jnp.sum(effective_galaxy_bias(grid, st, o))

        theta0 = jnp.array([1.2, 0.35, float(hod_params["log10Mmin"])], dtype=jnp.float64)
        g_ad = np.asarray(jax.jit(jax.grad(loss_joint))(theta0))
        assert np.all(np.isfinite(g_ad))

        loss_joint_jit = jax.jit(loss_joint)
        eps = 1.0e-6
        g_fd = np.zeros(3, dtype=np.float64)
        for i in range(3):
            e = np.zeros(3, dtype=np.float64)
            e[i] = eps
            g_fd[i] = (
                float(loss_joint_jit(theta0 + e)) - float(loss_joint_jit(theta0 - e))
            ) / (2.0 * eps)
        npt.assert_allclose(g_ad, g_fd, rtol=1.0e-8, atol=1.0e-10)

    def test_neutrino_hierarchy_classification_and_override(self):
        """Quasi-degenerate normal vs inverted classification & n_massive_neutrinos override."""
        # Quasi-degenerate normal hierarchy: m3 - m2 = 0.0271 > m2 - m1 = 0.0012
        astro_qdn = FlatLambdaCDM(
            H0=67.66,
            Om0=0.30966,
            Ob0=0.04897,
            Tcmb0=2.7255,
            Neff=3.046,
            m_nu=np.array([0.030, 0.0312, 0.0583]) * u.eV,
        )
        p_qdn = _extract_params_from_astropy(
            astro_qdn, mnu_override=None, n_massive_override=None
        )
        assert p_qdn["neutrino_hierarchy"] == "normal"
        assert p_qdn["n_massive_neutrinos"] == 3
        npt.assert_allclose(p_qdn["mnu"], 0.1195, rtol=1.0e-12)

        # Inverted hierarchy: m3 - m2 = 0.001 < m2 - m1 = 0.05
        astro_inv = FlatLambdaCDM(
            H0=67.66,
            Om0=0.30966,
            Ob0=0.04897,
            Tcmb0=2.7255,
            Neff=3.046,
            m_nu=np.array([0.0, 0.05, 0.051]) * u.eV,
        )
        p_inv = _extract_params_from_astropy(
            astro_inv, mnu_override=None, n_massive_override=None
        )
        assert p_inv["neutrino_hierarchy"] == "inverted"
        assert p_inv["n_massive_neutrinos"] == 2
        npt.assert_allclose(p_inv["mnu"], 0.101, rtol=1.0e-12)

        # Explicit n_massive_neutrinos=1 override on inverted Astropy cosmology must
        # reset neutrino_hierarchy="degenerate" and pass num_nu_massive == 1 to CAMB.
        p_ovr = _extract_params_from_astropy(
            astro_inv, mnu_override=None, n_massive_override=1
        )
        assert p_ovr["neutrino_hierarchy"] == "degenerate"
        assert p_ovr["n_massive_neutrinos"] == 1

        zs_tiny = np.array([0.5, 1.0], dtype=np.float64)
        ks_tiny = np.geomspace(1.0e-3, 1.0, 15)
        mh_tiny = np.geomspace(1.0e12, 1.0e14, 5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cosmo_ovr = Cosmology(
                zs_tiny,
                ks_tiny,
                mh_tiny,
                astropy_cosmo=astro_inv,
                n_massive_neutrinos=1,
                camb_kmax=2.0,
            )
        assert cosmo_ovr._cosmo_params["neutrino_hierarchy"] == "degenerate"
        assert cosmo_ovr.n_massive_neutrinos == 1
        assert cosmo_ovr.camb_params.num_nu_massive == 1
        assert np.all(np.isfinite(cosmo_ovr.pk_grid)) and np.all(cosmo_ovr.pk_grid > 0.0)
        assert np.all(np.isfinite(cosmo_ovr.hmf_grid)) and np.all(cosmo_ovr.hmf_grid > 0.0)

    def test_w0wa_phantom_crossing_camb_ppf(self):
        """w0waCDM crossing w(z) = -1 (w0=-0.8, wa=-0.6) succeeds via CAMB PPF dark energy."""
        astro_w0wa = Flatw0waCDM(
            H0=67.66,
            Om0=0.30966,
            Ob0=0.04897,
            w0=-0.8,
            wa=-0.6,
            Tcmb0=2.7255,
            Neff=3.046,
            m_nu=np.array([0.0, 0.0, 0.06]) * u.eV,
        )
        # w(z=0.2) = -0.9 > -1, w(z=0.5) = -1.0, w(z=1.5) = -1.16 < -1
        zs_w = np.array([0.2, 0.5, 1.5], dtype=np.float64)
        ks_w = np.geomspace(1.0e-3, 2.0, 21)
        mh_w = np.geomspace(1.0e12, 1.0e14, 7)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cosmo_w = Cosmology(
                zs_w,
                ks_w,
                mh_w,
                astropy_cosmo=astro_w0wa,
                camb_kmax=5.0,
            )

        assert np.all(np.isfinite(cosmo_w.pk_grid)) and np.all(cosmo_w.pk_grid > 0.0)
        assert np.all(np.isfinite(cosmo_w.pk_cb_grid)) and np.all(cosmo_w.pk_cb_grid > 0.0)
        assert np.all(np.isfinite(cosmo_w.hmf_grid)) and np.all(cosmo_w.hmf_grid > 0.0)

        # Background agreement with Astropy Flatw0waCDM across the phantom crossing
        npt.assert_allclose(
            cosmo_w.Hz,
            astro_w0wa.H(zs_w).to_value(u.km / u.s / u.Mpc),
            rtol=2.0e-4,
        )
        npt.assert_allclose(
            cosmo_w.chi,
            astro_w0wa.comoving_distance(zs_w).to_value(u.Mpc),
            rtol=2.0e-4,
        )
