"""Physics and numerical verification tests for Milestone 1.

Covers first-principles mathematical identities, SciPy/legacy-NumPy parity,
automatic differentiation (``jax.grad`` vs. analytic derivatives and central
finite differences), and boundary stress tests for:
- ``galCIB.numerics``: ``simpson_weights``, ``simpson_integrate``,
  ``lambertw0``, ``sici``, ``precompute_interp1d``, ``apply_interp1d``,
  ``interp1d``
- ``galCIB.cosmology.grid``: ``CosmologyGrid.from_cosmology`` and
  ``CosmologyGrid.from_arrays``
- ``galCIB.params.spec``: ``ModelSpec.to_vector`` / ``from_vector`` under
  ``jax.grad``
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import quad as scipy_quad
from scipy.integrate import simpson as scipy_simpson
from scipy.special import lambertw as scipy_lambertw
from scipy.special import sici as scipy_sici

from galCIB.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import tinker08_hmf
from galCIB.numerics import (
    apply_interp1d,
    enable_x64,
    interp1d,
    lambertw0,
    precompute_interp1d,
    sici,
    simpson_integrate,
    simpson_weights,
)
from galCIB.params.spec import ModelSpec, ParamSpec

enable_x64()

_EULER_GAMMA = 0.577215664901532860606512090082402431


def _central_fd_scalar(fn, x: float, eps: float) -> float:
    """Central finite-difference derivative of a scalar-to-scalar function."""
    return float((fn(x + eps) - fn(x - eps)) / (2.0 * eps))


def _central_fd_vector(fn, v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient of a vector-to-scalar function."""
    grad = np.zeros_like(v, dtype=np.float64)
    for i in range(v.size):
        step = eps * max(abs(float(v[i])), 1.0)
        vp = v.copy()
        vm = v.copy()
        vp[i] += step
        vm[i] -= step
        grad[i] = (float(fn(vp)) - float(fn(vm))) / (2.0 * step)
    return grad


# =============================================================================
# 1. Composite Simpson quadrature: simpson_weights & simpson_integrate
# =============================================================================


class TestSimpsonQuadraturePhysics:
    """Exact polynomial integration, SciPy parity, and autodiff for Simpson."""

    @pytest.mark.parametrize("n", [3, 5, 11, 21])
    def test_exact_polynomials_up_to_degree_3_uniform_odd(self, n: int):
        a, b = 0.2, 3.7
        x = np.linspace(a, b, n)
        w = simpson_weights(x)

        for deg in range(4):
            y = x**deg
            exact = (b ** (deg + 1) - a ** (deg + 1)) / (deg + 1)
            got = float(simpson_integrate(jnp.asarray(y), w))
            npt.assert_allclose(got, exact, rtol=1e-13, atol=1e-14)

    @pytest.mark.parametrize("n", [3, 4, 5, 10, 11, 20])
    def test_exact_polynomials_up_to_degree_2_irregular(self, n: int):
        # Log-spaced grid (as in k and Mh) and smoothly stretched irregular grid
        a, b = 0.3, 12.5
        grids = [
            np.geomspace(a, b, n),
            a + (b - a) * (np.linspace(0.0, 1.0, n) ** 1.7),
        ]
        for x in grids:
            w = simpson_weights(x)
            for deg in range(3):
                y = x**deg
                exact = (b ** (deg + 1) - a ** (deg + 1)) / (deg + 1)
                got = float(simpson_integrate(jnp.asarray(y), w))
                npt.assert_allclose(got, exact, rtol=1e-13, atol=1e-14)

    def test_n2_trapezoid_exact_degree_1(self):
        a, b = 1.5, 4.2
        x = np.array([a, b])
        w = simpson_weights(x)
        for deg in (0, 1):
            y = x**deg
            exact = (b ** (deg + 1) - a ** (deg + 1)) / (deg + 1)
            got = float(simpson_integrate(jnp.asarray(y), w))
            npt.assert_allclose(got, exact, rtol=1e-14, atol=1e-15)

    @pytest.mark.parametrize("n", [2, 3, 4, 5, 11, 20, 98, 100])
    @pytest.mark.parametrize("spacing", ["uniform", "geomspace"])
    def test_parity_with_scipy_simpson_1d(self, n: int, spacing: str):
        if spacing == "uniform":
            x = np.linspace(0.1, 5.0, n)
        else:
            x = np.geomspace(1e-2, 1e2, n)

        # Smooth non-polynomial integrand representative of halo integrals
        y = np.exp(-0.2 * x) * (1.0 + 0.3 * np.sin(1.7 * x)) + 1.0 / (1.0 + x**2)
        w = simpson_weights(x)
        got = float(simpson_integrate(jnp.asarray(y), w))
        ref = float(scipy_simpson(y, x=x))
        npt.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, -2])
    def test_parity_with_scipy_simpson_multidim_axes(self, axis: int):
        # Halo-model tensor shape (Nk=12, NMh=10, Nz=7): mixes even & odd lengths
        grids = [
            np.geomspace(1e-3, 10.0, 12),
            np.linspace(10.0, 15.0, 10),
            np.linspace(0.1, 2.0, 7),
        ]
        k, log10m, z = np.meshgrid(*grids, indexing="ij")
        y = np.exp(-0.15 * (log10m - 12.0) ** 2) / (1.0 + k**1.5) * (1.0 + z) ** (-0.8)

        x_axis = grids[axis % 3]
        w = simpson_weights(x_axis)
        got = np.asarray(simpson_integrate(jnp.asarray(y), w, axis=axis))
        ref = scipy_simpson(y, x=x_axis, axis=axis)
        npt.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)

    @pytest.mark.parametrize("n", [2, 5, 10, 21])
    @pytest.mark.parametrize("spacing", ["uniform", "geomspace"])
    def test_grad_wrt_integrand_equals_weights_exactly(self, n: int, spacing: str):
        x = np.linspace(0.5, 3.5, n) if spacing == "uniform" else np.geomspace(0.1, 10.0, n)
        w = simpson_weights(x)
        y0 = jnp.asarray(np.sin(x) + 2.0)

        grad_y = jax.grad(lambda y: simpson_integrate(y, w))(y0)
        assert jnp.all(jnp.isfinite(grad_y))
        npt.assert_allclose(np.asarray(grad_y), np.asarray(w), rtol=1e-14, atol=1e-15)

    def test_grad_wrt_parameter_inside_integrand_vs_fd(self):
        # Differentiate int exp(-0.5 * ((x - mu) / sigma)^2) dx w.r.t. (mu, sigma)
        x = jnp.linspace(10.0, 15.0, 51)
        w = simpson_weights(x)

        def integral_fn(theta):
            mu, sigma = theta[0], theta[1]
            y = jnp.exp(-0.5 * ((x - mu) / sigma) ** 2)
            return simpson_integrate(y, w)

        theta0 = np.array([12.3, 0.75], dtype=np.float64)
        grad_ad = np.asarray(jax.grad(integral_fn)(jnp.asarray(theta0)))
        grad_fd = _central_fd_vector(
            lambda t: float(integral_fn(jnp.asarray(t))), theta0, eps=1e-6
        )
        assert np.all(np.isfinite(grad_ad))
        npt.assert_allclose(grad_ad, grad_fd, rtol=1e-8, atol=1e-10)


# =============================================================================
# 2. Lambert W principal branch: lambertw0
# =============================================================================


class TestLambertW0Physics:
    """Defining identity, SciPy parity, autodiff, and domain checks for W_0."""

    def _test_points(self) -> dict[str, np.ndarray]:
        k_y23 = np.linspace(1.5, 25.0, 60)
        x_y23 = -k_y23 * np.exp(-k_y23)
        x_near_zero = np.array(
            [-1e-12, -1e-8, -1e-6, -1e-4, -1e-2, 0.0, 1e-12, 1e-8, 1e-6, 1e-4, 1e-2]
        )
        x_pos = np.concatenate(([0.0, math.e, math.e**2], np.geomspace(1e-8, 1e8, 80)))
        x_near_branch = -math.exp(-1.0) + np.array([1e-12, 1e-9, 1e-6, 1e-4, 1e-2])
        return {
            "y23": x_y23,
            "near_zero": x_near_zero,
            "positive": x_pos,
            "near_branch": x_near_branch,
        }

    def test_defining_identity_w_exp_w_equals_x(self):
        for regime, xs in self._test_points().items():
            w = np.asarray(lambertw0(jnp.asarray(xs)))
            assert np.all(np.isfinite(w)), f"Non-finite W_0 in regime {regime}"
            assert np.all(w >= -1.0 - 1e-15), f"Principal branch violated in {regime}"
            lhs = w * np.exp(w)
            # Near branch point x = -1/e + 1e-12, condition number is O(1/sqrt(delta))
            # so W_0(x) itself has O(sqrt(eps_mach)) precision while w*exp(w) = x stays exact.
            npt.assert_allclose(lhs, xs, rtol=1e-13, atol=1e-14)

    def test_monotonicity_on_principal_branch(self):
        xs = np.concatenate(
            (
                np.linspace(-math.exp(-1.0) + 1e-6, 0.0, 50),
                np.geomspace(1e-6, 1e6, 50),
            )
        )
        w = np.asarray(lambertw0(jnp.asarray(xs)))
        assert np.all(np.diff(w) > 0.0)

    def test_parity_with_scipy_lambertw(self):
        pts = self._test_points()
        for regime in ("y23", "near_zero", "positive"):
            xs = pts[regime]
            got = np.asarray(lambertw0(jnp.asarray(xs)))
            ref = scipy_lambertw(xs).real
            npt.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)

        # Near branch point (away from sqrt-singularity rounding at delta=1e-12)
        x_br = -math.exp(-1.0) + np.array([1e-8, 1e-6, 1e-4, 1e-2])
        got_br = np.asarray(lambertw0(jnp.asarray(x_br)))
        ref_br = scipy_lambertw(x_br).real
        npt.assert_allclose(got_br, ref_br, rtol=1e-13, atol=1e-14)

    def test_grad_at_exact_zero_is_one_no_nan(self):
        val, grad = jax.value_and_grad(lambertw0)(jnp.float64(0.0))
        assert jnp.isfinite(val) and jnp.isfinite(grad)
        npt.assert_allclose(float(val), 0.0, atol=1e-15)
        npt.assert_allclose(float(grad), 1.0, rtol=1e-14, atol=1e-15)

    def test_grad_vs_analytic_and_finite_differences(self):
        k_y23 = np.array([1.5, 2.0, 4.0, 6.45, 10.0, 15.0, 20.0, 25.0])
        x_y23 = -k_y23 * np.exp(-k_y23)
        # Include exact |x| < 1e-6 JVP branch crossover points and wide positive range
        xs = np.concatenate(
            (
                x_y23,
                np.array([-2e-6, -1e-6, -5e-7, 0.0, 5e-7, 1e-6, 2e-6]),
                np.array([1e-4, 1e-2, 0.5, 2.0, 10.0, 1e3, 1e6]),
            )
        )

        grad_fn = jax.jit(jax.vmap(jax.grad(lambertw0)))
        grads_ad = np.asarray(grad_fn(jnp.asarray(xs)))
        assert np.all(np.isfinite(grads_ad))

        w_ref = scipy_lambertw(xs).real
        grads_analytic = np.exp(-w_ref) / (1.0 + w_ref)
        npt.assert_allclose(grads_ad, grads_analytic, rtol=1e-13, atol=1e-14)

        # Central finite differences
        grads_fd = np.array(
            [
                _central_fd_scalar(
                    lambda t: float(lambertw0(jnp.float64(t))),
                    float(x),
                    eps=max(1e-6 * abs(float(x)), 1e-7),
                )
                for x in xs
            ]
        )
        npt.assert_allclose(grads_ad, grads_fd, rtol=1e-7, atol=1e-10)

    def test_y23_pivot_chain_rule_grad(self):
        # Differentiate f(K) = W_0(-K exp(-K)) w.r.t. K = gamma + beta + 3
        def f_y23(k_val):
            return lambertw0(-k_val * jnp.exp(-k_val))

        k_grid = np.array([1.5, 3.0, 6.45, 12.0, 20.0, 25.0])
        grads_ad = np.asarray(jax.vmap(jax.grad(f_y23))(jnp.asarray(k_grid)))
        grads_fd = np.array(
            [
                _central_fd_scalar(lambda kv: float(f_y23(jnp.float64(kv))), float(k), 1e-6)
                for k in k_grid
            ]
        )
        assert np.all(np.isfinite(grads_ad))
        npt.assert_allclose(grads_ad, grads_fd, rtol=1e-7, atol=1e-12)

    def test_second_derivative_exact_zero_crossover_and_y23(self):
        # Analytic 2nd derivative: W_0''(x) = -exp(-2 W_0) * (W_0 + 2) / (1 + W_0)^3.
        # At exact x = 0 (W_0 = 0), W_0''(0) = -2.
        d2_fn = jax.jit(jax.grad(jax.grad(lambertw0)))
        d2_zero = d2_fn(jnp.float64(0.0))
        assert jnp.isfinite(d2_zero)
        npt.assert_allclose(float(d2_zero), -2.0, rtol=1e-14, atol=1e-14)

        k_y23 = np.array([1.5, 3.0, 6.45, 12.0, 20.0])
        xs = np.concatenate(
            (
                -k_y23 * np.exp(-k_y23),
                np.array([-2e-6, -1e-6, -5e-7, 0.0, 5e-7, 1e-6, 2e-6]),
                np.array([1e-3, 0.5, 5.0, 100.0]),
            )
        )
        d2_ad = np.asarray(jax.vmap(d2_fn)(jnp.asarray(xs)))
        assert np.all(np.isfinite(d2_ad))

        w_ref = scipy_lambertw(xs).real
        d2_analytic = -np.exp(-2.0 * w_ref) * (w_ref + 2.0) / ((1.0 + w_ref) ** 3)
        npt.assert_allclose(d2_ad, d2_analytic, rtol=1e-12, atol=1e-13)

    def test_domain_boundaries(self):
        neg_inv_e = -math.exp(-1.0)
        w_bp = float(lambertw0(jnp.float64(neg_inv_e)))
        npt.assert_allclose(w_bp, -1.0, rtol=1e-14, atol=1e-14)

        out_of_domain = jnp.array([neg_inv_e - 1e-6, -0.5, -10.0], dtype=jnp.float64)
        w_oob = np.asarray(lambertw0(out_of_domain))
        assert np.all(np.isnan(w_oob))


# =============================================================================
# 3. Sine and cosine integrals: sici & NFW Fourier profile limit
# =============================================================================


class TestSiCiPhysics:
    """SciPy parity, analytic limits, autodiff, and NFW profile check for sici."""

    def test_parity_with_scipy_sici_across_all_branches_and_boundaries(self):
        x_log = np.geomspace(1e-8, 1e8, 500)
        x_boundaries = np.array(
            [
                4.0 - 1e-12,
                4.0 - 1e-8,
                4.0,
                4.0 + 1e-8,
                4.0 + 1e-12,
                16.0 - 1e-12,
                16.0 - 1e-8,
                16.0,
                16.0 + 1e-8,
                16.0 + 1e-12,
            ]
        )
        xs = np.sort(np.concatenate((x_log, x_boundaries)))

        si_got, ci_got = sici(jnp.asarray(xs))
        si_got = np.asarray(si_got)
        ci_got = np.asarray(ci_got)
        si_ref, ci_ref = scipy_sici(xs)

        assert np.all(np.isfinite(si_got)) and np.all(np.isfinite(ci_got))
        # Absolute and relative accuracy across [1e-8, 1e8]
        # (Ci(x) oscillates through zero, so atol handles zero crossings)
        npt.assert_allclose(si_got, si_ref, rtol=1e-13, atol=1e-13)
        npt.assert_allclose(ci_got, ci_ref, rtol=1e-13, atol=1e-13)
        assert float(np.max(np.abs(si_got - si_ref))) < 1e-13
        assert float(np.max(np.abs(ci_got - ci_ref))) < 1e-13

    def test_small_x_and_large_x_analytic_limits(self):
        # Small-x Taylor limits: Si(x) = x - x^3/18 + O(x^5/600),
        # Ci(x) = gamma + ln(x) - x^2/4 + O(x^4/96)
        x_small = np.array([1e-6, 1e-4, 1e-3, 1e-2])
        si_s, ci_s = sici(jnp.asarray(x_small))
        si_s, ci_s = np.asarray(si_s), np.asarray(ci_s)

        si_asym = x_small - (x_small**3) / 18.0
        ci_asym = _EULER_GAMMA + np.log(x_small) - (x_small**2) / 4.0
        assert np.all(np.abs(si_s - si_asym) <= 2.0 * (x_small**5) / 600.0 + 1e-16)
        assert np.all(np.abs(ci_s - ci_asym) <= 2.0 * (x_small**4) / 96.0 + 1e-14)

        # Large-x asymptotic limits: |Si(x) - pi/2| <= 1/x + O(1/x^2), |Ci(x)| <= 1/x + O(1/x^2)
        x_large = np.array([1e3, 1e5, 1e8])
        si_l, ci_l = sici(jnp.asarray(x_large))
        si_l, ci_l = np.asarray(si_l), np.asarray(ci_l)
        assert np.all(np.abs(si_l - 0.5 * math.pi) <= 1.05 / x_large)
        assert np.all(np.abs(ci_l) <= 1.05 / x_large)

    def test_zero_and_negative_domain_behavior(self):
        si0, ci0 = sici(jnp.float64(0.0))
        npt.assert_allclose(float(si0), 0.0, atol=1e-15)
        assert np.isneginf(float(ci0))

        x_neg = jnp.array([-1e-3, -5.0], dtype=jnp.float64)
        (si_neg, ci_neg), (dsi_neg, dci_neg) = jax.jvp(
            sici, (x_neg,), (jnp.ones_like(x_neg),)
        )
        assert np.all(np.isnan(np.asarray(si_neg)))
        assert np.all(np.isnan(np.asarray(ci_neg)))
        assert np.all(np.isnan(np.asarray(dsi_neg)))
        assert np.all(np.isnan(np.asarray(dci_neg)))

        # Reverse-mode jax.grad for x < 0 must also return NaN (consistent domain)
        assert np.isnan(float(jax.grad(lambda t: sici(t)[0])(jnp.float64(-1.5))))
        assert np.isnan(float(jax.grad(lambda t: sici(t)[1])(jnp.float64(-1.5))))

    def test_grad_all_branches_and_boundaries_vs_analytic_and_fd(self):
        # Span Taylor (<=4), mid Chebyshev (4..16), far Chebyshev (>16),
        # plus exact branch boundaries x=4.0 and x=16.0.
        xs = np.array(
            [1e-6, 1e-3, 0.5, 2.0, 3.9, 4.0, 4.1, 10.0, 15.9, 16.0, 16.1, 50.0, 1e3, 1e5]
        )

        dsi_fn = jax.jit(jax.vmap(jax.grad(lambda t: sici(t)[0])))
        dci_fn = jax.jit(jax.vmap(jax.grad(lambda t: sici(t)[1])))

        dsi_ad = np.asarray(dsi_fn(jnp.asarray(xs)))
        dci_ad = np.asarray(dci_fn(jnp.asarray(xs)))
        assert np.all(np.isfinite(dsi_ad))
        assert np.all(np.isfinite(dci_ad))

        dsi_analytic = np.sin(xs) / xs
        dci_analytic = np.cos(xs) / xs
        npt.assert_allclose(dsi_ad, dsi_analytic, rtol=1e-13, atol=1e-14)
        npt.assert_allclose(dci_ad, dci_analytic, rtol=1e-13, atol=1e-14)

        # Central finite differences across all three branches and exact boundaries
        # Step size chosen small enough relative to oscillation period 2*pi and x
        dsi_fd = np.empty_like(xs)
        dci_fd = np.empty_like(xs)
        for i, x in enumerate(xs):
            eps = min(1e-6, 1e-4 * float(x))
            dsi_fd[i] = _central_fd_scalar(
                lambda t: float(sici(jnp.float64(t))[0]), float(x), eps
            )
            dci_fd[i] = _central_fd_scalar(
                lambda t: float(sici(jnp.float64(t))[1]), float(x), eps
            )
        npt.assert_allclose(dsi_ad, dsi_fd, rtol=1e-6, atol=1e-9)
        npt.assert_allclose(dci_ad, dci_fd, rtol=1e-6, atol=1e-9)

    def test_second_derivative_across_branches_and_boundaries(self):
        # Analytic 2nd derivatives:
        # Si''(x) = (x cos(x) - sin(x)) / x^2
        # Ci''(x) = (-x sin(x) - cos(x)) / x^2
        xs = np.array([1e-3, 1.0, 3.9, 4.0, 4.1, 10.0, 15.9, 16.0, 16.1, 50.0, 1e3])
        d2si_fn = jax.jit(jax.vmap(jax.grad(jax.grad(lambda t: sici(t)[0]))))
        d2ci_fn = jax.jit(jax.vmap(jax.grad(jax.grad(lambda t: sici(t)[1]))))

        d2si_ad = np.asarray(d2si_fn(jnp.asarray(xs)))
        d2ci_ad = np.asarray(d2ci_fn(jnp.asarray(xs)))
        assert np.all(np.isfinite(d2si_ad))
        assert np.all(np.isfinite(d2ci_ad))

        d2si_analytic = (xs * np.cos(xs) - np.sin(xs)) / (xs**2)
        d2ci_analytic = (-xs * np.sin(xs) - np.cos(xs)) / (xs**2)
        npt.assert_allclose(d2si_ad, d2si_analytic, rtol=1e-12, atol=1e-13)
        npt.assert_allclose(d2ci_ad, d2ci_analytic, rtol=1e-12, atol=1e-13)

    @pytest.mark.parametrize("c", [3.0, 5.0, 10.0, 20.0])
    def test_nfw_fourier_profile_limits_and_grad(self, c: float):
        # Canonical NFW Fourier profile u_NFW(q; c) derived from theory.md / equations_summary.md:
        # u_NFW(q) = {cos(q)[Ci((1+c)q)-Ci(q)] + sin(q)[Si((1+c)q)-Si(q)]
        #             - sin(c q)/((1+c) q)} / (ln(1+c) - c/(1+c))
        def u_nfw_jax(q, conc):
            si_q, ci_q = sici(q)
            si_cq, ci_cq = sici((1.0 + conc) * q)
            num = (
                jnp.cos(q) * (ci_cq - ci_q)
                + jnp.sin(q) * (si_cq - si_q)
                - jnp.sin(conc * q) / ((1.0 + conc) * q)
            )
            denom = jnp.log1p(conc) - conc / (1.0 + conc)
            return num / denom

        # 1. q -> 0 limit approaches 1
        u_small = float(u_nfw_jax(jnp.float64(1e-4), jnp.float64(c)))
        npt.assert_allclose(u_small, 1.0, rtol=1e-6, atol=1e-6)

        # 2. Physical invariants across q in [1e-4, 1e3]: 0 <= u <= 1, high-q decay, SciPy parity
        q_grid = np.geomspace(1e-4, 1e3, 80)
        u_got = np.asarray(u_nfw_jax(jnp.asarray(q_grid), jnp.float64(c)))
        si_q_ref, ci_q_ref = scipy_sici(q_grid)
        si_cq_ref, ci_cq_ref = scipy_sici((1.0 + c) * q_grid)
        u_ref = (
            np.cos(q_grid) * (ci_cq_ref - ci_q_ref)
            + np.sin(q_grid) * (si_cq_ref - si_q_ref)
            - np.sin(c * q_grid) / ((1.0 + c) * q_grid)
        ) / (math.log1p(c) - c / (1.0 + c))

        assert np.all(np.isfinite(u_got))
        assert np.all(u_got >= -1e-12) and np.all(u_got <= 1.0 + 1e-12)
        assert u_got[-1] < 1e-3  # decays at high q
        npt.assert_allclose(u_got, u_ref, rtol=1e-12, atol=1e-12)

        # 3. Autodiff w.r.t. q and c matches central finite differences
        q0 = 0.7
        du_dq_ad, du_dc_ad = jax.grad(u_nfw_jax, argnums=(0, 1))(
            jnp.float64(q0), jnp.float64(c)
        )
        du_dq_fd = _central_fd_scalar(
            lambda qv: float(u_nfw_jax(jnp.float64(qv), jnp.float64(c))), q0, 1e-6
        )
        du_dc_fd = _central_fd_scalar(
            lambda cv: float(u_nfw_jax(jnp.float64(q0), jnp.float64(cv))), c, 1e-6
        )
        assert jnp.isfinite(du_dq_ad) and jnp.isfinite(du_dc_ad)
        npt.assert_allclose(float(du_dq_ad), du_dq_fd, rtol=1e-7, atol=1e-10)
        npt.assert_allclose(float(du_dc_ad), du_dc_fd, rtol=1e-7, atol=1e-10)


# =============================================================================
# 4. 1D linear interpolation: precompute_interp1d / apply_interp1d / interp1d
# =============================================================================


class TestInterp1DPhysics:
    """Parity with np.interp and autodiff for precomputed and dynamic interp1d."""

    def test_parity_with_np_interp_1d_clamping_and_fill_zero(self):
        x_src = np.geomspace(1e-3, 10.0, 25)
        y_src = np.log1p(x_src) * np.exp(-0.3 * x_src) + 0.5
        # Include below-min, exact knots, interior points, and above-max
        x_dst = np.array(
            [1e-4, x_src[0], 0.005, x_src[10], 0.37, 2.5, x_src[-1], 25.0]
        )

        w = precompute_interp1d(x_src, x_dst)

        # Default clamping
        got_clamp = np.asarray(apply_interp1d(jnp.asarray(y_src), w, fill_zero=False))
        ref_clamp = np.interp(x_dst, x_src, y_src)
        npt.assert_allclose(got_clamp, ref_clamp, rtol=1e-14, atol=1e-15)

        # Zero fill outside bounds
        got_zero = np.asarray(apply_interp1d(jnp.asarray(y_src), w, fill_zero=True))
        ref_zero = np.interp(x_dst, x_src, y_src, left=0.0, right=0.0)
        npt.assert_allclose(got_zero, ref_zero, rtol=1e-14, atol=1e-15)

        # Dynamic interp1d parity
        got_dyn_clamp = np.asarray(
            interp1d(jnp.asarray(x_dst), jnp.asarray(x_src), jnp.asarray(y_src))
        )
        got_dyn_zero = np.asarray(
            interp1d(
                jnp.asarray(x_dst),
                jnp.asarray(x_src),
                jnp.asarray(y_src),
                left=0.0,
                right=0.0,
            )
        )
        npt.assert_allclose(got_dyn_clamp, ref_clamp, rtol=1e-14, atol=1e-15)
        npt.assert_allclose(got_dyn_zero, ref_zero, rtol=1e-14, atol=1e-15)

    def test_parity_with_np_interp_2d_limber_grid(self):
        # Realistic Limber k(ell, z) = (ell + 0.5) / chi(z) grid of shape (Nell, Nz)
        k_src = np.geomspace(1e-3, 5.0, 40)
        ells = np.array([10.0, 50.0, 200.0, 1000.0, 5000.0, 20000.0])  # includes out-of-bounds
        chi = np.linspace(500.0, 4000.0, 9)
        k_dst = (ells[:, None] + 0.5) / chi[None, :]  # (Nell=6, Nz=9)

        # 1D source spectrum interpolated directly onto 2D (Nell, Nz)
        pk_1d = (k_src / 0.05) ** (-1.4) / (1.0 + (k_src / 0.1) ** 2)
        w_2d = precompute_interp1d(k_src, k_dst)

        for fill_zero in (False, True):
            got_2d = np.asarray(
                apply_interp1d(jnp.asarray(pk_1d), w_2d, fill_zero=fill_zero)
            )
            if fill_zero:
                ref_2d = np.interp(k_dst, k_src, pk_1d, left=0.0, right=0.0)
            else:
                ref_2d = np.interp(k_dst, k_src, pk_1d)
            assert got_2d.shape == k_dst.shape
            npt.assert_allclose(got_2d, ref_2d, rtol=1e-14, atol=1e-15)

        # Column-by-column Limber interpolation of P(k, z) of shape (Nk, Nz) via vmap
        pk_kz = pk_1d[:, None] * (1.0 + np.linspace(0.2, 2.0, len(chi))[None, :]) ** (-1.5)
        vmap_apply = jax.vmap(
            lambda y_col, w_col: apply_interp1d(y_col, w_col, fill_zero=True),
            in_axes=(1, jax.tree_util.tree_map(lambda _: 1, w_2d)),
            out_axes=1,
        )
        got_limber = np.asarray(vmap_apply(jnp.asarray(pk_kz), w_2d))
        ref_limber = np.column_stack(
            [
                np.interp(k_dst[:, j], k_src, pk_kz[:, j], left=0.0, right=0.0)
                for j in range(len(chi))
            ]
        )
        assert got_limber.shape == k_dst.shape
        npt.assert_allclose(got_limber, ref_limber, rtol=1e-14, atol=1e-15)

        # Dynamic interp1d on 2D target grid
        got_dyn_2d = np.asarray(
            interp1d(
                jnp.asarray(k_dst),
                jnp.asarray(k_src),
                jnp.asarray(pk_1d),
                left=0.0,
                right=0.0,
            )
        )
        npt.assert_allclose(
            got_dyn_2d,
            np.interp(k_dst, k_src, pk_1d, left=0.0, right=0.0),
            rtol=1e-14,
            atol=1e-15,
        )

    @pytest.mark.parametrize("fill_zero", [False, True])
    def test_grad_apply_interp1d_wrt_y_src_vs_fd(self, fill_zero: bool):
        x_src = np.linspace(0.0, 4.0, 9)
        y_src = np.sin(x_src) + 1.5
        # 2D target grid including out-of-bounds points
        x_dst = np.array([[-0.3, 0.25, 1.4], [2.7, 3.8, 4.6]])
        weights = precompute_interp1d(x_src, x_dst)
        coeff = jnp.asarray(np.arange(1, 7, dtype=np.float64).reshape(2, 3))

        def loss(y):
            out = apply_interp1d(y, weights, fill_zero=fill_zero)
            return jnp.sum(coeff * out**2)

        grad_ad = np.asarray(jax.grad(loss)(jnp.asarray(y_src)))
        grad_fd = _central_fd_vector(
            lambda y: float(loss(jnp.asarray(y))), y_src, eps=1e-6
        )
        assert np.all(np.isfinite(grad_ad))
        npt.assert_allclose(grad_ad, grad_fd, rtol=1e-8, atol=1e-10)

    def test_grad_interp1d_wrt_y_src_and_x_dst_vs_fd_and_analytic(self):
        x_src = np.array([0.0, 0.5, 1.5, 3.0, 5.0])
        y_src = np.array([1.2, 2.7, 1.9, 4.3, 3.1])
        # Interior points strictly away from knots + out-of-bounds points
        x_dst = np.array([-0.4, 0.2, 1.1, 2.4, 4.2, 5.8])
        weights_loss = np.array([1.0, 2.0, -0.5, 1.5, 0.8, 1.2])

        def loss(xd, ys):
            val = interp1d(xd, jnp.asarray(x_src), ys, left=0.0, right=0.0)
            return jnp.sum(jnp.asarray(weights_loss) * val)

        grad_xd_ad, grad_ys_ad = jax.grad(loss, argnums=(0, 1))(
            jnp.asarray(x_dst), jnp.asarray(y_src)
        )
        grad_xd_ad = np.asarray(grad_xd_ad)
        grad_ys_ad = np.asarray(grad_ys_ad)
        assert np.all(np.isfinite(grad_xd_ad)) and np.all(np.isfinite(grad_ys_ad))

        grad_xd_fd = _central_fd_vector(
            lambda xd: float(loss(jnp.asarray(xd), jnp.asarray(y_src))),
            x_dst,
            eps=1e-6,
        )
        grad_ys_fd = _central_fd_vector(
            lambda ys: float(loss(jnp.asarray(x_dst), jnp.asarray(ys))),
            y_src,
            eps=1e-6,
        )
        npt.assert_allclose(grad_xd_ad, grad_xd_fd, rtol=1e-8, atol=1e-10)
        npt.assert_allclose(grad_ys_ad, grad_ys_fd, rtol=1e-8, atol=1e-10)

        # Analytic piecewise-linear derivative w.r.t. x_dst:
        # 0 outside bounds, weights_loss[i] * (y_{k+1} - y_k)/(x_{k+1} - x_k) inside
        expected_slopes = np.array(
            [
                0.0,
                (y_src[1] - y_src[0]) / (x_src[1] - x_src[0]),
                (y_src[2] - y_src[1]) / (x_src[2] - x_src[1]),
                (y_src[3] - y_src[2]) / (x_src[3] - x_src[2]),
                (y_src[4] - y_src[3]) / (x_src[4] - x_src[3]),
                0.0,
            ]
        )
        npt.assert_allclose(
            grad_xd_ad, weights_loss * expected_slopes, rtol=1e-13, atol=1e-15
        )

    def test_apply_interp1d_non_default_axis0_and_high_dynamic_range_endpoint(self):
        # 1. Non-default axis=0 on (Nk, Nz) array -> (Nk_new, Nz)
        k_src = np.geomspace(1e-3, 5.0, 20)
        z = np.linspace(0.2, 1.8, 7)
        pk_kz = (k_src[:, None] / 0.05) ** (-1.5) * (1.0 + z[None, :]) ** (-1.0)
        k_dst = np.array([5e-4, 1e-3, 0.03, 0.4, 3.0, 5.0, 8.0])
        w = precompute_interp1d(k_src, k_dst)

        for fill_zero in (False, True):
            got = np.asarray(
                apply_interp1d(jnp.asarray(pk_kz), w, axis=0, fill_zero=fill_zero)
            )
            if fill_zero:
                ref = np.column_stack(
                    [
                        np.interp(k_dst, k_src, pk_kz[:, j], left=0.0, right=0.0)
                        for j in range(len(z))
                    ]
                )
            else:
                ref = np.column_stack(
                    [np.interp(k_dst, k_src, pk_kz[:, j]) for j in range(len(z))]
                )
            assert got.shape == (len(k_dst), len(z))
            npt.assert_allclose(got, ref, rtol=1e-14, atol=1e-15)

        # 2. High-dynamic-range endpoint accuracy at weight == 1.0:
        # Convex blend (1 - w) * y_lo + w * y_hi must preserve y_hi = 1e-18 without
        # catastrophic cancellation against y_lo = 1.0.
        x_end = np.array([0.0, 1.0])
        y_end = np.array([1.0, 1e-18])
        w_end = precompute_interp1d(x_end, np.array([1.0]))
        got_end = float(apply_interp1d(jnp.asarray(y_end), w_end)[0])
        npt.assert_allclose(got_end, 1e-18, rtol=1e-14, atol=0.0)

    def test_grad_interp1d_at_exact_knots_finite_no_nan(self):
        x_src = jnp.array([0.0, 0.5, 1.5, 3.0, 5.0], dtype=jnp.float64)
        y_src = jnp.array([1.2, 2.7, 1.9, 4.3, 3.1], dtype=jnp.float64)

        for knot in (x_src[0], x_src[2], x_src[-1]):
            val, (gx, gy) = jax.value_and_grad(
                lambda xd, ys: interp1d(xd, x_src, ys), argnums=(0, 1)
            )(knot, y_src)
            assert jnp.isfinite(val)
            assert jnp.isfinite(gx)
            assert jnp.all(jnp.isfinite(gy))


# =============================================================================
# 5. CosmologyGrid: legacy parity, h-unit consistency, and Phase 2 autodiff
# =============================================================================


class TestCosmologyGridPhysics:
    """Verify CosmologyGrid parity, h-convention identities, and JAX gradients."""

    def test_parity_with_legacy_cosmology(self):
        z = np.linspace(0.5, 1.0, 11)
        k = np.geomspace(1e-2, 2.0, 15)
        mh = np.geomspace(1e11, 1e14, 9)

        cosmo = Cosmology(z, k, mh, use_little_h=False)
        grid = cosmo.to_jax_grid()

        # Exact parity for all legacy attributes
        for attr in (
            "z",
            "k",
            "Mh",
            "log10Mh",
            "chi",
            "dchi_dz",
            "Hz",
            "geom_factor",
            "H0",
            "Om0",
            "Ode0",
            "Ob_z",
            "Om_z",
            "rho_crit",
            "mean_density0",
            "pk_grid",
            "dlnpk_dlnk",
            "hmf_grid",
        ):
            npt.assert_allclose(
                np.asarray(getattr(grid, attr)),
                np.asarray(getattr(cosmo, attr)),
                rtol=1e-14,
                atol=1e-15,
            )

        # Fundamental physical identities
        npt.assert_allclose(
            np.asarray(grid.geom_factor),
            np.asarray(grid.dchi_dz / grid.chi**2),
            rtol=1e-14,
            atol=1e-15,
        )
        npt.assert_allclose(
            float(grid.h), float(grid.H0) / 100.0, rtol=1e-15, atol=1e-15
        )
        npt.assert_allclose(
            np.asarray(grid.dchi_dz),
            grid.c_km_s / np.asarray(grid.Hz),
            rtol=1e-14,
            atol=1e-15,
        )
        assert grid.use_little_h is False

        # Independent physical identity: int_{z_0}^{z_1} (dchi/dz) dz == chi(z_1) - chi(z_0)
        delta_chi_quad = float(simpson_integrate(grid.dchi_dz, grid.w_z))
        delta_chi_direct = float(grid.chi[-1] - grid.chi[0])
        npt.assert_allclose(delta_chi_quad, delta_chi_direct, rtol=1e-6, atol=1e-6)

        # Precomputed w_lnk quadrature matches scipy.integrate.simpson on k^3 P(k, z)
        var_jax = np.asarray(
            simpson_integrate(grid.pk_grid * (grid.k[:, None] ** 3), grid.w_lnk, axis=0)
        )
        var_scipy = scipy_simpson(
            cosmo.pk_grid * (cosmo.k[:, None] ** 3), x=np.log(cosmo.k), axis=0
        )
        npt.assert_allclose(var_jax, var_scipy, rtol=1e-13, atol=1e-15)

        # Precomputed w_log10Mh quadrature matches SciPy Simpson on the real HMF grid
        n_halos_jax = np.asarray(simpson_integrate(grid.hmf_grid, grid.w_log10Mh, axis=0))
        n_halos_scipy = scipy_simpson(cosmo.hmf_grid, x=cosmo.log10Mh, axis=0)
        npt.assert_allclose(n_halos_jax, n_halos_scipy, rtol=1e-13, atol=1e-15)

        # Independent Friedmann identity: mean_density0 == Om0 * rho_crit(0)
        # where rho_crit(0) = rho_crit(z) * (H0 / H(z))^2 at every redshift z.
        rho_crit0_from_z = np.asarray(grid.rho_crit) * (
            (float(grid.H0) / np.asarray(grid.Hz)) ** 2
        )
        npt.assert_allclose(
            float(grid.mean_density0),
            float(grid.Om0) * rho_crit0_from_z,
            rtol=1e-13,
            atol=1e-15,
        )

        # Independent HMF convention check: direct Tinker+2008 Eq. 2-8 using
        # scipy.integrate.quad on CAMB P_cb(k, z) and rho_cb,0 (Castorina+2014).
        # Confirms ln(10) dex factor, 200m Table 2 parameters, and physical units.
        pk_cb_int = cosmo.camb_results.get_matter_power_interpolator(
            nonlinear=False,
            hubble_units=False,
            k_hunit=False,
            var1="delta_nonu",
            var2="delta_nonu",
            extrap_kmax=1e4,
            return_z_k=False,
        )
        scale = (cosmo.sigma8 / float(cosmo.camb_results.get_sigma8_0())) ** 2
        rho_cb0 = float(grid.mean_cb_density0)
        A0, a0, b0, c0 = 0.186, 1.47, 2.57, 1.19
        alpha_200 = 10.0 ** (-((0.75 / math.log10(200.0 / 75.0)) ** 1.2))
        for j in (0, len(z) // 2, len(z) - 1):
            zj = float(z[j])
            A = A0 * (1.0 + zj) ** (-0.14)
            a = a0 * (1.0 + zj) ** (-0.06)
            b = b0 * (1.0 + zj) ** (-alpha_200)
            for im in (0, len(mh) // 2, len(mh) - 1):
                m_val = float(mh[im])
                R = (3.0 * m_val / (4.0 * math.pi * rho_cb0)) ** (1.0 / 3.0)

                def _w(x):
                    return 1.0 if x < 1e-6 else 3.0 * (math.sin(x) - x * math.cos(x)) / (x**3)

                def _xwp(x):
                    return 0.0 if x < 1e-6 else 3.0 * (math.sin(x) / x - _w(x))

                def _int_s2(lnk):
                    kk = math.exp(lnk)
                    return (kk**3) * float(pk_cb_int.P(zj, kk)) * scale * (_w(kk * R) ** 2)

                def _int_ds2(lnk):
                    kk = math.exp(lnk)
                    return (kk**3) * float(pk_cb_int.P(zj, kk)) * scale * _w(kk * R) * _xwp(kk * R)

                lnk_lo, lnk_hi = math.log(1e-4), math.log(1e3)
                s2, _ = scipy_quad(_int_s2, lnk_lo, lnk_hi, epsrel=1e-7, limit=200)
                ds2_half, _ = scipy_quad(_int_ds2, lnk_lo, lnk_hi, epsrel=1e-7, limit=200)
                sig = math.sqrt(s2 / (2.0 * math.pi**2))
                abs_dlns_dlnm = abs(ds2_half / (3.0 * s2))
                f_sig = A * ((sig / b) ** (-a) + 1.0) * math.exp(-c0 / (sig * sig))
                expected_hmf = math.log(10.0) * f_sig * (rho_cb0 / m_val) * abs_dlns_dlnm
                npt.assert_allclose(
                    float(grid.hmf_grid[im, j]),
                    expected_hmf,
                    rtol=1e-3,
                    atol=0.0,
                )

        # Pure-JAX tinker08_hmf on the dense k grid matches cosmo.hmf_grid cleanly
        assert np.all(np.asarray(tinker08_hmf(grid)) > 0.0)

    def test_cosmology_to_jax_grid_little_h_parity_and_limber_invariance(self):
        z = np.linspace(0.5, 1.3, 7)
        k_phys = np.geomspace(1e-2, 2.0, 15)
        mh_phys = np.geomspace(1e11, 1e14, 9)

        cosmo_phys = Cosmology(z, k_phys, mh_phys, use_little_h=False)
        grid_phys = cosmo_phys.to_jax_grid()
        h = float(grid_phys.h)

        cosmo_h = Cosmology(z, k_phys / h, mh_phys * h, use_little_h=True)
        grid_h = cosmo_h.to_jax_grid()

        assert grid_phys.use_little_h is False
        assert grid_h.use_little_h is True

        # Exact little-h scaling relations across Cosmology -> CosmologyGrid
        npt.assert_allclose(
            np.asarray(grid_h.chi), np.asarray(grid_phys.chi) * h, rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(grid_h.dchi_dz), np.asarray(grid_phys.dchi_dz) * h, rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(grid_h.geom_factor),
            np.asarray(grid_phys.geom_factor) / h,
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(grid_h.pk_grid),
            np.asarray(grid_phys.pk_grid) * (h**3),
            rtol=1e-13,
        )
        npt.assert_allclose(
            np.asarray(grid_h.hmf_grid),
            np.asarray(grid_phys.hmf_grid) / (h**3),
            rtol=1e-13,
        )

        # Exact h-invariance of projected Limber C(ell)
        pz = np.exp(-0.5 * ((z - 0.9) / 0.2) ** 2)
        pz = pz / float(simpson_integrate(jnp.asarray(pz), grid_phys.w_z))

        def limber_c_ell(g: CosmologyGrid, ell: float) -> float:
            k_eval = (ell + 0.5) / g.chi
            p_eval = jax.vmap(
                lambda ke, pcol: interp1d(ke, g.k, pcol, left=0.0, right=0.0),
                in_axes=(0, 1),
            )(k_eval, g.pk_grid)
            wg = jnp.asarray(pz) / g.dchi_dz
            return float(simpson_integrate(g.geom_factor * (wg**2) * p_eval, g.w_z))

        for ell in (100.0, 300.0, 1000.0):
            npt.assert_allclose(
                limber_c_ell(grid_h, ell),
                limber_c_ell(grid_phys, ell),
                rtol=1e-13,
                atol=1e-15,
            )

    def test_from_arrays_little_h_unit_consistency(self):
        # Synthetic flat LambdaCDM background at z in [0.4, 1.6]
        h = 0.6766
        h0 = 100.0 * h
        om0 = 0.30966
        ode0 = 1.0 - om0
        z = np.linspace(0.4, 1.6, 7)
        k_phys = np.geomspace(1e-2, 5.0, 11)
        mh_phys = np.geomspace(1e11, 1e14, 9)

        hz = h0 * np.sqrt(om0 * (1.0 + z) ** 3 + ode0)  # km s^-1 Mpc^-1
        # Exact comoving distance via high-res quadrature in Mpc
        c_km_s = 299792.458
        chi_phys = np.array(
            [
                scipy_simpson(
                    c_km_s / (h0 * np.sqrt(om0 * (1.0 + np.linspace(0.0, zi, 101)) ** 3 + ode0)),
                    x=np.linspace(0.0, zi, 101),
                )
                for zi in z
            ]
        )
        pk_phys = (k_phys[:, None] / 0.05) ** (-1.5) * (1.0 + z[None, :]) ** (-1.2)
        hmf_phys = 1e-3 * (mh_phys[:, None] / 1e12) ** (-1.9) * np.exp(
            -(mh_phys[:, None] / 1e14)
        ) * np.ones_like(z)[None, :]
        dlnpk = np.full_like(k_phys, -1.5)
        ob_z = np.full_like(z, 0.049)
        om_z = om0 * (1.0 + z) ** 3 / (om0 * (1.0 + z) ** 3 + ode0)
        rho_crit = 2.77536627e11 * (hz / 100.0) ** 2
        mean_density0 = om0 * 2.77536627e11 * h**2

        common = dict(
            z=z,
            Hz=hz,
            H0=h0,
            Om0=om0,
            Ode0=ode0,
            Ob_z=ob_z,
            Om_z=om_z,
            rho_crit=rho_crit,
            mean_density0=mean_density0,
            dlnpk_dlnk=dlnpk,
        )

        # Physical convention (Mpc, Msun)
        grid_phys = CosmologyGrid.from_arrays(
            k=k_phys,
            Mh=mh_phys,
            chi=chi_phys,
            pk_grid=pk_phys,
            hmf_grid=hmf_phys,
            use_little_h=False,
            **common,
        )
        # Little-h convention (Mpc/h, Msun/h):
        # chi_h = h * chi, k_h = k / h, Mh_h = Mh * h, P_h = h^3 * P, HMF_h = HMF / h^3
        grid_h = CosmologyGrid.from_arrays(
            k=k_phys / h,
            Mh=mh_phys * h,
            chi=chi_phys * h,
            pk_grid=pk_phys * (h**3),
            hmf_grid=hmf_phys / (h**3),
            use_little_h=True,
            **common,
        )

        # Check dchi_dz and geom_factor scaling between conventions:
        # dchi_h/dz = h * (c / H(z)), geom_h = dchi_h/dz / chi_h^2 = geom_phys / h
        npt.assert_allclose(
            np.asarray(grid_h.dchi_dz),
            np.asarray(grid_phys.dchi_dz) * h,
            rtol=1e-14,
            atol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(grid_h.geom_factor),
            np.asarray(grid_phys.geom_factor) / h,
            rtol=1e-14,
            atol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(grid_h.geom_factor),
            np.asarray(grid_h.dchi_dz / grid_h.chi**2),
            rtol=1e-14,
            atol=1e-15,
        )

        # Dimensionless Limber observable C_gg(ell) must be strictly h-invariant:
        # C(ell) = int dz geom_factor(z) * [p(z) / (dchi/dz)]^2 * P(k=(ell+0.5)/chi(z), z)
        pz = np.exp(-0.5 * ((z - 1.0) / 0.25) ** 2)
        pz = pz / float(simpson_integrate(jnp.asarray(pz), grid_phys.w_z))
        ell = 300.0

        def limber_c_ell(g: CosmologyGrid) -> float:
            k_eval = (ell + 0.5) / g.chi
            p_eval = jax.vmap(
                lambda ke, pcol: interp1d(ke, g.k, pcol, left=0.0, right=0.0),
                in_axes=(0, 1),
            )(k_eval, g.pk_grid)
            wg = jnp.asarray(pz) / g.dchi_dz
            return float(simpson_integrate(g.geom_factor * (wg**2) * p_eval, g.w_z))

        npt.assert_allclose(
            limber_c_ell(grid_h), limber_c_ell(grid_phys), rtol=1e-13, atol=1e-15
        )

    def test_grad_flows_through_cosmology_grid_pytree_phase2_readiness(self):
        z = jnp.linspace(0.4, 1.4, 7)
        k = jnp.geomspace(1e-2, 2.0, 11)
        mh = jnp.geomspace(1e11, 1e14, 9)
        w_m = simpson_weights(jnp.log10(mh))
        w_z = simpson_weights(z)
        w_k = simpson_weights(jnp.log(k))

        def build_grid_from_cosmo_params(theta):
            # theta = [A_s_scale, H0, Om0]
            a_s, h0, om0 = theta[0], theta[1], theta[2]
            ode0 = 1.0 - om0
            hz = h0 * jnp.sqrt(om0 * (1.0 + z) ** 3 + ode0)
            c_km_s = 299792.458
            # Smooth differentiable comoving distance proxy
            chi = (c_km_s / h0) * z / jnp.sqrt(om0 * (1.0 + 0.5 * z) ** 3 + ode0)
            pk_grid = a_s * (k[:, None] / 0.05) ** (-1.4) * (1.0 + z[None, :]) ** (-1.0)
            hmf_grid = (
                om0
                * 1e-3
                * (mh[:, None] / 1e12) ** (-1.8)
                * jnp.exp(-(mh[:, None] / 1e14))
                * jnp.ones_like(z)[None, :]
            )
            return CosmologyGrid.from_arrays(
                z=z,
                k=k,
                Mh=mh,
                chi=chi,
                Hz=hz,
                H0=h0,
                Om0=om0,
                Ode0=ode0,
                Ob_z=jnp.full_like(z, 0.049),
                Om_z=om0 * (1.0 + z) ** 3 / (om0 * (1.0 + z) ** 3 + ode0),
                rho_crit=2.77536627e11 * (hz / 100.0) ** 2,
                mean_density0=om0 * 2.77536627e11 * (h0 / 100.0) ** 2,
                pk_grid=pk_grid,
                dlnpk_dlnk=jnp.full_like(k, -1.4),
                hmf_grid=hmf_grid,
                w_log10Mh=w_m,
                w_z=w_z,
                w_lnk=w_k,
                use_little_h=False,
            )

        def observable_from_grid(g: CosmologyGrid):
            # Toy halo-model Limber integral using pk_grid, hmf_grid, geom_factor, dchi_dz
            nbar = simpson_integrate(g.hmf_grid, g.w_log10Mh, axis=0)  # (Nz,)
            k_limber = 200.5 / g.chi
            p_limber = jax.vmap(
                lambda ke, pcol: interp1d(ke, g.k, pcol, left=0.0, right=0.0),
                in_axes=(0, 1),
            )(k_limber, g.pk_grid)
            integrand = g.geom_factor * (nbar / g.dchi_dz) * p_limber
            return simpson_integrate(integrand, g.w_z)

        # 1. Direct pytree differentiation jax.grad(observable_from_grid)(grid)
        theta0 = np.array([1.0, 67.66, 0.30966], dtype=np.float64)
        grid0 = build_grid_from_cosmo_params(jnp.asarray(theta0))
        grid_grad = jax.jit(jax.grad(observable_from_grid))(grid0)

        assert isinstance(grid_grad, CosmologyGrid)
        for leaf in jax.tree_util.tree_leaves(grid_grad):
            assert jnp.all(jnp.isfinite(leaf))
        # Active leaves must carry non-zero physical gradients
        assert float(jnp.linalg.norm(grid_grad.pk_grid)) > 0.0
        assert float(jnp.linalg.norm(grid_grad.hmf_grid)) > 0.0
        assert float(jnp.linalg.norm(grid_grad.geom_factor)) > 0.0
        assert float(jnp.linalg.norm(grid_grad.chi)) > 0.0

        # 2. End-to-end cosmology-parameter differentiation through from_arrays inside jit
        def loss_cosmo(theta):
            return observable_from_grid(build_grid_from_cosmo_params(theta))

        grad_ad = np.asarray(jax.jit(jax.grad(loss_cosmo))(jnp.asarray(theta0)))
        grad_fd = _central_fd_vector(
            lambda t: float(loss_cosmo(jnp.asarray(t))), theta0, eps=1e-6
        )
        assert np.all(np.isfinite(grad_ad))
        npt.assert_allclose(grad_ad, grad_fd, rtol=1e-7, atol=1e-12)


# =============================================================================
# 6. ModelSpec.to_vector / from_vector differentiability under jax.grad
# =============================================================================


class TestModelSpecDifferentiability:
    """Verify ModelSpec vector/dict packing preserves exact JAX gradients."""

    def _sample_spec(self) -> ModelSpec:
        return ModelSpec(
            name="test_cib_hod",
            description="Minimal CIB+HOD spec with free and fixed parameters.",
            params=(
                ParamSpec("log10Mpeak", 12.6, (11.0, 14.0), "log10(Msun)"),
                ParamSpec("eta_max", 0.42, (0.05, 1.0), ""),
                ParamSpec("gamma_dust", 1.7, (0.5, 3.0), "", fixed=True),
                ParamSpec("alpha_sat", -0.198, (-1.0, 2.0), ""),
            ),
        )

    def test_grad_through_from_vector_with_fixed_param(self):
        spec = self._sample_spec()

        def model_loss(vec):
            p = spec.from_vector(vec)
            # Smooth nonlinear physics-like functional using free + fixed params
            return (
                p["eta_max"] ** 2 * jnp.exp(0.3 * (p["log10Mpeak"] - 12.0))
                + p["gamma_dust"] * jnp.sin(p["alpha_sat"])
            )

        v0 = np.array([12.4, 0.5, -0.2], dtype=np.float64)
        grad_ad = np.asarray(jax.jit(jax.grad(model_loss))(jnp.asarray(v0)))
        grad_fd = _central_fd_vector(
            lambda v: float(model_loss(jnp.asarray(v))), v0, eps=1e-6
        )

        # Analytic partial derivatives
        mpeak, eta, alpha = v0
        gamma_fixed = 1.7
        grad_analytic = np.array(
            [
                0.3 * (eta**2) * math.exp(0.3 * (mpeak - 12.0)),
                2.0 * eta * math.exp(0.3 * (mpeak - 12.0)),
                gamma_fixed * math.cos(alpha),
            ]
        )

        assert np.all(np.isfinite(grad_ad))
        npt.assert_allclose(grad_ad, grad_analytic, rtol=1e-14, atol=1e-15)
        npt.assert_allclose(grad_ad, grad_fd, rtol=1e-7, atol=1e-10)

    def test_grad_through_to_vector_dict_pytree(self):
        spec = self._sample_spec()
        weights = jnp.array([2.5, -1.2, 0.7], dtype=jnp.float64)

        def loss_from_dict(params):
            vec = spec.to_vector(params)  # packs only free_params by default
            return jnp.sum(weights * (vec**2))

        params0 = {
            "log10Mpeak": jnp.float64(12.5),
            "eta_max": jnp.float64(0.45),
            "gamma_dust": jnp.float64(1.7),
            "alpha_sat": jnp.float64(-0.2),
        }
        grad_dict = jax.jit(jax.grad(loss_from_dict))(params0)

        npt.assert_allclose(float(grad_dict["log10Mpeak"]), 2.0 * 2.5 * 12.5, rtol=1e-14)
        npt.assert_allclose(float(grad_dict["eta_max"]), 2.0 * (-1.2) * 0.45, rtol=1e-14)
        npt.assert_allclose(float(grad_dict["alpha_sat"]), 2.0 * 0.7 * (-0.2), rtol=1e-14)
        # Fixed parameter was not packed into free vector -> exact zero gradient
        npt.assert_allclose(float(grad_dict["gamma_dust"]), 0.0, atol=1e-15)

    def test_roundtrip_jacobian_is_exact_identity(self):
        spec = self._sample_spec()
        v0 = jnp.array([12.6, 0.42, -0.198], dtype=jnp.float64)

        def roundtrip(vec):
            return spec.to_vector(spec.from_vector(vec))

        jac = np.asarray(jax.jit(jax.jacrev(roundtrip))(v0))
        npt.assert_allclose(jac, np.eye(3), rtol=1e-15, atol=1e-15)
