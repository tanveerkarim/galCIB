"""Physics and numerical verification tests for Milestone 1.

Independent oracles covering ``galCIB.numerics``, ``CosmologyGrid``, and
``ModelSpec``: (1) Simpson polynomial exactness, SciPy parity & autodiff;
(2) ``lambertw0`` identity, monotonicity, SciPy parity, domain & 1st/2nd AD +
Y23 chain rule; (3) ``sici`` SciPy parity, Taylor/asymptotic limits, domain,
1st/2nd AD & NFW Fourier profile limits; (4) ``precompute_interp1d`` /
``apply_interp1d`` / ``interp1d`` NumPy parity, 2D Limber grids, ``axis=0``,
high-dynamic-range endpoint & AD vs FD/analytic/knots; (5) ``CosmologyGrid``
legacy parity, Friedmann & quadrature identities, Tinker+2008 Eq. 2-8 HMF via
``scipy.integrate.quad``, little-``h`` invariance & Phase-2 pytree AD;
(6) ``ModelSpec`` ``to_vector`` / ``from_vector`` AD & roundtrip Jacobian.
"""

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
from scipy.integrate import quad as scipy_quad, simpson as scipy_simpson
from scipy.special import lambertw as scipy_lambertw, sici as scipy_sici

from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import tinker08_hmf
from galCIB.numerics import (
    apply_interp1d, enable_x64, interp1d, lambertw0,
    precompute_interp1d, sici, simpson_integrate, simpson_weights,
)
from galCIB.params.spec import ModelSpec, ParamSpec

enable_x64()
_EULER_GAMMA, _C_KM_S, _RHO_CRIT_100 = 0.577215664901532860606512090082402431, 299792.458, 2.77536627e11


def _fd_scalar(fn, x: float, eps: float) -> float:
    return float((fn(x + eps) - fn(x - eps)) / (2.0 * eps))


def _fd_vector(fn, v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(v, dtype=np.float64)
    for i in range(v.size):
        step = eps * max(abs(float(v[i])), 1.0)
        vp, vm = v.copy(), v.copy()
        vp[i] += step
        vm[i] -= step
        grad[i] = (float(fn(vp)) - float(fn(vm))) / (2.0 * step)
    return grad


def _u_nfw_jax(q: jax.Array, conc: jax.Array) -> jax.Array:
    si_q, ci_q = sici(q)
    si_cq, ci_cq = sici((1.0 + conc) * q)
    num = jnp.cos(q) * (ci_cq - ci_q) + jnp.sin(q) * (si_cq - si_q) - jnp.sin(conc * q) / ((1.0 + conc) * q)
    return num / (jnp.log1p(conc) - conc / (1.0 + conc))


def _limber_c_ell(g: CosmologyGrid, pz: np.ndarray, ell: float) -> float:
    p_eval = _limber_pk_eval(g, jnp.float64(ell))
    return float(simpson_integrate(g.geom_factor * (jnp.asarray(pz) / g.dchi_dz) ** 2 * p_eval, g.w_z))


def _sample_spec() -> ModelSpec:
    return ModelSpec(
        name="test_cib_hod", description="Minimal CIB+HOD spec with free and fixed parameters.",
        params=(
            ParamSpec("log10Mpeak", 12.6, (11.0, 14.0), "log10(Msun)"),
            ParamSpec("eta_max", 0.42, (0.05, 1.0), ""),
            ParamSpec("gamma_dust", 1.7, (0.5, 3.0), "", fixed=True),
            ParamSpec("alpha_sat", -0.198, (-1.0, 2.0), ""),
        ),
    )


# Module-level jitted helpers (compiled once and reused)
_lw_grad_vmap = jax.jit(jax.vmap(jax.grad(lambertw0)))
_lw_d2_fn = jax.jit(jax.grad(jax.grad(lambertw0)))
_lw_d2_vmap = jax.jit(jax.vmap(jax.grad(jax.grad(lambertw0))))
_y23_grad_vmap = jax.jit(jax.vmap(jax.grad(lambda k: lambertw0(-k * jnp.exp(-k)))))
_sici_dsi_vmap = jax.jit(jax.vmap(jax.grad(lambda t: sici(t)[0])))
_sici_dci_vmap = jax.jit(jax.vmap(jax.grad(lambda t: sici(t)[1])))
_sici_d2si_vmap = jax.jit(jax.vmap(jax.grad(jax.grad(lambda t: sici(t)[0]))))
_sici_d2ci_vmap = jax.jit(jax.vmap(jax.grad(jax.grad(lambda t: sici(t)[1]))))
_u_nfw_jit, _u_nfw_grad_jit = jax.jit(_u_nfw_jax), jax.jit(jax.grad(_u_nfw_jax, argnums=(0, 1)))
_interp_limber_vmap = jax.jit(jax.vmap(lambda yc, wc: apply_interp1d(yc, wc, fill_zero=True), in_axes=(1, 1), out_axes=1))
_limber_pk_eval = jax.jit(lambda g, ell: jax.vmap(lambda ke, pc: interp1d(ke, g.k, pc, left=0.0, right=0.0), in_axes=(0, 1))((ell + 0.5) / g.chi, g.pk_grid))
_interp_apply_grad = jax.jit(jax.grad(lambda y, w, c, fz: jnp.sum(c * apply_interp1d(y, w, fill_zero=fz) ** 2)), static_argnums=(3,))


# 1. Composite Simpson quadrature: simpson_weights & simpson_integrate
def test_simpson_polynomial_exactness_and_scipy_parity():
    """Exact polynomials (uniform/irregular/n=2) and 1D/ND SciPy Simpson parity."""
    for n in (3, 5, 11, 21):
        x = np.linspace(0.2, 3.7, n)
        w = simpson_weights(x)
        for deg in range(4):
            exact = (3.7 ** (deg + 1) - 0.2 ** (deg + 1)) / (deg + 1)
            npt.assert_allclose(float(simpson_integrate(jnp.asarray(x**deg), w)), exact, rtol=1e-13, atol=1e-14, err_msg=f"u n={n} d={deg}")

    for n in (3, 4, 5, 10, 11, 20):
        for kind, x in (("geom", np.geomspace(0.3, 12.5, n)), ("stretch", 0.3 + 12.2 * np.linspace(0.0, 1.0, n) ** 1.7)):
            w = simpson_weights(x)
            for deg in range(3):
                exact = (12.5 ** (deg + 1) - 0.3 ** (deg + 1)) / (deg + 1)
                npt.assert_allclose(float(simpson_integrate(jnp.asarray(x**deg), w)), exact, rtol=1e-13, atol=1e-14, err_msg=f"{kind} n={n} d={deg}")

    x2, w2 = np.array([1.5, 4.2]), simpson_weights(np.array([1.5, 4.2]))
    for deg in (0, 1):
        npt.assert_allclose(float(simpson_integrate(jnp.asarray(x2**deg), w2)), (4.2 ** (deg + 1) - 1.5 ** (deg + 1)) / (deg + 1), rtol=1e-14, atol=1e-15)

    for n in (2, 3, 4, 5, 11, 20, 98, 100):
        for sp in ("uniform", "geomspace"):
            x = np.linspace(0.1, 5.0, n) if sp == "uniform" else np.geomspace(1e-2, 1e2, n)
            y = np.exp(-0.2 * x) * (1.0 + 0.3 * np.sin(1.7 * x)) + 1.0 / (1.0 + x**2)
            npt.assert_allclose(float(simpson_integrate(jnp.asarray(y), simpson_weights(x))), float(scipy_simpson(y, x=x)), rtol=1e-13, atol=1e-14, err_msg=f"{sp} n={n}")

    grids = [np.geomspace(1e-3, 10.0, 12), np.linspace(10.0, 15.0, 10), np.linspace(0.1, 2.0, 7)]
    k, log10m, z = np.meshgrid(*grids, indexing="ij")
    y3 = np.exp(-0.15 * (log10m - 12.0) ** 2) / (1.0 + k**1.5) * (1.0 + z) ** (-0.8)
    for axis in (0, 1, 2, -1, -2):
        xa = grids[axis % 3]
        npt.assert_allclose(np.asarray(simpson_integrate(jnp.asarray(y3), simpson_weights(xa), axis=axis)), scipy_simpson(y3, x=xa, axis=axis), rtol=1e-13, atol=1e-14, err_msg=f"ax={axis}")


def test_simpson_autodiff_weights_and_params():
    """Gradient w.r.t. integrand equals weights exactly; param grad matches central FD."""
    for n in (2, 5, 10, 21):
        for sp in ("uniform", "geomspace"):
            x = np.linspace(0.5, 3.5, n) if sp == "uniform" else np.geomspace(0.1, 10.0, n)
            w = simpson_weights(x)
            gy = jax.grad(lambda y, wt=w: simpson_integrate(y, wt))(jnp.asarray(np.sin(x) + 2.0))
            assert jnp.all(jnp.isfinite(gy)), f"Non-finite grad for {sp} n={n}"
            npt.assert_allclose(np.asarray(gy), np.asarray(w), rtol=1e-14, atol=1e-15)

    xg = jnp.linspace(10.0, 15.0, 51)
    wg = simpson_weights(xg)
    int_fn = lambda t: simpson_integrate(jnp.exp(-0.5 * ((xg - t[0]) / t[1]) ** 2), wg)  # noqa: E731
    t0 = np.array([12.3, 0.75], dtype=np.float64)
    gad = np.asarray(jax.grad(int_fn)(jnp.asarray(t0)))
    assert np.all(np.isfinite(gad))
    npt.assert_allclose(gad, _fd_vector(lambda t: float(int_fn(jnp.asarray(t))), t0, eps=1e-6), rtol=1e-8, atol=1e-10)


# 2. Lambert W principal branch: lambertw0
def test_lambertw0_identities_scipy_parity_and_domain():
    """Defining identity W e^W = x, monotonicity, SciPy parity, and branch/OOB domain."""
    bp, k_y23 = -math.exp(-1.0), np.linspace(1.5, 25.0, 60)
    pts = {
        "y23": -k_y23 * np.exp(-k_y23),
        "near_zero": np.array([-1e-12, -1e-8, -1e-6, -1e-4, -1e-2, 0.0, 1e-12, 1e-8, 1e-6, 1e-4, 1e-2]),
        "positive": np.concatenate(([0.0, math.e, math.e**2], np.geomspace(1e-8, 1e8, 80))),
        "near_branch": bp + np.array([1e-12, 1e-9, 1e-6, 1e-4, 1e-2]),
    }
    for regime, xs in pts.items():
        w = np.asarray(lambertw0(jnp.asarray(xs)))
        assert np.all(np.isfinite(w)) and np.all(w >= -1.0 - 1e-15), f"Failed in {regime}"
        npt.assert_allclose(w * np.exp(w), xs, rtol=1e-13, atol=1e-14, err_msg=regime)
        ref_xs = bp + np.array([1e-8, 1e-6, 1e-4, 1e-2]) if regime == "near_branch" else xs
        npt.assert_allclose(np.asarray(lambertw0(jnp.asarray(ref_xs))), scipy_lambertw(ref_xs).real, rtol=1e-13, atol=1e-14, err_msg=regime)

    x_mono = np.concatenate((np.linspace(bp + 1e-6, 0.0, 50), np.geomspace(1e-6, 1e6, 50)))
    assert np.all(np.diff(np.asarray(lambertw0(jnp.asarray(x_mono)))) > 0.0)
    npt.assert_allclose(float(lambertw0(jnp.float64(bp))), -1.0, rtol=1e-14, atol=1e-14)
    assert np.all(np.isnan(np.asarray(lambertw0(jnp.array([bp - 1e-6, -0.5, -10.0])))))


def test_lambertw0_autodiff_first_second_and_y23_chain():
    """1st/2nd derivatives at exact zero, crossover & Y23 regime + chain rule vs FD."""
    v0, g0 = jax.value_and_grad(lambertw0)(jnp.float64(0.0))
    d2_0 = _lw_d2_fn(jnp.float64(0.0))
    assert jnp.isfinite(v0) and jnp.isfinite(g0) and jnp.isfinite(d2_0)
    npt.assert_allclose(float(v0), 0.0, atol=1e-15)
    npt.assert_allclose(float(g0), 1.0, rtol=1e-14, atol=1e-15)
    npt.assert_allclose(float(d2_0), -2.0, rtol=1e-14, atol=1e-14)

    k1 = np.array([1.5, 2.0, 4.0, 6.45, 10.0, 15.0, 20.0, 25.0])
    cross = np.array([-2e-6, -1e-6, -5e-7, 0.0, 5e-7, 1e-6, 2e-6])
    xs = np.concatenate((-k1 * np.exp(-k1), cross, np.array([1e-4, 1e-2, 0.5, 2.0, 10.0, 1e3, 1e6])))
    g1_ad = np.asarray(_lw_grad_vmap(jnp.asarray(xs)))
    assert np.all(np.isfinite(g1_ad))
    wr = scipy_lambertw(xs).real
    npt.assert_allclose(g1_ad, np.exp(-wr) / (1.0 + wr), rtol=1e-13, atol=1e-14)
    g1_fd = np.array([_fd_scalar(lambda t: float(lambertw0(jnp.float64(t))), float(x), max(1e-6 * abs(float(x)), 1e-7)) for x in xs])
    npt.assert_allclose(g1_ad, g1_fd, rtol=1e-7, atol=1e-10)

    kc = np.array([1.5, 3.0, 6.45, 12.0, 20.0, 25.0])
    gc_ad = np.asarray(_y23_grad_vmap(jnp.asarray(kc)))
    gc_fd = np.array([_fd_scalar(lambda kv: float(lambertw0(-jnp.float64(kv) * jnp.exp(-jnp.float64(kv)))), float(kv), 1e-6) for kv in kc])
    assert np.all(np.isfinite(gc_ad))
    npt.assert_allclose(gc_ad, gc_fd, rtol=1e-7, atol=1e-12)

    k2 = np.array([1.5, 3.0, 6.45, 12.0, 20.0])
    xs2 = np.concatenate((-k2 * np.exp(-k2), cross, np.array([1e-3, 0.5, 5.0, 100.0])))
    d2_ad = np.asarray(_lw_d2_vmap(jnp.asarray(xs2)))
    assert np.all(np.isfinite(d2_ad))
    w2 = scipy_lambertw(xs2).real
    npt.assert_allclose(d2_ad, -np.exp(-2.0 * w2) * (w2 + 2.0) / (1.0 + w2) ** 3, rtol=1e-12, atol=1e-13)


# 3. Sine and cosine integrals: sici & NFW Fourier profile
def test_sici_scipy_parity_limits_and_domain():
    """SciPy parity across [1e-8, 1e8] + boundaries, Taylor/asymptotic limits & x<=0 domain."""
    x_bnd = np.array([4.0 - 1e-12, 4.0 - 1e-8, 4.0, 4.0 + 1e-8, 4.0 + 1e-12, 16.0 - 1e-12, 16.0 - 1e-8, 16.0, 16.0 + 1e-8, 16.0 + 1e-12])
    xs = np.sort(np.concatenate((np.geomspace(1e-8, 1e8, 500), x_bnd)))
    si_g, ci_g = [np.asarray(a) for a in sici(jnp.asarray(xs))]
    si_r, ci_r = scipy_sici(xs)
    assert np.all(np.isfinite(si_g)) and np.all(np.isfinite(ci_g))
    npt.assert_allclose(si_g, si_r, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(ci_g, ci_r, rtol=1e-13, atol=1e-13)
    assert float(np.max(np.abs(si_g - si_r))) < 1e-13 and float(np.max(np.abs(ci_g - ci_r))) < 1e-13

    x_s, x_l = np.array([1e-6, 1e-4, 1e-3, 1e-2]), np.array([1e3, 1e5, 1e8])
    si_s, ci_s = [np.asarray(a) for a in sici(jnp.asarray(x_s))]
    si_l, ci_l = [np.asarray(a) for a in sici(jnp.asarray(x_l))]
    assert np.all(np.abs(si_s - (x_s - x_s**3 / 18.0)) <= 2.0 * x_s**5 / 600.0 + 1e-16)
    assert np.all(np.abs(ci_s - (_EULER_GAMMA + np.log(x_s) - x_s**2 / 4.0)) <= 2.0 * x_s**4 / 96.0 + 1e-14)
    assert np.all(np.abs(si_l - 0.5 * math.pi) <= 1.05 / x_l) and np.all(np.abs(ci_l) <= 1.05 / x_l)

    si0, ci0 = sici(jnp.float64(0.0))
    npt.assert_allclose(float(si0), 0.0, atol=1e-15)
    assert np.isneginf(float(ci0))
    x_neg = jnp.array([-1e-3, -5.0], dtype=jnp.float64)
    (sn, cn), (dsn, dcn) = jax.jvp(sici, (x_neg,), (jnp.ones_like(x_neg),))
    assert all(np.all(np.isnan(np.asarray(a))) for a in (sn, cn, dsn, dcn))
    assert np.isnan(float(jax.grad(lambda t: sici(t)[0])(jnp.float64(-1.5))))
    assert np.isnan(float(jax.grad(lambda t: sici(t)[1])(jnp.float64(-1.5))))


def test_sici_first_and_second_derivatives():
    """1st and 2nd derivatives across all branches & boundaries vs analytic and central FD."""
    xs = np.array([1e-6, 1e-3, 0.5, 2.0, 3.9, 4.0, 4.1, 10.0, 15.9, 16.0, 16.1, 50.0, 1e3, 1e5])
    dsi_ad, dci_ad = np.asarray(_sici_dsi_vmap(jnp.asarray(xs))), np.asarray(_sici_dci_vmap(jnp.asarray(xs)))
    assert np.all(np.isfinite(dsi_ad)) and np.all(np.isfinite(dci_ad))
    npt.assert_allclose(dsi_ad, np.sin(xs) / xs, rtol=1e-13, atol=1e-14)
    npt.assert_allclose(dci_ad, np.cos(xs) / xs, rtol=1e-13, atol=1e-14)
    dsi_fd = np.array([_fd_scalar(lambda t: float(sici(jnp.float64(t))[0]), float(x), min(1e-6, 1e-4 * float(x))) for x in xs])
    dci_fd = np.array([_fd_scalar(lambda t: float(sici(jnp.float64(t))[1]), float(x), min(1e-6, 1e-4 * float(x))) for x in xs])
    npt.assert_allclose(dsi_ad, dsi_fd, rtol=1e-6, atol=1e-9)
    npt.assert_allclose(dci_ad, dci_fd, rtol=1e-6, atol=1e-9)

    xs2 = np.array([1e-3, 1.0, 3.9, 4.0, 4.1, 10.0, 15.9, 16.0, 16.1, 50.0, 1e3])
    d2si_ad, d2ci_ad = np.asarray(_sici_d2si_vmap(jnp.asarray(xs2))), np.asarray(_sici_d2ci_vmap(jnp.asarray(xs2)))
    assert np.all(np.isfinite(d2si_ad)) and np.all(np.isfinite(d2ci_ad))
    npt.assert_allclose(d2si_ad, (xs2 * np.cos(xs2) - np.sin(xs2)) / xs2**2, rtol=1e-12, atol=1e-13)
    npt.assert_allclose(d2ci_ad, (-xs2 * np.sin(xs2) - np.cos(xs2)) / xs2**2, rtol=1e-12, atol=1e-13)


def test_sici_nfw_fourier_profile_limits_and_grad():
    """NFW u(q; c) satisfies q->0 -> 1, 0<=u<=1, high-q decay, SciPy parity & AD vs FD."""
    q_grid = np.geomspace(1e-4, 1e3, 80)
    si_q_ref, ci_q_ref = scipy_sici(q_grid)
    for c in (3.0, 5.0, 10.0, 20.0):
        cj = jnp.float64(c)
        npt.assert_allclose(float(_u_nfw_jit(jnp.float64(1e-4), cj)), 1.0, rtol=1e-6, atol=1e-6)
        u_got = np.asarray(_u_nfw_jit(jnp.asarray(q_grid), cj))
        si_cq, ci_cq = scipy_sici((1.0 + c) * q_grid)
        u_ref = (np.cos(q_grid) * (ci_cq - ci_q_ref) + np.sin(q_grid) * (si_cq - si_q_ref) - np.sin(c * q_grid) / ((1.0 + c) * q_grid)) / (math.log1p(c) - c / (1.0 + c))
        assert np.all(np.isfinite(u_got)) and np.all((u_got >= -1e-12) & (u_got <= 1.0 + 1e-12)) and u_got[-1] < 1e-3
        npt.assert_allclose(u_got, u_ref, rtol=1e-12, atol=1e-12, err_msg=f"c={c}")
        dq_ad, dc_ad = _u_nfw_grad_jit(jnp.float64(0.7), cj)
        assert jnp.isfinite(dq_ad) and jnp.isfinite(dc_ad)
        npt.assert_allclose(float(dq_ad), _fd_scalar(lambda qv: float(_u_nfw_jit(jnp.float64(qv), cj)), 0.7, 1e-6), rtol=1e-7, atol=1e-10)
        npt.assert_allclose(float(dc_ad), _fd_scalar(lambda cv: float(_u_nfw_jit(jnp.float64(0.7), jnp.float64(cv))), c, 1e-6), rtol=1e-7, atol=1e-10)


# 4. 1D linear interpolation: precompute_interp1d / apply_interp1d / interp1d
def test_interp1d_np_parity_2d_limber_and_axis0():
    """np.interp parity for 1D, 2D Limber grids (vmap & dynamic), axis=0 & HDR endpoint."""
    x_s = np.geomspace(1e-3, 10.0, 25)
    y_s = np.log1p(x_s) * np.exp(-0.3 * x_s) + 0.5
    x_d = np.array([1e-4, x_s[0], 0.005, x_s[10], 0.37, 2.5, x_s[-1], 25.0])
    w1 = precompute_interp1d(x_s, x_d)
    for fz, kw in ((False, {}), (True, {"left": 0.0, "right": 0.0})):
        ref = np.interp(x_d, x_s, y_s, **kw)
        npt.assert_allclose(np.asarray(apply_interp1d(jnp.asarray(y_s), w1, fill_zero=fz)), ref, rtol=1e-14, atol=1e-15)
        npt.assert_allclose(np.asarray(interp1d(jnp.asarray(x_d), jnp.asarray(x_s), jnp.asarray(y_s), **kw)), ref, rtol=1e-14, atol=1e-15)

    k_s, chi = np.geomspace(1e-3, 5.0, 40), np.linspace(500.0, 4000.0, 9)
    k_d = (np.array([10.0, 50.0, 200.0, 1000.0, 5000.0, 20000.0])[:, None] + 0.5) / chi[None, :]
    pk_1d = (k_s / 0.05) ** (-1.4) / (1.0 + (k_s / 0.1) ** 2)
    w_2d = precompute_interp1d(k_s, k_d)
    for fz, kw in ((False, {}), (True, {"left": 0.0, "right": 0.0})):
        g2 = np.asarray(apply_interp1d(jnp.asarray(pk_1d), w_2d, fill_zero=fz))
        assert g2.shape == k_d.shape
        npt.assert_allclose(g2, np.interp(k_d, k_s, pk_1d, **kw), rtol=1e-14, atol=1e-15)
    pk_kz = pk_1d[:, None] * (1.0 + np.linspace(0.2, 2.0, len(chi))[None, :]) ** (-1.5)
    gl = np.asarray(_interp_limber_vmap(jnp.asarray(pk_kz), w_2d))
    assert gl.shape == k_d.shape
    npt.assert_allclose(gl, np.column_stack([np.interp(k_d[:, j], k_s, pk_kz[:, j], left=0.0, right=0.0) for j in range(len(chi))]), rtol=1e-14, atol=1e-15)
    npt.assert_allclose(np.asarray(interp1d(jnp.asarray(k_d), jnp.asarray(k_s), jnp.asarray(pk_1d), left=0.0, right=0.0)), np.interp(k_d, k_s, pk_1d, left=0.0, right=0.0), rtol=1e-14, atol=1e-15)

    k_s2, z2, k_d2 = np.geomspace(1e-3, 5.0, 20), np.linspace(0.2, 1.8, 7), np.array([5e-4, 1e-3, 0.03, 0.4, 3.0, 5.0, 8.0])
    pk_2, w_a0 = (k_s2[:, None] / 0.05) ** (-1.5) * (1.0 + z2[None, :]) ** (-1.0), precompute_interp1d(k_s2, k_d2)
    for fz, kw in ((False, {}), (True, {"left": 0.0, "right": 0.0})):
        ga0 = np.asarray(apply_interp1d(jnp.asarray(pk_2), w_a0, axis=0, fill_zero=fz))
        assert ga0.shape == (len(k_d2), len(z2))
        npt.assert_allclose(ga0, np.column_stack([np.interp(k_d2, k_s2, pk_2[:, j], **kw) for j in range(len(z2))]), rtol=1e-14, atol=1e-15)
    npt.assert_allclose(float(apply_interp1d(jnp.array([1.0, 1e-18]), precompute_interp1d(np.array([0.0, 1.0]), np.array([1.0])))[0]), 1e-18, rtol=1e-14, atol=0.0)


def test_interp1d_autodiff_vs_fd_analytic_and_knots():
    """Gradients of apply_interp1d & interp1d vs FD/analytic slopes + finite knot grads."""
    x_s = np.linspace(0.0, 4.0, 9)
    y_s, w2d = np.sin(x_s) + 1.5, precompute_interp1d(x_s, np.array([[-0.3, 0.25, 1.4], [2.7, 3.8, 4.6]]))
    coeff = jnp.asarray(np.arange(1, 7, dtype=np.float64).reshape(2, 3))
    for fz in (False, True):
        gad = np.asarray(_interp_apply_grad(jnp.asarray(y_s), w2d, coeff, fz))
        assert np.all(np.isfinite(gad))
        npt.assert_allclose(gad, _fd_vector(lambda y, f=fz: float(jnp.sum(coeff * apply_interp1d(jnp.asarray(y), w2d, fill_zero=f) ** 2)), y_s), rtol=1e-8, atol=1e-10)

    xs, ys = np.array([0.0, 0.5, 1.5, 3.0, 5.0]), np.array([1.2, 2.7, 1.9, 4.3, 3.1])
    xd, wl = np.array([-0.4, 0.2, 1.1, 2.4, 4.2, 5.8]), np.array([1.0, 2.0, -0.5, 1.5, 0.8, 1.2])
    loss = lambda x, y: jnp.sum(jnp.asarray(wl) * interp1d(x, jnp.asarray(xs), y, left=0.0, right=0.0))  # noqa: E731
    gx_ad, gy_ad = [np.asarray(a) for a in jax.grad(loss, argnums=(0, 1))(jnp.asarray(xd), jnp.asarray(ys))]
    assert np.all(np.isfinite(gx_ad)) and np.all(np.isfinite(gy_ad))
    npt.assert_allclose(gx_ad, _fd_vector(lambda x: float(loss(jnp.asarray(x), jnp.asarray(ys))), xd), rtol=1e-8, atol=1e-10)
    npt.assert_allclose(gy_ad, _fd_vector(lambda y: float(loss(jnp.asarray(xd), jnp.asarray(y))), ys), rtol=1e-8, atol=1e-10)
    npt.assert_allclose(gx_ad, wl * np.array([0.0, *(np.diff(ys) / np.diff(xs)), 0.0]), rtol=1e-13, atol=1e-15)

    xs_j, ys_j = jnp.asarray(xs), jnp.asarray(ys)
    for knot in (xs_j[0], xs_j[2], xs_j[-1]):
        val, (gx, gy) = jax.value_and_grad(lambda x, y: interp1d(x, xs_j, y), argnums=(0, 1))(knot, ys_j)
        assert jnp.isfinite(val) and jnp.isfinite(gx) and jnp.all(jnp.isfinite(gy))


# 5. CosmologyGrid: legacy parity, HMF, little-h invariance & Phase-2 AD
def test_cosmology_grid_legacy_parity_identities_and_tinker08_hmf(camb_cosmo_mnu, camb_grid_mnu):
    """Legacy Cosmology parity, Friedmann/quadrature identities & Tinker+2008 Eq. 2-8 HMF."""
    cosmo, grid = camb_cosmo_mnu, camb_grid_mnu
    for attr in ("z", "k", "Mh", "log10Mh", "chi", "dchi_dz", "Hz", "geom_factor", "H0", "Om0", "Ode0", "Ob_z", "Om_z", "rho_crit", "mean_density0", "pk_grid", "dlnpk_dlnk", "hmf_grid"):
        npt.assert_allclose(np.asarray(getattr(grid, attr)), np.asarray(getattr(cosmo, attr)), rtol=1e-14, atol=1e-15, err_msg=attr)
    assert grid.use_little_h is False
    npt.assert_allclose(np.asarray(grid.geom_factor), np.asarray(grid.dchi_dz / grid.chi**2), rtol=1e-14, atol=1e-15)
    npt.assert_allclose(float(grid.h), float(grid.H0) / 100.0, rtol=1e-15, atol=1e-15)
    npt.assert_allclose(np.asarray(grid.dchi_dz), grid.c_km_s / np.asarray(grid.Hz), rtol=1e-14, atol=1e-15)
    npt.assert_allclose(float(simpson_integrate(grid.dchi_dz, grid.w_z)), float(grid.chi[-1] - grid.chi[0]), rtol=1e-5, atol=1e-5)
    npt.assert_allclose(np.asarray(simpson_integrate(grid.pk_grid * (grid.k[:, None] ** 3), grid.w_lnk, axis=0)), scipy_simpson(cosmo.pk_grid * (cosmo.k[:, None] ** 3), x=np.log(cosmo.k), axis=0), rtol=1e-13, atol=1e-15)
    npt.assert_allclose(np.asarray(simpson_integrate(grid.hmf_grid, grid.w_log10Mh, axis=0)), scipy_simpson(cosmo.hmf_grid, x=cosmo.log10Mh, axis=0), rtol=1e-13, atol=1e-15)
    npt.assert_allclose(float(grid.mean_density0), float(grid.Om0) * np.asarray(grid.rho_crit) * (float(grid.H0) / np.asarray(grid.Hz)) ** 2, rtol=1e-13, atol=1e-15)

    pk_cb_int = cosmo.camb_results.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False, var1="delta_nonu", var2="delta_nonu", extrap_kmax=1e4, return_z_k=False)
    scale, rho_cb0 = (cosmo.sigma8 / float(cosmo.camb_results.get_sigma8_0())) ** 2, float(grid.mean_cb_density0)
    alpha_200 = 10.0 ** (-((0.75 / math.log10(200.0 / 75.0)) ** 1.2))
    w_th = lambda x: 1.0 if x < 1e-6 else 3.0 * (math.sin(x) - x * math.cos(x)) / x**3  # noqa: E731
    xwp = lambda x: 0.0 if x < 1e-6 else 3.0 * (math.sin(x) / x - w_th(x))  # noqa: E731
    for j in (0, len(cosmo.z) // 2, len(cosmo.z) - 1):
        zj = float(cosmo.z[j])
        A, a, b = 0.186 * (1.0 + zj) ** (-0.14), 1.47 * (1.0 + zj) ** (-0.06), 2.57 * (1.0 + zj) ** (-alpha_200)
        for im in (0, len(cosmo.Mh) // 2, len(cosmo.Mh) - 1):
            mv, R = float(cosmo.Mh[im]), (3.0 * float(cosmo.Mh[im]) / (4.0 * math.pi * rho_cb0)) ** (1.0 / 3.0)
            s2, _ = scipy_quad(lambda lk: math.exp(3 * lk) * float(pk_cb_int.P(zj, math.exp(lk))) * scale * w_th(math.exp(lk) * R) ** 2, math.log(1e-4), math.log(1e3), epsrel=1e-7, limit=200)
            ds2, _ = scipy_quad(lambda lk: math.exp(3 * lk) * float(pk_cb_int.P(zj, math.exp(lk))) * scale * w_th(math.exp(lk) * R) * xwp(math.exp(lk) * R), math.log(1e-4), math.log(1e3), epsrel=1e-7, limit=200)
            sig = math.sqrt(s2 / (2.0 * math.pi**2))
            exp_hmf = math.log(10.0) * A * ((sig / b) ** (-a) + 1.0) * math.exp(-1.19 / (sig * sig)) * (rho_cb0 / mv) * abs(ds2 / (3.0 * s2))
            npt.assert_allclose(float(grid.hmf_grid[im, j]), exp_hmf, rtol=1e-3, atol=0.0, err_msg=f"im={im} j={j}")
    assert np.all(np.asarray(tinker08_hmf(grid)) > 0.0)


def test_cosmology_grid_little_h_scaling_and_limber_invariance(camb_grid_mnu, camb_grid_mnu_h, synthetic_grid, synthetic_grid_h):
    """Exact little-h scaling & Limber C(ell) invariance for CAMB & from_arrays grids."""
    gp, gh = camb_grid_mnu, camb_grid_mnu_h
    h = float(gp.h)
    assert gp.use_little_h is False and gh.use_little_h is True
    for attr, fac, rt in (("chi", h, 1e-14), ("dchi_dz", h, 1e-14), ("geom_factor", 1.0 / h, 1e-14), ("pk_grid", h**3, 1e-13), ("hmf_grid", 1.0 / h**3, 1e-13)):
        npt.assert_allclose(np.asarray(getattr(gh, attr)), np.asarray(getattr(gp, attr)) * fac, rtol=rt, err_msg=attr)
    pz = np.exp(-0.5 * ((np.asarray(gp.z) - 0.9) / 0.2) ** 2)
    pz /= float(simpson_integrate(jnp.asarray(pz), gp.w_z))
    for ell in (100.0, 300.0, 1000.0):
        npt.assert_allclose(_limber_c_ell(gh, pz, ell), _limber_c_ell(gp, pz, ell), rtol=1e-13, atol=1e-15, err_msg=f"ell={ell}")

    hs = float(synthetic_grid.h)
    npt.assert_allclose(np.asarray(synthetic_grid_h.dchi_dz), np.asarray(synthetic_grid.dchi_dz) * hs, rtol=1e-14, atol=1e-15)
    npt.assert_allclose(np.asarray(synthetic_grid_h.geom_factor), np.asarray(synthetic_grid.geom_factor) / hs, rtol=1e-14, atol=1e-15)
    z, kp, mp = np.linspace(0.4, 1.6, 7), np.geomspace(1e-2, 5.0, 11), np.geomspace(1e11, 1e14, 9)
    h0, om0, ode0 = 100.0 * hs, 0.30966, 1.0 - 0.30966
    hz = h0 * np.sqrt(om0 * (1.0 + z) ** 3 + ode0)
    chi_p = np.array([scipy_simpson(_C_KM_S / (h0 * np.sqrt(om0 * (1.0 + np.linspace(0.0, zi, 101)) ** 3 + ode0)), x=np.linspace(0.0, zi, 101)) for zi in z])
    pk_p = (kp[:, None] / 0.05) ** (-1.5) * (1.0 + z[None, :]) ** (-1.2)
    hmf_p = 1e-3 * (mp[:, None] / 1e12) ** (-1.9) * np.exp(-(mp[:, None] / 1e14)) * np.ones_like(z)[None, :]
    common = dict(z=z, Hz=hz, H0=h0, Om0=om0, Ode0=ode0, Ob_z=np.full_like(z, 0.049), Om_z=om0 * (1.0 + z) ** 3 / (om0 * (1.0 + z) ** 3 + ode0), rho_crit=_RHO_CRIT_100 * (hz / 100.0) ** 2, mean_density0=om0 * _RHO_CRIT_100 * hs**2, dlnpk_dlnk=np.full_like(kp, -1.5))
    ga_p = CosmologyGrid.from_arrays(k=kp, Mh=mp, chi=chi_p, pk_grid=pk_p, hmf_grid=hmf_p, use_little_h=False, **common)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
        ga_h = CosmologyGrid.from_arrays(k=kp / hs, Mh=mp * hs, chi=chi_p * hs, pk_grid=pk_p * hs**3, hmf_grid=hmf_p / hs**3, use_little_h=True, **common)
    npt.assert_allclose(np.asarray(ga_h.dchi_dz), np.asarray(ga_p.dchi_dz) * hs, rtol=1e-14, atol=1e-15)
    npt.assert_allclose(np.asarray(ga_h.geom_factor), np.asarray(ga_p.geom_factor) / hs, rtol=1e-14, atol=1e-15)
    npt.assert_allclose(np.asarray(ga_h.geom_factor), np.asarray(ga_h.dchi_dz / ga_h.chi**2), rtol=1e-14, atol=1e-15)
    pz_a = np.exp(-0.5 * ((z - 1.0) / 0.25) ** 2)
    pz_a /= float(simpson_integrate(jnp.asarray(pz_a), ga_p.w_z))
    npt.assert_allclose(_limber_c_ell(ga_h, pz_a, 300.0), _limber_c_ell(ga_p, pz_a, 300.0), rtol=1e-13, atol=1e-15)


def test_cosmology_grid_phase2_autodiff_pytree_and_params():
    """Phase-2 AD flows through CosmologyGrid pytree and cosmo params inside jit."""
    z, k, mh = jnp.linspace(0.4, 1.4, 7), jnp.geomspace(1e-2, 2.0, 11), jnp.geomspace(1e11, 1e14, 9)
    wm, wz, wk = simpson_weights(jnp.log10(mh)), simpson_weights(z), simpson_weights(jnp.log(k))

    def build(theta):
        a_s, h0, om0 = theta[0], theta[1], theta[2]
        ode0, hz = 1.0 - om0, h0 * jnp.sqrt(om0 * (1.0 + z) ** 3 + (1.0 - om0))
        chi = (_C_KM_S / h0) * z / jnp.sqrt(om0 * (1.0 + 0.5 * z) ** 3 + ode0)
        pk = a_s * (k[:, None] / 0.05) ** (-1.4) * (1.0 + z[None, :]) ** (-1.0)
        hmf = om0 * 1e-3 * (mh[:, None] / 1e12) ** (-1.8) * jnp.exp(-(mh[:, None] / 1e14)) * jnp.ones_like(z)[None, :]
        return CosmologyGrid.from_arrays(z=z, k=k, Mh=mh, chi=chi, Hz=hz, H0=h0, Om0=om0, Ode0=ode0, Ob_z=jnp.full_like(z, 0.049), Om_z=om0 * (1.0 + z) ** 3 / (om0 * (1.0 + z) ** 3 + ode0), rho_crit=_RHO_CRIT_100 * (hz / 100.0) ** 2, mean_density0=om0 * _RHO_CRIT_100 * (h0 / 100.0) ** 2, pk_grid=pk, dlnpk_dlnk=jnp.full_like(k, -1.4), hmf_grid=hmf, w_log10Mh=wm, w_z=wz, w_lnk=wk, use_little_h=False)

    obs = lambda g: simpson_integrate(g.geom_factor * (simpson_integrate(g.hmf_grid, g.w_log10Mh, axis=0) / g.dchi_dz) * _limber_pk_eval(g, jnp.float64(200.5)), g.w_z)  # noqa: E731
    t0 = np.array([1.0, 67.66, 0.30966], dtype=np.float64)
    gg = jax.jit(jax.grad(obs))(build(jnp.asarray(t0)))
    assert isinstance(gg, CosmologyGrid) and all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(gg))
    for attr in ("pk_grid", "hmf_grid", "geom_factor", "chi"):
        assert float(jnp.linalg.norm(getattr(gg, attr))) > 0.0, f"Zero grad on {attr}"
    gad = np.asarray(jax.jit(jax.grad(lambda t: obs(build(t))))(jnp.asarray(t0)))
    assert np.all(np.isfinite(gad))
    npt.assert_allclose(gad, _fd_vector(lambda t: float(obs(build(jnp.asarray(t)))), t0, eps=1e-6), rtol=1e-7, atol=1e-12)


# 6. ModelSpec.to_vector / from_vector differentiability
def test_model_spec_vector_dict_roundtrip_autodiff():
    """ModelSpec from_vector, to_vector & roundtrip Jacobian preserve exact JAX gradients."""
    spec = _sample_spec()
    model_loss = lambda v: (lambda p: p["eta_max"] ** 2 * jnp.exp(0.3 * (p["log10Mpeak"] - 12.0)) + p["gamma_dust"] * jnp.sin(p["alpha_sat"]))(spec.from_vector(v))  # noqa: E731
    v0 = np.array([12.4, 0.5, -0.2], dtype=np.float64)
    gad = np.asarray(jax.jit(jax.grad(model_loss))(jnp.asarray(v0)))
    mp, eta, alpha = v0
    assert np.all(np.isfinite(gad))
    npt.assert_allclose(gad, np.array([0.3 * eta**2 * math.exp(0.3 * (mp - 12.0)), 2.0 * eta * math.exp(0.3 * (mp - 12.0)), 1.7 * math.cos(alpha)]), rtol=1e-14, atol=1e-15)
    npt.assert_allclose(gad, _fd_vector(lambda v: float(model_loss(jnp.asarray(v))), v0, eps=1e-6), rtol=1e-7, atol=1e-10)

    w = jnp.array([2.5, -1.2, 0.7], dtype=jnp.float64)
    gd = jax.jit(jax.grad(lambda p: jnp.sum(w * spec.to_vector(p) ** 2)))({"log10Mpeak": jnp.float64(12.5), "eta_max": jnp.float64(0.45), "gamma_dust": jnp.float64(1.7), "alpha_sat": jnp.float64(-0.2)})
    npt.assert_allclose(float(gd["log10Mpeak"]), 2.0 * 2.5 * 12.5, rtol=1e-14)
    npt.assert_allclose(float(gd["eta_max"]), 2.0 * (-1.2) * 0.45, rtol=1e-14)
    npt.assert_allclose(float(gd["alpha_sat"]), 2.0 * 0.7 * (-0.2), rtol=1e-14)
    npt.assert_allclose(float(gd["gamma_dust"]), 0.0, atol=1e-15)
    npt.assert_allclose(np.asarray(jax.jit(jax.jacrev(lambda vec: spec.to_vector(spec.from_vector(vec))))(jnp.array([12.6, 0.42, -0.198]))), np.eye(3), rtol=1e-15, atol=1e-15)
