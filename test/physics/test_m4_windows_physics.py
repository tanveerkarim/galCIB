"""Physics and numerical unit tests for Milestone 4, Unit 1 radial windows.

Independent, non-tautological external/analytic oracles covering:
1. ``tail_simpson_weights`` parity with ``scipy.integrate.simpson``, exact
   cubic-polynomial integration, extreme coordinate/value scale invariance,
   and ``jax.grad`` vs. central finite differences w.r.t. grid coordinates.
2. Analytic Einstein--de Sitter cosmology (``E(z) = (1+z)^(3/2)``) + smooth
   Smail ``p(z)``: exact closed-form ``W_g`` and ``W_kappa``, and ``O(Nz^-4)``
   convergence of ``W_mu`` against independent ``scipy.integrate.quad``.
3. First-principles physical invariants, symmetries, and cross-limits:
   normalization, null magnification (``alpha=1`` / ``s=0.4``), antisymmetry,
   linearity and ``alpha = 2.5 s`` equivalence (including z-dependent ``s(z)``),
   endpoints, thin-source-shell limit ``W_mu -> 2(alpha-1) W_kappa``, and CIB
   monopole identity using real pure-JAX M21 SFR + Y23 SED + Planck bandpasses.
4. Strict little-``h`` invariance & massive-neutrino total-matter contract
   (Astropy ``Planck18``, ``sum m_nu = 0.06 eV``), including mock Limber
   integrals (``Cl_gg``, ``Cl_gmu``, ``Cl_mumu``, ``Cl_kk``, ``Cl_kg``,
   ``Cl_II``, ``Cl_gI``), total-matter ``Om0`` vs. ``Ocb0`` sensitivity, and
   pinning the legacy ``survey.window.compute_Wmu`` ``h^2`` bias.
5. Legacy parity against ``survey.window`` (``< 1e-14``), ``test/end2end``
   ``Wg.txt``/``Wmu.txt`` (``< 1e-7``), and ``GalaxySurvey.from_table`` checks.
6. 1st- and 2nd-order AD (``jax.grad`` vs. central FD, ``jax.hessian``
   finiteness), reverse-mode VJP sibling isolation under traced NaN/negative
   inputs, and extreme amplitude stability of ``normalize_pz``.
"""

from fractions import Fraction
from pathlib import Path
import warnings

from astropy.cosmology import Planck18
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import quad, simpson

from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.numerics.config import enable_x64
from galCIB.numerics.quadrature import simpson_integrate, simpson_weights, tail_simpson_weights
from galCIB.physics.cib.emissivity import combine_cib_emissivity
from galCIB.physics.cib.observables import mean_cib_intensity, mean_emissivity
from galCIB.physics.cib.sed import load_planck_bandpasses, sed_y23
from galCIB.physics.cib.sfr import evaluate_sfr
from galCIB.survey.survey import Survey
from galCIB.survey.window import compute_Wcib, compute_Wg, compute_Wmu
from galCIB.tracers.windows import (
    GalaxySurvey,
    cib_geometric_window,
    cib_window,
    cmb_lensing_window,
    galaxy_window,
    galaxy_windows,
    mag_alpha_from_s,
    mag_s_from_alpha,
    magnification_window,
    normalize_pz,
)

enable_x64()

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FILTERS_DIR = _REPO_ROOT / "data" / "minimal" / "filters"
_DNDZ_PATH = _REPO_ROOT / "data" / "minimal" / "gal" / "dndz_extended.p"
_E2E_DIR = _REPO_ROOT / "test" / "end2end"
_C_KM_S = 299792.458
_RHO_CRIT_100 = 2.775366272458e11


def _make_eds_grid(
    n_z: int,
    *,
    z_min: float = 0.05,
    z_max: float = 5.0,
    H0: float = 70.0,
    chi_star: float | None = None,
    use_little_h: bool = False,
) -> CosmologyGrid:
    """Build an exact analytic Einstein--de Sitter (Om0=1, Ode0=0) CosmologyGrid."""
    z = np.linspace(z_min, z_max, n_z, dtype=np.float64)
    k = np.geomspace(1e-3, 1.0, 5, dtype=np.float64)
    Mh = np.geomspace(1e10, 1e14, 5, dtype=np.float64)

    one_p_z = 1.0 + z
    Ez = np.power(one_p_z, 1.5)
    Hz = H0 * Ez
    c_over_H0 = _C_KM_S / H0
    chi_phys = 2.0 * c_over_H0 * (1.0 - np.power(one_p_z, -0.5))
    dchi_dz_phys = c_over_H0 * np.power(one_p_z, -1.5)
    h = H0 / 100.0
    rho_c0 = _RHO_CRIT_100 * (h * h)

    scale = h if use_little_h else 1.0
    k_g = k / scale
    Mh_g = Mh * scale
    chi_g = chi_phys * scale
    dchi_dz_g = dchi_dz_phys * scale
    cs_g = None if chi_star is None else chi_star * scale
    ones_kz = np.ones((k.size, n_z), dtype=np.float64) * (scale**3)
    hmf_g = np.ones((Mh.size, n_z), dtype=np.float64) / (scale**3)

    return CosmologyGrid.from_arrays(
        z=z,
        k=k_g,
        Mh=Mh_g,
        chi=chi_g,
        dchi_dz=dchi_dz_g,
        Hz=Hz,
        H0=H0,
        Om0=1.0,
        Ode0=0.0,
        Ob_z=np.full(n_z, 0.05),
        Om_z=np.ones(n_z),
        Ocb0=1.0,
        Onu0=0.0,
        Ocb_z=np.ones(n_z),
        Onu_z=np.zeros(n_z),
        rho_crit=rho_c0 * (Ez * Ez),
        mean_density0=rho_c0,
        mean_cb_density0=rho_c0,
        pk_grid=ones_kz,
        pk_cb_grid=ones_kz,
        dlnpk_dlnk=np.zeros_like(ones_kz),
        hmf_grid=hmf_g,
        mnu=0.0,
        use_little_h=use_little_h,
        chi_star=cs_g,
        _warn_little_h=False,
    )


def _smail_unnorm(z: np.ndarray | float, z0: float = 0.7, beta: float = 1.5):
    return (z**2) * np.exp(-np.power(z / z0, beta))


def _eds_chi(z: float, H0: float = 70.0) -> float:
    return 2.0 * (_C_KM_S / H0) * (1.0 - (1.0 + z) ** -0.5)


def _eds_dchi_dz(z: float, H0: float = 70.0) -> float:
    return (_C_KM_S / H0) * (1.0 + z) ** -1.5


def _load_e2e_dndz():
    dndz_file = np.load(_DNDZ_PATH, allow_pickle=True)
    zs = dndz_file["zrange"]
    pz = dndz_file["dndz"].mean(axis=0)
    z_tail = np.arange(2.85, 10.05, 0.1)[2:]
    zs = np.concatenate((zs, z_tail)).astype(np.float64)
    pz = np.concatenate((pz, np.zeros_like(z_tail))).astype(np.float64)
    return zs, pz


def _central_fd_scalar(fn, x: np.ndarray, eps: float) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_arr)
    for idx in np.ndindex(x_arr.shape):
        dx = np.zeros_like(x_arr)
        step = eps * max(1.0, abs(float(x_arr[idx])))
        dx[idx] = step
        fp = float(fn(jnp.asarray(x_arr + dx, dtype=jnp.float64)))
        fm = float(fn(jnp.asarray(x_arr - dx, dtype=jnp.float64)))
        grad[idx] = (fp - fm) / (2.0 * step)
    return grad


def _make_nonuniform_grid(n: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if n == 2:
        return np.array([0.2, 1.3], dtype=np.float64)
    spacings = rng.uniform(0.03, 0.4, size=n - 1)
    return np.concatenate(([0.1], 0.1 + np.cumsum(spacings)))


@pytest.fixture(scope="module")
def planck18_pair():
    """Matched physical (use_little_h=False) and little-h (True) Astropy Planck18 pairs."""
    zs = np.linspace(0.05, 4.0, 25, dtype=np.float64)
    ks_p = np.geomspace(1e-3, 10.0, 21, dtype=np.float64)
    Mh_p = np.geomspace(1e9, 1e15, 25, dtype=np.float64)

    cosmo_p = Cosmology(zs, ks_p, Mh_p, use_little_h=False)
    h = float(cosmo_p.h)
    cosmo_h = Cosmology(zs, ks_p / h, Mh_p * h, use_little_h=True)
    return cosmo_p, cosmo_h, cosmo_p.to_jax_grid(), cosmo_h.to_jax_grid()


@pytest.fixture(scope="module")
def planck_bandpasses():
    return load_planck_bandpasses(_FILTERS_DIR, nu_obs=(353, 545, 857))


# ---------------------------------------------------------------------------
# 1. tail_simpson_weights verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 10, 11, 50, 100])
@pytest.mark.parametrize("grid_kind", ["uniform", "nonuniform"])
def test_tail_simpson_weights_matches_scipy(n: int, grid_kind: str):
    """Row-by-row parity against scipy.integrate.simpson(y[i:], x=x[i:])."""
    if grid_kind == "uniform":
        x = np.linspace(0.1, 3.7, n, dtype=np.float64)
    else:
        x = _make_nonuniform_grid(n, seed=100 + n)
    y = np.sin(1.7 * x) + 0.3 * np.cos(0.9 * x * x) + 0.2 * x

    w_mat = np.asarray(tail_simpson_weights(jnp.asarray(x)))
    assert w_mat.shape == (n, n)
    # Strictly upper-triangular
    assert np.all(np.tril(w_mat, k=-1) == 0.0)
    # Final row is zero
    assert np.all(w_mat[-1, :] == 0.0)

    got = w_mat @ y
    ref = np.array(
        [simpson(y[i:], x=x[i:]) for i in range(n - 1)] + [0.0],
        dtype=np.float64,
    )
    npt.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_tail_simpson_exact_cubics_and_quadratics_nonuniform():
    """Exact integration of polynomials: cubics on uniform, quadratics on non-uniform."""
    c0, c1, c2, c3 = 1.3, -0.7, 0.45, -0.12

    # Uniform grid: Simpson is exact for arbitrary cubics on all odd-length suffixes.
    x_u = np.linspace(0.1, 3.1, 21, dtype=np.float64)
    y_cubic_u = c0 + c1 * x_u + c2 * x_u**2 + c3 * x_u**3
    F_cubic_u = c0 * x_u + 0.5 * c1 * x_u**2 + (c2 / 3.0) * x_u**3 + 0.25 * c3 * x_u**4
    w_u = np.asarray(tail_simpson_weights(jnp.asarray(x_u)))
    odd_u = np.array([i for i in range(len(x_u) - 2) if (len(x_u) - i) % 2 == 1])
    npt.assert_allclose((w_u @ y_cubic_u)[odd_u], (F_cubic_u[-1] - F_cubic_u)[odd_u], rtol=1e-12, atol=1e-12)

    # Non-uniform grid: Simpson is exact for arbitrary quadratics on all suffixes len >= 3,
    # and matches scipy.integrate.simpson on arbitrary cubics (degree-3 error when h0 != h1).
    x = _make_nonuniform_grid(21, seed=77)
    w_mat = np.asarray(tail_simpson_weights(jnp.asarray(x)))

    y_quad = c0 + c1 * x + c2 * x**2
    F_quad = c0 * x + 0.5 * c1 * x**2 + (c2 / 3.0) * x**3
    npt.assert_allclose((w_mat @ y_quad)[:-2], (F_quad[-1] - F_quad)[:-2], rtol=1e-13, atol=1e-13)

    y_cubic = y_quad + c3 * x**3
    ref_scipy_cubic = np.array(
        [simpson(y_cubic[i:], x=x[i:]) for i in range(len(x) - 1)] + [0.0],
        dtype=np.float64,
    )
    npt.assert_allclose(w_mat @ y_cubic, ref_scipy_cubic, rtol=1e-13, atol=1e-13)

    # Check length-2 suffix trapezoid rule on linear polynomial.
    y_lin = c0 + c1 * x
    F_lin = c0 * x + 0.5 * c1 * x**2
    assert np.isclose((w_mat @ y_lin)[-2], F_lin[-1] - F_lin[-2], rtol=1e-14, atol=0.0)


def _exact_rational_simpson4_weights(x_vals: tuple[Fraction, ...]) -> tuple[float, ...]:
    """Overflow-free exact Lagrange-quadratic weights for 4-point grid (x0, x1, x2, x3)."""
    x0, x1, x2, x3 = x_vals
    h0 = x1 - x0
    h1 = x2 - x1
    h2 = x3 - x2
    # Exact composite Simpson on [x0, x2]
    w0 = (h0 + h1) * (2 * h0 - h1) / (6 * h0)
    w1 = (h0 + h1) ** 3 / (6 * h0 * h1)
    w2 = (h0 + h1) * (2 * h1 - h0) / (6 * h1)
    # Exact Cartwright quadratic end-panel on [x2, x3] using (x1, x2, x3)
    alpha = h2 * (2 * h2 + 3 * h1) / (6 * (h2 + h1))
    beta = h2 * (h2 + 3 * h1) / 6 / h1
    eta = h2 * h2 * h2 / (6 * h1 * (h2 + h1))
    return (float(w0), float(w1 - eta), float(w2 + beta), float(alpha))


def test_cartwright_extreme_aspect_ratios_and_ad():
    """Overflow-safe Cartwright end panel at extreme aspect ratios (1e110, 1e150, 1e200)."""
    cases = [
        (-2.0, -1.0, 0.0, 1e150),
        (-2e-100, -1e-100, 0.0, 1e100),
        (-2.0, -1.0, 0.0, 1e110),
    ]
    for tup in cases:
        x = jnp.array(tup, dtype=jnp.float64)
        ws = np.asarray(simpson_weights(x))
        wt = np.asarray(tail_simpson_weights(x))
        assert np.all(np.isfinite(ws))
        assert np.all(np.isfinite(wt))
        w_ref = np.array(
            _exact_rational_simpson4_weights(tuple(Fraction(v) for v in tup)),
            dtype=np.float64,
        )
        npt.assert_allclose(ws, w_ref, rtol=1e-13, atol=0.0)
        npt.assert_allclose(wt[0], w_ref, rtol=1e-13, atol=0.0)

    # At x[-1] = 1e155, true mathematical beta = h1^2/(6*h0) ~ 1.67e309 > float64.max:
    # verify zero NaNs (only finite alpha / w0 and expected +/-inf on overflowing beta, -eta).
    x_155 = jnp.array([-2.0, -1.0, 0.0, 1e155], dtype=jnp.float64)
    ws_155 = np.asarray(simpson_weights(x_155))
    wt_155 = np.asarray(tail_simpson_weights(x_155))[0]
    assert not np.any(np.isnan(ws_155))
    assert not np.any(np.isnan(wt_155))
    assert np.isfinite(ws_155[0]) and np.isfinite(ws_155[3])
    assert np.isinf(ws_155[1]) and np.isinf(ws_155[2])
    npt.assert_array_equal(ws_155, wt_155)

    # Finite 1st- and 2nd-order AD at r_e = 1e110 and 1e150.
    for val in (1e110, 1e150):
        x = jnp.array([-2.0, -1.0, 0.0, val], dtype=jnp.float64)
        for idx in (0, 1, 2, 3):
            g_s = np.asarray(jax.grad(lambda z, i=idx: simpson_weights(z)[i])(x))
            h_s = np.asarray(jax.hessian(lambda z, i=idx: simpson_weights(z)[i])(x))
            g_t = np.asarray(jax.grad(lambda z, i=idx: tail_simpson_weights(z)[0, i])(x))
            h_t = np.asarray(jax.hessian(lambda z, i=idx: tail_simpson_weights(z)[0, i])(x))
            assert np.all(np.isfinite(g_s)) and np.all(np.isfinite(h_s))
            assert np.all(np.isfinite(g_t)) and np.all(np.isfinite(h_t))


def test_tail_simpson_duplicate_node_jacrev_vjp_isolation():
    """Duplicate nodes x[0]==x[1] must not leak NaN cotangents into valid row 2."""
    x_dup = jnp.array([0.5, 0.5, 1.0, 2.0], dtype=jnp.float64)
    row2_jac = np.asarray(jax.jit(jax.jacrev(lambda x: tail_simpson_weights(x)[2]))(x_dup))
    assert np.all(np.isfinite(row2_jac))
    # Row 2 is trapezoid [0, 0, 0.5*(x3-x2), 0.5*(x3-x2)]: zero dependence on x0, x1.
    npt.assert_array_equal(row2_jac[:, :2], 0.0)
    npt.assert_allclose(row2_jac[2, 2:], [-0.5, 0.5], rtol=1e-14, atol=0.0)
    npt.assert_allclose(row2_jac[3, 2:], [-0.5, 0.5], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_tail_simpson_extreme_scale_invariance(scale: float):
    """Scale invariance W(s*x) == s * W(x) without overflow/underflow at 1e+/-200."""
    x_base = _make_nonuniform_grid(14, seed=42)
    y_base = np.sin(x_base) + 1.5
    w_base = np.asarray(tail_simpson_weights(jnp.asarray(x_base)))
    int_base = w_base @ y_base

    w_scaled = np.asarray(tail_simpson_weights(jnp.asarray(x_base * scale)))
    assert np.all(np.isfinite(w_scaled))
    npt.assert_allclose(w_scaled / scale, w_base, rtol=1e-13, atol=1e-13)

    # Compensated y-value scaling yields identical finite integrals
    int_scaled = w_scaled @ (y_base / scale)
    assert np.all(np.isfinite(int_scaled))
    npt.assert_allclose(int_scaled, int_base, rtol=1e-13, atol=1e-13)


def test_tail_simpson_grad_vs_finite_difference():
    """jax.grad w.r.t. non-uniform grid x matches central finite differences."""
    x_np = _make_nonuniform_grid(9, seed=314)
    y = jnp.asarray(np.exp(-0.4 * x_np) * (1.0 + 0.5 * np.sin(2.0 * x_np)))
    row_w = jnp.asarray(np.linspace(0.5, 1.8, x_np.size))

    def loss_fn(x):
        w_mat = tail_simpson_weights(x)
        return jnp.sum(row_w * (w_mat @ y))

    g_ad = np.asarray(jax.grad(loss_fn)(jnp.asarray(x_np)))
    g_fd = _central_fd_scalar(loss_fn, x_np, eps=1e-6)
    assert np.all(np.isfinite(g_ad))
    npt.assert_allclose(g_ad, g_fd, rtol=1e-7, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. Analytic Einstein--de Sitter cosmology & O(Nz^-4) convergence
# ---------------------------------------------------------------------------


def test_eds_analytic_wg_and_wkappa():
    """Exact analytic W_g(z) and W_kappa(z) in Einstein--de Sitter cosmology."""
    H0 = 70.0
    z_star = 1090.0
    chi_star = _eds_chi(z_star, H0=H0)
    grid = _make_eds_grid(101, z_min=0.05, z_max=5.0, H0=H0, chi_star=chi_star)
    z_np = np.asarray(grid.z)

    # Analytic normalized Smail distribution (exact norm from scipy.integrate.quad)
    z_norm, _ = quad(_smail_unnorm, float(z_np[0]), float(z_np[-1]), epsrel=1e-13, epsabs=0.0)
    pz_exact = _smail_unnorm(z_np) / z_norm

    dchi_exact = np.array([_eds_dchi_dz(float(zi), H0=H0) for zi in z_np])
    chi_exact = np.array([_eds_chi(float(zi), H0=H0) for zi in z_np])

    wg_jax = np.asarray(galaxy_window(grid, pz_exact, normalize=False))
    wg_ref = pz_exact / dchi_exact
    npt.assert_allclose(wg_jax, wg_ref, rtol=1e-13, atol=0.0)

    wk_jax = np.asarray(cmb_lensing_window(grid))
    wk_ref = (
        1.5
        * 1.0
        * (H0 / _C_KM_S) ** 2
        * (1.0 + z_np)
        * chi_exact
        * ((chi_star - chi_exact) / chi_star)
    )
    npt.assert_allclose(wk_jax, wk_ref, rtol=1e-13, atol=0.0)


def test_eds_wmu_fourth_order_convergence_vs_quad():
    """W_mu converges at O(Nz^-4) against independent scipy.integrate.quad."""
    H0 = 70.0
    mag_alpha = 2.2
    z_min, z_max = 0.05, 5.0
    z_norm, _ = quad(_smail_unnorm, z_min, z_max, epsrel=1e-13, epsabs=0.0)

    def exact_wmu(zi: float) -> float:
        chi_i = _eds_chi(zi, H0=H0)

        def integrand(zp: float) -> float:
            chi_p = _eds_chi(zp, H0=H0)
            p_zp = _smail_unnorm(zp) / z_norm
            return chi_i * (chi_p - chi_i) / chi_p * (mag_alpha - 1.0) * p_zp

        val, _ = quad(integrand, zi, z_max, epsrel=1e-13, epsabs=0.0, limit=200)
        return 3.0 * 1.0 * (H0 / _C_KM_S) ** 2 * (1.0 + zi) * val

    nz_list = [25, 50, 100, 200]
    errs = []
    for n_z in nz_list:
        grid = _make_eds_grid(n_z, z_min=z_min, z_max=z_max, H0=H0)
        z_np = np.asarray(grid.z)
        pz_exact = _smail_unnorm(z_np) / z_norm
        wmu_jax = np.asarray(
            magnification_window(grid, pz_exact, mag_alpha=mag_alpha, normalize=True)
        )
        wmu_ref = np.array([exact_wmu(float(zi)) for zi in z_np], dtype=np.float64)
        rel_err = np.max(np.abs(wmu_jax - wmu_ref)) / np.max(np.abs(wmu_ref))
        errs.append(rel_err)

    # Confirm monotonically shrinking error and O(Nz^-4) log-log slope
    assert errs[-1] < 1e-6
    slope = np.polyfit(np.log(nz_list), np.log(errs), deg=1)[0]
    assert slope <= -3.8, f"Expected O(Nz^-4) convergence (slope <= -3.8), got {slope:.3f} (errs={errs})"


# ---------------------------------------------------------------------------
# 3. Physical invariants, symmetries & cross-limits
# ---------------------------------------------------------------------------


def test_wg_normalization_and_mag_slope_invariants():
    """Integral of (dchi/dz) W_g == 1, null/antisymmetry/linearity/alpha=2.5s invariants."""
    grid = _make_eds_grid(51, z_min=0.05, z_max=4.0)
    z_np = np.asarray(grid.z)
    nz_unnorm = 17.3 * _smail_unnorm(z_np)

    wg = galaxy_window(grid, nz_unnorm, normalize=True)
    norm_check = float(simpson_integrate(grid.dchi_dz * wg, grid.w_z, axis=0))
    assert abs(norm_check - 1.0) < 1e-14

    # Slope helper round-trip & identity 2*(alpha - 1) == 5*s - 2
    s_test = jnp.array([0.0, 0.2, 0.4, 0.89, 1.3], dtype=jnp.float64)
    a_test = mag_alpha_from_s(s_test)
    npt.assert_allclose(mag_s_from_alpha(a_test), s_test, rtol=1e-15, atol=0.0)
    npt.assert_allclose(2.0 * (a_test - 1.0), 5.0 * s_test - 2.0, rtol=1e-15, atol=1e-15)

    # Null magnification at alpha == 1.0 and s == 0.4
    wmu_a1 = np.asarray(magnification_window(grid, nz_unnorm, mag_alpha=1.0))
    wmu_s04 = np.asarray(magnification_window(grid, nz_unnorm, mag_s=0.4))
    npt.assert_array_equal(wmu_a1, np.zeros_like(z_np))
    npt.assert_array_equal(wmu_s04, np.zeros_like(z_np))

    # Antisymmetry: W_mu(1 - delta) == -W_mu(1 + delta)
    delta = 0.65
    wmu_pos = np.asarray(magnification_window(grid, nz_unnorm, mag_alpha=1.0 + delta))
    wmu_neg = np.asarray(magnification_window(grid, nz_unnorm, mag_alpha=1.0 - delta))
    npt.assert_allclose(wmu_neg, -wmu_pos, rtol=1e-14, atol=0.0)

    # Linearity in (alpha - 1) / (5s - 2)
    scale_fac = 3.25
    wmu_scaled = np.asarray(
        magnification_window(grid, nz_unnorm, mag_alpha=1.0 + scale_fac * delta)
    )
    npt.assert_allclose(wmu_scaled, scale_fac * wmu_pos, rtol=1e-13, atol=0.0)

    # Equivalence W_mu(mag_s=s) == W_mu(mag_alpha=2.5*s) including z-dependent s(z)
    s_z = 0.4 + 0.5 * np.tanh(z_np - 1.2) + 0.15 * np.sin(z_np)
    wmu_from_s = np.asarray(magnification_window(grid, nz_unnorm, mag_s=s_z))
    wmu_from_a = np.asarray(magnification_window(grid, nz_unnorm, mag_alpha=2.5 * s_z))
    npt.assert_allclose(wmu_from_s, wmu_from_a, rtol=1e-14, atol=0.0)

    # Endpoint behavior: W_mu(z_max) == 0.0
    assert wmu_pos[-1] == 0.0


def test_wkappa_cutoff_and_thin_source_shell_limit():
    """W_kappa == 0 for chi >= chi_star; narrow p(z) converges to 2(alpha-1) W_kappa."""
    H0 = 70.0
    grid_base = _make_eds_grid(401, z_min=0.05, z_max=3.0, H0=H0)
    idx_s = int(np.argmin(np.abs(np.asarray(grid_base.z) - 2.0)))
    z_s = float(grid_base.z[idx_s])
    chi_s = float(grid_base.chi[idx_s])  # Exact grid node to test chi == chi_star
    grid = grid_base.with_overrides(chi_star=chi_s)
    z_np = np.asarray(grid.z)
    chi_np = np.asarray(grid.chi)

    wk = np.asarray(cmb_lensing_window(grid))
    behind_or_at = chi_np >= chi_s
    assert np.any(chi_np == chi_s)  # Exact equality point tested
    assert np.any(chi_np > chi_s)
    npt.assert_array_equal(wk[behind_or_at], 0.0)
    assert np.all(wk[~behind_or_at] > 0.0)

    # Thin Gaussian source shell around z_s: W_mu -> 2*(alpha - 1) * W_kappa(chi_star=chi(z_s))
    mag_alpha = 2.3
    rel_errs = []
    # Restrict comparison well in front of the shell (z <= 1.5)
    in_front = z_np <= 1.5
    target = 2.0 * (mag_alpha - 1.0) * wk[in_front]
    for sigma_z in (0.08, 0.04, 0.02):
        pz_shell = np.exp(-0.5 * ((z_np - z_s) / sigma_z) ** 2)
        wmu_shell = np.asarray(
            magnification_window(grid, pz_shell, mag_alpha=mag_alpha, normalize=True)
        )
        rel_err = np.max(np.abs(wmu_shell[in_front] - target)) / np.max(np.abs(target))
        rel_errs.append(rel_err)

    assert rel_errs[0] > rel_errs[1] > rel_errs[2]
    assert rel_errs[-1] < 5e-3


def test_cib_monopole_identity_with_real_m21_y23(planck18_pair, planck_bandpasses):
    """int (dchi/dz) W_{I_nu}(z) dz == mean_cib_intensity to < 1e-13."""
    _, _, grid_p, _ = planck18_pair
    sfr = evaluate_sfr(grid_p, model="M21")
    snu = sed_y23(grid_p, planck_bandpasses)
    em = combine_cib_emissivity(grid_p, sfr, snu, nu_eff_ghz=planck_bandpasses.nu_eff_ghz)

    jbar = mean_emissivity(grid_p, em)
    w_cib = cib_window(grid_p, jbar)
    w_geom = cib_geometric_window(grid_p)
    npt.assert_allclose(np.asarray(w_geom), 1.0 / (1.0 + np.asarray(grid_p.z)), rtol=1e-15, atol=0.0)
    npt.assert_allclose(np.asarray(w_cib), np.asarray(jbar) * np.asarray(w_geom)[None, :], rtol=1e-15, atol=0.0)

    i_from_win = simpson_integrate(w_cib * grid_p.dchi_dz[None, :], grid_p.w_z, axis=1)
    i_ref = mean_cib_intensity(grid_p, em, units="Jy/sr")
    assert np.all(np.asarray(i_ref) > 0.0)
    npt.assert_allclose(np.asarray(i_from_win), np.asarray(i_ref), rtol=1e-13, atol=0.0)


# ---------------------------------------------------------------------------
# 4. Strict little-h invariance & massive-neutrino total-matter contract
# ---------------------------------------------------------------------------


def test_planck18_little_h_invariance_and_limber_integrals(planck18_pair, planck_bandpasses):
    """Exact little-h scaling (h * W_h / W_p == 1) and h-invariant Limber integrals."""
    cosmo_p, cosmo_h, grid_p, grid_h = planck18_pair
    h = float(cosmo_p.h)
    assert float(cosmo_p.mnu) > 0.0  # Massive neutrinos active

    # chi_star_mpc matches to < 1e-13
    npt.assert_allclose(
        float(grid_h.chi_star_mpc), float(grid_p.chi_star_mpc), rtol=1e-13, atol=0.0
    )
    npt.assert_allclose(
        float(grid_h.chi_star), float(grid_p.chi_star) * h, rtol=1e-13, atol=0.0
    )

    z_np = np.asarray(grid_p.z)
    nz = _smail_unnorm(z_np, z0=0.65, beta=1.5)
    alpha_z = 2.1 + 0.3 * np.sin(z_np)

    wg_p = np.asarray(galaxy_window(grid_p, nz))
    wg_h = np.asarray(galaxy_window(grid_h, nz))
    wmu_p = np.asarray(magnification_window(grid_p, nz, mag_alpha=alpha_z))
    wmu_h = np.asarray(magnification_window(grid_h, nz, mag_alpha=alpha_z))
    wk_p = np.asarray(cmb_lensing_window(grid_p))
    wk_h = np.asarray(cmb_lensing_window(grid_h))

    # Real Y23 + M21 emissivity with matching log10Mpeak + log10(h)
    mpeak_p = 12.94
    sfr_p = evaluate_sfr(
        grid_p,
        params={"eta_max": 0.42, "log10Mpeak": mpeak_p, "sigmaM0": 1.75, "tau": 1.17, "zc": 1.5},
        model="M21",
    )
    sfr_h = evaluate_sfr(
        grid_h,
        params={
            "eta_max": 0.42,
            "log10Mpeak": mpeak_p + np.log10(h),
            "sigmaM0": 1.75,
            "tau": 1.17,
            "zc": 1.5,
        },
        model="M21",
    )
    snu_p = sed_y23(grid_p, planck_bandpasses)
    snu_h = sed_y23(grid_h, planck_bandpasses)
    em_p = combine_cib_emissivity(grid_p, sfr_p, snu_p, nu_eff_ghz=planck_bandpasses.nu_eff_ghz)
    em_h = combine_cib_emissivity(grid_h, sfr_h, snu_h, nu_eff_ghz=planck_bandpasses.nu_eff_ghz)
    jbar_p = mean_emissivity(grid_p, em_p)
    jbar_h = mean_emissivity(grid_h, em_h)
    wcib_p = np.asarray(cib_window(grid_p, jbar_p))
    wcib_h = np.asarray(cib_window(grid_h, jbar_h))

    npt.assert_allclose((h * wg_h) / wg_p, 1.0, rtol=1e-12, atol=0.0)
    # Exclude z_max where W_mu == 0 exactly
    assert wmu_p[-1] == 0.0 and wmu_h[-1] == 0.0
    npt.assert_allclose((h * wmu_h[:-1]) / wmu_p[:-1], 1.0, rtol=1e-12, atol=0.0)
    npt.assert_allclose((h * wk_h) / wk_p, 1.0, rtol=1e-12, atol=0.0)
    npt.assert_allclose((h * wcib_h) / wcib_p, 1.0, rtol=1e-12, atol=0.0)

    # Mock Limber integrals at ell = 300 using interpolated P_mm (lensing/mag) and P_cb (gal/CIB)
    ell = 300.0
    k_limber_p = (ell + 0.5) / np.asarray(grid_p.chi)
    k_limber_h = (ell + 0.5) / np.asarray(grid_h.chi)
    # Verify k_h == k_p / h
    npt.assert_allclose(k_limber_h, k_limber_p / h, rtol=1e-13, atol=0.0)

    logk_p = np.log(np.asarray(grid_p.k))
    logk_h = np.log(np.asarray(grid_h.k))
    pmm_p = np.array(
        [np.exp(np.interp(np.log(k_limber_p[i]), logk_p, np.log(np.asarray(grid_p.pk_grid)[:, i]))) for i in range(grid_p.Nz)]
    )
    pmm_h = np.array(
        [np.exp(np.interp(np.log(k_limber_h[i]), logk_h, np.log(np.asarray(grid_h.pk_grid)[:, i]))) for i in range(grid_h.Nz)]
    )
    pcb_p = np.array(
        [np.exp(np.interp(np.log(k_limber_p[i]), logk_p, np.log(np.asarray(grid_p.pk_cb_grid)[:, i]))) for i in range(grid_p.Nz)]
    )
    pcb_h = np.array(
        [np.exp(np.interp(np.log(k_limber_h[i]), logk_h, np.log(np.asarray(grid_h.pk_cb_grid)[:, i]))) for i in range(grid_h.Nz)]
    )

    def _limber(grid, wx, wy, pk_z):
        return float(simpson_integrate(grid.geom_factor * jnp.asarray(wx) * jnp.asarray(wy) * jnp.asarray(pk_z), grid.w_z, axis=0))

    # Normalized CIB kernel uses band 1 (545 GHz)
    wi_p = wcib_p[1]
    wi_h = wcib_h[1]
    # Mock cross power spectra with distinct amplitudes scaling as h^3 on little-h grid
    p_gg_p, p_gg_h = 2.1 * pcb_p, 2.1 * pcb_h
    p_gI_p, p_gI_h = 1.7 * pcb_p, 1.7 * pcb_h
    p_II_p, p_II_h = 3.4 * pcb_p, 3.4 * pcb_h

    pairs = {
        "Cl_gg": (_limber(grid_p, wg_p, wg_p, p_gg_p), _limber(grid_h, wg_h, wg_h, p_gg_h)),
        "Cl_gmu": (_limber(grid_p, wg_p, wmu_p, pmm_p), _limber(grid_h, wg_h, wmu_h, pmm_h)),
        "Cl_mumu": (_limber(grid_p, wmu_p, wmu_p, pmm_p), _limber(grid_h, wmu_h, wmu_h, pmm_h)),
        "Cl_kk": (_limber(grid_p, wk_p, wk_p, pmm_p), _limber(grid_h, wk_h, wk_h, pmm_h)),
        "Cl_kg": (_limber(grid_p, wk_p, wg_p, pmm_p), _limber(grid_h, wk_h, wg_h, pmm_h)),
        "Cl_II": (_limber(grid_p, wi_p, wi_p, p_II_p), _limber(grid_h, wi_h, wi_h, p_II_h)),
        "Cl_gI": (_limber(grid_p, wg_p, wi_p, p_gI_p), _limber(grid_h, wg_h, wi_h, p_gI_h)),
    }
    for name, (val_p, val_h) in pairs.items():
        assert val_p != 0.0
        npt.assert_allclose(val_h / val_p, 1.0, rtol=1e-12, atol=0.0, err_msg=f"{name} violated h-invariance")

    # Documented legacy survey.window.compute_Wmu h^2 bias on use_little_h=True
    wmu_leg_h = compute_Wmu(z_np, np.asarray(normalize_pz(grid_h, nz)), alpha_z, cosmo_h)
    npt.assert_allclose(wmu_leg_h[:-1] / wmu_h[:-1], h * h, rtol=1e-12, atol=0.0)


def test_magnification_window_extreme_chi_scale():
    """W_mu and dW_mu/dchi remain finite and accurate for chi scaled by 1e-200 .. 1e200."""
    grid_base = _make_eds_grid(21, z_min=0.1, z_max=3.5)
    nz = _smail_unnorm(np.asarray(grid_base.z))
    wmu_base = np.asarray(magnification_window(grid_base, nz, mag_alpha=2.2))
    assert np.all(np.isfinite(wmu_base)) and np.max(np.abs(wmu_base[:-1])) > 0.0

    row_w = jnp.asarray(np.linspace(0.7, 1.3, grid_base.Nz))
    g_base = np.asarray(
        jax.grad(lambda c: jnp.sum(row_w * magnification_window(grid_base.with_overrides(chi=c), nz, mag_alpha=2.2)))(
            grid_base.chi
        )
    )
    for scale in (1e-200, 1e200):
        # Compensate c_km_s by sqrt(scale) so (H0/c)^2 * chi stays O(1) while
        # raw chi_i * ((chi_j - chi_i) / chi_j) sits at ~1e+/-200.
        sqrt_s = float(np.sqrt(scale))
        g_ext = grid_base.with_overrides(
            chi=grid_base.chi * scale,
            c_km_s=float(grid_base.c_km_s) * sqrt_s,
        )
        wmu_ext = np.asarray(magnification_window(g_ext, nz, mag_alpha=2.2))
        assert np.all(np.isfinite(wmu_ext))
        npt.assert_allclose(wmu_ext[:-1], wmu_base[:-1], rtol=1e-12, atol=0.0)

        g_ext_dchi = np.asarray(
            jax.grad(lambda c: jnp.sum(row_w * magnification_window(g_ext.with_overrides(chi=c), nz, mag_alpha=2.2)))(
                g_ext.chi
            )
        )
        assert np.all(np.isfinite(g_ext_dchi))
        npt.assert_allclose(g_ext_dchi * scale, g_base, rtol=1e-12, atol=0.0)


def test_wmu_and_wkappa_non_conflated_om0_vs_ocb0(planck18_pair):
    """W_mu and W_kappa depend strictly on total-matter Om0 and NOT on Ocb0."""
    _, _, grid_p, _ = planck18_pair
    om0 = float(grid_p.Om0)
    ocb0 = float(grid_p.Ocb0)
    assert om0 > ocb0  # sum m_nu = 0.06 eV guarantees distinct Om0 and Ocb0

    nz = _smail_unnorm(np.asarray(grid_p.z))
    wmu_tot = np.asarray(magnification_window(grid_p, nz, mag_alpha=2.2))
    wk_tot = np.asarray(cmb_lensing_window(grid_p))

    # 1. Hold Om0 fixed, perturb Ocb0 downward: W_mu and W_kappa must be bit-identical.
    ocb0_pert = 0.85 * ocb0
    grid_ocb_pert = grid_p.with_overrides(
        Ocb0=ocb0_pert,
        Onu0=om0 - ocb0_pert,
        Ocb_z=0.85 * np.asarray(grid_p.Ocb_z),
        Onu_z=np.asarray(grid_p.Om_z) - 0.85 * np.asarray(grid_p.Ocb_z),
    )
    npt.assert_array_equal(
        np.asarray(magnification_window(grid_ocb_pert, nz, mag_alpha=2.2)), wmu_tot
    )
    npt.assert_array_equal(np.asarray(cmb_lensing_window(grid_ocb_pert)), wk_tot)

    # 2. Hold Ocb0 fixed, perturb Om0 upward (preserving Ocb0 <= Om0): exact linear scaling.
    om0_pert = om0 + 0.05
    grid_om0_pert = grid_p.with_overrides(Om0=om0_pert, Onu0=om0_pert - ocb0)
    npt.assert_allclose(
        np.asarray(magnification_window(grid_om0_pert, nz, mag_alpha=2.2))[:-1] / wmu_tot[:-1],
        om0_pert / om0,
        rtol=1e-14,
        atol=0.0,
    )
    npt.assert_allclose(
        np.asarray(cmb_lensing_window(grid_om0_pert)) / wk_tot,
        om0_pert / om0,
        rtol=1e-14,
        atol=0.0,
    )

    # 3. Also compare Om0=Ocb0 (massless limit override) against Om0=total matter.
    grid_ocb_only = grid_p.with_overrides(Om0=ocb0, Ocb0=ocb0, Onu0=0.0)
    npt.assert_allclose(
        np.asarray(magnification_window(grid_ocb_only, nz, mag_alpha=2.2))[:-1] / wmu_tot[:-1],
        ocb0 / om0,
        rtol=1e-14,
        atol=0.0,
    )
    npt.assert_allclose(
        np.asarray(cmb_lensing_window(grid_ocb_only)) / wk_tot,
        ocb0 / om0,
        rtol=1e-14,
        atol=0.0,
    )


def test_external_chi_star_and_physical_magnitude_sanity(planck18_pair, planck_bandpasses):
    """CAMB chi_star vs Astropy Planck18, DESI ELG window magnitudes, and CIB downsizing."""
    cosmo_p, _, grid_p, _ = planck18_pair

    # External chi_star oracle: Astropy Planck18.comoving_distance(z_star)
    chi_star_astropy = float(Planck18.comoving_distance(cosmo_p.z_star).value)
    npt.assert_allclose(cosmo_p.chi_star, chi_star_astropy, rtol=1e-4, atol=0.0)

    # Physical DESI ELG window magnitude sanity on Planck18
    zs_elg, pz_elg_raw = _load_e2e_dndz()
    grid_elg = Cosmology(zs_elg, np.geomspace(1e-3, 1.0, 5), np.geomspace(1e10, 1e14, 5), use_little_h=False).to_jax_grid()
    wg_elg = np.asarray(galaxy_window(grid_elg, pz_elg_raw, normalize=True))
    wmu_elg = np.asarray(magnification_window(grid_elg, pz_elg_raw, mag_alpha=2.225, normalize=True))
    wk_elg = np.asarray(cmb_lensing_window(grid_elg))

    assert np.all(wg_elg >= 0.0) and 1e-4 < np.max(wg_elg) < 5e-3
    assert np.all(wmu_elg >= 0.0) and 1e-5 < np.max(wmu_elg) < 5e-4
    assert np.all(wk_elg > 0.0) and 1e-4 < np.max(wk_elg) < 2e-3
    # At z ~ 2, CMB lensing W_kappa ~ 2-3e-4 Mpc^-1 (and grows with (1+z)*chi through z=10)
    idx_z2 = int(np.argmin(np.abs(zs_elg - 2.0)))
    assert 1e-4 < float(wk_elg[idx_z2]) < 5e-4
    # DESI ELG W_g peaks around z ~ 0.8 - 1.5
    z_wg_peak = float(zs_elg[int(np.argmax(wg_elg))])
    assert 0.8 <= z_wg_peak <= 1.5

    # CIB monopole ordering & redshift-frequency downsizing on Planck18
    sfr = evaluate_sfr(grid_p, model="M21")
    snu = sed_y23(grid_p, planck_bandpasses)
    em = combine_cib_emissivity(grid_p, sfr, snu, nu_eff_ghz=planck_bandpasses.nu_eff_ghz)
    i_nu = np.asarray(mean_cib_intensity(grid_p, em, units="Jy/sr"))
    assert i_nu[2] > i_nu[1] > i_nu[0] > 0.0  # I_857 > I_545 > I_353

    jbar = mean_emissivity(grid_p, em)
    wcib = np.asarray(cib_window(grid_p, jbar))
    dI_dz = wcib * np.asarray(grid_p.dchi_dz)[None, :]
    z_np = np.asarray(grid_p.z)
    z_peaks_wcib = [float(z_np[int(np.argmax(wcib[i]))]) for i in range(3)]
    z_peaks_dIdz = [float(z_np[int(np.argmax(dI_dz[i]))]) for i in range(3)]
    assert z_peaks_wcib[2] < z_peaks_wcib[1] < z_peaks_wcib[0]  # z_peak(857) < z_peak(545) < z_peak(353)
    assert z_peaks_dIdz[2] < z_peaks_dIdz[1] < z_peaks_dIdz[0]


# ---------------------------------------------------------------------------
# 5. Legacy parity & GalaxySurvey.from_table
# ---------------------------------------------------------------------------


def test_legacy_parity_and_end2end_baselines():
    """Match legacy compute_Wg/compute_Wmu (< 1e-14) and end2end .txt (< 1e-7)."""
    zs, pz = _load_e2e_dndz()
    ks = np.logspace(-3, 1, 50)
    Mh = np.logspace(7, 15, 20)
    cosmo = Cosmology(zs, ks, Mh, preset="planck18_massless", use_little_h=False)
    grid = cosmo.to_jax_grid()

    mag_alpha = 2.225
    legacy_survey = Survey(z=zs, pz=pz, mag_alpha=mag_alpha, name="e2e")
    legacy_survey.compute_windows(cosmo)

    wg_jax = np.asarray(galaxy_window(grid, pz, normalize=False))
    wmu_jax = np.asarray(
        magnification_window(grid, pz, mag_alpha=mag_alpha, normalize=False)
    )
    wcib_leg = compute_Wcib(zs)
    wcib_geom = np.asarray(cib_geometric_window(grid))

    npt.assert_allclose(wg_jax, compute_Wg(pz, cosmo=cosmo), rtol=1e-14, atol=1e-14)
    npt.assert_allclose(wmu_jax, compute_Wmu(zs, pz, legacy_survey.mag_alpha, cosmo), rtol=1e-14, atol=1e-14)
    npt.assert_allclose(wcib_geom, wcib_leg, rtol=1e-15, atol=0.0)

    expected_wg = np.loadtxt(_E2E_DIR / "Wg.txt")
    expected_wmu = np.loadtxt(_E2E_DIR / "Wmu.txt")
    npt.assert_allclose(wg_jax, expected_wg, rtol=1e-7, atol=0.0)
    npt.assert_allclose(wmu_jax, expected_wmu, rtol=1e-7, atol=0.0)


def test_galaxy_survey_from_table_preserves_ntot_and_pz():
    """GalaxySurvey.from_table preserves Ntot_deg2 and p(z) normalization cleanly."""
    zs, pz_raw = _load_e2e_dndz()
    grid = _make_eds_grid(41, z_min=float(zs[0]), z_max=float(zs[-1]))

    # Interpret input table as dndz_per_deg2 scaled to realistic ELG density
    expected_ntot = 1200.0
    table_norm = simpson(pz_raw, x=zs)
    nz_in = (pz_raw / table_norm) * expected_ntot

    survey = GalaxySurvey.from_table(
        zs, nz_in, grid, kind="dndz_per_deg2", mag_s=0.89, name="ELG"
    )
    assert survey.has_magnification
    assert survey.has_dndz

    # Check pz integrates to 1.0 on grid.z
    pz_int = float(simpson_integrate(survey.pz, grid.w_z, axis=0))
    assert abs(pz_int - 1.0) < 1e-14

    # Check Ntot_deg2 matches exact Simpson integral of interpolated dndz_per_deg2
    nz_interp_ref = np.interp(np.asarray(grid.z), zs, nz_in, left=0.0, right=0.0)
    ntot_ref = float(simpson(nz_interp_ref, x=np.asarray(grid.z)))
    npt.assert_allclose(float(survey.Ntot_deg2), ntot_ref, rtol=1e-14, atol=0.0)
    # Also close to input table integral (interpolated onto 41 nodes)
    npt.assert_allclose(float(survey.Ntot_deg2), expected_ntot, rtol=1e-2, atol=0.0)
    npt.assert_allclose(
        np.asarray(survey.dndz_per_deg2),
        np.asarray(survey.pz) * float(survey.Ntot_deg2),
        rtol=1e-14,
        atol=0.0,
    )

    wins = galaxy_windows(grid, survey)
    assert wins.has_magnification
    npt.assert_allclose(
        float(simpson_integrate(grid.dchi_dz * wins.Wg, grid.w_z, axis=0)),
        1.0,
        rtol=1e-14,
        atol=0.0,
    )


def test_galaxy_survey_mode2_partial_slice_preserves_counts():
    """Mode-2 partial slice (int p = 0.40, Ntot=1000) warns at 1% and preserves int dndz == 400."""
    grid = _make_eds_grid(41, z_min=0.05, z_max=4.0)
    pz_full = np.asarray(normalize_pz(grid, _smail_unnorm(np.asarray(grid.z))))
    p_partial = 0.40 * pz_full

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        survey = GalaxySurvey.from_grid(
            grid,
            dndz_per_deg2_normed=p_partial,
            Ntot_deg2=1000.0,
            normalize=True,
            name="partial_slice",
        )

    user_warns = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert any("Are you sure" in m and "1%" in m for m in user_warns), user_warns

    dndz_int = float(simpson_integrate(survey.dndz_per_deg2, grid.w_z, axis=0))
    npt.assert_allclose(dndz_int, 400.0, rtol=1e-13, atol=0.0)
    npt.assert_allclose(float(survey.Ntot_deg2), 400.0, rtol=1e-13, atol=0.0)

    # With normalize=True, survey.pz integrates to 1.0 -> int (dchi/dz) W_g dz == 1.0.
    pz_int = float(simpson_integrate(survey.pz, grid.w_z, axis=0))
    assert abs(pz_int - 1.0) < 1e-14
    wg = galaxy_window(grid, survey.pz, normalize=False)
    npt.assert_allclose(
        float(simpson_integrate(grid.dchi_dz * wg, grid.w_z, axis=0)),
        1.0,
        rtol=1e-14,
        atol=0.0,
    )


# ---------------------------------------------------------------------------
# 6. 1st- and 2nd-order AD, VJP isolation & extreme amplitude stability
# ---------------------------------------------------------------------------


def test_first_order_grad_vs_central_fd_all_inputs():
    """jax.grad matches central FD (rtol < 1e-6) for all window parameters & grid leaves."""
    grid = _make_eds_grid(13, z_min=0.1, z_max=3.5, chi_star=_eds_chi(100.0))
    z_np = np.asarray(grid.z)
    nz_np = _smail_unnorm(z_np)
    alpha_np = 1.8 + 0.25 * np.cos(z_np)
    s_np = 0.4 * alpha_np
    jbar_np = np.vstack([
        1.2e3 * np.exp(-0.5 * ((z_np - 1.5) / 0.8) ** 2),
        2.5e3 * np.exp(-0.5 * ((z_np - 1.1) / 0.7) ** 2),
    ])
    row_w = jnp.asarray(np.linspace(0.6, 1.4, grid.Nz))
    band_w = jnp.asarray([0.7, 1.3])

    def check(fn, x0, eps=1e-6, rtol=1e-6):
        g_ad = np.asarray(jax.grad(fn)(jnp.asarray(x0)))
        g_fd = _central_fd_scalar(fn, x0, eps=eps)
        assert np.all(np.isfinite(g_ad))
        npt.assert_allclose(g_ad, g_fd, rtol=rtol, atol=1e-12)

    # w.r.t. nz
    check(lambda n: jnp.sum(row_w * galaxy_window(grid, n, normalize=True)) * 1e4, nz_np)
    check(lambda n: jnp.sum(row_w * magnification_window(grid, n, mag_alpha=alpha_np)) * 1e6, nz_np)

    # w.r.t. mag_alpha and mag_s (both vector and scalar)
    check(lambda a: jnp.sum(row_w * magnification_window(grid, nz_np, mag_alpha=a)) * 1e6, alpha_np)
    check(lambda s: jnp.sum(row_w * magnification_window(grid, nz_np, mag_s=s)) * 1e6, s_np)
    check(lambda a: jnp.sum(row_w * magnification_window(grid, nz_np, mag_alpha=a)) * 1e6, np.array(2.2))
    check(lambda s: jnp.sum(row_w * magnification_window(grid, nz_np, mag_s=s)) * 1e6, np.array(0.88))

    # w.r.t. jbar
    check(lambda j: jnp.sum(band_w[:, None] * row_w[None, :] * cib_window(grid, j)) * 1e-3, jbar_np)

    # w.r.t. chi_star
    check(lambda cs: jnp.sum(row_w * cmb_lensing_window(grid, chi_star=cs)) * 1e6, np.array(float(grid.chi_star)))

    # w.r.t. CosmologyGrid leaves: chi, dchi_dz, Om0, H0
    def loss_chi(chi):
        g = grid.with_overrides(chi=chi)
        return (
            jnp.sum(row_w * magnification_window(g, nz_np, mag_alpha=alpha_np))
            + jnp.sum(row_w * cmb_lensing_window(g))
        ) * 1e6

    check(loss_chi, np.asarray(grid.chi), eps=1e-6)

    def loss_dchi(dchi):
        g = grid.with_overrides(dchi_dz=dchi)
        return jnp.sum(row_w * galaxy_window(g, nz_np, normalize=True)) * 1e4

    check(loss_dchi, np.asarray(grid.dchi_dz), eps=1e-6)

    # Grid with Onu0 > 0 so perturbing Om0 downward in central FD preserves Ocb0 <= Om0.
    grid_nu = grid.with_overrides(
        Ocb0=0.95,
        Onu0=0.05,
        Ocb_z=np.full(grid.Nz, 0.95),
        Onu_z=np.full(grid.Nz, 0.05),
    )

    def loss_om0(om0):
        g = grid_nu.with_overrides(Om0=om0)
        return (
            jnp.sum(row_w * magnification_window(g, nz_np, mag_alpha=alpha_np))
            + jnp.sum(row_w * cmb_lensing_window(g))
        ) * 1e6

    check(loss_om0, np.array(float(grid_nu.Om0)), eps=1e-6)

    def loss_h0(H0):
        g = grid.with_overrides(H0=H0)
        return (
            jnp.sum(row_w * magnification_window(g, nz_np, mag_alpha=alpha_np))
            + jnp.sum(row_w * cmb_lensing_window(g))
        ) * 1e6

    check(loss_h0, np.array(float(grid.H0)), eps=1e-6)

    # Finite jax.grad w.r.t. grid.z (flows through tail_simpson_weights, (1+z), and w_z)
    def loss_z(z_in):
        g = grid.with_overrides(z=z_in)
        return (
            jnp.sum(row_w * galaxy_window(g, nz_np, normalize=True)) * 1e4
            + jnp.sum(row_w * magnification_window(g, nz_np, mag_alpha=alpha_np)) * 1e6
            + jnp.sum(row_w * cmb_lensing_window(g)) * 1e6
            + jnp.sum(band_w[:, None] * row_w[None, :] * cib_window(g, jbar_np)) * 1e-3
        )

    g_z = np.asarray(jax.grad(loss_z)(grid.z))
    assert np.all(np.isfinite(g_z))
    npt.assert_allclose(g_z, _central_fd_scalar(loss_z, z_np, eps=1e-6), rtol=1e-5, atol=1e-9)


def test_hessian_finiteness_at_boundaries():
    """jax.hessian stays finite at mag_s=0.4 (W_mu=0), zero-padded pz, and chi >= chi_star."""
    z_star = 1.8
    chi_s = _eds_chi(z_star, H0=70.0)
    grid = _make_eds_grid(11, z_min=0.1, z_max=3.0, H0=70.0, chi_star=chi_s)
    z_np = np.asarray(grid.z)
    # Zero-padded pz tail
    pz_pad = np.where(z_np <= 2.1, _smail_unnorm(z_np), 0.0)
    row_w = jnp.asarray(np.linspace(0.7, 1.3, grid.Nz))

    # Hessian w.r.t. mag_s at mag_s = 0.4 is exact 0.0 (linear in mag_s)
    hess_s = jax.hessian(
        lambda s: jnp.sum(row_w * magnification_window(grid, pz_pad, mag_s=s)) * 1e6
    )(jnp.array(0.4))
    assert float(hess_s) == 0.0

    hess_nz = jax.hessian(
        lambda n: jnp.sum(row_w * magnification_window(grid, n, mag_s=0.4)) * 1e6
    )(jnp.asarray(pz_pad))
    assert np.all(np.isfinite(np.asarray(hess_nz)))

    # Hessian w.r.t. (chi_star, Om0) with grid nodes spanning chi <, ==, > chi_star
    def wk_loss(params):
        cs, om0 = params[0], params[1]
        g = grid.with_overrides(Om0=om0)
        return jnp.sum(row_w * cmb_lensing_window(g, chi_star=cs)) * 1e6

    hess_wk = np.asarray(jax.hessian(wk_loss)(jnp.array([chi_s, 1.0])))
    assert np.all(np.isfinite(hess_wk))
    npt.assert_allclose(hess_wk, hess_wk.T, rtol=1e-13, atol=1e-15)


def test_reverse_mode_vjp_isolation_under_traced_bad_entries():
    """Traced NaN / negative entries NaN only affected outputs and never leak VJPs."""
    grid = _make_eds_grid(9, z_min=0.1, z_max=2.5)
    z_np = np.asarray(grid.z)
    nz_clean = _smail_unnorm(z_np)
    alpha_clean = np.full_like(z_np, 2.2)
    jbar_clean = np.linspace(1.0, 2.0, z_np.size)
    bad_idx = 4

    # 1. jbar: NaN at index 4 affects ONLY index 4
    jbar_bad = jbar_clean.copy()
    jbar_bad[bad_idx] = np.nan
    wcib_jit = jax.jit(lambda j: cib_window(grid, j))
    wcib_val = np.asarray(wcib_jit(jnp.asarray(jbar_bad)))
    assert np.isnan(wcib_val[bad_idx])
    assert np.all(np.isfinite(np.delete(wcib_val, bad_idx)))

    g_jbar = np.asarray(
        jax.jit(jax.grad(lambda j: jnp.sum(jnp.delete(cib_window(grid, j), bad_idx))))(
            jnp.asarray(jbar_bad)
        )
    )
    assert np.all(np.isfinite(g_jbar))
    assert g_jbar[bad_idx] == 0.0
    assert np.all(g_jbar[np.arange(z_np.size) != bad_idx] > 0.0)

    # 2. alpha_z: NaN at index 4 affects rows i <= 4 only; rows i > 4 remain finite & VJP-clean
    alpha_bad = alpha_clean.copy()
    alpha_bad[bad_idx] = np.nan
    wmu_a_val = np.asarray(
        jax.jit(lambda a: magnification_window(grid, nz_clean, mag_alpha=a, normalize=False))(
            jnp.asarray(alpha_bad)
        )
    )
    assert np.all(np.isnan(wmu_a_val[: bad_idx + 1]))
    assert np.all(np.isfinite(wmu_a_val[bad_idx + 1 :]))

    g_alpha = np.asarray(
        jax.jit(
            jax.grad(
                lambda a: jnp.sum(
                    magnification_window(grid, nz_clean, mag_alpha=a, normalize=False)[bad_idx + 1 :]
                )
            )
        )(jnp.asarray(alpha_bad))
    )
    assert np.all(np.isfinite(g_alpha))
    assert np.all(g_alpha[: bad_idx + 1] == 0.0)
    assert np.any(g_alpha[bad_idx + 1 :] > 0.0)

    # 3. nz (normalize=False): negative entry at index 4 in W_g and W_mu
    nz_bad = nz_clean.copy()
    nz_bad[bad_idx] = -1.0
    wg_val = np.asarray(
        jax.jit(lambda n: galaxy_window(grid, n, normalize=False))(jnp.asarray(nz_bad))
    )
    assert np.isnan(wg_val[bad_idx])
    assert np.all(np.isfinite(np.delete(wg_val, bad_idx)))

    g_nz_wg = np.asarray(
        jax.jit(
            jax.grad(lambda n: jnp.sum(jnp.delete(galaxy_window(grid, n, normalize=False), bad_idx)))
        )(jnp.asarray(nz_bad))
    )
    assert np.all(np.isfinite(g_nz_wg))
    assert g_nz_wg[bad_idx] == 0.0
    assert np.all(g_nz_wg[np.arange(z_np.size) != bad_idx] > 0.0)

    wmu_n_val = np.asarray(
        jax.jit(lambda n: magnification_window(grid, n, mag_alpha=alpha_clean, normalize=False))(
            jnp.asarray(nz_bad)
        )
    )
    assert np.all(np.isnan(wmu_n_val[: bad_idx + 1]))
    assert np.all(np.isfinite(wmu_n_val[bad_idx + 1 :]))

    g_nz_wmu = np.asarray(
        jax.jit(
            jax.grad(
                lambda n: jnp.sum(
                    magnification_window(grid, n, mag_alpha=alpha_clean, normalize=False)[bad_idx + 1 :]
                )
            )
        )(jnp.asarray(nz_bad))
    )
    assert np.all(np.isfinite(g_nz_wmu))
    assert np.all(g_nz_wmu[: bad_idx + 1] == 0.0)
    assert np.any(g_nz_wmu[bad_idx + 1 :] > 0.0)

    # 4. cmb_lensing_window: traced bad z[bad_idx] isolates NaN and VJP to bad_idx only.
    chi_s = _eds_chi(100.0)
    grid_k = grid.with_overrides(chi_star=chi_s)
    z_bad = z_np.copy()
    z_bad[bad_idx] = -2.0
    wk_z_val = np.asarray(
        jax.jit(lambda zv: cmb_lensing_window(grid_k.with_overrides(z=zv)))(jnp.asarray(z_bad))
    )
    assert np.isnan(wk_z_val[bad_idx])
    assert np.all(np.isfinite(np.delete(wk_z_val, bad_idx)))

    g_wk_z = np.asarray(
        jax.jit(
            jax.grad(
                lambda zv, chiv, cs: jnp.sum(
                    jnp.delete(
                        cmb_lensing_window(grid_k.with_overrides(z=zv, chi=chiv), chi_star=cs),
                        bad_idx,
                    )
                ),
                argnums=(0, 1, 2),
            )
        )(jnp.asarray(z_bad), grid_k.chi, jnp.array(chi_s))[0]
    )
    assert np.all(np.isfinite(g_wk_z))
    assert g_wk_z[bad_idx] == 0.0
    assert np.all(g_wk_z[np.arange(z_np.size) != bad_idx] > 0.0)

    # Traced invalid chi_star (-10.0 and NaN) returns NaN with zero VJP leak into siblings.
    for bad_cs in (-10.0, np.nan):
        g_cs, g_z, g_chi = jax.jit(
            jax.grad(
                lambda cs, zv, chiv: jnp.sum(
                    cmb_lensing_window(grid_k.with_overrides(z=zv, chi=chiv), chi_star=cs)
                ),
                argnums=(0, 1, 2),
            )
        )(jnp.array(bad_cs), grid_k.z, grid_k.chi)
        assert np.isfinite(float(g_cs)) and float(g_cs) == 0.0
        assert np.all(np.asarray(g_z) == 0.0) and np.all(np.asarray(g_chi) == 0.0)

    # 5. Mode-2 GalaxySurvey.from_grid (normalize=True) with traced Ntot_deg2 = -10.0 and inf.
    p_norm = jnp.asarray(normalize_pz(grid, nz_clean))
    for bad_ntot in (-10.0, np.inf):
        def _mode2_all(p_in, ntot_in):
            sv = GalaxySurvey.from_grid(
                grid, dndz_per_deg2_normed=p_in, Ntot_deg2=ntot_in, normalize=True
            )
            return jnp.sum(sv.pz) + jnp.sum(sv.dndz_per_deg2) + sv.Ntot_deg2

        sv_bad = jax.jit(
            lambda p_in, ntot_in: GalaxySurvey.from_grid(
                grid, dndz_per_deg2_normed=p_in, Ntot_deg2=ntot_in, normalize=True
            )
        )(p_norm, jnp.array(bad_ntot))
        assert np.all(np.isnan(np.asarray(sv_bad.pz)))
        assert np.all(np.isnan(np.asarray(sv_bad.dndz_per_deg2)))
        assert np.isnan(float(sv_bad.Ntot_deg2))

        gp, gn = jax.jit(jax.grad(_mode2_all, argnums=(0, 1)))(p_norm, jnp.array(bad_ntot))
        assert np.all(np.isfinite(np.asarray(gp))) and np.all(np.asarray(gp) == 0.0)
        assert np.isfinite(float(gn)) and float(gn) == 0.0


@pytest.mark.parametrize("scale", [1e-305, 1e-300, 1e300])
def test_normalize_pz_extreme_amplitude_stability(scale: float):
    """normalize_pz remains finite and integrates to 1.0 across 1e-305 .. 1e300."""
    grid = _make_eds_grid(31, z_min=0.05, z_max=4.0)
    pz_base = _smail_unnorm(np.asarray(grid.z))
    pz_ref = np.asarray(normalize_pz(grid, pz_base))

    pz_scaled_in = jnp.asarray(pz_base * scale, dtype=jnp.float64)
    pz_ext = np.asarray(normalize_pz(grid, pz_scaled_in))
    assert np.all(np.isfinite(pz_ext))
    integral = float(simpson_integrate(jnp.asarray(pz_ext), grid.w_z, axis=0))
    assert abs(integral - 1.0) < 1e-14

    if scale == 1e-305:
        # At 1e-305, the 9 tail entries of Smail p(z) drop below float64 tiny (2.225e-308)
        # and XLA CPU flushes subnormals to 0.0 inside JAX before rescaling; verify
        # normalize_pz on a strictly normal-range 1e-305 array matches to < 1e-14.
        pz_norm_base = 1.0 + pz_base / np.max(pz_base)
        pz_norm_ref = np.asarray(normalize_pz(grid, pz_norm_base))
        pz_norm_ext = np.asarray(normalize_pz(grid, pz_norm_base * scale))
        assert np.all(np.isfinite(pz_norm_ext))
        npt.assert_allclose(pz_norm_ext, pz_norm_ref, rtol=1e-14, atol=0.0)
    else:
        npt.assert_allclose(pz_ext, pz_ref, rtol=1e-14, atol=0.0)
