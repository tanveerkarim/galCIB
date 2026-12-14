"""Physics, parity, and automatic-differentiation tests for Milestone 2b (``galCIB.physics.galaxy``).

Verifies first-principles halo-occupation physics, analytic identities and
limits, legacy NumPy parity and bug fixes, Planck18 cosmology benchmarks,
exact ``h``-invariance, reverse-/forward-mode AD vs. central finite
differences, 1st–3rd-order AD at hazardous cutoffs and extreme tails, and
strict ``NaN`` propagation for:

- ``galCIB.physics.galaxy.models``: ``evolving_log_mass_jax``, ``ncen_ghod``,
  ``ncen_mhmq``, ``nsat_elg``, ``ncen_zheng05``, ``nsat_zheng05``,
  ``HODOccupation``, ``HODObject``, ``HOD_REGISTRY``, ``evaluate_hod``
- ``galCIB.physics.galaxy.observables``: ``SR_PER_DEG2``,
  ``comoving_volume_per_z_deg2``, ``resolve_dndz_per_deg2``,
  ``nbar_from_dndz_per_deg2``, ``dndz_per_deg2_from_nbar``,
  ``galaxy_dndz_per_deg2``, ``GalaxySummary``, ``galaxy_number_density``,
  ``effective_galaxy_bias``, ``satellite_fraction``, ``mean_halo_mass``,
  ``galaxy_summary``, ``normalize_occupation_to_dndz``, ``rescale_hod_to_dndz``
"""

import functools
import math
from pathlib import Path
import pickle
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import quad as scipy_quad
from scipy.special import erfc as scipy_erfc

from galCIB.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.galaxy import get_hod_model
from galCIB.galaxy.default_models import (
    Ncen_GHOD as legacy_Ncen_GHOD,
    Ncen_mHMQ as legacy_Ncen_mHMQ,
    Ncen_Z05 as legacy_Ncen_Z05,
    Nsat_ELG as legacy_Nsat_ELG,
    Nsat_Z05 as legacy_Nsat_Z05,
)
from galCIB.halo import HaloStructure, compute_halo_structure, nfw_profile
from galCIB.numerics import enable_x64, simpson_integrate, simpson_weights
from galCIB.physics.galaxy import (
    DESI_ELG_HOD,
    DESI_ELG_HOD_SPEC,
    GHOD_HOD,
    GHOD_HOD_SPEC,
    SR_PER_DEG2,
    ZHENG05_HOD_SPEC,
    HODOccupation,
    comoving_volume_per_z_deg2,
    dndz_per_deg2_from_nbar,
    effective_galaxy_bias,
    evaluate_hod,
    evolving_log_mass_jax,
    galaxy_dndz_per_deg2,
    galaxy_number_density,
    galaxy_summary,
    mean_halo_mass,
    nbar_from_dndz_per_deg2,
    ncen_ghod,
    ncen_mhmq,
    ncen_zheng05,
    normalize_occupation_to_dndz,
    nsat_elg,
    nsat_zheng05,
    rescale_hod_to_dndz,
    resolve_dndz_per_deg2,
    satellite_fraction,
)

enable_x64()

_LN10 = math.log(10.0)


# -----------------------------------------------------------------------------
# Helpers: finite differences, AD 3-jets, synthetic grids, module fixtures
# -----------------------------------------------------------------------------


def _central_fd_vector(fn, v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient of a vector-to-scalar function."""
    grad = np.zeros_like(v, dtype=np.float64)
    for i in range(v.size):
        av = abs(float(v[i]))
        step = eps * av if av > 1e-12 else eps
        vp = v.copy()
        vm = v.copy()
        vp[i] += step
        vm[i] -= step
        grad[i] = (float(fn(vp)) - float(fn(vm))) / (2.0 * step)
    return grad


def _central_fd_jacobian(fn, v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference Jacobian of a vector-to-vector function."""
    y0 = np.asarray(fn(v), dtype=np.float64)
    jac = np.zeros((y0.size, v.size), dtype=np.float64)
    for i in range(v.size):
        av = abs(float(v[i]))
        step = eps * av if av > 1e-12 else eps
        vp = v.copy()
        vm = v.copy()
        vp[i] += step
        vm[i] -= step
        yp = np.asarray(fn(vp), dtype=np.float64)
        ym = np.asarray(fn(vm), dtype=np.float64)
        jac[:, i] = (yp - ym) / (2.0 * step)
    return jac


def _make_val_grad_hess_jit(fn):
    """Single-pass JIT returning ``(val, grad, hess)`` via ``jacfwd(value_and_grad)``."""
    vg_fn = jax.value_and_grad(fn)

    def _g_with_aux(theta):
        val, g = vg_fn(theta)
        return g, (val, g)

    jac_fn = jax.jacfwd(_g_with_aux, has_aux=True)

    @jax.jit
    def _wrapped(theta):
        hess, (val, g) = jac_fn(theta)
        return val, g, hess

    return _wrapped


def _make_directional_jet3_jit(fn):
    """Single-pass JIT returning ``(f, df, d2f, d3f)`` along direction ``v``."""

    @jax.jit
    def _jet3(theta, v):
        def d1(t):
            return jax.jvp(fn, (t,), (v,))

        def d2(t):
            (f0, f1), (_, f2) = jax.jvp(d1, (t,), (v,))
            return f0, f1, f2

        (f0, f1, f2), (_, _, f3) = jax.jvp(d2, (theta,), (v,))
        return f0, f1, f2, f3

    return _jet3


# Module-level JIT scalar/vector kernels (compiled once across all tests)
_evolving_log_mass_jit = jax.jit(evolving_log_mass_jax)
_ncen_ghod_jit = jax.jit(ncen_ghod)
_ncen_mhmq_jit = jax.jit(ncen_mhmq)
_nsat_elg_jit = jax.jit(nsat_elg)


@jax.jit
def _ncen_z05_static_jit(lm, lm_min, sig):
    return ncen_zheng05(lm, lm_min, sig)


@jax.jit
def _ncen_z05_jit(lm, lm_min, sig, z, mup):
    return ncen_zheng05(lm, lm_min, sig, z=z, mup_Mmin=mup)


@jax.jit
def _nsat_z05_base_jit(lm, lm0, lm1, alpha):
    return nsat_zheng05(lm, lm0, lm1, alpha, ncen=None)


@jax.jit
def _nsat_z05_jit(lm, lm0, lm1, alpha, ncen, z, mup):
    return nsat_zheng05(lm, lm0, lm1, alpha, ncen=ncen, z=z, mup_M1=mup)


_evaluate_hod_jit = functools.partial(
    jax.jit,
    static_argnames=("name", "strict_conformity", "allow_negative_alpha"),
)(evaluate_hod)
_normalize_occ_jit = jax.jit(normalize_occupation_to_dndz)
_galaxy_summary_jit = jax.jit(galaxy_summary)
_nsat_elg_allow_neg_jit = functools.partial(
    jax.jit, static_argnames=("allow_negative_alpha",)
)(nsat_elg)


# Compiled vector wrappers for 1st/2nd/3rd-order boundary & extreme AD tests
def _ncen_ghod_vec(t):
    return ncen_ghod(t[0], t[1], t[2], t[3])


def _ncen_mhmq_vec(t):
    return ncen_mhmq(t[0], t[1], t[2], t[3], t[4])


def _nsat_elg_vec(t):
    return nsat_elg(t[0], t[1], t[2], t[3], t[4])


def _ncen_z05_vec(t):
    return ncen_zheng05(t[0], t[1], t[2], z=t[3], mup_Mmin=t[4])


def _nsat_z05_vec(t):
    return nsat_zheng05(t[0], t[1], t[2], t[3], ncen=t[4], z=t[5], mup_M1=t[6])


_ncen_ghod_vgh = _make_val_grad_hess_jit(_ncen_ghod_vec)
_ncen_mhmq_vgh = _make_val_grad_hess_jit(_ncen_mhmq_vec)
_nsat_elg_vgh = _make_val_grad_hess_jit(_nsat_elg_vec)
_ncen_z05_vgh = _make_val_grad_hess_jit(_ncen_z05_vec)
_nsat_z05_vgh = _make_val_grad_hess_jit(_nsat_z05_vec)

_ncen_ghod_jet3 = _make_directional_jet3_jit(_ncen_ghod_vec)
_ncen_mhmq_jet3 = _make_directional_jet3_jit(_ncen_mhmq_vec)
_nsat_elg_jet3 = _make_directional_jet3_jit(_nsat_elg_vec)
_ncen_z05_jet3 = _make_directional_jet3_jit(_ncen_z05_vec)
_nsat_z05_jet3 = _make_directional_jet3_jit(_nsat_z05_vec)

# Fixed basis + diagonal directions for single-pass vmapped 3-jet AD cutoff sweeps
_ELG_JET_DIRS = jnp.asarray(
    np.vstack([np.eye(5), np.ones((1, 5)) / math.sqrt(5.0)]), dtype=jnp.float64
)
_Z05_JET_DIRS = jnp.asarray(
    np.vstack([np.eye(7), np.ones((1, 7)) / math.sqrt(7.0)]), dtype=jnp.float64
)


@jax.jit
def _nsat_elg_vgh_all_jets_jit(theta):
    v, g, h = _nsat_elg_vgh(theta)
    jets = jax.vmap(lambda d: _nsat_elg_jet3(theta, d))(_ELG_JET_DIRS)
    return v, g, h, jets


@jax.jit
def _nsat_z05_vgh_all_jets_jit(theta):
    v, g, h = _nsat_z05_vgh(theta)
    jets = jax.vmap(lambda d: _nsat_z05_jet3(theta, d))(_Z05_JET_DIRS)
    return v, g, h, jets


@jax.jit
def _nsat_elg_jvp_and_vg_jit(theta, tan):
    v_jvp, dv_jvp = jax.jvp(_nsat_elg_vec, (theta,), (tan,))
    v_g, g_rev = jax.value_and_grad(_nsat_elg_vec)(theta)
    return v_jvp, dv_jvp, v_g, g_rev


@jax.jit
def _ncen_z05_3arg_vg_jit(x):
    return jax.value_and_grad(lambda t: ncen_zheng05(t[0], t[1], t[2]))(x)


@jax.jit
def _nsat_elg_unit_as_vg_jit(theta):
    return jax.value_and_grad(lambda t: nsat_elg(t[0], 1.0, t[2], t[3], t[4]))(theta)


def _analytic_hmf(log10_m: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Smooth analytic HMF ``d^2N / (dlog10M dV)`` for quadrature oracle tests."""
    # Press-Schechter-inspired smooth curve in log10(M)
    x = 10.0 ** (log10_m - (13.2 - 0.35 * z))
    return 1.2e-2 * (x ** (-0.85)) * np.exp(-x) * (1.0 + 0.15 * z)


def _analytic_bias(log10_m: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Smooth analytic halo bias ``b_h(M, z)`` for quadrature oracle tests."""
    x = 10.0 ** (log10_m - 12.5)
    return 0.75 + 0.45 * (1.0 + z) * (x ** 0.35)


def _make_analytic_grid_and_structure(
    log10_m_min: float = 9.5,
    log10_m_max: float = 15.5,
    nmh: int = 301,
    z_arr: np.ndarray | None = None,
) -> tuple[CosmologyGrid, HaloStructure]:
    """Build a synthetic ``CosmologyGrid`` & ``HaloStructure`` with analytic HMF/bias."""
    if z_arr is None:
        z_arr = np.array([0.4, 0.8, 1.1, 1.4], dtype=np.float64)
    nz = len(z_arr)
    log10_m = np.linspace(log10_m_min, log10_m_max, nmh, dtype=np.float64)
    mh = 10.0**log10_m
    k = np.geomspace(1e-3, 10.0, 9, dtype=np.float64)

    hmf = _analytic_hmf(log10_m[:, None], z_arr[None, :])
    bias = _analytic_bias(log10_m[:, None], z_arr[None, :])

    h = 0.6736
    h0 = 100.0 * h
    om0 = 0.30966
    ode0 = 1.0 - om0
    hz = h0 * np.sqrt(om0 * (1.0 + z_arr) ** 3 + ode0)
    chi = (299792.458 / h0) * z_arr / np.sqrt(om0 * (1.0 + 0.5 * z_arr) ** 3 + ode0)
    om_z = om0 * (1.0 + z_arr) ** 3 / (om0 * (1.0 + z_arr) ** 3 + ode0)
    ob_z = np.full(nz, 0.049, dtype=np.float64)
    rho_crit = 2.77536627e11 * (hz / 100.0) ** 2
    mean_density0 = om0 * 2.77536627e11 * h**2

    pk = np.ones((len(k), nz), dtype=np.float64)
    dlnpk = np.zeros(len(k), dtype=np.float64)

    grid = CosmologyGrid.from_arrays(
        z=z_arr,
        k=k,
        Mh=mh,
        chi=chi,
        Hz=hz,
        H0=h0,
        Om0=om0,
        Ode0=ode0,
        Ob_z=ob_z,
        Om_z=om_z,
        rho_crit=rho_crit,
        mean_density0=mean_density0,
        pk_grid=pk,
        dlnpk_dlnk=dlnpk,
        hmf_grid=hmf,
        w_log10Mh=simpson_weights(log10_m),
        w_z=simpson_weights(z_arr),
        w_lnk=simpson_weights(np.log(k)),
        use_little_h=False,
    )
    ones_mz = jnp.ones((nmh, nz), dtype=jnp.float64)
    struct = HaloStructure(
        r_delta=ones_mz,
        nu=ones_mz,
        c=ones_mz * 5.0,
        r_s=ones_mz * 0.2,
        b_h=jnp.asarray(bias, dtype=jnp.float64),
        delta_h=200.0,
        delta_wrt="mean",
        halo_convention="canonical",
    )
    return grid, struct


@pytest.fixture(scope="module")
def analytic_grid_struct():
    """Module-cached well-resolved analytic grid & HaloStructure (NMh=121, 0.05 dex)."""
    return _make_analytic_grid_and_structure(
        log10_m_min=9.5, log10_m_max=15.5, nmh=121
    )


@pytest.fixture(scope="module")
def planck18_pair():
    """Matched Astropy Planck18 ``use_little_h=False`` and ``True`` bundles.

    Covers DESI ELG redshifts ``z in [0.8, 1.4]`` (including exact ``z = 1.1``)
    and ``M_h in [10^10, 10^15.5] Msun`` with 111 mass nodes (0.05 dex spacing).
    """
    z = np.linspace(0.8, 1.4, 7)  # [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    k = np.geomspace(1e-4, 25.0, 81)
    mh_phys = np.geomspace(1e10, 10.0**15.5, 111)

    cosmo_noh = Cosmology(z, k, mh_phys, use_little_h=False)
    grid_noh = cosmo_noh.to_jax_grid()
    struct_noh = compute_halo_structure(grid_noh)

    h = float(grid_noh.h)
    cosmo_h = Cosmology(z, k / h, mh_phys * h, use_little_h=True)
    grid_h = cosmo_h.to_jax_grid()
    struct_h = compute_halo_structure(grid_h)

    return (cosmo_noh, grid_noh, struct_noh), (cosmo_h, grid_h, struct_h)


@pytest.fixture(scope="module")
def planck18_u_nfw_kmin(planck18_pair):
    """Module-cached NFW Fourier profile at ``k_min = 1e-4 Mpc^-1``, shape ``(NMh, Nz)``."""
    (_, grid, struct), _ = planck18_pair
    return jax.jit(nfw_profile)(grid, struct)[0]


# =============================================================================
# 1. Analytic Identities & Limits
# =============================================================================


class TestAnalyticIdentitiesAndLimits:
    """First-principles analytic identities, scaling symmetries, and limits."""

    @pytest.mark.parametrize("gamma", [-5.0, 0.0, 5.47, 15.0])
    @pytest.mark.parametrize("sigmaM", [0.11, 0.30, 0.75])
    def test_mhmq_skew_normal_exact_integral_equals_Ac(
        self, gamma: float, sigmaM: float
    ):
        """Skew-normal identity: integral_{-inf}^{inf} N_cen^mHMQ(log10M) dlog10M == Ac."""
        log10Mc = 11.8116
        Ac = 0.051

        def integrand(lm: float) -> float:
            return float(_ncen_mhmq_jit(lm, gamma, log10Mc, sigmaM, Ac))

        # Split at log10Mc so quad integrates over (-inf, +inf) with peak resolved
        v_left, e_left = scipy_quad(
            integrand, -np.inf, log10Mc, epsabs=1e-14, epsrel=1e-12, limit=200
        )
        v_right, e_right = scipy_quad(
            integrand, log10Mc, np.inf, epsabs=1e-14, epsrel=1e-12, limit=200
        )
        val, err = v_left + v_right, e_left + e_right
        assert err < 1e-11
        npt.assert_allclose(val, Ac, rtol=1e-11, atol=1e-14)

    @pytest.mark.parametrize("sigmaM,Ac", [(0.11, 0.08), (0.30, 0.051), (0.65, 0.9)])
    def test_ghod_exact_integral_equals_Ac_and_peak_value(
        self, sigmaM: float, Ac: float
    ):
        """Gaussian normalization integral == Ac and exact peak Ac / (sqrt(2pi) sigmaM)."""
        log10Mc = 12.0616

        def integrand(lm: float) -> float:
            return float(_ncen_ghod_jit(lm, log10Mc, sigmaM, Ac))

        v_left, e_left = scipy_quad(
            integrand, -np.inf, log10Mc, epsabs=1e-14, epsrel=1e-12, limit=200
        )
        v_right, e_right = scipy_quad(
            integrand, log10Mc, np.inf, epsabs=1e-14, epsrel=1e-12, limit=200
        )
        val, err = v_left + v_right, e_left + e_right
        assert err < 1e-11
        npt.assert_allclose(val, Ac, rtol=1e-12, atol=1e-14)

        peak = float(_ncen_ghod_jit(log10Mc, log10Mc, sigmaM, Ac))
        expected_peak = Ac / (math.sqrt(2.0 * math.pi) * sigmaM)
        npt.assert_allclose(peak, expected_peak, rtol=1e-15, atol=0.0)

    def test_mhmq_gamma_zero_reduces_identically_to_ghod(self):
        """ncen_mhmq(..., gamma=0.0) == ncen_ghod(...) to machine precision (< 1e-15)."""
        log10Mh = jnp.linspace(8.0, 16.0, 201, dtype=jnp.float64)
        log10Mc, sigmaM, Ac = 11.8116, 0.30, 0.051

        mhmq_0 = np.asarray(_ncen_mhmq_jit(log10Mh, 0.0, log10Mc, sigmaM, Ac))
        ghod = np.asarray(_ncen_ghod_jit(log10Mh, log10Mc, sigmaM, Ac))

        npt.assert_allclose(mhmq_0, ghod, rtol=1e-15, atol=1e-16)
        assert np.all(mhmq_0 >= 0.0)

    @pytest.mark.parametrize("gamma", [-12.0, -5.47, -0.5, 0.0, 0.5, 5.47, 15.0])
    def test_mhmq_skew_antisymmetry_and_reflection_identities(self, gamma: float):
        """Verify N_mHMQ(Mc+d, g) + N_mHMQ(Mc-d, g) == 2 N_GHOD(Mc+d) and g -> -g reflection."""
        log10Mc, sigmaM, Ac = 11.8116, 0.30, 0.051
        d = jnp.array([0.0, 1e-4, 0.05, 0.25, 0.7, 1.5, 3.0], dtype=jnp.float64)

        plus = np.asarray(_ncen_mhmq_jit(log10Mc + d, gamma, log10Mc, sigmaM, Ac))
        minus = np.asarray(_ncen_mhmq_jit(log10Mc - d, gamma, log10Mc, sigmaM, Ac))
        ghod = np.asarray(_ncen_ghod_jit(log10Mc + d, log10Mc, sigmaM, Ac))

        # Antisymmetry of erf(x) => erfc(-x) + erfc(+x) == 2
        npt.assert_allclose(plus + minus, 2.0 * ghod, rtol=1e-14, atol=1e-16)

        # Midpoint d = 0 is strictly independent of gamma
        npt.assert_allclose(plus[0], ghod[0], rtol=1e-15, atol=0.0)

        # Reflection symmetry: flipping gamma mirrors around log10Mc
        flipped = np.asarray(_ncen_mhmq_jit(log10Mc + d, -gamma, log10Mc, sigmaM, Ac))
        npt.assert_allclose(flipped, minus, rtol=1e-15, atol=1e-16)

    def test_zheng05_midpoint_monotonicity_limits_evolution_and_deep_tail(self):
        """Verify Zheng+05 midpoint 0.5, monotonicity, limits, z-evolution, and erfc deep tail."""
        log10Mmin = 11.47
        sigma_lnM = 0.40

        # 1. Exact midpoint = 0.5 (static and z-evolving)
        assert float(_ncen_z05_static_jit(log10Mmin, log10Mmin, sigma_lnM)) == pytest.approx(
            0.5, rel=1e-15, abs=1e-15
        )
        z_arr = jnp.array([0.0, 0.5, 1.0, 2.5], dtype=jnp.float64)
        mup = 0.42
        lm_min_z = _evolving_log_mass_jit(log10Mmin, mup, z_arr)
        npt.assert_allclose(
            np.asarray(lm_min_z),
            log10Mmin + (np.asarray(z_arr) / (1.0 + np.asarray(z_arr))) * mup,
            rtol=1e-15,
        )
        mid_z = np.asarray(
            _ncen_z05_jit(lm_min_z, log10Mmin, sigma_lnM, z_arr, mup)
        )
        npt.assert_allclose(mid_z, 0.5, rtol=1e-15, atol=1e-15)

        # 2. Exact z-evolution translation identity
        lm_grid = jnp.linspace(10.0, 14.0, 41, dtype=jnp.float64)
        z_val = 1.25
        shift = (z_val / (1.0 + z_val)) * mup
        n_evo = np.asarray(
            _ncen_z05_jit(lm_grid, log10Mmin, sigma_lnM, z_val, mup)
        )
        n_shifted = np.asarray(
            _ncen_z05_static_jit(lm_grid - shift, log10Mmin, sigma_lnM)
        )
        npt.assert_allclose(n_evo, n_shifted, rtol=1e-15, atol=1e-16)

        # 3. Monotonicity in [0, 1] and asymptotic limits 0 / 1
        lm_wide = jnp.linspace(6.0, 18.0, 241, dtype=jnp.float64)
        n_wide = np.asarray(_ncen_z05_static_jit(lm_wide, log10Mmin, sigma_lnM))
        assert np.all((n_wide >= 0.0) & (n_wide <= 1.0))
        assert np.all(np.diff(n_wide) >= 0.0)
        # Strictly increasing across transition region
        lm_mid = jnp.linspace(log10Mmin - 1.0, log10Mmin + 1.0, 41, dtype=jnp.float64)
        assert np.all(np.diff(np.asarray(_ncen_z05_static_jit(lm_mid, log10Mmin, sigma_lnM))) > 0.0)
        assert float(_ncen_z05_static_jit(-50.0, log10Mmin, sigma_lnM)) == 0.0
        assert float(_ncen_z05_static_jit(50.0, log10Mmin, sigma_lnM)) == 1.0

        # 4. Equivalence to independent scipy.special.erfc across moderate & deep low-mass tail
        # Deep tail x in [-22, -7] where legacy 0.5*(1 + erf(x)) suffers total cancellation!
        x_tail = np.array([-22.0, -15.0, -10.0, -7.0, -3.0, 0.0, 3.0, 10.0])
        lm_tail = log10Mmin + x_tail * sigma_lnM / _LN10
        jax_vals = np.asarray(_ncen_z05_static_jit(lm_tail, log10Mmin, sigma_lnM))
        # Condition number of erfc(22) ~ 8e-213 is 2*22^2 ~ 10^3, so 1 ULP in z_arg
        # from float64 associativity gives ~1.7e-13 relative difference vs. SciPy.
        x_repr = _LN10 * (lm_tail - log10Mmin) / sigma_lnM
        npt.assert_allclose(jax_vals, 0.5 * scipy_erfc(-x_repr), rtol=5e-13, atol=0.0)
        npt.assert_allclose(jax_vals, 0.5 * scipy_erfc(-x_tail), rtol=1e-12, atol=0.0)

        # Explicitly demonstrate that legacy Ncen_Z05 cancels to 0.0 at x <= -7 while JAX stays accurate
        legacy_tail = legacy_Ncen_Z05(10.0**lm_tail, (log10Mmin, sigma_lnM))[:, 0]
        assert np.all(legacy_tail[x_tail <= -7.0] == 0.0)
        assert np.all(jax_vals[x_tail <= -7.0] > 0.0)

    @pytest.mark.parametrize("alpha_sat", [0.0, 0.59, 0.81, 1.0, 1.5])
    def test_nsat_exact_cutoff_power_law_scaling_and_M1_degeneracy(
        self, alpha_sat: float
    ):
        """Cutoff M<=M0 == 0, exact power-law N_sat(M0 + lam*M1) = As*lam^alpha, and M1' invariance."""
        log10M0 = 11.3716
        log10M1 = 13.1716
        As = 0.41

        # 1. Exact 0.0 for M_h <= M_0 (including exact M_h == M_0)
        lm_below = jnp.array(
            [log10M0 - 3.0, log10M0 - 1e-6, log10M0 - 1e-12, log10M0],
            dtype=jnp.float64,
        )
        elg_below = np.asarray(_nsat_elg_jit(lm_below, As, log10M0, log10M1, alpha_sat))
        z05_below = np.asarray(
            _nsat_z05_base_jit(lm_below, log10M0, log10M1, alpha_sat)
        )
        npt.assert_array_equal(elg_below, 0.0)
        npt.assert_array_equal(z05_below, 0.0)

        # 2. Exact power-law scaling: M = M0 + lam * M1 => N_sat = As * lam^alpha_sat
        # Compute log10(M0 + lam * M1) without cancellation using log1p
        lam = np.array([1e-6, 1e-3, 1e-1, 1.0, 10.0, 1e3], dtype=np.float64)
        ratio_m1_m0 = 10.0 ** (log10M1 - log10M0)
        lm_scaled = log10M0 + np.log1p(lam * ratio_m1_m0) / _LN10

        elg_vals = np.asarray(_nsat_elg_jit(lm_scaled, As, log10M0, log10M1, alpha_sat))
        z05_vals = np.asarray(
            _nsat_z05_base_jit(lm_scaled, log10M0, log10M1, alpha_sat)
        )
        # Storing log10M0 + 2.7e-5 (lam=1e-6) in float64 loses ~5.5 digits in delta,
        # giving ~3e-11 relative input-representation error; lam >= 1e-3 is < 1e-12.
        npt.assert_allclose(elg_vals, As * (lam**alpha_sat), rtol=1e-10, atol=0.0)
        npt.assert_allclose(z05_vals, lam**alpha_sat, rtol=1e-10, atol=0.0)
        npt.assert_allclose(elg_vals[1:], As * (lam[1:] ** alpha_sat), rtol=1e-12, atol=0.0)
        npt.assert_allclose(z05_vals[1:], lam[1:] ** alpha_sat, rtol=1e-12, atol=0.0)

        # 3. Exact M1' degeneracy invariance:
        #    As -> c * As, log10M1 -> log10M1 + (1/alpha_sat) * log10(c)
        if alpha_sat != 0.0:
            lm_test = jnp.linspace(log10M0 + 0.05, 15.5, 40, dtype=jnp.float64)
            base = np.asarray(_nsat_elg_jit(lm_test, As, log10M0, log10M1, alpha_sat))
            for c in (0.15, 0.5, 2.7, 10.0):
                as_new = c * As
                lm1_new = log10M1 + math.log10(c) / alpha_sat
                shifted = np.asarray(
                    _nsat_elg_jit(lm_test, as_new, log10M0, lm1_new, alpha_sat)
                )
                npt.assert_allclose(shifted, base, rtol=1e-13, atol=0.0)

    def test_negative_alpha_sat_raises_value_error_and_spec_bounds(
        self, analytic_grid_struct
    ):
        """Concrete domain violations raise ValueError; traced violations return NaN under jit."""
        for spec in (DESI_ELG_HOD_SPEC, GHOD_HOD_SPEC, ZHENG05_HOD_SPEC):
            assert spec.param_map["alpha_sat"].bounds == (0.0, 3.0)

        with pytest.raises(ValueError, match="alpha_sat"):
            nsat_elg(12.5, 0.41, 11.37, 13.17, -0.198)
        with pytest.raises(ValueError, match="alpha_sat"):
            nsat_elg(10.0, 0.41, 11.37, 13.17, -1e-6)
        with pytest.raises(ValueError, match="alpha_sat"):
            nsat_zheng05(12.5, 11.50, 12.80, -0.31, ncen=0.8)

        # Concrete invalid sigma / amplitudes / nbar_target also raise ValueError
        with pytest.raises(ValueError, match="sigmaM"):
            ncen_ghod(12.0, 11.8, 0.0, 0.1)
        with pytest.raises(ValueError, match="Ac"):
            ncen_mhmq(12.0, 5.47, 11.8, 0.3, -0.1)
        with pytest.raises(ValueError, match="As"):
            nsat_elg(12.5, -0.1, 11.4, 13.2, 0.81)
        with pytest.raises(ValueError, match="sigma_lnM"):
            ncen_zheng05(12.0, 11.5, -0.4)

        grid, _ = analytic_grid_struct
        dndz_ref = dndz_per_deg2_from_nbar(grid, 3.0564e-4)
        for name, spec in (
            ("DESI-ELG", DESI_ELG_HOD_SPEC),
            ("GHOD", GHOD_HOD_SPEC),
            ("Zheng05", ZHENG05_HOD_SPEC),
        ):
            p = dict(spec.defaults())
            p["alpha_sat"] = -0.05
            with pytest.raises(ValueError, match="alpha_sat"):
                evaluate_hod(name, grid, p)

        # HODObject / evaluate_hod is strictly pure theory (no survey dndz kwargs)
        assert not hasattr(DESI_ELG_HOD, "normalize_to_dndz")
        assert not hasattr(GHOD_HOD, "normalize_to_dndz")
        with pytest.raises(TypeError):
            evaluate_hod("DESI-ELG", grid, dndz_per_deg2=dndz_ref)

        # Standalone normalize_occupation_to_dndz contracts & domain validation
        occ_elg = _evaluate_hod_jit("DESI-ELG", grid)
        with pytest.raises(ValueError, match="Provide either 'dndz_per_deg2'"):
            normalize_occupation_to_dndz(grid, occ_elg)
        with pytest.raises(ValueError, match="non-negative"):
            normalize_occupation_to_dndz(grid, occ_elg, dndz_per_deg2=-10.0)
        with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2' together"):
            normalize_occupation_to_dndz(
                grid,
                occ_elg,
                dndz_per_deg2=dndz_ref,
                dndz_per_deg2_normed=jnp.ones(grid.Nz),
                Ntot_deg2=2400.0,
            )
        with pytest.raises(ValueError, match="Ntot_deg2"):
            normalize_occupation_to_dndz(
                grid,
                occ_elg,
                dndz_per_deg2_normed=jnp.ones(grid.Nz),
            )
        with pytest.raises(ValueError, match="Ntot_deg2"):
            normalize_occupation_to_dndz(
                grid,
                occ_elg,
                dndz_per_deg2_normed=jnp.ones(grid.Nz),
                Ntot_deg2=0.0,
            )
        with pytest.raises(ValueError, match="non-negative"):
            normalize_occupation_to_dndz(
                grid,
                occ_elg,
                dndz_per_deg2_normed=jnp.array([1.0, -0.1, 1.0, 1.0]),
                Ntot_deg2=2400.0,
            )

    def test_As_zero_limit_gives_exact_zero_satellites_and_fsat(
        self, analytic_grid_struct
    ):
        """Setting As = 0 yields exact N_sat = 0, pair moments = 0, and f_sat = 0 (raw & normalized)."""
        grid, struct = analytic_grid_struct
        nbar_target = 3.0564e-4
        dndz_target = dndz_per_deg2_from_nbar(grid, nbar_target)

        for name, conf in (("DESI-ELG", True), ("DESI-ELG", False), ("GHOD", False)):
            spec = DESI_ELG_HOD_SPEC if name == "DESI-ELG" else GHOD_HOD_SPEC
            params = dict(spec.defaults())
            params["As"] = 0.0
            occ_raw = _evaluate_hod_jit(name, grid, params, strict_conformity=conf)
            occ_norm = _normalize_occ_jit(grid, occ_raw, dndz_per_deg2=dndz_target)

            for occ in (occ_raw, occ_norm):
                summ = _galaxy_summary_jit(grid, struct, occ)
                npt.assert_array_equal(np.asarray(occ.nsat), 0.0)
                npt.assert_array_equal(np.asarray(occ.nsat_cond), 0.0)
                npt.assert_array_equal(np.asarray(occ.cen_sat_pairs), 0.0)
                npt.assert_array_equal(np.asarray(occ.sat_sat_pairs), 0.0)
                npt.assert_array_equal(np.asarray(summ.f_sat), 0.0)

            summ_norm = _galaxy_summary_jit(grid, struct, occ_norm)
            npt.assert_allclose(
                np.asarray(summ_norm.dndz_per_deg2), np.asarray(dndz_target), rtol=1e-14
            )
            npt.assert_allclose(np.asarray(summ_norm.nbar_g), nbar_target, rtol=1e-13)

    def test_Ac_and_dndz_rescaling_integral_identity_and_1h_pair_scaling(
        self, analytic_grid_struct
    ):
        """Verify Ac scaling, normalize_occupation_to_dndz integral identity, round-trips, and 1h pair scaling."""
        grid, struct = analytic_grid_struct
        scale = 3.7

        def _p1h_k0(occ: HODOccupation, nbar: jax.Array) -> np.ndarray:
            pair_int = simpson_integrate(
                grid.hmf_grid * (2.0 * occ.cen_sat_pairs + occ.sat_sat_pairs),
                grid.w_log10Mh,
                axis=0,
            )
            return np.asarray(pair_int / (nbar * nbar))

        # --- Volume element & round-trip identities (< 1e-14) ---
        sr_expected = (math.pi / 180.0) ** 2
        npt.assert_allclose(SR_PER_DEG2, sr_expected, rtol=1e-15)
        dv_deg2 = comoving_volume_per_z_deg2(grid)
        dv_ref = sr_expected * (np.asarray(grid.chi) ** 2) * np.asarray(grid.dchi_dz)
        npt.assert_allclose(np.asarray(dv_deg2), dv_ref, rtol=1e-14)

        nbar_vec = jnp.array([2.0e-4, 3.5e-4, 5.0e-4, 1.8e-4], dtype=jnp.float64)
        dndz_from_nbar = dndz_per_deg2_from_nbar(grid, nbar_vec)
        nbar_rt = nbar_from_dndz_per_deg2(grid, dndz_per_deg2=dndz_from_nbar)
        npt.assert_allclose(np.asarray(nbar_rt), np.asarray(nbar_vec), rtol=1e-14)
        dndz_rt = dndz_per_deg2_from_nbar(grid, nbar_rt)
        npt.assert_allclose(np.asarray(dndz_rt), np.asarray(dndz_from_nbar), rtol=1e-14)

        # Equivalent (dndz_per_deg2_normed, Ntot_deg2) round-trip (properly normalized p(z))
        pz_profile = jnp.array([0.45, 0.95, 1.10, 0.55], dtype=jnp.float64)
        ntot_deg2 = jnp.float64(2400.0)
        dndz_direct = pz_profile * ntot_deg2
        npt.assert_allclose(
            np.asarray(resolve_dndz_per_deg2(grid, dndz_per_deg2=dndz_direct)),
            np.asarray(
                resolve_dndz_per_deg2(
                    grid, dndz_per_deg2_normed=pz_profile, Ntot_deg2=ntot_deg2
                )
            ),
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(
                dndz_per_deg2_from_nbar(
                    grid,
                    nbar_from_dndz_per_deg2(
                        grid, dndz_per_deg2_normed=pz_profile, Ntot_deg2=ntot_deg2
                    ),
                )
            ),
            np.asarray(dndz_direct),
            rtol=1e-14,
        )

        # --- Part A: Composed normalize_occupation_to_dndz(grid, evaluate_hod(...)) ---
        dndz_base = dndz_per_deg2_from_nbar(grid, 3.0564e-4)

        # DESI-ELG (strict_conformity=True): varying initial Ac leaves normalized occupations
        # and observables strictly invariant because dndz_per_deg2 fixes density!
        p_elg = dict(DESI_ELG_HOD_SPEC.defaults())
        occ_e0_raw = _evaluate_hod_jit("DESI-ELG", grid, p_elg, strict_conformity=True)
        occ_e0 = _normalize_occ_jit(grid, occ_e0_raw, dndz_per_deg2=dndz_base)
        se0 = _galaxy_summary_jit(grid, struct, occ_e0)
        p1h_e0 = _p1h_k0(occ_e0, se0.nbar_g)

        p_elg_ac = dict(p_elg)
        p_elg_ac["Ac"] = scale * p_elg["Ac"]
        occ_e1_raw = _evaluate_hod_jit("DESI-ELG", grid, p_elg_ac, strict_conformity=True)
        occ_e1 = _normalize_occ_jit(grid, occ_e1_raw, dndz_per_deg2=dndz_base)
        se1 = _galaxy_summary_jit(grid, struct, occ_e1)
        npt.assert_allclose(np.asarray(occ_e1.ncen), np.asarray(occ_e0.ncen), rtol=1e-13)
        npt.assert_allclose(np.asarray(occ_e1.nsat), np.asarray(occ_e0.nsat), rtol=1e-13)
        npt.assert_allclose(
            np.asarray(se1.dndz_per_deg2), np.asarray(se0.dndz_per_deg2), rtol=1e-14
        )
        npt.assert_allclose(np.asarray(se1.nbar_g), np.asarray(se0.nbar_g), rtol=1e-13)
        npt.assert_allclose(np.asarray(se1.b_eff), np.asarray(se0.b_eff), rtol=1e-13)
        npt.assert_allclose(np.asarray(se1.f_sat), np.asarray(se0.f_sat), rtol=1e-13)
        npt.assert_allclose(np.asarray(se1.mean_Mh), np.asarray(se0.mean_Mh), rtol=1e-13)

        # GHOD (strict_conformity=False): scaling (Ac, As) together leaves normalized outputs
        # invariant, while scaling Ac alone decreases f_sat
        p_ghod = dict(GHOD_HOD_SPEC.defaults())
        occ_g0_raw = _evaluate_hod_jit("GHOD", grid, p_ghod, strict_conformity=False)
        occ_g0 = _normalize_occ_jit(grid, occ_g0_raw, dndz_per_deg2=dndz_base)
        sg0 = _galaxy_summary_jit(grid, struct, occ_g0)
        p1h_g0 = _p1h_k0(occ_g0, sg0.nbar_g)

        p_ghod_both = dict(p_ghod)
        p_ghod_both["Ac"] = scale * p_ghod["Ac"]
        p_ghod_both["As"] = scale * p_ghod["As"]
        occ_g1_raw = _evaluate_hod_jit("GHOD", grid, p_ghod_both, strict_conformity=False)
        occ_g1 = _normalize_occ_jit(grid, occ_g1_raw, dndz_per_deg2=dndz_base)
        sg1 = _galaxy_summary_jit(grid, struct, occ_g1)
        npt.assert_allclose(np.asarray(occ_g1.ncen), np.asarray(occ_g0.ncen), rtol=1e-13)
        npt.assert_allclose(np.asarray(occ_g1.nsat), np.asarray(occ_g0.nsat), rtol=1e-13)
        npt.assert_allclose(
            np.asarray(sg1.dndz_per_deg2), np.asarray(sg0.dndz_per_deg2), rtol=1e-14
        )
        npt.assert_allclose(np.asarray(sg1.nbar_g), np.asarray(sg0.nbar_g), rtol=1e-13)
        npt.assert_allclose(np.asarray(sg1.b_eff), np.asarray(sg0.b_eff), rtol=1e-13)
        npt.assert_allclose(np.asarray(sg1.f_sat), np.asarray(sg0.f_sat), rtol=1e-13)
        npt.assert_allclose(np.asarray(sg1.mean_Mh), np.asarray(sg0.mean_Mh), rtol=1e-13)

        p_ghod_ac_only = dict(p_ghod)
        p_ghod_ac_only["Ac"] = scale * p_ghod["Ac"]
        sg_ac = _galaxy_summary_jit(
            grid,
            struct,
            _normalize_occ_jit(
                grid,
                _evaluate_hod_jit("GHOD", grid, p_ghod_ac_only, strict_conformity=False),
                dndz_per_deg2=dndz_base,
            ),
        )
        assert np.all(np.asarray(sg_ac.f_sat) < np.asarray(sg0.f_sat))

        # --- Part B: Exact angular integral identity, mode equivalence & 1h pair scaling ---
        for name, spec, conf in (
            ("DESI-ELG", DESI_ELG_HOD_SPEC, True),
            ("GHOD", GHOD_HOD_SPEC, False),
        ):
            p_m = dict(spec.defaults())
            occ_raw = _evaluate_hod_jit(name, grid, p_m, strict_conformity=conf)
            occ_dir = _normalize_occ_jit(grid, occ_raw, dndz_per_deg2=dndz_direct)
            occ_nrm = _normalize_occ_jit(
                grid, occ_raw, dndz_per_deg2_normed=pz_profile, Ntot_deg2=ntot_deg2
            )
            # Exact equivalence between dndz_per_deg2 = p * Ntot and (p, Ntot)
            npt.assert_allclose(
                np.asarray(occ_dir.ncen), np.asarray(occ_nrm.ncen), rtol=1e-14
            )
            npt.assert_allclose(
                np.asarray(occ_dir.nsat), np.asarray(occ_nrm.nsat), rtol=1e-14
            )

            # First-principles integral identity:
            # int [dV/(dz ddeg^2) * HMF] * (N_cen + N_sat) dlog10Mh == dndz_per_deg2(z)
            for occ_mode in (occ_dir, occ_nrm):
                dndz_int = simpson_integrate(
                    dv_deg2[None, :] * grid.hmf_grid * (occ_mode.ncen + occ_mode.nsat),
                    grid.w_log10Mh,
                    axis=0,
                )
                npt.assert_allclose(
                    np.asarray(dndz_int), np.asarray(dndz_direct), rtol=1e-14
                )
                npt.assert_allclose(
                    np.asarray(galaxy_dndz_per_deg2(grid, occ_mode)),
                    np.asarray(dndz_direct),
                    rtol=1e-14,
                )
                s_mode = _galaxy_summary_jit(grid, struct, occ_mode)
                npt.assert_allclose(
                    np.asarray(s_mode.dndz_per_deg2),
                    np.asarray(dndz_direct),
                    rtol=1e-14,
                )
                npt.assert_allclose(
                    np.asarray(s_mode.nbar_g),
                    np.asarray(dndz_direct / dv_deg2),
                    rtol=1e-14,
                )

        # Scaling dndz_per_deg2 -> scale * dndz_per_deg2:
        # strict_conformity=True -> (2<NcNs> + <Ns(Ns-1)>)/nbar^2 scales as 1/scale;
        # strict_conformity=False -> strictly invariant!
        occ_ent = _normalize_occ_jit(grid, occ_e0_raw, dndz_per_deg2=scale * dndz_base)
        sent = _galaxy_summary_jit(grid, struct, occ_ent)
        npt.assert_allclose(_p1h_k0(occ_ent, sent.nbar_g), p1h_e0 / scale, rtol=1e-14)

        occ_gnt = _normalize_occ_jit(grid, occ_g0_raw, dndz_per_deg2=scale * dndz_base)
        sgnt = _galaxy_summary_jit(grid, struct, occ_gnt)
        npt.assert_allclose(_p1h_k0(occ_gnt, sgnt.nbar_g), p1h_g0, rtol=1e-14)

        # --- Part C: Pure unnormalized HOD scaling (DESI-ELG & GHOD directly) ---
        su0 = _galaxy_summary_jit(grid, struct, occ_e0_raw)
        su1 = _galaxy_summary_jit(grid, struct, occ_e1_raw)
        npt.assert_allclose(
            np.asarray(su1.dndz_per_deg2), scale * np.asarray(su0.dndz_per_deg2), rtol=1e-14
        )
        npt.assert_allclose(np.asarray(su1.nbar_g), scale * np.asarray(su0.nbar_g), rtol=1e-14)
        npt.assert_allclose(np.asarray(su1.b_eff), np.asarray(su0.b_eff), rtol=1e-14)
        npt.assert_allclose(np.asarray(su1.f_sat), np.asarray(su0.f_sat), rtol=1e-14)
        npt.assert_allclose(np.asarray(su1.mean_Mh), np.asarray(su0.mean_Mh), rtol=1e-14)
        npt.assert_allclose(
            _p1h_k0(occ_e1_raw, su1.nbar_g), _p1h_k0(occ_e0_raw, su0.nbar_g) / scale, rtol=1e-14
        )

        sgu0 = _galaxy_summary_jit(grid, struct, occ_g0_raw)
        sgu1 = _galaxy_summary_jit(grid, struct, occ_g1_raw)
        npt.assert_allclose(
            np.asarray(sgu1.dndz_per_deg2), scale * np.asarray(sgu0.dndz_per_deg2), rtol=1e-14
        )
        npt.assert_allclose(np.asarray(sgu1.nbar_g), scale * np.asarray(sgu0.nbar_g), rtol=1e-14)
        npt.assert_allclose(np.asarray(sgu1.b_eff), np.asarray(sgu0.b_eff), rtol=1e-14)
        npt.assert_allclose(np.asarray(sgu1.f_sat), np.asarray(sgu0.f_sat), rtol=1e-14)
        npt.assert_allclose(np.asarray(sgu1.mean_Mh), np.asarray(sgu0.mean_Mh), rtol=1e-14)
        npt.assert_allclose(
            _p1h_k0(occ_g1_raw, sgu1.nbar_g), _p1h_k0(occ_g0_raw, sgu0.nbar_g), rtol=1e-14
        )

    def test_rescale_hod_to_dndz_density_invariance_and_grad(
        self, analytic_grid_struct
    ):
        """rescale_hod_to_dndz matches target angular density, preserves observables, and is AD-exact."""
        grid, struct = analytic_grid_struct
        pz = jnp.array([0.4, 0.9, 1.1, 0.6], dtype=jnp.float64)
        ntot = 2400.0
        target_dndz = pz * ntot

        cases = (
            (DESI_ELG_HOD, True, 2, {"dndz_per_deg2": target_dndz}),
            (DESI_ELG_HOD, False, 1, {"dndz_per_deg2_normed": pz, "Ntot_deg2": ntot}),
            (GHOD_HOD, False, 0, {"dndz_per_deg2": target_dndz}),
            (GHOD_HOD, False, 3, {"dndz_per_deg2_normed": pz, "Ntot_deg2": ntot}),
        )
        for hod, conf, z_idx, dndz_kw in cases:
            p0 = dict(hod.spec.defaults())
            occ0 = _evaluate_hod_jit(hod.name, grid, p0, strict_conformity=conf)
            s0 = _galaxy_summary_jit(grid, struct, occ0)

            p_resc, factor = rescale_hod_to_dndz(
                grid, hod, p0, z_index=z_idx, strict_conformity=conf, **dndz_kw
            )
            assert "nbar_target" not in p_resc

            # Exact amplitude update rule
            npt.assert_allclose(
                float(p_resc["Ac"]), float(p0["Ac"]) * float(factor), rtol=1e-14
            )
            if conf:
                assert float(p_resc["As"]) == float(p0["As"])
            else:
                npt.assert_allclose(
                    float(p_resc["As"]), float(p0["As"]) * float(factor), rtol=1e-14
                )

            # Evaluate pure HOD with rescaled params -> exact angular density match at z_idx
            occ1 = _evaluate_hod_jit(hod.name, grid, p_resc, strict_conformity=conf)
            s1 = _galaxy_summary_jit(grid, struct, occ1)
            npt.assert_allclose(
                float(s1.dndz_per_deg2[z_idx]), float(target_dndz[z_idx]), rtol=1e-13
            )

            # Composing normalize_occupation_to_dndz on rescaled params matches target_dndz at ALL z
            occ_n = _normalize_occ_jit(grid, occ1, **dndz_kw)
            s_n = _galaxy_summary_jit(grid, struct, occ_n)
            npt.assert_allclose(
                np.asarray(s_n.dndz_per_deg2), np.asarray(target_dndz), rtol=1e-14
            )

            # Invariance of b_eff, f_sat, mean_Mh across all redshifts
            for s_chk in (s1, s_n):
                npt.assert_allclose(np.asarray(s_chk.b_eff), np.asarray(s0.b_eff), rtol=1e-13)
                npt.assert_allclose(np.asarray(s_chk.f_sat), np.asarray(s0.f_sat), rtol=1e-13)
                npt.assert_allclose(
                    np.asarray(s_chk.mean_Mh), np.asarray(s0.mean_Mh), rtol=1e-13
                )

        # AD check through rescale_hod_to_dndz vs. central finite differences
        base = dict(DESI_ELG_HOD_SPEC.defaults())
        base["log10M0"] = 11.337  # cleanly off 0.05 dex grid nodes
        theta0 = np.array(
            [ntot, base["log10Mc"], base["sigmaM"], base["log10M0"], base["alpha_sat"]],
            dtype=np.float64,
        )

        @jax.jit
        def _rescaled_loss(theta):
            p = dict(base)
            p["log10Mc"] = theta[1]
            p["sigmaM"] = theta[2]
            p["log10M0"] = theta[3]
            p["alpha_sat"] = theta[4]
            p_r, fac = rescale_hod_to_dndz(
                grid,
                DESI_ELG_HOD,
                p,
                dndz_per_deg2_normed=pz,
                Ntot_deg2=theta[0],
                z_index=2,
                strict_conformity=True,
            )
            occ_r = DESI_ELG_HOD.evaluate(grid, p_r, strict_conformity=True)
            s_r = galaxy_summary(grid, struct, occ_r)
            return jnp.log(fac) + jnp.sum(s_r.b_eff) + jnp.sum(s_r.f_sat)

        _rescaled_grad_jit = jax.jit(jax.grad(_rescaled_loss))
        g_ad = np.asarray(_rescaled_grad_jit(jnp.asarray(theta0)))
        g_fd = _central_fd_vector(
            lambda v: float(_rescaled_loss(jnp.asarray(v, dtype=jnp.float64))),
            theta0,
            eps=1e-6,
        )
        p_scale = np.where(np.abs(theta0) > 1e-12, np.abs(theta0), 1.0)
        npt.assert_allclose(g_ad * p_scale, g_fd * p_scale, rtol=1e-6, atol=1e-9)
        # Analytic check: d(log(fac) + sum(b_eff) + sum(f_sat))/d(Ntot_deg2) == 1/Ntot_deg2
        npt.assert_allclose(g_ad[0], 1.0 / ntot, rtol=1e-13)

    def test_conformity_pair_moments_monte_carlo_and_zero_ncen_safety(self):
        """Verify <N_c N_s> and <N_s(N_s-1)> via Bernoulli-Poisson Monte Carlo & ncen==0 safety."""
        rng = np.random.default_rng(20261214)
        n_draws = 500_000

        cases = [
            (0.08, 0.45),
            (0.25, 1.60),
            (0.75, 0.30),
        ]
        for p_c, mu_s in cases:
            # --- Independent (strict_conformity=False) ---
            nc_ind = rng.binomial(1, p_c, size=n_draws)
            ns_ind = rng.poisson(mu_s, size=n_draws)
            cs_ind = nc_ind * ns_ind
            ss_ind = ns_ind * (ns_ind - 1)

            occ_ind = HODOccupation(
                ncen=jnp.array([[p_c]], dtype=jnp.float64),
                nsat=jnp.array([[mu_s]], dtype=jnp.float64),
                nsat_cond=jnp.array([[mu_s]], dtype=jnp.float64),
                strict_conformity=False,
            )
            # Analytic exact check
            npt.assert_allclose(float(occ_ind.cen_sat_pairs[0, 0]), p_c * mu_s, rtol=1e-15)
            npt.assert_allclose(float(occ_ind.sat_sat_pairs[0, 0]), mu_s**2, rtol=1e-15)
            # Monte Carlo consistency within 4 sigma standard error
            se_cs = float(np.std(cs_ind, ddof=1) / math.sqrt(n_draws))
            se_ss = float(np.std(ss_ind, ddof=1) / math.sqrt(n_draws))
            assert abs(float(np.mean(cs_ind)) - float(occ_ind.cen_sat_pairs[0, 0])) < 4.0 * se_cs
            assert abs(float(np.mean(ss_ind)) - float(occ_ind.sat_sat_pairs[0, 0])) < 4.0 * se_ss

            # --- Strict conformity (strict_conformity=True) ---
            nc_conf = rng.binomial(1, p_c, size=n_draws)
            ns_conf = np.where(nc_conf == 1, rng.poisson(mu_s, size=n_draws), 0)
            cs_conf = nc_conf * ns_conf
            ss_conf = ns_conf * (ns_conf - 1)

            occ_conf = HODOccupation(
                ncen=jnp.array([[p_c]], dtype=jnp.float64),
                nsat=jnp.array([[p_c * mu_s]], dtype=jnp.float64),
                nsat_cond=jnp.array([[mu_s]], dtype=jnp.float64),
                strict_conformity=True,
            )
            # Analytic exact check
            npt.assert_allclose(float(occ_conf.cen_sat_pairs[0, 0]), p_c * mu_s, rtol=1e-15)
            npt.assert_allclose(float(occ_conf.sat_sat_pairs[0, 0]), p_c * mu_s**2, rtol=1e-15)
            # Super-Poissonian signature: <N_s(N_s-1)> = p_c mu_s^2 > (p_c mu_s)^2 = <N_s>^2
            assert float(occ_conf.sat_sat_pairs[0, 0]) > float(occ_conf.nsat[0, 0]) ** 2
            # Monte Carlo consistency within 4 sigma
            se_cs_c = float(np.std(cs_conf, ddof=1) / math.sqrt(n_draws))
            se_ss_c = float(np.std(ss_conf, ddof=1) / math.sqrt(n_draws))
            assert abs(float(np.mean(ns_conf)) - float(occ_conf.nsat[0, 0])) < 4.0 * (
                float(np.std(ns_conf, ddof=1) / math.sqrt(n_draws))
            )
            assert abs(float(np.mean(cs_conf)) - float(occ_conf.cen_sat_pairs[0, 0])) < 4.0 * se_cs_c
            assert abs(float(np.mean(ss_conf)) - float(occ_conf.sat_sat_pairs[0, 0])) < 4.0 * se_ss_c

        # --- Zero-ncen division-free safety (values AND gradients) ---
        for conf in (True, False):
            def _pair_sum(nc_val, mu_val):
                ns_val = nc_val * mu_val if conf else mu_val
                occ = HODOccupation(
                    ncen=jnp.array([[nc_val]], dtype=jnp.float64),
                    nsat=jnp.array([[ns_val]], dtype=jnp.float64),
                    nsat_cond=jnp.array([[mu_val]], dtype=jnp.float64),
                    strict_conformity=conf,
                )
                return jnp.sum(occ.cen_sat_pairs + occ.sat_sat_pairs)

            val, (g_nc, g_mu) = jax.value_and_grad(_pair_sum, argnums=(0, 1))(
                jnp.float64(0.0), jnp.float64(3.5)
            )
            assert np.isfinite(float(val))
            assert np.isfinite(float(g_nc)) and np.isfinite(float(g_mu))
            if conf:
                assert float(val) == 0.0
                # d/d(nc) [nc*mu + nc*mu^2] = mu + mu^2 = 3.5 + 12.25 = 15.75
                npt.assert_allclose(float(g_nc), 3.5 + 3.5**2, rtol=1e-15)
                assert float(g_mu) == 0.0
            else:
                npt.assert_allclose(float(val), 3.5**2, rtol=1e-15)
                npt.assert_allclose(float(g_nc), 3.5, rtol=1e-15)
                npt.assert_allclose(float(g_mu), 7.0, rtol=1e-15)


# =============================================================================
# 2. Legacy NumPy Parity & Bug-Fix Verification
# =============================================================================


class TestLegacyParityAndBugFixes:
    """Head-to-head parity against legacy NumPy defaults and explicit bug-fix verification."""

    def test_ncen_ghod_and_mhmq_parity_with_legacy(self):
        """ncen_ghod and ncen_mhmq match legacy NumPy to < 1e-13 (outside legacy erf cancellation)."""
        log10Mh = np.linspace(10.5, 14.5, 81, dtype=np.float64)

        # GHOD parity
        log10Mc, sigmaM, Ac = 12.0616, 0.11, 0.08
        ghod_jax = np.asarray(_ncen_ghod_jit(log10Mh, log10Mc, sigmaM, Ac))
        ghod_leg = legacy_Ncen_GHOD(log10Mh, (log10Mc, sigmaM, Ac))
        npt.assert_allclose(ghod_jax, ghod_leg, rtol=1e-14, atol=1e-16)

        # mHMQ parity where legacy 1 + erf(x) has no cancellation (x > -3.5)
        for gamma in (-2.0, 0.0, 5.47):
            lmc, sig, ac = 11.8116, 0.30, 0.051
            x = gamma * (log10Mh - lmc) / (math.sqrt(2.0) * sig)
            safe = x > -3.5
            mhmq_jax = np.asarray(_ncen_mhmq_jit(log10Mh, gamma, lmc, sig, ac))[safe]
            mhmq_leg = legacy_Ncen_mHMQ(log10Mh[safe], (gamma, lmc, sig, ac))
            npt.assert_allclose(mhmq_jax, mhmq_leg, rtol=1e-13, atol=1e-16)

    @pytest.mark.parametrize("alpha_sat", [0.0, 0.59, 0.81, 1.0, 1.25, 1.5])
    def test_nsat_elg_parity_with_legacy_non_negative_alpha(
        self, alpha_sat: float
    ):
        """nsat_elg matches legacy Nsat_ELG to < 1e-13 across non-negative alpha_sat."""
        As = 0.41
        log10M0 = 11.3716
        log10M1 = 13.1716
        # Span below, exact cutoff, and well above M0
        log10Mh = np.concatenate(
            [
                np.linspace(10.0, log10M0 - 0.01, 15),
                np.array([log10M0]),
                np.linspace(log10M0 + 0.01, 15.5, 45),
            ]
        )
        mh = 10.0**log10Mh

        jax_vals = np.asarray(_nsat_elg_jit(log10Mh, As, log10M0, log10M1, alpha_sat))
        leg_vals = legacy_Nsat_ELG(mh, (As, 10.0**log10M0, 10.0**log10M1, alpha_sat))
        npt.assert_allclose(jax_vals, leg_vals, rtol=1e-13, atol=1e-15)

    def test_ncen_zheng05_parity_with_legacy(self):
        """ncen_zheng05 matches legacy Ncen_Z05 to < 1e-13 where legacy erf does not cancel."""
        log10Mmin, sigma_lnM = 11.47, 0.40
        # x = ln(10)*(log10Mh - log10Mmin)/sigma_lnM > -3.5 => log10Mh > 10.86
        log10Mh = np.linspace(10.9, 14.5, 73, dtype=np.float64)
        jax_vals = np.asarray(_ncen_z05_static_jit(log10Mh, log10Mmin, sigma_lnM))
        leg_vals = legacy_Ncen_Z05(10.0**log10Mh, (log10Mmin, sigma_lnM))[:, 0]
        npt.assert_allclose(jax_vals, leg_vals, rtol=1e-13, atol=1e-16)

    def test_legacy_nsat_z05_nan_bug_vs_jax_exact_fix_and_above_cutoff_parity(self):
        """Pin legacy Nsat_Z05 NaN bug for M_h < M_0 and verify JAX fix + M_h > M_0 parity (with mup_M1)."""
        log10M0 = 11.50
        log10M1 = 12.80
        mup_M1 = 0.45
        alpha_sat = 0.85  # non-integer so negative base yields NaN in legacy
        z_arr = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        z_ratio = z_arr / (1.0 + z_arr)

        log10Mh = np.array([10.5, 11.0, 11.49, 11.50, 11.55, 12.2, 13.5, 14.8])
        mh = 10.0**log10Mh
        ncen_arr = np.asarray(
            _ncen_z05_jit(log10Mh[:, None], 11.47, 0.40, z_arr[None, :], 0.0)
        )

        # Legacy Nsat_Z05 emits RuntimeWarning and returns NaN for every M_h < M_0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            leg_nsat = legacy_Nsat_Z05(
                mh,
                (10.0**log10M0, log10M1, mup_M1, alpha_sat),
                z_over_1plusz=z_ratio,
                ncen=ncen_arr,
            )
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
        below = log10Mh < log10M0
        above = log10Mh > log10M0
        assert np.all(np.isnan(leg_nsat[below, :]))

        # Also check legacy heaviside(0, 1) = 1.0 bug at exact M_h == M_0 with alpha_sat = 0.0
        leg_zero_at_m0 = legacy_Nsat_Z05(
            np.array([10.0**log10M0]),
            (10.0**log10M0, log10M1, mup_M1, 0.0),
            z_over_1plusz=z_ratio,
            ncen=1.0,
        )
        npt.assert_array_equal(leg_zero_at_m0, 1.0)

        # JAX nsat_zheng05 returns exact finite 0.0 for all M_h <= M_0 (including alpha=0.0)
        jax_nsat = np.asarray(
            _nsat_z05_jit(
                log10Mh[:, None],
                log10M0,
                log10M1,
                alpha_sat,
                ncen_arr,
                z_arr[None, :],
                mup_M1,
            )
        )
        assert np.all(np.isfinite(jax_nsat))
        npt.assert_array_equal(jax_nsat[log10Mh <= log10M0, :], 0.0)

        jax_zero_at_m0 = np.asarray(
            _nsat_z05_jit(
                jnp.array([log10M0])[:, None],
                log10M0,
                log10M1,
                0.0,
                1.0,
                z_arr[None, :],
                mup_M1,
            )
        )
        npt.assert_array_equal(jax_zero_at_m0, 0.0)

        # Above cutoff M_h > M_0: exact parity (< 1e-13) including nonzero mup_M1
        npt.assert_allclose(jax_nsat[above, :], leg_nsat[above, :], rtol=1e-13, atol=1e-15)

    def test_legacy_hodmodel_desi_elg_parity_on_planck18(self, planck18_pair):
        """Legacy HODModel('DESI-ELG') matches pure-JAX DESI-ELG with strict_conformity=False."""
        (cosmo, grid, _), _ = planck18_pair
        params = {
            "gamma": 5.47,
            "log10Mc": 11.8116,
            "sigmaM": 0.30,
            "Ac": 0.1,
            "As": 0.41,
            "log10M0": 11.3716,
            "log10M1": 13.1716,
            "alpha_sat": 0.59,
        }
        hod_leg = get_hod_model("DESI-ELG", cosmo)
        ncen_leg = hod_leg.ncen(
            (params["gamma"], params["log10Mc"], params["sigmaM"], params["Ac"])
        )
        nsat_leg = hod_leg.nsat(
            (
                params["As"],
                10.0 ** params["log10M0"],
                10.0 ** params["log10M1"],
                params["alpha_sat"],
            )
        )
        # Pure evaluate_hod matches legacy directly (no density-matching workaround needed)
        occ_jax = _evaluate_hod_jit("DESI-ELG", grid, params, strict_conformity=False)
        # Check parity where legacy erf has no cancellation
        x = (
            params["gamma"]
            * (np.asarray(grid.log10Mh) - params["log10Mc"])
            / (math.sqrt(2.0) * params["sigmaM"])
        )
        safe = x > -3.5
        npt.assert_allclose(
            np.asarray(occ_jax.ncen)[safe, 0], ncen_leg[safe], rtol=1e-13, atol=1e-16
        )
        npt.assert_allclose(
            np.asarray(occ_jax.nsat)[:, 0], nsat_leg, rtol=1e-13, atol=1e-15
        )
        # Composing normalize_occupation_to_dndz with legacy's own angular density is an identity
        nbar_leg_z = simpson_integrate(
            grid.hmf_grid * (jnp.asarray(ncen_leg)[:, None] + jnp.asarray(nsat_leg)[:, None]),
            grid.w_log10Mh,
            axis=0,
        )
        dndz_leg_z = dndz_per_deg2_from_nbar(grid, nbar_leg_z)
        occ_jax_norm = _normalize_occ_jit(grid, occ_jax, dndz_per_deg2=dndz_leg_z)
        npt.assert_allclose(
            np.asarray(occ_jax_norm.ncen)[safe, 0], ncen_leg[safe], rtol=1e-13, atol=1e-16
        )
        npt.assert_allclose(
            np.asarray(occ_jax_norm.nsat)[:, 0], nsat_leg, rtol=1e-13, atol=1e-15
        )

    def test_p3_allow_negative_alpha_legacy_parity_table2_and_traced_nan(
        self, planck18_pair
    ):
        """P3: allow_negative_alpha=True matches legacy e2e (-0.1983), Table 2 GHOD (-0.31), and traced NaN."""
        (_, grid, struct), _ = planck18_pair

        # 1. Legacy Nsat_ELG exact parity at project e2e fiducial alpha_sat = -0.19832352
        As, log10M0, log10M1, alpha_e2e = 0.2091, 11.3716, 13.1716, -0.19832352
        log10Mh = np.concatenate(
            [
                np.linspace(10.0, log10M0 - 0.01, 10),
                np.array([log10M0]),
                np.linspace(log10M0 + 0.01, 15.5, 40),
            ]
        )
        with pytest.warns(UserWarning, match="allow_negative_alpha"):
            jax_neg = np.asarray(
                nsat_elg(
                    log10Mh,
                    As,
                    log10M0,
                    log10M1,
                    alpha_e2e,
                    allow_negative_alpha=True,
                )
            )
        leg_neg = legacy_Nsat_ELG(
            10.0**log10Mh, (As, 10.0**log10M0, 10.0**log10M1, alpha_e2e)
        )
        npt.assert_allclose(jax_neg, leg_neg, rtol=1e-13, atol=1e-15)

        # Concrete alpha_sat <= -1.0 is forbidden even with allow_negative_alpha=True
        with (
            pytest.warns(UserWarning, match="allow_negative_alpha"),
            pytest.raises(ValueError, match="-1.0"),
        ):
            nsat_elg(12.5, 0.41, 11.37, 13.17, -1.0, allow_negative_alpha=True)

        # 2. Rocher+2023 Table 2 GHOD (Ac=1.0, As=0.08, alpha=-0.31, no conformity)
        p_t2 = dict(GHOD_HOD_SPEC.defaults())
        p_t2["Ac"] = 1.0
        p_t2["As"] = 0.08
        p_t2["alpha_sat"] = -0.31
        nbar_t2 = 0.00030564  # 1e-3 (h_R23/Mpc)^3
        dndz_t2 = dndz_per_deg2_from_nbar(grid, nbar_t2)
        with pytest.warns(UserWarning, match="allow_negative_alpha"):
            occ_t2_raw = _evaluate_hod_jit(
                "GHOD",
                grid,
                p_t2,
                strict_conformity=False,
                allow_negative_alpha=True,
            )
        occ_t2 = _normalize_occ_jit(grid, occ_t2_raw, dndz_per_deg2=dndz_t2)
        s_t2 = _galaxy_summary_jit(grid, struct, occ_t2)
        iz = 3  # z = 1.1
        npt.assert_allclose(float(s_t2.dndz_per_deg2[iz]), float(dndz_t2[iz]), rtol=1e-14)
        npt.assert_allclose(float(s_t2.nbar_g[iz]), nbar_t2, rtol=1e-12)
        # Rocher+2023 Table 2 GHOD: f_sat ~ 0.12
        assert 0.09 < float(s_t2.f_sat[iz]) < 0.16

        # 3. Traced loud NaN under jax.jit when domain bounds are violated
        nan_default_elg = float(
            _nsat_elg_jit(12.5, 0.41, 11.37, 13.17, jnp.float64(-0.198))
        )
        assert np.isnan(nan_default_elg)
        nan_default_z05 = float(
            _nsat_z05_base_jit(12.5, 11.50, 12.80, jnp.float64(-0.198))
        )
        assert np.isnan(nan_default_z05)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            nan_neg_bound_eq = float(
                _nsat_elg_allow_neg_jit(
                    12.5, 0.41, 11.37, 13.17, jnp.float64(-1.0), allow_negative_alpha=True
                )
            )
            nan_neg_bound_lt = float(
                _nsat_elg_allow_neg_jit(
                    12.5, 0.41, 11.37, 13.17, jnp.float64(-1.2), allow_negative_alpha=True
                )
            )
            ok_neg = float(
                _nsat_elg_allow_neg_jit(
                    12.5, 0.41, 11.37, 13.17, jnp.float64(-0.198), allow_negative_alpha=True
                )
            )
        assert np.isnan(nan_neg_bound_eq) and np.isnan(nan_neg_bound_lt)
        assert np.isfinite(ok_neg) and ok_neg > 0.0


# =============================================================================
# 3. Physical Cosmology Benchmarks, Quad Cross-Check & Exact h-Invariance
# =============================================================================


class TestPhysicalBenchmarksAndHInvariance:
    """Planck18 benchmarks (Rocher+2023), scipy.integrate.quad oracle, and exact h-invariance."""

    def test_desi_elg_defaults_rocher2023_table6_benchmarks(self, planck18_pair):
        """DESI-ELG defaults (Rocher+2023 Table 6 + strict conformity + dndz norm) match 1-sigma ranges."""
        (_, grid, struct), _ = planck18_pair
        defaults = DESI_ELG_HOD_SPEC.defaults()
        assert "nbar_target" not in defaults
        assert defaults["Ac"] == pytest.approx(0.1, rel=1e-15)
        assert DESI_ELG_HOD_SPEC.param_map["Ac"].fixed is True
        assert defaults["As"] == pytest.approx(0.41, rel=1e-15)
        assert defaults["alpha_sat"] == pytest.approx(0.81, rel=1e-15)

        nbar_rocher = 0.00030564  # 1e-3 (h_R23/Mpc)^3 at h_R23 = 0.6736
        dndz_rocher = dndz_per_deg2_from_nbar(grid, nbar_rocher)
        occ_raw = _evaluate_hod_jit("DESI-ELG", grid)
        occ = _normalize_occ_jit(grid, occ_raw, dndz_per_deg2=dndz_rocher)
        assert occ.strict_conformity is True

        summ = _galaxy_summary_jit(grid, struct, occ)
        dndz = np.asarray(summ.dndz_per_deg2)
        nbar = np.asarray(summ.nbar_g)
        beff = np.asarray(summ.b_eff)
        fsat = np.asarray(summ.f_sat)
        log10_mean_mh = np.log10(np.asarray(summ.mean_Mh))
        iz = 3  # z = 1.1
        assert float(grid.z[iz]) == pytest.approx(1.1, abs=1e-12)

        # Individual functions must agree with 5-field galaxy_summary to machine precision
        # (1e-14 allows ~5-ULP FMA/SIMD reduction differences between eager and XLA JIT)
        npt.assert_allclose(
            np.asarray(galaxy_dndz_per_deg2(grid, occ)), dndz, rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(galaxy_number_density(grid, occ)), nbar, rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(effective_galaxy_bias(grid, struct, occ)), beff, rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(satellite_fraction(grid, occ)), fsat, rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(mean_halo_mass(grid, occ)), np.asarray(summ.mean_Mh), rtol=1e-14
        )

        # Pin angular dn/(dz ddeg^2) and 3D nbar_g(z) tightly to Rocher+2023 density
        npt.assert_allclose(dndz, np.asarray(dndz_rocher), rtol=1e-14)
        npt.assert_allclose(nbar, nbar_rocher, rtol=1e-12)
        npt.assert_allclose(float(nbar[iz]) / (0.6736**3), 1.0e-3, rtol=1e-4)

        # Physical Bernoulli central bounds & non-negative satellite variance
        ncen_np = np.asarray(occ.ncen)
        assert np.all((ncen_np >= 0.0) & (ncen_np <= 1.0))
        assert np.all(np.asarray(occ.sat_sat_pairs + occ.nsat - occ.nsat**2) >= 0.0)

        # Effective bias increases monotonically across z in [0.8, 1.4]
        assert np.all(np.diff(beff) > 0.0)
        assert np.all((beff > 1.05) & (beff < 1.60))
        assert 1.20 < float(beff[iz]) < 1.45

        # Tight Rocher+2023 Table 6 1-sigma checks at z = 1.1:
        # f_sat = 3.4 +1.0/-1.2 % -> [0.022, 0.044] (~0.0361)
        assert 0.022 <= float(fsat[iz]) <= 0.044
        # Exact strict-conformity 1-halo galaxy fraction (galaxies in halos with N_tot >= 2):
        # E[(N_c + N_s) * 1_{N_c + N_s >= 2}] = <N_c>(1 - exp(-mu_s)) + <N_s>
        n_in_1h = simpson_integrate(
            grid.hmf_grid * (occ.ncen * (-jnp.expm1(-occ.nsat_cond)) + occ.nsat),
            grid.w_log10Mh,
            axis=0,
        )
        f1h_11 = float(n_in_1h[iz] / summ.nbar_g[iz])
        assert 0.045 <= f1h_11 <= 0.089

        # Mean halo mass ~ 10^12.0 Msun (~ 10^11.84 Msun/h)
        assert np.all((log10_mean_mh > 11.85) & (log10_mean_mh < 12.15))

        # S1 check: overriding strict_conformity=False with default Table 6 amplitudes
        # (Ac=0.1, As=0.41) emits UserWarning and inflates f_sat ~11x to ~40.0%
        with pytest.warns(UserWarning, match="strict_conformity=False"):
            occ_noconf_raw = evaluate_hod("DESI-ELG", grid, strict_conformity=False)
        occ_noconf = _normalize_occ_jit(grid, occ_noconf_raw, dndz_per_deg2=dndz_rocher)
        fsat_noconf = np.asarray(_galaxy_summary_jit(grid, struct, occ_noconf).f_sat)
        assert 0.35 < float(fsat_noconf[iz]) < 0.45

    def test_ghod_and_zheng05_defaults_planck18_benchmarks(self, planck18_pair):
        """Updated GHOD defaults (Ac=1.0, As=0.625, dndz norm) and Zheng05 defaults match ranges."""
        (_, grid, struct), _ = planck18_pair
        iz = 3  # z = 1.1
        assert float(grid.z[iz]) == pytest.approx(1.1, abs=1e-12)
        nbar_rocher = 0.00030564
        dndz_rocher = dndz_per_deg2_from_nbar(grid, nbar_rocher)

        # --- GHOD defaults ---
        ghod_def = GHOD_HOD_SPEC.defaults()
        assert "nbar_target" not in ghod_def
        assert ghod_def["Ac"] == pytest.approx(1.0, rel=1e-15)
        assert GHOD_HOD_SPEC.param_map["Ac"].fixed is True
        assert ghod_def["As"] == pytest.approx(0.625, rel=1e-15)
        assert ghod_def["alpha_sat"] == pytest.approx(0.81, rel=1e-15)
        occ_g = _normalize_occ_jit(
            grid, _evaluate_hod_jit("GHOD", grid), dndz_per_deg2=dndz_rocher
        )
        assert occ_g.strict_conformity is False
        sg = _galaxy_summary_jit(grid, struct, occ_g)

        npt.assert_allclose(np.asarray(sg.dndz_per_deg2), np.asarray(dndz_rocher), rtol=1e-14)
        npt.assert_allclose(np.asarray(sg.nbar_g), nbar_rocher, rtol=1e-12)
        fsat_g11 = float(sg.f_sat[iz])
        beff_g11 = float(sg.b_eff[iz])
        assert 0.03 < fsat_g11 < 0.12
        assert 1.15 < beff_g11 < 1.50
        assert np.all(np.diff(np.asarray(sg.b_eff)) > 0.0)

        # --- Zheng05 defaults ---
        occ_z = _evaluate_hod_jit("Zheng05", grid)
        assert occ_z.strict_conformity is True
        sz = _galaxy_summary_jit(grid, struct, occ_z)
        nbar_z = np.asarray(sz.nbar_g)
        beff_z = np.asarray(sz.b_eff)
        fsat_z = np.asarray(sz.f_sat)
        log10_mh_z = np.log10(np.asarray(sz.mean_Mh))

        npt.assert_allclose(
            np.asarray(sz.dndz_per_deg2),
            np.asarray(dndz_per_deg2_from_nbar(grid, sz.nbar_g)),
            rtol=1e-14,
        )
        assert np.all(nbar_z > 0.0)
        assert np.all(np.diff(beff_z) > 0.0)
        assert np.all((beff_z > 1.0) & (beff_z < 2.5))
        assert np.all((fsat_z > 0.05) & (fsat_z < 0.35))
        # Step-central + alpha=1 satellites sample massive halos -> <M_h> ~ 10^12.4-10^12.85 Msun
        # and decreases monotonically with z as massive halos become rarer
        assert np.all((log10_mh_z > 12.0) & (log10_mh_z < 13.0))
        assert np.all(np.diff(log10_mh_z) < 0.0)

        # Positive mup_Mmin shifts M_min upward at z > 0 -> lower nbar, higher bias & mean_Mh
        p_evo = dict(ZHENG05_HOD_SPEC.defaults())
        p_evo["mup_Mmin"] = 0.40
        sz_evo = _galaxy_summary_jit(
            grid, struct, _evaluate_hod_jit("Zheng05", grid, p_evo)
        )
        assert np.all(np.asarray(sz_evo.nbar_g) < nbar_z)
        assert np.all(np.asarray(sz_evo.b_eff) > beff_z)
        assert np.all(np.asarray(sz_evo.mean_Mh) > np.asarray(sz.mean_Mh))

    @pytest.mark.parametrize("model_name", ["DESI-ELG", "GHOD", "Zheng05"])
    def test_default_models_bounds_variance_convexity_and_k0_consistency(
        self, planck18_pair, planck18_u_nfw_kmin, model_name: str
    ):
        """Check 0<=ncen<=1, Var(Ns)>=0, convex bounds on b_eff/mean_Mh, and I_g(k->0)/nbar==b_eff."""
        (_, grid, struct), _ = planck18_pair
        occ_raw = _evaluate_hod_jit(model_name, grid)
        if model_name != "Zheng05":
            dndz_rocher = dndz_per_deg2_from_nbar(grid, 0.00030564)
            occ = _normalize_occ_jit(grid, occ_raw, dndz_per_deg2=dndz_rocher)
        else:
            occ = occ_raw
        summ = _galaxy_summary_jit(grid, struct, occ)

        # 1. Physical Bernoulli probability range 0 <= <N_cen> <= 1
        ncen_np = np.asarray(occ.ncen)
        assert np.all((ncen_np >= 0.0) & (ncen_np <= 1.0))

        # 2. Non-negative satellite variance: Var(N_s) = <N_s(N_s - 1)> + <N_s> - <N_s>^2 >= 0
        var_ns = np.asarray(occ.sat_sat_pairs + occ.nsat - occ.nsat * occ.nsat)
        assert np.all(var_ns >= 0.0)

        # 3. Convex-combination bounds at every redshift
        bh_np = np.asarray(struct.b_h)
        beff_np = np.asarray(summ.b_eff)
        assert np.all(beff_np >= np.min(bh_np, axis=0))
        assert np.all(beff_np <= np.max(bh_np, axis=0))

        mh_np = np.asarray(grid.Mh)
        mean_mh_np = np.asarray(summ.mean_Mh)
        assert np.all((mean_mh_np >= mh_np[0]) & (mean_mh_np <= mh_np[-1]))

        # 4. k -> 0 2-halo consistency: I_g(k -> 0, z) / nbar_g(z) == b_eff(z)
        # Exact k = 0 (u == 1): machine precision (eager vs JIT Simpson reduction)
        ig_k0 = simpson_integrate(
            grid.hmf_grid * struct.b_h * (occ.ncen + occ.nsat),
            grid.w_log10Mh,
            axis=0,
        )
        npt.assert_allclose(np.asarray(ig_k0 / summ.nbar_g), beff_np, rtol=1e-14)

        # Physical NFW profile at grid.k[0] = 1e-4 Mpc^-1: agrees with b_eff to < 1e-5
        ig_kmin = simpson_integrate(
            grid.hmf_grid * struct.b_h * (occ.ncen + occ.nsat * planck18_u_nfw_kmin),
            grid.w_log10Mh,
            axis=0,
        )
        npt.assert_allclose(np.asarray(ig_kmin / summ.nbar_g), beff_np, rtol=1e-5)

    def test_desi_elg_dndz_extended_joint_grid_to_z6_and_grad(self):
        """Realistic DESI ELG dndz_extended.p on joint galaxy+CIB grid to z=6 with zero slices & AD."""
        dndz_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "minimal"
            / "gal"
            / "dndz_extended.p"
        )
        with dndz_path.open("rb") as fh:
            dndz_data = pickle.load(fh)
        z_tab = np.asarray(dndz_data["zrange"], dtype=np.float64)
        pz_mean = np.mean(np.asarray(dndz_data["dndz"], dtype=np.float64), axis=0)
        assert z_tab[-1] == pytest.approx(2.95, abs=1e-12)

        # Joint galaxy + CIB grid extending to z = 6 with pz == 0 strictly for z > 2.95
        z_joint = np.array(
            [0.5, 0.85, 0.95, 1.1, 1.4, 2.0, 2.95, 3.5, 4.5, 6.0], dtype=np.float64
        )
        k_joint = np.geomspace(1e-4, 25.0, 15, dtype=np.float64)
        mh_joint = np.geomspace(1e10, 10.0**15.5, 111, dtype=np.float64)
        cosmo_j = Cosmology(z_joint, k_joint, mh_joint, use_little_h=False)
        grid_j = cosmo_j.to_jax_grid()
        struct_j = compute_halo_structure(grid_j)

        pz_np = np.interp(z_joint, z_tab, pz_mean, left=0.0, right=0.0)
        zero_mask = pz_np == 0.0
        pos_mask = ~zero_mask
        assert np.all(zero_mask[z_joint > 2.95])
        assert np.all(pos_mask[z_joint <= 2.95])

        pz_j = jnp.asarray(pz_np, dtype=jnp.float64)
        ntot_deg2 = 2400.0
        expected_dndz = pz_np * ntot_deg2

        # Must evaluate cleanly without triggering max(ncen) > 1 warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            occ_raw = evaluate_hod("DESI-ELG", grid_j)
            occ = normalize_occupation_to_dndz(
                grid_j,
                occ_raw,
                dndz_per_deg2_normed=pz_j,
                Ntot_deg2=ntot_deg2,
            )
        assert not any("> 1.0" in str(w.message) for w in caught)

        # 1. Exact angular density match everywhere (including exact 0.0 for z > 2.95)
        dndz_out = np.asarray(galaxy_dndz_per_deg2(grid_j, occ))
        npt.assert_allclose(dndz_out, expected_dndz, rtol=1e-13, atol=1e-15)
        npt.assert_array_equal(dndz_out[zero_mask], 0.0)

        # 2. Exact zero occupations & pair moments outside survey; 0 <= ncen <= 1 everywhere
        ncen_np = np.asarray(occ.ncen)
        nsat_np = np.asarray(occ.nsat)
        npt.assert_array_equal(ncen_np[:, zero_mask], 0.0)
        npt.assert_array_equal(nsat_np[:, zero_mask], 0.0)
        npt.assert_array_equal(np.asarray(occ.cen_sat_pairs)[:, zero_mask], 0.0)
        npt.assert_array_equal(np.asarray(occ.sat_sat_pairs)[:, zero_mask], 0.0)
        assert np.all((ncen_np >= 0.0) & (ncen_np <= 1.0))
        assert float(np.max(ncen_np[:, pos_mask])) > 0.0

        # Positive-redshift summary checks
        summ = _galaxy_summary_jit(grid_j, struct_j, occ)
        npt.assert_allclose(np.asarray(summ.dndz_per_deg2), expected_dndz, rtol=1e-13, atol=1e-15)
        assert np.all(np.isfinite(np.asarray(summ.b_eff)[pos_mask]))
        assert np.all(np.isfinite(np.asarray(summ.f_sat)[pos_mask]))

        # 3. Finite, NaN-free jax.grad w.r.t. HOD params AND Ntot_deg2 on the full joint grid
        #    (even with pz == 0 slices at z = 3.5, 4.5, 6.0!) vs central finite differences.
        base = dict(DESI_ELG_HOD_SPEC.defaults())
        base["log10M0"] = 11.377  # interior of 0.05 dex bin for smooth FD
        keys = list(base.keys())
        theta0 = np.array(
            [float(base[k]) for k in keys] + [ntot_deg2], dtype=np.float64
        )
        z_weights = jnp.linspace(0.5, 1.5, len(z_joint), dtype=jnp.float64)

        def _joint_loss(theta):
            p = {k: theta[i] for i, k in enumerate(keys)}
            ntot_v = theta[-1]
            o_raw = evaluate_hod("DESI-ELG", grid_j, p)
            o = normalize_occupation_to_dndz(
                grid_j,
                o_raw,
                dndz_per_deg2_normed=pz_j,
                Ntot_deg2=ntot_v,
            )
            # Limber-like tracer integrands across the entire z in [0.5, 6.0] grid:
            # angular density, unnormalized 2h bias kernel, and 1h pair kernel
            dndz_g = galaxy_dndz_per_deg2(grid_j, o)
            ig_num = simpson_integrate(
                grid_j.hmf_grid * struct_j.b_h * o.ntot, grid_j.w_log10Mh, axis=0
            )
            p1h_num = simpson_integrate(
                grid_j.hmf_grid * (2.0 * o.cen_sat_pairs + o.sat_sat_pairs),
                grid_j.w_log10Mh,
                axis=0,
            )
            return (
                1e-4 * jnp.sum(z_weights * dndz_g)
                + 1e3 * jnp.sum(z_weights * ig_num)
                + 1e4 * jnp.sum(z_weights * p1h_num)
            )

        _joint_loss_jit = jax.jit(_joint_loss)
        _joint_grad_jit = jax.jit(jax.grad(_joint_loss))

        val0 = float(_joint_loss_jit(jnp.asarray(theta0)))
        g_ad = np.asarray(_joint_grad_jit(jnp.asarray(theta0)))
        g_fd = _central_fd_vector(
            lambda v: float(_joint_loss_jit(jnp.asarray(v, dtype=jnp.float64))),
            theta0,
            eps=1e-6,
        )
        assert np.isfinite(val0)
        assert np.all(np.isfinite(g_ad))
        p_scale = np.where(np.abs(theta0) > 1e-12, np.abs(theta0), 1.0)
        npt.assert_allclose(g_ad * p_scale, g_fd * p_scale, rtol=1e-6, atol=1e-9)

    def test_observables_independent_scipy_quad_oracle(self):
        """Cross-check values & continuous d(f_sat)/d(log10M0) against direct scipy.quad (no expm1)."""
        # 1801 nodes on [9.5, 15.5] (0.00333 dex) places log10M0=11.50 at exact even node 600
        log10_m_min, log10_m_max, nmh = 9.5, 15.5, 1801
        z_arr = np.array([0.5, 1.1], dtype=np.float64)
        grid, struct = _make_analytic_grid_and_structure(
            log10_m_min=log10_m_min, log10_m_max=log10_m_max, nmh=nmh, z_arr=z_arr
        )
        nbar_target_val = 0.00030564
        dndz_target_vec = dndz_per_deg2_from_nbar(grid, nbar_target_val)
        dv_deg2_np = np.asarray(comoving_volume_per_z_deg2(grid))

        # Independent direct physical formulas (zero expm1/log-space duplication from src/)
        def _ref_ghod(lm, lmc, sig, ac):
            u = (lm - lmc) / sig
            return (ac / (math.sqrt(2.0 * math.pi) * sig)) * math.exp(-0.5 * u * u)

        def _ref_mhmq(lm, gam, lmc, sig, ac):
            u = (lm - lmc) / sig
            return _ref_ghod(lm, lmc, sig, ac) * float(scipy_erfc(-gam * u / math.sqrt(2.0)))

        def _ref_z05_ncen(lm, lmm, sig_lnm, z_val, mup):
            lmm_z = lmm + (z_val / (1.0 + z_val)) * mup
            return 0.5 * float(scipy_erfc(-_LN10 * (lm - lmm_z) / sig_lnm))

        def _ref_nsat_direct(lm, As, lm0, lm1, alpha):
            if lm <= lm0:
                return 0.0
            return As * (((10.0**lm) - (10.0**lm0)) / (10.0**lm1)) ** alpha

        def _ref_dnsat_dlm0_direct(lm, As, lm0, lm1, alpha):
            if lm <= lm0 or alpha == 0.0:
                return 0.0
            m0 = 10.0**lm0
            m1 = 10.0**lm1
            return -alpha * _LN10 * As * (m0 / m1) * (((10.0**lm) - m0) / m1) ** (
                alpha - 1.0
            )

        # Part A: Smooth C^2 (alpha=3.0) and exact-node C^0 (alpha=1.0) -> < 1e-10 vs scipy.quad
        # Part B: Realistic defaults (alpha=0.81 for DESI-ELG & GHOD, alpha=1.0 for Zheng05)
        #         verifying BOTH observable values AND continuous d(f_sat)/d(log10M0) vs jax.grad!
        configs = [
            (
                "DESI-ELG",
                True,
                {
                    "gamma": 3.2,
                    "log10Mc": 11.80,
                    "sigmaM": 0.35,
                    "Ac": 0.1,
                    "As": 0.41,
                    "log10M0": 11.50,  # exact even node index 600
                    "log10M1": 13.00,
                    "alpha_sat": 3.0,
                },
                dndz_target_vec,
                1e-10,
                False,
            ),
            (
                "DESI-ELG",
                True,
                {
                    "gamma": 5.47,
                    "log10Mc": 11.8116,
                    "sigmaM": 0.30,
                    "Ac": 0.1,
                    "As": 0.41,
                    "log10M0": 11.3716,  # realistic Rocher+2023 Table 6 default
                    "log10M1": 13.1716,
                    "alpha_sat": 0.81,
                },
                dndz_target_vec,
                1e-4,
                True,
            ),
            (
                "GHOD",
                False,
                {
                    "log10Mc": 12.0616,
                    "sigmaM": 0.11,
                    "Ac": 1.0,
                    "As": 0.625,
                    "log10M0": 11.8916,  # realistic GHOD default
                    "log10M1": 13.1716,
                    "alpha_sat": 0.81,
                },
                dndz_target_vec,
                1e-4,
                True,
            ),
            (
                "Zheng05",
                True,
                {
                    "log10Mmin": 11.47,
                    "sigma_lnM": 0.40,
                    "log10M0": 11.50,  # exact even node + realistic Zheng05 default alpha=1.0
                    "log10M1": 12.80,
                    "alpha_sat": 1.0,
                    "mup_Mmin": 0.30,
                    "mup_M1": -0.20,
                },
                None,
                1e-10,
                True,
            ),
        ]

        for name, conf, params, dndz_t, val_rtol, check_dfsat_grad in configs:
            occ_raw = _evaluate_hod_jit(name, grid, params, strict_conformity=conf)
            occ = (
                _normalize_occ_jit(grid, occ_raw, dndz_per_deg2=dndz_t)
                if dndz_t is not None
                else occ_raw
            )
            summ = _galaxy_summary_jit(grid, struct, occ)
            lm0 = params["log10M0"]

            dfsat_dlm0_jax_all = None
            if check_dfsat_grad:
                def _fsat_vec_of_lm0(
                    lm0_v, _name=name, _p=params, _c=conf, _dt=dndz_t
                ):
                    p_var = dict(_p)
                    p_var["log10M0"] = lm0_v
                    o_r = evaluate_hod(_name, grid, p_var, strict_conformity=_c)
                    o_u = (
                        normalize_occupation_to_dndz(grid, o_r, dndz_per_deg2=_dt)
                        if _dt is not None
                        else o_r
                    )
                    return satellite_fraction(grid, o_u)

                dfsat_dlm0_jax_all = np.asarray(
                    jax.jit(jax.jacrev(_fsat_vec_of_lm0))(jnp.float64(lm0))
                )

            for iz, z_val in enumerate(z_arr):
                def _occ_pair(lm: float, _name=name, _p=params, _z=z_val, _c=conf):
                    if _name == "DESI-ELG":
                        nc = _ref_mhmq(lm, _p["gamma"], _p["log10Mc"], _p["sigmaM"], _p["Ac"])
                        mu = _ref_nsat_direct(lm, _p["As"], _p["log10M0"], _p["log10M1"], _p["alpha_sat"])
                    elif _name == "GHOD":
                        nc = _ref_ghod(lm, _p["log10Mc"], _p["sigmaM"], _p["Ac"])
                        mu = _ref_nsat_direct(lm, _p["As"], _p["log10M0"], _p["log10M1"], _p["alpha_sat"])
                    else:
                        nc = _ref_z05_ncen(lm, _p["log10Mmin"], _p["sigma_lnM"], _z, _p["mup_Mmin"])
                        lm1_z = _p["log10M1"] + (_z / (1.0 + _z)) * _p["mup_M1"]
                        mu = _ref_nsat_direct(lm, 1.0, _p["log10M0"], lm1_z, _p["alpha_sat"])
                    ns = nc * mu if _c else mu
                    return nc, ns

                def _quad_over_m(fn):
                    v, _ = scipy_quad(
                        fn,
                        log10_m_min,
                        log10_m_max,
                        points=[lm0],
                        epsabs=0.0,
                        epsrel=1e-11,
                        limit=200,
                    )
                    return v

                nbar_ref = _quad_over_m(
                    lambda lm: float(_analytic_hmf(lm, z_val)) * sum(_occ_pair(lm))
                )
                nsat_bar_ref = _quad_over_m(
                    lambda lm: float(_analytic_hmf(lm, z_val)) * _occ_pair(lm)[1]
                )
                bias_num_ref = _quad_over_m(
                    lambda lm: float(_analytic_hmf(lm, z_val))
                    * float(_analytic_bias(lm, z_val))
                    * sum(_occ_pair(lm))
                )
                mass_num_ref = _quad_over_m(
                    lambda lm: float(_analytic_hmf(lm, z_val))
                    * (10.0**lm)
                    * sum(_occ_pair(lm))
                )

                if dndz_t is not None:
                    npt.assert_allclose(
                        float(summ.dndz_per_deg2[iz]), float(dndz_t[iz]), rtol=1e-14
                    )
                    npt.assert_allclose(
                        float(summ.nbar_g[iz]), nbar_target_val, rtol=1e-13
                    )
                else:
                    npt.assert_allclose(
                        float(summ.dndz_per_deg2[iz]),
                        dv_deg2_np[iz] * nbar_ref,
                        rtol=val_rtol,
                    )
                    npt.assert_allclose(float(summ.nbar_g[iz]), nbar_ref, rtol=val_rtol)
                npt.assert_allclose(float(summ.b_eff[iz]), bias_num_ref / nbar_ref, rtol=val_rtol)
                npt.assert_allclose(float(summ.f_sat[iz]), nsat_bar_ref / nbar_ref, rtol=val_rtol)
                npt.assert_allclose(float(summ.mean_Mh[iz]), mass_num_ref / nbar_ref, rtol=val_rtol)

                if check_dfsat_grad:
                    # Continuous Leibniz-rule derivative d(f_sat)/d(log10M0):
                    # f_sat = nsat_bar / (ncen_bar + nsat_bar)
                    # => df_sat/dlm0 = (ncen_bar / nbar^2) * d(nsat_bar)/dlm0
                    def _dnsat_dlm0(lm: float, _name=name, _p=params, _z=z_val, _c=conf):
                        if _name == "DESI-ELG":
                            nc = _ref_mhmq(lm, _p["gamma"], _p["log10Mc"], _p["sigmaM"], _p["Ac"])
                            dmu = _ref_dnsat_dlm0_direct(lm, _p["As"], _p["log10M0"], _p["log10M1"], _p["alpha_sat"])
                        elif _name == "GHOD":
                            nc = _ref_ghod(lm, _p["log10Mc"], _p["sigmaM"], _p["Ac"])
                            dmu = _ref_dnsat_dlm0_direct(lm, _p["As"], _p["log10M0"], _p["log10M1"], _p["alpha_sat"])
                        else:
                            nc = _ref_z05_ncen(lm, _p["log10Mmin"], _p["sigma_lnM"], _z, _p["mup_Mmin"])
                            lm1_z = _p["log10M1"] + (_z / (1.0 + _z)) * _p["mup_M1"]
                            dmu = _ref_dnsat_dlm0_direct(lm, 1.0, _p["log10M0"], lm1_z, _p["alpha_sat"])
                        return nc * dmu if _c else dmu

                    dnsat_bar_ref = _quad_over_m(
                        lambda lm: float(_analytic_hmf(lm, z_val)) * _dnsat_dlm0(lm)
                    )
                    ncen_bar_ref = nbar_ref - nsat_bar_ref
                    dfsat_dlm0_ref = (ncen_bar_ref / (nbar_ref**2)) * dnsat_bar_ref

                    dfsat_dlm0_jax = float(dfsat_dlm0_jax_all[iz])
                    assert dfsat_dlm0_jax < 0.0 and dfsat_dlm0_ref < 0.0
                    # Fixed-grid Simpson gradient matches continuous Leibniz integral:
                    # alpha=1.0 has a bounded step in dNsat/dlm0 (< 1%), while alpha=0.81
                    # has a weak (M - M0)^(-0.19) integrable singularity (< 3% at 0.005 dex).
                    grad_rtol = 1e-2 if params["alpha_sat"] >= 1.0 else 3e-2
                    npt.assert_allclose(dfsat_dlm0_jax, dfsat_dlm0_ref, rtol=grad_rtol)

    @pytest.mark.parametrize(
        "model_name,strict_conf,extra_params",
        [
            ("DESI-ELG", True, {}),
            ("DESI-ELG", False, {"alpha_sat": 0.59}),
            ("GHOD", False, {}),
            ("Zheng05", True, {"mup_Mmin": 0.30, "mup_M1": -0.25}),
        ],
    )
    def test_exact_little_h_invariance_all_models(
        self, planck18_pair, model_name: str, strict_conf: bool, extra_params: dict
    ):
        """Exact h-invariance with identical h-independent dndz_per_deg2 / (pz, Ntot)."""
        (_, grid_noh, struct_noh), (_, grid_h, struct_h) = planck18_pair
        h = float(grid_noh.h)
        log10_h = math.log10(h)

        # Volume element dV/(dz ddeg^2) scales by exact h^3: (Mpc/h)^3 = h^3 * Mpc^3
        dv_noh = np.asarray(comoving_volume_per_z_deg2(grid_noh))
        dv_h = np.asarray(comoving_volume_per_z_deg2(grid_h))
        npt.assert_allclose(dv_h, dv_noh * (h**3), rtol=1e-14)

        spec_map = {
            "DESI-ELG": DESI_ELG_HOD_SPEC,
            "GHOD": GHOD_HOD_SPEC,
            "Zheng05": ZHENG05_HOD_SPEC,
        }
        p_noh = dict(spec_map[model_name].defaults())
        p_noh.update(extra_params)

        # Shift ONLY mass parameters by +log10(h); angular dndz is strictly h-independent!
        mass_keys = ("log10Mc", "log10M0", "log10M1", "log10Mmin")
        p_h = {k: (v + log10_h if k in mass_keys else v) for k, v in p_noh.items()}

        pz_same = jnp.linspace(0.6, 1.4, grid_noh.Nz, dtype=jnp.float64)
        ntot_same = jnp.float64(2400.0)
        dndz_same = pz_same * ntot_same

        if model_name != "Zheng05":
            mode_kwargs = (
                None,  # raw pure-theory evaluate_hod
                {"dndz_per_deg2": dndz_same},
                {"dndz_per_deg2_normed": pz_same, "Ntot_deg2": ntot_same},
            )
        else:
            mode_kwargs = (None,)

        occ_noh_raw = _evaluate_hod_jit(
            model_name, grid_noh, p_noh, strict_conformity=strict_conf
        )
        occ_h_raw = _evaluate_hod_jit(
            model_name, grid_h, p_h, strict_conformity=strict_conf
        )

        for dndz_kw in mode_kwargs:
            if dndz_kw is None:
                occ_noh = occ_noh_raw
                occ_h = occ_h_raw
            else:
                occ_noh = _normalize_occ_jit(grid_noh, occ_noh_raw, **dndz_kw)
                occ_h = _normalize_occ_jit(grid_h, occ_h_raw, **dndz_kw)

            # Occupations themselves are dimensionless and identical node-by-node (< 1e-13)
            npt.assert_allclose(
                np.asarray(occ_noh.ncen), np.asarray(occ_h.ncen), rtol=1e-13, atol=1e-15
            )
            npt.assert_allclose(
                np.asarray(occ_noh.nsat), np.asarray(occ_h.nsat), rtol=1e-13, atol=1e-15
            )
            npt.assert_allclose(
                np.asarray(occ_noh.cen_sat_pairs),
                np.asarray(occ_h.cen_sat_pairs),
                rtol=1e-13,
                atol=1e-15,
            )
            npt.assert_allclose(
                np.asarray(occ_noh.sat_sat_pairs),
                np.asarray(occ_h.sat_sat_pairs),
                rtol=1e-13,
                atol=1e-15,
            )

            s_noh = _galaxy_summary_jit(grid_noh, struct_noh, occ_noh)
            s_h = _galaxy_summary_jit(grid_h, struct_h, occ_h)

            # Exact h-invariance & scaling laws:
            # dndz_per_deg2, b_eff, f_sat strictly invariant (< 1e-13);
            # nbar_g(h) == nbar_g(no-h) * h^-3 (equivalently nbar_g(no-h) == nbar_g(h) * h^3);
            # <M_h>(no-h) == <M_h>(h) / h.
            npt.assert_allclose(
                np.asarray(s_noh.dndz_per_deg2),
                np.asarray(s_h.dndz_per_deg2),
                rtol=1e-13,
            )
            npt.assert_allclose(
                np.asarray(galaxy_dndz_per_deg2(grid_noh, occ_noh)),
                np.asarray(galaxy_dndz_per_deg2(grid_h, occ_h)),
                rtol=1e-13,
            )
            npt.assert_allclose(np.asarray(s_noh.b_eff), np.asarray(s_h.b_eff), rtol=1e-13)
            npt.assert_allclose(np.asarray(s_noh.f_sat), np.asarray(s_h.f_sat), rtol=1e-13)
            npt.assert_allclose(
                np.asarray(s_h.nbar_g), np.asarray(s_noh.nbar_g) * (h**-3), rtol=1e-13
            )
            npt.assert_allclose(
                np.asarray(s_noh.mean_Mh), np.asarray(s_h.mean_Mh) / h, rtol=1e-12
            )

    def test_s2_unshifted_log10M1_on_little_h_warns_and_shifts_fsat(
        self, planck18_pair
    ):
        """S2: Omitting log10M1 on use_little_h=True emits UserWarning and shifts n_sat/n_cen by h^0.81."""
        (_, grid_noh, _), (_, grid_h, struct_h) = planck18_pair
        h = float(grid_noh.h)
        log10_h = math.log10(h)
        dndz_same = dndz_per_deg2_from_nbar(grid_noh, 0.00030564)

        p_noh = dict(DESI_ELG_HOD_SPEC.defaults())
        p_h_full = {
            k: (v + log10_h if k in ("log10Mc", "log10M0", "log10M1") else v)
            for k, v in p_noh.items()
        }
        # Omit fixed log10M1 so physical Msun default is auto-filled on little-h grid
        p_h_missing_m1 = {k: v for k, v in p_h_full.items() if k != "log10M1"}

        occ_good = _normalize_occ_jit(
            grid_h, _evaluate_hod_jit("DESI-ELG", grid_h, p_h_full), dndz_per_deg2=dndz_same
        )
        with pytest.warns(UserWarning, match="log10M1"):
            occ_bad_raw = evaluate_hod("DESI-ELG", grid_h, p_h_missing_m1)
        occ_bad = _normalize_occ_jit(grid_h, occ_bad_raw, dndz_per_deg2=dndz_same)

        fsat_good = np.asarray(_galaxy_summary_jit(grid_h, struct_h, occ_good).f_sat)
        fsat_bad = np.asarray(_galaxy_summary_jit(grid_h, struct_h, occ_bad).f_sat)
        # Unshifted M1 is larger by 1/h, scaling mu_sat and hence n_sat/n_cen = f_sat/(1-f_sat) by h^alpha
        ratio_sat_to_cen = (fsat_bad / (1.0 - fsat_bad)) / (
            fsat_good / (1.0 - fsat_good)
        )
        npt.assert_allclose(ratio_sat_to_cen, h ** p_noh["alpha_sat"], rtol=1e-12)


# =============================================================================
# 4. Automatic Differentiation & Boundary / Extreme Stress Tests
# =============================================================================


class TestADAndBoundaryStress:
    """jax.grad vs. central FD, 1st-3rd order AD on boundaries/tails, and NaN propagation."""

    @pytest.mark.parametrize(
        "model_name,strict_conf,use_dndz_norm,param_overrides",
        [
            ("DESI-ELG", True, False, {"log10M0": 11.337}),
            ("DESI-ELG", True, True, {"log10M0": 11.337}),
            ("DESI-ELG", False, True, {"log10M0": 11.337, "alpha_sat": 0.59}),
            ("GHOD", False, False, {"log10M0": 11.837, "alpha_sat": 0.81}),
            ("GHOD", False, True, {"log10M0": 11.837, "alpha_sat": 0.81}),
            (
                "Zheng05",
                True,
                False,
                {"log10M0": 11.537, "mup_Mmin": 0.25, "mup_M1": -0.35},
            ),
        ],
    )
    def test_galaxy_summary_grad_vs_central_fd_all_params(
        self,
        analytic_grid_struct,
        model_name: str,
        strict_conf: bool,
        use_dndz_norm: bool,
        param_overrides: dict,
    ):
        """Reverse- & forward-mode AD match central FD (< 1e-6) for raw & normalized HODs."""
        # Grid spacing is 0.05 dex on [9.5, 15.5], so log10M0 (ending in .x37) sits
        # cleanly in the interior of a mass bin (smooth w.r.t. +/-1e-6 FD perturbations).
        grid, struct = analytic_grid_struct
        z_weights = jnp.array([0.15, 0.25, 0.35, 0.25], dtype=jnp.float64)

        spec_map = {
            "DESI-ELG": DESI_ELG_HOD_SPEC,
            "GHOD": GHOD_HOD_SPEC,
            "Zheng05": ZHENG05_HOD_SPEC,
        }
        base_params = dict(spec_map[model_name].defaults())
        base_params.update(param_overrides)
        keys = list(base_params.keys())
        dndz_scalar0 = 2400.0
        theta0 = np.array(
            [float(base_params[k]) for k in keys]
            + ([dndz_scalar0] if use_dndz_norm else []),
            dtype=np.float64,
        )

        def _unpack(theta):
            return {k: theta[i] for i, k in enumerate(keys)}

        obs_names = ("dndz_per_deg2", "nbar_g", "b_eff", "f_sat", "mean_Mh", "pairs")

        def _obs_vec(theta):
            occ = evaluate_hod(
                model_name, grid, _unpack(theta), strict_conformity=strict_conf
            )
            if use_dndz_norm:
                occ = normalize_occupation_to_dndz(grid, occ, dndz_per_deg2=theta[-1])
            summ = galaxy_summary(grid, struct, occ)
            return jnp.array(
                [
                    jnp.sum(z_weights * jnp.log(summ.dndz_per_deg2)),
                    jnp.sum(z_weights * jnp.log(summ.nbar_g)),
                    jnp.sum(z_weights * summ.b_eff),
                    jnp.sum(z_weights * summ.f_sat),
                    jnp.sum(z_weights * jnp.log10(summ.mean_Mh)),
                    jnp.sum(
                        grid.hmf_grid
                        * (occ.cen_sat_pairs + occ.sat_sat_pairs)
                        * grid.w_log10Mh[:, None]
                        * z_weights[None, :]
                    ),
                ],
                dtype=jnp.float64,
            )

        _obs_vec_jit = jax.jit(_obs_vec)

        @jax.jit
        def _vals_and_jacs_jit(theta):
            vals = _obs_vec(theta)
            j_rev = jax.jacrev(_obs_vec)(theta)
            j_fwd = jax.jacfwd(_obs_vec)(theta)
            return vals, j_rev, j_fwd

        theta_j = jnp.asarray(theta0, dtype=jnp.float64)
        vals, j_rev, j_fwd = _vals_and_jacs_jit(theta_j)
        j_fd = _central_fd_jacobian(
            lambda v: _obs_vec_jit(jnp.asarray(v, dtype=jnp.float64)),
            theta0,
            eps=1e-6,
        )

        vals_np = np.asarray(vals, dtype=np.float64)
        j_rev_np = np.asarray(j_rev, dtype=np.float64)
        j_fwd_np = np.asarray(j_fwd, dtype=np.float64)
        assert np.all(np.isfinite(vals_np))
        assert np.all(np.isfinite(j_rev_np))
        assert np.all(np.isfinite(j_fwd_np))

        # Compare scale-normalized derivatives (scale_j * df/dtheta_j) so parameters
        # spanning several orders of magnitude (sigmaM ~ 0.3 vs dndz_per_deg2 ~ 2400)
        # are checked at uniform precision without roundoff amplification.
        p_scale = np.where(np.abs(theta0) > 1e-12, np.abs(theta0), 1.0)
        for i_obs, obs_name in enumerate(obs_names):
            # Forward- and reverse-mode AD must agree to near machine precision
            npt.assert_allclose(
                j_rev_np[i_obs] * p_scale,
                j_fwd_np[i_obs] * p_scale,
                rtol=1e-12,
                atol=1e-14,
            )
            # Both must match central finite differences to < 1e-6
            npt.assert_allclose(
                j_rev_np[i_obs] * p_scale,
                j_fd[i_obs] * p_scale,
                rtol=1e-6,
                atol=1e-9,
            )

            # Analytic zero-gradient check: under strict_conformity=True for DESI-ELG,
            # d(obs)/dAc == 0 (and elasticity dndz * d(obs)/d(dndz) == 0 when normalized)
            if model_name == "DESI-ELG" and strict_conf and obs_name in (
                "b_eff",
                "f_sat",
                "mean_Mh",
            ):
                assert abs(j_rev_np[i_obs, keys.index("Ac")]) < 1e-14
                if use_dndz_norm:
                    assert abs(theta0[-1] * j_rev_np[i_obs, -1]) < 1e-14

    def test_dndz_inputs_and_zero_slice_grad_vs_central_fd(self, analytic_grid_struct):
        """jax.grad vs central FD w.r.t. dndz_per_deg2, dndz_per_deg2_normed, Ntot_deg2 & zero slices."""
        grid, struct = analytic_grid_struct
        base = dict(DESI_ELG_HOD_SPEC.defaults())
        base["log10M0"] = 11.337  # interior of 0.05 dex bin
        hod_keys = ("log10Mc", "sigmaM", "As", "log10M0", "alpha_sat")
        z_weights = jnp.array([0.2, 0.3, 0.35, 0.15], dtype=jnp.float64)

        def _tracer_loss(occ):
            dndz_g = galaxy_dndz_per_deg2(grid, occ)
            ig_num = simpson_integrate(
                grid.hmf_grid * struct.b_h * occ.ntot, grid.w_log10Mh, axis=0
            )
            p1h_num = simpson_integrate(
                grid.hmf_grid * (2.0 * occ.cen_sat_pairs + occ.sat_sat_pairs),
                grid.w_log10Mh,
                axis=0,
            )
            return (
                1e-4 * jnp.sum(z_weights * dndz_g)
                + 1e3 * jnp.sum(z_weights * ig_num)
                + 1e4 * jnp.sum(z_weights * p1h_num)
            )

        # --- Mode A: 1D dndz_per_deg2 array WITH a zero slice (index 3 == 0.0) ---
        dndz_with_zero = np.array([1100.0, 2600.0, 3200.0, 0.0], dtype=np.float64)
        theta_a = np.concatenate(
            [[float(base[k]) for k in hod_keys], dndz_with_zero]
        )

        @jax.jit
        def _loss_a(theta):
            p = dict(base)
            for i, k in enumerate(hod_keys):
                p[k] = theta[i]
            occ_raw = evaluate_hod("DESI-ELG", grid, p)
            occ = normalize_occupation_to_dndz(
                grid, occ_raw, dndz_per_deg2=theta[len(hod_keys) :]
            )
            return _tracer_loss(occ)

        val_a, g_a_rev = jax.jit(jax.value_and_grad(_loss_a))(jnp.asarray(theta_a))
        g_a_fwd = jax.jit(jax.jacfwd(_loss_a))(jnp.asarray(theta_a))
        g_a_rev_np = np.asarray(g_a_rev)
        g_a_fwd_np = np.asarray(g_a_fwd)
        assert np.isfinite(float(val_a))
        assert np.all(np.isfinite(g_a_rev_np))
        assert np.all(np.isfinite(g_a_fwd_np))
        p_scale_a = np.where(np.abs(theta_a) > 1e-12, np.abs(theta_a), 1.0)
        npt.assert_allclose(g_a_rev_np * p_scale_a, g_a_fwd_np * p_scale_a, rtol=1e-12, atol=1e-14)
        # Check FD on all interior-positive coordinates (HOD params + positive dndz entries);
        # zero slice index -1 has valid one-sided right derivative (negative perturbation invalid!)
        fd_pos = _central_fd_vector(
            lambda v: float(_loss_a(jnp.asarray(np.append(v, 0.0), dtype=jnp.float64))),
            theta_a[:-1],
            eps=1e-6,
        )
        npt.assert_allclose(
            g_a_rev_np[:-1] * p_scale_a[:-1], fd_pos * p_scale_a[:-1], rtol=1e-6, atol=1e-9
        )
        # One-sided right FD at the dndz == 0.0 slice matches AD derivative!
        eps_z = 1e-5
        t_plus = theta_a.copy()
        t_plus[-1] = eps_z
        right_fd_zero = (float(_loss_a(jnp.asarray(t_plus))) - float(val_a)) / eps_z
        npt.assert_allclose(g_a_rev_np[-1], right_fd_zero, rtol=1e-5)

        # --- Mode B: (dndz_per_deg2_normed with zero slice, Ntot_deg2) ---
        pz_with_zero = np.array([0.45, 1.15, 1.40, 0.0], dtype=np.float64)
        ntot0 = 2400.0
        theta_b = np.concatenate(
            [[float(base[k]) for k in hod_keys], pz_with_zero, [ntot0]]
        )

        @jax.jit
        def _loss_b(theta):
            p = dict(base)
            for i, k in enumerate(hod_keys):
                p[k] = theta[i]
            n_h = len(hod_keys)
            occ_raw = evaluate_hod("DESI-ELG", grid, p)
            occ = normalize_occupation_to_dndz(
                grid,
                occ_raw,
                dndz_per_deg2_normed=theta[n_h : n_h + 4],
                Ntot_deg2=theta[-1],
            )
            return _tracer_loss(occ)

        val_b, g_b_rev = jax.jit(jax.value_and_grad(_loss_b))(jnp.asarray(theta_b))
        g_b_fwd = jax.jit(jax.jacfwd(_loss_b))(jnp.asarray(theta_b))
        g_b_rev_np = np.asarray(g_b_rev)
        g_b_fwd_np = np.asarray(g_b_fwd)
        assert np.isfinite(float(val_b))
        assert np.all(np.isfinite(g_b_rev_np))
        assert np.all(np.isfinite(g_b_fwd_np))
        p_scale_b = np.where(np.abs(theta_b) > 1e-12, np.abs(theta_b), 1.0)
        npt.assert_allclose(g_b_rev_np * p_scale_b, g_b_fwd_np * p_scale_b, rtol=1e-12, atol=1e-14)
        # Central FD on HOD params + positive pz entries + Ntot_deg2 (skipping pz[3] == 0.0)
        idx_zero = len(hod_keys) + 3
        active_idx = [i for i in range(theta_b.size) if i != idx_zero]

        def _eval_active(v_act):
            full = theta_b.copy()
            full[active_idx] = v_act
            return float(_loss_b(jnp.asarray(full, dtype=jnp.float64)))

        fd_b_act = _central_fd_vector(_eval_active, theta_b[active_idx], eps=1e-6)
        npt.assert_allclose(
            g_b_rev_np[active_idx] * p_scale_b[active_idx],
            fd_b_act * p_scale_b[active_idx],
            rtol=1e-6,
            atol=1e-9,
        )
        # One-sided right FD at pz[3] == 0.0 matches AD derivative
        t_b_plus = theta_b.copy()
        t_b_plus[idx_zero] = 1e-7
        right_fd_pz0 = (float(_loss_b(jnp.asarray(t_b_plus))) - float(val_b)) / 1e-7
        npt.assert_allclose(g_b_rev_np[idx_zero], right_fd_pz0, rtol=1e-5)

    def test_b1_summary_ratios_reverse_ad_zero_slice_no_cotangent_leak(self):
        """B1: Reverse-mode AD on summary ratios with zero-dndz tail leaks zero NaNs & matches control."""
        z_arr = np.array([0.4, 0.7, 1.0, 1.3, 2.0, 3.0], dtype=np.float64)
        grid, struct = _make_analytic_grid_and_structure(
            log10_m_min=9.5, log10_m_max=15.5, nmh=121, z_arr=z_arr
        )
        dndz_with_zeros = jnp.array(
            [900.0, 2000.0, 2900.0, 2500.0, 0.0, 0.0], dtype=jnp.float64
        )
        dndz_pos = jnp.array(
            [900.0, 2000.0, 2900.0, 2500.0, 1000.0, 1000.0], dtype=jnp.float64
        )
        mask_pos = jnp.array([True, True, True, True, False, False])

        base = dict(DESI_ELG_HOD_SPEC.defaults())
        base["log10M0"] = 11.337  # interior of 0.05 dex bin
        free_keys = list(DESI_ELG_HOD_SPEC.free_params)
        theta0 = jnp.array([float(base[k]) for k in free_keys], dtype=jnp.float64)

        def _unpack(theta):
            p = dict(base)
            for i, k in enumerate(free_keys):
                p[k] = theta[i]
            return p

        # 1. Values at zero bins [4:] must remain NaN (mathematically undefined 0/0)
        occ_z = normalize_occupation_to_dndz(
            grid,
            evaluate_hod("DESI-ELG", grid, _unpack(theta0)),
            dndz_per_deg2=dndz_with_zeros,
        )
        summ_z = galaxy_summary(grid, struct, occ_z)
        for arr in (
            summ_z.b_eff,
            summ_z.f_sat,
            summ_z.mean_Mh,
            effective_galaxy_bias(grid, struct, occ_z),
            satellite_fraction(grid, occ_z),
            mean_halo_mass(grid, occ_z),
        ):
            arr_np = np.asarray(arr)
            assert np.all(np.isfinite(arr_np[:4]))
            assert np.all(np.isnan(arr_np[4:]))

        # 2. Reverse-mode AD over sliced and jnp.where-masked summary ratios
        def _objectives(theta, dndz_target):
            occ = normalize_occupation_to_dndz(
                grid,
                evaluate_hod("DESI-ELG", grid, _unpack(theta)),
                dndz_per_deg2=dndz_target,
            )
            summ = galaxy_summary(grid, struct, occ)
            b_ind = effective_galaxy_bias(grid, struct, occ)
            f_ind = satellite_fraction(grid, occ)
            m_ind = mean_halo_mass(grid, occ)
            return jnp.array(
                [
                    jnp.sum(summ.b_eff[:4]),
                    jnp.sum(summ.f_sat[:4]),
                    jnp.sum(jnp.log10(summ.mean_Mh[:4])),
                    jnp.sum(b_ind[:4]),
                    jnp.sum(f_ind[:4]),
                    jnp.sum(jnp.log10(m_ind[:4])),
                    jnp.sum(jnp.where(mask_pos, summ.b_eff, 0.0)),
                ],
                dtype=jnp.float64,
            )

        jac_fn = jax.jit(jax.jacrev(_objectives, argnums=0))
        j_zeros = np.asarray(jac_fn(theta0, dndz_with_zeros))
        j_ctrl = np.asarray(jac_fn(theta0, dndz_pos))
        assert np.all(np.isfinite(j_zeros))
        assert np.all(np.isfinite(j_ctrl))
        npt.assert_allclose(j_zeros, j_ctrl, rtol=1e-12, atol=1e-14)

        # 3. Traced invalid sigmaM = -0.3 under jax.jit must still propagate NaN
        @jax.jit
        def _bad_summary_ratios(sig_val, dndz_target):
            p = dict(base)
            p["sigmaM"] = sig_val
            occ = normalize_occupation_to_dndz(
                grid, evaluate_hod("DESI-ELG", grid, p), dndz_per_deg2=dndz_target
            )
            summ = galaxy_summary(grid, struct, occ)
            return (
                summ.b_eff,
                summ.f_sat,
                summ.mean_Mh,
                effective_galaxy_bias(grid, struct, occ),
                satellite_fraction(grid, occ),
                mean_halo_mass(grid, occ),
            )

        for target in (dndz_pos, dndz_with_zeros):
            outs = _bad_summary_ratios(jnp.float64(-0.3), target)
            for out in outs:
                assert np.all(np.isnan(np.asarray(out)))

    def test_t1_continuum_oracle_cell_sweep_n1_and_n2(self, analytic_grid_struct):
        """T1: Cell-sweep continuum oracle at 0.05 dex (<1% d n_cen/d log10Mc, <2% d n_sat/d log10M0)."""
        grid_std, _ = analytic_grid_struct  # 0.05 dex on [9.5, 15.5]
        grid_fine, _ = _make_analytic_grid_and_structure(
            log10_m_min=9.5, log10_m_max=15.5, nmh=1501
        )  # 0.004 dex continuum oracle (12.5x finer -> >20,000x smaller Simpson error)

        p_def = DESI_ELG_HOD_SPEC.defaults()
        gamma = float(p_def["gamma"])
        sigmaM = float(p_def["sigmaM"])
        Ac = float(p_def["Ac"])
        As = float(p_def["As"])
        log10Mc0 = float(p_def["log10Mc"])
        log10M1 = float(p_def["log10M1"])
        alpha_sat = float(p_def["alpha_sat"])

        # N1 sweep: d(n_cen)/d(log10Mc) across one full 0.05 dex cell [11.80, 11.85]
        def _make_dncen_dlmc_jit(g: CosmologyGrid):
            @jax.jit
            def _grad_fn(lmc_arr):
                def _single(lmc):
                    nc = ncen_mhmq(g.log10Mh, gamma, lmc, sigmaM, Ac)
                    return simpson_integrate(g.hmf_grid[:, 2] * nc, g.w_log10Mh, axis=0)

                return jax.vmap(jax.grad(_single))(lmc_arr)

            return _grad_fn

        lmc_cell = jnp.linspace(11.80, 11.85, 5, dtype=jnp.float64)
        dncen_std = np.asarray(_make_dncen_dlmc_jit(grid_std)(lmc_cell))
        dncen_ref = np.asarray(_make_dncen_dlmc_jit(grid_fine)(lmc_cell))
        npt.assert_allclose(dncen_std, dncen_ref, rtol=1e-2)

        # N1 coarse-grid warning check (0.085 dex > 1.2 * 0.30 / 5.47 = 0.0658 dex)
        grid_coarse, _ = _make_analytic_grid_and_structure(
            log10_m_min=9.5, log10_m_max=15.5, nmh=71
        )
        with pytest.warns(UserWarning, match="under-resolves"):
            evaluate_hod("DESI-ELG", grid_coarse)

        # N2 sweep: strict-conformity DESI-ELG d(n_sat)/d(log10M0) across [11.35, 11.40]
        def _make_dnsat_dlm0_jit(g: CosmologyGrid):
            nc_fixed = ncen_mhmq(g.log10Mh, gamma, log10Mc0, sigmaM, Ac)
            w_hmf_nc = g.hmf_grid[:, 2] * nc_fixed

            @jax.jit
            def _grad_fn(lm0_arr):
                def _single(lm0):
                    mu = nsat_elg(g.log10Mh, As, lm0, log10M1, alpha_sat)
                    return simpson_integrate(w_hmf_nc * mu, g.w_log10Mh, axis=0)

                return jax.vmap(jax.grad(_single))(lm0_arr)

            return _grad_fn

        lm0_cell = jnp.linspace(11.35, 11.40, 5, dtype=jnp.float64)
        dnsat_std = np.asarray(_make_dnsat_dlm0_jit(grid_std)(lm0_cell))
        dnsat_ref = np.asarray(_make_dnsat_dlm0_jit(grid_fine)(lm0_cell))
        npt.assert_allclose(dnsat_std, dnsat_ref, rtol=2e-2)

    @pytest.mark.parametrize("alpha_sat", [0.0, 0.59, 0.81, 1.0, 1.5])
    @pytest.mark.parametrize(
        "offset_case",
        ["below_wide", "below_tiny", "exact_cutoff", "above_tiny"],
    )
    def test_nsat_1st_2nd_3rd_ad_at_and_around_cutoff(
        self, alpha_sat: float, offset_case: str
    ):
        """1st-, 2nd-, and 3rd-order AD of nsat_elg & nsat_zheng05 are finite & NaN-free across cutoff."""
        log10M0 = 11.3716
        log10M1 = 13.1716
        As = 0.41
        offsets = {
            "below_wide": -1.25,
            "below_tiny": -1e-12,
            "exact_cutoff": 0.0,
            "above_tiny": 1e-12,
        }
        lm = log10M0 + offsets[offset_case]
        is_zero_region = offset_case != "above_tiny"

        # --- nsat_elg: (log10Mh, As, log10M0, log10M1, alpha_sat) ---
        t_elg = jnp.array([lm, As, log10M0, log10M1, alpha_sat], dtype=jnp.float64)
        v_elg, g_elg, h_elg, jets_elg = _nsat_elg_vgh_all_jets_jit(t_elg)
        assert np.isfinite(float(v_elg))
        assert np.all(np.isfinite(np.asarray(g_elg)))
        assert np.all(np.isfinite(np.asarray(h_elg)))
        for arr in jets_elg:
            arr_np = np.asarray(arr)
            assert np.all(np.isfinite(arr_np))
            if is_zero_region:
                npt.assert_array_equal(arr_np, 0.0)

        if is_zero_region:
            assert float(v_elg) == 0.0
            npt.assert_array_equal(np.asarray(g_elg), 0.0)
            npt.assert_array_equal(np.asarray(h_elg), 0.0)
        else:
            assert float(v_elg) > 0.0

        # --- nsat_zheng05: (log10Mh, log10M0, log10M1, alpha_sat, ncen, z, mup_M1) ---
        t_z05 = jnp.array(
            [lm, log10M0, log10M1, alpha_sat, 0.65, 1.1, 0.25], dtype=jnp.float64
        )
        v_z05, g_z05, h_z05, jets_z05 = _nsat_z05_vgh_all_jets_jit(t_z05)
        assert np.isfinite(float(v_z05))
        assert np.all(np.isfinite(np.asarray(g_z05)))
        assert np.all(np.isfinite(np.asarray(h_z05)))
        for arr in jets_z05:
            arr_np = np.asarray(arr)
            assert np.all(np.isfinite(arr_np))
            if is_zero_region:
                npt.assert_array_equal(arr_np, 0.0)

    def test_nsat_linear_unit_mass_cutoff_plus_1e_minus_12(self):
        """Also probe M_0 = 1.0, M_h = 1.0 + 1e-12 (exact linear 1e-12 step above M_0)."""
        lm0 = 0.0
        lm = math.log10(1.0 + 1e-12)
        for alpha_sat in (0.0, 0.59, 0.81, 1.0, 1.5):
            t = jnp.array([lm, 0.41, lm0, 1.0, alpha_sat], dtype=jnp.float64)
            v, g, h = _nsat_elg_vgh(t)
            f0, f1, f2, f3 = _nsat_elg_jet3(t, jnp.array([1.0, 0.0, -1.0, 0.0, 0.5]))
            assert np.isfinite(float(v)) and float(v) > 0.0
            assert np.all(np.isfinite(np.asarray(g)))
            assert np.all(np.isfinite(np.asarray(h)))
            assert all(np.isfinite(float(x)) for x in (f0, f1, f2, f3))

    def test_nsat_elg_1st_2nd_3rd_derivative_oracle_at_delta_1e_minus_12(self):
        """Pin Finding 1: exact 1st-, 2nd-, and 3rd-order AD at delta=1e-12, alpha=1.0 (< 1e-13)."""
        # For alpha_sat = 1.0: f(lm, lm0) = As * (10^(lm - lm1) - 10^(lm0 - lm1))
        # Exact derivatives w.r.t. lm:  ln(10)^k * As * 10^(lm - lm1)  (k = 1, 2, 3)
        # Exact derivatives w.r.t. lm0: -ln(10)^k * As * 10^(lm0 - lm1) (k = 1, 2, 3)
        # Exact mixed partial d^2 f / (d lm d lm0) == 0.0
        As = 0.41
        lm0 = 11.3716
        lm1 = 13.1716
        delta = 1e-12
        lm = lm0 + delta
        t = jnp.array([lm, As, lm0, lm1, 1.0], dtype=jnp.float64)

        val, grad, hess = _nsat_elg_vgh(t)
        grad_np = np.asarray(grad)
        hess_np = np.asarray(hess)

        # Analytic references
        c_m = As * (10.0 ** (lm - lm1))
        c_m0 = As * (10.0 ** (lm0 - lm1))

        # 1st derivatives
        npt.assert_allclose(grad_np[0], _LN10 * c_m, rtol=1e-13)
        npt.assert_allclose(grad_np[2], -_LN10 * c_m0, rtol=1e-13)

        # 2nd derivatives (diagonal and exact zero mixed partial)
        npt.assert_allclose(hess_np[0, 0], (_LN10**2) * c_m, rtol=1e-13)
        npt.assert_allclose(hess_np[2, 2], -(_LN10**2) * c_m0, rtol=1e-13)
        assert abs(hess_np[0, 2]) < 1e-13 * (_LN10**2) * c_m

        # 3rd derivatives via directional 3-jets
        _, f1_m, f2_m, f3_m = _nsat_elg_jet3(t, jnp.array([1.0, 0.0, 0.0, 0.0, 0.0]))
        _, f1_0, f2_0, f3_0 = _nsat_elg_jet3(t, jnp.array([0.0, 0.0, 1.0, 0.0, 0.0]))
        npt.assert_allclose(float(f1_m), _LN10 * c_m, rtol=1e-13)
        npt.assert_allclose(float(f2_m), (_LN10**2) * c_m, rtol=1e-13)
        npt.assert_allclose(float(f3_m), (_LN10**3) * c_m, rtol=1e-13)
        npt.assert_allclose(float(f1_0), -_LN10 * c_m0, rtol=1e-13)
        npt.assert_allclose(float(f2_0), -(_LN10**2) * c_m0, rtol=1e-13)
        npt.assert_allclose(float(f3_0), -(_LN10**3) * c_m0, rtol=1e-13)
        assert np.isfinite(float(val)) and float(val) > 0.0

    @pytest.mark.parametrize("lm", [12.5, 14.0])
    def test_nsat_elg_alpha_zero_exact_derivatives_and_z05_1e308_ratio(
        self, lm: float
    ):
        """Pin Round 2 fixes: exact alpha_sat==0 derivatives in nsat_elg & ncen_zheng05(1e308,0,1e308)."""
        As = 0.41
        lm0 = 11.3716
        lm1 = 13.1716
        t = jnp.array([lm, As, lm0, lm1, 0.0], dtype=jnp.float64)

        val, grad, hess = _nsat_elg_vgh(t)
        grad_np = np.asarray(grad)
        hess_np = np.asarray(hess)

        # Direct physical ratio R = (M - M0) / M1
        m = 10.0**lm
        m0 = 10.0**lm0
        m1 = 10.0**lm1
        ln_r = math.log((m - m0) / m1)

        # Value == As, d/dalpha == As * ln(R), d^2/dalpha^2 == As * ln(R)^2,
        # mixed d^2/(dlm dalpha) == As * ln(10) / (1 - M0/M)
        npt.assert_allclose(float(val), As, rtol=1e-15)
        npt.assert_allclose(grad_np[4], As * ln_r, rtol=1e-13)
        npt.assert_allclose(hess_np[4, 4], As * (ln_r**2), rtol=1e-13)
        expected_mixed = As * _LN10 / (1.0 - m0 / m)
        npt.assert_allclose(hess_np[0, 4], expected_mixed, rtol=1e-13)
        npt.assert_allclose(hess_np[4, 0], expected_mixed, rtol=1e-13)

        # Also verify 3rd derivative w.r.t. alpha_sat == As * ln(R)^3
        _, f1_a, f2_a, f3_a = _nsat_elg_jet3(t, jnp.array([0.0, 0.0, 0.0, 0.0, 1.0]))
        npt.assert_allclose(float(f1_a), As * ln_r, rtol=1e-13)
        npt.assert_allclose(float(f2_a), As * (ln_r**2), rtol=1e-13)
        npt.assert_allclose(float(f3_a), As * (ln_r**3), rtol=1e-13)

        # ncen_zheng05(1e308, 0.0, 1e308): ratio diff/sig == 1.0 (unsaturated!)
        # => exact 0.5 * erfc(-ln(10)) with finite gradient
        z05_val, z05_grad = _ncen_z05_3arg_vg_jit(
            jnp.array([1e308, 0.0, 1e308], dtype=jnp.float64)
        )
        npt.assert_allclose(float(z05_val), 0.5 * float(scipy_erfc(-_LN10)), rtol=1e-14)
        assert np.all(np.isfinite(np.asarray(z05_grad)))

    @pytest.mark.parametrize("lm_extreme", [-100.0, 0.0, 100.0, 1000.0])
    def test_extreme_log10Mh_tails_1st_2nd_3rd_ad_finite(self, lm_extreme: float):
        """1st-3rd order AD finite and NaN-free at extreme log10Mh in {-100, 0, 100, 1000}."""
        # GHOD
        t_ghod = jnp.array([lm_extreme, 12.06, 0.11, 0.08], dtype=jnp.float64)
        v, g, h = _ncen_ghod_vgh(t_ghod)
        jet = _ncen_ghod_jet3(t_ghod, jnp.ones(4, dtype=jnp.float64))
        assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(g)))
        assert np.all(np.isfinite(np.asarray(h)))
        assert all(np.isfinite(float(x)) for x in jet)

        # mHMQ across negative, zero, and positive gamma
        for gamma in (-5.47, 0.0, 5.47, 15.0):
            t_mhmq = jnp.array(
                [lm_extreme, gamma, 11.81, 0.30, 0.051], dtype=jnp.float64
            )
            v, g, h = _ncen_mhmq_vgh(t_mhmq)
            jet = _ncen_mhmq_jet3(t_mhmq, jnp.ones(5, dtype=jnp.float64))
            assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(g)))
            assert np.all(np.isfinite(np.asarray(h)))
            assert all(np.isfinite(float(x)) for x in jet)

        # Zheng05 central
        t_z05 = jnp.array([lm_extreme, 11.47, 0.40, 1.1, 0.25], dtype=jnp.float64)
        v, g, h = _ncen_z05_vgh(t_z05)
        jet = _ncen_z05_jet3(t_z05, jnp.ones(5, dtype=jnp.float64))
        assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(g)))
        assert np.all(np.isfinite(np.asarray(h)))
        assert all(np.isfinite(float(x)) for x in jet)

        # nsat_elg: all representable non-negative (lm_extreme, alpha) pairs
        # (for lm=1000 and alpha>0, true 10^(alpha*(1000-13)) > 10^308 genuinely overflows float64)
        alphas = (0.0,) if lm_extreme >= 1000.0 else (0.0, 0.59, 0.81, 1.0, 1.5)
        for alpha in alphas:
            t_sat = jnp.array([lm_extreme, 0.41, 11.37, 13.17, alpha], dtype=jnp.float64)
            v, g, h = _nsat_elg_vgh(t_sat)
            jet = _nsat_elg_jet3(t_sat, jnp.ones(5, dtype=jnp.float64))
            assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(g)))
            assert np.all(np.isfinite(np.asarray(h)))
            assert all(np.isfinite(float(x)) for x in jet)

    @pytest.mark.parametrize("sign", [-1.0, 1.0])
    def test_huge_u_1e100_1st_2nd_3rd_ad_finite(self, sign: float):
        """At |u| = 1e100, 1st-, 2nd-, and 3rd-order AD must stay finite with zero 0*inf NaNs."""
        u_huge = sign * 1e100

        # GHOD at |u| = 1e100
        sig_g, lmc_g = 0.30, 11.81
        t_ghod = jnp.array([lmc_g + u_huge * sig_g, lmc_g, sig_g, 0.08], dtype=jnp.float64)
        v, g, h = _ncen_ghod_vgh(t_ghod)
        jet = _ncen_ghod_jet3(t_ghod, jnp.ones(4, dtype=jnp.float64))
        assert float(v) == 0.0
        assert np.all(np.isfinite(np.asarray(g))) and np.all(np.isfinite(np.asarray(h)))
        assert all(np.isfinite(float(x)) for x in jet)

        # mHMQ at |u| = 1e100 (for nonzero and zero gamma)
        for gamma in (-5.47, 0.0, 5.47):
            t_mhmq = jnp.array(
                [lmc_g + u_huge * sig_g, gamma, lmc_g, sig_g, 0.051], dtype=jnp.float64
            )
            v, g, h = _ncen_mhmq_vgh(t_mhmq)
            jet = _ncen_mhmq_jet3(t_mhmq, jnp.ones(5, dtype=jnp.float64))
            assert float(v) == 0.0
            assert np.all(np.isfinite(np.asarray(g))) and np.all(np.isfinite(np.asarray(h)))
            assert all(np.isfinite(float(x)) for x in jet)

        # Zheng05 at |arg| = 1e100
        sig_z, lmm_z = 0.40, 11.47
        lm_z = lmm_z + u_huge * sig_z / _LN10
        t_z05 = jnp.array([lm_z, lmm_z, sig_z, 1.0, 0.2], dtype=jnp.float64)
        v, g, h = _ncen_z05_vgh(t_z05)
        jet = _ncen_z05_jet3(t_z05, jnp.ones(5, dtype=jnp.float64))
        expected = 1.0 if sign > 0 else 0.0
        assert float(v) == expected
        assert np.all(np.isfinite(np.asarray(g))) and np.all(np.isfinite(np.asarray(h)))
        assert all(np.isfinite(float(x)) for x in jet)

        # nsat_elg at huge positive/negative delta = +/-1e100 with alpha = 0.0
        t_sat = jnp.array(
            [11.37 + u_huge, 0.41, 11.37, 13.17, 0.0], dtype=jnp.float64
        )
        v, g, h = _nsat_elg_vgh(t_sat)
        jet = _nsat_elg_jet3(t_sat, jnp.ones(5, dtype=jnp.float64))
        assert float(v) == (0.41 if sign > 0 else 0.0)
        assert np.all(np.isfinite(np.asarray(g))) and np.all(np.isfinite(np.asarray(h)))
        assert all(np.isfinite(float(x)) for x in jet)

    def test_extreme_regime_ad_findings_2_and_3(self):
        """Pin Findings 2 & 3: lm=1e308, sigma=1e-200, nsat(1e308, alpha=0), and As=0 AD/Hessian."""
        # --- Finding 2a: ncen_mhmq(1e308, gamma=0.0) has no 0*inf NaN in value or 1st-3rd AD ---
        t_mhmq = jnp.array([1e308, 0.0, 11.81, 0.30, 0.051], dtype=jnp.float64)
        v, g, h = _ncen_mhmq_vgh(t_mhmq)
        jet = _ncen_mhmq_jet3(t_mhmq, jnp.ones(5, dtype=jnp.float64))
        assert float(v) == 0.0
        npt.assert_array_equal(np.asarray(g), 0.0)
        npt.assert_array_equal(np.asarray(h), 0.0)
        assert all(float(x) == 0.0 for x in jet)

        # --- Finding 2b: ncen_ghod and ncen_zheng05 at lm=1e308 and tiny sigma=1e-200 ---
        for t_ghod in (
            jnp.array([1e308, 11.81, 0.30, 0.08], dtype=jnp.float64),
            jnp.array([12.50, 11.81, 1e-200, 0.08], dtype=jnp.float64),
        ):
            v, g, h = _ncen_ghod_vgh(t_ghod)
            jet = _ncen_ghod_jet3(t_ghod, jnp.ones(4, dtype=jnp.float64))
            assert float(v) == 0.0
            npt.assert_array_equal(np.asarray(g), 0.0)
            npt.assert_array_equal(np.asarray(h), 0.0)
            assert all(float(x) == 0.0 for x in jet)

        for t_z05, exp_val in (
            (jnp.array([1e308, 11.47, 0.40, 1.0, 0.2], dtype=jnp.float64), 1.0),
            (jnp.array([-1e308, 11.47, 0.40, 1.0, 0.2], dtype=jnp.float64), 0.0),
            (jnp.array([12.50, 11.47, 1e-200, 1.0, 0.2], dtype=jnp.float64), 1.0),
            (jnp.array([10.50, 11.47, 1e-200, 1.0, 0.2], dtype=jnp.float64), 0.0),
        ):
            v, g, h = _ncen_z05_vgh(t_z05)
            jet = _ncen_z05_jet3(t_z05, jnp.ones(5, dtype=jnp.float64))
            assert float(v) == exp_val
            npt.assert_array_equal(np.asarray(g), 0.0)
            npt.assert_array_equal(np.asarray(h), 0.0)
            assert float(jet[0]) == exp_val and all(float(x) == 0.0 for x in jet[1:])

        # --- Finding 3a: nsat_elg(1e308, As, ..., alpha=0.0) == As with finite 1st-3rd AD ---
        t_sat_huge = jnp.array([1e308, 0.41, 11.37, 13.17, 0.0], dtype=jnp.float64)
        v, g, h = _nsat_elg_vgh(t_sat_huge)
        jet = _nsat_elg_jet3(t_sat_huge, jnp.ones(5, dtype=jnp.float64))
        assert float(v) == pytest.approx(0.41, rel=1e-15)
        assert np.all(np.isfinite(np.asarray(g)))
        assert np.all(np.isfinite(np.asarray(h)))
        assert all(np.isfinite(float(x)) for x in jet)
        npt.assert_allclose(float(g[1]), 1.0, rtol=1e-15)

        # --- Finding 3b: jvp & grad at As = 0.0, lm = 320.5 (extreme power_term near 10^307) ---
        tan = jnp.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
        for lm_ext in (320.5, 400.0):
            t_as0_ext = jnp.array([lm_ext, 0.0, 11.37, 13.17, 1.0], dtype=jnp.float64)
            v_jvp, dv_jvp, v_g, g_rev = _nsat_elg_jvp_and_vg_jit(t_as0_ext, tan)
            assert float(v_jvp) == 0.0 and float(v_g) == 0.0
            assert np.isfinite(float(dv_jvp))
            assert np.all(np.isfinite(np.asarray(g_rev)))

        # --- Finding 3c: Mixed Hessian at As = 0.0 normal scale is exact & NONZERO ---
        lm_n, lm0_n, lm1_n, alpha_n = 13.5, 11.4, 13.2, 0.81
        t_as0_norm = jnp.array([lm_n, 0.0, lm0_n, lm1_n, alpha_n], dtype=jnp.float64)
        v_n, g_n, h_n = _nsat_elg_vgh(t_as0_norm)
        assert float(v_n) == 0.0

        # Exact P = ((10^lm - 10^lm0)/10^lm1)^alpha and its gradient dP/d(theta_j)
        # Mixed partial d^2(As * P)/(dAs dtheta_j) == dP/dtheta_j!
        p_val, dp_dtheta = _nsat_elg_unit_as_vg_jit(t_as0_norm)
        npt.assert_allclose(float(g_n[1]), float(p_val), rtol=1e-14)
        h_as_row = np.asarray(h_n)[1, :]
        dp_np = np.asarray(dp_dtheta)
        # Check every non-As parameter (lm, lm0, lm1, alpha) matches dP/dtheta_j to < 1e-13
        for idx in (0, 2, 3, 4):
            assert abs(dp_np[idx]) > 1e-3
            npt.assert_allclose(h_as_row[idx], dp_np[idx], rtol=1e-13)
        assert float(h_as_row[1]) == 0.0

    def test_nan_propagation_every_argument_never_swallowed(self, analytic_grid_struct):
        """Passing NaN in ANY argument of any HOD kernel MUST return NaN (no silent masking)."""
        # Use Python float("nan") so all scalar args share one uniform weak_float64 JIT signature
        nan = float("nan")

        # 1. evolving_log_mass_jax (including z=0 where 0*NaN must stay NaN)
        for base in ([11.5, 0.3, 1.0], [11.5, 0.3, 0.0]):
            for i in range(3):
                args = list(base)
                args[i] = nan
                assert np.isnan(float(_evolving_log_mass_jit(*args)))

        # 2. ncen_ghod (both nominal and extreme tail |u| = 1e100)
        for base in ([12.0, 11.8, 0.3, 0.08], [1e100, 11.8, 0.3, 0.08]):
            for i in range(4):
                args = list(base)
                args[i] = nan
                assert np.isnan(float(_ncen_ghod_jit(*args))), f"ncen_ghod arg {i} swallowed NaN"

        # 3. ncen_mhmq (nominal, exact u=0 where gamma*0 must still propagate NaN, and |u|=1e100)
        for base in (
            [12.0, 5.47, 11.8, 0.3, 0.051],
            [11.8, 5.47, 11.8, 0.3, 0.051],
            [1e100, 5.47, 11.8, 0.3, 0.051],
        ):
            for i in range(5):
                args = list(base)
                args[i] = nan
                assert np.isnan(float(_ncen_mhmq_jit(*args))), f"ncen_mhmq arg {i} swallowed NaN"

        # 4. nsat_elg (above cutoff, exact cutoff M==M0, and below cutoff M<M0)
        for base in (
            [12.5, 0.41, 11.4, 13.2, 0.81],
            [11.4, 0.41, 11.4, 13.2, 0.0],
            [10.0, 0.41, 11.4, 13.2, 0.59],
        ):
            for i in range(5):
                args = list(base)
                args[i] = nan
                assert np.isnan(float(_nsat_elg_jit(*args))), f"nsat_elg arg {i} swallowed NaN"

        # 5. ncen_zheng05 (both nominal and extreme tail, with z and mup_Mmin)
        for base in (
            [12.0, 11.47, 0.40, 1.0, 0.25],
            [-1e100, 11.47, 0.40, 0.0, 0.25],
        ):
            for i in range(5):
                args = list(base)
                args[i] = nan
                val = _ncen_z05_jit(args[0], args[1], args[2], args[3], args[4])
                assert np.isnan(float(val)), f"ncen_zheng05 arg {i} swallowed NaN"

        # 6. nsat_zheng05 (above, at, and below cutoff across all 7 arguments)
        for base in (
            [12.5, 11.5, 12.8, 1.0, 0.8, 1.0, 0.2],
            [10.5, 11.5, 12.8, 0.81, 0.8, 1.0, 0.2],
        ):
            for i in range(7):
                args = list(base)
                args[i] = nan
                val = _nsat_z05_jit(
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    args[6],
                )
                assert np.isnan(float(val)), f"nsat_zheng05 arg {i} swallowed NaN"

        # 7. Under jax.jit, target_dndz == 0.0 with NaN dndz_init (e.g. traced invalid
        #    sigmaM = -0.3) MUST propagate NaN in both normalize_occupation_to_dndz and
        #    rescale_hod_to_dndz (never silently swallow NaN to 0.0).
        grid, _ = analytic_grid_struct
        p_base = dict(DESI_ELG_HOD_SPEC.defaults())

        @jax.jit
        def _norm_and_rescale_bad_init(sig_val, target_val):
            p = dict(p_base)
            p["sigmaM"] = sig_val
            occ_bad = evaluate_hod("DESI-ELG", grid, p, strict_conformity=True)
            occ_norm = normalize_occupation_to_dndz(
                grid, occ_bad, dndz_per_deg2=target_val
            )
            p_resc_c, fac_c = rescale_hod_to_dndz(
                grid,
                DESI_ELG_HOD,
                p,
                dndz_per_deg2=target_val,
                z_index=0,
                strict_conformity=True,
            )
            p_resc_nc, fac_nc = rescale_hod_to_dndz(
                grid,
                DESI_ELG_HOD,
                p,
                dndz_per_deg2=target_val,
                z_index=0,
                strict_conformity=False,
            )
            return occ_norm.ncen, occ_norm.nsat, fac_c, p_resc_c["Ac"], fac_nc, p_resc_nc["As"]

        nc_n, ns_n, fac_c, ac_c, fac_nc, as_nc = _norm_and_rescale_bad_init(
            jnp.float64(-0.3), jnp.zeros(grid.Nz, dtype=jnp.float64)
        )
        assert np.all(np.isnan(np.asarray(nc_n))), "normalize_occupation_to_dndz swallowed NaN in ncen"
        assert np.all(np.isnan(np.asarray(ns_n))), "normalize_occupation_to_dndz swallowed NaN in nsat"
        assert np.isnan(float(fac_c)) and np.isnan(float(ac_c)), "rescale_hod_to_dndz (conf) swallowed NaN"
        assert np.isnan(float(fac_nc)) and np.isnan(float(as_nc)), "rescale_hod_to_dndz (noconf) swallowed NaN"
