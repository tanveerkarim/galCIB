"""Physics and numerical verification tests for Milestone 2 (``galCIB.halo``).

Covers first-principles physical invariants, analytic limits, symmetries,
strict ``h``-invariance, legacy NumPy ``SatProfile`` and Colossus parity,
automatic differentiation (``jax.grad`` and ``jax.hessian`` vs. central
finite differences), Phase-2 cosmology differentiation readiness, and boundary
NaN/Inf stress tests for:
- ``galCIB.halo.structure``: ``tophat_window``, ``lagrangian_radius``,
  ``r_delta``, ``sigma_R``, ``peak_height_nu``, ``diemer_kravtsov_concentration``,
  ``tinker10_bias``, ``HaloStructure``, ``compute_halo_structure``
- ``galCIB.halo.profiles``: ``u_nfw``, ``u_exp``, ``u_mixed``, ``nfw_profile``,
  ``exp_profile``, ``mixed_profile``, ``evaluate_profile``
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from colossus.cosmology import cosmology as cc
from colossus.halo import concentration as colossus_conc
from colossus.halo import mass_so as colossus_mass_so
from colossus.halo import profile_nfw as colossus_profile_nfw
from colossus.lss import bias as colossus_bias
from colossus.lss import peaks as colossus_peaks
from colossus.utils import constants as colossus_constants
from scipy.integrate import quad as scipy_quad

from galCIB.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import (
    compute_halo_structure,
    diemer_kravtsov_concentration,
    evaluate_profile,
    lagrangian_radius,
    peak_height_nu,
    r_delta,
    sigma_R,
    tinker10_bias,
    tophat_window,
    u_exp,
    u_mixed,
    u_nfw,
)
from galCIB.halo.profiles import _nfw_mass_norm
from galCIB.numerics import enable_x64, simpson_weights
from galCIB.satprofile.default_models import (
    _compute_exp as legacy_compute_exp,
    compute_nfw_exp_mixed as legacy_compute_mixed,
    compute_unfw as legacy_compute_unfw,
)
from galCIB.satprofile.profile import SatProfile
from galCIB.satprofile.utils import (
    _compute_mass_to_radius as legacy_lagrangian_radius,
    _nu_delta as legacy_nu_delta,
    _sigma as legacy_sigma,
)

enable_x64()

# Fiducial DESI ELG mixed-profile parameters (Rocher+2023)
_ELG_MIXED_PARAMS = {
    "f_exp": 0.31701458,
    "tau_exp": 5.21965594,
    "lambda_NFW": 0.08534324,
}
_ELG_MIXED_THETA = [
    _ELG_MIXED_PARAMS["f_exp"],
    _ELG_MIXED_PARAMS["tau_exp"],
    _ELG_MIXED_PARAMS["lambda_NFW"],
]


# -----------------------------------------------------------------------------
# Module-level JIT-compiled kernels & single-pass AD helpers (compiled once)
# -----------------------------------------------------------------------------
_u_nfw_jit = functools.partial(
    jax.jit, static_argnames=("truncation_convention",)
)(u_nfw)
_u_exp_jit = functools.partial(
    jax.jit, static_argnames=("exp_convention",)
)(u_exp)
_evaluate_profile_jit = functools.partial(
    jax.jit, static_argnames=("name",)
)(evaluate_profile)


@functools.partial(
    jax.jit, static_argnames=("truncation_convention", "exp_convention")
)
def _u_mixed_jit(
    k,
    c,
    r_s,
    f_exp,
    tau_exp,
    lambda_NFW,
    *,
    truncation_convention: str = "fixed_rvir",
    exp_convention: str = "rocher1d",
):
    return u_mixed(
        k,
        c,
        r_s,
        f_exp=f_exp,
        tau_exp=tau_exp,
        lambda_NFW=lambda_NFW,
        truncation_convention=truncation_convention,
        exp_convention=exp_convention,
    )


@functools.partial(jax.jit, static_argnames=("truncation_convention",))
def _u_nfw_val_and_grad_all_jit(
    k_v, c_v, rs_v, lam_v, *, truncation_convention: str = "fixed_rvir"
):
    return jax.value_and_grad(
        lambda k, c, rs, lam: u_nfw(
            k, c, rs, lam, truncation_convention=truncation_convention
        ),
        argnums=(0, 1, 2, 3),
    )(k_v, c_v, rs_v, lam_v)


@functools.partial(jax.jit, static_argnames=("exp_convention",))
def _u_exp_val_and_grad_all_jit(
    k_v, rs_v, tau_v, *, exp_convention: str = "rocher1d"
):
    return jax.value_and_grad(
        lambda k, rs, tau: u_exp(k, rs, tau, exp_convention=exp_convention),
        argnums=(0, 1, 2),
    )(k_v, rs_v, tau_v)


@functools.partial(
    jax.jit, static_argnames=("truncation_convention", "exp_convention")
)
def _u_mixed_params_rev_fwd_jit(
    k_v,
    c_v,
    rs_v,
    f_v,
    tau_v,
    lam_v,
    *,
    truncation_convention: str = "fixed_rvir",
    exp_convention: str = "rocher1d",
):
    def fn(theta):
        return u_mixed(
            k_v,
            c_v,
            rs_v,
            f_exp=theta[0],
            tau_exp=theta[1],
            lambda_NFW=theta[2],
            truncation_convention=truncation_convention,
            exp_convention=exp_convention,
        )

    theta = jnp.array([f_v, tau_v, lam_v], dtype=jnp.float64)
    val, g_rev = jax.value_and_grad(fn)(theta)
    # Forward-mode Jacobian via jacfwd (explicitly runs jax.jvp along all 3 unit basis vectors)
    g_fwd = jax.jacfwd(fn)(theta)
    return val, g_rev, g_fwd


@jax.jit
def _nfw_mass_norm_val_grad_jit(c):
    return jax.value_and_grad(_nfw_mass_norm)(c)


_compute_halo_structure_jit = functools.partial(
    jax.jit,
    static_argnames=(
        "delta_h",
        "delta_wrt",
        "use_mean_concentration",
        "halo_convention",
    ),
)(compute_halo_structure)
_sigma_R_jit = jax.jit(sigma_R)
_peak_height_nu_jit = functools.partial(jax.jit, static_argnames=("delta_c",))(
    peak_height_nu
)
_diemer_kravtsov_jit = functools.partial(
    jax.jit, static_argnames=("delta_h", "use_mean", "nu_def")
)(diemer_kravtsov_concentration)
_tinker10_bias_jit = functools.partial(
    jax.jit, static_argnames=("delta_h", "delta_wrt", "delta_c")
)(tinker10_bias)


def _make_val_grad_hess_jit(fn):
    """Single-pass JIT returning (val, grad, hess) via jacfwd(value_and_grad)."""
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


@jax.jit
def _tophat_jet3_jit(x):
    one = jnp.float64(1.0)
    vg = jax.value_and_grad(tophat_window)

    def g2(t):
        (v0, v1), (_, v2) = jax.jvp(vg, (t,), (one,))
        return v0, v1, v2

    (v0, v1, v2), (_, _, v3) = jax.jvp(g2, (x,), (one,))
    return v0, v1, v2, v3


@jax.jit
def _u_nfw_k_jet3_jit(k_v, c_v, rs_v, lam_v):
    one = jnp.float64(1.0)

    def vg(t):
        return jax.value_and_grad(
            lambda kv: u_nfw(kv, c_v, rs_v, lambda_NFW=lam_v)
        )(t)

    def g2(t):
        (v0, v1), (_, v2) = jax.jvp(vg, (t,), (one,))
        return v0, v1, v2

    (v0, v1, v2), (_, _, v3) = jax.jvp(g2, (k_v,), (one,))
    return v0, v1, v2, v3


def _u_nfw_vec(theta):
    return u_nfw(theta[0], theta[1], theta[2], lambda_NFW=theta[3])


_u_nfw_vec_val_grad_hess_jit = _make_val_grad_hess_jit(_u_nfw_vec)


@functools.partial(jax.jit, static_argnames=("exp_convention",))
def _u_exp_k_jet3_jit(k_v, rs_v, tau_v, *, exp_convention: str = "rocher1d"):
    one = jnp.float64(1.0)

    def vg(t):
        return jax.value_and_grad(
            lambda kv: u_exp(kv, rs_v, tau_exp=tau_v, exp_convention=exp_convention)
        )(t)

    def g2(t):
        (v0, v1), (_, v2) = jax.jvp(vg, (t,), (one,))
        return v0, v1, v2

    (v0, v1, v2), (_, _, v3) = jax.jvp(g2, (k_v,), (one,))
    return v0, v1, v2, v3


def _u_exp_vec(theta):
    return u_exp(theta[0], theta[1], tau_exp=theta[2])


_u_exp_vec_val_grad_hess_jit = _make_val_grad_hess_jit(_u_exp_vec)


@jax.jit
def _u_mixed_k_jet3_and_df_jit(k_v, c_v, rs_v, f_v, tau_v, lam_v):
    one = jnp.float64(1.0)

    def vg_kf(t):
        val, (gk, gf) = jax.value_and_grad(
            lambda kv, fv: u_mixed(
                kv, c_v, rs_v, f_exp=fv, tau_exp=tau_v, lambda_NFW=lam_v
            ),
            argnums=(0, 1),
        )(t, f_v)
        return val, gk, gf

    def g2(t):
        (v0, gk, gf), (_, g2k, _) = jax.jvp(vg_kf, (t,), (one,))
        return v0, gk, gf, g2k

    (v0, gk, gf, g2k), (_, _, _, g3k) = jax.jvp(g2, (k_v,), (one,))
    return v0, gk, gf, g2k, g3k


def _u_mixed_vec(theta):
    return u_mixed(
        theta[0],
        theta[1],
        theta[2],
        f_exp=theta[3],
        tau_exp=theta[4],
        lambda_NFW=theta[5],
    )


_u_mixed_vec_val_grad_hess_jit = _make_val_grad_hess_jit(_u_mixed_vec)


def _tinker10_crit_200_vec(theta):
    return tinker10_bias(theta[0], delta_h=200.0, delta_wrt="crit", Om_z=theta[1])


_tinker10_crit_200_val_grad_hess_jit = _make_val_grad_hess_jit(_tinker10_crit_200_vec)


@functools.partial(jax.jit, static_argnums=(1,))
def _tinker10_mean_jet2_jit(nu, delta_h: float):
    vg = jax.value_and_grad(
        lambda x: tinker10_bias(x, delta_h=delta_h, delta_wrt="mean")
    )
    (v0, v1), (_, v2) = jax.jvp(vg, (nu,), (jnp.float64(1.0),))
    return v0, v1, v2


def _central_fd_scalar(fn, x: float, eps: float) -> float:
    """Central finite-difference 1st derivative of a scalar function."""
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


def _central_fd_hessian_from_grad(grad_fn, v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference Hessian via 1st-order central FD of ``grad_fn``.

    Avoids ``O(eps_mach / eps^2)`` roundoff of 2nd-order value differences
    while validating full second-order AD consistency (given ``grad_fn`` is
    independently verified against value-based central FD).
    """
    n = v.size
    hess = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        step = eps * max(abs(float(v[i])), 1.0)
        vp = v.copy()
        vm = v.copy()
        vp[i] += step
        vm[i] -= step
        gp = np.asarray(grad_fn(vp), dtype=np.float64)
        gm = np.asarray(grad_fn(vm), dtype=np.float64)
        hess[:, i] = (gp - gm) / (2.0 * step)
    return 0.5 * (hess + hess.T)


@pytest.fixture(scope="module")
def astro_planck18_bundle():
    """Module-cached Astropy Planck18 Cosmology, CosmologyGrid, and SatProfile."""
    z = np.linspace(0.3, 1.8, 7)
    k = np.geomspace(1e-4, 30.0, 61)
    mh = np.geomspace(1e10, 1e15, 13)
    cosmo = Cosmology(z, k, mh, use_little_h=False)
    grid = cosmo.to_jax_grid()
    sat_nfw = SatProfile(cosmo, profile_type="nfw", delta_h=200)
    sat_mixed = SatProfile(
        cosmo, theta=_ELG_MIXED_THETA, profile_type="mixed", delta_h=200
    )
    return cosmo, grid, sat_nfw, sat_mixed


@pytest.fixture(scope="module")
def colossus_planck18_bundle():
    """Module-cached Colossus 'planck18' Cosmology, CosmologyGrid, and SatProfile."""
    z = np.linspace(0.3, 1.8, 7)
    k = np.geomspace(1e-4, 30.0, 61)
    mh = np.geomspace(1e10, 1e15, 13)
    cosmo = Cosmology(z, k, mh, colossus_cosmo_name="planck18", use_little_h=False)
    grid = cosmo.to_jax_grid()
    sat_nfw = SatProfile(cosmo, profile_type="nfw", delta_h=200)
    sat_mixed = SatProfile(
        cosmo, theta=_ELG_MIXED_THETA, profile_type="mixed", delta_h=200
    )
    return cosmo, grid, sat_nfw, sat_mixed


@pytest.fixture(scope="module")
def colossus_oracle_bundle():
    """Module-cached Astropy Planck18 grid spanning z in [1e-4, 2.0] and M in [1e10, 1e15]."""
    z = np.array([1e-4, 0.01, 0.5, 1.0, 2.0])
    k = np.geomspace(1e-4, 50.0, 161)
    mh = np.geomspace(1e10, 1e15, 11)
    cosmo = Cosmology(z, k, mh, use_little_h=False)
    grid = cosmo.to_jax_grid()
    return cosmo, grid


def _make_synthetic_grid(
    nk: int = 17, nmh: int = 5, nz: int = 4, use_little_h: bool = False
) -> CosmologyGrid:
    """Fast, physically smooth synthetic CosmologyGrid for AD & Phase-2 tests."""
    h = 0.6766
    h0 = 100.0 * h
    om0 = 0.30966
    ode0 = 1.0 - om0
    z = np.linspace(0.4, 1.4, nz)
    k_phys = np.geomspace(1e-3, 15.0, nk)
    mh_phys = np.geomspace(1e11, 1e14, nmh)

    hz = h0 * np.sqrt(om0 * (1.0 + z) ** 3 + ode0)
    chi_phys = (299792.458 / h0) * z / np.sqrt(om0 * (1.0 + 0.5 * z) ** 3 + ode0)
    # Smooth CDM-like turnover spectrum P(k, z) ~ k / (1 + (k/k_eq)^2)^1.4
    k_eq = 0.02
    t_k = (1.0 + (k_phys / k_eq) ** 2) ** (-1.35)
    pk_phys = 4.0e4 * (k_phys[:, None] / k_eq) * t_k[:, None] * (1.0 + z[None, :]) ** (-1.5)
    # Exact analytic d ln P / d ln k = 1 - 2.7 * (k/k_eq)^2 / (1 + (k/k_eq)^2)
    dlnpk = 1.0 - 2.7 * ((k_phys / k_eq) ** 2) / (1.0 + (k_phys / k_eq) ** 2)
    hmf_phys = (
        1e-3
        * (mh_phys[:, None] / 1e12) ** (-1.9)
        * np.exp(-(mh_phys[:, None] / 1e14))
        * np.ones_like(z)[None, :]
    )
    ob_z = np.full_like(z, 0.049)
    om_z = om0 * (1.0 + z) ** 3 / (om0 * (1.0 + z) ** 3 + ode0)
    rho_crit = 2.77536627e11 * (hz / 100.0) ** 2
    mean_density0 = om0 * 2.77536627e11 * h**2

    if use_little_h:
        k_use = k_phys / h
        mh_use = mh_phys * h
        chi_use = chi_phys * h
        pk_use = pk_phys * (h**3)
        hmf_use = hmf_phys / (h**3)
    else:
        k_use = k_phys
        mh_use = mh_phys
        chi_use = chi_phys
        pk_use = pk_phys
        hmf_use = hmf_phys

    return CosmologyGrid.from_arrays(
        z=z,
        k=k_use,
        Mh=mh_use,
        chi=chi_use,
        Hz=hz,
        H0=h0,
        Om0=om0,
        Ode0=ode0,
        Ob_z=ob_z,
        Om_z=om_z,
        rho_crit=rho_crit,
        mean_density0=mean_density0,
        pk_grid=pk_use,
        dlnpk_dlnk=dlnpk,
        hmf_grid=hmf_use,
        w_log10Mh=simpson_weights(np.log10(mh_use)),
        w_z=simpson_weights(z),
        w_lnk=simpson_weights(np.log(k_use)),
        use_little_h=use_little_h,
    )


# =============================================================================
# 1. Exact numerical parity against legacy NumPy SatProfile & Colossus
# =============================================================================


class TestLegacyAndColossusParity:
    """Head-to-head parity vs legacy SatProfile (Astropy & Colossus) and Colossus bias."""

    @pytest.mark.parametrize(
        "fixture_name", ["astro_planck18_bundle", "colossus_planck18_bundle"]
    )
    def test_structure_and_profile_parity_with_legacy_satprofile(
        self, request, fixture_name: str
    ):
        cosmo, grid, sat_nfw, sat_mixed = request.getfixturevalue(fixture_name)
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            struct = compute_halo_structure(
                grid,
                delta_h=200.0,
                delta_wrt="mean",
                use_mean_concentration=False,
                halo_convention="legacy_dopplercib",
            )
        assert struct.halo_convention == "legacy_dopplercib"

        # Lagrangian radius
        r_lag_jax = np.asarray(lagrangian_radius(grid))
        r_lag_ref = legacy_lagrangian_radius(cosmo)
        npt.assert_allclose(r_lag_jax, r_lag_ref, rtol=1e-14, atol=0.0)

        # Physical r_delta parity (both HaloStructure and low-level helper, rtol < 1e-14)
        r200_jax = np.asarray(struct.r_delta)
        npt.assert_allclose(r200_jax, sat_nfw.r200, rtol=1e-14, atol=0.0)
        npt.assert_allclose(
            np.asarray(r_delta(grid, delta_h=200.0, comoving_radius=False)),
            sat_nfw.r200,
            rtol=1e-14,
            atol=0.0,
        )

        # sigma_R on both 1D Lagrangian radius and 2D r_delta (rtol < 1e-11)
        sig_lag_jax = np.asarray(_sigma_R_jit(lagrangian_radius(grid), grid))
        sig_lag_ref = legacy_sigma(r_lag_ref, cosmo)
        npt.assert_allclose(sig_lag_jax, sig_lag_ref, rtol=1e-11, atol=0.0)

        sig_r200_jax = np.asarray(_sigma_R_jit(struct.r_delta, grid))
        sig_r200_ref = legacy_sigma(sat_nfw.r200, cosmo)
        npt.assert_allclose(sig_r200_jax, sig_r200_ref, rtol=1e-11, atol=0.0)

        # peak_height_nu (default Lagrangian and explicit r_delta, rtol < 1e-11)
        nu_jax = np.asarray(struct.nu)
        npt.assert_allclose(nu_jax, sat_nfw.nu, rtol=1e-11, atol=0.0)

        nu_r200_jax = np.asarray(_peak_height_nu_jit(grid, radius=struct.r_delta))
        nu_r200_ref = legacy_nu_delta(sat_nfw.r200, cosmo)
        npt.assert_allclose(nu_r200_jax, nu_r200_ref, rtol=1e-11, atol=0.0)

        # tinker10_bias (rtol < 1e-11)
        b_jax = np.asarray(struct.b_h)
        npt.assert_allclose(b_jax, sat_nfw.bnu, rtol=1e-11, atol=0.0)

        # diemer_kravtsov_concentration median (rtol < 1e-9; legacy _W loses digits near rk~1e-5)
        c_jax = np.asarray(struct.c)
        npt.assert_allclose(c_jax, sat_nfw.c, rtol=1e-9, atol=0.0)

        # r_s = r_delta / c (rtol < 1e-9)
        rs_jax = np.asarray(struct.r_s)
        npt.assert_allclose(rs_jax, sat_nfw.rs, rtol=1e-9, atol=0.0)

        # Direct kernel parity on identical (c, rs) using legacy conventions:
        # u_nfw (rtol < 1e-13), u_exp (rtol < 1e-14), u_mixed (rtol < 1e-12)
        k_3d = jnp.asarray(cosmo.k)[:, None, None]
        c_ref_j = jnp.asarray(sat_nfw.c)
        rs_ref_j = jnp.asarray(sat_nfw.rs)

        u_nfw_direct = np.asarray(
            _u_nfw_jit(
                k_3d,
                c_ref_j,
                rs_ref_j,
                1.0,
                truncation_convention="legacy_fixed_c",
            )
        )
        npt.assert_allclose(u_nfw_direct, sat_nfw.u, rtol=1e-13, atol=1e-14)

        # Also test non-unit lambda_NFW directly against legacy compute_unfw
        lam_elg = _ELG_MIXED_PARAMS["lambda_NFW"]
        u_nfw_lam_jax = np.asarray(
            _u_nfw_jit(
                k_3d,
                c_ref_j,
                rs_ref_j,
                lam_elg,
                truncation_convention="legacy_fixed_c",
            )
        )
        u_nfw_lam_ref = legacy_compute_unfw(
            cosmo.k_grid, sat_nfw.c, sat_nfw.rs, lambda_NFW=lam_elg
        )
        npt.assert_allclose(u_nfw_lam_jax, u_nfw_lam_ref, rtol=1e-13, atol=1e-14)

        u_exp_direct = np.asarray(
            _u_exp_jit(
                k_3d,
                rs_ref_j,
                _ELG_MIXED_PARAMS["tau_exp"],
                exp_convention="legacy_density3d",
            )
        )
        u_exp_ref = legacy_compute_exp(
            cosmo.k_grid, sat_nfw.rs, _ELG_MIXED_PARAMS["tau_exp"]
        )
        npt.assert_allclose(u_exp_direct, u_exp_ref, rtol=1e-14, atol=1e-15)

        u_mixed_direct = np.asarray(
            _u_mixed_jit(
                k_3d,
                c_ref_j,
                rs_ref_j,
                _ELG_MIXED_PARAMS["f_exp"],
                _ELG_MIXED_PARAMS["tau_exp"],
                _ELG_MIXED_PARAMS["lambda_NFW"],
                truncation_convention="legacy_fixed_c",
                exp_convention="legacy_density3d",
            )
        )
        u_mixed_ref = legacy_compute_mixed(
            cosmo.k_grid, sat_nfw.c, sat_nfw.rs, _ELG_MIXED_THETA
        )
        npt.assert_allclose(u_mixed_direct, u_mixed_ref, rtol=1e-12, atol=1e-14)
        npt.assert_allclose(u_mixed_direct, sat_mixed.u, rtol=1e-12, atol=1e-14)

        # End-to-end registry evaluation using legacy HaloStructure
        # (auto-selects legacy_fixed_c + legacy_density3d; inherits r_s rtol ~ 1e-9)
        u_nfw_e2e = np.asarray(_evaluate_profile_jit("nfw", grid, struct))
        u_mixed_e2e = np.asarray(
            _evaluate_profile_jit("mixed", grid, struct, _ELG_MIXED_PARAMS)
        )
        npt.assert_allclose(u_nfw_e2e, sat_nfw.u, rtol=1e-8, atol=1e-12)
        npt.assert_allclose(u_mixed_e2e, sat_mixed.u, rtol=1e-8, atol=1e-12)

    def test_parity_with_legacy_non_default_delta_h_500(self, astro_planck18_bundle):
        cosmo, grid, _, _ = astro_planck18_bundle
        sat500 = SatProfile(cosmo, profile_type="nfw", delta_h=500)
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            struct500 = compute_halo_structure(
                grid,
                delta_h=500.0,
                delta_wrt="mean",
                halo_convention="legacy_dopplercib",
            )
        assert struct500.halo_convention == "legacy_dopplercib"

        npt.assert_allclose(np.asarray(struct500.r_delta), sat500.r200, rtol=1e-14)
        npt.assert_allclose(np.asarray(struct500.c), sat500.c, rtol=1e-9)
        npt.assert_allclose(np.asarray(struct500.r_s), sat500.rs, rtol=1e-9)
        npt.assert_allclose(np.asarray(struct500.b_h), sat500.bnu, rtol=1e-11)

    @pytest.mark.parametrize(
        "fixture_name", ["astro_planck18_bundle", "colossus_planck18_bundle"]
    )
    def test_tinker10_bias_direct_parity_with_colossus_200m_200c_and_500c(
        self, request, fixture_name: str
    ):
        cosmo, grid, _, _ = request.getfixturevalue(fixture_name)
        # Ensure Colossus global active cosmology matches this bundle
        cc.setCurrent(cosmo.cosmo)

        nu = np.asarray(_peak_height_nu_jit(grid))  # (NMh, Nz)
        z_arr = np.asarray(grid.z)

        # Colossus uses constants.DELTA_COLLAPSE = 1.68647 whereas Tinker+10 /
        # galCIB defaults to delta_c = 1.686 (a ~1.4e-5 relative shift).
        # Verify machine-precision parity (rtol < 1e-13) at matched delta_c AND
        # sub-2e-5 agreement at default delta_c = 1.686 for 200m, 200c, and 500c.
        for mdef, delta_h, delta_wrt in (
            ("200m", 200.0, "mean"),
            ("200c", 200.0, "crit"),
            ("500c", 500.0, "crit"),
        ):
            b_col = np.column_stack(
                [
                    colossus_bias.haloBiasFromNu(
                        nu[:, j], z=float(z_arr[j]), mdef=mdef, model="tinker10"
                    )
                    for j in range(len(z_arr))
                ]
            )
            om_arg = grid.Om_z if delta_wrt == "crit" else None
            b_jax_exact_dc = np.asarray(
                _tinker10_bias_jit(
                    jnp.asarray(nu),
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    Om_z=om_arg,
                    delta_c=colossus_constants.DELTA_COLLAPSE,
                )
            )
            npt.assert_allclose(b_jax_exact_dc, b_col, rtol=1e-13, atol=1e-14)

            b_jax_default = np.asarray(
                _tinker10_bias_jit(
                    jnp.asarray(nu),
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    Om_z=om_arg,
                )
            )
            npt.assert_allclose(b_jax_default, b_col, rtol=5e-5, atol=5e-5)

            if delta_h == 200.0:
                struct = _compute_halo_structure_jit(
                    grid, delta_h=delta_h, delta_wrt=delta_wrt
                )
                npt.assert_allclose(
                    np.asarray(struct.b_h), b_jax_default, rtol=1e-14, atol=1e-15
                )
            else:
                # Canonical compute_halo_structure forbids delta_h != 200.0
                # (outside DK15 c_200c calibration regime); legacy mode allows it.
                with pytest.raises(ValueError, match="delta_h=200.0"):
                    compute_halo_structure(
                        grid,
                        delta_h=delta_h,
                        delta_wrt=delta_wrt,
                        halo_convention="canonical",
                    )
                with pytest.warns(UserWarning, match="legacy_dopplercib"):
                    struct_leg = compute_halo_structure(
                        grid,
                        delta_h=delta_h,
                        delta_wrt=delta_wrt,
                        halo_convention="legacy_dopplercib",
                    )
                npt.assert_allclose(
                    np.asarray(struct_leg.b_h), b_jax_default, rtol=1e-14, atol=1e-15
                )

    def test_dk15_lagrangian_vs_colossus_and_legacy_r_delta_parity(
        self, colossus_oracle_bundle, astro_planck18_bundle
    ):
        """Cross-check DK15 nu_def='lagrangian' against Colossus and nu_def='r_delta' against legacy SatProfile.

        Note on CAMB vs. EH98 tolerance (~3% max, ~0.5% median):
        ``CosmologyGrid`` computes the local power-spectrum slope ``n(k)`` from
        CAMB's full transfer function (which includes BAO wiggles around
        ``k ~ 0.05-0.3 Mpc^-1``), whereas Colossus ``modelDiemer15fromM``
        evaluates ``n(k)`` from the smooth Eisenstein & Hu (1998) no-wiggle
        transfer function (``eh98``). Both share the exact Diemer & Kravtsov
        (2015, arXiv:1407.4730, Table 3) ``original_params=True`` parameterization
        with Lagrangian peak height ``nu = delta_c / sigma(R_L, z)``.
        """
        cosmo, grid = colossus_oracle_bundle
        cc.setCurrent(cosmo.cosmo)

        h = float(grid.h)
        mh_col = np.asarray(grid.Mh) * h  # Msun / h expected by Colossus
        z_arr = np.asarray(grid.z)
        # Evaluate over z in [0.01, 2.0] (indices 1..4 of colossus_oracle_bundle)
        z_slice = slice(1, None)

        # Default diemer_kravtsov_concentration (nu_def="lagrangian") and default
        # compute_halo_structure (halo_convention="canonical") match Colossus diemer15.
        c_med_jax = np.asarray(_diemer_kravtsov_jit(grid, use_mean=False))
        c_mean_jax = np.asarray(_diemer_kravtsov_jit(grid, use_mean=True))
        struct_med = _compute_halo_structure_jit(grid, use_mean_concentration=False)
        struct_mean = _compute_halo_structure_jit(grid, use_mean_concentration=True)
        assert struct_med.halo_convention == "canonical"
        assert struct_mean.halo_convention == "canonical"

        npt.assert_allclose(np.asarray(struct_med.c), c_med_jax, rtol=1e-14)
        npt.assert_allclose(np.asarray(struct_mean.c), c_mean_jax, rtol=1e-14)

        for stat, c_jax in (("median", c_med_jax), ("mean", c_mean_jax)):
            c_col = np.column_stack(
                [
                    colossus_conc.modelDiemer15fromM(
                        mh_col,
                        float(zi),
                        statistic=stat,
                        original_params=True,
                    )
                    for zi in z_arr[z_slice]
                ]
            )
            # Within 8% everywhere across M in [1e10, 1e15], z in [0.01, 2.0]
            # (typical max ~3.2%, median ~0.5% due solely to CAMB BAO wiggles vs EH98)
            npt.assert_allclose(c_jax[:, z_slice], c_col, rtol=0.08, atol=0.0)
            rel_diff = np.abs(c_jax[:, z_slice] - c_col) / c_col
            assert float(np.median(rel_diff)) < 0.02

        # Physical sanity: both positive, distinct, and r_s = r_delta / c holds
        assert np.all(c_med_jax > 1.0) and np.all(c_mean_jax > 1.0)
        assert not np.allclose(c_med_jax, c_mean_jax, rtol=1e-2)
        npt.assert_allclose(
            np.asarray(struct_mean.r_s),
            np.asarray(struct_mean.r_delta) / np.asarray(struct_mean.c),
            rtol=1e-14,
        )

        # Explicit legacy-parity regression check: nu_def="r_delta" matches SatProfile.c (< 1e-9)
        _, grid_leg, sat_nfw, _ = astro_planck18_bundle
        with pytest.warns(UserWarning, match="r_delta"):
            c_legacy_jax = np.asarray(
                diemer_kravtsov_concentration(
                    grid_leg, use_mean=False, nu_def="r_delta"
                )
            )
        npt.assert_allclose(c_legacy_jax, sat_nfw.c, rtol=1e-9, atol=0.0)
        # Confirm nu_def="r_delta" overestimates concentration relative to canonical
        # default Lagrangian nu across the grid (by ~1.7-2.5x on typical halos;
        # smaller near the DK15 high-peak upturn at M=1e15, z=1.8).
        c_canon_leg = np.asarray(
            diemer_kravtsov_concentration(grid_leg, use_mean=False)
        )
        assert np.all(c_legacy_jax > c_canon_leg)
        assert float(np.median(c_legacy_jax / c_canon_leg)) > 1.5

    def test_dk15_formula_level_exact_colossus_oracle(self, colossus_oracle_bundle):
        """Anti-tautology DK15 oracle: exact rtol=1e-12 match against Colossus diemer15.

        Constructs a CosmologyGrid whose ``dlnpk_dlnk`` is Colossus's zero-baryon
        Eisenstein-Hu slope (``model='eisenstein98_zb', derivative=True``) on a
        k-grid containing the exact ``k_R = 0.69 * 2*pi / R_L`` evaluation nodes,
        feeds Colossus ``peaks.peakHeight`` via ``nu=...``, and verifies exact
        formula-level parity (``rtol=1e-12``) against
        ``colossus.halo.concentration.concentration(..., model='diemer15', original_params=True)``
        for both median (``use_mean=False``) and mean (``use_mean=True``).
        """
        cosmo, grid = colossus_oracle_bundle
        cc.setCurrent(cosmo.cosmo)

        h = float(grid.h)
        mh_col = np.asarray(grid.Mh) * h
        z_arr = np.asarray(grid.z)

        # Include exact k_R nodes in k_aug so jnp.interp has zero discretization error
        r_lag = np.asarray(lagrangian_radius(grid))
        k_r = 0.69 * (2.0 * math.pi) / r_lag
        k_aug = np.unique(np.concatenate([np.asarray(grid.k), k_r]))
        if k_aug.size % 2 == 0:
            k_aug = np.sort(np.append(k_aug, 0.5 * (k_aug[0] + k_aug[1])))

        dlnpk_zb = cosmo.cosmo.matterPowerSpectrum(
            k_aug / h, model="eisenstein98_zb", derivative=True
        )
        pk_dummy = np.ones((k_aug.size, z_arr.size), dtype=np.float64)
        grid_zb = CosmologyGrid.from_arrays(
            z=z_arr,
            k=k_aug,
            Mh=np.asarray(grid.Mh),
            chi=np.asarray(grid.chi),
            Hz=np.asarray(grid.Hz),
            H0=float(grid.H0),
            Om0=float(grid.Om0),
            Ode0=float(grid.Ode0),
            Ob_z=np.asarray(grid.Ob_z),
            Om_z=np.asarray(grid.Om_z),
            rho_crit=np.asarray(grid.rho_crit),
            mean_density0=float(grid.mean_density0),
            pk_grid=pk_dummy,
            dlnpk_dlnk=dlnpk_zb,
            hmf_grid=np.asarray(grid.hmf_grid),
            w_log10Mh=np.asarray(grid.w_log10Mh),
            w_z=np.asarray(grid.w_z),
            w_lnk=simpson_weights(np.log(k_aug)),
            use_little_h=False,
        )

        nu_col = np.column_stack(
            [colossus_peaks.peakHeight(mh_col, float(zi)) for zi in z_arr]
        )
        for use_mean, stat in ((False, "median"), (True, "mean")):
            c_jax = np.asarray(
                diemer_kravtsov_concentration(
                    grid_zb, nu=jnp.asarray(nu_col), use_mean=use_mean
                )
            )
            c_col = np.column_stack(
                [
                    colossus_conc.concentration(
                        mh_col,
                        "200c",
                        float(zi),
                        model="diemer15",
                        statistic=stat,
                        original_params=True,
                    )
                    for zi in z_arr
                ]
            )
            npt.assert_allclose(c_jax, c_col, rtol=1e-12, atol=0.0)

    def test_comoving_nfw_profile_matches_direct_colossus_nfw_fourier_transform(
        self, colossus_oracle_bundle
    ):
        """Anti-tautology comoving-frame oracle via direct 3D FT of Colossus NFWProfile.

        Integrates Colossus ``NFWProfile.density(r_phys)`` directly in physical
        radius ``r_phys in [0, R_200c_phys]`` against ``sinc(k_phys * r_phys)``
        with ``k_phys = (1 + z) * k_com``, proving to ``rtol=1e-10`` that
        canonical comoving ``r_s = (1 + z) * r_{s,phys}`` is physically required.
        """
        cosmo, grid = colossus_oracle_bundle
        cc.setCurrent(cosmo.cosmo)

        h = float(grid.h)
        z_arr = np.asarray(grid.z)
        mh_arr = np.asarray(grid.Mh)
        st = _compute_halo_structure_jit(grid, delta_h=200.0)
        assert st.halo_convention == "canonical"

        # Sample across low/mid/high redshift (z = 0.01, 0.5, 1.0, 2.0) and mass
        for iz in (1, 2, 3, 4):
            zi = float(z_arr[iz])
            for im in (0, 5, 10):
                mh_col = float(mh_arr[im] * h)  # Msun / h
                c_val = float(st.c[im, iz])
                rs_com = float(st.r_s[im, iz])

                prof = colossus_profile_nfw.NFWProfile(
                    M=mh_col, c=c_val, z=zi, mdef="200c"
                )
                # Physical R_200c in Mpc (Colossus M_to_R returns physical kpc/h)
                r_max_phys = float(
                    colossus_mass_so.M_to_R(mh_col, zi, "200c")
                ) / (1e3 * h)

                denom, _ = scipy_quad(
                    lambda r, p=prof: r * r * float(p.density(r * 1e3 * h)),
                    0.0,
                    r_max_phys,
                    epsabs=0.0,
                    epsrel=1e-13,
                )
                for k_com in (0.05, 0.5, 3.0, 15.0):
                    k_phys = (1.0 + zi) * k_com
                    num, _ = scipy_quad(
                        lambda r, kp=k_phys, p=prof: (
                            r
                            * r
                            * float(p.density(r * 1e3 * h))
                            * (1.0 if kp * r == 0.0 else math.sin(kp * r) / (kp * r))
                        ),
                        0.0,
                        r_max_phys,
                        epsabs=0.0,
                        epsrel=1e-13,
                        limit=200,
                    )
                    u_col_ft = num / denom
                    u_jax = float(
                        _u_nfw_jit(
                            jnp.float64(k_com),
                            jnp.float64(c_val),
                            jnp.float64(rs_com),
                            jnp.float64(1.0),
                        )
                    )
                    npt.assert_allclose(u_jax, u_col_ft, rtol=1e-10, atol=1e-13)

                    # At z=2.0, omitting (1+z) (passing physical r_s with comoving k)
                    # produces an O(1) error, proving the comoving frame is required.
                    if iz == 4 and im == 10 and k_com == 3.0:
                        u_wrong_frame = float(
                            _u_nfw_jit(
                                jnp.float64(k_com),
                                jnp.float64(c_val),
                                jnp.float64(rs_com / (1.0 + zi)),
                                jnp.float64(1.0),
                            )
                        )
                        assert abs(u_wrong_frame - u_col_ft) / abs(u_col_ft) > 0.3

    def test_comoving_vs_physical_halo_radius_and_colossus_parity(
        self, colossus_oracle_bundle
    ):
        """Verify comoving_radius=True (default) scales r_delta by (1+z), matches Colossus M_to_R, and matches canonical HaloStructure."""
        cosmo, grid = colossus_oracle_bundle
        cc.setCurrent(cosmo.cosmo)

        h = float(grid.h)
        mh_col = np.asarray(grid.Mh) * h  # Msun / h
        z_arr = np.asarray(grid.z)
        one_plus_z = (1.0 + z_arr)[None, :]

        r_phys = np.asarray(r_delta(grid, delta_h=200.0, comoving_radius=False))
        r_com = np.asarray(r_delta(grid, delta_h=200.0, comoving_radius=True))
        r_default = np.asarray(r_delta(grid, delta_h=200.0))
        npt.assert_allclose(r_default, r_com, rtol=0.0, atol=0.0)
        npt.assert_allclose(r_com, one_plus_z * r_phys, rtol=1e-15, atol=0.0)

        # Colossus mass_so.M_to_R returns physical kpc/h -> convert to physical Mpc via 1 / (1e3 * h)
        r_col_phys = np.column_stack(
            [
                colossus_mass_so.M_to_R(mh_col, float(zi), "200c") / (1e3 * h)
                for zi in z_arr
            ]
        )
        r_col_com = one_plus_z * r_col_phys
        npt.assert_allclose(r_phys, r_col_phys, rtol=1e-12, atol=0.0)
        npt.assert_allclose(r_com, r_col_com, rtol=1e-12, atol=0.0)

        # Default halo_convention="canonical" uses comoving r_delta and Lagrangian nu(R_L),
        # whereas halo_convention="legacy_dopplercib" uses physical r_delta and nu(R_delta_phys).
        st_canon = _compute_halo_structure_jit(grid, delta_h=200.0)
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            st_legacy = _compute_halo_structure_jit(
                grid, delta_h=200.0, halo_convention="legacy_dopplercib"
            )
        assert st_canon.halo_convention == "canonical"
        assert st_legacy.halo_convention == "legacy_dopplercib"

        npt.assert_allclose(np.asarray(st_canon.r_delta), r_com, rtol=1e-15, atol=0.0)
        npt.assert_allclose(np.asarray(st_legacy.r_delta), r_phys, rtol=1e-15, atol=0.0)
        npt.assert_allclose(
            np.asarray(st_canon.r_delta),
            one_plus_z * np.asarray(st_legacy.r_delta),
            rtol=1e-14,
            atol=0.0,
        )
        npt.assert_allclose(
            np.asarray(st_canon.r_s),
            one_plus_z * (r_phys / np.asarray(st_canon.c)),
            rtol=1e-14,
            atol=0.0,
        )
        # Peak height nu and halo bias b_h are Lagrangian in both conventions
        npt.assert_allclose(
            np.asarray(st_canon.nu), np.asarray(st_legacy.nu), rtol=1e-15, atol=0.0
        )
        npt.assert_allclose(
            np.asarray(st_canon.b_h), np.asarray(st_legacy.b_h), rtol=1e-15, atol=0.0
        )
        # Canonical r_s exceeds legacy r_s everywhere (both (1+z) factor and lower c)
        assert np.all(np.asarray(st_canon.r_s) > np.asarray(st_legacy.r_s))

    def test_sigma_R_reproduces_sigma8_and_colossus_sigma(
        self, colossus_oracle_bundle
    ):
        """Verify sigma_R(8/h Mpc, z~0) reproduces Planck18 sigma8 and agrees with Colossus."""
        cosmo, grid = colossus_oracle_bundle
        cc.setCurrent(cosmo.cosmo)
        h = float(grid.h)

        # 1. Near z = 0 (z = 1e-4), sigma(R = 8/h Mpc) must reproduce Planck18 sigma8 = 0.8102
        sig8_jax = float(_sigma_R_jit(jnp.array([8.0 / h]), grid)[0, 0])
        npt.assert_allclose(sig8_jax, 0.8102, rtol=1e-3, atol=0.0)

        # 2. Across M in [1e10, 1e15] Msun and z in [0.01, 2.0], match colossus.cosmo.sigma
        #    (small ~0.5% offset reflects CAMB vs EH98 power spectrum & finite k-grid truncation)
        r_lag = np.asarray(lagrangian_radius(grid))
        sig_jax = np.asarray(_sigma_R_jit(r_lag, grid))[:, 1:]
        z_arr = np.asarray(grid.z)[1:]
        sig_col = np.column_stack(
            [cosmo.cosmo.sigma(r_lag * h, float(zi)) for zi in z_arr]
        )
        npt.assert_allclose(sig_jax, sig_col, rtol=1e-2, atol=0.0)

    def test_halo_model_matter_bias_integral_bound(self, colossus_oracle_bundle):
        """Verify 0 < int (M / rho_m0) * (d^2N / dlog10M dV) * b_h dlog10M <= 1 on finite M."""
        _, grid = colossus_oracle_bundle
        st = _compute_halo_structure_jit(grid, delta_h=200.0, delta_wrt="mean")

        mh = np.asarray(grid.Mh)
        rho_m0 = float(grid.mean_density0)
        hmf = np.asarray(grid.hmf_grid)
        b_h = np.asarray(st.b_h)
        w_logm = np.asarray(grid.w_log10Mh)

        # Finite-mass halo bias completeness integral (exact integral over [0, inf) equals 1)
        matter_bias_int = np.einsum(
            "m,mz,mz,m->z", mh / rho_m0, hmf, b_h, w_logm
        )
        assert np.all(matter_bias_int > 0.0)
        assert np.all(matter_bias_int <= 1.0)
        # At low z (z <= 0.01), [1e10, 1e15] Msun captures a substantial fraction (> 50%)
        assert float(matter_bias_int[0]) > 0.5

        # Mass fraction integral also lies strictly in (0, 1]
        mass_frac = np.einsum("m,mz,m->z", mh / rho_m0, hmf, w_logm)
        assert np.all((mass_frac > 0.0) & (mass_frac <= 1.0))


# =============================================================================
# 2. Analytic physics limits, symmetries, continuity, and physical scaling
# =============================================================================


class TestAnalyticLimitsAndSymmetries:
    """First-principles identities, asymptotics, branch continuity, and scaling."""

    def test_tophat_window_limits_symmetry_asymptotics_and_continuity(self):
        xs = np.array([0.0, 1e-8, 1e-4, 0.25, 0.499, 0.5, 0.501, 2.0, 10.0, 100.0])
        x_small = np.array([1e-4, 1e-3, 1e-2, 0.05, 0.1])
        x_bd = 1.0
        x_zero1 = 4.493409457909064
        x_scan = np.geomspace(1e-6, 1e3, 200)
        x_special = np.array([0.0, x_bd - 1e-15, x_bd, x_zero1])

        # Single vectorized tophat_window call avoids compiling 4 separate eager 1D shapes
        all_x = np.concatenate([xs, -xs, x_small, x_scan, x_special])
        all_w = np.asarray(jax.jit(tophat_window)(jnp.asarray(all_x)))
        n_xs = len(xs)
        n_sm = len(x_small)
        n_sc = len(x_scan)
        w_pos = all_w[:n_xs]
        w_neg = all_w[n_xs : 2 * n_xs]
        w_small = all_w[2 * n_xs : 2 * n_xs + n_sm]
        w_scan = all_w[2 * n_xs + n_sm : 2 * n_xs + n_sm + n_sc]
        w_zero, w_bd_lo, w_bd_exact, w_root1 = all_w[-4:]

        # Exact W(0) = 1
        npt.assert_allclose(float(w_zero), 1.0, rtol=0.0, atol=1e-15)

        # Even symmetry W(-x) == W(x) across both Taylor and trig branches
        npt.assert_allclose(w_neg, w_pos, rtol=1e-15, atol=1e-15)

        # Small-x asymptotic: W(x) = 1 - x^2/10 + x^4/280 - x^6/15120 + O(x^8)
        w_asym = 1.0 - (x_small**2) / 10.0 + (x_small**4) / 280.0
        err = np.abs(w_small - w_asym)
        expected_next = (x_small**6) / 15120.0
        assert np.all(err <= 1.05 * expected_next + 1e-15)
        npt.assert_allclose(w_small, w_asym, rtol=1e-9, atol=1e-9)

        # Continuity of W, W', W'', and W''' across |x| = 1.0 (Taylor vs trig splice)
        eps = 1e-7
        for sign in (1.0, -1.0):
            x_in = jnp.float64(sign * (1.0 - eps))
            x_out = jnp.float64(sign * (1.0 + eps))
            w_in, g1_in, g2_in, g3_in = (float(v) for v in _tophat_jet3_jit(x_in))
            w_out, g1_out, g2_out, g3_out = (float(v) for v in _tophat_jet3_jit(x_out))
            # Midpoint Taylor extrapolation confirms true C^2 continuity across |x| = 1.0
            dx = sign * eps
            npt.assert_allclose(
                w_in + g1_in * dx + 0.5 * g2_in * dx * dx,
                w_out - g1_out * dx + 0.5 * g2_out * dx * dx,
                rtol=1e-13,
                atol=1e-14,
            )
            npt.assert_allclose(
                g1_in + g2_in * dx, g1_out - g2_out * dx, rtol=1e-12, atol=1e-13
            )
            npt.assert_allclose(g2_in, g2_out, rtol=1e-5, atol=1e-6)
            npt.assert_allclose(g3_in, g3_out, rtol=1e-5, atol=1e-6)

        # Exact jump check right at x = 1.0: Taylor vs direct trig formula agree to < 1e-15
        w_trig = 3.0 * (math.sin(x_bd) - x_bd * math.cos(x_bd)) / (x_bd**3)
        npt.assert_allclose(float(w_bd_lo), w_trig, rtol=1e-14, atol=1e-15)
        npt.assert_allclose(float(w_bd_exact), w_trig, rtol=1e-14, atol=1e-15)

        # First zero at root of tan(x) = x (x ~ 4.493409457909064) and |W(x)| <= 1
        npt.assert_allclose(float(w_root1), 0.0, atol=1e-14)
        assert np.all(np.abs(w_scan) <= 1.0 + 1e-15)

    def test_profile_zero_limits_monotonicity_mixing_and_rescaling(self):
        c = jnp.array([3.5, 8.0, 15.0], dtype=jnp.float64)
        rs = jnp.array([0.05, 0.15, 0.4], dtype=jnp.float64)
        tau = 5.2
        lam = 0.35
        f_exp = 0.32

        # Combine k=0, k_mod, and k_hi into one (62, 1) grid so each profile compiles once
        k_mod = jnp.geomspace(1e-4, 20.0, 60)[:, None]
        k_all = jnp.concatenate(
            [jnp.array([[0.0]]), k_mod, jnp.array([[1e3]])], axis=0
        )
        c_row = c[None, :]
        rs_row = rs[None, :]

        u_n_all = np.asarray(_u_nfw_jit(k_all, c_row, rs_row, 1.0))
        u_n_lam_all = np.asarray(_u_nfw_jit(k_all, c_row, rs_row, lam))
        u_e_all = np.asarray(_u_exp_jit(k_all, rs_row, tau))
        u_m_all = np.asarray(_u_mixed_jit(k_all, c_row, rs_row, f_exp, tau, 1.0))
        u_m_lam_all = np.asarray(_u_mixed_jit(k_all, c_row, rs_row, f_exp, tau, lam))

        # Exact k = 0 limits == 1.0
        npt.assert_allclose(u_n_lam_all[0], 1.0, rtol=0.0, atol=1e-15)
        npt.assert_allclose(u_e_all[0], 1.0, rtol=0.0, atol=1e-15)
        npt.assert_allclose(u_m_lam_all[0], 1.0, rtol=0.0, atol=1e-15)

        # Monotonic decay for moderate k (spanning both small-cq and large-cq regimes)
        u_n = u_n_all[1:-1]
        u_e = u_e_all[1:-1]
        u_m = u_m_all[1:-1]
        assert np.all(np.diff(u_n, axis=0) <= 1e-14)
        assert np.all(np.diff(u_e, axis=0) < 0.0)
        assert np.all(np.diff(u_m, axis=0) <= 1e-14)
        assert np.all((u_e > 0.0) & (u_e <= 1.0))
        assert np.all((u_n >= 0.0) & (u_n <= 1.0 + 1e-14))

        # High-k decay:
        # - Canonical rocher1d: u_exp(x) = arctan(x)/x = pi/(2x) - 1/x^2 + O(x^-4)
        # - Legacy legacy_density3d: u_exp(x) = (1 + x^2)^(-2) = x^-4 * (1 - 2/x^2 + O(x^-4))
        x_hi = tau * np.asarray(rs) * 1e3
        u_e_hi = u_e_all[-1]
        npt.assert_allclose(u_e_hi, 0.5 * math.pi / x_hi, rtol=5e-3)
        npt.assert_allclose(
            u_e_hi, 0.5 * math.pi / x_hi - 1.0 / (x_hi**2), rtol=1e-7
        )
        u_e_leg_all = np.asarray(
            _u_exp_jit(
                k_all,
                rs_row,
                tau,
                exp_convention="legacy_density3d",
            )
        )
        u_e_leg_hi = u_e_leg_all[-1]
        npt.assert_allclose(u_e_leg_hi, x_hi ** (-4), rtol=5e-5)
        npt.assert_allclose(
            u_e_leg_hi, (x_hi ** (-4)) * (1.0 - 2.0 / (x_hi**2)), rtol=1e-8
        )
        assert np.all(np.abs(u_n_all[-1]) < 1e-3)

        # Mixing boundary identities: f_exp = 0 -> u_nfw, f_exp = 1 -> u_exp
        u_m0 = np.asarray(_u_mixed_jit(k_all, c_row, rs_row, 0.0, tau, lam))[1:-1]
        u_m1 = np.asarray(_u_mixed_jit(k_all, c_row, rs_row, 1.0, tau, lam))[1:-1]
        u_n_lam = u_n_lam_all[1:-1]
        npt.assert_allclose(u_m0, u_n_lam, rtol=1e-15, atol=1e-15)
        npt.assert_allclose(u_m1, u_e, rtol=1e-15, atol=1e-15)

        # Exact lambda_NFW rescaling identities for BOTH truncation conventions:
        # 1. Canonical fixed_rvir: u_nfw(k, c, r_s, lam) == u_nfw(k, lam*c, r_s/lam, 1.0)
        # 2. Legacy legacy_fixed_c: u_nfw(k, c, r_s, lam) == u_nfw(k/lam, c, r_s, 1.0)
        for lam_val in (0.08534324, 0.5, 2.7):
            lhs_fixed = np.asarray(
                _u_nfw_jit(
                    k_all,
                    c_row,
                    rs_row,
                    lam_val,
                    truncation_convention="fixed_rvir",
                )
            )[1:-1]
            rhs_fixed = np.asarray(
                _u_nfw_jit(
                    k_all,
                    lam_val * c_row,
                    rs_row / lam_val,
                    1.0,
                    truncation_convention="fixed_rvir",
                )
            )[1:-1]
            npt.assert_allclose(lhs_fixed, rhs_fixed, rtol=1e-14, atol=1e-15)

            lhs_leg = np.asarray(
                _u_nfw_jit(
                    k_all,
                    c_row,
                    rs_row,
                    lam_val,
                    truncation_convention="legacy_fixed_c",
                )
            )[1:-1]
            rhs_leg = np.asarray(
                _u_nfw_jit(
                    k_all / lam_val,
                    c_row,
                    rs_row,
                    1.0,
                    truncation_convention="legacy_fixed_c",
                )
            )[1:-1]
            npt.assert_allclose(lhs_leg, rhs_leg, rtol=1e-14, atol=1e-15)

    def test_u_nfw_fixed_rvir_rescaling_matches_first_principles_3d_quadrature(self):
        """Verify canonical fixed_rvir u_nfw against direct 3D Fourier quadrature at fixed R_max = r_vir.

        Integrates the rescaled NFW density (r_s' = r_s / lambda_NFW) directly
        over physical radius r in [0, c * r_s] without substituting c_eff = lam * c.
        """
        rs_val = 0.25
        for c_val, lam_val in ((4.0, 0.08534324), (8.0, 0.67), (12.0, 2.5)):
            r_vir = c_val * rs_val
            rs_eff = rs_val / lam_val

            denom, _ = scipy_quad(
                lambda r, re=rs_eff: r / ((1.0 + r / re) ** 2),
                0.0,
                r_vir,
                epsabs=0.0,
                epsrel=1e-13,
            )
            # Span small-(c*q) Taylor, middle Si/Ci, and high-k regimes
            for k_val in (0.05, 0.5, 2.5, 12.0):
                if k_val * r_vir > 10.0:
                    # Oscillatory integral: use Filon/QUADPACK sine weight to avoid roundoff warnings
                    num, _ = scipy_quad(
                        lambda r, kv=k_val, re=rs_eff: 1.0 / (kv * ((1.0 + r / re) ** 2)),
                        0.0,
                        r_vir,
                        weight="sin",
                        wvar=k_val,
                        epsabs=1e-14,
                        epsrel=1e-12,
                    )
                else:
                    num, _ = scipy_quad(
                        lambda r, kv=k_val, re=rs_eff: (r / ((1.0 + r / re) ** 2))
                        * (1.0 if kv * r == 0.0 else math.sin(kv * r) / (kv * r)),
                        0.0,
                        r_vir,
                        epsabs=1e-14,
                        epsrel=1e-12,
                        limit=200,
                    )
                u_quad = num / denom

                u_fixed = float(
                    _u_nfw_jit(
                        jnp.float64(k_val),
                        jnp.float64(c_val),
                        jnp.float64(rs_val),
                        jnp.float64(lam_val),
                        truncation_convention="fixed_rvir",
                    )
                )
                npt.assert_allclose(u_fixed, u_quad, rtol=1e-11, atol=1e-13)

                # Exact algebraic equivalence: fixed_rvir(k, c, rs, lam) == u_nfw(k, lam*c, rs/lam, 1.0)
                u_equiv = float(
                    _u_nfw_jit(
                        jnp.float64(k_val),
                        jnp.float64(lam_val * c_val),
                        jnp.float64(rs_eff),
                        jnp.float64(1.0),
                        truncation_convention="fixed_rvir",
                    )
                )
                npt.assert_allclose(u_fixed, u_equiv, rtol=1e-14, atol=1e-15)

        # Verify fixed_rvir and legacy_fixed_c are genuinely distinct when lambda_NFW != 1
        u_canon = float(
            _u_nfw_jit(
                jnp.float64(3.0),
                jnp.float64(8.0),
                jnp.float64(0.25),
                jnp.float64(0.67),
                truncation_convention="fixed_rvir",
            )
        )
        u_leg = float(
            _u_nfw_jit(
                jnp.float64(3.0),
                jnp.float64(8.0),
                jnp.float64(0.25),
                jnp.float64(0.67),
                truncation_convention="legacy_fixed_c",
            )
        )
        assert abs(u_canon - u_leg) > 1e-2

    @pytest.mark.parametrize("c_val", [0.5, 3.0, 10.0, 30.0])
    def test_u_nfw_matches_first_principles_3d_fourier_integral(self, c_val: float):
        """Verify u_nfw against direct 3D Fourier quadrature int_0^c [x/(1+x)^2] sinc(qx) dx / m(c)."""
        m_c = math.log1p(c_val) - c_val / (1.0 + c_val)
        rs_val = 0.2
        # Span small-cq (Taylor branch), threshold c*q=0.5, and large-cq (Si/Ci branch)
        q_vals = np.array([1e-3 / c_val, 0.25 / c_val, 0.5 / c_val, 1.5 / c_val, 8.0 / c_val])
        for q_val in q_vals:
            k_val = q_val / rs_val
            val_jax = float(
                _u_nfw_k_jet3_jit(
                    jnp.float64(k_val),
                    jnp.float64(c_val),
                    jnp.float64(rs_val),
                    jnp.float64(1.0),
                )[0]
            )

            def integrand(x):
                qx = q_val * x
                sinc = 1.0 if qx == 0.0 else math.sin(qx) / qx
                return (x / ((1.0 + x) ** 2)) * sinc

            val_quad, _ = scipy_quad(integrand, 0.0, c_val, epsabs=1e-14, epsrel=1e-13)
            npt.assert_allclose(val_jax, val_quad / m_c, rtol=1e-12, atol=1e-13)

    def test_u_exp_matches_first_principles_3d_fourier_integral(self):
        """Verify BOTH u_exp conventions against independent 3D spherical Fourier quadratures.

        - ``exp_convention="rocher1d"`` (default): 1D radial shell probability
          ``p_1D(r) = exp(-r / r_0) / r_0`` (equivalently ``n(r) ~ exp(-r/r_0)/(4 pi r^2)``)
          -> ``int_0^inf exp(-u) sinc(x u) du = arctan(x) / x``.
        - ``exp_convention="legacy_density3d"``: 3D number density
          ``n(r) ~ exp(-r / r_0)`` (shell ``dN/dr ~ r^2 exp(-r / r_0)``)
          -> ``0.5 * int_0^inf u^2 exp(-u) sinc(x u) du = (1 + x^2)^(-2)``.
        """
        rs_val = 0.25
        tau_val = 5.2
        for k_val in (0.01, 0.1, 0.5, 1.5, 5.0, 20.0):
            x = tau_val * rs_val * k_val

            # 1. Canonical rocher1d: int_0^inf e^(-u) sinc(x u) du (tail u > 45 < 3e-20)
            val_rocher = float(
                _u_exp_jit(
                    jnp.float64(k_val),
                    jnp.float64(rs_val),
                    jnp.float64(tau_val),
                    exp_convention="rocher1d",
                )
            )
            if x < 1.0:
                quad_rocher, _ = scipy_quad(
                    lambda u, xv=x: math.exp(-u) * (math.sin(xv * u) / (xv * u)),
                    0.0,
                    45.0,
                    epsabs=1e-14,
                    epsrel=1e-13,
                )
            else:
                q_lo, _ = scipy_quad(
                    lambda u, xv=x: math.exp(-u)
                    * (1.0 if xv * u == 0.0 else math.sin(xv * u) / (xv * u)),
                    0.0,
                    1.0,
                    epsabs=1e-14,
                    epsrel=1e-13,
                    limit=200,
                )
                q_hi, _ = scipy_quad(
                    lambda u, xv=x: math.exp(-u) / (xv * u),
                    1.0,
                    45.0,
                    weight="sin",
                    wvar=x,
                    epsabs=1e-14,
                    epsrel=1e-13,
                )
                quad_rocher = q_lo + q_hi
            npt.assert_allclose(val_rocher, quad_rocher, rtol=1e-12, atol=1e-14)

            # 2. Legacy legacy_density3d: 0.5 * int_0^inf u^2 e^(-u) sinc(x u) du
            val_leg = float(
                _u_exp_jit(
                    jnp.float64(k_val),
                    jnp.float64(rs_val),
                    jnp.float64(tau_val),
                    exp_convention="legacy_density3d",
                )
            )
            if x < 1.0:
                quad_leg, _ = scipy_quad(
                    lambda u, xv=x: 0.5
                    * u
                    * u
                    * math.exp(-u)
                    * (math.sin(xv * u) / (xv * u)),
                    0.0,
                    45.0,
                    epsabs=1e-14,
                    epsrel=1e-13,
                )
            else:
                quad_leg, _ = scipy_quad(
                    lambda u, xv=x: 0.5 * u * math.exp(-u) / xv,
                    0.0,
                    45.0,
                    weight="sin",
                    wvar=x,
                    epsabs=1e-14,
                    epsrel=1e-13,
                )
            npt.assert_allclose(val_leg, quad_leg, rtol=1e-12, atol=1e-14)

    def test_u_exp_analytic_limits_even_symmetry_splice_and_extreme_ad(self):
        """Verify u_exp analytic values, curvature, bitwise symmetry, splice AD, and |x|=1e300."""
        one_j = jnp.float64(1.0)

        # 1. Exact analytic point values at x = 0 and x = 1
        u0_r, d1_0_r, d2_0_r, d3_0_r = (
            float(v)
            for v in _u_exp_k_jet3_jit(
                jnp.float64(0.0), one_j, one_j, exp_convention="rocher1d"
            )
        )
        u0_l, d1_0_l, d2_0_l, d3_0_l = (
            float(v)
            for v in _u_exp_k_jet3_jit(
                jnp.float64(0.0), one_j, one_j, exp_convention="legacy_density3d"
            )
        )
        assert u0_r == 1.0 and d1_0_r == 0.0 and d3_0_r == 0.0
        assert u0_l == 1.0 and d1_0_l == 0.0 and d3_0_l == 0.0
        # Exact small-x curvature: u''(0) = -2/3 (rocher1d) vs -4 (legacy_density3d)
        npt.assert_allclose(d2_0_r, -2.0 / 3.0, rtol=1e-14, atol=1e-15)
        npt.assert_allclose(d2_0_l, -4.0, rtol=1e-14, atol=1e-15)

        u1_r = float(
            _u_exp_jit(one_j, one_j, one_j, exp_convention="rocher1d")
        )
        u1_l = float(
            _u_exp_jit(one_j, one_j, one_j, exp_convention="legacy_density3d")
        )
        npt.assert_allclose(u1_r, 0.25 * math.pi, rtol=1e-15, atol=1e-15)
        npt.assert_allclose(u1_l, 0.25, rtol=1e-15, atol=1e-15)

        # Small-x series check: 1 - x^2/3 + x^4/5 - x^6/7 + ... vs 1 - 2x^2 + 3x^4 - 4x^6 + ...
        x_sm = np.array([1e-4, 1e-3, 1e-2, 0.05])
        ur_sm = np.asarray(
            _u_exp_jit(jnp.asarray(x_sm), one_j, one_j, exp_convention="rocher1d")
        )
        ul_sm = np.asarray(
            _u_exp_jit(
                jnp.asarray(x_sm), one_j, one_j, exp_convention="legacy_density3d"
            )
        )
        err_r = np.abs((ur_sm - 1.0) - (-(x_sm**2) / 3.0 + (x_sm**4) / 5.0))
        assert np.all(err_r <= 1.05 * (x_sm**6) / 7.0 + 1e-15)
        npt.assert_allclose(ur_sm - 1.0, -(x_sm**2) / 3.0, rtol=2e-3, atol=1e-15)

        err_l = np.abs((ul_sm - 1.0) - (-2.0 * (x_sm**2) + 3.0 * (x_sm**4)))
        assert np.all(err_l <= 1.05 * 4.0 * (x_sm**6) + 1e-15)
        npt.assert_allclose(ul_sm - 1.0, -2.0 * (x_sm**2), rtol=5e-3, atol=1e-15)

        # 2. Bitwise even symmetry u_exp(-k) == u_exp(k) across all branches up to 1e300
        x_sym = np.array(
            [0.0, 1e-8, 0.05, 0.1, 0.5, 1.0, 5.0, 1e10, 1e200, 1e300],
            dtype=np.float64,
        )
        for conv in ("rocher1d", "legacy_density3d"):
            u_pos = np.asarray(
                _u_exp_jit(jnp.asarray(x_sym), one_j, one_j, exp_convention=conv)
            )
            u_neg = np.asarray(
                _u_exp_jit(jnp.asarray(-x_sym), one_j, one_j, exp_convention=conv)
            )
            npt.assert_array_equal(u_neg, u_pos)

        # 3. Exact 1st/2nd/3rd-order AD & splice continuity across |x| = 0.1 and |x| = 1.0
        def _exact_rocher_jet3(x: float) -> tuple[float, float, float, float]:
            # Recurrence from (x f)' = (1 + x^2)^(-1):
            # f' = (g - f)/x, f'' = (g' - 2f')/x, f''' = (g'' - 3f'')/x
            f0 = math.atan(x) / x
            d = 1.0 + x * x
            g0 = 1.0 / d
            g1 = -2.0 * x / (d * d)
            g2 = (6.0 * x * x - 2.0) / (d * d * d)
            f1 = (g0 - f0) / x
            f2 = (g1 - 2.0 * f1) / x
            f3 = (g2 - 3.0 * f2) / x
            return f0, f1, f2, f3

        def _exact_legacy_jet3(x: float) -> tuple[float, float, float, float]:
            d = 1.0 + x * x
            h0 = 1.0 / (d * d)
            h1 = -4.0 * x / (d**3)
            h2 = 4.0 * (5.0 * x * x - 1.0) / (d**4)
            h3 = 24.0 * x * (3.0 - 5.0 * x * x) / (d**5)
            return h0, h1, h2, h3

        eps = 1e-7
        for splice_x in (0.1, 1.0):
            for sign in (1.0, -1.0):
                for delta in (-eps, 0.0, eps):
                    xv = sign * (splice_x + delta)
                    jet_ad = tuple(
                        float(v)
                        for v in _u_exp_k_jet3_jit(
                            jnp.float64(xv),
                            one_j,
                            one_j,
                            exp_convention="rocher1d",
                        )
                    )
                    jet_ref = _exact_rocher_jet3(xv)
                    # Note: _exact_rocher_jet3 divides by x^3 so at x=0.1 it has ~1e-12
                    # cancellation in f3, while the AD polynomial has ~1e-15 accuracy.
                    rtols = (1e-14, 1e-13, 1e-11, 1e-10)
                    for got, want, rt in zip(jet_ad, jet_ref, rtols):
                        npt.assert_allclose(got, want, rtol=rt, atol=1e-13)

                # Direct left/right midpoint continuity across splice_x
                j_in = [
                    float(v)
                    for v in _u_exp_k_jet3_jit(
                        jnp.float64(sign * (splice_x - eps)),
                        one_j,
                        one_j,
                        exp_convention="rocher1d",
                    )
                ]
                j_out = [
                    float(v)
                    for v in _u_exp_k_jet3_jit(
                        jnp.float64(sign * (splice_x + eps)),
                        one_j,
                        one_j,
                        exp_convention="rocher1d",
                    )
                ]
                dx = sign * eps
                npt.assert_allclose(
                    j_in[0] + j_in[1] * dx + 0.5 * j_in[2] * dx * dx,
                    j_out[0] - j_out[1] * dx + 0.5 * j_out[2] * dx * dx,
                    rtol=1e-14,
                    atol=1e-15,
                )
                npt.assert_allclose(
                    j_in[1] + j_in[2] * dx + 0.5 * j_in[3] * dx * dx,
                    j_out[1] - j_out[2] * dx + 0.5 * j_out[3] * dx * dx,
                    rtol=1e-13,
                    atol=1e-14,
                )
                npt.assert_allclose(
                    j_in[2] + j_in[3] * dx,
                    j_out[2] - j_out[3] * dx,
                    rtol=1e-12,
                    atol=1e-13,
                )
                npt.assert_allclose(j_in[3], j_out[3], rtol=1e-5, atol=1e-6)

        # Splice continuity & exact 1st/2nd/3rd AD across |x| = 1.0 for legacy_density3d
        for sign in (1.0, -1.0):
            for delta in (-eps, 0.0, eps):
                xv = sign * (1.0 + delta)
                jet_ad = tuple(
                    float(v)
                    for v in _u_exp_k_jet3_jit(
                        jnp.float64(xv),
                        one_j,
                        one_j,
                        exp_convention="legacy_density3d",
                    )
                )
                jet_ref = _exact_legacy_jet3(xv)
                for got, want in zip(jet_ad, jet_ref):
                    npt.assert_allclose(got, want, rtol=1e-13, atol=1e-14)

        # 4. Finite values + 1st/2nd/3rd AD up to |x| = 1e300 for BOTH conventions
        for conv in ("rocher1d", "legacy_density3d"):
            for xv in (1e100, 1e155, 1e200, 1e300, -1e300):
                vals = [
                    float(v)
                    for v in _u_exp_k_jet3_jit(
                        jnp.float64(xv), one_j, one_j, exp_convention=conv
                    )
                ]
                assert all(math.isfinite(v) for v in vals), (
                    f"Non-finite u_exp({conv}) jet3 at x={xv}: {vals}"
                )
                if conv == "rocher1d" and abs(xv) == 1e300:
                    npt.assert_allclose(
                        vals[0], 0.5 * math.pi / abs(xv), rtol=1e-14, atol=0.0
                    )

    def test_nfw_mass_norm_splice_continuity_at_c_0p1(self):
        """Numerics M1: _nfw_mass_norm must have no step discontinuity across c = 0.1."""
        def _mc_ref(c: float) -> float:
            # 30-term Maclaurin sum via math.fsum is exact to < 1e-16 around c = 0.1
            terms = [((-1.0) ** k) * (k + 1) / (k + 2) * (c ** (k + 2)) for k in range(30)]
            return math.fsum(terms)

        c_lo_adj = math.nextafter(0.1, 0.0)
        c_hi_adj = math.nextafter(0.1, 1.0)
        probes = (0.1 - 1e-8, 0.1 - 1e-12, c_lo_adj, 0.1, c_hi_adj, 0.1 + 1e-12, 0.1 + 1e-8)

        vals = {}
        grads = {}
        for cv in probes:
            v_j, g_j = _nfw_mass_norm_val_grad_jit(jnp.float64(cv))
            v, g = float(v_j), float(g_j)
            assert math.isfinite(v) and math.isfinite(g)
            vals[cv] = v
            grads[cv] = g
            # Value matches high-precision oracle to < 1e-14 on BOTH sides of c = 0.1
            npt.assert_allclose(v, _mc_ref(cv), rtol=1e-14, atol=0.0)
            # Exact analytic derivative dm/dc = c / (1 + c)^2 to < 1e-14 on BOTH sides
            npt.assert_allclose(g, cv / ((1.0 + cv) ** 2), rtol=1e-14, atol=0.0)

        # Direct adjacent-ULP step jump check across c = 0.1 (< 1e-14 relative)
        npt.assert_allclose(vals[c_lo_adj], vals[0.1], rtol=1e-14, atol=0.0)
        npt.assert_allclose(vals[c_hi_adj], vals[0.1], rtol=1e-14, atol=0.0)
        npt.assert_allclose(grads[c_lo_adj], grads[0.1], rtol=1e-14, atol=0.0)
        npt.assert_allclose(grads[c_hi_adj], grads[0.1], rtol=1e-14, atol=0.0)

    def test_u_nfw_even_symmetry_and_continuity_across_asymptotic_threshold(self):
        """Verify u_nfw(-k) == u_nfw(+k) across all 3 branches and C^2 continuity at |q| = 100."""
        # 1. Exact even symmetry including k = -100 (asymptotic splice) and all 3 branches
        one_j = jnp.float64(1.0)
        for c_val in (0.2, 3.0, 10.0):
            c_j = jnp.float64(c_val)
            for k_val in (0.0, 0.05, 1.0, 10.0, 50.0, 100.0, 500.0):
                u_pos = float(_u_nfw_k_jet3_jit(jnp.float64(k_val), c_j, one_j, one_j)[0])
                u_neg = float(_u_nfw_k_jet3_jit(jnp.float64(-k_val), c_j, one_j, one_j)[0])
                npt.assert_allclose(u_neg, u_pos, rtol=1e-15, atol=1e-15)

        # 2. C^2 continuity across |q| = 100.0 (Si/Ci middle branch vs asymptotic branch)
        rs_val = 0.25
        k_thresh = 100.0 / rs_val
        dk = 1e-6 * k_thresh
        rs_j = jnp.float64(rs_val)
        lam_j = jnp.float64(1.0)
        for c_val in (0.1, 1.0, 5.0, 20.0):
            c_j = jnp.float64(c_val)
            for sign in (1.0, -1.0):
                k_in = jnp.float64(sign * (k_thresh - dk))
                k_out = jnp.float64(sign * (k_thresh + dk))
                u_in, g1_in, g2_in, g3_in = (
                    float(v) for v in _u_nfw_k_jet3_jit(k_in, c_j, rs_j, lam_j)
                )
                u_out, g1_out, g2_out, g3_out = (
                    float(v) for v in _u_nfw_k_jet3_jit(k_out, c_j, rs_j, lam_j)
                )
                assert np.all(
                    np.isfinite([u_in, u_out, g1_in, g1_out, g2_in, g2_out, g3_in, g3_out])
                )

                dx = sign * dk
                u_mid_in = u_in + g1_in * dx + 0.5 * g2_in * (dx**2)
                u_mid_out = u_out - g1_out * dx + 0.5 * g2_out * (dx**2)
                g1_mid_in = g1_in + g2_in * dx + 0.5 * g3_in * (dx**2)
                g1_mid_out = g1_out - g2_out * dx + 0.5 * g3_out * (dx**2)
                g2_mid_in = g2_in + g3_in * dx
                g2_mid_out = g2_out - g3_out * dx

                npt.assert_allclose(u_mid_in, u_mid_out, rtol=1e-11, atol=1e-15)
                npt.assert_allclose(g1_mid_in, g1_mid_out, rtol=1e-9, atol=1e-14)
                npt.assert_allclose(g2_mid_in, g2_mid_out, rtol=1e-7, atol=1e-13)

    @pytest.mark.parametrize("c_val", [0.5, 3.0, 10.0, 30.0])
    def test_u_nfw_continuity_and_derivatives_across_cq_threshold(self, c_val: float):
        """u_nfw, d(u_nfw)/dk, and d^2(u_nfw)/dk^2 must be continuous across c*q = 0.5."""
        rs_val = 0.25
        lam_val = 1.0
        k_thresh = 0.5 / (c_val * rs_val)

        # Evaluate tightly straddling c*q = 0.5 (Taylor branch vs Si/Ci branch)
        dk = 1e-7 * k_thresh
        k_lo = jnp.float64(k_thresh - dk)
        k_hi = jnp.float64(k_thresh + dk)
        c_j = jnp.float64(c_val)
        rs_j = jnp.float64(rs_val)
        lam_j = jnp.float64(lam_val)

        # Use Taylor extrapolation across the tiny 2*dk step to verify true C^2 continuity
        u_lo, g1_lo, g2_lo, _ = (
            float(v) for v in _u_nfw_k_jet3_jit(k_lo, c_j, rs_j, lam_j)
        )
        u_hi, g1_hi, g2_hi, _ = (
            float(v) for v in _u_nfw_k_jet3_jit(k_hi, c_j, rs_j, lam_j)
        )

        assert np.all(np.isfinite([u_lo, u_hi, g1_lo, g1_hi, g2_lo, g2_hi]))
        # Compare midpoint extrapolations from left and right branches
        u_mid_lo = u_lo + g1_lo * dk + 0.5 * g2_lo * (dk**2)
        u_mid_hi = u_hi - g1_hi * dk + 0.5 * g2_hi * (dk**2)
        g1_mid_lo = g1_lo + g2_lo * dk
        g1_mid_hi = g1_hi - g2_hi * dk

        npt.assert_allclose(u_mid_lo, u_mid_hi, rtol=1e-13, atol=1e-14)
        npt.assert_allclose(g1_mid_lo, g1_mid_hi, rtol=1e-11, atol=1e-12)
        npt.assert_allclose(g2_lo, g2_hi, rtol=1e-5, atol=1e-7)

    def test_physical_scaling_laws(self, astro_planck18_bundle):
        _, grid, _, _ = astro_planck18_bundle

        # 1. b_h(nu) increases monotonically at high nu (massive rare halos strongly biased)
        nu_hi = jnp.linspace(1.0, 6.0, 50)
        b_hi = np.asarray(_tinker10_bias_jit(nu_hi, delta_h=200.0, delta_wrt="mean"))
        assert np.all(np.diff(b_hi) > 0.0)
        assert b_hi[-1] > 10.0  # rare peaks strongly biased
        # Low-mass halos (nu < 0.8) are anti-biased (b < 1)
        b_lo = float(_tinker10_bias_jit(jnp.float64(0.5), delta_h=200.0, delta_wrt="mean"))
        assert 0.0 < b_lo < 1.0

        # 2. sigma(R, z) decreases monotonically with R and with z
        r_test = jnp.geomspace(0.3, 25.0, 20)
        sig = np.asarray(_sigma_R_jit(r_test, grid))  # (NR, Nz)
        assert np.all(sig > 0.0)
        assert np.all(np.diff(sig, axis=0) < 0.0)  # decreases with R
        assert np.all(np.diff(sig, axis=1) < 0.0)  # decreases with z (linear growth)

        # 3. r_delta scales strictly as M^(1/3) and delta_h^(-1/3)
        r200 = np.asarray(r_delta(grid, delta_h=200.0))
        r500 = np.asarray(r_delta(grid, delta_h=500.0))
        mh = np.asarray(grid.Mh)
        expected_m_ratio = (mh / mh[0]) ** (1.0 / 3.0)
        npt.assert_allclose(
            r200 / r200[0:1, :],
            np.broadcast_to(expected_m_ratio[:, None], r200.shape),
            rtol=1e-14,
            atol=0.0,
        )
        npt.assert_allclose(r500 / r200, (200.0 / 500.0) ** (1.0 / 3.0), rtol=1e-14)

        # Lagrangian radius also scales strictly as M^(1/3)
        r_lag = np.asarray(lagrangian_radius(grid))
        npt.assert_allclose(r_lag / r_lag[0], expected_m_ratio, rtol=1e-14)


# =============================================================================
# 3. Strict h-invariance (use_little_h=False vs use_little_h=True)
# =============================================================================


class TestLittleHInvariance:
    """Verify exact h-invariance of dimensionless halo quantities and r_h = h * r_phys."""

    def test_little_h_invariance_real_cosmology(self, astro_planck18_bundle):
        cosmo_phys, grid_phys, _, _ = astro_planck18_bundle
        h = float(grid_phys.h)

        cosmo_h = Cosmology(
            cosmo_phys.z, cosmo_phys.k / h, cosmo_phys.Mh * h, use_little_h=True
        )
        grid_h = cosmo_h.to_jax_grid()

        # Radii scale strictly as r_h == r_phys * h
        r_lag_phys = np.asarray(lagrangian_radius(grid_phys))
        r_lag_h = np.asarray(lagrangian_radius(grid_h))
        npt.assert_allclose(r_lag_h, r_lag_phys * h, rtol=1e-13, atol=0.0)

        # Lagrangian sigma_R is strictly h-invariant (independent of halo-structure options)
        sig_phys = np.asarray(sigma_R(r_lag_phys, grid_phys))
        sig_h = np.asarray(sigma_R(r_lag_h, grid_h))
        npt.assert_allclose(sig_h, sig_phys, rtol=1e-12, atol=0.0)

        default_structs: dict[str, tuple] = {}
        # Cover all flag axes (halo_convention, delta_wrt, use_mean_concentration)
        # without redundant Cartesian-product XLA recompilations.
        for halo_convention, delta_wrt, use_mean_c in (
            ("canonical", "mean", False),
            ("canonical", "crit", True),
            ("legacy_dopplercib", "mean", False),
        ):
            if halo_convention == "legacy_dopplercib":
                with pytest.warns(UserWarning, match="legacy_dopplercib"):
                    st_phys = compute_halo_structure(
                        grid_phys,
                        delta_h=200.0,
                        delta_wrt=delta_wrt,
                        use_mean_concentration=use_mean_c,
                        halo_convention=halo_convention,
                    )
                with pytest.warns(UserWarning, match="legacy_dopplercib"):
                    st_h = _compute_halo_structure_jit(
                        grid_h,
                        delta_h=200.0,
                        delta_wrt=delta_wrt,
                        use_mean_concentration=use_mean_c,
                        halo_convention=halo_convention,
                    )
            else:
                st_phys = _compute_halo_structure_jit(
                    grid_phys,
                    delta_h=200.0,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean_c,
                    halo_convention=halo_convention,
                )
                st_h = _compute_halo_structure_jit(
                    grid_h,
                    delta_h=200.0,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean_c,
                    halo_convention=halo_convention,
                )
            if delta_wrt == "mean" and not use_mean_c:
                default_structs[halo_convention] = (st_phys, st_h)

            # Radii: r_h == r_phys * h
            npt.assert_allclose(
                np.asarray(st_h.r_delta),
                np.asarray(st_phys.r_delta) * h,
                rtol=1e-13,
            )
            npt.assert_allclose(
                np.asarray(st_h.r_s),
                np.asarray(st_phys.r_s) * h,
                rtol=1e-12,
            )

            # Dimensionless quantities invariant to < 1e-12
            npt.assert_allclose(
                np.asarray(st_h.nu), np.asarray(st_phys.nu), rtol=1e-12
            )
            npt.assert_allclose(
                np.asarray(st_h.c), np.asarray(st_phys.c), rtol=1e-12
            )
            npt.assert_allclose(
                np.asarray(st_h.b_h), np.asarray(st_phys.b_h), rtol=1e-12
            )

        # Profiles u_nfw, u_exp, u_mixed strictly h-invariant (< 1e-12) for both conventions
        k_phys_3d = grid_phys.k[:, None, None]
        k_h_3d = grid_h.k[:, None, None]
        for halo_convention, trunc_conv, exp_conv in (
            ("canonical", "fixed_rvir", "rocher1d"),
            ("legacy_dopplercib", "legacy_fixed_c", "legacy_density3d"),
        ):
            st_phys, st_h = default_structs[halo_convention]

            for lam_val in (1.0, _ELG_MIXED_PARAMS["lambda_NFW"]):
                u_phys = np.asarray(
                    _u_nfw_jit(
                        k_phys_3d,
                        st_phys.c,
                        st_phys.r_s,
                        lam_val,
                        truncation_convention=trunc_conv,
                    )
                )
                u_h = np.asarray(
                    _u_nfw_jit(
                        k_h_3d,
                        st_h.c,
                        st_h.r_s,
                        lam_val,
                        truncation_convention=trunc_conv,
                    )
                )
                npt.assert_allclose(u_h, u_phys, rtol=1e-12, atol=1e-14)

            u_exp_phys = np.asarray(
                _u_exp_jit(
                    k_phys_3d,
                    st_phys.r_s,
                    _ELG_MIXED_PARAMS["tau_exp"],
                    exp_convention=exp_conv,
                )
            )
            u_exp_h = np.asarray(
                _u_exp_jit(
                    k_h_3d,
                    st_h.r_s,
                    _ELG_MIXED_PARAMS["tau_exp"],
                    exp_convention=exp_conv,
                )
            )
            npt.assert_allclose(u_exp_h, u_exp_phys, rtol=1e-12, atol=1e-14)

            u_mix_phys = np.asarray(
                _u_mixed_jit(
                    k_phys_3d,
                    st_phys.c,
                    st_phys.r_s,
                    _ELG_MIXED_PARAMS["f_exp"],
                    _ELG_MIXED_PARAMS["tau_exp"],
                    _ELG_MIXED_PARAMS["lambda_NFW"],
                    truncation_convention=trunc_conv,
                    exp_convention=exp_conv,
                )
            )
            u_mix_h = np.asarray(
                _u_mixed_jit(
                    k_h_3d,
                    st_h.c,
                    st_h.r_s,
                    _ELG_MIXED_PARAMS["f_exp"],
                    _ELG_MIXED_PARAMS["tau_exp"],
                    _ELG_MIXED_PARAMS["lambda_NFW"],
                    truncation_convention=trunc_conv,
                    exp_convention=exp_conv,
                )
            )
            npt.assert_allclose(u_mix_h, u_mix_phys, rtol=1e-12, atol=1e-14)


# =============================================================================
# 4. Automatic differentiation (jax.grad, jax.hessian), Phase-2, & NaN probes
# =============================================================================


class TestAutodiffAndBoundaryProbes:
    """AD vs central finite differences, Phase-2 cosmology grads, and NaN/Inf stress tests."""

    def test_grad_and_hessian_u_nfw_both_branches_vs_fd(self):
        """Verify jax.grad and jax.hessian of u_nfw w.r.t. (k, c, r_s, lambda_NFW)."""
        # Test points in small-(c*q) branch (<0.5), near-threshold, and large-(c*q) branch (>0.5)
        test_points = [
            np.array([0.08, 6.0, 0.25, 1.0], dtype=np.float64),   # c*q = 0.12 (Taylor)
            np.array([0.22, 6.0, 0.25, 0.8], dtype=np.float64),   # c*q = 0.4125 (Taylor near 0.5)
            np.array([0.35, 6.0, 0.25, 0.8], dtype=np.float64),   # c*q = 0.656 (Si/Ci near 0.5)
            np.array([4.5, 8.5, 0.18, 0.35], dtype=np.float64),   # c*q = 19.67 (Si/Ci)
        ]
        for theta0 in test_points:
            _, g_ad_j, h_ad_j = _u_nfw_vec_val_grad_hess_jit(jnp.asarray(theta0))
            g_ad = np.asarray(g_ad_j)
            h_ad = np.asarray(h_ad_j)
            assert np.all(np.isfinite(g_ad))
            assert np.all(np.isfinite(h_ad))

            g_fd = _central_fd_vector(
                lambda t: float(_u_nfw_vec_val_grad_hess_jit(jnp.asarray(t))[0]),
                theta0,
                eps=1e-6,
            )
            h_fd = _central_fd_hessian_from_grad(
                lambda t: _u_nfw_vec_val_grad_hess_jit(jnp.asarray(t))[1],
                theta0,
                eps=1e-6,
            )

            npt.assert_allclose(g_ad, g_fd, rtol=1e-7, atol=1e-10)
            npt.assert_allclose(h_ad, h_fd, rtol=1e-6, atol=1e-9)

    def test_grad_and_hessian_u_exp_and_u_mixed_vs_fd(self):
        """Verify jax.grad and jax.hessian of u_exp and u_mixed w.r.t. all parameters."""
        # 1. u_exp w.r.t. (k, r_s, tau_exp)
        theta_exp = np.array([1.7, 0.22, 5.2], dtype=np.float64)
        _, g_exp_j, h_exp_j = _u_exp_vec_val_grad_hess_jit(jnp.asarray(theta_exp))
        g_exp_ad = np.asarray(g_exp_j)
        h_exp_ad = np.asarray(h_exp_j)
        g_exp_fd = _central_fd_vector(
            lambda t: float(_u_exp_vec_val_grad_hess_jit(jnp.asarray(t))[0]),
            theta_exp,
            eps=1e-6,
        )
        h_exp_fd = _central_fd_hessian_from_grad(
            lambda t: _u_exp_vec_val_grad_hess_jit(jnp.asarray(t))[1],
            theta_exp,
            eps=1e-6,
        )
        assert np.all(np.isfinite(g_exp_ad)) and np.all(np.isfinite(h_exp_ad))
        npt.assert_allclose(g_exp_ad, g_exp_fd, rtol=1e-7, atol=1e-10)
        npt.assert_allclose(h_exp_ad, h_exp_fd, rtol=1e-6, atol=1e-9)

        # 2. u_mixed w.r.t. (k, c, r_s, f_exp, tau_exp, lambda_NFW)
        theta_mix = np.array(
            [
                1.2,
                7.5,
                0.20,
                _ELG_MIXED_PARAMS["f_exp"],
                _ELG_MIXED_PARAMS["tau_exp"],
                _ELG_MIXED_PARAMS["lambda_NFW"],
            ],
            dtype=np.float64,
        )
        _, g_mix_j, h_mix_j = _u_mixed_vec_val_grad_hess_jit(jnp.asarray(theta_mix))
        g_mix_ad = np.asarray(g_mix_j)
        h_mix_ad = np.asarray(h_mix_j)
        g_mix_fd = _central_fd_vector(
            lambda t: float(_u_mixed_vec_val_grad_hess_jit(jnp.asarray(t))[0]),
            theta_mix,
            eps=1e-6,
        )
        h_mix_fd = _central_fd_hessian_from_grad(
            lambda t: _u_mixed_vec_val_grad_hess_jit(jnp.asarray(t))[1],
            theta_mix,
            eps=1e-6,
        )
        assert np.all(np.isfinite(g_mix_ad)) and np.all(np.isfinite(h_mix_ad))
        npt.assert_allclose(g_mix_ad, g_mix_fd, rtol=1e-7, atol=1e-10)
        npt.assert_allclose(h_mix_ad, h_mix_fd, rtol=1e-6, atol=1e-9)

    def test_grad_and_hessian_evaluate_profile_mixed_wrt_astrophysical_params(self):
        """Differentiate evaluate_profile('mixed', grid, structure, params) w.r.t. (f_exp, tau_exp, lambda_NFW)."""
        grid = _make_synthetic_grid(nk=9, nmh=3, nz=3)
        struct = _compute_halo_structure_jit(grid)
        # Non-uniform positive weights across (Nk, NMh, Nz)
        rng = np.random.default_rng(42)
        weights = jnp.asarray(rng.uniform(0.5, 1.5, size=(grid.Nk, grid.NMh, grid.Nz)))

        def loss_from_vec(vec):
            params = {
                "f_exp": vec[0],
                "tau_exp": vec[1],
                "lambda_NFW": vec[2],
            }
            u = evaluate_profile("mixed", grid, struct, params)
            return jnp.mean(weights * (u**2))

        val_grad_hess = _make_val_grad_hess_jit(loss_from_vec)

        v0 = np.array(_ELG_MIXED_THETA, dtype=np.float64)
        _, g_ad_j, h_ad_j = val_grad_hess(jnp.asarray(v0))
        g_ad = np.asarray(g_ad_j)
        h_ad = np.asarray(h_ad_j)
        g_fd = _central_fd_vector(
            lambda v: float(val_grad_hess(jnp.asarray(v))[0]), v0, eps=1e-6
        )
        h_fd = _central_fd_hessian_from_grad(
            lambda v: val_grad_hess(jnp.asarray(v))[1], v0, eps=1e-6
        )

        assert np.all(np.isfinite(g_ad)) and np.all(np.isfinite(h_ad))
        assert np.all(np.abs(g_ad) > 0.0)
        npt.assert_allclose(g_ad, g_fd, rtol=1e-7, atol=1e-10)
        npt.assert_allclose(h_ad, h_fd, rtol=1e-6, atol=1e-9)

    def test_grad_tophat_window_and_tinker10_bias_vs_fd(self):
        # 1. tophat_window 1st & 2nd derivatives at x=0, Taylor interior, and trig regime
        # Analytic at x=0: W'(0) = 0, W''(0) = -1/5
        _, d1_0, d2_0, _ = _tophat_jet3_jit(jnp.float64(0.0))
        npt.assert_allclose(float(d1_0), 0.0, atol=1e-15)
        npt.assert_allclose(float(d2_0), -0.2, rtol=1e-14, atol=1e-15)

        for x_val in (0.15, 0.85, 1.15, 2.5, 12.0):
            _, g1_ad_j, g2_ad_j, _ = _tophat_jet3_jit(jnp.float64(x_val))
            g1_ad = float(g1_ad_j)
            g2_ad = float(g2_ad_j)
            g1_fd = _central_fd_scalar(
                lambda t: float(_tophat_jet3_jit(jnp.float64(t))[0]), x_val, 1e-6
            )
            # Central FD of verified d1_w avoids O(eps_mach / eps^2) roundoff at W''(2.5)~1e-4
            g2_fd = _central_fd_scalar(
                lambda t: float(_tophat_jet3_jit(jnp.float64(t))[1]), x_val, 1e-6
            )
            npt.assert_allclose(g1_ad, g1_fd, rtol=1e-7, atol=1e-10)
            npt.assert_allclose(g2_ad, g2_fd, rtol=1e-6, atol=1e-9)

        # 2. tinker10_bias w.r.t. nu and Om_z (delta_wrt="crit")
        t0 = np.array([1.8, 0.45], dtype=np.float64)
        _, gb_j, hb_j = _tinker10_crit_200_val_grad_hess_jit(jnp.asarray(t0))
        gb_ad = np.asarray(gb_j)
        hb_ad = np.asarray(hb_j)
        gb_fd = _central_fd_vector(
            lambda t: float(_tinker10_crit_200_val_grad_hess_jit(jnp.asarray(t))[0]),
            t0,
            eps=1e-6,
        )
        hb_fd = _central_fd_hessian_from_grad(
            lambda t: _tinker10_crit_200_val_grad_hess_jit(jnp.asarray(t))[1],
            t0,
            eps=1e-6,
        )
        npt.assert_allclose(gb_ad, gb_fd, rtol=1e-7, atol=1e-10)
        npt.assert_allclose(hb_ad, hb_fd, rtol=1e-6, atol=1e-9)

    def test_phase2_grad_compute_halo_structure_wrt_pk_grid_and_rho_crit(self):
        """Phase-2 readiness: jax.grad of compute_halo_structure w.r.t. pk_grid and rho_crit."""
        grid = _make_synthetic_grid(nk=9, nmh=3, nz=3)

        def _replace_grid(g: CosmologyGrid, pk_grid, rho_crit) -> CosmologyGrid:
            return CosmologyGrid(
                z=g.z,
                k=g.k,
                Mh=g.Mh,
                log10Mh=g.log10Mh,
                chi=g.chi,
                dchi_dz=g.dchi_dz,
                Hz=g.Hz,
                geom_factor=g.geom_factor,
                H0=g.H0,
                h=g.h,
                Om0=g.Om0,
                Ode0=g.Ode0,
                Ob_z=g.Ob_z,
                Om_z=g.Om_z,
                rho_crit=rho_crit,
                mean_density0=g.mean_density0,
                pk_grid=pk_grid,
                dlnpk_dlnk=g.dlnpk_dlnk,
                hmf_grid=g.hmf_grid,
                w_log10Mh=g.w_log10Mh,
                w_z=g.w_z,
                w_lnk=g.w_lnk,
                use_little_h=g.use_little_h,
                c_km_s=g.c_km_s,
            )

        def structure_loss(g: CosmologyGrid):
            st = compute_halo_structure(g, delta_h=200.0, delta_wrt="crit")
            u = evaluate_profile("mixed", g, st, _ELG_MIXED_PARAMS)
            return (
                jnp.mean(st.r_delta)
                + jnp.mean(st.c)
                + jnp.mean(st.r_s)
                + jnp.mean(st.nu)
                + jnp.mean(st.b_h)
                + jnp.mean(u**2)
            )

        # 1. Full pytree differentiation jax.grad(structure_loss)(grid)
        val_and_grad = jax.jit(jax.value_and_grad(structure_loss))
        _, grid_grad = val_and_grad(grid)
        assert isinstance(grid_grad, CosmologyGrid)
        for leaf in jax.tree_util.tree_leaves(grid_grad):
            assert jnp.all(jnp.isfinite(leaf))

        g_pk_ad = np.asarray(grid_grad.pk_grid)
        g_rho_ad = np.asarray(grid_grad.rho_crit)
        assert float(np.linalg.norm(g_pk_ad)) > 0.0
        assert float(np.linalg.norm(g_rho_ad)) > 0.0
        assert float(np.linalg.norm(np.asarray(grid_grad.mean_density0))) > 0.0
        assert float(np.linalg.norm(np.asarray(grid_grad.Om_z))) > 0.0

        # 2. Exact elementwise central finite-difference verification for rho_crit
        def loss_rho(rho_vec):
            return float(
                val_and_grad(_replace_grid(grid, grid.pk_grid, jnp.asarray(rho_vec)))[0]
            )

        g_rho_fd = _central_fd_vector(
            loss_rho, np.asarray(grid.rho_crit), eps=1e-6
        )
        npt.assert_allclose(g_rho_ad, g_rho_fd, rtol=1e-7, atol=1e-12)

        # 3. Directional & representative elementwise FD verification for pk_grid
        pk0 = np.asarray(grid.pk_grid)
        rng = np.random.default_rng(123)
        direction = rng.normal(size=pk0.shape) * np.maximum(np.abs(pk0), 1.0)

        def loss_pk_dir(alpha: float) -> float:
            pk_pert = jnp.asarray(pk0 + alpha * direction)
            return float(
                val_and_grad(_replace_grid(grid, pk_pert, grid.rho_crit))[0]
            )

        dir_ad = float(np.sum(g_pk_ad * direction))
        dir_fd = _central_fd_scalar(loss_pk_dir, 0.0, eps=1e-7)
        npt.assert_allclose(dir_ad, dir_fd, rtol=1e-7, atol=1e-12)

        # Also check individual (ik, iz) entries of d(loss)/d(pk_grid).
        # At (0, 0), k[0]^3 * P is ~1e-6 so |g_pk_ad| ~ 7e-11 relative to loss ~ 20;
        # use a larger FD step there to avoid float64 subtraction cancellation.
        for ik, iz, eps_ij, rtol_ij in (
            (0, 0, 1e-3, 1e-4),
            (3, 0, 1e-6, 1e-6),
            (6, 1, 1e-6, 1e-6),
            (8, 2, 1e-6, 1e-6),
        ):
            step = eps_ij * max(abs(float(pk0[ik, iz])), 1.0)
            pk_p = pk0.copy()
            pk_m = pk0.copy()
            pk_p[ik, iz] += step
            pk_m[ik, iz] -= step
            fd_ij = (
                float(val_and_grad(_replace_grid(grid, jnp.asarray(pk_p), grid.rho_crit))[0])
                - float(val_and_grad(_replace_grid(grid, jnp.asarray(pk_m), grid.rho_crit))[0])
            ) / (2.0 * step)
            npt.assert_allclose(g_pk_ad[ik, iz], fd_ij, rtol=rtol_ij, atol=1e-12)

    def test_boundary_nan_inf_probes_values_and_gradients(self):
        """Zero NaNs or Infs in values AND gradients across all hazardous boundaries."""
        # 1. tophat_window at rk = 0, tiny, threshold 1.0, huge
        rk_probes = (0.0, 1e-15, 1e-10, 1e-6, 1.0 - 1e-12, 1.0, 1.0 + 1e-12, 1e4)
        for rk in rk_probes:
            w_val, w_g1, w_g2, _ = _tophat_jet3_jit(jnp.float64(rk))
            assert jnp.isfinite(w_val)
            assert jnp.isfinite(w_g1)
            assert jnp.isfinite(w_g2)

        # 2. u_nfw at k=0, tiny q=1e-10, large q=1e3, small c=0.1, large c=100.0
        rs_unit = 1.0
        nfw_cases = [
            # (k, c, r_s, lambda_NFW)
            (0.0, 5.0, 0.2, 1.0),
            (0.0, 0.1, 0.2, 1.0),
            (0.0, 100.0, 0.2, 1.0),
            (1e-10, 0.1, rs_unit, 1.0),
            (1e-10, 5.0, rs_unit, 1.0),
            (1e-10, 100.0, rs_unit, 1.0),
            (0.5 / 0.1, 0.1, rs_unit, 1.0),    # exact c*q = 0.5 at small c
            (0.5 / 100.0, 100.0, rs_unit, 1.0),  # exact c*q = 0.5 at large c
            (1e3, 0.1, rs_unit, 1.0),
            (1e3, 5.0, rs_unit, 1.0),
            (1e3, 100.0, rs_unit, 1.0),
            (1e3, 10.0, 0.2, 0.08534324),
        ]
        for k_v, c_v, rs_v, lam_v in nfw_cases:
            theta = jnp.array([k_v, c_v, rs_v, lam_v], dtype=jnp.float64)
            val, grads, hess = _u_nfw_vec_val_grad_hess_jit(theta)
            assert jnp.isfinite(val), f"Non-finite u_nfw value at {(k_v, c_v, rs_v, lam_v)}"
            for idx in range(4):
                assert jnp.isfinite(grads[idx]), (
                    f"Non-finite u_nfw grad[{idx}] at {(k_v, c_v, rs_v, lam_v)}"
                )
            assert jnp.all(jnp.isfinite(hess)), (
                f"Non-finite u_nfw Hessian at {(k_v, c_v, rs_v, lam_v)}"
            )

        # 3. u_mixed at f_exp = 0.0 and f_exp = 1.0 across k = 0, tiny q, large q, small/large c
        for f_val in (0.0, 1.0):
            for k_v, c_v in (
                (0.0, 5.0),
                (1e-10, 0.1),
                (1e-10, 100.0),
                (1.0, 5.0),
                (1e3, 0.1),
                (1e3, 100.0),
            ):
                theta = jnp.array([k_v, c_v, 1.0, f_val, 5.2, 0.3], dtype=jnp.float64)
                val, grads, _ = _u_mixed_vec_val_grad_hess_jit(theta)
                assert jnp.isfinite(val), f"Non-finite u_mixed at f={f_val}, k={k_v}, c={c_v}"
                for idx in range(6):
                    assert jnp.isfinite(grads[idx]), (
                        f"Non-finite u_mixed grad[{idx}] at f={f_val}, k={k_v}, c={c_v}"
                    )

        # 4. u_exp at k = 0, tiny q, large q
        for k_v in (0.0, 1e-10, 1e3):
            theta = jnp.array([k_v, 1.0, 5.2], dtype=jnp.float64)
            val, grads, _ = _u_exp_vec_val_grad_hess_jit(theta)
            assert jnp.isfinite(val)
            assert jnp.all(jnp.isfinite(grads))

    def test_tophat_window_extreme_asymptotics_ad_and_nan(self):
        """Verify tophat_window W(inf)==0, finite 1st/2nd/3rd AD at huge x, and NaN preservation."""
        # Exact W(+/-inf) == 0.0
        assert float(_tophat_jet3_jit(jnp.float64(math.inf))[0]) == 0.0
        assert float(_tophat_jet3_jit(jnp.float64(-math.inf))[0]) == 0.0

        # Finite values and 1st/2nd/3rd AD at x = 1e105, 1e200, 1e308, inf
        for x_val in (1e105, 1e200, 1e308, math.inf, -math.inf):
            xj = jnp.float64(x_val)
            vals = [float(v) for v in _tophat_jet3_jit(xj)]
            assert all(math.isfinite(v) for v in vals), f"Non-finite at x={x_val}: {vals}"
            if abs(x_val) >= 1e150:
                assert vals == [0.0, 0.0, 0.0, 0.0]

        # NaN preservation (never silently swallowed to 0.0)
        x_nan = jnp.float64(math.nan)
        for v in _tophat_jet3_jit(x_nan):
            assert math.isnan(float(v))

    def test_u_nfw_cancellation_free_asymptotics_tiny_c_and_inf(self):
        """Regression tests for large-q/small-c cancellation, tiny c=1e-200, and k=inf."""
        one_j = jnp.float64(1.0)

        # 1. Small-c, large-q cancellation regime: (q=600, c=1e-3) and (q=1e6, c=1e-6)
        #    Compare against direct scaled radial quadrature int_0^1 [t/(1+ct)^2] sinc(cqt) dt / denom
        for q_val, c_val, dk, dc in (
            (600.0, 1e-3, 1e-3, 1e-9),
            (1e6, 1e-6, 1.0, 1e-12),
        ):
            cq = c_val * q_val
            num_ref, _ = scipy_quad(
                lambda t, cv=c_val, cqv=cq: (t / ((1.0 + cv * t) ** 2))
                * (1.0 if cqv * t == 0.0 else math.sin(cqv * t) / (cqv * t)),
                0.0,
                1.0,
                epsabs=1e-14,
                epsrel=1e-13,
            )
            den_ref, _ = scipy_quad(
                lambda t, cv=c_val: t / ((1.0 + cv * t) ** 2),
                0.0,
                1.0,
                epsabs=1e-14,
                epsrel=1e-13,
            )
            u_ref = num_ref / den_ref

            qj, cj = jnp.float64(q_val), jnp.float64(c_val)
            u_val, gk_ad, g2k_ad, g3k_ad = (
                float(v) for v in _u_nfw_k_jet3_jit(qj, cj, one_j, one_j)
            )
            gc_ad = float(
                _u_nfw_vec_val_grad_hess_jit(
                    jnp.array([q_val, c_val, 1.0, 1.0], dtype=jnp.float64)
                )[1][1]
            )

            assert all(math.isfinite(v) for v in (u_val, gk_ad, gc_ad, g2k_ad, g3k_ad))
            npt.assert_allclose(u_val, u_ref, rtol=1e-13, atol=1e-15)

            gk_fd = _central_fd_scalar(
                lambda t, c_fixed=cj: float(
                    _u_nfw_k_jet3_jit(jnp.float64(t), c_fixed, one_j, one_j)[0]
                ),
                q_val,
                dk,
            )
            gc_fd = _central_fd_scalar(
                lambda t, q_fixed=qj: float(
                    _u_nfw_k_jet3_jit(q_fixed, jnp.float64(t), one_j, one_j)[0]
                ),
                c_val,
                dc,
            )
            npt.assert_allclose(gk_ad, gk_fd, rtol=1e-7, atol=1e-14)
            npt.assert_allclose(gc_ad, gc_fd, rtol=1e-7, atol=1e-10)

        # 2. Extreme large-q, moderate-c regime: (q=1e6, c=5.0) and (q=1e16, c=5.0)
        #    Compare against independent 2-term integration-by-parts asymptotic oracle
        #    and analytic leading k-derivative.
        for q_val, c_val, rtol_val, rtol_gk in (
            (1e6, 5.0, 1e-10, 1e-4),
            (1e16, 5.0, 1e-14, 1e-13),
        ):
            mc = math.log1p(c_val) - c_val / (1.0 + c_val)
            cq = c_val * q_val
            t2 = (
                2.0 * (math.sin(0.5 * cq) ** 2)
                + (c_val * (2.0 + c_val) / ((1.0 + c_val) ** 2)) * math.cos(cq)
            ) / (q_val * q_val)
            t3 = -2.0 * math.sin(cq) / (((1.0 + c_val) ** 3) * (q_val**3))
            u_ref = (t2 + t3) / mc
            gk_lead = (c_val / (((1.0 + c_val) ** 2) * mc * q_val * q_val)) * math.sin(cq)

            qj, cj = jnp.float64(q_val), jnp.float64(c_val)
            u_val, gk_ad, g2k_ad, g3k_ad = (
                float(v) for v in _u_nfw_k_jet3_jit(qj, cj, one_j, one_j)
            )
            gc_ad = float(
                _u_nfw_vec_val_grad_hess_jit(
                    jnp.array([q_val, c_val, 1.0, 1.0], dtype=jnp.float64)
                )[1][1]
            )

            assert all(math.isfinite(v) for v in (u_val, gk_ad, gc_ad, g2k_ad, g3k_ad))
            npt.assert_allclose(u_val, u_ref, rtol=rtol_val, atol=0.0)
            npt.assert_allclose(gk_ad, gk_lead, rtol=rtol_gk, atol=0.0)

        # 3. Tiny c = 1e-200 at k = 0 gives exact 1.0 without NaN (and finite k-derivatives)
        q0, c_tiny = jnp.float64(0.0), jnp.float64(1e-200)
        u0, g1_0, g2_0, g3_0 = (
            float(v) for v in _u_nfw_k_jet3_jit(q0, c_tiny, one_j, one_j)
        )
        assert u0 == 1.0
        for g_val in (g1_0, g2_0, g3_0):
            assert math.isfinite(g_val) and g_val == 0.0

        # 4. k = +/-inf gives exact 0.0 with exact finite 0.0 1st/2nd/3rd k-derivatives
        c5 = jnp.float64(5.0)
        for k_inf in (math.inf, -math.inf):
            ki = jnp.float64(k_inf)
            ui, g1_i, g2_i, g3_i = (
                float(v) for v in _u_nfw_k_jet3_jit(ki, c5, one_j, one_j)
            )
            assert ui == 0.0
            for g_val in (g1_i, g2_i, g3_i):
                assert math.isfinite(g_val) and g_val == 0.0

    def test_u_exp_and_u_mixed_extreme_ad_and_boundary_masking(self):
        """Verify finite 1st/2nd/3rd AD for u_exp & u_mixed at huge/inf k and clean f_exp in {0, 1}."""
        one_j = jnp.float64(1.0)
        five_j = jnp.float64(5.0)
        tau_52 = jnp.float64(5.2)

        # 1. u_exp at k = 1e110, 1e155, 1e300, inf (both conventions)
        for conv in ("rocher1d", "legacy_density3d"):
            for k_val in (1e110, 1e155, 1e300, math.inf, -math.inf):
                kj = jnp.float64(k_val)
                vals = [
                    float(v)
                    for v in _u_exp_k_jet3_jit(
                        kj, one_j, tau_52, exp_convention=conv
                    )
                ]
                assert all(math.isfinite(v) for v in vals), (
                    f"Non-finite u_exp({conv}) at k={k_val}: {vals}"
                )
                if math.isinf(k_val):
                    assert vals == [0.0, 0.0, 0.0, 0.0]

        # 2. u_mixed at interior f_exp across k = 1e110, 1e155, inf
        f_elg = jnp.float64(_ELG_MIXED_PARAMS["f_exp"])
        tau_elg = jnp.float64(_ELG_MIXED_PARAMS["tau_exp"])
        lam_elg = jnp.float64(_ELG_MIXED_PARAMS["lambda_NFW"])
        for k_val in (1e110, 1e155, math.inf):
            kj = jnp.float64(k_val)
            m_val, m_g1k, _, m_g2k, m_g3k = (
                float(v)
                for v in _u_mixed_k_jet3_and_df_jit(
                    kj, five_j, one_j, f_elg, tau_elg, lam_elg
                )
            )
            vals = [m_val, m_g1k, m_g2k, m_g3k]
            assert all(math.isfinite(v) for v in vals), f"Non-finite u_mixed at k={k_val}: {vals}"
            if math.isinf(k_val):
                assert vals == [0.0, 0.0, 0.0, 0.0]

        # 3. u_mixed at boundary f_exp in {0.0, 1.0} and k in {1e160, inf}: zero NaN leakage
        lam_03 = jnp.float64(0.3)
        for f_val in (0.0, 1.0):
            fj = jnp.float64(f_val)
            for k_val in (1e160, math.inf):
                kj = jnp.float64(k_val)
                vals = [
                    float(v)
                    for v in _u_mixed_k_jet3_and_df_jit(
                        kj, five_j, one_j, fj, tau_52, lam_03
                    )
                ]
                assert all(math.isfinite(v) for v in vals), (
                    f"NaN/Inf leakage in u_mixed at f_exp={f_val}, k={k_val}: {vals}"
                )
                if math.isinf(k_val):
                    assert vals[0] == 0.0
                elif f_val == 0.0:
                    # u_nfw(k=1e160) ~ O(1/q^2) ~ 1e-321: either 0.0 or subnormal under IEEE gradual underflow
                    assert abs(vals[0]) <= 1e-300
                else:
                    # Canonical rocher1d: arctan(x)/x ~ pi/(2x) is normal float64 at x=5.2e160
                    npt.assert_allclose(
                        vals[0], 0.5 * math.pi / (5.2 * k_val), rtol=1e-14, atol=0.0
                    )

    def test_u_mixed_exact_endpoint_values_and_derivatives_b1_regression(self):
        """Blocking B1 regression: exact endpoint values and fwd/rev AD at f_exp in {0, 1}.

        Verifies for BOTH canonical (fixed_rvir, rocher1d) and legacy
        (legacy_fixed_c, legacy_density3d) conventions that at f_exp = 0.0 and
        f_exp = 1.0:
        - u_mixed(f=0) == u_nfw and u_mixed(f=1) == u_exp,
        - BOTH reverse-mode (jax.grad) and forward-mode (jax.jacfwd & jax.jvp)
          du_mixed / df_exp == u_exp - u_nfw to < 1e-14 with exact sign,
        - du_mixed / dtau_exp == 0.0 at f_exp = 0.0 (and == du_exp / dtau_exp at f_exp = 1.0),
        - du_mixed / dlambda_NFW == 0.0 at f_exp = 1.0 (and == du_nfw / dlambda_NFW at f_exp = 0.0).
        """
        conventions = (
            ("fixed_rvir", "rocher1d"),
            ("legacy_fixed_c", "legacy_density3d"),
        )
        # Cover both u_exp < u_nfw (extended exp, tau_exp > 1) and u_exp > u_nfw
        # (compact exp, small tau_exp & small lambda_NFW) so BOTH signs of
        # du_mixed / df_exp are verified in both canonical and legacy conventions.
        cases = (
            # (k, c, r_s, tau_exp, lambda_NFW)
            (0.8, 7.5, 0.25, 6.14, 0.67),
            (1.5, 8.0, 0.25, 0.25, 0.2),
            (12.0, 5.0, 0.20, 1.2, 0.5),
            (0.15, 6.0, 0.25, 5.2, 0.35),
        )

        for trunc_conv, exp_conv in conventions:
            signs_seen: set[int] = set()
            for k_v, c_v, rs_v, tau_v, lam_v in cases:
                kj = jnp.float64(k_v)
                cj = jnp.float64(c_v)
                rsj = jnp.float64(rs_v)
                tauj = jnp.float64(tau_v)
                lamj = jnp.float64(lam_v)

                unfw_j, (_, _, _, dunfw_dlam_j) = _u_nfw_val_and_grad_all_jit(
                    kj, cj, rsj, lamj, truncation_convention=trunc_conv
                )
                uexp_j, (_, _, duexp_dtau_j) = _u_exp_val_and_grad_all_jit(
                    kj, rsj, tauj, exp_convention=exp_conv
                )
                unfw_val = float(unfw_j)
                uexp_val = float(uexp_j)
                expected_df = uexp_val - unfw_val
                assert abs(expected_df) > 1e-3, (
                    f"Degenerate test case u_exp ~= u_nfw for {(trunc_conv, exp_conv, k_v)}"
                )
                signs_seen.add(1 if expected_df > 0.0 else -1)

                for f_val in (0.0, 1.0):
                    val_j, g_rev_j, g_fwd_j = _u_mixed_params_rev_fwd_jit(
                        kj,
                        cj,
                        rsj,
                        jnp.float64(f_val),
                        tauj,
                        lamj,
                        truncation_convention=trunc_conv,
                        exp_convention=exp_conv,
                    )
                    val = float(val_j)
                    g_rev = np.asarray(g_rev_j, dtype=np.float64)
                    g_fwd = np.asarray(g_fwd_j, dtype=np.float64)

                    assert math.isfinite(val)
                    assert np.all(np.isfinite(g_rev)) and np.all(np.isfinite(g_fwd))

                    # Exact endpoint values
                    expected_val = unfw_val if f_val == 0.0 else uexp_val
                    npt.assert_allclose(val, expected_val, rtol=1e-15, atol=1e-15)

                    # Exact du_mixed / df_exp == u_exp - u_nfw (both reverse & forward) + exact sign
                    for df_got in (g_rev[0], g_fwd[0]):
                        assert math.copysign(1.0, df_got) == math.copysign(1.0, expected_df)
                        npt.assert_allclose(df_got, expected_df, rtol=1e-14, atol=1e-14)

                    # Exact inactive-component zero derivatives and active-component equality
                    if f_val == 0.0:
                        assert g_rev[1] == 0.0 and g_fwd[1] == 0.0
                        npt.assert_allclose(
                            g_rev[2], float(dunfw_dlam_j), rtol=1e-14, atol=1e-15
                        )
                        npt.assert_allclose(
                            g_fwd[2], float(dunfw_dlam_j), rtol=1e-14, atol=1e-15
                        )
                    else:
                        assert g_rev[2] == 0.0 and g_fwd[2] == 0.0
                        npt.assert_allclose(
                            g_rev[1], float(duexp_dtau_j), rtol=1e-14, atol=1e-15
                        )
                        npt.assert_allclose(
                            g_fwd[1], float(duexp_dtau_j), rtol=1e-14, atol=1e-15
                        )

            # Confirm both negative and positive (u_exp - u_nfw) signs were tested
            assert signs_seen == {-1, 1}, (
                f"Expected both signs of (u_exp - u_nfw) for {(trunc_conv, exp_conv)}, got {signs_seen}"
            )

    def test_inf_k_reverse_mode_vjp_strictly_zero_all_arguments(self):
        """Numerics I1: reverse-mode VJP at k = +/-inf is strictly 0.0 w.r.t. ALL arguments."""
        cj = jnp.float64(6.5)
        rsj = jnp.float64(0.22)
        lamj = jnp.float64(0.67)
        tauj = jnp.float64(6.14)

        for k_inf in (math.inf, -math.inf):
            kj = jnp.float64(k_inf)

            # 1. u_nfw w.r.t. (k, c, r_s, lambda_NFW) in BOTH truncation conventions
            for trunc_conv in ("fixed_rvir", "legacy_fixed_c"):
                val_n, grads_n = _u_nfw_val_and_grad_all_jit(
                    kj, cj, rsj, lamj, truncation_convention=trunc_conv
                )
                assert float(val_n) == 0.0
                for idx, g_arg in enumerate(grads_n):
                    gv = float(g_arg)
                    assert math.isfinite(gv) and gv == 0.0, (
                        f"u_nfw({trunc_conv}) grad[{idx}] at k={k_inf} was {gv}, expected 0.0"
                    )

            # 2. u_exp w.r.t. (k, r_s, tau_exp) in BOTH exp conventions
            for exp_conv in ("rocher1d", "legacy_density3d"):
                val_e, grads_e = _u_exp_val_and_grad_all_jit(
                    kj, rsj, tauj, exp_convention=exp_conv
                )
                assert float(val_e) == 0.0
                for idx, g_arg in enumerate(grads_e):
                    gv = float(g_arg)
                    assert math.isfinite(gv) and gv == 0.0, (
                        f"u_exp({exp_conv}) grad[{idx}] at k={k_inf} was {gv}, expected 0.0"
                    )

            # 3. u_mixed w.r.t. (f_exp, tau_exp, lambda_NFW) at f_exp in {0, 0.58, 1}
            for trunc_conv, exp_conv in (
                ("fixed_rvir", "rocher1d"),
                ("legacy_fixed_c", "legacy_density3d"),
            ):
                for f_val in (0.0, 0.58, 1.0):
                    val_m, g_rev_m, g_fwd_m = _u_mixed_params_rev_fwd_jit(
                        kj,
                        cj,
                        rsj,
                        jnp.float64(f_val),
                        tauj,
                        lamj,
                        truncation_convention=trunc_conv,
                        exp_convention=exp_conv,
                    )
                    assert float(val_m) == 0.0
                    assert np.all(np.asarray(g_rev_m) == 0.0)
                    assert np.all(np.asarray(g_fwd_m) == 0.0)

    def test_sigma_R_nan_propagation_and_zero_pk_grad(self):
        """Verify sigma_R propagates NaN in pk_grid and returns 0.0 with 0.0 grad for pk_grid=0."""
        grid = _make_synthetic_grid(nk=9, nmh=3, nz=3)
        rad = lagrangian_radius(grid)

        def _grid_with_pk(g: CosmologyGrid, pk: jnp.ndarray) -> CosmologyGrid:
            return CosmologyGrid(
                z=g.z,
                k=g.k,
                Mh=g.Mh,
                log10Mh=g.log10Mh,
                chi=g.chi,
                dchi_dz=g.dchi_dz,
                Hz=g.Hz,
                geom_factor=g.geom_factor,
                H0=g.H0,
                h=g.h,
                Om0=g.Om0,
                Ode0=g.Ode0,
                Ob_z=g.Ob_z,
                Om_z=g.Om_z,
                rho_crit=g.rho_crit,
                mean_density0=g.mean_density0,
                pk_grid=pk,
                dlnpk_dlnk=g.dlnpk_dlnk,
                hmf_grid=g.hmf_grid,
                w_log10Mh=g.w_log10Mh,
                w_z=g.w_z,
                w_lnk=g.w_lnk,
                use_little_h=g.use_little_h,
                c_km_s=g.c_km_s,
            )

        # 1. NaN in pk_grid column iz=1 must propagate NaN (not silently clamp to 0.0)
        pk_nan = grid.pk_grid.at[3, 1].set(jnp.nan)
        sig_nan = np.asarray(_sigma_R_jit(rad, _grid_with_pk(grid, pk_nan)))
        assert np.all(np.isnan(sig_nan[:, 1]))
        assert np.all(np.isfinite(sig_nan[:, 0]))

        # 2. pk_grid = 0 gives exact 0.0 with finite 0.0 gradients w.r.t. pk_grid and radius
        pk_zero = jnp.zeros_like(grid.pk_grid)
        sig_zero = np.asarray(_sigma_R_jit(rad, _grid_with_pk(grid, pk_zero)))
        npt.assert_array_equal(sig_zero, np.zeros_like(sig_zero))

        g_pk, g_rad = jax.jit(
            jax.grad(
                lambda pk, r: jnp.sum(sigma_R(r, _grid_with_pk(grid, pk))),
                argnums=(0, 1),
            )
        )(pk_zero, rad)
        assert jnp.all(jnp.isfinite(g_pk)) and jnp.all(g_pk == 0.0)
        assert jnp.all(jnp.isfinite(g_rad)) and jnp.all(g_rad == 0.0)

    def test_tinker10_bias_extreme_regimes_values_and_gradients(self):
        """Verify finite values and 1st/2nd gradients in extreme tinker10_bias regimes."""
        # 1a. Forward value at nu = 1e-300 with delta_h = 50.0 (a < 0):
        #     sigmoid guard eliminates inf/inf = NaN in b(nu); at nu -> 0 with a < 0,
        #     frac_term -> 1 so b -> 1 - A.
        y50 = math.log10(50.0)
        a_coef_50 = 1.0 + 0.24 * y50 * math.exp(-((4.0 / y50) ** 4))
        v_ultra_low = float(
            _tinker10_bias_jit(jnp.float64(1e-300), delta_h=50.0, delta_wrt="mean")
        )
        assert math.isfinite(v_ultra_low)
        npt.assert_allclose(v_ultra_low, 1.0 - a_coef_50, rtol=1e-12, atol=1e-13)

        # 1b. Value and 1st/2nd AD at nu = 1e-50 with delta_h = 50.0 (49 dex below
        #     physical halos, where 1/nu^2 = 1e100 and the true analytical d^2b/dnu^2
        #     is representable in IEEE float64 across JAX 0.6.2-0.12.1).
        v_low, g1_low, g2_low = (
            float(v) for v in _tinker10_mean_jet2_jit(jnp.float64(1e-50), 50.0)
        )
        assert all(math.isfinite(v) for v in (v_low, g1_low, g2_low))
        assert abs(v_low - (1.0 - a_coef_50)) < 1e-6

        # 2. nu = 1e100 with delta_h = 1e10: no overflow in frac_term
        v_hi, g1_hi, g2_hi = (
            float(v) for v in _tinker10_mean_jet2_jit(jnp.float64(1e100), 1e10)
        )
        assert all(math.isfinite(v) for v in (v_hi, g1_hi, g2_hi))
        assert v_hi > 0.0 and g1_hi > 0.0

        # 3. delta = 1.0 (Om_z == delta_h under delta_wrt="crit", y = log10(1) = 0):
        #    y == 0 guard prevents 4/0 NaN gradient w.r.t. Om_z
        t_d1 = np.array([1.5, 200.0], dtype=np.float64)
        v_d1_j, g_d1_j, h_d1_j = _tinker10_crit_200_val_grad_hess_jit(jnp.asarray(t_d1))
        v_d1 = float(v_d1_j)
        g_d1 = np.asarray(g_d1_j)
        h_d1 = np.asarray(h_d1_j)
        assert math.isfinite(v_d1)
        assert np.all(np.isfinite(g_d1))
        assert np.all(np.isfinite(h_d1))

        g_d1_fd = _central_fd_vector(
            lambda t: float(_tinker10_crit_200_val_grad_hess_jit(jnp.asarray(t))[0]),
            t_d1,
            eps=1e-6,
        )
        npt.assert_allclose(g_d1, g_d1_fd, rtol=1e-7, atol=1e-10)
