"""Physics, numerical, and AD verification tests for the repo-wide unit,
massive-neutrino, and comoving/proper consistency contract.

Verifies non-tautological physical, external (Astropy, CAMB), and exact
analytic oracles on branch ``feat/unit-consistency-contract``:

1. Cross-module ``use_little_h=True`` vs. ``use_little_h=False`` machine-
   precision invariance (``rtol <= 1e-12``) on real Astropy ``Planck18``
   (``sum m_nu = 0.06 eV``) and ``preset="planck18_massless"`` across
   ``CosmologyGrid``, ``galCIB.halo``, and ``galCIB.physics.galaxy``.
2. Comoving vs. proper coordinate algebraic identities and independent
   Friedmann background verification against Astropy ``Planck18`` and CAMB.
3. Massive-neutrino (``sum m_nu = 0.06 eV``) vs. massless physics oracles
   for ``baryon_fraction(use_cb=True/False)`` and exact ``E(z) = H(z) / H0``
   versus flat matter+Lambda.
4. Lensing / magnification kernel ``W_mu(z)`` and Limber ``C_mumu(ell)``
   ``h``-invariance oracle using ``grid.H0_over_c_grid`` (contrasted against
   legacy ``galCIB.survey.window.compute_Wmu``'s ``h^2`` / ``h^4`` bias).
5. Phase-2 automatic differentiation (``jax.grad``, ``jax.jvp``,
   ``jax.hessian``) vs. exact analytic derivatives and central finite
   differences across ``(H0, Hz, z, Ocb_z, Om_z, Ob_z, Mh, chi)`` on both
   ``use_little_h=False`` and ``use_little_h=True``, plus reverse-mode VJP
   boundary/NaN isolation on ``baryon_fraction``.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import camb
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from astropy import units as u
from astropy.cosmology import Flatw0waCDM, Planck18

from galCIB.cib.utils import _compute_BAR_grid as legacy_compute_BAR_grid
from galCIB.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import (
    MIXED_PROFILE_SPEC,
    compute_halo_structure,
    lagrangian_radius,
    mixed_profile,
    nfw_profile,
    peak_height_nu,
    r_delta,
    sigma_R,
    sigma_R_and_dln_sigma_dlnM,
    tinker08_hmf,
)
from galCIB.numerics import enable_x64
from galCIB.numerics.quadrature import simpson_integrate, simpson_weights
from galCIB.physics.galaxy import (
    HOD_REGISTRY,
    comoving_volume_per_z_deg2,
    evaluate_hod,
    galaxy_summary,
    normalize_occupation_to_dndz,
)
from galCIB.survey.window import compute_Wmu as legacy_compute_Wmu

enable_x64()


# -----------------------------------------------------------------------------
# Shared real-CAMB paired fixtures (use_little_h=False vs. use_little_h=True)
# -----------------------------------------------------------------------------

_ZS_PAIR = np.array([0.2, 0.5, 0.9, 1.4, 2.2], dtype=np.float64)
_KS_PHYS = np.geomspace(1.0e-3, 10.0, 81)
# dlog10Mh = 5 / 120 = 0.0417 dex <= 0.05 dex (resolves steep mHMQ edge cleanly)
_MH_PHYS = np.geomspace(1.0e10, 1.0e15, 121)


def _build_cosmo_pair(
    *,
    preset: str | None,
) -> tuple[Cosmology, Cosmology, CosmologyGrid, CosmologyGrid]:
    """Build matched physical (h-free) and little-h Cosmology + CosmologyGrid pairs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c_phys = Cosmology(
            _ZS_PAIR,
            _KS_PHYS,
            _MH_PHYS,
            preset=preset,
            use_little_h=False,
        )
        h = c_phys.h
        c_h = Cosmology(
            _ZS_PAIR,
            _KS_PHYS / h,
            _MH_PHYS * h,
            preset=preset,
            use_little_h=True,
        )
        g_phys = c_phys.to_jax_grid()
        g_h = c_h.to_jax_grid()
    return c_phys, c_h, g_phys, g_h


@pytest.fixture(scope="module")
def planck18_mnu_pair() -> tuple[Cosmology, Cosmology, CosmologyGrid, CosmologyGrid]:
    """Astropy Planck18 (sum m_nu = 0.06 eV) paired h-free / little-h grids."""
    return _build_cosmo_pair(preset=None)


@pytest.fixture(scope="module")
def planck18_massless_pair() -> (
    tuple[Cosmology, Cosmology, CosmologyGrid, CosmologyGrid]
):
    """Planck18 massless (sum m_nu = 0.0 eV) paired h-free / little-h grids."""
    return _build_cosmo_pair(preset="planck18_massless")


@pytest.fixture(scope="module", params=["astropy_planck18", "planck18_massless"])
def cosmo_pair(
    request: pytest.FixtureRequest,
    planck18_mnu_pair: tuple[Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    planck18_massless_pair: tuple[Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
) -> tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid]:
    """Parametrized fixture yielding both massive-nu and massless paired grids."""
    label = str(request.param)
    if label == "astropy_planck18":
        return (label, *planck18_mnu_pair)
    return (label, *planck18_massless_pair)


def _hod_params_for_basis(model_name: str, *, h: float, use_little_h: bool) -> dict[str, Any]:
    """Return full named HOD parameters in the active mass basis (Msun vs Msun/h)."""
    spec = HOD_REGISTRY.get(model_name).spec
    params = dict(spec.defaults())
    if use_little_h:
        log10_h = math.log10(h)
        for key, pspec in spec.param_map.items():
            if pspec.units == "dex(Msun)":
                params[key] = float(params[key]) + log10_h
    return params


def _canonical_w_mu(
    grid: CosmologyGrid,
    pz: jax.Array,
    mag_alpha: jax.Array,
) -> jax.Array:
    """Canonical magnification kernel using ``grid.H0_over_c_grid`` and Simpson weights.

    .. math::
        W_\\mu(z) = 3\\,\\Omega_{m,0}\\,(H_0 / c)_{\\rm grid}^2 (1 + z)
        \\int_z^{z_{\\max}} dz'\\,\\chi(z)\\left[1 - \\frac{\\chi(z)}{\\chi(z')}\\right]
        (\\alpha(z') - 1)\\,p(z')
    """
    z = grid.z
    chi = grid.chi
    nz = grid.Nz
    prefactor = (
        3.0
        * grid.Om0
        * (grid.H0_over_c_grid * grid.H0_over_c_grid)
        * (1.0 + z)
    )
    integrals = []
    for i in range(nz):
        if i == nz - 1:
            integrals.append(jnp.asarray(0.0, dtype=jnp.float64))
            continue
        z_sub = z[i:]
        chi_sub = chi[i:]
        w_sub = simpson_weights(z_sub)
        integrand = (
            chi[i]
            * (1.0 - chi[i] / chi_sub)
            * (mag_alpha[i:] - 1.0)
            * pz[i:]
        )
        integrals.append(simpson_integrate(integrand, w_sub, axis=0))
    return prefactor * jnp.stack(integrals)


def _limber_c_mumu(
    grid: CosmologyGrid,
    w_mu: jax.Array,
    ells: np.ndarray,
    *,
    limber_offset: float = 0.5,
) -> jax.Array:
    """Compute Limber magnification auto-spectrum ``C_mumu(ell)`` using ``P_mm``."""
    lnk = jnp.log(grid.k)
    log_pk_mm = jnp.log(grid.matter_pk_grid(use_cb=False))  # (Nk, Nz)
    c_ells = []
    for ell in ells:
        k_limber = (float(ell) + limber_offset) / grid.chi  # (Nz,)
        lnk_limber = jnp.log(k_limber)
        # Per-redshift linear interpolation in (ln k, ln P_mm)
        pk_at_ell = jnp.array(
            [
                jnp.exp(jnp.interp(lnk_limber[iz], lnk, log_pk_mm[:, iz]))
                for iz in range(grid.Nz)
            ],
            dtype=jnp.float64,
        )
        integrand = grid.geom_factor * (w_mu * w_mu) * pk_at_ell
        c_ells.append(simpson_integrate(integrand, grid.w_z, axis=0))
    return jnp.stack(c_ells)


def _central_fd_grad(fn: Any, x: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    """Central finite-difference gradient with relative step ``eps * max(1, |x|)``."""
    x_arr = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_arr)
    flat_x = x_arr.ravel()
    flat_g = grad.ravel()
    for i in range(flat_x.size):
        step = eps * max(1.0, abs(float(flat_x[i])))
        xp = x_arr.copy()
        xm = x_arr.copy()
        xp.ravel()[i] += step
        xm.ravel()[i] -= step
        flat_g[i] = (float(fn(xp)) - float(fn(xm))) / (2.0 * step)
    return grad


# =============================================================================
# 1. Cross-module use_little_h=True vs. use_little_h=False invariance
# =============================================================================


class TestLittleHInvariance:
    """Machine-precision h-invariance (rtol <= 1e-12) across all pure-JAX modules."""

    def test_cosmology_grid_physical_accessors_h_invariance(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    ) -> None:
        _, _, _, g_phys, g_h = cosmo_pair
        h = float(g_phys.h)
        rtol = 1.0e-12

        # Physical h-free accessors must match identically
        npt.assert_allclose(np.asarray(g_h.Mh_msun), np.asarray(g_phys.Mh_msun), rtol=rtol)
        npt.assert_allclose(
            np.asarray(g_h.log10Mh_msun), np.asarray(g_phys.log10Mh_msun), rtol=rtol
        )
        npt.assert_allclose(
            np.asarray(g_h.k_mpc_inv), np.asarray(g_phys.k_mpc_inv), rtol=rtol
        )
        npt.assert_allclose(
            np.asarray(g_h.chi_mpc), np.asarray(g_phys.chi_mpc), rtol=rtol
        )
        npt.assert_allclose(
            np.asarray(g_h.dchi_dz_mpc), np.asarray(g_phys.dchi_dz_mpc), rtol=rtol
        )

        # Grid-basis densities scale by 1/h^2; power spectra scale by h^3
        npt.assert_allclose(
            float(g_h.density_h_factor) * (h * h),
            float(g_phys.density_h_factor),
            rtol=1.0e-14,
        )
        npt.assert_allclose(
            np.asarray(g_h.rho_crit_grid) * (h * h),
            np.asarray(g_phys.rho_crit_grid),
            rtol=rtol,
        )
        npt.assert_allclose(
            np.asarray(g_h.rho_crit_comoving_grid) * (h * h),
            np.asarray(g_phys.rho_crit_comoving_grid),
            rtol=rtol,
        )
        for use_cb in (True, False):
            npt.assert_allclose(
                float(g_h.matter_density0_grid(use_cb=use_cb)) * (h * h),
                float(g_phys.matter_density0_grid(use_cb=use_cb)),
                rtol=rtol,
            )
            npt.assert_allclose(
                np.asarray(g_h.matter_pk_grid(use_cb=use_cb)) / (h**3),
                np.asarray(g_phys.matter_pk_grid(use_cb=use_cb)),
                rtol=rtol,
            )
            npt.assert_allclose(
                np.asarray(g_h.matter_omega_z(use_cb=use_cb)),
                np.asarray(g_phys.matter_omega_z(use_cb=use_cb)),
                rtol=rtol,
            )

    def test_cosmology_grid_dimensionless_accessors_h_invariance(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    ) -> None:
        _, _, _, g_phys, g_h = cosmo_pair
        rtol = 1.0e-12

        npt.assert_allclose(np.asarray(g_h.Ez), np.asarray(g_phys.Ez), rtol=rtol)
        for use_cb in (True, False):
            npt.assert_allclose(
                np.asarray(g_h.baryon_fraction(use_cb=use_cb)),
                np.asarray(g_phys.baryon_fraction(use_cb=use_cb)),
                rtol=rtol,
            )

        # H0_over_c_grid * chi and H0_over_c_grid * dchi_dz == 1 / Ez
        npt.assert_allclose(
            np.asarray(g_h.H0_over_c_grid * g_h.chi),
            np.asarray(g_phys.H0_over_c_grid * g_phys.chi),
            rtol=rtol,
        )
        for g in (g_phys, g_h):
            npt.assert_allclose(
                np.asarray(g.H0_over_c_grid * g.dchi_dz),
                np.asarray(1.0 / g.Ez),
                rtol=1.0e-14,
            )

        # Dimensionless comoving critical-to-mean density ratios
        npt.assert_allclose(
            np.asarray(g_h.rho_crit_comoving_grid / g_h.mean_cb_density0_grid),
            np.asarray(g_phys.rho_crit_comoving_grid / g_phys.mean_cb_density0_grid),
            rtol=rtol,
        )
        npt.assert_allclose(
            np.asarray(g_h.rho_crit_comoving_grid / g_h.mean_density0_grid),
            np.asarray(g_phys.rho_crit_comoving_grid / g_phys.mean_density0_grid),
            rtol=rtol,
        )

    @pytest.mark.parametrize("use_cb", [True, False])
    def test_halo_module_h_invariance(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
        use_cb: bool,
    ) -> None:
        _, _, _, g_phys, g_h = cosmo_pair
        rtol = 1.0e-12

        # Dimensionless k * R_L and k * R_Delta
        rl_phys = lagrangian_radius(g_phys, use_cb=use_cb)
        rl_h = lagrangian_radius(g_h, use_cb=use_cb)
        npt.assert_allclose(
            np.asarray(rl_h[:, None] * g_h.k[None, :]),
            np.asarray(rl_phys[:, None] * g_phys.k[None, :]),
            rtol=rtol,
        )

        for comoving in (True, False):
            rd_phys = r_delta(g_phys, 200.0, comoving_radius=comoving)
            rd_h = r_delta(g_h, 200.0, comoving_radius=comoving)
            npt.assert_allclose(
                np.asarray(rd_h[None, :, :] * g_h.k[:, None, None]),
                np.asarray(rd_phys[None, :, :] * g_phys.k[:, None, None]),
                rtol=rtol,
            )

        # sigma(R), d ln sigma / d ln M, nu
        sig_phys = sigma_R(rl_phys, g_phys, use_cb=use_cb)
        sig_h = sigma_R(rl_h, g_h, use_cb=use_cb)
        npt.assert_allclose(np.asarray(sig_h), np.asarray(sig_phys), rtol=rtol)

        s_phys, dls_phys = sigma_R_and_dln_sigma_dlnM(rl_phys, g_phys, use_cb=use_cb)
        s_h, dls_h = sigma_R_and_dln_sigma_dlnM(rl_h, g_h, use_cb=use_cb)
        npt.assert_allclose(np.asarray(s_h), np.asarray(s_phys), rtol=rtol)
        npt.assert_allclose(np.asarray(dls_h), np.asarray(dls_phys), rtol=rtol)

        nu_phys = peak_height_nu(g_phys, use_cb=use_cb)
        nu_h = peak_height_nu(g_h, use_cb=use_cb)
        npt.assert_allclose(np.asarray(nu_h), np.asarray(nu_phys), rtol=rtol)

        # Full HaloStructure: c, b_h, r_s * k
        st_phys = compute_halo_structure(g_phys, use_cb=use_cb)
        st_h = compute_halo_structure(g_h, use_cb=use_cb)
        npt.assert_allclose(np.asarray(st_h.nu), np.asarray(st_phys.nu), rtol=rtol)
        npt.assert_allclose(np.asarray(st_h.c), np.asarray(st_phys.c), rtol=rtol)
        npt.assert_allclose(np.asarray(st_h.b_h), np.asarray(st_phys.b_h), rtol=rtol)
        npt.assert_allclose(
            np.asarray(st_h.r_s[None, :, :] * g_h.k[:, None, None]),
            np.asarray(st_phys.r_s[None, :, :] * g_phys.k[:, None, None]),
            rtol=rtol,
        )

        # Angular HMF: tinker08_hmf * dV/(dz ddeg^2) [deg^-2 dex^-1] is strictly h-invariant
        dv_phys = comoving_volume_per_z_deg2(g_phys)
        dv_h = comoving_volume_per_z_deg2(g_h)
        for delta_wrt in ("mean", "crit"):
            hmf_phys = tinker08_hmf(
                g_phys, delta_h=200.0, delta_wrt=delta_wrt, use_cb=use_cb, _warn_interp=False
            )
            hmf_h = tinker08_hmf(
                g_h, delta_h=200.0, delta_wrt=delta_wrt, use_cb=use_cb, _warn_interp=False
            )
            npt.assert_allclose(
                np.asarray(hmf_h * dv_h[None, :]),
                np.asarray(hmf_phys * dv_phys[None, :]),
                rtol=rtol,
            )

        # Fourier halo profiles (nfw_profile and mixed_profile)
        u_nfw_phys = nfw_profile(g_phys, st_phys)
        u_nfw_h = nfw_profile(g_h, st_h)
        npt.assert_allclose(
            np.asarray(u_nfw_h), np.asarray(u_nfw_phys), rtol=rtol, atol=1.0e-14
        )

        mixed_params = MIXED_PROFILE_SPEC.defaults()
        u_mix_phys = mixed_profile(g_phys, st_phys, mixed_params)
        u_mix_h = mixed_profile(g_h, st_h, mixed_params)
        npt.assert_allclose(
            np.asarray(u_mix_h), np.asarray(u_mix_phys), rtol=rtol, atol=1.0e-14
        )

    @pytest.mark.parametrize("model_name", ["DESI-ELG", "Zheng05"])
    def test_galaxy_module_h_invariance(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
        model_name: str,
    ) -> None:
        _, _, _, g_phys, g_h = cosmo_pair
        h = float(g_phys.h)
        rtol = 1.0e-12

        p_phys = _hod_params_for_basis(model_name, h=h, use_little_h=False)
        p_h = _hod_params_for_basis(model_name, h=h, use_little_h=True)

        occ_phys = evaluate_hod(model_name, g_phys, p_phys)
        occ_h = evaluate_hod(model_name, g_h, p_h)
        npt.assert_allclose(
            np.asarray(occ_h.ncen), np.asarray(occ_phys.ncen), rtol=rtol, atol=1.0e-15
        )
        npt.assert_allclose(
            np.asarray(occ_h.nsat), np.asarray(occ_phys.nsat), rtol=rtol, atol=1.0e-15
        )
        npt.assert_allclose(
            np.asarray(occ_h.nsat_cond),
            np.asarray(occ_phys.nsat_cond),
            rtol=rtol,
            atol=1.0e-15,
        )
        npt.assert_allclose(
            np.asarray(occ_h.cen_sat_pairs),
            np.asarray(occ_phys.cen_sat_pairs),
            rtol=rtol,
            atol=1.0e-15,
        )
        npt.assert_allclose(
            np.asarray(occ_h.sat_sat_pairs),
            np.asarray(occ_phys.sat_sat_pairs),
            rtol=rtol,
            atol=1.0e-15,
        )

        st_phys = compute_halo_structure(g_phys)
        st_h = compute_halo_structure(g_h)
        sum_phys = galaxy_summary(g_phys, st_phys, occ_phys)
        sum_h = galaxy_summary(g_h, st_h, occ_h)

        # Strictly h-invariant angular & dimensionless observables
        npt.assert_allclose(
            np.asarray(sum_h.dndz_per_deg2), np.asarray(sum_phys.dndz_per_deg2), rtol=rtol
        )
        npt.assert_allclose(
            np.asarray(sum_h.b_eff), np.asarray(sum_phys.b_eff), rtol=rtol
        )
        npt.assert_allclose(
            np.asarray(sum_h.f_sat), np.asarray(sum_phys.f_sat), rtol=rtol
        )
        # Physical mean halo mass & 3D comoving number density conversions
        npt.assert_allclose(
            np.asarray(sum_h.mean_Mh) / h, np.asarray(sum_phys.mean_Mh), rtol=rtol
        )
        npt.assert_allclose(
            np.asarray(sum_h.nbar_g) * (h**3), np.asarray(sum_phys.nbar_g), rtol=rtol
        )

        # Angular density normalization preserves exact h-invariance
        target_dndz = jnp.array([1500.0, 2200.0, 2900.0, 1800.0, 600.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            norm_phys = normalize_occupation_to_dndz(
                g_phys, occ_phys, dndz_per_deg2=target_dndz
            )
            norm_h = normalize_occupation_to_dndz(g_h, occ_h, dndz_per_deg2=target_dndz)
        npt.assert_allclose(
            np.asarray(norm_h.ncen), np.asarray(norm_phys.ncen), rtol=rtol, atol=1.0e-15
        )
        npt.assert_allclose(
            np.asarray(norm_h.nsat), np.asarray(norm_phys.nsat), rtol=rtol, atol=1.0e-15
        )


# =============================================================================
# 2. Comoving vs. proper coordinate algebraic & Friedmann identities
# =============================================================================


class TestComovingProperIdentities:
    """Exact comoving/proper identities verified against Astropy and CAMB."""

    @pytest.mark.parametrize("delta_h", [200.0, 500.0])
    def test_r_delta_comoving_exact_algebraic_equivalence(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
        delta_h: float,
    ) -> None:
        _, _, _, g_phys, g_h = cosmo_pair
        for grid in (g_phys, g_h):
            r_com = r_delta(grid, delta_h, comoving_radius=True)
            r_from_com_rho = jnp.cbrt(
                3.0
                * grid.Mh[:, None]
                / (4.0 * math.pi * delta_h * grid.rho_crit_comoving_grid[None, :])
            )
            npt.assert_allclose(
                np.asarray(r_com),
                np.asarray(r_from_com_rho),
                rtol=1.0e-14,
                atol=0.0,
            )

            # Proper vs comoving radius exact (1 + z) scaling
            r_prop = r_delta(grid, delta_h, comoving_radius=False)
            npt.assert_allclose(
                np.asarray(r_com),
                np.asarray(r_prop * (1.0 + grid.z)[None, :]),
                rtol=1.0e-14,
                atol=0.0,
            )

    def test_comoving_critical_density_friedmann_identity(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    ) -> None:
        label, _, _, g_phys, g_h = cosmo_pair

        for grid in (g_phys, g_h):
            opz3 = (1.0 + grid.z) ** 3
            # Exact Friedmann identities:
            # rho_crit_com(z) / rho_m0 == E(z)^2 / (Om0 * (1+z)^3)
            lhs_tot = np.asarray(grid.rho_crit_comoving_grid / grid.mean_density0_grid)
            rhs_tot = np.asarray((grid.Ez**2) / (grid.Om0 * opz3))
            npt.assert_allclose(lhs_tot, rhs_tot, rtol=1.0e-14, atol=0.0)

            lhs_cb = np.asarray(grid.rho_crit_comoving_grid / grid.mean_cb_density0_grid)
            rhs_cb = np.asarray((grid.Ez**2) / (grid.Ocb0 * opz3))
            npt.assert_allclose(lhs_cb, rhs_cb, rtol=1.0e-14, atol=0.0)

            # Non-relativistic CDM+baryons strictly satisfy Ocb(z) = Ocb0 (1+z)^3 / E(z)^2
            # (CAMB Fortran double-precision rounding is ~4e-13).
            npt.assert_allclose(
                np.asarray(grid.Ocb_z),
                np.asarray(grid.Ocb0 * opz3 / (grid.Ez**2)),
                rtol=1.0e-12,
                atol=0.0,
            )

        # Independent external background oracles (Astropy Planck18 & direct CAMB)
        if label == "astropy_planck18":
            zs = np.asarray(g_phys.z)
            # Independent Astropy Planck18 critical density & E(z)
            rho_crit_astro = Planck18.critical_density(zs).to_value(u.Msun / u.Mpc**3)
            ez_astro = np.asarray(Planck18.efunc(zs), dtype=np.float64)
            # Astropy Planck18.Om0 is CDM+baryons only (excludes Onu0)
            rho_cb0_astro = float(
                Planck18.Om0 * Planck18.critical_density0.to_value(u.Msun / u.Mpc**3)
            )
            ratio_astro = (rho_crit_astro / ((1.0 + zs) ** 3)) / rho_cb0_astro
            ratio_grid = np.asarray(
                g_phys.rho_crit_comoving_grid / g_phys.mean_cb_density0_grid
            )
            # Astropy vs CAMB differ only by ~1e-5 neutrino phase-space approximation
            npt.assert_allclose(ratio_grid, ratio_astro, rtol=1.0e-4)
            npt.assert_allclose(np.asarray(g_phys.Ez), ez_astro, rtol=5.0e-5)

            # Independent fresh CAMB background run (bypassing galCIB.cosmology)
            h_astro = float(Planck18.H0.to_value(u.km / u.s / u.Mpc)) / 100.0
            pars = camb.set_params(
                H0=float(Planck18.H0.to_value(u.km / u.s / u.Mpc)),
                ombh2=float(Planck18.Ob0) * h_astro**2,
                omch2=float(Planck18.Odm0) * h_astro**2,
                mnu=0.06,
                num_massive_neutrinos=1,
                neutrino_hierarchy="degenerate",
                nnu=float(Planck18.Neff),
                TCMB=float(Planck18.Tcmb0.to_value(u.K)),
                WantTransfer=False,
                WantCls=False,
            )
            res = camb.get_background(pars)
            ez_camb = np.array(
                [res.hubble_parameter(float(zi)) / float(Planck18.H0.value) for zi in zs]
            )
            om0_camb = (
                res.get_Omega("baryon", 0.0)
                + res.get_Omega("cdm", 0.0)
                + res.get_Omega("nu", 0.0)
            )
            expected_camb = (ez_camb**2) / (om0_camb * ((1.0 + zs) ** 3))
            npt.assert_allclose(
                np.asarray(g_phys.rho_crit_comoving_grid / g_phys.mean_density0_grid),
                expected_camb,
                rtol=1.0e-13,
            )


# =============================================================================
# 3. Massive-neutrino (sum m_nu = 0.06 eV) physics oracle checks
# =============================================================================


class TestMassiveNeutrinoOracles:
    """First-principles massive-neutrino vs. massless background & baryon-fraction tests."""

    def test_baryon_fraction_massive_neutrinos_vs_astropy_oracle(
        self,
        planck18_mnu_pair: tuple[Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    ) -> None:
        _, _, g_phys, g_h = planck18_mnu_pair

        # Independent Astropy Planck18 oracle: Planck18.Om0 = Ob0 + Odm0 (excludes Onu0)
        fb_cb_astropy = float(Planck18.Ob0) / float(Planck18.Om0)

        for grid in (g_phys, g_h):
            fb_cb = np.asarray(grid.baryon_fraction(use_cb=True))
            fb_tot = np.asarray(grid.baryon_fraction(use_cb=False))

            # CDM+baryon baryon fraction is z-independent and matches Astropy Ob0/Ocb0
            npt.assert_allclose(fb_cb, fb_cb_astropy, rtol=1.0e-12)
            npt.assert_allclose(fb_cb, fb_cb[0], rtol=1.0e-13)

            # Exact algebraic relation: f_b(cb) / f_b(tot) - 1 == Onu_z / Ocb_z
            rel_diff = fb_cb / fb_tot - 1.0
            exact_onu_over_ocb = np.asarray(grid.Onu_z / grid.Ocb_z)
            npt.assert_allclose(rel_diff, exact_onu_over_ocb, rtol=1.0e-13)

            # Physically ~+0.455% across z in [0.2, 2.2] for sum m_nu = 0.06 eV
            assert np.all(fb_cb > fb_tot)
            assert np.all((rel_diff > 0.0044) & (rel_diff < 0.0048))

        # Check specifically at z ~ 0 (z = 1e-4 so chi > 0) against Planck18.Ob0 / Om0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            c_z0 = Cosmology(
                np.array([1.0e-4, 0.5]),
                np.geomspace(1.0e-3, 1.0, 21),
                np.geomspace(1.0e11, 1.0e14, 21),
            )
            g_z0 = c_z0.to_jax_grid()
        fb_cb_0 = float(g_z0.baryon_fraction(use_cb=True)[0])
        fb_tot_0 = float(g_z0.baryon_fraction(use_cb=False)[0])
        npt.assert_allclose(fb_cb_0, fb_cb_astropy, rtol=1.0e-12)
        npt.assert_allclose(fb_cb_0 / fb_tot_0 - 1.0, 0.00455, rtol=0.02)

    def test_baryon_fraction_massless_bit_exact(
        self,
        planck18_massless_pair: tuple[Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    ) -> None:
        _, _, g_phys, g_h = planck18_massless_pair
        expected_fb = 0.0490 / 0.3111

        for grid in (g_phys, g_h):
            fb_cb = np.asarray(grid.baryon_fraction(use_cb=True))
            fb_tot = np.asarray(grid.baryon_fraction(use_cb=False))
            assert np.array_equal(fb_cb, fb_tot), (
                "baryon_fraction(use_cb=True) and (use_cb=False) must be "
                "bit-for-bit identical on massless cosmologies."
            )
            npt.assert_allclose(fb_cb, expected_fb, rtol=1.0e-12)

    def test_ez_vs_flat_matter_lambda_radiation_and_mnu_contribution(self) -> None:
        zs = np.array([0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            c = Cosmology(
                zs,
                np.geomspace(1.0e-3, 2.0, 31),
                np.geomspace(1.0e11, 1.0e14, 21),
            )
            g = c.to_jax_grid()

        ez_exact = np.asarray(g.Ez)
        ez_flat_ml = np.sqrt(
            float(g.Om0) * ((1.0 + zs) ** 3) + float(g.Ode0)
        )
        rel_diff = ez_exact / ez_flat_ml - 1.0

        # Exact E(z) exceeds flat matter+Lambda strictly due to radiation + massive-nu
        assert np.all(rel_diff > 0.0)
        # Monotonically growing fractional excess over z in [0.5, 10]
        assert np.all(np.diff(rel_diff) > 0.0)
        # Expected magnitude: +0.01% to +0.15% over z in [0.5, 10]
        assert 1.0e-4 <= rel_diff[0] <= 3.0e-4
        assert 1.0e-3 <= rel_diff[-1] <= 1.6e-3

        # Independent Astropy Planck18.efunc(z) confirms radiation+mnu excess
        ez_astro = np.asarray(Planck18.efunc(zs), dtype=np.float64)
        npt.assert_allclose(ez_exact, ez_astro, rtol=5.0e-5)

        # Massive neutrino energy density outgrows pure (1+z)^3 dust scaling at high z
        opz3 = (1.0 + zs) ** 3
        om_dust = float(g.Om0) * opz3 / (ez_exact**2)
        assert np.all(np.asarray(g.Om_z) > om_dust)

    def test_high_mnu_and_flatw0wacdm_ez_and_baryon_fraction_oracles(self) -> None:
        """Verify high sum m_nu = 0.30 eV and Flatw0waCDM Ez & baryon_fraction oracles."""
        zs = np.array([0.3, 0.8, 1.5, 3.0], dtype=np.float64)
        ks = np.geomspace(1.0e-3, 2.0, 25)
        mh = np.geomspace(1.0e11, 1.0e14, 21)

        # 1) High massive-neutrino sum m_nu = 0.30 eV (3 degenerate eigenstates)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            c_hi_phys = Cosmology(
                zs,
                ks,
                mh,
                astropy_cosmo=Planck18,
                mnu=0.30,
                n_massive_neutrinos=3,
                use_little_h=False,
            )
            h = c_hi_phys.h
            c_hi_h = Cosmology(
                zs,
                ks / h,
                mh * h,
                astropy_cosmo=Planck18,
                mnu=0.30,
                n_massive_neutrinos=3,
                use_little_h=True,
            )
            g_hi_phys = c_hi_phys.to_jax_grid()
            g_hi_h = c_hi_h.to_jax_grid()

        # CDM+baryon baryon fraction stays exact Ob0 / Ocb0 regardless of sum m_nu
        fb_cb_expected = float(Planck18.Ob0) / float(Planck18.Om0)
        for grid in (g_hi_phys, g_hi_h):
            fb_cb = np.asarray(grid.baryon_fraction(use_cb=True))
            fb_tot = np.asarray(grid.baryon_fraction(use_cb=False))
            npt.assert_allclose(fb_cb, fb_cb_expected, rtol=1.0e-12)
            rel_diff = fb_cb / fb_tot - 1.0
            npt.assert_allclose(rel_diff, np.asarray(grid.Onu_z / grid.Ocb_z), rtol=1.0e-13)
            # sum m_nu = 0.30 eV is ~5x the 0.06 eV shift: ~+2.28% (vs +0.455%)
            assert np.all((rel_diff > 0.022) & (rel_diff < 0.024))

        # Exact h-invariance under high sum m_nu
        npt.assert_allclose(np.asarray(g_hi_h.Ez), np.asarray(g_hi_phys.Ez), rtol=1.0e-12)
        for use_cb in (True, False):
            npt.assert_allclose(
                np.asarray(g_hi_h.baryon_fraction(use_cb=use_cb)),
                np.asarray(g_hi_phys.baryon_fraction(use_cb=use_cb)),
                rtol=1.0e-12,
            )
        npt.assert_allclose(
            np.asarray(g_hi_h.rho_crit_comoving_grid / g_hi_h.mean_cb_density0_grid),
            np.asarray(g_hi_phys.rho_crit_comoving_grid / g_hi_phys.mean_cb_density0_grid),
            rtol=1.0e-12,
        )

        # 2) Dynamical dark energy Flatw0waCDM with massive neutrinos
        astro_w0wa = Flatw0waCDM(
            H0=67.66,
            Om0=0.30966,
            Ob0=0.04897,
            w0=-0.85,
            wa=-0.60,
            Tcmb0=2.7255,
            Neff=3.046,
            m_nu=[0.0, 0.0, 0.06] * u.eV,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            c_w0wa = Cosmology(zs, ks, mh, astropy_cosmo=astro_w0wa, use_little_h=False)
            g_w0wa = c_w0wa.to_jax_grid()

        ez_grid = np.asarray(g_w0wa.Ez)
        ez_astro = np.asarray(astro_w0wa.efunc(zs), dtype=np.float64)
        ez_lcdm_approx = np.sqrt(
            float(g_w0wa.Om0) * ((1.0 + zs) ** 3) + float(g_w0wa.Ode0)
        )
        # Matches independent Astropy Flatw0waCDM.efunc(z) to < 1e-4
        npt.assert_allclose(ez_grid, ez_astro, rtol=1.0e-4)
        # Clearly distinct from flat matter+Lambda (> 1% difference at intermediate z)
        assert float(np.max(np.abs(ez_grid / ez_lcdm_approx - 1.0))) > 0.01

        # Baryon fraction exact Ob0/Ocb0 and exact Onu_z/Ocb_z shift under w0waCDM
        fb_cb_w = np.asarray(g_w0wa.baryon_fraction(use_cb=True))
        fb_tot_w = np.asarray(g_w0wa.baryon_fraction(use_cb=False))
        npt.assert_allclose(fb_cb_w, 0.04897 / 0.30966, rtol=1.0e-12)
        npt.assert_allclose(
            fb_cb_w / fb_tot_w - 1.0, np.asarray(g_w0wa.Onu_z / g_w0wa.Ocb_z), rtol=1.0e-13
        )
        # Exact Friedmann comoving critical density identity still holds under w0waCDM
        npt.assert_allclose(
            np.asarray(g_w0wa.rho_crit_comoving_grid / g_w0wa.mean_density0_grid),
            (ez_grid**2) / (float(g_w0wa.Om0) * ((1.0 + zs) ** 3)),
            rtol=1.0e-14,
        )


# =============================================================================
# 4. Lensing / magnification kernel h-invariance oracle
# =============================================================================


class TestMagnificationKernelHInvariance:
    """Verify canonical W_mu using H0_over_c_grid restores h-invariance of C_mumu."""

    def test_canonical_w_mu_and_limber_c_mumu_h_invariance(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    ) -> None:
        _, c_phys, c_h, g_phys, g_h = cosmo_pair
        h = float(g_phys.h)
        zs = np.asarray(g_phys.z)

        # Smooth normalized p(z) with positive support across z in [0.2, 2.2]
        pz_raw = np.exp(-0.5 * ((zs - 1.0) / 0.35) ** 2)
        norm = float(simpson_integrate(jnp.asarray(pz_raw), g_phys.w_z, axis=0))
        pz = jnp.asarray(pz_raw / norm, dtype=jnp.float64)
        mag_alpha = jnp.asarray(1.5 + 0.3 * zs, dtype=jnp.float64)

        w_mu_phys = _canonical_w_mu(g_phys, pz, mag_alpha)
        w_mu_h = _canonical_w_mu(g_h, pz, mag_alpha)

        # W_mu carries units of inverse comoving length: W_mu(little-h) == W_mu(h-free) / h
        assert float(jnp.max(w_mu_phys)) > 0.0
        npt.assert_allclose(
            np.asarray(w_mu_h),
            np.asarray(w_mu_phys) / h,
            rtol=1.0e-13,
            atol=1.0e-15,
        )

        # Limber C_mumu(ell) = int geom_factor * W_mu^2 * P_mm dz is strictly h-invariant
        ells = np.array([50.0, 200.0, 500.0, 1000.0], dtype=np.float64)
        cl_phys = _limber_c_mumu(g_phys, w_mu_phys, ells)
        cl_h = _limber_c_mumu(g_h, w_mu_h, ells)

        assert np.all(np.asarray(cl_phys) > 0.0)
        npt.assert_allclose(
            np.asarray(cl_h),
            np.asarray(cl_phys),
            rtol=1.0e-13,
            atol=0.0,
        )

        # Contrast against legacy survey/window.py compute_Wmu's known h^2 / h^4 bug
        # (LEGACY_PHYSICS_LEDGER.md §3.2 #5): legacy produces W_mu(h) = h * W_mu(phys)
        # instead of W_mu(phys) / h, biasing W_mu by h^2 and C_mumu by h^4.
        w_legacy_phys = legacy_compute_Wmu(
            zs, np.asarray(pz), np.asarray(mag_alpha), c_phys
        )
        w_legacy_h = legacy_compute_Wmu(
            zs, np.asarray(pz), np.asarray(mag_alpha), c_h
        )
        # On h-free basis, canonical matches legacy up to Simpson boundary weight choice;
        # on little-h basis, legacy ratio W_h / W_phys == h (wrong by h^2 vs 1/h!).
        nonzero = w_legacy_phys != 0.0
        npt.assert_allclose(
            w_legacy_h[nonzero] / w_legacy_phys[nonzero],
            h,
            rtol=1.0e-13,
        )
        cl_legacy_phys = _limber_c_mumu(g_phys, jnp.asarray(w_legacy_phys), ells)
        cl_legacy_h = _limber_c_mumu(g_h, jnp.asarray(w_legacy_h), ells)
        npt.assert_allclose(
            np.asarray(cl_legacy_h) / np.asarray(cl_legacy_phys),
            h**4,
            rtol=1.0e-13,
        )

    def test_canonical_bar_h_invariance_vs_legacy_bar_h1p1_bias(
        self,
        cosmo_pair: tuple[str, Cosmology, Cosmology, CosmologyGrid, CosmologyGrid],
    ) -> None:
        """Canonical BAR using Mh_msun/Ez/baryon_fraction is h-invariant; legacy fails by h^1.1."""
        label, c_phys, c_h, g_phys, g_h = cosmo_pair
        h = float(g_phys.h)

        def _canonical_bar(grid: CosmologyGrid) -> jax.Array:
            mgr = (
                46.1
                * ((grid.Mh_msun[:, None] / 1.0e12) ** 1.1)
                * (1.0 + 1.11 * grid.z[None, :])
                * grid.Ez[None, :]
            )
            return mgr * grid.baryon_fraction(use_cb=True)[None, :]

        bar_canon_phys = np.asarray(_canonical_bar(g_phys))
        bar_canon_h = np.asarray(_canonical_bar(g_h))
        # Canonical BAR is strictly h-invariant to machine precision
        npt.assert_allclose(bar_canon_h, bar_canon_phys, rtol=1.0e-12, atol=0.0)

        # Untouched legacy galCIB.cib.utils._compute_BAR_grid omits Mh/h -> scales as h^1.1 (~0.651, -34.9%)
        bar_leg_phys = np.squeeze(legacy_compute_BAR_grid(c_phys), axis=0)
        bar_leg_h = np.squeeze(legacy_compute_BAR_grid(c_h), axis=0)
        ratio_leg = bar_leg_h / bar_leg_phys
        npt.assert_allclose(ratio_leg, h**1.1, rtol=1.0e-13)
        assert 0.64 < float(np.mean(ratio_leg)) < 0.66

        # On massive-nu Planck18 h-free basis, canonical vs legacy differs by exact (fb_cb/fb_tot)*(Ez/E_flat)
        if label == "astropy_planck18":
            zs = np.asarray(g_phys.z)
            e_flat = np.sqrt(float(g_phys.Om0) * ((1.0 + zs) ** 3) + float(g_phys.Ode0))
            expected_shift = (
                np.asarray(g_phys.baryon_fraction(use_cb=True))
                / np.asarray(g_phys.baryon_fraction(use_cb=False))
            ) * (np.asarray(g_phys.Ez) / e_flat)
            npt.assert_allclose(
                bar_canon_phys / bar_leg_phys,
                np.broadcast_to(expected_shift[None, :], bar_canon_phys.shape),
                rtol=1.0e-13,
            )


# =============================================================================
# 5. Phase-2 automatic differentiation & VJP boundary/NaN isolation
# =============================================================================


def _make_phase2_grid(
    *,
    H0: jax.Array,
    Hz: jax.Array,
    z: jax.Array,
    Ocb_z: jax.Array,
    Om_z: jax.Array,
    Ob_z: jax.Array,
    Mh: jax.Array,
    chi: jax.Array,
    use_little_h: bool,
    k: jax.Array | None = None,
    dchi_dz: jax.Array | None = None,
) -> CosmologyGrid:
    """Construct a differentiable Phase-2 CosmologyGrid from traced inputs."""
    nz = z.shape[0]
    k_arr = jnp.geomspace(1.0e-2, 1.0, 6) if k is None else k
    nk = k_arr.shape[0]
    nm = Mh.shape[0]
    rho_crit_0 = 2.775366272458e11 * (Hz / 100.0) ** 2
    mean_density0 = jnp.asarray(0.3111 * 2.775366272458e11 * (67.66 / 100.0) ** 2)
    mean_cb_density0 = jnp.asarray(0.30966 * 2.775366272458e11 * (67.66 / 100.0) ** 2)
    pk = jnp.ones((nk, nz), dtype=jnp.float64) * 1.0e3
    return CosmologyGrid.from_arrays(
        z=z,
        k=k_arr,
        Mh=Mh,
        chi=chi,
        dchi_dz=dchi_dz,
        Hz=Hz,
        H0=H0,
        Om0=jnp.asarray(0.3111, dtype=jnp.float64),
        Ode0=jnp.asarray(0.6889, dtype=jnp.float64),
        Ob_z=Ob_z,
        Om_z=Om_z,
        Ocb0=jnp.asarray(0.30966, dtype=jnp.float64),
        Ocb_z=Ocb_z,
        rho_crit=rho_crit_0,
        mean_density0=mean_density0,
        mean_cb_density0=mean_cb_density0,
        pk_grid=pk,
        pk_cb_grid=pk * 1.01,
        dlnpk_dlnk=jnp.full((nk, nz), -1.5, dtype=jnp.float64),
        hmf_grid=jnp.ones((nm, nz), dtype=jnp.float64) * 1.0e-3,
        mnu=jnp.asarray(0.06, dtype=jnp.float64),
        use_little_h=use_little_h,
        _warn_little_h=False,
    )


class TestPhase2AutoDiffAndBoundaryNaN:
    """Exact analytic + central-FD verification of grad/jvp/hessian & VJP NaN isolation."""

    @pytest.mark.parametrize("use_little_h", [False, True])
    def test_exact_analytic_1st_and_2nd_derivatives(self, use_little_h: bool) -> None:
        """Compare jax.grad, jax.jvp, and jax.hessian against closed-form derivatives."""
        c_km_s = 299792.458
        H0_0 = jnp.asarray(67.66, dtype=jnp.float64)
        Hz_0 = jnp.asarray([82.0, 118.5, 174.2], dtype=jnp.float64)
        z_0 = jnp.asarray([0.4, 1.0, 1.8], dtype=jnp.float64)
        Ocb_0 = jnp.asarray([0.52, 0.76, 0.89], dtype=jnp.float64)
        Om_0 = jnp.asarray([0.523, 0.764, 0.895], dtype=jnp.float64)
        Ob_0 = jnp.asarray([0.082, 0.120, 0.141], dtype=jnp.float64)
        Mh_0 = jnp.asarray([1.0e11, 5.0e12, 2.0e14], dtype=jnp.float64)
        chi_0 = jnp.asarray([1600.0, 3400.0, 4950.0], dtype=jnp.float64)
        k_0 = jnp.geomspace(1.0e-2, 1.0, 6)

        def build(H0, Hz, z, Ocb_z, Om_z, Ob_z, Mh, chi, k=k_0, dchi_dz=None):
            return _make_phase2_grid(
                H0=H0,
                Hz=Hz,
                z=z,
                Ocb_z=Ocb_z,
                Om_z=Om_z,
                Ob_z=Ob_z,
                Mh=Mh,
                chi=chi,
                use_little_h=use_little_h,
                k=k,
                dchi_dz=dchi_dz,
            )

        g0 = build(H0_0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0)

        # 1) Exact derivatives w.r.t. H0: Ez, H0_over_c_grid, density_h_factor, Mh_msun, log10Mh_msun
        dEz_dH0 = jax.grad(lambda h0: jnp.sum(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).Ez))(H0_0)
        d2Ez_dH02 = jax.hessian(lambda h0: jnp.sum(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).Ez))(H0_0)
        npt.assert_allclose(float(dEz_dH0), float(-jnp.sum(Hz_0) / (H0_0**2)), rtol=1.0e-13)
        npt.assert_allclose(float(d2Ez_dH02), float(2.0 * jnp.sum(Hz_0) / (H0_0**3)), rtol=1.0e-13)

        dH0c_dH0 = jax.grad(lambda h0: build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).H0_over_c_grid)(H0_0)
        expected_dH0c = 0.0 if use_little_h else 1.0 / c_km_s
        npt.assert_allclose(float(dH0c_dH0), expected_dH0c, rtol=1.0e-13, atol=1.0e-15)

        ddhf_dH0 = jax.grad(
            lambda h0: jnp.asarray(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).density_h_factor, dtype=jnp.float64)
        )(H0_0)
        d2dhf_dH02 = jax.hessian(
            lambda h0: jnp.asarray(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).density_h_factor, dtype=jnp.float64)
        )(H0_0)
        if use_little_h:
            npt.assert_allclose(float(ddhf_dH0), float(-2.0e4 / (H0_0**3)), rtol=1.0e-13)
            npt.assert_allclose(float(d2dhf_dH02), float(6.0e4 / (H0_0**4)), rtol=1.0e-13)
        else:
            npt.assert_allclose(float(ddhf_dH0), 0.0, atol=1.0e-15)
            npt.assert_allclose(float(d2dhf_dH02), 0.0, atol=1.0e-15)

        dMh_dH0 = jax.grad(lambda h0: jnp.sum(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).Mh_msun))(H0_0)
        dlogM_dH0 = jax.grad(lambda h0: jnp.sum(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).log10Mh_msun))(H0_0)
        expected_dMh = float(-jnp.sum(g0.Mh_msun) / H0_0) if use_little_h else 0.0
        expected_dlogM = float(-Mh_0.size / (H0_0 * math.log(10.0))) if use_little_h else 0.0
        npt.assert_allclose(float(dMh_dH0), expected_dMh, rtol=1.0e-13, atol=1.0e-15)
        npt.assert_allclose(float(dlogM_dH0), expected_dlogM, rtol=1.0e-13, atol=1.0e-15)

        # k_mpc_inv w.r.t. H0 and k
        dkmpc_dH0 = jax.grad(
            lambda h0: jnp.sum(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).k_mpc_inv)
        )(H0_0)
        dkmpc_dk = jax.grad(
            lambda kv: jnp.sum(build(H0_0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0, k=kv).k_mpc_inv)
        )(k_0)
        expected_dkmpc_dH0 = float(jnp.sum(k_0) / 100.0) if use_little_h else 0.0
        expected_dkmpc_dk = np.full(k_0.shape, float(H0_0 / 100.0) if use_little_h else 1.0)
        npt.assert_allclose(float(dkmpc_dH0), expected_dkmpc_dH0, rtol=1.0e-13, atol=1.0e-15)
        npt.assert_allclose(np.asarray(dkmpc_dk), expected_dkmpc_dk, rtol=1.0e-13)

        # dchi_dz_mpc w.r.t. H0 (derived from Hz: cancels h/h -> 0) and explicit dchi_dz
        ddchimpc_dH0_derived = jax.grad(
            lambda h0: jnp.sum(build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).dchi_dz_mpc)
        )(H0_0)
        npt.assert_allclose(float(ddchimpc_dH0_derived), 0.0, atol=1.0e-14)
        fixed_dchi = g0.dchi_dz
        ddchimpc_dH0_explicit = jax.grad(
            lambda h0: jnp.sum(
                build(h0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0, dchi_dz=fixed_dchi).dchi_dz_mpc
            )
        )(H0_0)
        expected_ddchimpc_explicit = (
            float(-jnp.sum(g0.dchi_dz_mpc) / H0_0) if use_little_h else 0.0
        )
        npt.assert_allclose(
            float(ddchimpc_dH0_explicit), expected_ddchimpc_explicit, rtol=1.0e-13, atol=1.0e-15
        )

        # 2) Exact derivatives w.r.t. Hz: Ez, derived dchi_dz, and dchi_dz_mpc (1st & 2nd)
        dEz_dHz = jax.grad(lambda hz: jnp.sum(build(H0_0, hz, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).Ez))(Hz_0)
        npt.assert_allclose(np.asarray(dEz_dHz), np.full(3, 1.0 / float(H0_0)), rtol=1.0e-13)

        ddchi_dHz = jax.grad(lambda hz: jnp.sum(build(H0_0, hz, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).dchi_dz))(Hz_0)
        npt.assert_allclose(np.asarray(ddchi_dHz), np.asarray(-g0.dchi_dz / Hz_0), rtol=1.0e-13)

        ddchimpc_dHz = jax.grad(
            lambda hz: jnp.sum(build(H0_0, hz, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).dchi_dz_mpc)
        )(Hz_0)
        d2dchimpc_dHz2 = jnp.diag(
            jax.hessian(
                lambda hz: jnp.sum(build(H0_0, hz, z_0, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).dchi_dz_mpc)
            )(Hz_0)
        )
        npt.assert_allclose(np.asarray(ddchimpc_dHz), np.asarray(-c_km_s / (Hz_0**2)), rtol=1.0e-13)
        npt.assert_allclose(
            np.asarray(d2dchimpc_dHz2), np.asarray(2.0 * c_km_s / (Hz_0**3)), rtol=1.0e-13
        )

        # 3) Exact derivatives w.r.t. z: rho_crit_comoving_grid & comoving r_delta
        drhoc_dz = jax.grad(lambda zv: jnp.sum(build(H0_0, Hz_0, zv, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).rho_crit_comoving_grid))(z_0)
        d2rhoc_dz2 = jnp.diag(
            jax.hessian(lambda zv: jnp.sum(build(H0_0, Hz_0, zv, Ocb_0, Om_0, Ob_0, Mh_0, chi_0).rho_crit_comoving_grid))(z_0)
        )
        npt.assert_allclose(
            np.asarray(drhoc_dz),
            np.asarray(-3.0 * g0.rho_crit_comoving_grid / (1.0 + z_0)),
            rtol=1.0e-13,
        )
        npt.assert_allclose(
            np.asarray(d2rhoc_dz2),
            np.asarray(12.0 * g0.rho_crit_comoving_grid / ((1.0 + z_0) ** 2)),
            rtol=1.0e-13,
        )

        # 4) Exact derivatives w.r.t. Ocb_z, Om_z, Ob_z on baryon_fraction(use_cb=True/False)
        for use_cb in (True, False):
            denom = Ocb_0 if use_cb else Om_0
            dfb_dOb = jax.grad(
                lambda ob: jnp.sum(build(H0_0, Hz_0, z_0, Ocb_0, Om_0, ob, Mh_0, chi_0).baryon_fraction(use_cb=use_cb))
            )(Ob_0)
            dfb_dOcb = jax.grad(
                lambda ocb: jnp.sum(build(H0_0, Hz_0, z_0, ocb, Om_0, Ob_0, Mh_0, chi_0).baryon_fraction(use_cb=use_cb))
            )(Ocb_0)
            dfb_dOm = jax.grad(
                lambda om: jnp.sum(build(H0_0, Hz_0, z_0, Ocb_0, om, Ob_0, Mh_0, chi_0).baryon_fraction(use_cb=use_cb))
            )(Om_0)

            npt.assert_allclose(np.asarray(dfb_dOb), np.asarray(1.0 / denom), rtol=1.0e-13)
            if use_cb:
                npt.assert_allclose(
                    np.asarray(dfb_dOcb), np.asarray(-Ob_0 / (Ocb_0**2)), rtol=1.0e-13
                )
                npt.assert_allclose(np.asarray(dfb_dOm), 0.0, atol=1.0e-15)
            else:
                npt.assert_allclose(np.asarray(dfb_dOcb), 0.0, atol=1.0e-15)
                npt.assert_allclose(
                    np.asarray(dfb_dOm), np.asarray(-Ob_0 / (Om_0**2)), rtol=1.0e-13
                )

        # 5) Exact derivatives w.r.t. Mh (R_L and r_delta) and chi (geom_factor & chi_mpc)
        dRL_dMh = jax.grad(
            lambda mh: jnp.sum(lagrangian_radius(build(H0_0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, mh, chi_0)))
        )(Mh_0)
        rl0 = lagrangian_radius(g0)
        npt.assert_allclose(np.asarray(dRL_dMh), np.asarray(rl0 / (3.0 * Mh_0)), rtol=1.0e-13)

        drd_dMh = jax.grad(
            lambda mh: jnp.sum(r_delta(build(H0_0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, mh, chi_0), 200.0))
        )(Mh_0)
        rd0 = r_delta(g0, 200.0)
        npt.assert_allclose(
            np.asarray(drd_dMh),
            np.asarray(jnp.sum(rd0, axis=1) / (3.0 * Mh_0)),
            rtol=1.0e-13,
        )

        dgeom_dchi = jax.grad(
            lambda ch: jnp.sum(build(H0_0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, ch).geom_factor)
        )(chi_0)
        d2geom_dchi2 = jnp.diag(
            jax.hessian(
                lambda ch: jnp.sum(build(H0_0, Hz_0, z_0, Ocb_0, Om_0, Ob_0, Mh_0, ch).geom_factor)
            )(chi_0)
        )
        npt.assert_allclose(
            np.asarray(dgeom_dchi), np.asarray(-2.0 * g0.geom_factor / chi_0), rtol=1.0e-13
        )
        npt.assert_allclose(
            np.asarray(d2geom_dchi2), np.asarray(6.0 * g0.geom_factor / (chi_0**2)), rtol=1.0e-13
        )

        # 6) Forward-mode jax.jvp matches reverse-mode jax.grad dot product on joint observable
        def scalar_observable(theta: jax.Array) -> jax.Array:
            # Pack 8 scalar parameters: [H0, Hz[1], z[1], Ocb_z[1], Om_z[1], Ob_z[1], log10Mh[1], chi[1]]
            h0 = theta[0]
            hz = Hz_0.at[1].set(theta[1])
            zv = z_0.at[1].set(theta[2])
            ocb = Ocb_0.at[1].set(theta[3])
            om = Om_0.at[1].set(theta[4])
            ob = Ob_0.at[1].set(theta[5])
            mh = Mh_0.at[1].set(10.0 ** theta[6])
            ch = chi_0.at[1].set(theta[7])
            g = build(h0, hz, zv, ocb, om, ob, mh, ch)
            rd = r_delta(g, 200.0, comoving_radius=True)
            rl = lagrangian_radius(g, use_cb=True)
            return (
                jnp.sum(g.Ez)
                + 2.5 * jnp.sum(g.baryon_fraction(use_cb=True))
                + 1.7 * jnp.sum(g.baryon_fraction(use_cb=False))
                + jnp.sum(jnp.log(g.rho_crit_comoving_grid / 1.0e11))
                + 3.0 * jnp.sum(g.H0_over_c_grid * g.chi)
                + 1.0e4 * jnp.sum(g.geom_factor)
                + jnp.sum(g.log10Mh_msun - 12.0)
                + jnp.sum(jnp.log(g.chi_mpc / 3000.0))
                + jnp.sum(g.k_mpc_inv)
                + jnp.sum(jnp.log(g.dchi_dz_mpc / 3000.0))
                + jnp.sum(rd)
                + jnp.sum(rl)
            )

        theta0 = jnp.array(
            [67.66, 118.5, 1.0, 0.76, 0.764, 0.120, math.log10(5.0e12), 3400.0],
            dtype=jnp.float64,
        )
        obs_jit = jax.jit(scalar_observable)
        grad_jit = jax.jit(jax.grad(scalar_observable))
        grad_ad = np.asarray(grad_jit(theta0))
        grad_fd = _central_fd_grad(obs_jit, np.asarray(theta0), eps=1.0e-5)
        assert np.all(np.isfinite(grad_ad))
        npt.assert_allclose(grad_ad, grad_fd, rtol=1.0e-8, atol=1.0e-10)

        # Forward-mode jax.jvp consistency with reverse-mode jax.grad
        tangent = jnp.array([0.3, -0.7, 0.2, 0.05, -0.04, 0.02, 0.15, -50.0], dtype=jnp.float64)
        _, jvp_val = jax.jvp(scalar_observable, (theta0,), (tangent,))
        npt.assert_allclose(float(jvp_val), float(jnp.dot(grad_ad, tangent)), rtol=1.0e-12)

        # Hessian symmetry and central-FD verification on all 8 Phase-2 variables
        hess_ad = np.asarray(jax.jit(jax.hessian(scalar_observable))(theta0))
        assert np.all(np.isfinite(hess_ad))
        npt.assert_allclose(hess_ad, hess_ad.T, rtol=1.0e-13, atol=1.0e-13)

        # Central FD of jax.grad gives high-accuracy Hessian oracle
        hess_fd = np.zeros_like(hess_ad)
        th_np = np.asarray(theta0)
        for j in range(th_np.size):
            step = 1.0e-5 * max(1.0, abs(float(th_np[j])))
            tp = th_np.copy()
            tm = th_np.copy()
            tp[j] += step
            tm[j] -= step
            gp = np.asarray(grad_jit(jnp.asarray(tp)))
            gm = np.asarray(grad_jit(jnp.asarray(tm)))
            hess_fd[:, j] = (gp - gm) / (2.0 * step)
        npt.assert_allclose(hess_ad, hess_fd, rtol=1.0e-7, atol=1.0e-9)

    @pytest.mark.parametrize("use_cb", [True, False])
    @pytest.mark.parametrize("use_little_h", [False, True])
    def test_baryon_fraction_vjp_nan_isolation_boundary_probe(
        self,
        use_cb: bool,
        use_little_h: bool,
    ) -> None:
        """Traced denom <= 0 returns NaN with exact finite VJP/JVP gradients on valid siblings."""
        H0 = jnp.asarray(67.66, dtype=jnp.float64)
        Hz = jnp.asarray([75.0, 95.0, 120.0, 150.0], dtype=jnp.float64)
        z = jnp.asarray([0.2, 0.6, 1.1, 1.8], dtype=jnp.float64)
        Mh = jnp.asarray([1.0e11, 1.0e13], dtype=jnp.float64)
        chi = jnp.asarray([850.0, 2250.0, 3600.0, 4950.0], dtype=jnp.float64)

        # Sibling elements: index 0 & 2 valid (>0), index 1 == 0.0, index 3 < 0.0
        Ob_z = jnp.asarray([0.06, 0.08, 0.11, 0.14], dtype=jnp.float64)
        denom_probe = jnp.asarray([0.38, 0.0, 0.72, -0.05], dtype=jnp.float64)
        denom_other = jnp.asarray([0.40, 0.55, 0.75, 0.90], dtype=jnp.float64)
        valid_mask = jnp.array([True, False, True, False])

        def eval_fb(ob: jax.Array, den: jax.Array) -> jax.Array:
            ocb = den if use_cb else denom_other
            om = denom_other if use_cb else den
            grid = _make_phase2_grid(
                H0=H0,
                Hz=Hz,
                z=z,
                Ocb_z=ocb,
                Om_z=om,
                Ob_z=ob,
                Mh=Mh,
                chi=chi,
                use_little_h=use_little_h,
            )
            return grid.baryon_fraction(use_cb=use_cb)

        # Primal under jax.jit: valid entries exact, denom <= 0 entries NaN
        fb = jax.jit(eval_fb)(Ob_z, denom_probe)
        fb_np = np.asarray(fb)
        assert np.isnan(fb_np[1]) and np.isnan(fb_np[3])
        npt.assert_allclose(
            fb_np[[0, 2]],
            np.asarray(Ob_z)[[0, 2]] / np.asarray(denom_probe)[[0, 2]],
            rtol=1.0e-14,
        )

        # Reverse-mode VJP masking out invalid elements must yield zero NaNs and exact grads
        def masked_loss(ob: jax.Array, den: jax.Array) -> jax.Array:
            vals = eval_fb(ob, den)
            return jnp.sum(jnp.where(valid_mask, vals, 0.0))

        g_ob, g_den = jax.jit(jax.grad(masked_loss, argnums=(0, 1)))(Ob_z, denom_probe)
        g_ob_np = np.asarray(g_ob)
        g_den_np = np.asarray(g_den)

        assert np.all(np.isfinite(g_ob_np)), f"Non-finite dL/dOb_z: {g_ob_np}"
        assert np.all(np.isfinite(g_den_np)), f"Non-finite dL/ddenom: {g_den_np}"

        # Exact derivatives on valid siblings; strictly 0.0 on masked invalid entries
        expected_g_ob = np.array([1.0 / 0.38, 0.0, 1.0 / 0.72, 0.0], dtype=np.float64)
        expected_g_den = np.array(
            [-0.06 / (0.38**2), 0.0, -0.11 / (0.72**2), 0.0], dtype=np.float64
        )
        npt.assert_allclose(g_ob_np, expected_g_ob, rtol=1.0e-13, atol=1.0e-15)
        npt.assert_allclose(g_den_np, expected_g_den, rtol=1.0e-13, atol=1.0e-15)

        # Slicing valid indices directly also isolates reverse-mode VJP cotangents
        def sliced_loss(ob: jax.Array, den: jax.Array) -> jax.Array:
            vals = eval_fb(ob, den)
            return vals[0] + vals[2]

        gs_ob, gs_den = jax.jit(jax.grad(sliced_loss, argnums=(0, 1)))(Ob_z, denom_probe)
        npt.assert_allclose(np.asarray(gs_ob), expected_g_ob, rtol=1.0e-13, atol=1.0e-15)
        npt.assert_allclose(np.asarray(gs_den), expected_g_den, rtol=1.0e-13, atol=1.0e-15)

        # Forward-mode JVP under jax.jit on valid siblings is also exact and uncontaminated
        t_ob = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
        t_den = jnp.array([0.5, 0.5, 0.5, 0.5], dtype=jnp.float64)
        jvp_fn = jax.jit(
            lambda ob, den, tob, tden: jax.jvp(eval_fb, (ob, den), (tob, tden))
        )
        primals, tangents = jvp_fn(Ob_z, denom_probe, t_ob, t_den)
        p_np = np.asarray(primals)
        t_np = np.asarray(tangents)
        assert np.isnan(p_np[1]) and np.isnan(p_np[3])
        assert np.all(np.isfinite(t_np[[0, 2]]))
        expected_jvp_valid = (
            1.0 / np.array([0.38, 0.72])
            - 0.5 * np.array([0.06, 0.11]) / (np.array([0.38, 0.72]) ** 2)
        )
        npt.assert_allclose(t_np[[0, 2]], expected_jvp_valid, rtol=1.0e-13)

    @pytest.mark.parametrize("h0_val", [67.66, 1.0e-10])
    def test_h0_over_c_grid_exact_zero_derivatives_and_pytree_grad(
        self,
        h0_val: float,
    ) -> None:
        """H0_over_c_grid(use_little_h=True) has exact 0.0 1st/2nd/3rd d/dH0 & pytree grads."""
        c_km_s = 299792.458
        Hz = jnp.asarray([80.0, 120.0], dtype=jnp.float64)
        z = jnp.asarray([0.4, 1.0], dtype=jnp.float64)
        Ocb = jnp.asarray([0.52, 0.76], dtype=jnp.float64)
        Om = jnp.asarray([0.523, 0.764], dtype=jnp.float64)
        Ob = jnp.asarray([0.082, 0.120], dtype=jnp.float64)
        Mh = jnp.asarray([1.0e11, 1.0e13], dtype=jnp.float64)
        chi = jnp.asarray([1600.0, 3400.0], dtype=jnp.float64)

        def f_h(h0: jax.Array) -> jax.Array:
            g = _make_phase2_grid(
                H0=h0,
                Hz=Hz,
                z=z,
                Ocb_z=Ocb,
                Om_z=Om,
                Ob_z=Ob,
                Mh=Mh,
                chi=chi,
                use_little_h=True,
            )
            return g.H0_over_c_grid

        h0_arr = jnp.asarray(h0_val, dtype=jnp.float64)
        val = float(f_h(h0_arr))
        d1 = float(jax.grad(f_h)(h0_arr))
        d2 = float(jax.grad(jax.grad(f_h))(h0_arr))
        d3 = float(jax.grad(jax.grad(jax.grad(f_h)))(h0_arr))

        npt.assert_allclose(val, 100.0 / c_km_s, rtol=1.0e-15, atol=0.0)
        assert d1 == 0.0 and math.isfinite(d1)
        assert d2 == 0.0 and math.isfinite(d2)
        assert d3 == 0.0 and math.isfinite(d3)

        # Direct pytree-leaf jax.grad w.r.t. the CosmologyGrid instance itself
        grid_h = _make_phase2_grid(
            H0=h0_arr,
            Hz=Hz,
            z=z,
            Ocb_z=Ocb,
            Om_z=Om,
            Ob_z=Ob,
            Mh=Mh,
            chi=chi,
            use_little_h=True,
        )
        grad_tree_h = jax.grad(lambda g: g.H0_over_c_grid)(grid_h)
        assert float(grad_tree_h.H0) == 0.0
        assert float(grad_tree_h.h) == 0.0

        # Contrast with use_little_h=False: exact 1/c_km_s on H0 and 0.0 on h
        grid_phys = _make_phase2_grid(
            H0=h0_arr,
            Hz=Hz,
            z=z,
            Ocb_z=Ocb,
            Om_z=Om,
            Ob_z=Ob,
            Mh=Mh,
            chi=chi,
            use_little_h=False,
        )
        grad_tree_phys = jax.grad(lambda g: g.H0_over_c_grid)(grid_phys)
        npt.assert_allclose(float(grad_tree_phys.H0), 1.0 / c_km_s, rtol=1.0e-15, atol=0.0)
        assert float(grad_tree_phys.h) == 0.0

    @pytest.mark.parametrize("use_cb", [True, False])
    @pytest.mark.parametrize("use_little_h", [False, True])
    @pytest.mark.parametrize("hazard_case", ["ob_inf", "denom_inf", "denom_nan", "ob_nan"])
    def test_baryon_fraction_shared_param_inf_nan_vjp_isolation(
        self,
        use_cb: bool,
        use_little_h: bool,
        hazard_case: str,
    ) -> None:
        """Numerator/denominator inf/nan on sibling [0] must not leak 0*inf=NaN into shared scalar."""
        H0 = jnp.asarray(67.66, dtype=jnp.float64)
        Hz = jnp.asarray([80.0, 120.0], dtype=jnp.float64)
        z = jnp.asarray([0.4, 1.0], dtype=jnp.float64)
        Mh = jnp.asarray([1.0e11, 1.0e13], dtype=jnp.float64)
        chi = jnp.asarray([1600.0, 3400.0], dtype=jnp.float64)
        denom_other = jnp.asarray([0.50, 0.70], dtype=jnp.float64)

        ocb0_shared = jnp.asarray(0.30, dtype=jnp.float64)
        ob_valid = 0.04
        den_scale_valid = 0.80  # valid denominator = 0.80 * 0.30 = 0.24

        if hazard_case == "ob_inf":
            ob_base = jnp.asarray([jnp.inf, ob_valid], dtype=jnp.float64)
        elif hazard_case in ("denom_inf", "denom_nan"):
            ob_base = jnp.asarray([0.05, ob_valid], dtype=jnp.float64)
        else:  # "ob_nan"
            ob_base = jnp.asarray([jnp.nan, ob_valid], dtype=jnp.float64)

        def eval_fb_from_shared(s: jax.Array, ob: jax.Array) -> jax.Array:
            if hazard_case == "denom_inf":
                # s flows into both [0] (with finite d/ds = 1) and valid [1]
                den = jnp.stack([s + jnp.inf, s * den_scale_valid])
            elif hazard_case == "denom_nan":
                den = jnp.stack([s + jnp.nan, s * den_scale_valid])
            else:
                den = s * jnp.asarray([1.0, den_scale_valid], dtype=jnp.float64)
            ocb = den if use_cb else denom_other
            om = denom_other if use_cb else den
            grid = _make_phase2_grid(
                H0=H0,
                Hz=Hz,
                z=z,
                Ocb_z=ocb,
                Om_z=om,
                Ob_z=ob,
                Mh=Mh,
                chi=chi,
                use_little_h=use_little_h,
            )
            return grid.baryon_fraction(use_cb=use_cb)

        # Primal check under jax.jit: index 0 is NaN, index 1 is exact ob_valid / (0.80 * s)
        fb = jax.jit(eval_fb_from_shared)(ocb0_shared, ob_base)
        fb_np = np.asarray(fb)
        assert np.isnan(fb_np[0])
        npt.assert_allclose(fb_np[1], ob_valid / (den_scale_valid * 0.30), rtol=1.0e-14)

        # Reverse-mode VJP differentiating ONLY valid sibling [1] w.r.t. shared scalar s and ob
        g_s, g_ob = jax.jit(
            jax.grad(lambda s, ob: eval_fb_from_shared(s, ob)[1], argnums=(0, 1))
        )(ocb0_shared, ob_base)
        g_s_val = float(g_s)
        g_ob_np = np.asarray(g_ob)

        expected_g_s = -ob_valid / (den_scale_valid * (0.30**2))
        expected_g_ob = np.array([0.0, 1.0 / (den_scale_valid * 0.30)], dtype=np.float64)
        assert math.isfinite(g_s_val), f"0*inf=NaN leakage in d(fb[1])/ds for {hazard_case}"
        assert np.all(np.isfinite(g_ob_np)), f"Non-finite d(fb[1])/dOb for {hazard_case}: {g_ob_np}"
        npt.assert_allclose(g_s_val, expected_g_s, rtol=1.0e-13)
        npt.assert_allclose(g_ob_np, expected_g_ob, rtol=1.0e-13, atol=1.0e-15)

        # Forward-mode JVP on valid sibling [1] is also exact and finite
        jvp_fn = jax.jit(
            lambda s, ob, ts, tob: jax.jvp(eval_fb_from_shared, (s, ob), (ts, tob))
        )
        _, tangents = jvp_fn(
            ocb0_shared,
            ob_base,
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray([0.0, 0.5], dtype=jnp.float64),
        )
        t_valid = float(tangents[1])
        expected_t_valid = expected_g_s * 1.0 + expected_g_ob[1] * 0.5
        assert math.isfinite(t_valid)
        npt.assert_allclose(t_valid, expected_t_valid, rtol=1.0e-13)
