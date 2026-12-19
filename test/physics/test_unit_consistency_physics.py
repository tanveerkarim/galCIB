"""Consolidated physics, numerical, and AD tests for the unit-consistency contract.

Oracles: (1) ``use_little_h`` invariance (``rtol <= 1e-12``) across ``CosmologyGrid``,
``galCIB.halo``, and ``galCIB.physics.galaxy``; (2) comoving/proper radii & Friedmann
identities vs. Astropy ``Planck18`` and fresh CAMB; (3) massive-neutrino vs. massless
``baryon_fraction``, ``E(z)`` radiation+mnu excess, high-``mnu`` & ``Flatw0waCDM``;
(4) canonical ``W_mu``/``C_mumu`` & BAR ``h``-invariance vs. legacy ``h^4``/``h^1.1``
bias; (5) Phase-2 exact analytic/FD 1st-3rd AD, ``H0_over_c_grid`` pytree grad, and
``baryon_fraction`` VJP/JVP NaN & ``0*inf`` isolation.
"""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace
import warnings

from astropy import units as u
from astropy.cosmology import Flatw0waCDM, Planck18
import camb
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from galCIB.cib.utils import _compute_BAR_grid as legacy_compute_BAR_grid
from galCIB.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import (MIXED_PROFILE_SPEC, compute_halo_structure, lagrangian_radius, mixed_profile, nfw_profile, peak_height_nu, r_delta, sigma_R, sigma_R_and_dln_sigma_dlnM, tinker08_hmf)
from galCIB.numerics import enable_x64
from galCIB.numerics.quadrature import simpson_integrate, simpson_weights
from galCIB.physics.galaxy import HOD_REGISTRY, comoving_volume_per_z_deg2, evaluate_hod, galaxy_summary, normalize_occupation_to_dndz
from galCIB.survey.window import compute_Wmu as legacy_compute_Wmu

enable_x64()
_C_KM_S, _RHO_C100 = 299792.458, 2.775366272458e11
_H0_0 = jnp.float64(67.66)
_HZ_0, _Z_0 = jnp.array([82.0, 118.5, 174.2]), jnp.array([0.4, 1.0, 1.8])
_OCB_0, _OM_0, _OB_0 = jnp.array([0.52, 0.76, 0.89]), jnp.array([0.523, 0.764, 0.895]), jnp.array([0.082, 0.120, 0.141])
_MH_0, _CHI_0, _K_0 = jnp.array([1e11, 5e12, 2e14]), jnp.array([1600.0, 3400.0, 4950.0]), jnp.geomspace(1e-2, 1.0, 6)
_THETA_0 = jnp.array([67.66, 118.5, 1.0, 0.76, 0.764, 0.120, math.log10(5e12), 3400.0])
_HZ4, _Z4, _CHI4 = jnp.array([75.0, 95.0, 120.0, 150.0]), jnp.array([0.2, 0.6, 1.1, 1.8]), jnp.array([850.0, 2250.0, 3600.0, 4950.0])


@pytest.fixture(scope="module")
def cosmo_pairs(camb_grid_mnu: CosmologyGrid, camb_grid_mnu_h: CosmologyGrid, camb_cosmo_massless: Cosmology, camb_grid_massless: CosmologyGrid):
    """Paired (label, h-free, little-h) real-CAMB grids reusing session fixtures."""
    h = float(camb_cosmo_massless.h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_ml_h = Cosmology(camb_cosmo_massless.z, camb_cosmo_massless.k / h, camb_cosmo_massless.Mh * h, preset="planck18_massless", use_little_h=True).to_jax_grid()
    return (("astropy_planck18", camb_grid_mnu, camb_grid_mnu_h), ("planck18_massless", camb_grid_massless, g_ml_h))


def _hod_params(model: str, h: float, use_little_h: bool) -> dict:
    spec, shift = HOD_REGISTRY.get(model).spec, math.log10(h) if use_little_h else 0.0
    return {k: (float(v) + shift if spec.param_map[k].units == "dex(Msun)" else v) for k, v in spec.defaults().items()}


def _legacy_ns(g: CosmologyGrid) -> SimpleNamespace:
    return SimpleNamespace(
        chi=np.asarray(g.chi), H0=float(g.H0), c=float(g.c_km_s), Om0=float(g.Om0),
        Ode0=float(g.Ode0), z=np.asarray(g.z), Mh=np.asarray(g.Mh), Ob_z=np.asarray(g.Ob_z), Om_z=np.asarray(g.Om_z),
    )


def _canonical_w_mu(g: CosmologyGrid, pz: jax.Array, alpha: jax.Array) -> jax.Array:
    z, chi, out = g.z, g.chi, [jnp.float64(0.0)] * g.Nz
    for i in range(g.Nz - 1):
        out[i] = simpson_integrate(chi[i] * (1.0 - chi[i] / chi[i:]) * (alpha[i:] - 1.0) * pz[i:], simpson_weights(z[i:]))
    return 3.0 * g.Om0 * g.H0_over_c_grid**2 * (1.0 + z) * jnp.stack(out)


def _limber_c_mumu(g: CosmologyGrid, w_mu: jax.Array, ells: np.ndarray) -> jax.Array:
    lnk, lpk = jnp.log(g.k), jnp.log(g.matter_pk_grid(use_cb=False))
    return jnp.stack([simpson_integrate(g.geom_factor * w_mu**2 * jnp.array([jnp.exp(jnp.interp(jnp.log((float(el) + 0.5) / g.chi[i]), lnk, lpk[:, i])) for i in range(g.Nz)]), g.w_z) for el in ells])


def _central_fd(fn, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xa, grad = np.asarray(x, dtype=np.float64), np.zeros_like(x, dtype=np.float64)
    for i in range(xa.size):
        step, xp, xm = eps * max(1.0, abs(float(xa.flat[i]))), xa.copy(), xa.copy()
        xp.flat[i] += step
        xm.flat[i] -= step
        grad.flat[i] = (float(fn(xp)) - float(fn(xm))) / (2.0 * step)
    return grad


def _make_p2(*, H0=_H0_0, Hz=_HZ_0, z=_Z_0, Ocb_z=_OCB_0, Om_z=_OM_0, Ob_z=_OB_0, Mh=_MH_0, chi=_CHI_0, use_little_h: bool, k=None, dchi_dz=None) -> CosmologyGrid:
    ka = _K_0 if k is None else k
    pk, rc0 = jnp.ones((ka.shape[0], z.shape[0])) * 1e3, _RHO_C100 * 0.6766**2
    return CosmologyGrid.from_arrays(
        z=z, k=ka, Mh=Mh, chi=chi, dchi_dz=dchi_dz, Hz=Hz, H0=H0,
        Om0=jnp.float64(0.3111), Ode0=jnp.float64(0.6889), Ob_z=Ob_z, Om_z=Om_z,
        Ocb0=jnp.float64(0.30966), Ocb_z=Ocb_z, rho_crit=_RHO_C100 * (Hz / 100.0) ** 2,
        mean_density0=jnp.float64(0.3111 * rc0), mean_cb_density0=jnp.float64(0.30966 * rc0),
        pk_grid=pk, pk_cb_grid=pk * 1.01, dlnpk_dlnk=jnp.full_like(pk, -1.5),
        hmf_grid=jnp.ones((Mh.shape[0], z.shape[0])) * 1e-3, mnu=jnp.float64(0.06),
        use_little_h=use_little_h, _warn_little_h=False,
    )


def _joint_obs(theta: jax.Array, *, use_little_h: bool) -> jax.Array:
    g = _make_p2(
        H0=theta[0], Hz=_HZ_0.at[1].set(theta[1]), z=_Z_0.at[1].set(theta[2]),
        Ocb_z=_OCB_0.at[1].set(theta[3]), Om_z=_OM_0.at[1].set(theta[4]),
        Ob_z=_OB_0.at[1].set(theta[5]), Mh=_MH_0.at[1].set(10.0 ** theta[6]),
        chi=_CHI_0.at[1].set(theta[7]), use_little_h=use_little_h,
    )
    return (
        jnp.sum(g.Ez) + 2.5 * jnp.sum(g.baryon_fraction(use_cb=True)) + 1.7 * jnp.sum(g.baryon_fraction(use_cb=False))
        + jnp.sum(jnp.log(g.rho_crit_comoving_grid / 1e11)) + 3.0 * jnp.sum(g.H0_over_c_grid * g.chi)
        + 1e4 * jnp.sum(g.geom_factor) + jnp.sum(g.log10Mh_msun - 12.0) + jnp.sum(jnp.log(g.chi_mpc / 3000.0))
        + jnp.sum(g.k_mpc_inv) + jnp.sum(jnp.log(g.dchi_dz_mpc / 3000.0))
        + jnp.sum(r_delta(g, 200.0, comoving_radius=True)) + jnp.sum(lagrangian_radius(g, use_cb=True))
    )


def _eval_fb4(ob, den, oth, use_cb: bool, use_little_h: bool):
    return _make_p2(H0=_H0_0, Hz=_HZ4, z=_Z4, Ocb_z=den if use_cb else oth, Om_z=oth if use_cb else den, Ob_z=ob, Mh=_MH_0[:2], chi=_CHI4, use_little_h=use_little_h).baryon_fraction(use_cb=use_cb)


def _eval_fbs(s, ob, oth, dsc: float, case: str, use_cb: bool, use_little_h: bool):
    den = jnp.stack([s + (jnp.inf if case == "denom_inf" else jnp.nan), s * dsc]) if case in ("denom_inf", "denom_nan") else s * jnp.array([1.0, dsc])
    return _make_p2(H0=_H0_0, Hz=_HZ_0[:2], z=_Z_0[:2], Ocb_z=den if use_cb else oth, Om_z=oth if use_cb else den, Ob_z=ob, Mh=_MH_0[:2], chi=_CHI_0[:2], use_little_h=use_little_h).baryon_fraction(use_cb=use_cb)


# Module-level JIT-compiled AD helpers (compiled once per static variant)
_joint_fn = jax.jit(_joint_obs, static_argnames=("use_little_h",))
_joint_grad = jax.jit(lambda t, uh: jax.grad(functools.partial(_joint_obs, use_little_h=uh))(t), static_argnames=("uh",))
_joint_hess = jax.jit(lambda t, uh: jax.hessian(functools.partial(_joint_obs, use_little_h=uh))(t), static_argnames=("uh",))
_h0c_fn = lambda h0: _make_p2(H0=h0, Hz=_HZ_0[:2], z=_Z_0[:2], Ocb_z=_OCB_0[:2], Om_z=_OM_0[:2], Ob_z=_OB_0[:2], Mh=_MH_0[:2], chi=_CHI_0[:2], use_little_h=True).H0_over_c_grid  # noqa: E731
_h0c_d1, _h0c_d2, _h0c_d3 = jax.jit(jax.grad(_h0c_fn)), jax.jit(jax.grad(jax.grad(_h0c_fn))), jax.jit(jax.grad(jax.grad(jax.grad(_h0c_fn))))
_fb4_jit = jax.jit(_eval_fb4, static_argnames=("use_cb", "use_little_h"))
_fb4_gmask = jax.jit(lambda o, d, oth, m, cb, uh: jax.grad(lambda oo, dd: jnp.sum(jnp.where(m, _eval_fb4(oo, dd, oth, cb, uh), 0.0)), argnums=(0, 1))(o, d), static_argnames=("cb", "uh"))
_fb4_gslc = jax.jit(lambda o, d, oth, cb, uh: jax.grad(lambda oo, dd: _eval_fb4(oo, dd, oth, cb, uh)[0] + _eval_fb4(oo, dd, oth, cb, uh)[2], argnums=(0, 1))(o, d), static_argnames=("cb", "uh"))
_fb4_jvp = jax.jit(lambda o, d, oth, cb, uh: jax.jvp(lambda oo, dd: _eval_fb4(oo, dd, oth, cb, uh), (o, d), (jnp.ones_like(o), jnp.full_like(d, 0.5))), static_argnames=("cb", "uh"))
_fbs_jit = jax.jit(_eval_fbs, static_argnames=("dsc", "case", "use_cb", "use_little_h"))
_fbs_grad = jax.jit(lambda s, ob, oth, dsc, c, cb, uh: jax.grad(lambda ss, oo: _eval_fbs(ss, oo, oth, dsc, c, cb, uh)[1], argnums=(0, 1))(s, ob), static_argnames=("dsc", "c", "cb", "uh"))
_fbs_jvp = jax.jit(lambda s, ob, oth, dsc, c, cb, uh: jax.jvp(lambda ss, oo: _eval_fbs(ss, oo, oth, dsc, c, cb, uh), (s, ob), (jnp.float64(1.0), jnp.array([0.0, 0.5]))), static_argnames=("dsc", "c", "cb", "uh"))


# 1. CosmologyGrid physical & dimensionless accessors little-h invariance
def test_cosmology_grid_accessors_little_h_invariance(cosmo_pairs, synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid) -> None:
    """Physical/dimensionless accessors match to rtol <= 1e-12 across CAMB & synthetic."""
    rtol = 1e-12
    for label, gp, gh in (*cosmo_pairs, ("synthetic", synthetic_grid, synthetic_grid_h)):
        h = float(gp.h)
        for attr in ("Mh_msun", "log10Mh_msun", "k_mpc_inv", "chi_mpc", "dchi_dz_mpc", "Ez"):
            npt.assert_allclose(getattr(gh, attr), getattr(gp, attr), rtol=rtol, err_msg=f"{label}:{attr}")
        npt.assert_allclose(float(gh.density_h_factor) * h**2, float(gp.density_h_factor), rtol=1e-14)
        npt.assert_allclose(gh.rho_crit_grid * h**2, gp.rho_crit_grid, rtol=rtol)
        npt.assert_allclose(gh.rho_crit_comoving_grid * h**2, gp.rho_crit_comoving_grid, rtol=rtol)
        npt.assert_allclose(gh.H0_over_c_grid * gh.chi, gp.H0_over_c_grid * gp.chi, rtol=rtol)
        for g in (gp, gh):
            npt.assert_allclose(g.H0_over_c_grid * g.dchi_dz, 1.0 / g.Ez, rtol=1e-14)
        npt.assert_allclose(gh.rho_crit_comoving_grid / gh.mean_cb_density0_grid, gp.rho_crit_comoving_grid / gp.mean_cb_density0_grid, rtol=rtol)
        npt.assert_allclose(gh.rho_crit_comoving_grid / gh.mean_density0_grid, gp.rho_crit_comoving_grid / gp.mean_density0_grid, rtol=rtol)
        for cb in (True, False):
            npt.assert_allclose(float(gh.matter_density0_grid(use_cb=cb)) * h**2, float(gp.matter_density0_grid(use_cb=cb)), rtol=rtol)
            npt.assert_allclose(gh.matter_pk_grid(use_cb=cb) / h**3, gp.matter_pk_grid(use_cb=cb), rtol=rtol)
            npt.assert_allclose(gh.matter_omega_z(use_cb=cb), gp.matter_omega_z(use_cb=cb), rtol=rtol)
            npt.assert_allclose(gh.baryon_fraction(use_cb=cb), gp.baryon_fraction(use_cb=cb), rtol=rtol)


# 2. Halo module little-h invariance
def test_halo_module_little_h_invariance(cosmo_pairs) -> None:
    """Dimensionless k*R, sigma, nu, HaloStructure, angular HMF & profiles (rtol <= 1e-12)."""
    rtol, mixed_p = 1e-12, MIXED_PROFILE_SPEC.defaults()
    for label, gp, gh in cosmo_pairs:
        dvp, dvh = comoving_volume_per_z_deg2(gp), comoving_volume_per_z_deg2(gh)
        for cb in (True, False):
            tag = f"{label}:cb={cb}"
            rlp, rlh = lagrangian_radius(gp, use_cb=cb), lagrangian_radius(gh, use_cb=cb)
            npt.assert_allclose(rlh[:, None] * gh.k[None, :], rlp[:, None] * gp.k[None, :], rtol=rtol, err_msg=tag)
            for com in (True, False):
                npt.assert_allclose(r_delta(gh, 200.0, comoving_radius=com)[None] * gh.k[:, None, None], r_delta(gp, 200.0, comoving_radius=com)[None] * gp.k[:, None, None], rtol=rtol, err_msg=tag)
            npt.assert_allclose(sigma_R(rlh, gh, use_cb=cb), sigma_R(rlp, gp, use_cb=cb), rtol=rtol, err_msg=tag)
            for a, b in zip(sigma_R_and_dln_sigma_dlnM(rlh, gh, use_cb=cb), sigma_R_and_dln_sigma_dlnM(rlp, gp, use_cb=cb)):
                npt.assert_allclose(a, b, rtol=rtol, err_msg=tag)
            npt.assert_allclose(peak_height_nu(gh, use_cb=cb), peak_height_nu(gp, use_cb=cb), rtol=rtol, err_msg=tag)
            stp, sth = compute_halo_structure(gp, use_cb=cb), compute_halo_structure(gh, use_cb=cb)
            for attr in ("nu", "c", "b_h"):
                npt.assert_allclose(getattr(sth, attr), getattr(stp, attr), rtol=rtol, err_msg=f"{tag}:{attr}")
            npt.assert_allclose(sth.r_s[None] * gh.k[:, None, None], stp.r_s[None] * gp.k[:, None, None], rtol=rtol, err_msg=tag)
            for wrt in ("mean", "crit"):
                npt.assert_allclose(tinker08_hmf(gh, delta_h=200.0, delta_wrt=wrt, use_cb=cb, _warn_interp=False) * dvh[None], tinker08_hmf(gp, delta_h=200.0, delta_wrt=wrt, use_cb=cb, _warn_interp=False) * dvp[None], rtol=rtol, err_msg=f"{tag}:{wrt}")
            npt.assert_allclose(nfw_profile(gh, sth), nfw_profile(gp, stp), rtol=rtol, atol=1e-14, err_msg=tag)
            npt.assert_allclose(mixed_profile(gh, sth, mixed_p), mixed_profile(gp, stp, mixed_p), rtol=rtol, atol=1e-14, err_msg=tag)


# 3. Galaxy HOD & summary little-h invariance
def test_galaxy_module_little_h_invariance(cosmo_pairs) -> None:
    """DESI-ELG & Zheng05 HOD occupations, summaries, and dndz normalization (rtol <= 1e-12)."""
    rtol = 1e-12
    for label, gp, gh in cosmo_pairs:
        h, stp, sth = float(gp.h), compute_halo_structure(gp), compute_halo_structure(gh)
        target_dndz = 1500.0 + 1400.0 * jnp.exp(-0.5 * ((gp.z - 1.0) / 0.6) ** 2)
        for model in ("DESI-ELG", "Zheng05"):
            tag = f"{label}:{model}"
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, message=r".*under-resolves 'DESI-ELG'.*")
                op, oh = evaluate_hod(model, gp, _hod_params(model, h, False)), evaluate_hod(model, gh, _hod_params(model, h, True))
            for attr in ("ncen", "nsat", "nsat_cond", "cen_sat_pairs", "sat_sat_pairs"):
                npt.assert_allclose(getattr(oh, attr), getattr(op, attr), rtol=rtol, atol=1e-15, err_msg=f"{tag}:{attr}")
            sp, sh = galaxy_summary(gp, stp, op), galaxy_summary(gh, sth, oh)
            for attr in ("dndz_per_deg2", "b_eff", "f_sat"):
                npt.assert_allclose(getattr(sh, attr), getattr(sp, attr), rtol=rtol, err_msg=f"{tag}:{attr}")
            npt.assert_allclose(sh.mean_Mh / h, sp.mean_Mh, rtol=rtol, err_msg=tag)
            npt.assert_allclose(sh.nbar_g * h**3, sp.nbar_g, rtol=rtol, err_msg=tag)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                np_o, nh_o = normalize_occupation_to_dndz(gp, op, dndz_per_deg2=target_dndz), normalize_occupation_to_dndz(gh, oh, dndz_per_deg2=target_dndz)
            npt.assert_allclose(nh_o.ncen, np_o.ncen, rtol=rtol, atol=1e-15, err_msg=tag)
            npt.assert_allclose(nh_o.nsat, np_o.nsat, rtol=rtol, atol=1e-15, err_msg=tag)


# 4. Comoving/proper radii & Friedmann identities vs. Astropy & fresh CAMB
def test_comoving_proper_radii_and_friedmann_identities(cosmo_pairs) -> None:
    """Exact r_delta comoving/proper scaling & Friedmann identities vs. Astropy/CAMB."""
    for label, gp, gh in cosmo_pairs:
        for g in (gp, gh):
            opz3 = (1.0 + g.z) ** 3
            for delta_h in (200.0, 500.0):
                rc = r_delta(g, delta_h, comoving_radius=True)
                npt.assert_allclose(rc, jnp.cbrt(3.0 * g.Mh[:, None] / (4.0 * math.pi * delta_h * g.rho_crit_comoving_grid[None])), rtol=1e-14, atol=0.0)
                npt.assert_allclose(rc, r_delta(g, delta_h, comoving_radius=False) * (1.0 + g.z)[None], rtol=1e-14, atol=0.0)
            npt.assert_allclose(g.rho_crit_comoving_grid / g.mean_density0_grid, g.Ez**2 / (g.Om0 * opz3), rtol=1e-14, atol=0.0)
            npt.assert_allclose(g.rho_crit_comoving_grid / g.mean_cb_density0_grid, g.Ez**2 / (g.Ocb0 * opz3), rtol=1e-14, atol=0.0)
            npt.assert_allclose(g.Ocb_z, g.Ocb0 * opz3 / g.Ez**2, rtol=1e-12, atol=0.0)
        if label == "astropy_planck18":
            zs = np.asarray(gp.z)
            rho_a = Planck18.critical_density(zs).to_value(u.Msun / u.Mpc**3)
            rho_cb0_a = float(Planck18.Om0 * Planck18.critical_density0.to_value(u.Msun / u.Mpc**3))
            npt.assert_allclose(gp.rho_crit_comoving_grid / gp.mean_cb_density0_grid, (rho_a / (1.0 + zs) ** 3) / rho_cb0_a, rtol=1e-4)
            npt.assert_allclose(gp.Ez, np.asarray(Planck18.efunc(zs), dtype=np.float64), rtol=5e-5)
            h_a = float(Planck18.H0.value) / 100.0
            res = camb.get_background(camb.set_params(
                H0=float(Planck18.H0.value), ombh2=float(Planck18.Ob0) * h_a**2, omch2=float(Planck18.Odm0) * h_a**2,
                mnu=0.06, num_massive_neutrinos=1, neutrino_hierarchy="degenerate", nnu=float(Planck18.Neff),
                TCMB=float(Planck18.Tcmb0.to_value(u.K)), WantTransfer=False, WantCls=False,
            ))
            ez_c = np.array([res.hubble_parameter(float(zi)) / float(Planck18.H0.value) for zi in zs])
            om0_c = res.get_Omega("baryon", 0.0) + res.get_Omega("cdm", 0.0) + res.get_Omega("nu", 0.0)
            npt.assert_allclose(gp.rho_crit_comoving_grid / gp.mean_density0_grid, ez_c**2 / (om0_c * (1.0 + zs) ** 3), rtol=1e-13)


# 5. Massive-neutrino & massless baryon_fraction oracles
def test_baryon_fraction_mnu_and_massless_oracles(cosmo_pairs) -> None:
    """Astropy Ob0/Ocb0, Onu_z/Ocb_z shift, z~0 check & bit-exact massless parity."""
    fb_cb_a = float(Planck18.Ob0) / float(Planck18.Om0)
    for label, gp, gh in cosmo_pairs:
        for g in (gp, gh):
            fb_cb, fb_tot = np.asarray(g.baryon_fraction(use_cb=True)), np.asarray(g.baryon_fraction(use_cb=False))
            if label == "astropy_planck18":
                rel = fb_cb / fb_tot - 1.0
                npt.assert_allclose(fb_cb, fb_cb_a, rtol=1e-12)
                npt.assert_allclose(fb_cb, fb_cb[0], rtol=1e-13)
                npt.assert_allclose(rel, np.asarray(g.Onu_z / g.Ocb_z), rtol=1e-13)
                assert np.all(fb_cb > fb_tot) and np.all((rel > 0.0044) & (rel < 0.0048))
            else:
                assert np.array_equal(fb_cb, fb_tot), "Massless baryon_fraction must be bit-identical."
                npt.assert_allclose(fb_cb, 0.0490 / 0.3111, rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_z0 = Cosmology(np.array([1e-4, 0.5]), np.geomspace(1e-3, 1.0, 21), np.geomspace(1e11, 1e14, 21)).to_jax_grid()
    npt.assert_allclose(float(g_z0.baryon_fraction(use_cb=True)[0]), fb_cb_a, rtol=1e-12)
    npt.assert_allclose(float(g_z0.baryon_fraction(use_cb=True)[0] / g_z0.baryon_fraction(use_cb=False)[0]) - 1.0, 0.00455, rtol=0.02)


# 6. E(z) radiation+mnu excess, high sum m_nu=0.30 eV & Flatw0waCDM oracles
def test_ez_radiation_mnu_and_w0wa_high_mnu_oracles() -> None:
    """High-z E(z) excess vs. flat m+Lambda, high sum m_nu=0.30 eV & Flatw0waCDM."""
    ks, mh, zs_hi, zs_w = np.geomspace(1e-3, 2.0, 25), np.geomspace(1e11, 1e14, 21), np.array([0.5, 1.0, 2.0, 5.0, 10.0]), np.array([0.3, 0.8, 1.5, 3.0])
    w0wa = Flatw0waCDM(H0=67.66, Om0=0.30966, Ob0=0.04897, w0=-0.85, wa=-0.60, Tcmb0=2.7255, Neff=3.046, m_nu=[0.0, 0.0, 0.06] * u.eV)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_ez = Cosmology(zs_hi, ks, mh).to_jax_grid()
        c_hp = Cosmology(zs_w, ks, mh, astropy_cosmo=Planck18, mnu=0.30, n_massive_neutrinos=3, use_little_h=False)
        h = c_hp.h
        g_hp, g_hh = c_hp.to_jax_grid(), Cosmology(zs_w, ks / h, mh * h, astropy_cosmo=Planck18, mnu=0.30, n_massive_neutrinos=3, use_little_h=True).to_jax_grid()
        g_w = Cosmology(zs_w, ks, mh, astropy_cosmo=w0wa, use_little_h=False).to_jax_grid()
    ez_ex = np.asarray(g_ez.Ez)
    rel_ex = ez_ex / np.sqrt(float(g_ez.Om0) * (1.0 + zs_hi) ** 3 + float(g_ez.Ode0)) - 1.0
    assert np.all(rel_ex > 0.0) and np.all(np.diff(rel_ex) > 0.0) and 1e-4 <= rel_ex[0] <= 3e-4 and 1e-3 <= rel_ex[-1] <= 1.6e-3
    npt.assert_allclose(ez_ex, np.asarray(Planck18.efunc(zs_hi), dtype=np.float64), rtol=5e-5)
    assert np.all(np.asarray(g_ez.Om_z) > float(g_ez.Om0) * (1.0 + zs_hi) ** 3 / ez_ex**2)
    fb_cb_exp = float(Planck18.Ob0) / float(Planck18.Om0)
    for g in (g_hp, g_hh):
        rel = np.asarray(g.baryon_fraction(use_cb=True) / g.baryon_fraction(use_cb=False) - 1.0)
        npt.assert_allclose(g.baryon_fraction(use_cb=True), fb_cb_exp, rtol=1e-12)
        npt.assert_allclose(rel, np.asarray(g.Onu_z / g.Ocb_z), rtol=1e-13)
        assert np.all((rel > 0.022) & (rel < 0.024))
    npt.assert_allclose(g_hh.Ez, g_hp.Ez, rtol=1e-12)
    for cb in (True, False):
        npt.assert_allclose(g_hh.baryon_fraction(use_cb=cb), g_hp.baryon_fraction(use_cb=cb), rtol=1e-12)
    npt.assert_allclose(g_hh.rho_crit_comoving_grid / g_hh.mean_cb_density0_grid, g_hp.rho_crit_comoving_grid / g_hp.mean_cb_density0_grid, rtol=1e-12)
    ez_w = np.asarray(g_w.Ez)
    npt.assert_allclose(ez_w, np.asarray(w0wa.efunc(zs_w), dtype=np.float64), rtol=1e-4)
    assert float(np.max(np.abs(ez_w / np.sqrt(float(g_w.Om0) * (1.0 + zs_w) ** 3 + float(g_w.Ode0)) - 1.0))) > 0.01
    npt.assert_allclose(g_w.baryon_fraction(use_cb=True), 0.04897 / 0.30966, rtol=1e-12)
    npt.assert_allclose(g_w.baryon_fraction(use_cb=True) / g_w.baryon_fraction(use_cb=False) - 1.0, g_w.Onu_z / g_w.Ocb_z, rtol=1e-13)
    npt.assert_allclose(g_w.rho_crit_comoving_grid / g_w.mean_density0_grid, ez_w**2 / (float(g_w.Om0) * (1.0 + zs_w) ** 3), rtol=1e-14)


# 7. Canonical W_mu & Limber C_mumu h-invariance vs. legacy h^4 bias
def test_canonical_w_mu_limber_c_mumu_and_legacy_h4_bias(cosmo_pairs) -> None:
    """Canonical W_mu scales as 1/h and C_mumu is h-invariant; legacy fails by h^2 / h^4."""
    ells = np.array([50.0, 200.0, 500.0, 1000.0])
    for label, gp, gh in cosmo_pairs:
        h, zs = float(gp.h), np.asarray(gp.z)
        pz_raw = np.exp(-0.5 * ((zs - 1.0) / 0.35) ** 2)
        pz = jnp.asarray(pz_raw / float(simpson_integrate(jnp.asarray(pz_raw), gp.w_z)))
        alpha = jnp.asarray(1.5 + 0.3 * zs)
        wp, wh = _canonical_w_mu(gp, pz, alpha), _canonical_w_mu(gh, pz, alpha)
        assert float(jnp.max(wp)) > 0.0
        npt.assert_allclose(wh, wp / h, rtol=1e-13, atol=1e-15, err_msg=label)
        clp, clh = _limber_c_mumu(gp, wp, ells), _limber_c_mumu(gh, wh, ells)
        assert np.all(np.asarray(clp) > 0.0)
        npt.assert_allclose(clh, clp, rtol=1e-13, atol=0.0, err_msg=label)
        wlp, wlh = legacy_compute_Wmu(zs, np.asarray(pz), np.asarray(alpha), _legacy_ns(gp)), legacy_compute_Wmu(zs, np.asarray(pz), np.asarray(alpha), _legacy_ns(gh))
        nz = wlp != 0.0
        npt.assert_allclose(wlh[nz] / wlp[nz], h, rtol=1e-13, err_msg=label)
        npt.assert_allclose(_limber_c_mumu(gh, jnp.asarray(wlh), ells) / _limber_c_mumu(gp, jnp.asarray(wlp), ells), h**4, rtol=1e-13, err_msg=label)


# 8. Canonical BAR h-invariance vs. legacy h^1.1 bias
def test_canonical_bar_h_invariance_and_legacy_h1p1_bias(cosmo_pairs) -> None:
    """Canonical BAR is h-invariant; legacy _compute_BAR_grid scales as h^1.1 (~0.651)."""
    _bar = lambda g: 46.1 * (g.Mh_msun[:, None] / 1e12) ** 1.1 * (1.0 + 1.11 * g.z[None]) * g.Ez[None] * g.baryon_fraction(use_cb=True)[None]  # noqa: E731
    for label, gp, gh in cosmo_pairs:
        bp, bh = np.asarray(_bar(gp)), np.asarray(_bar(gh))
        npt.assert_allclose(bh, bp, rtol=1e-12, atol=0.0, err_msg=label)
        blp, blh = np.squeeze(legacy_compute_BAR_grid(_legacy_ns(gp)), axis=0), np.squeeze(legacy_compute_BAR_grid(_legacy_ns(gh)), axis=0)
        ratio = blh / blp
        npt.assert_allclose(ratio, float(gp.h) ** 1.1, rtol=1e-13, err_msg=label)
        assert 0.64 < float(np.mean(ratio)) < 0.66
        if label == "astropy_planck18":
            zs = np.asarray(gp.z)
            shift = np.asarray(gp.baryon_fraction(use_cb=True) / gp.baryon_fraction(use_cb=False)) * (np.asarray(gp.Ez) / np.sqrt(float(gp.Om0) * (1.0 + zs) ** 3 + float(gp.Ode0)))
            npt.assert_allclose(bp / blp, np.broadcast_to(shift[None], bp.shape), rtol=1e-13)


# 9. Phase-2 exact analytic 1st & 2nd derivatives
def test_phase2_exact_analytic_1st_2nd_derivatives() -> None:
    """jax.grad & jax.hessian match closed-form derivatives across all 8 Phase-2 leaves."""
    for uh in (False, True):
        _b = lambda **kw: _make_p2(use_little_h=uh, **kw)  # noqa: E731
        g0 = _b()
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(H0=x).Ez))(_H0_0), -jnp.sum(_HZ_0) / _H0_0**2, rtol=1e-13)
        npt.assert_allclose(jax.hessian(lambda x: jnp.sum(_b(H0=x).Ez))(_H0_0), 2.0 * jnp.sum(_HZ_0) / _H0_0**3, rtol=1e-13)
        npt.assert_allclose(jax.grad(lambda x: _b(H0=x).H0_over_c_grid)(_H0_0), 0.0 if uh else 1.0 / _C_KM_S, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.grad(lambda x: jnp.float64(_b(H0=x).density_h_factor))(_H0_0), -2e4 / _H0_0**3 if uh else 0.0, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.hessian(lambda x: jnp.float64(_b(H0=x).density_h_factor))(_H0_0), 6e4 / _H0_0**4 if uh else 0.0, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(H0=x).Mh_msun))(_H0_0), -jnp.sum(g0.Mh_msun) / _H0_0 if uh else 0.0, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(H0=x).log10Mh_msun))(_H0_0), -_MH_0.size / (_H0_0 * math.log(10.0)) if uh else 0.0, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(H0=x).k_mpc_inv))(_H0_0), jnp.sum(_K_0) / 100.0 if uh else 0.0, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.grad(lambda kv: jnp.sum(_b(k=kv).k_mpc_inv))(_K_0), np.full(_K_0.shape, float(_H0_0 / 100.0) if uh else 1.0), rtol=1e-13)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(H0=x).dchi_dz_mpc))(_H0_0), 0.0, atol=1e-14)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(H0=x, dchi_dz=g0.dchi_dz).dchi_dz_mpc))(_H0_0), -jnp.sum(g0.dchi_dz_mpc) / _H0_0 if uh else 0.0, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(Hz=x).Ez))(_HZ_0), np.full(3, 1.0 / float(_H0_0)), rtol=1e-13)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(Hz=x).dchi_dz))(_HZ_0), -g0.dchi_dz / _HZ_0, rtol=1e-13)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(Hz=x).dchi_dz_mpc))(_HZ_0), -_C_KM_S / _HZ_0**2, rtol=1e-13)
        npt.assert_allclose(jnp.diag(jax.hessian(lambda x: jnp.sum(_b(Hz=x).dchi_dz_mpc))(_HZ_0)), 2.0 * _C_KM_S / _HZ_0**3, rtol=1e-13)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(z=x).rho_crit_comoving_grid))(_Z_0), -3.0 * g0.rho_crit_comoving_grid / (1.0 + _Z_0), rtol=1e-13)
        npt.assert_allclose(jnp.diag(jax.hessian(lambda x: jnp.sum(_b(z=x).rho_crit_comoving_grid))(_Z_0)), 12.0 * g0.rho_crit_comoving_grid / (1.0 + _Z_0) ** 2, rtol=1e-13)
        for cb in (True, False):
            npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(Ob_z=x).baryon_fraction(use_cb=cb)))(_OB_0), 1.0 / (_OCB_0 if cb else _OM_0), rtol=1e-13)
            npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(Ocb_z=x).baryon_fraction(use_cb=cb)))(_OCB_0), -_OB_0 / _OCB_0**2 if cb else 0.0, rtol=1e-13, atol=1e-15)
            npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(Om_z=x).baryon_fraction(use_cb=cb)))(_OM_0), 0.0 if cb else -_OB_0 / _OM_0**2, rtol=1e-13, atol=1e-15)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(lagrangian_radius(_b(Mh=x))))(_MH_0), lagrangian_radius(g0) / (3.0 * _MH_0), rtol=1e-13)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(r_delta(_b(Mh=x), 200.0)))(_MH_0), jnp.sum(r_delta(g0, 200.0), axis=1) / (3.0 * _MH_0), rtol=1e-13)
        npt.assert_allclose(jax.grad(lambda x: jnp.sum(_b(chi=x).geom_factor))(_CHI_0), -2.0 * g0.geom_factor / _CHI_0, rtol=1e-13)
        npt.assert_allclose(jnp.diag(jax.hessian(lambda x: jnp.sum(_b(chi=x).geom_factor))(_CHI_0)), 6.0 * g0.geom_factor / _CHI_0**2, rtol=1e-13)


# 10. Joint 8-param Phase-2 grad, JVP & Hessian vs. central FD
def test_phase2_joint_observable_grad_jvp_hessian_vs_fd() -> None:
    """grad, jvp & symmetric Hessian match central FD across both h conventions."""
    tangent, th_np = jnp.array([0.3, -0.7, 0.2, 0.05, -0.04, 0.02, 0.15, -50.0]), np.asarray(_THETA_0)
    for uh in (False, True):
        g_ad = np.asarray(_joint_grad(_THETA_0, uh))
        assert np.all(np.isfinite(g_ad))
        npt.assert_allclose(g_ad, _central_fd(lambda t, _u=uh: _joint_fn(jnp.asarray(t), use_little_h=_u), th_np), rtol=1e-8, atol=1e-10)
        _, jvp_v = jax.jvp(functools.partial(_joint_obs, use_little_h=uh), (_THETA_0,), (tangent,))
        npt.assert_allclose(float(jvp_v), float(jnp.dot(g_ad, tangent)), rtol=1e-12)
        h_ad = np.asarray(_joint_hess(_THETA_0, uh))
        assert np.all(np.isfinite(h_ad))
        npt.assert_allclose(h_ad, h_ad.T, rtol=1e-13, atol=1e-13)
        h_fd = np.zeros_like(h_ad)
        for j in range(th_np.size):
            step, tp, tm = 1e-5 * max(1.0, abs(float(th_np[j]))), th_np.copy(), th_np.copy()
            tp[j] += step
            tm[j] -= step
            h_fd[:, j] = (np.asarray(_joint_grad(jnp.asarray(tp), uh)) - np.asarray(_joint_grad(jnp.asarray(tm), uh))) / (2.0 * step)
        npt.assert_allclose(h_ad, h_fd, rtol=1e-7, atol=1e-9)


# 11. H0_over_c_grid exact zero higher derivatives & pytree-leaf grad
def test_h0_over_c_grid_zero_higher_derivs_and_pytree_grad() -> None:
    """H0_over_c_grid(use_little_h=True) has exact 0.0 1st/2nd/3rd d/dH0 & pytree grads."""
    for h0_val in (67.66, 1e-10):
        h0 = jnp.float64(h0_val)
        npt.assert_allclose(float(_h0c_fn(h0)), 100.0 / _C_KM_S, rtol=1e-15, atol=0.0)
        assert all(float(fn(h0)) == 0.0 and math.isfinite(float(fn(h0))) for fn in (_h0c_d1, _h0c_d2, _h0c_d3))
        for uh in (True, False):
            gt = jax.grad(lambda g: g.H0_over_c_grid)(_make_p2(H0=h0, Hz=_HZ_0[:2], z=_Z_0[:2], Ocb_z=_OCB_0[:2], Om_z=_OM_0[:2], Ob_z=_OB_0[:2], Mh=_MH_0[:2], chi=_CHI_0[:2], use_little_h=uh))
            assert float(gt.h) == 0.0
            npt.assert_allclose(float(gt.H0), 0.0 if uh else 1.0 / _C_KM_S, rtol=1e-15, atol=0.0)


# 12. baryon_fraction VJP/JVP NaN & shared-param 0*inf=NaN isolation
def test_baryon_fraction_vjp_jvp_nan_and_inf_isolation() -> None:
    """Traced denom<=0, inf & NaN never poison valid siblings or shared-scalar VJPs/JVPs."""
    Ob4, den4, oth4, vmask = jnp.array([0.06, 0.08, 0.11, 0.14]), jnp.array([0.38, 0.0, 0.72, -0.05]), jnp.array([0.40, 0.55, 0.75, 0.90]), jnp.array([True, False, True, False])
    exp_ob, exp_den = np.array([1.0 / 0.38, 0.0, 1.0 / 0.72, 0.0]), np.array([-0.06 / 0.38**2, 0.0, -0.11 / 0.72**2, 0.0])
    exp_jvp = 1.0 / np.array([0.38, 0.72]) - 0.5 * np.array([0.06, 0.11]) / np.array([0.38, 0.72]) ** 2
    s0, ob_v, dsc, oth2 = jnp.float64(0.30), 0.04, 0.80, jnp.array([0.50, 0.70])
    exp_gs, exp_gob = -ob_v / (dsc * 0.30**2), np.array([0.0, 1.0 / (dsc * 0.30)])
    for cb in (True, False):
        for uh in (False, True):
            # Part A: denom <= 0 sibling NaN isolation (masked loss, sliced loss & JVP)
            fb4 = np.asarray(_fb4_jit(Ob4, den4, oth4, cb, uh))
            assert np.isnan(fb4[1]) and np.isnan(fb4[3])
            npt.assert_allclose(fb4[[0, 2]], np.asarray(Ob4)[[0, 2]] / np.asarray(den4)[[0, 2]], rtol=1e-14)
            for go, gd in (_fb4_gmask(Ob4, den4, oth4, vmask, cb, uh), _fb4_gslc(Ob4, den4, oth4, cb, uh)):
                assert np.all(np.isfinite(np.asarray(go))) and np.all(np.isfinite(np.asarray(gd)))
                npt.assert_allclose(go, exp_ob, rtol=1e-13, atol=1e-15)
                npt.assert_allclose(gd, exp_den, rtol=1e-13, atol=1e-15)
            pr, tn = [np.asarray(a) for a in _fb4_jvp(Ob4, den4, oth4, cb, uh)]
            assert np.isnan(pr[1]) and np.isnan(pr[3]) and np.all(np.isfinite(tn[[0, 2]]))
            npt.assert_allclose(tn[[0, 2]], exp_jvp, rtol=1e-13)
            # Part B: shared-scalar 0*inf=NaN isolation across ob_inf/denom_inf/denom_nan/ob_nan
            for case in ("ob_inf", "denom_inf", "denom_nan", "ob_nan"):
                ob_b = jnp.array([jnp.inf if case == "ob_inf" else (jnp.nan if case == "ob_nan" else 0.05), ob_v])
                fbs = np.asarray(_fbs_jit(s0, ob_b, oth2, dsc, case, cb, uh))
                assert np.isnan(fbs[0])
                npt.assert_allclose(fbs[1], ob_v / (dsc * 0.30), rtol=1e-14)
                gs, gob = _fbs_grad(s0, ob_b, oth2, dsc, case, cb, uh)
                assert math.isfinite(float(gs)) and np.all(np.isfinite(np.asarray(gob))), f"leak in {case}"
                npt.assert_allclose(float(gs), exp_gs, rtol=1e-13)
                npt.assert_allclose(np.asarray(gob), exp_gob, rtol=1e-13, atol=1e-15)
                _, tns = _fbs_jvp(s0, ob_b, oth2, dsc, case, cb, uh)
                assert math.isfinite(float(tns[1]))
                npt.assert_allclose(float(tns[1]), exp_gs + exp_gob[1] * 0.5, rtol=1e-13)
