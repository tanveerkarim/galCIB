"""Physics and numerical verification tests for pure-JAX CIB SFR (Unit 1).

Tests ``galCIB.physics.cib.sfr`` against independent oracles:
1. Legacy NumPy parity (``_compute_BAR_grid``, ``SFRModel``, ``CIBModel``).
2. Independent adaptive ``scipy.integrate.quad`` oracle for ``Nm_sub=99``.
3. Strict little-h invariance of ``BAR``, ``sfr_cen``, ``sfr_sub``, ``sfr_tot``.
4. Massive-neutrino ``use_cb`` and exact ``E(z)`` Step-0 BAR shifts.
5. Analytic efficiency identities, M21/Y23 equivalence, SHMF properties, and
   subhalo SFR physical bounds/limits.
6. ``jax.grad`` vs central finite differences for all 6 parameters, extreme-tail
   1st/2nd-order AD finiteness, and jitted VJP isolation of invalid siblings.
"""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gamma, gammainc

from galCIB.cib.cibmodel import CIBModel
from galCIB.cib.sfrmodel import SFRModel
from galCIB.cib.utils import _compute_BAR_grid
from galCIB.numerics.config import enable_x64
from galCIB.numerics.quadrature import simpson_integrate, simpson_weights
from galCIB.physics.cib.sfr import (
    DEFAULT_FSUB, DEFAULT_LOG10_M_MIN, M21_SFR_SPEC, Y23_SFR_SPEC,
    baryon_accretion_rate, eta_m21, eta_y23, evaluate_sfr, tinker_wetzel10_shmf,
)

enable_x64()

_LN10 = math.log(10.0)
_PARAM_NAMES = ("eta_max", "log10Mpeak", "sigmaM0", "tau", "zc", "mup_Mpeak")
_ZEVOL_NAMES = ("tau", "zc", "mup_Mpeak")

# Module-level jitted callables (compiled once, reused across tests)
_eval_m21_jit = jax.jit(lambda g, p: evaluate_sfr(g, p, model="M21"))
_eval_y23_jit = jax.jit(lambda g, p: evaluate_sfr(g, p, model="Y23"))
_eval_legacy_m21_jit = jax.jit(
    lambda g, p: evaluate_sfr(g, p, model="M21", Nm_sub=98, use_cb=False, use_exact_Ez=False)
)


def _weighted_sfr_loss(grid, params, *, model: str, evolve_z: bool) -> jax.Array:
    res = evaluate_sfr(grid, params, model=model, evolve_z=evolve_z)
    w_m = jnp.linspace(0.5, 1.5, grid.Mh.shape[0], dtype=jnp.float64)[:, None]
    w_z = jnp.linspace(1.2, 0.8, grid.z.shape[0], dtype=jnp.float64)[None, :]
    return jnp.sum(w_m * w_z * (res.sfr_cen + 2.5 * res.sfr_sub))


_loss_and_grad = {
    (m, ez): jax.jit(jax.value_and_grad(lambda p, g, _m=m, _ez=ez: _weighted_sfr_loss(g, p, model=_m, evolve_z=_ez)))
    for m in ("M21", "Y23")
    for ez in (True, False)
}

_eta_m21_d1_lm = jax.jit(jax.grad(lambda lm, s: eta_m21(lm, 0.8, 0.42, 12.0, s, 0.5, 1.5), 0))
_eta_m21_d2_lm = jax.jit(jax.grad(lambda lm, s: _eta_m21_d1_lm(lm, s), 0))
_eta_m21_d1_s = jax.jit(jax.grad(lambda lm, s: eta_m21(lm, 0.8, 0.42, 12.0, s, 0.5, 1.5), 1))
_eta_m21_d2_s = jax.jit(jax.grad(lambda lm, s: _eta_m21_d1_s(lm, s), 1))
_eta_y23_d1_lm = jax.jit(jax.grad(lambda lm, s: eta_y23(lm, 0.8, 1.0, 12.0, s, 0.5, 2.15), 0))
_eta_y23_d2_lm = jax.jit(jax.grad(lambda lm, s: _eta_y23_d1_lm(lm, s), 0))
_shmf_d1 = jax.jit(jax.grad(tinker_wetzel10_shmf))
_shmf_d2 = jax.jit(jax.grad(_shmf_d1))

_vjp_bad_z_m21 = jax.jit(jax.grad(lambda e, lmp, s0, t, zc: eta_m21(13.5, jnp.array([0.0, 1.0]), e, lmp, s0, t, zc)[1], (0, 1, 2, 3, 4)))
_vjp_bad_z_y23 = jax.jit(jax.grad(lambda e, lmp, s0, t, zc: eta_y23(13.5, jnp.array([0.0, 1.0]), e, lmp, s0, t, zc)[1], (0, 1, 2, 3, 4)))
_vjp_all_m21 = jax.jit(jax.grad(lambda z, s0, t, zc, mup: eta_m21(13.5, z, 0.42, 12.5, s0, t, zc, mup_Mpeak=mup)[1], (0, 1, 2, 3, 4)))
_vjp_all_y23 = jax.jit(jax.grad(lambda z, s0, t, zc, mup: eta_y23(13.5, z, 1.0, 12.5, s0, t, zc, mup_Mpeak=mup)[1], (0, 1, 2, 3, 4)))
_sfr_sub_jacfwd_emax = {
    m: jax.jit(jax.jacfwd(lambda em, g, p, _m=m: evaluate_sfr(g, {**p, "eta_max": em}, model=_m).sfr_sub))
    for m in ("M21", "Y23")
}
_sfr_sub_grad_emax = {
    m: jax.jit(jax.grad(lambda em, g, p, w, _m=m: jnp.sum(w * evaluate_sfr(g, {**p, "eta_max": em}, model=_m).sfr_sub)))
    for m in ("M21", "Y23")
}


# 1. Legacy NumPy parity (massless Planck18, use_cb=False, use_exact_Ez=False)
def test_legacy_numpy_parity_bar_sfr_cen_and_sub(camb_cosmo_massless, camb_grid_massless):
    """JAX BAR (<1e-14), sfr_cen (<1e-12), and sfr_sub (<1e-12) match legacy NumPy."""
    bar_jax = np.asarray(baryon_accretion_rate(camb_grid_massless, use_cb=False, use_exact_Ez=False))
    np.testing.assert_allclose(bar_jax, _compute_BAR_grid(camb_cosmo_massless)[0], rtol=1e-14, atol=0.0)

    params = M21_SFR_SPEC.defaults()
    theta_sfr = tuple(params[k] for k in ("eta_max", "log10Mpeak", "sigmaM0", "tau", "zc"))
    hod_stub = SimpleNamespace(
        cosmo=camb_cosmo_massless, z_ratio=camb_cosmo_massless.z / (1.0 + camb_cosmo_massless.z)
    )
    snu_stub = SimpleNamespace(survey=None, cosmo=camb_cosmo_massless)
    sfr_legacy = SFRModel("M21", hod_stub, fsub=DEFAULT_FSUB)
    cib_legacy = CIBModel(hod_stub, sfr_legacy, snu_stub, Nm_sub=98)

    sfr_cen_ref = sfr_legacy(theta_sfr)
    djsub_ref = cib_legacy._compute_djsub(sfr_cen_ref, np.ones((1, len(camb_cosmo_massless.z))), theta_sfr)
    sfr_sub_ref = (djsub_ref / cib_legacy.geom_prefact_over_KC)[0]

    res_jax = _eval_legacy_m21_jit(camb_grid_massless, params)
    # atol=1e-30 avoids conditioning noise on ~1e-265 deep Gaussian-tail entries
    np.testing.assert_allclose(np.asarray(res_jax.sfr_cen), sfr_cen_ref, rtol=1e-12, atol=1e-30)
    np.testing.assert_allclose(np.asarray(res_jax.sfr_sub), sfr_sub_ref, rtol=1e-12, atol=1e-30)


# 2. Independent adaptive scipy.integrate.quad oracle for Nm_sub=99
def _quad_sfr_sub_oracle(grid, iM: int, iz: int, model: str, params: dict) -> float:
    """First-principles scalar adaptive quadrature oracle for subhalo SFR."""
    M_h = float(grid.Mh_msun[iM])
    M_hc = (1.0 - DEFAULT_FSUB) * M_h
    zi = float(grid.z[iz])
    z_fac = 46.1 * (1.0 + 1.11 * zi) * float(grid.Ez[iz]) * float(grid.baryon_fraction(use_cb=True)[iz])
    emax, sig0 = float(params["eta_max"]), float(params["sigmaM0"])
    lmp = float(params["log10Mpeak"]) + (zi / (1.0 + zi)) * float(params["mup_Mpeak"])
    dz = max(0.0, float(params["zc"]) - zi)
    sig_hi = sig0 * (1.0 - (float(params["tau"]) / float(params["zc"])) * dz) if model == "Y23" else sig0 - float(params["tau"]) * dz

    def sfr_scalar(log10m: float) -> float:
        m = 10.0**log10m
        u = _LN10 * (log10m - lmp) / (sig0 if log10m < lmp else sig_hi)
        eta = 0.0 if abs(u) >= 40.0 else emax * math.exp(-0.5 * u * u)
        return eta * ((m / 1e12) ** 1.1) * z_fac

    sfr_c = sfr_scalar(math.log10(M_hc))

    def integrand(log10m: float) -> float:
        m = 10.0**log10m
        x = m / M_h
        shmf = 0.30 * _LN10 * (x**-0.7) * math.exp(-9.9 * (x**2.5))
        return min(sfr_scalar(log10m), (m / M_hc) * sfr_c) * shmf

    a, b = DEFAULT_LOG10_M_MIN, math.log10(M_hc)
    val, _ = quad(integrand, a, b, points=[lmp] if a < lmp < b else None, epsrel=1e-10, limit=200)
    return val


@pytest.mark.parametrize("model,spec,eval_fn", [
    ("M21", M21_SFR_SPEC, _eval_m21_jit),
    ("Y23", Y23_SFR_SPEC, _eval_y23_jit),
])
def test_subhalo_quadrature_matches_scipy_quad(camb_grid_mnu, model, spec, eval_fn):
    """Default Nm_sub=99 Simpson quadrature agrees with scipy.integrate.quad to < 1e-3."""
    params = spec.defaults()
    sfr_sub = np.asarray(eval_fn(camb_grid_mnu, params).sfr_sub)
    max_rel = max(
        abs(sfr_sub[iM, iz] - (q := _quad_sfr_sub_oracle(camb_grid_mnu, iM, iz, model, params))) / q
        for iM in (20, 40, 50, 60, 65)  # log10(Mh/Msun) = 10, 12, 13, 14, 14.5
        for iz in (2, 6, 10, 15)        # z ~ 0.45, 1.24, 2.02, 3.01
    )
    assert max_rel < 1e-3, f"{model}: worst Nm_sub=99 vs quad rel err = {max_rel:.3e}"


# 3. Strict h-invariance (use_little_h=False vs use_little_h=True)
def test_strict_h_invariance_bar_and_sfr(camb_grid_mnu, camb_grid_mnu_h):
    """k_mpc_inv, BAR, and sfr_cen/sfr_sub/sfr_tot (incl. evolve_z=False, f_sub=0) are h-invariant."""
    np.testing.assert_allclose(
        np.asarray(camb_grid_mnu_h.k_mpc_inv), np.asarray(camb_grid_mnu.k_mpc_inv), rtol=1e-14, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(baryon_accretion_rate(camb_grid_mnu_h)),
        np.asarray(baryon_accretion_rate(camb_grid_mnu)),
        rtol=1e-12,
        atol=0.0,
    )
    log10_h = math.log10(float(camb_grid_mnu.h))
    for spec, eval_fn in ((M21_SFR_SPEC, _eval_m21_jit), (Y23_SFR_SPEC, _eval_y23_jit)):
        p_phys = {**spec.defaults(), "mup_Mpeak": 0.25}
        p_h = {**p_phys, "log10Mpeak": p_phys["log10Mpeak"] + log10_h}
        r_phys, r_h = eval_fn(camb_grid_mnu, p_phys), eval_fn(camb_grid_mnu_h, p_h)
        for attr in ("sfr_cen", "sfr_sub", "sfr_tot"):
            np.testing.assert_allclose(
                np.asarray(getattr(r_h, attr)), np.asarray(getattr(r_phys, attr)), rtol=1e-12, atol=1e-30
            )
    # Also verify evolve_z=False and f_sub=0.0 h-invariance
    p_m21 = M21_SFR_SPEC.defaults()
    p_m21_h = {**p_m21, "log10Mpeak": p_m21["log10Mpeak"] + log10_h}
    for kw in ({"evolve_z": False}, {"f_sub": 0.0}):
        ra = evaluate_sfr(camb_grid_mnu, p_m21, model="M21", **kw)
        rb = evaluate_sfr(camb_grid_mnu_h, p_m21_h, model="M21", **kw)
        np.testing.assert_allclose(np.asarray(rb.sfr_cen), np.asarray(ra.sfr_cen), rtol=1e-12, atol=1e-30)
        np.testing.assert_allclose(np.asarray(rb.sfr_sub), np.asarray(ra.sfr_sub), rtol=1e-12, atol=1e-30)


# 4. Massive-neutrino & exact E(z) Step-0 BAR shifts
def test_massive_neutrino_and_exact_ez_shifts(camb_grid_mnu):
    """BAR exhibits +0.455% use_cb shift and monotonically rising exact-E(z) shift."""
    bar_cb = np.asarray(baryon_accretion_rate(camb_grid_mnu, use_cb=True, use_exact_Ez=True))
    bar_mm = np.asarray(baryon_accretion_rate(camb_grid_mnu, use_cb=False, use_exact_Ez=True))
    bar_flat = np.asarray(baryon_accretion_rate(camb_grid_mnu, use_cb=True, use_exact_Ez=False))

    cb_shift = bar_cb / bar_mm - 1.0
    expected_cb = np.broadcast_to(np.asarray(camb_grid_mnu.Om_z / camb_grid_mnu.Ocb_z - 1.0)[None, :], cb_shift.shape)
    np.testing.assert_allclose(cb_shift, expected_cb, rtol=1e-13, atol=1e-15)
    assert np.all((cb_shift > 0.004) & (cb_shift < 0.005))
    assert math.isclose(float(cb_shift[0, 0]), 0.00455, rel_tol=0.02)

    ez_ratio = bar_cb / bar_flat
    ez_flat = np.sqrt(
        float(camb_grid_mnu.Om0) * (1.0 + np.asarray(camb_grid_mnu.z)) ** 3 + float(camb_grid_mnu.Ode0)
    )
    expected_ez = np.broadcast_to((np.asarray(camb_grid_mnu.Ez) / ez_flat)[None, :], ez_ratio.shape)
    np.testing.assert_allclose(ez_ratio, expected_ez, rtol=1e-13, atol=0.0)
    assert np.all(ez_ratio[0, :] > 1.0) and np.all(np.diff(ez_ratio[0, :]) > 0.0)


# 5. Analytic properties, SHMF scaling, and subhalo SFR physical bounds
def test_efficiency_analytic_identities_and_m21_y23_equivalence():
    """Peak value, symmetry, mup_Mpeak shift, M21<->Y23 equivalence, evolve_z=False."""
    z = jnp.array([0.2, 0.9, 1.5, 2.5, 3.8])
    emax, lmp0, sig0, tau_m21, zc, mup = 0.42, 12.5, 1.8, 0.7, 1.5, 0.6
    lmp_z = lmp0 + (z / (1.0 + z)) * mup

    # Peak efficiency eta(M_peak(z), z) == eta_max and 1-sigma points == eta_max * exp(-0.5)
    np.testing.assert_allclose(np.asarray(eta_m21(lmp_z, z, emax, lmp0, sig0, tau_m21, zc, mup_Mpeak=mup)), emax, rtol=1e-15)
    np.testing.assert_allclose(np.asarray(eta_y23(lmp_z, z, emax, lmp0, sig0, 0.4, zc, mup_Mpeak=mup)), emax, rtol=1e-15)
    sig_hi_m21 = sig0 - tau_m21 * jnp.maximum(0.0, zc - z)
    sig_hi_y23 = sig0 * (1.0 - (0.4 / zc) * jnp.maximum(0.0, zc - z))
    exp_mhalf = emax * math.exp(-0.5)
    for fn, sh in ((eta_m21, sig_hi_m21), (eta_y23, sig_hi_y23)):
        tau_i = tau_m21 if fn is eta_m21 else 0.4
        np.testing.assert_allclose(np.asarray(fn(lmp_z - sig0 / _LN10, z, emax, lmp0, sig0, tau_i, zc, mup_Mpeak=mup)), exp_mhalf, rtol=1e-14)
        np.testing.assert_allclose(np.asarray(fn(lmp_z + sh / _LN10, z, emax, lmp0, sig0, tau_i, zc, mup_Mpeak=mup)), exp_mhalf, rtol=1e-14)

    # Cancellation-free Y23 sigma_high at z=0, tau=1-1e-12 matches analytic sigmaM0*(1-tau) (< 1e-12)
    tau_edge, s0_edge = 1.0 - 1e-12, 2.0
    sig_exact = s0_edge * (1.0 - tau_edge)
    eta_edge = float(eta_y23(sig_exact / _LN10, 0.0, 1.0, 0.0, s0_edge, tau_edge, 2.15))
    sig_inferred = sig_exact / math.sqrt(-2.0 * math.log(eta_edge))
    assert math.isclose(sig_inferred, sig_exact, rel_tol=1e-12)

    # Symmetry for z >= zc and for tau == 0
    d, z_hi = 0.75, jnp.array([1.5, 2.2, 4.0])
    lmp_hi = lmp0 + (z_hi / (1.0 + z_hi)) * mup
    np.testing.assert_allclose(
        np.asarray(eta_m21(lmp_hi + d, z_hi, emax, lmp0, sig0, tau_m21, zc, mup_Mpeak=mup)),
        np.asarray(eta_m21(lmp_hi - d, z_hi, emax, lmp0, sig0, tau_m21, zc, mup_Mpeak=mup)),
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        np.asarray(eta_y23(lmp0 + d, z, emax, lmp0, sig0, 0.0, zc)),
        np.asarray(eta_y23(lmp0 - d, z, emax, lmp0, sig0, 0.0, zc)),
        rtol=1e-15,
    )

    # Exact M21 additive <-> Y23 Eq. 2.39 multiplicative equivalence: tau_Y23 = tau_M21 * zc / sigmaM0
    lm_grid = jnp.linspace(9.5, 15.0, 23)[:, None]
    np.testing.assert_allclose(
        np.asarray(eta_m21(lm_grid, z[None, :], emax, lmp0, sig0, tau_m21, zc, mup_Mpeak=mup)),
        np.asarray(eta_y23(lm_grid, z[None, :], emax, lmp0, sig0, tau_m21 * zc / sig0, zc, mup_Mpeak=mup)),
        rtol=1e-14,
        atol=0.0,
    )

    # evolve_z=False matches tau=0, mup_Mpeak=0 identically (including z=0.0 where M21 default violates sigma_M>0)
    z_inc0 = jnp.array([0.0, 0.5, 2.0])
    ref_noez = np.asarray(eta_m21(lm_grid, z_inc0[None, :], emax, lmp0, 1.75, 0.0, 1.5, mup_Mpeak=0.0))
    for fn in (eta_m21, eta_y23):
        got = np.asarray(fn(lm_grid, z_inc0[None, :], emax, lmp0, 1.75, 1.17, 1.5, mup_Mpeak=0.8, evolve_z=False))
        np.testing.assert_allclose(got, ref_noez, rtol=1e-15, atol=0.0)


def test_shmf_positivity_monotonicity_and_log10_scaling():
    """Tinker & Wetzel (2010) Eq. 10 positivity, monotone decay, and dN/dlog10m = ln(10)*dN/dlnm."""
    vals = np.asarray(tinker_wetzel10_shmf(jnp.geomspace(1e-5, 5.0, 60)))
    assert np.all(vals > 0.0) and np.all(np.diff(vals) < 0.0)

    x_lo = np.array([1e-5, 1e-4])
    slope = np.diff(np.log(np.asarray(tinker_wetzel10_shmf(x_lo))))[0] / np.diff(np.log(x_lo))[0]
    assert math.isclose(float(slope), -0.7, abs_tol=1e-6)

    for xv in (0.1, 1.0):
        dN_dlnm = 0.30 * (xv**-0.7) * math.exp(-9.9 * (xv**2.5))
        assert math.isclose(float(tinker_wetzel10_shmf(xv)), _LN10 * dN_dlnm, rel_tol=1e-15)

    # Analytic first-moment check via incomplete gamma: int_0^1 x (dN/dlog10x) dlog10x = int_0^1 (dN/dlog10x / ln10) dx
    m1_analytic = (0.30 / 2.5) * (9.9**-0.12) * float(gamma(0.12) * gammainc(0.12, 9.9))
    m1_quad = quad(lambda x: float(tinker_wetzel10_shmf(x)) / _LN10, 0.0, 1.0, epsrel=1e-11)[0]
    assert math.isclose(m1_quad, m1_analytic, rel_tol=1e-10)


def test_subhalo_sfr_physical_limits_and_cluster_quenched_regime(camb_grid_mnu, synthetic_grid):
    """BAR scaling, cosmic SFRD(z) peak, eta_max linearity, f_sub=0 limit, and cluster cap."""
    # Standalone Fakhouri+2010: BAR(1e12, z=0) == 46.1 * f_b and exact M**1.1 scaling
    g_z0 = synthetic_grid.with_overrides(
        z=synthetic_grid.z.at[0].set(0.0), Hz=synthetic_grid.Hz.at[0].set(synthetic_grid.H0)
    )
    bar_2m = np.asarray(baryon_accretion_rate(g_z0, jnp.array([1e12, 1e13])))
    assert math.isclose(float(bar_2m[0, 0]), 46.1 * float(g_z0.baryon_fraction(use_cb=True)[0]), rel_tol=1e-14)
    np.testing.assert_allclose(bar_2m[1] / bar_2m[0], 10.0**1.1, rtol=1e-14)

    # Cosmic SFRD(z) M21 sanity: peak in z in [1, 3] with 0.05..0.15 Msun yr^-1 Mpc^-3
    res_m21 = _eval_m21_jit(camb_grid_mnu, M21_SFR_SPEC.defaults())
    w_mh = simpson_weights(camb_grid_mnu.log10Mh)
    sfrd_z = np.asarray(simpson_integrate(camb_grid_mnu.hmf_grid * res_m21.sfr_tot, w_mh, axis=0))
    iz_pk = int(np.argmax(sfrd_z))
    assert 1.0 <= float(camb_grid_mnu.z[iz_pk]) <= 3.0 and 0.05 <= float(sfrd_z[iz_pk]) <= 0.15

    p_y23 = Y23_SFR_SPEC.defaults()
    res = _eval_y23_jit(camb_grid_mnu, p_y23)
    res_2x = _eval_y23_jit(camb_grid_mnu, {**p_y23, "eta_max": 2.0 * p_y23["eta_max"]})

    assert np.all(np.asarray(res.sfr_sub) > 0.0)
    np.testing.assert_allclose(np.asarray(res_2x.sfr_cen), 2.0 * np.asarray(res.sfr_cen), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(res_2x.sfr_sub), 2.0 * np.asarray(res.sfr_sub), rtol=1e-14)

    # f_sub = 0 limit: M_hc == M_h, so sfr_cen(f_sub=0) == eta(Mh)*BAR(Mh) > sfr_cen(0.134) for M < M_peak
    res_f0 = evaluate_sfr(camb_grid_mnu, p_y23, model="Y23", f_sub=0.0)
    eta_mh = eta_y23(
        camb_grid_mnu.log10Mh[:, None], camb_grid_mnu.z[None, :],
        p_y23["eta_max"], p_y23["log10Mpeak"], p_y23["sigmaM0"], p_y23["tau"], p_y23["zc"],
    )
    np.testing.assert_allclose(np.asarray(res_f0.sfr_cen), np.asarray(eta_mh * baryon_accretion_rate(camb_grid_mnu)), rtol=1e-14)
    low_m = np.asarray(camb_grid_mnu.log10Mh_msun) < 11.0
    assert np.all(np.asarray(res_f0.sfr_cen)[low_m] > np.asarray(res.sfr_cen)[low_m])

    # Under Maniyar+21/Yan+23 cap min(SFR(m), (m/M_hc)*SFR(M_hc)), sfr_sub/sfr_cen <= C_shmf (~0.8275),
    # rising steeply from dwarf (< 0.1) to quenched cluster masses (> 0.75 at Mh >= 1e14 Msun).
    c_shmf = quad(lambda x: 0.30 * (x**-0.7) * math.exp(-9.9 * (x**2.5)), 0.0, 1.0 - DEFAULT_FSUB)[0] / (1.0 - DEFAULT_FSUB)
    ratio = np.asarray(res.sfr_sub / res.sfr_cen)
    assert np.all(ratio <= c_shmf * (1.0 + 1e-4))
    assert ratio[20, 0] < 0.10 and ratio[60, 0] > 0.75 and ratio[70, 0] > ratio[60, 0] > ratio[20, 0]


# 6. Automatic differentiation, extreme-tail AD, and jitted VJP isolation
@pytest.mark.parametrize("model,base_params", [
    ("M21", {"eta_max": 0.42, "log10Mpeak": 12.6, "sigmaM0": 1.8, "tau": 0.8, "zc": 1.6, "mup_Mpeak": 0.3}),
    ("Y23", {"eta_max": 0.95, "log10Mpeak": 11.9, "sigmaM0": 2.4, "tau": 0.5, "zc": 2.15, "mup_Mpeak": 0.3}),
])
@pytest.mark.parametrize("evolve_z", [True, False])
def test_jax_grad_matches_central_finite_differences(synthetic_grid, model, base_params, evolve_z):
    """jax.grad matches central FD (< 1e-6) for all 6 params; exact 0 for z-evol when evolve_z=False."""
    fn = _loss_and_grad[(model, evolve_z)]
    params_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in base_params.items()}
    val, grads = fn(params_jax, synthetic_grid)
    assert np.isfinite(float(val))

    for name in _PARAM_NAMES:
        g_ad = float(grads[name])
        assert np.isfinite(g_ad), f"{model} (evolve_z={evolve_z}) grad[{name}] not finite"
        if not evolve_z and name in _ZEVOL_NAMES:
            assert g_ad == 0.0
            continue
        eps = 1e-6 * max(1.0, abs(base_params[name]))
        f_plus, _ = fn({**params_jax, name: jnp.asarray(base_params[name] + eps, dtype=jnp.float64)}, synthetic_grid)
        f_minus, _ = fn({**params_jax, name: jnp.asarray(base_params[name] - eps, dtype=jnp.float64)}, synthetic_grid)
        g_fd = (float(f_plus) - float(f_minus)) / (2.0 * eps)
        rel = abs(g_ad - g_fd) / max(1.0, abs(g_fd))
        assert rel < 1e-6, f"{model} (evolve_z={evolve_z}) {name}: AD={g_ad:.8e}, FD={g_fd:.8e}, rel={rel:.2e}"


def test_extreme_tail_1st_and_2nd_order_ad_finiteness():
    """No 0 * inf = NaN in 1st or 2nd order AD at huge |log10M - log10Mpeak| or SHMF x >= 6."""
    s_a = jnp.asarray(1.5, dtype=jnp.float64)
    for lm in (-80.0, 12.0 - 40.0, 12.0 + 40.0, 150.0):
        lm_a = jnp.asarray(lm, dtype=jnp.float64)
        for v in (
            eta_m21(lm_a, 0.8, 0.42, 12.0, s_a, 0.5, 1.5),
            _eta_m21_d1_lm(lm_a, s_a), _eta_m21_d2_lm(lm_a, s_a),
            _eta_m21_d1_s(lm_a, s_a), _eta_m21_d2_s(lm_a, s_a),
            eta_y23(lm_a, 0.8, 1.0, 12.0, s_a, 0.5, 2.15),
            _eta_y23_d1_lm(lm_a, s_a), _eta_y23_d2_lm(lm_a, s_a),
        ):
            assert float(v) == 0.0 and np.isfinite(float(v))

    for x in (6.0, 10.0, 1e6):
        x_a = jnp.asarray(x, dtype=jnp.float64)
        assert float(tinker_wetzel10_shmf(x_a)) == 0.0 and float(_shmf_d1(x_a)) == 0.0 and float(_shmf_d2(x_a)) == 0.0

    x_tiny = jnp.asarray(1e-12, dtype=jnp.float64)
    assert all(np.isfinite(float(f(x_tiny))) for f in (tinker_wetzel10_shmf, _shmf_d1, _shmf_d2))


@pytest.mark.parametrize("model,spec", [("M21", M21_SFR_SPEC), ("Y23", Y23_SFR_SPEC)])
def test_eta_max_zero_boundary_exact_ad(synthetic_grid, model, spec):
    """d(sfr_sub)/d(eta_max) at eta_max=0 matches sfr_sub(eta_max=1) to < 1e-13 (jacfwd & grad)."""
    p = {**spec.defaults(), "tau": 0.6}
    ref_sub = np.asarray(evaluate_sfr(synthetic_grid, {**p, "eta_max": 1.0}, model=model).sfr_sub)
    jac_sub = np.asarray(_sfr_sub_jacfwd_emax[model](jnp.asarray(0.0, dtype=jnp.float64), synthetic_grid, p))
    np.testing.assert_allclose(jac_sub, ref_sub, rtol=1e-13, atol=1e-30)

    w = jnp.linspace(0.5, 1.5, ref_sub.size, dtype=jnp.float64).reshape(ref_sub.shape)
    g_rev = float(_sfr_sub_grad_emax[model](jnp.asarray(0.0, dtype=jnp.float64), synthetic_grid, p, w))
    assert math.isclose(g_rev, float(np.sum(np.asarray(w) * ref_sub)), rel_tol=1e-13)


def test_jitted_vjp_isolation_from_invalid_siblings():
    """Slicing out invalid siblings (sigma_M(0)<=0 or inf params) under jit yields exact finite VJP."""
    # M21 default at z=0 has sigma_high(0) = -0.005 < 0; z=1 is valid
    g_m21 = _vjp_bad_z_m21(0.42, 12.94, 1.75, 1.17, 1.5)
    g_m21_ref = jax.grad(lambda e, lmp, s, t, zc: eta_m21(13.5, 1.0, e, lmp, s, t, zc), (0, 1, 2, 3, 4))(0.42, 12.94, 1.75, 1.17, 1.5)
    for got, ref in zip(g_m21, g_m21_ref):
        assert np.isfinite(float(got))
        np.testing.assert_allclose(float(got), float(ref), rtol=1e-14, atol=0.0)

    # Y23 with tau=1.2 has sigma_high(0) < 0; z=1 (< zc=2.15) has sigma_high(1) > 0
    g_y23 = _vjp_bad_z_y23(1.0, 12.5, 2.0, 1.2, 2.15)
    g_y23_ref = jax.grad(lambda e, lmp, s, t, zc: eta_y23(13.5, 1.0, e, lmp, s, t, zc), (0, 1, 2, 3, 4))(1.0, 12.5, 2.0, 1.2, 2.15)
    for got, ref in zip(g_y23, g_y23_ref):
        assert np.isfinite(float(got))
        np.testing.assert_allclose(float(got), float(ref), rtol=1e-14, atol=0.0)

    # Inf siblings for sigmaM0, tau, zc, mup_Mpeak masked out under jit (no 0*inf=NaN leak)
    base = (0.8, 1.8, 0.5, 1.5, 0.25)
    for vjp_fn, eta_fn, emax in ((_vjp_all_m21, eta_m21, 0.42), (_vjp_all_y23, eta_y23, 1.0)):
        ref_g = jax.grad(
            lambda z, s0, t, zc, mup: eta_fn(13.5, z, emax, 12.5, s0, t, zc, mup_Mpeak=mup),
            (0, 1, 2, 3, 4),
        )(*base)
        for bad_idx in (1, 2, 3, 4):  # sigmaM0, tau, zc, mup_Mpeak
            args = [jnp.array([jnp.inf if i == bad_idx else v, v]) for i, v in enumerate(base)]
            grads = vjp_fn(*args)
            for g_arr, g_ref in zip(grads, ref_g):
                g_np = np.asarray(g_arr)
                assert np.all(np.isfinite(g_np)) and g_np[0] == 0.0
                np.testing.assert_allclose(g_np[1], float(g_ref), rtol=1e-14, atol=0.0)
