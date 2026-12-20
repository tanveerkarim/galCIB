"""Independent physics and numerical tests for Milestone 4 Unit 3 (``pk3d.py``).

1. Exact legacy ``PkBuilder`` parity (``hmalpha=1.0, one_halo_damping=False, include_cross_cen_cen=True``).
2. ``strict_conformity=True`` 1h galaxy auto (undamped Simpson + damped default).
3. Swap symmetry, Option B cross ``cen-cen`` exclusion, and 2h/full-auto Cauchy-Schwarz.
4. Massive-nu 2h pairing, Option ``ii-clean``, ``k_min`` limit, and ``tracer_effective_bias``.
5. Little-``h`` invariance of ``Delta^2(k)`` with ``hmalpha=0.7, one_halo_damping=True``.
6. ``combine_1h_2h``: ``hmalpha=0.7`` boost, ``1.0`` sum, monotonicity, ``1e±200``, zeros, warning.
7. Distinct discrete & continuous cross vs Simpson (``is_auto=False``, Option B & Eq. A13).
8. AD ``grad``/``jvp`` vs FD for ``hmalpha`` (``0.7``, ``1.0``) + Hessian at ``p_1h == p_2h``.
9. AD ``grad``/``jvp`` vs FD for HOD/CIB params + narrow-Gaussian zero-support ``n(z)`` tails.
10. ``NaN`` sibling VJP isolation across all ``pk3d`` entrypoints (incl. damping & ``nonlinear_field``).
11. Mead+2021 §4.3 low-``k`` 1-halo damping: ``k_*`` Simpson oracle, limits, boost fix & AD.
"""

from dataclasses import replace
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import simpson

from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo.profiles import MIXED_PROFILE_SPEC, mixed_profile, nfw_profile
from galCIB.halo.structure import HaloStructure, compute_halo_structure
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.observables import effective_cib_bias
from galCIB.physics.cib.sed import Y23_SED_SPEC
from galCIB.physics.cib.sfr import M21_SFR_SPEC
from galCIB.physics.galaxy.models import DESI_ELG_HOD_SPEC
from galCIB.physics.galaxy.observables import effective_galaxy_bias
from galCIB.powerspectra import (
    DEFAULT_HMALPHA, PkBuilder, combine_1h_2h, damp_one_halo, hmcode2020_kstar,
    one_halo_power_spectrum, power_spectrum_3d, tracer_effective_bias,
    two_halo_power_spectrum,
)
from galCIB.tracers import CIBTracer, GalaxySurvey, GalaxyTracer, MagnificationTracer

enable_x64()

_MIXED_PARAMS = MIXED_PROFILE_SPEC.defaults()
_struct_jit = jax.jit(compute_halo_structure)
_nfw_jit = jax.jit(nfw_profile)
_mixed_jit = jax.jit(lambda g, st: mixed_profile(g, st, _MIXED_PARAMS))
_p1h_jit = jax.jit(one_halo_power_spectrum, static_argnames=("is_auto", "include_cross_cen_cen", "squeeze"))
_p2h_jit = jax.jit(two_halo_power_spectrum, static_argnames=("squeeze",))
_pk3d_jit = jax.jit(power_spectrum_3d, static_argnames=("is_auto", "include_cross_cen_cen", "one_halo_damping", "squeeze"))
_comb_jit = jax.jit(combine_1h_2h)
_damp_jit = jax.jit(damp_one_halo)


def _synth_survey(grid: CosmologyGrid, mag_alpha: float = 1.8) -> GalaxySurvey:
    dndz = 1500.0 * jnp.exp(-0.5 * ((grid.z - 1.1) / 0.35) ** 2) + 50.0
    return GalaxySurvey.from_grid(grid, dndz_per_deg2=dndz, mag_alpha=mag_alpha, name="elg")


def _struct_stub(grid: CosmologyGrid) -> HaloStructure:
    ones = jnp.ones((grid.NMh, grid.Nz), dtype=jnp.float64)
    b_h = 0.8 + 0.35 * (grid.log10Mh[:, None] - 10.0) + 0.25 * grid.z[None, :]
    return HaloStructure(r_delta=ones, c=5.0 * ones, r_s=0.2 * ones, nu=ones, b_h=b_h)


def _delta2(grid: CosmologyGrid, pk: jax.Array) -> np.ndarray:
    k = np.asarray(grid.k, dtype=np.float64)
    k_bc = {2: k[:, None], 3: k[None, :, None], 4: k[None, None, :, None]}[pk.ndim]
    return (k_bc**3) * np.asarray(pk, dtype=np.float64) / (2.0 * np.pi**2)


def _assert_grad_jvp_fd(fn, x0: float, eps: float = 1e-5, rtol: float = 1e-6, atol: float = 1e-9, label: str = ""):
    xa = jnp.float64(x0)
    g_ad = float(jax.jit(jax.grad(fn))(xa))
    _, t_jvp = jax.jit(lambda x: jax.jvp(fn, (x,), (jnp.float64(1.0),)))(xa)
    fd = (float(fn(jnp.float64(x0 + eps))) - float(fn(jnp.float64(x0 - eps)))) / (2.0 * eps)
    npt.assert_allclose(g_ad, fd, rtol=rtol, atol=atol, err_msg=f"grad vs FD: {label}")
    npt.assert_allclose(float(t_jvp), fd, rtol=rtol, atol=atol, err_msg=f"jvp vs FD: {label}")


def _assert_isolated(grad_fn, x_clean: jax.Array, x_bad: jax.Array, bad_slice, label: str):
    gb, gc = np.asarray(jax.jit(jax.grad(grad_fn))(x_bad)), np.asarray(jax.jit(jax.grad(grad_fn))(x_clean))
    assert np.all(np.isfinite(gb)) and np.all(gb[bad_slice] == 0.0), f"Bad VJP in {label}"
    mask = np.ones(gb.shape, dtype=bool)
    mask[bad_slice] = False
    npt.assert_allclose(gb[mask], gc[mask], rtol=1e-14, atol=0.0, err_msg=f"VJP leak in {label}")


@pytest.fixture(scope="module")
def camb_env(camb_grid_mnu, planck_bandpasses_512):
    g = camb_grid_mnu
    st = _struct_jit(g)
    u_nfw, u_mix = _nfw_jit(g, st), _mixed_jit(g, st)
    surv = _synth_survey(g)
    gal = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", strict_conformity=False, profile=u_nfw)
    gal_s = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", strict_conformity=True, profile=u_mix)
    cib = CIBTracer.from_model(g, st, planck_bandpasses_512, sfr_model="M21", profile=u_nfw)
    mu_hm = MagnificationTracer.from_survey(g, surv, structure=st, matter_model="halo_model", u_m=u_nfw)
    mu_hf = MagnificationTracer.from_survey(g, surv, matter_model="halofit")
    return g, st, u_nfw, u_mix, surv, gal, gal_s, cib, mu_hm, mu_hf


# 1. Exact legacy PkBuilder parity (hmalpha=1.0, undamped, include_cross_cen_cen=True)
def test_legacy_pkbuilder_exact_parity(camb_env):
    """Exact (<1e-12) parity vs legacy PkBuilder for P_gg, jbar*P_gI, and jbar*jbar*P_II."""
    g, st, u_nfw, _, _, gal, _, cib, _, _ = camb_env
    cosmo_s = SimpleNamespace(k=np.asarray(g.k), z=np.asarray(g.z), Mh=np.asarray(g.Mh), log10Mh=np.asarray(g.log10Mh), hmf_grid=np.asarray(g.hmf_grid), pk_grid=np.asarray(g.pk_cb_grid))
    hod_s = SimpleNamespace(ncen=lambda _t: np.asarray(gal.occupation.ncen), nsat=lambda _t: np.asarray(gal.occupation.nsat))
    cib_s = SimpleNamespace(cosmo=cosmo_s, update=lambda *_: None, get_djc=lambda: np.asarray(cib.emissivity.dj_cen), get_djsub=lambda: np.asarray(cib.emissivity.dj_sub))
    pk_leg = PkBuilder(hod_s, cib_s, SimpleNamespace(u=np.asarray(u_nfw), bnu=np.asarray(st.b_h), profile_type="nfw"), SimpleNamespace(u=np.asarray(u_nfw), bnu=np.asarray(st.b_h), profile_type="nfw"))
    pk_leg.compute_pk(hmalpha=1.0, return_full_matrix_II=True)

    p_gg = _pk3d_jit(g, gal, structure=st, hmalpha=1.0, one_halo_damping=False)
    p_gI = _pk3d_jit(g, gal, cib, structure=st, hmalpha=1.0, one_halo_damping=False, include_cross_cen_cen=True)
    p_II = _pk3d_jit(g, cib, structure=st, hmalpha=1.0, one_halo_damping=False)
    jb = np.asarray(cib.jbar)
    j_gI, j_II = jb[:, None, :], jb[:, None, None, :] * jb[None, :, None, :]
    for label, lhs, rhs in (
        ("Pgg 1h", p_gg.p_1h, pk_leg.pk_gg_1h), ("Pgg 2h", p_gg.p_2h, pk_leg.pk_gg_2h), ("Pgg tot", p_gg.p_tot, pk_leg.pk_gg_tot),
        ("PgI 1h", j_gI * np.asarray(p_gI.p_1h), pk_leg.pk_gI_1h), ("PgI 2h", j_gI * np.asarray(p_gI.p_2h), pk_leg.pk_gI_2h), ("PgI tot", j_gI * np.asarray(p_gI.p_tot), pk_leg.pk_gI_tot),
        ("PII 1h", j_II * np.asarray(p_II.p_1h), pk_leg.pk_II_1h), ("PII 2h", j_II * np.asarray(p_II.p_2h), pk_leg.pk_II_2h), ("PII tot", j_II * np.asarray(p_II.p_tot), pk_leg.pk_II_tot),
    ):
        npt.assert_allclose(np.asarray(lhs), rhs, rtol=1e-12, atol=0.0, err_msg=label)


# 2. strict_conformity=True 1h galaxy auto vs SciPy Simpson (undamped & damped)
def test_strict_conformity_1h_simpson_oracle(camb_env):
    """strict_conformity=True 1h auto matches Simpson undamped and damp_one_halo default."""
    g, st, _, u_mix, surv, _, gal_s, _, _, _ = camb_env
    gal_n = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", strict_conformity=False, profile=u_mix)
    lmh, hmf, u_np = np.asarray(g.log10Mh), np.asarray(g.hmf_grid), np.asarray(u_mix)
    nc, nsc = np.asarray(gal_s.occupation.ncen), np.asarray(gal_s.occupation.nsat_cond)
    nbar = simpson(hmf * (nc + nc * nsc), x=lmh, axis=0)
    p1h_ref = simpson(hmf[None] * (2.0 * (nc * nsc)[None] * u_np + (nc * nsc**2)[None] * u_np**2), x=lmh, axis=1) / (nbar[None, :] ** 2)

    p_s = np.asarray(_pk3d_jit(g, gal_s, structure=st, hmalpha=1.0, one_halo_damping=False).p_1h)
    p_n = np.asarray(_pk3d_jit(g, gal_n, structure=st, hmalpha=1.0, one_halo_damping=False).p_1h)
    p_d = np.asarray(_pk3d_jit(g, gal_s, structure=st, hmalpha=1.0, one_halo_damping=True).p_1h)
    npt.assert_allclose(p_s, p1h_ref, rtol=1e-12, atol=0.0)
    npt.assert_allclose(p_d, np.asarray(_damp_jit(g.k, p1h_ref, hmcode2020_kstar(g))), rtol=1e-12, atol=0.0)
    assert float(np.max(np.abs(p_s - p_n) / p_n)) > 0.25


# 3. Swap symmetry, Option B cross cen-cen exclusion, and 2h/full-auto Cauchy-Schwarz
def test_swap_symmetry_cen_cen_rule_and_cauchy_schwarz(camb_env):
    """Exact swap symmetry, Option B cen-cen exclusion, and 2h/full-auto Cauchy-Schwarz bounds.

    Note (F4): Clustering-only 3D Cauchy-Schwarz holds unconditionally for 2h and for full
    (cen-cen-included) spectra; Unit 4 Limber C_ell tests should assert CS with shot noise.
    """
    g, st, _, _, _, gal, _, cib, mu_hm, mu_hf = camb_env
    for damp in (True, False):
        for label, a, b in (("gI", gal, cib), ("g_mu_hm", gal, mu_hm), ("g_mu_hf", gal, mu_hf), ("I_mu_hf", cib, mu_hf)):
            p_ab, p_ba = _pk3d_jit(g, a, b, structure=st, hmalpha=0.7, one_halo_damping=damp), _pk3d_jit(g, b, a, structure=st, hmalpha=0.7, one_halo_damping=damp)
            for comp in ("p_1h", "p_2h", "p_tot"):
                npt.assert_allclose(np.asarray(getattr(p_ab, comp)), np.asarray(getattr(p_ba, comp)), rtol=1e-13, atol=0.0, err_msg=f"{label}.{comp}")

    # Option B default excludes cen-cen; Eq. A13 toggle adds exact k-independent Simpson cc.
    p1h_auto = np.asarray(_p1h_jit(g, gal, gal, is_auto=True))
    p1h_optb = np.asarray(_p1h_jit(g, gal, gal, is_auto=False))
    p1h_full = np.asarray(_p1h_jit(g, gal, gal, is_auto=False, include_cross_cen_cen=True))
    npt.assert_allclose(p1h_optb, p1h_auto, rtol=1e-14, atol=0.0)
    cc_ref = simpson(np.asarray(g.hmf_grid) * np.asarray(gal.halo_kernel.w_cen[0]) ** 2, x=np.asarray(g.log10Mh), axis=0)
    npt.assert_allclose(p1h_full - p1h_optb, np.broadcast_to(cc_ref[None, :], p1h_full.shape), rtol=1e-12, atol=0.0)
    p_gI_optb = np.asarray(_pk3d_jit(g, gal, cib, structure=st, hmalpha=1.0, one_halo_damping=False).p_1h)
    p_gI_eqa13 = np.asarray(_pk3d_jit(g, gal, cib, structure=st, hmalpha=1.0, one_halo_damping=False, include_cross_cen_cen=True).p_1h)
    cc_gI = simpson(np.asarray(g.hmf_grid)[None] * np.asarray(gal.halo_kernel.w_cen[0])[None] * np.asarray(cib.halo_kernel.w_cen), x=np.asarray(g.log10Mh), axis=1)
    npt.assert_allclose(p_gI_eqa13 - p_gI_optb, np.broadcast_to(cc_gI[:, None, :], p_gI_eqa13.shape), rtol=1e-12, atol=0.0)

    p_gg = _pk3d_jit(g, gal, structure=st, hmalpha=1.0, one_halo_damping=False)
    p_II = _pk3d_jit(g, cib, structure=st, hmalpha=1.0, one_halo_damping=False)
    p_II_full_1h = np.asarray(_p1h_jit(g, cib, cib, is_auto=False, include_cross_cen_cen=True))
    p_mm = _pk3d_jit(g, mu_hm, structure=st, hmalpha=1.0, one_halo_damping=False)
    p_gI = _pk3d_jit(g, gal, cib, structure=st, hmalpha=1.0, one_halo_damping=False, include_cross_cen_cen=True)
    p_gm = _pk3d_jit(g, gal, mu_hm, structure=st, hmalpha=1.0, one_halo_damping=False)
    assert np.any(np.asarray(p_gm.p_1h) ** 2 > p1h_auto * np.asarray(p_mm.p_1h))
    for comp, aa_g, aa_I in (("p_1h", p1h_full, p_II_full_1h), ("p_2h", np.asarray(p_gg.p_2h), np.asarray(p_II.p_2h)), ("p_tot", p1h_full + np.asarray(p_gg.p_2h), p_II_full_1h + np.asarray(p_II.p_2h))):
        bb_m, ab_gm, ab_gI = np.asarray(getattr(p_mm, comp)), np.asarray(getattr(p_gm, comp)), np.asarray(getattr(p_gI, comp))
        assert np.all(ab_gm**2 <= aa_g * bb_m * (1.0 + 1e-12))
        for i in range(3):
            assert np.all(ab_gI[i] ** 2 <= aa_g * aa_I[i, i] * (1.0 + 1e-12))
            for j in range(i + 1, 3):
                assert np.all(aa_I[i, j] ** 2 <= aa_I[i, i] * aa_I[j, j] * (1.0 + 1e-12))
    npt.assert_allclose(np.asarray(p_gm.p_2h[0]) ** 2 / (np.asarray(p_gg.p_2h[0]) * np.asarray(p_mm.p_2h[0])), 1.0, rtol=1e-12)


# 4. Massive-neutrino 2h pairing & Option ii-clean (nonlinear_field)
def test_massive_nu_2h_pairing_and_option_ii_clean(camb_env):
    """(T,T)->P_cb, (F,F)->P_mm, (T,F)->sqrt(P_cb*P_mm), Option ii-clean, and b_eff parity."""
    g, s_cb, u, _, _, gal, _, cib, mu_hm, mu_hf = camb_env
    p_cb, p_mm, p_nl = np.asarray(g.pk_cb_grid), np.asarray(g.pk_grid), np.asarray(g.pk_nl_grid)
    assert np.max(np.abs(p_cb / p_mm - 1.0)) > 1e-3
    lmh, hmf, bh, u_np = np.asarray(g.log10Mh), np.asarray(g.hmf_grid), np.asarray(s_cb.b_h), np.asarray(u)
    i_g = simpson(hmf[None] * bh[None] * (np.asarray(gal.halo_kernel.w_cen[0])[None] + np.asarray(gal.halo_kernel.w_sat[0])[None] * u_np), x=lmh, axis=1)
    i_m = np.asarray(mu_hm.halo_kernel.i2h_counterterm[0])[None, :] + simpson(hmf[None] * bh[None] * np.asarray(mu_hm.halo_kernel.u_cont[0]), x=lmh, axis=1)

    npt.assert_allclose(np.asarray(_p2h_jit(g, s_cb, gal)) / (i_g**2), p_cb, rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_p2h_jit(g, s_cb, mu_hm)) / (i_m**2), p_mm, rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_p2h_jit(g, s_cb, gal, mu_hm)) / (i_g * i_m), np.sqrt(p_cb * p_mm), rtol=1e-13, atol=0.0)
    b_g, b_c = tracer_effective_bias(g, s_cb, gal), tracer_effective_bias(g, s_cb, cib)
    npt.assert_allclose(np.asarray(b_g[0]), np.asarray(effective_galaxy_bias(g, s_cb, gal.occupation)), rtol=1e-13)
    npt.assert_allclose(np.asarray(b_c), np.asarray(effective_cib_bias(g, s_cb, cib.emissivity)), rtol=1e-13)

    p_mumu = _pk3d_jit(g, mu_hf)
    assert p_mumu.decomposition == "nonlinear_field" and np.all(np.asarray(p_mumu.p_1h) == 0.0)
    npt.assert_allclose(np.asarray(p_mumu.p_tot), p_nl, rtol=1e-14)
    nu_fac = np.sqrt(p_cb / p_mm)
    p_gmu, p_Imu = _pk3d_jit(g, gal, mu_hf, structure=s_cb), _pk3d_jit(g, cib, mu_hf, structure=s_cb)
    npt.assert_allclose(np.asarray(p_gmu.p_tot), np.asarray(b_g[0])[None, :] * nu_fac * p_nl, rtol=1e-13)
    npt.assert_allclose(np.asarray(p_Imu.p_tot), np.asarray(b_c)[:, None, :] * nu_fac[None] * p_nl[None], rtol=1e-13)
    npt.assert_allclose(np.asarray(p_gmu.p_tot[0]), np.asarray(b_g[0]) * np.sqrt(p_cb[0] * p_mm[0]), rtol=1e-2)
    with pytest.raises(ValueError, match="continuous.*nonlinear_field"):
        power_spectrum_3d(g, mu_hm, mu_hf, structure=s_cb)


# 5. Little-h invariance of Delta^2(k) WITH hmalpha=0.7 & one_halo_damping=True
def test_little_h_invariance_dimensionless_delta2(camb_grid_mnu, camb_grid_mnu_h, planck_bandpasses_512):
    """Exact (<1e-11) h-invariance of Delta^2(k, z) with Mead+2021 §4.3 damping active."""
    g_p, g_h = camb_grid_mnu, camb_grid_mnu_h
    lh = math.log10(float(g_p.h))
    st_p, st_h = _struct_jit(g_p), _struct_jit(g_h)
    u_p, u_h = _nfw_jit(g_p, st_p), _nfw_jit(g_h, st_h)
    s_p, s_h = _synth_survey(g_p), _synth_survey(g_h)
    ep, sp = DESI_ELG_HOD_SPEC.defaults(), M21_SFR_SPEC.defaults()
    eh = {**ep, "log10Mc": ep["log10Mc"] + lh, "log10M0": ep["log10M0"] + lh, "log10M1": ep["log10M1"] + lh}
    sh = {**sp, "log10Mpeak": sp["log10Mpeak"] + lh}
    gal_p, gal_h = GalaxyTracer.from_model(g_p, st_p, s_p, hod="DESI-ELG", hod_params=ep, profile=u_p), GalaxyTracer.from_model(g_h, st_h, s_h, hod="DESI-ELG", hod_params=eh, profile=u_h)
    cib_p, cib_h = CIBTracer.from_model(g_p, st_p, planck_bandpasses_512, sfr_params=sp, profile=u_p), CIBTracer.from_model(g_h, st_h, planck_bandpasses_512, sfr_params=sh, profile=u_h)
    mu_p, mu_h = MagnificationTracer.from_survey(g_p, s_p, matter_model="halofit"), MagnificationTracer.from_survey(g_h, s_h, matter_model="halofit")

    for label, ps_p, ps_h in (
        ("gg", _pk3d_jit(g_p, gal_p, structure=st_p, hmalpha=0.7), _pk3d_jit(g_h, gal_h, structure=st_h, hmalpha=0.7)),
        ("gI", _pk3d_jit(g_p, gal_p, cib_p, structure=st_p, hmalpha=0.7), _pk3d_jit(g_h, gal_h, cib_h, structure=st_h, hmalpha=0.7)),
        ("II", _pk3d_jit(g_p, cib_p, structure=st_p, hmalpha=0.7), _pk3d_jit(g_h, cib_h, structure=st_h, hmalpha=0.7)),
        ("gmu", _pk3d_jit(g_p, gal_p, mu_p, structure=st_p), _pk3d_jit(g_h, gal_h, mu_h, structure=st_h)),
    ):
        for comp in ("p_1h", "p_2h", "p_tot"):
            npt.assert_allclose(_delta2(g_h, getattr(ps_h, comp)), _delta2(g_p, getattr(ps_p, comp)), rtol=1e-11, atol=0.0, err_msg=f"{label}.{comp}")


# 6. combine_1h_2h physics & extreme regimes
def test_combine_1h_2h_physics_and_extreme_regimes():
    """Linear sum at alpha=1, boost at 0.7, monotonicity, 1e±200 safety, zeros & warning."""
    p1, p2 = jnp.array([1e-3, 1.0, 2.5, 100.0]), jnp.array([2e-3, 1.0, 2.0, 1.0])
    npt.assert_allclose(np.asarray(_comb_jit(p1, p2, 1.0)), np.asarray(p1 + p2), rtol=1e-14)
    c07 = np.asarray(_comb_jit(p1, p2, 0.7))
    assert np.all(c07 > np.asarray(p1 + p2))
    npt.assert_allclose(c07[1], 2.0 ** (1.0 / 0.7), rtol=1e-14)
    vals = np.stack([np.asarray(_comb_jit(p1, p2, a)) for a in (0.3, 0.5, 0.7, 1.0, 2.0, 5.0, 50.0)], axis=0)
    assert np.all(np.diff(vals, axis=0) < 0.0)
    npt.assert_allclose(vals[-1], np.maximum(np.asarray(p1), np.asarray(p2)), rtol=2e-2)
    for scale in (1e200, 1e-200):
        res = np.asarray(_comb_jit(jnp.array([scale, 2.0 * scale]), jnp.array([scale, 0.5 * scale]), 0.7))
        assert np.all(np.isfinite(res))
        npt.assert_allclose(res[0], scale * (2.0 ** (1.0 / 0.7)), rtol=1e-13)
    npt.assert_allclose(float(_comb_jit(jnp.array(1e-300), jnp.array(1e12), 0.01)), 1.0787780873832876e12, rtol=1e-13)
    g_p1, g_p2, g_a = jax.jit(jax.grad(lambda a, b, al: jnp.sum(combine_1h_2h(a, b, al)), (0, 1, 2)))(
        jnp.array([1.0, 1.0]), jnp.array([0.0, 1.0]), jnp.float64(1e-4)
    )
    assert np.all(np.isfinite(np.asarray(g_p1))) and np.all(np.isfinite(np.asarray(g_p2))) and np.isfinite(float(g_a))
    for alpha in (0.7, 1.0):
        npt.assert_allclose(np.asarray(_comb_jit(jnp.array([0.0, 5.0, 0.0]), jnp.array([3.0, 0.0, 0.0]), alpha)), [3.0, 5.0, 0.0], rtol=1e-14)
    with pytest.warns(UserWarning, match=r"hmalpha=0\.7"):
        c_def = combine_1h_2h(p1, p2)
    npt.assert_allclose(np.asarray(c_def), np.asarray(_comb_jit(p1, p2, DEFAULT_HMALPHA)), rtol=1e-15)


# 7. Distinct discrete & continuous cross vs SciPy Simpson (is_auto=False, Option B & Eq. A13)
def test_distinct_discrete_and_continuous_cross_simpson(camb_env):
    """DESI-ELG x GHOD (Option B & Eq. A13) and continuous x continuous match SciPy Simpson."""
    g, st, u1, u2, surv, _, elg, _, m1, _ = camb_env
    ghod = GalaxyTracer.from_model(g, st, surv, hod="GHOD", strict_conformity=False, profile=u2, name="ghod")
    lmh, hmf, bh, u1n, u2n = np.asarray(g.log10Mh), np.asarray(g.hmf_grid), np.asarray(st.b_h), np.asarray(u1), np.asarray(u2)
    wca, wsa = np.asarray(elg.halo_kernel.w_cen[0]), np.asarray(elg.halo_kernel.w_sat[0])
    wcb, wsb = np.asarray(ghod.halo_kernel.w_cen[0]), np.asarray(ghod.halo_kernel.w_sat[0])
    p1h_eqa13 = simpson(hmf[None] * (wca[None] + wsa[None] * u2n) * (wcb[None] + wsb[None] * u2n), x=lmh, axis=1)
    p1h_optb = p1h_eqa13 - simpson(hmf * wca * wcb, x=lmh, axis=0)[None, :]
    ia = simpson(hmf[None] * bh[None] * (wca[None] + wsa[None] * u2n), x=lmh, axis=1)
    ib = simpson(hmf[None] * bh[None] * (wcb[None] + wsb[None] * u2n), x=lmh, axis=1)
    p_dd_b = _pk3d_jit(g, elg, ghod, structure=st, hmalpha=1.0, is_auto=False, one_halo_damping=False)
    p_dd_c = _pk3d_jit(g, elg, ghod, structure=st, hmalpha=1.0, is_auto=False, one_halo_damping=False, include_cross_cen_cen=True)
    npt.assert_allclose(np.asarray(p_dd_b.p_1h), p1h_optb, rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(p_dd_c.p_1h), p1h_eqa13, rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(p_dd_b.p_2h), ia * ib * np.asarray(g.pk_cb_grid), rtol=1e-12, atol=0.0)

    m2 = MagnificationTracer.from_survey(g, surv, structure=st, matter_model="halo_model", u_m=u2, name="m2")
    mr = (np.asarray(g.Mh) / float(g.mean_density0_grid))[None, :, None]
    p1h_cc = simpson(hmf[None] * (mr**2) * u1n * u2n, x=lmh, axis=1)
    im1 = np.asarray(m1.halo_kernel.i2h_counterterm[0])[None, :] + simpson(hmf[None] * bh[None] * mr * u1n, x=lmh, axis=1)
    im2 = np.asarray(m2.halo_kernel.i2h_counterterm[0])[None, :] + simpson(hmf[None] * bh[None] * mr * u2n, x=lmh, axis=1)
    p_cc = _pk3d_jit(g, m1, m2, structure=st, hmalpha=1.0, one_halo_damping=False)
    npt.assert_allclose(np.asarray(p_cc.p_1h), p1h_cc, rtol=1e-12)
    npt.assert_allclose(np.asarray(p_cc.p_2h), im1 * im2 * np.asarray(g.pk_grid), rtol=1e-12)
    npt.assert_allclose(np.asarray(_p1h_jit(g, elg, m2)), simpson(hmf[None] * (wca[None] + wsa[None] * u2n) * mr * u2n, x=lmh, axis=1), rtol=1e-12)


# 8. AD: grad & jvp vs central FD for hmalpha (0.7, 1.0) + Hessian at p_1h == p_2h
def test_ad_grad_jvp_hmalpha_and_hessian_crossover(synthetic_grid):
    """grad & jvp match FD w.r.t. hmalpha (0.7 & 1.0); smooth finite Hessian at p_1h == p_2h."""
    g, st = synthetic_grid, _struct_stub(synthetic_grid)
    u = jnp.broadcast_to(jnp.linspace(1.0, 0.25, g.Nk)[:, None, None], (g.Nk, g.NMh, g.Nz))
    gal = GalaxyTracer.from_model(g, st, _synth_survey(g), hod="DESI-ELG", profile=u)
    w = jnp.linspace(0.6, 1.4, g.Nk)[:, None] * jnp.linspace(0.8, 1.2, g.Nz)[None, :]
    for a0 in (0.7, 1.0):
        _assert_grad_jvp_fd(lambda a: jnp.sum(combine_1h_2h(jnp.array([1.2, 3.5, 0.4]), jnp.array([1.2, 1.5, 2.0]), a)), a0, label=f"comb_{a0}")
        _assert_grad_jvp_fd(lambda a: jnp.sum(w * power_spectrum_3d(g, gal, structure=st, hmalpha=a).p_tot), a0, label=f"pk3d_{a0}")

    p0, alpha, eps = 2.5, 0.7, 1e-4

    def f_pair(xy):
        return combine_1h_2h(xy[0], xy[1], alpha)

    H = np.asarray(jax.jit(jax.hessian(f_pair))(jnp.array([p0, p0], dtype=jnp.float64)))
    assert np.all(np.isfinite(H))
    npt.assert_allclose(H, H.T, rtol=1e-13)
    f00 = float(f_pair(jnp.array([p0, p0])))
    h00_fd = (float(f_pair(jnp.array([p0 + eps, p0]))) - 2.0 * f00 + float(f_pair(jnp.array([p0 - eps, p0])))) / eps**2
    h01_fd = (float(f_pair(jnp.array([p0 + eps, p0 + eps]))) - float(f_pair(jnp.array([p0 + eps, p0 - eps]))) - float(f_pair(jnp.array([p0 - eps, p0 + eps]))) + float(f_pair(jnp.array([p0 - eps, p0 - eps])))) / (4.0 * eps**2)
    npt.assert_allclose(H[0, 0], h00_fd, rtol=1e-5, atol=1e-9)
    npt.assert_allclose(H[0, 1], h01_fd, rtol=1e-5, atol=1e-9)
    npt.assert_allclose(np.asarray(jax.jit(jax.grad(f_pair))(jnp.array([p0, p0]))), 2.0 ** (1.0 / alpha - 1.0), rtol=1e-13)
    g_zero = np.asarray(jax.jit(jax.grad(f_pair))(jnp.array([0.0, p0])))
    assert np.all(np.isfinite(g_zero)) and float(g_zero[1]) == pytest.approx(1.0, rel=1e-13)


# 9. AD: HOD & CIB params grad/jvp vs FD + narrow-Gaussian zero-support n(z) tails
def test_ad_grad_hod_cib_and_zero_support_tails(synthetic_grid, planck_bandpasses_512):
    """grad & jvp match FD for HOD/CIB params; zero-support n(z) tails yield finite grads."""
    g, st = synthetic_grid, _struct_stub(synthetic_grid)
    u = jnp.broadcast_to(jnp.linspace(1.0, 0.25, g.Nk)[:, None, None], (g.Nk, g.NMh, g.Nz))
    surv = _synth_survey(g)
    w_kz = jnp.linspace(0.7, 1.3, g.Nk)[:, None] * jnp.linspace(1.2, 0.8, g.Nz)[None, :]
    ep0, sp0, sed0 = DESI_ELG_HOD_SPEC.defaults(), M21_SFR_SPEC.defaults(), Y23_SED_SPEC.defaults()

    def _gg(key, val):
        tr = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", hod_params={**ep0, key: val}, profile=u)
        return jnp.sum(w_kz * power_spectrum_3d(g, tr, structure=st, hmalpha=0.7).p_tot)

    def _cib(key, val, weight_by_w=False):
        tr = CIBTracer.from_model(g, st, planck_bandpasses_512, sfr_params={**sp0, key: val}, sed_params=sed0, profile=u)
        p = power_spectrum_3d(g, tr, structure=st, hmalpha=0.7).p_tot
        return jnp.sum((tr.W_cib[:, None, None] * tr.W_cib[None, :, None]) * p[:, :, 0, :]) if weight_by_w else jnp.sum(w_kz[None, None] * p)

    _assert_grad_jvp_fd(lambda x: _gg("log10Mc", x), float(ep0["log10Mc"]), label="log10Mc")
    _assert_grad_jvp_fd(lambda x: _gg("log10M0", x), float(ep0["log10M0"]), label="log10M0")
    _assert_grad_jvp_fd(lambda x: _cib("log10Mpeak", x), float(sp0["log10Mpeak"]), label="log10Mpeak")
    assert abs(float(jax.jit(jax.grad(lambda x: _cib("eta_max", x)))(1.0))) < 1e-12
    _assert_grad_jvp_fd(lambda x: _cib("eta_max", x, weight_by_w=True), 1.0, label="W_cib^2*P_II")

    surv_nar = GalaxySurvey.from_grid(g, dndz_per_deg2=1500.0 * jnp.exp(-0.5 * ((g.z - 0.5) / 0.05) ** 2), mag_alpha=1.8, name="nar")
    g_nl = g.with_overrides(pk_nl_grid=jnp.full((g.Nk, g.Nz), 5.0))
    cib_f = CIBTracer.from_model(g_nl, st, planck_bandpasses_512, sfr_params=sp0, sed_params=sed0, profile=u)
    mu_hf = MagnificationTracer.from_survey(g_nl, surv_nar, matter_model="halofit")

    def _nar_loss(mc, m0, alpha):
        tr = GalaxyTracer.from_model(g_nl, st, surv_nar, hod="DESI-ELG", hod_params={**ep0, "log10Mc": mc, "log10M0": m0}, profile=u)
        return (
            jnp.sum((tr.W_g**2)[None, :] * power_spectrum_3d(g_nl, tr, structure=st, hmalpha=alpha).p_tot)
            + jnp.sum((tr.W_g[None, :] * cib_f.W_cib)[:, None, :] * power_spectrum_3d(g_nl, tr, cib_f, structure=st, hmalpha=alpha).p_tot)
            + jnp.sum((tr.W_g * mu_hf.W_mu)[None, :] * power_spectrum_3d(g_nl, tr, mu_hf, structure=st).p_tot)
        )

    val, grads = jax.jit(jax.value_and_grad(_nar_loss, (0, 1, 2)))(jnp.float64(ep0["log10Mc"]), jnp.float64(ep0["log10M0"]), jnp.float64(0.7))
    assert np.isfinite(float(val)) and all(np.isfinite(float(x)) for x in grads)


# 10. NaN sibling VJP isolation across all pk3d entrypoints (incl. damping & nonlinear_field)
def test_nan_sibling_vjp_isolation_all_entrypoints(synthetic_grid):
    """NaN in one slice stays localized with zero reverse-mode VJP leakage to valid siblings."""
    g, st = synthetic_grid, _struct_stub(synthetic_grid)
    u = jnp.broadcast_to(jnp.linspace(1.0, 0.25, g.Nk)[:, None, None], (g.Nk, g.NMh, g.Nz))
    surv = _synth_survey(g)
    gal, ghod = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", profile=u), GalaxyTracer.from_model(g, st, surv, hod="GHOD", profile=u)
    m1 = MagnificationTracer.from_survey(g, surv, structure=st, matter_model="halo_model", u_m=u)
    m2 = MagnificationTracer.from_survey(g, surv, structure=st, matter_model="halo_model", u_m=u**1.2)
    p1_c, p2_c = jnp.array([1.0, 2.0, 3.0]), jnp.array([0.5, 1.5, 2.5])
    for alpha in (0.7, 1.0):
        _assert_isolated(lambda a: jnp.sum(jnp.delete(combine_1h_2h(a, p2_c, alpha), 1)), p1_c, p1_c.at[1].set(jnp.nan), 1, f"combine({alpha})")
    ks_c = jnp.array([0.05, 0.1, 0.2])
    _assert_isolated(lambda ks: jnp.sum(jnp.delete(damp_one_halo(jnp.array([0.1, 0.1, 0.1]), p1_c, ks), 1)), ks_c, ks_c.at[1].set(jnp.nan), 1, "damp_one_halo")
    _assert_isolated(lambda pk: jnp.sum(jnp.delete(hmcode2020_kstar(g.with_overrides(pk_cb_grid=pk)), 2)), g.pk_cb_grid, g.pk_cb_grid.at[:, 2].set(jnp.nan), (slice(None), 2), "hmcode2020_kstar")

    wc_c, uc_c, bh_c, pk_nl_c = gal.halo_kernel.w_cen, m1.halo_kernel.u_cont, st.b_h, jnp.full((g.Nk, g.Nz), 4.0)
    _assert_isolated(lambda wc: jnp.sum(jnp.delete(one_halo_power_spectrum(g, replace(gal, halo_kernel=replace(gal.halo_kernel, w_cen=wc)), ghod, is_auto=False), 2, axis=1)), wc_c, wc_c.at[:, 3, 2].set(jnp.nan), (slice(None), slice(None), 2), "p1h(dxd)")
    _assert_isolated(lambda uc: jnp.sum(jnp.delete(one_halo_power_spectrum(g, replace(m1, halo_kernel=replace(m1.halo_kernel, u_cont=uc)), m2), 2, axis=1)), uc_c, uc_c.at[:, 0, 2, 2].set(jnp.nan), (slice(None), slice(None), slice(None), 2), "p1h(cxc)")
    _assert_isolated(lambda bh: jnp.sum(jnp.delete(two_halo_power_spectrum(g, replace(st, b_h=bh), gal, ghod), 2, axis=1)), bh_c, bh_c.at[4, 2].set(jnp.nan), (slice(None), 2), "p2h")
    _assert_isolated(lambda bh: jnp.sum(jnp.delete(power_spectrum_3d(g, gal, ghod, structure=replace(st, b_h=bh), hmalpha=0.7, is_auto=False).p_tot, 2, axis=1)), bh_c, bh_c.at[4, 2].set(jnp.nan), (slice(None), 2), "pk3d(hm)")
    _assert_isolated(lambda p: jnp.sum(jnp.delete(power_spectrum_3d(g, gal, MagnificationTracer.from_survey(g, surv, matter_model="halofit", pk_nl=p), structure=st).p_tot, 2, axis=1)), pk_nl_c, pk_nl_c.at[1, 2].set(jnp.nan), (slice(None), 2), "pk3d(nl)")
    g_ext = g.with_overrides(pk_cb_grid=g.pk_cb_grid.at[1, 1].set(1e300), pk_grid=g.pk_grid.at[1, 1].set(1e-300))
    mu_ext = MagnificationTracer.from_survey(g_ext, surv, matter_model="halofit", pk_nl=jnp.full((g.Nk, g.Nz), 1.0))
    assert np.isfinite(float(power_spectrum_3d(g_ext, gal, mu_ext, structure=st).p_tot[1, 1]))
    mu_neg = type(mu_ext).tree_unflatten((mu_ext.matter_model, False, False, "neg"), (mu_ext.W_mu, type(mu_ext.halo_kernel).tree_unflatten(("nonlinear_field", None), (None,) * 7 + (pk_nl_c.at[0, 0].set(-1.0),))))
    assert bool(jnp.isnan(power_spectrum_3d(g, gal, mu_neg, structure=st).p_tot[0, 0]))


# 11. Mead+2021 §4.3 low-k 1-halo damping: k_* oracle, limits, boost fix & AD
def test_hmcode2020_damping_physics_and_ad(camb_env, camb_grid_mnu_h, camb_cosmo_mnu):
    """hmcode2020_kstar matches Simpson & CAMB delta_nonu sigma8, suppresses low-k boost & smooth AD."""
    g, st, _, _, _, gal, gal_s, cib, mu_hm, _ = camb_env
    # Independent SciPy Simpson & CAMB delta_nonu oracles for k_*(z) = 0.05618 * sigma_{8,cb}^(-1.013) * h
    k_np, h = np.asarray(g.k), float(g.h)
    x = k_np * (8.0 / h)
    w_th = 3.0 * (np.sin(x) - x * np.cos(x)) / (x**3)
    sig8_ref = np.sqrt(simpson((k_np[:, None] ** 3) * np.asarray(g.pk_cb_grid) * (w_th[:, None] ** 2) / (2.0 * np.pi**2), x=np.log(k_np), axis=0))
    ks_ref = 0.05618 * (sig8_ref ** (-1.013)) * h
    ks_p, ks_h = hmcode2020_kstar(g, use_cb=True), hmcode2020_kstar(camb_grid_mnu_h, use_cb=True)
    npt.assert_allclose(np.asarray(ks_p), ks_ref, rtol=1e-12)
    res = camb_cosmo_mnu.camb_results
    z_camb = np.asarray(res.Params.Transfer.PK_redshifts, dtype=np.float64)
    idx = np.array([int(np.argmin(np.abs(z_camb - zi))) for zi in np.asarray(g.z)])
    npt.assert_allclose(z_camb[idx], np.asarray(g.z), rtol=0.0, atol=1e-12)
    s8_camb = np.asarray(res.get_sigmaR(8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=True), dtype=np.float64)[idx] * math.sqrt(camb_cosmo_mnu.camb_pk_scale)
    npt.assert_allclose(np.asarray(ks_p), 0.05618 * (s8_camb ** (-1.013)) * h, rtol=2e-3)
    npt.assert_allclose(np.asarray(camb_grid_mnu_h.k)[:, None] / np.asarray(ks_h)[None, :], np.asarray(g.k)[:, None] / np.asarray(ks_p)[None, :], rtol=1e-12)

    # Asymptotic limits, extremes, and invalid inputs
    ks0 = 0.05
    npt.assert_allclose(float(_damp_jit(ks0, 3.0, ks0)), 1.5, rtol=1e-15)
    npt.assert_allclose(float(_damp_jit(1e-3 * ks0, 1.0, ks0)), (1e-3) ** 4, rtol=1e-11)
    npt.assert_allclose(float(_damp_jit(1e3 * ks0, 1.0, ks0)), 1.0, rtol=1e-11)
    assert float(_damp_jit(1e-300, 1.0, 1e300)) == 0.0 and float(_damp_jit(1e300, 1.0, 1e-300)) == 1.0
    assert float(_damp_jit(0.0, 5.0, ks0)) == 0.0 and float(_damp_jit(0.1, 5.0, 0.0)) == 5.0
    assert bool(jnp.isnan(_damp_jit(0.0, 5.0, 0.0))) and bool(jnp.isnan(_damp_jit(-1.0, 5.0, ks0)))

    # Low-k white-noise boost suppressed from 3-19% to <1e-3; high-k (k >= 1) within 0.1%.
    ik_lo, ik_hi = 0, np.asarray(g.k) >= 1.0
    for label, pair in (("Pgg_s", (gal_s, None)), ("Pgg", (gal, None)), ("PgI", (gal, cib)), ("PII", (cib, None)), ("Pmm", (mu_hm, None))):
        ps_d = _pk3d_jit(g, pair[0], pair[1], structure=st, hmalpha=0.7, one_halo_damping=True)
        ps_u = _pk3d_jit(g, pair[0], pair[1], structure=st, hmalpha=0.7, one_halo_damping=False)
        rel_lo = np.max(np.abs(np.asarray(ps_d.p_tot)[..., ik_lo, :] / np.asarray(ps_d.p_2h)[..., ik_lo, :] - 1.0))
        rel_hi = np.max(np.abs(np.asarray(ps_d.p_tot)[..., ik_hi, :] / np.asarray(ps_u.p_tot)[..., ik_hi, :] - 1.0))
        assert rel_lo < 1e-3, f"Expected damped k=1e-3 within 1e-3 of 2h for {label}, got {rel_lo}"
        assert rel_hi < 1e-3, f"Expected damped k>=1 within 1e-3 of undamped for {label}, got {rel_hi}"

    # Smooth 1st & 2nd AD across branch boundary k == k_star (exact: D'(1)=1, D''(1)=-1)
    def f_d(xy):
        return damp_one_halo(xy[0], 2.5, xy[1])

    x0 = jnp.array([ks0, ks0], dtype=jnp.float64)
    g_d, H_d = np.asarray(jax.jit(jax.grad(f_d))(x0)), np.asarray(jax.jit(jax.hessian(f_d))(x0))
    npt.assert_allclose(g_d, [2.5 / ks0, -2.5 / ks0], rtol=1e-13)
    npt.assert_allclose(H_d, (2.5 / ks0**2) * np.array([[-1.0, 0.0], [0.0, 1.0]]), rtol=1e-13, atol=1e-10)
