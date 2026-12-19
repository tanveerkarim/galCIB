"""Physics and numerical unit tests for Milestone 4 Unit 2 pure-JAX tracers.

Independent oracles (10 cohesive tests):
1. Exact ``k -> 0`` (``u = 1``) & finite ``k_min`` bias limits + Mead+2020 counterterm ``A(z)``.
2. ``GalaxyTracer`` ``strict_conformity`` SciPy Simpson parity, c-c exclusion & ``1/nbar`` scaling.
3. ``CIBTracer`` Option 1A ``W_cib``, ``S_eff`` cancellation, symmetry, c-c exclusion & equivalence.
4. Total-matter lensing (``use_cb=False``), ``W_kappa`` oracle & Massara+2014 ``(1 - f_nu)^2``.
5. CAMB ``mead2020`` Halofit convergence, nonlinear boost & ``hmalpha=0.7`` vs ``1.0`` dip cure.
6. Exact little-``h`` invariance (``< 1e-12``) across ``pk_nl_grid``, all 4 tracers & Limber integrands.
7. Zero-support redshift bins & ``NaN``/negative denominator reverse-mode VJP sibling isolation.
8. ``jax.grad`` vs central FD: ``GalaxyTracer`` & ``CIBTracer`` + color-correction shot-noise AD.
9. ``jax.grad`` vs central FD: ``MagnificationTracer``, ``CMBLensingTracer``, ``chi_star`` & ``pk_nl``.
10. Discrete vs continuous pairing rules, positivity, Simpson ``P_mm^1h`` & Cauchy–Schwarz.
"""

from dataclasses import replace
import math
import warnings

import camb
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import simpson

from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo.profiles import nfw_profile
from galCIB.halo.structure import HaloStructure, compute_halo_structure
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.emissivity import CIBEmissivity, evaluate_cib_emissivity
from galCIB.physics.cib.observables import effective_cib_bias
from galCIB.physics.cib.sed import Y23_SED_SPEC
from galCIB.physics.cib.sfr import M21_SFR_SPEC
from galCIB.physics.galaxy.models import DESI_ELG_HOD_SPEC, GHOD_HOD_SPEC, HOD_REGISTRY
from galCIB.physics.galaxy.observables import effective_galaxy_bias, nbar_from_dndz_per_deg2
from galCIB.tracers import (
    CIBTracer, CMBLensingTracer, GalaxySurvey, GalaxyTracer, MagnificationTracer,
    TracerHaloKernel, cib_geometric_window, tracer_one_halo_auto_power, tracer_two_halo_integral,
)
from galCIB.tracers.models import _safe_divide_norm

enable_x64()

_Z_NL = np.array([0.1, 0.5, 1.0, 2.0], dtype=np.float64)
_K_NL = np.logspace(-4.0, 1.2, 60)
_MH_NL = np.logspace(9.0, 15.0, 61)
_struct_jit, _nfw_jit = jax.jit(compute_halo_structure), jax.jit(nfw_profile)
_i2h_jit, _p1h_jit = jax.jit(tracer_two_halo_integral), jax.jit(tracer_one_halo_auto_power)


@pytest.fixture(scope="module")
def camb_nl_pair() -> tuple[CosmologyGrid, CosmologyGrid, float]:
    """Paired physical & little-h Planck18 grids with CAMB mead2020 pk_nl and As."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"(Massive neutrinos|use_little_h)")
        c_p = Cosmology(_Z_NL, _K_NL, _MH_NL, compute_pk_nl=True, halofit_version="mead2020", use_little_h=False)
        h = float(c_p.h)
        c_h = Cosmology(_Z_NL, _K_NL / h, _MH_NL * h, compute_pk_nl=True, halofit_version="mead2020", use_little_h=True)
    return c_p.to_jax_grid(), c_h.to_jax_grid(), float(c_p.As)


def _struct_stub(g: CosmologyGrid, b_h: jax.Array | None = None) -> HaloStructure:
    ones = jnp.ones((g.NMh, g.Nz), dtype=jnp.float64)
    return HaloStructure(r_delta=ones, c=5.0 * ones, r_s=0.2 * ones, nu=ones, b_h=(0.8 + 0.35 * (g.log10Mh[:, None] - 10.0) + 0.25 * g.z[None, :]) if b_h is None else b_h)
def _synth_dndz(g: CosmologyGrid) -> jax.Array: return 1500.0 * jnp.exp(-0.5 * ((g.z - 1.1) / 0.35) ** 2) + 50.0
def _build_gal_survey(g: CosmologyGrid, dndz: jax.Array | None = None, mag_alpha: float | None = 1.8) -> GalaxySurvey:
    return GalaxySurvey.from_grid(g, dndz_per_deg2=_synth_dndz(g) if dndz is None else dndz, mag_alpha=mag_alpha, name="elg")
def _em_stub(g: CosmologyGrid, dc: jax.Array, ds: jax.Array) -> CIBEmissivity:
    n_nu, n_mh, n_z = dc.shape
    return CIBEmissivity(dj_cen=dc, dj_sub=ds, snu=jnp.ones((n_nu, n_z)), sfr_cen=jnp.ones((n_mh, n_z)), sfr_sub=jnp.ones((n_mh, n_z)), ncen_ir=jnp.ones((n_mh, n_z)), use_little_h=g.use_little_h)
def _limber_1h(g: CosmologyGrid, t, p1h: jax.Array) -> jax.Array: return g.geom_factor * (t.W_2d[:, None, :] * t.W_2d[None, :, :]) * p1h[:, :, 0, :]


# 1. Exact k -> 0 (u = 1) and finite k_min bias limits + Mead+2020 counterterm
def test_k_to_zero_u1_and_finite_kmin_bias_limits(camb_grid_mnu, planck_bandpasses_512):
    """Exact u=1 machine-precision limits, finite k_min=1e-3 bias & A(z) counterterm."""
    st = _struct_jit(camb_grid_mnu)
    ones_kz = jnp.ones((3, camb_grid_mnu.Nz), dtype=jnp.float64)
    g0 = camb_grid_mnu.with_overrides(
        k=jnp.array([1e-12, 1e-3, 1.0]), pk_grid=ones_kz, pk_cb_grid=ones_kz, dlnpk_dlnk=jnp.zeros_like(ones_kz), pk_nl_grid=None
    )
    u0 = _nfw_jit(g0, st)
    npt.assert_allclose(np.asarray(u0[0]), 1.0, rtol=1e-13, atol=1e-13, err_msg="u_NFW(k=1e-12) != 1")

    surv = _build_gal_survey(g0)
    gal = GalaxyTracer.from_model(g0, st, surv, hod="DESI-ELG", profile=u0)
    cib = CIBTracer.from_model(g0, st, planck_bandpasses_512, sfr_model="M21", profile=u0)
    mag = MagnificationTracer.from_survey(g0, surv, structure=st, matter_model="halo_model", u_m=u0)
    i_g, i_c, i_m = _i2h_jit(g0, st, gal), _i2h_jit(g0, st, cib), _i2h_jit(g0, st, mag)
    b_g, b_c = effective_galaxy_bias(g0, st, gal.occupation), effective_cib_bias(g0, st, cib.emissivity)

    npt.assert_allclose(np.asarray(i_g[0, 0]), np.asarray(b_g), rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(i_c[:, 0]), np.asarray(b_c), rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(i_m[0, 0]), 1.0, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(np.asarray(i_g[0, 1]), np.asarray(b_g), rtol=1e-3, atol=0.0)
    npt.assert_allclose(np.asarray(i_c[:, 1]), np.asarray(b_c), rtol=1e-3, atol=0.0)
    npt.assert_allclose(np.asarray(i_m[0, 1]), 1.0, rtol=1e-3, atol=0.0)

    ct = np.asarray(mag.halo_kernel.i2h_counterterm)[0]
    assert np.all((ct > 0.0) & (ct < 0.75))
    pmm_2h_low = (np.asarray(i_m[0, 1]) ** 2) * np.asarray(camb_grid_mnu.pk_grid[0])
    npt.assert_allclose(pmm_2h_low, np.asarray(camb_grid_mnu.pk_grid[0]), rtol=2e-3, atol=0.0)


# 2. GalaxyTracer strict_conformity vs False, Simpson parity & 1/nbar scaling
def test_galaxy_tracer_conformity_simpson_and_scaling(camb_grid_mnu):
    """GalaxyTracer matches SciPy Simpson, excludes c-c pairs, and obeys 1/nbar scaling."""
    st = _struct_jit(camb_grid_mnu)
    u = _nfw_jit(camb_grid_mnu, st)
    surv = _build_gal_survey(camb_grid_mnu)
    nbar_target = np.asarray(nbar_from_dndz_per_deg2(camb_grid_mnu, dndz_per_deg2=surv.dndz_per_deg2))
    lmh, hmf, bh, u_np = (np.asarray(a) for a in (camb_grid_mnu.log10Mh, camb_grid_mnu.hmf_grid, st.b_h, u))

    for hod_name, strict in (("DESI-ELG", True), ("GHOD", False)):
        gal = GalaxyTracer.from_model(camb_grid_mnu, st, surv, hod=hod_name, strict_conformity=strict, profile=u)
        nbar = np.asarray(gal.nbar_g)
        npt.assert_allclose(nbar, nbar_target, rtol=1e-13, atol=0.0)
        nc, ns = np.asarray(gal.occupation.ncen), np.asarray(gal.occupation.nsat)
        wcs, wss = np.asarray(gal.occupation.cen_sat_pairs), np.asarray(gal.occupation.sat_sat_pairs)
        ig_ref = simpson(hmf[None] * bh[None] * (nc[None] + ns[None] * u_np), x=lmh, axis=1) / nbar[None]
        p1h_ref = simpson(hmf[None] * (2.0 * wcs[None] * u_np + wss[None] * u_np**2), x=lmh, axis=1) / (nbar[None] ** 2)
        npt.assert_allclose(np.asarray(_i2h_jit(camb_grid_mnu, st, gal))[0], ig_ref, rtol=1e-12, atol=0.0)
        p1h = np.asarray(_p1h_jit(camb_grid_mnu, gal))[0, 0]
        npt.assert_allclose(p1h, p1h_ref, rtol=1e-12, atol=0.0)
        cc_self = simpson(hmf * nc**2, x=lmh, axis=0) / (nbar**2)
        assert np.all(cc_self > 0.0) and np.all(p1h < p1h_ref + cc_self[None])

    c = 2.5
    p_elg, p_ghod = DESI_ELG_HOD_SPEC.defaults(), GHOD_HOD_SPEC.defaults()
    gt1 = GalaxyTracer.from_occupation(camb_grid_mnu, surv, HOD_REGISTRY.get("DESI-ELG").evaluate(camb_grid_mnu, p_elg, strict_conformity=True), u, normalize_to_dndz=False)
    gt2 = GalaxyTracer.from_occupation(camb_grid_mnu, surv, HOD_REGISTRY.get("DESI-ELG").evaluate(camb_grid_mnu, {**p_elg, "Ac": c * p_elg["Ac"]}, strict_conformity=True), u, normalize_to_dndz=False)
    npt.assert_allclose(np.asarray(gt2.nbar_g) / np.asarray(gt1.nbar_g), c, rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_p1h_jit(camb_grid_mnu, gt2)) / np.asarray(_p1h_jit(camb_grid_mnu, gt1)), 1.0 / c, rtol=1e-13, atol=0.0)

    gf1 = GalaxyTracer.from_occupation(camb_grid_mnu, surv, HOD_REGISTRY.get("GHOD").evaluate(camb_grid_mnu, p_ghod, strict_conformity=False), u, normalize_to_dndz=False)
    gf2 = GalaxyTracer.from_occupation(camb_grid_mnu, surv, HOD_REGISTRY.get("GHOD").evaluate(camb_grid_mnu, {**p_ghod, "Ac": c * p_ghod["Ac"], "As": c * p_ghod["As"]}, strict_conformity=False), u, normalize_to_dndz=False)
    npt.assert_allclose(np.asarray(gf2.nbar_g) / np.asarray(gf1.nbar_g), c, rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_p1h_jit(camb_grid_mnu, gf2)), np.asarray(_p1h_jit(camb_grid_mnu, gf1)), rtol=1e-13, atol=0.0)


# 3. CIBTracer Option 1A: W_cib, S_eff cancellation, symmetry & unnormalized equivalence
def test_cib_tracer_option1a_simpson_and_equivalence(camb_grid_mnu, planck_bandpasses_512):
    """CIBTracer Option 1A matches Simpson, cancels S_eff, is symmetric & excludes c-c."""
    st = _struct_jit(camb_grid_mnu)
    u = _nfw_jit(camb_grid_mnu, st)
    cib = CIBTracer.from_model(camb_grid_mnu, st, planck_bandpasses_512, sfr_model="M21", profile=u, color_correction="planck")
    z, jbar = np.asarray(camb_grid_mnu.z), np.asarray(cib.jbar)
    lmh, hmf, bh, u_np = (np.asarray(a) for a in (camb_grid_mnu.log10Mh, camb_grid_mnu.hmf_grid, st.b_h, u))
    npt.assert_allclose(np.asarray(cib.W_cib), jbar / (1.0 + z)[None], rtol=1e-14, atol=0.0)

    wc, ws = np.asarray(cib.emissivity.dj_cen) / jbar[:, None, :], np.asarray(cib.emissivity.dj_sub) / jbar[:, None, :]
    i_c, p_c = np.asarray(_i2h_jit(camb_grid_mnu, st, cib)), np.asarray(_p1h_jit(camb_grid_mnu, cib))
    i_ref = simpson(hmf[None, None] * bh[None, None] * (wc[:, None] + ws[:, None] * u_np[None]), x=lmh, axis=2)
    cs_ref = simpson(hmf[None, None, None] * u_np[None, None] * wc[:, None, None] * ws[None, :, None], x=lmh, axis=3)
    ss_ref = simpson(hmf[None, None, None] * (u_np[None, None] ** 2) * ws[:, None, None] * ws[None, :, None], x=lmh, axis=3)
    p_ref = cs_ref + np.swapaxes(cs_ref, 0, 1) + ss_ref
    npt.assert_allclose(i_c, i_ref, rtol=1e-12, atol=0.0)
    npt.assert_allclose(p_c, p_ref, rtol=1e-12, atol=0.0)
    npt.assert_allclose(p_c, np.swapaxes(p_c, 0, 1), rtol=1e-14, atol=0.0)
    cc_self = simpson(hmf[None, None] * wc[:, None] * wc[None, :], x=lmh, axis=2)
    assert np.all(cc_self > 0.0) and np.all(p_c < p_ref + cc_self[:, :, None])

    scale_nz = jnp.asarray([0.3, 2.7, 11.4])[:, None] * (1.0 + camb_grid_mnu.z)[None] ** 2
    em_s = replace(cib.emissivity, snu=cib.emissivity.snu * scale_nz, dj_cen=cib.emissivity.dj_cen * scale_nz[:, None, :], dj_sub=cib.emissivity.dj_sub * scale_nz[:, None, :])
    cib_s = CIBTracer.from_emissivity(camb_grid_mnu, em_s, u)
    npt.assert_allclose(np.asarray(cib_s.W_cib), np.asarray(cib.W_cib) * np.asarray(scale_nz), rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_i2h_jit(camb_grid_mnu, st, cib_s)), i_c, rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_p1h_jit(camb_grid_mnu, cib_s)), p_c, rtol=1e-13, atol=0.0)

    w_geom, w_cib_np = np.asarray(cib_geometric_window(camb_grid_mnu)), np.asarray(cib.W_cib)
    p_emis_ref = p_ref * (jbar[:, None, None] * jbar[None, :, None])
    npt.assert_allclose(w_cib_np[:, None, None] * w_cib_np[None, :, None] * p_c, (w_geom * w_geom)[None, None, None] * p_emis_ref, rtol=1e-12, atol=0.0)


# 4. Total-matter lensing, W_kappa oracle & Massara+2014 (1 - f_nu)^2 scaling
def test_total_matter_lensing_massara14_nu_scaling(camb_grid_mnu, camb_nl_pair):
    """Lensing tracers use total matter (use_cb=False) and obey exact (1 - f_nu)^2 scaling."""
    st_mnu, u_mnu = _struct_jit(camb_grid_mnu), _nfw_jit(camb_grid_mnu, _struct_jit(camb_grid_mnu))
    surv = _build_gal_survey(camb_grid_mnu)
    mag = MagnificationTracer.from_survey(camb_grid_mnu, surv, structure=st_mnu, matter_model="halo_model", u_m=u_mnu)
    cmb = CMBLensingTracer.from_grid(camb_grid_mnu, structure=st_mnu, matter_model="halo_model", u_m=u_mnu)
    assert mag.use_cb is False and cmb.use_cb is False

    z, chi, cs = np.asarray(camb_grid_mnu.z), np.asarray(camb_grid_mnu.chi), float(camb_grid_mnu.chi_star)
    wk_ref = 1.5 * float(camb_grid_mnu.Om0) * (float(camb_grid_mnu.H0_over_c_grid) ** 2) * (1.0 + z) * chi * np.maximum(cs - chi, 0.0) / cs
    npt.assert_allclose(np.asarray(cmb.W_kappa), wk_ref, rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_i2h_jit(camb_grid_mnu, st_mnu, mag)), np.asarray(_i2h_jit(camb_grid_mnu, st_mnu, cmb)), rtol=1e-15, atol=0.0)
    npt.assert_allclose(np.asarray(_p1h_jit(camb_grid_mnu, mag)), np.asarray(_p1h_jit(camb_grid_mnu, cmb)), rtol=1e-15, atol=0.0)

    # Exact Massara+2014 (1 - f_nu)^2 = (mean_cb_density0 / mean_density0)^2 at fixed hmf/u_m
    for f_nu, rho_tot in ((float(camb_grid_mnu.Onu0 / camb_grid_mnu.Om0), camb_grid_mnu.mean_density0), (0.05, camb_grid_mnu.mean_cb_density0 / 0.95)):
        g_cb = camb_grid_mnu.with_overrides(mean_density0=camb_grid_mnu.mean_cb_density0)
        g_tot = camb_grid_mnu.with_overrides(mean_density0=rho_tot)
        r = np.asarray(_p1h_jit(g_tot, MagnificationTracer.from_window(g_tot, mag.W_mu, structure=st_mnu, matter_model="halo_model", u_m=u_mnu))) / np.asarray(
            _p1h_jit(g_cb, MagnificationTracer.from_window(g_cb, mag.W_mu, structure=st_mnu, matter_model="halo_model", u_m=u_mnu))
        )
        npt.assert_allclose(r, (1.0 - f_nu) ** 2, rtol=1e-13, atol=0.0)

    # Full CAMB comparison at FIXED A_s (isolating free-streaming suppression from fixed-sigma8_tot boost)
    g_nl, _, as_val = camb_nl_pair
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"Massive neutrinos")
        g_0 = Cosmology(_Z_NL, _K_NL, _MH_NL, As=as_val, mnu=0.0, n_massive_neutrinos=0).to_jax_grid()
    st_n, st_0 = _struct_jit(g_nl), _struct_jit(g_0)
    p_n = np.asarray(_p1h_jit(g_nl, MagnificationTracer.from_window(g_nl, jnp.ones(g_nl.Nz), structure=st_n, matter_model="halo_model")))[0, 0]
    p_0 = np.asarray(_p1h_jit(g_0, MagnificationTracer.from_window(g_0, jnp.ones(g_0.Nz), structure=st_0, matter_model="halo_model")))[0, 0]
    assert np.median(p_n / p_0) < 0.99, f"Expected fixed-As massive-nu suppression, got {np.median(p_n / p_0):.4f}"


# 5. CAMB mead2020 Halofit convergence, nonlinear boost & hmalpha=0.7 vs 1.0
def test_camb_halofit_and_hmalpha_transition(camb_nl_pair):
    """CAMB mead2020 matches linear k->0, boosts k>=1, and hmalpha=0.7 removes transition dip."""
    g, _, _ = camb_nl_pair
    st, u = _struct_jit(g), _nfw_jit(g, _struct_jit(g))
    k, p_lin, p_nl = np.asarray(g.k), np.asarray(g.pk_grid), np.asarray(g.pk_nl_grid)
    npt.assert_allclose(p_nl[0] / p_lin[0], 1.0, rtol=1e-4, atol=0.0)
    assert np.all(p_nl[k >= 1.0, 0] / p_lin[k >= 1.0, 0] > 5.0)

    for t in (MagnificationTracer.from_window(g, jnp.ones(g.Nz), matter_model="halofit"), CMBLensingTracer.from_grid(g, matter_model="halofit")):
        npt.assert_allclose(np.asarray(t.halo_kernel.pk_nl), p_nl, rtol=1e-15, atol=0.0)
        with pytest.raises(ValueError, match="nonlinear_field"):
            tracer_two_halo_integral(g, st, t)
    # Independent direct CAMB mead2020 oracle confirming delta_tot (not delta_nonu)
    h2 = (float(g.H0) / 100.0) ** 2
    p_c = camb.set_params(H0=float(g.H0), ombh2=0.04897 * h2, omch2=(0.30966 - 0.04897) * h2, mnu=float(g.mnu), num_massive_neutrinos=1, neutrino_hierarchy="degenerate", nnu=3.046, TCMB=2.7255, ns=0.9665, As=camb_nl_pair[2], WantTransfer=True, WantCls=False, NonLinear=camb.model.NonLinear_pk, NonLinearModel=camb.nonlinear.Halofit(halofit_version="mead2020"))
    p_c.set_matter_power(redshifts=sorted([0.0, *map(float, _Z_NL)], reverse=True), kmax=max(float(_K_NL.max()) * 1.25, 20.0), silent=True)
    res_c = camb.get_results(p_c)
    ek = max(1.0e4, float(_K_NL.max()) * 2.0)
    p_tot_ref = res_c.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False, var1="delta_tot", var2="delta_tot", extrap_kmax=ek, return_z_k=False).P(_Z_NL, k).T
    p_cb_ref = res_c.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False, var1="delta_nonu", var2="delta_nonu", extrap_kmax=ek, return_z_k=False).P(_Z_NL, k).T
    npt.assert_allclose(p_nl, p_tot_ref, rtol=1e-12, atol=0.0)
    f_nu = float(g.Onu0 / g.Om0)
    assert np.all(p_nl[k >= 1.0, 0] / p_cb_ref[k >= 1.0, 0] < 1.0 - 0.5 * f_nu)

    mag_hm = MagnificationTracer.from_window(g, jnp.ones(g.Nz), structure=st, matter_model="halo_model", u_m=u)
    p1h = np.asarray(_p1h_jit(g, mag_hm))[0, 0]
    p2h = p_lin * (np.asarray(_i2h_jit(g, st, mag_hm))[0] ** 2)
    mask = (k >= 0.1) & (k <= 2.0)
    r10 = (p1h + p2h)[mask, 0] / p_nl[mask, 0]
    r07 = ((p1h**0.7 + p2h**0.7) ** (1.0 / 0.7))[mask, 0] / p_nl[mask, 0]
    assert r10.min() < 0.85 and r07.min() > 0.99 and r07.min() > r10.min() + 0.15


# 6. Little-h invariance (< 1e-12) across pk_nl_grid, all 4 tracers & Limber integrands
def test_little_h_invariance_pk_nl_tracers_and_limber(camb_nl_pair, planck_bandpasses_512):
    """Exact < 1e-12 h-invariance across pk_nl, I_X, P_1h & Limber integrands for all 4 tracers."""
    g_p, g_h, _ = camb_nl_pair
    h, lh = float(g_p.h), math.log10(float(g_p.h))
    h3 = h**3
    npt.assert_allclose(np.asarray(g_h.pk_nl_grid) / h3, np.asarray(g_p.pk_nl_grid), rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(g_h.pk_nl_mpc3), np.asarray(g_p.pk_nl_mpc3), rtol=1e-12, atol=0.0)

    st_p, st_h = _struct_jit(g_p), _struct_jit(g_h)
    u_p, u_h = _nfw_jit(g_p, st_p), _nfw_jit(g_h, st_h)
    s_p, s_h = _build_gal_survey(g_p), _build_gal_survey(g_h)
    ep, sp = DESI_ELG_HOD_SPEC.defaults(), M21_SFR_SPEC.defaults()
    eh = {**ep, "log10Mc": ep["log10Mc"] + lh, "log10M0": ep["log10M0"] + lh, "log10M1": ep["log10M1"] + lh}
    sh = {**sp, "log10Mpeak": sp["log10Mpeak"] + lh}

    pairs = (
        ("gal", GalaxyTracer.from_model(g_p, st_p, s_p, hod="DESI-ELG", hod_params=ep, profile=u_p), GalaxyTracer.from_model(g_h, st_h, s_h, hod="DESI-ELG", hod_params=eh, profile=u_h)),
        ("cib", CIBTracer.from_model(g_p, st_p, planck_bandpasses_512, sfr_params=sp, profile=u_p), CIBTracer.from_model(g_h, st_h, planck_bandpasses_512, sfr_params=sh, profile=u_h)),
        ("mag_hm", MagnificationTracer.from_survey(g_p, s_p, structure=st_p, matter_model="halo_model", u_m=u_p), MagnificationTracer.from_survey(g_h, s_h, structure=st_h, matter_model="halo_model", u_m=u_h)),
        ("cmb_hm", CMBLensingTracer.from_grid(g_p, structure=st_p, matter_model="halo_model", u_m=u_p), CMBLensingTracer.from_grid(g_h, structure=st_h, matter_model="halo_model", u_m=u_h)),
    )
    for label, tp, th in pairs:
        npt.assert_allclose(np.asarray(_i2h_jit(g_h, st_h, th)), np.asarray(_i2h_jit(g_p, st_p, tp)), rtol=1e-12, atol=0.0, err_msg=f"{label} I_X")
        p1p, p1h = _p1h_jit(g_p, tp), _p1h_jit(g_h, th)
        npt.assert_allclose(np.asarray(p1h) / h3, np.asarray(p1p), rtol=1e-12, atol=0.0, err_msg=f"{label} P_1h")
        npt.assert_allclose(np.asarray(_limber_1h(g_h, th, p1h)), np.asarray(_limber_1h(g_p, tp, p1p)), rtol=1e-12, atol=0.0, err_msg=f"{label} Limber")

    for tp, th in (
        (MagnificationTracer.from_survey(g_p, s_p, matter_model="halofit"), MagnificationTracer.from_survey(g_h, s_h, matter_model="halofit")),
        (CMBLensingTracer.from_grid(g_p, matter_model="halofit"), CMBLensingTracer.from_grid(g_h, matter_model="halofit")),
    ):
        npt.assert_allclose(np.asarray(g_h.geom_factor * (th.W**2) * th.halo_kernel.pk_nl[0]), np.asarray(g_p.geom_factor * (tp.W**2) * tp.halo_kernel.pk_nl[0]), rtol=1e-12, atol=0.0)


# 7. Zero-support redshift bins & NaN/negative denominator VJP isolation
def test_zero_support_bins_and_nan_vjp_isolation(synthetic_grid):
    """Zero-support bins give exact 0.0; NaN/negative inputs isolate with zero VJP leakage."""
    g, st = synthetic_grid, _struct_stub(synthetic_grid)
    u = jnp.broadcast_to(jnp.linspace(1.0, 0.3, g.Nk)[:, None, None], (g.Nk, g.NMh, g.Nz))

    dndz_c = _synth_dndz(g)
    dndz_z = dndz_c.at[0].set(0.0).at[-1].set(0.0)
    occ = HOD_REGISTRY.get("DESI-ELG").evaluate(g, DESI_ELG_HOD_SPEC.defaults())
    def _gal_loss(dn):
        tr = GalaxyTracer.from_occupation(g, GalaxySurvey.from_grid(g, dndz_per_deg2=dn), occ, u)
        return jnp.sum(tracer_two_halo_integral(g, st, tr)[:, :, 1:-1]) + jnp.sum(tracer_one_halo_auto_power(g, tr)[:, :, :, 1:-1])
    tr_z = GalaxyTracer.from_occupation(g, GalaxySurvey.from_grid(g, dndz_per_deg2=dndz_z), occ, u)
    assert float(tr_z.W_g[0]) == 0.0 and float(tr_z.nbar_g[0]) == 0.0
    assert np.all(np.asarray(_i2h_jit(g, st, tr_z))[0, :, [0, -1]] == 0.0) and np.all(np.asarray(_p1h_jit(g, tr_z))[0, 0, :, [0, -1]] == 0.0)
    gg_z, gg_c = jax.jit(jax.grad(_gal_loss))(dndz_z), jax.jit(jax.grad(_gal_loss))(dndz_c)
    assert np.all(np.isfinite(np.asarray(gg_z))) and float(gg_z[0]) == 0.0 and float(gg_z[-1]) == 0.0
    npt.assert_allclose(np.asarray(gg_z[1:-1]), np.asarray(gg_c[1:-1]), rtol=1e-14, atol=0.0)

    dc_c = jnp.broadcast_to((jnp.array([1.0, 2.0])[:, None, None] * (1.0 + g.z)[None, None, :]), (2, g.NMh, g.Nz))
    ds_c = 0.5 * dc_c
    dc_z, ds_z = dc_c.at[:, :, 0].set(0.0), ds_c.at[:, :, 0].set(0.0)
    def _cib_loss(dc, ds):
        tr = CIBTracer.from_emissivity(g, _em_stub(g, dc, ds), u)
        return jnp.sum(tracer_two_halo_integral(g, st, tr)[:, :, 1:]) + jnp.sum(tracer_one_halo_auto_power(g, tr)[:, :, :, 1:])
    tc_z = CIBTracer.from_emissivity(g, _em_stub(g, dc_z, ds_z), u)
    assert np.all(np.asarray(tc_z.jbar[:, 0]) == 0.0) and np.all(np.asarray(_p1h_jit(g, tc_z))[:, :, :, 0] == 0.0)
    for gz, go in zip(jax.jit(jax.grad(_cib_loss, (0, 1)))(dc_z, ds_z), jax.jit(jax.grad(_cib_loss, (0, 1)))(dc_c, ds_c), strict=True):
        assert np.all(np.isfinite(np.asarray(gz))) and np.all(np.asarray(gz[:, :, 0]) == 0.0)
        npt.assert_allclose(np.asarray(gz[:, :, 1:]), np.asarray(go[:, :, 1:]), rtol=1e-14, atol=0.0)

    # Negative denominator (jbar < 0 for ALL bands at z[2]) & NaN in b_h / counterterm
    dc_neg = dc_c.at[:, :, 2].set(-10.0)
    tc_neg = CIBTracer.from_emissivity(g, _em_stub(g, dc_neg, ds_c), u)
    assert np.all(np.isnan(np.asarray(tc_neg.halo_kernel.w_cen[:, :, 2])))
    assert np.all(np.isfinite(np.delete(np.asarray(tc_neg.halo_kernel.w_cen), 2, axis=2)))
    def _neg_loss(dc):
        return jnp.sum(jnp.delete(tracer_two_halo_integral(g, st, CIBTracer.from_emissivity(g, _em_stub(g, dc, ds_c), u)), 2, axis=2))
    gn, g0 = jax.jit(jax.grad(_neg_loss))(dc_neg), jax.jit(jax.grad(_neg_loss))(dc_c)
    assert np.all(np.isfinite(np.asarray(gn))) and np.all(np.asarray(gn[:, :, 2]) == 0.0)
    npt.assert_allclose(np.delete(np.asarray(gn), 2, axis=2), np.delete(np.asarray(g0), 2, axis=2), rtol=1e-14, atol=0.0)

    def _mag_loss(bh, ct_val):
        uc = jnp.broadcast_to((g.Mh / g.mean_density0_grid)[None, :, None] * u, (1, g.Nk, g.NMh, g.Nz))
        tr = MagnificationTracer(W_mu=jnp.ones(g.Nz), halo_kernel=TracerHaloKernel(kind="continuous", u_cont=uc, i2h_counterterm=ct_val))
        return jnp.sum(jnp.delete(tracer_two_halo_integral(g, replace(st, b_h=bh), tr), 2, axis=2))
    ct_ok = jnp.zeros((1, g.Nz))
    gm_b = jax.jit(jax.grad(_mag_loss, (0, 1)))(st.b_h.at[3, 2].set(jnp.nan), ct_ok.at[0, 2].set(jnp.nan))
    gm_c = jax.jit(jax.grad(_mag_loss, (0, 1)))(st.b_h, ct_ok)
    assert np.all(np.isfinite(np.asarray(gm_b[0]))) and np.all(np.asarray(gm_b[0][:, 2]) == 0.0) and float(gm_b[1][0, 2]) == 0.0
    npt.assert_allclose(np.delete(np.asarray(gm_b[0]), 2, axis=1), np.delete(np.asarray(gm_c[0]), 2, axis=1), rtol=1e-14, atol=0.0)

    # F3: sub-sqrt(tiny) denominators under jit+grad + floorless narrow-Gaussian n(z)
    f_sq, g_sq = jax.jit(lambda n, d: _safe_divide_norm(n, d, square=True)), jax.jit(jax.grad(lambda d, n: _safe_divide_norm(n, d, square=True)))
    for nv, dv in ((1e-170, 1e-160), (0.0, 1e-160), (0.0, 1e-200)):
        assert float(f_sq(nv, dv)) == 0.0 and float(g_sq(dv, nv)) == 0.0
    npt.assert_allclose(np.asarray(jax.jit(jax.grad(lambda d: jnp.nansum(_safe_divide_norm(jnp.array([1.0, 0.0]), d, square=True))))(jnp.array([1.0, 1e-160]))), [-2.0, 0.0], rtol=1e-14, atol=0.0)
    surv_nar = GalaxySurvey.from_grid(g, dndz_per_deg2=1500.0 * jnp.exp(-0.5 * ((g.z - 0.5) / 0.05) ** 2), name="nar")
    def _nar_loss(log10Mc, log10M0, Ac):
        tr = GalaxyTracer.from_model(g, st, surv_nar, hod="GHOD", hod_params={**GHOD_HOD_SPEC.defaults(), "log10Mc": log10Mc, "log10M0": log10M0, "Ac": Ac}, strict_conformity=False, profile=u)
        return jnp.sum(tr.W_g**2 * (tracer_two_halo_integral(g, st, tr)[0, 0] + tracer_one_halo_auto_power(g, tr)[0, 0, 0]))
    gp = GHOD_HOD_SPEC.defaults()
    nv, ng = jax.jit(jax.value_and_grad(_nar_loss, (0, 1, 2)))(jnp.float64(gp["log10Mc"]), jnp.float64(gp["log10M0"]), jnp.float64(gp["Ac"]))
    assert np.isfinite(float(nv)) and all(np.isfinite(float(x)) for x in ng)


# 8. jax.grad vs central FD: GalaxyTracer & CIBTracer + color-correction shot noise
def test_ad_vs_fd_galaxy_and_cib_tracers(synthetic_grid, planck_bandpasses_512):
    """Reverse-mode jax.grad matches central FD for galaxy/CIB params & color correction."""
    g, st = synthetic_grid, _struct_stub(synthetic_grid)
    u = jnp.broadcast_to(jnp.linspace(1.0, 0.25, g.Nk)[:, None, None], (g.Nk, g.NMh, g.Nz))
    surv, w_kz, eps = _build_gal_survey(g, mag_alpha=1.8), jnp.linspace(0.7, 1.3, g.Nk)[:, None] * jnp.linspace(1.2, 0.8, g.Nz)[None, :], 1e-5

    def _g_clus(log10Mc, log10M0):
        tr = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", hod_params={**DESI_ELG_HOD_SPEC.defaults(), "log10Mc": log10Mc, "log10M0": log10M0}, profile=u)
        return jnp.sum(w_kz * tracer_two_halo_integral(g, st, tr)[0]) + jnp.sum(w_kz * tracer_one_halo_auto_power(g, tr)[0, 0])
    def _g_wmu(alpha): return jnp.sum(GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", profile=u, mag_alpha=alpha).W_mu)
    ga = (jnp.float64(DESI_ELG_HOD_SPEC.defaults()["log10Mc"]), jnp.float64(DESI_ELG_HOD_SPEC.defaults()["log10M0"]))
    g_ad = jax.jit(jax.grad(_g_clus, (0, 1)))(*ga)
    for i, nm in enumerate(("log10Mc", "log10M0")):
        fd = (float(_g_clus(*(ga[:i] + (ga[i] + eps,) + ga[i + 1 :]))) - float(_g_clus(*(ga[:i] + (ga[i] - eps,) + ga[i + 1 :])))) / (2.0 * eps)
        npt.assert_allclose(float(g_ad[i]), fd, rtol=1e-6, atol=1e-9, err_msg=nm)
    npt.assert_allclose(float(jax.jit(jax.grad(_g_wmu))(1.8)), (float(_g_wmu(1.8 + eps)) - float(_g_wmu(1.8 - eps))) / (2.0 * eps), rtol=1e-6, atol=1e-12)
    def _c_od(log10Mpeak, eta_max, log10L0):
        tr = CIBTracer.from_model(g, st, planck_bandpasses_512, sfr_params={**M21_SFR_SPEC.defaults(), "log10Mpeak": log10Mpeak, "eta_max": eta_max}, sed_params={**Y23_SED_SPEC.defaults(), "log10L0": log10L0}, profile=u)
        return jnp.sum(w_kz[None] * tracer_two_halo_integral(g, st, tr)) + jnp.sum(w_kz[None, None] * tracer_one_halo_auto_power(g, tr))
    def _c_wcib(eta_max, log10L0):
        return jnp.sum(CIBTracer.from_model(g, st, planck_bandpasses_512, sfr_params={**M21_SFR_SPEC.defaults(), "eta_max": eta_max}, sed_params={**Y23_SED_SPEC.defaults(), "log10L0": log10L0}, profile=u).W_cib)
    ca = (jnp.float64(M21_SFR_SPEC.defaults()["log10Mpeak"]), jnp.float64(1.0), jnp.float64(Y23_SED_SPEC.defaults()["log10L0"]))
    c_ad = jax.jit(jax.grad(_c_od, (0, 1, 2)))(*ca)
    npt.assert_allclose(float(c_ad[0]), (float(_c_od(ca[0] + eps, ca[1], ca[2])) - float(_c_od(ca[0] - eps, ca[1], ca[2]))) / (2.0 * eps), rtol=1e-6, atol=1e-9)
    assert abs(float(c_ad[1])) < 1e-12 and abs(float(c_ad[2])) < 1e-12
    wc_ad, cw = jax.jit(jax.grad(_c_wcib, (0, 1)))(ca[1], ca[2]), ca[1:]
    for i, nm in enumerate(("eta_max", "log10L0")):
        fd = (float(_c_wcib(*(cw[:i] + (cw[i] + eps,) + cw[i + 1 :]))) - float(_c_wcib(*(cw[:i] + (cw[i] - eps,) + cw[i + 1 :])))) / (2.0 * eps)
        npt.assert_allclose(float(wc_ad[i]), fd, rtol=1e-6, atol=1e-9, err_msg=nm)

    # Color correction shot-noise identity & jax.grad w.r.t. color_correction
    c_sig = jnp.array([[10.0, 4.0, 2.0], [4.0, 20.0, 7.0], [2.0, 7.0, 50.0]])
    sn, cc0 = jnp.array([1.5, 3.0, 8.0]), jnp.array([1.097, 1.068, 0.995])
    em_c = evaluate_cib_emissivity(g, planck_bandpasses_512)
    def _cc_loss(cc, with_sn: bool):
        tr = CIBTracer.from_emissivity(g, em_c, u, color_correction=cc, shot_noise=sn, color_correct_shot_noise=with_sn)
        mat = tr.color_correction[:, None] * tr.color_correction[None, :]
        return jnp.sum(mat * (c_sig + tr.shot_noise) if tr.color_correct_shot_noise else (mat * c_sig + tr.shot_noise))
    npt.assert_allclose(np.asarray(jax.jit(jax.grad(lambda c: _cc_loss(c, True)))(cc0) - jax.jit(jax.grad(lambda c: _cc_loss(c, False)))(cc0)), 2.0 * np.asarray(cc0 * sn), rtol=1e-13, atol=0.0)


# 9. jax.grad vs central FD: MagnificationTracer, CMBLensingTracer, chi_star & pk_nl
def test_ad_vs_fd_lensing_tracers_and_pk_nl(synthetic_grid):
    """Reverse-mode jax.grad matches central FD for mag_alpha, chi_star & pk_nl."""
    g = synthetic_grid.with_overrides(chi_star=jnp.float64(1.4e4), pk_nl_grid=jnp.broadcast_to(jnp.linspace(1e4, 1e1, synthetic_grid.Nk)[:, None], (synthetic_grid.Nk, synthetic_grid.Nz)))
    st, surv = _struct_stub(g), _build_gal_survey(g, mag_alpha=1.8)
    u = jnp.broadcast_to(jnp.linspace(1.0, 0.3, g.Nk)[:, None, None], (g.Nk, g.NMh, g.Nz))
    w_kz, eps = jnp.linspace(0.8, 1.2, g.Nk)[:, None] * jnp.linspace(1.1, 0.9, g.Nz)[None, :], 1e-5

    def _mag_hm(a):
        tr = MagnificationTracer.from_survey(g, surv, structure=st, mag_alpha=a, matter_model="halo_model", u_m=u)
        return jnp.sum(tr.W_mu * (tracer_two_halo_integral(g, st, tr)[0, 0] + tracer_one_halo_auto_power(g, tr)[0, 0, 0]))
    def _cmb_hm(cs):
        tr = CMBLensingTracer.from_grid(g, structure=st, chi_star=cs, matter_model="halo_model", u_m=u)
        return jnp.sum(tr.W_kappa * (tracer_two_halo_integral(g, st, tr)[0, 0] + tracer_one_halo_auto_power(g, tr)[0, 0, 0]))
    npt.assert_allclose(float(jax.jit(jax.grad(_mag_hm))(1.8)), (float(_mag_hm(1.8 + eps)) - float(_mag_hm(1.8 - eps))) / (2.0 * eps), rtol=1e-6, atol=1e-9)
    npt.assert_allclose(float(jax.jit(jax.grad(_cmb_hm))(1.4e4)), (float(_cmb_hm(1.4e4 + 1.0)) - float(_cmb_hm(1.4e4 - 1.0))) / 2.0, rtol=1e-6, atol=1e-12)

    direction = jnp.asarray(np.random.default_rng(42).uniform(0.5, 1.5, size=(g.Nk, g.Nz))) * g.pk_nl_grid
    for label, builder in (("mag_hf", lambda p: MagnificationTracer.from_survey(g, surv, matter_model="halofit", pk_nl=p)), ("cmb_hf", lambda p: CMBLensingTracer.from_grid(g, matter_model="halofit", pk_nl=p))):
        def _hf_loss(p):
            tr = builder(p)
            return jnp.sum(w_kz * (g.geom_factor * (tr.W**2))[None, :] * tr.halo_kernel.pk_nl)
        ad_dir = float(np.sum(np.asarray(jax.jit(jax.grad(_hf_loss))(g.pk_nl_grid)) * np.asarray(direction)))
        fd_dir = (float(_hf_loss(g.pk_nl_grid + eps * direction)) - float(_hf_loss(g.pk_nl_grid - eps * direction))) / (2.0 * eps)
        npt.assert_allclose(ad_dir, fd_dir, rtol=1e-6, atol=1e-9, err_msg=label)

    # Counterterm cancellation on O(1)-scaled hmf: u_m == 1 => I_m == 1 => d I_m / d b_h == 0
    g_u = g.with_overrides(hmf_grid=jnp.full((g.NMh, g.Nz), 1e-5))
    def _im_bh(bh):
        tr = MagnificationTracer.from_window(g_u, jnp.ones(g_u.Nz), structure=replace(st, b_h=bh), matter_model="halo_model", u_m=jnp.ones((g_u.Nk, g_u.NMh, g_u.Nz)))
        return jnp.sum(tracer_two_halo_integral(g_u, replace(st, b_h=bh), tr))
    npt.assert_allclose(np.asarray(jax.jit(jax.grad(_im_bh))(st.b_h)), 0.0, rtol=0.0, atol=1e-13)


# 10. Discrete vs continuous pairing rules, positivity, Simpson P_mm^1h & Cauchy-Schwarz
def test_discrete_continuous_pairing_and_cauchy_schwarz(camb_grid_mnu, planck_bandpasses_512):
    """Positivity, continuous Simpson P_mm^1h, Cauchy-Schwarz & discrete pairing equivalence."""
    st = _struct_jit(camb_grid_mnu)
    u, surv = _nfw_jit(camb_grid_mnu, st), _build_gal_survey(camb_grid_mnu)
    gal = GalaxyTracer.from_model(camb_grid_mnu, st, surv, hod="GHOD", strict_conformity=False, profile=u)
    cib = CIBTracer.from_model(camb_grid_mnu, st, planck_bandpasses_512, profile=u)
    mag = MagnificationTracer.from_survey(camb_grid_mnu, surv, structure=st, matter_model="halo_model", u_m=u)

    for tr in (gal, cib, mag):
        diag = np.diagonal(np.asarray(_p1h_jit(camb_grid_mnu, tr)), axis1=0, axis2=1)
        assert np.all(diag >= 0.0) and np.all(np.isfinite(diag))

    lmh, hmf, mh = (np.asarray(a) for a in (camb_grid_mnu.log10Mh, camb_grid_mnu.hmf_grid, camb_grid_mnu.Mh))
    pmm_ref = simpson(hmf[None] * ((mh / float(camb_grid_mnu.mean_density0_grid))[None, :, None] ** 2) * (np.asarray(u) ** 2), x=lmh, axis=1)
    npt.assert_allclose(np.asarray(_p1h_jit(camb_grid_mnu, mag))[0, 0], pmm_ref, rtol=1e-12, atol=0.0)

    tilt = (camb_grid_mnu.Mh[None, :, None] / 1e12) ** jnp.asarray([-0.4, 0.0, 0.4])[:, None, None]
    p_t = np.asarray(_p1h_jit(camb_grid_mnu, CIBTracer.from_emissivity(camb_grid_mnu, replace(cib.emissivity, dj_cen=cib.emissivity.dj_cen * tilt, dj_sub=cib.emissivity.dj_sub * tilt), u)))
    for a in range(3):
        for b in range(a + 1, 3):
            lhs, rhs = p_t[a, b] ** 2, p_t[a, a] * p_t[b, b]
            assert np.all(lhs <= rhs * (1.0 + 1e-12)) and np.any(lhs < rhs * 0.999)

    gal_equiv = replace(gal, halo_kernel=TracerHaloKernel(kind="discrete", w_cen=gal.halo_kernel.w_cen, w_sat=gal.halo_kernel.w_sat, u_sat=u))
    npt.assert_allclose(np.asarray(_i2h_jit(camb_grid_mnu, st, gal_equiv)), np.asarray(_i2h_jit(camb_grid_mnu, st, gal)), rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(_p1h_jit(camb_grid_mnu, gal_equiv)), np.asarray(_p1h_jit(camb_grid_mnu, gal)), rtol=1e-14, atol=0.0)
