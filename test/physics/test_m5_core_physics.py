"""Independent physics and numerical verification for Milestone 5 Unit 1 (``HaloModel``).

1. Multi-bin parity vs. direct ``cl.py`` (2 DESI ELG bins x 3-band Planck HFI, M21+Y23+Zheng05).
2. M21 tabulated SED, ``color_correct_shot_noise=False``, and exact ``MJy/sr`` unit scaling.
3. Scalar ``mag_alpha`` dynamic caching parity under ``halofit`` (``3.1``, ``1.0``, ``0.2``).
4. Redshift-dependent ``mag_alpha(z)`` parity vs. direct ``cl.py`` (no scalar param exposed).
5. Zero-staleness ``matter_model="halo_model"`` with varied ``hmalpha`` and damping flags.
6. CMB lensing (``gkappa``, ``kappakappa``) and ``gg_cross`` (with/without mag) parity.
7. ``Ikappa`` probe parity vs. direct ``cl.py`` (``("cib", "kappa")`` and ``("kappa", "cib")``).
8. Exact little-``h`` invariance (``camb_grid_mnu`` vs. ``camb_grid_mnu_h``) across ``gg/gI/II``.
9. Shared galaxy parameters (``True`` and subset) and ``include_magnification`` override.
10. AD (``jax.jacfwd`` / ``jax.grad``) vs. central FD incl. ``mag_alpha``, ``hmalpha``, ``lambda_NFW``.
11. Traced ``NaN`` isolation in ``mag_alpha`` and physical invariants (positivity, Cauchy-Schwarz).
"""

import math
import warnings

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np
import numpy.testing as npt
import pytest

from galCIB import HaloModel
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo.profiles import evaluate_profile, nfw_profile
from galCIB.halo.structure import compute_halo_structure
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.emissivity import evaluate_cib_emissivity
from galCIB.physics.cib.sfr import DEFAULT_LOG10_M_MIN
from galCIB.physics.galaxy.models import HOD_REGISTRY
from galCIB.powerspectra.cl import (
    AngularPowerSpectrum,
    angular_power_spectrum,
    observed_galaxy_auto_cl,
    observed_galaxy_cib_cl,
    precompute_limber_weights,
)
from galCIB.powerspectra.pk3d import hmcode2020_kstar
from galCIB.tracers.models import (
    CIBTracer,
    CMBLensingTracer,
    GalaxyTracer,
    MagnificationTracer,
    planck_color_corrections,
)
from galCIB.tracers.surveys import GalaxySurvey

enable_x64()

_ELL = jnp.array([30.0, 120.0, 400.0, 1000.0, 1800.0], dtype=jnp.float64)
_COMPS = ("cl_1h", "cl_2h", "cl_clust", "cl_shot", "cl_tot")
_HOD_KEYS = ("gamma", "log10Mc", "sigmaM", "Ac", "As", "log10M0", "log10M1", "alpha_sat")
_PROF_KEYS = ("f_exp", "tau_exp", "lambda_NFW")
_SFR_KEYS = ("eta_max", "log10Mpeak", "sigmaM0", "tau", "zc", "mup_Mpeak")
_Y23_KEYS = ("log10L0", "beta_dust", "T0", "alpha_dust", "gamma_dust")
_NIR_KEYS = ("log10Mmin", "sigma_lnM", "mup_Mmin")

_struct_jit = jax.jit(compute_halo_structure, static_argnames=("halo_convention", "use_cb"))
_nfw_jit = jax.jit(nfw_profile)
_ang_jit = jax.jit(
    angular_power_spectrum,
    static_argnames=(
        "is_auto",
        "include_cross_cen_cen",
        "limber_offset",
        "interp_mode",
        "oob_policy",
        "apply_color_correction",
        "color_correct_shot_noise",
        "cib_units",
        "squeeze",
    ),
)


def _survey(grid: CosmologyGrid, name: str, z0: float, sig: float, amp: float = 1500.0, mag_alpha: float | Array | None = 1.8) -> GalaxySurvey:
    return GalaxySurvey.from_grid(grid, dndz_per_deg2=amp * jnp.exp(-0.5 * ((grid.z - z0) / sig) ** 2) + 40.0, mag_alpha=mag_alpha, name=name)


def _pick(params: dict, prefix: str, keys: tuple[str, ...]) -> dict:
    return {k: params[f"{prefix}.{k}"] for k in keys}


def _assert_close(got: AngularPowerSpectrum, ref: AngularPowerSpectrum, rtol: float = 1e-13, label: str = "") -> None:
    for c in _COMPS:
        npt.assert_allclose(np.asarray(getattr(got, c)), np.asarray(getattr(ref, c)), rtol=rtol, atol=0.0, err_msg=f"{label}.{c}")


def _direct_gal(g, st, s: GalaxySurvey, p: dict, prefix: str, *, sn: float = 0.0) -> GalaxyTracer:
    occ = HOD_REGISTRY.get("DESI-ELG").evaluate(g, _pick(p, prefix, _HOD_KEYS))
    u = evaluate_profile("mixed", g, st, _pick(p, prefix, _PROF_KEYS))
    s0 = GalaxySurvey(pz=s.pz, mag_alpha=None, dndz_per_deg2=s.dndz_per_deg2, Ntot_deg2=s.Ntot_deg2, name=s.name)
    return GalaxyTracer.from_occupation(g, s0, occ, u, shot_noise=sn, use_cb=True, name=s.name)


def _direct_cib(g, st, prov, p: dict, *, sed: str, sn_mat: Array, ncen_ir: str | None = None, cc: str | None = None, cc_sn: bool = True) -> CIBTracer:
    em = evaluate_cib_emissivity(
        g, prov, sfr_model="M21", sed_model=sed,
        sfr_params=_pick(p, "cib", _SFR_KEYS),
        sed_params=_pick(p, "cib", _Y23_KEYS) if sed == "Y23" else None,
        ncen_ir=ncen_ir,
        ncen_ir_params=_pick(p, "cib_ir", _NIR_KEYS) if ncen_ir else None,
        use_cb=True,
    )
    u = evaluate_profile("nfw", g, st, {"lambda_NFW": p["cib_prof.lambda_NFW"]})
    cc_arr = planck_color_corrections(prov.nu_eff_ghz) if cc == "planck" else None
    return CIBTracer.from_emissivity(g, em, u, color_correction=cc_arr, color_correct_shot_noise=cc_sn, shot_noise=sn_mat, use_cb=True, name="cib")


def _sym_sn(p: dict, labels: tuple[str, ...]) -> Array:
    mat = jnp.zeros((len(labels), len(labels)), dtype=jnp.float64)
    for i, li in enumerate(labels):
        for j in range(i, len(labels)):
            v = p[f"cib.sn_II_{li}x{labels[j]}"]
            mat = mat.at[i, j].set(v).at[j, i].set(v)
    return mat


@pytest.fixture(scope="module")
def base_env(camb_grid_mnu):
    g = camb_grid_mnu
    st = _struct_jit(g, halo_convention="canonical", use_cb=True)
    u_nfw = _nfw_jit(g, st)
    lw = precompute_limber_weights(g, _ELL, limber_offset=0.5, interp_mode="log_log")
    ks = hmcode2020_kstar(g, use_cb=True)
    s0 = _survey(g, "elg0", z0=0.90, sig=0.25, amp=1400.0, mag_alpha=1.8)
    s1 = _survey(g, "elg1", z0=1.35, sig=0.30, amp=1100.0, mag_alpha=2.2)
    return g, st, u_nfw, lw, ks, s0, s1


# 1. Multi-bin parity vs direct cl.py (2 ELG bins x 3-band Planck HFI, M21+Y23+Zheng05)
def test_multibin_y23_ncen_ir_parity_vs_direct_cl(base_env, planck_bandpasses_512):
    """Exact (<1e-13) multi-bin parity vs direct cl.py with Y23 SED, Zheng05 ncen_ir, CC+SN."""
    g, st, _, lw, ks, s0, s1 = base_env
    model = HaloModel(
        g, _ELL, galaxy_surveys=(s0, s1), cib_sed_provider=planck_bandpasses_512,
        structure=st, cib_sfr="M21", cib_sed="Y23", cib_ncen_ir="Zheng05",
        gal_profile="mixed", cib_profile="nfw", color_correction="planck",
        color_correct_shot_noise=True, cib_units="Jy/sr",
    )
    p = model.defaults()
    p["elg0.log10Mc"], p["elg0.As"], p["elg0.f_exp"], p["elg0.sn_gg"] = 11.75, 0.38, 0.50, 2.2e-7
    p["elg1.log10Mc"], p["elg1.As"], p["elg1.f_exp"], p["elg1.sn_gg"] = 11.95, 0.45, 0.65, 3.1e-7
    p["cib.log10L0"], p["cib.T0"], p["cib_ir.log10Mmin"] = -6.72, 21.8, 11.55
    labels = ("353", "545", "857")
    for b, base_sn in (("elg0", 1.5e-3), ("elg1", 2.0e-3)):
        for i, lbl in enumerate(labels):
            p[f"{b}.sn_gI_{lbl}"] = base_sn * (i + 1)
    for i, li in enumerate(labels):
        for j in range(i, 3):
            p[f"cib.sn_II_{li}x{labels[j]}"] = 40.0 * (i + 1) * (j + 1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        preds = model.predict(p, probes=("gg", "gI", "II"))
        sn_mat = _sym_sn(p, labels)
        cib_ref = _direct_cib(g, st, planck_bandpasses_512, p, sed="Y23", sn_mat=sn_mat, ncen_ir="Zheng05", cc="planck", cc_sn=True)
        for b, surv in (("elg0", s0), ("elg1", s1)):
            gal_ref = _direct_gal(g, st, surv, p, b, sn=p[f"{b}.sn_gg"])
            mu_ref = MagnificationTracer.from_survey(g, surv, matter_model="halofit")
            sn_gI = jnp.array([p[f"{b}.sn_gI_{lbl}"] for lbl in labels], dtype=jnp.float64)
            _assert_close(preds[(b, b)], observed_galaxy_auto_cl(g, gal_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halofit", hmalpha=0.7, one_halo_damping=ks, shot_noise=p[f"{b}.sn_gg"]), label=f"{b}x{b}")
            _assert_close(preds[(b, "cib")], observed_galaxy_cib_cl(g, gal_ref, cib_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halofit", hmalpha=0.7, one_halo_damping=ks, shot_noise=sn_gI, apply_color_correction=True, color_correct_shot_noise=True), label=f"{b}xcib")
    _assert_close(preds[("cib", "cib")], _ang_jit(g, cib_ref, weights=lw, structure=st, hmalpha=0.7, is_auto=True, one_halo_damping=ks, shot_noise=sn_mat, apply_color_correction=True, color_correct_shot_noise=True, cib_units="Jy/sr"), label="II")


# 2. M21 tabulated SED + color_correct_shot_noise=False + exact MJy/sr unit scaling
def test_m21_sed_mjy_units_and_shot_noise_cc_parity(base_env, m21_planck_sed_all):
    """Exact M21 SED parity, un-CC'd shot noise, and 1e-6 (gI) / 1e-12 (II) MJy/sr scaling."""
    g, st, _, lw, ks, s0, _ = base_env
    kw = dict(galaxy_surveys=s0, cib_sed_provider=m21_planck_sed_all, structure=st, cib_sfr="M21", cib_sed="M21", color_correction="planck", color_correct_shot_noise=False)
    m_jy, m_mjy = HaloModel(g, _ELL, cib_units="Jy/sr", **kw), HaloModel(g, _ELL, cib_units="MJy/sr", **kw)
    p = m_jy.defaults()
    labels = tuple(f"{int(round(f))}" for f in m21_planck_sed_all.nu_eff_ghz)
    for i, lbl in enumerate(labels):
        p[f"elg0.sn_gI_{lbl}"] = 5.0e-3 * (i + 1)
    for i, li in enumerate(labels):
        for j in range(i, len(labels)):
            p[f"cib.sn_II_{li}x{labels[j]}"] = 120.0 * (i + 1) * (j + 1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pr_jy, pr_mjy = m_jy.predict(p), m_mjy.predict(p)
        sn_mat = _sym_sn(p, labels)
        sn_gI = jnp.array([p[f"elg0.sn_gI_{lbl}"] for lbl in labels], dtype=jnp.float64)
        cib_ref = _direct_cib(g, st, m21_planck_sed_all, p, sed="M21", sn_mat=sn_mat, cc="planck", cc_sn=False)
        gal_ref = _direct_gal(g, st, s0, p, "elg0")
    mu_ref = MagnificationTracer.from_survey(g, s0, matter_model="halofit")
    _assert_close(pr_mjy[("elg0", "cib")], observed_galaxy_cib_cl(g, gal_ref, cib_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halofit", hmalpha=0.7, one_halo_damping=ks, shot_noise=sn_gI, color_correct_shot_noise=False, cib_units="MJy/sr"), label="m21_gI")
    _assert_close(pr_mjy[("cib", "cib")], _ang_jit(g, cib_ref, weights=lw, structure=st, hmalpha=0.7, is_auto=True, one_halo_damping=ks, shot_noise=sn_mat, color_correct_shot_noise=False, cib_units="MJy/sr"), label="m21_II")
    for c in _COMPS:
        npt.assert_allclose(np.asarray(getattr(pr_mjy[("elg0", "cib")], c)), 1e-6 * np.asarray(getattr(pr_jy[("elg0", "cib")], c)), rtol=1e-14, atol=0.0)
        npt.assert_allclose(np.asarray(getattr(pr_mjy[("cib", "cib")], c)), 1e-12 * np.asarray(getattr(pr_jy[("cib", "cib")], c)), rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(pr_mjy[("elg0", "cib")].cl_shot), 1e-6 * np.broadcast_to(np.asarray(sn_gI)[:, None], (len(labels), len(_ELL))), rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(pr_mjy[("cib", "cib")].cl_shot), 1e-12 * np.broadcast_to(np.asarray(sn_mat)[:, :, None], (len(labels), len(labels), len(_ELL))), rtol=1e-14, atol=0.0)


# 3. Scalar mag_alpha dynamic caching parity under halofit (3.1, 1.0, 0.2)
def test_scalar_mag_alpha_dynamic_cache_parity(base_env, planck_bandpasses_512):
    """Cached halofit scalar mag_alpha matches direct cl.py at alpha=3.1, 1.0 (zero), 0.2 (<0)."""
    g, st, _, lw, ks, s0, _ = base_env
    model = HaloModel(g, _ELL, galaxy_surveys=s0, cib_sed_provider=planck_bandpasses_512, structure=st, matter_model="halofit", free_params=["elg0.mag_alpha"])
    pb = model.defaults()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gal_ref = _direct_gal(g, st, s0, pb, "elg0")
        cib_ref = _direct_cib(g, st, planck_bandpasses_512, pb, sed="Y23", sn_mat=jnp.zeros((3, 3)))
        pr_nm = model.predict(pb, probes=("gg", "gI"), include_magnification=False)
        for alpha in (3.1, 1.0, 0.2):
            pr = model.predict({**pb, "elg0.mag_alpha": alpha}, probes=("gg", "gI"))
            mu_ref = MagnificationTracer.from_survey(g, _survey(g, "elg0", 0.90, 0.25, 1400.0, alpha), matter_model="halofit")
            _assert_close(pr[("elg0", "elg0")], observed_galaxy_auto_cl(g, gal_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halofit", hmalpha=0.7, one_halo_damping=ks), label=f"gg_a{alpha}")
            _assert_close(pr[("elg0", "cib")], observed_galaxy_cib_cl(g, gal_ref, cib_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halofit", hmalpha=0.7, one_halo_damping=ks), label=f"gI_a{alpha}")
            if alpha == 1.0:
                _assert_close(pr[("elg0", "elg0")], pr_nm[("elg0", "elg0")], rtol=1e-14, label="gg_zero_mag")
                _assert_close(pr[("elg0", "cib")], pr_nm[("elg0", "cib")], rtol=1e-14, label="gI_zero_mag")
            elif alpha == 0.2:
                assert np.all(np.asarray(pr[("elg0", "cib")].cl_tot - pr_nm[("elg0", "cib")].cl_tot) < 0.0), "Expected negative W_mu cross term for alpha=0.2 < 1"


# 4. Redshift-dependent mag_alpha(z) parity vs direct cl.py
def test_redshift_dependent_mag_alpha_parity(base_env, planck_bandpasses_512):
    """Non-constant mag_alpha(z) exposes no scalar param and matches direct cl.py (<1e-13)."""
    g, st, _, lw, ks, _, _ = base_env
    s_z = _survey(g, "elgz", z0=1.05, sig=0.28, amp=1300.0, mag_alpha=1.2 + 0.8 * g.z)
    model = HaloModel(g, _ELL, galaxy_surveys=s_z, cib_sed_provider=planck_bandpasses_512, structure=st)
    assert "elgz.mag_alpha" not in model.required_params
    p = model.defaults()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pr = model.predict(p, probes=("gg", "gI"))
        gal_ref = _direct_gal(g, st, s_z, p, "elgz")
        cib_ref = _direct_cib(g, st, planck_bandpasses_512, p, sed="Y23", sn_mat=jnp.zeros((3, 3)))
    mu_ref = MagnificationTracer.from_survey(g, s_z, matter_model="halofit")
    _assert_close(pr[("elgz", "elgz")], observed_galaxy_auto_cl(g, gal_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halofit", hmalpha=0.7, one_halo_damping=ks), label="gg_az")
    _assert_close(pr[("elgz", "cib")], observed_galaxy_cib_cl(g, gal_ref, cib_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halofit", hmalpha=0.7, one_halo_damping=ks), label="gI_az")


# 5. Zero-staleness matter_model="halo_model" with varied hmalpha & one_halo_damping
def test_halo_model_matter_zero_staleness(base_env, planck_bandpasses_512):
    """matter_model='halo_model' never caches stale cl_mumu when hmalpha/damping/alpha vary."""
    g, st, u_nfw, lw, ks, s0, _ = base_env
    for ohd, ks_ref, hma, alpha in ((True, ks, 0.7, 1.8), (False, False, 1.3, 2.6)):
        model = HaloModel(g, _ELL, galaxy_surveys=s0, cib_sed_provider=planck_bandpasses_512, structure=st, matter_model="halo_model", one_halo_damping=ohd, free_params=["hmalpha", "elg0.mag_alpha"])
        p = {**model.defaults(), "hmalpha": hma, "elg0.mag_alpha": alpha}
        s_a = _survey(g, "elg0", 0.90, 0.25, 1400.0, alpha)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pr = model.predict(p, probes=("gg", "gI"))
            gal_ref = _direct_gal(g, st, s_a, p, "elg0")
            cib_ref = _direct_cib(g, st, planck_bandpasses_512, p, sed="Y23", sn_mat=jnp.zeros((3, 3)))
        mu_ref = MagnificationTracer.from_survey(g, s_a, structure=st, matter_model="halo_model", u_m=u_nfw)
        _assert_close(pr[("elg0", "elg0")], observed_galaxy_auto_cl(g, gal_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halo_model", hmalpha=hma, one_halo_damping=ks_ref), label=f"hm_gg_{hma}")
        _assert_close(pr[("elg0", "cib")], observed_galaxy_cib_cl(g, gal_ref, cib_ref, weights=lw, mag_tracer=mu_ref, structure=st, matter_model="halo_model", hmalpha=hma, one_halo_damping=ks_ref), label=f"hm_gI_{hma}")
        assert pr[("elg0", "elg0")].decomposition == "halo_model"


# 6. CMB lensing (gkappa, kappakappa) and gg_cross (with/without mag) parity vs direct cl.py
def test_cmb_lensing_and_gg_cross_parity(base_env, planck_bandpasses_512):
    """Exact (<1e-13) parity for gkappa (g+mu), kappakappa, and gg_cross (with/without mag)."""
    g, st, _, lw, ks, s0, s1 = base_env
    model = HaloModel(g, _ELL, galaxy_surveys=(s0, s1), cib_sed_provider=planck_bandpasses_512, include_cmb_lensing=True, structure=st, matter_model="halofit", free_params=["elg0.mag_alpha", "elg1.mag_alpha"])
    p = {**model.defaults(), "elg0.mag_alpha": 2.7, "elg1.mag_alpha": 0.4}
    s0_a, s1_a = _survey(g, "elg0", 0.90, 0.25, 1400.0, 2.7), _survey(g, "elg1", 1.35, 0.30, 1100.0, 0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pr = model.predict(p, probes=("gkappa", "kappakappa", "gg_cross"))
        pr_nm = model.predict(p, probes=("gg_cross",), include_magnification=False)
        g0, g1 = _direct_gal(g, st, s0_a, p, "elg0"), _direct_gal(g, st, s1_a, p, "elg1")
    mu0, mu1 = MagnificationTracer.from_survey(g, s0_a, matter_model="halofit"), MagnificationTracer.from_survey(g, s1_a, matter_model="halofit")
    kap = CMBLensingTracer.from_grid(g, matter_model="halofit", name="kappa")
    kw = dict(weights=lw, structure=st, hmalpha=0.7, one_halo_damping=ks)
    for b, gb, mub in (("elg0", g0, mu0), ("elg1", g1, mu1)):
        npt.assert_allclose(np.asarray(pr[(b, "kappa")].cl_tot), np.asarray(_ang_jit(g, gb, kap, is_auto=False, **kw).cl_tot + _ang_jit(g, mub, kap, is_auto=False, **kw).cl_tot), rtol=1e-13, atol=0.0, err_msg=f"{b}_kappa")
    _assert_close(pr[("kappa", "kappa")], _ang_jit(g, kap, is_auto=True, **kw), label="kappakappa")
    g01 = _ang_jit(g, g0, g1, is_auto=False, **kw)
    _assert_close(pr_nm[("elg0", "elg1")], g01, label="gg_cross_nomag")
    tot_01 = g01.cl_tot + _ang_jit(g, mu0, g1, is_auto=False, **kw).cl_tot + _ang_jit(g, g0, mu1, is_auto=False, **kw).cl_tot + _ang_jit(g, mu0, mu1, is_auto=False, **kw).cl_tot
    npt.assert_allclose(np.asarray(pr[("elg0", "elg1")].cl_tot), np.asarray(tot_01), rtol=1e-13, atol=0.0, err_msg="gg_cross_mag")


# 7. Ikappa probe parity vs direct cl.py (("cib", "kappa") and ("kappa", "cib"))
def test_ikappa_probe_parity_vs_direct_cl(base_env, planck_bandpasses_512):
    """Exact (<1e-13) Ikappa parity vs direct cl.py for both ("cib", "kappa") and ("kappa", "cib")."""
    g, st, _, lw, ks, _, _ = base_env
    model = HaloModel(g, _ELL, cib_sed_provider=planck_bandpasses_512, include_cmb_lensing=True, structure=st, matter_model="halofit")
    p = model.defaults()
    pr = model.predict(p, probes=("Ikappa", ("kappa", "cib")))
    cib = _direct_cib(g, st, planck_bandpasses_512, p, sed="Y23", sn_mat=jnp.zeros((3, 3)))
    kap = CMBLensingTracer.from_grid(g, matter_model="halofit", name="kappa")
    ref = _ang_jit(g, cib, kap, weights=lw, structure=st, hmalpha=0.7, is_auto=False, one_halo_damping=ks)
    _assert_close(pr[("cib", "kappa")], ref, label="Ikappa")
    _assert_close(pr[("kappa", "cib")], ref, label="kappaI")
    assert (pr[("cib", "kappa")].tracer_a, pr[("cib", "kappa")].tracer_b) == ("cib", "kappa")
    assert (pr[("kappa", "cib")].tracer_a, pr[("kappa", "cib")].tracer_b) == ("kappa", "cib")


# 8. Exact little-h invariance across gg, gI, II
def test_exact_little_h_invariance(camb_grid_mnu, camb_grid_mnu_h, planck_bandpasses_512):
    """Exact (<1e-12) little-h invariance with log10(h)-shifted mass params (cib_log10_m_min stays physical)."""
    g_p, g_h = camb_grid_mnu, camb_grid_mnu_h
    lh = math.log10(float(g_p.h))
    kw = dict(cib_sed_provider=planck_bandpasses_512, cib_sfr="M21", cib_sed="Y23", cib_ncen_ir="Zheng05", color_correction="planck", cib_log10_m_min=DEFAULT_LOG10_M_MIN)
    m_p = HaloModel(g_p, _ELL, galaxy_surveys=_survey(g_p, "elg0", 1.0, 0.3, mag_alpha=1.9), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m_h = HaloModel(g_h, _ELL, galaxy_surveys=_survey(g_h, "elg0", 1.0, 0.3, mag_alpha=1.9), **kw)
        p_p = m_p.defaults()
        p_p["elg0.sn_gg"], p_p["elg0.sn_gI_353"], p_p["cib.sn_II_353x353"] = 1.4e-7, 2.0e-3, 55.0
        p_h = dict(p_p)
        for k in ("elg0.log10Mc", "elg0.log10M0", "elg0.log10M1", "cib.log10Mpeak", "cib_ir.log10Mmin"):
            p_h[k] = p_p[k] + lh
        pr_p, pr_h = m_p.predict(p_p), m_h.predict(p_h)
    for key in (("elg0", "elg0"), ("elg0", "cib"), ("cib", "cib")):
        _assert_close(pr_h[key], pr_p[key], rtol=1e-12, label=f"h_inv_{key}")


# 9. Shared galaxy params (True & subset) and include_magnification override parity
def test_shared_galaxy_params_and_mag_override_parity(base_env, planck_bandpasses_512):
    """shared_galaxy_params=True/subset and include_magnification=False match explicit baselines (<1e-14)."""
    g, st, _, _, _, s0, s1 = base_env
    kw = dict(galaxy_surveys=(s0, s1), cib_sed_provider=planck_bandpasses_512, structure=st)
    m_un, m_all = HaloModel(g, _ELL, **kw), HaloModel(g, _ELL, shared_galaxy_params=True, **kw)
    m_sub = HaloModel(g, _ELL, shared_galaxy_params=("log10Mc", "As", "lambda_NFW"), **kw)
    m_nm = HaloModel(g, _ELL, include_magnification=False, **kw)

    p_un = m_un.defaults()
    for b in ("elg0", "elg1"):
        p_un[f"{b}.log10Mc"], p_un[f"{b}.As"], p_un[f"{b}.lambda_NFW"] = 11.88, 0.36, 0.75
    p_all = {k: v for k, v in p_un.items() if not (k.startswith("elg0.") or k.startswith("elg1.")) or any(x in k for x in ("mag_alpha", "sn_"))}
    for k in m_all.required_params:
        if k.startswith("gal."):
            p_all[k] = p_un[f"elg0.{k[4:]}"]
    p_sub = {k: v for k, v in p_un.items() if not any(k.endswith(f".{s}") for s in ("log10Mc", "As", "lambda_NFW"))}
    for s in ("log10Mc", "As", "lambda_NFW"):
        p_sub[f"gal.{s}"] = p_un[f"elg0.{s}"]
    p_nm = {k: v for k, v in p_un.items() if not k.endswith(".mag_alpha")}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pr_un, pr_all, pr_sub = m_un.predict(p_un), m_all.predict(p_all), m_sub.predict(p_sub)
        pr_ov, pr_nm = m_un.predict(p_un, include_magnification=False), m_nm.predict(p_nm)
    for key in m_un.default_probes:
        _assert_close(pr_all[key], pr_un[key], rtol=1e-14, label=f"shared_all_{key}")
        _assert_close(pr_sub[key], pr_un[key], rtol=1e-14, label=f"shared_sub_{key}")
        _assert_close(pr_ov[key], pr_nm[key], rtol=1e-14, label=f"mag_ov_{key}")


# 10. AD (jax.jacfwd / jax.grad) vs central FD across HOD, CIB, mag_alpha, hmalpha, lambda_NFW
def test_autodiff_vs_central_fd(base_env, planck_bandpasses_512):
    """jax.jacfwd & jax.grad match central FD; unfixed cib_prof.lambda_NFW bypasses static u_nfw cache."""
    g, st, _, _, _, s0, _ = base_env
    model = HaloModel(
        g, jnp.array([80.0, 400.0, 1200.0], dtype=jnp.float64),
        galaxy_surveys=s0, cib_sed_provider=planck_bandpasses_512, structure=st,
        cib_sfr="M21", cib_sed="Y23", cib_profile="nfw",
        free_params=["elg0.mag_alpha", "hmalpha", "cib_prof.lambda_NFW"],
    )
    names = ("elg0.log10Mc", "elg0.As", "cib.log10Mpeak", "cib.log10L0", "cib.beta_dust", "cib.T0", "elg0.mag_alpha", "hmalpha", "cib_prof.lambda_NFW")
    base_p = {**model.defaults(), "elg0.mag_alpha": 2.1, "hmalpha": 0.85, "cib_prof.lambda_NFW": 1.0}
    th0 = model.to_vector(base_p, names=names)
    pred_fn = jax.jit(lambda th: model.predict_vector(th, param_names=names, base_params=base_p))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        jac_ad = np.asarray(jax.jit(jax.jacfwd(pred_fn))(th0))
        weights = 1.0 / jnp.maximum(jnp.abs(pred_fn(th0)), 1e-30)
        grad_ad = np.asarray(jax.jit(jax.grad(lambda th: jnp.sum(pred_fn(th) * weights)))(th0))
    assert np.all(np.isfinite(jac_ad)), "Non-finite entry in jacfwd(predict_vector)"
    npt.assert_allclose(grad_ad, np.asarray(weights) @ jac_ad, rtol=1e-12, atol=0.0, err_msg="grad vs jacfwd mismatch")

    steps = {"cib.log10Mpeak": 1e-5, "cib.T0": 1e-4, "cib_prof.lambda_NFW": 1e-3}
    for i, name in enumerate(names):
        step = steps.get(name, 1e-5)
        fd_col = (np.asarray(pred_fn(th0.at[i].add(step))) - np.asarray(pred_fn(th0.at[i].add(-step)))) / (2.0 * step)
        scale = np.maximum(np.abs(fd_col), 1e-12 * float(np.max(np.abs(fd_col)) + 1e-30))
        rel = float(np.max(np.abs(jac_ad[:, i] - fd_col) / scale))
        assert rel < 1e-5, f"AD vs FD mismatch for {name}: max rel err = {rel:.3e}"
    assert np.max(np.abs(jac_ad[:, -1])) > 0.0, "cib_prof.lambda_NFW derivative is identically zero!"


# 11. Traced NaN isolation in mag_alpha & physical invariants (positivity, Cauchy-Schwarz)
def test_nan_isolation_and_physical_invariants(base_env, planck_bandpasses_512):
    """Traced NaN in elg0.mag_alpha stays isolated; auto-spectra > 0 and Cauchy-Schwarz holds."""
    g, st, _, _, _, s0, s1 = base_env
    model = HaloModel(
        g, _ELL, galaxy_surveys=(s0, s1), cib_sed_provider=planck_bandpasses_512,
        include_cmb_lensing=True, structure=st, color_correction="planck",
        color_correct_shot_noise=True, free_params=["elg0.mag_alpha"],
    )
    probes = ("gg", "gg_cross", "gI", "II", "gkappa", "kappakappa")
    p = {**model.defaults(), "elg0.sn_gg": 2.0e-7, "elg1.sn_gg": 2.5e-7}
    for i, lbl in enumerate(("353", "545", "857")):
        p[f"cib.sn_II_{lbl}x{lbl}"] = 100.0 * (i + 1)
        p[f"elg0.sn_gI_{lbl}"] = 0.5 * math.sqrt(p["elg0.sn_gg"] * p[f"cib.sn_II_{lbl}x{lbl}"])

    fn_nan = jax.jit(lambda a: model.predict({**p, "elg0.mag_alpha": a}, probes=probes))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        clean, bad = fn_nan(jnp.float64(1.8)), fn_nan(jnp.float64(jnp.nan))
    affected = {("elg0", "elg0"), ("elg0", "elg1"), ("elg0", "cib"), ("elg0", "kappa")}
    for key in affected:
        assert np.all(np.isnan(np.asarray(bad[key].cl_tot))), f"Expected NaN on affected probe {key}"
    for key in set(clean.keys()) - affected:
        got, ref = np.asarray(bad[key].cl_tot), np.asarray(clean[key].cl_tot)
        assert np.all(np.isfinite(got)), f"NaN leaked into unaffected probe {key}"
        npt.assert_allclose(got, ref, rtol=1e-14, atol=0.0, err_msg=f"Value leak on {key}")

    for key in (("elg0", "elg0"), ("elg1", "elg1"), ("kappa", "kappa")):
        assert np.all(np.asarray(clean[key].cl_tot) > 0.0), f"Non-positive auto-spectrum {key}"
    c_ii = np.asarray(clean[("cib", "cib")].cl_tot)
    npt.assert_allclose(c_ii, np.swapaxes(c_ii, 0, 1), rtol=1e-14, atol=0.0, err_msg="C_II not symmetric")
    for b in ("elg0", "elg1"):
        c_gg, c_gI = np.asarray(clean[(b, b)].cl_tot), np.asarray(clean[(b, "cib")].cl_tot)
        for i in range(3):
            assert np.all(c_ii[i, i] > 0.0) and np.all(c_gI[i] ** 2 <= c_gg * c_ii[i, i] * (1.0 + 1e-12)), f"CS violated: {b} x band {i}"
    c_g0, c_g1, c_01 = np.asarray(clean[("elg0", "elg0")].cl_tot), np.asarray(clean[("elg1", "elg1")].cl_tot), np.asarray(clean[("elg0", "elg1")].cl_tot)
    assert np.all(c_01 ** 2 <= c_g0 * c_g1 * (1.0 + 1e-12)), "Cauchy-Schwarz violated for C_{g0 g1}"
