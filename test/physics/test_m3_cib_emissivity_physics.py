"""Physics and numerical verification tests for pure-JAX CIB emissivity (Unit 3).

Independent oracles covering:
1. Legacy NumPy ``CIBModel`` parity for M21+M21 (``< 1e-12``) and M21+Y23+``Zheng05``
   (``< 1e-5``) plus low-mass ``erfc`` tail accuracy vs. legacy ``1 + erf`` cancellation.
2. Exact ``h^2`` scaling on ``use_little_h=True`` across M21, Y23+``Zheng05``,
   Y23+``DESI-ELG``, and Y23+``GHOD`` (``< 1e-14``).
3. Linearity in ``ncen_ir``, ``snu``, and ``1 / kennicutt_k``, exact ``dj_sub``
   invariance across central HOD swaps, dispatch-path equivalence, and analytic oracles.
4. Y23 ``chi^2 (1 + z)`` cancellation identity on ``use_little_h=False``.
5. End-to-end ``jax.grad`` vs. central FD across all SFR + SED + central-HOD parameters
   (Y23+``Zheng05`` & Y23+``DESI-ELG``) and ``CosmologyGrid`` leaves (Phase-2 readiness).
6. Tiny-SFR tail non-underflow (``1e-300``) and jitted VJP sibling isolation.
"""

from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import erfc

from galCIB.cib.cibmodel import CIBModel
from galCIB.cib.sfrmodel import SFRModel
from galCIB.cib.snumodel import SnuModel
from galCIB.galaxy.registry import get_hod_model
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.emissivity import (
    KENNICUTT_K, NCEN_IR_ELG_SPEC, NCEN_IR_GHOD_SPEC, NCEN_IR_ZHENG05_SPEC,
    CIBEmissivity, combine_cib_emissivity, evaluate_cib_emissivity,
)
from galCIB.physics.cib.sed import BandpassSet, Y23_SED_SPEC, theta_y23
from galCIB.physics.cib.sfr import DEFAULT_FSUB, M21_SFR_SPEC, Y23_SFR_SPEC, SFRGrid, evaluate_sfr
from galCIB.physics.galaxy.models import (
    DESI_ELG_HOD, GHOD_HOD, ZHENG05_HOD, ncen_ghod, ncen_mhmq, ncen_zheng05,
)
from galCIB.utils.io import load_my_filters

enable_x64()

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FITS_PATH = _REPO_ROOT / "data" / "minimal" / "cib" / "filtered_snu_planck.fits"
_FILTER_DIR = _REPO_ROOT / "data" / "minimal" / "filters"
_HFI_FREQS = (100.0, 143.0, 217.0, 353.0, 545.0, 857.0)
_LN10 = math.log(10.0)


def _weighted_loss(res: CIBEmissivity, *, m_start: int = 0, z_start: int = 0) -> jax.Array:
    """Deterministic smooth scalar contraction over valid (nu, Mh, z) slices."""
    dj_c, dj_s = res.dj_cen[:, m_start:, z_start:], res.dj_sub[:, m_start:, z_start:]
    w_b = jnp.linspace(0.7, 1.3, dj_c.shape[0], dtype=jnp.float64)[:, None, None]
    w_m = jnp.linspace(0.6, 1.4, dj_c.shape[1], dtype=jnp.float64)[None, :, None]
    w_z = jnp.linspace(1.2, 0.8, dj_c.shape[2], dtype=jnp.float64)[None, None, :]
    return jnp.sum(w_b * w_m * w_z * (jnp.log1p(dj_c) + 2.5 * jnp.log1p(dj_s)))


# Module-level jitted callables (compiled once, reused across tests)
_eval_leg_m21 = jax.jit(
    lambda g, t, p: evaluate_cib_emissivity(g, t, sfr_params=p, Nm_sub=98, use_cb=False, use_exact_Ez=False)
)
_eval_leg_y23 = jax.jit(
    lambda g, b, ps, pe, pn: evaluate_cib_emissivity(
        g, b, sfr_params=ps, sed_params=pe, ncen_ir="Zheng05", ncen_ir_params=pn,
        Nm_sub=98, use_cb=False, use_exact_Ez=False,
    )
)
_eval_m21 = jax.jit(lambda g, t, p: evaluate_cib_emissivity(g, t, sfr_params=p))
_eval_m21_z05 = jax.jit(
    lambda g, t, ps, pn: evaluate_cib_emissivity(g, t, sfr_params=ps, ncen_ir="Zheng05", ncen_ir_params=pn)
)
_eval_y23 = {
    n: jax.jit(
        lambda g, b, ps, pe, pn, _n=n: evaluate_cib_emissivity(
            g, b, sfr_params=ps, sed_params=pe, ncen_ir=_n, ncen_ir_params=pn
        )
    )
    for n in ("Zheng05", "DESI-ELG", "GHOD")
}
_combine_jit = jax.jit(combine_cib_emissivity, static_argnames=("kennicutt_k", "nu_eff_ghz"))
_combine_chi_jit = jax.jit(
    lambda chi, g, sfr, snu, nc: combine_cib_emissivity(g.with_overrides(chi=chi), sfr, snu, ncen_ir=nc)
)
_y23_param_vg = {
    n: jax.jit(jax.value_and_grad(lambda ps, pe, pn, g, b, _n=n: _weighted_loss(_eval_y23[_n](g, b, ps, pe, pn)), (0, 1, 2)))
    for n in ("Zheng05", "DESI-ELG")
}
_y23_grid_vg = jax.jit(jax.value_and_grad(lambda g, b, ps, pe, pn: _weighted_loss(_eval_y23["Zheng05"](g, b, ps, pe, pn)), 0))
_m21_grid_vg = jax.jit(jax.value_and_grad(lambda g, t, ps: _weighted_loss(_eval_m21(g, t, ps)), 0))
_vjp_m21_oob = jax.jit(jax.grad(lambda ps, pn, g, t: _weighted_loss(_eval_m21_z05(g, t, ps, pn), z_start=1), (0, 1, 2)))
_vjp_ncen_bad = jax.jit(
    jax.grad(lambda sfr, snu, nc, g: _weighted_loss(combine_cib_emissivity(g, sfr, snu, ncen_ir=nc), m_start=1), (0, 1, 2, 3))
)
_vjp_chi_bad = jax.jit(
    jax.grad(lambda chi, g, sfr, snu, nc: _weighted_loss(combine_cib_emissivity(g.with_overrides(chi=chi), sfr, snu, ncen_ir=nc), z_start=1), (0, 2, 3, 4))
)
_tiny_sfr_grad = jax.jit(
    jax.grad(lambda sc, ss, snu, g: jnp.sum(combine_cib_emissivity(g, SFRGrid(sc, ss), snu).dj_cen), 0)
)


# 1. Legacy NumPy CIBModel parity (M21+M21 and M21+Y23+Zheng05 + low-mass tail)
def test_legacy_parity_m21_sfr_m21_sed(camb_cosmo_mnu, camb_grid_mnu, m21_planck_sed_all):
    """M21 SFR + M21 SED (ncen_ir=None) matches legacy CIBModel to < 1e-12."""
    hod_ir = get_hod_model("Zheng05", camb_cosmo_mnu)
    cib_leg = CIBModel(
        hod_IR=hod_ir,
        sfr_model=SFRModel("M21", hod_ir, fsub=DEFAULT_FSUB),
        snu_model=SnuModel("M21", camb_cosmo_mnu, survey=None, nu_prime=list(_HFI_FREQS), m21_fdata=str(_FITS_PATH)),
        Nm_sub=98,
    )
    params = M21_SFR_SPEC.defaults()
    cib_leg.update(tuple(params[k] for k in ("eta_max", "log10Mpeak", "sigmaM0", "tau", "zc")), None, (1.0, 0.4))
    assert np.all(cib_leg._Ncen_IR == 1.0)

    res = _eval_leg_m21(camb_grid_mnu, m21_planck_sed_all, params)
    for jax_arr, leg_arr in ((np.asarray(res.dj_cen), cib_leg.get_djc()), (np.asarray(res.dj_sub), cib_leg.get_djsub())):
        sig = leg_arr > 1e-25 * np.max(leg_arr)
        assert np.any(sig)
        np.testing.assert_allclose(jax_arr[sig], leg_arr[sig], rtol=1e-12, atol=0.0)


def test_legacy_parity_y23_sed_zheng05_and_low_mass_tail(camb_cosmo_mnu, camb_grid_mnu, planck_bandpasses_all):
    """M21 SFR + Y23 SED + Zheng05 matches legacy (< 1e-5) and fixes low-mass 1+erf cancellation."""
    nu_3 = [353, 545, 857]
    survey_stub = SimpleNamespace(nu_obs=nu_3, filters=load_my_filters(str(_FILTER_DIR) + "/", nu_obs=nu_3))
    hod_ir = get_hod_model("Zheng05", camb_cosmo_mnu)
    cib_leg = CIBModel(
        hod_IR=hod_ir,
        sfr_model=SFRModel("M21", hod_ir, fsub=DEFAULT_FSUB),
        snu_model=SnuModel("Y23", camb_cosmo_mnu, survey=survey_stub),
        Nm_sub=98,
    )
    # Exact test_end_to_end.py fiducial parameters
    sfr_p = {"eta_max": 1.0, "log10Mpeak": 11.78, "sigmaM0": 2.47, "tau": 0.45, "zc": 1.93, "mup_Mpeak": 0.0}
    sed_p = {"log10L0": math.log10(5e-14), "beta_dust": 1.98, "T0": 21.13, "alpha_dust": 0.21, "gamma_dust": 1.7}
    ncen_p = {"log10Mmin": 11.47, "sigma_lnM": 0.4, "mup_Mmin": 0.0}
    cib_leg.update(
        (1.0, 11.78, 2.47, 0.45, 1.93), (5e-14, 1.98, 21.13, 0.21, 1.7), (11.47, 0.4),
    )

    bp_3 = BandpassSet(
        planck_bandpasses_all.nu_obs_hz[3:], planck_bandpasses_all.weights[3:], planck_bandpasses_all.nu_eff_ghz[3:]
    )
    res = _eval_leg_y23(camb_grid_mnu, bp_3, sfr_p, sed_p, ncen_p)
    djc_jax, djs_jax = np.asarray(res.dj_cen), np.asarray(res.dj_sub)
    djc_leg, djs_leg = cib_leg.get_djc(), cib_leg.get_djsub()

    sig_c, sig_s = djc_leg > 1e-10 * np.max(djc_leg), djs_leg > 1e-25 * np.max(djs_leg)
    assert np.any(sig_c) and np.any(sig_s)
    np.testing.assert_allclose(djc_jax[sig_c], djc_leg[sig_c], rtol=1e-5, atol=0.0)
    np.testing.assert_allclose(djs_jax[sig_s], djs_leg[sig_s], rtol=1e-5, atol=0.0)

    # Low-mass tail: legacy 0.5*(1+erf(x)) cancels to 0.0 for x < -6, while JAX 0.5*erfc(-x) stays exact
    x_tail = _LN10 * (np.asarray(camb_grid_mnu.log10Mh) - ncen_p["log10Mmin"]) / ncen_p["sigma_lnM"]
    tail = (x_tail < -6.0) & (x_tail > -12.0)  # erfc(-x) in ~[1e-64, 1e-17], normal float64
    assert np.any(tail) and np.all(djc_leg[:, tail, :] == 0.0) and np.all(djc_jax[:, tail, :] > 0.0)
    ncen_oracle = np.broadcast_to(0.5 * erfc(-x_tail[tail])[:, None], (int(np.sum(tail)), camb_grid_mnu.Nz))
    np.testing.assert_allclose(np.asarray(res.ncen_ir)[tail, :], ncen_oracle, rtol=1e-13, atol=0.0)


# 2. Exact physical scaling, linearity, invariance, dispatch & Y23 cancellation
def test_exact_h2_scaling_downstream_invariance_and_planck_sanity(
    camb_grid_mnu, camb_grid_mnu_h, m21_planck_sed_all, planck_bandpasses_512
):
    """dj ~ h^2, jbar ~ h^-1, I_nu ~ h^0 (<1e-14) incl. sfr_model='Y23', plus Planck I_nu sanity."""
    h, lh = float(camb_grid_mnu.h), math.log10(float(camb_grid_mnu.h))
    sfr_p, sed_p = M21_SFR_SPEC.defaults(), Y23_SED_SPEC.defaults()
    sfr_p_h = {**sfr_p, "log10Mpeak": sfr_p["log10Mpeak"] + lh}

    em_m21_p = _eval_m21(camb_grid_mnu, m21_planck_sed_all, sfr_p)
    em_m21_h = _eval_m21(camb_grid_mnu_h, m21_planck_sed_all, sfr_p_h)
    pairs = [(em_m21_p, em_m21_h)]
    for name, spec, mkey in (
        ("Zheng05", NCEN_IR_ZHENG05_SPEC, "log10Mmin"),
        ("DESI-ELG", NCEN_IR_ELG_SPEC, "log10Mc"),
        ("GHOD", NCEN_IR_GHOD_SPEC, "log10Mc"),
    ):
        nc_p = spec.defaults()
        pairs.append((
            _eval_y23[name](camb_grid_mnu, planck_bandpasses_512, sfr_p, sed_p, nc_p),
            _eval_y23[name](camb_grid_mnu_h, planck_bandpasses_512, sfr_p_h, sed_p, {**nc_p, mkey: nc_p[mkey] + lh}),
        ))
    # Also exercise sfr_model="Y23" + sed_model="Y23" + Zheng05
    y23_sfr_p = Y23_SFR_SPEC.defaults()
    nc_z = NCEN_IR_ZHENG05_SPEC.defaults()
    pairs.append((
        evaluate_cib_emissivity(camb_grid_mnu, planck_bandpasses_512, sfr_model="Y23", sed_model="Y23", sfr_params=y23_sfr_p, sed_params=sed_p, ncen_ir="Zheng05", ncen_ir_params=nc_z),
        evaluate_cib_emissivity(camb_grid_mnu_h, planck_bandpasses_512, sfr_model="Y23", sed_model="Y23", sfr_params={**y23_sfr_p, "log10Mpeak": y23_sfr_p["log10Mpeak"] + lh}, sed_params=sed_p, ncen_ir="Zheng05", ncen_ir_params={**nc_z, "log10Mmin": nc_z["log10Mmin"] + lh}),
    ))

    for r_phys, r_h in pairs:
        for field in ("dj_cen", "dj_sub"):
            a_p, a_h = np.asarray(getattr(r_phys, field)), np.asarray(getattr(r_h, field))
            pos = a_p > 1e-30 * np.max(a_p)
            assert np.any(pos)
            np.testing.assert_allclose(a_h[pos] / (h * h * a_p[pos]), 1.0, rtol=1e-14, atol=0.0)
        for inv_field in ("snu", "sfr_cen", "sfr_sub", "ncen_ir"):
            a_p, a_h = np.asarray(getattr(r_phys, inv_field)), np.asarray(getattr(r_h, inv_field))
            pos = a_p > 1e-30 * np.max(a_p)
            np.testing.assert_allclose(a_h[pos], a_p[pos], rtol=1e-14, atol=0.0)
        # Downstream dimensional chain: jbar ~ h^-1 and I_nu = int jbar/(1+z) (dchi/dz) dz ~ h^0
        jb_p = jnp.einsum("m,mz,bmz->bz", camb_grid_mnu.w_log10Mh, camb_grid_mnu.hmf_grid, r_phys.dj_tot)
        jb_h = jnp.einsum("m,mz,bmz->bz", camb_grid_mnu_h.w_log10Mh, camb_grid_mnu_h.hmf_grid, r_h.dj_tot)
        np.testing.assert_allclose(np.asarray(jb_h) * h, np.asarray(jb_p), rtol=1e-14, atol=0.0)
        inu_p = jnp.einsum("z,z,bz->b", camb_grid_mnu.w_z, camb_grid_mnu.dchi_dz / (1.0 + camb_grid_mnu.z), jb_p)
        inu_h = jnp.einsum("z,z,bz->b", camb_grid_mnu_h.w_z, camb_grid_mnu_h.dchi_dz / (1.0 + camb_grid_mnu_h.z), jb_h)
        np.testing.assert_allclose(np.asarray(inu_h), np.asarray(inu_p), rtol=1e-14, atol=0.0)

    # Astrophysical Planck HFI mean CIB intensity sanity (MJy/sr; z in [0.05, 4.0], 6 bands)
    jb_m21 = jnp.einsum("m,mz,bmz->bz", camb_grid_mnu.w_log10Mh, camb_grid_mnu.hmf_grid, em_m21_p.dj_tot)
    inu_mjy = np.asarray(jnp.einsum("z,z,bz->b", camb_grid_mnu.w_z, camb_grid_mnu.dchi_dz / (1.0 + camb_grid_mnu.z), jb_m21)) * 1e-6
    assert np.all(np.diff(inu_mjy) > 0.0), f"Planck HFI intensities not monotonic: {inu_mjy}"
    assert 0.05 < inu_mjy[3] < 0.25 and 0.15 < inu_mjy[4] < 0.60 and 0.35 < inu_mjy[5] < 1.20


def test_linearity_invariance_and_dispatch_consistency(synthetic_grid, planck_bandpasses_512):
    """Verify scaling linearity, exact dj_sub invariance, dispatch parity, and analytic ncen oracles."""
    sfr_p, sed_p = {**M21_SFR_SPEC.defaults(), "eta_max": 1.0}, Y23_SED_SPEC.defaults()
    r_none = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p)
    r_zero = evaluate_cib_emissivity(
        synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p,
        ncen_ir=jnp.zeros((synthetic_grid.NMh, synthetic_grid.Nz)),
    )
    assert np.all(np.asarray(r_zero.dj_cen) == 0.0)
    assert np.array_equal(np.asarray(r_zero.dj_sub), np.asarray(r_none.dj_sub))
    np.testing.assert_allclose(np.asarray(r_none.dj_tot), np.asarray(r_none.dj_cen + r_none.dj_sub), rtol=1e-15, atol=0.0)

    c_nc, c_l0, c_k = 0.37, 3.5, 2.5
    r_nc = evaluate_cib_emissivity(
        synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p, ncen_ir=jnp.full((synthetic_grid.NMh,), c_nc)
    )
    np.testing.assert_allclose(np.asarray(r_nc.dj_cen), c_nc * np.asarray(r_none.dj_cen), rtol=1e-14, atol=0.0)
    assert np.array_equal(np.asarray(r_nc.dj_sub), np.asarray(r_none.dj_sub))

    r_l0 = evaluate_cib_emissivity(
        synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params={**sed_p, "log10L0": sed_p["log10L0"] + math.log10(c_l0)}
    )
    r_k = evaluate_cib_emissivity(
        synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p, kennicutt_k=c_k * KENNICUTT_K
    )
    for field in ("dj_cen", "dj_sub"):
        base = np.asarray(getattr(r_none, field))
        np.testing.assert_allclose(np.asarray(getattr(r_l0, field)), c_l0 * base, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(np.asarray(getattr(r_k, field)), base / c_k, rtol=1e-14, atol=0.0)

    log10Mh, z = np.asarray(synthetic_grid.log10Mh), np.asarray(synthetic_grid.z)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r".*(dlog10Mh|exceeds 1\.0).*")
        for name, raw_fn, hod_obj in (("DESI-ELG", ncen_mhmq, DESI_ELG_HOD), ("GHOD", ncen_ghod, GHOD_HOD), ("Zheng05", ncen_zheng05, ZHENG05_HOD)):
            r_str = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p, ncen_ir=name)
            assert np.array_equal(np.asarray(r_str.dj_sub), np.asarray(r_none.dj_sub))
            if name in ("Zheng05", "DESI-ELG"):
                assert float(jnp.max(r_str.ncen_ir)) <= 1.0 + 1e-15
            for alt in (raw_fn, hod_obj, hod_obj.evaluate(synthetic_grid)):
                r_alt = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p, ncen_ir=alt)
                np.testing.assert_allclose(np.asarray(r_alt.dj_cen), np.asarray(r_str.dj_cen), rtol=1e-14, atol=0.0)
                assert np.array_equal(np.asarray(r_alt.dj_sub), np.asarray(r_none.dj_sub))

            if name == "Zheng05":
                p = {**NCEN_IR_ZHENG05_SPEC.defaults(), "mup_Mmin": 0.8}
                r_mup = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p, ncen_ir="Zheng05", ncen_ir_params=p)
                lm_z = p["log10Mmin"] + p["mup_Mmin"] * (z / (1.0 + z))
                oracle = 0.5 * erfc(-_LN10 * (log10Mh[:, None] - lm_z[None, :]) / p["sigma_lnM"])
                np.testing.assert_allclose(np.asarray(r_mup.ncen_ir), oracle, rtol=1e-12, atol=1e-300)
                continue
            elif name == "GHOD":
                p = NCEN_IR_GHOD_SPEC.defaults()
                u = (log10Mh - p["log10Mc"]) / p["sigmaM"]
                oracle = np.broadcast_to((p["Ac"] / (math.sqrt(2.0 * math.pi) * p["sigmaM"]) * np.exp(-0.5 * u * u))[:, None], (synthetic_grid.NMh, synthetic_grid.Nz))
            else:
                p = NCEN_IR_ELG_SPEC.defaults()
                u = (log10Mh - p["log10Mc"]) / p["sigmaM"]
                ghod = p["Ac"] / (math.sqrt(2.0 * math.pi) * p["sigmaM"]) * np.exp(-0.5 * u * u)
                oracle = np.broadcast_to((ghod * erfc(-p["gamma"] * u / math.sqrt(2.0)))[:, None], (synthetic_grid.NMh, synthetic_grid.Nz))
            # rtol=1e-12 accommodates ~x^2*eps_mach (~1e-13) between SciPy and JAX erfc at 1e-176 deep tails
            np.testing.assert_allclose(np.asarray(r_str.ncen_ir), oracle, rtol=1e-12, atol=1e-300)


def test_y23_chi2_one_plus_z_cancellation(synthetic_grid, synthetic_grid_h, planck_bandpasses_512):
    """Y23 chi^2(1+z) cancels identically on both use_little_h=False and use_little_h=True."""
    sfr_p, sed_p, nc_p = M21_SFR_SPEC.defaults(), Y23_SED_SPEC.defaults(), NCEN_IR_ZHENG05_SPEC.defaults()
    lh = math.log10(float(synthetic_grid.h))
    for grid_c, sp_c, np_c in (
        (synthetic_grid, sfr_p, nc_p),
        (synthetic_grid_h, {**sfr_p, "log10Mpeak": sfr_p["log10Mpeak"] + lh}, {**nc_p, "log10Mmin": nc_p["log10Mmin"] + lh}),
    ):
        r_base = _eval_y23["Zheng05"](grid_c, planck_bandpasses_512, sp_c, sed_p, np_c)
        for factor in (jnp.asarray(3.7), jnp.linspace(0.4, 5.1, grid_c.Nz, dtype=jnp.float64)):
            r_sc = _eval_y23["Zheng05"](grid_c.with_overrides(chi=grid_c.chi * factor), planck_bandpasses_512, sp_c, sed_p, np_c)
            np.testing.assert_allclose(np.asarray(r_sc.dj_cen), np.asarray(r_base.dj_cen), rtol=1e-14, atol=0.0)
            np.testing.assert_allclose(np.asarray(r_sc.dj_sub), np.asarray(r_base.dj_sub), rtol=1e-14, atol=0.0)
            f_sq = np.atleast_1d(np.asarray(factor))[None, :] ** 2
            np.testing.assert_allclose(np.asarray(r_sc.snu), np.asarray(r_base.snu) / f_sq, rtol=1e-14, atol=0.0)

    # Independent direct oracle without chi^2(1+z): dj_cen = L0 * Theta_filt * ncen_ir * SFR_cen / K_C
    r_base = _eval_y23["Zheng05"](synthetic_grid, planck_bandpasses_512, sfr_p, sed_p, nc_p)
    nu_rest = planck_bandpasses_512.nu_obs_hz[:, :, None] * (1.0 + synthetic_grid.z[None, None, :])
    th = theta_y23(nu_rest, synthetic_grid.z[None, None, :], sed_p["beta_dust"], sed_p["T0"], sed_p["alpha_dust"], sed_p["gamma_dust"])
    theta_filt = jnp.sum(planck_bandpasses_512.weights[:, :, None] * th, axis=1)
    sfr_raw = evaluate_sfr(synthetic_grid, sfr_p, model="M21")
    dj_oracle = ((10.0 ** sed_p["log10L0"]) / KENNICUTT_K) * theta_filt[:, None, :] * (r_base.ncen_ir * sfr_raw.sfr_cen)[None, :, :]
    # rtol=1e-11 accommodates cross-CPU XLA JIT-vs-eager FMA fusion on 1e-220 deep Gaussian tails
    np.testing.assert_allclose(np.asarray(r_base.dj_cen), np.asarray(dj_oracle), rtol=1e-11, atol=0.0)


# 3. End-to-end AD vs. central finite differences & numerical edge cases
def test_ad_vs_finite_differences_params_and_grid(synthetic_grid, planck_bandpasses_512, m21_planck_sed_all):
    """jax.grad matches central FD (< 1e-6) for all SFR+SED+HOD params and CosmologyGrid leaves."""
    sfr_p = {**M21_SFR_SPEC.defaults(), "mup_Mpeak": 0.15}
    sed_p = Y23_SED_SPEC.defaults()
    for name, nc_p in (("Zheng05", {**NCEN_IR_ZHENG05_SPEC.defaults(), "mup_Mmin": 0.12}), ("DESI-ELG", NCEN_IR_ELG_SPEC.defaults())):
        val, (g_sfr, g_sed, g_nc) = _y23_param_vg[name](sfr_p, sed_p, nc_p, synthetic_grid, planck_bandpasses_512)
        assert math.isfinite(float(val)) and float(val) > 0.0
        for grp, (pdict, gdict) in enumerate(((sfr_p, g_sfr), (sed_p, g_sed), (nc_p, g_nc))):
            for k, v0 in pdict.items():
                ad = float(gdict[k])
                assert math.isfinite(ad), f"Non-finite AD for {name}.{k}"
                eps = 1e-5
                args_p, args_m = [sfr_p, sed_p, nc_p], [sfr_p, sed_p, nc_p]
                args_p[grp], args_m[grp] = {**pdict, k: float(v0) + eps}, {**pdict, k: float(v0) - eps}
                fp = float(_weighted_loss(_eval_y23[name](synthetic_grid, planck_bandpasses_512, *args_p)))
                fm = float(_weighted_loss(_eval_y23[name](synthetic_grid, planck_bandpasses_512, *args_m)))
                np.testing.assert_allclose(ad, (fp - fm) / (2.0 * eps), rtol=1e-7, atol=1e-10, err_msg=f"{name}.{k}")

    # Phase-2 readiness: jax.grad w.r.t. CosmologyGrid pytree leaves (Y23 and M21)
    nc_z05 = {**NCEN_IR_ZHENG05_SPEC.defaults(), "mup_Mmin": 0.12}
    _, g_y23 = _y23_grid_vg(synthetic_grid, planck_bandpasses_512, sfr_p, sed_p, nc_z05)
    _, g_m21 = _m21_grid_vg(synthetic_grid, m21_planck_sed_all, sfr_p)
    for g_grid in (g_y23, g_m21):
        assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(g_grid))
    np.testing.assert_allclose(np.asarray(g_y23.chi), 0.0, rtol=0.0, atol=1e-13)

    rng = np.random.default_rng(42)
    for field in ("Mh", "z", "chi", "Hz", "Ob_z", "Ocb_z"):
        base = np.asarray(getattr(synthetic_grid, field), dtype=np.float64)
        direction, eps = rng.uniform(0.5, 1.5, size=base.shape) * base, 1e-5
        g_p = synthetic_grid.with_overrides(**{field: base + eps * direction})
        g_m = synthetic_grid.with_overrides(**{field: base - eps * direction})
        tangents = [(np.asarray(lp) - np.asarray(lm)) / (2.0 * eps) for lp, lm in zip(jax.tree_util.tree_leaves(g_p), jax.tree_util.tree_leaves(g_m), strict=True)]
        for val_fn, g_grid in (
            (lambda g: _weighted_loss(_eval_y23["Zheng05"](g, planck_bandpasses_512, sfr_p, sed_p, nc_z05)), g_y23),
            (lambda g: _weighted_loss(_eval_m21(g, m21_planck_sed_all, sfr_p)), g_m21),
        ):
            fd_dir = (float(val_fn(g_p)) - float(val_fn(g_m))) / (2.0 * eps)
            ad_dir = sum(float(np.sum(np.asarray(gl) * dt)) for gl, dt in zip(jax.tree_util.tree_leaves(g_grid), tangents, strict=True))
            np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-6, atol=1e-10, err_msg=f"grid.{field}")


def test_tiny_sfr_tail_and_extreme_scales_exact_ad(synthetic_grid):
    """Factored contraction + log fallback preserve tiny-SFR VJP and extreme scales (no 0*inf=NaN)."""
    n_mh, n_z = synthetic_grid.NMh, synthetic_grid.Nz
    # chi(z) = sqrt(1e8 / (1 + z)) gives chi^2 * (1 + z) / K_C == 1e18 while keeping z monotonic
    g_geom = synthetic_grid.with_overrides(chi=jnp.sqrt(1e8 / (1.0 + synthetic_grid.z)))
    tiny = 1e-300
    sfr_tiny = SFRGrid(jnp.full((n_mh, n_z), tiny, dtype=jnp.float64), jnp.full((n_mh, n_z), tiny, dtype=jnp.float64))
    snu_small = jnp.full((1, n_z), 1e-18, dtype=jnp.float64)
    res = _combine_jit(g_geom, sfr_tiny, snu_small)
    for arr in (np.asarray(res.dj_cen), np.asarray(res.dj_sub)):
        assert np.all(np.isfinite(arr) & (arr > 0.0))
        np.testing.assert_allclose(arr, tiny, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(_tiny_sfr_grad(sfr_tiny.sfr_cen, sfr_tiny.sfr_sub, snu_small, g_geom)), 1.0, rtol=1e-14, atol=0.0)

    # Reverse-mode d/dchi and d/dz must also stay non-zero and exact in the 1e-300 tail
    g_chi_z = jax.jit(jax.grad(lambda cv, zv: jnp.sum(combine_cib_emissivity(replace(g_geom, chi=cv, z=zv), sfr_tiny, snu_small).dj_cen), (0, 1)))(g_geom.chi, g_geom.z)
    np.testing.assert_allclose(np.asarray(g_chi_z[0]), n_mh * 2.0 * tiny / np.asarray(g_geom.chi), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(g_chi_z[1]), n_mh * tiny / (1.0 + np.asarray(g_geom.z)), rtol=1e-13, atol=0.0)

    # Extreme scales (overflow/underflow cancellation & 0 * inf = 0.0)
    for chi_v, z_v, k_v, snu_v, nc_v, sfr_v, exp_v in (
        (1e150, 1.5, 1e-10, 1e-14, 0.7, 10.0, 1.75e297),
        (1e160, 1.0, 1e-10, 0.0, 1.0, 1.0, 0.0),
        (1e-155, 1.0, 1e-10, 1e100, 1.0, 1e200, 2.0),
    ):
        g_e = replace(synthetic_grid, chi=jnp.full((n_z,), chi_v), z=jnp.full((n_z,), z_v))
        em_e = combine_cib_emissivity(g_e, SFRGrid(jnp.full((n_mh, n_z), sfr_v), jnp.full((n_mh, n_z), sfr_v)), jnp.full((1, n_z), snu_v), ncen_ir=jnp.full((n_mh, n_z), nc_v), kennicutt_k=k_v)
        val = float(em_e.dj_cen[0, 0, 0])
        assert (val == 0.0) if exp_v == 0.0 else math.isclose(val, exp_v, rel_tol=1e-13)


def test_jitted_vjp_isolation_oob_m21_and_invalid_siblings(synthetic_grid, m21_planck_sed_all, planck_bandpasses_512):
    """Jitted OOB M21 z and invalid ncen_ir/chi siblings produce NaN on bad entries with zero VJP leak."""
    sfr_p, nc_p = M21_SFR_SPEC.defaults(), NCEN_IR_ZHENG05_SPEC.defaults()

    # (a) OOB M21 redshift z[0] = 0.005 (< 0.012)
    g_oob = synthetic_grid.with_overrides(z=synthetic_grid.z.at[0].set(0.005))
    res_oob = _eval_m21_z05(g_oob, m21_planck_sed_all, sfr_p, nc_p)
    assert np.all(np.isnan(np.asarray(res_oob.dj_cen)[:, :, 0])) and np.all(np.isfinite(np.asarray(res_oob.dj_cen)[:, :, 1:]))
    assert np.all(np.isnan(np.asarray(res_oob.dj_sub)[:, :, 0])) and np.all(np.isfinite(np.asarray(res_oob.dj_sub)[:, :, 1:]))

    g_oob_sfr, g_oob_nc, g_oob_grid = _vjp_m21_oob(sfr_p, nc_p, g_oob, m21_planck_sed_all)
    g_cln_sfr, g_cln_nc, g_cln_grid = _vjp_m21_oob(sfr_p, nc_p, synthetic_grid, m21_planck_sed_all)
    for d_bad, d_ok in ((g_oob_sfr, g_cln_sfr), (g_oob_nc, g_cln_nc)):
        for k in d_ok:
            np.testing.assert_allclose(float(d_bad[k]), float(d_ok[k]), rtol=1e-14, atol=0.0)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(g_oob_grid))
    np.testing.assert_allclose(np.asarray(g_oob_grid.z)[1:], np.asarray(g_cln_grid.z)[1:], rtol=1e-14, atol=0.0)
    assert float(g_oob_grid.z[0]) == 0.0 and float(g_oob_grid.chi[0]) == 0.0

    # (b) Invalid ncen_ir (-0.5, NaN) and invalid chi (-10.0) inside jitted combine_cib_emissivity
    sfr_clean = evaluate_sfr(synthetic_grid, sfr_p, model="M21")
    snu_clean = m21_planck_sed_all.evaluate(synthetic_grid.z)
    ncen_clean = jnp.full((synthetic_grid.NMh, synthetic_grid.Nz), 0.7, dtype=jnp.float64)

    for bad_val in (-0.5, jnp.nan):
        ncen_bad = ncen_clean.at[0, 0].set(bad_val)
        r_bad = _combine_jit(synthetic_grid, sfr_clean, snu_clean, ncen_ir=ncen_bad)
        assert np.all(np.isnan(np.asarray(r_bad.dj_cen)[:, 0, 0]))
        assert np.all(np.isfinite(np.asarray(r_bad.dj_cen)[:, 1:, :])) and np.all(np.isfinite(np.asarray(r_bad.dj_sub)))
        for gb, go in zip(
            jax.tree_util.tree_leaves(_vjp_ncen_bad(sfr_clean, snu_clean, ncen_bad, synthetic_grid)),
            jax.tree_util.tree_leaves(_vjp_ncen_bad(sfr_clean, snu_clean, ncen_clean, synthetic_grid)),
            strict=True,
        ):
            assert np.all(np.isfinite(np.asarray(gb)))
            np.testing.assert_allclose(np.asarray(gb), np.asarray(go), rtol=1e-14, atol=0.0)

    chi_bad = synthetic_grid.chi.at[0].set(-10.0)
    r_bchi = _combine_chi_jit(chi_bad, synthetic_grid, sfr_clean, snu_clean, ncen_clean)
    assert np.all(np.isnan(np.asarray(r_bchi.dj_cen)[:, :, 0])) and np.all(np.isnan(np.asarray(r_bchi.dj_sub)[:, :, 0]))
    assert np.all(np.isfinite(np.asarray(r_bchi.dj_cen)[:, :, 1:])) and np.all(np.isfinite(np.asarray(r_bchi.dj_sub)[:, :, 1:]))
    for gb, go in zip(
        jax.tree_util.tree_leaves(_vjp_chi_bad(chi_bad, synthetic_grid, sfr_clean, snu_clean, ncen_clean)),
        jax.tree_util.tree_leaves(_vjp_chi_bad(synthetic_grid.chi, synthetic_grid, sfr_clean, snu_clean, ncen_clean)),
        strict=True,
    ):
        assert np.all(np.isfinite(np.asarray(gb)))
        np.testing.assert_allclose(np.asarray(gb), np.asarray(go), rtol=1e-14, atol=0.0)

    # (c) End-to-end jitted Y23+Zheng05 VJP isolation when chi[0]=0.0 or z[0]=-1.0
    sed_p = Y23_SED_SPEC.defaults()
    vjp_y23_bad = jax.jit(
        jax.grad(
            lambda cv, zv, sp, dp, np_: jnp.sum(_eval_y23["Zheng05"](replace(synthetic_grid, chi=cv, z=zv), planck_bandpasses_512, sp, dp, np_).dj_tot[:, :, 1:]),
            (0, 1, 2, 3, 4),
        )
    )
    for cv, zv in (
        (synthetic_grid.chi.at[0].set(0.0), synthetic_grid.z),
        (synthetic_grid.chi, synthetic_grid.z.at[0].set(-1.0)),
    ):
        grads_y = vjp_y23_bad(cv, zv, sfr_p, sed_p, nc_p)
        assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(grads_y))
