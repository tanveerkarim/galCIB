"""Physics and numerical verification tests for pure-JAX CIB observables (Unit 4).

Independent oracles covering:
1. Analytic closed-form quadrature exactness & ``cib_summary`` identity.
2. Legacy NumPy ``CIBModel`` + ``scipy.integrate.simpson`` + NumPy Tinker+2010 parity.
3. Physical benchmarks, bounds, mass-independent vs. tilted SEDs, and ``ncen_ir`` suppression.
4. Exact little-``h`` scaling & invariance (``< 1e-12``).
5. End-to-end ``jax.grad`` vs. central FD (all observables & params), ``CosmologyGrid``
   leaf grads (Phase-2 readiness), and ``jax.hessian`` finiteness/symmetry.
6. Jitted boundary & VJP sibling isolation (zero band, OOB M21 ``z > 10.22``, NaN/inf cells,
   extreme overflow/subnormal scaling, and corrupted quadrature weights).
"""

from dataclasses import replace
import math
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson

from galCIB.cib.cibmodel import CIBModel
from galCIB.cib.sfrmodel import SFRModel
from galCIB.cib.snumodel import SnuModel
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.galaxy.registry import get_hod_model
from galCIB.halo.profiles import nfw_profile
from galCIB.halo.structure import HaloStructure, compute_halo_structure
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.emissivity import NCEN_IR_ZHENG05_SPEC, CIBEmissivity, evaluate_cib_emissivity
from galCIB.physics.cib.observables import (
    _safe_summary_ratio, cib_satellite_fraction, cib_summary, effective_cib_bias,
    mean_cib_halo_mass, mean_cib_intensity, mean_emissivity, sfrd,
)
from galCIB.physics.cib.sed import Y23_SED_SPEC
from galCIB.physics.cib.sfr import DEFAULT_FSUB, M21_SFR_SPEC, evaluate_sfr

enable_x64()

_FITS_PATH = Path(__file__).resolve().parents[2] / "data" / "minimal" / "cib" / "filtered_snu_planck.fits"
_HFI_FREQS = (100.0, 143.0, 217.0, 353.0, 545.0, 857.0)
_C_KM_S = 299792.458


def _make_analytic_grid(n_mh: int = 17, n_z: int = 11, c0: float = 2000.0) -> CosmologyGrid:
    """Synthetic grid with exact dchi/dz / (1 + z) == c0 on uniform log10Mh, z."""
    z, k, Mh = np.linspace(0.0, 2.0, n_z), np.logspace(-2, 1, 7), np.logspace(10.0, 12.0, n_mh)
    Hz, H0 = _C_KM_S / (c0 * (1.0 + z)), 70.0
    Ez, rho_c0, ones_kz = Hz / H0, 2.77536627e11 * (H0 / 100.0) ** 2, np.ones((len(k), n_z))
    return CosmologyGrid.from_arrays(
        z=z, k=k, Mh=Mh, chi=100.0 + c0 * (z + 0.5 * z * z), Hz=Hz, H0=H0, Om0=0.3, Ode0=0.7,
        Ob_z=np.full(n_z, 0.05), Om_z=np.full(n_z, 0.3), Ocb0=0.3, Ocb_z=np.full(n_z, 0.3),
        mnu=0.0, rho_crit=rho_c0 * Ez * Ez, mean_density0=0.3 * rho_c0, mean_cb_density0=0.3 * rho_c0,
        pk_grid=ones_kz, pk_cb_grid=ones_kz, dlnpk_dlnk=np.zeros_like(ones_kz),
        hmf_grid=np.broadcast_to((1.0 + 0.5 * z)[None, :], (n_mh, n_z)).copy(), use_little_h=False,
    )


def _em_stub(g: CosmologyGrid, dc: jax.Array, ds: jax.Array, sc: jax.Array, ss: jax.Array) -> CIBEmissivity:
    n_nu, n_mh, n_z = dc.shape
    return CIBEmissivity(
        dj_cen=dc, dj_sub=ds, snu=jnp.ones((n_nu, n_z)), sfr_cen=sc, sfr_sub=ss,
        ncen_ir=jnp.ones((n_mh, n_z)), use_little_h=g.use_little_h,
    )


def _struct_stub(g: CosmologyGrid, b_h: jax.Array) -> HaloStructure:
    ones = jnp.ones((g.NMh, g.Nz), dtype=jnp.float64)
    return HaloStructure(r_delta=ones, c=5.0 * ones, r_s=0.2 * ones, nu=ones, b_h=b_h)


def _obs_scalars(g: CosmologyGrid, st: HaloStructure, em: CIBEmissivity) -> dict[str, jax.Array]:
    s = _sum_jit(g, st, em)
    wb = jnp.linspace(0.8, 1.2, s.jbar.shape[0], dtype=jnp.float64)
    wz = jnp.linspace(1.1, 0.9, g.Nz, dtype=jnp.float64)
    w2 = wb[:, None] * wz[None, :]
    return {
        "sfrd": jnp.sum(wz * s.sfrd), "jbar": jnp.sum(w2 * jnp.log1p(s.jbar)),
        "I_nu": jnp.sum(wb * jnp.log1p(s.I_nu)), "b_eff": jnp.sum(w2 * s.b_eff),
        "f_sat": jnp.sum(w2 * s.f_sat), "mean_Mh": jnp.sum(w2 * (s.mean_Mh * 1e-12)),
    }


def _total_loss(g: CosmologyGrid, st: HaloStructure, em: CIBEmissivity) -> jax.Array:
    d = _obs_scalars(g, st, em)
    return d["sfrd"] + d["jbar"] + d["I_nu"] + d["b_eff"] + d["f_sat"] + d["mean_Mh"]


def _pack(sfr_p: dict, sed_p: dict, nc_p: dict) -> tuple[jax.Array, list[tuple[str, str]]]:
    keys = [("sfr", k) for k in sfr_p] + [("sed", k) for k in sed_p] + [("nc", k) for k in nc_p]
    vals = [float(d[k]) for d in (sfr_p, sed_p, nc_p) for k in d]
    return jnp.asarray(vals, dtype=jnp.float64), keys


def _unpack(vec: jax.Array, keys: list[tuple[str, str]]) -> tuple[dict, dict, dict]:
    grp: dict[str, dict[str, jax.Array]] = {"sfr": {}, "sed": {}, "nc": {}}
    for i, (gn, k) in enumerate(keys):
        grp[gn][k] = vec[i]
    return grp["sfr"], grp["sed"], grp["nc"]


# Module-level jitted callables (compiled once and reused)
_eval_m21 = jax.jit(lambda g, t, p: evaluate_cib_emissivity(g, t, sfr_params=p))
_eval_m21_z05 = jax.jit(lambda g, t, ps, pn: evaluate_cib_emissivity(g, t, sfr_params=ps, ncen_ir="Zheng05", ncen_ir_params=pn))
_eval_leg_m21 = jax.jit(lambda g, t, p: evaluate_cib_emissivity(g, t, sfr_params=p, Nm_sub=98, use_cb=False, use_exact_Ez=False))
_eval_y23_z05 = jax.jit(lambda g, b, ps, pe, pn: evaluate_cib_emissivity(g, b, sfr_params=ps, sed_params=pe, ncen_ir="Zheng05", ncen_ir_params=pn))
_sfrd_jit, _jbar_jit = jax.jit(sfrd), jax.jit(mean_emissivity)
_inu_jit = jax.jit(mean_cib_intensity, static_argnames=("units",))
_beff_jit, _fsat_jit, _mh_jit = jax.jit(effective_cib_bias), jax.jit(cib_satellite_fraction), jax.jit(mean_cib_halo_mass)
_sum_jit = jax.jit(cib_summary, static_argnames=("intensity_units",))
_struct_jit = jax.jit(compute_halo_structure)
_obs_jac = jax.jit(lambda ps, pe, pn, g, s, b: jax.jacrev(lambda a, c, d: _obs_scalars(g, s, _eval_y23_z05(g, b, a, c, d)), (0, 1, 2))(ps, pe, pn))
_obs_grid_vg = jax.jit(jax.value_and_grad(lambda g, s, b, ps, pe, pn: _total_loss(g, s, _eval_y23_z05(g, b, ps, pe, pn)), 0))
_vjp_zero_band = jax.jit(jax.grad(
    lambda dc, ds, g, s: (
        jnp.sum(_beff_jit(g, s, _em_stub(g, dc, ds, jnp.ones((g.NMh, g.Nz)), jnp.ones((g.NMh, g.Nz))))[1:])
        + jnp.sum(_fsat_jit(g, _em_stub(g, dc, ds, jnp.ones((g.NMh, g.Nz)), jnp.ones((g.NMh, g.Nz))))[1:])
        + jnp.sum(_mh_jit(g, _em_stub(g, dc, ds, jnp.ones((g.NMh, g.Nz)), jnp.ones((g.NMh, g.Nz))))[1:]) * 1e-12
    ), (0, 1),
))
_vjp_m21_oob = jax.jit(jax.grad(
    lambda ps, pn, g, s, t: (
        jnp.sum(_jbar_jit(g, _eval_m21_z05(g, t, ps, pn))[:, :-1])
        + jnp.sum(_beff_jit(g, s, _eval_m21_z05(g, t, ps, pn))[:, :-1])
        + jnp.sum(_fsat_jit(g, _eval_m21_z05(g, t, ps, pn))[:, :-1])
        + jnp.sum(_mh_jit(g, _eval_m21_z05(g, t, ps, pn))[:, :-1]) * 1e-12
    ), (0, 1, 2),
))
_vjp_bh_bad = jax.jit(jax.grad(lambda bh, g, s, em: jnp.sum(_beff_jit(g, replace(s, b_h=bh), em)[:, :2]) + jnp.sum(_beff_jit(g, replace(s, b_h=bh), em)[:, 3:]), 0))
_vjp_hmf_bad = jax.jit(jax.grad(lambda hmf, g, s, em: jnp.sum(_beff_jit(replace(g, hmf_grid=hmf), s, em)[:, :2]) + jnp.sum(_beff_jit(replace(g, hmf_grid=hmf), s, em)[:, 3:]), 0))


# 1. Analytic closed-form quadrature exactness & cib_summary consistency
def test_analytic_closed_form_quadrature_and_summary_consistency():
    """Exact polynomial quadrature and smooth <M_h> closed forms + cib_summary identity."""
    c0, g = 2000.0, _make_analytic_grid(n_mh=17, n_z=11, c0=2000.0)
    x, z, cb = g.log10Mh - 10.0, g.z, jnp.asarray([1.5, 3.0], dtype=jnp.float64)
    az = 1.0 + 0.5 * z
    sc = jnp.broadcast_to((1.0 + x * x)[:, None], (g.NMh, g.Nz))
    ss = jnp.broadcast_to((2.0 * x)[:, None], (g.NMh, g.Nz))
    em = _em_stub(g, cb[:, None, None] * (1.0 + z)[None, None, :] * sc[None], cb[:, None, None] * (1.0 + z)[None, None, :] * ss[None], sc, ss)
    st = _struct_stub(g, 1.0 + 0.5 * x[:, None] + 0.2 * z[None, :])

    s_jy, s_mjy = _sum_jit(g, st, em, intensity_units="Jy/sr"), _sum_jit(g, st, em, intensity_units="MJy/sr")
    cb_np, z_np, az_np = np.asarray(cb), np.asarray(z), np.asarray(az)
    np.testing.assert_allclose(np.asarray(s_jy.sfrd), az_np * (26.0 / 3.0), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(s_jy.jbar_cen), cb_np[:, None] * ((1.0 + z_np) * az_np)[None] * (14.0 / 3.0), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(s_jy.jbar_sub), cb_np[:, None] * ((1.0 + z_np) * az_np)[None] * 4.0, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(s_jy.jbar), cb_np[:, None] * ((1.0 + z_np) * az_np)[None] * (26.0 / 3.0), rtol=1e-13, atol=0.0)
    exp_inu = cb_np * c0 * (26.0 / 3.0) * (19.0 / 3.0)
    np.testing.assert_allclose(np.asarray(s_jy.I_nu), exp_inu, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(s_mjy.I_nu) / np.asarray(s_jy.I_nu), 1e-6, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(np.asarray(s_jy.b_eff), np.broadcast_to((1.0 + 0.2 * z_np + 17.0 / 26.0)[None], (2, g.Nz)), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(s_jy.f_sat), np.full((2, g.Nz), 6.0 / 13.0), rtol=1e-13, atol=0.0)

    # cib_summary exact match against individual functions
    for sa, ia in (
        (s_jy.sfrd, _sfrd_jit(g, em)), (s_jy.jbar, _jbar_jit(g, em)),
        (s_jy.I_nu, _inu_jit(g, em, units="Jy/sr")), (s_mjy.I_nu, _inu_jit(g, em, units="MJy/sr")),
        (s_jy.b_eff, _beff_jit(g, st, em)), (s_jy.f_sat, _fsat_jit(g, em)), (s_jy.mean_Mh, _mh_jit(g, em)),
    ):
        np.testing.assert_allclose(np.asarray(sa), np.asarray(ia), rtol=1e-15, atol=0.0)

    # Analytic <M_h>: hmf * dj_tot = 1 / M_h on log10Mh in [10, 12] -> 1e10 * 2 * ln(10) / 0.99
    g_m = _make_analytic_grid(n_mh=81, n_z=5)
    g_m = g_m.with_overrides(hmf_grid=jnp.ones((g_m.NMh, g_m.Nz)))
    inv_m = jnp.broadcast_to((1.0 / g_m.Mh)[None, :, None], (2, g_m.NMh, g_m.Nz))
    em_m = _em_stub(g_m, 0.4 * inv_m, 0.6 * inv_m, jnp.ones((g_m.NMh, g_m.Nz)), jnp.ones((g_m.NMh, g_m.Nz)))
    np.testing.assert_allclose(np.asarray(_mh_jit(g_m, em_m)), 1e10 * 2.0 * math.log(10.0) / 0.99, rtol=1e-7, atol=0.0)


# 2. Legacy NumPy CIBModel + scipy.integrate.simpson + Tinker+2010 Eq. 6 parity
def test_legacy_numpy_simpson_and_cibmodel_parity(camb_cosmo_massless, camb_grid_massless, m21_planck_sed_all):
    """All 6 observables match legacy CIBModel + SciPy Simpson + NumPy Tinker+2010 Eq. 6."""
    hod_ir = get_hod_model("Zheng05", camb_cosmo_massless)
    cib_leg = CIBModel(
        hod_IR=hod_ir, sfr_model=SFRModel("M21", hod_ir, fsub=DEFAULT_FSUB),
        snu_model=SnuModel("M21", camb_cosmo_massless, survey=None, nu_prime=list(_HFI_FREQS), m21_fdata=str(_FITS_PATH)),
        Nm_sub=98,
    )
    params = M21_SFR_SPEC.defaults()
    cib_leg.update(tuple(params[k] for k in ("eta_max", "log10Mpeak", "sigmaM0", "tau", "zc")), None, (1.0, 0.4))
    djc, djs = cib_leg.get_djc(), cib_leg.get_djsub()
    dj_tot = djc + djs

    st = _struct_jit(camb_grid_massless)
    nu_np, y = np.asarray(st.nu), np.log10(200.0)
    et, dc = math.exp(-((4.0 / y) ** 4)), 1.686
    A, a, C = 1.0 + 0.24 * y * et, 0.44 * y - 0.88, 0.019 + 0.107 * y + 0.19 * et
    bh_np = 1.0 - A * (nu_np**a) / (nu_np**a + dc**a) + 0.183 * (nu_np**1.5) + C * (nu_np**2.4)

    lmh, z = np.asarray(camb_grid_massless.log10Mh), np.asarray(camb_grid_massless.z)
    mh, hmf, dchi = np.asarray(camb_grid_massless.Mh), np.asarray(camb_grid_massless.hmf_grid), np.asarray(camb_grid_massless.dchi_dz)
    sfr_leg = evaluate_sfr(camb_grid_massless, params, model="M21", Nm_sub=98, use_cb=False, use_exact_Ez=False)
    jb_c_ref = simpson(hmf[None] * djc, x=lmh, axis=1)
    jb_s_ref = simpson(hmf[None] * djs, x=lmh, axis=1)
    jb_ref = jb_c_ref + jb_s_ref

    s = _sum_jit(camb_grid_massless, st, _eval_leg_m21(camb_grid_massless, m21_planck_sed_all, params))
    for actual, expected in (
        (s.sfrd, simpson(hmf * np.asarray(sfr_leg.sfr_tot), x=lmh, axis=0)),
        (s.jbar_cen, jb_c_ref), (s.jbar_sub, jb_s_ref), (s.jbar, jb_ref),
        (s.I_nu, simpson(jb_ref * (dchi / (1.0 + z))[None], x=z, axis=1)),
        (s.b_eff, simpson(hmf[None] * bh_np[None] * dj_tot, x=lmh, axis=1) / jb_ref),
        (s.f_sat, jb_s_ref / jb_ref),
        (s.mean_Mh, simpson(hmf[None] * mh[None, :, None] * dj_tot, x=lmh, axis=1) / jb_ref),
    ):
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-12, atol=0.0)


# 3. Physical benchmarks, invariants, band-invariance vs. tilted SEDs, ncen_ir suppression
def test_physical_benchmarks_invariants_and_band_dependence(camb_grid_mnu, m21_planck_sed_all, planck_bandpasses_512):
    """Physical ranges/monotonicity, mass-independent vs. tilted SEDs, and ncen_ir suppression."""
    sfr_p, sed_p, nc_p = M21_SFR_SPEC.defaults(), Y23_SED_SPEC.defaults(), NCEN_IR_ZHENG05_SPEC.defaults()
    st = _struct_jit(camb_grid_mnu)
    em_m21 = _eval_m21(camb_grid_mnu, m21_planck_sed_all, sfr_p)
    s_m21 = _sum_jit(camb_grid_mnu, st, em_m21, intensity_units="MJy/sr")

    sfrd_np, z_np = np.asarray(s_m21.sfrd), np.asarray(camb_grid_mnu.z)
    assert np.all(sfrd_np > 0.0) and 1.0 <= z_np[int(np.argmax(sfrd_np))] <= 3.0 and 0.01 < float(np.max(sfrd_np)) < 0.5
    i_all = np.asarray(s_m21.I_nu)
    assert np.all(np.diff(i_all) > 0.0)  # 100 < 143 < 217 < 353 < 545 < 857 GHz
    i_hfi = i_all[3:]  # 353, 545, 857 GHz
    assert 0.05 < i_hfi[0] < 0.25 and 0.15 < i_hfi[1] < 0.60 and 0.35 < i_hfi[2] < 1.20

    # Independent k -> 0 2-halo P_II^{2h}(k) limit check using NFW profile (b_eff = I_II^{2h}(k->0) / jbar)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_low = camb_grid_mnu.with_overrides(k=jnp.asarray([1e-4, 1e-3], dtype=jnp.float64), pk_grid=jnp.ones((2, camb_grid_mnu.Nz)), pk_cb_grid=jnp.ones((2, camb_grid_mnu.Nz)), dlnpk_dlnk=jnp.zeros((2, camb_grid_mnu.Nz)))
    u_low = nfw_profile(g_low, st)[0]
    p_ii_2h = simpson(
        np.asarray(camb_grid_mnu.hmf_grid[None] * st.b_h[None] * u_low[None] * em_m21.dj_tot),
        x=np.asarray(camb_grid_mnu.log10Mh), axis=1,
    ) ** 2 * np.asarray(camb_grid_mnu.pk_cb_grid[0])[None]
    b_from_2h = np.sqrt(p_ii_2h / (np.asarray(s_m21.jbar) ** 2 * np.asarray(camb_grid_mnu.pk_cb_grid[0])[None]))
    np.testing.assert_allclose(np.asarray(s_m21.b_eff), b_from_2h, rtol=1e-9, atol=0.0)

    # M21(eta_max=1.0) + Y23(log10L0=-6.8) + Zheng05 monopole check (Planck-normalized pairing)
    em_y23_cal = _eval_y23_z05(camb_grid_mnu, planck_bandpasses_512, {**sfr_p, "eta_max": 1.0}, sed_p, nc_p)
    i_y23_cal = np.asarray(_sum_jit(camb_grid_mnu, st, em_y23_cal, intensity_units="MJy/sr").I_nu)
    assert i_y23_cal[2] > i_y23_cal[1] > i_y23_cal[0] > 0.0
    assert 0.05 < i_y23_cal[0] < 0.25 and 0.15 < i_y23_cal[1] < 0.60 and 0.35 < i_y23_cal[2] < 1.20

    beff_np, fsat_np, mh_np = np.asarray(s_m21.b_eff), np.asarray(s_m21.f_sat), np.asarray(s_m21.mean_Mh)
    assert np.all((fsat_np >= 0.0) & (fsat_np <= 1.0))
    assert np.all(beff_np > 0.0) and np.all(beff_np[:, -1] > beff_np[:, 0]) and np.all(np.diff(beff_np[0]) > 0.0)
    assert np.all((mh_np >= float(camb_grid_mnu.Mh[0])) & (mh_np <= float(camb_grid_mnu.Mh[-1])))

    # Band-invariance for mass-independent SEDs (M21 and Y23)
    em_y23 = _eval_y23_z05(camb_grid_mnu, planck_bandpasses_512, sfr_p, sed_p, nc_p)
    s_y23 = _sum_jit(camb_grid_mnu, st, em_y23)
    for summ in (s_m21, s_y23):
        for arr in (summ.b_eff, summ.f_sat, summ.mean_Mh):
            a = np.asarray(arr)
            np.testing.assert_allclose(a, np.broadcast_to(a[0:1], a.shape), rtol=1e-13, atol=0.0)

    # Mass-dependent spectral tilt shifts b_eff, <M_h>, and f_sat upward (satellites live in heavier halos)
    tilt = (camb_grid_mnu.Mh[None, :, None] / 1e12) ** jnp.asarray([-0.3, 0.0, 0.3], dtype=jnp.float64)[:, None, None]
    s_tilt = _sum_jit(camb_grid_mnu, st, replace(em_y23, dj_cen=em_y23.dj_cen * tilt, dj_sub=em_y23.dj_sub * tilt))
    for arr in (s_tilt.b_eff, s_tilt.mean_Mh, s_tilt.f_sat):
        a = np.asarray(arr)
        assert np.all(a[0] < a[1]) and np.all(a[1] < a[2])

    # sfrd(SFRGrid) vs. sfrd(CIBEmissivity): equal for ncen_ir=None, suppressed for Zheng05
    sfrd_raw = np.asarray(_sfrd_jit(camb_grid_mnu, evaluate_sfr(camb_grid_mnu, sfr_p, model="M21")))
    np.testing.assert_allclose(np.asarray(_sfrd_jit(camb_grid_mnu, em_m21)), sfrd_raw, rtol=1e-14, atol=0.0)
    assert np.all(np.asarray(_sfrd_jit(camb_grid_mnu, _eval_m21_z05(camb_grid_mnu, m21_planck_sed_all, sfr_p, nc_p))) < sfrd_raw)


# 4. Exact little-h scaling & invariance (< 1e-12)
def test_exact_little_h_scaling_and_invariance(camb_grid_mnu, camb_grid_mnu_h, m21_planck_sed_all, planck_bandpasses_512):
    """Exact h^3 / h / h^0 / h^-1 scaling across M21 and Y23+Zheng05 (< 1e-12)."""
    h, lh = float(camb_grid_mnu.h), math.log10(float(camb_grid_mnu.h))
    sfr_p, sed_p, nc_p = M21_SFR_SPEC.defaults(), Y23_SED_SPEC.defaults(), NCEN_IR_ZHENG05_SPEC.defaults()
    sfr_p_h, nc_p_h = {**sfr_p, "log10Mpeak": sfr_p["log10Mpeak"] + lh}, {**nc_p, "log10Mmin": nc_p["log10Mmin"] + lh}
    st_p, st_h = _struct_jit(camb_grid_mnu), _struct_jit(camb_grid_mnu_h)
    for sp, sh in (
        (_sum_jit(camb_grid_mnu, st_p, _eval_m21(camb_grid_mnu, m21_planck_sed_all, sfr_p)),
         _sum_jit(camb_grid_mnu_h, st_h, _eval_m21(camb_grid_mnu_h, m21_planck_sed_all, sfr_p_h))),
        (_sum_jit(camb_grid_mnu, st_p, _eval_y23_z05(camb_grid_mnu, planck_bandpasses_512, sfr_p, sed_p, nc_p)),
         _sum_jit(camb_grid_mnu_h, st_h, _eval_y23_z05(camb_grid_mnu_h, planck_bandpasses_512, sfr_p_h, sed_p, nc_p_h))),
    ):
        for actual, expected in (
            (sh.sfrd * (h**3), sp.sfrd), (sh.jbar * h, sp.jbar), (sh.I_nu, sp.I_nu),
            (sh.b_eff, sp.b_eff), (sh.f_sat, sp.f_sat), (sh.mean_Mh / h, sp.mean_Mh),
        ):
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-12, atol=0.0)


# 5. End-to-end AD vs. central FD (all observables & params), grid leaves, and Hessian
def test_ad_vs_fd_hessian_and_phase2_grid_grad(synthetic_grid, planck_bandpasses_512):
    """jax.grad matches central FD across SFR+SED+HOD params on all 6 observables + Hessian."""
    sfr_p = {**M21_SFR_SPEC.defaults(), "eta_max": 1.0, "mup_Mpeak": 0.15}
    sed_p, nc_p = Y23_SED_SPEC.defaults(), {**NCEN_IR_ZHENG05_SPEC.defaults(), "mup_Mmin": 0.12}
    # O(1) physical halo bias on synthetic_grid avoids unphysical b_h~1e5 from flat pk=1
    st = _struct_stub(synthetic_grid, 0.8 + 0.35 * (synthetic_grid.log10Mh[:, None] - 10.0) + 0.25 * synthetic_grid.z[None, :])

    jacs, eps = _obs_jac(sfr_p, sed_p, nc_p, synthetic_grid, st, planck_bandpasses_512), 1e-5
    for obs_name in ("sfrd", "jbar", "I_nu", "b_eff", "f_sat", "mean_Mh"):
        for grp, pdict in enumerate((sfr_p, sed_p, nc_p)):
            for k, v0 in pdict.items():
                ad = float(jacs[obs_name][grp][k])
                assert math.isfinite(ad), f"Non-finite AD for {obs_name}.{k}"
                ap, am = [sfr_p, sed_p, nc_p], [sfr_p, sed_p, nc_p]
                ap[grp], am[grp] = {**pdict, k: float(v0) + eps}, {**pdict, k: float(v0) - eps}
                fp = float(_obs_scalars(synthetic_grid, st, _eval_y23_z05(synthetic_grid, planck_bandpasses_512, *ap))[obs_name])
                fm = float(_obs_scalars(synthetic_grid, st, _eval_y23_z05(synthetic_grid, planck_bandpasses_512, *am))[obs_name])
                if (grp == 1 or k == "eta_max") and obs_name in ("b_eff", "f_sat", "mean_Mh"):
                    # Mass-independent SED and linear SFR amplitude eta_max cancel in ratio observables (exact deriv = 0).
                    assert abs(ad) < 1e-12 * max(1.0, abs(fp)), (
                        f"Expected zero AD for {obs_name}.{k}, got {ad} (scale={fp})"
                    )
                else:
                    np.testing.assert_allclose(ad, (fp - fm) / (2.0 * eps), rtol=1e-6, atol=1e-9, err_msg=f"{obs_name}.{k}")

    # Phase-2 readiness: finiteness & directional FD check w.r.t. CosmologyGrid leaves
    _, g_grid = _obs_grid_vg(synthetic_grid, st, planck_bandpasses_512, sfr_p, sed_p, nc_p)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(g_grid))
    np.testing.assert_allclose(np.asarray(g_grid.chi), 0.0, rtol=0.0, atol=1e-12)
    rng = np.random.default_rng(7)
    for field in ("hmf_grid", "Mh", "z", "Hz"):
        base = np.asarray(getattr(synthetic_grid, field), dtype=np.float64)
        direction = rng.uniform(0.5, 1.5, size=base.shape) * base
        g_p, g_m = synthetic_grid.with_overrides(**{field: base + eps * direction}), synthetic_grid.with_overrides(**{field: base - eps * direction})
        tans = [(np.asarray(a) - np.asarray(b)) / (2.0 * eps) for a, b in zip(jax.tree_util.tree_leaves(g_p), jax.tree_util.tree_leaves(g_m), strict=True)]
        ad_dir = sum(float(np.sum(np.asarray(gl) * dt)) for gl, dt in zip(jax.tree_util.tree_leaves(g_grid), tans, strict=True))
        fd_dir = (
            float(_total_loss(g_p, st, _eval_y23_z05(g_p, planck_bandpasses_512, sfr_p, sed_p, nc_p)))
            - float(_total_loss(g_m, st, _eval_y23_z05(g_m, planck_bandpasses_512, sfr_p, sed_p, nc_p)))
        ) / (2.0 * eps)
        np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-6, atol=1e-9, err_msg=f"grid.{field}")

    vec, keys = _pack(sfr_p, sed_p, nc_p)
    hess = np.asarray(jax.jit(jax.hessian(lambda v: _total_loss(synthetic_grid, st, _eval_y23_z05(synthetic_grid, planck_bandpasses_512, *_unpack(v, keys)))))(vec))
    assert np.all(np.isfinite(hess))
    np.testing.assert_allclose(hess, hess.T, rtol=1e-7, atol=1e-10)


# 6. Jitted boundary & VJP sibling isolation
def test_jitted_boundary_and_vjp_sibling_isolation(synthetic_grid, m21_planck_sed_all):
    """Zero-emissivity, OOB M21 z > 10.22, NaN/inf cells, extreme scales, and bad weights isolate."""
    sfr_p, nc_p = M21_SFR_SPEC.defaults(), NCEN_IR_ZHENG05_SPEC.defaults()
    st = _struct_jit(synthetic_grid)
    em_c = _eval_m21_z05(synthetic_grid, m21_planck_sed_all, sfr_p, nc_p)

    # (a) Zero-emissivity band slice
    dc_z, ds_z = em_c.dj_cen.at[0].set(0.0), em_c.dj_sub.at[0].set(0.0)
    s_z = _sum_jit(synthetic_grid, st, _em_stub(synthetic_grid, dc_z, ds_z, em_c.sfr_cen, em_c.sfr_sub))
    assert np.all(np.asarray(s_z.jbar[0]) == 0.0) and float(s_z.I_nu[0]) == 0.0
    for arr in (s_z.b_eff, s_z.f_sat, s_z.mean_Mh):
        assert np.all(np.isnan(np.asarray(arr[0]))) and np.all(np.isfinite(np.asarray(arr[1:])))
    for gb, go in zip(_vjp_zero_band(dc_z, ds_z, synthetic_grid, st), _vjp_zero_band(em_c.dj_cen, em_c.dj_sub, synthetic_grid, st), strict=True):
        assert np.all(np.isfinite(np.asarray(gb))) and np.all(np.asarray(gb[0]) == 0.0)
        np.testing.assert_allclose(np.asarray(gb[1:]), np.asarray(go[1:]), rtol=1e-14, atol=0.0)

    # (b) OOB M21 redshift slice z[-1] = 11.0 (> z_knots[-1]=10.22, keeping z strictly monotonic)
    g_oob = synthetic_grid.with_overrides(z=synthetic_grid.z.at[-1].set(11.0))
    s_oob = _sum_jit(g_oob, st, _eval_m21_z05(g_oob, m21_planck_sed_all, sfr_p, nc_p))
    assert np.all(np.isnan(np.asarray(s_oob.I_nu)))
    for arr in (s_oob.jbar, s_oob.b_eff, s_oob.f_sat, s_oob.mean_Mh):
        assert np.all(np.isnan(np.asarray(arr[:, -1]))) and np.all(np.isfinite(np.asarray(arr[:, :-1])))
    go_s, go_n, go_g = _vjp_m21_oob(sfr_p, nc_p, g_oob, st, m21_planck_sed_all)
    gc_s, gc_n, gc_g = _vjp_m21_oob(sfr_p, nc_p, synthetic_grid, st, m21_planck_sed_all)
    for db, do in ((go_s, gc_s), (go_n, gc_n)):
        for k in do:
            np.testing.assert_allclose(float(db[k]), float(do[k]), rtol=1e-14, atol=0.0)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(go_g))
    assert float(go_g.z[-1]) == 0.0 and np.all(np.asarray(go_g.hmf_grid[:, -1]) == 0.0)
    np.testing.assert_allclose(np.asarray(go_g.z[:-1]), np.asarray(gc_g.z[:-1]), rtol=1e-14, atol=0.0)

    # (c) Single NaN / +inf cell isolation in dj_cen, hmf_grid, and structure.b_h
    g_bh_ref = _vjp_bh_bad(st.b_h, synthetic_grid, st, em_c)
    g_hmf_ref = _vjp_hmf_bad(synthetic_grid.hmf_grid, synthetic_grid, st, em_c)
    for bad in (jnp.nan, jnp.inf):
        s_bc = _sum_jit(synthetic_grid, st, replace(em_c, dj_cen=em_c.dj_cen.at[0, 3, 2].set(bad)))
        assert np.isnan(float(s_bc.I_nu[0])) and np.all(np.isfinite(np.asarray(s_bc.I_nu[1:])))
        assert np.all(np.isfinite(np.asarray(s_bc.sfrd))) and np.isnan(float(s_bc.jbar[0, 2])) and np.all(np.isfinite(np.asarray(s_bc.jbar[1:])))

        hmf_b = synthetic_grid.hmf_grid.at[4, 2].set(bad)
        s_hmf = _sum_jit(replace(synthetic_grid, hmf_grid=hmf_b), st, em_c)
        assert np.isnan(float(s_hmf.sfrd[2])) and np.all(np.isfinite(np.delete(np.asarray(s_hmf.sfrd), 2)))
        assert np.all(np.isnan(np.asarray(s_hmf.I_nu))) and np.all(np.isnan(np.asarray(s_hmf.b_eff[:, 2])))
        gh = _vjp_hmf_bad(hmf_b, synthetic_grid, st, em_c)
        assert np.all(np.isfinite(np.asarray(gh))) and np.all(np.asarray(gh[:, 2]) == 0.0)
        np.testing.assert_allclose(np.delete(np.asarray(gh), 2, axis=1), np.delete(np.asarray(g_hmf_ref), 2, axis=1), rtol=1e-14, atol=0.0)

        bh_b = st.b_h.at[4, 2].set(bad)
        s_st = _sum_jit(synthetic_grid, replace(st, b_h=bh_b), em_c)
        assert np.all(np.isnan(np.asarray(s_st.b_eff[:, 2]))) and np.all(np.isfinite(np.delete(np.asarray(s_st.b_eff), 2, axis=1)))
        assert all(np.all(np.isfinite(np.asarray(a))) for a in (s_st.sfrd, s_st.jbar, s_st.I_nu, s_st.f_sat, s_st.mean_Mh))
        gb = _vjp_bh_bad(bh_b, synthetic_grid, st, em_c)
        assert np.all(np.isfinite(np.asarray(gb))) and np.all(np.asarray(gb[:, 2]) == 0.0)
        np.testing.assert_allclose(np.delete(np.asarray(gb), 2, axis=1), np.delete(np.asarray(g_bh_ref), 2, axis=1), rtol=1e-14, atol=0.0)

    # (d) Extreme scale overflow/FTZ resilience, float32 cen+sub consistency, MJy/sr pre-scaling, and bad weights
    g_ext = synthetic_grid.with_overrides(hmf_grid=jnp.ones((synthetic_grid.NMh, synthetic_grid.Nz)))
    em_huge = _em_stub(g_ext, jnp.full_like(em_c.dj_cen, 0.5e295), jnp.full_like(em_c.dj_sub, 0.5e295), em_c.sfr_cen, em_c.sfr_sub)
    mh_huge = np.asarray(_mh_jit(g_ext, em_huge))
    mh_unit = np.asarray(_mh_jit(g_ext, _em_stub(g_ext, jnp.full_like(em_c.dj_cen, 0.5), jnp.full_like(em_c.dj_sub, 0.5), em_c.sfr_cen, em_c.sfr_sub)))
    np.testing.assert_allclose(mh_huge, mh_unit, rtol=1e-13, atol=0.0)

    g_ftz = synthetic_grid.with_overrides(hmf_grid=jnp.full((synthetic_grid.NMh, synthetic_grid.Nz), 1e-3))
    em_ftz = _em_stub(g_ftz, jnp.full_like(em_c.dj_cen, 0.5e-305), jnp.full_like(em_c.dj_sub, 0.5e-305), em_c.sfr_cen, em_c.sfr_sub)
    np.testing.assert_allclose(np.asarray(_mh_jit(g_ftz, em_ftz)), mh_unit, rtol=1e-13, atol=0.0)

    em_f32 = _em_stub(g_ext, jnp.full_like(em_c.dj_cen, 3e38, dtype=jnp.float32), jnp.full_like(em_c.dj_sub, 3e38, dtype=jnp.float32),
                      em_c.sfr_cen.astype(jnp.float32), em_c.sfr_sub.astype(jnp.float32))
    s_f32 = _sum_jit(g_ext, st, em_f32)
    np.testing.assert_allclose(np.asarray(_jbar_jit(g_ext, em_f32)), np.asarray(s_f32.jbar), rtol=1e-14, atol=0.0)
    assert np.all(np.isfinite(np.asarray(s_f32.b_eff))) and np.all(np.isfinite(np.asarray(s_f32.mean_Mh)))

    em_mjy = _em_stub(g_ext, jnp.full((2, g_ext.NMh, g_ext.Nz), 0.5e307), jnp.full((2, g_ext.NMh, g_ext.Nz), 0.5e307),
                      jnp.ones((g_ext.NMh, g_ext.Nz)), jnp.ones((g_ext.NMh, g_ext.Nz)))
    i_mjy = np.asarray(_inu_jit(replace(g_ext, dchi_dz=jnp.full_like(g_ext.dchi_dz, 100.0)), em_mjy, units="MJy/sr"))
    assert np.all(np.isfinite(i_mjy)) and np.all(i_mjy > 0.0)

    # Overflowing ratio sibling (1e305 / 1e-10) must return NaN and not leak NaN cotangent into valid sibling
    g_rat = jax.grad(lambda d: _safe_summary_ratio(jnp.array([2.0, 1e305]), d)[0])(jnp.array([4.0, 1e-10]))
    assert np.all(np.isfinite(np.asarray(g_rat))) and float(g_rat[1]) == 0.0
    np.testing.assert_allclose(float(g_rat[0]), -0.125, rtol=1e-15, atol=0.0)

    # Corrupted w_log10Mh / w_z must return NaN without leaking NaN gradients into valid inputs
    g_wm = jax.grad(lambda d: jnp.nansum(mean_emissivity(replace(g_ext, w_log10Mh=g_ext.w_log10Mh.at[1].set(jnp.nan)),
                                                         _em_stub(g_ext, d, em_c.dj_sub, em_c.sfr_cen, em_c.sfr_sub))))(em_c.dj_cen)
    assert np.all(np.isfinite(np.asarray(g_wm))) and np.all(np.asarray(g_wm) == 0.0)
    g_wz = jax.grad(lambda d: jnp.nansum(mean_cib_intensity(replace(g_ext, w_z=g_ext.w_z.at[1].set(jnp.inf)),
                                                            _em_stub(g_ext, d, em_c.dj_sub, em_c.sfr_cen, em_c.sfr_sub))))(em_c.dj_cen)
    assert np.all(np.isfinite(np.asarray(g_wz))) and np.all(np.asarray(g_wz) == 0.0)
