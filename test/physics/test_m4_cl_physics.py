"""Independent physics and numerical verification for Milestone 4 Unit 4 (``cl.py``).

1. Analytic closed-form power-law Limber projection (``log_log`` vs ``lin_logk`` / ``lin_k`` + OOB).
2. Exact legacy ``AnalysisModel`` parity (``lin_k``, ``clamp``, ``legacy_dopplercib``, offsets 0.5/0.0).
3. M21 Planck CIB benchmarks (353/545/857 GHz), ``MJy/sr`` scaling, CC shot-noise & single-pass CC.
4. Extended Limber ``limber_offset=0.5`` vs ``0.0`` low-``ell`` shift and high-``ell`` convergence.
5. Magnification assembly (``halofit`` vs ``halo_model``), cached ``cl_mumu``, scale comparison.
6. Exact little-``h`` invariance (``use_little_h=True`` vs ``False``) across all 6 spectra.
7. 4x4 Cauchy-Schwarz & PSD theorem on ``C_ell^clust + S_cen`` (``(g, 353, 545, 857)``).
8. AD ``jax.grad`` / ``jax.jvp`` vs central FD (``log10Mpeak``, ``mag_alpha``, ``hmalpha``, SN, ``chi``).
9. Extreme ``1e+-200`` ``log_log`` safety, ``p_1h=0`` (``nonlinear_field``), zero-support tails.
10. ``NaN`` sibling VJP isolation across ``p_4d``, ``ell``, ``chi``, ``W``, and ``shot_noise``.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace
import warnings

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import simpson

from galCIB.analysis.pipeline import AnalysisModel
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo.profiles import nfw_profile
from galCIB.halo.structure import HaloStructure, compute_halo_structure
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.sed import load_m21_planck_sed
from galCIB.physics.cib.sfr import M21_SFR_SPEC
from galCIB.physics.galaxy.models import DESI_ELG_HOD_SPEC
from galCIB.powerspectra import (
    PkBuilder, PowerSpectrum3D, angular_power_spectrum, limber_project,
    observed_galaxy_auto_cl, observed_galaxy_cib_cl, precompute_limber_weights,
    symmetric_matrix_from_triu,
)
from galCIB.tracers import (
    PLANCK_CIB_COLOR_CORRECTIONS, CIBTracer, GalaxySurvey, GalaxyTracer,
    MagnificationTracer, TracerHaloKernel,
)

enable_x64()

_FITS_PATH = Path(__file__).resolve().parents[2] / "data" / "minimal" / "cib" / "filtered_snu_planck.fits"
_NU_HFI = (353.0, 545.0, 857.0)
_ELL_STD = jnp.array([20.0, 100.0, 300.0, 500.0, 1000.0, 1500.0, 2000.0], dtype=jnp.float64)
_struct_jit = jax.jit(compute_halo_structure, static_argnames=("halo_convention",))
_nfw_jit = jax.jit(nfw_profile)
_limber_jit = jax.jit(limber_project, static_argnames=("limber_offset", "interp_mode", "oob_policy", "apply_color_correction", "color_correct_shot_noise", "cib_units", "squeeze"))
_ang_jit = jax.jit(angular_power_spectrum, static_argnames=("is_auto", "include_cross_cen_cen", "one_halo_damping", "limber_offset", "interp_mode", "oob_policy", "apply_color_correction", "color_correct_shot_noise", "cib_units", "squeeze"))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _StubTracer:
    W_2d: Array
    halo_kernel: TracerHaloKernel
    name: str = "stub"
    use_little_h: bool = False
    n_channels: int = 1
    is_multichannel: bool = False
    color_correction: Array | None = None
    color_correct_shot_noise: bool = False
    shot_noise: Array | None = None

    @property
    def kind(self) -> str:
        return self.halo_kernel.kind

    def tree_flatten(self):
        return (self.W_2d, self.halo_kernel), (self.name, self.use_little_h, self.n_channels, self.is_multichannel)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(W_2d=children[0], halo_kernel=children[1], name=aux[0], use_little_h=aux[1], n_channels=aux[2], is_multichannel=aux[3])


def _stub(grid: CosmologyGrid, w: Array, name: str = "stub") -> _StubTracer:
    k = TracerHaloKernel(kind="nonlinear_field", pk_nl=jnp.ones((grid.Nk, grid.Nz), jnp.float64))
    return _StubTracer(W_2d=jnp.asarray(w, jnp.float64).reshape(1, grid.Nz), halo_kernel=k, name=name)


def _survey(grid: CosmologyGrid, mag_alpha: float = 1.8, z0: float = 1.1, sig: float = 0.35) -> GalaxySurvey:
    return GalaxySurvey.from_grid(grid, dndz_per_deg2=1500.0 * jnp.exp(-0.5 * ((grid.z - z0) / sig) ** 2) + 50.0, mag_alpha=mag_alpha, name="elg")


def _struct_stub(grid: CosmologyGrid) -> HaloStructure:
    ones = jnp.ones((grid.NMh, grid.Nz), dtype=jnp.float64)
    return HaloStructure(r_delta=ones, c=5.0 * ones, r_s=0.2 * ones, nu=ones, b_h=0.8 + 0.35 * (grid.log10Mh[:, None] - 10.0) + 0.25 * grid.z[None, :])


def _wrap_pk3d(p1h, p2h, ptot, *, a: str, b: str, is_auto: bool, na: int, nb: int) -> PowerSpectrum3D:
    return PowerSpectrum3D(jnp.asarray(p1h, jnp.float64), jnp.asarray(p2h, jnp.float64), jnp.asarray(ptot, jnp.float64), a, b, is_auto, False, "halo_model", na, nb, False, 2)


def _unpack_triu_4d(arr: np.ndarray, n: int = 3) -> np.ndarray:
    """Unpack ``(n*(n+1)//2, Nk, Nz)`` upper-triangle legacy array to ``(n, n, Nk, Nz)``."""
    return np.asarray(jax.vmap(jax.vmap(lambda v: symmetric_matrix_from_triu(v, n), in_axes=-1, out_axes=-1), in_axes=-1, out_axes=-1)(jnp.asarray(arr)))


def _assert_grad_jvp_fd(fn, x0: float, eps: float = 1e-5, rtol: float = 1e-6, atol: float = 1e-12, label: str = "") -> None:
    xa = jnp.float64(x0)
    g_ad = float(jax.jit(jax.grad(fn))(xa))
    _, t_jvp = jax.jit(lambda x: jax.jvp(fn, (x,), (jnp.float64(1.0),)))(xa)
    fd = (float(fn(jnp.float64(x0 + eps))) - float(fn(jnp.float64(x0 - eps)))) / (2.0 * eps)
    npt.assert_allclose(g_ad, fd, rtol=rtol, atol=atol, err_msg=f"grad vs FD: {label}")
    npt.assert_allclose(float(t_jvp), fd, rtol=rtol, atol=atol, err_msg=f"jvp vs FD: {label}")


def _assert_isolated(grad_fn, x_clean: Array, x_bad: Array, bad_slice, label: str) -> None:
    gb, gc = np.asarray(jax.jit(jax.grad(grad_fn))(x_bad)), np.asarray(jax.jit(jax.grad(grad_fn))(x_clean))
    assert np.all(np.isfinite(gb)) and np.all(gb[bad_slice] == 0.0), f"Bad VJP in {label}: {gb[bad_slice]}"
    keep = np.ones(gb.shape, dtype=bool)
    keep[bad_slice] = False
    npt.assert_allclose(gb[keep], gc[keep], rtol=1e-13, atol=0.0, err_msg=f"VJP leak in {label}")


@pytest.fixture(scope="module")
def m21_sed_hfi():
    return load_m21_planck_sed(_FITS_PATH, nu_obs=_NU_HFI)


@pytest.fixture(scope="module")
def camb_env(camb_grid_mnu, m21_sed_hfi):
    g = camb_grid_mnu
    st = _struct_jit(g)
    u = _nfw_jit(g, st)
    surv = _survey(g)
    gal = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", strict_conformity=False, profile=u)
    cib = CIBTracer.from_model(g, st, m21_sed_hfi, sfr_model="M21", profile=u, color_correction="planck")
    return g, st, u, surv, gal, cib, MagnificationTracer.from_survey(g, surv, matter_model="halofit"), MagnificationTracer.from_survey(g, surv, structure=st, matter_model="halo_model", u_m=u)


# 1. Analytic closed-form power-law Limber projection + interpolation modes + OOB policy
def test_analytic_power_law_limber_and_interp_modes():
    """Exact (<1e-13) analytic power-law Limber projection in log_log vs lin_logk/lin_k & OOB."""
    z, k, mh = np.linspace(0.4, 2.0, 17), np.logspace(-3.0, 1.0, 19), np.logspace(10, 14, 5)
    chi, dchi, H0, c_km_s = 1000.0 * (1.0 + z), np.full_like(z, 1000.0), 70.0, 299792.458
    rho_c0 = 2.77536627e11 * (H0 / 100.0) ** 2
    g = CosmologyGrid.from_arrays(z=z, k=k, Mh=mh, chi=chi, Hz=c_km_s / dchi, H0=H0, Om0=0.3, Ode0=0.7, Ob_z=np.full_like(z, 0.05), Om_z=np.full_like(z, 0.3), rho_crit=np.full_like(z, rho_c0), mean_density0=0.3 * rho_c0, pk_grid=np.ones((len(k), len(z))), dlnpk_dlnk=np.zeros((len(k), len(z))), hmf_grid=np.ones((len(mh), len(z))), use_little_h=False)
    # P(k,z) = A * k^(-gamma) * (1+z)^beta with W_a*W_b chosen so z-integrand is exact linear.
    A, gamma, beta, offset = 3.5, 1.7, 1.2, 0.5
    p_pl = A * (k[:, None] ** (-gamma)) * ((1.0 + z[None, :]) ** beta)
    pk3d = _wrap_pk3d(0.4 * p_pl[None, None], 0.6 * p_pl[None, None], p_pl[None, None], a="a", b="b", is_auto=False, na=1, nb=1)
    wa, wb = (1.0 + z) ** (2.0 - gamma - beta), 1.0 + 0.5 * z
    ta, tb = _stub(g, wa, "a"), _stub(g, wb, "b")
    ell = jnp.array([25.0, 120.0, 480.0, 1600.0], dtype=jnp.float64)
    z_int = (float(z[-1]) - float(z[0])) + 0.25 * (float(z[-1]) ** 2 - float(z[0]) ** 2)
    c_analytic = A * (1000.0 ** (gamma - 1.0)) * ((np.asarray(ell) + offset) ** (-gamma)) * z_int
    k_lz = (np.asarray(ell)[:, None] + offset) / chi[None, :]
    c_simp = simpson(np.asarray(g.geom_factor)[None] * wa[None] * wb[None] * A * (k_lz ** (-gamma)) * ((1.0 + z[None]) ** beta), x=z, axis=-1)
    npt.assert_allclose(c_simp, c_analytic, rtol=1e-14, atol=0.0)

    errs = {}
    for mode in ("log_log", "lin_logk", "lin_k"):
        res = _limber_jit(g, pk3d, ta, tb, ell=ell, limber_offset=offset, interp_mode=mode, oob_policy="zero", squeeze=True)
        errs[mode] = float(np.max(np.abs(np.asarray(res.cl_tot) / c_analytic - 1.0)))
        if mode == "log_log":
            npt.assert_allclose(np.asarray(res.cl_1h), 0.4 * c_analytic, rtol=1e-13, atol=0.0)
            npt.assert_allclose(np.asarray(res.cl_2h), 0.6 * c_analytic, rtol=1e-13, atol=0.0)
    assert errs["log_log"] < 1e-13 and errs["log_log"] < errs["lin_logk"] < errs["lin_k"] and errs["lin_k"] > 1e-3

    ell_oob = jnp.array([0.1, 4.0e4], dtype=jnp.float64)
    with pytest.warns(UserWarning, match="falls outside grid.k"):
        c_zero = limber_project(g, pk3d, ta, tb, ell=ell_oob, oob_policy="zero")
    with pytest.warns(UserWarning, match="falls outside grid.k"):
        c_clamp = limber_project(g, pk3d, ta, tb, ell=ell_oob, oob_policy="clamp")
    assert np.all(np.asarray(c_zero.cl_tot) >= 0.0) and np.all(np.asarray(c_clamp.cl_tot) > np.asarray(c_zero.cl_tot))
    with pytest.raises(ValueError, match="falls outside grid.k"):
        limber_project(g, pk3d, ta, tb, ell=ell_oob, oob_policy="raise")
    assert np.all(np.isnan(np.asarray(_limber_jit(g, pk3d, ta, tb, ell=ell_oob, oob_policy="raise").cl_tot)))


# 2. Exact legacy AnalysisModel parity (lin_k, clamp, legacy_dopplercib, offsets 0.5 & 0.0)
def test_legacy_analysis_model_exact_parity(camb_grid_massless, m21_sed_hfi):
    """Exact (<1e-12) parity vs legacy AnalysisModel for C_gg, C_gI, C_II at offset 0.5 & 0.0."""
    g = camb_grid_massless
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        st = _struct_jit(g, halo_convention="legacy_dopplercib")
        u = _nfw_jit(g, st)
        surv = _survey(g)
        gal = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", strict_conformity=False, allow_negative_alpha=True, profile=u)
    cib = CIBTracer.from_model(g, st, m21_sed_hfi, sfr_model="M21", profile=u, color_correction="planck")
    mu_lin = MagnificationTracer.from_survey(g, surv, matter_model="halofit", pk_nl=g.pk_grid)

    cosmo_s = SimpleNamespace(k=np.asarray(g.k), z=np.asarray(g.z), Mh=np.asarray(g.Mh), log10Mh=np.asarray(g.log10Mh), hmf_grid=np.asarray(g.hmf_grid), pk_grid=np.asarray(g.pk_grid), chi=np.asarray(g.chi), geom_factor=np.asarray(g.geom_factor))
    hod_s = SimpleNamespace(ncen=lambda _t: np.asarray(gal.occupation.ncen), nsat=lambda _t: np.asarray(gal.occupation.nsat))
    cib_s = SimpleNamespace(cosmo=cosmo_s, update=lambda *_: None, get_djc=lambda: np.asarray(cib.emissivity.dj_cen), get_djsub=lambda: np.asarray(cib.emissivity.dj_sub))
    prof_s = SimpleNamespace(u=np.asarray(u), bnu=np.asarray(st.b_h), profile_type="nfw")
    pk_leg = PkBuilder(hod_s, cib_s, prof_s, prof_s)
    pk_leg.compute_pk(hmalpha=1.0, return_full_matrix_II=False)

    ell = jnp.array([25.0, 200.0, 800.0, 1500.0], dtype=jnp.float64)
    jb = np.asarray(cib.jbar)
    surv_s = SimpleNamespace(Wg=np.asarray(gal.W_g), Wcib=1.0 / (1.0 + np.asarray(g.z)), Wmu=np.asarray(gal.W_mu), ells=np.asarray(ell), z=np.asarray(g.z), nu_obs=[353, 545, 857])
    p_II_1h, p_II_2h, p_II_tot = _unpack_triu_4d(pk_leg.pk_II_1h), _unpack_triu_4d(pk_leg.pk_II_2h), _unpack_triu_4d(pk_leg.pk_II_tot)
    iu, ju = np.triu_indices(3)
    sn_gI = np.array([1.2e-3, 2.5e-3, 4.1e-3])
    sn_II_triu = np.array([250.0, 120.0, 90.0, 600.0, 310.0, 1400.0])
    sn_II_mat = np.asarray(symmetric_matrix_from_triu(sn_II_triu, 3))
    jb_2 = jb[:, None, None, :] * jb[None, :, None, :]

    for off in (0.5, 0.0):
        kw = dict(ell=ell, limber_offset=off, interp_mode="lin_k", oob_policy="clamp")
        cl_gg_w = _limber_jit(g, _wrap_pk3d(pk_leg.pk_gg_1h[None, None], pk_leg.pk_gg_2h[None, None], pk_leg.pk_gg_tot[None, None], a="g", b="g", is_auto=True, na=1, nb=1), gal, **kw)
        cl_gm_w = _limber_jit(g, _wrap_pk3d(np.zeros_like(pk_leg.pk_gmu_2h)[None, None], pk_leg.pk_gmu_2h[None, None], pk_leg.pk_gmu_2h[None, None], a="g", b="mu", is_auto=False, na=1, nb=1), gal, mu_lin, **kw)
        cl_mm_w = _limber_jit(g, _wrap_pk3d(np.zeros_like(pk_leg.pk_mumu_2h)[None, None], pk_leg.pk_mumu_2h[None, None], pk_leg.pk_mumu_2h[None, None], a="mu", b="mu", is_auto=True, na=1, nb=1), mu_lin, **kw)
        cl_gI_w = _limber_jit(g, _wrap_pk3d(pk_leg.pk_gI_1h[None] / jb[None, :, None, :], pk_leg.pk_gI_2h[None] / jb[None, :, None, :], pk_leg.pk_gI_tot[None] / jb[None, :, None, :], a="g", b="I", is_auto=False, na=1, nb=3), gal, cib, apply_color_correction=False, **kw)
        cl_mI_w = _limber_jit(g, _wrap_pk3d(np.zeros_like(pk_leg.pk_muI_2h)[None], pk_leg.pk_muI_2h[None] / jb[None, :, None, :], pk_leg.pk_muI_2h[None] / jb[None, :, None, :], a="mu", b="I", is_auto=False, na=1, nb=3), mu_lin, cib, apply_color_correction=False, **kw)
        pk_II_w = _wrap_pk3d(p_II_1h / jb_2, p_II_2h / jb_2, p_II_tot / jb_2, a="I", b="I", is_auto=True, na=3, nb=3)

        for cc_sn in (True, False):
            am = AnalysisModel(surv_s, pk_leg, limber_offset=off, color_correct_shot_noise=cc_sn)
            cgg_leg, cgI_leg, cII_leg = am.update_cl(hmalpha=1.0, theta_sn_gI=sn_gI, theta_sn_II=sn_II_triu)
            npt.assert_allclose(np.asarray(cl_gg_w.cl_tot + 2.0 * cl_gm_w.cl_tot + cl_mm_w.cl_tot)[0, 0], cgg_leg, rtol=1e-12, atol=0.0)
            cl_II_w = _limber_jit(g, pk_II_w, cib, shot_noise=sn_II_mat, color_correct_shot_noise=cc_sn, **kw)
            npt.assert_allclose(np.asarray(cl_II_w.cl_tot)[iu, ju], cII_leg, rtol=1e-12, atol=0.0)
            cc_vec, cgI_raw = np.asarray(cib.color_correction)[:, None], np.asarray(cl_gI_w.cl_tot[0] + cl_mI_w.cl_tot[0])
            npt.assert_allclose((cgI_raw + sn_gI[:, None]) * cc_vec if cc_sn else cgI_raw * cc_vec + sn_gI[:, None], cgI_leg, rtol=1e-12, atol=0.0)

        cgg_0, cgI_0, cII_0 = AnalysisModel(surv_s, pk_leg, limber_offset=off, color_correct_shot_noise=True).update_cl(hmalpha=1.0, theta_sn_gI=np.zeros(3), theta_sn_II=np.zeros(6))
        c_gg_j = _ang_jit(g, gal, structure=st, hmalpha=1.0, one_halo_damping=False, **kw)
        c_gI_j = _ang_jit(g, gal, cib, structure=st, hmalpha=1.0, one_halo_damping=False, include_cross_cen_cen=True, **kw)
        c_II_j = _ang_jit(g, cib, structure=st, hmalpha=1.0, one_halo_damping=False, **kw)
        npt.assert_allclose(np.asarray(c_gg_j.cl_clust), cgg_0 - 2.0 * np.asarray(cl_gm_w.cl_tot[0, 0]) - np.asarray(cl_mm_w.cl_tot[0, 0]), rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(c_gI_j.cl_clust), cgI_0 - np.asarray(cl_mI_w.cl_tot[0]) * np.asarray(cib.color_correction)[:, None], rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(c_II_j.cl_clust)[iu, ju], cII_0, rtol=1e-12, atol=0.0)


# 3. M21 Planck CIB benchmarks, MJy/sr scaling, CC shot-noise identity & single-pass CC
def test_m21_planck_cib_benchmarks_units_and_color_correction(camb_env, m21_planck_sed_all):
    """Planck 353/545/857 M21 amplitudes, MJy/sr scaling, CC shot-noise diff & single-pass CC."""
    g, st, u, _, gal, cib, _, _ = camb_env
    cib_all = CIBTracer.from_model(g, st, m21_planck_sed_all, sfr_model="M21", profile=u, color_correction="planck")
    c_II_jy = _ang_jit(g, cib, structure=st, ell=_ELL_STD, hmalpha=0.7, cib_units="Jy/sr")
    c_II_all = _ang_jit(g, cib_all, structure=st, ell=_ELL_STD, hmalpha=0.7, cib_units="Jy/sr")
    npt.assert_allclose(np.asarray(c_II_jy.cl_clust), np.asarray(c_II_all.cl_clust)[3:, 3:, :], rtol=1e-14, atol=0.0)

    diag_500 = np.diag(np.asarray(c_II_jy.cl_clust)[:, :, 3])
    assert np.all(np.diff(diag_500) > 0.0) and np.all(np.asarray(c_II_jy.cl_clust) > 0.0)
    assert 500.0 < diag_500[0] < 1.5e4 and 1.0e4 < diag_500[1] < 2.0e5 and 5.0e4 < diag_500[2] < 1.5e6

    sn_gI = jnp.array([1e-3, 2e-3, 3e-3], dtype=jnp.float64)
    sn_II = jnp.array([[300.0, 50.0, 20.0], [50.0, 1200.0, 80.0], [20.0, 80.0, 3500.0]], dtype=jnp.float64)
    c_gg = _ang_jit(g, gal, structure=st, ell=_ELL_STD, hmalpha=0.7, cib_units="MJy/sr")
    c_gI_jy = _ang_jit(g, gal, cib, structure=st, ell=_ELL_STD, hmalpha=0.7, shot_noise=sn_gI, cib_units="Jy/sr")
    c_gI_mjy = _ang_jit(g, gal, cib, structure=st, ell=_ELL_STD, hmalpha=0.7, shot_noise=sn_gI, cib_units="MJy/sr")
    c_II_t = _ang_jit(g, cib, structure=st, ell=_ELL_STD, hmalpha=0.7, shot_noise=sn_II, color_correct_shot_noise=True)
    c_II_f = _ang_jit(g, cib, structure=st, ell=_ELL_STD, hmalpha=0.7, shot_noise=sn_II, color_correct_shot_noise=False)
    c_II_mjy = _ang_jit(g, cib, structure=st, ell=_ELL_STD, hmalpha=0.7, shot_noise=sn_II, cib_units="MJy/sr")
    assert (c_gg.units, c_gI_jy.units, c_gI_mjy.units, c_II_t.units, c_II_mjy.units) == ("sr", "Jy", "MJy", "Jy^2/sr", "MJy^2/sr")
    npt.assert_allclose(np.asarray(c_gI_mjy.cl_tot), 1e-6 * np.asarray(c_gI_jy.cl_tot), rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(c_II_mjy.cl_tot), 1e-12 * np.asarray(c_II_t.cl_tot), rtol=1e-14, atol=0.0)

    cc = np.array([PLANCK_CIB_COLOR_CORRECTIONS[f] for f in _NU_HFI])
    exp_diff = (np.asarray(sn_II) * (cc[:, None] * cc[None, :] - 1.0))[:, :, None] * np.ones((1, 1, len(_ELL_STD)))
    npt.assert_allclose(np.asarray(c_II_t.cl_clust), np.asarray(c_II_f.cl_clust), rtol=1e-15, atol=0.0)
    npt.assert_allclose(np.asarray(c_II_t.cl_shot - c_II_f.cl_shot), exp_diff, rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(c_II_t.cl_tot - c_II_f.cl_tot), exp_diff, rtol=1e-10, atol=0.0)

    c_obs_raw = observed_galaxy_cib_cl(g, gal, cib, ell=_ELL_STD, structure=st, hmalpha=0.7, shot_noise=sn_gI, apply_color_correction=False)
    c_obs_t = observed_galaxy_cib_cl(g, gal, cib, ell=_ELL_STD, structure=st, hmalpha=0.7, shot_noise=sn_gI, apply_color_correction=True, color_correct_shot_noise=True)
    c_obs_f = observed_galaxy_cib_cl(g, gal, cib, ell=_ELL_STD, structure=st, hmalpha=0.7, shot_noise=sn_gI, apply_color_correction=True, color_correct_shot_noise=False)
    npt.assert_allclose(np.asarray(c_obs_t.cl_tot), np.asarray(c_obs_raw.cl_tot) * cc[:, None], rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(c_obs_f.cl_tot), np.asarray(c_obs_raw.cl_clust) * cc[:, None] + np.asarray(sn_gI)[:, None], rtol=1e-14, atol=0.0)


# 4. Extended Limber limber_offset=0.5 vs 0.0: low-ell shift & high-ell convergence
def test_extended_limber_offset_shift_and_convergence(camb_env):
    """limber_offset=0.5 vs 0.0 yields significant shift at ell=10-30 and converges by ell=1000-2000."""
    g, st, _, _, gal, cib, _, _ = camb_env
    ell = jnp.array([10.0, 20.0, 30.0, 1000.0, 1500.0, 2000.0], dtype=jnp.float64)
    for label, a, b in (("gg", gal, None), ("gI", gal, cib), ("II", cib, None)):
        c05 = np.asarray(_ang_jit(g, a, b, structure=st, ell=ell, hmalpha=0.7, limber_offset=0.5).cl_clust)
        c00 = np.asarray(_ang_jit(g, a, b, structure=st, ell=ell, hmalpha=0.7, limber_offset=0.0).cl_clust)
        rel = np.abs(c05 / c00 - 1.0)
        assert float(np.max(rel[..., :3])) > 0.01, f"{label}: expected >1% low-ell shift"
        assert float(np.max(rel[..., 3:])) < 2e-3, f"{label}: expected <0.2% high-ell diff"


# 5. Magnification assembly (halofit Option ii-clean vs halo_model) & cached cl_mumu
def test_magnification_assembly_halofit_vs_halo_model_and_cache(camb_env):
    """observed_galaxy_{auto,cib}_cl exact sums, cached cl_mumu parity, low- vs high-ell comparison."""
    g, st, _, _, gal, cib, mu_hf, mu_hm = camb_env
    ell = jnp.array([30.0, 80.0, 300.0, 1000.0, 2000.0], dtype=jnp.float64)
    sn_g, sn_gI = jnp.float64(1.5e-7), jnp.array([1e-3, 2e-3, 3e-3], dtype=jnp.float64)
    for model, mu_tr, exp_dec in (("halofit", mu_hf, "mixed"), ("halo_model", mu_hm, "halo_model")):
        c_gg = _ang_jit(g, gal, structure=st, ell=ell, hmalpha=0.7)
        c_gm = _ang_jit(g, gal, mu_tr, structure=st, ell=ell, hmalpha=0.7)
        c_mm = _ang_jit(g, mu_tr, structure=st, ell=ell, hmalpha=0.7)
        c_auto = observed_galaxy_auto_cl(g, gal, ell=ell, structure=st, matter_model=model, hmalpha=0.7, shot_noise=sn_g)
        if model == "halofit":
            c_cached = observed_galaxy_auto_cl(g, gal, ell=ell, cl_mumu=c_mm, structure=st, matter_model=model, hmalpha=0.7, shot_noise=sn_g)
            npt.assert_allclose(np.asarray(c_cached.cl_tot), np.asarray(c_auto.cl_tot), rtol=1e-15, atol=0.0)
        else:
            with pytest.raises(ValueError, match="only allowed for matter_model='halofit'"):
                observed_galaxy_auto_cl(g, gal, ell=ell, cl_mumu=c_mm, structure=st, matter_model=model, hmalpha=0.7, shot_noise=sn_g)
        assert c_auto.decomposition == exp_dec
        npt.assert_allclose(np.asarray(c_auto.cl_tot), np.asarray(c_gg.cl_tot + 2.0 * c_gm.cl_tot + c_mm.cl_tot) + float(sn_g), rtol=1e-14, atol=0.0)
        c_gI = _ang_jit(g, gal, cib, structure=st, ell=ell, hmalpha=0.7, apply_color_correction=False)
        c_mI = _ang_jit(g, mu_tr, cib, structure=st, ell=ell, hmalpha=0.7, apply_color_correction=False)
        c_obs = observed_galaxy_cib_cl(g, gal, cib, ell=ell, structure=st, matter_model=model, hmalpha=0.7, shot_noise=sn_gI)
        assert c_obs.decomposition == exp_dec
        npt.assert_allclose(np.asarray(c_obs.cl_tot), (np.asarray(c_gI.cl_tot + c_mI.cl_tot) + np.asarray(sn_gI)[:, None]) * np.asarray(cib.color_correction)[:, None], rtol=1e-14, atol=0.0)

    mm_hf, mm_hm = np.asarray(_ang_jit(g, mu_hf, ell=ell).cl_clust), np.asarray(_ang_jit(g, mu_hm, structure=st, ell=ell, hmalpha=0.7).cl_clust)
    gm_hf, gm_hm = np.asarray(_ang_jit(g, gal, mu_hf, structure=st, ell=ell, hmalpha=0.7).cl_clust), np.asarray(_ang_jit(g, gal, mu_hm, structure=st, ell=ell, hmalpha=0.7).cl_clust)
    assert abs(mm_hf[0] / mm_hm[0] - 1.0) < 0.05 and abs(mm_hf[-1] / mm_hm[-1] - 1.0) > 2.0 * abs(mm_hf[0] / mm_hm[0] - 1.0)
    lo_gm, hi_gm = abs(gm_hf[0] / gm_hm[0] - 1.0), abs(gm_hf[-1] / gm_hm[-1] - 1.0)
    assert lo_gm < 0.02 and hi_gm > 2.0 * lo_gm
    mu_neg = MagnificationTracer.from_survey(g, _survey(g, mag_alpha=0.5), matter_model="halofit")
    assert np.all(np.asarray(_ang_jit(g, gal, mu_neg, structure=st, ell=ell, hmalpha=0.7).cl_clust) < 0.0) and np.all(np.asarray(_ang_jit(g, mu_neg, cib, structure=st, ell=ell, hmalpha=0.7).cl_clust) < 0.0)


# 6. Little-h invariance across all 6 spectra (C_gg, C_gI, C_II, C_gmu, C_muI, C_mumu)
def test_little_h_invariance_all_spectra(camb_grid_mnu, camb_grid_mnu_h, m21_sed_hfi):
    """Exact (<1e-11) invariance under use_little_h=True vs False for all angular spectra."""
    g_p, g_h, lh = camb_grid_mnu, camb_grid_mnu_h, math.log10(float(camb_grid_mnu.h))
    st_p, st_h, s_p, s_h = _struct_jit(g_p), _struct_jit(g_h), _survey(g_p), _survey(g_h)
    u_p, u_h = _nfw_jit(g_p, st_p), _nfw_jit(g_h, st_h)
    ep, sp = DESI_ELG_HOD_SPEC.defaults(), M21_SFR_SPEC.defaults()
    eh = {**ep, "log10Mc": ep["log10Mc"] + lh, "log10M0": ep["log10M0"] + lh, "log10M1": ep["log10M1"] + lh}
    sh = {**sp, "log10Mpeak": sp["log10Mpeak"] + lh}
    gal_p = GalaxyTracer.from_model(g_p, st_p, s_p, hod="DESI-ELG", hod_params=ep, profile=u_p)
    gal_h = GalaxyTracer.from_model(g_h, st_h, s_h, hod="DESI-ELG", hod_params=eh, profile=u_h)
    cib_p = CIBTracer.from_model(g_p, st_p, m21_sed_hfi, sfr_params=sp, profile=u_p, color_correction="planck")
    cib_h = CIBTracer.from_model(g_h, st_h, m21_sed_hfi, sfr_params=sh, profile=u_h, color_correction="planck")
    mu_p, mu_h = MagnificationTracer.from_survey(g_p, s_p, matter_model="halofit"), MagnificationTracer.from_survey(g_h, s_h, matter_model="halofit")

    for label, a_p, b_p, a_h, b_h in (
        ("gg", gal_p, None, gal_h, None), ("gI", gal_p, cib_p, gal_h, cib_h),
        ("II", cib_p, None, cib_h, None), ("gmu", gal_p, mu_p, gal_h, mu_h),
        ("muI", mu_p, cib_p, mu_h, cib_h), ("mumu", mu_p, None, mu_h, None),
    ):
        cp, ch = _ang_jit(g_p, a_p, b_p, structure=st_p, ell=_ELL_STD, hmalpha=0.7), _ang_jit(g_h, a_h, b_h, structure=st_h, ell=_ELL_STD, hmalpha=0.7)
        for comp in ("cl_1h", "cl_2h", "cl_clust"):
            npt.assert_allclose(np.asarray(getattr(ch, comp)), np.asarray(getattr(cp, comp)), rtol=1e-11, atol=0.0, err_msg=f"{label}.{comp}")


# 7. 4x4 Cauchy-Schwarz & PSD on C_ell^clust + S_cen for (g, 353, 545, 857)
def test_4x4_cauchy_schwarz_and_psd_with_central_shot_noise(camb_env):
    """Exact 4x4 PSD and Cauchy-Schwarz for C_ell^clust + S_cen (hmalpha=1, undamped, lin_logk)."""
    g, st, _, _, gal, cib, _, _ = camb_env
    kw = dict(ell=_ELL_STD, hmalpha=1.0, one_halo_damping=False, interp_mode="lin_logk", apply_color_correction=True)
    c_gg = np.asarray(_ang_jit(g, gal, structure=st, **kw).cl_clust)
    c_gI = np.asarray(_ang_jit(g, gal, cib, structure=st, include_cross_cen_cen=True, **kw).cl_clust)
    c_II = np.asarray(_ang_jit(g, cib, structure=st, **kw).cl_clust)

    lmh, hmf, z, geom = np.asarray(g.log10Mh), np.asarray(g.hmf_grid), np.asarray(g.z), np.asarray(g.geom_factor)
    wc_g, wc_I, cc = np.asarray(gal.halo_kernel.w_cen[0]), np.asarray(cib.halo_kernel.w_cen), np.asarray(cib.color_correction)
    s_gg = float(simpson(geom * (np.asarray(gal.W_g) ** 2) * simpson(hmf * wc_g**2, x=lmh, axis=0), x=z))
    s_II = (cc[:, None] * cc[None, :]) * np.array([
        [simpson(geom * np.asarray(cib.W_cib[i] * cib.W_cib[j]) * simpson(hmf * wc_I[i] * wc_I[j], x=lmh, axis=0), x=z) for j in range(3)]
        for i in range(3)
    ])
    for i_ell in range(len(_ELL_STD)):
        M = np.zeros((4, 4), dtype=np.float64)
        M[0, 0], M[0, 1:], M[1:, 0], M[1:, 1:] = c_gg[i_ell] + s_gg, c_gI[:, i_ell], c_gI[:, i_ell], c_II[:, :, i_ell] + s_II
        npt.assert_allclose(M, M.T, rtol=1e-13, atol=0.0)
        d = np.diag(M)
        assert np.all(d > 0.0)
        corr = M / np.sqrt(d[:, None] * d[None, :])
        assert np.all(np.abs(corr - np.eye(4)) <= 1.0 + 1e-12)
        assert float(np.min(np.linalg.eigvalsh(corr))) >= -1e-12, f"Non-PSD at ell={float(_ELL_STD[i_ell])}"


# 8. AD: jax.grad & jax.jvp vs central FD (log10Mpeak, mag_alpha, hmalpha, shot_noise, grid.chi)
def test_ad_grad_jvp_params_and_dynamic_chi(synthetic_grid, m21_sed_hfi):
    """jax.grad & jax.jvp match central FD for CIB, mag_alpha, hmalpha, shot_noise & grid.chi."""
    g, st = synthetic_grid, _struct_stub(synthetic_grid)
    u = jnp.broadcast_to(jnp.linspace(1.0, 0.25, g.Nk)[:, None, None], (g.Nk, g.NMh, g.Nz))
    ell, w_ell, sp0 = jnp.array([40.0, 150.0, 400.0]), jnp.array([0.7, 1.3, 0.9]), M21_SFR_SPEC.defaults()
    gal0 = GalaxyTracer.from_model(g, st, _survey(g), hod="DESI-ELG", profile=u)
    cib0 = CIBTracer.from_model(g, st, m21_sed_hfi, sfr_params=sp0, profile=u, color_correction="planck")
    g_nl = g.with_overrides(pk_nl_grid=jnp.full((g.Nk, g.Nz), 5.0))
    p_pl = 3.0 * (g.k[:, None] ** (-1.4)) * ((1.0 + g.z[None, :]) ** 0.5)
    pk_pl = _wrap_pk3d(0.3 * p_pl[None, None], 0.7 * p_pl[None, None], p_pl[None, None], a="g", b="g", is_auto=True, na=1, nb=1)

    _assert_grad_jvp_fd(lambda mp: jnp.sum(w_ell[None, None, :] * angular_power_spectrum(g, CIBTracer.from_model(g, st, m21_sed_hfi, sfr_params={**sp0, "log10Mpeak": mp}, profile=u, color_correction="planck"), structure=st, ell=ell, hmalpha=0.7).cl_tot), float(sp0["log10Mpeak"]), label="log10Mpeak")
    _assert_grad_jvp_fd(lambda a: jnp.sum(w_ell * observed_galaxy_auto_cl(g_nl, GalaxyTracer.from_model(g_nl, st, _survey(g_nl, mag_alpha=1.8), hod="DESI-ELG", mag_alpha=a, profile=u), ell=ell, structure=st, matter_model="halofit", hmalpha=0.7).cl_tot), 1.8, label="mag_alpha")
    _assert_grad_jvp_fd(lambda a: jnp.sum(w_ell * angular_power_spectrum(g, gal0, structure=st, ell=ell, hmalpha=a).cl_tot), 0.7, label="hmalpha=0.7")
    _assert_grad_jvp_fd(lambda a: jnp.sum(w_ell * angular_power_spectrum(g, gal0, structure=st, ell=ell, hmalpha=a).cl_tot), 1.0, label="hmalpha=1.0")
    # Exact analytic d/ds (avoids float64 cancellation vs synthetic cl_clust ~ 1e10).
    sn_c = jnp.array([[1.0, 0.2, 0.1], [0.2, 2.0, 0.3], [0.1, 0.3, 3.0]])
    def f_sn(s):
        return jnp.sum(w_ell[None, None, :] * angular_power_spectrum(g, cib0, structure=st, ell=ell, hmalpha=0.7, shot_noise=s * sn_c).cl_tot)
    d_sn_exact = float(jnp.sum(w_ell)) * float(np.sum((np.asarray(cib0.color_correction)[:, None] * np.asarray(cib0.color_correction)[None, :]) * np.asarray(sn_c)))
    npt.assert_allclose(float(jax.jit(jax.grad(f_sn))(150.0)), d_sn_exact, rtol=1e-12, atol=0.0)
    npt.assert_allclose(float(jax.jit(lambda x: jax.jvp(f_sn, (x,), (jnp.float64(1.0),))[1])(150.0)), d_sn_exact, rtol=1e-12, atol=0.0)
    ell_k = jnp.array([g.k[4] * g.chi[5] - 0.5, g.k[-1] * g.chi[5] - 0.5])
    w_one = _stub(g, jnp.zeros((g.Nz,), jnp.float64).at[5].set(1.0), "t")
    for mode in ("log_log", "lin_k"):
        gp = np.asarray(jax.jit(jax.grad(lambda p: jnp.sum(limber_project(g, _wrap_pk3d(0.3 * p, 0.7 * p, p, a="t", b="t", is_auto=True, na=1, nb=1), w_one, ell=ell_k, interp_mode=mode, oob_policy="clamp", squeeze=True).cl_tot)))(p_pl[None, None]))
        assert np.all(np.isfinite(gp)) and gp[0, 0, 4, 5] > 0.0 and gp[0, 0, -1, 5] > 0.0
    _assert_grad_jvp_fd(lambda s: jnp.sum(w_ell * limber_project(g.with_overrides(chi=g.chi * s), pk_pl, gal0, weights=precompute_limber_weights(g.with_overrides(chi=g.chi * s), ell, interp_mode="log_log"), oob_policy="clamp").cl_tot), 1.0, label="chi(log_log)")
    _assert_grad_jvp_fd(lambda s: jnp.sum(w_ell * limber_project(g.with_overrides(chi=g.chi * s), pk_pl, gal0, weights=precompute_limber_weights(g.with_overrides(chi=g.chi * s), ell, interp_mode="lin_k"), oob_policy="clamp").cl_tot), 1.0, label="chi(lin_k)")


# 9. Extreme 1e+-200 log_log safety, p_1h=0 (nonlinear_field) & narrow-Gaussian zero-support tails
def test_extreme_magnitudes_and_zero_support_tails(synthetic_grid, m21_sed_hfi):
    """Overflow/underflow-safe 1e+-200 log_log, p_1h=0 nonlinear_field & zero-support n(z) tails."""
    g, st = synthetic_grid, _struct_stub(synthetic_grid)
    k_mid, w_one = float(np.sqrt(float(g.k[4]) * float(g.k[5]))), _stub(g, jnp.zeros((g.Nz,), jnp.float64).at[5].set(1.0), "t")
    ell_mid = jnp.array([k_mid * float(g.chi[5]) - 0.5], dtype=jnp.float64)
    for scale in (1e200, 1e-200):
        pk_row = jnp.full((g.Nk, g.Nz), scale, dtype=jnp.float64).at[5, :].set(4.0 * scale)
        val = float(_limber_jit(g, _wrap_pk3d(0.5 * pk_row[None, None], 0.5 * pk_row[None, None], pk_row[None, None], a="t", b="t", is_auto=True, na=1, nb=1), w_one, ell=ell_mid, interp_mode="log_log", squeeze=True).cl_tot[0])
        assert math.isfinite(val)
        npt.assert_allclose(val, float(g.w_z[5] * g.geom_factor[5]) * (2.0 * scale), rtol=1e-13, atol=0.0)
    w_ov = _stub(g, jnp.zeros((g.Nz,), jnp.float64).at[5].set(1.0 / math.sqrt(float(g.w_z[5] * g.geom_factor[5]))), "t")
    pk_ov = _wrap_pk3d(jnp.full((1, 1, g.Nk, g.Nz), 5e307), jnp.full((1, 1, g.Nk, g.Nz), 5e307), jnp.full((1, 1, g.Nk, g.Nz), 1e308), a="t", b="t", is_auto=True, na=1, nb=1)
    assert bool(jnp.isnan(_limber_jit(g, pk_ov, w_ov, ell=ell_mid, shot_noise=1e308, squeeze=True).cl_tot[0]))

    g_nl = g.with_overrides(pk_nl_grid=jnp.full((g.Nk, g.Nz), 6.0))
    surv_nar, u_c, ell = _survey(g_nl, z0=0.7, sig=0.05), jnp.full((g.Nk, g.NMh, g.Nz), 0.7), jnp.array([80.0, 250.0])
    assert np.all(np.asarray(angular_power_spectrum(g_nl, MagnificationTracer.from_survey(g_nl, surv_nar, matter_model="halofit"), ell=ell).cl_1h) == 0.0)

    def _loss(a, mp):
        gal = GalaxyTracer.from_model(g_nl, st, surv_nar, hod="DESI-ELG", profile=u_c)
        mu = MagnificationTracer.from_survey(g_nl, surv_nar, matter_model="halofit")
        c = CIBTracer.from_model(g_nl, st, m21_sed_hfi, sfr_params={**M21_SFR_SPEC.defaults(), "log10Mpeak": mp}, profile=u_c)
        return jnp.sum(angular_power_spectrum(g_nl, mu, ell=ell).cl_tot) + jnp.sum(angular_power_spectrum(g_nl, gal, mu, structure=st, ell=ell, hmalpha=a).cl_tot) + jnp.sum(angular_power_spectrum(g_nl, gal, c, structure=st, ell=ell, hmalpha=a).cl_tot)

    val, grads = jax.jit(jax.value_and_grad(_loss, (0, 1)))(jnp.float64(0.7), jnp.float64(M21_SFR_SPEC.defaults()["log10Mpeak"]))
    assert math.isfinite(float(val)) and all(math.isfinite(float(x)) for x in grads)


# 10. NaN sibling VJP isolation across p_4d, ell, chi, W, and shot_noise
def test_nan_sibling_vjp_isolation(synthetic_grid):
    """NaN in one slice stays localized with zero reverse-mode VJP leakage across all inputs."""
    g, ell_c = synthetic_grid, jnp.array([60.0, 150.0, 350.0], dtype=jnp.float64)
    w_c, sn_c = jnp.linspace(0.5, 1.5, g.Nz, dtype=jnp.float64), jnp.array([10.0, 20.0, 30.0], dtype=jnp.float64)
    p_c = jnp.broadcast_to((2.0 + 0.1 * jnp.arange(g.Nk, dtype=jnp.float64))[:, None] * (1.0 + 0.05 * jnp.arange(g.Nz, dtype=jnp.float64))[None, :], (1, 1, g.Nk, g.Nz))
    tr_c, pk_c = _stub(g, w_c, "t"), _wrap_pk3d(0.4 * p_c, 0.6 * p_c, p_c, a="t", b="t", is_auto=True, na=1, nb=1)

    bad_k = int(np.searchsorted(np.asarray(g.k), float((ell_c[2] + 0.5) / g.chi[2])))
    _assert_isolated(lambda p: jnp.sum(jnp.delete(limber_project(g, _wrap_pk3d(0.4 * p, 0.6 * p, p, a="t", b="t", is_auto=True, na=1, nb=1), tr_c, ell=ell_c, squeeze=True).cl_tot, 2)), p_c, p_c.at[0, 0, bad_k, 2].set(jnp.nan), (0, 0, bad_k, 2), "p_4d")
    _assert_isolated(lambda e: jnp.sum(jnp.delete(limber_project(g, pk_c, tr_c, ell=e, squeeze=True).cl_tot, 1)), ell_c, ell_c.at[1].set(jnp.nan), 1, "ell")
    w2_c = jnp.stack([w_c, 0.8 * w_c], axis=0)
    k2 = TracerHaloKernel(kind="nonlinear_field", pk_nl=jnp.ones((g.Nk, g.Nz), jnp.float64))
    pk2 = _wrap_pk3d(jnp.broadcast_to(0.4 * p_c, (2, 1, g.Nk, g.Nz)), jnp.broadcast_to(0.6 * p_c, (2, 1, g.Nk, g.Nz)), jnp.broadcast_to(p_c, (2, 1, g.Nk, g.Nz)), a="t2", b="t", is_auto=False, na=2, nb=1)
    _assert_isolated(lambda w: jnp.sum(limber_project(g, pk2, _StubTracer(W_2d=w, halo_kernel=k2, name="t2", n_channels=2, is_multichannel=True), tr_c, ell=ell_c, squeeze=True).cl_tot[1]), w2_c, w2_c.at[0, 4].set(jnp.nan), (0, slice(None)), "W")
    _assert_isolated(lambda s: jnp.sum(jnp.delete(limber_project(g, pk_c, tr_c, ell=ell_c, shot_noise=s, squeeze=True).cl_tot, 1)), sn_c, sn_c.at[1].set(jnp.nan), 1, "shot_noise")
    _assert_isolated(lambda ch: jnp.sum(limber_project(g.with_overrides(chi=ch), pk_c, _stub(g, w_c.at[3].set(0.0), "t"), ell=ell_c, oob_policy="clamp", squeeze=True).cl_tot), g.chi, g.chi.at[3].set(jnp.nan), 3, "chi (zero W)")
