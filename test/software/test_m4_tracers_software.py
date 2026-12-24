"""Software unit tests for Milestone 4, Unit 2: pure-JAX Tracers & CAMB pk_nl."""

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB import tracers
from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import HaloStructure, compute_halo_structure
from galCIB.physics.cib.emissivity import CIBEmissivity
from galCIB.physics.cib.sed import BandpassSet
from galCIB.physics.cib.sfr import SFR_REGISTRY
from galCIB.physics.galaxy.models import HOD_REGISTRY, HODOccupation
from galCIB.tracers import (
    PLANCK_CIB_COLOR_CORRECTIONS, VALID_MATTER_MODELS, VALID_TRACER_KINDS,
    CIBTracer, CMBLensingTracer, GalaxySurvey, GalaxyTracer,
    MagnificationTracer, Tracer, TracerHaloKernel,
    planck_color_corrections, tracer_one_halo_auto_power, tracer_two_halo_integral,
)
from galCIB.tracers import surveys as _surveys_mod
from galCIB.tracers import windows as _windows_mod

_ac, _eq, _F64 = np.testing.assert_allclose, np.testing.assert_array_equal, jnp.float64
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Module-level JIT / vmap helpers (avoid repeated XLA compilations across tests).
_JIT_I2H = jax.jit(tracer_two_halo_integral)
_JIT_P1H = jax.jit(tracer_one_halo_auto_power)
_JIT_G_BUILD = jax.jit(lambda g, s, o, u: GalaxyTracer.from_occupation(g, s, o, u, normalize_to_dndz=True))
_JIT_C_BUILD = jax.jit(lambda g, e, u: CIBTracer.from_emissivity(g, e, u, color_correction="planck"))
_JIT_M_HM = jax.jit(lambda g, st, w: MagnificationTracer.from_window(g, w, structure=st, matter_model="halo_model"))
_JIT_M_HF = jax.jit(lambda g, w: MagnificationTracer.from_window(g, w, matter_model="halofit"))
_JIT_K_HM = jax.jit(lambda g, st: CMBLensingTracer.from_grid(g, structure=st, matter_model="halo_model"))
_JIT_K_HF = jax.jit(lambda g: CMBLensingTracer.from_grid(g, matter_model="halofit"))
_VMAP_G_I2H = jax.jit(jax.vmap(lambda g, st, s, o, u: tracer_two_halo_integral(g, st, GalaxyTracer.from_occupation(g, s, o, u, normalize_to_dndz=True)), in_axes=(None, None, None, 0, None)))
_VMAP_C_P1H = jax.jit(jax.vmap(lambda g, e, u: tracer_one_halo_auto_power(g, CIBTracer.from_emissivity(g, e, u)), in_axes=(None, 0, None)))
_VMAP_M_I2H = jax.jit(jax.vmap(lambda g, st, w: tracer_two_halo_integral(g, st, MagnificationTracer.from_window(g, w, structure=st, matter_model="halo_model")), in_axes=(None, None, 0)))
_VMAP_K_PKNL = jax.jit(jax.vmap(lambda g, pk: CMBLensingTracer.from_grid(g, matter_model="halofit", pk_nl=pk).halo_kernel.pk_nl, in_axes=(None, 0)))

_GKEYS = (
    "z", "k", "Mh", "chi", "Hz", "H0", "Om0", "Ode0", "Ob_z", "Om_z", "Ocb0", "Ocb_z",
    "Onu0", "Onu_z", "mnu", "rho_crit", "mean_density0", "mean_cb_density0", "pk_grid",
    "pk_cb_grid", "dlnpk_dlnk", "hmf_grid", "use_little_h", "c_km_s", "chi_star", "Ok0", "pk_nl_grid",
)


def _gkw(g: CosmologyGrid, **ovr) -> dict: return {k: ovr.get(k, getattr(g, k)) for k in _GKEYS}
def _hf(g: CosmologyGrid, *, to_h: bool, H0: float | None = None) -> dict:
    f = ((float(g.H0) if H0 is None else H0) / 100.0) if to_h else 1.0 / float(g.h)
    out = dict(use_little_h=to_h, k=g.k / f, Mh=g.Mh * f, chi=g.chi * f, pk_grid=g.pk_grid * f**3, pk_cb_grid=g.pk_cb_grid * f**3, hmf_grid=g.hmf_grid / f**3)
    return {**out, "H0": H0} if H0 is not None else out
def _cap(fn):
    with warnings.catch_warnings(record=True) as rec:
        return warnings.simplefilter("always") or (fn(), [w for w in rec if issubclass(w.category, UserWarning)])
def _raises(exc, cases) -> None:
    for fn, pat in cases:
        with pytest.raises(exc, match=pat):
            fn()
def _make_u_sat(g: CosmologyGrid) -> jnp.ndarray:
    return 1.0 / (1.0 + (g.k[:, None, None] / 5.0) ** 2 + 0.0 * g.Mh[None, :, None] + 0.0 * g.z[None, None, :])
def _make_survey(g: CosmologyGrid, *, with_dndz: bool = True, with_alpha: bool = True, name: str = "elg") -> GalaxySurvey:
    pz, alpha = jnp.exp(-0.5 * ((g.z - 1.2) / 0.45) ** 2), (jnp.full(g.Nz, 1.8) if with_alpha else None)
    return GalaxySurvey.from_grid(g, dndz_per_deg2=250.0 * pz, mag_alpha=alpha, name=name) if with_dndz else GalaxySurvey.from_grid(g, pz=pz, mag_alpha=alpha, name=name)
def _make_occ(g: CosmologyGrid, *, strict: bool = True, scale: float = 1.0) -> HODOccupation:
    ncen = jnp.clip(scale * 0.1 * jnp.exp(-0.5 * ((g.log10Mh - 12.0) / 0.6) ** 2), 0.0, 1.0)
    nsat_cond = scale * 0.3 * jnp.maximum(0.0, g.Mh / 1e13) ** 0.7
    nsat, ones_z = (ncen * nsat_cond if strict else nsat_cond), jnp.ones((1, g.Nz), dtype=_F64)
    return HODOccupation(ncen=ncen[:, None] * ones_z, nsat=nsat[:, None] * ones_z, nsat_cond=nsat_cond[:, None] * ones_z, strict_conformity=strict)
def _make_emissivity(g: CosmologyGrid, freqs: tuple[float, ...] = (353.0, 545.0), scale: float = 1.0) -> CIBEmissivity:
    n_nu, n_m, n_z = len(freqs), g.NMh, g.Nz
    dj_c = scale * jnp.arange(1, n_nu + 1, dtype=_F64)[:, None, None] * jnp.exp(-0.5 * ((g.log10Mh - 12.2) / 0.8) ** 2)[None, :, None] * (1.0 + 0.1 * g.z)[None, None, :]
    sfr = jnp.ones((n_m, n_z), dtype=_F64)
    return CIBEmissivity(dj_cen=dj_c, dj_sub=0.25 * dj_c, snu=jnp.ones((n_nu, n_z), dtype=_F64), sfr_cen=sfr, sfr_sub=0.25 * sfr, ncen_ir=sfr, nu_eff_ghz=freqs, kennicutt_k=1e-10, use_little_h=g.use_little_h)
@pytest.fixture(scope="module")
def lens_grid(synthetic_grid: CosmologyGrid) -> CosmologyGrid:
    return CosmologyGrid.from_arrays(**_gkw(synthetic_grid, chi_star=13870.5, pk_nl_grid=synthetic_grid.pk_grid * (1.0 + 0.25 * (synthetic_grid.k[:, None] / synthetic_grid.k.max()))))
@pytest.fixture(scope="module")
def halo_struct(lens_grid: CosmologyGrid) -> HaloStructure: return compute_halo_structure(lens_grid)


# 1. Public exports, lazy re-exports & package hygiene
def test_exports_lazy_reexports_and_hygiene() -> None:
    expected = {
        "PLANCK_CIB_COLOR_CORRECTIONS", "CIBTracer", "CMBLensingTracer", "GalaxySurvey",
        "GalaxyTracer", "GalaxyWindows", "MagnificationTracer", "Tracer", "TracerHaloKernel",
        "galaxy_windows", "planck_color_corrections", "tracer_one_halo_auto_power", "tracer_two_halo_integral",
    }
    assert expected.issubset(tracers.__all__) and expected.issubset(galCIB.__all__)
    assert all(getattr(galCIB, n) is getattr(tracers, n) for n in expected)
    assert VALID_TRACER_KINDS == ("discrete", "continuous", "nonlinear_field")
    assert VALID_MATTER_MODELS == ("halo_model", "halofit")
    for name in ("GalaxySurvey", "GalaxyWindows", "galaxy_windows"):
        assert getattr(_windows_mod, name) is getattr(_surveys_mod, name)
        assert name in _windows_mod.__all__ and name in dir(_windows_mod)
    with pytest.raises(AttributeError, match="no attribute"):
        _ = getattr(_windows_mod, "nonexistent_m4_attr")
    py_files = sorted((_REPO_ROOT / "src" / "galCIB" / "tracers").rglob("*.py")) + [
        _REPO_ROOT / "src" / "galCIB" / "cosmology" / "cosmology.py",
        _REPO_ROOT / "src" / "galCIB" / "cosmology" / "grid.py",
    ]
    bad_jax, abs_re = ("jax._src", "jax.experimental", "jax.extend"), re.compile(r"(/global/|/pscratch/|/Users/|/home/)")
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        assert not abs_re.search(src), f"Hardcoded path in {p.name}"
        for node in ast.walk(ast.parse(src, filename=str(p))):
            mods = [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else ([a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for m in mods:
                assert m != "galCIB" and not m.startswith("galCIB."), f"Absolute import {m} in {p.name}:{node.lineno}"
                assert not m.startswith(bad_jax), f"Unstable JAX import {m} in {p.name}:{node.lineno}"


# 2. Cosmology pk_nl_grid, lazy compute_pk_nl, validation & immutability
def test_cosmology_pk_nl_and_immutability(tmp_path: Path) -> None:
    zs, ks, mh = np.linspace(0.1, 1.5, 5), np.logspace(-2, 0.5, 8), np.logspace(11, 14, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c_lin = Cosmology(zs, ks, mh, use_little_h=False, camb_kmax=5.0, compute_pk_nl=False)
        c_nl_init = Cosmology(zs, ks, mh, use_little_h=False, camb_kmax=5.0)
        c_nl_h = Cosmology(zs, ks / c_lin.h, mh * c_lin.h, use_little_h=True, camb_kmax=5.0)
    assert c_lin.pk_nl_grid is None and c_lin.get_pk_nl_grid() is None and c_lin.halofit_version == "mead2020"
    res_ref, pars_ref, scale_ref = c_lin.camb_results, c_lin.camb_params, c_lin.camb_pk_scale
    pk_lin_ref, nl_mode_ref = c_lin.pk_grid.copy(), c_lin.camb_params.NonLinear
    _raises(TypeError, [(lambda: Cosmology(zs, ks, mh, compute_pk_nl=1), r"must be a bool")])  # type: ignore[arg-type]
    _raises(ValueError, [
        (lambda: Cosmology(zs, ks, mh, halofit_version="not_a_model"), r"Unknown halofit_version"),
        (lambda: c_lin.compute_pk_nl(halofit_version="not_a_model"), r"Unknown halofit_version"),
    ])
    c_lin.save_grids(str(tmp_path / "lin.npz"))
    assert Cosmology.load_grids(str(tmp_path / "lin.npz")).pk_nl_grid is None
    pk_nl_lazy = c_lin.compute_pk_nl(halofit_version="mead2020")
    assert pk_nl_lazy.shape == (len(ks), len(zs)) and pk_nl_lazy.dtype == np.float64
    assert np.all(np.isfinite(pk_nl_lazy)) and np.all(pk_nl_lazy > 0.0) and c_lin.get_pk_nl_grid() is pk_nl_lazy
    c_lin.save_grids(str(tmp_path / "nl.npz"))
    loaded_nl = Cosmology.load_grids(str(tmp_path / "nl.npz"))
    assert loaded_nl.pk_nl_grid is not None and loaded_nl.halofit_version == "mead2020"
    _eq(loaded_nl.pk_nl_grid, pk_nl_lazy)
    _ac(pk_nl_lazy, c_nl_init.pk_nl_grid, rtol=1e-13)
    assert c_lin.camb_results is res_ref and c_lin.camb_params is pars_ref
    assert c_lin.camb_pk_scale == scale_ref and c_lin.camb_params.NonLinear == nl_mode_ref
    _eq(c_lin.pk_grid, pk_lin_ref)
    _ac(c_nl_h.pk_nl_grid, c_nl_init.pk_nl_grid * (c_lin.h**3), rtol=1e-12)
    g_h = c_nl_h.to_jax_grid()
    assert g_h.pk_nl_mpc3 is not None
    _ac(g_h.pk_nl_mpc3, c_nl_init.pk_nl_grid, rtol=1e-12)


# 3. CosmologyGrid.pk_nl_grid overrides, h-rescaling & 31-child pytree
def test_cosmology_grid_pk_nl_overrides_and_pytree(synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid) -> None:
    assert synthetic_grid.pk_nl_grid is None and synthetic_grid.pk_nl_mpc3 is None
    ch0, aux0 = synthetic_grid.tree_flatten()
    assert len(ch0) == 31 and ch0[30] is None and len(jax.tree_util.tree_leaves(synthetic_grid)) == 29
    assert CosmologyGrid.tree_unflatten(aux0, ch0).pk_nl_grid is None
    pk_nl = 2.0 * synthetic_grid.pk_grid
    g = CosmologyGrid.from_arrays(**_gkw(synthetic_grid, pk_nl_grid=pk_nl))
    assert g.pk_nl_mpc3 is not None and g.pk_nl_mpc3.dtype == _F64
    _eq(g.pk_nl_mpc3, pk_nl)
    g_h, ws_h = _cap(lambda: g.with_overrides(**_hf(g, to_h=True)))
    assert not any("stale pk_nl_grid" in str(w.message) for w in ws_h)
    g_h70, ws_h70 = _cap(lambda: g.with_overrides(**_hf(g, to_h=True, H0=70.0)))
    assert g_h70.pk_nl_grid is None and any("stale pk_nl_grid" in str(w.message) for w in ws_h70)
    g_pk2, ws_pk2 = _cap(lambda: g.with_overrides(pk_grid=2.0 * g.pk_grid))
    assert g_pk2.pk_nl_grid is None and any("stale pk_nl_grid" in str(w.message) for w in ws_pk2)
    g_k3, ws_k3 = _cap(lambda: g.with_overrides(k=g.k[:3], pk_grid=g.pk_grid[:3], pk_cb_grid=g.pk_cb_grid[:3], dlnpk_dlnk=g.dlnpk_dlnk[:3]))
    assert g_k3.pk_nl_grid is None and any("stale pk_nl_grid" in str(w.message) for w in ws_k3)
    _ac(g_h.pk_nl_grid, pk_nl * float(g.h) ** 3, rtol=1e-14)
    _ac(g_h.pk_nl_mpc3, pk_nl, rtol=1e-14)
    _ac(g_h.with_overrides(**_hf(g_h, to_h=False)).pk_nl_grid, pk_nl, rtol=1e-14)
    with pytest.raises(ValueError, match="pk_nl_grid"):
        CMBLensingTracer.from_grid(g_pk2.with_overrides(chi_star=13870.5), matter_model="halofit")
    ch, aux = g.tree_flatten()
    assert len(ch) == 31 and ch[30] is not None and len(jax.tree_util.tree_leaves(g)) == 30
    _eq(CosmologyGrid.tree_unflatten(aux, ch).pk_nl_grid, pk_nl)
    assert len(CosmologyGrid.tree_unflatten(aux, tuple(object() for _ in range(31))).tree_flatten()[0]) == 31
    _raises(ValueError, [
        (lambda: CosmologyGrid.from_arrays(**_gkw(synthetic_grid, pk_nl_grid=pk_nl[:3])), r"expected shape"),
        (lambda: CosmologyGrid.from_arrays(**_gkw(synthetic_grid, pk_nl_grid=jnp.zeros_like(pk_nl))), r"strictly positive"),
        (lambda: CosmologyGrid.from_arrays(**_gkw(synthetic_grid, pk_nl_grid=pk_nl.at[0, 0].set(-1.0))), r"strictly positive"),
        (lambda: CosmologyGrid.from_arrays(**_gkw(synthetic_grid, pk_nl_grid=pk_nl.at[0, 0].set(jnp.nan))), r"finite"),
        (lambda: CosmologyGrid.from_arrays(**_gkw(synthetic_grid_h, pk_nl_grid=jnp.ones((2, 2)))), r"expected shape"),
    ])


# 4. TracerHaloKernel invariants, error paths & pytree round-trip
def test_tracer_halo_kernel_contracts_and_pytree() -> None:
    wc, ws, us = jnp.ones((2, 4, 3), dtype=_F64), 0.5 * jnp.ones((2, 4, 3), dtype=_F64), jnp.ones((5, 4, 3), dtype=_F64)
    k_disc = TracerHaloKernel(kind="discrete", w_cen=wc, w_sat=ws, u_sat=us, structure_use_cb=True)
    k_disc1 = TracerHaloKernel(kind="discrete", w_cen=wc[:1], w_sat=ws[:1], u_sat=us, w_cs_1h=wc[:1], w_ss_1h=ws[:1])
    k_cont = TracerHaloKernel(kind="continuous", u_cont=jnp.ones((1, 5, 4, 3), dtype=_F64), i2h_counterterm=jnp.zeros((1, 3), dtype=_F64), structure_use_cb=False)
    k_nl = TracerHaloKernel(kind="nonlinear_field", pk_nl=jnp.ones((5, 3), dtype=_F64))
    assert (k_disc.n_channels, k_disc1.n_channels, k_cont.n_channels, k_nl.n_channels) == (2, 1, 1, 1)
    _raises(TypeError, [(lambda: TracerHaloKernel(kind="nonlinear_field", pk_nl=jnp.ones((5, 3)), structure_use_cb=1), r"structure_use_cb must be a bool")])  # type: ignore[arg-type]
    _raises(ValueError, [
        (lambda: TracerHaloKernel(kind="bogus"), r"kind must be one of"),
        (lambda: TracerHaloKernel(kind="discrete", w_cen=wc, w_sat=ws), r"requires w_cen"),
        (lambda: TracerHaloKernel(kind="discrete", w_cen=wc, w_sat=ws, u_sat=us, pk_nl=jnp.ones((5, 3))), r"cannot set"),
        (lambda: TracerHaloKernel(kind="discrete", w_cen=wc[0], w_sat=ws[0], u_sat=us), r"must be 3D"),
        (lambda: TracerHaloKernel(kind="discrete", w_cen=wc, w_sat=ws, u_sat=us[:, :2, :]), r"u_sat must have shape"),
        (lambda: TracerHaloKernel(kind="discrete", w_cen=wc[:1], w_sat=ws[:1], u_sat=us, w_cs_1h=wc[:1]), r"both be provided"),
        (lambda: TracerHaloKernel(kind="discrete", w_cen=wc, w_sat=ws, u_sat=us, w_cs_1h=wc, w_ss_1h=ws), r"Nch=1"),
        (lambda: TracerHaloKernel(kind="discrete", w_cen=wc[:1], w_sat=ws[:1], u_sat=us, w_cs_1h=wc, w_ss_1h=ws[:1]), r"must match w_cen shape"),
        (lambda: TracerHaloKernel(kind="continuous"), r"requires u_cont"),
        (lambda: TracerHaloKernel(kind="continuous", u_cont=jnp.ones((1, 5, 4, 3)), w_cen=wc[:1]), r"cannot set"),
        (lambda: TracerHaloKernel(kind="continuous", u_cont=jnp.ones((5, 4, 3))), r"must be 4D"),
        (lambda: TracerHaloKernel(kind="continuous", u_cont=jnp.ones((1, 5, 4, 3)), i2h_counterterm=jnp.zeros((2, 3))), r"i2h_counterterm"),
        (lambda: TracerHaloKernel(kind="nonlinear_field"), r"requires pk_nl"),
        (lambda: TracerHaloKernel(kind="nonlinear_field", pk_nl=jnp.ones((5, 3)), u_cont=jnp.ones((1, 5, 4, 3))), r"only accepts pk_nl"),
        (lambda: TracerHaloKernel(kind="nonlinear_field", pk_nl=jnp.ones((5,))), r"must be 2D"),
    ])
    for k in (k_disc, k_disc1, k_cont, k_nl):
        ch, aux = k.tree_flatten()
        assert len(ch) == 8 and aux == (k.kind, k.structure_use_cb)
        assert TracerHaloKernel.tree_unflatten(aux, tuple(object() for _ in range(8))).kind == k.kind
        sd = jax.eval_shape(lambda x: x, k)
        assert sd.kind == k.kind and sd.n_channels == k.n_channels and sd.structure_use_cb == k.structure_use_cb


# 5. GalaxyTracer contracts, normalization modes & magnification pairing
def test_galaxy_tracer_contracts_and_normalization(lens_grid: CosmologyGrid, halo_struct: HaloStructure) -> None:
    g, st = lens_grid, halo_struct
    surv, surv_pz, surv_nomag = _make_survey(g), _make_survey(g, with_dndz=False), _make_survey(g, with_alpha=False)
    occ_s, occ_i, u = _make_occ(g, strict=True), _make_occ(g, strict=False), _make_u_sat(g)
    tr = GalaxyTracer.from_occupation(g, surv, occ_s, u)
    assert isinstance(tr, Tracer)
    assert (tr.kind, tr.n_channels, tr.is_multichannel, tr.strict_conformity, tr.has_magnification) == ("discrete", 1, False, True, True)
    assert tr.color_correction is None and tr.color_correct_shot_noise is False and tr.shot_noise is None
    assert tr.W.shape == (g.Nz,) and tr.W_2d.shape == (1, g.Nz) and tr.W.dtype == _F64
    _eq(tr.W_2d[0], tr.W)
    _ac(tr.nbar_g, GalaxyTracer.from_occupation(g, surv, occ_s, u, normalize_to_dndz=True).nbar_g, rtol=1e-14)
    assert not np.allclose(tr.nbar_g, GalaxyTracer.from_occupation(g, surv, occ_s, u, normalize_to_dndz=False).nbar_g)
    _, ws_s = _cap(lambda: GalaxyTracer.from_occupation(g, surv_pz, occ_s, u))
    _, ws_i = _cap(lambda: GalaxyTracer.from_occupation(g, surv_pz, occ_i, u))
    assert any("skipping automatic HOD density normalization" in str(w.message) for w in ws_s)
    assert not any("skipping automatic HOD density normalization" in str(w.message) for w in ws_i)
    with pytest.raises(ValueError, match="dndz_per_deg2"):
        GalaxyTracer.from_occupation(g, surv_pz, occ_s, u, normalize_to_dndz=True)
    tr_mod = GalaxyTracer.from_model(g, st, surv, hod="DESI-ELG", profile="nfw", shot_noise=12.5)
    assert isinstance(tr_mod, Tracer) and tr_mod.use_cb is st.use_cb and tr_mod.shot_noise is not None
    assert tr_mod.shot_noise.shape == () and tr_mod.shot_noise.dtype == _F64
    assert tr_mod.u_sat is tr_mod.halo_kernel.u_sat and len(tr_mod.tree_flatten()[0]) == 6
    mu_tr = tr.magnification_tracer(g)
    assert isinstance(mu_tr, MagnificationTracer) and mu_tr.name == f"{tr.name}_mu" and mu_tr.matter_model == "halofit"
    _eq(mu_tr.W_mu, tr.W_mu)
    tr_nomag = GalaxyTracer.from_occupation(g, surv_nomag, occ_s, u)
    assert not tr_nomag.has_magnification
    with pytest.raises(ValueError, match="no magnification kernel W_mu"):
        tr_nomag.magnification_tracer(g)


# 6. GalaxyTracer error paths
def test_galaxy_tracer_error_paths(lens_grid: CosmologyGrid, halo_struct: HaloStructure) -> None:
    g, st, surv, occ, u = lens_grid, halo_struct, _make_survey(lens_grid), _make_occ(lens_grid), _make_u_sat(lens_grid)
    _raises(TypeError, [
        (lambda: GalaxyTracer.from_occupation(g, "bad", occ, u), r"survey must be a GalaxySurvey"),  # type: ignore[arg-type]
        (lambda: GalaxyTracer.from_occupation(g, surv, "bad", u), r"occupation must be an HODOccupation"),  # type: ignore[arg-type]
        (lambda: GalaxyTracer.from_occupation(g, surv, occ, u, use_cb=1), r"use_cb must be a bool"),  # type: ignore[arg-type]
        (lambda: GalaxyTracer.from_occupation(g, surv, occ, u, normalize_to_dndz="yes"), r"normalize_to_dndz must be a bool"),  # type: ignore[arg-type]
        (lambda: GalaxyTracer.from_model(g, st, surv, hod=123), r"hod must be a registered name or HODObject"),  # type: ignore[arg-type]
    ])
    _raises(ValueError, [
        (lambda: GalaxyTracer.from_occupation(g, surv, occ, u[:, :2, :]), r"u_sat must have shape"),
        (lambda: GalaxyTracer.from_occupation(g, surv, occ, u, shot_noise=jnp.ones((2, 2))), r"scalar \(\) or shape \(1,\)"),
    ])
    assert "DESI-ELG" in HOD_REGISTRY


# 7. CIBTracer contracts & from_model (incl. emissivity_kwargs={"use_cb": ...})
def test_cib_tracer_contracts_and_from_model(lens_grid: CosmologyGrid, halo_struct: HaloStructure) -> None:
    g, st, u = lens_grid, halo_struct, _make_u_sat(lens_grid)
    tr2 = CIBTracer.from_emissivity(g, _make_emissivity(g, (353.0, 545.0)), u, color_correction="planck", shot_noise=jnp.array([10.0, 20.0]))
    tr1 = CIBTracer.from_emissivity(g, _make_emissivity(g, (353.0,)), u)
    assert isinstance(tr2, Tracer) and isinstance(tr1, Tracer)
    assert (tr2.kind, tr2.n_channels, tr2.is_multichannel, tr2.color_correct_shot_noise, tr2.nu_eff_ghz) == ("discrete", 2, True, True, (353.0, 545.0))
    assert (tr1.n_channels, tr1.is_multichannel) == (1, True)  # multichannel even for Nnu=1
    assert tr2.W.shape == (2, g.Nz) and tr2.W_2d is tr2.W_cib and tr2.W.dtype == _F64
    sfr_p = {**SFR_REGISTRY.get_spec("M21").defaults(), "eta_max": 1.0}
    tr_mod = CIBTracer.from_model(
        g, st, BandpassSet.from_delta((353.0, 545.0)), sfr_model="M21", sed_model="Y23",
        sfr_params=sfr_p, profile="nfw", emissivity_kwargs={"use_cb": False}, color_correction="planck",
    )
    assert isinstance(tr_mod, Tracer) and tr_mod.n_channels == 2 and tr_mod.W.shape == (2, g.Nz)
    assert tr_mod.use_cb is False and tr_mod.u_sat is tr_mod.halo_kernel.u_sat and len(tr_mod.tree_flatten()[0]) == 6


# 8. CIBTracer color corrections, shot noise & error paths
def test_cib_tracer_color_correction_and_shot_noise(lens_grid: CosmologyGrid) -> None:
    g, u, em = lens_grid, _make_u_sat(lens_grid), _make_emissivity(lens_grid, (353.0, 545.0))
    em_nonu = CIBEmissivity(dj_cen=em.dj_cen, dj_sub=em.dj_sub, snu=em.snu, sfr_cen=em.sfr_cen, sfr_sub=em.sfr_sub, ncen_ir=em.ncen_ir, nu_eff_ghz=None, kennicutt_k=1e-10, use_little_h=False)
    assert set(PLANCK_CIB_COLOR_CORRECTIONS) == {100.0, 143.0, 217.0, 353.0, 545.0, 857.0}
    cc_p = planck_color_corrections((353.0, 857.0))
    assert cc_p.shape == (2,) and cc_p.dtype == _F64
    _ac(cc_p, [1.097, 0.995], rtol=0.0)
    sn_sym = jnp.array([[3.0, 0.5], [0.5, 7.0]], dtype=_F64)
    tr_1d = CIBTracer.from_emissivity(g, em, u, shot_noise=[3.0, 7.0], color_correction=[1.0, 1.1])
    tr_2d = CIBTracer.from_emissivity(g, em, u, shot_noise=sn_sym, color_correction=None)
    assert tr_2d.color_correction is None
    _eq(tr_1d.shot_noise, jnp.diag(jnp.array([3.0, 7.0], dtype=_F64)))
    _eq(tr_2d.shot_noise, sn_sym)
    _raises(TypeError, [
        (lambda: CIBTracer.from_emissivity(g, "bad", u), r"emissivity must be a CIBEmissivity"),  # type: ignore[arg-type]
        (lambda: CIBTracer.from_emissivity(g, em, u, use_cb=0), r"use_cb must be a bool"),  # type: ignore[arg-type]
        (lambda: CIBTracer.from_emissivity(g, em, u, color_correct_shot_noise=1), r"color_correct_shot_noise must be a bool"),  # type: ignore[arg-type]
    ])
    _raises(ValueError, [
        (lambda: planck_color_corrections(()), r"non-empty"),
        (lambda: planck_color_corrections((999.0,)), r"No Planck CIB color correction"),
        (lambda: CIBTracer.from_emissivity(g, em, u[:, :2, :]), r"u_sat must have shape"),
        (lambda: CIBTracer.from_emissivity(g, em, u, color_correction="bad"), r"must be 'planck'"),
        (lambda: CIBTracer.from_emissivity(g, em_nonu, u, color_correction="planck"), r"nu_eff_ghz"),
        (lambda: CIBTracer.from_emissivity(g, em, u, color_correction=[1.0]), r"shape \(2,\)"),
        (lambda: CIBTracer.from_emissivity(g, em, u, color_correction=[1.0, 0.0]), r"finite and > 0"),
        (lambda: CIBTracer.from_emissivity(g, em, u, color_correction=[1.0, jnp.nan]), r"finite and > 0"),
        (lambda: CIBTracer.from_emissivity(g, em, u, shot_noise=[1.0]), r"1D shot_noise"),
        (lambda: CIBTracer.from_emissivity(g, em, u, shot_noise=jnp.ones((3, 3))), r"2D shot_noise"),
        (lambda: CIBTracer.from_emissivity(g, em, u, shot_noise=jnp.array([[1.0, 2.0], [0.0, 1.0]])), r"symmetric"),
        (lambda: CIBTracer.from_emissivity(g, em, u, shot_noise=jnp.ones((2, 2, 1))), r"1D .* or 2D"),
        (lambda: CIBTracer.from_emissivity(g, em, u, shot_noise=[1.0, jnp.inf]), r"finite"),
    ])


# 9. MagnificationTracer & CMBLensingTracer contracts & builders
def test_lensing_tracers_contracts_and_builders(lens_grid: CosmologyGrid, halo_struct: HaloStructure) -> None:
    g, st = lens_grid, halo_struct
    surv, surv_nomag = _make_survey(g), _make_survey(g, with_alpha=False)
    w = jnp.linspace(0.0, 1e-4, g.Nz, dtype=_F64)
    m_hf_def = MagnificationTracer.from_survey(g, surv)
    k_hf_def = CMBLensingTracer.from_grid(g)
    assert m_hf_def.matter_model == "halofit" and k_hf_def.matter_model == "halofit"
    m_hm = MagnificationTracer.from_window(g, w, structure=st, matter_model="halo_model")
    m_hf = MagnificationTracer.from_survey(g, surv, matter_model="halofit")
    m_ovr = MagnificationTracer.from_survey(g, surv_nomag, mag_s=0.8, matter_model="halofit")
    k_hm = CMBLensingTracer.from_grid(g, structure=st, matter_model="halo_model")
    k_hf = CMBLensingTracer.from_grid(g, matter_model="halofit")
    for tr, expected_kind in ((m_hm, "continuous"), (m_hf, "nonlinear_field"), (m_ovr, "nonlinear_field"), (k_hm, "continuous"), (k_hf, "nonlinear_field")):
        assert isinstance(tr, Tracer) and tr.use_cb is False and tr.kind == expected_kind
        assert (tr.n_channels, tr.is_multichannel, tr.color_correct_shot_noise) == (1, False, False)
        assert tr.color_correction is None and tr.shot_noise is None
        assert tr.W.shape == (g.Nz,) and tr.W_2d.shape == (1, g.Nz) and tr.W.dtype == _F64
        _eq(tr.W_2d[0], tr.W)
    assert m_hm.halo_kernel.i2h_counterterm is not None and m_hm.halo_kernel.i2h_counterterm.shape == (1, g.Nz)
    _eq(m_hf.halo_kernel.pk_nl, g.pk_nl_grid)
    _eq(k_hf.halo_kernel.pk_nl, g.pk_nl_grid)


# 10. Lensing tracers & contraction error paths
def test_lensing_tracers_and_contractions_errors(
    lens_grid: CosmologyGrid, halo_struct: HaloStructure, synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid
) -> None:
    g, st, w = lens_grid, halo_struct, jnp.ones(lens_grid.Nz, dtype=_F64)
    _raises(TypeError, [
        (lambda: MagnificationTracer.from_window(g, w, structure="bad", matter_model="halo_model"), r"HaloStructure"),  # type: ignore[arg-type]
        (lambda: MagnificationTracer.from_survey(g, "bad", structure=st), r"GalaxySurvey"),  # type: ignore[arg-type]
    ])
    _raises(ValueError, [
        (lambda: MagnificationTracer.from_window(g, w[:2]), r"W_mu must have shape"),
        (lambda: MagnificationTracer.from_window(g, w, matter_model="linear"), r"matter_model must be one of"),
        (lambda: MagnificationTracer.from_window(g, w, matter_model="unknown"), r"matter_model must be one of"),
        (lambda: MagnificationTracer.from_window(g, w, structure=st, matter_model="halofit"), r"does not use 'structure' or 'u_m'"),
        (lambda: MagnificationTracer.from_window(g, w, u_m=jnp.ones((g.Nk, g.NMh, g.Nz)), matter_model="halofit"), r"does not use 'structure' or 'u_m'"),
        (lambda: MagnificationTracer.from_window(g, w, structure=st, matter_model="halo_model", pk_nl=g.pk_nl_grid), r"does not accept 'pk_nl'"),
        (lambda: MagnificationTracer.from_window(synthetic_grid, w, matter_model="halofit"), r"pk_nl_grid"),
        (lambda: MagnificationTracer.from_window(g, w, matter_model="halo_model"), r"requires a HaloStructure"),
        (lambda: MagnificationTracer.from_window(g, w, structure=st, matter_model="halo_model", u_m=jnp.ones((2, 2, 2))), r"u_m must have shape"),
        (lambda: MagnificationTracer.from_window(g, w, matter_model="halofit", pk_nl=jnp.ones((2, 2))), r"pk_nl must have shape"),
        (lambda: MagnificationTracer.from_window(g, w, matter_model="halofit", pk_nl=jnp.zeros_like(g.pk_nl_grid)), r"strictly positive"),
        (lambda: MagnificationTracer.from_survey(g, _make_survey(g, with_alpha=False)), r"no mag_alpha"),
        (lambda: CMBLensingTracer.from_grid(synthetic_grid, matter_model="halofit"), r"chi_star"),
        (lambda: CMBLensingTracer.from_grid(g, matter_model="linear"), r"matter_model must be one of"),
    ])
    k_hf, k_hm = CMBLensingTracer.from_grid(g, matter_model="halofit"), CMBLensingTracer.from_grid(g, structure=st, matter_model="halo_model")
    g_tr = GalaxyTracer.from_occupation(g, _make_survey(g), _make_occ(g), _make_u_sat(g))
    bad_g = g.with_overrides(k=g.k[:3], pk_grid=g.pk_grid[:3], pk_cb_grid=g.pk_cb_grid[:3], dlnpk_dlnk=g.dlnpk_dlnk[:3], pk_nl_grid=g.pk_nl_grid[:3])
    bad_st = HaloStructure(r_delta=st.r_delta, c=st.c, r_s=st.r_s, nu=st.nu, b_h=st.b_h[:2], use_cb=st.use_cb)
    flip_st = HaloStructure(r_delta=st.r_delta, c=st.c, r_s=st.r_s, nu=st.nu, b_h=st.b_h, use_cb=not st.use_cb)
    _raises(ValueError, [
        (lambda: tracer_two_halo_integral(g, st, k_hf), r"undefined for nonlinear_field"),
        (lambda: tracer_one_halo_auto_power(g, k_hf), r"undefined for nonlinear_field"),
        (lambda: tracer_two_halo_integral(synthetic_grid_h, st, k_hf), r"Unit-basis mismatch"),
        (lambda: tracer_one_halo_auto_power(synthetic_grid_h, k_hf), r"Unit-basis mismatch"),
        (lambda: tracer_two_halo_integral(g, bad_st, k_hm), r"HaloStructure.b_h shape"),
        (lambda: tracer_two_halo_integral(g, flip_st, g_tr), r"structure_use_cb"),
        (lambda: tracer_two_halo_integral(g, flip_st, k_hm), r"structure_use_cb"),
        (lambda: tracer_two_halo_integral(bad_g, st, g_tr), r"u_sat shape"),
        (lambda: tracer_one_halo_auto_power(bad_g, k_hm), r"u_cont"),
        (lambda: tracer_one_halo_auto_power(bad_g, k_hf), r"pk_nl shape"),
    ])


# 11. All 4 tracer classes: pytree round-trip, eval_shape & immutability
def test_all_tracers_pytree_and_eval_shape(lens_grid: CosmologyGrid, halo_struct: HaloStructure) -> None:
    g, st, u, w = lens_grid, halo_struct, _make_u_sat(lens_grid), jnp.linspace(0.0, 1e-4, lens_grid.Nz, dtype=_F64)
    all_tracers = (
        GalaxyTracer.from_occupation(g, _make_survey(g), _make_occ(g), u),
        CIBTracer.from_emissivity(g, _make_emissivity(g), u, color_correction="planck", shot_noise=[1.0, 2.0]),
        MagnificationTracer.from_window(g, w, structure=st, matter_model="halo_model"),
        MagnificationTracer.from_window(g, w, matter_model="halofit"),
        CMBLensingTracer.from_grid(g, structure=st, matter_model="halo_model"),
        CMBLensingTracer.from_grid(g, matter_model="halofit"),
    )
    for tr in all_tracers:
        ch, aux = tr.tree_flatten()
        rt = type(tr).tree_unflatten(aux, ch)
        assert (rt.name, rt.kind, rt.use_cb, rt.use_little_h) == (tr.name, tr.kind, tr.use_cb, tr.use_little_h)
        _eq(rt.W, tr.W)
        leaves, treedef = jax.tree_util.tree_flatten(tr)
        _eq(jax.tree_util.tree_unflatten(treedef, leaves).W, tr.W)
        sd = jax.eval_shape(lambda x: x, tr)
        assert sd.W.shape == tr.W.shape and sd.W.dtype == _F64 and sd.kind == tr.kind
        with pytest.raises(FrozenInstanceError):
            tr.name = "mutated"  # type: ignore[misc]
# 12. jax.jit / jax.vmap parity (rtol=1e-13; 1e-11 for continuous halo_model counterterm) & compile stability across all 4 tracers
def test_all_tracers_jit_vmap_parity_and_compile_stability(lens_grid: CosmologyGrid, halo_struct: HaloStructure) -> None:
    g, st, u, w = lens_grid, halo_struct, _make_u_sat(lens_grid), jnp.linspace(0.0, 1e-4, lens_grid.Nz, dtype=_F64)
    surv, occ, em = _make_survey(g), _make_occ(g), _make_emissivity(g)
    g_tr, c_tr, m_hm, m_hf, k_hm, k_hf = _JIT_G_BUILD(g, surv, occ, u), _JIT_C_BUILD(g, em, u), _JIT_M_HM(g, st, w), _JIT_M_HF(g, w), _JIT_K_HM(g, st), _JIT_K_HF(g)
    _ac(g_tr.W, GalaxyTracer.from_occupation(g, surv, occ, u, normalize_to_dndz=True).W, rtol=1e-13)
    _ac(c_tr.W, CIBTracer.from_emissivity(g, em, u, color_correction="planck").W, rtol=1e-13)
    _ac(m_hm.W, MagnificationTracer.from_window(g, w, structure=st, matter_model="halo_model").W, rtol=1e-13)
    _ac(m_hf.halo_kernel.pk_nl, g.pk_nl_grid, rtol=1e-13)
    _ac(k_hf.W, CMBLensingTracer.from_grid(g, matter_model="halofit").W, rtol=1e-13)
    _ac(k_hf.halo_kernel.pk_nl, g.pk_nl_grid, rtol=1e-13)
    for tr in (g_tr, c_tr, m_hm, k_hm):
        i2h_e, i2h_j, p1h_e, p1h_j = tracer_two_halo_integral(g, st, tr), _JIT_I2H(g, st, tr), tracer_one_halo_auto_power(g, tr), _JIT_P1H(g, tr)
        assert i2h_j.shape == (tr.n_channels, g.Nk, g.Nz) and i2h_j.dtype == _F64 and p1h_j.shape == (tr.n_channels, tr.n_channels, g.Nk, g.Nz) and p1h_j.dtype == _F64
        _ac(i2h_j, i2h_e, rtol=1e-11 if tr.kind == "continuous" else 1e-13, atol=1e-15)
        _ac(p1h_j, p1h_e, rtol=1e-13, atol=1e-15)
    traces = [0]
    _counted_i2h = jax.jit(lambda gg, ss, tt: (traces.append(1) or tracer_two_halo_integral(gg, ss, tt)))
    _ = _counted_i2h(g, st, m_hm), _counted_i2h(g, st, MagnificationTracer.from_window(g, 2.0 * w, structure=st, matter_model="halo_model"))
    assert len(traces) == 2
    occs = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), _make_occ(g, scale=0.8), _make_occ(g, scale=1.3))
    ems = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), _make_emissivity(g, scale=0.7), _make_emissivity(g, scale=1.4))
    ws, pks = jnp.stack([w, 2.0 * w]), jnp.stack([g.pk_nl_grid, 1.5 * g.pk_nl_grid])
    gi_v, cp_v, mi_v, kp_v = _VMAP_G_I2H(g, st, surv, occs, u), _VMAP_C_P1H(g, ems, u), _VMAP_M_I2H(g, st, ws), _VMAP_K_PKNL(g, pks)
    for i, sc_g, sc_c in ((0, 0.8, 0.7), (1, 1.3, 1.4)):
        _ac(gi_v[i], tracer_two_halo_integral(g, st, GalaxyTracer.from_occupation(g, surv, _make_occ(g, scale=sc_g), u, normalize_to_dndz=True)), rtol=1e-13, atol=1e-15)
        _ac(cp_v[i], tracer_one_halo_auto_power(g, CIBTracer.from_emissivity(g, _make_emissivity(g, scale=sc_c), u)), rtol=1e-13, atol=1e-15)
        _ac(mi_v[i], tracer_two_halo_integral(g, st, MagnificationTracer.from_window(g, ws[i], structure=st, matter_model="halo_model")), rtol=1e-11, atol=1e-15)
        _ac(kp_v[i], pks[i], rtol=1e-13, atol=1e-15)
