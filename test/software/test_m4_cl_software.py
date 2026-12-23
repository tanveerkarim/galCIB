"""Software unit tests for Milestone 4, Unit 4: Limber angular power spectra (cl)."""

import ast
import re
import warnings
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB import powerspectra
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import HaloStructure, compute_halo_structure
from galCIB.physics.cib.emissivity import CIBEmissivity
from galCIB.physics.cib.sed import BandpassSet, TabulatedSED
from galCIB.physics.galaxy.models import HODOccupation
from galCIB.powerspectra import (
    DEFAULT_LIMBER_OFFSET, VALID_CIB_UNITS, VALID_INTERP_MODES, VALID_OOB_POLICIES,
    AngularPowerSpectrum, angular_power_spectrum, limber_project,
    observed_galaxy_auto_cl, observed_galaxy_cib_cl, power_spectrum_3d,
    precompute_limber_weights, symmetric_matrix_from_triu,
)
from galCIB.tracers import CIBTracer, CMBLensingTracer, GalaxySurvey, GalaxyTracer

_REPO_ROOT = Path(__file__).resolve().parents[2]
_F64, _TRACE_COUNT = jnp.float64, 0
_ac, _eq = np.testing.assert_allclose, np.testing.assert_array_equal
_ELL = jnp.array([100.0, 300.0, 1000.0, 2000.0], dtype=_F64)


def _u_sat(grid: CosmologyGrid, scale: float = 5.0) -> jax.Array:
    return 1.0 / (1.0 + (grid.k[:, None, None] / scale) ** 2 + 0.0 * grid.Mh[None, :, None] + 0.0 * grid.z[None, None, :])


def _make_galaxy(grid: CosmologyGrid, *, with_mag: bool = True, shot_noise=None, name: str = "galaxy") -> GalaxyTracer:
    pz = jnp.exp(-0.5 * ((grid.z - 1.2) / 0.45) ** 2)
    survey = GalaxySurvey.from_grid(grid, dndz_per_deg2=250.0 * pz, mag_alpha=(jnp.full(grid.Nz, 1.8, dtype=_F64) if with_mag else None), name=name)
    ncen = jnp.clip(0.1 * jnp.exp(-0.5 * ((grid.log10Mh - 12.0) / 0.6) ** 2), 0.0, 1.0)
    nsat_c, oz = 0.3 * jnp.maximum(0.0, grid.Mh / 1e13) ** 0.7, jnp.ones((1, grid.Nz), dtype=_F64)
    occ = HODOccupation(ncen=ncen[:, None] * oz, nsat=(ncen * nsat_c)[:, None] * oz, nsat_cond=nsat_c[:, None] * oz, strict_conformity=True)
    return GalaxyTracer.from_occupation(grid, survey, occ, _u_sat(grid), normalize_to_dndz=True, shot_noise=shot_noise, name=name)


def _make_cib(grid: CosmologyGrid, freqs: tuple[float, ...] = (353.0, 545.0), *, color_correction=None, cc_sn: bool = True, shot_noise=None, name: str = "cib") -> CIBTracer:
    n_nu, n_m, n_z = len(freqs), grid.NMh, grid.Nz
    prof = jnp.exp(-0.5 * ((grid.log10Mh - 12.2) / 0.8) ** 2)[None, :, None]
    dj_c = jnp.arange(1, n_nu + 1, dtype=_F64)[:, None, None] * prof * (1.0 + 0.1 * grid.z)[None, None, :]
    sfr = jnp.ones((n_m, n_z), dtype=_F64)
    emiss = CIBEmissivity(dj_cen=dj_c, dj_sub=0.25 * dj_c, snu=jnp.ones((n_nu, n_z), dtype=_F64), sfr_cen=sfr, sfr_sub=0.25 * sfr, ncen_ir=sfr, nu_eff_ghz=freqs, kennicutt_k=1e-10, use_little_h=grid.use_little_h)
    return CIBTracer.from_emissivity(grid, emiss, _u_sat(grid), color_correction=color_correction, color_correct_shot_noise=cc_sn, shot_noise=shot_noise, name=name)


def _capture_warnings(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        return fn(), [w for w in rec if issubclass(w.category, UserWarning)]


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return fn()


@jax.jit
def _jit_cl_counted(g, s, ta, w, al):
    global _TRACE_COUNT
    _TRACE_COUNT += 1
    return angular_power_spectrum(g, ta, weights=w, structure=s, hmalpha=al, oob_policy="clamp")


_JIT_WEIGHTS = jax.jit(lambda g, e: precompute_limber_weights(g, e, limber_offset=0.5, interp_mode="log_log"))
_JIT_PROJ = jax.jit(lambda g, pk, ta, tb, w: limber_project(g, pk, ta, tb, weights=w, oob_policy="clamp"))
_JIT_CL = jax.jit(lambda g, s, ta, tb, w, al: angular_power_spectrum(g, ta, tb, weights=w, structure=s, hmalpha=al, oob_policy="clamp"))
_VMAP_AUTO = jax.jit(jax.vmap(lambda g, s, ta, w, al: angular_power_spectrum(g, ta, weights=w, structure=s, hmalpha=al, oob_policy="clamp"), in_axes=(None, None, None, None, 0)))
_VMAP_CROSS = jax.jit(jax.vmap(lambda g, s, ta, tb, w, al: angular_power_spectrum(g, ta, tb, weights=w, structure=s, hmalpha=al, oob_policy="clamp"), in_axes=(None, None, None, None, None, 0)))
_JIT_TRIU = jax.jit(symmetric_matrix_from_triu, static_argnums=(1,))


@pytest.fixture(scope="module")
def lens_grid(synthetic_grid: CosmologyGrid) -> CosmologyGrid:
    return synthetic_grid.with_overrides(chi_star=13870.5, pk_nl_grid=synthetic_grid.pk_grid * (1.0 + 0.25 * (synthetic_grid.k[:, None] / synthetic_grid.k.max())))


@pytest.fixture(scope="module")
def halo_struct(lens_grid: CosmologyGrid) -> HaloStructure:
    return compute_halo_structure(lens_grid)


@pytest.fixture(scope="module")
def bundle(lens_grid: CosmologyGrid, halo_struct: HaloStructure):
    g, g_nomag = _make_galaxy(lens_grid), _make_galaxy(lens_grid, with_mag=False, name="gal_nomag")
    cib2, cib1 = _make_cib(lens_grid, (353.0, 545.0), name="cib2"), _make_cib(lens_grid, (353.0,), name="cib1")
    mu = g.magnification_tracer(lens_grid, structure=halo_struct, matter_model="halo_model")
    return g, g_nomag, cib2, cib1, mu, CMBLensingTracer.from_grid(lens_grid, matter_model="halofit"), precompute_limber_weights(lens_grid, _ELL)

# 1. Public exports & AST/regex hygiene
def test_exports_and_module_hygiene() -> None:
    expected = {
        "AngularPowerSpectrum", "DEFAULT_LIMBER_OFFSET", "LimberWeights", "VALID_CIB_UNITS",
        "VALID_INTERP_MODES", "VALID_OOB_POLICIES", "angular_power_spectrum", "limber_project",
        "observed_galaxy_auto_cl", "observed_galaxy_cib_cl", "precompute_limber_weights", "symmetric_matrix_from_triu",
    }
    assert expected.issubset(powerspectra.__all__) and expected.issubset(galCIB.__all__)
    for name in expected:
        assert getattr(galCIB, name) is getattr(powerspectra, name), f"Mismatch for {name}"
    assert (DEFAULT_LIMBER_OFFSET, VALID_INTERP_MODES, VALID_OOB_POLICIES, VALID_CIB_UNITS) == (
        0.5, ("log_log", "lin_logk", "lin_k"), ("zero", "clamp", "raise"), ("Jy/sr", "MJy/sr")
    )
    cl_path = _REPO_ROOT / "src" / "galCIB" / "powerspectra" / "cl.py"
    src = cl_path.read_text(encoding="utf-8")
    assert not re.search(r"(/global/|/pscratch/|/Users/|/home/)", src)
    for node in ast.walk(ast.parse(src, filename=str(cl_path))):
        mods = [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else ([a.name for a in node.names] if isinstance(node, ast.Import) else [])
        for mod in mods:
            assert mod != "galCIB" and not mod.startswith(("galCIB.", "jax._src", "jax.experimental", "jax.extend"))

# 2. Pytrees, eval_shape, squeeze vs 3D views, 1-band CIB retention
def test_pytree_eval_shape_and_channel_shapes(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    g, _, cib2, cib1, _, _, w = bundle
    n_ell = len(_ELL)
    assert w.Nell == n_ell and w.ell.dtype == _F64 and w.k_lz.dtype == _F64
    wl, wt = jax.tree_util.tree_flatten(w)
    w_rt = jax.tree_util.tree_unflatten(wt, wl)
    assert (w_rt.limber_offset, w_rt.interp_mode, w_rt.use_little_h, w_rt.Nk, w_rt.Nz) == (w.limber_offset, w.interp_mode, w.use_little_h, w.Nk, w.Nz)
    _eq(w_rt.k_lz, w.k_lz)
    with pytest.raises(FrozenInstanceError):
        w.limber_offset = 0.0  # type: ignore[misc]
    assert jax.eval_shape(precompute_limber_weights, lens_grid, _ELL).k_lz.shape == (n_ell, lens_grid.Nz)

    cl_gg, cl_gg_3, cl_gI2, cl_II2, cl_gI1, cl_II1, cl_inh = _quiet(lambda: (
        angular_power_spectrum(lens_grid, g, weights=w, structure=halo_struct, hmalpha=0.7),
        angular_power_spectrum(lens_grid, g, weights=w, structure=halo_struct, hmalpha=0.7, squeeze=False),
        angular_power_spectrum(lens_grid, g, cib2, weights=w, structure=halo_struct, hmalpha=0.7),
        angular_power_spectrum(lens_grid, cib2, weights=w, structure=halo_struct, hmalpha=0.7),
        angular_power_spectrum(lens_grid, g, cib1, weights=w, structure=halo_struct, hmalpha=0.7),
        angular_power_spectrum(lens_grid, cib1, weights=w, structure=halo_struct, hmalpha=0.7),
        limber_project(lens_grid, power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, squeeze=False), g, weights=w),
    ))
    assert (cl_gg.shape, cl_gg_3.shape, cl_inh.shape) == ((n_ell,), (1, 1, n_ell), (1, 1, n_ell))
    assert (cl_gI2.shape, cl_II2.shape, cl_gI1.shape, cl_II1.shape) == ((2, n_ell), (2, 2, n_ell), (1, n_ell), (1, 1, n_ell))
    assert cl_gg.projection == "limber" and cl_gg.squeezed is True and cl_gg_3.squeezed is False
    for attr in ("cl_1h_3d", "cl_2h_3d", "cl_clust_3d", "cl_shot_3d", "cl_tot_3d"):
        assert getattr(cl_gg, attr).shape == (1, 1, n_ell) and getattr(cl_gI2, attr).shape == (1, 2, n_ell) and getattr(cl_II1, attr).shape == (1, 1, n_ell)
    assert all(getattr(cl_gg, a).dtype == _F64 for a in ("ell", "cl_1h", "cl_2h", "cl_clust", "cl_shot", "cl_tot"))
    _ac(cl_gg.cl_tot, cl_gg.cl_clust + cl_gg.cl_shot, rtol=1e-13)

    leaves, tdef = jax.tree_util.tree_flatten(cl_gI2)
    rt = jax.tree_util.tree_unflatten(tdef, leaves)
    assert (rt.projection, rt.units, rt.squeezed, rt.n_channels_a, rt.n_channels_b, rt.n_ch_dims) == ("limber", "Jy", True, 1, 2, 1)
    _eq(rt.cl_tot_3d, cl_gI2.cl_tot_3d)
    with pytest.raises(FrozenInstanceError):
        cl_gg.projection = "nonlimber"  # type: ignore[misc]
    sh = jax.eval_shape(lambda x, s, a, b, ww: angular_power_spectrum(x, a, b, weights=ww, structure=s, hmalpha=0.7), lens_grid, halo_struct, g, cib2, w)
    assert isinstance(sh, AngularPowerSpectrum) and sh.cl_tot.shape == (2, n_ell)

# 3. JIT, vmap parity, vmap-safe cl_*_3d views, trace-count, purity
def test_jit_vmap_parity_and_3d_views(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    global _TRACE_COUNT
    g, _, cib2, cib1, _, _, w = bundle
    n_ell, alphas, ell_orig = len(_ELL), jnp.array([0.6, 0.7, 1.0], dtype=_F64), np.array(_ELL)
    _TRACE_COUNT = 0

    def _run():
        w_jit = _JIT_WEIGHTS(lens_grid, _ELL)
        pk_gi = power_spectrum_3d(lens_grid, g, cib2, structure=halo_struct, hmalpha=0.7, squeeze=False)
        cl_pe, cl_pj = limber_project(lens_grid, pk_gi, g, cib2, weights=w, oob_policy="clamp"), _JIT_PROJ(lens_grid, pk_gi, g, cib2, w)
        cl_e, cl_j = angular_power_spectrum(lens_grid, g, cib2, weights=w, structure=halo_struct, hmalpha=0.7, oob_policy="clamp"), _JIT_CL(lens_grid, halo_struct, g, cib2, w, 0.7)
        _jit_cl_counted(lens_grid, halo_struct, g, w, 0.7)
        _jit_cl_counted(lens_grid, halo_struct, g, w, 0.9)
        vm_gg, vm_gI, vm_II1 = _VMAP_AUTO(lens_grid, halo_struct, g, w, alphas), _VMAP_CROSS(lens_grid, halo_struct, g, cib2, w, alphas), _VMAP_AUTO(lens_grid, halo_struct, cib1, w, alphas)
        eg_gg = [angular_power_spectrum(lens_grid, g, weights=w, structure=halo_struct, hmalpha=float(a), oob_policy="clamp").cl_tot_3d for a in alphas]
        eg_gI = [angular_power_spectrum(lens_grid, g, cib2, weights=w, structure=halo_struct, hmalpha=float(a), oob_policy="clamp").cl_tot_3d for a in alphas]
        eg_II1 = [angular_power_spectrum(lens_grid, cib1, weights=w, structure=halo_struct, hmalpha=float(a), oob_policy="clamp").cl_tot_3d for a in alphas]
        return w_jit, cl_pe, cl_pj, cl_e, cl_j, vm_gg, vm_gI, vm_II1, eg_gg, eg_gI, eg_II1

    w_jit, cl_pe, cl_pj, cl_e, cl_j, vm_gg, vm_gI, vm_II1, eg_gg, eg_gI, eg_II1 = _quiet(_run)
    assert _TRACE_COUNT == 1
    _ac(w_jit.k_lz, w.k_lz, rtol=1e-14); _ac(cl_pj.cl_tot, cl_pe.cl_tot, rtol=1e-13); _ac(cl_j.cl_tot, cl_e.cl_tot, rtol=1e-13)
    assert (vm_gg.cl_tot.shape, vm_gg.cl_tot_3d.shape) == ((3, n_ell), (3, 1, 1, n_ell))
    assert (vm_gI.cl_tot.shape, vm_gI.cl_tot_3d.shape) == ((3, 2, n_ell), (3, 1, 2, n_ell))
    assert (vm_II1.cl_tot.shape, vm_II1.cl_tot_3d.shape) == ((3, 1, 1, n_ell), (3, 1, 1, n_ell))
    _ac(vm_gg.cl_tot_3d, jnp.stack(eg_gg), rtol=1e-13); _ac(vm_gI.cl_tot_3d, jnp.stack(eg_gI), rtol=1e-13)
    _ac(vm_II1.cl_tot_3d, jnp.stack(eg_II1), rtol=1e-13); _eq(_ELL, ell_orig)

# 4. LimberWeights & _resolve_limber_weights / limber_project validation
def test_limber_weights_and_resolve_validation(lens_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    g, _, cib2, _, _, _, w = bundle
    for kwargs, exc, msg in (
        (dict(interp_mode="cubic"), ValueError, "interp_mode"), (dict(interp_mode=123), TypeError, "interp_mode"),
        (dict(limber_offset=True), TypeError, "limber_offset"), (dict(limber_offset=1 + 0j), TypeError, "limber_offset"),
        (dict(limber_offset="0.5"), TypeError, "limber_offset"), (dict(limber_offset=None), TypeError, "limber_offset"),
        (dict(limber_offset=float("nan")), ValueError, "finite"), (dict(limber_offset=float("inf")), ValueError, "finite"),
    ):
        with pytest.raises(exc, match=msg):
            precompute_limber_weights(lens_grid, _ELL, **kwargs)  # type: ignore[arg-type]
    for bad_ell, off in ((jnp.array(100.0), 0.5), (jnp.array([[100.0]]), 0.5), (jnp.array([]), 0.5), (jnp.array([-1.0]), 0.5), (jnp.array([jnp.nan]), 0.5), (jnp.array([0.0]), 0.0)):
        with pytest.raises(ValueError, match="ell"):
            precompute_limber_weights(lens_grid, bad_ell, limber_offset=off)
    assert precompute_limber_weights(lens_grid, jnp.array([0.0]), limber_offset=0.5).k_lz.shape == (1, lens_grid.Nz)
    # Bypass CosmologyGrid.from_arrays validation to exercise precompute_limber_weights guards directly
    with pytest.raises(ValueError, match="chi"):
        precompute_limber_weights(replace(lens_grid, chi=lens_grid.chi.at[0].set(0.0)), _ELL)
    with pytest.raises(ValueError, match="grid.k"):
        precompute_limber_weights(replace(lens_grid, k=lens_grid.k.at[0].set(-1.0)), _ELL)
    for kwargs, exc, msg in (
        (dict(), ValueError, "exactly one"), (dict(ell=_ELL, weights=w), ValueError, "exactly one"),
        (dict(weights="bad"), TypeError, "LimberWeights"), (dict(weights=replace(w, Nk=w.Nk + 1)), ValueError, r"\(Nk, Nz\)"),
    ):
        with pytest.raises(exc, match=msg):
            angular_power_spectrum(lens_grid, g, structure=halo_struct, hmalpha=0.7, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unit-basis"):
        angular_power_spectrum(synthetic_grid_h, _make_galaxy(synthetic_grid_h), weights=w, structure=compute_halo_structure(synthetic_grid_h), hmalpha=0.7)

    pk_gI = power_spectrum_3d(lens_grid, g, cib2, structure=halo_struct, hmalpha=0.7)
    for args, exc, msg in (
        ((lens_grid, "bad", g), TypeError, "PowerSpectrum3D"), ((lens_grid, pk_gI, g), ValueError, "tracer_b=None"),
        ((lens_grid, pk_gI, g, g), ValueError, "channels"), ((lens_grid, replace(pk_gI, use_little_h=True), g, cib2), ValueError, "Unit-basis"),
        ((lens_grid, replace(pk_gI, p_tot=pk_gI.p_tot[..., :-1, :]), g, cib2), ValueError, r"\(Nk, Nz\)"),
    ):
        with pytest.raises(exc, match=msg):
            limber_project(*args, weights=w)  # type: ignore[arg-type]

# 5. oob_policy & supported vs unsupported OOB warnings
def test_oob_policy_and_warnings(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    g, _, _, _, _, kappa, w = bundle
    w_oob = precompute_limber_weights(lens_grid, jnp.array([1.0, 5.0, 5e5], dtype=_F64))
    assert not bool(jnp.all(w_oob.interp.in_bounds))
    for pol, exc in (("extrap", ValueError), (0, TypeError)):
        with pytest.raises(exc, match="oob_policy"):
            angular_power_spectrum(lens_grid, g, weights=w_oob, structure=halo_struct, hmalpha=0.7, oob_policy=pol)  # type: ignore[arg-type]

    cl_z, wz = _capture_warnings(lambda: angular_power_spectrum(lens_grid, g, weights=w_oob, structure=halo_struct, hmalpha=0.7, oob_policy="zero"))
    cl_c, wc = _capture_warnings(lambda: angular_power_spectrum(lens_grid, g, weights=w_oob, structure=halo_struct, hmalpha=0.7, oob_policy="clamp"))
    assert len(wz) == 1 and "oob_policy='zero'" in str(wz[0].message) and len(wc) == 1 and "oob_policy='clamp'" in str(wc[0].message)
    assert bool(jnp.all(cl_c.cl_tot >= cl_z.cl_tot)) and not np.allclose(cl_c.cl_tot, cl_z.cl_tot)
    with pytest.raises(ValueError, match="oob_policy='raise'"):
        angular_power_spectrum(lens_grid, g, weights=w_oob, structure=halo_struct, hmalpha=0.7, oob_policy="raise")

    # Unsupported OOB (W_g == 0 wherever k_lz is OOB) -> silent for all policies
    g_sup = replace(g, W_g=jnp.where(jnp.asarray(np.all(np.asarray(w_oob.interp.in_bounds), axis=0)), g.W_g, 0.0))
    for pol in VALID_OOB_POLICIES:
        _, ws = _capture_warnings(lambda p=pol: angular_power_spectrum(lens_grid, g_sup, weights=w_oob, structure=halo_struct, hmalpha=0.7, oob_policy=p))
        assert len(ws) == 0, f"Unexpected warning for unsupported OOB with policy={pol}"

    # All 3 interp modes finite; log_log falls back cleanly to lin_logk on zero endpoints (p_1h == 0)
    w_lin, w_llk, w_log = (precompute_limber_weights(lens_grid, _ELL, interp_mode=m) for m in VALID_INTERP_MODES[::-1])
    assert jnp.all(jnp.isfinite(angular_power_spectrum(lens_grid, kappa, weights=w_lin, oob_policy="clamp").cl_tot))
    pk_z = power_spectrum_3d(lens_grid, kappa)
    p_mix = jnp.where((jnp.arange(lens_grid.Nk) % 2)[:, None] == 0, 0.0, jnp.ones((lens_grid.Nk, lens_grid.Nz), dtype=_F64))
    pk_mix = replace(pk_z, p_1h=p_mix, p_2h=jnp.zeros_like(p_mix), p_tot=p_mix)
    _ac(limber_project(lens_grid, pk_mix, kappa, weights=w_log).cl_1h, limber_project(lens_grid, pk_mix, kappa, weights=w_llk).cl_1h, rtol=1e-13)

# 6. Units & cib_units validation
def test_units_and_cib_units_validation(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    g, _, cib2, _, mu, kappa, w = bundle
    for bad, exc in (("K_CMB", ValueError), (42, TypeError)):
        with pytest.raises(exc, match="cib_units"):
            angular_power_spectrum(lens_grid, cib2, weights=w, structure=halo_struct, hmalpha=0.7, cib_units=bad)  # type: ignore[arg-type]

    zero_cib, gI_jy, gI_mj, II_jy, II_mj = _quiet(lambda: (
        [angular_power_spectrum(lens_grid, ta, tb, weights=w, structure=halo_struct, hmalpha=0.7, cib_units="MJy/sr") for ta, tb in ((g, None), (g, mu), (mu, None), (kappa, None))],
        angular_power_spectrum(lens_grid, g, cib2, weights=w, structure=halo_struct, hmalpha=0.7, cib_units="Jy/sr", shot_noise=jnp.array([1.0, 2.0])),
        angular_power_spectrum(lens_grid, g, cib2, weights=w, structure=halo_struct, hmalpha=0.7, cib_units="MJy/sr", shot_noise=jnp.array([1.0, 2.0])),
        angular_power_spectrum(lens_grid, cib2, weights=w, structure=halo_struct, hmalpha=0.7, cib_units="Jy/sr", shot_noise=jnp.array([10.0, 20.0])),
        angular_power_spectrum(lens_grid, cib2, weights=w, structure=halo_struct, hmalpha=0.7, cib_units="MJy/sr", shot_noise=jnp.array([10.0, 20.0])),
    ))
    assert all(c.units == "sr" and c.cib_units == "MJy/sr" for c in zero_cib)
    assert (gI_jy.units, gI_mj.units, II_jy.units, II_mj.units) == ("Jy", "MJy", "Jy^2/sr", "MJy^2/sr")
    _ac(gI_mj.cl_tot, 1e-6 * gI_jy.cl_tot, rtol=1e-13)
    _ac(II_mj.cl_tot, 1e-12 * II_jy.cl_tot, rtol=1e-13)

# 7. Shot noise precedence, all supported shapes, errors
def test_shot_noise_precedence_and_shapes(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    _, _, _, _, _, _, w = bundle
    n_ell = len(_ELL)
    g_sn = _make_galaxy(lens_grid, shot_noise=5.0)
    cib_sn = _make_cib(lens_grid, (353.0, 545.0), shot_noise=jnp.array([[10.0, 2.0], [2.0, 20.0]]))
    sn_ell, sn_2l = jnp.linspace(1.0, 4.0, n_ell), jnp.arange(2 * n_ell, dtype=_F64).reshape(2, n_ell)
    sn_3d = jnp.broadcast_to(jnp.array([[1.0, 0.5], [0.5, 2.0]])[:, :, None], (2, 2, n_ell))

    a_def, a_ovr, x_def, s_1x1, s_el, s_ii, s_gi, s_2a, s_2b, s_3d = _quiet(lambda: (
        angular_power_spectrum(lens_grid, g_sn, weights=w, structure=halo_struct, hmalpha=0.7),
        angular_power_spectrum(lens_grid, g_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=9.0),
        angular_power_spectrum(lens_grid, g_sn, cib_sn, weights=w, structure=halo_struct, hmalpha=0.7),
        [angular_power_spectrum(lens_grid, g_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=v).cl_shot for v in (jnp.array(3.0), jnp.array([3.0]), jnp.array([[3.0]]))],
        angular_power_spectrum(lens_grid, g_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=sn_ell).cl_shot,
        angular_power_spectrum(lens_grid, cib_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=jnp.array([7.0, 8.0])).cl_shot,
        angular_power_spectrum(lens_grid, g_sn, cib_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=jnp.array([1.0, 2.0])).cl_shot,
        angular_power_spectrum(lens_grid, g_sn, cib_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=sn_2l).cl_shot,
        angular_power_spectrum(lens_grid, cib_sn, g_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=sn_2l).cl_shot,
        angular_power_spectrum(lens_grid, cib_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=sn_3d).cl_shot,
    ))
    _ac(a_def.cl_shot, jnp.full(n_ell, 5.0), rtol=1e-14); _ac(a_ovr.cl_shot, jnp.full(n_ell, 9.0), rtol=1e-14)
    _eq(x_def.cl_shot, jnp.zeros((2, n_ell)))
    for s in s_1x1:
        _ac(s, jnp.full(n_ell, 3.0))
    _ac(s_el, sn_ell); _ac(s_ii[..., 0], jnp.diag(jnp.array([7.0, 8.0])))
    _ac(s_gi, jnp.broadcast_to(jnp.array([[1.0], [2.0]]), (2, n_ell)))
    _ac(s_2a, sn_2l); _ac(s_2b, sn_2l); _ac(s_3d, sn_3d)

    asym = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    for bad_sn, msg in ((jnp.array(1.0), "Scalar"), (asym, "symmetric"), (jnp.broadcast_to(asym[:, :, None], (2, 2, n_ell)), "symmetric"), (jnp.ones((2, 3)), "incompatible"), (jnp.ones((2, 2, n_ell, 1)), "incompatible"), (jnp.array([[jnp.nan, 0.0], [0.0, 1.0]]), "finite")):
        with pytest.raises(ValueError, match=msg):
            angular_power_spectrum(lens_grid, cib_sn, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=bad_sn)

# 8. symmetric_matrix_from_triu round-trip, JIT, validation
def test_symmetric_matrix_from_triu() -> None:
    for n in (1, 2, 3, 4):
        iu, ju, vec = (*jnp.triu_indices(n), jnp.arange(1, n * (n + 1) // 2 + 1, dtype=_F64))
        mat = _JIT_TRIU(vec, n)
        assert mat.shape == (n, n) and mat.dtype == _F64
        _eq(mat, mat.T); _eq(mat[iu, ju], vec)
    for bad_n in (True, 2.0, "2"):
        with pytest.raises(TypeError, match="integer"):
            symmetric_matrix_from_triu(jnp.array([1.0]), bad_n)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1"):
        symmetric_matrix_from_triu(jnp.array([]), 0)
    for bad_vec in (jnp.array([1.0, 2.0]), jnp.ones((2, 2))):
        with pytest.raises(ValueError, match="1D of length"):
            symmetric_matrix_from_triu(bad_vec, 2)

# 9. Single-application color correction & color_correct_shot_noise inference/conflicts
def test_color_correction_and_shot_noise_cc_rules(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    g, _, _, _, _, _, w = bundle
    cc_a, cc_b = jnp.array([1.10, 0.90], dtype=_F64), jnp.array([1.05, 0.95], dtype=_F64)
    sn_gi, sn_ii = jnp.array([4.0, 6.0], dtype=_F64), jnp.array([[10.0, 2.0], [2.0, 20.0]], dtype=_F64)
    cib_t = _make_cib(lens_grid, (353.0, 545.0), color_correction=cc_a, cc_sn=True, shot_noise=sn_ii, name="cib_t")
    cib_f = _make_cib(lens_grid, (353.0, 545.0), color_correction=cc_b, cc_sn=False, shot_noise=sn_ii, name="cib_f")
    cib_t2 = _make_cib(lens_grid, (353.0, 545.0), color_correction=cc_b, cc_sn=True, name="cib_t2")

    gI_raw, gI_t, gI_f, II_raw, II_t, II_f, II_ag = _quiet(lambda: (
        angular_power_spectrum(lens_grid, g, cib_t, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=sn_gi, apply_color_correction=False),
        angular_power_spectrum(lens_grid, g, cib_t, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=sn_gi),
        angular_power_spectrum(lens_grid, g, cib_t, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=sn_gi, color_correct_shot_noise=False),
        angular_power_spectrum(lens_grid, cib_t, weights=w, structure=halo_struct, hmalpha=0.7, apply_color_correction=False),
        angular_power_spectrum(lens_grid, cib_t, weights=w, structure=halo_struct, hmalpha=0.7),
        angular_power_spectrum(lens_grid, cib_f, weights=w, structure=halo_struct, hmalpha=0.7),
        angular_power_spectrum(lens_grid, cib_t, cib_t2, weights=w, structure=halo_struct, hmalpha=0.7, is_auto=False),
    ))
    assert not gI_raw.color_corrected and gI_t.color_corrected and gI_t.color_correct_shot_noise and gI_f.color_corrected and not gI_f.color_correct_shot_noise
    assert II_t.color_correct_shot_noise is True and II_f.color_correct_shot_noise is False and II_ag.color_correct_shot_noise is True
    _ac(gI_t.cl_clust, gI_raw.cl_clust * cc_a[:, None], rtol=1e-13); _ac(gI_t.cl_shot, gI_raw.cl_shot * cc_a[:, None], rtol=1e-13)
    _ac(gI_f.cl_shot, gI_raw.cl_shot, rtol=1e-13)
    cc_outer = cc_a[:, None, None] * cc_a[None, :, None]
    _ac(II_t.cl_clust, II_raw.cl_clust * cc_outer, rtol=1e-13); _ac(II_t.cl_shot, II_raw.cl_shot * cc_outer, rtol=1e-13)
    _ac(II_f.cl_shot, jnp.broadcast_to(sn_ii[:, :, None], (2, 2, len(_ELL))), rtol=1e-13)

    with pytest.raises(ValueError, match="Conflicting color_correct_shot_noise"):
        angular_power_spectrum(lens_grid, cib_t, cib_f, weights=w, structure=halo_struct, hmalpha=0.7, is_auto=False)
    assert _quiet(lambda: angular_power_spectrum(lens_grid, cib_t, cib_f, weights=w, structure=halo_struct, hmalpha=0.7, is_auto=False, color_correct_shot_noise=False)).color_correct_shot_noise is False
    assert not gI_raw.color_correct_shot_noise
    for kw, msg in ((dict(limber_offset=0.0), "limber_offset"), (dict(interp_mode="lin_k"), "interp_mode")):
        with pytest.raises(ValueError, match=f"conflicts with weights.{msg}"):
            angular_power_spectrum(lens_grid, g, weights=w, structure=halo_struct, hmalpha=0.7, **kw)
    for kwargs, msg in ((dict(apply_color_correction="yes"), "apply_color_correction"), (dict(color_correct_shot_noise=1), "color_correct_shot_noise")):
        with pytest.raises(TypeError, match=msg):
            angular_power_spectrum(lens_grid, g, cib_t, weights=w, structure=halo_struct, hmalpha=0.7, **kwargs)  # type: ignore[arg-type]

# 10. observed_galaxy_auto_cl validation, caching, decomposition & warning
def test_observed_galaxy_auto_cl_contracts(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    g, g_nomag, cib2, _, mu, _, w = bundle
    def _check_bad_auto():
        cases = (
            (dict(gal_tracer=cib2), TypeError, "GalaxyTracer"), (dict(gal_tracer=g, mag_tracer="bad"), TypeError, "MagnificationTracer"),
            (dict(gal_tracer=g, cl_mumu="bad", structure=halo_struct), TypeError, "AngularPowerSpectrum"), (dict(gal_tracer=g_nomag), ValueError, "W_mu"),
        )
        for kw, exc, msg in cases:
            with pytest.raises(exc, match=msg):
                observed_galaxy_auto_cl(lens_grid, weights=w, **kw)  # type: ignore[arg-type]
    assert not [x for x in _capture_warnings(_check_bad_auto)[1] if "hmalpha" in str(x.message)]

    obs_hf, ws_hf = _capture_warnings(lambda: observed_galaxy_auto_cl(lens_grid, g, weights=w, structure=halo_struct, matter_model="halofit", shot_noise=3.0))
    assert len(ws_hf) == 1 and "hmalpha" in str(ws_hf[0].message) and obs_hf.units == "sr" and obs_hf.decomposition == "mixed" and not obs_hf.color_corrected
    obs_hm, cl_gg, cl_gmu, cl_mm, cl_mm_hf = _quiet(lambda: (
        observed_galaxy_auto_cl(lens_grid, g, weights=w, structure=halo_struct, matter_model="halo_model", hmalpha=0.7, shot_noise=3.0),
        angular_power_spectrum(lens_grid, g, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=0.0),
        angular_power_spectrum(lens_grid, g, mu, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=0.0),
        angular_power_spectrum(lens_grid, mu, weights=w, structure=halo_struct, hmalpha=0.7, shot_noise=0.0),
        angular_power_spectrum(lens_grid, g.magnification_tracer(lens_grid, matter_model="halofit"), weights=w, shot_noise=0.0),
    ))
    obs_cached = _quiet(lambda: observed_galaxy_auto_cl(lens_grid, g, weights=w, structure=halo_struct, matter_model="halofit", cl_mumu=cl_mm_hf, hmalpha=0.7, shot_noise=3.0))
    assert obs_hm.decomposition == "halo_model"
    _ac(obs_hm.cl_clust, cl_gg.cl_clust + 2.0 * cl_gmu.cl_clust + cl_mm.cl_clust, rtol=1e-13)
    _ac(obs_hm.cl_tot, obs_hm.cl_clust + 3.0, rtol=1e-13); _ac(obs_cached.cl_tot, obs_hf.cl_tot, rtol=1e-14)
    def _check_bad_mm():
        with pytest.raises(ValueError, match="only allowed for matter_model='halofit'"):
            observed_galaxy_auto_cl(lens_grid, g, weights=w, structure=halo_struct, matter_model="halo_model", cl_mumu=cl_mm)
        bad_cases = (
            (replace(cl_mm_hf, units="Jy"), "units"), (replace(cl_mm_hf, n_channels_b=2), "1x1"),
            (replace(cl_mm_hf, is_auto=False), "is_auto=True"), (replace(cl_mm_hf, projection="nonlimber"), "projection"),
            (replace(cl_mm_hf, oob_policy="clamp"), "oob_policy"), (replace(cl_mm_hf, color_corrected=True), "color corrections"),
            (replace(cl_mm_hf, decomposition="halo_model"), "decomposition"), (replace(cl_mm_hf, ell=_ELL[:-1]), "shape"),
            (replace(cl_mm_hf, ell=_ELL + 1.0), "values"), (replace(cl_mm_hf, limber_offset=0.0), "settings"), (replace(cl_mm_hf, interp_mode="lin_k"), "settings"),
        )
        for bad_mm, msg in bad_cases:
            with pytest.raises(ValueError, match=msg):
                observed_galaxy_auto_cl(lens_grid, g, weights=w, structure=halo_struct, matter_model="halofit", cl_mumu=bad_mm)
    _, mm_ws = _capture_warnings(_check_bad_mm)
    assert not [x for x in mm_ws if "hmalpha" in str(x.message)]

# 11. observed_galaxy_cib_cl validation, assembly, CC & decomposition
def test_observed_galaxy_cib_cl_contracts(lens_grid: CosmologyGrid, halo_struct: HaloStructure, bundle) -> None:
    g, g_nomag, cib2, cib1, mu, _, w = bundle
    cc, sn = jnp.array([1.15, 0.85], dtype=_F64), jnp.array([2.0, 5.0], dtype=_F64)
    cib_cc = _make_cib(lens_grid, (353.0, 545.0), color_correction=cc, cc_sn=True, name="cib_cc")
    def _check_bad_cib():
        for kw, exc, msg in (
            (dict(gal_tracer=cib2, cib_tracer=cib2), TypeError, "GalaxyTracer"), (dict(gal_tracer=g, cib_tracer=g), TypeError, "CIBTracer"),
            (dict(gal_tracer=g, cib_tracer=cib_cc, mag_tracer="bad"), TypeError, "MagnificationTracer"), (dict(gal_tracer=g_nomag, cib_tracer=cib_cc), ValueError, "W_mu"),
        ):
            with pytest.raises(exc, match=msg):
                observed_galaxy_cib_cl(lens_grid, weights=w, **kw)  # type: ignore[arg-type]
    _, bad_ws = _capture_warnings(_check_bad_cib)
    assert not [x for x in bad_ws if "hmalpha" in str(x.message)]

    obs_hf, ws_hf = _capture_warnings(lambda: observed_galaxy_cib_cl(lens_grid, g, cib_cc, weights=w, structure=halo_struct, matter_model="halofit", shot_noise=sn))
    assert len(ws_hf) == 1 and "hmalpha" in str(ws_hf[0].message) and obs_hf.units == "Jy" and obs_hf.decomposition == "mixed" and obs_hf.color_corrected
    obs_t, obs_f, raw_gI, raw_muI, obs_1b, obs_3d = _quiet(lambda: (
        observed_galaxy_cib_cl(lens_grid, g, cib_cc, weights=w, structure=halo_struct, matter_model="halo_model", hmalpha=0.7, shot_noise=sn, cib_units="MJy/sr"),
        observed_galaxy_cib_cl(lens_grid, g, cib_cc, weights=w, structure=halo_struct, matter_model="halo_model", hmalpha=0.7, shot_noise=sn, color_correct_shot_noise=False),
        angular_power_spectrum(lens_grid, g, cib_cc, weights=w, structure=halo_struct, hmalpha=0.7, apply_color_correction=False),
        angular_power_spectrum(lens_grid, mu, cib_cc, weights=w, structure=halo_struct, hmalpha=0.7, apply_color_correction=False),
        observed_galaxy_cib_cl(lens_grid, g, cib1, weights=w, structure=halo_struct, matter_model="halofit", hmalpha=0.7),
        observed_galaxy_cib_cl(lens_grid, g, cib_cc, weights=w, structure=halo_struct, matter_model="halofit", hmalpha=0.7, squeeze=False),
    ))
    assert obs_t.decomposition == "halo_model" and obs_t.units == "MJy" and obs_1b.shape == (1, len(_ELL)) and obs_3d.shape == (1, 2, len(_ELL))
    _ac(obs_t.cl_clust, 1e-6 * (raw_gI.cl_clust + raw_muI.cl_clust) * cc[:, None], rtol=1e-13)
    _ac(obs_t.cl_shot, jnp.broadcast_to(1e-6 * sn[:, None] * cc[:, None], (2, len(_ELL))), rtol=1e-13); _ac(obs_f.cl_shot, jnp.broadcast_to(sn[:, None], (2, len(_ELL))), rtol=1e-13)

# 12. Real CAMB Planck18 (massive neutrinos) + Planck HFI bandpasses & M21 SED smoke test
def test_camb_mnu_and_planck_bandpass_smoke(camb_grid_mnu: CosmologyGrid, planck_bandpasses_512: BandpassSet, m21_planck_sed_all: TabulatedSED) -> None:
    struct, g = compute_halo_structure(camb_grid_mnu), _make_galaxy(camb_grid_mnu, shot_noise=1e-6)
    cib_bp = _quiet(lambda: CIBTracer.from_model(camb_grid_mnu, struct, planck_bandpasses_512, color_correction="planck", emissivity_kwargs={"Nm_sub": 16}, name="cib_bp"))
    cib_m21 = _quiet(lambda: CIBTracer.from_model(camb_grid_mnu, struct, m21_planck_sed_all, color_correction="planck", emissivity_kwargs={"Nm_sub": 16}, name="cib_m21"))
    w = precompute_limber_weights(camb_grid_mnu, jnp.array([200.0, 600.0, 1200.0], dtype=_F64))
    cl_gg, cl_gI, cl_II = _quiet(lambda: (
        angular_power_spectrum(camb_grid_mnu, g, weights=w, structure=struct, hmalpha=0.7),
        observed_galaxy_cib_cl(camb_grid_mnu, g, cib_bp, weights=w, structure=struct, hmalpha=0.7),
        angular_power_spectrum(camb_grid_mnu, cib_m21, weights=w, structure=struct, hmalpha=0.7),
    ))
    for cl, unit in ((cl_gg, "sr"), (cl_gI, "Jy"), (cl_II, "Jy^2/sr")):
        assert cl.units == unit and cl.projection == "limber" and cl.cl_tot.dtype == _F64 and bool(jnp.all(jnp.isfinite(cl.cl_tot)))
    assert cl_gI.shape == (3, 3) and cl_II.shape == (6, 6, 3) and cl_gI.color_corrected and cl_II.color_corrected
