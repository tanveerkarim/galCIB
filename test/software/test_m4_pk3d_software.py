"""Software unit tests for Milestone 4, Unit 3: pure-JAX 3D power spectra (pk3d)."""

import ast
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB import powerspectra
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import HaloStructure, compute_halo_structure
from galCIB.physics.cib.emissivity import CIBEmissivity
from galCIB.physics.cib.sed import BandpassSet
from galCIB.physics.galaxy.models import HODOccupation
from galCIB.powerspectra import (
    DEFAULT_HMALPHA, VALID_DECOMPOSITIONS, PkBuilder, PowerSpectrum3D,
    combine_1h_2h, damp_one_halo, hmcode2020_kstar, one_halo_power_spectrum,
    power_spectrum_3d, tracer_effective_bias, two_halo_power_spectrum,
)
from galCIB.tracers import (
    CIBTracer, CMBLensingTracer, GalaxySurvey, GalaxyTracer, MagnificationTracer,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_F64 = jnp.float64
_TRACE_COUNT = 0
_ac, _eq = np.testing.assert_allclose, np.testing.assert_array_equal


def _make_u_sat(grid: CosmologyGrid, scale: float = 5.0) -> jax.Array:
    k_term = (grid.k[:, None, None] / scale) ** 2
    return 1.0 / (1.0 + k_term + 0.0 * grid.Mh[None, :, None] + 0.0 * grid.z[None, None, :])


def _make_galaxy(grid: CosmologyGrid, *, scale: float = 1.0, u_scale: float = 5.0) -> GalaxyTracer:
    pz = jnp.exp(-0.5 * ((grid.z - 1.2) / 0.45) ** 2)
    survey = GalaxySurvey.from_grid(grid, dndz_per_deg2=250.0 * pz, mag_alpha=jnp.full(grid.Nz, 1.8, dtype=_F64), name="galaxy")
    ncen = jnp.clip(scale * 0.1 * jnp.exp(-0.5 * ((grid.log10Mh - 12.0) / 0.6) ** 2), 0.0, 1.0)
    nsat_c = scale * 0.3 * jnp.maximum(0.0, grid.Mh / 1e13) ** 0.7
    ones_z = jnp.ones((1, grid.Nz), dtype=_F64)
    occ = HODOccupation(ncen=ncen[:, None] * ones_z, nsat=(ncen * nsat_c)[:, None] * ones_z, nsat_cond=nsat_c[:, None] * ones_z, strict_conformity=True)
    return GalaxyTracer.from_occupation(grid, survey, occ, _make_u_sat(grid, u_scale), normalize_to_dndz=True, name="galaxy")


def _make_cib(grid: CosmologyGrid, freqs: tuple[float, ...] = (353.0, 545.0)) -> CIBTracer:
    n_nu, n_m, n_z = len(freqs), grid.NMh, grid.Nz
    prof = jnp.exp(-0.5 * ((grid.log10Mh - 12.2) / 0.8) ** 2)[None, :, None]
    dj_c = jnp.arange(1, n_nu + 1, dtype=_F64)[:, None, None] * prof * (1.0 + 0.1 * grid.z)[None, None, :]
    sfr = jnp.ones((n_m, n_z), dtype=_F64)
    emiss = CIBEmissivity(
        dj_cen=dj_c, dj_sub=0.25 * dj_c, snu=jnp.ones((n_nu, n_z), dtype=_F64),
        sfr_cen=sfr, sfr_sub=0.25 * sfr, ncen_ir=sfr,
        nu_eff_ghz=freqs, kennicutt_k=1e-10, use_little_h=grid.use_little_h,
    )
    return CIBTracer.from_emissivity(grid, emiss, _make_u_sat(grid), name="cib")


def _with_nl(grid: CosmologyGrid, chi_star: float) -> CosmologyGrid:
    pk_nl = grid.pk_grid * (1.0 + 0.25 * (grid.k[:, None] / grid.k.max()))
    return grid.with_overrides(chi_star=chi_star, pk_nl_grid=pk_nl)


def _h_flip_kwargs(grid: CosmologyGrid, *, to_h: bool, pk_scale: float = 1.0) -> dict:
    f = float(grid.h) if to_h else 1.0 / float(grid.h)
    return dict(use_little_h=to_h, k=grid.k / f, Mh=grid.Mh * f, chi=grid.chi * f,
                pk_grid=pk_scale * grid.pk_grid * (f**3), pk_cb_grid=grid.pk_cb_grid * (f**3),
                hmf_grid=grid.hmf_grid / (f**3))


def _capture_warnings(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        return fn(), [w for w in rec if issubclass(w.category, UserWarning)]


# Module-level JIT / vmap helpers to avoid redundant XLA compilations.
@jax.jit
def _jit_pk3d_counted(grid, struct, ta, tb, alpha):
    global _TRACE_COUNT
    _TRACE_COUNT += 1
    return power_spectrum_3d(grid, ta, tb, structure=struct, hmalpha=alpha)

_JIT_PK3D_NL = jax.jit(lambda g, s, a, b: power_spectrum_3d(g, a, b, structure=s))
_JIT_PK3D_AB = jax.jit(lambda g, s, a, b, al: power_spectrum_3d(g, a, b, structure=s, hmalpha=al))
_JIT_PK3D_AB_FALSE = jax.jit(lambda g, s, a, b, al: power_spectrum_3d(g, a, b, structure=s, hmalpha=al, is_auto=False))
_JIT_PK3D_DAMP = jax.jit(lambda g, s, a, ks: power_spectrum_3d(g, a, structure=s, hmalpha=0.7, one_halo_damping=ks))
_JIT_COMBINE = jax.jit(lambda p1, p2, a: combine_1h_2h(p1, p2, hmalpha=a))
_VMAP_PK3D_ALPHA = jax.jit(jax.vmap(lambda g, s, a, al: power_spectrum_3d(g, a, structure=s, hmalpha=al), in_axes=(None, None, None, 0)))
_VMAP_PK3D_DAMP = jax.jit(jax.vmap(lambda g, s, a, ks: power_spectrum_3d(g, a, structure=s, hmalpha=0.7, one_halo_damping=ks), in_axes=(None, None, None, 0)))
_VMAP_PK3D_GI_ALPHA = jax.jit(jax.vmap(lambda g, s, a, b, al: power_spectrum_3d(g, a, b, structure=s, hmalpha=al), in_axes=(None, None, None, None, 0)))
_VMAP_PK3D_AB_AUTO = jax.jit(jax.vmap(lambda g, s, a, b, al: power_spectrum_3d(g, a, b, structure=s, hmalpha=al, is_auto=True), in_axes=(None, None, None, None, 0)))
_VMAP_PK3D_NL_AUTO = jax.jit(jax.vmap(lambda g, pk: power_spectrum_3d(g, CMBLensingTracer.from_grid(g, matter_model="halofit", pk_nl=pk)).p_tot, in_axes=(None, 0)))
_VMAP_PK3D_DISC_NL = jax.jit(jax.vmap(lambda g, s, ga, pk: power_spectrum_3d(g, ga, CMBLensingTracer.from_grid(g, matter_model="halofit", pk_nl=pk), structure=s).p_tot, in_axes=(None, None, None, 0)))
_VMAP_PK3D_WMU = jax.jit(jax.vmap(lambda g, s, ga, w: power_spectrum_3d(g, ga, MagnificationTracer.from_window(g, w, structure=s, matter_model="halo_model"), structure=s, hmalpha=0.7).p_tot, in_axes=(None, None, None, 0)))

@pytest.fixture(scope="module")
def lens_grid(synthetic_grid: CosmologyGrid) -> CosmologyGrid: return _with_nl(synthetic_grid, 13870.5)

@pytest.fixture(scope="module")
def lens_grid_h(synthetic_grid_h: CosmologyGrid) -> CosmologyGrid: return _with_nl(synthetic_grid_h, 13870.5 * float(synthetic_grid_h.h))

@pytest.fixture(scope="module")
def halo_struct(lens_grid: CosmologyGrid) -> HaloStructure: return compute_halo_structure(lens_grid)

@pytest.fixture(scope="module")
def halo_struct_h(lens_grid_h: CosmologyGrid) -> HaloStructure: return compute_halo_structure(lens_grid_h)

@pytest.fixture(scope="module")
def base_tracers(lens_grid: CosmologyGrid, halo_struct: HaloStructure):
    g = _make_galaxy(lens_grid)
    cib2, cib1 = _make_cib(lens_grid, (353.0, 545.0)), _make_cib(lens_grid, (353.0,))
    mu = g.magnification_tracer(lens_grid, structure=halo_struct, matter_model="halo_model")
    return g, cib2, cib1, mu, CMBLensingTracer.from_grid(lens_grid, matter_model="halofit")


# 1. Public exports & module hygiene
def test_exports_and_module_hygiene() -> None:
    expected = {
        "DEFAULT_HMALPHA", "VALID_DECOMPOSITIONS", "PowerSpectrum3D", "combine_1h_2h",
        "damp_one_halo", "hmcode2020_kstar", "one_halo_power_spectrum",
        "two_halo_power_spectrum", "power_spectrum_3d", "tracer_effective_bias",
    }
    assert expected.issubset(powerspectra.__all__) and expected.issubset(galCIB.__all__)
    assert "PkBuilder" in powerspectra.__all__ and galCIB.PkBuilder is PkBuilder
    for name in expected:
        assert getattr(galCIB, name) is getattr(powerspectra, name), f"Mismatch for {name}"
    assert DEFAULT_HMALPHA == 0.7 and VALID_DECOMPOSITIONS == ("halo_model", "nonlinear_field")
    pk3d_path = _REPO_ROOT / "src" / "galCIB" / "powerspectra" / "pk3d.py"
    src = pk3d_path.read_text(encoding="utf-8")
    assert not re.search(r"(/global/|/pscratch/|/Users/|/home/)", src)
    for node in ast.walk(ast.parse(src, filename=str(pk3d_path))):
        mods = [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else ([a.name for a in node.names] if isinstance(node, ast.Import) else [])
        for mod in mods:
            assert mod != "galCIB" and not mod.startswith(("galCIB.", "jax._src", "jax.experimental", "jax.extend"))


# 2. PowerSpectrum3D pytree, units & metadata
def test_power_spectrum_3d_pytree_and_metadata(
    lens_grid: CosmologyGrid, halo_struct: HaloStructure,
    lens_grid_h: CosmologyGrid, halo_struct_h: HaloStructure, base_tracers,
) -> None:
    g, _, _, _, k_nl = base_tracers
    g_h = _make_galaxy(lens_grid_h)
    ps_hm = power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7)
    ps_4d = power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, squeeze=False)
    ps_h = power_spectrum_3d(lens_grid_h, g_h, structure=halo_struct_h, hmalpha=0.7)
    ps_nl = power_spectrum_3d(lens_grid, k_nl)

    assert ps_hm.units == "cMpc^3" and ps_h.units == "(cMpc/h)^3"
    assert ps_hm.decomposition == "halo_model" and ps_nl.decomposition == "nonlinear_field"
    assert ps_hm.shape == (lens_grid.Nk, lens_grid.Nz)
    assert ps_4d.shape == (1, 1, lens_grid.Nk, lens_grid.Nz)
    assert ps_hm.squeezed is True and ps_4d.squeezed is False
    for attr in ("p_1h_4d", "p_2h_4d", "p_tot_4d"):
        assert getattr(ps_hm, attr).shape == ps_4d.shape == getattr(ps_4d, attr).shape
    _eq(ps_hm.p_tot_4d, ps_4d.p_tot_4d)
    _eq(ps_nl.p_1h, jnp.zeros_like(ps_nl.p_tot))
    _eq(ps_nl.p_2h, ps_nl.p_tot)
    with pytest.raises(FrozenInstanceError):
        ps_hm.tracer_a = "mutated"  # type: ignore[misc]

    leaves, treedef = jax.tree_util.tree_flatten(ps_hm)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert (restored.units, restored.decomposition, restored.is_auto) == (ps_hm.units, ps_hm.decomposition, ps_hm.is_auto)
    _eq(restored.p_tot, ps_hm.p_tot)
    shaped = jax.eval_shape(lambda x, y: power_spectrum_3d(x, y, structure=halo_struct, hmalpha=0.7), lens_grid, g)
    assert isinstance(shaped, PowerSpectrum3D) and shaped.p_tot.shape == ps_hm.shape


# 3. DEFAULT_HMALPHA warning semantics (damped & undamped) & validation
def test_hmalpha_warning_semantics_and_validation(lens_grid: CosmologyGrid, halo_struct: HaloStructure, base_tracers) -> None:
    g, _, _, _, k_nl = base_tracers
    p1, p2 = jnp.array([1.0, 4.0], dtype=_F64), jnp.array([2.0, 3.0], dtype=_F64)
    _, w_comb = _capture_warnings(lambda: combine_1h_2h(p1, p2))
    _, w_damp = _capture_warnings(lambda: power_spectrum_3d(lens_grid, g, structure=halo_struct))
    _, w_undamp = _capture_warnings(lambda: power_spectrum_3d(lens_grid, g, structure=halo_struct, one_halo_damping=False))
    assert any("hmalpha=0.7" in str(w.message) and "3-19%" in str(w.message) for w in w_comb)
    assert any("one_halo_damping=True" in str(w.message) and "Mead+2021" in str(w.message) for w in w_damp)
    assert any("3-19%" in str(w.message) and "WITHOUT" in str(w.message) for w in w_undamp)
    for fn in (
        lambda: combine_1h_2h(p1, p2, hmalpha=0.7), lambda: combine_1h_2h(p1, p2, hmalpha=1.0),
        lambda: power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7),
        lambda: power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=1.0),
        lambda: power_spectrum_3d(lens_grid, k_nl), lambda: power_spectrum_3d(lens_grid, g, k_nl, structure=halo_struct),
    ):
        assert not _capture_warnings(fn)[1]
    with pytest.raises(TypeError, match="bool"):
        combine_1h_2h(p1, p2, hmalpha=True)
    for bad in (0.0, -0.5, float("nan"), float("inf"), jnp.asarray(-1.0)):
        with pytest.raises(ValueError, match="finite and strictly positive"):
            combine_1h_2h(p1, p2, hmalpha=bad)
        with pytest.raises(ValueError, match="finite and strictly positive"):
            power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=bad)
    for bad_jit in (0.0, -0.5, float("nan"), float("inf")):
        assert bool(jnp.all(jnp.isnan(_JIT_COMBINE(p1, p2, jnp.asarray(bad_jit, dtype=_F64)))))
    neg = jnp.array([-1.0, 2.0], dtype=_F64)
    assert bool(jnp.isnan(combine_1h_2h(neg, p2, hmalpha=1.0)[0])) and bool(jnp.isnan(_JIT_COMBINE(neg, p2, jnp.asarray(1.0, dtype=_F64))[0]))


# 4. Channel squeezing & single-band CIB preservation
def test_channel_squeezing_and_single_band_cib(
    lens_grid: CosmologyGrid, halo_struct: HaloStructure,
    planck_bandpasses_512: BandpassSet, base_tracers,
) -> None:
    nk, nz = lens_grid.Nk, lens_grid.Nz
    g, cib2, cib1, mu, k_nl = base_tracers
    cib_bp = CIBTracer.from_model(lens_grid, halo_struct, planck_bandpasses_512, color_correction="planck")
    assert cib_bp.n_channels == 3
    assert power_spectrum_3d(lens_grid, g, cib_bp, structure=halo_struct, hmalpha=0.7).shape == (3, nk, nz)

    expected_pairs = [
        (g, None, (nk, nz)), (g, mu, (nk, nz)), (mu, None, (nk, nz)), (k_nl, None, (nk, nz)),
        (g, cib2, (2, nk, nz)), (cib2, g, (2, nk, nz)), (cib2, mu, (2, nk, nz)), (mu, cib2, (2, nk, nz)),
        (cib2, k_nl, (2, nk, nz)), (k_nl, cib2, (2, nk, nz)), (cib2, None, (2, 2, nk, nz)),
        (g, cib1, (1, nk, nz)), (cib1, g, (1, nk, nz)), (cib1, None, (1, 1, nk, nz)),
    ]
    for ta, tb, exp in expected_pairs:
        assert power_spectrum_3d(lens_grid, ta, tb, structure=halo_struct, hmalpha=0.7).shape == exp
        assert power_spectrum_3d(lens_grid, ta, tb, structure=halo_struct, hmalpha=0.7, squeeze=False).shape == (
            ta.n_channels, ta.n_channels if tb is None else tb.n_channels, nk, nz
        )


# 5. F1: same-class discrete guard (eager + jit), is_auto & include_cross_cen_cen validation
def test_is_auto_resolution_and_guards(lens_grid: CosmologyGrid, halo_struct: HaloStructure, base_tracers) -> None:
    g1, cib2, cib1, mu1, k1 = base_tracers
    g1_copy, cib545 = _make_galaxy(lens_grid), _make_cib(lens_grid, (545.0,))
    assert power_spectrum_3d(lens_grid, g1, structure=halo_struct, hmalpha=0.7).is_auto is True
    assert power_spectrum_3d(lens_grid, g1, g1, structure=halo_struct, hmalpha=0.7, is_auto=True).is_auto is True
    assert power_spectrum_3d(lens_grid, g1, g1, structure=halo_struct, hmalpha=0.7, is_auto=False).is_auto is False
    for ta, tb in ((g1, g1), (g1, g1_copy), (cib1, cib545)):
        with pytest.raises(ValueError, match="two discrete tracers of type"):
            power_spectrum_3d(lens_grid, ta, tb, structure=halo_struct, hmalpha=0.7)
        with pytest.raises(ValueError, match="two discrete tracers of type"):
            _JIT_PK3D_AB(lens_grid, halo_struct, ta, tb, jnp.asarray(0.7, dtype=_F64))
    with pytest.raises(ValueError, match="explicit tracer_b"):
        power_spectrum_3d(lens_grid, g1, structure=halo_struct, hmalpha=0.7, is_auto=False)
    for bad_fn, pat in (
        (lambda: power_spectrum_3d(lens_grid, g1, structure=halo_struct, hmalpha=0.7, is_auto=1), "bool or None"),
        (lambda: power_spectrum_3d(lens_grid, g1, cib2, structure=halo_struct, hmalpha=0.7, include_cross_cen_cen=1), "must be a bool"),
        (lambda: one_halo_power_spectrum(lens_grid, g1, cib2, include_cross_cen_cen=1), "must be a bool"),
    ):
        with pytest.raises(TypeError, match=pat):
            bad_fn()
    with pytest.raises(ValueError, match="invalid for discrete auto-spectra"):
        power_spectrum_3d(lens_grid, g1, structure=halo_struct, hmalpha=0.7, include_cross_cen_cen=True)
    ps_cross = power_spectrum_3d(lens_grid, g1, g1_copy, structure=halo_struct, hmalpha=0.7, is_auto=False)
    ps_auto_c = power_spectrum_3d(lens_grid, g1, g1_copy, structure=halo_struct, hmalpha=0.7, is_auto=True)
    ps_auto_s = power_spectrum_3d(lens_grid, g1, structure=halo_struct, hmalpha=0.7)
    assert ps_cross.is_auto is False and ps_auto_c.is_auto is True
    _ac(ps_auto_c.p_1h, ps_auto_s.p_1h, rtol=1e-12, atol=1e-15)
    assert not np.allclose(ps_cross.p_1h, ps_auto_s.p_1h)
    hk = g1.halo_kernel
    mu2 = MagnificationTracer.from_window(lens_grid, g1.W_mu, structure=halo_struct, matter_model="halo_model", u_m=2.0 * _make_u_sat(lens_grid))
    k2 = CMBLensingTracer.from_grid(lens_grid, matter_model="halofit", pk_nl=2.0 * lens_grid.pk_nl_grid)
    for ta, bad_copy, pat in (
        (g1, _make_galaxy(lens_grid, scale=2.0), r"differ"), (g1, _make_galaxy(lens_grid, u_scale=10.0), r"u_sat"),
        (g1, replace(g1, halo_kernel=replace(hk, w_cs_1h=None, w_ss_1h=None)), r"w_cs_1h"),
        (g1, replace(g1, halo_kernel=replace(hk, w_cen=hk.w_cen * 1.1)), r"w_cen"),
        (g1, replace(g1, halo_kernel=replace(hk, w_sat=hk.w_sat * 1.1)), r"w_sat"),
        (g1, replace(g1, halo_kernel=replace(hk, w_cs_1h=hk.w_cs_1h * 1.1)), r"w_cs_1h"),
        (g1, replace(g1, halo_kernel=replace(hk, w_ss_1h=hk.w_ss_1h * 1.1)), r"w_ss_1h"),
        (mu1, mu2, r"u_cont"), (k1, k2, r"pk_nl"),
    ):
        with pytest.raises(ValueError, match=pat):
            power_spectrum_3d(lens_grid, ta, bad_copy, structure=halo_struct, hmalpha=0.7, is_auto=True)


# 6. Error paths: mixing continuous/nonlinear_field & invalid structure/units
def test_error_paths_mixing_structure_and_units(
    lens_grid: CosmologyGrid, lens_grid_h: CosmologyGrid,
    halo_struct: HaloStructure, halo_struct_h: HaloStructure, base_tracers,
) -> None:
    g, _, _, mu_cont, k_nl = base_tracers
    g_h = _make_galaxy(lens_grid_h)
    struct_mm = compute_halo_structure(lens_grid, use_cb=False)
    bad_shape = replace(
        halo_struct, r_delta=halo_struct.r_delta[:-1], c=halo_struct.c[:-1],
        r_s=halo_struct.r_s[:-1], nu=halo_struct.nu[:-1], b_h=halo_struct.b_h[:-1],
    )
    for pair in ((mu_cont, k_nl), (k_nl, mu_cont)):
        with pytest.raises(ValueError, match="continuous.*nonlinear_field"):
            power_spectrum_3d(lens_grid, pair[0], pair[1], structure=halo_struct)
    for fn in (
        lambda: one_halo_power_spectrum(lens_grid, k_nl),
        lambda: one_halo_power_spectrum(lens_grid, g, k_nl),
        lambda: two_halo_power_spectrum(lens_grid, halo_struct, k_nl),
        lambda: two_halo_power_spectrum(lens_grid, halo_struct, g, k_nl),
        lambda: tracer_effective_bias(lens_grid, halo_struct, mu_cont),
        lambda: tracer_effective_bias(lens_grid, halo_struct, k_nl),
        lambda: power_spectrum_3d(lens_grid, g, structure=None, hmalpha=0.7),
        lambda: power_spectrum_3d(lens_grid, g, k_nl, structure=None),
        lambda: power_spectrum_3d(lens_grid, g, structure=bad_shape, hmalpha=0.7),
        lambda: power_spectrum_3d(lens_grid, g, structure=struct_mm, hmalpha=0.7),
        lambda: power_spectrum_3d(lens_grid, g_h, structure=halo_struct_h, hmalpha=0.7),
        lambda: power_spectrum_3d(lens_grid, g, g_h, structure=halo_struct, hmalpha=0.7),
    ):
        with pytest.raises(ValueError):
            fn()
    with pytest.raises(TypeError, match="HaloStructure"):
        power_spectrum_3d(lens_grid, g, structure="not_a_structure", hmalpha=0.7)  # type: ignore[arg-type]


# 7. F2: hmcode2020_kstar, damp_one_halo & one_halo_damping validation + jit/vmap
def test_one_halo_damping_contracts_and_vmap(lens_grid: CosmologyGrid, halo_struct: HaloStructure, base_tracers) -> None:
    g, _, _, _, k_nl = base_tracers
    ks_cb = hmcode2020_kstar(lens_grid, use_cb=True)
    assert ks_cb.shape == (lens_grid.Nz,) and ks_cb.dtype == _F64 and bool(jnp.all(ks_cb > 0.0))
    err_cases = [
        (lambda: hmcode2020_kstar(lens_grid, use_cb=1), TypeError, "use_cb must be a bool"),  # type: ignore[arg-type]
        (lambda: damp_one_halo(lens_grid.k[:-1], jnp.ones((lens_grid.Nk, lens_grid.Nz)), ks_cb), ValueError, "1D k length"),
        (lambda: damp_one_halo(lens_grid.k, jnp.ones((lens_grid.Nk, lens_grid.Nz)), ks_cb[:-1]), ValueError, "1D k_star length"),
        (lambda: power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, one_halo_damping=None), TypeError, "got None"),  # type: ignore[arg-type]
        (lambda: jax.jit(lambda d: power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, one_halo_damping=d))(True), TypeError, "boolean array/tracer"),
        (lambda: jax.jit(lambda d: power_spectrum_3d(lens_grid, k_nl, one_halo_damping=d))(True), TypeError, "boolean array/tracer"),
        (lambda: power_spectrum_3d(lens_grid, k_nl, one_halo_damping=-0.1), ValueError, ""),
        *[(lambda b=b: power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, one_halo_damping=b), ValueError, "") for b in (-0.1, float("nan"), float("inf"), jnp.ones((3,)))],
    ]
    for fn, exc, pat in err_cases:
        with pytest.raises(exc, match=pat or None):
            fn()
    # R2-F5: np.bool_ behaves identically to Python bool on halo_model and nonlinear_field.
    for flag, py_flag in ((np.True_, True), (np.False_, False)):
        _eq(power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, one_halo_damping=flag).p_1h,
            power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, one_halo_damping=py_flag).p_1h)
    _eq(power_spectrum_3d(lens_grid, k_nl, one_halo_damping=np.True_).p_tot, power_spectrum_3d(lens_grid, k_nl).p_tot)
    ks_1d, ks_2d = ks_cb, jnp.broadcast_to(ks_cb[None, :], (lens_grid.Nk, lens_grid.Nz))
    assert power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, one_halo_damping=0.05).p_tot.dtype == _F64
    _ac(_JIT_PK3D_DAMP(lens_grid, halo_struct, g, ks_1d).p_tot, _JIT_PK3D_DAMP(lens_grid, halo_struct, g, ks_2d).p_tot, rtol=1e-13, atol=0.0)
    ks_batch = jnp.asarray([0.02, 0.05, 0.1], dtype=_F64)
    pv = _VMAP_PK3D_DAMP(lens_grid, halo_struct, g, ks_batch)
    for i, ksv in enumerate(ks_batch):
        _ac(pv.p_tot[i], power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.7, one_halo_damping=float(ksv)).p_tot, rtol=1e-12)


# 8. float64 dtype preservation & caller purity
def test_dtype_preservation_and_caller_purity(
    lens_grid: CosmologyGrid, halo_struct: HaloStructure, base_tracers,
) -> None:
    g, cib, _, _, k_nl = base_tracers
    w_cen_orig, pk_orig = np.array(g.halo_kernel.w_cen), np.array(lens_grid.pk_grid)
    ps = power_spectrum_3d(lens_grid, g, cib, structure=halo_struct, hmalpha=0.7)
    ps_nl = power_spectrum_3d(lens_grid, g, k_nl, structure=halo_struct)
    b_eff = tracer_effective_bias(lens_grid, halo_struct, g)
    c_out = combine_1h_2h(ps.p_1h, ps.p_2h, hmalpha=0.7)
    for arr in (ps.p_1h, ps.p_2h, ps.p_tot, ps_nl.p_1h, ps_nl.p_2h, ps_nl.p_tot, b_eff, c_out):
        assert arr.dtype == _F64
    _eq(g.halo_kernel.w_cen, w_cen_orig)
    _eq(lens_grid.pk_grid, pk_orig)


# 9. jax.jit compile-once stability & eager parity
def test_jit_compile_once_and_eager_parity(
    lens_grid: CosmologyGrid, halo_struct: HaloStructure, base_tracers,
) -> None:
    global _TRACE_COUNT
    g1, cib1, _, _, k_nl = base_tracers
    g2, cib2 = _make_galaxy(lens_grid, scale=2.0), _make_cib(lens_grid)
    _TRACE_COUNT = 0
    ps_j1 = _jit_pk3d_counted(lens_grid, halo_struct, g1, cib1, jnp.asarray(0.7, dtype=_F64))
    ps_j2 = _jit_pk3d_counted(lens_grid, halo_struct, g2, cib2, jnp.asarray(1.3, dtype=_F64))
    assert _TRACE_COUNT == 1, f"Expected single XLA trace, got {_TRACE_COUNT}"
    ps_e1 = power_spectrum_3d(lens_grid, g1, cib1, structure=halo_struct, hmalpha=0.7)
    ps_e2 = power_spectrum_3d(lens_grid, g2, cib2, structure=halo_struct, hmalpha=1.3)
    for attr in ("p_1h", "p_2h", "p_tot"):
        _ac(getattr(ps_j1, attr), getattr(ps_e1, attr), rtol=1e-13, atol=0.0)
        _ac(getattr(ps_j2, attr), getattr(ps_e2, attr), rtol=1e-13, atol=0.0)
    ps_nl_j = _JIT_PK3D_NL(lens_grid, halo_struct, g1, k_nl)
    _ac(ps_nl_j.p_tot, power_spectrum_3d(lens_grid, g1, k_nl, structure=halo_struct).p_tot, rtol=1e-13)


# 10. jax.vmap parity over hmalpha and tracer leaves
def test_vmap_parity_hmalpha_and_tracer_leaves(
    lens_grid: CosmologyGrid, halo_struct: HaloStructure, base_tracers,
) -> None:
    g = base_tracers[0]
    alphas = jnp.asarray([0.5, 0.7, 1.0, 1.5], dtype=_F64)
    ps_v = _VMAP_PK3D_ALPHA(lens_grid, halo_struct, g, alphas)
    for i, a in enumerate(alphas):
        _ac(ps_v.p_tot[i], power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=float(a)).p_tot, rtol=1e-12)

    pk_batch = jnp.stack([lens_grid.pk_nl_grid * s for s in (0.8, 1.0, 1.3)], axis=0)
    auto_v, cross_v = _VMAP_PK3D_NL_AUTO(lens_grid, pk_batch), _VMAP_PK3D_DISC_NL(lens_grid, halo_struct, g, pk_batch)
    for i in range(pk_batch.shape[0]):
        k_i = CMBLensingTracer.from_grid(lens_grid, matter_model="halofit", pk_nl=pk_batch[i])
        _ac(auto_v[i], power_spectrum_3d(lens_grid, k_i).p_tot, rtol=1e-12)
        _ac(cross_v[i], power_spectrum_3d(lens_grid, g, k_i, structure=halo_struct).p_tot, rtol=1e-12)

    w_batch = jnp.stack([g.W_mu * s for s in (0.5, 1.0, 2.0)], axis=0)
    w_v = _VMAP_PK3D_WMU(lens_grid, halo_struct, g, w_batch)
    for i in range(w_batch.shape[0]):
        mu_i = MagnificationTracer.from_window(lens_grid, w_batch[i], structure=halo_struct, matter_model="halo_model")
        _ac(w_v[i], power_spectrum_3d(lens_grid, g, mu_i, structure=halo_struct, hmalpha=0.7).p_tot, rtol=1e-12)


# 11. Explicit is_auto under jit/vmap & vmap-safe p_*_4d reshaping
def test_jit_and_vmap_same_tracer_preserves_is_auto(
    lens_grid: CosmologyGrid, halo_struct: HaloStructure, base_tracers,
) -> None:
    g, cib2, _, _, _ = base_tracers
    nk, nz = lens_grid.Nk, lens_grid.Nz
    ref = power_spectrum_3d(lens_grid, g, structure=halo_struct, hmalpha=0.5)
    # Implicit (g, g) raises identically under jit; explicit is_auto=False/True work.
    with pytest.raises(ValueError, match="two discrete tracers of type"):
        _JIT_PK3D_AB(lens_grid, halo_struct, g, g, jnp.asarray(0.5, dtype=_F64))
    ps_cross_jit = _JIT_PK3D_AB_FALSE(lens_grid, halo_struct, g, g, jnp.asarray(0.5, dtype=_F64))
    assert ps_cross_jit.is_auto is False
    ps_auto_vmap = _VMAP_PK3D_AB_AUTO(lens_grid, halo_struct, g, g, jnp.asarray([0.5, 0.7], dtype=_F64))
    assert ps_auto_vmap.is_auto is True and ps_auto_vmap.p_tot_4d.shape == (2, 1, 1, nk, nz)
    _ac(ps_auto_vmap.p_1h[0], ref.p_1h, rtol=1e-12, atol=0.0)
    ps_gi_vmap = _VMAP_PK3D_GI_ALPHA(lens_grid, halo_struct, g, cib2, jnp.asarray([0.5, 0.7], dtype=_F64))
    assert ps_gi_vmap.p_tot_4d.shape == (2, 1, 2, nk, nz)


# 12. R2-1 & F3 regression on CosmologyGrid.with_overrides(pk_nl_grid)
def test_with_overrides_pk_nl_r2_1_regression(lens_grid: CosmologyGrid, lens_grid_h: CosmologyGrid) -> None:
    h = float(lens_grid.h)
    g_to_h, w_ph = _capture_warnings(lambda: lens_grid.with_overrides(**_h_flip_kwargs(lens_grid, to_h=True)))
    assert g_to_h.pk_nl_grid is not None and not any("Dropping stale pk_nl_grid" in str(w.message) for w in w_ph)
    _ac(g_to_h.pk_nl_grid, lens_grid.pk_nl_grid * (h**3), rtol=1e-12)
    g_to_p, w_pp = _capture_warnings(lambda: lens_grid_h.with_overrides(**_h_flip_kwargs(lens_grid_h, to_h=False)))
    assert g_to_p.pk_nl_grid is not None and not any("Dropping stale pk_nl_grid" in str(w.message) for w in w_pp)
    _ac(g_to_p.pk_nl_grid, lens_grid_h.pk_nl_grid / (h**3), rtol=1e-12)
    bad_nonfin = {**_h_flip_kwargs(lens_grid, to_h=True), "pk_grid": jnp.full_like(lens_grid.pk_grid, jnp.nan)}
    bad_cb = {**_h_flip_kwargs(lens_grid, to_h=True), "pk_cb_grid": lens_grid.pk_cb_grid[:-1, :]}
    for kw in (
        _h_flip_kwargs(lens_grid, to_h=True, pk_scale=2.0), bad_nonfin,
        {"pk_grid": 2.0 * lens_grid.pk_grid}, {"Ode0": 0.65}, {"Ok0": 0.05},
        {"Om_z": lens_grid.Om_z * 1.01}, {"Ocb_z": lens_grid.Ocb_z * 0.99},
        {"mean_density0": lens_grid.mean_density0 * 1.01},
        {"mean_cb_density0": lens_grid.mean_cb_density0 * 1.01},
        {"rho_crit": lens_grid.rho_crit * 1.01},
    ):
        dropped, w_drop = _capture_warnings(lambda kw=kw: lens_grid.with_overrides(**kw))
        assert dropped.pk_nl_grid is None and any("Dropping stale pk_nl_grid" in str(w.message) for w in w_drop)
    dropped_h, w_h = _capture_warnings(lambda: lens_grid_h.with_overrides(**_h_flip_kwargs(lens_grid_h, to_h=False, pk_scale=2.0)))
    assert dropped_h.pk_nl_grid is None and any("Dropping stale pk_nl_grid" in str(w.message) for w in w_h)
    with pytest.raises(ValueError, match="Unknown CosmologyGrid override"):
        lens_grid.with_overrides(h=0.7)
    with pytest.raises(ValueError, match="shape"):
        lens_grid.with_overrides(**bad_cb)
