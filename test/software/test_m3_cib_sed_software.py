"""Software unit tests for Unit 2: ``galCIB.physics.cib.sed``.

Covers public exports, ``ModelSpec``/``SED_REGISTRY`` schemas and JSON
round-trips, ``BandpassSet`` and ``TabulatedSED`` pytree/validation contracts,
explicit Planck loaders, Y23/M21 parameter resolution and domain checks,
``jax.jit``/``jax.vmap``/``jax.eval_shape`` stability, and AST source hygiene.
"""

import ast
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from types import MappingProxyType
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from galCIB.cosmology.grid import CosmologyGrid
from galCIB.params.registry import ModelRegistry
from galCIB.params.spec import ModelSpec
from galCIB.physics import cib
from galCIB.physics.cib import (
    M21_SED_SPEC, SED_REGISTRY, Y23_SED_SPEC, BandpassSet, TabulatedSED,
    bandpass_doppler_alpha_y23, doppler_alpha_y23, load_m21_planck_sed,
    load_planck_bandpasses, nu0_y23, sed_m21, sed_y23, theta_y23,
)
from galCIB.physics.cib import sed as sed_mod

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FILTER_DIR = _REPO_ROOT / "data" / "minimal" / "filters"
_M21_FITS = _REPO_ROOT / "data" / "minimal" / "cib" / "filtered_snu_planck.fits"

# Reusable module-level JIT callables (avoid repeated XLA compilation per test).
_JIT_NU0, _JIT_THETA, _JIT_ALPHA = jax.jit(nu0_y23), jax.jit(theta_y23), jax.jit(doppler_alpha_y23)
_JIT_SED_Y23, _JIT_BP_ALPHA, _JIT_SED_M21 = jax.jit(sed_y23), jax.jit(bandpass_doppler_alpha_y23), jax.jit(sed_m21)
_JIT_TAB_EVAL = jax.jit(lambda tab, z: tab.evaluate(z))
_VMAP_AXES = {"log10L0": None, "beta_dust": None, "T0": 0, "alpha_dust": None, "gamma_dust": None}
_JIT_VMAP_SED = jax.jit(jax.vmap(sed_y23, in_axes=(None, None, _VMAP_AXES)))
_JIT_VMAP_ALPHA = jax.jit(jax.vmap(bandpass_doppler_alpha_y23, in_axes=(None, None, _VMAP_AXES)))


def _make_synth_tab(extrapolate: bool = False) -> TabulatedSED:
    z = np.array([0.1, 0.5, 1.0, 2.0, 3.5], dtype=np.float64)
    snu = np.vstack([1e-26 * (1.0 + z) ** -1.5, 5e-26 * (1.0 + z) ** -1.2])
    return TabulatedSED.from_table(z, snu, (353.0, 545.0), extrapolate=extrapolate)


# --- 1. Public exports, SED_REGISTRY, and ModelSpec schemas ---


def test_public_exports_and_sed_registry(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    expected = {
        "M21_SED_SPEC", "SED_REGISTRY", "Y23_SED_SPEC", "BandpassSet",
        "SEDModelFn", "TabulatedSED", "bandpass_doppler_alpha_y23",
        "doppler_alpha_y23", "load_m21_planck_sed", "load_planck_bandpasses",
        "nu0_y23", "sed_m21", "sed_y23", "theta_y23",
    }
    assert expected.issubset(set(cib.__all__))
    for name in expected:
        assert getattr(cib, name) is getattr(sed_mod, name)

    assert SED_REGISTRY.category == "sed" and SED_REGISTRY.list_models() == ["M21", "Y23"] and len(SED_REGISTRY) == 2
    assert SED_REGISTRY.get("Y23") is sed_y23 and SED_REGISTRY.get("M21") is sed_m21
    assert SED_REGISTRY.get_spec("Y23") == Y23_SED_SPEC and SED_REGISTRY.get_spec("M21") == M21_SED_SPEC

    # Uniform registry dispatch & isolated custom registry.
    tab = _make_synth_tab()
    for name, prov, n_bands in (("Y23", planck_bandpasses_512, 3), ("M21", tab, 2)):
        out = SED_REGISTRY.get(name)(synthetic_grid, prov, None)
        assert out.shape == (n_bands, synthetic_grid.z.shape[0]) and out.dtype == jnp.float64
    custom_reg = ModelRegistry("sed")
    custom_reg.register("CUSTOM", sed_m21, M21_SED_SPEC)
    assert custom_reg.list_models() == ["CUSTOM"] and "CUSTOM" not in SED_REGISTRY


def test_y23_and_m21_sed_specs_json_and_vector_roundtrip() -> None:
    assert Y23_SED_SPEC.free_params == ("log10L0", "beta_dust", "T0", "alpha_dust")
    assert Y23_SED_SPEC.fixed_params == ("gamma_dust",)
    assert Y23_SED_SPEC.required_params == (*Y23_SED_SPEC.free_params, "gamma_dust")
    assert Y23_SED_SPEC.param_map["log10L0"].default == pytest.approx(-6.8)
    assert Y23_SED_SPEC.param_map["log10L0"].fixed is False
    assert Y23_SED_SPEC.param_map["gamma_dust"].default == pytest.approx(1.7)
    assert Y23_SED_SPEC.param_map["gamma_dust"].fixed is True

    assert ModelSpec.from_dict(json.loads(json.dumps(Y23_SED_SPEC.to_dict()))) == Y23_SED_SPEC
    vec = Y23_SED_SPEC.to_vector(Y23_SED_SPEC.defaults())
    assert vec.shape == (4,) and vec.dtype == jnp.float64
    assert {k: float(v) for k, v in Y23_SED_SPEC.from_vector(vec).items()} == pytest.approx(Y23_SED_SPEC.defaults())

    assert M21_SED_SPEC.params == () and M21_SED_SPEC.free_params == ()
    assert M21_SED_SPEC.fixed_params == () and M21_SED_SPEC.defaults() == {}
    assert ModelSpec.from_dict(json.loads(json.dumps(M21_SED_SPEC.to_dict()))) == M21_SED_SPEC
    vec_m21 = M21_SED_SPEC.to_vector({})
    assert vec_m21.shape == (0,) and M21_SED_SPEC.from_vector(vec_m21) == {}


# --- 2. BandpassSet pytree, constructors, integrate, and validation ---


def test_bandpass_set_pytree_delta_dict_and_integrate() -> None:
    bp_d = BandpassSet.from_delta((353.0, 545.0))
    assert bp_d.n_bands == 2 and bp_d.n_quad == 1
    assert bp_d.nu_obs_hz.dtype == jnp.float64 and bp_d.weights.dtype == jnp.float64
    np.testing.assert_allclose(bp_d.nu_obs_hz[:, 0], [353e9, 545e9], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(jnp.sum(bp_d.weights, axis=1), 1.0, atol=1e-15)
    with pytest.raises(FrozenInstanceError):
        bp_d.nu_eff_ghz = (100.0, 200.0)  # type: ignore[misc]

    # Pytree round-trip + JAX sentinel (dtype, None) and stacked tree_map transforms.
    leaves, treedef = jax.tree_util.tree_flatten(bp_d)
    assert len(leaves) == 2
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.nu_eff_ghz == bp_d.nu_eff_ghz
    np.testing.assert_array_equal(rebuilt.nu_obs_hz, bp_d.nu_obs_hz)
    dt_bp = jax.tree_util.tree_map(lambda x: x.dtype, bp_d)
    assert dt_bp.nu_obs_hz == jnp.float64 and dt_bp.weights == jnp.float64
    none_bp = jax.tree_util.tree_map(lambda _: None, bp_d)
    assert none_bp.nu_obs_hz is None and none_bp.weights is None
    stacked_bp = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), bp_d, bp_d)
    assert stacked_bp.nu_obs_hz.shape == (2, 2, 1) and stacked_bp.weights.shape == (2, 2, 1)

    # Exact from_dict, compression (incl. sub-1-Hz), len(nu) <= n_quad pass-through, integrate.
    nu_a, nu_b = np.linspace(300e9, 400e9, 11), np.linspace(450e9, 650e9, 41)
    filters = {
        353.0: (nu_a, np.exp(-0.5 * ((nu_a - 353e9) / 20e9) ** 2)),
        545.0: (nu_b, np.exp(-0.5 * ((nu_b - 545e9) / 30e9) ** 2)),
    }
    bp_exact = BandpassSet.from_dict(filters, nu_obs=(545.0, 353.0))
    assert bp_exact.nu_eff_ghz == (545.0, 353.0) and bp_exact.n_bands == 2 and bp_exact.n_quad == 41
    np.testing.assert_allclose(jnp.sum(bp_exact.weights, axis=1), 1.0, atol=1e-14)
    assert np.all(np.asarray(bp_exact.weights[1, 11:]) == 0.0)

    bp_pass = BandpassSet.from_dict({353.0: filters[353.0]}, n_quad=16)
    bp_nat = BandpassSet.from_dict({353.0: filters[353.0]})
    assert bp_pass.n_quad == 11 and np.array_equal(bp_pass.nu_obs_hz, bp_nat.nu_obs_hz)
    bp_sub = BandpassSet.from_dict({1.0: (np.linspace(0.0, 0.5, 41), np.ones(41))}, n_quad=16)
    assert bp_sub.n_quad == 16 and float(jnp.sum(bp_sub.weights)) == pytest.approx(1.0, abs=1e-14)

    bp_comp = BandpassSet.from_dict(filters, n_quad=16)
    assert bp_comp.nu_eff_ghz == (353.0, 545.0) and bp_comp.n_quad == 16
    np.testing.assert_allclose(jnp.sum(bp_comp.weights, axis=1), 1.0, atol=1e-14)

    out_2d = bp_comp.integrate(jnp.ones((2, 16), dtype=jnp.float64) * jnp.array([[2.0], [5.0]]))
    out_3d = bp_comp.integrate(jnp.ones((2, 16, 4), dtype=jnp.float64) * jnp.array([[[3.0]], [[7.0]]]))
    assert out_2d.shape == (2,) and out_2d.dtype == jnp.float64 and out_3d.shape == (2, 4)
    np.testing.assert_allclose(out_2d, [2.0, 5.0], atol=1e-14)
    np.testing.assert_allclose(out_3d, np.array([[3.0] * 4, [7.0] * 4]), atol=1e-14)
    for bad_shape in ((2, 15), (2,)):
        with pytest.raises(ValueError, match="leading shape"):
            bp_comp.integrate(jnp.ones(bad_shape, dtype=jnp.float64))


def test_bandpass_set_validation_errors() -> None:
    nu, resp = np.linspace(100e9, 200e9, 11), np.ones(11)

    for fn_call, exc, msg in (
        (lambda: BandpassSet.from_dict({}), ValueError, "empty"),
        (lambda: BandpassSet.from_dict({143.0: (nu, resp)}, nu_obs=()), ValueError, "nu_obs"),
        (lambda: BandpassSet.from_dict({143.0: (nu, resp)}, nu_obs=(999.0,)), KeyError, "999.0"),
        (lambda: BandpassSet.from_dict({True: (nu, resp)}), ValueError, "finite positive"),  # type: ignore[dict-item]
    ):
        with pytest.raises(exc, match=msg):
            fn_call()
    for bad_nq in (7, 0, -4, True, 16.5):
        with pytest.raises(ValueError, match="n_quad"):
            BandpassSet.from_dict({143.0: (nu, resp)}, n_quad=bad_nq)  # type: ignore[arg-type]

    for f_nu, f_resp, msg in (
        (nu[::-1], resp, "strictly increasing"),
        (np.linspace(-10.0, 100.0, 5), np.ones(5), ">= 0"),
        (nu, np.where(nu == nu[3], np.nan, resp), "non-finite"),
        (np.where(nu == nu[0], np.inf, nu), resp, "non-finite"),
        (nu[:1], resp[:1], "1D arrays"),
        (nu, np.zeros_like(nu), "non-positive"),
        (nu, -resp, "non-positive"),
    ):
        with pytest.raises(ValueError, match=msg):
            BandpassSet.from_dict({143.0: (f_nu, f_resp)})

    for bad_freqs in ((), (0.0,), (-100.0,), (np.nan,), (True,)):
        with pytest.raises(ValueError, match="nu_obs_ghz"):
            BandpassSet.from_delta(bad_freqs)  # type: ignore[arg-type]
    for a, w, eff, msg in (
        (jnp.ones((2,)), jnp.ones((2,)), (100.0, 143.0), "2D"),
        (jnp.ones((2, 3)), jnp.ones((2, 4)), (100.0, 143.0), "matching shapes"),
        (jnp.ones((2, 3)), jnp.ones((2, 3)), [100.0, 143.0], "nu_eff_ghz"),
        (jnp.ones((1, 3)), jnp.ones((1, 3)), (-100.0,), "finite positive"),
    ):
        with pytest.raises(ValueError, match=msg):
            BandpassSet(a, w, eff)  # type: ignore[arg-type]


# --- 3. Explicit Planck loaders ---


def test_planck_loaders_fixtures_ordering_and_errors(
    tmp_path: Path,
    planck_bandpasses_all: BandpassSet,
    planck_bandpasses_512: BandpassSet,
    m21_planck_sed_all: TabulatedSED,
) -> None:
    hfi_all = (100.0, 143.0, 217.0, 353.0, 545.0, 857.0)
    assert planck_bandpasses_all.nu_eff_ghz == hfi_all and planck_bandpasses_all.n_bands == 6
    np.testing.assert_allclose(jnp.sum(planck_bandpasses_all.weights, axis=1), 1.0, atol=1e-13)
    assert planck_bandpasses_512.nu_eff_ghz == (353.0, 545.0, 857.0) and planck_bandpasses_512.n_quad == 512
    assert m21_planck_sed_all.nu_eff_ghz == hfi_all and m21_planck_sed_all.n_bands == 6

    bp_rev = load_planck_bandpasses(_FILTER_DIR, nu_obs=(857.0, 353.0), n_quad=16)
    assert bp_rev.nu_eff_ghz == (857.0, 353.0) and bp_rev.n_quad == 16
    m21_rev = load_m21_planck_sed(_M21_FITS, nu_obs=(857.0, 143.0))
    assert m21_rev.nu_eff_ghz == (857.0, 143.0)
    z_probe = jnp.array([0.5, 1.5], dtype=jnp.float64)
    np.testing.assert_allclose(
        m21_rev.evaluate(z_probe), m21_planck_sed_all.evaluate(z_probe)[jnp.array([5, 1])], atol=0.0
    )

    for fn_call, exc, msg in (
        (lambda: load_planck_bandpasses(tmp_path / "missing"), FileNotFoundError, "does not exist"),
        (lambda: load_planck_bandpasses(tmp_path), FileNotFoundError, "No HFI__avg_"),
        (lambda: load_planck_bandpasses(_FILTER_DIR, nu_obs=()), ValueError, "nu_obs"),
        (lambda: load_planck_bandpasses(_FILTER_DIR, nu_obs=(999.0,)), KeyError, "999.0"),
        (lambda: load_planck_bandpasses(_FILTER_DIR, nu_obs=(353.0, 999.0), n_quad=16), KeyError, "999.0"),
        (lambda: load_m21_planck_sed(tmp_path / "missing.fits"), FileNotFoundError, "not found"),
        (lambda: load_m21_planck_sed(_M21_FITS, nu_obs=()), ValueError, "nu_obs"),
        (lambda: load_m21_planck_sed(_M21_FITS, nu_obs=(999.0,)), ValueError, "999.0"),
    ):
        with pytest.raises(exc, match=msg):
            fn_call()


# --- 4. TabulatedSED & sed_m21 ---


def test_tabulated_sed_pytree_extrapolation_and_call_contract(
    synthetic_grid: CosmologyGrid,
) -> None:
    tab, tab_ext = _make_synth_tab(extrapolate=False), _make_synth_tab(extrapolate=True)
    assert tab.n_bands == 2 and tab.coeffs.shape == (4, 2, 4)
    with pytest.raises(FrozenInstanceError):
        tab.extrapolate = True  # type: ignore[misc]

    # Pytree round-trip + JAX sentinel (dtype, None) and stacked tree_map transforms.
    leaves, treedef = jax.tree_util.tree_flatten(tab)
    assert len(leaves) == 2
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.nu_eff_ghz == tab.nu_eff_ghz and rebuilt.extrapolate is False
    np.testing.assert_array_equal(rebuilt.coeffs, tab.coeffs)
    dt_tab = jax.tree_util.tree_map(lambda x: x.dtype, tab)
    assert dt_tab.z_knots == jnp.float64 and dt_tab.coeffs == jnp.float64
    none_tab = jax.tree_util.tree_map(lambda _: None, tab)
    assert none_tab.z_knots is None and none_tab.coeffs is None
    stacked_tab = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), tab, tab)
    assert stacked_tab.z_knots.shape == (2, 5) and stacked_tab.coeffs.shape == (2, 4, 2, 4)

    # Zero-warning evaluation: scalar, 1D OOB, 2D (2, 3), and non-finite z with extrapolate=True.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s_scalar = tab.evaluate(1.0)
        z_oob = jnp.array([0.01, 1.0, 5.0], dtype=jnp.float64)
        out_no_ext, out_ext = tab.evaluate(z_oob), tab_ext.evaluate(z_oob)
        out_2d = tab.evaluate(jnp.array([[0.2, 0.8, 1.5], [1.0, 2.0, 3.0]], dtype=jnp.float64))
        out_nonfin = tab_ext.evaluate(jnp.array([jnp.nan, jnp.inf], dtype=jnp.float64))
        ref = sed_m21(synthetic_grid, tab, None)

    assert s_scalar.shape == (2,) and s_scalar.dtype == jnp.float64
    assert out_no_ext.shape == (2, 3) and out_2d.shape == (2, 2, 3) and out_2d.dtype == jnp.float64
    assert bool(jnp.all(jnp.isnan(out_no_ext[:, 0])) and jnp.all(jnp.isnan(out_no_ext[:, 2])))
    assert bool(jnp.all(jnp.isfinite(out_no_ext[:, 1])) and jnp.all(jnp.isfinite(out_ext)))
    assert bool(jnp.all(jnp.isnan(out_nonfin)))

    assert ref.shape == (2, synthetic_grid.z.shape[0]) and ref.dtype == jnp.float64
    for p_ok in (None, {}, MappingProxyType({})):
        np.testing.assert_array_equal(tab(synthetic_grid, p_ok), ref)
    for fn_call, exc, msg in (
        (lambda: sed_m21(synthetic_grid, tab, {"T0": 20.0}), KeyError, "no free parameters"),
        (lambda: tab(synthetic_grid, []), TypeError, "Mapping"),  # type: ignore[arg-type]
        (lambda: sed_m21(synthetic_grid, object()), TypeError, "TabulatedSED"),  # type: ignore[arg-type]
    ):
        with pytest.raises(exc, match=msg):
            fn_call()


def test_tabulated_sed_validation_errors() -> None:
    z, snu = np.array([0.1, 0.5, 1.0]), np.ones((2, 3))
    for bad_z in (np.array([0.5]), np.ones((2, 2)), np.array([0.5, 0.5, 1.0]), np.array([0.1, np.nan, 1.0])):
        with pytest.raises(ValueError, match="z_knots"):
            TabulatedSED.from_table(bad_z, snu, (353.0, 545.0))
    for bad_snu in (np.ones((1, 3)), np.full((2, 3), np.nan)):
        with pytest.raises(ValueError, match="snu_table"):
            TabulatedSED.from_table(z, bad_snu, (353.0, 545.0))
    for bad_nu in ((), (-353.0, 545.0), (np.inf, 545.0), (True, 545.0)):
        with pytest.raises(ValueError, match="nu_eff_ghz"):
            TabulatedSED.from_table(z, snu, bad_nu)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="extrapolate"):
        TabulatedSED.from_table(z, snu, (353.0, 545.0), extrapolate=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="coeffs expected shape"):
        TabulatedSED(jnp.asarray(z), jnp.ones((4, 2, 1)), (353.0, 545.0))


# --- 5. Y23 parameter resolution & concrete domain validation ---


def test_y23_param_resolution_and_h_invariance(
    synthetic_grid: CosmologyGrid,
    synthetic_grid_h: CosmologyGrid,
    planck_bandpasses_512: BandpassSet,
) -> None:
    defaults = Y23_SED_SPEC.defaults()
    no_gamma = {k: v for k, v in defaults.items() if k != "gamma_dust"}
    no_l0_gamma = {k: v for k, v in no_gamma.items() if k != "log10L0"}
    caller_copy = dict(no_gamma)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s_def = sed_y23(synthetic_grid, planck_bandpasses_512)
        s_no_g = sed_y23(synthetic_grid, planck_bandpasses_512, caller_copy)
        s_proxy = sed_y23(synthetic_grid, planck_bandpasses_512, MappingProxyType(no_gamma))
    assert caller_copy == no_gamma  # pure: no caller dict mutation
    assert s_def.shape == (3, synthetic_grid.z.shape[0]) and s_def.dtype == jnp.float64
    np.testing.assert_allclose(s_no_g, s_def, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(s_proxy, s_def, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(sed_y23(synthetic_grid_h, planck_bandpasses_512, defaults), s_def, rtol=1e-13, atol=0.0)

    a_def = bandpass_doppler_alpha_y23(synthetic_grid, planck_bandpasses_512)
    a_no_l0 = bandpass_doppler_alpha_y23(synthetic_grid, planck_bandpasses_512, MappingProxyType(no_l0_gamma))
    a_shift = bandpass_doppler_alpha_y23(synthetic_grid, planck_bandpasses_512, {**defaults, "log10L0": -3.0})
    assert a_def.shape == (3, synthetic_grid.z.shape[0]) and a_def.dtype == jnp.float64
    np.testing.assert_allclose(a_no_l0, a_def, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(a_shift, a_def, rtol=1e-14, atol=1e-14)

    # Explicit gamma_dust override takes effect in Wien power-law regime (nu_rest > nu_0).
    bp_hi = BandpassSet.from_delta((5000.0,))
    p_gam = {**defaults, "gamma_dust": 2.5}
    assert not np.allclose(sed_y23(synthetic_grid, bp_hi, defaults), sed_y23(synthetic_grid, bp_hi, p_gam), rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(bandpass_doppler_alpha_y23(synthetic_grid, bp_hi, p_gam), -2.5, atol=1e-14)


def test_y23_param_and_domain_errors(synthetic_grid: CosmologyGrid) -> None:
    bp, defaults = BandpassSet.from_delta((353.0,)), Y23_SED_SPEC.defaults()
    for fn_call, exc, msg in (
        (lambda: sed_y23(synthetic_grid, object()), TypeError, "BandpassSet"),  # type: ignore[arg-type]
        (lambda: bandpass_doppler_alpha_y23(synthetic_grid, object()), TypeError, "BandpassSet"),  # type: ignore[arg-type]
        (lambda: sed_y23(synthetic_grid, bp, [1.0, 2.0]), TypeError, "Mapping"),  # type: ignore[arg-type]
        (lambda: sed_y23(synthetic_grid, bp, {**defaults, "bogus": 1.0}), KeyError, "Unknown"),
        (lambda: sed_y23(synthetic_grid, bp, {k: v for k, v in defaults.items() if k != "log10L0"}), KeyError, "Missing"),
        (lambda: bandpass_doppler_alpha_y23(synthetic_grid, bp, {"beta_dust": 2.0, "alpha_dust": 0.2}), KeyError, "Missing"),
    ):
        with pytest.raises(exc, match=msg):
            fn_call()

    for key in ("log10L0", "beta_dust", "T0", "alpha_dust", "gamma_dust"):
        with pytest.raises(ValueError):
            sed_y23(synthetic_grid, bp, {**defaults, key: float("nan")})

    for args, msg in (
        ((1.0, 2.0, 0.0, 0.2, 1.7), "T0"),
        ((-1.0, 2.0, 21.0, 0.2, 1.7), "z must be"),
        ((1.0, -2.0, 21.0, 0.2, 1.7), "beta_dust"),
        ((1.0, -1.0, 21.0, 0.2, -1.0), "gamma_dust"),  # K = 1.0 <= 1
    ):
        with pytest.raises(ValueError, match=msg):
            nu0_y23(*args)
    for fn in (theta_y23, doppler_alpha_y23):
        with pytest.raises(ValueError, match="nu_rest_hz"):
            fn(-1.0, 1.0, 2.0, 21.0, 0.2, 1.7)


# --- 6. JAX jit, vmap, eval_shape, traced NaNs, and AST hygiene ---


def test_jax_jit_vmap_eval_shape_and_traced_nans(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    defaults, tab, nz = Y23_SED_SPEC.defaults(), _make_synth_tab(), synthetic_grid.z.shape[0]

    for fn, jfn, args, shp in (
        (sed_y23, _JIT_SED_Y23, (synthetic_grid, planck_bandpasses_512, defaults), (3, nz)),
        (bandpass_doppler_alpha_y23, _JIT_BP_ALPHA, (synthetic_grid, planck_bandpasses_512, defaults), (3, nz)),
        (sed_m21, _JIT_SED_M21, (synthetic_grid, tab, None), (2, nz)),
    ):
        es = jax.eval_shape(fn, *args)
        assert es.shape == shp and es.dtype == jnp.float64
        np.testing.assert_allclose(jfn(*args), fn(*args), rtol=1e-14, atol=0.0)

    t0_batch = jnp.array([18.0, 21.13, 26.0], dtype=jnp.float64)
    p_batch = {**defaults, "T0": t0_batch}
    b_sed = _JIT_VMAP_SED(synthetic_grid, planck_bandpasses_512, p_batch)
    b_alp = _JIT_VMAP_ALPHA(synthetic_grid, planck_bandpasses_512, p_batch)
    assert b_sed.shape == (3, 3, nz) and b_sed.dtype == jnp.float64
    assert b_alp.shape == (3, 3, nz) and b_alp.dtype == jnp.float64
    for i, t0 in enumerate(t0_batch):
        p_i = {**defaults, "T0": float(t0)}
        np.testing.assert_allclose(b_sed[i], _JIT_SED_Y23(synthetic_grid, planck_bandpasses_512, p_i), rtol=1e-14)
        np.testing.assert_allclose(b_alp[i], _JIT_BP_ALPHA(synthetic_grid, planck_bandpasses_512, p_i), rtol=1e-14)

    z_batch = jnp.array([0.2, 1.0, 2.5], dtype=jnp.float64)
    vmap_tab = jax.vmap(lambda zi: _JIT_TAB_EVAL(tab, zi))(z_batch)
    assert vmap_tab.shape == (3, 2) and vmap_tab.dtype == jnp.float64
    np.testing.assert_allclose(vmap_tab.T, _JIT_TAB_EVAL(tab, z_batch), rtol=1e-14)

    # Traced invalid inputs under JIT return NaN cleanly (no TracerBoolConversionError).
    f64 = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
    for bad_nu0 in ((1.0, 2.0, -1.0, 0.2, 1.7), (-1.0, 2.0, 21.0, 0.2, 1.7), (1.0, -2.0, 21.0, 0.2, 1.7), (1.0, -1.0, 21.0, 0.2, -1.0)):
        assert bool(jnp.isnan(_JIT_NU0(*(f64(v) for v in bad_nu0))))
    assert bool(jnp.isnan(_JIT_THETA(f64(-5.0), f64(1.0), f64(2.0), f64(21.0), f64(0.2), f64(1.7))))
    assert bool(jnp.isnan(_JIT_ALPHA(f64(-5.0), f64(1.0), f64(2.0), f64(21.0), f64(0.2), f64(1.7))))
    bp_d = BandpassSet.from_delta((353.0,))
    assert bool(jnp.all(jnp.isnan(_JIT_SED_Y23(synthetic_grid, bp_d, {**defaults, "log10L0": f64(float("nan"))}))))
    assert bool(jnp.all(jnp.isnan(_JIT_BP_ALPHA(synthetic_grid, bp_d, {**defaults, "T0": f64(-1.0)}))))


def test_sed_source_hygiene_relative_imports_paths_and_public_jax() -> None:
    sed_path = Path(sed_mod.__file__).resolve()
    cib_init = sed_path.parent / "__init__.py"
    banned_jax_mods = ("jax._src", "jax.experimental", "jax.extend")
    banned_jax_attrs = {"_src", "experimental", "extend"}
    banned_paths = ("/global/", "/pscratch/", "/Users/", "/home/", "data/filters")

    for path in (sed_path, cib_init):
        text = path.read_text(encoding="utf-8")
        for needle in banned_paths:
            assert needle not in text, f"Hardcoded path {needle!r} in {path}"
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("galCIB"), f"Absolute import in {path}"
                    assert not alias.name.startswith(banned_jax_mods), f"Private JAX in {path}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                assert not mod.startswith("galCIB"), f"Absolute import in {path}"
                assert not mod.startswith(banned_jax_mods), f"Private JAX in {path}"
                if mod == "jax":
                    for alias in node.names:
                        assert alias.name not in banned_jax_attrs, f"Private JAX import in {path}"
