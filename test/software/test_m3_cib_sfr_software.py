"""Software unit tests for Unit 1: ``galCIB.physics.cib.sfr``.

Covers public exports, ``ModelSpec``/``ModelRegistry`` schemas and JSON
round-trips, ``SFRGrid`` pytree contracts, parameter resolution and strict
validation, ``use_little_h=True`` warnings, custom SHMF/registry isolation,
``jax.jit``/``jax.vmap``/``jax.eval_shape`` stability, and source-code hygiene.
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

from galCIB import physics
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.params.registry import ModelRegistry
from galCIB.params.spec import ModelSpec, ParamSpec
from galCIB.physics import cib
from galCIB.physics.cib import (
    DEFAULT_FSUB,
    DEFAULT_LOG10_M_MIN,
    DEFAULT_NM_SUB,
    M21_SFR_SPEC,
    SFR_REGISTRY,
    Y23_SFR_SPEC,
    SFRGrid,
    baryon_accretion_rate,
    eta_m21,
    eta_y23,
    evaluate_sfr,
    tinker_wetzel10_shmf,
)
from galCIB.physics.cib import sfr as sfr_mod

_NM_FAST = 29  # Resolves default M21/Y23 sigmaM0 without under-resolution warning.

# Reusable module-level JIT callables (avoid repeated XLA compilation per test).
_JIT_EVAL_M21 = jax.jit(lambda g, p: evaluate_sfr(g, p, model="M21", Nm_sub=_NM_FAST))
_JIT_EVAL_Y23 = jax.jit(lambda g, p: evaluate_sfr(g, p, model="Y23", Nm_sub=_NM_FAST))
_JIT_EVAL_NO_ZEVOL = jax.jit(
    lambda g, p: evaluate_sfr(g, p, model="M21", evolve_z=False, Nm_sub=_NM_FAST)
)
_JIT_DIRECT = jax.jit(
    evaluate_sfr,
    static_argnames=(
        "model", "evolve_z", "f_sub", "Nm_sub", "log10_m_min",
        "subhalo_mf", "use_cb", "use_exact_Ez", "registry",
    ),
)
_JIT_BAR = jax.jit(lambda g, m: baryon_accretion_rate(g, m))
_JIT_ETA_M21 = jax.jit(eta_m21)
_JIT_ETA_Y23 = jax.jit(eta_y23)
_JIT_SHMF = jax.jit(tinker_wetzel10_shmf)


# --- 1. Public exports, registry, and ModelSpec schema contracts ---


def test_public_exports_and_registry() -> None:
    assert "cib" in physics.__all__
    expected = {
        "DEFAULT_FSUB", "DEFAULT_LOG10_M_MIN", "DEFAULT_NM_SUB",
        "M21_SFR_SPEC", "SFR_REGISTRY", "Y23_SFR_SPEC", "SFRGrid", "SFRModelFn",
        "baryon_accretion_rate", "eta_m21", "eta_y23", "evaluate_sfr",
        "tinker_wetzel10_shmf",
    }
    assert expected.issubset(set(cib.__all__))
    for name in expected:
        assert getattr(cib, name) is getattr(sfr_mod, name)

    assert DEFAULT_FSUB == pytest.approx(0.134) and DEFAULT_NM_SUB == 99
    assert DEFAULT_LOG10_M_MIN == pytest.approx(5.0)
    assert SFR_REGISTRY.category == "sfr" and SFR_REGISTRY.list_models() == ["M21", "Y23"]
    assert len(SFR_REGISTRY) == 2 and "M21" in SFR_REGISTRY and "Y23" in SFR_REGISTRY
    assert SFR_REGISTRY.get_spec("M21") == M21_SFR_SPEC
    assert SFR_REGISTRY.get_spec("Y23") == Y23_SFR_SPEC
    assert Y23_SFR_SPEC.param_map["tau"].bounds == (0.0, 0.99)


@pytest.mark.parametrize("spec", [M21_SFR_SPEC, Y23_SFR_SPEC], ids=["M21", "Y23"])
def test_sfr_spec_metadata_and_json_roundtrip(spec: ModelSpec) -> None:
    assert spec.free_params == ("eta_max", "log10Mpeak", "sigmaM0", "tau", "zc")
    assert spec.fixed_params == ("mup_Mpeak",)
    assert spec.required_params == (*spec.free_params, "mup_Mpeak")
    assert spec.param_map["mup_Mpeak"].default == 0.0
    assert spec.param_map["mup_Mpeak"].fixed is True
    assert spec.param_map["log10Mpeak"].units == "dex(Msun)"

    rebuilt = ModelSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert rebuilt == spec

    vec = spec.to_vector(spec.defaults())
    assert vec.shape == (5,) and vec.dtype == jnp.float64
    roundtrip = {k: float(v) for k, v in spec.from_vector(vec).items()}
    assert roundtrip == pytest.approx(spec.defaults())


# --- 2. SFRGrid pytree, sfr_tot, immutability, and __post_init__ validation ---


def test_sfr_grid_pytree_roundtrip_and_properties() -> None:
    cen = jnp.full((4, 3), 2.5, dtype=jnp.float64)
    sub = jnp.full((4, 3), 0.75, dtype=jnp.float64)
    obj = SFRGrid(sfr_cen=cen, sfr_sub=sub, f_sub=0.1, model_name="Y23", evolve_z=False)

    np.testing.assert_allclose(obj.sfr_tot, cen + sub, rtol=0.0, atol=1e-15)
    assert obj.evolve_z is False
    with pytest.raises(FrozenInstanceError):
        obj.f_sub = 0.2  # type: ignore[misc]

    leaves, treedef = jax.tree_util.tree_flatten(obj)
    assert len(leaves) == 2
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(rebuilt, SFRGrid)
    assert (rebuilt.f_sub, rebuilt.model_name, rebuilt.evolve_z) == (0.1, "Y23", False)
    np.testing.assert_array_equal(rebuilt.sfr_cen, cen)
    np.testing.assert_array_equal(rebuilt.sfr_sub, sub)

    scaled = jax.tree_util.tree_map(lambda a: 2.0 * a, obj)
    np.testing.assert_allclose(scaled.sfr_tot, 2.0 * obj.sfr_tot)
    assert scaled.evolve_z is False


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"f_sub": v}, ValueError)
        for v in (-0.01, 1.0, 1.5, True, False, float("nan"), "0.1")
    ]
    + [({"model_name": 123}, TypeError), ({"evolve_z": 1}, TypeError), ({"evolve_z": "True"}, TypeError)],
)
def test_sfr_grid_invalid_fields(kwargs: dict, exc: type[Exception]) -> None:
    arr = jnp.ones((2, 2), dtype=jnp.float64)
    with pytest.raises(exc):
        SFRGrid(sfr_cen=arr, sfr_sub=arr, **kwargs)


# --- 3. Parameter resolution & validation ---


@pytest.mark.parametrize("model", ["M21", "Y23"])
def test_param_resolution_defaults_and_non_mutation(
    synthetic_grid: CosmologyGrid, model: str
) -> None:
    out_none = evaluate_sfr(synthetic_grid, None, model=model, Nm_sub=_NM_FAST)
    assert (out_none.model_name, out_none.evolve_z) == (model, True)
    assert out_none.sfr_cen.shape == (len(synthetic_grid.Mh), len(synthetic_grid.z))

    # Omitting fixed mup_Mpeak fills 0.0 without mutating caller dict.
    defaults = SFR_REGISTRY.get_spec(model).defaults()
    free_only = {k: v for k, v in defaults.items() if k != "mup_Mpeak"}
    snapshot = dict(free_only)
    out_free = evaluate_sfr(synthetic_grid, MappingProxyType(free_only), model=model, Nm_sub=_NM_FAST)
    assert free_only == snapshot
    np.testing.assert_allclose(out_free.sfr_cen, out_none.sfr_cen, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(out_free.sfr_sub, out_none.sfr_sub, rtol=0.0, atol=1e-15)


def test_param_resolution_errors(synthetic_grid: CosmologyGrid) -> None:
    base = M21_SFR_SPEC.defaults()

    with pytest.raises(KeyError, match="Unknown parameter"):
        evaluate_sfr(synthetic_grid, {**base, "bogus": 1.0}, Nm_sub=_NM_FAST)
    with pytest.raises(KeyError, match="Missing required"):
        evaluate_sfr(
            synthetic_grid, {k: v for k, v in base.items() if k != "tau"}, Nm_sub=_NM_FAST
        )
    with pytest.raises(TypeError, match="Mapping"):
        evaluate_sfr(synthetic_grid, [0.42, 12.94], Nm_sub=_NM_FAST)  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="Unknown sfr model"):
        evaluate_sfr(synthetic_grid, base, model="NO_SUCH_MODEL", Nm_sub=_NM_FAST)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be finite"):
            evaluate_sfr(synthetic_grid, {**base, "eta_max": bad_val}, Nm_sub=_NM_FAST)


@pytest.mark.parametrize("model", ["M21", "Y23"])
def test_evolve_z_false_minimal_and_full_dict(
    synthetic_grid: CosmologyGrid, model: str
) -> None:
    full = SFR_REGISTRY.get_spec(model).defaults()
    minimal = {k: full[k] for k in ("eta_max", "log10Mpeak", "sigmaM0")}

    res_min = evaluate_sfr(
        synthetic_grid, minimal, model=model, evolve_z=False, Nm_sub=_NM_FAST
    )
    res_full = evaluate_sfr(
        synthetic_grid, full, model=model, evolve_z=False, Nm_sub=_NM_FAST
    )
    assert res_min.evolve_z is False
    np.testing.assert_allclose(res_min.sfr_cen, res_full.sfr_cen, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(res_min.sfr_sub, res_full.sfr_sub, rtol=0.0, atol=1e-15)

    with pytest.raises(KeyError, match="Missing required"):
        evaluate_sfr(
            synthetic_grid, {"eta_max": 0.4, "log10Mpeak": 12.5},
            model=model, evolve_z=False, Nm_sub=_NM_FAST,
        )
    with pytest.raises(ValueError, match="must be finite"):
        evaluate_sfr(
            synthetic_grid, {**minimal, "sigmaM0": float("nan")},
            model=model, evolve_z=False, Nm_sub=_NM_FAST,
        )


# --- 4. Strict error paths across all public SFR functions ---


@pytest.mark.parametrize("bad_flag", [1, 0, "true", None, np.bool_(True)])
def test_strict_bool_flags(synthetic_grid: CosmologyGrid, bad_flag: object) -> None:
    with pytest.raises(TypeError, match="use_cb"):
        baryon_accretion_rate(synthetic_grid, use_cb=bad_flag)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_exact_Ez"):
        baryon_accretion_rate(synthetic_grid, use_exact_Ez=bad_flag)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="evolve_z"):
        eta_m21(12.0, 1.0, 0.4, 12.5, 1.5, evolve_z=bad_flag)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="evolve_z"):
        eta_y23(12.0, 1.0, 1.0, 12.0, 2.0, evolve_z=bad_flag)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="evolve_z"):
        evaluate_sfr(synthetic_grid, evolve_z=bad_flag, Nm_sub=_NM_FAST)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_cb"):
        evaluate_sfr(synthetic_grid, use_cb=bad_flag, Nm_sub=_NM_FAST)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_exact_Ez"):
        evaluate_sfr(synthetic_grid, use_exact_Ez=bad_flag, Nm_sub=_NM_FAST)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [({"f_sub": v}, ValueError) for v in (-0.1, 1.0, True, float("nan"))]
    + [({"Nm_sub": v}, ValueError) for v in (2, True, 11.0)]
    + [({"log10_m_min": v}, ValueError) for v in (8.0, float("nan"), float("inf"), False)]
    + [({"subhalo_mf": "not_callable"}, TypeError)],
)
def test_evaluate_sfr_argument_validation(
    synthetic_grid: CosmologyGrid, kwargs: dict, exc: type[Exception]
) -> None:
    with pytest.raises(exc):
        evaluate_sfr(synthetic_grid, **{"Nm_sub": _NM_FAST, **kwargs})


def test_concrete_domain_validation(synthetic_grid: CosmologyGrid) -> None:
    for bad_m in (0.0, -1e11, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="M_msun"):
            baryon_accretion_rate(synthetic_grid, jnp.array([1e12, bad_m]))

    for bad_x in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="m_over_M"):
            tinker_wetzel10_shmf(jnp.array([0.1, bad_x]))

    for fn in (eta_m21, eta_y23):
        for bad_sig in (0.0, -0.5, float("nan")):
            with pytest.raises(ValueError, match="sigmaM0"):
                fn(12.0, 1.0, 0.5, 12.0, bad_sig)
        for bad_emax in (-0.1, float("nan")):
            with pytest.raises(ValueError, match="eta_max"):
                fn(12.0, 1.0, bad_emax, 12.0, 1.5)
        for bad_z in (-1.0, -1.5, float("nan")):
            with pytest.raises(ValueError, match="z must be finite"):
                fn(12.0, bad_z, 0.5, 12.0, 1.5)
        for bad_f in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="log10Mpeak"):
                fn(12.0, 1.0, 0.5, bad_f, 1.5)
            with pytest.raises(ValueError, match="tau must be finite"):
                fn(12.0, 1.0, 0.5, 12.0, 1.5, tau=bad_f, zc=2.0)
            with pytest.raises(ValueError, match="zc must be finite"):
                fn(12.0, 1.0, 0.5, 12.0, 1.5, tau=0.2, zc=bad_f)
            with pytest.raises(ValueError, match="mup_Mpeak"):
                fn(12.0, 1.0, 0.5, 12.0, 1.5, tau=0.2, zc=2.0, mup_Mpeak=bad_f)

    # sigma_M(z) <= 0 for M21 (additive) and Y23 (multiplicative), and Y23 zc <= 0.
    with pytest.raises(ValueError, match="sigma_M"):
        eta_m21(12.5, 0.5, 0.4, 12.0, 0.5, tau=1.0, zc=1.5)
    with pytest.raises(ValueError, match="sigma_M"):
        eta_y23(12.5, 0.0, 1.0, 12.0, 1.5, tau=1.2, zc=2.0)
    for bad_zc in (0.0, -0.5, float("nan")):
        with pytest.raises(ValueError, match="zc must be finite"):
            eta_y23(12.5, 1.0, 1.0, 12.0, 1.5, tau=0.5, zc=bad_zc)


# --- 5. use_little_h=True default-fill UserWarning contract ---


@pytest.mark.parametrize("model", ["M21", "Y23"])
def test_little_h_default_warning_and_explicit_silence(
    synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid, model: str
) -> None:
    with pytest.warns(UserWarning, match=r"use_little_h=True.*log10Mpeak") as wrec:
        evaluate_sfr(synthetic_grid_h, None, model=model, Nm_sub=_NM_FAST)
    assert Path(wrec[0].filename).resolve() == Path(__file__).resolve()

    params_h = SFR_REGISTRY.get_spec(model).defaults()
    params_h["log10Mpeak"] += float(np.log10(float(synthetic_grid_h.h)))
    minimal_h = {k: params_h[k] for k in ("eta_max", "log10Mpeak", "sigmaM0")}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        evaluate_sfr(synthetic_grid_h, params_h, model=model, Nm_sub=_NM_FAST)
        evaluate_sfr(synthetic_grid_h, minimal_h, model=model, evolve_z=False, Nm_sub=_NM_FAST)
        evaluate_sfr(synthetic_grid, None, model=model, Nm_sub=_NM_FAST)
    assert [w for w in rec if issubclass(w.category, UserWarning)] == []

    # Narrow concrete sigmaM0 emits quadrature under-resolution UserWarning.
    narrow = {**SFR_REGISTRY.get_spec(model).defaults(), "sigmaM0": 0.1, "tau": 0.0}
    with pytest.warns(UserWarning, match="under-resolves narrow sigmaM0") as nrec:
        evaluate_sfr(synthetic_grid, narrow, model=model, Nm_sub=_NM_FAST)
    assert Path(nrec[0].filename).resolve() == Path(__file__).resolve()


# --- 6. Custom SHMF, custom registry isolation, JAX stability & hygiene ---


def test_custom_subhalo_mf_and_custom_registry_isolation(
    synthetic_grid: CosmologyGrid,
) -> None:
    base = evaluate_sfr(synthetic_grid, model="M21", Nm_sub=_NM_FAST)
    zero_sub = evaluate_sfr(
        synthetic_grid, model="M21", Nm_sub=_NM_FAST, subhalo_mf=lambda x: jnp.zeros_like(x)
    )
    double_sub = evaluate_sfr(
        synthetic_grid, model="M21", Nm_sub=_NM_FAST,
        subhalo_mf=lambda x: 2.0 * tinker_wetzel10_shmf(x),
    )
    np.testing.assert_allclose(zero_sub.sfr_cen, base.sfr_cen, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(zero_sub.sfr_sub, jnp.zeros_like(base.sfr_sub))
    np.testing.assert_allclose(double_sub.sfr_sub, 2.0 * base.sfr_sub, rtol=1e-14, atol=1e-15)

    custom_reg: ModelRegistry = ModelRegistry("sfr")
    spec = ModelSpec(
        name="const_eta",
        params=(ParamSpec("eta0", 0.25, (0.0, 1.0), "", "Constant efficiency."),),
    )
    custom_reg.register(
        "const_eta",
        lambda lm, z, p: jnp.full(jnp.broadcast_shapes(lm.shape, z.shape), p["eta0"]),
        spec,
    )
    out = evaluate_sfr(
        synthetic_grid, {"eta0": 0.5}, model="const_eta", Nm_sub=_NM_FAST, registry=custom_reg
    )
    assert out.model_name == "const_eta"
    assert out.sfr_cen.shape == (len(synthetic_grid.Mh), len(synthetic_grid.z))
    assert "const_eta" not in SFR_REGISTRY and SFR_REGISTRY.list_models() == ["M21", "Y23"]

    with pytest.raises(ValueError, match="evolve_z=False is only supported"):
        evaluate_sfr(
            synthetic_grid, {"eta0": 0.5}, model="const_eta", evolve_z=False,
            Nm_sub=_NM_FAST, registry=custom_reg,
        )
    custom_reg.register("bad_cen", lambda lm, z, p: jnp.ones((lm.shape[0],)), spec)
    custom_reg.register(
        "bad_sub",
        lambda lm, z, p: jnp.ones(jnp.broadcast_shapes(lm.shape, z.shape)) if lm.ndim == 2 else jnp.ones((1,)),
        spec,
    )
    with pytest.raises(ValueError, match="central eta shape"):
        evaluate_sfr(synthetic_grid, {"eta0": 0.5}, model="bad_cen", Nm_sub=_NM_FAST, registry=custom_reg)
    with pytest.raises(ValueError, match="subhalo eta shape"):
        evaluate_sfr(synthetic_grid, {"eta0": 0.5}, model="bad_sub", Nm_sub=_NM_FAST, registry=custom_reg)
    with pytest.raises(ValueError, match="subhalo_mf returned shape"):
        evaluate_sfr(synthetic_grid, Nm_sub=_NM_FAST, subhalo_mf=lambda x: jnp.ones((x.shape[0],)))


def test_jit_vmap_eval_shape_and_dtypes(synthetic_grid: CosmologyGrid) -> None:
    shape = (len(synthetic_grid.Mh), len(synthetic_grid.z))
    m21_p, y23_p = M21_SFR_SPEC.defaults(), Y23_SFR_SPEC.defaults()

    eager_m21 = evaluate_sfr(synthetic_grid, m21_p, model="M21", Nm_sub=_NM_FAST)
    jit_m21 = _JIT_EVAL_M21(synthetic_grid, m21_p)
    jit_y23 = _JIT_EVAL_Y23(synthetic_grid, y23_p)
    jit_no_z = _JIT_EVAL_NO_ZEVOL(
        synthetic_grid, {k: m21_p[k] for k in ("eta_max", "log10Mpeak", "sigmaM0")}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        legacy_eager = evaluate_sfr(
            synthetic_grid, MappingProxyType(m21_p), Nm_sub=10, f_sub=0.0,
            use_cb=False, use_exact_Ez=False,
        )
    legacy_jit = _JIT_DIRECT(
        synthetic_grid, m21_p, model="M21", Nm_sub=10, f_sub=0.0,
        use_cb=False, use_exact_Ez=False,
    )
    for res in (eager_m21, jit_m21, jit_y23, jit_no_z, legacy_eager, legacy_jit):
        for arr in (res.sfr_cen, res.sfr_sub, res.sfr_tot):
            assert arr.shape == shape and arr.dtype == jnp.float64
    np.testing.assert_allclose(jit_m21.sfr_cen, eager_m21.sfr_cen, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(jit_m21.sfr_sub, eager_m21.sfr_sub, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(legacy_jit.sfr_cen, legacy_eager.sfr_cen, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(legacy_jit.sfr_sub, legacy_eager.sfr_sub, rtol=1e-13, atol=1e-14)

    # Broadcasting shape for BAR and float64 preservation on JIT helpers.
    bar_out = _JIT_BAR(synthetic_grid, jnp.array([[1e11, 1e12], [1e13, 1e14]]))
    assert bar_out.shape == (2, 2, len(synthetic_grid.z)) and bar_out.dtype == jnp.float64
    assert _JIT_ETA_M21(12.5, 1.0, 0.4, 12.9, 1.7, 1.1, 1.5).dtype == jnp.float64
    assert _JIT_ETA_Y23(12.5, 1.0, 1.0, 11.8, 2.5, 0.5, 2.15).dtype == jnp.float64
    assert _JIT_SHMF(jnp.array([1e-3, 0.1], dtype=jnp.float64)).dtype == jnp.float64

    abstract = jax.eval_shape(_JIT_EVAL_M21, synthetic_grid, m21_p)
    assert isinstance(abstract, SFRGrid)
    assert (abstract.model_name, abstract.evolve_z) == ("M21", True)
    assert abstract.sfr_cen.shape == shape and abstract.sfr_cen.dtype == jnp.float64
    assert abstract.sfr_sub.shape == shape and abstract.sfr_sub.dtype == jnp.float64

    batch = {
        **{k: jnp.full((3,), v, dtype=jnp.float64) for k, v in m21_p.items()},
        "log10Mpeak": jnp.array([12.2, 12.8, 13.4], dtype=jnp.float64),
    }
    vmapped = jax.vmap(lambda p: _JIT_EVAL_M21(synthetic_grid, p))(batch)
    assert vmapped.sfr_cen.shape == (3, *shape) and vmapped.sfr_sub.shape == (3, *shape)
    for i in range(3):
        single = _JIT_EVAL_M21(synthetic_grid, {k: v[i] for k, v in batch.items()})
        np.testing.assert_allclose(vmapped.sfr_cen[i], single.sfr_cen, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(vmapped.sfr_sub[i], single.sfr_sub, rtol=1e-13, atol=1e-14)

    # Traced invalid inputs under JIT return NaN instead of TracerBoolConversionError.
    assert bool(jnp.isnan(_JIT_SHMF(jnp.asarray(-0.1, dtype=jnp.float64))))
    assert bool(jnp.isnan(_JIT_ETA_Y23(12.0, 1.0, 1.0, 12.0, 1.5, 0.5, -1.0)))


def test_cib_source_hygiene_relative_imports_and_public_jax() -> None:
    cib_dir = Path(sfr_mod.__file__).resolve().parent
    py_files = [Path(physics.__file__).resolve(), *sorted(cib_dir.glob("*.py"))]
    assert py_files, "Expected source files under src/galCIB/physics/cib/"
    banned_jax = ("jax._src", "jax.experimental", "jax.extend")
    banned_paths = ("/global/", "/pscratch/", "/Users/", "/home/")

    for path in py_files:
        text = path.read_text(encoding="utf-8")
        for needle in banned_paths:
            assert needle not in text, f"Hardcoded path {needle!r} in {path}"
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("galCIB"), f"Absolute import in {path}"
                    assert not alias.name.startswith(banned_jax), f"Private JAX in {path}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                assert not mod.startswith("galCIB"), f"Absolute import in {path}"
                assert not mod.startswith(banned_jax), f"Private JAX in {path}"
