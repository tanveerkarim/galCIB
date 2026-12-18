"""Software-level unit tests for Milestone 2b (`galCIB.physics.galaxy`).

Covers API contracts, public exports, relative-import and stable-JAX hygiene,
pure-theory ``HODObject`` (decoupled from survey ``dndz``) with required-keyword
``strict_conformity``, standalone ``normalize_occupation_to_dndz`` and
``rescale_hod_to_dndz`` angular density scaling (``dndz_per_deg2`` vs.
``(dndz_per_deg2_normed, Ntot_deg2)``), ``HODOccupation`` and 5-field
``GalaxySummary`` pytree semantics and immutability, ``HOD_REGISTRY`` /
``ModelSpec`` / YAML-JSON serialization and local-registry isolation, static
key-set validation, ``allow_negative_alpha`` opt-in & traced ``NaN`` behavior,
S1/S2/S3/S4/N1 warnings and guards, ``jax.jit`` / ``jax.vmap`` /
``jax.eval_shape`` execution, shape mismatch error paths in ``observables.py``,
and broadcasting / ``float64`` dtype contracts.
"""

import ast
from dataclasses import FrozenInstanceError, replace as dc_replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

import galCIB
import galCIB.galaxy as legacy_galaxy_mod
import galCIB.physics as physics_mod
import galCIB.physics.galaxy as galaxy_mod
from galCIB.cosmology import CosmologyGrid
from galCIB.galaxy import HODModel, get_hod_model, register_hod_model
from galCIB.halo import HaloStructure, compute_halo_structure
from galCIB.numerics import enable_x64
from galCIB.params import ModelRegistry, ModelSpec, ParamSpec, load_config, save_config
from galCIB.physics.galaxy import (
    DESI_ELG_HOD,
    DESI_ELG_HOD_SPEC,
    GHOD_HOD,
    GHOD_HOD_SPEC,
    HOD_REGISTRY,
    SR_PER_DEG2,
    ZHENG05_HOD,
    ZHENG05_HOD_SPEC,
    GalaxySummary,
    HODComponentFn,
    HODObject,
    HODOccupation,
    comoving_volume_per_z_deg2,
    dndz_per_deg2_from_nbar,
    effective_galaxy_bias,
    evaluate_hod,
    evolving_log_mass_jax,
    galaxy_dndz_per_deg2,
    galaxy_number_density,
    galaxy_summary,
    mean_halo_mass,
    nbar_from_dndz_per_deg2,
    ncen_ghod,
    ncen_mhmq,
    ncen_zheng05,
    normalize_occupation_to_dndz,
    nsat_elg,
    nsat_zheng05,
    rescale_hod_to_dndz,
    resolve_dndz_per_deg2,
    satellite_fraction,
)


# ---------------------------------------------------------------------------
# Shared synthetic fixtures (tiny grids -> fast CPU execution)
# ---------------------------------------------------------------------------


def _make_synthetic_grid_kwargs(
    nz: int = 3,
    nk: int = 6,
    nm: int = 101,
    *,
    use_little_h: bool = False,
) -> dict[str, Any]:
    """Return minimal, physically sensible synthetic CosmologyGrid inputs."""
    z = np.linspace(0.2, 1.4, nz, dtype=np.float64)
    k = np.geomspace(1e-2, 10.0, nk, dtype=np.float64)
    # Odd NMh=101 spanning 10^10..10^15 gives dlog10Mh = 0.05 dex so all
    # built-in HODs resolve cleanly with zero N1 coarse-grid warnings and exact
    # composite Simpson panels.
    mh = np.geomspace(1e10, 1e15, nm, dtype=np.float64)
    chi = 800.0 + 1800.0 * z
    hz = 67.66 * np.sqrt(0.30966 * (1.0 + z) ** 3 + 0.69034)
    pk_k = 5e3 * (k / 0.05) ** (-1.5)
    pk_grid = pk_k[:, None] / ((1.0 + z[None, :]) ** 2)
    # Smoothly decreasing synthetic HMF (nm, nz) > 0
    hmf_m = 1e-2 * (mh / 1e12) ** (-1.0) * np.exp(-mh / 1e14)
    hmf_grid = hmf_m[:, None] / (1.0 + 0.3 * z[None, :])
    return {
        "z": z,
        "k": k,
        "Mh": mh,
        "chi": chi,
        "Hz": hz,
        "H0": 67.66,
        "Om0": 0.30966,
        "Ode0": 0.69034,
        "Ob_z": np.full(nz, 0.049, dtype=np.float64),
        "Om_z": np.linspace(0.45, 0.85, nz, dtype=np.float64),
        "rho_crit": np.linspace(1.5e11, 5.0e11, nz, dtype=np.float64),
        "mean_density0": 3.9e10,
        "pk_grid": pk_grid,
        "dlnpk_dlnk": np.linspace(0.8, -2.2, nk, dtype=np.float64),
        "hmf_grid": hmf_grid,
        "use_little_h": use_little_h,
    }


def _physical_dndz(grid: CosmologyGrid, nbar: float = 2.0e-4) -> jax.Array:
    """Return physical target dn/(dz ddeg^2) keeping max(<N_cen>) < 1 on grid."""
    return dndz_per_deg2_from_nbar(grid, nbar)


@pytest.fixture(scope="module", autouse=True)
def _enable_float64() -> None:
    """Ensure float64 mode is active even under isolated pytest -k runs."""
    enable_x64()


@pytest.fixture
def synthetic_grid() -> CosmologyGrid:
    """Tiny synthetic CosmologyGrid with use_little_h=False."""
    return CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs(use_little_h=False))


@pytest.fixture
def synthetic_structure(synthetic_grid: CosmologyGrid) -> HaloStructure:
    """Precomputed HaloStructure on the tiny synthetic grid."""
    return compute_halo_structure(synthetic_grid)


@pytest.fixture
def synthetic_dndz(synthetic_grid: CosmologyGrid) -> jax.Array:
    """Physical angular galaxy redshift density dn/(dz ddeg^2) on synthetic_grid."""
    return _physical_dndz(synthetic_grid)


def _make_custom_spec(name: str = "custom_hod") -> ModelSpec:
    """Small two-parameter ModelSpec (one free, one fixed) for custom HOD tests."""
    return ModelSpec(
        name=name,
        description="Synthetic custom HOD for unit tests.",
        params=(
            ParamSpec("amp", default=0.5, bounds=(0.0, 5.0), units="", description="Amplitude"),
            ParamSpec(
                "scale",
                default=2.0,
                bounds=(0.1, 10.0),
                units="",
                description="Fixed multiplier",
                fixed=True,
            ),
        ),
    )


def _make_custom_hod(
    *,
    name: str = "custom_hod",
    strict_conformity: bool = True,
) -> HODObject:
    """Build a valid pure-JAX custom HODObject."""
    spec = _make_custom_spec(name=name)

    def ncen_fn(grid: CosmologyGrid, params: dict[str, Any]) -> jax.Array:
        return params["amp"] * jax.nn.sigmoid(grid.log10Mh - 12.0)

    def nsat_fn(grid: CosmologyGrid, params: dict[str, Any]) -> jax.Array:
        return params["scale"] * params["amp"] * jax.nn.sigmoid(grid.log10Mh - 12.5)

    return HODObject(
        name=name,
        ncen_fn=ncen_fn,
        nsat_fn=nsat_fn,
        spec=spec,
        strict_conformity=strict_conformity,
    )


# ===========================================================================
# 1. API & Packaging Hygiene
# ===========================================================================


class TestExportsAndHygiene:
    def test_physics_galaxy_and_legacy_public_exports(self):
        # galCIB.physics exports galaxy submodule (extensible as cib/tsz/ksz land)
        assert "galaxy" in physics_mod.__all__
        assert physics_mod.galaxy is galaxy_mod

        # Pure-JAX galCIB.physics.galaxy exports
        expected_pure_jax = {
            # Pure-JAX HOD API (pure theory, decoupled from survey dndz)
            "HODComponentFn",
            "HODOccupation",
            "HODObject",
            "DESI_ELG_HOD_SPEC",
            "GHOD_HOD_SPEC",
            "ZHENG05_HOD_SPEC",
            "DESI_ELG_HOD",
            "GHOD_HOD",
            "ZHENG05_HOD",
            "HOD_REGISTRY",
            "evolving_log_mass_jax",
            "ncen_ghod",
            "ncen_mhmq",
            "nsat_elg",
            "ncen_zheng05",
            "nsat_zheng05",
            "evaluate_hod",
            # Angular density scaling & summary observables
            "SR_PER_DEG2",
            "GalaxySummary",
            "comoving_volume_per_z_deg2",
            "resolve_dndz_per_deg2",
            "nbar_from_dndz_per_deg2",
            "dndz_per_deg2_from_nbar",
            "galaxy_dndz_per_deg2",
            "galaxy_number_density",
            "effective_galaxy_bias",
            "satellite_fraction",
            "mean_halo_mass",
            "galaxy_summary",
            "normalize_occupation_to_dndz",
            "rescale_hod_to_dndz",
        }
        assert set(galaxy_mod.__all__) == expected_pure_jax
        for symbol in expected_pure_jax:
            assert hasattr(galaxy_mod, symbol), (
                f"Missing symbol galCIB.physics.galaxy.{symbol}"
            )
        assert galaxy_mod.HODComponentFn is HODComponentFn
        assert SR_PER_DEG2 == pytest.approx((np.pi / 180.0) ** 2, rel=1e-15)

        # Legacy galCIB.galaxy remains 100% untouched
        assert legacy_galaxy_mod.__all__ == [
            "HODModel",
            "get_hod_model",
            "register_hod_model",
        ]
        for symbol in legacy_galaxy_mod.__all__:
            assert hasattr(legacy_galaxy_mod, symbol)

    def test_top_level_galcib_galaxy_exports(self):
        top_level_pure_jax_symbols = (
            "HOD_REGISTRY",
            "HODObject",
            "HODOccupation",
            "evaluate_hod",
            "GalaxySummary",
            "comoving_volume_per_z_deg2",
            "resolve_dndz_per_deg2",
            "nbar_from_dndz_per_deg2",
            "dndz_per_deg2_from_nbar",
            "galaxy_dndz_per_deg2",
            "galaxy_number_density",
            "effective_galaxy_bias",
            "satellite_fraction",
            "mean_halo_mass",
            "galaxy_summary",
            "normalize_occupation_to_dndz",
            "rescale_hod_to_dndz",
        )
        for symbol in top_level_pure_jax_symbols:
            assert symbol in galCIB.__all__, f"Missing galCIB.__all__ entry: {symbol}"
            assert hasattr(galCIB, symbol), f"Missing top-level galCIB.{symbol}"
            assert getattr(galCIB, symbol) is getattr(galaxy_mod, symbol)

        top_level_legacy_symbols = (
            "HODModel",
            "get_hod_model",
            "register_hod_model",
        )
        for symbol in top_level_legacy_symbols:
            assert symbol in galCIB.__all__, f"Missing galCIB.__all__ entry: {symbol}"
            assert hasattr(galCIB, symbol), f"Missing top-level galCIB.{symbol}"
            assert getattr(galCIB, symbol) is getattr(legacy_galaxy_mod, symbol)

    def test_legacy_hod_interface_remains_intact(self):
        dummy_cosmo = SimpleNamespace(
            z=np.array([0.5, 1.0]),
            Mh=np.array([1e11, 1e12, 1e13]),
            log10Mh=np.array([11.0, 12.0, 13.0]),
        )
        elg_legacy = get_hod_model("DESI-ELG", dummy_cosmo)
        z05_legacy = get_hod_model("Zheng05", dummy_cosmo)
        assert isinstance(elg_legacy, HODModel)
        assert isinstance(z05_legacy, HODModel)
        assert callable(register_hod_model)
        ncen_vals = elg_legacy.ncen((5.0, 11.6, 0.3, 0.05))
        assert ncen_vals.shape == (3,)
        assert np.all(np.isfinite(ncen_vals))

    @staticmethod
    def _pure_jax_physics_files() -> list[Path]:
        physics_dir = Path(physics_mod.__file__).resolve().parent
        files = sorted(physics_dir.rglob("*.py"))
        expected = {
            physics_dir / "__init__.py",
            physics_dir / "galaxy" / "__init__.py",
            physics_dir / "galaxy" / "models.py",
            physics_dir / "galaxy" / "observables.py",
        }
        assert expected.issubset(set(files)), f"Missing expected physics files: {expected - set(files)}"
        return files

    def test_only_relative_internal_imports_in_physics_package(self):
        pkg_name = galCIB.__name__
        violations: list[str] = []
        for py_file in self._pure_jax_physics_files():
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == pkg_name or alias.name.startswith(f"{pkg_name}."):
                            violations.append(
                                f"{py_file.name}:{node.lineno}: import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module and (
                        node.module == pkg_name or node.module.startswith(f"{pkg_name}.")
                    ):
                        violations.append(
                            f"{py_file.name}:{node.lineno}: from {node.module} import ..."
                        )
        assert violations == [], f"Absolute self-imports found: {violations}"

    def test_no_private_or_experimental_jax_imports(self):
        forbidden_prefixes = ("jax._src", "jax.experimental", "jax.extend")
        violations: list[str] = []
        for py_file in self._pure_jax_physics_files():
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(
                            alias.name == p or alias.name.startswith(p + ".")
                            for p in forbidden_prefixes
                        ):
                            violations.append(
                                f"{py_file.name}:{node.lineno}: import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if any(mod == p or mod.startswith(p + ".") for p in forbidden_prefixes):
                        violations.append(
                            f"{py_file.name}:{node.lineno}: from {mod} import ..."
                        )
        assert violations == [], f"Unstable JAX imports found: {violations}"

    def test_no_hardcoded_absolute_paths_in_physics_package(self):
        forbidden_substrings = ("/global/", "/pscratch/", "/Users/", "/home/")
        violations: list[str] = []
        for py_file in self._pure_jax_physics_files():
            for lineno, line in enumerate(
                py_file.read_text(encoding="utf-8").splitlines(), start=1
            ):
                for token in forbidden_substrings:
                    if token in line:
                        violations.append(f"{py_file.name}:{lineno}: contains {token!r}")
        assert violations == [], f"Hardcoded paths found: {violations}"


# ===========================================================================
# 2. Pure-Theory HODObject & strict_conformity Contract
# ===========================================================================


class TestHODObjectStrictConformityContract:
    def test_hod_object_is_pure_theory_decoupled_from_survey_dndz(
        self, synthetic_grid: CosmologyGrid, synthetic_dndz: jax.Array
    ):
        # Built-in HODObjects have no normalize_to_dndz / normalize_to_nbar attributes
        for hod in (DESI_ELG_HOD, GHOD_HOD, ZHENG05_HOD):
            assert not hasattr(hod, "normalize_to_dndz")
            assert not hasattr(hod, "normalize_to_nbar")

        # All built-in models evaluate purely from (grid, params) with zero density kwargs
        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                occ = evaluate_hod(name, synthetic_grid)
            assert occ.ncen.shape == (synthetic_grid.NMh, synthetic_grid.Nz)
            assert occ.ncen.dtype == jnp.float64

        # Removed survey kwargs raise TypeError on HODObject, evaluate, and evaluate_hod
        spec = _make_custom_spec()
        fn = lambda g, p: jnp.ones_like(g.log10Mh)  # noqa: E731
        with pytest.raises(TypeError):
            HODObject("x", fn, fn, spec, strict_conformity=True, normalize_to_dndz=True)  # type: ignore[call-arg]
        for kw in (
            {"dndz_per_deg2": synthetic_dndz},
            {"dndz_per_deg2_normed": synthetic_dndz, "Ntot_deg2": 100.0},
        ):
            with pytest.raises(TypeError):
                DESI_ELG_HOD.evaluate(synthetic_grid, **kw)  # type: ignore[call-arg]
            with pytest.raises(TypeError):
                evaluate_hod("DESI-ELG", synthetic_grid, **kw)  # type: ignore[call-arg]

    def test_missing_strict_conformity_raises_type_error(self):
        spec = _make_custom_spec()
        fn = lambda g, p: jnp.ones_like(g.log10Mh)  # noqa: E731
        with pytest.raises(TypeError, match="strict_conformity"):
            HODObject("no_conf", fn, fn, spec)  # type: ignore[call-arg]

    def test_positional_strict_conformity_raises_type_error(self):
        spec = _make_custom_spec()
        fn = lambda g, p: jnp.ones_like(g.log10Mh)  # noqa: E731
        with pytest.raises(TypeError):
            HODObject("pos_conf", fn, fn, spec, True)  # type: ignore[misc]

    @pytest.mark.parametrize(
        "bad_conf",
        [None, 0, 1, "True", "False", 1.0, np.bool_(True), [True]],
    )
    def test_non_bool_strict_conformity_on_constructor_with_conformity_and_occupation(
        self,
        bad_conf: Any,
        synthetic_grid: CosmologyGrid,
    ):
        spec = _make_custom_spec()
        fn = lambda g, p: jnp.ones_like(g.log10Mh)  # noqa: E731

        # 1) HODObject(...)
        with pytest.raises(TypeError, match="strict_conformity"):
            HODObject("bad", fn, fn, spec, strict_conformity=bad_conf)

        # 2) HODObject.with_conformity(...)
        valid_hod = _make_custom_hod(strict_conformity=True)
        with pytest.raises(TypeError, match="strict_conformity"):
            valid_hod.with_conformity(bad_conf)

        # 3) HODOccupation(...)
        ones = jnp.ones((synthetic_grid.NMh, synthetic_grid.Nz), dtype=jnp.float64)
        with pytest.raises(TypeError, match="strict_conformity"):
            HODOccupation(
                ncen=ones,
                nsat=ones,
                nsat_cond=ones,
                strict_conformity=bad_conf,
                model_name="bad",
            )

    @pytest.mark.parametrize(
        "bad_conf",
        [0, 1, "True", "False", 1.0, np.bool_(True), [False]],
    )
    def test_non_bool_strict_conformity_on_evaluate_and_dispatch(
        self,
        bad_conf: Any,
        synthetic_grid: CosmologyGrid,
    ):
        hod = _make_custom_hod(strict_conformity=True)
        with pytest.raises(TypeError, match="strict_conformity"):
            hod.evaluate(synthetic_grid, None, strict_conformity=bad_conf)
        with pytest.raises(TypeError, match="strict_conformity"):
            hod(synthetic_grid, None, strict_conformity=bad_conf)
        with pytest.raises(TypeError, match="strict_conformity"):
            evaluate_hod("DESI-ELG", synthetic_grid, None, strict_conformity=bad_conf)

    def test_none_strict_conformity_on_evaluate_uses_model_default(
        self, synthetic_grid: CosmologyGrid
    ):
        occ_elg = evaluate_hod("DESI-ELG", synthetic_grid, strict_conformity=None)
        assert occ_elg.strict_conformity is True

        occ_ghod = evaluate_hod("GHOD", synthetic_grid, strict_conformity=None)
        assert occ_ghod.strict_conformity is False

        custom_false = _make_custom_hod(strict_conformity=False)
        occ_custom = custom_false.evaluate(synthetic_grid, strict_conformity=None)
        assert occ_custom.strict_conformity is False

    def test_with_conformity_returns_fresh_immutable_copy_without_mutation(
        self, synthetic_grid: CosmologyGrid
    ):
        orig = _make_custom_hod(name="conf_test", strict_conformity=True)
        toggled = orig.with_conformity(False)
        same_copy = orig.with_conformity(True)

        assert orig.strict_conformity is True
        assert toggled.strict_conformity is False
        assert same_copy.strict_conformity is True
        assert toggled is not orig
        assert same_copy is not orig
        assert toggled.name == orig.name
        assert toggled.ncen_fn is orig.ncen_fn
        assert toggled.nsat_fn is orig.nsat_fn
        assert toggled.spec == orig.spec

        # Built-in pure-theory HODObject.with_conformity leaves built-in untouched
        # and satisfies exact nsat(True) == ncen * nsat(False), nsat_cond identical
        elg_noconf = DESI_ELG_HOD.with_conformity(False)
        assert DESI_ELG_HOD.strict_conformity is True
        assert elg_noconf.strict_conformity is False
        occ_true = DESI_ELG_HOD.evaluate(synthetic_grid)
        occ_false = elg_noconf.evaluate(synthetic_grid)
        assert occ_true.strict_conformity is True
        assert occ_false.strict_conformity is False
        npt.assert_allclose(occ_true.nsat, occ_true.ncen * occ_false.nsat, rtol=1e-14)
        npt.assert_allclose(occ_true.nsat_cond, occ_false.nsat_cond, rtol=1e-14)

    def test_hod_object_immutability_and_call_alias(self, synthetic_grid: CosmologyGrid):
        hod = _make_custom_hod(strict_conformity=True)
        for attr, val in (
            ("name", "other"),
            ("ncen_fn", hod.nsat_fn),
            ("nsat_fn", hod.ncen_fn),
            ("spec", _make_custom_spec("other")),
            ("strict_conformity", False),
        ):
            with pytest.raises(FrozenInstanceError):
                setattr(hod, attr, val)

        # __call__ matches evaluate identically for default & overridden conformity
        for conf in (None, True, False):
            a = hod.evaluate(synthetic_grid, None, strict_conformity=conf)
            b = hod(synthetic_grid, None, strict_conformity=conf)
            assert a.strict_conformity is b.strict_conformity
            assert a.model_name == b.model_name
            for la, lb in zip(
                jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
            ):
                npt.assert_array_equal(la, lb)

    def test_hod_object_hashability_static_jit_and_dataclasses_replace(
        self, synthetic_grid: CosmologyGrid
    ):
        hod_a = DESI_ELG_HOD
        hod_b = DESI_ELG_HOD.with_conformity(True)
        hod_false = DESI_ELG_HOD.with_conformity(False)

        # Hashable and equal HODObjects produce equal hashes
        assert hod_a == hod_b
        assert hash(hod_a) == hash(hod_b)
        assert hod_a != hod_false

        # Works as a static_argnames entry in jax.jit (compile-once per static HODObject);
        # use jax.jit(fn, static_argnames=...) form for Python 3.10 / jax 0.6.2 CI compatibility.
        trace_count = 0

        def _run_with_static_hod(
            hod: HODObject,
            grid: CosmologyGrid,
            params: dict[str, Any],
        ) -> HODOccupation:
            nonlocal trace_count
            trace_count += 1
            return hod.evaluate(grid, params)

        run_with_static_hod = jax.jit(_run_with_static_hod, static_argnames=("hod",))

        p1 = {
            k: jnp.asarray(v, dtype=jnp.float64)
            for k, v in DESI_ELG_HOD_SPEC.defaults().items()
        }
        p2 = {**p1, "As": jnp.asarray(0.55, dtype=jnp.float64)}
        occ1 = run_with_static_hod(hod_a, synthetic_grid, p1)
        assert trace_count == 1
        occ2 = run_with_static_hod(hod_b, synthetic_grid, p2)
        assert trace_count == 1  # equal hashable HODObject reuses compiled executable
        assert occ1.strict_conformity is True
        assert occ2.strict_conformity is True

        occ_f = run_with_static_hod(hod_false, synthetic_grid, p1)
        assert trace_count == 2  # different strict_conformity retraces cleanly
        assert occ_f.strict_conformity is False

        # dataclasses.replace enforces strict_conformity bool check
        for bad_conf in (1, 0, None, "True"):
            with pytest.raises(TypeError, match="strict_conformity"):
                dc_replace(hod_a, strict_conformity=bad_conf)  # type: ignore[arg-type]

        replaced = dc_replace(hod_a, strict_conformity=False)
        assert replaced == hod_false
        assert replaced.strict_conformity is False
        assert hod_a.strict_conformity is True

    def test_custom_hod_object_validation_errors(self, synthetic_grid: CosmologyGrid):
        spec = _make_custom_spec()
        valid_fn = lambda g, p: jnp.ones_like(g.log10Mh)  # noqa: E731

        # Empty or non-string name
        for bad_name in ("", None, 123):
            with pytest.raises(ValueError, match="non-empty string"):
                HODObject(
                    bad_name,  # type: ignore[arg-type]
                    valid_fn,
                    valid_fn,
                    spec,
                    strict_conformity=True,
                )

        # Non-callable ncen_fn / nsat_fn
        for bad_fn in (None, 42, "not_callable"):
            with pytest.raises(TypeError, match="ncen_fn must be callable"):
                HODObject("bad", bad_fn, valid_fn, spec, strict_conformity=True)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="nsat_fn must be callable"):
                HODObject("bad", valid_fn, bad_fn, spec, strict_conformity=True)  # type: ignore[arg-type]

        # Non-ModelSpec spec
        for bad_spec in (None, {}, "spec", 123):
            with pytest.raises(TypeError, match="ModelSpec"):
                HODObject("bad", valid_fn, valid_fn, bad_spec, strict_conformity=True)  # type: ignore[arg-type]

        # Bad output shapes from custom callables
        nm, nz = synthetic_grid.NMh, synthetic_grid.Nz
        bad_shapes = [
            (),
            (nm + 1,),
            (nz,),
            (nm, nz + 1),
            (nm + 1, nz),
            (nm, nz, 1),
        ]
        for bad_shape in bad_shapes:
            bad_ncen_hod = HODObject(
                "bad_ncen_shape",
                lambda g, p, s=bad_shape: jnp.ones(s, dtype=jnp.float64),
                valid_fn,
                spec,
                strict_conformity=True,
            )
            with pytest.raises(ValueError, match=r"bad_ncen_shape\.ncen"):
                bad_ncen_hod.evaluate(synthetic_grid)

            bad_nsat_hod = HODObject(
                "bad_nsat_shape",
                valid_fn,
                lambda g, p, s=bad_shape: jnp.ones(s, dtype=jnp.float64),
                spec,
                strict_conformity=False,
            )
            with pytest.raises(ValueError, match=r"bad_nsat_shape\.nsat"):
                bad_nsat_hod.evaluate(synthetic_grid)

    def test_hod_occupation_validation_immutability_and_pair_properties(
        self, synthetic_grid: CosmologyGrid
    ):
        nm, nz = synthetic_grid.NMh, synthetic_grid.Nz
        ncen = jnp.full((nm, nz), 0.25, dtype=jnp.float64)
        mu_s = jnp.full((nm, nz), 0.8, dtype=jnp.float64)

        # Non-str model_name raises TypeError
        for bad_model_name in (None, 123, ["DESI-ELG"]):
            with pytest.raises(TypeError, match="model_name must be a str"):
                HODOccupation(
                    ncen=ncen,
                    nsat=ncen * mu_s,
                    nsat_cond=mu_s,
                    strict_conformity=True,
                    model_name=bad_model_name,  # type: ignore[arg-type]
                )

        # Strict conformity == True
        occ_true = HODOccupation(
            ncen=ncen,
            nsat=ncen * mu_s,
            nsat_cond=mu_s,
            strict_conformity=True,
            model_name="test",
        )
        npt.assert_allclose(occ_true.ntot, ncen + ncen * mu_s, rtol=1e-14)
        npt.assert_allclose(occ_true.cen_sat_pairs, occ_true.nsat, rtol=1e-14)
        npt.assert_allclose(occ_true.sat_sat_pairs, ncen * mu_s * mu_s, rtol=1e-14)

        # Strict conformity == False
        occ_false = HODOccupation(
            ncen=ncen,
            nsat=mu_s,
            nsat_cond=mu_s,
            strict_conformity=False,
            model_name="test",
        )
        npt.assert_allclose(occ_false.ntot, ncen + mu_s, rtol=1e-14)
        npt.assert_allclose(occ_false.cen_sat_pairs, ncen * mu_s, rtol=1e-14)
        npt.assert_allclose(occ_false.sat_sat_pairs, mu_s * mu_s, rtol=1e-14)

        # Immutability
        for attr, val in (
            ("ncen", jnp.zeros_like(ncen)),
            ("nsat", jnp.zeros_like(ncen)),
            ("nsat_cond", jnp.zeros_like(ncen)),
            ("strict_conformity", False),
            ("model_name", "other"),
        ):
            with pytest.raises(FrozenInstanceError):
                setattr(occ_true, attr, val)


# ===========================================================================
# 3. ModelSpec / ParamSpec / HOD_REGISTRY Contracts & Guards
# ===========================================================================


class TestHODRegistryAndSpecs:
    def test_registered_models_defaults_and_conformity_metadata(self):
        assert HOD_REGISTRY.category == "hod"
        assert HOD_REGISTRY.list_models() == ["DESI-ELG", "GHOD", "Zheng05"]
        assert len(HOD_REGISTRY) == 3

        assert HOD_REGISTRY.get("DESI-ELG") is DESI_ELG_HOD
        assert HOD_REGISTRY.get("GHOD") is GHOD_HOD
        assert HOD_REGISTRY.get("Zheng05") is ZHENG05_HOD

        assert HOD_REGISTRY.get_spec("DESI-ELG") == DESI_ELG_HOD_SPEC
        assert HOD_REGISTRY.get_spec("GHOD") == GHOD_HOD_SPEC
        assert HOD_REGISTRY.get_spec("Zheng05") == ZHENG05_HOD_SPEC

        # Default strict_conformity per model
        assert DESI_ELG_HOD.strict_conformity is True
        assert GHOD_HOD.strict_conformity is False
        assert ZHENG05_HOD.strict_conformity is True

        # Pure scalar HOD specs — no nbar_target in any ModelSpec
        for spec in (DESI_ELG_HOD_SPEC, GHOD_HOD_SPEC, ZHENG05_HOD_SPEC):
            assert "nbar_target" not in spec.param_map

        # DESI-ELG schema
        assert DESI_ELG_HOD_SPEC.required_params == (
            "gamma",
            "log10Mc",
            "sigmaM",
            "Ac",
            "As",
            "log10M0",
            "log10M1",
            "alpha_sat",
        )
        assert DESI_ELG_HOD_SPEC.fixed_params == ("Ac", "log10M1")
        assert DESI_ELG_HOD_SPEC.free_params == (
            "gamma",
            "log10Mc",
            "sigmaM",
            "As",
            "log10M0",
            "alpha_sat",
        )
        assert HOD_REGISTRY.required_params("DESI-ELG") == DESI_ELG_HOD_SPEC.required_params
        assert DESI_ELG_HOD_SPEC.param_map["Ac"].default == pytest.approx(0.1)
        assert DESI_ELG_HOD_SPEC.param_map["Ac"].fixed is True
        assert DESI_ELG_HOD_SPEC.param_map["As"].default == pytest.approx(0.41)
        assert DESI_ELG_HOD_SPEC.param_map["alpha_sat"].default == pytest.approx(0.81)
        assert DESI_ELG_HOD_SPEC.param_map["alpha_sat"].bounds == (0.0, 3.0)

        # GHOD schema
        assert GHOD_HOD_SPEC.required_params == (
            "log10Mc",
            "sigmaM",
            "Ac",
            "As",
            "log10M0",
            "log10M1",
            "alpha_sat",
        )
        assert GHOD_HOD_SPEC.fixed_params == ("Ac", "log10M1")
        assert GHOD_HOD_SPEC.free_params == (
            "log10Mc",
            "sigmaM",
            "As",
            "log10M0",
            "alpha_sat",
        )
        assert HOD_REGISTRY.required_params("GHOD") == GHOD_HOD_SPEC.required_params
        assert GHOD_HOD_SPEC.param_map["Ac"].default == pytest.approx(1.0)
        assert GHOD_HOD_SPEC.param_map["Ac"].fixed is True
        assert GHOD_HOD_SPEC.param_map["As"].default == pytest.approx(0.625)
        assert GHOD_HOD_SPEC.param_map["alpha_sat"].default == pytest.approx(0.81)
        assert GHOD_HOD_SPEC.param_map["alpha_sat"].bounds == (0.0, 3.0)

        # Zheng05 schema
        assert ZHENG05_HOD_SPEC.required_params == (
            "log10Mmin",
            "sigma_lnM",
            "log10M0",
            "log10M1",
            "alpha_sat",
            "mup_Mmin",
            "mup_M1",
        )
        assert ZHENG05_HOD_SPEC.fixed_params == ("mup_Mmin", "mup_M1")
        assert ZHENG05_HOD_SPEC.free_params == (
            "log10Mmin",
            "sigma_lnM",
            "log10M0",
            "log10M1",
            "alpha_sat",
        )
        assert ZHENG05_HOD_SPEC.defaults()["mup_Mmin"] == 0.0
        assert ZHENG05_HOD_SPEC.defaults()["mup_M1"] == 0.0
        assert ZHENG05_HOD_SPEC.param_map["alpha_sat"].bounds == (0.0, 3.0)
        assert HOD_REGISTRY.required_params("Zheng05") == ZHENG05_HOD_SPEC.required_params

        # Every ParamSpec across all 3 models has finite bounds containing default & description
        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            spec = HOD_REGISTRY.get_spec(name)
            assert spec.description
            for p in spec.params:
                assert p.description
                assert p.bounds is not None
                lo, hi = p.bounds
                assert lo <= p.default <= hi

    @pytest.mark.parametrize("name", ["DESI-ELG", "GHOD", "Zheng05"])
    def test_spec_validate_and_vector_roundtrip(self, name: str):
        spec = HOD_REGISTRY.get_spec(name)
        defaults = spec.defaults()
        validated = spec.validate(defaults)
        assert validated == defaults
        assert validated is not defaults

        # Default to_vector / from_vector uses free_params
        vec = spec.to_vector(defaults)
        assert vec.shape == (len(spec.free_params),)
        assert vec.dtype == jnp.float64
        restored = spec.from_vector(vec)
        assert tuple(restored.keys()) == spec.required_params
        for k in spec.required_params:
            npt.assert_allclose(float(restored[k]), defaults[k], rtol=1e-14)

        # Full required_params vector roundtrip (including fixed params)
        vec_all = spec.to_vector(defaults, names=spec.required_params)
        assert vec_all.shape == (len(spec.required_params),)
        assert vec_all.dtype == jnp.float64
        restored_all = spec.from_vector(vec_all, names=spec.required_params)
        for k in spec.required_params:
            npt.assert_allclose(float(restored_all[k]), defaults[k], rtol=1e-14)

        # Validation error paths: unknown key, missing key, out-of-bounds, non-finite
        with pytest.raises(KeyError, match="Unknown parameter"):
            spec.validate({**defaults, "extra_bogus": 1.0})

        first_free = spec.free_params[0]
        missing_dict = {k: v for k, v in defaults.items() if k != first_free}
        with pytest.raises(KeyError, match="Missing required parameter"):
            spec.validate(missing_dict)
        # allow_missing populates defaults without mutating caller dict
        filled = spec.validate(missing_dict, allow_missing=True)
        assert first_free not in missing_dict
        assert filled[first_free] == defaults[first_free]

        lo, hi = spec.param_map[first_free].bounds  # type: ignore[misc]
        with pytest.raises(ValueError, match="outside bounds"):
            spec.validate({**defaults, first_free: hi + 10.0})
        with pytest.raises(ValueError, match="outside bounds"):
            spec.validate({**defaults, first_free: lo - 10.0})
        with pytest.raises(ValueError, match="must be finite"):
            spec.validate({**defaults, first_free: float("nan")})

    @pytest.mark.parametrize("ext", [".yaml", ".yml", ".json"])
    def test_yaml_json_config_roundtrip(
        self,
        tmp_path: Path,
        ext: str,
        synthetic_grid: CosmologyGrid,
    ):
        payload = {
            "specs": {
                name: HOD_REGISTRY.get_spec(name).to_dict()
                for name in ("DESI-ELG", "GHOD", "Zheng05")
            },
            "defaults": {
                name: HOD_REGISTRY.get_spec(name).defaults()
                for name in ("DESI-ELG", "GHOD", "Zheng05")
            },
        }
        cfg_path = tmp_path / f"hod_models{ext}"
        save_config(payload, cfg_path)
        loaded = load_config(cfg_path)

        for name, expected_spec in (
            ("DESI-ELG", DESI_ELG_HOD_SPEC),
            ("GHOD", GHOD_HOD_SPEC),
            ("Zheng05", ZHENG05_HOD_SPEC),
        ):
            reconstructed = ModelSpec.from_dict(loaded["specs"][name])
            assert reconstructed == expected_spec
            occ_disk = evaluate_hod(name, synthetic_grid, loaded["defaults"][name])
            occ_mem = evaluate_hod(name, synthetic_grid, None)
            assert occ_disk.strict_conformity is occ_mem.strict_conformity
            for a, b in zip(
                jax.tree_util.tree_leaves(occ_disk),
                jax.tree_util.tree_leaves(occ_mem),
            ):
                npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

    def test_static_key_validation_and_no_caller_mutation(
        self, synthetic_grid: CosmologyGrid
    ):
        # Unknown model name
        with pytest.raises(KeyError, match="Unknown hod model"):
            evaluate_hod("NonExistentHOD", synthetic_grid)
        with pytest.raises(KeyError, match="Unknown hod model"):
            HOD_REGISTRY.get("NonExistentHOD")

        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            hod = HOD_REGISTRY.get(name)
            spec = HOD_REGISTRY.get_spec(name)
            defaults = spec.defaults()

            # 1) Unknown keys raise KeyError
            with pytest.raises(KeyError, match=r"Unknown parameter.*bogus"):
                evaluate_hod(name, synthetic_grid, {**defaults, "bogus": 1.0})
            with pytest.raises(KeyError, match=r"Unknown parameter.*typo"):
                hod.evaluate(synthetic_grid, {**defaults, "typo": 0.0})

            # 2) Missing required free keys raise KeyError
            for free_k in spec.free_params:
                incomplete = {k: v for k, v in defaults.items() if k != free_k}
                with pytest.raises(
                    KeyError, match=rf"Missing required parameter.*{free_k}"
                ):
                    evaluate_hod(name, synthetic_grid, incomplete)
                with pytest.raises(
                    KeyError, match=rf"Missing required parameter.*{free_k}"
                ):
                    hod.evaluate(synthetic_grid, incomplete)

            # 3) Omitting fixed keys auto-populates defaults WITHOUT mutating caller dict
            free_only = {k: defaults[k] for k in spec.free_params}
            free_snapshot = dict(free_only)
            occ_free_only = evaluate_hod(name, synthetic_grid, free_only)
            occ_defaults_none = evaluate_hod(name, synthetic_grid, None)
            occ_full = evaluate_hod(name, synthetic_grid, defaults)
            assert free_only == free_snapshot
            for fixed_k in spec.fixed_params:
                assert fixed_k not in free_only

            for a, b, c in zip(
                jax.tree_util.tree_leaves(occ_free_only),
                jax.tree_util.tree_leaves(occ_defaults_none),
                jax.tree_util.tree_leaves(occ_full),
            ):
                npt.assert_array_equal(a, b)
                npt.assert_array_equal(a, c)

        # 4) Explicit override of fixed keys takes effect (e.g., Zheng05 redshift slopes)
        z05_base = evaluate_hod("Zheng05", synthetic_grid)
        z05_evolved = evaluate_hod(
            "Zheng05",
            synthetic_grid,
            {**ZHENG05_HOD_SPEC.defaults(), "mup_Mmin": 1.0, "mup_M1": 0.8},
        )
        assert not np.allclose(z05_evolved.ncen, z05_base.ncen)
        assert not np.allclose(z05_evolved.nsat, z05_base.nsat)

        # 5) Omitted fixed keys work cleanly under jax.jit and jax.grad
        elg_free = {
            k: jnp.asarray(v, dtype=jnp.float64)
            for k, v in DESI_ELG_HOD_SPEC.defaults().items()
            if k not in DESI_ELG_HOD_SPEC.fixed_params
        }
        jit_eval = jax.jit(
            evaluate_hod, static_argnames=("name", "strict_conformity")
        )
        occ_jit = jit_eval("DESI-ELG", synthetic_grid, elg_free)
        occ_eager = evaluate_hod("DESI-ELG", synthetic_grid, elg_free)
        for a, b in zip(
            jax.tree_util.tree_leaves(occ_jit), jax.tree_util.tree_leaves(occ_eager)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

        grads = jax.jit(
            jax.grad(
                lambda p: jnp.sum(evaluate_hod("DESI-ELG", synthetic_grid, p).ntot)
            )
        )(elg_free)
        assert set(grads.keys()) == set(DESI_ELG_HOD_SPEC.free_params)
        for gval in grads.values():
            assert gval.dtype == jnp.float64
            assert np.isfinite(float(gval))

    def test_p3_allow_negative_alpha_default_opt_in_and_jit_nan(
        self, synthetic_grid: CosmologyGrid, synthetic_dndz: jax.Array
    ):
        lm = synthetic_grid.log10Mh

        # 1) Default allow_negative_alpha=False: concrete < 0 raises ValueError
        for bad_alpha in (-0.31, -1e-6, jnp.array([0.5, -0.01], dtype=jnp.float64)):
            with pytest.raises(ValueError, match="alpha_sat must be >= 0.0"):
                nsat_elg(
                    lm[:, None] if jnp.ndim(bad_alpha) else lm,
                    0.2,
                    11.5,
                    13.0,
                    bad_alpha,
                )
            with pytest.raises(ValueError, match="alpha_sat must be >= 0.0"):
                nsat_zheng05(
                    lm[:, None] if jnp.ndim(bad_alpha) else lm,
                    11.5,
                    12.8,
                    bad_alpha,
                )

        # Boundary alpha_sat == 0.0 is accepted cleanly with zero warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            s_zero = nsat_elg(lm, 0.2, 11.5, 13.0, 0.0)
            z_zero = nsat_zheng05(lm, 11.5, 12.8, 0.0)
        assert s_zero.dtype == jnp.float64 and np.all(np.isfinite(s_zero))
        assert z_zero.dtype == jnp.float64 and np.all(np.isfinite(z_zero))

        # Default allow_negative_alpha=False under jax.jit returns NaN for traced alpha < 0
        jit_nsat_default = jax.jit(lambda a: nsat_elg(lm, 0.2, 11.5, 13.0, a))
        jit_z05_default = jax.jit(lambda a: nsat_zheng05(lm, 11.5, 12.8, a))
        assert np.all(np.isnan(jit_nsat_default(jnp.asarray(-0.2, dtype=jnp.float64))))
        assert np.all(np.isnan(jit_z05_default(jnp.asarray(-0.2, dtype=jnp.float64))))

        # evaluate_hod and spec.validate() reject negative alpha_sat by default for all 3 models
        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            spec = HOD_REGISTRY.get_spec(name)
            bad_params = {**spec.defaults(), "alpha_sat": -0.25}
            with pytest.raises(ValueError, match="outside bounds"):
                spec.validate(bad_params)
            with pytest.raises(ValueError, match="alpha_sat must be >= 0.0"):
                evaluate_hod(name, synthetic_grid, bad_params)
            # Traced negative alpha_sat under jax.jit returns NaN
            jit_hod_def = jax.jit(
                lambda a, n=name, d=spec.defaults(): evaluate_hod(
                    n, synthetic_grid, {**d, "alpha_sat": a}
                )
            )
            occ_bad = jit_hod_def(jnp.asarray(-0.25, dtype=jnp.float64))
            assert np.all(np.isnan(occ_bad.nsat))

        # 2) allow_negative_alpha=True: emits UserWarning and accepts -1.0 < alpha_sat < 0.0
        with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
            s_neg = nsat_elg(lm, 0.2, 11.5, 13.0, -0.31, allow_negative_alpha=True)
        assert s_neg.dtype == jnp.float64 and np.all(np.isfinite(s_neg))

        with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
            z_neg = nsat_zheng05(lm, 11.5, 12.8, -0.1983, allow_negative_alpha=True)
        assert z_neg.dtype == jnp.float64 and np.all(np.isfinite(z_neg))

        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            spec = HOD_REGISTRY.get_spec(name)
            hod = HOD_REGISTRY.get(name)
            neg_params = {**spec.defaults(), "alpha_sat": -0.1983}
            with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
                occ_eval = evaluate_hod(
                    name, synthetic_grid, neg_params, allow_negative_alpha=True
                )
            with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
                occ_obj = hod.evaluate(
                    synthetic_grid, neg_params, allow_negative_alpha=True
                )
            assert np.all(np.isfinite(occ_eval.nsat))
            npt.assert_allclose(occ_eval.nsat, occ_obj.nsat, rtol=1e-14)

        # rescale_hod_to_dndz supports allow_negative_alpha=True with UserWarning
        ghod_neg = {**GHOD_HOD_SPEC.defaults(), "alpha_sat": -0.31}
        with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
            rescaled_neg, fac_neg = rescale_hod_to_dndz(
                synthetic_grid,
                GHOD_HOD,
                ghod_neg,
                dndz_per_deg2=synthetic_dndz,
                allow_negative_alpha=True,
            )
        assert fac_neg.dtype == jnp.float64 and np.isfinite(float(fac_neg))
        assert np.isfinite(float(rescaled_neg["As"]))

        # 3) allow_negative_alpha=True still rejects alpha_sat <= -1.0 (concrete ValueError & jit NaN)
        for non_int_alpha in (-1.0, -1.5):
            with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
                with pytest.raises(ValueError, match="strictly > -1.0"):
                    nsat_elg(
                        lm, 0.2, 11.5, 13.0, non_int_alpha, allow_negative_alpha=True
                    )
            with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
                with pytest.raises(ValueError, match="strictly > -1.0"):
                    evaluate_hod(
                        "GHOD",
                        synthetic_grid,
                        {**GHOD_HOD_SPEC.defaults(), "alpha_sat": non_int_alpha},
                        allow_negative_alpha=True,
                    )

        jit_nsat_optin = jax.jit(
            lambda a: nsat_elg(lm, 0.2, 11.5, 13.0, a, allow_negative_alpha=True)
        )
        with pytest.warns(UserWarning, match="allow_negative_alpha=True"):
            out_valid = jit_nsat_optin(jnp.asarray(-0.31, dtype=jnp.float64))
        assert np.all(np.isfinite(out_valid))
        assert np.all(np.isnan(jit_nsat_optin(jnp.asarray(-1.0, dtype=jnp.float64))))
        assert np.all(np.isnan(jit_nsat_optin(jnp.asarray(-1.5, dtype=jnp.float64))))

        # 4) Non-bool allow_negative_alpha raises TypeError everywhere
        for bad_flag in (None, 0, 1, "True"):
            with pytest.raises(TypeError, match="allow_negative_alpha"):
                nsat_elg(lm, 0.2, 11.5, 13.0, 0.8, allow_negative_alpha=bad_flag)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="allow_negative_alpha"):
                nsat_zheng05(lm, 11.5, 12.8, 0.8, allow_negative_alpha=bad_flag)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="allow_negative_alpha"):
                DESI_ELG_HOD.evaluate(
                    synthetic_grid, None, allow_negative_alpha=bad_flag  # type: ignore[arg-type]
                )
            with pytest.raises(TypeError, match="allow_negative_alpha"):
                evaluate_hod(
                    "DESI-ELG", synthetic_grid, None, allow_negative_alpha=bad_flag  # type: ignore[arg-type]
                )

    def test_s1_conformity_override_warning_with_default_amplitudes(
        self, synthetic_grid: CosmologyGrid
    ):
        # 1) Overriding strict_conformity with params=None emits UserWarning (S1)
        with pytest.warns(UserWarning, match="Overriding strict_conformity"):
            evaluate_hod("DESI-ELG", synthetic_grid, None, strict_conformity=False)
        with pytest.warns(UserWarning, match="Overriding strict_conformity"):
            evaluate_hod("GHOD", synthetic_grid, None, strict_conformity=True)

        # 2) Omitting fixed Ac while overriding strict_conformity emits UserWarning
        elg_no_ac = {
            k: v for k, v in DESI_ELG_HOD_SPEC.defaults().items() if k != "Ac"
        }
        with pytest.warns(UserWarning, match="Overriding strict_conformity"):
            evaluate_hod(
                "DESI-ELG", synthetic_grid, elg_no_ac, strict_conformity=False
            )

        # 3) Explicitly providing BOTH Ac and As suppresses S1 warning cleanly
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            occ_elg_f = evaluate_hod(
                "DESI-ELG",
                synthetic_grid,
                DESI_ELG_HOD_SPEC.defaults(),
                strict_conformity=False,
            )
            occ_ghod_t = evaluate_hod(
                "GHOD",
                synthetic_grid,
                GHOD_HOD_SPEC.defaults(),
                strict_conformity=True,
            )
        assert occ_elg_f.strict_conformity is False
        assert occ_ghod_t.strict_conformity is True

    def test_s2_little_h_default_fill_warning_and_explicit_silence(self):
        grid_h = CosmologyGrid.from_arrays(
            **_make_synthetic_grid_kwargs(use_little_h=True)
        )

        # 1) params=None on use_little_h=True emits UserWarning for h-dependent mass defaults
        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            with pytest.warns(UserWarning, match="use_little_h=True"):
                evaluate_hod(name, grid_h, None)

        # 2) Omitting fixed=True log10M1 on use_little_h=True emits UserWarning
        elg_no_m1 = {
            k: v for k, v in DESI_ELG_HOD_SPEC.defaults().items() if k != "log10M1"
        }
        with pytest.warns(UserWarning, match=r"use_little_h=True.*log10M1"):
            evaluate_hod("DESI-ELG", grid_h, elg_no_m1)

        # 3) Explicitly supplying all mass params (including log10M1) produces ZERO warnings
        # (even when omitting dimensionless fixed Ac)
        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            spec = HOD_REGISTRY.get_spec(name)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                occ = evaluate_hod(name, grid_h, spec.defaults())
            assert occ.ncen.dtype == jnp.float64

        elg_no_ac_only = {
            k: v for k, v in DESI_ELG_HOD_SPEC.defaults().items() if k != "Ac"
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _ = evaluate_hod("DESI-ELG", grid_h, elg_no_ac_only)

    def test_s3_concrete_domain_validation_jit_nan_non_scalar_sigma_and_primitive_nan(
        self, synthetic_grid: CosmologyGrid
    ):
        elg_def = DESI_ELG_HOD_SPEC.defaults()
        ghod_def = GHOD_HOD_SPEC.defaults()
        z05_def = ZHENG05_HOD_SPEC.defaults()

        # 1) Concrete invalid domain values raise ValueError in evaluate_hod
        for bad_sig in (0.0, -0.1):
            with pytest.raises(ValueError, match="sigmaM"):
                evaluate_hod("DESI-ELG", synthetic_grid, {**elg_def, "sigmaM": bad_sig})
            with pytest.raises(ValueError, match="sigmaM"):
                evaluate_hod("GHOD", synthetic_grid, {**ghod_def, "sigmaM": bad_sig})
            with pytest.raises(ValueError, match="sigma_lnM"):
                evaluate_hod("Zheng05", synthetic_grid, {**z05_def, "sigma_lnM": bad_sig})

        with pytest.raises(ValueError, match="Ac"):
            evaluate_hod("DESI-ELG", synthetic_grid, {**elg_def, "Ac": -0.05})
        with pytest.raises(ValueError, match="Ac"):
            evaluate_hod("GHOD", synthetic_grid, {**ghod_def, "Ac": -0.05})
        with pytest.raises(ValueError, match="As"):
            evaluate_hod("DESI-ELG", synthetic_grid, {**elg_def, "As": -0.1})

        # Non-finite (NaN / inf) parameter values raise ValueError in evaluate_hod
        for bad_nf in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="must be finite"):
                evaluate_hod("DESI-ELG", synthetic_grid, {**elg_def, "gamma": bad_nf})
            with pytest.raises(ValueError, match="must be finite"):
                evaluate_hod("Zheng05", synthetic_grid, {**z05_def, "log10Mmin": bad_nf})

        # 2) Non-scalar concrete sigmaM / sigma_lnM works cleanly without bare TypeError
        nz = synthetic_grid.Nz
        z05_arr_sig = {
            **z05_def,
            "sigma_lnM": jnp.array([[0.35, 0.40, 0.45]], dtype=jnp.float64),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            occ_z_arr = evaluate_hod("Zheng05", synthetic_grid, z05_arr_sig)
        assert occ_z_arr.ncen.shape == (synthetic_grid.NMh, nz)
        assert np.all(np.isfinite(occ_z_arr.ncen))

        sig_spec = ModelSpec(
            name="arr_sig_hod",
            description="Custom HOD accepting (1, Nz) sigmaM.",
            params=(
                ParamSpec("sigmaM", default=0.3, bounds=(0.01, 2.0)),
                ParamSpec("Ac", default=0.1, bounds=(0.0, 2.0)),
            ),
        )
        sig_hod = HODObject(
            name="arr_sig_hod",
            ncen_fn=lambda g, p: ncen_ghod(g.log10Mh[:, None], 12.0, p["sigmaM"], p["Ac"]),
            nsat_fn=lambda g, p: jnp.zeros((g.NMh, g.Nz), dtype=jnp.float64),
            spec=sig_spec,
            strict_conformity=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            occ_sig_arr = sig_hod.evaluate(
                synthetic_grid,
                {
                    "sigmaM": jnp.array([[0.25, 0.30, 0.35]], dtype=jnp.float64),
                    "Ac": 0.1,
                },
            )
        assert occ_sig_arr.ncen.shape == (synthetic_grid.NMh, nz)
        assert np.all(np.isfinite(occ_sig_arr.ncen))

        # 3) Under jax.jit, traced domain violations produce NaN (loud failure)
        jit_elg = jax.jit(lambda p: evaluate_hod("DESI-ELG", synthetic_grid, p))
        jit_z05 = jax.jit(lambda p: evaluate_hod("Zheng05", synthetic_grid, p))

        elg_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in elg_def.items()}
        z05_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in z05_def.items()}

        for key, bad_v in (
            ("sigmaM", 0.0),
            ("sigmaM", -0.2),
            ("Ac", -0.1),
            ("As", -0.1),
        ):
            occ = jit_elg({**elg_j, key: jnp.asarray(bad_v, dtype=jnp.float64)})
            assert np.all(np.isnan(occ.nsat)), f"Expected NaN for traced DESI-ELG {key}={bad_v}"

        for bad_sig in (0.0, -0.3):
            occ_z = jit_z05({**z05_j, "sigma_lnM": jnp.asarray(bad_sig, dtype=jnp.float64)})
            assert np.all(np.isnan(occ_z.ncen))

        # 4) Low-level primitives still propagate NaN inputs as NaN without raising
        lm_nan = jnp.array([11.5, jnp.nan, 13.0], dtype=jnp.float64)
        for out in (
            ncen_ghod(lm_nan, 12.0, 0.3, 0.1),
            ncen_mhmq(lm_nan, 5.0, 12.0, 0.3, 0.1),
            nsat_elg(lm_nan, 0.4, 11.5, 13.0, 0.8),
            ncen_zheng05(lm_nan, 11.5, 0.4),
            nsat_zheng05(lm_nan, 11.5, 12.8, 1.0),
        ):
            assert np.isfinite(float(out[0]))
            assert np.isnan(float(out[1]))
            assert np.isfinite(float(out[2]))

    def test_n1_coarse_mass_grid_warning_and_fine_grid_silence(self):
        # Coarse grid: np.logspace(7, 15, 100) has dlog10Mh = 8/99 = 0.0808 dex > 1.2 * 0.0548 dex
        kw_coarse = _make_synthetic_grid_kwargs(nm=100)
        mh_coarse = np.logspace(7.0, 15.0, 100, dtype=np.float64)
        kw_coarse["Mh"] = mh_coarse
        hmf_c = 1e-2 * (mh_coarse / 1e12) ** (-1.0) * np.exp(-mh_coarse / 1e14)
        kw_coarse["hmf_grid"] = hmf_c[:, None] / (1.0 + 0.3 * kw_coarse["z"][None, :])
        grid_coarse = CosmologyGrid.from_arrays(**kw_coarse)

        with pytest.warns(UserWarning, match="under-resolves"):
            evaluate_hod("DESI-ELG", grid_coarse)

        # Fine grid: np.logspace(7, 15, 161) has dlog10Mh = 8/160 = 0.05 dex -> ZERO warnings
        kw_fine = _make_synthetic_grid_kwargs(nm=161)
        mh_fine = np.logspace(7.0, 15.0, 161, dtype=np.float64)
        kw_fine["Mh"] = mh_fine
        hmf_f = 1e-2 * (mh_fine / 1e12) ** (-1.0) * np.exp(-mh_fine / 1e14)
        kw_fine["hmf_grid"] = hmf_f[:, None] / (1.0 + 0.3 * kw_fine["z"][None, :])
        grid_fine = CosmologyGrid.from_arrays(**kw_fine)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            occ_fine = evaluate_hod("DESI-ELG", grid_fine)
        assert occ_fine.ncen.shape == (161, grid_fine.Nz)

    def test_non_mapping_params_raise_type_error(self, synthetic_grid: CosmologyGrid):
        custom = _make_custom_hod(strict_conformity=True)
        for bad_params in ([0.5, 2.0], (0.5, 2.0), "amp=0.5", 42, np.array([0.5])):
            with pytest.raises(TypeError, match="named Mapping"):
                evaluate_hod("DESI-ELG", synthetic_grid, bad_params)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="named Mapping"):
                custom.evaluate(synthetic_grid, bad_params)  # type: ignore[arg-type]

    def test_s4_mismatched_registry_spec_raises_and_with_spec_succeeds(
        self, synthetic_grid: CosmologyGrid
    ):
        hod = _make_custom_hod(name="sot_hod", strict_conformity=True)
        new_spec = ModelSpec(
            name="sot_hod",
            description="Updated spec overriding fixed default for scale.",
            params=(
                ParamSpec("amp", default=0.5, bounds=(0.0, 5.0)),
                ParamSpec("scale", default=5.0, bounds=(0.1, 10.0), fixed=True),
            ),
        )
        local_reg: ModelRegistry[HODObject] = ModelRegistry("hod")
        # Pairing an HODObject with a different ModelSpec must fail loudly with ValueError
        local_reg.register("sot_hod_bad", hod, new_spec)
        with pytest.raises(ValueError, match="Registry spec mismatch"):
            evaluate_hod("sot_hod_bad", synthetic_grid, None, registry=local_reg)

        # Using hod.with_spec(new_spec) returns a fresh copy (original unmutated) and succeeds
        hod_updated = hod.with_spec(new_spec)
        assert hod_updated is not hod
        assert hod.spec.defaults()["scale"] == pytest.approx(2.0)
        assert hod_updated.spec == new_spec
        assert hod_updated.strict_conformity is hod.strict_conformity

        local_reg.register("sot_hod_good", hod_updated, new_spec)
        occ_good = evaluate_hod("sot_hod_good", synthetic_grid, None, registry=local_reg)
        occ_ref = hod.evaluate(synthetic_grid, {"amp": 0.5, "scale": 5.0})
        for a, b in zip(
            jax.tree_util.tree_leaves(occ_good),
            jax.tree_util.tree_leaves(occ_ref),
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

    def test_custom_local_registry_isolation(self, synthetic_grid: CosmologyGrid):
        global_before = list(HOD_REGISTRY.list_models())
        custom_true = _make_custom_hod(name="local_conf_true", strict_conformity=True)
        custom_false = _make_custom_hod(name="local_conf_false", strict_conformity=False)

        local_reg: ModelRegistry[HODObject] = ModelRegistry("hod")
        local_reg.register(custom_true.name, custom_true, custom_true.spec)
        local_reg.register(custom_false.name, custom_false, custom_false.spec)

        # Duplicate registration without overwrite=True raises ValueError
        with pytest.raises(ValueError, match="already registered"):
            local_reg.register(
                custom_true.name, custom_true, custom_true.spec, overwrite=False
            )
        # overwrite=True succeeds cleanly on the local registry
        local_reg.register(
            custom_true.name, custom_true, custom_true.spec, overwrite=True
        )

        assert local_reg.list_models() == ["local_conf_false", "local_conf_true"]

        occ_t = evaluate_hod("local_conf_true", synthetic_grid, registry=local_reg)
        occ_f = evaluate_hod("local_conf_false", synthetic_grid, registry=local_reg)
        assert occ_t.strict_conformity is True
        assert occ_f.strict_conformity is False
        assert occ_t.model_name == "local_conf_true"
        assert occ_f.model_name == "local_conf_false"

        jit_local = jax.jit(
            evaluate_hod,
            static_argnames=("name", "strict_conformity", "registry"),
        )
        occ_t_jit = jit_local("local_conf_true", synthetic_grid, None, registry=local_reg)
        for a, b in zip(
            jax.tree_util.tree_leaves(occ_t_jit), jax.tree_util.tree_leaves(occ_t)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

        # Global HOD_REGISTRY must remain completely untouched
        assert HOD_REGISTRY.list_models() == global_before
        assert "local_conf_true" not in HOD_REGISTRY
        assert "local_conf_false" not in HOD_REGISTRY
        with pytest.raises(KeyError, match="Unknown hod model"):
            evaluate_hod("local_conf_true", synthetic_grid)


# ===========================================================================
# 4. Shapes, float64 Dtypes, Pytrees, jit, vmap, eval_shape & Broadcasting
# ===========================================================================


class TestShapesPytreesJitVmapObservables:
    @pytest.mark.parametrize("name", ["DESI-ELG", "GHOD", "Zheng05"])
    @pytest.mark.parametrize("strict_conf", [True, False])
    @pytest.mark.parametrize("use_little_h", [False, True])
    def test_shapes_and_float64_dtypes_for_occupation_and_observables(
        self,
        name: str,
        strict_conf: bool,
        use_little_h: bool,
    ):
        grid = CosmologyGrid.from_arrays(
            **_make_synthetic_grid_kwargs(use_little_h=use_little_h)
        )
        structure = compute_halo_structure(grid)
        # S1/S2 warnings are tested explicitly in dedicated tests; silence here
        # while verifying shapes and dtypes across all (model, conformity, little_h) combos.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            occ = evaluate_hod(name, grid, strict_conformity=strict_conf)

        assert occ.strict_conformity is strict_conf
        assert occ.model_name == name

        expected_2d = (grid.NMh, grid.Nz)
        for field_name in (
            "ncen",
            "nsat",
            "nsat_cond",
            "ntot",
            "cen_sat_pairs",
            "sat_sat_pairs",
        ):
            arr = getattr(occ, field_name)
            assert arr.shape == expected_2d, f"{name}.{field_name}: {arr.shape}"
            assert arr.dtype == jnp.float64, f"{name}.{field_name}: {arr.dtype}"
            assert np.all(np.isfinite(arr)), f"{name}.{field_name} not finite"

        summary = galaxy_summary(grid, structure, occ)
        dndz = galaxy_dndz_per_deg2(grid, occ)
        nbar = galaxy_number_density(grid, occ)
        beff = effective_galaxy_bias(grid, structure, occ)
        fsat = satellite_fraction(grid, occ)
        mean_m = mean_halo_mass(grid, occ)

        expected_1d = (grid.Nz,)
        for label, arr in (
            ("summary.dndz_per_deg2", summary.dndz_per_deg2),
            ("summary.nbar_g", summary.nbar_g),
            ("summary.b_eff", summary.b_eff),
            ("summary.f_sat", summary.f_sat),
            ("summary.mean_Mh", summary.mean_Mh),
            ("dndz_per_deg2", dndz),
            ("nbar_g", nbar),
            ("b_eff", beff),
            ("f_sat", fsat),
            ("mean_Mh", mean_m),
        ):
            assert arr.shape == expected_1d, f"{label}: {arr.shape}"
            assert arr.dtype == jnp.float64, f"{label}: {arr.dtype}"
            assert np.all(np.isfinite(arr)), f"{label} not finite"

        npt.assert_allclose(summary.dndz_per_deg2, dndz, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(summary.nbar_g, nbar, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(summary.b_eff, beff, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(summary.f_sat, fsat, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(summary.mean_Mh, mean_m, rtol=1e-14, atol=1e-14)

        # Exact round-trip between angular dndz_per_deg2 and 3D nbar_g
        npt.assert_allclose(
            nbar_from_dndz_per_deg2(grid, dndz_per_deg2=dndz),
            nbar,
            rtol=1e-14,
            atol=1e-14,
        )
        npt.assert_allclose(
            dndz_per_deg2_from_nbar(grid, nbar),
            dndz,
            rtol=1e-14,
            atol=1e-14,
        )

    def test_angular_density_helpers_jit_and_vmap(
        self, synthetic_grid: CosmologyGrid, synthetic_dndz: jax.Array
    ):
        dV = comoving_volume_per_z_deg2(synthetic_grid)
        dV_jit = jax.jit(comoving_volume_per_z_deg2)(synthetic_grid)
        assert dV.shape == (synthetic_grid.Nz,) and dV.dtype == jnp.float64
        npt.assert_allclose(dV_jit, dV, rtol=1e-14, atol=1e-14)

        occ = evaluate_hod("DESI-ELG", synthetic_grid)
        dndz_e = galaxy_dndz_per_deg2(synthetic_grid, occ)
        dndz_j = jax.jit(galaxy_dndz_per_deg2)(synthetic_grid, occ)
        assert dndz_j.shape == (synthetic_grid.Nz,) and dndz_j.dtype == jnp.float64
        npt.assert_allclose(dndz_j, dndz_e, rtol=1e-14, atol=1e-14)

        # jit & vmap over batched dndz_per_deg2 and batched nbar
        dndz_batch = jnp.stack(
            [0.5 * synthetic_dndz, synthetic_dndz, 1.5 * synthetic_dndz], axis=0
        )
        nbar_vmap = jax.jit(
            jax.vmap(
                lambda d: nbar_from_dndz_per_deg2(synthetic_grid, dndz_per_deg2=d)
            )
        )(dndz_batch)
        dndz_rt = jax.jit(
            jax.vmap(lambda nb: dndz_per_deg2_from_nbar(synthetic_grid, nb))
        )(nbar_vmap)
        assert nbar_vmap.shape == (3, synthetic_grid.Nz)
        assert nbar_vmap.dtype == jnp.float64
        npt.assert_allclose(dndz_rt, dndz_batch, rtol=1e-14, atol=1e-14)

        # vmap over (dndz_per_deg2_normed, Ntot_deg2) batch
        p_normed = synthetic_dndz / float(jnp.sum(synthetic_dndz * synthetic_grid.w_z))
        ntot_batch = jnp.array([500.0, 1000.0, 2000.0], dtype=jnp.float64)
        nbar_norm_vmap = jax.jit(
            jax.vmap(
                lambda nt: nbar_from_dndz_per_deg2(
                    synthetic_grid, dndz_per_deg2_normed=p_normed, Ntot_deg2=nt
                )
            )
        )(ntot_batch)
        assert nbar_norm_vmap.shape == (3, synthetic_grid.Nz)
        for i in range(3):
            npt.assert_allclose(
                nbar_norm_vmap[i],
                (p_normed * ntot_batch[i]) / dV,
                rtol=1e-14,
            )

    def test_primitive_functions_shapes_broadcasting_and_float64_promotion(self):
        lm_f32 = jnp.array([11.0, 12.0, 13.0, 14.0], dtype=jnp.float32)
        z_f32 = jnp.array([0.2, 0.8, 1.5], dtype=jnp.float32)

        # evolving_log_mass_jax
        ev0 = evolving_log_mass_jax(
            jnp.float32(11.5), jnp.float32(0.4), jnp.float32(1.0)
        )
        assert ev0.shape == () and ev0.dtype == jnp.float64
        ev1 = evolving_log_mass_jax(11.5, 0.4, z_f32)
        assert ev1.shape == (3,) and ev1.dtype == jnp.float64

        # ncen_ghod, ncen_mhmq, nsat_elg
        g0 = ncen_ghod(jnp.float32(12.0), jnp.float32(12.0), jnp.float32(0.3), jnp.float32(0.1))
        assert g0.shape == () and g0.dtype == jnp.float64
        g1 = ncen_ghod(lm_f32, 12.0, 0.3, 0.1)
        assert g1.shape == (4,) and g1.dtype == jnp.float64

        m1 = ncen_mhmq(lm_f32, 5.0, 12.0, 0.3, 0.1)
        assert m1.shape == (4,) and m1.dtype == jnp.float64

        s1 = nsat_elg(lm_f32, 0.2, 11.5, 13.0, 0.8)
        assert s1.shape == (4,) and s1.dtype == jnp.float64

        # ncen_zheng05 / nsat_zheng05: z=None (1D) vs z=(1, Nz) (2D), ncen=None vs array
        zc_1d = ncen_zheng05(lm_f32, 11.5, 0.4)
        assert zc_1d.shape == (4,) and zc_1d.dtype == jnp.float64
        zc_2d = ncen_zheng05(lm_f32[:, None], 11.5, 0.4, z=z_f32[None, :], mup_Mmin=0.3)
        assert zc_2d.shape == (4, 3) and zc_2d.dtype == jnp.float64

        zs_base = nsat_zheng05(lm_f32[:, None], 11.5, 12.8, 1.0, z=z_f32[None, :], mup_M1=0.2)
        zs_cond = nsat_zheng05(
            lm_f32[:, None], 11.5, 12.8, 1.0, ncen=zc_2d, z=z_f32[None, :], mup_M1=0.2
        )
        assert zs_base.shape == (4, 3) and zs_base.dtype == jnp.float64
        assert zs_cond.shape == (4, 3) and zs_cond.dtype == jnp.float64
        npt.assert_allclose(zs_cond, zc_2d * zs_base, rtol=1e-14, atol=1e-14)

    def test_pytree_roundtrips_and_immutability(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        # 1) HODOccupation pytree round-trip for both conformity modes
        for name, conf in (("DESI-ELG", True), ("GHOD", False)):
            occ = evaluate_hod(name, synthetic_grid, strict_conformity=conf)
            leaves, treedef = jax.tree_util.tree_flatten(occ)
            assert len(leaves) == 3
            children, aux = occ.tree_flatten()
            assert len(children) == 3
            assert aux == (conf, name)

            restored = jax.tree_util.tree_unflatten(treedef, leaves)
            assert isinstance(restored, HODOccupation)
            assert restored.strict_conformity is conf
            assert restored.model_name == name
            for a, b in zip(leaves, jax.tree_util.tree_leaves(restored)):
                npt.assert_array_equal(a, b)

            scaled = jax.tree_util.tree_map(lambda x: 3.0 * x, occ)
            assert isinstance(scaled, HODOccupation)
            assert scaled.strict_conformity is conf
            assert scaled.model_name == name
            npt.assert_allclose(scaled.ncen, 3.0 * occ.ncen, rtol=1e-14)
            npt.assert_allclose(scaled.nsat, 3.0 * occ.nsat, rtol=1e-14)
            npt.assert_allclose(scaled.nsat_cond, 3.0 * occ.nsat_cond, rtol=1e-14)

        # 2) 5-field GalaxySummary pytree round-trip & frozen immutability
        occ = evaluate_hod("DESI-ELG", synthetic_grid)
        summary = galaxy_summary(synthetic_grid, synthetic_structure, occ)
        leaves, treedef = jax.tree_util.tree_flatten(summary)
        assert len(leaves) == 5
        children, aux = summary.tree_flatten()
        assert len(children) == 5
        assert aux is None

        restored_sum = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(restored_sum, GalaxySummary)
        for a, b in zip(leaves, jax.tree_util.tree_leaves(restored_sum)):
            npt.assert_array_equal(a, b)

        scaled_sum = jax.tree_util.tree_map(lambda x: 2.0 * x, summary)
        assert isinstance(scaled_sum, GalaxySummary)
        npt.assert_allclose(
            scaled_sum.dndz_per_deg2, 2.0 * summary.dndz_per_deg2, rtol=1e-14
        )
        npt.assert_allclose(scaled_sum.nbar_g, 2.0 * summary.nbar_g, rtol=1e-14)
        npt.assert_allclose(scaled_sum.mean_Mh, 2.0 * summary.mean_Mh, rtol=1e-14)

        for attr in ("dndz_per_deg2", "nbar_g", "b_eff", "f_sat", "mean_Mh"):
            with pytest.raises(FrozenInstanceError):
                setattr(summary, attr, jnp.zeros_like(summary.nbar_g))

    def test_jit_compile_once_and_static_aux_retrace(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        # 1) evaluate_hod + galaxy_summary compile-once for same static (name, strict_conformity)
        eval_traces = 0

        @jax.jit
        def run_elg(params: dict[str, Any]) -> tuple[HODOccupation, GalaxySummary]:
            nonlocal eval_traces
            eval_traces += 1
            occ = evaluate_hod("DESI-ELG", synthetic_grid, params)
            return occ, galaxy_summary(synthetic_grid, synthetic_structure, occ)

        p1 = {
            k: jnp.asarray(v, dtype=jnp.float64)
            for k, v in DESI_ELG_HOD_SPEC.defaults().items()
        }
        p2 = {**p1, "As": jnp.asarray(0.55, dtype=jnp.float64)}

        occ1, sum1 = run_elg(p1)
        assert eval_traces == 1
        occ2, sum2 = run_elg(p2)
        assert eval_traces == 1  # no recompilation on updated param values

        eager_occ2 = evaluate_hod("DESI-ELG", synthetic_grid, p2)
        eager_sum2 = galaxy_summary(synthetic_grid, synthetic_structure, eager_occ2)
        for a, b in zip(
            jax.tree_util.tree_leaves(occ2), jax.tree_util.tree_leaves(eager_occ2)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)
        for a, b in zip(
            jax.tree_util.tree_leaves(sum2), jax.tree_util.tree_leaves(eager_sum2)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

        # 2) Static aux_data change on HODOccupation triggers clean retrace in jitted consumer
        sum_traces = 0

        @jax.jit
        def pair_stat(occ: HODOccupation) -> jax.Array:
            nonlocal sum_traces
            sum_traces += 1
            return jnp.sum(occ.cen_sat_pairs + occ.sat_sat_pairs)

        _ = pair_stat(occ1)
        assert sum_traces == 1
        _ = pair_stat(occ2)  # same static aux (True, "DESI-ELG")
        assert sum_traces == 1
        occ_false = evaluate_hod("DESI-ELG", synthetic_grid, p1, strict_conformity=False)
        _ = pair_stat(occ_false)  # strict_conformity changed -> retrace
        assert sum_traces == 2
        occ_ghod = evaluate_hod("GHOD", synthetic_grid, strict_conformity=False)
        _ = pair_stat(occ_ghod)  # model_name changed -> retrace
        assert sum_traces == 3

        # 3) Custom HODObject under jax.jit matches eager & compiles once
        custom_hod = _make_custom_hod(name="jit_custom", strict_conformity=True)
        custom_traces = 0

        @jax.jit
        def run_custom(p: dict[str, Any]) -> GalaxySummary:
            nonlocal custom_traces
            custom_traces += 1
            return galaxy_summary(
                synthetic_grid, synthetic_structure, custom_hod.evaluate(synthetic_grid, p)
            )

        cp1 = {"amp": jnp.asarray(0.4, dtype=jnp.float64)}
        cp2 = {"amp": jnp.asarray(1.2, dtype=jnp.float64)}
        cs1 = run_custom(cp1)
        assert custom_traces == 1
        assert cs1.nbar_g.shape == (synthetic_grid.Nz,)
        assert cs1.nbar_g.dtype == jnp.float64
        cs2 = run_custom(cp2)
        assert custom_traces == 1
        cs2_eager = galaxy_summary(
            synthetic_grid, synthetic_structure, custom_hod.evaluate(synthetic_grid, cp2)
        )
        for a, b in zip(
            jax.tree_util.tree_leaves(cs2), jax.tree_util.tree_leaves(cs2_eager)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

    @pytest.mark.parametrize("name", ["DESI-ELG", "GHOD", "Zheng05"])
    def test_vmap_over_batched_parameter_dicts_and_vectors(
        self,
        name: str,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        spec = HOD_REGISTRY.get_spec(name)
        base = spec.defaults()
        n_batch = 4

        # Build a valid batch of parameter dicts varying one free parameter cleanly
        free_k = spec.free_params[0]
        lo, hi = spec.param_map[free_k].bounds  # type: ignore[misc]
        span = 0.05 * (hi - lo)
        varied = np.clip(
            base[free_k] + np.linspace(-span, span, n_batch), lo + 1e-3, hi - 1e-3
        )
        batch_dict = {
            k: jnp.full((n_batch,), v, dtype=jnp.float64) for k, v in base.items()
        }
        batch_dict[free_k] = jnp.asarray(varied, dtype=jnp.float64)

        # Element-by-element reference
        ref_occs = [
            evaluate_hod(
                name,
                synthetic_grid,
                {k: batch_dict[k][i] for k in base},
            )
            for i in range(n_batch)
        ]
        ref_sums = [
            galaxy_summary(synthetic_grid, synthetic_structure, occ)
            for occ in ref_occs
        ]
        ref_occ_stacked = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0), *ref_occs
        )
        ref_sum_stacked = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0), *ref_sums
        )

        # 1) vmap over batched named-parameter dict
        vmapped_occ, vmapped_sum = jax.jit(
            jax.vmap(
                lambda p: (
                    occ := evaluate_hod(name, synthetic_grid, p),
                    galaxy_summary(synthetic_grid, synthetic_structure, occ),
                )
            )
        )(batch_dict)

        assert isinstance(vmapped_occ, HODOccupation)
        assert isinstance(vmapped_sum, GalaxySummary)
        assert vmapped_occ.strict_conformity is HOD_REGISTRY.get(name).strict_conformity
        assert vmapped_occ.model_name == name

        for actual, expected in zip(
            jax.tree_util.tree_leaves(vmapped_occ),
            jax.tree_util.tree_leaves(ref_occ_stacked),
        ):
            assert actual.shape == (n_batch, synthetic_grid.NMh, synthetic_grid.Nz)
            assert actual.dtype == jnp.float64
            npt.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

        for actual, expected in zip(
            jax.tree_util.tree_leaves(vmapped_sum),
            jax.tree_util.tree_leaves(ref_sum_stacked),
        ):
            assert actual.shape == (n_batch, synthetic_grid.Nz)
            assert actual.dtype == jnp.float64
            npt.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

        # 2) vmap over packed (n_batch, n_free) vectors via spec.from_vector
        theta_batch = jnp.stack(
            [
                spec.to_vector({k: batch_dict[k][i] for k in base})
                for i in range(n_batch)
            ],
            axis=0,
        )
        vmap_vec_sum = jax.jit(
            jax.vmap(
                lambda theta: galaxy_summary(
                    synthetic_grid,
                    synthetic_structure,
                    evaluate_hod(name, synthetic_grid, spec.from_vector(theta)),
                )
            )
        )(theta_batch)
        for actual, expected in zip(
            jax.tree_util.tree_leaves(vmap_vec_sum),
            jax.tree_util.tree_leaves(ref_sum_stacked),
        ):
            assert actual.shape == (n_batch, synthetic_grid.Nz)
            assert actual.dtype == jnp.float64
            npt.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

    def test_vmap_over_custom_hod_and_batched_grid(self):
        custom_hod = _make_custom_hod(name="vmap_custom", strict_conformity=True)
        scales = (0.9, 1.0, 1.15)
        grids = []
        structs = []
        for s in scales:
            kw = _make_synthetic_grid_kwargs(use_little_h=False)
            kw["hmf_grid"] = kw["hmf_grid"] * s
            kw["pk_grid"] = kw["pk_grid"] * s
            g = CosmologyGrid.from_arrays(**kw)
            grids.append(g)
            structs.append(compute_halo_structure(g))

        batched_grid = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *grids)
        batched_struct = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0), *structs
        )
        batched_params = {
            "amp": jnp.array([0.3, 0.5, 0.8], dtype=jnp.float64),
        }

        vmapped = jax.jit(
            jax.vmap(
                lambda g, st, p: galaxy_summary(g, st, custom_hod.evaluate(g, p))
            )
        )(batched_grid, batched_struct, batched_params)

        refs = [
            galaxy_summary(
                grids[i],
                structs[i],
                custom_hod.evaluate(grids[i], {"amp": batched_params["amp"][i]}),
            )
            for i in range(len(scales))
        ]
        expected = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *refs)

        for actual, ref in zip(
            jax.tree_util.tree_leaves(vmapped), jax.tree_util.tree_leaves(expected)
        ):
            assert actual.shape == (len(scales), grids[0].Nz)
            assert actual.dtype == jnp.float64
            npt.assert_allclose(actual, ref, rtol=1e-14, atol=1e-14)

    def test_eval_shape_no_tracer_leaks_for_hod_and_observables(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
        synthetic_dndz: jax.Array,
    ):
        expected_2d = (synthetic_grid.NMh, synthetic_grid.Nz)
        expected_1d = (synthetic_grid.Nz,)

        # Built-in evaluate_hod + normalize_occupation_to_dndz + galaxy_summary
        for name in ("DESI-ELG", "GHOD", "Zheng05"):
            default_conf = HOD_REGISTRY.get(name).strict_conformity
            abs_occ = jax.eval_shape(
                lambda g, n=name: evaluate_hod(n, g),
                synthetic_grid,
            )
            assert isinstance(abs_occ, HODOccupation)
            assert abs_occ.strict_conformity is default_conf
            assert abs_occ.model_name == name
            for leaf in jax.tree_util.tree_leaves(abs_occ):
                assert isinstance(leaf, jax.ShapeDtypeStruct)
                assert leaf.shape == expected_2d
                assert leaf.dtype == jnp.float64

            abs_norm = jax.eval_shape(
                lambda g, d, n=name: normalize_occupation_to_dndz(
                    g, evaluate_hod(n, g), dndz_per_deg2=d
                ),
                synthetic_grid,
                synthetic_dndz,
            )
            assert isinstance(abs_norm, HODOccupation)
            assert abs_norm.strict_conformity is default_conf
            assert abs_norm.model_name == name
            for leaf in jax.tree_util.tree_leaves(abs_norm):
                assert isinstance(leaf, jax.ShapeDtypeStruct)
                assert leaf.shape == expected_2d
                assert leaf.dtype == jnp.float64

            abs_sum = jax.eval_shape(
                lambda g, st, n=name: galaxy_summary(g, st, evaluate_hod(n, g)),
                synthetic_grid,
                synthetic_structure,
            )
            assert isinstance(abs_sum, GalaxySummary)
            assert len(jax.tree_util.tree_leaves(abs_sum)) == 5
            for leaf in jax.tree_util.tree_leaves(abs_sum):
                assert isinstance(leaf, jax.ShapeDtypeStruct)
                assert leaf.shape == expected_1d
                assert leaf.dtype == jnp.float64

        # Custom HODObject with explicit strict_conformity override
        custom_hod = _make_custom_hod(name="abs_custom", strict_conformity=True)
        abs_custom = jax.eval_shape(
            lambda g, p: custom_hod.evaluate(g, p, strict_conformity=False),
            synthetic_grid,
            {"amp": jax.ShapeDtypeStruct((), jnp.float64)},
        )
        assert isinstance(abs_custom, HODOccupation)
        assert abs_custom.strict_conformity is False
        assert abs_custom.model_name == "abs_custom"
        for leaf in jax.tree_util.tree_leaves(abs_custom):
            assert isinstance(leaf, jax.ShapeDtypeStruct)
            assert leaf.shape == expected_2d
            assert leaf.dtype == jnp.float64

    def test_observables_shape_mismatch_error_paths(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
        synthetic_dndz: jax.Array,
    ):
        nm, nz = synthetic_grid.NMh, synthetic_grid.Nz
        valid_occ = evaluate_hod("DESI-ELG", synthetic_grid)

        # Mismatched occupation shapes (bad ncen, bad nsat, or bad nsat_cond)
        bad_occ_cases = [
            HODOccupation(
                ncen=jnp.ones((nm + 1, nz), dtype=jnp.float64),
                nsat=valid_occ.nsat,
                nsat_cond=valid_occ.nsat_cond,
                strict_conformity=True,
                model_name="bad_nm_ncen",
            ),
            HODOccupation(
                ncen=valid_occ.ncen,
                nsat=jnp.ones((nm, nz + 1), dtype=jnp.float64),
                nsat_cond=valid_occ.nsat_cond,
                strict_conformity=True,
                model_name="bad_nz_nsat",
            ),
            HODOccupation(
                ncen=valid_occ.ncen,
                nsat=valid_occ.nsat,
                nsat_cond=jnp.ones((nm + 1, nz), dtype=jnp.float64),
                strict_conformity=True,
                model_name="bad_nm_nsat_cond",
            ),
            HODOccupation(
                ncen=valid_occ.ncen,
                nsat=valid_occ.nsat,
                nsat_cond=jnp.ones((nm, nz + 1), dtype=jnp.float64),
                strict_conformity=False,
                model_name="bad_nz_nsat_cond",
            ),
            HODOccupation(
                ncen=jnp.ones((nm, nz + 2), dtype=jnp.float64),
                nsat=jnp.ones((nm, nz + 2), dtype=jnp.float64),
                nsat_cond=jnp.ones((nm, nz + 2), dtype=jnp.float64),
                strict_conformity=False,
                model_name="bad_both",
            ),
        ]
        for bad_occ in bad_occ_cases:
            with pytest.raises(ValueError, match="HODOccupation shapes"):
                galaxy_dndz_per_deg2(synthetic_grid, bad_occ)
            with pytest.raises(ValueError, match="HODOccupation shapes"):
                galaxy_number_density(synthetic_grid, bad_occ)
            with pytest.raises(ValueError, match="HODOccupation shapes"):
                effective_galaxy_bias(synthetic_grid, synthetic_structure, bad_occ)
            with pytest.raises(ValueError, match="HODOccupation shapes"):
                satellite_fraction(synthetic_grid, bad_occ)
            with pytest.raises(ValueError, match="HODOccupation shapes"):
                mean_halo_mass(synthetic_grid, bad_occ)
            with pytest.raises(ValueError, match="HODOccupation shapes"):
                galaxy_summary(synthetic_grid, synthetic_structure, bad_occ)
            with pytest.raises(ValueError, match="HODOccupation shapes"):
                normalize_occupation_to_dndz(
                    synthetic_grid, bad_occ, dndz_per_deg2=synthetic_dndz
                )

        # Mismatched HaloStructure.b_h shape (wrong NMh or wrong Nz)
        for bad_bh_shape in ((nm + 1, nz), (nm, nz + 1)):
            bad_struct = HaloStructure(
                r_delta=synthetic_structure.r_delta,
                c=synthetic_structure.c,
                r_s=synthetic_structure.r_s,
                nu=synthetic_structure.nu,
                b_h=jnp.ones(bad_bh_shape, dtype=jnp.float64),
            )
            with pytest.raises(ValueError, match=r"HaloStructure\.b_h shape"):
                effective_galaxy_bias(synthetic_grid, bad_struct, valid_occ)
            with pytest.raises(ValueError, match=r"HaloStructure\.b_h shape"):
                galaxy_summary(synthetic_grid, bad_struct, valid_occ)

    @pytest.mark.parametrize(
        "ncen_kind,nsat_kind",
        [
            ("1d_m", "1d_m"),
            ("1d_m", "2d_1_z"),
            ("2d_m_1", "2d_1_z"),
            ("2d_1_z", "2d_m_1"),
            ("2d_1_1", "2d_m_z"),
            ("2d_m_z", "2d_m_z"),
        ],
    )
    @pytest.mark.parametrize("strict_conf", [True, False])
    def test_custom_hod_broadcasting_all_allowed_shapes(
        self,
        synthetic_grid: CosmologyGrid,
        ncen_kind: str,
        nsat_kind: str,
        strict_conf: bool,
    ):
        nm, nz = synthetic_grid.NMh, synthetic_grid.Nz
        spec = _make_custom_spec(name=f"bcast_{ncen_kind}_{nsat_kind}")

        # Pre-allocate float32 arrays to test float64 promotion deterministically
        # across eager and jit without XLA vs eager float32 linspace rounding diffs.
        arr_1d_m = jnp.asarray(np.linspace(0.1, 0.9, nm, dtype=np.float32))
        arr_2d_m_1 = arr_1d_m[:, None]
        arr_2d_1_z = jnp.asarray(np.linspace(0.2, 0.8, nz, dtype=np.float32))[None, :]
        arr_2d_1_1 = jnp.full((1, 1), 0.5, dtype=jnp.float32)
        arr_2d_m_z = arr_2d_m_1 * arr_2d_1_z

        def _make_arr(kind: str, scale: Any) -> jax.Array:
            if kind == "1d_m":
                return scale * arr_1d_m
            if kind == "2d_m_1":
                return scale * arr_2d_m_1
            if kind == "2d_1_z":
                return scale * arr_2d_1_z
            if kind == "2d_1_1":
                return scale * arr_2d_1_1
            if kind == "2d_m_z":
                return scale * arr_2d_m_z
            raise AssertionError(f"Unexpected kind: {kind}")

        hod = HODObject(
            name=spec.name,
            ncen_fn=lambda g, p: _make_arr(ncen_kind, p["amp"]),
            nsat_fn=lambda g, p: _make_arr(nsat_kind, p["scale"]),
            spec=spec,
            strict_conformity=strict_conf,
        )

        occ_eager = hod.evaluate(synthetic_grid)
        occ_jit = jax.jit(lambda g: hod.evaluate(g))(synthetic_grid)

        expected_shape = (nm, nz)
        for arr in (
            occ_eager.ncen,
            occ_eager.nsat,
            occ_eager.nsat_cond,
            occ_eager.ntot,
            occ_eager.cen_sat_pairs,
            occ_eager.sat_sat_pairs,
        ):
            assert arr.shape == expected_shape
            assert arr.dtype == jnp.float64
            assert np.all(np.isfinite(arr))

        if strict_conf:
            npt.assert_allclose(
                occ_eager.nsat, occ_eager.ncen * occ_eager.nsat_cond, rtol=1e-14
            )
        else:
            npt.assert_array_equal(occ_eager.nsat, occ_eager.nsat_cond)

        for a, b in zip(
            jax.tree_util.tree_leaves(occ_jit), jax.tree_util.tree_leaves(occ_eager)
        ):
            assert a.shape == expected_shape
            assert a.dtype == jnp.float64
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

    def test_grad_through_galaxy_summary_params_and_grid_structure_leaves(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
        synthetic_dndz: jax.Array,
    ):
        # 1) Gradient through normalize_occupation_to_dndz + galaxy_summary
        #    w.r.t. HOD free parameters and target dndz_per_deg2
        free_params = {
            k: jnp.asarray(v, dtype=jnp.float64)
            for k, v in DESI_ELG_HOD_SPEC.defaults().items()
            if k not in DESI_ELG_HOD_SPEC.fixed_params
        }

        def loss_params(p: dict[str, Any], dndz: jax.Array) -> jax.Array:
            raw = evaluate_hod("DESI-ELG", synthetic_grid, p)
            occ = normalize_occupation_to_dndz(
                synthetic_grid, raw, dndz_per_deg2=dndz
            )
            s = galaxy_summary(synthetic_grid, synthetic_structure, occ)
            return jnp.sum(
                s.dndz_per_deg2 + s.nbar_g + s.b_eff + s.f_sat + jnp.log(s.mean_Mh)
            )

        g_params, g_dndz = jax.jit(jax.grad(loss_params, argnums=(0, 1)))(
            free_params, synthetic_dndz
        )
        assert set(g_params.keys()) == set(DESI_ELG_HOD_SPEC.free_params)
        for k, g in g_params.items():
            assert g.shape == () and g.dtype == jnp.float64, f"grad[{k}]"
            assert np.isfinite(float(g)), f"non-finite grad[{k}]"
        assert g_dndz.shape == (synthetic_grid.Nz,) and g_dndz.dtype == jnp.float64
        assert np.all(np.isfinite(g_dndz))

        # 2) Gradient through galaxy_summary w.r.t. CosmologyGrid.hmf_grid and HaloStructure.b_h
        occ = evaluate_hod("DESI-ELG", synthetic_grid)

        def loss_hmf(hmf: jax.Array) -> jax.Array:
            g = dc_replace(synthetic_grid, hmf_grid=hmf)
            s = galaxy_summary(g, synthetic_structure, occ)
            return jnp.sum(
                s.dndz_per_deg2 + s.nbar_g + s.b_eff + s.f_sat + jnp.log(s.mean_Mh)
            )

        def loss_bh(bh: jax.Array) -> jax.Array:
            st = dc_replace(synthetic_structure, b_h=bh)
            s = galaxy_summary(synthetic_grid, st, occ)
            return jnp.sum(s.b_eff)

        g_hmf = jax.jit(jax.grad(loss_hmf))(synthetic_grid.hmf_grid)
        g_bh = jax.jit(jax.grad(loss_bh))(synthetic_structure.b_h)
        expected_2d = (synthetic_grid.NMh, synthetic_grid.Nz)
        for label, arr in (("grad_hmf_grid", g_hmf), ("grad_b_h", g_bh)):
            assert arr.shape == expected_2d, f"{label}: {arr.shape}"
            assert arr.dtype == jnp.float64, f"{label}: {arr.dtype}"
            assert np.all(np.isfinite(arr)), f"{label} not finite"
            assert float(jnp.linalg.norm(arr)) > 0.0, f"{label} unexpectedly zero"


# ===========================================================================
# 5. normalize_occupation_to_dndz & rescale_hod_to_dndz Software Contracts
# ===========================================================================


class TestAngularDensityNormalizationAndRescaling:
    def test_normalize_occupation_contracts_exclusivity_errors_zeros_and_warnings(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
        synthetic_dndz: jax.Array,
    ):
        nz = synthetic_grid.Nz
        occ_elg = evaluate_hod("DESI-ELG", synthetic_grid)
        occ_ghod = evaluate_hod("GHOD", synthetic_grid)
        p_normed = synthetic_dndz / float(jnp.sum(synthetic_dndz * synthetic_grid.w_z))
        ntot_deg2 = float(jnp.sum(synthetic_dndz * synthetic_grid.w_z))

        # 1) Mutual exclusivity across resolve_dndz_per_deg2, normalize_occupation_to_dndz,
        #    nbar_from_dndz_per_deg2, and rescale_hod_to_dndz
        for bad_kw in (
            {"dndz_per_deg2": synthetic_dndz, "dndz_per_deg2_normed": p_normed},
            {"dndz_per_deg2": synthetic_dndz, "Ntot_deg2": ntot_deg2},
            {
                "dndz_per_deg2": synthetic_dndz,
                "dndz_per_deg2_normed": p_normed,
                "Ntot_deg2": ntot_deg2,
            },
        ):
            with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
                resolve_dndz_per_deg2(synthetic_grid, **bad_kw)
            with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
                normalize_occupation_to_dndz(synthetic_grid, occ_elg, **bad_kw)
            with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
                nbar_from_dndz_per_deg2(synthetic_grid, **bad_kw)
            with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
                rescale_hod_to_dndz(synthetic_grid, DESI_ELG_HOD, **bad_kw)

        # 2) Incomplete pairing: normed without Ntot_deg2, or Ntot_deg2 without normed
        with pytest.raises(ValueError, match="requires 'Ntot_deg2'"):
            resolve_dndz_per_deg2(synthetic_grid, dndz_per_deg2_normed=p_normed)
        with pytest.raises(ValueError, match="requires 'Ntot_deg2'"):
            normalize_occupation_to_dndz(
                synthetic_grid, occ_elg, dndz_per_deg2_normed=p_normed
            )
        with pytest.raises(ValueError, match="without 'dndz_per_deg2_normed'"):
            resolve_dndz_per_deg2(synthetic_grid, Ntot_deg2=ntot_deg2)
        with pytest.raises(ValueError, match="without 'dndz_per_deg2_normed'"):
            normalize_occupation_to_dndz(
                synthetic_grid, occ_ghod, Ntot_deg2=ntot_deg2
            )

        # 3) Missing density target raises ValueError (resolve_dndz_per_deg2 returns None)
        assert resolve_dndz_per_deg2(synthetic_grid) is None
        with pytest.raises(ValueError, match="Provide either 'dndz_per_deg2'"):
            normalize_occupation_to_dndz(synthetic_grid, occ_elg)
        with pytest.raises(ValueError, match="Provide either 'dndz_per_deg2'"):
            nbar_from_dndz_per_deg2(synthetic_grid)
        with pytest.raises(ValueError, match="Provide either 'dndz_per_deg2'"):
            rescale_hod_to_dndz(synthetic_grid, DESI_ELG_HOD)

        # 4) Equivalence of dndz_per_deg2 vs (dndz_per_deg2_normed, Ntot_deg2), scalar support,
        #    and conformity-preserving invariants (f_sat, b_eff, mean_Mh, nsat_cond)
        for raw_occ in (occ_elg, occ_ghod):
            sum_before = galaxy_summary(synthetic_grid, synthetic_structure, raw_occ)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                norm_unnorm = normalize_occupation_to_dndz(
                    synthetic_grid, raw_occ, dndz_per_deg2=synthetic_dndz
                )
                norm_paired = normalize_occupation_to_dndz(
                    synthetic_grid,
                    raw_occ,
                    dndz_per_deg2_normed=p_normed,
                    Ntot_deg2=ntot_deg2,
                )
                norm_scalar = normalize_occupation_to_dndz(
                    synthetic_grid, raw_occ, dndz_per_deg2=250.0
                )

            assert norm_unnorm.strict_conformity is raw_occ.strict_conformity
            assert norm_unnorm.model_name == raw_occ.model_name
            for a, b in zip(
                jax.tree_util.tree_leaves(norm_unnorm),
                jax.tree_util.tree_leaves(norm_paired),
            ):
                npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

            if raw_occ.strict_conformity:
                # Strict conformity leaves conditional nsat_cond unchanged
                npt.assert_array_equal(norm_unnorm.nsat_cond, raw_occ.nsat_cond)
            else:
                # No conformity scales nsat == nsat_cond
                npt.assert_array_equal(norm_unnorm.nsat, norm_unnorm.nsat_cond)

            sum_after = galaxy_summary(synthetic_grid, synthetic_structure, norm_unnorm)
            npt.assert_allclose(sum_after.dndz_per_deg2, synthetic_dndz, rtol=1e-13)
            npt.assert_allclose(sum_after.f_sat, sum_before.f_sat, rtol=1e-13)
            npt.assert_allclose(sum_after.b_eff, sum_before.b_eff, rtol=1e-13)
            npt.assert_allclose(sum_after.mean_Mh, sum_before.mean_Mh, rtol=1e-13)
            npt.assert_allclose(
                galaxy_dndz_per_deg2(synthetic_grid, norm_scalar),
                np.full(nz, 250.0, dtype=np.float64),
                rtol=1e-13,
            )

        # 5) Shape errors on dndz_per_deg2, dndz_per_deg2_normed, Ntot_deg2, nbar
        for bad_shape in ((nz + 1,), (1, nz), (2, 2)):
            bad_arr = jnp.full(bad_shape, 100.0, dtype=jnp.float64)
            with pytest.raises(ValueError, match="dndz_per_deg2 must be scalar"):
                resolve_dndz_per_deg2(synthetic_grid, dndz_per_deg2=bad_arr)
            with pytest.raises(ValueError, match="dndz_per_deg2 must be scalar"):
                normalize_occupation_to_dndz(
                    synthetic_grid, occ_elg, dndz_per_deg2=bad_arr
                )
            with pytest.raises(ValueError, match="dndz_per_deg2_normed must be scalar"):
                resolve_dndz_per_deg2(
                    synthetic_grid, dndz_per_deg2_normed=bad_arr, Ntot_deg2=100.0
                )
            with pytest.raises(ValueError, match="nbar must be scalar"):
                dndz_per_deg2_from_nbar(synthetic_grid, bad_arr)

        for bad_ntot_shape in ((1,), (nz,), (1, 1)):
            with pytest.raises(ValueError, match="Ntot_deg2 must be a scalar"):
                normalize_occupation_to_dndz(
                    synthetic_grid,
                    occ_elg,
                    dndz_per_deg2_normed=p_normed,
                    Ntot_deg2=jnp.full(bad_ntot_shape, 100.0, dtype=jnp.float64),
                )

        # 6) Negative, non-positive Ntot_deg2, and non-finite concrete values raise ValueError
        with pytest.raises(ValueError, match="non-negative"):
            normalize_occupation_to_dndz(
                synthetic_grid, occ_elg, dndz_per_deg2=jnp.array([100.0, -1.0, 50.0])
            )
        with pytest.raises(ValueError, match="non-negative"):
            normalize_occupation_to_dndz(
                synthetic_grid,
                occ_elg,
                dndz_per_deg2_normed=jnp.array([0.5, -0.1, 0.5]),
                Ntot_deg2=100.0,
            )
        for bad_ntot in (0.0, -50.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="Ntot_deg2 must be finite and strictly positive"):
                normalize_occupation_to_dndz(
                    synthetic_grid,
                    occ_elg,
                    dndz_per_deg2_normed=p_normed,
                    Ntot_deg2=bad_ntot,
                )
        for bad_nf in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="dndz_per_deg2 must be finite"):
                normalize_occupation_to_dndz(
                    synthetic_grid, occ_elg, dndz_per_deg2=jnp.array([100.0, bad_nf, 50.0])
                )
            with pytest.raises(ValueError, match="dndz_per_deg2_normed must be finite"):
                normalize_occupation_to_dndz(
                    synthetic_grid,
                    occ_elg,
                    dndz_per_deg2_normed=jnp.array([0.5, bad_nf, 0.5]),
                    Ntot_deg2=100.0,
                )

        # 7) Concrete zero unnormalized occupation (Ac == 0) with target > 0 raises ValueError
        occ_zero_elg = evaluate_hod(
            "DESI-ELG", synthetic_grid, {**DESI_ELG_HOD_SPEC.defaults(), "Ac": 0.0}
        )
        with pytest.raises(ValueError, match="must be finite and >= 0"):
            normalize_occupation_to_dndz(
                synthetic_grid, occ_zero_elg, dndz_per_deg2=synthetic_dndz
            )
        occ_zero_ghod = evaluate_hod(
            "GHOD", synthetic_grid, {**GHOD_HOD_SPEC.defaults(), "Ac": 0.0, "As": 0.0}
        )
        with pytest.raises(ValueError, match="must be finite and >= 0"):
            normalize_occupation_to_dndz(
                synthetic_grid, occ_zero_ghod, dndz_per_deg2=synthetic_dndz
            )

        # 8) Zero entries in dndz_per_deg2 (e.g., outside galaxy survey support) succeed cleanly
        dndz_with_zero = jnp.array([float(synthetic_dndz[0]), float(synthetic_dndz[1]), 0.0])
        for raw_occ in (occ_elg, occ_ghod):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                occ_z = normalize_occupation_to_dndz(
                    synthetic_grid, raw_occ, dndz_per_deg2=dndz_with_zero
                )
            assert np.all(np.isfinite(occ_z.ncen))
            assert np.all(np.isfinite(occ_z.nsat))
            npt.assert_array_equal(occ_z.ncen[:, 2], 0.0)
            npt.assert_array_equal(occ_z.nsat[:, 2], 0.0)
            dndz_out = galaxy_dndz_per_deg2(synthetic_grid, occ_z)
            npt.assert_allclose(dndz_out[:2], dndz_with_zero[:2], rtol=1e-13)
            assert float(dndz_out[2]) == 0.0

            # All-zero target also succeeds cleanly with zero occupation
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                occ_all_zero = normalize_occupation_to_dndz(
                    synthetic_grid, raw_occ, dndz_per_deg2=0.0
                )
            npt.assert_array_equal(occ_all_zero.ncen, 0.0)
            npt.assert_array_equal(occ_all_zero.nsat, 0.0)

        # 9) Warnings: unnormalized p(z) (integral > 1.1) and max(<N_cen>) > 1.0
        with pytest.warns(UserWarning, match=r"integrates to.*> 1\.0"):
            normalize_occupation_to_dndz(
                synthetic_grid,
                occ_elg,
                dndz_per_deg2_normed=jnp.full((nz,), 5.0, dtype=jnp.float64),
                Ntot_deg2=100.0,
            )
        huge_dndz = dndz_per_deg2_from_nbar(synthetic_grid, 0.5)
        for raw_occ in (occ_elg, occ_ghod):
            with pytest.warns(UserWarning, match=r"max\(<N_cen>\).*>\s*1\.0"):
                occ_huge = normalize_occupation_to_dndz(
                    synthetic_grid, raw_occ, dndz_per_deg2=huge_dndz
                )
            assert float(jnp.max(occ_huge.ncen)) > 1.0

    def test_normalize_occupation_jit_vmap_and_traced_nan(
        self, synthetic_grid: CosmologyGrid, synthetic_dndz: jax.Array
    ):
        nz = synthetic_grid.Nz
        occ_elg = evaluate_hod("DESI-ELG", synthetic_grid)
        p_normed = synthetic_dndz / float(jnp.sum(synthetic_dndz * synthetic_grid.w_z))
        ntot_val = jnp.asarray(
            float(jnp.sum(synthetic_dndz * synthetic_grid.w_z)), dtype=jnp.float64
        )

        # 1) Compile-once jit for dndz_per_deg2 and (dndz_per_deg2_normed, Ntot_deg2)
        unnorm_traces = 0

        @jax.jit
        def jit_norm_unnorm(occ: HODOccupation, dndz: jax.Array) -> HODOccupation:
            nonlocal unnorm_traces
            unnorm_traces += 1
            return normalize_occupation_to_dndz(
                synthetic_grid, occ, dndz_per_deg2=dndz
            )

        out1 = jit_norm_unnorm(occ_elg, synthetic_dndz)
        assert unnorm_traces == 1
        out2 = jit_norm_unnorm(occ_elg, 1.2 * synthetic_dndz)
        assert unnorm_traces == 1
        eager2 = normalize_occupation_to_dndz(
            synthetic_grid, occ_elg, dndz_per_deg2=1.2 * synthetic_dndz
        )
        for a, b in zip(
            jax.tree_util.tree_leaves(out2), jax.tree_util.tree_leaves(eager2)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

        norm_traces = 0

        @jax.jit
        def jit_norm_paired(
            occ: HODOccupation, pn: jax.Array, nt: jax.Array
        ) -> HODOccupation:
            nonlocal norm_traces
            norm_traces += 1
            return normalize_occupation_to_dndz(
                synthetic_grid, occ, dndz_per_deg2_normed=pn, Ntot_deg2=nt
            )

        out_p1 = jit_norm_paired(occ_elg, p_normed, ntot_val)
        assert norm_traces == 1
        out_p2 = jit_norm_paired(occ_elg, p_normed, 1.2 * ntot_val)
        assert norm_traces == 1
        for a, b in zip(
            jax.tree_util.tree_leaves(out_p1), jax.tree_util.tree_leaves(out1)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)
        for a, b in zip(
            jax.tree_util.tree_leaves(out_p2), jax.tree_util.tree_leaves(out2)
        ):
            npt.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

        # 2) vmap over batched Ntot_deg2 and batched dndz_per_deg2
        n_batch = 4
        ntot_batch = jnp.linspace(0.6 * ntot_val, 1.2 * ntot_val, n_batch, dtype=jnp.float64)
        vmap_norm = jax.jit(
            jax.vmap(
                lambda nt: normalize_occupation_to_dndz(
                    synthetic_grid,
                    occ_elg,
                    dndz_per_deg2_normed=p_normed,
                    Ntot_deg2=nt,
                )
            )
        )(ntot_batch)
        assert vmap_norm.ncen.shape == (n_batch, synthetic_grid.NMh, nz)
        assert vmap_norm.ncen.dtype == jnp.float64
        for i in range(n_batch):
            ref_i = normalize_occupation_to_dndz(
                synthetic_grid,
                occ_elg,
                dndz_per_deg2_normed=p_normed,
                Ntot_deg2=ntot_batch[i],
            )
            npt.assert_allclose(vmap_norm.ncen[i], ref_i.ncen, rtol=1e-14, atol=1e-14)
            npt.assert_allclose(vmap_norm.nsat[i], ref_i.nsat, rtol=1e-14, atol=1e-14)

        # 3) Traced invalid inputs under jax.jit return NaN (loud failure)
        occ_neg_dndz = jit_norm_unnorm(
            occ_elg, jnp.array([-10.0, -5.0, -1.0], dtype=jnp.float64)
        )
        assert np.all(np.isnan(occ_neg_dndz.ncen))
        assert np.all(np.isnan(occ_neg_dndz.nsat))

        occ_bad_ntot = jit_norm_paired(
            occ_elg, p_normed, jnp.asarray(0.0, dtype=jnp.float64)
        )
        assert np.all(np.isnan(occ_bad_ntot.ncen))

        occ_bad_p = jit_norm_paired(
            occ_elg, jnp.array([-0.1, -0.2, -0.3], dtype=jnp.float64), ntot_val
        )
        assert np.all(np.isnan(occ_bad_p.ncen))

        occ_zero_init = HODOccupation(
            ncen=jnp.zeros_like(occ_elg.ncen),
            nsat=jnp.zeros_like(occ_elg.nsat),
            nsat_cond=occ_elg.nsat_cond,
            strict_conformity=True,
            model_name="DESI-ELG",
        )
        occ_bad_init = jit_norm_unnorm(occ_zero_init, synthetic_dndz)
        assert np.all(np.isnan(occ_bad_init.ncen))

    @pytest.mark.parametrize(
        "hod,strict_override",
        [
            (DESI_ELG_HOD, None),
            (DESI_ELG_HOD, False),
            (GHOD_HOD, None),
            (GHOD_HOD, True),
        ],
    )
    def test_rescale_conformity_modes_invariants_and_immutability(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
        synthetic_dndz: jax.Array,
        hod: HODObject,
        strict_override: bool | None,
    ):
        use_conf = hod.strict_conformity if strict_override is None else strict_override
        defaults = hod.spec.defaults()
        free_params = {k: defaults[k] for k in hod.spec.free_params}
        snapshot = dict(free_params)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rescaled, factor = rescale_hod_to_dndz(
                synthetic_grid,
                hod,
                free_params,
                dndz_per_deg2=synthetic_dndz,
                z_index=1,
                strict_conformity=strict_override,
            )

        # Caller dict never mutated
        assert free_params == snapshot
        assert "log10M1" not in free_params
        assert "log10M1" in rescaled
        assert "Ac" in rescaled
        assert factor.shape == () and factor.dtype == jnp.float64
        assert np.isfinite(float(factor)) and float(factor) > 0.0

        # Ac always rescaled from default/initial Ac; As rescaled ONLY when strict_conformity=False
        npt.assert_allclose(
            float(rescaled["Ac"]),
            defaults["Ac"] * float(factor),
            rtol=1e-14,
        )
        if use_conf:
            npt.assert_allclose(float(rescaled["As"]), defaults["As"], rtol=1e-14)
        else:
            npt.assert_allclose(
                float(rescaled["As"]),
                defaults["As"] * float(factor),
                rtol=1e-14,
            )

        # Evaluating pure-theory HOD with rescaled params hits target dndz[1]
        # while preserving f_sat, b_eff, mean_Mh
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            occ_before = hod.evaluate(
                synthetic_grid, free_params, strict_conformity=strict_override
            )
            occ_after = hod.evaluate(
                synthetic_grid, rescaled, strict_conformity=strict_override
            )
        sum_before = galaxy_summary(synthetic_grid, synthetic_structure, occ_before)
        sum_after = galaxy_summary(synthetic_grid, synthetic_structure, occ_after)

        npt.assert_allclose(
            float(sum_after.dndz_per_deg2[1]), float(synthetic_dndz[1]), rtol=1e-13
        )
        npt.assert_allclose(sum_after.f_sat, sum_before.f_sat, rtol=1e-13)
        npt.assert_allclose(sum_after.b_eff, sum_before.b_eff, rtol=1e-13)
        npt.assert_allclose(sum_after.mean_Mh, sum_before.mean_Mh, rtol=1e-13)

        # params=None and (dndz_per_deg2_normed, Ntot_deg2) match identically
        p_normed = synthetic_dndz / float(jnp.sum(synthetic_dndz * synthetic_grid.w_z))
        ntot = float(jnp.sum(synthetic_dndz * synthetic_grid.w_z))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rescaled_none, factor_none = rescale_hod_to_dndz(
                synthetic_grid,
                hod,
                None,
                dndz_per_deg2=synthetic_dndz,
                z_index=1,
                strict_conformity=strict_override,
            )
            rescaled_norm, factor_norm = rescale_hod_to_dndz(
                synthetic_grid,
                hod,
                None,
                dndz_per_deg2_normed=p_normed,
                Ntot_deg2=ntot,
                z_index=1,
                strict_conformity=strict_override,
            )
        npt.assert_allclose(factor_none, factor, rtol=1e-14)
        npt.assert_allclose(factor_norm, factor, rtol=1e-14)
        npt.assert_allclose(rescaled_none["Ac"], rescaled["Ac"], rtol=1e-14)
        npt.assert_allclose(rescaled_norm["As"], rescaled["As"], rtol=1e-14)

    def test_rescale_error_paths_and_zero_target(
        self, synthetic_grid: CosmologyGrid, synthetic_dndz: jax.Array
    ):
        nz = synthetic_grid.Nz

        # Out-of-bounds z_index raises IndexError (valid negative index -1 works)
        for bad_idx in (nz, nz + 5, -nz - 1):
            with pytest.raises(IndexError, match="z_index"):
                rescale_hod_to_dndz(
                    synthetic_grid,
                    DESI_ELG_HOD,
                    None,
                    dndz_per_deg2=synthetic_dndz,
                    z_index=bad_idx,
                )

        rescaled_neg, factor_neg = rescale_hod_to_dndz(
            synthetic_grid,
            DESI_ELG_HOD,
            None,
            dndz_per_deg2=synthetic_dndz,
            z_index=-1,
        )
        occ_neg = DESI_ELG_HOD.evaluate(synthetic_grid, rescaled_neg)
        npt.assert_allclose(
            float(galaxy_dndz_per_deg2(synthetic_grid, occ_neg)[-1]),
            float(synthetic_dndz[-1]),
            rtol=1e-13,
        )
        assert factor_neg.dtype == jnp.float64

        # Zero target at z_index succeeds with factor == 0.0
        dndz_zero = jnp.array([float(synthetic_dndz[0]), 0.0, float(synthetic_dndz[2])])
        rescaled_z0, fac_z0 = rescale_hod_to_dndz(
            synthetic_grid, DESI_ELG_HOD, None, dndz_per_deg2=dndz_zero, z_index=1
        )
        assert float(fac_z0) == 0.0
        assert float(rescaled_z0["Ac"]) == 0.0

        # Negative / non-finite target_dndz raises ValueError
        for bad_target in (-10.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="dndz_per_deg2"):
                rescale_hod_to_dndz(
                    synthetic_grid, DESI_ELG_HOD, None, dndz_per_deg2=bad_target
                )

        # Unnormalized dndz_init == 0 with target > 0 raises ValueError
        zero_elg = {**DESI_ELG_HOD_SPEC.defaults(), "Ac": 0.0, "As": 0.0}
        with pytest.raises(ValueError, match="must be finite and >= 0"):
            rescale_hod_to_dndz(
                synthetic_grid, DESI_ELG_HOD, zero_elg, dndz_per_deg2=synthetic_dndz
            )

        # Missing 'Ac' raises KeyError (e.g., Zheng05 has no Ac)
        with pytest.raises(KeyError, match="'Ac'"):
            rescale_hod_to_dndz(
                synthetic_grid, ZHENG05_HOD, None, dndz_per_deg2=synthetic_dndz
            )

        # Custom HOD with 'Ac' but no 'As': succeeds under strict_conformity=True,
        # raises KeyError for 'As' under strict_conformity=False
        ac_only_spec = ModelSpec(
            name="ac_only_hod",
            description="Custom HOD with Ac but no As.",
            params=(ParamSpec("Ac", default=0.5, bounds=(0.0, 2.0)),),
        )
        ac_only_hod = HODObject(
            name="ac_only_hod",
            ncen_fn=lambda g, p: p["Ac"] * jax.nn.sigmoid(g.log10Mh - 12.0),
            nsat_fn=lambda g, p: 0.2 * jax.nn.sigmoid(g.log10Mh - 12.5),
            spec=ac_only_spec,
            strict_conformity=True,
        )
        rescaled_ac, fac_ac = rescale_hod_to_dndz(
            synthetic_grid,
            ac_only_hod,
            None,
            dndz_per_deg2=synthetic_dndz,
            strict_conformity=True,
        )
        assert fac_ac.dtype == jnp.float64 and float(rescaled_ac["Ac"]) > 0.0

        with pytest.warns(UserWarning, match="Overriding strict_conformity"):
            with pytest.raises(KeyError, match="'As'"):
                rescale_hod_to_dndz(
                    synthetic_grid,
                    ac_only_hod,
                    None,
                    dndz_per_deg2=synthetic_dndz,
                    strict_conformity=False,
                )

    @pytest.mark.parametrize("hod", [DESI_ELG_HOD, GHOD_HOD])
    def test_rescale_jit_vmap_grad_and_traced_nan(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_dndz: jax.Array,
        hod: HODObject,
    ):
        jit_rescale = jax.jit(
            rescale_hod_to_dndz,
            static_argnames=("hod", "z_index", "strict_conformity", "allow_negative_alpha"),
        )
        params = {
            k: jnp.asarray(v, dtype=jnp.float64) for k, v in hod.spec.defaults().items()
        }

        eager_p, eager_f = rescale_hod_to_dndz(
            synthetic_grid, hod, params, dndz_per_deg2=synthetic_dndz, z_index=0
        )
        jit_p, jit_f = jit_rescale(
            synthetic_grid, hod, params, dndz_per_deg2=synthetic_dndz, z_index=0
        )
        assert jit_f.dtype == jnp.float64
        npt.assert_allclose(jit_f, eager_f, rtol=1e-14, atol=1e-14)
        for k in hod.spec.required_params:
            npt.assert_allclose(jit_p[k], eager_p[k], rtol=1e-14, atol=1e-14)

        # vmap over batched target dndz_per_deg2
        dndz_batch = jnp.stack([0.5 * synthetic_dndz, synthetic_dndz, 2.0 * synthetic_dndz])
        _, fac_batch = jax.jit(
            jax.vmap(
                lambda d: rescale_hod_to_dndz(
                    synthetic_grid, hod, params, dndz_per_deg2=d, z_index=0
                )
            )
        )(dndz_batch)
        assert fac_batch.shape == (3,) and fac_batch.dtype == jnp.float64
        npt.assert_allclose(fac_batch, jnp.array([0.5, 1.0, 2.0]) * eager_f, rtol=1e-14)

        # Differentiate factor w.r.t. dndz_per_deg2 and HOD params
        grad_dndz = jax.jit(
            jax.grad(
                lambda d: rescale_hod_to_dndz(
                    synthetic_grid, hod, params, dndz_per_deg2=d, z_index=0
                )[1]
            )
        )(synthetic_dndz)
        assert grad_dndz.shape == (synthetic_grid.Nz,) and grad_dndz.dtype == jnp.float64
        npt.assert_allclose(
            float(grad_dndz[0]), float(eager_f / synthetic_dndz[0]), rtol=1e-13
        )
        npt.assert_allclose(grad_dndz[1:], 0.0, atol=1e-14)

        grad_params = jax.jit(
            jax.grad(
                lambda p: rescale_hod_to_dndz(
                    synthetic_grid, hod, p, dndz_per_deg2=synthetic_dndz, z_index=0
                )[0]["Ac"]
            )
        )(params)
        for k, g in grad_params.items():
            assert g.dtype == jnp.float64
            assert np.isfinite(float(g)), f"non-finite grad for {hod.name}.{k}"

        # Traced invalid inputs under jax.jit return NaN (negative dndz, Ac=As=0 with target > 0)
        _, fac_neg_traced = jit_rescale(
            synthetic_grid, hod, params, dndz_per_deg2=-synthetic_dndz, z_index=0
        )
        assert np.isnan(float(fac_neg_traced))

        zero_params = {
            **params,
            "Ac": jnp.asarray(0.0, dtype=jnp.float64),
            "As": jnp.asarray(0.0, dtype=jnp.float64),
        }
        _, fac_zero_init = jit_rescale(
            synthetic_grid, hod, zero_params, dndz_per_deg2=synthetic_dndz, z_index=0
        )
        assert np.isnan(float(fac_zero_init))
