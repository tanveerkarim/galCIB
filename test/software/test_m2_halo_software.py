"""Software-level unit tests for Milestone 2 (`galCIB.halo`).

Covers API contracts, public exports, relative-import and stable-JAX hygiene,
``HaloStructure`` pytree semantics and immutability, input validation and error
handling, ``HALO_PROFILE_REGISTRY`` / ``ModelSpec`` / YAML-JSON serialization
and extensibility, ``jax.jit`` / ``jax.vmap`` execution, and array broadcasting
/ ``float64`` dtype contracts.
"""

import ast
from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

import galCIB
import galCIB.halo as halo_mod
import galCIB.halo.structure as structure_mod
from galCIB.cosmology import CosmologyGrid
from galCIB.halo import (
    EXP_PROFILE_SPEC,
    HALO_PROFILE_REGISTRY,
    MIXED_PROFILE_SPEC,
    NFW_PROFILE_SPEC,
    HaloStructure,
    ProfileFn,
    compute_halo_structure,
    diemer_kravtsov_concentration,
    evaluate_profile,
    exp_profile,
    lagrangian_radius,
    mixed_profile,
    nfw_profile,
    peak_height_nu,
    r_delta,
    sigma_R,
    tinker10_bias,
    tophat_window,
    u_exp,
    u_mixed,
    u_nfw,
)
from galCIB.numerics import enable_x64
from galCIB.params import ModelRegistry, ModelSpec, ParamSpec, load_config, save_config


# ---------------------------------------------------------------------------
# Shared synthetic fixtures (tiny grids -> fast CPU execution)
# ---------------------------------------------------------------------------


def _make_synthetic_grid_kwargs(
    nz: int = 3,
    nk: int = 6,
    nm: int = 4,
    *,
    use_little_h: bool = False,
) -> dict:
    """Return minimal, physically sensible synthetic CosmologyGrid inputs."""
    z = np.linspace(0.2, 1.4, nz, dtype=np.float64)
    # Span small and large k so u_nfw exercises both c*q <= 0.5 and c*q > 0.5
    k = np.geomspace(1e-2, 10.0, nk, dtype=np.float64)
    mh = np.geomspace(1e11, 1e14, nm, dtype=np.float64)
    chi = 800.0 + 1800.0 * z
    hz = 67.66 * np.sqrt(0.30966 * (1.0 + z) ** 3 + 0.69034)
    # Smooth decreasing P(k, z) ~ (k / 0.05)^-1.5 / (1 + z)^2
    pk_k = 5e3 * (k / 0.05) ** (-1.5)
    pk_grid = pk_k[:, None] / ((1.0 + z[None, :]) ** 2)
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
        "hmf_grid": np.full((nm, nz), 1e-4, dtype=np.float64),
        "use_little_h": use_little_h,
    }


@pytest.fixture
def synthetic_grid() -> CosmologyGrid:
    """Tiny synthetic CosmologyGrid with use_little_h=False."""
    enable_x64()
    return CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs(use_little_h=False))


@pytest.fixture
def synthetic_grid_h() -> CosmologyGrid:
    """Tiny synthetic CosmologyGrid with use_little_h=True."""
    enable_x64()
    return CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs(use_little_h=True))


@pytest.fixture
def synthetic_structure(synthetic_grid: CosmologyGrid) -> HaloStructure:
    """Precomputed HaloStructure on the tiny synthetic grid."""
    return compute_halo_structure(synthetic_grid)


# ===========================================================================
# 1. Public API, Exports & Import Hygiene
# ===========================================================================


class TestExportsAndHygiene:
    def test_halo_submodule_public_exports(self):
        expected = {
            "HaloStructure",
            "compute_halo_structure",
            "tophat_window",
            "dln_tophat_window_dlnx",
            "lagrangian_radius",
            "r_delta",
            "sigma_R",
            "sigma_R_and_dln_sigma_dlnM",
            "peak_height_nu",
            "diemer_kravtsov_concentration",
            "tinker08_multiplicity",
            "tinker08_hmf",
            "tinker10_bias",
            "u_nfw",
            "u_exp",
            "u_mixed",
            "nfw_profile",
            "exp_profile",
            "mixed_profile",
            "NFW_PROFILE_SPEC",
            "EXP_PROFILE_SPEC",
            "MIXED_PROFILE_SPEC",
            "ProfileFn",
            "HALO_PROFILE_REGISTRY",
            "evaluate_profile",
        }
        assert set(halo_mod.__all__) == expected
        for symbol in expected:
            assert hasattr(halo_mod, symbol)
        assert halo_mod.ProfileFn is ProfileFn

    def test_top_level_galcib_halo_exports(self):
        top_level_halo_symbols = (
            "HaloStructure",
            "compute_halo_structure",
            "HALO_PROFILE_REGISTRY",
            "evaluate_profile",
        )
        for symbol in top_level_halo_symbols:
            assert symbol in galCIB.__all__
            assert hasattr(galCIB, symbol)
            assert getattr(galCIB, symbol) is getattr(halo_mod, symbol)

    def test_no_absolute_self_imports_in_halo_package(self):
        halo_dir = Path(halo_mod.__file__).resolve().parent
        py_files = sorted(halo_dir.glob("*.py"))
        assert len(py_files) >= 3

        violations: list[str] = []
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "galCIB" or alias.name.startswith("galCIB."):
                            violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module and (
                        node.module == "galCIB" or node.module.startswith("galCIB.")
                    ):
                        violations.append(
                            f"{py_file.name}:{node.lineno}: from {node.module} import ..."
                        )
        assert violations == [], f"Absolute self-imports found: {violations}"

    def test_no_unstable_jax_imports_in_halo_package(self):
        halo_dir = Path(halo_mod.__file__).resolve().parent
        forbidden_prefixes = ("jax._src", "jax.experimental", "jax.extend")

        violations: list[str] = []
        for py_file in sorted(halo_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(
                            alias.name == p or alias.name.startswith(p + ".")
                            for p in forbidden_prefixes
                        ):
                            violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if any(mod == p or mod.startswith(p + ".") for p in forbidden_prefixes):
                        violations.append(f"{py_file.name}:{node.lineno}: from {mod} import ...")
        assert violations == [], f"Unstable JAX imports found: {violations}"

    def test_no_hardcoded_paths_in_halo_package(self):
        halo_dir = Path(halo_mod.__file__).resolve().parent
        py_files = sorted(halo_dir.glob("*.py"))
        assert len(py_files) >= 3
        forbidden_substrings = ("/global/", "/pscratch/", "/Users/", "/home/")

        violations: list[str] = []
        for py_file in py_files:
            for lineno, line in enumerate(
                py_file.read_text(encoding="utf-8").splitlines(), start=1
            ):
                for token in forbidden_substrings:
                    if token in line:
                        violations.append(
                            f"{py_file.name}:{lineno}: contains {token!r}"
                        )
        assert violations == [], f"Hardcoded paths found: {violations}"


# ===========================================================================
# 2. HaloStructure Pytree, Immutability, Shapes & Dtypes
# ===========================================================================


class TestHaloStructureContract:
    def test_immutability_frozen_dataclass(self, synthetic_structure: HaloStructure):
        s = synthetic_structure
        assert s.halo_convention == "canonical"
        assert not hasattr(s, "nu_def")
        assert not hasattr(s, "comoving_radius")
        for attr, val in (
            ("r_delta", jnp.zeros_like(s.r_delta)),
            ("c", jnp.zeros_like(s.c)),
            ("r_s", jnp.zeros_like(s.r_s)),
            ("nu", jnp.zeros_like(s.nu)),
            ("b_h", jnp.zeros_like(s.b_h)),
            ("delta_h", 500.0),
            ("delta_wrt", "crit"),
            ("use_mean_concentration", True),
            ("halo_convention", "legacy_dopplercib"),
        ):
            with pytest.raises(FrozenInstanceError):
                setattr(s, attr, val)

    def test_halo_convention_warnings_and_coupled_contract(
        self, synthetic_grid: CosmologyGrid
    ):
        # Default / explicit "canonical" emits zero warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            s_default = compute_halo_structure(synthetic_grid)
            s_canonical = compute_halo_structure(
                synthetic_grid, halo_convention="canonical"
            )
            s_cls_canonical = HaloStructure.from_cosmology_grid(
                synthetic_grid, halo_convention="canonical"
            )

        assert s_default.halo_convention == "canonical"
        assert s_canonical.halo_convention == "canonical"
        assert s_cls_canonical.halo_convention == "canonical"
        for a, b in zip(
            jax.tree_util.tree_leaves(s_default),
            jax.tree_util.tree_leaves(s_canonical),
        ):
            npt.assert_array_equal(a, b)

        # Canonical uses comoving r_delta and Lagrangian DK15 concentration
        r_com = r_delta(synthetic_grid, delta_h=200.0, comoving_radius=True)
        c_lag = diemer_kravtsov_concentration(synthetic_grid, nu_def="lagrangian")
        npt.assert_allclose(s_canonical.r_delta, r_com, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(s_canonical.c, c_lag, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(
            s_canonical.r_s, s_canonical.r_delta / s_canonical.c, rtol=1e-14
        )

        # "legacy_dopplercib" emits exactly one UserWarning on each entry point
        with warnings.catch_warnings(record=True) as caught_fn:
            warnings.simplefilter("always")
            s_legacy = compute_halo_structure(
                synthetic_grid, halo_convention="legacy_dopplercib"
            )
        assert len(caught_fn) == 1
        assert issubclass(caught_fn[0].category, UserWarning)
        assert "legacy_dopplercib" in str(caught_fn[0].message)

        with warnings.catch_warnings(record=True) as caught_cls:
            warnings.simplefilter("always")
            s_cls_legacy = HaloStructure.from_cosmology_grid(
                synthetic_grid, halo_convention="legacy_dopplercib"
            )
        assert len(caught_cls) == 1
        assert issubclass(caught_cls[0].category, UserWarning)
        assert "legacy_dopplercib" in str(caught_cls[0].message)

        assert s_legacy.halo_convention == "legacy_dopplercib"
        assert s_cls_legacy.halo_convention == "legacy_dopplercib"
        for a, b in zip(
            jax.tree_util.tree_leaves(s_legacy),
            jax.tree_util.tree_leaves(s_cls_legacy),
        ):
            npt.assert_array_equal(a, b)

        # Legacy uses physical r_delta and Eulerian DK15 concentration at r_phys
        r_phys = r_delta(synthetic_grid, delta_h=200.0, comoving_radius=False)
        with pytest.warns(UserWarning, match="nu_def='r_delta'"):
            c_rdelta = diemer_kravtsov_concentration(
                synthetic_grid, r200=r_phys, nu_def="r_delta"
            )
        npt.assert_allclose(s_legacy.r_delta, r_phys, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(s_legacy.c, c_rdelta, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(s_legacy.r_s, s_legacy.r_delta / s_legacy.c, rtol=1e-14)
        # Lagrangian nu and Tinker+10 b_h are shared across both conventions
        npt.assert_array_equal(s_legacy.nu, s_canonical.nu)
        npt.assert_array_equal(s_legacy.b_h, s_canonical.b_h)

        # Removed coupled kwargs must raise TypeError
        with pytest.raises(TypeError):
            compute_halo_structure(synthetic_grid, nu_def="lagrangian")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            compute_halo_structure(synthetic_grid, comoving_radius=True)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            HaloStructure.from_cosmology_grid(synthetic_grid, nu_def="r_delta")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            HaloStructure.from_cosmology_grid(synthetic_grid, comoving_radius=False)  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        "delta_h,delta_wrt,use_mean,halo_convention",
        [
            (200.0, "mean", False, "canonical"),
            (200.0, "crit", True, "canonical"),
            (200.0, "mean", False, "legacy_dopplercib"),
            (500.0, "crit", True, "legacy_dopplercib"),
        ],
    )
    def test_pytree_flatten_unflatten_and_tree_map(
        self,
        synthetic_grid: CosmologyGrid,
        delta_h: float,
        delta_wrt: str,
        use_mean: bool,
        halo_convention: str,
    ):
        if halo_convention == "legacy_dopplercib":
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                s = compute_halo_structure(
                    synthetic_grid,
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean,
                    halo_convention=halo_convention,
                )
            assert len(caught) == 1
            assert issubclass(caught[0].category, UserWarning)
            assert "legacy_dopplercib" in str(caught[0].message)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                s = compute_halo_structure(
                    synthetic_grid,
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean,
                    halo_convention=halo_convention,
                )
        leaves, treedef = jax.tree_util.tree_flatten(s)
        assert len(leaves) == 5

        children, aux = s.tree_flatten()
        assert len(children) == 5
        assert aux == (delta_h, delta_wrt, use_mean, halo_convention, True)

        restored = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(restored, HaloStructure)
        assert restored.delta_h == delta_h
        assert restored.delta_wrt == delta_wrt
        assert restored.use_mean_concentration is use_mean
        assert restored.halo_convention == halo_convention
        assert restored.use_cb is True
        for orig, rec in zip(leaves, jax.tree_util.tree_leaves(restored)):
            npt.assert_array_equal(rec, orig)

        # tree_map scales leaves and preserves static aux_data
        scaled = jax.tree_util.tree_map(lambda x: 2.0 * x, s)
        assert isinstance(scaled, HaloStructure)
        assert scaled.delta_h == delta_h
        assert scaled.delta_wrt == delta_wrt
        assert scaled.use_mean_concentration is use_mean
        assert scaled.halo_convention == halo_convention
        npt.assert_allclose(scaled.r_s, 2.0 * s.r_s, rtol=1e-14)
        npt.assert_allclose(scaled.b_h, 2.0 * s.b_h, rtol=1e-14)

    @pytest.mark.parametrize("use_little_h", [False, True])
    @pytest.mark.parametrize("delta_wrt", ["mean", "crit"])
    @pytest.mark.parametrize("use_mean_concentration", [False, True])
    def test_shapes_and_float64_dtypes(
        self,
        use_little_h: bool,
        delta_wrt: str,
        use_mean_concentration: bool,
    ):
        grid = CosmologyGrid.from_arrays(
            **_make_synthetic_grid_kwargs(use_little_h=use_little_h)
        )
        s = compute_halo_structure(
            grid,
            delta_h=200.0,
            delta_wrt=delta_wrt,
            use_mean_concentration=use_mean_concentration,
        )
        expected_shape = (grid.NMh, grid.Nz)
        for field_name in ("r_delta", "c", "r_s", "nu", "b_h"):
            arr = getattr(s, field_name)
            assert arr.shape == expected_shape, f"{field_name}: {arr.shape}"
            assert arr.dtype == jnp.float64, f"{field_name}: {arr.dtype}"
            assert np.all(np.isfinite(arr)), f"{field_name} contains non-finite values"

        # Standalone building-block shapes & float64 dtypes
        rl = lagrangian_radius(grid)
        assert rl.shape == (grid.NMh,) and rl.dtype == jnp.float64

        rd = r_delta(grid, delta_h=200.0)
        assert rd.shape == expected_shape and rd.dtype == jnp.float64

        sig_1d = sigma_R(rl, grid)
        sig_2d = sigma_R(rd, grid)
        assert sig_1d.shape == expected_shape and sig_1d.dtype == jnp.float64
        assert sig_2d.shape == expected_shape and sig_2d.dtype == jnp.float64

        nu = peak_height_nu(grid)
        assert nu.shape == expected_shape and nu.dtype == jnp.float64

        conc = diemer_kravtsov_concentration(
            grid, use_mean=use_mean_concentration
        )
        assert conc.shape == expected_shape and conc.dtype == jnp.float64

        bh = tinker10_bias(
            nu,
            delta_h=200.0,
            delta_wrt=delta_wrt,
            Om_z=grid.Om_z if delta_wrt == "crit" else None,
        )
        assert bh.shape == expected_shape and bh.dtype == jnp.float64

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {
                "delta_h": 200.0,
                "delta_wrt": "crit",
                "use_mean_concentration": True,
                "halo_convention": "canonical",
            },
            {
                "delta_h": 200.0,
                "delta_wrt": "mean",
                "use_mean_concentration": False,
                "halo_convention": "legacy_dopplercib",
            },
            {
                "delta_h": 500.0,
                "delta_wrt": "crit",
                "use_mean_concentration": True,
                "halo_convention": "legacy_dopplercib",
            },
        ],
    )
    def test_from_cosmology_grid_equals_compute_halo_structure(
        self, synthetic_grid: CosmologyGrid, kwargs: dict
    ):
        if kwargs.get("halo_convention") == "legacy_dopplercib":
            with pytest.warns(UserWarning, match="legacy_dopplercib"):
                s_cls = HaloStructure.from_cosmology_grid(synthetic_grid, **kwargs)
            with pytest.warns(UserWarning, match="legacy_dopplercib"):
                s_fn = compute_halo_structure(synthetic_grid, **kwargs)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                s_cls = HaloStructure.from_cosmology_grid(synthetic_grid, **kwargs)
                s_fn = compute_halo_structure(synthetic_grid, **kwargs)

        assert s_cls.delta_h == s_fn.delta_h
        assert s_cls.delta_wrt == s_fn.delta_wrt
        assert s_cls.use_mean_concentration == s_fn.use_mean_concentration
        assert s_cls.halo_convention == s_fn.halo_convention
        for a, b in zip(
            jax.tree_util.tree_leaves(s_cls), jax.tree_util.tree_leaves(s_fn)
        ):
            npt.assert_array_equal(a, b)

    def test_jit_compilation_stability_and_static_aux_retrace(
        self, synthetic_grid: CosmologyGrid
    ):
        trace_count = 0

        @jax.jit
        def summarize(struct: HaloStructure) -> jax.Array:
            nonlocal trace_count
            trace_count += 1
            tag_wrt = 1.0 if struct.delta_wrt == "mean" else 2.0
            tag_mean = 10.0 if struct.use_mean_concentration else 0.0
            tag_conv = 0.0 if struct.halo_convention == "canonical" else 100.0
            return (
                tag_wrt * jnp.sum(struct.r_s * struct.b_h)
                + struct.delta_h
                + tag_mean
                + tag_conv
            )

        s1 = compute_halo_structure(
            synthetic_grid,
            delta_h=200.0,
            delta_wrt="mean",
            use_mean_concentration=False,
            halo_convention="canonical",
        )
        s2 = jax.tree_util.tree_map(lambda x: x * 1.1, s1)  # same shape & static aux
        s3 = compute_halo_structure(synthetic_grid, delta_h=200.0, delta_wrt="crit")
        s4 = HaloStructure(
            r_delta=s1.r_delta,
            c=s1.c,
            r_s=s1.r_s,
            nu=s1.nu,
            b_h=s1.b_h,
            delta_h=500.0,
            delta_wrt="mean",
            use_mean_concentration=False,
            halo_convention="canonical",
        )
        s5 = compute_halo_structure(
            synthetic_grid,
            delta_h=200.0,
            delta_wrt="mean",
            use_mean_concentration=True,
            halo_convention="canonical",
        )
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            s6 = compute_halo_structure(
                synthetic_grid,
                delta_h=200.0,
                delta_wrt="mean",
                use_mean_concentration=False,
                halo_convention="legacy_dopplercib",
            )

        out1 = summarize(s1)
        assert trace_count == 1
        out2 = summarize(s2)
        assert trace_count == 1  # no recompilation for identical shapes & static aux
        npt.assert_allclose(
            out2, 1.0 * jnp.sum(s2.r_s * s2.b_h) + 200.0, rtol=1e-14
        )

        # Changing each static aux_data field triggers a clean retrace
        out3 = summarize(s3)
        assert trace_count == 2
        npt.assert_allclose(
            out3, 2.0 * jnp.sum(s3.r_s * s3.b_h) + 200.0, rtol=1e-14
        )

        out4 = summarize(s4)
        assert trace_count == 3
        npt.assert_allclose(
            out4, 1.0 * jnp.sum(s4.r_s * s4.b_h) + 500.0, rtol=1e-14
        )

        out5 = summarize(s5)
        assert trace_count == 4
        npt.assert_allclose(
            out5, 1.0 * jnp.sum(s5.r_s * s5.b_h) + 210.0, rtol=1e-14
        )

        out6 = summarize(s6)
        assert trace_count == 5
        npt.assert_allclose(
            out6, 1.0 * jnp.sum(s6.r_s * s6.b_h) + 300.0, rtol=1e-14
        )

        npt.assert_allclose(
            out1, 1.0 * jnp.sum(s1.r_s * s1.b_h) + 200.0, rtol=1e-14
        )

    def test_dk15_default_r200_and_peak_height_options(
        self, synthetic_grid: CosmologyGrid
    ):
        expected_shape = (synthetic_grid.NMh, synthetic_grid.Nz)

        # r_delta defaults to comoving_radius=True and equals (1 + z) * r_phys
        r_default = r_delta(synthetic_grid, delta_h=200.0)
        r_com = r_delta(synthetic_grid, delta_h=200.0, comoving_radius=True)
        r_phys = r_delta(synthetic_grid, delta_h=200.0, comoving_radius=False)
        assert r_default.shape == expected_shape and r_default.dtype == jnp.float64
        assert r_phys.shape == expected_shape and r_phys.dtype == jnp.float64
        npt.assert_array_equal(r_default, r_com)
        npt.assert_allclose(
            r_com, r_phys * (1.0 + synthetic_grid.z)[None, :], rtol=1e-14
        )

        # diemer_kravtsov_concentration(grid) defaults to nu_def="lagrangian" with zero warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            c_default = diemer_kravtsov_concentration(synthetic_grid)
            c_lag_none = diemer_kravtsov_concentration(
                synthetic_grid, nu_def="lagrangian"
            )
            c_lag_ignored_r200 = diemer_kravtsov_concentration(
                synthetic_grid, r200=r_phys, nu_def="lagrangian"
            )
            precomputed_nu = peak_height_nu(synthetic_grid)
            c_lag_precomputed_nu = diemer_kravtsov_concentration(
                synthetic_grid, nu=precomputed_nu
            )
            c_lag_mean = diemer_kravtsov_concentration(
                synthetic_grid, nu_def="lagrangian", use_mean=True
            )
            c_lag_mean_precomputed_nu = diemer_kravtsov_concentration(
                synthetic_grid, nu=precomputed_nu, use_mean=True
            )
        assert c_default.shape == expected_shape and c_default.dtype == jnp.float64
        assert np.all(np.isfinite(c_default))
        npt.assert_array_equal(c_default, c_lag_none)
        npt.assert_array_equal(c_lag_none, c_lag_ignored_r200)
        npt.assert_array_equal(c_lag_precomputed_nu, c_default)
        npt.assert_array_equal(c_lag_mean_precomputed_nu, c_lag_mean)

        assert c_lag_mean.shape == expected_shape and c_lag_mean.dtype == jnp.float64
        assert not np.allclose(c_lag_mean, c_lag_none)

        # Direct nu_def="r_delta" emits a UserWarning and uses physical r_delta
        with warnings.catch_warnings(record=True) as caught_rdelta:
            warnings.simplefilter("always")
            c_rdelta_none = diemer_kravtsov_concentration(
                synthetic_grid, nu_def="r_delta"
            )
        assert len(caught_rdelta) == 1
        assert issubclass(caught_rdelta[0].category, UserWarning)
        assert "nu_def='r_delta'" in str(caught_rdelta[0].message)

        with pytest.warns(UserWarning, match="nu_def='r_delta'"):
            c_rdelta_explicit = diemer_kravtsov_concentration(
                synthetic_grid, r200=r_phys, nu_def="r_delta"
            )
        assert (
            c_rdelta_none.shape == expected_shape
            and c_rdelta_none.dtype == jnp.float64
        )
        npt.assert_allclose(c_rdelta_none, c_rdelta_explicit, rtol=1e-14, atol=1e-14)

        # Custom delta_h with nu_def="r_delta" & r200=None uses physical R_500c
        r500_phys = r_delta(synthetic_grid, delta_h=500.0, comoving_radius=False)
        with pytest.warns(UserWarning, match="nu_def='r_delta'"):
            c_500_default = diemer_kravtsov_concentration(
                synthetic_grid, delta_h=500.0, nu_def="r_delta"
            )
        with pytest.warns(UserWarning, match="nu_def='r_delta'"):
            c_500_explicit = diemer_kravtsov_concentration(
                synthetic_grid, r200=r500_phys, nu_def="r_delta"
            )
        npt.assert_allclose(c_500_default, c_500_explicit, rtol=1e-14, atol=1e-14)

        # comoving_radius kwarg was removed from diemer_kravtsov_concentration
        with pytest.raises(TypeError):
            diemer_kravtsov_concentration(
                synthetic_grid, comoving_radius=True  # type: ignore[call-arg]
            )

        # peak_height_nu with explicit 1D & 2D radius and custom delta_c
        r_lag = lagrangian_radius(synthetic_grid)
        nu_default = peak_height_nu(synthetic_grid)
        nu_1d = peak_height_nu(synthetic_grid, radius=r_lag)
        assert nu_1d.shape == expected_shape and nu_1d.dtype == jnp.float64
        npt.assert_array_equal(nu_1d, nu_default)

        nu_1d_scaled = peak_height_nu(
            synthetic_grid, radius=0.5 * r_lag, delta_c=2.0
        )
        assert nu_1d_scaled.shape == expected_shape
        assert nu_1d_scaled.dtype == jnp.float64
        npt.assert_allclose(
            nu_1d_scaled,
            2.0 / sigma_R(0.5 * r_lag, synthetic_grid),
            rtol=1e-14,
        )

        nu_2d = peak_height_nu(synthetic_grid, radius=r_phys)
        nu_2d_dc = peak_height_nu(synthetic_grid, radius=r_phys, delta_c=2.1)
        assert nu_2d.shape == expected_shape and nu_2d.dtype == jnp.float64
        assert nu_2d_dc.shape == expected_shape and nu_2d_dc.dtype == jnp.float64
        npt.assert_allclose(nu_2d, 1.686 / sigma_R(r_phys, synthetic_grid), rtol=1e-14)
        npt.assert_allclose(nu_2d_dc, (2.1 / 1.686) * nu_2d, rtol=1e-14)

    def test_pure_function_no_caller_mutation(
        self, synthetic_grid: CosmologyGrid, synthetic_structure: HaloStructure
    ):
        mixed_params = {"f_exp": 0.3, "tau_exp": 5.0, "lambda_NFW": 0.1}
        mixed_snapshot = dict(mixed_params)
        _ = mixed_profile(synthetic_grid, synthetic_structure, mixed_params)
        _ = evaluate_profile("mixed", synthetic_grid, synthetic_structure, mixed_params)
        assert mixed_params == mixed_snapshot

        exp_params = {"tau_exp": 4.2}
        exp_snapshot = dict(exp_params)
        _ = exp_profile(synthetic_grid, synthetic_structure, exp_params)
        assert exp_params == exp_snapshot

        nfw_params = {"lambda_NFW": 0.8}
        nfw_snapshot = dict(nfw_params)
        _ = nfw_profile(synthetic_grid, synthetic_structure, nfw_params)
        _ = evaluate_profile("nfw", synthetic_grid, synthetic_structure, nfw_params)
        assert nfw_params == nfw_snapshot

        # Omitting fixed params in evaluate_profile must not mutate caller's dict
        empty_nfw: dict = {}
        _ = evaluate_profile("nfw", synthetic_grid, synthetic_structure, empty_nfw)
        assert empty_nfw == {}

    def test_direct_halo_structure_post_init_coercion(
        self, synthetic_structure: HaloStructure
    ):
        s = HaloStructure(
            r_delta=synthetic_structure.r_delta,
            c=synthetic_structure.c,
            r_s=synthetic_structure.r_s,
            nu=synthetic_structure.nu,
            b_h=synthetic_structure.b_h,
            delta_h=200,  # int -> float
            delta_wrt="crit",
            use_mean_concentration=1,  # truthy int -> bool
            halo_convention="canonical",
        )
        assert isinstance(s.delta_h, float) and s.delta_h == 200.0
        assert s.use_mean_concentration is True
        assert s.delta_wrt == "crit"
        assert s.halo_convention == "canonical"


# ===========================================================================
# 3. Error Handling & Input Validation
# ===========================================================================


class TestErrorHandlingAndValidation:
    @pytest.mark.parametrize(
        "bad_delta_h",
        [0.0, -200.0, -1e-6, float("nan"), float("inf"), float("-inf")],
    )
    def test_r_delta_invalid_delta_h(
        self, synthetic_grid: CosmologyGrid, bad_delta_h: float
    ):
        with pytest.raises(
            ValueError, match="delta_h must be finite and strictly positive"
        ):
            r_delta(synthetic_grid, delta_h=bad_delta_h)

    @pytest.mark.parametrize(
        "bad_delta_c",
        [0.0, -1.686, -1e-9, float("nan"), float("inf"), float("-inf")],
    )
    def test_peak_height_nu_invalid_delta_c(
        self, synthetic_grid: CosmologyGrid, bad_delta_c: float
    ):
        with pytest.raises(
            ValueError, match="delta_c must be finite and strictly positive"
        ):
            peak_height_nu(synthetic_grid, delta_c=bad_delta_c)

    def test_tinker10_bias_validation_errors(self, synthetic_structure: HaloStructure):
        nu = synthetic_structure.nu
        for bad_dh in (0.0, -200.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(
                ValueError, match="delta_h must be finite and strictly positive"
            ):
                tinker10_bias(nu, delta_h=bad_dh)

        for bad_dc in (0.0, -1.686, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(
                ValueError, match="delta_c must be finite and strictly positive"
            ):
                tinker10_bias(nu, delta_c=bad_dc)

        for bad_wrt in ("vir", "200m", "MEAN", ""):
            with pytest.raises(ValueError, match="delta_wrt must be one of"):
                tinker10_bias(nu, delta_wrt=bad_wrt)

        with pytest.raises(ValueError, match="Om_z must be provided"):
            tinker10_bias(nu, delta_wrt="crit", Om_z=None)

    def test_diemer_kravtsov_concentration_validation_errors(
        self, synthetic_grid: CosmologyGrid
    ):
        for bad_nu_def in ("eulerian", "R_DELTA", "200c", ""):
            with pytest.raises(ValueError, match="nu_def must be one of"):
                diemer_kravtsov_concentration(synthetic_grid, nu_def=bad_nu_def)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for bad_dh in (0.0, -200.0, float("nan"), float("inf"), float("-inf")):
                with pytest.raises(
                    ValueError, match="delta_h must be finite and strictly positive"
                ):
                    diemer_kravtsov_concentration(
                        synthetic_grid, r200=None, delta_h=bad_dh, nu_def="r_delta"
                    )

        # Precomputed nu conflicts with r200 and with nu_def="r_delta" (zero warnings)
        precomputed_nu = peak_height_nu(synthetic_grid)
        r_phys = r_delta(synthetic_grid, delta_h=200.0, comoving_radius=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(
                ValueError, match="only valid when nu_def='lagrangian'"
            ):
                diemer_kravtsov_concentration(
                    synthetic_grid, nu_def="r_delta", nu=precomputed_nu
                )
            with pytest.raises(ValueError, match="at most one of 'nu' and 'r200'"):
                diemer_kravtsov_concentration(
                    synthetic_grid, r200=r_phys, nu=precomputed_nu
                )
            with pytest.raises(ValueError, match="at most one of 'nu' and 'r200'"):
                diemer_kravtsov_concentration(
                    synthetic_grid,
                    r200=r_phys,
                    nu_def="r_delta",
                    nu=precomputed_nu,
                )

    @pytest.mark.parametrize("bad_canonical_dh", [180.0, 200.5, 500.0, 1000.0])
    def test_canonical_delta_h_guard_and_legacy_parity(
        self, synthetic_grid: CosmologyGrid, bad_canonical_dh: float
    ):
        # Default and explicit "canonical" reject delta_h != 200.0 with zero warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match=r"200\.0.*like-for-like"):
                compute_halo_structure(synthetic_grid, delta_h=bad_canonical_dh)
            with pytest.raises(ValueError, match=r"200\.0.*like-for-like"):
                compute_halo_structure(
                    synthetic_grid,
                    delta_h=bad_canonical_dh,
                    halo_convention="canonical",
                )
            with pytest.raises(ValueError, match=r"200\.0.*like-for-like"):
                HaloStructure.from_cosmology_grid(
                    synthetic_grid, delta_h=bad_canonical_dh
                )

        # "legacy_dopplercib" still permits delta_h != 200.0 with exactly one UserWarning
        with warnings.catch_warnings(record=True) as caught_fn:
            warnings.simplefilter("always")
            s_leg = compute_halo_structure(
                synthetic_grid,
                delta_h=bad_canonical_dh,
                halo_convention="legacy_dopplercib",
            )
        assert len(caught_fn) == 1
        assert issubclass(caught_fn[0].category, UserWarning)
        assert s_leg.delta_h == pytest.approx(bad_canonical_dh)
        assert s_leg.halo_convention == "legacy_dopplercib"
        npt.assert_allclose(
            s_leg.r_delta,
            r_delta(synthetic_grid, delta_h=bad_canonical_dh, comoving_radius=False),
            rtol=1e-14,
        )

        with warnings.catch_warnings(record=True) as caught_cls:
            warnings.simplefilter("always")
            s_leg_cls = HaloStructure.from_cosmology_grid(
                synthetic_grid,
                delta_h=bad_canonical_dh,
                halo_convention="legacy_dopplercib",
            )
        assert len(caught_cls) == 1
        assert issubclass(caught_cls[0].category, UserWarning)
        assert s_leg_cls.delta_h == pytest.approx(bad_canonical_dh)

    def test_direct_halo_structure_post_init_validation(
        self, synthetic_structure: HaloStructure
    ):
        base = {
            "r_delta": synthetic_structure.r_delta,
            "c": synthetic_structure.c,
            "r_s": synthetic_structure.r_s,
            "nu": synthetic_structure.nu,
            "b_h": synthetic_structure.b_h,
        }
        for bad_dh in (0.0, -200.0, -1e-6, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(
                ValueError, match="delta_h must be finite and strictly positive"
            ):
                HaloStructure(**base, delta_h=bad_dh)

        for bad_wrt in ("vir", "200m", "MEAN", ""):
            with pytest.raises(ValueError, match="delta_wrt must be one of"):
                HaloStructure(**base, delta_wrt=bad_wrt)

        for bad_conv in ("legacy", "dopplercib", "CANONICAL", ""):
            with pytest.raises(ValueError, match="halo_convention must be one of"):
                HaloStructure(**base, halo_convention=bad_conv)

    def test_compute_halo_structure_validation_errors(
        self, synthetic_grid: CosmologyGrid
    ):
        for bad_dh in (0.0, -100.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(
                ValueError, match="delta_h must be finite and strictly positive"
            ):
                compute_halo_structure(synthetic_grid, delta_h=bad_dh)
        for bad_wrt in ("invalid", "200m", "MEAN", ""):
            with pytest.raises(ValueError, match="delta_wrt must be one of"):
                compute_halo_structure(synthetic_grid, delta_wrt=bad_wrt)
        for bad_conv in ("legacy", "dopplercib", "CANONICAL", "r_delta", ""):
            with pytest.raises(ValueError, match="halo_convention must be one of"):
                compute_halo_structure(synthetic_grid, halo_convention=bad_conv)
            with pytest.raises(ValueError, match="halo_convention must be one of"):
                HaloStructure.from_cosmology_grid(
                    synthetic_grid, halo_convention=bad_conv
                )

    def test_compute_halo_structure_fail_fast_validation(
        self,
        synthetic_grid: CosmologyGrid,
        monkeypatch: pytest.MonkeyPatch,
    ):
        def _must_not_run(*args, **kwargs):
            raise AssertionError("r_delta should not run before static arg validation")

        monkeypatch.setattr(structure_mod, "r_delta", _must_not_run)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="delta_wrt must be one of"):
                compute_halo_structure(
                    synthetic_grid,
                    delta_wrt="invalid",
                    halo_convention="legacy_dopplercib",
                )
            with pytest.raises(ValueError, match="halo_convention must be one of"):
                compute_halo_structure(synthetic_grid, halo_convention="invalid")
            with pytest.raises(
                ValueError, match="delta_h must be finite and strictly positive"
            ):
                compute_halo_structure(
                    synthetic_grid,
                    delta_h=float("nan"),
                    halo_convention="legacy_dopplercib",
                )
            with pytest.raises(ValueError, match=r"200\.0.*like-for-like"):
                compute_halo_structure(synthetic_grid, delta_h=500.0)

    def test_sigma_R_invalid_radius_shapes(self, synthetic_grid: CosmologyGrid):
        # 0D scalar radius
        with pytest.raises(ValueError, match="1D or 2D"):
            sigma_R(jnp.asarray(1.0, dtype=jnp.float64), synthetic_grid)

        # 3D radius
        with pytest.raises(ValueError, match="1D or 2D"):
            sigma_R(
                jnp.ones((synthetic_grid.NMh, synthetic_grid.Nz, 2), dtype=jnp.float64),
                synthetic_grid,
            )

        # 2D radius with mismatched Nz
        with pytest.raises(ValueError, match="must match grid.Nz"):
            sigma_R(
                jnp.ones((synthetic_grid.NMh, synthetic_grid.Nz + 1), dtype=jnp.float64),
                synthetic_grid,
            )

    def test_unknown_profile_name_raises_key_error(
        self, synthetic_grid: CosmologyGrid, synthetic_structure: HaloStructure
    ):
        with pytest.raises(KeyError, match="Unknown halo_profile model"):
            HALO_PROFILE_REGISTRY.get("nonexistent_profile")
        with pytest.raises(KeyError, match="Unknown halo_profile model"):
            HALO_PROFILE_REGISTRY.get_spec("nonexistent_profile")
        with pytest.raises(KeyError, match="Unknown halo_profile model"):
            HALO_PROFILE_REGISTRY.required_params("nonexistent_profile")
        with pytest.raises(KeyError, match="Unknown halo_profile model"):
            evaluate_profile("nonexistent_profile", synthetic_grid, synthetic_structure)

    def test_profile_functions_missing_required_keys(
        self, synthetic_grid: CosmologyGrid, synthetic_structure: HaloStructure
    ):
        with pytest.raises(KeyError, match="tau_exp"):
            exp_profile(synthetic_grid, synthetic_structure, {})

        full_mixed = {"f_exp": 0.3, "tau_exp": 5.0, "lambda_NFW": 0.1}
        for missing_key in ("f_exp", "tau_exp", "lambda_NFW"):
            incomplete = {k: v for k, v in full_mixed.items() if k != missing_key}
            with pytest.raises(KeyError, match=missing_key):
                mixed_profile(synthetic_grid, synthetic_structure, incomplete)

        # nfw_profile accepts params=None or {} and defaults lambda_NFW=1.0
        u_none = nfw_profile(synthetic_grid, synthetic_structure, None)
        u_empty = nfw_profile(synthetic_grid, synthetic_structure, {})
        u_one = nfw_profile(synthetic_grid, synthetic_structure, {"lambda_NFW": 1.0})
        npt.assert_array_equal(u_none, u_one)
        npt.assert_array_equal(u_empty, u_one)

    def test_evaluate_profile_static_key_validation(
        self, synthetic_grid: CosmologyGrid, synthetic_structure: HaloStructure
    ):
        # 1) Unknown / typo'd keys raise KeyError
        with pytest.raises(KeyError, match=r"Unknown parameter.*lambda_nfw"):
            evaluate_profile(
                "nfw", synthetic_grid, synthetic_structure, {"lambda_nfw": 0.5}
            )
        with pytest.raises(KeyError, match=r"Unknown parameter.*extra"):
            evaluate_profile(
                "nfw",
                synthetic_grid,
                synthetic_structure,
                {"lambda_NFW": 1.0, "extra": 0.2},
            )
        with pytest.raises(KeyError, match=r"Unknown parameter.*unknown"):
            evaluate_profile(
                "mixed", synthetic_grid, synthetic_structure, {"unknown": 1.0}
            )
        with pytest.raises(KeyError, match=r"Unknown parameter.*unknown"):
            evaluate_profile(
                "mixed",
                synthetic_grid,
                synthetic_structure,
                {**MIXED_PROFILE_SPEC.defaults(), "unknown": 1.0},
            )
        with pytest.raises(KeyError, match=r"Unknown parameter.*tau"):
            evaluate_profile("exp", synthetic_grid, synthetic_structure, {"tau": 6.0})
        with pytest.raises(KeyError, match=r"Unknown parameter.*extra"):
            evaluate_profile(
                "exp",
                synthetic_grid,
                synthetic_structure,
                {"tau_exp": 6.0, "extra": 1.0},
            )

        # 2) Missing required non-fixed keys raise KeyError
        with pytest.raises(KeyError, match=r"Missing required parameter.*tau_exp"):
            evaluate_profile("exp", synthetic_grid, synthetic_structure, {})
        with pytest.raises(KeyError, match=r"Missing required parameter"):
            evaluate_profile("mixed", synthetic_grid, synthetic_structure, {})
        with pytest.raises(KeyError, match=r"Missing required parameter.*lambda_NFW"):
            evaluate_profile(
                "mixed",
                synthetic_grid,
                synthetic_structure,
                {"f_exp": 0.5, "tau_exp": 6.0},
            )
        with pytest.raises(KeyError, match=r"Missing required parameter.*tau_exp"):
            evaluate_profile(
                "mixed",
                synthetic_grid,
                synthetic_structure,
                {"f_exp": 0.5, "lambda_NFW": 0.67},
            )
        with pytest.raises(KeyError, match=r"Missing required parameter.*f_exp"):
            evaluate_profile(
                "mixed",
                synthetic_grid,
                synthetic_structure,
                {"tau_exp": 6.14, "lambda_NFW": 0.67},
            )

        # 3) Omitted fixed keys populate defaults cleanly under eager, jit, and grad
        empty_params: dict = {}
        u_empty = evaluate_profile(
            "nfw", synthetic_grid, synthetic_structure, empty_params
        )
        u_none = evaluate_profile("nfw", synthetic_grid, synthetic_structure, None)
        u_explicit = evaluate_profile(
            "nfw", synthetic_grid, synthetic_structure, {"lambda_NFW": 1.0}
        )
        assert empty_params == {}  # caller dict never mutated
        npt.assert_array_equal(u_empty, u_none)
        npt.assert_array_equal(u_empty, u_explicit)

        jit_eval = jax.jit(evaluate_profile, static_argnames=("name",))
        u_jit_empty = jit_eval("nfw", synthetic_grid, synthetic_structure, {})
        npt.assert_allclose(u_jit_empty, u_explicit, rtol=1e-14, atol=1e-14)

        def nfw_loss_with_omitted_fixed(r_s_arr: jax.Array) -> jax.Array:
            struct = HaloStructure(
                r_delta=synthetic_structure.r_delta,
                c=synthetic_structure.c,
                r_s=r_s_arr,
                nu=synthetic_structure.nu,
                b_h=synthetic_structure.b_h,
                delta_h=synthetic_structure.delta_h,
                delta_wrt=synthetic_structure.delta_wrt,
                use_mean_concentration=synthetic_structure.use_mean_concentration,
                halo_convention=synthetic_structure.halo_convention,
            )
            return jnp.sum(evaluate_profile("nfw", synthetic_grid, struct, {}))

        def nfw_loss_explicit(r_s_arr: jax.Array) -> jax.Array:
            struct = HaloStructure(
                r_delta=synthetic_structure.r_delta,
                c=synthetic_structure.c,
                r_s=r_s_arr,
                nu=synthetic_structure.nu,
                b_h=synthetic_structure.b_h,
                delta_h=synthetic_structure.delta_h,
                delta_wrt=synthetic_structure.delta_wrt,
                use_mean_concentration=synthetic_structure.use_mean_concentration,
                halo_convention=synthetic_structure.halo_convention,
            )
            return jnp.sum(
                evaluate_profile("nfw", synthetic_grid, struct, {"lambda_NFW": 1.0})
            )

        grad_empty = jax.jit(jax.grad(nfw_loss_with_omitted_fixed))(
            synthetic_structure.r_s
        )
        grad_explicit = jax.jit(jax.grad(nfw_loss_explicit))(synthetic_structure.r_s)
        assert grad_empty.dtype == jnp.float64
        assert np.all(np.isfinite(grad_empty))
        npt.assert_allclose(grad_empty, grad_explicit, rtol=1e-14, atol=1e-14)

        # Custom profile with 1 free + 1 fixed param: omitting fixed param works under
        # jit & grad w.r.t. the free param, and never mutates caller's dict.
        custom_spec = ModelSpec(
            name="hybrid_free_fixed",
            description="Test profile with one free and one fixed parameter.",
            params=(
                ParamSpec("tau_exp", default=6.14, bounds=(0.1, 50.0), fixed=False),
                ParamSpec("scale", default=2.0, bounds=(0.1, 10.0), fixed=True),
            ),
        )
        local_reg: ModelRegistry = ModelRegistry("halo_profile")
        local_reg.register(
            "hybrid_free_fixed",
            lambda g, s, p: p["scale"] * exp_profile(g, s, {"tau_exp": p["tau_exp"]}),
            custom_spec,
        )
        caller_free_only = {"tau_exp": jnp.asarray(5.0, dtype=jnp.float64)}
        u_custom = evaluate_profile(
            "hybrid_free_fixed",
            synthetic_grid,
            synthetic_structure,
            caller_free_only,
            registry=local_reg,
        )
        assert list(caller_free_only.keys()) == ["tau_exp"]
        npt.assert_allclose(
            u_custom,
            2.0 * exp_profile(synthetic_grid, synthetic_structure, {"tau_exp": 5.0}),
            rtol=1e-14,
        )
        grad_tau = jax.jit(
            jax.grad(
                lambda t: jnp.sum(
                    evaluate_profile(
                        "hybrid_free_fixed",
                        synthetic_grid,
                        synthetic_structure,
                        {"tau_exp": t},
                        registry=local_reg,
                    )
                )
            )
        )(jnp.asarray(5.0, dtype=jnp.float64))
        assert np.isfinite(float(grad_tau))
        assert float(grad_tau) != 0.0

    def test_profile_convention_validation_errors(self):
        k = jnp.array([0.1, 1.0], dtype=jnp.float64)
        for bad_exp in ("rocher", "density3d", "ROCHER1D", "legacy", ""):
            with pytest.raises(ValueError, match="exp_convention must be one of"):
                u_exp(k, 0.2, 6.14, exp_convention=bad_exp)
            with pytest.raises(ValueError, match="exp_convention must be one of"):
                u_mixed(
                    k,
                    5.0,
                    0.2,
                    f_exp=0.58,
                    tau_exp=6.14,
                    lambda_NFW=0.67,
                    exp_convention=bad_exp,
                )

        for bad_trunc in ("fixed_c", "legacy", "FIXED_RVIR", "rvir", ""):
            with pytest.raises(
                ValueError, match="truncation_convention must be one of"
            ):
                u_nfw(k, 5.0, 0.2, lambda_NFW=0.67, truncation_convention=bad_trunc)
            with pytest.raises(
                ValueError, match="truncation_convention must be one of"
            ):
                u_mixed(
                    k,
                    5.0,
                    0.2,
                    f_exp=0.58,
                    tau_exp=6.14,
                    lambda_NFW=0.67,
                    truncation_convention=bad_trunc,
                )


# ===========================================================================
# 4. HALO_PROFILE_REGISTRY, ModelSpec, Serialization & Extensibility
# ===========================================================================


class TestHaloProfileRegistryAndSpecs:
    def test_registered_models_and_param_spec_metadata(self):
        assert HALO_PROFILE_REGISTRY.category == "halo_profile"
        assert HALO_PROFILE_REGISTRY.list_models() == ["exp", "mixed", "nfw"]

        assert HALO_PROFILE_REGISTRY.get("nfw") is nfw_profile
        assert HALO_PROFILE_REGISTRY.get("exp") is exp_profile
        assert HALO_PROFILE_REGISTRY.get("mixed") is mixed_profile

        assert HALO_PROFILE_REGISTRY.get_spec("nfw") == NFW_PROFILE_SPEC
        assert HALO_PROFILE_REGISTRY.get_spec("exp") == EXP_PROFILE_SPEC
        assert HALO_PROFILE_REGISTRY.get_spec("mixed") == MIXED_PROFILE_SPEC

        # NFW spec: lambda_NFW fixed by default
        assert NFW_PROFILE_SPEC.required_params == ("lambda_NFW",)
        assert NFW_PROFILE_SPEC.free_params == ()
        assert NFW_PROFILE_SPEC.fixed_params == ("lambda_NFW",)
        assert NFW_PROFILE_SPEC.defaults() == {"lambda_NFW": 1.0}
        lam_nfw = NFW_PROFILE_SPEC.param_map["lambda_NFW"]
        assert lam_nfw.default == pytest.approx(1.0)
        assert lam_nfw.bounds == (0.01, 10.0)
        assert lam_nfw.units == ""
        assert lam_nfw.fixed is True
        assert lam_nfw.description

        # EXP spec: tau_exp free, Rocher+2023 Table 6 default = 6.14
        assert EXP_PROFILE_SPEC.required_params == ("tau_exp",)
        assert EXP_PROFILE_SPEC.free_params == ("tau_exp",)
        assert EXP_PROFILE_SPEC.fixed_params == ()
        assert EXP_PROFILE_SPEC.defaults() == {"tau_exp": 6.14}
        tau_exp = EXP_PROFILE_SPEC.param_map["tau_exp"]
        assert tau_exp.default == pytest.approx(6.14)
        assert tau_exp.bounds == (0.01, 100.0)
        assert tau_exp.units == ""
        assert tau_exp.fixed is False
        assert tau_exp.description

        # MIXED spec: f_exp, tau_exp, lambda_NFW all free, Rocher+2023 Table 6 defaults
        assert MIXED_PROFILE_SPEC.required_params == ("f_exp", "tau_exp", "lambda_NFW")
        assert MIXED_PROFILE_SPEC.free_params == ("f_exp", "tau_exp", "lambda_NFW")
        assert MIXED_PROFILE_SPEC.fixed_params == ()
        assert MIXED_PROFILE_SPEC.defaults() == {
            "f_exp": 0.58,
            "tau_exp": 6.14,
            "lambda_NFW": 0.67,
        }
        assert MIXED_PROFILE_SPEC.param_map["f_exp"].default == pytest.approx(0.58)
        assert MIXED_PROFILE_SPEC.param_map["f_exp"].bounds == (0.0, 1.0)
        assert MIXED_PROFILE_SPEC.param_map["tau_exp"].default == pytest.approx(6.14)
        assert MIXED_PROFILE_SPEC.param_map["tau_exp"].bounds == (0.01, 100.0)
        assert MIXED_PROFILE_SPEC.param_map["lambda_NFW"].default == pytest.approx(0.67)
        assert MIXED_PROFILE_SPEC.param_map["lambda_NFW"].bounds == (0.01, 10.0)
        for p in MIXED_PROFILE_SPEC.params:
            assert p.units == ""
            assert p.fixed is False
            assert p.description

    def test_profile_convention_dispatch_and_forwarding(
        self, synthetic_grid: CosmologyGrid, synthetic_structure: HaloStructure
    ):
        k3 = synthetic_grid.k[:, None, None]
        c = synthetic_structure.c
        rs = synthetic_structure.r_s

        # 1) u_exp defaults to "rocher1d", supports "legacy_density3d"
        u_exp_def = u_exp(k3, rs, 6.14)
        u_exp_r1d = u_exp(k3, rs, 6.14, exp_convention="rocher1d")
        u_exp_d3d = u_exp(k3, rs, 6.14, exp_convention="legacy_density3d")
        npt.assert_array_equal(u_exp_def, u_exp_r1d)
        assert u_exp_d3d.shape == u_exp_r1d.shape and u_exp_d3d.dtype == jnp.float64
        assert not np.allclose(u_exp_r1d, u_exp_d3d)

        # 2) u_nfw defaults to "fixed_rvir", supports "legacy_fixed_c"
        u_nfw_def = u_nfw(k3, c, rs, lambda_NFW=0.67)
        u_nfw_rvir = u_nfw(
            k3, c, rs, lambda_NFW=0.67, truncation_convention="fixed_rvir"
        )
        u_nfw_fixc = u_nfw(
            k3, c, rs, lambda_NFW=0.67, truncation_convention="legacy_fixed_c"
        )
        npt.assert_array_equal(u_nfw_def, u_nfw_rvir)
        assert u_nfw_fixc.shape == u_nfw_rvir.shape and u_nfw_fixc.dtype == jnp.float64
        assert not np.allclose(u_nfw_rvir, u_nfw_fixc)
        # When lambda_NFW == 1.0, both NFW truncation conventions coincide
        npt.assert_allclose(
            u_nfw(k3, c, rs, lambda_NFW=1.0, truncation_convention="fixed_rvir"),
            u_nfw(k3, c, rs, lambda_NFW=1.0, truncation_convention="legacy_fixed_c"),
            rtol=1e-14,
            atol=1e-14,
        )

        # 3) u_mixed defaults to ("fixed_rvir", "rocher1d") and forwards both flags
        mix_kw = {"f_exp": 0.58, "tau_exp": 6.14, "lambda_NFW": 0.67}
        u_mix_def = u_mixed(k3, c, rs, **mix_kw)
        u_mix_can = u_mixed(
            k3,
            c,
            rs,
            **mix_kw,
            truncation_convention="fixed_rvir",
            exp_convention="rocher1d",
        )
        npt.assert_array_equal(u_mix_def, u_mix_can)
        for t_conv in ("fixed_rvir", "legacy_fixed_c"):
            for e_conv in ("rocher1d", "legacy_density3d"):
                got = u_mixed(
                    k3,
                    c,
                    rs,
                    **mix_kw,
                    truncation_convention=t_conv,
                    exp_convention=e_conv,
                )
                expected = (1.0 - mix_kw["f_exp"]) * u_nfw(
                    k3,
                    c,
                    rs,
                    lambda_NFW=mix_kw["lambda_NFW"],
                    truncation_convention=t_conv,
                ) + mix_kw["f_exp"] * u_exp(
                    k3, rs, mix_kw["tau_exp"], exp_convention=e_conv
                )
                npt.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)

        # 4) Automatic convention dispatch from HaloStructure.halo_convention
        # Compare two structures with identical arrays differing only in halo_convention
        s_can = synthetic_structure
        s_leg_same_arrays = HaloStructure(
            r_delta=s_can.r_delta,
            c=s_can.c,
            r_s=s_can.r_s,
            nu=s_can.nu,
            b_h=s_can.b_h,
            delta_h=s_can.delta_h,
            delta_wrt=s_can.delta_wrt,
            use_mean_concentration=s_can.use_mean_concentration,
            halo_convention="legacy_dopplercib",
        )
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            s_leg_real = compute_halo_structure(
                synthetic_grid, halo_convention="legacy_dopplercib"
            )

        jit_eval = jax.jit(evaluate_profile, static_argnames=("name",))
        for struct, t_conv, e_conv in (
            (s_can, "fixed_rvir", "rocher1d"),
            (s_leg_same_arrays, "legacy_fixed_c", "legacy_density3d"),
            (s_leg_real, "legacy_fixed_c", "legacy_density3d"),
        ):
            nfw_ref = u_nfw(
                k3,
                struct.c,
                struct.r_s,
                lambda_NFW=0.67,
                truncation_convention=t_conv,
            )
            exp_ref = u_exp(k3, struct.r_s, tau_exp=6.14, exp_convention=e_conv)
            mix_ref = u_mixed(
                k3,
                struct.c,
                struct.r_s,
                **mix_kw,
                truncation_convention=t_conv,
                exp_convention=e_conv,
            )

            npt.assert_array_equal(
                nfw_profile(synthetic_grid, struct, {"lambda_NFW": 0.67}), nfw_ref
            )
            npt.assert_array_equal(
                evaluate_profile("nfw", synthetic_grid, struct, {"lambda_NFW": 0.67}),
                nfw_ref,
            )
            npt.assert_allclose(
                jit_eval("nfw", synthetic_grid, struct, {"lambda_NFW": 0.67}),
                nfw_ref,
                rtol=1e-14,
                atol=1e-14,
            )

            npt.assert_array_equal(
                exp_profile(synthetic_grid, struct, {"tau_exp": 6.14}), exp_ref
            )
            npt.assert_array_equal(
                evaluate_profile("exp", synthetic_grid, struct, {"tau_exp": 6.14}),
                exp_ref,
            )
            npt.assert_allclose(
                jit_eval("exp", synthetic_grid, struct, {"tau_exp": 6.14}),
                exp_ref,
                rtol=1e-14,
                atol=1e-14,
            )

            npt.assert_array_equal(
                mixed_profile(synthetic_grid, struct, mix_kw), mix_ref
            )
            npt.assert_array_equal(
                evaluate_profile("mixed", synthetic_grid, struct, mix_kw), mix_ref
            )
            npt.assert_allclose(
                jit_eval("mixed", synthetic_grid, struct, mix_kw),
                mix_ref,
                rtol=1e-14,
                atol=1e-14,
            )

        # With identical arrays, canonical vs legacy dispatch genuinely differ
        assert not np.allclose(
            evaluate_profile("nfw", synthetic_grid, s_can, {"lambda_NFW": 0.67}),
            evaluate_profile(
                "nfw", synthetic_grid, s_leg_same_arrays, {"lambda_NFW": 0.67}
            ),
        )
        assert not np.allclose(
            evaluate_profile("exp", synthetic_grid, s_can, {"tau_exp": 6.14}),
            evaluate_profile(
                "exp", synthetic_grid, s_leg_same_arrays, {"tau_exp": 6.14}
            ),
        )
        assert not np.allclose(
            evaluate_profile("mixed", synthetic_grid, s_can, mix_kw),
            evaluate_profile("mixed", synthetic_grid, s_leg_same_arrays, mix_kw),
        )

    def test_profile_specs_to_vector_from_vector_roundtrips(self):
        # NFW: all-fixed by default -> empty vector, explicit name packs scalar
        nfw_defaults = NFW_PROFILE_SPEC.defaults()
        nfw_vec_empty = NFW_PROFILE_SPEC.to_vector(nfw_defaults)
        assert nfw_vec_empty.shape == (0,)
        assert nfw_vec_empty.dtype == jnp.float64
        assert NFW_PROFILE_SPEC.from_vector(nfw_vec_empty) == {"lambda_NFW": 1.0}

        nfw_vec_custom = NFW_PROFILE_SPEC.to_vector(
            {"lambda_NFW": 0.4}, names=("lambda_NFW",)
        )
        assert nfw_vec_custom.shape == (1,) and nfw_vec_custom.dtype == jnp.float64
        nfw_restored = NFW_PROFILE_SPEC.from_vector(
            nfw_vec_custom, names=("lambda_NFW",)
        )
        npt.assert_allclose(float(nfw_restored["lambda_NFW"]), 0.4, rtol=1e-14)

        # EXP: 1 free parameter
        exp_vals = {"tau_exp": 7.5}
        exp_vec = EXP_PROFILE_SPEC.to_vector(exp_vals)
        assert exp_vec.shape == (1,) and exp_vec.dtype == jnp.float64
        exp_restored = EXP_PROFILE_SPEC.from_vector(exp_vec)
        npt.assert_allclose(float(exp_restored["tau_exp"]), 7.5, rtol=1e-14)

        # MIXED: 3 free parameters + validation checks
        mixed_vals = {"f_exp": 0.25, "tau_exp": 6.0, "lambda_NFW": 0.2}
        validated = MIXED_PROFILE_SPEC.validate(mixed_vals)
        assert validated == mixed_vals
        mixed_vec = MIXED_PROFILE_SPEC.to_vector(mixed_vals)
        assert mixed_vec.shape == (3,) and mixed_vec.dtype == jnp.float64
        npt.assert_allclose(mixed_vec, [0.25, 6.0, 0.2], rtol=1e-14)
        mixed_restored = MIXED_PROFILE_SPEC.from_vector(mixed_vec)
        assert set(mixed_restored.keys()) == {"f_exp", "tau_exp", "lambda_NFW"}
        npt.assert_allclose(
            MIXED_PROFILE_SPEC.to_vector(mixed_restored), mixed_vec, rtol=1e-14
        )

        # Out-of-bounds and unknown-key validation on MIXED_PROFILE_SPEC
        with pytest.raises(ValueError, match="outside bounds"):
            MIXED_PROFILE_SPEC.validate({**mixed_vals, "f_exp": 1.5})
        with pytest.raises(KeyError, match="Unknown parameter"):
            MIXED_PROFILE_SPEC.validate({**mixed_vals, "extra": 0.0})

    @pytest.mark.parametrize("ext", [".yaml", ".yml", ".json"])
    def test_profile_specs_yaml_json_config_roundtrip(
        self,
        tmp_path: Path,
        ext: str,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        payload = {
            "specs": {
                name: HALO_PROFILE_REGISTRY.get_spec(name).to_dict()
                for name in ("nfw", "exp", "mixed")
            },
            "defaults": {
                name: HALO_PROFILE_REGISTRY.get_spec(name).defaults()
                for name in ("nfw", "exp", "mixed")
            },
        }
        cfg_path = tmp_path / f"halo_profiles{ext}"
        save_config(payload, cfg_path)
        loaded = load_config(cfg_path)

        for name, expected_spec in (
            ("nfw", NFW_PROFILE_SPEC),
            ("exp", EXP_PROFILE_SPEC),
            ("mixed", MIXED_PROFILE_SPEC),
        ):
            reconstructed = ModelSpec.from_dict(loaded["specs"][name])
            assert reconstructed == expected_spec
            # Defaults loaded from disk evaluate identically to in-memory defaults
            u_disk = evaluate_profile(
                name, synthetic_grid, synthetic_structure, loaded["defaults"][name]
            )
            u_mem = evaluate_profile(name, synthetic_grid, synthetic_structure, None)
            npt.assert_allclose(u_disk, u_mem, rtol=1e-14, atol=1e-14)

    @pytest.mark.parametrize("name", ["nfw", "exp", "mixed"])
    def test_evaluate_profile_defaults_match_direct_callables(
        self,
        name: str,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        u_default = evaluate_profile(name, synthetic_grid, synthetic_structure)
        spec = HALO_PROFILE_REGISTRY.get_spec(name)
        u_explicit = evaluate_profile(
            name, synthetic_grid, synthetic_structure, spec.defaults()
        )
        direct_fn = HALO_PROFILE_REGISTRY.get(name)
        u_direct = direct_fn(synthetic_grid, synthetic_structure, spec.defaults())

        expected_shape = (synthetic_grid.Nk, synthetic_grid.NMh, synthetic_grid.Nz)
        assert u_default.shape == expected_shape
        assert u_default.dtype == jnp.float64
        assert np.all(np.isfinite(u_default))
        npt.assert_array_equal(u_default, u_explicit)
        npt.assert_array_equal(u_default, u_direct)

    def test_extensibility_custom_gas_profile_without_mutating_global_registry(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        global_before = list(HALO_PROFILE_REGISTRY.list_models())

        gnfw_spec = ModelSpec(
            name="dummy_gnfw_tsz",
            description="Dummy continuous gas pressure profile for tSZ extensibility test.",
            params=(
                ParamSpec("P0", default=8.403, bounds=(0.1, 50.0), units="", description="Amplitude"),
                ParamSpec("c500", default=1.177, bounds=(0.1, 10.0), units="", description="Concentration"),
                ParamSpec("beta", default=5.4905, bounds=(1.0, 10.0), units="", description="Outer slope"),
            ),
        )

        def dummy_gnfw_profile(
            grid: CosmologyGrid,
            structure: HaloStructure,
            params: dict,
        ) -> jax.Array:
            x = grid.k[:, None, None] * (structure.r_delta / params["c500"])
            return params["P0"] / jnp.power(1.0 + x * x, 0.5 * params["beta"])

        local_registry: ModelRegistry = ModelRegistry("halo_profile")
        for existing in HALO_PROFILE_REGISTRY.list_models():
            local_registry.register(
                existing,
                HALO_PROFILE_REGISTRY.get(existing),
                HALO_PROFILE_REGISTRY.get_spec(existing),
            )
        local_registry.register("dummy_gnfw_tsz", dummy_gnfw_profile, gnfw_spec)

        assert "dummy_gnfw_tsz" in local_registry
        assert local_registry.required_params("dummy_gnfw_tsz") == ("P0", "c500", "beta")

        # Validate & run via direct callable, evaluate_profile(..., registry=), and jax.jit
        params = gnfw_spec.validate(gnfw_spec.defaults())
        vec = gnfw_spec.to_vector(params)
        fn = local_registry.get("dummy_gnfw_tsz")
        u_eager = fn(synthetic_grid, synthetic_structure, params)
        u_eval_explicit = evaluate_profile(
            "dummy_gnfw_tsz",
            synthetic_grid,
            synthetic_structure,
            params,
            registry=local_registry,
        )
        u_eval_defaults = evaluate_profile(
            "dummy_gnfw_tsz",
            synthetic_grid,
            synthetic_structure,
            registry=local_registry,
        )
        u_jit = jax.jit(
            lambda v: evaluate_profile(
                "dummy_gnfw_tsz",
                synthetic_grid,
                synthetic_structure,
                gnfw_spec.from_vector(v),
                registry=local_registry,
            )
        )(vec)
        jit_eval_custom = jax.jit(
            evaluate_profile, static_argnames=("name", "registry")
        )
        u_jit_defaults = jit_eval_custom(
            "dummy_gnfw_tsz",
            synthetic_grid,
            synthetic_structure,
            None,
            registry=local_registry,
        )

        expected_shape = (synthetic_grid.Nk, synthetic_grid.NMh, synthetic_grid.Nz)
        for arr in (u_eval_explicit, u_eval_defaults, u_jit, u_jit_defaults):
            assert arr.shape == expected_shape
            assert arr.dtype == jnp.float64
            npt.assert_allclose(arr, u_eager, rtol=1e-14, atol=1e-14)

        # Global registry must remain untouched
        assert HALO_PROFILE_REGISTRY.list_models() == global_before
        assert "dummy_gnfw_tsz" not in HALO_PROFILE_REGISTRY
        with pytest.raises(KeyError, match="Unknown halo_profile model"):
            evaluate_profile("dummy_gnfw_tsz", synthetic_grid, synthetic_structure)


# ===========================================================================
# 5. jax.jit and jax.vmap Compatibility
# ===========================================================================


class TestJaxJitAndVmap:
    @pytest.mark.parametrize(
        "delta_h,delta_wrt,use_mean,halo_convention",
        [
            (200.0, "mean", False, "canonical"),
            (200.0, "crit", True, "canonical"),
            (200.0, "mean", False, "legacy_dopplercib"),
            (500.0, "crit", True, "legacy_dopplercib"),
        ],
    )
    def test_jit_compute_halo_structure(
        self,
        synthetic_grid: CosmologyGrid,
        delta_h: float,
        delta_wrt: str,
        use_mean: bool,
        halo_convention: str,
    ):
        jit_compute = jax.jit(
            compute_halo_structure,
            static_argnames=(
                "delta_h",
                "delta_wrt",
                "use_mean_concentration",
                "halo_convention",
            ),
        )
        if halo_convention == "legacy_dopplercib":
            with pytest.warns(UserWarning, match="legacy_dopplercib"):
                eager = compute_halo_structure(
                    synthetic_grid,
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean,
                    halo_convention=halo_convention,
                )
            with pytest.warns(UserWarning, match="legacy_dopplercib"):
                jitted = jit_compute(
                    synthetic_grid,
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean,
                    halo_convention=halo_convention,
                )
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                eager = compute_halo_structure(
                    synthetic_grid,
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean,
                    halo_convention=halo_convention,
                )
                jitted = jit_compute(
                    synthetic_grid,
                    delta_h=delta_h,
                    delta_wrt=delta_wrt,
                    use_mean_concentration=use_mean,
                    halo_convention=halo_convention,
                )
        assert jitted.delta_h == eager.delta_h
        assert jitted.delta_wrt == eager.delta_wrt
        assert jitted.use_mean_concentration == eager.use_mean_concentration
        assert jitted.halo_convention == eager.halo_convention
        for a, b in zip(
            jax.tree_util.tree_leaves(eager), jax.tree_util.tree_leaves(jitted)
        ):
            assert b.dtype == jnp.float64
            npt.assert_allclose(b, a, rtol=1e-14, atol=1e-14)

    def test_jit_profiles_and_evaluate_profile(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        k3 = synthetic_grid.k[:, None, None]
        c = synthetic_structure.c
        rs = synthetic_structure.r_s

        # Direct profile functions under jax.jit (canonical and legacy conventions)
        nfw_e = u_nfw(k3, c, rs, lambda_NFW=0.4)
        nfw_j = jax.jit(u_nfw)(k3, c, rs, 0.4)
        assert nfw_j.dtype == jnp.float64
        npt.assert_allclose(nfw_j, nfw_e, rtol=1e-14, atol=1e-14)

        nfw_leg_e = u_nfw(
            k3, c, rs, lambda_NFW=0.4, truncation_convention="legacy_fixed_c"
        )
        nfw_leg_j = jax.jit(u_nfw, static_argnames=("truncation_convention",))(
            k3, c, rs, 0.4, truncation_convention="legacy_fixed_c"
        )
        assert nfw_leg_j.dtype == jnp.float64
        npt.assert_allclose(nfw_leg_j, nfw_leg_e, rtol=1e-14, atol=1e-14)

        exp_e = u_exp(k3, rs, tau_exp=4.5)
        exp_j = jax.jit(u_exp)(k3, rs, 4.5)
        assert exp_j.dtype == jnp.float64
        npt.assert_allclose(exp_j, exp_e, rtol=1e-14, atol=1e-14)

        exp_leg_e = u_exp(k3, rs, tau_exp=4.5, exp_convention="legacy_density3d")
        exp_leg_j = jax.jit(u_exp, static_argnames=("exp_convention",))(
            k3, rs, 4.5, exp_convention="legacy_density3d"
        )
        assert exp_leg_j.dtype == jnp.float64
        npt.assert_allclose(exp_leg_j, exp_leg_e, rtol=1e-14, atol=1e-14)

        mix_e = u_mixed(k3, c, rs, f_exp=0.35, tau_exp=4.5, lambda_NFW=0.12)
        mix_j = jax.jit(
            lambda k, cc, r, f, t, lam: u_mixed(
                k, cc, r, f_exp=f, tau_exp=t, lambda_NFW=lam
            )
        )(k3, c, rs, 0.35, 4.5, 0.12)
        assert mix_j.dtype == jnp.float64
        npt.assert_allclose(mix_j, mix_e, rtol=1e-14, atol=1e-14)

        # evaluate_profile under jax.jit with static name (explicit params & params=None)
        jit_eval = jax.jit(evaluate_profile, static_argnames=("name",))
        expected_shape = (
            synthetic_grid.Nk,
            synthetic_grid.NMh,
            synthetic_grid.Nz,
        )
        for name in ("nfw", "exp", "mixed"):
            params = HALO_PROFILE_REGISTRY.get_spec(name).defaults()
            e_val = evaluate_profile(name, synthetic_grid, synthetic_structure, params)
            j_val = jit_eval(name, synthetic_grid, synthetic_structure, params)
            j_none_omitted = jit_eval(name, synthetic_grid, synthetic_structure)
            j_none_explicit = jit_eval(name, synthetic_grid, synthetic_structure, None)
            for arr in (j_val, j_none_omitted, j_none_explicit):
                assert arr.shape == expected_shape
                assert arr.dtype == jnp.float64
                npt.assert_allclose(arr, e_val, rtol=1e-14, atol=1e-14)

    def test_vmap_over_mixed_profile_parameter_batch(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        f_batch = jnp.array([0.0, 0.25, 0.6, 1.0], dtype=jnp.float64)
        tau_batch = jnp.array([1.0, 4.5, 8.0, 15.0], dtype=jnp.float64)
        lam_batch = jnp.array([0.05, 0.1, 0.5, 2.0], dtype=jnp.float64)
        n_batch = f_batch.shape[0]
        expected_shape = (
            n_batch,
            synthetic_grid.Nk,
            synthetic_grid.NMh,
            synthetic_grid.Nz,
        )

        # Reference element-by-element evaluation
        singles = jnp.stack(
            [
                evaluate_profile(
                    "mixed",
                    synthetic_grid,
                    synthetic_structure,
                    {
                        "f_exp": f_batch[i],
                        "tau_exp": tau_batch[i],
                        "lambda_NFW": lam_batch[i],
                    },
                )
                for i in range(n_batch)
            ],
            axis=0,
        )

        # 1) vmap over u_mixed directly
        k3 = synthetic_grid.k[:, None, None]
        vmap_u_mixed = jax.jit(
            jax.vmap(
                lambda f, t, lam: u_mixed(
                    k3,
                    synthetic_structure.c,
                    synthetic_structure.r_s,
                    f_exp=f,
                    tau_exp=t,
                    lambda_NFW=lam,
                )
            )
        )(f_batch, tau_batch, lam_batch)
        assert vmap_u_mixed.shape == expected_shape
        assert vmap_u_mixed.dtype == jnp.float64
        npt.assert_allclose(vmap_u_mixed, singles, rtol=1e-14, atol=1e-14)

        # 2) vmap over evaluate_profile with batched named-parameter dict
        params_batch = {
            "f_exp": f_batch,
            "tau_exp": tau_batch,
            "lambda_NFW": lam_batch,
        }
        vmap_eval = jax.jit(
            jax.vmap(
                lambda p: evaluate_profile(
                    "mixed", synthetic_grid, synthetic_structure, p
                )
            )
        )(params_batch)
        assert vmap_eval.shape == expected_shape
        assert vmap_eval.dtype == jnp.float64
        npt.assert_allclose(vmap_eval, singles, rtol=1e-14, atol=1e-14)

        # 3) vmap over packed (N_batch, 3) vector via MIXED_PROFILE_SPEC.from_vector
        theta_batch = jnp.stack([f_batch, tau_batch, lam_batch], axis=-1)
        vmap_vec = jax.jit(
            jax.vmap(
                lambda theta: evaluate_profile(
                    "mixed",
                    synthetic_grid,
                    synthetic_structure,
                    MIXED_PROFILE_SPEC.from_vector(theta),
                )
            )
        )(theta_batch)
        assert vmap_vec.shape == expected_shape
        assert vmap_vec.dtype == jnp.float64
        npt.assert_allclose(vmap_vec, singles, rtol=1e-14, atol=1e-14)

    def test_vmap_over_nfw_and_exp_parameter_batches(
        self,
        synthetic_grid: CosmologyGrid,
        synthetic_structure: HaloStructure,
    ):
        lam_batch = jnp.array([0.08, 0.5, 1.0, 3.0], dtype=jnp.float64)
        tau_batch = jnp.array([0.5, 2.5, 5.2, 20.0], dtype=jnp.float64)
        expected_shape = (
            4,
            synthetic_grid.Nk,
            synthetic_grid.NMh,
            synthetic_grid.Nz,
        )

        nfw_single = jnp.stack(
            [
                nfw_profile(
                    synthetic_grid, synthetic_structure, {"lambda_NFW": lam_batch[i]}
                )
                for i in range(4)
            ],
            axis=0,
        )
        nfw_vmap = jax.jit(
            jax.vmap(
                lambda lam: nfw_profile(
                    synthetic_grid, synthetic_structure, {"lambda_NFW": lam}
                )
            )
        )(lam_batch)
        assert nfw_vmap.shape == expected_shape
        assert nfw_vmap.dtype == jnp.float64
        npt.assert_allclose(nfw_vmap, nfw_single, rtol=1e-14, atol=1e-14)

        exp_single = jnp.stack(
            [
                exp_profile(
                    synthetic_grid, synthetic_structure, {"tau_exp": tau_batch[i]}
                )
                for i in range(4)
            ],
            axis=0,
        )
        exp_vmap = jax.jit(
            jax.vmap(
                lambda tau: exp_profile(
                    synthetic_grid, synthetic_structure, {"tau_exp": tau}
                )
            )
        )(tau_batch)
        assert exp_vmap.shape == expected_shape
        assert exp_vmap.dtype == jnp.float64
        npt.assert_allclose(exp_vmap, exp_single, rtol=1e-14, atol=1e-14)

    def test_jit_and_vmap_tophat_window_and_tinker10_bias(
        self, synthetic_grid: CosmologyGrid, synthetic_structure: HaloStructure
    ):
        rk_batch = jnp.array(
            [[0.0, 0.1, 0.5, 2.0], [-0.2, 0.49, 0.51, 10.0]], dtype=jnp.float64
        )
        w_e = tophat_window(rk_batch)
        w_j = jax.jit(tophat_window)(rk_batch)
        w_v = jax.jit(jax.vmap(tophat_window))(rk_batch)
        assert w_j.dtype == jnp.float64 and w_v.dtype == jnp.float64
        npt.assert_allclose(w_j, w_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(w_v, w_e, rtol=1e-14, atol=1e-14)

        nu = synthetic_structure.nu
        b_mean_e = tinker10_bias(nu, delta_h=200.0, delta_wrt="mean")
        b_mean_j = jax.jit(lambda x: tinker10_bias(x, delta_h=200.0, delta_wrt="mean"))(nu)
        b_mean_v = jax.jit(
            jax.vmap(lambda x: tinker10_bias(x, delta_h=200.0, delta_wrt="mean"))
        )(nu)
        npt.assert_allclose(b_mean_j, b_mean_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(b_mean_v, b_mean_e, rtol=1e-14, atol=1e-14)

        b_crit_e = tinker10_bias(
            nu, delta_h=200.0, delta_wrt="crit", Om_z=synthetic_grid.Om_z
        )
        b_crit_j = jax.jit(
            lambda x, om: tinker10_bias(x, delta_h=200.0, delta_wrt="crit", Om_z=om)
        )(nu, synthetic_grid.Om_z)
        b_crit_v_mass = jax.jit(
            jax.vmap(
                lambda x, om: tinker10_bias(
                    x, delta_h=200.0, delta_wrt="crit", Om_z=om
                ),
                in_axes=(0, None),
            )
        )(nu, synthetic_grid.Om_z)
        npt.assert_allclose(b_crit_j, b_crit_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(b_crit_v_mass, b_crit_e, rtol=1e-14, atol=1e-14)

        # vmap over batched (nu, Om_z) cosmologies for delta_wrt="crit"
        nu_batch = jnp.stack([0.8 * nu, nu, 1.3 * nu], axis=0)
        om_batch = jnp.stack(
            [
                jnp.clip(0.9 * synthetic_grid.Om_z, 0.05, 0.99),
                synthetic_grid.Om_z,
                jnp.clip(1.05 * synthetic_grid.Om_z, 0.05, 0.99),
            ],
            axis=0,
        )
        b_crit_batch_ref = jnp.stack(
            [
                tinker10_bias(
                    nu_batch[i], delta_h=200.0, delta_wrt="crit", Om_z=om_batch[i]
                )
                for i in range(3)
            ],
            axis=0,
        )
        b_crit_batch_vmap = jax.jit(
            jax.vmap(
                lambda x, om: tinker10_bias(
                    x, delta_h=200.0, delta_wrt="crit", Om_z=om
                ),
                in_axes=(0, 0),
            )
        )(nu_batch, om_batch)
        assert b_crit_batch_vmap.shape == (3, synthetic_grid.NMh, synthetic_grid.Nz)
        assert b_crit_batch_vmap.dtype == jnp.float64
        npt.assert_allclose(b_crit_batch_vmap, b_crit_batch_ref, rtol=1e-14, atol=1e-14)

    def test_phase2_eval_shape_compute_halo_structure(
        self, synthetic_grid: CosmologyGrid
    ):
        expected_shape = (synthetic_grid.NMh, synthetic_grid.Nz)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            abstract_default = jax.eval_shape(compute_halo_structure, synthetic_grid)
        assert isinstance(abstract_default, HaloStructure)
        assert abstract_default.delta_h == 200.0
        assert abstract_default.delta_wrt == "mean"
        assert abstract_default.use_mean_concentration is False
        assert abstract_default.halo_convention == "canonical"
        for leaf in jax.tree_util.tree_leaves(abstract_default):
            assert isinstance(leaf, jax.ShapeDtypeStruct)
            assert leaf.shape == expected_shape
            assert leaf.dtype == jnp.float64

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            abstract_custom = jax.eval_shape(
                lambda g: compute_halo_structure(
                    g,
                    delta_h=200.0,
                    delta_wrt="crit",
                    use_mean_concentration=True,
                    halo_convention="canonical",
                ),
                synthetic_grid,
            )
        assert isinstance(abstract_custom, HaloStructure)
        assert abstract_custom.delta_h == 200.0
        assert abstract_custom.delta_wrt == "crit"
        assert abstract_custom.use_mean_concentration is True
        assert abstract_custom.halo_convention == "canonical"
        for leaf in jax.tree_util.tree_leaves(abstract_custom):
            assert isinstance(leaf, jax.ShapeDtypeStruct)
            assert leaf.shape == expected_shape
            assert leaf.dtype == jnp.float64

        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            abstract_legacy = jax.eval_shape(
                lambda g: compute_halo_structure(
                    g,
                    delta_h=500.0,
                    delta_wrt="mean",
                    use_mean_concentration=False,
                    halo_convention="legacy_dopplercib",
                ),
                synthetic_grid,
            )
        assert isinstance(abstract_legacy, HaloStructure)
        assert abstract_legacy.delta_h == 500.0
        assert abstract_legacy.halo_convention == "legacy_dopplercib"
        for leaf in jax.tree_util.tree_leaves(abstract_legacy):
            assert isinstance(leaf, jax.ShapeDtypeStruct)
            assert leaf.shape == expected_shape
            assert leaf.dtype == jnp.float64

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"delta_wrt": "mean", "halo_convention": "canonical"},
            {"delta_wrt": "crit", "halo_convention": "canonical"},
            {"delta_wrt": "mean", "halo_convention": "legacy_dopplercib"},
        ],
    )
    def test_phase2_vmap_compute_halo_structure_over_batched_grid(
        self, kwargs: dict
    ):
        enable_x64()
        scales = (0.9, 1.0, 1.15)
        grids: list[CosmologyGrid] = []
        for s in scales:
            kw = _make_synthetic_grid_kwargs(use_little_h=False)
            kw["H0"] = kw["H0"] * s
            kw["Om0"] = kw["Om0"] * s
            kw["Om_z"] = np.clip(kw["Om_z"] * s, 0.1, 0.98)
            kw["rho_crit"] = kw["rho_crit"] * (s**2)
            kw["mean_density0"] = kw["mean_density0"] * (s**2)
            kw["pk_grid"] = kw["pk_grid"] * s
            grids.append(CosmologyGrid.from_arrays(**kw))

        batched_grid = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0), *grids
        )
        if kwargs["halo_convention"] == "legacy_dopplercib":
            with pytest.warns(UserWarning, match="legacy_dopplercib"):
                vmapped = jax.jit(
                    jax.vmap(lambda g: compute_halo_structure(g, **kwargs))
                )(batched_grid)
            with pytest.warns(UserWarning, match="legacy_dopplercib"):
                refs = [compute_halo_structure(g, **kwargs) for g in grids]
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                vmapped = jax.jit(
                    jax.vmap(lambda g: compute_halo_structure(g, **kwargs))
                )(batched_grid)
                refs = [compute_halo_structure(g, **kwargs) for g in grids]

        expected = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0), *refs
        )

        assert isinstance(vmapped, HaloStructure)
        assert vmapped.delta_wrt == kwargs["delta_wrt"]
        assert vmapped.halo_convention == kwargs["halo_convention"]
        expected_shape = (len(grids), grids[0].NMh, grids[0].Nz)
        for actual_leaf, ref_leaf in zip(
            jax.tree_util.tree_leaves(vmapped),
            jax.tree_util.tree_leaves(expected),
        ):
            assert actual_leaf.shape == expected_shape
            assert actual_leaf.dtype == jnp.float64
            npt.assert_allclose(actual_leaf, ref_leaf, rtol=1e-14, atol=1e-14)

    def test_phase2_compute_halo_structure_does_not_mutate_x64_config(
        self, synthetic_grid: CosmologyGrid
    ):
        assert bool(jax.config.jax_enable_x64) is True
        _ = compute_halo_structure(synthetic_grid)
        _ = HaloStructure.from_cosmology_grid(synthetic_grid)
        assert bool(jax.config.jax_enable_x64) is True

        # Run the jax_enable_x64=False non-mutation check in a clean subprocess
        # with fresh float32 leaves (toggling x64 mid-process on pre-existing
        # float64 leaves triggers MLIR verifier mismatches on JAX <= 0.10.2).
        script = textwrap.dedent(
            """\
            import warnings
            import jax
            import jax.numpy as jnp
            import numpy as np
            from galCIB.cosmology import CosmologyGrid
            from galCIB.halo import HaloStructure, compute_halo_structure

            jax.config.update("jax_enable_x64", False)
            assert bool(jax.config.jax_enable_x64) is False

            nz, nk, nm = 3, 6, 4
            z = np.linspace(0.2, 1.4, nz, dtype=np.float32)
            k = np.geomspace(1e-2, 10.0, nk, dtype=np.float32)
            mh = np.geomspace(1e11, 1e14, nm, dtype=np.float32)
            chi = (800.0 + 1800.0 * z).astype(np.float32)
            hz = (67.66 * np.sqrt(0.30966 * (1.0 + z) ** 3 + 0.69034)).astype(np.float32)
            pk_k = (5e3 * (k / 0.05) ** (-1.5)).astype(np.float32)
            pk_grid = (pk_k[:, None] / ((1.0 + z[None, :]) ** 2)).astype(np.float32)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                grid32 = CosmologyGrid.from_arrays(
                    z=z,
                    k=k,
                    Mh=mh,
                    chi=chi,
                    Hz=hz,
                    H0=np.float32(67.66),
                    Om0=np.float32(0.30966),
                    Ode0=np.float32(0.69034),
                    Ob_z=np.full(nz, 0.049, dtype=np.float32),
                    Om_z=np.linspace(0.45, 0.85, nz, dtype=np.float32),
                    rho_crit=np.linspace(1.5e11, 5.0e11, nz, dtype=np.float32),
                    mean_density0=np.float32(3.9e10),
                    pk_grid=pk_grid,
                    dlnpk_dlnk=np.linspace(0.8, -2.2, nk, dtype=np.float32),
                    hmf_grid=np.full((nm, nz), 1e-4, dtype=np.float32),
                    use_little_h=False,
                )
                assert all(
                    leaf.dtype == jnp.float32
                    for leaf in jax.tree_util.tree_leaves(grid32)
                )
                s1 = compute_halo_structure(grid32)
                s2 = HaloStructure.from_cosmology_grid(grid32)

            assert bool(jax.config.jax_enable_x64) is False
            assert s1.c.dtype == jnp.float32
            assert s2.c.dtype == jnp.float32
            """
        )
        env = os.environ.copy()
        env.update(
            {
                "JAX_PLATFORMS": "cpu",
                "JAX_ENABLE_X64": "0",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMBA_NUM_THREADS": "1",
                "XLA_FLAGS": (
                    "--xla_cpu_multi_thread_eigen=false "
                    "intra_op_parallelism_threads=1"
                ),
            }
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, (
            f"x64=False subprocess failed (rc={result.returncode}):\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


# ===========================================================================
# 6. Broadcasting & Shape Contracts
# ===========================================================================


class TestBroadcastingAndShapeContracts:
    @pytest.mark.parametrize("shape", [(), (5,), (2, 3), (2, 3, 4)])
    def test_tophat_window_shapes_and_float64_promotion(self, shape: tuple[int, ...]):
        size = int(np.prod(shape)) or 1
        vals = np.linspace(-2.0, 5.0, size, dtype=np.float32).reshape(shape)
        out = tophat_window(jnp.asarray(vals))
        assert out.shape == shape
        assert out.dtype == jnp.float64
        assert np.all(np.isfinite(out))

    def test_u_nfw_broadcasting_shapes_and_float64_promotion(self):
        # 0D scalars (including k=0 small-cq branch and large-cq branch)
        for k_val in (0.0, 0.01, 5.0):
            u0 = u_nfw(
                jnp.asarray(k_val, dtype=jnp.float32),
                jnp.asarray(5.0, dtype=jnp.float32),
                jnp.asarray(0.2, dtype=jnp.float32),
                lambda_NFW=jnp.asarray(1.0, dtype=jnp.float32),
            )
            assert u0.shape == ()
            assert u0.dtype == jnp.float64
            assert np.isfinite(float(u0))

        # 1D k with scalar c, r_s
        k_1d = jnp.array([0.0, 1e-2, 0.5, 5.0], dtype=jnp.float64)
        u1 = u_nfw(k_1d, 6.0, 0.15)
        assert u1.shape == (4,) and u1.dtype == jnp.float64

        # 2D broadcast: (Nk, 1) + (1, NMh) -> (Nk, NMh)
        c_row = jnp.array([[4.0, 6.0, 8.0]], dtype=jnp.float64)
        rs_row = jnp.array([[0.3, 0.2, 0.1]], dtype=jnp.float64)
        u2 = u_nfw(k_1d[:, None], c_row, rs_row)
        assert u2.shape == (4, 3) and u2.dtype == jnp.float64

        # 3D canonical grid: (Nk, 1, 1) + (NMh, Nz) -> (Nk, NMh, Nz)
        c_2d = jnp.full((3, 2), 5.5, dtype=jnp.float64)
        rs_2d = jnp.full((3, 2), 0.18, dtype=jnp.float64)
        u3 = u_nfw(k_1d[:, None, None], c_2d, rs_2d, lambda_NFW=0.5)
        assert u3.shape == (4, 3, 2) and u3.dtype == jnp.float64

        # Broadcastable array lambda_NFW of shape (1, NMh, 1)
        lam_m = jnp.array([0.2, 0.5, 1.0], dtype=jnp.float64)[None, :, None]
        u3_lam = u_nfw(k_1d[:, None, None], c_2d, rs_2d, lambda_NFW=lam_m)
        assert u3_lam.shape == (4, 3, 2) and u3_lam.dtype == jnp.float64
        for m in range(3):
            npt.assert_allclose(
                u3_lam[:, m, :],
                u_nfw(k_1d[:, None], c_2d[m], rs_2d[m], float(lam_m[0, m, 0])),
                rtol=1e-14,
            )

    def test_u_exp_broadcasting_shapes_and_float64_promotion(self):
        # 0D scalars with float32 inputs
        u0 = u_exp(
            jnp.asarray(0.5, dtype=jnp.float32),
            jnp.asarray(0.2, dtype=jnp.float32),
            jnp.asarray(4.0, dtype=jnp.float32),
        )
        assert u0.shape == () and u0.dtype == jnp.float64

        # 1D
        k_1d = jnp.array([0.0, 0.1, 1.0, 10.0], dtype=jnp.float64)
        u1 = u_exp(k_1d, 0.2, 5.0)
        assert u1.shape == (4,) and u1.dtype == jnp.float64

        # 2D
        rs_row = jnp.array([[0.3, 0.2, 0.1]], dtype=jnp.float64)
        u2 = u_exp(k_1d[:, None], rs_row, 5.0)
        assert u2.shape == (4, 3) and u2.dtype == jnp.float64

        # 3D (Nk, 1, 1) + (NMh, Nz) + (1, NMh, 1)
        rs_2d = jnp.full((3, 2), 0.18, dtype=jnp.float64)
        tau_m = jnp.array([2.0, 5.0, 8.0], dtype=jnp.float64)[None, :, None]
        u3 = u_exp(k_1d[:, None, None], rs_2d, tau_m)
        assert u3.shape == (4, 3, 2) and u3.dtype == jnp.float64
        assert np.all(np.isfinite(u3))

    def test_u_mixed_broadcasting_shapes_and_float64_promotion(self):
        # 0D scalars with float32 inputs
        u0 = u_mixed(
            jnp.asarray(0.5, dtype=jnp.float32),
            jnp.asarray(5.0, dtype=jnp.float32),
            jnp.asarray(0.2, dtype=jnp.float32),
            f_exp=jnp.asarray(0.3, dtype=jnp.float32),
            tau_exp=jnp.asarray(4.0, dtype=jnp.float32),
            lambda_NFW=jnp.asarray(0.2, dtype=jnp.float32),
        )
        assert u0.shape == () and u0.dtype == jnp.float64

        # 1D
        k_1d = jnp.array([0.0, 0.05, 0.5, 5.0], dtype=jnp.float64)
        u1 = u_mixed(k_1d, 5.0, 0.2, f_exp=0.3, tau_exp=5.0, lambda_NFW=0.1)
        assert u1.shape == (4,) and u1.dtype == jnp.float64

        # 2D
        c_row = jnp.array([[4.0, 6.0, 8.0]], dtype=jnp.float64)
        rs_row = jnp.array([[0.3, 0.2, 0.1]], dtype=jnp.float64)
        u2 = u_mixed(k_1d[:, None], c_row, rs_row, f_exp=0.3, tau_exp=5.0, lambda_NFW=0.1)
        assert u2.shape == (4, 3) and u2.dtype == jnp.float64

        # 3D (Nk, 1, 1) + (NMh, Nz)
        c_2d = jnp.full((3, 2), 5.5, dtype=jnp.float64)
        rs_2d = jnp.full((3, 2), 0.18, dtype=jnp.float64)
        u3 = u_mixed(
            k_1d[:, None, None],
            c_2d,
            rs_2d,
            f_exp=0.3,
            tau_exp=5.0,
            lambda_NFW=0.1,
        )
        assert u3.shape == (4, 3, 2) and u3.dtype == jnp.float64

    def test_tinker10_bias_shape_broadcasting(self):
        # delta_wrt="mean": arbitrary shapes
        for shape in ((), (4,), (3, 2), (2, 3, 2)):
            nu = jnp.full(shape, 1.5, dtype=jnp.float32)
            b = tinker10_bias(nu, delta_wrt="mean")
            assert b.shape == shape
            assert b.dtype == jnp.float64

        # delta_wrt="crit": 2D nu (NMh, Nz) + 1D Om_z (Nz,) -> (NMh, Nz)
        nu_2d = jnp.full((4, 3), 1.5, dtype=jnp.float64)
        om_1d = jnp.array([0.4, 0.6, 0.8], dtype=jnp.float64)
        b_2d = tinker10_bias(nu_2d, delta_wrt="crit", Om_z=om_1d)
        assert b_2d.shape == (4, 3) and b_2d.dtype == jnp.float64

        # delta_wrt="crit": 1D nu (Nz,) + 1D Om_z (Nz,) -> (Nz,)
        b_1d = tinker10_bias(nu_2d[0], delta_wrt="crit", Om_z=om_1d)
        assert b_1d.shape == (3,) and b_1d.dtype == jnp.float64
        npt.assert_allclose(b_2d[0], b_1d, rtol=1e-14)
