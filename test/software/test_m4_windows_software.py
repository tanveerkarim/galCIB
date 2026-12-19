"""Software unit tests for Milestone 4, Unit 1: radial windows & survey containers.

Covers:
1. ``Cosmology.z_star`` / ``chi_star`` and ``CosmologyGrid.chi_star`` /
   ``chi_star_mpc`` (pytree leaves, ``from_arrays``, ``from_cosmology``,
   ``with_overrides`` unit transitions, validation, ``jit`` / ``vmap``).
2. ``tail_simpson_weights`` (shape, dtype, upper-triangular & boundary rows,
   validation, ``jit`` / ``vmap`` / ``eval_shape``).
3. ``mag_alpha_from_s`` / ``mag_s_from_alpha`` roundtrips and dtypes.
4. ``normalize_pz``, ``galaxy_window``, ``magnification_window``, ``cib_window``,
   ``cib_geometric_window``, and ``cmb_lensing_window`` (shapes, dtypes,
   broadcasting, validation, ``jit`` / ``vmap`` / ``eval_shape``).
5. ``GalaxyWindows``, ``GalaxySurvey`` (``from_grid``, ``from_table``,
   ``windows``), and ``galaxy_windows`` (modes, overrides, errors, pytree,
   ``jit`` / ``vmap`` / ``eval_shape``).
6. Top-level and subpackage public exports.
7. AST & regex hygiene checks on ``src/galCIB/tracers/``.
"""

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
from galCIB import numerics, tracers
from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.numerics.quadrature import simpson_integrate, tail_simpson_weights
from galCIB.tracers import (
    GalaxySurvey,
    GalaxyWindows,
    cib_geometric_window,
    cib_window,
    cmb_lensing_window,
    galaxy_window,
    galaxy_windows,
    mag_alpha_from_s,
    mag_s_from_alpha,
    magnification_window,
    normalize_pz,
)

# ---------------------------------------------------------------------------
# Reusable module-level JIT / vmap callables
# ---------------------------------------------------------------------------

_JIT_TAIL_SIMPSON = jax.jit(tail_simpson_weights)
_VMAP_TAIL_SIMPSON = jax.jit(jax.vmap(tail_simpson_weights))

_JIT_NORMALIZE_PZ = jax.jit(normalize_pz)
_JIT_GALAXY_WIN = jax.jit(galaxy_window, static_argnames=("normalize",))
_JIT_MAG_WIN_ALPHA = jax.jit(
    lambda g, nz, a: magnification_window(g, nz, mag_alpha=a, normalize=True)
)
_JIT_MAG_WIN_S = jax.jit(
    lambda g, nz, s: magnification_window(g, nz, mag_s=s, normalize=True)
)
_JIT_MAG_WIN_RAW = jax.jit(
    lambda g, nz, a, normalize: magnification_window(
        g, nz, mag_alpha=a, normalize=normalize
    ),
    static_argnames=("normalize",),
)
_JIT_CIB_WIN = jax.jit(cib_window)
_JIT_CIB_GEOM_WIN = jax.jit(cib_geometric_window)
_JIT_CMB_LENSING_WIN = jax.jit(cmb_lensing_window)
_JIT_GALAXY_WINDOWS = jax.jit(galaxy_windows, static_argnames=("normalize",))
_JIT_SURVEY_WINDOWS_ALPHA = jax.jit(
    lambda g, s, a: s.windows(g, mag_alpha=a, normalize=False)
)


# ---------------------------------------------------------------------------
# Local helpers (zero CAMB overhead)
# ---------------------------------------------------------------------------


def _grid_kwargs(grid: CosmologyGrid, **overrides) -> dict:
    kw = dict(
        z=grid.z,
        k=grid.k,
        Mh=grid.Mh,
        chi=grid.chi,
        Hz=grid.Hz,
        H0=grid.H0,
        Om0=grid.Om0,
        Ode0=grid.Ode0,
        Ob_z=grid.Ob_z,
        Om_z=grid.Om_z,
        Ocb0=grid.Ocb0,
        Ocb_z=grid.Ocb_z,
        Onu0=grid.Onu0,
        Onu_z=grid.Onu_z,
        mnu=grid.mnu,
        rho_crit=grid.rho_crit,
        mean_density0=grid.mean_density0,
        mean_cb_density0=grid.mean_cb_density0,
        pk_grid=grid.pk_grid,
        pk_cb_grid=grid.pk_cb_grid,
        dlnpk_dlnk=grid.dlnpk_dlnk,
        hmf_grid=grid.hmf_grid,
        use_little_h=grid.use_little_h,
        c_km_s=grid.c_km_s,
        chi_star=grid.chi_star,
        Ok0=grid.Ok0,
    )
    kw.update(overrides)
    return kw


def _synth_nz(grid: CosmologyGrid) -> jnp.ndarray:
    z = grid.z
    return jnp.exp(-0.5 * ((z - 1.2) / 0.4) ** 2)


def _h_converted_fields(grid: CosmologyGrid, *, to_little_h: bool, H0: float | None = None) -> dict:
    h_eff = (float(grid.H0) if H0 is None else H0) / 100.0
    factor = h_eff if to_little_h else 1.0 / float(grid.h)
    out = dict(
        use_little_h=to_little_h,
        k=grid.k / factor,
        Mh=grid.Mh * factor,
        chi=grid.chi * factor,
        pk_grid=grid.pk_grid * (factor**3),
        pk_cb_grid=grid.pk_cb_grid * (factor**3),
        hmf_grid=grid.hmf_grid / (factor**3),
    )
    if H0 is not None:
        out["H0"] = H0
    return out


# ===========================================================================
# 1. Cosmology.z_star / chi_star and CosmologyGrid.chi_star / chi_star_mpc
# ===========================================================================


class TestChiStarContract:
    def test_from_arrays_none_vs_populated_pytree_leaves(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        g_none = CosmologyGrid.from_arrays(**_grid_kwargs(synthetic_grid, chi_star=None))
        children_none, aux_none = g_none.tree_flatten()
        leaves_none = jax.tree_util.tree_leaves(g_none)
        assert g_none.chi_star is None
        assert g_none.chi_star_mpc is None
        assert len(children_none) == 30
        assert children_none[29] is None
        assert len(leaves_none) == 29

        g_none_rt = CosmologyGrid.tree_unflatten(aux_none, children_none)
        assert g_none_rt.chi_star is None
        assert g_none_rt.chi_star_mpc is None

        cs_val = 13870.5
        g_pop = CosmologyGrid.from_arrays(**_grid_kwargs(synthetic_grid, chi_star=cs_val))
        children_pop, aux_pop = g_pop.tree_flatten()
        leaves_pop = jax.tree_util.tree_leaves(g_pop)
        assert len(children_pop) == 30
        assert len(leaves_pop) == 30
        assert g_pop.chi_star is not None
        assert g_pop.chi_star.shape == ()
        assert g_pop.chi_star.dtype == jnp.float64
        np.testing.assert_allclose(float(g_pop.chi_star), cs_val, rtol=0.0, atol=0.0)
        assert g_pop.chi_star_mpc is not None
        assert g_pop.chi_star_mpc.dtype == jnp.float64
        np.testing.assert_allclose(float(g_pop.chi_star_mpc), cs_val, rtol=0.0, atol=0.0)

        g_pop_rt = CosmologyGrid.tree_unflatten(aux_pop, children_pop)
        assert g_pop_rt.chi_star is not None
        np.testing.assert_allclose(float(g_pop_rt.chi_star), cs_val, rtol=0.0, atol=0.0)

    def test_chi_star_mpc_divides_by_h_on_little_h_grid(
        self, synthetic_grid_h: CosmologyGrid
    ) -> None:
        h = float(synthetic_grid_h.h)
        cs_phys = 13870.5
        cs_h = cs_phys * h
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
            g_h = CosmologyGrid.from_arrays(**_grid_kwargs(synthetic_grid_h, chi_star=cs_h))
        assert g_h.chi_star is not None and g_h.chi_star.dtype == jnp.float64
        assert g_h.chi_star_mpc is not None and g_h.chi_star_mpc.dtype == jnp.float64
        np.testing.assert_allclose(float(g_h.chi_star_mpc), cs_phys, rtol=1e-14, atol=0.0)

    def test_from_cosmology_populates_chi_star(
        self,
        camb_cosmo_mnu: Cosmology,
        camb_grid_mnu: CosmologyGrid,
        camb_grid_mnu_h: CosmologyGrid,
    ) -> None:
        assert isinstance(camb_cosmo_mnu.z_star, float)
        assert isinstance(camb_cosmo_mnu.chi_star, float)
        assert camb_cosmo_mnu.z_star > 1000.0
        assert camb_cosmo_mnu.chi_star > 10000.0

        g = CosmologyGrid.from_cosmology(camb_cosmo_mnu)
        assert g.chi_star is not None
        assert g.chi_star.shape == ()
        assert g.chi_star.dtype == jnp.float64
        np.testing.assert_allclose(float(g.chi_star), camb_cosmo_mnu.chi_star, rtol=1e-14)
        np.testing.assert_allclose(float(camb_grid_mnu.chi_star), camb_cosmo_mnu.chi_star, rtol=1e-14)
        assert g.chi_star_mpc is not None
        np.testing.assert_allclose(float(g.chi_star_mpc), camb_cosmo_mnu.chi_star, rtol=1e-14)

        # Little-h CAMB fixture built via Cosmology(..., use_little_h=True).to_jax_grid()
        assert camb_grid_mnu_h.use_little_h is True
        assert camb_grid_mnu_h.chi_star is not None
        assert camb_grid_mnu_h.chi_star.dtype == jnp.float64
        h = float(camb_cosmo_mnu.h)
        np.testing.assert_allclose(
            float(camb_grid_mnu_h.chi_star), camb_cosmo_mnu.chi_star * h, rtol=1e-13
        )
        assert camb_grid_mnu_h.chi_star_mpc is not None
        np.testing.assert_allclose(
            float(camb_grid_mnu_h.chi_star_mpc), camb_cosmo_mnu.chi_star, rtol=1e-13
        )

    def test_with_overrides_preserve_override_and_unit_transitions(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        cs_phys = 13900.0
        h_old = float(synthetic_grid.h)
        g = synthetic_grid.with_overrides(chi_star=cs_phys)
        assert g.chi_star is not None
        np.testing.assert_allclose(float(g.chi_star), cs_phys, rtol=0.0, atol=0.0)

        # Preserves chi_star on unrelated override
        g_pres = g.with_overrides(mnu=0.0)
        assert g_pres.chi_star is not None
        np.testing.assert_allclose(float(g_pres.chi_star), cs_phys, rtol=0.0, atol=0.0)

        # Explicit override replaces chi_star
        g_ovr = g.with_overrides(chi_star=14100.0)
        assert g_ovr.chi_star is not None
        np.testing.assert_allclose(float(g_ovr.chi_star), 14100.0, rtol=0.0, atol=0.0)

        # False -> True without H0 override
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
            g_h = g.with_overrides(**_h_converted_fields(g, to_little_h=True))
        assert g_h.use_little_h is True
        np.testing.assert_allclose(float(g_h.chi_star), cs_phys * h_old, rtol=1e-14)
        np.testing.assert_allclose(float(g_h.chi_star_mpc), cs_phys, rtol=1e-14)

        # False -> True WITH H0 override
        H0_new = 70.0
        h_new = H0_new / 100.0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
            g_h_new = g.with_overrides(**_h_converted_fields(g, to_little_h=True, H0=H0_new))
        np.testing.assert_allclose(float(g_h_new.chi_star), cs_phys * h_new, rtol=1e-14)
        np.testing.assert_allclose(float(g_h_new.chi_star_mpc), cs_phys, rtol=1e-14)

        # True -> False without H0 override
        g_back = g_h.with_overrides(**_h_converted_fields(g_h, to_little_h=False))
        assert g_back.use_little_h is False
        np.testing.assert_allclose(float(g_back.chi_star), cs_phys, rtol=1e-14)
        np.testing.assert_allclose(float(g_back.chi_star_mpc), cs_phys, rtol=1e-14)

        # True -> False WITH H0 override (divides by old self.h)
        g_back_new = g_h.with_overrides(**_h_converted_fields(g_h, to_little_h=False, H0=72.0))
        assert g_back_new.use_little_h is False
        np.testing.assert_allclose(float(g_back_new.chi_star), cs_phys, rtol=1e-14)
        np.testing.assert_allclose(float(g_back_new.chi_star_mpc), cs_phys, rtol=1e-14)

        # Explicit chi_star overrides automatic unit conversion
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
            g_h_exp = g.with_overrides(
                **_h_converted_fields(g, to_little_h=True), chi_star=9500.0
            )
        np.testing.assert_allclose(float(g_h_exp.chi_star), 9500.0, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            float(g_h_exp.chi_star_mpc), 9500.0 / h_old, rtol=1e-14, atol=0.0
        )

        # Explicit chi_star override directly on an already little-h grid
        g_h_direct = g_h.with_overrides(chi_star=9800.0)
        assert g_h_direct.use_little_h is True
        np.testing.assert_allclose(float(g_h_direct.chi_star), 9800.0, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            float(g_h_direct.chi_star_mpc), 9800.0 / float(g_h.h), rtol=1e-14, atol=0.0
        )

        # chi_star=None stays None across unit transitions
        g_none = synthetic_grid.with_overrides(chi_star=None)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
            g_none_h = g_none.with_overrides(**_h_converted_fields(g_none, to_little_h=True))
        assert g_none_h.chi_star is None
        assert g_none_h.chi_star_mpc is None

    @pytest.mark.parametrize(
        "bad_val",
        [
            jnp.array([13800.0, 13900.0]),
            jnp.array([[13800.0]]),
            0.0,
            -100.0,
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
    )
    def test_chi_star_validation_errors(
        self, synthetic_grid: CosmologyGrid, bad_val
    ) -> None:
        with pytest.raises(ValueError, match="chi_star"):
            synthetic_grid.with_overrides(chi_star=bad_val)

    def test_chi_star_tree_map_jit_and_vmap(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        g = synthetic_grid.with_overrides(chi_star=13800.0)
        g_scaled = jax.tree_util.tree_map(lambda x: x * 1.0, g)
        assert g_scaled.chi_star is not None
        np.testing.assert_allclose(float(g_scaled.chi_star), 13800.0, rtol=0.0, atol=0.0)

        fn = jax.jit(lambda gr: gr.chi_star_mpc)
        np.testing.assert_allclose(float(fn(g)), 13800.0, rtol=0.0, atol=0.0)

        cs_batch = jnp.array([12000.0, 13500.0, 15000.0], dtype=jnp.float64)
        vmapped = jax.vmap(
            lambda cs: g.with_overrides(chi_star=cs).chi_star_mpc
        )(cs_batch)
        assert vmapped.shape == (3,)
        assert vmapped.dtype == jnp.float64
        np.testing.assert_allclose(vmapped, cs_batch, rtol=1e-15, atol=0.0)

        # vmap over chi_star inside cmb_lensing_window
        w_batch = jax.vmap(lambda cs: cmb_lensing_window(g, chi_star=cs))(cs_batch)
        assert w_batch.shape == (3, g.Nz)
        assert w_batch.dtype == jnp.float64
        for i in range(3):
            np.testing.assert_allclose(
                w_batch[i], cmb_lensing_window(g, chi_star=cs_batch[i]), rtol=1e-14
            )


# ===========================================================================
# 2. tail_simpson_weights
# ===========================================================================


class TestTailSimpsonWeights:
    @pytest.mark.parametrize(
        "x",
        [
            jnp.array([0.0, 1.5], dtype=jnp.float64),
            jnp.linspace(0.0, 2.0, 3, dtype=jnp.float64),
            jnp.linspace(0.0, 2.0, 4, dtype=jnp.float64),
            jnp.array([0.0, 0.1, 0.35, 0.9, 1.7, 2.5, 4.0], dtype=jnp.float64),
            jnp.array([0.0, 0.1, 0.35, 0.9, 1.7, 2.5, 3.3, 4.0], dtype=jnp.float64),
        ],
    )
    def test_shape_dtype_and_structure(self, x: jnp.ndarray) -> None:
        n = x.shape[0]
        w = tail_simpson_weights(x)
        assert w.shape == (n, n)
        assert w.dtype == jnp.float64
        # Strictly below diagonal == exact 0
        np.testing.assert_array_equal(w[jnp.tril_indices(n, k=-1)], 0.0)
        # Last row all zeros
        np.testing.assert_array_equal(w[n - 1, :], 0.0)
        # Row N-2 exact trapezoid
        h_last = float(x[n - 1] - x[n - 2])
        expected_penult = np.zeros(n, dtype=np.float64)
        expected_penult[n - 2] = 0.5 * h_last
        expected_penult[n - 1] = 0.5 * h_last
        np.testing.assert_allclose(w[n - 2, :], expected_penult, rtol=1e-15, atol=0.0)

    @pytest.mark.parametrize(
        "bad_x",
        [
            jnp.array(1.0),
            jnp.ones((2, 3)),
            jnp.array([]),
            jnp.array([1.0]),
            jnp.array([0.0, float("nan"), 2.0]),
            jnp.array([0.0, 1.0, float("inf")]),
            jnp.array([0.0, 1.0, 1.0, 2.0]),
            jnp.array([0.0, 2.0, 1.0, 3.0]),
            jnp.array([3.0, 2.0, 1.0]),
        ],
    )
    def test_validation_errors(self, bad_x: jnp.ndarray) -> None:
        with pytest.raises(ValueError):
            tail_simpson_weights(bad_x)

    def test_jit_vmap_and_eval_shape(self) -> None:
        x = jnp.linspace(0.1, 3.0, 7, dtype=jnp.float64)
        eager = tail_simpson_weights(x)
        jitted = _JIT_TAIL_SIMPSON(x)
        np.testing.assert_allclose(jitted, eager, rtol=1e-13, atol=0.0)

        spec = jax.eval_shape(tail_simpson_weights, x)
        assert spec.shape == (7, 7)
        assert spec.dtype == jnp.float64

        batch = jnp.stack([x, 1.5 * x, 0.5 + 2.0 * x], axis=0)
        vmapped = _VMAP_TAIL_SIMPSON(batch)
        assert vmapped.shape == (3, 7, 7)
        assert vmapped.dtype == jnp.float64
        for i in range(3):
            np.testing.assert_allclose(vmapped[i], tail_simpson_weights(batch[i]), rtol=1e-13)


# ===========================================================================
# 3. mag_alpha_from_s and mag_s_from_alpha
# ===========================================================================


class TestMagSlopeConversions:
    @pytest.mark.parametrize(
        "val",
        [0.0, 0.4, 1.25, jnp.array(0.6, dtype=jnp.float64), jnp.array([0.0, 0.4, 0.8, 1.2], dtype=jnp.float64)],
    )
    def test_roundtrip_and_dtype(self, val) -> None:
        alpha = mag_alpha_from_s(val)
        s_back = mag_s_from_alpha(alpha)
        assert alpha.dtype == jnp.float64
        assert s_back.dtype == jnp.float64
        assert alpha.shape == jnp.asarray(val).shape
        np.testing.assert_allclose(alpha, 2.5 * jnp.asarray(val, dtype=jnp.float64), rtol=1e-15)
        np.testing.assert_allclose(s_back, jnp.asarray(val, dtype=jnp.float64), rtol=1e-15, atol=1e-15)


# ===========================================================================
# 4. Individual radial window functions
# ===========================================================================


class TestRadialWindows:
    def test_normalize_pz_shape_dtype_and_errors(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        pz = normalize_pz(synthetic_grid, nz)
        assert pz.shape == (synthetic_grid.Nz,)
        assert pz.dtype == jnp.float64
        np.testing.assert_allclose(
            float(simpson_integrate(pz, synthetic_grid.w_z, axis=0)), 1.0, rtol=1e-14
        )
        np.testing.assert_allclose(_JIT_NORMALIZE_PZ(synthetic_grid, nz), pz, rtol=1e-13)

        spec = jax.eval_shape(normalize_pz, synthetic_grid, nz)
        assert spec.shape == (synthetic_grid.Nz,)
        assert spec.dtype == jnp.float64

        with pytest.raises(ValueError, match="1D"):
            normalize_pz(synthetic_grid, jnp.ones((synthetic_grid.Nz, 2)))
        with pytest.raises(ValueError, match="non-negative"):
            normalize_pz(synthetic_grid, nz.at[0].set(-1.0))
        with pytest.raises(ValueError, match="non-negative"):
            normalize_pz(synthetic_grid, nz.at[0].set(jnp.nan))
        with pytest.raises(ValueError, match="non-negative"):
            normalize_pz(synthetic_grid, nz.at[0].set(jnp.inf))
        with pytest.raises(ValueError, match="positive finite integral"):
            normalize_pz(synthetic_grid, jnp.zeros((synthetic_grid.Nz,)))

    def test_galaxy_window_shape_dtype_jit_vmap_and_errors(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        wg = galaxy_window(synthetic_grid, nz)
        wg_un = galaxy_window(synthetic_grid, nz, normalize=False)
        assert wg.shape == (synthetic_grid.Nz,)
        assert wg.dtype == jnp.float64
        assert wg_un.dtype == jnp.float64

        np.testing.assert_allclose(_JIT_GALAXY_WIN(synthetic_grid, nz, normalize=True), wg, rtol=1e-13)
        np.testing.assert_allclose(_JIT_GALAXY_WIN(synthetic_grid, nz, normalize=False), wg_un, rtol=1e-13)

        spec = jax.eval_shape(lambda g, n: galaxy_window(g, n, normalize=True), synthetic_grid, nz)
        assert spec.shape == (synthetic_grid.Nz,)
        assert spec.dtype == jnp.float64

        nz_batch = jnp.stack([nz, nz**1.5, jnp.ones_like(nz)], axis=0)
        wg_batch = jax.vmap(lambda n: galaxy_window(synthetic_grid, n))(nz_batch)
        assert wg_batch.shape == (3, synthetic_grid.Nz)
        assert wg_batch.dtype == jnp.float64
        for i in range(3):
            np.testing.assert_allclose(wg_batch[i], galaxy_window(synthetic_grid, nz_batch[i]), rtol=1e-13)

        with pytest.raises(TypeError, match="bool"):
            galaxy_window(synthetic_grid, nz, normalize=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            galaxy_window(synthetic_grid, jnp.ones((synthetic_grid.Nz - 1,)))
        with pytest.raises(ValueError):
            galaxy_window(synthetic_grid, -nz)

    def test_magnification_window_scalar_1d_jit_vmap_and_errors(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        wmu_a = magnification_window(synthetic_grid, nz, mag_alpha=1.5)
        wmu_s = magnification_window(synthetic_grid, nz, mag_s=0.6)
        wmu_vec = magnification_window(
            synthetic_grid, nz, mag_alpha=jnp.full((synthetic_grid.Nz,), 1.5)
        )
        assert wmu_a.shape == (synthetic_grid.Nz,)
        assert wmu_a.dtype == jnp.float64
        np.testing.assert_allclose(wmu_a, wmu_s, rtol=1e-14)
        np.testing.assert_allclose(wmu_a, wmu_vec, rtol=1e-14)
        np.testing.assert_allclose(_JIT_MAG_WIN_ALPHA(synthetic_grid, nz, 1.5), wmu_a, rtol=1e-14)
        np.testing.assert_allclose(_JIT_MAG_WIN_S(synthetic_grid, nz, 0.6), wmu_s, rtol=1e-14)

        wmu_un = magnification_window(synthetic_grid, nz, mag_alpha=1.5, normalize=False)
        np.testing.assert_allclose(
            _JIT_MAG_WIN_RAW(synthetic_grid, nz, 1.5, False), wmu_un, rtol=1e-14
        )

        spec = jax.eval_shape(
            lambda g, n, a: magnification_window(g, n, mag_alpha=a), synthetic_grid, nz, 1.5
        )
        assert spec.shape == (synthetic_grid.Nz,)
        assert spec.dtype == jnp.float64

        alphas = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float64)
        w_batch = jax.vmap(lambda a: magnification_window(synthetic_grid, nz, mag_alpha=a))(alphas)
        assert w_batch.shape == (3, synthetic_grid.Nz)
        assert w_batch.dtype == jnp.float64
        for i in range(3):
            np.testing.assert_allclose(
                w_batch[i], magnification_window(synthetic_grid, nz, mag_alpha=alphas[i]), rtol=1e-14
            )

        # vmap over batched 1D mag_alpha(z) of shape (B, Nz)
        z_norm = (synthetic_grid.z - synthetic_grid.z[0]) / (
            synthetic_grid.z[-1] - synthetic_grid.z[0]
        )
        alpha_z_batch = jnp.stack(
            [0.5 + 0.4 * z_norm, 1.2 - 0.3 * z_norm, 2.0 + 0.1 * z_norm**2], axis=0
        )
        wz_batch = jax.vmap(
            lambda az: magnification_window(synthetic_grid, nz, mag_alpha=az)
        )(alpha_z_batch)
        assert wz_batch.shape == (3, synthetic_grid.Nz)
        assert wz_batch.dtype == jnp.float64
        for i in range(3):
            np.testing.assert_allclose(
                wz_batch[i],
                magnification_window(synthetic_grid, nz, mag_alpha=alpha_z_batch[i]),
                rtol=1e-14,
            )

        with pytest.raises(TypeError, match="bool"):
            magnification_window(synthetic_grid, nz, mag_alpha=1.5, normalize="yes")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="both"):
            magnification_window(synthetic_grid, nz, mag_alpha=1.5, mag_s=0.6)
        with pytest.raises(ValueError, match="either"):
            magnification_window(synthetic_grid, nz)
        with pytest.raises(ValueError, match="scalar"):
            magnification_window(synthetic_grid, nz, mag_alpha=jnp.ones((2, 2)))
        with pytest.raises(ValueError, match="finite"):
            magnification_window(synthetic_grid, nz, mag_alpha=float("nan"))
        with pytest.raises(ValueError):
            magnification_window(synthetic_grid, nz.at[0].set(-0.1), mag_alpha=1.5)

    def test_cib_window_1d_2d_3d_and_geometric(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz_len = synthetic_grid.Nz
        j1 = jnp.linspace(1.0, 2.0, nz_len, dtype=jnp.float64)
        j2 = jnp.stack([j1, 2.0 * j1, 3.0 * j1], axis=0)
        j3 = jnp.stack([j2, 0.5 * j2], axis=0)

        for j in (j1, j2, j3):
            w = cib_window(synthetic_grid, j)
            assert w.shape == j.shape
            assert w.dtype == jnp.float64
            np.testing.assert_allclose(_JIT_CIB_WIN(synthetic_grid, j), w, rtol=1e-13)
            spec = jax.eval_shape(cib_window, synthetic_grid, j)
            assert spec.shape == j.shape
            assert spec.dtype == jnp.float64

        wb = jax.vmap(lambda jj: cib_window(synthetic_grid, jj))(j3)
        np.testing.assert_allclose(wb, cib_window(synthetic_grid, j3), rtol=1e-13)

        wg = cib_geometric_window(synthetic_grid)
        assert wg.shape == (nz_len,)
        assert wg.dtype == jnp.float64
        np.testing.assert_allclose(_JIT_CIB_GEOM_WIN(synthetic_grid), wg, rtol=1e-13)
        geom_spec = jax.eval_shape(cib_geometric_window, synthetic_grid)
        assert geom_spec.shape == (nz_len,)
        assert geom_spec.dtype == jnp.float64

        # Invalid shapes
        with pytest.raises(ValueError, match="jbar"):
            cib_window(synthetic_grid, jnp.array(1.0))
        with pytest.raises(ValueError, match="jbar"):
            cib_window(synthetic_grid, jnp.ones((2, nz_len - 1)))

    def test_cmb_lensing_window_shape_dtype_jit_vmap_and_errors(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        g_none = synthetic_grid.with_overrides(chi_star=None)
        with pytest.raises(ValueError, match="chi_star"):
            cmb_lensing_window(g_none)

        g_cs = synthetic_grid.with_overrides(chi_star=13800.0)
        wk = cmb_lensing_window(g_cs)
        assert wk.shape == (g_cs.Nz,)
        assert wk.dtype == jnp.float64
        np.testing.assert_allclose(_JIT_CMB_LENSING_WIN(g_cs), wk, rtol=1e-13)
        np.testing.assert_allclose(cmb_lensing_window(g_none, chi_star=13800.0), wk, rtol=1e-15)

        spec = jax.eval_shape(cmb_lensing_window, g_cs)
        assert spec.shape == (g_cs.Nz,)
        assert spec.dtype == jnp.float64

        for bad_cs in (jnp.array([13800.0, 14000.0]), 0.0, -50.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="chi_star"):
                cmb_lensing_window(g_none, chi_star=bad_cs)


# ===========================================================================
# 5. GalaxyWindows, GalaxySurvey, and galaxy_windows
# ===========================================================================


class TestGalaxySurveyAndWindows:
    def test_from_grid_all_three_modes_and_properties(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        dndz = 250.0 * nz
        pz_norm = normalize_pz(synthetic_grid, nz)

        # Mode 1: dndz_per_deg2
        s1 = GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2=dndz, mag_alpha=1.4, name="m1")
        assert s1.has_dndz is True
        assert s1.has_magnification is True
        assert s1.Nz == synthetic_grid.Nz
        assert s1.name == "m1"
        assert s1.pz.dtype == jnp.float64
        assert s1.mag_alpha is not None and s1.mag_alpha.shape == (synthetic_grid.Nz,)
        assert s1.dndz_per_deg2 is not None and s1.dndz_per_deg2.shape == (synthetic_grid.Nz,)
        assert s1.Ntot_deg2 is not None and s1.Ntot_deg2.shape == ()

        # Mode 2: dndz_per_deg2_normed + Ntot_deg2 (1D and scalar)
        s2 = GalaxySurvey.from_grid(
            synthetic_grid,
            dndz_per_deg2_normed=pz_norm,
            Ntot_deg2=500.0,
            mag_s=0.6,
            normalize=True,
        )
        assert s2.has_dndz is True
        assert s2.has_magnification is True
        np.testing.assert_allclose(float(s2.Ntot_deg2), 500.0, rtol=1e-15)
        np.testing.assert_allclose(s2.dndz_per_deg2, pz_norm * 500.0, rtol=1e-13)

        s2_scalar_p = 0.5
        s2_scalar_ntot = 400.0
        with warnings.catch_warnings(record=True) as rec_scalar:
            warnings.simplefilter("always")
            s2_scalar = GalaxySurvey.from_grid(
                synthetic_grid,
                dndz_per_deg2_normed=s2_scalar_p,
                Ntot_deg2=s2_scalar_ntot,
                normalize=False,
            )
        user_warns_scalar = [w for w in rec_scalar if issubclass(w.category, UserWarning)]
        assert len(user_warns_scalar) == 1
        assert "Are you sure" in str(user_warns_scalar[0].message)
        assert s2_scalar.has_dndz is True
        assert s2_scalar.has_magnification is False
        assert s2_scalar.pz.shape == (synthetic_grid.Nz,)
        np.testing.assert_allclose(s2_scalar.pz, s2_scalar_p, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            s2_scalar.dndz_per_deg2, s2_scalar_p * s2_scalar_ntot, rtol=0.0, atol=0.0
        )
        expected_ntot_scalar = float(
            simpson_integrate(s2_scalar.dndz_per_deg2, synthetic_grid.w_z, axis=0)
        )
        np.testing.assert_allclose(
            float(s2_scalar.Ntot_deg2), expected_ntot_scalar, rtol=1e-14
        )

        # Mode 3: shape-only pz (normalize=True and normalize=False)
        s3 = GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=True)
        assert s3.has_dndz is False
        assert s3.has_magnification is False
        assert s3.dndz_per_deg2 is None
        assert s3.Ntot_deg2 is None
        assert s3.mag_alpha is None
        np.testing.assert_allclose(s3.pz, pz_norm, rtol=1e-14)

        s3_raw = GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=False)
        np.testing.assert_allclose(s3_raw.pz, nz, rtol=1e-15)

        # Immutability
        with pytest.raises(FrozenInstanceError):
            s3.name = "mutated"  # type: ignore[misc]

    def test_from_grid_error_paths(self, synthetic_grid: CosmologyGrid) -> None:
        nz = _synth_nz(synthetic_grid)
        pz = normalize_pz(synthetic_grid, nz)

        with pytest.raises(ValueError, match="Cannot specify 'pz'"):
            GalaxySurvey.from_grid(synthetic_grid, pz=pz, dndz_per_deg2=nz)
        with pytest.raises(ValueError, match="Cannot specify 'pz'"):
            GalaxySurvey.from_grid(synthetic_grid, pz=pz, dndz_per_deg2_normed=pz, Ntot_deg2=100.0)
        with pytest.raises(ValueError, match="Cannot specify 'pz'"):
            GalaxySurvey.from_grid(synthetic_grid, pz=pz, Ntot_deg2=100.0)
        with pytest.raises(ValueError, match="Provide one of"):
            GalaxySurvey.from_grid(synthetic_grid)
        with pytest.raises(ValueError):
            GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2_normed=pz)
        with pytest.raises(ValueError):
            GalaxySurvey.from_grid(synthetic_grid, Ntot_deg2=100.0)
        with pytest.raises(ValueError, match="both"):
            GalaxySurvey.from_grid(synthetic_grid, pz=pz, mag_alpha=1.0, mag_s=0.4)
        with pytest.raises(TypeError, match="bool"):
            GalaxySurvey.from_grid(synthetic_grid, pz=pz, normalize=0)  # type: ignore[arg-type]

    def test_from_grid_rejects_mixed_count_modes(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        """Verifies ``GalaxySurvey.from_grid`` and ``from_table`` reject mixed count modes."""
        nz = _synth_nz(synthetic_grid)
        pz = normalize_pz(synthetic_grid, nz)
        dndz = 100.0 * nz
        with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
            GalaxySurvey.from_grid(
                synthetic_grid,
                dndz_per_deg2=dndz,
                dndz_per_deg2_normed=pz,
                Ntot_deg2=200.0,
            )
        with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
            GalaxySurvey.from_grid(
                synthetic_grid,
                dndz_per_deg2=dndz,
                dndz_per_deg2_normed=pz,
            )
        with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
            GalaxySurvey.from_grid(
                synthetic_grid,
                dndz_per_deg2=dndz,
                Ntot_deg2=200.0,
            )
        z_in = jnp.array([0.8, 1.2, 1.6, 2.0], dtype=jnp.float64)
        nz_in = jnp.array([1.0, 3.0, 2.0, 0.5], dtype=jnp.float64)
        with pytest.raises(ValueError, match="Cannot specify 'dndz_per_deg2'"):
            GalaxySurvey.from_table(
                z_in, nz_in, synthetic_grid, kind="dndz_per_deg2", Ntot_deg2=200.0
            )

    @pytest.mark.parametrize("int_p", [0.40, 0.985, 1.02, 2.0])
    def test_mode2_preserves_dndz_and_warns_outside_one_percent(
        self, synthetic_grid: CosmologyGrid, int_p: float
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        pz_unit = normalize_pz(synthetic_grid, nz)
        p_in = int_p * pz_unit
        ntot_in = 500.0

        for norm_flag in (True, False):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                s = GalaxySurvey.from_grid(
                    synthetic_grid,
                    dndz_per_deg2_normed=p_in,
                    Ntot_deg2=ntot_in,
                    normalize=norm_flag,
                )
            user_warns = [w for w in rec if issubclass(w.category, UserWarning)]
            assert len(user_warns) == 1
            assert "Are you sure" in str(user_warns[0].message)

            expected_dndz = p_in * ntot_in
            np.testing.assert_allclose(s.dndz_per_deg2, expected_dndz, rtol=1e-14)
            np.testing.assert_allclose(
                float(s.Ntot_deg2),
                float(simpson_integrate(expected_dndz, synthetic_grid.w_z, axis=0)),
                rtol=1e-14,
            )
            if norm_flag:
                np.testing.assert_allclose(s.pz, pz_unit, rtol=1e-14)
            else:
                np.testing.assert_allclose(s.pz, p_in, rtol=1e-14)

    @pytest.mark.parametrize("int_p", [0.995, 1.000, 1.005])
    def test_mode2_silent_within_one_percent(
        self, synthetic_grid: CosmologyGrid, int_p: float
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        pz_unit = normalize_pz(synthetic_grid, nz)
        p_in = int_p * pz_unit
        ntot_in = 500.0

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            s = GalaxySurvey.from_grid(
                synthetic_grid,
                dndz_per_deg2_normed=p_in,
                Ntot_deg2=ntot_in,
                normalize=True,
            )
        user_warns = [w for w in rec if issubclass(w.category, UserWarning)]
        assert len(user_warns) == 0

        expected_dndz = p_in * ntot_in
        np.testing.assert_allclose(s.dndz_per_deg2, expected_dndz, rtol=1e-14)
        np.testing.assert_allclose(
            float(s.Ntot_deg2),
            float(simpson_integrate(expected_dndz, synthetic_grid.w_z, axis=0)),
            rtol=1e-14,
        )
        np.testing.assert_allclose(s.pz, pz_unit, rtol=1e-14)

    def test_traced_invalid_inputs_under_jit(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        pz_unit = normalize_pz(synthetic_grid, nz)

        # Mode 2 normalize=True with traced Ntot_deg2 = -10.0 and inf -> all NaN
        fn_mode2_norm = jax.jit(
            lambda g, p, ntot: GalaxySurvey.from_grid(
                g, dndz_per_deg2_normed=p, Ntot_deg2=ntot, normalize=True
            )
        )
        for bad_ntot in (jnp.asarray(-10.0), jnp.asarray(jnp.inf)):
            s_bad = fn_mode2_norm(synthetic_grid, pz_unit, bad_ntot)
            assert s_bad.dndz_per_deg2 is not None
            assert s_bad.Ntot_deg2 is not None
            assert bool(jnp.all(jnp.isnan(s_bad.dndz_per_deg2)))
            assert bool(jnp.isnan(s_bad.Ntot_deg2))
            assert bool(jnp.all(jnp.isnan(s_bad.pz)))

        # Mode 2 normalize=False with traced negative entry -> mask entry & Ntot_deg2 to NaN
        fn_mode2_raw = jax.jit(
            lambda g, p, ntot: GalaxySurvey.from_grid(
                g, dndz_per_deg2_normed=p, Ntot_deg2=ntot, normalize=False
            )
        )
        p_neg = pz_unit.at[2].set(-0.25)
        s_neg = fn_mode2_raw(synthetic_grid, p_neg, jnp.asarray(300.0))
        assert s_neg.dndz_per_deg2 is not None
        assert s_neg.Ntot_deg2 is not None
        assert bool(jnp.isnan(s_neg.pz[2]))
        assert bool(jnp.isnan(s_neg.dndz_per_deg2[2]))
        assert bool(jnp.isnan(s_neg.Ntot_deg2))
        other = jnp.arange(synthetic_grid.Nz) != 2
        assert bool(jnp.all(jnp.isfinite(s_neg.pz[other])))
        assert bool(jnp.all(jnp.isfinite(s_neg.dndz_per_deg2[other])))

        # from_table with traced NaN outside grid.z support -> NaN propagation
        fn_table = jax.jit(
            lambda z_t, nz_t, g: GalaxySurvey.from_table(
                z_t, nz_t, g, kind="dndz_per_deg2"
            )
        )
        z_wide = jnp.array([-1.0, 0.8, 1.5, 5.0], dtype=jnp.float64)
        nz_nan_out = jnp.array([jnp.nan, 1.0, 2.0, 0.5], dtype=jnp.float64)
        s_nan_out = fn_table(z_wide, nz_nan_out, synthetic_grid)
        assert s_nan_out.dndz_per_deg2 is not None
        assert s_nan_out.Ntot_deg2 is not None
        assert bool(jnp.all(jnp.isnan(s_nan_out.pz)))
        assert bool(jnp.all(jnp.isnan(s_nan_out.dndz_per_deg2)))
        assert bool(jnp.isnan(s_nan_out.Ntot_deg2))

        # from_table with traced non-monotonic z_in -> NaN propagation
        z_nonmono = jnp.array([0.8, 1.5, 1.2, 2.0], dtype=jnp.float64)
        nz_ok = jnp.array([1.0, 2.0, 1.5, 0.5], dtype=jnp.float64)
        s_nm = fn_table(z_nonmono, nz_ok, synthetic_grid)
        assert s_nm.dndz_per_deg2 is not None
        assert s_nm.Ntot_deg2 is not None
        assert bool(jnp.all(jnp.isnan(s_nm.pz)))
        assert bool(jnp.all(jnp.isnan(s_nm.dndz_per_deg2)))
        assert bool(jnp.isnan(s_nm.Ntot_deg2))

    def test_from_table_kinds_zero_padding_and_errors(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        z_in = jnp.array([0.8, 1.2, 1.6, 2.0], dtype=jnp.float64)
        nz_in = jnp.array([1.0, 3.0, 2.0, 0.5], dtype=jnp.float64)

        s_dndz = GalaxySurvey.from_table(z_in, nz_in, synthetic_grid, kind="dndz_per_deg2")
        assert s_dndz.has_dndz is True
        outside = (synthetic_grid.z < z_in[0]) | (synthetic_grid.z > z_in[-1])
        assert bool(jnp.any(outside))
        np.testing.assert_array_equal(s_dndz.pz[outside], 0.0)
        np.testing.assert_array_equal(s_dndz.dndz_per_deg2[outside], 0.0)

        with warnings.catch_warnings(record=True) as rec_tbl:
            warnings.simplefilter("always")
            s_norm = GalaxySurvey.from_table(
                z_in, nz_in, synthetic_grid, kind="dndz_per_deg2_normed", Ntot_deg2=300.0
            )
        user_warns_tbl = [w for w in rec_tbl if issubclass(w.category, UserWarning)]
        assert len(user_warns_tbl) == 1
        assert "Are you sure" in str(user_warns_tbl[0].message)
        assert s_norm.has_dndz is True
        np.testing.assert_array_equal(s_norm.pz[outside], 0.0)
        nz_interp = jnp.interp(synthetic_grid.z, z_in, nz_in, left=0.0, right=0.0)
        expected_dndz = nz_interp * 300.0
        np.testing.assert_allclose(s_norm.dndz_per_deg2, expected_dndz, rtol=1e-14)
        np.testing.assert_allclose(
            float(s_norm.Ntot_deg2),
            float(simpson_integrate(expected_dndz, synthetic_grid.w_z, axis=0)),
            rtol=1e-14,
        )

        s_pz = GalaxySurvey.from_table(z_in, nz_in, synthetic_grid, kind="pz")
        assert s_pz.has_dndz is False
        np.testing.assert_array_equal(s_pz.pz[outside], 0.0)

        # Error paths
        with pytest.raises(ValueError, match="kind"):
            GalaxySurvey.from_table(z_in, nz_in, synthetic_grid, kind="unknown")
        with pytest.raises(ValueError, match="Cannot specify 'pz'"):
            GalaxySurvey.from_table(
                z_in, nz_in, synthetic_grid, kind="pz", Ntot_deg2=300.0
            )
        with pytest.raises(ValueError, match="requires 'Ntot_deg2'"):
            GalaxySurvey.from_table(
                z_in, nz_in, synthetic_grid, kind="dndz_per_deg2_normed"
            )
        with pytest.raises(ValueError, match="both"):
            GalaxySurvey.from_table(
                z_in, nz_in, synthetic_grid, kind="pz", mag_alpha=1.0, mag_s=0.4
            )
        with pytest.raises(ValueError, match="positive finite integral"):
            GalaxySurvey.from_table(
                jnp.array([10.0, 11.0, 12.0], dtype=jnp.float64),
                jnp.ones(3, dtype=jnp.float64),
                synthetic_grid,
                kind="pz",
            )
        with pytest.raises(ValueError, match="1D"):
            GalaxySurvey.from_table(jnp.array([1.0]), jnp.array([1.0]), synthetic_grid)
        with pytest.raises(ValueError, match="1D"):
            GalaxySurvey.from_table(jnp.ones((2, 2)), jnp.ones((2, 2)), synthetic_grid)
        with pytest.raises(ValueError, match="shape"):
            GalaxySurvey.from_table(z_in, nz_in[:-1], synthetic_grid)
        with pytest.raises(ValueError, match="strictly increasing"):
            GalaxySurvey.from_table(jnp.array([1.0, 1.0, 2.0]), jnp.ones(3), synthetic_grid)
        with pytest.raises(ValueError, match="strictly increasing"):
            GalaxySurvey.from_table(jnp.array([2.0, 1.0, 0.5]), jnp.ones(3), synthetic_grid)
        with pytest.raises(ValueError, match="finite"):
            GalaxySurvey.from_table(jnp.array([0.5, float("nan"), 1.5]), jnp.ones(3), synthetic_grid)
        with pytest.raises(ValueError, match="non-negative"):
            GalaxySurvey.from_table(z_in, nz_in.at[1].set(-0.2), synthetic_grid)
        with pytest.raises(ValueError, match="non-negative"):
            GalaxySurvey.from_table(z_in, nz_in.at[1].set(jnp.inf), synthetic_grid)

    def test_windows_override_and_error_paths(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        s_nomag = GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=True)
        w_nomag = s_nomag.windows(synthetic_grid)
        assert isinstance(w_nomag, GalaxyWindows)
        assert w_nomag.has_magnification is False
        assert w_nomag.Wmu is None
        assert w_nomag.use_little_h is False
        assert w_nomag.Wg.shape == (synthetic_grid.Nz,)
        assert w_nomag.Wg.dtype == jnp.float64

        # Runtime override via mag_alpha and mag_s
        w_ovr_a = s_nomag.windows(synthetic_grid, mag_alpha=2.0)
        w_ovr_s = galaxy_windows(synthetic_grid, s_nomag, mag_s=0.8)
        assert w_ovr_a.has_magnification is True
        assert w_ovr_a.Wmu is not None and w_ovr_a.Wmu.dtype == jnp.float64
        np.testing.assert_allclose(w_ovr_a.Wmu, w_ovr_s.Wmu, rtol=1e-14)
        np.testing.assert_allclose(w_ovr_a.Wg, w_nomag.Wg, rtol=1e-15)

        # Reject specifying both mag_alpha and mag_s on override
        with pytest.raises(ValueError, match="both"):
            s_nomag.windows(synthetic_grid, mag_alpha=2.0, mag_s=0.8)
        with pytest.raises(ValueError, match="both"):
            galaxy_windows(synthetic_grid, s_nomag, mag_alpha=2.0, mag_s=0.8)

        # Reject non-GalaxySurvey
        with pytest.raises(TypeError, match="GalaxySurvey"):
            galaxy_windows(synthetic_grid, {"pz": nz})  # type: ignore[arg-type]

        # Survey with stored mag_alpha overridden at runtime
        s_mag = GalaxySurvey.from_grid(synthetic_grid, pz=nz, mag_alpha=1.0, normalize=True)
        w_def = s_mag.windows(synthetic_grid)
        w_new = s_mag.windows(synthetic_grid, mag_alpha=2.0)
        assert w_def.Wmu is not None and w_new.Wmu is not None
        np.testing.assert_allclose(w_def.Wmu, 0.0, atol=1e-15)
        np.testing.assert_allclose(w_new.Wmu, w_ovr_a.Wmu, rtol=1e-14)

    def test_pytree_jit_vmap_eval_shape_for_survey_and_windows(
        self, synthetic_grid: CosmologyGrid
    ) -> None:
        nz = _synth_nz(synthetic_grid)
        s_full = GalaxySurvey.from_grid(
            synthetic_grid, dndz_per_deg2=100.0 * nz, mag_alpha=1.5, name="full"
        )
        s_min = GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=True, name="min")

        # Pytree roundtrips & tree_map
        for s in (s_full, s_min):
            ch, aux = s.tree_flatten()
            s_rt = GalaxySurvey.tree_unflatten(aux, ch)
            assert s_rt.name == s.name
            assert s_rt.has_dndz == s.has_dndz
            assert s_rt.has_magnification == s.has_magnification
            np.testing.assert_allclose(s_rt.pz, s.pz, rtol=0.0, atol=0.0)
            s_tm = jax.tree_util.tree_map(lambda x: x, s)
            assert s_tm.name == s.name
            np.testing.assert_allclose(s_tm.pz, s.pz, rtol=0.0, atol=0.0)

        w_full = s_full.windows(synthetic_grid)
        w_min = s_min.windows(synthetic_grid)
        for w in (w_full, w_min):
            ch, aux = w.tree_flatten()
            w_rt = GalaxyWindows.tree_unflatten(aux, ch)
            assert w_rt.use_little_h == w.use_little_h
            assert w_rt.has_magnification == w.has_magnification
            np.testing.assert_allclose(w_rt.Wg, w.Wg, rtol=0.0, atol=0.0)
            w_tm = jax.tree_util.tree_map(lambda x: x * 2.0, w)
            np.testing.assert_allclose(w_tm.Wg, 2.0 * w.Wg, rtol=1e-15)
            if w.Wmu is not None:
                np.testing.assert_allclose(w_tm.Wmu, 2.0 * w.Wmu, rtol=1e-15)

        # jit & eval_shape
        w_jit_full = _JIT_GALAXY_WINDOWS(synthetic_grid, s_full, normalize=False)
        w_jit_min = _JIT_GALAXY_WINDOWS(synthetic_grid, s_min, normalize=False)
        np.testing.assert_allclose(w_jit_full.Wg, w_full.Wg, rtol=1e-13)
        np.testing.assert_allclose(w_jit_full.Wmu, w_full.Wmu, rtol=1e-13)
        assert w_jit_min.Wmu is None
        np.testing.assert_allclose(w_jit_min.Wg, w_min.Wg, rtol=1e-13)

        w_jit_ovr = _JIT_SURVEY_WINDOWS_ALPHA(synthetic_grid, s_min, 1.5)
        np.testing.assert_allclose(w_jit_ovr.Wmu, w_full.Wmu, rtol=1e-13)

        spec = jax.eval_shape(galaxy_windows, synthetic_grid, s_full)
        assert spec.Wg.shape == (synthetic_grid.Nz,) and spec.Wg.dtype == jnp.float64
        assert (
            spec.Wmu is not None
            and spec.Wmu.shape == (synthetic_grid.Nz,)
            and spec.Wmu.dtype == jnp.float64
        )

        # Sentinel tree_unflatten (JAX internal marker compatibility)
        g_sent = tuple(object() for _ in range(30))
        g_unf = CosmologyGrid.tree_unflatten((True, 299792.458, 0.01), g_sent)
        assert g_unf.use_little_h is True and g_unf.c_km_s == 299792.458
        assert g_unf.Ok0 == 0.01
        assert g_unf.z is g_sent[0] and g_unf.chi_star is g_sent[29]

        w_sent = tuple(object() for _ in range(2))
        w_unf = GalaxyWindows.tree_unflatten((True,), w_sent)  # type: ignore[arg-type]
        assert w_unf.use_little_h is True
        assert w_unf.Wg is w_sent[0] and w_unf.Wmu is w_sent[1]

        s_sent = tuple(object() for _ in range(4))
        s_unf = GalaxySurvey.tree_unflatten(("sentinel",), s_sent)  # type: ignore[arg-type]
        assert s_unf.name == "sentinel"
        assert (
            s_unf.pz is s_sent[0]
            and s_unf.mag_alpha is s_sent[1]
            and s_unf.dndz_per_deg2 is s_sent[2]
            and s_unf.Ntot_deg2 is s_sent[3]
        )

        # vmap over runtime alpha override
        alphas = jnp.array([0.5, 1.5, 2.5], dtype=jnp.float64)
        w_batch = jax.vmap(lambda a: s_min.windows(synthetic_grid, mag_alpha=a))(alphas)
        assert w_batch.Wg.shape == (3, synthetic_grid.Nz)
        assert w_batch.Wmu is not None and w_batch.Wmu.shape == (3, synthetic_grid.Nz)
        for i in range(3):
            ref = s_min.windows(synthetic_grid, mag_alpha=alphas[i])
            np.testing.assert_allclose(w_batch.Wmu[i], ref.Wmu, rtol=1e-14)

    def test_ok0_propagation_and_nonflat_lensing_warnings(
        self,
        synthetic_grid: CosmologyGrid,
        camb_cosmo_mnu: Cosmology,
    ) -> None:
        # Default Ok0 == 0.0 and propagation from Cosmology
        assert synthetic_grid.Ok0 == 0.0
        assert isinstance(camb_cosmo_mnu.Ok0, float)
        g_camb = CosmologyGrid.from_cosmology(camb_cosmo_mnu)
        assert g_camb.Ok0 == camb_cosmo_mnu.Ok0
        assert abs(g_camb.Ok0) <= 1e-5

        # Custom finite Ok0 preserved across tree_flatten/unflatten and with_overrides
        g_ok = CosmologyGrid.from_arrays(
            **_grid_kwargs(synthetic_grid, Ok0=0.01, chi_star=13800.0)
        )
        assert g_ok.Ok0 == 0.01
        ch, aux = g_ok.tree_flatten()
        assert len(aux) == 3 and aux[2] == 0.01
        assert CosmologyGrid.tree_unflatten(aux, ch).Ok0 == 0.01
        assert g_ok.with_overrides(mnu=0.0).Ok0 == 0.01
        assert g_ok.with_overrides(Ok0=-0.02).Ok0 == -0.02

        # Non-finite Ok0 raises ValueError
        for bad_ok0 in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="Ok0"):
                synthetic_grid.with_overrides(Ok0=bad_ok0)

        # Non-flat UserWarning on magnification_window and cmb_lensing_window
        nz = _synth_nz(synthetic_grid)
        for ok0_val in (0.01, -0.01):
            g_nf = synthetic_grid.with_overrides(Ok0=ok0_val, chi_star=13800.0)
            with warnings.catch_warnings(record=True) as rec_mag:
                warnings.simplefilter("always")
                magnification_window(g_nf, nz, mag_alpha=1.5)
            uw_mag = [w for w in rec_mag if issubclass(w.category, UserWarning)]
            assert len(uw_mag) == 1
            msg_mag = str(uw_mag[0].message)
            assert "Ok0" in msg_mag and "flat" in msg_mag

            with warnings.catch_warnings(record=True) as rec_cmb:
                warnings.simplefilter("always")
                cmb_lensing_window(g_nf)
            uw_cmb = [w for w in rec_cmb if issubclass(w.category, UserWarning)]
            assert len(uw_cmb) == 1
            msg_cmb = str(uw_cmb[0].message)
            assert "Ok0" in msg_cmb and "flat" in msg_cmb

        # Zero warnings when |Ok0| <= 1e-5
        for ok0_flat in (0.0, 1e-6):
            g_fl = synthetic_grid.with_overrides(Ok0=ok0_flat, chi_star=13800.0)
            with warnings.catch_warnings(record=True) as rec_fl:
                warnings.simplefilter("always")
                magnification_window(g_fl, nz, mag_alpha=1.5)
                cmb_lensing_window(g_fl)
            uw_fl = [w for w in rec_fl if issubclass(w.category, UserWarning)]
            assert len(uw_fl) == 0


# ===========================================================================
# 6. Public exports
# ===========================================================================


def test_public_exports() -> None:
    window_exports = {
        "GalaxySurvey",
        "GalaxyWindows",
        "cib_geometric_window",
        "cib_window",
        "cmb_lensing_window",
        "galaxy_window",
        "galaxy_windows",
        "mag_alpha_from_s",
        "mag_s_from_alpha",
        "magnification_window",
        "normalize_pz",
    }
    assert window_exports.issubset(set(tracers.__all__))
    assert window_exports.issubset(set(galCIB.__all__))
    for name in window_exports:
        assert getattr(galCIB, name) is getattr(tracers, name)

    assert "tail_simpson_weights" in numerics.__all__
    assert numerics.tail_simpson_weights is tail_simpson_weights


# ===========================================================================
# 7. Hygiene checks on src/galCIB/tracers/
# ===========================================================================


def test_tracers_package_hygiene() -> None:
    tracers_dir = Path(__file__).resolve().parents[2] / "src" / "galCIB" / "tracers"
    py_files = sorted(tracers_dir.rglob("*.py"))
    assert len(py_files) >= 2

    forbidden_jax_prefixes = ("jax._src", "jax.experimental", "jax.extend")
    abs_path_re = re.compile(r"(/global/|/pscratch/|/Users/|/home/)")

    for path in py_files:
        source = path.read_text(encoding="utf-8")
        assert not abs_path_re.search(source), (
            f"Hardcoded absolute path found in {path.name}"
        )
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0:
                    assert mod != "galCIB" and not mod.startswith("galCIB."), (
                        f"Non-relative internal import 'from {mod}' in {path.name}:{node.lineno}"
                    )
                    assert not mod.startswith(forbidden_jax_prefixes), (
                        f"Non-public JAX import 'from {mod}' in {path.name}:{node.lineno}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "galCIB" and not alias.name.startswith("galCIB."), (
                        f"Non-relative internal import 'import {alias.name}' in {path.name}:{node.lineno}"
                    )
                    assert not alias.name.startswith(forbidden_jax_prefixes), (
                        f"Non-public JAX import 'import {alias.name}' in {path.name}:{node.lineno}"
                    )
