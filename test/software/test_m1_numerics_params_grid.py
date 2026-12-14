"""Software-level unit tests for Milestone 1 modules.

Covers API contracts, array shapes, ``float64`` dtypes, error handling,
``jax.jit``/``jax.vmap`` execution, pytree semantics, purity guarantees,
YAML/JSON configuration round-trips, and ``Cosmology.to_jax_grid()``
integration for:
- ``galCIB.numerics``
- ``galCIB.params``
- ``galCIB.cosmology.grid`` and ``Cosmology.to_jax_grid``
"""

from dataclasses import FrozenInstanceError
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

import galCIB
from galCIB.cosmology import Cosmology, CosmologyGrid
from galCIB.numerics import (
    Interp1DWeights,
    apply_interp1d,
    enable_x64,
    interp1d,
    lambertw0,
    precompute_interp1d,
    sici,
    simpson_integrate,
    simpson_weights,
)
from galCIB.params import (
    ModelRegistry,
    ModelSpec,
    ParamSpec,
    load_config,
    save_config,
)


# ---------------------------------------------------------------------------
# Shared synthetic fixtures (tiny grids -> fast CPU execution)
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_model_spec() -> ModelSpec:
    """Small self-describing ModelSpec with free, fixed, bounded, and unbounded params."""
    return ModelSpec(
        name="toy_model",
        description="Synthetic model for software contract tests.",
        params=(
            ParamSpec(
                name="alpha",
                default=1.5,
                bounds=(0.0, 5.0),
                units="",
                description="Slope parameter",
            ),
            ParamSpec(
                name="Mpeak",
                default=12.5,
                bounds=(10.0, 15.0),
                units="dex(Msun)",
                description="Peak halo mass",
            ),
            ParamSpec(
                name="z_piv",
                default=1.0,
                bounds=(0.0, 10.0),
                units="",
                description="Fixed pivot redshift",
                fixed=True,
            ),
            ParamSpec(
                name="offset",
                default=-0.25,
                bounds=None,
                units="Jy/sr",
                description="Unbounded nuisance offset",
            ),
        ),
    )


def _make_synthetic_grid_kwargs(
    nz: int = 3,
    nk: int = 5,
    nm: int = 4,
    *,
    use_little_h: bool = False,
) -> dict:
    """Return valid minimal keyword arguments for ``CosmologyGrid.from_arrays``."""
    z = np.linspace(0.2, 1.2, nz, dtype=np.float64)
    k = np.geomspace(1e-2, 1.0, nk, dtype=np.float64)
    mh = np.geomspace(1e11, 1e14, nm, dtype=np.float64)
    chi = 1000.0 + 1500.0 * z
    hz = 70.0 * np.sqrt(0.3 * (1.0 + z) ** 3 + 0.7)
    return {
        "z": z,
        "k": k,
        "Mh": mh,
        "chi": chi,
        "Hz": hz,
        "H0": 67.66,
        "Om0": 0.30966,
        "Ode0": 0.69034,
        "Ob_z": np.full(nz, 0.049),
        "Om_z": np.linspace(0.4, 0.8, nz),
        "rho_crit": np.linspace(1.5e11, 4.0e11, nz),
        "mean_density0": 3.9e10,
        "pk_grid": np.ones((nk, nz), dtype=np.float64) * 1e3,
        "dlnpk_dlnk": np.linspace(0.9, -2.1, nk),
        "hmf_grid": np.ones((nm, nz), dtype=np.float64) * 1e-4,
        "use_little_h": use_little_h,
    }


@pytest.fixture
def synthetic_cosmo_grid() -> CosmologyGrid:
    """Tiny synthetic CosmologyGrid requiring no CAMB/Colossus."""
    return CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs())


# ===========================================================================
# 1. Public Exports & Precision Config
# ===========================================================================


class TestExportsAndConfig:
    def test_public_exports_present(self):
        for symbol in (
            "CosmologyGrid",
            "enable_x64",
            "ParamSpec",
            "ModelSpec",
            "ModelRegistry",
            "save_config",
            "load_config",
        ):
            assert symbol in galCIB.__all__
            assert hasattr(galCIB, symbol)

    def test_enable_x64_sets_float64_default(self):
        enable_x64()
        assert jax.config.jax_enable_x64 is True
        arr = jnp.asarray([1.0, 2.0])
        assert arr.dtype == jnp.float64


# ===========================================================================
# 2. Numerics: Quadrature
# ===========================================================================


class TestSimpsonQuadrature:
    @pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
    def test_simpson_weights_shape_dtype_uniform_and_nonuniform(self, n):
        x_uni = jnp.linspace(0.0, 3.0, n)
        w_uni = simpson_weights(x_uni)
        assert w_uni.shape == (n,)
        assert w_uni.dtype == jnp.float64
        npt.assert_allclose(float(jnp.sum(w_uni)), 3.0, rtol=1e-14)

        x_nonuni = jnp.geomspace(1.0, 10.0, n)
        w_nonuni = simpson_weights(x_nonuni)
        assert w_nonuni.shape == (n,)
        assert w_nonuni.dtype == jnp.float64
        npt.assert_allclose(float(jnp.sum(w_nonuni)), 9.0, rtol=1e-14)

    def test_simpson_weights_error_paths(self):
        with pytest.raises(ValueError, match="1D"):
            simpson_weights(jnp.ones((2, 3)))
        with pytest.raises(ValueError, match="1D"):
            simpson_weights(jnp.asarray(1.0))
        with pytest.raises(ValueError, match="at least 2 points"):
            simpson_weights(jnp.array([1.0]))
        with pytest.raises(ValueError, match="at least 2 points"):
            simpson_weights(jnp.array([]))
        with pytest.raises(ValueError, match="strictly monotonic"):
            simpson_weights(jnp.array([0.0, 1.0, 1.0, 2.0]))
        with pytest.raises(ValueError, match="strictly monotonic"):
            simpson_weights(jnp.array([0.0, 1.0, 2.0, 1.0]))

    @pytest.mark.parametrize("n", [2, 4, 5])
    def test_simpson_weights_jit_and_grad(self, n):
        x = jnp.geomspace(1.0, 5.0, n)
        eager = simpson_weights(x)
        jitted = jax.jit(simpson_weights)(x)
        assert jitted.dtype == jnp.float64
        npt.assert_allclose(jitted, eager, rtol=1e-14, atol=1e-14)

        # sum(simpson_weights(x)) == x[-1] - x[0], so grad is [-1, 0, ..., 0, 1]
        grad_sum = jax.jit(jax.grad(lambda grid: jnp.sum(simpson_weights(grid))))(x)
        expected_grad = np.zeros(n, dtype=np.float64)
        expected_grad[0] = -1.0
        expected_grad[-1] = 1.0
        assert grad_sum.dtype == jnp.float64
        assert np.all(np.isfinite(grad_sum))
        npt.assert_allclose(grad_sum, expected_grad, rtol=1e-13, atol=1e-13)

    def test_simpson_integrate_integer_integrand_promotes_to_float(self):
        x = jnp.linspace(0.0, 4.0, 5)
        w = simpson_weights(x)
        y_int = jnp.array([0, 1, 2, 3, 4], dtype=jnp.int64)
        res = simpson_integrate(y_int, w)
        assert res.dtype == jnp.float64
        npt.assert_allclose(float(res), 8.0, rtol=1e-14)

    @pytest.mark.parametrize(
        "shape,axis,expected_shape",
        [
            ((5,), -1, ()),
            ((5,), 0, ()),
            ((3, 5), -1, (3,)),
            ((5, 3), 0, (3,)),
            ((2, 5, 4), 1, (2, 4)),
            ((2, 5, 4), -2, (2, 4)),
        ],
    )
    def test_simpson_integrate_shapes_and_dtype(self, shape, axis, expected_shape):
        x = jnp.linspace(0.0, 2.0, 5)
        w = simpson_weights(x)
        y = jnp.ones(shape, dtype=jnp.float64) * 3.0
        res = simpson_integrate(y, w, axis=axis)
        assert res.shape == expected_shape
        assert res.dtype == jnp.float64
        npt.assert_allclose(res, np.full(expected_shape, 6.0), rtol=1e-14)

    def test_simpson_integrate_error_paths(self):
        w = simpson_weights(jnp.linspace(0.0, 1.0, 5))
        with pytest.raises(ValueError, match="1D"):
            simpson_integrate(jnp.ones((3, 5)), jnp.ones((2, 5)))
        with pytest.raises(ValueError, match="does not match"):
            simpson_integrate(jnp.ones((3, 4)), w, axis=-1)
        with pytest.raises(ValueError, match="does not match"):
            simpson_integrate(jnp.ones((4, 5)), w, axis=0)

    def test_simpson_integrate_jit_and_vmap(self):
        x = jnp.linspace(0.0, 2.0, 7)
        w = simpson_weights(x)
        # Batch of 4 arrays of shape (3, 7)
        y_batch = jnp.arange(4 * 3 * 7, dtype=jnp.float64).reshape(4, 3, 7)

        eager = jnp.stack([simpson_integrate(y_batch[i], w, axis=-1) for i in range(4)])
        jitted = jax.jit(lambda y, wt: simpson_integrate(y, wt, axis=-1))(y_batch, w)
        vmapped = jax.vmap(simpson_integrate, in_axes=(0, None))(y_batch, w)
        jit_vmapped = jax.jit(jax.vmap(simpson_integrate, in_axes=(0, None)))(
            y_batch, w
        )

        assert jitted.shape == (4, 3)
        assert vmapped.shape == (4, 3)
        assert jitted.dtype == jnp.float64
        assert vmapped.dtype == jnp.float64
        npt.assert_allclose(jitted, eager, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(vmapped, eager, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(jit_vmapped, eager, rtol=1e-14, atol=1e-14)


# ===========================================================================
# 3. Numerics: Special Functions (lambertw0, sici)
# ===========================================================================


class TestSpecialFunctions:
    @pytest.mark.parametrize("shape", [(), (4,), (2, 3)])
    def test_lambertw0_shapes_dtype_and_domain(self, shape):
        x = jnp.full(shape, math.e, dtype=jnp.float64)
        w = lambertw0(x)
        assert w.shape == shape
        assert w.dtype == jnp.float64
        npt.assert_allclose(w, np.ones(shape), rtol=1e-14, atol=1e-14)

        # Boundary and out-of-domain checks
        pts = jnp.array([-1.0, -math.exp(-1.0), 0.0, math.e], dtype=jnp.float64)
        vals = lambertw0(pts)
        assert vals.dtype == jnp.float64
        assert np.isnan(float(vals[0]))
        npt.assert_allclose(float(vals[1]), -1.0, atol=1e-14)
        npt.assert_allclose(float(vals[2]), 0.0, atol=1e-14)
        npt.assert_allclose(float(vals[3]), 1.0, atol=1e-14)

    def test_lambertw0_jit_and_vmap(self):
        x = jnp.array(
            [[-0.3, 0.0, 0.5], [1.0, 5.0, 50.0]],
            dtype=jnp.float64,
        )
        eager = lambertw0(x)
        jitted = jax.jit(lambertw0)(x)
        vmapped = jax.vmap(lambertw0)(x)
        jit_vmapped = jax.jit(jax.vmap(lambertw0))(x)

        assert jitted.dtype == jnp.float64
        assert vmapped.dtype == jnp.float64
        npt.assert_allclose(jitted, eager, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(vmapped, eager, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(jit_vmapped, eager, rtol=1e-14, atol=1e-14)

        # Ensure custom JVP composes cleanly with jit + vmap
        grad_eager = jnp.array([jax.grad(lambertw0)(xi) for xi in x.ravel()])
        grad_jit_vmap = jax.jit(jax.vmap(jax.grad(lambertw0)))(x.ravel())
        assert grad_jit_vmap.dtype == jnp.float64
        assert np.all(np.isfinite(grad_jit_vmap))
        npt.assert_allclose(grad_jit_vmap, grad_eager, rtol=1e-14, atol=1e-14)

    def test_lambertw0_float32_autodiff_and_second_order_grad(self):
        x32 = jnp.asarray([0.5, 2.0], dtype=jnp.float32)
        t32 = jnp.ones_like(x32)
        primals, tangents = jax.jvp(lambertw0, (x32,), (t32,))
        assert primals.dtype == jnp.float64
        assert tangents.dtype == jnp.float64
        assert np.all(np.isfinite(primals))
        assert np.all(np.isfinite(tangents))

        g32 = jax.grad(lambertw0)(jnp.asarray(1.5, dtype=jnp.float32))
        assert np.isfinite(float(g32))

        # 2nd-order derivative smoke check across interior points
        d2_fn = jax.jit(jax.grad(jax.grad(lambertw0)))
        for pt in (0.0, 0.5, 2.0, 10.0):
            d2 = d2_fn(jnp.asarray(pt, dtype=jnp.float64))
            assert d2.dtype == jnp.float64
            assert np.isfinite(float(d2))

    @pytest.mark.parametrize("shape", [(), (5,), (2, 3)])
    def test_sici_shapes_dtype_and_branches(self, shape):
        # Cover Taylor (<=4), mid Chebyshev (4..16), and far Chebyshev (>16)
        raw = np.linspace(0.5, 25.0, int(np.prod(shape)) or 1).reshape(shape)
        x = jnp.asarray(raw, dtype=jnp.float64)
        si, ci = sici(x)
        assert si.shape == shape
        assert ci.shape == shape
        assert si.dtype == jnp.float64
        assert ci.dtype == jnp.float64
        assert np.all(np.isfinite(si))
        assert np.all(np.isfinite(ci))

    def test_sici_zero_and_negative_domain(self):
        si0, ci0 = sici(jnp.asarray(0.0, dtype=jnp.float64))
        assert si0.dtype == jnp.float64 and ci0.dtype == jnp.float64
        npt.assert_allclose(float(si0), 0.0, atol=1e-15)
        assert np.isneginf(float(ci0))

        si_neg, ci_neg = sici(jnp.asarray(-1.0, dtype=jnp.float64))
        assert np.isnan(float(si_neg))
        assert np.isnan(float(ci_neg))

    def test_sici_jit_and_vmap(self):
        # Spans all three approximation intervals
        x = jnp.array(
            [[0.1, 2.0, 4.0], [8.5, 16.0, 100.0]],
            dtype=jnp.float64,
        )
        si_e, ci_e = sici(x)
        si_j, ci_j = jax.jit(sici)(x)
        si_v, ci_v = jax.vmap(sici)(x)
        si_jv, ci_jv = jax.jit(jax.vmap(sici))(x)

        for arr in (si_j, ci_j, si_v, ci_v, si_jv, ci_jv):
            assert arr.shape == x.shape
            assert arr.dtype == jnp.float64
        npt.assert_allclose(si_j, si_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(ci_j, ci_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(si_v, si_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(ci_v, ci_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(si_jv, si_e, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(ci_jv, ci_e, rtol=1e-14, atol=1e-14)

        # Ensure custom JVP composes cleanly with jit + vmap
        def sum_sici(v):
            s, c = sici(v)
            return s + c

        g_eager = jnp.array([jax.grad(sum_sici)(xi) for xi in x.ravel()])
        g_jv = jax.jit(jax.vmap(jax.grad(sum_sici)))(x.ravel())
        assert np.all(np.isfinite(g_jv))
        npt.assert_allclose(g_jv, g_eager, rtol=1e-14, atol=1e-14)

    def test_sici_float32_autodiff_and_second_order_grad(self):
        x32 = jnp.asarray([0.5, 8.0, 25.0], dtype=jnp.float32)
        t32 = jnp.ones_like(x32)
        (si_p, ci_p), (si_t, ci_t) = jax.jvp(sici, (x32,), (t32,))
        for arr in (si_p, ci_p, si_t, ci_t):
            assert arr.dtype == jnp.float64
            assert np.all(np.isfinite(arr))

        def sum_sici(v):
            s, c = sici(v)
            return s + c

        g32 = jax.grad(sum_sici)(jnp.asarray(2.5, dtype=jnp.float32))
        assert np.isfinite(float(g32))

        # 2nd-order derivative smoke check across all 3 approximation branches
        d2_si = jax.jit(jax.grad(jax.grad(lambda v: sici(v)[0])))
        d2_ci = jax.jit(jax.grad(jax.grad(lambda v: sici(v)[1])))
        for pt in (1.5, 8.5, 25.0):
            v = jnp.asarray(pt, dtype=jnp.float64)
            s2 = d2_si(v)
            c2 = d2_ci(v)
            assert s2.dtype == jnp.float64 and c2.dtype == jnp.float64
            assert np.isfinite(float(s2)) and np.isfinite(float(c2))


# ===========================================================================
# 4. Numerics: 1D Interpolation
# ===========================================================================


class TestInterp1D:
    @pytest.mark.parametrize("dst_shape", [(), (4,), (2, 3), (2, 2, 3)])
    def test_precompute_interp1d_shapes_and_dtypes(self, dst_shape):
        x_src = jnp.linspace(0.0, 10.0, 6)
        n_dst = int(np.prod(dst_shape)) or 1
        x_dst = jnp.linspace(-1.0, 11.0, n_dst).reshape(dst_shape)

        w = precompute_interp1d(x_src, x_dst)
        assert isinstance(w, Interp1DWeights)
        assert w.idx_lo.shape == dst_shape
        assert w.idx_hi.shape == dst_shape
        assert w.weight.shape == dst_shape
        assert w.in_bounds.shape == dst_shape
        assert w.weight.dtype == jnp.float64
        assert w.in_bounds.dtype == jnp.bool_
        assert jnp.issubdtype(w.idx_lo.dtype, jnp.integer)
        assert jnp.issubdtype(w.idx_hi.dtype, jnp.integer)
        assert bool(jnp.all((w.weight >= 0.0) & (w.weight <= 1.0)))

    def test_precompute_interp1d_error_paths(self):
        x_dst = jnp.array([0.5, 1.5])
        with pytest.raises(ValueError, match="1D"):
            precompute_interp1d(jnp.ones((2, 3)), x_dst)
        with pytest.raises(ValueError, match="1D"):
            precompute_interp1d(jnp.asarray(1.0), x_dst)
        with pytest.raises(ValueError, match="at least 2 points"):
            precompute_interp1d(jnp.array([0.0]), x_dst)
        with pytest.raises(ValueError, match="strictly increasing"):
            precompute_interp1d(jnp.array([0.0, 1.0, 1.0, 2.0]), x_dst)
        with pytest.raises(ValueError, match="strictly increasing"):
            precompute_interp1d(jnp.array([2.0, 1.0, 0.0]), x_dst)
        with pytest.raises(ValueError, match="strictly increasing"):
            precompute_interp1d(jnp.array([0.0, 2.0, 1.0, 3.0]), x_dst)

    def test_interp1d_weights_pytree_and_immutability(self):
        w = precompute_interp1d(jnp.linspace(0.0, 1.0, 5), jnp.array([0.2, 0.8]))
        with pytest.raises(FrozenInstanceError):
            w.weight = jnp.zeros(2)  # type: ignore[misc]

        leaves, treedef = jax.tree_util.tree_flatten(w)
        assert len(leaves) == 4
        restored = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(restored, Interp1DWeights)
        assert restored.n_src == w.n_src == 5
        for a, b in zip(leaves, jax.tree_util.tree_leaves(restored)):
            npt.assert_array_equal(a, b)

    def test_precompute_interp1d_jit_and_grad(self):
        x_src = jnp.linspace(0.0, 5.0, 6)
        x_dst = jnp.array([0.4, 2.3, 4.7], dtype=jnp.float64)
        y_src = 2.0 * x_src + 1.0

        eager = precompute_interp1d(x_src, x_dst)
        jitted = jax.jit(precompute_interp1d)(x_src, x_dst)
        assert jitted.n_src == eager.n_src == 6
        for a, b in zip(
            jax.tree_util.tree_leaves(eager), jax.tree_util.tree_leaves(jitted)
        ):
            npt.assert_array_equal(a, b)

        # Differentiable w.r.t. x_dst and x_src through precompute_interp1d
        grad_xd = jax.jit(
            jax.grad(
                lambda xd: jnp.sum(
                    apply_interp1d(y_src, precompute_interp1d(x_src, xd))
                )
            )
        )(x_dst)
        assert grad_xd.shape == x_dst.shape
        assert grad_xd.dtype == jnp.float64
        npt.assert_allclose(grad_xd, np.full_like(x_dst, 2.0), rtol=1e-13)

        grad_xs = jax.jit(
            jax.grad(lambda xs: jnp.sum(precompute_interp1d(xs, x_dst).weight))
        )(x_src)
        assert grad_xs.shape == x_src.shape
        assert grad_xs.dtype == jnp.float64
        assert np.all(np.isfinite(grad_xs))

    def test_apply_interp1d_error_paths(self):
        w = precompute_interp1d(jnp.linspace(0.0, 5.0, 6), jnp.array([1.0, 2.5]))
        with pytest.raises(ValueError, match="at least 1D"):
            apply_interp1d(jnp.asarray(1.0), w)
        with pytest.raises(ValueError, match="out of bounds"):
            apply_interp1d(jnp.ones((2, 6)), w, axis=2)
        with pytest.raises(ValueError, match="out of bounds"):
            apply_interp1d(jnp.ones((2, 6)), w, axis=-3)
        with pytest.raises(ValueError, match="weights.n_src"):
            apply_interp1d(jnp.ones((2, 5)), w, axis=-1)
        with pytest.raises(ValueError, match="weights.n_src"):
            apply_interp1d(jnp.ones((5, 6)), w, axis=0)

    @pytest.mark.parametrize(
        "y_shape,dst_shape,axis,expected_shape",
        [
            ((6,), (), 0, ()),
            ((6,), (4,), -1, (4,)),
            ((3, 6), (2, 4), -1, (3, 2, 4)),
            ((6, 3), (2, 4), 0, (2, 4, 3)),
            ((2, 6, 5), (4,), 1, (2, 4, 5)),
            ((2, 6, 5), (4,), -2, (2, 4, 5)),
        ],
    )
    def test_apply_interp1d_shapes_dtype_and_fill_zero(
        self, y_shape, dst_shape, axis, expected_shape
    ):
        x_src = jnp.linspace(0.0, 5.0, 6)
        n_dst = int(np.prod(dst_shape)) or 1
        x_dst = jnp.linspace(-1.0, 6.0, n_dst).reshape(dst_shape)
        w = precompute_interp1d(x_src, x_dst)
        y_src = jnp.ones(y_shape, dtype=jnp.float64) * 2.5

        out_clamp = apply_interp1d(y_src, w, axis=axis, fill_zero=False)
        out_zero = apply_interp1d(y_src, w, axis=axis, fill_zero=True)

        assert out_clamp.shape == expected_shape
        assert out_zero.shape == expected_shape
        assert out_clamp.dtype == jnp.float64
        assert out_zero.dtype == jnp.float64
        npt.assert_allclose(out_clamp, np.full(expected_shape, 2.5), rtol=1e-14)

        if dst_shape != ():
            # Endpoints -1.0 and 6.0 are outside [0, 5] -> zero-filled
            assert float(jnp.min(out_zero)) == 0.0
            assert float(jnp.max(out_zero)) == 2.5

    def test_apply_interp1d_jit_and_vmap(self):
        x_src = jnp.linspace(0.0, 4.0, 6)
        x_dst = jnp.array([-0.5, 0.5, 2.25, 4.5])
        w = precompute_interp1d(x_src, x_dst)

        # Batch of 3 functions of shape (2, 6)
        y_batch = jnp.arange(3 * 2 * 6, dtype=jnp.float64).reshape(3, 2, 6)

        for fill_zero in (False, True):

            def fn(y, wt, _fz=fill_zero):
                return apply_interp1d(y, wt, axis=-1, fill_zero=_fz)
            eager = jnp.stack([fn(y_batch[i], w) for i in range(3)])
            jitted = jax.jit(fn)(y_batch, w)
            vmapped = jax.vmap(fn, in_axes=(0, None))(y_batch, w)
            jit_vmapped = jax.jit(jax.vmap(fn, in_axes=(0, None)))(y_batch, w)

            assert jitted.shape == (3, 2, 4)
            assert vmapped.shape == (3, 2, 4)
            assert jitted.dtype == jnp.float64
            npt.assert_allclose(jitted, eager, rtol=1e-14, atol=1e-14)
            npt.assert_allclose(vmapped, eager, rtol=1e-14, atol=1e-14)
            npt.assert_allclose(jit_vmapped, eager, rtol=1e-14, atol=1e-14)

        # Also vmap over batched Interp1DWeights pytree
        x_dst_batch = jnp.array([[0.2, 1.5, 3.0], [0.8, 2.1, 3.9]])
        w_batch = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs),
            precompute_interp1d(x_src, x_dst_batch[0]),
            precompute_interp1d(x_src, x_dst_batch[1]),
        )
        y_single = x_src * 2.0 + 1.0
        eager_wb = jnp.stack(
            [
                apply_interp1d(y_single, precompute_interp1d(x_src, x_dst_batch[i]))
                for i in range(2)
            ]
        )
        vmap_wb = jax.jit(jax.vmap(apply_interp1d, in_axes=(None, 0)))(
            y_single, w_batch
        )
        npt.assert_allclose(vmap_wb, eager_wb, rtol=1e-14, atol=1e-14)

    def test_interp1d_shapes_bounds_jit_and_vmap(self):
        x_src = jnp.linspace(0.0, 4.0, 5)
        y_src = 3.0 * x_src + 1.0
        x_dst = jnp.array([[-1.0, 0.5, 2.0], [3.5, 4.0, 5.0]])

        eager = interp1d(x_dst, x_src, y_src, left=-9.0, right=99.0)
        assert eager.shape == (2, 3)
        assert eager.dtype == jnp.float64
        npt.assert_allclose(float(eager[0, 0]), -9.0)
        npt.assert_allclose(float(eager[1, 2]), 99.0)
        npt.assert_allclose(float(eager[0, 1]), 2.5)

        def fn(xd, xs, ys):
            return interp1d(xd, xs, ys, left=0.0, right=0.0)
        e_zero = fn(x_dst, x_src, y_src)
        jitted = jax.jit(fn)(x_dst, x_src, y_src)
        vmapped = jax.vmap(fn, in_axes=(0, None, None))(x_dst, x_src, y_src)
        jit_vmapped = jax.jit(jax.vmap(fn, in_axes=(0, None, None)))(
            x_dst, x_src, y_src
        )

        assert jitted.dtype == jnp.float64
        npt.assert_allclose(jitted, e_zero, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(vmapped, e_zero, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(jit_vmapped, e_zero, rtol=1e-14, atol=1e-14)


# ===========================================================================
# 5. Params: ParamSpec, ModelSpec, ModelRegistry, Config I/O
# ===========================================================================


class TestParamSpec:
    def test_valid_and_boundary_defaults(self):
        p_lo = ParamSpec("a", default=0.0, bounds=(0.0, 1.0), units="K")
        p_hi = ParamSpec("b", default=1.0, bounds=(0.0, 1.0), fixed=True)
        p_none = ParamSpec("c", default=-5.0)
        assert p_lo.default == 0.0
        assert p_hi.fixed is True
        assert p_none.bounds is None

        # Frozen immutability
        with pytest.raises(FrozenInstanceError):
            p_lo.default = 0.5  # type: ignore[misc]

    def test_invalid_param_spec_errors(self):
        with pytest.raises(ValueError, match="non-empty string"):
            ParamSpec("", default=1.0)
        with pytest.raises(ValueError, match="non-empty string"):
            ParamSpec(123, default=1.0)  # type: ignore[arg-type]
        for bad_default in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="finite"):
                ParamSpec("x", default=bad_default)
        with pytest.raises(ValueError, match="2-tuple"):
            ParamSpec("x", default=1.0, bounds=(0.0, 1.0, 2.0))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite low < high"):
            ParamSpec("x", default=1.0, bounds=(1.0, 1.0))
        with pytest.raises(ValueError, match="finite low < high"):
            ParamSpec("x", default=1.0, bounds=(2.0, 0.0))
        with pytest.raises(ValueError, match="finite low < high"):
            ParamSpec("x", default=1.0, bounds=(-math.inf, 2.0))
        with pytest.raises(ValueError, match="outside bounds"):
            ParamSpec("x", default=-0.1, bounds=(0.0, 1.0))
        with pytest.raises(ValueError, match="outside bounds"):
            ParamSpec("x", default=1.1, bounds=(0.0, 1.0))

    def test_param_spec_dict_roundtrip(self):
        for p in (
            ParamSpec("a", 1.2, (0.0, 3.0), "Msun", "halo mass", False),
            ParamSpec("b", -2.0, None, "", "unbounded", True),
        ):
            d = p.to_dict()
            assert ParamSpec.from_dict(d) == p

    def test_param_spec_from_dict_errors_and_list_hashability(self):
        with pytest.raises(ValueError, match="2-tuple"):
            ParamSpec.from_dict({"name": "x", "default": 1.0, "bounds": [0.0, 1.0, 2.0]})
        with pytest.raises(ValueError, match="must be a string"):
            ParamSpec.from_dict({"name": None, "default": 1.0})

        p_list = ParamSpec("x", default=0.5, bounds=[0.0, 1.0])  # type: ignore[arg-type]
        assert p_list.bounds == (0.0, 1.0)
        assert isinstance(hash(p_list), int)
        assert p_list in {p_list}


class TestModelSpec:
    def test_properties_defaults_and_bounds(self, sample_model_spec: ModelSpec):
        spec = sample_model_spec
        assert spec.required_params == ("alpha", "Mpeak", "z_piv", "offset")
        assert spec.free_params == ("alpha", "Mpeak", "offset")
        assert spec.fixed_params == ("z_piv",)
        assert set(spec.param_map.keys()) == set(spec.required_params)

        d1 = spec.defaults()
        d1["alpha"] = 999.0
        d2 = spec.defaults()
        assert d2["alpha"] == 1.5  # fresh copy every call

        assert spec.bounds_dict(include_fixed=False) == {
            "alpha": (0.0, 5.0),
            "Mpeak": (10.0, 15.0),
        }
        assert spec.bounds_dict(include_fixed=True) == {
            "alpha": (0.0, 5.0),
            "Mpeak": (10.0, 15.0),
            "z_piv": (0.0, 10.0),
        }

    def test_constructor_error_paths(self):
        p = ParamSpec("a", default=1.0)
        with pytest.raises(ValueError, match="non-empty string"):
            ModelSpec("", params=(p,))
        with pytest.raises(ValueError, match="non-empty string"):
            ModelSpec(None, params=(p,))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected ParamSpec"):
            ModelSpec("m", params=("not_a_param",))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Duplicate parameter"):
            ModelSpec("m", params=(ParamSpec("a", 1.0), ParamSpec("a", 2.0)))

        # List input is normalized to a tuple and remains hashable
        spec_from_list = ModelSpec(
            "m_list",
            params=[ParamSpec("a", 1.0, bounds=[0.0, 2.0]), ParamSpec("b", 2.0)],  # type: ignore[arg-type]
        )
        assert isinstance(spec_from_list.params, tuple)
        assert isinstance(hash(spec_from_list), int)
        assert spec_from_list in {spec_from_list}

    def test_validate_contracts_and_errors(self, sample_model_spec: ModelSpec):
        spec = sample_model_spec
        valid = spec.defaults()
        out = spec.validate(valid)
        assert out == valid
        assert out is not valid

        # Missing keys
        partial = {"alpha": 2.0}
        with pytest.raises(KeyError, match="Missing required"):
            spec.validate(partial)
        filled = spec.validate(partial, allow_missing=True)
        assert filled["alpha"] == 2.0
        assert filled["Mpeak"] == 12.5
        assert filled["z_piv"] == 1.0
        assert filled["offset"] == -0.25

        # Unknown / extra keys
        with_extra = {**valid, "bogus": 42.0}
        with pytest.raises(KeyError, match="Unknown parameter"):
            spec.validate(with_extra)
        kept = spec.validate(with_extra, allow_extra=True)
        assert kept["bogus"] == 42.0

        # Out of bounds
        oob = {**valid, "alpha": -0.5}
        with pytest.raises(ValueError, match="outside bounds"):
            spec.validate(oob, check_bounds=True)
        unchecked = spec.validate(oob, check_bounds=False)
        assert unchecked["alpha"] == -0.5

        # Non-finite values (rejected even when check_bounds=False)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="must be finite"):
                spec.validate({**valid, "offset": bad}, check_bounds=False)

    def test_validate_and_from_vector_purity(self, sample_model_spec: ModelSpec):
        spec = sample_model_spec

        # validate must not mutate caller dict (including allow_missing=True)
        caller_partial = {"alpha": 2.2}
        snapshot = dict(caller_partial)
        validated = spec.validate(caller_partial, allow_missing=True)
        assert caller_partial == snapshot
        validated["alpha"] = 4.9
        assert caller_partial["alpha"] == 2.2

        # from_vector must not mutate caller base dict (full and partial base)
        base = {"alpha": 1.0, "Mpeak": 11.0, "z_piv": 2.5, "offset": 0.0}
        base_snapshot = dict(base)
        unpacked = spec.from_vector(jnp.array([3.0, 13.0, 1.0]), base=base)
        assert base == base_snapshot
        npt.assert_allclose(float(unpacked["alpha"]), 3.0)
        assert unpacked["z_piv"] == 2.5
        unpacked["z_piv"] = 9.0
        assert base["z_piv"] == 2.5

        # Partial base overrides specified keys while filling omitted ones from defaults
        partial_base = {"z_piv": 3.5}
        unpacked_partial = spec.from_vector(
            jnp.array([2.0]), names=("alpha",), base=partial_base
        )
        assert partial_base == {"z_piv": 3.5}
        assert set(unpacked_partial.keys()) == set(spec.required_params)
        npt.assert_allclose(float(unpacked_partial["alpha"]), 2.0)
        assert unpacked_partial["Mpeak"] == 12.5
        assert unpacked_partial["z_piv"] == 3.5
        assert unpacked_partial["offset"] == -0.25

    def test_to_vector_from_vector_contracts_and_errors(
        self, sample_model_spec: ModelSpec
    ):
        spec = sample_model_spec
        vals = {"alpha": 2.0, "Mpeak": 13.0, "z_piv": 1.5, "offset": 0.75}

        vec = spec.to_vector(vals)
        assert vec.shape == (3,)
        assert vec.dtype == jnp.float64
        npt.assert_allclose(vec, [2.0, 13.0, 0.75])

        # Custom subset / order including fixed param
        vec_custom = spec.to_vector(vals, names=("z_piv", "alpha"))
        assert vec_custom.shape == (2,)
        assert vec_custom.dtype == jnp.float64
        npt.assert_allclose(vec_custom, [1.5, 2.0])

        # Empty vector (names=() or all-fixed model)
        vec_empty = spec.to_vector(vals, names=())
        assert vec_empty.shape == (0,)
        assert vec_empty.dtype == jnp.float64

        all_fixed = ModelSpec(
            "fixed_only", params=(ParamSpec("c", 1.0, fixed=True),)
        )
        assert all_fixed.to_vector({"c": 1.0}).shape == (0,)
        assert all_fixed.from_vector(jnp.empty((0,))) == {"c": 1.0}

        # Round-trip
        restored = spec.from_vector(vec)
        assert set(restored.keys()) == set(spec.required_params)
        for k in spec.free_params:
            assert restored[k].dtype == jnp.float64
            npt.assert_allclose(float(restored[k]), vals[k])
        assert restored["z_piv"] == 1.0  # default for fixed param
        npt.assert_allclose(spec.to_vector(restored), vec)

        # Error paths
        with pytest.raises(ValueError, match="Duplicate parameter"):
            spec.to_vector(vals, names=("alpha", "alpha"))
        with pytest.raises(ValueError, match="Duplicate parameter"):
            spec.from_vector(jnp.array([1.0, 2.0]), names=("alpha", "alpha"))
        with pytest.raises(ValueError, match="must be scalar"):
            spec.to_vector({**vals, "alpha": jnp.array([1.0, 2.0])})
        with pytest.raises(KeyError, match="Unknown parameter"):
            spec.to_vector(vals, names=("nonexistent",))
        with pytest.raises(KeyError, match="Missing parameter"):
            spec.to_vector({"alpha": 1.0})
        with pytest.raises(KeyError, match="Unknown parameter"):
            spec.from_vector(jnp.array([1.0]), names=("nonexistent",))
        with pytest.raises(ValueError, match="Expected 1D vector"):
            spec.from_vector(jnp.array([1.0, 2.0]))  # wrong length
        with pytest.raises(ValueError, match="Expected 1D vector"):
            spec.from_vector(jnp.ones((1, 3)))  # 2D
        with pytest.raises(ValueError, match="Expected 1D vector"):
            spec.from_vector(jnp.asarray(1.0))  # 0D

    def test_to_vector_from_vector_jit_and_vmap(self, sample_model_spec: ModelSpec):
        spec = sample_model_spec

        # Single-sample jit round-trip
        v0 = jnp.array([2.5, 12.2, -0.4], dtype=jnp.float64)
        jit_from = jax.jit(spec.from_vector)
        jit_to = jax.jit(spec.to_vector)

        d_eager = spec.from_vector(v0)
        d_jit = jit_from(v0)
        for k in spec.required_params:
            npt.assert_allclose(d_jit[k], d_eager[k], rtol=1e-14, atol=1e-14)
        npt.assert_allclose(jit_to(d_jit), v0, rtol=1e-14, atol=1e-14)

        # Batched vmap over parameter vectors
        v_batch = jnp.array(
            [
                [1.0, 11.5, -0.5],
                [2.0, 12.5, 0.0],
                [3.5, 13.5, 0.5],
                [4.0, 14.0, 1.0],
            ],
            dtype=jnp.float64,
        )
        dict_batch = jax.vmap(spec.from_vector)(v_batch)
        assert dict_batch["alpha"].shape == (4,)
        assert dict_batch["Mpeak"].shape == (4,)
        assert dict_batch["offset"].shape == (4,)
        assert dict_batch["alpha"].dtype == jnp.float64
        npt.assert_allclose(dict_batch["z_piv"], np.full((4,), 1.0), rtol=1e-14)

        v_roundtrip = jax.jit(jax.vmap(spec.to_vector))(dict_batch)
        assert v_roundtrip.shape == (4, 3)
        assert v_roundtrip.dtype == jnp.float64
        npt.assert_allclose(v_roundtrip, v_batch, rtol=1e-14, atol=1e-14)

    def test_model_spec_dict_roundtrip(self, sample_model_spec: ModelSpec):
        d = sample_model_spec.to_dict()
        assert ModelSpec.from_dict(d) == sample_model_spec


class TestModelRegistry:
    def test_register_lookup_list_and_overwrite(self, sample_model_spec: ModelSpec):
        reg: ModelRegistry = ModelRegistry("sfr")
        assert len(reg) == 0
        assert "M21" not in reg
        assert reg.list_models() == []

        def fn1(p):
            return p["alpha"]

        def fn2(p):
            return 2.0 * p["alpha"]
        spec2 = ModelSpec("alt", params=(ParamSpec("beta", 0.5),))

        returned = reg.register("M21", fn1, sample_model_spec)
        assert returned is fn1
        reg.register("A01", fn2, spec2)

        assert len(reg) == 2
        assert "M21" in reg
        assert reg.list_models() == ["A01", "M21"]
        assert reg.get("M21") is fn1
        assert reg.get_spec("M21") == sample_model_spec
        assert reg.required_params("M21") == sample_model_spec.required_params

        # Duplicate registration fails without overwrite=True
        with pytest.raises(ValueError, match="already registered"):
            reg.register("M21", fn2, spec2)

        # overwrite=True succeeds and updates both callable and spec
        reg.register("M21", fn2, spec2, overwrite=True)
        assert reg.get("M21") is fn2
        assert reg.get_spec("M21") == spec2
        assert reg.required_params("M21") == ("beta",)

    def test_registry_error_paths(self, sample_model_spec: ModelSpec):
        reg: ModelRegistry = ModelRegistry("hod")
        def fn(p):
            return p
        with pytest.raises(ValueError, match="non-empty string"):
            reg.register("", fn, sample_model_spec)
        with pytest.raises(ValueError, match="non-empty string"):
            reg.register(42, fn, sample_model_spec)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected ModelSpec"):
            reg.register("m", fn, {"not": "a_spec"})  # type: ignore[arg-type]
        with pytest.raises(KeyError, match="Unknown hod model"):
            reg.get("missing")
        with pytest.raises(KeyError, match="Unknown hod model"):
            reg.get_spec("missing")
        with pytest.raises(KeyError, match="Unknown hod model"):
            reg.required_params("missing")


class TestConfigIO:
    @pytest.mark.parametrize("ext", [".yaml", ".yml", ".json", ".YAML", ".JSON"])
    def test_yaml_and_json_roundtrip_with_jax_numpy_and_specs(
        self, tmp_path: Path, sample_model_spec: ModelSpec, ext: str
    ):
        payload = {
            "model_spec": sample_model_spec.to_dict(),
            "single_param": sample_model_spec.params[0].to_dict(),
            "jax_scalar": jnp.float64(3.25),
            "jax_array": jnp.array([1.0, 2.5, -4.0], dtype=jnp.float64),
            "np_float": np.float64(7.5),
            "np_int": np.int64(12),
            "np_bool": np.bool_(True),
            "np_array": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "tuple_vals": (1, 2, 3),
            "nested": {"rel_path": Path("configs/sub.yaml")},
        }
        dest = tmp_path / "nested_dir" / f"config{ext}"
        written = save_config(payload, dest)
        assert written == dest
        assert dest.exists()

        loaded = load_config(dest)
        assert ModelSpec.from_dict(loaded["model_spec"]) == sample_model_spec
        assert (
            ParamSpec.from_dict(loaded["single_param"]) == sample_model_spec.params[0]
        )
        assert loaded["jax_scalar"] == pytest.approx(3.25)
        assert loaded["jax_array"] == [1.0, 2.5, -4.0]
        assert loaded["np_float"] == pytest.approx(7.5)
        assert loaded["np_int"] == 12
        assert loaded["np_bool"] is True
        assert loaded["np_array"] == [[1.0, 2.0], [3.0, 4.0]]
        assert loaded["tuple_vals"] == [1, 2, 3]
        assert loaded["nested"]["rel_path"] == "configs/sub.yaml"

    def test_config_io_error_paths(self, tmp_path: Path):
        # Unsupported extension on save
        for bad_name in ("cfg.toml", "cfg.txt", "cfg_no_ext"):
            with pytest.raises(ValueError, match="Unsupported config format"):
                save_config({"a": 1}, tmp_path / bad_name)

        # Missing file on load
        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config(tmp_path / "does_not_exist.yaml")

        # Unsupported extension on load (existing file)
        bad_file = tmp_path / "data.txt"
        bad_file.write_text("a: 1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported config format"):
            load_config(bad_file)

        # Non-mapping root documents in JSON and YAML
        json_list = tmp_path / "list.json"
        json_list.write_text("[1, 2, 3]\n", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level mapping"):
            load_config(json_list)

        yaml_list = tmp_path / "list.yaml"
        yaml_list.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level mapping"):
            load_config(yaml_list)

        yaml_empty = tmp_path / "empty.yml"
        yaml_empty.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level mapping"):
            load_config(yaml_empty)


# ===========================================================================
# 6. CosmologyGrid & Cosmology.to_jax_grid()
# ===========================================================================


class TestCosmologyGrid:
    def test_from_arrays_shapes_dtypes_and_derived_fields(
        self, synthetic_cosmo_grid: CosmologyGrid
    ):
        g = synthetic_cosmo_grid
        assert (g.Nz, g.Nk, g.NMh) == (3, 5, 4)
        assert g.use_little_h is False
        assert g.c_km_s == pytest.approx(299792.458)

        # Frozen immutability
        with pytest.raises(FrozenInstanceError):
            g.use_little_h = True  # type: ignore[misc]

        expected_shapes = {
            "z": (3,),
            "k": (5,),
            "Mh": (4,),
            "log10Mh": (4,),
            "chi": (3,),
            "dchi_dz": (3,),
            "Hz": (3,),
            "geom_factor": (3,),
            "H0": (),
            "h": (),
            "Om0": (),
            "Ode0": (),
            "Ob_z": (3,),
            "Om_z": (3,),
            "rho_crit": (3,),
            "mean_density0": (),
            "pk_grid": (5, 3),
            "pk_cb_grid": (5, 3),
            "dlnpk_dlnk": (5, 3),
            "hmf_grid": (4, 3),
            "Ocb0": (),
            "Onu0": (),
            "Ocb_z": (3,),
            "Onu_z": (3,),
            "mean_cb_density0": (),
            "mnu": (),
            "w_log10Mh": (4,),
            "w_z": (3,),
            "w_lnk": (5,),
        }
        for field_name, exp_shape in expected_shapes.items():
            arr = getattr(g, field_name)
            assert arr.shape == exp_shape, f"{field_name}: {arr.shape} != {exp_shape}"
            assert arr.dtype == jnp.float64, f"{field_name}: dtype={arr.dtype}"

        # Verify derived fields
        npt.assert_allclose(g.h, g.H0 / 100.0, rtol=1e-14)
        npt.assert_allclose(g.log10Mh, jnp.log10(g.Mh), rtol=1e-14)
        npt.assert_allclose(g.dchi_dz, g.c_km_s / g.Hz, rtol=1e-14)
        npt.assert_allclose(g.geom_factor, g.dchi_dz / (g.chi**2), rtol=1e-14)

        # Verify use_little_h=True scales auto-derived dchi_dz by h
        g_h = CosmologyGrid.from_arrays(
            **_make_synthetic_grid_kwargs(use_little_h=True)
        )
        assert g_h.use_little_h is True
        npt.assert_allclose(g_h.dchi_dz, (g_h.c_km_s / g_h.Hz) * g_h.h, rtol=1e-14)

    def test_from_arrays_promotes_float32_inputs_to_float64(self):
        kw = _make_synthetic_grid_kwargs()
        kw["z"] = kw["z"].astype(np.float32)
        kw["pk_grid"] = kw["pk_grid"].astype(np.float32)
        kw["H0"] = np.float32(67.66)
        g = CosmologyGrid.from_arrays(**kw)
        for leaf in jax.tree_util.tree_leaves(g):
            assert leaf.dtype == jnp.float64

    def test_from_arrays_shape_validation_errors(self):
        # Non-1D axes
        for axis_key in ("z", "k", "Mh"):
            kw = _make_synthetic_grid_kwargs()
            kw[axis_key] = np.ones((2, 2))
            with pytest.raises(ValueError, match="must be 1D"):
                CosmologyGrid.from_arrays(**kw)

        # Length < 2 on z, k, Mh
        for axis_key in ("z", "k", "Mh"):
            kw = _make_synthetic_grid_kwargs()
            kw[axis_key] = np.array([1.0])
            with pytest.raises(ValueError, match="length >= 2"):
                CosmologyGrid.from_arrays(**kw)

        # Wrong shapes for 1D/2D grid fields (explicit geom_factor isolates validation)
        bad_grid_fields = {
            "log10Mh": np.ones((2,)),
            "geom_factor": np.ones((2,)),
            "Ob_z": np.ones((2,)),
            "Om_z": np.ones((2,)),
            "rho_crit": np.ones((2,)),
            "dlnpk_dlnk": np.ones((2,)),
            "pk_grid": np.ones((3, 5)),  # transposed (Nz, Nk) instead of (Nk, Nz)
            "hmf_grid": np.ones((3, 4)),  # transposed (Nz, NMh) instead of (NMh, Nz)
        }
        for field_name, bad_val in bad_grid_fields.items():
            kw = _make_synthetic_grid_kwargs()
            kw[field_name] = bad_val
            with pytest.raises(ValueError, match=f"CosmologyGrid.{field_name}"):
                CosmologyGrid.from_arrays(**kw)

        # Non-scalar cosmology constants
        for scalar_name in ("H0", "Om0", "Ode0", "mean_density0"):
            kw = _make_synthetic_grid_kwargs()
            kw[scalar_name] = np.array([1.0])
            with pytest.raises(ValueError, match="must be scalar"):
                CosmologyGrid.from_arrays(**kw)

        # Mismatched explicit quadrature weights
        for w_name in ("w_log10Mh", "w_z", "w_lnk"):
            kw = _make_synthetic_grid_kwargs()
            kw[w_name] = np.ones((99,))
            with pytest.raises(ValueError, match="Quadrature weight shapes mismatch"):
                CosmologyGrid.from_arrays(**kw)

    @pytest.mark.parametrize("field_name", ["chi", "Hz", "dchi_dz"])
    def test_from_arrays_bad_distance_shape_raises_value_error(self, field_name: str):
        """Mismatched distance/Hubble array shapes raise ValueError before derivation."""
        kw = _make_synthetic_grid_kwargs()
        kw[field_name] = np.ones((2,))
        with pytest.raises(ValueError, match=f"CosmologyGrid.{field_name}"):
            CosmologyGrid.from_arrays(**kw)

    def test_from_arrays_non_scalar_H0_with_little_h_raises_value_error(self):
        """Non-scalar H0 raises ValueError before scaling dchi_dz by h."""
        kw = _make_synthetic_grid_kwargs(use_little_h=True)
        kw["H0"] = np.array([67.66, 70.0])
        with pytest.raises(ValueError, match="CosmologyGrid.H0"):
            CosmologyGrid.from_arrays(**kw)

    @pytest.mark.parametrize("field_name", ["k", "Mh", "chi", "Hz"])
    @pytest.mark.parametrize("bad_val", [0.0, -1.0])
    def test_from_arrays_non_positive_grids_raise_value_error(
        self, field_name: str, bad_val: float
    ):
        kw = _make_synthetic_grid_kwargs()
        arr = kw[field_name].copy()
        arr[0] = bad_val
        kw[field_name] = arr
        with pytest.raises(ValueError, match=f"CosmologyGrid.{field_name}"):
            CosmologyGrid.from_arrays(**kw)

    def test_from_arrays_inside_jit_and_grad(self):
        kw = _make_synthetic_grid_kwargs(use_little_h=True)
        chi0 = jnp.asarray(kw["chi"], dtype=jnp.float64)
        hz0 = jnp.asarray(kw["Hz"], dtype=jnp.float64)
        h0_val = jnp.asarray(kw["H0"], dtype=jnp.float64)

        def build_grid(chi, hz, h0):
            return CosmologyGrid.from_arrays(
                **{**kw, "chi": chi, "Hz": hz, "H0": h0}
            )

        eager = build_grid(chi0, hz0, h0_val)
        jitted = jax.jit(build_grid)(chi0, hz0, h0_val)
        assert jitted.use_little_h is True
        for a, b in zip(
            jax.tree_util.tree_leaves(eager), jax.tree_util.tree_leaves(jitted)
        ):
            npt.assert_allclose(b, a, rtol=1e-14, atol=1e-14)

        def loss(chi, hz, h0):
            g = build_grid(chi, hz, h0)
            return jnp.sum(g.geom_factor)

        g_chi, g_hz, g_h0 = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(
            chi0, hz0, h0_val
        )
        assert g_chi.shape == chi0.shape and g_chi.dtype == jnp.float64
        assert g_hz.shape == hz0.shape and g_hz.dtype == jnp.float64
        assert g_h0.shape == () and g_h0.dtype == jnp.float64
        assert np.all(np.isfinite(g_chi)) and np.all(np.isfinite(g_hz))
        assert np.isfinite(float(g_h0))
        # Analytic check: d/dH0 sum((c/Hz)*(H0/100)/chi^2) = sum(geom_factor) / H0
        npt.assert_allclose(g_h0, jnp.sum(eager.geom_factor) / h0_val, rtol=1e-13)

    def test_pytree_flatten_unflatten_tree_map_jit_and_vmap(
        self, synthetic_cosmo_grid: CosmologyGrid
    ):
        g = synthetic_cosmo_grid

        # Flatten / unflatten preserves all 29 leaves and static aux metadata
        leaves, treedef = jax.tree_util.tree_flatten(g)
        assert len(leaves) == 29
        restored = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(restored, CosmologyGrid)
        assert restored.use_little_h == g.use_little_h
        assert restored.c_km_s == g.c_km_s
        for a, b in zip(leaves, jax.tree_util.tree_leaves(restored)):
            npt.assert_array_equal(a, b)

        # tree_map transforms array leaves and preserves aux metadata
        scaled = jax.tree_util.tree_map(lambda x: 2.0 * x, g)
        assert isinstance(scaled, CosmologyGrid)
        assert scaled.use_little_h == g.use_little_h
        assert scaled.c_km_s == g.c_km_s
        npt.assert_allclose(scaled.pk_grid, 2.0 * g.pk_grid)

        # Passing CosmologyGrid into jax.jit
        def contract_pk(grid: CosmologyGrid, scale: jax.Array) -> jax.Array:
            # Integrate pk_grid over z using grid.w_z, scaled by parameter
            res = scale * simpson_integrate(grid.pk_grid, grid.w_z, axis=-1)
            return res * (grid.h if grid.use_little_h else 1.0)

        scale_val = jnp.float64(1.75)
        eager = contract_pk(g, scale_val)
        jitted = jax.jit(contract_pk)(g, scale_val)
        assert jitted.shape == (g.Nk,)
        assert jitted.dtype == jnp.float64
        npt.assert_allclose(jitted, eager, rtol=1e-14, atol=1e-14)

        # Static aux_data triggers separate trace when use_little_h differs
        g_h = CosmologyGrid.from_arrays(
            **_make_synthetic_grid_kwargs(use_little_h=True)
        )
        jitted_h = jax.jit(contract_pk)(g_h, scale_val)
        npt.assert_allclose(jitted_h, contract_pk(g_h, scale_val), rtol=1e-14)
        npt.assert_allclose(jitted_h, jitted * g_h.h, rtol=1e-14)

        # vmap over parameter batch with fixed CosmologyGrid
        scales = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float64)
        vmapped = jax.jit(jax.vmap(contract_pk, in_axes=(None, 0)))(g, scales)
        assert vmapped.shape == (3, g.Nk)
        npt.assert_allclose(vmapped[1], contract_pk(g, jnp.float64(1.0)), rtol=1e-14)

        # vmap over batched CosmologyGrid pytree
        g_batch = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), g, scaled)
        vmap_grids = jax.jit(jax.vmap(contract_pk, in_axes=(0, None)))(
            g_batch, jnp.float64(1.0)
        )
        assert vmap_grids.shape == (2, g.Nk)
        npt.assert_allclose(
            vmap_grids[0], contract_pk(g, jnp.float64(1.0)), rtol=1e-14
        )
        npt.assert_allclose(
            vmap_grids[1], contract_pk(scaled, jnp.float64(1.0)), rtol=1e-14
        )

    def test_cosmology_to_jax_grid_integration_tiny(self):
        z = np.array([0.5, 1.0], dtype=np.float64)
        k = np.geomspace(1e-2, 1.0, 5, dtype=np.float64)
        mh = np.geomspace(1e11, 1e14, 4, dtype=np.float64)

        cosmo = Cosmology(z, k, mh, use_little_h=False)
        grid = cosmo.to_jax_grid()

        assert isinstance(grid, CosmologyGrid)
        assert (grid.Nz, grid.Nk, grid.NMh) == (2, 5, 4)
        assert grid.use_little_h is False
        assert grid.c_km_s == pytest.approx(float(cosmo.c))

        for leaf in jax.tree_util.tree_leaves(grid):
            assert leaf.dtype == jnp.float64
            assert np.all(np.isfinite(leaf))

        npt.assert_allclose(grid.z, cosmo.z, rtol=1e-14)
        npt.assert_allclose(grid.k, cosmo.k, rtol=1e-14)
        npt.assert_allclose(grid.Mh, cosmo.Mh, rtol=1e-14)
        npt.assert_allclose(grid.log10Mh, cosmo.log10Mh, rtol=1e-14)
        npt.assert_allclose(grid.chi, cosmo.chi, rtol=1e-14)
        npt.assert_allclose(grid.dchi_dz, cosmo.dchi_dz, rtol=1e-14)
        npt.assert_allclose(grid.Hz, cosmo.Hz, rtol=1e-14)
        npt.assert_allclose(grid.geom_factor, cosmo.geom_factor, rtol=1e-14)
        npt.assert_allclose(grid.H0, cosmo.H0, rtol=1e-14)
        npt.assert_allclose(grid.h, cosmo.H0 / 100.0, rtol=1e-14)
        npt.assert_allclose(grid.Om0, cosmo.Om0, rtol=1e-14)
        npt.assert_allclose(grid.Ode0, cosmo.Ode0, rtol=1e-14)
        npt.assert_allclose(grid.Ob_z, cosmo.Ob_z, rtol=1e-14)
        npt.assert_allclose(grid.Om_z, cosmo.Om_z, rtol=1e-14)
        npt.assert_allclose(grid.rho_crit, cosmo.rho_crit, rtol=1e-14)
        npt.assert_allclose(grid.mean_density0, cosmo.mean_density0, rtol=1e-14)
        npt.assert_allclose(grid.pk_grid, cosmo.pk_grid, rtol=1e-14)
        npt.assert_allclose(grid.dlnpk_dlnk, cosmo.dlnpk_dlnk, rtol=1e-14)
        npt.assert_allclose(grid.hmf_grid, cosmo.hmf_grid, rtol=1e-14)

        # Quadrature weights integrate constant 1 over each grid domain
        npt.assert_allclose(float(jnp.sum(grid.w_z)), z[-1] - z[0], rtol=1e-14)
        npt.assert_allclose(
            float(jnp.sum(grid.w_log10Mh)),
            np.log10(mh[-1]) - np.log10(mh[0]),
            rtol=1e-14,
        )
        npt.assert_allclose(
            float(jnp.sum(grid.w_lnk)),
            np.log(k[-1]) - np.log(k[0]),
            rtol=1e-14,
        )

    def test_cosmology_to_jax_grid_integration_tiny_little_h(self):
        z = np.array([0.5, 1.0], dtype=np.float64)
        k = np.geomspace(1e-2, 1.0, 5, dtype=np.float64)
        mh = np.geomspace(1e11, 1e14, 4, dtype=np.float64)

        cosmo = Cosmology(z, k, mh, use_little_h=True)
        grid = cosmo.to_jax_grid()

        assert isinstance(grid, CosmologyGrid)
        assert (grid.Nz, grid.Nk, grid.NMh) == (2, 5, 4)
        assert grid.use_little_h is True
        assert grid.c_km_s == pytest.approx(float(cosmo.c))

        for leaf in jax.tree_util.tree_leaves(grid):
            assert leaf.dtype == jnp.float64
            assert np.all(np.isfinite(leaf))

        npt.assert_allclose(grid.chi, cosmo.chi, rtol=1e-14)
        npt.assert_allclose(grid.dchi_dz, cosmo.dchi_dz, rtol=1e-14)
        npt.assert_allclose(
            grid.dchi_dz, (grid.c_km_s / grid.Hz) * grid.h, rtol=1e-14
        )
        npt.assert_allclose(
            grid.geom_factor, grid.dchi_dz / (grid.chi**2), rtol=1e-14
        )
        npt.assert_allclose(grid.geom_factor, cosmo.geom_factor, rtol=1e-14)
        npt.assert_allclose(grid.pk_grid, cosmo.pk_grid, rtol=1e-14)
        npt.assert_allclose(grid.hmf_grid, cosmo.hmf_grid, rtol=1e-14)
