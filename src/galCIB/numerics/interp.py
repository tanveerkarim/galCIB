"""Vectorized 1D linear interpolation helpers for fixed and dynamic JAX grids.

In Phase 1 (fixed cosmology), Limber wavenumber grids ``k(ell, z)`` and filter
bandpass grids are constant during HMC/NUTS sampling. Precomputing linear
interpolation indices and blend weights once via :func:`precompute_interp1d`
replaces repeated ``np.interp`` loops with a single gather + linear blend
(``apply_interp1d``) that differentiates cleanly w.r.t. the tabulated values.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Interp1DWeights:
    """Precomputed 1D linear interpolation indices and blend weights.

    Attributes:
        idx_lo: Integer lower-bracket indices into ``x_src`` (shape ``S``).
        idx_hi: Integer upper-bracket indices into ``x_src`` (shape ``S``).
        weight: Float blend factors in ``[0, 1]`` (shape ``S``), such that
            ``y_dst = (1 - weight) * y_src[idx_lo] + weight * y_src[idx_hi]``.
        in_bounds: Boolean mask indicating ``x_src[0] <= x_dst <= x_src[-1]``
            (shape ``S``), used when zero-fill outside bounds is requested.
        n_src: Static length of the source abscissa ``x_src`` used to validate
            ``y_src.shape[axis]`` in :func:`apply_interp1d`.
    """

    idx_lo: Array
    idx_hi: Array
    weight: Array
    in_bounds: Array
    n_src: int

    def tree_flatten(self) -> tuple[tuple[Array, ...], int]:
        return (self.idx_lo, self.idx_hi, self.weight, self.in_bounds), self.n_src

    @classmethod
    def tree_unflatten(
        cls, aux_data: int, children: tuple[Array, ...]
    ) -> "Interp1DWeights":
        return cls(*children, n_src=aux_data)


def precompute_interp1d(x_src: Array, x_dst: Array) -> Interp1DWeights:
    """Precompute linear interpolation indices and weights from ``x_src`` to ``x_dst``.

    Matches ``numpy.interp`` edge clamping by default when applied with
    :func:`apply_interp1d` (and supports optional zero-fill outside
    ``[x_src[0], x_src[-1]]`` via ``fill_zero=True`` to match
    ``np.interp(..., left=0.0, right=0.0)``).

    Args:
        x_src: 1D strictly increasing source abscissa of shape ``(N_src,)``
            with ``N_src >= 2``.
        x_dst: Target coordinates of arbitrary shape ``S``.

    Returns:
        :class:`Interp1DWeights` pytree with arrays of shape ``S``.

    Raises:
        ValueError: If ``x_src`` is not 1D, has fewer than 2 points, or is not
            strictly increasing.
    """
    xs = jnp.asarray(x_src, dtype=jnp.float64)
    xd = jnp.asarray(x_dst, dtype=jnp.float64)
    if xs.ndim != 1:
        raise ValueError(f"x_src must be 1D, got shape {xs.shape}")
    if xs.shape[0] < 2:
        raise ValueError(f"x_src must have at least 2 points, got {xs.shape[0]}")
    try:
        all_finite = bool(jnp.all(jnp.isfinite(xs)))
        strictly_inc = bool(jnp.all(jnp.diff(xs) > 0.0))
    except jax.errors.TracerBoolConversionError:
        all_finite = True
        strictly_inc = True
    if not all_finite:
        raise ValueError("x_src must contain only finite coordinates.")
    if not strictly_inc:
        raise ValueError("x_src must be strictly increasing.")

    n = int(xs.shape[0])
    in_bounds = (xd >= xs[0]) & (xd <= xs[-1])

    # Clamp coordinates for bracket lookup (reproduces np.interp clamping).
    xd_clamped = jnp.clip(xd, xs[0], xs[-1])
    idx_hi = jnp.searchsorted(xs, xd_clamped, side="right")
    idx_hi = jnp.clip(idx_hi, 1, n - 1)
    idx_lo = idx_hi - 1

    x0 = xs[idx_lo]
    x1 = xs[idx_hi]
    dx = x1 - x0
    # Scale only at extreme exponent boundaries: 0.5 prevents x1 - x0 overflow
    # near DBL_MAX ([-1e308, 1e308]), while 1e200 avoids subnormal FTZ near DBL_MIN.
    scale = jnp.where(~jnp.isfinite(dx), 0.5, jnp.where(dx < 1e-200, 1e200, 1.0))
    weight = (xd_clamped * scale - x0 * scale) / (x1 * scale - x0 * scale)
    return Interp1DWeights(
        idx_lo=idx_lo,
        idx_hi=idx_hi,
        weight=weight,
        in_bounds=in_bounds,
        n_src=n,
    )


def apply_interp1d(
    y_src: Array,
    weights: Interp1DWeights,
    axis: int = -1,
    fill_zero: bool = False,
) -> Array:
    """Apply precomputed :class:`Interp1DWeights` along ``axis`` of ``y_src``.

    Differentiable with respect to ``y_src`` and compatible with ``jax.jit``
    and ``jax.vmap``.

    Args:
        y_src: Tabulated values with ``y_src.shape[axis] == N_src``.
        weights: Precomputed :class:`Interp1DWeights` of target shape ``S``.
        axis: Axis of ``y_src`` corresponding to ``x_src``. Defaults to ``-1``.
        fill_zero: If ``True``, set out-of-bounds target values to ``0.0``
            (matching ``np.interp(..., left=0.0, right=0.0)``). If ``False``,
            clamp to boundary values (matching default ``np.interp``).

    Returns:
        Interpolated array where ``axis`` is replaced by ``weights.weight.shape``.
    """
    y = jnp.asarray(y_src)
    if y.ndim < 1:
        raise ValueError(f"y_src must be at least 1D, got shape {y.shape}.")
    if not (-y.ndim <= axis < y.ndim):
        raise ValueError(f"axis {axis} is out of bounds for y_src with ndim={y.ndim}.")
    axis_norm = axis % y.ndim
    if y.shape[axis_norm] != weights.n_src:
        raise ValueError(
            f"y_src.shape[{axis_norm}] ({y.shape[axis_norm]}) does not match "
            f"weights.n_src ({weights.n_src})."
        )

    y_lo = jnp.take(y, weights.idx_lo, axis=axis_norm)
    y_hi = jnp.take(y, weights.idx_hi, axis=axis_norm)

    # Broadcast weight to align with the replaced axis slice.
    n_target = weights.weight.ndim
    n_after = y.ndim - axis_norm - 1
    w_shape = (1,) * axis_norm + weights.weight.shape + (1,) * n_after
    w = weights.weight.astype(y.dtype).reshape(w_shape)

    # Convex blend preserves exact endpoints (w=0, w=1) and non-negativity
    # for high-dynamic-range power spectra and halo mass functions.
    # Exact-knot guards avoid 0 * inf = nan if an unused adjacent knot is non-finite.
    blend = (1.0 - w) * y_lo + w * y_hi
    out = jnp.where(w == 0.0, y_lo, jnp.where(w == 1.0, y_hi, blend))
    if fill_zero:
        # Preserve NaN targets (matching np.interp/jnp.interp) while zeroing finite OOB.
        mask = weights.in_bounds.reshape(w_shape) | jnp.isnan(w)
        out = jnp.where(mask, out, jnp.zeros((), dtype=y.dtype))
    assert out.ndim == y.ndim - 1 + n_target
    return out


def interp1d(
    x_dst: Array,
    x_src: Array,
    y_src: Array,
    left: float | None = None,
    right: float | None = None,
) -> Array:
    """Differentiable 1D linear interpolation on dynamic grids (Phase 2 ready).

    Thin wrapper around ``jax.numpy.interp`` for cases where ``x_src`` or
    ``x_dst`` varies during differentiation (e.g., cosmology-varying ``chi(z)``).

    Args:
        x_dst: Target coordinates of any shape.
        x_src: 1D strictly increasing source coordinates of shape ``(N_src,)``.
        y_src: 1D source values of shape ``(N_src,)``.
        left: Value to return for ``x_dst < x_src[0]`` (default: ``y_src[0]``).
        right: Value to return for ``x_dst > x_src[-1]`` (default: ``y_src[-1]``).

    Returns:
        Interpolated values matching ``x_dst.shape``.
    """
    return jnp.interp(x_dst, x_src, y_src, left=left, right=right)
