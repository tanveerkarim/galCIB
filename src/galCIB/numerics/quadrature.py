"""Differentiable fixed-grid composite Simpson quadrature in pure JAX.

On any fixed 1D grid ``x`` (uniform or non-uniform, odd or even length >= 2),
composite Simpson's rule is a linear functional ``sum_i w_i * y_i``.
Precomputing ``w = simpson_weights(x)`` turns Python quadrature loops into a
single vectorized contraction (``jnp.tensordot`` / ``jnp.einsum``) that is
exact to machine precision relative to ``scipy.integrate.simpson(y, x=x)``
and trivially differentiable via JAX autodiff.
"""

import jax
import jax.numpy as jnp
from jax import Array


def _basic_simpson_weights(x: Array, start: int, stop: int) -> Array:
    """Compute composite Simpson weights on slice ``x[start:stop]``.

    ``stop - start`` must be odd and >= 3 (an even number of sub-intervals).
    Matches ``scipy.integrate._quadrature._basic_simpson``.
    """
    w = jnp.zeros_like(x, dtype=jnp.float64)
    h = jnp.diff(x[start:stop])
    h0 = h[0::2]
    h1 = h[1::2]
    hsum = h0 + h1
    r = h0 / h1

    # Scale-invariant ratio form avoids h0*h1 / hsum**2 overflow/underflow
    # across the entire float64 exponent range (1e-300 .. 1e300):
    #   (h0 + h1)^2 / (h0 * h1) == r + 2 + 1/r.
    w = w.at[start : stop - 2 : 2].add(hsum / 6.0 * (2.0 - 1.0 / r))
    w = w.at[start + 1 : stop - 1 : 2].add(hsum / 6.0 * (r + 2.0 + 1.0 / r))
    w = w.at[start + 2 : stop : 2].add(hsum / 6.0 * (2.0 - r))
    return w


def simpson_weights(x: Array) -> Array:
    """Return 1D composite Simpson quadrature weights for grid ``x``.

    Matches ``scipy.integrate.simpson(y, x=x)`` (Cartwright's irregular-grid
    parabolic end-interval rule for even ``len(x) >= 4``, trapezoid rule for
    ``len(x) == 2``) to machine precision in ``float64``.

    Args:
        x: 1D strictly monotonic coordinate grid of shape ``(N,)`` with
            ``N >= 2``. Units are preserved in the returned weights.

    Returns:
        1D ``float64`` JAX array of quadrature weights with shape ``(N,)``
        such that ``jnp.sum(y * w)`` approximates ``int y(x) dx``.

    Raises:
        ValueError: If ``x`` is not 1D, has fewer than 2 points, or contains
            zero spacing between adjacent points.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"x must be 1D, got shape {x_arr.shape}")
    n = x_arr.shape[0]
    if n < 2:
        raise ValueError(f"simpson_weights requires at least 2 points, got {n}")

    diffs = jnp.diff(x_arr)
    try:
        all_finite = bool(jnp.all(jnp.isfinite(x_arr)))
        strictly_monotone = bool(jnp.all(diffs > 0.0) | jnp.all(diffs < 0.0))
    except jax.errors.TracerBoolConversionError:
        all_finite = True
        strictly_monotone = True
    if not all_finite:
        raise ValueError("x must contain only finite grid coordinates.")
    if not strictly_monotone:
        raise ValueError(
            "x must be strictly monotonic (no duplicate or sign-reversing spacings)."
        )

    if n == 2:
        h = x_arr[1] - x_arr[0]
        return jnp.array([0.5 * h, 0.5 * h], dtype=jnp.float64)

    if n % 2 == 1:
        return _basic_simpson_weights(x_arr, 0, n)

    # Even N >= 4: composite Simpson on x[:N-1] + Cartwright parabolic last panel.
    # Written in terms of r = h1 / h0 to avoid h1**3 / h0*h1 overflow/underflow.
    w = _basic_simpson_weights(x_arr, 0, n - 1)
    h1 = x_arr[-1] - x_arr[-2]
    h0 = x_arr[-2] - x_arr[-3]
    r = h1 / h0
    alpha = (h1 / 6.0) * (2.0 * r + 3.0) / (r + 1.0)
    beta = (h1 / 6.0) * (r + 3.0)
    eta = (h1 / 6.0) * (r * r) / (r + 1.0)

    w = w.at[-1].add(alpha)
    w = w.at[-2].add(beta)
    w = w.at[-3].add(-eta)
    return w


def simpson_integrate(y: Array, weights: Array, axis: int = -1) -> Array:
    """Integrate ``y`` along ``axis`` using precomputed Simpson ``weights``.

    Args:
        y: Array of integrand values with ``y.shape[axis] == weights.shape[0]``.
        weights: 1D quadrature weights of shape ``(N,)`` from
            :func:`simpson_weights`.
        axis: Axis along which to contract. Defaults to ``-1``.

    Returns:
        Array with ``axis`` contracted out.
    """
    y_raw = jnp.asarray(y)
    if y_raw.ndim < 1:
        raise ValueError(f"y must be at least 1D, got shape {y_raw.shape}.")
    if not (-y_raw.ndim <= axis < y_raw.ndim):
        raise ValueError(f"axis {axis} is out of bounds for y with ndim={y_raw.ndim}.")
    axis_norm = axis % y_raw.ndim
    w_raw = jnp.asarray(weights)
    dtype = jnp.result_type(y_raw.dtype, w_raw.dtype)
    y_arr = y_raw.astype(dtype)
    w_arr = w_raw.astype(dtype)
    if w_arr.ndim != 1:
        raise ValueError(f"weights must be 1D, got shape {w_arr.shape}")
    if y_arr.shape[axis_norm] != w_arr.shape[0]:
        raise ValueError(
            f"Axis {axis} length ({y_arr.shape[axis_norm]}) does not match "
            f"weights length ({w_arr.shape[0]})."
        )
    return jnp.tensordot(y_arr, w_arr, axes=([axis_norm], [0]))
