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


def _cartwright_last_panel(h0: Array, h1: Array) -> tuple[Array, Array, Array]:
    """Overflow-safe Cartwright parabolic end-panel weights ``(alpha, beta, eta)``.

    Supports both strictly increasing (``h0, h1 > 0``) and strictly decreasing
    (``h0, h1 < 0``) grids, switches branchlessly on ``|h1| <= |h0|`` to avoid
    ``r^2`` / ``2*r`` overflow for extreme aspect ratios (``|h1/h0| >= 1e103``),
    and guards invalid spacings via ``stop_gradient`` + double-``jnp.where``.
    Note that extreme aspect ratios ``r = max(|h1/h0|, |h0/h1|) >> 1`` stay
    finite (no overflow) but intrinsically lose ``~r * eps_mach`` relative
    accuracy due to ``beta - eta`` cancellation (same limitation as
    ``scipy.integrate.simpson``); physical grids have ``r ~ O(1)``.
    """
    h0_r = jax.lax.stop_gradient(h0)
    h1_r = jax.lax.stop_gradient(h1)
    same_sign = ((h0_r > 0.0) & (h1_r > 0.0)) | ((h0_r < 0.0) & (h1_r < 0.0))
    valid = jnp.isfinite(h0_r) & jnp.isfinite(h1_r) & same_sign
    safe_h0 = jnp.where(valid, h0, 1.0)
    safe_h1 = jnp.where(valid, h1, 1.0)
    use_r = jnp.abs(jax.lax.stop_gradient(safe_h1)) <= jnp.abs(
        jax.lax.stop_gradient(safe_h0)
    )
    r_s = jnp.where(use_r, safe_h1 / safe_h0, 1.0)
    ir_s = jnp.where(use_r, 1.0, safe_h0 / safe_h1)
    alpha = jnp.where(
        use_r,
        (safe_h1 / 6.0) * (2.0 * r_s + 3.0) / (r_s + 1.0),
        (safe_h1 / 6.0) * (2.0 + 3.0 * ir_s) / (1.0 + ir_s),
    )
    beta = jnp.where(
        use_r,
        (safe_h1 / 6.0) * (r_s + 3.0),
        (safe_h1 / 6.0) * ((safe_h1 / safe_h0) + 3.0),
    )
    eta = jnp.where(
        use_r,
        (safe_h1 / 6.0) * (r_s * r_s) / (r_s + 1.0),
        ((safe_h1 / 6.0) / (1.0 + ir_s)) * (safe_h1 / safe_h0),
    )
    return (
        jnp.where(valid, alpha, jnp.nan),
        jnp.where(valid, beta, jnp.nan),
        jnp.where(valid, eta, jnp.nan),
    )


def _guarded_panel_ratios(h0: Array, h1: Array) -> tuple[Array, Array, Array, Array]:
    """Return ``(safe_hsum, safe_r, safe_inv_r, valid)`` with VJP-safe guards."""
    h0_r = jax.lax.stop_gradient(h0)
    h1_r = jax.lax.stop_gradient(h1)
    same_sign = ((h0_r > 0.0) & (h1_r > 0.0)) | ((h0_r < 0.0) & (h1_r < 0.0))
    valid = jnp.isfinite(h0_r) & jnp.isfinite(h1_r) & same_sign
    safe_h0 = jnp.where(valid, h0, 1.0)
    safe_h1 = jnp.where(valid, h1, 1.0)
    safe_hsum = safe_h0 + safe_h1
    safe_r = safe_h0 / safe_h1
    safe_inv_r = safe_h1 / safe_h0
    return safe_hsum, safe_r, safe_inv_r, valid


def _basic_simpson_weights(x: Array, start: int, stop: int) -> Array:
    """Compute composite Simpson weights on slice ``x[start:stop]``.

    ``stop - start`` must be odd and >= 3 (an even number of sub-intervals).
    Matches ``scipy.integrate._quadrature._basic_simpson``.
    """
    w = jnp.zeros_like(x, dtype=jnp.float64)
    h = jnp.diff(x[start:stop])
    h0 = h[0::2]
    h1 = h[1::2]
    hsum, r, inv_r, valid = _guarded_panel_ratios(h0, h1)

    # Scale-invariant ratio form avoids h0*h1 / hsum**2 overflow/underflow
    # across the entire float64 exponent range (1e-300 .. 1e300):
    #   (h0 + h1)^2 / (h0 * h1) == r + 2 + 1/r.
    w0 = jnp.where(valid, (hsum / 6.0) * (2.0 - inv_r), jnp.nan)
    w1 = jnp.where(valid, (hsum / 6.0) * (r + 2.0 + inv_r), jnp.nan)
    w2 = jnp.where(valid, (hsum / 6.0) * (2.0 - r), jnp.nan)
    w = w.at[start : stop - 2 : 2].add(w0)
    w = w.at[start + 1 : stop - 1 : 2].add(w1)
    w = w.at[start + 2 : stop : 2].add(w2)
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
    w = _basic_simpson_weights(x_arr, 0, n - 1)
    h1 = x_arr[-1] - x_arr[-2]
    h0 = x_arr[-2] - x_arr[-3]
    alpha, beta, eta = _cartwright_last_panel(h0, h1)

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


def _parity_simpson_weights(x: Array, parity: int) -> tuple[Array, Array]:
    """Return ``(w_full, w_left)`` basic Simpson weights starting at ``parity``.

    ``w_full`` holds the composite Simpson weights over ``x[parity:stop]`` where
    ``stop - parity`` is the largest odd integer ``<= N - parity``; ``w_left``
    holds only the left-endpoint weight ``a_k`` of each 2-panel starting at
    ``k = parity, parity + 2, ...`` so slicing at ``cols == rows`` drops the
    preceding panel's right-endpoint contribution.
    """
    n = x.shape[0]
    stop = n if (n - parity) % 2 == 1 else n - 1
    zeros = jnp.zeros(n, dtype=jnp.float64)
    if stop - parity < 3:
        return zeros, zeros
    w_full = _basic_simpson_weights(x, parity, stop)
    h = jnp.diff(x[parity:stop])
    h0 = h[0::2]
    h1 = h[1::2]
    hsum, _, inv_r, valid = _guarded_panel_ratios(h0, h1)
    w0 = jnp.where(valid, (hsum / 6.0) * (2.0 - inv_r), jnp.nan)
    w_left = zeros.at[parity : stop - 2 : 2].set(w0)
    return w_full, w_left


def tail_simpson_weights(x: Array) -> Array:
    """Return upper-triangular ``(N, N)`` composite Simpson tail weight matrix.

    For every row ``i in {0, ..., N - 1}``, ``W[i, :i] == 0`` and
    ``jnp.sum(W[i] * y)`` matches ``scipy.integrate.simpson(y[i:], x=x[i:])``
    to machine precision in ``float64`` (including non-uniform grids,
    Cartwright's parabolic last panel for even suffix lengths ``m >= 4``,
    trapezoid rule at ``i = N - 2``, and ``0.0`` at ``i = N - 1``).

    Constructed via vectorized parity stencils with zero Python loops and full
    differentiability with respect to ``x``.

    Args:
        x: 1D strictly increasing coordinate grid of shape ``(N,)`` with
            ``N >= 2``. Units are preserved in the returned weights.

    Returns:
        2D ``float64`` JAX array of shape ``(N, N)`` containing tail
        quadrature weights.

    Raises:
        ValueError: If ``x`` is not 1D, has fewer than 2 points, contains
            non-finite entries, or is not strictly increasing.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"x must be 1D, got shape {x_arr.shape}")
    n = x_arr.shape[0]
    if n < 2:
        raise ValueError(f"tail_simpson_weights requires at least 2 points, got {n}")

    diffs = jnp.diff(x_arr)
    try:
        all_finite = bool(jnp.all(jnp.isfinite(x_arr)))
        strictly_inc = bool(jnp.all(diffs > 0.0))
    except jax.errors.TracerBoolConversionError:
        all_finite = True
        strictly_inc = True
    if not all_finite:
        raise ValueError("x must contain only finite grid coordinates.")
    if not strictly_inc:
        raise ValueError("x must be strictly increasing for tail quadrature.")

    if n == 2:
        h = x_arr[1] - x_arr[0]
        return jnp.array([[0.5 * h, 0.5 * h], [0.0, 0.0]], dtype=jnp.float64)

    w_full_0, w_left_0 = _parity_simpson_weights(x_arr, 0)
    w_full_1, w_left_1 = _parity_simpson_weights(x_arr, 1)

    rows = jnp.arange(n)[:, None]
    cols = jnp.arange(n)[None, :]
    even_row = (rows % 2) == 0
    w_full_row = jnp.where(even_row, w_full_0[None, :], w_full_1[None, :])
    w_left_row = jnp.where(even_row, w_left_0[None, :], w_left_1[None, :])

    w_mat = jnp.where(cols > rows, w_full_row, jnp.where(cols == rows, w_left_row, 0.0))

    # Cartwright parabolic last panel for all rows with even suffix length >= 4.
    h1_e = x_arr[-1] - x_arr[-2]
    h0_e = x_arr[-2] - x_arr[-3]
    alpha_e, beta_e, eta_e = _cartwright_last_panel(h0_e, h1_e)

    row_idx = jnp.arange(n)
    even_suffix = ((n - row_idx) % 2 == 0) & (row_idx <= n - 4)
    w_mat = w_mat.at[:, -1].add(jnp.where(even_suffix, alpha_e, 0.0))
    w_mat = w_mat.at[:, -2].add(jnp.where(even_suffix, beta_e, 0.0))
    w_mat = w_mat.at[:, -3].add(jnp.where(even_suffix, -eta_e, 0.0))

    # Exact trapezoid rule for length-2 suffix (row N-2) and zero for length-1 (row N-1).
    w_mat = (
        w_mat.at[n - 2, :]
        .set(0.0)
        .at[n - 2, n - 2]
        .set(0.5 * h1_e)
        .at[n - 2, n - 1]
        .set(0.5 * h1_e)
    )
    w_mat = w_mat.at[n - 1, :].set(0.0)
    return w_mat
