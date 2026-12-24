"""Thin, stateless, pure-JAX data-space utilities for likelihoods and Fisher forecasts.

Provides survey-agnostic bandpower window projection, preconditioned Cholesky
Gaussian log-likelihood, and exact ``jax.jacfwd`` Gauss-Newton Fisher matrices
with scale-invariant SVD degeneracy diagnostics. Contains zero NaMaster, survey
mask, prior/bijection, PPL, or hardcoded-path dependencies.

All public functions use ``float64`` precision, 100% relative internal imports,
and strictly stable public JAX APIs compatible with ``jit``, ``grad``,
``jacfwd``, and ``vmap``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
import numpy as np

from .model import HaloModel
from .numerics.config import enable_x64

enable_x64()

VALID_PRECONDITIONERS: tuple[str, ...] = ("diag", "none")
VALID_JAC_MODES: tuple[str, ...] = ("fwd", "rev")
DEFAULT_SYM_RTOL: float = 1e-8
DEFAULT_RCOND: float = 1e-12
_LOG_2PI: float = math.log(2.0 * math.pi)

__all__ = [
    "DEFAULT_RCOND",
    "DEFAULT_SYM_RTOL",
    "VALID_JAC_MODES",
    "VALID_PRECONDITIONERS",
    "CholeskyCovariance",
    "FisherDiagnostics",
    "FisherResult",
    "apply_bandpower_window",
    "bandpower_slices",
    "fisher_diagnostics",
    "fisher_from_model",
    "fisher_matrix",
    "gaussian_loglike",
    "prepare_covariance",
    "probe_scales_vector",
    "project_bandpowers",
    "whiten",
]


def _check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool (True or False), got {value!r}.")
    return value


def _check_numeric_array(value: Any, name: str) -> Array:
    """Convert ``value`` to a real JAX ``float64`` array, rejecting bool/complex."""
    raw = jnp.asarray(value)
    if jnp.issubdtype(raw.dtype, jnp.bool_):
        raise TypeError(f"{name} must be numeric, not bool.")
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued, not complex.")
    return jnp.asarray(raw, dtype=jnp.float64)


def _check_finite_real_scalar(
    value: Any, name: str, *, min_val: float = 0.0, strict: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real scalar, got {type(value).__name__}.")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be real-valued, not complex.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strict and val <= min_val:
        raise ValueError(f"{name} must be > {min_val}, got {val}.")
    if not strict and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}.")
    return val


def _check_concrete(cond_bad: Array, message: str) -> None:
    """Raise ``ValueError`` when concrete ``cond_bad`` has any ``True`` entry."""
    try:
        if bool(jnp.any(cond_bad)):
            raise ValueError(message)
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass


def _validate_contiguous_slices(
    slices: Mapping[tuple[str, str], slice],
    expected_len: int | None = None,
) -> list[tuple[tuple[str, str], slice]]:
    """Validate contiguous, 0-based, unit-step, non-overlapping probe slices."""
    if not isinstance(slices, Mapping) or not slices:
        raise ValueError("slices must be a non-empty Mapping of {probe: slice}.")
    items = list(slices.items())
    cursor = 0
    for key, sl in items:
        if not isinstance(sl, slice):
            raise TypeError(f"Slice for probe {key!r} must be a slice, got {type(sl).__name__}.")
        if sl.step not in (None, 1):
            raise ValueError(f"Slice for probe {key!r} must have unit step, got {sl!r}.")
        if sl.start is None or sl.stop is None or sl.start != cursor or sl.stop <= sl.start:
            raise ValueError(
                f"Slices must be contiguous 0-based and non-empty; got {sl!r} at "
                f"offset {cursor} for probe {key!r}."
            )
        cursor = sl.stop
    if expected_len is not None and cursor != expected_len:
        raise ValueError(
            f"Slices span length {cursor}, which does not match vector length {expected_len}."
        )
    return items


def _check_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive int, got {value!r}.")
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}.")
    return ival


def _check_unique_names(names: Sequence[str], expected_len: int, label: str) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of strings, not str/bytes.")
    out = tuple(str(n) for n in names)
    if len(out) != expected_len:
        raise ValueError(
            f"{label} length {len(out)} does not match expected length {expected_len}."
        )
    if len(set(out)) != len(out):
        raise ValueError(f"{label} must contain unique names, got {out}.")
    return out


# ---------------------------------------------------------------------------
# 1. Bandpower Window Projection
# ---------------------------------------------------------------------------


def apply_bandpower_window(cl: ArrayLike, window: ArrayLike) -> Array:
    """Project unbinned angular power spectra through a bandpower window matrix.

    Computes the exact linear contraction ``C_b = sum_ell B_{b, ell} C_ell``
    without renormalizing rows of ``window`` (preserving NaMaster beam, pixel,
    or ``ell(ell+1)/(2 pi)`` conventions).

    Args:
        cl: Unbinned power spectrum array of shape ``(..., Nell)`` (``ndim >= 1``).
        window: Bandpower window matrix of shape ``(N_bp, Nell)`` (shared across
            leading axes) or ``(..., N_bp, Nell)`` (per-channel, matching the
            trailing ``window.ndim - 2`` channel axes of ``cl``).

    Returns:
        Binned ``float64`` array of shape ``(*cl.shape[:-1], N_bp)``.
    """
    cl_arr = _check_numeric_array(cl, "cl")
    w_arr = _check_numeric_array(window, "window")
    if cl_arr.ndim < 1 or cl_arr.shape[-1] < 1:
        raise ValueError(f"cl must have shape (..., Nell) with Nell >= 1, got {cl_arr.shape}.")
    if w_arr.ndim < 2 or w_arr.shape[-2] < 1 or w_arr.shape[-1] < 1:
        raise ValueError(
            f"window must have shape (..., N_bp, Nell) with N_bp, Nell >= 1, got {w_arr.shape}."
        )
    if w_arr.shape[-1] != cl_arr.shape[-1]:
        raise ValueError(
            f"window Nell={w_arr.shape[-1]} does not match cl Nell={cl_arr.shape[-1]}."
        )
    _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(w_arr)), "window must be finite.")
    if w_arr.ndim == 2:
        return jnp.einsum("...l,bl->...b", cl_arr, w_arr)
    n_ch = w_arr.ndim - 2
    if cl_arr.ndim < n_ch + 1 or cl_arr.shape[-(n_ch + 1) : -1] != w_arr.shape[:-2]:
        raise ValueError(
            f"Per-channel window shape {w_arr.shape} is incompatible with cl shape {cl_arr.shape}."
        )
    return jnp.einsum("...bl,...l->...b", w_arr, cl_arr)


def _classify_probe_window(
    key: tuple[str, str],
    win: Any,
    slice_len: int,
    n_ell: int,
) -> tuple[str, Any, int]:
    """Validate a single probe window spec and return ``(kind, parsed, n_bp_out)``."""
    if isinstance(win, (list, tuple)):
        if slice_len % n_ell != 0:
            raise ValueError(
                f"Probe {key!r} slice length {slice_len} is not divisible by n_ell={n_ell}."
            )
        n_ch = slice_len // n_ell
        if len(win) != n_ch:
            raise ValueError(
                f"Probe {key!r} window sequence has {len(win)} entries, expected {n_ch} channels."
            )
        mats: list[Array] = []
        total = 0
        for i, item in enumerate(win):
            m = _check_numeric_array(item, f"windows[{key!r}][{i}]")
            if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] != n_ell:
                raise ValueError(
                    f"windows[{key!r}][{i}] must have shape (N_bp, {n_ell}), got {m.shape}."
                )
            _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(m)), f"windows[{key!r}][{i}] must be finite.")
            mats.append(m)
            total += int(m.shape[0])
        return "seq", tuple(mats), total

    w = _check_numeric_array(win, f"windows[{key!r}]")
    _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(w)), f"windows[{key!r}] must be finite.")
    if w.ndim == 2:
        if w.shape[0] < 1:
            raise ValueError(f"windows[{key!r}] must have N_bp >= 1, got {w.shape}.")
        if w.shape[1] == n_ell:
            if slice_len % n_ell != 0:
                raise ValueError(
                    f"Probe {key!r} slice length {slice_len} is not divisible by n_ell={n_ell}."
                )
            n_ch = slice_len // n_ell
            return "shared", w, n_ch * int(w.shape[0])
        if w.shape[1] == slice_len:
            return "block", w, int(w.shape[0])
        raise ValueError(
            f"2D windows[{key!r}] has {w.shape[1]} columns; expected n_ell={n_ell} "
            f"or slice length {slice_len}."
        )
    if w.ndim == 3:
        if slice_len % n_ell != 0:
            raise ValueError(
                f"Probe {key!r} slice length {slice_len} is not divisible by n_ell={n_ell}."
            )
        n_ch = slice_len // n_ell
        if w.shape[0] != n_ch or w.shape[1] < 1 or w.shape[2] != n_ell:
            raise ValueError(
                f"3D windows[{key!r}] must have shape ({n_ch}, N_bp, {n_ell}), got {w.shape}."
            )
        return "per_ch", w, n_ch * int(w.shape[1])
    raise ValueError(
        f"windows[{key!r}] must be 2D, 3D, or a sequence of 2D arrays; got ndim={w.ndim}."
    )


def bandpower_slices(
    slices: Mapping[tuple[str, str], slice],
    windows: Mapping[tuple[str, str], Any],
    n_ell: int,
) -> dict[tuple[str, str], slice]:
    """Compute contiguous output ``slice`` objects for :func:`project_bandpowers`.

    Args:
        slices: Ordered contiguous ``{probe: slice}`` mapping (e.g., from
            :meth:`~galCIB.model.HaloModel.vector_slices`).
        windows: Mapping with the exact same probe keys to 2D shared
            ``(N_bp, n_ell)``, 2D block ``(N_bp_probe, slice_len)``, 3D
            per-channel ``(n_ch, N_bp, n_ell)``, or a sequence of ``n_ch`` 2D
            ``(N_bp_i, n_ell)`` arrays.
        n_ell: Length of the unbinned multipole grid ``Nell``.

    Returns:
        Dictionary mapping each probe key to its contiguous output ``slice``.
    """
    n_ell_i = _check_positive_int(n_ell, "n_ell")
    items = _validate_contiguous_slices(slices)
    if not isinstance(windows, Mapping):
        raise TypeError(f"windows must be a Mapping, got {type(windows).__name__}.")
    if set(slices.keys()) != set(windows.keys()):
        missing = sorted(set(slices.keys()) - set(windows.keys()))
        extra = sorted(set(windows.keys()) - set(slices.keys()))
        raise KeyError(
            f"windows keys must match slices keys; missing={missing}, extra={extra}."
        )
    out: dict[tuple[str, str], slice] = {}
    cursor = 0
    for key, sl in items:
        _, _, n_bp = _classify_probe_window(key, windows[key], sl.stop - sl.start, n_ell_i)
        out[key] = slice(cursor, cursor + n_bp)
        cursor += n_bp
    return out


def project_bandpowers(
    vec: ArrayLike,
    slices: Mapping[tuple[str, str], slice] | None,
    windows: Mapping[tuple[str, str], Any] | ArrayLike,
    n_ell: int | None = None,
) -> Array:
    """Project a flat 1D theory vector through dense or block-diagonal windows.

    Args:
        vec: Flat 1D unbinned power-spectrum vector of shape ``(N_unbinned,)``.
        slices: Contiguous probe slice map (required when ``windows`` is a
            ``Mapping``, ignored for a single dense 2D matrix).
        windows: Either a single dense 2D matrix ``(N_bp_tot, N_unbinned)`` or a
            ``Mapping`` matching ``slices`` (see :func:`bandpower_slices`).
        n_ell: Length of the unbinned ``ell`` grid (required for ``Mapping``).

    Returns:
        Flat 1D binned ``float64`` array of shape ``(N_bp_tot,)``.
    """
    v = _check_numeric_array(vec, "vec")
    if v.ndim != 1 or v.shape[0] < 1:
        raise ValueError(f"vec must be 1D with length >= 1, got shape {v.shape}.")
    if not isinstance(windows, Mapping):
        w_dense = _check_numeric_array(windows, "windows")
        if w_dense.ndim != 2 or w_dense.shape[0] < 1 or w_dense.shape[1] != v.shape[0]:
            raise ValueError(
                f"Dense windows must have shape (N_bp_tot, {v.shape[0]}), got {w_dense.shape}."
            )
        _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(w_dense)), "windows must be finite.")
        return jnp.matmul(w_dense, v)

    if slices is None or n_ell is None:
        raise ValueError("slices and n_ell are required when windows is a Mapping.")
    n_ell_i = _check_positive_int(n_ell, "n_ell")
    items = _validate_contiguous_slices(slices, expected_len=int(v.shape[0]))
    if set(slices.keys()) != set(windows.keys()):
        missing = sorted(set(slices.keys()) - set(windows.keys()))
        extra = sorted(set(windows.keys()) - set(slices.keys()))
        raise KeyError(
            f"windows keys must match slices keys; missing={missing}, extra={extra}."
        )
    parts: list[Array] = []
    for key, sl in items:
        seg = v[sl]
        kind, parsed, _ = _classify_probe_window(key, windows[key], sl.stop - sl.start, n_ell_i)
        if kind == "block":
            parts.append(jnp.matmul(parsed, seg))
        elif kind == "shared":
            n_ch = (sl.stop - sl.start) // n_ell_i
            parts.append(jnp.einsum("cl,bl->cb", seg.reshape(n_ch, n_ell_i), parsed).ravel())
        elif kind == "per_ch":
            n_ch = (sl.stop - sl.start) // n_ell_i
            parts.append(jnp.einsum("cbl,cl->cb", parsed, seg.reshape(n_ch, n_ell_i)).ravel())
        else:
            seg_ch = seg.reshape(len(parsed), n_ell_i)
            parts.extend(jnp.matmul(m, seg_ch[i]) for i, m in enumerate(parsed))
    return jnp.concatenate(parts)


# ---------------------------------------------------------------------------
# 2. Preconditioned Cholesky Gaussian Log-Likelihood
# ---------------------------------------------------------------------------


def probe_scales_vector(
    slices: Mapping[tuple[str, str], slice],
    probe_scales: Mapping[tuple[str, str], float],
) -> Array:
    """Build a 1D positive diagonal scale vector from per-probe amplitudes.

    Useful for reproducing explicit block-normalization conventions (e.g.,
    ``ggnorm=1e-7``, ``IInorm=1e2``, ``gInorm=sqrt(ggnorm * IInorm)`` from
    ``GEMINI.md`` §4) with :func:`prepare_covariance`.

    Args:
        slices: Contiguous probe slice map spanning ``(N_data,)``.
        probe_scales: Mapping with matching keys to strictly positive scalars.

    Returns:
        1D ``float64`` array of shape ``(N_data,)`` with strictly positive entries.
    """
    items = _validate_contiguous_slices(slices)
    if not isinstance(probe_scales, Mapping):
        raise TypeError(f"probe_scales must be a Mapping, got {type(probe_scales).__name__}.")
    if set(slices.keys()) != set(probe_scales.keys()):
        missing = sorted(set(slices.keys()) - set(probe_scales.keys()))
        extra = sorted(set(probe_scales.keys()) - set(slices.keys()))
        raise KeyError(
            f"probe_scales keys must match slices keys; missing={missing}, extra={extra}."
        )
    parts: list[Array] = []
    for key, sl in items:
        s_val = _check_finite_real_scalar(
            probe_scales[key], f"probe_scales[{key!r}]", min_val=0.0, strict=True
        )
        parts.append(jnp.full((sl.stop - sl.start,), s_val, dtype=jnp.float64))
    return jnp.concatenate(parts)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CholeskyCovariance:
    """Immutable JAX pytree storing a preconditioned Cholesky factorization.

    Represents ``C = D (L_tilde L_tilde^T) D`` with ``D = diag(scales)``.

    Attributes:
        L_tilde: Lower-triangular Cholesky factor of ``D^-1 C D^-1``, shape ``(N, N)``.
        scales: Positive diagonal preconditioner ``D``, shape ``(N,)``.
        log_det: Exact ``log(det(C)) = 2 sum log diag(L_tilde) + 2 sum log(scales)``.
        n_data: Data-vector dimension ``N`` (static aux).
        preconditioner: ``"diag"``, ``"none"``, or ``"custom"`` (static aux).
    """

    L_tilde: Array
    scales: Array
    log_det: Array
    n_data: int
    preconditioner: str

    @property
    def log_norm(self) -> Array:
        """Gaussian normalization constant ``-0.5 * (log|C| + N log(2 pi))``."""
        return -0.5 * (self.log_det + self.n_data * _LOG_2PI)

    def tree_flatten(self) -> tuple[tuple[Array, Array, Array], tuple[int, str]]:
        return (self.L_tilde, self.scales, self.log_det), (self.n_data, self.preconditioner)

    @classmethod
    def tree_unflatten(
        cls, aux: tuple[int, str], children: tuple[Array, Array, Array]
    ) -> "CholeskyCovariance":
        return cls(
            L_tilde=children[0],
            scales=children[1],
            log_det=children[2],
            n_data=aux[0],
            preconditioner=aux[1],
        )


def prepare_covariance(
    cov: ArrayLike,
    *,
    scales: ArrayLike | None = None,
    precondition: str = "diag",
    sym_rtol: float = DEFAULT_SYM_RTOL,
) -> CholeskyCovariance:
    """Factorize an SPD covariance via preconditioned Cholesky decomposition.

    Scales ``C_tilde = D^-1 C D^-1`` sequentially (avoiding ``s_i s_j``
    overflow/underflow) and computes ``L_tilde = cholesky(C_tilde)`` so mixed
    ``gg``/``gI``/``II`` units spanning ~14+ orders of magnitude stay well-conditioned.
    Concrete invalid inputs raise ``ValueError``; traced invalid inputs return
    ``NaN`` leaves without ``0 * NaN`` VJP leakage into valid ``vmap`` siblings.

    Args:
        cov: Symmetric positive-definite covariance matrix, shape ``(N, N)``.
        scales: Optional positive 1D diagonal scale vector ``(N,)`` overriding
            ``precondition`` (sets ``preconditioner="custom"``).
        precondition: ``"diag"`` (default Jacobi whitening ``s_i = sqrt(C_ii)``)
            or ``"none"`` (unscaled ``s_i = 1``).
        sym_rtol: Scale-invariant symmetry tolerance on
            ``|C_ij - C_ji| / sqrt(C_ii C_jj)`` (default ``1e-8``).

    Returns:
        :class:`CholeskyCovariance` pytree.
    """
    if precondition not in VALID_PRECONDITIONERS:
        raise ValueError(
            f"precondition must be one of {VALID_PRECONDITIONERS}, got {precondition!r}."
        )
    rtol = _check_finite_real_scalar(sym_rtol, "sym_rtol", min_val=0.0, strict=False)
    c_arr = _check_numeric_array(cov, "cov")
    if c_arr.ndim != 2 or c_arr.shape[0] < 1 or c_arr.shape[0] != c_arr.shape[1]:
        raise ValueError(f"cov must be a non-empty square 2D array, got shape {c_arr.shape}.")
    n = int(c_arr.shape[0])

    c_raw = jax.lax.stop_gradient(c_arr)
    bad_cov = ~jnp.all(jnp.isfinite(c_raw))
    _check_concrete(bad_cov, "Covariance matrix must contain only finite entries.")

    diag_raw = jnp.diag(c_raw)
    bad_diag = jnp.any((~jnp.isfinite(diag_raw)) | (diag_raw <= 0.0))
    _check_concrete(bad_diag, "Covariance matrix must have strictly positive finite diagonal entries.")

    safe_diag_raw = jnp.where((~jnp.isfinite(diag_raw)) | (diag_raw <= 0.0), 1.0, diag_raw)
    d_sqrt_raw = jnp.sqrt(safe_diag_raw)
    rel_asym = jnp.abs((c_raw - c_raw.T) / d_sqrt_raw[:, None]) / d_sqrt_raw[None, :]
    bad_asym = (~bad_cov) & (~bad_diag) & jnp.any(rel_asym > rtol)
    _check_concrete(
        bad_asym,
        f"Covariance matrix is not symmetric within scale-invariant rtol={rtol}.",
    )

    if scales is not None:
        s_arr = _check_numeric_array(scales, "scales")
        if s_arr.shape != (n,):
            raise ValueError(f"scales must have shape ({n},), got {s_arr.shape}.")
        s_raw = jax.lax.stop_gradient(s_arr)
        bad_scales = jnp.any((~jnp.isfinite(s_raw)) | (s_raw <= 0.0))
        _check_concrete(bad_scales, "scales must be finite and strictly positive (> 0).")
        safe_s = jnp.where((~jnp.isfinite(s_raw)) | (s_raw <= 0.0), 1.0, s_arr)
        eff_prec = "custom"
    elif precondition == "diag":
        bad_scales = jnp.asarray(False)
        diag_val = jnp.diag(c_arr)
        safe_diag = jnp.where((~jnp.isfinite(diag_raw)) | (diag_raw <= 0.0), 1.0, diag_val)
        safe_s = jnp.sqrt(safe_diag)
        eff_prec = "diag"
    else:
        bad_scales = jnp.asarray(False)
        safe_s = jnp.ones((n,), dtype=jnp.float64)
        eff_prec = "none"

    bad_in = bad_cov | bad_diag | bad_asym | bad_scales
    safe_c = jnp.where(bad_in, jnp.eye(n, dtype=jnp.float64), c_arr)
    c_tilde = (safe_c / safe_s[:, None]) / safe_s[None, :]
    c_tilde = 0.5 * (c_tilde + c_tilde.T)
    bad_ct_only = (~bad_in) & (~jnp.all(jnp.isfinite(jax.lax.stop_gradient(c_tilde))))
    _check_concrete(bad_ct_only, "Scaled covariance D^-1 C D^-1 overflowed or is non-finite.")
    bad_ct = bad_in | bad_ct_only
    safe_ct = jnp.where(bad_ct, jnp.eye(n, dtype=jnp.float64), c_tilde)

    # Probe Cholesky on stop_gradient input so indefinite matrices never leak
    # 0 * NaN VJPs through the differentiable Cholesky backward pass.
    L_probe = jnp.linalg.cholesky(jax.lax.stop_gradient(safe_ct))
    L_probe_diag = jnp.diag(L_probe)
    bad_chol = (
        bad_ct
        | (~jnp.all(jnp.isfinite(L_probe)))
        | jnp.any(L_probe_diag <= 0.0)
    )
    _check_concrete(bad_chol, "Covariance matrix is not symmetric positive definite (Cholesky failed).")
    safe_ct2 = jnp.where(bad_chol, jnp.eye(n, dtype=jnp.float64), safe_ct)

    L_raw_out = jnp.linalg.cholesky(safe_ct2)
    L_stop = jax.lax.stop_gradient(L_raw_out)
    L_diag_stop = jnp.diag(L_stop)
    bad_L = bad_chol | (~jnp.all(jnp.isfinite(L_stop))) | jnp.any(L_diag_stop <= 0.0)
    safe_L_diag = jnp.where(bad_L | (L_diag_stop <= 0.0), 1.0, jnp.diag(L_raw_out))
    log_det_val = 2.0 * (jnp.sum(jnp.log(safe_L_diag)) + jnp.sum(jnp.log(safe_s)))
    bad_out = bad_L | (~jnp.isfinite(jax.lax.stop_gradient(log_det_val)))

    L_out = jnp.where(bad_out, jnp.nan, L_raw_out)
    s_out = jnp.where(bad_out, jnp.nan, safe_s)
    ld_out = jnp.where(bad_out, jnp.nan, log_det_val)
    return CholeskyCovariance(
        L_tilde=L_out,
        scales=s_out,
        log_det=ld_out,
        n_data=n,
        preconditioner=eff_prec,
    )


def whiten(x: ArrayLike, cov: CholeskyCovariance | ArrayLike) -> Array:
    """Apply the preconditioned whitening operator ``L_tilde^-1 D^-1 x``.

    Note:
        Overflowing entries/columns are masked before differentiable ops so they
        cannot leak ``0 * Inf = NaN`` VJPs into valid siblings. Huge-but-finite
        whitened columns (``~4.5e307``) can still overflow the backward
        ``solve_triangular`` VJP on shared ``L`` (far outside physical ranges
        under Jacobi preconditioning).

    Args:
        x: Residual vector of shape ``(N,)`` or Jacobian matrix of shape ``(N, M)``.
        cov: Precomputed :class:`CholeskyCovariance` or raw SPD matrix ``(N, N)``.

    Returns:
        Whitened ``float64`` array with the same shape as ``x``.
    """
    chol = cov if isinstance(cov, CholeskyCovariance) else prepare_covariance(cov)
    x_arr = _check_numeric_array(x, "x")
    if x_arr.ndim not in (1, 2) or x_arr.shape[0] != chol.n_data:
        raise ValueError(
            f"x must have shape ({chol.n_data},) or ({chol.n_data}, M), got {x_arr.shape}."
        )
    n = chol.n_data
    L_stop = jax.lax.stop_gradient(chol.L_tilde)
    s_stop = jax.lax.stop_gradient(chol.scales)
    bad_chol = (
        (~jnp.all(jnp.isfinite(L_stop)))
        | jnp.any(jnp.diag(L_stop) <= 0.0)
        | jnp.any((~jnp.isfinite(s_stop)) | (s_stop <= 0.0))
    )
    safe_L = jnp.where(bad_chol, jnp.eye(n, dtype=jnp.float64), chol.L_tilde)
    safe_s = jnp.where(bad_chol, 1.0, chol.scales)

    x_stop = jax.lax.stop_gradient(x_arr)
    safe_L_stop = jax.lax.stop_gradient(safe_L)
    safe_s_stop = jax.lax.stop_gradient(safe_s)
    if x_arr.ndim == 1:
        bad_x = ~jnp.all(jnp.isfinite(x_stop))
        x_sc_probe = jnp.where(bad_x, 0.0, x_stop) / safe_s_stop
        bad_xs = bad_x | (~jnp.all(jnp.isfinite(x_sc_probe)))
        safe_x_sc_probe = jnp.where(bad_xs, 0.0, x_sc_probe)
        y_probe = jax.scipy.linalg.solve_triangular(safe_L_stop, safe_x_sc_probe, lower=True)
        bad_out = bad_chol | bad_xs | (~jnp.all(jnp.isfinite(y_probe)))
        # Mask both operands before differentiable division and solve_triangular
        # so overflow cannot leak 0 * Inf = NaN VJPs into cov or scales.
        safe_x_in = jnp.where(bad_out, 0.0, x_arr)
        safe_s_eff = jnp.where(bad_out, 1.0, safe_s)
        safe_L_eff = jnp.where(bad_out, jnp.eye(n, dtype=jnp.float64), safe_L)
        y = jax.scipy.linalg.solve_triangular(safe_L_eff, safe_x_in / safe_s_eff, lower=True)
        return jnp.where(bad_out, jnp.nan, y)

    bad_col = ~jnp.all(jnp.isfinite(x_stop), axis=0)
    x_sc_probe = jnp.where(bad_col[None, :], 0.0, x_stop) / safe_s_stop[:, None]
    bad_col_s = bad_col | (~jnp.all(jnp.isfinite(x_sc_probe), axis=0))
    safe_x_sc_probe = jnp.where(bad_col_s[None, :], 0.0, x_sc_probe)
    y_probe = jax.scipy.linalg.solve_triangular(safe_L_stop, safe_x_sc_probe, lower=True)
    bad_out_col = bad_chol | bad_col_s | (~jnp.all(jnp.isfinite(y_probe), axis=0))
    # Zero out overflowing columns before differentiable ops so valid sibling
    # columns keep exact gradients w.r.t. shared safe_L and safe_s.
    safe_x_in = jnp.where(bad_out_col[None, :], 0.0, x_arr)
    y = jax.scipy.linalg.solve_triangular(safe_L, safe_x_in / safe_s[:, None], lower=True)
    return jnp.where(bad_out_col[None, :], jnp.nan, y)


def gaussian_loglike(
    model_vec: ArrayLike,
    data_vec: ArrayLike,
    cov: CholeskyCovariance | ArrayLike,
    *,
    include_norm: bool = True,
) -> Array:
    """Evaluate exact Gaussian log-likelihood using preconditioned Cholesky.

    Computes ``-0.5 * ||L_tilde^-1 D^-1 (m - d)||_2^2`` (plus
    ``-0.5 * (log|C| + N log(2 pi))`` when ``include_norm=True``). Propagates
    ``NaN`` cleanly on non-finite model/data vectors or invalid traced covariances.

    Args:
        model_vec: Predicted 1D data vector of shape ``(N,)``.
        data_vec: Observed 1D data vector of shape ``(N,)``.
        cov: Precomputed :class:`CholeskyCovariance` or raw SPD matrix ``(N, N)``.
        include_norm: If ``True`` (default), include ``-0.5*(log|C| + N log(2 pi))``.

    Returns:
        Scalar ``float64`` JAX array.
    """
    inc_norm = _check_bool(include_norm, "include_norm")
    chol = cov if isinstance(cov, CholeskyCovariance) else prepare_covariance(cov)
    m = _check_numeric_array(model_vec, "model_vec")
    d = _check_numeric_array(data_vec, "data_vec")
    if m.shape != (chol.n_data,) or d.shape != (chol.n_data,):
        raise ValueError(
            f"model_vec {m.shape} and data_vec {d.shape} must both have shape ({chol.n_data},)."
        )
    y = whiten(m - d, chol)
    y_stop = jax.lax.stop_gradient(y)
    bad_y = ~jnp.all(jnp.isfinite(y_stop))
    safe_y = jnp.where(bad_y, 0.0, y)
    ll = -0.5 * jnp.dot(safe_y, safe_y)
    bad_norm = jnp.asarray(False)
    if inc_norm:
        ld_stop = jax.lax.stop_gradient(chol.log_det)
        bad_norm = ~jnp.isfinite(ld_stop)
        safe_ld = jnp.where(bad_norm, 0.0, chol.log_det)
        ll = ll - 0.5 * (safe_ld + chol.n_data * _LOG_2PI)
    bad_out = bad_y | bad_norm | (~jnp.isfinite(jax.lax.stop_gradient(ll)))
    return jnp.where(bad_out, jnp.nan, ll)


# ---------------------------------------------------------------------------
# 3. Exact jax.jacfwd Fisher Matrix & SVD Degeneracy Diagnostics
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FisherResult:
    """Immutable JAX pytree storing a Gauss-Newton Fisher matrix and Jacobian.

    Attributes:
        fisher: Symmetric PSD Fisher matrix ``W^T W``, shape ``(Np, Np)``.
        jacobian: Data-space Jacobian ``d(pred)/d(theta)``, shape ``(Ndata, Np)``.
        whitened_jacobian: Whitened (and optionally prior-augmented) Jacobian
            ``W`` satisfying ``W^T W == fisher``, shape ``(Nrows, Np)``.
        theta0: Fiducial parameter vector, shape ``(Np,)``.
        param_names: Ordered tuple of parameter names (static aux).
    """

    fisher: Array
    jacobian: Array
    whitened_jacobian: Array
    theta0: Array
    param_names: tuple[str, ...]

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, Array, Array, Array], tuple[tuple[str, ...],]]:
        return (self.fisher, self.jacobian, self.whitened_jacobian, self.theta0), (
            self.param_names,
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[tuple[str, ...],],
        children: tuple[Array, Array, Array, Array],
    ) -> "FisherResult":
        return cls(
            fisher=children[0],
            jacobian=children[1],
            whitened_jacobian=children[2],
            theta0=children[3],
            param_names=aux[0],
        )


def _prior_factor_and_matrix(
    prior_precision: ArrayLike, n_p: int
) -> tuple[Array, Array]:
    """Return ``(R_prior, P_sym)`` with ``R_prior^T R_prior = P_sym = P_prior``.

    ``P_sym`` is formed linearly without ``sqrt``/``eigh`` in its AD graph so
    ``FisherResult.fisher = sym(W_data^T W_data) + P_sym`` has exact identity
    derivatives everywhere (including zero and repeated eigenvalues). Strict
    ``diag < 0`` and exact-zero off-diagonal checks on zero-diagonal rows/cols
    are intentional. ``R_prior`` uses ``jnp.linalg.eigh`` for 2D priors and is
    not AD-safe at repeated eigenvalues (including repeated zeros).
    """
    pp = _check_numeric_array(prior_precision, "prior_precision")
    if pp.ndim == 1:
        if pp.shape != (n_p,):
            raise ValueError(f"1D prior_precision must have shape ({n_p},), got {pp.shape}.")
        pp_raw = jax.lax.stop_gradient(pp)
        bad = jnp.any((~jnp.isfinite(pp_raw)) | (pp_raw < 0.0))
        _check_concrete(bad, "1D prior_precision must be finite and >= 0.")
        p_sym = jnp.where(bad, jnp.nan, jnp.diag(jnp.where(bad, 0.0, pp)))
        is_pos = (~bad) & (pp_raw > 0.0)
        pp_sqrt = jnp.where(is_pos, jnp.sqrt(jnp.where(is_pos, pp, 1.0)), 0.0)
        r_mat = jnp.where(bad, jnp.nan, jnp.diag(pp_sqrt))
        return r_mat, p_sym
    if pp.ndim == 2:
        if pp.shape != (n_p, n_p):
            raise ValueError(
                f"2D prior_precision must have shape ({n_p}, {n_p}), got {pp.shape}."
            )
        pp_raw = jax.lax.stop_gradient(pp)
        bad_fin = ~jnp.all(jnp.isfinite(pp_raw))
        _check_concrete(bad_fin, "2D prior_precision must be finite.")
        diag_raw = jnp.diag(pp_raw)
        bad_diag = (~bad_fin) & jnp.any(diag_raw < 0.0)
        _check_concrete(bad_diag, "2D prior_precision diagonal entries must be non-negative.")
        zero_d_raw = diag_raw <= 0.0
        bad_zero_rc = (~bad_fin) & (~bad_diag) & jnp.any(
            (zero_d_raw[:, None] | zero_d_raw[None, :]) & (jnp.abs(pp_raw) > 0.0)
        )
        _check_concrete(
            bad_zero_rc,
            "2D prior_precision rows/columns with zero diagonal must be zero to be PSD.",
        )
        d_sqrt_raw = jnp.sqrt(jnp.where(zero_d_raw | (diag_raw < 0.0), 1.0, diag_raw))
        active_pair = (~zero_d_raw[:, None]) & (~zero_d_raw[None, :])
        rel_asym = jnp.abs((pp_raw - pp_raw.T) / d_sqrt_raw[:, None]) / d_sqrt_raw[None, :]
        bad_sym = (~bad_fin) & (~bad_diag) & jnp.any(active_pair & (rel_asym > DEFAULT_SYM_RTOL))
        _check_concrete(bad_sym, "2D prior_precision must be symmetric.")
        bad_in = bad_fin | bad_diag | bad_zero_rc | bad_sym
        safe_pp = jnp.where(
            bad_in, jnp.zeros((n_p, n_p), dtype=jnp.float64), 0.5 * (pp + pp.T)
        )
        # Probe PSD on stop_gradient input so P_sym has zero eigh in its AD graph.
        ev_probe = jnp.linalg.eigvalsh(jax.lax.stop_gradient(safe_pp))
        ev_max = jnp.max(jnp.abs(ev_probe))
        bad_psd = (~bad_in) & (ev_max > 0.0) & jnp.any(ev_probe < -DEFAULT_SYM_RTOL * ev_max)
        _check_concrete(bad_psd, "2D prior_precision must be positive semidefinite (PSD).")
        bad_all = bad_in | bad_psd
        p_sym = jnp.where(bad_all, jnp.nan, safe_pp)

        safe_pp_r = jnp.where(bad_all, jnp.zeros((n_p, n_p), dtype=jnp.float64), safe_pp)
        evals, evecs = jnp.linalg.eigh(safe_pp_r)
        eig_pos = jnp.maximum(evals, 0.0)
        eig_is_pos = eig_pos > 0.0
        eig_sqrt = jnp.where(
            eig_is_pos, jnp.sqrt(jnp.where(eig_is_pos, eig_pos, 1.0)), 0.0
        )
        r_mat = jnp.where(bad_all, jnp.nan, eig_sqrt[:, None] * evecs.T)
        return r_mat, p_sym
    raise ValueError(f"prior_precision must be 1D or 2D, got ndim={pp.ndim}.")


def fisher_matrix(
    predict_fn: Any,
    theta0: ArrayLike,
    cov: CholeskyCovariance | ArrayLike,
    *,
    param_names: Sequence[str] | None = None,
    prior_precision: ArrayLike | None = None,
    jac_mode: str = "fwd",
) -> FisherResult:
    """Compute the exact Gauss-Newton Fisher matrix ``F = J^T C^-1 J + P`` via AD.

    Uses ``jax.jacfwd`` by default (avoiding ``jax.hessian`` moving-kink bias
    on ``sfr_sub``; see :func:`~galCIB.physics.cib.sfr.evaluate_sfr`) and works
    in the preconditioned Cholesky basis ``W_data = L_tilde^-1 D^-1 J`` without
    ever forming ``C^-1``. Any ``prior_precision`` is added linearly to
    ``fisher`` (exact identity derivative ``dF/dP = I`` even at zero or
    repeated eigenvalues), while its square-root factor ``R_prior`` is appended
    to ``whitened_jacobian`` for SVD diagnostics.

    Note:
        Gradients of ``fisher_diagnostics(FisherResult)`` w.r.t.
        ``prior_precision`` are unsupported at zero or repeated prior
        eigenvalues; differentiate ``fisher_diagnostics(res.fisher)`` instead.

    Args:
        predict_fn: Differentiable callable ``theta -> pred_vec`` returning ``(Ndata,)``.
        theta0: Fiducial 1D parameter vector, shape ``(Np,)``.
        cov: Precomputed :class:`CholeskyCovariance` or raw SPD matrix ``(Ndata, Ndata)``.
        param_names: Optional sequence of ``Np`` unique parameter names.
        prior_precision: Optional 1D non-negative ``(Np,)`` or 2D symmetric PSD
            ``(Np, Np)`` Gaussian prior precision matrix.
        jac_mode: ``"fwd"`` (default ``jax.jacfwd``) or ``"rev"`` (``jax.jacrev``).

    Returns:
        :class:`FisherResult` pytree.
    """
    if not callable(predict_fn):
        raise TypeError("predict_fn must be callable.")
    if jac_mode not in VALID_JAC_MODES:
        raise ValueError(f"jac_mode must be one of {VALID_JAC_MODES}, got {jac_mode!r}.")
    th = _check_numeric_array(theta0, "theta0")
    if th.ndim != 1 or th.shape[0] < 1:
        raise ValueError(f"theta0 must be 1D with length >= 1, got shape {th.shape}.")
    n_p = int(th.shape[0])
    names = (
        tuple(f"p{i}" for i in range(n_p))
        if param_names is None
        else _check_unique_names(param_names, n_p, "param_names")
    )
    chol = cov if isinstance(cov, CholeskyCovariance) else prepare_covariance(cov)
    jac_fn = jax.jacfwd if jac_mode == "fwd" else jax.jacrev
    jac = jnp.asarray(jac_fn(predict_fn)(th), dtype=jnp.float64)
    if jac.shape != (chol.n_data, n_p):
        raise ValueError(
            f"Jacobian shape {jac.shape} does not match expected ({chol.n_data}, {n_p})."
        )
    w_data = whiten(jac, chol)
    f_data_raw = jnp.matmul(w_data.T, w_data)
    f_data = 0.5 * (f_data_raw + f_data_raw.T)
    if prior_precision is not None:
        r_prior, p_sym = _prior_factor_and_matrix(prior_precision, n_p)
        w = jnp.concatenate([w_data, r_prior], axis=0)
        f_tot = f_data + p_sym
        fisher = 0.5 * (f_tot + f_tot.T)
    else:
        w = w_data
        fisher = f_data
    return FisherResult(
        fisher=fisher,
        jacobian=jac,
        whitened_jacobian=w,
        theta0=th,
        param_names=names,
    )


def fisher_from_model(
    model: HaloModel,
    cov: CholeskyCovariance | ArrayLike,
    *,
    params: Mapping[str, Any] | None = None,
    param_names: Sequence[str] | None = None,
    probes: Sequence[str | tuple[str, str]] | None = None,
    component: str = "cl_tot",
    include_magnification: bool | None = None,
    windows: Mapping[tuple[str, str], Any] | ArrayLike | None = None,
    prior_precision: ArrayLike | None = None,
    jac_mode: str = "fwd",
) -> FisherResult:
    """Compute a Fisher matrix directly from a :class:`~galCIB.model.HaloModel`.

    Note on ``cib_units``:
        When ``model.cib_units="MJy/sr"``, ``predict_vector`` scales ``gI`` and
        ``II`` outputs by ``1e-6`` and ``1e-12``, while shot-noise nuisance
        parameters (``<bin>.sn_gI_*``, ``cib.sn_II_*``) remain in native linear
        ``Jy`` and ``Jy^2/sr`` units inside ``HaloModel``. Supply ``cov`` in
        matching output units and do not pre-scale shot-noise parameters.

    Args:
        model: Configured :class:`HaloModel` instance.
        cov: Precomputed :class:`CholeskyCovariance` or raw SPD matrix matching
            the (optionally bandpower-projected) data vector length.
        params: Optional named parameter overrides on top of ``model.defaults()``.
        param_names: Ordered subset of parameter names to differentiate
            (defaults to ``model.free_params``).
        probes: Optional probe list passed to :meth:`HaloModel.predict_vector`.
        component: Spectrum component (default ``"cl_tot"``).
        include_magnification: Optional magnification override.
        windows: Optional dense or block-diagonal bandpower window(s).
        prior_precision: Optional 1D or 2D PSD Gaussian prior precision.
        jac_mode: ``"fwd"`` (default) or ``"rev"``.

    Returns:
        :class:`FisherResult` pytree.
    """
    if not isinstance(model, HaloModel):
        raise TypeError(f"model must be a HaloModel, got {type(model).__name__}.")
    base = model.defaults()
    if params is not None:
        if not isinstance(params, Mapping):
            raise TypeError(f"params must be a Mapping or None, got {type(params).__name__}.")
        unknown = sorted(set(params.keys()) - set(base.keys()))
        if unknown:
            raise KeyError(f"Unknown parameter(s) for HaloModel: {unknown}.")
        base.update(params)
    names = tuple(model.free_params if param_names is None else param_names)
    theta0 = model.to_vector(base, names=names)
    if windows is not None:
        slices = model.vector_slices(probes)
        n_ell = model.limber_weights.Nell

        def _pred(th: Array) -> Array:
            vec = model.predict_vector(
                th,
                param_names=names,
                base_params=base,
                probes=probes,
                component=component,
                include_magnification=include_magnification,
            )
            return project_bandpowers(vec, slices, windows, n_ell)
    else:
        def _pred(th: Array) -> Array:
            return model.predict_vector(
                th,
                param_names=names,
                base_params=base,
                probes=probes,
                component=component,
                include_magnification=include_magnification,
            )

    return fisher_matrix(
        _pred,
        theta0,
        cov,
        param_names=names,
        prior_precision=prior_precision,
        jac_mode=jac_mode,
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FisherDiagnostics:
    """Immutable JAX pytree containing scale-invariant Fisher/SVD diagnostics.

    Attributes:
        sigma_unmarg: Unmarginalized 1-sigma errors ``1/sqrt(F_aa)``, shape ``(Np,)``.
        sigma_marg: Marginalized 1-sigma errors ``sqrt(C_aa)``, shape ``(Np,)``.
        param_cov: Parameter covariance (truncated pseudoinverse in the
            column-standardised basis, ``D^-1 F_hat^+ D^-1``; equals ``F^-1``
            when full rank, differs from unscaled Moore-Penrose ``F^+`` when
            singular), shape ``(Np, Np)``.
        corr_matrix: Correlation matrix ``C_ab / sqrt(C_aa C_bb)``, shape ``(Np, Np)``.
        degeneracy_factor: ``sigma_marg / sigma_unmarg`` (``>= 1`` for full-rank
            PSD Fisher matrices; may be ``< 1`` for the standardised truncated
            pseudoinverse on rank-deficient matrices), shape ``(Np,)``.
        singular_values: Descending singular values of column-normalized ``W_hat``
            (scale-invariant), shape ``(Np,)``.
        raw_singular_values: Descending singular values of raw ``W``, shape ``(Np,)``.
        eigenvectors: Right-singular rows ``V_hat^T``, shape ``(Np, Np)``; row ``-1``
            is the most degenerate standardized parameter direction.
        condition_number: ``(sigma_hat_max / sigma_hat_min)^2``, scalar.
        raw_condition_number: ``(sigma_max / sigma_min)^2``, scalar.
        effective_rank: Number of singular values ``> rcond * sigma_hat_max``.
        param_names: Ordered parameter names (static aux).
        rcond: Relative singular-value cutoff (static aux).
    """

    sigma_unmarg: Array
    sigma_marg: Array
    param_cov: Array
    corr_matrix: Array
    degeneracy_factor: Array
    singular_values: Array
    raw_singular_values: Array
    eigenvectors: Array
    condition_number: Array
    raw_condition_number: Array
    effective_rank: Array
    param_names: tuple[str, ...]
    rcond: float

    @property
    def is_singular(self) -> bool:
        """Whether ``effective_rank < len(param_names)`` (concrete)."""
        return int(self.effective_rank) < len(self.param_names)

    def degenerate_modes(
        self, tol: float = 1e-3, *, loading_threshold: float = 0.05
    ) -> list[dict[str, Any]]:
        """List standardized right-singular directions with ``s_k / s_max < tol``."""
        tol_f = _check_finite_real_scalar(tol, "tol", min_val=0.0, strict=True)
        thr = _check_finite_real_scalar(loading_threshold, "loading_threshold", min_val=0.0)
        if thr > 1.0:
            raise ValueError(f"loading_threshold must be in [0, 1], got {thr}.")
        s = np.asarray(self.singular_values, dtype=np.float64)
        vt = np.asarray(self.eigenvectors, dtype=np.float64)
        if not np.all(np.isfinite(s)):
            return []
        s_max = float(s[0])
        modes: list[dict[str, Any]] = []
        for k in range(len(self.param_names)):
            ratio = (float(s[k]) / s_max) if s_max > 0.0 else 0.0
            if ratio < tol_f:
                pairs = [
                    (self.param_names[j], float(vt[k, j]))
                    for j in range(len(self.param_names))
                    if abs(float(vt[k, j])) >= thr
                ]
                pairs.sort(key=lambda item: abs(item[1]), reverse=True)
                modes.append(
                    {
                        "mode": k,
                        "singular_value": float(s[k]),
                        "ratio": ratio,
                        "loadings": pairs,
                    }
                )
        return modes

    def format_summary(self, tol: float = 1e-3) -> str:
        """Return a concise human-readable Fisher & degeneracy summary table."""
        n_p = len(self.param_names)
        lines = [
            f"FisherDiagnostics (rank={int(self.effective_rank)}/{n_p}, "
            f"cond_norm={float(self.condition_number):.3e}, "
            f"cond_raw={float(self.raw_condition_number):.3e})",
            f"{'param':<24} {'sigma_unmarg':>14} {'sigma_marg':>14} {'deg_factor':>12}",
        ]
        su = np.asarray(self.sigma_unmarg, dtype=np.float64)
        sm = np.asarray(self.sigma_marg, dtype=np.float64)
        df = np.asarray(self.degeneracy_factor, dtype=np.float64)
        for name, u, m, f in zip(self.param_names, su, sm, df, strict=True):
            lines.append(f"{name:<24} {u:14.4e} {m:14.4e} {f:12.3f}")
        modes = self.degenerate_modes(tol=tol)
        if modes:
            lines.append(f"Degenerate modes (s_k / s_max < {tol:g}):")
            for mode in modes:
                desc = ", ".join(f"{n}:{v:+.3f}" for n, v in mode["loadings"])
                lines.append(f"  mode {mode['mode']}: s/s_max={mode['ratio']:.3e}  [{desc}]")
        return "\n".join(lines)

    def tree_flatten(
        self,
    ) -> tuple[
        tuple[Array, ...],
        tuple[tuple[str, ...], float],
    ]:
        children = (
            self.sigma_unmarg,
            self.sigma_marg,
            self.param_cov,
            self.corr_matrix,
            self.degeneracy_factor,
            self.singular_values,
            self.raw_singular_values,
            self.eigenvectors,
            self.condition_number,
            self.raw_condition_number,
            self.effective_rank,
        )
        return children, (self.param_names, self.rcond)

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[tuple[str, ...], float],
        children: tuple[Array, ...],
    ) -> "FisherDiagnostics":
        return cls(*children, param_names=aux[0], rcond=aux[1])


def fisher_diagnostics(
    fisher: FisherResult | ArrayLike,
    *,
    param_names: Sequence[str] | None = None,
    rcond: float = DEFAULT_RCOND,
    sym_rtol: float = DEFAULT_SYM_RTOL,
) -> FisherDiagnostics:
    """Compute scale-invariant SVD degeneracy diagnostics and parameter errors.

    When given a :class:`FisherResult`, performs SVD directly on the
    column-normalized whitened Jacobian ``W_hat = W diag(F)^-1/2`` so the
    condition number is never squared and diagnostics are invariant to mixing
    parameter units (``dex``, ``sr``, ``Jy``, ``Jy^2/sr``).

    Note:
        - When singular, ``param_cov`` is the truncated pseudoinverse in the
          column-standardised basis, ``D^-1 F_hat^+ D^-1`` (equals ``F^-1`` when
          full rank; differs from unscaled Moore-Penrose ``F^+`` when singular).
        - On the raw 2D Fisher matrix branch, taking ``sqrt`` of ``eigh(F_hat)``
          eigenvalues lifts ``~eps`` rounding noise to ``~sqrt(Np * eps) ~ 1e-8``,
          so that branch enforces ``tol_s = max(rcond, sqrt(Np * eps))``. Prefer
          :class:`FisherResult` for full ``rcond = 1e-12`` rank resolution.
        - On the raw 2D Fisher matrix branch, strict ``diag < 0`` and exact-zero
          off-diagonal checks on zero-diagonal rows/cols are intentional (always
          satisfied by :func:`fisher_matrix` outputs).
        - Not AD-safe at ``n_rows < Np`` (full-matrix SVD JVP unimplemented in
          JAX), at repeated singular/eigenvalues, or w.r.t. ``prior_precision``
          through ``FisherResult.whitened_jacobian`` at zero/repeated prior
          eigenvalues (differentiate ``fisher_diagnostics(res.fisher)`` instead).

    Args:
        fisher: :class:`FisherResult` (preferred) or raw 2D symmetric PSD Fisher matrix.
        param_names: Optional override for parameter names.
        rcond: Relative singular-value cutoff for truncated-SVD pseudoinverse
            (default ``1e-12``).
        sym_rtol: Symmetry tolerance for raw Fisher matrix input (default ``1e-8``).

    Returns:
        :class:`FisherDiagnostics` pytree.
    """
    rc = _check_finite_real_scalar(rcond, "rcond", min_val=0.0, strict=False)
    if rc >= 1.0:
        raise ValueError(f"rcond must be in [0, 1), got {rc}.")
    rtol = _check_finite_real_scalar(sym_rtol, "sym_rtol", min_val=0.0, strict=False)

    if isinstance(fisher, FisherResult):
        w = fisher.whitened_jacobian
        n_rows, n_p = int(w.shape[0]), int(w.shape[1])
        names = (
            fisher.param_names
            if param_names is None
            else _check_unique_names(param_names, n_p, "param_names")
        )
        bad_in = ~jnp.all(jnp.isfinite(jax.lax.stop_gradient(w)))
        safe_w = jnp.where(bad_in, 0.0, w)
        # Scale each column by its max absolute entry before squaring so
        # norms never overflow/underflow at |W_ij| ~ 1e+/-200.
        col_max = jnp.max(jnp.abs(safe_w), axis=0)
        zero_col = col_max <= 0.0
        c_safe = jnp.where(zero_col, 1.0, col_max)
        w_scaled = jnp.where(zero_col[None, :], 0.0, safe_w / c_safe[None, :])
        norm_scaled = jnp.sqrt(
            jnp.where(zero_col, 1.0, jnp.sum(w_scaled * w_scaled, axis=0))
        )
        w_hat = jnp.where(zero_col[None, :], 0.0, w_scaled / norm_scaled[None, :])
        d = c_safe * norm_scaled
        inv_d = jnp.where(zero_col, 0.0, (1.0 / c_safe) / norm_scaled)

        _, s_hat_s, vt_hat = jnp.linalg.svd(w_hat, full_matrices=(n_rows < n_p))
        raw_s_s = jnp.linalg.svd(safe_w, compute_uv=False)
        if n_rows < n_p:
            pad = jnp.zeros((n_p - n_rows,), dtype=jnp.float64)
            s_hat = jnp.concatenate([s_hat_s, pad])
            raw_s = jnp.concatenate([raw_s_s, pad])
        else:
            s_hat = s_hat_s
            raw_s = raw_s_s

        s_max = s_hat[0]
        keep = (s_max > 0.0) & (s_hat > rc * s_max)
        inv_s2 = jnp.where(keep, 1.0 / jnp.where(keep, s_hat * s_hat, 1.0), 0.0)
    else:
        f_mat = _check_numeric_array(fisher, "fisher")
        if f_mat.ndim != 2 or f_mat.shape[0] < 1 or f_mat.shape[0] != f_mat.shape[1]:
            raise ValueError(f"fisher must be a non-empty square 2D array, got {f_mat.shape}.")
        n_p = int(f_mat.shape[0])
        names = (
            tuple(f"p{i}" for i in range(n_p))
            if param_names is None
            else _check_unique_names(param_names, n_p, "param_names")
        )
        f_raw = jax.lax.stop_gradient(f_mat)
        bad_fin = ~jnp.all(jnp.isfinite(f_raw))
        _check_concrete(bad_fin, "Fisher matrix must contain only finite entries.")
        diag_raw = jnp.diag(f_raw)
        bad_diag_neg = (~bad_fin) & jnp.any(diag_raw < 0.0)
        _check_concrete(
            bad_diag_neg,
            "Fisher matrix diagonal entries must be non-negative.",
        )
        zero_d_raw = diag_raw <= 0.0
        bad_zero_rc = (~bad_fin) & (~bad_diag_neg) & jnp.any(
            (zero_d_raw[:, None] | zero_d_raw[None, :]) & (jnp.abs(f_raw) > 0.0)
        )
        _check_concrete(
            bad_zero_rc,
            "Fisher matrix rows/columns with zero diagonal must be zero to be PSD.",
        )
        d_sqrt_raw = jnp.sqrt(jnp.where(zero_d_raw | (diag_raw < 0.0), 1.0, diag_raw))
        active_pair = (~zero_d_raw[:, None]) & (~zero_d_raw[None, :])
        rel_asym = jnp.abs((f_raw - f_raw.T) / d_sqrt_raw[:, None]) / d_sqrt_raw[None, :]
        bad_sym = (~bad_fin) & (~bad_diag_neg) & jnp.any(active_pair & (rel_asym > rtol))
        _check_concrete(bad_sym, f"Fisher matrix is not symmetric within rtol={rtol}.")
        bad_in = bad_fin | bad_diag_neg | bad_zero_rc | bad_sym
        safe_f = jnp.where(bad_in, 0.0, 0.5 * (f_mat + f_mat.T))
        diag_f = jnp.diag(safe_f)
        zero_col = diag_f <= 0.0
        d = jnp.sqrt(jnp.where(zero_col, 1.0, diag_f))
        inv_d = jnp.where(zero_col, 0.0, 1.0 / d)
        f_hat = jnp.where(
            zero_col[:, None] | zero_col[None, :],
            0.0,
            (safe_f / d[:, None]) / d[None, :],
        )
        f_hat = 0.5 * (f_hat + f_hat.T)
        evals_asc, evecs_asc = jnp.linalg.eigh(f_hat)
        ev_raw = jax.lax.stop_gradient(evals_asc)
        ev_max = jnp.max(jnp.abs(ev_raw))
        bad_psd = (~bad_in) & (ev_max > 0.0) & jnp.any(ev_raw < -rtol * ev_max)
        _check_concrete(bad_psd, "Fisher matrix is not positive semidefinite (PSD).")
        bad_in = bad_in | bad_psd
        evals_desc = jnp.maximum(evals_asc[::-1], 0.0)
        vt_hat = evecs_asc[:, ::-1].T
        ev_pos = evals_desc > 0.0
        s_hat = jnp.where(ev_pos, jnp.sqrt(jnp.where(ev_pos, evals_desc, 1.0)), 0.0)
        raw_ev_desc = jnp.maximum(jnp.linalg.eigvalsh(safe_f)[::-1], 0.0)
        raw_pos = raw_ev_desc > 0.0
        raw_s = jnp.where(raw_pos, jnp.sqrt(jnp.where(raw_pos, raw_ev_desc, 1.0)), 0.0)

        s_max = s_hat[0]
        # Taking sqrt of eigh(F_hat) lifts ~eps eigenvalue rounding noise to
        # ~sqrt(Np * eps) ~ 1e-8 in singular-value units; floor raw-F cutoff.
        tol_s = max(rc, math.sqrt(n_p * float(np.finfo(np.float64).eps)))
        keep = (s_max > 0.0) & (s_hat > tol_s * s_max)
        inv_s2 = jnp.where(keep, 1.0 / jnp.where(keep, evals_desc, 1.0), 0.0)

    f_hat_pinv = jnp.matmul(vt_hat.T * inv_s2[None, :], vt_hat)
    f_hat_pinv = 0.5 * (f_hat_pinv + f_hat_pinv.T)
    param_cov = (f_hat_pinv * inv_d[:, None]) * inv_d[None, :]
    param_cov = 0.5 * (param_cov + param_cov.T)

    sigma_unmarg = jnp.where(zero_col, jnp.inf, inv_d)
    cov_diag = jnp.diag(param_cov)
    zero_cov = zero_col | (cov_diag <= 0.0)
    std_safe = jnp.where(zero_cov, 1.0, jnp.sqrt(jnp.where(zero_cov, 1.0, cov_diag)))
    sigma_marg = jnp.where(zero_cov, jnp.inf, std_safe)
    corr_raw = (param_cov / std_safe[:, None]) / std_safe[None, :]
    corr = jnp.where(
        zero_cov[:, None] | zero_cov[None, :],
        0.0,
        jnp.clip(corr_raw, -1.0, 1.0),
    )
    deg_factor = jnp.where(zero_cov, jnp.inf, sigma_marg / jnp.where(zero_col, 1.0, sigma_unmarg))
    s_min = s_hat[-1]
    rs_min = raw_s[-1]
    cond_hat = jnp.where(s_min > 0.0, (s_hat[0] / jnp.where(s_min > 0.0, s_min, 1.0)) ** 2, jnp.inf)
    cond_raw = jnp.where(
        rs_min > 0.0, (raw_s[0] / jnp.where(rs_min > 0.0, rs_min, 1.0)) ** 2, jnp.inf
    )
    eff_rank = jnp.sum(keep.astype(jnp.int64))

    def _mask(arr: Array) -> Array:
        return jnp.where(bad_in, jnp.nan, arr)

    return FisherDiagnostics(
        sigma_unmarg=_mask(sigma_unmarg),
        sigma_marg=_mask(sigma_marg),
        param_cov=_mask(param_cov),
        corr_matrix=_mask(corr),
        degeneracy_factor=_mask(deg_factor),
        singular_values=_mask(s_hat),
        raw_singular_values=_mask(raw_s),
        eigenvectors=_mask(vt_hat),
        condition_number=_mask(cond_hat),
        raw_condition_number=_mask(cond_raw),
        effective_rank=jnp.where(bad_in, jnp.int64(0), eff_rank),
        param_names=names,
        rcond=rc,
    )
