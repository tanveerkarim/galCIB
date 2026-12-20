"""Pure-JAX differentiable 3D halo-model power spectra ``P_XY(k, z)``.

Computes 1-halo, 2-halo, and transition-smoothed total 3D power spectra for any
pair of :class:`~galCIB.tracers.base.Tracer` instances (discrete Galaxy/CIB,
continuous halo-model matter and future tSZ/kSZ gas profiles, and CAMB
Halofit/HMCode ``nonlinear_field`` matter tracers) using factored ``einsum``
contractions (zero 5D allocations), ``float64`` precision, and AD-safe
``stop_gradient`` + double-``jnp.where`` guards.

Conventions
-----------
- 2-halo linear ``P(k, z)``: ``use_cb=(T,T) -> P_cb^lin``, ``(F,F) -> P_mm^lin``,
  ``(T,F)/(F,T) -> sqrt(P_cb^lin) * sqrt(P_mm^lin)``.
- ``nonlinear_field`` (``matter_model="halofit"``, Option ``ii-clean``):
  ``halofit x halofit -> P_mm^nl``; ``discrete x halofit -> b_eff^X *
  sqrt(P_cb^lin / P_mm^lin) * P_mm^nl`` with ``p_1h = 0``, ``p_2h = p_tot``
  (valid on linear/quasi-linear scales ``k <= 0.1-0.2 cMpc^-1``; diverges from
  halo model at high ``k`` because ``b_eff^X`` omits satellite ``u(k)`` and 1h
  cross-terms); ``continuous x halofit`` raises ``ValueError``.
- Auto vs. cross contract: pass ``tracer_b=None`` (canonical) or explicit
  ``is_auto=True`` for auto-spectra. When ``tracer_b is not None`` and
  ``is_auto is None``, the pair defaults to **cross** (``is_auto=False``) —
  including after ``jax.jit``/``jax.vmap``/``tree_map`` unflattening — and
  passing the exact same Python object ``(tr, tr)`` with ``is_auto=None``
  raises ``ValueError`` to prevent silent auto/cross confusion.
- Transition smoothing defaults to ``DEFAULT_HMALPHA = 0.7`` (Yan+2023 /
  HMCode) with a ``UserWarning`` when ``hmalpha=None``. Pass ``1.0`` for plain
  ``P_1h + P_2h`` (DopplerCIB / legacy ``PkBuilder``). Note that without low-``k``
  1-halo damping, ``hmalpha = 0.7`` boosts the linear-scale white-noise tail
  (e.g., ``+11.8%`` for ELG ``P_gg``, ``+10.2%`` for 353 GHz ``P_II``, and
  ``+6.1%`` for ``P_mm`` at ``k = 1e-3 cMpc^-1, z ~ 1``; ``+17.5%`` vs
  ``mead2020`` at ``z = 0.05``).
- Same-structure requirement: callers must pass the **same**
  :class:`HaloStructure` used to construct continuous ``halo_model`` tracers
  (whose unresolved low-mass counterterm ``i2h_counterterm`` depends on
  ``structure.b_h``). Only ``structure.use_cb`` is validated automatically so
  JAX compilation stays independent of dynamic ``b_h`` values.
"""

from dataclasses import dataclass
import math
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
import numpy as np

from ..cosmology.grid import CosmologyGrid
from ..halo.structure import HaloStructure
from ..numerics.config import enable_x64
from ..tracers.base import (
    Tracer,
    _validate_tracer_grid,
    tracer_one_halo_auto_power,
    tracer_two_halo_integral,
)

enable_x64()

DEFAULT_HMALPHA: float = 0.7
VALID_DECOMPOSITIONS: tuple[str, ...] = ("halo_model", "nonlinear_field")
_LOG_DBL_MAX: float = float(math.log(np.finfo(np.float64).max))  # ~709.7827
_LOG_DBL_MIN_SAFE: float = -745.0  # exp(-745) ~ 5e-324 (avoid underflow NaN in grad)


def _try_concrete_np(val: Any) -> np.ndarray | None:
    try:
        return np.asarray(val, dtype=np.float64)
    except jax.errors.TracerArrayConversionError:
        return None


def _check_concrete(bad_mask: Array, message: str) -> None:
    try:
        if bool(jnp.any(bad_mask)):
            raise ValueError(message)
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass


def _safe_finite(x: ArrayLike, fill: float = 0.0) -> tuple[Array, Array]:
    """Cast to ``float64`` and return ``(jnp.where(bad, fill, arr), bad)``."""
    arr = jnp.asarray(x, dtype=jnp.float64)
    bad = ~jnp.isfinite(jax.lax.stop_gradient(arr))
    return jnp.where(bad, fill, arr), bad


def _safe_pos_finite(x: ArrayLike, fill: float = 1.0) -> tuple[Array, Array]:
    """Cast to ``float64`` and mask non-finite or non-positive (``<= 0``) entries."""
    arr = jnp.asarray(x, dtype=jnp.float64)
    raw = jax.lax.stop_gradient(arr)
    bad = (~jnp.isfinite(raw)) | (raw <= 0.0)
    return jnp.where(bad, fill, arr), bad


def _safe_mul(a: Array, b: Array, bad_a: Array, bad_b: Array) -> tuple[Array, Array]:
    """Multiply sanitized arrays and guard intermediate overflow."""
    prod = a * b
    bad = bad_a | bad_b | (~jnp.isfinite(jax.lax.stop_gradient(prod)))
    return jnp.where(bad, 0.0, prod), bad


def _resolve_hmalpha(
    hmalpha: ArrayLike | None,
    *,
    warn_default: bool,
    stacklevel: int,
) -> tuple[Array, bool]:
    if isinstance(hmalpha, bool):
        raise TypeError(f"hmalpha must be a positive real number or None, got bool {hmalpha!r}.")
    if hmalpha is None:
        if warn_default:
            warnings.warn(
                f"Using default hmalpha={DEFAULT_HMALPHA} for 1h-2h transition smoothing "
                "(Yan+2023 / HMCode convention matching Halofit; note this boosts the "
                "undamped low-k 1h white-noise tail by ~3-12% at k=1e-3 cMpc^-1, z~1). "
                "Pass hmalpha=1.0 explicitly for plain P_1h + P_2h (DopplerCIB / legacy "
                f"PkBuilder parity) or hmalpha={DEFAULT_HMALPHA} explicitly to silence.",
                UserWarning,
                stacklevel=stacklevel,
            )
        return jnp.asarray(DEFAULT_HMALPHA, dtype=jnp.float64), False
    if isinstance(hmalpha, (int, float)):
        val = float(hmalpha)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"hmalpha must be finite and strictly positive (> 0), got {hmalpha!r}.")
        return jnp.asarray(val, dtype=jnp.float64), (val == 1.0)
    alpha = jnp.asarray(hmalpha, dtype=jnp.float64)
    a_raw = jax.lax.stop_gradient(alpha)
    _check_concrete(
        (~jnp.isfinite(a_raw)) | (a_raw <= 0.0),
        "hmalpha must be finite and strictly positive (> 0).",
    )
    return alpha, False  # Never shortcut traced arrays so dP/dalpha is preserved.


def _sanitize_hmf_wm(grid: CosmologyGrid) -> tuple[Array, Array]:
    hmf, bad_hmf = _safe_finite(grid.hmf_grid)
    wm, bad_wm = _safe_finite(grid.w_log10Mh)
    hmf_wm, bad_mz = _safe_mul(hmf, wm[:, None], bad_hmf, bad_wm[:, None])
    return hmf_wm, jnp.any(bad_mz, axis=0) | jnp.any(bad_wm)


def _validate_structure(
    grid: CosmologyGrid,
    structure: HaloStructure | None,
    *,
    tracer_a: Tracer,
    tracer_b: Tracer | None = None,
) -> HaloStructure:
    if structure is None:
        raise ValueError("structure (HaloStructure) is required for this tracer pair.")
    if not isinstance(structure, HaloStructure):
        raise TypeError(f"structure must be a HaloStructure, got {type(structure).__name__}.")
    if structure.b_h.shape != (grid.NMh, grid.Nz):
        raise ValueError(
            f"HaloStructure.b_h shape {structure.b_h.shape} does not match "
            f"grid (NMh, Nz)={(grid.NMh, grid.Nz)}."
        )
    for tr in (tracer_a, tracer_b):
        if tr is None:
            continue
        req = tr.halo_kernel.structure_use_cb
        if req is not None and structure.use_cb != req:
            raise ValueError(
                f"HaloStructure.use_cb={structure.use_cb} does not match tracer "
                f"{tr.name!r} build-time convention (structure_use_cb={req})."
            )
    return structure


def _safe_sqrt_prod(a: Array, b: Array, *, require_pos: bool = True) -> Array:
    a_raw, b_raw = jax.lax.stop_gradient(a), jax.lax.stop_gradient(b)
    if require_pos:
        bad = (~jnp.isfinite(a_raw)) | (a_raw <= 0.0) | (~jnp.isfinite(b_raw)) | (b_raw <= 0.0)
    else:
        bad = (~jnp.isfinite(a_raw)) | (a_raw < 0.0) | (~jnp.isfinite(b_raw)) | (b_raw < 0.0)
    res = jnp.sqrt(jnp.where(bad, 1.0, a)) * jnp.sqrt(jnp.where(bad, 1.0, b))
    return jnp.where(bad | (~jnp.isfinite(jax.lax.stop_gradient(res))), jnp.nan, res)


def _safe_sqrt_ratio(num: Array, den: Array) -> Array:
    """Overflow/underflow-safe ``sqrt(num) / sqrt(den)`` with isolated VJP."""
    n_raw, d_raw = jax.lax.stop_gradient(num), jax.lax.stop_gradient(den)
    bad = (~jnp.isfinite(n_raw)) | (n_raw <= 0.0) | (~jnp.isfinite(d_raw)) | (d_raw <= 0.0)
    res = jnp.sqrt(jnp.where(bad, 1.0, num)) / jnp.sqrt(jnp.where(bad, 1.0, den))
    return jnp.where(bad | (~jnp.isfinite(jax.lax.stop_gradient(res))), jnp.nan, res)


def _check_matching_arrays(checks: list[tuple[str, Any, Any]], kind: str) -> None:
    for fname, arr_a, arr_b in checks:
        na, nb = _try_concrete_np(arr_a), _try_concrete_np(arr_b)
        if na is not None and nb is not None:
            if na.shape != nb.shape or not np.allclose(
                na, nb, rtol=1e-12, atol=1e-15, equal_nan=True
            ):
                raise ValueError(
                    f"is_auto=True passed distinct {kind} tracers whose {fname} arrays differ."
                )


def _resolve_pair_and_auto(
    tracer_a: Tracer,
    tracer_b: Tracer | None,
    is_auto: bool | None,
    *,
    allow_implicit_same: bool = False,
) -> tuple[Tracer, bool, bool]:
    """Return ``(resolved_tracer_b, effective_is_auto, same_object)``.

    Explicit contract matching eager, ``jax.jit``, and ``jax.vmap``:
    - ``tracer_b is None`` -> auto (rejects ``is_auto=False``).
    - ``tracer_b is not None`` and ``is_auto is None`` -> defaults to cross
      (``eff_auto=False``), and raises ``ValueError`` if ``tracer_a is tracer_b``
      (unless ``allow_implicit_same=True`` for ``two_halo_power_spectrum`` where
      auto and cross share the identical formula).
    """
    if is_auto is not None and not isinstance(is_auto, bool):
        raise TypeError(f"is_auto must be a bool or None, got {is_auto!r}.")
    if tracer_b is None:
        if is_auto is False:
            raise ValueError("is_auto=False requires an explicit tracer_b.")
        return tracer_a, True, True
    same_obj = tracer_a is tracer_b
    if is_auto is None:
        if same_obj and not allow_implicit_same:
            raise ValueError(
                f"Ambiguous auto vs. cross pair: the same tracer object {tracer_a.name!r} "
                "was passed for both tracer_a and tracer_b with is_auto=None. Pass "
                "tracer_b=None (recommended for jit/vmap) or is_auto=True for an "
                "auto-spectrum, or is_auto=False for a cen-cen-included cross-spectrum."
            )
        return tracer_b, False, same_obj

    eff_auto = is_auto
    if eff_auto and not same_obj:
        if tracer_a.kind != tracer_b.kind:
            raise ValueError(
                f"is_auto=True requires matching kinds; got {tracer_a.kind!r} vs {tracer_b.kind!r}."
            )
        if tracer_a.n_channels != tracer_b.n_channels:
            raise ValueError(
                f"is_auto=True requires matching n_channels; got {tracer_a.n_channels} vs {tracer_b.n_channels}."
            )
        if tracer_a.use_cb != tracer_b.use_cb or tracer_a.use_little_h != tracer_b.use_little_h:
            raise ValueError(
                f"is_auto=True requires matching use_cb and use_little_h on "
                f"{tracer_a.name!r} and {tracer_b.name!r}."
            )
        ka, kb = tracer_a.halo_kernel, tracer_b.halo_kernel
        if ka.kind == "discrete":
            if (ka.w_cs_1h is None) != (kb.w_cs_1h is None):
                raise ValueError("is_auto=True requires matching w_cs_1h/w_ss_1h presence.")
            checks: list[tuple[str, Any, Any]] = [
                ("w_cen", ka.w_cen, kb.w_cen),
                ("w_sat", ka.w_sat, kb.w_sat),
                ("u_sat", ka.u_sat, kb.u_sat),
            ]
            if ka.w_cs_1h is not None and kb.w_cs_1h is not None:
                checks.extend(
                    [("w_cs_1h", ka.w_cs_1h, kb.w_cs_1h), ("w_ss_1h", ka.w_ss_1h, kb.w_ss_1h)]
                )
            _check_matching_arrays(checks, "discrete")
        elif ka.kind == "continuous":
            if (ka.i2h_counterterm is None) != (kb.i2h_counterterm is None):
                raise ValueError("is_auto=True requires matching i2h_counterterm presence.")
            checks = [("u_cont", ka.u_cont, kb.u_cont)]
            if ka.i2h_counterterm is not None and kb.i2h_counterterm is not None:
                checks.append(("i2h_counterterm", ka.i2h_counterterm, kb.i2h_counterterm))
            _check_matching_arrays(checks, "continuous")
        else:  # nonlinear_field
            _check_matching_arrays([("pk_nl", ka.pk_nl, kb.pk_nl)], "nonlinear_field")
    return tracer_b, eff_auto, same_obj


def _squeeze_channels(arr_4d: Array, tracer_a: Tracer, tracer_b: Tracer, squeeze: bool) -> Array:
    if not squeeze:
        return arr_4d
    ma, mb = tracer_a.is_multichannel, tracer_b.is_multichannel
    if not ma and not mb:
        return arr_4d[0, 0]
    if not ma and mb:
        return arr_4d[0]
    if ma and not mb:
        return arr_4d[:, 0]
    return arr_4d


def _unsqueeze_to_4d(arr: Array, n_a: int, n_b: int, n_ch_dims: int) -> Array:
    """Expand trailing channel/``(k, z)`` axes to ``(..., n_a, n_b, Nk, Nz)`` (``vmap``-safe)."""
    if n_ch_dims == 2:
        return arr
    n_trailing = 2 + n_ch_dims
    return arr.reshape((*arr.shape[:-n_trailing], n_a, n_b, arr.shape[-2], arr.shape[-1]))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PowerSpectrum3D:
    """Immutable JAX pytree storing 1-halo, 2-halo, and total 3D power spectra.

    Dynamic leaves share shape and units (``cMpc^3`` or ``(cMpc/h)^3``). When
    ``squeeze=True``, single-channel axes are squeezed using
    ``Tracer.is_multichannel`` (1-band ``CIBTracer`` retains its channel axis):
    ``(Nk, Nz)``, ``(Nnu, Nk, Nz)``, or ``(Nnu_a, Nnu_b, Nk, Nz)``. For
    ``decomposition == "nonlinear_field"``, ``p_1h`` is zero and ``p_2h == p_tot``.
    """

    p_1h: Array
    p_2h: Array
    p_tot: Array
    tracer_a: str
    tracer_b: str
    is_auto: bool
    use_little_h: bool
    decomposition: str
    n_channels_a: int
    n_channels_b: int
    squeezed: bool
    n_ch_dims: int = 2

    @property
    def units(self) -> str:
        """Power-spectrum unit string (``'cMpc^3'`` or ``'(cMpc/h)^3'``)."""
        return "(cMpc/h)^3" if self.use_little_h else "cMpc^3"

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of ``p_1h``, ``p_2h``, and ``p_tot``."""
        return tuple(int(s) for s in self.p_tot.shape)

    @property
    def p_1h_4d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nk, Nz)`` view of ``p_1h``."""
        return _unsqueeze_to_4d(self.p_1h, self.n_channels_a, self.n_channels_b, self.n_ch_dims)

    @property
    def p_2h_4d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nk, Nz)`` view of ``p_2h``."""
        return _unsqueeze_to_4d(self.p_2h, self.n_channels_a, self.n_channels_b, self.n_ch_dims)

    @property
    def p_tot_4d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nk, Nz)`` view of ``p_tot``."""
        return _unsqueeze_to_4d(self.p_tot, self.n_channels_a, self.n_channels_b, self.n_ch_dims)

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, Array, Array], tuple[str, str, bool, bool, str, int, int, bool, int]]:
        aux = (
            self.tracer_a,
            self.tracer_b,
            self.is_auto,
            self.use_little_h,
            self.decomposition,
            self.n_channels_a,
            self.n_channels_b,
            self.squeezed,
            self.n_ch_dims,
        )
        return (self.p_1h, self.p_2h, self.p_tot), aux

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[str, str, bool, bool, str, int, int, bool, int],
        children: tuple[Array, Array, Array],
    ) -> "PowerSpectrum3D":
        obj = object.__new__(cls)
        for name, val in zip(("p_1h", "p_2h", "p_tot"), children, strict=True):
            object.__setattr__(obj, name, val)
        for name, val in zip(
            (
                "tracer_a",
                "tracer_b",
                "is_auto",
                "use_little_h",
                "decomposition",
                "n_channels_a",
                "n_channels_b",
                "squeezed",
                "n_ch_dims",
            ),
            aux,
            strict=True,
        ):
            object.__setattr__(obj, name, val)
        return obj


def _combine_1h_2h_impl(
    p_1h: ArrayLike, p_2h: ArrayLike, alpha: Array, *, is_concrete_one: bool
) -> Array:
    """Overflow/underflow-safe, AD-safe ``(p_1h^alpha + p_2h^alpha)^(1/alpha)``.

    Requires non-negative finite ``p_1h``, ``p_2h`` and finite ``alpha > 0``.
    Both concrete Python ``1.0`` and traced ``jnp.array(1.0)`` reject negative
    inputs with ``NaN``.
    """
    p1, p2 = jnp.asarray(p_1h, dtype=jnp.float64), jnp.asarray(p_2h, dtype=jnp.float64)
    p1_raw, p2_raw = jax.lax.stop_gradient(p1), jax.lax.stop_gradient(p2)
    if is_concrete_one:
        bad = (~jnp.isfinite(p1_raw)) | (p1_raw < 0.0) | (~jnp.isfinite(p2_raw)) | (p2_raw < 0.0)
        res = jnp.where(bad, 0.0, p1) + jnp.where(bad, 0.0, p2)
        return jnp.where(bad | (~jnp.isfinite(jax.lax.stop_gradient(res))), jnp.nan, res)

    a_raw = jax.lax.stop_gradient(alpha)
    bad = (
        (~jnp.isfinite(p1_raw))
        | (p1_raw < 0.0)
        | (~jnp.isfinite(p2_raw))
        | (p2_raw < 0.0)
        | (~jnp.isfinite(a_raw))
        | (a_raw <= 0.0)
    )
    both_zero = (~bad) & (p1_raw == 0.0) & (p2_raw == 0.0)
    s = jnp.maximum(jnp.where(bad, 0.0, p1_raw), jnp.where(bad, 0.0, p2_raw))
    safe_s = jnp.where(bad | both_zero, 1.0, s)
    safe_a = jnp.where(bad, 1.0, alpha)

    # Order (p_hi, p_lo) by stop_gradient so crossover p1 == p2 has zero kink in AD.
    a_is_max = p1_raw >= p2_raw
    p_hi = jnp.where(a_is_max, p1, p2)
    p_lo = jnp.where(a_is_max, p2, p1)
    p_hi_pos = jax.lax.stop_gradient(p_hi) > 0.0
    p_lo_pos = jax.lax.stop_gradient(p_lo) > 0.0
    active_hi = p_hi_pos & (~bad) & (~both_zero)
    active_lo = p_lo_pos & (~bad) & (~both_zero)

    safe_p_hi = jnp.where(active_hi, p_hi, 1.0)
    safe_p_lo = jnp.where(active_lo, p_lo, 1.0)
    log_p_hi = jnp.log(safe_p_hi)
    # Exact identity: (p_hi^a + p_lo^a)^(1/a) = p_hi * exp(log1p((p_lo/p_hi)^a) / a).
    # Compute (p_lo / p_hi)^a in log space to avoid subnormal/DAZ underflow for small alpha.
    expo_lo = safe_a * (jnp.log(safe_p_lo) - log_p_hi)
    lo_under = jax.lax.stop_gradient(expo_lo) < _LOG_DBL_MIN_SAFE
    u_lo_pow_active = jnp.where(
        lo_under,
        0.0,
        jnp.exp(jnp.where(lo_under, _LOG_DBL_MIN_SAFE, expo_lo)),
    )
    a_is_one = a_raw == 1.0
    u_lo_pow = jnp.where(
        active_lo,
        u_lo_pow_active,
        jnp.where(a_is_one, jnp.where(bad | both_zero, 0.0, p_lo) / safe_s, 0.0),
    )

    expo = jnp.log1p(u_lo_pow) / safe_a
    expo_raw = jax.lax.stop_gradient(expo)
    bad_expo = (~jnp.isfinite(expo_raw)) | (expo_raw > _LOG_DBL_MAX)
    # Guard expo before exp so 0.0 * inf = NaN cannot poison reverse-mode VJPs.
    res = safe_p_hi * jnp.exp(jnp.where(bad_expo, 0.0, expo))

    zero_branch = jnp.where(
        a_is_one, jnp.where(bad, 0.0, p1) + jnp.where(bad, 0.0, p2), 0.0
    )
    bad_res = bad | ((~both_zero) & (bad_expo | (~jnp.isfinite(jax.lax.stop_gradient(res)))))
    safe_res = jnp.where(bad_res | both_zero, 0.0, res)
    return jnp.where(bad_res, jnp.nan, jnp.where(both_zero, zero_branch, safe_res))


def combine_1h_2h(
    p_1h: ArrayLike, p_2h: ArrayLike, hmalpha: ArrayLike | None = None
) -> Array:
    """Combine 1-halo and 2-halo spectra via ``(p_1h^alpha + p_2h^alpha)^(1/alpha)``.

    Uses a ``stop_gradient``-scaled, log-space ``l_alpha``-norm (zero
    overflow/underflow, no crossover kink in AD). Defaults to
    ``DEFAULT_HMALPHA = 0.7`` with a ``UserWarning`` when ``hmalpha=None``; pass
    ``1.0`` for plain ``p_1h + p_2h``.

    Note on boundary derivatives:
        - For ``p_1h = 0, p_2h > 0, alpha < 1``, the true one-sided derivative
          ``dP_tot / dp_1h -> +inf``; this function intentionally clamps it to
          ``0.0`` for HMC/NUTS AD stability.
        - At ``(p_1h > 0, p_2h = 0, alpha = 1.0)`` (traced), 1st derivatives are
          exact ``(1, 1, 0)``, while the mixed 2nd partial ``d^2/(dp_2 dalpha)``
          is clamped synthetically to ``-1.0`` (true limit is ``-inf``).
    """
    alpha, is_one = _resolve_hmalpha(hmalpha, warn_default=True, stacklevel=2)
    return _combine_1h_2h_impl(p_1h, p_2h, alpha, is_concrete_one=is_one)


def tracer_effective_bias(
    grid: CosmologyGrid, structure: HaloStructure, tracer: Tracer
) -> Array:
    """Large-scale effective bias ``b_eff(a, z)`` ``(Nch, Nz)`` [dimensionless] at ``u=1``."""
    kernel = _validate_tracer_grid(grid, tracer)
    if kernel.kind != "discrete":
        raise ValueError(
            f"tracer_effective_bias requires a 'discrete' tracer, got {tracer.name!r} "
            f"with kind={kernel.kind!r}."
        )
    _validate_structure(grid, structure, tracer_a=tracer)
    assert kernel.w_cen is not None and kernel.w_sat is not None
    hmf, bad_hmf = _safe_finite(grid.hmf_grid)
    bh, bad_bh = _safe_finite(structure.b_h)
    wm, bad_wm = _safe_finite(grid.w_log10Mh)
    hmf_b, bad_mz = _safe_mul(hmf, bh, bad_hmf, bad_bh)
    hbwm, bad_mz = _safe_mul(hmf_b, wm[:, None], bad_mz, bad_wm[:, None])
    bad_z = jnp.any(bad_mz, axis=0) | jnp.any(bad_wm)
    wc, bad_wc = _safe_finite(kernel.w_cen)
    ws, bad_ws = _safe_finite(kernel.w_sat)
    out = jnp.einsum("mz,cmz->cz", hbwm, wc + ws)
    bad_out = (
        jnp.any(bad_wc | bad_ws, axis=1)
        | bad_z[None, :]
        | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    )
    return jnp.where(bad_out, jnp.nan, out)


def _one_halo_disc_cont(
    safe_hmf_wm: Array, bad_z: Array, disc_tr: Tracer, cont_tr: Tracer
) -> Array:
    kd, kc = disc_tr.halo_kernel, cont_tr.halo_kernel
    assert kd.w_cen is not None and kd.w_sat is not None and kd.u_sat is not None
    assert kc.u_cont is not None
    wc, bad_wc = _safe_finite(kd.w_cen)
    ws, bad_ws = _safe_finite(kd.w_sat)
    ud, bad_ud = _safe_finite(kd.u_sat)
    uc, bad_uc = _safe_finite(kc.u_cont)
    no_bad_ud = jnp.zeros_like(bad_ud)
    a_ud, bad_aud = _safe_mul(safe_hmf_wm[None, :, :], ud, no_bad_ud, bad_ud)
    c_term = jnp.einsum("mz,amz,bkmz->abkz", safe_hmf_wm, wc, uc, optimize=[(0, 1), (0, 1)])
    opt_s = [(1, 2), (0, 1)] if uc.shape[0] < ws.shape[0] else [(0, 2), (0, 1)]
    s_term = jnp.einsum("amz,bkmz,kmz->abkz", ws, uc, a_ud, optimize=opt_s)
    out = c_term + s_term
    bad_out = (
        jnp.any(bad_wc | bad_ws, axis=1)[:, None, None, :]
        | jnp.any(bad_uc, axis=2)[None, :, :, :]
        | jnp.any(bad_aud, axis=1)[None, None, :, :]
        | bad_z[None, None, None, :]
        | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    )
    return jnp.where(bad_out, jnp.nan, out)


def one_halo_power_spectrum(
    grid: CosmologyGrid,
    tracer_a: Tracer,
    tracer_b: Tracer | None = None,
    *,
    is_auto: bool | None = None,
    squeeze: bool = True,
) -> Array:
    """1-halo 3D power spectrum ``P^{1h}_{AB}(k, z)`` [``cMpc^3`` or ``(cMpc/h)^3``].

    Pass ``tracer_b=None`` (recommended under ``jit``/``vmap``) or explicit
    ``is_auto=True`` for auto-spectra. Passing the same object ``(tr, tr)`` with
    ``is_auto=None`` raises ``ValueError``; distinct objects with ``is_auto=None``
    always compute the cen-cen-included cross-spectrum.

    Output shape:
        - ``squeeze=False``: ``(N_a, N_b, Nk, Nz)``.
        - ``squeeze=True``: squeezes single-channel axes via
          ``Tracer.is_multichannel`` (1-band ``CIBTracer`` retains its axis).
    """
    tb, eff_auto, same_obj = _resolve_pair_and_auto(tracer_a, tracer_b, is_auto)
    ka = _validate_tracer_grid(grid, tracer_a)
    kb = ka if same_obj else _validate_tracer_grid(grid, tb)
    if ka.kind == "nonlinear_field" or kb.kind == "nonlinear_field":
        raise ValueError(
            "one_halo_power_spectrum is undefined for nonlinear_field (matter_model='halofit') "
            "tracers. Use power_spectrum_3d(...) (Option ii-clean) or matter_model='halo_model'."
        )
    if ka.kind == "discrete" and kb.kind == "discrete" and eff_auto:
        p_4d = (
            tracer_one_halo_auto_power(grid, tracer_a)
            if same_obj
            else 0.5
            * (tracer_one_halo_auto_power(grid, tracer_a) + tracer_one_halo_auto_power(grid, tb))
        )
        return _squeeze_channels(p_4d, tracer_a, tb, squeeze)
    if ka.kind == "continuous" and kb.kind == "continuous" and same_obj:
        return _squeeze_channels(tracer_one_halo_auto_power(grid, tracer_a), tracer_a, tb, squeeze)

    safe_hmf_wm, bad_z = _sanitize_hmf_wm(grid)
    if ka.kind == "discrete" and kb.kind == "discrete":
        assert ka.w_cen is not None and ka.w_sat is not None and ka.u_sat is not None
        assert kb.w_cen is not None and kb.w_sat is not None and kb.u_sat is not None
        wc_a, bad_wca = _safe_finite(ka.w_cen)
        ws_a, bad_wsa = _safe_finite(ka.w_sat)
        u_a, bad_ua = _safe_finite(ka.u_sat)
        wc_b, bad_wcb = _safe_finite(kb.w_cen)
        ws_b, bad_wsb = _safe_finite(kb.w_sat)
        u_b, bad_ub = _safe_finite(kb.u_sat)
        no_bad_ua = jnp.zeros_like(bad_ua)
        no_bad_ub = jnp.zeros_like(bad_ub)
        a_ua, bad_aua = _safe_mul(safe_hmf_wm[None, :, :], u_a, no_bad_ua, bad_ua)
        a_ub, bad_aub = _safe_mul(safe_hmf_wm[None, :, :], u_b, no_bad_ub, bad_ub)
        a_uab, bad_auab = _safe_mul(a_ua, u_b, bad_aua, bad_ub)
        cc = jnp.einsum("mz,amz,bmz->abz", safe_hmf_wm, wc_a, wc_b)[:, :, None, :]
        cs = jnp.einsum("amz,bmz,kmz->abkz", wc_a, ws_b, a_ub, optimize=[(1, 2), (0, 1)])
        sc = jnp.einsum("amz,bmz,kmz->abkz", ws_a, wc_b, a_ua, optimize=[(0, 2), (0, 1)])
        opt_ss = [(0, 2), (0, 1)] if ws_a.shape[0] <= ws_b.shape[0] else [(1, 2), (0, 1)]
        ss = jnp.einsum("amz,bmz,kmz->abkz", ws_a, ws_b, a_uab, optimize=opt_ss)
        out = cc + cs + sc + ss
        bad_out = (
            jnp.any(bad_wca | bad_wsa, axis=1)[:, None, None, :]
            | jnp.any(bad_wcb | bad_wsb, axis=1)[None, :, None, :]
            | jnp.any(bad_aua | bad_aub | bad_auab, axis=1)[None, None, :, :]
            | bad_z[None, None, None, :]
            | (~jnp.isfinite(jax.lax.stop_gradient(out)))
        )
        p_4d = jnp.where(bad_out, jnp.nan, out)
    elif ka.kind == "discrete" and kb.kind == "continuous":
        p_4d = _one_halo_disc_cont(safe_hmf_wm, bad_z, tracer_a, tb)
    elif ka.kind == "continuous" and kb.kind == "discrete":
        p_4d = jnp.swapaxes(_one_halo_disc_cont(safe_hmf_wm, bad_z, tb, tracer_a), 0, 1)
    else:
        assert ka.u_cont is not None and kb.u_cont is not None
        uc_a, bad_ua = _safe_finite(ka.u_cont)
        uc_b, bad_ub = _safe_finite(kb.u_cont)
        hmf_uc_a, bad_hua = _safe_mul(
            safe_hmf_wm[None, None, :, :], uc_a, jnp.zeros_like(bad_ua), bad_ua
        )
        out = jnp.einsum("akmz,bkmz->abkz", hmf_uc_a, uc_b)
        bad_out = (
            jnp.any(bad_hua, axis=2)[:, None, :, :]
            | jnp.any(bad_ub, axis=2)[None, :, :, :]
            | bad_z[None, None, None, :]
            | (~jnp.isfinite(jax.lax.stop_gradient(out)))
        )
        p_4d = jnp.where(bad_out, jnp.nan, out)
    return _squeeze_channels(p_4d, tracer_a, tb, squeeze)


def two_halo_power_spectrum(
    grid: CosmologyGrid,
    structure: HaloStructure,
    tracer_a: Tracer,
    tracer_b: Tracer | None = None,
    *,
    squeeze: bool = True,
) -> Array:
    """2-halo 3D power spectrum ``P^{2h}_{AB}(k, z)`` [``cMpc^3`` or ``(cMpc/h)^3``].

    Uses ``P_cb^lin`` for ``use_cb=(T,T)``, ``P_mm^lin`` for ``(F,F)``, and
    factored ``sqrt(P_cb^lin) * sqrt(P_mm^lin)`` for ``(T,F)/(F,T)``. Callers
    must pass the same :class:`HaloStructure` used to build continuous
    ``halo_model`` tracers (see module docstring).

    Output shape: ``(N_a, N_b, Nk, Nz)`` when ``squeeze=False``; single-channel
    axes squeezed via ``Tracer.is_multichannel`` when ``squeeze=True``.
    """
    tb, _, same_obj = _resolve_pair_and_auto(
        tracer_a, tracer_b, None, allow_implicit_same=True
    )
    ka = _validate_tracer_grid(grid, tracer_a)
    kb = ka if same_obj else _validate_tracer_grid(grid, tb)
    if ka.kind == "nonlinear_field" or kb.kind == "nonlinear_field":
        raise ValueError(
            "two_halo_power_spectrum is undefined for nonlinear_field (matter_model='halofit') "
            "tracers. Use power_spectrum_3d(...) (Option ii-clean) or matter_model='halo_model'."
        )
    _validate_structure(grid, structure, tracer_a=tracer_a, tracer_b=None if same_obj else tb)
    i_a = tracer_two_halo_integral(grid, structure, tracer_a)
    i_b = i_a if same_obj else tracer_two_halo_integral(grid, structure, tb)

    if tracer_a.use_cb and tb.use_cb:
        plin = jnp.asarray(grid.matter_pk_grid(use_cb=True), dtype=jnp.float64)
    elif (not tracer_a.use_cb) and (not tb.use_cb):
        plin = jnp.asarray(grid.matter_pk_grid(use_cb=False), dtype=jnp.float64)
    else:
        plin = _safe_sqrt_prod(
            jnp.asarray(grid.matter_pk_grid(use_cb=True), dtype=jnp.float64),
            jnp.asarray(grid.matter_pk_grid(use_cb=False), dtype=jnp.float64),
            require_pos=True,
        )

    sa, bad_ia = _safe_finite(i_a)
    sb, bad_ib = _safe_finite(i_b)
    sp, bad_p = _safe_finite(plin)
    out = jnp.einsum("akz,bkz,kz->abkz", sa, sb, sp)
    bad_out = (
        bad_ia[:, None, :, :]
        | bad_ib[None, :, :, :]
        | bad_p[None, None, :, :]
        | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    )
    return _squeeze_channels(jnp.where(bad_out, jnp.nan, out), tracer_a, tb, squeeze)


def power_spectrum_3d(
    grid: CosmologyGrid,
    tracer_a: Tracer,
    tracer_b: Tracer | None = None,
    *,
    structure: HaloStructure | None = None,
    hmalpha: ArrayLike | None = None,
    is_auto: bool | None = None,
    squeeze: bool = True,
) -> PowerSpectrum3D:
    """Compute ``PowerSpectrum3D`` for any ``(tracer_a, tracer_b)`` pair.

    Handles halo-model pairs (with ``DEFAULT_HMALPHA = 0.7`` + ``UserWarning``
    when ``hmalpha=None``), ``halofit x halofit`` (``P_mm^nl``), and Option
    ``ii-clean`` ``discrete x halofit`` (``b_eff^X sqrt(P_cb/P_mm) P_mm^nl``,
    no 1h term; linear/quasi-linear scales ``k <= 0.1-0.2 cMpc^-1``). Raises
    ``ValueError`` for ``continuous x halofit``.

    Auto vs. cross contract:
        Pass ``tracer_b=None`` (recommended under ``jax.jit``/``jax.vmap``) or
        explicit ``is_auto=True`` for auto-spectra. Passing the exact same
        object ``(tr, tr)`` with ``is_auto=None`` raises ``ValueError``;
        distinct tracer objects with ``is_auto=None`` always compute the
        cen-cen-included cross-spectrum (including after ``tree_map``).

    Output shape:
        ``(N_a, N_b, Nk, Nz)`` when ``squeeze=False``; single-channel axes
        squeezed via ``Tracer.is_multichannel`` when ``squeeze=True``.
    """
    tb, eff_auto, same_obj = _resolve_pair_and_auto(tracer_a, tracer_b, is_auto)
    ka = _validate_tracer_grid(grid, tracer_a)
    kb = ka if same_obj else _validate_tracer_grid(grid, tb)
    is_nl_a, is_nl_b = ka.kind == "nonlinear_field", kb.kind == "nonlinear_field"

    if (is_nl_a and kb.kind == "continuous") or (is_nl_b and ka.kind == "continuous"):
        raise ValueError(
            f"Cannot mix continuous halo-model tracer with nonlinear_field (halofit) tracer "
            f"({tracer_a.name!r} [{ka.kind}] x {tb.name!r} [{kb.kind}]). Construct the "
            "lensing/magnification tracer with matter_model='halo_model' for consistent "
            "1h+2h halo-model cross-spectra."
        )

    if is_nl_a and is_nl_b:
        if hmalpha is not None:
            _resolve_hmalpha(hmalpha, warn_default=False, stacklevel=2)
        assert ka.pk_nl is not None and kb.pk_nl is not None
        pk_a = jnp.asarray(ka.pk_nl, dtype=jnp.float64)
        if same_obj or ka.pk_nl is kb.pk_nl:
            pk_raw = jax.lax.stop_gradient(pk_a)
            bad_p = (~jnp.isfinite(pk_raw)) | (pk_raw <= 0.0)
            p_tot_4d = jnp.where(bad_p, jnp.nan, pk_a)[None, None, :, :]
        else:
            pk_b = jnp.asarray(kb.pk_nl, dtype=jnp.float64)
            p_tot_4d = _safe_sqrt_prod(pk_a, pk_b, require_pos=True)[None, None, :, :]
        p_1h_4d, p_2h_4d, decomp = jnp.zeros_like(p_tot_4d), p_tot_4d, "nonlinear_field"
    elif is_nl_a or is_nl_b:
        if hmalpha is not None:
            _resolve_hmalpha(hmalpha, warn_default=False, stacklevel=2)
        disc_tr, nl_tr = (tb, tracer_a) if is_nl_a else (tracer_a, tb)
        struct = _validate_structure(grid, structure, tracer_a=disc_tr)
        b_eff, bad_b = _safe_finite(tracer_effective_bias(grid, struct, disc_tr))
        assert nl_tr.halo_kernel.pk_nl is not None
        pk_nl, bad_nl = _safe_pos_finite(nl_tr.halo_kernel.pk_nl, fill=0.0)
        if disc_tr.use_cb != nl_tr.use_cb:
            nu_fac, bad_nu = _safe_finite(
                _safe_sqrt_ratio(
                    jnp.asarray(grid.matter_pk_grid(use_cb=disc_tr.use_cb), dtype=jnp.float64),
                    jnp.asarray(grid.matter_pk_grid(use_cb=nl_tr.use_cb), dtype=jnp.float64),
                )
            )
            eff_pk, bad_k = _safe_mul(nu_fac, pk_nl, bad_nu, bad_nl)
        else:
            eff_pk, bad_k = pk_nl, bad_nl
        p_ckz = jnp.einsum("cz,kz->ckz", b_eff, eff_pk)
        bad_ckz = bad_b[:, None, :] | bad_k[None, :, :] | (~jnp.isfinite(jax.lax.stop_gradient(p_ckz)))
        p_ckz = jnp.where(bad_ckz, jnp.nan, p_ckz)
        p_tot_4d = p_ckz[None, :, :, :] if is_nl_a else p_ckz[:, None, :, :]
        p_1h_4d, p_2h_4d, decomp = jnp.zeros_like(p_tot_4d), p_tot_4d, "nonlinear_field"
    else:
        struct = _validate_structure(grid, structure, tracer_a=tracer_a, tracer_b=None if same_obj else tb)
        alpha, is_one = _resolve_hmalpha(hmalpha, warn_default=True, stacklevel=2)
        second_arg = None if (same_obj and eff_auto) else tb
        p_1h_4d = one_halo_power_spectrum(
            grid, tracer_a, second_arg, is_auto=eff_auto, squeeze=False
        )
        p_2h_4d = two_halo_power_spectrum(
            grid, struct, tracer_a, second_arg, squeeze=False
        )
        p_tot_4d = _combine_1h_2h_impl(p_1h_4d, p_2h_4d, alpha, is_concrete_one=is_one)
        decomp = "halo_model"

    n_ch_dims = (int(tracer_a.is_multichannel) + int(tb.is_multichannel)) if squeeze else 2
    return PowerSpectrum3D(
        p_1h=_squeeze_channels(p_1h_4d, tracer_a, tb, squeeze),
        p_2h=_squeeze_channels(p_2h_4d, tracer_a, tb, squeeze),
        p_tot=_squeeze_channels(p_tot_4d, tracer_a, tb, squeeze),
        tracer_a=tracer_a.name,
        tracer_b=tb.name,
        is_auto=eff_auto,
        use_little_h=grid.use_little_h,
        decomposition=decomp,
        n_channels_a=tracer_a.n_channels,
        n_channels_b=tb.n_channels,
        squeezed=bool(squeeze),
        n_ch_dims=n_ch_dims,
    )
