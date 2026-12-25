"""Pure-JAX differentiable Limber angular power spectra ``C_{XY}(ell)``.

Projects :class:`~galCIB.powerspectra.pk3d.PowerSpectrum3D` onto flat-sky
angular multipoles via the (extended) Limber approximation with vectorized
interpolation and composite Simpson redshift quadrature (zero Python loops
over ``Nell``, ``Nz``, or ``Nnu_pairs``), ``float64`` precision, and AD-safe
``stop_gradient`` + double-``jnp.where`` guards.

Conventions
-----------
- Extended Limber wavenumber: ``k(ell, z) = (ell + limber_offset) / chi(z)``
  with default ``DEFAULT_LIMBER_OFFSET = 0.5`` (set ``0.0`` for ``DopplerCIB``
  / legacy parity).
- Interpolation: default ``interp_mode="log_log"`` (linear in ``ln P`` vs.
  ``ln k``, falling back seamlessly via ``stop_gradient`` + double-``jnp.where``
  to linear-in-``ln k`` whenever either bracket endpoint is ``<= 0``, e.g.
  ``nonlinear_field`` ``p_1h = 0`` or zero-support tails). Also supports
  ``"lin_logk"`` and ``"lin_k"`` (legacy ``np.interp`` parity).
- Out-of-range ``k`` policy: default ``oob_policy="zero"`` with a concrete
  ``UserWarning`` whenever any supported (``W_A W_B != 0``) ``(ell, z)`` point
  lies outside ``[k_min, k_max]``. Also supports ``"clamp"`` and ``"raise"``.
- Output units (``sr`` tracked): ``"sr"`` (0 CIB legs: ``gg, gmu, mumu, kk``),
  ``"Jy"`` / ``"MJy"`` (1 CIB leg: ``gI, muI, kI``), ``"Jy^2/sr"`` /
  ``"MJy^2/sr"`` (2 CIB legs: ``II``). ``shot_noise`` inputs are always in
  native tracer units (``sr`` / ``Jy`` / ``Jy^2/sr``) and scaled uniformly by
  ``cib_units`` at output.
- Single-application CIB color correction: applied exclusively here (never in
  ``CIBTracer.W_cib`` or ``PowerSpectrum3D``). Defaults to
  ``color_correct_shot_noise=True`` (Maniyar+2021 A&A 645, A40, p. 9 para 1);
  pass ``False`` for ``DopplerCIB`` bestfit-table parity.
"""

from dataclasses import dataclass
import math
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
import numpy as np

from ..cosmology.grid import CosmologyGrid
from ..halo.structure import HaloStructure
from ..numerics.config import enable_x64
from ..numerics.interp import Interp1DWeights, precompute_interp1d
from ..tracers.base import Tracer, _validate_tracer_grid
from ..tracers.models import CIBTracer, GalaxyTracer, MagnificationTracer
from .pk3d import (
    PowerSpectrum3D,
    _check_concrete,
    _resolve_hmalpha,
    _safe_finite,
    _safe_mul,
    _safe_pos_finite,
    _squeeze_channels,
    _try_concrete_np,
    power_spectrum_3d,
)

enable_x64()

DEFAULT_LIMBER_OFFSET: float = 0.5
VALID_INTERP_MODES: tuple[str, ...] = ("log_log", "lin_logk", "lin_k")
VALID_OOB_POLICIES: tuple[str, ...] = ("zero", "clamp", "raise")
VALID_CIB_UNITS: tuple[str, ...] = ("Jy/sr", "MJy/sr")
_CIB_UNIT_SCALE: dict[str, float] = {"Jy/sr": 1.0, "MJy/sr": 1e-6}
_LOG_DBL_MAX: float = float(math.log(np.finfo(np.float64).max))


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool (True or False), got {value!r}.")
    return value


def _check_choice(value: object, name: str, valid: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}.")
    if value not in valid:
        raise ValueError(f"{name} must be one of {valid}, got {value!r}.")
    return value


def _validate_limber_offset(limber_offset: object) -> float:
    if isinstance(limber_offset, bool):
        raise TypeError(
            f"limber_offset must be a finite real number, got bool {limber_offset!r}."
        )
    if not isinstance(limber_offset, (int, float, np.number)) or isinstance(
        limber_offset, (complex, np.complexfloating)
    ):
        raise TypeError(
            f"limber_offset must be a finite real number, got {type(limber_offset).__name__}."
        )
    val = float(limber_offset)
    if not math.isfinite(val):
        raise ValueError(f"limber_offset must be finite, got {limber_offset!r}.")
    return val


def _unsqueeze_to_3d(arr: Array, n_a: int, n_b: int, n_ch_dims: int) -> Array:
    """Expand trailing channel/``ell`` axes to ``(..., n_a, n_b, Nell)`` (``vmap``-safe)."""
    if n_ch_dims == 2:
        return arr
    n_trailing = 1 + n_ch_dims
    return arr.reshape((*arr.shape[:-n_trailing], n_a, n_b, arr.shape[-1]))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LimberWeights:
    """Precomputed cosmology-and-``ell`` Limber interpolation pytree.

    Attributes:
        ell: Angular multipole grid of shape ``(Nell,)``.
        k_lz: Limber wavenumber grid ``(ell + delta_ell) / chi(z)`` of shape
            ``(Nell, Nz)`` [``cMpc^-1`` or ``h cMpc^-1``].
        interp: :class:`~galCIB.numerics.interp.Interp1DWeights` mapping
            ``grid.k`` (or ``ln grid.k``) onto ``k_lz`` (or ``ln k_lz``).
        limber_offset: Extended Limber shift ``delta_ell`` (static aux).
        interp_mode: One of ``VALID_INTERP_MODES`` (static aux).
        use_little_h: Active unit convention (static aux).
        Nk: Source wavenumber grid length (static aux).
        Nz: Source redshift grid length (static aux).
    """

    ell: Array
    k_lz: Array
    interp: Interp1DWeights
    limber_offset: float
    interp_mode: str
    use_little_h: bool
    Nk: int
    Nz: int

    @property
    def Nell(self) -> int:
        """Number of angular multipoles."""
        return int(self.ell.shape[-1])

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, Array, Interp1DWeights], tuple[float, str, bool, int, int]]:
        aux = (self.limber_offset, self.interp_mode, self.use_little_h, self.Nk, self.Nz)
        return (self.ell, self.k_lz, self.interp), aux

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[float, str, bool, int, int],
        children: tuple[Array, Array, Interp1DWeights],
    ) -> "LimberWeights":
        obj = object.__new__(cls)
        object.__setattr__(obj, "ell", children[0])
        object.__setattr__(obj, "k_lz", children[1])
        object.__setattr__(obj, "interp", children[2])
        object.__setattr__(obj, "limber_offset", aux[0])
        object.__setattr__(obj, "interp_mode", aux[1])
        object.__setattr__(obj, "use_little_h", aux[2])
        object.__setattr__(obj, "Nk", aux[3])
        object.__setattr__(obj, "Nz", aux[4])
        return obj


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class AngularPowerSpectrum:
    """Immutable JAX pytree storing projected angular power spectra ``C_{AB}(ell)``.

    Dynamic leaves share shape ``(Nell,)``, ``(Nnu, Nell)``, or
    ``(Nnu_a, Nnu_b, Nell)`` (when ``squeezed=True``) or ``(N_a, N_b, Nell)``
    (when ``squeezed=False``), and always satisfy ``cl_tot == cl_clust + cl_shot``.
    Note that in ``interp_mode="log_log"``, ``cl_1h + cl_2h`` can differ slightly
    from ``cl_clust`` even at ``hmalpha=1.0`` because log-log interpolation is
    nonlinear (use ``"lin_logk"`` for exact additivity).

    Attributes:
        ell: Angular multipole grid, shape ``(Nell,)`` [dimensionless].
        cl_1h: 1-halo angular power spectrum [``units``].
        cl_2h: 2-halo angular power spectrum [``units``].
        cl_clust: Total clustering angular power spectrum [``units``].
        cl_shot: Shot-noise contribution [``units``].
        cl_tot: Total observed spectrum ``cl_clust + cl_shot`` [``units``].
        tracer_a: Name of first tracer (static aux).
        tracer_b: Name of second tracer (static aux).
        is_auto: Whether this is an auto-spectrum (static aux).
        units: ``sr``-tracked unit string (``"sr"``, ``"Jy"``, ``"MJy"``,
            ``"Jy^2/sr"``, or ``"MJy^2/sr"``; static aux).
        cib_units: Requested CIB unit convention (``"Jy/sr"`` or ``"MJy/sr"``;
            static aux).
        limber_offset: Extended Limber shift ``delta_ell`` (static aux).
        interp_mode: Interpolation mode (static aux).
        oob_policy: Out-of-range ``k`` policy (static aux).
        color_corrected: Whether CIB color corrections were applied (static aux).
        color_correct_shot_noise: Whether color corrections were applied to shot
            noise (static aux).
        decomposition: ``"halo_model"``, ``"nonlinear_field"``, or ``"mixed"``
            (static aux).
        projection: Set to ``"limber"`` (hook for future ``nonlimber.py``;
            static aux).
        n_channels_a: Channel count of tracer A (static aux).
        n_channels_b: Channel count of tracer B (static aux).
        squeezed: Whether single-channel axes were squeezed (static aux).
        n_ch_dims: Number of un-squeezed channel dims (static aux).
    """

    ell: Array
    cl_1h: Array
    cl_2h: Array
    cl_clust: Array
    cl_shot: Array
    cl_tot: Array
    tracer_a: str
    tracer_b: str
    is_auto: bool
    units: str
    cib_units: str
    limber_offset: float
    interp_mode: str
    oob_policy: str
    color_corrected: bool
    color_correct_shot_noise: bool
    decomposition: str
    projection: str
    n_channels_a: int
    n_channels_b: int
    squeezed: bool
    n_ch_dims: int = 2

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of ``cl_1h``, ``cl_2h``, ``cl_clust``, ``cl_shot``, and ``cl_tot``."""
        return tuple(int(s) for s in self.cl_tot.shape)

    @property
    def cl_1h_3d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nell)`` view of ``cl_1h``."""
        return _unsqueeze_to_3d(self.cl_1h, self.n_channels_a, self.n_channels_b, self.n_ch_dims)

    @property
    def cl_2h_3d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nell)`` view of ``cl_2h``."""
        return _unsqueeze_to_3d(self.cl_2h, self.n_channels_a, self.n_channels_b, self.n_ch_dims)

    @property
    def cl_clust_3d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nell)`` view of ``cl_clust``."""
        return _unsqueeze_to_3d(
            self.cl_clust, self.n_channels_a, self.n_channels_b, self.n_ch_dims
        )

    @property
    def cl_shot_3d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nell)`` view of ``cl_shot``."""
        return _unsqueeze_to_3d(
            self.cl_shot, self.n_channels_a, self.n_channels_b, self.n_ch_dims
        )

    @property
    def cl_tot_3d(self) -> Array:
        """Canonical ``(..., n_channels_a, n_channels_b, Nell)`` view of ``cl_tot``."""
        return _unsqueeze_to_3d(self.cl_tot, self.n_channels_a, self.n_channels_b, self.n_ch_dims)

    def tree_flatten(
        self,
    ) -> tuple[
        tuple[Array, Array, Array, Array, Array, Array],
        tuple[str, str, bool, str, str, float, str, str, bool, bool, str, str, int, int, bool, int],
    ]:
        children = (
            self.ell,
            self.cl_1h,
            self.cl_2h,
            self.cl_clust,
            self.cl_shot,
            self.cl_tot,
        )
        aux = (
            self.tracer_a,
            self.tracer_b,
            self.is_auto,
            self.units,
            self.cib_units,
            self.limber_offset,
            self.interp_mode,
            self.oob_policy,
            self.color_corrected,
            self.color_correct_shot_noise,
            self.decomposition,
            self.projection,
            self.n_channels_a,
            self.n_channels_b,
            self.squeezed,
            self.n_ch_dims,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[
            str, str, bool, str, str, float, str, str, bool, bool, str, str, int, int, bool, int
        ],
        children: tuple[Array, Array, Array, Array, Array, Array],
    ) -> "AngularPowerSpectrum":
        obj = object.__new__(cls)
        for name, val in zip(
            ("ell", "cl_1h", "cl_2h", "cl_clust", "cl_shot", "cl_tot"), children, strict=True
        ):
            object.__setattr__(obj, name, val)
        for name, val in zip(
            (
                "tracer_a",
                "tracer_b",
                "is_auto",
                "units",
                "cib_units",
                "limber_offset",
                "interp_mode",
                "oob_policy",
                "color_corrected",
                "color_correct_shot_noise",
                "decomposition",
                "projection",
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


def symmetric_matrix_from_triu(vec: ArrayLike, n: int) -> Array:
    """Unpack a 1D upper-triangle vector of length ``n * (n + 1) // 2`` to ``(n, n)``.

    Uses row-major ``jnp.triu_indices(n)`` ordering, matching pre-JAX
    ``AnalysisModel`` / ``PkBuilder`` CIB frequency-pair ordering. Under
    ``jax.jit``, ``n`` must be static (``static_argnums=(1,)``).
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be a positive integer, got {n!r}.")
    n_int = int(n)
    if n_int < 1:
        raise ValueError(f"n must be >= 1, got {n_int}.")
    v = jnp.asarray(vec, dtype=jnp.float64)
    expected = n_int * (n_int + 1) // 2
    if v.ndim != 1 or v.shape[0] != expected:
        raise ValueError(
            f"vec must be 1D of length {expected} for n={n_int}, got shape {v.shape}."
        )
    iu, ju = jnp.triu_indices(n_int)
    mat = jnp.zeros((n_int, n_int), dtype=jnp.float64)
    return mat.at[iu, ju].set(v).at[ju, iu].set(v)


def precompute_limber_weights(
    grid: CosmologyGrid,
    ell: ArrayLike,
    *,
    limber_offset: float = DEFAULT_LIMBER_OFFSET,
    interp_mode: str = "log_log",
) -> LimberWeights:
    """Precompute ``k(ell, z) = (ell + limber_offset) / chi(z)`` interpolation weights.

    Differentiable w.r.t. ``grid.chi`` and ``ell`` (Phase-2 ready) and reusable
    across Phase-1 HMC/NUTS steps. Assumes IEEE-754 normal floats
    (``>= finfo(float64).tiny ~ 2.225e-308``) on XLA CPU backends that enable
    DAZ/FTZ.

    Args:
        grid: :class:`CosmologyGrid` supplying ``k`` [``cMpc^-1`` or ``h cMpc^-1``]
            and ``chi`` [``cMpc`` or ``cMpc/h``].
        ell: 1D angular multipole grid of shape ``(Nell,)`` [dimensionless].
        limber_offset: Extended Limber shift ``delta_ell`` (default ``0.5``).
        interp_mode: One of ``("log_log", "lin_logk", "lin_k")``.

    Returns:
        :class:`LimberWeights` with ``k_lz`` of shape ``(Nell, Nz)`` in active
        grid inverse-length units (``cMpc^-1`` or ``h cMpc^-1``).
    """
    offset = _validate_limber_offset(limber_offset)
    mode = _check_choice(interp_mode, "interp_mode", VALID_INTERP_MODES)
    ell_arr = jnp.asarray(ell, dtype=jnp.float64)
    if ell_arr.ndim != 1 or ell_arr.shape[0] < 1:
        raise ValueError(f"ell must be 1D with length >= 1, got shape {ell_arr.shape}.")

    ell_raw = jax.lax.stop_gradient(ell_arr)
    ell_plus = ell_arr + offset
    ell_plus_raw = jax.lax.stop_gradient(ell_plus)
    bad_ell = (~jnp.isfinite(ell_raw)) | (ell_raw < 0.0) | (~jnp.isfinite(ell_plus_raw)) | (
        ell_plus_raw <= 0.0
    )
    _check_concrete(bad_ell, "ell must be finite, >= 0, and satisfy ell + limber_offset > 0.")

    chi_arr = jnp.asarray(grid.chi, dtype=jnp.float64)
    chi_raw = jax.lax.stop_gradient(chi_arr)
    bad_chi = (~jnp.isfinite(chi_raw)) | (chi_raw <= 0.0)
    _check_concrete(bad_chi, "grid.chi must be finite and strictly positive (> 0).")

    k_arr = jnp.asarray(grid.k, dtype=jnp.float64)
    k_raw = jax.lax.stop_gradient(k_arr)
    bad_kgrid = (~jnp.isfinite(k_raw)) | (k_raw <= 0.0)
    _check_concrete(bad_kgrid, "grid.k must be finite and strictly positive (> 0).")

    bad_ec = bad_ell[:, None] | bad_chi[None, :]
    safe_ep = jnp.where(bad_ell, 1.0, ell_plus)[:, None]
    safe_chi = jnp.where(bad_chi, 1.0, chi_arr)[None, :]
    k_val = safe_ep / safe_chi
    k_val_raw = jax.lax.stop_gradient(k_val)
    bad_klz = bad_ec | (~jnp.isfinite(k_val_raw)) | (k_val_raw <= 0.0)
    k_lz = jnp.where(bad_klz, jnp.nan, k_val)

    safe_k_grid = jnp.where(bad_kgrid, 1.0, k_arr)
    if mode in ("log_log", "lin_logk"):
        x_src = jnp.log(safe_k_grid)
        # Use log(ep) - log(chi) instead of log(ep / chi) to avoid inf - inf = NaN
        # in 2nd/3rd derivatives at extreme chi (e.g. chi <= 1e-110).
        log_ep = jnp.log(jnp.where(bad_ell, 1.0, ell_plus))[:, None]
        log_chi = jnp.log(jnp.where(bad_chi, 1.0, chi_arr))[None, :]
        x_dst = jnp.where(bad_klz, x_src[0], log_ep - log_chi)
    else:
        x_src = safe_k_grid
        x_dst = jnp.where(bad_klz, x_src[0], k_val)

    raw_interp = precompute_interp1d(x_src, x_dst)
    interp = Interp1DWeights(
        idx_lo=raw_interp.idx_lo,
        idx_hi=raw_interp.idx_hi,
        weight=jnp.where(bad_klz, jnp.nan, raw_interp.weight),
        in_bounds=raw_interp.in_bounds & (~bad_klz),
        n_src=raw_interp.n_src,
    )
    return LimberWeights(
        ell=ell_arr,
        k_lz=k_lz,
        interp=interp,
        limber_offset=offset,
        interp_mode=mode,
        use_little_h=grid.use_little_h,
        Nk=grid.Nk,
        Nz=grid.Nz,
    )


def _resolve_limber_weights(
    grid: CosmologyGrid,
    ell: ArrayLike | None,
    weights: LimberWeights | None,
    *,
    limber_offset: float | None,
    interp_mode: str | None,
) -> LimberWeights:
    if (ell is None) == (weights is None):
        raise ValueError("Pass exactly one of 'ell' or 'weights'.")
    if weights is not None:
        if not isinstance(weights, LimberWeights):
            raise TypeError(f"weights must be a LimberWeights, got {type(weights).__name__}.")
        if weights.use_little_h != grid.use_little_h:
            raise ValueError(
                f"Unit-basis mismatch: weights.use_little_h={weights.use_little_h} "
                f"does not match grid.use_little_h={grid.use_little_h}."
            )
        if weights.Nk != grid.Nk or weights.Nz != grid.Nz:
            raise ValueError(
                f"LimberWeights (Nk, Nz)=({weights.Nk}, {weights.Nz}) does not match "
                f"grid ({grid.Nk}, {grid.Nz})."
            )
        if limber_offset is not None:
            off_val = _validate_limber_offset(limber_offset)
            if off_val != weights.limber_offset:
                raise ValueError(
                    f"limber_offset={off_val} conflicts with weights.limber_offset="
                    f"{weights.limber_offset}."
                )
        if interp_mode is not None:
            mode_val = _check_choice(interp_mode, "interp_mode", VALID_INTERP_MODES)
            if mode_val != weights.interp_mode:
                raise ValueError(
                    f"interp_mode={mode_val!r} conflicts with weights.interp_mode="
                    f"{weights.interp_mode!r}."
                )
        return weights
    assert ell is not None
    eff_offset = DEFAULT_LIMBER_OFFSET if limber_offset is None else limber_offset
    eff_mode = "log_log" if interp_mode is None else interp_mode
    return precompute_limber_weights(
        grid, ell, limber_offset=eff_offset, interp_mode=eff_mode
    )


def _check_supported_oob(
    grid: CosmologyGrid,
    weights: LimberWeights,
    w_a: Array,
    w_b: Array,
    oob_policy: str,
    *,
    stacklevel: int,
) -> None:
    try:
        active_z = np.any(np.abs(np.asarray(w_a)) > 0.0, axis=0) & np.any(
            np.abs(np.asarray(w_b)) > 0.0, axis=0
        )
        in_b = np.asarray(weights.interp.in_bounds, dtype=bool)
        k_lz = np.asarray(weights.k_lz, dtype=np.float64)
        k_grid = np.asarray(grid.k, dtype=np.float64)
    except jax.errors.TracerArrayConversionError:
        return
    oob = (~in_b) & active_z[None, :] & np.isfinite(k_lz)
    if not np.any(oob):
        return
    k_oob = k_lz[oob]
    k_lo, k_hi = float(k_grid[0]), float(k_grid[-1])
    msg = (
        f"Limber wavenumber k=(ell+{weights.limber_offset})/chi falls outside "
        f"grid.k=[{k_lo:.4g}, {k_hi:.4g}] at {int(np.sum(oob))} supported "
        f"(ell, z) points (OOB k range [{float(np.min(k_oob)):.4g}, "
        f"{float(np.max(k_oob)):.4g}]); oob_policy={oob_policy!r}."
    )
    if oob_policy == "raise":
        raise ValueError(msg)
    warnings.warn(msg, UserWarning, stacklevel=stacklevel)


def _interp_pk_4d(p_4d: Array, weights: LimberWeights, oob_policy: str) -> Array:
    """Vectorized 2D gather + AD-safe interpolation: ``(Na, Nb, Nk, Nz) -> (Na, Nb, Nell, Nz)``.

    Preserves exact 1st/2nd/3rd-order derivatives w.r.t. ``w`` (hence ``chi`` and
    ``ell``) at exact knots ``w == 0`` and ``w == 1`` whenever both bracket
    endpoints are valid, while isolating unused invalid endpoints. Assumes
    IEEE-754 normal floats (``>= finfo(float64).tiny ~ 2.225e-308``) under XLA
    CPU DAZ/FTZ. Under ``oob_policy="raise"`` inside ``jax.jit``, finite OOB
    points evaluate to ``NaN`` rather than silently clamping.
    """
    z_idx = jnp.arange(weights.Nz, dtype=jnp.int32)[None, :]
    p_lo = jnp.asarray(p_4d[..., weights.interp.idx_lo, z_idx], dtype=jnp.float64)
    p_hi = jnp.asarray(p_4d[..., weights.interp.idx_hi, z_idx], dtype=jnp.float64)
    w = weights.interp.weight[None, None, :, :]

    w_raw = jax.lax.stop_gradient(w)
    lo_raw = jax.lax.stop_gradient(p_lo)
    hi_raw = jax.lax.stop_gradient(p_hi)
    bad_w = ~jnp.isfinite(w_raw)
    bad_lo = ~jnp.isfinite(lo_raw)
    bad_hi = ~jnp.isfinite(hi_raw)

    safe_w = jnp.where(bad_w, 0.0, w)
    safe_lo = jnp.where(bad_lo | bad_w, 0.0, p_lo)
    safe_hi = jnp.where(bad_hi | bad_w, 0.0, p_hi)

    both_fin = (~bad_w) & (~bad_lo) & (~bad_hi)
    w_is_0 = (~bad_w) & (w_raw == 0.0)
    w_is_1 = (~bad_w) & (w_raw == 1.0)
    # Only short-circuit exact knots when the unused endpoint is invalid;
    # otherwise evaluate the blend so d/dw, d/dchi, and d/dell remain exact.
    short_0 = w_is_0 & bad_hi
    short_1 = w_is_1 & bad_lo

    lin_blend = (1.0 - safe_w) * safe_lo + safe_w * safe_hi
    lin_val = jnp.where(short_0, safe_lo, jnp.where(short_1, safe_hi, lin_blend))

    if weights.interp_mode == "log_log":
        both_pos = both_fin & (lo_raw > 0.0) & (hi_raw > 0.0)
        use_log = both_pos
        pos_lo = jnp.where(use_log, p_lo, 1.0)
        pos_hi = jnp.where(use_log, p_hi, 1.0)
        log_lo = jnp.log(pos_lo)
        log_val = log_lo + safe_w * (jnp.log(pos_hi) - log_lo)
        log_raw = jax.lax.stop_gradient(log_val)
        bad_log = use_log & ((~jnp.isfinite(log_raw)) | (log_raw > _LOG_DBL_MAX))
        safe_log_val = jnp.where(use_log & (~bad_log), log_val, 0.0)
        val = jnp.where(use_log, jnp.exp(safe_log_val), lin_val)
        bad_val = (
            bad_w
            | (short_0 & bad_lo)
            | (short_1 & bad_hi)
            | ((~short_0) & (~short_1) & (bad_lo | bad_hi))
            | bad_log
            | (~jnp.isfinite(jax.lax.stop_gradient(val)))
        )
    else:
        val = lin_val
        bad_val = (
            bad_w
            | (short_0 & bad_lo)
            | (short_1 & bad_hi)
            | ((~short_0) & (~short_1) & (bad_lo | bad_hi))
            | (~jnp.isfinite(jax.lax.stop_gradient(val)))
        )

    out = jnp.where(bad_val, jnp.nan, jnp.where(bad_val, 0.0, val))
    oob_mask = (~weights.interp.in_bounds[None, None, :, :]) & (~bad_w)
    if oob_policy == "zero":
        out = jnp.where(oob_mask, 0.0, out)
    elif oob_policy == "raise":
        # Under jax.jit, prevent silent clamping on supported OOB points.
        out = jnp.where(oob_mask, jnp.nan, out)
    return out


def _contract_limber_z(grid: CosmologyGrid, w_a: Array, w_b: Array, p_lz: Array) -> Array:
    """Contract ``sum_z w_z * geom_factor * W_a * W_b * P(k(ell, z), z)`` with AD safety."""
    wz, bad_wz = _safe_finite(grid.w_z)
    geom, bad_g = _safe_finite(grid.geom_factor)
    wa, bad_wa = _safe_finite(w_a)
    wb, bad_wb = _safe_finite(w_b)
    sp, bad_p = _safe_finite(p_lz)

    wz_raw, g_raw = jax.lax.stop_gradient(wz), jax.lax.stop_gradient(geom)
    wa_raw, wb_raw = jax.lax.stop_gradient(wa), jax.lax.stop_gradient(wb)
    p_raw = jax.lax.stop_gradient(sp)

    # Known-finite zero factors suppress badness of sibling factors on the same slice.
    z_wz = (~bad_wz) & (wz_raw == 0.0)
    z_g = (~bad_g) & (g_raw == 0.0)
    z_wa = (~bad_wa) & (wa_raw == 0.0)
    z_wb = (~bad_wb) & (wb_raw == 0.0)
    z_p = (~bad_p) & (p_raw == 0.0)

    zg, bad_zg_mul = _safe_mul(wz, geom, bad_wz, bad_g)
    wab, bad_wab_mul = _safe_mul(
        wa[:, None, :], wb[None, :, :], bad_wa[:, None, :], bad_wb[None, :, :]
    )
    wab_z, bad_wabz_mul = _safe_mul(wab, zg[None, None, :], bad_wab_mul, bad_zg_mul[None, None, :])

    bad_wabz_input = (
        (bad_wa[:, None, :] & (~z_wb[None, :, :]))
        | (bad_wb[None, :, :] & (~z_wa[:, None, :]))
        | (bad_wz[None, None, :] & (~z_g[None, None, :]))
        | (bad_g[None, None, :] & (~z_wz[None, None, :]))
    )
    bad_wabz_input = (
        bad_wabz_input
        & (~(z_wa[:, None, :] | z_wb[None, :, :] | z_wz[None, None, :] | z_g[None, None, :]))
    )
    # Overflow in wa*wb or wz*geom only taints slices where no known-finite zero cancels it.
    zero_factor = z_wa[:, None, :] | z_wb[None, :, :] | z_wz[None, None, :] | z_g[None, None, :]
    bad_wabz_eff = bad_wabz_input | (bad_wabz_mul & (~zero_factor))

    bad_term = (bad_wabz_eff[:, :, None, :] & (~z_p)) | (
        bad_p & (~zero_factor[:, :, None, :])
    )
    out = jnp.einsum("abz,ablz->abl", wab_z, sp)
    bad_out = jnp.any(bad_term, axis=-1) | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    return jnp.where(bad_out, jnp.nan, jnp.where(bad_out, 0.0, out))


def _resolve_units(tracer_a: Tracer, tracer_b: Tracer, cib_units: str) -> tuple[str, float]:
    # Follow-up for tSZ/kSZ: replace isinstance(..., CIBTracer) with a Tracer unit_kind tag.
    units_key = _check_choice(cib_units, "cib_units", VALID_CIB_UNITS)
    n_cib = int(isinstance(tracer_a, CIBTracer)) + int(isinstance(tracer_b, CIBTracer))
    scale = _CIB_UNIT_SCALE[units_key]
    if n_cib == 0:
        return "sr", 1.0
    if n_cib == 1:
        return ("Jy" if units_key == "Jy/sr" else "MJy"), scale
    return ("Jy^2/sr" if units_key == "Jy/sr" else "MJy^2/sr"), scale * scale


def _resolve_shot_noise_3d(
    shot_noise: ArrayLike | None,
    tracer_a: Tracer,
    tracer_b: Tracer,
    n_a: int,
    n_b: int,
    n_ell: int,
    is_auto: bool,
) -> Array:
    """Resolve native-unit shot noise to shape ``(n_a, n_b, n_ell)``."""
    raw = shot_noise
    if raw is None and is_auto and tracer_a.shot_noise is not None:
        raw = tracer_a.shot_noise
    if raw is None:
        return jnp.zeros((n_a, n_b, n_ell), dtype=jnp.float64)

    sn = jnp.asarray(raw, dtype=jnp.float64)
    if sn.ndim == 0:
        if n_a == 1 and n_b == 1:
            sn_3d = jnp.broadcast_to(sn, (1, 1, n_ell))
        else:
            raise ValueError(
                f"Scalar shot_noise is only valid for 1x1 spectra, got ({n_a}, {n_b})."
            )
    elif sn.ndim == 1:
        if n_a == 1 and n_b == 1 and sn.shape[0] == 1:
            sn_3d = jnp.broadcast_to(sn[None, :, None], (1, 1, n_ell))
        elif n_a == 1 and n_b == 1 and sn.shape[0] == n_ell:
            sn_3d = sn[None, None, :]
        elif n_a == 1 and sn.shape[0] == n_b:
            sn_3d = jnp.broadcast_to(sn[None, :, None], (1, n_b, n_ell))
        elif n_b == 1 and sn.shape[0] == n_a:
            sn_3d = jnp.broadcast_to(sn[:, None, None], (n_a, 1, n_ell))
        elif n_a == n_b and is_auto and sn.shape[0] == n_a:
            sn_3d = jnp.broadcast_to(jnp.diag(sn)[:, :, None], (n_a, n_b, n_ell))
        else:
            raise ValueError(
                f"1D shot_noise shape {sn.shape} is incompatible with channels "
                f"({n_a}, {n_b}) and Nell={n_ell}."
            )
    elif sn.ndim == 2:
        if sn.shape == (n_a, n_b):
            if n_a == n_b and is_auto:
                sn_np = _try_concrete_np(sn)
                if sn_np is not None and np.any(
                    np.abs(sn_np - sn_np.T) > 1e-12 * np.maximum(np.abs(sn_np), np.abs(sn_np.T))
                ):
                    raise ValueError("2D auto shot_noise matrix must be symmetric.")
            sn_3d = jnp.broadcast_to(sn[:, :, None], (n_a, n_b, n_ell))
        elif n_a == 1 and sn.shape == (n_b, n_ell):
            sn_3d = sn[None, :, :]
        elif n_b == 1 and sn.shape == (n_a, n_ell):
            sn_3d = sn[:, None, :]
        else:
            raise ValueError(
                f"2D shot_noise shape {sn.shape} is incompatible with channels "
                f"({n_a}, {n_b}) and Nell={n_ell}."
            )
    elif sn.ndim == 3 and sn.shape == (n_a, n_b, n_ell):
        if n_a == n_b and is_auto:
            sn_np = _try_concrete_np(sn)
            if sn_np is not None:
                sn_t = np.swapaxes(sn_np, 0, 1)
                if np.any(
                    np.abs(sn_np - sn_t) > 1e-12 * np.maximum(np.abs(sn_np), np.abs(sn_t))
                ):
                    raise ValueError("3D auto shot_noise matrix must be symmetric.")
        sn_3d = sn
    else:
        raise ValueError(
            f"shot_noise shape {sn.shape} is incompatible with channels "
            f"({n_a}, {n_b}) and Nell={n_ell}."
        )
    _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(sn_3d)), "shot_noise must be finite.")
    return sn_3d


def _resolve_cc_mode(
    tracer_a: Tracer,
    tracer_b: Tracer,
    apply_color_correction: bool,
    color_correct_shot_noise: bool | None,
) -> tuple[bool, bool]:
    apply_cc = _check_bool(apply_color_correction, "apply_color_correction")
    if color_correct_shot_noise is not None:
        return apply_cc, _check_bool(color_correct_shot_noise, "color_correct_shot_noise")
    has_a = tracer_a.color_correction is not None
    has_b = tracer_b.color_correction is not None
    if has_a and has_b and (
        tracer_a.color_correct_shot_noise != tracer_b.color_correct_shot_noise
    ):
        raise ValueError(
            f"Conflicting color_correct_shot_noise flags on {tracer_a.name!r} "
            f"({tracer_a.color_correct_shot_noise}) and {tracer_b.name!r} "
            f"({tracer_b.color_correct_shot_noise}); pass color_correct_shot_noise explicitly."
        )
    if has_a:
        return apply_cc, bool(tracer_a.color_correct_shot_noise)
    if has_b:
        return apply_cc, bool(tracer_b.color_correct_shot_noise)
    return apply_cc, True


def _finalize_cl_outputs(
    tracer_a: Tracer,
    tracer_b: Tracer,
    weights: LimberWeights,
    cl_1h_raw: Array,
    cl_2h_raw: Array,
    cl_clust_raw: Array,
    shot_raw: Array,
    *,
    is_auto: bool,
    oob_policy: str,
    apply_color_correction: bool,
    color_correct_shot_noise: bool | None,
    cib_units: str,
    decomposition: str,
    squeeze: bool,
) -> AngularPowerSpectrum:
    units, unit_scale = _resolve_units(tracer_a, tracer_b, cib_units)
    apply_cc, eff_cc_sn = _resolve_cc_mode(
        tracer_a, tracer_b, apply_color_correction, color_correct_shot_noise
    )
    has_cc = apply_cc and (
        tracer_a.color_correction is not None or tracer_b.color_correction is not None
    )
    if has_cc:
        # Fold unit_scale into each CIB leg before forming ca * cb so MJy/sr
        # avoids premature overflow (e.g. cc=(1e200, 1e115), raw=1.0).
        # Note: asymmetric CC (e.g. Planck x Herschel/SPIRE where one tracer has
        # color_correction=None) is intentionally allowed.
        # Follow-up for tSZ/kSZ: replace isinstance(..., CIBTracer) here and in
        # _resolve_units with a Tracer unit_kind tag.
        is_cib_a = isinstance(tracer_a, CIBTracer)
        is_cib_b = isinstance(tracer_b, CIBTracer)
        leg_scale = _CIB_UNIT_SCALE[_check_choice(cib_units, "cib_units", VALID_CIB_UNITS)]
        ca_src = (
            jnp.ones((tracer_a.n_channels,), dtype=jnp.float64)
            if tracer_a.color_correction is None
            else jnp.asarray(tracer_a.color_correction, dtype=jnp.float64)
        )
        cb_src = (
            jnp.ones((tracer_b.n_channels,), dtype=jnp.float64)
            if tracer_b.color_correction is None
            else jnp.asarray(tracer_b.color_correction, dtype=jnp.float64)
        )
        ca, bad_ca = _safe_pos_finite(ca_src, fill=1.0)
        cb, bad_cb = _safe_pos_finite(cb_src, fill=1.0)
        _check_concrete(bad_ca | bad_cb, "color_correction must be finite and > 0.")
        ca_u = ca * leg_scale if is_cib_a else ca
        cb_u = cb * leg_scale if is_cib_b else cb
        cc_ab, bad_cc = _safe_mul(
            ca_u[:, None, None],
            cb_u[None, :, None],
            bad_ca[:, None, None],
            bad_cb[None, :, None],
        )
        cc_ab = jnp.where(bad_cc, jnp.nan, cc_ab)
    else:
        cc_ab = jnp.full(
            (tracer_a.n_channels, tracer_b.n_channels, 1), unit_scale, dtype=jnp.float64
        )
        bad_cc = jnp.zeros_like(cc_ab, dtype=bool)

    cc_s, bad_ccs = _safe_finite(cc_ab)
    bad_cc_all = bad_cc | bad_ccs

    def _scale_cc(arr: Array, use_cc: bool) -> Array:
        sa, bad_a = _safe_finite(arr)
        factor = cc_s if use_cc else jnp.full_like(cc_s, unit_scale)
        bad_f = bad_cc_all if use_cc else jnp.zeros_like(bad_cc_all)
        res, bad_r = _safe_mul(sa, factor, bad_a, bad_f)
        return jnp.where(bad_r, jnp.nan, res)

    cl_1h = _scale_cc(cl_1h_raw, has_cc)
    cl_2h = _scale_cc(cl_2h_raw, has_cc)
    cl_clust = _scale_cc(cl_clust_raw, has_cc)
    cl_shot = _scale_cc(shot_raw, has_cc and eff_cc_sn)
    sc, bad_c = _safe_finite(cl_clust)
    ss, bad_s = _safe_finite(cl_shot)
    tot = sc + ss
    cl_tot = jnp.where(
        bad_c | bad_s | (~jnp.isfinite(jax.lax.stop_gradient(tot))),
        jnp.nan,
        tot,
    )

    n_ch_dims = (int(tracer_a.is_multichannel) + int(tracer_b.is_multichannel)) if squeeze else 2
    return AngularPowerSpectrum(
        ell=weights.ell,
        cl_1h=_squeeze_channels(cl_1h, tracer_a, tracer_b, squeeze),
        cl_2h=_squeeze_channels(cl_2h, tracer_a, tracer_b, squeeze),
        cl_clust=_squeeze_channels(cl_clust, tracer_a, tracer_b, squeeze),
        cl_shot=_squeeze_channels(cl_shot, tracer_a, tracer_b, squeeze),
        cl_tot=_squeeze_channels(cl_tot, tracer_a, tracer_b, squeeze),
        tracer_a=tracer_a.name,
        tracer_b=tracer_b.name,
        is_auto=bool(is_auto),
        units=units,
        cib_units=cib_units,
        limber_offset=weights.limber_offset,
        interp_mode=weights.interp_mode,
        oob_policy=oob_policy,
        color_corrected=bool(has_cc),
        color_correct_shot_noise=bool(has_cc and eff_cc_sn),
        decomposition=decomposition,
        projection="limber",
        n_channels_a=tracer_a.n_channels,
        n_channels_b=tracer_b.n_channels,
        squeezed=bool(squeeze),
        n_ch_dims=n_ch_dims,
    )


def limber_project(
    grid: CosmologyGrid,
    pk3d: PowerSpectrum3D,
    tracer_a: Tracer,
    tracer_b: Tracer | None = None,
    *,
    ell: ArrayLike | None = None,
    weights: LimberWeights | None = None,
    limber_offset: float | None = None,
    interp_mode: str | None = None,
    oob_policy: str = "zero",
    shot_noise: ArrayLike | None = None,
    apply_color_correction: bool = True,
    color_correct_shot_noise: bool | None = None,
    cib_units: str = "Jy/sr",
    squeeze: bool | None = None,
    _oob_stacklevel: int = 2,
) -> AngularPowerSpectrum:
    """Project a precomputed :class:`PowerSpectrum3D` via the Limber integral.

    .. math::

        C_{AB}(\\ell) = \\int dz\\,\\frac{d\\chi/dz}{\\chi^2(z)}\\,W_A(z)\\,W_B(z)\\,
        P_{AB}\\!\\left(k = \\frac{\\ell + \\delta_\\ell}{\\chi(z)},\\,z\\right)

    Evaluated via composite Simpson quadrature (``grid.w_z``) and vectorized
    2D gather interpolation (zero Python loops). When ``weights`` is provided,
    ``limber_offset`` and ``interp_mode`` default to ``None`` and raise
    ``ValueError`` if explicitly passed with conflicting values. Under
    ``jax.jit``, ``oob_policy="zero"`` silently zeros OOB points with no
    warning — run one eager call first to surface OOB warnings. Asymmetric
    color corrections (e.g., Planck x Herschel/SPIRE where one tracer has
    ``color_correction=None``) are intentionally allowed.

    Shot noise (always supplied in native tracer units ``sr``, ``Jy``, or
    ``Jy^2/sr``) supports ``()``, ``(1,)``, ``(1, 1)``, ``(Nell,)`` for 1x1;
    ``(Nnu,)``, ``(Nnu, Nell)`` for 1xNnu / Nnux1; and ``(Nnu,)`` (diagonal on
    auto), symmetric ``(Nnu, Nnu)``, or ``(Nnu, Nnu, Nell)`` for NnuxNnu.
    """
    if not isinstance(pk3d, PowerSpectrum3D):
        raise TypeError(f"pk3d must be a PowerSpectrum3D, got {type(pk3d).__name__}.")
    oob = _check_choice(oob_policy, "oob_policy", VALID_OOB_POLICIES)
    _check_choice(cib_units, "cib_units", VALID_CIB_UNITS)
    eff_squeeze = pk3d.squeezed if squeeze is None else _check_bool(squeeze, "squeeze")
    tb = tracer_a if tracer_b is None else tracer_b
    _validate_tracer_grid(grid, tracer_a)
    if tb is not tracer_a:
        _validate_tracer_grid(grid, tb)

    if pk3d.use_little_h != grid.use_little_h:
        raise ValueError(
            f"Unit-basis mismatch: pk3d.use_little_h={pk3d.use_little_h} does not "
            f"match grid.use_little_h={grid.use_little_h}."
        )
    if tracer_b is None and not pk3d.is_auto:
        raise ValueError(
            "tracer_b=None requires pk3d.is_auto=True; pass tracer_b explicitly for cross-spectra."
        )
    if (pk3d.n_channels_a, pk3d.n_channels_b) != (tracer_a.n_channels, tb.n_channels):
        raise ValueError(
            f"pk3d channels ({pk3d.n_channels_a}, {pk3d.n_channels_b}) do not match "
            f"tracers ({tracer_a.n_channels}, {tb.n_channels})."
        )
    p_tot_4d = pk3d.p_tot_4d
    if p_tot_4d.shape[-2:] != (grid.Nk, grid.Nz):
        raise ValueError(
            f"pk3d (Nk, Nz)={p_tot_4d.shape[-2:]} does not match grid ({grid.Nk}, {grid.Nz})."
        )

    w = _resolve_limber_weights(
        grid, ell, weights, limber_offset=limber_offset, interp_mode=interp_mode
    )
    # Fail-fast cheap checks before OOB warning, interpolation, or contraction.
    _resolve_cc_mode(tracer_a, tb, apply_color_correction, color_correct_shot_noise)
    shot_raw = _resolve_shot_noise_3d(
        shot_noise, tracer_a, tb, tracer_a.n_channels, tb.n_channels, w.Nell, pk3d.is_auto
    )
    w_a, w_b = tracer_a.W_2d, tb.W_2d
    if (pk3d.tracer_a, pk3d.tracer_b) not in (
        (tracer_a.name, tb.name),
        (tb.name, tracer_a.name),
    ):
        warnings.warn(
            f"pk3d tracer names ({pk3d.tracer_a!r}, {pk3d.tracer_b!r}) do not match "
            f"passed tracers ({tracer_a.name!r}, {tb.name!r}).",
            UserWarning,
            stacklevel=_oob_stacklevel,
        )
    _check_supported_oob(grid, w, w_a, w_b, oob, stacklevel=_oob_stacklevel)

    cl_1h_raw = _contract_limber_z(grid, w_a, w_b, _interp_pk_4d(pk3d.p_1h_4d, w, oob))
    cl_2h_raw = _contract_limber_z(grid, w_a, w_b, _interp_pk_4d(pk3d.p_2h_4d, w, oob))
    cl_clust_raw = _contract_limber_z(grid, w_a, w_b, _interp_pk_4d(p_tot_4d, w, oob))
    return _finalize_cl_outputs(
        tracer_a,
        tb,
        w,
        cl_1h_raw,
        cl_2h_raw,
        cl_clust_raw,
        shot_raw,
        is_auto=pk3d.is_auto,
        oob_policy=oob,
        apply_color_correction=apply_color_correction,
        color_correct_shot_noise=color_correct_shot_noise,
        cib_units=cib_units,
        decomposition=pk3d.decomposition,
        squeeze=eff_squeeze,
    )


def angular_power_spectrum(
    grid: CosmologyGrid,
    tracer_a: Tracer,
    tracer_b: Tracer | None = None,
    *,
    ell: ArrayLike | None = None,
    weights: LimberWeights | None = None,
    structure: HaloStructure | None = None,
    hmalpha: ArrayLike | None = None,
    is_auto: bool | None = None,
    include_cross_cen_cen: bool = False,
    one_halo_damping: bool | ArrayLike = True,
    limber_offset: float | None = None,
    interp_mode: str | None = None,
    oob_policy: str = "zero",
    shot_noise: ArrayLike | None = None,
    apply_color_correction: bool = True,
    color_correct_shot_noise: bool | None = None,
    cib_units: str = "Jy/sr",
    squeeze: bool = True,
    _oob_stacklevel: int = 3,
) -> AngularPowerSpectrum:
    """Compute ``PowerSpectrum3D`` and Limber-project it to :class:`AngularPowerSpectrum`.

    Inherits canonical 3D defaults from :func:`power_spectrum_3d`
    (``hmalpha=0.7`` with ``UserWarning`` when ``None``,
    ``one_halo_damping=True``, ``include_cross_cen_cen=False``) and Limber
    defaults (``limber_offset=0.5``, ``interp_mode="log_log"``,
    ``oob_policy="zero"``, ``cib_units="Jy/sr"``). When ``weights`` is passed,
    ``limber_offset`` and ``interp_mode`` default to ``None`` and raise
    ``ValueError`` if explicitly passed with conflicting values. Under
    ``jax.jit``, ``oob_policy="zero"`` silently zeros OOB points with no
    warning — run one eager call first to surface OOB warnings.

    Returns:
        :class:`AngularPowerSpectrum` with ``sr``-tracked units (``"sr"``,
        ``"Jy"``/``"MJy"``, or ``"Jy^2/sr"``/``"MJy^2/sr"``).
    """
    w = _resolve_limber_weights(
        grid, ell, weights, limber_offset=limber_offset, interp_mode=interp_mode
    )
    pk3d = power_spectrum_3d(
        grid,
        tracer_a,
        tracer_b,
        structure=structure,
        hmalpha=hmalpha,
        is_auto=is_auto,
        include_cross_cen_cen=include_cross_cen_cen,
        one_halo_damping=one_halo_damping,
        squeeze=False,
    )
    return limber_project(
        grid,
        pk3d,
        tracer_a,
        tracer_b,
        weights=w,
        oob_policy=oob_policy,
        shot_noise=shot_noise,
        apply_color_correction=apply_color_correction,
        color_correct_shot_noise=color_correct_shot_noise,
        cib_units=cib_units,
        squeeze=squeeze,
        _oob_stacklevel=_oob_stacklevel,
    )


def _resolve_mag_tracer(
    grid: CosmologyGrid,
    gal_tracer: GalaxyTracer,
    mag_tracer: MagnificationTracer | None,
    structure: HaloStructure | None,
    matter_model: str | None,
) -> MagnificationTracer:
    if mag_tracer is not None:
        if not isinstance(mag_tracer, MagnificationTracer):
            raise TypeError(
                f"mag_tracer must be a MagnificationTracer, got {type(mag_tracer).__name__}."
            )
        if matter_model is not None:
            expected_kind = "continuous" if matter_model == "halo_model" else "nonlinear_field"
            if matter_model not in ("halo_model", "halofit"):
                raise ValueError(
                    f"matter_model must be 'halo_model' or 'halofit', got {matter_model!r}."
                )
            if mag_tracer.kind != expected_kind:
                raise ValueError(
                    f"mag_tracer.kind={mag_tracer.kind!r} conflicts with "
                    f"matter_model={matter_model!r} (expected {expected_kind!r})."
                )
        return mag_tracer
    if not gal_tracer.has_magnification:
        raise ValueError(
            f"GalaxyTracer {gal_tracer.name!r} has no magnification kernel W_mu; "
            "pass mag_tracer explicitly or construct GalaxyTracer with mag_alpha/mag_s."
        )
    eff_model = "halofit" if matter_model is None else matter_model
    return gal_tracer.magnification_tracer(
        grid,
        structure=structure if eff_model == "halo_model" else None,
        matter_model=eff_model,
    )


def _resolve_hmalpha_once(
    hmalpha: ArrayLike | None, one_halo_damping: bool | ArrayLike
) -> Array:
    damping_active = (
        bool(one_halo_damping)
        if isinstance(one_halo_damping, (bool, np.bool_))
        else (one_halo_damping is not None)
    )
    alpha, _ = _resolve_hmalpha(
        hmalpha, warn_default=True, damping_active=damping_active, stacklevel=3
    )
    return alpha


def _validate_cl_mumu(
    cl_mumu: AngularPowerSpectrum,
    w: LimberWeights,
    oob: str,
    mu_tr: MagnificationTracer,
) -> AngularPowerSpectrum:
    if not isinstance(cl_mumu, AngularPowerSpectrum):
        raise TypeError(
            f"cl_mumu must be an AngularPowerSpectrum, got {type(cl_mumu).__name__}."
        )
    if mu_tr.kind == "continuous":
        raise ValueError(
            "Cached cl_mumu is only allowed for matter_model='halofit' "
            "(cosmology-only P_mm^nl). Under matter_model='halo_model', C_mumu "
            "depends on hmalpha and one_halo_damping and must not be cached "
            "across varying halo-model parameters."
        )
    if cl_mumu.units != "sr" or (cl_mumu.n_channels_a, cl_mumu.n_channels_b) != (1, 1):
        raise ValueError(
            f"cl_mumu must be 1x1 with units='sr'; got "
            f"({cl_mumu.n_channels_a}, {cl_mumu.n_channels_b}), units={cl_mumu.units!r}."
        )
    if not cl_mumu.is_auto:
        raise ValueError("cl_mumu must be an auto-spectrum (is_auto=True).")
    if cl_mumu.projection != "limber":
        raise ValueError(
            f"cl_mumu.projection must be 'limber', got {cl_mumu.projection!r}."
        )
    if cl_mumu.oob_policy != oob:
        raise ValueError(
            f"cl_mumu.oob_policy={cl_mumu.oob_policy!r} does not match requested "
            f"oob_policy={oob!r}."
        )
    if cl_mumu.color_corrected:
        raise ValueError("cl_mumu must not carry CIB color corrections.")
    expected_decomp = "halo_model" if mu_tr.kind == "continuous" else "nonlinear_field"
    if cl_mumu.decomposition != expected_decomp:
        raise ValueError(
            f"cl_mumu.decomposition={cl_mumu.decomposition!r} does not match "
            f"mag_tracer kernel kind {mu_tr.kind!r} (expected {expected_decomp!r})."
        )
    if cl_mumu.ell.shape != w.ell.shape:
        raise ValueError(
            f"cl_mumu.ell shape {cl_mumu.ell.shape} does not match {w.ell.shape}."
        )
    if cl_mumu.limber_offset != w.limber_offset or cl_mumu.interp_mode != w.interp_mode:
        raise ValueError(
            f"cl_mumu projection settings ({cl_mumu.limber_offset}, {cl_mumu.interp_mode!r}) "
            f"do not match ({w.limber_offset}, {w.interp_mode!r})."
        )
    e_a, e_b = _try_concrete_np(cl_mumu.ell), _try_concrete_np(w.ell)
    if e_a is not None and e_b is not None and not np.allclose(e_a, e_b, rtol=1e-12, atol=0.0):
        raise ValueError("cl_mumu.ell values do not match the requested ell grid.")
    return cl_mumu


def observed_galaxy_auto_cl(
    grid: CosmologyGrid,
    gal_tracer: GalaxyTracer,
    *,
    ell: ArrayLike | None = None,
    weights: LimberWeights | None = None,
    mag_tracer: MagnificationTracer | None = None,
    cl_mumu: AngularPowerSpectrum | None = None,
    structure: HaloStructure | None = None,
    matter_model: str | None = None,
    hmalpha: ArrayLike | None = None,
    one_halo_damping: bool | ArrayLike = True,
    limber_offset: float | None = None,
    interp_mode: str | None = None,
    oob_policy: str = "zero",
    shot_noise: ArrayLike | None = None,
    squeeze: bool = True,
) -> AngularPowerSpectrum:
    """Assemble ``C_gg^obs(ell) = C_gg + 2 C_gmu + C_mumu + S_gg`` [``sr``].

    Accepts an optional precomputed ``cl_mumu`` for ``matter_model="halofit"``
    (Phase-1 HMC caching; rejected under ``matter_model="halo_model"`` because
    halo-model ``C_mumu`` depends on ``hmalpha`` and ``one_halo_damping``).
    When ``weights`` is passed, ``limber_offset`` and ``interp_mode`` default
    to ``None`` and raise ``ValueError`` if explicitly passed with conflicting
    values.
    """
    if not isinstance(gal_tracer, GalaxyTracer):
        raise TypeError(
            f"gal_tracer must be a GalaxyTracer, got {type(gal_tracer).__name__}."
        )
    oob = _check_choice(oob_policy, "oob_policy", VALID_OOB_POLICIES)
    eff_squeeze = _check_bool(squeeze, "squeeze")
    w = _resolve_limber_weights(
        grid, ell, weights, limber_offset=limber_offset, interp_mode=interp_mode
    )
    mu_tr = _resolve_mag_tracer(grid, gal_tracer, mag_tracer, structure, matter_model)
    shot_raw = _resolve_shot_noise_3d(shot_noise, gal_tracer, gal_tracer, 1, 1, w.Nell, True)
    cl_mm_cached = (
        None if cl_mumu is None else _validate_cl_mumu(cl_mumu, w, oob, mu_tr)
    )
    alpha = _resolve_hmalpha_once(hmalpha, one_halo_damping)
    zero_sn = jnp.zeros((1, 1, w.Nell), dtype=jnp.float64)

    cl_gg = angular_power_spectrum(
        grid,
        gal_tracer,
        weights=w,
        structure=structure,
        hmalpha=alpha,
        is_auto=True,
        one_halo_damping=one_halo_damping,
        oob_policy=oob,
        shot_noise=zero_sn,
        squeeze=False,
        _oob_stacklevel=4,
    )
    cl_gmu = angular_power_spectrum(
        grid,
        gal_tracer,
        mu_tr,
        weights=w,
        structure=structure,
        hmalpha=alpha,
        is_auto=False,
        one_halo_damping=one_halo_damping,
        oob_policy=oob,
        shot_noise=zero_sn,
        squeeze=False,
        _oob_stacklevel=4,
    )
    cl_mm = (
        angular_power_spectrum(
            grid,
            mu_tr,
            weights=w,
            structure=structure,
            hmalpha=alpha,
            is_auto=True,
            one_halo_damping=one_halo_damping,
            oob_policy=oob,
            shot_noise=zero_sn,
            squeeze=False,
            _oob_stacklevel=4,
        )
        if cl_mm_cached is None
        else cl_mm_cached
    )

    cl_1h = cl_gg.cl_1h_3d + 2.0 * cl_gmu.cl_1h_3d + cl_mm.cl_1h_3d
    cl_2h = cl_gg.cl_2h_3d + 2.0 * cl_gmu.cl_2h_3d + cl_mm.cl_2h_3d
    cl_clust = cl_gg.cl_clust_3d + 2.0 * cl_gmu.cl_clust_3d + cl_mm.cl_clust_3d
    decomp = "halo_model" if mu_tr.kind == "continuous" else "mixed"
    return _finalize_cl_outputs(
        gal_tracer,
        gal_tracer,
        w,
        cl_1h,
        cl_2h,
        cl_clust,
        shot_raw,
        is_auto=True,
        oob_policy=oob,
        apply_color_correction=False,
        color_correct_shot_noise=False,
        cib_units="Jy/sr",
        decomposition=decomp,
        squeeze=eff_squeeze,
    )


def observed_galaxy_cib_cl(
    grid: CosmologyGrid,
    gal_tracer: GalaxyTracer,
    cib_tracer: CIBTracer,
    *,
    ell: ArrayLike | None = None,
    weights: LimberWeights | None = None,
    mag_tracer: MagnificationTracer | None = None,
    structure: HaloStructure | None = None,
    matter_model: str | None = None,
    hmalpha: ArrayLike | None = None,
    include_cross_cen_cen: bool = False,
    one_halo_damping: bool | ArrayLike = True,
    limber_offset: float | None = None,
    interp_mode: str | None = None,
    oob_policy: str = "zero",
    shot_noise: ArrayLike | None = None,
    apply_color_correction: bool = True,
    color_correct_shot_noise: bool | None = None,
    cib_units: str = "Jy/sr",
    squeeze: bool = True,
) -> AngularPowerSpectrum:
    """Assemble ``C_gI^obs(ell) = C_gI + C_muI`` (+ ``S_gI``) with single-pass CC.

    Computes raw clustering terms without color correction, adds cross shot
    noise in native ``Jy`` units, and applies ``cib_tracer.color_correction``
    and ``cib_units`` exactly once.
    """
    if not isinstance(gal_tracer, GalaxyTracer):
        raise TypeError(
            f"gal_tracer must be a GalaxyTracer, got {type(gal_tracer).__name__}."
        )
    if not isinstance(cib_tracer, CIBTracer):
        raise TypeError(
            f"cib_tracer must be a CIBTracer, got {type(cib_tracer).__name__}."
        )
    oob = _check_choice(oob_policy, "oob_policy", VALID_OOB_POLICIES)
    _check_choice(cib_units, "cib_units", VALID_CIB_UNITS)
    eff_squeeze = _check_bool(squeeze, "squeeze")
    w = _resolve_limber_weights(
        grid, ell, weights, limber_offset=limber_offset, interp_mode=interp_mode
    )
    mu_tr = _resolve_mag_tracer(grid, gal_tracer, mag_tracer, structure, matter_model)
    n_nu = cib_tracer.n_channels
    _resolve_cc_mode(gal_tracer, cib_tracer, apply_color_correction, color_correct_shot_noise)
    shot_raw = _resolve_shot_noise_3d(shot_noise, gal_tracer, cib_tracer, 1, n_nu, w.Nell, False)
    alpha = _resolve_hmalpha_once(hmalpha, one_halo_damping)
    zero_sn = jnp.zeros((1, n_nu, w.Nell), dtype=jnp.float64)

    cl_gI = angular_power_spectrum(
        grid,
        gal_tracer,
        cib_tracer,
        weights=w,
        structure=structure,
        hmalpha=alpha,
        is_auto=False,
        include_cross_cen_cen=include_cross_cen_cen,
        one_halo_damping=one_halo_damping,
        oob_policy=oob,
        shot_noise=zero_sn,
        apply_color_correction=False,
        cib_units="Jy/sr",
        squeeze=False,
        _oob_stacklevel=4,
    )
    cl_muI = angular_power_spectrum(
        grid,
        mu_tr,
        cib_tracer,
        weights=w,
        structure=structure,
        hmalpha=alpha,
        is_auto=False,
        one_halo_damping=one_halo_damping,
        oob_policy=oob,
        shot_noise=zero_sn,
        apply_color_correction=False,
        cib_units="Jy/sr",
        squeeze=False,
        _oob_stacklevel=4,
    )
    cl_1h_raw = cl_gI.cl_1h_3d + cl_muI.cl_1h_3d
    cl_2h_raw = cl_gI.cl_2h_3d + cl_muI.cl_2h_3d
    cl_clust_raw = cl_gI.cl_clust_3d + cl_muI.cl_clust_3d
    decomp = "halo_model" if mu_tr.kind == "continuous" else "mixed"
    return _finalize_cl_outputs(
        gal_tracer,
        cib_tracer,
        w,
        cl_1h_raw,
        cl_2h_raw,
        cl_clust_raw,
        shot_raw,
        is_auto=False,
        oob_policy=oob,
        apply_color_correction=apply_color_correction,
        color_correct_shot_noise=color_correct_shot_noise,
        cib_units=cib_units,
        decomposition=decomp,
        squeeze=eff_squeeze,
    )


__all__ = [
    "AngularPowerSpectrum",
    "DEFAULT_LIMBER_OFFSET",
    "LimberWeights",
    "VALID_CIB_UNITS",
    "VALID_INTERP_MODES",
    "VALID_OOB_POLICIES",
    "angular_power_spectrum",
    "limber_project",
    "observed_galaxy_auto_cl",
    "observed_galaxy_cib_cl",
    "precompute_limber_weights",
    "symmetric_matrix_from_triu",
]
