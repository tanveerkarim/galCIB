"""Pure-JAX galaxy survey specifications and window containers.

Split from :mod:`~galCIB.tracers.windows` (Milestone 4 Unit 1 follow-up ``m4``)
while preserving one-way ``tracers -> physics`` imports and full
backward-compatible re-exports from :mod:`galCIB.tracers.windows`.
"""

from dataclasses import dataclass
import math
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..cosmology.grid import CosmologyGrid
from ..numerics.config import enable_x64
from ..numerics.quadrature import simpson_integrate
from ..physics.galaxy.observables import resolve_dndz_per_deg2
from .windows import (
    _check_bool_flag,
    _check_concrete,
    _resolve_mag_alpha,
    _validate_nonneg_z,
    galaxy_window,
    magnification_window,
    normalize_pz,
)

enable_x64()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GalaxyWindows:
    """Immutable JAX pytree holding galaxy clustering and magnification kernels.

    Attributes:
        Wg: Intrinsic galaxy kernel ``W_g(z)``, shape ``(Nz,)``
            [``cMpc^-1`` or ``(cMpc/h)^-1``].
        Wmu: Optional magnification bias kernel ``W_mu(z)``, shape ``(Nz,)``
            [``cMpc^-1`` or ``(cMpc/h)^-1``], or ``None`` when magnification is off.
        use_little_h: Active unit convention (static aux metadata).
    """

    Wg: Array
    Wmu: Array | None = None
    use_little_h: bool = False

    @property
    def has_magnification(self) -> bool:
        return self.Wmu is not None

    def tree_flatten(self) -> tuple[tuple[Array, Array | None], tuple[bool]]:
        return (self.Wg, self.Wmu), (self.use_little_h,)

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[bool],
        children: tuple[Array, Array | None],
    ) -> "GalaxyWindows":
        obj = object.__new__(cls)
        object.__setattr__(obj, "Wg", children[0])
        object.__setattr__(obj, "Wmu", children[1])
        object.__setattr__(obj, "use_little_h", aux[0])
        return obj


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GalaxySurvey:
    """Immutable pure-JAX galaxy survey specification (zero masks/NaMaster/paths).

    Attributes:
        pz: Normalized redshift distribution ``p(z)``, shape ``(Nz,)`` [dimensionless].
        mag_alpha: Optional flux-count magnification slope ``alpha(z)``, shape ``(Nz,)``,
            or ``None`` when magnification bias is disabled.
        dndz_per_deg2: Optional angular galaxy density ``dn / (dz ddeg^2)``,
            shape ``(Nz,)`` [``deg^-2``, ``h``-independent], consumed by
            :func:`~galCIB.physics.galaxy.observables.normalize_occupation_to_dndz`.
        Ntot_deg2: Optional total galaxy surface density, scalar ``()`` [``deg^-2``].
        name: Survey label (static aux metadata).
    """

    pz: Array
    mag_alpha: Array | None = None
    dndz_per_deg2: Array | None = None
    Ntot_deg2: Array | None = None
    name: str = "galaxy"

    @property
    def has_magnification(self) -> bool:
        return self.mag_alpha is not None

    @property
    def has_dndz(self) -> bool:
        return self.dndz_per_deg2 is not None

    @property
    def Nz(self) -> int:
        return int(self.pz.shape[-1])

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, Array | None, Array | None, Array | None], tuple[str]]:
        return (self.pz, self.mag_alpha, self.dndz_per_deg2, self.Ntot_deg2), (self.name,)

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[str],
        children: tuple[Array, Array | None, Array | None, Array | None],
    ) -> "GalaxySurvey":
        obj = object.__new__(cls)
        object.__setattr__(obj, "pz", children[0])
        object.__setattr__(obj, "mag_alpha", children[1])
        object.__setattr__(obj, "dndz_per_deg2", children[2])
        object.__setattr__(obj, "Ntot_deg2", children[3])
        object.__setattr__(obj, "name", aux[0])
        return obj

    @classmethod
    def from_grid(
        cls,
        grid: CosmologyGrid,
        *,
        dndz_per_deg2: ArrayLike | None = None,
        dndz_per_deg2_normed: ArrayLike | None = None,
        Ntot_deg2: ArrayLike | None = None,
        pz: ArrayLike | None = None,
        mag_alpha: ArrayLike | None = None,
        mag_s: ArrayLike | None = None,
        normalize: bool = True,
        name: str = "galaxy",
    ) -> "GalaxySurvey":
        """Construct a :class:`GalaxySurvey` aligned with ``grid.z``.

        Accepts exactly one of three mutually exclusive density modes:
          1. ``dndz_per_deg2`` [``deg^-2``]: derives ``Ntot_deg2`` via composite
             Simpson quadrature and normalized ``pz`` (``normalize`` is ignored
             because ``pz`` is always normalized from ``dndz_per_deg2``).
          2. ``dndz_per_deg2_normed`` + ``Ntot_deg2``: **preserves**
             ``dndz_per_deg2 = dndz_per_deg2_normed * Ntot_deg2`` without
             silently renormalizing (and sets ``Ntot_deg2`` to its Simpson
             integral over ``grid.z``). Emits a ``UserWarning`` whenever
             ``|int dndz_per_deg2_normed dz - 1.0| > 0.01`` (1% level) so
             partial-redshift slices or unnormalized curves are never silently
             distorted. For ``pz``, normalizes when ``normalize=True`` (default)
             or keeps ``dndz_per_deg2_normed`` verbatim when ``normalize=False``.
          3. ``pz`` (shape only): sets ``dndz_per_deg2=None, Ntot_deg2=None``.
        """
        norm_flag = _check_bool_flag(normalize, "normalize")
        has_counts = (
            dndz_per_deg2 is not None
            or dndz_per_deg2_normed is not None
            or Ntot_deg2 is not None
        )
        if pz is not None and has_counts:
            raise ValueError(
                "Cannot specify 'pz' together with 'dndz_per_deg2', "
                "'dndz_per_deg2_normed', or 'Ntot_deg2'."
            )
        if pz is None and not has_counts:
            raise ValueError(
                "Provide one of: 'dndz_per_deg2', "
                "('dndz_per_deg2_normed' and 'Ntot_deg2'), or 'pz'."
            )

        alpha_z = _resolve_mag_alpha(grid, mag_alpha=mag_alpha, mag_s=mag_s, allow_none=True)

        if dndz_per_deg2 is not None:
            dndz_out = resolve_dndz_per_deg2(
                grid,
                dndz_per_deg2=dndz_per_deg2,
                dndz_per_deg2_normed=dndz_per_deg2_normed,
                Ntot_deg2=Ntot_deg2,
            )
            assert dndz_out is not None
            ntot_out = simpson_integrate(dndz_out, grid.w_z, axis=0)
            pz_out = normalize_pz(grid, dndz_out)
        elif dndz_per_deg2_normed is not None or Ntot_deg2 is not None:
            # Suppress resolve_dndz_per_deg2's coarser >1.1 warning so concrete
            # callers receive one symmetric warning at the stricter 1% threshold.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"dndz_per_deg2_normed integrates to .*",
                    category=UserWarning,
                )
                dndz_resolved = resolve_dndz_per_deg2(
                    grid,
                    dndz_per_deg2_normed=dndz_per_deg2_normed,
                    Ntot_deg2=Ntot_deg2,
                )
            assert dndz_resolved is not None
            ntot_in = jnp.asarray(Ntot_deg2, dtype=jnp.float64)
            p_arr = jnp.asarray(dndz_per_deg2_normed, dtype=jnp.float64)
            if p_arr.ndim == 0:
                p_arr = jnp.broadcast_to(p_arr, (grid.Nz,))

            p_raw = jax.lax.stop_gradient(p_arr)
            ntot_raw = jax.lax.stop_gradient(ntot_in)
            bad_p = (~jnp.isfinite(p_raw)) | (p_raw < 0.0)
            bad_ntot = (~jnp.isfinite(ntot_raw)) | (ntot_raw <= 0.0)
            bad_wz = ~jnp.isfinite(jax.lax.stop_gradient(grid.w_z))
            safe_wz = jnp.where(bad_wz, 0.0, grid.w_z)
            bad_any = jnp.any(bad_p) | bad_ntot | jnp.any(bad_wz)

            try:
                int_p = float(simpson_integrate(p_arr, grid.w_z, axis=0))
                if math.isfinite(int_p) and abs(int_p - 1.0) > 0.01:
                    warnings.warn(
                        f"dndz_per_deg2_normed integrates to {int_p:.4g} on grid.z "
                        f"(deviates from 1.0 by {abs(int_p - 1.0) * 100:.2f}% > 1%). "
                        "Are you sure this is a normalized p(z) on grid.z (and not a "
                        "partial redshift slice or unnormalized dn/(dz ddeg^2))? "
                        "Preserving dndz_per_deg2 = dndz_per_deg2_normed * Ntot_deg2 "
                        "without rescaling.",
                        UserWarning,
                        stacklevel=2,
                    )
            except (
                jax.errors.TracerBoolConversionError,
                jax.errors.ConcretizationTypeError,
            ):
                pass

            # Preserve dndz_per_deg2 = dndz_per_deg2_normed * Ntot_deg2 verbatim
            # (no silent renormalization); guard overflow & invalid traced entries.
            bad_dndz = (~jnp.isfinite(jax.lax.stop_gradient(dndz_resolved))) | bad_p | bad_ntot
            dndz_out = jnp.where(bad_dndz, jnp.nan, jnp.where(bad_dndz, 0.0, dndz_resolved))
            safe_dndz = jnp.where(bad_dndz | bad_any, 0.0, dndz_resolved)
            ntot_raw_int = simpson_integrate(safe_dndz, safe_wz, axis=0)
            bad_ntot_out = (
                bad_any
                | jnp.any(bad_dndz)
                | (~jnp.isfinite(jax.lax.stop_gradient(ntot_raw_int)))
                | (jax.lax.stop_gradient(ntot_raw_int) <= 0.0)
            )
            ntot_out = jnp.where(
                bad_ntot_out, jnp.nan, jnp.where(bad_ntot_out, 0.0, ntot_raw_int)
            )
            if norm_flag:
                pz_norm = normalize_pz(grid, p_arr)
                pz_out = jnp.where(bad_ntot, jnp.nan, jnp.where(bad_ntot, 0.0, pz_norm))
            else:
                bad_entry = bad_p | bad_ntot
                pz_out = jnp.where(bad_entry, jnp.nan, jnp.where(bad_entry, 0.0, p_arr))
        else:
            assert pz is not None
            if norm_flag:
                pz_out = normalize_pz(grid, pz)
            else:
                pz_raw_a, bad_pz = _validate_nonneg_z(grid, pz, "pz")
                pz_out = jnp.where(bad_pz, jnp.nan, jnp.where(bad_pz, 0.0, pz_raw_a))
            dndz_out = None
            ntot_out = None

        return cls(
            pz=pz_out,
            mag_alpha=alpha_z,
            dndz_per_deg2=dndz_out,
            Ntot_deg2=ntot_out,
            name=str(name),
        )

    @classmethod
    def from_table(
        cls,
        z_in: ArrayLike,
        nz_in: ArrayLike,
        grid: CosmologyGrid,
        *,
        kind: str = "dndz_per_deg2",
        Ntot_deg2: ArrayLike | None = None,
        mag_alpha: ArrayLike | None = None,
        mag_s: ArrayLike | None = None,
        normalize: bool = True,
        name: str = "galaxy",
    ) -> "GalaxySurvey":
        """Interpolate an external 1D ``(z_in, nz_in)`` table onto ``grid.z`` (zero-padded).

        Uses linear interpolation (``jnp.interp``) with ``0.0`` outside
        ``[z_in[0], z_in[-1]]``. Note that linear interpolation onto a coarse
        or clipped ``grid.z`` may shift ``int nz dz`` slightly relative to the
        raw table; check the 1% ``UserWarning`` emitted by :meth:`from_grid`
        for ``kind="dndz_per_deg2_normed"``.

        Args:
            z_in: 1D strictly increasing finite redshift grid, length ``>= 2``.
            nz_in: 1D non-negative finite density/distribution matching
                ``z_in.shape`` (units: ``deg^-2`` for ``"dndz_per_deg2"``,
                dimensionless PDF for ``"dndz_per_deg2_normed"`` / ``"pz"``).
            grid: Target :class:`CosmologyGrid`.
            kind: One of ``"dndz_per_deg2"`` (default),
                ``"dndz_per_deg2_normed"`` (requires ``Ntot_deg2``), or ``"pz"``.
            Ntot_deg2: Total surface density [``deg^-2``] (only valid with
                ``kind="dndz_per_deg2_normed"``).
            mag_alpha: Optional flux-count magnification slope (mutually
                exclusive with ``mag_s``).
            mag_s: Optional magnitude-count magnification slope (mutually
                exclusive with ``mag_alpha``).
            normalize: Passed to :meth:`from_grid`.
            name: Survey label string.

        Returns:
            :class:`GalaxySurvey` aligned with ``grid.z``.

        Raises:
            ValueError: If ``kind`` is invalid, shapes mismatch, ``len(z_in) < 2``,
                concrete ``z_in`` is non-finite/non-increasing, concrete ``nz_in``
                is negative/non-finite, or delegated :meth:`from_grid` checks fail.
        """
        if kind not in ("dndz_per_deg2", "dndz_per_deg2_normed", "pz"):
            raise ValueError(
                f"kind must be one of ('dndz_per_deg2', 'dndz_per_deg2_normed', 'pz'), got {kind!r}."
            )
        z_a = jnp.asarray(z_in, dtype=jnp.float64)
        nz_a = jnp.asarray(nz_in, dtype=jnp.float64)
        if z_a.ndim != 1 or z_a.shape[0] < 2:
            raise ValueError(f"z_in must be 1D with length >= 2, got shape {z_a.shape}.")
        if nz_a.shape != z_a.shape:
            raise ValueError(f"nz_in shape {nz_a.shape} must match z_in shape {z_a.shape}.")
        bad_z_in = ~jnp.isfinite(jax.lax.stop_gradient(z_a))
        bad_dz_in = jnp.diff(jax.lax.stop_gradient(z_a)) <= 0.0
        bad_nz_in = (~jnp.isfinite(jax.lax.stop_gradient(nz_a))) | (
            jax.lax.stop_gradient(nz_a) < 0.0
        )
        _check_concrete(bad_z_in, "z_in must be finite.")
        _check_concrete(bad_dz_in, "z_in must be strictly increasing.")
        _check_concrete(bad_nz_in, "nz_in must be finite and non-negative (>= 0).")
        bad_table = jnp.any(bad_z_in) | jnp.any(bad_dz_in) | jnp.any(bad_nz_in)
        safe_z_in = jnp.where(
            bad_table, jnp.arange(z_a.shape[0], dtype=jnp.float64), z_a
        )
        safe_nz_in = jnp.where(bad_table, 0.0, nz_a)
        nz_interp = jnp.interp(grid.z, safe_z_in, safe_nz_in, left=0.0, right=0.0)
        nz_interp = jnp.where(
            bad_table, jnp.nan, jnp.where(bad_table, 0.0, nz_interp)
        )
        kwargs: dict[str, Any] = {kind: nz_interp}
        if Ntot_deg2 is not None:
            kwargs["Ntot_deg2"] = Ntot_deg2
        return cls.from_grid(
            grid,
            mag_alpha=mag_alpha,
            mag_s=mag_s,
            normalize=normalize,
            name=name,
            **kwargs,
        )

    def windows(
        self,
        grid: CosmologyGrid,
        *,
        mag_alpha: ArrayLike | None = None,
        mag_s: ArrayLike | None = None,
        normalize: bool = False,
    ) -> GalaxyWindows:
        """Compute :class:`GalaxyWindows` on ``grid``, with optional slope overrides."""
        return galaxy_windows(
            grid, self, mag_alpha=mag_alpha, mag_s=mag_s, normalize=normalize
        )


def galaxy_windows(
    grid: CosmologyGrid,
    survey: GalaxySurvey,
    *,
    mag_alpha: ArrayLike | None = None,
    mag_s: ArrayLike | None = None,
    normalize: bool = False,
) -> GalaxyWindows:
    """Compute :class:`GalaxyWindows` ``(Wg, Wmu)`` for ``survey`` on ``grid``.

    Passing ``mag_alpha`` or ``mag_s`` overrides ``survey.mag_alpha`` at runtime
    (supporting HMC/Fisher differentiation w.r.t. magnification slope without
    rebuilding :class:`GalaxySurvey`).
    """
    if not isinstance(survey, GalaxySurvey):
        raise TypeError(f"survey must be a GalaxySurvey, got {type(survey).__name__}.")
    wg = galaxy_window(grid, survey.pz, normalize=normalize)
    if mag_alpha is not None or mag_s is not None:
        wmu: Array | None = magnification_window(
            grid, survey.pz, mag_alpha=mag_alpha, mag_s=mag_s, normalize=normalize
        )
    elif survey.mag_alpha is not None:
        wmu = magnification_window(
            grid, survey.pz, mag_alpha=survey.mag_alpha, normalize=normalize
        )
    else:
        wmu = None
    return GalaxyWindows(Wg=wg, Wmu=wmu, use_little_h=grid.use_little_h)
