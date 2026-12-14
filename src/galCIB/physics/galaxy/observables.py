"""Pure-JAX halo-model galaxy summary observables and angular density rescaling.

Computes mass-integrated galaxy observables via vectorized composite Simpson
contractions over ``grid.w_log10Mh`` (zero Python loops, full ``jax.jit`` /
``jax.grad`` / ``jax.vmap`` support):

- :func:`comoving_volume_per_z_deg2`: ``dV / (dz ddeg^2)`` [``Mpc^3 deg^-2``]
- :func:`galaxy_dndz_per_deg2`: ``dn / (dz ddeg^2)`` [``deg^-2``, ``h``-independent]
- :func:`nbar_from_dndz_per_deg2` / :func:`dndz_per_deg2_from_nbar`: exact
  conversions between angular ``dn / (dz ddeg^2)`` and 3D comoving ``nbar_g(z)``
- :func:`galaxy_number_density`: 3D comoving ``nbar_g(z)`` [``Mpc^-3`` or ``(h/Mpc)^3``]
- :func:`effective_galaxy_bias`: ``b_eff(z)`` [dimensionless]
- :func:`satellite_fraction`: ``f_sat(z)`` [dimensionless]
- :func:`mean_halo_mass`: ``<M_h>(z)`` [``Msun`` or ``Msun/h``]
- :func:`galaxy_summary`: :class:`GalaxySummary` pytree computing all five
  observables in a single shared pass.
- :func:`normalize_occupation_to_dndz`: pure-JAX per-redshift angular density
  rescaling of any :class:`HODOccupation` to match ``dndz_per_deg2`` OR
  ``(dndz_per_deg2_normed, Ntot_deg2)``.
- :func:`rescale_hod_to_dndz`: Rocher+2023 §3.3 parameter-space amplitude
  rescaling from ``dndz_per_deg2`` OR ``(dndz_per_deg2_normed, Ntot_deg2)``.

Note on zero-density slices
---------------------------
If ``nbar_g(z) == 0`` at a redshift bin (e.g., outside a galaxy survey's
redshift support where ``dndz_per_deg2 == 0``, or ``Ac = As = 0``),
``dndz_per_deg2`` and ``nbar_g`` are ``0.0`` while ratios ``b_eff``, ``f_sat``,
and ``mean_Mh`` return ``NaN`` (mathematically undefined). All ratio functions
use a double-``jnp.where`` denominator guard so slicing off or masking
zero-density redshift bins in a downstream loss yields exact, ``NaN``-free
reverse-mode ``jax.grad`` w.r.t. shared HOD parameters.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ...cosmology.grid import CosmologyGrid
from ...halo.structure import HaloStructure
from ...numerics.quadrature import simpson_integrate
from .models import HODOccupation, HODObject

# Solid angle of 1 deg^2 in steradians: (pi / 180)^2 [sr deg^-2]
SR_PER_DEG2: float = (math.pi / 180.0) ** 2


def comoving_volume_per_z_deg2(grid: CosmologyGrid) -> Array:
    """Comoving volume element per unit redshift per square degree.

    .. math::

        \\frac{dV}{dz\\,d\\mathrm{deg}^2}(z)
        = \\left(\\frac{\\pi}{180}\\right)^2 \\chi^2(z)\\,\\frac{d\\chi}{dz}

    Multiplying ``grid.hmf_grid`` by this factor gives the strictly
    ``h``-independent angular halo mass function
    ``d^3 N_halo / (d log10 M_h dz ddeg^2)`` [``deg^-2 dex^-1``].

    Args:
        grid: :class:`CosmologyGrid` supplying ``chi`` and ``dchi_dz`` ``(Nz,)``.

    Returns:
        1D ``float64`` array of shape ``(Nz,)`` in ``Mpc^3 deg^-2``
        (``use_little_h=False``) or ``(Mpc / h)^3 deg^-2``
        (``use_little_h=True``).
    """
    return (
        jnp.asarray(SR_PER_DEG2, dtype=jnp.float64)
        * (grid.chi * grid.chi)
        * grid.dchi_dz
    )


def resolve_dndz_per_deg2(
    grid: CosmologyGrid,
    *,
    dndz_per_deg2: ArrayLike | None = None,
    dndz_per_deg2_normed: ArrayLike | None = None,
    Ntot_deg2: ArrayLike | None = None,
) -> Array | None:
    """Validate and resolve angular galaxy redshift density ``dn / (dz ddeg^2)``.

    Enforces mutual exclusivity between:
      - ``dndz_per_deg2``: unnormalized galaxy counts per unit redshift per
        square degree [``deg^-2``] (scalar ``()`` or 1D ``(Nz,)``, ``>= 0``),
      - ``dndz_per_deg2_normed`` + ``Ntot_deg2``: normalized redshift
        distribution ``p(z)`` [dimensionless] (scalar ``()`` or 1D ``(Nz,)``,
        ``>= 0``) paired with total surface density ``Ntot_deg2`` [``deg^-2``]
        (scalar ``()``, ``> 0``), converted via
        ``dndz_per_deg2 = dndz_per_deg2_normed * Ntot_deg2``.

    Both representations are strictly ``h``-independent and ``jax.jit`` /
    ``jax.grad``-compatible. Zero entries are allowed (e.g., outside a galaxy
    survey's redshift support on a wider CIB redshift grid).

    Args:
        grid: :class:`CosmologyGrid` defining ``Nz`` and ``w_z``.
        dndz_per_deg2: Optional unnormalized ``dn / (dz ddeg^2)`` [``deg^-2``].
        dndz_per_deg2_normed: Optional normalized ``p(z)`` (requires
            ``Ntot_deg2``).
        Ntot_deg2: Optional total surface density [``deg^-2``] (requires
            ``dndz_per_deg2_normed``).

    Returns:
        1D ``float64`` array of shape ``(Nz,)`` in ``deg^-2``, or ``None`` if
        none of the three arguments were provided.

    Raises:
        ValueError: If both unnormalized and normalized arguments are passed,
            if ``dndz_per_deg2_normed`` and ``Ntot_deg2`` are not paired, if
            shapes are incompatible with ``grid.Nz``, or if concrete inputs
            are non-finite or violate non-negativity / positivity.
    """
    has_unnorm = dndz_per_deg2 is not None
    has_norm = dndz_per_deg2_normed is not None
    has_ntot = Ntot_deg2 is not None

    if has_unnorm and (has_norm or has_ntot):
        raise ValueError(
            "Cannot specify 'dndz_per_deg2' together with "
            "'dndz_per_deg2_normed' or 'Ntot_deg2'. Provide either "
            "'dndz_per_deg2' OR ('dndz_per_deg2_normed' and 'Ntot_deg2')."
        )
    if has_norm and not has_ntot:
        raise ValueError(
            "'dndz_per_deg2_normed' requires 'Ntot_deg2' (total galaxy "
            "surface density in deg^-2) to convert to unnormalized "
            "dn/(dz ddeg^2)."
        )
    if has_ntot and not has_norm:
        raise ValueError(
            "'Ntot_deg2' cannot be specified without 'dndz_per_deg2_normed'."
        )
    if not has_unnorm and not has_norm:
        return None

    if has_unnorm:
        arr = jnp.asarray(dndz_per_deg2, dtype=jnp.float64)
        if arr.ndim == 0:
            arr_z = jnp.broadcast_to(arr, (grid.Nz,))
        elif arr.ndim == 1 and arr.shape == (grid.Nz,):
            arr_z = arr
        else:
            raise ValueError(
                f"dndz_per_deg2 must be scalar () or 1D ({grid.Nz},), "
                f"got shape {arr.shape}."
            )
        try:
            if not bool(jnp.all(jnp.isfinite(arr_z))):
                raise ValueError("dndz_per_deg2 must be finite.")
            if bool(jnp.any(arr_z < 0.0)):
                raise ValueError(
                    "dndz_per_deg2 must be non-negative (>= 0) at all redshifts."
                )
        except jax.errors.TracerBoolConversionError:
            pass
        arr_raw = jax.lax.stop_gradient(arr_z)
        bad = (~jnp.isfinite(arr_raw)) | (arr_raw < 0.0)
        safe_arr = jnp.where(bad, 0.0, arr_z)
        return jnp.where(bad, jnp.nan, safe_arr)

    p_arr = jnp.asarray(dndz_per_deg2_normed, dtype=jnp.float64)
    if p_arr.ndim == 0:
        p_z = jnp.broadcast_to(p_arr, (grid.Nz,))
    elif p_arr.ndim == 1 and p_arr.shape == (grid.Nz,):
        p_z = p_arr
    else:
        raise ValueError(
            f"dndz_per_deg2_normed must be scalar () or 1D ({grid.Nz},), "
            f"got shape {p_arr.shape}."
        )
    ntot_arr = jnp.asarray(Ntot_deg2, dtype=jnp.float64)
    if ntot_arr.ndim != 0:
        raise ValueError(
            f"Ntot_deg2 must be a scalar (), got shape {ntot_arr.shape}."
        )
    try:
        if not bool(jnp.all(jnp.isfinite(p_z))):
            raise ValueError("dndz_per_deg2_normed must be finite.")
        if bool(jnp.any(p_z < 0.0)):
            raise ValueError(
                "dndz_per_deg2_normed must be non-negative (>= 0) at all redshifts."
            )
        if not bool(jnp.isfinite(ntot_arr)) or bool(ntot_arr <= 0.0):
            raise ValueError(
                f"Ntot_deg2 must be finite and strictly positive (> 0), "
                f"got {Ntot_deg2}."
            )
        if grid.Nz >= 2:
            int_p = float(simpson_integrate(p_z, grid.w_z, axis=0))
            if int_p > 1.1:
                warnings.warn(
                    f"dndz_per_deg2_normed integrates to {int_p:.4g} > 1.0 "
                    "over grid.z; if you have unnormalized counts dn/(dz ddeg^2), "
                    "pass them via dndz_per_deg2 instead.",
                    UserWarning,
                    stacklevel=3,
                )
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass

    p_raw = jax.lax.stop_gradient(p_z)
    ntot_raw = jax.lax.stop_gradient(ntot_arr)
    bad_p = (~jnp.isfinite(p_raw)) | (p_raw < 0.0)
    bad_ntot = (~jnp.isfinite(ntot_raw)) | (ntot_raw <= 0.0)
    bad = bad_p | bad_ntot
    safe_p = jnp.where(bad_p, 0.0, p_z)
    safe_ntot = jnp.where(bad_ntot, 1.0, ntot_arr)
    return jnp.where(bad, jnp.nan, safe_p * safe_ntot)


def _validate_occupation_grid(
    grid: CosmologyGrid,
    occupation: HODOccupation,
) -> None:
    """Validate that all ``occupation`` arrays match ``(grid.NMh, grid.Nz)``."""
    expected = (grid.NMh, grid.Nz)
    if (
        occupation.ncen.shape != expected
        or occupation.nsat.shape != expected
        or occupation.nsat_cond.shape != expected
    ):
        raise ValueError(
            f"HODOccupation shapes (ncen={occupation.ncen.shape}, "
            f"nsat={occupation.nsat.shape}, nsat_cond={occupation.nsat_cond.shape}) "
            f"do not match CosmologyGrid (NMh, Nz)={expected}."
        )


def _safe_summary_ratio(num: Array, denom: Array) -> Array:
    """Compute ``num / denom`` returning ``NaN`` at ``denom == 0`` with safe reverse AD.

    Uses a double-``jnp.where`` guard so slicing off or masking zero-density
    redshift bins downstream never leaks ``0 / 0`` reverse-mode cotangents into
    shared HOD parameters, while still propagating ``NaN`` from invalid inputs.
    """
    denom_raw = jax.lax.stop_gradient(denom)
    is_zero = denom_raw == 0.0
    safe_num = jnp.where(is_zero, 0.0, num)
    safe_denom = jnp.where(is_zero, 1.0, denom)
    return jnp.where(is_zero, jnp.nan, safe_num / safe_denom)


def _validate_structure_grid(
    grid: CosmologyGrid,
    structure: HaloStructure,
) -> None:
    """Validate that ``structure.b_h`` matches ``(grid.NMh, grid.Nz)``."""
    expected = (grid.NMh, grid.Nz)
    if structure.b_h.shape != expected:
        raise ValueError(
            f"HaloStructure.b_h shape {structure.b_h.shape} does not match "
            f"CosmologyGrid (NMh, Nz)={expected}."
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GalaxySummary:
    """Immutable JAX pytree of redshift-dependent galaxy summary observables.

    Attributes:
        dndz_per_deg2: Angular galaxy redshift density ``dn / (dz ddeg^2)``,
            shape ``(Nz,)`` [``deg^-2``, strictly ``h``-independent].
        nbar_g: Mean 3D comoving galaxy number density ``nbar_g(z)``, shape
            ``(Nz,)`` [``Mpc^-3`` if ``use_little_h=False``, else
            ``(h / Mpc)^3``].
        b_eff: Effective linear galaxy bias ``b_eff(z)``, shape ``(Nz,)``
            [dimensionless].
        f_sat: Satellite galaxy fraction ``f_sat(z)``, shape ``(Nz,)``
            [dimensionless].
        mean_Mh: Galaxy-weighted mean host halo mass ``<M_h>(z)``, shape
            ``(Nz,)`` [``Msun`` if ``use_little_h=False``, else
            ``Msun / h``].
    """

    dndz_per_deg2: Array
    nbar_g: Array
    b_eff: Array
    f_sat: Array
    mean_Mh: Array

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
        return (
            self.dndz_per_deg2,
            self.nbar_g,
            self.b_eff,
            self.f_sat,
            self.mean_Mh,
        ), None

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: None,
        children: tuple[Array, Array, Array, Array, Array],
    ) -> "GalaxySummary":
        del aux_data
        return cls(
            dndz_per_deg2=children[0],
            nbar_g=children[1],
            b_eff=children[2],
            f_sat=children[3],
            mean_Mh=children[4],
        )


def nbar_from_dndz_per_deg2(
    grid: CosmologyGrid,
    *,
    dndz_per_deg2: ArrayLike | None = None,
    dndz_per_deg2_normed: ArrayLike | None = None,
    Ntot_deg2: ArrayLike | None = None,
) -> Array:
    """Convert angular ``dn / (dz ddeg^2)`` to 3D comoving ``nbar_g(z)``.

    .. math::

        \\bar{n}_g(z) = \\frac{1}{(\\pi/180)^2\\,\\chi^2(z)\\,(d\\chi/dz)}
        \\,\\frac{dn}{dz\\,d\\mathrm{deg}^2}(z)

    Accepts either ``dndz_per_deg2`` OR ``(dndz_per_deg2_normed, Ntot_deg2)``.

    Returns:
        1D ``float64`` array ``nbar_g(z)`` of shape ``(Nz,)`` in ``Mpc^-3``
        (``use_little_h=False``) or ``(h / Mpc)^3`` (``use_little_h=True``).
    """
    target_dndz = resolve_dndz_per_deg2(
        grid,
        dndz_per_deg2=dndz_per_deg2,
        dndz_per_deg2_normed=dndz_per_deg2_normed,
        Ntot_deg2=Ntot_deg2,
    )
    if target_dndz is None:
        raise ValueError(
            "Provide either 'dndz_per_deg2' OR ('dndz_per_deg2_normed' and 'Ntot_deg2')."
        )
    return target_dndz / comoving_volume_per_z_deg2(grid)


def dndz_per_deg2_from_nbar(
    grid: CosmologyGrid,
    nbar: ArrayLike,
) -> Array:
    """Convert 3D comoving ``nbar_g(z)`` to angular ``dn / (dz ddeg^2)``.

    .. math::

        \\frac{dn}{dz\\,d\\mathrm{deg}^2}(z)
        = \\left(\\frac{\\pi}{180}\\right)^2 \\chi^2(z)\\,\\frac{d\\chi}{dz}\\,\\bar{n}_g(z)

    Args:
        grid: :class:`CosmologyGrid`.
        nbar: 3D comoving number density [``Mpc^-3`` if ``use_little_h=False``,
            else ``(h / Mpc)^3``], scalar ``()`` or 1D ``(Nz,)``.

    Returns:
        1D ``float64`` array ``dn / (dz ddeg^2)`` of shape ``(Nz,)``
        [``deg^-2``, strictly ``h``-independent].
    """
    nbar_arr = jnp.asarray(nbar, dtype=jnp.float64)
    if nbar_arr.ndim == 0:
        nbar_z = jnp.broadcast_to(nbar_arr, (grid.Nz,))
    elif nbar_arr.ndim == 1 and nbar_arr.shape == (grid.Nz,):
        nbar_z = nbar_arr
    else:
        raise ValueError(
            f"nbar must be scalar () or 1D ({grid.Nz},), got shape {nbar_arr.shape}."
        )
    return comoving_volume_per_z_deg2(grid) * nbar_z


def galaxy_dndz_per_deg2(
    grid: CosmologyGrid,
    occupation: HODOccupation,
) -> Array:
    """Compute angular galaxy redshift density ``dn / (dz ddeg^2)``.

    .. math::

        \\frac{dn}{dz\\,d\\mathrm{deg}^2}(z)
        = \\int \\left[\\frac{dV}{dz\\,d\\mathrm{deg}^2}(z)\\,
          \\frac{d^2 N_{\\rm halo}}{d\\log_{10} M_h\\,dV}\\right]
          \\left[\\langle N_{\\rm cen}(M_h, z)\\rangle +
                 \\langle N_{\\rm sat}(M_h, z)\\rangle\\right] d\\log_{10} M_h

    Strictly ``h``-independent when mass parameters match ``grid.use_little_h``.

    Args:
        grid: :class:`CosmologyGrid`.
        occupation: :class:`HODOccupation` evaluated on ``grid``.

    Returns:
        1D ``float64`` array ``dn / (dz ddeg^2)`` of shape ``(Nz,)``
        [``deg^-2``].
    """
    return comoving_volume_per_z_deg2(grid) * galaxy_number_density(grid, occupation)


def galaxy_number_density(
    grid: CosmologyGrid,
    occupation: HODOccupation,
) -> Array:
    """Compute mean comoving galaxy number density ``nbar_g(z)``.

    .. math::

        \\bar{n}_g(z) = \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}
        \\left[\\langle N_{\\rm cen}(M_h, z)\\rangle +
               \\langle N_{\\rm sat}(M_h, z)\\rangle\\right] d\\log_{10} M_h

    Matches ``theory.md`` (§ Normalizing Terms) and Rocher+2023 Eq. (3.6).

    Args:
        grid: :class:`CosmologyGrid` providing ``hmf_grid`` ``(NMh, Nz)`` and
            ``w_log10Mh`` ``(NMh,)``.
        occupation: :class:`HODOccupation` evaluated on ``grid``.

    Returns:
        1D ``float64`` array ``nbar_g(z)`` of shape ``(Nz,)``
        [``Mpc^-3`` or ``(h / Mpc)^3``].

    Raises:
        ValueError: If ``occupation`` shape does not match ``(NMh, Nz)``.
    """
    _validate_occupation_grid(grid, occupation)
    integrand = grid.hmf_grid * occupation.ntot
    return simpson_integrate(integrand, grid.w_log10Mh, axis=0)


def effective_galaxy_bias(
    grid: CosmologyGrid,
    structure: HaloStructure,
    occupation: HODOccupation,
) -> Array:
    """Compute effective linear galaxy bias ``b_eff(z)`` (``k -> 0`` limit).

    .. math::

        b_{\\rm eff}(z) = \\frac{1}{\\bar{n}_g(z)}
        \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}\\, b_h(M_h, z)
        \\left[\\langle N_{\\rm cen}(M_h, z)\\rangle +
               \\langle N_{\\rm sat}(M_h, z)\\rangle\\right] d\\log_{10} M_h

    Equals ``sqrt(P_gg^{2h}(k -> 0, z) / P_lin(k -> 0, z))`` and is strictly
    ``h``-invariant when mass parameters follow ``grid.use_little_h``.

    Args:
        grid: :class:`CosmologyGrid`.
        structure: :class:`HaloStructure` providing ``b_h`` ``(NMh, Nz)``.
        occupation: :class:`HODOccupation` evaluated on ``grid``.

    Returns:
        1D ``float64`` array ``b_eff(z)`` of shape ``(Nz,)`` [dimensionless].

    Raises:
        ValueError: If ``occupation`` or ``structure.b_h`` shape does not match
            ``(NMh, Nz)``.
    """
    _validate_occupation_grid(grid, occupation)
    _validate_structure_grid(grid, structure)
    weighted = grid.hmf_grid * occupation.ntot
    nbar = simpson_integrate(weighted, grid.w_log10Mh, axis=0)
    bias_num = simpson_integrate(weighted * structure.b_h, grid.w_log10Mh, axis=0)
    return _safe_summary_ratio(bias_num, nbar)


def satellite_fraction(
    grid: CosmologyGrid,
    occupation: HODOccupation,
) -> Array:
    """Compute satellite galaxy fraction ``f_sat(z)`` (Rocher+2023 Eq. 3.7).

    .. math::

        f_{\\rm sat}(z) = \\frac{1}{\\bar{n}_g(z)}
        \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}\\,
        \\langle N_{\\rm sat}(M_h, z)\\rangle\\, d\\log_{10} M_h

    Args:
        grid: :class:`CosmologyGrid`.
        occupation: :class:`HODOccupation` evaluated on ``grid``.

    Returns:
        1D ``float64`` array ``f_sat(z)`` of shape ``(Nz,)`` [dimensionless].

    Raises:
        ValueError: If ``occupation`` shape does not match ``(NMh, Nz)``.
    """
    _validate_occupation_grid(grid, occupation)
    nbar = simpson_integrate(grid.hmf_grid * occupation.ntot, grid.w_log10Mh, axis=0)
    nsat_bar = simpson_integrate(
        grid.hmf_grid * occupation.nsat, grid.w_log10Mh, axis=0
    )
    return _safe_summary_ratio(nsat_bar, nbar)


def mean_halo_mass(
    grid: CosmologyGrid,
    occupation: HODOccupation,
) -> Array:
    """Compute galaxy-weighted mean host halo mass ``<M_h>(z)`` (Rocher+2023 Eq. 3.8).

    .. math::

        \\langle M_h \\rangle(z) = \\frac{1}{\\bar{n}_g(z)}
        \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}\\, M_h
        \\left[\\langle N_{\\rm cen}(M_h, z)\\rangle +
               \\langle N_{\\rm sat}(M_h, z)\\rangle\\right] d\\log_{10} M_h

    Args:
        grid: :class:`CosmologyGrid`.
        occupation: :class:`HODOccupation` evaluated on ``grid``.

    Returns:
        1D ``float64`` array ``<M_h>(z)`` of shape ``(Nz,)``
        [``Msun`` or ``Msun / h``].

    Raises:
        ValueError: If ``occupation`` shape does not match ``(NMh, Nz)``.
    """
    _validate_occupation_grid(grid, occupation)
    weighted = grid.hmf_grid * occupation.ntot
    nbar = simpson_integrate(weighted, grid.w_log10Mh, axis=0)
    mass_num = simpson_integrate(
        weighted * grid.Mh[:, None], grid.w_log10Mh, axis=0
    )
    return _safe_summary_ratio(mass_num, nbar)


def galaxy_summary(
    grid: CosmologyGrid,
    structure: HaloStructure,
    occupation: HODOccupation,
) -> GalaxySummary:
    """Compute ``(dndz_per_deg2, nbar_g, b_eff, f_sat, mean_Mh)`` in one shared pass.

    Args:
        grid: :class:`CosmologyGrid`.
        structure: :class:`HaloStructure` providing ``b_h`` ``(NMh, Nz)``.
        occupation: :class:`HODOccupation` evaluated on ``grid``.

    Returns:
        :class:`GalaxySummary` pytree with ``dndz_per_deg2``, ``nbar_g``,
        ``b_eff``, ``f_sat``, and ``mean_Mh``, each of shape ``(Nz,)`` in
        ``float64``.

    Raises:
        ValueError: If ``occupation`` or ``structure.b_h`` shape does not match
            ``(NMh, Nz)``.
    """
    _validate_occupation_grid(grid, occupation)
    _validate_structure_grid(grid, structure)
    weighted = grid.hmf_grid * occupation.ntot
    nbar = simpson_integrate(weighted, grid.w_log10Mh, axis=0)
    dndz = comoving_volume_per_z_deg2(grid) * nbar
    bias_num = simpson_integrate(weighted * structure.b_h, grid.w_log10Mh, axis=0)
    nsat_bar = simpson_integrate(
        grid.hmf_grid * occupation.nsat, grid.w_log10Mh, axis=0
    )
    mass_num = simpson_integrate(
        weighted * grid.Mh[:, None], grid.w_log10Mh, axis=0
    )
    return GalaxySummary(
        dndz_per_deg2=dndz,
        nbar_g=nbar,
        b_eff=_safe_summary_ratio(bias_num, nbar),
        f_sat=_safe_summary_ratio(nsat_bar, nbar),
        mean_Mh=_safe_summary_ratio(mass_num, nbar),
    )


def normalize_occupation_to_dndz(
    grid: CosmologyGrid,
    occupation: HODOccupation,
    *,
    dndz_per_deg2: ArrayLike | None = None,
    dndz_per_deg2_normed: ArrayLike | None = None,
    Ntot_deg2: ArrayLike | None = None,
) -> HODOccupation:
    """Rescale an :class:`HODOccupation` per redshift to match angular ``dn / (dz ddeg^2)``.

    Connects a pure theoretical :class:`HODOccupation` to a survey's angular
    redshift density via ``grid.hmf_grid`` and ``dV / (dz ddeg^2)``:

    .. math::

        \\frac{dn}{dz\\,d\\mathrm{deg}^2}(z)
        = \\int \\left[\\frac{dV}{dz\\,d\\mathrm{deg}^2}(z)\\,
          \\frac{d^2 N_{\\rm halo}}{d\\log_{10} M_h\\,dV}\\right]
          \\left(\\langle N_{\\rm cen}\\rangle + \\langle N_{\\rm sat}\\rangle\\right)
          d\\log_{10} M_h

    At each redshift ``z``, computes ``factor(z) = target_dndz(z) / dndz_init(z)``
    (with ``factor(z) = 0`` wherever ``target_dndz(z) == 0``):

    - Under ``occupation.strict_conformity=True``: rescales ``ncen`` (and hence
      ``nsat = ncen * nsat_cond``) while leaving conditional ``nsat_cond``
      unchanged, preserving ``f_sat``, ``b_eff``, and ``<M_h>``.
    - Under ``occupation.strict_conformity=False``: rescales both ``ncen`` and
      ``nsat`` (``= nsat_cond``) by the same factor, preserving ``f_sat``,
      ``b_eff``, ``<M_h>``, and all 1h/2h clustering.

    Accepts either ``dndz_per_deg2`` [``deg^-2``] OR
    ``(dndz_per_deg2_normed, Ntot_deg2)`` (mutually exclusive, strictly
    ``h``-independent). Pure JAX and ``jax.jit`` / ``jax.grad`` / ``jax.vmap``
    compatible.

    Args:
        grid: :class:`CosmologyGrid`.
        occupation: Raw (unnormalized) :class:`HODOccupation` evaluated on ``grid``.
        dndz_per_deg2: Optional unnormalized ``dn / (dz ddeg^2)`` [``deg^-2``]
            (scalar ``()`` or 1D ``(Nz,)``, ``>= 0``).
        dndz_per_deg2_normed: Optional normalized ``p(z)`` (requires
            ``Ntot_deg2``).
        Ntot_deg2: Optional total surface density [``deg^-2``] (scalar ``> 0``)
            scaling ``dndz_per_deg2_normed``.

    Returns:
        New :class:`HODOccupation` with dimensionless ``ncen``, ``nsat``, and
        ``nsat_cond`` [galaxies / halo] whose angular density matches
        ``target_dndz`` identically at every redshift.

    Raises:
        ValueError: If ``occupation`` shape mismatches ``grid``, if density
            arguments are missing / conflicting / invalid, or if concrete
            unnormalized ``dndz_init <= 0`` wherever ``target_dndz > 0``.
    """
    _validate_occupation_grid(grid, occupation)
    target_dndz = resolve_dndz_per_deg2(
        grid,
        dndz_per_deg2=dndz_per_deg2,
        dndz_per_deg2_normed=dndz_per_deg2_normed,
        Ntot_deg2=Ntot_deg2,
    )
    if target_dndz is None:
        raise ValueError(
            "Provide either 'dndz_per_deg2' OR "
            "('dndz_per_deg2_normed' and 'Ntot_deg2')."
        )

    dndz_init = galaxy_dndz_per_deg2(grid, occupation)
    target_raw = jax.lax.stop_gradient(target_dndz)
    init_raw = jax.lax.stop_gradient(dndz_init)
    is_zero_target = target_raw == 0.0
    is_bad_target = (~jnp.isfinite(target_raw)) | (target_raw < 0.0)
    is_bad_init = (
        (~jnp.isfinite(init_raw))
        | (init_raw < 0.0)
        | ((~is_zero_target) & (init_raw == 0.0))
    )
    try:
        if bool(jnp.any(is_bad_init)):
            raise ValueError(
                f"Unnormalized angular galaxy density dn/(dz ddeg^2) for "
                f"'{occupation.model_name}' must be finite and >= 0 (and > 0 "
                "wherever target dndz_per_deg2 > 0; check Ac, As, mass grid "
                "coverage, and ensure grid.z > 0 so chi(z) > 0)."
            )
    except jax.errors.TracerBoolConversionError:
        pass

    is_bad = is_bad_target | is_bad_init
    zero_and_zero_init = is_zero_target & (init_raw == 0.0)
    safe_denom = jnp.where(is_bad | zero_and_zero_init, 1.0, dndz_init)
    safe_num = jnp.where(is_bad | zero_and_zero_init, 0.0, target_dndz)
    factor = jnp.where(is_bad, jnp.nan, safe_num / safe_denom)
    factor_2d = factor[None, :]

    ncen = occupation.ncen * factor_2d
    if occupation.strict_conformity:
        nsat_cond = occupation.nsat_cond
        nsat = ncen * nsat_cond
    else:
        nsat_cond = occupation.nsat_cond * factor_2d
        nsat = nsat_cond

    try:
        max_ncen = float(jnp.max(ncen))
        if math.isfinite(max_ncen) and max_ncen > 1.0 + 1e-12:
            warnings.warn(
                f"Angular density normalization for '{occupation.model_name}' "
                f"produced max(<N_cen>) = {max_ncen:.4g} > 1.0 (unphysical "
                "Bernoulli central occupation). Check dndz_per_deg2 against "
                "the HMF support on grid.z.",
                UserWarning,
                stacklevel=2,
            )
    except (
        jax.errors.TracerBoolConversionError,
        jax.errors.ConcretizationTypeError,
    ):
        pass

    return HODOccupation(
        ncen=ncen,
        nsat=nsat,
        nsat_cond=nsat_cond,
        strict_conformity=occupation.strict_conformity,
        model_name=occupation.model_name,
    )


def rescale_hod_to_dndz(
    grid: CosmologyGrid,
    hod: HODObject,
    params: Mapping[str, Any] | None = None,
    *,
    dndz_per_deg2: ArrayLike | None = None,
    dndz_per_deg2_normed: ArrayLike | None = None,
    Ntot_deg2: ArrayLike | None = None,
    z_index: int = 0,
    strict_conformity: bool | None = None,
    allow_negative_alpha: bool = False,
) -> tuple[dict[str, Any], Array]:
    """Apply Rocher+2023 §3.3 amplitude rescaling to match angular ``dn / (dz ddeg^2)``.

    Evaluates the unnormalized angular galaxy density ``dndz_init`` at
    ``z_index`` and computes ``factor = target_dndz[z_index] / dndz_init``:

    - Under ``strict_conformity=False`` (independent centrals & satellites),
      rescales **both** ``Ac -> factor * Ac`` and ``As -> factor * As``,
      preserving ``f_sat``, ``b_eff``, ``<M_h>``, and all 1h/2h clustering.
    - Under ``strict_conformity=True`` (``<N_sat> = <N_cen> * mu_sat``),
      rescales **only** ``Ac -> factor * Ac`` (keeping conditional ``As`` fixed)
      so both ``<N_cen>`` and ``<N_sat>`` scale linearly with ``factor``,
      preserving ``f_sat``, ``b_eff``, and ``<M_h>``.

    Note:
        Parameter-space rescaling assumes ``<N_cen>`` scales linearly in
        ``Ac`` (and unconditioned ``<N_sat>`` scales linearly in ``As`` when
        ``strict_conformity=False``). For custom HODs whose dependence on
        ``Ac``/``As`` is non-linear, rescale the evaluated occupation directly
        with :func:`normalize_occupation_to_dndz`.

    Accepts either ``dndz_per_deg2`` [``deg^-2``] OR
    ``(dndz_per_deg2_normed, Ntot_deg2)``. Pure JAX and ``jax.jit`` /
    ``jax.grad``-compatible (mark ``hod``, ``z_index``, ``strict_conformity``,
    and ``allow_negative_alpha`` as static arguments). Does not mutate
    ``params``.

    Args:
        grid: :class:`CosmologyGrid`.
        hod: :class:`HODObject` whose ``spec`` contains ``"Ac"`` (and ``"As"``
            when ``strict_conformity=False``).
        params: Optional named parameter dict (uses ``hod.spec.defaults()`` if
            ``None``).
        dndz_per_deg2: Optional unnormalized ``dn / (dz ddeg^2)`` [``deg^-2``]
            (mutually exclusive with ``dndz_per_deg2_normed`` / ``Ntot_deg2``).
        dndz_per_deg2_normed: Optional normalized ``p(z)`` (requires
            ``Ntot_deg2``).
        Ntot_deg2: Optional total surface density [``deg^-2``] scaling
            ``dndz_per_deg2_normed``.
        z_index: Redshift index in ``grid.z`` at which to match target density
            (default ``0``).
        strict_conformity: Optional boolean conformity override (defaults to
            ``hod.strict_conformity``).
        allow_negative_alpha: Optional boolean opt-in allowing
            ``-1.0 < alpha_sat < 0`` (default ``False``).

    Returns:
        Tuple ``(rescaled_params, factor)`` where ``rescaled_params`` is a fresh
        dict with updated amplitude(s) and ``factor`` is the scalar ``float64``
        rescaling factor ``target_dndz[z_index] / dndz_init[z_index]``.

    Raises:
        KeyError: If ``"Ac"`` (or ``"As"`` under ``strict_conformity=False``)
            is not in the resolved parameter dictionary.
        IndexError: If ``z_index`` is out of bounds for ``grid.Nz``.
        ValueError: If density target is missing, conflicting, negative, or
            non-finite, or if concrete ``dndz_init <= 0`` when target ``> 0``.
    """
    if not (-grid.Nz <= z_index < grid.Nz):
        raise IndexError(
            f"z_index={z_index} out of bounds for grid.Nz={grid.Nz}."
        )
    target_dndz = resolve_dndz_per_deg2(
        grid,
        dndz_per_deg2=dndz_per_deg2,
        dndz_per_deg2_normed=dndz_per_deg2_normed,
        Ntot_deg2=Ntot_deg2,
    )
    if target_dndz is None:
        raise ValueError(
            "Provide either 'dndz_per_deg2' OR ('dndz_per_deg2_normed' and 'Ntot_deg2')."
        )
    target_val = target_dndz[z_index]

    occ = hod.evaluate(
        grid,
        params,
        strict_conformity=strict_conformity,
        allow_negative_alpha=allow_negative_alpha,
    )
    dndz_init = galaxy_dndz_per_deg2(grid, occ)[z_index]
    target_raw = jax.lax.stop_gradient(target_val)
    init_raw = jax.lax.stop_gradient(dndz_init)
    is_zero_target = target_raw == 0.0
    is_bad_target = (~jnp.isfinite(target_raw)) | (target_raw < 0.0)
    is_bad_init = (
        (~jnp.isfinite(init_raw))
        | (init_raw < 0.0)
        | ((~is_zero_target) & (init_raw == 0.0))
    )
    try:
        if bool(is_bad_init):
            raise ValueError(
                f"Unnormalized angular galaxy density at z_index={z_index} "
                f"must be finite and >= 0 (and > 0 when target > 0; check Ac, "
                f"As, mass coverage, and z > 0), got {float(dndz_init)}."
            )
    except jax.errors.TracerBoolConversionError:
        pass

    is_bad = is_bad_target | is_bad_init
    zero_and_zero_init = is_zero_target & (init_raw == 0.0)
    safe_denom = jnp.where(is_bad | zero_and_zero_init, 1.0, dndz_init)
    safe_num = jnp.where(is_bad | zero_and_zero_init, 0.0, target_val)
    factor = jnp.where(is_bad, jnp.nan, safe_num / safe_denom)

    out: dict[str, Any] = dict(hod.spec.defaults() if params is None else params)
    for k in hod.spec.required_params:
        if k not in out:
            out[k] = hod.spec.param_map[k].default

    if "Ac" not in out:
        raise KeyError(
            f"HOD model '{hod.name}' has no 'Ac' parameter for density rescaling."
        )
    out["Ac"] = jnp.asarray(out["Ac"], dtype=jnp.float64) * factor
    if not occ.strict_conformity:
        if "As" not in out:
            raise KeyError(
                f"HOD model '{hod.name}' has no 'As' parameter for "
                "no-conformity density rescaling."
            )
        out["As"] = jnp.asarray(out["As"], dtype=jnp.float64) * factor
    return out, factor


__all__ = [
    "SR_PER_DEG2",
    "GalaxySummary",
    "comoving_volume_per_z_deg2",
    "resolve_dndz_per_deg2",
    "nbar_from_dndz_per_deg2",
    "dndz_per_deg2_from_nbar",
    "galaxy_dndz_per_deg2",
    "galaxy_number_density",
    "effective_galaxy_bias",
    "satellite_fraction",
    "mean_halo_mass",
    "galaxy_summary",
    "normalize_occupation_to_dndz",
    "rescale_hod_to_dndz",
]
