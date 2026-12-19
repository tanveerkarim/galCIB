"""Pure-JAX halo-model CIB summary observables.

Computes mass- and redshift-integrated Cosmic Infrared Background observables
via vectorized composite Simpson contractions over ``grid.w_log10Mh`` and
``grid.w_z`` (zero Python loops, full ``jax.jit`` / ``jax.grad`` / ``jax.vmap``
support):

- :func:`sfrd`: Cosmic star-formation rate density ``SFRD(z)``
  [``Msun yr^-1 cMpc^-3`` or ``Msun yr^-1 (h^-1 cMpc)^-3``].
- :func:`mean_emissivity`: Mean comoving CIB emissivity ``jbar_nu(z)``
  [``Jy sr^-1 cMpc^-1`` or ``Jy sr^-1 (h^-1 cMpc)^-1``].
- :func:`mean_cib_intensity`: Mean CIB specific intensity (monopole over the
  grid's redshift range) ``I_nu`` [``Jy sr^-1`` or ``MJy sr^-1``, strictly
  ``h``-invariant].
- :func:`effective_cib_bias`: Effective linear CIB bias ``b_eff^CIB(nu, z)``
  [dimensionless, ``k -> 0`` limit, strictly ``h``-invariant].
- :func:`cib_satellite_fraction`: Subhalo emissivity fraction
  ``f_sat^CIB(nu, z) = jbar_sub / jbar_tot`` [dimensionless, strictly
  ``h``-invariant].
- :func:`mean_cib_halo_mass`: Emissivity-weighted mean host halo mass
  ``<M_h>_CIB(nu, z)`` [``Msun`` or ``Msun / h``].
- :func:`cib_summary` / :class:`CIBSummary`: All observables computed in a
  single shared pass.

Canonical Step-0 unit & ratio-safety contract:
- Every function validates ``emissivity.use_little_h == grid.use_little_h`` so
  physical and little-``h`` grids can never be mixed silently.
- All ratio observables (``b_eff``, ``f_sat``, ``mean_Mh``) guard zero or
  non-finite denominators via double-``jnp.where`` + ``stop_gradient`` so
  slicing or masking zero-emissivity / out-of-bounds slices never leaks ``NaN``
  cotangents into valid siblings under reverse-mode AD.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ...cosmology.grid import CosmologyGrid
from ...halo.structure import HaloStructure
from ...numerics.quadrature import simpson_integrate
from .emissivity import CIBEmissivity, _validate_nu_eff
from .sfr import SFRGrid

_INTENSITY_UNIT_SCALES: dict[str, float] = {
    "Jy/sr": 1.0,
    "MJy/sr": 1e-6,
}


def _check_concrete(cond_bad: Array, message: str) -> None:
    try:
        if bool(jnp.any(cond_bad)):
            raise ValueError(message)
    except jax.errors.TracerBoolConversionError:
        pass


def _validate_intensity_units(units: Any) -> tuple[str, float]:
    if not isinstance(units, str):
        raise TypeError(
            f"units must be one of {tuple(_INTENSITY_UNIT_SCALES)}, got {type(units).__name__}."
        )
    if units not in _INTENSITY_UNIT_SCALES:
        raise ValueError(
            f"Unsupported intensity units {units!r}; expected one of {tuple(_INTENSITY_UNIT_SCALES)}."
        )
    return units, _INTENSITY_UNIT_SCALES[units]


def _validate_emissivity_grid(
    grid: CosmologyGrid,
    emissivity: CIBEmissivity,
) -> None:
    """Validate type, unit convention, and ``(Nnu, NMh, Nz)`` shape compatibility."""
    if not isinstance(emissivity, CIBEmissivity):
        raise TypeError(f"emissivity must be a CIBEmissivity, got {type(emissivity).__name__}.")
    if emissivity.use_little_h != grid.use_little_h:
        raise ValueError(
            f"Unit-basis mismatch: emissivity.use_little_h={emissivity.use_little_h} "
            f"does not match grid.use_little_h={grid.use_little_h}."
        )
    if emissivity.dj_cen.ndim != 3:
        raise ValueError(
            f"emissivity.dj_cen must be 3D (Nnu, NMh, Nz), got shape {emissivity.dj_cen.shape}."
        )
    _, n_mh, n_z = emissivity.dj_cen.shape
    if (n_mh, n_z) != (grid.NMh, grid.Nz):
        raise ValueError(
            f"CIBEmissivity (NMh, Nz)=({n_mh}, {n_z}) does not match "
            f"CosmologyGrid (NMh, Nz)=({grid.NMh}, {grid.Nz})."
        )


def _validate_structure_grid(
    grid: CosmologyGrid,
    structure: HaloStructure,
) -> None:
    """Validate that ``structure`` is a :class:`HaloStructure` matching ``(NMh, Nz)``."""
    if not isinstance(structure, HaloStructure):
        raise TypeError(f"structure must be a HaloStructure, got {type(structure).__name__}.")
    expected = (grid.NMh, grid.Nz)
    if structure.b_h.shape != expected:
        raise ValueError(
            f"HaloStructure.b_h shape {structure.b_h.shape} does not match "
            f"CosmologyGrid (NMh, Nz)={expected}."
        )


def _safe_mass_integral(
    hmf: Array,
    weight: Array,
    w_log10Mh: Array,
    *,
    mass_axis: int,
    extra: Array | None = None,
) -> Array:
    """Integrate ``hmf * weight (* extra)`` over ``log10Mh`` with VJP NaN/Inf isolation.

    Masks non-finite entries in ``hmf``, ``weight``, ``extra``, ``w_log10Mh``,
    and intermediate products/outputs via ``stop_gradient`` + double-``jnp.where``,
    preventing ``0 * NaN`` / ``0 * inf`` cotangent leaks into valid redshift or
    band slices under reverse-mode AD (e.g., OOB M21 redshifts or extreme tails).
    """
    hmf_a = jnp.asarray(hmf, dtype=jnp.float64)
    w_a = jnp.asarray(weight, dtype=jnp.float64)
    wm_a = jnp.asarray(w_log10Mh, dtype=jnp.float64)
    bad = (~jnp.isfinite(jax.lax.stop_gradient(hmf_a))) | (
        ~jnp.isfinite(jax.lax.stop_gradient(w_a))
    )
    if extra is not None:
        ex_a = jnp.asarray(extra, dtype=jnp.float64)
        bad = bad | (~jnp.isfinite(jax.lax.stop_gradient(ex_a)))
        safe_ex = jnp.where(bad, 0.0, ex_a)
    safe_hmf = jnp.where(bad, 0.0, hmf_a)
    safe_w = jnp.where(bad, 0.0, w_a)
    bad_wm = ~jnp.isfinite(jax.lax.stop_gradient(wm_a))
    safe_wm = jnp.where(bad_wm, 0.0, wm_a)
    integrand = safe_hmf * safe_w if extra is None else (safe_hmf * safe_w) * safe_ex
    bad_int = bad | (~jnp.isfinite(jax.lax.stop_gradient(integrand)))
    safe_int = jnp.where(bad_int, 0.0, integrand)
    out = simpson_integrate(safe_int, safe_wm, axis=mass_axis)
    bad_slice = jnp.any(bad_int, axis=mass_axis) | jnp.any(bad_wm) | (
        ~jnp.isfinite(jax.lax.stop_gradient(out))
    )
    return jnp.where(bad_slice, jnp.nan, out)


def _safe_mass_ratio(
    hmf: Array,
    dj_cen: Array,
    dj_sub: Array,
    extra: Array,
    w_log10Mh: Array,
    *,
    mass_axis: int,
) -> Array:
    """Compute ``int hmf * (dj_cen + dj_sub) * extra / int hmf * (dj_cen + dj_sub)``.

    Uses ``stop_gradient`` max-abs rescaling per slice on ``hmf``,
    ``(dj_cen, dj_sub)``, and ``extra`` before integration so ratio observables
    (``b_eff``, ``mean_Mh``) remain immune to intermediate overflow (e.g.,
    ``hmf * dj ~ 1e295, Mh ~ 1e16``) and XLA CPU subnormal flush-to-zero
    (e.g., ``hmf ~ 1e-3, dj ~ 1e-305``) while preserving exact derivatives and
    full reverse-mode VJP isolation.
    """
    hmf_a = jnp.asarray(hmf, dtype=jnp.float64)
    djc_a = jnp.asarray(dj_cen, dtype=jnp.float64)
    djs_a = jnp.asarray(dj_sub, dtype=jnp.float64)
    ex_a = jnp.asarray(extra, dtype=jnp.float64)
    wm_a = jnp.asarray(w_log10Mh, dtype=jnp.float64)

    bad = (
        (~jnp.isfinite(jax.lax.stop_gradient(hmf_a)))
        | (~jnp.isfinite(jax.lax.stop_gradient(djc_a)))
        | (~jnp.isfinite(jax.lax.stop_gradient(djs_a)))
        | (~jnp.isfinite(jax.lax.stop_gradient(ex_a)))
    )
    bad_wm = ~jnp.isfinite(jax.lax.stop_gradient(wm_a))
    safe_hmf = jnp.where(bad, 0.0, hmf_a)
    safe_djc = jnp.where(bad, 0.0, djc_a)
    safe_djs = jnp.where(bad, 0.0, djs_a)
    safe_ex = jnp.where(bad, 0.0, ex_a)
    safe_wm = jnp.where(bad_wm, 0.0, wm_a)

    s_hmf = jax.lax.stop_gradient(jnp.max(jnp.abs(safe_hmf), axis=mass_axis, keepdims=True))
    s_hmf = jnp.where(s_hmf > 0.0, s_hmf, 1.0)
    s_dj = jax.lax.stop_gradient(
        jnp.max(jnp.maximum(jnp.abs(safe_djc), jnp.abs(safe_djs)), axis=mass_axis, keepdims=True)
    )
    s_dj = jnp.where(s_dj > 0.0, s_dj, 1.0)
    s_ex = jax.lax.stop_gradient(jnp.max(jnp.abs(safe_ex), axis=mass_axis, keepdims=True))
    s_ex = jnp.where(s_ex > 0.0, s_ex, 1.0)

    scaled_w = (safe_hmf / s_hmf) * ((safe_djc / s_dj) + (safe_djs / s_dj))
    scaled_num_int = scaled_w * (safe_ex / s_ex)
    bad_int = bad | (~jnp.isfinite(jax.lax.stop_gradient(scaled_w))) | (
        ~jnp.isfinite(jax.lax.stop_gradient(scaled_num_int))
    )
    safe_num_int = jnp.where(bad_int, 0.0, scaled_num_int)
    safe_den_int = jnp.where(bad_int, 0.0, scaled_w)

    num_scaled = simpson_integrate(safe_num_int, safe_wm, axis=mass_axis)
    den_scaled = simpson_integrate(safe_den_int, safe_wm, axis=mass_axis)
    bad_slice = jnp.any(bad_int, axis=mass_axis) | jnp.any(bad_wm)
    s_ex_out = jnp.squeeze(s_ex, axis=mass_axis)
    ratio = _safe_summary_ratio(num_scaled * s_ex_out, den_scaled)
    return jnp.where(bad_slice, jnp.nan, ratio)


def _safe_summary_ratio(num: Array, denom: Array) -> Array:
    """Compute ``num / denom`` returning ``NaN`` when ``denom <= 0``, overflowing, or non-finite.

    Casts inputs to ``float64`` and uses ``stop_gradient`` + double-``jnp.where``
    guards so slicing or masking zero-emissivity, out-of-bounds, or overflowing
    slices never leaks ``0/0``, ``inf``, or ``NaN`` cotangents into valid
    siblings under reverse-mode AD.
    """
    num_a = jnp.asarray(num, dtype=jnp.float64)
    denom_a = jnp.asarray(denom, dtype=jnp.float64)
    num_raw = jax.lax.stop_gradient(num_a)
    denom_raw = jax.lax.stop_gradient(denom_a)
    is_bad = (~jnp.isfinite(denom_raw)) | (denom_raw <= 0.0) | (~jnp.isfinite(num_raw))
    safe_num_raw = jnp.where(is_bad, 0.0, num_raw)
    safe_denom_raw = jnp.where(is_bad, 1.0, denom_raw)
    is_bad = is_bad | (~jnp.isfinite(safe_num_raw / safe_denom_raw))
    safe_num = jnp.where(is_bad, 0.0, num_a)
    safe_denom = jnp.where(is_bad, 1.0, denom_a)
    return jnp.where(is_bad, jnp.nan, safe_num / safe_denom)


def _integrate_jbar_to_intensity(
    grid: CosmologyGrid,
    jbar: Array,
    *,
    scale: float,
) -> Array:
    """Integrate ``I_nu = int (scale * dchi/dz) * (jbar_nu(z) / (1 + z)) dz``."""
    z_a = jnp.asarray(grid.z, dtype=jnp.float64)
    dchi_a = jnp.asarray(grid.dchi_dz, dtype=jnp.float64)
    wz_a = jnp.asarray(grid.w_z, dtype=jnp.float64)
    jbar_a = jnp.asarray(jbar, dtype=jnp.float64)
    z_raw = jax.lax.stop_gradient(z_a)
    dchi_raw = jax.lax.stop_gradient(dchi_a)
    wz_raw = jax.lax.stop_gradient(wz_a)

    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    bad_dchi = (~jnp.isfinite(dchi_raw)) | (dchi_raw < 0.0)
    bad_wz = ~jnp.isfinite(wz_raw)
    _check_concrete(bad_z, "grid.z must be finite and > -1.")
    _check_concrete(bad_dchi, "grid.dchi_dz must be finite and non-negative (>= 0).")

    bad_geom = bad_z | bad_dchi
    safe_z = jnp.where(bad_geom, 0.0, z_a)
    safe_dchi = jnp.where(bad_geom, 0.0, dchi_a)
    safe_wz = jnp.where(bad_wz, 0.0, wz_a)

    # Apply unit scale before division so e.g. MJy/sr (1e-6) avoids premature overflow.
    geom_raw = (scale * safe_dchi) / (1.0 + safe_z)
    bad_geom = bad_geom | (~jnp.isfinite(jax.lax.stop_gradient(geom_raw)))
    safe_geom = jnp.where(bad_geom, 0.0, (scale * safe_dchi) / (1.0 + safe_z))

    jbar_raw = jax.lax.stop_gradient(jbar_a)
    bad_jbar_entry = (~jnp.isfinite(jbar_raw)) | bad_geom[None, :]
    safe_jbar = jnp.where(bad_jbar_entry, 0.0, jbar_a)
    integrand = safe_jbar * safe_geom[None, :]
    bad_entry = bad_jbar_entry | (~jnp.isfinite(jax.lax.stop_gradient(integrand)))
    safe_integrand = jnp.where(bad_entry, 0.0, integrand)
    raw_int = simpson_integrate(safe_integrand, safe_wz, axis=1)
    bad_band = (
        jnp.any(bad_entry, axis=1)
        | jnp.any(bad_wz)
        | (~jnp.isfinite(jax.lax.stop_gradient(raw_int)))
    )
    return jnp.where(bad_band, jnp.nan, raw_int)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CIBSummary:
    """Immutable JAX pytree of CIB summary observables computed in one shared pass.

    Attributes:
        sfrd: Cosmic SFR density ``SFRD(z)``, shape ``(Nz,)``
            [``Msun yr^-1 cMpc^-3`` if ``use_little_h=False``, else
            ``Msun yr^-1 (h^-1 cMpc)^-3``].
        jbar: Total mean comoving emissivity ``jbar_nu(z) = jbar_cen + jbar_sub``,
            shape ``(Nnu, Nz)`` [``Jy sr^-1 cMpc^-1`` or ``Jy sr^-1 (h^-1 cMpc)^-1``].
        jbar_cen: Central mean comoving emissivity, shape ``(Nnu, Nz)``.
        jbar_sub: Subhalo mean comoving emissivity, shape ``(Nnu, Nz)``.
        I_nu: Mean CIB specific intensity over ``[grid.z[0], grid.z[-1]]``,
            shape ``(Nnu,)`` [``Jy sr^-1`` or ``MJy sr^-1`` per ``intensity_units``,
            strictly ``h``-invariant].
        b_eff: Effective linear CIB bias ``b_eff^CIB(nu, z)``, shape ``(Nnu, Nz)``
            [dimensionless, strictly ``h``-invariant].
        f_sat: Subhalo emissivity fraction ``jbar_sub / jbar``, shape ``(Nnu, Nz)``
            [dimensionless, strictly ``h``-invariant].
        mean_Mh: Emissivity-weighted mean host halo mass ``<M_h>_CIB(nu, z)``,
            shape ``(Nnu, Nz)`` [``Msun`` or ``Msun / h``].
        nu_eff_ghz: Optional tuple of channel frequencies [``GHz``] (static aux).
        intensity_units: Units of ``I_nu`` (``"Jy/sr"`` or ``"MJy/sr"``; static aux).
        use_little_h: Active grid length-unit convention (static aux).
    """

    sfrd: Array
    jbar: Array
    jbar_cen: Array
    jbar_sub: Array
    I_nu: Array
    b_eff: Array
    f_sat: Array
    mean_Mh: Array
    nu_eff_ghz: tuple[float, ...] | None = None
    intensity_units: str = "Jy/sr"
    use_little_h: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.use_little_h, bool):
            raise TypeError(
                f"use_little_h must be a bool (True or False), got {self.use_little_h!r}."
            )
        units_str, _ = _validate_intensity_units(self.intensity_units)
        object.__setattr__(self, "intensity_units", units_str)
        if self.jbar.ndim != 2:
            raise ValueError(f"jbar must be 2D (Nnu, Nz), got shape {self.jbar.shape}.")
        n_nu, n_z = self.jbar.shape
        if self.sfrd.shape != (n_z,):
            raise ValueError(f"sfrd shape {self.sfrd.shape} must match ({n_z},).")
        if self.I_nu.shape != (n_nu,):
            raise ValueError(f"I_nu shape {self.I_nu.shape} must match ({n_nu},).")
        for fname, arr in (
            ("jbar_cen", self.jbar_cen),
            ("jbar_sub", self.jbar_sub),
            ("b_eff", self.b_eff),
            ("f_sat", self.f_sat),
            ("mean_Mh", self.mean_Mh),
        ):
            if arr.shape != (n_nu, n_z):
                raise ValueError(f"{fname} shape {arr.shape} must match ({n_nu}, {n_z}).")
        freqs = _validate_nu_eff(self.nu_eff_ghz, int(n_nu), band_label="jbar")
        object.__setattr__(self, "nu_eff_ghz", freqs)

    @property
    def n_bands(self) -> int:
        """Number of CIB frequency bands ``Nnu`` (supports ``vmap``-batched pytrees)."""
        return int(self.jbar.shape[-2])

    def tree_flatten(self) -> tuple[tuple[Array, ...], tuple[Any, ...]]:
        children = (
            self.sfrd,
            self.jbar,
            self.jbar_cen,
            self.jbar_sub,
            self.I_nu,
            self.b_eff,
            self.f_sat,
            self.mean_Mh,
        )
        aux = (self.nu_eff_ghz, self.intensity_units, self.use_little_h)
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[Any, ...],
        children: tuple[Array, ...],
    ) -> "CIBSummary":
        obj = object.__new__(cls)
        nu_eff_ghz, intensity_units, use_little_h = aux
        sfrd_a, jbar, jbar_cen, jbar_sub, i_nu, b_eff, f_sat, mean_mh = children
        object.__setattr__(obj, "sfrd", sfrd_a)
        object.__setattr__(obj, "jbar", jbar)
        object.__setattr__(obj, "jbar_cen", jbar_cen)
        object.__setattr__(obj, "jbar_sub", jbar_sub)
        object.__setattr__(obj, "I_nu", i_nu)
        object.__setattr__(obj, "b_eff", b_eff)
        object.__setattr__(obj, "f_sat", f_sat)
        object.__setattr__(obj, "mean_Mh", mean_mh)
        object.__setattr__(obj, "nu_eff_ghz", nu_eff_ghz)
        object.__setattr__(obj, "intensity_units", intensity_units)
        object.__setattr__(obj, "use_little_h", use_little_h)
        return obj


def sfrd(
    grid: CosmologyGrid,
    source: SFRGrid | CIBEmissivity,
) -> Array:
    """Compute cosmic star-formation rate density ``SFRD(z)``.

    .. math::

        \\mathrm{SFRD}(z) = \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}(M_h, z)
        \\left[\\mathrm{SFR}_{\\rm cen}(M_h, z) + \\mathrm{SFR}_{\\rm sub}(M_h, z)\\right]
        d\\log_{10} M_h

    Accepts either an :class:`SFRGrid` (bare host+subhalo SFR, Maniyar+2021 /
    ``DopplerCIB`` convention) or a :class:`CIBEmissivity` (where ``sfr_cen``
    already incorporates any applied ``<N_cen^IR>``).

    Args:
        grid: :class:`CosmologyGrid` supplying ``hmf_grid`` and ``w_log10Mh``.
        source: :class:`SFRGrid` or :class:`CIBEmissivity` evaluated on ``grid``.

    Returns:
        1D ``float64`` array ``SFRD(z)`` of shape ``(Nz,)`` in
        ``Msun yr^-1 cMpc^-3`` (``use_little_h=False``) or
        ``Msun yr^-1 (h^-1 cMpc)^-3`` (``use_little_h=True``, scales as ``h^-3``).

    Raises:
        TypeError: If ``source`` is neither :class:`SFRGrid` nor :class:`CIBEmissivity`.
        ValueError: If shapes or ``use_little_h`` disagree with ``grid``.
    """
    if isinstance(source, CIBEmissivity):
        _validate_emissivity_grid(grid, source)
    elif isinstance(source, SFRGrid):
        expected = (grid.NMh, grid.Nz)
        if source.sfr_cen.shape != expected or source.sfr_sub.shape != expected:
            raise ValueError(
                f"SFRGrid shapes ({source.sfr_cen.shape}, {source.sfr_sub.shape}) "
                f"do not match CosmologyGrid (NMh, Nz)={expected}."
            )
    else:
        raise TypeError(
            f"source must be an SFRGrid or CIBEmissivity, got {type(source).__name__}."
        )
    sfrd_cen = _safe_mass_integral(grid.hmf_grid, source.sfr_cen, grid.w_log10Mh, mass_axis=0)
    sfrd_sub = _safe_mass_integral(grid.hmf_grid, source.sfr_sub, grid.w_log10Mh, mass_axis=0)
    return sfrd_cen + sfrd_sub


def mean_emissivity(
    grid: CosmologyGrid,
    emissivity: CIBEmissivity,
) -> Array:
    """Compute mean comoving CIB emissivity ``jbar_nu(z)`` (``theory.md`` Eq. ``eq:jbarnu``).

    .. math::

        \\bar{j}_\\nu(z) = \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}(M_h, z)
        \\left[\\frac{dj_{\\nu,{\\rm cen}}}{d\\log_{10} M_h}
             + \\frac{dj_{\\nu,{\\rm sub}}}{d\\log_{10} M_h}\\right] d\\log_{10} M_h

    Args:
        grid: :class:`CosmologyGrid`.
        emissivity: :class:`CIBEmissivity` evaluated on ``grid``.

    Returns:
        2D ``float64`` array ``jbar_nu(z)`` of shape ``(Nnu, Nz)`` in
        ``Jy sr^-1 cMpc^-1`` (``use_little_h=False``) or
        ``Jy sr^-1 (h^-1 cMpc)^-1`` (``use_little_h=True``, scales as ``h^-1``).

    Raises:
        TypeError: If ``emissivity`` is not a :class:`CIBEmissivity`.
        ValueError: If shapes or ``use_little_h`` disagree with ``grid``.
    """
    _validate_emissivity_grid(grid, emissivity)
    hmf_3d = grid.hmf_grid[None, :, :]
    jbar_cen = _safe_mass_integral(hmf_3d, emissivity.dj_cen, grid.w_log10Mh, mass_axis=1)
    jbar_sub = _safe_mass_integral(hmf_3d, emissivity.dj_sub, grid.w_log10Mh, mass_axis=1)
    return jbar_cen + jbar_sub


def mean_cib_intensity(
    grid: CosmologyGrid,
    emissivity: CIBEmissivity,
    *,
    units: str = "Jy/sr",
) -> Array:
    """Compute mean CIB specific intensity ``I_nu`` integrated over ``grid.z``.

    .. math::

        I_\\nu = \\int_{z_{\\min}}^{z_{\\max}} \\frac{d\\chi}{dz}\\,
        \\frac{\\bar{j}_\\nu(z)}{1 + z}\\,dz

    Strictly ``h``-invariant because ``jbar_nu ~ h^-1`` and ``dchi/dz ~ h^+1``.
    Note that the integral spans ``[grid.z[0], grid.z[-1]]``; comparing against
    the full-sky Planck CIB monopole requires a wide redshift grid (e.g.,
    ``z in [0.015, 6+]``), while narrower survey grids yield the partial CIB
    intensity emitted within that redshift window.

    When wrapping with ``jax.jit``, mark ``units`` as static
    (``static_argnames=("units",)``).

    Args:
        grid: :class:`CosmologyGrid`.
        emissivity: :class:`CIBEmissivity` evaluated on ``grid``.
        units: Output intensity units: ``"Jy/sr"`` (default) or ``"MJy/sr"``.

    Returns:
        1D ``float64`` array ``I_nu`` of shape ``(Nnu,)`` in ``units``.

    Raises:
        TypeError: If ``emissivity`` is not a :class:`CIBEmissivity` or ``units`` is not a ``str``.
        ValueError: If ``units`` is unsupported, shapes/``use_little_h`` mismatch,
            or concrete ``grid.z <= -1`` / ``grid.dchi_dz < 0``.
    """
    _, scale = _validate_intensity_units(units)
    jbar = mean_emissivity(grid, emissivity)
    return _integrate_jbar_to_intensity(grid, jbar, scale=scale)


def effective_cib_bias(
    grid: CosmologyGrid,
    structure: HaloStructure,
    emissivity: CIBEmissivity,
) -> Array:
    """Compute effective linear CIB bias ``b_eff^CIB(nu, z)`` (``k -> 0`` limit).

    .. math::

        b_{\\rm eff}^{\\rm CIB}(\\nu, z) = \\frac{1}{\\bar{j}_\\nu(z)}
        \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}\\,b_h(M_h, z)
        \\left[\\frac{dj_{\\nu,{\\rm cen}}}{d\\log_{10} M_h}
             + \\frac{dj_{\\nu,{\\rm sub}}}{d\\log_{10} M_h}\\right] d\\log_{10} M_h

    Equals ``sqrt(P_II^{2h}(k -> 0, z) / (jbar_nu(z)^2 P_cb(k -> 0, z)))`` and
    is strictly ``h``-invariant. Evaluated directly from ``dj_cen`` and ``dj_sub``
    so future mass-dependent SED models are supported automatically; for
    mass-independent SEDs (M21/Y23), all valid frequency bands yield identical
    ``b_eff(z)``.

    Args:
        grid: :class:`CosmologyGrid`.
        structure: :class:`HaloStructure` supplying ``b_h`` ``(NMh, Nz)``.
        emissivity: :class:`CIBEmissivity` evaluated on ``grid``.

    Returns:
        2D ``float64`` array ``b_eff^CIB(nu, z)`` of shape ``(Nnu, Nz)``
        [dimensionless].

    Raises:
        TypeError: If ``structure`` is not a :class:`HaloStructure` or
            ``emissivity`` is not a :class:`CIBEmissivity`.
        ValueError: If shapes or ``use_little_h`` disagree with ``grid``.
    """
    _validate_emissivity_grid(grid, emissivity)
    _validate_structure_grid(grid, structure)
    return _safe_mass_ratio(
        grid.hmf_grid[None, :, :],
        emissivity.dj_cen,
        emissivity.dj_sub,
        structure.b_h[None, :, :],
        grid.w_log10Mh,
        mass_axis=1,
    )


def cib_satellite_fraction(
    grid: CosmologyGrid,
    emissivity: CIBEmissivity,
) -> Array:
    """Compute subhalo (satellite) CIB emissivity fraction ``f_sat^CIB(nu, z)``.

    .. math::

        f_{\\rm sat}^{\\rm CIB}(\\nu, z) = \\frac{\\bar{j}_{\\nu,{\\rm sub}}(z)}{\\bar{j}_\\nu(z)}

    Strictly ``h``-invariant and bounded in ``[0, 1]`` for non-negative
    emissivities (callers bypassing :func:`combine_cib_emissivity` are
    responsible for non-negative ``hmf_grid``/``dj_cen``/``dj_sub``).

    Args:
        grid: :class:`CosmologyGrid`.
        emissivity: :class:`CIBEmissivity` evaluated on ``grid``.

    Returns:
        2D ``float64`` array ``f_sat^CIB(nu, z)`` of shape ``(Nnu, Nz)``
        [dimensionless].

    Raises:
        TypeError: If ``emissivity`` is not a :class:`CIBEmissivity`.
        ValueError: If shapes or ``use_little_h`` disagree with ``grid``.
    """
    _validate_emissivity_grid(grid, emissivity)
    hmf_3d = grid.hmf_grid[None, :, :]
    jbar_cen = _safe_mass_integral(hmf_3d, emissivity.dj_cen, grid.w_log10Mh, mass_axis=1)
    jbar_sub = _safe_mass_integral(hmf_3d, emissivity.dj_sub, grid.w_log10Mh, mass_axis=1)
    return _safe_summary_ratio(jbar_sub, jbar_cen + jbar_sub)


def mean_cib_halo_mass(
    grid: CosmologyGrid,
    emissivity: CIBEmissivity,
) -> Array:
    """Compute emissivity-weighted linear mean CIB host halo mass ``<M_h>_CIB(nu, z)``.

    .. math::

        \\langle M_h \\rangle_{\\rm CIB}(\\nu, z) = \\frac{1}{\\bar{j}_\\nu(z)}
        \\int \\frac{d^2 N}{d\\log_{10} M_h\\,dV}\\,M_h
        \\left[\\frac{dj_{\\nu,{\\rm cen}}}{d\\log_{10} M_h}
             + \\frac{dj_{\\nu,{\\rm sub}}}{d\\log_{10} M_h}\\right] d\\log_{10} M_h

    Note: this is the linear mass mean ``<M_h>``, not ``10**<log10 M_h>``
    (it weights the high-mass tail more strongly than ``<log10 M_h>``).

    Args:
        grid: :class:`CosmologyGrid`.
        emissivity: :class:`CIBEmissivity` evaluated on ``grid``.

    Returns:
        2D ``float64`` array ``<M_h>_CIB(nu, z)`` of shape ``(Nnu, Nz)`` in
        ``Msun`` (``use_little_h=False``) or ``Msun / h`` (``use_little_h=True``).

    Raises:
        TypeError: If ``emissivity`` is not a :class:`CIBEmissivity`.
        ValueError: If shapes or ``use_little_h`` disagree with ``grid``.
    """
    _validate_emissivity_grid(grid, emissivity)
    return _safe_mass_ratio(
        grid.hmf_grid[None, :, :],
        emissivity.dj_cen,
        emissivity.dj_sub,
        grid.Mh[None, :, None],
        grid.w_log10Mh,
        mass_axis=1,
    )


def cib_summary(
    grid: CosmologyGrid,
    structure: HaloStructure,
    emissivity: CIBEmissivity,
    *,
    intensity_units: str = "Jy/sr",
) -> CIBSummary:
    """Compute all CIB summary observables in a single shared pass.

    ``I_nu`` integrates over ``[grid.z[0], grid.z[-1]]`` (full-sky Planck
    monopole comparisons require a wide redshift grid such as ``[0.015, 6+]``).
    When wrapping with ``jax.jit``, mark ``intensity_units`` as static
    (``static_argnames=("intensity_units",)``).

    Args:
        grid: :class:`CosmologyGrid`.
        structure: :class:`HaloStructure` supplying ``b_h`` ``(NMh, Nz)``.
        emissivity: :class:`CIBEmissivity` evaluated on ``grid``.
        intensity_units: Output units for ``I_nu``: ``"Jy/sr"`` (default) or
            ``"MJy/sr"``.

    Returns:
        :class:`CIBSummary` pytree holding ``sfrd``, ``jbar``, ``jbar_cen``,
        ``jbar_sub``, ``I_nu``, ``b_eff``, ``f_sat``, and ``mean_Mh``.

    Raises:
        TypeError: If ``structure`` is not a :class:`HaloStructure`,
            ``emissivity`` is not a :class:`CIBEmissivity`, or ``intensity_units``
            is not a ``str``.
        ValueError: If ``intensity_units`` is unsupported, shapes/``use_little_h``
            mismatch, or concrete ``grid.z <= -1`` / ``grid.dchi_dz < 0``.
    """
    units_str, scale = _validate_intensity_units(intensity_units)
    _validate_emissivity_grid(grid, emissivity)
    _validate_structure_grid(grid, structure)

    hmf = grid.hmf_grid
    sfrd_cen = _safe_mass_integral(hmf, emissivity.sfr_cen, grid.w_log10Mh, mass_axis=0)
    sfrd_sub = _safe_mass_integral(hmf, emissivity.sfr_sub, grid.w_log10Mh, mass_axis=0)
    sfrd_z = sfrd_cen + sfrd_sub

    hmf_3d = hmf[None, :, :]
    jbar_cen = _safe_mass_integral(hmf_3d, emissivity.dj_cen, grid.w_log10Mh, mass_axis=1)
    jbar_sub = _safe_mass_integral(hmf_3d, emissivity.dj_sub, grid.w_log10Mh, mass_axis=1)
    jbar = jbar_cen + jbar_sub

    b_eff = _safe_mass_ratio(
        hmf_3d,
        emissivity.dj_cen,
        emissivity.dj_sub,
        structure.b_h[None, :, :],
        grid.w_log10Mh,
        mass_axis=1,
    )
    mean_mh = _safe_mass_ratio(
        hmf_3d,
        emissivity.dj_cen,
        emissivity.dj_sub,
        grid.Mh[None, :, None],
        grid.w_log10Mh,
        mass_axis=1,
    )
    i_nu = _integrate_jbar_to_intensity(grid, jbar, scale=scale)

    return CIBSummary(
        sfrd=sfrd_z,
        jbar=jbar,
        jbar_cen=jbar_cen,
        jbar_sub=jbar_sub,
        I_nu=i_nu,
        b_eff=b_eff,
        f_sat=_safe_summary_ratio(jbar_sub, jbar),
        mean_Mh=mean_mh,
        nu_eff_ghz=emissivity.nu_eff_ghz,
        intensity_units=units_str,
        use_little_h=grid.use_little_h,
    )
