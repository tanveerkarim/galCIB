"""Pure-JAX radial window kernels and survey pytree containers.

Implements differentiable, ``float64``, ``jit``/``grad``/``vmap``-compatible
Limber radial projection kernels aligned with ``theory.md``, Maniyar+2022
(``arXiv:2204.05299``), and the canonical Step-0 unit/neutrino contract on
:class:`~galCIB.cosmology.grid.CosmologyGrid`:

- :func:`normalize_pz`: ``p(z) = n(z) / int n(z') dz'`` via ``grid.w_z``.
- :func:`mag_alpha_from_s` / :func:`mag_s_from_alpha`: exact slope conversions
  ``alpha = 2.5 s`` (``2 * (alpha - 1) = 5 * s - 2``).
- :func:`galaxy_window`: ``W_g(z) = p(z) / (d chi / dz)``
  [``cMpc^-1`` or ``(cMpc/h)^-1``].
- :func:`magnification_window`: vectorized exact composite-Simpson lensing
  magnification kernel ``W_mu(z)`` using total-matter ``grid.Om0`` and
  ``grid.H0_over_c_grid**2`` (fixing Ledger §3.2 #5), supporting mutually
  exclusive flux-count slope ``mag_alpha`` or magnitude-count slope ``mag_s``
  (``alpha = 2.5 s``).
- :func:`cib_window`: exact physical CIB radial kernel
  ``W_{I_nu}(z) = jbar_nu(z) / (1 + z)`` (Maniyar+2022 Eq. A16).
- :func:`cib_geometric_window`: dimensionless ``1 / (1 + z)`` helper for
  legacy parity checks.
- :func:`cmb_lensing_window`: flat-sky CMB lensing convergence kernel
  ``W_kappa(z)`` using ``grid.chi_star`` (or explicit ``chi_star``).
- :class:`GalaxySurvey` and :class:`GalaxyWindows`: pure-JAX immutable survey
  and window pytrees decoupled from masks/NaMaster/hardcoded paths.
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
from ..numerics.quadrature import simpson_integrate, tail_simpson_weights
from ..physics.galaxy.observables import resolve_dndz_per_deg2

enable_x64()


def _check_bool_flag(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool (True or False), got {value!r}.")
    return value


def _warn_nonflat_lensing(grid: CosmologyGrid, func_name: str) -> None:
    """Emit a ``UserWarning`` when lensing kernels assume ``f_K(chi) = chi`` on ``Ok0 != 0``."""
    ok0 = float(getattr(grid, "Ok0", 0.0))
    if abs(ok0) > 1e-5:
        warnings.warn(
            f"{func_name} assumes a spatially flat universe (f_K(chi) = chi), "
            f"but grid.Ok0={ok0:.4g} != 0.",
            UserWarning,
            stacklevel=3,
        )


def _check_concrete(cond_bad: Array, message: str) -> None:
    try:
        if bool(jnp.any(cond_bad)):
            raise ValueError(message)
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass


def _validate_nonneg_z(grid: CosmologyGrid, arr: ArrayLike, name: str) -> tuple[Array, Array]:
    """Validate 1D ``(Nz,)`` non-negative array; return ``(arr_f64, bad_mask)``."""
    a = jnp.asarray(arr, dtype=jnp.float64)
    if a.ndim != 1 or a.shape != (grid.Nz,):
        raise ValueError(f"{name} must be 1D with shape ({grid.Nz},), got {a.shape}.")
    a_raw = jax.lax.stop_gradient(a)
    bad = (~jnp.isfinite(a_raw)) | (a_raw < 0.0)
    _check_concrete(bad, f"{name} must be finite and non-negative (>= 0).")
    return a, bad


def mag_alpha_from_s(mag_s: ArrayLike) -> Array:
    """Convert magnitude-count slope ``s`` to flux-count slope ``alpha = 2.5 s``.

    Satisfies ``2 * (alpha - 1) = 5 * s - 2``.
    """
    return 2.5 * jnp.asarray(mag_s, dtype=jnp.float64)


def mag_s_from_alpha(mag_alpha: ArrayLike) -> Array:
    """Convert flux-count slope ``alpha`` to magnitude-count slope ``s = 0.4 alpha``.

    Satisfies ``5 * s - 2 = 2 * (alpha - 1)``.
    """
    return 0.4 * jnp.asarray(mag_alpha, dtype=jnp.float64)


def _resolve_mag_alpha(
    grid: CosmologyGrid,
    *,
    mag_alpha: ArrayLike | None,
    mag_s: ArrayLike | None,
    allow_none: bool,
) -> Array | None:
    """Validate mutually exclusive ``mag_alpha`` / ``mag_s`` and broadcast to ``(Nz,)``."""
    if mag_alpha is not None and mag_s is not None:
        raise ValueError(
            "Cannot specify both 'mag_alpha' and 'mag_s'. Provide at most one "
            "(related by alpha = 2.5 * s, i.e. 2*(alpha - 1) = 5*s - 2)."
        )
    if mag_alpha is None and mag_s is None:
        if allow_none:
            return None
        raise ValueError("Provide either 'mag_alpha' or 'mag_s'.")
    raw = mag_alpha if mag_alpha is not None else mag_alpha_from_s(mag_s)  # type: ignore[arg-type]
    name = "mag_alpha" if mag_alpha is not None else "mag_s"
    arr = jnp.asarray(raw, dtype=jnp.float64)
    if arr.ndim == 0:
        arr_z = jnp.broadcast_to(arr, (grid.Nz,))
    elif arr.ndim == 1 and arr.shape == (grid.Nz,):
        arr_z = arr
    else:
        raise ValueError(
            f"{name} must be scalar () or 1D ({grid.Nz},), got shape {arr.shape}."
        )
    _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(arr_z)), f"{name} must be finite.")
    return arr_z


def normalize_pz(grid: CosmologyGrid, nz: ArrayLike) -> Array:
    """Normalize a redshift distribution ``n(z)`` via composite Simpson quadrature.

    .. math::

        p(z) = \\frac{n(z)}{\\int_{z_{\\min}}^{z_{\\max}} n(z')\\,dz'}

    Uses ``stop_gradient`` max-abs rescaling and double-``jnp.where`` guards so
    extreme amplitudes (``1e-305`` .. ``1e300``) avoid overflow/underflow for
    values, scaled 1st derivatives, and directional 2nd/3rd derivatives, and
    invalid traced inputs return ``NaN`` with zero VJP leakage. (Raw unscaled
    ``jax.hessian`` scales as ``norm^-2`` and overflows when ``scale <= 1e-300``.)

    Args:
        grid: :class:`CosmologyGrid` supplying ``w_z`` of shape ``(Nz,)``.
        nz: Non-negative 1D redshift distribution of shape ``(Nz,)``.

    Returns:
        Normalized ``float64`` array ``p(z)`` of shape ``(Nz,)`` [dimensionless].
    """
    nz_a, bad_nz = _validate_nonneg_z(grid, nz, "nz")
    w_z = jnp.asarray(grid.w_z, dtype=jnp.float64)
    bad_wz = ~jnp.isfinite(jax.lax.stop_gradient(w_z))
    safe_nz = jnp.where(bad_nz, 0.0, nz_a)
    safe_wz = jnp.where(bad_wz, 0.0, w_z)

    scale_raw = jax.lax.stop_gradient(jnp.max(safe_nz))
    scale = jnp.where(scale_raw > 0.0, scale_raw, 1.0)
    nz_scaled = safe_nz / scale
    norm_scaled = simpson_integrate(nz_scaled, safe_wz, axis=0)
    norm_raw = jax.lax.stop_gradient(norm_scaled)
    bad_norm = (~jnp.isfinite(norm_raw)) | (norm_raw <= 0.0)
    bad_any = jnp.any(bad_nz) | jnp.any(bad_wz) | bad_norm
    _check_concrete(bad_norm, "nz must have a strictly positive finite integral over grid.z.")

    safe_num = jnp.where(bad_any, 0.0, nz_scaled)
    safe_den = jnp.where(bad_any, 1.0, norm_scaled)
    return jnp.where(bad_any, jnp.nan, safe_num / safe_den)


def galaxy_window(
    grid: CosmologyGrid,
    nz: ArrayLike,
    *,
    normalize: bool = True,
) -> Array:
    """Compute the intrinsic galaxy clustering radial kernel ``W_g(z)``.

    .. math::

        W_g(z) = \\frac{p(z)}{d\\chi / dz}

    Matches ``theory.md`` and Maniyar+2022 Eq. (A17). Scales as ``h^-1`` on
    ``use_little_h=True`` grids.

    Args:
        grid: :class:`CosmologyGrid` supplying ``dchi_dz`` and ``w_z``.
        nz: 1D non-negative redshift distribution of shape ``(Nz,)``.
        normalize: If ``True`` (default), normalize ``nz`` via
            :func:`normalize_pz`. Set ``False`` only for legacy parity checks
            against unnormalized inputs.

    Returns:
        1D ``float64`` array ``W_g(z)`` of shape ``(Nz,)`` in ``cMpc^-1``
        (``use_little_h=False``) or ``(cMpc/h)^-1`` (``use_little_h=True``).
    """
    norm_flag = _check_bool_flag(normalize, "normalize")
    if norm_flag:
        pz = normalize_pz(grid, nz)
        bad_pz = ~jnp.isfinite(jax.lax.stop_gradient(pz))
    else:
        pz, bad_pz = _validate_nonneg_z(grid, nz, "nz")

    dchi = jnp.asarray(grid.dchi_dz, dtype=jnp.float64)
    dchi_raw = jax.lax.stop_gradient(dchi)
    bad_dchi = (~jnp.isfinite(dchi_raw)) | (dchi_raw <= 0.0)
    _check_concrete(bad_dchi, "grid.dchi_dz must be finite and strictly positive.")

    bad = bad_pz | bad_dchi
    safe_pz = jnp.where(bad, 0.0, pz)
    safe_dchi = jnp.where(bad, 1.0, dchi)
    out = safe_pz / safe_dchi
    bad = bad | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    return jnp.where(bad, jnp.nan, jnp.where(bad, 0.0, out))


def magnification_window(
    grid: CosmologyGrid,
    nz: ArrayLike,
    *,
    mag_alpha: ArrayLike | None = None,
    mag_s: ArrayLike | None = None,
    normalize: bool = True,
) -> Array:
    """Compute the magnification bias radial kernel ``W_mu(z)`` (Ledger §3.2 #5 fix).

    .. math::

        W_\\mu(z_i) = 3\\,\\Omega_{m,0}\\left(\\frac{H_0}{c}\\right)^2 (1+z_i)
        \\int_{z_i}^{z_{\\max}} dz'\\,\\chi(z_i)\\frac{\\chi(z') - \\chi(z_i)}{\\chi(z')}
        \\left[\\alpha(z') - 1\\right] p(z')

    Consumes **total-matter** ``grid.Om0`` (massive neutrinos active) and
    ``grid.H0_over_c_grid`` so ``W_mu ~ h^-1`` on ``use_little_h=True`` grids
    and lensing spectra are strictly ``h``-invariant. Assumes a spatially flat
    universe (``f_K(chi) = chi``; warns if ``|grid.Ok0| > 1e-5``). Evaluated with
    exact vectorized upper-triangular composite Simpson quadrature
    (:func:`~galCIB.numerics.quadrature.tail_simpson_weights`).

    Args:
        grid: :class:`CosmologyGrid` supplying ``z``, ``chi``, ``Om0``, and
            ``H0_over_c_grid``.
        nz: 1D non-negative redshift distribution of shape ``(Nz,)``.
        mag_alpha: Flux-count magnification slope ``alpha`` (scalar or ``(Nz,)``),
            mutually exclusive with ``mag_s``.
        mag_s: Magnitude-count magnification slope ``s`` (scalar or ``(Nz,)``),
            converted via ``alpha = 2.5 * s``. Mutually exclusive with ``mag_alpha``.
        normalize: If ``True`` (default), normalize ``nz`` via :func:`normalize_pz`.

    Returns:
        1D ``float64`` array ``W_mu(z)`` of shape ``(Nz,)`` in ``cMpc^-1``
        (``use_little_h=False``) or ``(cMpc/h)^-1`` (``use_little_h=True``).
    """
    norm_flag = _check_bool_flag(normalize, "normalize")
    _warn_nonflat_lensing(grid, "magnification_window")
    alpha_z = _resolve_mag_alpha(grid, mag_alpha=mag_alpha, mag_s=mag_s, allow_none=False)
    assert alpha_z is not None
    if norm_flag:
        pz = normalize_pz(grid, nz)
        bad_pz = ~jnp.isfinite(jax.lax.stop_gradient(pz))
    else:
        pz, bad_pz = _validate_nonneg_z(grid, nz, "nz")

    n_z = grid.Nz
    w_tail = tail_simpson_weights(grid.z)
    bad_wt = ~jnp.isfinite(jax.lax.stop_gradient(w_tail))
    safe_wt = jnp.where(bad_wt, 0.0, w_tail)

    z = jnp.asarray(grid.z, dtype=jnp.float64)
    chi = jnp.asarray(grid.chi, dtype=jnp.float64)
    om0 = jnp.asarray(grid.Om0, dtype=jnp.float64)
    h0_c = jnp.asarray(grid.H0_over_c_grid, dtype=jnp.float64)

    bad_z = (~jnp.isfinite(jax.lax.stop_gradient(z))) | (jax.lax.stop_gradient(z) <= -1.0)
    bad_chi = (~jnp.isfinite(jax.lax.stop_gradient(chi))) | (jax.lax.stop_gradient(chi) < 0.0)
    bad_om0 = (~jnp.isfinite(jax.lax.stop_gradient(om0))) | (jax.lax.stop_gradient(om0) <= 0.0)
    bad_h0c = (~jnp.isfinite(jax.lax.stop_gradient(h0_c))) | (jax.lax.stop_gradient(h0_c) <= 0.0)
    bad_alpha = ~jnp.isfinite(jax.lax.stop_gradient(alpha_z))

    upper = jnp.triu(jnp.ones((n_z, n_z), dtype=bool), k=1)
    upper_incl = jnp.triu(jnp.ones((n_z, n_z), dtype=bool), k=0)
    valid_j = upper & (~bad_chi[None, :]) & (jax.lax.stop_gradient(chi)[None, :] > 0.0)

    # Normalize chi by stop_gradient max scale so div VJP (which squares the
    # denominator in e.g. JAX 0.6.2) cannot underflow/overflow at extreme chi.
    safe_chi = jnp.where(bad_chi, 0.0, chi)
    chi_max = jax.lax.stop_gradient(jnp.max(safe_chi))
    chi_scale = jnp.where(jnp.isfinite(chi_max) & (chi_max > 0.0), chi_max, 1.0)
    chi_n = safe_chi / chi_scale
    safe_chi_n_j = jnp.where(valid_j, chi_n[None, :], 1.0)
    lensing_n = jnp.where(
        valid_j,
        chi_n[:, None] * ((safe_chi_n_j - chi_n[:, None]) / safe_chi_n_j),
        0.0,
    )

    bad_g = bad_alpha | bad_pz
    safe_alpha = jnp.where(bad_g, 1.0, alpha_z)
    safe_pz = jnp.where(bad_g, 0.0, pz)
    g_z = (safe_alpha - 1.0) * safe_pz
    bad_g = bad_g | (~jnp.isfinite(jax.lax.stop_gradient(g_z)))
    safe_g = jnp.where(bad_g, 0.0, g_z)

    integral_n = jnp.einsum("ij,ij,j->i", safe_wt, lensing_n, safe_g)

    safe_z = jnp.where(bad_z, 0.0, z)
    safe_om0 = jnp.where(bad_om0, 1.0, om0)
    safe_h0c = jnp.where(bad_h0c, 1.0, h0_c)
    prefactor = 3.0 * safe_om0 * ((safe_h0c * safe_h0c) * chi_scale) * (1.0 + safe_z)
    out = prefactor * integral_n

    bad_row = (
        bad_z
        | bad_chi
        | bad_om0
        | bad_h0c
        | jnp.any(bad_wt, axis=1)
        | jnp.any(upper_incl & (bad_chi[None, :] | bad_g[None, :]), axis=1)
        | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    )
    return jnp.where(bad_row, jnp.nan, jnp.where(bad_row, 0.0, out))


def cib_window(grid: CosmologyGrid, jbar: ArrayLike) -> Array:
    """Compute the physical CIB radial kernel ``W_{I_nu}(z) = jbar_nu(z) / (1 + z)``.

    Matches ``theory.md`` and Maniyar+2022 Eq. (A16). Accepts 1D ``(Nz,)`` or
    batched ``(..., Nz)`` (e.g., ``(Nnu, Nz)`` from
    :func:`~galCIB.physics.cib.observables.mean_emissivity`). Enforces
    finiteness of ``jbar`` while allowing signed inputs (e.g., finite-difference
    or residual checks).

    Args:
        grid: :class:`CosmologyGrid` supplying ``z``.
        jbar: Mean comoving CIB emissivity of shape ``(..., Nz)``
            [``Jy sr^-1 cMpc^-1`` or ``Jy sr^-1 (cMpc/h)^-1``].

    Returns:
        ``float64`` array ``W_{I_nu}(z)`` with the same shape as ``jbar`` and
        matching inverse-length units (scales as ``h^-1`` on ``use_little_h=True``).
    """
    jbar_a = jnp.asarray(jbar, dtype=jnp.float64)
    if jbar_a.ndim < 1 or jbar_a.shape[-1] != grid.Nz:
        raise ValueError(
            f"jbar must have at least 1 dim with trailing length {grid.Nz}, got {jbar_a.shape}."
        )
    z = jnp.asarray(grid.z, dtype=jnp.float64)
    z_raw = jax.lax.stop_gradient(z)
    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    _check_concrete(bad_z, "grid.z must be finite and > -1.")
    bad_j = ~jnp.isfinite(jax.lax.stop_gradient(jbar_a))

    safe_one_pz = jnp.where(bad_z, 1.0, 1.0 + z)
    bad = bad_j | bad_z
    safe_j = jnp.where(bad, 0.0, jbar_a)
    out = safe_j / safe_one_pz
    bad = bad | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    return jnp.where(bad, jnp.nan, jnp.where(bad, 0.0, out))


def cib_geometric_window(grid: CosmologyGrid) -> Array:
    """Compute the dimensionless CIB geometric factor ``1 / (1 + z)``, shape ``(Nz,)``."""
    z = jnp.asarray(grid.z, dtype=jnp.float64)
    z_raw = jax.lax.stop_gradient(z)
    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    _check_concrete(bad_z, "grid.z must be finite and > -1.")
    safe_one_pz = jnp.where(bad_z, 1.0, 1.0 + z)
    out = 1.0 / safe_one_pz
    bad = bad_z | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    return jnp.where(bad, jnp.nan, jnp.where(bad, 0.0, out))


def cmb_lensing_window(
    grid: CosmologyGrid,
    chi_star: ArrayLike | None = None,
) -> Array:
    """Compute the flat-sky CMB lensing convergence radial kernel ``W_kappa(z)``.

    .. math::

        W_\\kappa(z) = \\frac{3}{2}\\,\\Omega_{m,0}\\left(\\frac{H_0}{c}\\right)^2
        (1 + z)\\,\\chi(z)\\,\\frac{\\chi_* - \\chi(z)}{\\chi_*}\\,\\Theta(\\chi_* - \\chi(z))

    Uses **total-matter** ``grid.Om0`` and ``grid.H0_over_c_grid`` so
    ``W_kappa ~ h^-1`` on ``use_little_h=True`` grids. Assumes a spatially flat
    universe (``f_K(chi) = chi``; warns if ``|grid.Ok0| > 1e-5``).

    Args:
        grid: :class:`CosmologyGrid` supplying ``z``, ``chi``, ``Om0``,
            ``H0_over_c_grid``, and optional ``chi_star``.
        chi_star: Optional scalar comoving distance to the source plane (e.g.,
            CMB last scattering ``chi_*``) in active grid units (``cMpc`` or
            ``cMpc/h``). Defaults to ``grid.chi_star``.

    Returns:
        1D ``float64`` array ``W_kappa(z)`` of shape ``(Nz,)`` in ``cMpc^-1``
        (``use_little_h=False``) or ``(cMpc/h)^-1`` (``use_little_h=True``).
    """
    cs_src = grid.chi_star if chi_star is None else chi_star
    if cs_src is None:
        raise ValueError(
            "chi_star must be provided or present on grid.chi_star (construct "
            "grid via CosmologyGrid.from_cosmology or pass chi_star explicitly)."
        )
    _warn_nonflat_lensing(grid, "cmb_lensing_window")
    cs = jnp.asarray(cs_src, dtype=jnp.float64)
    if cs.ndim != 0:
        raise ValueError(f"chi_star must be scalar (), got shape {cs.shape}.")
    cs_raw = jax.lax.stop_gradient(cs)
    bad_cs = (~jnp.isfinite(cs_raw)) | (cs_raw <= 0.0)
    _check_concrete(bad_cs, "chi_star must be finite and strictly positive.")

    z = jnp.asarray(grid.z, dtype=jnp.float64)
    chi = jnp.asarray(grid.chi, dtype=jnp.float64)
    om0 = jnp.asarray(grid.Om0, dtype=jnp.float64)
    h0_c = jnp.asarray(grid.H0_over_c_grid, dtype=jnp.float64)

    bad_z = (~jnp.isfinite(jax.lax.stop_gradient(z))) | (jax.lax.stop_gradient(z) <= -1.0)
    bad_chi = (~jnp.isfinite(jax.lax.stop_gradient(chi))) | (jax.lax.stop_gradient(chi) < 0.0)
    bad_om0 = (~jnp.isfinite(jax.lax.stop_gradient(om0))) | (jax.lax.stop_gradient(om0) <= 0.0)
    bad_h0c = (~jnp.isfinite(jax.lax.stop_gradient(h0_c))) | (jax.lax.stop_gradient(h0_c) <= 0.0)
    bad = bad_cs | bad_z | bad_chi | bad_om0 | bad_h0c

    # Normalize chi / chi_star by stop_gradient cs_scale so div VJP (which
    # squares the denominator in e.g. JAX 0.6.2) always sees safe_cs_n == 1.0.
    in_front = (~bad) & (jax.lax.stop_gradient(chi) < cs_raw)
    cs_scale = jnp.where(jnp.isfinite(cs_raw) & (cs_raw > 0.0), cs_raw, 1.0)
    safe_z = jnp.where(in_front, z, 0.0)
    safe_chi_n = jnp.where(in_front, chi / cs_scale, 0.0)
    safe_cs_n = jnp.where(in_front, cs / cs_scale, 1.0)
    safe_om0 = jnp.where(in_front, om0, 1.0)
    safe_h0c = jnp.where(in_front, h0_c, 1.0)

    geom_n = safe_chi_n * ((safe_cs_n - safe_chi_n) / safe_cs_n)
    val = (
        1.5
        * safe_om0
        * ((safe_h0c * safe_h0c) * cs_scale)
        * (1.0 + safe_z)
        * geom_n
    )
    out = jnp.where(in_front, val, 0.0)
    bad = bad | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    return jnp.where(bad, jnp.nan, jnp.where(bad, 0.0, out))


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
