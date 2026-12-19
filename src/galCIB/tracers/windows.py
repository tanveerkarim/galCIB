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
- :class:`GalaxySurvey` and :class:`GalaxyWindows`: re-exported from
  :mod:`~galCIB.tracers.surveys` for backward compatibility.
"""

from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..cosmology.grid import CosmologyGrid
from ..numerics.config import enable_x64
from ..numerics.quadrature import simpson_integrate, tail_simpson_weights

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


_SURVEY_REEXPORTS = ("GalaxySurvey", "GalaxyWindows", "galaxy_windows")

__all__ = [
    "mag_alpha_from_s",
    "mag_s_from_alpha",
    "normalize_pz",
    "galaxy_window",
    "magnification_window",
    "cib_window",
    "cib_geometric_window",
    "cmb_lensing_window",
    *_SURVEY_REEXPORTS,
]


def __getattr__(name: str) -> Any:
    """Lazy backward-compatible re-exports after Unit 1 follow-up m4 split."""
    if name in _SURVEY_REEXPORTS:
        from . import surveys

        return getattr(surveys, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose lazy survey re-exports in ``dir(galCIB.tracers.windows)``."""
    return sorted(set(globals()) | set(_SURVEY_REEXPORTS))
