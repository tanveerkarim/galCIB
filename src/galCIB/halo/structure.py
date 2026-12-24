"""Pure-JAX cosmology-only halo structure: sigma(R), Tinker+08 HMF, c(M,z), Tinker+10 bias.

Decouples cosmology-dependent halo structure (:class:`HaloStructure`) from
astrophysical profile parameters (e.g., ELG ``f_exp``, ``tau_exp``,
``lambda_NFW``) so HMC/NUTS sampling never recomputes ``sigma(R)``,
concentration, or halo bias when only profile parameters vary.

Unit & Coordinate Conventions
-----------------------------
All functions respect ``grid.use_little_h``:
- ``use_little_h=False`` (default): ``Mh`` in ``Msun``, ``k`` in comoving
  ``Mpc^-1``, Lagrangian radius ``R_L`` in comoving ``Mpc``, HMF in
  ``Mpc^-3 dex^-1``.
- ``use_little_h=True``: ``Mh`` in ``Msun / h``, ``k`` in comoving ``h Mpc^-1``,
  Lagrangian radius ``R_L`` in comoving ``Mpc / h``, HMF in
  ``h^3 Mpc^-3 dex^-1`` (densities ``rho_crit``, ``mean_density0``, and
  ``mean_cb_density0``, stored in physical ``Msun Mpc^-3``, are converted by
  ``1 / h^2`` so dimensionless ``k * R``, ``sigma(R)``, ``d ln sigma / d ln M``,
  ``nu``, ``c``, and ``b_h`` are strictly ``h``-invariant).

Massive-Neutrino Prescription (Castorina+2014 / Costanzi+2013)
--------------------------------------------------------------
When ``grid.mnu > 0``, massive neutrinos free-stream out of halos on collapse
scales. By default (``use_cb=True``), :func:`lagrangian_radius`,
:func:`sigma_R`, :func:`sigma_R_and_dln_sigma_dlnM`, :func:`peak_height_nu`,
:func:`tinker08_hmf`, :func:`diemer_kravtsov_concentration`, and
:func:`compute_halo_structure` evaluate halo collapse using the CDM+baryon
power spectrum ``grid.pk_cb_grid`` and background density
``grid.mean_cb_density0`` (and ``grid.Ocb_z`` when ``delta_wrt="crit"``),
preserving Tinker+2008 HMF and Tinker+2010 bias universality across
``sum m_nu``. When ``grid.mnu == 0``, CDM+baryon quantities equal total-matter
quantities identically.

Halo Convention Switch (``halo_convention``)
--------------------------------------------
:func:`compute_halo_structure` accepts a single explicit ``halo_convention``
switch so coupled concentration and radius conventions cannot be mixed into an
unphysical hybrid:

- ``"canonical"`` (default): Literature-consistent Diemer & Kravtsov (2015,
  arXiv:1407.4730, Eqs. 1, 9 & Table 3) using comoving Lagrangian peak height
  ``nu = delta_c / sigma(R_L, z)`` and comoving halo radii
  ``R_{Delta,c,com} = (1 + z) R_{Delta,c,phys}`` matching comoving wavenumber
  ``grid.k`` (Asgari, Mead & Heymans 2023, arXiv:2303.08752 §§3.1, 3.5;
  Cooray & Sheth 2002, astro-ph/0206508).
- ``"legacy_dopplercib"``: Reproduces legacy :class:`SatProfile` and
  ``DopplerCIB`` (commit ``5ebdf04``, ``hmf_unfw_bias.py`` lines 41-49, 73-83,
  282-332) for Phase-1 regression parity: evaluates DK15 ``nu`` at physical
  ``R_{Delta,c,phys}`` and omits the ``(1 + z)`` comoving factor on
  ``r_delta``/``r_s``. Emits a ``UserWarning`` when selected. See
  ``docs/LEGACY_PHYSICS_LEDGER.md`` for full provenance and ``C_ell`` impact.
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
from .mass_defs import (
    MassDefinition,
    _format_mass_def,
    _mass_def_delta_crit,
    convert_nfw_concentration,
    halo_radius,
    parse_mass_def,
)

# 13-term Taylor coefficients for the spherical top-hat window function:
#   W(x) = 3 * (sin x - x cos x) / x^3 = sum_{n=0}^inf (-1)^n * 3*(2n+2)/(2n+3)! * x^(2n)
# At |x| = 1.0, the n=12 term is ~7.2e-27 (far below float64 machine epsilon) and
# direct trig evaluation for |x| >= 1.0 avoids higher-order AD cancellation.
_TOPHAT_TAYLOR_COEFFS: tuple[float, ...] = tuple(
    ((-1) ** n) * (3.0 * (2 * n + 2)) / math.factorial(2 * n + 3) for n in range(13)
)
# 13-term Taylor coefficients for x * W'(x) / x^2:
#   x * W'(x) = sum_{n=1}^inf (-1)^n * 3*(2n)*(2n+2)/(2n+3)! * x^(2n)
#             = x^2 * sum_{m=0}^inf (-1)^(m+1) * 3*(2m+2)*(2m+4)/(2m+5)! * x^(2m)
# At |x| = 1.0, the m=12 (n=13) term is ~2.5e-28, giving full float64 precision
# through 3rd-order automatic derivatives across the |x| = 1.0 splice.
_TOPHAT_DLN_TAYLOR_COEFFS: tuple[float, ...] = tuple(
    ((-1) ** (m + 1)) * (3.0 * (2 * m + 2) * (2 * m + 4)) / math.factorial(2 * m + 5)
    for m in range(13)
)
_TOPHAT_SMALL_X_THRESHOLD = 1.0
_TOPHAT_HUGE_X_THRESHOLD = 1e150

# Diemer & Kravtsov (2015, arXiv:1407.4730, Table 3) c_200c(nu, n_k) parameters
_DK15_MEDIAN = (6.58, 1.37, 6.82, 1.42, 1.12, 1.69)
_DK15_MEAN = (7.14, 1.60, 4.10, 0.75, 1.40, 0.67)
_DK15_KAPPA = 0.69

# Tinker et al. (2008, ApJ 688, 709, Table 2) HMF multiplicity parameters
_TINKER08_DELTA_TABLE: tuple[float, ...] = (
    200.0,
    300.0,
    400.0,
    600.0,
    800.0,
    1200.0,
    1600.0,
    2400.0,
    3200.0,
)
_TINKER08_LOG10_DELTA_KNOTS: tuple[float, ...] = tuple(
    math.log10(d) for d in _TINKER08_DELTA_TABLE
)
_TINKER08_A0_TABLE: tuple[float, ...] = (
    0.186,
    0.200,
    0.212,
    0.218,
    0.248,
    0.255,
    0.260,
    0.260,
    0.260,
)
_TINKER08_a0_TABLE: tuple[float, ...] = (
    1.47,
    1.52,
    1.56,
    1.61,
    1.87,
    2.13,
    2.30,
    2.53,
    2.66,
)
_TINKER08_b0_TABLE: tuple[float, ...] = (
    2.57,
    2.25,
    2.05,
    1.87,
    1.59,
    1.51,
    1.46,
    1.44,
    1.41,
)
_TINKER08_c0_TABLE: tuple[float, ...] = (
    1.19,
    1.27,
    1.34,
    1.45,
    1.58,
    1.80,
    1.97,
    2.24,
    2.44,
)


def _build_natural_cubic_spline(
    xs: tuple[float, ...], ys: tuple[float, ...]
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Compute exact natural cubic spline coefficients ``(c3, c2, c1, c0)`` per interval."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    # Interior tridiagonal system for second derivatives M[1..n-2] (M[0]=M[n-1]=0)
    m_int = n - 2
    diag = [2.0 * (h[i] + h[i + 1]) for i in range(m_int)]
    upper = [h[i + 1] for i in range(m_int - 1)]
    lower = [h[i + 1] for i in range(m_int - 1)]
    rhs = [
        6.0 * ((ys[i + 2] - ys[i + 1]) / h[i + 1] - (ys[i + 1] - ys[i]) / h[i])
        for i in range(m_int)
    ]
    # Thomas algorithm (strictly diagonally dominant -> exact and stable)
    for i in range(1, m_int):
        factor = lower[i - 1] / diag[i - 1]
        diag[i] -= factor * upper[i - 1]
        rhs[i] -= factor * rhs[i - 1]
    sol = [0.0] * m_int
    sol[-1] = rhs[-1] / diag[-1]
    for i in range(m_int - 2, -1, -1):
        sol[i] = (rhs[i] - upper[i] * sol[i + 1]) / diag[i]
    M = [0.0, *sol, 0.0]

    c3, c2, c1, c0 = [], [], [], []
    for i in range(n - 1):
        hi = h[i]
        c3.append((M[i + 1] - M[i]) / (6.0 * hi))
        c2.append(0.5 * M[i])
        c1.append((ys[i + 1] - ys[i]) / hi - hi * (2.0 * M[i] + M[i + 1]) / 6.0)
        c0.append(ys[i])
    return tuple(c3), tuple(c2), tuple(c1), tuple(c0)


_TINKER08_SPLINES = {
    "A0": _build_natural_cubic_spline(_TINKER08_LOG10_DELTA_KNOTS, _TINKER08_A0_TABLE),
    "a0": _build_natural_cubic_spline(_TINKER08_LOG10_DELTA_KNOTS, _TINKER08_a0_TABLE),
    "b0": _build_natural_cubic_spline(_TINKER08_LOG10_DELTA_KNOTS, _TINKER08_b0_TABLE),
    "c0": _build_natural_cubic_spline(_TINKER08_LOG10_DELTA_KNOTS, _TINKER08_c0_TABLE),
}

_VALID_DELTA_WRT = ("mean", "crit")
_VALID_NU_DEF = ("lagrangian", "r_delta")
_VALID_HALO_CONVENTIONS = ("canonical", "legacy_dopplercib")


def _validate_positive_finite(name: str, value: float) -> float:
    """Validate that a static scalar parameter is finite and strictly positive."""
    if isinstance(value, bool):
        raise TypeError(
            f"{name} must be finite and strictly positive, got bool {value!r}."
        )
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"{name} must be finite and strictly positive, got {value}."
        )
    return val


def _eval_tinker08_spline(log10_delta: Array, param_name: str) -> Array:
    """Evaluate C^2 natural cubic spline for a Tinker+2008 Table 2 parameter.

    Preserves ``NaN`` in both primal and automatic derivatives without leaking
    ``NaN`` across valid sibling elements in vectorized batches.
    """
    knots = jnp.asarray(_TINKER08_LOG10_DELTA_KNOTS, dtype=jnp.float64)
    c3, c2, c1, c0 = (
        jnp.asarray(c, dtype=jnp.float64) for c in _TINKER08_SPLINES[param_name]
    )
    lo = knots[0]
    hi = knots[-1]
    is_nan = jnp.isnan(log10_delta)
    # Propagate traced NaN via x_nan * x_nan (primal=NaN, grad=2*NaN=NaN) while
    # keeping valid sibling elements finite (x_nan=1.0 -> grad contribution 0.0).
    x_nan = jnp.where(is_nan, log10_delta, 1.0)
    x_clamped = jnp.where(is_nan, x_nan * x_nan, jnp.clip(log10_delta, lo, hi))
    x_search = jnp.where(is_nan, lo, jnp.clip(log10_delta, lo, hi))
    idx = jnp.clip(
        jnp.searchsorted(knots, x_search, side="right") - 1, 0, c0.shape[0] - 1
    )
    dx = x_clamped - knots[idx]
    return ((c3[idx] * dx + c2[idx]) * dx + c1[idx]) * dx + c0[idx]


def tophat_window(rk: ArrayLike) -> Array:
    """Fourier transform of the 3D spherical top-hat window function ``W(rk)``.

    Evaluates ``W(x) = 3 (sin x - x cos x) / x^3`` using:
    - a 13-term Horner Taylor expansion for ``|x| < 1.0``,
    - factored ``3 / x^2 * (sin(x) / x - cos(x))`` for ``1.0 <= |x| < 1e150``
      (preventing premature ``x^3`` overflow at ``|x| >= 5.64e102``), and
    - exact asymptotic ``0.0`` (with finite zero derivatives) for
      ``|x| >= 1e150`` or ``+/-inf`` while preserving ``NaN``.

    Exact to ``float64`` machine precision across ``|x| in [0, inf]`` including
    1st, 2nd, and 3rd-order automatic derivatives.

    Args:
        rk: Dimensionless product ``k * R`` of arbitrary shape.

    Returns:
        Window values ``W(rk)`` of the same shape as ``rk`` [dimensionless],
        with ``W(0) = 1`` and ``W(-x) = W(x)``.
    """
    x = jnp.asarray(rk, dtype=jnp.float64)
    abs_x = jnp.abs(x)
    is_small = abs_x < _TOPHAT_SMALL_X_THRESHOLD
    is_huge = jnp.isinf(x) | (abs_x >= _TOPHAT_HUGE_X_THRESHOLD)

    x_small = jnp.where(is_small, x, 0.0)
    x2 = x_small * x_small
    w_small = jnp.zeros_like(x_small)
    for coeff in reversed(_TOPHAT_TAYLOR_COEFFS):
        w_small = w_small * x2 + coeff

    # Double-jnp.where guard keeps sin(inf) and 1/0 out of both primal and AD.
    # NaN inputs have is_small=False, is_huge=False and propagate NaN cleanly.
    x_large = jnp.where(is_small | is_huge, 1.0, x)
    inv_x = 1.0 / x_large
    w_large = 3.0 * (inv_x * inv_x) * (jnp.sin(x_large) * inv_x - jnp.cos(x_large))

    return jnp.where(is_huge, 0.0, jnp.where(is_small, w_small, w_large))


def dln_tophat_window_dlnx(rk: ArrayLike) -> Array:
    """Logarithmic-argument derivative ``x * dW(x)/dx = dW/d(ln x)`` of top-hat ``W(x)``.

    Evaluates ``x W'(x) = 3 [sin(x) / x - W(x)] = (3 / x) [(1 - 3 / x^2) sin(x) + (3 / x) cos(x)]``
    using:
    - a 13-term Horner Taylor expansion ``x^2 * sum c_m x^(2m)`` for ``|x| < 1.0``,
    - overflow-safe factored trig for ``1.0 <= |x| < 1e150``, and
    - exact asymptotic ``0.0`` (with finite zero derivatives) for
      ``|x| >= 1e150`` or ``+/-inf`` while preserving ``NaN``.

    Exact to ``float64`` machine precision across ``|x| in [0, inf]`` including
    1st, 2nd, and 3rd-order automatic derivatives.

    Args:
        rk: Dimensionless product ``k * R`` of arbitrary shape.

    Returns:
        Values ``rk * W'(rk)`` of the same shape as ``rk`` [dimensionless],
        even in ``rk`` with ``0 * W'(0) = 0``.
    """
    x = jnp.asarray(rk, dtype=jnp.float64)
    abs_x = jnp.abs(x)
    is_small = abs_x < _TOPHAT_SMALL_X_THRESHOLD
    is_huge = jnp.isinf(x) | (abs_x >= _TOPHAT_HUGE_X_THRESHOLD)

    x_small = jnp.where(is_small, x, 0.0)
    x2 = x_small * x_small
    poly = jnp.zeros_like(x_small)
    for coeff in reversed(_TOPHAT_DLN_TAYLOR_COEFFS):
        poly = poly * x2 + coeff
    dw_small = x2 * poly

    x_large = jnp.where(is_small | is_huge, 1.0, x)
    inv_x = 1.0 / x_large
    inv_x2 = inv_x * inv_x
    dw_large = (3.0 * inv_x) * (
        (1.0 - 3.0 * inv_x2) * jnp.sin(x_large) + (3.0 * inv_x) * jnp.cos(x_large)
    )

    return jnp.where(is_huge, 0.0, jnp.where(is_small, dw_small, dw_large))


def lagrangian_radius(grid: CosmologyGrid, *, use_cb: bool = True) -> Array:
    """Compute the comoving Lagrangian halo radius ``R_L(M_h) = (3 M_h / (4 pi rho_0))^(1/3)``.

    Args:
        grid: :class:`CosmologyGrid` supplying ``Mh``, ``mean_cb_density0``,
            ``mean_density0``, and unit convention ``use_little_h``.
        use_cb: If ``True`` (default, Castorina+2014 / Costanzi+2013 massive-
            neutrino prescription), uses CDM+baryon mean density
            ``grid.mean_cb_density0_grid``. If ``False``, uses total matter
            density ``grid.mean_density0_grid``. Identical when
            ``grid.mnu == 0``.

    Returns:
        Comoving Lagrangian radii of shape ``(NMh,)`` in ``Mpc`` (or ``Mpc / h``
        when ``grid.use_little_h=True``).
    """
    rho0 = grid.matter_density0_grid(use_cb=use_cb)
    r3 = 3.0 * grid.Mh / (4.0 * math.pi * rho0)
    return jnp.cbrt(r3)


def r_delta(
    grid: CosmologyGrid,
    delta_h: float = 200.0,
    *,
    comoving_radius: bool = True,
) -> Array:
    """Compute halo overdensity radius ``R_Delta(M_h, z)`` w.r.t. ``rho_crit(z)``.

    Always defines the spherical overdensity relative to the critical density
    ``rho_crit(z)`` (e.g., ``R_200c`` for ``delta_h=200.0``):
    ``R_{Delta,c,phys} = (3 M_h / (4 pi delta_h rho_crit(z)))^(1/3)``.

    Args:
        grid: :class:`CosmologyGrid` supplying ``Mh``, ``z``, and physical
            ``rho_crit``.
        delta_h: Overdensity threshold relative to critical density
            (default ``200.0``). Must be finite and strictly positive.
        comoving_radius: If ``True`` (default, canonical comoving convention
            matching comoving wavenumber ``grid.k``), multiplies by ``(1 + z)``
            to return **comoving** radius ``R_{Delta,c,com}``. If ``False``,
            returns **physical (proper)** radius ``R_{Delta,c,phys}`` (matching
            legacy :class:`SatProfile` and ``DopplerCIB``
            ``hmf_unfw_bias.py:41-49``).

    Returns:
        Halo radii of shape ``(NMh, Nz)`` in comoving (``comoving_radius=True``)
        or physical (``comoving_radius=False``) ``Mpc`` (or ``Mpc / h`` when
        ``grid.use_little_h=True``).

    Raises:
        ValueError: If ``delta_h`` is non-finite or ``<= 0``.
    """
    dh = _validate_positive_finite("delta_h", delta_h)
    rho_c = grid.rho_crit_grid
    r3 = 3.0 * grid.Mh[:, None] / (4.0 * math.pi * dh * rho_c[None, :])
    r_phys = jnp.cbrt(r3)
    if comoving_radius:
        return r_phys * (1.0 + grid.z)[None, :]
    return r_phys


def _weighted_pk_integrand(grid: CosmologyGrid, *, use_cb: bool) -> Array:
    """Pre-weighted ``(1 / (2 pi^2)) * k^3 * P(k, z) * w_lnk`` of shape ``(Nz, Nk)``."""
    prefact = 0.5 / (math.pi * math.pi)
    pk = grid.matter_pk_grid(use_cb=use_cb)
    k_row = grid.k[None, :]
    # Multiply pk * k step-by-step to avoid premature k^3 overflow for extreme k.
    return prefact * (((pk.T * k_row) * k_row) * k_row) * grid.w_lnk[None, :]


def _safe_sqrt_variance(integ: Array) -> Array:
    """Double-``jnp.where`` guarded ``sqrt(integ)`` preserving ``+inf`` and traced ``NaN``."""
    is_finite = jnp.isfinite(integ)
    is_pos_finite = (integ > 0.0) & is_finite
    safe_integ = jnp.where(is_pos_finite, integ, 1.0)
    is_nan = jnp.isnan(integ)
    integ_nan = jnp.where(is_nan, integ, 1.0)
    nan_prop = jnp.where(is_nan, integ_nan * integ_nan, jnp.nan)
    non_pos_or_nonfinite = jnp.where(
        is_finite,
        0.0,
        jnp.where(integ > 0.0, jnp.inf, nan_prop),
    )
    return jnp.where(is_pos_finite, jnp.sqrt(safe_integ), non_pos_or_nonfinite)


def sigma_R(
    radius: ArrayLike,
    grid: CosmologyGrid,
    *,
    use_cb: bool = True,
) -> Array:
    """Compute RMS linear matter fluctuation ``sigma(R, z)`` via Simpson quadrature.

    Evaluates:
    ``sigma^2(R, z) = (1 / (2 pi^2)) int d(ln k) k^3 P(k, z) W^2(k R)``
    using precomputed composite Simpson weights ``grid.w_lnk``.

    Args:
        radius: Smoothing radius array of shape ``(NMh,)`` or ``(NMh, Nz)`` in
            ``Mpc`` (or ``Mpc / h`` matching ``grid.k``).
        grid: :class:`CosmologyGrid` supplying ``k``, ``pk_cb_grid``,
            ``pk_grid``, and ``w_lnk``.
        use_cb: If ``True`` (default, Castorina+2014 / Costanzi+2013 massive-
            neutrino prescription), integrates ``grid.pk_cb_grid`` (``P_cb``).
            If ``False``, integrates total-matter ``grid.pk_grid`` (``P_mm``).
            Identical when ``grid.mnu == 0``.

    Returns:
        RMS matter fluctuation ``sigma(R, z)`` of shape ``(NMh, Nz)``
        [dimensionless]. Non-positive finite variance clamps cleanly to ``0.0``
        with finite zero gradient, while ``NaN`` and ``+inf`` propagate cleanly.

    Raises:
        ValueError: If ``radius`` is not 1D or 2D, or has incompatible ``Nz``.
    """
    rad = jnp.asarray(radius, dtype=jnp.float64)
    if rad.ndim not in (1, 2):
        raise ValueError(f"radius must be 1D or 2D, got shape {rad.shape}.")
    if rad.ndim == 2 and rad.shape[1] != grid.Nz:
        raise ValueError(
            f"2D radius second axis ({rad.shape[1]}) must match grid.Nz ({grid.Nz})."
        )

    weighted_rest = _weighted_pk_integrand(grid, use_cb=use_cb)

    if rad.ndim == 1:
        # 2D contraction avoids materializing an (NMh, Nz, Nk) intermediate.
        wrk = tophat_window(rad[:, None] * grid.k[None, :])
        integ = jnp.einsum("mk,zk->mz", wrk * wrk, weighted_rest)
    else:
        wrk = tophat_window(rad[:, :, None] * grid.k[None, None, :])
        integ = jnp.einsum("mzk,zk->mz", wrk * wrk, weighted_rest)

    return _safe_sqrt_variance(integ)


def sigma_R_and_dln_sigma_dlnM(
    radius: ArrayLike,
    grid: CosmologyGrid,
    *,
    use_cb: bool = True,
) -> tuple[Array, Array]:
    """Compute ``sigma(R, z)`` and exact analytic ``d ln sigma / d ln M`` in pure JAX.

    Avoids finite-difference errors across ``Mh`` (including coarse, non-uniform,
    or boundary mass bins) by differentiating the top-hat window analytically:

    .. math::
        \\frac{d\\ln \\sigma}{d\\ln M} = \\frac{1}{3}\\frac{d\\ln \\sigma}{d\\ln R}
        = \\frac{1}{6\\,\\sigma^2(R, z)}\\frac{d\\sigma^2(R, z)}{d\\ln R}

    where
    ``d(sigma^2)/d(ln R) = (1 / pi^2) int d(ln k) k^3 P(k, z) W(kR) [kR W'(kR)]``.

    Args:
        radius: Smoothing radius array of shape ``(NMh,)`` or ``(NMh, Nz)`` in
            ``Mpc`` (or ``Mpc / h`` matching ``grid.k``).
        grid: :class:`CosmologyGrid`.
        use_cb: If ``True`` (default, Castorina+2014 / Costanzi+2013), uses
            ``grid.pk_cb_grid``; if ``False``, uses ``grid.pk_grid``.

    Returns:
        Tuple ``(sigma, dln_sigma_dlnM)``, each of shape ``(NMh, Nz)``
        [dimensionless]. For physical spectra, ``dln_sigma_dlnM < 0``.

    Raises:
        ValueError: If ``radius`` is not 1D or 2D, or has incompatible ``Nz``.
    """
    rad = jnp.asarray(radius, dtype=jnp.float64)
    if rad.ndim not in (1, 2):
        raise ValueError(f"radius must be 1D or 2D, got shape {rad.shape}.")
    if rad.ndim == 2 and rad.shape[1] != grid.Nz:
        raise ValueError(
            f"2D radius second axis ({rad.shape[1]}) must match grid.Nz ({grid.Nz})."
        )

    weighted_rest = _weighted_pk_integrand(grid, use_cb=use_cb)

    if rad.ndim == 1:
        rk = rad[:, None] * grid.k[None, :]
        wrk = tophat_window(rk)
        dwrk = dln_tophat_window_dlnx(rk)
        sigma2 = jnp.einsum("mk,zk->mz", wrk * wrk, weighted_rest)
        half_dsigma2_dlnR = jnp.einsum("mk,zk->mz", wrk * dwrk, weighted_rest)
    else:
        rk = rad[:, :, None] * grid.k[None, None, :]
        wrk = tophat_window(rk)
        dwrk = dln_tophat_window_dlnx(rk)
        sigma2 = jnp.einsum("mzk,zk->mz", wrk * wrk, weighted_rest)
        half_dsigma2_dlnR = jnp.einsum("mzk,zk->mz", wrk * dwrk, weighted_rest)

    sigma = _safe_sqrt_variance(sigma2)
    is_pos_finite = (sigma2 > 0.0) & jnp.isfinite(sigma2)
    safe_sigma2 = jnp.where(is_pos_finite, sigma2, 1.0)
    is_nan_s2 = jnp.isnan(sigma2)
    s2_nan = jnp.where(is_nan_s2, sigma2, 1.0)
    nan_s2_prop = jnp.where(is_nan_s2, s2_nan * s2_nan, jnp.nan)
    # dln(sigma)/dln(M) = (1/3) * (1/(2*sigma^2)) * (2 * half_dsigma2_dlnR)
    #                   = half_dsigma2_dlnR / (3 * sigma^2)
    dln_sig_dlnM = jnp.where(
        is_pos_finite,
        half_dsigma2_dlnR / (3.0 * safe_sigma2),
        jnp.where(jnp.isfinite(sigma2), 0.0, nan_s2_prop),
    )
    return sigma, dln_sig_dlnM


def peak_height_nu(
    grid: CosmologyGrid,
    radius: ArrayLike | None = None,
    *,
    delta_c: float = 1.686,
    use_cb: bool = True,
) -> Array:
    """Compute linear collapse peak height ``nu(M_h, z) = delta_c / sigma(R, z)``.

    Args:
        grid: :class:`CosmologyGrid`.
        radius: Optional smoothing radius of shape ``(NMh,)`` or ``(NMh, Nz)``.
            If ``None`` (default), uses comoving :func:`lagrangian_radius`.
        delta_c: Spherical collapse critical overdensity (default ``1.686``).
            Must be finite and strictly positive.
        use_cb: If ``True`` (default, Castorina+2014 / Costanzi+2013), uses
            CDM+baryon ``P_cb`` and ``rho_cb,0``. If ``False``, uses total
            matter ``P_mm`` and ``rho_m,0``.

    Returns:
        Peak height ``nu(M_h, z)`` of shape ``(NMh, Nz)`` [dimensionless].

    Raises:
        ValueError: If ``delta_c`` is non-finite or ``<= 0``, or if ``radius``
            has invalid shape.
    """
    dc = _validate_positive_finite("delta_c", delta_c)
    rad = lagrangian_radius(grid, use_cb=use_cb) if radius is None else radius
    sig = sigma_R(rad, grid, use_cb=use_cb)
    return dc / sig


def tinker08_multiplicity(
    sigma: ArrayLike,
    z: ArrayLike,
    *,
    delta_h: float = 200.0,
    delta_wrt: str = "mean",
    Om_z: ArrayLike | None = None,
    _warn_interp: bool = True,
) -> Array:
    """Compute Tinker et al. (2008) halo multiplicity function ``f(sigma, z)``.

    Evaluates Eqs. 3–8 & Table 2 of Tinker et al. (2008, ApJ 688, 709):

    .. math::
        f(\\sigma, z) = A(z)\\left[\\left(\\frac{\\sigma}{b(z)}\\right)^{-a(z)} + 1\\right]
        \\exp\\!\\left(-\\frac{c}{\\sigma^2}\\right)

    with ``A(z) = A_0 (1+z)^{-0.14}``, ``a(z) = a_0 (1+z)^{-0.06}``,
    ``b(z) = b_0 (1+z)^{-\\alpha(\\Delta_m)}``,
    ``\\log_{10}\\alpha(\\Delta_m) = -(0.75 / \\log_{10}(\\Delta_m / 75))^{1.2}``.

    At ``delta_h=200.0, delta_wrt="mean"`` (``200m``), exact Table 2 values
    ``(A_0=0.186, a_0=1.47, b_0=2.57, c_0=1.19)`` are used. For non-200m
    overdensities or ``delta_wrt="crit"`` (``\\Delta_m(z) = \\Delta_h / \\Omega(z)``),
    Table 2 parameters are interpolated via a ``C^2`` natural cubic spline
    (``S''(x_0) = S''(x_{-1}) = 0`` boundary conditions) in ``log10(Delta_m)``
    across ``[200, 3200]`` (clamped at boundaries) and a ``UserWarning`` is
    emitted so the interpolation caveat is explicit. Note that external codes
    using piecewise-linear or not-a-knot splines can differ by ~0.3-1.5% on
    Table 2 parameters between knots near the boundaries, while all knots
    (including ``200m``) match Tinker+2008 Table 2 identically.

    Evaluated in log-space via ``jax.nn.softplus`` (avoiding ``sigma / b``
    overflow and ``inf * 0 = NaN`` at small ``sigma``) to guarantee clean
    1st/2nd/3rd-order forward and reverse automatic derivatives across
    ``sigma in [0, inf]``.

    Args:
        sigma: RMS fluctuation ``sigma(M_h, z)`` of shape ``(NMh, Nz)`` (or any
            shape broadcastable with ``z``) [dimensionless].
        z: Redshift array of shape ``(Nz,)`` (or scalar / broadcastable with
            ``sigma``) [dimensionless].
        delta_h: Overdensity threshold (default ``200.0``). Must be finite and
            strictly positive.
        delta_wrt: Overdensity reference, ``"mean"`` (default, ``200m``) or
            ``"crit"`` (converts via ``Delta_m = delta_h / Om_z``).
        Om_z: Background matter density parameter ``Omega(z)`` (``Ocb_z`` under
            Castorina+2014 or ``Om_z`` for total matter) required when
            ``delta_wrt == "crit"``.
        _warn_interp: If ``True`` (default), emit a ``UserWarning`` when
            interpolating Table 2 parameters (``delta_wrt="crit"`` or
            ``delta_h != 200``) or clamping outside ``[200, 3200]``.

    Returns:
        Multiplicity function ``f(sigma, z)`` broadcast to the shape of
        ``sigma`` and ``z`` [dimensionless].

    Raises:
        ValueError: If ``delta_wrt`` is invalid, ``delta_h`` is non-finite or
            ``<= 0``, or ``Om_z`` is missing when ``delta_wrt == "crit"``.
    """
    dh = _validate_positive_finite("delta_h", delta_h)
    if delta_wrt not in _VALID_DELTA_WRT:
        raise ValueError(
            f"delta_wrt must be one of {_VALID_DELTA_WRT}, got {delta_wrt!r}."
        )

    sig_arr = jnp.asarray(sigma, dtype=jnp.float64)
    z_arr = jnp.asarray(z, dtype=jnp.float64)
    if sig_arr.ndim == 2 and z_arr.ndim == 1 and z_arr.shape[0] == sig_arr.shape[1]:
        z_b = z_arr[None, :]
    else:
        z_b = z_arr

    if delta_wrt == "mean":
        delta_m = jnp.asarray(dh, dtype=jnp.float64)
    else:
        if Om_z is None:
            raise ValueError("Om_z must be provided when delta_wrt='crit'.")
        om_arr = jnp.asarray(Om_z, dtype=jnp.float64)
        if sig_arr.ndim == 2 and om_arr.ndim == 1 and om_arr.shape[0] == sig_arr.shape[1]:
            om_b = om_arr[None, :]
        else:
            om_b = om_arr
        delta_m = dh / om_b

    if _warn_interp:
        is_non_200m = (delta_wrt == "crit") or (dh != 200.0)
        if is_non_200m:
            extra = (
                " converting Delta_c -> Delta_m(z) = delta_h / Omega(z)"
                if delta_wrt == "crit"
                else ""
            )
            warnings.warn(
                f"tinker08_multiplicity(delta_h={dh:g}, delta_wrt={delta_wrt!r}) "
                f"cubic-spline interpolates Tinker+2008 Table 2 parameters (A0, a0, "
                f"b0, c0) in log10(Delta_m) over the calibrated [200, 3200] domain"
                f"{extra}.",
                UserWarning,
                stacklevel=2,
            )
        try:
            dm_min = float(jnp.min(delta_m))
            dm_max = float(jnp.max(delta_m))
            if math.isfinite(dm_min) and math.isfinite(dm_max):
                if dm_min < 200.0 or dm_max > 3200.0:
                    warnings.warn(
                        f"Tinker+2008 Delta_m range [{dm_min:.1f}, {dm_max:.1f}] "
                        "extends outside the calibrated Table 2 domain [200, 3200]; "
                        "Table 2 parameters (A0, a0, b0, c0) are clamped to the "
                        "boundary values (and Delta_m <= 75 yields NaN per Eq. 8).",
                        UserWarning,
                        stacklevel=2,
                    )
        except (
            jax.errors.TracerBoolConversionError,
            jax.errors.ConcretizationTypeError,
        ):
            pass

    # Guard Delta_m > 75 (Tinker+2008 Eq. 8 singularity at Delta_m = 75)
    dm_valid = (delta_m > 75.0) & jnp.isfinite(delta_m)
    dm_safe = jnp.where(dm_valid, delta_m, 200.0)
    log10_dm = jnp.log10(dm_safe)

    A0 = _eval_tinker08_spline(log10_dm, "A0")
    a0 = _eval_tinker08_spline(log10_dm, "a0")
    b0 = _eval_tinker08_spline(log10_dm, "b0")
    c0 = _eval_tinker08_spline(log10_dm, "c0")

    log10_ratio = jnp.log10(dm_safe / 75.0)
    alpha = jnp.power(10.0, -jnp.power(0.75 / log10_ratio, 1.2))

    # Guard 1 + z > 0 for clean AD and NaN propagation
    opz = 1.0 + z_b
    opz_valid = (opz > 0.0) & jnp.isfinite(opz)
    z_safe = jnp.where(opz_valid, z_b, 0.0)
    log_opz = jnp.log1p(z_safe)

    log_A = jnp.log(A0) - 0.14 * log_opz
    A = jnp.exp(log_A)
    a = a0 * jnp.exp(-0.06 * log_opz)
    log_b = jnp.log(b0) - alpha * log_opz
    c = c0

    # For 0 <= sigma <= 1e-10, c / sigma^2 >= 1.19e20 >> 750 so f(sigma, z) and
    # all finite-order derivatives vanish identically to 0.0 in float64 while
    # keeping sigma^6 >= 1e-60 above underflow (eliminates 0 * Inf = NaN in
    # 1st/2nd/3rd-order fwd/rev AD). Separating log(sigma) - log_b also avoids
    # sigma / b overflow for large sigma and large z.
    sig_active = (sig_arr > 1.0e-10) & jnp.isfinite(sig_arr)
    sig_zero_reg = (sig_arr >= 0.0) & (sig_arr <= 1.0e-10)
    sig_safe = jnp.where(sig_active, sig_arr, 1.0)

    log_term = jax.nn.softplus(-a * (jnp.log(sig_safe) - log_b))
    log_f = log_A + log_term - c / (sig_safe * sig_safe)
    f_valid = jnp.exp(log_f)

    # Propagate traced NaN in both primal and AD without leaking into valid siblings.
    sig_is_nan = jnp.isnan(sig_arr)
    sig_nan = jnp.where(sig_is_nan, sig_arr, 1.0)
    sig_nan_prop = jnp.where(sig_is_nan, sig_nan * sig_nan, jnp.nan)

    f_sig = jnp.where(
        sig_active,
        f_valid,
        jnp.where(
            sig_zero_reg,
            0.0,
            jnp.where(jnp.isposinf(sig_arr), A, sig_nan_prop),
        ),
    )

    domain_ok = dm_valid & opz_valid
    # Preserve traced NaN from z or delta_m when domain_ok is False
    z_is_nan = jnp.isnan(z_b)
    dm_is_nan = jnp.isnan(delta_m)
    z_nan = jnp.where(z_is_nan, z_b, 1.0)
    dm_nan = jnp.where(dm_is_nan, delta_m, 1.0)
    domain_nan_prop = jnp.where(
        z_is_nan | dm_is_nan,
        jnp.where(z_is_nan, z_nan * z_nan, 0.0)
        + jnp.where(dm_is_nan, dm_nan * dm_nan, 0.0),
        jnp.nan,
    )
    return jnp.where(domain_ok, f_sig, domain_nan_prop)


def tinker08_hmf(
    grid: CosmologyGrid,
    *,
    delta_h: float = 200.0,
    delta_wrt: str = "mean",
    use_cb: bool = True,
    _warn_interp: bool = True,
) -> Array:
    """Compute pure-JAX Tinker et al. (2008) halo mass function ``d^2 N / (d log10 M_h dV)``.

    Evaluates:

    .. math::
        \\frac{d^2 N}{d\\log_{10} M_h\\, dV}
        = \\ln(10)\\, f(\\sigma, z)\\, \\frac{\\bar{\\rho}_0}{M_h}\\,
          \\left|\\frac{d\\ln \\sigma}{d\\ln M_h}\\right|

    using exact analytic ``d ln sigma / d ln M_h`` from
    :func:`sigma_R_and_dln_sigma_dlnM` and :func:`tinker08_multiplicity`.

    Under the default ``use_cb=True`` (Castorina+2014 / Costanzi+2013
    massive-neutrino prescription), ``R_L``, ``sigma``, ``d ln sigma / d ln M``,
    and the density prefactor ``rho_0`` use CDM+baryon quantities
    (``grid.pk_cb_grid``, ``grid.mean_cb_density0``, and ``grid.Ocb_z`` when
    ``delta_wrt="crit"``). Reduces identically to the total-matter formula when
    ``grid.mnu == 0``.

    Args:
        grid: :class:`CosmologyGrid`.
        delta_h: Overdensity threshold (default ``200.0``).
        delta_wrt: Overdensity reference, ``"mean"`` (default, ``200m``) or
            ``"crit"``.
        use_cb: If ``True`` (default), apply Castorina+2014 / Costanzi+2013
            ``P_cb + rho_cb,0`` prescription; if ``False``, use total matter
            ``P_mm + rho_m,0``.
        _warn_interp: If ``True`` (default), forward interpolation/range
            ``UserWarning`` from :func:`tinker08_multiplicity`.

    Returns:
        Halo mass function ``d^2 N / (d log10 M_h dV)`` of shape ``(NMh, Nz)``
        in ``Mpc^-3 dex^-1`` (when ``grid.use_little_h=False``) or
        ``h^3 Mpc^-3 dex^-1`` (when ``grid.use_little_h=True``).
    """
    r_lag = lagrangian_radius(grid, use_cb=use_cb)
    sig, dln_sig_dlnM = sigma_R_and_dln_sigma_dlnM(r_lag, grid, use_cb=use_cb)

    om_ref = grid.matter_omega_z(use_cb=use_cb) if delta_wrt == "crit" else None
    f_sig = tinker08_multiplicity(
        sig,
        grid.z,
        delta_h=delta_h,
        delta_wrt=delta_wrt,
        Om_z=om_ref,
        _warn_interp=_warn_interp,
    )

    rho0 = grid.matter_density0_grid(use_cb=use_cb)
    neg_slope = -dln_sig_dlnM
    slope = jnp.where(
        neg_slope > 0.0,
        neg_slope,
        jnp.where(jnp.isfinite(neg_slope), 0.0, jnp.nan),
    )
    return math.log(10.0) * f_sig * (rho0 / grid.Mh[:, None]) * slope


def diemer_kravtsov_concentration(
    grid: CosmologyGrid,
    r200: ArrayLike | None = None,
    *,
    delta_h: float = 200.0,
    use_mean: bool = False,
    nu_def: str = "lagrangian",
    nu: ArrayLike | None = None,
    use_cb: bool = True,
    _warn_legacy: bool = True,
) -> Array:
    """Compute halo concentration ``c(M_h, z)`` via Diemer & Kravtsov (2015).

    Evaluates Eq. 9 & Table 3 of Diemer & Kravtsov (2015, arXiv:1407.4730) with
    local power-spectrum slope ``n(k_R, z)`` at ``k_R = 0.69 * 2 pi / R_L``
    (clamped to ``grid.k`` boundaries via ``jnp.interp`` across the 2D
    ``(Nk, Nz)`` ``grid.dlnpk_dlnk`` grid).

    .. note::
        **Peak-height convention (``nu_def``):**
        - ``nu_def="lagrangian"`` (default): Canonical Diemer & Kravtsov (2015)
          definition using Lagrangian peak height ``nu = delta_c / sigma(R_L, z)``.
        - ``nu_def="r_delta"``: Legacy :class:`SatProfile` / ``DopplerCIB``
          (``hmf_unfw_bias.py:73-83, 282-306``) convention evaluating ``nu`` at
          **physical** ``R_{Delta,c,phys}``, which overestimates ``c(M, z)`` by
          up to ~3.1x (emits a ``UserWarning``; see
          ``docs/LEGACY_PHYSICS_LEDGER.md``).

    .. note::
        DK15 Table 3 is calibrated specifically for ``c_200c``
        (``delta_h=200.0``). Do not pair this output with a non-200c radius
        ``R_{Delta,c}`` without an explicit NFW mass-definition conversion.
        Note also that ``grid.dlnpk_dlnk`` stores the CDM+baryon slope
        ``d ln P_cb / d ln k`` (consistent with Castorina+2014 ``use_cb=True``);
        setting ``use_cb=False`` on a massive-neutrino grid still interpolates
        ``grid.dlnpk_dlnk`` for ``n(k_R, z)``.

    Args:
        grid: :class:`CosmologyGrid`.
        r200: Optional **physical** (proper) overdensity radius of shape
            ``(NMh, Nz)`` used only when ``nu_def="r_delta"``. Because
            :func:`r_delta` defaults to comoving radii, callers supplying
            ``r200`` explicitly must pass
            ``r_delta(grid, delta_h=delta_h, comoving_radius=False)``. If
            ``None``, computed via
            ``r_delta(grid, delta_h=delta_h, comoving_radius=False)``.
            Ignored when ``nu_def="lagrangian"``.
        delta_h: Overdensity threshold used when ``r200`` is ``None`` and
            ``nu_def="r_delta"`` (default ``200.0``).
        use_mean: If ``True``, use DK15 mean relation; if ``False`` (default),
            use DK15 median relation.
        nu_def: Peak-height radius convention: ``"lagrangian"`` (default,
            canonical arXiv:1407.4730) or ``"r_delta"`` (legacy ``DopplerCIB``
            / :class:`SatProfile` parity).
        nu: Optional precomputed Lagrangian peak height ``nu(M_h, z)`` of shape
            ``(NMh, Nz)`` used when ``nu_def="lagrangian"`` to avoid
            recomputing :func:`sigma_R`.
        use_cb: If ``True`` (default, Castorina+2014 / Costanzi+2013), uses
            CDM+baryon ``P_cb`` and ``rho_cb,0``. If ``False``, uses total
            matter ``P_mm`` and ``rho_m,0``.
        _warn_legacy: Internal flag (default ``True``) controlling whether
            ``nu_def="r_delta"`` emits a ``UserWarning``; set to ``False`` by
            :func:`compute_halo_structure` to avoid duplicate warnings.

    Returns:
        Halo concentration ``c_200c(M_h, z)`` of shape ``(NMh, Nz)``
        [dimensionless].

    Raises:
        ValueError: If ``nu_def`` is not ``"lagrangian"`` or ``"r_delta"``, if
            ``nu`` is passed with ``nu_def="r_delta"`` or together with
            ``r200``, or if ``delta_h`` is invalid when ``r200 is None`` and
            ``nu_def="r_delta"``.
    """
    if nu_def not in _VALID_NU_DEF:
        raise ValueError(
            f"nu_def must be one of {_VALID_NU_DEF}, got {nu_def!r}."
        )
    if nu is not None and r200 is not None:
        raise ValueError("Pass at most one of 'nu' and 'r200'.")
    if nu is not None and nu_def != "lagrangian":
        raise ValueError("Precomputed 'nu' is only valid when nu_def='lagrangian'.")

    if nu_def == "lagrangian":
        nu_val = (
            peak_height_nu(grid, use_cb=use_cb)
            if nu is None
            else jnp.asarray(nu, dtype=jnp.float64)
        )
    else:
        rad_delta = (
            r_delta(grid, delta_h=delta_h, comoving_radius=False)
            if r200 is None
            else r200
        )
        if _warn_legacy:
            warnings.warn(
                "diemer_kravtsov_concentration(..., nu_def='r_delta') uses the "
                "legacy DopplerCIB Eulerian radius convention (physical "
                "R_{Delta,c,phys} inside sigma(R)), inflating c(M, z) by up to "
                "~3.1x. Pass nu_def='lagrangian' for canonical DK15 (see "
                "docs/LEGACY_PHYSICS_LEDGER.md).",
                UserWarning,
                stacklevel=2,
            )
        nu_val = peak_height_nu(grid, radius=rad_delta, use_cb=use_cb)

    r_lag = lagrangian_radius(grid, use_cb=use_cb)
    k_r = _DK15_KAPPA * (2.0 * math.pi) / r_lag
    if grid.dlnpk_dlnk.ndim == 2:
        n_k = jax.vmap(
            lambda dlnp: jnp.interp(k_r, grid.k, dlnp), in_axes=1, out_axes=1
        )(grid.dlnpk_dlnk)
    else:
        n_k = jnp.interp(k_r, grid.k, grid.dlnpk_dlnk)[:, None]

    phi0, phi1, eta0, eta1, alpha, beta = _DK15_MEAN if use_mean else _DK15_MEDIAN
    c_min = phi0 + phi1 * n_k
    nu_min = eta0 + eta1 * n_k
    ratio = nu_val / nu_min
    return 0.5 * c_min * (ratio ** (-alpha) + ratio**beta)


def tinker10_bias(
    nu: ArrayLike,
    *,
    delta_h: float | ArrayLike = 200.0,
    delta_wrt: str = "mean",
    Om_z: ArrayLike | None = None,
    delta_c: float = 1.686,
) -> Array:
    """Compute Tinker et al. (2010) large-scale halo bias ``b(nu)``.

    Matches :meth:`SatProfile._compute_bnu` and Tinker+2010 Eq. 6 & Table 2
    (``200m`` default). Uses the overflow-free identity
    ``nu^a / (nu^a + delta_c^a) = sigmoid(a * ln(nu / delta_c))`` and guards
    ``log10(delta) == 0`` for clean autodiff across extreme regimes.

    Args:
        nu: Peak height array of shape ``(NMh, Nz)`` (or arbitrary shape)
            [dimensionless], strictly positive.
        delta_h: Halo overdensity (default ``200.0``). Accepts a positive
            finite scalar or an array broadcastable with ``nu`` / ``Om_z``
            (e.g., redshift-dependent ``Delta_{vir,c}(z)`` of shape ``(Nz,)``).
        delta_wrt: Overdensity reference, ``"mean"`` (default, ``200m``) or
            ``"crit"`` (converts via ``delta = delta_h / Om_z``).
        Om_z: Background matter density parameter ``Omega(z)`` of shape ``(Nz,)``
            required when ``delta_wrt == "crit"``.
        delta_c: Collapse threshold (default ``1.686``). Must be finite and
            strictly positive.

    Returns:
        Halo bias ``b(nu)`` with the broadcast shape of ``(nu, delta_h, Om_z)``
        [dimensionless]. Invalid ``delta <= 0`` or non-finite entries return
        ``NaN``.

    Raises:
        TypeError: If ``delta_h`` has boolean type/dtype.
        ValueError: If ``delta_wrt`` is invalid, ``delta_h`` or ``delta_c`` is
            non-finite or ``<= 0``, or ``Om_z`` is missing when
            ``delta_wrt == "crit"``.
    """
    dc = _validate_positive_finite("delta_c", delta_c)
    if isinstance(delta_h, (bool, int, float)):
        dh_arr = jnp.asarray(
            _validate_positive_finite("delta_h", delta_h), dtype=jnp.float64
        )
    else:
        raw_untyped = jnp.asarray(delta_h)
        if jnp.issubdtype(raw_untyped.dtype, jnp.bool_):
            raise TypeError(
                f"delta_h must be numeric, got boolean dtype {raw_untyped.dtype}."
            )
        raw_dh = raw_untyped.astype(jnp.float64)
        if raw_dh.ndim == 0:
            try:
                dh_val = float(raw_dh)
            except (
                jax.errors.TracerArrayConversionError,
                jax.errors.ConcretizationTypeError,
            ):
                dh_arr = raw_dh
            else:
                dh_arr = jnp.asarray(
                    _validate_positive_finite("delta_h", dh_val),
                    dtype=jnp.float64,
                )
        else:
            try:
                raw_np = np.asarray(jax.device_get(raw_dh), dtype=np.float64)
                if not bool(np.all(np.isfinite(raw_np) & (raw_np > 0.0))):
                    raise ValueError(
                        "delta_h entries must be finite and strictly positive."
                    )
            except (
                jax.errors.TracerArrayConversionError,
                jax.errors.ConcretizationTypeError,
            ):
                pass
            dh_arr = raw_dh

    if delta_wrt == "mean":
        delta = dh_arr
    elif delta_wrt == "crit":
        if Om_z is None:
            raise ValueError("Om_z must be provided when delta_wrt='crit'.")
        om = jnp.asarray(Om_z, dtype=jnp.float64)
        delta = dh_arr / om
    else:
        raise ValueError(
            f"delta_wrt must be one of {_VALID_DELTA_WRT}, got {delta_wrt!r}."
        )

    nu_arr = jnp.asarray(nu, dtype=jnp.float64)
    delta_ok = (delta > 0.0) & jnp.isfinite(delta)
    delta_safe = jnp.where(delta_ok, delta, 200.0)
    y = jnp.log10(delta_safe)
    # Guard y == 0 (delta == 1) so 4/y never produces NaN gradients w.r.t. Om_z.
    y_nonzero = y != 0.0
    y_safe = jnp.where(y_nonzero, y, 1.0)
    exp_term = jnp.where(y_nonzero, jnp.exp(-((4.0 / y_safe) ** 4)), 0.0)

    A = 1.0 + 0.24 * y * exp_term
    a = 0.44 * y - 0.88
    B = 0.183
    b_exp = 1.5
    C = 0.019 + 0.107 * y + 0.19 * exp_term
    c_exp = 2.4

    # Double-jnp.where guard on nu > 0; sigmoid(a * ln(nu / dc)) eliminates
    # inf/inf = NaN at large nu and at nu -> 0 when delta < 100 (a < 0).
    nu_pos_finite = (nu_arr > 0.0) & jnp.isfinite(nu_arr)
    nu_safe = jnp.where(nu_pos_finite, nu_arr, dc)
    frac_term = jax.nn.sigmoid(a * jnp.log(nu_safe / dc))
    b_valid = (
        1.0
        - A * frac_term
        + B * (nu_safe**b_exp)
        + C * (nu_safe**c_exp)
    )
    # Exact boundary behavior: nu == 0 -> 1 - A * 1_{a < 0} - (A/2) * 1_{a == 0};
    # nu == +inf -> +inf; nu < 0 or NaN -> NaN.
    b_zero = jnp.where(a > 0.0, 1.0, jnp.where(a < 0.0, 1.0 - A, 1.0 - 0.5 * A))
    b_out = jnp.where(
        nu_pos_finite,
        b_valid,
        jnp.where(
            nu_arr == 0.0,
            b_zero,
            jnp.where(jnp.isposinf(nu_arr), jnp.inf, jnp.nan),
        ),
    )
    return jnp.where(delta_ok, b_out, jnp.nan)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HaloStructure:
    """Immutable JAX pytree caching cosmology-only halo structure quantities.

    Under ``halo_convention="canonical"``, ``r_delta``, ``c``, ``r_s = r_delta / c``,
    and ``b_h`` are all harmonized on the same spherical-overdensity definition
    :attr:`mass_def` (default ``"200m"``, matching Tinker+2008 HMF and
    Tinker+2010 bias). Under ``halo_convention="legacy_dopplercib"``, ``r_delta``
    and DK15 ``c_200c`` remain on proper ``R_{Delta,c,phys}`` for legacy
    :class:`SatProfile` / ``DopplerCIB`` parity.

    Attributes:
        r_delta: Overdensity radius ``R_{mass_def}(M_h, z)``, shape ``(NMh, Nz)``
            in comoving (``halo_convention="canonical"``) or physical
            (``halo_convention="legacy_dopplercib"``) ``Mpc`` (or ``Mpc / h``).
        c: Halo concentration ``c_{mass_def}(M_h, z)``, shape ``(NMh, Nz)``
            [dimensionless].
        r_s: Characteristic NFW scale radius ``r_s = r_delta / c``, shape
            ``(NMh, Nz)`` [same length convention as ``r_delta``].
        nu: Comoving Lagrangian peak height ``nu(M_h, z) = delta_c / sigma(R_L, z)``,
            shape ``(NMh, Nz)`` [dimensionless].
        b_h: Large-scale halo bias ``b(M_h, z)`` (Tinker+2010 by default, or
            user-supplied custom override), shape ``(NMh, Nz)`` [dimensionless].
            Defined with respect to CDM+baryons (``b_cb``, paired with
            ``grid.pk_cb_grid``) when ``use_cb=True`` (default, Castorina+2014 /
            Costanzi+2013), or with respect to total matter (``b_mm``, paired
            with ``grid.pk_grid``) when ``use_cb=False``.
        delta_h: Overdensity threshold (static metadata, default ``200.0``;
            ``None`` for ``mass_def="vir"``).
        delta_wrt: Bias overdensity reference ``"mean"`` or ``"crit"`` (static;
            ``"crit"`` for ``mass_def="vir"``).
        use_mean_concentration: DK15 mean vs. median flag (static).
        halo_convention: ``"canonical"`` (default) or ``"legacy_dopplercib"``
            (static).
        use_cb: Whether ``nu``, ``c``, and ``b_h`` were evaluated with respect
            to CDM+baryons (``True``, default: ``b_cb`` paired with ``P_cb``)
            or total matter (``False``: ``b_mm`` paired with ``P_mm``) (static).
        mass_def: Canonical mass-definition string (e.g., ``"200m"``, ``"200c"``,
            ``"500c"``, ``"vir"``; static aux).
    """

    r_delta: Array
    c: Array
    r_s: Array
    nu: Array
    b_h: Array
    delta_h: float | None = None
    delta_wrt: str | None = None
    use_mean_concentration: bool = False
    halo_convention: str = "canonical"
    use_cb: bool = True
    mass_def: str | None = None

    def __post_init__(self) -> None:
        if self.halo_convention not in _VALID_HALO_CONVENTIONS:
            raise ValueError(
                f"halo_convention must be one of {_VALID_HALO_CONVENTIONS}, "
                f"got {self.halo_convention!r}."
            )
        if self.mass_def is None:
            dh = (
                200.0
                if self.delta_h is None
                else _validate_positive_finite("delta_h", self.delta_h)
            )
            dw = "mean" if self.delta_wrt is None else self.delta_wrt
            if dw not in _VALID_DELTA_WRT:
                raise ValueError(
                    f"delta_wrt must be one of {_VALID_DELTA_WRT}, got {dw!r}."
                )
            md_name = _format_mass_def(dh, dw)
        else:
            md = parse_mass_def(self.mass_def)
            if md.kind == "vir":
                if self.halo_convention == "legacy_dopplercib":
                    raise ValueError(
                        "halo_convention='legacy_dopplercib' does not support "
                        "mass_def='vir'."
                    )
                if self.delta_h is not None:
                    raise ValueError(
                        f"mass_def='vir' is incompatible with delta_h={self.delta_h!r}."
                    )
                if self.delta_wrt is not None and self.delta_wrt != "crit":
                    raise ValueError(
                        f"mass_def='vir' requires delta_wrt='crit' or None, "
                        f"got {self.delta_wrt!r}."
                    )
                dh = None
                dw = "crit"
                md_name = "vir"
            else:
                assert md.delta is not None
                if self.delta_h is not None:
                    dh_in = _validate_positive_finite("delta_h", self.delta_h)
                    if dh_in != md.delta:
                        raise ValueError(
                            f"mass_def={md.name!r} conflicts with delta_h={self.delta_h!r}."
                        )
                if self.delta_wrt is not None and self.delta_wrt != md.kind:
                    raise ValueError(
                        f"mass_def={md.name!r} conflicts with delta_wrt={self.delta_wrt!r}."
                    )
                dh = md.delta
                dw = md.kind
                md_name = md.name
        object.__setattr__(self, "delta_h", dh)
        object.__setattr__(self, "delta_wrt", dw)
        object.__setattr__(self, "mass_def", md_name)
        object.__setattr__(
            self, "use_mean_concentration", bool(self.use_mean_concentration)
        )
        object.__setattr__(self, "use_cb", bool(self.use_cb))

    def tree_flatten(
        self,
    ) -> tuple[
        tuple[Array, ...],
        tuple[float | None, str | None, bool, str, bool, str | None],
    ]:
        children = (self.r_delta, self.c, self.r_s, self.nu, self.b_h)
        aux = (
            self.delta_h,
            self.delta_wrt,
            self.use_mean_concentration,
            self.halo_convention,
            self.use_cb,
            self.mass_def,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[float | None, str | None, bool, str, bool, str | None],
        children: tuple[Array, ...],
    ) -> "HaloStructure":
        delta_h, delta_wrt, use_mean, halo_convention, use_cb, mass_def = aux_data
        return cls(
            *children,
            delta_h=delta_h,
            delta_wrt=delta_wrt,
            use_mean_concentration=use_mean,
            halo_convention=halo_convention,
            use_cb=use_cb,
            mass_def=mass_def,
        )

    @classmethod
    def from_cosmology_grid(
        cls,
        grid: CosmologyGrid,
        *,
        mass_def: str | MassDefinition | None = None,
        delta_h: float | None = None,
        delta_wrt: str | None = None,
        use_mean_concentration: bool = False,
        halo_convention: str = "canonical",
        use_cb: bool = True,
        b_h: ArrayLike | None = None,
    ) -> "HaloStructure":
        """Compute and cache :class:`HaloStructure` from a :class:`CosmologyGrid`."""
        return compute_halo_structure(
            grid,
            mass_def=mass_def,
            delta_h=delta_h,
            delta_wrt=delta_wrt,
            use_mean_concentration=use_mean_concentration,
            halo_convention=halo_convention,
            use_cb=use_cb,
            b_h=b_h,
        )


def _validate_custom_bh(b_h: ArrayLike, grid: CosmologyGrid) -> Array:
    """Validate optional user-supplied custom ``b_h`` array shape, dtype, and finiteness."""
    raw = jnp.asarray(b_h)
    if jnp.issubdtype(raw.dtype, jnp.bool_):
        raise TypeError(
            f"Custom b_h override must be numeric, got boolean dtype {raw.dtype}."
        )
    b_h_arr = raw.astype(jnp.float64)
    exp_shape = (grid.NMh, grid.Nz)
    if b_h_arr.shape != exp_shape:
        raise ValueError(
            f"Custom b_h override expected shape {exp_shape}, got {b_h_arr.shape}."
        )
    try:
        raw_np = np.asarray(jax.device_get(b_h_arr), dtype=np.float64)
        if not bool(np.all(np.isfinite(raw_np))):
            raise ValueError(
                "Custom b_h override must be finite (contains NaN or Inf)."
            )
    except (
        jax.errors.TracerArrayConversionError,
        jax.errors.ConcretizationTypeError,
    ):
        pass
    return b_h_arr


def compute_halo_structure(
    grid: CosmologyGrid,
    *,
    mass_def: str | MassDefinition | None = None,
    delta_h: float | None = None,
    delta_wrt: str | None = None,
    use_mean_concentration: bool = False,
    halo_convention: str = "canonical",
    use_cb: bool = True,
    b_h: ArrayLike | None = None,
) -> HaloStructure:
    """Compute cosmology-only halo structure (:class:`HaloStructure`) in pure JAX.

    Pure functional (no global JAX config mutation) and fully compatible with
    ``jax.jit``, ``jax.vmap``, and Phase-2 differentiation w.r.t. cosmological
    arrays stored in ``grid``. When wrapping with ``jax.jit``, pass
    ``static_argnames=("mass_def", "delta_h", "delta_wrt",
    "use_mean_concentration", "halo_convention", "use_cb")`` if varying those
    keyword flags.

    Under ``halo_convention="canonical"`` (default), ``mass_def`` defaults to
    ``"200m"`` and uses Option A (1-step CCL-style conversion): Diemer &
    Kravtsov (2015) ``c_200c`` is evaluated at ``nu(R_L(M_{mdef}))`` and
    converted to ``mass_def`` via :func:`convert_nfw_concentration`, ensuring
    ``HMF``, ``b_h``, ``R_{mdef}``, ``c_{mdef}``, and
    ``r_s = R_{mdef} / c_{mdef}`` are all self-consistent on the same
    overdensity definition (supporting ``"200m"``, ``"200c"``, ``"500c"``,
    ``"vir"``, and general ``"<N>m"`` / ``"<N>c"``).

    Args:
        grid: :class:`CosmologyGrid`.
        mass_def: Canonical mass definition (e.g., ``"200m"``, ``"200c"``,
            ``"500c"``, ``"vir"``). Mutually exclusive with ``delta_h`` /
            ``delta_wrt``. Defaults to ``"200m"`` when all three are ``None``.
        delta_h: Overdensity threshold (default ``200.0`` when ``mass_def`` is
            ``None``). Must be finite and strictly positive.
        delta_wrt: Overdensity reference (``"mean"`` or ``"crit"``, default
            ``"mean"`` when ``mass_def`` is ``None``).
        use_mean_concentration: Use DK15 mean relation if ``True``, median if
            ``False`` (default).
        halo_convention: Coupled concentration + radius convention:
            - ``"canonical"`` (default): Lagrangian ``nu(R_L)`` in DK15
              (arXiv:1407.4730), comoving ``R_{mdef}``, and exact HK03
              ``c_{200c} -> c_{mdef}`` conversion.
            - ``"legacy_dopplercib"``: Legacy :class:`SatProfile` / ``DopplerCIB``
              (commit ``5ebdf04``, ``hmf_unfw_bias.py``) parity using Eulerian
              ``nu(R_{200c,phys})`` and physical ``r_delta`` (emits a
              ``UserWarning``; see ``docs/LEGACY_PHYSICS_LEDGER.md``).
        use_cb: If ``True`` (default, Castorina+2014 / Costanzi+2013 massive-
            neutrino prescription), evaluates ``R_L``, ``sigma(R)``, ``nu``,
            DK15 ``c``, ``"mean"`` overdensity ``Delta_c(z)``, and ``b_h``
            using CDM+baryon quantities (``pk_cb_grid``, ``mean_cb_density0``,
            ``Ocb_z``). Identical to ``use_cb=False`` when ``grid.mnu == 0``.
        b_h: Optional user-supplied custom halo bias array of shape
            ``(grid.NMh, grid.Nz)`` [dimensionless]. When provided, bypasses
            :func:`tinker10_bias` and stores the validated array directly on
            :class:`HaloStructure`.

    Returns:
        :class:`HaloStructure` pytree containing ``(r_delta, c, r_s, nu, b_h)``.

    Raises:
        ValueError: If both ``mass_def`` and ``delta_h``/``delta_wrt`` are
            passed, if any flag/value is invalid, if ``b_h`` has wrong shape,
            if ``mass_def="vir"`` with ``halo_convention="legacy_dopplercib"``,
            or if ``mass_def="vir"`` on a non-flat cosmology grid.
    """
    if halo_convention not in _VALID_HALO_CONVENTIONS:
        raise ValueError(
            f"halo_convention must be one of {_VALID_HALO_CONVENTIONS}, "
            f"got {halo_convention!r}."
        )
    if mass_def is not None and (delta_h is not None or delta_wrt is not None):
        raise ValueError(
            "Pass either 'mass_def' or ('delta_h'/'delta_wrt'), not both."
        )
    if mass_def is not None:
        mdef = parse_mass_def(mass_def)
    else:
        dh = _validate_positive_finite(
            "delta_h", 200.0 if delta_h is None else delta_h
        )
        dw = "mean" if delta_wrt is None else delta_wrt
        if dw not in _VALID_DELTA_WRT:
            raise ValueError(
                f"delta_wrt must be one of {_VALID_DELTA_WRT}, got {dw!r}."
            )
        mdef = parse_mass_def(_format_mass_def(dh, dw))

    is_legacy = halo_convention == "legacy_dopplercib"
    if is_legacy:
        if mdef.kind == "vir":
            raise ValueError(
                "halo_convention='legacy_dopplercib' does not support mass_def='vir'."
            )
        assert mdef.delta is not None
        dh_leg = mdef.delta
        extra_delta = (
            f" Additionally, delta_h={dh_leg:g} != 200 pairs R_{{Delta,c}} with "
            f"unconverted DK15 c_200c."
            if dh_leg != 200.0
            else ""
        )
        warnings.warn(
            "Using halo_convention='legacy_dopplercib' (Eulerian nu(R_200c_phys) "
            "in DK15 and physical r_delta/r_s without (1+z), matching legacy "
            "SatProfile / DopplerCIB commit 5ebdf04). This shrinks r_s by ~5x at "
            "z=1 and is intended strictly for legacy regression parity; use "
            "halo_convention='canonical' for science runs (see "
            f"docs/LEGACY_PHYSICS_LEDGER.md).{extra_delta}",
            UserWarning,
            stacklevel=2,
        )

        r200 = r_delta(grid, delta_h=dh_leg, comoving_radius=False)
        nu = peak_height_nu(grid, use_cb=use_cb)
        c = diemer_kravtsov_concentration(
            grid,
            r200=r200,
            delta_h=dh_leg,
            use_mean=use_mean_concentration,
            nu_def="r_delta",
            nu=None,
            use_cb=use_cb,
            _warn_legacy=False,
        )
        rs = r200 / c
        if b_h is not None:
            b_h_arr = _validate_custom_bh(b_h, grid)
        else:
            om_ref = (
                grid.matter_omega_z(use_cb=use_cb)
                if mdef.kind == "crit"
                else None
            )
            b_h_arr = tinker10_bias(
                nu,
                delta_h=dh_leg,
                delta_wrt=mdef.kind,
                Om_z=om_ref,
            )
        return HaloStructure(
            r_delta=r200,
            c=c,
            r_s=rs,
            nu=nu,
            b_h=b_h_arr,
            delta_h=dh_leg,
            delta_wrt=mdef.kind,
            use_mean_concentration=bool(use_mean_concentration),
            halo_convention="legacy_dopplercib",
            use_cb=bool(use_cb),
            mass_def=mdef.name,
        )

    # Canonical harmonized path (Option A: 1-step CCL-style conversion from DK15 c_200c).
    nu = peak_height_nu(grid, use_cb=use_cb)
    c_200c = diemer_kravtsov_concentration(
        grid,
        use_mean=use_mean_concentration,
        nu_def="lagrangian",
        nu=nu,
        use_cb=use_cb,
        _warn_legacy=False,
    )
    r_del = halo_radius(grid, mdef, comoving_radius=True, use_cb=use_cb)
    delta_c_target = (
        None
        if mdef.name == "200c"
        else _mass_def_delta_crit(grid, mdef, use_cb=use_cb)
    )
    if mdef.name == "200c":
        c = c_200c
    else:
        assert delta_c_target is not None
        c = convert_nfw_concentration(
            c_200c, (delta_c_target / 200.0)[None, :]
        )
    rs = r_del / c

    if b_h is not None:
        b_h_arr = _validate_custom_bh(b_h, grid)
    elif mdef.kind == "mean":
        assert mdef.delta is not None
        b_h_arr = tinker10_bias(nu, delta_h=mdef.delta, delta_wrt="mean")
    elif mdef.kind == "crit":
        assert mdef.delta is not None
        b_h_arr = tinker10_bias(
            nu,
            delta_h=mdef.delta,
            delta_wrt="crit",
            Om_z=grid.matter_omega_z(use_cb=use_cb),
        )
    else:
        # BN98 Delta_vir,c(z) uses total Om_z (expansion history); dividing by
        # Ocb_z under use_cb=True gives Delta_vir,cb(z) = rho_vir / rho_cb(z).
        assert delta_c_target is not None
        b_h_arr = tinker10_bias(
            nu,
            delta_h=delta_c_target,
            delta_wrt="crit",
            Om_z=grid.matter_omega_z(use_cb=use_cb),
        )

    return HaloStructure(
        r_delta=r_del,
        c=c,
        r_s=rs,
        nu=nu,
        b_h=b_h_arr,
        delta_h=mdef.delta,
        delta_wrt="crit" if mdef.kind == "vir" else mdef.kind,
        use_mean_concentration=bool(use_mean_concentration),
        halo_convention="canonical",
        use_cb=bool(use_cb),
        mass_def=mdef.name,
    )
