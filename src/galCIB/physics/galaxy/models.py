"""Pure-JAX Halo Occupation Distribution (HOD) models and self-describing registry.

Implements differentiable, ``float64``-accurate central and satellite mean
occupation functions, the :class:`HODOccupation` pytree container (with exact
1-halo pair moments under both strict conformity and independent occupations),
the :class:`HODObject` user-extensible HOD container (requiring explicit
``strict_conformity: bool``), and the self-describing :data:`HOD_REGISTRY`:

- ``"DESI-ELG"``: Modified High Mass Quenched (mHMQ, Rocher+2023
  ``arXiv:2306.06319`` Eq. 3.4) centrals + power-law satellites (Eq. 3.5),
  defaulting to **strict central-satellite conformity**
  (``strict_conformity=True``). Default HOD parameters follow Rocher+2023
  Table 6 (modified profile) converted from ``Msun / h`` to ``Msun``
  (``use_little_h=False`` at Rocher+2023 Table 8 ``h = 0.6736``,
  ``+0.1716 dex``), with initial fixed ``Ac = 0.1`` and unrescaled conditional
  ``As = 0.41``. Survey angular density matching is decoupled from the pure HOD
  model and applied via :func:`normalize_occupation_to_dndz` (planned to be
  wired automatically with survey ``dndz`` in Milestone 3 ``GalaxyTracer``).
- ``"GHOD"``: Gaussian central HOD (Rocher+2023 Eq. 3.1) + power-law satellites
  (Eq. 3.5), defaulting to ``strict_conformity=False`` with Rocher+2023 Table 2
  central parameters converted to ``Msun`` (initial fixed ``Ac = 1.0``) and
  nominal positive satellite slope ``alpha_sat = 0.81``.
- ``"Zheng05"``: Error-function central occupation in natural log
  (Yan+2023 ``arXiv:2310.10848`` Eq. 2.11) + power-law satellites conditioned on
  central presence (``strict_conformity=True`` default) with optional redshift
  evolution slopes ``mup_Mmin`` and ``mup_M1`` (fixed to ``0.0`` by default).

Mass unit conventions
---------------------
All HOD mass parameters are parameterized in ``log10(M)`` [dex] and share the
halo-mass unit convention of the supplied :class:`CosmologyGrid` (``Msun`` when
``grid.use_little_h=False``, ``Msun / h`` when ``grid.use_little_h=True``).
Central and satellite occupations ``<N_cen>`` and ``<N_sat>`` are strictly
**dimensionless** (galaxies per halo).

.. warning::
   Built-in :class:`ModelSpec` defaults — including auto-filled ``fixed=True``
   parameters such as ``log10M1`` — are expressed in physical ``Msun``
   (``use_little_h=False``). When evaluating on a
   ``CosmologyGrid(use_little_h=True)`` grid, explicitly pass **all** mass
   parameters (including ``log10M1``) in ``Msun / h``; default-filling
   physical-unit mass parameters on a little-h grid emits a ``UserWarning``.

Non-negative ``alpha_sat`` default & legacy opt-in
--------------------------------------------------
By default (``allow_negative_alpha=False``), ``nsat_elg`` and ``nsat_zheng05``
require ``alpha_sat >= 0.0`` (raising ``ValueError`` on concrete negative
inputs and returning ``NaN`` under ``jax.jit`` tracing), because negative
``alpha_sat`` creates an integrable ``(M - M_0)^alpha`` singularity at
``M -> M_0^+`` that degrades fixed-grid Simpson quadrature and flips the sign
of fixed-grid ``jax.grad`` w.r.t. ``log10M0``. Passing
``allow_negative_alpha=True`` emits a ``UserWarning`` and permits
``-1.0 < alpha_sat < 0.0`` for pinned pre-JAX legacy parity vectors (``-0.1983``) and
Rocher+2023 Table 2 (``-0.26`` / ``-0.31``) parity while still forbidding the
non-integrable ``alpha_sat <= -1.0`` regime.

Note:
    :class:`ModelSpec` parameter ``bounds`` are advisory prior/sampling boxes
    enforced by :meth:`ModelSpec.validate` (not automatically checked during
    unconstrained ``evaluate_hod`` calls, though concrete domain checks
    enforce ``sigmaM > 0``, ``sigma_lnM > 0``, ``Ac >= 0``, ``As >= 0``,
    finiteness, and the ``alpha_sat`` lower bound).

Recommended halo-mass grid resolution
-------------------------------------
For accurate fixed-grid Simpson quadrature and smooth ``jax.grad`` of steep
mHMQ central edges (characteristic width ``sigmaM / max(1, |gamma|)``;
``~0.055 dex`` at ``DESI-ELG`` defaults), use ``dlog10Mh <= 0.05 dex`` (e.g.,
``>= 161`` nodes over ``[7, 15]`` or ``>= 111`` nodes over ``[10, 15.5]``).
Coarser grids (such as ``np.logspace(7, 15, 100)`` with ``0.081 dex``) emit a
concrete ``UserWarning``. Note also that for ``0 <= alpha_sat < 1`` *without*
conformity (such as the default ``GHOD`` with ``alpha_sat = 0.81``), fixed-grid
``d/dlog10M0`` has a cusp near mass grid nodes (whereas strict-conformity
``DESI-ELG`` suppresses the kink because ``N_cen(M_0) ~ 1e-15``).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import math
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ...cosmology.grid import CosmologyGrid
from ...params.registry import ModelRegistry
from ...params.spec import ModelSpec, ParamSpec

_LN10: float = math.log(10.0)
_SQRT2: float = math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)

# Rocher+2023 Table 8 baseline h = 0.6736 used to convert Rocher+2023 Table 2
# and Table 6 masses (Msun/h) into physical Msun (+0.1716 dex) for use_little_h=False.
_ROCHER23_H: float = 0.6736
_ROCHER23_LOG10_H_SHIFT: float = -math.log10(_ROCHER23_H)

# Safe float64 saturation thresholds for higher-order AD (eliminates 0*inf=NaN):
# - exp(-0.5 * 40^2) = exp(-800) == 0.0 in IEEE float64 (XLA CPU flushes
#   subnormals < 2.225e-308 to 0.0 slightly earlier, around |u| ~ 37.6)
# - erfc(30) == 0.0 and erfc(-30) == 2.0 in IEEE float64
# - exp(-ln(10) * 40) = 1e-40 << eps_float64 so 1 - 10^(-delta) == 1.0
_GAUSS_SAT_U: float = 40.0
_ERFC_SAT_Z: float = 30.0
_NSAT_LARGE_DELTA: float = 40.0
_EXP_UNDERFLOW_LOG10: float = -326.0  # 10^-326 == 0.0 in float64
_NSAT_DIRECT_LOG10_LIMIT: float = 250.0  # safe individual factor bound in dex

# Units that depend on h and must not be silently default-filled on use_little_h=True
_H_DEPENDENT_UNITS: frozenset[str] = frozenset({"dex(Msun)"})


def _check_concrete_positive(arr: Array, name: str) -> None:
    """Raise ``ValueError`` if concrete ``arr`` has any element ``<= 0``."""
    try:
        if bool(jnp.any(arr <= 0.0)):
            raise ValueError(f"{name} must be strictly positive (> 0.0).")
    except jax.errors.TracerBoolConversionError:
        pass


def _check_concrete_nonnegative(arr: Array, name: str) -> None:
    """Raise ``ValueError`` if concrete ``arr`` has any element ``< 0``."""
    try:
        if bool(jnp.any(arr < 0.0)):
            raise ValueError(f"{name} must be non-negative (>= 0.0).")
    except jax.errors.TracerBoolConversionError:
        pass


def _broadcast_mh_z(arr: Array, nm: int, nz: int, label: str) -> Array:
    """Validate and broadcast an HOD array to canonical shape ``(NMh, Nz)``."""
    a = jnp.asarray(arr, dtype=jnp.float64)
    if a.ndim == 1 and a.shape == (nm,):
        return jnp.broadcast_to(a[:, None], (nm, nz))
    if a.ndim == 2 and a.shape in ((nm, nz), (nm, 1), (1, nz), (1, 1)):
        return jnp.broadcast_to(a, (nm, nz))
    raise ValueError(
        f"{label} must have shape ({nm},) or broadcastable to ({nm}, {nz}), "
        f"got shape {a.shape}."
    )


def evolving_log_mass_jax(
    mu0: ArrayLike,
    mup: ArrayLike,
    z: ArrayLike,
) -> Array:
    """Redshift-evolving ``log10(M)`` mass scale ``mu(z) = mu0 + (z/(1+z)) * mup``.

    Args:
        mu0: Base ``log10(M)`` at ``z = 0`` [dex].
        mup: Evolution slope multiplying ``z / (1 + z)`` [dex].
        z: Redshift array (or scalar) [dimensionless], must satisfy ``z > -1``.

    Returns:
        Evolving ``log10(M(z))`` array with broadcast shape of ``(mu0, mup, z)``
        [dex].
    """
    mu0_a = jnp.asarray(mu0, dtype=jnp.float64)
    mup_a = jnp.asarray(mup, dtype=jnp.float64)
    z_a = jnp.asarray(z, dtype=jnp.float64)
    return mu0_a + (z_a / (1.0 + z_a)) * mup_a


def ncen_ghod(
    log10Mh: ArrayLike,
    log10Mc: ArrayLike,
    sigmaM: ArrayLike,
    Ac: ArrayLike,
) -> Array:
    """Gaussian HOD mean central occupation (Rocher+2023 Eq. 3.1).

    .. math::

        \\langle N_{\\rm cen}^{\\rm GHOD}(M) \\rangle =
        \\frac{A_c}{\\sqrt{2\\pi}\\,\\sigma_M}
        \\exp\\!\\left(-\\frac{(\\log_{10} M - \\log_{10} M_c)^2}{2\\sigma_M^2}\\right)

    Note:
        Physical Bernoulli central occupations require
        ``max(<N_cen>) = A_c / (sqrt(2 pi) * sigma_M) <= 1``. This function
        evaluates the smooth analytic expression without clipping so
        ``int <N_cen> dlog10M = A_c`` and automatic derivatives remain exact.

    Args:
        log10Mh: ``log10(M_h)`` halo-mass array [dex] (same mass unit as
            ``log10Mc``).
        log10Mc: Characteristic central halo mass ``log10(M_c)`` [dex].
        sigmaM: Width ``sigma_M > 0`` in ``log10(M_h)`` [dex].
        Ac: Central occupation normalization ``A_c >= 0`` [dimensionless].

    Returns:
        Mean central galaxy occupation ``<N_cen(M)>`` [galaxies / halo] with
        broadcast shape of ``(log10Mh, log10Mc, sigmaM, Ac)``.

    Raises:
        ValueError: If concrete ``sigmaM <= 0`` or ``Ac < 0``.
    """
    lm = jnp.asarray(log10Mh, dtype=jnp.float64)
    lmc = jnp.asarray(log10Mc, dtype=jnp.float64)
    sig = jnp.asarray(sigmaM, dtype=jnp.float64)
    ac = jnp.asarray(Ac, dtype=jnp.float64)

    _check_concrete_positive(sig, "sigmaM")
    _check_concrete_nonnegative(ac, "Ac")

    diff = lm - lmc
    diff_raw = jax.lax.stop_gradient(diff)
    sig_raw = jax.lax.stop_gradient(sig)
    ac_raw = jax.lax.stop_gradient(ac)
    is_invalid = (
        jnp.isnan(diff_raw)
        | jnp.isnan(sig_raw)
        | jnp.isnan(ac_raw)
        | (sig_raw <= 0.0)
        | (ac_raw < 0.0)
    )

    # Check |diff| >= 40 * sig BEFORE dividing by sig to prevent u = +/-inf
    # and 0 * inf = NaN in 1st/2nd/3rd forward or reverse AD at huge |lm| or
    # tiny normal sigmaM.
    is_huge = (~is_invalid) & (jnp.abs(diff_raw) >= _GAUSS_SAT_U * sig_raw)
    safe_diff = jnp.where(is_huge | is_invalid, _GAUSS_SAT_U, diff)
    safe_sig = jnp.where(is_huge | is_invalid, 1.0, sig)
    u = safe_diff / safe_sig
    val = ac * (_INV_SQRT2PI / safe_sig) * jnp.exp(-0.5 * u * u)
    out = jnp.where(is_huge, 0.0, val)
    return jnp.where(is_invalid, jnp.nan, out)


def ncen_mhmq(
    log10Mh: ArrayLike,
    gamma: ArrayLike,
    log10Mc: ArrayLike,
    sigmaM: ArrayLike,
    Ac: ArrayLike,
) -> Array:
    """Modified High Mass Quenched (mHMQ) central occupation (Rocher+2023 Eq. 3.4).

    .. math::

        \\langle N_{\\rm cen}^{\\rm mHMQ}(M) \\rangle =
        \\langle N_{\\rm cen}^{\\rm GHOD}(M) \\rangle \\cdot
        \\operatorname{erfc}\\!\\left(
            -\\frac{\\gamma (\\log_{10} M - \\log_{10} M_c)}{\\sqrt{2}\\,\\sigma_M}
        \\right)

    Uses the exact identity ``1 + erf(x) = erfc(-x)`` to eliminate catastrophic
    cancellation in the low-mass tail (``x < -5``). At ``gamma = 0``, reduces
    identically to :func:`ncen_ghod`.

    Note:
        Physical Bernoulli central occupations require ``max(<N_cen>) <= 1``
        (upper-bounded by ``2 A_c / (sqrt(2 pi) * sigma_M)``). This function
        evaluates the unclipped analytic form so ``int <N_cen> dlog10M = A_c``
        and derivatives remain smooth everywhere.

    Args:
        log10Mh: ``log10(M_h)`` halo-mass array [dex].
        gamma: Asymmetry (skewness) parameter [dimensionless].
        log10Mc: Characteristic central halo mass ``log10(M_c)`` [dex].
        sigmaM: Width ``sigma_M > 0`` in ``log10(M_h)`` [dex].
        Ac: Central occupation normalization ``A_c >= 0`` [dimensionless].

    Returns:
        Mean central galaxy occupation ``<N_cen(M)>`` [galaxies / halo] with
        broadcast shape of ``(log10Mh, gamma, log10Mc, sigmaM, Ac)``.

    Raises:
        ValueError: If concrete ``sigmaM <= 0`` or ``Ac < 0``.
    """
    lm = jnp.asarray(log10Mh, dtype=jnp.float64)
    gam = jnp.asarray(gamma, dtype=jnp.float64)
    lmc = jnp.asarray(log10Mc, dtype=jnp.float64)
    sig = jnp.asarray(sigmaM, dtype=jnp.float64)
    ac = jnp.asarray(Ac, dtype=jnp.float64)

    _check_concrete_positive(sig, "sigmaM")
    _check_concrete_nonnegative(ac, "Ac")

    diff = lm - lmc
    diff_raw = jax.lax.stop_gradient(diff)
    sig_raw = jax.lax.stop_gradient(sig)
    gam_raw = jax.lax.stop_gradient(gam)
    ac_raw = jax.lax.stop_gradient(ac)
    is_invalid = (
        jnp.isnan(diff_raw)
        | jnp.isnan(sig_raw)
        | jnp.isnan(gam_raw)
        | jnp.isnan(ac_raw)
        | (sig_raw <= 0.0)
        | (ac_raw < 0.0)
    )

    # Guard |diff| >= 40 * sig BEFORE forming u = diff / sig or gam * u so
    # exp(-0.5*u^2) == 0.0 never multiplies inf or 0*inf=NaN (even at gamma=0).
    is_huge = (~is_invalid) & (jnp.abs(diff_raw) >= _GAUSS_SAT_U * sig_raw)
    safe_diff = jnp.where(is_huge | is_invalid, _GAUSS_SAT_U, diff)
    safe_sig = jnp.where(is_huge | is_invalid, 1.0, sig)
    u = safe_diff / safe_sig
    ghod = ac * (_INV_SQRT2PI / safe_sig) * jnp.exp(-0.5 * u * u)

    # Guard |gam * u| / sqrt(2) >= 30 BEFORE forming gam * u for overflow-free
    # 1st/2nd/3rd AD in erfc.
    u_raw = jax.lax.stop_gradient(u)
    is_z_huge = (
        (~is_invalid)
        & (~is_huge)
        & (jnp.abs(gam_raw) * jnp.abs(u_raw) >= _ERFC_SAT_Z * _SQRT2)
    )
    z_sign = jnp.where((-gam_raw * u_raw) >= 0.0, 1.0, -1.0)
    mask_z = is_huge | is_z_huge | is_invalid
    safe_gam = jnp.where(mask_z, 0.0, gam)
    safe_u_z = jnp.where(mask_z, 0.0, u)
    z_arg = jnp.where(
        is_z_huge,
        z_sign * _ERFC_SAT_Z,
        -(safe_gam * safe_u_z) / _SQRT2,
    )
    skew = jax.scipy.special.erfc(z_arg)
    out = jnp.where(is_huge, 0.0, ghod * skew)
    return jnp.where(is_invalid, jnp.nan, out)


def nsat_elg(
    log10Mh: ArrayLike,
    As: ArrayLike,
    log10M0: ArrayLike,
    log10M1: ArrayLike,
    alpha_sat: ArrayLike,
    *,
    allow_negative_alpha: bool = False,
) -> Array:
    """Power-law satellite occupation (Rocher+2023 Eq. 3.5).

    .. math::

        \\mu_{\\rm sat}(M) = A_s \\left(\\frac{M - M_0}{M_1}\\right)^{\\alpha_{\\rm sat}}
        \\quad (M > M_0), \\qquad 0 \\quad (M \\le M_0)

    Evaluated in ``log10(M)`` space using the cancellation-free factorization
    ``(1 - exp(-ln(10)*delta))^alpha * exp(alpha*ln(10)*(log10M - log10M1))``
    (with an automatic log-space fallback only when individual factors would
    overflow/underflow ``10^(+/-250)`` while their product stays finite) and
    double-``jnp.where`` gradient guards so:

    - No catastrophic cancellation occurs as ``M -> M_0^+`` in values or
      1st-, 2nd-, and 3rd-order derivatives (including integer ``alpha_sat``
      such as ``1.0`` and lower boundary ``alpha_sat == 0.0``).
    - ``M <= M_0`` (including exact ``M == M_0``) returns exact ``0.0`` with
      exact finite ``0.0`` 1st-, 2nd-, and 3rd-order derivatives.
    - ``NaN`` inputs propagate as ``NaN`` rather than being silently masked.

    Args:
        log10Mh: ``log10(M_h)`` halo-mass array [dex].
        As: Satellite amplitude ``A_s >= 0`` [dimensionless].
        log10M0: Satellite cutoff halo mass ``log10(M_0)`` [dex].
        log10M1: Satellite normalization halo mass ``log10(M_1)`` [dex].
        alpha_sat: Satellite power-law slope [dimensionless]. Must satisfy
            ``alpha_sat >= 0.0`` by default, or ``alpha_sat > -1.0`` when
            ``allow_negative_alpha=True``.
        allow_negative_alpha: Opt-in boolean allowing ``-1.0 < alpha_sat < 0``
            for pinned pre-JAX legacy parity vectors / Rocher+2023 Table 2 parity
            (default ``False``). Emits a ``UserWarning`` when ``True`` because
            negative ``alpha_sat`` creates an integrable ``(M - M_0)^alpha``
            singularity that degrades fixed-grid Simpson quadrature and flips
            the sign of fixed-grid ``jax.grad`` w.r.t. ``log10M0``.

    Returns:
        Base (or conditional, when paired with ``strict_conformity=True``)
        satellite occupation ``mu_sat(M)`` [galaxies / halo] with broadcast
        shape of ``(log10Mh, As, log10M0, log10M1, alpha_sat)``. Returns
        ``NaN`` under ``jax.jit`` tracing if ``alpha_sat`` violates its lower
        bound or ``As < 0``.

    Raises:
        TypeError: If ``allow_negative_alpha`` is not a ``bool``.
        ValueError: If concrete ``As < 0.0``, or concrete ``alpha_sat < 0.0``
            (when ``allow_negative_alpha=False``), or concrete
            ``alpha_sat <= -1.0`` (when ``allow_negative_alpha=True``).
    """
    if not isinstance(allow_negative_alpha, bool):
        raise TypeError(
            "allow_negative_alpha must be a bool (True or False), "
            f"got {allow_negative_alpha!r}."
        )
    if allow_negative_alpha:
        warnings.warn(
            "allow_negative_alpha=True enabled: negative alpha_sat in (-1, 0) "
            "introduces an integrable (M - M_0)^alpha singularity at M -> M_0^+ "
            "that degrades fixed-grid Simpson quadrature and reverses the sign "
            "of fixed-grid jax.grad w.r.t. log10M0. Use only for legacy "
            "end-to-end or Rocher+2023 Table 2 parity checks.",
            UserWarning,
            stacklevel=2,
        )

    lm = jnp.asarray(log10Mh, dtype=jnp.float64)
    as_a = jnp.asarray(As, dtype=jnp.float64)
    lm0 = jnp.asarray(log10M0, dtype=jnp.float64)
    lm1 = jnp.asarray(log10M1, dtype=jnp.float64)
    alpha = jnp.asarray(alpha_sat, dtype=jnp.float64)

    _check_concrete_nonnegative(as_a, "As")
    try:
        if allow_negative_alpha:
            if bool(jnp.any(alpha <= -1.0)):
                raise ValueError(
                    "alpha_sat must be strictly > -1.0 even when "
                    "allow_negative_alpha=True (alpha_sat <= -1.0 is "
                    "non-integrably divergent at M -> M_0^+)."
                )
        else:
            if bool(jnp.any(alpha < 0.0)):
                raise ValueError(
                    "alpha_sat must be >= 0.0 by default (negative alpha_sat "
                    "creates an integrable (M - M_0)^alpha singularity that "
                    "breaks fixed-grid Simpson quadrature and log10M0 gradients). "
                    "Pass allow_negative_alpha=True for legacy parity checks."
                )
    except jax.errors.TracerBoolConversionError:
        pass

    delta = lm - lm0
    m_diff = lm - lm1
    delta_raw = jax.lax.stop_gradient(delta)
    m_diff_raw = jax.lax.stop_gradient(m_diff)
    alpha_raw = jax.lax.stop_gradient(alpha)
    as_raw = jax.lax.stop_gradient(as_a)

    bad_alpha = (
        (alpha_raw <= -1.0) if allow_negative_alpha else (alpha_raw < 0.0)
    )
    is_invalid = (
        jnp.isnan(lm)
        | jnp.isnan(as_a)
        | jnp.isnan(lm0)
        | jnp.isnan(lm1)
        | jnp.isnan(alpha)
        | bad_alpha
        | (as_raw < 0.0)
    )
    pos = (~is_invalid) & (delta_raw > 0.0)
    is_large_delta = pos & (delta_raw >= _NSAT_LARGE_DELTA)

    # Double-jnp.where: sanitize delta before expm1 so reverse-mode VJP stays
    # finite on delta <= 0 and huge delta.
    safe_delta = jnp.where(pos & (~is_large_delta), delta, 1.0)
    one_minus = jnp.where(
        is_large_delta,
        1.0,
        -jnp.expm1(-_LN10 * safe_delta),
    )

    # Check underflow and direct-vs-log branch in log10 space BEFORE forming
    # _LN10 * m_diff or alpha * log_ratio (prevents 0 * inf = NaN at lm=1e308).
    om_raw = jax.lax.stop_gradient(one_minus)
    log10_om_raw = jnp.where(
        pos & (~is_large_delta) & (om_raw > 0.0),
        jnp.log10(jnp.where(pos & (~is_large_delta) & (om_raw > 0.0), om_raw, 1.0)),
        0.0,
    )
    is_alpha_zero = pos & (alpha_raw == 0.0)
    # Clamp alpha == 0 to constant 1.0 ONLY at extreme magnitudes where
    # ln(10)*m_diff or its 3rd powers would overflow (> 1e100); at all normal
    # scales let alpha flow through the smooth power/exp formula so 1st/2nd/3rd
    # derivatives w.r.t. alpha_sat remain exact at the lower bound alpha == 0.
    is_alpha_zero_extreme = is_alpha_zero & (
        (jnp.abs(m_diff_raw + log10_om_raw) > 1e100)
        | (jnp.abs(m_diff_raw) > 1e100)
        | (jnp.abs(log10_om_raw) > 1e100)
    )
    log10_pow_raw = jnp.where(
        is_alpha_zero,
        0.0,
        alpha_raw * (m_diff_raw + log10_om_raw),
    )
    is_underflow = pos & (~is_alpha_zero) & (log10_pow_raw <= _EXP_UNDERFLOW_LOG10)
    # When As == 0 and power_term or its derivatives would overflow
    # (log10(P) >= 300), evaluate power_term via stop_gradient before exp so
    # forward/reverse AD never sees 0 * inf = NaN while preserving exact mixed
    # 2nd/3rd AD at normal finite scales (log10(P) < 300).
    as_zero_extreme = pos & (as_raw == 0.0) & (log10_pow_raw >= 300.0)
    active = pos & (~is_underflow) & (~as_zero_extreme) & (~is_alpha_zero_extreme)

    # Use direct factorization (one_minus**alpha) * exp(alpha*ln10*m_diff)
    # whenever both individual factors fit comfortably in float64 (eliminates
    # 2nd/3rd-order AD cancellation at integer alpha=1,2 and 1/delta^2 overflow
    # at tiny delta); fall back to log-sum only when individual factors exceed
    # 10^(+/-250) while their product remains representable.
    need_log_sum = active & (~is_alpha_zero) & (
        (jnp.abs(alpha_raw * log10_om_raw) >= _NSAT_DIRECT_LOG10_LIMIT)
        | (jnp.abs(alpha_raw * m_diff_raw) >= _NSAT_DIRECT_LOG10_LIMIT)
    )
    use_direct = active & (~need_log_sum)

    # Direct branch (smooth through alpha == 0 for all normal scales)
    safe_om_dir = jnp.where(use_direct, one_minus, 1.0)
    safe_alpha_dir = jnp.where(use_direct, alpha, 0.0)
    safe_mdiff_dir = jnp.where(use_direct, m_diff, 0.0)
    pow_direct = jnp.where(
        is_alpha_zero_extreme,
        1.0,
        jnp.power(safe_om_dir, safe_alpha_dir)
        * jnp.exp(safe_alpha_dir * (_LN10 * safe_mdiff_dir)),
    )

    # Log-sum fallback branch for extreme offsetting exponents
    safe_om_log = jnp.where(need_log_sum, one_minus, 1.0)
    safe_mdiff_log = jnp.where(need_log_sum, m_diff, 0.0)
    safe_alpha_log = jnp.where(need_log_sum, alpha, 0.0)
    log_ratio_fb = _LN10 * safe_mdiff_log + jnp.log(safe_om_log)
    pow_logsum = jnp.exp(safe_alpha_log * log_ratio_fb)

    # Constant (zero-tangent) value for As == 0 at extreme log10(P) in [300, 308.25)
    pow_as_zero_ext = jnp.where(
        log10_pow_raw < 308.25,
        jnp.power(
            10.0,
            jnp.where(as_zero_extreme & (log10_pow_raw < 308.25), log10_pow_raw, 0.0),
        ),
        0.0,
    )
    power_term = jnp.where(
        is_underflow | (~pos),
        0.0,
        jnp.where(
            as_zero_extreme,
            pow_as_zero_ext,
            jnp.where(need_log_sum, pow_logsum, pow_direct),
        ),
    )

    out = jnp.where(pos, as_a * power_term, 0.0)
    return jnp.where(is_invalid, jnp.nan, out)


def ncen_zheng05(
    log10Mh: ArrayLike,
    log10Mmin: ArrayLike,
    sigma_lnM: ArrayLike,
    *,
    z: ArrayLike | None = None,
    mup_Mmin: ArrayLike = 0.0,
) -> Array:
    """Zheng+05 / Yan+23 Eq. 2.11 central occupation in natural-log scatter.

    .. math::

        \\langle N_{\\rm cen}^{\\rm Z05}(M, z) \\rangle =
        \\frac{1}{2}\\,\\operatorname{erfc}\\!\\left(
            -\\frac{\\ln(10)\\,(\\log_{10} M - \\log_{10} M_{\\min}(z))}{\\sigma_{\\ln M}}
        \\right)

    where ``log10 M_min(z) = log10Mmin + (z / (1 + z)) * mup_Mmin`` when ``z``
    is provided. Uses ``0.5 * erfc(-x)`` to avoid low-mass cancellation.

    Args:
        log10Mh: ``log10(M_h)`` halo-mass array [dex]. Must be mutually
            broadcastable with ``z`` when ``z`` is provided (e.g., ``(NMh, 1)``
            and ``(1, Nz)``).
        log10Mmin: Minimum halo mass ``log10(M_min)`` at ``z = 0`` [dex].
        sigma_lnM: Transition width ``sigma_lnM > 0`` in **natural log**
            ``ln(M)`` [dimensionless] (note ``sigma_lnM = ln(10) * sigma_log10M``).
        z: Optional redshift array [dimensionless] for redshift evolution.
        mup_Mmin: Optional ``z / (1 + z)`` evolution slope for ``log10 M_min``
            [dex] (default ``0.0``).

    Returns:
        Mean central galaxy occupation ``<N_cen(M, z)>`` in ``[0, 1]``
        [galaxies / halo], with broadcast shape of inputs.

    Raises:
        ValueError: If concrete ``sigma_lnM <= 0``.
    """
    lm = jnp.asarray(log10Mh, dtype=jnp.float64)
    sig = jnp.asarray(sigma_lnM, dtype=jnp.float64)
    _check_concrete_positive(sig, "sigma_lnM")

    lm_min = (
        jnp.asarray(log10Mmin, dtype=jnp.float64)
        if z is None
        else evolving_log_mass_jax(log10Mmin, mup_Mmin, z)
    )
    diff = lm - lm_min
    diff_raw = jax.lax.stop_gradient(diff)
    sig_raw = jax.lax.stop_gradient(sig)
    is_invalid = jnp.isnan(diff_raw) | jnp.isnan(sig_raw) | (sig_raw <= 0.0)

    # Check saturation BEFORE dividing by sig to prevent 0 * inf = NaN in AD.
    sat_diff_thresh = (_ERFC_SAT_Z / _LN10) * sig_raw
    is_huge = (~is_invalid) & (jnp.abs(diff_raw) >= sat_diff_thresh)
    safe_diff = jnp.where(is_huge | is_invalid, 0.0, diff)
    safe_sig = jnp.where(is_huge | is_invalid, 1.0, sig)
    z_arg = -_LN10 * (safe_diff / safe_sig)
    val_mid = 0.5 * jax.scipy.special.erfc(z_arg)
    val_sat = jnp.where(diff_raw >= 0.0, 1.0, 0.0)
    out = jnp.where(is_huge, val_sat, val_mid)
    return jnp.where(is_invalid, jnp.nan, out)


def nsat_zheng05(
    log10Mh: ArrayLike,
    log10M0: ArrayLike,
    log10M1: ArrayLike,
    alpha_sat: ArrayLike,
    *,
    ncen: ArrayLike | None = None,
    z: ArrayLike | None = None,
    mup_M1: ArrayLike = 0.0,
    allow_negative_alpha: bool = False,
) -> Array:
    """Zheng+05 / Yan+23 Eq. 2.11 satellite occupation with double-where guard.

    Returns the base conditional satellite occupation
    ``mu_sat(M, z) = ((M - M_0) / M_1(z)) ** alpha_sat * Theta(M - M_0)`` when
    ``ncen is None`` (default), or ``ncen * mu_sat(M, z)`` when ``ncen`` is
    explicitly passed.

    .. warning::
       When plugging ``nsat_zheng05`` into a custom :class:`HODObject` with
       ``strict_conformity=True``, pass ``ncen=None`` because
       :meth:`HODObject.evaluate` multiplies ``ncen * nsat_cond`` automatically
       (passing ``ncen`` inside ``nsat_fn`` would double-multiply ``N_cen``).

    Avoids the naive ``np.heaviside`` negative-base fractional power bug that
    produced ``NaN`` for all ``M < M_0`` (non-integer ``alpha_sat``) and
    evaluated ``heaviside(0, 1) = 1`` at ``M == M_0``.

    Args:
        log10Mh: ``log10(M_h)`` halo-mass array [dex]. Must be mutually
            broadcastable with ``z`` and ``ncen`` when provided (e.g.,
            ``(NMh, 1)`` and ``(1, Nz)``).
        log10M0: Satellite cutoff halo mass ``log10(M_0)`` [dex].
        log10M1: Satellite normalization mass ``log10(M_1)`` at ``z = 0`` [dex].
        alpha_sat: Satellite power-law slope [dimensionless] (``>= 0.0`` by
            default, or ``> -1.0`` when ``allow_negative_alpha=True``).
        ncen: Optional central occupation ``<N_cen>`` to multiply in. If
            ``None`` (default), returns base ``mu_sat(M, z)`` without central
            multiplication.
        z: Optional redshift array [dimensionless] for redshift evolution.
        mup_M1: Optional ``z / (1 + z)`` evolution slope for ``log10 M_1``
            [dex] (default ``0.0``).
        allow_negative_alpha: Opt-in boolean allowing ``-1.0 < alpha_sat < 0``
            with ``UserWarning`` (default ``False``).

    Returns:
        Satellite occupation [galaxies / halo] with broadcast shape of inputs.

    Raises:
        TypeError: If ``allow_negative_alpha`` is not a ``bool``.
        ValueError: If concrete ``alpha_sat`` violates its lower bound.
    """
    lm1_z = (
        jnp.asarray(log10M1, dtype=jnp.float64)
        if z is None
        else evolving_log_mass_jax(log10M1, mup_M1, z)
    )
    mu_sat = nsat_elg(
        log10Mh,
        1.0,
        log10M0,
        lm1_z,
        alpha_sat,
        allow_negative_alpha=allow_negative_alpha,
    )
    if ncen is None:
        return mu_sat
    return jnp.asarray(ncen, dtype=jnp.float64) * mu_sat


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HODOccupation:
    """Immutable JAX pytree holding evaluated central and satellite occupations.

    Tracks ``strict_conformity`` and stores both the unconditional mean
    ``nsat = <N_sat>`` and conditional mean ``nsat_cond = <N_sat | cen>`` so
    downstream 1-halo power-spectrum builders can compute exact central–satellite
    and satellite–satellite pair moments without dividing by ``ncen``:

    - ``strict_conformity=False`` (independent Bernoulli central + Poisson sat):
      ``<N_c N_s> = <N_c> <N_s>``, ``<N_s(N_s - 1)> = <N_s>^2``.
    - ``strict_conformity=True`` (satellites only in halos with a central,
      ``N_s | (N_c = 1) ~ Poisson(mu_s)``):
      ``<N_s> = <N_c> mu_s``, ``<N_c N_s> = <N_s>``,
      ``<N_s(N_s - 1)> = <N_c> mu_s^2``.

    Note:
        The Bernoulli–Poisson pair-moment identities (and non-negativity of
        ``Var(N_s)`` under ``strict_conformity=True``) assume physical central
        probabilities ``0 <= ncen <= 1``.

    Attributes:
        ncen: Mean central occupation ``<N_cen(M_h, z)>``, shape ``(NMh, Nz)``
            [galaxies / halo].
        nsat: Unconditional mean satellite occupation ``<N_sat(M_h, z)>``,
            shape ``(NMh, Nz)`` [galaxies / halo].
        nsat_cond: Conditional satellite occupation ``<N_sat | cen>`` (when
            ``strict_conformity=True``) or unconditional ``<N_sat>`` (when
            ``strict_conformity=False``), shape ``(NMh, Nz)``
            [galaxies / halo].
        strict_conformity: Static boolean indicating whether satellite
            occupation is strictly conditioned on central presence.
        model_name: Static identifier of the HOD model.
    """

    ncen: Array
    nsat: Array
    nsat_cond: Array
    strict_conformity: bool
    model_name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.strict_conformity, bool):
            raise TypeError(
                "HODOccupation.strict_conformity must be a bool (True or False), "
                f"got {type(self.strict_conformity).__name__}."
            )
        if not isinstance(self.model_name, str):
            raise TypeError(
                f"HODOccupation.model_name must be a str, "
                f"got {type(self.model_name).__name__}."
            )

    def tree_flatten(self) -> tuple[tuple[Array, Array, Array], tuple[bool, str]]:
        return (self.ncen, self.nsat, self.nsat_cond), (
            self.strict_conformity,
            self.model_name,
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[bool, str],
        children: tuple[Array, Array, Array],
    ) -> "HODOccupation":
        strict_conformity, model_name = aux_data
        return cls(
            ncen=children[0],
            nsat=children[1],
            nsat_cond=children[2],
            strict_conformity=strict_conformity,
            model_name=model_name,
        )

    @property
    def ntot(self) -> Array:
        """Total mean galaxy occupation ``<N_cen> + <N_sat>``, shape ``(NMh, Nz)``."""
        return self.ncen + self.nsat

    @property
    def cen_sat_pairs(self) -> Array:
        """Expected central–satellite pairs ``<N_cen N_sat>``, shape ``(NMh, Nz)``."""
        if self.strict_conformity:
            return self.nsat
        return self.ncen * self.nsat

    @property
    def sat_sat_pairs(self) -> Array:
        """Expected satellite–satellite pairs ``<N_sat (N_sat - 1)>``, shape ``(NMh, Nz)``."""
        if self.strict_conformity:
            return self.ncen * self.nsat_cond * self.nsat_cond
        return self.nsat * self.nsat


HODComponentFn = Callable[[CosmologyGrid, Mapping[str, Any]], Array]


def _resolve_params(
    name: str,
    spec: ModelSpec,
    params: Mapping[str, Any] | None,
    *,
    use_little_h: bool = False,
) -> tuple[Mapping[str, Any], frozenset[str]]:
    """Static key-set validation, fixed-default fill, and unit-mismatch warning.

    Returns ``(resolved_params, default_filled_keys)``.
    """
    if params is None:
        resolved: Mapping[str, Any] = spec.defaults()
        default_filled = frozenset(spec.required_params)
    else:
        if not isinstance(params, Mapping):
            raise TypeError(
                f"Parameters for HOD model '{name}' must be a named Mapping "
                f"(e.g., dict), got {type(params).__name__}."
            )
        keys = set(params.keys())
        allowed = set(spec.required_params)
        extra = sorted(keys - allowed)
        if extra:
            raise KeyError(
                f"Unknown parameter(s) for HOD model '{name}': {extra}. "
                f"Expected subset of {list(spec.required_params)}."
            )
        missing_free = sorted(set(spec.free_params) - keys)
        if missing_free:
            raise KeyError(
                f"Missing required parameter(s) for HOD model '{name}': {missing_free}."
            )
        if len(keys) < len(allowed):
            defaults = spec.defaults()
            default_filled = frozenset(allowed - keys)
            resolved = {
                k: params[k] if k in params else defaults[k]
                for k in spec.required_params
            }
        else:
            default_filled = frozenset()
            resolved = params

    if use_little_h and default_filled:
        pmap = spec.param_map
        h_filled = sorted(
            k for k in default_filled if pmap[k].units in _H_DEPENDENT_UNITS
        )
        if h_filled:
            warnings.warn(
                f"HOD model '{name}' evaluated on grid with use_little_h=True "
                f"using physical Msun defaults for {h_filled}. "
                "Explicitly pass all mass parameters in Msun/h when using "
                "little-h grids.",
                UserWarning,
                stacklevel=4,
            )

    return resolved, default_filled


def _validate_concrete_params_and_grid_resolution(
    name: str,
    grid: CosmologyGrid,
    resolved: Mapping[str, Any],
) -> None:
    """Validate concrete param finiteness & warn if mass grid under-resolves edge."""
    for key, val in resolved.items():
        arr = jnp.asarray(val, dtype=jnp.float64)
        try:
            if not bool(jnp.all(jnp.isfinite(arr))):
                raise ValueError(
                    f"Parameter '{key}' for HOD model '{name}' must be finite."
                )
        except jax.errors.TracerBoolConversionError:
            pass

    # Concrete grid-resolution check for steep central edges (N1):
    try:
        max_dlogM = float(jnp.max(jnp.abs(jnp.diff(grid.log10Mh))))
        if "sigmaM" in resolved:
            sig_arr = jnp.asarray(resolved["sigmaM"], dtype=jnp.float64)
            sig_val = float(jnp.min(sig_arr))
            if sig_val > 0.0:
                gam_abs = (
                    float(
                        jnp.max(
                            jnp.abs(jnp.asarray(resolved["gamma"], dtype=jnp.float64))
                        )
                    )
                    if "gamma" in resolved
                    else 1.0
                )
                w_eff = sig_val / max(1.0, gam_abs)
                if max_dlogM > 1.2 * w_eff:
                    warnings.warn(
                        f"CosmologyGrid mass spacing (max dlog10Mh={max_dlogM:.4f} dex) "
                        f"under-resolves '{name}' central edge width "
                        f"sigmaM/max(1,|gamma|)={w_eff:.4f} dex; fixed-grid Simpson "
                        "integrals and log10Mc gradients may lose accuracy. "
                        "Use dlog10Mh <= 0.05 dex for DESI-ELG defaults.",
                        UserWarning,
                        stacklevel=4,
                    )
        if "sigma_lnM" in resolved:
            sig_ln = float(
                jnp.min(jnp.asarray(resolved["sigma_lnM"], dtype=jnp.float64))
            )
            if sig_ln > 0.0:
                w_eff = sig_ln / _LN10
                if max_dlogM > 1.2 * w_eff:
                    warnings.warn(
                        f"CosmologyGrid mass spacing (max dlog10Mh={max_dlogM:.4f} dex) "
                        f"under-resolves '{name}' central step width "
                        f"sigma_lnM/ln(10)={w_eff:.4f} dex; refine log10Mh grid.",
                        UserWarning,
                        stacklevel=4,
                    )
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass


@dataclass(frozen=True)
class HODObject:
    """Pure-JAX theoretical HOD model combining central and satellite callables.

    ``HODObject`` represents **pure theoretical halo occupation** decoupled from
    any survey redshift distribution ``dn / (dz ddeg^2)``. Survey density
    matching is performed cleanly via :func:`normalize_occupation_to_dndz`
    (planned to be wired automatically with ``GalaxySurvey`` in Milestone 3
    ``GalaxyTracer``).

    Every ``HODObject`` (both built-in and user-defined custom HODs) **must**
    explicitly specify ``strict_conformity`` (``True`` or ``False``) at
    construction time so central–satellite pair statistics are never ambiguous.

    Convention for ``nsat_fn``:
        ``nsat_fn(grid, params)`` must return the **base** satellite occupation
        ``mu_sat(M_h, z)`` *without* multiplying by ``N_cen``. When
        ``strict_conformity=True``, :meth:`evaluate` computes
        ``nsat = ncen * mu_sat`` and preserves ``nsat_cond = mu_sat`` on the
        returned :class:`HODOccupation`.

    Attributes:
        name: Unique model identifier string.
        ncen_fn: Pure-JAX callable ``(grid, params) -> Array`` returning
            ``<N_cen>`` of shape ``(NMh,)`` or any 2D shape broadcastable to
            ``(NMh, Nz)`` (``(NMh, Nz)``, ``(NMh, 1)``, ``(1, Nz)``, ``(1, 1)``).
        nsat_fn: Pure-JAX callable ``(grid, params) -> Array`` returning base
            ``mu_sat`` of shape ``(NMh,)`` or any 2D shape broadcastable to
            ``(NMh, Nz)``.
        spec: Self-describing :class:`ModelSpec` defining parameter names,
            defaults, bounds, units, and fixed flags.
        strict_conformity: **Required keyword-only boolean** (no default).
            Must be explicitly passed as ``True`` or ``False``.
    """

    name: str
    ncen_fn: HODComponentFn
    nsat_fn: HODComponentFn
    spec: ModelSpec
    strict_conformity: bool = field(kw_only=True)

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("HODObject.name must be a non-empty string.")
        if not callable(self.ncen_fn):
            raise TypeError("HODObject.ncen_fn must be callable.")
        if not callable(self.nsat_fn):
            raise TypeError("HODObject.nsat_fn must be callable.")
        if not isinstance(self.spec, ModelSpec):
            raise TypeError(
                f"HODObject.spec must be a ModelSpec, got {type(self.spec).__name__}."
            )
        if not isinstance(self.strict_conformity, bool):
            raise TypeError(
                "HODObject requires explicit boolean strict_conformity=True or "
                f"strict_conformity=False, got {self.strict_conformity!r} "
                f"({type(self.strict_conformity).__name__})."
            )

    def with_conformity(self, strict_conformity: bool) -> "HODObject":
        """Return a copy of this :class:`HODObject` with updated conformity."""
        if not isinstance(strict_conformity, bool):
            raise TypeError(
                "strict_conformity must be a bool (True or False), "
                f"got {strict_conformity!r}."
            )
        return HODObject(
            name=self.name,
            ncen_fn=self.ncen_fn,
            nsat_fn=self.nsat_fn,
            spec=self.spec,
            strict_conformity=strict_conformity,
        )

    def with_spec(self, spec: ModelSpec) -> "HODObject":
        """Return a copy of this :class:`HODObject` with an updated :class:`ModelSpec`."""
        return HODObject(
            name=self.name,
            ncen_fn=self.ncen_fn,
            nsat_fn=self.nsat_fn,
            spec=spec,
            strict_conformity=self.strict_conformity,
        )

    def evaluate(
        self,
        grid: CosmologyGrid,
        params: Mapping[str, Any] | None = None,
        *,
        strict_conformity: bool | None = None,
        allow_negative_alpha: bool = False,
    ) -> HODOccupation:
        """Evaluate raw dimensionless central and satellite occupations on ``grid``.

        Performs static Python key-set validation against :attr:`spec` without
        inspecting traced JAX values, so this method is ``jax.jit``- and
        ``jax.grad``-compatible. To rescale the returned occupation to match a
        survey's angular redshift density ``dn / (dz ddeg^2)``, pass the result
        to :func:`normalize_occupation_to_dndz`.

        .. warning::
           Built-in defaults (including auto-filled ``fixed=True`` ``log10M1``)
           are in physical ``Msun`` (``use_little_h=False``). On
           ``use_little_h=True`` grids, explicitly pass all mass parameters
           (including ``log10M1``) in ``Msun / h``.

        Args:
            grid: :class:`CosmologyGrid` supplying ``log10Mh`` ``(NMh,)`` and
                ``z`` ``(Nz,)``.
            params: Optional named parameter dict. If ``None``, uses
                ``self.spec.defaults()``. Omitted ``fixed`` parameters are
                populated from defaults; unknown or missing free keys raise
                ``KeyError``.
            strict_conformity: Optional boolean override for this evaluation.
                Defaults to ``self.strict_conformity``. Overriding conformity
                while relying on default-filled amplitudes emits a
                ``UserWarning``.
            allow_negative_alpha: Optional boolean opt-in allowing
                ``-1.0 < alpha_sat < 0`` on built-in power-law satellites
                (emits ``UserWarning``; default ``False``).

        Returns:
            :class:`HODOccupation` with dimensionless ``ncen``, ``nsat``, and
            ``nsat_cond`` [galaxies / halo] of shape ``(NMh, Nz)`` in ``float64``.

        Raises:
            KeyError: If ``params`` has unknown keys or missing free keys.
            TypeError: If ``params`` is not a ``Mapping``/``None``, or if
                ``strict_conformity``/``allow_negative_alpha`` has wrong type.
            ValueError: If concrete parameters are non-finite or violate
                physical domain constraints (``sigmaM <= 0``, ``sigma_lnM <= 0``,
                ``Ac < 0``, ``As < 0``, invalid ``alpha_sat``).
        """
        if strict_conformity is None:
            use_conf = self.strict_conformity
        else:
            if not isinstance(strict_conformity, bool):
                raise TypeError(
                    "strict_conformity must be a bool (True or False) or None, "
                    f"got {strict_conformity!r}."
                )
            use_conf = strict_conformity

        if not isinstance(allow_negative_alpha, bool):
            raise TypeError(
                "allow_negative_alpha must be a bool (True or False), "
                f"got {allow_negative_alpha!r}."
            )

        resolved, default_filled = _resolve_params(
            self.name,
            self.spec,
            params,
            use_little_h=grid.use_little_h,
        )

        # S1: warn when overriding conformity while relying on default amplitudes
        if (
            use_conf != self.strict_conformity
            and bool(default_filled & {"Ac", "As"})
        ):
            warnings.warn(
                f"Overriding strict_conformity={use_conf} on HOD model "
                f"'{self.name}' (default strict_conformity={self.strict_conformity}) "
                "while using default-filled amplitude parameter(s) calibrated "
                "for the opposite conformity mode.",
                UserWarning,
                stacklevel=2,
            )

        _validate_concrete_params_and_grid_resolution(self.name, grid, resolved)

        ncen_raw = self.ncen_fn(grid, resolved)
        if self.nsat_fn in _BUILTIN_NSAT_FNS:
            nsat_raw = _call_builtin_nsat(
                self.nsat_fn,
                grid,
                resolved,
                allow_negative_alpha=allow_negative_alpha,
            )
        else:
            nsat_raw = self.nsat_fn(grid, resolved)

        ncen = _broadcast_mh_z(ncen_raw, grid.NMh, grid.Nz, f"{self.name}.ncen")
        nsat_cond = _broadcast_mh_z(
            nsat_raw, grid.NMh, grid.Nz, f"{self.name}.nsat"
        )
        nsat = ncen * nsat_cond if use_conf else nsat_cond

        return HODOccupation(
            ncen=ncen,
            nsat=nsat,
            nsat_cond=nsat_cond,
            strict_conformity=use_conf,
            model_name=self.name,
        )

    def __call__(
        self,
        grid: CosmologyGrid,
        params: Mapping[str, Any] | None = None,
        *,
        strict_conformity: bool | None = None,
        allow_negative_alpha: bool = False,
    ) -> HODOccupation:
        """Alias for :meth:`evaluate`."""
        return self.evaluate(
            grid,
            params,
            strict_conformity=strict_conformity,
            allow_negative_alpha=allow_negative_alpha,
        )


# ---------------------------------------------------------------------------
# Built-in ModelSpecs (defaults in physical Msun for use_little_h=False)
# ---------------------------------------------------------------------------

# Rocher+2023 Table 6 (modified profile + strict conformity, right column):
#   Initial Ac=0.1 (fixed per §3.3), conditional As=0.41 (inferred from Table 6
#   f_sat=3.4%, f_1h=6.9%, and Fig. 17 right panel), log10Mc=11.64 Msun/h,
#   log10M0=11.20 Msun/h, log10M1=13.0 Msun/h (fixed), sigmaM=0.30, gamma=5.47,
#   alpha=0.81. Survey angular density normalization is decoupled from the pure
#   HOD model and applied via normalize_occupation_to_dndz.
DESI_ELG_HOD_SPEC = ModelSpec(
    name="DESI-ELG",
    description=(
        "DESI ELG mHMQ central (Rocher+2023 Eq. 3.4) + power-law satellite "
        "(Eq. 3.5) pure HOD model with strict central-satellite conformity "
        "(Rocher+2023 Table 6 modified-profile fit, masses converted from "
        "Msun/h to Msun at h=0.6736). Survey angular density normalization is "
        "applied separately via normalize_occupation_to_dndz. Physical "
        "Bernoulli centrals require max(<N_cen>) <= 1."
    ),
    params=(
        ParamSpec(
            name="gamma",
            default=5.47,
            bounds=(-10.0, 20.0),
            units="",
            description="mHMQ central skewness parameter (Rocher+2023 Eq. 3.4, Table 6).",
        ),
        ParamSpec(
            name="log10Mc",
            default=round(11.64 + _ROCHER23_LOG10_H_SHIFT, 4),
            bounds=(9.0, 15.0),
            units="dex(Msun)",
            description=(
                "Characteristic central halo mass log10(M_c) [Msun for "
                "use_little_h=False; Rocher+2023 Table 6: 11.64 Msun/h]."
            ),
        ),
        ParamSpec(
            name="sigmaM",
            default=0.30,
            bounds=(0.01, 2.0),
            units="dex",
            description="Log10-mass width sigma_M of central occupation (Rocher+2023 Table 6).",
        ),
        ParamSpec(
            name="Ac",
            default=0.1,
            bounds=(1e-4, 2.0),
            units="",
            description=(
                "Initial central normalization A_c (Rocher+2023 Table 6: 0.1; "
                "fixed per §3.3 because dndz_per_deg2 sets the overall density "
                "rescaling factor)."
            ),
            fixed=True,
        ),
        ParamSpec(
            name="As",
            default=0.41,
            bounds=(0.0, 10.0),
            units="",
            description=(
                "Unrescaled conditional satellite amplitude A_s (Rocher+2023 "
                "Table 6: 0.41; under strict conformity, <N_sat> = <N_cen> * "
                "mu_sat inherits the density rescaling from <N_cen>)."
            ),
        ),
        ParamSpec(
            name="log10M0",
            default=round(11.20 + _ROCHER23_LOG10_H_SHIFT, 4),
            bounds=(9.0, 15.0),
            units="dex(Msun)",
            description=(
                "Satellite cutoff halo mass log10(M_0) [Msun for "
                "use_little_h=False; Rocher+2023 Table 6: 11.20 Msun/h]."
            ),
        ),
        ParamSpec(
            name="log10M1",
            default=round(13.00 + _ROCHER23_LOG10_H_SHIFT, 4),
            bounds=(10.0, 16.0),
            units="dex(Msun)",
            description=(
                "Satellite normalization mass log10(M_1) (degenerate with A_s "
                "and alpha_sat; fixed per Rocher+2023 §3.3; 13.00 Msun/h)."
            ),
            fixed=True,
        ),
        ParamSpec(
            name="alpha_sat",
            default=0.81,
            bounds=(0.0, 3.0),
            units="",
            description=(
                "Non-negative satellite power-law slope alpha_sat >= 0 "
                "(Rocher+2023 Table 6: 0.81)."
            ),
        ),
    ),
)

# GHOD (Rocher+2023 Eq. 3.1 + Eq. 3.5, no-conformity default + angular density norm):
#   Nominal positive-alpha model (not a published fit): combines Rocher+2023
#   Table 2 GHOD central parameters (initial fixed Ac=1.0, log10Mc=11.89 Msun/h,
#   sigmaM=0.11, log10M0=11.72 Msun/h, log10M1=13.0 Msun/h converted to Msun at
#   h=0.6736) with nominal positive satellite slope alpha_sat=0.81 (As=0.625).
GHOD_HOD_SPEC = ModelSpec(
    name="GHOD",
    description=(
        "Gaussian central HOD (Rocher+2023 Eq. 3.1) + power-law satellite "
        "(Eq. 3.5) pure HOD model with no-conformity default. Nominal "
        "positive-alpha fiducial (not a published fit): combines Rocher+2023 "
        "Table 2 central parameters converted to Msun (h=0.6736) with "
        "alpha_sat=0.81. Survey angular density normalization is applied "
        "separately via normalize_occupation_to_dndz. Physical Bernoulli "
        "centrals require max(<N_cen>) <= 1."
    ),
    params=(
        ParamSpec(
            name="log10Mc",
            default=round(11.89 + _ROCHER23_LOG10_H_SHIFT, 4),
            bounds=(9.0, 15.0),
            units="dex(Msun)",
            description=(
                "Characteristic central halo mass log10(M_c) [Msun for "
                "use_little_h=False; Rocher+2023 Table 2: 11.89 Msun/h]."
            ),
        ),
        ParamSpec(
            name="sigmaM",
            default=0.11,
            bounds=(0.01, 2.0),
            units="dex",
            description="Log10-mass width sigma_M of Gaussian central occupation (Rocher+2023 Table 2).",
        ),
        ParamSpec(
            name="Ac",
            default=1.0,
            bounds=(1e-4, 2.0),
            units="",
            description=(
                "Initial central normalization A_c (Rocher+2023 Table 2: 1.0; "
                "fixed per §3.3 because dndz_per_deg2 rescales Ac and As jointly)."
            ),
            fixed=True,
        ),
        ParamSpec(
            name="As",
            default=0.625,
            bounds=(0.0, 10.0),
            units="",
            description=(
                "Unrescaled satellite amplitude A_s (nominal positive-alpha "
                "fiducial relative to Ac=1.0; rescaled with Ac to match dndz_per_deg2)."
            ),
        ),
        ParamSpec(
            name="log10M0",
            default=round(11.72 + _ROCHER23_LOG10_H_SHIFT, 4),
            bounds=(9.0, 15.0),
            units="dex(Msun)",
            description=(
                "Satellite cutoff halo mass log10(M_0) [Msun for "
                "use_little_h=False; Rocher+2023 Table 2: 11.72 Msun/h]."
            ),
        ),
        ParamSpec(
            name="log10M1",
            default=round(13.00 + _ROCHER23_LOG10_H_SHIFT, 4),
            bounds=(10.0, 16.0),
            units="dex(Msun)",
            description=(
                "Satellite normalization mass log10(M_1) (fixed per "
                "Rocher+2023 §3.3; 13.00 Msun/h)."
            ),
            fixed=True,
        ),
        ParamSpec(
            name="alpha_sat",
            default=0.81,
            bounds=(0.0, 3.0),
            units="",
            description="Nominal positive satellite power-law slope alpha_sat >= 0.",
        ),
    ),
)

ZHENG05_HOD_SPEC = ModelSpec(
    name="Zheng05",
    description=(
        "Zheng+2005 / Yan+2023 Eq. 2.11 step-like central occupation in "
        "natural-log scatter (sigma_lnM) + power-law satellite occupation "
        "conditioned on central presence (strict_conformity=True default), "
        "with optional z/(1+z) mass-evolution slopes (fixed to 0 by default)."
    ),
    params=(
        ParamSpec(
            name="log10Mmin",
            default=11.47,
            bounds=(8.0, 15.0),
            units="dex(Msun)",
            description="Minimum central halo mass log10(M_min) at z=0 [Msun] (Yan+2023 fiducial).",
        ),
        ParamSpec(
            name="sigma_lnM",
            default=0.40,
            bounds=(0.01, 3.0),
            units="",
            description="Central step scatter sigma_lnM in natural log ln(M) (Yan+2023 Eq. 2.11).",
        ),
        ParamSpec(
            name="log10M0",
            default=11.50,
            bounds=(8.0, 15.0),
            units="dex(Msun)",
            description="Satellite cutoff halo mass log10(M_0) [Msun].",
        ),
        ParamSpec(
            name="log10M1",
            default=12.80,
            bounds=(9.0, 16.0),
            units="dex(Msun)",
            description="Satellite normalization halo mass log10(M_1) at z=0 [Msun].",
        ),
        ParamSpec(
            name="alpha_sat",
            default=1.0,
            bounds=(0.0, 3.0),
            units="",
            description="Non-negative satellite power-law slope alpha_sat >= 0 (Zheng+2005 / Yan+2023).",
        ),
        ParamSpec(
            name="mup_Mmin",
            default=0.0,
            bounds=(-5.0, 5.0),
            units="dex",
            description="Optional z/(1+z) evolution slope for log10(M_min(z)).",
            fixed=True,
        ),
        ParamSpec(
            name="mup_M1",
            default=0.0,
            bounds=(-5.0, 5.0),
            units="dex",
            description="Optional z/(1+z) evolution slope for log10(M_1(z)).",
            fixed=True,
        ),
    ),
)


# ---------------------------------------------------------------------------
# Grid-level component wrappers & built-in HODObjects
# ---------------------------------------------------------------------------


def _desi_elg_ncen(grid: CosmologyGrid, params: Mapping[str, Any]) -> Array:
    return ncen_mhmq(
        grid.log10Mh,
        gamma=params["gamma"],
        log10Mc=params["log10Mc"],
        sigmaM=params["sigmaM"],
        Ac=params["Ac"],
    )


def _elg_nsat(grid: CosmologyGrid, params: Mapping[str, Any]) -> Array:
    return nsat_elg(
        grid.log10Mh,
        As=params["As"],
        log10M0=params["log10M0"],
        log10M1=params["log10M1"],
        alpha_sat=params["alpha_sat"],
    )


def _ghod_ncen(grid: CosmologyGrid, params: Mapping[str, Any]) -> Array:
    return ncen_ghod(
        grid.log10Mh,
        log10Mc=params["log10Mc"],
        sigmaM=params["sigmaM"],
        Ac=params["Ac"],
    )


def _zheng05_ncen(grid: CosmologyGrid, params: Mapping[str, Any]) -> Array:
    return ncen_zheng05(
        grid.log10Mh[:, None],
        log10Mmin=params["log10Mmin"],
        sigma_lnM=params["sigma_lnM"],
        z=grid.z[None, :],
        mup_Mmin=params["mup_Mmin"],
    )


def _zheng05_nsat(grid: CosmologyGrid, params: Mapping[str, Any]) -> Array:
    return nsat_zheng05(
        grid.log10Mh[:, None],
        log10M0=params["log10M0"],
        log10M1=params["log10M1"],
        alpha_sat=params["alpha_sat"],
        ncen=None,
        z=grid.z[None, :],
        mup_M1=params["mup_M1"],
    )


_BUILTIN_NSAT_FNS: frozenset[HODComponentFn] = frozenset({_elg_nsat, _zheng05_nsat})


def _call_builtin_nsat(
    nsat_fn: HODComponentFn,
    grid: CosmologyGrid,
    params: Mapping[str, Any],
    *,
    allow_negative_alpha: bool,
) -> Array:
    if nsat_fn is _elg_nsat:
        return nsat_elg(
            grid.log10Mh,
            As=params["As"],
            log10M0=params["log10M0"],
            log10M1=params["log10M1"],
            alpha_sat=params["alpha_sat"],
            allow_negative_alpha=allow_negative_alpha,
        )
    return nsat_zheng05(
        grid.log10Mh[:, None],
        log10M0=params["log10M0"],
        log10M1=params["log10M1"],
        alpha_sat=params["alpha_sat"],
        ncen=None,
        z=grid.z[None, :],
        mup_M1=params["mup_M1"],
        allow_negative_alpha=allow_negative_alpha,
    )


DESI_ELG_HOD = HODObject(
    name="DESI-ELG",
    ncen_fn=_desi_elg_ncen,
    nsat_fn=_elg_nsat,
    spec=DESI_ELG_HOD_SPEC,
    strict_conformity=True,
)

GHOD_HOD = HODObject(
    name="GHOD",
    ncen_fn=_ghod_ncen,
    nsat_fn=_elg_nsat,
    spec=GHOD_HOD_SPEC,
    strict_conformity=False,
)

ZHENG05_HOD = HODObject(
    name="Zheng05",
    ncen_fn=_zheng05_ncen,
    nsat_fn=_zheng05_nsat,
    spec=ZHENG05_HOD_SPEC,
    strict_conformity=True,
)


HOD_REGISTRY: ModelRegistry[HODObject] = ModelRegistry("hod")
HOD_REGISTRY.register("DESI-ELG", DESI_ELG_HOD, DESI_ELG_HOD_SPEC)
HOD_REGISTRY.register("GHOD", GHOD_HOD, GHOD_HOD_SPEC)
HOD_REGISTRY.register("Zheng05", ZHENG05_HOD, ZHENG05_HOD_SPEC)


def evaluate_hod(
    name: str,
    grid: CosmologyGrid,
    params: Mapping[str, Any] | None = None,
    *,
    strict_conformity: bool | None = None,
    allow_negative_alpha: bool = False,
    registry: ModelRegistry[HODObject] = HOD_REGISTRY,
) -> HODOccupation:
    """Dispatch a registered pure-JAX theoretical HOD model by name on ``grid``.

    Returns raw dimensionless occupations (decoupled from survey ``dndz``); use
    :func:`normalize_occupation_to_dndz` to rescale to a survey's angular
    redshift density ``dn / (dz ddeg^2)``.

    Enforces single-source-of-truth consistency between ``registry.get_spec(name)``
    and ``registry.get(name).spec`` (raising ``ValueError`` if a custom registry
    pairs an :class:`HODObject` with a mismatched :class:`ModelSpec`). When
    wrapping with ``jax.jit``, mark ``name``, ``strict_conformity``, and
    ``allow_negative_alpha`` (and ``registry`` if varied) as static
    (``static_argnames=("name", "strict_conformity", "allow_negative_alpha")``).

    .. warning::
       Built-in defaults (including auto-filled ``fixed=True`` ``log10M1``)
       are in physical ``Msun`` (``use_little_h=False``). On
       ``use_little_h=True`` grids, explicitly pass all mass parameters
       (including ``log10M1``) in ``Msun / h``.

    Args:
        name: Registered HOD name in ``registry`` (e.g., ``"DESI-ELG"``,
            ``"GHOD"``, ``"Zheng05"``).
        grid: :class:`CosmologyGrid`.
        params: Optional named parameter dict; if ``None``, uses
            ``registry.get_spec(name).defaults()``. Unknown keys or missing
            non-fixed keys raise ``KeyError``.
        strict_conformity: Optional boolean override for central–satellite
            conformity. If ``None``, uses the registered model's default
            (``True`` for ``"DESI-ELG"`` and ``"Zheng05"``, ``False`` for
            ``"GHOD"``).
        allow_negative_alpha: Opt-in boolean allowing ``-1.0 < alpha_sat < 0``
            with ``UserWarning`` (default ``False``).
        registry: :class:`ModelRegistry` of :class:`HODObject` entries
            (defaults to :data:`HOD_REGISTRY`).

    Returns:
        :class:`HODOccupation` with dimensionless ``ncen``, ``nsat``, and
        ``nsat_cond`` [galaxies / halo] of shape ``(NMh, Nz)`` in ``float64``.

    Raises:
        KeyError: If ``name`` is not registered, ``params`` contains unknown
            keys, or required free parameters are missing.
        TypeError: If ``params`` is not a ``Mapping`` (or ``None``), or if
            ``strict_conformity`` / ``allow_negative_alpha`` has wrong type.
        ValueError: If ``registry.get_spec(name) != registry.get(name).spec``
            or concrete parameter values violate domain constraints.
    """
    hod_obj = registry.get(name)
    reg_spec = registry.get_spec(name)
    if reg_spec != hod_obj.spec:
        raise ValueError(
            f"Registry spec mismatch for HOD model '{name}': registered spec "
            f"'{reg_spec.name}' does not equal HODObject.spec '{hod_obj.spec.name}'. "
            "Use hod_obj.with_spec(new_spec) before registering."
        )
    return hod_obj.evaluate(
        grid,
        params,
        strict_conformity=strict_conformity,
        allow_negative_alpha=allow_negative_alpha,
    )
