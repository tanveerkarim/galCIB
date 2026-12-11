"""Pure-JAX Fourier-space halo profiles and extensible profile model registry.

Implements:
- :func:`u_nfw`: Analytic Fourier transform of the truncated NFW profile with
  cancellation-free three-branch evaluation (small-``|c*q|`` Taylor series,
  exact ``Si``/``Ci`` middle branch, and large-``|q|`` auxiliary asymptotic
  expansion) accurate to ``float64`` machine precision across values and
  1st/2nd/3rd-order automatic derivatives.
- :func:`u_exp`: Overflow-free Fourier transform of the 3D exponential profile.
- :func:`u_mixed`: DESI ELG mixed exponential + rescaled-NFW satellite profile
  (Rocher+2023, arXiv:2306.06319) with clean boundary masking at ``f_exp in {0, 1}``.
- :data:`HALO_PROFILE_REGISTRY`: Self-describing :class:`ModelRegistry` mapping
  profile names (``"nfw"``, ``"exp"``, ``"mixed"`` — and future tSZ/kSZ gas
  profiles) to pure callables :data:`ProfileFn`.
"""

from collections.abc import Callable, Mapping
import math
from typing import Any

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..cosmology.grid import CosmologyGrid
from ..numerics.special import sici
from ..params.registry import ModelRegistry
from ..params.spec import ModelSpec, ParamSpec
from .structure import HaloStructure

# 32-point Gauss-Legendre quadrature nodes and weights mapped to [0, 1]
# for computing small-(c*q) NFW radial moments without catastrophic cancellation.
_GL32_T: tuple[float, ...] = (
    0.001368069075259215,
    0.007194244227365809,
    0.017618872206246805,
    0.03254696203113017,
    0.051839422116973954,
    0.07531619313371501,
    0.10275810201602881,
    0.13390894062985514,
    0.16847786653489238,
    0.20614212137961885,
    0.24655004553388532,
    0.28932436193468236,
    0.33406569885893617,
    0.38035631887393145,
    0.42776401920860174,
    0.4758461671561308,
    0.5241538328438692,
    0.5722359807913983,
    0.6196436811260685,
    0.6659343011410639,
    0.7106756380653176,
    0.7534499544661146,
    0.7938578786203812,
    0.8315221334651076,
    0.8660910593701449,
    0.8972418979839711,
    0.924683806866285,
    0.948160577883026,
    0.9674530379688698,
    0.9823811277937532,
    0.9928057557726342,
    0.9986319309247408,
)
_GL32_W: tuple[float, ...] = (
    0.003509305004735253,
    0.008137197365452872,
    0.012696032654631012,
    0.017136931456510882,
    0.021417949011113418,
    0.025499029631188046,
    0.029342046739267783,
    0.03291111138818084,
    0.03617289705442417,
    0.039096947893535114,
    0.041655962113473353,
    0.04382604650220189,
    0.04558693934788189,
    0.046922199540402255,
    0.047819360039637354,
    0.04827004425736383,
    0.04827004425736383,
    0.047819360039637354,
    0.046922199540402255,
    0.04558693934788189,
    0.04382604650220189,
    0.041655962113473353,
    0.039096947893535114,
    0.03617289705442417,
    0.03291111138818084,
    0.029342046739267783,
    0.025499029631188046,
    0.021417949011113418,
    0.017136931456510882,
    0.012696032654631012,
    0.008137197365452872,
    0.003509305004735253,
)

# Taylor order for small-(c*q) NFW expansion: at |c*q| = 0.5, the n=7 term is < 5e-17.
_NFW_TAYLOR_NMAX = 7
_NFW_SMALL_CQ_THRESHOLD = 0.5
# Large-|q| asymptotic threshold: for |q| >= 100, the 7-term auxiliary (f, g)
# expansion has truncation error < 1e-16 and eliminates O(1/q) and small-c cancellation.
_NFW_ASYMP_Q_THRESHOLD = 100.0
_NFW_SMALL_C_THRESHOLD = 0.1

# Asymptotic coefficients for auxiliary functions in u_nfw at |q| >= 100:
#   g(x) - 1/x^2 = sum_{k=1}^7 (-1)^k (2k+1)! / x^(2k+2)
#   f(x) - 1/x   = sum_{k=1}^7 (-1)^k (2k)!   / x^(2k+1)
_NFW_DG_COEFFS: tuple[float, ...] = tuple(
    float(((-1) ** k) * math.factorial(2 * k + 1)) for k in range(1, 8)
)
_NFW_DF_COEFFS: tuple[float, ...] = tuple(
    float(((-1) ** k) * math.factorial(2 * k)) for k in range(1, 8)
)
# Taylor coefficients for m(c) / c^2 = sum_{k=0}^{11} (-1)^k (k+1)/(k+2) c^k for c < 0.1.
_NFW_MC_SMALL_COEFFS: tuple[float, ...] = tuple(
    ((-1) ** k) * (k + 1) / (k + 2) for k in range(12)
)


def _nfw_mass_norm(c: Array) -> Array:
    """Compute ``m(c) = ln(1 + c) - c / (1 + c)`` without small-``c`` cancellation."""
    is_tiny = c < _NFW_SMALL_C_THRESHOLD
    c_small = jnp.where(is_tiny, c, 0.0)
    poly = jnp.zeros_like(c_small)
    for coeff in reversed(_NFW_MC_SMALL_COEFFS):
        poly = poly * c_small + coeff
    m_small = c_small * c_small * poly

    c_large = jnp.where(is_tiny, 1.0, c)
    m_large = jnp.log1p(c_large) - c_large / (1.0 + c_large)
    return jnp.where(is_tiny, m_small, m_large)


def _nfw_small_cq_moments(c: Array) -> tuple[Array, ...]:
    """Compute small-``|c*q|`` Taylor moments ``a_1(c), ..., a_7(c)``.

    Satisfies ``u_NFW(q, c) = 1 + sum_{n=1}^{7} a_n(c) * (c * q)^(2n)``.

    Uses two cancellation- and underflow-free parameterizations on 32-point
    Gauss-Legendre nodes:
    - For ``c < 0.1``: linear variable ``x = c * t`` where ``c^2`` cancels
      analytically out of ``a_n(c)`` (eliminating ``c -> 0`` underflow and
      ``expm1(u)/c`` higher-order AD loss).
    - For ``c >= 0.1``: log variable ``u = t * ln(1 + c)`` where
      ``x / (1 + x)^2 dx = (1 - exp(-u)) du``.

    Evaluated purely on ``c`` (shape ``(NMh, Nz)`` in standard grid calls) to
    avoid allocating any extra wavenumber dimension.
    """
    t = jnp.asarray(_GL32_T, dtype=jnp.float64)
    w = jnp.asarray(_GL32_W, dtype=jnp.float64)

    is_small_c = c < _NFW_SMALL_C_THRESHOLD

    # Small-c branch (x = c * t): c^2 cancels analytically between numerator & denom.
    c_s = jnp.where(is_small_c, c, 0.0)
    one_p_ct = 1.0 + c_s[..., None] * t
    kern_s = (t / (one_p_ct * one_p_ct)) * w
    denom_s = jnp.sum(kern_s, axis=-1)
    t2 = t * t

    # Standard-c branch (u = t * ln(1 + c)): smooth for c >= 0.1.
    c_l = jnp.where(is_small_c, 1.0, c)
    log1p_c = jnp.log1p(c_l)
    u = log1p_c[..., None] * t
    kern_l = (-jnp.expm1(-u)) * w
    denom_l = jnp.sum(kern_l, axis=-1)
    r_u = jnp.expm1(u) / c_l[..., None]
    r_u2 = r_u * r_u

    coeffs: list[Array] = []
    pow_s = jnp.ones_like(t)
    pow_l = jnp.ones_like(r_u)
    for n in range(1, _NFW_TAYLOR_NMAX + 1):
        sign_inv_fact = ((-1) ** n) / math.factorial(2 * n + 1)
        pow_s = pow_s * t2
        pow_l = pow_l * r_u2
        a_s = sign_inv_fact * (jnp.sum(pow_s * kern_s, axis=-1) / denom_s)
        a_l = sign_inv_fact * (jnp.sum(pow_l * kern_l, axis=-1) / denom_l)
        coeffs.append(jnp.where(is_small_c, a_s, a_l))

    return tuple(coeffs)


def _eval_horner(x: Array, coeffs: tuple[float, ...]) -> Array:
    """Evaluate polynomial ``sum_k coeffs[k] * x^k`` via Horner's method."""
    acc = jnp.zeros_like(x)
    for coeff in reversed(coeffs):
        acc = acc * x + coeff
    return acc


def _u_nfw_asymptotic_num(q_abs: Array, c: Array) -> Array:
    """Cancellation-free NFW numerator for ``q_abs >= 100`` via auxiliary ``(f, g)``.

    Uses the exact identity
    ``N(q, c) = g(q) - g((1+c)q) cos(cq) + (f((1+c)q) - 1/((1+c)q)) sin(cq)``
    with ``1 - cos(cq) = 2 sin^2(cq/2)``, eliminating both ``O(1/q)``
    cancellation at large ``q`` and ``O(c)`` cancellation when ``c << 1``.
    """
    one_plus_c = 1.0 + c
    q1 = one_plus_c * q_abs
    cq = c * q_abs

    inv_q = 1.0 / q_abs
    inv_q2 = inv_q * inv_q
    inv_q1 = 1.0 / q1
    inv_q1_2 = inv_q1 * inv_q1

    sin_half = jnp.sin(0.5 * cq)
    one_m_cos = 2.0 * sin_half * sin_half
    cos_cq = jnp.cos(cq)
    sin_cq = jnp.sin(cq)

    # Leading O(1/q^2) term free of cancellation even for c = 1e-6, q = 1e6.
    c_factor = (c * (2.0 + c)) / (one_plus_c * one_plus_c)
    lead = (one_m_cos + c_factor * cos_cq) * inv_q2

    dg_q = (inv_q2 * inv_q2) * _eval_horner(inv_q2, _NFW_DG_COEFFS)
    dg_q1 = (inv_q1_2 * inv_q1_2) * _eval_horner(inv_q1_2, _NFW_DG_COEFFS)
    df_q1 = (inv_q1_2 * inv_q1) * _eval_horner(inv_q1_2, _NFW_DF_COEFFS)

    return lead + dg_q - dg_q1 * cos_cq + df_q1 * sin_cq


def u_nfw(
    k: ArrayLike,
    c: ArrayLike,
    r_s: ArrayLike,
    lambda_NFW: ArrayLike = 1.0,
) -> Array:
    """Fourier transform of the truncated NFW halo profile ``u_NFW(k, M_h, z)``.

    Implements Eq. 2.14 of arXiv:2310.10848 with ELG scale-radius rescaling
    ``r_s -> r_s / lambda_NFW`` at fixed ``c`` (arXiv:2306.06319, Sec. 7.7;
    note that fixing ``c`` rescales the truncation radius to
    ``R_max = c * r_s / lambda_NFW = R_Delta / lambda_NFW``, matching legacy
    ``satprofile.default_models.compute_unfw``):

    .. math::
        u_{\\rm NFW}(q, c) = \\frac{\\cos q [\\mathrm{Ci}((1+c)q) - \\mathrm{Ci}(q)]
        + \\sin q [\\mathrm{Si}((1+c)q) - \\mathrm{Si}(q)]
        - \\sin(cq)/((1+c)q)}{\\ln(1+c) - c/(1+c)},
        \\qquad q = \\frac{|k| r_s}{\\lambda_{\\rm NFW}}.

    Uses three seamlessly spliced branches with double-``jnp.where`` AD safety:
    1. ``|c * q| <= 0.5`` (including ``k = 0``): 7-term even-power Taylor series
       in ``(c * q)^2`` (exact ``u(0) = 1``, exact even symmetry ``u(-k) = u(k)``).
    2. ``|c * q| > 0.5`` and ``|q| < 100``: exact analytic ``Si``/``Ci`` formula.
    3. ``|c * q| > 0.5`` and ``|q| >= 100``: 7-term auxiliary ``(f, g)``
       asymptotic expansion eliminating large-``q`` and small-``c`` cancellation,
       with exact ``0.0`` limit (and zero gradient) at ``|k| = inf``.

    Args:
        k: Wavenumber array [``Mpc^-1`` or ``h Mpc^-1``] (typically ``k >= 0``;
            even symmetry ``u(-k) = u(k)`` is preserved), broadcastable with
            ``c`` and ``r_s`` (e.g., shape ``(Nk, 1, 1)`` or ``(Nk, NMh, Nz)``).
        c: Halo concentration [dimensionless], strictly positive (e.g., shape
            ``(NMh, Nz)``).
        r_s: Scale radius ``R_Delta / c`` [``Mpc`` or ``Mpc / h`` matching ``k``],
            strictly positive.
        lambda_NFW: NFW scale-radius rescaling factor [dimensionless], strictly
            positive (default ``1.0``).

    Returns:
        Normalized Fourier halo profile ``u_NFW`` [dimensionless], with
        ``u_NFW(k=0) = 1``. Broadcast shape of ``(k, c, r_s, lambda_NFW)``.
    """
    k_arr = jnp.asarray(k, dtype=jnp.float64)
    c_arr = jnp.asarray(c, dtype=jnp.float64)
    rs_arr = jnp.asarray(r_s, dtype=jnp.float64)
    lam_arr = jnp.asarray(lambda_NFW, dtype=jnp.float64)

    q_signed = k_arr * (rs_arr / lam_arr)
    q_abs = jnp.abs(q_signed)
    is_inf_q = jnp.isinf(q_abs)
    # Guard q_signed before multiplying by c_arr so d(c * q)/dc never sees inf at |k|=inf.
    q_finite = jnp.where(is_inf_q, 0.0, q_signed)
    cq_signed = c_arr * q_finite
    cq_abs = jnp.abs(cq_signed)

    is_small = (~is_inf_q) & (cq_abs <= _NFW_SMALL_CQ_THRESHOLD)
    is_asymp = (~is_small) & (~is_inf_q) & (q_abs >= _NFW_ASYMP_Q_THRESHOLD)
    is_mid = (~is_small) & (~is_inf_q) & (~is_asymp)

    # Compute mass normalization and small-(c*q) Taylor moments on c_arr only.
    # Guard m_c in inactive branches so tiny c (m_c -> 0) never leaks 0 * inf in d/dc.
    m_c = _nfw_mass_norm(c_arr)
    m_c_safe = jnp.where(is_small | is_inf_q | (m_c == 0.0), 1.0, m_c)
    moment_coeffs = _nfw_small_cq_moments(c_arr)

    # Branch 1: |c*q| <= 0.5 using signed cq^2 (smooth at k = 0 without abs VJP).
    cq_small = jnp.where(is_small, cq_signed, 0.0)
    cq2 = cq_small * cq_small
    acc = jnp.zeros_like(cq2)
    for a_n in reversed(moment_coeffs):
        acc = (acc + a_n) * cq2
    u_small = 1.0 + acc

    # Branch 2: |c*q| > 0.5 and |q| < 100 (exact analytic Si/Ci formula).
    q_mid = jnp.where(is_mid, q_abs, 1.0)
    one_plus_c = 1.0 + c_arr
    opcq = one_plus_c * q_mid
    si_q, ci_q = sici(q_mid)
    si_opcq, ci_opcq = sici(opcq)
    num_mid = (
        jnp.cos(q_mid) * (ci_opcq - ci_q)
        + jnp.sin(q_mid) * (si_opcq - si_q)
        - jnp.sin(c_arr * q_mid) / opcq
    )
    u_mid = num_mid / m_c_safe

    # Branch 3: |c*q| > 0.5 and |q| >= 100 (cancellation-free asymptotic form).
    q_asymp = jnp.where(is_asymp, q_abs, _NFW_ASYMP_Q_THRESHOLD)
    u_asymp = _u_nfw_asymptotic_num(q_asymp, c_arr) / m_c_safe

    u_finite = jnp.where(is_small, u_small, jnp.where(is_asymp, u_asymp, u_mid))
    return jnp.where(is_inf_q, 0.0, u_finite)


def u_exp(
    k: ArrayLike,
    r_s: ArrayLike,
    tau_exp: ArrayLike,
) -> Array:
    """Fourier transform of the 3D exponential profile ``p(r) ~ exp(-r / (tau_exp * r_s))``.

    Evaluates ``u_exp(k) = [1 + (tau_exp * r_s * k)^2]^(-2)`` using the
    reciprocal form ``[r / (1 + r)]^2`` with ``r = 1 / x^2`` for ``|x| > 1`` so
    neither forward values nor 1st/2nd/3rd-order automatic derivatives overflow
    for arbitrarily large ``|x|`` or ``+/-inf``.

    Args:
        k: Wavenumber array [``Mpc^-1`` or ``h Mpc^-1``].
        r_s: Halo scale radius [``Mpc`` or ``Mpc / h`` matching ``k``].
        tau_exp: Exponential scale-length parameter in units of ``r_s``
            [dimensionless].

    Returns:
        Normalized Fourier profile ``u_exp`` [dimensionless], with
        ``u_exp(k=0) = 1``.
    """
    k_arr = jnp.asarray(k, dtype=jnp.float64)
    rs_arr = jnp.asarray(r_s, dtype=jnp.float64)
    tau_arr = jnp.asarray(tau_exp, dtype=jnp.float64)

    x = tau_arr * rs_arr * k_arr
    abs_x = jnp.abs(x)
    is_inf = jnp.isinf(abs_x)
    is_large = (~is_inf) & (abs_x > 1.0)

    # |x| <= 1: direct (1 + x^2)^(-2)
    x_small = jnp.where(is_large | is_inf, 0.0, x)
    denom = 1.0 + x_small * x_small
    u_small = 1.0 / (denom * denom)

    # |x| > 1: r = 1/x^2 in (0, 1); underflows cleanly to 0 with zero AD overflow.
    x_large = jnp.where(is_large, x, 1.0)
    inv_x = 1.0 / x_large
    r = inv_x * inv_x
    frac = r / (1.0 + r)
    u_large = frac * frac

    return jnp.where(is_inf, 0.0, jnp.where(is_large, u_large, u_small))


def u_mixed(
    k: ArrayLike,
    c: ArrayLike,
    r_s: ArrayLike,
    *,
    f_exp: ArrayLike,
    tau_exp: ArrayLike,
    lambda_NFW: ArrayLike,
) -> Array:
    """Fourier transform of the DESI ELG mixed exponential + NFW satellite profile.

    Implements Rocher et al. (2023, arXiv:2306.06319):
    ``u_mixed(k) = f_exp * u_exp(k; tau_exp) + (1 - f_exp) * u_NFW(k; lambda_NFW)``.

    Masks exact boundary weights ``f_exp == 0`` and ``f_exp == 1`` to prevent
    any ``0 * NaN`` leakage from an unused branch.

    Args:
        k: Wavenumber array [``Mpc^-1`` or ``h Mpc^-1``].
        c: Halo concentration [dimensionless].
        r_s: Halo scale radius [``Mpc`` or ``Mpc / h`` matching ``k``].
        f_exp: Fraction of satellites following the exponential profile
            [dimensionless, in ``[0, 1]``].
        tau_exp: Exponential profile scale length in units of ``r_s``
            [dimensionless].
        lambda_NFW: NFW scale-radius rescaling factor [dimensionless].

    Returns:
        Normalized Fourier profile ``u_mixed`` [dimensionless], with
        ``u_mixed(k=0) = 1``.
    """
    f_arr = jnp.asarray(f_exp, dtype=jnp.float64)
    unfw = u_nfw(k, c, r_s, lambda_NFW=lambda_NFW)
    uexp = u_exp(k, r_s, tau_exp=tau_exp)

    # Guard exact 0 and 1 endpoints while keeping exact gradient d/df = uexp - unfw.
    is_zero = f_arr == 0.0
    is_one = f_arr == 1.0
    exp_term = jnp.where(is_zero, 0.0, f_arr * uexp)
    nfw_term = jnp.where(is_one, 0.0, (1.0 - f_arr) * unfw)
    return exp_term + nfw_term


# ---------------------------------------------------------------------------
# Named-parameter ModelSpecs & extensible HALO_PROFILE_REGISTRY
# ---------------------------------------------------------------------------

NFW_PROFILE_SPEC = ModelSpec(
    name="nfw",
    description="Truncated NFW Fourier halo profile (optional scale-radius rescaling lambda_NFW).",
    params=(
        ParamSpec(
            name="lambda_NFW",
            default=1.0,
            bounds=(0.01, 10.0),
            units="",
            description="NFW scale-radius rescaling factor r_s -> r_s / lambda_NFW",
            fixed=True,
        ),
    ),
)

EXP_PROFILE_SPEC = ModelSpec(
    name="exp",
    description="3D exponential Fourier halo profile u(k) = [1 + (tau_exp * r_s * k)^2]^(-2).",
    params=(
        ParamSpec(
            name="tau_exp",
            default=5.21965594,
            bounds=(0.01, 100.0),
            units="",
            description="Exponential profile scale length in units of r_s",
        ),
    ),
)

MIXED_PROFILE_SPEC = ModelSpec(
    name="mixed",
    description="DESI ELG mixed exponential + rescaled-NFW satellite profile (arXiv:2306.06319).",
    params=(
        ParamSpec(
            name="f_exp",
            default=0.31701458,
            bounds=(0.0, 1.0),
            units="",
            description="Fraction of satellites following the exponential profile",
        ),
        ParamSpec(
            name="tau_exp",
            default=5.21965594,
            bounds=(0.01, 100.0),
            units="",
            description="Exponential profile scale length in units of r_s",
        ),
        ParamSpec(
            name="lambda_NFW",
            default=0.08534324,
            bounds=(0.01, 10.0),
            units="",
            description="NFW scale-radius rescaling factor r_s -> r_s / lambda_NFW",
        ),
    ),
)


def nfw_profile(
    grid: CosmologyGrid,
    structure: HaloStructure,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Evaluate the NFW profile on the ``(Nk, NMh, Nz)`` cosmology grid.

    Args:
        grid: :class:`CosmologyGrid` supplying ``k`` of shape ``(Nk,)``.
        structure: Precomputed :class:`HaloStructure` supplying ``c`` and ``r_s``
            of shape ``(NMh, Nz)``.
        params: Optional named parameter dict containing ``"lambda_NFW"``
            (defaults to ``1.0``).

    Returns:
        Profile array ``u_NFW(k, M_h, z)`` of shape ``(Nk, NMh, Nz)``
        [dimensionless].
    """
    lam = 1.0 if params is None else params.get("lambda_NFW", 1.0)
    return u_nfw(grid.k[:, None, None], structure.c, structure.r_s, lambda_NFW=lam)


def exp_profile(
    grid: CosmologyGrid,
    structure: HaloStructure,
    params: Mapping[str, Any],
) -> Array:
    """Evaluate the 3D exponential profile on the ``(Nk, NMh, Nz)`` grid.

    Args:
        grid: :class:`CosmologyGrid` supplying ``k`` of shape ``(Nk,)``.
        structure: Precomputed :class:`HaloStructure` supplying ``r_s`` of shape
            ``(NMh, Nz)``.
        params: Named parameter dict containing ``"tau_exp"``.

    Returns:
        Profile array ``u_exp(k, M_h, z)`` of shape ``(Nk, NMh, Nz)``
        [dimensionless].
    """
    return u_exp(grid.k[:, None, None], structure.r_s, tau_exp=params["tau_exp"])


def mixed_profile(
    grid: CosmologyGrid,
    structure: HaloStructure,
    params: Mapping[str, Any],
) -> Array:
    """Evaluate the DESI ELG mixed profile on the ``(Nk, NMh, Nz)`` grid.

    Args:
        grid: :class:`CosmologyGrid` supplying ``k`` of shape ``(Nk,)``.
        structure: Precomputed :class:`HaloStructure` supplying ``c`` and ``r_s``
            of shape ``(NMh, Nz)``.
        params: Named parameter dict containing ``"f_exp"``, ``"tau_exp"``, and
            ``"lambda_NFW"``.

    Returns:
        Profile array ``u_mixed(k, M_h, z)`` of shape ``(Nk, NMh, Nz)``
        [dimensionless].
    """
    return u_mixed(
        grid.k[:, None, None],
        structure.c,
        structure.r_s,
        f_exp=params["f_exp"],
        tau_exp=params["tau_exp"],
        lambda_NFW=params["lambda_NFW"],
    )


ProfileFn = Callable[[CosmologyGrid, HaloStructure, Mapping[str, Any]], Array]

HALO_PROFILE_REGISTRY: ModelRegistry[ProfileFn] = ModelRegistry("halo_profile")
HALO_PROFILE_REGISTRY.register("nfw", nfw_profile, NFW_PROFILE_SPEC)
HALO_PROFILE_REGISTRY.register("exp", exp_profile, EXP_PROFILE_SPEC)
HALO_PROFILE_REGISTRY.register("mixed", mixed_profile, MIXED_PROFILE_SPEC)


def evaluate_profile(
    name: str,
    grid: CosmologyGrid,
    structure: HaloStructure,
    params: Mapping[str, Any] | None = None,
    *,
    registry: ModelRegistry[ProfileFn] = HALO_PROFILE_REGISTRY,
) -> Array:
    """Dispatch a registered halo profile by name and return ``(Nk, NMh, Nz)``.

    When wrapping with ``jax.jit``, mark ``name`` (and ``registry`` if varied)
    as static (``static_argnames=("name",)``).

    Args:
        name: Registered profile name in ``registry`` (e.g., ``"nfw"``,
            ``"exp"``, ``"mixed"``).
        grid: :class:`CosmologyGrid`.
        structure: Precomputed :class:`HaloStructure`.
        params: Optional named parameter dict; if ``None``, uses model defaults
            from ``registry.get_spec(name).defaults()``.
        registry: :class:`ModelRegistry` to dispatch against (defaults to
            :data:`HALO_PROFILE_REGISTRY`).

    Returns:
        Fourier halo profile ``u(k, M_h, z)`` of shape ``(Nk, NMh, Nz)``
        [dimensionless].
    """
    fn = registry.get(name)
    resolved = registry.get_spec(name).defaults() if params is None else params
    return fn(grid, structure, resolved)
