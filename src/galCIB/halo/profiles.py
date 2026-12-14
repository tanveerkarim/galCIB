"""Pure-JAX Fourier-space halo profiles and extensible profile model registry.

Implements:
- :func:`u_nfw`: Analytic Fourier transform of the truncated NFW profile with
  cancellation-free three-branch evaluation (small-``|c*q|`` Taylor series,
  exact ``Si``/``Ci`` middle branch, and large-``|q|`` auxiliary asymptotic
  expansion). Defaults to Rocher+2023 (arXiv:2306.06319 §7.5) fixed-``r_vir``
  scale-radius rescaling (``r_s -> r_s / lambda_NFW``, ``c -> lambda_NFW * c``),
  with ``truncation_convention="legacy_fixed_c"`` available for legacy
  :class:`SatProfile` parity.
- :func:`u_exp`: Overflow- and cancellation-free Fourier transform of the
  exponential satellite profile. Defaults to Rocher+2023 Eq. 7.7 / Fig. 16
  1D radial shell distribution ``dN/dr ~ exp(-r / (tau * r_s))`` whose 3D
  Fourier transform is ``arctan(x) / x`` (``exp_convention="rocher1d"``), with
  the 3D density variant ``n(r) ~ exp(-r / (tau * r_s))`` -> ``(1 + x^2)^(-2)``
  available via ``exp_convention="legacy_density3d"``.
- :func:`u_mixed`: DESI ELG mixed exponential + rescaled-NFW satellite profile
  (Rocher+2023, arXiv:2306.06319, Table 6 defaults) with exact endpoint values
  and exact derivatives at ``f_exp in {0, 1}``.
- :data:`HALO_PROFILE_REGISTRY`: Self-describing :class:`ModelRegistry` mapping
  profile names (``"nfw"``, ``"exp"``, ``"mixed"`` — and future tSZ/kSZ gas
  profiles) to pure callables :data:`ProfileFn`.

See ``docs/HALO_PROFILE_DERIVATIONS.tex`` and ``docs/LEGACY_PHYSICS_LEDGER.md``
for full derivations and legacy provenance.
"""

from collections.abc import Callable, Mapping
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..cosmology.grid import CosmologyGrid
from ..numerics.special import sici
from ..params.registry import ModelRegistry
from ..params.spec import ModelSpec, ParamSpec
from .structure import HaloStructure

# 32-point Gauss-Legendre quadrature nodes and weights mapped to [0, 1],
# computed at 60-digit precision and correctly rounded to IEEE 754 float64.
_GL32_T: tuple[float, ...] = (
    0.0013680690752592183,
    0.007194244227365833,
    0.017618872206246784,
    0.03254696203113015,
    0.05183942211697394,
    0.07531619313371501,
    0.1027581020160288,
    0.13390894062985517,
    0.1684778665348924,
    0.20614212137961885,
    0.2465500455338853,
    0.2893243619346823,
    0.33406569885893617,
    0.38035631887393145,
    0.42776401920860174,
    0.4758461671561308,
    0.5241538328438692,
    0.5722359807913983,
    0.6196436811260685,
    0.6659343011410638,
    0.7106756380653176,
    0.7534499544661147,
    0.7938578786203812,
    0.8315221334651076,
    0.8660910593701449,
    0.8972418979839712,
    0.9246838068662849,
    0.9481605778830261,
    0.9674530379688698,
    0.9823811277937532,
    0.9928057557726342,
    0.9986319309247408,
)
_GL32_W: tuple[float, ...] = (
    0.003509305004735048,
    0.008137197365452835,
    0.01269603265463103,
    0.017136931456510716,
    0.02141794901111334,
    0.025499029631188087,
    0.029342046739267772,
    0.032911111388180925,
    0.03617289705442425,
    0.039096947893535156,
    0.041655962113473374,
    0.043826046502201906,
    0.045586939347881945,
    0.04692219954040228,
    0.04781936003963743,
    0.0482700442573639,
    0.0482700442573639,
    0.04781936003963743,
    0.04692219954040228,
    0.045586939347881945,
    0.043826046502201906,
    0.041655962113473374,
    0.039096947893535156,
    0.03617289705442425,
    0.032911111388180925,
    0.029342046739267772,
    0.025499029631188087,
    0.02141794901111334,
    0.017136931456510716,
    0.01269603265463103,
    0.008137197365452835,
    0.003509305004735048,
)

# Taylor order for small-(c*q) NFW expansion: at |c*q| = 0.5, the n=7 term is < 5e-17.
_NFW_TAYLOR_NMAX = 7
_NFW_SMALL_CQ_THRESHOLD = 0.5
# Large-|q| asymptotic threshold: for |q| >= 100, the 7-term auxiliary (f, g)
# expansion has truncation error < 4e-18 and eliminates O(1/q) cancellation.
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
# Taylor coefficients for m(c) / c^2 = sum_{k=0}^{17} (-1)^k (k+1)/(k+2) c^k for c < 0.1.
# First omitted term at c = 0.1 is (19/20) * 10^-18 < eps_float64.
_NFW_MC_SMALL_COEFFS: tuple[float, ...] = tuple(
    ((-1) ** k) * (k + 1) / (k + 2) for k in range(18)
)

# Small-|x| Maclaurin coefficients for arctan(x)/x = sum_{n=0}^{16} (-1)^n/(2n+1) x^(2n).
# First omitted term at |x| = 0.25 is 0.25^34 / 35 ~ 9.7e-23 (3rd deriv < 1e-17),
# keeping the XLA graph compact while giving < 5e-14 accuracy through 3rd-order AD.
_ATANX_SMALL_THRESHOLD = 0.25
_ATANX_SMALL_COEFFS: tuple[float, ...] = tuple(
    ((-1) ** n) / (2 * n + 1) for n in range(17)
)

_VALID_TRUNCATION_CONVENTIONS = ("fixed_rvir", "legacy_fixed_c")
_VALID_EXP_CONVENTIONS = ("rocher1d", "legacy_density3d")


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
    y_l = jnp.expm1(u) / c_l[..., None]
    y2_l = y_l * y_l

    coeffs: list[Array] = []
    pow_s = jnp.ones_like(t)
    pow_l = jnp.ones_like(y2_l)
    for n in range(1, _NFW_TAYLOR_NMAX + 1):
        pow_s = pow_s * t2
        pow_l = pow_l * y2_l
        pref = ((-1.0) ** n) / float(math.factorial(2 * n + 1))
        a_s = pref * (jnp.sum(kern_s * pow_s, axis=-1) / denom_s)
        a_l = pref * (jnp.sum(kern_l * pow_l, axis=-1) / denom_l)
        coeffs.append(jnp.where(is_small_c, a_s, a_l))
    return tuple(coeffs)


def _u_nfw_asymptotic_num(q: Array, c: Array) -> Array:
    """Cancellation-free numerator of ``u_NFW(q, c)`` for ``|q| >= 100``.

    Using auxiliary functions ``f(x) = Ci(x) sin(x) - (Si(x) - pi/2) cos(x)``
    and ``g(x) = -Ci(x) cos(x) - (Si(x) - pi/2) sin(x)`` with ``q1 = (1 + c) q``:

    ``cos(q)[Ci(q1) - Ci(q)] + sin(q)[Si(q1) - Si(q)] - sin(cq) / q1``
      ``= g(q) - g(q1) cos(cq) + (f(q1) - 1/q1) sin(cq)``.

    Both ``g(x) - 1/x^2`` and ``f(x) - 1/x`` have non-cancelling asymptotic
    series in ``1/x^2``, and the leading ``1/q^2`` term is factored explicitly:
    ``1/q^2 - cos(cq)/q1^2 = [(1 + c)^2 - cos(cq)] / q1^2``.
    """
    one_plus_c = 1.0 + c
    q1 = one_plus_c * q

    inv_q2 = 1.0 / (q * q)
    inv_q1 = 1.0 / q1
    inv_q1_2 = inv_q1 * inv_q1

    # dg(x) = g(x) - 1/x^2 = sum_{k=1}^7 (-1)^k (2k+1)! / x^(2k+2)
    # df(x) = f(x) - 1/x   = sum_{k=1}^7 (-1)^k (2k)!   / x^(2k+1)
    dg_q = jnp.zeros_like(inv_q2)
    dg_q1 = jnp.zeros_like(inv_q1_2)
    df_q1 = jnp.zeros_like(inv_q1_2)
    for cg, cf in zip(reversed(_NFW_DG_COEFFS), reversed(_NFW_DF_COEFFS)):
        dg_q = dg_q * inv_q2 + cg
        dg_q1 = dg_q1 * inv_q1_2 + cg
        df_q1 = df_q1 * inv_q1_2 + cf
    dg_q = dg_q * (inv_q2 * inv_q2)
    dg_q1 = dg_q1 * (inv_q1_2 * inv_q1_2)
    df_q1 = df_q1 * (inv_q1_2 * inv_q1)

    cq = c * q
    cos_cq = jnp.cos(cq)
    sin_cq = jnp.sin(cq)

    # Exact cancellation-free leading term: 1/q^2 - cos(cq)/q1^2
    # = (c^2 + 2c + 2 sin^2(cq/2)) / q1^2
    sin_half_cq = jnp.sin(0.5 * cq)
    lead = (c * (c + 2.0) + 2.0 * sin_half_cq * sin_half_cq) * inv_q1_2
    return lead + dg_q - dg_q1 * cos_cq + df_q1 * sin_cq


def u_nfw(
    k: ArrayLike,
    c: ArrayLike,
    r_s: ArrayLike,
    lambda_NFW: ArrayLike = 1.0,
    *,
    truncation_convention: str = "fixed_rvir",
) -> Array:
    """Analytic Fourier transform of the truncated NFW halo profile.

    Computes the normalized 3D Fourier transform of an NFW density profile
    truncated at ``R_max = c_eff * r_s_eff`` (with ``u_NFW(k=0) = 1``):

    ``u_NFW(q, c_eff) = [cos(q)(Ci((1+c_eff)q) - Ci(q))``
    ``                   + sin(q)(Si((1+c_eff)q) - Si(q))``
    ``                   - sin(c_eff*q) / ((1+c_eff)q)] / m(c_eff)``

    where ``q = k * r_s_eff`` and ``m(c_eff) = ln(1 + c_eff) - c_eff/(1 + c_eff)``.

    .. note::
        **``lambda_NFW`` truncation convention (``truncation_convention``):**
        - ``"fixed_rvir"`` (default, canonical Rocher+2023 arXiv:2306.06319
          §7.5 p. 24): Squeezes ``r_s -> r_s / lambda_NFW`` while holding the
          halo truncation radius ``R_max = r_vir = c * r_s`` fixed, so the
          dimensionless cutoff becomes ``c_eff = lambda_NFW * c`` (and
          ``c_eff * q = k * r_vir`` is unchanged). See
          ``docs/HALO_PROFILE_DERIVATIONS.tex`` §3 for the full algebraic
          comparison against Rocher+2023 Fig. 16.
        - ``"legacy_fixed_c"``: Legacy ``galCIB.satprofile`` convention holding
          ``c_eff = c`` fixed under ``r_s -> r_s / lambda_NFW``, which shifts
          the truncation radius to ``R_max' = r_vir / lambda_NFW``. Used
          strictly for legacy :class:`SatProfile` parity.
        When ``lambda_NFW == 1.0``, both conventions are identical.

    Uses three smooth branches to avoid cancellation across all scales:
    - ``|c_eff * q| <= 0.5``: 7th-order even Taylor series in ``(c_eff * q)^2``
      with 32-point Gauss-Legendre moments (error ``< 1e-16`` in values and
      ``<= 4e-15`` in 1st–3rd derivatives).
    - ``|c_eff * q| > 0.5`` and ``|q| < 100``: exact analytic ``Si``/``Ci``
      expression (for ``c_eff in [1, 30]``: error ``<= 2e-14`` for ``q < 10``,
      rising to ``<= 3.4e-12`` in values and ``<= 1.5e-11`` in 1st–3rd
      derivatives over ``q in [30, 100)``; for extreme tiny ``c_eff < 0.1``
      reached only at small ``lambda_NFW`` under ``"fixed_rvir"``, higher-order
      derivatives in this middle branch degrade to ``~3.6e-4`` at 3rd order).
    - ``|c_eff * q| > 0.5`` and ``|q| >= 100``: 7-term auxiliary ``(f, g)``
      asymptotic expansion (error ``<= 3e-15``).
    - ``|q| == inf``: exact ``0.0`` with zero finite reverse-mode gradients
      w.r.t. all arguments (inputs are sanitized before forming ``q``).

    Args:
        k: Wavenumber array [``Mpc^-1`` or ``h Mpc^-1``].
        c: Halo concentration ``c = R_Delta / r_s`` [dimensionless], strictly
            positive.
        r_s: Halo scale radius [``Mpc`` or ``Mpc / h`` matching ``k``],
            strictly positive.
        lambda_NFW: NFW scale-radius rescaling factor ``r_s -> r_s / lambda_NFW``
            [dimensionless], strictly positive (default ``1.0``).
        truncation_convention: ``"fixed_rvir"`` (default, Rocher+2023 §7.5) or
            ``"legacy_fixed_c"`` (legacy :class:`SatProfile` parity).

    Returns:
        Normalized Fourier profile ``u_NFW`` [dimensionless] with broadcast
        shape of ``(k, c, r_s, lambda_NFW)``.

    Raises:
        ValueError: If ``truncation_convention`` is not recognized.
    """
    if truncation_convention not in _VALID_TRUNCATION_CONVENTIONS:
        raise ValueError(
            f"truncation_convention must be one of "
            f"{_VALID_TRUNCATION_CONVENTIONS}, got {truncation_convention!r}."
        )

    k_arr = jnp.asarray(k, dtype=jnp.float64)
    c_arr = jnp.asarray(c, dtype=jnp.float64)
    rs_arr = jnp.asarray(r_s, dtype=jnp.float64)
    lam_arr = jnp.asarray(lambda_NFW, dtype=jnp.float64)

    c_eff = (
        lam_arr * c_arr if truncation_convention == "fixed_rvir" else c_arr
    )

    # Detect non-finite q / c*q via stop_gradient and sanitize inputs BEFORE
    # forming products so reverse-mode AD never produces 0 * inf = NaN at |k|=inf.
    raw_q = jax.lax.stop_gradient(k_arr * (rs_arr / lam_arr))
    raw_cq = jax.lax.stop_gradient(c_eff * raw_q)
    is_nan = jnp.isnan(raw_q) | jnp.isnan(raw_cq) | jnp.isnan(c_eff)
    is_inf_q = (~is_nan) & (jnp.isinf(raw_q) | jnp.isinf(raw_cq))
    mask_bad = is_inf_q | is_nan

    k_fin = jnp.where(mask_bad, 0.0, k_arr)
    rs_fin = jnp.where(mask_bad, 1.0, rs_arr)
    lam_fin = jnp.where(mask_bad, 1.0, lam_arr)
    q_signed = k_fin * (rs_fin / lam_fin)
    q_abs = jnp.abs(q_signed)

    cq_signed = c_eff * q_signed
    cq_abs = jnp.abs(cq_signed)

    is_small = (~mask_bad) & (cq_abs <= _NFW_SMALL_CQ_THRESHOLD)
    is_asymp = (~is_small) & (~mask_bad) & (q_abs >= _NFW_ASYMP_Q_THRESHOLD)
    is_mid = (~is_small) & (~mask_bad) & (~is_asymp)

    # Compute mass normalization and small-(c*q) Taylor moments on c_eff only
    # (shape (NMh, Nz) on grid calls, avoiding an extra Nk x 32 allocation).
    c_eff_safe = jnp.where(jnp.isfinite(c_eff) & (c_eff > 0.0), c_eff, 1.0)
    m_c = _nfw_mass_norm(c_eff_safe)
    m_c_safe = jnp.where(is_small | mask_bad | (m_c == 0.0), 1.0, m_c)
    moment_coeffs = _nfw_small_cq_moments(c_eff_safe)

    # Branch 1: |c_eff*q| <= 0.5 using signed cq^2 (smooth at k = 0 without abs VJP).
    cq_small = jnp.where(is_small, cq_signed, 0.0)
    cq2 = cq_small * cq_small
    acc = jnp.zeros_like(cq2)
    for a_n in reversed(moment_coeffs):
        acc = (acc + a_n) * cq2
    u_small = 1.0 + acc

    # Branch 2: |c_eff*q| > 0.5 and |q| < 100 (exact analytic Si/Ci formula).
    q_mid = jnp.where(is_mid, q_abs, 1.0)
    one_plus_c = 1.0 + c_eff_safe
    opcq = one_plus_c * q_mid
    si_q, ci_q = sici(q_mid)
    si_opcq, ci_opcq = sici(opcq)
    num_mid = (
        jnp.cos(q_mid) * (ci_opcq - ci_q)
        + jnp.sin(q_mid) * (si_opcq - si_q)
        - jnp.sin(c_eff_safe * q_mid) / opcq
    )
    u_mid = num_mid / m_c_safe

    # Branch 3: |c_eff*q| > 0.5 and |q| >= 100 (cancellation-free asymptotic form).
    q_asymp = jnp.where(is_asymp, q_abs, _NFW_ASYMP_Q_THRESHOLD)
    u_asymp = _u_nfw_asymptotic_num(q_asymp, c_eff_safe) / m_c_safe

    u_finite = jnp.where(is_small, u_small, jnp.where(is_asymp, u_asymp, u_mid))
    return jnp.where(is_nan, jnp.nan, jnp.where(is_inf_q, 0.0, u_finite))


def u_exp(
    k: ArrayLike,
    r_s: ArrayLike,
    tau_exp: ArrayLike,
    *,
    exp_convention: str = "rocher1d",
) -> Array:
    """Fourier transform of the exponential satellite profile.

    Supports two real-space definitions with scale length ``r_0 = tau_exp * r_s``
    and dimensionless wavenumber ``x = k * r_0 = tau_exp * r_s * k`` (see
    ``docs/HALO_PROFILE_DERIVATIONS.tex`` §2 for full derivations):

    - ``exp_convention="rocher1d"`` (default, Rocher+2023 arXiv:2306.06319
      Eq. 7.7 & Fig. 16): 1D radial shell probability distribution
      ``dN/dr ~ exp(-r / r_0)`` (equivalent to 3D density
      ``n(r) ~ exp(-r / r_0) / (4 pi r^2)``), whose normalized 3D Fourier
      transform is:
      ``u_exp(k) = arctan(x) / x``.
      Evaluated via a 17-term even Maclaurin series for ``|x| <= 0.25``, direct
      ``arctan(x) / x`` for ``0.25 < |x| <= 1``, and the overflow-free
      reciprocal identity ``(pi/2)|u| - u * arctan(u)`` (``u = 1/x``) for
      ``|x| > 1``, ensuring full ``float64`` accuracy and finite 1st/2nd/3rd-
      order automatic derivatives up to ``|x| = 1.7e308`` and ``+/-inf``.
    - ``exp_convention="legacy_density3d"`` (legacy ``galCIB.satprofile``
      parity): 3D number density ``n(r) ~ exp(-r / r_0)`` (shell distribution
      ``dN/dr ~ r^2 exp(-r / r_0)``), whose normalized 3D Fourier transform is:
      ``u_exp(k) = [1 + x^2]^(-2)``.
      Evaluated via ``[r / (1 + r)]^2`` with ``r = 1 / x^2`` for ``|x| > 1``.

    Args:
        k: Wavenumber array [``Mpc^-1`` or ``h Mpc^-1``].
        r_s: Halo scale radius [``Mpc`` or ``Mpc / h`` matching ``k``].
        tau_exp: Exponential scale-length parameter in units of ``r_s``
            [dimensionless].
        exp_convention: ``"rocher1d"`` (default, ``arctan(x) / x``) or
            ``"legacy_density3d"`` (``[1 + x^2]^(-2)``).

    Returns:
        Normalized Fourier profile ``u_exp`` [dimensionless], with
        ``u_exp(k=0) = 1``.

    Raises:
        ValueError: If ``exp_convention`` is not recognized.
    """
    if exp_convention not in _VALID_EXP_CONVENTIONS:
        raise ValueError(
            f"exp_convention must be one of {_VALID_EXP_CONVENTIONS}, "
            f"got {exp_convention!r}."
        )

    k_arr = jnp.asarray(k, dtype=jnp.float64)
    rs_arr = jnp.asarray(r_s, dtype=jnp.float64)
    tau_arr = jnp.asarray(tau_exp, dtype=jnp.float64)

    # Sanitize inputs BEFORE multiplying so reverse-mode AD never encounters
    # 0 * inf = NaN when |k| == inf (or when tau * rs * k overflows).
    raw_x = jax.lax.stop_gradient(tau_arr * rs_arr * k_arr)
    is_nan = jnp.isnan(raw_x)
    is_inf = (~is_nan) & jnp.isinf(raw_x)
    mask_bad = is_inf | is_nan

    k_fin = jnp.where(mask_bad, 0.0, k_arr)
    rs_fin = jnp.where(mask_bad, 1.0, rs_arr)
    tau_fin = jnp.where(mask_bad, 1.0, tau_arr)
    x = tau_fin * rs_fin * k_fin
    abs_x = jnp.abs(x)

    if exp_convention == "rocher1d":
        is_small = (~mask_bad) & (abs_x <= _ATANX_SMALL_THRESHOLD)
        is_large = (~mask_bad) & (abs_x > 1.0)
        is_mid = (~mask_bad) & (~is_small) & (~is_large)

        # |x| <= 0.1: even Maclaurin polynomial in x^2 (smooth at x=0 to all orders).
        x_small = jnp.where(is_small, x, 0.0)
        x2 = x_small * x_small
        u_small = jnp.zeros_like(x2)
        for coeff in reversed(_ATANX_SMALL_COEFFS):
            u_small = u_small * x2 + coeff

        # 0.1 < |x| <= 1: direct arctan(x) / x.
        x_mid = jnp.where(is_mid, x, 1.0)
        u_mid = jnp.arctan(x_mid) / x_mid

        # |x| > 1: u = 1/x in (-1, 1); arctan(x)/x = (pi/2)|u| - u*arctan(u).
        # Avoids squaring x inside arctan's JVP/VJP, preventing AD overflow.
        x_large = jnp.where(is_large, x, 1.0)
        u_inv = 1.0 / x_large
        sign_x = jnp.where(x_large >= 0.0, 1.0, -1.0)
        abs_u = sign_x * u_inv
        u_large = (0.5 * math.pi) * abs_u - u_inv * jnp.arctan(u_inv)

        u_finite = jnp.where(is_small, u_small, jnp.where(is_large, u_large, u_mid))
        return jnp.where(is_nan, jnp.nan, jnp.where(is_inf, 0.0, u_finite))

    # exp_convention == "legacy_density3d": (1 + x^2)^(-2)
    is_large = (~mask_bad) & (abs_x > 1.0)

    # |x| <= 1: direct (1 + x^2)^(-2)
    x_small = jnp.where(is_large | mask_bad, 0.0, x)
    denom = 1.0 + x_small * x_small
    u_small = 1.0 / (denom * denom)

    # |x| > 1: r = 1/x^2 in (0, 1); underflows cleanly to 0 with zero AD overflow.
    x_large = jnp.where(is_large, x, 1.0)
    inv_x = 1.0 / x_large
    r = inv_x * inv_x
    frac = r / (1.0 + r)
    u_large = frac * frac

    u_finite = jnp.where(is_large, u_large, u_small)
    return jnp.where(is_nan, jnp.nan, jnp.where(is_inf, 0.0, u_finite))


def u_mixed(
    k: ArrayLike,
    c: ArrayLike,
    r_s: ArrayLike,
    *,
    f_exp: ArrayLike,
    tau_exp: ArrayLike,
    lambda_NFW: ArrayLike,
    truncation_convention: str = "fixed_rvir",
    exp_convention: str = "rocher1d",
) -> Array:
    """Fourier transform of the DESI ELG mixed exponential + NFW satellite profile.

    Implements Rocher et al. (2023, arXiv:2306.06319 §7.5):
    ``u_mixed(k) = (1 - f_exp) * u_NFW(k; lambda_NFW) + f_exp * u_exp(k; tau_exp)``.

    Evaluates the convex combination directly without endpoint ``jnp.where``
    masking so both endpoint values (``u_mixed(f=0) == u_NFW``,
    ``u_mixed(f=1) == u_exp``) and endpoint derivatives
    (``du_mixed / df_exp == u_exp - u_NFW``) are exact at ``f_exp in {0, 1}``.

    Args:
        k: Wavenumber array [``Mpc^-1`` or ``h Mpc^-1``].
        c: Halo concentration [dimensionless].
        r_s: Halo scale radius [``Mpc`` or ``Mpc / h`` matching ``k``].
        f_exp: Fraction of satellites following the exponential profile
            [dimensionless, in ``[0, 1]``].
        tau_exp: Exponential profile scale length in units of ``r_s``
            [dimensionless].
        lambda_NFW: NFW scale-radius rescaling factor [dimensionless].
        truncation_convention: Passed to :func:`u_nfw` (``"fixed_rvir"``
            default or ``"legacy_fixed_c"``).
        exp_convention: Passed to :func:`u_exp` (``"rocher1d"`` default or
            ``"legacy_density3d"``).

    Returns:
        Normalized Fourier profile ``u_mixed`` [dimensionless], with
        ``u_mixed(k=0) = 1``.
    """
    f_arr = jnp.asarray(f_exp, dtype=jnp.float64)
    unfw = u_nfw(
        k,
        c,
        r_s,
        lambda_NFW=lambda_NFW,
        truncation_convention=truncation_convention,
    )
    uexp = u_exp(k, r_s, tau_exp=tau_exp, exp_convention=exp_convention)
    return (1.0 - f_arr) * unfw + f_arr * uexp


# ---------------------------------------------------------------------------
# Named-parameter ModelSpecs & extensible HALO_PROFILE_REGISTRY
# ---------------------------------------------------------------------------

NFW_PROFILE_SPEC = ModelSpec(
    name="nfw",
    description=(
        "Truncated NFW Fourier halo profile (optional scale-radius rescaling "
        "lambda_NFW; fixed r_vir in canonical mode, fixed c in legacy mode)."
    ),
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
    description=(
        "Exponential satellite Fourier halo profile (Rocher+2023 Eq. 7.7 "
        "arctan(x)/x in canonical mode; 3D density (1 + x^2)^(-2) in legacy mode). "
        "Default tau_exp from Rocher+2023 Table 6 (valid for canonical mode only)."
    ),
    params=(
        ParamSpec(
            name="tau_exp",
            default=6.14,
            bounds=(0.01, 100.0),
            units="",
            description="Exponential profile scale length in units of r_s (Rocher+2023 Table 6)",
        ),
    ),
)

MIXED_PROFILE_SPEC = ModelSpec(
    name="mixed",
    description=(
        "DESI ELG mixed exponential + rescaled-NFW satellite profile "
        "(Rocher+2023, arXiv:2306.06319 §7.5 & Table 6 defaults; defaults are "
        "nominal starting points valid for canonical mode only)."
    ),
    params=(
        ParamSpec(
            name="f_exp",
            default=0.58,
            bounds=(0.0, 1.0),
            units="",
            description="Fraction of satellites following the exponential profile (Rocher+2023 Table 6)",
        ),
        ParamSpec(
            name="tau_exp",
            default=6.14,
            bounds=(0.01, 100.0),
            units="",
            description="Exponential profile scale length in units of r_s (Rocher+2023 Table 6)",
        ),
        ParamSpec(
            name="lambda_NFW",
            default=0.67,
            bounds=(0.01, 10.0),
            units="",
            description=(
                "NFW scale-radius rescaling factor r_s -> r_s / lambda_NFW "
                "(Rocher+2023 Table 6)"
            ),
        ),
    ),
)


def _conventions_from_structure(structure: HaloStructure) -> tuple[str, str]:
    """Map ``structure.halo_convention`` to ``(truncation_convention, exp_convention)``."""
    if structure.halo_convention == "legacy_dopplercib":
        return "legacy_fixed_c", "legacy_density3d"
    return "fixed_rvir", "rocher1d"


def nfw_profile(
    grid: CosmologyGrid,
    structure: HaloStructure,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Evaluate the NFW profile on the ``(Nk, NMh, Nz)`` cosmology grid.

    Uses ``truncation_convention="fixed_rvir"`` when
    ``structure.halo_convention == "canonical"`` and ``"legacy_fixed_c"`` when
    ``structure.halo_convention == "legacy_dopplercib"``.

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
    trunc_conv, _ = _conventions_from_structure(structure)
    return u_nfw(
        grid.k[:, None, None],
        structure.c,
        structure.r_s,
        lambda_NFW=lam,
        truncation_convention=trunc_conv,
    )


def exp_profile(
    grid: CosmologyGrid,
    structure: HaloStructure,
    params: Mapping[str, Any],
) -> Array:
    """Evaluate the exponential profile on the ``(Nk, NMh, Nz)`` grid.

    Uses ``exp_convention="rocher1d"`` (``arctan(x) / x``) when
    ``structure.halo_convention == "canonical"`` and ``"legacy_density3d"``
    (``(1 + x^2)^(-2)``) when ``structure.halo_convention == "legacy_dopplercib"``.

    Args:
        grid: :class:`CosmologyGrid` supplying ``k`` of shape ``(Nk,)``.
        structure: Precomputed :class:`HaloStructure` supplying ``r_s`` of shape
            ``(NMh, Nz)``.
        params: Named parameter dict containing ``"tau_exp"``.

    Returns:
        Profile array ``u_exp(k, M_h, z)`` of shape ``(Nk, NMh, Nz)``
        [dimensionless].
    """
    _, exp_conv = _conventions_from_structure(structure)
    return u_exp(
        grid.k[:, None, None],
        structure.r_s,
        tau_exp=params["tau_exp"],
        exp_convention=exp_conv,
    )


def mixed_profile(
    grid: CosmologyGrid,
    structure: HaloStructure,
    params: Mapping[str, Any],
) -> Array:
    """Evaluate the DESI ELG mixed profile on the ``(Nk, NMh, Nz)`` grid.

    Uses ``("fixed_rvir", "rocher1d")`` when
    ``structure.halo_convention == "canonical"`` and
    ``("legacy_fixed_c", "legacy_density3d")`` when
    ``structure.halo_convention == "legacy_dopplercib"``.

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
    trunc_conv, exp_conv = _conventions_from_structure(structure)
    return u_mixed(
        grid.k[:, None, None],
        structure.c,
        structure.r_s,
        f_exp=params["f_exp"],
        tau_exp=params["tau_exp"],
        lambda_NFW=params["lambda_NFW"],
        truncation_convention=trunc_conv,
        exp_convention=exp_conv,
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

    Performs static Python key-set validation against the registered
    :class:`ModelSpec` (rejecting unknown/typo'd keys and missing free keys
    while filling omitted ``fixed`` defaults) without inspecting traced JAX
    array values, so this function is fully ``jax.jit``- and ``jax.grad``-safe.

    When wrapping with ``jax.jit``, mark ``name`` (and ``registry`` if varied)
    as static (``static_argnames=("name",)``).

    Args:
        name: Registered profile name in ``registry`` (e.g., ``"nfw"``,
            ``"exp"``, ``"mixed"``).
        grid: :class:`CosmologyGrid`.
        structure: Precomputed :class:`HaloStructure`.
        params: Optional named parameter dict; if ``None``, uses model defaults
            from ``registry.get_spec(name).defaults()``. Unknown keys or
            missing non-fixed keys raise ``KeyError``.
        registry: :class:`ModelRegistry` to dispatch against (defaults to
            :data:`HALO_PROFILE_REGISTRY`).

    Returns:
        Fourier halo profile ``u(k, M_h, z)`` of shape ``(Nk, NMh, Nz)``
        [dimensionless].

    Raises:
        KeyError: If ``name`` is not registered, if ``params`` contains
            unknown keys, or if any required non-fixed parameter is missing.
    """
    fn = registry.get(name)
    spec = registry.get_spec(name)
    if params is None:
        resolved: Mapping[str, Any] = spec.defaults()
    else:
        keys = set(params.keys())
        allowed = set(spec.required_params)
        extra = sorted(keys - allowed)
        if extra:
            raise KeyError(
                f"Unknown parameter(s) for profile '{name}': {extra}. "
                f"Expected subset of {list(spec.required_params)}."
            )
        missing_free = sorted(set(spec.free_params) - keys)
        if missing_free:
            raise KeyError(
                f"Missing required parameter(s) for profile '{name}': "
                f"{missing_free}."
            )
        # Populate omitted fixed parameters (e.g. lambda_NFW=1.0 for 'nfw')
        # without mutating the caller's mapping or touching traced values.
        if len(keys) < len(allowed):
            defaults = spec.defaults()
            resolved = {
                k: params[k] if k in params else defaults[k]
                for k in spec.required_params
            }
        else:
            resolved = params
    return fn(grid, structure, resolved)
