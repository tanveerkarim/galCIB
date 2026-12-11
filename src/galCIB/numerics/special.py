"""Pure-JAX differentiable special functions missing from ``jax.scipy.special``.

Implements:
- :func:`lambertw0`: Principal real branch of the Lambert W function
  (used in the Y23 CIB SED pivot frequency ``nu0(z)``).
- :func:`sici`: Sine and cosine integrals ``(Si(x), Ci(x))`` for ``x > 0``
  (used in the analytic Fourier-space NFW halo profile ``u_NFW(k, M, z)``).

Both functions attach exact ``jax.custom_jvp`` rules and use double-``jnp.where``
masking so forward values and automatic derivatives remain accurate to
``float64`` machine precision with zero NaN/Inf gradient leakage.
"""

import math

import jax
import jax.numpy as jnp
from jax import Array

# Euler-Mascheroni constant (float64)
_EULER_GAMMA = 0.577215664901532860606512090082402431

# Precomputed Taylor coefficients for Si(x) and Ci(x) on 0 < x <= 4.
# At x = 4, the k=17 term is < 3e-19 (well below float64 machine epsilon).
_SI_TAYLOR_COEFFS = tuple(
    ((-1) ** k) / ((2 * k + 1) * math.factorial(2 * k + 1)) for k in range(18)
)
_CI_TAYLOR_COEFFS = tuple(
    ((-1) ** k) / ((2 * k) * math.factorial(2 * k)) for k in range(1, 19)
)

# 50-digit mpmath-fitted Chebyshev coefficients for the auxiliary functions
#   x * f(x)  and  x^2 * g(x)
# where Si(x) = pi/2 - f(x) cos(x) - g(x) sin(x),
#       Ci(x) = f(x) sin(x) - g(x) cos(x).
# Interval 1: x in [4, 16], mapped via u = (8/x - 1.25) / 0.75 in [-1, 1].
# Interval 2: x in [16, inf), mapped via u = 32/x - 1 in [-1, 1].
# Max absolute error across x in [4, 1e8] vs scipy.special.sici is < 1e-15.
_SICI_CF1 = (
    0.9575366091229085,
    -0.038403625253286514,
    -0.002848274744837304,
    0.0005294014335043509,
    -4.4892984148039114e-05,
    5.504824338542036e-07,
    6.346676075276945e-07,
    -1.5097938493211022e-07,
    2.244235338402895e-08,
    -2.123436137465188e-09,
    -1.5268069280545723e-11,
    6.56905206048934e-11,
    -1.9459493099184485e-11,
    3.9963044189433924e-12,
    -6.376761240823048e-13,
    7.124235482246066e-14,
    -1.025233664731706e-15,
    -2.5559540506200578e-15,
    8.358333151316781e-16,
)
_SICI_CG1 = (
    0.890308235293264,
    -0.09320126838630693,
    -0.0035963887368314564,
    0.0015356775521711253,
    -0.0002108998849215472,
    1.4443010388488998e-05,
    1.2169905454145278e-06,
    -6.473600610257842e-07,
    1.400731277238678e-07,
    -2.100025600482102e-08,
    1.932436287194054e-09,
    8.612759162290906e-11,
    -9.42226239515276e-11,
    2.8255101954303e-11,
    -6.143007173416554e-12,
    1.0590617068077161e-12,
    -1.3364014027100073e-13,
    5.087681048627603e-15,
    3.80516145095273e-15,
)
_SICI_CF2 = (
    0.9971622020137513,
    -0.003760091150470326,
    -0.0009050789538942527,
    1.9201946508505343e-05,
    1.8424922744238581e-06,
    -1.4973219894524195e-07,
    -3.0555751900869997e-09,
    1.3645557171132007e-09,
    -7.91447080084637e-11,
    -8.823550290321438e-12,
    2.07793835097105e-12,
    -1.1117216038039288e-13,
    -2.3581136621663044e-14,
    5.759524991734532e-15,
    -5.126301271926365e-16,
    -1.579160497121494e-16,
    -5.370613389791071e-17,
    -8.365904105258188e-17,
    -7.949501638480634e-17,
)
_SICI_CG2 = (
    0.9916561706283408,
    -0.011012062770821184,
    -0.002586801515986559,
    9.003145267861865e-05,
    7.69618982071808e-06,
    -9.173427565563541e-07,
    -3.671688090060527e-09,
    9.530002710042356e-09,
    -8.324315238819526e-10,
    -4.954255396983582e-11,
    1.9989704811562597e-11,
    -1.757754612278009e-12,
    -1.6639317337345512e-13,
    6.871939909040649e-14,
    -7.86251717212969e-15,
    -5.637199636593045e-16,
    2.5130775956218545e-16,
    -1.461194110692154e-16,
    -7.012596088231131e-17,
)


def _chebval(u: Array, coeffs: tuple[float, ...]) -> Array:
    """Evaluate Chebyshev series ``sum_k coeffs[k] T_k(u)`` via Clenshaw."""
    b_next = jnp.zeros_like(u)
    b_next2 = jnp.zeros_like(u)
    two_u = 2.0 * u
    for c in reversed(coeffs[1:]):
        b_cur = two_u * b_next - b_next2 + c
        b_next2 = b_next
        b_next = b_cur
    return u * b_next - b_next2 + coeffs[0]


@jax.custom_jvp
def lambertw0(x: Array) -> Array:
    """Principal real branch ``W_0(x)`` of the Lambert W function.

    Solves ``w * exp(w) = x`` for real ``x >= -1/e`` using a branch-point /
    asymptotic initial guess refined by 6 Halley iterations in ``float64``.
    Returns ``NaN`` for ``x < -1/e``.

    Args:
        x: Real-valued scalar or array (dimensionless).

    Returns:
        Array of the same shape as ``x`` containing ``W_0(x)``.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    neg_inv_e = -math.exp(-1.0)
    is_posinf = jnp.isposinf(x_arr)
    in_domain = x_arr >= neg_inv_e
    finite_in_domain = in_domain & jnp.isfinite(x_arr)

    # Safe finite argument inside the square root / log / Halley branches.
    x_safe = jnp.where(finite_in_domain, x_arr, 0.0)
    p = jnp.sqrt(jnp.maximum(2.0 * (math.e * x_safe + 1.0), 0.0))
    w_neg = -1.0 + p - (1.0 / 3.0) * p * p + (11.0 / 72.0) * p * p * p

    # Smooth asymptotic initial guess for x >= 0.
    x_nonneg = jnp.maximum(x_safe, 0.0)
    l1 = jnp.log1p(x_nonneg)
    w_pos = l1 * (1.0 - jnp.log1p(l1) / (l1 + 1.0))

    w = jnp.where(x_safe < 0.0, w_neg, w_pos)

    # 6 unrolled Halley iterations (cubic convergence -> float64 machine precision).
    # Use unscaled residual f = w*exp(w) - x for w < 500 (preserves tightest
    # precision near the x = -1/e branch point) and exp(-w)-scaled residual
    # r = w - x*exp(-w) for w >= 500 (avoids float64 overflow up to DBL_MAX).
    for _ in range(6):
        is_huge = w >= 500.0
        w_std = jnp.where(is_huge, 0.0, w)
        wp1 = w + 1.0
        # Guard wp1 == 0 at exact branch point x = -1/e (where w = -1, f = 0).
        wp1_safe = jnp.where(wp1 == 0.0, 1.0, wp1)

        ew = jnp.exp(w_std)
        f_std = w_std * ew - x_safe
        denom_std = ew * wp1 - (w_std + 2.0) * f_std / (2.0 * wp1_safe)

        r_huge = w - x_safe * jnp.exp(-w)
        denom_huge = wp1 - (w + 2.0) * r_huge / (2.0 * wp1_safe)

        num = jnp.where(is_huge, r_huge, f_std)
        denom = jnp.where(is_huge, denom_huge, denom_std)
        denom_safe = jnp.where(denom == 0.0, 1.0, denom)
        step = jnp.where(wp1 == 0.0, 0.0, num / denom_safe)
        w = w - step

    return jnp.where(is_posinf, jnp.inf, jnp.where(finite_in_domain, w, jnp.nan))


@lambertw0.defjvp
def _lambertw0_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    (x,) = primals
    (x_dot,) = tangents
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    x_dot_arr = jnp.asarray(x_dot, dtype=jnp.float64)
    w = lambertw0(x_arr)
    # Exact implicit derivative: dW_0/dx = exp(-W_0) / (1 + W_0).
    # Stays in normal float64 range up to x ~ 4e307 (avoids 0/0 at x=0 and
    # remains exact to ~1e-15 under higher-order AD / jax.hessian).
    dw_dx = jnp.exp(-w) / (1.0 + w)
    return w, dw_dx * x_dot_arr


@jax.custom_jvp
def sici(x: Array) -> tuple[Array, Array]:
    """Sine and cosine integrals ``(Si(x), Ci(x))`` for real ``x > 0``.

    Evaluates ``Si(x) = int_0^x (sin t / t) dt`` and
    ``Ci(x) = gamma + ln(x) + int_0^x ((cos t - 1) / t) dt`` using:
    - 18-term Taylor series for ``0 < x <= 4``,
    - 19-term Chebyshev auxiliary approximations for ``4 < x <= 16`` and
      ``x > 16``.

    Accurate to ``< 1e-14`` across ``x in [1e-8, 1e8]`` in ``float64``.

    Args:
        x: Positive real scalar or array (dimensionless; e.g., ``q = k * r_s``).

    Returns:
        Tuple ``(si, ci)`` of arrays matching the shape of ``x``.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    is_posinf = jnp.isposinf(x_arr)
    positive_finite = (x_arr > 0.0) & jnp.isfinite(x_arr)
    x_pos = jnp.where(positive_finite, x_arr, 1.0)

    # Branch 1: 0 < x <= 4 (Taylor series via Horner)
    is_small = x_pos <= 4.0
    x_small = jnp.where(is_small, x_pos, 1.0)
    x2 = x_small * x_small

    si_poly = jnp.zeros_like(x_small)
    for c in reversed(_SI_TAYLOR_COEFFS):
        si_poly = si_poly * x2 + c
    si_small = si_poly * x_small

    ci_poly = jnp.zeros_like(x_small)
    for c in reversed(_CI_TAYLOR_COEFFS):
        ci_poly = ci_poly * x2 + c
    ci_small = _EULER_GAMMA + jnp.log(x_small) + ci_poly * x2

    # Branch 2 & 3: x > 4 (auxiliary f(x), g(x) via Chebyshev series)
    x_large = jnp.where(is_small, 4.0, x_pos)
    is_mid = x_large <= 16.0
    x_mid = jnp.where(is_mid, x_large, 8.0)
    x_far = jnp.where(is_mid, 32.0, x_large)

    u_mid = (8.0 / x_mid - 1.25) / 0.75
    u_far = 32.0 / x_far - 1.0

    xf = jnp.where(is_mid, _chebval(u_mid, _SICI_CF1), _chebval(u_far, _SICI_CF2))
    x2g = jnp.where(is_mid, _chebval(u_mid, _SICI_CG1), _chebval(u_far, _SICI_CG2))

    f = xf / x_large
    g = x2g / (x_large * x_large)
    sin_x = jnp.sin(x_large)
    cos_x = jnp.cos(x_large)
    si_large = 0.5 * math.pi - f * cos_x - g * sin_x
    ci_large = f * sin_x - g * cos_x

    si = jnp.where(is_small, si_small, si_large)
    ci = jnp.where(is_small, ci_small, ci_large)

    # Exact limits: x == 0 -> (0, -inf); x == +inf -> (pi/2, 0); x < 0 or NaN -> (NaN, NaN).
    is_zero = x_arr == 0.0
    si = jnp.where(
        positive_finite,
        si,
        jnp.where(is_posinf, 0.5 * math.pi, jnp.where(is_zero, 0.0, jnp.nan)),
    )
    ci = jnp.where(
        positive_finite,
        ci,
        jnp.where(is_posinf, 0.0, jnp.where(is_zero, -jnp.inf, jnp.nan)),
    )
    return si, ci


@sici.defjvp
def _sici_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    (x,) = primals
    (x_dot,) = tangents
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    x_dot_arr = jnp.asarray(x_dot, dtype=jnp.float64)
    si, ci = sici(x_arr)
    # Exact analytic derivatives: dSi/dx = sin(x)/x, dCi/dx = cos(x)/x.
    # Avoid jnp.sinc(x / pi) (pi round-trip phase error at large x). Use a
    # 7-term Taylor series for |x| < 0.25 (truncation < 3e-21, eliminates
    # higher-order AD cancellation in Si''/Si''' near 1e-3..1e-1) and direct
    # sin(x)/x for x >= 0.25. Exact limit at +inf is (0.0, 0.0).
    is_posinf = jnp.isposinf(x_arr)
    is_near_zero = (x_arr >= 0.0) & (x_arr < 0.25)
    x_small = jnp.where(is_near_zero, x_arr, 0.0)
    x2 = x_small * x_small
    dsi_small = 1.0 + x2 * (
        -1.0 / 6.0
        + x2
        * (
            1.0 / 120.0
            + x2
            * (
                -1.0 / 5040.0
                + x2
                * (
                    1.0 / 362880.0
                    + x2 * (-1.0 / 39916800.0 + x2 * (1.0 / 6227020800.0))
                )
            )
        )
    )
    is_pos_finite = (x_arr > 0.0) & jnp.isfinite(x_arr)
    x_nonzero = jnp.where(is_pos_finite & ~is_near_zero, x_arr, 1.0)
    dsi_large = jnp.sin(x_nonzero) / x_nonzero
    dsi_dx = jnp.where(
        is_posinf,
        0.0,
        jnp.where(
            x_arr >= 0.0,
            jnp.where(is_near_zero, dsi_small, dsi_large),
            jnp.nan,
        ),
    )
    x_safe = jnp.where(is_pos_finite, x_arr, 1.0)
    dci_dx = jnp.where(
        is_posinf,
        0.0,
        jnp.where(is_pos_finite, jnp.cos(x_safe) / x_safe, jnp.nan),
    )
    return (si, ci), (dsi_dx * x_dot_arr, dci_dx * x_dot_arr)
