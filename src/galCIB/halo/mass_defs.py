"""Pure-JAX differentiable NFW mass-definition converter (HK03 & BN98).

Implements exact Hu & Kravtsov (2003, ApJ 584, 702, Appendix C) NFW
enclosed-mass conversion between arbitrary spherical overdensity definitions
(``"200m"``, ``"200c"``, ``"500c"``, ``"vir"``, and general ``"<N>m"`` /
``"<N>c"``) using:

- a cancellation-free 30-term Taylor expansion of
  ``m(c) = ln(1 + c) - c / (1 + c)`` for ``c < 0.2`` (accurate through
  3rd-order automatic derivatives),
- an overflow- and underflow-free log-space Newton solver
  ``L(u) = ln g(e^u) = ln y`` (seeded by HK03 Eq. C11 + exact asymptotics,
  8 unrolled steps reaching ``< 1e-14`` accuracy and exact round-trips across
  ``c in [1e-4, 1e4]``), and
- an exact ``@jax.custom_jvp`` rule via the Implicit Function Theorem
  supporting 1st, 2nd, and 3rd-order forward and reverse AD as well as
  ``jax.vmap`` with zero VJP leakage.

Unit, Coordinate & Massive-Neutrino Conventions
-----------------------------------------------
- All functions respect ``grid.use_little_h`` via :class:`CosmologyGrid`
  accessors (``rho_crit_grid``, ``matter_omega_z``) and return radii in
  comoving (``comoving_radius=True``, default) or proper/physical
  (``comoving_radius=False``) ``Mpc`` (or ``Mpc / h``).
- For ``"mean"`` overdensities (``"<N>m"``), ``Delta_c(z) = N * Omega(z)``
  uses CDM+baryons (``grid.matter_omega_z(use_cb=use_cb)``) when
  ``use_cb=True`` (default, Castorina+2014 / Costanzi+2013), matching
  :func:`~galCIB.halo.structure.tinker08_hmf` and
  :func:`~galCIB.halo.structure.tinker10_bias`.
- For ``"vir"``, :func:`bryan_norman_delta_vir` (Bryan & Norman 1998,
  ApJ 495, 80, Eq. 6) uses total matter ``grid.Om_z`` (flat Lambda-CDM,
  ``|grid.Ok0| < 1e-4``).
- Dimensionless concentrations ``c_out`` and ratios ``R_out / R_in``,
  ``M_out / M_in`` are strictly ``h``-invariant across
  ``use_little_h=False/True``.
"""

from dataclasses import dataclass
from decimal import Decimal
import math
import re

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..cosmology.grid import CosmologyGrid

_VALID_MASS_DEF_KINDS: tuple[str, ...] = ("mean", "crit", "vir")
_MASS_DEF_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?|[0-9]*\.[0-9]+)([mc])$")
_FLAT_OK0_TOL = 1.0e-4

# 30-term Taylor coefficients for P(c) = m(c) / c^2 = sum_{k=0}^{29} (-1)^k (k+1)/(k+2) c^k.
# For c < 0.2, the k=30 omitted term is (31/32) * 0.2^30 ~ 1.0e-21 for P(c) and
# (31/32) * 0.2^32 ~ 4.16e-23 for m(c) (exact 3rd-derivative omitted error 1.27e-16).
_SMALL_C_THRESHOLD = 0.2
_SMALL_U_THRESHOLD = math.log(_SMALL_C_THRESHOLD)
_NFW_MC_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** k) * (k + 1) / (k + 2) for k in range(30)
)

# Hu & Kravtsov (2003, ApJ 584, 702, Appendix C, Eq. C11) seed coefficients.
_HK03_A1 = 0.5116
_HK03_A2 = -0.4283
_HK03_A3 = -3.13e-3
_HK03_A4 = -3.52e-5
_LOG_Y_HI_SEED = math.log(2.0)
_LOG_Y_LO_SEED = -20.0
_LOG_TWO = math.log(2.0)
_LOG_TWO_THIRDS = math.log(2.0 / 3.0)
_NEWTON_STEPS = 8


def _format_mass_def(delta_h: float, delta_wrt: str) -> str:
    """Format a validated ``(delta_h, delta_wrt)`` pair into canonical string form."""
    if delta_wrt not in ("mean", "crit"):
        raise ValueError(
            f"delta_wrt must be 'mean' or 'crit', got {delta_wrt!r}."
        )
    if isinstance(delta_h, bool):
        raise TypeError(f"delta_h must be a positive finite float, got bool {delta_h!r}.")
    val = float(delta_h)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"delta_h must be finite and strictly positive, got {delta_h}."
        )
    suffix = "m" if delta_wrt == "mean" else "c"
    if val.is_integer():
        return f"{int(round(val))}{suffix}"
    d_str = format(Decimal(str(val)), "f")
    if "." in d_str:
        d_str = d_str.rstrip("0").rstrip(".")
    return f"{d_str}{suffix}"


def _check_bool(value: object, name: str) -> bool:
    """Validate that a static flag is strictly a Python ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool (True or False), got {value!r}.")
    return value


def _horner(coeffs: tuple[float, ...], x: Array) -> Array:
    """Evaluate polynomial ``sum_k coeffs[k] * x^k`` via Horner's scheme."""
    acc = jnp.zeros_like(x)
    for coeff in reversed(coeffs):
        acc = acc * x + coeff
    return acc


@dataclass(frozen=True)
class MassDefinition:
    """Canonical spherical-overdensity halo mass definition.

    Attributes:
        name: Canonical string identifier (e.g., ``"200m"``, ``"200c"``,
            ``"500c"``, ``"vir"``, ``"200.5c"``).
        delta: Positive overdensity threshold for ``kind in ("mean", "crit")``,
            or ``None`` for ``kind == "vir"`` (redshift-dependent Bryan & Norman
            1998 threshold).
        kind: One of ``"mean"``, ``"crit"``, or ``"vir"``.
    """

    name: str
    delta: float | None
    kind: str

    def __post_init__(self) -> None:
        if self.kind not in _VALID_MASS_DEF_KINDS:
            raise ValueError(
                f"MassDefinition.kind must be one of {_VALID_MASS_DEF_KINDS}, "
                f"got {self.kind!r}."
            )
        if self.kind == "vir":
            if self.delta is not None:
                raise ValueError(
                    f"MassDefinition with kind='vir' requires delta=None, got {self.delta!r}."
                )
            if self.name != "vir":
                raise ValueError(
                    f"MassDefinition with kind='vir' requires name='vir', got {self.name!r}."
                )
            return

        if isinstance(self.delta, bool) or self.delta is None:
            raise ValueError(
                f"MassDefinition with kind={self.kind!r} requires a finite positive "
                f"float delta, got {self.delta!r}."
            )
        d = float(self.delta)
        if not math.isfinite(d) or d <= 0.0:
            raise ValueError(
                f"MassDefinition.delta must be finite and strictly positive, got {self.delta!r}."
            )
        expected_name = _format_mass_def(d, self.kind)
        if self.name != expected_name:
            raise ValueError(
                f"MassDefinition.name={self.name!r} does not match canonical "
                f"format {expected_name!r} for delta={d!r}, kind={self.kind!r}."
            )
        object.__setattr__(self, "delta", d)


def parse_mass_def(mass_def: str | MassDefinition) -> MassDefinition:
    """Parse a halo mass-definition string or pass through a :class:`MassDefinition`.

    Accepts ``"vir"`` (Bryan & Norman 1998 flat-Lambda-CDM) and strict positive
    ``"<N>m"`` / ``"<N>c"`` strings (e.g., ``"200m"``, ``"200c"``, ``"500c"``,
    ``"200.5c"``, normalized so ``"200.0m"`` -> ``"200m"``). Rejects uppercase,
    whitespace, signs, zero, non-finite values, and unknown suffixes.

    Args:
        mass_def: Mass-definition string or :class:`MassDefinition`.

    Returns:
        Validated :class:`MassDefinition`.

    Raises:
        TypeError: If ``mass_def`` is neither ``str`` nor :class:`MassDefinition`.
        ValueError: If the string format or overdensity value is invalid.
    """
    if isinstance(mass_def, MassDefinition):
        return mass_def
    if not isinstance(mass_def, str):
        raise TypeError(
            f"mass_def must be a str or MassDefinition, got {type(mass_def).__name__}."
        )
    if mass_def == "vir":
        return MassDefinition(name="vir", delta=None, kind="vir")
    match = _MASS_DEF_RE.fullmatch(mass_def)
    if match is None:
        raise ValueError(
            f"Invalid mass_def {mass_def!r}. Expected 'vir' or positive "
            "'<N>m' / '<N>c' (e.g. '200m', '200c', '500c', '200.5c')."
        )
    val = float(match.group(1))
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"Mass-definition overdensity must be finite and strictly positive, "
            f"got {mass_def!r}."
        )
    kind = "mean" if match.group(2) == "m" else "crit"
    name = _format_mass_def(val, kind)
    return MassDefinition(name=name, delta=val, kind=kind)


def bryan_norman_delta_vir(Om_z: ArrayLike, *, Ok0: float = 0.0) -> Array:
    """Compute Bryan & Norman (1998) flat-Lambda-CDM virial overdensity ``Delta_{vir,c}(z)``.

    Evaluates Eq. 6 of Bryan & Norman (1998, ApJ 495, 80) relative to the
    critical density ``rho_crit(z)``:

    .. math::
        \\Delta_{\\mathrm{vir},c}(z) = 18\\pi^2 + 82 x - 39 x^2,
        \\qquad x = \\Omega_m(z) - 1.

    Args:
        Om_z: Total matter density parameter ``Omega_m(z)`` [dimensionless],
            arbitrary shape.
        Ok0: Present spatial curvature parameter ``Omega_k,0`` (static, must
            satisfy ``|Ok0| < 1e-4``).

    Returns:
        ``Delta_{vir,c}(z)`` of the same shape as ``Om_z`` [dimensionless],
        relative to ``rho_crit(z)``.

    Raises:
        TypeError: If ``Ok0`` is a ``bool``.
        ValueError: If ``Ok0`` is non-finite or ``|Ok0| >= 1e-4``.
    """
    if isinstance(Ok0, bool):
        raise TypeError(f"Ok0 must be a finite float, got bool {Ok0!r}.")
    ok_val = float(Ok0)
    if not math.isfinite(ok_val) or abs(ok_val) >= _FLAT_OK0_TOL:
        raise ValueError(
            "bryan_norman_delta_vir (Bryan & Norman 1998, Eq. 6) requires a "
            f"flat Lambda-CDM cosmology (|Ok0| < {_FLAT_OK0_TOL:g}), got Ok0={Ok0!r}."
        )
    om = jnp.asarray(Om_z, dtype=jnp.float64)
    x = om - 1.0
    return 18.0 * (math.pi * math.pi) + (82.0 - 39.0 * x) * x


def nfw_enclosed_mass_factor(c: ArrayLike) -> Array:
    """Compute dimensionless NFW enclosed-mass factor ``m(c) = ln(1 + c) - c / (1 + c)``.

    Uses a 30-term Horner polynomial ``m(c) = c^2 * P(c)`` for ``0 <= c < 0.2``
    (cancellation-free through 3rd-order AD) and ``ln(1 + c) - 1 + 1 / (1 + c)``
    for ``c >= 0.2`` (avoiding ``inf / inf`` at large ``c``).

    Domain semantics:
    - ``c == 0.0`` -> ``0.0`` with exact ``m'(0) = 0, m''(0) = 1, m'''(0) = -4``.
    - ``c == +inf`` -> ``+inf`` with zero finite reverse-mode gradient.
    - ``c < 0``, ``c == -inf``, or ``NaN`` -> ``NaN`` (sibling-safe AD).

    Args:
        c: NFW concentration [dimensionless], arbitrary shape.

    Returns:
        ``m(c)`` of the same shape as ``c`` [dimensionless], ``float64``.
    """
    c_arr = jnp.asarray(c, dtype=jnp.float64)
    is_nan = jnp.isnan(c_arr)
    is_neg = (~is_nan) & (c_arr < 0.0)
    is_posinf = jnp.isposinf(c_arr)
    is_small = (~is_nan) & (~is_neg) & (~is_posinf) & (c_arr < _SMALL_C_THRESHOLD)
    is_large = (~is_nan) & (~is_neg) & (~is_posinf) & (~is_small)

    c_s = jnp.where(is_small, c_arr, 0.0)
    m_small = (c_s * c_s) * _horner(_NFW_MC_COEFFS, c_s)

    c_l = jnp.where(is_large, c_arr, 1.0)
    m_large = jnp.log1p(c_l) - 1.0 + 1.0 / (1.0 + c_l)

    c_nan = jnp.where(is_nan, c_arr, 0.0)
    nan_prop = jnp.where(is_nan, jnp.exp(c_nan), jnp.nan)

    return jnp.where(
        is_small,
        m_small,
        jnp.where(is_large, m_large, jnp.where(is_posinf, jnp.inf, nan_prop)),
    )


def _log_g_and_dlog_g_du(u: Array) -> tuple[Array, Array]:
    """Evaluate ``L(u) = ln g(e^u)`` and ``L'(u) in (-3, -1)`` without over/underflow.

    Here ``g(c) = m(c) / c^3 = [ln(1 + c) - c / (1 + c)] / c^3``.
    - For ``u < ln(0.2)`` (``c < 0.2``): ``c^2`` cancels analytically out of
      ``L(u) = ln P(c) - u`` and ``L'(u) = 1 / ((1 + c)^2 * P(c)) - 3``.
    - For ``u >= ln(0.2)``: uses ``sig = sigmoid(u)`` and
      ``m(e^u) = logaddexp(0, u) - sig``, ``L'(u) = sig^2 / m(e^u) - 3``.
    """
    is_small = u < _SMALL_U_THRESHOLD

    u_s = jnp.where(is_small, u, _SMALL_U_THRESHOLD - 1.0)
    c_s = jnp.exp(u_s)
    p_s = _horner(_NFW_MC_COEFFS, c_s)
    one_p_cs = 1.0 + c_s
    log_g_s = jnp.log(p_s) - u_s
    dlog_g_s = 1.0 / ((one_p_cs * one_p_cs) * p_s) - 3.0

    u_l = jnp.where(is_small, 0.0, u)
    sig = jax.nn.sigmoid(u_l)
    m_l = jnp.logaddexp(0.0, u_l) - sig
    log_g_l = jnp.log(m_l) - 3.0 * u_l
    dlog_g_l = (sig * sig) / m_l - 3.0

    return jnp.where(is_small, log_g_s, log_g_l), jnp.where(is_small, dlog_g_s, dlog_g_l)


@jax.custom_jvp
def _inv_log_g(log_y: Array) -> Array:
    """Invert strictly decreasing concave ``L(u) = ln g(e^u) = log_y`` for ``u = ln c``.

    Uses a 3-regime overflow-free initial guess (small-``c`` asymptotic,
    HK03 Eq. C11 middle branch, large-``c`` asymptotic) followed by 8 unrolled
    Newton iterations, reaching ``< 1e-14`` accuracy across extreme domains.
    """
    is_hi = log_y > _LOG_Y_HI_SEED
    is_lo = log_y < _LOG_Y_LO_SEED
    is_mid = (~is_hi) & (~is_lo)

    # Small-c2 asymptotic: g(c) ~ 1/(2c) - 2/3 -> c ~ 1 / (2 (y + 2/3)).
    ly_hi = jnp.where(is_hi, log_y, _LOG_Y_HI_SEED + 1.0)
    u0_hi = -_LOG_TWO - jnp.logaddexp(ly_hi, _LOG_TWO_THIRDS)

    # Hu & Kravtsov (2003, Appendix C, Eq. C11) rational/exponential seed.
    ly_m = jnp.where(is_mid, log_y, 0.0)
    p = _HK03_A2 + ly_m * (_HK03_A3 + _HK03_A4 * ly_m)
    x = jnp.power(_HK03_A1 * jnp.exp(2.0 * p * ly_m) + 0.5625, -0.5) + 2.0 * jnp.exp(ly_m)
    u0_mid = -jnp.log(x)

    # Large-c2 asymptotic: ln y ~ ln(u - 1) - 3u -> u ~ (ln(u_a - 1) - ln y) / 3.
    ly_lo = jnp.where(is_lo, log_y, _LOG_Y_LO_SEED)
    ua = -ly_lo / 3.0
    u0_lo = (jnp.log(jnp.maximum(ua - 1.0, 1.0)) - ly_lo) / 3.0

    u = jnp.where(is_hi, u0_hi, jnp.where(is_lo, u0_lo, u0_mid))
    for _ in range(_NEWTON_STEPS):
        lu, dlu = _log_g_and_dlog_g_du(u)
        u = u - (lu - log_y) / dlu
    return u


@_inv_log_g.defjvp
def _inv_log_g_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    """Implicit Function Theorem JVP: ``du / d(log_y) = 1 / L'(u)``.

    Calling ``_inv_log_g`` recursively makes higher-order forward/reverse AD
    exact to arbitrary order while keeping ``vmap`` free of VJP leakage.
    """
    (log_y,) = primals
    (log_y_dot,) = tangents
    u = _inv_log_g(log_y)
    _, dlu = _log_g_and_dlog_g_du(u)
    return u, log_y_dot / dlu


def convert_nfw_concentration(c: ArrayLike, alpha: ArrayLike) -> Array:
    """Convert NFW concentration across overdensity ratio ``alpha = Delta_2 / Delta_1``.

    Solves the exact Hu & Kravtsov (2003, Appendix C) enclosed-mass identity
    ``g(c_2) = alpha * g(c)`` where ``g(c) = [ln(1 + c) - c / (1 + c)] / c^3``.
    Achieves ``< 1e-14`` accuracy and exact round-trips across
    ``c in [1e-4, 1e4]`` with exact 1st/2nd/3rd-order forward and reverse AD.

    Args:
        c: Input NFW concentration ``c_{Delta_1}`` [dimensionless], strictly
            positive and finite. Broadcasts with ``alpha``.
        alpha: Overdensity ratio ``Delta_{c,2}(z) / Delta_{c,1}(z)``
            [dimensionless], strictly positive and finite. Broadcasts with ``c``.

    Returns:
        Converted concentration ``c_{Delta_2}`` [dimensionless] with the
        broadcast shape of ``(c, alpha)``, ``float64``. Invalid (non-positive
        or non-finite) entries return ``NaN`` without poisoning valid siblings.
    """
    c_arr, a_arr = jnp.broadcast_arrays(
        jnp.asarray(c, dtype=jnp.float64),
        jnp.asarray(alpha, dtype=jnp.float64),
    )
    c_valid = (c_arr > 0.0) & jnp.isfinite(c_arr)
    a_valid = (a_arr > 0.0) & jnp.isfinite(a_arr)
    valid = c_valid & a_valid

    c_safe = jnp.where(valid, c_arr, 1.0)
    a_safe = jnp.where(valid, a_arr, 1.0)
    u1 = jnp.log(c_safe)
    log_g1, _ = _log_g_and_dlog_g_du(u1)
    log_y = jnp.log(a_safe) + log_g1
    u2 = _inv_log_g(log_y)
    c_out = jnp.exp(u2)

    c_is_nan = jnp.isnan(c_arr)
    a_is_nan = jnp.isnan(a_arr)
    c_nan = jnp.where(c_is_nan, c_arr, 0.0)
    a_nan = jnp.where(a_is_nan, a_arr, 0.0)
    nan_prop = jnp.where(
        c_is_nan | a_is_nan,
        jnp.where(c_is_nan, jnp.exp(c_nan), 0.0)
        + jnp.where(a_is_nan, jnp.exp(a_nan), 0.0),
        jnp.nan,
    )
    return jnp.where(valid, c_out, nan_prop)


def _mass_def_delta_crit(
    grid: CosmologyGrid,
    mdef: MassDefinition,
    *,
    use_cb: bool = True,
) -> Array:
    """Return overdensity threshold ``Delta_c(z)`` relative to ``rho_crit(z)``, shape ``(Nz,)``."""
    use_cb_b = _check_bool(use_cb, "use_cb")
    if mdef.kind == "crit":
        assert mdef.delta is not None
        return jnp.full((grid.Nz,), mdef.delta, dtype=jnp.float64)
    if mdef.kind == "mean":
        assert mdef.delta is not None
        return mdef.delta * grid.matter_omega_z(use_cb=use_cb_b)
    # mdef.kind == "vir": BN98 Eq. 6 uses total matter Om_z and validates flat |Ok0| < 1e-4.
    return bryan_norman_delta_vir(grid.Om_z, Ok0=grid.Ok0)


def _safe_cbrt_radius(
    m_arr: Array, rho_ref: Array, opz: Array, *, comoving_radius: bool
) -> Array:
    """Double-``jnp.where`` guarded ``(3 M / (4 pi rho_ref))^(1/3)`` with optional ``(1+z)``."""
    m_is_nan = jnp.isnan(m_arr)
    m_zero = m_arr == 0.0
    m_pos_fin = (m_arr > 0.0) & jnp.isfinite(m_arr)
    m_safe = jnp.where(m_pos_fin, m_arr, 1.0)
    # Factor cbrt to avoid premature 3*M overflow (M ~ 1e308) and subnormal
    # underflow (M ~ 1e-300 -> d1 = +inf).
    r_phys = jnp.cbrt(m_safe) * jnp.cbrt(3.0 / (4.0 * math.pi * rho_ref))
    r_out = r_phys * opz if comoving_radius else r_phys
    m_nan = jnp.where(m_is_nan, m_arr, 0.0)
    nan_prop = jnp.where(m_is_nan, jnp.exp(m_nan), jnp.nan)
    return jnp.where(m_pos_fin, r_out, jnp.where(m_zero, 0.0, nan_prop))


def halo_radius(
    grid: CosmologyGrid,
    mass_def: str | MassDefinition = "200m",
    *,
    Mh: ArrayLike | None = None,
    comoving_radius: bool = True,
    use_cb: bool = True,
) -> Array:
    """Compute spherical-overdensity halo radius ``R_Delta(M_h, z)`` for any ``mass_def``.

    Evaluates ``R_{phys} = (3 M_h / (4 pi Delta_c(z) rho_crit(z)))^(1/3)`` and
    multiplies by ``(1 + z)`` when ``comoving_radius=True`` (default).

    Args:
        grid: :class:`CosmologyGrid` supplying ``z``, ``Mh``, ``rho_crit``,
            ``Ocb_z``/``Om_z``, ``Ok0``, and ``use_little_h``.
        mass_def: Mass definition (default ``"200m"``; supports ``"200c"``,
            ``"500c"``, ``"vir"``, and general ``"<N>m"`` / ``"<N>c"``).
        Mh: Optional halo mass array in grid units (``Msun`` or ``Msun / h``):
            - ``None`` (default): uses ``grid.Mh`` -> shape ``(NMh, Nz)``.
            - 0D scalar: shape ``(Nz,)``.
            - 1D ``(NM,)``: shape ``(NM, Nz)``.
            - 2D ``(NM, Nz)``: shape ``(NM, Nz)`` (second axis must match ``grid.Nz``).
        comoving_radius: If ``True`` (default), returns comoving radius; if
            ``False``, returns proper/physical radius.
        use_cb: If ``True`` (default), uses CDM+baryon ``Ocb_z`` for ``"mean"``
            overdensities (Castorina+2014). ``"vir"`` always uses total ``Om_z``.

    Returns:
        Halo radii in comoving or physical ``Mpc`` (or ``Mpc / h`` when
        ``grid.use_little_h=True``), ``float64``.

    Raises:
        TypeError: If ``comoving_radius`` or ``use_cb`` is not a ``bool``, or
            if ``mass_def`` has invalid type.
        ValueError: If ``mass_def`` is invalid, ``mass_def="vir"`` on a
            non-flat grid, or ``Mh`` has unsupported shape.
    """
    com_b = _check_bool(comoving_radius, "comoving_radius")
    use_cb_b = _check_bool(use_cb, "use_cb")
    mdef = parse_mass_def(mass_def)
    delta_c = _mass_def_delta_crit(grid, mdef, use_cb=use_cb_b)
    rho_ref = delta_c * grid.rho_crit_grid

    if Mh is None:
        m_arr = grid.Mh[:, None]
        rho_b = rho_ref[None, :]
        opz = (1.0 + grid.z)[None, :]
    else:
        raw_m = jnp.asarray(Mh, dtype=jnp.float64)
        if raw_m.ndim == 0:
            m_arr = raw_m
            rho_b = rho_ref
            opz = 1.0 + grid.z
        elif raw_m.ndim == 1:
            m_arr = raw_m[:, None]
            rho_b = rho_ref[None, :]
            opz = (1.0 + grid.z)[None, :]
        elif raw_m.ndim == 2:
            if raw_m.shape[1] != grid.Nz:
                raise ValueError(
                    f"2D Mh second axis ({raw_m.shape[1]}) must match "
                    f"grid.Nz ({grid.Nz})."
                )
            m_arr = raw_m
            rho_b = rho_ref[None, :]
            opz = (1.0 + grid.z)[None, :]
        else:
            raise ValueError(
                f"Mh must be 0D, 1D, or 2D, got shape {raw_m.shape}."
            )

    return _safe_cbrt_radius(m_arr, rho_b, opz, comoving_radius=com_b)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class MassDefConversion:
    """Immutable JAX pytree holding exact NFW mass-definition conversion outputs.

    Attributes:
        M: Converted halo mass ``M_{out}`` in grid mass units (``Msun`` or
            ``Msun / h``), shape ``(Nz,)`` or ``(NM, Nz)``.
        R: Converted overdensity radius ``R_{out}`` in grid length units
            (comoving or physical ``Mpc`` or ``Mpc / h``), same shape as ``M``.
        c: Converted NFW concentration ``c_{out} = R_{out} / r_s``
            [dimensionless], same shape as ``M``.
        r_s: Invariant NFW scale radius ``r_s = R_{in} / c_{in} = R_{out} / c_{out}``
            [same length convention as ``R``], same shape as ``M``.
        mass_def_in: Canonical input mass-definition name (static aux).
        mass_def_out: Canonical output mass-definition name (static aux).
        comoving_radius: Whether ``R`` and ``r_s`` are comoving (static aux).
        use_cb: Whether ``"mean"`` overdensities used CDM+baryons (static aux).
    """

    M: Array
    R: Array
    c: Array
    r_s: Array
    mass_def_in: str
    mass_def_out: str
    comoving_radius: bool = True
    use_cb: bool = True

    def __post_init__(self) -> None:
        md_in = parse_mass_def(self.mass_def_in)
        md_out = parse_mass_def(self.mass_def_out)
        com_b = _check_bool(self.comoving_radius, "comoving_radius")
        cb_b = _check_bool(self.use_cb, "use_cb")
        object.__setattr__(self, "mass_def_in", md_in.name)
        object.__setattr__(self, "mass_def_out", md_out.name)
        object.__setattr__(self, "comoving_radius", com_b)
        object.__setattr__(self, "use_cb", cb_b)

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, Array, Array, Array], tuple[str, str, bool, bool]]:
        children = (self.M, self.R, self.c, self.r_s)
        aux = (self.mass_def_in, self.mass_def_out, self.comoving_radius, self.use_cb)
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[str, str, bool, bool],
        children: tuple[Array, Array, Array, Array],
    ) -> "MassDefConversion":
        mass_def_in, mass_def_out, comoving_radius, use_cb = aux_data
        return cls(
            *children,
            mass_def_in=mass_def_in,
            mass_def_out=mass_def_out,
            comoving_radius=comoving_radius,
            use_cb=use_cb,
        )


def _broadcast_mass_conc_to_grid(
    M_in: ArrayLike, c_in: ArrayLike, nz: int
) -> tuple[Array, Array, bool]:
    """Broadcast ``(M_in, c_in)`` against ``grid.Nz``.

    Supported ``(M_in.shape, c_in.shape)`` patterns:
    - ``((), ())`` -> ``(Nz,)`` (1D)
    - ``((), (Nz,))`` -> ``(Nz,)`` (1D)
    - ``((Nz,), (Nz,))`` -> ``(Nz,)`` (1D)
    - ``((NM,), ())`` -> ``(NM, Nz)`` (2D)
    - ``((NM,), (NM, Nz))`` -> ``(NM, Nz)`` (2D)
    - ``((NM, Nz), (NM, Nz))`` -> ``(NM, Nz)`` (2D)

    Returns ``(M_b, c_b, is_2d)``.
    """
    m = jnp.asarray(M_in, dtype=jnp.float64)
    c = jnp.asarray(c_in, dtype=jnp.float64)
    if m.ndim > 2 or c.ndim > 2:
        raise ValueError(
            f"M_in and c_in must have ndim <= 2, got shapes {m.shape} and {c.shape}."
        )
    if m.ndim == 0 and c.ndim == 0:
        return jnp.broadcast_to(m, (nz,)), jnp.broadcast_to(c, (nz,)), False
    if m.ndim == 0 and c.ndim == 1:
        if c.shape[0] != nz:
            raise ValueError(
                f"1D c_in shape {c.shape} must match grid.Nz ({nz}) when M_in is scalar."
            )
        return jnp.broadcast_to(m, (nz,)), c, False
    if m.ndim == 1 and c.ndim == 0:
        nm = m.shape[0]
        return jnp.broadcast_to(m[:, None], (nm, nz)), jnp.broadcast_to(c, (nm, nz)), True
    if m.ndim == 1 and c.ndim == 1:
        if m.shape[0] != nz or c.shape[0] != nz:
            raise ValueError(
                f"1D M_in {m.shape} and 1D c_in {c.shape} must both match grid.Nz ({nz})."
            )
        return m, c, False
    if m.ndim == 1 and c.ndim == 2:
        if c.shape != (m.shape[0], nz):
            raise ValueError(
                f"2D c_in shape {c.shape} must match (len(M_in), grid.Nz) = ({m.shape[0]}, {nz})."
            )
        return jnp.broadcast_to(m[:, None], c.shape), c, True
    if m.ndim == 2 and c.ndim == 2:
        if m.shape != c.shape or m.shape[1] != nz:
            raise ValueError(
                f"2D M_in {m.shape} and 2D c_in {c.shape} must match with second axis grid.Nz ({nz})."
            )
        return m, c, True
    raise ValueError(
        f"Unsupported (M_in, c_in) shapes {m.shape} and {c.shape} for grid.Nz={nz}."
    )


def convert_nfw_mass_def(
    grid: CosmologyGrid,
    M_in: ArrayLike,
    c_in: ArrayLike,
    mass_def_in: str | MassDefinition,
    mass_def_out: str | MassDefinition,
    *,
    comoving_radius: bool = True,
    use_cb: bool = True,
) -> MassDefConversion:
    """Convert an NFW halo ``(M_in, c_in)`` from ``mass_def_in`` to ``mass_def_out``.

    Preserves the physical NFW density profile ``(rho_s, r_s)`` identically by
    solving ``g(c_out) = (Delta_out(z) / Delta_in(z)) * g(c_in)`` via
    :func:`convert_nfw_concentration`, giving:

    - ``r_s = R_in / c_in`` (invariant across definitions),
    - ``R_out = R_in * (c_out / c_in)``,
    - ``M_out = M_in * (Delta_out(z) / Delta_in(z)) * (c_out / c_in)^3``.

    Args:
        grid: :class:`CosmologyGrid`.
        M_in: Input halo mass in grid units (``Msun`` or ``Msun / h``),
            shape ``()``, ``(NM,)``, or ``(NM, Nz)``.
        c_in: Input NFW concentration [dimensionless], shape broadcastable with
            ``M_in`` and ``grid.Nz``.
        mass_def_in: Input mass definition (e.g., ``"200c"``, ``"200m"``,
            ``"500c"``, ``"vir"``).
        mass_def_out: Target mass definition.
        comoving_radius: If ``True`` (default), returns comoving ``R`` and
            ``r_s``; if ``False``, returns proper/physical lengths.
        use_cb: If ``True`` (default), uses CDM+baryon ``Ocb_z`` for ``"mean"``
            overdensities (Castorina+2014). ``"vir"`` always uses total ``Om_z``.

    Returns:
        :class:`MassDefConversion` pytree containing ``(M, R, c, r_s)`` of shape
        ``(Nz,)`` or ``(NM, Nz)``, ``float64``. Note that if only the overdensity
        ratio ``alpha`` is invalid/``NaN`` while ``(M_in, c_in)`` are valid,
        ``(M, R, c)`` return ``NaN`` while ``r_s`` (input-only) remains finite.
    """
    com_b = _check_bool(comoving_radius, "comoving_radius")
    use_cb_b = _check_bool(use_cb, "use_cb")
    md_in = parse_mass_def(mass_def_in)
    md_out = parse_mass_def(mass_def_out)

    delta_c_in = _mass_def_delta_crit(grid, md_in, use_cb=use_cb_b)
    delta_c_out = _mass_def_delta_crit(grid, md_out, use_cb=use_cb_b)
    alpha = delta_c_out / delta_c_in

    m_b, c_b, is_2d = _broadcast_mass_conc_to_grid(M_in, c_in, grid.Nz)
    if is_2d:
        alpha_b = jnp.broadcast_to(alpha[None, :], m_b.shape)
        rho_in_b = (delta_c_in * grid.rho_crit_grid)[None, :]
        opz_b = (1.0 + grid.z)[None, :]
    else:
        alpha_b = alpha
        rho_in_b = delta_c_in * grid.rho_crit_grid
        opz_b = 1.0 + grid.z

    m_valid = (m_b > 0.0) & jnp.isfinite(m_b)
    c_valid = (c_b > 0.0) & jnp.isfinite(c_b)
    valid = m_valid & c_valid

    m_safe = jnp.where(valid, m_b, 1.0)
    c_safe = jnp.where(valid, c_b, 1.0)
    r_in_safe = _safe_cbrt_radius(m_safe, rho_in_b, opz_b, comoving_radius=com_b)
    r_s_safe = r_in_safe / c_safe

    m_is_nan = jnp.isnan(m_b)
    c_is_nan = jnp.isnan(c_b)
    m_nan = jnp.where(m_is_nan, m_b, 0.0)
    c_nan = jnp.where(c_is_nan, c_b, 0.0)
    nan_prop = jnp.where(
        m_is_nan | c_is_nan,
        jnp.where(m_is_nan, jnp.exp(m_nan), 0.0)
        + jnp.where(c_is_nan, jnp.exp(c_nan), 0.0),
        jnp.nan,
    )

    if md_in == md_out:
        return MassDefConversion(
            M=jnp.where(valid, m_safe, nan_prop),
            R=jnp.where(valid, r_in_safe, nan_prop),
            c=jnp.where(valid, c_safe, nan_prop),
            r_s=jnp.where(valid, r_s_safe, nan_prop),
            mass_def_in=md_in.name,
            mass_def_out=md_out.name,
            comoving_radius=com_b,
            use_cb=use_cb_b,
        )

    c_out_raw = convert_nfw_concentration(c_safe, alpha_b)
    ratio = c_out_raw / c_safe
    r_out_raw = r_in_safe * ratio
    # Log-space mass scaling prevents intermediate ratio^3 overflow / 0*inf NaN.
    m_out_raw = jnp.exp(
        jnp.log(m_safe) + jnp.log(alpha_b) + 3.0 * (jnp.log(c_out_raw) - jnp.log(c_safe))
    )

    return MassDefConversion(
        M=jnp.where(valid, m_out_raw, nan_prop),
        R=jnp.where(valid, r_out_raw, nan_prop),
        c=jnp.where(valid, c_out_raw, nan_prop),
        r_s=jnp.where(valid, r_s_safe, nan_prop),
        mass_def_in=md_in.name,
        mass_def_out=md_out.name,
        comoving_radius=com_b,
        use_cb=use_cb_b,
    )


__all__ = [
    "MassDefinition",
    "parse_mass_def",
    "bryan_norman_delta_vir",
    "nfw_enclosed_mass_factor",
    "convert_nfw_concentration",
    "halo_radius",
    "MassDefConversion",
    "convert_nfw_mass_def",
]
