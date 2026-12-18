"""Pure-JAX CIB star-formation rate (SFR) models, SHMF, and subhalo quadrature.

Implements Fakhouri+2010 baryon accretion rate (BAR), Maniyar+2021 (``"M21"``)
and Yan+2023 Eq. 2.39 (``"Y23"``) star-formation efficiency models registered in
:data:`SFR_REGISTRY`, Tinker & Wetzel (2010) Eq. 10 subhalo mass function
(SHMF), and vectorized composite-Simpson subhalo SFR quadrature.

Canonical Step-0 contract:
- Physical ``h``-free halo masses (``grid.Mh_msun``) inside BAR so ``SFR``
  [``Msun yr^-1``] is strictly ``h``-invariant.
- Massive-neutrino collapsing baryon fraction ``grid.baryon_fraction(use_cb=True)``
  and exact expansion rate ``grid.Ez`` by default, with explicit legacy toggles
  ``use_cb=False`` and ``use_exact_Ez=False`` for ``DopplerCIB`` parity.
- Built-in ``log10Mpeak`` defaults are in physical ``dex(Msun)``
  (``use_little_h=False``); default-filling ``log10Mpeak`` on a
  ``use_little_h=True`` grid emits a ``UserWarning``.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ...cosmology.grid import CosmologyGrid
from ...numerics.quadrature import simpson_integrate, simpson_weights
from ...params.registry import ModelRegistry
from ...params.spec import ModelSpec, ParamSpec

_LN10: float = math.log(10.0)
_GAUSS_SAT_U: float = 40.0  # exp(-0.5 * 40^2) == 0.0 in IEEE float64
_SHMF_SAT_X: float = 6.0  # exp(-9.9 * 6^2.5) == 0.0 in IEEE float64
_H_DEPENDENT_UNITS: frozenset[str] = frozenset({"dex(Msun)"})

# Canonical surviving subhalo mass fraction from Maniyar+2021 / DopplerCIB
# (distinct from the unevolved/infall SHMF first moment ~0.71665 of TW10 Eq. 10).
DEFAULT_FSUB: float = 0.134
DEFAULT_NM_SUB: int = 99
DEFAULT_LOG10_M_MIN: float = 5.0

# Custom SFR efficiency callable: (log10M, z, params) -> dimensionless eta.
# Must support NumPy/JAX broadcasting of (NMh, 1) x (1, Nz) -> (NMh, Nz) and
# (Nm_sub, NMh, 1) x (1, 1, Nz) -> (Nm_sub, NMh, Nz) in active grid mass units.
SFRModelFn = Callable[[Array, Array, Mapping[str, Any]], Array]


def _check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool (True or False), got {value!r}.")
    return value


def _check_concrete(cond_bad: Array, message: str) -> None:
    try:
        if bool(jnp.any(cond_bad)):
            raise ValueError(message)
    except jax.errors.TracerBoolConversionError:
        pass


def baryon_accretion_rate(
    grid: CosmologyGrid,
    M_msun: ArrayLike | None = None,
    *,
    use_cb: bool = True,
    use_exact_Ez: bool = True,
) -> Array:
    """Compute Fakhouri+2010 Eq. 2 mean halo baryon accretion rate ``BAR(M, z)``.

    .. math::

        \\mathrm{BAR}(M, z) = 46.1 \\left(\\frac{M}{10^{12}\\,M_\\odot}\\right)^{1.1}
        (1 + 1.11\\,z)\\,E(z)\\,f_b(z) \\quad [M_\\odot\\,\\mathrm{yr}^{-1}]

    Args:
        grid: :class:`CosmologyGrid` supplying ``Mh_msun``, ``z``, ``Ez``,
            ``Om0``, ``Ode0``, and ``baryon_fraction``.
        M_msun: Optional halo/subhalo mass array in **physical** ``Msun``
            (e.g., ``(NMh,)`` or ``(Nm_sub, NMh)``). Defaults to ``grid.Mh_msun``.
        use_cb: If ``True`` (default), uses collapsing CDM+baryon fraction
            ``Omega_b(z) / Omega_cb(z)``; if ``False``, uses total-matter
            ``Omega_b(z) / Omega_m(z)`` for ``DopplerCIB`` parity.
        use_exact_Ez: If ``True`` (default), uses exact ``grid.Ez = H(z)/H_0``;
            if ``False``, uses flat matter+Lambda ``sqrt(Om0*(1+z)^3 + Ode0)``.

    Returns:
        ``float64`` array of shape ``(*M_msun.shape, Nz)`` in ``Msun yr^-1``.

    Raises:
        TypeError: If ``use_cb`` or ``use_exact_Ez`` is not a Python ``bool``.
        ValueError: If concrete ``M_msun`` is non-finite or ``<= 0``, or if
            ``use_exact_Ez=False`` encounters non-positive ``Om0*(1+z)^3 + Ode0``.
    """
    cb = _check_bool(use_cb, "use_cb")
    exact_ez = _check_bool(use_exact_Ez, "use_exact_Ez")

    m_a = grid.Mh_msun if M_msun is None else jnp.asarray(M_msun, dtype=jnp.float64)
    m_raw = jax.lax.stop_gradient(m_a)
    bad_m = (~jnp.isfinite(m_raw)) | (m_raw <= 0.0)
    _check_concrete(bad_m, "M_msun must be finite and strictly positive (> 0).")
    safe_m = jnp.where(bad_m, 1e12, m_a)
    mass_term = jnp.where(bad_m, jnp.nan, jnp.power(safe_m / 1e12, 1.1))

    if exact_ez:
        ez = grid.Ez
    else:
        one_p_z = 1.0 + grid.z
        rad = grid.Om0 * (one_p_z * one_p_z * one_p_z) + grid.Ode0
        rad_raw = jax.lax.stop_gradient(rad)
        bad_rad = (~jnp.isfinite(rad_raw)) | (rad_raw <= 0.0)
        _check_concrete(bad_rad, "Om0*(1+z)^3 + Ode0 must be finite and > 0.")
        ez = jnp.where(bad_rad, jnp.nan, jnp.sqrt(jnp.where(bad_rad, 1.0, rad)))

    fb = grid.baryon_fraction(use_cb=cb)
    z_term = 46.1 * (1.0 + 1.11 * grid.z) * ez * fb
    return mass_term[..., None] * z_term


def _eta_split_lognormal(
    log10M: ArrayLike,
    z: ArrayLike,
    eta_max: ArrayLike,
    log10Mpeak: ArrayLike,
    sigmaM0: ArrayLike,
    tau: ArrayLike = 0.0,
    zc: ArrayLike = 1.5,
    *,
    mup_Mpeak: ArrayLike = 0.0,
    evolve_z: bool = True,
    multiplicative: bool = False,
) -> Array:
    """Shared AD-safe split log-normal efficiency ``eta(M, z)``.

    Double-``jnp.where`` sanitizes every operand before arithmetic so invalid
    siblings return ``NaN`` without ``0 * inf = NaN`` reverse-mode VJP leakage
    into valid elements (callers using ``jax.jit`` should always check value
    finiteness via ``jax.value_and_grad``).
    """
    ev_z = _check_bool(evolve_z, "evolve_z")
    lm = jnp.asarray(log10M, dtype=jnp.float64)
    z_a = jnp.asarray(z, dtype=jnp.float64)
    emax = jnp.asarray(eta_max, dtype=jnp.float64)
    lmp = jnp.asarray(log10Mpeak, dtype=jnp.float64)
    sig0 = jnp.asarray(sigmaM0, dtype=jnp.float64)

    lm_raw = jax.lax.stop_gradient(lm)
    z_raw = jax.lax.stop_gradient(z_a)
    emax_raw = jax.lax.stop_gradient(emax)
    lmp_raw = jax.lax.stop_gradient(lmp)
    sig0_raw = jax.lax.stop_gradient(sig0)

    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    bad_emax = (~jnp.isfinite(emax_raw)) | (emax_raw < 0.0)
    bad_lmp = ~jnp.isfinite(lmp_raw)
    bad_sig0 = (~jnp.isfinite(sig0_raw)) | (sig0_raw <= 0.0)
    _check_concrete(bad_z, "z must be finite and > -1.")
    _check_concrete(bad_emax, "eta_max must be finite and >= 0.")
    _check_concrete(bad_lmp, "log10Mpeak must be finite.")
    _check_concrete(bad_sig0, "sigmaM0 must be finite and > 0.")

    # Sanitize all base operands before arithmetic to eliminate 0 * inf VJP leaks.
    safe_lm = jnp.where(jnp.isfinite(lm_raw), lm, 0.0)
    safe_z = jnp.where(bad_z, 0.0, z_a)
    safe_lmp = jnp.where(bad_lmp, 0.0, lmp)
    safe_sig0 = jnp.where(bad_sig0, 1.0, sig0)

    if ev_z:
        tau_a = jnp.asarray(tau, dtype=jnp.float64)
        zc_a = jnp.asarray(zc, dtype=jnp.float64)
        mup = jnp.asarray(mup_Mpeak, dtype=jnp.float64)
        tau_raw = jax.lax.stop_gradient(tau_a)
        zc_raw = jax.lax.stop_gradient(zc_a)
        mup_raw = jax.lax.stop_gradient(mup)

        bad_tau = ~jnp.isfinite(tau_raw)
        bad_zc = (~jnp.isfinite(zc_raw)) | (zc_raw <= 0.0 if multiplicative else False)
        bad_mup = ~jnp.isfinite(mup_raw)
        _check_concrete(bad_tau, "tau must be finite.")
        _check_concrete(
            bad_zc,
            "zc must be finite and strictly positive (> 0) for Y23."
            if multiplicative
            else "zc must be finite.",
        )
        _check_concrete(bad_mup, "mup_Mpeak must be finite.")

        safe_tau = jnp.where(bad_tau, 0.0, tau_a)
        safe_zc = jnp.where(bad_zc, 1.0, zc_a)
        safe_mup = jnp.where(bad_mup, 0.0, mup)

        lm_peak_z = safe_lmp + (safe_z / (1.0 + safe_z)) * safe_mup
        if multiplicative:
            # Cancellation-free form at z -> 0, tau -> 1^- (exact 1 - tau at z = 0)
            sigma_high = safe_sig0 * jnp.where(
                safe_z < safe_zc,
                (1.0 - safe_tau) + safe_tau * (safe_z / safe_zc),
                1.0,
            )
        else:
            dz_pos = jnp.maximum(0.0, safe_zc - safe_z)
            sigma_high = safe_sig0 - safe_tau * dz_pos

        sig_hi_raw = jax.lax.stop_gradient(sigma_high)
        bad_sig_hi = (~jnp.isfinite(sig_hi_raw)) | (sig_hi_raw <= 0.0)
        _check_concrete(
            bad_sig_hi,
            "sigma_M(z) must be finite and strictly positive (> 0) at all evaluated redshifts.",
        )

        delta_ln = _LN10 * (safe_lm - lm_peak_z)
        sigma_eff = jnp.where(delta_ln < 0.0, safe_sig0, sigma_high)
        extra_invalid: Array | bool = bad_tau | bad_zc | bad_mup | bad_sig_hi
    else:
        delta_ln = _LN10 * (safe_lm - safe_lmp) + 0.0 * safe_z
        sigma_eff = jnp.broadcast_to(
            safe_sig0, jnp.broadcast_shapes(delta_ln.shape, safe_sig0.shape)
        )
        extra_invalid = False

    d_raw = jax.lax.stop_gradient(delta_ln)
    s_raw = jax.lax.stop_gradient(sigma_eff)
    is_invalid = (
        jnp.isnan(lm_raw)
        | bad_z
        | bad_emax
        | bad_lmp
        | bad_sig0
        | extra_invalid
    )
    # log10M = +/-inf intentionally evaluates to its physical limit 0.0.
    is_huge = (~is_invalid) & (
        (~jnp.isfinite(lm_raw)) | (jnp.abs(d_raw) >= _GAUSS_SAT_U * s_raw)
    )
    mask = is_invalid | is_huge
    u = jnp.where(mask, _GAUSS_SAT_U, delta_ln) / jnp.where(mask, 1.0, sigma_eff)
    safe_emax = jnp.where(is_invalid, 0.0, emax)
    val = safe_emax * jnp.exp(-0.5 * u * u)
    return jnp.where(is_invalid, jnp.nan, jnp.where(is_huge, 0.0, val))


def eta_m21(
    log10M: ArrayLike,
    z: ArrayLike,
    eta_max: ArrayLike,
    log10Mpeak: ArrayLike,
    sigmaM0: ArrayLike,
    tau: ArrayLike = 0.0,
    zc: ArrayLike = 1.5,
    *,
    mup_Mpeak: ArrayLike = 0.0,
    evolve_z: bool = True,
) -> Array:
    """Maniyar+2021 additive star-formation efficiency ``eta(M, z)`` [dimensionless].

    Uses ``sigma_high(z) = sigmaM0 - tau * max(0, zc - z)`` for ``M >= M_peak(z)``
    and ``sigmaM0`` for ``M < M_peak(z)``, with width ``sigmaM0`` in natural log
    ``ln(M)`` and ``log10 M_peak(z) = log10Mpeak + (z / (1 + z)) * mup_Mpeak``.

    Args:
        log10M: Halo mass ``log10(M)`` [dex], broadcastable with ``z``.
        z: Redshift ``> -1`` [dimensionless].
        eta_max: Peak efficiency ``>= 0`` [dimensionless].
        log10Mpeak: Peak halo mass at ``z = 0`` [dex, same mass unit as ``log10M``].
        sigmaM0: Low-mass/high-z width ``> 0`` in ``ln(M)`` [dimensionless].
        tau: Additive high-mass width slope [dimensionless] (ignored if ``evolve_z=False``).
        zc: Cutoff redshift for ``sigma_M(z)`` [dimensionless] (ignored if ``evolve_z=False``).
        mup_Mpeak: Optional ``z / (1 + z)`` slope of ``log10Mpeak`` [dex].
        evolve_z: If ``False``, turns off all redshift evolution in ``eta(M, z)``.

    Returns:
        ``float64`` broadcast array ``eta(M, z)`` [dimensionless].

    Raises:
        TypeError: If ``evolve_z`` is not a Python ``bool``.
        ValueError: If concrete inputs are non-finite or violate ``z > -1``,
            ``eta_max >= 0``, ``sigmaM0 > 0``, or ``sigma_M(z) > 0``.
    """
    return _eta_split_lognormal(
        log10M, z, eta_max, log10Mpeak, sigmaM0, tau, zc,
        mup_Mpeak=mup_Mpeak, evolve_z=evolve_z, multiplicative=False,
    )


def eta_y23(
    log10M: ArrayLike,
    z: ArrayLike,
    eta_max: ArrayLike,
    log10Mpeak: ArrayLike,
    sigmaM0: ArrayLike,
    tau: ArrayLike = 0.0,
    zc: ArrayLike = 2.15,
    *,
    mup_Mpeak: ArrayLike = 0.0,
    evolve_z: bool = True,
) -> Array:
    """Yan+2023 Eq. 2.39 multiplicative efficiency ``eta(M, z)`` [dimensionless].

    Uses ``sigma_high(z) = sigmaM0 * (1 - (tau / zc) * max(0, zc - z))`` for
    ``M >= M_peak(z)`` (guaranteeing ``sigma_M(z) > 0`` for all ``z >= 0``
    whenever ``tau < 1`` and ``zc > 0``).

    Args:
        log10M: Halo mass ``log10(M)`` [dex], broadcastable with ``z``.
        z: Redshift ``> -1`` [dimensionless].
        eta_max: Peak efficiency ``>= 0`` [dimensionless].
        log10Mpeak: Peak halo mass at ``z = 0`` [dex, same mass unit as ``log10M``].
        sigmaM0: Low-mass/high-z width ``> 0`` in ``ln(M)`` [dimensionless].
        tau: Multiplicative high-mass width fraction [dimensionless] (ignored if ``evolve_z=False``).
        zc: Cutoff redshift ``> 0`` [dimensionless] (ignored if ``evolve_z=False``).
        mup_Mpeak: Optional ``z / (1 + z)`` slope of ``log10Mpeak`` [dex].
        evolve_z: If ``False``, turns off all redshift evolution in ``eta(M, z)``.

    Returns:
        ``float64`` broadcast array ``eta(M, z)`` [dimensionless].

    Raises:
        TypeError: If ``evolve_z`` is not a Python ``bool``.
        ValueError: If concrete inputs are non-finite or violate ``z > -1``,
            ``eta_max >= 0``, ``sigmaM0 > 0``, ``zc > 0``, or ``sigma_M(z) > 0``.
    """
    return _eta_split_lognormal(
        log10M, z, eta_max, log10Mpeak, sigmaM0, tau, zc,
        mup_Mpeak=mup_Mpeak, evolve_z=evolve_z, multiplicative=True,
    )


def tinker_wetzel10_shmf(m_over_M: ArrayLike) -> Array:
    """Tinker & Wetzel (2010) Eq. 10 subhalo mass function ``dN_sub / dlog10 m``.

    .. math::

        \\frac{dN_{\\rm sub}}{d\\log_{10} m}\\!\\left(\\frac{m}{M_h}\\right)
        = 0.30\\,\\ln(10)\\left(\\frac{m}{M_h}\\right)^{-0.7}
          \\exp\\!\\left[-9.9\\left(\\frac{m}{M_h}\\right)^{2.5}\\right]
        \\quad [\\mathrm{dex}^{-1}]

    Args:
        m_over_M: Dimensionless subhalo-to-host mass ratio ``m / M_h > 0``.

    Returns:
        ``float64`` array matching ``m_over_M.shape`` in ``dex^-1``.

    Raises:
        ValueError: If concrete ``m_over_M`` is non-finite or ``<= 0``.
    """
    x = jnp.asarray(m_over_M, dtype=jnp.float64)
    x_raw = jax.lax.stop_gradient(x)
    is_invalid = (~jnp.isfinite(x_raw)) | (x_raw <= 0.0)
    _check_concrete(is_invalid, "m_over_M must be finite and strictly positive (> 0).")
    is_huge = (~is_invalid) & (x_raw >= _SHMF_SAT_X)
    safe_x = jnp.where(is_invalid | is_huge, 1.0, x)
    val = (0.30 * _LN10) * jnp.power(safe_x, -0.7) * jnp.exp(-9.9 * jnp.power(safe_x, 2.5))
    return jnp.where(is_invalid, jnp.nan, jnp.where(is_huge, 0.0, val))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SFRGrid:
    """Immutable JAX pytree holding central and integrated subhalo SFR grids.

    Attributes:
        sfr_cen: Central halo SFR ``SFR((1 - f_sub) M_h, z)`` before optional
            ``N_cen^IR``, shape ``(NMh, Nz)`` [``Msun yr^-1``].
        sfr_sub: Subhalo-integrated SFR ``int (dN_sub/dlog10m) SFR_sub dlog10m``,
            shape ``(NMh, Nz)`` [``Msun yr^-1``].
        f_sub: Static subhalo mass fraction in ``[0, 1)`` used for ``M_hc = (1 - f_sub) M_h``.
        model_name: Static registered SFR model name.
        evolve_z: Static boolean indicating whether ``eta(M, z)`` redshift
            evolution was enabled.
    """

    sfr_cen: Array
    sfr_sub: Array
    f_sub: float = DEFAULT_FSUB
    model_name: str = "M21"
    evolve_z: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.f_sub, bool) or not isinstance(self.f_sub, (int, float)) or not (0.0 <= float(self.f_sub) < 1.0):
            raise ValueError(f"SFRGrid.f_sub must be a float in [0, 1), got {self.f_sub!r}.")
        object.__setattr__(self, "f_sub", float(self.f_sub))
        if not isinstance(self.model_name, str):
            raise TypeError(f"SFRGrid.model_name must be a str, got {type(self.model_name).__name__}.")
        _check_bool(self.evolve_z, "SFRGrid.evolve_z")

    def tree_flatten(self) -> tuple[tuple[Array, Array], tuple[float, str, bool]]:
        return (self.sfr_cen, self.sfr_sub), (self.f_sub, self.model_name, self.evolve_z)

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[float, str, bool], children: tuple[Array, Array]
    ) -> "SFRGrid":
        return cls(
            sfr_cen=children[0],
            sfr_sub=children[1],
            f_sub=aux_data[0],
            model_name=aux_data[1],
            evolve_z=aux_data[2],
        )

    @property
    def sfr_tot(self) -> Array:
        """Total halo SFR ``sfr_cen + sfr_sub`` (at ``N_cen^IR = 1``), shape ``(NMh, Nz)``."""
        return self.sfr_cen + self.sfr_sub


M21_SFR_SPEC = ModelSpec(
    name="M21",
    description=(
        "Maniyar+2021 (A&A 645 A40, Table 2) additive split log-normal SFR "
        "efficiency with optional z/(1+z) peak-mass evolution. Note: Table 2 "
        "defaults (sigmaM0=1.75, tau=1.17, zc=1.5) satisfy sigma_M(z) > 0 for "
        "z > 0.0043 (all physical Limber grids z >= 0.01)."
    ),
    params=(
        ParamSpec("eta_max", 0.42, (0.0, 2.0), "", "Peak star-formation efficiency."),
        ParamSpec("log10Mpeak", 12.94, (10.0, 15.0), "dex(Msun)", "Peak-efficiency halo mass at z=0 [Msun]."),
        ParamSpec("sigmaM0", 1.75, (0.05, 4.0), "", "Low-mass/high-z width in ln(M)."),
        ParamSpec("tau", 1.17, (0.0, 3.0), "", "Additive high-mass width evolution slope."),
        ParamSpec("zc", 1.5, (0.1, 5.0), "", "Cutoff redshift for sigma_M(z) evolution."),
        ParamSpec("mup_Mpeak", 0.0, (-5.0, 5.0), "dex", "Optional z/(1+z) slope of log10Mpeak.", fixed=True),
    ),
)

Y23_SFR_SPEC = ModelSpec(
    name="Y23",
    description=(
        "Yan+2023 (arXiv:2310.10848, Eq. 2.39 & Table 3/4) multiplicative split "
        "log-normal SFR efficiency with optional z/(1+z) peak-mass evolution."
    ),
    params=(
        ParamSpec("eta_max", 1.0, (0.0, 2.0), "", "Peak star-formation efficiency (degenerate with L0)."),
        ParamSpec("log10Mpeak", 11.79, (10.0, 15.0), "dex(Msun)", "Peak-efficiency halo mass at z=0 [Msun]."),
        ParamSpec("sigmaM0", 2.48, (0.05, 4.0), "", "Low-mass/high-z width in ln(M)."),
        ParamSpec("tau", 0.5, (0.0, 0.99), "", "Multiplicative high-mass width evolution fraction (< 1)."),
        ParamSpec("zc", 2.15, (0.1, 5.0), "", "Cutoff redshift for sigma_M(z) evolution (> 0)."),
        ParamSpec("mup_Mpeak", 0.0, (-5.0, 5.0), "dex", "Optional z/(1+z) slope of log10Mpeak.", fixed=True),
    ),
)


def _m21_eta_grid(log10M: Array, z: Array, params: Mapping[str, Any]) -> Array:
    return eta_m21(
        log10M, z, params["eta_max"], params["log10Mpeak"],
        params["sigmaM0"], params["tau"], params["zc"], mup_Mpeak=params["mup_Mpeak"],
    )


def _y23_eta_grid(log10M: Array, z: Array, params: Mapping[str, Any]) -> Array:
    return eta_y23(
        log10M, z, params["eta_max"], params["log10Mpeak"],
        params["sigmaM0"], params["tau"], params["zc"], mup_Mpeak=params["mup_Mpeak"],
    )


SFR_REGISTRY: ModelRegistry[SFRModelFn] = ModelRegistry("sfr")
SFR_REGISTRY.register("M21", _m21_eta_grid, M21_SFR_SPEC)
SFR_REGISTRY.register("Y23", _y23_eta_grid, Y23_SFR_SPEC)

_BUILTIN_ETA_FNS: frozenset[SFRModelFn] = frozenset({_m21_eta_grid, _y23_eta_grid})
_ZEVOL_PARAM_NAMES: frozenset[str] = frozenset({"tau", "zc", "mup_Mpeak"})


def _resolve_sfr_params(
    name: str,
    spec: ModelSpec,
    params: Mapping[str, Any] | None,
    *,
    use_little_h: bool,
    evolve_z: bool = True,
    is_builtin: bool = True,
) -> Mapping[str, Any]:
    exempt_zevol = is_builtin and (not evolve_z)
    if params is None:
        resolved: Mapping[str, Any] = spec.defaults()
        default_filled = frozenset(spec.required_params)
    else:
        if not isinstance(params, Mapping):
            raise TypeError(
                f"Parameters for SFR model '{name}' must be a Mapping, got {type(params).__name__}."
            )
        keys, allowed = set(params.keys()), set(spec.required_params)
        extra = sorted(keys - allowed)
        if extra:
            raise KeyError(f"Unknown parameter(s) for SFR model '{name}': {extra}.")
        req_free = set(spec.free_params)
        if exempt_zevol:
            req_free = req_free - _ZEVOL_PARAM_NAMES
        missing = sorted(req_free - keys)
        if missing:
            raise KeyError(f"Missing required parameter(s) for SFR model '{name}': {missing}.")
        default_filled = frozenset(allowed - keys)
        defaults = spec.defaults()
        resolved = {k: params[k] if k in params else defaults[k] for k in spec.required_params}

    if use_little_h and default_filled:
        pmap = spec.param_map
        h_keys = sorted(k for k in default_filled if pmap[k].units in _H_DEPENDENT_UNITS)
        if h_keys:
            warnings.warn(
                f"SFR model '{name}' evaluated on use_little_h=True grid with physical "
                f"Msun default(s) for {h_keys}; pass mass parameters in Msun/h explicitly.",
                UserWarning,
                stacklevel=3,
            )
    for k, v in resolved.items():
        if exempt_zevol and k in _ZEVOL_PARAM_NAMES:
            continue
        _check_concrete(
            ~jnp.isfinite(jnp.asarray(v, dtype=jnp.float64)),
            f"Parameter '{k}' for SFR model '{name}' must be finite.",
        )
    return resolved


def evaluate_sfr(
    grid: CosmologyGrid,
    params: Mapping[str, Any] | None = None,
    *,
    model: str = "M21",
    evolve_z: bool = True,
    f_sub: float = DEFAULT_FSUB,
    Nm_sub: int = DEFAULT_NM_SUB,
    log10_m_min: float = DEFAULT_LOG10_M_MIN,
    subhalo_mf: Callable[[Array], Array] | None = None,
    use_cb: bool = True,
    use_exact_Ez: bool = True,
    registry: ModelRegistry[SFRModelFn] = SFR_REGISTRY,
) -> SFRGrid:
    """Evaluate central and vectorized subhalo SFR grids on ``grid``.

    Computes ``SFR_cen = SFR((1 - f_sub) M_h, z)`` and integrates subhalo SFR
    over ``log10(m / Msun) in [log10_m_min, log10((1 - f_sub) M_h / Msun)]``
    with composite Simpson weights using ``SFR_sub = min(SFR(m), (m / M_hc) SFR(M_hc))``.

    When wrapping with ``jax.jit``, mark configuration options as static:
    ``static_argnames=("model", "evolve_z", "f_sub", "Nm_sub", "log10_m_min",
    "subhalo_mf", "use_cb", "use_exact_Ez", "registry")``.

    Note on quadrature & higher-order AD:
        Because ``min(SFR(m), (m / M_hc) SFR(M_hc))`` has a moving ``C^0`` slope
        kink for ``M_hc > M_peak(z)``, fixed-grid composite Simpson (`Nm_sub=99`)
        achieves ``< 1e-3`` relative value accuracy at fiducial parameters with
        ``O(dlog10m)`` 1st-derivative convergence on ``sfr_sub``. Second
        derivatives via ``jax.hessian`` omit the moving-kink Leibniz boundary
        term; use Gauss-Newton ``J^T C^-1 J`` Fisher matrices rather than
        ``jax.hessian`` on ``sfr_sub``.

    Args:
        grid: :class:`CosmologyGrid`.
        params: Named SFR parameter dict (uses ``registry.get_spec(model).defaults()``
            if ``None``). Mass parameters match ``grid.use_little_h`` units.
            When ``evolve_z=False`` on built-in models, ``tau``, ``zc``, and
            ``mup_Mpeak`` may be omitted (only ``eta_max``, ``log10Mpeak``,
            ``sigmaM0`` are required).
        model: Registered SFR model name (default ``"M21"``; also ``"Y23"``).
        evolve_z: If ``True`` (default), includes redshift evolution in
            ``sigma_M(z)`` and ``M_peak(z)``; if ``False``, turns off all
            redshift evolution in built-in ``eta(M, z)`` models.
        f_sub: Subhalo mass fraction in ``[0, 1)`` (default ``0.134``).
        Nm_sub: Number of subhalo quadrature nodes ``>= 3`` (default ``99``, odd).
        log10_m_min: Minimum subhalo mass in physical ``dex(Msun)`` (default ``5.0``).
        subhalo_mf: Optional callable ``(m_over_M) -> dN_sub/dlog10m`` of matching
            shape ``(Nm_sub, NMh)`` (defaults to :func:`tinker_wetzel10_shmf`).
        use_cb: Passed to :func:`baryon_accretion_rate` (default ``True``).
        use_exact_Ez: Passed to :func:`baryon_accretion_rate` (default ``True``).
        registry: :class:`ModelRegistry` of SFR efficiency models.

    Returns:
        :class:`SFRGrid` pytree with ``sfr_cen`` and ``sfr_sub`` of shape
        ``(NMh, Nz)`` in ``Msun yr^-1`` (strictly ``h``-invariant).

    Raises:
        KeyError: If ``model`` is unregistered or ``params`` has unknown/missing keys.
        TypeError: If flag types, ``params``, or ``subhalo_mf`` have invalid types.
        ValueError: If ``evolve_z=False`` is passed for a custom model, if static
            options or concrete parameters violate domain bounds, or if a custom
            ``eta_fn`` / ``subhalo_mf`` returns an incompatible shape.
    """
    ev_z = _check_bool(evolve_z, "evolve_z")
    if isinstance(f_sub, bool) or not isinstance(f_sub, (int, float)) or not (0.0 <= float(f_sub) < 1.0):
        raise ValueError(f"f_sub must be a finite float in [0, 1), got {f_sub!r}.")
    if isinstance(Nm_sub, bool) or not isinstance(Nm_sub, int) or Nm_sub < 3:
        raise ValueError(f"Nm_sub must be an int >= 3, got {Nm_sub!r}.")
    if isinstance(log10_m_min, bool) or not isinstance(log10_m_min, (int, float)) or not math.isfinite(float(log10_m_min)):
        raise ValueError(f"log10_m_min must be a finite float, got {log10_m_min!r}.")
    if subhalo_mf is not None and not callable(subhalo_mf):
        raise TypeError("subhalo_mf must be callable or None.")

    f_sub_f = float(f_sub)
    lm_min_f = float(log10_m_min)
    eta_fn = registry.get(model)
    is_builtin = eta_fn in _BUILTIN_ETA_FNS
    if not ev_z and not is_builtin:
        raise ValueError(
            f"evolve_z=False is only supported for built-in SFR models ('M21', 'Y23'), "
            f"not custom model '{model}'."
        )

    resolved = _resolve_sfr_params(
        model,
        registry.get_spec(model),
        params,
        use_little_h=grid.use_little_h,
        evolve_z=ev_z,
        is_builtin=is_builtin,
    )
    shmf_fn = tinker_wetzel10_shmf if subhalo_mf is None else subhalo_mf

    one_m_fsub = 1.0 - f_sub_f
    Mhc_msun = one_m_fsub * grid.Mh_msun  # (NMh,) [Msun]
    log10_Mhc_msun = grid.log10Mh_msun + math.log10(one_m_fsub)  # (NMh,) [dex(Msun)]
    log10_Mhc_grid = grid.log10Mh + math.log10(one_m_fsub)  # (NMh,) [grid dex]

    delta = log10_Mhc_msun - lm_min_f  # (NMh,)
    delta_raw = jax.lax.stop_gradient(delta)
    bad_delta = (~jnp.isfinite(delta_raw)) | (delta_raw <= 0.0)
    _check_concrete(
        bad_delta,
        f"All central halo masses (1-f_sub)*Mh must exceed 10^{lm_min_f} Msun.",
    )
    safe_delta = jnp.where(bad_delta, 1.0, delta)

    # Warn if concrete sigmaM0 is so narrow that the subhalo grid under-resolves it.
    if is_builtin:
        try:
            max_dlogm = float(jnp.max(safe_delta)) / (Nm_sub - 1)
            sig_dex = float(jnp.min(jnp.asarray(resolved["sigmaM0"], dtype=jnp.float64))) / _LN10
            if 0.0 < sig_dex < 2.0 * max_dlogm:
                warnings.warn(
                    f"Subhalo quadrature step (max dlog10m={max_dlogm:.4f} dex at "
                    f"Nm_sub={Nm_sub}) under-resolves narrow sigmaM0/ln(10)={sig_dex:.4f} dex; "
                    "increase Nm_sub for accurate subhalo SFR integration.",
                    UserWarning,
                    stacklevel=2,
                )
        except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
            pass

    # For built-in linear-in-eta_max models, factor eta_max outside jnp.minimum
    # so d(sfr_sub)/d(eta_max) at the valid boundary eta_max == 0.0 is exact
    # (avoids 0 == 0 tie-breaking averaging in jnp.minimum).
    if is_builtin:
        emax = jnp.asarray(resolved["eta_max"], dtype=jnp.float64)
        emax_raw = jax.lax.stop_gradient(emax)
        bad_emax = (~jnp.isfinite(emax_raw)) | (emax_raw < 0.0)
        _check_concrete(bad_emax, "eta_max must be finite and >= 0.")
        safe_emax = jnp.where(bad_emax, 0.0, emax)
        eta_call = eta_m21 if eta_fn is _m21_eta_grid else eta_y23

        def _eval_eta(log10M_in: Array, z_in: Array) -> Array:
            return eta_call(
                log10M_in, z_in, 1.0, resolved["log10Mpeak"],
                resolved["sigmaM0"], resolved["tau"], resolved["zc"],
                mup_Mpeak=resolved["mup_Mpeak"], evolve_z=ev_z,
            )
    else:
        bad_emax = False
        safe_emax = jnp.asarray(1.0, dtype=jnp.float64)

        def _eval_eta(log10M_in: Array, z_in: Array) -> Array:
            return jnp.asarray(eta_fn(log10M_in, z_in, resolved), dtype=jnp.float64)

    bar_cen = baryon_accretion_rate(
        grid, Mhc_msun, use_cb=use_cb, use_exact_Ez=use_exact_Ez
    )  # (NMh, Nz)
    eta_cen = _eval_eta(log10_Mhc_grid[:, None], grid.z[None, :])
    if eta_cen.shape != (grid.NMh, grid.Nz):
        raise ValueError(
            f"SFR model '{model}' returned central eta shape {eta_cen.shape}, "
            f"expected {(grid.NMh, grid.Nz)}."
        )
    sfr_cen_unit = eta_cen * bar_cen  # (NMh, Nz)

    # Vectorized subhalo quadrature on affine-rescaled unit interval t in [0, 1]
    t = jnp.linspace(0.0, 1.0, Nm_sub, dtype=jnp.float64)  # (Nm_sub,)
    w_t = simpson_weights(t)  # (Nm_sub,)
    log10_m_sub_msun = lm_min_f + t[:, None] * safe_delta[None, :]  # (Nm_sub, NMh)
    m_sub_msun = jnp.power(10.0, log10_m_sub_msun)  # (Nm_sub, NMh)
    h_shift = jnp.log10(grid.h) if grid.use_little_h else 0.0
    log10_m_sub_grid = log10_m_sub_msun + h_shift  # (Nm_sub, NMh)

    bar_sub = baryon_accretion_rate(
        grid, m_sub_msun, use_cb=use_cb, use_exact_Ez=use_exact_Ez
    )  # (Nm_sub, NMh, Nz)
    eta_sub = _eval_eta(log10_m_sub_grid[:, :, None], grid.z[None, None, :])
    if eta_sub.shape != (Nm_sub, grid.NMh, grid.Nz):
        raise ValueError(
            f"SFR model '{model}' returned subhalo eta shape {eta_sub.shape}, "
            f"expected {(Nm_sub, grid.NMh, grid.Nz)}."
        )
    sfr_II = eta_sub * bar_sub  # (Nm_sub, NMh, Nz)

    m_over_Mhc = jnp.power(10.0, (t[:, None] - 1.0) * safe_delta[None, :])  # (Nm_sub, NMh)
    sfr_I = m_over_Mhc[:, :, None] * sfr_cen_unit[None, :, :]  # (Nm_sub, NMh, Nz)
    shmf_raw = jnp.asarray(shmf_fn(one_m_fsub * m_over_Mhc), dtype=jnp.float64)
    if shmf_raw.shape != (Nm_sub, grid.NMh):
        raise ValueError(
            f"subhalo_mf returned shape {shmf_raw.shape}, expected {(Nm_sub, grid.NMh)}."
        )

    integrand = jnp.minimum(sfr_II, sfr_I) * shmf_raw[:, :, None]  # (Nm_sub, NMh, Nz)
    sfr_sub_unit = simpson_integrate(integrand, w_t, axis=0) * safe_delta[:, None]

    sfr_cen = jnp.where(bad_emax, jnp.nan, safe_emax * sfr_cen_unit)
    sfr_sub = jnp.where(
        bad_delta[:, None] | bad_emax, jnp.nan, safe_emax * sfr_sub_unit
    )
    return SFRGrid(
        sfr_cen=sfr_cen,
        sfr_sub=sfr_sub,
        f_sub=f_sub_f,
        model_name=model,
        evolve_z=ev_z,
    )
