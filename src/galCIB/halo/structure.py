"""Pure-JAX cosmology-only halo structure: sigma(R), peak height, c(M,z), Tinker+10 bias.

Decouples cosmology-dependent halo structure (:class:`HaloStructure`) from
astrophysical profile parameters (e.g., ELG ``f_exp``, ``tau_exp``,
``lambda_NFW``) so HMC/NUTS sampling never recomputes ``sigma(R)``,
concentration, or halo bias when only profile parameters vary.

Unit & Coordinate Conventions
-----------------------------
All functions respect ``grid.use_little_h``:
- ``use_little_h=False`` (default): ``Mh`` in ``Msun``, ``k`` in comoving
  ``Mpc^-1``, Lagrangian radius ``R_L`` in comoving ``Mpc``.
- ``use_little_h=True``: ``Mh`` in ``Msun / h``, ``k`` in comoving ``h Mpc^-1``,
  Lagrangian radius ``R_L`` in comoving ``Mpc / h`` (densities ``rho_crit``
  and ``mean_density0``, stored in physical ``Msun Mpc^-3``, are converted by
  ``1 / h^2`` so dimensionless ``k * R``, ``sigma(R)``, ``nu``, ``c``, and
  ``b_h`` are strictly ``h``-invariant).

Halo Convention Switch (``halo_convention``)
--------------------------------------------
:func:`compute_halo_structure` accepts a single explicit ``halo_convention``
switch so coupled concentration and radius conventions cannot be mixed into an
unphysical hybrid:

- ``"canonical"`` (default): Literature-consistent Diemer & Kravtsov (2015,
  arXiv:1407.4730, Eqs. 1, 9 & Table 3; Colossus ``diemer15``) using comoving
  Lagrangian peak height ``nu = delta_c / sigma(R_L, z)`` and comoving halo
  radii ``R_{Delta,c,com} = (1 + z) R_{Delta,c,phys}`` matching comoving
  wavenumber ``grid.k`` (Asgari, Mead & Heymans 2023, arXiv:2303.08752 §§3.1,
  3.5; Cooray & Sheth 2002, astro-ph/0206508).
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

from ..cosmology.grid import CosmologyGrid

# 13-term Taylor coefficients for the spherical top-hat window function:
#   W(x) = 3 * (sin x - x cos x) / x^3 = sum_{n=0}^inf (-1)^n * 3*(2n+2)/(2n+3)! * x^(2n)
# At |x| = 1.0, the n=12 term is ~7.2e-27 (far below float64 machine epsilon) and
# direct trig evaluation for |x| >= 1.0 avoids higher-order AD cancellation.
_TOPHAT_TAYLOR_COEFFS: tuple[float, ...] = tuple(
    ((-1) ** n) * (3.0 * (2 * n + 2)) / math.factorial(2 * n + 3) for n in range(13)
)
_TOPHAT_SMALL_X_THRESHOLD = 1.0
_TOPHAT_HUGE_X_THRESHOLD = 1e150

# Diemer & Kravtsov (2015, arXiv:1407.4730, Table 3) c_200c(nu, n_k) parameters
_DK15_MEDIAN = (6.58, 1.37, 6.82, 1.42, 1.12, 1.69)
_DK15_MEAN = (7.14, 1.60, 4.10, 0.75, 1.40, 0.67)
_DK15_KAPPA = 0.69

_VALID_DELTA_WRT = ("mean", "crit")
_VALID_NU_DEF = ("lagrangian", "r_delta")
_VALID_HALO_CONVENTIONS = ("canonical", "legacy_dopplercib")


def _validate_positive_finite(name: str, value: float) -> float:
    """Validate that a static scalar parameter is finite and strictly positive."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"{name} must be finite and strictly positive, got {value}."
        )
    return val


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


def _density_h_factor(grid: CosmologyGrid) -> Array | float:
    """Conversion factor from physical ``Msun Mpc^-3`` to grid mass/length^3 units.

    When ``grid.use_little_h=False``, returns ``1.0``.
    When ``grid.use_little_h=True``, ``Mh`` is in ``Msun / h`` and radii are in
    ``Mpc / h``, so density in ``(Msun / h) / (Mpc / h)^3 = h^2 Msun Mpc^-3``
    has numerical value ``rho_phys / h^2``.
    """
    if grid.use_little_h:
        return 1.0 / (grid.h * grid.h)
    return 1.0


def lagrangian_radius(grid: CosmologyGrid) -> Array:
    """Compute the comoving Lagrangian halo radius ``R_L(M_h) = (3 M_h / (4 pi rho_m,0))^(1/3)``.

    Args:
        grid: :class:`CosmologyGrid` supplying ``Mh``, ``mean_density0``, and
            unit convention ``use_little_h``.

    Returns:
        Comoving Lagrangian radii of shape ``(NMh,)`` in ``Mpc`` (or ``Mpc / h``
        when ``grid.use_little_h=True``).
    """
    rho_m0 = grid.mean_density0 * _density_h_factor(grid)
    r3 = 3.0 * grid.Mh / (4.0 * math.pi * rho_m0)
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
            legacy :class:`SatProfile`, ``DopplerCIB`` ``hmf_unfw_bias.py:41-49``,
            and Colossus ``mass_so.M_to_R``).

    Returns:
        Halo radii of shape ``(NMh, Nz)`` in comoving (``comoving_radius=True``)
        or physical (``comoving_radius=False``) ``Mpc`` (or ``Mpc / h`` when
        ``grid.use_little_h=True``).

    Raises:
        ValueError: If ``delta_h`` is non-finite or ``<= 0``.
    """
    dh = _validate_positive_finite("delta_h", delta_h)
    rho_c = grid.rho_crit * _density_h_factor(grid)
    r3 = 3.0 * grid.Mh[:, None] / (4.0 * math.pi * dh * rho_c[None, :])
    r_phys = jnp.cbrt(r3)
    if comoving_radius:
        return r_phys * (1.0 + grid.z)[None, :]
    return r_phys


def sigma_R(radius: ArrayLike, grid: CosmologyGrid) -> Array:
    """Compute RMS linear matter fluctuation ``sigma(R, z)`` via Simpson quadrature.

    Evaluates:
    ``sigma^2(R, z) = (1 / (2 pi^2)) int d(ln k) k^3 P_lin(k, z) W^2(k R)``
    using precomputed composite Simpson weights ``grid.w_lnk``.

    Args:
        radius: Smoothing radius array of shape ``(NMh,)`` or ``(NMh, Nz)`` in
            ``Mpc`` (or ``Mpc / h`` matching ``grid.k``).
        grid: :class:`CosmologyGrid` supplying ``k``, ``pk_grid``, and ``w_lnk``.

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

    # Multiply pk * k step-by-step to avoid premature k^3 overflow for extreme k.
    prefact = 0.5 / (math.pi * math.pi)
    k_row = grid.k[None, :]
    weighted_rest = (
        prefact * (((grid.pk_grid.T * k_row) * k_row) * k_row) * grid.w_lnk[None, :]
    )

    if rad.ndim == 1:
        # 2D contraction avoids materializing an (NMh, Nz, Nk) intermediate.
        wrk = tophat_window(rad[:, None] * grid.k[None, :])
        integ = jnp.einsum("mk,zk->mz", wrk * wrk, weighted_rest)
    else:
        wrk = tophat_window(rad[:, :, None] * grid.k[None, None, :])
        integ = jnp.einsum("mzk,zk->mz", wrk * wrk, weighted_rest)

    # Double-jnp.where guard: finite <= 0 -> 0.0 (zero grad); +inf -> +inf
    # (zero grad); NaN / -inf -> NaN (never silently swallowed to 0.0).
    is_finite = jnp.isfinite(integ)
    is_pos_finite = (integ > 0.0) & is_finite
    safe_integ = jnp.where(is_pos_finite, integ, 1.0)
    non_pos_or_nonfinite = jnp.where(
        is_finite,
        0.0,
        jnp.where(integ > 0.0, jnp.inf, jnp.nan),
    )
    return jnp.where(is_pos_finite, jnp.sqrt(safe_integ), non_pos_or_nonfinite)


def peak_height_nu(
    grid: CosmologyGrid,
    radius: ArrayLike | None = None,
    *,
    delta_c: float = 1.686,
) -> Array:
    """Compute linear collapse peak height ``nu(M_h, z) = delta_c / sigma(R, z)``.

    Args:
        grid: :class:`CosmologyGrid`.
        radius: Optional smoothing radius of shape ``(NMh,)`` or ``(NMh, Nz)``.
            If ``None`` (default), uses comoving :func:`lagrangian_radius`.
        delta_c: Spherical collapse critical overdensity (default ``1.686``).
            Must be finite and strictly positive.

    Returns:
        Peak height ``nu(M_h, z)`` of shape ``(NMh, Nz)`` [dimensionless].

    Raises:
        ValueError: If ``delta_c`` is non-finite or ``<= 0``, or if ``radius``
            has invalid shape.
    """
    dc = _validate_positive_finite("delta_c", delta_c)
    rad = lagrangian_radius(grid) if radius is None else radius
    sig = sigma_R(rad, grid)
    return dc / sig


def diemer_kravtsov_concentration(
    grid: CosmologyGrid,
    r200: ArrayLike | None = None,
    *,
    delta_h: float = 200.0,
    use_mean: bool = False,
    nu_def: str = "lagrangian",
    nu: ArrayLike | None = None,
    _warn_legacy: bool = True,
) -> Array:
    """Compute halo concentration ``c(M_h, z)`` via Diemer & Kravtsov (2015).

    Evaluates Eq. 9 & Table 3 of Diemer & Kravtsov (2015, arXiv:1407.4730) with
    local power-spectrum slope ``n(k_R)`` at ``k_R = 0.69 * 2 pi / R_L``
    (clamped to ``grid.k`` boundaries via ``jnp.interp``).

    .. note::
        **Peak-height convention (``nu_def``):**
        - ``nu_def="lagrangian"`` (default): Canonical Diemer & Kravtsov (2015)
          and Colossus ``diemer15`` definition using Lagrangian peak height
          ``nu = delta_c / sigma(R_L, z)``.
        - ``nu_def="r_delta"``: Legacy :class:`SatProfile` / ``DopplerCIB``
          (``hmf_unfw_bias.py:73-83, 282-306``) convention evaluating ``nu`` at
          **physical** ``R_{Delta,c,phys}``, which overestimates ``c(M, z)`` by
          up to ~3.1x (emits a ``UserWarning``; see
          ``docs/LEGACY_PHYSICS_LEDGER.md``).

    .. note::
        DK15 Table 3 is calibrated specifically for ``c_200c``
        (``delta_h=200.0``). Do not pair this output with a non-200c radius
        ``R_{Delta,c}`` without an explicit NFW mass-definition conversion.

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
            canonical arXiv:1407.4730 / Colossus ``diemer15``) or ``"r_delta"``
            (legacy ``DopplerCIB`` / :class:`SatProfile` parity).
        nu: Optional precomputed Lagrangian peak height ``nu(M_h, z)`` of shape
            ``(NMh, Nz)`` used when ``nu_def="lagrangian"`` to avoid
            recomputing :func:`sigma_R`.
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
        nu_val = peak_height_nu(grid) if nu is None else jnp.asarray(nu, dtype=jnp.float64)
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
        nu_val = peak_height_nu(grid, radius=rad_delta)

    r_lag = lagrangian_radius(grid)
    k_r = _DK15_KAPPA * (2.0 * math.pi) / r_lag
    n_k = jnp.interp(k_r, grid.k, grid.dlnpk_dlnk)[:, None]

    phi0, phi1, eta0, eta1, alpha, beta = _DK15_MEAN if use_mean else _DK15_MEDIAN
    c_min = phi0 + phi1 * n_k
    nu_min = eta0 + eta1 * n_k
    ratio = nu_val / nu_min
    return 0.5 * c_min * (ratio ** (-alpha) + ratio**beta)


def tinker10_bias(
    nu: ArrayLike,
    *,
    delta_h: float = 200.0,
    delta_wrt: str = "mean",
    Om_z: ArrayLike | None = None,
    delta_c: float = 1.686,
) -> Array:
    """Compute Tinker et al. (2010) large-scale halo bias ``b(nu)``.

    Matches :meth:`SatProfile._compute_bnu` and Colossus ``tinker10`` (Eq. 6 &
    Table 2 of Tinker+2010; ``200m`` default). Uses the overflow-free identity
    ``nu^a / (nu^a + delta_c^a) = sigmoid(a * ln(nu / delta_c))`` and guards
    ``log10(delta) == 0`` for clean autodiff across extreme regimes.

    Args:
        nu: Peak height array of shape ``(NMh, Nz)`` (or arbitrary shape)
            [dimensionless], strictly positive.
        delta_h: Halo overdensity (default ``200.0``). Must be finite and
            strictly positive.
        delta_wrt: Overdensity reference, ``"mean"`` (default, ``200m``) or
            ``"crit"`` (converts via ``delta = delta_h / Om_z``).
        Om_z: Matter density parameter ``Omega_m(z)`` of shape ``(Nz,)``
            required when ``delta_wrt == "crit"``.
        delta_c: Collapse threshold (default ``1.686``). Must be finite and
            strictly positive.

    Returns:
        Halo bias ``b(nu)`` of the same shape as ``nu`` [dimensionless].

    Raises:
        ValueError: If ``delta_wrt`` is invalid, ``delta_h`` or ``delta_c`` is
            non-finite or ``<= 0``, or ``Om_z`` is missing when
            ``delta_wrt == "crit"``.
    """
    dh = _validate_positive_finite("delta_h", delta_h)
    dc = _validate_positive_finite("delta_c", delta_c)

    if delta_wrt == "mean":
        delta = jnp.asarray(dh, dtype=jnp.float64)
    elif delta_wrt == "crit":
        if Om_z is None:
            raise ValueError("Om_z must be provided when delta_wrt='crit'.")
        om = jnp.asarray(Om_z, dtype=jnp.float64)
        delta = dh / om
    else:
        raise ValueError(
            f"delta_wrt must be one of {_VALID_DELTA_WRT}, got {delta_wrt!r}."
        )

    nu_arr = jnp.asarray(nu, dtype=jnp.float64)
    y = jnp.log10(delta)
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
    return jnp.where(
        nu_pos_finite,
        b_valid,
        jnp.where(
            nu_arr == 0.0,
            b_zero,
            jnp.where(jnp.isposinf(nu_arr), jnp.inf, jnp.nan),
        ),
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HaloStructure:
    """Immutable JAX pytree caching cosmology-only halo structure quantities.

    .. note::
        ``r_delta`` is always computed relative to ``rho_crit(z)`` (``R_{Delta,c}``),
        whereas ``delta_wrt`` (default ``"mean"``, i.e. ``200m``) governs
        Tinker+2010 halo bias ``b_h`` (matching ``grid.hmf_grid`` ``200m``
        convention; see ``docs/LEGACY_PHYSICS_LEDGER.md`` for the ``200m`` vs.
        ``200c`` mass-definition harmonization note).

    Attributes:
        r_delta: Critical-overdensity radius ``R_{Delta,c}(M_h, z)``, shape
            ``(NMh, Nz)`` in comoving (``halo_convention="canonical"``) or
            physical (``halo_convention="legacy_dopplercib"``) ``Mpc`` (or
            ``Mpc / h``).
        c: Halo concentration ``c(M_h, z)``, shape ``(NMh, Nz)`` [dimensionless].
        r_s: Characteristic NFW scale radius ``r_s = r_delta / c``, shape
            ``(NMh, Nz)`` [same length convention as ``r_delta``].
        nu: Comoving Lagrangian peak height ``nu(M_h, z) = delta_c / sigma(R_L, z)``,
            shape ``(NMh, Nz)`` [dimensionless].
        b_h: Tinker+2010 halo bias ``b(M_h, z)``, shape ``(NMh, Nz)``
            [dimensionless].
        delta_h: Overdensity threshold (static metadata, default ``200.0``).
        delta_wrt: Bias overdensity reference ``"mean"`` or ``"crit"`` (static).
        use_mean_concentration: DK15 mean vs. median flag (static).
        halo_convention: ``"canonical"`` (default) or ``"legacy_dopplercib"``
            (static).
    """

    r_delta: Array
    c: Array
    r_s: Array
    nu: Array
    b_h: Array
    delta_h: float = 200.0
    delta_wrt: str = "mean"
    use_mean_concentration: bool = False
    halo_convention: str = "canonical"

    def __post_init__(self) -> None:
        dh = _validate_positive_finite("delta_h", self.delta_h)
        if self.delta_wrt not in _VALID_DELTA_WRT:
            raise ValueError(
                f"delta_wrt must be one of {_VALID_DELTA_WRT}, "
                f"got {self.delta_wrt!r}."
            )
        if self.halo_convention not in _VALID_HALO_CONVENTIONS:
            raise ValueError(
                f"halo_convention must be one of {_VALID_HALO_CONVENTIONS}, "
                f"got {self.halo_convention!r}."
            )
        object.__setattr__(self, "delta_h", dh)
        object.__setattr__(
            self, "use_mean_concentration", bool(self.use_mean_concentration)
        )

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, ...], tuple[float, str, bool, str]]:
        children = (self.r_delta, self.c, self.r_s, self.nu, self.b_h)
        aux = (
            self.delta_h,
            self.delta_wrt,
            self.use_mean_concentration,
            self.halo_convention,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[float, str, bool, str],
        children: tuple[Array, ...],
    ) -> "HaloStructure":
        delta_h, delta_wrt, use_mean, halo_convention = aux_data
        return cls(
            *children,
            delta_h=delta_h,
            delta_wrt=delta_wrt,
            use_mean_concentration=use_mean,
            halo_convention=halo_convention,
        )

    @classmethod
    def from_cosmology_grid(
        cls,
        grid: CosmologyGrid,
        *,
        delta_h: float = 200.0,
        delta_wrt: str = "mean",
        use_mean_concentration: bool = False,
        halo_convention: str = "canonical",
    ) -> "HaloStructure":
        """Compute and cache :class:`HaloStructure` from a :class:`CosmologyGrid`."""
        return compute_halo_structure(
            grid,
            delta_h=delta_h,
            delta_wrt=delta_wrt,
            use_mean_concentration=use_mean_concentration,
            halo_convention=halo_convention,
        )


def compute_halo_structure(
    grid: CosmologyGrid,
    *,
    delta_h: float = 200.0,
    delta_wrt: str = "mean",
    use_mean_concentration: bool = False,
    halo_convention: str = "canonical",
) -> HaloStructure:
    """Compute cosmology-only halo structure (:class:`HaloStructure`) in pure JAX.

    Pure functional (no global JAX config mutation) and fully compatible with
    ``jax.jit``, ``jax.vmap``, and Phase-2 differentiation w.r.t. cosmological
    arrays stored in ``grid``. When wrapping with ``jax.jit``, pass
    ``static_argnames=("delta_h", "delta_wrt", "use_mean_concentration",
    "halo_convention")`` if varying those keyword flags.

    Args:
        grid: :class:`CosmologyGrid`.
        delta_h: Overdensity threshold (default ``200.0``). Must be finite and
            strictly positive.
        delta_wrt: Overdensity reference for Tinker+2010 bias (``"mean"`` or
            ``"crit"``, default ``"mean"``). Note ``r_delta`` is always w.r.t.
            ``rho_crit(z)``.
        use_mean_concentration: Use DK15 mean relation if ``True``, median if
            ``False`` (default).
        halo_convention: Coupled concentration + radius convention:
            - ``"canonical"`` (default): Lagrangian ``nu(R_L)`` in DK15
              (arXiv:1407.4730; Colossus ``diemer15``) and comoving
              ``r_delta = (1 + z) * r_delta_phys`` matching comoving ``grid.k``
              (arXiv:2303.08752 §§3.1, 3.5).
            - ``"legacy_dopplercib"``: Legacy :class:`SatProfile` / ``DopplerCIB``
              (commit ``5ebdf04``, ``hmf_unfw_bias.py``) parity using Eulerian
              ``nu(R_{200c,phys})`` and physical ``r_delta`` (emits a
              ``UserWarning``; see ``docs/LEGACY_PHYSICS_LEDGER.md``).

    Returns:
        :class:`HaloStructure` pytree containing ``(r_delta, c, r_s, nu, b_h)``.

    Raises:
        ValueError: If ``delta_h`` is non-finite or ``<= 0``, if
            ``delta_wrt`` or ``halo_convention`` is invalid, or if
            ``halo_convention == "canonical"`` with ``delta_h != 200.0``
            (outside the DK15 ``c_200c`` calibration regime where ``R_Delta``
            and ``c_Delta`` must be computed like-for-like).
    """
    dh = _validate_positive_finite("delta_h", delta_h)
    if delta_wrt not in _VALID_DELTA_WRT:
        raise ValueError(
            f"delta_wrt must be one of {_VALID_DELTA_WRT}, got {delta_wrt!r}."
        )
    if halo_convention not in _VALID_HALO_CONVENTIONS:
        raise ValueError(
            f"halo_convention must be one of {_VALID_HALO_CONVENTIONS}, "
            f"got {halo_convention!r}."
        )

    is_legacy = halo_convention == "legacy_dopplercib"
    if not is_legacy and dh != 200.0:
        raise ValueError(
            f"compute_halo_structure(..., halo_convention='canonical') only "
            f"supports delta_h=200.0 (got delta_h={dh:g}): we are no longer "
            f"in the Delta=200c Diemer & Kravtsov (2015) calibration regime, "
            f"so R_Delta and c_Delta must both be computed like-for-like at "
            f"the same overdensity definition (e.g., via an explicit NFW "
            f"mass-definition conversion) rather than mixing R_{{Delta,c}} "
            f"with c_200c. Use halo_convention='legacy_dopplercib' strictly "
            f"for legacy SatProfile parity."
        )

    if is_legacy:
        extra_delta = (
            f" Additionally, delta_h={dh:g} != 200 pairs R_{{Delta,c}} with "
            f"unconverted DK15 c_200c."
            if dh != 200.0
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

    r200 = r_delta(grid, delta_h=dh, comoving_radius=not is_legacy)
    nu = peak_height_nu(grid)
    c = diemer_kravtsov_concentration(
        grid,
        r200=r200 if is_legacy else None,
        delta_h=dh,
        use_mean=use_mean_concentration,
        nu_def="r_delta" if is_legacy else "lagrangian",
        nu=None if is_legacy else nu,
        _warn_legacy=False,
    )
    rs = r200 / c
    b_h = tinker10_bias(
        nu,
        delta_h=dh,
        delta_wrt=delta_wrt,
        Om_z=grid.Om_z if delta_wrt == "crit" else None,
    )
    return HaloStructure(
        r_delta=r200,
        c=c,
        r_s=rs,
        nu=nu,
        b_h=b_h,
        delta_h=dh,
        delta_wrt=delta_wrt,
        use_mean_concentration=bool(use_mean_concentration),
        halo_convention=halo_convention,
    )
