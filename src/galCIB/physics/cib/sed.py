"""Pure-JAX CIB Spectral Energy Distribution (SED) models and bandpasses.

Implements:
- :class:`BandpassSet`: Immutable JAX pytree for observed-frame bandpass
  quadrature using exact composite Simpson weights (fixing legacy 100 GHz
  clipping), with optional moment-preserving adjoint compression (``n_quad``)
  and explicit loader :func:`load_planck_bandpasses` (zero hardcoded paths).
- Y23 parametric modified-blackbody + power-law SED (Yan+2023 Eq. 2.27 & 2.43):
  :func:`nu0_y23`, :func:`theta_y23`, :func:`doppler_alpha_y23`,
  :func:`sed_y23`, :func:`bandpass_doppler_alpha_y23`, parameterized by
  ``log10L0`` (default ``-6.8``, ``THEORY_VALIDATION.md`` §5) with
  ``gamma_dust=1.7`` (``fixed=True``) and dividing by physical
  ``grid.chi_mpc**2 * (1 + grid.z)`` so ``S_eff`` [``Jy Lsun^-1``] is strictly
  ``h``-invariant.
- M21 tabulated Planck SED via pure-JAX cubic-spline pytree
  :class:`TabulatedSED`, :func:`sed_m21`, and explicit FITS loader
  :func:`load_m21_planck_sed`.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any

from astropy.io import fits
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
import numpy as np
from scipy.constants import h as _PLANCK_H, k as _BOLTZMANN_K
from scipy.interpolate import CubicSpline

from ...cosmology.grid import CosmologyGrid
from ...numerics.quadrature import simpson_weights
from ...numerics.special import lambertw0
from ...params.registry import ModelRegistry
from ...params.spec import ModelSpec, ParamSpec

_H_OVER_KB: float = float(_PLANCK_H / _BOLTZMANN_K)  # K / Hz (exact 2019 SI)
_KB_OVER_H: float = float(_BOLTZMANN_K / _PLANCK_H)  # Hz / K (exact 2019 SI)
_PLANCK_HFI_FREQS_GHZ: tuple[float, ...] = (100.0, 143.0, 217.0, 353.0, 545.0, 857.0)
_HFI_FILENAME_RE = re.compile(r"HFI__avg_(\d+)_")
_EXP_UNDERFLOW_LN: float = 740.0  # exp(-740) ~ 1e-322 -> 0 in IEEE float64

# 11-term exact inverse Taylor coefficients of x0 / (1 - exp(-x0)) = 1 + eps
# for small eps = K - 1 in (0, 0.05), avoiding W_0(-K*exp(-K)) branch-point
# cancellation at K -> 1^+.
_X0_SMALL_K_COEFFS: tuple[float, ...] = (
    2.0,
    -2.0 / 3.0,
    4.0 / 9.0,
    -44.0 / 135.0,
    104.0 / 405.0,
    -40.0 / 189.0,
    7648.0 / 42525.0,
    -2848.0 / 18225.0,
    31712.0 / 229635.0,
    -23429344.0 / 189448875.0,
    89072576.0 / 795685275.0,
)

# Uniform SED registry callable: (grid, provider, params=None) -> S_eff (Nnu, Nz).
# ``provider`` is a BandpassSet for parametric SEDs (Y23) or TabulatedSED for
# tabulated SEDs (M21); both expose ``.nu_eff_ghz`` and ``.n_bands`` for Unit 3.
SEDModelFn = Callable[[CosmologyGrid, Any, Mapping[str, Any] | None], Array]


def _check_concrete(cond_bad: Array, message: str) -> None:
    try:
        if bool(jnp.any(cond_bad)):
            raise ValueError(message)
    except jax.errors.TracerBoolConversionError:
        pass


def _x_over_1m_emx(x: Array) -> Array:
    """Cancellation-free ``x / (1 - exp(-x))`` for ``x >= 0`` (exact 1st-3rd AD).

    Uses a 7-term Bernoulli series through ``x^12`` for ``x < 0.1`` (truncation
    ``< 1e-22``, 1st-3rd AD accurate to ``< 1e-12`` across the splice) and
    ``-x / expm1(-x)`` for ``x >= 0.1``.
    """
    is_small = jax.lax.stop_gradient(x) < 0.1
    xs = jnp.where(is_small, x, 0.0)
    x2 = xs * xs
    small_val = (
        1.0
        + 0.5 * xs
        + x2
        * (
            1.0 / 12.0
            + x2
            * (
                -1.0 / 720.0
                + x2
                * (
                    1.0 / 30240.0
                    + x2
                    * (
                        -1.0 / 1209600.0
                        + x2 * (1.0 / 47900160.0 - (691.0 / 1307674368000.0) * x2)
                    )
                )
            )
        )
    )
    xl = jnp.where(is_small, 1.0, x)
    large_val = -xl / jnp.expm1(-xl)
    return jnp.where(is_small, small_val, large_val)


def _project_bandpass_weights(
    nu_hz: np.ndarray, w_fine: np.ndarray, resp: np.ndarray, n_quad: int
) -> tuple[np.ndarray, np.ndarray]:
    """Moment-preserving linear-adjoint projection onto ``n_quad`` nodes."""
    idx = np.where(np.abs(resp) > 1e-5 * np.max(np.abs(resp)))[0]
    lo = float(nu_hz[max(0, int(idx[0]) - 2)]) if len(idx) else float(nu_hz[0])
    hi = float(nu_hz[min(len(nu_hz) - 1, int(idx[-1]) + 2)]) if len(idx) else float(nu_hz[-1])

    n_core = max(4, (3 * n_quad) // 4)
    n_lo = max(2, n_quad // 16) if lo > float(nu_hz[0]) else 0
    n_hi = max(2, n_quad - n_core - n_lo) if hi < float(nu_hz[-1]) else 0
    n_core = n_quad - n_lo - n_hi

    parts = []
    if n_lo > 0:
        parts.append(np.linspace(float(nu_hz[0]), lo, n_lo, endpoint=False))
    parts.append(np.linspace(lo, hi, n_core, endpoint=True))
    if n_hi > 0:
        if hi > 0.0:
            parts.append(np.geomspace(hi, float(nu_hz[-1]), n_hi + 1)[1:])
        else:
            parts.append(np.linspace(hi, float(nu_hz[-1]), n_hi + 1)[1:])
    grid_q = np.unique(np.concatenate(parts))
    while len(grid_q) < n_quad:
        mid = 0.5 * (grid_q[:-1] + grid_q[1:])
        need = n_quad - len(grid_q)
        new_grid = np.unique(np.concatenate([grid_q, mid[:need]]))
        if len(new_grid) == len(grid_q):
            break
        grid_q = new_grid
    grid_q = grid_q[:n_quad]

    i_hi = np.clip(np.searchsorted(grid_q, nu_hz, side="right"), 1, len(grid_q) - 1)
    i_lo = i_hi - 1
    frac = np.clip((nu_hz - grid_q[i_lo]) / (grid_q[i_hi] - grid_q[i_lo]), 0.0, 1.0)
    w_q = np.zeros(len(grid_q), dtype=np.float64)
    np.add.at(w_q, i_lo, w_fine * (1.0 - frac))
    np.add.at(w_q, i_hi, w_fine * frac)
    return grid_q, w_q


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BandpassSet:
    """Immutable JAX pytree of observed-frame bandpass quadrature grids & weights.

    Attributes:
        nu_obs_hz: Observed-frame frequencies of shape ``(Nnu, Nq)`` [``Hz``].
        weights: Normalized bandpass quadrature weights of shape ``(Nnu, Nq)``
            [dimensionless], satisfying ``sum_q weights[b, q] == 1``.
        nu_eff_ghz: Static tuple of nominal channel frequencies [``GHz``].
    """

    nu_obs_hz: Array
    weights: Array
    nu_eff_ghz: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.nu_obs_hz.ndim != 2 or self.weights.shape != self.nu_obs_hz.shape:
            raise ValueError(
                f"BandpassSet arrays must be 2D with matching shapes, got "
                f"nu_obs_hz={self.nu_obs_hz.shape}, weights={self.weights.shape}."
            )
        if not isinstance(self.nu_eff_ghz, tuple) or len(self.nu_eff_ghz) != self.nu_obs_hz.shape[0]:
            raise ValueError(
                f"nu_eff_ghz must be a tuple of length Nnu={self.nu_obs_hz.shape[0]}."
            )
        if not self.nu_eff_ghz or any(
            isinstance(f, bool) or (not math.isfinite(float(f))) or float(f) <= 0.0
            for f in self.nu_eff_ghz
        ):
            raise ValueError("nu_eff_ghz entries must be finite positive floats [GHz].")
        object.__setattr__(self, "nu_eff_ghz", tuple(float(f) for f in self.nu_eff_ghz))

    def tree_flatten(self) -> tuple[tuple[Array, Array], tuple[float, ...]]:
        return (self.nu_obs_hz, self.weights), self.nu_eff_ghz

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[float, ...], children: tuple[Array, Array]
    ) -> "BandpassSet":
        # Bypass __post_init__ so JAX sentinel/stacked pytree transforms succeed.
        obj = object.__new__(cls)
        object.__setattr__(obj, "nu_obs_hz", children[0])
        object.__setattr__(obj, "weights", children[1])
        object.__setattr__(obj, "nu_eff_ghz", aux_data)
        return obj

    @property
    def n_bands(self) -> int:
        return int(self.nu_obs_hz.shape[0])

    @property
    def n_quad(self) -> int:
        return int(self.nu_obs_hz.shape[1])

    def integrate(self, sed_vals: Array) -> Array:
        """Contract ``sed_vals`` of shape ``(Nnu, Nq, ...)`` against bandpass weights.

        Args:
            sed_vals: Array with leading axes ``(Nnu, Nq)`` matching this bandpass set.

        Returns:
            ``float64`` array of shape ``(Nnu, ...)`` with quadrature axis contracted.

        Raises:
            ValueError: If ``sed_vals.shape[:2]`` does not match ``(Nnu, Nq)``.
        """
        s = jnp.asarray(sed_vals, dtype=jnp.float64)
        if s.ndim < 2 or s.shape[:2] != self.weights.shape:
            raise ValueError(
                f"sed_vals must have leading shape {self.weights.shape}, got {s.shape}."
            )
        return jnp.einsum("bq,bq...->b...", self.weights, s)

    @classmethod
    def from_delta(cls, nu_obs_ghz: Sequence[float]) -> "BandpassSet":
        """Construct monochromatic delta-function bandpasses at ``nu_obs_ghz`` [``GHz``].

        Args:
            nu_obs_ghz: Non-empty sequence of finite positive frequencies [``GHz``].

        Returns:
            :class:`BandpassSet` with ``n_quad = 1`` and unit weights.

        Raises:
            ValueError: If ``nu_obs_ghz`` is empty or contains bool/non-positive/non-finite entries.
        """
        if not nu_obs_ghz or any(
            isinstance(f, bool) or (not math.isfinite(float(f))) or float(f) <= 0.0
            for f in nu_obs_ghz
        ):
            raise ValueError("nu_obs_ghz must be a non-empty sequence of finite > 0 GHz values.")
        freqs = tuple(float(f) for f in nu_obs_ghz)
        nu_hz = jnp.asarray(freqs, dtype=jnp.float64)[:, None] * 1e9
        weights = jnp.ones((len(freqs), 1), dtype=jnp.float64)
        return cls(nu_obs_hz=nu_hz, weights=weights, nu_eff_ghz=freqs)

    @classmethod
    def from_dict(
        cls,
        filters: Mapping[float, tuple[ArrayLike, ArrayLike]],
        *,
        nu_obs: Sequence[float] | None = None,
        n_quad: int | None = None,
    ) -> "BandpassSet":
        """Build a :class:`BandpassSet` from ``{freq_ghz: (nu_obs_hz, response)}``.

        Computes exact normalized composite Simpson weights on each channel's
        native observed-frame grid (``n_quad=None``), or compresses onto
        ``n_quad`` nodes via moment-preserving linear-adjoint projection. Note
        that highly non-uniform native grids (e.g., Planck HFI CO-line knots)
        can yield localized negative Simpson weights while preserving exact
        parity with ``scipy.integrate.simpson``.

        Args:
            filters: Mapping ``{freq_ghz: (nu_obs_hz, response)}``.
            nu_obs: Optional ordered subset of frequencies [``GHz``] to include.
            n_quad: Optional compressed node count ``>= 8`` (default ``None``, exact native).

        Returns:
            :class:`BandpassSet` padded to rectangular ``(Nnu, Nq)`` shape.

        Raises:
            KeyError: If any requested channel in ``nu_obs`` is absent from ``filters``.
            ValueError: If keys, arrays, ``n_quad``, or filter integral norms are invalid.
        """
        if not filters:
            raise ValueError("filters mapping must not be empty.")
        if n_quad is not None and (isinstance(n_quad, bool) or not isinstance(n_quad, int) or n_quad < 8):
            raise ValueError(f"n_quad must be None or an int >= 8, got {n_quad!r}.")

        raw_keys = sorted(filters) if nu_obs is None else list(nu_obs)
        if not raw_keys:
            raise ValueError("nu_obs must not be empty.")
        for k in raw_keys:
            if isinstance(k, bool) or not math.isfinite(float(k)) or float(k) <= 0.0:
                raise ValueError(f"Channel frequency must be a finite positive float [GHz], got {k!r}.")
        keys = [float(k) for k in raw_keys]

        key_lookup: dict[float, Any] = {}
        for k in filters:
            if isinstance(k, bool) or not math.isfinite(float(k)) or float(k) <= 0.0:
                raise ValueError(f"Filter key must be a finite positive float [GHz], got {k!r}.")
            key_lookup[float(k)] = k

        parsed: list[tuple[np.ndarray, np.ndarray]] = []
        for f in keys:
            if f not in key_lookup:
                raise KeyError(f"Requested channel {f} GHz not in filters {sorted(key_lookup)}.")
            nu_raw, resp_raw = filters[key_lookup[f]]
            nu = np.asarray(nu_raw, dtype=np.float64)
            resp = np.asarray(resp_raw, dtype=np.float64)
            if nu.ndim != 1 or resp.shape != nu.shape or len(nu) < 2:
                raise ValueError(f"Filter {f} GHz must be 1D arrays of matching length >= 2.")
            if not (np.all(np.isfinite(nu)) and np.all(np.isfinite(resp))):
                raise ValueError(f"Filter {f} GHz contains non-finite values.")
            if nu[0] < 0.0 or not np.all(np.diff(nu) > 0.0):
                raise ValueError(f"Filter {f} GHz frequencies must be >= 0 and strictly increasing.")
            w_simp = np.asarray(simpson_weights(jnp.asarray(nu, dtype=jnp.float64)))
            norm = float(np.dot(w_simp, resp))
            if not math.isfinite(norm) or norm <= 0.0:
                raise ValueError(f"Filter {f} GHz has non-positive integral norm={norm}.")
            w_norm = (w_simp * resp) / norm
            if n_quad is not None and len(nu) > n_quad:
                nu, w_norm = _project_bandpass_weights(nu, w_norm, resp, n_quad)
            parsed.append((nu, w_norm))

        nq_max = max(len(nu) for nu, _ in parsed)
        nu_mat = np.zeros((len(keys), nq_max), dtype=np.float64)
        w_mat = np.zeros((len(keys), nq_max), dtype=np.float64)
        for i, (nu, w_norm) in enumerate(parsed):
            # Pad shorter channels with in-band upper edge nu[-1] and zero weight.
            nu_mat[i, : len(nu)] = nu
            if len(nu) < nq_max:
                nu_mat[i, len(nu) :] = nu[-1] if nu[-1] > 0.0 else 1.0
            w_mat[i, : len(w_norm)] = w_norm

        return cls(
            nu_obs_hz=jnp.asarray(nu_mat, dtype=jnp.float64),
            weights=jnp.asarray(w_mat, dtype=jnp.float64),
            nu_eff_ghz=tuple(keys),
        )


def load_planck_bandpasses(
    filter_dir: str | Path,
    *,
    nu_obs: Sequence[float] | None = None,
    n_quad: int | None = None,
) -> BandpassSet:
    """Load Planck HFI bandpass response files from explicit directory ``filter_dir``.

    Reads ``HFI__avg_<freq>_*`` files (e.g., ``.dat`` / ``.txt``, columns: index,
    freq [GHz], response) into a :class:`BandpassSet`. Requires an explicit path
    (zero hardcoded paths).

    Args:
        filter_dir: Explicit directory containing Planck HFI bandpass files.
        nu_obs: Optional ordered sequence of channel frequencies [``GHz``] to load.
        n_quad: Optional compressed node count ``>= 8`` (default ``None``, exact native).

    Returns:
        :class:`BandpassSet` for the selected Planck HFI channels.

    Raises:
        FileNotFoundError: If ``filter_dir`` does not exist or contains no ``HFI__avg_*`` files.
        KeyError: If any requested channel in ``nu_obs`` is unavailable in ``filter_dir``.
        ValueError: If ``nu_obs`` is empty or duplicate channel files exist.
    """
    fdir = Path(filter_dir)
    if not fdir.is_dir():
        raise FileNotFoundError(f"Planck filter directory does not exist: {fdir}")
    if nu_obs is not None and len(nu_obs) == 0:
        raise ValueError("nu_obs must not be empty.")
    wanted = None if nu_obs is None else {float(f) for f in nu_obs}
    any_hfi_file = False
    raw: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for p in sorted(fdir.iterdir()):
        if not p.is_file():
            continue
        m = _HFI_FILENAME_RE.search(p.name)
        if not m:
            continue
        any_hfi_file = True
        freq_ghz = float(m.group(1))
        if freq_ghz in raw:
            raise ValueError(f"Duplicate Planck HFI filter file for {freq_ghz} GHz in {fdir}.")
        if wanted is not None and freq_ghz not in wanted:
            continue
        arr = np.loadtxt(p, comments="#")
        raw[freq_ghz] = (arr[:, 1] * 1e9, arr[:, 2])
    if not any_hfi_file:
        raise FileNotFoundError(f"No HFI__avg_* filter files found in {fdir}.")
    if not raw:
        raise KeyError(f"None of requested channels {list(nu_obs or ())} GHz found in {fdir}.")
    return BandpassSet.from_dict(raw, nu_obs=nu_obs, n_quad=n_quad)


def _y23_tdust_and_x0(
    z: Array,
    beta_dust: Array,
    T0: Array,
    alpha_dust: Array,
    gamma_dust: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Validate and compute ``(Td, x0, nu0_hz, safe_beta, safe_gamma, is_invalid)``."""
    z_raw = jax.lax.stop_gradient(z)
    b_raw = jax.lax.stop_gradient(beta_dust)
    t0_raw = jax.lax.stop_gradient(T0)
    a_raw = jax.lax.stop_gradient(alpha_dust)
    g_raw = jax.lax.stop_gradient(gamma_dust)

    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    bad_t0 = (~jnp.isfinite(t0_raw)) | (t0_raw <= 0.0)
    bad_a = ~jnp.isfinite(a_raw)
    bad_b = (~jnp.isfinite(b_raw)) | (b_raw <= -2.0)
    bad_g = ~jnp.isfinite(g_raw)

    safe_b = jnp.where(bad_b, 2.0, beta_dust)
    safe_g = jnp.where(bad_g, 1.7, gamma_dust)
    # Form eps = K - 1 = (gamma + beta) + 2 directly to preserve precision as K -> 1^+
    eps_K = (safe_g + safe_b) + 2.0
    K = 1.0 + eps_K
    eps_raw = jax.lax.stop_gradient(eps_K)
    bad_K = bad_b | bad_g | (~jnp.isfinite(eps_raw)) | (eps_raw <= 0.0)

    _check_concrete(bad_z, "z must be finite and > -1.")
    _check_concrete(bad_t0, "T0 must be finite and strictly positive (> 0 K).")
    _check_concrete(bad_a, "alpha_dust must be finite.")
    _check_concrete(bad_K, "Y23 SED requires finite beta_dust > -2 and gamma_dust + beta_dust + 3 > 1.")

    bad_all = bad_z | bad_t0 | bad_K | bad_a
    safe_z = jnp.where(bad_z, 0.0, z)
    safe_t0 = jnp.where(bad_t0, 20.0, T0)
    safe_a = jnp.where(bad_a, 0.0, alpha_dust)
    safe_eps = jnp.where(bad_K, 5.7, eps_K)
    safe_K = jnp.where(bad_K, 6.7, K)

    # Guard Td overflow/underflow BEFORE jnp.power to prevent 0 * inf VJP leaks.
    log_td_raw = jnp.log(jax.lax.stop_gradient(safe_t0)) + jax.lax.stop_gradient(
        safe_a
    ) * jnp.log1p(jax.lax.stop_gradient(safe_z))
    td_over = log_td_raw >= 709.0
    td_under = log_td_raw <= -709.0
    td_degen = td_over | td_under
    Td_mid = jnp.where(td_degen, 20.0, safe_t0) * jnp.power(
        1.0 + jnp.where(td_degen, 0.0, safe_z),
        jnp.where(td_degen, 0.0, safe_a),
    )
    Td = jnp.where(td_over, jnp.inf, jnp.where(td_under, 0.0, Td_mid))

    # Branch 1: K in (1, 1.05) -> exact 11-term inverse Taylor series in eps = K - 1
    # (eliminates W_0(-K*exp(-K)) branch-point cancellation & inf derivs as K -> 1^+).
    eps_safe_raw = jax.lax.stop_gradient(safe_eps)
    small_K = eps_safe_raw < 0.05
    e_s = jnp.where(small_K, safe_eps, 0.01)
    poly = jnp.asarray(_X0_SMALL_K_COEFFS[-1], dtype=jnp.float64)
    for c_k in reversed(_X0_SMALL_K_COEFFS[:-1]):
        poly = poly * e_s + c_k
    x0_small = e_s * poly

    # Branch 2: K >= 1.05 -> Lambert W_0, guarding K >= 700 where -K*exp(-K) == 0.
    huge_K = jax.lax.stop_gradient(safe_K) >= 700.0
    k_mid = jnp.where(small_K | huge_K, 6.7, safe_K)
    w_arg = jnp.where(small_K | huge_K, 0.0, -k_mid * jnp.exp(-k_mid))
    x0_std = safe_K + lambertw0(w_arg)

    x0 = jnp.where(small_K, x0_small, x0_std)

    # Guard nu0 = (k_B/h) * Td * x0 overflow/underflow BEFORE multiplying by x0
    # so masked 0 * (+inf) cotangents never leak NaN into beta_dust / gamma_dust.
    x0_raw = jax.lax.stop_gradient(x0)
    log_x0_raw = jnp.log(jnp.where(x0_raw > 0.0, x0_raw, 1.0))
    log_nu0_raw = log_td_raw + math.log(_KB_OVER_H) + log_x0_raw
    nu0_over = td_over | (log_nu0_raw >= 709.0)
    nu0_under = td_under | (log_nu0_raw <= -709.0)
    nu0_degen = nu0_over | nu0_under
    nu0_mid = (_KB_OVER_H * jnp.where(nu0_degen, 20.0, Td_mid)) * jnp.where(
        nu0_degen, 5.0, x0
    )
    nu0 = jnp.where(nu0_over, jnp.inf, jnp.where(nu0_under, 0.0, nu0_mid))
    return Td, x0, nu0, safe_b, safe_g, bad_all


def nu0_y23(
    z: ArrayLike,
    beta_dust: ArrayLike,
    T0: ArrayLike,
    alpha_dust: ArrayLike,
    gamma_dust: ArrayLike,
) -> Array:
    """Compute Y23 modified-blackbody pivot frequency ``nu_0(z)`` [``Hz``].

    Solves ``d ln[nu^beta B_nu(T_d)] / d ln nu = -gamma_dust`` via
    ``lambertw0`` (with exact inverse Taylor series for ``K = gamma + beta + 3 < 1.05``):
    ``nu_0(z) = (k_B / h) T_0 (1 + z)^alpha_dust [K + W_0(-K exp(-K))]``.

    Args:
        z: Redshift ``> -1`` [dimensionless].
        beta_dust: Dust emissivity index ``> -2`` [dimensionless].
        T0: Dust temperature at ``z = 0``, ``> 0`` [``K``].
        alpha_dust: Dust temperature redshift slope [dimensionless].
        gamma_dust: Mid-IR power-law slope satisfying ``gamma + beta + 3 > 1`` [dimensionless].

    Returns:
        ``float64`` broadcast array ``nu_0(z)`` in ``Hz``.

    Raises:
        ValueError: If concrete inputs violate domain bounds or are non-finite.
    """
    _, _, nu0, _, _, bad = _y23_tdust_and_x0(
        jnp.asarray(z, dtype=jnp.float64),
        jnp.asarray(beta_dust, dtype=jnp.float64),
        jnp.asarray(T0, dtype=jnp.float64),
        jnp.asarray(alpha_dust, dtype=jnp.float64),
        jnp.asarray(gamma_dust, dtype=jnp.float64),
    )
    return jnp.where(bad, jnp.nan, nu0)


def theta_y23(
    nu_rest_hz: ArrayLike,
    z: ArrayLike,
    beta_dust: ArrayLike,
    T0: ArrayLike,
    alpha_dust: ArrayLike,
    gamma_dust: ArrayLike,
) -> Array:
    """Normalized Y23 rest-frame dust SED ``Theta(nu_rest, z)`` (``Theta(nu_0) = 1``).

    .. math::

        \\Theta(\\nu', z) = \\begin{cases}
            (\\nu'/\\nu_0)^{\\beta+3} \\dfrac{e^{x_0} - 1}{e^{x} - 1} & \\nu' < \\nu_0(z) \\\\
            (\\nu'/\\nu_0)^{-\\gamma} & \\nu' \\ge \\nu_0(z)
        \\end{cases}, \\qquad x = x_0\\,\\frac{\\nu'}{\\nu_0(z)}

    Evaluates the greybody branch in the overflow- and premature-underflow-free
    factorization ``exp((beta+2)*ln(r) + x0*(1-r)) * [x/(1-e^-x)] / [x0/(1-e^-x0)]``.
    ``C^1``-continuous across ``nu' = nu_0(z)`` with exact ``0.0`` limit at
    ``nu' = 0`` (and exact ``0.0`` derivative at ``nu' = 0`` for physical
    ``beta_dust > -1``) and double-``jnp.where`` VJP isolation across all branches.

    Args:
        nu_rest_hz: Rest-frame frequency ``>= 0`` [``Hz``].
        z: Redshift ``> -1`` [dimensionless].
        beta_dust: Dust emissivity index ``> -2`` [dimensionless].
        T0: Dust temperature at ``z = 0``, ``> 0`` [``K``].
        alpha_dust: Dust temperature redshift slope [dimensionless].
        gamma_dust: Mid-IR power-law slope satisfying ``gamma + beta + 3 > 1`` [dimensionless].

    Returns:
        ``float64`` broadcast array ``Theta(nu_rest, z)`` [dimensionless].

    Raises:
        ValueError: If concrete inputs violate domain bounds or are non-finite.
    """
    nu = jnp.asarray(nu_rest_hz, dtype=jnp.float64)
    z_a = jnp.asarray(z, dtype=jnp.float64)
    beta = jnp.asarray(beta_dust, dtype=jnp.float64)
    t0 = jnp.asarray(T0, dtype=jnp.float64)
    alpha = jnp.asarray(alpha_dust, dtype=jnp.float64)
    gamma = jnp.asarray(gamma_dust, dtype=jnp.float64)

    _, x0, nu0, safe_b_all, safe_g_all, bad_p = _y23_tdust_and_x0(
        z_a, beta, t0, alpha, gamma
    )
    nu_raw = jax.lax.stop_gradient(nu)
    bad_nu = (~jnp.isfinite(nu_raw)) | (nu_raw < 0.0)
    _check_concrete(bad_nu, "nu_rest_hz must be finite and >= 0.")

    nu0_raw = jax.lax.stop_gradient(nu0)
    degen_nu0 = (~bad_p) & ((~jnp.isfinite(nu0_raw)) | (nu0_raw <= 0.0))

    is_invalid = bad_p | bad_nu
    is_zero = (~is_invalid) & ((nu_raw == 0.0) | degen_nu0)
    pos = (~is_invalid) & (~is_zero)

    safe_nu = jnp.where(pos, nu, 1.0)
    safe_nu0 = jnp.where(bad_p | degen_nu0, 1.0, nu0)
    ratio = safe_nu / safe_nu0
    r_raw = jax.lax.stop_gradient(ratio)

    is_gb = pos & (r_raw < 1.0)
    is_pl = pos & (~is_gb)

    # Check underflow on stop_gradient values BEFORE jnp.log(safe_r_gb) so
    # tiny r (e.g. r <= 1e-300 where 1/r overflows) never leaks 0 * inf = NaN.
    b_raw = jax.lax.stop_gradient(safe_b_all)
    x0_raw = jax.lax.stop_gradient(x0)
    r_raw_pos = jnp.where(is_gb & (r_raw > 0.0), r_raw, 0.5)
    gb_log_est = (b_raw + 2.0) * jnp.log(r_raw_pos) + x0_raw * (1.0 - r_raw_pos)
    gb_under = is_gb & ((r_raw <= 1e-300) | (gb_log_est < -_EXP_UNDERFLOW_LN))

    gb_active = is_gb & (~gb_under)
    safe_r_gb = jnp.where(gb_active, ratio, 0.5)
    safe_x0 = jnp.where(gb_active, x0, 5.0)
    safe_b = jnp.where(gb_active, safe_b_all, 2.0)
    exp_arg = (safe_b + 2.0) * jnp.log(safe_r_gb) + safe_x0 * (1.0 - safe_r_gb)
    val_gb = jnp.where(
        gb_under,
        0.0,
        jnp.exp(exp_arg) * (_x_over_1m_emx(safe_x0 * safe_r_gb) / _x_over_1m_emx(safe_x0)),
    )

    # Power-law branch (r >= 1): check underflow BEFORE exp / log on extreme r.
    g_raw = jax.lax.stop_gradient(safe_g_all)
    r_pl_raw = jnp.where(is_pl & jnp.isfinite(r_raw) & (r_raw >= 1.0), r_raw, 1.0)
    pl_under = is_pl & ((~jnp.isfinite(r_raw)) | (g_raw * jnp.log(r_pl_raw) >= _EXP_UNDERFLOW_LN))
    pl_active = is_pl & (~pl_under)
    safe_r_pl = jnp.where(pl_active, ratio, 1.0)
    safe_g = jnp.where(pl_active, safe_g_all, 1.7)
    val_pl = jnp.where(pl_under, 0.0, jnp.exp(-safe_g * jnp.log(safe_r_pl)))

    out = jnp.where(is_zero, 0.0, jnp.where(is_gb, val_gb, val_pl))
    return jnp.where(is_invalid, jnp.nan, out)


def doppler_alpha_y23(
    nu_rest_hz: ArrayLike,
    z: ArrayLike,
    beta_dust: ArrayLike,
    T0: ArrayLike,
    alpha_dust: ArrayLike,
    gamma_dust: ArrayLike,
) -> Array:
    """Analytic CIB Doppler spectral index ``alpha(nu', z) = d ln Theta / d ln nu'``.

    Follows Maniyar, Ferraro & Schaan (2022, ``arXiv:2204.05299`` Eqs. 5–6),
    where the Doppler-boosted CIB fractional intensity shift scales as
    ``(3 - alpha) beta``. Continuous across ``nu' = nu_0(z)`` with exact
    Rayleigh-Jeans limit ``alpha(0, z) = beta_dust + 2`` and Wien power-law
    limit ``-gamma_dust``.

    Args:
        nu_rest_hz: Rest-frame frequency ``>= 0`` [``Hz``].
        z: Redshift ``> -1`` [dimensionless].
        beta_dust: Dust emissivity index ``> -2`` [dimensionless].
        T0: Dust temperature at ``z = 0``, ``> 0`` [``K``].
        alpha_dust: Dust temperature redshift slope [dimensionless].
        gamma_dust: Mid-IR power-law slope satisfying ``gamma + beta + 3 > 1`` [dimensionless].

    Returns:
        ``float64`` broadcast array ``alpha(nu', z)`` [dimensionless].

    Raises:
        ValueError: If concrete inputs violate domain bounds or are non-finite.
    """
    nu = jnp.asarray(nu_rest_hz, dtype=jnp.float64)
    z_a = jnp.asarray(z, dtype=jnp.float64)
    beta = jnp.asarray(beta_dust, dtype=jnp.float64)
    t0 = jnp.asarray(T0, dtype=jnp.float64)
    alpha = jnp.asarray(alpha_dust, dtype=jnp.float64)
    gamma = jnp.asarray(gamma_dust, dtype=jnp.float64)

    Td, _, nu0, safe_b_all, safe_g_all, bad_p = _y23_tdust_and_x0(
        z_a, beta, t0, alpha, gamma
    )
    nu_raw = jax.lax.stop_gradient(nu)
    bad_nu = (~jnp.isfinite(nu_raw)) | (nu_raw < 0.0)
    _check_concrete(bad_nu, "nu_rest_hz must be finite and >= 0.")

    is_invalid = bad_p | bad_nu
    Td_raw = jax.lax.stop_gradient(Td)
    nu0_raw = jax.lax.stop_gradient(nu0)
    nu0_is_inf = (~is_invalid) & jnp.isposinf(nu0_raw)
    nu0_is_zero = (~is_invalid) & (nu0_raw <= 0.0)
    normal_nu0 = (~is_invalid) & (~nu0_is_inf) & (~nu0_is_zero)

    is_gb = normal_nu0 & (nu_raw < nu0_raw)
    # Compute x = (h/k_B) * nu / Td directly (avoids x0 cancellation so
    # d(alpha)/d(gamma_dust) is exact 0.0 on the greybody branch).
    safe_nu_gb = jnp.where(is_gb, nu, 0.0)
    safe_Td = jnp.where(is_gb & jnp.isfinite(Td_raw) & (Td_raw > 0.0), Td, 20.0)
    x_gb = (_H_OVER_KB * safe_nu_gb) / safe_Td
    alpha_gb = safe_b_all + 3.0 - _x_over_1m_emx(x_gb)
    alpha_rj = jnp.broadcast_to(safe_b_all + 2.0, alpha_gb.shape)
    alpha_pl = -jnp.broadcast_to(safe_g_all, alpha_gb.shape)

    out = jnp.where(
        nu0_is_inf,
        alpha_rj,
        jnp.where(nu0_is_zero, alpha_pl, jnp.where(is_gb, alpha_gb, alpha_pl)),
    )
    return jnp.where(is_invalid, jnp.nan, out)


Y23_SED_SPEC = ModelSpec(
    name="Y23",
    description=(
        "Yan+2023 (arXiv:2310.10848, Eqs. 2.27 & 2.43, Table 4) modified-blackbody "
        "+ power-law CIB SED with log10L0 amplitude (default -6.8 ~ 1.58e-7 per "
        "THEORY_VALIDATION.md §5) and gamma_dust=1.7 fixed (exact L0-gamma "
        "degeneracy over Planck bands)."
    ),
    params=(
        ParamSpec("log10L0", -6.8, (-12.0, 0.0), "dex(Jy Mpc^2 Lsun^-1)", "Log10 SED amplitude L0."),
        ParamSpec("beta_dust", 1.98, (0.5, 4.0), "", "Dust emissivity spectral index."),
        ParamSpec("T0", 21.13, (5.0, 60.0), "K", "Dust temperature at z=0."),
        ParamSpec("alpha_dust", 0.21, (-0.5, 1.5), "", "Dust temperature redshift exponent."),
        ParamSpec("gamma_dust", 1.7, (0.5, 5.0), "", "Mid-IR power-law slope (degenerate with L0).", fixed=True),
    ),
)

M21_SED_SPEC = ModelSpec(
    name="M21",
    description="Maniyar+2021 non-parametric tabulated Planck HFI effective SED [Jy Lsun^-1].",
    params=(),
)


def _resolve_y23_params(
    params: Mapping[str, Any] | None, *, require_log10L0: bool = True
) -> Mapping[str, Any]:
    if params is None:
        return Y23_SED_SPEC.defaults()
    if not isinstance(params, Mapping):
        raise TypeError(f"Y23 SED params must be a Mapping, got {type(params).__name__}.")
    keys, allowed = set(params.keys()), set(Y23_SED_SPEC.required_params)
    extra = sorted(keys - allowed)
    if extra:
        raise KeyError(f"Unknown parameter(s) for Y23 SED: {extra}.")
    req_free = set(Y23_SED_SPEC.free_params)
    if not require_log10L0:
        req_free.discard("log10L0")
    missing = sorted(req_free - keys)
    if missing:
        raise KeyError(f"Missing required parameter(s) for Y23 SED: {missing}.")
    defaults = Y23_SED_SPEC.defaults()
    return {k: params[k] if k in params else defaults[k] for k in Y23_SED_SPEC.required_params}


def sed_y23(
    grid: CosmologyGrid,
    bandpasses: BandpassSet,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Evaluate bandpass-averaged Y23 effective SED ``S_eff(nu_b, z)`` [``Jy Lsun^-1``].

    Divides by physical ``h``-free ``grid.chi_mpc**2 * (1 + grid.z)`` (Eq. 2.43
    & Step-0 contract) so ``S_eff`` is strictly ``h``-invariant, and integrates
    directly over observed-frame bandpass nodes (fixing legacy 100 GHz clipping).
    All arguments are JAX pytrees/arrays (no ``static_argnames`` needed under
    ``jax.jit``).

    Args:
        grid: :class:`CosmologyGrid` supplying ``z`` and ``chi_mpc``.
        bandpasses: :class:`BandpassSet` of observed-frame bandpasses.
        params: Optional named Y23 parameter dict (uses ``Y23_SED_SPEC.defaults()``
            if ``None``; fixed ``gamma_dust`` defaults to ``1.7``).

    Returns:
        ``float64`` array of shape ``(Nnu, Nz)`` in ``Jy Lsun^-1``.

    Raises:
        TypeError: If ``bandpasses`` is not a :class:`BandpassSet` or ``params`` is not a Mapping.
        KeyError: If ``params`` has unknown or missing required keys.
        ValueError: If concrete parameters violate domain bounds or are non-finite.
    """
    if not isinstance(bandpasses, BandpassSet):
        raise TypeError(f"bandpasses must be a BandpassSet, got {type(bandpasses).__name__}.")
    p = _resolve_y23_params(params, require_log10L0=True)
    log10L0 = jnp.asarray(p["log10L0"], dtype=jnp.float64)
    l0_raw = jax.lax.stop_gradient(log10L0)
    bad_l0 = ~jnp.isfinite(l0_raw)
    _check_concrete(bad_l0, "log10L0 must be finite.")

    z = grid.z[None, None, :]  # (1, 1, Nz)
    nu_rest = bandpasses.nu_obs_hz[:, :, None] * (1.0 + z)  # (Nnu, Nq, Nz)
    theta = theta_y23(
        nu_rest, z, p["beta_dust"], p["T0"], p["alpha_dust"], p["gamma_dust"]
    )
    theta_filt = bandpasses.integrate(theta)  # (Nnu, Nz)
    geom_phys = (grid.chi_mpc * grid.chi_mpc) * (1.0 + grid.z)  # (Nz,) [Mpc^2]
    safe_l0 = jnp.power(10.0, jnp.where(bad_l0, 0.0, log10L0))
    safe_tf = jnp.where(bad_l0, 0.0, theta_filt)
    return jnp.where(bad_l0, jnp.nan, (safe_l0 * safe_tf) / geom_phys[None, :])


def bandpass_doppler_alpha_y23(
    grid: CosmologyGrid,
    bandpasses: BandpassSet,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Flux-weighted bandpass-averaged Y23 Doppler index ``alpha(nu_b, z)`` [dimensionless].

    Equals ``d ln Theta_filt((1 + eps) nu_obs, z) / d eps |_{eps=0}``, shape ``(Nnu, Nz)``.
    ``log10L0`` cancels identically and may be omitted from ``params``. All
    arguments are JAX pytrees/arrays (no ``static_argnames`` needed under ``jax.jit``).

    Args:
        grid: :class:`CosmologyGrid` supplying ``z``.
        bandpasses: :class:`BandpassSet` of observed-frame bandpasses.
        params: Optional named Y23 parameter dict (``log10L0`` and ``gamma_dust`` optional).

    Returns:
        ``float64`` array ``alpha(nu_b, z)`` of shape ``(Nnu, Nz)`` [dimensionless].

    Raises:
        TypeError: If ``bandpasses`` is not a :class:`BandpassSet` or ``params`` is not a Mapping.
        KeyError: If ``params`` has unknown or missing required shape keys.
        ValueError: If concrete parameters violate domain bounds or are non-finite.
    """
    if not isinstance(bandpasses, BandpassSet):
        raise TypeError(f"bandpasses must be a BandpassSet, got {type(bandpasses).__name__}.")
    p = _resolve_y23_params(params, require_log10L0=False)
    z = grid.z[None, None, :]
    nu_rest = bandpasses.nu_obs_hz[:, :, None] * (1.0 + z)
    th = theta_y23(nu_rest, z, p["beta_dust"], p["T0"], p["alpha_dust"], p["gamma_dust"])
    al = doppler_alpha_y23(nu_rest, z, p["beta_dust"], p["T0"], p["alpha_dust"], p["gamma_dust"])
    # Rescale by stop_gradient max|th| per (band, z) to avoid tiny-scale cancellation
    th_max = jax.lax.stop_gradient(jnp.max(jnp.abs(th), axis=1, keepdims=True))
    scale = jnp.where(jnp.isfinite(th_max) & (th_max > 0.0), th_max, 1.0)
    th_scaled = th / scale
    num = bandpasses.integrate(th_scaled * al)
    den = bandpasses.integrate(th_scaled)
    den_raw = jax.lax.stop_gradient(den)
    bad = (~jnp.isfinite(den_raw)) | (den_raw == 0.0)
    return jnp.where(bad, jnp.nan, jnp.where(bad, 0.0, num) / jnp.where(bad, 1.0, den))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TabulatedSED:
    """Pure-JAX cubic-spline pytree for tabulated effective SEDs (e.g., M21 Planck).

    Stores precomputed not-a-knot cubic spline polynomial coefficients so
    evaluation is 100% pure JAX (``jit``/``grad``/``vmap`` compatible) and
    matches ``scipy.interpolate.CubicSpline(..., extrapolate=False)`` to machine
    precision. Note that linear-space splines of steep ``1/chi^2`` SEDs can
    drift by a few percent at very low redshift (``z < 0.1``) relative to
    log-log interpolation while remaining ``< 6e-4`` for ``z >= 0.1``.

    Attributes:
        z_knots: Strictly increasing redshift knots, shape ``(Nz_knots,)``.
        coeffs: Descending-power cubic polynomial coefficients of shape
            ``(4, Nnu, Nz_knots - 1)`` [``Jy Lsun^-1``], evaluating
            ``coeffs[0]*dz^3 + coeffs[1]*dz^2 + coeffs[2]*dz + coeffs[3]``.
        nu_eff_ghz: Static tuple of channel frequencies [``GHz``].
        extrapolate: If ``False`` (default), out-of-bounds ``z`` returns ``NaN``.
    """

    z_knots: Array
    coeffs: Array
    nu_eff_ghz: tuple[float, ...]
    extrapolate: bool = False

    def __post_init__(self) -> None:
        if self.z_knots.ndim != 1 or self.z_knots.shape[0] < 2:
            raise ValueError("TabulatedSED.z_knots must be 1D with length >= 2.")
        if not isinstance(self.nu_eff_ghz, tuple) or not self.nu_eff_ghz:
            raise ValueError("TabulatedSED.nu_eff_ghz must be a non-empty tuple of GHz values.")
        if any(
            isinstance(f, bool) or (not math.isfinite(float(f))) or float(f) <= 0.0
            for f in self.nu_eff_ghz
        ):
            raise ValueError("TabulatedSED.nu_eff_ghz entries must be finite positive floats.")
        object.__setattr__(self, "nu_eff_ghz", tuple(float(f) for f in self.nu_eff_ghz))
        expected = (4, len(self.nu_eff_ghz), self.z_knots.shape[0] - 1)
        if self.coeffs.shape != expected:
            raise ValueError(f"TabulatedSED.coeffs expected shape {expected}, got {self.coeffs.shape}.")
        if not isinstance(self.extrapolate, bool):
            raise TypeError(f"extrapolate must be a bool, got {self.extrapolate!r}.")

    def tree_flatten(self) -> tuple[tuple[Array, Array], tuple[tuple[float, ...], bool]]:
        return (self.z_knots, self.coeffs), (self.nu_eff_ghz, self.extrapolate)

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[tuple[float, ...], bool], children: tuple[Array, Array]
    ) -> "TabulatedSED":
        # Bypass __post_init__ so JAX sentinel/stacked pytree transforms succeed.
        obj = object.__new__(cls)
        object.__setattr__(obj, "z_knots", children[0])
        object.__setattr__(obj, "coeffs", children[1])
        object.__setattr__(obj, "nu_eff_ghz", aux_data[0])
        object.__setattr__(obj, "extrapolate", aux_data[1])
        return obj

    @property
    def n_bands(self) -> int:
        return len(self.nu_eff_ghz)

    @classmethod
    def from_table(
        cls,
        z_knots: ArrayLike,
        snu_table: ArrayLike,
        nu_eff_ghz: Sequence[float],
        *,
        extrapolate: bool = False,
    ) -> "TabulatedSED":
        """Build a :class:`TabulatedSED` cubic spline from ``(z_knots, snu_table)``.

        Args:
            z_knots: 1D strictly increasing redshift knots, length ``>= 2``.
            snu_table: Finite tabulated SEDs of shape ``(Nnu, Nz_knots)`` [``Jy Lsun^-1``].
            nu_eff_ghz: Non-empty sequence of finite positive channel frequencies [``GHz``].
            extrapolate: If ``False`` (default), out-of-bounds ``z`` evaluates to ``NaN``.

        Returns:
            :class:`TabulatedSED` pytree.

        Raises:
            TypeError: If ``extrapolate`` is not a Python ``bool``.
            ValueError: If knots, table, or frequencies fail validation.
        """
        zk = np.asarray(z_knots, dtype=np.float64)
        st = np.asarray(snu_table, dtype=np.float64)
        if not nu_eff_ghz or any(
            isinstance(f, bool) or (not math.isfinite(float(f))) or float(f) <= 0.0
            for f in nu_eff_ghz
        ):
            raise ValueError("nu_eff_ghz must be a non-empty sequence of finite > 0 GHz values.")
        freqs = tuple(float(f) for f in nu_eff_ghz)
        if zk.ndim != 1 or len(zk) < 2 or not (np.all(np.isfinite(zk)) and np.all(np.diff(zk) > 0.0)):
            raise ValueError("z_knots must be 1D, finite, strictly increasing, length >= 2.")
        if st.shape != (len(freqs), len(zk)) or not np.all(np.isfinite(st)):
            raise ValueError(f"snu_table must be finite with shape ({len(freqs)}, {len(zk)}), got {st.shape}.")
        cs = CubicSpline(zk, st, axis=1, bc_type="not-a-knot")
        # scipy CubicSpline places segment axis at axis 1 -> (4, Nseg, Nnu);
        # transpose to canonical (4, Nnu, Nseg).
        coeffs = np.swapaxes(cs.c, 1, 2)
        return cls(
            z_knots=jnp.asarray(zk, dtype=jnp.float64),
            coeffs=jnp.asarray(coeffs, dtype=jnp.float64),
            nu_eff_ghz=freqs,
            extrapolate=extrapolate,
        )

    def evaluate(self, z: ArrayLike) -> Array:
        """Evaluate tabulated effective SED at arbitrary-shape ``z`` -> ``(Nnu, *z.shape)``.

        Args:
            z: Redshift scalar or array of shape ``(*z_shape)``.

        Returns:
            ``float64`` array of shape ``(Nnu, *z_shape)`` in ``Jy Lsun^-1``
            (``NaN`` for non-finite or out-of-bounds ``z`` when ``extrapolate=False``).
        """
        z_a = jnp.asarray(z, dtype=jnp.float64)
        z_raw = jax.lax.stop_gradient(z_a)
        n_seg = self.z_knots.shape[0] - 1
        if self.extrapolate:
            is_bad = ~jnp.isfinite(z_raw)
        else:
            in_bounds = (z_raw >= self.z_knots[0]) & (z_raw <= self.z_knots[-1])
            is_bad = (~jnp.isfinite(z_raw)) | (~in_bounds)

        z_lookup = jnp.clip(
            jnp.where(jnp.isfinite(z_raw), z_raw, self.z_knots[0]),
            self.z_knots[0],
            self.z_knots[-1],
        )
        idx = jnp.clip(jnp.searchsorted(self.z_knots, z_lookup, side="right") - 1, 0, n_seg - 1)
        safe_z = jnp.where(is_bad, self.z_knots[0], z_a)
        dz = safe_z - self.z_knots[idx]

        c3 = jnp.take(self.coeffs[0], idx, axis=1)  # (Nnu, *z.shape)
        c2 = jnp.take(self.coeffs[1], idx, axis=1)
        c1 = jnp.take(self.coeffs[2], idx, axis=1)
        c0 = jnp.take(self.coeffs[3], idx, axis=1)
        val = ((c3 * dz[None, ...] + c2) * dz[None, ...] + c1) * dz[None, ...] + c0
        return jnp.where(is_bad[None, ...], jnp.nan, val)

    def __call__(self, grid: CosmologyGrid, params: Mapping[str, Any] | None = None) -> Array:
        """Evaluate on ``grid.z`` (accepts empty/``None`` ``params`` for uniform interface)."""
        if params is not None:
            if not isinstance(params, Mapping):
                raise TypeError(f"M21 SED params must be a Mapping or None, got {type(params).__name__}.")
            if len(params) > 0:
                raise KeyError(f"Tabulated M21 SED takes no free parameters, got {sorted(params)}.")
        return self.evaluate(grid.z)


def sed_m21(
    grid: CosmologyGrid,
    tabulated_sed: TabulatedSED,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Evaluate M21 tabulated effective SED ``S_eff(nu_b, z)`` [``Jy Lsun^-1``] on ``grid``.

    All arguments are JAX pytrees/arrays (no ``static_argnames`` needed under ``jax.jit``).

    Args:
        grid: :class:`CosmologyGrid` supplying ``z``.
        tabulated_sed: :class:`TabulatedSED` pytree (e.g., from :func:`load_m21_planck_sed`).
        params: Optional empty mapping or ``None`` (M21 has no free parameters).

    Returns:
        ``float64`` array of shape ``(Nnu, Nz)`` in ``Jy Lsun^-1``.

    Raises:
        TypeError: If ``tabulated_sed`` is not a :class:`TabulatedSED` or ``params`` is not a Mapping.
        KeyError: If ``params`` contains any unexpected keys.
    """
    if not isinstance(tabulated_sed, TabulatedSED):
        raise TypeError(f"tabulated_sed must be a TabulatedSED, got {type(tabulated_sed).__name__}.")
    return tabulated_sed(grid, params)


def load_m21_planck_sed(
    fits_path: str | Path,
    *,
    nu_obs: Sequence[float] | None = None,
    extrapolate: bool = False,
) -> TabulatedSED:
    """Load Maniyar+2021 tabulated Planck HFI SEDs from explicit FITS file ``fits_path``.

    Reads HDU 0 (``S_eff`` in ``Jy Lsun^-1`` for the 6 Planck HFI channels
    ``[100, 143, 217, 353, 545, 857] GHz``, dropping the 7th IRAS 3000 GHz row)
    and HDU 1 (redshift knots). Requires an explicit path (zero hardcoded paths).

    Args:
        fits_path: Explicit path to ``filtered_snu_planck.fits``.
        nu_obs: Optional ordered subset of Planck HFI frequencies [``GHz``].
        extrapolate: If ``False`` (default), out-of-bounds ``z`` evaluates to ``NaN``.

    Returns:
        :class:`TabulatedSED` pytree for the selected channels.

    Raises:
        FileNotFoundError: If ``fits_path`` does not exist.
        ValueError: If FITS HDU shapes are invalid, ``nu_obs`` is empty, or a
            requested frequency is not one of the 6 Planck HFI channels.
    """
    path = Path(fits_path)
    if not path.is_file():
        raise FileNotFoundError(f"M21 Planck SED FITS file not found: {path}")
    with fits.open(path) as hdul:
        raw_snu = np.asarray(hdul[0].data, dtype=np.float64)
        z_knots = np.asarray(hdul[1].data, dtype=np.float64)
    expected_rows = len(_PLANCK_HFI_FREQS_GHZ) + 1  # 6 Planck HFI + 1 IRAS 3000 GHz
    if raw_snu.ndim != 2 or raw_snu.shape[0] != expected_rows:
        raise ValueError(
            f"Expected M21 FITS HDU 0 shape ({expected_rows}, Nz), got {raw_snu.shape}."
        )
    snu_all = raw_snu[:-1, :]

    freq_to_idx = {f: i for i, f in enumerate(_PLANCK_HFI_FREQS_GHZ)}
    selected = _PLANCK_HFI_FREQS_GHZ if nu_obs is None else tuple(float(f) for f in nu_obs)
    if not selected:
        raise ValueError("nu_obs must not be empty.")
    try:
        indices = [freq_to_idx[f] for f in selected]
    except KeyError as exc:
        raise ValueError(
            f"Requested frequency {exc.args[0]} GHz not in Planck HFI channels {_PLANCK_HFI_FREQS_GHZ}."
        ) from exc
    return TabulatedSED.from_table(z_knots, snu_all[indices], selected, extrapolate=extrapolate)


SED_REGISTRY: ModelRegistry[SEDModelFn] = ModelRegistry("sed")
SED_REGISTRY.register("Y23", sed_y23, Y23_SED_SPEC)
SED_REGISTRY.register("M21", sed_m21, M21_SED_SPEC)
