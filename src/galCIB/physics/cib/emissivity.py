"""Pure-JAX CIB differential emissivity combining SFR, SED, and swappable IR central HOD.

Implements the halo-model CIB differential emissivity per logarithmic halo mass
(Maniyar+2021 Eqs. A6–A7; Yan+2023 Eqs. 2.40–2.43; ``theory.md`` L89–95, L107):

.. math::

    \\frac{dj_{\\nu,{\\rm cen}}}{d\\log_{10} M_h}(\\nu, M_h, z)
    = \\frac{\\chi(z)^2 (1 + z)}{K_C}\\,S_{\\rm eff}(\\nu, z)\\,
      \\langle N_{\\rm cen}^{\\rm IR}(M_h, z) \\rangle\\,\\mathrm{SFR}_{\\rm cen}(M_h, z)

.. math::

    \\frac{dj_{\\nu,{\\rm sub}}}{d\\log_{10} M_h}(\\nu, M_h, z)
    = \\frac{\\chi(z)^2 (1 + z)}{K_C}\\,S_{\\rm eff}(\\nu, z)\\,\\mathrm{SFR}_{\\rm sub}(M_h, z)

Canonical Step-0 unit contract:
- ``S_eff(nu, z)`` [``Jy Lsun^-1``] and ``SFR`` [``Msun yr^-1``] are strictly
  ``h``-invariant, while ``grid.chi`` carries the active grid length basis
  (``cMpc`` when ``use_little_h=False``; ``h^-1 cMpc`` when ``use_little_h=True``).
- Consequently, ``dj_cen`` and ``dj_sub`` have units ``Jy sr^-1 cMpc^2`` when
  ``use_little_h=False`` and scale numerically as ``h^2``
  (``Jy sr^-1 (h^-1 cMpc)^2``) when ``use_little_h=True``, cancelling
  ``HMF ~ h^-3`` (units ``h^3 cMpc^-3 dex^-1``) and ``dchi ~ h`` so mean
  intensity ``I_nu`` and angular spectra ``C_{gI}, C_{II}`` are strictly
  ``h``-invariant.
- ``ncen_ir=None`` defaults to ``1.0`` (Maniyar+2021 / ``DopplerCIB``). Any
  central HOD can be swapped in via :data:`NCEN_IR_REGISTRY` name
  (``"Zheng05"``, ``"DESI-ELG"``, ``"GHOD"``, or custom registered model),
  :class:`HODObject`, :class:`HODOccupation`, raw central functions
  (``ncen_zheng05``, ``ncen_mhmq``, ``ncen_ghod``), custom ``(grid, params)``
  callables, or precomputed arrays. ``ncen_ir`` modulates central emissivity
  only (not subhalos).
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
import numbers
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ...cosmology.grid import CosmologyGrid
from ...params.registry import ModelRegistry
from ...params.spec import ModelSpec, ParamSpec
from ..galaxy.models import (
    DESI_ELG_HOD_SPEC,
    GHOD_HOD_SPEC,
    ZHENG05_HOD_SPEC,
    HODObject,
    HODOccupation,
    ncen_ghod,
    ncen_mhmq,
    ncen_zheng05,
)
from .sed import SED_REGISTRY, BandpassSet, SEDModelFn, TabulatedSED
from .sfr import (
    DEFAULT_FSUB,
    DEFAULT_LOG10_M_MIN,
    DEFAULT_NM_SUB,
    SFR_REGISTRY,
    SFRGrid,
    SFRModelFn,
    evaluate_sfr,
)

# Kennicutt (1998) Chabrier-IMF conversion factor K_C = SFR / L_IR [Msun yr^-1 Lsun^-1].
# Provenance: Maniyar+2021 (A&A 645, A40) Eq. 2; Yan+2023 Eq. 2.43; DopplerCIB;
# pre-JAX src/galCIB/cib/cibmodel.py:48.
KENNICUTT_K: float = 1e-10

_LN10: float = math.log(10.0)
_EXTREME_LOG10: float = 250.0  # Threshold for log-space fallback in product contraction
_LOG_UNDERFLOW: float = -745.0  # exp(-745) == 0.0 in IEEE float64
_LOG_OVERFLOW: float = 709.0  # exp(709.78) overflows IEEE float64
_H_DEPENDENT_UNITS: frozenset[str] = frozenset({"dex(Msun)"})

# Central IR HOD callable signature: (grid, params) -> Array broadcastable to (NMh, Nz).
NCenIRModelFn = Callable[[CosmologyGrid, Mapping[str, Any] | None], Array]


def _central_spec_from_hod(
    name: str,
    description: str,
    hod_spec: ModelSpec,
    param_names: tuple[str, ...],
    desc_overrides: Mapping[str, str] | None = None,
) -> ModelSpec:
    pmap = hod_spec.param_map
    overrides = desc_overrides or {}
    params = tuple(
        ParamSpec(
            name=pmap[k].name,
            default=pmap[k].default,
            bounds=pmap[k].bounds,
            units=pmap[k].units,
            description=overrides.get(k, pmap[k].description),
            fixed=pmap[k].fixed,
        )
        for k in param_names
    )
    return ModelSpec(name=name, description=description, params=params)


# Central-only ModelSpecs derived from single-source-of-truth galaxy HOD specs.
NCEN_IR_ZHENG05_SPEC: ModelSpec = _central_spec_from_hod(
    name="Zheng05",
    description=(
        "Yan+2023 Eq. 2.40 central IR galaxy occupation <N_cen^IR(M_h, z)> using "
        "Zheng+2005 natural-log scatter (sigma_lnM) with optional z/(1+z) mass slope."
    ),
    hod_spec=ZHENG05_HOD_SPEC,
    param_names=("log10Mmin", "sigma_lnM", "mup_Mmin"),
)

NCEN_IR_ELG_SPEC: ModelSpec = _central_spec_from_hod(
    name="DESI-ELG",
    description=(
        "DESI-ELG mHMQ (Rocher+2023 Eq. 3.4) central occupation used as a swappable "
        "CIB central IR HOD (mass defaults in physical Msun)."
    ),
    hod_spec=DESI_ELG_HOD_SPEC,
    param_names=("gamma", "log10Mc", "sigmaM", "Ac"),
    desc_overrides={
        "Ac": (
            "Central occupation amplitude A_c (Rocher+2023 Table 6 default: 0.1; "
            "fixed=True by default so central-only calls may omit it, or pass "
            "explicitly to rescale central CIB emissivity relative to subhalos)."
        ),
    },
)

NCEN_IR_GHOD_SPEC: ModelSpec = _central_spec_from_hod(
    name="GHOD",
    description=(
        "Gaussian HOD central occupation used as a swappable CIB central IR HOD "
        "(mass defaults in physical Msun; note default Ac=1.0, sigmaM=0.11 peaks "
        "above 1.0 unless Ac is rescaled)."
    ),
    hod_spec=GHOD_HOD_SPEC,
    param_names=("log10Mc", "sigmaM", "Ac"),
    desc_overrides={
        "Ac": (
            "Gaussian central occupation area normalization A_c (GHOD default: 1.0, "
            "fixed=True by default; note peak A_c/(sqrt(2*pi)*sigmaM) exceeds 1.0 "
            "at default sigmaM=0.11 — pass explicit Ac <= sqrt(2*pi)*sigmaM for "
            "strictly Bernoulli <= 1 occupancy)."
        ),
    },
)


def _check_concrete(cond_bad: Array, message: str) -> None:
    try:
        if bool(jnp.any(cond_bad)):
            raise ValueError(message)
    except jax.errors.TracerBoolConversionError:
        pass


def _is_real_non_bool(val: Any) -> bool:
    return (not isinstance(val, bool)) and isinstance(val, numbers.Real)


def _validate_kennicutt_k(kennicutt_k: Any) -> float:
    if not _is_real_non_bool(kennicutt_k):
        raise TypeError(f"kennicutt_k must be a positive real number, got {kennicutt_k!r}.")
    k_val = float(kennicutt_k)
    if (not math.isfinite(k_val)) or (k_val <= 0.0):
        raise ValueError(f"kennicutt_k must be finite and strictly positive, got {kennicutt_k!r}.")
    return k_val


def _validate_nu_eff(
    nu_eff_ghz: Sequence[float] | Iterable[float] | None,
    n_bands: int,
    *,
    band_label: str = "snu",
) -> tuple[float, ...] | None:
    if nu_eff_ghz is None:
        return None
    if isinstance(nu_eff_ghz, (str, bytes)) or not isinstance(nu_eff_ghz, Iterable):
        raise TypeError(
            f"nu_eff_ghz must be a sequence of positive real frequencies or None, "
            f"got {type(nu_eff_ghz).__name__}."
        )
    raw = tuple(nu_eff_ghz)
    if len(raw) != n_bands:
        raise ValueError(
            f"nu_eff_ghz length ({len(raw)}) must match {band_label} band count ({n_bands})."
        )
    freqs_list: list[float] = []
    for f in raw:
        if not _is_real_non_bool(f):
            raise TypeError(f"nu_eff_ghz entries must be positive real numbers, got {f!r}.")
        val = float(f)
        if (not math.isfinite(val)) or (val <= 0.0):
            raise ValueError(f"nu_eff_ghz entries must be finite and > 0, got {raw}.")
        freqs_list.append(val)
    return tuple(freqs_list)


def _warn_coarse_mass_grid(
    name: str,
    grid: CosmologyGrid,
    resolved: Mapping[str, Any],
    *,
    stacklevel: int,
) -> None:
    """Warn if concrete ``grid.log10Mh`` under-resolves central HOD edge width."""
    try:
        max_dlogM = float(jnp.max(jnp.abs(jnp.diff(grid.log10Mh))))
        if "sigmaM" in resolved:
            sig_val = float(jnp.min(jnp.asarray(resolved["sigmaM"], dtype=jnp.float64)))
            if sig_val > 0.0:
                gam_abs = (
                    float(jnp.max(jnp.abs(jnp.asarray(resolved["gamma"], dtype=jnp.float64))))
                    if "gamma" in resolved
                    else 1.0
                )
                w_eff = sig_val / max(1.0, gam_abs)
                if max_dlogM > 1.2 * w_eff:
                    warnings.warn(
                        f"CosmologyGrid mass spacing (max dlog10Mh={max_dlogM:.4f} dex) "
                        f"under-resolves CIB central HOD '{name}' edge width "
                        f"sigmaM/max(1,|gamma|)={w_eff:.4f} dex; refine log10Mh grid.",
                        UserWarning,
                        stacklevel=stacklevel,
                    )
        if "sigma_lnM" in resolved:
            sig_ln = float(jnp.min(jnp.asarray(resolved["sigma_lnM"], dtype=jnp.float64)))
            if sig_ln > 0.0:
                w_eff = sig_ln / _LN10
                if max_dlogM > 1.2 * w_eff:
                    warnings.warn(
                        f"CosmologyGrid mass spacing (max dlog10Mh={max_dlogM:.4f} dex) "
                        f"under-resolves CIB central HOD '{name}' step width "
                        f"sigma_lnM/ln(10)={w_eff:.4f} dex; refine log10Mh grid.",
                        UserWarning,
                        stacklevel=stacklevel,
                    )
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass


def _resolve_ncen_ir_params(
    name: str,
    spec: ModelSpec,
    params: Mapping[str, Any] | None,
    *,
    grid: CosmologyGrid,
    stacklevel: int = 3,
) -> Mapping[str, Any]:
    if params is None:
        resolved: Mapping[str, Any] = spec.defaults()
        default_filled = frozenset(spec.required_params)
    else:
        if not isinstance(params, Mapping):
            raise TypeError(
                f"ncen_ir_params for '{name}' must be a Mapping or None, "
                f"got {type(params).__name__}."
            )
        keys, allowed = set(params.keys()), set(spec.required_params)
        extra = sorted(keys - allowed)
        if extra:
            raise KeyError(f"Unknown parameter(s) for CIB central HOD '{name}': {extra}.")
        missing = sorted(set(spec.free_params) - keys)
        if missing:
            raise KeyError(f"Missing required parameter(s) for CIB central HOD '{name}': {missing}.")
        default_filled = frozenset(allowed - keys)
        defaults = spec.defaults()
        resolved = {k: params[k] if k in params else defaults[k] for k in spec.required_params}

    if grid.use_little_h and default_filled:
        pmap = spec.param_map
        h_keys = sorted(k for k in default_filled if pmap[k].units in _H_DEPENDENT_UNITS)
        if h_keys:
            warnings.warn(
                f"CIB central HOD '{name}' evaluated on use_little_h=True grid with physical "
                f"Msun default(s) for {h_keys}; pass mass parameters in Msun/h explicitly.",
                UserWarning,
                stacklevel=stacklevel,
            )
    for k, v in resolved.items():
        _check_concrete(
            ~jnp.isfinite(jnp.asarray(v, dtype=jnp.float64)),
            f"Parameter '{k}' for CIB central HOD '{name}' must be finite.",
        )
    _warn_coarse_mass_grid(name, grid, resolved, stacklevel=stacklevel + 1)
    return resolved


def _ncen_ir_zheng05_core(grid: CosmologyGrid, resolved: Mapping[str, Any]) -> Array:
    lm_min = jnp.asarray(resolved["log10Mmin"], dtype=jnp.float64)
    sig_ln = jnp.asarray(resolved["sigma_lnM"], dtype=jnp.float64)
    mup = jnp.asarray(resolved["mup_Mmin"], dtype=jnp.float64)
    z_a = jnp.asarray(grid.z, dtype=jnp.float64)

    # Stop-gradient guards prevent NaN VJP leaks when traced z <= -1 or params are +/-inf.
    z_raw = jax.lax.stop_gradient(z_a)
    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    _check_concrete(bad_z, "grid.z must be finite and > -1.")
    bad_p = (
        (~jnp.isfinite(jax.lax.stop_gradient(lm_min)))
        | (~jnp.isfinite(jax.lax.stop_gradient(sig_ln)))
        | (~jnp.isfinite(jax.lax.stop_gradient(mup)))
    )
    safe_z = jnp.where(bad_z, 0.0, z_a)
    safe_lm_min = jnp.where(bad_p, 11.47, lm_min)
    safe_sig_ln = jnp.where(bad_p, 0.40, sig_ln)
    safe_mup = jnp.where(bad_p, 0.0, mup)

    out = ncen_zheng05(
        grid.log10Mh[:, None],
        log10Mmin=safe_lm_min,
        sigma_lnM=safe_sig_ln,
        z=safe_z[None, :],
        mup_Mmin=safe_mup,
    )
    return jnp.where(bad_z[None, :] | bad_p, jnp.nan, out)


def ncen_ir_zheng05(
    grid: CosmologyGrid,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Evaluate Yan+2023 Eq. 2.40 Zheng+05 central IR occupation on ``grid``.

    Args:
        grid: :class:`CosmologyGrid` supplying ``log10Mh`` and ``z``.
        params: Optional named parameter mapping matching :data:`NCEN_IR_ZHENG05_SPEC`.

    Returns:
        ``float64`` array of shape ``(NMh, Nz)`` in ``[0, 1]`` [dimensionless].
    """
    resolved = _resolve_ncen_ir_params(
        "Zheng05", NCEN_IR_ZHENG05_SPEC, params, grid=grid, stacklevel=3
    )
    return _ncen_ir_zheng05_core(grid, resolved)


def _ncen_ir_mhmq_core(grid: CosmologyGrid, resolved: Mapping[str, Any]) -> Array:
    gam = jnp.asarray(resolved["gamma"], dtype=jnp.float64)
    lmc = jnp.asarray(resolved["log10Mc"], dtype=jnp.float64)
    sig = jnp.asarray(resolved["sigmaM"], dtype=jnp.float64)
    ac = jnp.asarray(resolved["Ac"], dtype=jnp.float64)

    bad_p = (
        (~jnp.isfinite(jax.lax.stop_gradient(gam)))
        | (~jnp.isfinite(jax.lax.stop_gradient(lmc)))
        | (~jnp.isfinite(jax.lax.stop_gradient(sig)))
        | (~jnp.isfinite(jax.lax.stop_gradient(ac)))
    )
    ncen_1d = ncen_mhmq(
        grid.log10Mh,
        gamma=jnp.where(bad_p, 5.47, gam),
        log10Mc=jnp.where(bad_p, 11.8116, lmc),
        sigmaM=jnp.where(bad_p, 0.30, sig),
        Ac=jnp.where(bad_p, 0.1, ac),
    )
    ncen_1d = jnp.where(bad_p, jnp.nan, ncen_1d)
    return jnp.broadcast_to(ncen_1d[:, None], (grid.NMh, grid.Nz))


def ncen_ir_mhmq(
    grid: CosmologyGrid,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Evaluate DESI-ELG mHMQ central occupation on ``grid`` for CIB centrals.

    Args:
        grid: :class:`CosmologyGrid` supplying ``log10Mh``.
        params: Optional named parameter mapping matching :data:`NCEN_IR_ELG_SPEC`.

    Returns:
        ``float64`` array of shape ``(NMh, Nz)`` [dimensionless].
    """
    resolved = _resolve_ncen_ir_params(
        "DESI-ELG", NCEN_IR_ELG_SPEC, params, grid=grid, stacklevel=3
    )
    return _ncen_ir_mhmq_core(grid, resolved)


def _ncen_ir_ghod_core(grid: CosmologyGrid, resolved: Mapping[str, Any]) -> Array:
    lmc = jnp.asarray(resolved["log10Mc"], dtype=jnp.float64)
    sig = jnp.asarray(resolved["sigmaM"], dtype=jnp.float64)
    ac = jnp.asarray(resolved["Ac"], dtype=jnp.float64)

    bad_p = (
        (~jnp.isfinite(jax.lax.stop_gradient(lmc)))
        | (~jnp.isfinite(jax.lax.stop_gradient(sig)))
        | (~jnp.isfinite(jax.lax.stop_gradient(ac)))
    )
    ncen_1d = ncen_ghod(
        grid.log10Mh,
        log10Mc=jnp.where(bad_p, 11.8116, lmc),
        sigmaM=jnp.where(bad_p, 0.30, sig),
        Ac=jnp.where(bad_p, 1.0, ac),
    )
    ncen_1d = jnp.where(bad_p, jnp.nan, ncen_1d)
    return jnp.broadcast_to(ncen_1d[:, None], (grid.NMh, grid.Nz))


def ncen_ir_ghod(
    grid: CosmologyGrid,
    params: Mapping[str, Any] | None = None,
) -> Array:
    """Evaluate Gaussian HOD central occupation on ``grid`` for CIB centrals.

    Args:
        grid: :class:`CosmologyGrid` supplying ``log10Mh``.
        params: Optional named parameter mapping matching :data:`NCEN_IR_GHOD_SPEC`.

    Returns:
        ``float64`` array of shape ``(NMh, Nz)`` [dimensionless].
    """
    resolved = _resolve_ncen_ir_params(
        "GHOD", NCEN_IR_GHOD_SPEC, params, grid=grid, stacklevel=3
    )
    return _ncen_ir_ghod_core(grid, resolved)


NCEN_IR_REGISTRY: ModelRegistry[NCenIRModelFn] = ModelRegistry("ncen_ir")
NCEN_IR_REGISTRY.register("Zheng05", ncen_ir_zheng05, NCEN_IR_ZHENG05_SPEC)
NCEN_IR_REGISTRY.register("DESI-ELG", ncen_ir_mhmq, NCEN_IR_ELG_SPEC)
NCEN_IR_REGISTRY.register("GHOD", ncen_ir_ghod, NCEN_IR_GHOD_SPEC)

# Identity-matched dispatch tables (avoids hashing arbitrary custom callables
# and prevents duplicate param resolution / coarse-grid warnings).
_BUILTIN_NCEN_CORES: tuple[tuple[Callable[..., Array], Callable[..., Array]], ...] = (
    (ncen_ir_zheng05, _ncen_ir_zheng05_core),
    (ncen_ir_mhmq, _ncen_ir_mhmq_core),
    (ncen_ir_ghod, _ncen_ir_ghod_core),
)
_RAW_NCEN_DISPATCH: tuple[tuple[Callable[..., Array], str, ModelSpec, Callable[..., Array]], ...] = (
    (ncen_zheng05, "Zheng05", NCEN_IR_ZHENG05_SPEC, _ncen_ir_zheng05_core),
    (ncen_mhmq, "DESI-ELG", NCEN_IR_ELG_SPEC, _ncen_ir_mhmq_core),
    (ncen_ghod, "GHOD", NCEN_IR_GHOD_SPEC, _ncen_ir_ghod_core),
)


def _broadcast_ncen_ir(ncen_ir: ArrayLike | HODOccupation | None, n_mh: int, n_z: int) -> Array:
    """Validate and broadcast ``ncen_ir`` to shape ``(NMh, Nz)``."""
    if ncen_ir is None:
        return jnp.ones((n_mh, n_z), dtype=jnp.float64)
    if isinstance(ncen_ir, HODOccupation):
        ncen_ir = ncen_ir.ncen
    if isinstance(ncen_ir, bool):
        raise TypeError(f"ncen_ir must be an array, HODOccupation, or None, got bool {ncen_ir!r}.")
    arr = jnp.asarray(ncen_ir, dtype=jnp.float64)
    if arr.ndim == 1:
        if arr.shape != (n_mh,):
            raise ValueError(
                f"1D ncen_ir must have shape ({n_mh},) matching grid.NMh, got {arr.shape}."
            )
        return jnp.broadcast_to(arr[:, None], (n_mh, n_z))
    if arr.ndim == 2:
        if arr.shape[0] not in (1, n_mh) or arr.shape[1] not in (1, n_z):
            raise ValueError(
                f"2D ncen_ir shape {arr.shape} is not broadcastable to ({n_mh}, {n_z})."
            )
        return jnp.broadcast_to(arr, (n_mh, n_z))
    raise ValueError(
        f"ncen_ir must be 1D (NMh,) or 2D broadcastable to ({n_mh}, {n_z}), got ndim={arr.ndim}."
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CIBEmissivity:
    """Pure-JAX pytree holding CIB differential emissivity grids and intermediates.

    Attributes:
        dj_cen: Central differential emissivity ``(Nnu, NMh, Nz)`` in
            ``Jy sr^-1 cMpc^2`` (``use_little_h=False``) or
            ``Jy sr^-1 (h^-1 cMpc)^2`` (``use_little_h=True``).
        dj_sub: Subhalo differential emissivity ``(Nnu, NMh, Nz)`` (same units).
        snu: Effective observed-frame SED ``S_eff(nu, z)`` ``(Nnu, Nz)`` [``Jy Lsun^-1``].
        sfr_cen: Effective central SFR ``<N_cen^IR> * SFR((1-f_sub) M_h, z)``
            ``(NMh, Nz)`` [``Msun yr^-1``].
        sfr_sub: Integrated subhalo SFR ``(NMh, Nz)`` [``Msun yr^-1``].
        ncen_ir: Applied central IR occupation ``<N_cen^IR(M_h, z)>``
            ``(NMh, Nz)`` [dimensionless].
        nu_eff_ghz: Optional tuple of channel frequencies [``GHz``] (static aux).
        kennicutt_k: Kennicutt constant ``K_C`` [``Msun yr^-1 Lsun^-1``] (static aux).
        use_little_h: Active grid length-unit convention (static aux).
    """

    dj_cen: Array
    dj_sub: Array
    snu: Array
    sfr_cen: Array
    sfr_sub: Array
    ncen_ir: Array
    nu_eff_ghz: tuple[float, ...] | None = None
    kennicutt_k: float = KENNICUTT_K
    use_little_h: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.use_little_h, bool):
            raise TypeError(
                f"use_little_h must be a bool (True or False), got {self.use_little_h!r}."
            )
        k_val = _validate_kennicutt_k(self.kennicutt_k)
        object.__setattr__(self, "kennicutt_k", k_val)
        if self.dj_cen.ndim != 3:
            raise ValueError(f"dj_cen must be 3D (Nnu, NMh, Nz), got shape {self.dj_cen.shape}.")
        n_nu, n_mh, n_z = self.dj_cen.shape
        if self.dj_sub.shape != (n_nu, n_mh, n_z):
            raise ValueError(
                f"dj_sub shape {self.dj_sub.shape} must match dj_cen shape {self.dj_cen.shape}."
            )
        if self.snu.shape != (n_nu, n_z):
            raise ValueError(f"snu shape {self.snu.shape} must match ({n_nu}, {n_z}).")
        for field_name, arr in (
            ("sfr_cen", self.sfr_cen),
            ("sfr_sub", self.sfr_sub),
            ("ncen_ir", self.ncen_ir),
        ):
            if arr.shape != (n_mh, n_z):
                raise ValueError(f"{field_name} shape {arr.shape} must match ({n_mh}, {n_z}).")
        freqs = _validate_nu_eff(self.nu_eff_ghz, int(n_nu))
        object.__setattr__(self, "nu_eff_ghz", freqs)

    @property
    def dj_tot(self) -> Array:
        """Total differential emissivity ``dj_cen + dj_sub`` ``(..., Nnu, NMh, Nz)``."""
        return self.dj_cen + self.dj_sub

    @property
    def sfr_tot(self) -> Array:
        """Total effective halo SFR ``sfr_cen + sfr_sub`` ``(..., NMh, Nz)`` [``Msun yr^-1``]."""
        return self.sfr_cen + self.sfr_sub

    @property
    def n_bands(self) -> int:
        """Number of CIB frequency bands ``Nnu`` (supports ``vmap``-batched pytrees)."""
        return int(self.dj_cen.shape[-3])

    @property
    def shape(self) -> tuple[int, ...]:
        """Grid shape ``(Nnu, NMh, Nz)`` (or ``(..., Nnu, NMh, Nz)`` when batched)."""
        return tuple(int(d) for d in self.dj_cen.shape)

    def tree_flatten(self) -> tuple[tuple[Array, ...], tuple[Any, ...]]:
        children = (
            self.dj_cen,
            self.dj_sub,
            self.snu,
            self.sfr_cen,
            self.sfr_sub,
            self.ncen_ir,
        )
        aux = (self.nu_eff_ghz, self.kennicutt_k, self.use_little_h)
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[Any, ...],
        children: tuple[Array, ...],
    ) -> "CIBEmissivity":
        obj = object.__new__(cls)
        nu_eff_ghz, kennicutt_k, use_little_h = aux
        dj_cen, dj_sub, snu, sfr_cen, sfr_sub, ncen_ir = children
        object.__setattr__(obj, "dj_cen", dj_cen)
        object.__setattr__(obj, "dj_sub", dj_sub)
        object.__setattr__(obj, "snu", snu)
        object.__setattr__(obj, "sfr_cen", sfr_cen)
        object.__setattr__(obj, "sfr_sub", sfr_sub)
        object.__setattr__(obj, "ncen_ir", ncen_ir)
        object.__setattr__(obj, "nu_eff_ghz", nu_eff_ghz)
        object.__setattr__(obj, "kennicutt_k", kennicutt_k)
        object.__setattr__(obj, "use_little_h", use_little_h)
        return obj


def _combine_cib_emissivity_impl(
    grid: CosmologyGrid,
    sfr: SFRGrid,
    snu: ArrayLike,
    *,
    ncen_ir: ArrayLike | HODOccupation | None = None,
    kennicutt_k: float = KENNICUTT_K,
    nu_eff_ghz: Sequence[float] | None = None,
    warn_stacklevel: int = 3,
) -> CIBEmissivity:
    if not isinstance(sfr, SFRGrid):
        raise TypeError(f"sfr must be an SFRGrid, got {type(sfr).__name__}.")
    k_val = _validate_kennicutt_k(kennicutt_k)

    n_mh, n_z = grid.NMh, grid.Nz
    sfr_cen_a = jnp.asarray(sfr.sfr_cen, dtype=jnp.float64)
    sfr_sub_a = jnp.asarray(sfr.sfr_sub, dtype=jnp.float64)
    if sfr_cen_a.shape != (n_mh, n_z) or sfr_sub_a.shape != (n_mh, n_z):
        raise ValueError(
            f"SFRGrid shapes ({sfr_cen_a.shape}, {sfr_sub_a.shape}) must match "
            f"grid (NMh, Nz)=({n_mh}, {n_z})."
        )

    snu_a = jnp.asarray(snu, dtype=jnp.float64)
    if snu_a.ndim != 2 or snu_a.shape[0] < 1 or snu_a.shape[1] != n_z:
        raise ValueError(
            f"snu must have shape (Nnu >= 1, Nz={n_z}), got {snu_a.shape}."
        )
    freqs = _validate_nu_eff(nu_eff_ghz, int(snu_a.shape[0]))
    ncen_a = _broadcast_ncen_ir(ncen_ir, n_mh, n_z)

    chi_a = jnp.asarray(grid.chi, dtype=jnp.float64)
    z_a = jnp.asarray(grid.z, dtype=jnp.float64)

    # Stop-gradient domain masks for concrete validation and VJP sibling isolation.
    chi_raw = jax.lax.stop_gradient(chi_a)
    z_raw = jax.lax.stop_gradient(z_a)
    ncen_raw = jax.lax.stop_gradient(ncen_a)
    sfr_c_raw = jax.lax.stop_gradient(sfr_cen_a)
    sfr_s_raw = jax.lax.stop_gradient(sfr_sub_a)
    snu_raw = jax.lax.stop_gradient(snu_a)

    bad_chi = (~jnp.isfinite(chi_raw)) | (chi_raw <= 0.0)
    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    bad_ncen = (~jnp.isfinite(ncen_raw)) | (ncen_raw < 0.0)
    neg_sfr_c = jnp.isfinite(sfr_c_raw) & (sfr_c_raw < 0.0)
    neg_sfr_s = jnp.isfinite(sfr_s_raw) & (sfr_s_raw < 0.0)
    neg_snu = jnp.isfinite(snu_raw) & (snu_raw < 0.0)
    _check_concrete(bad_chi, "grid.chi must be finite and strictly positive (> 0).")
    _check_concrete(bad_z, "grid.z must be finite and > -1.")
    _check_concrete(bad_ncen, "ncen_ir must be finite and non-negative (>= 0).")
    _check_concrete(neg_sfr_c, "sfr.sfr_cen must be non-negative (>= 0).")
    _check_concrete(neg_sfr_s, "sfr.sfr_sub must be non-negative (>= 0).")
    _check_concrete(neg_snu, "snu must be non-negative (>= 0).")

    # Concrete Bernoulli occupancy warning (central occupation > 1 galaxy / halo).
    try:
        max_ncen = float(jnp.max(jnp.where(bad_ncen, 0.0, ncen_raw)))
        if max_ncen > 1.0 + 1e-12:
            warnings.warn(
                f"Central IR occupation ncen_ir exceeds 1.0 (max={max_ncen:.4g}); "
                "physical Bernoulli central occupancy satisfies 0 <= <N_cen^IR> <= 1.",
                UserWarning,
                stacklevel=warn_stacklevel,
            )
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass

    bad_geom = bad_chi | bad_z
    bad_snu_val = (~jnp.isfinite(snu_raw)) | (snu_raw < 0.0)
    bad_sfr_c = (~jnp.isfinite(sfr_c_raw)) | (sfr_c_raw < 0.0) | bad_ncen
    bad_sfr_s = (~jnp.isfinite(sfr_s_raw)) | (sfr_s_raw < 0.0)
    bad_dj_c = bad_geom[None, None, :] | bad_snu_val[:, None, :] | bad_sfr_c[None, :, :]
    bad_dj_s = bad_geom[None, None, :] | bad_snu_val[:, None, :] | bad_sfr_s[None, :, :]

    safe_chi = jnp.where(bad_geom, 1.0, chi_a)
    safe_z = jnp.where(bad_geom, 0.0, z_a)
    safe_snu = jnp.where(bad_snu_val, 0.0, snu_a)
    safe_ncen = jnp.where(bad_ncen, 1.0, ncen_a)
    safe_sfr_c = jnp.where(bad_sfr_c, 0.0, sfr_cen_a)
    safe_sfr_s = jnp.where(bad_sfr_s, 0.0, sfr_sub_a)

    # Stop-gradient scale detection for extreme exponents (> 1e250 or < 1e-250):
    # preserves exact factored direct AD on all normal physical scales while
    # eliminating 0*inf=NaN and premature overflow/underflow at extreme scales.
    sc_chi_raw = jax.lax.stop_gradient(safe_chi)
    sc_1pz_raw = 1.0 + jax.lax.stop_gradient(safe_z)
    sc_snu_raw = jax.lax.stop_gradient(safe_snu)
    sc_nc_raw = jax.lax.stop_gradient(safe_ncen)
    sc_fc_raw = jax.lax.stop_gradient(safe_sfr_c)
    sc_fs_raw = jax.lax.stop_gradient(safe_sfr_s)

    l_k = math.log10(k_val)
    l_chi = jnp.log10(sc_chi_raw)  # (Nz,)
    l_1pz = jnp.log10(sc_1pz_raw)  # (Nz,)

    snu_pos = sc_snu_raw > 0.0
    nc_pos = sc_nc_raw > 0.0
    fc_pos = sc_fc_raw > 0.0
    fs_pos = sc_fs_raw > 0.0

    l_snu = jnp.where(snu_pos, jnp.log10(jnp.where(snu_pos, sc_snu_raw, 1.0)), 0.0)
    l_nc = jnp.where(nc_pos, jnp.log10(jnp.where(nc_pos, sc_nc_raw, 1.0)), 0.0)
    l_fc = jnp.where(fc_pos, jnp.log10(jnp.where(fc_pos, sc_fc_raw, 1.0)), 0.0)
    l_fs = jnp.where(fs_pos, jnp.log10(jnp.where(fs_pos, sc_fs_raw, 1.0)), 0.0)

    l1 = l_snu - l_k
    l2 = l1 + l_chi[None, :]
    l3 = l2 + l_chi[None, :]
    l4 = l3 + l_1pz[None, :]
    sg_extreme = (
        (jnp.abs(l1) > _EXTREME_LOG10)
        | (jnp.abs(l2) > _EXTREME_LOG10)
        | (jnp.abs(l3) > _EXTREME_LOG10)
        | (jnp.abs(l4) > _EXTREME_LOG10)
        | (jnp.abs(l_chi[None, :]) > _EXTREME_LOG10)
        | (jnp.abs(l_snu) > _EXTREME_LOG10)
    )
    l_eff_c = l_nc + l_fc
    eff_c_extreme = (jnp.abs(l_eff_c) > 304.0) | ((jnp.abs(l_nc) > 150.0) & (jnp.abs(l_fc) > 150.0))
    prod_c_extreme = (jnp.abs(l4[:, None, :]) > 10.0) & (jnp.abs(l_eff_c[None, :, :]) > _EXTREME_LOG10)
    prod_s_extreme = (jnp.abs(l4[:, None, :]) > 10.0) & (jnp.abs(l_fs[None, :, :]) > _EXTREME_LOG10)

    is_zero_c = (~snu_pos)[:, None, :] | (~nc_pos)[None, :, :] | (~fc_pos)[None, :, :]
    is_zero_s = (~snu_pos)[:, None, :] | (~fs_pos)[None, :, :]
    extreme_c = sg_extreme[:, None, :] | eff_c_extreme[None, :, :] | prod_c_extreme
    extreme_s = sg_extreme[:, None, :] | prod_s_extreme

    need_log_c = (~bad_dj_c) & (~is_zero_c) & extreme_c
    need_log_s = (~bad_dj_s) & (~is_zero_s) & extreme_s
    zero_guard_c = (~bad_dj_c) & is_zero_c & extreme_c
    zero_guard_s = (~bad_dj_s) & is_zero_s & extreme_s

    # Factored direct path: (((snu / K_C) * chi) * chi) * (1 + z) keeps reverse-mode
    # VJP intermediates ~O(1) so d/dchi and d/dz stay exact even at sfr ~ 1e-300.
    chi_dir = jnp.where(bad_geom | (jnp.abs(l_chi) > _EXTREME_LOG10), 1.0, safe_chi)
    z_dir = jnp.where(bad_geom | (jnp.abs(l_1pz) > _EXTREME_LOG10), 0.0, safe_z)
    snu_dir = jnp.where(bad_snu_val | sg_extreme, 0.0, safe_snu)
    nc_dir = jnp.where(bad_sfr_c | eff_c_extreme, 0.0, safe_ncen)
    fc_dir = jnp.where(bad_sfr_c | eff_c_extreme, 0.0, safe_sfr_c)
    fs_dir = jnp.where(bad_sfr_s, 0.0, safe_sfr_s)

    snu_geom_dir = (((snu_dir / k_val) * chi_dir[None, :]) * chi_dir[None, :]) * (1.0 + z_dir[None, :])
    eff_sfr_c_dir = nc_dir * fc_dir

    # Effective central SFR (with log-space fallback if ncen * sfr_cen overflows/underflows)
    need_log_eff_c = (~bad_sfr_c) & nc_pos & fc_pos & eff_c_extreme
    zero_guard_eff_c = (~bad_sfr_c) & ((~nc_pos) | (~fc_pos)) & eff_c_extreme
    log_eff_c = jnp.log(jnp.where(need_log_eff_c, safe_ncen, 1.0)) + jnp.log(
        jnp.where(need_log_eff_c, safe_sfr_c, 1.0)
    )
    eff_c_under = jax.lax.stop_gradient(log_eff_c) < _LOG_UNDERFLOW
    eff_c_over = jax.lax.stop_gradient(log_eff_c) > _LOG_OVERFLOW
    eff_sfr_c_log = jnp.where(
        eff_c_under,
        0.0,
        jnp.where(
            eff_c_over,
            jnp.inf,
            jnp.exp(jnp.where(need_log_eff_c & (~eff_c_under) & (~eff_c_over), log_eff_c, 0.0)),
        ),
    )
    eff_sfr_cen_val = jnp.where(
        zero_guard_eff_c, 0.0, jnp.where(need_log_eff_c, eff_sfr_c_log, eff_sfr_c_dir)
    )
    eff_sfr_cen = jnp.where(bad_sfr_c, jnp.nan, eff_sfr_cen_val)

    # Direct dj_cen and dj_sub (masked off on extreme elements to avoid 0 * inf = NaN)
    dj_cen_dir = jnp.where(
        extreme_c, 0.0, snu_geom_dir[:, None, :] * eff_sfr_c_dir[None, :, :]
    )
    dj_sub_dir = jnp.where(
        extreme_s, 0.0, snu_geom_dir[:, None, :] * fs_dir[None, :, :]
    )

    # Log-space fallback for extreme positive scales. Gate inputs on active
    # log-space masks so dormant tiny-tail values (< sqrt(DBL_MIN) ~ 1.5e-154)
    # never enter jnp.log and trigger 0 / y^2 = 0/0 NaNs in jax.hessian on
    # JAX < 0.12 (e.g., JAX 0.6.2 / 0.10.2 in CI).
    any_log_c_mz = jnp.any(need_log_c, axis=0)  # (NMh, Nz)
    any_log_s_mz = jnp.any(need_log_s, axis=0)  # (NMh, Nz)
    any_log_snu = jnp.any(need_log_c | need_log_s, axis=1)  # (Nnu, Nz)
    any_log_z = jnp.any(any_log_snu, axis=0)  # (Nz,)

    log_geom_k = (
        2.0 * jnp.log(jnp.where(any_log_z, safe_chi, 1.0))
        + jnp.log1p(jnp.where(any_log_z, safe_z, 0.0))
    ) - math.log(k_val)  # (Nz,)
    log_snu = jnp.log(jnp.where(snu_pos & any_log_snu, safe_snu, 1.0))  # (Nnu, Nz)
    log_nc = jnp.log(jnp.where(nc_pos & any_log_c_mz, safe_ncen, 1.0))  # (NMh, Nz)
    log_fc = jnp.log(jnp.where(fc_pos & any_log_c_mz, safe_sfr_c, 1.0))  # (NMh, Nz)
    log_fs = jnp.log(jnp.where(fs_pos & any_log_s_mz, safe_sfr_s, 1.0))  # (NMh, Nz)

    log_dj_c = (log_geom_k[None, :] + log_snu)[:, None, :] + (log_nc + log_fc)[None, :, :]
    log_dj_s = (log_geom_k[None, :] + log_snu)[:, None, :] + log_fs[None, :, :]

    dj_c_under = jax.lax.stop_gradient(log_dj_c) < _LOG_UNDERFLOW
    dj_c_over = jax.lax.stop_gradient(log_dj_c) > _LOG_OVERFLOW
    dj_s_under = jax.lax.stop_gradient(log_dj_s) < _LOG_UNDERFLOW
    dj_s_over = jax.lax.stop_gradient(log_dj_s) > _LOG_OVERFLOW
    dj_cen_log = jnp.where(
        dj_c_under,
        0.0,
        jnp.where(
            dj_c_over,
            jnp.inf,
            jnp.exp(jnp.where(need_log_c & (~dj_c_under) & (~dj_c_over), log_dj_c, 0.0)),
        ),
    )
    dj_sub_log = jnp.where(
        dj_s_under,
        0.0,
        jnp.where(
            dj_s_over,
            jnp.inf,
            jnp.exp(jnp.where(need_log_s & (~dj_s_under) & (~dj_s_over), log_dj_s, 0.0)),
        ),
    )

    dj_cen = jnp.where(
        bad_dj_c,
        jnp.nan,
        jnp.where(zero_guard_c, 0.0, jnp.where(need_log_c, dj_cen_log, dj_cen_dir)),
    )
    dj_sub = jnp.where(
        bad_dj_s,
        jnp.nan,
        jnp.where(zero_guard_s, 0.0, jnp.where(need_log_s, dj_sub_log, dj_sub_dir)),
    )
    ncen_out = jnp.where(bad_ncen, jnp.nan, safe_ncen)
    sfr_sub_out = jnp.where(bad_sfr_s, jnp.nan, safe_sfr_s)
    snu_out = jnp.where(bad_snu_val, jnp.nan, safe_snu)

    return CIBEmissivity(
        dj_cen=dj_cen,
        dj_sub=dj_sub,
        snu=snu_out,
        sfr_cen=eff_sfr_cen,
        sfr_sub=sfr_sub_out,
        ncen_ir=ncen_out,
        nu_eff_ghz=freqs,
        kennicutt_k=k_val,
        use_little_h=grid.use_little_h,
    )


def combine_cib_emissivity(
    grid: CosmologyGrid,
    sfr: SFRGrid,
    snu: ArrayLike,
    *,
    ncen_ir: ArrayLike | HODOccupation | None = None,
    kennicutt_k: float = KENNICUTT_K,
    nu_eff_ghz: Sequence[float] | None = None,
) -> CIBEmissivity:
    """Combine precomputed ``SFRGrid``, effective SED ``S_eff``, and optional ``<N_cen^IR>``.

    All array/pytree arguments are differentiable under ``jax.jit`` / ``jax.grad``
    (mark ``kennicutt_k`` and ``nu_eff_ghz`` — passed as a hashable ``tuple`` or
    ``None`` — as static when jitting directly). Non-finite entries in ``sfr`` or
    ``snu`` (such as out-of-bounds M21 redshifts) propagate cleanly as ``NaN``
    without leaking invalid cotangents into valid elements.

    Args:
        grid: :class:`CosmologyGrid` supplying active-unit ``chi`` and ``z``.
        sfr: :class:`SFRGrid` of shape ``(NMh, Nz)`` in ``Msun yr^-1``.
        snu: Effective SED ``S_eff(nu, z)`` of shape ``(Nnu, Nz)`` in ``Jy Lsun^-1``.
        ncen_ir: Optional central IR occupation ``<N_cen^IR>`` as an
            :class:`HODOccupation` (extracts ``.ncen``) or array broadcastable
            to ``(NMh, Nz)`` (``None`` sets ``1.0`` everywhere, M21 / ``DopplerCIB``).
            Applied to central emissivity only (not subhalos). Emits a
            ``UserWarning`` if concrete ``max(ncen_ir) > 1.0``.
        kennicutt_k: Positive Kennicutt conversion factor ``K_C``
            [``Msun yr^-1 Lsun^-1``] (default ``1e-10``).
        nu_eff_ghz: Optional sequence of ``Nnu`` effective frequencies [``GHz``].

    Returns:
        :class:`CIBEmissivity` pytree.

    Raises:
        TypeError: If ``sfr`` is not an :class:`SFRGrid`, ``kennicutt_k`` is
            bool/non-real, or ``nu_eff_ghz`` is invalid.
        ValueError: If array shapes disagree with ``grid``, ``kennicutt_k <= 0``,
            ``grid.chi <= 0``, ``grid.z <= -1``, or concrete ``ncen_ir`` /
            ``sfr`` / ``snu`` is negative (or ``ncen_ir`` is non-finite).
    """
    return _combine_cib_emissivity_impl(
        grid,
        sfr,
        snu,
        ncen_ir=ncen_ir,
        kennicutt_k=kennicutt_k,
        nu_eff_ghz=nu_eff_ghz,
        warn_stacklevel=3,
    )


def evaluate_cib_emissivity(
    grid: CosmologyGrid,
    sed_provider: BandpassSet | TabulatedSED | Any,
    *,
    sfr_model: str = "M21",
    sed_model: str | None = None,
    sfr_params: Mapping[str, Any] | None = None,
    sed_params: Mapping[str, Any] | None = None,
    ncen_ir: str | HODObject | HODOccupation | ArrayLike | Callable[..., Array] | None = None,
    ncen_ir_params: Mapping[str, Any] | None = None,
    evolve_z: bool = True,
    f_sub: float = DEFAULT_FSUB,
    Nm_sub: int = DEFAULT_NM_SUB,
    log10_m_min: float = DEFAULT_LOG10_M_MIN,
    subhalo_mf: Callable[[Array], Array] | None = None,
    use_cb: bool = True,
    use_exact_Ez: bool = True,
    kennicutt_k: float = KENNICUTT_K,
    sfr_registry: ModelRegistry[SFRModelFn] = SFR_REGISTRY,
    sed_registry: ModelRegistry[SEDModelFn] = SED_REGISTRY,
    ncen_ir_registry: ModelRegistry[NCenIRModelFn] = NCEN_IR_REGISTRY,
) -> CIBEmissivity:
    """Evaluate full pure-JAX CIB differential emissivity on ``grid``.

    Composes :func:`evaluate_sfr`, the selected registered SED model from
    ``sed_registry``, and any swappable central IR HOD ``ncen_ir`` via
    :func:`combine_cib_emissivity`.

    Performance & parameterization notes:
        - **``eta_max`` / ``log10L0`` degeneracy:** Under ``sed_model="M21"``,
          the tabulated SED has fixed normalization (``L_0 = 1``) so
          ``eta_max`` sets the amplitude. Under ``sed_model="Y23"``, ``log10L0``
          is an overall normalization completely degenerate with ``eta_max``
          (Yan+2023); fix ``eta_max = 1.0`` and let ``log10L0`` carry the
          amplitude. Pairing ``sed_model="Y23"`` with concrete ``eta_max != 1.0``
          (including default ``sfr_model="M21"`` with ``sfr_params=None``) emits
          a ``UserWarning``.
        - **HMC / reverse-mode AD memory:** When using ``sed_model="Y23"`` with
          Planck HFI bandpasses, pass a compressed :class:`BandpassSet` (e.g.,
          ``n_quad=512``, accurate to ``<= 2e-5`` vs. native) for HMC sampling
          to avoid multi-GB reverse-mode intermediates from the 16,819-node
          native FTS grid.

    When wrapping with ``jax.jit``, mark static options via ``static_argnames``
    (``sfr_model``, ``sed_model``, ``evolve_z``, ``f_sub``, ``Nm_sub``,
    ``log10_m_min``, ``subhalo_mf``, ``use_cb``, ``use_exact_Ez``,
    ``kennicutt_k``, ``sfr_registry``, ``sed_registry``, ``ncen_ir_registry``,
    ``ncen_ir`` when it is a string / :class:`HODObject` / callable, and
    ``sed_provider`` if using a custom non-pytree provider).

    Args:
        grid: :class:`CosmologyGrid`.
        sed_provider: SED provider matching ``sed_model`` (:class:`BandpassSet`
            for ``"Y23"``, :class:`TabulatedSED` for ``"M21"``, or custom object).
        sfr_model: Registered SFR model name (default ``"M21"``; also ``"Y23"``).
        sed_model: Registered SED model name. If ``None`` (default), inferred as
            ``"Y23"`` for :class:`BandpassSet` or ``"M21"`` for :class:`TabulatedSED`.
        sfr_params: Optional named SFR parameter mapping (uses defaults if ``None``).
        sed_params: Optional named SED parameter mapping (uses defaults if ``None``).
        ncen_ir: Optional swappable central IR HOD:

            - ``None`` (default): ``1.0`` everywhere (M21 / ``DopplerCIB``).
            - ``str``: registered model name in ``ncen_ir_registry``
              (``"Zheng05"``, ``"DESI-ELG"``, ``"GHOD"``, or custom registered
              central HOD); validated against ``ncen_ir_registry.get_spec(ncen_ir)``
              with central-only parameters via ``ncen_ir_params``.
            - :class:`HODObject` (e.g., ``DESI_ELG_HOD``, ``GHOD_HOD``,
              ``ZHENG05_HOD``, or any custom ``HODObject``): evaluates
              ``ncen_ir.evaluate(grid, ncen_ir_params).ncen``. Note that
              ``HODObject`` validates ``ncen_ir_params`` against the full
              ``HODObject.spec`` (including satellite keys when non-``None``)
              and evaluates/discards ``nsat``; prefer ``str`` or raw ``ncen_*``
              for central-only parameterization or tight HMC loops.
            - :class:`HODOccupation`: extracts ``ncen_ir.ncen`` directly
              (``ncen_ir_params`` must be ``None``).
            - Built-in raw central functions (``ncen_zheng05``, ``ncen_mhmq``,
              ``ncen_ghod``): dispatched by identity to their matching
              central-only wrapper with ``ncen_ir_params``.
            - Any custom callable ``(grid, params) -> Array`` (including
              unhashable functor instances): called as ``ncen_ir(grid, ncen_ir_params)``.
            - Array-like broadcastable to ``(NMh, Nz)`` (``ncen_ir_params``
              must be ``None``).
        ncen_ir_params: Optional named parameter mapping for string,
            :class:`HODObject`, or callable ``ncen_ir``.
        evolve_z: Passed to :func:`evaluate_sfr` (default ``True``).
        f_sub: Subhalo mass fraction in ``[0, 1)`` (default ``0.134``).
        Nm_sub: Subhalo quadrature nodes ``>= 3`` (default ``99``).
        log10_m_min: Minimum subhalo mass in physical ``dex(Msun)`` (default ``5.0``).
        subhalo_mf: Optional custom SHMF callable passed to :func:`evaluate_sfr`.
        use_cb: Passed to :func:`evaluate_sfr` (default ``True``).
        use_exact_Ez: Passed to :func:`evaluate_sfr` (default ``True``).
        kennicutt_k: Positive Kennicutt constant ``K_C`` [``Msun yr^-1 Lsun^-1``].
        sfr_registry: :class:`ModelRegistry` for SFR models.
        sed_registry: :class:`ModelRegistry` for SED models.
        ncen_ir_registry: :class:`ModelRegistry` for central IR HOD models.

    Returns:
        :class:`CIBEmissivity` pytree.

    Raises:
        KeyError: If ``sfr_model``, ``sed_model``, or string ``ncen_ir`` is
            unregistered or parameter mappings have unknown/missing keys.
        TypeError: If provider or parameter types are invalid.
        ValueError: If ``sed_model`` cannot be inferred, ``ncen_ir_params`` is
            paired with ``ncen_ir=None`` / :class:`HODOccupation` / array, or
            domain checks fail.
    """
    if sed_model is None:
        if isinstance(sed_provider, BandpassSet):
            resolved_sed_model = "Y23"
        elif isinstance(sed_provider, TabulatedSED):
            resolved_sed_model = "M21"
        else:
            raise ValueError(
                "sed_model must be specified explicitly when sed_provider is neither "
                f"BandpassSet nor TabulatedSED (got {type(sed_provider).__name__})."
            )
    else:
        if not isinstance(sed_model, str):
            raise TypeError(f"sed_model must be a str or None, got {type(sed_model).__name__}.")
        resolved_sed_model = sed_model

    # Sanitize grid.chi and grid.z BEFORE calling sub-models so traced invalid
    # siblings (chi <= 0, z <= -1, NaN, +/-inf) cannot leak NaN cotangents into
    # scalar SFR/SED/HOD parameters; original grid is passed to combine_cib_emissivity
    # so bad slices still produce NaN outputs.
    chi_a = jnp.asarray(grid.chi, dtype=jnp.float64)
    z_a = jnp.asarray(grid.z, dtype=jnp.float64)
    chi_raw = jax.lax.stop_gradient(chi_a)
    z_raw = jax.lax.stop_gradient(z_a)
    bad_chi = (~jnp.isfinite(chi_raw)) | (chi_raw <= 0.0)
    bad_z = (~jnp.isfinite(z_raw)) | (z_raw <= -1.0)
    _check_concrete(bad_chi, "grid.chi must be finite and strictly positive (> 0).")
    _check_concrete(bad_z, "grid.z must be finite and > -1.")
    safe_grid = replace(
        grid,
        chi=jnp.where(bad_chi, 1.0, chi_a),
        z=jnp.where(bad_z, 0.5, z_a),
    )

    if ncen_ir is None:
        if ncen_ir_params is not None:
            raise ValueError("ncen_ir_params was provided, but ncen_ir is None.")
        ncen_arr: ArrayLike | HODOccupation | None = None
    elif isinstance(ncen_ir, str):
        ncen_fn = ncen_ir_registry.get(ncen_ir)
        ncen_spec = ncen_ir_registry.get_spec(ncen_ir)
        resolved_ncen = _resolve_ncen_ir_params(
            ncen_ir, ncen_spec, ncen_ir_params, grid=safe_grid, stacklevel=3
        )
        builtin_core = next(
            (core for wrapper, core in _BUILTIN_NCEN_CORES if ncen_fn is wrapper),
            None,
        )
        ncen_arr = (
            builtin_core(safe_grid, resolved_ncen)
            if builtin_core is not None
            else ncen_fn(safe_grid, resolved_ncen)
        )
    elif isinstance(ncen_ir, HODObject):
        ncen_arr = ncen_ir.evaluate(safe_grid, ncen_ir_params).ncen
    elif isinstance(ncen_ir, HODOccupation):
        if ncen_ir_params is not None:
            raise ValueError(
                "ncen_ir_params cannot be provided when ncen_ir is an HODOccupation."
            )
        ncen_arr = ncen_ir
    elif callable(ncen_ir):
        raw_match = next(
            ((nm, sp, core) for raw, nm, sp, core in _RAW_NCEN_DISPATCH if ncen_ir is raw),
            None,
        )
        if raw_match is not None:
            nm, sp, core = raw_match
            resolved_ncen = _resolve_ncen_ir_params(
                nm, sp, ncen_ir_params, grid=safe_grid, stacklevel=3
            )
            ncen_arr = core(safe_grid, resolved_ncen)
        else:
            builtin_core = next(
                (core for wrapper, core in _BUILTIN_NCEN_CORES if ncen_ir is wrapper),
                None,
            )
            if builtin_core is not None:
                # Built-in wrapper passed directly (e.g., ncen_ir=ncen_ir_zheng05)
                nm, sp = next(
                    (nm, sp) for _, nm, sp, core in _RAW_NCEN_DISPATCH if core is builtin_core
                )
                resolved_ncen = _resolve_ncen_ir_params(
                    nm, sp, ncen_ir_params, grid=safe_grid, stacklevel=3
                )
                ncen_arr = builtin_core(safe_grid, resolved_ncen)
            else:
                ncen_arr = ncen_ir(safe_grid, ncen_ir_params)
    else:
        if ncen_ir_params is not None:
            raise ValueError(
                "ncen_ir_params cannot be provided when ncen_ir is already an array."
            )
        ncen_arr = ncen_ir

    sfr_grid = evaluate_sfr(
        safe_grid,
        sfr_params,
        model=sfr_model,
        evolve_z=evolve_z,
        f_sub=f_sub,
        Nm_sub=Nm_sub,
        log10_m_min=log10_m_min,
        subhalo_mf=subhalo_mf,
        use_cb=use_cb,
        use_exact_Ez=use_exact_Ez,
        registry=sfr_registry,
    )
    sed_fn = sed_registry.get(resolved_sed_model)
    snu_grid = sed_fn(safe_grid, sed_provider, sed_params)
    nu_eff = getattr(sed_provider, "nu_eff_ghz", None)

    # Warn when pairing parametric Y23 SED (free log10L0) with concrete eta_max != 1.0,
    # since eta_max is completely degenerate with L0 (Yan+2023).
    if resolved_sed_model == "Y23":
        raw_eta = (
            sfr_registry.get_spec(sfr_model).defaults().get("eta_max")
            if sfr_params is None
            else sfr_params.get("eta_max")
        )
        if raw_eta is not None:
            try:
                eta_val = float(jnp.asarray(raw_eta, dtype=jnp.float64))
                if math.isfinite(eta_val) and not math.isclose(eta_val, 1.0, rel_tol=0.0, abs_tol=1e-12):
                    warnings.warn(
                        f"sfr_model='{sfr_model}' with eta_max={eta_val:g} paired with "
                        "sed_model='Y23': eta_max cannot be constrained because it is "
                        "completely degenerate with the parametric Y23 SED normalization "
                        "log10L0 (Yan+2023). Fix eta_max=1.0 and sample log10L0 instead.",
                        UserWarning,
                        stacklevel=2,
                    )
            except (
                jax.errors.TracerBoolConversionError,
                jax.errors.ConcretizationTypeError,
                TypeError,
                ValueError,
            ):
                pass

    return _combine_cib_emissivity_impl(
        grid,
        sfr_grid,
        snu_grid,
        ncen_ir=ncen_arr,
        kennicutt_k=kennicutt_k,
        nu_eff_ghz=nu_eff,
        warn_stacklevel=3,
    )
