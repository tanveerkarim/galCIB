"""High-level pure-JAX differentiable ``HaloModel`` forward engine and config I/O.

Orchestrates precomputed cosmology/halo/Limber caches, multi-tomographic-bin
sharing, unified 2-level dot-namespaced :class:`ModelSpec`
schemas, differentiable :meth:`HaloModel.predict` /
:meth:`HaloModel.predict_vector` methods, and YAML/JSON config serialization
with zero NaMaster, mask, likelihood, or hardcoded-path dependencies.

Conventions
-----------
Defaults match the locked canonical contract in ``docs/LEGACY_PHYSICS_LEDGER.md``:

- ``use_little_h=False`` (``cMpc``, ``cMpc^-1``, ``Msun``) via :class:`CosmologyGrid`
- Massive neutrinos active (``use_cb=True`` for halo collapse; total matter for
  lensing/magnification)
- ``halo_convention="canonical"`` (DK15 Lagrangian ``nu(R_L)`` + harmonized
  comoving ``mass_def="200m"`` via exact HK03 NFW conversion)
- ``matter_model="halofit"`` (CAMB HMCode2020 ``P_mm^nl``; Option ``ii-clean``)
- ``hmalpha=0.7`` with Mead+2021 Sec. 4.3 low-``k`` 1-halo damping
  (``one_halo_damping=True``)
- ``include_cross_cen_cen=False`` (Option B discrete x discrete cross 1-halo)
- ``limber_offset=0.5``, ``interp_mode="log_log"``, ``oob_policy="zero"``
- ``color_correction=None`` (opt-in ``"planck"`` or explicit positive array),
  ``color_correct_shot_noise=True``, ``cib_units="Jy/sr"``
- Shot-noise nuisance parameters default to ``fixed=False, default=0.0`` in
  linear native tracer units (``sr``, ``Jy``, ``Jy^2/sr``)
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
import numpy as np

from .cosmology.grid import CosmologyGrid
from .halo.mass_defs import MassDefinition, parse_mass_def
from .halo.profiles import HALO_PROFILE_REGISTRY, ProfileFn, evaluate_profile, nfw_profile
from .halo.structure import HaloStructure, compute_halo_structure
from .numerics.config import enable_x64
from .params.io import load_config, save_config
from .params.registry import ModelRegistry
from .params.spec import ModelSpec, ParamSpec
from .physics.cib.emissivity import (
    KENNICUTT_K,
    NCEN_IR_REGISTRY,
    NCenIRModelFn,
    evaluate_cib_emissivity,
)
from .physics.cib.sed import SED_REGISTRY, BandpassSet, SEDModelFn, TabulatedSED
from .physics.cib.sfr import (
    DEFAULT_FSUB,
    DEFAULT_LOG10_M_MIN,
    DEFAULT_NM_SUB,
    SFR_REGISTRY,
    SFRModelFn,
)
from .physics.galaxy.models import HOD_REGISTRY, HODObject
from .powerspectra.cl import (
    DEFAULT_LIMBER_OFFSET,
    VALID_CIB_UNITS,
    VALID_INTERP_MODES,
    VALID_OOB_POLICIES,
    AngularPowerSpectrum,
    LimberWeights,
    angular_power_spectrum,
    observed_galaxy_auto_cl,
    observed_galaxy_cib_cl,
    precompute_limber_weights,
    symmetric_matrix_from_triu,
)
from .powerspectra.pk3d import DEFAULT_HMALPHA, hmcode2020_kstar
from .tracers.base import TracerHaloKernel
from .tracers.models import (
    VALID_MATTER_MODELS,
    CIBTracer,
    CMBLensingTracer,
    GalaxyTracer,
    MagnificationTracer,
    planck_color_corrections,
)
from .tracers.surveys import GalaxySurvey
from .tracers.windows import magnification_window

enable_x64()

_CONFIG_SCHEMA_VERSION: int = 1
_RESERVED_NAMES: frozenset[str] = frozenset({"cib", "kappa", "gal", "cib_ir", "cib_prof"})
_VALID_COMPONENTS: tuple[str, ...] = ("cl_tot", "cl_clust", "cl_1h", "cl_2h", "cl_shot")
_PROBE_SHORTHANDS: frozenset[str] = frozenset(
    {"gg", "gg_cross", "gI", "II", "gkappa", "Ikappa", "kappakappa"}
)
_ZEVOL_SFR_PARAMS: frozenset[str] = frozenset({"tau", "zc", "mup_Mpeak"})


@dataclass(frozen=True)
class _GalaxyBinCache:
    """Immutable per-bin fixed-cosmology cache for a galaxy survey bin."""

    name: str
    survey_no_mag: GalaxySurvey
    hod_key: str
    hod_obj: HODObject
    profile_name: str
    strict_conformity: bool | None
    has_mag: bool
    scalar_mag_alpha: float | None
    w_mu_unit: Array | None
    w_mu_fixed: Array | None
    mu_tr_fixed: MagnificationTracer | None
    cl_mumu_unit: AngularPowerSpectrum | None
    cl_mumu_fixed: AngularPowerSpectrum | None
    cl_mukappa_unit: AngularPowerSpectrum | None
    cl_mukappa_fixed: AngularPowerSpectrum | None


def _check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool (True or False), got {value!r}.")
    return value


def _check_concrete_finite(val: Any, name: str) -> None:
    if isinstance(val, bool):
        raise TypeError(f"Parameter '{name}' must be a finite number, got bool {val!r}.")
    try:
        arr = jnp.asarray(val, dtype=jnp.float64)
        if jnp.issubdtype(jnp.asarray(val).dtype, jnp.bool_):
            raise TypeError(f"Parameter '{name}' must be numeric, not bool.")
        if bool(jnp.any(~jnp.isfinite(arr))):
            raise ValueError(f"Parameter '{name}' must be finite, got {val!r}.")
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass


def _format_freq_label(freq_ghz: float) -> str:
    """Format a frequency [GHz] into a dot-free parameter-key label."""
    if float(freq_ghz).is_integer():
        return str(int(round(float(freq_ghz))))
    return f"{float(freq_ghz):g}".replace(".", "p")


def _as_grid(cosmology: Any) -> CosmologyGrid:
    if isinstance(cosmology, CosmologyGrid):
        return cosmology
    if hasattr(cosmology, "to_jax_grid") and callable(cosmology.to_jax_grid):
        grid = cosmology.to_jax_grid()
        if isinstance(grid, CosmologyGrid):
            return grid
    raise TypeError(
        "cosmology must be a CosmologyGrid or a Cosmology providing to_jax_grid(), "
        f"got {type(cosmology).__name__}."
    )


def _normalize_galaxy_surveys(
    galaxy_surveys: GalaxySurvey | Sequence[GalaxySurvey] | Mapping[str, GalaxySurvey] | None,
    grid: CosmologyGrid,
) -> dict[str, GalaxySurvey]:
    if galaxy_surveys is None:
        return {}
    out: dict[str, GalaxySurvey] = {}
    if isinstance(galaxy_surveys, GalaxySurvey):
        items: list[tuple[str, GalaxySurvey]] = [(galaxy_surveys.name, galaxy_surveys)]
    elif isinstance(galaxy_surveys, Mapping):
        items = [(str(k), v) for k, v in galaxy_surveys.items()]
    elif isinstance(galaxy_surveys, Sequence) and not isinstance(galaxy_surveys, (str, bytes)):
        items = [(s.name if isinstance(s, GalaxySurvey) else "", s) for s in galaxy_surveys]
    else:
        raise TypeError(
            "galaxy_surveys must be a GalaxySurvey, sequence, mapping, or None; "
            f"got {type(galaxy_surveys).__name__}."
        )

    for name, survey in items:
        if not isinstance(survey, GalaxySurvey):
            raise TypeError(
                f"Expected GalaxySurvey for bin {name!r}, got {type(survey).__name__}."
            )
        if not name or not isinstance(name, str):
            raise ValueError(f"Galaxy bin name must be a non-empty string, got {name!r}.")
        if "." in name:
            raise ValueError(f"Galaxy bin name must not contain '.', got {name!r}.")
        if name in _RESERVED_NAMES:
            raise ValueError(
                f"Galaxy bin name {name!r} is reserved; choose a name outside "
                f"{sorted(_RESERVED_NAMES)}."
            )
        if name in out:
            raise ValueError(f"Duplicate galaxy bin name {name!r}.")
        if survey.Nz != grid.Nz:
            raise ValueError(
                f"GalaxySurvey {name!r} has Nz={survey.Nz}, expected grid.Nz={grid.Nz}."
            )
        out[name] = survey
    return out


def _resolve_per_bin_option(
    value: Any, bin_names: tuple[str, ...], opt_name: str
) -> dict[str, Any]:
    if isinstance(value, Mapping):
        keys = set(value.keys())
        expected = set(bin_names)
        if keys != expected:
            missing = sorted(expected - keys)
            extra = sorted(keys - expected)
            raise ValueError(
                f"Per-bin mapping for '{opt_name}' must match galaxy bins "
                f"{list(bin_names)}; missing={missing}, extra={extra}."
            )
        return {b: value[b] for b in bin_names}
    return {b: value for b in bin_names}


def _resolve_color_correction_init(
    color_correction: str | ArrayLike | None,
    n_nu: int,
    nu_eff_ghz: tuple[float, ...] | None,
) -> tuple[Array | None, str | list[float] | None]:
    if color_correction is None:
        return None, None
    if isinstance(color_correction, str):
        if color_correction != "planck":
            raise ValueError(
                f"color_correction string must be 'planck', got {color_correction!r}."
            )
        if nu_eff_ghz is None:
            raise ValueError(
                "color_correction='planck' requires cib_sed_provider.nu_eff_ghz to be set."
            )
        return planck_color_corrections(nu_eff_ghz), "planck"
    arr = jnp.asarray(color_correction, dtype=jnp.float64)
    if arr.shape != (n_nu,):
        raise ValueError(f"color_correction must have shape ({n_nu},), got {arr.shape}.")
    arr_np = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr_np)) or np.any(arr_np <= 0.0):
        raise ValueError("color_correction entries must be finite and strictly positive (> 0).")
    return arr, [float(v) for v in arr_np]


def _resolve_k_star_init(
    grid: CosmologyGrid,
    one_halo_damping: bool | ArrayLike,
) -> tuple[Array | bool, bool | float | list[Any]]:
    if isinstance(one_halo_damping, (bool, np.bool_)):
        flag = bool(one_halo_damping)
        if flag:
            return hmcode2020_kstar(grid, use_cb=True), True
        return False, False
    if one_halo_damping is None:
        raise TypeError(
            "one_halo_damping must be a bool or non-negative numeric k_star, got None."
        )
    if isinstance(one_halo_damping, (int, float)):
        val = float(one_halo_damping)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"one_halo_damping k_star must be finite and >= 0, got {one_halo_damping!r}."
            )
        return jnp.asarray(val, dtype=jnp.float64), val
    raw = jnp.asarray(one_halo_damping)
    if jnp.issubdtype(raw.dtype, jnp.bool_):
        raise TypeError("one_halo_damping boolean must be a Python bool, not an array/tracer.")
    arr = raw.astype(jnp.float64)
    if arr.ndim != 0 and arr.shape != (grid.Nz,) and arr.shape != (grid.Nk, grid.Nz):
        raise ValueError(
            f"one_halo_damping k_star must be scalar, ({grid.Nz},), or "
            f"({grid.Nk}, {grid.Nz}); got shape {arr.shape}."
        )
    arr_np = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr_np)) or np.any(arr_np < 0.0):
        raise ValueError("one_halo_damping k_star must be finite and >= 0.")
    cfg_val: float | list[Any] = float(arr_np) if arr.ndim == 0 else arr_np.tolist()
    return arr, cfg_val


def _scale_angular_spectrum(
    spec: AngularPowerSpectrum,
    scale: Array,
    bad_mask: Array,
    *,
    tracer_a: str,
    tracer_b: str,
) -> AngularPowerSpectrum:
    """Scale a cached cosmology-only :class:`AngularPowerSpectrum` dynamically."""
    def _sc(arr: Array) -> Array:
        return jnp.where(bad_mask, jnp.nan, scale * arr)

    return AngularPowerSpectrum(
        ell=spec.ell,
        cl_1h=_sc(spec.cl_1h),
        cl_2h=_sc(spec.cl_2h),
        cl_clust=_sc(spec.cl_clust),
        cl_shot=_sc(spec.cl_shot),
        cl_tot=_sc(spec.cl_tot),
        tracer_a=tracer_a,
        tracer_b=tracer_b,
        is_auto=spec.is_auto,
        units=spec.units,
        cib_units=spec.cib_units,
        limber_offset=spec.limber_offset,
        interp_mode=spec.interp_mode,
        oob_policy=spec.oob_policy,
        color_corrected=spec.color_corrected,
        color_correct_shot_noise=spec.color_correct_shot_noise,
        decomposition=spec.decomposition,
        projection=spec.projection,
        n_channels_a=spec.n_channels_a,
        n_channels_b=spec.n_channels_b,
        squeezed=spec.squeezed,
        n_ch_dims=spec.n_ch_dims,
    )


def _sum_angular_spectra(
    spectra: Sequence[AngularPowerSpectrum],
    *,
    tracer_a: str,
    tracer_b: str,
    is_auto: bool,
    decomposition: str,
) -> AngularPowerSpectrum:
    """Sum compatible zero-shot-noise ``sr`` :class:`AngularPowerSpectrum` terms."""
    base = spectra[0]
    cl_1h = base.cl_1h
    cl_2h = base.cl_2h
    cl_clust = base.cl_clust
    cl_shot = base.cl_shot
    for s in spectra[1:]:
        cl_1h = cl_1h + s.cl_1h
        cl_2h = cl_2h + s.cl_2h
        cl_clust = cl_clust + s.cl_clust
        cl_shot = cl_shot + s.cl_shot
    cl_tot = cl_clust + cl_shot
    return AngularPowerSpectrum(
        ell=base.ell,
        cl_1h=cl_1h,
        cl_2h=cl_2h,
        cl_clust=cl_clust,
        cl_shot=cl_shot,
        cl_tot=cl_tot,
        tracer_a=tracer_a,
        tracer_b=tracer_b,
        is_auto=is_auto,
        units=base.units,
        cib_units=base.cib_units,
        limber_offset=base.limber_offset,
        interp_mode=base.interp_mode,
        oob_policy=base.oob_policy,
        color_corrected=base.color_corrected,
        color_correct_shot_noise=base.color_correct_shot_noise,
        decomposition=decomposition,
        projection=base.projection,
        n_channels_a=base.n_channels_a,
        n_channels_b=base.n_channels_b,
        squeezed=base.squeezed,
        n_ch_dims=base.n_ch_dims,
    )


def _make_serializable_option(val: Any) -> Any:
    if isinstance(val, (bool, int, float, str)) or val is None:
        return val
    if isinstance(val, Mapping):
        return {str(k): _make_serializable_option(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_make_serializable_option(v) for v in val]
    return val


class HaloModel:
    """High-level pure-JAX differentiable halo-model forward theory engine.

    Centralizes Phase-1 cosmology/halo/Limber caching, multi-tomographic-bin
    sharing, unified 2-level dot-namespaced parameter metadata (:attr:`spec`),
    differentiable :meth:`predict` / :meth:`predict_vector` methods, and
    YAML/JSON config serialization.

    Note:
        - Off-diagonal CIB shot-noise parameters (``cib.sn_II_<i>x<j>``) are
          unconstrained; callers/priors are responsible for keeping the shot-noise
          matrix physically positive semidefinite (PSD).
        - Cross-bin galaxy shot noise (``gg_cross``) is fixed at ``0.0`` (exact
          for disjoint redshift bins; not suitable for overlapping photo-z bins).
        - ``default_probes`` omits ``kappakappa`` and ``gg_cross`` whenever
          galaxies or CIB are active; request them explicitly via ``probes=``.

    Attributes:
        grid: Immutable :class:`CosmologyGrid`.
        structure: Precomputed cosmology-only :class:`HaloStructure`.
        limber_weights: Precomputed :class:`LimberWeights`.
        spec: Unified self-describing :class:`ModelSpec` for all parameters.
        galaxy_bins: Ordered tuple of galaxy tomographic bin names.
        has_cib: Whether CIB channels are active.
        has_cmb_lensing: Whether CMB lensing convergence ``kappa`` is active.
        cib_nu_eff_ghz: Tuple of CIB channel frequencies [``GHz``] or ``None``.
        cib_n_bands: Number of CIB channels (``0`` if CIB disabled).
    """

    def __init__(
        self,
        cosmology: Any,
        ell: ArrayLike,
        *,
        galaxy_surveys: GalaxySurvey | Sequence[GalaxySurvey] | Mapping[str, GalaxySurvey] | None = None,
        cib_sed_provider: BandpassSet | TabulatedSED | Any | None = None,
        include_cmb_lensing: bool = False,
        chi_star: ArrayLike | None = None,
        structure: HaloStructure | None = None,
        # Galaxy options (uniform or per-bin Mapping[str, ...])
        hod: str | HODObject | Mapping[str, str | HODObject] = "DESI-ELG",
        gal_profile: str | Mapping[str, str] = "mixed",
        strict_conformity: bool | None | Mapping[str, bool | None] = None,
        allow_negative_alpha: bool = False,
        normalize_to_dndz: bool | None = None,
        include_magnification: bool = True,
        shared_galaxy_params: bool | Sequence[str] = False,
        # CIB options
        cib_sfr: str = "M21",
        cib_sed: str | None = None,
        cib_ncen_ir: str | HODObject | None = None,
        cib_profile: str = "nfw",
        cib_evolve_z: bool = True,
        cib_f_sub: float = DEFAULT_FSUB,
        cib_Nm_sub: int = DEFAULT_NM_SUB,
        cib_log10_m_min: float = DEFAULT_LOG10_M_MIN,
        cib_use_exact_Ez: bool = True,
        cib_kennicutt_k: float = KENNICUTT_K,
        color_correction: str | ArrayLike | None = None,
        color_correct_shot_noise: bool = True,
        cib_units: str = "Jy/sr",
        # Halo / 3D / Limber options
        matter_model: str = "halofit",
        halo_convention: str = "canonical",
        mass_def: str | MassDefinition = "200m",
        use_cb: bool = True,
        hmalpha: float = DEFAULT_HMALPHA,
        one_halo_damping: bool | ArrayLike = True,
        include_cross_cen_cen: bool = False,
        limber_offset: float = DEFAULT_LIMBER_OFFSET,
        interp_mode: str = "log_log",
        oob_policy: str = "zero",
        default_probes: Sequence[str | tuple[str, str]] | None = None,
        # Parameter overrides
        fixed_params: Mapping[str, float] | Sequence[str] | None = None,
        free_params: Sequence[str] | None = None,
        param_defaults: Mapping[str, float] | None = None,
        param_bounds: Mapping[str, tuple[float, float]] | None = None,
        # Optional custom registries
        hod_registry: ModelRegistry[HODObject] = HOD_REGISTRY,
        profile_registry: ModelRegistry[ProfileFn] = HALO_PROFILE_REGISTRY,
        sfr_registry: ModelRegistry[SFRModelFn] = SFR_REGISTRY,
        sed_registry: ModelRegistry[SEDModelFn] = SED_REGISTRY,
        ncen_ir_registry: ModelRegistry[NCenIRModelFn] = NCEN_IR_REGISTRY,
    ) -> None:
        self.grid: CosmologyGrid = _as_grid(cosmology)
        self.has_cmb_lensing: bool = _check_bool(include_cmb_lensing, "include_cmb_lensing")
        self.allow_negative_alpha: bool = _check_bool(allow_negative_alpha, "allow_negative_alpha")
        self.include_magnification: bool = _check_bool(include_magnification, "include_magnification")
        self.include_cross_cen_cen: bool = _check_bool(include_cross_cen_cen, "include_cross_cen_cen")
        self.use_cb: bool = _check_bool(use_cb, "use_cb")
        self.cib_evolve_z: bool = _check_bool(cib_evolve_z, "cib_evolve_z")
        self.cib_use_exact_Ez: bool = _check_bool(cib_use_exact_Ez, "cib_use_exact_Ez")
        self.color_correct_shot_noise: bool = _check_bool(
            color_correct_shot_noise, "color_correct_shot_noise"
        )
        if normalize_to_dndz is not None:
            _check_bool(normalize_to_dndz, "normalize_to_dndz")
        self.normalize_to_dndz: bool | None = normalize_to_dndz

        if matter_model not in VALID_MATTER_MODELS:
            raise ValueError(
                f"matter_model must be one of {VALID_MATTER_MODELS}, got {matter_model!r}."
            )
        if interp_mode not in VALID_INTERP_MODES:
            raise ValueError(
                f"interp_mode must be one of {VALID_INTERP_MODES}, got {interp_mode!r}."
            )
        if oob_policy not in VALID_OOB_POLICIES:
            raise ValueError(
                f"oob_policy must be one of {VALID_OOB_POLICIES}, got {oob_policy!r}."
            )
        if cib_units not in VALID_CIB_UNITS:
            raise ValueError(
                f"cib_units must be one of {VALID_CIB_UNITS}, got {cib_units!r}."
            )
        if isinstance(hmalpha, bool) or not math.isfinite(float(hmalpha)) or float(hmalpha) <= 0.0:
            raise ValueError(f"hmalpha must be finite and strictly positive (> 0), got {hmalpha!r}.")

        self.matter_model: str = matter_model
        self.halo_convention: str = halo_convention
        self.mass_def: str = parse_mass_def(mass_def).name
        if self.mass_def != "200m":
            warnings.warn(
                f"HaloModel constructed with mass_def={self.mass_def!r}, while "
                "CosmologyGrid.hmf_grid does not record its overdensity definition "
                "and defaults to '200m'. Ensure grid.hmf_grid was recomputed on "
                f"{self.mass_def!r} (e.g., via Cosmology(hmf_delta_h=..., "
                "hmf_delta_wrt=...) or tinker08_hmf) for like-for-like 1h/2h/"
                "number-density integrals.",
                UserWarning,
                stacklevel=2,
            )
        self.hmalpha_default: float = float(hmalpha)
        self.limber_offset: float = float(limber_offset)
        self.interp_mode: str = interp_mode
        self.oob_policy: str = oob_policy
        self.cib_units: str = cib_units
        self.chi_star: ArrayLike | None = chi_star

        self.hod_registry = hod_registry
        self.profile_registry = profile_registry
        self.sfr_registry = sfr_registry
        self.sed_registry = sed_registry
        self.ncen_ir_registry = ncen_ir_registry

        # Validate galaxy surveys and ensure at least one active tracer exists.
        surveys = _normalize_galaxy_surveys(galaxy_surveys, self.grid)
        self.galaxy_bins: tuple[str, ...] = tuple(surveys.keys())
        self.has_cib: bool = cib_sed_provider is not None
        if not self.galaxy_bins and not self.has_cib and not self.has_cmb_lensing:
            raise ValueError(
                "HaloModel requires at least one active tracer: provide "
                "galaxy_surveys, cib_sed_provider, or include_cmb_lensing=True."
            )

        # Store raw construction inputs for with_ell / with_cosmology helpers.
        self._raw_surveys = surveys
        self._raw_hod = hod
        self._raw_gal_profile = gal_profile
        self._raw_strict_conformity = strict_conformity
        self._raw_shared_galaxy_params = shared_galaxy_params
        self._raw_color_correction = color_correction
        self._raw_one_halo_damping = one_halo_damping
        self._raw_fixed_params = fixed_params
        self._raw_free_params = free_params
        self._raw_param_defaults = param_defaults
        self._raw_param_bounds = param_bounds

        # Validate or compute cosmology-only HaloStructure once.
        if structure is None:
            self.structure: HaloStructure = compute_halo_structure(
                self.grid,
                mass_def=self.mass_def,
                halo_convention=self.halo_convention,
                use_cb=self.use_cb,
            )
        else:
            if not isinstance(structure, HaloStructure):
                raise TypeError(
                    f"structure must be a HaloStructure, got {type(structure).__name__}."
                )
            if structure.b_h.shape != (self.grid.NMh, self.grid.Nz):
                raise ValueError(
                    f"HaloStructure.b_h shape {structure.b_h.shape} does not match "
                    f"grid {(self.grid.NMh, self.grid.Nz)}."
                )
            if structure.use_cb != self.use_cb:
                raise ValueError(
                    f"structure.use_cb={structure.use_cb} does not match "
                    f"use_cb={self.use_cb}."
                )
            if structure.halo_convention != self.halo_convention:
                raise ValueError(
                    f"structure.halo_convention={structure.halo_convention!r} does not "
                    f"match halo_convention={self.halo_convention!r}."
                )
            if structure.mass_def != self.mass_def:
                raise ValueError(
                    f"structure.mass_def={structure.mass_def!r} does not match "
                    f"mass_def={self.mass_def!r}."
                )
            self.structure = structure

        # Precompute Limber weights and Mead+2021 §4.3 k_*(z) once.
        self.limber_weights: LimberWeights = precompute_limber_weights(
            self.grid,
            ell,
            limber_offset=self.limber_offset,
            interp_mode=self.interp_mode,
        )
        self.ell: Array = self.limber_weights.ell
        self._k_star, self._one_halo_damping_cfg = _resolve_k_star_init(
            self.grid, one_halo_damping
        )

        # Resolve galaxy per-bin HOD & profile specifications.
        hod_map = _resolve_per_bin_option(hod, self.galaxy_bins, "hod")
        prof_map = _resolve_per_bin_option(gal_profile, self.galaxy_bins, "gal_profile")
        conf_map = _resolve_per_bin_option(
            strict_conformity, self.galaxy_bins, "strict_conformity"
        )
        resolved_hods: dict[str, tuple[str, HODObject]] = {}
        for b in self.galaxy_bins:
            h_in = hod_map[b]
            if isinstance(h_in, str):
                h_obj = self.hod_registry.get(h_in)
                reg_spec = self.hod_registry.get_spec(h_in)
                if reg_spec != h_obj.spec:
                    raise ValueError(
                        f"Registry spec mismatch for HOD '{h_in}'."
                    )
                resolved_hods[b] = (h_in, h_obj)
            elif isinstance(h_in, HODObject):
                resolved_hods[b] = (h_in.name, h_in)
            else:
                raise TypeError(
                    f"hod for bin {b!r} must be a str or HODObject, got {type(h_in).__name__}."
                )
            p_name = prof_map[b]
            if not isinstance(p_name, str):
                raise TypeError(
                    f"gal_profile for bin {b!r} must be a registered profile name string, "
                    f"got {type(p_name).__name__}."
                )
            self.profile_registry.get(p_name)  # fail fast on unknown profile
            c_val = conf_map[b]
            if c_val is not None and not isinstance(c_val, bool):
                raise TypeError(
                    f"strict_conformity for bin {b!r} must be bool or None, got {c_val!r}."
                )

        # Resolve CIB configuration.
        self.cib_sed_provider = cib_sed_provider
        self.cib_sfr: str = cib_sfr
        self.cib_profile: str = cib_profile
        self.cib_ncen_ir: str | HODObject | None = cib_ncen_ir
        self.cib_f_sub: float = float(cib_f_sub)
        self.cib_Nm_sub: int = int(cib_Nm_sub)
        self.cib_log10_m_min: float = float(cib_log10_m_min)
        self.cib_kennicutt_k: float = float(cib_kennicutt_k)
        self.cib_sed: str | None = None
        self.cib_nu_eff_ghz: tuple[float, ...] | None = None
        self.cib_n_bands: int = 0
        self._cib_band_labels: tuple[str, ...] = ()
        self._cib_sn_II_keys: tuple[str, ...] = ()
        self._color_correction_resolved: Array | None = None
        self._color_correction_cfg: str | list[float] | None = None
        self._cib_ncen_ir_spec: ModelSpec | None = None

        if self.has_cib:
            if cib_sed is None:
                if isinstance(cib_sed_provider, BandpassSet):
                    self.cib_sed = "Y23"
                elif isinstance(cib_sed_provider, TabulatedSED):
                    self.cib_sed = "M21"
                else:
                    raise ValueError(
                        "cib_sed must be specified explicitly when cib_sed_provider is "
                        f"neither BandpassSet nor TabulatedSED (got {type(cib_sed_provider).__name__})."
                    )
            else:
                if not isinstance(cib_sed, str):
                    raise TypeError(f"cib_sed must be a str or None, got {type(cib_sed).__name__}.")
                self.cib_sed = cib_sed
            # Fail fast on unregistered CIB models.
            self.sfr_registry.get(self.cib_sfr)
            self.sed_registry.get(self.cib_sed)
            self.profile_registry.get(self.cib_profile)
            if self.cib_ncen_ir is not None:
                if isinstance(self.cib_ncen_ir, str):
                    self._cib_ncen_ir_spec = self.ncen_ir_registry.get_spec(self.cib_ncen_ir)
                elif isinstance(self.cib_ncen_ir, HODObject):
                    self._cib_ncen_ir_spec = self.cib_ncen_ir.spec
                    warnings.warn(
                        f"cib_ncen_ir passed as HODObject {self.cib_ncen_ir.name!r}; "
                        "satellite parameters in cib_ir.* have zero gradient (only "
                        "ncen is used by CIB emissivity). Prefer central-only string "
                        "names from ncen_ir_registry (e.g., 'Zheng05', 'DESI-ELG').",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    raise TypeError(
                        "cib_ncen_ir must be a registered name string, HODObject, or None; "
                        f"got {type(self.cib_ncen_ir).__name__}."
                    )

            raw_nu_eff = getattr(cib_sed_provider, "nu_eff_ghz", None)
            if raw_nu_eff is not None:
                self.cib_nu_eff_ghz = tuple(float(f) for f in raw_nu_eff)
                self.cib_n_bands = len(self.cib_nu_eff_ghz)
                labels = tuple(_format_freq_label(f) for f in self.cib_nu_eff_ghz)
                if len(set(labels)) != len(labels):
                    raise ValueError(
                        f"Duplicate formatted CIB frequency labels {labels} from {self.cib_nu_eff_ghz}."
                    )
                self._cib_band_labels = labels
            elif hasattr(cib_sed_provider, "n_bands"):
                self.cib_n_bands = int(cib_sed_provider.n_bands)
                if self.cib_n_bands < 1:
                    raise ValueError("cib_sed_provider.n_bands must be >= 1.")
                self._cib_band_labels = tuple(f"b{i}" for i in range(self.cib_n_bands))
            else:
                raise ValueError(
                    "cib_sed_provider must expose 'nu_eff_ghz' or 'n_bands'."
                )
            self._cib_sn_II_keys = tuple(
                f"cib.sn_II_{self._cib_band_labels[i]}x{self._cib_band_labels[j]}"
                for i in range(self.cib_n_bands)
                for j in range(i, self.cib_n_bands)
            )
            self._color_correction_resolved, self._color_correction_cfg = (
                _resolve_color_correction_init(
                    color_correction, self.cib_n_bands, self.cib_nu_eff_ghz
                )
            )
        elif color_correction is not None:
            raise ValueError("color_correction was provided, but cib_sed_provider is None.")

        # Precompute default NFW profile once (only cache for components if registry entry is builtin).
        self._nfw_cache_ok: bool = (
            "nfw" in self.profile_registry
            and self.profile_registry.get("nfw") is nfw_profile
        )
        any_mag = self.include_magnification and any(
            surveys[b].has_magnification for b in self.galaxy_bins
        )
        need_matter = any_mag or self.has_cmb_lensing
        need_nfw = (
            (
                self._nfw_cache_ok
                and (
                    any(prof_map[b] == "nfw" for b in self.galaxy_bins)
                    or (self.has_cib and self.cib_profile == "nfw")
                )
            )
            or (need_matter and self.matter_model == "halo_model")
        )
        self._u_nfw_default: Array | None = (
            nfw_profile(self.grid, self.structure) if need_nfw else None
        )

        # Precompute shared total-matter kernel & CMB lensing tracer once.
        self._matter_kernel: TracerHaloKernel | None = None
        self._cmb_lensing_tracer: CMBLensingTracer | None = None
        self._cl_kappakappa_cached: AngularPowerSpectrum | None = None
        if self.has_cmb_lensing:
            self._cmb_lensing_tracer = CMBLensingTracer.from_grid(
                self.grid,
                structure=self.structure if self.matter_model == "halo_model" else None,
                chi_star=self.chi_star,
                matter_model=self.matter_model,
                u_m=self._u_nfw_default if self.matter_model == "halo_model" else None,
                name="kappa",
            )
            self._matter_kernel = self._cmb_lensing_tracer.halo_kernel
            if self.matter_model == "halofit":
                self._cl_kappakappa_cached = angular_power_spectrum(
                    self.grid,
                    self._cmb_lensing_tracer,
                    weights=self.limber_weights,
                    hmalpha=self.hmalpha_default,
                    is_auto=True,
                    one_halo_damping=self._k_star,
                    oob_policy=self.oob_policy,
                    squeeze=True,
                )
        elif need_matter:
            dummy_mu = MagnificationTracer.from_window(
                self.grid,
                jnp.zeros((self.grid.Nz,), dtype=jnp.float64),
                structure=self.structure if self.matter_model == "halo_model" else None,
                matter_model=self.matter_model,
                u_m=self._u_nfw_default if self.matter_model == "halo_model" else None,
                name="_matter_ref",
            )
            self._matter_kernel = dummy_mu.halo_kernel

        # Precompute per-bin galaxy & magnification caches (exact algebraic scaling for alpha).
        bin_caches: dict[str, _GalaxyBinCache] = {}
        for b in self.galaxy_bins:
            s = surveys[b]
            survey_no_mag = GalaxySurvey(
                pz=s.pz,
                mag_alpha=None,
                dndz_per_deg2=s.dndz_per_deg2,
                Ntot_deg2=s.Ntot_deg2,
                name=b,
            )
            has_mag = self.include_magnification and s.has_magnification
            scalar_alpha: float | None = None
            w_mu_unit: Array | None = None
            w_mu_fixed: Array | None = None
            mu_tr_fixed: MagnificationTracer | None = None
            cl_mumu_unit: AngularPowerSpectrum | None = None
            cl_mumu_fixed: AngularPowerSpectrum | None = None
            cl_muk_unit: AngularPowerSpectrum | None = None
            cl_muk_fixed: AngularPowerSpectrum | None = None

            if has_mag:
                assert s.mag_alpha is not None and self._matter_kernel is not None
                alpha_np = np.asarray(s.mag_alpha, dtype=np.float64)
                is_const = bool(np.allclose(alpha_np, alpha_np[0], rtol=1e-12, atol=1e-12))
                if is_const:
                    scalar_alpha = float(alpha_np[0])
                    w_mu_unit = magnification_window(
                        self.grid, s.pz, mag_alpha=2.0, normalize=False
                    )
                    if self.matter_model == "halofit":
                        mu_unit = MagnificationTracer(
                            W_mu=w_mu_unit,
                            halo_kernel=self._matter_kernel,
                            matter_model=self.matter_model,
                            use_cb=False,
                            use_little_h=self.grid.use_little_h,
                            name=f"{b}_mu",
                        )
                        cl_mumu_unit = angular_power_spectrum(
                            self.grid,
                            mu_unit,
                            weights=self.limber_weights,
                            hmalpha=self.hmalpha_default,
                            is_auto=True,
                            one_halo_damping=self._k_star,
                            oob_policy=self.oob_policy,
                            squeeze=False,
                        )
                        if self._cmb_lensing_tracer is not None:
                            cl_muk_unit = angular_power_spectrum(
                                self.grid,
                                mu_unit,
                                self._cmb_lensing_tracer,
                                weights=self.limber_weights,
                                hmalpha=self.hmalpha_default,
                                is_auto=False,
                                one_halo_damping=self._k_star,
                                oob_policy=self.oob_policy,
                                squeeze=True,
                            )
                else:
                    w_mu_fixed = magnification_window(
                        self.grid, s.pz, mag_alpha=s.mag_alpha, normalize=False
                    )
                    mu_tr_fixed = MagnificationTracer(
                        W_mu=w_mu_fixed,
                        halo_kernel=self._matter_kernel,
                        matter_model=self.matter_model,
                        use_cb=False,
                        use_little_h=self.grid.use_little_h,
                        name=f"{b}_mu",
                    )
                    if self.matter_model == "halofit":
                        cl_mumu_fixed = angular_power_spectrum(
                            self.grid,
                            mu_tr_fixed,
                            weights=self.limber_weights,
                            hmalpha=self.hmalpha_default,
                            is_auto=True,
                            one_halo_damping=self._k_star,
                            oob_policy=self.oob_policy,
                            squeeze=False,
                        )
                        if self._cmb_lensing_tracer is not None:
                            cl_muk_fixed = angular_power_spectrum(
                                self.grid,
                                mu_tr_fixed,
                                self._cmb_lensing_tracer,
                                weights=self.limber_weights,
                                hmalpha=self.hmalpha_default,
                                is_auto=False,
                                one_halo_damping=self._k_star,
                                oob_policy=self.oob_policy,
                                squeeze=True,
                            )

            hod_key, hod_obj = resolved_hods[b]
            bin_caches[b] = _GalaxyBinCache(
                name=b,
                survey_no_mag=survey_no_mag,
                hod_key=hod_key,
                hod_obj=hod_obj,
                profile_name=prof_map[b],
                strict_conformity=conf_map[b],
                has_mag=has_mag,
                scalar_mag_alpha=scalar_alpha,
                w_mu_unit=w_mu_unit,
                w_mu_fixed=w_mu_fixed,
                mu_tr_fixed=mu_tr_fixed,
                cl_mumu_unit=cl_mumu_unit,
                cl_mumu_fixed=cl_mumu_fixed,
                cl_mukappa_unit=cl_muk_unit,
                cl_mukappa_fixed=cl_muk_fixed,
            )
        self._bin_caches: dict[str, _GalaxyBinCache] = bin_caches

        # Resolve shared galaxy parameters.
        self._shared_gal_names: frozenset[str] = self._resolve_shared_galaxy_names(
            shared_galaxy_params
        )
        self._shared_all_hod_and_prof: bool = False
        if self.galaxy_bins:
            b0 = self._bin_caches[self.galaxy_bins[0]]
            all_hod_prof = set(b0.hod_obj.spec.required_params) | set(
                self.profile_registry.get_spec(b0.profile_name).required_params
            )
            self._shared_all_hod_and_prof = (
                self._shared_gal_names == all_hod_prof
                and all(
                    self._bin_caches[b].hod_obj.spec == b0.hod_obj.spec
                    and self._bin_caches[b].profile_name == b0.profile_name
                    and self._bin_caches[b].strict_conformity == b0.strict_conformity
                    and self._bin_caches[b].hod_obj is b0.hod_obj
                    for b in self.galaxy_bins
                )
            )

        # Build unified self-describing ModelSpec with degeneracy guards.
        self.spec: ModelSpec = self._build_model_spec(
            fixed_params=fixed_params,
            free_params=free_params,
            param_defaults=param_defaults,
            param_bounds=param_bounds,
        )
        self._defaults_cache: dict[str, float] = self.spec.defaults()

        # Resolve default probe list.
        self.default_probes: tuple[tuple[str, str], ...] = self.resolve_probes(default_probes)

    def _resolve_shared_galaxy_names(
        self, shared_galaxy_params: bool | Sequence[str]
    ) -> frozenset[str]:
        if isinstance(shared_galaxy_params, bool):
            if not shared_galaxy_params:
                return frozenset()
            if not self.galaxy_bins:
                raise ValueError(
                    "shared_galaxy_params=True requires at least one galaxy survey bin."
                )
            b0 = self._bin_caches[self.galaxy_bins[0]]
            p0_spec = self.profile_registry.get_spec(b0.profile_name)
            for b in self.galaxy_bins[1:]:
                bc = self._bin_caches[b]
                if bc.hod_obj.spec != b0.hod_obj.spec:
                    raise ValueError(
                        "shared_galaxy_params=True requires all galaxy bins to share "
                        f"the same HOD spec; bin '{b}' differs from '{b0.name}'."
                    )
                if self.profile_registry.get_spec(bc.profile_name) != p0_spec:
                    raise ValueError(
                        "shared_galaxy_params=True requires all galaxy bins to share "
                        f"the same profile spec; bin '{b}' differs from '{b0.name}'."
                    )
            overlap = set(b0.hod_obj.spec.required_params) & set(p0_spec.required_params)
            if overlap:
                raise ValueError(
                    f"HOD and profile parameter name collision in shared_galaxy_params: "
                    f"{sorted(overlap)}."
                )
            return frozenset(
                set(b0.hod_obj.spec.required_params) | set(p0_spec.required_params)
            )

        if isinstance(shared_galaxy_params, Sequence) and not isinstance(
            shared_galaxy_params, (str, bytes)
        ):
            names = frozenset(str(x) for x in shared_galaxy_params)
            if not names:
                return frozenset()
            if not self.galaxy_bins:
                raise ValueError(
                    "shared_galaxy_params requires at least one galaxy survey bin."
                )
            for pname in sorted(names):
                ref_units: str | None = None
                for b in self.galaxy_bins:
                    bc = self._bin_caches[b]
                    h_map = bc.hod_obj.spec.param_map
                    p_map = self.profile_registry.get_spec(bc.profile_name).param_map
                    in_h = pname in h_map
                    in_p = pname in p_map
                    if in_h and in_p:
                        raise ValueError(
                            f"Shared parameter {pname!r} appears in both HOD and "
                            f"profile specs of bin {b!r}."
                        )
                    if not in_h and not in_p:
                        raise ValueError(
                            f"Shared parameter {pname!r} not found in HOD or profile "
                            f"spec of bin {b!r}."
                        )
                    ps = h_map[pname] if in_h else p_map[pname]
                    if ref_units is None:
                        ref_units = ps.units
                    elif ps.units != ref_units:
                        raise ValueError(
                            f"Shared parameter {pname!r} has mismatched units across bins: "
                            f"{ref_units!r} vs {ps.units!r}."
                        )
            return names

        raise TypeError(
            "shared_galaxy_params must be a bool or sequence of parameter names, "
            f"got {type(shared_galaxy_params).__name__}."
        )

    def _build_model_spec(
        self,
        *,
        fixed_params: Mapping[str, float] | Sequence[str] | None,
        free_params: Sequence[str] | None,
        param_defaults: Mapping[str, float] | None,
        param_bounds: Mapping[str, tuple[float, float]] | None,
    ) -> ModelSpec:
        params: list[ParamSpec] = []
        seen: set[str] = set()

        def _add(ps: ParamSpec) -> None:
            if ps.name in seen:
                raise ValueError(f"Duplicate parameter name in HaloModel spec: {ps.name!r}.")
            seen.add(ps.name)
            params.append(ps)

        # 1. Shared galaxy HOD/profile parameters under gal.<param>
        if self._shared_gal_names and self.galaxy_bins:
            b0 = self._bin_caches[self.galaxy_bins[0]]
            p0_spec = self.profile_registry.get_spec(b0.profile_name)
            for p in b0.hod_obj.spec.params:
                if p.name in self._shared_gal_names:
                    _add(
                        ParamSpec(
                            name=f"gal.{p.name}",
                            default=p.default,
                            bounds=p.bounds,
                            units=p.units,
                            description=f"[shared] {p.description}",
                            fixed=p.fixed,
                        )
                    )
            for p in p0_spec.params:
                if p.name in self._shared_gal_names:
                    _add(
                        ParamSpec(
                            name=f"gal.{p.name}",
                            default=p.default,
                            bounds=p.bounds,
                            units=p.units,
                            description=f"[shared] {p.description}",
                            fixed=p.fixed,
                        )
                    )

        # 2. Per-bin galaxy parameters under <bin>.<param>
        for b in self.galaxy_bins:
            bc = self._bin_caches[b]
            p_spec = self.profile_registry.get_spec(bc.profile_name)
            for p in bc.hod_obj.spec.params:
                if p.name not in self._shared_gal_names:
                    _add(
                        ParamSpec(
                            name=f"{b}.{p.name}",
                            default=p.default,
                            bounds=p.bounds,
                            units=p.units,
                            description=f"[{b}] {p.description}",
                            fixed=p.fixed,
                        )
                    )
            for p in p_spec.params:
                if p.name not in self._shared_gal_names:
                    _add(
                        ParamSpec(
                            name=f"{b}.{p.name}",
                            default=p.default,
                            bounds=p.bounds,
                            units=p.units,
                            description=f"[{b}] {p.description}",
                            fixed=p.fixed,
                        )
                    )
            if bc.has_mag and bc.scalar_mag_alpha is not None:
                alpha0 = bc.scalar_mag_alpha
                lo = min(-5.0, alpha0 - 1.0)
                hi = max(10.0, alpha0 + 1.0)
                _add(
                    ParamSpec(
                        name=f"{b}.mag_alpha",
                        default=alpha0,
                        bounds=(lo, hi),
                        units="",
                        description=f"Flux-count magnification slope alpha for bin '{b}'.",
                        fixed=True,
                    )
                )
            _add(
                ParamSpec(
                    name=f"{b}.sn_gg",
                    default=0.0,
                    bounds=None,
                    units="sr",
                    description=f"Galaxy auto shot noise S_gg for bin '{b}' [sr].",
                    fixed=False,
                )
            )
            if self.has_cib:
                for lbl in self._cib_band_labels:
                    _add(
                        ParamSpec(
                            name=f"{b}.sn_gI_{lbl}",
                            default=0.0,
                            bounds=None,
                            units="Jy",
                            description=(
                                f"Galaxy-CIB cross shot noise S_gI ({b} x {lbl}) "
                                "in native Jy units."
                            ),
                            fixed=False,
                        )
                    )

        # 3. CIB parameters under cib.*, cib_ir.*, cib_prof.*
        if self.has_cib:
            assert self.cib_sed is not None
            sfr_spec = self.sfr_registry.get_spec(self.cib_sfr)
            sed_spec = self.sed_registry.get_spec(self.cib_sed)
            for p in sfr_spec.params:
                default = p.default
                fixed = p.fixed
                desc = p.description
                # Degeneracy guard: Y23 log10L0 absorbs eta_max identically.
                if self.cib_sed == "Y23" and p.name == "eta_max":
                    default = 1.0
                    fixed = True
                    desc = f"{desc} [fixed=1.0 under Y23 SED: exact log10L0 degeneracy]"
                if (
                    not self.cib_evolve_z
                    and self.cib_sfr in ("M21", "Y23")
                    and p.name in _ZEVOL_SFR_PARAMS
                ):
                    fixed = True
                _add(
                    ParamSpec(
                        name=f"cib.{p.name}",
                        default=default,
                        bounds=p.bounds,
                        units=p.units,
                        description=f"[CIB SFR] {desc}",
                        fixed=fixed,
                    )
                )
            for p in sed_spec.params:
                _add(
                    ParamSpec(
                        name=f"cib.{p.name}",
                        default=p.default,
                        bounds=p.bounds,
                        units=p.units,
                        description=f"[CIB SED] {p.description}",
                        fixed=p.fixed,
                    )
                )
            if self._cib_ncen_ir_spec is not None:
                for p in self._cib_ncen_ir_spec.params:
                    _add(
                        ParamSpec(
                            name=f"cib_ir.{p.name}",
                            default=p.default,
                            bounds=p.bounds,
                            units=p.units,
                            description=f"[CIB IR HOD] {p.description}",
                            fixed=p.fixed,
                        )
                    )
            cib_prof_spec = self.profile_registry.get_spec(self.cib_profile)
            for p in cib_prof_spec.params:
                _add(
                    ParamSpec(
                        name=f"cib_prof.{p.name}",
                        default=p.default,
                        bounds=p.bounds,
                        units=p.units,
                        description=f"[CIB profile] {p.description}",
                        fixed=p.fixed,
                    )
                )
            for i in range(self.cib_n_bands):
                for j in range(i, self.cib_n_bands):
                    li, lj = self._cib_band_labels[i], self._cib_band_labels[j]
                    _add(
                        ParamSpec(
                            name=f"cib.sn_II_{li}x{lj}",
                            default=0.0,
                            bounds=None,
                            units="Jy^2/sr",
                            description=(
                                f"CIB shot noise S_II ({li} x {lj}) in native Jy^2/sr units."
                            ),
                            fixed=False,
                        )
                    )

        # 4. Global 1h-2h transition smoothing exponent
        hm_lo = min(0.1, self.hmalpha_default)
        hm_hi = max(3.0, self.hmalpha_default)
        _add(
            ParamSpec(
                name="hmalpha",
                default=self.hmalpha_default,
                bounds=(hm_lo, hm_hi) if hm_lo < hm_hi else None,
                units="",
                description=(
                    f"1h-2h transition smoothing exponent (default {self.hmalpha_default:g})."
                ),
                fixed=True,
            )
        )

        # Apply user overrides cleanly.
        defaults_ov = dict(param_defaults) if param_defaults is not None else {}
        bounds_ov = dict(param_bounds) if param_bounds is not None else {}
        fixed_ov: dict[str, float | None] = {}
        if fixed_params is not None:
            if isinstance(fixed_params, Mapping):
                for k, v in fixed_params.items():
                    fixed_ov[str(k)] = float(v)
            elif isinstance(fixed_params, Sequence) and not isinstance(fixed_params, (str, bytes)):
                for k in fixed_params:
                    fixed_ov[str(k)] = None
            else:
                raise TypeError(
                    "fixed_params must be a Mapping, sequence of names, or None; "
                    f"got {type(fixed_params).__name__}."
                )
        free_set: set[str] = set()
        if free_params is not None:
            if isinstance(free_params, (str, bytes)) or not isinstance(free_params, Sequence):
                raise TypeError(
                    "free_params must be a sequence of parameter names or None; "
                    f"got {type(free_params).__name__}."
                )
            free_set = {str(k) for k in free_params}

        overlap = sorted(set(fixed_ov) & free_set)
        if overlap:
            raise ValueError(
                f"Parameter(s) cannot be in both fixed_params and free_params: {overlap}."
            )
        for label, keys in (
            ("param_defaults", set(defaults_ov)),
            ("param_bounds", set(bounds_ov)),
            ("fixed_params", set(fixed_ov)),
            ("free_params", free_set),
        ):
            unknown = sorted(keys - seen)
            if unknown:
                raise KeyError(
                    f"Unknown parameter(s) in {label}: {unknown}. "
                    f"Valid parameters: {sorted(seen)}."
                )

        updated: list[ParamSpec] = []
        for p in params:
            name = p.name
            default = p.default
            bounds = p.bounds
            fixed = p.fixed
            if name in defaults_ov:
                default = float(defaults_ov[name])
            if name in fixed_ov:
                fixed = True
                if fixed_ov[name] is not None:
                    default = float(fixed_ov[name])  # type: ignore[arg-type]
            if name in free_set:
                fixed = False
            if name in bounds_ov:
                b_pair = bounds_ov[name]
                if b_pair is not None:
                    if isinstance(b_pair, (str, bytes)) or len(b_pair) != 2:
                        raise ValueError(
                            f"Bounds for parameter '{name}' must be a (low, high) 2-tuple "
                            f"or None, got {b_pair!r}."
                        )
                    bounds = (float(b_pair[0]), float(b_pair[1]))
                else:
                    bounds = None
            elif bounds is not None and not (bounds[0] <= default <= bounds[1]):
                lo = min(bounds[0], default)
                hi = max(bounds[1], default)
                bounds = (lo, hi)
            updated.append(
                ParamSpec(
                    name=name,
                    default=default,
                    bounds=bounds,
                    units=p.units,
                    description=p.description,
                    fixed=fixed,
                )
            )
        return ModelSpec(
            name="HaloModel",
            params=tuple(updated),
            description=(
                f"HaloModel(bins={list(self.galaxy_bins)}, cib={self.has_cib}, "
                f"cmb_lensing={self.has_cmb_lensing}, matter_model={self.matter_model!r})"
            ),
        )

    # ------------------------------------------------------------------
    # Self-describing parameter metadata & flat-vector packing
    # ------------------------------------------------------------------

    @property
    def required_params(self) -> tuple[str, ...]:
        """Ordered tuple of all parameter names required by this model."""
        return self.spec.required_params

    @property
    def free_params(self) -> tuple[str, ...]:
        """Ordered tuple of free (non-fixed) parameter names."""
        return self.spec.free_params

    @property
    def fixed_params(self) -> tuple[str, ...]:
        """Ordered tuple of fixed parameter names."""
        return self.spec.fixed_params

    def defaults(self) -> dict[str, float]:
        """Return a fresh dict of default parameter values."""
        return self.spec.defaults()

    def bounds(self, include_fixed: bool = False) -> dict[str, tuple[float, float]]:
        """Return ``{name: (low, high)}`` for parameters with defined bounds."""
        return self.spec.bounds_dict(include_fixed=include_fixed)

    def to_vector(
        self,
        params: Mapping[str, Any],
        names: Sequence[str] | None = None,
    ) -> Array:
        """Pack named parameter dict into a 1D JAX ``float64`` vector."""
        return self.spec.to_vector(params, names=names)

    def from_vector(
        self,
        vector: ArrayLike,
        names: Sequence[str] | None = None,
        base: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Unpack a 1D JAX vector into a complete named parameter dict."""
        return self.spec.from_vector(
            jnp.asarray(vector, dtype=jnp.float64),
            names=names,
            base=self._defaults_cache if base is None else base,
        )

    # ------------------------------------------------------------------
    # Rebuild helpers (multi-ell / Phase-2 cosmology swap)
    # ------------------------------------------------------------------

    def with_ell(self, ell: ArrayLike) -> "HaloModel":
        """Return a new :class:`HaloModel` on a different ``ell`` grid."""
        return HaloModel(
            self.grid,
            ell,
            galaxy_surveys=self._raw_surveys if self.galaxy_bins else None,
            cib_sed_provider=self.cib_sed_provider,
            include_cmb_lensing=self.has_cmb_lensing,
            chi_star=self.chi_star,
            structure=self.structure,
            hod=self._raw_hod,
            gal_profile=self._raw_gal_profile,
            strict_conformity=self._raw_strict_conformity,
            allow_negative_alpha=self.allow_negative_alpha,
            normalize_to_dndz=self.normalize_to_dndz,
            include_magnification=self.include_magnification,
            shared_galaxy_params=self._raw_shared_galaxy_params,
            cib_sfr=self.cib_sfr,
            cib_sed=self.cib_sed,
            cib_ncen_ir=self.cib_ncen_ir,
            cib_profile=self.cib_profile,
            cib_evolve_z=self.cib_evolve_z,
            cib_f_sub=self.cib_f_sub,
            cib_Nm_sub=self.cib_Nm_sub,
            cib_log10_m_min=self.cib_log10_m_min,
            cib_use_exact_Ez=self.cib_use_exact_Ez,
            cib_kennicutt_k=self.cib_kennicutt_k,
            color_correction=self._raw_color_correction,
            color_correct_shot_noise=self.color_correct_shot_noise,
            cib_units=self.cib_units,
            matter_model=self.matter_model,
            halo_convention=self.halo_convention,
            mass_def=self.mass_def,
            use_cb=self.use_cb,
            hmalpha=self.hmalpha_default,
            one_halo_damping=self._raw_one_halo_damping,
            include_cross_cen_cen=self.include_cross_cen_cen,
            limber_offset=self.limber_offset,
            interp_mode=self.interp_mode,
            oob_policy=self.oob_policy,
            default_probes=self.default_probes,
            fixed_params=self._raw_fixed_params,
            free_params=self._raw_free_params,
            param_defaults=self._raw_param_defaults,
            param_bounds=self._raw_param_bounds,
            hod_registry=self.hod_registry,
            profile_registry=self.profile_registry,
            sfr_registry=self.sfr_registry,
            sed_registry=self.sed_registry,
            ncen_ir_registry=self.ncen_ir_registry,
        )

    def with_cosmology(
        self,
        cosmology: Any,
        *,
        structure: HaloStructure | None = None,
        chi_star: ArrayLike | None = None,
    ) -> "HaloModel":
        """Return a new :class:`HaloModel` rebuilt on a new cosmology grid.

        Re-derives ``chi_star`` from the new cosmology unless explicitly passed.
        When galaxy surveys are attached, verifies the new redshift grid matches
        ``self.grid.z`` so tabulated ``p(z)`` / ``dn/(dz ddeg^2)`` arrays cannot
        be silently misplaced.
        """
        new_grid = _as_grid(cosmology)
        if self.galaxy_bins and (
            new_grid.Nz != self.grid.Nz
            or not np.allclose(
                np.asarray(new_grid.z, dtype=np.float64),
                np.asarray(self.grid.z, dtype=np.float64),
                rtol=1e-12,
                atol=1e-15,
            )
        ):
            raise ValueError(
                "with_cosmology requires the new cosmology grid to share the same "
                "redshift grid z when galaxy_surveys are attached."
            )
        return HaloModel(
            new_grid,
            self.ell,
            galaxy_surveys=self._raw_surveys if self.galaxy_bins else None,
            cib_sed_provider=self.cib_sed_provider,
            include_cmb_lensing=self.has_cmb_lensing,
            chi_star=chi_star,
            structure=structure,
            hod=self._raw_hod,
            gal_profile=self._raw_gal_profile,
            strict_conformity=self._raw_strict_conformity,
            allow_negative_alpha=self.allow_negative_alpha,
            normalize_to_dndz=self.normalize_to_dndz,
            include_magnification=self.include_magnification,
            shared_galaxy_params=self._raw_shared_galaxy_params,
            cib_sfr=self.cib_sfr,
            cib_sed=self.cib_sed,
            cib_ncen_ir=self.cib_ncen_ir,
            cib_profile=self.cib_profile,
            cib_evolve_z=self.cib_evolve_z,
            cib_f_sub=self.cib_f_sub,
            cib_Nm_sub=self.cib_Nm_sub,
            cib_log10_m_min=self.cib_log10_m_min,
            cib_use_exact_Ez=self.cib_use_exact_Ez,
            cib_kennicutt_k=self.cib_kennicutt_k,
            color_correction=self._raw_color_correction,
            color_correct_shot_noise=self.color_correct_shot_noise,
            cib_units=self.cib_units,
            matter_model=self.matter_model,
            halo_convention=self.halo_convention,
            mass_def=self.mass_def,
            use_cb=self.use_cb,
            hmalpha=self.hmalpha_default,
            one_halo_damping=self._raw_one_halo_damping,
            include_cross_cen_cen=self.include_cross_cen_cen,
            limber_offset=self.limber_offset,
            interp_mode=self.interp_mode,
            oob_policy=self.oob_policy,
            default_probes=self.default_probes,
            fixed_params=self._raw_fixed_params,
            free_params=self._raw_free_params,
            param_defaults=self._raw_param_defaults,
            param_bounds=self._raw_param_bounds,
            hod_registry=self.hod_registry,
            profile_registry=self.profile_registry,
            sfr_registry=self.sfr_registry,
            sed_registry=self.sed_registry,
            ncen_ir_registry=self.ncen_ir_registry,
        )

    # ------------------------------------------------------------------
    # Probe resolution & parameter unpacking
    # ------------------------------------------------------------------

    def resolve_probes(
        self, probes: Sequence[str | tuple[str, str]] | None = None
    ) -> tuple[tuple[str, str], ...]:
        """Expand shorthand names and validate explicit ``(tracer_a, tracer_b)`` probes."""
        if probes is None:
            out: list[tuple[str, str]] = [(b, b) for b in self.galaxy_bins]
            if self.has_cib:
                out.extend((b, "cib") for b in self.galaxy_bins)
                out.append(("cib", "cib"))
            if self.has_cmb_lensing:
                out.extend((b, "kappa") for b in self.galaxy_bins)
                if self.has_cib:
                    out.append(("cib", "kappa"))
                if not self.galaxy_bins and not self.has_cib:
                    out.append(("kappa", "kappa"))
            return tuple(out)

        if isinstance(probes, (str, bytes)) or not isinstance(probes, Sequence):
            raise TypeError(
                "probes must be a sequence of shorthand strings or (tracer_a, tracer_b) "
                f"tuples, got {type(probes).__name__}."
            )

        valid_tracers = set(self.galaxy_bins)
        if self.has_cib:
            valid_tracers.add("cib")
        if self.has_cmb_lensing:
            valid_tracers.add("kappa")

        expanded: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def _push(pair: tuple[str, str]) -> None:
            if pair not in seen:
                seen.add(pair)
                expanded.append(pair)

        for item in probes:
            if isinstance(item, str):
                if item not in _PROBE_SHORTHANDS:
                    raise ValueError(
                        f"Unknown probe shorthand {item!r}; valid: {sorted(_PROBE_SHORTHANDS)}."
                    )
                if item == "gg":
                    if not self.galaxy_bins:
                        raise ValueError("Probe 'gg' requested, but no galaxy_surveys configured.")
                    for b in self.galaxy_bins:
                        _push((b, b))
                elif item == "gg_cross":
                    if len(self.galaxy_bins) < 2:
                        raise ValueError(
                            "Probe 'gg_cross' requires at least 2 galaxy bins."
                        )
                    for i, bi in enumerate(self.galaxy_bins):
                        for bj in self.galaxy_bins[i + 1 :]:
                            _push((bi, bj))
                elif item == "gI":
                    if not self.galaxy_bins or not self.has_cib:
                        raise ValueError("Probe 'gI' requires both galaxy_surveys and CIB.")
                    for b in self.galaxy_bins:
                        _push((b, "cib"))
                elif item == "II":
                    if not self.has_cib:
                        raise ValueError("Probe 'II' requested, but CIB is not configured.")
                    _push(("cib", "cib"))
                elif item == "gkappa":
                    if not self.galaxy_bins or not self.has_cmb_lensing:
                        raise ValueError(
                            "Probe 'gkappa' requires both galaxy_surveys and include_cmb_lensing=True."
                        )
                    for b in self.galaxy_bins:
                        _push((b, "kappa"))
                elif item == "Ikappa":
                    if not self.has_cib or not self.has_cmb_lensing:
                        raise ValueError(
                            "Probe 'Ikappa' requires both CIB and include_cmb_lensing=True."
                        )
                    _push(("cib", "kappa"))
                elif item == "kappakappa":
                    if not self.has_cmb_lensing:
                        raise ValueError(
                            "Probe 'kappakappa' requires include_cmb_lensing=True."
                        )
                    _push(("kappa", "kappa"))
            elif isinstance(item, tuple) and len(item) == 2:
                a, b = str(item[0]), str(item[1])
                if a not in valid_tracers or b not in valid_tracers:
                    raise ValueError(
                        f"Invalid probe tuple {(a, b)}; active tracers are {sorted(valid_tracers)}."
                    )
                _push((a, b))
            else:
                raise TypeError(
                    f"Each probe must be a shorthand string or 2-tuple, got {item!r}."
                )
        if not expanded:
            raise ValueError("probes must not be empty.")
        return tuple(expanded)

    def _resolve_params(self, params: Mapping[str, Any] | None) -> dict[str, Any]:
        if params is None:
            return dict(self._defaults_cache)
        if not isinstance(params, Mapping):
            raise TypeError(
                f"params must be a named Mapping or None, got {type(params).__name__}."
            )
        keys = set(params.keys())
        allowed = set(self.spec.required_params)
        extra = sorted(keys - allowed)
        if extra:
            raise KeyError(
                f"Unknown parameter(s) for HaloModel: {extra}. "
                f"Valid parameters: {list(self.spec.required_params)}."
            )
        missing = sorted(set(self.spec.free_params) - keys)
        if missing:
            raise KeyError(
                f"Missing required free parameter(s) for HaloModel: {missing}."
            )
        resolved: dict[str, Any] = {
            k: params[k] if k in params else self._defaults_cache[k]
            for k in self.spec.required_params
        }
        for k, v in resolved.items():
            _check_concrete_finite(v, k)
        return resolved

    def _eval_component_profile(
        self, profile_name: str, prof_params: Mapping[str, Any]
    ) -> Array:
        """Reuse cached ``u_nfw`` ONLY when registry entry is builtin and concrete ``lambda_NFW == 1.0``."""
        lam = prof_params.get("lambda_NFW")
        if (
            self._nfw_cache_ok
            and profile_name == "nfw"
            and self._u_nfw_default is not None
            and isinstance(lam, (int, float))
            and not isinstance(lam, bool)
            and float(lam) == 1.0
        ):
            return self._u_nfw_default
        return evaluate_profile(
            profile_name,
            self.grid,
            self.structure,
            prof_params,
            registry=self.profile_registry,
        )

    def _extract_galaxy_params(
        self, bin_name: str, resolved: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        bc = self._bin_caches[bin_name]
        hod_p = {
            p.name: resolved[f"gal.{p.name}" if p.name in self._shared_gal_names else f"{bin_name}.{p.name}"]
            for p in bc.hod_obj.spec.params
        }
        p_spec = self.profile_registry.get_spec(bc.profile_name)
        prof_p = {
            p.name: resolved[f"gal.{p.name}" if p.name in self._shared_gal_names else f"{bin_name}.{p.name}"]
            for p in p_spec.params
        }
        return hod_p, prof_p

    def _build_mag_objects(
        self, bin_name: str, resolved: Mapping[str, Any]
    ) -> tuple[MagnificationTracer, AngularPowerSpectrum | None, AngularPowerSpectrum | None]:
        bc = self._bin_caches[bin_name]
        assert bc.has_mag and self._matter_kernel is not None
        if bc.scalar_mag_alpha is not None:
            assert bc.w_mu_unit is not None
            a_raw = jnp.asarray(resolved[f"{bin_name}.mag_alpha"], dtype=jnp.float64)
            bad_a = ~jnp.isfinite(jax.lax.stop_gradient(a_raw))
            dm1 = jnp.where(bad_a, 0.0, a_raw - 1.0)
            w_mu = jnp.where(bad_a, jnp.nan, dm1 * bc.w_mu_unit)
            mu_tr = MagnificationTracer(
                W_mu=w_mu,
                halo_kernel=self._matter_kernel,
                matter_model=self.matter_model,
                use_cb=False,
                use_little_h=self.grid.use_little_h,
                name=f"{bin_name}_mu",
            )
            cl_mm = (
                _scale_angular_spectrum(
                    bc.cl_mumu_unit, dm1 * dm1, bad_a, tracer_a=mu_tr.name, tracer_b=mu_tr.name
                )
                if (self.matter_model == "halofit" and bc.cl_mumu_unit is not None)
                else None
            )
            cl_mk = (
                _scale_angular_spectrum(
                    bc.cl_mukappa_unit, dm1, bad_a, tracer_a=mu_tr.name, tracer_b="kappa"
                )
                if (self.matter_model == "halofit" and bc.cl_mukappa_unit is not None)
                else None
            )
            return mu_tr, cl_mm, cl_mk

        assert bc.mu_tr_fixed is not None
        return (
            bc.mu_tr_fixed,
            bc.cl_mumu_fixed if self.matter_model == "halofit" else None,
            bc.cl_mukappa_fixed if self.matter_model == "halofit" else None,
        )

    def _build_cib_tracer(self, resolved: Mapping[str, Any]) -> CIBTracer:
        assert self.has_cib and self.cib_sed is not None
        sfr_spec = self.sfr_registry.get_spec(self.cib_sfr)
        sed_spec = self.sed_registry.get_spec(self.cib_sed)
        sfr_p = {p.name: resolved[f"cib.{p.name}"] for p in sfr_spec.params}
        sed_p = {p.name: resolved[f"cib.{p.name}"] for p in sed_spec.params}
        ncen_ir_p = (
            {p.name: resolved[f"cib_ir.{p.name}"] for p in self._cib_ncen_ir_spec.params}
            if self._cib_ncen_ir_spec is not None
            else None
        )
        cib_prof_spec = self.profile_registry.get_spec(self.cib_profile)
        prof_p = {p.name: resolved[f"cib_prof.{p.name}"] for p in cib_prof_spec.params}

        # Build symmetric (Nnu, Nnu) shot-noise matrix from upper-triangle params.
        sn_vec = jnp.stack(
            [jnp.asarray(resolved[k], dtype=jnp.float64) for k in self._cib_sn_II_keys]
        )
        sn_mat = symmetric_matrix_from_triu(sn_vec, self.cib_n_bands)

        emissivity = evaluate_cib_emissivity(
            self.grid,
            self.cib_sed_provider,
            sfr_model=self.cib_sfr,
            sed_model=self.cib_sed,
            sfr_params=sfr_p,
            sed_params=sed_p,
            ncen_ir=self.cib_ncen_ir,
            ncen_ir_params=ncen_ir_p,
            evolve_z=self.cib_evolve_z,
            f_sub=self.cib_f_sub,
            Nm_sub=self.cib_Nm_sub,
            log10_m_min=self.cib_log10_m_min,
            use_cb=self.use_cb,
            use_exact_Ez=self.cib_use_exact_Ez,
            kennicutt_k=self.cib_kennicutt_k,
            sfr_registry=self.sfr_registry,
            sed_registry=self.sed_registry,
            ncen_ir_registry=self.ncen_ir_registry,
        )
        u_cib = self._eval_component_profile(self.cib_profile, prof_p)
        return CIBTracer.from_emissivity(
            self.grid,
            emissivity,
            u_cib,
            color_correction=self._color_correction_resolved,
            color_correct_shot_noise=self.color_correct_shot_noise,
            shot_noise=sn_mat,
            use_cb=self.use_cb,
            name="cib",
        )

    # ------------------------------------------------------------------
    # Differentiable forward prediction methods
    # ------------------------------------------------------------------

    def predict(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        probes: Sequence[str | tuple[str, str]] | None = None,
        include_magnification: bool | None = None,
    ) -> dict[tuple[str, str], AngularPowerSpectrum]:
        """Compute projected angular power spectra for requested probes.

        Returns a native JAX pytree ``dict[(tracer_a, tracer_b), AngularPowerSpectrum]``.
        Shares a single ``CIBTracer`` across all galaxy bins and reuses cached
        ``HaloStructure``, ``LimberWeights``, ``k_*(z)``, ``u_nfw``, and
        algebraically scaled ``cl_mumu`` (under ``matter_model="halofit"`` only).
        Note:
            Under ``strict_conformity=True``, cross-bin ``gg_cross`` assumes
            physical Bernoulli central occupancy (``max(<N_cen>) <= 1.0``). If
            an unphysical survey ``dndz_per_deg2`` tail forces ``max(<N_cen>) > 1``,
            ``gg_cross`` can exceed the Cauchy-Schwarz bound relative to auto
            spectra (see ``normalize_occupation_to_dndz`` warning).
        """
        eff_include_mag = (
            self.include_magnification
            if include_magnification is None
            else _check_bool(include_magnification, "include_magnification")
        )
        if eff_include_mag and not self.include_magnification:
            raise ValueError(
                "Cannot enable include_magnification=True in predict() when "
                "HaloModel was constructed with include_magnification=False."
            )
        probe_list = self.default_probes if probes is None else self.resolve_probes(probes)
        resolved = self._resolve_params(params)
        hmalpha = resolved["hmalpha"]

        needed_names = {t for pair in probe_list for t in pair}
        needed_bins = [b for b in self.galaxy_bins if b in needed_names]
        need_cib = "cib" in needed_names
        need_kappa = "kappa" in needed_names

        # Build only the galaxy tracers required for this probe selection.
        gal_tracers: dict[str, GalaxyTracer] = {}
        mag_objects: dict[str, tuple[MagnificationTracer, AngularPowerSpectrum | None, AngularPowerSpectrum | None]] = {}
        shared_occ = None
        shared_u = None
        if needed_bins and self._shared_all_hod_and_prof and len(needed_bins) > 1:
            b0 = needed_bins[0]
            bc0 = self._bin_caches[b0]
            hod_p0, prof_p0 = self._extract_galaxy_params(b0, resolved)
            shared_occ = bc0.hod_obj.evaluate(
                self.grid,
                hod_p0,
                strict_conformity=bc0.strict_conformity,
                allow_negative_alpha=self.allow_negative_alpha,
            )
            shared_u = self._eval_component_profile(bc0.profile_name, prof_p0)

        for b in needed_bins:
            bc = self._bin_caches[b]
            if shared_occ is not None and shared_u is not None:
                gal_tracers[b] = GalaxyTracer.from_occupation(
                    self.grid,
                    bc.survey_no_mag,
                    shared_occ,
                    shared_u,
                    normalize_to_dndz=self.normalize_to_dndz,
                    shot_noise=resolved[f"{b}.sn_gg"],
                    use_cb=self.use_cb,
                    name=b,
                )
            else:
                hod_p, prof_p = self._extract_galaxy_params(b, resolved)
                occ = bc.hod_obj.evaluate(
                    self.grid,
                    hod_p,
                    strict_conformity=bc.strict_conformity,
                    allow_negative_alpha=self.allow_negative_alpha,
                )
                u_sat = self._eval_component_profile(bc.profile_name, prof_p)
                gal_tracers[b] = GalaxyTracer.from_occupation(
                    self.grid,
                    bc.survey_no_mag,
                    occ,
                    u_sat,
                    normalize_to_dndz=self.normalize_to_dndz,
                    shot_noise=resolved[f"{b}.sn_gg"],
                    use_cb=self.use_cb,
                    name=b,
                )
            if eff_include_mag and bc.has_mag:
                mag_objects[b] = self._build_mag_objects(b, resolved)

        cib_tr = self._build_cib_tracer(resolved) if need_cib else None
        kappa_tr = self._cmb_lensing_tracer if need_kappa else None
        zero_1x1 = jnp.zeros((1, 1, self.limber_weights.Nell), dtype=jnp.float64)

        results: dict[tuple[str, str], AngularPowerSpectrum] = {}
        for a, b in probe_list:
            # 1. Galaxy auto
            if a in gal_tracers and b == a:
                g_tr = gal_tracers[a]
                if a in mag_objects:
                    mu_tr, cl_mumu_arg, _ = mag_objects[a]
                    results[(a, b)] = observed_galaxy_auto_cl(
                        self.grid,
                        g_tr,
                        weights=self.limber_weights,
                        mag_tracer=mu_tr,
                        cl_mumu=cl_mumu_arg,
                        structure=self.structure,
                        matter_model=self.matter_model,
                        hmalpha=hmalpha,
                        one_halo_damping=self._k_star,
                        oob_policy=self.oob_policy,
                        shot_noise=resolved[f"{a}.sn_gg"],
                        squeeze=True,
                    )
                else:
                    results[(a, b)] = angular_power_spectrum(
                        self.grid,
                        g_tr,
                        weights=self.limber_weights,
                        structure=self.structure,
                        hmalpha=hmalpha,
                        is_auto=True,
                        one_halo_damping=self._k_star,
                        oob_policy=self.oob_policy,
                        shot_noise=resolved[f"{a}.sn_gg"],
                        squeeze=True,
                    )
            # 2. Galaxy x Galaxy cross-bin
            elif a in gal_tracers and b in gal_tracers:
                ga, gb = gal_tracers[a], gal_tracers[b]
                cl_ab = angular_power_spectrum(
                    self.grid,
                    ga,
                    gb,
                    weights=self.limber_weights,
                    structure=self.structure,
                    hmalpha=hmalpha,
                    is_auto=False,
                    include_cross_cen_cen=self.include_cross_cen_cen,
                    one_halo_damping=self._k_star,
                    oob_policy=self.oob_policy,
                    shot_noise=zero_1x1,
                    squeeze=True,
                )
                terms = [cl_ab]
                if a in mag_objects:
                    mu_a = mag_objects[a][0]
                    terms.append(
                        angular_power_spectrum(
                            self.grid,
                            mu_a,
                            gb,
                            weights=self.limber_weights,
                            structure=self.structure,
                            hmalpha=hmalpha,
                            is_auto=False,
                            one_halo_damping=self._k_star,
                            oob_policy=self.oob_policy,
                            shot_noise=zero_1x1,
                            squeeze=True,
                        )
                    )
                if b in mag_objects:
                    mu_b = mag_objects[b][0]
                    terms.append(
                        angular_power_spectrum(
                            self.grid,
                            ga,
                            mu_b,
                            weights=self.limber_weights,
                            structure=self.structure,
                            hmalpha=hmalpha,
                            is_auto=False,
                            one_halo_damping=self._k_star,
                            oob_policy=self.oob_policy,
                            shot_noise=zero_1x1,
                            squeeze=True,
                        )
                    )
                if a in mag_objects and b in mag_objects:
                    mu_a, mu_b = mag_objects[a][0], mag_objects[b][0]
                    terms.append(
                        angular_power_spectrum(
                            self.grid,
                            mu_a,
                            mu_b,
                            weights=self.limber_weights,
                            structure=self.structure,
                            hmalpha=hmalpha,
                            is_auto=False,
                            one_halo_damping=self._k_star,
                            oob_policy=self.oob_policy,
                            shot_noise=zero_1x1,
                            squeeze=True,
                        )
                    )
                if len(terms) == 1:
                    results[(a, b)] = cl_ab
                else:
                    decomp = "halo_model" if self.matter_model == "halo_model" else "mixed"
                    results[(a, b)] = _sum_angular_spectra(
                        terms, tracer_a=a, tracer_b=b, is_auto=False, decomposition=decomp
                    )
            # 3. Galaxy x CIB
            elif (a in gal_tracers and b == "cib") or (b in gal_tracers and a == "cib"):
                g_name = a if a in gal_tracers else b
                assert cib_tr is not None
                g_tr = gal_tracers[g_name]
                sn_gI = jnp.stack(
                    [
                        jnp.asarray(resolved[f"{g_name}.sn_gI_{lbl}"], dtype=jnp.float64)
                        for lbl in self._cib_band_labels
                    ]
                )
                if g_name in mag_objects:
                    mu_tr = mag_objects[g_name][0]
                    res_gI = observed_galaxy_cib_cl(
                        self.grid,
                        g_tr,
                        cib_tr,
                        weights=self.limber_weights,
                        mag_tracer=mu_tr,
                        structure=self.structure,
                        matter_model=self.matter_model,
                        hmalpha=hmalpha,
                        include_cross_cen_cen=self.include_cross_cen_cen,
                        one_halo_damping=self._k_star,
                        oob_policy=self.oob_policy,
                        shot_noise=sn_gI,
                        apply_color_correction=True,
                        color_correct_shot_noise=self.color_correct_shot_noise,
                        cib_units=self.cib_units,
                        squeeze=True,
                    )
                else:
                    res_gI = angular_power_spectrum(
                        self.grid,
                        g_tr,
                        cib_tr,
                        weights=self.limber_weights,
                        structure=self.structure,
                        hmalpha=hmalpha,
                        is_auto=False,
                        include_cross_cen_cen=self.include_cross_cen_cen,
                        one_halo_damping=self._k_star,
                        oob_policy=self.oob_policy,
                        shot_noise=sn_gI,
                        apply_color_correction=True,
                        color_correct_shot_noise=self.color_correct_shot_noise,
                        cib_units=self.cib_units,
                        squeeze=True,
                    )
                if a == "cib":
                    res_gI = replace(
                        res_gI,
                        tracer_a=a,
                        tracer_b=b,
                        n_channels_a=res_gI.n_channels_b,
                        n_channels_b=res_gI.n_channels_a,
                    )
                results[(a, b)] = res_gI
            # 4. CIB x CIB auto
            elif a == "cib" and b == "cib":
                assert cib_tr is not None
                results[(a, b)] = angular_power_spectrum(
                    self.grid,
                    cib_tr,
                    weights=self.limber_weights,
                    structure=self.structure,
                    hmalpha=hmalpha,
                    is_auto=True,
                    one_halo_damping=self._k_star,
                    oob_policy=self.oob_policy,
                    shot_noise=cib_tr.shot_noise,
                    apply_color_correction=True,
                    color_correct_shot_noise=self.color_correct_shot_noise,
                    cib_units=self.cib_units,
                    squeeze=True,
                )
            # 5. Galaxy x CMB lensing
            elif (a in gal_tracers and b == "kappa") or (b in gal_tracers and a == "kappa"):
                g_name = a if a in gal_tracers else b
                assert kappa_tr is not None
                g_tr = gal_tracers[g_name]
                cl_gk = angular_power_spectrum(
                    self.grid,
                    g_tr,
                    kappa_tr,
                    weights=self.limber_weights,
                    structure=self.structure,
                    hmalpha=hmalpha,
                    is_auto=False,
                    one_halo_damping=self._k_star,
                    oob_policy=self.oob_policy,
                    shot_noise=zero_1x1,
                    squeeze=True,
                )
                if g_name in mag_objects:
                    mu_tr, _, cl_muk_cached = mag_objects[g_name]
                    cl_muk = (
                        cl_muk_cached
                        if cl_muk_cached is not None
                        else angular_power_spectrum(
                            self.grid,
                            mu_tr,
                            kappa_tr,
                            weights=self.limber_weights,
                            structure=self.structure,
                            hmalpha=hmalpha,
                            is_auto=False,
                            one_halo_damping=self._k_star,
                            oob_policy=self.oob_policy,
                            shot_noise=zero_1x1,
                            squeeze=True,
                        )
                    )
                    decomp = "halo_model" if self.matter_model == "halo_model" else "mixed"
                    results[(a, b)] = _sum_angular_spectra(
                        (cl_gk, cl_muk),
                        tracer_a=a,
                        tracer_b=b,
                        is_auto=False,
                        decomposition=decomp,
                    )
                else:
                    results[(a, b)] = (
                        replace(cl_gk, tracer_a=a, tracer_b=b) if a == "kappa" else cl_gk
                    )
            # 6. CIB x CMB lensing
            elif (a == "cib" and b == "kappa") or (b == "cib" and a == "kappa"):
                assert cib_tr is not None and kappa_tr is not None
                ta, tb = (cib_tr, kappa_tr) if a == "cib" else (kappa_tr, cib_tr)
                results[(a, b)] = angular_power_spectrum(
                    self.grid,
                    ta,
                    tb,
                    weights=self.limber_weights,
                    structure=self.structure,
                    hmalpha=hmalpha,
                    is_auto=False,
                    one_halo_damping=self._k_star,
                    oob_policy=self.oob_policy,
                    shot_noise=None,
                    apply_color_correction=True,
                    color_correct_shot_noise=self.color_correct_shot_noise,
                    cib_units=self.cib_units,
                    squeeze=True,
                )
            # 7. CMB lensing auto
            elif a == "kappa" and b == "kappa":
                assert kappa_tr is not None
                if self.matter_model == "halofit" and self._cl_kappakappa_cached is not None:
                    results[(a, b)] = self._cl_kappakappa_cached
                else:
                    results[(a, b)] = angular_power_spectrum(
                        self.grid,
                        kappa_tr,
                        weights=self.limber_weights,
                        structure=self.structure,
                        hmalpha=hmalpha,
                        is_auto=True,
                        one_halo_damping=self._k_star,
                        oob_policy=self.oob_policy,
                        shot_noise=zero_1x1,
                        squeeze=True,
                    )
            else:
                raise RuntimeError(f"Unhandled probe pair {(a, b)}.")
        return results

    @staticmethod
    def _check_no_symmetric_duplicates(probe_list: tuple[tuple[str, str], ...]) -> None:
        seen_unordered: set[tuple[str, str]] = set()
        for a, b in probe_list:
            key = (a, b) if a <= b else (b, a)
            if key in seen_unordered:
                raise ValueError(
                    f"Duplicate symmetric probe pair {(a, b)} in vector probe list "
                    f"(conflicts with reversed order {(b, a)})."
                )
            seen_unordered.add(key)

    def vector_slices(
        self, probes: Sequence[str | tuple[str, str]] | None = None
    ) -> dict[tuple[str, str], slice]:
        """Return ``{(tracer_a, tracer_b): slice}`` matching :meth:`predict_vector`."""
        probe_list = self.default_probes if probes is None else self.resolve_probes(probes)
        self._check_no_symmetric_duplicates(probe_list)
        n_ell = self.limber_weights.Nell
        n_nu = self.cib_n_bands
        n_pairs = n_nu * (n_nu + 1) // 2
        slices: dict[tuple[str, str], slice] = {}
        offset = 0
        for a, b in probe_list:
            if a == "cib" and b == "cib":
                length = n_pairs * n_ell
            elif a == "cib" or b == "cib":
                length = n_nu * n_ell
            else:
                length = n_ell
            slices[(a, b)] = slice(offset, offset + length)
            offset += length
        return slices

    def predict_vector(
        self,
        params: Mapping[str, Any] | ArrayLike | None = None,
        *,
        param_names: Sequence[str] | None = None,
        base_params: Mapping[str, Any] | None = None,
        probes: Sequence[str | tuple[str, str]] | None = None,
        component: str = "cl_tot",
        include_magnification: bool | None = None,
    ) -> Array:
        """Return a flat 1D JAX ``float64`` theory vector for ``jit``/``jacfwd``/``vmap``.

        Packs ``("cib", "cib")`` using upper-triangular pairs only
        (``jnp.triu_indices(Nnu)``) so downstream Fisher matrices and covariances
        are never rank-deficient from duplicated symmetric pairs.
        """
        if component not in _VALID_COMPONENTS:
            raise ValueError(
                f"component must be one of {_VALID_COMPONENTS}, got {component!r}."
            )
        if params is None or isinstance(params, Mapping):
            param_dict = params
        else:
            param_dict = self.from_vector(params, names=param_names, base=base_params)

        probe_list = self.default_probes if probes is None else self.resolve_probes(probes)
        self._check_no_symmetric_duplicates(probe_list)
        preds = self.predict(
            param_dict,
            probes=probe_list,
            include_magnification=include_magnification,
        )
        iu, ju = jnp.triu_indices(self.cib_n_bands) if self.has_cib else (None, None)
        parts: list[Array] = []
        for a, b in probe_list:
            arr = getattr(preds[(a, b)], component)
            if a == "cib" and b == "cib":
                assert iu is not None and ju is not None
                parts.append(arr[iu, ju, :].ravel())
            else:
                parts.append(arr.ravel())
        return jnp.concatenate(parts)

    # ------------------------------------------------------------------
    # YAML / JSON Config Serialization (zero hardcoded paths / arrays)
    # ------------------------------------------------------------------

    def to_config(self, *, include_ell: bool = False) -> dict[str, Any]:
        """Serialize model choices, conventions, and parameter schema to a plain dict."""
        hod_cfg: dict[str, str] = {}
        gal_prof_cfg: dict[str, str] = {}
        conf_cfg: dict[str, bool | None] = {}
        for b in self.galaxy_bins:
            bc = self._bin_caches[b]
            if (
                bc.hod_key not in self.hod_registry
                or bc.hod_obj is not self.hod_registry.get(bc.hod_key)
            ):
                raise TypeError(
                    f"Cannot serialize unregistered HODObject {bc.hod_key!r} on bin {b!r}. "
                    "Register it in hod_registry before calling to_config()."
                )
            hod_cfg[b] = bc.hod_key
            gal_prof_cfg[b] = bc.profile_name
            conf_cfg[b] = bc.strict_conformity

        cib_ncen_cfg: str | None = None
        if self.cib_ncen_ir is not None:
            if isinstance(self.cib_ncen_ir, HODObject):
                raise TypeError(
                    "Cannot serialize unregistered HODObject for cib_ncen_ir. "
                    "Register it in ncen_ir_registry and pass by name."
                )
            cib_ncen_cfg = self.cib_ncen_ir

        cfg: dict[str, Any] = {
            "schema_version": _CONFIG_SCHEMA_VERSION,
            "model_type": "HaloModel",
            "metadata": {
                "use_little_h": bool(self.grid.use_little_h),
                "cib_nu_eff_ghz": (
                    list(self.cib_nu_eff_ghz) if self.cib_nu_eff_ghz is not None else None
                ),
                "cib_n_bands": int(self.cib_n_bands),
            },
            "options": {
                "galaxy_bins": list(self.galaxy_bins),
                "include_cmb_lensing": bool(self.has_cmb_lensing),
                "hod": hod_cfg,
                "gal_profile": gal_prof_cfg,
                "strict_conformity": conf_cfg,
                "allow_negative_alpha": bool(self.allow_negative_alpha),
                "normalize_to_dndz": self.normalize_to_dndz,
                "include_magnification": bool(self.include_magnification),
                "shared_galaxy_params": (
                    sorted(self._shared_gal_names) if self._shared_gal_names else False
                ),
                "cib_sfr": self.cib_sfr,
                "cib_sed": self.cib_sed,
                "cib_ncen_ir": cib_ncen_cfg,
                "cib_profile": self.cib_profile,
                "cib_evolve_z": bool(self.cib_evolve_z),
                "cib_f_sub": float(self.cib_f_sub),
                "cib_Nm_sub": int(self.cib_Nm_sub),
                "cib_log10_m_min": float(self.cib_log10_m_min),
                "cib_use_exact_Ez": bool(self.cib_use_exact_Ez),
                "cib_kennicutt_k": float(self.cib_kennicutt_k),
                "color_correction": _make_serializable_option(self._color_correction_cfg),
                "color_correct_shot_noise": bool(self.color_correct_shot_noise),
                "cib_units": self.cib_units,
                "matter_model": self.matter_model,
                "halo_convention": self.halo_convention,
                "mass_def": self.mass_def,
                "use_cb": bool(self.use_cb),
                "hmalpha": float(self.hmalpha_default),
                "one_halo_damping": _make_serializable_option(self._one_halo_damping_cfg),
                "include_cross_cen_cen": bool(self.include_cross_cen_cen),
                "limber_offset": float(self.limber_offset),
                "interp_mode": self.interp_mode,
                "oob_policy": self.oob_policy,
                "default_probes": [[a, b] for a, b in self.default_probes],
            },
            "params": {
                "defaults": {p.name: float(p.default) for p in self.spec.params},
                "fixed": {p.name: bool(p.fixed) for p in self.spec.params},
                "bounds": {
                    p.name: (list(p.bounds) if p.bounds is not None else None)
                    for p in self.spec.params
                },
            },
        }
        if include_ell:
            cfg["ell"] = [float(v) for v in np.asarray(self.ell, dtype=np.float64)]
        return cfg

    def save_config(self, path: str | Path, *, include_ell: bool = False) -> Path:
        """Write :meth:`to_config` to YAML (``.yaml``/``.yml``) or ``.json``."""
        return save_config(self.to_config(include_ell=include_ell), path)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        cosmology: Any,
        ell: ArrayLike | None = None,
        galaxy_surveys: GalaxySurvey | Sequence[GalaxySurvey] | Mapping[str, GalaxySurvey] | None = None,
        cib_sed_provider: BandpassSet | TabulatedSED | Any | None = None,
        structure: HaloStructure | None = None,
        chi_star: ArrayLike | None = None,
        hod_registry: ModelRegistry[HODObject] = HOD_REGISTRY,
        profile_registry: ModelRegistry[ProfileFn] = HALO_PROFILE_REGISTRY,
        sfr_registry: ModelRegistry[SFRModelFn] = SFR_REGISTRY,
        sed_registry: ModelRegistry[SEDModelFn] = SED_REGISTRY,
        ncen_ir_registry: ModelRegistry[NCenIRModelFn] = NCEN_IR_REGISTRY,
    ) -> "HaloModel":
        """Reconstruct a :class:`HaloModel` from a config dict plus runtime data objects."""
        if not isinstance(config, Mapping):
            raise TypeError(f"config must be a Mapping, got {type(config).__name__}.")
        if config.get("schema_version") != _CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported config schema_version {config.get('schema_version')!r}; "
                f"expected {_CONFIG_SCHEMA_VERSION}."
            )
        if config.get("model_type") != "HaloModel":
            raise ValueError(
                f"Unsupported model_type {config.get('model_type')!r}; expected 'HaloModel'."
            )

        grid = _as_grid(cosmology)
        meta = config.get("metadata", {})
        opts = config.get("options", {})
        p_cfg = config.get("params", {})

        if "use_little_h" in meta and bool(meta["use_little_h"]) != grid.use_little_h:
            raise ValueError(
                f"Unit-basis mismatch: config metadata has use_little_h={meta['use_little_h']}, "
                f"but cosmology has use_little_h={grid.use_little_h}."
            )

        eff_ell = config.get("ell") if ell is None else ell
        if eff_ell is None:
            raise ValueError("Provide 'ell' explicitly or save config with include_ell=True.")

        cfg_bins = list(opts.get("galaxy_bins", []))
        surveys = _normalize_galaxy_surveys(galaxy_surveys, grid)
        if list(surveys.keys()) != cfg_bins:
            raise ValueError(
                f"Galaxy bin mismatch: config expects {cfg_bins}, "
                f"got {list(surveys.keys())}."
            )

        cfg_nu_eff = meta.get("cib_nu_eff_ghz")
        cfg_n_bands = int(meta.get("cib_n_bands", 0))
        if cfg_n_bands > 0:
            if cib_sed_provider is None:
                raise ValueError("Config requires CIB, but cib_sed_provider is None.")
            prov_nu = getattr(cib_sed_provider, "nu_eff_ghz", None)
            if cfg_nu_eff is not None and prov_nu is not None:
                if len(prov_nu) != len(cfg_nu_eff) or not np.allclose(
                    np.asarray(prov_nu, dtype=np.float64),
                    np.asarray(cfg_nu_eff, dtype=np.float64),
                    rtol=1e-9,
                    atol=0.0,
                ):
                    raise ValueError(
                        f"CIB frequency mismatch: config expects {cfg_nu_eff} GHz, "
                        f"got {list(prov_nu)} GHz."
                    )
        elif cib_sed_provider is not None:
            raise ValueError("Config disables CIB, but cib_sed_provider was provided.")

        defaults_map = p_cfg.get("defaults")
        fixed_map = p_cfg.get("fixed", {})
        bounds_raw = p_cfg.get("bounds", {})
        if fixed_map and not isinstance(defaults_map, Mapping):
            raise ValueError(
                "Config specifies params.fixed entries but is missing params.defaults mapping."
            )
        missing_fixed = sorted(
            k for k, is_f in fixed_map.items() if is_f and k not in defaults_map
        )
        if missing_fixed:
            raise ValueError(
                f"Config params.defaults is missing fixed parameter(s): {missing_fixed}."
            )
        fixed_dict = {k: defaults_map[k] for k, is_f in fixed_map.items() if is_f}
        free_list = [k for k, is_f in fixed_map.items() if not is_f]
        bounds_dict: dict[str, tuple[float, float] | None] = {}
        for k, v in bounds_raw.items():
            if v is None:
                bounds_dict[k] = None
            else:
                if isinstance(v, (str, bytes)) or len(v) != 2:
                    raise ValueError(
                        f"Config params.bounds[{k!r}] must be a 2-element list or null, got {v!r}."
                    )
                bounds_dict[k] = (float(v[0]), float(v[1]))
        raw_probes = opts.get("default_probes")
        probes_arg = [tuple(p) for p in raw_probes] if raw_probes is not None else None

        ohd_raw = opts.get("one_halo_damping", True)
        ohd_arg: bool | ArrayLike = (
            jnp.asarray(ohd_raw, dtype=jnp.float64)
            if isinstance(ohd_raw, list)
            else ohd_raw
        )

        return cls(
            grid,
            eff_ell,
            galaxy_surveys=surveys if surveys else None,
            cib_sed_provider=cib_sed_provider,
            include_cmb_lensing=bool(opts.get("include_cmb_lensing", False)),
            chi_star=chi_star,
            structure=structure,
            hod=opts.get("hod", "DESI-ELG"),
            gal_profile=opts.get("gal_profile", "mixed"),
            strict_conformity=opts.get("strict_conformity"),
            allow_negative_alpha=bool(opts.get("allow_negative_alpha", False)),
            normalize_to_dndz=opts.get("normalize_to_dndz"),
            include_magnification=bool(opts.get("include_magnification", True)),
            shared_galaxy_params=opts.get("shared_galaxy_params", False),
            cib_sfr=opts.get("cib_sfr", "M21"),
            cib_sed=opts.get("cib_sed"),
            cib_ncen_ir=opts.get("cib_ncen_ir"),
            cib_profile=opts.get("cib_profile", "nfw"),
            cib_evolve_z=bool(opts.get("cib_evolve_z", True)),
            cib_f_sub=float(opts.get("cib_f_sub", DEFAULT_FSUB)),
            cib_Nm_sub=int(opts.get("cib_Nm_sub", DEFAULT_NM_SUB)),
            cib_log10_m_min=float(opts.get("cib_log10_m_min", DEFAULT_LOG10_M_MIN)),
            cib_use_exact_Ez=bool(opts.get("cib_use_exact_Ez", True)),
            cib_kennicutt_k=float(opts.get("cib_kennicutt_k", KENNICUTT_K)),
            color_correction=opts.get("color_correction"),
            color_correct_shot_noise=bool(opts.get("color_correct_shot_noise", True)),
            cib_units=opts.get("cib_units", "Jy/sr"),
            matter_model=opts.get("matter_model", "halofit"),
            halo_convention=opts.get("halo_convention", "canonical"),
            mass_def=opts.get("mass_def", "200m"),
            use_cb=bool(opts.get("use_cb", True)),
            hmalpha=float(opts.get("hmalpha", DEFAULT_HMALPHA)),
            one_halo_damping=ohd_arg,
            include_cross_cen_cen=bool(opts.get("include_cross_cen_cen", False)),
            limber_offset=float(opts.get("limber_offset", DEFAULT_LIMBER_OFFSET)),
            interp_mode=opts.get("interp_mode", "log_log"),
            oob_policy=opts.get("oob_policy", "zero"),
            default_probes=probes_arg,
            fixed_params=fixed_dict,
            free_params=free_list,
            param_defaults=defaults_map,
            param_bounds=bounds_dict,  # type: ignore[arg-type]
            hod_registry=hod_registry,
            profile_registry=profile_registry,
            sfr_registry=sfr_registry,
            sed_registry=sed_registry,
            ncen_ir_registry=ncen_ir_registry,
        )

    @classmethod
    def load_config(
        cls,
        path: str | Path,
        *,
        cosmology: Any,
        ell: ArrayLike | None = None,
        galaxy_surveys: GalaxySurvey | Sequence[GalaxySurvey] | Mapping[str, GalaxySurvey] | None = None,
        cib_sed_provider: BandpassSet | TabulatedSED | Any | None = None,
        structure: HaloStructure | None = None,
        chi_star: ArrayLike | None = None,
        hod_registry: ModelRegistry[HODObject] = HOD_REGISTRY,
        profile_registry: ModelRegistry[ProfileFn] = HALO_PROFILE_REGISTRY,
        sfr_registry: ModelRegistry[SFRModelFn] = SFR_REGISTRY,
        sed_registry: ModelRegistry[SEDModelFn] = SED_REGISTRY,
        ncen_ir_registry: ModelRegistry[NCenIRModelFn] = NCEN_IR_REGISTRY,
    ) -> "HaloModel":
        """Load a YAML/JSON config file and reconstruct a :class:`HaloModel`."""
        cfg = load_config(path)
        return cls.from_config(
            cfg,
            cosmology=cosmology,
            ell=ell,
            galaxy_surveys=galaxy_surveys,
            cib_sed_provider=cib_sed_provider,
            structure=structure,
            chi_star=chi_star,
            hod_registry=hod_registry,
            profile_registry=profile_registry,
            sfr_registry=sfr_registry,
            sed_registry=sed_registry,
            ncen_ir_registry=ncen_ir_registry,
        )


__all__ = ["HaloModel"]
