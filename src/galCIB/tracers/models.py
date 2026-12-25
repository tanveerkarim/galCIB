"""Concrete pure-JAX scalar-field tracers for the halo-model pipeline.

Implements four immutable JAX pytree tracers conforming to
:class:`~galCIB.tracers.base.Tracer`:

- :class:`GalaxyTracer`: discrete tracer wiring :class:`GalaxySurvey`,
  :class:`HODOccupation` (auto-normalized to ``dndz_per_deg2`` when present),
  satellite Fourier profile, and exact ``strict_conformity`` 1-halo pair
  moments (``cen_sat_pairs``, ``sat_sat_pairs``).
- :class:`CIBTracer`: multi-channel discrete tracer using physical Option 1A
  ``W_cib = cib_window(grid, jbar) = jbar_nu / (1 + z)`` and
  overdensity-normalized ``dj_cen / jbar``, ``dj_sub / jbar`` (uniform
  ``cMpc^3`` 3D power spectra; ``I_I(k -> 0) = b_eff^I``), Planck color
  corrections (``color_correct_shot_noise=True`` default), and shot-noise
  matrix.
- :class:`MagnificationTracer` & :class:`CMBLensingTracer`: total-matter
  (``use_cb=False``) lensing tracers supporting either:
  - ``matter_model="halofit"`` *(default)*: nonlinear total-matter
    ``P_mm^nl(k, z)`` from CAMB Halofit/HMCode (``grid.pk_nl_grid``, computed by
    default via ``Cosmology(compute_pk_nl=True)``, or explicit ``pk_nl``
    override).
  - ``matter_model="halo_model"`` *(opt-in)*: continuous halo-model matter
    profile ``U_m = (M_h / rho_m,0) * u_NFW`` with unresolved low-mass bias
    counterterm ``A(z) = 1 - int HMF (M_h / rho_m,0) b_h dlog10Mh`` (exact
    ``I_m(k -> 0) = 1``, exact Massara+2014 ``(1 - f_nu)^2`` neutrino scaling,
    and 1h + 2h auto/cross clustering).
  Purely linear ``P_mm`` is intentionally omitted.

Note on future-version ELG-CIB cross-conformity:
    In Milestone 4, galaxy x CIB 1-halo cross-correlations treat galaxy
    occupation and CIB halo emissivity as conditionally independent given
    ``M_h`` (``(N_c + N_s u_g)(dj_c + dj_s u_I)``, where ``N_s`` already
    reflects galaxy strict conformity). Modeling explicit central/satellite
    cross-conformity between DESI ELGs and CIB emitters is tracked as a
    future-version extension in ``docs/LEGACY_PHYSICS_LEDGER.md``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..cosmology.grid import CosmologyGrid
from ..halo.profiles import HALO_PROFILE_REGISTRY, ProfileFn, evaluate_profile, nfw_profile
from ..halo.structure import HaloStructure
from ..numerics.config import enable_x64
from ..params.registry import ModelRegistry
from ..physics.cib.emissivity import CIBEmissivity, evaluate_cib_emissivity
from ..physics.cib.observables import mean_emissivity
from ..physics.galaxy.models import HOD_REGISTRY, HODObject, HODOccupation
from ..physics.galaxy.observables import (
    galaxy_number_density,
    normalize_occupation_to_dndz,
)
from .base import TracerHaloKernel
from .surveys import GalaxySurvey, galaxy_windows
from .windows import (
    _check_bool_flag,
    _check_concrete,
    cib_window,
    cmb_lensing_window,
    magnification_window,
)

enable_x64()

VALID_MATTER_MODELS: tuple[str, ...] = ("halo_model", "halofit")

# Planck HFI CIB color corrections in the nu * I_nu = const convention.
# Provenance: Maniyar+2021 (A&A 645, A40, p. 9 para 1); pre-JAX analysis/pipeline.py:102-110.
PLANCK_CIB_COLOR_CORRECTIONS: dict[float, float] = {
    100.0: 1.076,
    143.0: 1.017,
    217.0: 1.119,
    353.0: 1.097,
    545.0: 1.068,
    857.0: 0.995,
}


def planck_color_corrections(nu_eff_ghz: Sequence[float]) -> Array:
    """Return Planck HFI CIB color-correction factors ``(Nnu,)`` [``nu I_nu = const``]."""
    if not nu_eff_ghz:
        raise ValueError("nu_eff_ghz must be a non-empty sequence of Planck HFI frequencies [GHz].")
    vals: list[float] = []
    for f in nu_eff_ghz:
        key = float(f)
        if key not in PLANCK_CIB_COLOR_CORRECTIONS:
            raise ValueError(
                f"No Planck CIB color correction for {f!r} GHz; "
                f"available channels: {sorted(PLANCK_CIB_COLOR_CORRECTIONS)}."
            )
        vals.append(PLANCK_CIB_COLOR_CORRECTIONS[key])
    return jnp.asarray(vals, dtype=jnp.float64)


# Safely above sqrt(finfo(float64).tiny) ~ 1.49e-154 so XLA's (A/d)/d -> A/(d*d)
# algebraic rewrite cannot flush d*d to 0 under CPU DAZ/FTZ (Claude F3).
_DENOM_ZERO_TOL: float = 2.0 * float(jnp.sqrt(jnp.finfo(jnp.float64).tiny))


def _safe_divide_norm(num: Array, denom: Array, *, square: bool = False) -> Array:
    """Divide ``num`` by ``denom`` (or ``denom**2`` sequentially) with safe AD.

    Returns ``0.0`` where ``denom < _DENOM_ZERO_TOL`` (``~2.98e-154``, i.e.
    zero support on narrow-Gaussian ``n(z)`` tails or zero emissivity, immune
    to XLA ``(A/d)/d -> A/(d*d)`` reassociation under CPU DAZ/FTZ) and ``NaN``
    where ``num`` is non-finite, ``denom < 0``, ``denom`` is non-finite, or the
    quotient overflows/becomes non-finite, isolating sibling gradients under
    reverse-mode AD.
    """
    n_raw = jax.lax.stop_gradient(num)
    d_raw = jax.lax.stop_gradient(denom)
    bad = (~jnp.isfinite(n_raw)) | (~jnp.isfinite(d_raw)) | (d_raw < 0.0)
    zero = (~bad) & (d_raw < _DENOM_ZERO_TOL)
    safe_num = jnp.where(bad | zero, 0.0, num)
    safe_den = jnp.where(bad | zero, 1.0, denom)
    res = (safe_num / safe_den) / safe_den if square else (safe_num / safe_den)
    bad_res = bad | (~jnp.isfinite(jax.lax.stop_gradient(res)))
    safe_res = jnp.where(bad_res, 0.0, res)
    return jnp.where(bad_res, jnp.nan, jnp.where(zero, 0.0, safe_res))


def _resolve_u_sat(
    grid: CosmologyGrid,
    structure: HaloStructure,
    profile: str | ArrayLike,
    profile_params: Mapping[str, Any] | None,
    profile_registry: ModelRegistry[ProfileFn],
) -> Array:
    """Evaluate or validate satellite Fourier profile ``u_sat`` of shape ``(Nk, NMh, Nz)``."""
    if isinstance(profile, str):
        u_sat = evaluate_profile(
            profile, grid, structure, profile_params, registry=profile_registry
        )
    else:
        u_sat = jnp.asarray(profile, dtype=jnp.float64)
    expected = (grid.Nk, grid.NMh, grid.Nz)
    if u_sat.shape != expected:
        raise ValueError(f"u_sat must have shape {expected}, got {u_sat.shape}.")
    return u_sat


def _resolve_color_correction(
    color_correction: str | ArrayLike | None,
    n_nu: int,
    nu_eff_ghz: tuple[float, ...] | None,
) -> Array | None:
    if color_correction is None:
        return None
    if isinstance(color_correction, str):
        if color_correction != "planck":
            raise ValueError(
                f"color_correction string must be 'planck', got {color_correction!r}."
            )
        if nu_eff_ghz is None:
            raise ValueError(
                "color_correction='planck' requires emissivity.nu_eff_ghz to be set."
            )
        return planck_color_corrections(nu_eff_ghz)
    cc = jnp.asarray(color_correction, dtype=jnp.float64)
    if cc.shape != (n_nu,):
        raise ValueError(f"color_correction must have shape ({n_nu},), got {cc.shape}.")
    cc_raw = jax.lax.stop_gradient(cc)
    _check_concrete((~jnp.isfinite(cc_raw)) | (cc_raw <= 0.0), "color_correction must be finite and > 0.")
    return cc


def _resolve_shot_noise_matrix(shot_noise: ArrayLike | None, n_nu: int) -> Array | None:
    if shot_noise is None:
        return None
    sn = jnp.asarray(shot_noise, dtype=jnp.float64)
    if sn.ndim == 1:
        if sn.shape != (n_nu,):
            raise ValueError(f"1D shot_noise must have shape ({n_nu},), got {sn.shape}.")
        sn_mat = jnp.diag(sn)
    elif sn.ndim == 2:
        if sn.shape != (n_nu, n_nu):
            raise ValueError(
                f"2D shot_noise must have shape ({n_nu}, {n_nu}), got {sn.shape}."
            )
        sn_mat = sn
        _check_concrete(
            jnp.abs(sn_mat - sn_mat.T) > 1e-12 * (1.0 + jnp.abs(sn_mat)),
            "2D shot_noise matrix must be symmetric.",
        )
    else:
        raise ValueError(
            f"shot_noise must be 1D ({n_nu},) or 2D ({n_nu}, {n_nu}), got shape {sn.shape}."
        )
    _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(sn_mat)), "shot_noise must be finite.")
    return sn_mat


def _build_matter_halo_kernel(
    grid: CosmologyGrid,
    *,
    structure: HaloStructure | None,
    matter_model: str,
    u_m: ArrayLike | None,
    pk_nl: ArrayLike | None,
) -> TracerHaloKernel:
    """Build total-matter ``TracerHaloKernel`` for ``"halo_model"`` or ``"halofit"``."""
    if matter_model not in VALID_MATTER_MODELS:
        raise ValueError(
            f"matter_model must be one of {VALID_MATTER_MODELS}, got {matter_model!r}. "
            "(Purely linear P_mm is intentionally not supported for lensing/magnification; "
            "use 'halo_model' or CAMB 'halofit'.)"
        )
    if matter_model == "halofit":
        if structure is not None or u_m is not None:
            raise ValueError(
                "matter_model='halofit' does not use 'structure' or 'u_m'; "
                "omit them or pass matter_model='halo_model'."
            )
        src = grid.pk_nl_grid if pk_nl is None else pk_nl
        if src is None:
            raise ValueError(
                "matter_model='halofit' requires grid.pk_nl_grid (construct Cosmology "
                "with compute_pk_nl=True) or an explicit pk_nl array of shape (Nk, Nz)."
            )
        pk_a = jnp.asarray(src, dtype=jnp.float64)
        if pk_a.shape != (grid.Nk, grid.Nz):
            raise ValueError(
                f"pk_nl must have shape {(grid.Nk, grid.Nz)}, got {pk_a.shape}."
            )
        pk_raw = jax.lax.stop_gradient(pk_a)
        bad_pk = (~jnp.isfinite(pk_raw)) | (pk_raw <= 0.0)
        _check_concrete(
            bad_pk,
            "pk_nl must be finite and strictly positive (> 0).",
        )
        safe_pk = jnp.where(bad_pk, jnp.nan, jnp.where(bad_pk, 1.0, pk_a))
        return TracerHaloKernel(kind="nonlinear_field", pk_nl=safe_pk)

    if pk_nl is not None:
        raise ValueError(
            "matter_model='halo_model' does not accept 'pk_nl'; "
            "omit pk_nl or pass matter_model='halofit'."
        )
    if structure is None:
        raise ValueError("matter_model='halo_model' requires a HaloStructure instance.")
    if not isinstance(structure, HaloStructure):
        raise TypeError(f"structure must be a HaloStructure, got {type(structure).__name__}.")
    if structure.b_h.shape != (grid.NMh, grid.Nz):
        raise ValueError(
            f"HaloStructure.b_h shape {structure.b_h.shape} does not match "
            f"grid (NMh, Nz)={(grid.NMh, grid.Nz)}."
        )
    if u_m is None:
        u_arr = nfw_profile(grid, structure)
    else:
        u_arr = jnp.asarray(u_m, dtype=jnp.float64)
        if u_arr.shape != (grid.Nk, grid.NMh, grid.Nz):
            raise ValueError(
                f"u_m must have shape {(grid.Nk, grid.NMh, grid.Nz)}, got {u_arr.shape}."
            )

    # Active grid total-matter density -> exact h-invariance and exact
    # Massara+2014 (1 - f_nu) scaling when sum m_nu > 0.
    rho_m0 = jnp.asarray(grid.mean_density0_grid, dtype=jnp.float64)
    mh = jnp.asarray(grid.Mh, dtype=jnp.float64)
    hmf = jnp.asarray(grid.hmf_grid, dtype=jnp.float64)
    bh = jnp.asarray(structure.b_h, dtype=jnp.float64)
    wm = jnp.asarray(grid.w_log10Mh, dtype=jnp.float64)

    bad_rho = (~jnp.isfinite(jax.lax.stop_gradient(rho_m0))) | (
        jax.lax.stop_gradient(rho_m0) <= 0.0
    )
    _check_concrete(bad_rho, "grid.mean_density0_grid must be finite and strictly positive.")
    bad_mh = (~jnp.isfinite(jax.lax.stop_gradient(mh))) | (jax.lax.stop_gradient(mh) <= 0.0)
    bad_u = ~jnp.isfinite(jax.lax.stop_gradient(u_arr))

    safe_rho = jnp.where(bad_rho, 1.0, rho_m0)
    safe_mh = jnp.where(bad_mh, 0.0, mh)
    m_over_rho = safe_mh / safe_rho  # (NMh,)
    bad_mr = bad_rho | bad_mh | (~jnp.isfinite(jax.lax.stop_gradient(m_over_rho)))
    safe_mr = jnp.where(bad_mr, 0.0, m_over_rho)
    safe_u = jnp.where(bad_u, 0.0, u_arr)
    u_cont_raw = safe_mr[None, :, None] * safe_u
    bad_uc = bad_mr[None, :, None] | bad_u | (~jnp.isfinite(jax.lax.stop_gradient(u_cont_raw)))
    u_cont = jnp.where(bad_uc, jnp.nan, jnp.where(bad_uc, 0.0, u_cont_raw))[None, :, :, :]

    # Unresolved low-mass counterterm A(z) = 1 - int HMF (M_h / rho_m0) b_h dlog10Mh
    # (Cacciato+2012 / van den Bosch+2013 / Asgari+2023 Eq. 13; assumes I_res0 <= 1).
    bad_hmf = ~jnp.isfinite(jax.lax.stop_gradient(hmf))
    bad_bh = ~jnp.isfinite(jax.lax.stop_gradient(bh))
    bad_mz = bad_hmf | bad_bh | bad_mr[:, None]
    bad_wm = ~jnp.isfinite(jax.lax.stop_gradient(wm))
    safe_hmf = jnp.where(bad_mz, 0.0, hmf)
    safe_bh = jnp.where(bad_mz, 0.0, bh)
    safe_mr_2d = jnp.where(bad_mz, 0.0, safe_mr[:, None])
    safe_wm = jnp.where(bad_wm, 0.0, wm)
    hmf_mr = safe_hmf * safe_mr_2d
    bad_hmf_mr = bad_mz | (~jnp.isfinite(jax.lax.stop_gradient(hmf_mr)))
    safe_hmf_mr = jnp.where(bad_hmf_mr, 0.0, hmf_mr)
    i_res0 = jnp.einsum("mz,mz,m->z", safe_hmf_mr, safe_bh, safe_wm)
    bad_ct = (
        jnp.any(bad_hmf_mr, axis=0)
        | jnp.any(bad_wm)
        | bad_rho
        | (~jnp.isfinite(jax.lax.stop_gradient(i_res0)))
    )
    safe_ires = jnp.where(bad_ct, 0.0, i_res0)
    counterterm_1d = jnp.where(bad_ct, jnp.nan, 1.0 - safe_ires)
    try:
        ct_min = float(jnp.min(jnp.where(bad_ct, 0.0, counterterm_1d)))
        if ct_min < 0.0:
            warnings.warn(
                f"Matter 2-halo counterterm A(z) is negative (min={ct_min:.4g}, "
                "resolved bias integral I_res0 > 1.0); check HMF/mass-grid normalization. "
                "Preserving A(z) = 1 - I_res0 without clamping so I_m(k -> 0) = 1.",
                UserWarning,
                stacklevel=3,
            )
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        pass
    counterterm = counterterm_1d[None, :]  # (1, Nz)
    return TracerHaloKernel(
        kind="continuous",
        u_cont=u_cont,
        i2h_counterterm=counterterm,
        structure_use_cb=structure.use_cb,
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GalaxyTracer:
    """Immutable pure-JAX discrete galaxy overdensity tracer.

    Stores physical window ``W_g(z)`` ``(Nz,)``, evaluated (and optionally
    ``dndz_per_deg2``-normalized) :class:`HODOccupation`, mean comoving number
    density ``nbar_g(z)`` ``(Nz,)``, satellite Fourier profile ``u_sat``
    ``(Nk, NMh, Nz)``, and factored :class:`TracerHaloKernel` carrying exact
    ``strict_conformity`` pair moments ``cen_sat_pairs`` / ``sat_sat_pairs``.

    Note:
        Cross-correlations with :class:`CIBTracer` treat galaxy occupation and
        CIB halo emissivity as conditionally independent given ``M_h`` in this
        release (future-version ELG-CIB cross-conformity tracked in
        ``docs/LEGACY_PHYSICS_LEDGER.md``).
    """

    W_g: Array
    occupation: HODOccupation
    nbar_g: Array
    halo_kernel: TracerHaloKernel
    W_mu: Array | None = None
    shot_noise: Array | None = None
    use_cb: bool = True
    use_little_h: bool = False
    name: str = "galaxy"

    @property
    def u_sat(self) -> Array:
        """Satellite Fourier profile ``u(k, M_h, z)`` delegating to ``halo_kernel``."""
        assert self.halo_kernel.u_sat is not None
        return self.halo_kernel.u_sat

    @property
    def kind(self) -> str:
        return self.halo_kernel.kind

    @property
    def n_channels(self) -> int:
        return 1

    @property
    def is_multichannel(self) -> bool:
        return False

    @property
    def W(self) -> Array:
        return self.W_g

    @property
    def W_2d(self) -> Array:
        return self.W_g[None, :]

    @property
    def color_correction(self) -> Array | None:
        return None

    @property
    def color_correct_shot_noise(self) -> bool:
        return False

    @property
    def strict_conformity(self) -> bool:
        return self.occupation.strict_conformity

    @property
    def has_magnification(self) -> bool:
        return self.W_mu is not None

    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[bool, bool, str]]:
        children = (
            self.W_g,
            self.occupation,
            self.nbar_g,
            self.halo_kernel,
            self.W_mu,
            self.shot_noise,
        )
        return children, (self.use_cb, self.use_little_h, self.name)

    @classmethod
    def tree_unflatten(
        cls, aux: tuple[bool, bool, str], children: tuple[Any, ...]
    ) -> "GalaxyTracer":
        obj = object.__new__(cls)
        object.__setattr__(obj, "W_g", children[0])
        object.__setattr__(obj, "occupation", children[1])
        object.__setattr__(obj, "nbar_g", children[2])
        object.__setattr__(obj, "halo_kernel", children[3])
        object.__setattr__(obj, "W_mu", children[4])
        object.__setattr__(obj, "shot_noise", children[5])
        object.__setattr__(obj, "use_cb", aux[0])
        object.__setattr__(obj, "use_little_h", aux[1])
        object.__setattr__(obj, "name", aux[2])
        return obj

    @classmethod
    def from_occupation(
        cls,
        grid: CosmologyGrid,
        survey: GalaxySurvey,
        occupation: HODOccupation,
        u_sat: ArrayLike,
        *,
        normalize_to_dndz: bool | None = None,
        mag_alpha: ArrayLike | None = None,
        mag_s: ArrayLike | None = None,
        normalize_window: bool = False,
        shot_noise: ArrayLike | None = None,
        use_cb: bool = True,
        name: str | None = None,
    ) -> "GalaxyTracer":
        """Build a :class:`GalaxyTracer` from a survey, HOD occupation, and ``u_sat``."""
        if not isinstance(survey, GalaxySurvey):
            raise TypeError(f"survey must be a GalaxySurvey, got {type(survey).__name__}.")
        if not isinstance(occupation, HODOccupation):
            raise TypeError(
                f"occupation must be an HODOccupation, got {type(occupation).__name__}."
            )
        cb_flag = _check_bool_flag(use_cb, "use_cb")
        u_arr = jnp.asarray(u_sat, dtype=jnp.float64)
        expected_u = (grid.Nk, grid.NMh, grid.Nz)
        if u_arr.shape != expected_u:
            raise ValueError(f"u_sat must have shape {expected_u}, got {u_arr.shape}.")

        if normalize_to_dndz is None:
            if survey.has_dndz:
                occ_eff = normalize_occupation_to_dndz(
                    grid, occupation, dndz_per_deg2=survey.dndz_per_deg2
                )
            else:
                occ_eff = occupation
                if occupation.strict_conformity:
                    warnings.warn(
                        f"GalaxySurvey {survey.name!r} has no dndz_per_deg2; skipping "
                        "automatic HOD density normalization under strict_conformity=True. "
                        "Verify occupation amplitudes match the survey surface density.",
                        UserWarning,
                        stacklevel=2,
                    )
        else:
            norm_flag = _check_bool_flag(normalize_to_dndz, "normalize_to_dndz")
            if norm_flag:
                if not survey.has_dndz:
                    raise ValueError(
                        f"normalize_to_dndz=True requires survey {survey.name!r} to "
                        "carry dndz_per_deg2."
                    )
                occ_eff = normalize_occupation_to_dndz(
                    grid, occupation, dndz_per_deg2=survey.dndz_per_deg2
                )
            else:
                occ_eff = occupation

        wins = galaxy_windows(
            grid, survey, mag_alpha=mag_alpha, mag_s=mag_s, normalize=normalize_window
        )
        nbar_g = galaxy_number_density(grid, occ_eff)
        w_cen = _safe_divide_norm(occ_eff.ncen, nbar_g[None, :])[None, :, :]
        w_sat = _safe_divide_norm(occ_eff.nsat, nbar_g[None, :])[None, :, :]
        w_cs = _safe_divide_norm(occ_eff.cen_sat_pairs, nbar_g[None, :], square=True)[
            None, :, :
        ]
        w_ss = _safe_divide_norm(occ_eff.sat_sat_pairs, nbar_g[None, :], square=True)[
            None, :, :
        ]
        kernel = TracerHaloKernel(
            kind="discrete",
            w_cen=w_cen,
            w_sat=w_sat,
            u_sat=u_arr,
            w_cs_1h=w_cs,
            w_ss_1h=w_ss,
            structure_use_cb=cb_flag,
        )
        sn = None if shot_noise is None else jnp.asarray(shot_noise, dtype=jnp.float64)
        if sn is not None:
            if sn.shape not in ((), (1,)):
                raise ValueError(
                    f"GalaxyTracer shot_noise must be scalar () or shape (1,), got {sn.shape}."
                )
            _check_concrete(~jnp.isfinite(jax.lax.stop_gradient(sn)), "shot_noise must be finite.")
        return cls(
            W_g=wins.Wg,
            occupation=occ_eff,
            nbar_g=nbar_g,
            halo_kernel=kernel,
            W_mu=wins.Wmu,
            shot_noise=sn,
            use_cb=cb_flag,
            use_little_h=grid.use_little_h,
            name=survey.name if name is None else str(name),
        )

    @classmethod
    def from_model(
        cls,
        grid: CosmologyGrid,
        structure: HaloStructure,
        survey: GalaxySurvey,
        *,
        hod: str | HODObject = "DESI-ELG",
        hod_params: Mapping[str, Any] | None = None,
        strict_conformity: bool | None = None,
        allow_negative_alpha: bool = False,
        profile: str | ArrayLike = "mixed",
        profile_params: Mapping[str, Any] | None = None,
        normalize_to_dndz: bool | None = None,
        mag_alpha: ArrayLike | None = None,
        mag_s: ArrayLike | None = None,
        normalize_window: bool = False,
        shot_noise: ArrayLike | None = None,
        name: str | None = None,
        hod_registry: ModelRegistry[HODObject] = HOD_REGISTRY,
        profile_registry: ModelRegistry[ProfileFn] = HALO_PROFILE_REGISTRY,
    ) -> "GalaxyTracer":
        """Build a :class:`GalaxyTracer` directly from HOD and profile registries."""
        hod_obj = hod_registry.get(hod) if isinstance(hod, str) else hod
        if not isinstance(hod_obj, HODObject):
            raise TypeError(f"hod must be a registered name or HODObject, got {type(hod).__name__}.")
        occ = hod_obj.evaluate(
            grid,
            hod_params,
            strict_conformity=strict_conformity,
            allow_negative_alpha=allow_negative_alpha,
        )
        u_sat = _resolve_u_sat(grid, structure, profile, profile_params, profile_registry)
        return cls.from_occupation(
            grid,
            survey,
            occ,
            u_sat,
            normalize_to_dndz=normalize_to_dndz,
            mag_alpha=mag_alpha,
            mag_s=mag_s,
            normalize_window=normalize_window,
            shot_noise=shot_noise,
            use_cb=structure.use_cb,
            name=name,
        )

    def magnification_tracer(
        self,
        grid: CosmologyGrid,
        *,
        structure: HaloStructure | None = None,
        matter_model: str = "halofit",
        u_m: ArrayLike | None = None,
        pk_nl: ArrayLike | None = None,
        name: str | None = None,
    ) -> "MagnificationTracer":
        """Return a paired :class:`MagnificationTracer` built from ``self.W_mu``."""
        if self.use_little_h != grid.use_little_h:
            raise ValueError(
                f"Unit-basis mismatch: GalaxyTracer {self.name!r} has "
                f"use_little_h={self.use_little_h}, but grid has "
                f"use_little_h={grid.use_little_h}."
            )
        if self.W_mu is None:
            raise ValueError(
                f"GalaxyTracer {self.name!r} has no magnification kernel W_mu "
                "(pass mag_alpha or mag_s on the GalaxySurvey or constructor)."
            )
        return MagnificationTracer.from_window(
            grid,
            self.W_mu,
            structure=structure,
            matter_model=matter_model,
            u_m=u_m,
            pk_nl=pk_nl,
            name=f"{self.name}_mu" if name is None else name,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CIBTracer:
    """Immutable pure-JAX multi-channel discrete CIB overdensity tracer (Option 1A).

    Uses physical ``W_cib(nu, z) = jbar_nu(z) / (1 + z)`` ``(Nnu, Nz)`` and
    overdensity-normalized halo weights ``dj_cen / jbar``, ``dj_sub / jbar`` so
    all 3D spectra share uniform ``cMpc^3`` units and ``I_I(k -> 0) = b_eff^I``.

    Important:
        ``color_correction`` is **opt-in** and defaults to ``None`` (safe for
        non-Planck bands and unshifted legacy parity). Pass
        ``color_correction="planck"`` (or explicit positive factors) to apply
        color corrections — leaving it ``None`` keeps
        ``color_correct_shot_noise=True`` inactive.

    Note:
        Future-version ELG-CIB cross-conformity is tracked in
        ``docs/LEGACY_PHYSICS_LEDGER.md``.
    """

    W_cib: Array
    emissivity: CIBEmissivity
    jbar: Array
    halo_kernel: TracerHaloKernel
    color_correction: Array | None = None
    shot_noise: Array | None = None
    color_correct_shot_noise: bool = True
    nu_eff_ghz: tuple[float, ...] | None = None
    use_cb: bool = True
    use_little_h: bool = False
    name: str = "cib"

    @property
    def u_sat(self) -> Array:
        """Satellite Fourier profile ``u(k, M_h, z)`` delegating to ``halo_kernel``."""
        assert self.halo_kernel.u_sat is not None
        return self.halo_kernel.u_sat

    @property
    def kind(self) -> str:
        return self.halo_kernel.kind

    @property
    def n_channels(self) -> int:
        return int(self.W_cib.shape[-2])

    @property
    def is_multichannel(self) -> bool:
        return True

    @property
    def W(self) -> Array:
        return self.W_cib

    @property
    def W_2d(self) -> Array:
        return self.W_cib

    def tree_flatten(
        self,
    ) -> tuple[tuple[Any, ...], tuple[bool, tuple[float, ...] | None, bool, bool, str]]:
        children = (
            self.W_cib,
            self.emissivity,
            self.jbar,
            self.halo_kernel,
            self.color_correction,
            self.shot_noise,
        )
        aux = (
            self.color_correct_shot_noise,
            self.nu_eff_ghz,
            self.use_cb,
            self.use_little_h,
            self.name,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[bool, tuple[float, ...] | None, bool, bool, str],
        children: tuple[Any, ...],
    ) -> "CIBTracer":
        obj = object.__new__(cls)
        object.__setattr__(obj, "W_cib", children[0])
        object.__setattr__(obj, "emissivity", children[1])
        object.__setattr__(obj, "jbar", children[2])
        object.__setattr__(obj, "halo_kernel", children[3])
        object.__setattr__(obj, "color_correction", children[4])
        object.__setattr__(obj, "shot_noise", children[5])
        object.__setattr__(obj, "color_correct_shot_noise", aux[0])
        object.__setattr__(obj, "nu_eff_ghz", aux[1])
        object.__setattr__(obj, "use_cb", aux[2])
        object.__setattr__(obj, "use_little_h", aux[3])
        object.__setattr__(obj, "name", aux[4])
        return obj

    @classmethod
    def from_emissivity(
        cls,
        grid: CosmologyGrid,
        emissivity: CIBEmissivity,
        u_sat: ArrayLike,
        *,
        color_correction: str | ArrayLike | None = None,
        color_correct_shot_noise: bool = True,
        shot_noise: ArrayLike | None = None,
        use_cb: bool = True,
        name: str = "cib",
    ) -> "CIBTracer":
        """Build a :class:`CIBTracer` from precomputed :class:`CIBEmissivity` and ``u_sat``.

        Note: ``color_correction`` is opt-in (default ``None``, leaving
        ``color_correct_shot_noise=True`` inactive until ``"planck"`` or an
        explicit positive array is supplied).
        """
        if not isinstance(emissivity, CIBEmissivity):
            raise TypeError(
                f"emissivity must be a CIBEmissivity, got {type(emissivity).__name__}."
            )
        if emissivity.use_little_h != grid.use_little_h:
            raise ValueError(
                f"Unit-basis mismatch: emissivity.use_little_h={emissivity.use_little_h} "
                f"does not match grid.use_little_h={grid.use_little_h}."
            )
        cb_flag = _check_bool_flag(use_cb, "use_cb")
        cc_sn_flag = _check_bool_flag(color_correct_shot_noise, "color_correct_shot_noise")
        u_arr = jnp.asarray(u_sat, dtype=jnp.float64)
        expected_u = (grid.Nk, grid.NMh, grid.Nz)
        if u_arr.shape != expected_u:
            raise ValueError(f"u_sat must have shape {expected_u}, got {u_arr.shape}.")

        jbar = mean_emissivity(grid, emissivity)  # (Nnu, Nz)
        w_cib = cib_window(grid, jbar)  # (Nnu, Nz)
        w_cen = _safe_divide_norm(emissivity.dj_cen, jbar[:, None, :])
        w_sat = _safe_divide_norm(emissivity.dj_sub, jbar[:, None, :])
        kernel = TracerHaloKernel(
            kind="discrete",
            w_cen=w_cen,
            w_sat=w_sat,
            u_sat=u_arr,
            structure_use_cb=cb_flag,
        )

        n_nu = int(emissivity.n_bands)
        cc_arr = _resolve_color_correction(color_correction, n_nu, emissivity.nu_eff_ghz)
        sn_mat = _resolve_shot_noise_matrix(shot_noise, n_nu)
        return cls(
            W_cib=w_cib,
            emissivity=emissivity,
            jbar=jbar,
            halo_kernel=kernel,
            color_correction=cc_arr,
            shot_noise=sn_mat,
            color_correct_shot_noise=cc_sn_flag,
            nu_eff_ghz=emissivity.nu_eff_ghz,
            use_cb=cb_flag,
            use_little_h=grid.use_little_h,
            name=str(name),
        )

    @classmethod
    def from_model(
        cls,
        grid: CosmologyGrid,
        structure: HaloStructure,
        sed_provider: Any,
        *,
        sfr_model: str = "M21",
        sed_model: str | None = None,
        sfr_params: Mapping[str, Any] | None = None,
        sed_params: Mapping[str, Any] | None = None,
        ncen_ir: Any = None,
        ncen_ir_params: Mapping[str, Any] | None = None,
        profile: str | ArrayLike = "nfw",
        profile_params: Mapping[str, Any] | None = None,
        color_correction: str | ArrayLike | None = None,
        color_correct_shot_noise: bool = True,
        shot_noise: ArrayLike | None = None,
        name: str = "cib",
        profile_registry: ModelRegistry[ProfileFn] = HALO_PROFILE_REGISTRY,
        emissivity_kwargs: Mapping[str, Any] | None = None,
    ) -> "CIBTracer":
        """Build a :class:`CIBTracer` end-to-end from SFR/SED/profile registries.

        Note: ``color_correction`` is opt-in (default ``None``, leaving
        ``color_correct_shot_noise=True`` inactive until ``"planck"`` or an
        explicit positive array is supplied).
        """
        extra: dict[str, Any] = dict(emissivity_kwargs) if emissivity_kwargs is not None else {}
        eff_use_cb = _check_bool_flag(
            extra.setdefault("use_cb", structure.use_cb), "use_cb"
        )
        emissivity = evaluate_cib_emissivity(
            grid,
            sed_provider,
            sfr_model=sfr_model,
            sed_model=sed_model,
            sfr_params=sfr_params,
            sed_params=sed_params,
            ncen_ir=ncen_ir,
            ncen_ir_params=ncen_ir_params,
            **extra,
        )
        u_sat = _resolve_u_sat(grid, structure, profile, profile_params, profile_registry)
        return cls.from_emissivity(
            grid,
            emissivity,
            u_sat,
            color_correction=color_correction,
            color_correct_shot_noise=color_correct_shot_noise,
            shot_noise=shot_noise,
            use_cb=eff_use_cb,
            name=name,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class MagnificationTracer:
    """Immutable pure-JAX magnification bias tracer (total matter, ``use_cb=False``)."""

    W_mu: Array
    halo_kernel: TracerHaloKernel
    matter_model: str = "halofit"
    use_cb: bool = False
    use_little_h: bool = False
    name: str = "magnification"

    @property
    def kind(self) -> str:
        return self.halo_kernel.kind

    @property
    def n_channels(self) -> int:
        return 1

    @property
    def is_multichannel(self) -> bool:
        return False

    @property
    def W(self) -> Array:
        return self.W_mu

    @property
    def W_2d(self) -> Array:
        return self.W_mu[None, :]

    @property
    def color_correction(self) -> Array | None:
        return None

    @property
    def color_correct_shot_noise(self) -> bool:
        return False

    @property
    def shot_noise(self) -> Array | None:
        return None

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, TracerHaloKernel], tuple[str, bool, bool, str]]:
        return (self.W_mu, self.halo_kernel), (
            self.matter_model,
            self.use_cb,
            self.use_little_h,
            self.name,
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[str, bool, bool, str],
        children: tuple[Array, TracerHaloKernel],
    ) -> "MagnificationTracer":
        obj = object.__new__(cls)
        object.__setattr__(obj, "W_mu", children[0])
        object.__setattr__(obj, "halo_kernel", children[1])
        object.__setattr__(obj, "matter_model", aux[0])
        object.__setattr__(obj, "use_cb", aux[1])
        object.__setattr__(obj, "use_little_h", aux[2])
        object.__setattr__(obj, "name", aux[3])
        return obj

    @classmethod
    def from_window(
        cls,
        grid: CosmologyGrid,
        W_mu: ArrayLike,
        *,
        structure: HaloStructure | None = None,
        matter_model: str = "halofit",
        u_m: ArrayLike | None = None,
        pk_nl: ArrayLike | None = None,
        name: str = "magnification",
    ) -> "MagnificationTracer":
        """Build a :class:`MagnificationTracer` from a precomputed ``W_mu`` kernel."""
        w_arr = jnp.asarray(W_mu, dtype=jnp.float64)
        if w_arr.shape != (grid.Nz,):
            raise ValueError(f"W_mu must have shape ({grid.Nz},), got {w_arr.shape}.")
        kernel = _build_matter_halo_kernel(
            grid, structure=structure, matter_model=matter_model, u_m=u_m, pk_nl=pk_nl
        )
        return cls(
            W_mu=w_arr,
            halo_kernel=kernel,
            matter_model=matter_model,
            use_cb=False,
            use_little_h=grid.use_little_h,
            name=str(name),
        )

    @classmethod
    def from_survey(
        cls,
        grid: CosmologyGrid,
        survey: GalaxySurvey,
        *,
        structure: HaloStructure | None = None,
        mag_alpha: ArrayLike | None = None,
        mag_s: ArrayLike | None = None,
        normalize: bool = False,
        matter_model: str = "halofit",
        u_m: ArrayLike | None = None,
        pk_nl: ArrayLike | None = None,
        name: str | None = None,
    ) -> "MagnificationTracer":
        """Build a :class:`MagnificationTracer` directly from a :class:`GalaxySurvey`."""
        if not isinstance(survey, GalaxySurvey):
            raise TypeError(f"survey must be a GalaxySurvey, got {type(survey).__name__}.")
        if mag_alpha is None and mag_s is None:
            if survey.mag_alpha is None:
                raise ValueError(
                    f"GalaxySurvey {survey.name!r} has no mag_alpha; pass mag_alpha or mag_s."
                )
            w_mu = magnification_window(
                grid, survey.pz, mag_alpha=survey.mag_alpha, normalize=normalize
            )
        else:
            w_mu = magnification_window(
                grid, survey.pz, mag_alpha=mag_alpha, mag_s=mag_s, normalize=normalize
            )
        return cls.from_window(
            grid,
            w_mu,
            structure=structure,
            matter_model=matter_model,
            u_m=u_m,
            pk_nl=pk_nl,
            name=f"{survey.name}_mu" if name is None else name,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CMBLensingTracer:
    """Immutable pure-JAX CMB lensing convergence tracer (total matter, ``use_cb=False``)."""

    W_kappa: Array
    halo_kernel: TracerHaloKernel
    matter_model: str = "halofit"
    use_cb: bool = False
    use_little_h: bool = False
    name: str = "cmb_lensing"

    @property
    def kind(self) -> str:
        return self.halo_kernel.kind

    @property
    def n_channels(self) -> int:
        return 1

    @property
    def is_multichannel(self) -> bool:
        return False

    @property
    def W(self) -> Array:
        return self.W_kappa

    @property
    def W_2d(self) -> Array:
        return self.W_kappa[None, :]

    @property
    def color_correction(self) -> Array | None:
        return None

    @property
    def color_correct_shot_noise(self) -> bool:
        return False

    @property
    def shot_noise(self) -> Array | None:
        return None

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array, TracerHaloKernel], tuple[str, bool, bool, str]]:
        return (self.W_kappa, self.halo_kernel), (
            self.matter_model,
            self.use_cb,
            self.use_little_h,
            self.name,
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[str, bool, bool, str],
        children: tuple[Array, TracerHaloKernel],
    ) -> "CMBLensingTracer":
        obj = object.__new__(cls)
        object.__setattr__(obj, "W_kappa", children[0])
        object.__setattr__(obj, "halo_kernel", children[1])
        object.__setattr__(obj, "matter_model", aux[0])
        object.__setattr__(obj, "use_cb", aux[1])
        object.__setattr__(obj, "use_little_h", aux[2])
        object.__setattr__(obj, "name", aux[3])
        return obj

    @classmethod
    def from_grid(
        cls,
        grid: CosmologyGrid,
        *,
        structure: HaloStructure | None = None,
        chi_star: ArrayLike | None = None,
        matter_model: str = "halofit",
        u_m: ArrayLike | None = None,
        pk_nl: ArrayLike | None = None,
        name: str = "cmb_lensing",
    ) -> "CMBLensingTracer":
        """Build a :class:`CMBLensingTracer` on ``grid`` using ``cmb_lensing_window``."""
        w_kappa = cmb_lensing_window(grid, chi_star=chi_star)
        kernel = _build_matter_halo_kernel(
            grid, structure=structure, matter_model=matter_model, u_m=u_m, pk_nl=pk_nl
        )
        return cls(
            W_kappa=w_kappa,
            halo_kernel=kernel,
            matter_model=matter_model,
            use_cb=False,
            use_little_h=grid.use_little_h,
            name=str(name),
        )
