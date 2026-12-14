"""Pure-JAX halo structure, bias, and Fourier-space halo profiles.

Separates cosmology-only halo quantities (:class:`HaloStructure`: ``r_delta``,
``c(M, z)``, ``r_s``, ``nu``, Tinker+2010 ``b_h``) from parameter-dependent
profiles (:data:`HALO_PROFILE_REGISTRY`: ``"nfw"``, ``"exp"``, ``"mixed"``,
extensible to future tSZ/kSZ gas profiles via :data:`ProfileFn`).
"""

from .profiles import (
    EXP_PROFILE_SPEC,
    HALO_PROFILE_REGISTRY,
    MIXED_PROFILE_SPEC,
    NFW_PROFILE_SPEC,
    ProfileFn,
    evaluate_profile,
    exp_profile,
    mixed_profile,
    nfw_profile,
    u_exp,
    u_mixed,
    u_nfw,
)
from .structure import (
    HaloStructure,
    compute_halo_structure,
    diemer_kravtsov_concentration,
    lagrangian_radius,
    peak_height_nu,
    r_delta,
    sigma_R,
    tinker10_bias,
    tophat_window,
)

__all__ = [
    "HaloStructure",
    "compute_halo_structure",
    "tophat_window",
    "lagrangian_radius",
    "r_delta",
    "sigma_R",
    "peak_height_nu",
    "diemer_kravtsov_concentration",
    "tinker10_bias",
    "u_nfw",
    "u_exp",
    "u_mixed",
    "nfw_profile",
    "exp_profile",
    "mixed_profile",
    "NFW_PROFILE_SPEC",
    "EXP_PROFILE_SPEC",
    "MIXED_PROFILE_SPEC",
    "ProfileFn",
    "HALO_PROFILE_REGISTRY",
    "evaluate_profile",
]
