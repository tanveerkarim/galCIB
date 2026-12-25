"""Pure-JAX Galaxy Halo Occupation Distribution (HOD) models and observables.

Pure-JAX galaxy HOD models and observables, decoupled from survey geometry:

- Pure theoretical HOD models (:class:`HODObject`, :class:`HODOccupation`,
  :data:`HOD_REGISTRY`, :func:`evaluate_hod`, :func:`ncen_mhmq`,
  :func:`ncen_ghod`, :func:`nsat_elg`, :func:`ncen_zheng05`,
  :func:`nsat_zheng05`, :func:`evolving_log_mass_jax`).
- Angular redshift density scaling (:func:`comoving_volume_per_z_deg2`,
  :func:`resolve_dndz_per_deg2`, :func:`nbar_from_dndz_per_deg2`,
  :func:`dndz_per_deg2_from_nbar`, :func:`normalize_occupation_to_dndz`,
  :func:`rescale_hod_to_dndz`).
- Summary observables (:class:`GalaxySummary`, :func:`galaxy_dndz_per_deg2`,
  :func:`galaxy_number_density`, :func:`effective_galaxy_bias`,
  :func:`satellite_fraction`, :func:`mean_halo_mass`, :func:`galaxy_summary`).
"""

from .models import (
    DESI_ELG_HOD,
    DESI_ELG_HOD_SPEC,
    GHOD_HOD,
    GHOD_HOD_SPEC,
    HOD_REGISTRY,
    ZHENG05_HOD,
    ZHENG05_HOD_SPEC,
    HODComponentFn,
    HODObject,
    HODOccupation,
    evaluate_hod,
    evolving_log_mass_jax,
    ncen_ghod,
    ncen_mhmq,
    ncen_zheng05,
    nsat_elg,
    nsat_zheng05,
)
from .observables import (
    SR_PER_DEG2,
    GalaxySummary,
    comoving_volume_per_z_deg2,
    dndz_per_deg2_from_nbar,
    effective_galaxy_bias,
    galaxy_dndz_per_deg2,
    galaxy_number_density,
    galaxy_summary,
    mean_halo_mass,
    nbar_from_dndz_per_deg2,
    normalize_occupation_to_dndz,
    rescale_hod_to_dndz,
    resolve_dndz_per_deg2,
    satellite_fraction,
)

__all__ = [
    # Pure-JAX HOD theory (decoupled from survey dndz)
    "HODComponentFn",
    "HODOccupation",
    "HODObject",
    "DESI_ELG_HOD_SPEC",
    "GHOD_HOD_SPEC",
    "ZHENG05_HOD_SPEC",
    "DESI_ELG_HOD",
    "GHOD_HOD",
    "ZHENG05_HOD",
    "HOD_REGISTRY",
    "evolving_log_mass_jax",
    "ncen_ghod",
    "ncen_mhmq",
    "nsat_elg",
    "ncen_zheng05",
    "nsat_zheng05",
    "evaluate_hod",
    # Angular density scaling & summary observables
    "SR_PER_DEG2",
    "GalaxySummary",
    "comoving_volume_per_z_deg2",
    "resolve_dndz_per_deg2",
    "nbar_from_dndz_per_deg2",
    "dndz_per_deg2_from_nbar",
    "galaxy_dndz_per_deg2",
    "galaxy_number_density",
    "effective_galaxy_bias",
    "satellite_fraction",
    "mean_halo_mass",
    "galaxy_summary",
    "normalize_occupation_to_dndz",
    "rescale_hod_to_dndz",
]
