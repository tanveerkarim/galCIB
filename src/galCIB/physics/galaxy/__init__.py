"""Pure-JAX Galaxy Halo Occupation Distribution (HOD) theoretical models.

Decoupled from survey geometry and legacy NumPy ``galCIB.galaxy``:

- Pure theoretical HOD models (:class:`HODObject`, :class:`HODOccupation`,
  :data:`HOD_REGISTRY`, :func:`evaluate_hod`, :func:`ncen_mhmq`,
  :func:`ncen_ghod`, :func:`nsat_elg`, :func:`ncen_zheng05`,
  :func:`nsat_zheng05`, :func:`evolving_log_mass_jax`).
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
]
