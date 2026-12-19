"""Pure-JAX Limber radial window kernels and survey containers.

Houses probe-agnostic radial window kernels (galaxy clustering, magnification
bias, physical CIB emissivity kernel, CMB lensing convergence) and pure-JAX
survey pytrees decoupled from survey masks and NaMaster.
"""

from .windows import (
    GalaxySurvey,
    GalaxyWindows,
    cib_geometric_window,
    cib_window,
    cmb_lensing_window,
    galaxy_window,
    galaxy_windows,
    mag_alpha_from_s,
    mag_s_from_alpha,
    magnification_window,
    normalize_pz,
)

__all__ = [
    "GalaxySurvey",
    "GalaxyWindows",
    "cib_geometric_window",
    "cib_window",
    "cmb_lensing_window",
    "galaxy_window",
    "galaxy_windows",
    "mag_alpha_from_s",
    "mag_s_from_alpha",
    "magnification_window",
    "normalize_pz",
]
