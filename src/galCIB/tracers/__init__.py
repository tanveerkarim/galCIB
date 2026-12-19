"""Pure-JAX Limber radial window kernels, survey containers, and scalar tracers.

Houses probe-agnostic radial window kernels (galaxy clustering, magnification
bias, physical CIB emissivity kernel, CMB lensing convergence), pure-JAX
survey pytrees decoupled from survey masks and NaMaster, and generalized
scalar-field tracers (``GalaxyTracer``, ``CIBTracer``, ``MagnificationTracer``,
``CMBLensingTracer``) ready for ``powerspectra`` and future tSZ/kSZ extensions.
"""

from .base import (
    VALID_TRACER_KINDS,
    Tracer,
    TracerHaloKernel,
    tracer_one_halo_auto_power,
    tracer_two_halo_integral,
)
from .models import (
    PLANCK_CIB_COLOR_CORRECTIONS,
    VALID_MATTER_MODELS,
    CIBTracer,
    CMBLensingTracer,
    GalaxyTracer,
    MagnificationTracer,
    planck_color_corrections,
)
from .surveys import (
    GalaxySurvey,
    GalaxyWindows,
    galaxy_windows,
)
from .windows import (
    cib_geometric_window,
    cib_window,
    cmb_lensing_window,
    galaxy_window,
    mag_alpha_from_s,
    mag_s_from_alpha,
    magnification_window,
    normalize_pz,
)

__all__ = [
    "CIBTracer",
    "CMBLensingTracer",
    "GalaxySurvey",
    "GalaxyTracer",
    "GalaxyWindows",
    "MagnificationTracer",
    "PLANCK_CIB_COLOR_CORRECTIONS",
    "Tracer",
    "TracerHaloKernel",
    "VALID_MATTER_MODELS",
    "VALID_TRACER_KINDS",
    "cib_geometric_window",
    "cib_window",
    "cmb_lensing_window",
    "galaxy_window",
    "galaxy_windows",
    "mag_alpha_from_s",
    "mag_s_from_alpha",
    "magnification_window",
    "normalize_pz",
    "planck_color_corrections",
    "tracer_one_halo_auto_power",
    "tracer_two_halo_integral",
]
