from .cosmology import Cosmology, CosmologyGrid
from .survey import Survey
from .galaxy import HODModel, get_hod_model, register_hod_model  # legacy registration
from .physics.galaxy import (
    HOD_REGISTRY,
    GalaxySummary,
    HODObject,
    HODOccupation,
    comoving_volume_per_z_deg2,
    dndz_per_deg2_from_nbar,
    effective_galaxy_bias,
    evaluate_hod,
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
from .cib import get_sfr_model, get_snu_model
from .cib import CIBModel, SFRModel, SnuModel
from .satprofile import SatProfile
from .powerspectra import PkBuilder
from .analysis import AnalysisModel
from .numerics import enable_x64
from .params import ModelRegistry, ModelSpec, ParamSpec, load_config, save_config
from .halo import (
    HALO_PROFILE_REGISTRY,
    HaloStructure,
    compute_halo_structure,
    evaluate_profile,
    tinker08_hmf,
    tinker08_multiplicity,
)
from .tracers import (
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
    "Cosmology",
    "CosmologyGrid",
    "Survey",
    "HODModel",
    "HODObject",
    "HODOccupation",
    "HOD_REGISTRY",
    "evaluate_hod",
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
    "CIBModel",
    "SFRModel",
    "SnuModel",
    "SatProfile",
    "PkBuilder",
    "get_hod_model",
    "get_sfr_model",
    "get_snu_model",
    "register_hod_model",
    "AnalysisModel",
    "enable_x64",
    "ParamSpec",
    "ModelSpec",
    "ModelRegistry",
    "save_config",
    "load_config",
    "HaloStructure",
    "compute_halo_structure",
    "HALO_PROFILE_REGISTRY",
    "evaluate_profile",
    "tinker08_hmf",
    "tinker08_multiplicity",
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

__version__ = "0.1.0"
