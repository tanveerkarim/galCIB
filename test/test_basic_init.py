"""Smoke tests for top-level pure-JAX public API exports."""

import galCIB

_ACTIVE_EXPORTS = (
    "Cosmology",
    "CosmologyGrid",
    "HaloModel",
    "HaloStructure",
    "MassDefinition",
    "MassDefConversion",
    "compute_halo_structure",
    "convert_nfw_mass_def",
    "evaluate_profile",
    "evaluate_hod",
    "GalaxySurvey",
    "GalaxyTracer",
    "CIBTracer",
    "MagnificationTracer",
    "CMBLensingTracer",
    "power_spectrum_3d",
    "angular_power_spectrum",
    "limber_project",
    "observed_galaxy_auto_cl",
    "observed_galaxy_cib_cl",
    "gaussian_loglike",
    "fisher_matrix",
    "fisher_from_model",
    "ModelRegistry",
    "ModelSpec",
    "ParamSpec",
    "load_config",
    "save_config",
    "enable_x64",
)

_REMOVED_LEGACY_EXPORTS = (
    "Survey",
    "HODModel",
    "get_hod_model",
    "register_hod_model",
    "CIBModel",
    "SFRModel",
    "SnuModel",
    "get_sfr_model",
    "get_snu_model",
    "SatProfile",
    "PkBuilder",
    "AnalysisModel",
)


def test_can_import_galCIB_public_api():
    """Active pure-JAX API is exported and legacy Phase-1 symbols are removed."""
    exported = set(galCIB.__all__)
    ns = set(dir(galCIB))
    for sym in _ACTIVE_EXPORTS:
        assert sym in exported, f"Missing from galCIB.__all__: {sym}"
        assert sym in ns, f"Missing from dir(galCIB): {sym}"
    for sym in _REMOVED_LEGACY_EXPORTS:
        assert sym not in exported, f"Legacy symbol still in __all__: {sym}"
        assert sym not in ns, f"Legacy symbol still in dir(galCIB): {sym}"
