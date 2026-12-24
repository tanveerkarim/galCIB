"""Shared session-scoped pytest fixtures for pure-JAX galCIB test suites.

Centralizes CAMB cosmology construction so ``test/software/`` and
``test/physics/`` reuse precomputed :class:`CosmologyGrid` instances without
paying repeated CAMB initialization overhead.
"""

from pathlib import Path
import warnings

import numpy as np
import pytest

from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.sed import (
    BandpassSet,
    TabulatedSED,
    load_m21_planck_sed,
    load_planck_bandpasses,
)

enable_x64()

_REPO_ROOT = Path(__file__).resolve().parents[1]
_Z_CAMB = np.linspace(0.05, 4.0, 21)
_K_CAMB = np.logspace(-3, 1, 80)
_MH_CAMB = np.logspace(8, 15, 71)


@pytest.fixture(scope="session")
def camb_cosmo_mnu() -> Cosmology:
    """Default Astropy Planck18 (sum m_nu = 0.06 eV, use_little_h=False)."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning, message=r"Massive neutrinos active"
        )
        return Cosmology(_Z_CAMB, _K_CAMB, _MH_CAMB, use_little_h=False)


@pytest.fixture(scope="session")
def camb_grid_mnu(camb_cosmo_mnu: Cosmology) -> CosmologyGrid:
    """Pure-JAX CosmologyGrid for default Astropy Planck18 (use_little_h=False)."""
    return camb_cosmo_mnu.to_jax_grid()


@pytest.fixture(scope="session")
def camb_grid_mnu_h(camb_cosmo_mnu: Cosmology) -> CosmologyGrid:
    """Matching little-h Astropy Planck18 CosmologyGrid (use_little_h=True)."""
    h = float(camb_cosmo_mnu.h)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message=r"(use_little_h=True|Massive neutrinos active)",
        )
        cosmo_h = Cosmology(_Z_CAMB, _K_CAMB / h, _MH_CAMB * h, use_little_h=True)
    return cosmo_h.to_jax_grid()


@pytest.fixture(scope="session")
def camb_cosmo_massless() -> Cosmology:
    """Legacy massless Planck18 Cosmology (use_little_h=False) for parity tests."""
    return Cosmology(
        _Z_CAMB,
        _K_CAMB,
        _MH_CAMB,
        preset="planck18_massless",
        use_little_h=False,
        compute_pk_nl=False,
    )


@pytest.fixture(scope="session")
def camb_grid_massless(camb_cosmo_massless: Cosmology) -> CosmologyGrid:
    """Pure-JAX CosmologyGrid for massless Planck18 (use_little_h=False)."""
    return camb_cosmo_massless.to_jax_grid()


@pytest.fixture(scope="session")
def synthetic_grid() -> CosmologyGrid:
    """Fast zero-CAMB flat LCDM CosmologyGrid (use_little_h=False, h=0.6766)."""
    z = np.linspace(0.05, 3.5, 11)
    k = np.logspace(-2, 1, 15)
    Mh = np.logspace(8, 15, 29)
    H0, Om0, Ode0, Ob0 = 67.66, 0.3111, 0.6889, 0.04897
    Ocb0 = 0.30966
    Ez = np.sqrt(Om0 * (1.0 + z) ** 3 + Ode0)
    Hz = H0 * Ez
    c_km_s = 299792.458
    chi = np.cumsum(np.r_[z[0], np.diff(z)] * (c_km_s / Hz))
    Ob_z = Ob0 * (1.0 + z) ** 3 / (Ez * Ez)
    Om_z = Om0 * (1.0 + z) ** 3 / (Ez * Ez)
    Ocb_z = Ocb0 * (1.0 + z) ** 3 / (Ez * Ez)
    rho_c0 = 2.77536627e11 * (H0 / 100.0) ** 2
    return CosmologyGrid.from_arrays(
        z=z,
        k=k,
        Mh=Mh,
        chi=chi,
        Hz=Hz,
        H0=H0,
        Om0=Om0,
        Ode0=Ode0,
        Ob_z=Ob_z,
        Om_z=Om_z,
        Ocb0=Ocb0,
        Ocb_z=Ocb_z,
        mnu=0.06,
        rho_crit=rho_c0 * Ez * Ez,
        mean_density0=rho_c0 * Om0,
        mean_cb_density0=rho_c0 * Ocb0,
        pk_grid=np.ones((len(k), len(z))),
        pk_cb_grid=np.ones((len(k), len(z))),
        dlnpk_dlnk=np.zeros((len(k), len(z))),
        hmf_grid=np.ones((len(Mh), len(z))),
        use_little_h=False,
    )


@pytest.fixture(scope="session")
def synthetic_grid_h(synthetic_grid: CosmologyGrid) -> CosmologyGrid:
    """Matching little-h synthetic CosmologyGrid (use_little_h=True)."""
    h = float(synthetic_grid.h)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning, message=r"use_little_h=True"
        )
        return synthetic_grid.with_overrides(
            use_little_h=True,
            k=synthetic_grid.k / h,
            Mh=synthetic_grid.Mh * h,
            chi=synthetic_grid.chi * h,
            pk_grid=synthetic_grid.pk_grid * (h**3),
            pk_cb_grid=synthetic_grid.pk_cb_grid * (h**3),
            hmf_grid=synthetic_grid.hmf_grid / (h**3),
        )


@pytest.fixture(scope="session")
def planck_bandpasses_all() -> BandpassSet:
    """Exact native observed-frame Planck HFI bandpasses (all 6 channels)."""
    return load_planck_bandpasses(_REPO_ROOT / "data" / "minimal" / "filters")


@pytest.fixture(scope="session")
def planck_bandpasses_512() -> BandpassSet:
    """Compressed n_quad=512 Planck HFI bandpasses (353, 545, 857 GHz) for fast tests."""
    return load_planck_bandpasses(
        _REPO_ROOT / "data" / "minimal" / "filters",
        nu_obs=(353.0, 545.0, 857.0),
        n_quad=512,
    )


@pytest.fixture(scope="session")
def m21_planck_sed_all() -> TabulatedSED:
    """Tabulated Maniyar+2021 Planck HFI effective SEDs (all 6 channels)."""
    return load_m21_planck_sed(
        _REPO_ROOT / "data" / "minimal" / "cib" / "filtered_snu_planck.fits"
    )


@pytest.fixture(scope="session")
def legacy_parity_vectors() -> dict[str, np.ndarray]:
    """Pinned legacy NumPy baseline outputs captured prior to Option A removal."""
    path = _REPO_ROOT / "test" / "reference" / "legacy_parity_vectors.npz"
    with np.load(path) as data:
        return {k: np.asarray(data[k]) for k in data.files}
