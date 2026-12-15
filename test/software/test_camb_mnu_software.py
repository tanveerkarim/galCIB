"""Software-level unit tests for branch ``feat/camb-mnu-cosmology``.

Covers API contracts, schemas, array shapes, ``float64`` dtypes, warning and
error handling, serialization, purity/immutability, import hygiene, and
``jax.jit`` / ``jax.vmap`` / ``jax.eval_shape`` stability for:

1. ``galCIB.cosmology.cosmology`` (CAMB backend, presets, massive neutrinos,
   Astropy interop, custom ``hmf_grid``, edge grid sizes, I/O, zero Colossus).
2. ``galCIB.cosmology.grid`` (massive-neutrino fields, 2D/1D ``dlnpk_dlnk``,
   validation, ``CosmologyGrid.with_overrides``).
3. ``galCIB.halo.structure`` (``dln_tophat_window_dlnx``,
   ``sigma_R_and_dln_sigma_dlnM``, ``tinker08_multiplicity``, ``tinker08_hmf``,
   custom ``b_h`` override on ``compute_halo_structure`` /
   ``HaloStructure.from_cosmology_grid``, JIT/vmap/eval_shape).
"""

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
import warnings

from astropy import units as u
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM, Planck18
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

import galCIB
import galCIB.cosmology as cosmo_pkg
import galCIB.cosmology.cosmology as cosmo_mod
import galCIB.halo as halo_pkg
import galCIB.halo.structure as structure_mod
from galCIB.cosmology import COSMOLOGY_PRESETS, Cosmology, CosmologyGrid
from galCIB.halo import (
    HaloStructure,
    compute_halo_structure,
    diemer_kravtsov_concentration,
    dln_tophat_window_dlnx,
    lagrangian_radius,
    r_delta,
    sigma_R,
    sigma_R_and_dln_sigma_dlnM,
    tinker08_hmf,
    tinker08_multiplicity,
)
from galCIB.numerics import enable_x64
from galCIB.satprofile import SatProfile


# ---------------------------------------------------------------------------
# Shared tiny grids & module-scoped CAMB fixtures (fast CPU execution)
# ---------------------------------------------------------------------------

_TINY_ZS = np.array([0.5, 1.0, 1.5], dtype=np.float64)
_TINY_KS = np.geomspace(1e-2, 1.0, 8, dtype=np.float64)
_TINY_MH = np.geomspace(1e11, 1e14, 4, dtype=np.float64)
_FAST_KMAX = 1.5


def _make_synthetic_grid_kwargs(
    nz: int = 3,
    nk: int = 6,
    nm: int = 4,
    *,
    use_little_h: bool = False,
    massive_nu: bool = False,
    dlnpk_2d: bool = True,
) -> dict:
    """Return minimal, physically sensible synthetic CosmologyGrid inputs."""
    z = np.linspace(0.2, 1.4, nz, dtype=np.float64)
    k = np.geomspace(1e-2, 10.0, nk, dtype=np.float64)
    mh = np.geomspace(1e11, 1e14, nm, dtype=np.float64)
    chi = 800.0 + 1800.0 * z
    hz = 67.66 * np.sqrt(0.3111 * (1.0 + z) ** 3 + 0.6889)
    pk_k = 5e3 * (k / 0.05) ** (-1.5)
    pk_grid = pk_k[:, None] / ((1.0 + z[None, :]) ** 2)
    if dlnpk_2d:
        slope_k = np.linspace(0.8, -2.2, nk, dtype=np.float64)
        dlnpk = slope_k[:, None] - 0.05 * z[None, :]
    else:
        dlnpk = np.linspace(0.8, -2.2, nk, dtype=np.float64)

    kwargs: dict = {
        "z": z,
        "k": k,
        "Mh": mh,
        "chi": chi,
        "Hz": hz,
        "H0": 67.66,
        "Om0": 0.3111 if massive_nu else 0.30966,
        "Ode0": 0.6889 if massive_nu else 0.69034,
        "Ob_z": np.full(nz, 0.049, dtype=np.float64),
        "Om_z": np.linspace(0.45, 0.85, nz, dtype=np.float64),
        "rho_crit": np.linspace(1.5e11, 5.0e11, nz, dtype=np.float64),
        "mean_density0": 3.95e10,
        "pk_grid": pk_grid,
        "dlnpk_dlnk": dlnpk,
        "hmf_grid": np.full((nm, nz), 1e-4, dtype=np.float64),
        "use_little_h": use_little_h,
    }
    if massive_nu:
        kwargs.update(
            {
                "pk_cb_grid": pk_grid * 1.04,
                "Ocb0": 0.30966,
                "Onu0": 0.00144,
                "Ocb_z": np.linspace(0.448, 0.846, nz, dtype=np.float64),
                "Onu_z": np.linspace(0.002, 0.004, nz, dtype=np.float64),
                "mean_cb_density0": 3.93e10,
                "mnu": 0.06,
            }
        )
    return kwargs


@pytest.fixture
def synthetic_grid() -> CosmologyGrid:
    """Tiny massless synthetic CosmologyGrid with 2D dlnpk_dlnk."""
    enable_x64()
    return CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs())


@pytest.fixture
def synthetic_mnu_grid() -> CosmologyGrid:
    """Tiny massive-neutrino synthetic CosmologyGrid."""
    enable_x64()
    return CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs(massive_nu=True))


@pytest.fixture(scope="module")
def default_planck18_bundle() -> tuple[Cosmology, list[warnings.WarningMessage]]:
    """Default Astropy Planck18 Cosmology (mnu=0.06) + captured init warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cosmo = Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, camb_kmax=_FAST_KMAX)
    return cosmo, caught


@pytest.fixture(scope="module")
def preset_planck18_bundle() -> (
    tuple[Cosmology, list[warnings.WarningMessage], np.ndarray]
):
    """Named preset='planck18' Cosmology with custom hmf_grid + captured warnings."""
    custom_hmf = (
        np.arange(1, _TINY_MH.size * _TINY_ZS.size + 1, dtype=np.float64).reshape(
            _TINY_MH.size, _TINY_ZS.size
        )
        * 1e-5
    )
    expected_hmf = custom_hmf.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cosmo = Cosmology(
            _TINY_ZS,
            _TINY_KS,
            _TINY_MH,
            preset="planck18",
            hmf_grid=custom_hmf,
            camb_kmax=_FAST_KMAX,
        )
    # Mutate caller array after init to verify Cosmology stored an isolated copy
    custom_hmf[:] = -999.0
    return cosmo, caught, expected_hmf


@pytest.fixture(scope="module")
def preset_massless_bundle() -> tuple[Cosmology, list[warnings.WarningMessage]]:
    """Named preset='planck18_massless' Cosmology + captured init warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cosmo = Cosmology(
            _TINY_ZS,
            _TINY_KS,
            _TINY_MH,
            preset="planck18_massless",
            camb_kmax=_FAST_KMAX,
        )
    return cosmo, caught


@pytest.fixture(scope="module")
def preset_massless_little_h(preset_massless_bundle) -> Cosmology:
    """Little-h twin of preset_massless_bundle at equivalent physical (k, Mh)."""
    ref_cosmo, _ = preset_massless_bundle
    h = ref_cosmo.h
    return Cosmology(
        _TINY_ZS,
        _TINY_KS / h,
        _TINY_MH * h,
        preset="planck18_massless",
        use_little_h=True,
        camb_kmax=_FAST_KMAX,
    )


# ===========================================================================
# 1. src/galCIB/cosmology/cosmology.py
# ===========================================================================


class TestCosmologyPresetsAndDefaults:
    def test_cosmology_presets_exported_and_schema(self):
        assert "COSMOLOGY_PRESETS" in cosmo_pkg.__all__
        assert cosmo_pkg.COSMOLOGY_PRESETS is COSMOLOGY_PRESETS
        assert set(COSMOLOGY_PRESETS.keys()) == {"planck18", "planck18_massless"}

        required_keys = {
            "H0",
            "Ob0",
            "Odm0",
            "mnu",
            "n_massive_neutrinos",
            "Neff",
            "Tcmb0",
            "Ok0",
            "w0",
            "wa",
            "sigma8",
            "ns",
        }
        for name, cfg in COSMOLOGY_PRESETS.items():
            assert required_keys.issubset(cfg.keys()), f"Missing keys in preset {name}"
        assert COSMOLOGY_PRESETS["planck18"]["mnu"] == pytest.approx(0.06)
        assert COSMOLOGY_PRESETS["planck18"]["n_massive_neutrinos"] == 1
        assert COSMOLOGY_PRESETS["planck18_massless"]["mnu"] == 0.0
        assert COSMOLOGY_PRESETS["planck18_massless"]["n_massive_neutrinos"] == 0

    def test_default_astropy_planck18_fields_and_warning(self, default_planck18_bundle):
        cosmo, caught = default_planck18_bundle
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) >= 1
        msg = " ".join(str(w.message) for w in user_warnings)
        assert "Massive neutrinos active" in msg
        assert "Astropy's cosmo.Om0" in msg
        assert "excludes Onu0" in msg
        assert "Ocb0" in msg

        nk, nm, nz = _TINY_KS.size, _TINY_MH.size, _TINY_ZS.size
        assert cosmo.mnu == pytest.approx(0.06)
        assert cosmo.n_massive_neutrinos == 1
        assert cosmo.H0 == pytest.approx(67.66)
        assert cosmo.h == pytest.approx(0.6766)
        assert cosmo.sigma8 == pytest.approx(0.8102)
        assert cosmo.ns == pytest.approx(0.9665)
        assert cosmo.use_little_h is False
        assert cosmo.camb_pk_scale == pytest.approx(
            (cosmo.sigma8 / cosmo.camb_results.get_sigma8_0()) ** 2, rel=1e-14
        )

        assert cosmo.Onu0 > 0.0
        assert cosmo.Om0 == pytest.approx(cosmo.Ocb0 + cosmo.Onu0, rel=1e-12)
        assert cosmo.Om0 > cosmo.Ocb0
        assert cosmo.mean_density0 > cosmo.mean_cb_density0
        npt.assert_allclose(cosmo.Om_z, cosmo.Ocb_z + cosmo.Onu_z, rtol=1e-12)
        assert np.all(cosmo.Onu_z > 0.0)

        assert cosmo.pk_grid.shape == (nk, nz)
        assert cosmo.pk_cb_grid.shape == (nk, nz)
        assert cosmo.dlnpk_dlnk.shape == (nk, nz)
        assert cosmo.hmf_grid.shape == (nm, nz)
        for arr in (
            cosmo.pk_grid,
            cosmo.pk_cb_grid,
            cosmo.dlnpk_dlnk,
            cosmo.hmf_grid,
            cosmo.Hz,
            cosmo.chi,
            cosmo.dchi_dz,
            cosmo.Ob_z,
            cosmo.Ocb_z,
            cosmo.Onu_z,
            cosmo.Om_z,
            cosmo.rho_crit,
        ):
            assert arr.dtype == np.float64
            assert np.all(np.isfinite(arr))
        assert not np.allclose(cosmo.pk_grid, cosmo.pk_cb_grid)

    def test_preset_planck18_warning_and_attributes(self, preset_planck18_bundle):
        cosmo, caught, _ = preset_planck18_bundle
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        msg = str(user_warnings[0].message)
        assert "Massive neutrinos active" in msg
        assert "Astropy's cosmo.Om0" not in msg
        assert cosmo.preset == "planck18"
        assert cosmo.ns == pytest.approx(COSMOLOGY_PRESETS["planck18"]["ns"])
        assert cosmo.camb_pk_scale == pytest.approx(
            (cosmo.sigma8 / cosmo.camb_results.get_sigma8_0()) ** 2, rel=1e-14
        )
        assert cosmo.mnu == pytest.approx(0.06)
        assert cosmo.n_massive_neutrinos == 1
        assert cosmo.Onu0 > 0.0

    def test_preset_planck18_massless_no_warning_and_cb_equals_mm(
        self, preset_massless_bundle
    ):
        cosmo, caught = preset_massless_bundle
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings == []
        assert cosmo.preset == "planck18_massless"
        assert cosmo.mnu == 0.0
        assert cosmo.n_massive_neutrinos == 0
        assert cosmo.Onu0 == 0.0
        assert cosmo.Om0 == pytest.approx(cosmo.Ocb0, rel=1e-14)
        assert cosmo.mean_density0 == pytest.approx(cosmo.mean_cb_density0, rel=1e-14)
        npt.assert_allclose(cosmo.Onu_z, 0.0, atol=1e-15)
        npt.assert_array_equal(cosmo.pk_cb_grid, cosmo.pk_grid)


class TestCosmologyAstropyAndOverrides:
    def test_custom_astropy_flat_lambda_cdm_massless_and_As_override(self):
        astro = FlatLambdaCDM(H0=70.0, Om0=0.3, Ob0=0.05, Tcmb0=2.7255)
        custom_hmf = np.full((_TINY_MH.size, _TINY_ZS.size), 1e-4, dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cosmo = Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                astropy_cosmo=astro,
                As=2.1e-9,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings == []
        assert cosmo.H0 == pytest.approx(70.0)
        assert cosmo.As == pytest.approx(2.1e-9)
        assert np.isfinite(cosmo.sigma8) and cosmo.sigma8 > 0.0
        assert cosmo.mnu == 0.0
        assert cosmo.n_massive_neutrinos == 0
        assert cosmo.Onu0 == 0.0
        assert cosmo.Om0 == pytest.approx(0.3, rel=1e-4)

    def test_custom_astropy_ob0_none_raises(self):
        # Explicit Ob0=None attribute on an astropy-like cosmology raises ValueError
        mock_cosmo = SimpleNamespace(
            H0=70.0 * u.km / u.s / u.Mpc,
            Ob0=None,
            Odm0=0.3,
            Om0=0.3,
            Tcmb0=2.7255 * u.K,
            Neff=3.046,
            Ok0=0.0,
            m_nu=None,
        )
        with pytest.raises(ValueError, match="Ob0"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, astropy_cosmo=mock_cosmo)

    def test_custom_astropy_flat_lambda_cdm_omitted_ob0_raises(self):
        # In Astropy >=7, FlatLambdaCDM(H0=70, Om0=0.3) sets Ob0=0.0 rather than None
        astro_no_ob = FlatLambdaCDM(H0=70.0, Om0=0.3)
        with pytest.raises(ValueError, match="Ob0"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, astropy_cosmo=astro_no_ob)

    def test_custom_astropy_unequal_mnu_hierarchies(self):
        # Fast extraction tests for normal, inverted, degenerate, and w0/wa
        normal = FlatLambdaCDM(
            H0=68.0,
            Om0=0.30,
            Ob0=0.049,
            Tcmb0=2.7255,
            m_nu=u.Quantity([0.0, 0.0086, 0.050], u.eV),
        )
        p_norm = cosmo_mod._extract_params_from_astropy(
            normal, mnu_override=None, n_massive_override=None
        )
        assert p_norm["neutrino_hierarchy"] == "normal"
        assert p_norm["n_massive_neutrinos"] == 2
        assert p_norm["mnu"] == pytest.approx(0.0586)

        inverted = FlatLambdaCDM(
            H0=68.0,
            Om0=0.30,
            Ob0=0.049,
            Tcmb0=2.7255,
            m_nu=u.Quantity([0.0, 0.049, 0.050], u.eV),
        )
        p_inv = cosmo_mod._extract_params_from_astropy(
            inverted, mnu_override=None, n_massive_override=None
        )
        assert p_inv["neutrino_hierarchy"] == "inverted"
        assert p_inv["n_massive_neutrinos"] == 2
        assert p_inv["mnu"] == pytest.approx(0.099)

        degenerate = FlatLambdaCDM(
            H0=68.0,
            Om0=0.30,
            Ob0=0.049,
            Tcmb0=2.7255,
            m_nu=u.Quantity([0.05, 0.05, 0.05], u.eV),
        )
        p_deg = cosmo_mod._extract_params_from_astropy(
            degenerate, mnu_override=None, n_massive_override=None
        )
        assert p_deg["neutrino_hierarchy"] == "degenerate"
        assert p_deg["n_massive_neutrinos"] == 3
        assert p_deg["mnu"] == pytest.approx(0.15)

        w0wa = Flatw0waCDM(H0=70.0, Om0=0.3, Ob0=0.05, w0=-0.9, wa=0.1)
        with pytest.warns(UserWarning, match="Tcmb0=0"):
            p_w = cosmo_mod._extract_params_from_astropy(
                w0wa, mnu_override=None, n_massive_override=None
            )
        assert p_w["w0"] == pytest.approx(-0.9)
        assert p_w["wa"] == pytest.approx(0.1)
        assert p_w["Tcmb0"] == pytest.approx(2.7255)  # fallback when Tcmb0 == 0

        # End-to-end CAMB initialization with unequal normal hierarchy
        custom_hmf = np.full((_TINY_MH.size, _TINY_ZS.size), 1e-4, dtype=np.float64)
        with pytest.warns(UserWarning, match="Massive neutrinos active"):
            cosmo = Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                astropy_cosmo=normal,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )
        assert cosmo.mnu == pytest.approx(0.0586)
        assert cosmo.n_massive_neutrinos == 2
        assert cosmo._cosmo_params["neutrino_hierarchy"] == "normal"
        assert cosmo.Onu0 > 0.0

    def test_explicit_mnu_and_n_massive_overrides(self):
        custom_hmf = np.full((_TINY_MH.size, _TINY_ZS.size), 1e-4, dtype=np.float64)
        # Override default Planck18 to mnu=0 -> auto sets n_massive_neutrinos=0, no warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cosmo0 = Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                mnu=0.0,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        assert cosmo0.mnu == 0.0
        assert cosmo0.n_massive_neutrinos == 0
        assert cosmo0.Onu0 == 0.0

        # Override massless preset with explicit mnu=0.12 and n_massive_neutrinos=3
        with pytest.warns(UserWarning, match="Massive neutrinos active"):
            cosmo3 = Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                mnu=0.12,
                n_massive_neutrinos=3,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )
        assert cosmo3.mnu == pytest.approx(0.12)
        assert cosmo3.n_massive_neutrinos == 3
        assert cosmo3.Onu0 > 0.0

    def test_sigma8_override_rescales_pk_linearly(self, preset_massless_bundle):
        ref_cosmo, _ = preset_massless_bundle
        custom_hmf = np.full((_TINY_MH.size, _TINY_ZS.size), 1e-4, dtype=np.float64)

        target_s8 = 0.85
        cosmo_s8 = Cosmology(
            _TINY_ZS,
            _TINY_KS,
            _TINY_MH,
            preset="planck18_massless",
            sigma8=target_s8,
            hmf_grid=custom_hmf,
            camb_kmax=_FAST_KMAX,
        )
        assert cosmo_s8.sigma8 == pytest.approx(target_s8)
        expected_scale = (target_s8 / ref_cosmo.sigma8) ** 2
        npt.assert_allclose(
            cosmo_s8.pk_grid, ref_cosmo.pk_grid * expected_scale, rtol=1e-10
        )


class TestCosmologyValidationErrors:
    def test_preset_and_astropy_cosmo_mutually_exclusive(self):
        with pytest.raises(ValueError, match="preset.*astropy_cosmo"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18",
                astropy_cosmo=Planck18,
            )

    def test_sigma8_and_As_mutually_exclusive(self):
        with pytest.raises(ValueError, match="sigma8.*As"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, sigma8=0.81, As=2.1e-9)

    def test_unknown_preset_raises(self):
        with pytest.raises(ValueError, match="Unknown cosmology preset"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="wmap9")

    @pytest.mark.parametrize("bad_mnu", [-0.06, float("nan"), float("inf")])
    def test_invalid_mnu_raises_on_default_and_preset(self, bad_mnu):
        with pytest.raises(ValueError, match="mnu"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, mnu=bad_mnu)
        with pytest.raises(ValueError, match="mnu"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18", mnu=bad_mnu)

    def test_mnu_zero_with_positive_n_massive_raises_default(self):
        with pytest.raises(ValueError, match="n_massive_neutrinos"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, mnu=0.0, n_massive_neutrinos=1)

    def test_mnu_positive_with_zero_n_massive_raises_default(self):
        with pytest.raises(ValueError, match="n_massive_neutrinos"):
            Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, mnu=0.06, n_massive_neutrinos=0)

    def test_mnu_zero_with_positive_n_massive_raises_preset(self):
        custom_hmf = np.ones((_TINY_MH.size, _TINY_ZS.size), dtype=np.float64)
        with pytest.raises(ValueError, match="n_massive_neutrinos"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                n_massive_neutrinos=1,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )

    def test_mnu_positive_with_zero_n_massive_raises_preset(self):
        custom_hmf = np.ones((_TINY_MH.size, _TINY_ZS.size), dtype=np.float64)
        with pytest.raises(ValueError, match="n_massive_neutrinos"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18",
                n_massive_neutrinos=0,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )

    @pytest.mark.parametrize(
        "bad_ks",
        [
            np.array([1.0, 0.5, 0.1]),  # decreasing
            np.array([0.1, 0.5, 0.5, 1.0]),  # duplicate
            np.array([0.0, 0.5, 1.0]),  # zero
            np.array([-0.1, 0.5, 1.0]),  # negative
            np.array([0.1, np.nan, 1.0]),  # non-finite
            np.array([0.1]),  # length < 2
            np.ones((2, 3)),  # 2D
        ],
    )
    def test_invalid_ks_raises(self, bad_ks):
        with pytest.raises(ValueError):
            Cosmology(_TINY_ZS, bad_ks, _TINY_MH, preset="planck18_massless")

    @pytest.mark.parametrize(
        "bad_zs,pattern",
        [
            (np.array([-0.1, 0.5]), "finite and >= 0"),  # negative
            (np.array([0.5, np.inf]), "finite and >= 0"),  # non-finite
            (np.array([1.0, 0.5]), "strictly increasing"),  # unsorted / descending
            (np.array([0.5, 0.5, 1.0]), "strictly increasing"),  # duplicate
            (np.array([], dtype=np.float64), "len\\(zs\\)>=1"),  # empty
            (np.ones((2, 2)), "1D arrays"),  # 2D
        ],
    )
    def test_invalid_zs_raises(self, bad_zs, pattern):
        with pytest.raises(ValueError, match=pattern):
            Cosmology(bad_zs, _TINY_KS, _TINY_MH, preset="planck18_massless")

    @pytest.mark.parametrize("bad_s8", [0.0, -0.8, float("nan"), float("inf")])
    def test_invalid_sigma8_raises(self, bad_s8):
        with pytest.raises(ValueError, match="sigma8"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                sigma8=bad_s8,
            )

    @pytest.mark.parametrize("bad_as", [0.0, -2e-9, float("nan"), float("inf")])
    def test_invalid_As_raises(self, bad_as):
        with pytest.raises(ValueError, match="As"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                As=bad_as,
            )

    @pytest.mark.parametrize("bad_ns", [float("nan"), float("inf"), float("-inf")])
    def test_invalid_ns_raises(self, bad_ns):
        with pytest.raises(ValueError, match="ns"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                ns=bad_ns,
            )

    @pytest.mark.parametrize(
        "bad_mh",
        [
            np.array([0.0, 1e12]),
            np.array([-1e12, 1e13]),
            np.array([1e12, np.nan]),
            np.array([], dtype=np.float64),
            np.ones((2, 2)),
        ],
    )
    def test_invalid_mh_raises(self, bad_mh):
        with pytest.raises(ValueError):
            Cosmology(_TINY_ZS, _TINY_KS, bad_mh, preset="planck18_massless")

    @pytest.mark.parametrize("bad_kmax", [0.0, -5.0, float("nan"), float("inf")])
    def test_invalid_camb_kmax_raises(self, bad_kmax):
        with pytest.raises(ValueError, match="camb_kmax"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                camb_kmax=bad_kmax,
            )


class TestCosmologyCustomHMFEdgeSizesAndIO:
    def test_custom_hmf_grid_exact_passthrough_and_copy(self, preset_planck18_bundle):
        cosmo, _, expected = preset_planck18_bundle
        npt.assert_array_equal(cosmo.hmf_grid, expected)
        npt.assert_array_equal(cosmo.get_hmf_grid(), expected)

    @pytest.mark.parametrize(
        "bad_shape",
        [
            (_TINY_ZS.size, _TINY_MH.size),  # transposed
            (_TINY_MH.size,),  # 1D
            (_TINY_MH.size + 1, _TINY_ZS.size),
            (_TINY_MH.size, _TINY_ZS.size + 1),
        ],
    )
    def test_custom_hmf_grid_wrong_shape_raises(self, bad_shape):
        with pytest.raises(ValueError, match="Custom hmf_grid expected shape"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                hmf_grid=np.ones(bad_shape),
            )

    def test_single_redshift_and_single_mass_edge_sizes(self):
        # Nz=1 and NMh=1 together exercise both pad_z and pad_m in _compute_hmf_grid
        cosmo_1x1 = Cosmology(
            np.array([0.8]),
            _TINY_KS,
            np.array([1e12]),
            preset="planck18_massless",
            camb_kmax=_FAST_KMAX,
        )
        assert cosmo_1x1.pk_grid.shape == (_TINY_KS.size, 1)
        assert cosmo_1x1.pk_cb_grid.shape == (_TINY_KS.size, 1)
        assert cosmo_1x1.dlnpk_dlnk.shape == (_TINY_KS.size, 1)
        assert cosmo_1x1.hmf_grid.shape == (1, 1)
        assert cosmo_1x1.Hz.shape == (1,)
        assert cosmo_1x1.Mh.shape == (1,)
        assert np.all(np.isfinite(cosmo_1x1.hmf_grid))
        assert np.all(cosmo_1x1.hmf_grid > 0.0)

    def test_z_equals_zero_edge_cases_and_to_jax_grid_error(self):
        # Nz=1 at z=[0.0]: finite hmf_grid, geom_factor[0] == inf, to_jax_grid raises
        cosmo_z0 = Cosmology(
            np.array([0.0]),
            _TINY_KS,
            np.array([1e12]),
            preset="planck18_massless",
            camb_kmax=_FAST_KMAX,
        )
        assert cosmo_z0.chi[0] == 0.0
        assert np.isinf(cosmo_z0.geom_factor[0])
        assert np.all(np.isfinite(cosmo_z0.hmf_grid))
        assert np.all(cosmo_z0.hmf_grid > 0.0)
        with pytest.raises(ValueError):
            cosmo_z0.to_jax_grid()

        # Nz=2 including z=0.0: to_jax_grid specifically fails on chi == 0 validation
        custom_hmf = np.full((2, 2), 1e-4, dtype=np.float64)
        cosmo_z0_2 = Cosmology(
            np.array([0.0, 0.5]),
            _TINY_KS,
            np.array([1e12, 1e13]),
            preset="planck18_massless",
            hmf_grid=custom_hmf,
            camb_kmax=_FAST_KMAX,
        )
        assert cosmo_z0_2.chi[0] == 0.0
        assert np.isinf(cosmo_z0_2.geom_factor[0])
        assert np.isfinite(cosmo_z0_2.geom_factor[1])
        with pytest.raises(ValueError, match="chi"):
            cosmo_z0_2.to_jax_grid()

    def test_hmf_delta_wrt_crit_forwards_with_warning(self):
        with pytest.warns(UserWarning, match="cubic-spline interpolates"):
            cosmo = Cosmology(
                np.array([0.5, 1.0]),
                _TINY_KS,
                np.array([1e12, 1e13]),
                preset="planck18_massless",
                hmf_delta_wrt="crit",
                camb_kmax=_FAST_KMAX,
            )
        assert cosmo.hmf_delta_wrt == "crit"
        assert cosmo.hmf_grid.shape == (2, 2)
        assert np.all(np.isfinite(cosmo.hmf_grid))
        assert np.all(cosmo.hmf_grid > 0.0)

    def test_nz_160_exceeds_camb_150_redshift_cap(self):
        zs_160 = np.linspace(0.05, 3.0, 160, dtype=np.float64)
        mh_2 = np.array([1e12, 1e13], dtype=np.float64)
        cosmo = Cosmology(
            zs_160,
            _TINY_KS,
            mh_2,
            preset="planck18_massless",
            camb_kmax=_FAST_KMAX,
        )
        assert cosmo.pk_grid.shape == (_TINY_KS.size, 160)
        assert cosmo.pk_cb_grid.shape == (_TINY_KS.size, 160)
        assert cosmo.dlnpk_dlnk.shape == (_TINY_KS.size, 160)
        assert cosmo.hmf_grid.shape == (2, 160)
        assert cosmo.Hz.shape == (160,)
        assert cosmo.chi.shape == (160,)
        assert np.all(np.isfinite(cosmo.pk_grid))
        assert np.all(cosmo.pk_grid > 0.0)
        assert np.all(np.isfinite(cosmo.hmf_grid))
        assert np.all(cosmo.hmf_grid > 0.0)

    def test_use_little_h_accessors_and_unit_conversions(
        self, preset_massless_bundle, preset_massless_little_h
    ):
        c_phys, _ = preset_massless_bundle
        c_h = preset_massless_little_h
        h = c_phys.h

        assert c_phys.use_little_h is False
        assert c_h.use_little_h is True

        # Accessors return exact stored arrays
        assert c_phys.get_pk_grid() is c_phys.pk_grid
        assert c_phys.get_pk_cb_grid() is c_phys.pk_cb_grid
        assert c_phys.get_hmf_grid() is c_phys.hmf_grid

        # get_k_range / get_Mh_range round-trip across conventions
        npt.assert_allclose(c_phys.get_k_range(False), c_phys.k, rtol=1e-14)
        npt.assert_allclose(c_phys.get_k_range(True), c_h.k, rtol=1e-14)
        npt.assert_allclose(c_h.get_k_range(True), c_h.k, rtol=1e-14)
        npt.assert_allclose(c_h.get_k_range(False), c_phys.k, rtol=1e-14)

        npt.assert_allclose(c_phys.get_Mh_range(False), c_phys.Mh, rtol=1e-14)
        npt.assert_allclose(c_phys.get_Mh_range(True), c_h.Mh, rtol=1e-14)
        npt.assert_allclose(c_h.get_Mh_range(True), c_h.Mh, rtol=1e-14)
        npt.assert_allclose(c_h.get_Mh_range(False), c_phys.Mh, rtol=1e-14)

        # Physical <-> little-h scaling laws
        npt.assert_allclose(c_h.chi, c_phys.chi * h, rtol=1e-12)
        npt.assert_allclose(c_h.dchi_dz, c_phys.dchi_dz * h, rtol=1e-12)
        npt.assert_allclose(c_h.pk_grid, c_phys.pk_grid * (h**3), rtol=1e-10)
        npt.assert_allclose(c_h.pk_cb_grid, c_phys.pk_cb_grid * (h**3), rtol=1e-10)
        npt.assert_allclose(c_h.dlnpk_dlnk, c_phys.dlnpk_dlnk, rtol=1e-10)
        npt.assert_allclose(c_h.hmf_grid, c_phys.hmf_grid / (h**3), rtol=1e-10)

    def test_save_grids_and_load_grids_roundtrip(
        self, default_planck18_bundle, tmp_path: Path
    ):
        cosmo, _ = default_planck18_bundle
        out = tmp_path / "cosmo_grids.npz"
        cosmo.save_grids(str(out))
        assert out.exists()

        loaded = Cosmology.load_grids(str(out))
        assert isinstance(loaded, Cosmology)
        npt.assert_array_equal(loaded.pk_grid, cosmo.pk_grid)
        npt.assert_array_equal(loaded.pk_cb_grid, cosmo.pk_cb_grid)
        npt.assert_array_equal(loaded.dlnpk_dlnk, cosmo.dlnpk_dlnk)
        npt.assert_array_equal(loaded.z, cosmo.z)
        npt.assert_array_equal(loaded.k, cosmo.k)
        npt.assert_array_equal(loaded.hmf_grid, cosmo.hmf_grid)
        npt.assert_array_equal(loaded.hmf, cosmo.hmf_grid)
        npt.assert_array_equal(loaded.Mh, cosmo.Mh)

        # Legacy archive without pk_cb falls back to pk
        legacy_out = tmp_path / "legacy_grids.npz"
        np.savez(
            str(legacy_out),
            pk=cosmo.pk_grid,
            z=cosmo.z,
            k=cosmo.k,
            hmf=cosmo.hmf_grid,
            Mh=cosmo.Mh,
        )
        loaded_legacy = Cosmology.load_grids(str(legacy_out))
        npt.assert_array_equal(loaded_legacy.pk_cb_grid, cosmo.pk_grid)

    def test_to_jax_grid_preserves_massive_neutrino_fields(
        self, default_planck18_bundle
    ):
        cosmo, _ = default_planck18_bundle
        grid = cosmo.to_jax_grid()
        assert isinstance(grid, CosmologyGrid)
        assert grid.use_little_h == cosmo.use_little_h
        assert grid.Nz == cosmo.z.size
        assert grid.Nk == cosmo.k.size
        assert grid.NMh == cosmo.Mh.size

        npt.assert_allclose(np.asarray(grid.pk_grid), cosmo.pk_grid, rtol=0, atol=0)
        npt.assert_allclose(
            np.asarray(grid.pk_cb_grid), cosmo.pk_cb_grid, rtol=0, atol=0
        )
        npt.assert_allclose(
            np.asarray(grid.dlnpk_dlnk), cosmo.dlnpk_dlnk, rtol=0, atol=0
        )
        npt.assert_allclose(np.asarray(grid.hmf_grid), cosmo.hmf_grid, rtol=0, atol=0)
        npt.assert_allclose(np.asarray(grid.Ocb_z), cosmo.Ocb_z, rtol=0, atol=0)
        npt.assert_allclose(np.asarray(grid.Onu_z), cosmo.Onu_z, rtol=0, atol=0)
        assert float(grid.Ocb0) == pytest.approx(cosmo.Ocb0, rel=1e-15)
        assert float(grid.Onu0) == pytest.approx(cosmo.Onu0, rel=1e-15)
        assert float(grid.Om0) == pytest.approx(cosmo.Om0, rel=1e-15)
        assert float(grid.mean_cb_density0) == pytest.approx(
            cosmo.mean_cb_density0, rel=1e-15
        )
        assert float(grid.mnu) == pytest.approx(cosmo.mnu, rel=1e-15)
        assert grid.pk_cb_grid.dtype == jnp.float64
        assert grid.dlnpk_dlnk.dtype == jnp.float64


class TestZeroColossusHygiene:
    def test_no_colossus_imports_in_src_excluding_dead_clustering(self):
        pkg_root = Path(galCIB.__file__).resolve().parent
        violations: list[str] = []

        for py_file in sorted(pkg_root.rglob("*.py")):
            rel_parts = py_file.relative_to(pkg_root).parts
            if (
                "clustering" in rel_parts
                or ".ipynb_checkpoints" in rel_parts
                or "__pycache__" in rel_parts
            ):
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "colossus" or alias.name.startswith(
                            "colossus."
                        ):
                            violations.append(
                                f"{py_file.relative_to(pkg_root)}:{node.lineno}: "
                                f"import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "colossus" or mod.startswith("colossus."):
                        violations.append(
                            f"{py_file.relative_to(pkg_root)}:{node.lineno}: "
                            f"from {mod} import ..."
                        )
        assert violations == [], f"Unexpected colossus imports: {violations}"

    def test_no_colossus_imports_in_tests(self):
        repo_root = Path(galCIB.__file__).resolve().parents[2]
        test_root = repo_root / "test"
        assert test_root.exists()
        violations: list[str] = []

        for py_file in sorted(test_root.rglob("*.py")):
            rel_parts = py_file.relative_to(test_root).parts
            if ".ipynb_checkpoints" in rel_parts or "__pycache__" in rel_parts:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "colossus" or alias.name.startswith(
                            "colossus."
                        ):
                            violations.append(
                                f"test/{py_file.relative_to(test_root)}:{node.lineno}: "
                                f"import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "colossus" or mod.startswith("colossus."):
                        violations.append(
                            f"test/{py_file.relative_to(test_root)}:{node.lineno}: "
                            f"from {mod} import ..."
                        )
        assert violations == [], f"Unexpected colossus imports in test/: {violations}"

    def test_no_colossus_in_pyproject_toml(self):
        repo_root = Path(galCIB.__file__).resolve().parents[2]
        pyproject = repo_root / "pyproject.toml"
        assert pyproject.exists()
        content = pyproject.read_text(encoding="utf-8").lower()
        assert "colossus" not in content


# ===========================================================================
# 2. src/galCIB/cosmology/grid.py
# ===========================================================================


class TestCosmologyGridMassiveNeutrinoAndOverrides:
    def test_massive_neutrino_fields_defaults_and_explicit(self):
        enable_x64()
        # Massless defaults when massive-neutrino kwargs are omitted
        g0 = CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs(massive_nu=False))
        npt.assert_array_equal(np.asarray(g0.pk_cb_grid), np.asarray(g0.pk_grid))
        assert float(g0.Ocb0) == pytest.approx(float(g0.Om0))
        assert float(g0.Onu0) == pytest.approx(0.0)
        npt.assert_array_equal(np.asarray(g0.Ocb_z), np.asarray(g0.Om_z))
        npt.assert_allclose(np.asarray(g0.Onu_z), 0.0, atol=1e-15)
        assert float(g0.mean_cb_density0) == pytest.approx(float(g0.mean_density0))
        assert float(g0.mnu) == 0.0

        # Partial defaults: provide Ocb0 & Ocb_z only -> Onu0, Onu_z, mean_cb_density0 derived
        kw = _make_synthetic_grid_kwargs(massive_nu=False)
        kw["Om0"] = 0.3111
        kw["Ocb0"] = 0.30966
        kw["Ocb_z"] = kw["Om_z"] - 0.002
        g_partial = CosmologyGrid.from_arrays(**kw)
        assert float(g_partial.Onu0) == pytest.approx(0.3111 - 0.30966, rel=1e-14)
        npt.assert_allclose(np.asarray(g_partial.Onu_z), 0.002, rtol=1e-14)
        assert float(g_partial.mean_cb_density0) == pytest.approx(
            kw["mean_density0"] * (0.30966 / 0.3111), rel=1e-14
        )

        # Explicit massive-neutrino fields + float64 dtypes + pytree round-trip
        gm = CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs(massive_nu=True))
        for field_name in (
            "pk_cb_grid",
            "Ocb0",
            "Onu0",
            "Ocb_z",
            "Onu_z",
            "mean_cb_density0",
            "mnu",
            "dlnpk_dlnk",
        ):
            arr = getattr(gm, field_name)
            assert arr.dtype == jnp.float64, f"{field_name} dtype != float64"
        assert gm.pk_cb_grid.shape == (gm.Nk, gm.Nz)
        assert gm.Ocb_z.shape == (gm.Nz,)
        assert gm.Onu_z.shape == (gm.Nz,)
        assert gm.Ocb0.shape == ()
        assert gm.Onu0.shape == ()
        assert gm.mean_cb_density0.shape == ()
        assert gm.mnu.shape == ()

        leaves, treedef = jax.tree_util.tree_flatten(gm)
        assert len(leaves) == 29
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert rebuilt.use_little_h == gm.use_little_h
        assert rebuilt.c_km_s == gm.c_km_s
        npt.assert_array_equal(np.asarray(rebuilt.pk_cb_grid), np.asarray(gm.pk_cb_grid))
        assert float(rebuilt.mnu) == pytest.approx(float(gm.mnu))

    def test_dlnpk_dlnk_2d_canonical_and_1d_backward_compat(self):
        enable_x64()
        kw_2d = _make_synthetic_grid_kwargs(nk=6, nz=3, dlnpk_2d=True)
        g2 = CosmologyGrid.from_arrays(**kw_2d)
        assert g2.dlnpk_dlnk.shape == (6, 3)
        assert g2.dlnpk_dlnk.dtype == jnp.float64
        npt.assert_allclose(np.asarray(g2.dlnpk_dlnk), kw_2d["dlnpk_dlnk"])

        kw_1d = _make_synthetic_grid_kwargs(nk=6, nz=3, dlnpk_2d=False)
        g1 = CosmologyGrid.from_arrays(**kw_1d)
        assert g1.dlnpk_dlnk.shape == (6, 3)
        assert g1.dlnpk_dlnk.dtype == jnp.float64
        for iz in range(3):
            npt.assert_allclose(np.asarray(g1.dlnpk_dlnk[:, iz]), kw_1d["dlnpk_dlnk"])

    @pytest.mark.parametrize(
        "field,bad_value",
        [
            ("Ocb0", np.array([0.3])),
            ("Onu0", np.array([0.001, 0.002])),
            ("mean_cb_density0", np.array([3.9e10])),
            ("mnu", np.array([0.06])),
            ("pk_cb_grid", np.ones((3, 6))),
            ("Ocb_z", np.ones((4,))),
            ("Onu_z", np.ones((2, 3))),
            ("dlnpk_dlnk", np.ones((3,))),
            ("dlnpk_dlnk", np.ones((6, 4))),
            ("dlnpk_dlnk", np.ones((6, 3, 1))),
            ("mnu", -0.01),
            ("mnu", float("nan")),
            ("mnu", float("inf")),
            ("chi", np.array([0.0, 1000.0, 2000.0])),
            ("chi", np.array([np.nan, 1000.0, 2000.0])),
            ("chi", np.array([np.inf, 1000.0, 2000.0])),
            ("Hz", np.array([-70.0, 80.0, 90.0])),
            ("Hz", np.array([70.0, np.nan, 90.0])),
            ("Hz", np.array([70.0, np.inf, 90.0])),
            ("k", np.array([0.0, 0.1, 0.5, 1.0, 2.0, 5.0])),
            ("k", np.array([0.01, np.nan, 0.5, 1.0, 2.0, 5.0])),
            ("k", np.array([0.01, 0.1, 0.5, 1.0, 2.0, np.inf])),
            ("Mh", np.array([-1e11, 1e12, 1e13, 1e14])),
            ("Mh", np.array([1e11, np.nan, 1e13, 1e14])),
            ("Mh", np.array([1e11, 1e12, 1e13, np.inf])),
            ("H0", 0.0),
            ("H0", -67.66),
            ("H0", float("nan")),
            ("H0", float("inf")),
            ("Om0", 0.0),
            ("Om0", -0.3),
            ("Om0", float("nan")),
            ("Om0", float("inf")),
        ],
    )
    def test_from_arrays_validation_errors(self, field, bad_value):
        enable_x64()
        kw = _make_synthetic_grid_kwargs(nz=3, nk=6, nm=4, massive_nu=True)
        kw[field] = bad_value
        with pytest.raises(ValueError):
            CosmologyGrid.from_arrays(**kw)

    def test_with_overrides_valid_derived_recomputation_and_immutability(
        self, synthetic_mnu_grid: CosmologyGrid
    ):
        g = synthetic_mnu_grid
        orig_hmf = np.asarray(g.hmf_grid).copy()

        # 1. Direct custom hmf_grid override + immutability check
        new_hmf = jnp.full((g.NMh, g.Nz), 2.5e-4, dtype=jnp.float64)
        g_hmf = g.with_overrides(hmf_grid=new_hmf)
        npt.assert_allclose(np.asarray(g_hmf.hmf_grid), 2.5e-4)
        npt.assert_array_equal(np.asarray(g.hmf_grid), orig_hmf)
        with pytest.raises(FrozenInstanceError):
            g.mnu = jnp.asarray(0.1)  # type: ignore[misc]

        # 2. Overriding Mh recomputes log10Mh and w_log10Mh
        new_mh = g.Mh * 2.0
        g_mh = g.with_overrides(Mh=new_mh)
        npt.assert_allclose(np.asarray(g_mh.log10Mh), np.log10(np.asarray(new_mh)))
        npt.assert_allclose(
            np.asarray(g_mh.w_log10Mh), np.asarray(g.w_log10Mh), rtol=1e-12
        )

        # 3. Overriding Hz recomputes dchi_dz and geom_factor
        new_hz = g.Hz * 1.1
        g_hz = g.with_overrides(Hz=new_hz)
        expected_dchi = g.c_km_s / np.asarray(new_hz)
        npt.assert_allclose(np.asarray(g_hz.dchi_dz), expected_dchi, rtol=1e-14)
        npt.assert_allclose(
            np.asarray(g_hz.geom_factor),
            expected_dchi / (np.asarray(g.chi) ** 2),
            rtol=1e-14,
        )

        # 4. Overriding chi recomputes geom_factor
        new_chi = g.chi * 1.2
        g_chi = g.with_overrides(chi=new_chi)
        npt.assert_allclose(
            np.asarray(g_chi.geom_factor),
            np.asarray(g.dchi_dz) / (np.asarray(new_chi) ** 2),
            rtol=1e-14,
        )

        # 5. Overriding H0 recomputes h
        g_h0 = g.with_overrides(H0=70.0)
        assert float(g_h0.h) == pytest.approx(0.70)

        # 6. On a massive-neutrino grid (mnu > 0), overriding pk_grid without
        #    pk_cb_grid preserves pk_cb_grid untouched (never silently clobbered)
        new_pk = g.pk_grid * 1.5
        g_pk = g.with_overrides(pk_grid=new_pk)
        npt.assert_array_equal(np.asarray(g_pk.pk_grid), np.asarray(new_pk))
        npt.assert_array_equal(np.asarray(g_pk.pk_cb_grid), np.asarray(g.pk_cb_grid))

        # 6b. On a massless grid (mnu == 0), overriding pk_grid syncs pk_cb_grid
        g0 = CosmologyGrid.from_arrays(**_make_synthetic_grid_kwargs(massive_nu=False))
        new_pk0 = g0.pk_grid * 1.5
        g0_pk = g0.with_overrides(pk_grid=new_pk0)
        npt.assert_array_equal(np.asarray(g0_pk.pk_cb_grid), np.asarray(new_pk0))

        # 7. Overriding both pk_grid and pk_cb_grid keeps them distinct
        new_pk_cb = g.pk_grid * 1.6
        g_pk2 = g.with_overrides(pk_grid=new_pk, pk_cb_grid=new_pk_cb)
        npt.assert_array_equal(np.asarray(g_pk2.pk_grid), np.asarray(new_pk))
        npt.assert_array_equal(np.asarray(g_pk2.pk_cb_grid), np.asarray(new_pk_cb))

        # 8. Overriding z / k recomputes w_z / w_lnk
        new_z = g.z * 2.0
        g_z = g.with_overrides(z=new_z)
        npt.assert_allclose(np.asarray(g_z.w_z), np.asarray(g.w_z) * 2.0, rtol=1e-13)
        new_k = np.geomspace(1e-2, 100.0, g.Nk, dtype=np.float64)
        g_k = g.with_overrides(k=new_k)
        assert not np.allclose(np.asarray(g_k.w_lnk), np.asarray(g.w_lnk))

        # 9. On a use_little_h=True grid, overriding H0 or c_km_s recomputes
        #    dchi_dz and geom_factor
        g_h = CosmologyGrid.from_arrays(
            **_make_synthetic_grid_kwargs(use_little_h=True)
        )
        g_h_new_h0 = g_h.with_overrides(H0=70.0)
        exp_dchi_h0 = (g_h.c_km_s / np.asarray(g_h.Hz)) * 0.70
        npt.assert_allclose(np.asarray(g_h_new_h0.dchi_dz), exp_dchi_h0, rtol=1e-14)
        npt.assert_allclose(
            np.asarray(g_h_new_h0.geom_factor),
            exp_dchi_h0 / (np.asarray(g_h.chi) ** 2),
            rtol=1e-14,
        )

        g_h_new_c = g_h.with_overrides(c_km_s=3.0e5)
        exp_dchi_c = (3.0e5 / np.asarray(g_h.Hz)) * float(g_h.h)
        npt.assert_allclose(np.asarray(g_h_new_c.dchi_dz), exp_dchi_c, rtol=1e-14)
        npt.assert_allclose(
            np.asarray(g_h_new_c.geom_factor),
            exp_dchi_c / (np.asarray(g_h.chi) ** 2),
            rtol=1e-14,
        )

    def test_with_overrides_unknown_field_and_validation_errors(
        self, synthetic_grid: CosmologyGrid
    ):
        with pytest.raises(ValueError, match="Unknown CosmologyGrid override"):
            synthetic_grid.with_overrides(nonexistent_field=1.0)
        with pytest.raises(ValueError, match="Unknown CosmologyGrid override"):
            synthetic_grid.with_overrides(h=0.7)
        with pytest.raises(ValueError, match="hmf_grid"):
            synthetic_grid.with_overrides(hmf_grid=np.ones((2, 2)))
        with pytest.raises(ValueError, match="mnu"):
            synthetic_grid.with_overrides(mnu=-0.05)

    def test_with_overrides_inside_jit_and_vmap(self, synthetic_mnu_grid: CosmologyGrid):
        g = synthetic_mnu_grid

        @jax.jit
        def scaled_hmf(grid: CosmologyGrid, scale: jax.Array) -> jax.Array:
            g2 = grid.with_overrides(
                hmf_grid=grid.hmf_grid * scale,
                pk_cb_grid=grid.pk_cb_grid * scale,
            )
            return jnp.sum(g2.hmf_grid) + jnp.sum(g2.pk_cb_grid)

        scales = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float64)
        jit_val = scaled_hmf(g, scales[2])
        eager_g2 = g.with_overrides(
            hmf_grid=g.hmf_grid * 2.0, pk_cb_grid=g.pk_cb_grid * 2.0
        )
        eager_val = jnp.sum(eager_g2.hmf_grid) + jnp.sum(eager_g2.pk_cb_grid)
        npt.assert_allclose(np.asarray(jit_val), np.asarray(eager_val), rtol=1e-14)

        vmap_vals = jax.vmap(lambda s: scaled_hmf(g, s))(scales)
        loop_vals = jnp.stack([scaled_hmf(g, s) for s in scales])
        assert vmap_vals.dtype == jnp.float64
        npt.assert_allclose(np.asarray(vmap_vals), np.asarray(loop_vals), rtol=1e-14)


# ===========================================================================
# 3. src/galCIB/halo/structure.py
# ===========================================================================


class TestHaloStructureExportsAndContracts:
    def test_public_exports_structure_halo_and_top_level(self):
        new_symbols = (
            "dln_tophat_window_dlnx",
            "sigma_R_and_dln_sigma_dlnM",
            "tinker08_multiplicity",
            "tinker08_hmf",
        )
        for sym in new_symbols:
            assert hasattr(structure_mod, sym)
            assert sym in halo_pkg.__all__
            assert getattr(halo_pkg, sym) is getattr(structure_mod, sym)

        for sym in ("tinker08_multiplicity", "tinker08_hmf"):
            assert sym in galCIB.__all__
            assert getattr(galCIB, sym) is getattr(structure_mod, sym)

    def test_dln_tophat_window_dlnx_shapes_dtypes_and_boundaries(self):
        enable_x64()
        # Scalar, 1D, 2D, 3D shapes preserved with float64
        for inp in (
            0.5,
            np.array([0.0, 1e-4, 0.5, 1.0, 2.5, 1e3]),
            np.ones((3, 4)),
            np.ones((2, 3, 4)),
        ):
            out = dln_tophat_window_dlnx(inp)
            assert out.shape == np.asarray(inp).shape
            assert out.dtype == jnp.float64
            assert np.all(np.isfinite(np.asarray(out)))

        # Boundary / symmetry sanity
        assert float(dln_tophat_window_dlnx(0.0)) == 0.0
        npt.assert_allclose(
            np.asarray(dln_tophat_window_dlnx(-1.7)),
            np.asarray(dln_tophat_window_dlnx(1.7)),
            rtol=1e-14,
        )
        assert float(dln_tophat_window_dlnx(1e155)) == 0.0
        assert float(dln_tophat_window_dlnx(np.inf)) == 0.0
        assert float(dln_tophat_window_dlnx(-np.inf)) == 0.0
        assert np.isnan(float(dln_tophat_window_dlnx(np.nan)))

    def test_sigma_R_and_dln_sigma_dlnM_shapes_dtypes_and_use_cb(
        self, synthetic_mnu_grid: CosmologyGrid
    ):
        g = synthetic_mnu_grid
        r_1d = lagrangian_radius(g, use_cb=True)
        sig_1d, slope_1d = sigma_R_and_dln_sigma_dlnM(r_1d, g, use_cb=True)
        assert sig_1d.shape == (g.NMh, g.Nz)
        assert slope_1d.shape == (g.NMh, g.Nz)
        assert sig_1d.dtype == jnp.float64
        assert slope_1d.dtype == jnp.float64
        npt.assert_allclose(
            np.asarray(sig_1d),
            np.asarray(sigma_R(r_1d, g, use_cb=True)),
            rtol=1e-14,
        )

        # 2D radius (NMh, Nz)
        r_2d = r_delta(g, delta_h=200.0)
        sig_2d, slope_2d = sigma_R_and_dln_sigma_dlnM(r_2d, g, use_cb=True)
        assert sig_2d.shape == (g.NMh, g.Nz)
        assert slope_2d.shape == (g.NMh, g.Nz)
        assert sig_2d.dtype == jnp.float64
        assert slope_2d.dtype == jnp.float64
        npt.assert_allclose(
            np.asarray(sig_2d),
            np.asarray(sigma_R(r_2d, g, use_cb=True)),
            rtol=1e-14,
        )

        # use_cb=True vs False differs on massive-neutrino grid
        sig_mm, _ = sigma_R_and_dln_sigma_dlnM(r_1d, g, use_cb=False)
        assert not np.allclose(np.asarray(sig_1d), np.asarray(sig_mm))

    def test_sigma_R_and_dln_sigma_dlnM_invalid_radius_raises(
        self, synthetic_grid: CosmologyGrid
    ):
        with pytest.raises(ValueError, match="1D or 2D"):
            sigma_R_and_dln_sigma_dlnM(jnp.asarray(1.0), synthetic_grid)
        with pytest.raises(ValueError, match="1D or 2D"):
            sigma_R_and_dln_sigma_dlnM(jnp.ones((2, 3, 4)), synthetic_grid)
        with pytest.raises(ValueError, match="second axis"):
            sigma_R_and_dln_sigma_dlnM(
                jnp.ones((synthetic_grid.NMh, synthetic_grid.Nz + 1)), synthetic_grid
            )

    def test_tinker08_multiplicity_and_hmf_shapes_dtypes_and_warnings(
        self, synthetic_mnu_grid: CosmologyGrid
    ):
        g = synthetic_mnu_grid
        sig = jnp.linspace(0.5, 2.5, g.NMh * g.Nz, dtype=jnp.float64).reshape(
            g.NMh, g.Nz
        )

        # Default 200m: NO warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            f_200m = tinker08_multiplicity(sig, g.z)
            hmf_200m = tinker08_hmf(g)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        assert f_200m.shape == (g.NMh, g.Nz)
        assert f_200m.dtype == jnp.float64
        assert hmf_200m.shape == (g.NMh, g.Nz)
        assert hmf_200m.dtype == jnp.float64
        assert np.all(np.isfinite(np.asarray(f_200m)))
        assert np.all(np.asarray(f_200m) > 0.0)
        assert np.all(np.isfinite(np.asarray(hmf_200m)))

        # Scalar and 1D broadcasting on tinker08_multiplicity
        f_scalar = tinker08_multiplicity(1.2, 0.5)
        assert f_scalar.shape == ()
        assert f_scalar.dtype == jnp.float64
        f_1d = tinker08_multiplicity(jnp.array([0.8, 1.5, 2.2]), 0.5)
        assert f_1d.shape == (3,)
        assert f_1d.dtype == jnp.float64

        # Warning on delta_wrt="crit"
        with pytest.warns(UserWarning, match="cubic-spline interpolates"):
            f_crit = tinker08_multiplicity(
                sig, g.z, delta_h=200.0, delta_wrt="crit", Om_z=g.Ocb_z
            )
        assert f_crit.shape == (g.NMh, g.Nz)
        assert f_crit.dtype == jnp.float64

        with pytest.warns(UserWarning, match="cubic-spline interpolates"):
            hmf_crit = tinker08_hmf(g, delta_h=200.0, delta_wrt="crit")
        assert hmf_crit.shape == (g.NMh, g.Nz)
        assert hmf_crit.dtype == jnp.float64

        # Warning on delta_h != 200 (within [200, 3200])
        with pytest.warns(UserWarning, match="cubic-spline interpolates"):
            tinker08_multiplicity(sig, g.z, delta_h=500.0, delta_wrt="mean")
        with pytest.warns(UserWarning, match="cubic-spline interpolates"):
            tinker08_hmf(g, delta_h=500.0, delta_wrt="mean")

        # Warning on out-of-range Delta_m (< 200 and > 3200)
        for bad_delta in (100.0, 5000.0):
            with warnings.catch_warnings(record=True) as caught_oor:
                warnings.simplefilter("always")
                tinker08_multiplicity(sig, g.z, delta_h=bad_delta, delta_wrt="mean")
            msgs = [
                str(w.message)
                for w in caught_oor
                if issubclass(w.category, UserWarning)
            ]
            assert any("outside the calibrated Table 2 domain" in m for m in msgs)

            with warnings.catch_warnings(record=True) as caught_hmf_oor:
                warnings.simplefilter("always")
                tinker08_hmf(g, delta_h=bad_delta, delta_wrt="mean")
            msgs_hmf = [
                str(w.message)
                for w in caught_hmf_oor
                if issubclass(w.category, UserWarning)
            ]
            assert any("outside the calibrated Table 2 domain" in m for m in msgs_hmf)

        # _warn_interp=False suppresses warnings cleanly
        with warnings.catch_warnings(record=True) as caught_sup:
            warnings.simplefilter("always")
            tinker08_multiplicity(
                sig,
                g.z,
                delta_h=5000.0,
                delta_wrt="crit",
                Om_z=g.Ocb_z,
                _warn_interp=False,
            )
            tinker08_hmf(
                g, delta_h=5000.0, delta_wrt="crit", _warn_interp=False
            )
        assert [w for w in caught_sup if issubclass(w.category, UserWarning)] == []

    def test_tinker08_error_handling(self, synthetic_grid: CosmologyGrid):
        g = synthetic_grid
        sig = jnp.ones((g.NMh, g.Nz), dtype=jnp.float64)

        with pytest.raises(ValueError, match="delta_wrt"):
            tinker08_multiplicity(sig, g.z, delta_wrt="vir")
        with pytest.raises(ValueError, match="delta_wrt"):
            tinker08_hmf(g, delta_wrt="vir")
        with pytest.raises(ValueError, match="Om_z"):
            tinker08_multiplicity(sig, g.z, delta_wrt="crit", Om_z=None)

        for bad_dh in (0.0, -200.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="delta_h"):
                tinker08_multiplicity(sig, g.z, delta_h=bad_dh)
            with pytest.raises(ValueError, match="delta_h"):
                tinker08_hmf(g, delta_h=bad_dh)

    def test_compute_halo_structure_and_from_cosmology_grid_custom_bh_override(
        self, synthetic_mnu_grid: CosmologyGrid
    ):
        g = synthetic_mnu_grid
        base_struct = compute_halo_structure(g)
        custom_bh = (
            np.arange(1, g.NMh * g.Nz + 1, dtype=np.float64).reshape(g.NMh, g.Nz) * 0.5
        )

        s1 = compute_halo_structure(g, b_h=custom_bh)
        s2 = HaloStructure.from_cosmology_grid(g, b_h=custom_bh)

        assert s1.b_h.dtype == jnp.float64
        assert s2.b_h.dtype == jnp.float64
        npt.assert_array_equal(np.asarray(s1.b_h), custom_bh)
        npt.assert_array_equal(np.asarray(s2.b_h), custom_bh)
        npt.assert_array_equal(np.asarray(s1.r_delta), np.asarray(base_struct.r_delta))
        npt.assert_array_equal(np.asarray(s1.c), np.asarray(base_struct.c))
        npt.assert_array_equal(np.asarray(s1.r_s), np.asarray(base_struct.r_s))
        npt.assert_array_equal(np.asarray(s1.nu), np.asarray(base_struct.nu))

        # Bad b_h shapes raise ValueError
        for bad_shape in ((g.Nz, g.NMh), (g.NMh,), (g.NMh + 1, g.Nz)):
            with pytest.raises(ValueError, match="Custom b_h override expected shape"):
                compute_halo_structure(g, b_h=np.ones(bad_shape))
            with pytest.raises(ValueError, match="Custom b_h override expected shape"):
                HaloStructure.from_cosmology_grid(g, b_h=np.ones(bad_shape))

        # 2D dlnpk_dlnk sensitivity and use_cb=True vs False sensitivity
        s_mm = compute_halo_structure(g, use_cb=False)
        assert not np.allclose(np.asarray(base_struct.nu), np.asarray(s_mm.nu))
        assert not np.allclose(np.asarray(base_struct.b_h), np.asarray(s_mm.b_h))
        npt.assert_array_equal(np.asarray(base_struct.r_delta), np.asarray(s_mm.r_delta))

        g_1d_slope = g.with_overrides(dlnpk_dlnk=g.dlnpk_dlnk[:, 0])
        c_2d = diemer_kravtsov_concentration(g)
        c_1d = diemer_kravtsov_concentration(g_1d_slope)
        npt.assert_allclose(np.asarray(c_2d[:, 0]), np.asarray(c_1d[:, 0]), rtol=1e-14)
        assert not np.allclose(np.asarray(c_2d[:, 1:]), np.asarray(c_1d[:, 1:]))


class TestHaloStructureJitVmapEvalShape:
    def test_dln_tophat_window_dlnx_jit_vmap_eval_shape(self):
        enable_x64()
        x = jnp.array([[0.0, 0.5, 1.0], [2.0, 10.0, 100.0]], dtype=jnp.float64)

        jit_fn = jax.jit(dln_tophat_window_dlnx)
        eager = dln_tophat_window_dlnx(x)
        npt.assert_allclose(np.asarray(jit_fn(x)), np.asarray(eager), rtol=1e-14)

        vmapped = jax.vmap(dln_tophat_window_dlnx)(x)
        looped = jnp.stack([dln_tophat_window_dlnx(row) for row in x])
        npt.assert_allclose(np.asarray(vmapped), np.asarray(looped), rtol=1e-14)

        shape_info = jax.eval_shape(dln_tophat_window_dlnx, x)
        assert shape_info.shape == x.shape
        assert shape_info.dtype == jnp.float64

    def test_sigma_R_and_dln_sigma_dlnM_jit_vmap_eval_shape(
        self, synthetic_mnu_grid: CosmologyGrid
    ):
        g = synthetic_mnu_grid
        r_lag = lagrangian_radius(g)

        jit_fn = jax.jit(lambda r, gr: sigma_R_and_dln_sigma_dlnM(r, gr, use_cb=True))
        sig_e, sl_e = sigma_R_and_dln_sigma_dlnM(r_lag, g, use_cb=True)
        sig_j, sl_j = jit_fn(r_lag, g)
        npt.assert_allclose(np.asarray(sig_j), np.asarray(sig_e), rtol=1e-14)
        npt.assert_allclose(np.asarray(sl_j), np.asarray(sl_e), rtol=1e-14)

        scales = jnp.array([0.8, 1.0, 1.2], dtype=jnp.float64)
        vm_sig, vm_sl = jax.vmap(
            lambda s: sigma_R_and_dln_sigma_dlnM(r_lag * s, g, use_cb=True)
        )(scales)
        for i, s in enumerate(scales):
            se, sle = sigma_R_and_dln_sigma_dlnM(r_lag * s, g, use_cb=True)
            npt.assert_allclose(np.asarray(vm_sig[i]), np.asarray(se), rtol=1e-14)
            npt.assert_allclose(np.asarray(vm_sl[i]), np.asarray(sle), rtol=1e-14)

        s_info, sl_info = jax.eval_shape(
            lambda r, gr: sigma_R_and_dln_sigma_dlnM(r, gr, use_cb=True), r_lag, g
        )
        assert s_info.shape == (g.NMh, g.Nz) and s_info.dtype == jnp.float64
        assert sl_info.shape == (g.NMh, g.Nz) and sl_info.dtype == jnp.float64

    def test_tinker08_multiplicity_and_hmf_jit_vmap_eval_shape(
        self, synthetic_mnu_grid: CosmologyGrid
    ):
        g = synthetic_mnu_grid
        sig = jnp.linspace(0.5, 2.5, g.NMh * g.Nz, dtype=jnp.float64).reshape(
            g.NMh, g.Nz
        )

        # tinker08_multiplicity: jit, vmap, eval_shape (both mean and crit)
        jit_mult = jax.jit(
            lambda s, z, om: tinker08_multiplicity(
                s, z, delta_h=200.0, delta_wrt="crit", Om_z=om, _warn_interp=False
            )
        )
        eager_mult = tinker08_multiplicity(
            sig, g.z, delta_h=200.0, delta_wrt="crit", Om_z=g.Ocb_z, _warn_interp=False
        )
        npt.assert_allclose(
            np.asarray(jit_mult(sig, g.z, g.Ocb_z)), np.asarray(eager_mult), rtol=1e-14
        )

        # Verify _warn_interp=True does not raise TracerBoolConversionError under jit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            jit_mult_warn = jax.jit(
                lambda s, z, om: tinker08_multiplicity(
                    s, z, delta_h=200.0, delta_wrt="crit", Om_z=om, _warn_interp=True
                )
            )
            npt.assert_allclose(
                np.asarray(jit_mult_warn(sig, g.z, g.Ocb_z)),
                np.asarray(eager_mult),
                rtol=1e-14,
            )

        sig_batch = jnp.stack([sig * 0.9, sig, sig * 1.1])
        vm_mult = jax.vmap(
            lambda s: tinker08_multiplicity(
                s, g.z, delta_h=200.0, delta_wrt="mean", _warn_interp=False
            )
        )(sig_batch)
        for i in range(3):
            ref = tinker08_multiplicity(
                sig_batch[i], g.z, delta_h=200.0, delta_wrt="mean", _warn_interp=False
            )
            npt.assert_allclose(np.asarray(vm_mult[i]), np.asarray(ref), rtol=1e-14)

        mult_info = jax.eval_shape(
            lambda s, z: tinker08_multiplicity(s, z, _warn_interp=False), sig, g.z
        )
        assert mult_info.shape == (g.NMh, g.Nz) and mult_info.dtype == jnp.float64

        # tinker08_hmf: jit, vmap over scaled pk_cb_grid, eval_shape
        jit_hmf = jax.jit(lambda gr: tinker08_hmf(gr, _warn_interp=False))
        eager_hmf = tinker08_hmf(g, _warn_interp=False)
        npt.assert_allclose(np.asarray(jit_hmf(g)), np.asarray(eager_hmf), rtol=1e-14)

        scales = jnp.array([0.85, 1.0, 1.15], dtype=jnp.float64)
        vm_hmf = jax.vmap(
            lambda s: tinker08_hmf(
                g.with_overrides(pk_cb_grid=g.pk_cb_grid * s), _warn_interp=False
            )
        )(scales)
        for i, s in enumerate(scales):
            ref = tinker08_hmf(
                g.with_overrides(pk_cb_grid=g.pk_cb_grid * s), _warn_interp=False
            )
            npt.assert_allclose(np.asarray(vm_hmf[i]), np.asarray(ref), rtol=1e-14)

        hmf_info = jax.eval_shape(lambda gr: tinker08_hmf(gr, _warn_interp=False), g)
        assert hmf_info.shape == (g.NMh, g.Nz) and hmf_info.dtype == jnp.float64

    def test_compute_halo_structure_with_bh_jit_vmap_eval_shape(
        self, synthetic_mnu_grid: CosmologyGrid
    ):
        g = synthetic_mnu_grid
        bh = jnp.full((g.NMh, g.Nz), 1.75, dtype=jnp.float64)

        jit_fn = jax.jit(lambda gr, b: compute_halo_structure(gr, b_h=b))
        eager_s = compute_halo_structure(g, b_h=bh)
        jit_s = jit_fn(g, bh)
        npt.assert_allclose(np.asarray(jit_s.b_h), np.asarray(eager_s.b_h), rtol=1e-14)
        npt.assert_allclose(np.asarray(jit_s.c), np.asarray(eager_s.c), rtol=1e-14)
        npt.assert_allclose(np.asarray(jit_s.nu), np.asarray(eager_s.nu), rtol=1e-14)

        bh_batch = jnp.stack([bh * 0.5, bh, bh * 2.0])
        vm_s = jax.vmap(lambda b: compute_halo_structure(g, b_h=b))(bh_batch)
        assert vm_s.b_h.shape == (3, g.NMh, g.Nz)
        assert vm_s.b_h.dtype == jnp.float64
        for i in range(3):
            npt.assert_allclose(
                np.asarray(vm_s.b_h[i]), np.asarray(bh_batch[i]), rtol=1e-14
            )

        s_info = jax.eval_shape(lambda gr, b: compute_halo_structure(gr, b_h=b), g, bh)
        assert isinstance(s_info, HaloStructure)
        for field_name in ("r_delta", "c", "r_s", "nu", "b_h"):
            leaf = getattr(s_info, field_name)
            assert leaf.shape == (g.NMh, g.Nz)
            assert leaf.dtype == jnp.float64


# ===========================================================================
# 4. Legacy SatProfile <-> CAMB Cosmology 2D dlnpk_dlnk interoperability
# ===========================================================================


class TestSatProfileCambInterop:
    def test_satprofile_camb_2d_dlnpk_and_no_global_warning_filter_mutation(
        self, default_planck18_bundle
    ):
        cosmo, _ = default_planck18_bundle
        assert cosmo.dlnpk_dlnk.ndim == 2
        nk, nm, nz = cosmo.k.size, cosmo.Mh.size, cosmo.z.size

        filters_before = list(warnings.filters)
        sp_nfw = SatProfile(cosmo, profile_type="nfw")
        assert list(warnings.filters) == filters_before

        assert sp_nfw.u.shape == (nk, nm, nz)
        assert sp_nfw.c.shape == (nm, nz)
        assert sp_nfw.rs.shape == (nm, nz)
        assert sp_nfw.bnu.shape == (nm, nz)
        for arr in (sp_nfw.u, sp_nfw.c, sp_nfw.rs, sp_nfw.bnu):
            assert np.all(np.isfinite(arr))
        assert np.all(sp_nfw.c > 0.0)
        assert np.all(sp_nfw.rs > 0.0)

        # Mixed profile emits UserWarning without mutating global warnings.filters
        with pytest.warns(UserWarning, match="f_exp"):
            sp_mixed = SatProfile(
                cosmo, theta=[0.3, 0.5, 1.0], profile_type="mixed"
            )
        assert list(warnings.filters) == filters_before
        assert sp_mixed.u.shape == (nk, nm, nz)
        assert np.all(np.isfinite(sp_mixed.u))


class TestClaudeRound1Regressions:
    """Regression guards for Claude Code Round 1 findings (F1b, F2, F3, F5)."""

    def test_low_k_primordial_power_law_extrapolation_and_slope_consistency(self):
        """F2: k < CAMB kmin (~5e-5 Mpc^-1) extends as P(kmin)*(k/kmin)^ns with dlnpk_dlnk=ns."""
        ks_low = np.geomspace(1.0e-6, 1.0, 40)
        custom_hmf = np.full((_TINY_MH.size, _TINY_ZS.size), 1.0e-4, dtype=np.float64)
        cos = Cosmology(
            _TINY_ZS,
            ks_low,
            _TINY_MH,
            preset="planck18_massless",
            hmf_grid=custom_hmf,
            camb_kmax=_FAST_KMAX,
        )
        # P(k) below kmin must scale strictly as k**ns (NOT clamp flat)
        low_idx = np.where(ks_low < 4.0e-5)[0]
        assert low_idx.size >= 4
        ratios = cos.pk_grid[low_idx, 0] / cos.pk_grid[low_idx[0], 0]
        expected = (ks_low[low_idx] / ks_low[low_idx[0]]) ** cos.ns
        npt.assert_allclose(ratios, expected, rtol=1.0e-12)
        npt.assert_allclose(
            cos.dlnpk_dlnk[low_idx, :], cos.ns, rtol=1.0e-14, atol=1.0e-14
        )
        # Continuity across CAMB kmin: P(k) strictly increasing across low-k turnover
        assert np.all(np.diff(cos.pk_grid[:10, 0]) > 0.0)

    def test_grid_and_halo_validation_f3(self):
        """F3: Ocb0 without Ocb_z, Ocb0 > Om0, NaN mean_cb_density0, and NaN b_h raise ValueError."""
        kw_base = _make_synthetic_grid_kwargs()

        kw_missing_ocbz = dict(kw_base)
        kw_missing_ocbz["Ocb0"] = 0.309
        with pytest.raises(ValueError, match="Ocb_z must be provided"):
            CosmologyGrid.from_arrays(**kw_missing_ocbz)

        kw_bad_ocb0 = dict(kw_base)
        kw_bad_ocb0["Ocb0"] = float(kw_base["Om0"]) + 0.05
        kw_bad_ocb0["Ocb_z"] = kw_base["Om_z"]
        with pytest.raises(ValueError, match="Ocb0 must be <= Om0"):
            CosmologyGrid.from_arrays(**kw_bad_ocb0)

        kw_nan_rho = dict(kw_base)
        kw_nan_rho["mean_cb_density0"] = np.nan
        with pytest.raises(ValueError, match="mean_cb_density0"):
            CosmologyGrid.from_arrays(**kw_nan_rho)

        g = CosmologyGrid.from_arrays(**kw_base)
        bad_bh = np.ones((g.NMh, g.Nz), dtype=np.float64)
        bad_bh[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            compute_halo_structure(g, b_h=bad_bh)

    def test_unsupported_astropy_dark_energy_raises_f5(self):
        """F5: wpwaCDM and w0wzCDM raise clear ValueError instead of silent w=-1."""
        from astropy.cosmology import FlatwpwaCDM, w0wzCDM

        for bad_cosmo in (
            FlatwpwaCDM(H0=70.0, Om0=0.3, Ob0=0.05, wp=-0.9, wa=0.1, zp=0.3, Tcmb0=2.7255),
            w0wzCDM(H0=70.0, Om0=0.3, Ode0=0.7, Ob0=0.05, w0=-0.9, wz=0.1, Tcmb0=2.7255),
        ):
            with pytest.raises(ValueError, match="Unsupported Astropy dark-energy"):
                cosmo_mod._extract_params_from_astropy(
                    bad_cosmo, mnu_override=None, n_massive_override=None
                )


