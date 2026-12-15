"""Unit tests for confirmed galCIB physics conventions:
- User-defined Cosmology defaulting to Astropy Planck18
- Color correction applied after shot noise by default (Maniyar+21)
"""

import numpy as np
import numpy.testing as npt
import pytest
from astropy.cosmology import FlatLambdaCDM, Planck18

from galCIB import AnalysisModel, Cosmology


class _StubCosmo:
    def __init__(self, z, k):
        self.z = z
        self.k = k
        self.chi = np.linspace(1000.0, 3000.0, len(z))
        self.geom_factor = np.ones_like(z)


class _StubSurvey:
    def __init__(self, z, ells, nu_obs):
        self.z = z
        self.ells = ells
        self.nu_obs = nu_obs
        self.Wg = np.ones_like(z)
        self.Wcib = np.ones_like(z)
        self.Wmu = np.zeros_like(z)


class _StubPk:
    def __init__(self, cosmo, n_nu):
        self.cosmo = cosmo
        self.n_nu = n_nu
        self.n_pair = n_nu * (n_nu + 1) // 2
        self.pk_mumu_2h = np.zeros((len(cosmo.k), len(cosmo.z)))

    def compute_pk(self, **kwargs):
        nk, nz = len(self.cosmo.k), len(self.cosmo.z)
        pgg = np.ones((nk, nz))
        pII = np.full((self.n_pair, nk, nz), 2.0)
        pgI = np.full((self.n_nu, nk, nz), 3.0)
        pgmu = np.zeros((nk, nz))
        pmuI = np.zeros((self.n_nu, nk, nz))
        return pgg, pII, pgI, pgmu, pmuI


def test_cosmology_defaults_to_astropy_planck18():
    z = np.array([0.5, 1.0])
    k = np.logspace(-2, 0, 10)
    Mh = np.logspace(11, 13, 5)

    with pytest.warns(UserWarning, match="Massive neutrinos active"):
        cos = Cosmology(z, k, Mh, use_little_h=False)
    # Astropy Planck18.Om0 = 0.30966 is CDM+baryons (Ocb0); total matter Om0 = Ocb0 + Onu0 (~0.31107)
    npt.assert_allclose(cos.Ocb0, Planck18.Om0, rtol=1e-5)
    npt.assert_allclose(cos.Om0, cos.Ocb0 + cos.Onu0, rtol=1e-14)
    npt.assert_allclose(cos.Om0, Planck18.Om0 + Planck18.Onu0, rtol=2e-4)
    npt.assert_allclose(cos.H0, Planck18.H0.value, rtol=1e-5)
    npt.assert_allclose(cos.mnu, 0.06, rtol=1e-12)
    assert cos.pk_grid.shape == (len(k), len(z))
    assert cos.pk_cb_grid.shape == (len(k), len(z))
    assert cos.dlnpk_dlnk.shape == (len(k), len(z))
    assert cos.hmf_grid.shape == (len(Mh), len(z))
    # Massive neutrinos suppress total matter relative to CDM+baryons on small scales
    assert np.all(cos.pk_cb_grid[-1] > cos.pk_grid[-1])


def test_cosmology_accepts_preset_and_custom_astropy():
    z = np.array([0.5, 1.0])
    k = np.logspace(-2, 0, 10)
    Mh = np.logspace(11, 13, 5)

    cos_massless = Cosmology(z, k, Mh, preset="planck18_massless", use_little_h=False)
    npt.assert_allclose(cos_massless.Om0, 0.3111, rtol=1e-4)
    assert cos_massless.mnu == 0.0
    npt.assert_allclose(cos_massless.pk_cb_grid, cos_massless.pk_grid, rtol=0.0, atol=0.0)

    custom = FlatLambdaCDM(H0=70.0, Om0=0.30, Ob0=0.05, Tcmb0=2.7255)
    cos_custom = Cosmology(
        z, k, Mh, astropy_cosmo=custom, sigma8=0.80, ns=0.96, use_little_h=False
    )
    npt.assert_allclose(cos_custom.Om0, 0.30, rtol=1e-5)
    npt.assert_allclose(cos_custom.H0, 70.0, rtol=1e-5)
    assert cos_custom.mnu == 0.0


def test_cosmology_rejects_ambiguous_dual_specification():
    z = np.array([0.5, 1.0])
    k = np.logspace(-2, 0, 10)
    Mh = np.logspace(11, 13, 5)
    with pytest.raises(ValueError, match="at most one"):
        Cosmology(z, k, Mh, preset="planck18_massless", astropy_cosmo=Planck18)


def test_shot_noise_color_correction_order():
    z = np.linspace(0.5, 1.5, 5)
    k = np.logspace(-3, 1, 20)
    ells = np.array([100.0, 500.0, 1000.0])
    nu_obs = [353, 545, 857]

    cosmo = _StubCosmo(z, k)
    survey = _StubSurvey(z, ells, nu_obs)
    pk = _StubPk(cosmo, len(nu_obs))

    sn_gI = np.array([1.0, 2.0, 3.0])
    sn_II = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

    # Default: Maniyar+21 (color-correct after adding shot noise)
    ana_default = AnalysisModel(survey=survey, pk3d=pk)
    assert ana_default.color_correct_shot_noise is True
    _, cgI_m21, cII_m21 = ana_default.update_cl(theta_sn_gI=sn_gI, theta_sn_II=sn_II)

    # Zero shot noise baseline (pure clustering signal * cc)
    _, cgI_nosn, cII_nosn = ana_default.update_cl(
        theta_sn_gI=np.zeros(3), theta_sn_II=np.zeros(6)
    )

    # DopplerCIB convention (color-correct before adding shot noise)
    ana_doppler = AnalysisModel(survey=survey, pk3d=pk, color_correct_shot_noise=False)
    _, cgI_dop, cII_dop = ana_doppler.update_cl(theta_sn_gI=sn_gI, theta_sn_II=sn_II)

    # Verify exact identities
    npt.assert_allclose(cgI_m21, cgI_nosn + sn_gI[:, None] * ana_default.cc_gI)
    npt.assert_allclose(cII_m21, cII_nosn + sn_II[:, None] * ana_default.cc_II)
    npt.assert_allclose(cgI_dop, cgI_nosn + sn_gI[:, None])
    npt.assert_allclose(cII_dop, cII_nosn + sn_II[:, None])
    # Difference must be exactly sn * (cc - 1) across all ell
    npt.assert_allclose(
        cgI_m21 - cgI_dop,
        np.broadcast_to(sn_gI[:, None] * (ana_default.cc_gI - 1.0), cgI_m21.shape),
    )
    npt.assert_allclose(
        cII_m21 - cII_dop,
        np.broadcast_to(sn_II[:, None] * (ana_default.cc_II - 1.0), cII_m21.shape),
    )
