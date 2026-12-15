import os
import warnings

import numpy as np
import numpy.testing as npt

from galCIB import (
    Survey,
    Cosmology,
    get_hod_model,
    SatProfile,
    SFRModel,
    SnuModel,
    CIBModel,
    PkBuilder,
    AnalysisModel,
)
from galCIB.utils.io import load_my_filters


def _run_e2e_with_cosmology(cosmo, zs, pz, cib_filters, ells):
    example_survey = Survey(
        z=zs,
        pz=pz,
        mag_alpha=2.225,
        cib_filters=cib_filters,
        ells=ells,
        nside=1024,
        name="Example",
    )
    example_survey.compute_windows(cosmo)

    elg_hod_model = get_hod_model("DESI-ELG", cosmo)
    theta_prof_init = np.array([0.3, 6.14, 1])  # fexp, tau, LambdaNFW
    elg_sat_profile = SatProfile(cosmo, theta_prof_init, profile_type="mixed")

    hod_IR = get_hod_model("Zheng05", cosmo)
    sfr_model = SFRModel(name="M21", hod=hod_IR, fsub=0.134)
    snu_model_Y23 = SnuModel(name="Y23", cosmo=cosmo, survey=example_survey)
    cib_Y23 = CIBModel(sfr_model=sfr_model, snu_model=snu_model_Y23, hod_IR=hod_IR)

    pk_survey = PkBuilder(
        hod_model=elg_hod_model,
        cib_model=cib_Y23,
        gal_prof_model=elg_sat_profile,
        cib_prof_model=elg_sat_profile,
    )
    analysis = AnalysisModel(survey=example_survey, pk3d=pk_survey)

    theta_cen = np.array([5.29784602, 11.79855648, 0.59689872, 0.1])
    theta_sat = np.array([0.72366462, 10**11.77445494, 10**13.0, -0.19832352])
    theta_prof = np.array([0.31701458, 5.21965594, 0.08534324])
    theta_sfr_Y23 = np.array([1, 11.78, 2.47, 0.45, 1.93])
    theta_snu_Y23 = np.array([5e-14, 1.98, 21.13, 0.21, 1.7])
    theta_IR_Y23 = np.array([11.47, 0.4])

    cgg, cgI, cII = analysis.update_cl(
        theta_cen=theta_cen,
        theta_sat=theta_sat,
        theta_gal_prof=theta_prof,
        theta_cib_prof=theta_prof,
        theta_sfr=theta_sfr_Y23,
        theta_snu=theta_snu_Y23,
        theta_IR_hod=theta_IR_Y23,
        theta_sn_gI=np.zeros(3),
        theta_sn_II=np.zeros(6),
        hmalpha=1,
    )
    return example_survey.Wg, example_survey.Wmu, cgg, cgI, cII


def _load_e2e_inputs():
    data_dir = os.path.join(".", "data", "minimal")
    filters_dir = os.path.join(data_dir, "filters")
    dndz_file_path = os.path.join(data_dir, "gal", "dndz_extended.p")
    test_data_dir = os.path.join(".", "test", "end2end")

    dndz_file = np.load(dndz_file_path, allow_pickle=True)
    zs = dndz_file["zrange"]
    pz = dndz_file["dndz"].mean(axis=0)
    zs = np.concatenate((zs, np.arange(2.85, 10.05, 0.1)[2:]))
    pz = np.concatenate((pz, np.arange(2.85, 10.05, 0.1)[2:] * 0))

    nu_obs = [353, 545, 857]
    cib_filters = load_my_filters(filters_dir + "/", nu_obs=nu_obs)
    ells = np.arange(100, 2000)
    ks = np.logspace(-3, 1, 500)
    Mh = np.logspace(7, 15, 100)
    return zs, pz, cib_filters, ells, ks, Mh, test_data_dir


def test_minimal_pipeline():
    """End-to-end legacy regression using direct CAMB massless planck18 preset.

    Accounts for the known transfer-function difference between consistent CAMB
    Tinker+2008 HMF and the legacy Colossus reference (which silently used the
    Eisenstein-Hu 1998 transfer function inside HMF while using CAMB for P(k)):
    - Wg, Wmu agree to < 1e-7
    - cgg agrees to < 0.2% (nbar_g normalization cancels HMF amplitude shift)
    - cgI shifts by +0.55% to +0.85% (1 power of CIB HMF integral)
    - cII shifts by +2.0% to +4.1% (2 powers of high-z CIB HMF integral,
      ordered 353 > 545 > 857 GHz by mean redshift)
    """
    zs, pz, cib_filters, ells, ks, Mh, test_data_dir = _load_e2e_inputs()
    cosmo = Cosmology(zs, ks, Mh, preset="planck18_massless", use_little_h=False)
    Wg, Wmu, cgg, cgI, cII = _run_e2e_with_cosmology(cosmo, zs, pz, cib_filters, ells)

    expected_Wg = np.loadtxt(os.path.join(test_data_dir, "Wg.txt"))
    expected_Wmu = np.loadtxt(os.path.join(test_data_dir, "Wmu.txt"))
    npt.assert_allclose(Wg, expected_Wg, rtol=1e-7, atol=0)
    npt.assert_allclose(Wmu, expected_Wmu, rtol=1e-7, atol=0)

    assert cgg.shape == (1900,)
    assert cgI.shape == (3, 1900)
    assert cII.shape == (6, 1900)

    expected_cgg = np.loadtxt(os.path.join(test_data_dir, "cgg.txt"))
    expected_cgI = np.loadtxt(os.path.join(test_data_dir, "cgI.txt"))
    expected_cII = np.loadtxt(os.path.join(test_data_dir, "cII.txt"))

    npt.assert_allclose(cgg, expected_cgg, rtol=2e-3)
    npt.assert_allclose(cgI, expected_cgI, rtol=1e-2)
    npt.assert_allclose(cII, expected_cII, rtol=4.5e-2)

    # Verify expected physical sign and flatness of CAMB-vs-EH98 HMF shift
    r_cgI = cgI / expected_cgI
    assert np.all((r_cgI > 1.004) & (r_cgI < 1.010))
    # Frequency ordering in cII auto (indices 0=353x353, 3=545x545, 5=857x857):
    # higher-z 353 GHz sees larger CAMB-vs-EH98 HMF enhancement than 857 GHz.
    r_cII_med = np.median(cII / expected_cII, axis=1)
    assert r_cII_med[0] > r_cII_med[3] > r_cII_med[5] > 1.015


def test_minimal_pipeline_massive_neutrinos_vs_legacy():
    """Verify default Astropy Planck18 (sum m_nu = 0.06 eV) end-to-end shifts vs. legacy.

    Note on Phase-1 legacy pipeline scope: ``Cosmology.hmf_grid`` uses the
    Castorina+2014 CDM+baryon prescription (``P_cb + rho_cb,0``), whereas the
    untouched legacy NumPy ``SatProfile`` and ``PkBuilder`` exercised here
    still read total-matter ``pk_grid`` (``P_mm``) and ``mean_density0``
    (``rho_m,0``). Consistent pure-JAX 2-halo ``b_cb^2 * P_cb`` pairing is
    enforced via ``HaloStructure.use_cb`` in the upcoming Milestone 4
    ``galCIB.pk`` subpackage.

    Quantifies and bounds the expected shifts under this Phase-1 pipeline:
    - Wg, Wmu within 2e-4 of massless Planck18
    - cgg boosted at large scales (ell=100 > ell=1000) by ~+0.9-1.1%
    - cgI shifted by +0.4% to +1.9% vs. legacy
    - cII shifted by +2.8% to +7.5% vs. legacy (ordered 353 > 545 > 857 GHz)
    """
    zs, pz, cib_filters, ells, ks, Mh, test_data_dir = _load_e2e_inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cosmo_mnu = Cosmology(zs, ks, Mh, use_little_h=False)
    Wg, Wmu, cgg, cgI, cII = _run_e2e_with_cosmology(
        cosmo_mnu, zs, pz, cib_filters, ells
    )

    expected_Wg = np.loadtxt(os.path.join(test_data_dir, "Wg.txt"))
    expected_Wmu = np.loadtxt(os.path.join(test_data_dir, "Wmu.txt"))
    expected_cgg = np.loadtxt(os.path.join(test_data_dir, "cgg.txt"))
    expected_cgI = np.loadtxt(os.path.join(test_data_dir, "cgI.txt"))
    expected_cII = np.loadtxt(os.path.join(test_data_dir, "cII.txt"))

    npt.assert_allclose(Wg, expected_Wg, rtol=2e-4, atol=0)
    npt.assert_allclose(Wmu, expected_Wmu, rtol=2e-4, atol=0)

    r_cgg = cgg / expected_cgg
    assert np.all((r_cgg > 1.000) & (r_cgg < 1.015))
    # Fixed sigma_8 boosts large scales (k < k_fs, low ell) relative to small scales
    assert r_cgg[0] > r_cgg[900] + 0.005

    r_cgI = cgI / expected_cgI
    assert np.all((r_cgI > 1.004) & (r_cgI < 1.020))

    r_cII = cII / expected_cII
    assert np.all((r_cII > 1.025) & (r_cII < 1.080))
    r_cII_med = np.median(r_cII, axis=1)
    assert r_cII_med[0] > r_cII_med[3] > r_cII_med[5] > 1.028
