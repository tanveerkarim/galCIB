"""End-to-end pure-JAX pipeline verification tests.

1. ``test_minimal_pipeline_legacy_parity``: Reproduces the legacy
   ``test/end2end/{Wg,Wmu,cgg,cgI,cII}.txt`` reference vectors using the
   pure-JAX stack configured with explicit legacy compatibility switches.
2. ``test_minimal_pipeline_halomodel_canonical``: Exercises the high-level
   ``HaloModel`` end-to-end with locked canonical defaults (Astropy ``Planck18``
   with ``sum m_nu = 0.06 eV``, ``mass_def="200m"``, ``use_cb=True``,
   ``hmalpha=0.7``, Mead+2021 damping, Option B cross 1-halo, and Planck color
   corrections), verifying shapes, positivity, Cauchy-Schwarz, and finite AD.
"""

import math
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt

from galCIB import (
    CIBTracer,
    Cosmology,
    GalaxySurvey,
    GalaxyTracer,
    HaloModel,
    MagnificationTracer,
    angular_power_spectrum,
    compute_halo_structure,
    galaxy_windows,
    observed_galaxy_auto_cl,
    observed_galaxy_cib_cl,
)
from galCIB.halo.profiles import mixed_profile
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.sed import load_planck_bandpasses

enable_x64()

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _REPO_ROOT / "data" / "minimal"
_FILTER_DIR = _DATA_DIR / "filters"
_DNDZ_PATH = _DATA_DIR / "gal" / "dndz_extended.p"
_E2E_DIR = _REPO_ROOT / "test" / "end2end"
_NU_OBS = (353.0, 545.0, 857.0)


def _load_e2e_inputs():
    dndz_file = np.load(_DNDZ_PATH, allow_pickle=True)
    zs = dndz_file["zrange"]
    pz = dndz_file["dndz"].mean(axis=0)
    tail = np.arange(2.85, 10.05, 0.1)[2:]
    zs = np.concatenate((zs, tail)).astype(np.float64)
    pz = np.concatenate((pz, np.zeros_like(tail))).astype(np.float64)
    bp = load_planck_bandpasses(_FILTER_DIR, nu_obs=_NU_OBS)
    ells = np.arange(100, 2000, dtype=np.float64)
    ks = np.logspace(-3, 1, 500)
    mh = np.logspace(7, 15, 100)
    return zs, pz, bp, ells, ks, mh


def test_minimal_pipeline_legacy_parity():
    """Pure-JAX pipeline in legacy compatibility mode matches test/end2end/*.txt.

    Preserves the documented CAMB-vs-EH98 HMF transfer-function tolerances:
    - Wg, Wmu agree to < 1e-7
    - cgg agrees to < 0.2%
    - cgI agrees to < 1.0% (and lies in [1.004, 1.010])
    - cII agrees to < 4.5% (ordered 353 > 545 > 857 GHz by mean redshift)
    """
    zs, pz, bp, ells, ks, mh = _load_e2e_inputs()
    cosmo = Cosmology(zs, ks, mh, preset="planck18_massless", use_little_h=False)
    grid = cosmo.to_jax_grid()
    ell_j = jnp.asarray(ells, dtype=jnp.float64)

    surv = GalaxySurvey.from_grid(
        grid, pz=pz, mag_alpha=2.225, normalize=False, name="Example"
    )
    wins = galaxy_windows(grid, surv, normalize=False)
    expected_Wg = np.loadtxt(_E2E_DIR / "Wg.txt")
    expected_Wmu = np.loadtxt(_E2E_DIR / "Wmu.txt")
    npt.assert_allclose(np.asarray(wins.Wg), expected_Wg, rtol=1e-7, atol=0.0)
    npt.assert_allclose(np.asarray(wins.Wmu), expected_Wmu, rtol=1e-7, atol=0.0)

    prof_p = {"f_exp": 0.31701458, "tau_exp": 5.21965594, "lambda_NFW": 0.08534324}
    hod_p = {
        "gamma": 5.29784602,
        "log10Mc": 11.79855648,
        "sigmaM": 0.59689872,
        "Ac": 0.1,
        "As": 0.72366462,
        "log10M0": 11.77445494,
        "log10M1": 13.0,
        "alpha_sat": -0.19832352,
    }
    sfr_p = {
        "eta_max": 1.0,
        "log10Mpeak": 11.78,
        "sigmaM0": 2.47,
        "tau": 0.45,
        "zc": 1.93,
        "mup_Mpeak": 0.0,
    }
    sed_p = {
        "log10L0": math.log10(5e-14),
        "beta_dust": 1.98,
        "T0": 21.13,
        "alpha_dust": 0.21,
        "gamma_dust": 1.7,
    }
    ncen_ir_p = {"log10Mmin": 11.47, "sigma_lnM": 0.4, "mup_Mmin": 0.0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        st = compute_halo_structure(
            grid,
            delta_h=200.0,
            delta_wrt="mean",
            halo_convention="legacy_dopplercib",
            use_cb=False,
        )
        u_mix = mixed_profile(grid, st, prof_p)
        gal = GalaxyTracer.from_model(
            grid,
            st,
            surv,
            hod="DESI-ELG",
            hod_params=hod_p,
            profile=u_mix,
            strict_conformity=False,
            allow_negative_alpha=True,
        )
        cib = CIBTracer.from_model(
            grid,
            st,
            bp,
            sfr_model="M21",
            sfr_params=sfr_p,
            sed_model="Y23",
            sed_params=sed_p,
            ncen_ir="Zheng05",
            ncen_ir_params=ncen_ir_p,
            profile=u_mix,
            color_correction="planck",
            emissivity_kwargs={
                "evolve_z": True,
                "Nm_sub": 98,
                "use_cb": False,
                "use_exact_Ez": False,
            },
        )

    mu_lin = MagnificationTracer.from_survey(
        grid, surv, matter_model="halofit", pk_nl=grid.pk_grid
    )
    kw = dict(
        ell=ell_j,
        limber_offset=0.5,
        interp_mode="lin_k",
        oob_policy="clamp",
    )
    cgg = np.asarray(
        observed_galaxy_auto_cl(
            grid,
            gal,
            mag_tracer=mu_lin,
            structure=st,
            hmalpha=1.0,
            one_halo_damping=False,
            **kw,
        ).cl_tot
    )
    cgI = np.asarray(
        observed_galaxy_cib_cl(
            grid,
            gal,
            cib,
            mag_tracer=mu_lin,
            structure=st,
            hmalpha=1.0,
            one_halo_damping=False,
            include_cross_cen_cen=True,
            **kw,
        ).cl_tot
    )

    cl_II = angular_power_spectrum(
        grid, cib, structure=st, hmalpha=1.0, one_halo_damping=False, **kw
    )
    iu, ju = np.triu_indices(3)
    cII = np.asarray(cl_II.cl_tot)[iu, ju]

    assert cgg.shape == (1900,)
    assert cgI.shape == (3, 1900)
    assert cII.shape == (6, 1900)

    expected_cgg = np.loadtxt(_E2E_DIR / "cgg.txt")
    expected_cgI = np.loadtxt(_E2E_DIR / "cgI.txt")
    expected_cII = np.loadtxt(_E2E_DIR / "cII.txt")

    npt.assert_allclose(cgg, expected_cgg, rtol=2e-3)
    npt.assert_allclose(cgI, expected_cgI, rtol=1e-2)
    npt.assert_allclose(cII, expected_cII, rtol=4.5e-2)

    r_cgI = cgI / expected_cgI
    assert np.all((r_cgI > 1.004) & (r_cgI < 1.010))
    r_cII_med = np.median(cII / expected_cII, axis=1)
    assert r_cII_med[0] > r_cII_med[3] > r_cII_med[5] > 1.015


def test_minimal_pipeline_halomodel_canonical():
    """Canonical pure-JAX HaloModel end-to-end check on Planck18 (sum m_nu=0.06 eV)."""
    zs, pz, bp, _, ks, mh = _load_e2e_inputs()
    # Compact ell grid for fast end-to-end forward + AD verification on login node.
    ells = jnp.array([100.0, 300.0, 800.0, 1500.0, 2000.0], dtype=jnp.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cosmo_mnu = Cosmology(zs, ks, mh, use_little_h=False)
        grid = cosmo_mnu.to_jax_grid()
        surv = GalaxySurvey.from_grid(grid, pz=pz, mag_alpha=2.225, normalize=False, name="elg")
        hm = HaloModel(
            grid,
            ells,
            galaxy_surveys=surv,
            cib_sed_provider=bp,
            cib_sfr="M21",
            cib_sed="Y23",
            cib_ncen_ir="Zheng05",
            color_correction="planck",
            hod="DESI-ELG",
            gal_profile="mixed",
            cib_profile="mixed",
            allow_negative_alpha=True,
        )
        assert hm.mass_def == "200m"
        assert hm.halo_convention == "canonical"
        assert hm.use_cb is True
        out = hm.predict()

    gg = out[("elg", "elg")].cl_tot
    gi = out[("elg", "cib")].cl_tot
    ii = out[("cib", "cib")].cl_tot
    assert gg.shape == (5,) and gi.shape == (3, 5) and ii.shape == (3, 3, 5)
    assert bool(jnp.all(jnp.isfinite(gg)) & jnp.all(gg > 0.0))
    assert bool(jnp.all(jnp.isfinite(gi)))
    assert bool(jnp.all(jnp.isfinite(ii)))
    for i in range(3):
        assert bool(jnp.all(ii[i, i] > 0.0))
        assert bool(jnp.all(gi[i] ** 2 <= gg * ii[i, i] * (1.0 + 1e-12)))

    p0 = hm.defaults()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_mpeak = jax.grad(
            lambda x: jnp.sum(jnp.log(hm.predict({**p0, "cib.log10Mpeak": x})[("elg", "cib")].cl_tot ** 2))
        )(jnp.float64(p0["cib.log10Mpeak"]))
    assert bool(jnp.isfinite(g_mpeak)) and float(g_mpeak) != 0.0
