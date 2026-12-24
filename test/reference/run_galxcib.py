"""Pure-JAX galCIB vs DopplerCIB gal x CIB comparison runner.

Run ``test/reference/gen_galxcib_reference.py`` first to produce
``data/cl_galxcib_dopplercib_planck.npz`` (gitignored).

Importable: ``compare()`` returns ratios so ``test/test_reference_galxcib.py``
imports cleanly with zero legacy Phase-1 NumPy dependencies.
"""

import sys
from pathlib import Path
import warnings

import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

from galCIB import (  # noqa: E402
    CIBTracer,
    GalaxySurvey,
    GalaxyTracer,
    angular_power_spectrum,
    compute_halo_structure,
)
from galCIB.halo.profiles import nfw_profile  # noqa: E402
from galCIB.physics.cib.sed import load_m21_planck_sed  # noqa: E402

REPO = H.REPO
NU_OBS = [353, 545, 857]
REFERENCE = REPO / "data" / "cl_galxcib_dopplercib_planck.npz"
PK_REFERENCE = REPO / "data" / "plin_unit_Mpc_DopplerCIB.p"
_FITS_PATH = REPO / "data" / "minimal" / "cib" / "filtered_snu_planck.fits"


def compare(verbose=True):
    """Return ``{(variant, nu): {'1h','2h','tot','sel'}}`` of galCIB/DopplerCIB ratios."""
    ref = np.load(REFERENCE)
    ells, z, mass = ref["ells"], ref["z"], ref["mass"]
    if verbose:
        print(
            f"[ref] z {z.shape} [{z[0]:.2f},{z[-1]:.2f}]  M {mass.shape}  "
            f"ells {ells.shape}  hmf ratio {ref['hmf_ratio_span']}"
        )

    pz = np.load(H.INPUTS_DIR / "pz.npz")["pz"]
    pz = pz / simpson(pz, x=z)
    zp, k, pk_full = H.load_reference_pk()
    pk_ref = np.array([np.interp(z, zp, pk_full[i]) for i in range(len(k))])

    cos = H.build_cosmology(z, k, pk_ref=pk_ref, mass=mass)
    grid = cos.to_jax_grid()
    surv = GalaxySurvey.from_grid(grid, pz=pz, mag_alpha=2.225, normalize=False, name="elg")
    sed_m21 = load_m21_planck_sed(_FITS_PATH, nu_obs=tuple(float(n) for n in NU_OBS))

    hod_p = {
        "gamma": float(H.THETA_CEN[0]),
        "log10Mc": float(H.THETA_CEN[1]),
        "sigmaM": float(H.THETA_CEN[2]),
        "Ac": float(H.THETA_CEN[3]),
        "As": float(H.THETA_SAT[0]),
        "log10M0": float(np.log10(H.THETA_SAT[1])),
        "log10M1": float(np.log10(H.THETA_SAT[2])),
        "alpha_sat": float(H.THETA_SAT[3]),
    }
    sfr_p = {
        "eta_max": float(H.THETA_SFR_M21[0]),
        "log10Mpeak": float(H.THETA_SFR_M21[1]),
        "sigmaM0": float(H.THETA_SFR_M21[2]),
        "tau": float(H.THETA_SFR_M21[3]),
        "zc": float(H.THETA_SFR_M21[4]),
        "mup_Mpeak": 0.0,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        st = compute_halo_structure(
            grid,
            delta_h=200.0,
            delta_wrt="mean",
            halo_convention="legacy_dopplercib",
            use_cb=False,
        )
        u_nfw = nfw_profile(grid, st)
        gal = GalaxyTracer.from_model(
            grid, st, surv, hod="DESI-ELG", hod_params=hod_p, profile=u_nfw, strict_conformity=False
        )
        cib = CIBTracer.from_model(
            grid,
            st,
            sed_m21,
            sfr_model="M21",
            sfr_params=sfr_p,
            profile=u_nfw,
            emissivity_kwargs={
                "evolve_z": True,
                "use_cb": False,
                "use_exact_Ez": False,
            },
        )
    cl_gI = angular_power_spectrum(
        grid,
        gal,
        cib,
        structure=st,
        ell=jnp.asarray(ells, dtype=jnp.float64),
        hmalpha=1.0,
        one_halo_damping=False,
        include_cross_cen_cen=True,
        limber_offset=0.0,
        interp_mode="lin_k",
        oob_policy="clamp",
        apply_color_correction=False,
    )
    c1_all = np.asarray(cl_gI.cl_1h)
    c2_all = np.asarray(cl_gI.cl_2h)

    sel = (ells > 200) & (ells < 2000)
    j6 = int(np.argmin(abs(ells - 600)))
    out = {}
    for variant in ("shared", "internal"):
        if verbose:
            label = "shared hmf+bias forced" if variant == "shared" else "DopplerCIB internal"
            print(f"\n=== variant: {variant} ({label}) ===")
            print(
                f"{'nu':>5} {'1h l=100':>9} {'1h l=600':>9} {'1h med':>9} "
                f"{'2h l=100':>9} {'2h l=600':>9} {'2h med':>9} {'tot med':>9}"
            )
        for i, nu in enumerate(NU_OBS):
            c1, c2 = c1_all[i], c2_all[i]
            r1h = ref[f"{variant}_1h_{nu}"]
            r2h = ref[f"{variant}_2h_{nu}"]
            a1, a2 = c1 / r1h, c2 / r2h
            at = (c1 + c2) / (r1h + r2h)
            out[(variant, nu)] = {"1h": a1, "2h": a2, "tot": at, "sel": sel}
            if verbose:
                print(
                    f"{nu:>5} {a1[0]:9.4f} {a1[j6]:9.4f} "
                    f"{np.median(a1[sel]):9.4f} {a2[0]:9.4f} {a2[j6]:9.4f} "
                    f"{np.median(a2[sel]):9.4f} {np.median(at[sel]):9.4f}"
                )
    return out


if __name__ == "__main__":
    compare()
