"""Physics and numerical verification tests for pure-JAX CIB SED (Unit 2).

Independent oracles covering: (1) M21 legacy parity, CubicSpline derivative, endpoints,
dense positivity, OOB; (2) Y23 legacy parity (143-857 GHz + 100 GHz clipping fix),
scipy.simpson, n_quad=512 (SED & alpha), Y23/M21 flatness, sub-1-Hz projection bounds;
(3) h-invariance, L0 scaling, alpha_dust=1 z-invariance; (4) nu0_y23 (lambertw & K->1+
Taylor), theta_y23 limits (incl. 1e-50 Hz), gamma-L0 degeneracy & z>=5 break;
(5) doppler_alpha_y23 & bandpass_doppler_alpha_y23 (AD, 0 d/dgamma on GB, (3-alpha) flip);
(6) AD vs central FD, K=800 overflow safety, boundary 1st/2nd AD, & jitted VJP isolation.
"""

import math
from pathlib import Path
import re
from types import SimpleNamespace

from astropy.io import fits
import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import h as _H_SI, k as _KB_SI
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import lambertw

from galCIB.cib.snumodel import SnuModel
from galCIB.numerics.config import enable_x64
from galCIB.physics.cib.sed import (
    BandpassSet, Y23_SED_SPEC, bandpass_doppler_alpha_y23, doppler_alpha_y23,
    load_planck_bandpasses, nu0_y23, sed_m21, sed_y23, theta_y23,
)

enable_x64()

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FITS_PATH = _REPO_ROOT / "data" / "minimal" / "cib" / "filtered_snu_planck.fits"
_FILTER_DIR = _REPO_ROOT / "data" / "minimal" / "filters"
_HFI_FREQS = (100.0, 143.0, 217.0, 353.0, 545.0, 857.0)
_Y23_PARAMS = ("log10L0", "beta_dust", "T0", "alpha_dust", "gamma_dust")
_Y23_SHAPE = ("beta_dust", "T0", "alpha_dust", "gamma_dust")
_HFI_RE = re.compile(r"HFI__avg_(\d+)_")

# Module-level jitted callables (compiled once, reused across tests)
_sed_y23_jit = jax.jit(sed_y23)
_sed_m21_jit = jax.jit(sed_m21)
_alpha_bp_jit = jax.jit(bandpass_doppler_alpha_y23)
_m21_eval_jit = jax.jit(lambda tab, z: tab.evaluate(z))
_m21_dz_jit = jax.jit(jax.vmap(jax.jacfwd(lambda z_s, tab: tab.evaluate(z_s), 0), in_axes=(0, None)))

_nu0_dg = jax.jit(jax.grad(lambda z, b, t0, a, g: nu0_y23(z, b, t0, a, g), 4))
_theta_d1_nu = jax.jit(jax.grad(lambda nu, z, b, t0, a, g: theta_y23(nu, z, b, t0, a, g), 0))
_theta_d2_nu = jax.jit(jax.grad(lambda nu, z, b, t0, a, g: _theta_d1_nu(nu, z, b, t0, a, g), 0))
_alpha_d1_nu = jax.jit(jax.grad(lambda nu, z, b, t0, a, g: doppler_alpha_y23(nu, z, b, t0, a, g), 0))
_alpha_d2_nu = jax.jit(jax.grad(lambda nu, z, b, t0, a, g: _alpha_d1_nu(nu, z, b, t0, a, g), 0))
_alpha_dg = jax.jit(jax.grad(lambda nu, z, b, t0, a, g: doppler_alpha_y23(nu, z, b, t0, a, g), 5))
_theta_dln_nu = jax.jit(
    jax.grad(lambda lnu, z, b, t0, a, g: jnp.log(theta_y23(jnp.exp(lnu), z, b, t0, a, g)), 0)
)
_sed_eps_jacfwd = jax.jit(
    jax.jacfwd(
        lambda eps, g, bp, p: jnp.log(sed_y23(g, BandpassSet(bp.nu_obs_hz * (1.0 + eps), bp.weights, bp.nu_eff_ghz), p)),
        0,
    )
)


def _weighted_sum(arr: jax.Array) -> jax.Array:
    w_b = jnp.linspace(0.7, 1.4, arr.shape[0], dtype=jnp.float64)[:, None]
    w_z = jnp.linspace(1.3, 0.8, arr.shape[1], dtype=jnp.float64)[None, :]
    return jnp.sum(w_b * w_z * arr)


_sed_loss_and_grad = jax.jit(jax.value_and_grad(lambda p, g, bp: _weighted_sum(jnp.log(sed_y23(g, bp, p))), 0))
_alpha_loss_and_grad = jax.jit(jax.value_and_grad(lambda p, g, bp: _weighted_sum(bandpass_doppler_alpha_y23(g, bp, p)), 0))
_vjp_theta_sib = jax.jit(jax.grad(lambda nu, z, b, t0, a, g: theta_y23(nu, z, b, t0, a, g)[1], (0, 1, 2, 3, 4, 5)))
_vjp_alpha_sib = jax.jit(jax.grad(lambda nu, z, b, t0, a, g: doppler_alpha_y23(nu, z, b, t0, a, g)[1], (0, 1, 2, 3, 4, 5)))
_vjp_sed_l0_sib = jax.jit(
    jax.grad(lambda l0_v, g, bp, p: jnp.sum(jax.vmap(lambda l0: sed_y23(g, bp, {**p, "log10L0": l0}))(l0_v)[1]), 0)
)
_vjp_m21_oob_sib = jax.jit(jax.grad(lambda z_vec, tab: jnp.sum(tab.evaluate(z_vec)[:, 1]), 0))


def _load_raw_planck_filters() -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Independently parse native Planck HFI filter curves [Hz, response]."""
    out: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for p in sorted(_FILTER_DIR.iterdir()):
        if not p.is_file():
            continue
        m = _HFI_RE.search(p.name)
        if m:
            arr = np.loadtxt(p, comments="#")
            out[float(m.group(1))] = (arr[:, 1] * 1e9, arr[:, 2])
    return out


# 1. M21 TabulatedSED bit-exact parity, derivatives, endpoints, positivity, and OOB
def test_m21_tabulated_sed_legacy_parity_endpoints_positivity_and_oob(
    camb_cosmo_mnu, camb_grid_mnu, m21_planck_sed_all
):
    """M21 matches legacy (<1e-14), exact [0.012, 10.22] endpoints, dense >0, and OOB NaN."""
    legacy = SnuModel("M21", camb_cosmo_mnu, survey=None, nu_prime=list(_HFI_FREQS), m21_fdata=str(_FITS_PATH))
    np.testing.assert_allclose(np.asarray(_sed_m21_jit(camb_grid_mnu, m21_planck_sed_all)), legacy(None), rtol=1e-14, atol=0.0)

    with fits.open(_FITS_PATH) as hdul:
        snu_raw = np.asarray(hdul[0].data[:-1, :], dtype=np.float64)
        z_raw = np.asarray(hdul[1].data, dtype=np.float64)
    assert math.isclose(float(z_raw[0]), 0.012, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(z_raw[-1]), 10.22, rel_tol=0.0, abs_tol=1e-15)

    s_ends = np.asarray(_m21_eval_jit(m21_planck_sed_all, jnp.array([0.012, 10.22])))
    np.testing.assert_allclose(s_ends[:, 0], snu_raw[:, 0], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(s_ends[:, 1], snu_raw[:, -1], rtol=1e-14, atol=0.0)

    s_dense = np.asarray(_m21_eval_jit(m21_planck_sed_all, jnp.linspace(0.012, 10.22, 1000)))
    assert np.all(np.isfinite(s_dense) & (s_dense > 0.0))
    assert np.all(np.isnan(np.asarray(_m21_eval_jit(m21_planck_sed_all, jnp.array([0.0, 0.01199, 10.22001, 15.0])))))


def test_m21_tabulated_sed_exact_derivative_vs_scipy(m21_planck_sed_all):
    """Exact dS/dz via jax.jacfwd matches scipy.interpolate.CubicSpline.derivative(1) (<1e-14)."""
    with fits.open(_FITS_PATH) as hdul:
        snu_raw = np.asarray(hdul[0].data[:-1, :], dtype=np.float64)
        z_raw = np.asarray(hdul[1].data, dtype=np.float64)
    cs_d1 = CubicSpline(z_raw, snu_raw, axis=1, bc_type="not-a-knot", extrapolate=False).derivative(1)
    z_eval = np.array([0.012, 0.05, 0.37, 1.0, 2.45, 5.5, 9.9, 10.22], dtype=np.float64)
    np.testing.assert_allclose(np.asarray(_m21_dz_jit(jnp.asarray(z_eval), m21_planck_sed_all)).T, cs_d1(z_eval), rtol=1e-14, atol=0.0)


# 2. Y23 legacy parity, 100 GHz fix, Simpson oracle, n_quad=512, Y23/M21 flatness & sub-1-Hz bounds
def test_y23_sed_legacy_parity_100ghz_fix_and_m21_flatness(
    camb_cosmo_mnu, camb_grid_mnu, planck_bandpasses_all, m21_planck_sed_all
):
    """Y23 matches legacy (<1e-4) at 143–857 GHz, fixes 100 GHz clipping, and is flat vs M21."""
    survey_stub = SimpleNamespace(nu_obs=list(_HFI_FREQS), filters=_load_raw_planck_filters())
    p = Y23_SED_SPEC.defaults()
    theta_leg = (10.0 ** p["log10L0"], p["beta_dust"], p["T0"], p["alpha_dust"], p["gamma_dust"])

    s_leg = SnuModel("Y23", camb_cosmo_mnu, survey_stub)(theta_leg)
    s_jax = np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_all, p))

    # 143–857 GHz agree to <1e-4; 100 GHz confirms legacy's -32.9% lower-wing clipping
    np.testing.assert_allclose(s_jax[1:], s_leg[1:], rtol=1e-4, atol=0.0)
    ratio_100 = s_leg[0] / s_jax[0]
    assert np.all((ratio_100 > 0.65) & (ratio_100 < 0.70)), f"Unexpected 100 GHz ratio: {ratio_100}"

    # Y23 vs M21 geometric flatness (max/min < 1.5 over z in [0.5, 2.0] at 353/545/857 GHz)
    z = np.asarray(camb_grid_mnu.z)
    z_mid = (z >= 0.5) & (z <= 2.0)
    s_m21 = np.asarray(_sed_m21_jit(camb_grid_mnu, m21_planck_sed_all))
    rat = s_jax[3:, z_mid] / s_m21[3:, z_mid]
    assert np.all(np.max(rat, axis=1) / np.min(rat, axis=1) < 1.5)


def test_y23_sed_scipy_simpson_nquad512_and_sub1hz_projection(
    camb_grid_mnu, planck_bandpasses_all, planck_bandpasses_512
):
    """Native Y23 matches scipy.simpson (<1e-13); n_quad=512 (<2e-5 SED, <1e-4 alpha); sub-1-Hz safe."""
    p = Y23_SED_SPEC.defaults()
    L0 = 10.0 ** p["log10L0"]
    beta, T0, alpha, gamma = p["beta_dust"], p["T0"], p["alpha_dust"], p["gamma_dust"]
    z, chi_mpc = np.asarray(camb_grid_mnu.z), np.asarray(camb_grid_mnu.chi_mpc)
    Td = T0 * (1.0 + z) ** alpha
    K = gamma + beta + 3.0
    x0 = float(np.real(K + lambertw(-K * math.exp(-K))))
    nu0 = (_KB_SI / _H_SI) * Td * x0

    raw_filters = _load_raw_planck_filters()
    s_ref = np.zeros((len(_HFI_FREQS), len(z)), dtype=np.float64)
    for b, fghz in enumerate(_HFI_FREQS):
        nu_obs, resp = raw_filters[fghz]
        norm = simpson(resp, x=nu_obs)
        r = (nu_obs[:, None] * (1.0 + z)[None, :]) / nu0[None, :]
        pos = r > 0.0
        r_pos = np.where(pos, r, 1.0)
        x_gb = np.where(pos & (r < 1.0), x0 * r_pos, 1.0)
        th_gb = (r_pos ** (beta + 3.0)) * (math.expm1(x0) / np.expm1(x_gb))
        th = np.where(pos, np.where(r < 1.0, th_gb, r_pos ** (-gamma)), 0.0)
        s_ref[b] = (L0 * simpson(th * resp[:, None], x=nu_obs, axis=0) / norm) / ((chi_mpc**2) * (1.0 + z))

    s_native = np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_all, p))
    # <= 1e-13 (~450 ULP float64 summation/libm rounding across ~16,800 HFI FTS nodes; observed 1.6–2.3e-14 across CPUs)
    np.testing.assert_allclose(s_native, s_ref, rtol=1e-13, atol=0.0)

    bp_512_all = load_planck_bandpasses(_FILTER_DIR, n_quad=512)
    np.testing.assert_allclose(np.asarray(_sed_y23_jit(camb_grid_mnu, bp_512_all, p)), s_native, rtol=2e-5, atol=0.0)
    np.testing.assert_allclose(
        np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_512, p)), s_native[3:], rtol=2e-5, atol=0.0
    )
    al_native = np.asarray(_alpha_bp_jit(camb_grid_mnu, planck_bandpasses_all, p))
    np.testing.assert_allclose(
        np.asarray(_alpha_bp_jit(camb_grid_mnu, bp_512_all, p)), al_native, rtol=1e-4, atol=1e-4
    )

    # Sub-1-Hz _project_bandpass_weights stays strictly within [nu_min, nu_max] & preserves linear moments
    nu_sub = np.linspace(0.0, 0.5, 101)
    resp_sub = np.exp(-(((nu_sub - 0.1) / 0.05) ** 2))
    bp_sub = BandpassSet.from_dict({1.0: (nu_sub, resp_sub)}, n_quad=16)
    nu_q, w_q = np.asarray(bp_sub.nu_obs_hz[0]), np.asarray(bp_sub.weights[0])
    assert nu_q.min() >= 0.0 and nu_q.max() <= 0.5 and math.isclose(float(w_q.sum()), 1.0, rel_tol=1e-14)
    mean_ref = simpson(nu_sub * resp_sub, x=nu_sub) / simpson(resp_sub, x=nu_sub)
    assert math.isclose(float(np.dot(w_q, nu_q)), mean_ref, rel_tol=1e-14)


# 3. Strict h-invariance, L0 scaling & alpha_dust=1 exact z-invariance symmetry
def test_strict_little_h_invariance_l0_scaling_and_alpha1_symmetry(
    camb_grid_mnu, camb_grid_mnu_h, planck_bandpasses_all, m21_planck_sed_all
):
    """sed_y23/sed_m21/alpha_bp are h-invariant (<1e-14); alpha_dust=1 is z-invariant (<1e-13)."""
    p = Y23_SED_SPEC.defaults()
    s_y23 = np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_all, p))
    np.testing.assert_allclose(np.asarray(_sed_y23_jit(camb_grid_mnu_h, planck_bandpasses_all, p)), s_y23, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(
        np.asarray(_sed_m21_jit(camb_grid_mnu_h, m21_planck_sed_all)),
        np.asarray(_sed_m21_jit(camb_grid_mnu, m21_planck_sed_all)),
        rtol=1e-14, atol=0.0,
    )
    al_bp = np.asarray(_alpha_bp_jit(camb_grid_mnu, planck_bandpasses_all, p))
    np.testing.assert_allclose(np.asarray(_alpha_bp_jit(camb_grid_mnu_h, planck_bandpasses_all, p)), al_bp, rtol=1e-14, atol=0.0)

    s_10x = np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_all, {**p, "log10L0": p["log10L0"] + 1.0}))
    np.testing.assert_allclose(s_10x, 10.0 * s_y23, rtol=1e-14, atol=0.0)

    # Exact alpha_dust = 1.0 symmetry: Td(z) ~ (1+z) cancels nu_rest = nu_obs*(1+z) identically
    p_a1 = {**p, "alpha_dust": 1.0}
    geom = (np.asarray(camb_grid_mnu.chi_mpc) ** 2) * (1.0 + np.asarray(camb_grid_mnu.z))
    tf_a1 = np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_all, p_a1)) * geom[None, :]
    al_a1 = np.asarray(_alpha_bp_jit(camb_grid_mnu, planck_bandpasses_all, p_a1))
    np.testing.assert_allclose(tf_a1, np.broadcast_to(tf_a1[:, :1], tf_a1.shape), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(al_a1, np.broadcast_to(al_a1[:, :1], al_a1.shape), rtol=1e-13, atol=1e-13)


# 4. Analytic Y23 SED, Lambert-W0 & K -> 1+ Taylor properties
def test_nu0_y23_stationary_slope_lambertw_and_small_k_taylor():
    """nu0_y23 satisfies x0/(1-e^-x0)==K, matches lambertw (<1e-14), and stays exact as K -> 1+."""
    z = np.array([0.0, 0.5, 1.2, 3.0, 6.0])
    for beta, T0, alpha, gamma in ((1.98, 21.13, 0.21, 1.7), (0.5, 15.0, 0.0, 0.5), (3.5, 40.0, 0.6, 4.0)):
        Td = T0 * (1.0 + z) ** alpha
        K = gamma + beta + 3.0
        nu0 = np.asarray(nu0_y23(z, beta, T0, alpha, gamma))
        x0 = (_H_SI / _KB_SI) * nu0 / Td
        np.testing.assert_allclose(x0 / (-np.expm1(-x0)), K, rtol=1e-14, atol=0.0)
        nu0_ref = np.real((_KB_SI / _H_SI) * Td * (K + lambertw(-K * math.exp(-K))))
        np.testing.assert_allclose(nu0, nu0_ref, rtol=1e-14, atol=0.0)

    # K = 1 + 3.74e-11 (K -> 1+ Taylor branch: x0 = 2*eps_K + O(eps_K^2), dx0/dK -> 2)
    g_sk = -2.0 + 3.74e-11
    eps_actual = g_sk + 2.0
    nu0_sk = float(nu0_y23(0.0, 0.0, 20.0, 0.0, g_sk))
    dnu0_dg = float(_nu0_dg(0.0, 0.0, 20.0, 0.0, g_sk))
    scale = (_KB_SI / _H_SI) * 20.0
    assert np.isfinite(nu0_sk) and np.isfinite(dnu0_dg)
    assert math.isclose(nu0_sk / scale, 2.0 * eps_actual, rel_tol=1e-9)
    assert math.isclose(dnu0_dg / scale, 2.0, rel_tol=1e-9)


def test_theta_y23_normalization_c1_limits_tiny_nu_and_gamma_degeneracy(camb_grid_mnu, planck_bandpasses_512):
    """Theta(nu0)=1, C^1, RJ/Wien/1e-50 Hz accuracy, gamma-L0 degeneracy (<1e-8), and z>=5 break."""
    beta, T0, alpha, gamma, z = 1.98, 21.13, 0.21, 1.7, 1.0
    nu0 = float(nu0_y23(z, beta, T0, alpha, gamma))
    x0 = (_H_SI / _KB_SI) * nu0 / (T0 * (1.0 + z) ** alpha)

    assert float(theta_y23(nu0, z, beta, T0, alpha, gamma)) == 1.0
    assert float(theta_y23(0.0, z, beta, T0, alpha, gamma)) == 0.0

    eps = 1e-11
    assert math.isclose(float(theta_y23(nu0 * (1.0 - eps), z, beta, T0, alpha, gamma)), 1.0 + gamma * eps, rel_tol=1e-13)
    assert math.isclose(float(theta_y23(nu0 * (1.0 + eps), z, beta, T0, alpha, gamma)), 1.0 - gamma * eps, rel_tol=1e-13)
    assert math.isclose(float(_theta_d1_nu(nu0 * (1.0 - 1e-12), z, beta, T0, alpha, gamma)), -gamma / nu0, rel_tol=1e-11)
    assert math.isclose(float(_theta_d1_nu(nu0 * (1.0 + 1e-12), z, beta, T0, alpha, gamma)), -gamma / nu0, rel_tol=1e-11)

    # Rayleigh-Jeans scaling & normal float64 accuracy at 1e-50 Hz (~1.58e-247, no premature underflow)
    nu_rj = 1e-6 * nu0
    rj_exact = ((nu_rj / nu0) ** (beta + 2.0)) * (math.expm1(x0) / x0)
    th_rj = float(theta_y23(nu_rj, z, beta, T0, alpha, gamma))
    assert math.isclose(th_rj, rj_exact, rel_tol=1e-5)
    assert math.isclose(float(theta_y23(2.0 * nu_rj, z, beta, T0, alpha, gamma)) / th_rj, 2.0 ** (beta + 2.0), rel_tol=1e-5)

    nu_50 = 1e-50
    rj_50 = math.exp((beta + 2.0) * math.log(nu_50 / nu0) + math.log(math.expm1(x0) / x0))
    th_50 = float(theta_y23(nu_50, z, beta, T0, alpha, gamma))
    assert th_50 > 1e-248 and math.isclose(th_50, rj_50, rel_tol=1e-12)
    assert np.isfinite(float(_theta_d1_nu(nu_50, z, beta, T0, alpha, gamma)))

    r_hi = np.array([1.0, 1.5, 4.0, 20.0])
    np.testing.assert_allclose(np.asarray(theta_y23(r_hi * nu0, z, beta, T0, alpha, gamma)), r_hi ** (-gamma), rtol=1e-14, atol=0.0)

    # Exact gamma_dust-L0 degeneracy (<1e-8) over 0.8 <= z <= 1.6 for 353/545/857 GHz
    z_mask = (np.asarray(camb_grid_mnu.z) >= 0.8) & (np.asarray(camb_grid_mnu.z) <= 1.6)
    p_base = Y23_SED_SPEC.defaults()
    s_ref = np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_512, p_base))[:, z_mask]
    for g_alt in (1.0, 2.5, 3.5):
        s_alt = np.asarray(_sed_y23_jit(camb_grid_mnu, planck_bandpasses_512, {**p_base, "gamma_dust": g_alt}))[:, z_mask]
        ratio = s_alt / s_ref
        assert (np.max(ratio) - np.min(ratio)) / np.mean(ratio) < 1e-8

    # Degeneracy breaks at 857 GHz for z >= 5 (rest-frame crosses nu0 into Wien power-law)
    z_hi = jnp.array([1.0, 5.0, 6.0], dtype=jnp.float64)
    nu_857 = planck_bandpasses_512.nu_obs_hz[2:3, :, None] * (1.0 + z_hi)[None, None, :]
    w_857 = planck_bandpasses_512.weights[2:3, :, None]
    f17 = np.asarray(jnp.sum(w_857 * theta_y23(nu_857, z_hi[None, None, :], beta, T0, alpha, 1.7), axis=1)[0])
    f35 = np.asarray(jnp.sum(w_857 * theta_y23(nu_857, z_hi[None, None, :], beta, T0, alpha, 3.5), axis=1)[0])
    r_break = f35 / f17
    assert (np.max(r_break) - np.min(r_break)) / np.mean(r_break) > 0.1


# 5. Doppler spectral index alpha(nu, z) & bandpass-averaged Doppler index
def test_doppler_alpha_y23_autodiff_limits_continuity_and_exact_zero_dgamma():
    """doppler_alpha_y23 matches d ln Theta/d ln nu (<1e-12), limits, and exact 0.0 d/dgamma on GB."""
    beta, T0, alpha, gamma, z = 1.98, 21.13, 0.21, 1.7, 1.0
    nu0 = float(nu0_y23(z, beta, T0, alpha, gamma))

    assert math.isclose(float(doppler_alpha_y23(0.0, z, beta, T0, alpha, gamma)), beta + 2.0, rel_tol=1e-14)
    for r in (1.0, 1.5, 10.0):
        assert math.isclose(float(doppler_alpha_y23(r * nu0, z, beta, T0, alpha, gamma)), -gamma, rel_tol=1e-14)
    assert math.isclose(float(doppler_alpha_y23(nu0 * (1.0 - 1e-12), z, beta, T0, alpha, gamma)), -gamma, rel_tol=1e-11)

    for r in (1e-5, 0.01, 0.05, 0.3, 0.85, 0.999, 1.5, 5.0):
        nu_val = r * nu0
        al_an = float(doppler_alpha_y23(nu_val, z, beta, T0, alpha, gamma))
        al_ad = float(_theta_dln_nu(math.log(nu_val), z, beta, T0, alpha, gamma))
        assert math.isclose(al_an, al_ad, rel_tol=1e-12, abs_tol=1e-12)
        if r < 1.0:
            assert float(_alpha_dg(nu_val, z, beta, T0, alpha, gamma)) == 0.0


def test_bandpass_doppler_alpha_log_shift_delta_l0_and_sign_flip(
    synthetic_grid, camb_grid_mnu, planck_bandpasses_512, planck_bandpasses_all
):
    """bandpass_doppler_alpha_y23 matches d ln S/deps, delta limit, L0 invariance, & (3-alpha) flip."""
    p = Y23_SED_SPEC.defaults()
    al_bp = np.asarray(_alpha_bp_jit(synthetic_grid, planck_bandpasses_512, p))
    al_jac = np.asarray(_sed_eps_jacfwd(jnp.asarray(0.0, dtype=jnp.float64), synthetic_grid, planck_bandpasses_512, p))
    np.testing.assert_allclose(al_bp, al_jac, rtol=1e-12, atol=1e-12)

    freqs = (100.0, 353.0, 857.0, 2500.0)
    al_delta = np.asarray(_alpha_bp_jit(synthetic_grid, BandpassSet.from_delta(freqs), p))
    nu_rest = np.asarray(freqs)[:, None] * 1e9 * (1.0 + np.asarray(synthetic_grid.z))[None, :]
    al_exact = np.asarray(
        doppler_alpha_y23(nu_rest, synthetic_grid.z[None, :], p["beta_dust"], p["T0"], p["alpha_dust"], p["gamma_dust"])
    )
    np.testing.assert_allclose(al_delta, al_exact, rtol=1e-14, atol=0.0)

    al_no_l0 = np.asarray(_alpha_bp_jit(synthetic_grid, planck_bandpasses_512, {k: p[k] for k in _Y23_SHAPE}))
    al_alt_l0 = np.asarray(_alpha_bp_jit(synthetic_grid, planck_bandpasses_512, {**p, "log10L0": -1.5}))
    np.testing.assert_allclose(al_no_l0, al_bp, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(al_alt_l0, al_bp, rtol=1e-14, atol=0.0)

    # Astrophysical Doppler factor (3 - alpha) flips sign from <0 (100 GHz, low z) to >0 (857 GHz, high z)
    al_all = np.asarray(_alpha_bp_jit(camb_grid_mnu, planck_bandpasses_all, p))
    boost = 3.0 - al_all
    assert boost[0, 0] < -0.5 and boost[-1, -1] > 3.0 and np.all(np.diff(al_all, axis=1) < 0.0)


# 6. Automatic differentiation, huge-K overflow safety, boundary AD, and VJP isolation
def test_y23_jax_grad_matches_central_finite_differences(synthetic_grid, planck_bandpasses_512):
    """jitted jax.grad matches central FD (<1e-6) for all 5 Y23 params on sed_y23 and alpha_bp."""
    base = {"log10L0": -6.8, "beta_dust": 1.85, "T0": 14.0, "alpha_dust": 0.25, "gamma_dust": 1.9}
    p_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in base.items()}

    for label, fn, names in (
        ("sed_y23", _sed_loss_and_grad, _Y23_PARAMS),
        ("alpha_bp", _alpha_loss_and_grad, _Y23_SHAPE),
    ):
        val, grads = fn(p_jax, synthetic_grid, planck_bandpasses_512)
        assert np.isfinite(float(val))
        if label == "alpha_bp":
            assert float(grads["log10L0"]) == 0.0
        for name in names:
            g_ad = float(grads[name])
            eps = 1e-6 * max(1.0, abs(base[name]))
            fp, _ = fn({**p_jax, name: jnp.asarray(base[name] + eps)}, synthetic_grid, planck_bandpasses_512)
            fm, _ = fn({**p_jax, name: jnp.asarray(base[name] - eps)}, synthetic_grid, planck_bandpasses_512)
            g_fd = (float(fp) - float(fm)) / (2.0 * eps)
            rel = abs(g_ad - g_fd) / max(1.0, abs(g_fd))
            assert np.isfinite(g_ad) and rel < 1e-6, f"{label} grad[{name}]: AD={g_ad:.8e}, FD={g_fd:.8e}, rel={rel:.2e}"


def test_y23_overflow_free_huge_k_and_boundary_1st_2nd_ad():
    """Overflow-free K=800 greybody and finite 1st/2nd AD at nu=0, 1e-297, nu0, and nu>>nu0."""
    bk, T0k, ak, gk, zk = 2.0, 20.0, 0.2, 795.0, 1.0
    nu0_k = float(nu0_y23(zk, bk, T0k, ak, gk))
    assert math.isclose((_H_SI / _KB_SI) * nu0_k / (T0k * (1.0 + zk) ** ak), 800.0, rel_tol=1e-14)
    for r in (0.99, 1.0, 1.01):
        nu_v = jnp.asarray(r * nu0_k, dtype=jnp.float64)
        vals = (
            theta_y23(nu_v, zk, bk, T0k, ak, gk), _theta_d1_nu(nu_v, zk, bk, T0k, ak, gk),
            _theta_d2_nu(nu_v, zk, bk, T0k, ak, gk), doppler_alpha_y23(nu_v, zk, bk, T0k, ak, gk),
            _alpha_d1_nu(nu_v, zk, bk, T0k, ak, gk), _alpha_d2_nu(nu_v, zk, bk, T0k, ak, gk),
        )
        assert all(np.isfinite(float(v)) for v in vals)

    beta, T0, alpha, gamma, z = 1.98, 21.13, 0.21, 1.7, 1.0
    nu0 = float(nu0_y23(z, beta, T0, alpha, gamma))
    for nu_test in (0.0, 1e-297, nu0, 1e200 * nu0):
        nu_a = jnp.asarray(nu_test, dtype=jnp.float64)
        th_vals = (theta_y23(nu_a, z, beta, T0, alpha, gamma), _theta_d1_nu(nu_a, z, beta, T0, alpha, gamma), _theta_d2_nu(nu_a, z, beta, T0, alpha, gamma))
        al_vals = (doppler_alpha_y23(nu_a, z, beta, T0, alpha, gamma), _alpha_d1_nu(nu_a, z, beta, T0, alpha, gamma), _alpha_d2_nu(nu_a, z, beta, T0, alpha, gamma))
        assert all(np.isfinite(float(v)) for v in (*th_vals, *al_vals))
        if nu_test in (0.0, 1e-297, 1e200 * nu0):
            assert all(float(v) == 0.0 for v in th_vals)


def test_jitted_vjp_isolation_from_invalid_and_extreme_siblings(
    synthetic_grid, planck_bandpasses_512, m21_planck_sed_all
):
    """Invalid/extreme siblings (beta=inf, T0=-1/1e300, nu=1e-297, gamma=inf, log10L0=inf, OOB z) leak 0 NaN."""
    base = (8e11, 1.0, 1.98, 21.13, 0.21, 1.7)
    bad_cases = ((0, -5.0), (0, 1e-297), (1, -2.0), (2, jnp.inf), (3, -1.0), (3, 1e300), (4, 1000.0), (5, jnp.inf))
    for fn, vjp_fn in ((theta_y23, _vjp_theta_sib), (doppler_alpha_y23, _vjp_alpha_sib)):
        ref_g = jax.grad(lambda *a: fn(*a), (0, 1, 2, 3, 4, 5))(*base)
        for bad_idx, bad_val in bad_cases:
            args = [jnp.array([bad_val if i == bad_idx else v, v], dtype=jnp.float64) for i, v in enumerate(base)]
            for g_arr, g_ref in zip(vjp_fn(*args), ref_g):
                g_np = np.asarray(g_arr)
                assert np.all(np.isfinite(g_np)) and g_np[0] == 0.0
                np.testing.assert_allclose(g_np[1], float(g_ref), rtol=1e-14, atol=0.0)

    p = Y23_SED_SPEC.defaults()
    g_l0 = np.asarray(_vjp_sed_l0_sib(jnp.array([jnp.inf, p["log10L0"]]), synthetic_grid, planck_bandpasses_512, p))
    g_l0_ref = float(
        jax.grad(lambda l0: jnp.sum(sed_y23(synthetic_grid, planck_bandpasses_512, {**p, "log10L0": l0})))(p["log10L0"])
    )
    assert np.all(np.isfinite(g_l0)) and g_l0[0] == 0.0
    np.testing.assert_allclose(g_l0[1], g_l0_ref, rtol=1e-14, atol=0.0)

    g_z = np.asarray(_vjp_m21_oob_sib(jnp.array([20.0, 1.25], dtype=jnp.float64), m21_planck_sed_all))
    g_z_ref = float(jax.grad(lambda z_s: jnp.sum(m21_planck_sed_all.evaluate(z_s)))(1.25))
    assert np.all(np.isfinite(g_z)) and g_z[0] == 0.0
    np.testing.assert_allclose(g_z[1], g_z_ref, rtol=1e-14, atol=0.0)
