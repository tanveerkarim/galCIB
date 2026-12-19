"""Physics & numerical unit tests for Milestone 4 Unit 1 radial windows.

Independent oracles: (1) ``tail_simpson_weights`` SciPy parity & polynomial exactness;
(2) Cartwright extreme aspect ratios + AD, duplicate-node ``jacrev`` isolation, scale
invariance & grad vs FD; (3) EdS analytic ``W_g``/``W_kappa`` & ``O(Nz^-4)`` ``W_mu``
quad convergence; (4) invariants, symmetries, ``W_kappa`` cutoff & thin-shell limit;
(5) ``normalize_pz`` extreme amplitudes; (6) Planck18 CIB monopole, downsizing, Astropy
``chi_star`` & ELG magnitudes; (7) non-conflated ``Om0`` vs ``Ocb0``; (8) little-``h``
invariance of windows/Limber integrals & legacy ``h^2`` bias; (9) legacy/end2end parity,
``from_table`` & Mode-2 partial slice; (10) extreme ``chi`` VJP finiteness; (11) 1st/2nd-
order AD vs FD & Hessian boundaries; (12) reverse-mode VJP sibling isolation.
"""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import warnings

from astropy.cosmology import Planck18
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
from scipy.integrate import quad, simpson

from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.numerics.config import enable_x64
from galCIB.numerics.quadrature import simpson_integrate, simpson_weights, tail_simpson_weights
from galCIB.physics.cib.emissivity import combine_cib_emissivity
from galCIB.physics.cib.observables import mean_cib_intensity, mean_emissivity
from galCIB.physics.cib.sed import sed_y23
from galCIB.physics.cib.sfr import evaluate_sfr
from galCIB.survey.survey import Survey
from galCIB.survey.window import compute_Wcib, compute_Wg, compute_Wmu
from galCIB.tracers.windows import (
    GalaxySurvey, cib_geometric_window, cib_window, cmb_lensing_window, galaxy_window,
    galaxy_windows, mag_alpha_from_s, mag_s_from_alpha, magnification_window, normalize_pz,
)

enable_x64()
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DNDZ_PATH = _REPO_ROOT / "data" / "minimal" / "gal" / "dndz_extended.p"
_E2E_DIR = _REPO_ROOT / "test" / "end2end"
_C_KM_S, _RHO_CRIT_100 = 299792.458, 2.775366272458e11

# Module-level jitted helpers (compiled once and reused)
_simp_jit, _tail_jit = jax.jit(simpson_weights), jax.jit(tail_simpson_weights)
_simp_jac, _simp_hess = jax.jit(jax.jacrev(simpson_weights)), jax.jit(jax.jacfwd(jax.jacrev(simpson_weights)))
_tail0_jac = jax.jit(jax.jacrev(lambda x: tail_simpson_weights(x)[0]))
_tail0_hess = jax.jit(jax.jacfwd(jax.jacrev(lambda x: tail_simpson_weights(x)[0])))
_tail2_jac = jax.jit(jax.jacrev(lambda x: tail_simpson_weights(x)[2]))
_wg_jit = jax.jit(galaxy_window, static_argnames=("normalize",))
_wmu_jit = jax.jit(magnification_window, static_argnames=("normalize",))
_wk_jit, _wcib_jit, _norm_pz_jit = jax.jit(cmb_lensing_window), jax.jit(cib_window), jax.jit(normalize_pz)
_wmu_vjp = jax.jit(jax.grad(lambda g, c, a, n, rw: jnp.sum(rw * magnification_window(g.with_overrides(chi=c), n, mag_alpha=a)), argnums=(1, 2, 3)))
_vjp_jb = jax.jit(jax.grad(lambda j, g, bi: jnp.sum(jnp.delete(cib_window(g, j), bi))), static_argnums=(2,))
_vjp_wa = jax.jit(jax.grad(lambda a, g, n, bi: jnp.sum(magnification_window(g, n, mag_alpha=a, normalize=False)[bi + 1 :])), static_argnums=(3,))
_vjp_wg = jax.jit(jax.grad(lambda n, g, bi: jnp.sum(jnp.delete(galaxy_window(g, n, normalize=False), bi))), static_argnums=(2,))
_vjp_wn = jax.jit(jax.grad(lambda n, g, a, bi: jnp.sum(magnification_window(g, n, mag_alpha=a, normalize=False)[bi + 1 :])), static_argnums=(3,))
_wk_z_jit = jax.jit(lambda zv, g: cmb_lensing_window(g.with_overrides(z=zv)))
_vjp_kz = jax.jit(jax.grad(lambda zv, g, bi: jnp.sum(jnp.delete(cmb_lensing_window(g.with_overrides(z=zv)), bi))), static_argnums=(2,))
_vjp_kcs = jax.jit(jax.grad(lambda cs, zv, ch, g: jnp.sum(cmb_lensing_window(g.with_overrides(z=zv, chi=ch), chi_star=cs)), argnums=(0, 1, 2)))
_m2_jit = jax.jit(lambda p, nt, g: GalaxySurvey.from_grid(g, dndz_per_deg2_normed=p, Ntot_deg2=nt, normalize=True))
_vjp_m2 = jax.jit(jax.grad(lambda p, nt, g: (lambda s: jnp.sum(s.pz) + jnp.sum(s.dndz_per_deg2) + s.Ntot_deg2)(GalaxySurvey.from_grid(g, dndz_per_deg2_normed=p, Ntot_deg2=nt, normalize=True)), argnums=(0, 1)))


def _eds_chi(z: float, H0: float = 70.0) -> float:
    return 2.0 * (_C_KM_S / H0) * (1.0 - (1.0 + z) ** -0.5)


def _eds_dchi_dz(z: float, H0: float = 70.0) -> float:
    return (_C_KM_S / H0) * (1.0 + z) ** -1.5


def _smail_unnorm(z: np.ndarray | float, z0: float = 0.7, beta: float = 1.5):
    return (z**2) * np.exp(-np.power(z / z0, beta))


def _make_eds_grid(n_z: int, *, z_min: float = 0.05, z_max: float = 5.0, H0: float = 70.0, chi_star: float | None = None) -> CosmologyGrid:
    z, k, Mh = np.linspace(z_min, z_max, n_z), np.geomspace(1e-3, 1.0, 5), np.geomspace(1e10, 1e14, 5)
    Ez, c_H0, rc0, o = np.power(1.0 + z, 1.5), _C_KM_S / H0, _RHO_CRIT_100 * (H0 / 100.0) ** 2, np.ones((5, n_z))
    return CosmologyGrid.from_arrays(
        z=z, k=k, Mh=Mh, chi=2.0 * c_H0 * (1.0 - np.power(1.0 + z, -0.5)), dchi_dz=c_H0 * np.power(1.0 + z, -1.5),
        Hz=H0 * Ez, H0=H0, Om0=1.0, Ode0=0.0, Ob_z=np.full(n_z, 0.05), Om_z=np.ones(n_z), Ocb0=1.0, Onu0=0.0,
        Ocb_z=np.ones(n_z), Onu_z=np.zeros(n_z), rho_crit=rc0 * Ez * Ez, mean_density0=rc0, mean_cb_density0=rc0,
        pk_grid=o, pk_cb_grid=o, dlnpk_dlnk=np.zeros_like(o), hmf_grid=o, mnu=0.0, use_little_h=False, chi_star=chi_star,
    )


def _make_nonuniform_grid(n: int, seed: int = 123) -> np.ndarray:
    if n == 2:
        return np.array([0.2, 1.3], dtype=np.float64)
    return np.concatenate(([0.1], 0.1 + np.cumsum(np.random.default_rng(seed).uniform(0.03, 0.4, size=n - 1))))


def _load_e2e_dndz() -> tuple[np.ndarray, np.ndarray]:
    f, zt = np.load(_DNDZ_PATH, allow_pickle=True), np.arange(2.85, 10.05, 0.1)[2:]
    return np.concatenate((f["zrange"], zt)).astype(np.float64), np.concatenate((f["dndz"].mean(axis=0), np.zeros_like(zt))).astype(np.float64)


def _central_fd(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(xa)
    for idx in np.ndindex(xa.shape):
        dx = np.zeros_like(xa)
        step = eps * max(1.0, abs(float(xa[idx])))
        dx[idx] = step
        g[idx] = (float(fn(jnp.asarray(xa + dx))) - float(fn(jnp.asarray(xa - dx)))) / (2.0 * step)
    return g


def _exact_simpson4_weights(x_vals: tuple[Fraction, ...]) -> tuple[float, ...]:
    x0, x1, x2, x3 = x_vals
    h0, h1, h2 = x1 - x0, x2 - x1, x3 - x2
    w0, w1, w2 = (h0 + h1) * (2 * h0 - h1) / (6 * h0), (h0 + h1) ** 3 / (6 * h0 * h1), (h0 + h1) * (2 * h1 - h0) / (6 * h1)
    a, b, e = h2 * (2 * h2 + 3 * h1) / (6 * (h2 + h1)), h2 * (h2 + 3 * h1) / (6 * h1), h2**3 / (6 * h1 * (h2 + h1))
    return (float(w0), float(w1 - e), float(w2 + b), float(a))


# 1. tail_simpson_weights: SciPy parity & polynomial exactness
def test_tail_simpson_scipy_parity_and_polynomial_exactness():
    """SciPy parity (even/odd, uniform/nonuniform) + exact cubics/quadratics/trapezoid."""
    for n in (2, 3, 4, 5, 6, 7, 10, 11, 50, 100):
        for kind in ("uniform", "nonuniform"):
            x = np.linspace(0.1, 3.7, n) if kind == "uniform" else _make_nonuniform_grid(n, 100 + n)
            y = np.sin(1.7 * x) + 0.3 * np.cos(0.9 * x * x) + 0.2 * x
            wm = np.asarray(tail_simpson_weights(jnp.asarray(x)))
            assert wm.shape == (n, n) and np.all(np.tril(wm, k=-1) == 0.0) and np.all(wm[-1] == 0.0)
            ref = np.array([simpson(y[i:], x=x[i:]) for i in range(n - 1)] + [0.0])
            npt.assert_allclose(wm @ y, ref, rtol=1e-13, atol=1e-13, err_msg=f"n={n}, kind={kind}")
    c0, c1, c2, c3 = 1.3, -0.7, 0.45, -0.12
    xu = np.linspace(0.1, 3.1, 21)
    ycu, Fcu = c0 + c1 * xu + c2 * xu**2 + c3 * xu**3, c0 * xu + 0.5 * c1 * xu**2 + (c2 / 3.0) * xu**3 + 0.25 * c3 * xu**4
    odd = np.array([i for i in range(len(xu) - 2) if (len(xu) - i) % 2 == 1])
    npt.assert_allclose((np.asarray(_tail_jit(jnp.asarray(xu))) @ ycu)[odd], (Fcu[-1] - Fcu)[odd], rtol=1e-12, atol=1e-12)
    xn = _make_nonuniform_grid(21, seed=77)
    wn = np.asarray(_tail_jit(jnp.asarray(xn)))
    yq, Fq = c0 + c1 * xn + c2 * xn**2, c0 * xn + 0.5 * c1 * xn**2 + (c2 / 3.0) * xn**3
    npt.assert_allclose((wn @ yq)[:-2], (Fq[-1] - Fq)[:-2], rtol=1e-13, atol=1e-13)
    yc = yq + c3 * xn**3
    npt.assert_allclose(wn @ yc, np.array([simpson(yc[i:], x=xn[i:]) for i in range(len(xn) - 1)] + [0.0]), rtol=1e-13, atol=1e-13)
    assert np.isclose((wn @ (c0 + c1 * xn))[-2], (c0 * xn + 0.5 * c1 * xn**2)[-1] - (c0 * xn + 0.5 * c1 * xn**2)[-2], rtol=1e-14, atol=0.0)


# 2. Cartwright extreme aspect ratios, duplicate-node jacrev, scale invariance & grad
def test_tail_simpson_cartwright_extremes_scale_and_ad():
    """Extreme Cartwright ratios + AD, duplicate-node jacrev isolation, 1e+/-200 scaling & grad."""
    for tup in ((-2.0, -1.0, 0.0, 1e150), (-2e-100, -1e-100, 0.0, 1e100), (-2.0, -1.0, 0.0, 1e110)):
        x = jnp.array(tup, dtype=jnp.float64)
        ws, wt = np.asarray(_simp_jit(x)), np.asarray(_tail_jit(x))
        wref = np.array(_exact_simpson4_weights(tuple(Fraction(v) for v in tup)), dtype=np.float64)
        assert np.all(np.isfinite(ws)) and np.all(np.isfinite(wt))
        npt.assert_allclose(ws, wref, rtol=1e-13, atol=0.0)
        npt.assert_allclose(wt[0], wref, rtol=1e-13, atol=0.0)
    # x[-1]=1e155: exact beta ~ 1.67e309 > float64.max -> zero NaNs, finite edges, +/-inf middle
    x155 = jnp.array([-2.0, -1.0, 0.0, 1e155], dtype=jnp.float64)
    ws155, wt155 = np.asarray(_simp_jit(x155)), np.asarray(_tail_jit(x155))[0]
    assert not np.any(np.isnan(ws155)) and np.isfinite(ws155[0]) and np.isfinite(ws155[3]) and np.isinf(ws155[1]) and np.isinf(ws155[2])
    npt.assert_array_equal(ws155, wt155)
    for val in (1e110, 1e150):
        x = jnp.array([-2.0, -1.0, 0.0, val], dtype=jnp.float64)
        assert all(np.all(np.isfinite(np.asarray(fn(x)))) for fn in (_simp_jac, _simp_hess, _tail0_jac, _tail0_hess))
    r2_jac = np.asarray(_tail2_jac(jnp.array([0.5, 0.5, 1.0, 2.0], dtype=jnp.float64)))
    assert np.all(np.isfinite(r2_jac))
    npt.assert_array_equal(r2_jac[:, :2], 0.0)
    npt.assert_allclose(r2_jac[2:, 2:], [[-0.5, 0.5], [-0.5, 0.5]], rtol=1e-14, atol=0.0)
    xb = _make_nonuniform_grid(14, seed=42)
    yb, wb = np.sin(xb) + 1.5, np.asarray(_tail_jit(jnp.asarray(xb)))
    for s in (1e-200, 1e200):
        ws = np.asarray(_tail_jit(jnp.asarray(xb * s)))
        assert np.all(np.isfinite(ws))
        npt.assert_allclose(ws / s, wb, rtol=1e-13, atol=1e-13)
        npt.assert_allclose(ws @ (yb / s), wb @ yb, rtol=1e-13, atol=1e-13)
    xg = _make_nonuniform_grid(9, seed=314)
    yg, rw = jnp.asarray(np.exp(-0.4 * xg) * (1.0 + 0.5 * np.sin(2.0 * xg))), jnp.asarray(np.linspace(0.5, 1.8, xg.size))
    loss = lambda x: jnp.sum(rw * (tail_simpson_weights(x) @ yg))  # noqa: E731
    gad = np.asarray(jax.grad(loss)(jnp.asarray(xg)))
    assert np.all(np.isfinite(gad))
    npt.assert_allclose(gad, _central_fd(loss, xg, eps=1e-6), rtol=1e-7, atol=1e-9)


# 3. EdS analytic W_g/W_kappa & O(Nz^-4) W_mu convergence vs scipy.integrate.quad
def test_eds_analytic_wg_wkappa_and_wmu_convergence():
    """Exact closed-form EdS W_g/W_kappa (< 1e-13) and O(Nz^-4) W_mu convergence vs quad."""
    H0, zmin, zmax, ma = 70.0, 0.05, 5.0, 2.2
    cs = _eds_chi(1090.0, H0)
    znorm, _ = quad(_smail_unnorm, zmin, zmax, epsrel=1e-13, epsabs=0.0)
    g = _make_eds_grid(101, z_min=zmin, z_max=zmax, H0=H0, chi_star=cs)
    zn = np.asarray(g.z)
    pz, chi, dchi = _smail_unnorm(zn) / znorm, np.array([_eds_chi(float(z), H0) for z in zn]), np.array([_eds_dchi_dz(float(z), H0) for z in zn])
    npt.assert_allclose(np.asarray(_wg_jit(g, pz, normalize=False)), pz / dchi, rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(_wk_jit(g)), 1.5 * (H0 / _C_KM_S) ** 2 * (1.0 + zn) * chi * ((cs - chi) / cs), rtol=1e-13, atol=0.0)
    _quad_wmu = lambda zi: 3.0 * (H0 / _C_KM_S) ** 2 * (1.0 + zi) * quad(  # noqa: E731
        lambda zp: _eds_chi(zi, H0) * (_eds_chi(zp, H0) - _eds_chi(zi, H0)) / _eds_chi(zp, H0) * (ma - 1.0) * _smail_unnorm(zp) / znorm,
        zi, zmax, epsrel=1e-13, epsabs=0.0, limit=200,
    )[0]
    nz_list, errs = [25, 50, 100, 200], []
    for nz_i in nz_list:
        gn = _make_eds_grid(nz_i, z_min=zmin, z_max=zmax, H0=H0)
        zj = np.asarray(gn.z)
        wj = np.asarray(magnification_window(gn, _smail_unnorm(zj) / znorm, mag_alpha=ma, normalize=True))
        wr = np.array([_quad_wmu(float(z)) for z in zj])
        errs.append(float(np.max(np.abs(wj - wr)) / np.max(np.abs(wr))))
    slope = float(np.polyfit(np.log(nz_list), np.log(errs), deg=1)[0])
    assert errs[-1] < 1e-6 and slope <= -3.8, f"Expected O(Nz^-4), got slope={slope:.3f}, errs={errs}"


# 4. Invariants, symmetries, cutoff & thin-source-shell limit
def test_window_invariants_symmetries_and_thin_shell_limit():
    """W_g norm, alpha/s symmetries & equivalence, W_kappa cutoff & thin-shell limit."""
    g = _make_eds_grid(51, z_min=0.05, z_max=4.0)
    zn = np.asarray(g.z)
    nz = 17.3 * _smail_unnorm(zn)
    assert abs(float(simpson_integrate(g.dchi_dz * _wg_jit(g, nz, normalize=True), g.w_z, axis=0)) - 1.0) < 1e-14
    st = jnp.array([0.0, 0.2, 0.4, 0.89, 1.3], dtype=jnp.float64)
    at = mag_alpha_from_s(st)
    npt.assert_allclose(mag_s_from_alpha(at), st, rtol=1e-15, atol=0.0)
    npt.assert_allclose(2.0 * (at - 1.0), 5.0 * st - 2.0, rtol=1e-15, atol=1e-15)
    npt.assert_array_equal(np.asarray(magnification_window(g, nz, mag_alpha=1.0)), 0.0)
    npt.assert_array_equal(np.asarray(magnification_window(g, nz, mag_s=0.4)), 0.0)
    d, sf = 0.65, 3.25
    wp = np.asarray(magnification_window(g, nz, mag_alpha=1.0 + d))
    npt.assert_allclose(np.asarray(magnification_window(g, nz, mag_alpha=1.0 - d)), -wp, rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(magnification_window(g, nz, mag_alpha=1.0 + sf * d)), sf * wp, rtol=1e-13, atol=0.0)
    assert wp[-1] == 0.0
    sz = 0.4 + 0.5 * np.tanh(zn - 1.2) + 0.15 * np.sin(zn)
    npt.assert_allclose(np.asarray(magnification_window(g, nz, mag_s=sz)), np.asarray(magnification_window(g, nz, mag_alpha=2.5 * sz)), rtol=1e-14, atol=0.0)
    gb = _make_eds_grid(401, z_min=0.05, z_max=3.0)
    idx_s = int(np.argmin(np.abs(np.asarray(gb.z) - 2.0)))
    zs_v, cs_v = float(gb.z[idx_s]), float(gb.chi[idx_s])
    gs = gb.with_overrides(chi_star=cs_v)
    zs, chis, wk = np.asarray(gs.z), np.asarray(gs.chi), np.asarray(_wk_jit(gs))
    assert np.any(chis == cs_v) and np.any(chis > cs_v) and np.all(wk[chis < cs_v] > 0.0)
    npt.assert_array_equal(wk[chis >= cs_v], 0.0)
    inf_m, ma = zs <= 1.5, 2.3
    tgt = 2.0 * (ma - 1.0) * wk[inf_m]
    se = [float(np.max(np.abs(np.asarray(magnification_window(gs, np.exp(-0.5 * ((zs - zs_v) / sg) ** 2), mag_alpha=ma))[inf_m] - tgt)) / np.max(np.abs(tgt))) for sg in (0.08, 0.04, 0.02)]
    assert se[0] > se[1] > se[2] and se[-1] < 5e-3


# 5. normalize_pz extreme amplitude stability
def test_normalize_pz_extreme_amplitude_stability():
    """normalize_pz stays finite and integrates to 1.0 across 1e-305 .. 1e300."""
    g = _make_eds_grid(31, z_min=0.05, z_max=4.0)
    pzb = _smail_unnorm(np.asarray(g.z))
    pzr = np.asarray(_norm_pz_jit(g, pzb))
    for sc in (1e-305, 1e-300, 1e300):
        pe = np.asarray(_norm_pz_jit(g, jnp.asarray(pzb * sc, dtype=jnp.float64)))
        assert np.all(np.isfinite(pe)) and abs(float(simpson_integrate(jnp.asarray(pe), g.w_z, axis=0)) - 1.0) < 1e-14
        if sc == 1e-305:
            # Smail tail dips below float64 tiny (2.225e-308), flushed to 0 by XLA CPU; verify normal-range 1e-305 parity
            pn = 1.0 + pzb / np.max(pzb)
            npt.assert_allclose(np.asarray(_norm_pz_jit(g, pn * sc)), np.asarray(_norm_pz_jit(g, pn)), rtol=1e-14, atol=0.0)
        else:
            npt.assert_allclose(pe, pzr, rtol=1e-14, atol=0.0)


# 6. Planck18 CIB monopole, downsizing, external chi_star & ELG magnitudes
def test_planck18_cib_monopole_downsizing_and_sanity(camb_cosmo_mnu, camb_grid_mnu, planck_bandpasses_512):
    """CIB monopole identity, downsizing, Astropy chi_star oracle & DESI ELG magnitudes."""
    g, zn = camb_grid_mnu, np.asarray(camb_grid_mnu.z)
    em = combine_cib_emissivity(g, evaluate_sfr(g, model="M21"), sed_y23(g, planck_bandpasses_512), nu_eff_ghz=planck_bandpasses_512.nu_eff_ghz)
    jbar = mean_emissivity(g, em)
    wc, wg_c = np.asarray(_wcib_jit(g, jbar)), np.asarray(cib_geometric_window(g))
    npt.assert_allclose(wg_c, 1.0 / (1.0 + zn), rtol=1e-15, atol=0.0)
    npt.assert_allclose(wc, np.asarray(jbar) * wg_c[None, :], rtol=1e-15, atol=0.0)
    i_w = np.asarray(simpson_integrate(jnp.asarray(wc) * g.dchi_dz[None, :], g.w_z, axis=1))
    i_r = np.asarray(mean_cib_intensity(g, em, units="Jy/sr"))
    npt.assert_allclose(i_w, i_r, rtol=1e-13, atol=0.0)
    assert i_r[2] > i_r[1] > i_r[0] > 0.0
    dI = wc * np.asarray(g.dchi_dz)[None, :]
    zpw, zpi = [float(zn[int(np.argmax(wc[i]))]) for i in range(3)], [float(zn[int(np.argmax(dI[i]))]) for i in range(3)]
    assert zpw[2] < zpw[1] < zpw[0] and zpi[2] < zpi[1] < zpi[0]
    npt.assert_allclose(camb_cosmo_mnu.chi_star, float(Planck18.comoving_distance(camb_cosmo_mnu.z_star).value), rtol=1e-4, atol=0.0)
    zs_e, pz_e = _load_e2e_dndz()
    wins = galaxy_windows(g, GalaxySurvey.from_table(zs_e, pz_e, g, kind="pz", mag_alpha=2.225, name="ELG"))
    wge, wme, wke = np.asarray(wins.Wg), np.asarray(wins.Wmu), np.asarray(_wk_jit(g))
    assert np.all(wge >= 0.0) and 1e-4 < np.max(wge) < 5e-3 and 0.8 <= float(zn[int(np.argmax(wge))]) <= 1.5
    assert np.all(wme >= 0.0) and 1e-5 < np.max(wme) < 5e-4
    assert np.all(wke > 0.0) and 1e-4 < float(wke[int(np.argmin(np.abs(zn - 2.0)))]) < 5e-4 and np.max(wke) < 2e-3


# 7. Non-conflated total-matter Om0 vs Ocb0
def test_wmu_and_wkappa_non_conflated_om0_vs_ocb0(camb_grid_mnu):
    """W_mu and W_kappa depend strictly on total-matter Om0 and NOT on Ocb0."""
    g, om0, ocb0 = camb_grid_mnu, float(camb_grid_mnu.Om0), float(camb_grid_mnu.Ocb0)
    assert om0 > ocb0
    nz = _smail_unnorm(np.asarray(g.z))
    wm_t, wk_t = np.asarray(_wmu_jit(g, nz, mag_alpha=2.2, normalize=True)), np.asarray(_wk_jit(g))
    g_ocb = g.with_overrides(Ocb0=0.85 * ocb0, Onu0=om0 - 0.85 * ocb0, Ocb_z=0.85 * np.asarray(g.Ocb_z), Onu_z=np.asarray(g.Om_z) - 0.85 * np.asarray(g.Ocb_z))
    npt.assert_array_equal(np.asarray(_wmu_jit(g_ocb, nz, mag_alpha=2.2, normalize=True)), wm_t)
    npt.assert_array_equal(np.asarray(_wk_jit(g_ocb)), wk_t)
    om0_p = om0 + 0.05
    for g_cmp, rat in ((g.with_overrides(Om0=om0_p, Onu0=om0_p - ocb0), om0_p / om0), (g.with_overrides(Om0=ocb0, Ocb0=ocb0, Onu0=0.0), ocb0 / om0)):
        npt.assert_allclose(np.asarray(_wmu_jit(g_cmp, nz, mag_alpha=2.2, normalize=True))[:-1] / wm_t[:-1], rat, rtol=1e-14, atol=0.0)
        npt.assert_allclose(np.asarray(_wk_jit(g_cmp)) / wk_t, rat, rtol=1e-14, atol=0.0)


# 8. Strict little-h invariance, Limber integrals & legacy h^2 bias
def test_planck18_little_h_invariance_and_limber_integrals(camb_grid_mnu, camb_grid_mnu_h, planck_bandpasses_512):
    """Exact little-h scaling (h * W_h / W_p == 1), h-invariant Limber C_ell & legacy h^2 bias."""
    gp, gh = camb_grid_mnu, camb_grid_mnu_h
    h, zn = float(gp.h), np.asarray(gp.z)
    npt.assert_allclose(float(gh.chi_star_mpc), float(gp.chi_star_mpc), rtol=1e-13, atol=0.0)
    npt.assert_allclose(float(gh.chi_star), float(gp.chi_star) * h, rtol=1e-13, atol=0.0)
    nz, az = _smail_unnorm(zn, 0.65, 1.5), 2.1 + 0.3 * np.sin(zn)
    wgp, wgh = np.asarray(_wg_jit(gp, nz, normalize=True)), np.asarray(_wg_jit(gh, nz, normalize=True))
    wmp, wmh = np.asarray(_wmu_jit(gp, nz, mag_alpha=az, normalize=True)), np.asarray(_wmu_jit(gh, nz, mag_alpha=az, normalize=True))
    wkp, wkh = np.asarray(_wk_jit(gp)), np.asarray(_wk_jit(gh))
    sp = evaluate_sfr(gp, {"eta_max": 0.42, "log10Mpeak": 12.94, "sigmaM0": 1.75, "tau": 1.17, "zc": 1.5}, model="M21")
    sh = evaluate_sfr(gh, {"eta_max": 0.42, "log10Mpeak": 12.94 + np.log10(h), "sigmaM0": 1.75, "tau": 1.17, "zc": 1.5}, model="M21")
    emp = combine_cib_emissivity(gp, sp, sed_y23(gp, planck_bandpasses_512), nu_eff_ghz=planck_bandpasses_512.nu_eff_ghz)
    emh = combine_cib_emissivity(gh, sh, sed_y23(gh, planck_bandpasses_512), nu_eff_ghz=planck_bandpasses_512.nu_eff_ghz)
    wip, wih = np.asarray(_wcib_jit(gp, mean_emissivity(gp, emp))), np.asarray(_wcib_jit(gh, mean_emissivity(gh, emh)))
    for nm, wp, wh in (("Wg", wgp, wgh), ("Wmu", wmp[:-1], wmh[:-1]), ("Wk", wkp, wkh), ("Wcib", wip, wih)):
        npt.assert_allclose((h * wh) / wp, 1.0, rtol=1e-12, atol=0.0, err_msg=nm)
    _ipk = lambda g, pk: np.array([np.exp(np.interp(np.log(300.5 / float(g.chi[i])), np.log(np.asarray(g.k)), np.log(np.asarray(pk)[:, i]))) for i in range(g.Nz)])  # noqa: E731
    _cl = lambda g, wx, wy, p: float(simpson_integrate(g.geom_factor * jnp.asarray(wx) * jnp.asarray(wy) * jnp.asarray(p), g.w_z, axis=0))  # noqa: E731
    pmp, pmh, pcp, pch = _ipk(gp, gp.pk_grid), _ipk(gh, gh.pk_grid), _ipk(gp, gp.pk_cb_grid), _ipk(gh, gh.pk_cb_grid)
    for nm, vp, vh in (
        ("Cl_gg", _cl(gp, wgp, wgp, 2.1 * pcp), _cl(gh, wgh, wgh, 2.1 * pch)),
        ("Cl_gmu", _cl(gp, wgp, wmp, pmp), _cl(gh, wgh, wmh, pmh)),
        ("Cl_mumu", _cl(gp, wmp, wmp, pmp), _cl(gh, wmh, wmh, pmh)),
        ("Cl_kk", _cl(gp, wkp, wkp, pmp), _cl(gh, wkh, wkh, pmh)),
        ("Cl_kg", _cl(gp, wkp, wgp, pmp), _cl(gh, wkh, wgh, pmh)),
        ("Cl_II", _cl(gp, wip[1], wip[1], 3.4 * pcp), _cl(gh, wih[1], wih[1], 3.4 * pch)),
        ("Cl_gI", _cl(gp, wgp, wip[1], 1.7 * pcp), _cl(gh, wgh, wih[1], 1.7 * pch)),
    ):
        npt.assert_allclose(vh / vp, 1.0, rtol=1e-12, atol=0.0, err_msg=nm)
    leg_h = compute_Wmu(zn, np.asarray(_norm_pz_jit(gh, nz)), az, SimpleNamespace(chi=np.asarray(gh.chi), H0=float(gh.H0), c=float(gh.c_km_s), Om0=float(gh.Om0)))
    npt.assert_allclose(leg_h[:-1] / wmh[:-1], h * h, rtol=1e-12, atol=0.0)


# 9. Legacy parity, end2end .txt, GalaxySurvey.from_table & Mode-2 partial slice
def test_legacy_parity_and_survey_constructors():
    """Legacy compute_Wg/Wmu (<1e-14), end2end .txt (<1e-7), from_table & Mode-2 partial slice."""
    zs, pz = _load_e2e_dndz()
    cosmo = Cosmology(zs, np.logspace(-3, 1, 50), np.logspace(7, 15, 20), preset="planck18_massless", use_little_h=False, hmf_grid=np.ones((20, zs.size)))
    g, sv_l = cosmo.to_jax_grid(), Survey(z=zs, pz=pz, mag_alpha=2.225, name="e2e")
    sv_l.compute_windows(cosmo)
    wgj, wmj = np.asarray(_wg_jit(g, pz, normalize=False)), np.asarray(_wmu_jit(g, pz, mag_alpha=2.225, normalize=False))
    npt.assert_allclose(wgj, compute_Wg(pz, cosmo=cosmo), rtol=1e-14, atol=1e-14)
    npt.assert_allclose(wmj, compute_Wmu(zs, pz, sv_l.mag_alpha, cosmo), rtol=1e-14, atol=1e-14)
    npt.assert_allclose(np.asarray(cib_geometric_window(g)), compute_Wcib(zs), rtol=1e-15, atol=0.0)
    npt.assert_allclose(wgj, np.loadtxt(_E2E_DIR / "Wg.txt"), rtol=1e-7, atol=0.0)
    npt.assert_allclose(wmj, np.loadtxt(_E2E_DIR / "Wmu.txt"), rtol=1e-7, atol=0.0)
    gt = _make_eds_grid(41, z_min=float(zs[0]), z_max=float(zs[-1]))
    nz_in = (pz / simpson(pz, x=zs)) * 1200.0
    svt = GalaxySurvey.from_table(zs, nz_in, gt, kind="dndz_per_deg2", mag_s=0.89, name="ELG")
    nz_ref = float(simpson(np.interp(np.asarray(gt.z), zs, nz_in, left=0.0, right=0.0), x=np.asarray(gt.z)))
    assert abs(float(simpson_integrate(svt.pz, gt.w_z, axis=0)) - 1.0) < 1e-14
    npt.assert_allclose(float(svt.Ntot_deg2), nz_ref, rtol=1e-14, atol=0.0)
    npt.assert_allclose(float(svt.Ntot_deg2), 1200.0, rtol=1e-2, atol=0.0)
    npt.assert_allclose(np.asarray(svt.dndz_per_deg2), np.asarray(svt.pz) * float(svt.Ntot_deg2), rtol=1e-14, atol=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        svm = GalaxySurvey.from_grid(gt, dndz_per_deg2_normed=0.40 * np.asarray(_norm_pz_jit(gt, _smail_unnorm(np.asarray(gt.z)))), Ntot_deg2=1000.0, normalize=True)
    assert any("Are you sure" in str(w.message) and "1%" in str(w.message) for w in caught if issubclass(w.category, UserWarning))
    npt.assert_allclose(float(simpson_integrate(svm.dndz_per_deg2, gt.w_z, axis=0)), 400.0, rtol=1e-13, atol=0.0)
    npt.assert_allclose(float(svm.Ntot_deg2), 400.0, rtol=1e-13, atol=0.0)
    assert abs(float(simpson_integrate(gt.dchi_dz * _wg_jit(gt, svm.pz, normalize=False), gt.w_z, axis=0)) - 1.0) < 1e-14


# 10. Extreme chi scale (1e-200, 1e+200) VJP finiteness guard (JAX 0.6.2 div VJP)
def test_magnification_extreme_chi_scale_and_vjp():
    """W_mu and VJPs (chi, mag_alpha, nz) remain finite and accurate for chi * 1e+/-200."""
    gb = _make_eds_grid(21, z_min=0.1, z_max=3.5)
    nz, rw = jnp.asarray(_smail_unnorm(np.asarray(gb.z))), jnp.asarray(np.linspace(0.7, 1.3, gb.Nz))
    wb = np.asarray(_wmu_jit(gb, nz, mag_alpha=2.2, normalize=True))
    gcb, gab, gnb = [np.asarray(a) for a in _wmu_vjp(gb, gb.chi, jnp.array(2.2), nz, rw)]
    for sc in (1e-200, 1e200):
        ge = gb.with_overrides(chi=gb.chi * sc, c_km_s=float(gb.c_km_s) * float(np.sqrt(sc)))
        we = np.asarray(_wmu_jit(ge, nz, mag_alpha=2.2, normalize=True))
        gce, gae, gne = [np.asarray(a) for a in _wmu_vjp(ge, ge.chi, jnp.array(2.2), nz, rw)]
        assert all(np.all(np.isfinite(a)) for a in (we, gce, gae, gne))
        npt.assert_allclose(we[:-1], wb[:-1], rtol=1e-12, atol=0.0)
        npt.assert_allclose(gce * sc, gcb, rtol=1e-12, atol=0.0)
        npt.assert_allclose(gae, gab, rtol=1e-12, atol=0.0)
        npt.assert_allclose(gne, gnb, rtol=1e-12, atol=0.0)


# 11. First-order jax.grad vs central FD & Hessian finiteness at boundaries
def test_first_order_grad_vs_central_fd_and_hessian():
    """jax.grad matches central FD for all inputs/grid leaves + Hessian finiteness & symmetry."""
    cs = _eds_chi(100.0)
    g = _make_eds_grid(13, z_min=0.1, z_max=3.5, chi_star=cs)
    zn = np.asarray(g.z)
    nz, az, jb = _smail_unnorm(zn), 1.8 + 0.25 * np.cos(zn), np.vstack([1.2e3 * np.exp(-0.5 * ((zn - 1.5) / 0.8) ** 2), 2.5e3 * np.exp(-0.5 * ((zn - 1.1) / 0.7) ** 2)])
    rw, bw = jnp.asarray(np.linspace(0.6, 1.4, g.Nz)), jnp.asarray([0.7, 1.3])
    gn = g.with_overrides(Ocb0=0.95, Onu0=0.05, Ocb_z=np.full(g.Nz, 0.95), Onu_z=np.full(g.Nz, 0.05))
    def _chk(fn, x0, rtol=1e-6):
        gad = np.asarray(jax.grad(fn)(jnp.asarray(x0)))
        assert np.all(np.isfinite(gad))
        npt.assert_allclose(gad, _central_fd(fn, x0, eps=1e-6), rtol=rtol, atol=1e-12)
    _chk(lambda n: jnp.sum(rw * galaxy_window(g, n, normalize=True)) * 1e4, nz)
    _chk(lambda n: jnp.sum(rw * magnification_window(g, n, mag_alpha=az)) * 1e6, nz)
    _chk(lambda a: jnp.sum(rw * magnification_window(g, nz, mag_alpha=a)) * 1e6, az)
    _chk(lambda s: jnp.sum(rw * magnification_window(g, nz, mag_s=s)) * 1e6, 0.4 * az)
    _chk(lambda a: jnp.sum(rw * magnification_window(g, nz, mag_alpha=a)) * 1e6, np.array(2.2))
    _chk(lambda s: jnp.sum(rw * magnification_window(g, nz, mag_s=s)) * 1e6, np.array(0.88))
    _chk(lambda j: jnp.sum(bw[:, None] * rw[None, :] * cib_window(g, j)) * 1e-3, jb)
    _chk(lambda c: jnp.sum(rw * cmb_lensing_window(g, chi_star=c)) * 1e6, np.array(cs))
    _chk(lambda c: (jnp.sum(rw * magnification_window(g.with_overrides(chi=c), nz, mag_alpha=az)) + jnp.sum(rw * cmb_lensing_window(g.with_overrides(chi=c)))) * 1e6, np.asarray(g.chi))
    _chk(lambda d: jnp.sum(rw * galaxy_window(g.with_overrides(dchi_dz=d), nz, normalize=True)) * 1e4, np.asarray(g.dchi_dz))
    _chk(lambda o: (jnp.sum(rw * magnification_window(gn.with_overrides(Om0=o), nz, mag_alpha=az)) + jnp.sum(rw * cmb_lensing_window(gn.with_overrides(Om0=o)))) * 1e6, np.array(float(gn.Om0)))
    _chk(lambda h0: (jnp.sum(rw * magnification_window(g.with_overrides(H0=h0), nz, mag_alpha=az)) + jnp.sum(rw * cmb_lensing_window(g.with_overrides(H0=h0)))) * 1e6, np.array(float(g.H0)))
    _chk(lambda zv: (jnp.sum(rw * galaxy_window(g.with_overrides(z=zv), nz, normalize=True)) * 1e4 + jnp.sum(rw * magnification_window(g.with_overrides(z=zv), nz, mag_alpha=az)) * 1e6 + jnp.sum(rw * cmb_lensing_window(g.with_overrides(z=zv))) * 1e6 + jnp.sum(bw[:, None] * rw[None, :] * cib_window(g.with_overrides(z=zv), jb)) * 1e-3), zn, rtol=1e-5)
    cc = _eds_chi(1.8, H0=70.0)
    gh = _make_eds_grid(11, z_min=0.1, z_max=3.0, H0=70.0, chi_star=cc)
    pzp, rwh = np.where(np.asarray(gh.z) <= 2.1, _smail_unnorm(np.asarray(gh.z)), 0.0), jnp.asarray(np.linspace(0.7, 1.3, gh.Nz))
    assert float(jax.hessian(lambda s: jnp.sum(rwh * magnification_window(gh, pzp, mag_s=s)) * 1e6)(jnp.array(0.4))) == 0.0
    assert np.all(np.isfinite(np.asarray(jax.hessian(lambda n: jnp.sum(rwh * magnification_window(gh, n, mag_s=0.4)) * 1e6)(jnp.asarray(pzp)))))
    hwk = np.asarray(jax.hessian(lambda p: jnp.sum(rwh * cmb_lensing_window(gh.with_overrides(Om0=p[1]), chi_star=p[0])) * 1e6)(jnp.array([cc, 1.0])))
    assert np.all(np.isfinite(hwk))
    npt.assert_allclose(hwk, hwk.T, rtol=1e-13, atol=1e-15)


# 12. Reverse-mode VJP sibling isolation under traced bad entries
def test_reverse_mode_vjp_sibling_isolation():
    """Traced NaN/negative/inf entries confine NaNs and never leak cotangents to valid siblings."""
    g = _make_eds_grid(9, z_min=0.1, z_max=2.5)
    zn = np.asarray(g.z)
    nzc, ac, jbc, bi = _smail_unnorm(zn), np.full_like(zn, 2.2), np.linspace(1.0, 2.0, zn.size), 4
    vm = np.arange(zn.size) != bi
    for val, grad_fn, bad_a in (
        (_wcib_jit(g, jnp.asarray(jbc).at[bi].set(jnp.nan)), _vjp_jb(jnp.asarray(jbc).at[bi].set(jnp.nan), g, bi), "j"),
        (_wg_jit(g, jnp.asarray(nzc).at[bi].set(-1.0), normalize=False), _vjp_wg(jnp.asarray(nzc).at[bi].set(-1.0), g, bi), "n"),
    ):
        va, ga = np.asarray(val), np.asarray(grad_fn)
        assert np.isnan(va[bi]) and np.all(np.isfinite(va[vm])) and np.all(np.isfinite(ga)) and ga[bi] == 0.0 and np.all(ga[vm] > 0.0), bad_a
    ab, nb = jnp.asarray(ac).at[bi].set(jnp.nan), jnp.asarray(nzc).at[bi].set(-1.0)
    for va, ga in ((np.asarray(_wmu_jit(g, nzc, mag_alpha=ab, normalize=False)), np.asarray(_vjp_wa(ab, g, nzc, bi))), (np.asarray(_wmu_jit(g, nb, mag_alpha=ac, normalize=False)), np.asarray(_vjp_wn(nb, g, ac, bi)))):
        assert np.all(np.isnan(va[: bi + 1])) and np.all(np.isfinite(va[bi + 1 :])) and np.all(np.isfinite(ga)) and np.all(ga[: bi + 1] == 0.0) and np.any(ga[bi + 1 :] > 0.0)
    gk, zb = g.with_overrides(chi_star=_eds_chi(100.0)), jnp.asarray(zn).at[bi].set(-2.0)
    wkb, gzk = np.asarray(_wk_z_jit(zb, gk)), np.asarray(_vjp_kz(zb, gk, bi))
    assert np.isnan(wkb[bi]) and np.all(np.isfinite(wkb[vm])) and np.all(np.isfinite(gzk)) and gzk[bi] == 0.0 and np.all(gzk[vm] > 0.0)
    for bcs in (-10.0, np.nan):
        gcs, gz, gc = _vjp_kcs(jnp.array(bcs), gk.z, gk.chi, gk)
        assert float(gcs) == 0.0 and np.all(np.asarray(gz) == 0.0) and np.all(np.asarray(gc) == 0.0)
    pn = _norm_pz_jit(g, nzc)
    for bnt in (-10.0, np.inf):
        svb = _m2_jit(pn, jnp.array(bnt), g)
        assert np.all(np.isnan(np.asarray(svb.pz))) and np.all(np.isnan(np.asarray(svb.dndz_per_deg2))) and np.isnan(float(svb.Ntot_deg2))
        gpb, gnb = _vjp_m2(pn, jnp.array(bnt), g)
        assert np.all(np.asarray(gpb) == 0.0) and float(gnb) == 0.0
