"""Physics, parity, and AD verification tests for Milestone 2b (``galCIB.physics.galaxy``).

Oracles: (1) mHMQ/GHOD ``quad`` integrals, skew symmetries & Zheng05 ``erfc`` tail; (2) ``nsat``
cutoff, power law, ``M1'`` degeneracy, domain guards & ``As=0``; (3) ``Ac``/``dndz`` rescaling,
integral identity, 1h pair scaling & ``rescale_hod_to_dndz`` AD; (4) MC pair moments & zero-``ncen``;
(5) legacy NumPy/``HODModel`` parity, ``Nsat_Z05`` bugs & P3 ``allow_negative_alpha``; (6) Planck18
Rocher+2023 benchmarks, bounds & ``k->0``; (7) ``dndz_extended.p`` joint grid to ``z=6`` + AD;
(8) direct ``quad`` observables & Leibniz ``df_sat/dlm0``; (9) exact ``h``-invariance & S2;
(10) ``galaxy_summary``/``dndz`` AD vs FD; (11) B1 zero-slice VJP & T1 continuum oracle; (12) cutoff
1st-3rd AD & exact derivative oracles; (13) extreme tails, ``|u|=1e100`` & Findings 2-3; (14) NaN.
"""

import contextlib, functools, math, pickle, warnings  # noqa: E401
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, numpy.testing as npt, pytest  # noqa: E401
from scipy.integrate import quad as _squad
from scipy.special import erfc as _erfc

from galCIB.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.galaxy import get_hod_model
from galCIB.galaxy.default_models import Ncen_GHOD as _lgh, Ncen_mHMQ as _lmh, Ncen_Z05 as _lzc, Nsat_ELG as _lse, Nsat_Z05 as _lsz
from galCIB.halo import HaloStructure, compute_halo_structure, nfw_profile
from galCIB.numerics import enable_x64, simpson_integrate, simpson_weights
from galCIB.physics.galaxy import (
    DESI_ELG_HOD, DESI_ELG_HOD_SPEC, GHOD_HOD, GHOD_HOD_SPEC, SR_PER_DEG2, ZHENG05_HOD_SPEC,
    HODOccupation, comoving_volume_per_z_deg2, dndz_per_deg2_from_nbar, effective_galaxy_bias,
    evaluate_hod, evolving_log_mass_jax, galaxy_dndz_per_deg2, galaxy_number_density,
    galaxy_summary, mean_halo_mass, nbar_from_dndz_per_deg2, ncen_ghod, ncen_mhmq, ncen_zheng05,
    normalize_occupation_to_dndz, nsat_elg, nsat_zheng05, rescale_hod_to_dndz,
    resolve_dndz_per_deg2, satellite_fraction,
)

enable_x64()
_LN10, _F, _AC, _AE = math.log(10.0), jnp.float64, npt.assert_allclose, npt.assert_array_equal
_SPECS = {"DESI-ELG": DESI_ELG_HOD_SPEC, "GHOD": GHOD_HOD_SPEC, "Zheng05": ZHENG05_HOD_SPEC}
_DNDZ_PATH = Path(__file__).resolve().parents[2] / "data" / "minimal" / "gal" / "dndz_extended.p"
_quad = lambda fn, a, b, **kw: _squad(fn, a, b, epsabs=kw.pop("epsabs", 1e-14), epsrel=kw.pop("epsrel", 1e-12), limit=200, **kw)  # noqa: E731
_arr, _jarr, _ps = (lambda x: np.asarray(x, np.float64)), (lambda x: jnp.asarray(x, _F)), (lambda th: np.where(np.abs(th) > 1e-12, np.abs(th), 1.0))  # noqa: E731
@contextlib.contextmanager
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield
def _fd(fn, v: np.ndarray, eps: float = 1e-6, *, jac: bool = False) -> np.ndarray:
    out = np.zeros((_arr(fn(v)).size, v.size) if jac else v.shape, np.float64)
    for i in range(v.size):
        s, vp, vm = eps * (abs(float(v[i])) if abs(float(v[i])) > 1e-12 else 1.0), v.copy(), v.copy()
        vp[i], vm[i] = vp[i] + s, vm[i] - s
        if jac:
            out[:, i] = (_arr(fn(vp)) - _arr(fn(vm))) / (2.0 * s)
        else:
            out[i] = (float(fn(vp)) - float(fn(vm))) / (2.0 * s)
    return out
def _vgh(fn):
    vg = jax.value_and_grad(fn)
    jf = jax.jacfwd(lambda t: (lambda v, g: (g, (v, g)))(*vg(t)), has_aux=True)
    return jax.jit(lambda t: (lambda h, o: (o[0], o[1], h))(*jf(t)))
def _jet3(fn):
    d1 = lambda t, v: jax.jvp(fn, (t,), (v,))  # noqa: E731
    d2 = lambda t, v: (lambda a, b: (a[0], a[1], b[1]))(*jax.jvp(lambda x: d1(x, v), (t,), (v,)))  # noqa: E731
    return jax.jit(lambda t, v: (lambda a, b: (a[0], a[1], a[2], b[2]))(*jax.jvp(lambda x: d2(x, v), (t,), (v,))))

_evo_j, _ng_j, _nm_j, _nse_j = map(jax.jit, (evolving_log_mass_jax, ncen_ghod, ncen_mhmq, nsat_elg))
_nz_s_j, _nz_j = jax.jit(lambda lm, lmm, s: ncen_zheng05(lm, lmm, s)), jax.jit(lambda lm, lmm, s, z, m: ncen_zheng05(lm, lmm, s, z=z, mup_Mmin=m))
_nsz_b_j, _nsz_j = jax.jit(lambda lm, l0, l1, a: nsat_zheng05(lm, l0, l1, a, ncen=None)), jax.jit(lambda lm, l0, l1, a, nc, z, m: nsat_zheng05(lm, l0, l1, a, ncen=nc, z=z, mup_M1=m))
_eval_j = functools.partial(jax.jit, static_argnames=("name", "strict_conformity", "allow_negative_alpha"))(evaluate_hod)
_norm_j, _summ_j, _nse_neg_j = jax.jit(normalize_occupation_to_dndz), jax.jit(galaxy_summary), functools.partial(jax.jit, static_argnames=("allow_negative_alpha",))(nsat_elg)
_gh_v, _mh_v, _el_v = (lambda t: ncen_ghod(*t)), (lambda t: ncen_mhmq(*t)), (lambda t: nsat_elg(*t))
_zc_v, _zs_v = (lambda t: ncen_zheng05(t[0], t[1], t[2], z=t[3], mup_Mmin=t[4])), (lambda t: nsat_zheng05(t[0], t[1], t[2], t[3], ncen=t[4], z=t[5], mup_M1=t[6]))
_gh_vgh, _mh_vgh, _el_vgh, _zc_vgh, _zs_vgh = map(_vgh, (_gh_v, _mh_v, _el_v, _zc_v, _zs_v))
_gh_j3, _mh_j3, _el_j3, _zc_j3, _zs_j3 = map(_jet3, (_gh_v, _mh_v, _el_v, _zc_v, _zs_v))
_EL_DIRS, _ZS_DIRS = _jarr(np.vstack([np.eye(5), np.ones((1, 5)) / math.sqrt(5.0)])), _jarr(np.vstack([np.eye(7), np.ones((1, 7)) / math.sqrt(7.0)]))
_el_all_j, _zs_all_j = jax.jit(lambda t: (*_el_vgh(t), jax.vmap(lambda d: _el_j3(t, d))(_EL_DIRS))), jax.jit(lambda t: (*_zs_vgh(t), jax.vmap(lambda d: _zs_j3(t, d))(_ZS_DIRS)))
_el_jvp_vg_j, _zc3_vg_j, _el_uAs_vg_j = jax.jit(lambda t, dn: (*jax.jvp(_el_v, (t,), (dn,)), *jax.value_and_grad(_el_v)(t))), jax.jit(jax.value_and_grad(lambda t: ncen_zheng05(*t))), jax.jit(jax.value_and_grad(lambda t: nsat_elg(t[0], 1.0, t[2], t[3], t[4])))
_an_hmf = lambda lm, z: 1.2e-2 * (10.0 ** (lm - (13.2 - 0.35 * z))) ** (-0.85) * np.exp(-(10.0 ** (lm - (13.2 - 0.35 * z)))) * (1.0 + 0.15 * z)  # noqa: E731
_an_bias = lambda lm, z: 0.75 + 0.45 * (1.0 + z) * (10.0 ** (lm - 12.5)) ** 0.35  # noqa: E731
def _make_analytic(lmin=9.5, lmax=15.5, nmh=121, z_arr=None):
    za, lms, k = (np.array([0.4, 0.8, 1.1, 1.4]) if z_arr is None else z_arr), np.linspace(lmin, lmax, nmh), np.geomspace(1e-3, 10.0, 9)
    h, om0, ode0 = 0.6736, 0.30966, 0.69034
    h0, hz, chi = 100.0 * h, 100.0 * h * np.sqrt(om0 * (1 + za) ** 3 + ode0), (299792.458 / (100.0 * h)) * za / np.sqrt(om0 * (1 + 0.5 * za) ** 3 + ode0)
    g = CosmologyGrid.from_arrays(z=za, k=k, Mh=10.0**lms, chi=chi, Hz=hz, H0=h0, Om0=om0, Ode0=ode0, Ob_z=np.full(len(za), 0.049), Om_z=om0 * (1 + za) ** 3 / (om0 * (1 + za) ** 3 + ode0), rho_crit=2.77536627e11 * (hz / 100.0) ** 2, mean_density0=om0 * 2.77536627e11 * h * h, pk_grid=np.ones((9, len(za))), dlnpk_dlnk=np.zeros(9), hmf_grid=_an_hmf(lms[:, None], za[None]), w_log10Mh=simpson_weights(lms), w_z=simpson_weights(za), w_lnk=simpson_weights(np.log(k)), use_little_h=False)
    o = jnp.ones((nmh, len(za)), _F)
    return g, HaloStructure(o, o, 5.0 * o, 0.2 * o, _jarr(_an_bias(lms[:, None], za[None])), 200.0, "mean", "canonical")
def _chk_vgh_j3(vgh, j3, t, exact_zero=False, exp_val=None):
    (v, g, h), jet = vgh(t), j3(t, jnp.ones(t.size, _F))
    assert np.isfinite(float(v)) and np.all(np.isfinite(_arr(g))) and np.all(np.isfinite(_arr(h))) and all(np.isfinite(float(x)) for x in jet)
    if exact_zero or exp_val is not None:
        ev = 0.0 if exact_zero else exp_val
        assert float(v) == ev and np.all(_arr(g) == 0.0) and np.all(_arr(h) == 0.0) and float(jet[0]) == ev and all(float(x) == 0.0 for x in jet[1:])

@pytest.fixture(scope="module")
def analytic_gs(): return _make_analytic()
@pytest.fixture(scope="module")
def camb_struct_pair(camb_grid_mnu, camb_grid_mnu_h): return (camb_grid_mnu, compute_halo_structure(camb_grid_mnu)), (camb_grid_mnu_h, compute_halo_structure(camb_grid_mnu_h))
@pytest.fixture(scope="module")
def joint_gs_z6():
    with _quiet():
        gj = Cosmology(np.array([0.5, 0.85, 0.95, 1.1, 1.4, 2.0, 2.95, 3.5, 4.5, 6.0]), np.geomspace(1e-4, 25.0, 15), np.geomspace(1e10, 10.0**15.5, 111), use_little_h=False).to_jax_grid()
    return gj, compute_halo_structure(gj)

def test_central_hod_analytic_identities_and_deep_tail():  # 1. Central HOD identities & deep tail
    """mHMQ/GHOD quad normalization == Ac, gamma=0 reduction, skew reflection & Zheng05 erfc tail."""
    lmc, ac, sig_g, lmc_g, lmm, sln, mup = 11.8116, 0.051, 0.30, 12.0616, 11.47, 0.40, 0.42
    for gam in (-5.0, 0.0, 5.47, 15.0):
        for sig in (0.11, 0.30, 0.75):
            (vl, el), (vr, er) = _quad(lambda lm, g=gam, s=sig: float(_nm_j(lm, g, lmc, s, ac)), -np.inf, lmc), _quad(lambda lm, g=gam, s=sig: float(_nm_j(lm, g, lmc, s, ac)), lmc, np.inf)
            assert el + er < 1e-11
            _AC(vl + vr, ac, rtol=1e-11, atol=1e-14, err_msg=f"mHMQ g={gam},s={sig}")
    for sig, a in ((0.11, 0.08), (0.30, 0.051), (0.65, 0.9)):
        (vl, el), (vr, er) = _quad(lambda lm, s=sig, aa=a: float(_ng_j(lm, lmc_g, s, aa)), -np.inf, lmc_g), _quad(lambda lm, s=sig, aa=a: float(_ng_j(lm, lmc_g, s, aa)), lmc_g, np.inf)
        assert el + er < 1e-11
        _AC([vl + vr, float(_ng_j(lmc_g, lmc_g, sig, a))], [a, a / (math.sqrt(2.0 * math.pi) * sig)], rtol=1e-12, atol=1e-14)
        _AC(float(_ng_j(lmc_g, lmc_g, sig, a)), a / (math.sqrt(2.0 * math.pi) * sig), rtol=1e-15)
    lm_w, d = jnp.linspace(8.0, 16.0, 201, dtype=_F), jnp.array([0.0, 1e-4, 0.05, 0.25, 0.7, 1.5, 3.0], _F)
    m0, g_d = _arr(_nm_j(lm_w, 0.0, lmc, sig_g, ac)), _arr(_ng_j(lmc + d, lmc, sig_g, ac))
    assert np.all(m0 >= 0.0) and np.allclose(m0, _arr(_ng_j(lm_w, lmc, sig_g, ac)), rtol=1e-15, atol=1e-16)
    for gam in (-12.0, -5.47, -0.5, 0.0, 0.5, 5.47, 15.0):
        pl, mn = _arr(_nm_j(lmc + d, gam, lmc, sig_g, ac)), _arr(_nm_j(lmc - d, gam, lmc, sig_g, ac))
        _AC(pl + mn, 2.0 * g_d, rtol=1e-14, atol=1e-16), _AC(pl[0], g_d[0], rtol=1e-15), _AC(_arr(_nm_j(lmc + d, -gam, lmc, sig_g, ac)), mn, rtol=1e-15, atol=1e-16)
    za, lmg = jnp.array([0.0, 0.5, 1.0, 2.5], _F), jnp.linspace(10.0, 14.0, 41, dtype=_F)
    lmm_z = _evo_j(lmm, mup, za)
    _AC(float(_nz_s_j(lmm, lmm, sln)), 0.5, rtol=1e-15, atol=1e-15), _AC(_arr(lmm_z), lmm + (_arr(za) / (1.0 + _arr(za))) * mup, rtol=1e-15), _AC(_arr(_nz_j(lmm_z, lmm, sln, za, mup)), 0.5, rtol=1e-15, atol=1e-15), _AC(_arr(_nz_j(lmg, lmm, sln, 1.25, mup)), _arr(_nz_s_j(lmg - (1.25 / 2.25) * mup, lmm, sln)), rtol=1e-15, atol=1e-16)
    nw = _arr(_nz_s_j(jnp.linspace(6.0, 18.0, 241, dtype=_F), lmm, sln))
    assert np.all((nw >= 0.0) & (nw <= 1.0)) and np.all(np.diff(nw) >= 0.0) and np.all(np.diff(_arr(_nz_s_j(jnp.linspace(lmm - 1.0, lmm + 1.0, 41, dtype=_F), lmm, sln))) > 0.0)
    xt = np.array([-22.0, -15.0, -10.0, -7.0, -3.0, 0.0, 3.0, 10.0])
    lmt, jxt = lmm + xt * sln / _LN10, _arr(_nz_s_j(lmm + xt * sln / _LN10, lmm, sln))
    _AC(jxt, 0.5 * _erfc(-_LN10 * (lmt - lmm) / sln), rtol=5e-13), _AC(jxt, 0.5 * _erfc(-xt), rtol=1e-12)
    assert float(_nz_s_j(-50.0, lmm, sln)) == 0.0 and float(_nz_s_j(50.0, lmm, sln)) == 1.0 and np.all(_lzc(10.0**lmt, (lmm, sln))[xt <= -7.0, 0] == 0.0) and np.all(jxt[xt <= -7.0] > 0.0)
def test_nsat_cutoff_power_law_degeneracy_and_domain_guards(analytic_gs):  # 2. nsat cutoff & guards
    """Exact cutoff M<=M0==0, power law, M1' degeneracy, domain ValueErrors & As=0 zero-sat limit."""
    (g, st), lm0, lm1, As = analytic_gs, 11.3716, 13.1716, 0.41
    lmb, lam = jnp.array([lm0 - 3.0, lm0 - 1e-6, lm0 - 1e-12, lm0], _F), np.array([1e-6, 1e-3, 1e-1, 1.0, 10.0, 1e3])
    lms, lmt = lm0 + np.log1p(lam * 10.0 ** (lm1 - lm0)) / _LN10, jnp.linspace(lm0 + 0.05, 15.5, 40, dtype=_F)
    for a in (0.0, 0.59, 0.81, 1.0, 1.5):
        _AE(_arr(_nse_j(lmb, As, lm0, lm1, a)), 0.0), _AE(_arr(_nsz_b_j(lmb, lm0, lm1, a)), 0.0)
        ev, zv = _arr(_nse_j(lms, As, lm0, lm1, a)), _arr(_nsz_b_j(lms, lm0, lm1, a))
        _AC(ev, As * lam**a, rtol=1e-10), _AC(zv, lam**a, rtol=1e-10), _AC(ev[1:], As * lam[1:] ** a, rtol=1e-12), _AC(zv[1:], lam[1:] ** a, rtol=1e-12)
        if a != 0.0:
            bs = _arr(_nse_j(lmt, As, lm0, lm1, a))
            assert all(np.allclose(_arr(_nse_j(lmt, c * As, lm0, lm1 + math.log10(c) / a, a)), bs, rtol=1e-13, atol=0.0) for c in (0.15, 0.5, 2.7, 10.0))
    assert all(sp.param_map["alpha_sat"].bounds == (0.0, 3.0) for sp in _SPECS.values()) and not hasattr(DESI_ELG_HOD, "normalize_to_dndz") and not hasattr(GHOD_HOD, "normalize_to_dndz")
    dn_r = dndz_per_deg2_from_nbar(g, 3.0564e-4)
    for pat, fn in (("alpha_sat", lambda: nsat_elg(12.5, As, 11.37, 13.17, -0.198)), ("alpha_sat", lambda: nsat_elg(10.0, As, 11.37, 13.17, -1e-6)), ("alpha_sat", lambda: nsat_zheng05(12.5, 11.5, 12.8, -0.31, ncen=0.8)), ("sigmaM", lambda: ncen_ghod(12.0, 11.8, 0.0, 0.1)), ("Ac", lambda: ncen_mhmq(12.0, 5.47, 11.8, 0.3, -0.1)), ("As", lambda: nsat_elg(12.5, -0.1, 11.4, 13.2, 0.81)), ("sigma_lnM", lambda: ncen_zheng05(12.0, 11.5, -0.4)), *(("alpha_sat", lambda n=nm, s=sp: evaluate_hod(n, g, {**s.defaults(), "alpha_sat": -0.05})) for nm, sp in _SPECS.items())):
        with pytest.raises(ValueError, match=pat):
            fn()
    with pytest.raises(TypeError):
        evaluate_hod("DESI-ELG", g, dndz_per_deg2=dn_r)
    oe = _eval_j("DESI-ELG", g)
    for pat, kw in (("Provide either 'dndz_per_deg2'", {}), ("non-negative", {"dndz_per_deg2": -10.0}), ("Cannot specify 'dndz_per_deg2' together", {"dndz_per_deg2": dn_r, "dndz_per_deg2_normed": jnp.ones(g.Nz), "Ntot_deg2": 2400.0}), ("Ntot_deg2", {"dndz_per_deg2_normed": jnp.ones(g.Nz)}), ("Ntot_deg2", {"dndz_per_deg2_normed": jnp.ones(g.Nz), "Ntot_deg2": 0.0}), ("non-negative", {"dndz_per_deg2_normed": jnp.array([1.0, -0.1, 1.0, 1.0]), "Ntot_deg2": 2400.0})):
        with pytest.raises(ValueError, match=pat):
            normalize_occupation_to_dndz(g, oe, **kw)
    for nm, cf in (("DESI-ELG", True), ("DESI-ELG", False), ("GHOD", False)):
        oraw = _eval_j(nm, g, {**_SPECS[nm].defaults(), "As": 0.0}, strict_conformity=cf)
        onrm = _norm_j(g, oraw, dndz_per_deg2=dn_r)
        assert all(np.all(_arr(x) == 0.0) for o in (oraw, onrm) for x in (o.nsat, o.nsat_cond, o.cen_sat_pairs, o.sat_sat_pairs, _summ_j(g, st, o).f_sat))
        sn = _summ_j(g, st, onrm)
        _AC(_arr(sn.dndz_per_deg2), _arr(dn_r), rtol=1e-14), _AC(_arr(sn.nbar_g), 3.0564e-4, rtol=1e-13)
def test_rescaling_integral_identities_and_rescale_hod_grad(analytic_gs):  # 3. Rescaling & AD
    """Ac/(Ac,As) invariance, angular integral identity, 1h pair scaling & rescale_hod_to_dndz AD."""
    (g, st), sc, sr_e = analytic_gs, 3.7, (math.pi / 180.0) ** 2
    dv, _p1h = comoving_volume_per_z_deg2(g), (lambda o, nb: _arr(simpson_integrate(g.hmf_grid * (2.0 * o.cen_sat_pairs + o.sat_sat_pairs), g.w_log10Mh, axis=0) / (nb * nb)))
    nbv, pz, nt = jnp.array([2.0e-4, 3.5e-4, 5.0e-4, 1.8e-4], _F), jnp.array([0.45, 0.95, 1.10, 0.55], _F), _F(2400.0)
    dn_v, dn_d, dn_b = dndz_per_deg2_from_nbar(g, nbv), pz * nt, dndz_per_deg2_from_nbar(g, 3.0564e-4)
    _AC(SR_PER_DEG2, sr_e, rtol=1e-15), _AC(_arr(dv), sr_e * _arr(g.chi) ** 2 * _arr(g.dchi_dz), rtol=1e-14)
    _AC(_arr(nbar_from_dndz_per_deg2(g, dndz_per_deg2=dn_v)), _arr(nbv), rtol=1e-14), _AC(_arr(dndz_per_deg2_from_nbar(g, nbar_from_dndz_per_deg2(g, dndz_per_deg2=dn_v))), _arr(dn_v), rtol=1e-14)
    _AC(_arr(resolve_dndz_per_deg2(g, dndz_per_deg2=dn_d)), _arr(resolve_dndz_per_deg2(g, dndz_per_deg2_normed=pz, Ntot_deg2=nt)), rtol=1e-14), _AC(_arr(dndz_per_deg2_from_nbar(g, nbar_from_dndz_per_deg2(g, dndz_per_deg2_normed=pz, Ntot_deg2=nt))), _arr(dn_d), rtol=1e-14)
    pe, pg = dict(DESI_ELG_HOD_SPEC.defaults()), dict(GHOD_HOD_SPEC.defaults())
    oe0r, og0r = _eval_j("DESI-ELG", g, pe, strict_conformity=True), _eval_j("GHOD", g, pg, strict_conformity=False)
    for o0r, o1r, inv1h in ((oe0r, _eval_j("DESI-ELG", g, {**pe, "Ac": sc * pe["Ac"]}, strict_conformity=True), True), (og0r, _eval_j("GHOD", g, {**pg, "Ac": sc * pg["Ac"], "As": sc * pg["As"]}, strict_conformity=False), False)):
        o0, o1, on = _norm_j(g, o0r, dndz_per_deg2=dn_b), _norm_j(g, o1r, dndz_per_deg2=dn_b), _norm_j(g, o0r, dndz_per_deg2=sc * dn_b)
        s0, s1, su0, su1 = _summ_j(g, st, o0), _summ_j(g, st, o1), _summ_j(g, st, o0r), _summ_j(g, st, o1r)
        _AC(_arr(o1.ncen), _arr(o0.ncen), rtol=1e-13), _AC(_arr(o1.nsat), _arr(o0.nsat), rtol=1e-13)
        assert all(np.allclose(_arr(getattr(s1, f)), _arr(getattr(s0, f)), rtol=rt) for f, rt in (("dndz_per_deg2", 1e-14), ("nbar_g", 1e-13), ("b_eff", 1e-13), ("f_sat", 1e-13), ("mean_Mh", 1e-13))) and all(np.allclose(_arr(getattr(su1, f)), _arr(getattr(su0, f)), rtol=1e-14) for f in ("b_eff", "f_sat", "mean_Mh"))
        _AC(_arr(su1.dndz_per_deg2), sc * _arr(su0.dndz_per_deg2), rtol=1e-14), _AC(_arr(su1.nbar_g), sc * _arr(su0.nbar_g), rtol=1e-14)
        _AC(_p1h(on, _summ_j(g, st, on).nbar_g), _p1h(o0, s0.nbar_g) / (sc if inv1h else 1.0), rtol=1e-14), _AC(_p1h(o1r, su1.nbar_g), _p1h(o0r, su0.nbar_g) / (sc if inv1h else 1.0), rtol=1e-14)
        od, om = _norm_j(g, o0r, dndz_per_deg2=dn_d), _norm_j(g, o0r, dndz_per_deg2_normed=pz, Ntot_deg2=nt)
        _AC(_arr(od.ncen), _arr(om.ncen), rtol=1e-14), _AC(_arr(od.nsat), _arr(om.nsat), rtol=1e-14)
        for o_m in (od, om):
            _AC(_arr(simpson_integrate(dv[None] * g.hmf_grid * (o_m.ncen + o_m.nsat), g.w_log10Mh, axis=0)), _arr(dn_d), rtol=1e-14), _AC(_arr(galaxy_dndz_per_deg2(g, o_m)), _arr(dn_d), rtol=1e-14), _AC(_arr(_summ_j(g, st, o_m).nbar_g), _arr(dn_d / dv), rtol=1e-14)
    assert np.all(_arr(_summ_j(g, st, _norm_j(g, _eval_j("GHOD", g, {**pg, "Ac": sc * pg["Ac"]}, strict_conformity=False), dndz_per_deg2=dn_b)).f_sat) < _arr(_summ_j(g, st, _norm_j(g, og0r, dndz_per_deg2=dn_b)).f_sat))
    for hod, cf, zi, kw in ((DESI_ELG_HOD, True, 2, {"dndz_per_deg2": dn_d}), (DESI_ELG_HOD, False, 1, {"dndz_per_deg2_normed": pz, "Ntot_deg2": nt}), (GHOD_HOD, False, 0, {"dndz_per_deg2": dn_d}), (GHOD_HOD, False, 3, {"dndz_per_deg2_normed": pz, "Ntot_deg2": nt})):
        p0, s0 = dict(hod.spec.defaults()), _summ_j(g, st, _eval_j(hod.name, g, dict(hod.spec.defaults()), strict_conformity=cf))
        pr, fac = rescale_hod_to_dndz(g, hod, p0, z_index=zi, strict_conformity=cf, **kw)
        o1 = _eval_j(hod.name, g, pr, strict_conformity=cf)
        s1, sn = _summ_j(g, st, o1), _summ_j(g, st, _norm_j(g, o1, **kw))
        assert "nbar_target" not in pr and all(np.allclose(_arr(getattr(sx, f)), _arr(getattr(s0, f)), rtol=1e-13) for sx in (s1, sn) for f in ("b_eff", "f_sat", "mean_Mh"))
        _AC([float(pr["Ac"]), float(pr["As"])], [float(p0["Ac"]) * float(fac), float(p0["As"]) * (1.0 if cf else float(fac))], rtol=1e-14), _AC(float(s1.dndz_per_deg2[zi]), float(dn_d[zi]), rtol=1e-13), _AC(_arr(sn.dndz_per_deg2), _arr(dn_d), rtol=1e-14)
    base, th0 = {**pe, "log10M0": 11.337}, np.array([2400.0, pe["log10Mc"], pe["sigmaM"], 11.337, pe["alpha_sat"]])
    _rloss = jax.jit(lambda th: (lambda pr, fac: jnp.log(fac) + (lambda s: jnp.sum(s.b_eff) + jnp.sum(s.f_sat))(galaxy_summary(g, st, DESI_ELG_HOD.evaluate(g, pr, strict_conformity=True))))(*rescale_hod_to_dndz(g, DESI_ELG_HOD, {**base, "log10Mc": th[1], "sigmaM": th[2], "log10M0": th[3], "alpha_sat": th[4]}, dndz_per_deg2_normed=pz, Ntot_deg2=th[0], z_index=2, strict_conformity=True)))
    gad, ps = _arr(jax.jit(jax.grad(_rloss))(_jarr(th0))), _ps(th0)
    _AC(gad * ps, _fd(lambda v: float(_rloss(_jarr(v))), th0) * ps, rtol=1e-6, atol=1e-9), _AC(gad[0], 1.0 / 2400.0, rtol=1e-13)
def test_conformity_pair_moments_monte_carlo_and_zero_ncen():  # 4. MC pair moments & zero-ncen
    """<NcNs> and <Ns(Ns-1)> match 500k Bernoulli-Poisson MC within 4 sigma + zero-ncen AD safety."""
    rng, n_d = np.random.default_rng(20261214), 500_000
    for pc, mus in ((0.08, 0.45), (0.25, 1.60), (0.75, 0.30)):
        nc_i, ns_i, nc_c = rng.binomial(1, pc, n_d), rng.poisson(mus, n_d), rng.binomial(1, pc, n_d)
        ns_c = np.where(nc_c == 1, rng.poisson(mus, n_d), 0)
        oi, oc = HODOccupation(jnp.array([[pc]], _F), jnp.array([[mus]], _F), jnp.array([[mus]], _F), strict_conformity=False), HODOccupation(jnp.array([[pc]], _F), jnp.array([[pc * mus]], _F), jnp.array([[mus]], _F), strict_conformity=True)
        _AC([float(oi.cen_sat_pairs[0, 0]), float(oi.sat_sat_pairs[0, 0]), float(oc.cen_sat_pairs[0, 0]), float(oc.sat_sat_pairs[0, 0])], [pc * mus, mus**2, pc * mus, pc * mus**2], rtol=1e-15)
        assert float(oc.sat_sat_pairs[0, 0]) > float(oc.nsat[0, 0]) ** 2 and all(abs(float(np.mean(s)) - float(r)) < 4.0 * float(np.std(s, ddof=1) / math.sqrt(n_d)) for s, r in ((nc_i * ns_i, oi.cen_sat_pairs[0, 0]), (ns_i * (ns_i - 1), oi.sat_sat_pairs[0, 0]), (ns_c, oc.nsat[0, 0]), (nc_c * ns_c, oc.cen_sat_pairs[0, 0]), (ns_c * (ns_c - 1), oc.sat_sat_pairs[0, 0])))
    for cf, exp in ((True, [0.0, 3.5 + 3.5**2, 0.0]), (False, [3.5**2, 3.5, 7.0])):
        v, (gnc, gmu) = jax.value_and_grad(lambda nc, mu: jnp.sum((lambda o: o.cen_sat_pairs + o.sat_sat_pairs)(HODOccupation(jnp.array([[nc]], _F), jnp.array([[nc * mu if cf else mu]], _F), jnp.array([[mu]], _F), strict_conformity=cf))), argnums=(0, 1))(_F(0.0), _F(3.5))
        assert all(np.isfinite(float(x)) for x in (v, gnc, gmu)) and np.allclose([float(v), float(gnc), float(gmu)], exp, rtol=1e-15, atol=0.0)
def test_legacy_numpy_parity_bug_fixes_and_allow_neg_alpha(camb_cosmo_mnu, camb_struct_pair, joint_gs_z6):  # 5. Legacy parity & P3
    """Legacy parity across all kernels/HODModel, Nsat_Z05 bug fixes & P3 allow_negative_alpha."""
    (g, _), (gj, stj) = camb_struct_pair[0], joint_gs_z6
    lm, lmz, lm_s = np.linspace(10.5, 14.5, 81), np.linspace(10.9, 14.5, 73), np.concatenate([np.linspace(10.0, 11.3616, 15), [11.3716], np.linspace(11.3816, 15.5, 45)])
    _AC(_arr(_ng_j(lm, 12.0616, 0.11, 0.08)), _lgh(lm, (12.0616, 0.11, 0.08)), rtol=1e-14, atol=1e-16), _AC(_arr(_nz_s_j(lmz, 11.47, 0.40)), _lzc(10.0**lmz, (11.47, 0.40))[:, 0], rtol=1e-13, atol=1e-16)
    for gam in (-2.0, 0.0, 5.47):
        ok = gam * (lm - 11.8116) / (math.sqrt(2.0) * 0.30) > -3.5
        _AC(_arr(_nm_j(lm, gam, 11.8116, 0.30, 0.051))[ok], _lmh(lm[ok], (gam, 11.8116, 0.30, 0.051)), rtol=1e-13, atol=1e-16)
    assert all(np.allclose(_arr(_nse_j(lm_s, 0.41, 11.3716, 13.1716, a)), _lse(10.0**lm_s, (0.41, 10.0**11.3716, 10.0**13.1716, a)), rtol=1e-13, atol=1e-15) for a in (0.0, 0.59, 0.81, 1.0, 1.25, 1.5))
    za, lm_b = np.array([0.0, 0.5, 1.0, 1.5]), np.array([10.5, 11.0, 11.49, 11.50, 11.55, 12.2, 13.5, 14.8])
    nc_b = _arr(_nz_j(lm_b[:, None], 11.47, 0.40, za[None], 0.0))
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        leg_z = _lsz(10.0**lm_b, (10.0**11.50, 12.80, 0.45, 0.85), z_over_1plusz=za / (1.0 + za), ncen=nc_b)
    jx_z = _arr(_nsz_j(lm_b[:, None], 11.50, 12.80, 0.85, nc_b, za[None], 0.45))
    assert any(issubclass(w.category, RuntimeWarning) for w in ws) and np.all(np.isnan(leg_z[lm_b < 11.50])) and np.all(np.isfinite(jx_z))
    _AE(_lsz(np.array([10.0**11.50]), (10.0**11.50, 12.80, 0.45, 0.0), z_over_1plusz=za / (1.0 + za), ncen=1.0), 1.0), _AE(jx_z[lm_b <= 11.50], 0.0), _AC(jx_z[lm_b > 11.50], leg_z[lm_b > 11.50], rtol=1e-13, atol=1e-15), _AE(_arr(_nsz_j(jnp.array([11.50])[:, None], 11.50, 12.80, 0.0, 1.0, za[None], 0.45)), 0.0)
    pe, hl = {"gamma": 5.47, "log10Mc": 11.8116, "sigmaM": 0.30, "Ac": 0.1, "As": 0.41, "log10M0": 11.3716, "log10M1": 13.1716, "alpha_sat": 0.59}, get_hod_model("DESI-ELG", camb_cosmo_mnu)
    ncl, nsl = hl.ncen((pe["gamma"], pe["log10Mc"], pe["sigmaM"], pe["Ac"])), hl.nsat((pe["As"], 10.0**pe["log10M0"], 10.0**pe["log10M1"], pe["alpha_sat"]))
    with _quiet():
        oj, ok_m = _eval_j("DESI-ELG", g, pe, strict_conformity=False), pe["gamma"] * (_arr(g.log10Mh) - pe["log10Mc"]) / (math.sqrt(2.0) * pe["sigmaM"]) > -3.5
        ojn = _norm_j(g, oj, dndz_per_deg2=dndz_per_deg2_from_nbar(g, simpson_integrate(g.hmf_grid * (_jarr(ncl)[:, None] + _jarr(nsl)[:, None]), g.w_log10Mh, axis=0)))
    assert all(np.allclose(_arr(o.ncen)[ok_m, 0], ncl[ok_m], rtol=1e-13, atol=1e-16) and np.allclose(_arr(o.nsat)[:, 0], nsl, rtol=1e-13, atol=1e-15) for o in (oj, ojn))
    with pytest.warns(UserWarning, match="allow_negative_alpha"):
        _AC(_arr(nsat_elg(lm_s, 0.2091, 11.3716, 13.1716, -0.19832352, allow_negative_alpha=True)), _lse(10.0**lm_s, (0.2091, 10.0**11.3716, 10.0**13.1716, -0.19832352)), rtol=1e-13, atol=1e-15)
    with pytest.warns(UserWarning, match="allow_negative_alpha"), pytest.raises(ValueError, match="-1.0"):
        nsat_elg(12.5, 0.41, 11.37, 13.17, -1.0, allow_negative_alpha=True)
    # Table 2 GHOD (alpha=-0.31) on 0.05 dex grid at exact z=1.1 (avoids 0.1 dex singularity spike)
    dn2, iz = dndz_per_deg2_from_nbar(gj, 0.00030564), 3
    with pytest.warns(UserWarning, match="allow_negative_alpha"):
        st2 = _summ_j(gj, stj, _norm_j(gj, _eval_j("GHOD", gj, {**GHOD_HOD_SPEC.defaults(), "Ac": 1.0, "As": 0.08, "alpha_sat": -0.31}, strict_conformity=False, allow_negative_alpha=True), dndz_per_deg2=dn2))
    _AC(float(st2.dndz_per_deg2[iz]), float(dn2[iz]), rtol=1e-14), _AC(float(st2.nbar_g[iz]), 0.00030564, rtol=1e-12)
    with _quiet():
        okn = float(_nse_neg_j(12.5, 0.41, 11.37, 13.17, _F(-0.198), allow_negative_alpha=True))
        assert 0.09 < float(st2.f_sat[iz]) < 0.16 and np.isnan(float(_nse_j(12.5, 0.41, 11.37, 13.17, _F(-0.198)))) and np.isnan(float(_nsz_b_j(12.5, 11.5, 12.8, _F(-0.198)))) and np.isnan(float(_nse_neg_j(12.5, 0.41, 11.37, 13.17, _F(-1.0), allow_negative_alpha=True))) and np.isnan(float(_nse_neg_j(12.5, 0.41, 11.37, 13.17, _F(-1.2), allow_negative_alpha=True))) and np.isfinite(okn) and okn > 0.0
def test_planck18_benchmarks_bounds_and_k0_consistency(camb_struct_pair, joint_gs_z6):  # 6. Planck18 benchmarks & k->0
    """DESI-ELG Table 6, GHOD & Zheng05 defaults, S1 warning, convexity & I_g(k->0)/nbar==b_eff."""
    (g, st), (gj, stj) = camb_struct_pair[0], joint_gs_z6
    u_kmin, iz, zs_e, nb_r = jax.jit(nfw_profile)(g, st)[0], 5, slice(4, 8), 0.00030564
    dn_r, dn_j, ed, gd = dndz_per_deg2_from_nbar(g, nb_r), dndz_per_deg2_from_nbar(gj, nb_r), DESI_ELG_HOD_SPEC.defaults(), GHOD_HOD_SPEC.defaults()
    assert "nbar_target" not in ed and "nbar_target" not in gd and (ed["Ac"], ed["As"], ed["alpha_sat"]) == (0.1, 0.41, 0.81) and (gd["Ac"], gd["As"], gd["alpha_sat"]) == (1.0, 0.625, 0.81) and DESI_ELG_HOD_SPEC.param_map["Ac"].fixed and GHOD_HOD_SPEC.param_map["Ac"].fixed
    with _quiet():
        occs = {"DESI-ELG": _norm_j(g, _eval_j("DESI-ELG", g), dndz_per_deg2=dn_r), "GHOD": _norm_j(g, _eval_j("GHOD", g), dndz_per_deg2=dn_r), "Zheng05": _eval_j("Zheng05", g)}
    assert occs["DESI-ELG"].strict_conformity and not occs["GHOD"].strict_conformity and occs["Zheng05"].strict_conformity
    bh_np, mh_np = _arr(st.b_h), _arr(g.Mh)
    for nm, o in occs.items():
        s, nc = _summ_j(g, st, o), _arr(o.ncen)
        assert np.all((nc[:, :16] >= 0.0) & (nc[:, :16] <= 1.0)) and np.all(_arr(o.sat_sat_pairs + o.nsat - o.nsat**2) >= 0.0) and np.all((_arr(s.b_eff) >= bh_np.min(0)) & (_arr(s.b_eff) <= bh_np.max(0))) and np.all((_arr(s.mean_Mh) >= mh_np[0]) & (_arr(s.mean_Mh) <= mh_np[-1]))
        _AC(_arr(simpson_integrate(g.hmf_grid * st.b_h * (o.ncen + o.nsat), g.w_log10Mh, axis=0) / s.nbar_g), _arr(s.b_eff), rtol=1e-14, err_msg=f"{nm}:k0")
        _AC(_arr(simpson_integrate(g.hmf_grid * st.b_h * (o.ncen + o.nsat * u_kmin), g.w_log10Mh, axis=0) / s.nbar_g), _arr(s.b_eff), rtol=1e-5, err_msg=f"{nm}:kmin")
    oe, se = occs["DESI-ELG"], _summ_j(g, st, occs["DESI-ELG"])
    assert all(np.allclose(_arr(fn(g, oe)), _arr(getattr(se, fld)), rtol=1e-14) for fn, fld in ((galaxy_dndz_per_deg2, "dndz_per_deg2"), (galaxy_number_density, "nbar_g"), (satellite_fraction, "f_sat"), (mean_halo_mass, "mean_Mh")))
    _AC(_arr(effective_galaxy_bias(g, st, oe)), _arr(se.b_eff), rtol=1e-14), _AC(_arr(se.dndz_per_deg2), _arr(dn_r), rtol=1e-14), _AC(_arr(se.nbar_g), nb_r, rtol=1e-12), _AC(float(se.nbar_g[iz]) / 0.6736**3, 1e-3, rtol=1e-4)
    oe_j, ij = _norm_j(gj, _eval_j("DESI-ELG", gj), dndz_per_deg2=dn_j), 3  # exact z=1.1, 0.05 dex
    se_j = _summ_j(gj, stj, oe_j)
    f1h, be_e, lm_e = float(simpson_integrate(gj.hmf_grid * (oe_j.ncen * (-jnp.expm1(-oe_j.nsat_cond)) + oe_j.nsat), gj.w_log10Mh, axis=0)[ij] / se_j.nbar_g[ij]), _arr(se_j.b_eff)[1:5], np.log10(_arr(se_j.mean_Mh))[1:5]
    assert np.all(np.diff(be_e) > 0.0) and np.all((be_e > 1.05) & (be_e < 1.60)) and 1.20 < float(se_j.b_eff[ij]) < 1.45 and 0.022 <= float(se_j.f_sat[ij]) <= 0.044 and 0.045 <= f1h <= 0.089 and np.all((lm_e > 11.85) & (lm_e < 12.15))
    with pytest.warns(UserWarning, match="strict_conformity=False"):
        assert 0.35 < float(_summ_j(gj, stj, _norm_j(gj, evaluate_hod("DESI-ELG", gj, strict_conformity=False), dndz_per_deg2=dn_j)).f_sat[ij]) < 0.45
    sg, sz, sz_e = _summ_j(g, st, occs["GHOD"]), _summ_j(g, st, occs["Zheng05"]), _summ_j(g, st, _eval_j("Zheng05", g, {**ZHENG05_HOD_SPEC.defaults(), "mup_Mmin": 0.40}))
    _AC(_arr(sg.dndz_per_deg2), _arr(dn_r), rtol=1e-14), _AC(_arr(sg.nbar_g), nb_r, rtol=1e-12), _AC(_arr(sz.dndz_per_deg2), _arr(dndz_per_deg2_from_nbar(g, sz.nbar_g)), rtol=1e-14)
    bz, fz, lhz = _arr(sz.b_eff)[zs_e], _arr(sz.f_sat)[zs_e], np.log10(_arr(sz.mean_Mh))[zs_e]
    assert 0.03 < float(sg.f_sat[iz]) < 0.12 and 1.15 < float(sg.b_eff[iz]) < 1.50 and np.all(np.diff(_arr(sg.b_eff)[zs_e]) > 0.0) and np.all(_arr(sz.nbar_g) > 0.0) and np.all(np.diff(bz) > 0.0) and np.all((bz > 1.0) & (bz < 2.5)) and np.all((fz > 0.05) & (fz < 0.35)) and np.all((lhz > 12.0) & (lhz < 13.0)) and np.all(np.diff(lhz) < 0.0)
    assert np.all(_arr(sz_e.nbar_g) < _arr(sz.nbar_g)) and np.all(_arr(sz_e.b_eff) > _arr(sz.b_eff)) and np.all(_arr(sz_e.mean_Mh) > _arr(sz.mean_Mh))
def test_desi_elg_dndz_extended_joint_grid_to_z6_and_grad(joint_gs_z6):  # 7. dndz_extended.p to z=6 + AD
    """Joint grid to z=6 with exact zero slices (z>2.95), no >1 warning & jax.grad vs FD."""
    (gj, stj), dd = joint_gs_z6, pickle.loads(_DNDZ_PATH.read_bytes())
    zt, nt = _arr(dd["zrange"]), 2400.0
    pzn = np.interp(_arr(gj.z), zt, np.mean(_arr(dd["dndz"]), axis=0), left=0.0, right=0.0)
    zm, pm, pzj = pzn == 0.0, pzn != 0.0, _jarr(pzn)
    assert zt[-1] == pytest.approx(2.95, abs=1e-12) and np.all(zm[_arr(gj.z) > 2.95]) and np.all(pm[_arr(gj.z) <= 2.95])
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        occ = normalize_occupation_to_dndz(gj, evaluate_hod("DESI-ELG", gj), dndz_per_deg2_normed=pzj, Ntot_deg2=nt)
    assert not any("> 1.0" in str(w.message) for w in ws) and np.all((_arr(occ.ncen) >= 0.0) & (_arr(occ.ncen) <= 1.0)) and float(np.max(_arr(occ.ncen)[:, pm])) > 0.0
    _AC(_arr(galaxy_dndz_per_deg2(gj, occ)), pzn * nt, rtol=1e-13, atol=1e-15), _AE(_arr(galaxy_dndz_per_deg2(gj, occ))[zm], 0.0)
    assert all(np.all(_arr(x)[:, zm] == 0.0) for x in (occ.ncen, occ.nsat, occ.cen_sat_pairs, occ.sat_sat_pairs))
    sm = _summ_j(gj, stj, occ)
    assert np.all(np.isfinite(_arr(sm.b_eff)[pm])) and np.all(np.isfinite(_arr(sm.f_sat)[pm])) and np.allclose(_arr(sm.dndz_per_deg2), pzn * nt, rtol=1e-13, atol=1e-15)
    base, zw = {**DESI_ELG_HOD_SPEC.defaults(), "log10M0": 11.377}, jnp.linspace(0.5, 1.5, gj.Nz, dtype=_F)
    keys, th0 = list(base), np.array([float(base[k]) for k in base] + [nt])
    _jloss = jax.jit(lambda th: (lambda o: 1e-4 * jnp.sum(zw * galaxy_dndz_per_deg2(gj, o)) + 1e3 * jnp.sum(zw * simpson_integrate(gj.hmf_grid * stj.b_h * o.ntot, gj.w_log10Mh, axis=0)) + 1e4 * jnp.sum(zw * simpson_integrate(gj.hmf_grid * (2.0 * o.cen_sat_pairs + o.sat_sat_pairs), gj.w_log10Mh, axis=0)))(normalize_occupation_to_dndz(gj, evaluate_hod("DESI-ELG", gj, {k: th[i] for i, k in enumerate(keys)}), dndz_per_deg2_normed=pzj, Ntot_deg2=th[-1])))
    v0, gad, ps = float(_jloss(_jarr(th0))), _arr(jax.jit(jax.grad(_jloss))(_jarr(th0))), _ps(th0)
    assert np.isfinite(v0) and np.all(np.isfinite(gad)) and np.allclose(gad * ps, _fd(lambda v: float(_jloss(_jarr(v))), th0) * ps, rtol=1e-6, atol=1e-9)
def test_observables_independent_scipy_quad_oracle():  # 8. Direct scipy.quad oracle & Leibniz grad
    """Values & continuous Leibniz d(f_sat)/d(log10M0) vs direct scipy.quad (no expm1)."""
    (g, st), nb_t = _make_analytic(9.5, 15.5, 1801, np.array([0.5, 1.1])), 0.00030564
    dn_t, dv = dndz_per_deg2_from_nbar(g, nb_t), _arr(comoving_volume_per_z_deg2(g))
    _rg = lambda lm, lmc, s, ac: (ac / (math.sqrt(2.0 * math.pi) * s)) * math.exp(-0.5 * ((lm - lmc) / s) ** 2)  # noqa: E731
    _rs = lambda lm, As, l0, l1, a: 0.0 if lm <= l0 else As * ((10.0**lm - 10.0**l0) / 10.0**l1) ** a  # noqa: E731
    _drs = lambda lm, As, l0, l1, a: 0.0 if lm <= l0 or a == 0.0 else -a * _LN10 * As * (10.0**l0 / 10.0**l1) * ((10.0**lm - 10.0**l0) / 10.0**l1) ** (a - 1.0)  # noqa: E731
    for nm, cf, p, dt, rt, cg in (("DESI-ELG", True, {"gamma": 3.2, "log10Mc": 11.8, "sigmaM": 0.35, "Ac": 0.1, "As": 0.41, "log10M0": 11.5, "log10M1": 13.0, "alpha_sat": 3.0}, dn_t, 1e-10, False), ("DESI-ELG", True, {"gamma": 5.47, "log10Mc": 11.8116, "sigmaM": 0.30, "Ac": 0.1, "As": 0.41, "log10M0": 11.3716, "log10M1": 13.1716, "alpha_sat": 0.81}, dn_t, 1e-4, True), ("GHOD", False, {"log10Mc": 12.0616, "sigmaM": 0.11, "Ac": 1.0, "As": 0.625, "log10M0": 11.8916, "log10M1": 13.1716, "alpha_sat": 0.81}, dn_t, 1e-4, True), ("Zheng05", True, {"log10Mmin": 11.47, "sigma_lnM": 0.40, "log10M0": 11.5, "log10M1": 12.8, "alpha_sat": 1.0, "mup_Mmin": 0.30, "mup_M1": -0.20}, None, 1e-10, True)):
        oraw, l0 = _eval_j(nm, g, p, strict_conformity=cf), p["log10M0"]
        sm = _summ_j(g, st, _norm_j(g, oraw, dndz_per_deg2=dt) if dt is not None else oraw)
        dfj = _arr(jax.jit(jax.jacrev(lambda lv, _n=nm, _p=p, _c=cf, _d=dt: satellite_fraction(g, _norm_j(g, evaluate_hod(_n, g, {**_p, "log10M0": lv}, strict_conformity=_c), dndz_per_deg2=_d) if _d is not None else evaluate_hod(_n, g, {**_p, "log10M0": lv}, strict_conformity=_c))))(_F(l0))) if cg else None
        for iz, zv in enumerate((0.5, 1.1)):
            _nc = lambda lm, _n=nm, _p=p, _z=zv: 0.5 * float(_erfc(-_LN10 * (lm - (_p["log10Mmin"] + _z / (1.0 + _z) * _p["mup_Mmin"])) / _p["sigma_lnM"])) if _n == "Zheng05" else _rg(lm, _p["log10Mc"], _p["sigmaM"], _p["Ac"]) * (float(_erfc(-_p["gamma"] * (lm - _p["log10Mc"]) / (math.sqrt(2.0) * _p["sigmaM"]))) if _n == "DESI-ELG" else 1.0)  # noqa: E731
            _mu = lambda lm, _n=nm, _p=p, _z=zv: _rs(lm, 1.0 if _n == "Zheng05" else _p["As"], l0, _p["log10M1"] + (_z / (1.0 + _z) * _p["mup_M1"] if _n == "Zheng05" else 0.0), _p["alpha_sat"])  # noqa: E731
            _qm = lambda fn, _l0=l0: _quad(fn, 9.5, 15.5, points=[_l0], epsabs=0.0, epsrel=1e-11)[0]  # noqa: E731
            nb, nsb = _qm(lambda lm: float(_an_hmf(lm, zv)) * (_nc(lm) * (1.0 + _mu(lm)) if cf else _nc(lm) + _mu(lm))), _qm(lambda lm: float(_an_hmf(lm, zv)) * (_nc(lm) * _mu(lm) if cf else _mu(lm)))
            bn, mn = _qm(lambda lm: float(_an_hmf(lm, zv)) * float(_an_bias(lm, zv)) * (_nc(lm) * (1.0 + _mu(lm)) if cf else _nc(lm) + _mu(lm))), _qm(lambda lm: float(_an_hmf(lm, zv)) * (10.0**lm) * (_nc(lm) * (1.0 + _mu(lm)) if cf else _nc(lm) + _mu(lm)))
            _AC(float(sm.dndz_per_deg2[iz]), float(dt[iz]) if dt is not None else dv[iz] * nb, rtol=1e-14 if dt is not None else rt), _AC(float(sm.nbar_g[iz]), nb_t if dt is not None else nb, rtol=1e-13 if dt is not None else rt), _AC([float(sm.b_eff[iz]), float(sm.f_sat[iz]), float(sm.mean_Mh[iz])], [bn / nb, nsb / nb, mn / nb], rtol=rt)
            if cg:
                rg = ((nb - nsb) / (nb * nb)) * _qm(lambda lm: float(_an_hmf(lm, zv)) * (_nc(lm) if cf else 1.0) * _drs(lm, 1.0 if nm == "Zheng05" else p["As"], l0, p["log10M1"] + (zv / (1.0 + zv) * p["mup_M1"] if nm == "Zheng05" else 0.0), p["alpha_sat"]))
                assert float(dfj[iz]) < 0.0 and rg < 0.0
                _AC(float(dfj[iz]), rg, rtol=1e-2 if p["alpha_sat"] >= 1.0 else 3e-2)
def test_exact_little_h_invariance_and_s2_unshifted_M1(camb_struct_pair):  # 9. Exact little-h & S2
    """Exact h-invariance across all 3 models/modes + S2 unshifted log10M1 shift by h^alpha."""
    ((gn, sn_h), (gh, sh)) = camb_struct_pair
    h, lh = float(gn.h), math.log10(float(gn.h))
    _AC(_arr(comoving_volume_per_z_deg2(gh)), _arr(comoving_volume_per_z_deg2(gn)) * h**3, rtol=1e-14)
    pz, nt, mk = jnp.linspace(0.6, 1.4, gn.Nz, dtype=_F), _F(2400.0), ("log10Mc", "log10M0", "log10M1", "log10Mmin")
    for nm, cf, ov in (("DESI-ELG", True, {}), ("DESI-ELG", False, {"alpha_sat": 0.59}), ("GHOD", False, {}), ("Zheng05", True, {"mup_Mmin": 0.30, "mup_M1": -0.25})):
        pn = {**_SPECS[nm].defaults(), **ov}
        ph = {k: (v + lh if k in mk else v) for k, v in pn.items()}
        with _quiet():
            onr, ohr = _eval_j(nm, gn, pn, strict_conformity=cf), _eval_j(nm, gh, ph, strict_conformity=cf)
            for kw in ((None,) if nm == "Zheng05" else (None, {"dndz_per_deg2": pz * nt}, {"dndz_per_deg2_normed": pz, "Ntot_deg2": nt})):
                on, oh = (onr, ohr) if kw is None else (_norm_j(gn, onr, **kw), _norm_j(gh, ohr, **kw))
                s_n, s_h = _summ_j(gn, sn_h, on), _summ_j(gh, sh, oh)
                assert all(np.allclose(_arr(getattr(on, f)), _arr(getattr(oh, f)), rtol=1e-13, atol=1e-15) for f in ("ncen", "nsat", "cen_sat_pairs", "sat_sat_pairs")) and all(np.allclose(_arr(getattr(s_n, f)), _arr(getattr(s_h, f)), rtol=1e-13) for f in ("dndz_per_deg2", "b_eff", "f_sat"))
                _AC(_arr(galaxy_dndz_per_deg2(gn, on)), _arr(galaxy_dndz_per_deg2(gh, oh)), rtol=1e-13), _AC(_arr(s_h.nbar_g), _arr(s_n.nbar_g) * h**-3, rtol=1e-13), _AC(_arr(s_n.mean_Mh), _arr(s_h.mean_Mh) / h, rtol=1e-12)
    dn_s, pd = dndz_per_deg2_from_nbar(gn, 0.00030564), dict(DESI_ELG_HOD_SPEC.defaults())
    ph_f = {k: (v + lh if k in ("log10Mc", "log10M0", "log10M1") else v) for k, v in pd.items()}
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        ob = evaluate_hod("DESI-ELG", gh, {k: v for k, v in ph_f.items() if k != "log10M1"})
    with _quiet():
        fg, fb = _arr(_summ_j(gh, sh, _norm_j(gh, _eval_j("DESI-ELG", gh, ph_f), dndz_per_deg2=dn_s)).f_sat), _arr(_summ_j(gh, sh, _norm_j(gh, ob, dndz_per_deg2=dn_s)).f_sat)
    assert any("log10M1" in str(w.message) for w in ws) and np.allclose((fb / (1.0 - fb)) / (fg / (1.0 - fg)), h ** pd["alpha_sat"], rtol=1e-12, atol=0.0)
def test_galaxy_summary_and_dndz_grad_vs_central_fd(analytic_gs):  # 10. Summary & dndz AD vs FD
    """jacrev == jacfwd == central FD (<1e-6) across all models, params, dndz modes & zero slices."""
    (g, st), zw, obs_nm = analytic_gs, jnp.array([0.15, 0.25, 0.35, 0.25], _F), ("dndz_per_deg2", "nbar_g", "b_eff", "f_sat", "mean_Mh", "pairs")
    for nm, cf, un, ov in (("DESI-ELG", True, False, {"log10M0": 11.337}), ("DESI-ELG", True, True, {"log10M0": 11.337}), ("DESI-ELG", False, True, {"log10M0": 11.337, "alpha_sat": 0.59}), ("GHOD", False, False, {"log10M0": 11.837, "alpha_sat": 0.81}), ("GHOD", False, True, {"log10M0": 11.837, "alpha_sat": 0.81}), ("Zheng05", True, False, {"log10M0": 11.537, "mup_Mmin": 0.25, "mup_M1": -0.35})):
        bp = {**_SPECS[nm].defaults(), **ov}
        keys, th0 = list(bp), np.array([float(bp[k]) for k in bp] + ([2400.0] if un else []))
        def _ov(th, _n=nm, _k=keys, _c=cf, _u=un):
            o = evaluate_hod(_n, g, {k: th[i] for i, k in enumerate(_k)}, strict_conformity=_c)
            o = normalize_occupation_to_dndz(g, o, dndz_per_deg2=th[-1]) if _u else o
            sm = galaxy_summary(g, st, o)
            return jnp.array([jnp.sum(zw * jnp.log(sm.dndz_per_deg2)), jnp.sum(zw * jnp.log(sm.nbar_g)), jnp.sum(zw * sm.b_eff), jnp.sum(zw * sm.f_sat), jnp.sum(zw * jnp.log10(sm.mean_Mh)), jnp.sum(g.hmf_grid * (o.cen_sat_pairs + o.sat_sat_pairs) * g.w_log10Mh[:, None] * zw[None])], _F)
        vs, jr, jf = jax.jit(lambda t: (_ov(t), jax.jacrev(_ov)(t), jax.jacfwd(_ov)(t)))(_jarr(th0))
        jfd, ps, jr_n, jf_n = _fd(lambda v: jax.jit(_ov)(_jarr(v)), th0, jac=True), _ps(th0), _arr(jr), _arr(jf)
        assert np.all(np.isfinite(_arr(vs))) and np.all(np.isfinite(jr_n)) and np.all(np.isfinite(jf_n))
        for i, on in enumerate(obs_nm):
            _AC(jr_n[i] * ps, jf_n[i] * ps, rtol=1e-12, atol=1e-14), _AC(jr_n[i] * ps, jfd[i] * ps, rtol=1e-6, atol=1e-9)
            if nm == "DESI-ELG" and cf and on in ("b_eff", "f_sat", "mean_Mh"):
                assert abs(jr_n[i, keys.index("Ac")]) < 1e-14 and (not un or abs(th0[-1] * jr_n[i, -1]) < 1e-14)
    base, hks, zwt = {**DESI_ELG_HOD_SPEC.defaults(), "log10M0": 11.337}, ("log10Mc", "sigmaM", "As", "log10M0", "alpha_sat"), jnp.array([0.2, 0.3, 0.35, 0.15], _F)
    _tl = lambda o: 1e-4 * jnp.sum(zwt * galaxy_dndz_per_deg2(g, o)) + 1e3 * jnp.sum(zwt * simpson_integrate(g.hmf_grid * st.b_h * o.ntot, g.w_log10Mh, axis=0)) + 1e4 * jnp.sum(zwt * simpson_integrate(g.hmf_grid * (2.0 * o.cen_sat_pairs + o.sat_sat_pairs), g.w_log10Mh, axis=0))  # noqa: E731
    _la = jax.jit(lambda t: _tl(normalize_occupation_to_dndz(g, evaluate_hod("DESI-ELG", g, {**base, **{k: t[i] for i, k in enumerate(hks)}}), dndz_per_deg2=t[5:])))
    _lb = jax.jit(lambda t: _tl(normalize_occupation_to_dndz(g, evaluate_hod("DESI-ELG", g, {**base, **{k: t[i] for i, k in enumerate(hks)}}), dndz_per_deg2_normed=t[5:9], Ntot_deg2=t[-1])))
    for th, fn, iz0, eps_z in ((np.concatenate([[float(base[k]) for k in hks], [1100.0, 2600.0, 3200.0, 0.0]]), _la, 8, 1e-5), (np.concatenate([[float(base[k]) for k in hks], [0.45, 1.15, 1.40, 0.0, 2400.0]]), _lb, 8, 1e-7)):
        val, gr = jax.jit(jax.value_and_grad(fn))(_jarr(th))
        gr_n, gf_n, ps, act = _arr(gr), _arr(jax.jit(jax.jacfwd(fn))(_jarr(th))), _ps(th), [i for i in range(th.size) if i != iz0]
        assert np.isfinite(float(val)) and np.all(np.isfinite(gr_n)) and np.all(np.isfinite(gf_n))
        _AC(gr_n * ps, gf_n * ps, rtol=1e-12, atol=1e-14), _AC(gr_n[act] * ps[act], _fd(lambda v, _t=th, _a=act, _f=fn: float(_f(_jarr((lambda c: (c.__setitem__(_a, v), c)[1])(_t.copy())))), th[act]) * ps[act], rtol=1e-6, atol=1e-9)
        tp = th.copy()
        tp[iz0] = eps_z
        _AC(gr_n[iz0], (float(fn(_jarr(tp))) - float(val)) / eps_z, rtol=1e-5)
def test_b1_zero_slice_vjp_isolation_and_t1_continuum_oracle(analytic_gs):  # 11. B1 VJP & T1 continuum
    """B1 zero-dndz ratio VJPs leak zero NaNs (+ bad sigmaM NaN) & T1 0.05 dex continuum oracle."""
    g, st = _make_analytic(9.5, 15.5, 121, np.array([0.4, 0.7, 1.0, 1.3, 2.0, 3.0]))
    dnz, dnp, mp = jnp.array([900.0, 2000.0, 2900.0, 2500.0, 0.0, 0.0], _F), jnp.array([900.0, 2000.0, 2900.0, 2500.0, 1000.0, 1000.0], _F), jnp.array([True, True, True, True, False, False])
    base, fks = {**DESI_ELG_HOD_SPEC.defaults(), "log10M0": 11.337}, list(DESI_ELG_HOD_SPEC.free_params)
    th0 = jnp.array([float(base[k]) for k in fks], _F)
    oz = _norm_j(g, _eval_j("DESI-ELG", g, {**base, **{k: th0[i] for i, k in enumerate(fks)}}), dndz_per_deg2=dnz)
    sz = _summ_j(g, st, oz)
    assert all(np.all(np.isfinite(_arr(x)[:4])) and np.all(np.isnan(_arr(x)[4:])) for x in (sz.b_eff, sz.f_sat, sz.mean_Mh, effective_galaxy_bias(g, st, oz), satellite_fraction(g, oz), mean_halo_mass(g, oz)))
    _obj = lambda th, dt: (lambda o: (lambda s: jnp.array([jnp.sum(s.b_eff[:4]), jnp.sum(s.f_sat[:4]), jnp.sum(jnp.log10(s.mean_Mh[:4])), jnp.sum(effective_galaxy_bias(g, st, o)[:4]), jnp.sum(satellite_fraction(g, o)[:4]), jnp.sum(jnp.log10(mean_halo_mass(g, o)[:4])), jnp.sum(jnp.where(mp, s.b_eff, 0.0))], _F))(galaxy_summary(g, st, o)))(normalize_occupation_to_dndz(g, evaluate_hod("DESI-ELG", g, {**base, **{k: th[i] for i, k in enumerate(fks)}}), dndz_per_deg2=dt))  # noqa: E731
    jf = jax.jit(jax.jacrev(_obj, argnums=0))
    jz, jc = _arr(jf(th0, dnz)), _arr(jf(th0, dnp))
    assert np.all(np.isfinite(jz)) and np.all(np.isfinite(jc)) and np.allclose(jz, jc, rtol=1e-12, atol=1e-14)
    _bad = jax.jit(lambda sv, dt: (lambda o: (lambda s: (s.b_eff, s.f_sat, s.mean_Mh, effective_galaxy_bias(g, st, o), satellite_fraction(g, o), mean_halo_mass(g, o)))(galaxy_summary(g, st, o)))(normalize_occupation_to_dndz(g, evaluate_hod("DESI-ELG", g, {**base, "sigmaM": sv}), dndz_per_deg2=dt)))
    assert all(np.all(np.isnan(_arr(o))) for dt in (dnp, dnz) for o in _bad(_F(-0.3), dt))
    gs, (gf, _), pd = analytic_gs, _make_analytic(9.5, 15.5, 1501), DESI_ELG_HOD_SPEC.defaults()
    gam, sig, ac, As, lmc0, l1, a = (float(pd[k]) for k in ("gamma", "sigmaM", "Ac", "As", "log10Mc", "log10M1", "alpha_sat"))
    _dn1 = lambda gg: _arr(jax.jit(lambda arr: jax.vmap(jax.grad(lambda lmc: simpson_integrate(gg.hmf_grid[:, 2] * ncen_mhmq(gg.log10Mh, gam, lmc, sig, ac), gg.w_log10Mh, axis=0)))(arr))(jnp.linspace(11.80, 11.85, 5, dtype=_F)))  # noqa: E731
    _dn2 = lambda gg: _arr(jax.jit(lambda arr: jax.vmap(jax.grad(lambda lm0: simpson_integrate(gg.hmf_grid[:, 2] * ncen_mhmq(gg.log10Mh, gam, lmc0, sig, ac) * nsat_elg(gg.log10Mh, As, lm0, l1, a), gg.w_log10Mh, axis=0)))(arr))(jnp.linspace(11.35, 11.40, 5, dtype=_F)))  # noqa: E731
    _AC(_dn1(gs[0]), _dn1(gf), rtol=1e-2), _AC(_dn2(gs[0]), _dn2(gf), rtol=2e-2)
    with pytest.warns(UserWarning, match="under-resolves"):
        evaluate_hod("DESI-ELG", _make_analytic(9.5, 15.5, 71)[0])
def test_nsat_cutoff_and_exact_derivative_oracles():  # 12. Cutoff 1st-3rd AD & exact oracles
    """1st-3rd AD across cutoff, unit-mass +1e-12, Finding 1 (alpha=1) & exact alpha=0 derivatives."""
    l0, l1, As = 11.3716, 13.1716, 0.41
    for a in (0.0, 0.59, 0.81, 1.0, 1.5):
        for off, isz in ((-1.25, True), (-1e-12, True), (0.0, True), (1e-12, False)):
            (ve, ge, he, je), (vz, gz, hz, jz) = _el_all_j(jnp.array([l0 + off, As, l0, l1, a], _F)), _zs_all_j(jnp.array([l0 + off, l0, l1, a, 0.65, 1.1, 0.25], _F))
            assert all(np.all(np.isfinite(_arr(x))) for x in (ve, ge, he, *je, vz, gz, hz, *jz)) and ((float(ve) == 0.0 and all(np.all(_arr(x) == 0.0) for x in (ge, he, *je, *jz))) if isz else (float(ve) > 0.0))
        tu = jnp.array([math.log10(1.0 + 1e-12), As, 0.0, 1.0, a], _F)
        vu, gu, hu = _el_vgh(tu)
        assert np.isfinite(float(vu)) and float(vu) > 0.0 and np.all(np.isfinite(_arr(gu))) and np.all(np.isfinite(_arr(hu))) and all(np.isfinite(float(x)) for x in _el_j3(tu, jnp.array([1.0, 0.0, -1.0, 0.0, 0.5], _F)))
    lm, t1 = l0 + 1e-12, jnp.array([l0 + 1e-12, As, l0, l1, 1.0], _F)
    (v1, g1, h1), cm, c0 = _el_vgh(t1), As * 10.0 ** (lm - l1), As * 10.0 ** (l0 - l1)
    _AC(float(v1 > 0.0), 1.0), _AC([float(g1[0]), float(g1[2]), float(h1[0, 0]), float(h1[2, 2])], [_LN10 * cm, -_LN10 * c0, _LN10**2 * cm, -(_LN10**2) * c0], rtol=1e-13)
    assert abs(float(h1[0, 2])) < 1e-13 * _LN10**2 * cm
    _AC([float(x) for x in _el_j3(t1, jnp.array([1.0, 0.0, 0.0, 0.0, 0.0], _F))[1:]], [_LN10**k * cm for k in (1, 2, 3)], rtol=1e-13), _AC([float(x) for x in _el_j3(t1, jnp.array([0.0, 0.0, 1.0, 0.0, 0.0], _F))[1:]], [-(_LN10**k) * c0 for k in (1, 2, 3)], rtol=1e-13)
    for lm_a in (12.5, 14.0):
        ta = jnp.array([lm_a, As, l0, l1, 0.0], _F)
        (va, ga, ha), lnr, em = _el_vgh(ta), math.log((10.0**lm_a - 10.0**l0) / 10.0**l1), As * _LN10 / (1.0 - 10.0 ** (l0 - lm_a))
        _AC(float(va), As, rtol=1e-15), _AC([float(ga[4]), float(ha[4, 4]), float(ha[0, 4]), float(ha[4, 0])], [As * lnr, As * lnr**2, em, em], rtol=1e-13), _AC([float(x) for x in _el_j3(ta, jnp.array([0.0, 0.0, 0.0, 0.0, 1.0], _F))[1:]], [As * lnr**k for k in (1, 2, 3)], rtol=1e-13)
    zv, zg = _zc3_vg_j(jnp.array([1e308, 0.0, 1e308], _F))
    assert np.all(np.isfinite(_arr(zg))) and np.isclose(float(zv), 0.5 * float(_erfc(-_LN10)), rtol=1e-14, atol=0.0)
def test_extreme_tails_huge_u_and_findings_2_3_ad():  # 13. Extreme tails & Findings 2-3 AD
    """1st-3rd AD finite at extreme log10Mh, |u|=1e100, lm=+-1e308, sigma=1e-200 & As=0 Hessian."""
    for lme in (-100.0, 0.0, 100.0, 1000.0):
        _chk_vgh_j3(_gh_vgh, _gh_j3, jnp.array([lme, 12.06, 0.11, 0.08], _F)), _chk_vgh_j3(_zc_vgh, _zc_j3, jnp.array([lme, 11.47, 0.40, 1.1, 0.25], _F))
        [_chk_vgh_j3(_mh_vgh, _mh_j3, jnp.array([lme, g, 11.81, 0.30, 0.051], _F)) for g in (-5.47, 0.0, 5.47, 15.0)]
        [_chk_vgh_j3(_el_vgh, _el_j3, jnp.array([lme, 0.41, 11.37, 13.17, a], _F)) for a in ((0.0,) if lme >= 1000.0 else (0.0, 0.59, 0.81, 1.0, 1.5))]
    for sgn in (-1.0, 1.0):
        uh = sgn * 1e100
        _chk_vgh_j3(_gh_vgh, _gh_j3, jnp.array([11.81 + uh * 0.30, 11.81, 0.30, 0.08], _F), exact_zero=True)
        [_chk_vgh_j3(_mh_vgh, _mh_j3, jnp.array([11.81 + uh * 0.30, g, 11.81, 0.30, 0.051], _F), exact_zero=True) for g in (-5.47, 0.0, 5.47)]
        _chk_vgh_j3(_zc_vgh, _zc_j3, jnp.array([11.47 + uh * 0.40 / _LN10, 11.47, 0.40, 1.0, 0.2], _F), exp_val=1.0 if sgn > 0 else 0.0)
        ts = jnp.array([11.37 + uh, 0.41, 11.37, 13.17, 0.0], _F)
        _chk_vgh_j3(_el_vgh, _el_j3, ts)
        assert float(_el_vgh(ts)[0]) == (0.41 if sgn > 0 else 0.0)
    _chk_vgh_j3(_mh_vgh, _mh_j3, jnp.array([1e308, 0.0, 11.81, 0.30, 0.051], _F), exact_zero=True)
    [_chk_vgh_j3(_gh_vgh, _gh_j3, jnp.array(tg, _F), exact_zero=True) for tg in ((1e308, 11.81, 0.30, 0.08), (12.5, 11.81, 1e-200, 0.08))]
    [_chk_vgh_j3(_zc_vgh, _zc_j3, jnp.array(tz, _F), exp_val=ev) for tz, ev in (((1e308, 11.47, 0.40, 1.0, 0.2), 1.0), ((-1e308, 11.47, 0.40, 1.0, 0.2), 0.0), ((12.5, 11.47, 1e-200, 1.0, 0.2), 1.0), ((10.5, 11.47, 1e-200, 1.0, 0.2), 0.0))]
    tsh = jnp.array([1e308, 0.41, 11.37, 13.17, 0.0], _F)
    _chk_vgh_j3(_el_vgh, _el_j3, tsh), _AC([float(_el_vgh(tsh)[0]), float(_el_vgh(tsh)[1][1])], [0.41, 1.0], rtol=1e-15)
    for lme in (320.5, 400.0):
        vj, dvj, vg, gr = _el_jvp_vg_j(jnp.array([lme, 0.0, 11.37, 13.17, 1.0], _F), jnp.ones(5, _F))
        assert float(vj) == 0.0 and float(vg) == 0.0 and np.isfinite(float(dvj)) and np.all(np.isfinite(_arr(gr)))
    tn = jnp.array([13.5, 0.0, 11.4, 13.2, 0.81], _F)
    (vn, gn, hn), (pv, dp) = _el_vgh(tn), _el_uAs_vg_j(tn)
    assert float(vn) == 0.0 and float(hn[1, 1]) == 0.0 and all(abs(float(dp[i])) > 1e-3 and np.isclose(float(hn[1, i]), float(dp[i]), rtol=1e-13, atol=0.0) for i in (0, 2, 3, 4))
    _AC(float(gn[1]), float(pv), rtol=1e-14)
def test_nan_propagation_every_argument_never_swallowed(analytic_gs):  # 14. Strict NaN propagation
    """NaN in ANY argument of any HOD kernel, normalize_occupation_to_dndz or rescale_hod_to_dndz stays NaN."""
    nan = float("nan")
    for fn, bases in ((_evo_j, ([11.5, 0.3, 1.0], [11.5, 0.3, 0.0])), (_ng_j, ([12.0, 11.8, 0.3, 0.08], [1e100, 11.8, 0.3, 0.08])), (_nm_j, ([12.0, 5.47, 11.8, 0.3, 0.051], [11.8, 5.47, 11.8, 0.3, 0.051], [1e100, 5.47, 11.8, 0.3, 0.051])), (_nse_j, ([12.5, 0.41, 11.4, 13.2, 0.81], [11.4, 0.41, 11.4, 13.2, 0.0], [10.0, 0.41, 11.4, 13.2, 0.59])), (_nz_j, ([12.0, 11.47, 0.40, 1.0, 0.25], [-1e100, 11.47, 0.40, 0.0, 0.25])), (_nsz_j, ([12.5, 11.5, 12.8, 1.0, 0.8, 1.0, 0.2], [10.5, 11.5, 12.8, 0.81, 0.8, 1.0, 0.2]))):
        assert all(np.isnan(float(fn(*(nan if j == i else v for j, v in enumerate(b))))) for b in bases for i in range(len(b))), f"{fn} swallowed NaN"
    g, pb = analytic_gs[0], dict(DESI_ELG_HOD_SPEC.defaults())
    @jax.jit
    def _bad_nr(sv, tv):
        p = {**pb, "sigmaM": sv}
        on = normalize_occupation_to_dndz(g, evaluate_hod("DESI-ELG", g, p, strict_conformity=True), dndz_per_deg2=tv)
        (prc, fc), (prn, fnr) = rescale_hod_to_dndz(g, DESI_ELG_HOD, p, dndz_per_deg2=tv, z_index=0, strict_conformity=True), rescale_hod_to_dndz(g, DESI_ELG_HOD, p, dndz_per_deg2=tv, z_index=0, strict_conformity=False)
        return on.ncen, on.nsat, fc, prc["Ac"], fnr, prn["As"]
    ncn, nsn, fc, acc, fnr, asn = _bad_nr(_F(-0.3), jnp.zeros(g.Nz, _F))
    assert np.all(np.isnan(_arr(ncn))) and np.all(np.isnan(_arr(nsn))) and all(np.isnan(float(x)) for x in (fc, acc, fnr, asn))
