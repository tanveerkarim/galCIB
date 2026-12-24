"""Physics & numerical verification tests for Milestone 2 (``galCIB.halo``).

Oracles: (1) legacy ``SatProfile`` (200m mnu/massless, 500m); (2) Tinker+2010 Eq. 6 & Table 2 +
extreme regimes; (3) DK15 Table 3 & legacy ``r_delta``; (4) comoving/phys radius, Astropy & 3D
NFW FT; (5) ``sigma8``, CAMB ``quad`` & bias bounds; (6) ``tophat_window``; (7) profile limits,
rescaling & ``m(c=0.1)``; (8-9) ``u_nfw``/``u_exp`` 3D FT, ``fixed_rvir``, symmetry & C^2 splices;
(10) scaling & little-``h``; (11-12) AD/Hessian vs. FD, Phase-2 pytree & ``sigma_R`` NaN/0;
(13-14) cancellation-free ``u_nfw``, boundary probes, extreme AD, B1 endpoints & ``k=inf`` VJPs.
"""

import math
from astropy import units as u
from astropy.cosmology import Planck18
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import quad as _squad

from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import (
    compute_halo_structure, diemer_kravtsov_concentration, evaluate_profile, halo_radius,
    lagrangian_radius, peak_height_nu, r_delta, sigma_R, tinker10_bias, tophat_window,
    u_exp, u_mixed, u_nfw,
)
from galCIB.halo.profiles import _nfw_mass_norm
from galCIB.numerics import enable_x64
from galCIB.satprofile.default_models import _compute_exp as leg_exp, compute_nfw_exp_mixed as leg_mix, compute_unfw as leg_unfw
from galCIB.satprofile.profile import SatProfile
from galCIB.satprofile.utils import _compute_mass_to_radius as leg_rlag, _nu_delta as leg_nu, _sigma as leg_sig

enable_x64()
_EP = {"f_exp": 0.31701458, "tau_exp": 5.21965594, "lambda_NFW": 0.08534324}
_ETH = [_EP["f_exp"], _EP["tau_exp"], _EP["lambda_NFW"]]
_F, _ONE, _AC = jnp.float64, jnp.float64(1.0), npt.assert_allclose
_unfw_j = jax.jit(u_nfw, static_argnames=("truncation_convention",))
_uexp_j = jax.jit(u_exp, static_argnames=("exp_convention",))
_eval_j = jax.jit(evaluate_profile, static_argnames=("name",))
_umix_j = jax.jit(lambda k, c, rs, f, t, lam, tc="fixed_rvir", ec="rocher1d": u_mixed(k, c, rs, f_exp=f, tau_exp=t, lambda_NFW=lam, truncation_convention=tc, exp_convention=ec), static_argnames=("tc", "ec"))
_unfw_vg = jax.jit(lambda k, c, rs, lam, tc="fixed_rvir": jax.value_and_grad(lambda kk, cc, rr, ll: u_nfw(kk, cc, rr, ll, truncation_convention=tc), argnums=(0, 1, 2, 3))(k, c, rs, lam), static_argnames=("tc",))
_uexp_vg = jax.jit(lambda k, rs, t, ec="rocher1d": jax.value_and_grad(lambda kk, rr, tt: u_exp(kk, rr, tt, exp_convention=ec), argnums=(0, 1, 2))(k, rs, t), static_argnames=("ec",))
_hs_j = jax.jit(compute_halo_structure, static_argnames=("mass_def", "delta_h", "delta_wrt", "use_mean_concentration", "halo_convention", "use_cb"))
_sig_j, _nu_j = jax.jit(sigma_R, static_argnames=("use_cb",)), jax.jit(peak_height_nu, static_argnames=("delta_c", "use_cb"))
_dk_j = jax.jit(diemer_kravtsov_concentration, static_argnames=("delta_h", "use_mean", "nu_def", "use_cb"))
_tk_j = jax.jit(tinker10_bias, static_argnames=("delta_h", "delta_wrt", "delta_c"))
_th_j, _mnorm_vg = jax.jit(tophat_window), jax.jit(jax.value_and_grad(_nfw_mass_norm))
_sinc = lambda z: 1.0 if z == 0.0 else math.sin(z) / z  # noqa: E731
_quad = lambda fn, a, b, **kw: _squad(fn, a, b, epsabs=kw.pop("epsabs", 1e-14), epsrel=kw.pop("epsrel", 1e-13), **kw)[0]  # noqa: E731
_fd1 = lambda fn, x, eps=1e-6: float((fn(x + eps) - fn(x - eps)) / (2.0 * eps))  # noqa: E731

def _vgh(fn):
    vg = jax.value_and_grad(fn)
    jf = jax.jacfwd(lambda t: (lambda v, g: (g, (v, g)))(*vg(t)), has_aux=True)
    return jax.jit(lambda t: (lambda h, o: (o[0], o[1], h))(*jf(t)))

def _jet3(fn, x):
    vg = jax.value_and_grad(fn)
    g2 = lambda t: (lambda a, b: (a[0], a[1], b[1]))(*jax.jvp(vg, (t,), (_ONE,)))  # noqa: E731
    (v0, v1, v2), (_, _, v3) = jax.jvp(g2, (x,), (_ONE,))
    return v0, v1, v2, v3

def _umix_rf_impl(k, c, rs, f, t, lam, tc="fixed_rvir", ec="rocher1d"):
    fn = lambda th: u_mixed(k, c, rs, f_exp=th[0], tau_exp=th[1], lambda_NFW=th[2], truncation_convention=tc, exp_convention=ec)  # noqa: E731
    th = jnp.array([f, t, lam], dtype=jnp.float64)
    return (*jax.value_and_grad(fn)(th), jax.jacfwd(fn)(th))

def _umix_jet3_impl(k, c, rs, f, t, lam):
    vg = lambda kv: (lambda v, g: (v, g[0], g[1]))(*jax.value_and_grad(lambda kk, fv: u_mixed(kk, c, rs, f_exp=fv, tau_exp=t, lambda_NFW=lam), argnums=(0, 1))(kv, f))  # noqa: E731
    g2 = lambda tt: (lambda a, b: (a[0], a[1], a[2], b[1]))(*jax.jvp(vg, (tt,), (_ONE,)))  # noqa: E731
    (v0, gk, gf, g2k), (_, _, _, g3k) = jax.jvp(g2, (k,), (_ONE,))
    return v0, gk, gf, g2k, g3k

_umix_rf, _umix_jet3 = jax.jit(_umix_rf_impl, static_argnames=("tc", "ec")), jax.jit(_umix_jet3_impl)
_th_jet3, _unfw_jet3 = jax.jit(lambda x: _jet3(tophat_window, x)), jax.jit(lambda k, c, rs, lam: _jet3(lambda kv: u_nfw(kv, c, rs, lambda_NFW=lam), k))
_uexp_jet3 = jax.jit(lambda k, rs, t, ec="rocher1d": _jet3(lambda kv: u_exp(kv, rs, tau_exp=t, exp_convention=ec), k), static_argnames=("ec",))
_unfw_vgh, _uexp_vgh = _vgh(lambda th: u_nfw(th[0], th[1], th[2], lambda_NFW=th[3])), _vgh(lambda th: u_exp(th[0], th[1], tau_exp=th[2]))
_umix_vgh = _vgh(lambda th: u_mixed(th[0], th[1], th[2], f_exp=th[3], tau_exp=th[4], lambda_NFW=th[5]))
_tk_vgh = _vgh(lambda th: tinker10_bias(th[0], delta_h=200.0, delta_wrt="crit", Om_z=th[1]))
_tk_jet2 = jax.jit(lambda nu, dh: (lambda a, b: (a[0], a[1], b[1]))(*jax.jvp(jax.value_and_grad(lambda x: tinker10_bias(x, delta_h=dh, delta_wrt="mean")), (nu,), (_ONE,))), static_argnums=(1,))

def _fd(fn, v: np.ndarray, eps: float = 1e-6, *, hess: bool = False) -> np.ndarray:
    out = np.zeros((v.size, v.size) if hess else v.shape, dtype=np.float64)
    for i in range(v.size):
        s, vp, vm = eps * max(abs(float(v[i])), 1.0), v.copy(), v.copy()
        vp[i], vm[i] = vp[i] + s, vm[i] - s
        if hess:
            out[:, i] = (np.asarray(fn(vp), np.float64) - np.asarray(fn(vm), np.float64)) / (2.0 * s)
        else:
            out[i] = (float(fn(vp)) - float(fn(vm))) / (2.0 * s)
    return 0.5 * (out + out.T) if hess else out

def _check_vgh(vgh_fn, theta: np.ndarray) -> None:
    _, ga, ha = [np.asarray(a) for a in vgh_fn(jnp.asarray(theta))]
    assert np.all(np.isfinite(ga)) and np.all(np.isfinite(ha))
    _AC(ga, _fd(lambda t: float(vgh_fn(jnp.asarray(t))[0]), theta), rtol=1e-6, atol=1e-9)
    _AC(ha, _fd(lambda t: vgh_fn(jnp.asarray(t))[1], theta, hess=True), rtol=1e-6, atol=1e-9)

def _mid_cont(ji, jo, dx: float, rt, at) -> None:
    h3, o3 = (0.5 * ji[3] * dx * dx, 0.5 * jo[3] * dx * dx) if len(ji) > 3 else (0.0, 0.0)
    _AC(ji[0] + ji[1] * dx + 0.5 * ji[2] * dx * dx, jo[0] - jo[1] * dx + 0.5 * jo[2] * dx * dx, rtol=rt[0], atol=at[0])
    _AC(ji[1] + ji[2] * dx + h3, jo[1] - jo[2] * dx + o3, rtol=rt[1], atol=at[1])
    if len(rt) > 2:
        _AC(ji[2] + (ji[3] * dx if len(ji) > 3 else 0.0), jo[2] - (jo[3] * dx if len(jo) > 3 else 0.0), rtol=rt[2], atol=at[2])

# 1. Legacy NumPy SatProfile parity (mnu, massless, delta_h=200 & 500)
def test_legacy_satprofile_parity_and_delta_h_500(camb_cosmo_mnu, camb_grid_mnu, camb_cosmo_massless, camb_grid_massless):
    """Exact parity vs. legacy SatProfile (200m mnu/massless, 500m & direct/registry kernels)."""
    for lbl, cosmo, grid in (("mnu", camb_cosmo_mnu, camb_grid_mnu), ("massless", camb_cosmo_massless, camb_grid_massless)):
        sn, sm = SatProfile(cosmo, profile_type="nfw", delta_h=200), SatProfile(cosmo, theta=_ETH, profile_type="mixed", delta_h=200)
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            st = compute_halo_structure(grid, delta_h=200.0, delta_wrt="mean", use_mean_concentration=False, halo_convention="legacy_dopplercib", use_cb=False)
        rl_j, rl_r, k3, cr, rsr = np.asarray(lagrangian_radius(grid, use_cb=False)), leg_rlag(cosmo), jnp.asarray(cosmo.k)[:, None, None], jnp.asarray(sn.c), jnp.asarray(sn.rs)
        sr_j, sr_r, nr_j, nr_r = np.asarray(_sig_j(st.r_delta, grid, use_cb=False)), leg_sig(sn.r200, cosmo), np.asarray(_nu_j(grid, radius=st.r_delta, use_cb=False)), leg_nu(sn.r200, cosmo)
        assert st.halo_convention == "legacy_dopplercib"
        for nm, got, ref, rt in (
            ("rlag", rl_j, rl_r, 1e-14), ("r_delta", st.r_delta, sn.r200, 1e-14), ("r_phys", r_delta(grid, 200.0, comoving_radius=False), sn.r200, 1e-14),
            ("sig_l", _sig_j(jnp.asarray(rl_j), grid, use_cb=False), leg_sig(rl_r, cosmo), 1e-10), ("sig_r", sr_j, sr_r, 1e-10), ("sig_r_hi", sr_j[20:], sr_r[20:], 1e-11),
            ("nu", st.nu, sn.nu, 1e-11), ("nu_r", nr_j, nr_r, 1e-10), ("nu_r_hi", nr_j[20:], nr_r[20:], 1e-11),
            ("b_h", st.b_h, sn.bnu, 1e-11), ("c", st.c, sn.c, 1e-9), ("r_s", st.r_s, sn.rs, 1e-9),
        ):
            _AC(np.asarray(got), ref, rtol=rt, atol=0.0, err_msg=f"{lbl}:{nm}")
        um = _umix_j(k3, cr, rsr, _EP["f_exp"], _EP["tau_exp"], _EP["lambda_NFW"], tc="legacy_fixed_c", ec="legacy_density3d")
        for nm, got, ref, rt, at in (
            ("unfw", _unfw_j(k3, cr, rsr, 1.0, truncation_convention="legacy_fixed_c"), sn.u, 1e-13, 1e-14),
            ("unfw_l", _unfw_j(k3, cr, rsr, _EP["lambda_NFW"], truncation_convention="legacy_fixed_c"), leg_unfw(cosmo.k_grid, sn.c, sn.rs, lambda_NFW=_EP["lambda_NFW"]), 1e-13, 1e-14),
            ("uexp", _uexp_j(k3, rsr, _EP["tau_exp"], exp_convention="legacy_density3d"), leg_exp(cosmo.k_grid, sn.rs, _EP["tau_exp"]), 1e-14, 1e-15),
            ("umix", um, leg_mix(cosmo.k_grid, sn.c, sn.rs, _ETH), 1e-12, 1e-14), ("umix_s", um, sm.u, 1e-12, 1e-14),
            ("eval_n", _eval_j("nfw", grid, st), sn.u, 1e-8, 1e-12), ("eval_m", _eval_j("mixed", grid, st, _EP), sm.u, 1e-8, 1e-12),
        ):
            _AC(np.asarray(got), ref, rtol=rt, atol=at, err_msg=f"{lbl}:{nm}")
    s5 = SatProfile(camb_cosmo_mnu, profile_type="nfw", delta_h=500)
    with pytest.warns(UserWarning, match="legacy_dopplercib"):
        st5 = compute_halo_structure(camb_grid_mnu, delta_h=500.0, delta_wrt="mean", halo_convention="legacy_dopplercib", use_cb=False)
    for attr, ref, rt in (("r_delta", s5.r200, 1e-14), ("c", s5.c, 1e-9), ("r_s", s5.rs, 1e-9), ("b_h", s5.bnu, 1e-11)):
        _AC(np.asarray(getattr(st5, attr)), ref, rtol=rt)

# 2. Tinker+2010 Eq. 6 & Table 2 oracle (200m/200c/500c) + extreme regimes
def test_tinker10_bias_literature_oracle_and_extremes(camb_grid_mnu, camb_grid_massless):
    """Tinker+2010 Eq. 6 & Table 2 (200m/200c/500c) + finite AD at nu=1e-300/1e-50/1e100 & delta=1."""
    for grid in (camb_grid_mnu, camb_grid_massless):
        nu, ocb_z = np.asarray(_nu_j(grid)), np.asarray(grid.Ocb_z)
        for dh, wrt in ((200.0, "mean"), (200.0, "crit"), (500.0, "crit")):
            y = np.log10(dh if wrt == "mean" else dh / ocb_z[None, :])
            e4 = np.exp(-((4.0 / y) ** 4))
            A, a, C = 1.0 + 0.24 * y * e4, 0.44 * y - 0.88, 0.019 + 0.107 * y + 0.19 * e4
            bj = np.asarray(_tk_j(jnp.asarray(nu), delta_h=dh, delta_wrt=wrt, Om_z=grid.Ocb_z if wrt == "crit" else None))
            _AC(bj, 1.0 - A * (nu**a) / (nu**a + 1.686**a) + 0.183 * nu**1.5 + C * nu**2.4, rtol=1e-13, atol=1e-14)
            _AC(np.asarray(_hs_j(grid, delta_h=dh, delta_wrt=wrt).b_h), bj, rtol=1e-14, atol=1e-15)
            if dh != 200.0:
                with pytest.warns(UserWarning, match="legacy_dopplercib"):
                    _AC(np.asarray(compute_halo_structure(grid, delta_h=dh, delta_wrt=wrt, halo_convention="legacy_dopplercib").b_h), bj, rtol=1e-14, atol=1e-15)
    a50 = 1.0 + 0.24 * math.log10(50.0) * math.exp(-((4.0 / math.log10(50.0)) ** 4))
    _AC(float(_tk_j(_F(1e-300), delta_h=50.0, delta_wrt="mean")), 1.0 - a50, rtol=1e-12, atol=1e-13)
    (vl, g1l, g2l), (vh, g1h, g2h) = [float(v) for v in _tk_jet2(_F(1e-50), 50.0)], [float(v) for v in _tk_jet2(_F(1e100), 1e10)]
    assert all(math.isfinite(v) for v in (vl, g1l, g2l, vh, g1h, g2h)) and abs(vl - (1.0 - a50)) < 1e-6 and vh > 0.0 and g1h > 0.0
    t1 = np.array([1.5, 200.0], dtype=np.float64)
    v1, g1, h1 = [np.asarray(a) for a in _tk_vgh(jnp.asarray(t1))]
    assert np.isfinite(v1) and np.all(np.isfinite(g1)) and np.all(np.isfinite(h1))
    _AC(g1, _fd(lambda t: float(_tk_vgh(jnp.asarray(t))[0]), t1), rtol=1e-7, atol=1e-10)

# 3. DK15 concentration Table 3 oracle & legacy nu_def="r_delta" parity
def test_dk15_concentration_oracle_and_legacy_r_delta_parity(camb_cosmo_mnu, camb_grid_mnu):
    """DK15 Table 3 median/mean formula oracle + legacy nu_def='r_delta' parity."""
    g = camb_grid_mnu
    cm, cmean = np.asarray(_dk_j(g, use_mean=False)), np.asarray(_dk_j(g, use_mean=True))
    stm, stmean = _hs_j(g, delta_h=200.0, delta_wrt="crit", use_mean_concentration=False), _hs_j(g, delta_h=200.0, delta_wrt="crit", use_mean_concentration=True)
    _AC(np.asarray(stm.c), cm, rtol=1e-14), _AC(np.asarray(stmean.c), cmean, rtol=1e-14)
    assert np.all(np.asarray(_hs_j(g).c) > cm)
    kr, dlnpk, ka, nuv = 0.69 * 2.0 * math.pi / np.asarray(lagrangian_radius(g)), np.asarray(g.dlnpk_dlnk), np.asarray(g.k), np.asarray(stm.nu)
    nk = np.column_stack([np.interp(kr, ka, dlnpk[:, j]) for j in range(dlnpk.shape[1])])
    for (p0, p1, e0, e1, al, bt), cj in (((6.58, 1.37, 6.82, 1.42, 1.12, 1.69), cm), ((7.14, 1.60, 4.10, 0.75, 1.40, 0.67), cmean)):
        _AC(cj, 0.5 * (p0 + p1 * nk) * ((nuv / (e0 + e1 * nk)) ** (-al) + (nuv / (e0 + e1 * nk)) ** bt), rtol=1e-13, atol=0.0)
    assert np.all(cm > 1.0) and np.all(cmean > 1.0) and not np.allclose(cm, cmean, rtol=1e-2)
    _AC(np.asarray(stmean.r_s), np.asarray(stmean.r_delta) / np.asarray(stmean.c), rtol=1e-14)
    with pytest.warns(UserWarning, match="r_delta"):
        c_leg = np.asarray(diemer_kravtsov_concentration(g, use_mean=False, nu_def="r_delta", use_cb=False))
    _AC(c_leg, SatProfile(camb_cosmo_mnu, profile_type="nfw", delta_h=200).c, rtol=1e-9, atol=0.0)
    # Galaxy-halo subrange Mh in [1e10, 1e15], z in [0.25, 1.83] (below DK15 high-nu upturn)
    assert np.all(c_leg[20:71, 1:10] > cm[20:71, 1:10]) and float(np.median(c_leg[20:71, 1:10] / cm[20:71, 1:10])) > 1.5

# 4. Comoving vs physical radius, Astropy Planck18 & direct 3D NFW FT oracle
def test_comoving_radius_astropy_and_direct_nfw_ft_oracle(camb_grid_mnu):
    """Comoving r_delta=(1+z)*r_phys vs. Astropy & direct physical-space 3D NFW FT."""
    g, z, mh = camb_grid_mnu, np.asarray(camb_grid_mnu.z), np.asarray(camb_grid_mnu.Mh)
    opz, rp, rc = (1.0 + z)[None, :], np.asarray(r_delta(g, 200.0, comoving_radius=False)), np.asarray(r_delta(g, 200.0, comoving_radius=True))
    ra_p = np.cbrt(3.0 * mh[:, None] / (4.0 * math.pi * 200.0 * Planck18.critical_density(z).to_value(u.Msun / u.Mpc**3)[None, :]))
    npt.assert_array_equal(np.asarray(r_delta(g, 200.0)), rc)
    _AC(rc, opz * rp, rtol=1e-15, atol=0.0), _AC(rp, ra_p, rtol=2e-5, atol=0.0), _AC(rc, opz * ra_p, rtol=2e-5, atol=0.0)
    stc, st200m = _hs_j(g, delta_h=200.0, delta_wrt="crit"), _hs_j(g, mass_def="200m")
    _AC(np.asarray(st200m.r_delta), np.asarray(halo_radius(g, "200m", comoving_radius=True)), rtol=1e-15)
    with pytest.warns(UserWarning, match="legacy_dopplercib"):
        stl = compute_halo_structure(g, delta_h=200.0, halo_convention="legacy_dopplercib")
    _AC(stc.r_delta, rc, rtol=1e-15), _AC(stl.r_delta, rp, rtol=1e-15), _AC(stc.r_s, opz * (rp / np.asarray(stc.c)), rtol=1e-14)
    _AC(stc.nu, stl.nu, rtol=1e-15), _AC(st200m.b_h, stl.b_h, rtol=1e-15)
    assert np.all(np.asarray(stc.r_s) > np.asarray(stl.r_s))
    for iz in (2, 7, 13, 19):
        zi = float(z[iz])
        for im in (20, 45, 70):
            cv, rsc, rsp, rmp = float(stc.c[im, iz]), float(stc.r_s[im, iz]), float(stc.r_s[im, iz]) / (1.0 + zi), float(stc.r_delta[im, iz]) / (1.0 + zi)
            den = _quad(lambda r, s=rsp: r * r / ((r / s) * (1.0 + r / s) ** 2), 0.0, rmp, epsabs=0.0)
            for kc in (0.05, 0.5, 3.0, 15.0):
                uft = _quad(lambda r, s=rsp, q=(1.0 + zi) * kc: (r * r / ((r / s) * (1.0 + r / s) ** 2)) * _sinc(q * r), 0.0, rmp, epsabs=0.0, limit=200) / den
                _AC(float(_unfw_j(_F(kc), _F(cv), _F(rsc), _ONE)), uft, rtol=1e-10, atol=1e-13)
                if iz == 19 and im == 70 and kc == 3.0:
                    assert abs(float(_unfw_j(_F(kc), _F(cv), _F(rsp), _ONE)) - uft) / abs(uft) > 0.3

# 5. sigma_R, Planck18 sigma8, CAMB quadrature & halo-model bias integral bound
def test_sigma_R_sigma8_camb_quad_and_bias_integral_bound(camb_cosmo_mnu, camb_grid_mnu):
    """sigma8 (z=0 & z=0.05), CAMB P_cb quad oracle & matter bias/mass integral bounds."""
    c, g, h = camb_cosmo_mnu, camb_grid_mnu, float(camb_grid_mnu.h)
    r8, sc, l0, l1 = jnp.array([8.0 / h]), (c.sigma8 / float(c.camb_results.get_sigma8_0())) ** 2, math.log(float(g.k[0])), math.log(float(g.k[-1]))
    s8_mm, s8_cb = float(_sig_j(r8, g, use_cb=False)[0, 0]), float(_sig_j(r8, g, use_cb=True)[0, 0])
    _sq = lambda pi, zi, R: math.sqrt(_quad(lambda lk: (math.exp(lk) ** 3) * float(pi.P(zi, math.exp(lk))) * sc * (1.0 if math.exp(lk) * R < 1e-6 else 3.0 * (math.sin(math.exp(lk) * R) - math.exp(lk) * R * math.cos(math.exp(lk) * R)) / (math.exp(lk) * R) ** 3) ** 2, l0, l1, epsabs=0.0, epsrel=1e-6, limit=200) / (2.0 * math.pi**2))  # noqa: E731
    pt_i = c.camb_results.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False, var1="delta_tot", var2="delta_tot", extrap_kmax=1e4, return_z_k=False)
    pc_i = c.camb_results.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False, var1="delta_nonu", var2="delta_nonu", extrap_kmax=1e4, return_z_k=False)
    _AC(_sq(pt_i, 0.0, 8.0 / h), 0.8102, rtol=1e-3, atol=0.0), _AC(s8_mm, _sq(pt_i, float(g.z[0]), 8.0 / h), rtol=1e-3, atol=0.0)
    assert s8_cb > s8_mm * 1.003
    rl, sj = np.asarray(lagrangian_radius(g, use_cb=True)), np.asarray(_sig_j(lagrangian_radius(g, use_cb=True), g, use_cb=True))
    for iz in (2, 10):
        for im in (20, 45, 70):
            _AC(sj[im, iz], _sq(pc_i, float(g.z[iz]), float(rl[im])), rtol=1e-3, atol=0.0)
    st, w_m = _hs_j(g, delta_h=200.0, delta_wrt="mean"), np.asarray(g.Mh) / float(g.mean_cb_density0)
    mb, mf = np.einsum("m,mz,mz,m->z", w_m, g.hmf_grid, st.b_h, g.w_log10Mh), np.einsum("m,mz,m->z", w_m, g.hmf_grid, g.w_log10Mh)
    assert np.all((mb > 0.0) & (mb <= 1.0)) and float(mb[0]) > 0.5 and np.all((mf > 0.0) & (mf <= 1.0))

# 6. tophat_window limits, symmetry, C^2 continuity, extreme AD & NaN
def test_tophat_window_limits_symmetry_continuity_and_extremes():
    """W(0)=1, even symmetry, Taylor series, C^2 splice at |x|=1, W(inf)=0 & NaN."""
    xs, xsm, xsc = np.array([0.0, 1e-8, 1e-4, 0.25, 0.499, 0.5, 0.501, 2.0, 10.0, 100.0]), np.array([1e-4, 1e-3, 1e-2, 0.05, 0.1]), np.geomspace(1e-6, 1e3, 200)
    aw = np.asarray(_th_j(jnp.asarray(np.concatenate([xs, -xs, xsm, xsc, [0.0, 1.0 - 1e-15, 1.0, 4.493409457909064]]))))
    n, ns, nc = len(xs), len(xsm), len(xsc)
    w_sm, w_sc, (wz, wb_lo, wb_ex, wr1), w_as = aw[2 * n : 2 * n + ns], aw[2 * n + ns : 2 * n + ns + nc], aw[-4:], 1.0 - xsm**2 / 10.0 + xsm**4 / 280.0
    _AC(wz, 1.0, rtol=0.0, atol=1e-15), _AC(aw[n : 2 * n], aw[:n], rtol=1e-15, atol=1e-15), _AC(wr1, 0.0, atol=1e-14)
    _AC(w_sm, w_as, rtol=1e-9, atol=1e-9), _AC([wb_lo, wb_ex], 3.0 * (math.sin(1.0) - math.cos(1.0)), rtol=1e-14, atol=1e-15)
    assert np.all(np.abs(w_sm - w_as) <= 1.05 * xsm**6 / 15120.0 + 1e-15) and np.all(np.abs(w_sc) <= 1.0 + 1e-15)
    for sgn in (1.0, -1.0):
        ji, jo = [float(v) for v in _th_jet3(_F(sgn * (1.0 - 1e-7)))], [float(v) for v in _th_jet3(_F(sgn * (1.0 + 1e-7)))]
        _mid_cont(ji, jo, sgn * 1e-7, (1e-13, 1e-12), (1e-14, 1e-13)), _AC(ji[2:], jo[2:], rtol=1e-5, atol=1e-6)
    for xv in (1e105, 1e200, 1e308, math.inf, -math.inf):
        vs = [float(v) for v in _th_jet3(_F(xv))]
        assert all(math.isfinite(v) for v in vs) and (abs(xv) < 1e150 or vs == [0.0, 0.0, 0.0, 0.0])
    assert all(math.isnan(float(v)) for v in _th_jet3(_F(math.nan)))

# 7. Profile zero limits, monotonicity, asymptotics, mixing, rescaling & m(c) splice
def test_profile_limits_asymptotics_mixing_and_rescaling():
    """k=0 limits, monotonicity, high-k decay, mixing, lambda rescaling & m(c=0.1) splice."""
    c, rs, tau, lam, fe = jnp.array([3.5, 8.0, 15.0]), jnp.array([0.05, 0.15, 0.4]), 5.2, 0.35, 0.32
    ka = jnp.concatenate([jnp.array([[0.0]]), jnp.geomspace(1e-4, 20.0, 60)[:, None], jnp.array([[1e3]])], axis=0)
    un, unl, ue = np.asarray(_unfw_j(ka, c[None], rs[None], 1.0)), np.asarray(_unfw_j(ka, c[None], rs[None], lam)), np.asarray(_uexp_j(ka, rs[None], tau))
    um, uml, xh = np.asarray(_umix_j(ka, c[None], rs[None], fe, tau, 1.0)), np.asarray(_umix_j(ka, c[None], rs[None], fe, tau, lam)), tau * np.asarray(rs) * 1e3
    _AC([unl[0], ue[0], uml[0]], 1.0, rtol=0.0, atol=1e-15)
    assert np.all(np.diff(un[1:-1], axis=0) <= 1e-14) and np.all(np.diff(ue[1:-1], axis=0) < 0.0) and np.all(np.diff(um[1:-1], axis=0) <= 1e-14)
    assert np.all((ue[1:-1] > 0.0) & (ue[1:-1] <= 1.0)) and np.all((un[1:-1] >= 0.0) & (un[1:-1] <= 1.0 + 1e-14)) and np.all(np.abs(un[-1]) < 1e-3)
    _AC(ue[-1], 0.5 * math.pi / xh - 1.0 / xh**2, rtol=1e-7), _AC(np.asarray(_uexp_j(ka, rs[None], tau, exp_convention="legacy_density3d"))[-1], (xh**-4) * (1.0 - 2.0 / xh**2), rtol=1e-8)
    _AC(np.asarray(_umix_j(ka, c[None], rs[None], 0.0, tau, lam))[1:-1], unl[1:-1], rtol=1e-15, atol=1e-15), _AC(np.asarray(_umix_j(ka, c[None], rs[None], 1.0, tau, lam))[1:-1], ue[1:-1], rtol=1e-15, atol=1e-15)
    for lv in (0.08534324, 0.5, 2.7):
        _AC(np.asarray(_unfw_j(ka, c[None], rs[None], lv, truncation_convention="fixed_rvir"))[1:-1], np.asarray(_unfw_j(ka, lv * c[None], rs[None] / lv, 1.0, truncation_convention="fixed_rvir"))[1:-1], rtol=1e-14, atol=1e-15)
        _AC(np.asarray(_unfw_j(ka, c[None], rs[None], lv, truncation_convention="legacy_fixed_c"))[1:-1], np.asarray(_unfw_j(ka / lv, c[None], rs[None], 1.0, truncation_convention="legacy_fixed_c"))[1:-1], rtol=1e-14, atol=1e-15)
    cl, ch = math.nextafter(0.1, 0.0), math.nextafter(0.1, 1.0)
    mg = {cv: tuple(float(a) for a in _mnorm_vg(_F(cv))) for cv in (0.1 - 1e-8, 0.1 - 1e-12, cl, 0.1, ch, 0.1 + 1e-12, 0.1 + 1e-8)}
    for cv, (v, g) in mg.items():
        _AC(v, math.fsum(((-1.0) ** k) * (k + 1) / (k + 2) * cv ** (k + 2) for k in range(30)), rtol=1e-14, atol=0.0), _AC(g, cv / (1.0 + cv) ** 2, rtol=1e-14, atol=0.0)
    _AC([mg[cl], mg[ch]], [mg[0.1], mg[0.1]], rtol=1e-14, atol=0.0)

# 8. u_nfw 3D FT quadrature, fixed_rvir, symmetry & C^2 splices
def test_u_nfw_quadrature_fixed_rvir_symmetry_and_splices():
    """u_nfw vs 3D Fourier quad (std & fixed_rvir), symmetry & C^2 splices at cq=0.5, |q|=100."""
    for cv in (0.5, 3.0, 10.0, 30.0):
        mc, kt = math.log1p(cv) - cv / (1.0 + cv), 0.5 / (cv * 0.25)
        for qv in (1e-3 / cv, 0.25 / cv, 0.5 / cv, 1.5 / cv, 8.0 / cv):
            _AC(float(_unfw_jet3(_F(qv / 0.2), _F(cv), _F(0.2), _ONE)[0]), _quad(lambda x, q=qv: (x / (1.0 + x) ** 2) * _sinc(q * x), 0.0, cv) / mc, rtol=1e-12, atol=1e-13)
        jl, jh = [float(v) for v in _unfw_jet3(_F(kt * (1.0 - 1e-7)), _F(cv), _F(0.25), _ONE)], [float(v) for v in _unfw_jet3(_F(kt * (1.0 + 1e-7)), _F(cv), _F(0.25), _ONE)]
        assert all(math.isfinite(v) for v in jl + jh)
        _mid_cont(jl[:3], jh[:3], 1e-7 * kt, (1e-13, 1e-11), (1e-14, 1e-12)), _AC(jl[2], jh[2], rtol=1e-5, atol=1e-7)
    for cv, lv in ((4.0, 0.08534324), (8.0, 0.67), (12.0, 2.5)):
        rv, re, den = cv * 0.25, 0.25 / lv, _quad(lambda r, s=0.25 / lv: r / (1.0 + r / s) ** 2, 0.0, cv * 0.25, epsabs=0.0)
        for kv in (0.05, 0.5, 2.5, 12.0):
            num = _quad(lambda r, k=kv, s=re: 1.0 / (k * (1.0 + r / s) ** 2), 0.0, rv, weight="sin", wvar=kv, epsrel=1e-12) if kv * rv > 10.0 else _quad(lambda r, k=kv, s=re: (r / (1.0 + r / s) ** 2) * _sinc(k * r), 0.0, rv, epsrel=1e-12, limit=200)
            uf = float(_unfw_j(_F(kv), _F(cv), _F(0.25), _F(lv), truncation_convention="fixed_rvir"))
            _AC(uf, num / den, rtol=1e-11, atol=1e-13), _AC(uf, float(_unfw_j(_F(kv), _F(lv * cv), _F(re), _ONE, truncation_convention="fixed_rvir")), rtol=1e-14, atol=1e-15)
    assert abs(float(_unfw_j(_F(3.0), _F(8.0), _F(0.25), _F(0.67), truncation_convention="fixed_rvir")) - float(_unfw_j(_F(3.0), _F(8.0), _F(0.25), _F(0.67), truncation_convention="legacy_fixed_c"))) > 1e-2
    for cv in (0.2, 3.0, 10.0):
        for kv in (0.0, 0.05, 1.0, 10.0, 50.0, 100.0, 500.0):
            _AC(float(_unfw_jet3(_F(-kv), _F(cv), _ONE, _ONE)[0]), float(_unfw_jet3(_F(kv), _F(cv), _ONE, _ONE)[0]), rtol=1e-15, atol=1e-15)
    for cv in (0.1, 1.0, 5.0, 20.0):
        for sgn in (1.0, -1.0):
            ji, jo = [float(v) for v in _unfw_jet3(_F(sgn * (400.0 - 4e-4)), _F(cv), _F(0.25), _ONE)], [float(v) for v in _unfw_jet3(_F(sgn * (400.0 + 4e-4)), _F(cv), _F(0.25), _ONE)]
            assert all(math.isfinite(v) for v in ji + jo)
            _mid_cont(ji, jo, sgn * 4e-4, (1e-11, 1e-9, 1e-7), (1e-15, 1e-14, 1e-13))

# 9. u_exp 3D FT quadrature, analytic limits, symmetry, splice & extreme AD
def test_u_exp_quadrature_limits_symmetry_splice_and_extreme_ad():
    """u_exp (rocher1d & legacy) vs. 3D FT quad, exact jet3, symmetry, splices & |x|=1e300."""
    for kv in (0.01, 0.1, 0.5, 1.5, 5.0, 20.0):
        x = 5.2 * 0.25 * kv
        qr = _quad(lambda u, xv=x: math.exp(-u) * _sinc(xv * u), 0.0, 45.0) if x < 1.0 else (_quad(lambda u, xv=x: math.exp(-u) * _sinc(xv * u), 0.0, 1.0, limit=200) + _quad(lambda u, xv=x: math.exp(-u) / (xv * u), 1.0, 45.0, weight="sin", wvar=x))
        ql = _quad(lambda u, xv=x: 0.5 * u * u * math.exp(-u) * _sinc(xv * u), 0.0, 45.0) if x < 1.0 else _quad(lambda u, xv=x: 0.5 * u * math.exp(-u) / xv, 0.0, 45.0, weight="sin", wvar=x)
        _AC(float(_uexp_j(_F(kv), _F(0.25), _F(5.2), exp_convention="rocher1d")), qr, rtol=1e-12, atol=1e-14)
        _AC(float(_uexp_j(_F(kv), _F(0.25), _F(5.2), exp_convention="legacy_density3d")), ql, rtol=1e-12, atol=1e-14)
    j0r, j0l = [float(v) for v in _uexp_jet3(_F(0.0), _ONE, _ONE, ec="rocher1d")], [float(v) for v in _uexp_jet3(_F(0.0), _ONE, _ONE, ec="legacy_density3d")]
    assert j0r[0] == j0l[0] == 1.0 and j0r[1] == j0r[3] == j0l[1] == j0l[3] == 0.0
    _AC([j0r[2], j0l[2]], [-2.0 / 3.0, -4.0], rtol=1e-14, atol=1e-15), _AC([float(_uexp_j(_ONE, _ONE, _ONE, exp_convention="rocher1d")), float(_uexp_j(_ONE, _ONE, _ONE, exp_convention="legacy_density3d"))], [0.25 * math.pi, 0.25], rtol=1e-15)
    xsm, xsym = np.array([1e-4, 1e-3, 1e-2, 0.05]), np.array([0.0, 1e-8, 0.05, 0.1, 0.5, 1.0, 5.0, 1e10, 1e200, 1e300])
    assert np.all(np.abs((np.asarray(_uexp_j(jnp.asarray(xsm), _ONE, _ONE, exp_convention="rocher1d")) - 1.0) - (-xsm**2 / 3.0 + xsm**4 / 5.0)) <= 1.05 * xsm**6 / 7.0 + 1e-15)
    assert np.all(np.abs((np.asarray(_uexp_j(jnp.asarray(xsm), _ONE, _ONE, exp_convention="legacy_density3d")) - 1.0) - (-2.0 * xsm**2 + 3.0 * xsm**4)) <= 1.05 * 4.0 * xsm**6 + 1e-15)
    for conv in ("rocher1d", "legacy_density3d"):
        npt.assert_array_equal(np.asarray(_uexp_j(jnp.asarray(-xsym), _ONE, _ONE, exp_convention=conv)), np.asarray(_uexp_j(jnp.asarray(xsym), _ONE, _ONE, exp_convention=conv)))
    _er = lambda x: (lambda f0, d: (lambda f1: (lambda f2: (f0, f1, f2, ((6.0 * x * x - 2.0) / d**3 - 3.0 * f2) / x))((-2.0 * x / d**2 - 2.0 * f1) / x))((1.0 / d - f0) / x))(math.atan(x) / x, 1.0 + x * x)  # noqa: E731
    _el = lambda x: (lambda d: (1.0 / d**2, -4.0 * x / d**3, 4.0 * (5.0 * x * x - 1.0) / d**4, 24.0 * x * (3.0 - 5.0 * x * x) / d**5))(1.0 + x * x)  # noqa: E731
    for sp in (0.1, 1.0):
        for sgn in (1.0, -1.0):
            for dl in (-1e-7, 0.0, 1e-7):
                for g, w, rt in zip([float(v) for v in _uexp_jet3(_F(sgn * (sp + dl)), _ONE, _ONE, ec="rocher1d")], _er(sgn * (sp + dl)), (1e-14, 1e-13, 1e-11, 1e-10)):
                    _AC(g, w, rtol=rt, atol=1e-13)
            ji, jo = [float(v) for v in _uexp_jet3(_F(sgn * (sp - 1e-7)), _ONE, _ONE, ec="rocher1d")], [float(v) for v in _uexp_jet3(_F(sgn * (sp + 1e-7)), _ONE, _ONE, ec="rocher1d")]
            _mid_cont(ji, jo, sgn * 1e-7, (1e-14, 1e-13, 1e-12), (1e-15, 1e-14, 1e-13)), _AC(ji[3], jo[3], rtol=1e-5, atol=1e-6)
    for sgn in (1.0, -1.0):
        for dl in (-1e-7, 0.0, 1e-7):
            _AC([float(v) for v in _uexp_jet3(_F(sgn * (1.0 + dl)), _ONE, _ONE, ec="legacy_density3d")], _el(sgn * (1.0 + dl)), rtol=1e-13, atol=1e-14)
    for conv in ("rocher1d", "legacy_density3d"):
        for xv in (1e100, 1e155, 1e200, 1e300, -1e300):
            vs = [float(v) for v in _uexp_jet3(_F(xv), _ONE, _ONE, ec=conv)]
            assert all(math.isfinite(v) for v in vs) and (not (conv == "rocher1d" and abs(xv) == 1e300) or np.isclose(vs[0], 0.5 * math.pi / abs(xv), rtol=1e-14, atol=0.0))

# 10. Physical scaling laws & strict little-h invariance
def test_physical_scaling_and_little_h_invariance(camb_grid_mnu, camb_grid_mnu_h):
    """b_h/sigma/r_delta scaling laws + exact little-h invariance across structure & profiles."""
    gp, gh, h = camb_grid_mnu, camb_grid_mnu_h, float(camb_grid_mnu.h)
    bh, sig = np.asarray(_tk_j(jnp.linspace(1.0, 6.0, 50), delta_h=200.0, delta_wrt="mean")), np.asarray(_sig_j(jnp.geomspace(0.3, 25.0, 20), gp))
    assert np.all(np.diff(bh) > 0.0) and bh[-1] > 10.0 and 0.0 < float(_tk_j(_F(0.5), delta_h=200.0, delta_wrt="mean")) < 1.0
    assert np.all(sig > 0.0) and np.all(np.diff(sig, axis=0) < 0.0) and np.all(np.diff(sig, axis=1) < 0.0)
    r200, r500, mr = np.asarray(r_delta(gp, 200.0)), np.asarray(r_delta(gp, 500.0)), (np.asarray(gp.Mh) / float(gp.Mh[0])) ** (1.0 / 3.0)
    rlp, rlh = np.asarray(lagrangian_radius(gp)), np.asarray(lagrangian_radius(gh))
    _AC(r200 / r200[0:1], np.broadcast_to(mr[:, None], r200.shape), rtol=1e-14, atol=0.0), _AC(r500 / r200, (200.0 / 500.0) ** (1.0 / 3.0), rtol=1e-14)
    _AC(rlp / rlp[0], mr, rtol=1e-14), _AC(rlh, rlp * h, rtol=1e-13, atol=0.0), _AC(np.asarray(_sig_j(jnp.asarray(rlh), gh)), np.asarray(_sig_j(jnp.asarray(rlp), gp)), rtol=1e-12, atol=0.0)
    sts = {}
    for hc, wrt, umc in (("canonical", "mean", False), ("canonical", "crit", True), ("legacy_dopplercib", "mean", False)):
        if hc == "legacy_dopplercib":
            with pytest.warns(UserWarning, match="legacy_dopplercib"):
                sp, sh = compute_halo_structure(gp, delta_h=200.0, delta_wrt=wrt, use_mean_concentration=umc, halo_convention=hc), compute_halo_structure(gh, delta_h=200.0, delta_wrt=wrt, use_mean_concentration=umc, halo_convention=hc)
        else:
            sp, sh = _hs_j(gp, delta_h=200.0, delta_wrt=wrt, use_mean_concentration=umc, halo_convention=hc), _hs_j(gh, delta_h=200.0, delta_wrt=wrt, use_mean_concentration=umc, halo_convention=hc)
        if wrt == "mean" and not umc:
            sts[hc] = (sp, sh)
        _AC(np.asarray(sh.r_delta), np.asarray(sp.r_delta) * h, rtol=1e-13), _AC(np.asarray(sh.r_s), np.asarray(sp.r_s) * h, rtol=1e-12)
        for attr in ("nu", "c", "b_h"):
            _AC(np.asarray(getattr(sh, attr)), np.asarray(getattr(sp, attr)), rtol=1e-12)
    kp3, kh3 = gp.k[:, None, None], gh.k[:, None, None]
    for hc, tc, ec in (("canonical", "fixed_rvir", "rocher1d"), ("legacy_dopplercib", "legacy_fixed_c", "legacy_density3d")):
        sp, sh = sts[hc]
        for lv in (1.0, _EP["lambda_NFW"]):
            _AC(np.asarray(_unfw_j(kh3, sh.c, sh.r_s, lv, truncation_convention=tc)), np.asarray(_unfw_j(kp3, sp.c, sp.r_s, lv, truncation_convention=tc)), rtol=1e-11, atol=1e-13)
        _AC(np.asarray(_uexp_j(kh3, sh.r_s, _EP["tau_exp"], exp_convention=ec)), np.asarray(_uexp_j(kp3, sp.r_s, _EP["tau_exp"], exp_convention=ec)), rtol=1e-12, atol=1e-14)
        _AC(np.asarray(_umix_j(kh3, sh.c, sh.r_s, _EP["f_exp"], _EP["tau_exp"], _EP["lambda_NFW"], tc=tc, ec=ec)), np.asarray(_umix_j(kp3, sp.c, sp.r_s, _EP["f_exp"], _EP["tau_exp"], _EP["lambda_NFW"], tc=tc, ec=ec)), rtol=1e-12, atol=1e-14)

# 11. 1st/2nd-order AD (grad & Hessian) vs. central FD
def test_grad_and_hessian_profiles_tophat_and_tinker_vs_fd(synthetic_grid):
    """jax.grad & jax.hessian match central FD for profiles, evaluate_profile, tophat & tinker10."""
    for th in ([0.08, 6.0, 0.25, 1.0], [0.22, 6.0, 0.25, 0.8], [0.35, 6.0, 0.25, 0.8], [4.5, 8.5, 0.18, 0.35]):
        _check_vgh(_unfw_vgh, np.array(th, dtype=np.float64))
    _check_vgh(_uexp_vgh, np.array([1.7, 0.22, 5.2], dtype=np.float64)), _check_vgh(_umix_vgh, np.array([1.2, 7.5, 0.20, *_ETH], dtype=np.float64)), _check_vgh(_tk_vgh, np.array([1.8, 0.45], dtype=np.float64))
    st, wt = _hs_j(synthetic_grid), jnp.asarray(np.random.default_rng(42).uniform(0.5, 1.5, size=(synthetic_grid.Nk, synthetic_grid.NMh, synthetic_grid.Nz)))
    ev_vgh = _vgh(lambda v: jnp.mean(wt * evaluate_profile("mixed", synthetic_grid, st, {"f_exp": v[0], "tau_exp": v[1], "lambda_NFW": v[2]}) ** 2))
    assert np.all(np.abs(np.asarray(ev_vgh(jnp.array(_ETH, dtype=jnp.float64))[1])) > 0.0)
    _check_vgh(ev_vgh, np.array(_ETH, dtype=np.float64)), _AC([float(v) for v in _th_jet3(_F(0.0))[1:3]], [0.0, -0.2], rtol=1e-14, atol=1e-15)
    for xv in (0.15, 0.85, 1.15, 2.5, 12.0):
        _, g1, g2, _ = _th_jet3(_F(xv))
        _AC(float(g1), _fd1(lambda t: float(_th_jet3(_F(t))[0]), xv), rtol=1e-7, atol=1e-10), _AC(float(g2), _fd1(lambda t: float(_th_jet3(_F(t))[1]), xv), rtol=1e-6, atol=1e-9)

# 12. Phase-2 pytree grad of compute_halo_structure & sigma_R NaN / zero-P(k)
def test_phase2_grad_structure_and_sigma_R_nan_zero_pk(synthetic_grid):
    """Full CosmologyGrid pytree grad vs. FD + sigma_R NaN propagation & zero-pk grad."""
    g, _rep = synthetic_grid, lambda gg, pk, rc: gg.with_overrides(pk_grid=pk, pk_cb_grid=pk, rho_crit=rc)  # noqa: E731
    vg = jax.jit(jax.value_and_grad(lambda gg: (lambda st: jnp.mean(st.r_delta) + jnp.mean(st.c) + jnp.mean(st.r_s) + jnp.mean(st.nu) + jnp.mean(st.b_h) + jnp.mean(evaluate_profile("mixed", gg, st, _EP) ** 2))(compute_halo_structure(gg, delta_h=200.0, delta_wrt="crit"))))
    _, gg = vg(g)
    gpk, grho, pk0 = np.asarray(gg.pk_cb_grid), np.asarray(gg.rho_crit), np.asarray(g.pk_grid)
    assert isinstance(gg, CosmologyGrid) and all(jnp.all(jnp.isfinite(lf)) for lf in jax.tree_util.tree_leaves(gg))
    assert all(float(np.linalg.norm(np.asarray(a))) > 0.0 for a in (gpk, grho, gg.mean_cb_density0, gg.Ocb_z))
    _AC(grho, _fd(lambda r: float(vg(_rep(g, g.pk_grid, jnp.asarray(r)))[0]), np.asarray(g.rho_crit)), rtol=1e-7, atol=1e-12)
    dr = np.random.default_rng(123).normal(size=pk0.shape) * np.maximum(np.abs(pk0), 1.0)
    _AC(float(np.sum(gpk * dr)), _fd1(lambda a: float(vg(_rep(g, jnp.asarray(pk0 + a * dr), g.rho_crit))[0]), 0.0, 1e-7), rtol=1e-7, atol=1e-12)
    for ik, iz, ep, rt in ((0, 0, 1e-3, 1e-4), (5, 0, 1e-4, 1e-6), (10, 5, 1e-4, 1e-6), (14, 10, 1e-4, 1e-6)):
        step, pkp, pkm = ep * max(abs(float(pk0[ik, iz])), 1.0), pk0.copy(), pk0.copy()
        pkp[ik, iz], pkm[ik, iz] = pkp[ik, iz] + step, pkm[ik, iz] - step
        _AC(gpk[ik, iz], (float(vg(_rep(g, jnp.asarray(pkp), g.rho_crit))[0]) - float(vg(_rep(g, jnp.asarray(pkm), g.rho_crit))[0])) / (2.0 * step), rtol=rt, atol=1e-12)
    rad, pkz = lagrangian_radius(g), jnp.zeros_like(g.pk_grid)
    sn = np.asarray(_sig_j(rad, _rep(g, g.pk_grid.at[3, 1].set(jnp.nan), g.rho_crit)))
    assert np.all(np.isnan(sn[:, 1])) and np.all(np.isfinite(sn[:, 0]))
    npt.assert_array_equal(np.asarray(_sig_j(rad, _rep(g, pkz, g.rho_crit))), 0.0)
    gp0, gr0 = jax.jit(jax.grad(lambda pk, r: jnp.sum(sigma_R(r, _rep(g, pk, g.rho_crit))), argnums=(0, 1)))(pkz, rad)
    assert jnp.all(jnp.isfinite(gp0)) and jnp.all(gp0 == 0.0) and jnp.all(jnp.isfinite(gr0)) and jnp.all(gr0 == 0.0)

# 13. Cancellation-free u_nfw asymptotics, tiny c, inf & boundary NaN probes
def test_u_nfw_cancellation_free_asymptotics_and_boundaries():
    """Small-c/large-q cancellation, IBP asymptotics, tiny c, inf & boundary finiteness."""
    for qv, cv, dk, dc in ((600.0, 1e-3, 1e-3, 1e-9), (1e6, 1e-6, 1.0, 1e-12)):
        nr, dr = _quad(lambda t, c=cv, q=cv * qv: (t / (1.0 + c * t) ** 2) * _sinc(q * t), 0.0, 1.0), _quad(lambda t, c=cv: t / (1.0 + c * t) ** 2, 0.0, 1.0)
        uv, gk, g2k, g3k = (float(v) for v in _unfw_jet3(_F(qv), _F(cv), _ONE, _ONE))
        gc = float(_unfw_vgh(jnp.array([qv, cv, 1.0, 1.0], dtype=jnp.float64))[1][1])
        assert all(math.isfinite(v) for v in (uv, gk, gc, g2k, g3k))
        _AC(uv, nr / dr, rtol=1e-13, atol=1e-15), _AC(gk, _fd1(lambda t, c=cv: float(_unfw_jet3(_F(t), _F(c), _ONE, _ONE)[0]), qv, dk), rtol=1e-7, atol=1e-14), _AC(gc, _fd1(lambda t, q=qv: float(_unfw_jet3(_F(q), _F(t), _ONE, _ONE)[0]), cv, dc), rtol=1e-7, atol=1e-10)
    for qv, cv, rtv, rtg in ((1e6, 5.0, 1e-10, 1e-4), (1e16, 5.0, 1e-14, 1e-13)):
        mc, cq = math.log1p(cv) - cv / (1.0 + cv), cv * qv
        uref = ((2.0 * math.sin(0.5 * cq) ** 2 + (cv * (2.0 + cv) / (1.0 + cv) ** 2) * math.cos(cq)) / qv**2 - 2.0 * math.sin(cq) / ((1.0 + cv) ** 3 * qv**3)) / mc
        uv, gk, g2k, g3k = (float(v) for v in _unfw_jet3(_F(qv), _F(cv), _ONE, _ONE))
        assert all(math.isfinite(v) for v in (uv, gk, float(_unfw_vgh(jnp.array([qv, cv, 1.0, 1.0], dtype=jnp.float64))[1][1]), g2k, g3k))
        _AC(uv, uref, rtol=rtv, atol=0.0), _AC(gk, (cv / ((1.0 + cv) ** 2 * mc * qv * qv)) * math.sin(cq), rtol=rtg, atol=0.0)
    assert [float(v) for v in _unfw_jet3(_F(0.0), _F(1e-200), _ONE, _ONE)] == [1.0, 0.0, 0.0, 0.0]
    assert all([float(v) for v in _unfw_jet3(_F(ki), _F(5.0), _ONE, _ONE)] == [0.0, 0.0, 0.0, 0.0] for ki in (math.inf, -math.inf))
    assert all(all(jnp.isfinite(v) for v in _th_jet3(_F(rk))[:3]) for rk in (0.0, 1e-15, 1e-10, 1e-6, 1.0 - 1e-12, 1.0, 1.0 + 1e-12, 1e4))
    assert all(jnp.isfinite(v) and jnp.all(jnp.isfinite(g)) and jnp.all(jnp.isfinite(h)) for th in ((0.0, 5.0, 0.2, 1.0), (0.0, 0.1, 0.2, 1.0), (0.0, 100.0, 0.2, 1.0), (1e-10, 0.1, 1.0, 1.0), (1e-10, 5.0, 1.0, 1.0), (1e-10, 100.0, 1.0, 1.0), (5.0, 0.1, 1.0, 1.0), (0.005, 100.0, 1.0, 1.0), (1e3, 0.1, 1.0, 1.0), (1e3, 5.0, 1.0, 1.0), (1e3, 100.0, 1.0, 1.0), (1e3, 10.0, 0.2, 0.08534324)) for v, g, h in (_unfw_vgh(jnp.array(th, dtype=jnp.float64)),))
    assert all(jnp.isfinite(v) and jnp.all(jnp.isfinite(g)) for fv in (0.0, 1.0) for kv, cv in ((0.0, 5.0), (1e-10, 0.1), (1e-10, 100.0), (1.0, 5.0), (1e3, 0.1), (1e3, 100.0)) for v, g, _ in (_umix_vgh(jnp.array([kv, cv, 1.0, fv, 5.2, 0.3], dtype=jnp.float64)),))
    assert all(jnp.isfinite(v) and jnp.all(jnp.isfinite(g)) for kv in (0.0, 1e-10, 1e3) for v, g, _ in (_uexp_vgh(jnp.array([kv, 1.0, 5.2], dtype=jnp.float64)),))

# 14. Extreme k AD, B1 exact endpoint regression & k=+/-inf strictly zero VJP
def test_profile_extreme_ad_b1_endpoints_and_inf_vjp():
    """Extreme k jet3, exact f_exp in {0,1} fwd/rev AD (both signs) & strictly zero k=+/-inf VJPs."""
    five, t52, l03 = _F(5.0), _F(5.2), _F(0.3)
    for conv in ("rocher1d", "legacy_density3d"):
        for kv in (1e110, 1e155, 1e300, math.inf, -math.inf):
            vs = [float(v) for v in _uexp_jet3(_F(kv), _ONE, t52, ec=conv)]
            assert all(math.isfinite(v) for v in vs) and (not math.isinf(kv) or vs == [0.0, 0.0, 0.0, 0.0])
    for kv in (1e110, 1e155, math.inf):
        m0, g1, _, g2, g3 = (float(v) for v in _umix_jet3(_F(kv), five, _ONE, _F(_EP["f_exp"]), _F(_EP["tau_exp"]), _F(_EP["lambda_NFW"])))
        assert all(math.isfinite(v) for v in (m0, g1, g2, g3)) and (not math.isinf(kv) or [m0, g1, g2, g3] == [0.0, 0.0, 0.0, 0.0])
    for fv in (0.0, 1.0):
        for kv in (1e160, math.inf):
            vs = [float(v) for v in _umix_jet3(_F(kv), five, _ONE, _F(fv), t52, l03)]
            assert all(math.isfinite(v) for v in vs) and ((vs[0] == 0.0) if math.isinf(kv) else (abs(vs[0]) <= 1e-300 if fv == 0.0 else np.isclose(vs[0], 0.5 * math.pi / (5.2 * kv), rtol=1e-14, atol=0.0)))
    for tc, ec in (("fixed_rvir", "rocher1d"), ("legacy_fixed_c", "legacy_density3d")):
        signs = set()
        for kv, cv, rsv, tv, lv in ((0.8, 7.5, 0.25, 6.14, 0.67), (1.5, 8.0, 0.25, 0.25, 0.2), (12.0, 5.0, 0.20, 1.2, 0.5), (0.15, 6.0, 0.25, 5.2, 0.35)):
            kj, cj, rsj, tj, lj = (_F(x) for x in (kv, cv, rsv, tv, lv))
            un, (_, _, _, dul), (ue, (_, _, dut)) = *_unfw_vg(kj, cj, rsj, lj, tc=tc), _uexp_vg(kj, rsj, tj, ec=ec)
            df = float(ue) - float(un)
            assert abs(df) > 1e-3
            signs.add(1 if df > 0.0 else -1)
            for fv in (0.0, 1.0):
                vm, gr, gf = _umix_rf(kj, cj, rsj, _F(fv), tj, lj, tc=tc, ec=ec)
                gr, gf, (act, inact, ref) = np.asarray(gr), np.asarray(gf), ((2, 1, float(dul)) if fv == 0.0 else (1, 2, float(dut)))
                _AC(float(vm), float(un if fv == 0.0 else ue), rtol=1e-15, atol=1e-15), _AC([gr[0], gf[0]], df, rtol=1e-14, atol=1e-14), _AC([gr[act], gf[act]], ref, rtol=1e-14, atol=1e-15)
                assert all(math.copysign(1.0, d) == math.copysign(1.0, df) for d in (gr[0], gf[0])) and gr[inact] == 0.0 and gf[inact] == 0.0
        assert signs == {-1, 1}
    cj, rsj, lj, tj = _F(6.5), _F(0.22), _F(0.67), _F(6.14)
    for ki in (math.inf, -math.inf):
        kj = _F(ki)
        assert all(float(v) == 0.0 and all(float(g) == 0.0 for g in gs) for tc in ("fixed_rvir", "legacy_fixed_c") for v, gs in (_unfw_vg(kj, cj, rsj, lj, tc=tc),))
        assert all(float(v) == 0.0 and all(float(g) == 0.0 for g in gs) for ec in ("rocher1d", "legacy_density3d") for v, gs in (_uexp_vg(kj, rsj, tj, ec=ec),))
        assert all(float(v) == 0.0 and np.all(np.asarray(gr) == 0.0) and np.all(np.asarray(gf) == 0.0) for tc, ec in (("fixed_rvir", "rocher1d"), ("legacy_fixed_c", "legacy_density3d")) for fv in (0.0, 0.58, 1.0) for v, gr, gf in (_umix_rf(kj, cj, rsj, _F(fv), tj, lj, tc=tc, ec=ec),))
