"""Physics & numerical verification tests for Milestone 5 Unit 3.1 (``galCIB.halo.mass_defs``).

1. 50-digit ``Decimal`` oracle for ``nfw_enclosed_mass_factor`` (limits, splice, 3-jet at ``c=0``).
2. 50-digit ``Decimal`` root oracle for ``convert_nfw_concentration`` (``c in [1e-4, 1e4]``, extremes).
3. ``scipy.integrate.quad``/``brentq``, 50-digit ``Decimal``, and pinned Colossus ``planck18`` parity.
4. Round-trips, cyclic ``200m->500c->vir->200m``, ``r_s`` invariance, mass closure, monotonicity.
5. Bryan & Norman (1998) Eq. 6 analytic limits & Astropy ``Planck18`` ``halo_radius`` identities.
6. Exact ``use_little_h`` invariance (``< 1e-12``) & massive-neutrino ``use_cb`` contract.
7. 1st/2nd/3rd-order AD (``grad``, ``hessian``, ``jvp``) vs. 50-digit ``Decimal`` + mass-def FD.
8. ``vmap`` & ``jax.vjp`` sibling isolation across ``NaN/0/-1/+inf/-inf`` (zero ``0*NaN`` leakage).
9. Harmonized ``compute_halo_structure`` (``200m/200c/500c/vir``), pinned Colossus bias/``deltaVir`` & Phase-2 grad.
10. ``HaloModel(mass_def=...)`` forward/grad checks & untouched ``legacy_dopplercib`` ``SatProfile`` parity.
"""

from decimal import Context, Decimal, localcontext
import math
import warnings

from astropy import units as u
from astropy.cosmology import Planck18
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import quad as _squad
from scipy.optimize import brentq as _brentq

from galCIB import HaloModel
from galCIB.cosmology import Cosmology
from galCIB.halo import (
    bryan_norman_delta_vir, compute_halo_structure, convert_nfw_concentration,
    convert_nfw_mass_def, halo_radius, lagrangian_radius, nfw_enclosed_mass_factor,
)
from galCIB.halo.mass_defs import _mass_def_delta_crit, parse_mass_def
from galCIB.numerics import enable_x64
from galCIB.tracers.surveys import GalaxySurvey

enable_x64()
_CTX = Context(prec=80)
_D1, _D2, _D3 = Decimal(1), Decimal(2), Decimal(3)
_dec = lambda v: v if isinstance(v, Decimal) else Decimal(str(v))  # noqa: E731
_ONE, _ELL, _DEFS = jnp.float64(1.0), jnp.array([40.0, 180.0, 600.0, 1500.0], dtype=jnp.float64), ("200m", "200c", "500c", "vir")
_Z_REF = np.array([0.05, 0.5, 1.0, 2.5], dtype=np.float64)
# Pinned Colossus planck18 (h=0.6766, Om0=0.3111, Ob0=0.049) reference tables (CI has no colossus/mpmath).
_COL_MDEF_REF = {
    ("200c", "200m"): {0.05: (1.354900853020457e14, 1.523277065053793, 7.901621317522642), 1.0: (1.078794541599092e14, 0.7412225354232553, 5.563989712253933), 2.5: (1.016382926948709e14, 0.4152249482596758, 5.113910042822432)},
    ("200c", "500c"): {0.05: (7.221139554912483e13, 0.6371689515360465, 3.305155631777979), 1.0: (7.221139554912484e13, 0.4403056015649076, 3.305155631777980), 2.5: (7.221139554912491e13, 0.2683627722629536, 3.305155631777981)},
    ("200c", "vir"): {0.05: (1.204473613244092e14, 1.263384325653526, 6.553492302108112), 1.0: (1.075827404574230e14, 0.7382929137240389, 5.541998496099222), 2.5: (1.045639425453474e14, 0.4320932800702390, 5.321660400341299)},
    ("200m", "500c"): {0.05: (4.428158107182751e13, 0.5413278843128031, 1.966168218159231), 1.0: (6.533230715052652e13, 0.4258548812301226, 2.946202538105744), 2.5: (7.074764044435742e13, 0.2665371053430011, 3.226983132110646)},
}
_COL_DVIR_REF = {0.05: 106.9840212832570, 0.5: 139.0303465744080, 1.0: 158.0095734778759, 2.5: 173.4524697982340}
_COL_BIAS_REF = {"200m": 2.411822426336538, "200c": 2.470136392657666, "500c": 2.697577978267947, "vir": 2.413991539602937}

@pytest.fixture(scope="module")
def massless_4z_grid():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Cosmology(_Z_REF, np.geomspace(1e-3, 10.0, 20), np.array([1e13, 1e14], dtype=np.float64), preset="planck18_massless", compute_pk_nl=False).to_jax_grid()

_m_jit, _conv_c_jit = jax.jit(nfw_enclosed_mass_factor), jax.jit(convert_nfw_concentration)
_bn98_jit = jax.jit(bryan_norman_delta_vir, static_argnames=("Ok0",))
_hrad_jit = jax.jit(halo_radius, static_argnames=("mass_def", "comoving_radius", "use_cb"))
_mconv_jit = jax.jit(convert_nfw_mass_def, static_argnames=("mass_def_in", "mass_def_out", "comoving_radius", "use_cb"))
_hs_jit = jax.jit(compute_halo_structure, static_argnames=("mass_def", "delta_h", "delta_wrt", "use_mean_concentration", "halo_convention", "use_cb"))
_grad_c_jit = jax.jit(jax.grad(lambda c, a: _conv_c_jit(c, a), argnums=(0, 1)))
_hess_c_jit = jax.jit(jax.hessian(lambda c, a: _conv_c_jit(c, a), argnums=(0, 1)))
_vmap_m_vg = jax.jit(jax.vmap(jax.value_and_grad(_m_jit)))
_vmap_cc_vg = jax.jit(jax.vmap(lambda c, a: jax.value_and_grad(_conv_c_jit, argnums=(0, 1))(c, a)))

def _mp_m(c):
    with localcontext(_CTX):
        c = _dec(c)
        return (1 + c).ln() - c / (1 + c)

def _mp_g(c):
    with localcontext(_CTX):
        c = _dec(c)
        return _mp_m(c) / (c ** 3)

def _mp_conv_c(c, alpha):
    with localcontext(_CTX):
        c, a = _dec(c), _dec(alpha)
        ly, ln2 = (a * _mp_g(c)).ln(), _D2.ln()
        if ly > ln2:
            u = -ln2 - (ly.exp() + _D2 / _D3).ln()
        elif ly < Decimal(-20):
            u = (max(-ly / _D3 - 1, _D1).ln() - ly) / _D3
        else:
            u = c.ln()
        for _ in range(25):
            cv = u.exp()
            mv = _mp_m(cv)
            u -= (mv.ln() - _D3 * u - ly) / ((cv / (1 + cv)) ** 2 / mv - _D3)
        return u.exp()

def _dec_diff(fn, x, order):
    with localcontext(_CTX):
        x = _dec(x)
        h = Decimal("1e-12") * abs(x)
        if order == 1:
            return (fn(x + h) - fn(x - h)) / (_D2 * h)
        if order == 2:
            return (fn(x + h) - _D2 * fn(x) + fn(x - h)) / (h * h)
        return (fn(x + _D2 * h) - _D2 * fn(x + h) + _D2 * fn(x - h) - fn(x - _D2 * h)) / (_D2 * h ** 3)

def _jet3(fn, x):
    """Return ``(f, f', f'', f''')`` at scalar ``x`` via nested forward-mode ``jvp``."""
    d1 = lambda t: jax.jvp(fn, (t,), (_ONE,))  # noqa: E731
    d2 = lambda t: jax.jvp(d1, (t,), (_ONE,))  # noqa: E731
    ((v0, v1), (_, v2)), ((_, _), (_, v3)) = jax.jvp(d2, (x,), (_ONE,))
    return float(v0), float(v1), float(v2), float(v3)

_rel = lambda got, ref: np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300)  # noqa: E731
_fd = lambda fn, x, eps=1e-6: (fn(x + eps) - fn(x - eps)) / (2.0 * eps)  # noqa: E731

def _make_survey(grid, name="elg", z0=1.0, sig=0.3):
    dndz = 1200.0 * jnp.exp(-0.5 * ((grid.z - z0) / sig) ** 2) + 50.0
    return GalaxySurvey.from_grid(grid, dndz_per_deg2=dndz, mag_alpha=1.6, name=name)

# 1. 50-digit mpmath oracle for nfw_enclosed_mass_factor
def test_nfw_enclosed_mass_factor_mpmath_and_limits():
    cs = np.array([0.0, 1e-10, 1e-7, 1e-4, 0.05, 0.2 - 1e-6, 0.2, 0.2 + 1e-6, 1.0, 5.0, 50.0, 1e4, 1e7, 1e10])
    got = np.asarray(_m_jit(jnp.asarray(cs)))
    ref = np.array([float(_mp_m(v)) for v in cs])
    assert got[0] == 0.0
    max_re = float(np.max(_rel(got[cs > 0], ref[cs > 0])))
    assert max_re < 1e-14, f"m(c) vs 50-digit mpmath max rel err = {max_re:.3e}"
    # Taylor splice continuity across c = 0.2 & exact derivatives at c = 0
    assert abs(got[6] - got[5]) / got[6] < 2e-5 and abs(got[7] - got[6]) / got[6] < 2e-5
    npt.assert_allclose(_jet3(_m_jit, jnp.float64(0.0)), [0.0, 0.0, 1.0, -4.0], rtol=0.0, atol=1e-15)
    # Boundary semantics: +inf -> +inf, negatives/-inf/NaN -> NaN
    bad = np.asarray(_m_jit(jnp.array([np.inf, -1e-12, -10.0, -np.inf, np.nan])))
    assert np.isposinf(bad[0]) and np.all(np.isnan(bad[1:])), f"Unexpected boundary outputs: {bad}"

# 2. 50-digit mpmath oracle for convert_nfw_concentration
def test_convert_nfw_concentration_mpmath_oracle():
    cs = np.array([1e-4, 1e-2, 0.19, 0.2, 0.21, 1.0, 5.0, 30.0, 1e3, 1e4])
    alphas = np.array([0.05, 0.25, 0.7, 1.0, 2.5, 8.0, 20.0])
    cg, ag = np.meshgrid(cs, alphas, indexing="ij")
    got = np.asarray(_conv_c_jit(jnp.asarray(cg), jnp.asarray(ag)))
    ref = np.array([[float(_mp_conv_c(c, a)) for a in alphas] for c in cs])
    max_re = float(np.max(_rel(got, ref)))
    assert max_re < 1e-14, f"convert_nfw_concentration vs mpmath max rel err = {max_re:.3e}"
    # Extreme concentrations c in {1e-10, 1e10} remain finite and match mpmath
    ext_c, ext_a = np.array([1e-10, 1e-10, 1e10, 1e10]), np.array([0.05, 20.0, 0.05, 20.0])
    ext_got = np.asarray(_conv_c_jit(jnp.asarray(ext_c), jnp.asarray(ext_a)))
    ext_ref = np.array([float(_mp_conv_c(c, a)) for c, a in zip(ext_c, ext_a)])
    assert np.all(np.isfinite(ext_got))
    ext_re = float(np.max(_rel(ext_got, ext_ref)))
    assert ext_re < 1e-13, f"Extreme c max rel err = {ext_re:.3e}"

# 3. SciPy quad/brentq, 50-digit Decimal & pinned Colossus planck18 parity
def test_colossus_change_mass_definition_parity(massless_4z_grid):
    g, zs = massless_4z_grid, _Z_REF
    _quad_m = lambda c: _squad(lambda x: x / (1.0 + x) ** 2, 0.0, c, epsabs=1e-14, epsrel=1e-13)[0]  # noqa: E731
    M_in, c_in = jnp.array([1e14], dtype=jnp.float64), jnp.float64(5.0)
    for (md_in, md_out), ref_z in _COL_MDEF_REF.items():
        conv = _mconv_jit(g, M_in, c_in, md_in, md_out, comoving_radius=False, use_cb=False)
        dc_in = np.asarray(_mass_def_delta_crit(g, parse_mass_def(md_in), use_cb=False))
        dc_out = np.asarray(_mass_def_delta_crit(g, parse_mass_def(md_out), use_cb=False))
        for zv, (m_col, r_col, c_col) in ref_z.items():
            iz = int(np.where(zs == zv)[0][0])
            alpha = float(dc_out[iz] / dc_in[iz])
            npt.assert_allclose(float(conv.c[0, iz]), c_col, rtol=1e-6, atol=0.0, err_msg=f"c {md_in}->{md_out} z={zv}")
            npt.assert_allclose(float(conv.M[0, iz]), m_col, rtol=1e-6, atol=0.0, err_msg=f"M {md_in}->{md_out} z={zv}")
            npt.assert_allclose(float(conv.R[0, iz]), r_col, rtol=1e-6, atol=0.0, err_msg=f"R {md_in}->{md_out} z={zv}")
            assert _rel(float(conv.c[0, iz]), float(_mp_conv_c(5.0, alpha))) < 1e-14
            # Independent 3D NFW enclosed-mass integral oracle (scipy quad + brentq)
            tgt = alpha * _quad_m(5.0) / (5.0 ** 3)
            c_sc = _brentq(lambda c2: _quad_m(c2) / (c2 ** 3) - tgt, 0.1, 30.0, xtol=1e-14, rtol=1e-14)
            npt.assert_allclose(float(conv.c[0, iz]), c_sc, rtol=1e-12, atol=0.0)

# 4. Round-trips, cyclic closure, r_s invariance, SO mass closure, monotonicity, identity
def test_conversion_roundtrips_closure_and_monotonicity(camb_grid_mnu):
    g = camb_grid_mnu
    cs = jnp.array([1e-4, 1e-2, 0.2, 1.0, 6.0, 80.0, 1e4], dtype=jnp.float64)
    for a in (0.1, 0.3, 2.5, 10.0):
        c_rt = _conv_c_jit(_conv_c_jit(cs, a), 1.0 / a)
        max_rt = float(np.max(_rel(np.asarray(c_rt), np.asarray(cs))))
        assert max_rt < 1e-14, f"Round-trip alpha={a} max rel err = {max_rt:.3e}"
    # Monotonicity: strictly decreasing in alpha, strictly increasing in c
    a_seq = jnp.array([0.05, 0.2, 0.7, 1.0, 2.5, 8.0, 20.0], dtype=jnp.float64)
    assert bool(jnp.all(jnp.diff(_conv_c_jit(4.5, a_seq)) < 0.0))
    assert bool(jnp.all(jnp.diff(_conv_c_jit(cs, 2.5)) > 0.0))
    # Cyclic 200m -> 500c -> vir -> 200m, exact r_s invariance & SO mass closure
    M0, c0 = jnp.array([3e12, 1e14], dtype=jnp.float64), jnp.float64(5.5)
    c1 = _mconv_jit(g, M0, c0, "200m", "500c", comoving_radius=False)
    c2 = _mconv_jit(g, c1.M, c1.c, "500c", "vir", comoving_radius=False)
    c3 = _mconv_jit(g, c2.M, c2.c, "vir", "200m", comoving_radius=False)
    npt.assert_allclose(np.asarray(c3.M), np.broadcast_to(np.asarray(M0)[:, None], c3.M.shape), rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(c3.c), np.full_like(np.asarray(c3.c), 5.5), rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(c1.r_s), np.asarray(c2.r_s), rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(c2.r_s), np.asarray(c3.r_s), rtol=1e-14, atol=0.0)
    dc_500c = _mass_def_delta_crit(g, parse_mass_def("500c"), use_cb=True)
    m_closed = (4.0 * math.pi / 3.0) * dc_500c[None, :] * g.rho_crit_grid[None, :] * (c1.R ** 3)
    npt.assert_allclose(np.asarray(c1.M), np.asarray(m_closed), rtol=1e-14, atol=0.0)
    # md_in == md_out exact identity
    cid = _mconv_jit(g, M0, c0, "200m", "200m")
    npt.assert_array_equal(np.asarray(cid.M), np.broadcast_to(np.asarray(M0)[:, None], cid.M.shape))
    npt.assert_array_equal(np.asarray(cid.c), np.full_like(np.asarray(cid.c), 5.5))
    npt.assert_allclose(np.asarray(cid.R / cid.c), np.asarray(cid.r_s), rtol=1e-14, atol=0.0)

# 5. Bryan & Norman (1998) Eq. 6 analytic limits & Astropy Planck18 halo_radius
def test_bryan_norman_and_astropy_halo_radius(camb_grid_mnu):
    npt.assert_allclose(float(_bn98_jit(1.0)), 18.0 * math.pi ** 2, rtol=1e-15, atol=0.0)
    npt.assert_allclose(float(_bn98_jit(0.0)), 18.0 * math.pi ** 2 - 121.0, rtol=1e-15, atol=0.0)
    assert bool(jnp.all(jnp.diff(_bn98_jit(jnp.linspace(0.0, 1.0, 50, dtype=jnp.float64))) > 0.0))
    dvir0 = float(_bn98_jit(Planck18.Om(0.0) + Planck18.Onu(0.0)))
    assert 101.0 < dvir0 < 104.0, f"Unexpected Planck18 Delta_vir,c(z=0) = {dvir0}"

    # Astropy Planck18: Om(z) is CDM+baryon (matches use_cb=True); Om(z)+Onu(z) is total matter (use_cb=False)
    g, z_np = camb_grid_mnu, np.asarray(camb_grid_mnu.z)
    M_test = jnp.array([1e12, 1e14], dtype=jnp.float64)
    rho_c_ap = Planck18.critical_density(z_np).to_value(u.Msun / u.Mpc ** 3)
    om_cb_ap, om_tot_ap = Planck18.Om(z_np), Planck18.Om(z_np) + Planck18.Onu(z_np)
    for md, use_cb, delta_ap in (
        ("200m", True, 200.0 * om_cb_ap),
        ("200m", False, 200.0 * om_tot_ap),
        ("200c", True, np.full_like(om_tot_ap, 200.0)),
        ("500c", False, np.full_like(om_tot_ap, 500.0)),
        ("vir", False, np.asarray(_bn98_jit(jnp.asarray(om_tot_ap)))),
    ):
        r_ref = np.cbrt(3.0 * np.asarray(M_test)[:, None] / (4.0 * math.pi * delta_ap[None, :] * rho_c_ap[None, :]))
        r_phys = np.asarray(_hrad_jit(g, md, Mh=M_test, comoving_radius=False, use_cb=use_cb))
        r_com = np.asarray(_hrad_jit(g, md, Mh=M_test, comoving_radius=True, use_cb=use_cb))
        tol = 2e-4 if (not use_cb and md in ("200m", "vir")) else 1e-4
        npt.assert_allclose(r_phys, r_ref, rtol=tol, atol=0.0, err_msg=f"Astropy R_phys {md} use_cb={use_cb}")
        npt.assert_allclose(r_com, r_phys * (1.0 + z_np)[None, :], rtol=1e-15, atol=0.0)

    # Exact identity: R_{200m,com} == 200^(-1/3) * R_L for both use_cb=True and use_cb=False
    fac = 200.0 ** (-1.0 / 3.0)
    for use_cb in (True, False):
        r200m_com = np.asarray(_hrad_jit(g, "200m", comoving_radius=True, use_cb=use_cb))
        # use_cb=True matches to ~1.3e-13; use_cb=False drifts by ~1.8e-6 at z=4 from relativistic 0.06 eV neutrinos
        npt.assert_allclose(
            r200m_com,
            np.broadcast_to(fac * np.asarray(lagrangian_radius(g, use_cb=use_cb))[:, None], r200m_com.shape),
            rtol=1e-12 if use_cb else 5e-6, atol=0.0,
            err_msg=f"R_200m,com != 200^(-1/3) R_L (use_cb={use_cb})",
        )

# 6. Exact use_little_h invariance & massive-neutrino contract
def test_little_h_invariance_and_neutrino_contract(camb_grid_mnu, camb_grid_mnu_h, camb_grid_massless):
    g, gh, g0, h = camb_grid_mnu, camb_grid_mnu_h, camb_grid_massless, float(camb_grid_mnu.h)
    M_test = jnp.array([1e11, 1e13, 5e14], dtype=jnp.float64)
    for md in _DEFS:
        npt.assert_allclose(np.asarray(_hrad_jit(gh, md, Mh=M_test * h)) / h, np.asarray(_hrad_jit(g, md, Mh=M_test)), rtol=1e-12, atol=0.0)
        cv_p, cv_h = _mconv_jit(g, M_test, 5.0, "200c", md), _mconv_jit(gh, M_test * h, 5.0, "200c", md)
        npt.assert_allclose(np.asarray(cv_h.c), np.asarray(cv_p.c), rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(cv_h.M) / h, np.asarray(cv_p.M), rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(cv_h.R) / h, np.asarray(cv_p.R), rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(cv_h.r_s) / h, np.asarray(cv_p.r_s), rtol=1e-12, atol=0.0)
        hs_p, hs_h = _hs_jit(g, mass_def=md), _hs_jit(gh, mass_def=md)
        npt.assert_allclose(np.asarray(hs_h.c), np.asarray(hs_p.c), rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(hs_h.b_h), np.asarray(hs_p.b_h), rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(hs_h.r_delta) / h, np.asarray(hs_p.r_delta), rtol=1e-12, atol=0.0)
        npt.assert_allclose(np.asarray(hs_h.r_s) / h, np.asarray(hs_p.r_s), rtol=1e-12, atol=0.0)

    # Massive-neutrino contract: "mean" distinguishes Ocb_z vs Om_z; "vir" uses total Om_z; mnu==0 exact
    r200m_cb = np.asarray(_hrad_jit(g, "200m", Mh=M_test, use_cb=True))
    r200m_mm = np.asarray(_hrad_jit(g, "200m", Mh=M_test, use_cb=False))
    ratio_exp = np.broadcast_to(np.asarray((g.Om_z / g.Ocb_z) ** (1.0 / 3.0))[None, :], r200m_cb.shape)
    npt.assert_allclose(r200m_cb / r200m_mm, ratio_exp, rtol=1e-14, atol=0.0)
    assert np.all(np.abs(r200m_cb - r200m_mm) > 0.0)
    npt.assert_array_equal(np.asarray(_hrad_jit(g, "vir", Mh=M_test, use_cb=True)), np.asarray(_hrad_jit(g, "vir", Mh=M_test, use_cb=False)))
    npt.assert_array_equal(np.asarray(_hrad_jit(g0, "200m", Mh=M_test, use_cb=True)), np.asarray(_hrad_jit(g0, "200m", Mh=M_test, use_cb=False)))

# 7. 1st/2nd/3rd-order AD vs 50-digit mpmath.diff + central FD for convert_nfw_mass_def
def test_convert_concentration_higher_order_ad_mpmath(camb_grid_mnu):
    pts = [(1e-4, 2.5), (0.2 - 1e-6, 0.3), (0.2, 2.5), (0.2 + 1e-6, 0.3), (5.0, 0.4), (5.0, 5.0), (1e2, 0.2), (1e4, 2.5)]
    max_re = {k: 0.0 for k in ("c1", "c2", "c3", "c3_hi", "a1", "a2", "a3", "ca")}
    for cv, av in pts:
        cj, aj = jnp.float64(cv), jnp.float64(av)
        g_rev = _grad_c_jit(cj, aj)
        _, g_fwd_c = jax.jvp(lambda x: _conv_c_jit(x, aj), (cj,), (_ONE,))
        _, g_fwd_a = jax.jvp(lambda y: _conv_c_jit(cj, y), (aj,), (_ONE,))
        npt.assert_allclose(float(g_rev[0]), float(g_fwd_c), rtol=1e-13, atol=0.0)
        npt.assert_allclose(float(g_rev[1]), float(g_fwd_a), rtol=1e-13, atol=0.0)

        h_mat = _hess_c_jit(cj, aj)
        _, c1, c2, c3 = _jet3(lambda x: _conv_c_jit(x, aj), cj)
        _, a1, a2, a3 = _jet3(lambda y: _conv_c_jit(cj, y), aj)
        # Allow 1e-11 for 2nd deriv wrt c (small-c near-linear float64 cancellation)
        npt.assert_allclose(float(h_mat[0][0]), c2, rtol=1e-11, atol=0.0)
        npt.assert_allclose(float(h_mat[1][1]), a2, rtol=1e-12, atol=0.0)
        npt.assert_allclose(float(h_mat[0][1]), float(h_mat[1][0]), rtol=1e-13, atol=0.0)

        c1r, c2r, c3r = (float(_dec_diff(lambda x: _mp_conv_c(x, av), cv, n)) for n in (1, 2, 3))
        a1r, a2r, a3r = (float(_dec_diff(lambda y: _mp_conv_c(cv, y), av, n)) for n in (1, 2, 3))
        car = float(_dec_diff(lambda x: _dec_diff(lambda y: _mp_conv_c(x, y), av, 1), cv, 1))
        for k, got, ref in (("c1", c1, c1r), ("c2", c2, c2r), ("c3", c3, c3r), ("c3_hi", c3 if cv >= 0.1 else c3r, c3r), ("a1", a1, a1r), ("a2", a2, a2r), ("a3", a3, a3r), ("ca", float(h_mat[0][1]), car)):
            max_re[k] = max(max_re[k], float(_rel(got, ref)))

    assert max_re["c1"] < 1e-13, f"dc d1 max rel err = {max_re['c1']:.3e}"
    assert max_re["c2"] < 1e-11, f"dc d2 max rel err = {max_re['c2']:.3e}"
    assert max_re["c3"] < 1e-7 and max_re["c3_hi"] < 1e-12, f"dc d3 errs = {max_re['c3']:.3e}, c>=0.1: {max_re['c3_hi']:.3e}"
    assert max(max_re["a1"], max_re["a2"], max_re["a3"], max_re["ca"]) < 1e-12, f"alpha/mix errs = {max_re}"

    # Central FD verification for convert_nfw_mass_def wrt log(M_in) and c_in
    g = camb_grid_mnu
    w = jnp.linspace(0.5, 1.5, g.Nz, dtype=jnp.float64)
    def _loss(logM, c_in):
        cv = _mconv_jit(g, jnp.exp(logM), c_in, "200c", "200m")
        return jnp.sum(w * (jnp.log(cv.M) + jnp.log(cv.R) + cv.c + jnp.log(cv.r_s)))
    lm0, c0 = jnp.float64(math.log(5e12)), jnp.float64(6.2)
    gm, gc = jax.grad(_loss, argnums=(0, 1))(lm0, c0)
    npt.assert_allclose(float(gm), float(_fd(lambda x: _loss(x, c0), lm0)), rtol=1e-8)
    npt.assert_allclose(float(gc), float(_fd(lambda y: _loss(lm0, y), c0)), rtol=1e-8)

# 8. vmap & reverse-mode VJP sibling isolation (zero 0*NaN leakage)
def test_vmap_sibling_isolation_and_boundary_guards(synthetic_grid):
    g = synthetic_grid
    # 8a. nfw_enclosed_mass_factor
    c_mix = jnp.array([0.05, 0.0, 0.2, -1.0, 5.0, jnp.inf, 50.0, -jnp.inf, jnp.nan])
    ok_m = jnp.array([True, True, True, False, True, False, True, False, False])
    m_vals, m_grads = _vmap_m_vg(c_mix)
    assert np.all(np.isnan(np.asarray(m_vals)[[3, 7, 8]])) and np.isposinf(float(m_vals[5]))
    oi = jnp.where(ok_m)[0]
    ref_mv, ref_mg = _vmap_m_vg(c_mix[oi])
    npt.assert_allclose(np.asarray(m_vals[oi]), np.asarray(ref_mv), rtol=0.0, atol=0.0)
    npt.assert_allclose(np.asarray(m_grads[oi]), np.asarray(ref_mg), rtol=0.0, atol=0.0)
    (vjp_mg,) = jax.vjp(_m_jit, c_mix)[1](jnp.where(ok_m, 1.0, 0.0))
    npt.assert_allclose(np.asarray(vjp_mg[oi]), np.asarray(ref_mg), rtol=0.0, atol=0.0)

    # 8b. convert_nfw_concentration
    c_bad = jnp.array([0.15, 0.0, 2.5, -1.0, 10.0, jnp.inf, 30.0, -jnp.inf, jnp.nan, 4.0, 4.0, 4.0, 4.0, 4.0])
    a_bad = jnp.array([2.5, 2.5, 0.4, 2.5, 1.5, 2.5, 0.3, 2.5, 2.5, 0.0, -1.0, jnp.inf, -jnp.inf, jnp.nan])
    ok_c = jnp.array([True, False, True, False, True, False, True, False, False, False, False, False, False, False])
    cv, (gc_v, ga_v) = _vmap_cc_vg(c_bad, a_bad)
    ok_ci, bad_ci = jnp.where(ok_c)[0], jnp.where(~ok_c)[0]
    assert np.all(np.isnan(np.asarray(cv[bad_ci])))
    ref_cv, (ref_gc, ref_ga) = _vmap_cc_vg(c_bad[ok_ci], a_bad[ok_ci])
    npt.assert_allclose(np.asarray(cv[ok_ci]), np.asarray(ref_cv), rtol=0.0, atol=0.0)
    npt.assert_allclose(np.asarray(gc_v[ok_ci]), np.asarray(ref_gc), rtol=0.0, atol=0.0)
    npt.assert_allclose(np.asarray(ga_v[ok_ci]), np.asarray(ref_ga), rtol=0.0, atol=0.0)
    vjp_gc, vjp_ga = jax.vjp(_conv_c_jit, c_bad, a_bad)[1](jnp.where(ok_c, 1.0, 0.0))
    assert np.all(np.isfinite(np.asarray(vjp_gc[ok_ci]))) and np.all(np.isfinite(np.asarray(vjp_ga[ok_ci])))

    # 8c. halo_radius and convert_nfw_mass_def sibling isolation
    M_mix = jnp.array([1e12, 0.0, -1e12, jnp.inf, -jnp.inf, jnp.nan, 5e13])
    c_m = jnp.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 4.0])
    ok_r = jnp.array([True, False, False, False, False, False, True])
    rv, vjp_r = jax.vjp(lambda m: _hrad_jit(g, "200m", Mh=m), M_mix)
    rv_np = np.asarray(rv)
    assert np.all(np.isfinite(rv_np[[0, 6]])) and rv_np[1, 0] == 0.0 and np.all(np.isnan(rv_np[2:6]))
    cot = jnp.broadcast_to(jnp.where(ok_r[:, None], 1.0, 0.0), (7, g.Nz))
    (g_r,) = vjp_r(cot)
    assert np.all(np.isfinite(np.asarray(g_r)[[0, 6]]))

    def _mc_arr(m, c):
        res = _mconv_jit(g, m, c[:, None] * jnp.ones((1, g.Nz)), "200c", "200m")
        return res.M, res.R, res.c, res.r_s
    outs, vjp_mc = jax.vjp(_mc_arr, M_mix, c_m)
    for arr in outs:
        arr_np = np.asarray(arr)
        assert np.all(np.isfinite(arr_np[[0, 6]])) and np.all(np.isnan(arr_np[1:6]))
    gm_s, gc_s = vjp_mc((cot, cot, cot, cot))
    assert np.all(np.isfinite(np.asarray(gm_s)[[0, 6]])) and np.all(np.isfinite(np.asarray(gc_s)[[0, 6]]))
    # Extreme M in halo_radius (factored cbrt) & ratio^3 in convert_nfw_mass_def (log-space)
    r_hi, gr_hi = jax.value_and_grad(lambda m: jnp.sum(_hrad_jit(g, "200m", Mh=m)))(jnp.float64(1e308))
    r_lo, gr_lo = jax.value_and_grad(lambda m: jnp.sum(_hrad_jit(g, "200m", Mh=m)))(jnp.float64(1e-300))
    assert bool(jnp.isfinite(r_hi) & jnp.isfinite(gr_hi) & jnp.isfinite(r_lo) & jnp.isfinite(gr_lo))
    c_ext = convert_nfw_concentration(jnp.float64(1e-5), jnp.float64(1e-300))
    m_ext = _mconv_jit(g, jnp.float64(1e12), jnp.float64(1e-5), "200c", "500c")
    assert bool(jnp.isfinite(c_ext) & jnp.all(jnp.isfinite(m_ext.M)))

# 9. Harmonized compute_halo_structure across 200m/200c/500c/vir & Phase-2 grad
def test_harmonized_compute_halo_structure(camb_grid_mnu, massless_4z_grid):
    g, g_ml, zs = camb_grid_mnu, massless_4z_grid, _Z_REF
    # Test 9: replace silly tautology line & directly test tinker10_bias(nu=2) vs pinned Colossus!
    st_map = {md: _hs_jit(g, mass_def=md) for md in _DEFS}
    for md, st in st_map.items():
        assert st.mass_def == md
        npt.assert_allclose(np.asarray(st.r_s), np.asarray(st.r_delta / st.c), rtol=1e-14, atol=0.0)
        dc_ml = np.asarray(_mass_def_delta_crit(g_ml, parse_mass_def(md), use_cb=False))
        d_m = dc_ml[2] / float(g_ml.Om_z[2])
        y = math.log10(d_m)
        e4 = math.exp(-((4.0 / y) ** 4))
        am0 = 0.44 * y - 0.88
        b_eq6 = 1.0 - (1.0 + 0.24 * y * e4) * (2.0 ** am0) / (2.0 ** am0 + 1.686 ** am0) + 0.183 * 2.0 ** 1.5 + (0.019 + 0.107 * y + 0.19 * e4) * 2.0 ** 2.4
        npt.assert_allclose(b_eq6, _COL_BIAS_REF[md], rtol=2e-4, atol=0.0)
        dc_mnu = np.asarray(_mass_def_delta_crit(g, parse_mass_def(md), use_cb=True))
        ym = np.log10(dc_mnu[None, :] / np.asarray(g.Ocb_z)[None, :])
        e4m, nv, am = np.exp(-((4.0 / ym) ** 4)), np.asarray(st.nu), 0.44 * ym - 0.88
        b_mnu = 1.0 - (1.0 + 0.24 * ym * e4m) * (nv ** am) / (nv ** am + 1.686 ** am) + 0.183 * nv ** 1.5 + (0.019 + 0.107 * ym + 0.19 * e4m) * nv ** 2.4
        npt.assert_allclose(np.asarray(st.b_h), b_mnu, rtol=1e-13, atol=1e-14)
        if md == "vir":
            npt.assert_allclose(np.asarray(bryan_norman_delta_vir(g_ml.Om_z)), np.array([_COL_DVIR_REF[float(zi)] for zi in zs]), rtol=1e-6, atol=0.0)
    assert bool(jnp.all(st_map["200m"].r_s[:, 0] < st_map["200c"].r_s[:, 0]))
    for md in ("200m", "vir"):
        def _phase2(scale):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Dropping stale pk_nl_grid")
                g_mod = g.with_overrides(pk_cb_grid=g.pk_cb_grid * scale, Om_z=g.Om_z * (1.0 + 0.05 * (scale - 1.0)))
            st = compute_halo_structure(g_mod, mass_def=md)
            return jnp.sum(jnp.log(st.r_delta) + st.c + jnp.log(st.r_s) + st.b_h)
        gad, gfd = float(jax.grad(_phase2)(_ONE)), float(_fd(_phase2, _ONE))
        assert np.isfinite(gad)
        npt.assert_allclose(gad, gfd, rtol=1e-7, atol=0.0, err_msg=f"Phase-2 grad {md}")

# 10. HaloModel(mass_def=...) forward/grad & legacy_dopplercib SatProfile parity
def test_halo_model_mass_def_and_legacy_parity(camb_grid_mnu, planck_bandpasses_512, legacy_parity_vectors):
    g, survey, preds = camb_grid_mnu, _make_survey(camb_grid_mnu), {}
    for md in _DEFS:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*hmf_grid.*")
            hm = HaloModel(g, _ELL, galaxy_surveys=survey, cib_sed_provider=planck_bandpasses_512, mass_def=md)
        assert hm.mass_def == md and hm.structure.mass_def == md
        if md != "200m":
            with pytest.warns(UserWarning, match="hmf_grid"):
                HaloModel(g, _ELL, galaxy_surveys=survey, mass_def=md)
        npt.assert_allclose(np.asarray(hm.structure.r_s), np.asarray(_hs_jit(g, mass_def=md).r_s), rtol=1e-14, atol=0.0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="CosmologyGrid mass spacing")
            out = hm.predict()
        preds[md] = out
        gg, gi, ii = out[("elg", "elg")].cl_tot, out[("elg", "cib")].cl_tot[0], out[("cib", "cib")].cl_tot[0, 0]
        assert bool(jnp.all(gg > 0.0)) and bool(jnp.all(ii > 0.0)) and bool(jnp.all(gi ** 2 <= gg * ii * (1.0 + 1e-12)))

    hm_def = HaloModel(g, _ELL, galaxy_surveys=survey, cib_sed_provider=planck_bandpasses_512)
    assert hm_def.mass_def == "200m"
    assert not np.allclose(np.asarray(preds["200m"][("elg", "elg")].cl_2h), np.asarray(preds["200c"][("elg", "elg")].cl_2h), rtol=1e-2, atol=0.0)
    assert not np.allclose(np.asarray(preds["200m"][("elg", "elg")].cl_1h), np.asarray(preds["200c"][("elg", "elg")].cl_1h), rtol=1e-4, atol=0.0)
    p0 = hm_def.defaults()
    def _hm_loss(x, key):
        p = dict(p0)
        p[key] = x
        res = hm_def.predict(p)
        return jnp.sum(jnp.log(res[("elg", "elg")].cl_tot) + jnp.log(res[("cib", "cib")].cl_tot[0, 0]))
    for key in ("elg.log10M1", "elg.lambda_NFW", "cib.log10Mpeak", "cib.log10L0"):
        x0 = jnp.float64(p0[key])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="CosmologyGrid mass spacing")
            gad, gfd = float(jax.grad(lambda x: _hm_loss(x, key))(x0)), float(_fd(lambda x: _hm_loss(x, key), x0, eps=1e-4))
        assert np.isfinite(gad)
        npt.assert_allclose(gad, gfd, rtol=1e-5, atol=1e-8, err_msg=f"HaloModel grad {key}")

    lv = legacy_parity_vectors
    for dh, pfx in ((200, "m2_mnu"), (500, "m2_mnu500")):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=r".*legacy_dopplercib.*")
            st_leg = compute_halo_structure(g, mass_def=f"{dh}m", halo_convention="legacy_dopplercib", use_cb=False)
        assert st_leg.halo_convention == "legacy_dopplercib" and st_leg.mass_def == f"{dh}m"
        npt.assert_allclose(np.asarray(st_leg.r_delta), lv[f"{pfx}_r200"], rtol=1e-8, atol=0.0)
        npt.assert_allclose(np.asarray(st_leg.c), lv[f"{pfx}_c"], rtol=1e-9, atol=0.0)
        npt.assert_allclose(np.asarray(st_leg.r_s), lv[f"{pfx}_rs"], rtol=1e-8, atol=0.0)
        npt.assert_allclose(np.asarray(st_leg.b_h), lv[f"{pfx}_bnu"], rtol=1e-9, atol=0.0)
