"""Software unit tests for CAMB massive-neutrino cosmology, CosmologyGrid, and halo structure."""

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
import warnings

from astropy import units as u
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM, FlatwpwaCDM, Planck18, w0wzCDM
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB import cosmology as cosmo_pkg, halo as halo_pkg
from galCIB.cosmology import COSMOLOGY_PRESETS, Cosmology, CosmologyGrid, cosmology as cosmo_mod
from galCIB.halo import HaloStructure, compute_halo_structure, diemer_kravtsov_concentration, dln_tophat_window_dlnx, lagrangian_radius, r_delta, sigma_R, sigma_R_and_dln_sigma_dlnM, structure as structure_mod, tinker08_hmf, tinker08_multiplicity
from galCIB.numerics import enable_x64
from galCIB.satprofile import SatProfile

_ac, _eq, _F64 = np.testing.assert_allclose, np.testing.assert_array_equal, jnp.float64
_TINY_ZS, _TINY_KS = np.array([0.5, 1.0, 1.5], dtype=np.float64), np.geomspace(1e-2, 1.0, 8, dtype=np.float64)
_TINY_MH, _FAST_KMAX = np.geomspace(1e11, 1e14, 4, dtype=np.float64), 1.5
_TINY_HMF = np.full((_TINY_MH.size, _TINY_ZS.size), 1e-4, dtype=np.float64)


def _scaled_hmf(grid: CosmologyGrid, s: jax.Array) -> jax.Array:
    g2 = grid.with_overrides(hmf_grid=grid.hmf_grid * s, pk_cb_grid=grid.pk_cb_grid * s)
    return jnp.sum(g2.hmf_grid) + jnp.sum(g2.pk_cb_grid)


# Module-level JIT / vmap callables (avoid redundant XLA compilations).
_JIT_SCALED_HMF, _VMAP_SCALED_HMF = jax.jit(_scaled_hmf), jax.jit(jax.vmap(_scaled_hmf, in_axes=(None, 0)))
_JIT_DLNW, _VMAP_DLNW = jax.jit(dln_tophat_window_dlnx), jax.jit(jax.vmap(dln_tophat_window_dlnx))
_JIT_SIG = jax.jit(lambda r, gr: sigma_R_and_dln_sigma_dlnM(r, gr, use_cb=True))
_VMAP_SIG = jax.jit(jax.vmap(lambda s, r, gr: sigma_R_and_dln_sigma_dlnM(r * s, gr, use_cb=True), in_axes=(0, None, None)))
_JIT_MULT_NOWARN = jax.jit(lambda s, z, om: tinker08_multiplicity(s, z, delta_h=200.0, delta_wrt="crit", Om_z=om, _warn_interp=False))
_JIT_MULT_WARN = jax.jit(lambda s, z, om: tinker08_multiplicity(s, z, delta_h=200.0, delta_wrt="crit", Om_z=om, _warn_interp=True))
_VMAP_MULT = jax.jit(jax.vmap(lambda s, z: tinker08_multiplicity(s, z, delta_h=200.0, delta_wrt="mean", _warn_interp=False), in_axes=(0, None)))
_JIT_T08_HMF = jax.jit(lambda gr: tinker08_hmf(gr, _warn_interp=False))
_VMAP_T08_HMF = jax.jit(jax.vmap(lambda s, gr: tinker08_hmf(gr.with_overrides(pk_cb_grid=gr.pk_cb_grid * s), _warn_interp=False), in_axes=(0, None)))
_JIT_STRUCT_BH = jax.jit(lambda gr, b: compute_halo_structure(gr, b_h=b))
_VMAP_STRUCT_BH = jax.jit(jax.vmap(lambda b, gr: compute_halo_structure(gr, b_h=b), in_axes=(0, None)))


def _make_grid_kw(nz: int = 3, nk: int = 6, nm: int = 4, *, use_little_h: bool = False, massive_nu: bool = False, dlnpk_2d: bool = True) -> dict:
    z, k, mh = np.linspace(0.2, 1.4, nz), np.geomspace(1e-2, 10.0, nk), np.geomspace(1e11, 1e14, nm)
    pk_grid, sk = (5e3 * (k / 0.05) ** (-1.5))[:, None] / ((1.0 + z[None, :]) ** 2), np.linspace(0.8, -2.2, nk, dtype=np.float64)
    kw: dict = dict(z=z, k=k, Mh=mh, chi=800.0 + 1800.0 * z, Hz=67.66 * np.sqrt(0.3111 * (1.0 + z) ** 3 + 0.6889), H0=67.66, Om0=0.3111 if massive_nu else 0.30966, Ode0=0.6889 if massive_nu else 0.69034, Ob_z=np.full(nz, 0.049), Om_z=np.linspace(0.45, 0.85, nz), rho_crit=np.linspace(1.5e11, 5.0e11, nz), mean_density0=3.95e10, pk_grid=pk_grid, dlnpk_dlnk=(sk[:, None] - 0.05 * z[None, :]) if dlnpk_2d else sk, hmf_grid=np.full((nm, nz), 1e-4), use_little_h=use_little_h)
    if massive_nu:
        kw.update(pk_cb_grid=pk_grid * 1.04, Ocb0=0.30966, Onu0=0.00144, Ocb_z=np.linspace(0.448, 0.846, nz), Onu_z=np.linspace(0.002, 0.004, nz), mean_cb_density0=3.93e10, mnu=0.06)
    return kw


def _cap(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        return fn(), [w for w in rec if issubclass(w.category, UserWarning)]


def _raises(exc, cases) -> None:
    for fn, pat in cases:
        with pytest.raises(exc, match=pat):
            fn()


def _colossus_violations(root: Path, *, skip_clustering: bool = False) -> list[str]:
    hits: list[str] = []
    for p in sorted(root.rglob("*.py")):
        parts = p.relative_to(root).parts
        if ".ipynb_checkpoints" in parts or "__pycache__" in parts or (skip_clustering and "clustering" in parts):
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"), filename=str(p))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            hits.extend(f"{p.relative_to(root)}:{node.lineno}:{m}" for m in mods if m == "colossus" or m.startswith("colossus."))
    return hits


@pytest.fixture(scope="module")
def _mnu_synth() -> CosmologyGrid:
    enable_x64()
    return CosmologyGrid.from_arrays(**_make_grid_kw(massive_nu=True))


# 1. galCIB.cosmology.cosmology
def test_cosmology_presets_and_defaults(camb_cosmo_mnu: Cosmology, camb_cosmo_massless: Cosmology) -> None:
    assert "COSMOLOGY_PRESETS" in cosmo_pkg.__all__ and cosmo_pkg.COSMOLOGY_PRESETS is COSMOLOGY_PRESETS and set(COSMOLOGY_PRESETS) == {"planck18", "planck18_massless"}
    req = {"H0", "Ob0", "Odm0", "mnu", "n_massive_neutrinos", "Neff", "Tcmb0", "Ok0", "w0", "wa", "sigma8", "ns"}
    assert all(req.issubset(cfg) for cfg in COSMOLOGY_PRESETS.values())
    assert (COSMOLOGY_PRESETS["planck18"]["mnu"], COSMOLOGY_PRESETS["planck18"]["n_massive_neutrinos"]) == (pytest.approx(0.06), 1)
    assert (COSMOLOGY_PRESETS["planck18_massless"]["mnu"], COSMOLOGY_PRESETS["planck18_massless"]["n_massive_neutrinos"]) == (0.0, 0)

    # Default Astropy Planck18 (from session fixture) + fields/shapes/dtypes
    c, nk, nm, nz = camb_cosmo_mnu, camb_cosmo_mnu.k.size, camb_cosmo_mnu.Mh.size, camb_cosmo_mnu.z.size
    assert (c.mnu, c.n_massive_neutrinos, c.use_little_h) == (pytest.approx(0.06), 1, False)
    assert (c.H0, c.h, c.sigma8, c.ns) == (pytest.approx(67.66), pytest.approx(0.6766), pytest.approx(0.8102), pytest.approx(0.9665))
    assert c.camb_pk_scale == pytest.approx((c.sigma8 / c.camb_results.get_sigma8_0()) ** 2, rel=1e-14)
    assert c.Onu0 > 0.0 and c.Om0 == pytest.approx(c.Ocb0 + c.Onu0, rel=1e-12) and c.Om0 > c.Ocb0 and c.mean_density0 > c.mean_cb_density0
    _ac(c.Om_z, c.Ocb_z + c.Onu_z, rtol=1e-12)
    assert np.all(c.Onu_z > 0.0) and c.pk_grid.shape == c.pk_cb_grid.shape == c.dlnpk_dlnk.shape == (nk, nz) and c.hmf_grid.shape == (nm, nz)
    assert all(a.dtype == np.float64 and np.all(np.isfinite(a)) for a in (c.pk_grid, c.pk_cb_grid, c.dlnpk_dlnk, c.hmf_grid, c.Hz, c.chi, c.dchi_dz, c.Ob_z, c.Ocb_z, c.Onu_z, c.Om_z, c.rho_crit))
    assert not np.allclose(c.pk_grid, c.pk_cb_grid)

    # Init warnings (default vs preset="planck18" vs massless) + custom hmf_grid copy isolation
    _, uw_def = _cap(lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX))
    msg_def = " ".join(str(w.message) for w in uw_def)
    assert uw_def and all(tok in msg_def for tok in ("Massive neutrinos active", "Astropy's cosmo.Om0", "excludes Onu0", "Ocb0"))
    custom_hmf = np.arange(1, _TINY_MH.size * _TINY_ZS.size + 1, dtype=np.float64).reshape(_TINY_MH.size, _TINY_ZS.size) * 1e-5
    exp_hmf = custom_hmf.copy()
    cp, uw_p = _cap(lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18", hmf_grid=custom_hmf, camb_kmax=_FAST_KMAX))
    custom_hmf[:] = -999.0
    assert len(uw_p) == 1 and "Massive neutrinos active" in str(uw_p[0].message) and "Astropy's cosmo.Om0" not in str(uw_p[0].message)
    assert cp.preset == "planck18" and cp.ns == pytest.approx(COSMOLOGY_PRESETS["planck18"]["ns"]) and (cp.mnu, cp.n_massive_neutrinos) == (pytest.approx(0.06), 1) and cp.Onu0 > 0.0
    assert cp.camb_pk_scale == pytest.approx((cp.sigma8 / cp.camb_results.get_sigma8_0()) ** 2, rel=1e-14)
    _eq(cp.hmf_grid, exp_hmf), _eq(cp.get_hmf_grid(), exp_hmf)
    cm_tiny, uw_m = _cap(lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18_massless", hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX))
    cm = camb_cosmo_massless
    assert uw_m == [] and cm_tiny.preset == cm.preset == "planck18_massless" and (cm.mnu, cm.n_massive_neutrinos, cm.Onu0) == (0.0, 0, 0.0)
    assert cm.Om0 == pytest.approx(cm.Ocb0, rel=1e-14) and cm.mean_density0 == pytest.approx(cm.mean_cb_density0, rel=1e-14)
    _ac(cm.Onu_z, 0.0, atol=1e-15), _eq(cm.pk_cb_grid, cm.pk_grid)


def test_cosmology_astropy_and_overrides(camb_cosmo_massless: Cosmology) -> None:
    astro = FlatLambdaCDM(H0=70.0, Om0=0.3, Ob0=0.05, Tcmb0=2.7255)
    c_fl, uw = _cap(lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, astropy_cosmo=astro, As=2.1e-9, hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX))
    assert uw == [] and (c_fl.H0, c_fl.As, c_fl.mnu, c_fl.n_massive_neutrinos, c_fl.Onu0) == (pytest.approx(70.0), pytest.approx(2.1e-9), 0.0, 0, 0.0)
    assert np.isfinite(c_fl.sigma8) and c_fl.sigma8 > 0.0 and c_fl.Om0 == pytest.approx(0.3, rel=1e-4)

    # Missing/zero Ob0 & unsupported dark-energy classes (F5)
    mock_no_ob = SimpleNamespace(H0=70.0 * u.km / u.s / u.Mpc, Ob0=None, Odm0=0.3, Om0=0.3, Tcmb0=2.7255 * u.K, Neff=3.046, Ok0=0.0, m_nu=None)
    _raises(ValueError, [
        (lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, astropy_cosmo=mock_no_ob), "Ob0"),
        (lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, astropy_cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3)), "Ob0"),
        (lambda: cosmo_mod._extract_params_from_astropy(FlatwpwaCDM(H0=70.0, Om0=0.3, Ob0=0.05, wp=-0.9, wa=0.1, zp=0.3, Tcmb0=2.7255), mnu_override=None, n_massive_override=None), "Unsupported Astropy dark-energy"),
        (lambda: cosmo_mod._extract_params_from_astropy(w0wzCDM(H0=70.0, Om0=0.3, Ode0=0.7, Ob0=0.05, w0=-0.9, wz=0.1, Tcmb0=2.7255), mnu_override=None, n_massive_override=None), "Unsupported Astropy dark-energy"),
    ])

    # Unequal neutrino hierarchies + w0waCDM Tcmb0=0 fallback + CAMB init with normal hierarchy
    hiers = [("normal", 2, 0.0586, [0.0, 0.0086, 0.050]), ("inverted", 2, 0.099, [0.0, 0.049, 0.050]), ("degenerate", 3, 0.15, [0.05, 0.05, 0.05])]
    normal = FlatLambdaCDM(H0=68.0, Om0=0.30, Ob0=0.049, Tcmb0=2.7255, m_nu=u.Quantity(hiers[0][3], u.eV))
    for hier, n_m, mnu, masses in hiers:
        p = cosmo_mod._extract_params_from_astropy(FlatLambdaCDM(H0=68.0, Om0=0.30, Ob0=0.049, Tcmb0=2.7255, m_nu=u.Quantity(masses, u.eV)), mnu_override=None, n_massive_override=None)
        assert p["neutrino_hierarchy"] == hier and p["n_massive_neutrinos"] == n_m and p["mnu"] == pytest.approx(mnu)
    with pytest.warns(UserWarning, match="Tcmb0=0"):
        pw = cosmo_mod._extract_params_from_astropy(Flatw0waCDM(H0=70.0, Om0=0.3, Ob0=0.05, w0=-0.9, wa=0.1), mnu_override=None, n_massive_override=None)
    assert (pw["w0"], pw["wa"], pw["Tcmb0"]) == (pytest.approx(-0.9), pytest.approx(0.1), pytest.approx(2.7255))
    with pytest.warns(UserWarning, match="Massive neutrinos active"):
        cn = Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, astropy_cosmo=normal, hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX)
    assert cn.mnu == pytest.approx(0.0586) and cn.n_massive_neutrinos == 2 and cn._cosmo_params["neutrino_hierarchy"] == "normal" and cn.Onu0 > 0.0

    # Explicit mnu / n_massive_neutrinos overrides + sigma8 linear rescaling
    c0, uw0 = _cap(lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, mnu=0.0, hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX))
    assert uw0 == [] and (c0.mnu, c0.n_massive_neutrinos, c0.Onu0) == (0.0, 0, 0.0)
    with pytest.warns(UserWarning, match="Massive neutrinos active"):
        c3 = Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18_massless", mnu=0.12, n_massive_neutrinos=3, hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX)
    assert c3.mnu == pytest.approx(0.12) and c3.n_massive_neutrinos == 3 and c3.Onu0 > 0.0
    ref = camb_cosmo_massless
    c_s8 = Cosmology(ref.z, ref.k, ref.Mh, preset="planck18_massless", sigma8=0.85, hmf_grid=np.full((ref.Mh.size, ref.z.size), 1e-4))
    assert c_s8.sigma8 == pytest.approx(0.85)
    _ac(c_s8.pk_grid, ref.pk_grid * (0.85 / ref.sigma8) ** 2, rtol=1e-10)


def test_cosmology_validation_errors() -> None:
    z, k, m, h = _TINY_ZS, _TINY_KS, _TINY_MH, _TINY_HMF
    cases = [
        (lambda: Cosmology(z, k, m, preset="planck18", astropy_cosmo=Planck18), "preset.*astropy_cosmo"),
        (lambda: Cosmology(z, k, m, sigma8=0.81, As=2.1e-9), "sigma8.*As"),
        (lambda: Cosmology(z, k, m, preset="wmap9"), "Unknown cosmology preset"),
        (lambda: Cosmology(z, k, m, mnu=0.0, n_massive_neutrinos=1), "n_massive_neutrinos"),
        (lambda: Cosmology(z, k, m, mnu=0.06, n_massive_neutrinos=0), "n_massive_neutrinos"),
        (lambda: Cosmology(z, k, m, preset="planck18_massless", n_massive_neutrinos=1, hmf_grid=h, camb_kmax=_FAST_KMAX), "n_massive_neutrinos"),
        (lambda: Cosmology(z, k, m, preset="planck18", n_massive_neutrinos=0, hmf_grid=h, camb_kmax=_FAST_KMAX), "n_massive_neutrinos"),
    ]
    cases += [(lambda b=b: Cosmology(z, k, m, mnu=b), "mnu") for b in (-0.06, float("nan"), float("inf"))]
    cases += [(lambda b=b: Cosmology(z, k, m, preset="planck18", mnu=b), "mnu") for b in (-0.06, float("nan"), float("inf"))]
    cases += [(lambda bk=bk: Cosmology(z, bk, m, preset="planck18_massless"), None) for bk in (np.array([1.0, 0.5, 0.1]), np.array([0.1, 0.5, 0.5, 1.0]), np.array([0.0, 0.5, 1.0]), np.array([-0.1, 0.5, 1.0]), np.array([0.1, np.nan, 1.0]), np.array([0.1]), np.ones((2, 3)))]
    cases += [(lambda bz=bz, p=p: Cosmology(bz, k, m, preset="planck18_massless"), p) for bz, p in ((np.array([-0.1, 0.5]), "finite and >= 0"), (np.array([0.5, np.inf]), "finite and >= 0"), (np.array([1.0, 0.5]), "strictly increasing"), (np.array([0.5, 0.5, 1.0]), "strictly increasing"), (np.array([]), "len\\(zs\\)>=1"), (np.ones((2, 2)), "1D arrays"))]
    cases += [(lambda b=b: Cosmology(z, k, m, preset="planck18_massless", sigma8=b), "sigma8") for b in (0.0, -0.8, float("nan"), float("inf"))]
    cases += [(lambda b=b: Cosmology(z, k, m, preset="planck18_massless", As=b), "As") for b in (0.0, -2e-9, float("nan"), float("inf"))]
    cases += [(lambda b=b: Cosmology(z, k, m, preset="planck18_massless", ns=b), "ns") for b in (float("nan"), float("inf"), float("-inf"))]
    cases += [(lambda bm=bm: Cosmology(z, k, bm, preset="planck18_massless"), None) for bm in (np.array([0.0, 1e12]), np.array([-1e12, 1e13]), np.array([1e12, np.nan]), np.array([]), np.ones((2, 2)))]
    cases += [(lambda b=b: Cosmology(z, k, m, preset="planck18_massless", camb_kmax=b), "camb_kmax") for b in (0.0, -5.0, float("nan"), float("inf"))]
    cases += [(lambda sh=sh: Cosmology(z, k, m, preset="planck18_massless", hmf_grid=np.ones(sh)), "Custom hmf_grid expected shape") for sh in ((z.size, m.size), (m.size,), (m.size + 1, z.size), (m.size, z.size + 1))]
    _raises(ValueError, cases)


def test_cosmology_edge_sizes_low_k_and_crit_hmf() -> None:
    # 1x1 redshift/mass (pad_z + pad_m) and z=0.0 edge cases
    c11 = Cosmology(np.array([0.8]), _TINY_KS, np.array([1e12]), preset="planck18_massless", camb_kmax=_FAST_KMAX)
    assert c11.pk_grid.shape == c11.pk_cb_grid.shape == c11.dlnpk_dlnk.shape == (_TINY_KS.size, 1) and c11.hmf_grid.shape == (1, 1) and c11.Hz.shape == c11.Mh.shape == (1,) and np.all(np.isfinite(c11.hmf_grid)) and np.all(c11.hmf_grid > 0.0)
    cz0 = Cosmology(np.array([0.0]), _TINY_KS, np.array([1e12]), preset="planck18_massless", camb_kmax=_FAST_KMAX)
    assert cz0.chi[0] == 0.0 and np.isinf(cz0.geom_factor[0]) and np.all(np.isfinite(cz0.hmf_grid)) and np.all(cz0.hmf_grid > 0.0)
    cz02 = Cosmology(np.array([0.0, 0.5]), _TINY_KS, np.array([1e12, 1e13]), preset="planck18_massless", hmf_grid=np.full((2, 2), 1e-4), camb_kmax=_FAST_KMAX)
    assert cz02.chi[0] == 0.0 and np.isinf(cz02.geom_factor[0]) and np.isfinite(cz02.geom_factor[1])
    _raises(ValueError, [(cz0.to_jax_grid, None), (cz02.to_jax_grid, "chi")])

    # hmf_delta_wrt="crit" warning, Nz=160 > CAMB 150 cap, and F2 low-k extrapolation
    with pytest.warns(UserWarning, match="cubic-spline interpolates"):
        ccrit = Cosmology(np.array([0.5, 1.0]), _TINY_KS, np.array([1e12, 1e13]), preset="planck18_massless", hmf_delta_wrt="crit", camb_kmax=_FAST_KMAX)
    assert ccrit.hmf_delta_wrt == "crit" and ccrit.hmf_grid.shape == (2, 2) and np.all(np.isfinite(ccrit.hmf_grid)) and np.all(ccrit.hmf_grid > 0.0)
    c160 = Cosmology(np.linspace(0.05, 3.0, 160), _TINY_KS, np.array([1e12, 1e13]), preset="planck18_massless", camb_kmax=_FAST_KMAX)
    assert c160.pk_grid.shape == c160.pk_cb_grid.shape == c160.dlnpk_dlnk.shape == (_TINY_KS.size, 160) and c160.hmf_grid.shape == (2, 160) and c160.Hz.shape == c160.chi.shape == (160,)
    assert np.all(np.isfinite(c160.pk_grid)) and np.all(c160.pk_grid > 0.0) and np.all(np.isfinite(c160.hmf_grid)) and np.all(c160.hmf_grid > 0.0)
    ks_low = np.geomspace(1e-6, 1.0, 40)
    clow = Cosmology(_TINY_ZS, ks_low, _TINY_MH, preset="planck18_massless", hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX)
    low = np.where(ks_low < 4e-5)[0]
    assert low.size >= 4 and np.all(np.diff(clow.pk_grid[:10, 0]) > 0.0)
    _ac(clow.pk_grid[low, 0] / clow.pk_grid[low[0], 0], (ks_low[low] / ks_low[low[0]]) ** clow.ns, rtol=1e-12)
    _ac(clow.dlnpk_dlnk[low, :], clow.ns, rtol=1e-14, atol=1e-14)


def test_cosmology_little_h_io_and_to_jax_grid(camb_cosmo_mnu: Cosmology, camb_grid_mnu: CosmologyGrid, camb_grid_mnu_h: CosmologyGrid, tmp_path: Path) -> None:
    cp = Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18_massless", hmf_grid=_TINY_HMF, camb_kmax=_FAST_KMAX)
    h = cp.h
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
        ch = Cosmology(_TINY_ZS, _TINY_KS / h, _TINY_MH * h, preset="planck18_massless", use_little_h=True, hmf_grid=_TINY_HMF / (h**3), camb_kmax=_FAST_KMAX)
    assert cp.use_little_h is False and ch.use_little_h is True and cp.get_pk_grid() is cp.pk_grid and cp.get_pk_cb_grid() is cp.pk_cb_grid and cp.get_hmf_grid() is cp.hmf_grid
    for a, b in ((cp.get_k_range(False), cp.k), (cp.get_k_range(True), ch.k), (ch.get_k_range(True), ch.k), (ch.get_k_range(False), cp.k), (cp.get_Mh_range(False), cp.Mh), (cp.get_Mh_range(True), ch.Mh), (ch.get_Mh_range(True), ch.Mh), (ch.get_Mh_range(False), cp.Mh)):
        _ac(a, b, rtol=1e-14)

    # Physical <-> little-h scaling laws on session CAMB massive-neutrino grids (includes HMF)
    g, gh, hg = camb_grid_mnu, camb_grid_mnu_h, float(camb_cosmo_mnu.h)
    for a, b, rtol in ((gh.chi, g.chi * hg, 1e-12), (gh.dchi_dz, g.dchi_dz * hg, 1e-12), (gh.pk_grid, g.pk_grid * hg**3, 1e-10), (gh.pk_cb_grid, g.pk_cb_grid * hg**3, 1e-10), (gh.dlnpk_dlnk, g.dlnpk_dlnk, 1e-10), (gh.hmf_grid, g.hmf_grid / hg**3, 1e-10)):
        _ac(a, b, rtol=rtol)

    # save_grids / load_grids round-trip + legacy fallback + to_jax_grid massive-neutrino preservation
    c, out, leg = camb_cosmo_mnu, tmp_path / "cosmo_grids.npz", tmp_path / "legacy_grids.npz"
    c.save_grids(str(out))
    ld = Cosmology.load_grids(str(out))
    assert out.exists() and isinstance(ld, Cosmology)
    for attr in ("pk_grid", "pk_cb_grid", "dlnpk_dlnk", "z", "k", "hmf_grid", "Mh"):
        _eq(getattr(ld, attr), getattr(c, attr))
    _eq(ld.hmf, c.hmf_grid)
    np.savez(str(leg), pk=c.pk_grid, z=c.z, k=c.k, hmf=c.hmf_grid, Mh=c.Mh)
    _eq(Cosmology.load_grids(str(leg)).pk_cb_grid, c.pk_grid)
    assert isinstance(g, CosmologyGrid) and g.use_little_h == c.use_little_h and (g.Nz, g.Nk, g.NMh) == (c.z.size, c.k.size, c.Mh.size) and g.pk_cb_grid.dtype == g.dlnpk_dlnk.dtype == _F64
    for attr in ("pk_grid", "pk_cb_grid", "dlnpk_dlnk", "hmf_grid", "Ocb_z", "Onu_z"):
        _eq(getattr(g, attr), getattr(c, attr))
    assert all(float(getattr(g, a)) == pytest.approx(getattr(c, a), rel=1e-15) for a in ("Ocb0", "Onu0", "Om0", "mean_cb_density0", "mnu"))


def test_zero_colossus_hygiene() -> None:
    pkg_root = Path(galCIB.__file__).resolve().parent
    repo_root = pkg_root.parents[1]
    assert _colossus_violations(pkg_root, skip_clustering=True) == [] and _colossus_violations(repo_root / "test") == []
    assert "colossus" not in (repo_root / "pyproject.toml").read_text(encoding="utf-8").lower()


# 2. galCIB.cosmology.grid
def test_grid_mnu_fields_dlnpk_and_validation() -> None:
    enable_x64()
    g0 = CosmologyGrid.from_arrays(**_make_grid_kw(massive_nu=False))
    _eq(g0.pk_cb_grid, g0.pk_grid), _eq(g0.Ocb_z, g0.Om_z), _ac(g0.Onu_z, 0.0, atol=1e-15)
    assert (float(g0.Ocb0), float(g0.Onu0), float(g0.mean_cb_density0), float(g0.mnu)) == (pytest.approx(float(g0.Om0)), pytest.approx(0.0), pytest.approx(float(g0.mean_density0)), 0.0)

    # Partial defaults (Ocb0 + Ocb_z only) & explicit massive-neutrino fields + pytree round-trip
    kp = {**_make_grid_kw(massive_nu=False), "Om0": 0.3111, "Ocb0": 0.30966}
    kp["Ocb_z"] = kp["Om_z"] - 0.002
    gp = CosmologyGrid.from_arrays(**kp)
    assert float(gp.Onu0) == pytest.approx(0.3111 - 0.30966, rel=1e-14) and float(gp.mean_cb_density0) == pytest.approx(kp["mean_density0"] * (0.30966 / 0.3111), rel=1e-14)
    _ac(gp.Onu_z, 0.002, rtol=1e-14)
    gm = CosmologyGrid.from_arrays(**_make_grid_kw(massive_nu=True))
    assert all(getattr(gm, fn).dtype == _F64 and getattr(gm, fn).shape == sh for fn, sh in (("pk_cb_grid", (gm.Nk, gm.Nz)), ("dlnpk_dlnk", (gm.Nk, gm.Nz)), ("Ocb_z", (gm.Nz,)), ("Onu_z", (gm.Nz,)), ("Ocb0", ()), ("Onu0", ()), ("mean_cb_density0", ()), ("mnu", ())))
    leaves, td = jax.tree_util.tree_flatten(gm)
    rb = jax.tree_util.tree_unflatten(td, leaves)
    assert len(leaves) == 29 and (rb.use_little_h, rb.c_km_s) == (gm.use_little_h, gm.c_km_s) and float(rb.mnu) == pytest.approx(float(gm.mnu))
    _eq(rb.pk_cb_grid, gm.pk_cb_grid)

    # 2D canonical vs 1D backward-compat dlnpk_dlnk + 33 validation cases + F3
    kw2, kw1 = _make_grid_kw(dlnpk_2d=True), _make_grid_kw(dlnpk_2d=False)
    g2, g1 = CosmologyGrid.from_arrays(**kw2), CosmologyGrid.from_arrays(**kw1)
    assert g2.dlnpk_dlnk.shape == g1.dlnpk_dlnk.shape == (6, 3) and g2.dlnpk_dlnk.dtype == g1.dlnpk_dlnk.dtype == _F64
    _ac(g2.dlnpk_dlnk, kw2["dlnpk_dlnk"]), _ac(g1.dlnpk_dlnk, np.broadcast_to(kw1["dlnpk_dlnk"][:, None], (6, 3)))
    bad = [
        ("Ocb0", np.array([0.3])), ("Onu0", np.array([0.001, 0.002])), ("mean_cb_density0", np.array([3.9e10])), ("mnu", np.array([0.06])),
        ("pk_cb_grid", np.ones((3, 6))), ("Ocb_z", np.ones((4,))), ("Onu_z", np.ones((2, 3))),
        ("dlnpk_dlnk", np.ones((3,))), ("dlnpk_dlnk", np.ones((6, 4))), ("dlnpk_dlnk", np.ones((6, 3, 1))),
        ("mnu", -0.01), ("mnu", float("nan")), ("mnu", float("inf")), ("H0", 0.0), ("H0", -67.66), ("H0", float("nan")), ("H0", float("inf")), ("Om0", 0.0), ("Om0", -0.3), ("Om0", float("nan")), ("Om0", float("inf")),
        ("chi", np.array([0.0, 1000.0, 2000.0])), ("chi", np.array([np.nan, 1000.0, 2000.0])), ("chi", np.array([np.inf, 1000.0, 2000.0])),
        ("Hz", np.array([-70.0, 80.0, 90.0])), ("Hz", np.array([70.0, np.nan, 90.0])), ("Hz", np.array([70.0, np.inf, 90.0])),
        ("k", np.array([0.0, 0.1, 0.5, 1.0, 2.0, 5.0])), ("k", np.array([0.01, np.nan, 0.5, 1.0, 2.0, 5.0])), ("k", np.array([0.01, 0.1, 0.5, 1.0, 2.0, np.inf])),
        ("Mh", np.array([-1e11, 1e12, 1e13, 1e14])), ("Mh", np.array([1e11, np.nan, 1e13, 1e14])), ("Mh", np.array([1e11, 1e12, 1e13, np.inf])),
    ]
    kb = _make_grid_kw()
    _raises(ValueError, [(lambda f=f, v=v: CosmologyGrid.from_arrays(**{**_make_grid_kw(massive_nu=True), f: v}), None) for f, v in bad] + [
        (lambda: CosmologyGrid.from_arrays(**{**kb, "Ocb0": 0.309}), "Ocb_z must be provided"),
        (lambda: CosmologyGrid.from_arrays(**{**kb, "Ocb0": float(kb["Om0"]) + 0.05, "Ocb_z": kb["Om_z"]}), "Ocb0 must be <= Om0"),
        (lambda: CosmologyGrid.from_arrays(**{**kb, "mean_cb_density0": np.nan}), "mean_cb_density0"),
    ])


def test_grid_with_overrides_contracts_jit_and_vmap(_mnu_synth: CosmologyGrid) -> None:
    g, orig_hmf = _mnu_synth, np.asarray(_mnu_synth.hmf_grid).copy()
    _ac(g.with_overrides(hmf_grid=jnp.full((g.NMh, g.Nz), 2.5e-4, dtype=_F64)).hmf_grid, 2.5e-4)
    _eq(g.hmf_grid, orig_hmf)
    with pytest.raises(FrozenInstanceError):
        g.mnu = jnp.asarray(0.1)  # type: ignore[misc]

    # Derived recomputations (Mh, Hz, chi, H0, z, k) & pk_grid vs pk_cb_grid policy
    g_mh, g_hz, g_chi = g.with_overrides(Mh=g.Mh * 2.0), g.with_overrides(Hz=g.Hz * 1.1), g.with_overrides(chi=g.chi * 1.2)
    exp_dchi = g.c_km_s / np.asarray(g.Hz * 1.1)
    _ac(g_mh.log10Mh, np.log10(np.asarray(g.Mh * 2.0))), _ac(g_mh.w_log10Mh, g.w_log10Mh, rtol=1e-12)
    _ac(g_hz.dchi_dz, exp_dchi, rtol=1e-14), _ac(g_hz.geom_factor, exp_dchi / np.asarray(g.chi) ** 2, rtol=1e-14)
    _ac(g_chi.geom_factor, np.asarray(g.dchi_dz) / np.asarray(g.chi * 1.2) ** 2, rtol=1e-14), _ac(g.with_overrides(z=g.z * 2.0).w_z, g.w_z * 2.0, rtol=1e-13)
    assert float(g.with_overrides(H0=70.0).h) == pytest.approx(0.70) and not np.allclose(g.with_overrides(k=np.geomspace(1e-2, 100.0, g.Nk)).w_lnk, g.w_lnk)
    new_pk, new_cb = g.pk_grid * 1.5, g.pk_grid * 1.6
    g_pk, g_pk2 = g.with_overrides(pk_grid=new_pk), g.with_overrides(pk_grid=new_pk, pk_cb_grid=new_cb)
    _eq(g_pk.pk_grid, new_pk), _eq(g_pk.pk_cb_grid, g.pk_cb_grid), _eq(g_pk2.pk_grid, new_pk), _eq(g_pk2.pk_cb_grid, new_cb)
    g0 = CosmologyGrid.from_arrays(**_make_grid_kw(massive_nu=False))
    _eq(g0.with_overrides(pk_grid=g0.pk_grid * 1.5).pk_cb_grid, g0.pk_grid * 1.5)

    # use_little_h=True overrides (H0, c_km_s), errors, and JIT/vmap
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
        gh = CosmologyGrid.from_arrays(**_make_grid_kw(use_little_h=True))
    gh0, ghc, exp0, expc = gh.with_overrides(H0=70.0), gh.with_overrides(c_km_s=3.0e5), (gh.c_km_s / np.asarray(gh.Hz)) * 0.70, (3.0e5 / np.asarray(gh.Hz)) * float(gh.h)
    _ac(gh0.dchi_dz, exp0, rtol=1e-14), _ac(gh0.geom_factor, exp0 / np.asarray(gh.chi) ** 2, rtol=1e-14)
    _ac(ghc.dchi_dz, expc, rtol=1e-14), _ac(ghc.geom_factor, expc / np.asarray(gh.chi) ** 2, rtol=1e-14)
    _raises(ValueError, [(lambda: g0.with_overrides(nonexistent_field=1.0), "Unknown CosmologyGrid override"), (lambda: g0.with_overrides(h=0.7), "Unknown CosmologyGrid override"), (lambda: g0.with_overrides(hmf_grid=np.ones((2, 2))), "hmf_grid"), (lambda: g0.with_overrides(mnu=-0.05), "mnu")])
    scales = jnp.array([0.5, 1.0, 2.0], dtype=_F64)
    vm = _VMAP_SCALED_HMF(g, scales)
    assert vm.dtype == _F64
    _ac(_JIT_SCALED_HMF(g, scales[2]), _scaled_hmf(g, scales[2]), rtol=1e-14), _ac(vm, jnp.stack([_scaled_hmf(g, s) for s in scales]), rtol=1e-14)


# 3. galCIB.halo.structure
def test_halo_structure_exports_and_tophat_window() -> None:
    assert all(hasattr(structure_mod, s) and s in halo_pkg.__all__ and getattr(halo_pkg, s) is getattr(structure_mod, s) for s in ("dln_tophat_window_dlnx", "sigma_R_and_dln_sigma_dlnM", "tinker08_multiplicity", "tinker08_hmf"))
    assert all(s in galCIB.__all__ and getattr(galCIB, s) is getattr(structure_mod, s) for s in ("tinker08_multiplicity", "tinker08_hmf"))
    for inp in (0.5, np.array([0.0, 1e-4, 0.5, 1.0, 2.5, 1e3]), np.ones((3, 4)), np.ones((2, 3, 4))):
        out = dln_tophat_window_dlnx(inp)
        assert out.shape == np.asarray(inp).shape and out.dtype == _F64 and np.all(np.isfinite(out))
    assert float(dln_tophat_window_dlnx(0.0)) == float(dln_tophat_window_dlnx(1e155)) == float(dln_tophat_window_dlnx(np.inf)) == float(dln_tophat_window_dlnx(-np.inf)) == 0.0 and np.isnan(float(dln_tophat_window_dlnx(np.nan)))
    x = jnp.array([[0.0, 0.5, 1.0], [2.0, 10.0, 100.0]], dtype=_F64)
    _ac(dln_tophat_window_dlnx(-1.7), dln_tophat_window_dlnx(1.7), rtol=1e-14), _ac(_JIT_DLNW(x), dln_tophat_window_dlnx(x), rtol=1e-14), _ac(_VMAP_DLNW(x), jnp.stack([dln_tophat_window_dlnx(r) for r in x]), rtol=1e-14)
    si = jax.eval_shape(dln_tophat_window_dlnx, x)
    assert si.shape == x.shape and si.dtype == _F64


def test_sigma_R_and_dln_sigma_dlnM_contract_and_jax(_mnu_synth: CosmologyGrid) -> None:
    g, r1, r2 = _mnu_synth, lagrangian_radius(_mnu_synth, use_cb=True), r_delta(_mnu_synth, delta_h=200.0)
    for r in (r1, r2):
        sig, sl = sigma_R_and_dln_sigma_dlnM(r, g, use_cb=True)
        assert sig.shape == sl.shape == (g.NMh, g.Nz) and sig.dtype == sl.dtype == _F64
        _ac(sig, sigma_R(r, g, use_cb=True), rtol=1e-14)
    sig1, sl1 = sigma_R_and_dln_sigma_dlnM(r1, g, use_cb=True)
    assert not np.allclose(sig1, sigma_R_and_dln_sigma_dlnM(r1, g, use_cb=False)[0])
    _raises(ValueError, [(lambda: sigma_R_and_dln_sigma_dlnM(jnp.asarray(1.0), g), "1D or 2D"), (lambda: sigma_R_and_dln_sigma_dlnM(jnp.ones((2, 3, 4)), g), "1D or 2D"), (lambda: sigma_R_and_dln_sigma_dlnM(jnp.ones((g.NMh, g.Nz + 1)), g), "second axis")])
    sj, slj = _JIT_SIG(r1, g)
    _ac(sj, sig1, rtol=1e-14), _ac(slj, sl1, rtol=1e-14)
    scales = jnp.array([0.8, 1.0, 1.2], dtype=_F64)
    vs, vsl = _VMAP_SIG(scales, r1, g)
    for i, s in enumerate(scales):
        se, sle = sigma_R_and_dln_sigma_dlnM(r1 * s, g, use_cb=True)
        _ac(vs[i], se, rtol=1e-14), _ac(vsl[i], sle, rtol=1e-14)
    s_i, sl_i = jax.eval_shape(lambda r, gr: sigma_R_and_dln_sigma_dlnM(r, gr, use_cb=True), r1, g)
    assert s_i.shape == sl_i.shape == (g.NMh, g.Nz) and s_i.dtype == sl_i.dtype == _F64


def test_tinker08_multiplicity_hmf_warnings_errors_and_jax(_mnu_synth: CosmologyGrid) -> None:
    g, sig = _mnu_synth, jnp.linspace(0.5, 2.5, _mnu_synth.NMh * _mnu_synth.Nz, dtype=_F64).reshape(_mnu_synth.NMh, _mnu_synth.Nz)
    (fm, hm), uw0 = _cap(lambda: (tinker08_multiplicity(sig, g.z), tinker08_hmf(g)))
    assert uw0 == [] and fm.shape == hm.shape == (g.NMh, g.Nz) and fm.dtype == hm.dtype == _F64 and np.all(np.isfinite(fm)) and np.all(fm > 0.0) and np.all(np.isfinite(hm))
    fs, f1 = tinker08_multiplicity(1.2, 0.5), tinker08_multiplicity(jnp.array([0.8, 1.5, 2.2]), 0.5)
    assert fs.shape == () and f1.shape == (3,) and fs.dtype == f1.dtype == _F64
    for fn in (lambda: tinker08_multiplicity(sig, g.z, delta_h=200.0, delta_wrt="crit", Om_z=g.Ocb_z), lambda: tinker08_hmf(g, delta_h=200.0, delta_wrt="crit"), lambda: tinker08_multiplicity(sig, g.z, delta_h=500.0, delta_wrt="mean"), lambda: tinker08_hmf(g, delta_h=500.0, delta_wrt="mean")):
        with pytest.warns(UserWarning, match="cubic-spline interpolates"):
            out = fn()
        assert out.shape == (g.NMh, g.Nz) and out.dtype == _F64
    for dh in (100.0, 5000.0):
        assert any("outside the calibrated Table 2 domain" in str(w.message) for w in _cap(lambda dh=dh: tinker08_multiplicity(sig, g.z, delta_h=dh, delta_wrt="mean"))[1])
        assert any("outside the calibrated Table 2 domain" in str(w.message) for w in _cap(lambda dh=dh: tinker08_hmf(g, delta_h=dh, delta_wrt="mean"))[1])
    assert _cap(lambda: (tinker08_multiplicity(sig, g.z, delta_h=5000.0, delta_wrt="crit", Om_z=g.Ocb_z, _warn_interp=False), tinker08_hmf(g, delta_h=5000.0, delta_wrt="crit", _warn_interp=False)))[1] == []
    _raises(ValueError, [(lambda: tinker08_multiplicity(sig, g.z, delta_wrt="vir"), "delta_wrt"), (lambda: tinker08_hmf(g, delta_wrt="vir"), "delta_wrt"), (lambda: tinker08_multiplicity(sig, g.z, delta_wrt="crit", Om_z=None), "Om_z")] + [c for dh in (0.0, -200.0, float("nan"), float("inf")) for c in ((lambda dh=dh: tinker08_multiplicity(sig, g.z, delta_h=dh), "delta_h"), (lambda dh=dh: tinker08_hmf(g, delta_h=dh), "delta_h"))])

    # JIT (with _warn_interp False & True), vmap & eval_shape
    em = tinker08_multiplicity(sig, g.z, delta_h=200.0, delta_wrt="crit", Om_z=g.Ocb_z, _warn_interp=False)
    _ac(_JIT_MULT_NOWARN(sig, g.z, g.Ocb_z), em, rtol=1e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _ac(_JIT_MULT_WARN(sig, g.z, g.Ocb_z), em, rtol=1e-14)
    sb, sc = jnp.stack([sig * 0.9, sig, sig * 1.1]), jnp.array([0.85, 1.0, 1.15], dtype=_F64)
    vm, vh = _VMAP_MULT(sb, g.z), _VMAP_T08_HMF(sc, g)
    for i in range(3):
        _ac(vm[i], tinker08_multiplicity(sb[i], g.z, delta_h=200.0, delta_wrt="mean", _warn_interp=False), rtol=1e-14)
        _ac(vh[i], tinker08_hmf(g.with_overrides(pk_cb_grid=g.pk_cb_grid * sc[i]), _warn_interp=False), rtol=1e-14)
    _ac(_JIT_T08_HMF(g), tinker08_hmf(g, _warn_interp=False), rtol=1e-14)
    mi, hi = jax.eval_shape(lambda s, z: tinker08_multiplicity(s, z, _warn_interp=False), sig, g.z), jax.eval_shape(lambda gr: tinker08_hmf(gr, _warn_interp=False), g)
    assert mi.shape == hi.shape == (g.NMh, g.Nz) and mi.dtype == hi.dtype == _F64


def test_compute_halo_structure_bh_override_and_jax(_mnu_synth: CosmologyGrid) -> None:
    g, base = _mnu_synth, compute_halo_structure(_mnu_synth)
    cbh = np.arange(1, g.NMh * g.Nz + 1, dtype=np.float64).reshape(g.NMh, g.Nz) * 0.5
    s1, s2 = compute_halo_structure(g, b_h=cbh), HaloStructure.from_cosmology_grid(g, b_h=cbh)
    assert s1.b_h.dtype == s2.b_h.dtype == _F64
    _eq(s1.b_h, cbh), _eq(s2.b_h, cbh)
    for fn in ("r_delta", "c", "r_s", "nu"):
        _eq(getattr(s1, fn), getattr(base, fn))
    bad_bh = np.ones((g.NMh, g.Nz), dtype=np.float64)
    bad_bh[0, 0] = np.nan
    bsh = ((g.Nz, g.NMh), (g.NMh,), (g.NMh + 1, g.Nz))
    _raises(ValueError, [(lambda sh=sh: compute_halo_structure(g, b_h=np.ones(sh)), "Custom b_h override expected shape") for sh in bsh] + [(lambda sh=sh: HaloStructure.from_cosmology_grid(g, b_h=np.ones(sh)), "Custom b_h override expected shape") for sh in bsh] + [(lambda: compute_halo_structure(g, b_h=bad_bh), "finite")])
    smm = compute_halo_structure(g, use_cb=False)
    assert not np.allclose(base.nu, smm.nu) and not np.allclose(base.b_h, smm.b_h)
    _ac(base.r_delta / smm.r_delta, np.broadcast_to((g.Om_z / g.Ocb_z)[None, :] ** (1.0 / 3.0), base.r_delta.shape), rtol=1e-14)
    _eq(compute_halo_structure(g, mass_def="200c", use_cb=True).r_delta, compute_halo_structure(g, mass_def="200c", use_cb=False).r_delta)
    c2d, c1d = diemer_kravtsov_concentration(g), diemer_kravtsov_concentration(g.with_overrides(dlnpk_dlnk=g.dlnpk_dlnk[:, 0]))
    _ac(c2d[:, 0], c1d[:, 0], rtol=1e-14)
    assert not np.allclose(c2d[:, 1:], c1d[:, 1:])
    bh = jnp.full((g.NMh, g.Nz), 1.75, dtype=_F64)
    es, js, bhb = compute_halo_structure(g, b_h=bh), _JIT_STRUCT_BH(g, bh), jnp.stack([bh * 0.5, bh, bh * 2.0])
    for fn in ("b_h", "c", "nu"):
        _ac(getattr(js, fn), getattr(es, fn), rtol=1e-14)
    vs = _VMAP_STRUCT_BH(bhb, g)
    assert vs.b_h.shape == (3, g.NMh, g.Nz) and vs.b_h.dtype == _F64
    _ac(vs.b_h, bhb, rtol=1e-14)
    si = jax.eval_shape(lambda gr, b: compute_halo_structure(gr, b_h=b), g, bh)
    assert isinstance(si, HaloStructure) and all(getattr(si, fn).shape == (g.NMh, g.Nz) and getattr(si, fn).dtype == _F64 for fn in ("r_delta", "c", "r_s", "nu", "b_h"))


# 4. Legacy SatProfile <-> CAMB Cosmology 2D dlnpk_dlnk interop
def test_satprofile_camb_2d_dlnpk_interop(camb_cosmo_mnu: Cosmology) -> None:
    c, nk, nm, nz, filt_before = camb_cosmo_mnu, camb_cosmo_mnu.k.size, camb_cosmo_mnu.Mh.size, camb_cosmo_mnu.z.size, list(warnings.filters)
    assert c.dlnpk_dlnk.ndim == 2
    sp = SatProfile(c, profile_type="nfw")
    assert list(warnings.filters) == filt_before and sp.u.shape == (nk, nm, nz) and sp.c.shape == sp.rs.shape == sp.bnu.shape == (nm, nz)
    assert all(np.all(np.isfinite(a)) for a in (sp.u, sp.c, sp.rs, sp.bnu)) and np.all(sp.c > 0.0) and np.all(sp.rs > 0.0)
    with pytest.warns(UserWarning, match="f_exp"):
        spm = SatProfile(c, theta=[0.3, 0.5, 1.0], profile_type="mixed")
    assert list(warnings.filters) == filt_before and spm.u.shape == (nk, nm, nz) and np.all(np.isfinite(spm.u))
