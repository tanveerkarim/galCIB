"""Software unit tests for Milestone 4, Unit 1: radial windows & survey pytrees."""

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB import numerics, tracers
from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.numerics.quadrature import simpson_integrate, tail_simpson_weights
from galCIB.tracers import (
    GalaxySurvey, GalaxyWindows, cib_geometric_window, cib_window,
    cmb_lensing_window, galaxy_window, galaxy_windows, mag_alpha_from_s,
    mag_s_from_alpha, magnification_window, normalize_pz,
)

_ac, _eq, _F64 = np.testing.assert_allclose, np.testing.assert_array_equal, jnp.float64

# Reusable module-level JIT / vmap callables (avoid repeated XLA compilation).
_JIT_TAIL = jax.jit(tail_simpson_weights)
_VMAP_TAIL = jax.jit(jax.vmap(tail_simpson_weights))
_JIT_NORM = jax.jit(normalize_pz)
_JIT_GW = jax.jit(galaxy_window, static_argnames=("normalize",))
_JIT_MA = jax.jit(lambda g, n, a, norm: magnification_window(g, n, mag_alpha=a, normalize=norm), static_argnames=("norm",))
_JIT_MS = jax.jit(lambda g, n, s: magnification_window(g, n, mag_s=s))
_JIT_CIB, _JIT_CIB_G, _JIT_CMB = jax.jit(cib_window), jax.jit(cib_geometric_window), jax.jit(cmb_lensing_window)
_JIT_GWS = jax.jit(galaxy_windows, static_argnames=("normalize",))
_JIT_OVR = jax.jit(lambda g, s, a: s.windows(g, mag_alpha=a, normalize=False))
_JIT_M2N = jax.jit(lambda g, p, nt: GalaxySurvey.from_grid(g, dndz_per_deg2_normed=p, Ntot_deg2=nt, normalize=True))
_JIT_M2R = jax.jit(lambda g, p, nt: GalaxySurvey.from_grid(g, dndz_per_deg2_normed=p, Ntot_deg2=nt, normalize=False))
_JIT_TBL = jax.jit(lambda zt, nt, g: GalaxySurvey.from_table(zt, nt, g, kind="dndz_per_deg2"))

_GKEYS = (
    "z", "k", "Mh", "chi", "Hz", "H0", "Om0", "Ode0", "Ob_z", "Om_z", "Ocb0", "Ocb_z",
    "Onu0", "Onu_z", "mnu", "rho_crit", "mean_density0", "mean_cb_density0", "pk_grid",
    "pk_cb_grid", "dlnpk_dlnk", "hmf_grid", "use_little_h", "c_km_s", "chi_star", "Ok0",
)


def _gkw(g: CosmologyGrid, **ovr) -> dict:
    return {k: ovr.get(k, getattr(g, k)) for k in _GKEYS}


def _nz(g: CosmologyGrid) -> jnp.ndarray:
    return jnp.exp(-0.5 * ((g.z - 1.2) / 0.4) ** 2)


def _hf(g: CosmologyGrid, *, to_h: bool, H0: float | None = None) -> dict:
    f = ((float(g.H0) if H0 is None else H0) / 100.0) if to_h else 1.0 / float(g.h)
    out = dict(use_little_h=to_h, k=g.k / f, Mh=g.Mh * f, chi=g.chi * f, pk_grid=g.pk_grid * f**3, pk_cb_grid=g.pk_cb_grid * f**3, hmf_grid=g.hmf_grid / f**3)
    if H0 is not None:
        out["H0"] = H0
    return out


def _cap(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        return fn(), [w for w in rec if issubclass(w.category, UserWarning)]


def _f64(a, shape: tuple[int, ...]) -> None:
    assert a is not None and a.shape == shape and a.dtype == _F64


def _raises(exc, cases):
    for fn, pat in cases:
        with pytest.raises(exc, match=pat):
            fn()


# 1. Public exports & package hygiene
def test_public_exports_and_tracers_hygiene() -> None:
    exp = {"GalaxySurvey", "GalaxyWindows", "cib_geometric_window", "cib_window", "cmb_lensing_window", "galaxy_window", "galaxy_windows", "mag_alpha_from_s", "mag_s_from_alpha", "magnification_window", "normalize_pz"}
    assert exp.issubset(tracers.__all__) and exp.issubset(galCIB.__all__)
    assert all(getattr(galCIB, n) is getattr(tracers, n) for n in exp)
    assert "tail_simpson_weights" in numerics.__all__ and numerics.tail_simpson_weights is tail_simpson_weights
    py_files = sorted((Path(__file__).resolve().parents[2] / "src" / "galCIB" / "tracers").rglob("*.py"))
    assert len(py_files) >= 2
    bad_jax, abs_re = ("jax._src", "jax.experimental", "jax.extend"), re.compile(r"(/global/|/pscratch/|/Users/|/home/)")
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        assert not abs_re.search(src), f"Hardcoded path in {p.name}"
        for node in ast.walk(ast.parse(src, filename=str(p))):
            mods = [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else ([a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for m in mods:
                assert m != "galCIB" and not m.startswith("galCIB."), f"Absolute import {m} in {p.name}:{node.lineno}"
                assert not m.startswith(bad_jax), f"Non-public JAX import {m} in {p.name}:{node.lineno}"


# 2. Cosmology.z_star / chi_star & CosmologyGrid.chi_star / chi_star_mpc
def test_chi_star_contract_and_transitions(
    synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid,
    camb_cosmo_mnu: Cosmology, camb_grid_mnu: CosmologyGrid, camb_grid_mnu_h: CosmologyGrid,
) -> None:
    g0 = CosmologyGrid.from_arrays(**_gkw(synthetic_grid, chi_star=None))
    ch0, aux0 = g0.tree_flatten()
    assert g0.chi_star is None and g0.chi_star_mpc is None and len(ch0) == 31 and ch0[29] is None and ch0[30] is None and len(jax.tree_util.tree_leaves(g0)) == 29
    assert CosmologyGrid.tree_unflatten(aux0, ch0).chi_star is None

    cs = 13870.5
    g1 = CosmologyGrid.from_arrays(**_gkw(synthetic_grid, chi_star=cs))
    ch1, aux1 = g1.tree_flatten()
    assert len(ch1) == 31 and len(jax.tree_util.tree_leaves(g1)) == 30
    _f64(g1.chi_star, ()), _f64(g1.chi_star_mpc, ())
    _ac(float(g1.chi_star_mpc), cs, rtol=0.0, atol=0.0)
    _ac(float(CosmologyGrid.tree_unflatten(aux1, ch1).chi_star), cs, rtol=0.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
        ghs = CosmologyGrid.from_arrays(**_gkw(synthetic_grid_h, chi_star=cs * float(synthetic_grid_h.h)))
    _f64(ghs.chi_star_mpc, ())
    _ac(float(ghs.chi_star_mpc), cs, rtol=1e-14)

    # from_cosmology (use_little_h=False and True)
    assert isinstance(camb_cosmo_mnu.z_star, float) and camb_cosmo_mnu.z_star > 1000.0
    assert isinstance(camb_cosmo_mnu.chi_star, float) and camb_cosmo_mnu.chi_star > 10000.0
    gc = CosmologyGrid.from_cosmology(camb_cosmo_mnu)
    _f64(gc.chi_star, ())
    _ac(float(gc.chi_star), camb_cosmo_mnu.chi_star, rtol=1e-14)
    _ac(float(camb_grid_mnu.chi_star), camb_cosmo_mnu.chi_star, rtol=1e-14)
    _ac(float(camb_grid_mnu_h.chi_star), camb_cosmo_mnu.chi_star * float(camb_cosmo_mnu.h), rtol=1e-13)
    _ac(float(camb_grid_mnu_h.chi_star_mpc), camb_cosmo_mnu.chi_star, rtol=1e-13)

    # with_overrides preserve, override, and unit transitions (with/without H0)
    g, h0 = synthetic_grid.with_overrides(chi_star=13900.0), float(synthetic_grid.h)
    _ac(float(g.with_overrides(mnu=0.0).chi_star), 13900.0, rtol=0.0)
    _ac(float(g.with_overrides(chi_star=14100.0).chi_star), 14100.0, rtol=0.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"use_little_h=True")
        gh, gh70 = g.with_overrides(**_hf(g, to_h=True)), g.with_overrides(**_hf(g, to_h=True, H0=70.0))
        ghx, g0h = g.with_overrides(**_hf(g, to_h=True), chi_star=9500.0), g0.with_overrides(**_hf(g0, to_h=True))
    _ac(float(gh.chi_star), 13900.0 * h0, rtol=1e-14)
    _ac(float(gh70.chi_star), 13900.0 * 0.70, rtol=1e-14)
    _ac(float(ghx.chi_star_mpc), 9500.0 / h0, rtol=1e-14)
    _ac(float(gh.with_overrides(chi_star=9800.0).chi_star_mpc), 9800.0 / float(gh.h), rtol=1e-14)
    _ac(float(gh.with_overrides(**_hf(gh, to_h=False)).chi_star), 13900.0, rtol=1e-14)
    _ac(float(gh.with_overrides(**_hf(gh, to_h=False, H0=72.0)).chi_star), 13900.0, rtol=1e-14)
    assert g0h.chi_star is None and g0h.chi_star_mpc is None

    _raises(ValueError, [(lambda b=b: synthetic_grid.with_overrides(chi_star=b), "chi_star") for b in (jnp.array([1.0, 2.0]), jnp.array([[1.0]]), 0.0, -5.0, float("nan"), float("inf"), float("-inf"))])
    _ac(float(jax.tree_util.tree_map(lambda x: x * 1.0, g).chi_star), 13900.0, rtol=0.0)
    _ac(float(jax.jit(lambda gr: gr.chi_star_mpc)(g)), 13900.0, rtol=0.0)
    batch = jnp.array([12000.0, 13500.0, 15000.0], dtype=_F64)
    csv, wkv = jax.vmap(lambda c: g.with_overrides(chi_star=c).chi_star_mpc)(batch), jax.vmap(lambda c: cmb_lensing_window(g, chi_star=c))(batch)
    _f64(csv, (3,)), _f64(wkv, (3, g.Nz))
    _ac(csv, batch, rtol=1e-13)
    for i in range(3):
        _ac(wkv[i], cmb_lensing_window(g, chi_star=batch[i]), rtol=1e-13)


# 3. Ok0 propagation & non-flat lensing warnings
def test_ok0_propagation_and_nonflat_lensing_warnings(synthetic_grid: CosmologyGrid, camb_cosmo_mnu: Cosmology) -> None:
    assert synthetic_grid.Ok0 == 0.0 and isinstance(camb_cosmo_mnu.Ok0, float)
    gc = CosmologyGrid.from_cosmology(camb_cosmo_mnu)
    assert gc.Ok0 == camb_cosmo_mnu.Ok0 and abs(gc.Ok0) <= 1e-5
    g_ok = CosmologyGrid.from_arrays(**_gkw(synthetic_grid, Ok0=0.01, chi_star=13800.0))
    ch, aux = g_ok.tree_flatten()
    assert len(aux) == 3 and aux[2] == 0.01 and CosmologyGrid.tree_unflatten(aux, ch).Ok0 == 0.01
    assert g_ok.with_overrides(mnu=0.0).Ok0 == 0.01 and g_ok.with_overrides(Ok0=-0.02).Ok0 == -0.02
    _raises(ValueError, [(lambda b=b: synthetic_grid.with_overrides(Ok0=b), "Ok0") for b in (float("nan"), float("inf"), float("-inf"))])
    nz = _nz(synthetic_grid)
    for ok0 in (0.01, -0.01):
        gnf = synthetic_grid.with_overrides(Ok0=ok0, chi_star=13800.0)
        for fn in (lambda: magnification_window(gnf, nz, mag_alpha=1.5), lambda: cmb_lensing_window(gnf)):
            _, uw = _cap(fn)
            assert len(uw) == 1 and "Ok0" in str(uw[0].message) and "flat" in str(uw[0].message)
    for ok0 in (0.0, 1e-6):
        gfl = synthetic_grid.with_overrides(Ok0=ok0, chi_star=13800.0)
        assert len(_cap(lambda: (magnification_window(gfl, nz, mag_alpha=1.5), cmb_lensing_window(gfl)))[1]) == 0


# 4. tail_simpson_weights
def test_tail_simpson_weights_contract() -> None:
    for x in (jnp.array([0.0, 1.5], dtype=_F64), jnp.linspace(0.0, 2.0, 3, dtype=_F64), jnp.linspace(0.0, 2.0, 4, dtype=_F64), jnp.array([0.0, 0.1, 0.35, 0.9, 1.7, 2.5, 4.0], dtype=_F64), jnp.array([0.0, 0.1, 0.35, 0.9, 1.7, 2.5, 3.3, 4.0], dtype=_F64)):
        n, w = x.shape[0], tail_simpson_weights(x)
        _f64(w, (n, n)), _eq(w[jnp.tril_indices(n, k=-1)], 0.0), _eq(w[n - 1, :], 0.0)
        exp = np.zeros(n, dtype=np.float64)
        exp[n - 2 :] = 0.5 * float(x[n - 1] - x[n - 2])
        _ac(w[n - 2, :], exp, rtol=1e-15, atol=0.0)
    bad = (jnp.array(1.0), jnp.ones((2, 3)), jnp.array([]), jnp.array([1.0]), jnp.array([0.0, float("nan"), 2.0]), jnp.array([0.0, 1.0, float("inf")]), jnp.array([0.0, 1.0, 1.0, 2.0]), jnp.array([0.0, 2.0, 1.0, 3.0]), jnp.array([3.0, 2.0, 1.0]))
    _raises(ValueError, [(lambda b=b: tail_simpson_weights(b), None) for b in bad])
    x7 = jnp.linspace(0.1, 3.0, 7, dtype=_F64)
    _ac(_JIT_TAIL(x7), tail_simpson_weights(x7), rtol=1e-13)
    _f64(jax.eval_shape(tail_simpson_weights, x7), (7, 7))
    batch = jnp.stack([x7, 1.5 * x7, 0.5 + 2.0 * x7], axis=0)
    vb = _VMAP_TAIL(batch)
    _f64(vb, (3, 7, 7))
    for i in range(3):
        _ac(vb[i], tail_simpson_weights(batch[i]), rtol=1e-13)


# 5. mag_alpha_from_s / mag_s_from_alpha
def test_mag_slope_conversions_roundtrip() -> None:
    for v in (0.0, 0.4, 1.25, jnp.array(0.6, dtype=_F64), jnp.array([0.0, 0.4, 0.8, 1.2], dtype=_F64)):
        va = jnp.asarray(v, dtype=_F64)
        a, s = mag_alpha_from_s(v), mag_s_from_alpha(mag_alpha_from_s(v))
        _f64(a, va.shape), _f64(s, va.shape)
        _ac(a, 2.5 * va, rtol=1e-15)
        _ac(s, va, rtol=1e-15, atol=1e-15)


# 6. normalize_pz & galaxy_window
def test_normalize_pz_and_galaxy_window_contracts(synthetic_grid: CosmologyGrid) -> None:
    nz, Nz = _nz(synthetic_grid), synthetic_grid.Nz
    pz = normalize_pz(synthetic_grid, nz)
    _f64(pz, (Nz,)), _f64(jax.eval_shape(normalize_pz, synthetic_grid, nz), (Nz,))
    _ac(float(simpson_integrate(pz, synthetic_grid.w_z, axis=0)), 1.0, rtol=1e-14)
    _ac(_JIT_NORM(synthetic_grid, nz), pz, rtol=1e-13)
    _raises(ValueError, [(lambda b=b: normalize_pz(synthetic_grid, b), p) for b, p in ((jnp.ones((Nz, 2)), "1D"), (nz.at[0].set(-1.0), "non-negative"), (nz.at[0].set(jnp.nan), "non-negative"), (nz.at[0].set(jnp.inf), "non-negative"), (jnp.zeros((Nz,)), "positive finite integral"))])

    wg, wgu = galaxy_window(synthetic_grid, nz), galaxy_window(synthetic_grid, nz, normalize=False)
    _f64(wg, (Nz,)), _f64(wgu, (Nz,)), _f64(jax.eval_shape(lambda g, n: galaxy_window(g, n, normalize=True), synthetic_grid, nz), (Nz,))
    _ac(_JIT_GW(synthetic_grid, nz, normalize=True), wg, rtol=1e-13)
    _ac(_JIT_GW(synthetic_grid, nz, normalize=False), wgu, rtol=1e-13)
    nb = jnp.stack([nz, nz**1.5, jnp.ones_like(nz)], axis=0)
    wb = jax.vmap(lambda n: galaxy_window(synthetic_grid, n))(nb)
    _f64(wb, (3, Nz))
    for i in range(3):
        _ac(wb[i], galaxy_window(synthetic_grid, nb[i]), rtol=1e-13)
    _raises(TypeError, [(lambda: galaxy_window(synthetic_grid, nz, normalize=1), "bool")])  # type: ignore[arg-type]
    _raises(ValueError, [(lambda b=b: galaxy_window(synthetic_grid, b), None) for b in (jnp.ones((Nz - 1,)), -nz)])


# 7. magnification_window
def test_magnification_window_contract(synthetic_grid: CosmologyGrid) -> None:
    nz, Nz = _nz(synthetic_grid), synthetic_grid.Nz
    wa, ws = magnification_window(synthetic_grid, nz, mag_alpha=1.5), magnification_window(synthetic_grid, nz, mag_s=0.6)
    _f64(wa, (Nz,)), _f64(jax.eval_shape(lambda g, n, a: magnification_window(g, n, mag_alpha=a), synthetic_grid, nz, 1.5), (Nz,))
    _ac(wa, ws, rtol=1e-13), _ac(wa, magnification_window(synthetic_grid, nz, mag_alpha=jnp.full((Nz,), 1.5)), rtol=1e-13)
    _ac(_JIT_MA(synthetic_grid, nz, 1.5, True), wa, rtol=1e-13), _ac(_JIT_MS(synthetic_grid, nz, 0.6), ws, rtol=1e-13)
    _ac(_JIT_MA(synthetic_grid, nz, 1.5, False), magnification_window(synthetic_grid, nz, mag_alpha=1.5, normalize=False), rtol=1e-13)

    # vmap over scalar alpha and batched 1D alpha(z)
    alphas = jnp.array([0.5, 1.0, 2.0], dtype=_F64)
    zn = (synthetic_grid.z - synthetic_grid.z[0]) / (synthetic_grid.z[-1] - synthetic_grid.z[0])
    azb = jnp.stack([0.5 + 0.4 * zn, 1.2 - 0.3 * zn, 2.0 + 0.1 * zn**2], axis=0)
    wb, wzb = jax.vmap(lambda a: magnification_window(synthetic_grid, nz, mag_alpha=a))(alphas), jax.vmap(lambda az: magnification_window(synthetic_grid, nz, mag_alpha=az))(azb)
    _f64(wb, (3, Nz)), _f64(wzb, (3, Nz))
    for i in range(3):
        _ac(wb[i], magnification_window(synthetic_grid, nz, mag_alpha=alphas[i]), rtol=1e-13)
        _ac(wzb[i], magnification_window(synthetic_grid, nz, mag_alpha=azb[i]), rtol=1e-13)

    _raises(TypeError, [(lambda: magnification_window(synthetic_grid, nz, mag_alpha=1.5, normalize="yes"), "bool")])  # type: ignore[arg-type]
    _raises(ValueError, [
        (lambda: magnification_window(synthetic_grid, nz, mag_alpha=1.5, mag_s=0.6), "both"),
        (lambda: magnification_window(synthetic_grid, nz), "either"),
        (lambda: magnification_window(synthetic_grid, nz, mag_alpha=jnp.ones((2, 2))), "scalar"),
        (lambda: magnification_window(synthetic_grid, nz, mag_alpha=float("nan")), "finite"),
        (lambda: magnification_window(synthetic_grid, nz.at[0].set(-0.1), mag_alpha=1.5), None),
    ])


# 8. cib_window, cib_geometric_window, cmb_lensing_window
def test_cib_and_cmb_lensing_windows_contracts(synthetic_grid: CosmologyGrid) -> None:
    n = synthetic_grid.Nz
    j1 = jnp.linspace(1.0, 2.0, n, dtype=_F64)
    j2 = jnp.stack([j1, 2.0 * j1, 3.0 * j1], axis=0)
    j3 = jnp.stack([j2, 0.5 * j2], axis=0)
    for j in (j1, j2, j3):
        w = cib_window(synthetic_grid, j)
        _f64(w, j.shape), _f64(jax.eval_shape(cib_window, synthetic_grid, j), j.shape)
        _ac(_JIT_CIB(synthetic_grid, j), w, rtol=1e-13)
    _ac(jax.vmap(lambda jj: cib_window(synthetic_grid, jj))(j3), cib_window(synthetic_grid, j3), rtol=1e-13)
    _f64(cib_geometric_window(synthetic_grid), (n,)), _f64(jax.eval_shape(cib_geometric_window, synthetic_grid), (n,))
    _ac(_JIT_CIB_G(synthetic_grid), cib_geometric_window(synthetic_grid), rtol=1e-13)
    _raises(ValueError, [(lambda b=b: cib_window(synthetic_grid, b), "jbar") for b in (jnp.array(1.0), jnp.ones((2, n - 1)))])

    g0, gcs = synthetic_grid.with_overrides(chi_star=None), synthetic_grid.with_overrides(chi_star=13800.0)
    wk = cmb_lensing_window(gcs)
    _f64(wk, (n,)), _f64(jax.eval_shape(cmb_lensing_window, gcs), (n,))
    _ac(_JIT_CMB(gcs), wk, rtol=1e-13), _ac(cmb_lensing_window(g0, chi_star=13800.0), wk, rtol=1e-13)
    _raises(ValueError, [(lambda: cmb_lensing_window(g0), "chi_star")] + [(lambda b=b: cmb_lensing_window(g0, chi_star=b), "chi_star") for b in (jnp.array([13800.0, 14000.0]), 0.0, -50.0, float("nan"), float("inf"))])


# 9. GalaxySurvey.from_grid modes, exclusivity, and Mode-2 1% warning policy
def test_galaxy_survey_from_grid_modes_and_warnings(synthetic_grid: CosmologyGrid) -> None:
    nz, Nz = _nz(synthetic_grid), synthetic_grid.Nz
    pzu, dndz = normalize_pz(synthetic_grid, nz), 250.0 * nz
    s1 = GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2=dndz, mag_alpha=1.4, name="m1")
    assert s1.has_dndz and s1.has_magnification and s1.Nz == Nz and s1.name == "m1"
    _f64(s1.pz, (Nz,)), _f64(s1.mag_alpha, (Nz,)), _f64(s1.dndz_per_deg2, (Nz,)), _f64(s1.Ntot_deg2, ())

    s2 = GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2_normed=pzu, Ntot_deg2=500.0, mag_s=0.6, normalize=True)
    assert s2.has_dndz and s2.has_magnification
    _ac(float(s2.Ntot_deg2), 500.0, rtol=1e-14), _ac(s2.dndz_per_deg2, pzu * 500.0, rtol=1e-13)
    s2s, uw = _cap(lambda: GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2_normed=0.5, Ntot_deg2=400.0, normalize=False))
    assert len(uw) == 1 and "Are you sure" in str(uw[0].message) and s2s.has_dndz and not s2s.has_magnification
    _ac(s2s.pz, 0.5, rtol=0.0, atol=0.0), _ac(s2s.dndz_per_deg2, 200.0, rtol=0.0, atol=0.0)
    _ac(float(s2s.Ntot_deg2), float(simpson_integrate(s2s.dndz_per_deg2, synthetic_grid.w_z, axis=0)), rtol=1e-14)

    # Mode 2: 1% symmetric warning outside [0.99, 1.01], silent inside
    for ip in (0.40, 0.985, 1.02, 2.0):
        for nf in (True, False):
            sm, uw = _cap(lambda p=ip * pzu, n=nf: GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2_normed=p, Ntot_deg2=500.0, normalize=n))
            assert len(uw) == 1 and "Are you sure" in str(uw[0].message)
            _ac(sm.dndz_per_deg2, ip * pzu * 500.0, rtol=1e-14)
            _ac(float(sm.Ntot_deg2), float(simpson_integrate(ip * pzu * 500.0, synthetic_grid.w_z, axis=0)), rtol=1e-14)
            _ac(sm.pz, pzu if nf else ip * pzu, rtol=1e-14)
    for ip in (0.995, 1.0, 1.005):
        sm, uw = _cap(lambda p=ip * pzu: GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2_normed=p, Ntot_deg2=500.0, normalize=True))
        assert len(uw) == 0 and np.allclose(sm.pz, pzu, rtol=1e-14)

    s3 = GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=True)
    assert not s3.has_dndz and not s3.has_magnification and s3.dndz_per_deg2 is None and s3.Ntot_deg2 is None and s3.mag_alpha is None
    _ac(s3.pz, pzu, rtol=1e-14), _ac(GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=False).pz, nz, rtol=1e-15)
    with pytest.raises(FrozenInstanceError):
        s3.name = "mutated"  # type: ignore[misc]
    _raises(ValueError, [(lambda k=k: GalaxySurvey.from_grid(synthetic_grid, **k), p) for k, p in (
        (dict(pz=pzu, dndz_per_deg2=nz), "Cannot specify 'pz'"), (dict(pz=pzu, dndz_per_deg2_normed=pzu, Ntot_deg2=100.0), "Cannot specify 'pz'"),
        (dict(pz=pzu, Ntot_deg2=100.0), "Cannot specify 'pz'"), (dict(), "Provide one of"),
        (dict(dndz_per_deg2_normed=pzu), "Ntot_deg2"), (dict(Ntot_deg2=100.0), "dndz_per_deg2_normed"),
        (dict(dndz_per_deg2=dndz, dndz_per_deg2_normed=pzu, Ntot_deg2=200.0), "Cannot specify 'dndz_per_deg2'"),
        (dict(dndz_per_deg2=dndz, dndz_per_deg2_normed=pzu), "Cannot specify 'dndz_per_deg2'"),
        (dict(dndz_per_deg2=dndz, Ntot_deg2=200.0), "Cannot specify 'dndz_per_deg2'"), (dict(pz=pzu, mag_alpha=1.0, mag_s=0.4), "both"),
    )])
    _raises(TypeError, [(lambda: GalaxySurvey.from_grid(synthetic_grid, pz=pzu, normalize=0), "bool")])  # type: ignore[arg-type]


# 10. GalaxySurvey.from_table & windows() runtime overrides
def test_galaxy_survey_from_table_and_windows_overrides(synthetic_grid: CosmologyGrid) -> None:
    zi, ni = jnp.array([0.8, 1.2, 1.6, 2.0], dtype=_F64), jnp.array([1.0, 3.0, 2.0, 0.5], dtype=_F64)
    out = (synthetic_grid.z < zi[0]) | (synthetic_grid.z > zi[-1])
    assert bool(jnp.any(out))
    sd = GalaxySurvey.from_table(zi, ni, synthetic_grid, kind="dndz_per_deg2")
    assert sd.has_dndz
    _eq(sd.pz[out], 0.0), _eq(sd.dndz_per_deg2[out], 0.0)
    sn, uw = _cap(lambda: GalaxySurvey.from_table(zi, ni, synthetic_grid, kind="dndz_per_deg2_normed", Ntot_deg2=300.0))
    expd = jnp.interp(synthetic_grid.z, zi, ni, left=0.0, right=0.0) * 300.0
    assert len(uw) == 1 and "Are you sure" in str(uw[0].message) and sn.has_dndz
    _eq(sn.pz[out], 0.0), _ac(sn.dndz_per_deg2, expd, rtol=1e-14), _ac(float(sn.Ntot_deg2), float(simpson_integrate(expd, synthetic_grid.w_z, axis=0)), rtol=1e-14)
    sp = GalaxySurvey.from_table(zi, ni, synthetic_grid, kind="pz")
    assert not sp.has_dndz
    _eq(sp.pz[out], 0.0)
    _raises(ValueError, [(lambda zt=zt, nt=nt, k=k: GalaxySurvey.from_table(zt, nt, synthetic_grid, **k), p) for zt, nt, k, p in (
        (zi, ni, dict(kind="unknown"), "kind"), (zi, ni, dict(kind="dndz_per_deg2", Ntot_deg2=200.0), "Cannot specify 'dndz_per_deg2'"),
        (zi, ni, dict(kind="pz", Ntot_deg2=300.0), "Cannot specify 'pz'"), (zi, ni, dict(kind="dndz_per_deg2_normed"), "requires 'Ntot_deg2'"),
        (zi, ni, dict(kind="pz", mag_alpha=1.0, mag_s=0.4), "both"), (jnp.array([10.0, 11.0, 12.0]), jnp.ones(3), dict(kind="pz"), "positive finite integral"),
        (jnp.array([1.0]), jnp.array([1.0]), dict(), "1D"), (jnp.ones((2, 2)), jnp.ones((2, 2)), dict(), "1D"), (zi, ni[:-1], dict(), "shape"),
        (jnp.array([1.0, 1.0, 2.0]), jnp.ones(3), dict(), "strictly increasing"), (jnp.array([2.0, 1.0, 0.5]), jnp.ones(3), dict(), "strictly increasing"),
        (jnp.array([0.5, float("nan"), 1.5]), jnp.ones(3), dict(), "finite"), (zi, ni.at[1].set(-0.2), dict(), "non-negative"), (zi, ni.at[1].set(jnp.inf), dict(), "non-negative"),
    )])

    nz = _nz(synthetic_grid)
    s_no = GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=True)
    w_no = s_no.windows(synthetic_grid)
    assert isinstance(w_no, GalaxyWindows) and not w_no.has_magnification and w_no.Wmu is None and not w_no.use_little_h
    _f64(w_no.Wg, (synthetic_grid.Nz,))
    woa, wos = s_no.windows(synthetic_grid, mag_alpha=2.0), galaxy_windows(synthetic_grid, s_no, mag_s=0.8)
    _f64(woa.Wmu, (synthetic_grid.Nz,)), _ac(woa.Wmu, wos.Wmu, rtol=1e-13), _ac(woa.Wg, w_no.Wg, rtol=1e-15)
    _raises(ValueError, [(lambda: s_no.windows(synthetic_grid, mag_alpha=2.0, mag_s=0.8), "both"), (lambda: galaxy_windows(synthetic_grid, s_no, mag_alpha=2.0, mag_s=0.8), "both")])
    _raises(TypeError, [(lambda: galaxy_windows(synthetic_grid, {"pz": nz}), "GalaxySurvey")])  # type: ignore[arg-type]
    sm = GalaxySurvey.from_grid(synthetic_grid, pz=nz, mag_alpha=1.0, normalize=True)
    _ac(sm.windows(synthetic_grid).Wmu, 0.0, atol=1e-15), _ac(sm.windows(synthetic_grid, mag_alpha=2.0).Wmu, woa.Wmu, rtol=1e-13)


# 11. Traced invalid inputs under jax.jit
def test_traced_invalid_inputs_under_jit(synthetic_grid: CosmologyGrid) -> None:
    pzu = normalize_pz(synthetic_grid, _nz(synthetic_grid))
    for nt in (jnp.asarray(-10.0), jnp.asarray(jnp.inf)):
        sb = _JIT_M2N(synthetic_grid, pzu, nt)
        assert bool(jnp.all(jnp.isnan(sb.dndz_per_deg2))) and bool(jnp.isnan(sb.Ntot_deg2)) and bool(jnp.all(jnp.isnan(sb.pz)))
    sn, oth = _JIT_M2R(synthetic_grid, pzu.at[2].set(-0.25), jnp.asarray(300.0)), jnp.arange(synthetic_grid.Nz) != 2
    assert bool(jnp.isnan(sn.pz[2])) and bool(jnp.isnan(sn.dndz_per_deg2[2])) and bool(jnp.isnan(sn.Ntot_deg2))
    assert bool(jnp.all(jnp.isfinite(sn.pz[oth]))) and bool(jnp.all(jnp.isfinite(sn.dndz_per_deg2[oth])))
    for zt, nt in ((jnp.array([-1.0, 0.8, 1.5, 5.0]), jnp.array([jnp.nan, 1.0, 2.0, 0.5])), (jnp.array([0.8, 1.5, 1.2, 2.0]), jnp.array([1.0, 2.0, 1.5, 0.5]))):
        sb = _JIT_TBL(zt, nt, synthetic_grid)
        assert bool(jnp.all(jnp.isnan(sb.pz))) and bool(jnp.all(jnp.isnan(sb.dndz_per_deg2))) and bool(jnp.isnan(sb.Ntot_deg2))


# 12. Pytree, sentinel tree_unflatten, jit, vmap, and eval_shape for survey & windows
def test_pytree_jit_vmap_eval_shape_survey_and_windows(synthetic_grid: CosmologyGrid) -> None:
    nz, Nz = _nz(synthetic_grid), synthetic_grid.Nz
    sf, sm = GalaxySurvey.from_grid(synthetic_grid, dndz_per_deg2=100.0 * nz, mag_alpha=1.5, name="full"), GalaxySurvey.from_grid(synthetic_grid, pz=nz, normalize=True, name="min")
    for s in (sf, sm):
        rt = GalaxySurvey.tree_unflatten(*reversed(s.tree_flatten()))
        assert (rt.name, rt.has_dndz, rt.has_magnification) == (s.name, s.has_dndz, s.has_magnification)
        _ac(rt.pz, s.pz, rtol=0.0, atol=0.0), _ac(jax.tree_util.tree_map(lambda x: x, s).pz, s.pz, rtol=0.0, atol=0.0)
    wf, wm = sf.windows(synthetic_grid), sm.windows(synthetic_grid)
    for w in (wf, wm):
        rt, wt = GalaxyWindows.tree_unflatten(*reversed(w.tree_flatten())), jax.tree_util.tree_map(lambda x: x * 2.0, w)
        assert (rt.use_little_h, rt.has_magnification) == (w.use_little_h, w.has_magnification)
        _ac(rt.Wg, w.Wg, rtol=0.0, atol=0.0), _ac(wt.Wg, 2.0 * w.Wg, rtol=1e-13)
        if w.Wmu is not None:
            _ac(wt.Wmu, 2.0 * w.Wmu, rtol=1e-13)

    gs, ws, ss = tuple(object() for _ in range(31)), tuple(object() for _ in range(2)), tuple(object() for _ in range(4))
    gu, wu, su = CosmologyGrid.tree_unflatten((True, 299792.458, 0.01), gs), GalaxyWindows.tree_unflatten((True,), ws), GalaxySurvey.tree_unflatten(("sentinel",), ss)  # type: ignore[arg-type]
    assert gu.use_little_h is True and gu.c_km_s == 299792.458 and gu.Ok0 == 0.01 and gu.z is gs[0] and gu.chi_star is gs[29] and gu.pk_nl_grid is gs[30]
    assert wu.use_little_h is True and wu.Wg is ws[0] and wu.Wmu is ws[1]
    assert su.name == "sentinel" and (su.pz, su.mag_alpha, su.dndz_per_deg2, su.Ntot_deg2) == ss

    wjf, wjm = _JIT_GWS(synthetic_grid, sf, normalize=False), _JIT_GWS(synthetic_grid, sm, normalize=False)
    _ac(wjf.Wg, wf.Wg, rtol=1e-13), _ac(wjf.Wmu, wf.Wmu, rtol=1e-13)
    assert wjm.Wmu is None and np.allclose(wjm.Wg, wm.Wg, rtol=1e-13)
    _ac(_JIT_OVR(synthetic_grid, sm, 1.5).Wmu, wf.Wmu, rtol=1e-13)
    sp = jax.eval_shape(galaxy_windows, synthetic_grid, sf)
    _f64(sp.Wg, (Nz,)), _f64(sp.Wmu, (Nz,))
    alphas = jnp.array([0.5, 1.5, 2.5], dtype=_F64)
    wb = jax.vmap(lambda a: sm.windows(synthetic_grid, mag_alpha=a))(alphas)
    _f64(wb.Wg, (3, Nz)), _f64(wb.Wmu, (3, Nz))
    for i in range(3):
        _ac(wb.Wmu[i], sm.windows(synthetic_grid, mag_alpha=alphas[i]).Wmu, rtol=1e-13)
