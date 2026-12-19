"""Software-level unit tests for Step 0 unit, massive-neutrino, and coordinate contracts.

Covers ``CosmologyGrid`` accessors, ``float64`` dtypes, static ``bool`` enforcement,
concrete validation and ``jax.jit`` tracer safety, ``use_little_h=True`` ``UserWarning``
lifecycle and ``stacklevel``, ``halo.structure`` JIT/vmap after ``_density_h_factor``
removal, and AST hygiene on touched ``src/`` files.
"""

import ast
from dataclasses import FrozenInstanceError
import inspect
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

import galCIB
import galCIB.halo.structure as structure_mod
from galCIB.cosmology import Cosmology, CosmologyGrid
from galCIB.halo import (
    HaloStructure, compute_halo_structure, diemer_kravtsov_concentration, lagrangian_radius,
    peak_height_nu, r_delta, sigma_R, sigma_R_and_dln_sigma_dlnM, tinker08_hmf,
)
from galCIB.numerics import enable_x64

_ac, _eq, _F64 = npt.assert_allclose, npt.assert_array_equal, jnp.float64
_TINY_ZS, _TINY_KS = np.array([0.4, 1.0], dtype=np.float64), np.geomspace(1e-2, 1.0, 5, dtype=np.float64)
_TINY_MH, _FAST_KMAX, _H0_DEF = np.geomspace(1e11, 1e14, 3, dtype=np.float64), 1.5, 67.66
_H_FIELDS = ("k", "Mh", "chi", "pk_grid", "pk_cb_grid", "hmf_grid")
_TRACED_KEYS = ("z", "k", "Mh", "chi", "Hz", "H0", "Om0", "Ode0", "Ob_z", "Om_z", "rho_crit", "mean_density0", "pk_grid", "pk_cb_grid", "dlnpk_dlnk", "hmf_grid", "Ocb0", "Onu0", "Ocb_z", "Onu_z", "mean_cb_density0", "mnu")
_ACCESSOR_PROPS = ("density_h_factor", "Mh_msun", "log10Mh_msun", "k_mpc_inv", "chi_mpc", "dchi_dz_mpc", "rho_crit_grid", "rho_crit_comoving_grid", "mean_density0_grid", "mean_cb_density0_grid", "H0_over_c_grid", "Ez")
_INV_PROPS = ("Mh_msun", "log10Mh_msun", "k_mpc_inv", "chi_mpc", "dchi_dz_mpc", "Ez")
_SELECTORS = ("matter_density0_grid", "matter_pk_grid", "matter_omega_z", "baryon_fraction")
_BAD_BOOLS = (0, 1, "cb", "", "True", None, 1.0, [True], np.bool_(True), np.bool_(False), jnp.array(True), jnp.array(False))
_BAD_H_FLAGS = ("False", "True", 0, 1, None, np.bool_(False), np.bool_(True), jnp.array(False), jnp.array(True))
_TOUCHED_SRC = (Path("cosmology/grid.py"), Path("cosmology/cosmology.py"), Path("halo/structure.py"))
_BAD_JAX, _THIS_FILE = ("_src", "experimental", "extend"), Path(__file__).resolve()


def _mk_kw(nz: int = 3, nk: int = 6, nm: int = 4, *, massive_nu: bool = True, c_km_s: float = 299792.458) -> dict:
    z, k, mh = np.linspace(0.2, 1.4, nz), np.geomspace(1e-2, 10.0, nk), np.geomspace(1e11, 1e14, nm)
    pk, sk = (5e3 * (k / 0.05) ** (-1.5))[:, None] / ((1.0 + z[None, :]) ** 2), np.linspace(0.8, -2.2, nk, dtype=np.float64)
    kw: dict = dict(
        z=z, k=k, Mh=mh, chi=800.0 + 1800.0 * z, Hz=_H0_DEF * np.sqrt(0.3111 * (1.0 + z) ** 3 + 0.6889),
        H0=_H0_DEF, Om0=0.3111 if massive_nu else 0.30966, Ode0=0.6889 if massive_nu else 0.69034,
        Ob_z=np.linspace(0.06, 0.12, nz), Om_z=np.linspace(0.45, 0.85, nz), rho_crit=np.linspace(1.5e11, 5.0e11, nz),
        mean_density0=3.95e10, pk_grid=pk, dlnpk_dlnk=sk[:, None] - 0.05 * z[None, :],
        hmf_grid=np.full((nm, nz), 1e-4), use_little_h=False, c_km_s=c_km_s,
    )
    if massive_nu:
        kw.update(pk_cb_grid=pk * 1.04, Ocb0=0.30966, Onu0=0.00144, Ocb_z=np.linspace(0.448, 0.846, nz), Onu_z=np.linspace(0.002, 0.004, nz), mean_cb_density0=3.93e10, mnu=0.06)
    return kw


def _to_h_kw(pkw: dict) -> dict:
    h, out = float(pkw["H0"]) / 100.0, dict(pkw, use_little_h=True)
    for f, fac in (("k", 1.0 / h), ("Mh", h), ("chi", h), ("pk_grid", h**3), ("pk_cb_grid", h**3), ("hmf_grid", h**-3)):
        if f in pkw:
            out[f] = np.asarray(pkw[f], dtype=np.float64) * fac
    return out


def _cap(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        return fn(), rec


def _f64(arr, shape: tuple[int, ...], label: str = "") -> None:
    assert isinstance(arr, jax.Array) and arr.shape == shape and arr.dtype == _F64, f"{label}: {type(arr)} {arr.shape} {arr.dtype}"


def _raises(exc, cases) -> None:
    for fn, pat in cases:
        with pytest.raises(exc, match=pat):
            fn()


def _assert_little_h_warn(rec, line: int) -> None:
    hits = [w for w in rec if issubclass(w.category, UserWarning) and "use_little_h=True" in str(w.message)]
    assert len(hits) == 1 and hits[0].lineno == line and Path(hits[0].filename).resolve() == _THIS_FILE


def _bundle(gr: CosmologyGrid) -> tuple[jax.Array, ...]:
    return (*(getattr(gr, p) for p in _ACCESSOR_PROPS), *(getattr(gr, m)(use_cb=u) for m in _SELECTORS for u in (True, False)))


# Module-level JIT / vmap helpers (avoid repeated XLA compilation).
_JIT_BUNDLE = jax.jit(_bundle)
_VMAP_BUNDLE_SC = jax.jit(lambda sc, g: jax.vmap(lambda s: _bundle(g.with_overrides(Hz=g.Hz * s, rho_crit=g.rho_crit * s)))(sc))
_VMAP_BUNDLE_ST = jax.jit(jax.vmap(_bundle))
_JIT_RL = jax.jit(lagrangian_radius, static_argnames=("use_cb",))
_VMAP_RL = jax.jit(lambda sc, g, u: jax.vmap(lambda s: lagrangian_radius(g.with_overrides(Mh=g.Mh * s), use_cb=u))(sc), static_argnums=(2,))
_JIT_RD = jax.jit(lambda g, c: r_delta(g, delta_h=200.0, comoving_radius=c), static_argnums=(1,))
_VMAP_RD = jax.jit(lambda sc, g, c: jax.vmap(lambda s: r_delta(g.with_overrides(rho_crit=g.rho_crit * s), delta_h=200.0, comoving_radius=c))(sc), static_argnums=(2,))
_JIT_HMF = jax.jit(lambda g, d, u: tinker08_hmf(g, delta_wrt=d, use_cb=u, _warn_interp=False), static_argnums=(1, 2))
_VMAP_HMF = jax.jit(lambda sc, g, d, u: jax.vmap(lambda s: tinker08_hmf(g.with_overrides(pk_grid=g.pk_grid * s, pk_cb_grid=g.pk_cb_grid * s), delta_wrt=d, use_cb=u, _warn_interp=False))(sc), static_argnums=(2, 3))
_JIT_HS = jax.jit(compute_halo_structure, static_argnames=("delta_wrt", "use_cb"))
_VMAP_HS = jax.jit(lambda sc, g, d, u: jax.vmap(lambda s: compute_halo_structure(g.with_overrides(pk_grid=g.pk_grid * s, pk_cb_grid=g.pk_cb_grid * s), delta_wrt=d, use_cb=u))(sc), static_argnums=(2, 3))


@pytest.fixture(scope="module")
def grid_pair() -> tuple[CosmologyGrid, CosmologyGrid]:
    enable_x64()
    pkw = _mk_kw(massive_nu=True)
    return CosmologyGrid.from_arrays(**pkw), _cap(lambda: CosmologyGrid.from_arrays(**_to_h_kw(pkw)))[0]


@pytest.fixture(scope="module")
def massless_grid_pair() -> tuple[CosmologyGrid, CosmologyGrid]:
    enable_x64()
    pkw = _mk_kw(massive_nu=False)
    return CosmologyGrid.from_arrays(**pkw), _cap(lambda: CosmologyGrid.from_arrays(**_to_h_kw(pkw)))[0]


# 1. CosmologyGrid accessors: shapes, dtypes, h-invariance, selectors, AD safety, JAX
def test_grid_accessors_shapes_dtypes_and_invariance(
    grid_pair, synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid,
    camb_grid_mnu: CosmologyGrid, camb_grid_mnu_h: CosmologyGrid,
) -> None:
    g_p, g_h = grid_pair
    h, nz, nk, nm = float(g_p.h), g_p.Nz, g_p.Nk, g_p.NMh
    sh_map = {"density_h_factor": (), "Mh_msun": (nm,), "log10Mh_msun": (nm,), "k_mpc_inv": (nk,), "chi_mpc": (nz,), "dchi_dz_mpc": (nz,), "rho_crit_grid": (nz,), "rho_crit_comoving_grid": (nz,), "mean_density0_grid": (), "mean_cb_density0_grid": (), "H0_over_c_grid": (), "Ez": (nz,)}
    for g in (g_p, g_h):
        for prop, sh in sh_map.items():
            _f64(getattr(g, prop), sh, f"{prop} (use_little_h={g.use_little_h})")
    _ac(float(g_p.density_h_factor), 1.0, rtol=1e-15), _ac(float(g_h.density_h_factor), 1.0 / (h * h), rtol=1e-15)
    for gp, gh, tol in ((g_p, g_h, 1e-14), (synthetic_grid, synthetic_grid_h, 1e-14), (camb_grid_mnu, camb_grid_mnu_h, 1e-12)):
        for prop in _INV_PROPS:
            _ac(getattr(gh, prop), getattr(gp, prop), rtol=tol, err_msg=f"{prop} not h-invariant")

    # Consistency identities + little-h H0_over_c_grid = 100/c exact zero grad + custom c_km_s
    for a, b, tol in (
        (g_h.log10Mh_msun, np.log10(np.asarray(g_h.Mh_msun)), 1e-14), (g_p.Ez, g_p.Hz / g_p.H0, 1e-15),
        (g_p.rho_crit_grid, g_p.rho_crit, 1e-15), (g_h.rho_crit_grid, g_p.rho_crit / (h * h), 1e-14),
        (g_p.rho_crit_comoving_grid, g_p.rho_crit / ((1.0 + g_p.z) ** 3), 1e-15),
        (g_h.rho_crit_comoving_grid, g_p.rho_crit_comoving_grid / (h * h), 1e-14),
        (float(g_p.mean_density0_grid), float(g_p.mean_density0), 1e-15),
        (float(g_h.mean_density0_grid), float(g_p.mean_density0) / (h * h), 1e-14),
        (float(g_p.mean_cb_density0_grid), float(g_p.mean_cb_density0), 1e-15),
        (float(g_h.mean_cb_density0_grid), float(g_p.mean_cb_density0) / (h * h), 1e-14),
        (float(g_p.H0_over_c_grid), float(g_p.H0) / g_p.c_km_s, 1e-15),
        (float(g_h.H0_over_c_grid), 100.0 / g_h.c_km_s, 1e-14),
        (g_h.H0_over_c_grid * g_h.chi, g_p.H0_over_c_grid * g_p.chi, 1e-14),
    ):
        _ac(a, b, rtol=tol)
    assert float(jax.grad(lambda h0: g_h.with_overrides(H0=h0).H0_over_c_grid)(g_h.H0)) == 0.0
    c_kw = _mk_kw(massive_nu=False, c_km_s=300000.0)
    gc_p, gc_h = CosmologyGrid.from_arrays(**c_kw), _cap(lambda: CosmologyGrid.from_arrays(**_to_h_kw(c_kw)))[0]
    _ac(float(gc_p.H0_over_c_grid), _H0_DEF / 300000.0, rtol=1e-15), _ac(float(gc_h.H0_over_c_grid), 100.0 / 300000.0, rtol=1e-14)


def test_matter_selectors_defaults_and_massless_limit(
    grid_pair, massless_grid_pair, camb_grid_mnu: CosmologyGrid, camb_grid_mnu_h: CosmologyGrid,
) -> None:
    g_p, g_h = grid_pair
    nz, nk = g_p.Nz, g_p.Nk
    for u in (True, False):
        for g in (g_p, g_h):
            rho0, pk, om, fb = g.matter_density0_grid(use_cb=u), g.matter_pk_grid(use_cb=u), g.matter_omega_z(use_cb=u), g.baryon_fraction(use_cb=u)
            _f64(rho0, ()), _f64(pk, (nk, nz)), _f64(om, (nz,)), _f64(fb, (nz,))
            exp_om = g.Ocb_z if u else g.Om_z
            _ac(rho0, g.mean_cb_density0_grid if u else g.mean_density0_grid, rtol=1e-15)
            _ac(pk, g.pk_cb_grid if u else g.pk_grid, rtol=1e-15), _ac(om, exp_om, rtol=1e-15), _ac(fb, g.Ob_z / exp_om, rtol=1e-15)
        for gp, gh, tol in ((g_p, g_h, 1e-14), (camb_grid_mnu, camb_grid_mnu_h, 1e-10)):
            hg = float(gp.h)
            _ac(float(gh.matter_density0_grid(use_cb=u)), float(gp.matter_density0_grid(use_cb=u)) / (hg * hg), rtol=tol)
            _ac(gh.matter_pk_grid(use_cb=u), gp.matter_pk_grid(use_cb=u) * (hg**3), rtol=tol)
            _ac(gh.matter_omega_z(use_cb=u), gp.matter_omega_z(use_cb=u), rtol=tol)
            _ac(gh.baryon_fraction(use_cb=u), gp.baryon_fraction(use_cb=u), rtol=tol)
    for g_mnu in (g_p, camb_grid_mnu):
        for name in _SELECTORS:
            fn = getattr(g_mnu, name)
            _eq(fn(), fn(use_cb=True))
            assert not np.allclose(np.asarray(fn(use_cb=True)), np.asarray(fn(use_cb=False)))
    g_zero, _ = massless_grid_pair
    for name in _SELECTORS:
        fn = getattr(g_zero, name)
        _ac(fn(use_cb=True), fn(use_cb=False), rtol=1e-15)


def test_baryon_fraction_ad_safety_and_accessors_jax(grid_pair) -> None:
    g_p, _ = grid_pair
    with pytest.raises(FrozenInstanceError):
        g_p.use_little_h = True  # type: ignore[misc]
    ch0, td = jax.tree_util.tree_flatten(g_p)
    fnames = [f.name for f in g_p.__dataclass_fields__.values()][: len(ch0)]
    ob_i = fnames.index("Ob_z")
    for u in (True, False):
        di = fnames.index("Ocb_z" if u else "Om_z")

        def loss_valid(ob_z, den_z, _di: int = di, _u: bool = u):
            ch = list(ch0)
            ch[ob_i], ch[_di] = ob_z, den_z
            fb = jax.tree_util.tree_unflatten(td, ch).baryon_fraction(use_cb=_u)
            return jnp.sum(jnp.where((den_z > 0.0) & jnp.isfinite(den_z) & jnp.isfinite(ob_z), fb, 0.0))

        for ob_in, den_in in ((g_p.Ob_z, jnp.array([0.0, 0.65, 0.85], dtype=_F64)), (jnp.array([jnp.inf, 0.09, 0.12], dtype=_F64), jnp.array([0.45, 0.65, 0.85], dtype=_F64))):
            ch = list(ch0)
            ch[ob_i], ch[di] = ob_in, den_in
            fb = jax.tree_util.tree_unflatten(td, ch).baryon_fraction(use_cb=u)
            assert bool(jnp.isnan(fb[0])) and bool(jnp.all(jnp.isfinite(fb[1:])))
            g_ob, g_den = jax.grad(loss_valid, argnums=(0, 1))(ob_in, den_in)
            _f64(g_ob, g_p.Ob_z.shape), _f64(g_den, den_in.shape)
            assert bool(jnp.all(jnp.isfinite(g_ob))) and bool(jnp.all(jnp.isfinite(g_den))) and float(g_ob[0]) == 0.0 and float(g_den[0]) == 0.0
            _ac(g_ob[1:], 1.0 / den_in[1:], rtol=1e-14), _ac(g_den[1:], -ob_in[1:] / (den_in[1:] ** 2), rtol=1e-14)

    scales = jnp.array([0.9, 1.0, 1.15], dtype=_F64)
    for g in grid_pair:
        eager, jitted, shapes = _bundle(g), _JIT_BUNDLE(g), jax.eval_shape(_bundle, g)
        for e, j, s in zip(eager, jitted, shapes, strict=True):
            _ac(j, e, rtol=1e-14)
            assert s.shape == e.shape and s.dtype == _F64
        vm_sc, vm_st = _VMAP_BUNDLE_SC(scales, g), _VMAP_BUNDLE_ST(jax.tree_util.tree_map(lambda x: jnp.stack([x, x], axis=0), g))
        for i, sc in enumerate(scales):
            for va, ra in zip(vm_sc, _bundle(g.with_overrides(Hz=g.Hz * sc, rho_crit=g.rho_crit * sc)), strict=True):
                _ac(va[i], ra, rtol=1e-14)
        for va, ea in zip(vm_st, eager, strict=True):
            assert va.shape == (2, *ea.shape) and va.dtype == _F64
            _ac(va[0], ea, rtol=1e-15)


# 2. Strict static bool type enforcement on use_cb and use_little_h
def test_strict_static_bool_enforcement(grid_pair) -> None:
    g_p, _ = grid_pair
    for name in _SELECTORS:
        fn = getattr(g_p, name)
        with pytest.raises(TypeError):
            fn(True)  # keyword-only
        _raises(TypeError, [(lambda b=b, f=fn: f(use_cb=b), "use_cb must be a bool") for b in _BAD_BOOLS])
    rl = lagrangian_radius(g_p)
    hfns = (lambda u: lagrangian_radius(g_p, use_cb=u), lambda u: sigma_R(rl, g_p, use_cb=u), lambda u: sigma_R_and_dln_sigma_dlnM(rl, g_p, use_cb=u), lambda u: peak_height_nu(g_p, use_cb=u), lambda u: tinker08_hmf(g_p, use_cb=u), lambda u: diemer_kravtsov_concentration(g_p, use_cb=u), lambda u: compute_halo_structure(g_p, use_cb=u))
    _raises(TypeError, [(lambda b=b, f=f: f(b), "use_cb must be a bool") for b in (0, 1, "cb", None, jnp.array(True)) for f in hfns])
    _raises(TypeError, [c for bf in _BAD_H_FLAGS for c in (
        (lambda b=bf: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18_massless", use_little_h=b), "use_little_h must be a bool"),
        (lambda b=bf: CosmologyGrid.from_arrays(**{**_mk_kw(massive_nu=False), "use_little_h": b}), "use_little_h must be a bool"),
        (lambda b=bf: g_p.with_overrides(use_little_h=b), "use_little_h must be a bool"),
    )])


# 3. Concrete validation in CosmologyGrid.from_arrays & jit tracer-safety
def test_grid_concrete_validation_errors(grid_pair) -> None:
    enable_x64()
    g_p, _ = grid_pair
    groups = (
        ("z", ([-1.0, 0.5, 1.0], [-1.5, 0.5, 1.0], [np.nan, 0.5, 1.0], [0.2, np.inf, 1.0], [0.2, -np.inf, 1.0]), r"CosmologyGrid\.z must be finite and > -1"),
        ("Ob_z", ([-1e-6, 0.05, 0.1], [0.05, np.nan, 0.1], [0.05, np.inf, 0.1], [0.05, -np.inf, 0.1]), r"CosmologyGrid\.Ob_z must be finite and >= 0"),
        ("Om_z", ([0.0, 0.5, 0.8], [-0.1, 0.5, 0.8], [0.3, np.nan, 0.8], [0.3, np.inf, 0.8], [0.3, -np.inf, 0.8]), r"CosmologyGrid\.Om_z must be finite and strictly positive"),
        ("rho_crit", ([0.0, 2e11, 4e11], [-1e11, 2e11, 4e11], [1e11, np.nan, 4e11], [1e11, np.inf, 4e11], [1e11, -np.inf, 4e11]), r"CosmologyGrid\.rho_crit must be finite and strictly positive"),
        ("c_km_s", (0.0, -299792.458, np.nan, np.inf, -np.inf), r"CosmologyGrid\.c_km_s must be finite and strictly positive"),
    )
    nonfinite = (("k", [1e-2, np.nan, 0.1, 0.5, 2.0, 10.0]), ("Mh", [1e11, np.inf, 1e13, 1e14]), ("chi", [800.0, np.nan, 3000.0]), ("Hz", [70.0, np.inf, 150.0]), ("H0", np.nan), ("Om0", np.inf), ("Ocb0", np.nan), ("Onu0", np.nan), ("mean_density0", np.nan), ("mean_cb_density0", np.inf), ("Ocb_z", [0.4, np.nan, 0.8]), ("Onu_z", [0.002, np.inf, 0.004]), ("mnu", np.nan))
    _raises(ValueError, [(lambda f=f, v=v: CosmologyGrid.from_arrays(**{**_mk_kw(), f: v if np.ndim(v) == 0 else np.array(v, dtype=np.float64)}), pat) for f, vals, pat in groups for v in vals] + [(lambda f=f, v=v: CosmologyGrid.from_arrays(**{**_mk_kw(), f: v if np.ndim(v) == 0 else np.array(v, dtype=np.float64)}), rf"CosmologyGrid\.{f}") for f, v in nonfinite])
    g_ok = CosmologyGrid.from_arrays(**{**_mk_kw(massive_nu=False), "z": np.array([-0.25, 0.0, 0.5]), "Ob_z": np.array([0.0, 0.05, 0.1])})
    assert g_ok.Nz == 3 and float(g_ok.baryon_fraction(use_cb=True)[0]) == 0.0 and bool(jnp.all(jnp.isfinite(g_ok.rho_crit_comoving_grid)))
    bad_ocb = {**_mk_kw(), "Ocb_z": np.asarray(_mk_kw()["Om_z"]) * 1.05, "Onu_z": np.full(3, 0.002)}
    _raises(ValueError, [(lambda: CosmologyGrid.from_arrays(**bad_ocb), r"CosmologyGrid\.Ocb_z must be <= Om_z"), (lambda: g_p.with_overrides(Ocb_z=g_p.Om_z * 1.05), r"CosmologyGrid\.Ocb_z must be <= Om_z")])


def test_grid_from_arrays_tracer_safety_and_jax_transforms() -> None:
    enable_x64()
    kw = _mk_kw(massive_nu=True)
    _raises(ValueError, [
        (lambda: jax.jit(lambda z_tr: CosmologyGrid.from_arrays(**{**kw, "z": z_tr, "rho_crit": np.array([-1.0, 2e11, 4e11])}))(jnp.asarray(kw["z"], dtype=_F64)), r"CosmologyGrid\.rho_crit must be finite and strictly positive"),
        (lambda: jax.jit(lambda chi_tr: CosmologyGrid.from_arrays(**{**kw, "chi": chi_tr, "Ocb_z": kw["Om_z"] * 1.1}))(jnp.asarray(kw["chi"], dtype=_F64)), r"CosmologyGrid\.Ocb_z must be <= Om_z"),
    ])

    def build(*vals):
        return CosmologyGrid.from_arrays(**dict(zip(_TRACED_KEYS, vals, strict=True)), use_little_h=False)

    def build_vm(hzi, rhoi):
        return CosmologyGrid.from_arrays(**{**kw, "Hz": hzi, "rho_crit": rhoi})

    def scalar_obj(z, hz, ob_z, ocb_z, rho_c):
        g = CosmologyGrid.from_arrays(**{**kw, "z": z, "Hz": hz, "Ob_z": ob_z, "Ocb_z": ocb_z, "rho_crit": rho_c})
        return jnp.sum(g.Ez + g.baryon_fraction(use_cb=True) + g.rho_crit_comoving_grid * 1e-11)

    traced_in = tuple(jnp.asarray(kw[k], dtype=_F64) for k in _TRACED_KEYS)
    for e_leaf, j_leaf in zip(jax.tree_util.tree_leaves(build(*traced_in)), jax.tree_util.tree_leaves(jax.jit(build)(*traced_in)), strict=True):
        _ac(j_leaf, e_leaf, rtol=1e-14)
        assert j_leaf.dtype == _F64
    scales = jnp.array([0.85, 1.0, 1.2], dtype=_F64)
    hz_b, rho_b = scales[:, None] * jnp.asarray(kw["Hz"], dtype=_F64)[None, :], (scales[:, None] ** 2) * jnp.asarray(kw["rho_crit"], dtype=_F64)[None, :]
    vm_g = jax.vmap(build_vm)(hz_b, rho_b)
    assert vm_g.Hz.shape == vm_g.rho_crit.shape == (3, kw["z"].size)
    for i in range(3):
        ref_i = build_vm(hz_b[i], rho_b[i])
        for attr in ("Ez", "rho_crit_comoving_grid", "dchi_dz"):
            _ac(getattr(vm_g, attr)[i], getattr(ref_i, attr), rtol=1e-14)
    grads = jax.jit(jax.grad(scalar_obj, argnums=(0, 1, 2, 3, 4)))(*(jnp.asarray(kw[k], dtype=_F64) for k in ("z", "Hz", "Ob_z", "Ocb_z", "rho_crit")))
    assert all(gr.dtype == _F64 and bool(jnp.all(jnp.isfinite(gr))) for gr in grads)


# 4. use_little_h=True UserWarning lifecycle & stacklevel contract
def test_use_little_h_warning_init_and_from_arrays(camb_cosmo_mnu: Cosmology) -> None:
    enable_x64()
    custom_hmf = np.full((_TINY_MH.size, _TINY_ZS.size), 1e-4, dtype=np.float64)
    c_p, w_p = _cap(lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18_massless", use_little_h=False, hmf_grid=custom_hmf, camb_kmax=_FAST_KMAX))
    assert w_p == []
    with warnings.catch_warnings(record=True) as w_h:
        warnings.simplefilter("always")
        c_line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        c_h = Cosmology(_TINY_ZS, _TINY_KS / c_p.h, _TINY_MH * c_p.h, preset="planck18_massless", use_little_h=True, hmf_grid=custom_hmf, camb_kmax=_FAST_KMAX)
    _assert_little_h_warn(w_h, c_line)
    (g1, g2, g3, g4), w_dup = _cap(lambda: (c_h.to_jax_grid(), CosmologyGrid.from_cosmology(c_h), camb_cosmo_mnu.to_jax_grid(), CosmologyGrid.from_cosmology(camb_cosmo_mnu)))
    assert w_dup == [] and (g1.use_little_h, g2.use_little_h, g3.use_little_h, g4.use_little_h) == (True, True, False, False)
    pkw = _mk_kw(massive_nu=False)
    assert _cap(lambda: CosmologyGrid.from_arrays(**pkw))[1] == []
    with warnings.catch_warnings(record=True) as w_arr:
        warnings.simplefilter("always")
        a_line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        g_arr = CosmologyGrid.from_arrays(**_to_h_kw(pkw))
    assert g_arr.use_little_h is True and len(w_arr) == 1
    _assert_little_h_warn(w_arr, a_line)


def test_use_little_h_no_warning_on_failures_and_override_transitions(grid_pair) -> None:
    g_p, g_h = grid_pair
    h_kw = _to_h_kw(_mk_kw(massive_nu=False))
    nz, h_ovr, p_ovr = h_kw["z"].size, {f: getattr(g_h, f) for f in _H_FIELDS}, {f: getattr(g_p, f) for f in _H_FIELDS}
    with warnings.catch_warnings(record=True) as w_fail:
        warnings.simplefilter("always")
        _raises(ValueError, [
            (lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="nonexistent_preset", use_little_h=True), "Unknown cosmology preset"),
            (lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18_massless", use_little_h=True, hmf_grid=np.ones((2, 2))), "Custom hmf_grid expected shape"),
            (lambda: Cosmology(_TINY_ZS, _TINY_KS, _TINY_MH, preset="planck18_massless", mnu=-0.1, use_little_h=True), "mnu must be finite and >= 0"),
            (lambda: CosmologyGrid.from_arrays(**h_kw, dchi_dz=np.ones(nz + 1)), r"CosmologyGrid\.dchi_dz expected shape"),
            (lambda: CosmologyGrid.from_arrays(**h_kw, geom_factor=np.ones(nz + 1)), r"CosmologyGrid\.geom_factor expected shape"),
            (lambda: CosmologyGrid.from_arrays(**h_kw, w_z=np.ones(nz + 1)), "Quadrature weight shapes mismatch"),
            (lambda: CosmologyGrid.from_arrays(**{**h_kw, "rho_crit": np.array([-1.0, 2e11, 4e11])}), r"CosmologyGrid\.rho_crit"),
            (lambda: g_p.with_overrides(use_little_h=True), "Changing use_little_h.*missing"),
            (lambda: g_h.with_overrides(use_little_h=False), "Changing use_little_h.*missing"),
        ] + [c for om in _H_FIELDS for c in (
            (lambda o=om: g_p.with_overrides(use_little_h=True, **{k: v for k, v in h_ovr.items() if k != o}), om),
            (lambda o=om: g_h.with_overrides(use_little_h=False, **{k: v for k, v in p_ovr.items() if k != o}), om),
        )])
    assert w_fail == [], f"Unexpected warnings on rejected calls: {w_fail}"
    with warnings.catch_warnings(record=True) as w_f2t:
        warnings.simplefilter("always")
        s_line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        g_sw = g_p.with_overrides(use_little_h=True, **h_ovr)
    assert g_sw.use_little_h is True and len(w_f2t) == 1
    _assert_little_h_warn(w_f2t, s_line)
    res, w_q = _cap(lambda: (g_h.with_overrides(Hz=g_h.Hz * 1.01), g_h.with_overrides(use_little_h=True, Hz=g_h.Hz * 1.02), g_p.with_overrides(Hz=g_p.Hz * 1.01), g_p.with_overrides(use_little_h=False, Hz=g_p.Hz * 1.02), g_h.with_overrides(use_little_h=False, **p_ovr)))
    assert w_q == [] and [g.use_little_h for g in res] == [True, True, False, False, False]


def test_use_little_h_zero_warnings_under_jax_transforms(grid_pair) -> None:
    _, g_h = grid_pair
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ch, aux = jax.tree_util.tree_flatten(g_h)
        assert jax.tree_util.tree_unflatten(aux, ch).use_little_h is True and jax.tree_util.tree_map(lambda x: x * 1.0, g_h).use_little_h is True
        jit_out = jax.jit(lambda g: (g.Mh_msun, g.rho_crit_comoving_grid, g.H0_over_c_grid, g.baryon_fraction(use_cb=True)))(g_h)
        assert all(bool(jnp.all(jnp.isfinite(a))) for a in jit_out)
        assert isinstance(jax.grad(lambda g: jnp.sum(g.Mh_msun) + jnp.sum(g.rho_crit_comoving_grid) * 1e-11)(g_h), CosmologyGrid)
        assert bool(jnp.isfinite(jax.grad(lambda h0: jnp.sum(g_h.with_overrides(H0=h0).chi_mpc))(g_h.H0)))
        assert jax.vmap(lambda s: g_h.with_overrides(Hz=g_h.Hz * s).Ez)(jnp.array([0.9, 1.0, 1.1], dtype=_F64)).shape == (3, g_h.Nz)
        assert jax.vmap(lambda g: g.Mh_msun)(jax.tree_util.tree_map(lambda x: jnp.stack([x, x], axis=0), g_h)).shape == (2, g_h.NMh)
        ev = jax.eval_shape(lambda g: (g.Mh_msun, g.rho_crit_grid, g.matter_pk_grid(use_cb=True)), g_h)
        assert [(a.shape, a.dtype) for a in ev] == [((g_h.NMh,), _F64), ((g_h.Nz,), _F64), ((g_h.Nk, g_h.Nz), _F64)]
    assert caught == [], f"Unexpected warnings during JAX transforms: {caught}"


# 5. halo.structure: _density_h_factor removal & jit/vmap/cross-basis execution
def test_density_h_factor_removed_from_halo_structure() -> None:
    assert not hasattr(structure_mod, "_density_h_factor") and "_density_h_factor" not in dir(structure_mod)
    src_path = Path(structure_mod.__file__).resolve()
    source = src_path.read_text(encoding="utf-8")
    defs = {n.name for n in ast.walk(ast.parse(source, filename=str(src_path))) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    assert "_density_h_factor" not in defs and "_density_h_factor" not in source


def test_halo_structure_jit_vmap_and_cross_basis(grid_pair) -> None:
    g_p, g_h = grid_pair
    h, nm, nz, scales, hs_fields = float(g_p.h), g_p.NMh, g_p.Nz, jnp.array([0.85, 1.0, 1.15], dtype=_F64), ("r_delta", "c", "r_s", "nu", "b_h")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for g in (g_p, g_h):
            for u in (True, False):
                for dw in ("mean", "crit"):
                    if dw == "mean":
                        rl_e, rl_ev = lagrangian_radius(g, use_cb=u), jax.eval_shape(lambda gr, _u=u: lagrangian_radius(gr, use_cb=_u), g)
                        _f64(rl_e, (nm,)), _ac(_JIT_RL(g, use_cb=u), rl_e, rtol=1e-14)
                        assert rl_ev.shape == (nm,) and rl_ev.dtype == _F64
                        for i, s in enumerate(scales):
                            _ac(_VMAP_RL(scales, g, u)[i], lagrangian_radius(g.with_overrides(Mh=g.Mh * s), use_cb=u), rtol=1e-14)
                        for com in (True, False):
                            rd_e, rd_vm = r_delta(g, delta_h=200.0, comoving_radius=com), _VMAP_RD(scales, g, com)
                            _f64(rd_e, (nm, nz)), _ac(_JIT_RD(g, com), rd_e, rtol=1e-14)
                            for i, s in enumerate(scales):
                                _ac(rd_vm[i], r_delta(g.with_overrides(rho_crit=g.rho_crit * s), delta_h=200.0, comoving_radius=com), rtol=1e-14)
                    hmf_e, hmf_vm = tinker08_hmf(g, delta_wrt=dw, use_cb=u, _warn_interp=False), _VMAP_HMF(scales, g, dw, u)
                    hmf_ev = jax.eval_shape(lambda gr, _d=dw, _u=u: tinker08_hmf(gr, delta_wrt=_d, use_cb=_u, _warn_interp=False), g)
                    _f64(hmf_e, (nm, nz)), _ac(_JIT_HMF(g, dw, u), hmf_e, rtol=1e-14)
                    assert hmf_ev.shape == (nm, nz) and hmf_ev.dtype == _F64
                    hs_e, hs_j, hs_vm = compute_halo_structure(g, delta_wrt=dw, use_cb=u), _JIT_HS(g, delta_wrt=dw, use_cb=u), _VMAP_HS(scales, g, dw, u)
                    hs_ev = jax.eval_shape(lambda gr, _d=dw, _u=u: compute_halo_structure(gr, delta_wrt=_d, use_cb=_u), g)
                    assert all(isinstance(x, HaloStructure) for x in (hs_e, hs_j, hs_ev)) and hs_e.delta_wrt == dw
                    for fn in hs_fields:
                        _f64(getattr(hs_e, fn), (nm, nz)), _ac(getattr(hs_j, fn), getattr(hs_e, fn), rtol=1e-14)
                        assert getattr(hs_ev, fn).shape == (nm, nz) and getattr(hs_ev, fn).dtype == _F64
                    for i, s in enumerate(scales):
                        g_s = g.with_overrides(pk_grid=g.pk_grid * s, pk_cb_grid=g.pk_cb_grid * s)
                        _ac(hmf_vm[i], tinker08_hmf(g_s, delta_wrt=dw, use_cb=u, _warn_interp=False), rtol=1e-14)
                        ref = compute_halo_structure(g_s, delta_wrt=dw, use_cb=u)
                        for fn in hs_fields:
                            _ac(getattr(hs_vm, fn)[i], getattr(ref, fn), rtol=1e-14)
    assert caught == [], f"Unexpected warnings in halo.structure: {caught}"
    _ac(lagrangian_radius(g_h), lagrangian_radius(g_p) * h, rtol=1e-14), _ac(r_delta(g_h), r_delta(g_p) * h, rtol=1e-14)
    for dw in ("mean", "crit"):
        _ac(tinker08_hmf(g_h, delta_wrt=dw, _warn_interp=False), tinker08_hmf(g_p, delta_wrt=dw, _warn_interp=False) / (h**3), rtol=1e-13)
        hp, hh = compute_halo_structure(g_p, delta_wrt=dw), compute_halo_structure(g_h, delta_wrt=dw)
        _ac(hh.r_delta, hp.r_delta * h, rtol=1e-14), _ac(hh.r_s, hp.r_s * h, rtol=1e-13)
        for inv_f in ("c", "nu", "b_h"):
            _ac(getattr(hh, inv_f), getattr(hp, inv_f), rtol=1e-13)


# 6. AST hygiene on touched src/ files
def test_touched_src_hygiene() -> None:
    pkg_root, bad_jax, abs_roots = Path(galCIB.__file__).resolve().parent, tuple(f"jax.{s}" for s in _BAD_JAX), ("/global/", "/pscratch/", "/home/", "/Users/")
    for rel in _TOUCHED_SRC:
        py_file = pkg_root / rel
        assert py_file.exists(), f"Missing source file: {py_file}"
        for node in ast.walk(ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))):
            if isinstance(node, ast.Import):
                assert all(a.name != "galCIB" and not a.name.startswith("galCIB.") and not any(a.name == p or a.name.startswith(f"{p}.") for p in bad_jax) for a in node.names), f"{rel}:{node.lineno}: bad import"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not (node.level == 0 and (mod == "galCIB" or mod.startswith("galCIB."))), f"{rel}:{node.lineno}: from {mod}"
                assert not any(mod == p or mod.startswith(f"{p}.") for p in bad_jax) and not (mod == "jax" and any(a.name in _BAD_JAX for a in node.names)), f"{rel}:{node.lineno}: private jax"
            elif isinstance(node, ast.Attribute):
                parts, cur = [], node
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                assert not (len(parts) >= 2 and parts[-1] == "jax" and parts[-2] in _BAD_JAX), f"{rel}:{node.lineno}: {'.'.join(reversed(parts))}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(r in node.value for r in abs_roots), f"{rel}:{node.lineno}: hardcoded path"
