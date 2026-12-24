"""Software-level unit tests for Milestone 2 (``galCIB.halo``)."""
import ast
from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

import galCIB
import galCIB.halo as halo_mod
import galCIB.halo.structure as structure_mod
from galCIB.cosmology import CosmologyGrid
from galCIB.halo import (
    EXP_PROFILE_SPEC, HALO_PROFILE_REGISTRY, MIXED_PROFILE_SPEC, NFW_PROFILE_SPEC,
    HaloStructure, ProfileFn, compute_halo_structure, convert_nfw_concentration, diemer_kravtsov_concentration, evaluate_profile, exp_profile, halo_radius, lagrangian_radius, mixed_profile, nfw_profile, peak_height_nu, r_delta, sigma_R, tinker10_bias, tophat_window, u_exp, u_mixed, u_nfw,
)
from galCIB.params import ModelRegistry, ModelSpec, ParamSpec, load_config, save_config

_ac, _eq, _F64, _F32 = npt.assert_allclose, npt.assert_array_equal, jnp.float64, jnp.float32
_CHS, _EP, _DK = compute_halo_structure, evaluate_profile, diemer_kravtsov_concentration
_HS_FIELDS, _MIX = ("r_delta", "c", "r_s", "nu", "b_h"), {"f_exp": 0.58, "tau_exp": 6.14, "lambda_NFW": 0.67}
_CONV_CASES = ((200.0, "mean", False, "canonical"), (200.0, "crit", True, "canonical"), (200.0, "mean", False, "legacy_dopplercib"), (500.0, "crit", True, "legacy_dopplercib"))
_BAD_POS, _BAD_DC = (0.0, -200.0, -1e-6, float("nan"), float("inf"), float("-inf")), (0.0, -1.686, -1e-9, float("nan"), float("inf"), float("-inf"))

# Reusable module-level JIT / vmap helpers (avoid repeated XLA compilation).
_JIT_CHS = jax.jit(_CHS, static_argnames=("delta_h", "delta_wrt", "use_mean_concentration", "halo_convention"))
_JIT_EV, _JIT_EVR = jax.jit(_EP, static_argnames=("name",)), jax.jit(_EP, static_argnames=("name", "registry"))
_JIT_UNFW, _JIT_UEXP = jax.jit(u_nfw, static_argnames=("truncation_convention",)), jax.jit(u_exp, static_argnames=("exp_convention",))
_JIT_UMIX = jax.jit(lambda k, c, r, f, t, lam: u_mixed(k, c, r, f_exp=f, tau_exp=t, lambda_NFW=lam))
_JIT_TH, _VMAP_TH = jax.jit(tophat_window), jax.jit(jax.vmap(tophat_window))
_JIT_BM, _VMAP_BM = jax.jit(lambda x: tinker10_bias(x, delta_h=200.0, delta_wrt="mean")), jax.jit(jax.vmap(lambda x: tinker10_bias(x, delta_h=200.0, delta_wrt="mean")))
_JIT_BC = jax.jit(lambda x, om: tinker10_bias(x, delta_h=200.0, delta_wrt="crit", Om_z=om))
_VMAP_BCM = jax.jit(jax.vmap(lambda x, om: tinker10_bias(x, delta_h=200.0, delta_wrt="crit", Om_z=om), in_axes=(0, None)))
_VMAP_BCB = jax.jit(jax.vmap(lambda x, om: tinker10_bias(x, delta_h=200.0, delta_wrt="crit", Om_z=om), in_axes=(0, 0)))

def _f64(a, sh: tuple[int, ...], fin: bool = False) -> None:
    assert a.shape == sh and a.dtype == _F64 and (not fin or bool(np.all(np.isfinite(a)))), f"got {a.shape}, {a.dtype}"

def _raises(exc, cases) -> None:
    for fn, pat in cases:
        with pytest.raises(exc, match=pat):
            fn()

def _cap_uw(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        return fn(), [w for w in rec if issubclass(w.category, UserWarning)]

def _no_warn(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()

def _call_conv(fn, conv: str):
    if conv == "legacy_dopplercib":
        out, uw = _cap_uw(fn)
        assert len(uw) == 1 and "legacy_dopplercib" in str(uw[0].message)
        return out
    return _no_warn(fn)

def _meta(s: HaloStructure) -> tuple:
    return (s.delta_h, s.delta_wrt, s.use_mean_concentration, s.halo_convention)

def _leaves(a, b, *, close: bool = False) -> None:
    for la, lb in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        assert (lb.dtype == _F64 and (_ac(lb, la, rtol=1e-13, atol=1e-13) or True)) if close else (_eq(la, lb) or True)

@pytest.fixture(scope="module")
def synth_struct(synthetic_grid: CosmologyGrid) -> HaloStructure:
    """Precomputed canonical HaloStructure on the session synthetic_grid."""
    return _CHS(synthetic_grid)

# 1. Public exports & AST package hygiene
def test_exports_and_halo_package_hygiene() -> None:
    exp = {"HaloStructure", "compute_halo_structure", "MassDefinition", "MassDefConversion", "parse_mass_def", "bryan_norman_delta_vir", "nfw_enclosed_mass_factor", "convert_nfw_concentration", "halo_radius", "convert_nfw_mass_def", "tophat_window", "dln_tophat_window_dlnx", "lagrangian_radius", "r_delta", "sigma_R", "sigma_R_and_dln_sigma_dlnM", "peak_height_nu", "diemer_kravtsov_concentration", "tinker08_multiplicity", "tinker08_hmf", "tinker10_bias", "u_nfw", "u_exp", "u_mixed", "nfw_profile", "exp_profile", "mixed_profile", "NFW_PROFILE_SPEC", "EXP_PROFILE_SPEC", "MIXED_PROFILE_SPEC", "ProfileFn", "HALO_PROFILE_REGISTRY", "evaluate_profile"}
    assert set(halo_mod.__all__) == exp and all(hasattr(halo_mod, s) for s in exp) and halo_mod.ProfileFn is ProfileFn
    for sym in ("HaloStructure", "compute_halo_structure", "MassDefinition", "MassDefConversion", "parse_mass_def", "bryan_norman_delta_vir", "nfw_enclosed_mass_factor", "convert_nfw_concentration", "halo_radius", "convert_nfw_mass_def", "HALO_PROFILE_REGISTRY", "evaluate_profile"):
        assert sym in galCIB.__all__ and getattr(galCIB, sym) is getattr(halo_mod, sym)
    py_files = sorted(Path(halo_mod.__file__).resolve().parent.glob("*.py"))
    assert len(py_files) >= 3
    bad_jax, abs_re = ("jax._src", "jax.experimental", "jax.extend"), re.compile(r"(/global/|/pscratch/|/Users/|/home/)")
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        assert not abs_re.search(src), f"Hardcoded path in {p.name}"
        for node in ast.walk(ast.parse(src, filename=str(p))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            for m in mods:
                assert m != "galCIB" and not m.startswith("galCIB."), f"Absolute import {m} in {p.name}:{node.lineno}"
                assert not any(m == b or m.startswith(b + ".") for b in bad_jax), f"Unstable JAX import {m} in {p.name}:{node.lineno}"

# 2. HaloStructure immutability, coercion, halo_convention & entry-point parity
def test_halo_structure_immutability_coercion_and_conventions(synthetic_grid: CosmologyGrid, synth_struct: HaloStructure) -> None:
    g, s = synthetic_grid, synth_struct
    assert s.halo_convention == "canonical" and not hasattr(s, "nu_def") and not hasattr(s, "comoving_radius")
    for attr, val in (*((f, jnp.zeros_like(getattr(s, f))) for f in _HS_FIELDS), ("delta_h", 500.0), ("delta_wrt", "crit"), ("use_mean_concentration", True), ("halo_convention", "legacy_dopplercib")):
        with pytest.raises(FrozenInstanceError):
            setattr(s, attr, val)
    sc = HaloStructure(s.r_delta, s.c, s.r_s, s.nu, s.b_h, delta_h=200, delta_wrt="crit", use_mean_concentration=1, halo_convention="canonical")
    assert isinstance(sc.delta_h, float) and sc.delta_h == 200.0 and sc.use_mean_concentration is True
    sd, s_can, s_cc = _no_warn(lambda: (_CHS(g), _CHS(g, halo_convention="canonical"), HaloStructure.from_cosmology_grid(g, halo_convention="canonical")))
    assert sd.halo_convention == s_can.halo_convention == s_cc.halo_convention == "canonical" and s_can.mass_def == "200m"
    _leaves(sd, s_can), _ac(s_can.r_delta, halo_radius(g, "200m", comoving_radius=True), rtol=1e-14)
    _ac(s_can.c, convert_nfw_concentration(_DK(g, nu_def="lagrangian"), g.Ocb_z[None, :]), rtol=1e-14), _ac(s_can.r_s, s_can.r_delta / s_can.c, rtol=1e-14)
    s_200c = _no_warn(lambda: _CHS(g, mass_def="200c"))
    _ac(s_200c.r_delta, r_delta(g, delta_h=200.0, comoving_radius=True), rtol=1e-14), _ac(s_200c.c, _DK(g, nu_def="lagrangian"), rtol=1e-14)
    s_leg = _call_conv(lambda: _CHS(g, halo_convention="legacy_dopplercib"), "legacy_dopplercib")
    s_cl = _call_conv(lambda: HaloStructure.from_cosmology_grid(g, halo_convention="legacy_dopplercib"), "legacy_dopplercib")
    assert s_leg.halo_convention == s_cl.halo_convention == "legacy_dopplercib"
    _leaves(s_leg, s_cl)
    r_phys = r_delta(g, delta_h=200.0, comoving_radius=False)
    with pytest.warns(UserWarning, match="nu_def='r_delta'"):
        c_rd = _DK(g, r200=r_phys, nu_def="r_delta")
    _ac(s_leg.r_delta, r_phys, rtol=1e-14), _ac(s_leg.c, c_rd, rtol=1e-14), _ac(s_leg.r_s, s_leg.r_delta / s_leg.c, rtol=1e-14)
    _eq(s_leg.nu, s_can.nu), _eq(s_leg.b_h, s_can.b_h)
    for dh, dw, um, conv in _CONV_CASES:
        a = _call_conv(lambda dh=dh, dw=dw, um=um, c=conv: HaloStructure.from_cosmology_grid(g, delta_h=dh, delta_wrt=dw, use_mean_concentration=um, halo_convention=c), conv)
        b = _call_conv(lambda dh=dh, dw=dw, um=um, c=conv: _CHS(g, delta_h=dh, delta_wrt=dw, use_mean_concentration=um, halo_convention=c), conv)
        assert _meta(a) == _meta(b)
        _leaves(a, b)
    _raises(TypeError, [(lambda: _CHS(g, nu_def="lagrangian"), None), (lambda: _CHS(g, comoving_radius=True), None), (lambda: HaloStructure.from_cosmology_grid(g, nu_def="r_delta"), None), (lambda: HaloStructure.from_cosmology_grid(g, comoving_radius=False), None)])  # type: ignore[call-arg]

# 3. HaloStructure pytree round-trip, tree_map & static-aux JIT retrace
def test_halo_structure_pytree_and_static_aux_retrace(synthetic_grid: CosmologyGrid) -> None:
    g = synthetic_grid
    for dh, dw, um, conv in _CONV_CASES:
        s = _call_conv(lambda dh=dh, dw=dw, um=um, c=conv: _CHS(g, delta_h=dh, delta_wrt=dw, use_mean_concentration=um, halo_convention=c), conv)
        leaves, td = jax.tree_util.tree_flatten(s)
        ch, aux = s.tree_flatten()
        md_exp = f"{int(dh)}{'m' if dw == 'mean' else 'c'}"
        assert len(leaves) == len(ch) == 5 and aux == (dh, dw, um, conv, True, md_exp)
        rs, sc = jax.tree_util.tree_unflatten(td, leaves), jax.tree_util.tree_map(lambda x: 2.0 * x, s)
        assert isinstance(rs, HaloStructure) and (*_meta(rs), rs.use_cb, rs.mass_def) == (dh, dw, um, conv, True, md_exp)
        assert isinstance(sc, HaloStructure) and _meta(sc) == (dh, dw, um, conv)
        _leaves(rs, s), _ac(sc.r_s, 2.0 * s.r_s, rtol=1e-14), _ac(sc.b_h, 2.0 * s.b_h, rtol=1e-14)
    tc = 0

    @jax.jit
    def summarize(st: HaloStructure) -> jax.Array:
        nonlocal tc
        tc += 1
        return (1.0 if st.delta_wrt == "mean" else 2.0) * jnp.sum(st.r_s * st.b_h) + st.delta_h + (10.0 if st.use_mean_concentration else 0.0) + (0.0 if st.halo_convention == "canonical" else 100.0)

    s1 = _CHS(g)
    s2, s3 = jax.tree_util.tree_map(lambda x: x * 1.1, s1), _CHS(g, delta_wrt="crit")
    s4, s5 = HaloStructure(s1.r_delta, s1.c, s1.r_s, s1.nu, s1.b_h, delta_h=500.0), _CHS(g, use_mean_concentration=True)
    s6 = _call_conv(lambda: _CHS(g, halo_convention="legacy_dopplercib"), "legacy_dopplercib")
    outs = [summarize(x) for x in (s1, s2, s3, s4, s5, s6)]
    assert tc == 5  # s1 & s2 share one trace; each static aux change retraces once
    for got, ref in zip(outs, (jnp.sum(s1.r_s * s1.b_h) + 200.0, jnp.sum(s2.r_s * s2.b_h) + 200.0, 2.0 * jnp.sum(s3.r_s * s3.b_h) + 200.0, jnp.sum(s4.r_s * s4.b_h) + 500.0, jnp.sum(s5.r_s * s5.b_h) + 210.0, jnp.sum(s6.r_s * s6.b_h) + 300.0), strict=True):
        _ac(got, ref, rtol=1e-14)

# 4. HaloStructure & building-block shapes, float64 dtypes, DK15 & peak_height_nu options
def test_halo_structure_and_building_block_shapes_dtypes(synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid) -> None:
    for g in (synthetic_grid, synthetic_grid_h):
        sh, rl, rd = (g.NMh, g.Nz), lagrangian_radius(g), r_delta(g, delta_h=200.0)
        for dw in ("mean", "crit"):
            for um in (False, True):
                s = _CHS(g, delta_h=200.0, delta_wrt=dw, use_mean_concentration=um)
                for fn in _HS_FIELDS:
                    _f64(getattr(s, fn), sh, fin=True)
                _f64(rl, (g.NMh,)), _f64(rd, sh), _f64(sigma_R(rl, g), sh), _f64(sigma_R(rd, g), sh)
                _f64(peak_height_nu(g), sh), _f64(_DK(g, use_mean=um), sh)
                _f64(tinker10_bias(s.nu, delta_h=200.0, delta_wrt=dw, Om_z=g.Om_z if dw == "crit" else None), sh)
    g, sh = synthetic_grid, (synthetic_grid.NMh, synthetic_grid.Nz)
    r_def, r_com, r_phys = r_delta(g, delta_h=200.0), r_delta(g, delta_h=200.0, comoving_radius=True), r_delta(g, delta_h=200.0, comoving_radius=False)
    _f64(r_def, sh), _f64(r_phys, sh), _eq(r_def, r_com), _ac(r_com, r_phys * (1.0 + g.z)[None, :], rtol=1e-14)
    nu0 = _no_warn(lambda: peak_height_nu(g))
    cd, cl, ci, cp, cm, cmp_ = _no_warn(lambda: (_DK(g), _DK(g, nu_def="lagrangian"), _DK(g, r200=r_phys, nu_def="lagrangian"), _DK(g, nu=nu0), _DK(g, nu_def="lagrangian", use_mean=True), _DK(g, nu=nu0, use_mean=True)))
    _f64(cd, sh, fin=True), _f64(cm, sh), _eq(cd, cl), _eq(cl, ci), _eq(cp, cd), _eq(cmp_, cm)
    assert not np.allclose(cm, cl)
    c_rd, uw = _cap_uw(lambda: _DK(g, nu_def="r_delta"))
    assert len(uw) == 1 and "nu_def='r_delta'" in str(uw[0].message)
    with pytest.warns(UserWarning, match="nu_def='r_delta'"):
        _ac(c_rd, _DK(g, r200=r_phys, nu_def="r_delta"), rtol=1e-14)
    _f64(c_rd, sh)
    r500 = r_delta(g, delta_h=500.0, comoving_radius=False)
    with pytest.warns(UserWarning, match="nu_def='r_delta'"):
        c500_d = _DK(g, delta_h=500.0, nu_def="r_delta")
    with pytest.warns(UserWarning, match="nu_def='r_delta'"):
        _ac(c500_d, _DK(g, r200=r500, nu_def="r_delta"), rtol=1e-14)
    with pytest.raises(TypeError):
        _DK(g, comoving_radius=True)  # type: ignore[call-arg]
    rl = lagrangian_radius(g)
    n1, n1s, n2, n2s = peak_height_nu(g, radius=rl), peak_height_nu(g, radius=0.5 * rl, delta_c=2.0), peak_height_nu(g, radius=r_phys), peak_height_nu(g, radius=r_phys, delta_c=2.1)
    for arr in (n1, n1s, n2, n2s):
        _f64(arr, sh)
    _eq(n1, nu0), _ac(n1s, 2.0 / sigma_R(0.5 * rl, g), rtol=1e-14), _ac(n2, 1.686 / sigma_R(r_phys, g), rtol=1e-14), _ac(n2s, (2.1 / 1.686) * n2, rtol=1e-14)

# 5. Halo-structure validation, fail-fast checks, canonical delta_h guard & sigma_R shapes
def test_halo_structure_validation_and_canonical_guard(synthetic_grid: CosmologyGrid, synth_struct: HaloStructure, monkeypatch: pytest.MonkeyPatch) -> None:
    g, s = synthetic_grid, synth_struct
    nu, r_phys, base = s.nu, r_delta(g, delta_h=200.0, comoving_radius=False), {f: getattr(s, f) for f in _HS_FIELDS}
    _raises(ValueError, [
        *((lambda d=d: r_delta(g, delta_h=d), "delta_h must be finite and strictly positive") for d in _BAD_POS),
        *((lambda d=d: peak_height_nu(g, delta_c=d), "delta_c must be finite and strictly positive") for d in _BAD_DC),
        *((lambda d=d: tinker10_bias(nu, delta_h=d), "delta_h must be finite and strictly positive") for d in _BAD_POS),
        *((lambda d=d: tinker10_bias(nu, delta_c=d), "delta_c must be finite and strictly positive") for d in _BAD_DC),
        *((lambda w=w: tinker10_bias(nu, delta_wrt=w), "delta_wrt must be one of") for w in ("vir", "200m", "MEAN", "")),
        (lambda: tinker10_bias(nu, delta_wrt="crit", Om_z=None), "Om_z must be provided"),
        *((lambda nd=nd: _DK(g, nu_def=nd), "nu_def must be one of") for nd in ("eulerian", "R_DELTA", "200c", "")),
        *((lambda d=d: HaloStructure(**base, delta_h=d), "delta_h must be finite and strictly positive") for d in _BAD_POS),
        *((lambda w=w: HaloStructure(**base, delta_wrt=w), "delta_wrt must be one of") for w in ("vir", "200m", "MEAN", "")),
        *((lambda c=c: HaloStructure(**base, halo_convention=c), "halo_convention must be one of") for c in ("legacy", "dopplercib", "CANONICAL", "")),
        *((lambda d=d: _CHS(g, delta_h=d), "delta_h must be finite and strictly positive") for d in _BAD_POS),
        *((lambda w=w: _CHS(g, delta_wrt=w), "delta_wrt must be one of") for w in ("invalid", "200m", "MEAN", "")),
        *((lambda c=c: _CHS(g, halo_convention=c), "halo_convention must be one of") for c in ("legacy", "dopplercib", "CANONICAL", "r_delta", "")),
        *((lambda c=c: HaloStructure.from_cosmology_grid(g, halo_convention=c), "halo_convention must be one of") for c in ("legacy", "dopplercib", "CANONICAL", "r_delta", "")),
        (lambda: sigma_R(jnp.asarray(1.0, dtype=_F64), g), "1D or 2D"), (lambda: sigma_R(jnp.ones((g.NMh, g.Nz, 2), dtype=_F64), g), "1D or 2D"), (lambda: sigma_R(jnp.ones((g.NMh, g.Nz + 1), dtype=_F64), g), "must match grid.Nz"),
    ])
    _no_warn(lambda: _raises(ValueError, [
        *((lambda d=d: _DK(g, r200=None, delta_h=d, nu_def="r_delta"), "delta_h must be finite and strictly positive") for d in _BAD_POS),
        (lambda: _DK(g, nu_def="r_delta", nu=nu), "only valid when nu_def='lagrangian'"),
        (lambda: _DK(g, r200=r_phys, nu=nu), "at most one of 'nu' and 'r200'"), (lambda: _DK(g, r200=r_phys, nu_def="r_delta", nu=nu), "at most one of 'nu' and 'r200'"),
    ]))
    for dh in (180.0, 200.5, 500.0, 1000.0):
        sc_ok, sc_cc = _no_warn(lambda dh=dh: (_CHS(g, delta_h=dh), HaloStructure.from_cosmology_grid(g, delta_h=dh, halo_convention="canonical")))
        assert sc_ok.delta_h == pytest.approx(dh) and sc_cc.delta_h == pytest.approx(dh) and sc_ok.mass_def == sc_cc.mass_def
        _ac(sc_ok.r_delta, halo_radius(g, sc_ok.mass_def, comoving_radius=True), rtol=1e-14)
        sl = _call_conv(lambda dh=dh: _CHS(g, delta_h=dh, halo_convention="legacy_dopplercib"), "legacy_dopplercib")
        sc = _call_conv(lambda dh=dh: HaloStructure.from_cosmology_grid(g, delta_h=dh, halo_convention="legacy_dopplercib"), "legacy_dopplercib")
        assert sl.delta_h == pytest.approx(dh) and sc.delta_h == pytest.approx(dh) and sl.halo_convention == "legacy_dopplercib"
        _ac(sl.r_delta, r_delta(g, delta_h=dh, comoving_radius=False), rtol=1e-14)
    monkeypatch.setattr(structure_mod, "r_delta", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("r_delta ran early")))
    _no_warn(lambda: _raises(ValueError, [(lambda: _CHS(g, delta_wrt="invalid", halo_convention="legacy_dopplercib"), "delta_wrt must be one of"), (lambda: _CHS(g, halo_convention="invalid"), "halo_convention must be one of"), (lambda: _CHS(g, delta_h=float("nan"), halo_convention="legacy_dopplercib"), "delta_h must be finite and strictly positive"), (lambda: _CHS(g, mass_def="200m", delta_h=500.0), "not both")]))

# 6. Profile key/convention validation, omitted fixed keys under jit/grad & purity
def test_profile_key_convention_validation_and_purity(synthetic_grid: CosmologyGrid, synth_struct: HaloStructure) -> None:
    g, s, k, mix = synthetic_grid, synth_struct, jnp.array([0.1, 1.0], dtype=_F64), {"f_exp": 0.3, "tau_exp": 5.0, "lambda_NFW": 0.1}
    _raises(KeyError, [
        *((lambda f=f: f("nonexistent_profile"), "Unknown halo_profile model") for f in (HALO_PROFILE_REGISTRY.get, HALO_PROFILE_REGISTRY.get_spec, HALO_PROFILE_REGISTRY.required_params)),
        (lambda: _EP("nonexistent_profile", g, s), "Unknown halo_profile model"), (lambda: exp_profile(g, s, {}), "tau_exp"),
        *((lambda mk=mk: mixed_profile(g, s, {a: b for a, b in mix.items() if a != mk}), mk) for mk in mix),
        *((lambda n=n, p=p, m=m: _EP(n, g, s, p), m) for n, p, m in (
            ("nfw", {"lambda_nfw": 0.5}, r"Unknown parameter.*lambda_nfw"), ("nfw", {"lambda_NFW": 1.0, "extra": 0.2}, r"Unknown parameter.*extra"),
            ("mixed", {"unknown": 1.0}, r"Unknown parameter.*unknown"), ("mixed", {**_MIX, "unknown": 1.0}, r"Unknown parameter.*unknown"),
            ("exp", {"tau": 6.0}, r"Unknown parameter.*tau"), ("exp", {"tau_exp": 6.0, "extra": 1.0}, r"Unknown parameter.*extra"),
            ("exp", {}, r"Missing required parameter.*tau_exp"), ("mixed", {}, r"Missing required parameter"),
        )),
        *((lambda mk=mk: _EP("mixed", g, s, {a: b for a, b in _MIX.items() if a != mk}), rf"Missing required parameter.*{mk}") for mk in _MIX),
    ])
    _raises(ValueError, [
        *[c for e in ("rocher", "density3d", "ROCHER1D", "legacy", "") for c in ((lambda e=e: u_exp(k, 0.2, 6.14, exp_convention=e), "exp_convention must be one of"), (lambda e=e: u_mixed(k, 5.0, 0.2, **_MIX, exp_convention=e), "exp_convention must be one of"))],
        *[c for t in ("fixed_c", "legacy", "FIXED_RVIR", "rvir", "") for c in ((lambda t=t: u_nfw(k, 5.0, 0.2, lambda_NFW=0.67, truncation_convention=t), "truncation_convention must be one of"), (lambda t=t: u_mixed(k, 5.0, 0.2, **_MIX, truncation_convention=t), "truncation_convention must be one of"))],
    ])
    for fn, p in ((mixed_profile, dict(mix)), (lambda a, b, c: _EP("mixed", a, b, c), dict(mix)), (exp_profile, {"tau_exp": 4.2}), (nfw_profile, {"lambda_NFW": 0.8}), (lambda a, b, c: _EP("nfw", a, b, c), {"lambda_NFW": 0.8})):
        snap = dict(p)
        _ = fn(g, s, p)
        assert p == snap
    empty_p, u1 = {}, nfw_profile(g, s, {"lambda_NFW": 1.0})
    _eq(nfw_profile(g, s, None), u1), _eq(nfw_profile(g, s, {}), u1), _eq(_EP("nfw", g, s, empty_p), u1), _eq(_EP("nfw", g, s, None), u1)
    assert empty_p == {}
    _ac(_JIT_EV("nfw", g, s, {}), u1, rtol=1e-13, atol=1e-13)
    g_e = jax.jit(jax.grad(lambda rs: jnp.sum(_EP("nfw", g, HaloStructure(s.r_delta, s.c, rs, s.nu, s.b_h, *_meta(s)), {}))))(s.r_s)
    g_x = jax.jit(jax.grad(lambda rs: jnp.sum(_EP("nfw", g, HaloStructure(s.r_delta, s.c, rs, s.nu, s.b_h, *_meta(s)), {"lambda_NFW": 1.0}))))(s.r_s)
    _f64(g_e, s.r_s.shape, fin=True), _ac(g_e, g_x, rtol=1e-14, atol=1e-14)
    hyb = ModelSpec(name="hybrid_free_fixed", description="1 free + 1 fixed", params=(ParamSpec("tau_exp", 6.14, (0.1, 50.0), fixed=False), ParamSpec("scale", 2.0, (0.1, 10.0), fixed=True)))
    reg = ModelRegistry("halo_profile")
    reg.register("hybrid_free_fixed", lambda gg, ss, p: p["scale"] * exp_profile(gg, ss, {"tau_exp": p["tau_exp"]}), hyb)
    caller = {"tau_exp": jnp.asarray(5.0, dtype=_F64)}
    _ac(_EP("hybrid_free_fixed", g, s, caller, registry=reg), 2.0 * exp_profile(g, s, {"tau_exp": 5.0}), rtol=1e-14, atol=1e-14)
    assert list(caller) == ["tau_exp"]
    gt = jax.jit(jax.grad(lambda t: jnp.sum(_EP("hybrid_free_fixed", g, s, {"tau_exp": t}, registry=reg))))(jnp.asarray(5.0, dtype=_F64))
    assert np.isfinite(float(gt)) and float(gt) != 0.0

# 7. HALO_PROFILE_REGISTRY metadata, defaults & vector round-trips
def test_profile_registry_specs_and_vector_roundtrips(synthetic_grid: CosmologyGrid, synth_struct: HaloStructure) -> None:
    g, s = synthetic_grid, synth_struct
    assert HALO_PROFILE_REGISTRY.category == "halo_profile" and HALO_PROFILE_REGISTRY.list_models() == ["exp", "mixed", "nfw"]
    for name, fn, spec in (("nfw", nfw_profile, NFW_PROFILE_SPEC), ("exp", exp_profile, EXP_PROFILE_SPEC), ("mixed", mixed_profile, MIXED_PROFILE_SPEC)):
        assert HALO_PROFILE_REGISTRY.get(name) is fn and HALO_PROFILE_REGISTRY.get_spec(name) == spec
        ud = _EP(name, g, s)
        _f64(ud, (g.Nk, g.NMh, g.Nz), fin=True), _eq(ud, _EP(name, g, s, spec.defaults())), _eq(ud, fn(g, s, spec.defaults()))
    assert NFW_PROFILE_SPEC.required_params == ("lambda_NFW",) and NFW_PROFILE_SPEC.free_params == () and NFW_PROFILE_SPEC.fixed_params == ("lambda_NFW",) and NFW_PROFILE_SPEC.defaults() == {"lambda_NFW": 1.0}
    assert EXP_PROFILE_SPEC.required_params == EXP_PROFILE_SPEC.free_params == ("tau_exp",) and EXP_PROFILE_SPEC.fixed_params == () and EXP_PROFILE_SPEC.defaults() == {"tau_exp": 6.14}
    assert MIXED_PROFILE_SPEC.required_params == MIXED_PROFILE_SPEC.free_params == ("f_exp", "tau_exp", "lambda_NFW") and MIXED_PROFILE_SPEC.fixed_params == () and MIXED_PROFILE_SPEC.defaults() == _MIX
    for pm, dv, bnd, fx in ((NFW_PROFILE_SPEC.param_map["lambda_NFW"], 1.0, (0.01, 10.0), True), (EXP_PROFILE_SPEC.param_map["tau_exp"], 6.14, (0.01, 100.0), False), (MIXED_PROFILE_SPEC.param_map["f_exp"], 0.58, (0.0, 1.0), False), (MIXED_PROFILE_SPEC.param_map["tau_exp"], 6.14, (0.01, 100.0), False), (MIXED_PROFILE_SPEC.param_map["lambda_NFW"], 0.67, (0.01, 10.0), False)):
        assert pm.default == pytest.approx(dv) and pm.bounds == bnd and pm.units == "" and pm.fixed is fx and pm.description
    nv, nvc, ev = NFW_PROFILE_SPEC.to_vector(NFW_PROFILE_SPEC.defaults()), NFW_PROFILE_SPEC.to_vector({"lambda_NFW": 0.4}, names=("lambda_NFW",)), EXP_PROFILE_SPEC.to_vector({"tau_exp": 7.5})
    _f64(nv, (0,)), _f64(nvc, (1,)), _f64(ev, (1,))
    assert NFW_PROFILE_SPEC.from_vector(nv) == {"lambda_NFW": 1.0}
    _ac(float(NFW_PROFILE_SPEC.from_vector(nvc, names=("lambda_NFW",))["lambda_NFW"]), 0.4, rtol=1e-14), _ac(float(EXP_PROFILE_SPEC.from_vector(ev)["tau_exp"]), 7.5, rtol=1e-14)
    mv = {"f_exp": 0.25, "tau_exp": 6.0, "lambda_NFW": 0.2}
    assert MIXED_PROFILE_SPEC.validate(mv) == mv
    mvec = MIXED_PROFILE_SPEC.to_vector(mv)
    mr = MIXED_PROFILE_SPEC.from_vector(mvec)
    _f64(mvec, (3,)), _ac(mvec, [0.25, 6.0, 0.2], rtol=1e-14)
    assert set(mr) == set(mv)
    _ac(MIXED_PROFILE_SPEC.to_vector(mr), mvec, rtol=1e-14)
    _raises(ValueError, [(lambda: MIXED_PROFILE_SPEC.validate({**mv, "f_exp": 1.5}), "outside bounds")])
    _raises(KeyError, [(lambda: MIXED_PROFILE_SPEC.validate({**mv, "extra": 0.0}), "Unknown parameter")])

# 8. Profile convention dispatch & HaloStructure.halo_convention forwarding
def test_profile_convention_dispatch_and_forwarding(synthetic_grid: CosmologyGrid, synth_struct: HaloStructure) -> None:
    g, sc, k3 = synthetic_grid, synth_struct, synthetic_grid.k[:, None, None]
    c, rs = sc.c, sc.r_s
    ue_r, ue_d = u_exp(k3, rs, 6.14, exp_convention="rocher1d"), u_exp(k3, rs, 6.14, exp_convention="legacy_density3d")
    un_r, un_c = u_nfw(k3, c, rs, lambda_NFW=0.67, truncation_convention="fixed_rvir"), u_nfw(k3, c, rs, lambda_NFW=0.67, truncation_convention="legacy_fixed_c")
    _eq(u_exp(k3, rs, 6.14), ue_r), _f64(ue_d, ue_r.shape), _eq(u_nfw(k3, c, rs, lambda_NFW=0.67), un_r), _f64(un_c, un_r.shape)
    assert not np.allclose(ue_r, ue_d) and not np.allclose(un_r, un_c)
    _ac(u_nfw(k3, c, rs, lambda_NFW=1.0, truncation_convention="fixed_rvir"), u_nfw(k3, c, rs, lambda_NFW=1.0, truncation_convention="legacy_fixed_c"), rtol=1e-14, atol=1e-14)
    _eq(u_mixed(k3, c, rs, **_MIX), u_mixed(k3, c, rs, **_MIX, truncation_convention="fixed_rvir", exp_convention="rocher1d"))
    for tc in ("fixed_rvir", "legacy_fixed_c"):
        for ec in ("rocher1d", "legacy_density3d"):
            ref = (1.0 - _MIX["f_exp"]) * u_nfw(k3, c, rs, lambda_NFW=_MIX["lambda_NFW"], truncation_convention=tc) + _MIX["f_exp"] * u_exp(k3, rs, _MIX["tau_exp"], exp_convention=ec)
            _ac(u_mixed(k3, c, rs, **_MIX, truncation_convention=tc, exp_convention=ec), ref, rtol=1e-14, atol=1e-14)
    s_ls = HaloStructure(sc.r_delta, sc.c, sc.r_s, sc.nu, sc.b_h, sc.delta_h, sc.delta_wrt, sc.use_mean_concentration, "legacy_dopplercib")
    s_lr = _call_conv(lambda: _CHS(g, halo_convention="legacy_dopplercib"), "legacy_dopplercib")
    for st, tc, ec in ((sc, "fixed_rvir", "rocher1d"), (s_ls, "legacy_fixed_c", "legacy_density3d"), (s_lr, "legacy_fixed_c", "legacy_density3d")):
        for name, fn, p, ref in (("nfw", nfw_profile, {"lambda_NFW": 0.67}, u_nfw(k3, st.c, st.r_s, lambda_NFW=0.67, truncation_convention=tc)), ("exp", exp_profile, {"tau_exp": 6.14}, u_exp(k3, st.r_s, tau_exp=6.14, exp_convention=ec)), ("mixed", mixed_profile, _MIX, u_mixed(k3, st.c, st.r_s, **_MIX, truncation_convention=tc, exp_convention=ec))):
            _eq(fn(g, st, p), ref), _eq(_EP(name, g, st, p), ref), _ac(_JIT_EV(name, g, st, p), ref, rtol=1e-13, atol=1e-13)
    for name, p in (("nfw", {"lambda_NFW": 0.67}), ("exp", {"tau_exp": 6.14}), ("mixed", _MIX)):
        assert not np.allclose(_EP(name, g, sc, p), _EP(name, g, s_ls, p))

# 9. YAML/JSON config round-trip & custom gas profile extensibility
def test_profile_config_roundtrip_and_extensibility(tmp_path: Path, synthetic_grid: CosmologyGrid, synth_struct: HaloStructure) -> None:
    g, s = synthetic_grid, synth_struct
    payload = {"specs": {n: HALO_PROFILE_REGISTRY.get_spec(n).to_dict() for n in ("nfw", "exp", "mixed")}, "defaults": {n: HALO_PROFILE_REGISTRY.get_spec(n).defaults() for n in ("nfw", "exp", "mixed")}}
    for ext in (".yaml", ".yml", ".json"):
        cfg = tmp_path / f"halo_profiles{ext}"
        save_config(payload, cfg)
        loaded = load_config(cfg)
        for name, spec in (("nfw", NFW_PROFILE_SPEC), ("exp", EXP_PROFILE_SPEC), ("mixed", MIXED_PROFILE_SPEC)):
            assert ModelSpec.from_dict(loaded["specs"][name]) == spec
            _ac(_EP(name, g, s, loaded["defaults"][name]), _EP(name, g, s, None), rtol=1e-14, atol=1e-14)
    before, reg = list(HALO_PROFILE_REGISTRY.list_models()), ModelRegistry("halo_profile")
    gnfw = ModelSpec(name="dummy_gnfw_tsz", description="Dummy gNFW tSZ profile", params=(ParamSpec("P0", 8.403, (0.1, 50.0), "", "Amplitude"), ParamSpec("c500", 1.177, (0.1, 10.0), "", "Concentration"), ParamSpec("beta", 5.4905, (1.0, 10.0), "", "Outer slope")))
    for n in before:
        reg.register(n, HALO_PROFILE_REGISTRY.get(n), HALO_PROFILE_REGISTRY.get_spec(n))
    reg.register("dummy_gnfw_tsz", lambda gg, ss, p: p["P0"] / jnp.power(1.0 + (gg.k[:, None, None] * (ss.r_delta / p["c500"])) ** 2, 0.5 * p["beta"]), gnfw)
    assert "dummy_gnfw_tsz" in reg and reg.required_params("dummy_gnfw_tsz") == ("P0", "c500", "beta")
    p = gnfw.validate(gnfw.defaults())
    ue = reg.get("dummy_gnfw_tsz")(g, s, p)
    for arr in (_EP("dummy_gnfw_tsz", g, s, p, registry=reg), _EP("dummy_gnfw_tsz", g, s, registry=reg), jax.jit(lambda v: _EP("dummy_gnfw_tsz", g, s, gnfw.from_vector(v), registry=reg))(gnfw.to_vector(p)), _JIT_EVR("dummy_gnfw_tsz", g, s, None, registry=reg)):
        _f64(arr, (g.Nk, g.NMh, g.Nz)), _ac(arr, ue, rtol=1e-13, atol=1e-13)
    assert HALO_PROFILE_REGISTRY.list_models() == before and "dummy_gnfw_tsz" not in HALO_PROFILE_REGISTRY
    _raises(KeyError, [(lambda: _EP("dummy_gnfw_tsz", g, s), "Unknown halo_profile model")])

# 10. jax.jit compilation parity for compute_halo_structure & profiles
def test_jit_halo_structure_and_profiles(synthetic_grid: CosmologyGrid, synth_struct: HaloStructure) -> None:
    g, s, k3 = synthetic_grid, synth_struct, synthetic_grid.k[:, None, None]
    for dh, dw, um, conv in _CONV_CASES:
        e = _call_conv(lambda dh=dh, dw=dw, um=um, c=conv: _CHS(g, delta_h=dh, delta_wrt=dw, use_mean_concentration=um, halo_convention=c), conv)
        j = _call_conv(lambda dh=dh, dw=dw, um=um, c=conv: _JIT_CHS(g, delta_h=dh, delta_wrt=dw, use_mean_concentration=um, halo_convention=c), conv)
        assert _meta(j) == _meta(e)
        _leaves(e, j, close=True)
    for e, j in ((u_nfw(k3, s.c, s.r_s, lambda_NFW=0.4), _JIT_UNFW(k3, s.c, s.r_s, 0.4)), (u_nfw(k3, s.c, s.r_s, lambda_NFW=0.4, truncation_convention="legacy_fixed_c"), _JIT_UNFW(k3, s.c, s.r_s, 0.4, truncation_convention="legacy_fixed_c")), (u_exp(k3, s.r_s, tau_exp=4.5), _JIT_UEXP(k3, s.r_s, 4.5)), (u_exp(k3, s.r_s, tau_exp=4.5, exp_convention="legacy_density3d"), _JIT_UEXP(k3, s.r_s, 4.5, exp_convention="legacy_density3d")), (u_mixed(k3, s.c, s.r_s, f_exp=0.35, tau_exp=4.5, lambda_NFW=0.12), _JIT_UMIX(k3, s.c, s.r_s, 0.35, 4.5, 0.12))):
        assert j.dtype == _F64
        _ac(j, e, rtol=1e-13, atol=1e-13)
    for name in ("nfw", "exp", "mixed"):
        p = HALO_PROFILE_REGISTRY.get_spec(name).defaults()
        ev = _EP(name, g, s, p)
        for arr in (_JIT_EV(name, g, s, p), _JIT_EV(name, g, s), _JIT_EV(name, g, s, None)):
            _f64(arr, (g.Nk, g.NMh, g.Nz)), _ac(arr, ev, rtol=1e-13, atol=1e-13)

# 11. jax.vmap over profile parameter batches, tophat_window & tinker10_bias
def test_vmap_profiles_tophat_and_bias(synthetic_grid: CosmologyGrid, synth_struct: HaloStructure) -> None:
    g, s, k3, sh4 = synthetic_grid, synth_struct, synthetic_grid.k[:, None, None], (4, synthetic_grid.Nk, synthetic_grid.NMh, synthetic_grid.Nz)
    fb, tb, lb = jnp.array([0.0, 0.25, 0.6, 1.0], _F64), jnp.array([1.0, 4.5, 8.0, 15.0], _F64), jnp.array([0.05, 0.1, 0.5, 2.0], _F64)
    singles = jnp.stack([_EP("mixed", g, s, {"f_exp": fb[i], "tau_exp": tb[i], "lambda_NFW": lb[i]}) for i in range(4)])
    for arr in (jax.jit(jax.vmap(lambda f, t, lam: u_mixed(k3, s.c, s.r_s, f_exp=f, tau_exp=t, lambda_NFW=lam)))(fb, tb, lb), jax.jit(jax.vmap(lambda p: _EP("mixed", g, s, p)))({"f_exp": fb, "tau_exp": tb, "lambda_NFW": lb}), jax.jit(jax.vmap(lambda th: _EP("mixed", g, s, MIXED_PROFILE_SPEC.from_vector(th))))(jnp.stack([fb, tb, lb], axis=-1))):
        _f64(arr, sh4), _ac(arr, singles, rtol=1e-13, atol=1e-13)
    lam4, tau4 = jnp.array([0.08, 0.5, 1.0, 3.0], _F64), jnp.array([0.5, 2.5, 5.2, 20.0], _F64)
    nv, ev = jax.jit(jax.vmap(lambda lam: nfw_profile(g, s, {"lambda_NFW": lam})))(lam4), jax.jit(jax.vmap(lambda tau: exp_profile(g, s, {"tau_exp": tau})))(tau4)
    _f64(nv, sh4), _f64(ev, sh4), _ac(nv, jnp.stack([nfw_profile(g, s, {"lambda_NFW": lam4[i]}) for i in range(4)]), rtol=1e-13, atol=1e-13), _ac(ev, jnp.stack([exp_profile(g, s, {"tau_exp": tau4[i]}) for i in range(4)]), rtol=1e-13, atol=1e-13)
    rk = jnp.array([[0.0, 0.1, 0.5, 2.0], [-0.2, 0.49, 0.51, 10.0]], _F64)
    we, nu = tophat_window(rk), s.nu
    for arr in (_JIT_TH(rk), _VMAP_TH(rk)):
        _f64(arr, rk.shape), _ac(arr, we, rtol=1e-13, atol=1e-13)
    bm, bc = tinker10_bias(nu, delta_h=200.0, delta_wrt="mean"), tinker10_bias(nu, delta_h=200.0, delta_wrt="crit", Om_z=g.Om_z)
    _ac(_JIT_BM(nu), bm, rtol=1e-13, atol=1e-13), _ac(_VMAP_BM(nu), bm, rtol=1e-13, atol=1e-13), _ac(_JIT_BC(nu, g.Om_z), bc, rtol=1e-13, atol=1e-13), _ac(_VMAP_BCM(nu, g.Om_z), bc, rtol=1e-13, atol=1e-13)
    nub, omb = jnp.stack([0.8 * nu, nu, 1.3 * nu]), jnp.stack([jnp.clip(0.9 * g.Om_z, 0.05, 0.99), g.Om_z, jnp.clip(1.05 * g.Om_z, 0.05, 0.99)])
    bcb = _VMAP_BCB(nub, omb)
    _f64(bcb, (3, g.NMh, g.Nz)), _ac(bcb, jnp.stack([tinker10_bias(nub[i], delta_h=200.0, delta_wrt="crit", Om_z=omb[i]) for i in range(3)]), rtol=1e-13, atol=1e-13)

# 12. Phase 2: jax.eval_shape & vmap(compute_halo_structure) over batched CosmologyGrid
def test_phase2_eval_shape_and_batched_grid_vmap(synthetic_grid: CosmologyGrid) -> None:
    g, sh = synthetic_grid, (synthetic_grid.NMh, synthetic_grid.Nz)
    for kw, conv in (({}, "canonical"), ({"delta_h": 200.0, "delta_wrt": "crit", "use_mean_concentration": True, "halo_convention": "canonical"}, "canonical"), ({"delta_h": 500.0, "delta_wrt": "mean", "use_mean_concentration": False, "halo_convention": "legacy_dopplercib"}, "legacy_dopplercib")):
        ab = _call_conv(lambda kw=kw: jax.eval_shape(lambda gr: _CHS(gr, **kw), g), conv)
        assert isinstance(ab, HaloStructure) and _meta(ab) == (kw.get("delta_h", 200.0), kw.get("delta_wrt", "mean"), kw.get("use_mean_concentration", False), conv)
        assert all(isinstance(lf, jax.ShapeDtypeStruct) and lf.shape == sh and lf.dtype == _F64 for lf in jax.tree_util.tree_leaves(ab))
    grids = [g.with_overrides(H0=g.H0 * sc, Om0=g.Om0 * sc, Ocb0=g.Ocb0 * sc, Om_z=jnp.clip(g.Om_z * sc, 0.1, 0.98), Ocb_z=jnp.clip(g.Ocb_z * sc, 0.09, 0.96), rho_crit=g.rho_crit * sc**2, mean_density0=g.mean_density0 * sc**2, mean_cb_density0=g.mean_cb_density0 * sc**2, pk_grid=g.pk_grid * sc, pk_cb_grid=g.pk_cb_grid * sc) for sc in (0.9, 1.0, 1.15)]
    batched = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *grids)
    for kw in ({"delta_wrt": "mean", "halo_convention": "canonical"}, {"delta_wrt": "crit", "halo_convention": "canonical"}, {"delta_wrt": "mean", "halo_convention": "legacy_dopplercib"}):
        conv = kw["halo_convention"]
        vm = _call_conv(lambda kw=kw: jax.jit(jax.vmap(lambda gr: _CHS(gr, **kw)))(batched), conv)
        exp = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *[_call_conv(lambda gr=gr, kw=kw: _CHS(gr, **kw), conv) for gr in grids])
        assert isinstance(vm, HaloStructure) and vm.delta_wrt == kw["delta_wrt"] and vm.halo_convention == conv
        for a, r in zip(jax.tree_util.tree_leaves(vm), jax.tree_util.tree_leaves(exp), strict=True):
            _f64(a, (3, *sh)), _ac(a, r, rtol=1e-13, atol=1e-13)

# 13. jax_enable_x64 non-mutation (both True in-process and False in clean subprocess)
def test_compute_halo_structure_preserves_x64_config(synthetic_grid: CosmologyGrid) -> None:
    assert bool(jax.config.jax_enable_x64) is True
    _ = _CHS(synthetic_grid), HaloStructure.from_cosmology_grid(synthetic_grid)
    assert bool(jax.config.jax_enable_x64) is True
    script = (
        "import warnings, jax, jax.numpy as jnp, numpy as np\n"
        "from galCIB.cosmology import CosmologyGrid\nfrom galCIB.halo import HaloStructure, compute_halo_structure\n"
        "jax.config.update('jax_enable_x64', False)\n"
        "z, k, mh = np.linspace(0.2,1.4,3,np.float32), np.geomspace(1e-2,10,6,np.float32), np.geomspace(1e11,1e14,4,np.float32)\n"
        "pk = ((5e3*(k/0.05)**-1.5)[:,None]/(1+z[None,:])**2).astype(np.float32)\n"
        "with warnings.catch_warnings():\n warnings.simplefilter('ignore')\n"
        " g = CosmologyGrid.from_arrays(z=z,k=k,Mh=mh,chi=(800+1800*z).astype(np.float32),Hz=(67.66*np.sqrt(0.30966*(1+z)**3+0.69034)).astype(np.float32),H0=np.float32(67.66),Om0=np.float32(0.30966),Ode0=np.float32(0.69034),Ob_z=np.full(3,0.049,np.float32),Om_z=np.linspace(0.45,0.85,3,np.float32),rho_crit=np.linspace(1.5e11,5e11,3,np.float32),mean_density0=np.float32(3.9e10),pk_grid=pk,dlnpk_dlnk=np.linspace(0.8,-2.2,6,np.float32),hmf_grid=np.full((4,3),1e-4,np.float32),use_little_h=False)\n"
        " assert all(x.dtype==jnp.float32 for x in jax.tree_util.tree_leaves(g))\n"
        " s1, s2 = compute_halo_structure(g), HaloStructure.from_cosmology_grid(g)\n"
        "assert bool(jax.config.jax_enable_x64) is False and s1.c.dtype==s2.c.dtype==jnp.float32\n"
    )
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert res.returncode == 0, f"x64=False subprocess failed:\n{res.stdout}\n{res.stderr}"

# 14. Broadcasting shapes & float32 -> float64 promotion contracts
def test_broadcasting_shapes_and_float64_promotion() -> None:
    for sh in ((), (5,), (2, 3), (2, 3, 4)):
        _f64(tophat_window(jnp.asarray(np.linspace(-2.0, 5.0, int(np.prod(sh)) or 1, dtype=np.float32).reshape(sh))), sh, fin=True)
    for kv in (0.0, 0.01, 5.0):
        _f64(u_nfw(jnp.asarray(kv, _F32), jnp.asarray(5.0, _F32), jnp.asarray(0.2, _F32), lambda_NFW=jnp.asarray(1.0, _F32)), (), fin=True)
    _f64(u_exp(jnp.asarray(0.5, _F32), jnp.asarray(0.2, _F32), jnp.asarray(4.0, _F32)), (), fin=True)
    _f64(u_mixed(jnp.asarray(0.5, _F32), jnp.asarray(5.0, _F32), jnp.asarray(0.2, _F32), f_exp=jnp.asarray(0.3, _F32), tau_exp=jnp.asarray(4.0, _F32), lambda_NFW=jnp.asarray(0.2, _F32)), (), fin=True)
    k1 = jnp.array([0.0, 0.05, 0.5, 5.0], _F64)
    cr, rr, c2, r2 = jnp.array([[4.0, 6.0, 8.0]], _F64), jnp.array([[0.3, 0.2, 0.1]], _F64), jnp.full((3, 2), 5.5, _F64), jnp.full((3, 2), 0.18, _F64)
    lam_m, tau_m = jnp.array([0.2, 0.5, 1.0], _F64)[None, :, None], jnp.array([2.0, 5.0, 8.0], _F64)[None, :, None]
    _f64(u_nfw(k1, 6.0, 0.15), (4,)), _f64(u_nfw(k1[:, None], cr, rr), (4, 3)), _f64(u_nfw(k1[:, None, None], c2, r2, lambda_NFW=0.5), (4, 3, 2))
    u3l = u_nfw(k1[:, None, None], c2, r2, lambda_NFW=lam_m)
    _f64(u3l, (4, 3, 2))
    for m in range(3):
        _ac(u3l[:, m, :], u_nfw(k1[:, None], c2[m], r2[m], float(lam_m[0, m, 0])), rtol=1e-14)
    _f64(u_exp(k1, 0.2, 5.0), (4,)), _f64(u_exp(k1[:, None], rr, 5.0), (4, 3)), _f64(u_exp(k1[:, None, None], r2, tau_m), (4, 3, 2), fin=True)
    _f64(u_mixed(k1, 5.0, 0.2, f_exp=0.3, tau_exp=5.0, lambda_NFW=0.1), (4,)), _f64(u_mixed(k1[:, None], cr, rr, f_exp=0.3, tau_exp=5.0, lambda_NFW=0.1), (4, 3)), _f64(u_mixed(k1[:, None, None], c2, r2, f_exp=0.3, tau_exp=5.0, lambda_NFW=0.1), (4, 3, 2))
    for sh in ((), (4,), (3, 2), (2, 3, 2)):
        _f64(tinker10_bias(jnp.full(sh, 1.5, _F32), delta_wrt="mean"), sh)
    nu2, om1 = jnp.full((4, 3), 1.5, _F64), jnp.array([0.4, 0.6, 0.8], _F64)
    b2, b1 = tinker10_bias(nu2, delta_wrt="crit", Om_z=om1), tinker10_bias(nu2[0], delta_wrt="crit", Om_z=om1)
    _f64(b2, (4, 3)), _f64(b1, (3,)), _ac(b2[0], b1, rtol=1e-14)
