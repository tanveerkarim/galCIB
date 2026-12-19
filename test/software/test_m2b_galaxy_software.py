"""Software-level unit tests for Milestone 2b (``galCIB.physics.galaxy``)."""
import ast
import warnings
from dataclasses import FrozenInstanceError, replace as dc_replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
import galCIB
import galCIB.galaxy as legacy_galaxy_mod
import galCIB.physics as physics_mod
import galCIB.physics.galaxy as galaxy_mod
from galCIB.cosmology import CosmologyGrid
from galCIB.galaxy import HODModel, get_hod_model, register_hod_model
from galCIB.halo import HaloStructure, compute_halo_structure
from galCIB.numerics import enable_x64
from galCIB.params import ModelRegistry, ModelSpec, ParamSpec, load_config, save_config
from galCIB.physics.galaxy import (
    DESI_ELG_HOD as _ELG, DESI_ELG_HOD_SPEC as _SE, GHOD_HOD as _GHD, GHOD_HOD_SPEC as _SG,
    HOD_REGISTRY as _REG, SR_PER_DEG2, ZHENG05_HOD as _Z05, ZHENG05_HOD_SPEC as _SZ,
    GalaxySummary as _SUM, HODComponentFn, HODObject, HODOccupation as _OCC,
    comoving_volume_per_z_deg2, dndz_per_deg2_from_nbar as _DN, effective_galaxy_bias,
    evaluate_hod as _EH, evolving_log_mass_jax, galaxy_dndz_per_deg2 as _GD,
    galaxy_number_density, galaxy_summary as _GS, mean_halo_mass,
    nbar_from_dndz_per_deg2 as _NB, ncen_ghod, ncen_mhmq, ncen_zheng05,
    normalize_occupation_to_dndz as _NO, nsat_elg, nsat_zheng05,
    rescale_hod_to_dndz as _RH, resolve_dndz_per_deg2 as _RD, satellite_fraction,
)

enable_x64()
_ac, _eq, _F64, _F32, _J, _lv = npt.assert_allclose, npt.assert_array_equal, jnp.float64, jnp.float32, jnp.asarray, jax.tree_util.tree_leaves
_MODELS, _SPECS, _STK = ("DESI-ELG", "GHOD", "Zheng05"), (_SE, _SG, _SZ), lambda *xs: jax.tree_util.tree_map(lambda *ys: jnp.stack(ys), *xs)
_BAD_CONF, _BAD_FLAG = (None, 0, 1, "True", "False", 1.0, np.bool_(True), [True]), (None, 0, 1, "True")
_JIT_EH, _JIT_EHR = jax.jit(_EH, static_argnames=("name", "strict_conformity")), jax.jit(_EH, static_argnames=("name", "strict_conformity", "registry"))
_JIT_DV, _JIT_GD = jax.jit(comoving_volume_per_z_deg2), jax.jit(_GD)
_JIT_RH = jax.jit(_RH, static_argnames=("hod", "z_index", "strict_conformity", "allow_negative_alpha"))
_VM_NB, _VM_DN = jax.jit(jax.vmap(lambda g, d: _NB(g, dndz_per_deg2=d), in_axes=(None, 0))), jax.jit(jax.vmap(_DN, in_axes=(None, 0)))
_VM_NBN = jax.jit(jax.vmap(lambda g, pn, nt: _NB(g, dndz_per_deg2_normed=pn, Ntot_deg2=nt), in_axes=(None, None, 0)))
_VM_HD = jax.jit(jax.vmap(lambda n, g, s, p: ((o := _EH(n, g, p)), _GS(g, s, o)), in_axes=(None, None, None, 0)), static_argnums=(0,))
_VM_HV = jax.jit(jax.vmap(lambda n, sp, g, s, th: _GS(g, s, _EH(n, g, sp.from_vector(th))), in_axes=(None, None, None, None, 0)), static_argnums=(0, 1))
_VM_RH = jax.jit(jax.vmap(lambda g, h, p, d: _RH(g, h, p, dndz_per_deg2=d, z_index=0), in_axes=(None, None, None, 0)), static_argnums=(1,))
_VM_NO = jax.jit(jax.vmap(lambda g, o, pn, nt: _NO(g, o, dndz_per_deg2_normed=pn, Ntot_deg2=nt), in_axes=(None, None, None, 0)))

def _fin(x: Any) -> bool: return bool(np.all(np.isfinite(x)))
def _nan(x: Any) -> bool: return bool(np.all(np.isnan(x)))
def _sds(a: Any, sh: tuple[int, ...]) -> bool: return isinstance(a, jax.ShapeDtypeStruct) and a.shape == sh and a.dtype == _F64
def _f64(a: Any, sh: tuple[int, ...], fin: bool = False) -> None: assert a.shape == sh and a.dtype == _F64 and (not fin or _fin(a)), f"got {a.shape}, {a.dtype}"
def _raises(exc: type[BaseException], cases: Any) -> None:
    for fn, pat in cases:
        with pytest.raises(exc, match=pat):
            fn()
def _frozen(obj: Any, items: Any) -> None:
    _raises(FrozenInstanceError, [(lambda a=a, v=v: setattr(obj, a, v), None) for a, v in items])
def _nw(fn: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()
def _iw(fn: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return fn()
def _wrn(pat: str, fn: Any) -> Any:
    with pytest.warns(UserWarning, match=pat):
        return fn()
def _lc(a: Any, b: Any, rtol: float = 1e-14) -> None:
    for la, lb in zip(_lv(a), _lv(b), strict=True):
        _ac(la, lb, rtol=rtol, atol=1e-14)
def _le(a: Any, b: Any) -> None:
    for la, lb in zip(_lv(a), _lv(b), strict=True):
        _eq(la, lb)
def _mk_grid(nz: int = 3, nk: int = 6, nm: int = 101, *, use_little_h: bool = False, lo_m: float = 10.0, hi_m: float = 15.0) -> CosmologyGrid:
    z, k, mh = np.linspace(0.2, 1.4, nz), np.geomspace(1e-2, 10.0, nk), np.geomspace(10.0**lo_m, 10.0**hi_m, nm)
    hmf, pk = (1e-2 * (mh / 1e12) ** -1.0 * np.exp(-mh / 1e14))[:, None] / (1.0 + 0.3 * z[None, :]), (5e3 * (k / 0.05) ** -1.5)[:, None] / ((1.0 + z[None, :]) ** 2)
    return _iw(lambda: CosmologyGrid.from_arrays(z=z, k=k, Mh=mh, chi=800.0 + 1800.0 * z, Hz=67.66 * np.sqrt(0.30966 * (1.0 + z) ** 3 + 0.69034), H0=67.66, Om0=0.30966, Ode0=0.69034, Ob_z=np.full(nz, 0.049), Om_z=np.linspace(0.45, 0.85, nz), rho_crit=np.linspace(1.5e11, 5.0e11, nz), mean_density0=3.9e10, pk_grid=pk, dlnpk_dlnk=np.linspace(0.8, -2.2, nk), hmf_grid=hmf, use_little_h=use_little_h))
def _mk_spec(name: str = "custom_hod") -> ModelSpec: return ModelSpec(name, (ParamSpec("amp", 0.5, (0.0, 5.0), "", "Amplitude"), ParamSpec("scale", 2.0, (0.1, 10.0), "", "Fixed mult", fixed=True)), "Synthetic HOD.")
def _mk_hod(*, name: str = "custom_hod", strict_conformity: bool = True) -> HODObject: return HODObject(name, lambda g, p: p["amp"] * jax.nn.sigmoid(g.log10Mh - 12.0), lambda g, p: p["scale"] * p["amp"] * jax.nn.sigmoid(g.log10Mh - 12.5), _mk_spec(name), strict_conformity=strict_conformity)

@pytest.fixture(scope="module")
def env() -> tuple[CosmologyGrid, HaloStructure, CosmologyGrid, HaloStructure, jax.Array]:
    g, gh = _mk_grid(use_little_h=False), _mk_grid(use_little_h=True)
    return g, compute_halo_structure(g), gh, compute_halo_structure(gh), _DN(g, 2.0e-4)

# 1. Public exports, legacy interface & AST package hygiene
def test_exports_legacy_interface_and_physics_hygiene() -> None:
    assert "galaxy" in physics_mod.__all__ and physics_mod.galaxy is galaxy_mod
    exp = {"HODComponentFn", "HODOccupation", "HODObject", "DESI_ELG_HOD_SPEC", "GHOD_HOD_SPEC", "ZHENG05_HOD_SPEC", "DESI_ELG_HOD", "GHOD_HOD", "ZHENG05_HOD", "HOD_REGISTRY", "evolving_log_mass_jax", "ncen_ghod", "ncen_mhmq", "nsat_elg", "ncen_zheng05", "nsat_zheng05", "evaluate_hod", "SR_PER_DEG2", "GalaxySummary", "comoving_volume_per_z_deg2", "resolve_dndz_per_deg2", "nbar_from_dndz_per_deg2", "dndz_per_deg2_from_nbar", "galaxy_dndz_per_deg2", "galaxy_number_density", "effective_galaxy_bias", "satellite_fraction", "mean_halo_mass", "galaxy_summary", "normalize_occupation_to_dndz", "rescale_hod_to_dndz"}
    top = ("HOD_REGISTRY", "HODObject", "HODOccupation", "evaluate_hod", "GalaxySummary", "comoving_volume_per_z_deg2", "resolve_dndz_per_deg2", "nbar_from_dndz_per_deg2", "dndz_per_deg2_from_nbar", "galaxy_dndz_per_deg2", "galaxy_number_density", "effective_galaxy_bias", "satellite_fraction", "mean_halo_mass", "galaxy_summary", "normalize_occupation_to_dndz", "rescale_hod_to_dndz")
    assert set(galaxy_mod.__all__) == exp and all(hasattr(galaxy_mod, s) for s in exp) and galaxy_mod.HODComponentFn is HODComponentFn and SR_PER_DEG2 == pytest.approx((np.pi / 180.0) ** 2, rel=1e-15)
    assert legacy_galaxy_mod.__all__ == ["HODModel", "get_hod_model", "register_hod_model"] and all(hasattr(legacy_galaxy_mod, s) for s in legacy_galaxy_mod.__all__)
    assert all(s in galCIB.__all__ and getattr(galCIB, s) is getattr(galaxy_mod, s) for s in top) and all(s in galCIB.__all__ and getattr(galCIB, s) is getattr(legacy_galaxy_mod, s) for s in legacy_galaxy_mod.__all__)
    dm = SimpleNamespace(z=np.array([0.5, 1.0]), Mh=np.array([1e11, 1e12, 1e13]), log10Mh=np.array([11.0, 12.0, 13.0]))
    elg_l, z05_l = get_hod_model("DESI-ELG", dm), get_hod_model("Zheng05", dm)
    assert isinstance(elg_l, HODModel) and isinstance(z05_l, HODModel) and callable(register_hod_model) and elg_l.ncen((5.0, 11.6, 0.3, 0.05)).shape == (3,) and _fin(elg_l.ncen((5.0, 11.6, 0.3, 0.05)))
    pdir = Path(physics_mod.__file__).resolve().parent
    files = sorted(pdir.rglob("*.py"))
    assert {pdir / "__init__.py", pdir / "galaxy" / "__init__.py", pdir / "galaxy" / "models.py", pdir / "galaxy" / "observables.py"}.issubset(files)
    for p in files:
        src = p.read_text(encoding="utf-8")
        assert not any(t in src for t in ("/global/", "/pscratch/", "/Users/", "/home/")), f"Path in {p.name}"
        for nd in ast.walk(ast.parse(src, filename=str(p))):
            for m in ([a.name for a in nd.names] if isinstance(nd, ast.Import) else ([nd.module or ""] if isinstance(nd, ast.ImportFrom) and nd.level == 0 else [])):
                assert m != "galCIB" and not m.startswith("galCIB.") and not any(m == b or m.startswith(b + ".") for b in ("jax._src", "jax.experimental", "jax.extend")), f"Bad import {m} in {p.name}:{nd.lineno}"

# 2. Pure-theory HODObject & strict_conformity contract
def test_hod_object_pure_theory_and_strict_conformity(env: tuple) -> None:
    g, _, _, _, dndz = env
    assert all(not hasattr(h, "normalize_to_dndz") and not hasattr(h, "normalize_to_nbar") for h in (_ELG, _GHD, _Z05))
    for n in _MODELS:
        _f64(_nw(lambda n=n: _EH(n, g)).ncen, (g.NMh, g.Nz))
    sp, fn, vh, ones = _mk_spec(), (lambda gr, p: jnp.ones_like(gr.log10Mh)), _mk_hod(strict_conformity=True), jnp.ones((g.NMh, g.Nz), _F64)
    _raises(TypeError, [
        (lambda: HODObject("x", fn, fn, sp, strict_conformity=True, normalize_to_dndz=True), None), (lambda: HODObject("nc", fn, fn, sp), "strict_conformity"), (lambda: HODObject("pc", fn, fn, sp, True), None),  # type: ignore[call-arg,misc]
        *((lambda kw=kw, f=f: f(**kw), None) for kw in ({"dndz_per_deg2": dndz}, {"dndz_per_deg2_normed": dndz, "Ntot_deg2": 100.0}) for f in (lambda **kw: _ELG.evaluate(g, **kw), lambda **kw: _EH("DESI-ELG", g, **kw))),  # type: ignore[call-arg]
        *((lambda b=b, f=f: f(b), "strict_conformity") for b in _BAD_CONF for f in (lambda b: HODObject("b", fn, fn, sp, strict_conformity=b), vh.with_conformity, lambda b: _OCC(ones, ones, ones, b, "b"))),
        *((lambda b=b, f=f: f(b), "strict_conformity") for b in (0, 1, "True", "False", 1.0, np.bool_(True), [False]) for f in (lambda b: vh.evaluate(g, None, strict_conformity=b), lambda b: vh(g, None, strict_conformity=b), lambda b: _EH("DESI-ELG", g, None, strict_conformity=b))),
    ])
    assert _EH("DESI-ELG", g, strict_conformity=None).strict_conformity is True and _EH("GHOD", g, strict_conformity=None).strict_conformity is False and _mk_hod(strict_conformity=False).evaluate(g, strict_conformity=None).strict_conformity is False
    orig, elg_f = _mk_hod(name="conf_test", strict_conformity=True), _ELG.with_conformity(False)
    tog, same = orig.with_conformity(False), orig.with_conformity(True)
    assert orig.strict_conformity is True and tog.strict_conformity is False and same.strict_conformity is True and tog is not orig and same is not orig and (tog.name, tog.ncen_fn, tog.nsat_fn, tog.spec) == (orig.name, orig.ncen_fn, orig.nsat_fn, orig.spec)
    ot, of = _ELG.evaluate(g), elg_f.evaluate(g)
    assert _ELG.strict_conformity is True and elg_f.strict_conformity is False and ot.strict_conformity is True and of.strict_conformity is False
    _ac(ot.nsat, ot.ncen * of.nsat, rtol=1e-14), _ac(ot.nsat_cond, of.nsat_cond, rtol=1e-14)
# 3. HODObject immutability/hashability/validation & HODOccupation pair properties
def test_hod_object_immutability_hashability_validation_and_occupation(synthetic_grid: CosmologyGrid) -> None:
    g, nm, nz, sp = synthetic_grid, synthetic_grid.NMh, synthetic_grid.Nz, _mk_spec()
    hod, vfn = _mk_hod(strict_conformity=True), (lambda gr, p: jnp.ones_like(gr.log10Mh))
    _frozen(hod, (("name", "o"), ("ncen_fn", hod.nsat_fn), ("nsat_fn", hod.ncen_fn), ("spec", _mk_spec("o")), ("strict_conformity", False)))
    for conf in (None, True, False):
        a, b = hod.evaluate(g, None, strict_conformity=conf), hod(g, None, strict_conformity=conf)
        assert a.strict_conformity is b.strict_conformity and a.model_name == b.model_name
        _le(a, b)
    ha, hb, hf, tc = _ELG, _ELG.with_conformity(True), _ELG.with_conformity(False), [0]
    run_st = jax.jit(lambda h, gr, p: (tc.__setitem__(0, tc[0] + 1), h.evaluate(gr, p))[1], static_argnames=("h",))
    p1 = {k: _J(v, _F64) for k, v in _SE.defaults().items()}
    assert ha == hb and hash(ha) == hash(hb) and ha != hf and _iw(lambda: run_st(ha, g, p1)).strict_conformity is True and tc[0] == 1 and _iw(lambda: run_st(hb, g, {**p1, "As": _J(0.55, _F64)})).strict_conformity is True and tc[0] == 1 and _iw(lambda: run_st(hf, g, p1)).strict_conformity is False and tc[0] == 2 and dc_replace(ha, strict_conformity=False) == hf and ha.strict_conformity is True
    _raises(ValueError, [(lambda bn=bn: HODObject(bn, vfn, vfn, sp, strict_conformity=True), "non-empty string") for bn in ("", None, 123)])  # type: ignore[arg-type]
    _raises(TypeError, [
        *((lambda b=b: dc_replace(ha, strict_conformity=b), "strict_conformity") for b in _BAD_FLAG),  # type: ignore[arg-type]
        *((lambda f=bf: HODObject("b", f, vfn, sp, strict_conformity=True), "ncen_fn must be callable") for bf in (None, 42, "nc")),  # type: ignore[arg-type]
        *((lambda f=bf: HODObject("b", vfn, f, sp, strict_conformity=True), "nsat_fn must be callable") for bf in (None, 42, "nc")),  # type: ignore[arg-type]
        *((lambda bs=bs: HODObject("b", vfn, vfn, bs, strict_conformity=True), "ModelSpec") for bs in (None, {}, "spec", 123)),  # type: ignore[arg-type]
    ])
    for sh in ((), (nm + 1,), (nz,), (nm, nz + 1), (nm + 1, nz), (nm, nz, 1)):
        _raises(ValueError, [(lambda s=sh: HODObject("bn", lambda gr, p, ss=s: jnp.ones(ss, _F64), vfn, sp, strict_conformity=True).evaluate(g), r"bn\.ncen"), (lambda s=sh: HODObject("bs", vfn, lambda gr, p, ss=s: jnp.ones(ss, _F64), sp, strict_conformity=False).evaluate(g), r"bs\.nsat")])
    nc, mu = jnp.full((nm, nz), 0.25, _F64), jnp.full((nm, nz), 0.8, _F64)
    _raises(TypeError, [(lambda m=m: _OCC(nc, nc * mu, mu, True, m), "model_name must be a str") for m in (None, 123, ["DESI-ELG"])])  # type: ignore[arg-type]
    ot, of = _OCC(nc, nc * mu, mu, True, "t"), _OCC(nc, mu, mu, False, "t")
    _ac(ot.ntot, nc + nc * mu, rtol=1e-14), _ac(ot.cen_sat_pairs, ot.nsat, rtol=1e-14), _ac(ot.sat_sat_pairs, nc * mu * mu, rtol=1e-14)
    _ac(of.ntot, nc + mu, rtol=1e-14), _ac(of.cen_sat_pairs, nc * mu, rtol=1e-14), _ac(of.sat_sat_pairs, mu * mu, rtol=1e-14)
    _frozen(ot, (("ncen", jnp.zeros_like(nc)), ("nsat", jnp.zeros_like(nc)), ("nsat_cond", jnp.zeros_like(nc)), ("strict_conformity", False), ("model_name", "x")))

# 4. HOD_REGISTRY metadata, ModelSpec validate/vector round-trips & YAML/JSON config I/O
def test_hod_registry_specs_roundtrip_and_config_io(tmp_path: Path, env: tuple) -> None:
    g = env[0]
    assert _REG.category == "hod" and _REG.list_models() == list(_MODELS) and len(_REG) == 3
    schemas = (
        ("DESI-ELG", _ELG, _SE, True, ("gamma", "log10Mc", "sigmaM", "Ac", "As", "log10M0", "log10M1", "alpha_sat"), ("Ac", "log10M1"), {"Ac": 0.1, "As": 0.41, "alpha_sat": 0.81}),
        ("GHOD", _GHD, _SG, False, ("log10Mc", "sigmaM", "Ac", "As", "log10M0", "log10M1", "alpha_sat"), ("Ac", "log10M1"), {"Ac": 1.0, "As": 0.625, "alpha_sat": 0.81}),
        ("Zheng05", _Z05, _SZ, True, ("log10Mmin", "sigma_lnM", "log10M0", "log10M1", "alpha_sat", "mup_Mmin", "mup_M1"), ("mup_Mmin", "mup_M1"), {"mup_Mmin": 0.0, "mup_M1": 0.0}),
    )
    for name, hod, spec, sc, req, fix, defs in schemas:
        assert _REG.get(name) is hod and _REG.get_spec(name) == spec and hod.strict_conformity is sc and "nbar_target" not in spec.param_map and spec.required_params == _REG.required_params(name) == req and spec.fixed_params == fix and spec.free_params == tuple(k for k in req if k not in fix) and spec.description and spec.param_map["alpha_sat"].bounds == (0.0, 3.0)
        assert all(p.description and p.bounds is not None and p.bounds[0] <= p.default <= p.bounds[1] for p in spec.params) and all(spec.param_map[k].default == pytest.approx(v) for k, v in defs.items()) and all(spec.param_map[k].fixed is True for k in fix)
        d, v, fk = spec.defaults(), spec.validate(spec.defaults()), spec.free_params[0]
        vec, va, (lo, hi), miss = spec.to_vector(d), spec.to_vector(d, names=req), spec.param_map[fk].bounds, {k: val for k, val in d.items() if k != fk}  # type: ignore[misc]
        _f64(vec, (len(spec.free_params),)), _f64(va, (len(req),))
        rs, rsa = spec.from_vector(vec), spec.from_vector(va, names=req)
        assert v == d and v is not d and tuple(rs) == req and all(np.isclose(float(rs[k]), d[k], rtol=1e-14) and np.isclose(float(rsa[k]), d[k], rtol=1e-14) for k in req) and spec.validate(miss, allow_missing=True)[fk] == d[fk] and fk not in miss
        _raises(KeyError, [(lambda s=spec, dd=d: s.validate({**dd, "extra_bogus": 1.0}), "Unknown parameter"), (lambda s=spec, m=miss: s.validate(m), "Missing required parameter")])
        _raises(ValueError, [(lambda s=spec, dd=d, k=fk, x=hi + 10.0: s.validate({**dd, k: x}), "outside bounds"), (lambda s=spec, dd=d, k=fk, x=lo - 10.0: s.validate({**dd, k: x}), "outside bounds"), (lambda s=spec, dd=d, k=fk: s.validate({**dd, k: float("nan")}), "must be finite")])
    payload = {"specs": {n: _REG.get_spec(n).to_dict() for n in _MODELS}, "defaults": {n: _REG.get_spec(n).defaults() for n in _MODELS}}
    for ext in (".yaml", ".yml", ".json"):
        save_config(payload, cfg := tmp_path / f"hod_models{ext}")
        ld = load_config(cfg)
        for name, exp_s in zip(_MODELS, _SPECS, strict=True):
            assert ModelSpec.from_dict(ld["specs"][name]) == exp_s and _EH(name, g, ld["defaults"][name]).strict_conformity is _EH(name, g, None).strict_conformity
            _lc(_EH(name, g, ld["defaults"][name]), _EH(name, g, None))

# 5. Static key validation, non-mapping params, S4 registry mismatch & local registry isolation
def test_key_validation_non_mapping_s4_and_local_registry(env: tuple) -> None:
    g = env[0]
    _raises(KeyError, [(lambda: _EH("NonExistentHOD", g), "Unknown hod model"), (lambda: _REG.get("NonExistentHOD"), "Unknown hod model")])
    for name in _MODELS:
        hod, spec, d = _REG.get(name), _REG.get_spec(name), _REG.get_spec(name).defaults()
        _raises(KeyError, [(lambda n=name, dd=d: _EH(n, g, {**dd, "bogus": 1.0}), r"Unknown parameter.*bogus"), (lambda h=hod, dd=d: h.evaluate(g, {**dd, "typo": 0.0}), r"Unknown parameter.*typo"), *((lambda n=name, inc={k: v for k, v in d.items() if k != fk}, fk=fk: _EH(n, g, inc), rf"Missing required parameter.*{fk}") for fk in spec.free_params), *((lambda h=hod, inc={k: v for k, v in d.items() if k != fk}, fk=fk: h.evaluate(g, inc), rf"Missing required parameter.*{fk}") for fk in spec.free_params)])
        fo = {k: d[k] for k in spec.free_params}
        snap, of = dict(fo), _EH(name, g, fo)
        assert fo == snap and all(fk not in fo for fk in spec.fixed_params)
        _le(of, _EH(name, g, None)), _le(of, _EH(name, g, d))
    z05_b, z05_e = _EH("Zheng05", g), _EH("Zheng05", g, {**_SZ.defaults(), "mup_Mmin": 1.0, "mup_M1": 0.8})
    elg_f, custom = {k: _J(v, _F64) for k, v in _SE.defaults().items() if k not in _SE.fixed_params}, _mk_hod(strict_conformity=True)
    grads = jax.jit(jax.grad(lambda p: jnp.sum(_EH("DESI-ELG", g, p).ntot)))(elg_f)
    assert not np.allclose(z05_e.ncen, z05_b.ncen) and not np.allclose(z05_e.nsat, z05_b.nsat) and set(grads) == set(_SE.free_params) and all(gv.dtype == _F64 and _fin(gv) for gv in grads.values())
    _lc(_JIT_EH("DESI-ELG", g, elg_f), _EH("DESI-ELG", g, elg_f))
    _raises(TypeError, [(lambda b=b, f=f: f(b), "named Mapping") for b in ([0.5, 2.0], (0.5, 2.0), "amp=0.5", 42, np.array([0.5])) for f in (lambda b: _EH("DESI-ELG", g, b), lambda b: custom.evaluate(g, b))])  # type: ignore[arg-type]
    hod_s, ns, lreg = _mk_hod(name="sot_hod", strict_conformity=True), ModelSpec("sot_hod", (ParamSpec("amp", 0.5, (0.0, 5.0)), ParamSpec("scale", 5.0, (0.1, 10.0), fixed=True)), "Updated."), ModelRegistry("hod")
    lreg.register("sot_hod_bad", hod_s, ns)
    _raises(ValueError, [(lambda: _EH("sot_hod_bad", g, None, registry=lreg), "Registry spec mismatch")])
    hod_u = hod_s.with_spec(ns)
    lreg.register("sot_hod_good", hod_u, ns)
    assert hod_u is not hod_s and hod_s.spec.defaults()["scale"] == pytest.approx(2.0) and hod_u.spec == ns and hod_u.strict_conformity is hod_s.strict_conformity
    _lc(_EH("sot_hod_good", g, None, registry=lreg), hod_s.evaluate(g, {"amp": 0.5, "scale": 5.0}))
    gb, ct, cf, reg = list(_REG.list_models()), _mk_hod(name="local_conf_true", strict_conformity=True), _mk_hod(name="local_conf_false", strict_conformity=False), ModelRegistry("hod")
    reg.register(ct.name, ct, ct.spec), reg.register(cf.name, cf, cf.spec)
    _raises(ValueError, [(lambda: reg.register(ct.name, ct, ct.spec, overwrite=False), "already registered")])
    reg.register(ct.name, ct, ct.spec, overwrite=True)
    ot, of = _EH("local_conf_true", g, registry=reg), _EH("local_conf_false", g, registry=reg)
    assert reg.list_models() == ["local_conf_false", "local_conf_true"] and ot.strict_conformity is True and of.strict_conformity is False and (ot.model_name, of.model_name) == ("local_conf_true", "local_conf_false") and _REG.list_models() == gb and "local_conf_true" not in _REG and "local_conf_false" not in _REG
    _lc(_JIT_EHR("local_conf_true", g, None, registry=reg), ot)
    _raises(KeyError, [(lambda: _EH("local_conf_true", g), "Unknown hod model")])
# 6. P3 allow_negative_alpha default rejection, opt-in warning, <= -1 rejection & jit NaN
def test_allow_negative_alpha_contract_and_jit_nan(env: tuple) -> None:
    g, _, _, _, dndz = env
    lm = g.log10Mh
    for ba in (-0.31, -1e-6, jnp.array([0.5, -0.01], _F64)):
        x = lm[:, None] if jnp.ndim(ba) else lm
        _raises(ValueError, [(lambda x=x, a=ba: nsat_elg(x, 0.2, 11.5, 13.0, a), "alpha_sat must be >= 0.0"), (lambda x=x, a=ba: nsat_zheng05(x, 11.5, 12.8, a), "alpha_sat must be >= 0.0")])
    sz, zz = _nw(lambda: (nsat_elg(lm, 0.2, 11.5, 13.0, 0.0), nsat_zheng05(lm, 11.5, 12.8, 0.0)))
    _f64(sz, lm.shape, fin=True), _f64(zz, lm.shape, fin=True)
    assert _nan(jax.jit(lambda a: nsat_elg(lm, 0.2, 11.5, 13.0, a))(_J(-0.2, _F64))) and _nan(jax.jit(lambda a: nsat_zheng05(lm, 11.5, 12.8, a))(_J(-0.2, _F64)))
    for name in _MODELS:
        spec, hod = _REG.get_spec(name), _REG.get(name)
        bp, np_p = {**spec.defaults(), "alpha_sat": -0.25}, {**spec.defaults(), "alpha_sat": -0.1983}
        _raises(ValueError, [(lambda s=spec, p=bp: s.validate(p), "outside bounds"), (lambda n=name, p=bp: _EH(n, g, p), "alpha_sat must be >= 0.0")])
        assert _nan(jax.jit(lambda a, n=name, d=spec.defaults(): _EH(n, g, {**d, "alpha_sat": a}))(_J(-0.25, _F64)).nsat)
        oe, oo = _wrn("allow_negative_alpha=True", lambda n=name, p=np_p: _EH(n, g, p, allow_negative_alpha=True)), _wrn("allow_negative_alpha=True", lambda h=hod, p=np_p: h.evaluate(g, p, allow_negative_alpha=True))
        assert _fin(oe.nsat)
        _ac(oe.nsat, oo.nsat, rtol=1e-14)
    _f64(_wrn("allow_negative_alpha=True", lambda: nsat_elg(lm, 0.2, 11.5, 13.0, -0.31, allow_negative_alpha=True)), lm.shape, fin=True)
    _f64(_wrn("allow_negative_alpha=True", lambda: nsat_zheng05(lm, 11.5, 12.8, -0.1983, allow_negative_alpha=True)), lm.shape, fin=True)
    rn, fn = _wrn("allow_negative_alpha=True", lambda: _RH(g, _GHD, {**_SG.defaults(), "alpha_sat": -0.31}, dndz_per_deg2=dndz, allow_negative_alpha=True))
    assert fn.dtype == _F64 and _fin(fn) and _fin(rn["As"])
    for bad in (-1.0, -1.5):
        with pytest.warns(UserWarning, match="allow_negative_alpha=True"), pytest.raises(ValueError, match="strictly > -1.0"):
            nsat_elg(lm, 0.2, 11.5, 13.0, bad, allow_negative_alpha=True)
        with pytest.warns(UserWarning, match="allow_negative_alpha=True"), pytest.raises(ValueError, match="strictly > -1.0"):
            _EH("GHOD", g, {**_SG.defaults(), "alpha_sat": bad}, allow_negative_alpha=True)
    jit_opt = jax.jit(lambda a: nsat_elg(lm, 0.2, 11.5, 13.0, a, allow_negative_alpha=True))
    assert _fin(_wrn("allow_negative_alpha=True", lambda: jit_opt(_J(-0.31, _F64)))) and _nan(jit_opt(_J(-1.0, _F64))) and _nan(jit_opt(_J(-1.5, _F64)))
    _raises(TypeError, [(lambda b=bf, f=f: f(b), "allow_negative_alpha") for bf in _BAD_FLAG for f in (lambda b: nsat_elg(lm, 0.2, 11.5, 13.0, 0.8, allow_negative_alpha=b), lambda b: nsat_zheng05(lm, 11.5, 12.8, 0.8, allow_negative_alpha=b), lambda b: _ELG.evaluate(g, None, allow_negative_alpha=b), lambda b: _EH("DESI-ELG", g, None, allow_negative_alpha=b))])  # type: ignore[arg-type]

# 7. S1/S2/S3/N1 warnings, concrete domain guards, traced NaN & coarse-mass warning
def test_s1_s2_s3_n1_warnings_and_domain_guards(env: tuple) -> None:
    g, _, gh, _, _ = env
    ed, gd, zd = _SE.defaults(), _SG.defaults(), _SZ.defaults()
    for n, p, sc in (("DESI-ELG", None, False), ("GHOD", None, True), ("DESI-ELG", {k: v for k, v in ed.items() if k != "Ac"}, False)):
        _wrn("Overriding strict_conformity", lambda n=n, p=p, sc=sc: _EH(n, g, p, strict_conformity=sc))
    assert _nw(lambda: _EH("DESI-ELG", g, ed, strict_conformity=False)).strict_conformity is False and _nw(lambda: _EH("GHOD", g, gd, strict_conformity=True)).strict_conformity is True
    for n in _MODELS:
        _wrn("use_little_h=True", lambda n=n: _EH(n, gh, None))
        assert _nw(lambda n=n: _EH(n, gh, _REG.get_spec(n).defaults())).ncen.dtype == _F64
    _wrn(r"use_little_h=True.*log10M1", lambda: _EH("DESI-ELG", gh, {k: v for k, v in ed.items() if k != "log10M1"}))
    _nw(lambda: _EH("DESI-ELG", gh, {k: v for k, v in ed.items() if k != "Ac"}))
    _raises(ValueError, [
        *((lambda n=n, dd=dd, k=k, s=bs: _EH(n, g, {**dd, k: s}), k) for bs in (0.0, -0.1) for n, dd, k in (("DESI-ELG", ed, "sigmaM"), ("GHOD", gd, "sigmaM"), ("Zheng05", zd, "sigma_lnM"))),
        (lambda: _EH("DESI-ELG", g, {**ed, "Ac": -0.05}), "Ac"), (lambda: _EH("GHOD", g, {**gd, "Ac": -0.05}), "Ac"), (lambda: _EH("DESI-ELG", g, {**ed, "As": -0.1}), "As"),
        *((lambda n=n, dd=dd, k=k, x=nf: _EH(n, g, {**dd, k: x}), "must be finite") for nf in (float("nan"), float("inf"), float("-inf")) for n, dd, k in (("DESI-ELG", ed, "gamma"), ("Zheng05", zd, "log10Mmin"))),
    ])
    _f64(_nw(lambda: _EH("Zheng05", g, {**zd, "sigma_lnM": jnp.array([[0.35, 0.40, 0.45]], _F64)})).ncen, (g.NMh, g.Nz), fin=True)
    sig_h = HODObject("arr_sig", lambda gr, p: ncen_ghod(gr.log10Mh[:, None], 12.0, p["sigmaM"], p["Ac"]), lambda gr, p: jnp.zeros((gr.NMh, gr.Nz), _F64), ModelSpec("arr_sig", (ParamSpec("sigmaM", 0.3, (0.01, 2.0)), ParamSpec("Ac", 0.1, (0.0, 2.0))), "d"), strict_conformity=False)
    _f64(_nw(lambda: sig_h.evaluate(g, {"sigmaM": jnp.array([[0.25, 0.30, 0.35]], _F64), "Ac": 0.1})).ncen, (g.NMh, g.Nz), fin=True)
    ej, zj, ln = {k: _J(v, _F64) for k, v in ed.items()}, {k: _J(v, _F64) for k, v in zd.items()}, jnp.array([11.5, jnp.nan, 13.0], _F64)
    assert all(_nan(_JIT_EH("DESI-ELG", g, {**ej, k: _J(bv, _F64)}).nsat) for k, bv in (("sigmaM", 0.0), ("sigmaM", -0.2), ("Ac", -0.1), ("As", -0.1))) and all(_nan(_JIT_EH("Zheng05", g, {**zj, "sigma_lnM": _J(bs, _F64)}).ncen) for bs in (0.0, -0.3))
    assert all(np.isfinite(float(o[0])) and np.isnan(float(o[1])) and np.isfinite(float(o[2])) for o in (ncen_ghod(ln, 12.0, 0.3, 0.1), ncen_mhmq(ln, 5.0, 12.0, 0.3, 0.1), nsat_elg(ln, 0.4, 11.5, 13.0, 0.8), ncen_zheng05(ln, 11.5, 0.4), nsat_zheng05(ln, 11.5, 12.8, 1.0)))
    _wrn("under-resolves", lambda: _EH("DESI-ELG", _mk_grid(nm=100, lo_m=7.0, hi_m=15.0)))
    _f64(_nw(lambda: _EH("DESI-ELG", _mk_grid(nm=161, lo_m=7.0, hi_m=15.0))).ncen, (161, 3))
# 8. Shapes, float64 promotion, primitive & custom HOD broadcasting
def test_shapes_dtypes_primitives_and_broadcasting(env: tuple) -> None:
    g, st, gh, sth, _ = env
    for gr, s in ((g, st), (gh, sth)):
        for n in _MODELS:
            for sc in (True, False):
                occ = _iw(lambda n=n, gr=gr, sc=sc: _EH(n, gr, strict_conformity=sc))
                assert occ.strict_conformity is sc and occ.model_name == n
                for fn in ("ncen", "nsat", "nsat_cond", "ntot", "cen_sat_pairs", "sat_sat_pairs"):
                    _f64(getattr(occ, fn), (gr.NMh, gr.Nz), fin=True)
                sm, dn, nb = _GS(gr, s, occ), _GD(gr, occ), galaxy_number_density(gr, occ)
                for a, r in ((sm.dndz_per_deg2, dn), (sm.nbar_g, nb), (sm.b_eff, effective_galaxy_bias(gr, s, occ)), (sm.f_sat, satellite_fraction(gr, occ)), (sm.mean_Mh, mean_halo_mass(gr, occ))):
                    _f64(a, (gr.Nz,), fin=True), _f64(r, (gr.Nz,), fin=True), _ac(a, r, rtol=1e-14, atol=1e-14)
                _ac(_NB(gr, dndz_per_deg2=dn), nb, rtol=1e-14, atol=1e-14), _ac(_DN(gr, nb), dn, rtol=1e-14, atol=1e-14)
    lm32, z32 = jnp.array([11.0, 12.0, 13.0, 14.0], _F32), jnp.array([0.2, 0.8, 1.5], _F32)
    for arr, sh in ((evolving_log_mass_jax(jnp.float32(11.5), jnp.float32(0.4), jnp.float32(1.0)), ()), (evolving_log_mass_jax(11.5, 0.4, z32), (3,)), (ncen_ghod(jnp.float32(12.0), jnp.float32(12.0), jnp.float32(0.3), jnp.float32(0.1)), ()), (ncen_ghod(lm32, 12.0, 0.3, 0.1), (4,)), (ncen_mhmq(lm32, 5.0, 12.0, 0.3, 0.1), (4,)), (nsat_elg(lm32, 0.2, 11.5, 13.0, 0.8), (4,))):
        _f64(arr, sh)
    zc1, zc2 = ncen_zheng05(lm32, 11.5, 0.4), ncen_zheng05(lm32[:, None], 11.5, 0.4, z=z32[None, :], mup_Mmin=0.3)
    zs1, zs2 = nsat_zheng05(lm32[:, None], 11.5, 12.8, 1.0, z=z32[None, :], mup_M1=0.2), nsat_zheng05(lm32[:, None], 11.5, 12.8, 1.0, ncen=zc2, z=z32[None, :], mup_M1=0.2)
    _f64(zc1, (4,)), _f64(zc2, (4, 3)), _f64(zs1, (4, 3)), _f64(zs2, (4, 3)), _ac(zs2, zc2 * zs1, rtol=1e-14, atol=1e-14)
    # Pre-allocated float32 arrays avoid XLA vs eager float32 linspace rounding diffs.
    am, az = _J(np.linspace(0.1, 0.9, g.NMh, dtype=np.float32)), _J(np.linspace(0.2, 0.8, g.Nz, dtype=np.float32))[None, :]
    pool = {"1d_m": am, "2d_m_1": am[:, None], "2d_1_z": az, "2d_1_1": jnp.full((1, 1), 0.5, _F32), "2d_m_z": am[:, None] * az}
    for nk, sk in (("1d_m", "1d_m"), ("1d_m", "2d_1_z"), ("2d_m_1", "2d_1_z"), ("2d_1_z", "2d_m_1"), ("2d_1_1", "2d_m_z"), ("2d_m_z", "2d_m_z")):
        for sc in (True, False):
            bh = HODObject(f"bc_{nk}_{sk}", lambda gr, p, k=nk: p["amp"] * pool[k], lambda gr, p, k=sk: p["scale"] * pool[k], _mk_spec(f"bc_{nk}_{sk}"), strict_conformity=sc)
            oe, oj = bh.evaluate(g), jax.jit(lambda gr, h=bh: h.evaluate(gr))(g)
            for fn in ("ncen", "nsat", "nsat_cond", "ntot", "cen_sat_pairs", "sat_sat_pairs"):
                _f64(getattr(oe, fn), (g.NMh, g.Nz), fin=True)
            _ac(oe.nsat, oe.ncen * oe.nsat_cond, rtol=1e-14) if sc else _eq(oe.nsat, oe.nsat_cond)
            _lc(oj, oe)
# 9. Pytree round-trips, immutability & observables shape mismatch errors
def test_pytrees_immutability_and_observables_shape_errors(env: tuple) -> None:
    g, st, _, _, dndz = env
    nm, nz = g.NMh, g.Nz
    for n, conf in (("DESI-ELG", True), ("GHOD", False)):
        occ = _EH(n, g, strict_conformity=conf)
        lf, td = jax.tree_util.tree_flatten(occ)
        rs, sc = jax.tree_util.tree_unflatten(td, lf), jax.tree_util.tree_map(lambda x: 3.0 * x, occ)
        assert len(lf) == len(occ.tree_flatten()[0]) == 3 and occ.tree_flatten()[1] == (conf, n) and isinstance(rs, _OCC) and isinstance(sc, _OCC) and rs.strict_conformity is sc.strict_conformity is conf and rs.model_name == sc.model_name == n
        _le(rs, occ), _ac(sc.ncen, 3.0 * occ.ncen, rtol=1e-14), _ac(sc.nsat, 3.0 * occ.nsat, rtol=1e-14), _ac(sc.nsat_cond, 3.0 * occ.nsat_cond, rtol=1e-14)
    occ, sm = _EH("DESI-ELG", g), _GS(g, st, _EH("DESI-ELG", g))
    lf, td = jax.tree_util.tree_flatten(sm)
    rs, sc = jax.tree_util.tree_unflatten(td, lf), jax.tree_util.tree_map(lambda x: 2.0 * x, sm)
    assert len(lf) == len(sm.tree_flatten()[0]) == 5 and sm.tree_flatten()[1] is None and isinstance(rs, _SUM) and isinstance(sc, _SUM)
    _le(rs, sm), _ac(sc.dndz_per_deg2, 2.0 * sm.dndz_per_deg2, rtol=1e-14), _ac(sc.nbar_g, 2.0 * sm.nbar_g, rtol=1e-14), _ac(sc.mean_Mh, 2.0 * sm.mean_Mh, rtol=1e-14)
    _frozen(sm, [(a, jnp.zeros_like(sm.nbar_g)) for a in ("dndz_per_deg2", "nbar_g", "b_eff", "f_sat", "mean_Mh")])
    bad_o = (_OCC(jnp.ones((nm + 1, nz), _F64), occ.nsat, occ.nsat_cond, True, "b1"), _OCC(occ.ncen, jnp.ones((nm, nz + 1), _F64), occ.nsat_cond, True, "b2"), _OCC(occ.ncen, occ.nsat, jnp.ones((nm + 1, nz), _F64), True, "b3"), _OCC(occ.ncen, occ.nsat, jnp.ones((nm, nz + 1), _F64), False, "b4"), _OCC(jnp.ones((nm, nz + 2), _F64), jnp.ones((nm, nz + 2), _F64), jnp.ones((nm, nz + 2), _F64), False, "b5"))
    _raises(ValueError, [(lambda b=bo, f=f: f(b), "HODOccupation shapes") for bo in bad_o for f in (lambda b: _GD(g, b), lambda b: galaxy_number_density(g, b), lambda b: effective_galaxy_bias(g, st, b), lambda b: satellite_fraction(g, b), lambda b: mean_halo_mass(g, b), lambda b: _GS(g, st, b), lambda b: _NO(g, b, dndz_per_deg2=dndz))])
    for bsh in ((nm + 1, nz), (nm, nz + 1)):
        bs = HaloStructure(st.r_delta, st.c, st.r_s, st.nu, jnp.ones(bsh, _F64))
        _raises(ValueError, [(lambda s=bs: effective_galaxy_bias(g, s, occ), r"HaloStructure\.b_h shape"), (lambda s=bs: _GS(g, s, occ), r"HaloStructure\.b_h shape")])
# 10. Angular helpers jit/vmap, compile-once JIT retrace & jax.eval_shape
def test_jit_retrace_eval_shape_and_angular_helpers(env: tuple) -> None:
    g, st, _, _, dndz = env
    occ, dV = _EH("DESI-ELG", g), comoving_volume_per_z_deg2(g)
    dn, db, pn, ntb = _GD(g, occ), jnp.stack([0.5 * dndz, dndz, 1.5 * dndz]), dndz / float(jnp.sum(dndz * g.w_z)), jnp.array([500.0, 1000.0, 2000.0], _F64)
    nb_v, nb_nv = _VM_NB(g, db), _VM_NBN(g, pn, ntb)
    _f64(dV, (g.Nz,)), _f64(nb_v, (3, g.Nz)), _f64(nb_nv, (3, g.Nz)), _ac(_JIT_DV(g), dV, rtol=1e-14), _ac(_JIT_GD(g, occ), dn, rtol=1e-14), _ac(_VM_DN(g, nb_v), db, rtol=1e-14), _ac(nb_nv, (pn[None, :] * ntb[:, None]) / dV[None, :], rtol=1e-14)
    ec, pc, cc, ch = [0], [0], [0], _mk_hod(name="jit_custom", strict_conformity=True)
    run_elg = jax.jit(lambda p: (ec.__setitem__(0, ec[0] + 1), (o := _EH("DESI-ELG", g, p)), _GS(g, st, o))[1:])
    pair_stat = jax.jit(lambda o: (pc.__setitem__(0, pc[0] + 1), jnp.sum(o.cen_sat_pairs + o.sat_sat_pairs))[1])
    run_c = jax.jit(lambda p: (cc.__setitem__(0, cc[0] + 1), _GS(g, st, ch.evaluate(g, p)))[1])
    p1 = {k: _J(v, _F64) for k, v in _SE.defaults().items()}
    o1, _ = run_elg(p1)
    o2, s2 = run_elg(p2 := {**p1, "As": _J(0.55, _F64)})
    _ = pair_stat(o1), pair_stat(o2), pair_stat(_EH("DESI-ELG", g, p1, strict_conformity=False)), pair_stat(_EH("GHOD", g, strict_conformity=False))
    assert ec[0] == 1 and pc[0] == 3 and run_c({"amp": _J(0.4, _F64)}).nbar_g.dtype == _F64 and cc[0] == 1
    _lc(o2, eo2 := _EH("DESI-ELG", g, p2)), _lc(s2, _GS(g, st, eo2)), _lc(run_c(cp2 := {"amp": _J(1.2, _F64)}), _GS(g, st, ch.evaluate(g, cp2)))
    assert cc[0] == 1
    for n in _MODELS:
        ao, an, asm = jax.eval_shape(lambda gr, nm=n: _EH(nm, gr), g), jax.eval_shape(lambda gr, d, nm=n: _NO(gr, _EH(nm, gr), dndz_per_deg2=d), g, dndz), jax.eval_shape(lambda gr, s, nm=n: _GS(gr, s, _EH(nm, gr)), g, st)
        assert isinstance(ao, _OCC) and ao.strict_conformity is _REG.get(n).strict_conformity and ao.model_name == n and isinstance(an, _OCC) and isinstance(asm, _SUM) and len(_lv(asm)) == 5 and all(_sds(lf, (g.NMh, g.Nz)) for lf in (*_lv(ao), *_lv(an))) and all(_sds(lf, (g.Nz,)) for lf in _lv(asm))
    ac = jax.eval_shape(lambda gr, p: ch.evaluate(gr, p, strict_conformity=False), g, {"amp": jax.ShapeDtypeStruct((), _F64)})
    assert isinstance(ac, _OCC) and ac.strict_conformity is False and ac.model_name == "jit_custom" and all(_sds(lf, (g.NMh, g.Nz)) for lf in _lv(ac))

# 11. jax.vmap over parameter dicts, packed vectors & batched (grid, structure, params)
def test_vmap_dicts_vectors_and_batched_grid(env: tuple) -> None:
    g, st, nb = env[0], env[1], 4
    for n in _MODELS:
        spec, base = _REG.get_spec(n), _REG.get_spec(n).defaults()
        fk, (lo, hi) = spec.free_params[0], spec.param_map[spec.free_params[0]].bounds  # type: ignore[misc]
        bd = {**{k: jnp.full((nb,), v, _F64) for k, v in base.items()}, fk: _J(np.clip(base[fk] + np.linspace(-0.05 * (hi - lo), 0.05 * (hi - lo), nb), lo + 1e-3, hi - 1e-3), _F64)}
        ro = [_EH(n, g, {k: bd[k][i] for k in base}) for i in range(nb)]
        ros, rss, (vo, vs) = _STK(*ro), _STK(*[_GS(g, st, o) for o in ro]), _VM_HD(n, g, st, bd)
        assert isinstance(vo, _OCC) and isinstance(vs, _SUM) and vo.strict_conformity is _REG.get(n).strict_conformity and vo.model_name == n
        for a, e in zip(_lv(vo), _lv(ros), strict=True):
            _f64(a, (nb, g.NMh, g.Nz)), _ac(a, e, rtol=1e-14, atol=1e-14)
        for got in (vs, _VM_HV(n, spec, g, st, jnp.stack([spec.to_vector({k: bd[k][i] for k in base}) for i in range(nb)]))):
            for a, e in zip(_lv(got), _lv(rss), strict=True):
                _f64(a, (nb, g.Nz)), _ac(a, e, rtol=1e-14, atol=1e-14)
    ch, gs, bp = _mk_hod(name="vmap_custom", strict_conformity=True), [g.with_overrides(hmf_grid=g.hmf_grid * s, pk_grid=g.pk_grid * s) for s in (0.9, 1.0, 1.15)], {"amp": jnp.array([0.3, 0.5, 0.8], _F64)}
    sts = [compute_halo_structure(gr) for gr in gs]
    vm, ex = jax.jit(jax.vmap(lambda gr, s, p: _GS(gr, s, ch.evaluate(gr, p))))(_STK(*gs), _STK(*sts), bp), _STK(*[_GS(gs[i], sts[i], ch.evaluate(gs[i], {"amp": bp["amp"][i]})) for i in range(3)])
    for a, r in zip(_lv(vm), _lv(ex), strict=True):
        _f64(a, (3, g.Nz)), _ac(a, r, rtol=1e-14, atol=1e-14)

# 12. jax.grad through normalize_occupation_to_dndz + galaxy_summary & grid/structure leaves
def test_grad_through_galaxy_summary_and_grid_leaves(env: tuple) -> None:
    g, st, _, _, dndz = env
    fp, occ = {k: _J(v, _F64) for k, v in _SE.defaults().items() if k not in _SE.fixed_params}, _EH("DESI-ELG", g)
    gp, gd = jax.jit(jax.grad(lambda p, d: jnp.sum((s := _GS(g, st, _NO(g, _EH("DESI-ELG", g, p), dndz_per_deg2=d))).dndz_per_deg2 + s.nbar_g + s.b_eff + s.f_sat + jnp.log(s.mean_Mh)), argnums=(0, 1)))(fp, dndz)
    assert set(gp) == set(_SE.free_params) and all(v.shape == () and v.dtype == _F64 and _fin(v) for v in gp.values())
    _f64(gd, (g.Nz,), fin=True)
    for arr in (jax.jit(jax.grad(lambda h: jnp.sum((s := _GS(dc_replace(g, hmf_grid=h), st, occ)).dndz_per_deg2 + s.nbar_g + s.b_eff + s.f_sat + jnp.log(s.mean_Mh))))(g.hmf_grid), jax.jit(jax.grad(lambda b: jnp.sum(_GS(g, dc_replace(st, b_h=b), occ).b_eff)))(st.b_h)):
        _f64(arr, (g.NMh, g.Nz), fin=True)
        assert float(jnp.linalg.norm(arr)) > 0.0
# 13. normalize_occupation_to_dndz contracts, errors, zeros, warnings, jit, vmap & traced NaN
def test_normalize_occupation_contracts_jit_vmap_and_nan(env: tuple) -> None:
    g, st, _, _, dndz = env
    nz, oe, og, ntot = g.Nz, _EH("DESI-ELG", g), _EH("GHOD", g), float(jnp.sum(dndz * g.w_z))
    pn, nv = dndz / ntot, _J(ntot, _F64)
    assert _RD(g) is None
    _raises(ValueError, [
        *((lambda k=kw, f=f: f(**k), "Cannot specify 'dndz_per_deg2'") for kw in ({"dndz_per_deg2": dndz, "dndz_per_deg2_normed": pn}, {"dndz_per_deg2": dndz, "Ntot_deg2": ntot}, {"dndz_per_deg2": dndz, "dndz_per_deg2_normed": pn, "Ntot_deg2": ntot}) for f in (lambda **k: _RD(g, **k), lambda **k: _NO(g, oe, **k), lambda **k: _NB(g, **k), lambda **k: _RH(g, _ELG, **k))),
        (lambda: _RD(g, dndz_per_deg2_normed=pn), "requires 'Ntot_deg2'"), (lambda: _NO(g, oe, dndz_per_deg2_normed=pn), "requires 'Ntot_deg2'"), (lambda: _RD(g, Ntot_deg2=ntot), "without 'dndz_per_deg2_normed'"), (lambda: _NO(g, og, Ntot_deg2=ntot), "without 'dndz_per_deg2_normed'"),
        (lambda: _NO(g, oe), "Provide either 'dndz_per_deg2'"), (lambda: _NB(g), "Provide either 'dndz_per_deg2'"), (lambda: _RH(g, _ELG), "Provide either 'dndz_per_deg2'"),
    ])
    for ro in (oe, og):
        sb = _GS(g, st, ro)
        (nu, np_, ns), (oz, o0) = _nw(lambda r=ro: (_NO(g, r, dndz_per_deg2=dndz), _NO(g, r, dndz_per_deg2_normed=pn, Ntot_deg2=ntot), _NO(g, r, dndz_per_deg2=250.0))), _nw(lambda r=ro: (_NO(g, r, dndz_per_deg2=jnp.array([float(dndz[0]), float(dndz[1]), 0.0])), _NO(g, r, dndz_per_deg2=0.0)))
        assert nu.strict_conformity is ro.strict_conformity and nu.model_name == ro.model_name and _fin(oz.ncen) and _fin(oz.nsat) and float(_GD(g, oz)[2]) == 0.0
        _lc(nu, np_), _eq(nu.nsat_cond, ro.nsat_cond) if ro.strict_conformity else _eq(nu.nsat, nu.nsat_cond)
        sa = _GS(g, st, nu)
        _ac(sa.dndz_per_deg2, dndz, rtol=1e-13), _ac(sa.f_sat, sb.f_sat, rtol=1e-13), _ac(sa.b_eff, sb.b_eff, rtol=1e-13), _ac(sa.mean_Mh, sb.mean_Mh, rtol=1e-13), _ac(_GD(g, ns), np.full(nz, 250.0), rtol=1e-13), _eq(oz.ncen[:, 2], 0.0), _eq(oz.nsat[:, 2], 0.0), _ac(_GD(g, oz)[:2], dndz[:2], rtol=1e-13), _eq(o0.ncen, 0.0), _eq(o0.nsat, 0.0)
    _raises(ValueError, [
        *((lambda a=jnp.full(bsh, 100.0, _F64), f=f, m=m: f(a), m) for bsh in ((nz + 1,), (1, nz), (2, 2)) for f, m in ((lambda a: _RD(g, dndz_per_deg2=a), "dndz_per_deg2 must be scalar"), (lambda a: _NO(g, oe, dndz_per_deg2=a), "dndz_per_deg2 must be scalar"), (lambda a: _RD(g, dndz_per_deg2_normed=a, Ntot_deg2=100.0), "dndz_per_deg2_normed must be scalar"), (lambda a: _DN(g, a), "nbar must be scalar"))),
        *((lambda s=s: _NO(g, oe, dndz_per_deg2_normed=pn, Ntot_deg2=jnp.full(s, 100.0, _F64)), "Ntot_deg2 must be a scalar") for s in ((1,), (nz,), (1, 1))),
        (lambda: _NO(g, oe, dndz_per_deg2=jnp.array([100.0, -1.0, 50.0])), "non-negative"), (lambda: _NO(g, oe, dndz_per_deg2_normed=jnp.array([0.5, -0.1, 0.5]), Ntot_deg2=100.0), "non-negative"),
        *((lambda t=t: _NO(g, oe, dndz_per_deg2_normed=pn, Ntot_deg2=t), "Ntot_deg2 must be finite and strictly positive") for t in (0.0, -50.0, float("nan"), float("inf"))),
        *((lambda x=nf: _NO(g, oe, dndz_per_deg2=jnp.array([100.0, x, 50.0])), "dndz_per_deg2 must be finite") for nf in (float("nan"), float("inf"), float("-inf"))),
        *((lambda x=nf: _NO(g, oe, dndz_per_deg2_normed=jnp.array([0.5, x, 0.5]), Ntot_deg2=100.0), "dndz_per_deg2_normed must be finite") for nf in (float("nan"), float("inf"), float("-inf"))),
        (lambda: _NO(g, _EH("DESI-ELG", g, {**_SE.defaults(), "Ac": 0.0}), dndz_per_deg2=dndz), "must be finite and >= 0"), (lambda: _NO(g, _EH("GHOD", g, {**_SG.defaults(), "Ac": 0.0, "As": 0.0}), dndz_per_deg2=dndz), "must be finite and >= 0"),
    ])
    _wrn(r"integrates to.*> 1\.0", lambda: _NO(g, oe, dndz_per_deg2_normed=jnp.full((nz,), 5.0, _F64), Ntot_deg2=100.0))
    assert all(float(jnp.max(_wrn(r"max\(<N_cen>\).*>\s*1\.0", lambda r=ro: _NO(g, r, dndz_per_deg2=_DN(g, 0.5))).ncen)) > 1.0 for ro in (oe, og))
    tc_u, tc_p, ntb = [0], [0], jnp.linspace(0.6 * nv, 1.2 * nv, 4, dtype=_F64)
    ju = jax.jit(lambda o, d: (tc_u.__setitem__(0, tc_u[0] + 1), _NO(g, o, dndz_per_deg2=d))[1])
    jp = jax.jit(lambda o, p, n: (tc_p.__setitem__(0, tc_p[0] + 1), _NO(g, o, dndz_per_deg2_normed=p, Ntot_deg2=n))[1])
    o1, o2, op1, op2, vn = ju(oe, dndz), ju(oe, 1.2 * dndz), jp(oe, pn, nv), jp(oe, pn, 1.2 * nv), _VM_NO(g, oe, pn, ntb)
    assert tc_u[0] == 1 and tc_p[0] == 1
    _f64(vn.ncen, (4, g.NMh, nz)), _lc(o2, _NO(g, oe, dndz_per_deg2=1.2 * dndz)), _lc(op1, o1), _lc(op2, o2)
    for i in range(4):
        ref = _NO(g, oe, dndz_per_deg2_normed=pn, Ntot_deg2=ntb[i])
        _ac(vn.ncen[i], ref.ncen, rtol=1e-14), _ac(vn.nsat[i], ref.nsat, rtol=1e-14)
    on_ = ju(oe, jnp.array([-10.0, -5.0, -1.0], _F64))
    assert _nan(on_.ncen) and _nan(on_.nsat) and _nan(jp(oe, pn, _J(0.0, _F64)).ncen) and _nan(jp(oe, jnp.array([-0.1, -0.2, -0.3], _F64), nv).ncen) and _nan(ju(_OCC(jnp.zeros_like(oe.ncen), jnp.zeros_like(oe.nsat), oe.nsat_cond, True, "DESI-ELG"), dndz).ncen)

# 14. rescale_hod_to_dndz conformity modes, errors, zero target, jit, vmap, grad & traced NaN
def test_rescale_hod_contracts_errors_jit_vmap_and_grad(env: tuple) -> None:
    g, st, _, _, dndz = env
    nz, ntot = g.Nz, float(jnp.sum(dndz * g.w_z))
    pn = dndz / ntot
    for hod, ovr in ((_ELG, None), (_ELG, False), (_GHD, None), (_GHD, True)):
        uc, d = (hod.strict_conformity if ovr is None else ovr), hod.spec.defaults()
        fp, snap = {k: d[k] for k in hod.spec.free_params}, {k: d[k] for k in hod.spec.free_params}
        (rp, fac), (rn, fn_), (rp_, fp_), sb = _iw(lambda h=hod, o=ovr, f=fp: (_RH(g, h, f, dndz_per_deg2=dndz, z_index=1, strict_conformity=o), _RH(g, h, None, dndz_per_deg2=dndz, z_index=1, strict_conformity=o), _RH(g, h, None, dndz_per_deg2_normed=pn, Ntot_deg2=ntot, z_index=1, strict_conformity=o), _GS(g, st, h.evaluate(g, f, strict_conformity=o))))
        sa = _iw(lambda h=hod, o=ovr, r=rp: _GS(g, st, h.evaluate(g, r, strict_conformity=o)))
        assert fp == snap and "log10M1" not in fp and "log10M1" in rp and "Ac" in rp and fac.shape == () and fac.dtype == _F64 and float(fac) > 0.0
        _ac(float(rp["Ac"]), d["Ac"] * float(fac), rtol=1e-14), _ac(float(rp["As"]), d["As"] * (1.0 if uc else float(fac)), rtol=1e-14), _ac(float(sa.dndz_per_deg2[1]), float(dndz[1]), rtol=1e-13), _ac(sa.f_sat, sb.f_sat, rtol=1e-13), _ac(sa.b_eff, sb.b_eff, rtol=1e-13), _ac(sa.mean_Mh, sb.mean_Mh, rtol=1e-13), _ac(fn_, fac, rtol=1e-14), _ac(fp_, fac, rtol=1e-14), _ac(rn["Ac"], rp["Ac"], rtol=1e-14), _ac(rp_["As"], rp["As"], rtol=1e-14)
    _raises(IndexError, [(lambda bi=bi: _RH(g, _ELG, None, dndz_per_deg2=dndz, z_index=bi), "z_index") for bi in (nz, nz + 5, -nz - 1)])
    (rn_, fn_), (rz0, fz0) = _RH(g, _ELG, None, dndz_per_deg2=dndz, z_index=-1), _RH(g, _ELG, None, dndz_per_deg2=jnp.array([float(dndz[0]), 0.0, float(dndz[2])]), z_index=1)
    assert fn_.dtype == _F64 and float(fz0) == 0.0 and float(rz0["Ac"]) == 0.0
    _ac(float(_GD(g, _ELG.evaluate(g, rn_))[-1]), float(dndz[-1]), rtol=1e-13)
    _raises(ValueError, [(lambda t=t: _RH(g, _ELG, None, dndz_per_deg2=t), "dndz_per_deg2") for t in (-10.0, float("nan"), float("inf"))] + [(lambda: _RH(g, _ELG, {**_SE.defaults(), "Ac": 0.0, "As": 0.0}, dndz_per_deg2=dndz), "must be finite and >= 0")])
    _raises(KeyError, [(lambda: _RH(g, _Z05, None, dndz_per_deg2=dndz), "'Ac'")])
    ac_h = HODObject("ac_only", lambda gr, p: p["Ac"] * jax.nn.sigmoid(gr.log10Mh - 12.0), lambda gr, p: 0.2 * jax.nn.sigmoid(gr.log10Mh - 12.5), ModelSpec("ac_only", (ParamSpec("Ac", 0.5, (0.0, 2.0)),), "Ac only"), strict_conformity=True)
    rac, fac = _RH(g, ac_h, None, dndz_per_deg2=dndz, strict_conformity=True)
    assert fac.dtype == _F64 and float(rac["Ac"]) > 0.0
    with pytest.warns(UserWarning, match="Overriding strict_conformity"), pytest.raises(KeyError, match="'As'"):
        _RH(g, ac_h, None, dndz_per_deg2=dndz, strict_conformity=False)
    for hod in (_ELG, _GHD):
        p = {k: _J(v, _F64) for k, v in hod.spec.defaults().items()}
        (ep, ef), (jp, jf) = _RH(g, hod, p, dndz_per_deg2=dndz, z_index=0), _JIT_RH(g, hod, p, dndz_per_deg2=dndz, z_index=0)
        _, fb = _VM_RH(g, hod, p, jnp.stack([0.5 * dndz, dndz, 2.0 * dndz]))
        gd, gp = jax.jit(jax.grad(lambda d, h=hod, pp=p: _RH(g, h, pp, dndz_per_deg2=d, z_index=0)[1]))(dndz), jax.jit(jax.grad(lambda pp, h=hod: _RH(g, h, pp, dndz_per_deg2=dndz, z_index=0)[0]["Ac"]))(p)
        assert jf.dtype == _F64 and all(gv.dtype == _F64 and _fin(gv) for gv in gp.values()) and np.isnan(float(_JIT_RH(g, hod, p, dndz_per_deg2=-dndz, z_index=0)[1])) and np.isnan(float(_JIT_RH(g, hod, {**p, "Ac": _J(0.0, _F64), "As": _J(0.0, _F64)}, dndz_per_deg2=dndz, z_index=0)[1]))
        _f64(fb, (3,)), _f64(gd, (nz,)), _ac(jf, ef, rtol=1e-14), _lc(jp, ep), _ac(fb, jnp.array([0.5, 1.0, 2.0]) * ef, rtol=1e-14), _ac(float(gd[0]), float(ef / dndz[0]), rtol=1e-13), _ac(gd[1:], 0.0, atol=1e-14)
