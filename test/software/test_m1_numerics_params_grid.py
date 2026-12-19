"""Software unit tests for Milestone 1: ``numerics``, ``params``, and ``CosmologyGrid``."""

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB.cosmology import Cosmology, CosmologyGrid
from galCIB.numerics import (
    Interp1DWeights, apply_interp1d, enable_x64, interp1d, lambertw0,
    precompute_interp1d, sici, simpson_integrate, simpson_weights,
)
from galCIB.params import ModelRegistry, ModelSpec, ParamSpec, load_config, save_config

_F64, _ac, _eq = jnp.float64, np.testing.assert_allclose, np.testing.assert_array_equal


def _sum_sici(v): return sum(sici(v))
def _interp_zero(xd, xs, ys): return interp1d(xd, xs, ys, left=0.0, right=0.0)
def _contract_pk(grid, scale): return scale * simpson_integrate(grid.pk_grid, grid.w_z, axis=-1) * (grid.h if grid.use_little_h else 1.0)


# Module-level JIT / vmap callables (avoid redundant XLA compilations).
_JIT_SW, _JIT_SW_G = jax.jit(simpson_weights), jax.jit(jax.grad(lambda g: jnp.sum(simpson_weights(g))))
_JIT_SI, _VMAP_SI = jax.jit(lambda y, wt: simpson_integrate(y, wt, axis=-1)), jax.vmap(simpson_integrate, in_axes=(0, None))
_JIT_VMAP_SI, _JIT_LW, _VMAP_LW = jax.jit(_VMAP_SI), jax.jit(lambertw0), jax.vmap(lambertw0)
_JIT_VMAP_LW, _JIT_VMAP_LW_G, _JIT_LW_D2 = jax.jit(_VMAP_LW), jax.jit(jax.vmap(jax.grad(lambertw0))), jax.jit(jax.grad(jax.grad(lambertw0)))
_JIT_SICI, _VMAP_SICI = jax.jit(sici), jax.vmap(sici)
_JIT_VMAP_SICI, _JIT_VMAP_SICI_G = jax.jit(_VMAP_SICI), jax.jit(jax.vmap(jax.grad(_sum_sici)))
_JIT_SI_D2, _JIT_CI_D2 = jax.jit(jax.grad(jax.grad(lambda v: sici(v)[0]))), jax.jit(jax.grad(jax.grad(lambda v: sici(v)[1])))
_JIT_PRECOMP, _JIT_VMAP_APPLY_WT = jax.jit(precompute_interp1d), jax.jit(jax.vmap(apply_interp1d, in_axes=(None, 0)))
_JIT_APPLY = jax.jit(lambda y, wt, fz: apply_interp1d(y, wt, axis=-1, fill_zero=fz), static_argnames=("fz",))
_VMAP_APPLY = jax.vmap(lambda y, wt, fz: apply_interp1d(y, wt, axis=-1, fill_zero=fz), in_axes=(0, None, None))
_JIT_VMAP_APPLY_C = jax.jit(jax.vmap(lambda y, wt: apply_interp1d(y, wt, axis=-1, fill_zero=False), in_axes=(0, None)))
_JIT_VMAP_APPLY_Z = jax.jit(jax.vmap(lambda y, wt: apply_interp1d(y, wt, axis=-1, fill_zero=True), in_axes=(0, None)))
_JIT_INTERP, _VMAP_INTERP = jax.jit(_interp_zero), jax.vmap(_interp_zero, in_axes=(0, None, None))
_JIT_VMAP_INTERP, _JIT_CONTRACT = jax.jit(_VMAP_INTERP), jax.jit(_contract_pk)
_JIT_VMAP_CONTRACT_S, _JIT_VMAP_CONTRACT_G = jax.jit(jax.vmap(_contract_pk, in_axes=(None, 0))), jax.jit(jax.vmap(_contract_pk, in_axes=(0, None)))


@pytest.fixture(scope="module")
def sample_model_spec() -> ModelSpec:
    return ModelSpec(name="toy_model", description="Synthetic model for software contract tests.", params=(
        ParamSpec("alpha", 1.5, (0.0, 5.0), "", "Slope parameter"),
        ParamSpec("Mpeak", 12.5, (10.0, 15.0), "dex(Msun)", "Peak halo mass"),
        ParamSpec("z_piv", 1.0, (0.0, 10.0), "", "Fixed pivot redshift", fixed=True),
        ParamSpec("offset", -0.25, None, "Jy/sr", "Unbounded nuisance offset"),
    ))


def _grid_kwargs(nz: int = 3, nk: int = 5, nm: int = 4, *, use_little_h: bool = False) -> dict:
    z = np.linspace(0.2, 1.2, nz, dtype=np.float64)
    return dict(
        z=z, k=np.geomspace(1e-2, 1.0, nk), Mh=np.geomspace(1e11, 1e14, nm), chi=1000.0 + 1500.0 * z,
        Hz=70.0 * np.sqrt(0.3 * (1.0 + z) ** 3 + 0.7), H0=67.66, Om0=0.30966, Ode0=0.69034, Ob_z=np.full(nz, 0.049),
        Om_z=np.linspace(0.4, 0.8, nz), rho_crit=np.linspace(1.5e11, 4.0e11, nz), mean_density0=3.9e10,
        pk_grid=np.ones((nk, nz)) * 1e3, dlnpk_dlnk=np.linspace(0.9, -2.1, nk), hmf_grid=np.ones((nm, nz)) * 1e-4, use_little_h=use_little_h,
    )


def _raises(exc_type, cases) -> None:
    for fn, pattern in cases:
        with pytest.raises(exc_type, match=pattern):
            fn()


# --- 1. Public Exports & Precision Config ---
def test_public_exports_and_enable_x64() -> None:
    for sym in ("CosmologyGrid", "enable_x64", "ParamSpec", "ModelSpec", "ModelRegistry", "save_config", "load_config"):
        assert sym in galCIB.__all__ and hasattr(galCIB, sym), f"Missing export: {sym}"
    enable_x64()
    assert jax.config.jax_enable_x64 is True and jnp.asarray([1.0, 2.0]).dtype == _F64


# --- 2. Numerics: Simpson Quadrature ---
def test_simpson_quadrature_contracts_and_errors() -> None:
    for n in (2, 3, 4, 5, 6, 7):
        w_u, w_g = simpson_weights(jnp.linspace(0.0, 3.0, n)), simpson_weights(jnp.geomspace(1.0, 10.0, n))
        assert w_u.shape == w_g.shape == (n,) and w_u.dtype == w_g.dtype == _F64
        _ac(float(jnp.sum(w_u)), 3.0, rtol=1e-14), _ac(float(jnp.sum(w_g)), 9.0, rtol=1e-14)
    _raises(ValueError, [(lambda: simpson_weights(jnp.ones((2, 3))), "1D"), (lambda: simpson_weights(jnp.asarray(1.0)), "1D"), (lambda: simpson_weights(jnp.array([1.0])), "at least 2 points"), (lambda: simpson_weights(jnp.array([])), "at least 2 points"), (lambda: simpson_weights(jnp.array([0.0, 1.0, 1.0, 2.0])), "strictly monotonic"), (lambda: simpson_weights(jnp.array([0.0, 1.0, 2.0, 1.0])), "strictly monotonic")])
    r_int = simpson_integrate(jnp.array([0, 1, 2, 3, 4], dtype=jnp.int64), simpson_weights(jnp.linspace(0.0, 4.0, 5)))
    assert r_int.dtype == _F64 and np.isclose(float(r_int), 8.0, rtol=1e-14)
    w2 = simpson_weights(jnp.linspace(0.0, 2.0, 5))
    for sh, ax, exp in (((5,), -1, ()), ((5,), 0, ()), ((3, 5), -1, (3,)), ((5, 3), 0, (3,)), ((2, 5, 4), 1, (2, 4)), ((2, 5, 4), -2, (2, 4))):
        res = simpson_integrate(jnp.full(sh, 3.0, dtype=_F64), w2, axis=ax)
        assert res.shape == exp and res.dtype == _F64
        _ac(res, np.full(exp, 6.0), rtol=1e-14)
    w1 = simpson_weights(jnp.linspace(0.0, 1.0, 5))
    _raises(ValueError, [(lambda: simpson_integrate(jnp.ones((3, 5)), jnp.ones((2, 5))), "1D"), (lambda: simpson_integrate(jnp.ones((3, 4)), w1, axis=-1), "does not match"), (lambda: simpson_integrate(jnp.ones((4, 5)), w1, axis=0), "does not match")])


def test_simpson_quadrature_jit_vmap_and_grad() -> None:
    for n in (2, 4, 5):
        x = jnp.geomspace(1.0, 5.0, n)
        jitted, g = _JIT_SW(x), _JIT_SW_G(x)
        exp_g = np.r_[-1.0, np.zeros(n - 2), 1.0]
        assert jitted.dtype == g.dtype == _F64 and np.all(np.isfinite(g))
        _ac(jitted, simpson_weights(x), rtol=1e-14, atol=1e-14), _ac(g, exp_g, rtol=1e-13, atol=1e-13)
    w, yb = simpson_weights(jnp.linspace(0.0, 2.0, 7)), jnp.arange(84, dtype=_F64).reshape(4, 3, 7)
    eager = jnp.stack([simpson_integrate(yb[i], w, axis=-1) for i in range(4)])
    for out in (_JIT_SI(yb, w), _VMAP_SI(yb, w), _JIT_VMAP_SI(yb, w)):
        assert out.shape == (4, 3) and out.dtype == _F64
        _ac(out, eager, rtol=1e-14, atol=1e-14)


# --- 3. Numerics: Special Functions (lambertw0, sici) ---
def test_lambertw0_contracts_jit_vmap_and_autodiff() -> None:
    for sh in ((), (4,), (2, 3)):
        w = lambertw0(jnp.full(sh, math.e, dtype=_F64))
        assert w.shape == sh and w.dtype == _F64
        _ac(w, np.ones(sh), rtol=1e-14, atol=1e-14)
    vals = lambertw0(jnp.array([-1.0, -math.exp(-1.0), 0.0, math.e], dtype=_F64))
    assert vals.dtype == _F64 and np.isnan(float(vals[0]))
    _ac(vals[1:], [-1.0, 0.0, 1.0], atol=1e-14)
    x = jnp.array([[-0.3, 0.0, 0.5], [1.0, 5.0, 50.0]], dtype=_F64)
    eager = lambertw0(x)
    for out in (_JIT_LW(x), _VMAP_LW(x), _JIT_VMAP_LW(x)):
        assert out.dtype == _F64
        _ac(out, eager, rtol=1e-14, atol=1e-14)
    g_jv = _JIT_VMAP_LW_G(x.ravel())
    assert g_jv.dtype == _F64 and np.all(np.isfinite(g_jv))
    _ac(g_jv, jnp.array([jax.grad(lambertw0)(xi) for xi in x.ravel()]), rtol=1e-14, atol=1e-14)
    x32 = jnp.asarray([0.5, 2.0], dtype=jnp.float32)
    p, t = jax.jvp(lambertw0, (x32,), (jnp.ones_like(x32),))
    assert p.dtype == t.dtype == _F64 and np.all(np.isfinite(p)) and np.all(np.isfinite(t))
    assert np.isfinite(float(jax.grad(lambertw0)(jnp.asarray(1.5, dtype=jnp.float32))))
    for pt in (0.0, 0.5, 2.0, 10.0):
        d2 = _JIT_LW_D2(jnp.asarray(pt, dtype=_F64))
        assert d2.dtype == _F64 and np.isfinite(float(d2))


def test_sici_contracts_jit_vmap_and_autodiff() -> None:
    for sh in ((), (5,), (2, 3)):  # Taylor (<=4), mid Cheb (4..16), far Cheb (>16)
        si, ci = sici(jnp.asarray(np.linspace(0.5, 25.0, int(np.prod(sh)) or 1).reshape(sh), dtype=_F64))
        assert si.shape == ci.shape == sh and si.dtype == ci.dtype == _F64 and np.all(np.isfinite(si)) and np.all(np.isfinite(ci))
    si0, ci0 = sici(jnp.asarray(0.0, dtype=_F64))
    assert si0.dtype == ci0.dtype == _F64 and np.isneginf(float(ci0)) and np.isclose(float(si0), 0.0, atol=1e-15)
    assert all(np.isnan(float(v)) for v in sici(jnp.asarray(-1.0, dtype=_F64)))
    x = jnp.array([[0.1, 2.0, 4.0], [8.5, 16.0, 100.0]], dtype=_F64)
    si_e, ci_e = sici(x)
    for si_o, ci_o in (_JIT_SICI(x), _VMAP_SICI(x), _JIT_VMAP_SICI(x)):
        assert si_o.shape == ci_o.shape == x.shape and si_o.dtype == ci_o.dtype == _F64
        _ac(si_o, si_e, rtol=1e-14, atol=1e-14), _ac(ci_o, ci_e, rtol=1e-14, atol=1e-14)
    g_jv = _JIT_VMAP_SICI_G(x.ravel())
    assert np.all(np.isfinite(g_jv))
    _ac(g_jv, jnp.array([jax.grad(_sum_sici)(xi) for xi in x.ravel()]), rtol=1e-14, atol=1e-14)
    x32 = jnp.asarray([0.5, 8.0, 25.0], dtype=jnp.float32)
    (sp, cp), (st, ct) = jax.jvp(sici, (x32,), (jnp.ones_like(x32),))
    assert all(a.dtype == _F64 and np.all(np.isfinite(a)) for a in (sp, cp, st, ct))
    assert np.isfinite(float(jax.grad(_sum_sici)(jnp.asarray(2.5, dtype=jnp.float32))))
    for pt in (1.5, 8.5, 25.0):
        s2, c2 = _JIT_SI_D2(jnp.asarray(pt, dtype=_F64)), _JIT_CI_D2(jnp.asarray(pt, dtype=_F64))
        assert s2.dtype == c2.dtype == _F64 and np.isfinite(float(s2)) and np.isfinite(float(c2))


# --- 4. Numerics: 1D Interpolation ---
def test_interp1d_contracts_pytree_and_errors() -> None:
    xs, xd_e = jnp.linspace(0.0, 10.0, 6), jnp.array([0.5, 1.5])
    for dsh in ((), (4,), (2, 3), (2, 2, 3)):
        w = precompute_interp1d(xs, jnp.linspace(-1.0, 11.0, int(np.prod(dsh)) or 1).reshape(dsh))
        assert isinstance(w, Interp1DWeights) and w.idx_lo.shape == w.idx_hi.shape == w.weight.shape == w.in_bounds.shape == dsh
        assert w.weight.dtype == _F64 and w.in_bounds.dtype == jnp.bool_ and bool(jnp.all((w.weight >= 0.0) & (w.weight <= 1.0)))
        assert jnp.issubdtype(w.idx_lo.dtype, jnp.integer) and jnp.issubdtype(w.idx_hi.dtype, jnp.integer)
    _raises(ValueError, [(lambda: precompute_interp1d(jnp.ones((2, 3)), xd_e), "1D"), (lambda: precompute_interp1d(jnp.asarray(1.0), xd_e), "1D"), (lambda: precompute_interp1d(jnp.array([0.0]), xd_e), "at least 2 points"), *[(lambda a=a: precompute_interp1d(jnp.array(a), xd_e), "strictly increasing") for a in ([0.0, 1.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, 2.0, 1.0, 3.0])]])
    w_pt = precompute_interp1d(jnp.linspace(0.0, 1.0, 5), jnp.array([0.2, 0.8]))
    with pytest.raises(FrozenInstanceError):
        w_pt.weight = jnp.zeros(2)  # type: ignore[misc]
    leaves, td = jax.tree_util.tree_flatten(w_pt)
    rest = jax.tree_util.tree_unflatten(td, leaves)
    assert len(leaves) == 4 and isinstance(rest, Interp1DWeights) and rest.n_src == 5
    for a, b in zip(leaves, jax.tree_util.tree_leaves(rest)):
        _eq(a, b)
    xs5 = jnp.linspace(0.0, 5.0, 6)
    we = precompute_interp1d(xs5, jnp.array([1.0, 2.5]))
    _raises(ValueError, [(lambda: apply_interp1d(jnp.asarray(1.0), we), "at least 1D"), (lambda: apply_interp1d(jnp.ones((2, 6)), we, axis=2), "out of bounds"), (lambda: apply_interp1d(jnp.ones((2, 6)), we, axis=-3), "out of bounds"), (lambda: apply_interp1d(jnp.ones((2, 5)), we, axis=-1), "weights.n_src"), (lambda: apply_interp1d(jnp.ones((5, 6)), we, axis=0), "weights.n_src")])
    for ysh, dsh, ax, esh in (((6,), (), 0, ()), ((6,), (4,), -1, (4,)), ((3, 6), (2, 4), -1, (3, 2, 4)), ((6, 3), (2, 4), 0, (2, 4, 3)), ((2, 6, 5), (4,), 1, (2, 4, 5)), ((2, 6, 5), (4,), -2, (2, 4, 5))):
        ws = precompute_interp1d(xs5, jnp.linspace(-1.0, 6.0, int(np.prod(dsh)) or 1).reshape(dsh))
        ys = jnp.full(ysh, 2.5, dtype=_F64)
        oc, oz = apply_interp1d(ys, ws, axis=ax, fill_zero=False), apply_interp1d(ys, ws, axis=ax, fill_zero=True)
        assert oc.shape == oz.shape == esh and oc.dtype == oz.dtype == _F64
        _ac(oc, np.full(esh, 2.5), rtol=1e-14)
        assert dsh == () or (float(jnp.min(oz)) == 0.0 and float(jnp.max(oz)) == 2.5)
    xs4 = jnp.linspace(0.0, 4.0, 5)
    out = interp1d(jnp.array([[-1.0, 0.5, 2.0], [3.5, 4.0, 5.0]]), xs4, 3.0 * xs4 + 1.0, left=-9.0, right=99.0)
    assert out.shape == (2, 3) and out.dtype == _F64
    _ac([float(out[0, 0]), float(out[0, 1]), float(out[1, 2])], [-9.0, 2.5, 99.0])


def test_interp1d_jit_vmap_and_grad() -> None:
    xs, xd = jnp.linspace(0.0, 5.0, 6), jnp.array([0.4, 2.3, 4.7], dtype=_F64)
    ys, we, wj = 2.0 * xs + 1.0, precompute_interp1d(xs, xd), _JIT_PRECOMP(xs, xd)
    assert wj.n_src == we.n_src == 6
    for a, b in zip(jax.tree_util.tree_leaves(we), jax.tree_util.tree_leaves(wj)):
        _eq(a, b)
    g_xd = jax.jit(jax.grad(lambda d: jnp.sum(apply_interp1d(ys, precompute_interp1d(xs, d)))))(xd)
    g_xs = jax.jit(jax.grad(lambda s: jnp.sum(precompute_interp1d(s, xd).weight)))(xs)
    assert g_xd.shape == xd.shape and g_xd.dtype == _F64 and g_xs.shape == xs.shape and g_xs.dtype == _F64 and np.all(np.isfinite(g_xs))
    _ac(g_xd, np.full_like(xd, 2.0), rtol=1e-13)
    xs4 = jnp.linspace(0.0, 4.0, 6)
    w, yb = precompute_interp1d(xs4, jnp.array([-0.5, 0.5, 2.25, 4.5])), jnp.arange(36, dtype=_F64).reshape(3, 2, 6)
    for fz, jv_fn in ((False, _JIT_VMAP_APPLY_C), (True, _JIT_VMAP_APPLY_Z)):
        eager = jnp.stack([apply_interp1d(yb[i], w, axis=-1, fill_zero=fz) for i in range(3)])
        for out in (_JIT_APPLY(yb, w, fz), _VMAP_APPLY(yb, w, fz), jv_fn(yb, w)):
            assert out.shape == (3, 2, 4) and out.dtype == _F64
            _ac(out, eager, rtol=1e-14, atol=1e-14)
    xdb, y1 = jnp.array([[0.2, 1.5, 3.0], [0.8, 2.1, 3.9]]), xs4 * 2.0 + 1.0
    wb = jax.tree_util.tree_map(lambda *a: jnp.stack(a), precompute_interp1d(xs4, xdb[0]), precompute_interp1d(xs4, xdb[1]))
    _ac(_JIT_VMAP_APPLY_WT(y1, wb), jnp.stack([apply_interp1d(y1, precompute_interp1d(xs4, xdb[i])) for i in range(2)]), rtol=1e-14, atol=1e-14)
    xd2 = jnp.array([[-1.0, 0.5, 2.0], [3.5, 4.0, 5.0]])
    ez = _interp_zero(xd2, xs4, y1)
    for out in (_JIT_INTERP(xd2, xs4, y1), _VMAP_INTERP(xd2, xs4, y1), _JIT_VMAP_INTERP(xd2, xs4, y1)):
        assert out.dtype == _F64
        _ac(out, ez, rtol=1e-14, atol=1e-14)


# --- 5. Params: ParamSpec, ModelSpec, ModelRegistry, Config I/O ---
def test_param_spec_and_model_spec_contracts(sample_model_spec: ModelSpec) -> None:
    p_lo, p_hi, p_none = ParamSpec("a", 0.0, (0.0, 1.0), "K"), ParamSpec("b", 1.0, (0.0, 1.0), fixed=True), ParamSpec("c", -5.0)
    assert p_lo.default == 0.0 and p_hi.fixed is True and p_none.bounds is None
    with pytest.raises(FrozenInstanceError):
        p_lo.default = 0.5  # type: ignore[misc]
    _raises(ValueError, [
        (lambda: ParamSpec("", 1.0), "non-empty string"), (lambda: ParamSpec(123, 1.0), "non-empty string"),  # type: ignore[arg-type]
        *[(lambda b=b: ParamSpec("x", b), "finite") for b in (float("nan"), float("inf"), float("-inf"))],
        (lambda: ParamSpec("x", 1.0, (0.0, 1.0, 2.0)), "2-tuple"),  # type: ignore[arg-type]
        *[(lambda b=b: ParamSpec("x", 1.0, b), "finite low < high") for b in ((1.0, 1.0), (2.0, 0.0), (-math.inf, 2.0))],
        *[(lambda d=d: ParamSpec("x", d, (0.0, 1.0)), "outside bounds") for d in (-0.1, 1.1)],
        (lambda: ParamSpec.from_dict({"name": "x", "default": 1.0, "bounds": [0.0, 1.0, 2.0]}), "2-tuple"),
        (lambda: ParamSpec.from_dict({"name": None, "default": 1.0}), "must be a string"),
    ])
    for p in (ParamSpec("a", 1.2, (0.0, 3.0), "Msun", "halo mass", False), ParamSpec("b", -2.0, None, "", "unbounded", True)):
        assert ParamSpec.from_dict(p.to_dict()) == p
    pl = ParamSpec("x", 0.5, [0.0, 1.0])  # type: ignore[arg-type]
    assert pl.bounds == (0.0, 1.0) and isinstance(hash(pl), int) and pl in {pl}

    spec = sample_model_spec
    assert (spec.required_params, spec.free_params, spec.fixed_params) == (("alpha", "Mpeak", "z_piv", "offset"), ("alpha", "Mpeak", "offset"), ("z_piv",))
    assert set(spec.param_map) == set(spec.required_params) and ModelSpec.from_dict(spec.to_dict()) == spec
    d1 = spec.defaults()
    d1["alpha"] = 999.0
    assert spec.defaults()["alpha"] == 1.5
    assert spec.bounds_dict(include_fixed=False) == {"alpha": (0.0, 5.0), "Mpeak": (10.0, 15.0)}
    assert spec.bounds_dict(include_fixed=True) == {"alpha": (0.0, 5.0), "Mpeak": (10.0, 15.0), "z_piv": (0.0, 10.0)}
    p1 = ParamSpec("a", 1.0)
    _raises(ValueError, [(lambda: ModelSpec("", params=(p1,)), "non-empty string"), (lambda: ModelSpec(None, params=(p1,)), "non-empty string"), (lambda: ModelSpec("m", params=(p1, ParamSpec("a", 2.0))), "Duplicate parameter")])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Expected ParamSpec"):
        ModelSpec("m", params=("not_a_param",))  # type: ignore[arg-type]
    ml = ModelSpec("m_list", params=[ParamSpec("a", 1.0, [0.0, 2.0]), ParamSpec("b", 2.0)])  # type: ignore[arg-type]
    assert isinstance(ml.params, tuple) and isinstance(hash(ml), int) and ml in {ml}


def test_model_spec_validate_vector_purity_jit_vmap(sample_model_spec: ModelSpec) -> None:
    spec, valid = sample_model_spec, sample_model_spec.defaults()
    out = spec.validate(valid)
    assert out == valid and out is not valid
    _raises(KeyError, [(lambda: spec.validate({"alpha": 2.0}), "Missing required"), (lambda: spec.validate({**valid, "bogus": 42.0}), "Unknown parameter")])
    assert spec.validate({"alpha": 2.0}, allow_missing=True) == {"alpha": 2.0, "Mpeak": 12.5, "z_piv": 1.0, "offset": -0.25}
    assert spec.validate({**valid, "bogus": 42.0}, allow_extra=True)["bogus"] == 42.0
    assert spec.validate({**valid, "alpha": -0.5}, check_bounds=False)["alpha"] == -0.5
    _raises(ValueError, [(lambda: spec.validate({**valid, "alpha": -0.5}, check_bounds=True), "outside bounds"), *[(lambda b=b: spec.validate({**valid, "offset": b}, check_bounds=False), "must be finite") for b in (float("nan"), float("inf"), float("-inf"))]])

    cp = {"alpha": 2.2}
    spec.validate(cp, allow_missing=True)["alpha"] = 4.9
    base = {"alpha": 1.0, "Mpeak": 11.0, "z_piv": 2.5, "offset": 0.0}
    unp = spec.from_vector(jnp.array([3.0, 13.0, 1.0]), base=base)
    unp["z_piv"] = 9.0
    pb = {"z_piv": 3.5}
    up = spec.from_vector(jnp.array([2.0]), names=("alpha",), base=pb)
    assert cp == {"alpha": 2.2} and base == {"alpha": 1.0, "Mpeak": 11.0, "z_piv": 2.5, "offset": 0.0} and pb == {"z_piv": 3.5}
    assert float(unp["alpha"]) == pytest.approx(3.0) and set(up) == set(spec.required_params) and float(up["alpha"]) == pytest.approx(2.0) and (up["Mpeak"], up["z_piv"], up["offset"]) == (12.5, 3.5, -0.25)

    vals = {"alpha": 2.0, "Mpeak": 13.0, "z_piv": 1.5, "offset": 0.75}
    vec = spec.to_vector(vals)
    assert vec.shape == (3,) and vec.dtype == _F64 and spec.to_vector(vals, names=()).shape == (0,) and spec.to_vector(vals, names=()).dtype == _F64
    _ac(vec, [2.0, 13.0, 0.75]), _ac(spec.to_vector(vals, names=("z_piv", "alpha")), [1.5, 2.0])
    af = ModelSpec("fixed_only", params=(ParamSpec("c", 1.0, fixed=True),))
    assert af.to_vector({"c": 1.0}).shape == (0,) and af.from_vector(jnp.empty((0,))) == {"c": 1.0}
    rest = spec.from_vector(vec)
    assert set(rest) == set(spec.required_params) and rest["z_piv"] == 1.0 and all(rest[k].dtype == _F64 and float(rest[k]) == pytest.approx(vals[k]) for k in spec.free_params)
    _ac(spec.to_vector(rest), vec)
    _raises(ValueError, [
        (lambda: spec.to_vector(vals, names=("alpha", "alpha")), "Duplicate parameter"),
        (lambda: spec.from_vector(jnp.array([1.0, 2.0]), names=("alpha", "alpha")), "Duplicate parameter"),
        (lambda: spec.to_vector({**vals, "alpha": jnp.array([1.0, 2.0])}), "must be scalar"),
        *[(lambda a=a: spec.from_vector(a), "Expected 1D vector") for a in (jnp.array([1.0, 2.0]), jnp.ones((1, 3)), jnp.asarray(1.0))],
    ])
    _raises(KeyError, [(lambda: spec.to_vector(vals, names=("nonexistent",)), "Unknown parameter"), (lambda: spec.to_vector({"alpha": 1.0}), "Missing parameter"), (lambda: spec.from_vector(jnp.array([1.0]), names=("nonexistent",)), "Unknown parameter")])

    v0 = jnp.array([2.5, 12.2, -0.4], dtype=_F64)
    de, dj = spec.from_vector(v0), jax.jit(spec.from_vector)(v0)
    for k in spec.required_params:
        _ac(dj[k], de[k], rtol=1e-14, atol=1e-14)
    _ac(jax.jit(spec.to_vector)(dj), v0, rtol=1e-14, atol=1e-14)
    vb = jnp.array([[1.0, 11.5, -0.5], [2.0, 12.5, 0.0], [3.5, 13.5, 0.5], [4.0, 14.0, 1.0]], dtype=_F64)
    db = jax.vmap(spec.from_vector)(vb)
    vrt = jax.jit(jax.vmap(spec.to_vector))(db)
    assert all(db[k].shape == (4,) for k in spec.free_params) and db["alpha"].dtype == _F64 and vrt.shape == (4, 3) and vrt.dtype == _F64
    _ac(db["z_piv"], np.full((4,), 1.0), rtol=1e-14), _ac(vrt, vb, rtol=1e-14, atol=1e-14)


def test_model_registry_and_config_io(tmp_path: Path, sample_model_spec: ModelSpec) -> None:
    reg = ModelRegistry("sfr")
    assert len(reg) == 0 and "M21" not in reg and reg.list_models() == []
    fn1, fn2, spec2 = (lambda p: p["alpha"]), (lambda p: 2.0 * p["alpha"]), ModelSpec("alt", params=(ParamSpec("beta", 0.5),))
    assert reg.register("M21", fn1, sample_model_spec) is fn1
    reg.register("A01", fn2, spec2)
    assert len(reg) == 2 and "M21" in reg and reg.list_models() == ["A01", "M21"]
    assert reg.get("M21") is fn1 and reg.get_spec("M21") == sample_model_spec and reg.required_params("M21") == sample_model_spec.required_params
    with pytest.raises(ValueError, match="already registered"):
        reg.register("M21", fn2, spec2)
    reg.register("M21", fn2, spec2, overwrite=True)
    assert reg.get("M21") is fn2 and reg.get_spec("M21") == spec2 and reg.required_params("M21") == ("beta",)
    _raises(ValueError, [(lambda: reg.register("", fn1, sample_model_spec), "non-empty string"), (lambda: reg.register(42, fn1, sample_model_spec), "non-empty string")])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Expected ModelSpec"):
        reg.register("m", fn1, {"not": "a_spec"})  # type: ignore[arg-type]
    _raises(KeyError, [(lambda: reg.get("missing"), "Unknown sfr model"), (lambda: reg.get_spec("missing"), "Unknown sfr model"), (lambda: reg.required_params("missing"), "Unknown sfr model")])

    payload = {
        "model_spec": sample_model_spec.to_dict(), "single_param": sample_model_spec.params[0].to_dict(),
        "jax_scalar": jnp.float64(3.25), "jax_array": jnp.array([1.0, 2.5, -4.0], dtype=_F64),
        "np_float": np.float64(7.5), "np_int": np.int64(12), "np_bool": np.bool_(True),
        "np_array": np.array([[1.0, 2.0], [3.0, 4.0]]), "tuple_vals": (1, 2, 3), "nested": {"rel_path": Path("configs/sub.yaml")},
    }
    for ext in (".yaml", ".yml", ".json", ".YAML", ".JSON"):
        dest = tmp_path / "nested_dir" / f"config{ext}"
        assert save_config(payload, dest) == dest and dest.exists()
        ld = load_config(dest)
        assert ModelSpec.from_dict(ld["model_spec"]) == sample_model_spec and ParamSpec.from_dict(ld["single_param"]) == sample_model_spec.params[0]
        assert ld["jax_scalar"] == pytest.approx(3.25) and ld["jax_array"] == [1.0, 2.5, -4.0] and ld["np_float"] == pytest.approx(7.5)
        assert ld["np_int"] == 12 and ld["np_bool"] is True and ld["np_array"] == [[1.0, 2.0], [3.0, 4.0]] and ld["tuple_vals"] == [1, 2, 3] and ld["nested"]["rel_path"] == "configs/sub.yaml"
    for name, body in (("data.txt", "a: 1\n"), ("list.json", "[1, 2, 3]\n"), ("list.yaml", "- a\n- b\n"), ("empty.yml", "")):
        (tmp_path / name).write_text(body, encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(tmp_path / "does_not_exist.yaml")
    _raises(ValueError, [
        *[(lambda n=n: save_config({"a": 1}, tmp_path / n), "Unsupported config format") for n in ("cfg.toml", "cfg.txt", "cfg_no_ext")],
        (lambda: load_config(tmp_path / "data.txt"), "Unsupported config format"),
        *[(lambda n=n: load_config(tmp_path / n), "top-level mapping") for n in ("list.json", "list.yaml", "empty.yml")],
    ])


# --- 6. CosmologyGrid & Cosmology.to_jax_grid() ---
def test_cosmology_grid_contracts_validation_jit_vmap(synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid) -> None:
    kw, kw_h = _grid_kwargs(), _grid_kwargs(use_little_h=True)
    g = CosmologyGrid.from_arrays(**kw)
    assert (g.Nz, g.Nk, g.NMh) == (3, 5, 4) and g.use_little_h is False and g.c_km_s == pytest.approx(299792.458)
    with pytest.raises(FrozenInstanceError):
        g.use_little_h = True  # type: ignore[misc]
    exp_sh = {
        "z": (3,), "k": (5,), "Mh": (4,), "log10Mh": (4,), "chi": (3,), "dchi_dz": (3,), "Hz": (3,), "geom_factor": (3,),
        "H0": (), "h": (), "Om0": (), "Ode0": (), "Ob_z": (3,), "Om_z": (3,), "rho_crit": (3,), "mean_density0": (),
        "pk_grid": (5, 3), "pk_cb_grid": (5, 3), "dlnpk_dlnk": (5, 3), "hmf_grid": (4, 3), "Ocb0": (), "Onu0": (),
        "Ocb_z": (3,), "Onu_z": (3,), "mean_cb_density0": (), "mnu": (), "w_log10Mh": (4,), "w_z": (3,), "w_lnk": (5,),
    }
    assert all(getattr(g, k).shape == s and getattr(g, k).dtype == _F64 for k, s in exp_sh.items())
    _ac(g.h, g.H0 / 100.0, rtol=1e-14), _ac(g.log10Mh, jnp.log10(g.Mh), rtol=1e-14), _ac(g.dchi_dz, g.c_km_s / g.Hz, rtol=1e-14), _ac(g.geom_factor, g.dchi_dz / (g.chi**2), rtol=1e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_h = CosmologyGrid.from_arrays(**kw_h)
    assert g_h.use_little_h is True
    _ac(g_h.dchi_dz, (g_h.c_km_s / g_h.Hz) * g_h.h, rtol=1e-14)
    kw32 = {**kw, "z": kw["z"].astype(np.float32), "pk_grid": kw["pk_grid"].astype(np.float32), "H0": np.float32(67.66)}
    assert all(leaf.dtype == _F64 for leaf in jax.tree_util.tree_leaves(CosmologyGrid.from_arrays(**kw32)))

    bad_sh = {"log10Mh": (2,), "geom_factor": (2,), "Ob_z": (2,), "Om_z": (2,), "rho_crit": (2,), "dlnpk_dlnk": (2,), "pk_grid": (3, 5), "hmf_grid": (3, 4), "chi": (2,), "Hz": (2,), "dchi_dz": (2,)}
    _raises(ValueError, [
        *[(lambda k=k: CosmologyGrid.from_arrays(**{**kw, k: np.ones((2, 2))}), "must be 1D") for k in ("z", "k", "Mh")],
        *[(lambda k=k: CosmologyGrid.from_arrays(**{**kw, k: np.array([1.0])}), "length >= 2") for k in ("z", "k", "Mh")],
        *[(lambda k=k, s=s: CosmologyGrid.from_arrays(**{**kw, k: np.ones(s)}), f"CosmologyGrid.{k}") for k, s in bad_sh.items()],
        *[(lambda k=k: CosmologyGrid.from_arrays(**{**kw, k: np.array([1.0])}), "must be scalar") for k in ("H0", "Om0", "Ode0", "mean_density0")],
        *[(lambda k=k: CosmologyGrid.from_arrays(**{**kw, k: np.ones((99,))}), "Quadrature weight shapes mismatch") for k in ("w_log10Mh", "w_z", "w_lnk")],
        (lambda: CosmologyGrid.from_arrays(**{**kw_h, "H0": np.array([67.66, 70.0])}), "CosmologyGrid.H0"),
        *[(lambda k=k, b=b: CosmologyGrid.from_arrays(**{**kw, k: np.r_[b, kw[k][1:]]}), f"CosmologyGrid.{k}") for k in ("k", "Mh", "chi", "Hz") for b in (0.0, -1.0)],
    ])
    chi0, hz0, h0_v = jnp.asarray(kw_h["chi"], dtype=_F64), jnp.asarray(kw_h["Hz"], dtype=_F64), jnp.asarray(kw_h["H0"], dtype=_F64)
    def build_grid(chi, hz, h0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return CosmologyGrid.from_arrays(**{**kw_h, "chi": chi, "Hz": hz, "H0": h0})
    eb, jb = build_grid(chi0, hz0, h0_v), jax.jit(build_grid)(chi0, hz0, h0_v)
    assert jb.use_little_h is True
    for a, b in zip(jax.tree_util.tree_leaves(eb), jax.tree_util.tree_leaves(jb)):
        _ac(b, a, rtol=1e-14, atol=1e-14)
    gc, gh, gh0 = jax.jit(jax.grad(lambda c, h, h0: jnp.sum(build_grid(c, h, h0).geom_factor), argnums=(0, 1, 2)))(chi0, hz0, h0_v)
    assert gc.shape == chi0.shape and gh.shape == hz0.shape and gh0.shape == () and gc.dtype == gh.dtype == gh0.dtype == _F64
    assert np.all(np.isfinite(gc)) and np.all(np.isfinite(gh)) and np.isfinite(float(gh0))
    _ac(gh0, jnp.sum(eb.geom_factor) / h0_v, rtol=1e-13)

    leaves, td = jax.tree_util.tree_flatten(synthetic_grid)
    rest = jax.tree_util.tree_unflatten(td, leaves)
    assert len(leaves) == 29 and isinstance(rest, CosmologyGrid) and rest.use_little_h == synthetic_grid.use_little_h and rest.c_km_s == synthetic_grid.c_km_s
    for a, b in zip(leaves, jax.tree_util.tree_leaves(rest)):
        _eq(a, b)
    scaled = jax.tree_util.tree_map(lambda x: 2.0 * x, synthetic_grid)
    assert isinstance(scaled, CosmologyGrid) and scaled.use_little_h == synthetic_grid.use_little_h and scaled.c_km_s == synthetic_grid.c_km_s
    _ac(scaled.pk_grid, 2.0 * synthetic_grid.pk_grid)
    sv = jnp.float64(1.75)
    jo, jho = _JIT_CONTRACT(synthetic_grid, sv), _JIT_CONTRACT(synthetic_grid_h, sv)
    assert jo.shape == (synthetic_grid.Nk,) and jo.dtype == _F64
    _ac(jo, _contract_pk(synthetic_grid, sv), rtol=1e-14, atol=1e-14), _ac(jho, _contract_pk(synthetic_grid_h, sv), rtol=1e-14), _ac(jho, jo * (synthetic_grid_h.h**4), rtol=1e-13)
    vms = _JIT_VMAP_CONTRACT_S(synthetic_grid, jnp.array([0.5, 1.0, 2.0], dtype=_F64))
    gb = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), synthetic_grid, scaled)
    vmg = _JIT_VMAP_CONTRACT_G(gb, jnp.float64(1.0))
    assert vms.shape == (3, synthetic_grid.Nk) and vmg.shape == (2, synthetic_grid.Nk)
    _ac(vms[1], _contract_pk(synthetic_grid, jnp.float64(1.0)), rtol=1e-14)
    _ac(vmg[0], _contract_pk(synthetic_grid, jnp.float64(1.0)), rtol=1e-14), _ac(vmg[1], _contract_pk(scaled, jnp.float64(1.0)), rtol=1e-14)


def test_cosmology_to_jax_grid_integration(camb_cosmo_mnu: Cosmology, camb_grid_mnu: CosmologyGrid, camb_grid_mnu_h: CosmologyGrid) -> None:
    g, g_h = camb_grid_mnu, camb_grid_mnu_h
    assert isinstance(g, CosmologyGrid) and isinstance(g_h, CosmologyGrid)
    assert (g.Nz, g.Nk, g.NMh) == (g_h.Nz, g_h.Nk, g_h.NMh) == (len(camb_cosmo_mnu.z), len(camb_cosmo_mnu.k), len(camb_cosmo_mnu.Mh))
    assert g.use_little_h is False and g_h.use_little_h is True and g.c_km_s == pytest.approx(float(camb_cosmo_mnu.c)) and g_h.c_km_s == pytest.approx(float(camb_cosmo_mnu.c))
    assert all(leaf.dtype == _F64 and np.all(np.isfinite(leaf)) for gr in (g, g_h) for leaf in jax.tree_util.tree_leaves(gr))
    for f in ("z", "k", "Mh", "log10Mh", "chi", "dchi_dz", "Hz", "geom_factor", "H0", "Om0", "Ode0", "Ob_z", "Om_z", "rho_crit", "mean_density0", "pk_grid", "dlnpk_dlnk", "hmf_grid"):
        _ac(getattr(g, f), getattr(camb_cosmo_mnu, f), rtol=1e-14)
    _ac(g.h, camb_cosmo_mnu.H0 / 100.0, rtol=1e-14)
    _ac(float(jnp.sum(g.w_z)), camb_cosmo_mnu.z[-1] - camb_cosmo_mnu.z[0], rtol=1e-14)
    _ac(float(jnp.sum(g.w_log10Mh)), np.log10(camb_cosmo_mnu.Mh[-1]) - np.log10(camb_cosmo_mnu.Mh[0]), rtol=1e-14)
    _ac(float(jnp.sum(g.w_lnk)), np.log(camb_cosmo_mnu.k[-1]) - np.log(camb_cosmo_mnu.k[0]), rtol=1e-14)
    _ac(g_h.chi, g.chi * g_h.h, rtol=1e-13), _ac(g_h.dchi_dz, (g_h.c_km_s / g_h.Hz) * g_h.h, rtol=1e-14)
    _ac(g_h.geom_factor, g_h.dchi_dz / (g_h.chi**2), rtol=1e-14), _ac(g_h.pk_grid, g.pk_grid * (g_h.h**3), rtol=1e-12), _ac(g_h.hmf_grid, g.hmf_grid / (g_h.h**3), rtol=1e-12)
