"""Software unit tests for Unit 3: ``galCIB.physics.cib.emissivity``.

Covers public exports, ``NCEN_IR_REGISTRY`` and central-only ``ModelSpec``
consistency, ``CIBEmissivity`` pytree/JIT/vmap/eval_shape contracts, every
``ncen_ir`` dispatch pathway, ``sed_model`` inference, ``use_little_h=True``
mass-default warnings, strict concrete/traced error paths, and AST hygiene.
"""

import ast
from dataclasses import FrozenInstanceError, dataclass, replace
import json
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from galCIB.cosmology.grid import CosmologyGrid
from galCIB.params.registry import ModelRegistry
from galCIB.params.spec import ModelSpec, ParamSpec
from galCIB.physics import cib
from galCIB.physics.cib import (
    KENNICUTT_K, M21_SFR_SPEC, NCEN_IR_ELG_SPEC, NCEN_IR_GHOD_SPEC,
    NCEN_IR_REGISTRY, NCEN_IR_ZHENG05_SPEC, Y23_SED_SPEC, BandpassSet,
    CIBEmissivity, SFRGrid, TabulatedSED, combine_cib_emissivity,
    evaluate_cib_emissivity, ncen_ir_ghod, ncen_ir_mhmq, ncen_ir_zheng05,
)
from galCIB.physics.cib import emissivity as emis_mod
from galCIB.physics.galaxy.models import (
    DESI_ELG_HOD, DESI_ELG_HOD_SPEC, GHOD_HOD, GHOD_HOD_SPEC,
    ZHENG05_HOD, ZHENG05_HOD_SPEC, ncen_ghod, ncen_mhmq, ncen_zheng05,
)

# Reusable module-level JIT / vmap callables (avoid repeated XLA compilation).
_NM_SUB = 41
_JIT_COMBINE = jax.jit(combine_cib_emissivity, static_argnames=("kennicutt_k", "nu_eff_ghz"))
_JIT_EVAL = jax.jit(evaluate_cib_emissivity, static_argnames=("sfr_model", "sed_model", "ncen_ir", "Nm_sub", "kennicutt_k"))
_SFR_AX = {k: (0 if k == "eta_max" else None) for k in M21_SFR_SPEC.required_params}
_SED_AX = {k: (0 if k == "T0" else None) for k in Y23_SED_SPEC.required_params}
_NCEN_AX = {k: (0 if k == "log10Mmin" else None) for k in NCEN_IR_ZHENG05_SPEC.required_params}
_JIT_VMAP_SFR = jax.jit(jax.vmap(lambda g, bp, sp: evaluate_cib_emissivity(g, bp, sfr_params=sp, Nm_sub=_NM_SUB), in_axes=(None, None, _SFR_AX)))
_JIT_VMAP_SED = jax.jit(jax.vmap(lambda g, bp, ep: evaluate_cib_emissivity(g, bp, sed_params=ep, Nm_sub=_NM_SUB), in_axes=(None, None, _SED_AX)))
_JIT_VMAP_NCEN = jax.jit(
    jax.vmap(lambda g, bp, np_: evaluate_cib_emissivity(g, bp, ncen_ir="Zheng05", ncen_ir_params=np_, Nm_sub=_NM_SUB), in_axes=(None, None, _NCEN_AX))
)


def _synth_sfr_snu(grid: CosmologyGrid, n_bands: int = 2) -> tuple[SFRGrid, jax.Array]:
    m_s = jnp.linspace(1.0, 2.0, grid.NMh, dtype=jnp.float64)[:, None]
    z_s = jnp.linspace(0.5, 1.5, grid.Nz, dtype=jnp.float64)[None, :]
    sfr = SFRGrid(sfr_cen=m_s * z_s, sfr_sub=0.25 * m_s * z_s)
    snu = 1e-26 * jnp.arange(1, n_bands + 1, dtype=jnp.float64)[:, None] * (1.0 + grid.z[None, :]) ** -1.2
    return sfr, snu


# --- 1. Public exports, NCEN_IR_REGISTRY, and central-only ModelSpecs ---


def test_public_exports_registry_and_central_specs(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    expected = {
        "KENNICUTT_K", "NCEN_IR_ELG_SPEC", "NCEN_IR_GHOD_SPEC", "NCEN_IR_REGISTRY",
        "NCEN_IR_ZHENG05_SPEC", "CIBEmissivity", "NCenIRModelFn", "combine_cib_emissivity",
        "evaluate_cib_emissivity", "ncen_ir_ghod", "ncen_ir_mhmq", "ncen_ir_zheng05",
    }
    assert expected.issubset(set(cib.__all__)) and all(getattr(cib, n) is getattr(emis_mod, n) for n in expected)
    assert KENNICUTT_K == pytest.approx(1e-10, rel=0.0, abs=0.0)
    assert NCEN_IR_REGISTRY.category == "ncen_ir" and NCEN_IR_REGISTRY.list_models() == ["DESI-ELG", "GHOD", "Zheng05"]

    for name, fn, spec, full_spec, keys in (
        ("Zheng05", ncen_ir_zheng05, NCEN_IR_ZHENG05_SPEC, ZHENG05_HOD_SPEC, ("log10Mmin", "sigma_lnM", "mup_Mmin")),
        ("DESI-ELG", ncen_ir_mhmq, NCEN_IR_ELG_SPEC, DESI_ELG_HOD_SPEC, ("gamma", "log10Mc", "sigmaM", "Ac")),
        ("GHOD", ncen_ir_ghod, NCEN_IR_GHOD_SPEC, GHOD_HOD_SPEC, ("log10Mc", "sigmaM", "Ac")),
    ):
        assert NCEN_IR_REGISTRY.get(name) is fn and NCEN_IR_REGISTRY.get_spec(name) == spec
        assert spec.required_params == keys
        for k in keys:
            p1, p2 = spec.param_map[k], full_spec.param_map[k]
            assert (p1.name, p1.default, p1.bounds, p1.units, p1.fixed) == (p2.name, p2.default, p2.bounds, p2.units, p2.fixed)
        if "Ac" in spec.param_map:
            assert "dndz_per_deg2" not in spec.param_map["Ac"].description
        assert ModelSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec
        vec = spec.to_vector(spec.defaults())
        assert vec.shape == (len(spec.free_params),) and vec.dtype == jnp.float64
        assert {k: float(v) for k, v in spec.from_vector(vec).items()} == pytest.approx(spec.defaults())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = fn(synthetic_grid, None)
        assert out.shape == (synthetic_grid.NMh, synthetic_grid.Nz) and out.dtype == jnp.float64

    custom_reg: ModelRegistry = ModelRegistry("ncen_ir")
    custom_reg.register(
        "Const", lambda g, p: jnp.full((g.NMh, g.Nz), p["f"], dtype=jnp.float64),
        ModelSpec(name="Const", params=(ParamSpec("f", 0.5, (0.0, 1.0)),), description="Constant fraction."),
    )
    assert "Const" in custom_reg and "Const" not in NCEN_IR_REGISTRY
    res_def = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir="Const", ncen_ir_registry=custom_reg, Nm_sub=_NM_SUB)
    np.testing.assert_allclose(res_def.ncen_ir, 0.5, rtol=0.0, atol=1e-15)
    res = evaluate_cib_emissivity(
        synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir="Const", ncen_ir_params={"f": 0.4}, ncen_ir_registry=custom_reg, Nm_sub=_NM_SUB
    )
    np.testing.assert_allclose(res.ncen_ir, 0.4, rtol=0.0, atol=1e-15)
    with pytest.raises(KeyError, match="Unknown parameter"):
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir="Const", ncen_ir_params={"f": 0.4, "extra": 1.0}, ncen_ir_registry=custom_reg, Nm_sub=_NM_SUB)


# --- 2. CIBEmissivity pytree contract, JIT, eval_shape, and vmap ---


def test_cib_emissivity_pytree_jit_eval_shape_and_vmap(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    sfr, snu = _synth_sfr_snu(synthetic_grid, n_bands=2)
    em = combine_cib_emissivity(synthetic_grid, sfr, snu, nu_eff_ghz=(353.0, 545.0))
    nm, nz = synthetic_grid.NMh, synthetic_grid.Nz

    assert isinstance(em, CIBEmissivity) and em.n_bands == 2 and em.shape == (2, nm, nz)
    assert em.nu_eff_ghz == (353.0, 545.0) and em.kennicutt_k == KENNICUTT_K and em.use_little_h is False
    assert all(a.dtype == jnp.float64 for a in (em.dj_cen, em.dj_sub, em.dj_tot, em.snu, em.sfr_cen, em.sfr_sub, em.sfr_tot, em.ncen_ir))
    np.testing.assert_allclose(em.dj_tot, em.dj_cen + em.dj_sub, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(em.sfr_tot, em.sfr_cen + em.sfr_sub, rtol=0.0, atol=0.0)
    with pytest.raises(FrozenInstanceError):
        em.kennicutt_k = 2e-10  # type: ignore[misc]

    # tree_flatten / tree_unflatten + tree_map with sentinels and stacked arrays.
    children, aux = jax.tree_util.tree_flatten(em)
    rebuilt = jax.tree_util.tree_unflatten(aux, children)
    assert len(children) == 6 and rebuilt.nu_eff_ghz == em.nu_eff_ghz and rebuilt.kennicutt_k == em.kennicutt_k and rebuilt.use_little_h is False
    np.testing.assert_array_equal(rebuilt.dj_cen, em.dj_cen)
    assert jax.tree_util.tree_map(lambda x: x.dtype, em).dj_cen == jnp.float64
    assert jax.tree_util.tree_map(lambda _: None, em).snu is None
    stacked = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), em, em)
    assert stacked.dj_cen.shape == (2, 2, nm, nz) and stacked.sfr_cen.shape == (2, nm, nz)

    # eval_shape & JIT parity + pure-function non-mutation of caller dicts.
    es_comb = jax.eval_shape(lambda g, s, u: combine_cib_emissivity(g, s, u, nu_eff_ghz=(353.0, 545.0)), synthetic_grid, sfr, snu)
    assert es_comb.dj_cen.shape == (2, nm, nz) and es_comb.dj_cen.dtype == jnp.float64
    np.testing.assert_allclose(_JIT_COMBINE(synthetic_grid, sfr, snu, nu_eff_ghz=(353.0, 545.0)).dj_tot, em.dj_tot, rtol=1e-14)

    sfr_p, sed_p, ncen_p = dict(M21_SFR_SPEC.defaults()), dict(Y23_SED_SPEC.defaults()), dict(NCEN_IR_ZHENG05_SPEC.defaults())
    orig = (dict(sfr_p), dict(sed_p), dict(ncen_p))
    es_eval = jax.eval_shape(
        lambda g, bp, sp, ep, np_: evaluate_cib_emissivity(g, bp, sfr_params=sp, sed_params=ep, ncen_ir="Zheng05", ncen_ir_params=np_, Nm_sub=_NM_SUB),
        synthetic_grid, planck_bandpasses_512, sfr_p, sed_p, ncen_p,
    )
    assert es_eval.dj_cen.shape == (3, nm, nz) and es_eval.dj_cen.dtype == jnp.float64

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eager = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p, ncen_ir="Zheng05", ncen_ir_params=ncen_p, Nm_sub=_NM_SUB)
        jitted = _JIT_EVAL(synthetic_grid, planck_bandpasses_512, sfr_params=sfr_p, sed_params=sed_p, ncen_ir="Zheng05", ncen_ir_params=ncen_p, Nm_sub=_NM_SUB)
    assert (sfr_p, sed_p, ncen_p) == orig and jitted.nu_eff_ghz == planck_bandpasses_512.nu_eff_ghz
    # rtol=1e-11 accommodates cross-CPU XLA JIT-vs-eager FMA fusion on 1e-220 deep erfc/Gaussian tails
    np.testing.assert_allclose(jitted.dj_cen, eager.dj_cen, rtol=1e-11, atol=0.0)
    np.testing.assert_allclose(jitted.dj_sub, eager.dj_sub, rtol=1e-11, atol=0.0)

    # jax.vmap over sfr_params, sed_params, and ncen_ir_params (+ batched .shape/.n_bands).
    eta_b, t0_b, mmin_b = jnp.array([0.30, 0.42, 0.55]), jnp.array([19.0, 21.13, 24.0]), jnp.array([11.0, 11.8, 12.6])
    b_sfr = _JIT_VMAP_SFR(synthetic_grid, planck_bandpasses_512, {**sfr_p, "eta_max": eta_b})
    b_sed = _JIT_VMAP_SED(synthetic_grid, planck_bandpasses_512, {**sed_p, "T0": t0_b})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b_ncen = _JIT_VMAP_NCEN(synthetic_grid, planck_bandpasses_512, {**ncen_p, "log10Mmin": mmin_b})
    assert b_sfr.dj_cen.shape == b_sed.dj_cen.shape == b_ncen.dj_cen.shape == (3, 3, nm, nz)
    assert b_sfr.n_bands == 3 and b_sfr.shape == (3, 3, nm, nz)
    for i in range(3):
        np.testing.assert_allclose(b_sfr.dj_tot[i], _JIT_EVAL(synthetic_grid, planck_bandpasses_512, sfr_params={**sfr_p, "eta_max": float(eta_b[i])}, Nm_sub=_NM_SUB).dj_tot, rtol=1e-12)
        np.testing.assert_allclose(b_sed.dj_tot[i], _JIT_EVAL(synthetic_grid, planck_bandpasses_512, sed_params={**sed_p, "T0": float(t0_b[i])}, Nm_sub=_NM_SUB).dj_tot, rtol=1e-12)
        np.testing.assert_allclose(b_ncen.dj_tot[i], _JIT_EVAL(synthetic_grid, planck_bandpasses_512, ncen_ir="Zheng05", ncen_ir_params={**ncen_p, "log10Mmin": float(mmin_b[i])}, Nm_sub=_NM_SUB).dj_tot, rtol=1e-12)

    # Direct CIBEmissivity __post_init__ validation.
    with pytest.raises(TypeError, match="use_little_h"):
        CIBEmissivity(eager.dj_cen, eager.dj_sub, eager.snu, eager.sfr_cen, eager.sfr_sub, eager.ncen_ir, use_little_h=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dj_sub shape"):
        CIBEmissivity(eager.dj_cen, eager.dj_sub[0:1], eager.snu, eager.sfr_cen, eager.sfr_sub, eager.ncen_ir)


# --- 3. Every ncen_ir dispatch pathway ---


def test_ncen_ir_dispatch_all_pathways(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    nm, nz = synthetic_grid.NMh, synthetic_grid.Nz
    base = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir=None, Nm_sub=_NM_SUB)
    np.testing.assert_array_equal(base.ncen_ir, jnp.ones((nm, nz), dtype=jnp.float64))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for name, hod_obj, raw_fn in (("Zheng05", ZHENG05_HOD, ncen_zheng05), ("DESI-ELG", DESI_ELG_HOD, ncen_mhmq), ("GHOD", GHOD_HOD, ncen_ghod)):
            r_str = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir=name, Nm_sub=_NM_SUB)
            occ = hod_obj.evaluate(synthetic_grid, None)
            for other in (
                evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir=hod_obj, Nm_sub=_NM_SUB),
                evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir=occ, Nm_sub=_NM_SUB),
                evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir=raw_fn, Nm_sub=_NM_SUB),
            ):
                np.testing.assert_allclose(other.ncen_ir, r_str.ncen_ir, rtol=1e-15, atol=0.0)
                np.testing.assert_allclose(other.dj_cen, r_str.dj_cen, rtol=1e-15, atol=0.0)
                np.testing.assert_allclose(other.dj_sub, base.dj_sub, rtol=1e-15, atol=0.0)

    # Fixed-param default fill (omitting mup_Mmin), custom callable, unhashable functor & HODObject w/ params.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_free = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir="Zheng05", ncen_ir_params={"log10Mmin": 11.5, "sigma_lnM": 0.4}, Nm_sub=_NM_SUB)
        r_full = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir=ncen_zheng05, ncen_ir_params={"log10Mmin": 11.5, "sigma_lnM": 0.4, "mup_Mmin": 0.0}, Nm_sub=_NM_SUB)
        r_hod_p = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir=ZHENG05_HOD, ncen_ir_params=ZHENG05_HOD_SPEC.defaults(), Nm_sub=_NM_SUB)
        r_wrap = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir=ncen_ir_zheng05, Nm_sub=_NM_SUB)
    np.testing.assert_allclose(r_free.dj_cen, r_full.dj_cen, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(r_hod_p.dj_cen, r_wrap.dj_cen, rtol=1e-15, atol=0.0)

    @dataclass
    class _UnhashableNCen:
        scale: float = 0.35
        def __call__(self, g: CosmologyGrid, p: dict[str, float] | None) -> jax.Array:
            return jnp.full((g.NMh,), self.scale if p is None else p["scale"], dtype=jnp.float64)

    r_cb = evaluate_cib_emissivity(
        synthetic_grid, planck_bandpasses_512, sfr_model="Y23", evolve_z=False,
        sfr_params={"eta_max": 1.0, "log10Mpeak": 11.8, "sigmaM0": 2.4},
        ncen_ir=_UnhashableNCen(), ncen_ir_params={"scale": 0.35}, kennicutt_k=np.float32(2e-10), Nm_sub=_NM_SUB,
    )
    np.testing.assert_allclose(r_cb.ncen_ir, 0.35, rtol=0.0, atol=1e-15)
    assert r_cb.kennicutt_k == pytest.approx(2e-10, rel=1e-6)

    # Precomputed array shapes & HODOccupation in combine_cib_emissivity + evaluate_cib_emissivity.
    sfr, snu = _synth_sfr_snu(synthetic_grid)
    c_base = combine_cib_emissivity(synthetic_grid, sfr, snu)
    w_m, w_z = jnp.linspace(0.2, 0.8, nm, dtype=jnp.float64), jnp.linspace(0.3, 0.9, nz, dtype=jnp.float64)
    for arr_in, exp_2d in (
        (w_m, jnp.broadcast_to(w_m[:, None], (nm, nz))),
        (w_m[:, None], jnp.broadcast_to(w_m[:, None], (nm, nz))),
        (w_z[None, :], jnp.broadcast_to(w_z[None, :], (nm, nz))),
        (jnp.array([[0.6]], dtype=jnp.float64), jnp.full((nm, nz), 0.6, dtype=jnp.float64)),
        (w_m[:, None] * w_z[None, :], w_m[:, None] * w_z[None, :]),
    ):
        c_arr = combine_cib_emissivity(synthetic_grid, sfr, snu, ncen_ir=arr_in)
        e_arr = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", ncen_ir=arr_in, Nm_sub=_NM_SUB)
        np.testing.assert_allclose(c_arr.ncen_ir, exp_2d, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(c_arr.dj_cen, c_base.dj_cen * exp_2d[None, :, :], rtol=1e-14)
        np.testing.assert_allclose(c_arr.dj_sub, c_base.dj_sub, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(e_arr.dj_cen, base.dj_cen * exp_2d[None, :, :], rtol=1e-14)
        np.testing.assert_allclose(e_arr.dj_sub, base.dj_sub, rtol=0.0, atol=0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        occ_z = ZHENG05_HOD.evaluate(synthetic_grid, None)
    c_occ = combine_cib_emissivity(synthetic_grid, sfr, snu, ncen_ir=occ_z)
    np.testing.assert_array_equal(c_occ.ncen_ir, occ_z.ncen)
    np.testing.assert_allclose(c_occ.dj_cen, c_base.dj_cen * occ_z.ncen[None, :, :], rtol=1e-14)


# --- 4. sed_model inference and use_little_h=True warnings ---


def test_sed_model_inference_and_use_little_h_warnings(
    synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid,
    planck_bandpasses_512: BandpassSet, m21_planck_sed_all: TabulatedSED,
) -> None:
    y23_inf = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", Nm_sub=_NM_SUB)
    y23_exp = evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", sed_model="Y23", Nm_sub=_NM_SUB)
    assert y23_inf.nu_eff_ghz == planck_bandpasses_512.nu_eff_ghz
    np.testing.assert_array_equal(y23_inf.dj_tot, y23_exp.dj_tot)

    m21_inf = evaluate_cib_emissivity(synthetic_grid, m21_planck_sed_all, Nm_sub=_NM_SUB)
    m21_exp = evaluate_cib_emissivity(synthetic_grid, m21_planck_sed_all, sed_model="M21", Nm_sub=_NM_SUB)
    assert m21_inf.nu_eff_ghz == m21_planck_sed_all.nu_eff_ghz
    np.testing.assert_array_equal(m21_inf.dj_tot, m21_exp.dj_tot)

    class _DummyProvider:
        scale = 2e-26

    with pytest.raises(ValueError, match="sed_model must be specified"):
        evaluate_cib_emissivity(synthetic_grid, _DummyProvider(), Nm_sub=_NM_SUB)
    with pytest.raises(TypeError, match="sed_model must be a str or None"):
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sed_model=123, Nm_sub=_NM_SUB)  # type: ignore[arg-type]

    sed_reg: ModelRegistry = ModelRegistry("sed")
    sed_reg.register("Dummy", lambda g, prov, p: jnp.full((1, g.Nz), prov.scale, dtype=jnp.float64), ModelSpec(name="Dummy", params=(), description="Dummy SED."))
    r_dummy = evaluate_cib_emissivity(synthetic_grid, _DummyProvider(), sed_model="Dummy", sed_registry=sed_reg, Nm_sub=_NM_SUB)
    assert r_dummy.n_bands == 1 and r_dummy.nu_eff_ghz is None

    with pytest.raises(TypeError, match="BandpassSet"):
        evaluate_cib_emissivity(synthetic_grid, m21_planck_sed_all, sed_model="Y23", Nm_sub=_NM_SUB)
    with pytest.raises(TypeError, match="TabulatedSED"):
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sed_model="M21", Nm_sub=_NM_SUB)

    # eta_max / log10L0 degeneracy UserWarning for M21 + Y23 (eta_max != 1.0), silent for eta_max == 1.0 & M21 + M21.
    with warnings.catch_warnings(record=True) as rec_deg:
        warnings.simplefilter("always")
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, Nm_sub=_NM_SUB)
    deg_w = [w for w in rec_deg if issubclass(w.category, UserWarning) and "degenerate" in str(w.message)]
    assert len(deg_w) == 1 and deg_w[0].filename == __file__

    with warnings.catch_warnings(record=True) as rec_clean:
        warnings.simplefilter("always")
        evaluate_cib_emissivity(synthetic_grid, m21_planck_sed_all, Nm_sub=_NM_SUB)
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="Y23", Nm_sub=_NM_SUB)
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, sfr_model="M21", sfr_params={**M21_SFR_SPEC.defaults(), "eta_max": 1.0}, Nm_sub=_NM_SUB)
    assert [w for w in rec_clean if issubclass(w.category, UserWarning) and "degenerate" in str(w.message)] == []

    # Bernoulli > 1 UserWarning for default GHOD.
    with warnings.catch_warnings(record=True) as rec_ghod:
        warnings.simplefilter("always")
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir="GHOD", Nm_sub=_NM_SUB)
    assert any("exceeds 1.0" in str(w.message) for w in rec_ghod)

    # use_little_h=True default-fill UserWarning for ncen_ir mass parameters (+ stacklevel check).
    for name, mass_key, explicit_p in (
        ("Zheng05", "log10Mmin", {"log10Mmin": 11.5, "sigma_lnM": 0.4}),
        ("DESI-ELG", "log10Mc", {"gamma": 5.0, "log10Mc": 11.6, "sigmaM": 0.3}),
        ("GHOD", "log10Mc", {"log10Mc": 11.6, "sigmaM": 0.3}),
    ):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res_h = evaluate_cib_emissivity(synthetic_grid_h, planck_bandpasses_512, ncen_ir=name, Nm_sub=_NM_SUB)
        assert res_h.use_little_h is True
        h_w = [w for w in rec if issubclass(w.category, UserWarning) and "CIB central HOD" in str(w.message) and "use_little_h=True" in str(w.message)]
        assert len(h_w) == 1 and mass_key in str(h_w[0].message) and h_w[0].filename == __file__

        with warnings.catch_warnings(record=True) as rec_exp:
            warnings.simplefilter("always")
            evaluate_cib_emissivity(synthetic_grid_h, planck_bandpasses_512, ncen_ir=name, ncen_ir_params=explicit_p, Nm_sub=_NM_SUB)
        assert [w for w in rec_exp if issubclass(w.category, UserWarning) and "CIB central HOD" in str(w.message) and "use_little_h=True" in str(w.message)] == []


# --- 5. Strict validation and concrete error paths ---


def test_validation_and_concrete_error_paths(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    sfr, snu = _synth_sfr_snu(synthetic_grid)
    nm, nz = synthetic_grid.NMh, synthetic_grid.Nz

    with pytest.raises(TypeError, match="must be a Mapping or None"):
        ncen_ir_zheng05(synthetic_grid, [11.5, 0.4])  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="Unknown parameter"):
        ncen_ir_zheng05(synthetic_grid, {"log10Mmin": 11.5, "sigma_lnM": 0.4, "bogus": 1.0})
    with pytest.raises(KeyError, match="Missing required parameter"):
        ncen_ir_zheng05(synthetic_grid, {"log10Mmin": 11.5})
    with pytest.raises(ValueError, match="must be finite"):
        ncen_ir_zheng05(synthetic_grid, {"log10Mmin": float("nan"), "sigma_lnM": 0.4})
    with pytest.raises(KeyError, match="Unknown ncen_ir model"):
        evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir="NoSuchHOD", Nm_sub=_NM_SUB)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        occ = ZHENG05_HOD.evaluate(synthetic_grid, None)
    for bad_ncen in (None, occ, jnp.ones((nm,), dtype=jnp.float64)):
        with pytest.raises(ValueError, match="ncen_ir_params"):
            evaluate_cib_emissivity(synthetic_grid, planck_bandpasses_512, ncen_ir=bad_ncen, ncen_ir_params={"log10Mmin": 11.5}, Nm_sub=_NM_SUB)

    with pytest.raises(TypeError, match="SFRGrid"):
        combine_cib_emissivity(synthetic_grid, sfr.sfr_cen, snu)  # type: ignore[arg-type]
    for bad_k in (True, False, "1e-10"):
        with pytest.raises(TypeError, match="kennicutt_k"):
            combine_cib_emissivity(synthetic_grid, sfr, snu, kennicutt_k=bad_k)  # type: ignore[arg-type]
    for bad_k in (0.0, -1e-10, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kennicutt_k"):
            combine_cib_emissivity(synthetic_grid, sfr, snu, kennicutt_k=bad_k)
    for bad_nu in ("353", 353.0, (True, 545.0), ("353", 545.0)):
        with pytest.raises(TypeError, match="nu_eff_ghz"):
            combine_cib_emissivity(synthetic_grid, sfr, snu, nu_eff_ghz=bad_nu)  # type: ignore[arg-type]
    r_np = combine_cib_emissivity(synthetic_grid, sfr, snu, kennicutt_k=np.float32(1e-10), nu_eff_ghz=np.array([353, 545]))
    assert r_np.nu_eff_ghz == (353.0, 545.0)
    with pytest.raises(TypeError, match="ncen_ir"):
        combine_cib_emissivity(synthetic_grid, sfr, snu, ncen_ir=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sfr.sfr_cen"):
        combine_cib_emissivity(synthetic_grid, SFRGrid(-sfr.sfr_cen, sfr.sfr_sub), snu)
    with pytest.raises(ValueError, match="snu"):
        combine_cib_emissivity(synthetic_grid, sfr, -snu)
    for bad_nu in ((353.0,), (0.0, 545.0), (-353.0, 545.0), (float("nan"), 545.0), (float("inf"), 545.0)):
        with pytest.raises(ValueError, match="nu_eff_ghz"):
            combine_cib_emissivity(synthetic_grid, sfr, snu, nu_eff_ghz=bad_nu)

    with pytest.raises(ValueError, match="SFRGrid shapes"):
        combine_cib_emissivity(synthetic_grid, SFRGrid(jnp.ones((nm + 1, nz)), jnp.ones((nm + 1, nz))), snu)
    for bad_snu in (jnp.ones((nz,)), jnp.ones((0, nz)), jnp.ones((2, nz + 1)), jnp.ones((2, 1, nz))):
        with pytest.raises(ValueError, match="snu must have shape"):
            combine_cib_emissivity(synthetic_grid, sfr, bad_snu)
    for bad_arr in (jnp.ones((nm + 1,)), jnp.ones((2, 2)), jnp.ones((1, nm, nz))):
        with pytest.raises(ValueError, match="ncen_ir"):
            combine_cib_emissivity(synthetic_grid, sfr, snu, ncen_ir=bad_arr)

    for bad_chi in (synthetic_grid.chi.at[0].set(0.0), synthetic_grid.chi.at[0].set(-1.0), synthetic_grid.chi.at[0].set(jnp.nan)):
        with pytest.raises(ValueError, match="grid.chi"):
            combine_cib_emissivity(replace(synthetic_grid, chi=bad_chi), sfr, snu)
    for bad_z in (synthetic_grid.z.at[0].set(-1.0), synthetic_grid.z.at[0].set(-1.5), synthetic_grid.z.at[0].set(jnp.nan)):
        with pytest.raises(ValueError, match="grid.z"):
            combine_cib_emissivity(replace(synthetic_grid, z=bad_z), sfr, snu)
    for bad_nc in (jnp.full((nm,), -0.1), jnp.full((nm,), jnp.nan)):
        with pytest.raises(ValueError, match="ncen_ir"):
            combine_cib_emissivity(synthetic_grid, sfr, snu, ncen_ir=bad_nc)


def test_traced_invalid_inputs_return_nan_under_jit(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    sfr, snu = _synth_sfr_snu(synthetic_grid)
    r_chi = _JIT_COMBINE(replace(synthetic_grid, chi=synthetic_grid.chi.at[0].set(0.0)), sfr, snu)
    r_z = _JIT_COMBINE(replace(synthetic_grid, z=synthetic_grid.z.at[0].set(-1.0)), sfr, snu)
    assert bool(jnp.all(jnp.isnan(r_chi.dj_cen[:, :, 0]))) and bool(jnp.all(jnp.isfinite(r_chi.dj_cen[:, :, 1:])))
    assert bool(jnp.all(jnp.isfinite(r_chi.snu)))  # snu_out decoupled from bad_geom
    assert bool(jnp.all(jnp.isnan(r_z.dj_sub[:, :, 0]))) and bool(jnp.all(jnp.isfinite(r_z.dj_sub[:, :, 1:])))

    r_sfr = _JIT_COMBINE(synthetic_grid, SFRGrid(sfr.sfr_cen.at[0, 0].set(jnp.nan), sfr.sfr_sub.at[1, 0].set(-1.0)), snu)
    assert bool(jnp.all(jnp.isnan(r_sfr.dj_cen[:, 0, 0]))) and bool(jnp.all(jnp.isfinite(r_sfr.dj_cen[:, 1:, :])))
    assert bool(jnp.all(jnp.isnan(r_sfr.dj_sub[:, 1, 0]))) and bool(jnp.all(jnp.isfinite(r_sfr.dj_sub[:, 0, :])))

    r_inf = _JIT_EVAL(synthetic_grid, planck_bandpasses_512, ncen_ir="GHOD", ncen_ir_params={"log10Mc": jnp.float64(11.8), "sigmaM": jnp.float64(0.3), "Ac": jnp.float64(jnp.inf)}, Nm_sub=_NM_SUB)
    assert bool(jnp.all(jnp.isnan(r_inf.dj_cen))) and bool(jnp.all(jnp.isfinite(r_inf.dj_sub)))

    r_nc = _JIT_COMBINE(synthetic_grid, sfr, snu, ncen_ir=jnp.ones((synthetic_grid.NMh,)).at[0].set(-0.5))
    assert bool(jnp.all(jnp.isnan(r_nc.dj_cen[:, 0, :]))) and bool(jnp.all(jnp.isfinite(r_nc.dj_cen[:, 1:, :])))
    assert bool(jnp.all(jnp.isfinite(r_nc.dj_sub)))

    r_snu = _JIT_COMBINE(synthetic_grid, sfr, snu.at[0, -1].set(jnp.nan))
    assert bool(jnp.all(jnp.isnan(r_snu.dj_tot[0, :, -1]))) and bool(jnp.all(jnp.isfinite(r_snu.dj_tot[1])))
    assert bool(jnp.all(jnp.isfinite(r_snu.dj_tot[0, :, :-1])))

    r_p = _JIT_EVAL(synthetic_grid, planck_bandpasses_512, ncen_ir="Zheng05", ncen_ir_params={"log10Mmin": jnp.float64(jnp.nan), "sigma_lnM": jnp.float64(0.4)}, Nm_sub=_NM_SUB)
    assert bool(jnp.all(jnp.isnan(r_p.dj_cen))) and bool(jnp.all(jnp.isfinite(r_p.dj_sub)))


def test_emissivity_source_hygiene_relative_imports_paths_and_public_jax() -> None:
    emis_path = Path(emis_mod.__file__).resolve()
    banned_jax, banned_attrs = ("jax._src", "jax.experimental", "jax.extend"), {"_src", "experimental", "extend"}
    for path in (emis_path, emis_path.parent / "__init__.py"):
        text = path.read_text(encoding="utf-8")
        assert all(p not in text for p in ("/global/", "/pscratch/", "/Users/", "/home/"))
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert not a.name.startswith("galCIB") and not a.name.startswith(banned_jax)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                assert not mod.startswith("galCIB") and not mod.startswith(banned_jax)
                if mod == "jax":
                    assert all(a.name not in banned_attrs for a in node.names)
