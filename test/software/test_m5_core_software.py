"""Software unit tests for Milestone 5, Unit 1: ``galCIB.HaloModel``."""

import ast
from dataclasses import replace
import json
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB import HaloModel, ModelRegistry, ModelSpec, ParamSpec, model as model_mod
from galCIB.cosmology.cosmology import Cosmology
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo.profiles import HALO_PROFILE_REGISTRY, ProfileFn, nfw_profile
from galCIB.halo.structure import compute_halo_structure
from galCIB.physics.cib.sed import BandpassSet, TabulatedSED
from galCIB.physics.galaxy.models import HOD_REGISTRY, HODObject
from galCIB.tracers.surveys import GalaxySurvey

_ELL, _ELL_ALT, _NM_SUB = np.array([100.0, 500.0, 1500.0]), np.array([150.0, 600.0]), 17
_JIT_PRED_VEC = jax.jit(lambda m, v, n: m.predict_vector(v, param_names=n), static_argnums=(0, 2))
_VMAP_PRED_VEC = jax.jit(jax.vmap(lambda m, v, n: m.predict_vector(v, param_names=n), in_axes=(None, 0, None)), static_argnums=(0, 2))


def _make_surveys(grid: CosmologyGrid) -> dict[str, GalaxySurvey]:
    z = np.asarray(grid.z, dtype=np.float64)
    return {
        "b1": GalaxySurvey.from_grid(grid, pz=np.exp(-0.5 * ((z - 0.85) / 0.20) ** 2), mag_alpha=1.2, name="b1"),
        "b2": GalaxySurvey.from_grid(grid, pz=np.exp(-0.5 * ((z - 1.35) / 0.22) ** 2), mag_alpha=1.5, name="b2"),
    }


def _build_joint(grid: CosmologyGrid, bp: BandpassSet, surveys: dict[str, GalaxySurvey], **kw) -> HaloModel:
    opts = dict(galaxy_surveys=surveys, cib_sed_provider=bp, include_cmb_lensing=True, cib_ncen_ir="Zheng05", cib_Nm_sub=_NM_SUB)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return HaloModel(grid, _ELL, **{**opts, **kw})


# --- 1. Public export & constructor validation ---
def test_public_export_and_constructor_validation(
    camb_cosmo_mnu: Cosmology, camb_grid_mnu: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    assert "HaloModel" in galCIB.__all__ and galCIB.HaloModel is model_mod.HaloModel
    surveys = _make_surveys(camb_grid_mnu)
    s1, s2 = surveys["b1"], surveys["b2"]

    m_cosmo = HaloModel(camb_cosmo_mnu, _ELL, galaxy_surveys=s1)
    m_grid = HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=s1)
    assert m_cosmo.galaxy_bins == m_grid.galaxy_bins == ("b1",)
    np.testing.assert_array_equal(m_cosmo.grid.chi_mpc, m_grid.grid.chi_mpc)
    m_cib = HaloModel(camb_grid_mnu, _ELL, cib_sed_provider=planck_bandpasses_512, cib_Nm_sub=_NM_SUB)
    m_k = HaloModel(camb_grid_mnu, _ELL, include_cmb_lensing=True)
    assert m_cib.galaxy_bins == () and m_cib.has_cib and not m_cib.has_cmb_lensing
    assert m_k.galaxy_bins == () and not m_k.has_cib and m_k.has_cmb_lensing
    assert HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=[s1, s2]).galaxy_bins == ("b1", "b2")
    assert HaloModel(camb_grid_mnu, _ELL, galaxy_surveys={"x": s1, "y": s2}).galaxy_bins == ("x", "y")

    st = compute_halo_structure(camb_grid_mnu, halo_convention="canonical", use_cb=True)
    assert HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=s1, structure=st).structure is st
    bad_init: list[tuple[type[Exception], str, tuple, dict]] = [
        (TypeError, "HaloStructure", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "structure": "bad"}),
        (ValueError, "b_h shape", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "structure": replace(st, b_h=st.b_h[:-1])}),
        (ValueError, "use_cb", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "structure": st, "use_cb": False}),
        (ValueError, "halo_convention", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "structure": st, "halo_convention": "tinker08"}),
        (TypeError, "CosmologyGrid", ("bad", _ELL), {"include_cmb_lensing": True}),
        (ValueError, "at least one active tracer", (camb_grid_mnu, _ELL), {}),
        (ValueError, "Duplicate", (camb_grid_mnu, _ELL), {"galaxy_surveys": [s1, s1]}),
        (ValueError, "must not contain", (camb_grid_mnu, _ELL), {"galaxy_surveys": {"bin.1": s1}}),
        (ValueError, "non-empty", (camb_grid_mnu, _ELL), {"galaxy_surveys": {"": s1}}),
        (ValueError, "Nz=", (camb_grid_mnu, _ELL), {"galaxy_surveys": replace(s1, pz=s1.pz[:-1])}),
        (TypeError, "galaxy_surveys", (camb_grid_mnu, _ELL), {"galaxy_surveys": "b1"}),
        (ValueError, "matter_model", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "matter_model": "bad"}),
        (ValueError, "interp_mode", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "interp_mode": "bad"}),
        (ValueError, "oob_policy", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "oob_policy": "bad"}),
        (ValueError, "cib_units", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "cib_units": "uK"}),
        (TypeError, "one_halo_damping", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "one_halo_damping": None}),
        (TypeError, "Python bool", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "one_halo_damping": jnp.array(True)}),
        (ValueError, "one_halo_damping", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "one_halo_damping": -1.0}),
        (ValueError, "color_correction", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "color_correction": [1.0]}),
        (ValueError, "color_correction", (camb_grid_mnu, _ELL), {"cib_sed_provider": planck_bandpasses_512, "color_correction": "bad"}),
        (ValueError, "shape", (camb_grid_mnu, _ELL), {"cib_sed_provider": planck_bandpasses_512, "color_correction": [1.0, 1.0]}),
        (ValueError, "strictly positive", (camb_grid_mnu, _ELL), {"cib_sed_provider": planck_bandpasses_512, "color_correction": [1.0, 0.0, 1.0]}),
        (ValueError, "cib_sed", (camb_grid_mnu, _ELL), {"cib_sed_provider": type("_One", (), {"nu_eff_ghz": (353.0,)})()}),
        (ValueError, "nu_eff_ghz", (camb_grid_mnu, _ELL), {"cib_sed_provider": type("_None", (), {})(), "cib_sed": "Y23"}),
        (ValueError, "Duplicate formatted", (camb_grid_mnu, _ELL), {"cib_sed_provider": type("_Dup", (), {"nu_eff_ghz": (100.0, 100.0)})(), "cib_sed": "Y23"}),
    ]
    bad_init += [(ValueError, "reserved", (camb_grid_mnu, _ELL), {"galaxy_surveys": {n: s1}}) for n in ("cib", "kappa", "gal", "cib_ir", "cib_prof")]
    bad_init += [(ValueError, "hmalpha", (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, "hmalpha": a}) for a in (True, 0.0, -0.5, float("nan"), float("inf"))]
    bad_init += [
        (TypeError, f, (camb_grid_mnu, _ELL), {"galaxy_surveys": s1, f: 1})
        for f in ("include_cmb_lensing", "allow_negative_alpha", "include_magnification", "include_cross_cen_cen",
                  "use_cb", "cib_evolve_z", "cib_use_exact_Ez", "color_correct_shot_noise", "normalize_to_dndz")
    ]
    for exc, msg, args, kw in bad_init:
        with pytest.raises(exc, match=msg):
            HaloModel(*args, **kw)


# --- 2. Per-bin mappings, custom registries & rebuild helpers ---
def test_per_bin_options_custom_registries_and_rebuild_helpers(
    camb_grid_mnu: CosmologyGrid, camb_grid_massless: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    surveys = _make_surveys(camb_grid_mnu)
    m = _build_joint(
        camb_grid_mnu, planck_bandpasses_512, surveys,
        hod={"b1": "DESI-ELG", "b2": "GHOD"},
        gal_profile={"b1": "mixed", "b2": "nfw"},
        strict_conformity={"b1": True, "b2": False},
    )
    assert "b1.f_exp" in m.required_params and "b2.f_exp" not in m.required_params
    assert "b1.gamma" in m.required_params and "b2.gamma" not in m.required_params
    for exc, msg, kw in (
        (ValueError, "must match galaxy bins", {"hod": {"b1": "DESI-ELG"}}),
        (ValueError, "must match galaxy bins", {"gal_profile": {"b1": "nfw", "b2": "nfw", "b3": "nfw"}}),
        (TypeError, "strict_conformity", {"strict_conformity": {"b1": 1, "b2": False}}),
    ):
        with pytest.raises(exc, match=msg):
            HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=surveys, **kw)

    # Custom non-mutated HOD & profile registries.
    hod_before, prof_before = set(HOD_REGISTRY.list_models()), set(HALO_PROFILE_REGISTRY.list_models())
    custom_hod: ModelRegistry[HODObject] = ModelRegistry("hod")
    custom_hod.register("ELG_COPY", HOD_REGISTRY.get("DESI-ELG"), HOD_REGISTRY.get_spec("DESI-ELG"))
    custom_prof: ModelRegistry[ProfileFn] = ModelRegistry("profile")
    custom_prof.register("MY_NFW", nfw_profile, ModelSpec("custom_nfw", (ParamSpec("lambda_NFW", 1.0, (0.5, 2.0), ""),)))
    m_cust = HaloModel(
        camb_grid_mnu, _ELL, galaxy_surveys=surveys["b1"], hod="ELG_COPY", gal_profile="MY_NFW",
        hod_registry=custom_hod, profile_registry=custom_prof,
    )
    assert "b1.lambda_NFW" in m_cust.required_params
    assert set(HOD_REGISTRY.list_models()) == hod_before and set(HALO_PROFILE_REGISTRY.list_models()) == prof_before
    with pytest.raises(KeyError, match="MY_NFW"):
        HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=surveys["b1"], gal_profile="MY_NFW")

    # F1 regression: overriding built-in "nfw" must bypass _u_nfw_default so eager == jit.
    ov_prof: ModelRegistry[ProfileFn] = ModelRegistry("profile")
    ov_prof.register("nfw", lambda g, s, p=None: 0.5 * nfw_profile(g, s, p), HALO_PROFILE_REGISTRY.get_spec("nfw"))
    m_ov = HaloModel(camb_grid_mnu, _ELL, cib_sed_provider=planck_bandpasses_512, profile_registry=ov_prof, cib_Nm_sub=_NM_SUB, free_params=["cib_prof.lambda_NFW"])
    np.testing.assert_allclose(np.asarray(m_ov.predict_vector(m_ov.defaults())), np.asarray(_JIT_PRED_VEC(m_ov, jnp.array([1.0]), ("cib_prof.lambda_NFW",))), rtol=1e-14, atol=0.0)
    with pytest.raises(ValueError, match="Duplicate symmetric"):
        m.vector_slices([("b1", "b2"), ("b2", "b1")])
    # with_ell & with_cosmology (halofit + halo_model massless) without mutating originals.
    m_ell = m.with_ell(_ELL_ALT)
    alt_grid = camb_grid_mnu.with_overrides(chi_star=float(camb_grid_mnu.chi_star) + 5.0)
    m_cos = m.with_cosmology(alt_grid)
    assert m_ell.required_params == m.required_params and m_cos.required_params == m.required_params
    assert m_ell.ell.shape == (2,) and m.ell.shape == (3,) and m_ell.structure is m.structure
    assert m_ell.default_probes == m.default_probes and m_cos.grid is alt_grid and m.grid is camb_grid_mnu
    assert m_cos.structure is not m.structure
    assert _build_joint(camb_grid_mnu, planck_bandpasses_512, surveys, matter_model="halo_model").with_cosmology(camb_grid_massless).grid is camb_grid_massless


# --- 3. Unified ModelSpec namespacing, sharing & degeneracy guards ---
def test_model_spec_namespacing_sharing_and_degeneracy_guards(
    camb_grid_mnu: CosmologyGrid, planck_bandpasses_512: BandpassSet, m21_planck_sed_all: TabulatedSED
) -> None:
    surveys = _make_surveys(camb_grid_mnu)
    m = _build_joint(camb_grid_mnu, planck_bandpasses_512, surveys)
    pm = m.spec.param_map
    for key in (
        "b1.log10Mc", "b2.log10Mc", "b1.mag_alpha", "b2.mag_alpha",
        "b1.sn_gg", "b2.sn_gg", "b1.sn_gI_353", "b1.sn_gI_857",
        "cib.eta_max", "cib.log10L0", "cib.gamma_dust", "cib.sn_II_353x353",
        "cib.sn_II_353x857", "cib.sn_II_857x857", "cib_ir.log10Mmin",
        "cib_prof.lambda_NFW", "hmalpha",
    ):
        assert key in pm, f"Missing expected key {key!r}"

    assert all(m.spec.param_map[k].fixed is True for k in ("b1.log10M1", "b1.Ac", "cib.eta_max", "cib.gamma_dust"))
    assert pm["cib.eta_max"].default == 1.0 and pm["cib.gamma_dust"].default == 1.7
    assert (pm["b1.sn_gg"].fixed, pm["b1.sn_gg"].default, pm["b1.sn_gg"].units) == (False, 0.0, "sr")
    assert (pm["b1.sn_gI_353"].fixed, pm["b1.sn_gI_353"].default, pm["b1.sn_gI_353"].units) == (False, 0.0, "Jy")
    assert (pm["cib.sn_II_353x545"].fixed, pm["cib.sn_II_353x545"].default, pm["cib.sn_II_353x545"].units) == (False, 0.0, "Jy^2/sr")

    # M21 leaves eta_max free; cib_evolve_z=False fixes tau/zc/mup_Mpeak.
    m_m21 = HaloModel(
        camb_grid_mnu, _ELL, cib_sed_provider=m21_planck_sed_all, cib_evolve_z=False, cib_Nm_sub=_NM_SUB
    )
    assert m_m21.spec.param_map["cib.eta_max"].fixed is False
    assert all(m_m21.spec.param_map[zp].fixed is True for zp in ("cib.tau", "cib.zc", "cib.mup_Mpeak"))

    # Shared galaxy params: bool True & partial sequence mode + mismatch rejections.
    m_sh = HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=surveys, shared_galaxy_params=True)
    assert "gal.log10Mc" in m_sh.required_params and "gal.f_exp" in m_sh.required_params
    assert "b1.log10Mc" not in m_sh.required_params and "b2.log10Mc" not in m_sh.required_params
    assert "b1.sn_gg" in m_sh.required_params and "b2.sn_gg" in m_sh.required_params
    m_part = HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=surveys, shared_galaxy_params=["Ac"])
    assert "gal.Ac" in m_part.required_params and "b1.Ac" not in m_part.required_params
    assert "b1.log10Mc" in m_part.required_params and "b2.log10Mc" in m_part.required_params

    for exc, msg, kw in (
        (ValueError, "at least one galaxy survey", {"include_cmb_lensing": True, "shared_galaxy_params": True}),
        (ValueError, "same HOD spec", {"galaxy_surveys": surveys, "hod": {"b1": "DESI-ELG", "b2": "GHOD"}, "shared_galaxy_params": True}),
        (ValueError, "same profile spec", {"galaxy_surveys": surveys, "gal_profile": {"b1": "mixed", "b2": "nfw"}, "shared_galaxy_params": True}),
        (ValueError, "not found", {"galaxy_surveys": surveys, "shared_galaxy_params": ["no_such"]}),
        (TypeError, "shared_galaxy_params", {"galaxy_surveys": surveys, "shared_galaxy_params": "Ac"}),
    ):
        with pytest.raises(exc, match=msg):
            HaloModel(camb_grid_mnu, _ELL, **kw)


# --- 4. Parameter overrides, vector round-trip & predict validation ---
def test_overrides_vector_roundtrip_and_predict_validation(camb_grid_mnu: CosmologyGrid) -> None:
    s1 = _make_surveys(camb_grid_mnu)["b1"]
    m = HaloModel(
        camb_grid_mnu, _ELL, galaxy_surveys=s1,
        fixed_params={"b1.As": 0.55}, free_params=["b1.Ac", "hmalpha"],
        param_defaults={"b1.log10Mc": 14.5}, param_bounds={"b1.f_exp": (0.0, 0.9), "b1.sn_gg": None},
    )
    pm = m.spec.param_map
    assert pm["b1.As"].fixed is True and pm["b1.As"].default == 0.55
    assert pm["b1.Ac"].fixed is False and pm["hmalpha"].fixed is False
    assert pm["b1.log10Mc"].default == 14.5
    assert pm["b1.f_exp"].bounds == (0.0, 0.9) and pm["b1.sn_gg"].bounds is None
    assert "b1.As" in m.fixed_params and "b1.Ac" in m.free_params
    assert "b1.As" not in m.bounds(include_fixed=False) and "b1.As" in m.bounds(include_fixed=True)
    assert HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=s1, fixed_params=["b1.As"]).spec.param_map["b1.As"].fixed

    for exc, msg, kw in (
        (ValueError, "both fixed_params and free_params", {"fixed_params": ["b1.As"], "free_params": ["b1.As"]}),
        (KeyError, "Unknown parameter", {"fixed_params": {"bad": 1.0}}),
        (KeyError, "Unknown parameter", {"free_params": ["bad"]}),
        (KeyError, "Unknown parameter", {"param_defaults": {"bad": 1.0}}),
        (KeyError, "Unknown parameter", {"param_bounds": {"bad": (0.0, 1.0)}}),
        (TypeError, "fixed_params", {"fixed_params": "b1.As"}),
        (TypeError, "free_params", {"free_params": "b1.As"}),
    ):
        with pytest.raises(exc, match=msg):
            HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=s1, **kw)

    defaults = m.defaults()
    snapshot = dict(defaults)
    vec = m.to_vector(defaults)
    assert vec.dtype == jnp.float64 and vec.shape == (len(m.free_params),)
    rebuilt = m.from_vector(vec)
    assert defaults == snapshot and all(rebuilt[k] == defaults[k] for k in m.required_params)

    free_only = {k: defaults[k] for k in m.free_params}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert ("b1", "b1") in m.predict(free_only)
    for exc, msg, bad_p in (
        (TypeError, "Mapping", [1.0, 2.0]),
        (KeyError, "Unknown parameter", {**free_only, "bogus": 1.0}),
        (KeyError, "Missing required free", {k: v for k, v in free_only.items() if k != "b1.Ac"}),
        (ValueError, "finite", {**free_only, "b1.Ac": float("nan")}),
        (ValueError, "finite", {**free_only, "b1.Ac": float("inf")}),
    ):
        with pytest.raises(exc, match=msg):
            m.predict(bad_p)  # type: ignore[arg-type]


# --- 5. resolve_probes, vector_slices & component options ---
def test_resolve_probes_vector_slices_and_components(
    camb_grid_mnu: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    surveys = _make_surveys(camb_grid_mnu)
    m = _build_joint(camb_grid_mnu, planck_bandpasses_512, surveys)
    assert m.default_probes == (
        ("b1", "b1"), ("b2", "b2"), ("b1", "cib"), ("b2", "cib"),
        ("cib", "cib"), ("b1", "kappa"), ("b2", "kappa"), ("cib", "kappa"),
    )
    assert m.resolve_probes(["gg", "gg_cross", "gI", "II", "gkappa", "Ikappa", "kappakappa", "gg", ("cib", "b1")]) == (
        ("b1", "b1"), ("b2", "b2"), ("b1", "b2"), ("b1", "cib"), ("b2", "cib"),
        ("cib", "cib"), ("b1", "kappa"), ("b2", "kappa"), ("cib", "kappa"), ("kappa", "kappa"), ("cib", "b1"),
    )

    m_g = HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=surveys["b1"])
    assert m_g.default_probes == (("b1", "b1"),)
    for exc, msg, bad_pr in (
        *[(ValueError, None, [x]) for x in ("II", "gI", "gg_cross", "gkappa", "Ikappa", "kappakappa", "unknown")],
        (ValueError, "empty", []),
        (TypeError, "sequence", "gg"),
        (TypeError, "2-tuple", [("b1", "b1", "b1")]),
        (ValueError, "Invalid probe tuple", [("b1", "cib")]),
    ):
        with pytest.raises(exc, match=msg):
            m_g.resolve_probes(bad_pr)  # type: ignore[arg-type]

    probes = [("b1", "b1"), ("b1", "cib"), ("cib", "cib"), ("b1", "kappa")]
    slices = m.vector_slices(probes)
    n_ell, n_nu = len(_ELL), m.cib_n_bands
    assert (slices[("cib", "cib")].stop - slices[("cib", "cib")].start) == (n_nu * (n_nu + 1) // 2) * n_ell

    p_dict = m.defaults()
    p_dict["b1.sn_gg"] = 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        preds = m.predict(p_dict, probes=probes)
        comps = {c: m.predict_vector(p_dict, probes=probes, component=c) for c in ("cl_tot", "cl_clust", "cl_1h", "cl_2h", "cl_shot")}
    for c, vec in comps.items():
        assert vec.dtype == jnp.float64 and vec.shape == (slices[("b1", "kappa")].stop,)
        assert bool(jnp.all(jnp.isfinite(vec))), f"Non-finite values in component={c}"
    np.testing.assert_allclose(comps["cl_tot"], comps["cl_clust"] + comps["cl_shot"], rtol=1e-13, atol=0.0)
    # With hmalpha=0.7 < 1, Mead+2021 smoothing combiner satisfies cl_clust >= cl_1h + cl_2h.
    assert bool(jnp.all(comps["cl_clust"] >= comps["cl_1h"] + comps["cl_2h"] - 1e-13))
    np.testing.assert_allclose(comps["cl_shot"][slices[("b1", "b1")]], 1e-6, rtol=1e-14, atol=0.0)
    iu, ju = jnp.triu_indices(n_nu)
    np.testing.assert_allclose(comps["cl_tot"][slices[("cib", "cib")]], preds[("cib", "cib")].cl_tot[iu, ju, :].ravel(), rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="component"):
        m.predict_vector(p_dict, probes=probes, component="bad_comp")


# --- 6. jax.jit, jax.vmap & jax.eval_shape stability ---
def test_jit_vmap_and_eval_shape_stability(camb_grid_mnu: CosmologyGrid, planck_bandpasses_512: BandpassSet) -> None:
    surveys = _make_surveys(camb_grid_mnu)
    m = _build_joint(
        camb_grid_mnu, planck_bandpasses_512, surveys,
        free_params=["b1.mag_alpha", "hmalpha"],
        default_probes=[("b1", "b1"), ("b1", "cib"), ("cib", "cib"), ("b1", "kappa")],
    )
    varied = ("b1.log10Mc", "b1.mag_alpha", "cib.T0", "hmalpha")
    base = m.defaults()
    base_snap = dict(base)
    v0 = m.to_vector(base, names=varied)
    expected_len = m.vector_slices()[("b1", "kappa")].stop

    es = jax.eval_shape(lambda v: m.predict_vector(v, param_names=varied, base_params=base), v0)
    assert es.shape == (expected_len,) and es.dtype == jnp.float64

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eager_default = m.predict_vector()
        jit_v0 = _JIT_PRED_VEC(m, v0, varied)
        batch = jnp.stack([v0, v0 + jnp.array([0.08, 0.25, 1.5, 0.15]), v0 + jnp.array([-0.08, -0.20, -1.2, -0.10])])
        vmap_out = _VMAP_PRED_VEC(m, batch, varied)
    assert eager_default.dtype == jit_v0.dtype == vmap_out.dtype == jnp.float64
    np.testing.assert_allclose(jit_v0, eager_default, rtol=1e-12, atol=0.0)
    assert vmap_out.shape == (3, expected_len) and bool(jnp.all(jnp.isfinite(vmap_out)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for i in range(3):
            np.testing.assert_allclose(vmap_out[i], m.predict_vector(batch[i], param_names=varied, base_params=base), rtol=1e-11, atol=0.0)
    assert base == base_snap


# --- 7. YAML / JSON serialization round-trips & portability ---
def test_config_serialization_yaml_json_roundtrip(
    camb_grid_mnu: CosmologyGrid, planck_bandpasses_512: BandpassSet, tmp_path: Path
) -> None:
    surveys = _make_surveys(camb_grid_mnu)
    m = _build_joint(
        camb_grid_mnu, planck_bandpasses_512, surveys,
        shared_galaxy_params=["Ac"], color_correction="planck", one_halo_damping=0.45,
        fixed_params={"b1.As": 0.48}, free_params=["hmalpha"],
        param_defaults={"cib.T0": 22.0}, param_bounds={"b1.f_exp": (0.0, 0.85)},
        default_probes=[("b1", "b1"), ("b2", "b2"), ("b1", "cib"), ("cib", "cib"), ("b1", "kappa")],
    )
    assert "ell" not in m.to_config(include_ell=False) and "ell" in m.to_config(include_ell=True)
    yaml_path = m.save_config(tmp_path / "model.yaml", include_ell=False)
    json_path = m.save_config(tmp_path / "model.json", include_ell=True)
    for txt in (yaml_path.read_text(encoding="utf-8"), json_path.read_text(encoding="utf-8")):
        assert all(p not in txt for p in ("/global/", "/pscratch/", "/Users/", "/home/"))
    assert json.loads(json_path.read_text(encoding="utf-8"))["schema_version"] == 1

    m_yaml = HaloModel.load_config(yaml_path, cosmology=camb_grid_mnu, ell=_ELL, galaxy_surveys=surveys, cib_sed_provider=planck_bandpasses_512)
    m_json = HaloModel.load_config(json_path, cosmology=camb_grid_mnu, galaxy_surveys=surveys, cib_sed_provider=planck_bandpasses_512)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        vec_ref = m.predict_vector()
        for rebuilt in (m_yaml, m_json):
            assert rebuilt.required_params == m.required_params and rebuilt.free_params == m.free_params
            assert rebuilt.default_probes == m.default_probes and rebuilt.defaults() == m.defaults()
            assert rebuilt.bounds(include_fixed=True) == m.bounds(include_fixed=True)
            np.testing.assert_array_equal(rebuilt.predict_vector(), vec_ref)

    m_cc = HaloModel(camb_grid_mnu, _ELL, cib_sed_provider=planck_bandpasses_512, color_correction=[1.02, 1.05, 0.98], cib_Nm_sub=_NM_SUB)
    m_cc2 = HaloModel.from_config(m_cc.to_config(include_ell=True), cosmology=camb_grid_mnu, cib_sed_provider=planck_bandpasses_512)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        np.testing.assert_array_equal(m_cc2.predict_vector(), m_cc.predict_vector())


# --- 8. Config validation error paths ---
def test_config_validation_error_paths(
    camb_grid_mnu: CosmologyGrid, camb_grid_massless: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    surveys = _make_surveys(camb_grid_mnu)
    cfg = _build_joint(camb_grid_mnu, planck_bandpasses_512, surveys).to_config(include_ell=False)
    kw = dict(cosmology=camb_grid_mnu, ell=_ELL, galaxy_surveys=surveys, cib_sed_provider=planck_bandpasses_512)

    cfg_no_cib = HaloModel(camb_grid_mnu, _ELL, galaxy_surveys=surveys["b1"]).to_config(include_ell=True)
    for exc, msg, bad_cfg, bad_kw in (
        (TypeError, "Mapping", "bad", {"cosmology": camb_grid_mnu}),
        (ValueError, "schema_version", {**cfg, "schema_version": 999}, kw),
        (ValueError, "model_type", {**cfg, "model_type": "Other"}, kw),
        (ValueError, "use_little_h", {**cfg, "metadata": {**cfg["metadata"], "use_little_h": True}},
         {"cosmology": camb_grid_massless, "ell": _ELL, "galaxy_surveys": surveys, "cib_sed_provider": planck_bandpasses_512}),
        (ValueError, "ell", cfg, {"cosmology": camb_grid_mnu, "galaxy_surveys": surveys, "cib_sed_provider": planck_bandpasses_512}),
        (ValueError, "Galaxy bin mismatch", cfg, {**kw, "galaxy_surveys": [surveys["b2"], surveys["b1"]]}),
        (ValueError, "cib_sed_provider is None", cfg, {"cosmology": camb_grid_mnu, "ell": _ELL, "galaxy_surveys": surveys}),
        (ValueError, "CIB frequency mismatch", cfg, {**kw, "cib_sed_provider": type("_WF", (), {"nu_eff_ghz": (100.0, 143.0, 217.0)})()}),
        (ValueError, "disables CIB", cfg_no_cib, {"cosmology": camb_grid_mnu, "galaxy_surveys": surveys["b1"], "cib_sed_provider": planck_bandpasses_512}),
    ):
        with pytest.raises(exc, match=msg):
            HaloModel.from_config(bad_cfg, **bad_kw)  # type: ignore[arg-type]

    unreg = HODObject("UNREG_TEMP", HOD_REGISTRY.get("DESI-ELG").ncen_fn, HOD_REGISTRY.get("DESI-ELG").nsat_fn, HOD_REGISTRY.get_spec("DESI-ELG"), strict_conformity=True)
    for kw_u in ({"galaxy_surveys": surveys["b1"], "hod": unreg}, {"cib_sed_provider": planck_bandpasses_512, "cib_ncen_ir": unreg, "cib_Nm_sub": _NM_SUB}):
        with pytest.raises(TypeError, match="unregistered HODObject"):
            HaloModel(camb_grid_mnu, _ELL, **kw_u).to_config()


# --- 9. Source AST hygiene ---
def test_model_source_hygiene_relative_imports_paths_and_public_jax() -> None:
    path = Path(model_mod.__file__).resolve()
    text = path.read_text(encoding="utf-8")
    assert all(p not in text for p in ("/global/", "/pscratch/", "/Users/", "/home/"))
    banned_jax, banned_attrs = ("jax._src", "jax.experimental", "jax.extend"), {"_src", "experimental", "extend"}
    for node in ast.walk(ast.parse(text, filename=str(path))):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not a.name.startswith("galCIB") and not a.name.startswith(banned_jax)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mod = node.module or ""
            assert not mod.startswith("galCIB") and not mod.startswith(banned_jax)
            if mod == "jax":
                assert all(a.name not in banned_attrs for a in node.names)
        elif isinstance(node, ast.Attribute) and node.attr in banned_attrs:
            if isinstance(node.value, ast.Name) and node.value.id == "jax":
                raise AssertionError(f"Forbidden JAX attribute jax.{node.attr} in {path}")


# --- 10. CIB x kappa prediction and reversed-order metadata contract ---
def test_cib_kappa_predict_and_reversed_order(
    camb_grid_mnu: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    """Verify ("cib", "kappa") / ("kappa", "cib") shapes, zero shot noise, and order metadata."""
    m = HaloModel(
        camb_grid_mnu, _ELL, cib_sed_provider=planck_bandpasses_512,
        include_cmb_lensing=True, cib_Nm_sub=_NM_SUB,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        preds = m.predict(probes=[("cib", "kappa"), ("kappa", "cib")])
    ck, kc = preds[("cib", "kappa")], preds[("kappa", "cib")]
    assert ck.cl_tot.shape == (m.cib_n_bands, len(_ELL))
    assert ck.cl_tot_3d.shape == (m.cib_n_bands, 1, len(_ELL))
    assert kc.cl_tot_3d.shape == (1, m.cib_n_bands, len(_ELL))
    assert (ck.tracer_a, ck.tracer_b) == ("cib", "kappa")
    assert (kc.tracer_a, kc.tracer_b) == ("kappa", "cib")
    assert bool(jnp.all(ck.cl_shot == 0.0)) and bool(jnp.all(jnp.isfinite(ck.cl_tot)))
