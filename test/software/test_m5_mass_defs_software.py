"""Software unit tests for Milestone 5, Unit 3.1: ``galCIB.halo.mass_defs`` & ``mass_def`` wiring."""

import ast
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
import galCIB.halo as halo_pkg
from galCIB import HaloModel
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo import (
    HaloStructure,
    MassDefConversion,
    MassDefinition,
    bryan_norman_delta_vir,
    compute_halo_structure,
    convert_nfw_concentration,
    convert_nfw_mass_def,
    halo_radius,
    nfw_enclosed_mass_factor,
    parse_mass_def,
    tinker10_bias,
)
from galCIB.tracers.surveys import GalaxySurvey

_MASS_DEFS_PATH = Path(__file__).resolve().parents[2] / "src" / "galCIB" / "halo" / "mass_defs.py"
_ELL = np.array([100.0, 500.0, 1500.0])
_ELL_ALT = np.array([150.0, 600.0])
_FORBIDDEN_JAX = ("jax._src", "jax.experimental", "jax.extend")
_FORBIDDEN_PATHS = ("/global/", "/pscratch/", "/Users/", "/home/", "/cfs/", "/tmp/")

# Reusable module-level JIT / vmap helpers (avoid redundant XLA compilations).
_JIT_BN = jax.jit(bryan_norman_delta_vir, static_argnames=("Ok0",))
_VMAP_BN = jax.jit(jax.vmap(bryan_norman_delta_vir))
_JIT_MC = jax.jit(nfw_enclosed_mass_factor)
_VMAP_MC = jax.jit(jax.vmap(nfw_enclosed_mass_factor))
_JIT_CONV_C = jax.jit(convert_nfw_concentration)
_VMAP_CONV_C = jax.jit(jax.vmap(convert_nfw_concentration, in_axes=(0, None)))
_JIT_HRAD = jax.jit(halo_radius, static_argnames=("mass_def", "comoving_radius", "use_cb"))
_VMAP_HRAD = jax.jit(
    jax.vmap(lambda gr, mh: halo_radius(gr, "500c", Mh=mh), in_axes=(0, None))
)
_JIT_CONV_MD = jax.jit(
    convert_nfw_mass_def,
    static_argnames=("mass_def_in", "mass_def_out", "comoving_radius", "use_cb"),
)
_VMAP_CONV_MD = jax.jit(
    jax.vmap(lambda gr, m, c: convert_nfw_mass_def(gr, m, c, "200c", "vir"), in_axes=(0, None, None))
)
_JIT_CHS = jax.jit(
    compute_halo_structure,
    static_argnames=("mass_def", "delta_h", "delta_wrt", "use_mean_concentration", "halo_convention", "use_cb"),
)
_VMAP_CHS_VIR = jax.jit(jax.vmap(lambda gr: compute_halo_structure(gr, mass_def="vir")))


def _make_survey(grid: CosmologyGrid) -> GalaxySurvey:
    z = np.asarray(grid.z, dtype=np.float64)
    return GalaxySurvey.from_grid(grid, pz=np.exp(-0.5 * ((z - 0.85) / 0.20) ** 2), mag_alpha=1.2, name="b1")


def _batch_grids(grid: CosmologyGrid, scales: np.ndarray) -> CosmologyGrid:
    return jax.tree_util.tree_map(lambda x: jnp.stack([x * s for s in scales], axis=0), grid)


# --- 1. Public exports & AST hygiene ---
def test_public_exports_and_mass_defs_ast_hygiene() -> None:
    expected = (
        "MassDefinition", "MassDefConversion", "parse_mass_def", "bryan_norman_delta_vir",
        "nfw_enclosed_mass_factor", "convert_nfw_concentration", "halo_radius", "convert_nfw_mass_def",
    )
    for name in expected:
        assert name in halo_pkg.__all__, f"Missing {name} from galCIB.halo.__all__"
        assert name in galCIB.__all__, f"Missing {name} from galCIB.__all__"
        assert getattr(galCIB, name) is getattr(halo_pkg, name), f"Export mismatch for {name}"

    source = _MASS_DEFS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_MASS_DEFS_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("galCIB"), f"Absolute internal import: {alias.name}"
                assert not alias.name.startswith(_FORBIDDEN_JAX), f"Forbidden JAX import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("galCIB"), f"Absolute internal import from: {mod}"
            assert not mod.startswith(_FORBIDDEN_JAX), f"Forbidden JAX import from: {mod}"
            if node.level == 0 and mod:
                assert mod.split(".")[0] not in ("cosmology", "halo", "numerics", "params", "tracers")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for bad in _FORBIDDEN_JAX:
                assert bad not in node.value, f"Forbidden JAX reference {bad!r} in mass_defs.py"
            for bad in _FORBIDDEN_PATHS:
                assert bad not in node.value, f"Hardcoded absolute path {bad!r} in mass_defs.py"


# --- 2. MassDefinition & parse_mass_def ---
def test_mass_definition_and_parse_mass_def() -> None:
    for raw, exp in (
        ("200m", ("200m", 200.0, "mean")), ("200c", ("200c", 200.0, "crit")),
        ("500c", ("500c", 500.0, "crit")), ("vir", ("vir", None, "vir")),
        ("200.0m", ("200m", 200.0, "mean")), ("200.5c", ("200.5c", 200.5, "crit")),
    ):
        md = parse_mass_def(raw)
        assert (md.name, md.delta, md.kind) == exp and parse_mass_def(md) is md
    with pytest.raises(FrozenInstanceError):
        parse_mass_def("200m").name = "500c"  # type: ignore[misc]
    for bad_type in (200, 200.0, None, ["200m"], True):
        with pytest.raises(TypeError, match="mass_def"):
            parse_mass_def(bad_type)  # type: ignore[arg-type]
    for raw in (
        "200M", "VIR", " 200m", "200m ", "+200m", "-200m", "0m", "0.0c",
        "nanm", "infc", "200mean", "200m\n", "", "vir200", "200", "1e2m",
    ):
        with pytest.raises(ValueError):
            parse_mass_def(raw)
    for kw in (
        {"name": "200m", "delta": 200.0, "kind": "bad"}, {"name": "vir", "delta": 200.0, "kind": "vir"},
        {"name": "VIR", "delta": None, "kind": "vir"}, {"name": "200m", "delta": None, "kind": "mean"},
        {"name": "200m", "delta": True, "kind": "mean"}, {"name": "200m", "delta": 0.0, "kind": "mean"},
        {"name": "200m", "delta": float("nan"), "kind": "mean"},
        {"name": "200c", "delta": 200.0, "kind": "mean"}, {"name": "500c", "delta": 200.0, "kind": "crit"},
    ):
        with pytest.raises(ValueError):
            MassDefinition(**kw)  # type: ignore[arg-type]


# --- 3. bryan_norman_delta_vir ---
def test_bryan_norman_delta_vir_contracts() -> None:
    for bad_bool in (True, False):
        with pytest.raises(TypeError, match="Ok0"):
            bryan_norman_delta_vir(0.3, Ok0=bad_bool)  # type: ignore[arg-type]
    for bad_ok in (float("nan"), float("inf"), -float("inf"), 1e-4, -1e-4, 0.05):
        with pytest.raises(ValueError, match="flat Lambda-CDM"):
            bryan_norman_delta_vir(0.3, Ok0=bad_ok)

    assert bryan_norman_delta_vir(jnp.array(0.3, dtype=jnp.float32), Ok0=9.9e-5).dtype == jnp.float64
    om_1d = jnp.array([0.3, 0.6, 1.0], dtype=jnp.float32)
    om_2d = jnp.array([[0.3, 0.6], [0.8, 1.0]], dtype=jnp.float32)
    out_0d = bryan_norman_delta_vir(jnp.array(1.0, dtype=jnp.float32))
    out_1d = bryan_norman_delta_vir(om_1d, Ok0=-9.9e-5)
    out_2d = bryan_norman_delta_vir(om_2d)
    assert out_0d.shape == () and out_0d.dtype == jnp.float64
    assert out_1d.shape == om_1d.shape and out_1d.dtype == jnp.float64
    assert out_2d.shape == om_2d.shape and out_2d.dtype == jnp.float64


# --- 4. nfw_enclosed_mass_factor, convert_nfw_concentration & halo_radius ---
def test_nfw_factor_concentration_and_halo_radius_contracts(synthetic_grid: CosmologyGrid) -> None:
    g = synthetic_grid
    # float32 -> float64 promotion & broadcasting
    mc_out = nfw_enclosed_mass_factor(jnp.array([0.0, 0.1, 5.0], dtype=jnp.float32))
    assert mc_out.shape == (3,) and mc_out.dtype == jnp.float64
    cc_out = convert_nfw_concentration(
        jnp.array([4.0, 8.0], dtype=jnp.float32)[:, None],
        jnp.array([0.5, 1.0, 2.0], dtype=jnp.float32)[None, :],
    )
    assert cc_out.shape == (2, 3) and cc_out.dtype == jnp.float64

    # halo_radius Mh shapes: None, 0D, 1D, 2D
    assert halo_radius(g, "200m").shape == (g.NMh, g.Nz)
    assert halo_radius(g, "200c", Mh=jnp.array(1e13, dtype=jnp.float32)).shape == (g.Nz,)
    assert halo_radius(g, "500c", Mh=jnp.array([1e12, 1e14], dtype=jnp.float32)).shape == (2, g.Nz)
    assert halo_radius(g, "vir", Mh=jnp.full((3, g.Nz), 1e13, dtype=jnp.float32)).shape == (3, g.Nz)
    assert halo_radius(g, "vir", Mh=jnp.array(1e13, dtype=jnp.float32)).dtype == jnp.float64

    # Shape, bool, and non-flat curvature guards
    with pytest.raises(ValueError, match="second axis"):
        halo_radius(g, "200m", Mh=jnp.ones((2, g.Nz + 1)))
    with pytest.raises(ValueError, match="0D, 1D, or 2D"):
        halo_radius(g, "200m", Mh=jnp.ones((2, 2, g.Nz)))
    with pytest.raises(TypeError, match="comoving_radius"):
        halo_radius(g, "200m", comoving_radius=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_cb"):
        halo_radius(g, "200m", use_cb=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="flat Lambda-CDM"):
        halo_radius(g.with_overrides(Ok0=0.01), "vir")


# --- 5. MassDefConversion immutability, pytree & static-aux JIT retrace ---
def test_mass_def_conversion_pytree_and_retrace(synthetic_grid: CosmologyGrid) -> None:
    g = synthetic_grid
    conv = convert_nfw_mass_def(g, 1e13, 5.0, "200.0c", "200.0m")
    assert isinstance(conv, MassDefConversion)
    assert (conv.mass_def_in, conv.mass_def_out) == ("200c", "200m")
    assert conv.comoving_radius is True and conv.use_cb is True

    with pytest.raises(FrozenInstanceError):
        conv.mass_def_out = "500c"  # type: ignore[misc]

    leaves, treedef = jax.tree_util.tree_flatten(conv)
    cls_nd, aux = treedef.node_data()
    assert len(leaves) == 4 and cls_nd is MassDefConversion and aux == ("200c", "200m", True, True)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert (rebuilt.mass_def_in, rebuilt.mass_def_out, rebuilt.comoving_radius, rebuilt.use_cb) == aux
    for a, b in zip(leaves, jax.tree_util.tree_leaves(rebuilt)):
        np.testing.assert_array_equal(a, b)
    mapped = jax.tree_util.tree_map(lambda x: 2.0 * x, conv)
    np.testing.assert_allclose(mapped.M, 2.0 * conv.M, rtol=0.0, atol=0.0)
    assert mapped.mass_def_out == "200m"

    tc = 0

    @jax.jit
    def _consume(c: MassDefConversion) -> jax.Array:
        nonlocal tc
        tc += 1
        return jnp.sum(c.M) + jnp.sum(c.R)

    c_same = convert_nfw_mass_def(g, 2e13, 6.0, "200c", "200m")
    c_out = convert_nfw_mass_def(g, 1e13, 5.0, "200c", "500c")
    c_in = convert_nfw_mass_def(g, 1e13, 5.0, "vir", "500c")
    c_phys = convert_nfw_mass_def(g, 1e13, 5.0, "200c", "200m", comoving_radius=False)
    c_mm = convert_nfw_mass_def(g, 1e13, 5.0, "200c", "200m", use_cb=False)
    for obj in (conv, c_same, c_out, c_in, c_phys, c_mm):
        _ = float(_consume(obj))
    assert tc == 5  # conv & c_same share one trace; each static aux change retraces once


# --- 6. convert_nfw_mass_def broadcasting, identity & errors ---
def test_convert_nfw_mass_def_broadcasting_identity_and_errors(synthetic_grid: CosmologyGrid) -> None:
    g = synthetic_grid
    nz, nm = g.Nz, 4
    cases = (
        (1e13, 5.0, (nz,)),
        (1e13, jnp.linspace(3.0, 7.0, nz), (nz,)),
        (jnp.geomspace(1e12, 1e14, nz), jnp.linspace(3.0, 7.0, nz), (nz,)),
        (jnp.geomspace(1e12, 1e14, nm), 5.0, (nm, nz)),
        (jnp.geomspace(1e12, 1e14, nm), jnp.full((nm, nz), 5.0), (nm, nz)),
        (jnp.full((nm, nz), 1e13), jnp.full((nm, nz), 5.0), (nm, nz)),
    )
    for m_in, c_in, exp_shape in cases:
        res = convert_nfw_mass_def(g, m_in, c_in, "200c", "200m")
        for arr in (res.M, res.R, res.c, res.r_s):
            assert arr.shape == exp_shape and arr.dtype == jnp.float64

    # Short-circuit identity (md_in == md_out)
    m_vec = jnp.geomspace(1e12, 1e14, nm)
    ident = convert_nfw_mass_def(g, m_vec, 6.0, "200.0m", parse_mass_def("200m"))
    assert ident.mass_def_in == ident.mass_def_out == "200m"
    np.testing.assert_allclose(ident.M, jnp.broadcast_to(m_vec[:, None], (nm, nz)), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(ident.c, 6.0, rtol=0.0, atol=0.0)
    r_exp = halo_radius(g, "200m", Mh=m_vec)
    np.testing.assert_allclose(ident.R, r_exp, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(ident.r_s, r_exp / 6.0, rtol=1e-14, atol=0.0)

    # Validation error paths
    bad_shapes = (
        (jnp.ones((3,)), jnp.ones((4,))),
        (1e13, jnp.ones((nz + 1,))),
        (jnp.ones((nm,)), jnp.ones((nm + 1, nz))),
        (jnp.ones((nm, nz)), jnp.ones((nm, nz + 1))),
        (jnp.ones((nm, nz)), 5.0),
        (jnp.ones((2, 2, nz)), jnp.ones((2, 2, nz))),
    )
    for m_bad, c_bad in bad_shapes:
        with pytest.raises(ValueError):
            convert_nfw_mass_def(g, m_bad, c_bad, "200c", "200m")
    with pytest.raises(TypeError, match="comoving_radius"):
        convert_nfw_mass_def(g, 1e13, 5.0, "200c", "200m", comoving_radius=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_cb"):
        convert_nfw_mass_def(g, 1e13, 5.0, "200c", "200m", use_cb=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        convert_nfw_mass_def(g, 1e13, 5.0, "200M", "200m")
    with pytest.raises(ValueError):
        convert_nfw_mass_def(g, 1e13, 5.0, "200c", "bad")
    with pytest.raises(ValueError, match="flat Lambda-CDM"):
        convert_nfw_mass_def(g.with_overrides(Ok0=0.01), 1e13, 5.0, "200c", "vir")


# --- 7. HaloStructure mass_def consistency & 6-tuple pytree ---
def test_halo_structure_mass_def_consistency_and_pytree(synthetic_grid: CosmologyGrid) -> None:
    z = jnp.zeros((synthetic_grid.NMh, synthetic_grid.Nz), dtype=jnp.float64)
    arrs = (z, z, z, z, z)
    assert (s_def := HaloStructure(*arrs)).mass_def == "200m"
    assert (s_def.delta_h, s_def.delta_wrt) == (200.0, "mean")

    s_500 = HaloStructure(*arrs, mass_def="500c")
    assert (s_500.mass_def, s_500.delta_h, s_500.delta_wrt) == ("500c", 500.0, "crit")
    s_vir = HaloStructure(*arrs, mass_def="vir")
    assert (s_vir.mass_def, s_vir.delta_h, s_vir.delta_wrt) == ("vir", None, "crit")
    assert HaloStructure(*arrs, delta_h=500.0, delta_wrt="crit").mass_def == "500c"
    assert HaloStructure(*arrs, delta_h=200.0).mass_def == "200m"
    assert HaloStructure(*arrs, delta_wrt="crit").mass_def == "200c"
    assert HaloStructure(*arrs, mass_def="200.0m", delta_h=200.0, delta_wrt="mean").mass_def == "200m"
    assert HaloStructure(*arrs, mass_def="vir", delta_wrt="crit").mass_def == "vir"

    for bad_kw in (
        {"mass_def": "vir", "delta_h": 200.0},
        {"mass_def": "vir", "delta_wrt": "mean"},
        {"mass_def": "200m", "delta_h": 500.0},
        {"mass_def": "200m", "delta_wrt": "crit"},
    ):
        with pytest.raises(ValueError):
            HaloStructure(*arrs, **bad_kw)  # type: ignore[arg-type]

    leaves, treedef = jax.tree_util.tree_flatten(s_vir)
    cls_nd, aux = treedef.node_data()
    assert len(leaves) == 5 and cls_nd is HaloStructure
    assert len(aux) == 6 and aux == (None, "crit", False, "canonical", True, "vir")
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert (rebuilt.mass_def, rebuilt.delta_h, rebuilt.delta_wrt) == ("vir", None, "crit")


# --- 8. compute_halo_structure, tinker10_bias & legacy_dopplercib ---
def test_compute_halo_structure_mass_def_and_bias_contracts(synthetic_grid: CosmologyGrid) -> None:
    g = synthetic_grid
    for md, exp_dh, exp_dw in (
        ("200m", 200.0, "mean"), ("200c", 200.0, "crit"), ("500c", 500.0, "crit"),
        ("vir", None, "crit"), ("200.5c", 200.5, "crit"),
    ):
        st = compute_halo_structure(g, mass_def=md)
        assert (st.mass_def, st.delta_h, st.delta_wrt) == (md, exp_dh, exp_dw)
        for arr in (st.r_delta, st.c, st.r_s, st.nu, st.b_h):
            assert arr.shape == (g.NMh, g.Nz) and arr.dtype == jnp.float64

    with pytest.raises(ValueError, match="not both"):
        compute_halo_structure(g, mass_def="200m", delta_h=200.0)
    with pytest.raises(ValueError, match="not both"):
        compute_halo_structure(g, mass_def="200c", delta_wrt="crit")

    # tinker10_bias: array delta_h support, bool rejection & traced bad-delta guard
    nu, dh_vec = jnp.full((3, g.Nz), 1.5, dtype=jnp.float64), jnp.linspace(200.0, 500.0, g.Nz)
    b_arr = tinker10_bias(nu, delta_h=dh_vec, delta_wrt="crit", Om_z=g.Ocb_z)
    assert b_arr.shape == (3, g.Nz) and b_arr.dtype == jnp.float64
    for bad_b in (True, np.bool_(True), jnp.array(True), jnp.array([True, True])):
        with pytest.raises(TypeError, match="bool"):
            tinker10_bias(nu, delta_h=bad_b)
    b_tr = jax.jit(lambda d: tinker10_bias(jnp.array([1.5, 1.5, 1.5]), delta_h=d))(jnp.array([200.0, 0.0, -5.0]))
    assert bool(jnp.isfinite(b_tr[0])) and bool(jnp.all(jnp.isnan(b_tr[1:])))
    for s_rt in ("0.00001m", "1000000.5c", "200.12345m"):
        assert parse_mass_def(parse_mass_def(s_rt).name).delta == parse_mass_def(s_rt).delta
    st0 = compute_halo_structure(g, mass_def="200m")
    with pytest.raises(ValueError, match="does not support mass_def='vir'"):
        HaloStructure(st0.r_delta, st0.c, st0.r_s, st0.nu, st0.b_h, mass_def="vir", halo_convention="legacy_dopplercib")

    # legacy_dopplercib rejects "vir" and preserves warning & parity on "200m" / "500c"
    with pytest.raises(ValueError, match="does not support mass_def='vir'"):
        compute_halo_structure(g, mass_def="vir", halo_convention="legacy_dopplercib")
    for md, dh, dw in (("200m", 200.0, "mean"), ("500c", 500.0, "crit")):
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            st_md = compute_halo_structure(g, mass_def=md, halo_convention="legacy_dopplercib")
        with pytest.warns(UserWarning, match="legacy_dopplercib"):
            st_dh = compute_halo_structure(g, delta_h=dh, delta_wrt=dw, halo_convention="legacy_dopplercib")
        assert st_md.mass_def == st_dh.mass_def == md
        for a, b in zip(jax.tree_util.tree_leaves(st_md), jax.tree_util.tree_leaves(st_dh)):
            np.testing.assert_array_equal(a, b)


# --- 9. HaloModel mass_def wiring & config round-trip ---
def test_halo_model_mass_def_wiring_and_config_roundtrip(
    synthetic_grid: CosmologyGrid, camb_grid_mnu: CosmologyGrid, tmp_path: Path
) -> None:
    g = synthetic_grid
    survey = _make_survey(g)
    assert HaloModel(g, _ELL, galaxy_surveys=survey, include_magnification=False).mass_def == "200m"
    for md in ("200c", "500c", "vir"):
        with pytest.warns(UserWarning, match="hmf_grid"):
            m = HaloModel(g, _ELL, galaxy_surveys=survey, include_magnification=False, mass_def=md)
        assert m.mass_def == md and m.structure.mass_def == md

    st_wrong = compute_halo_structure(g, mass_def="500c")
    with pytest.raises(ValueError, match="structure.mass_def"):
        HaloModel(g, _ELL, galaxy_surveys=survey, include_magnification=False, mass_def="200m", structure=st_wrong)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m_vir = HaloModel(g, _ELL, galaxy_surveys=survey, include_magnification=False, mass_def="vir")
        m_ell, m_cosmo = m_vir.with_ell(_ELL_ALT), m_vir.with_cosmology(g.with_overrides(pk_cb_grid=g.pk_cb_grid * 1.02))
        m_src = HaloModel(camb_grid_mnu, _ELL, include_cmb_lensing=True, mass_def="500c")
    assert m_ell.mass_def == m_ell.structure.mass_def == m_cosmo.mass_def == m_cosmo.structure.mass_def == "vir"
    assert m_src.to_config()["options"]["mass_def"] == "500c"
    for ext in (".yaml", ".json"):
        p = m_src.save_config(tmp_path / f"model_500c{ext}", include_ell=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            m_rt = HaloModel.load_config(p, cosmology=camb_grid_mnu)
        assert m_rt.mass_def == "500c" and m_rt.structure.mass_def == "500c"

    # v1 backwards-compat config omitting options.mass_def defaults to "200m"
    v1_cfg = json.loads(json.dumps(m_src.to_config(include_ell=True)))
    del v1_cfg["options"]["mass_def"]
    m_v1 = HaloModel.from_config(v1_cfg, cosmology=camb_grid_mnu)
    assert m_v1.mass_def == "200m" and m_v1.structure.mass_def == "200m"


# --- 10. jax.jit, jax.vmap & jax.eval_shape stability ---
def test_jit_vmap_and_eval_shape_stability(synthetic_grid: CosmologyGrid) -> None:
    g = synthetic_grid
    om, c_in, alpha = jnp.linspace(0.25, 0.95, 5), jnp.linspace(0.1, 15.0, 5), jnp.array(2.5)
    np.testing.assert_allclose(_JIT_BN(om, Ok0=0.0), bryan_norman_delta_vir(om), rtol=1e-14)
    np.testing.assert_allclose(_VMAP_BN(om), bryan_norman_delta_vir(om), rtol=1e-14)
    np.testing.assert_allclose(_JIT_MC(c_in), nfw_enclosed_mass_factor(c_in), rtol=1e-14)
    np.testing.assert_allclose(_VMAP_MC(c_in), nfw_enclosed_mass_factor(c_in), rtol=1e-14)
    np.testing.assert_allclose(_JIT_CONV_C(c_in, alpha), convert_nfw_concentration(c_in, alpha), rtol=1e-14)
    np.testing.assert_allclose(_VMAP_CONV_C(c_in, alpha), convert_nfw_concentration(c_in, alpha), rtol=1e-14)

    m_vec = jnp.array([1e12, 1e14])
    np.testing.assert_allclose(_JIT_HRAD(g, "vir", Mh=m_vec), halo_radius(g, "vir", Mh=m_vec), rtol=1e-14)
    c_eager = convert_nfw_mass_def(g, m_vec, 5.0, "200c", "vir")
    c_jit = _JIT_CONV_MD(g, m_vec, 5.0, "200c", "vir")
    for a, b in zip(jax.tree_util.tree_leaves(c_eager), jax.tree_util.tree_leaves(c_jit)):
        np.testing.assert_allclose(a, b, rtol=1e-14)
    st_eager = compute_halo_structure(g, mass_def="vir")
    st_jit = _JIT_CHS(g, mass_def="vir")
    for a, b in zip(jax.tree_util.tree_leaves(st_eager), jax.tree_util.tree_leaves(st_jit)):
        np.testing.assert_allclose(a, b, rtol=1e-14)

    # jax.eval_shape abstract checks
    assert jax.eval_shape(lambda gr: halo_radius(gr, "500c", Mh=m_vec), g).shape == (2, g.Nz)
    assert jax.eval_shape(lambda gr: convert_nfw_mass_def(gr, m_vec, 5.0, "200c", "vir"), g).M.shape == (2, g.Nz)
    assert jax.eval_shape(lambda gr: compute_halo_structure(gr, mass_def="vir"), g).r_delta.shape == (g.NMh, g.Nz)

    # Batched CosmologyGrid vmap
    scales = np.array([0.95, 1.0, 1.05])
    batched = _batch_grids(g, scales)
    rh_vm = _VMAP_HRAD(batched, m_vec)
    cm_vm = _VMAP_CONV_MD(batched, m_vec, 5.0)
    st_vm = _VMAP_CHS_VIR(batched)
    assert rh_vm.shape == (3, 2, g.Nz) and cm_vm.M.shape == (3, 2, g.Nz) and st_vm.r_delta.shape == (3, g.NMh, g.Nz)
    for i in range(3):
        gi = jax.tree_util.tree_map(lambda x: x[i], batched)
        np.testing.assert_allclose(rh_vm[i], halo_radius(gi, "500c", Mh=m_vec), rtol=1e-13)
        np.testing.assert_allclose(cm_vm.M[i], convert_nfw_mass_def(gi, m_vec, 5.0, "200c", "vir").M, rtol=1e-13)
        np.testing.assert_allclose(st_vm.c[i], compute_halo_structure(gi, mass_def="vir").c, rtol=1e-13)


# --- 11. Purity & little-h basis dtype/shape consistency ---
def test_purity_and_little_h_basis_contracts(
    synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid
) -> None:
    g, gh = synthetic_grid, synthetic_grid_h
    m_h = jnp.array([1e12, 1e14], dtype=jnp.float64)
    m_snap = np.asarray(m_h).copy()
    conv_no_h = convert_nfw_mass_def(g, m_h, 5.0, "200c", "vir")
    conv_h = convert_nfw_mass_def(gh, m_h * gh.h, 5.0, "200c", "vir")
    np.testing.assert_array_equal(np.asarray(m_h), m_snap)
    assert conv_h.c.dtype == jnp.float64 and conv_h.c.shape == conv_no_h.c.shape
    np.testing.assert_allclose(conv_h.c, conv_no_h.c, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(conv_h.R / conv_no_h.R, gh.h, rtol=1e-13, atol=0.0)
