"""Software unit tests for Milestone 5, Unit 2: ``galCIB.inference``."""

import ast
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galCIB
from galCIB import (
    DEFAULT_RCOND, DEFAULT_SYM_RTOL, VALID_JAC_MODES, VALID_PRECONDITIONERS,
    CholeskyCovariance, FisherDiagnostics, FisherResult, HaloModel,
    apply_bandpower_window, bandpower_slices, fisher_diagnostics,
    fisher_from_model, fisher_matrix, gaussian_loglike, inference as inf_mod,
    prepare_covariance, probe_scales_vector, project_bandpowers, whiten,
)
from galCIB.cosmology.grid import CosmologyGrid
from galCIB.physics.cib.sed import BandpassSet
from galCIB.tracers.surveys import GalaxySurvey

_INFERENCE_EXPORTS = (
    "DEFAULT_RCOND", "DEFAULT_SYM_RTOL", "VALID_JAC_MODES", "VALID_PRECONDITIONERS",
    "CholeskyCovariance", "FisherDiagnostics", "FisherResult",
    "apply_bandpower_window", "bandpower_slices", "fisher_diagnostics",
    "fisher_from_model", "fisher_matrix", "gaussian_loglike",
    "prepare_covariance", "probe_scales_vector", "project_bandpowers", "whiten",
)
_INFERENCE_PATH = Path(inf_mod.__file__).resolve()


def _linear_model(theta: jax.Array) -> jax.Array:
    return jnp.array([
        2.0 * theta[0] + 0.5 * theta[1], -theta[0] + 3.0 * theta[1] + 0.25 * theta[2],
        0.5 * theta[1] + 1.5 * theta[2], theta[0] - theta[2] + 0.1 * theta[0] ** 2,
    ])


# Module-level JAX transforms (avoid redundant recompilations inside tests)
_JIT_APPLY_WIN = jax.jit(apply_bandpower_window)
_VMAP_APPLY_WIN = jax.jit(jax.vmap(apply_bandpower_window, in_axes=(0, None)))
_JIT_PROJ_DENSE = jax.jit(lambda v, w: project_bandpowers(v, None, w))
_JIT_PREP = jax.jit(prepare_covariance)
_VMAP_PREP = jax.jit(jax.vmap(prepare_covariance))
_JIT_WHITEN = jax.jit(whiten)
_VMAP_WHITEN = jax.jit(jax.vmap(whiten, in_axes=(0, 0)))
_JIT_LOGLIKE = jax.jit(lambda m, d, c: gaussian_loglike(m, d, c, include_norm=True))
_VMAP_LOGLIKE = jax.jit(jax.vmap(lambda m, d, c: gaussian_loglike(m, d, c, include_norm=True)))
_JIT_FISHER_FWD = jax.jit(lambda th, c: fisher_matrix(_linear_model, th, c, jac_mode="fwd"))
_VMAP_FISHER = jax.jit(jax.vmap(lambda th, c: fisher_matrix(_linear_model, th, c, jac_mode="fwd")))
_VMAP_FISHER_PP = jax.jit(
    jax.vmap(lambda th, c, pp: fisher_matrix(_linear_model, th, c, prior_precision=pp), in_axes=(None, None, 0))
)
_JIT_DIAG_RES = jax.jit(fisher_diagnostics)
_VMAP_DIAG_RES = jax.jit(jax.vmap(fisher_diagnostics))
_JIT_DIAG_RAW = jax.jit(lambda f: fisher_diagnostics(f))
_VMAP_DIAG_RAW = jax.jit(jax.vmap(lambda f: fisher_diagnostics(f)))


def _make_spd(scales: tuple[float, ...] = (1e-3, 1.0, 1e1)) -> np.ndarray:
    d = np.array(scales, dtype=np.float64)
    return (d[:, None] * (np.eye(len(d)) + 0.25 * (np.ones((len(d), len(d))) - np.eye(len(d))))) * d[None, :]


def _make_tiny_model(grid: CosmologyGrid, bp: BandpassSet) -> HaloModel:
    z = np.asarray(grid.z, dtype=np.float64)
    survey = GalaxySurvey.from_grid(
        grid, pz=np.exp(-0.5 * ((z - 0.9) / 0.25) ** 2), mag_alpha=np.full_like(z, 1.2), name="b1"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return HaloModel(
            grid, np.array([100.0, 500.0, 1500.0]), galaxy_surveys=survey, cib_sed_provider=bp,
            matter_model="halo_model", include_cmb_lensing=False, cib_ncen_ir="Zheng05", cib_Nm_sub=11,
        )


def test_exports_imports_jax_safety_and_portability() -> None:
    """Public __all__ exports, 100% relative imports, stable JAX APIs, zero hardcoded paths."""
    for name in _INFERENCE_EXPORTS:
        assert name in galCIB.__all__, f"{name} missing from galCIB.__all__"
        assert getattr(galCIB, name) is getattr(inf_mod, name), f"{name} export mismatch"
    assert VALID_PRECONDITIONERS == ("diag", "none") and VALID_JAC_MODES == ("fwd", "rev")
    assert DEFAULT_SYM_RTOL > 0.0 and DEFAULT_RCOND > 0.0

    src = _INFERENCE_PATH.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert node.level > 0 or not mod.startswith("galCIB"), f"Non-relative import: {mod}"
            assert not mod.startswith(("jax._src", "jax.experimental", "jax.extend")), f"Private JAX: {mod}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("galCIB"), f"Absolute import: {alias.name}"
                assert not alias.name.startswith(("jax._src", "jax.experimental", "jax.extend")), f"Private JAX: {alias.name}"
    for token in ("/global/", "/pscratch/", "/Users/", "/home/"):
        assert token not in src, f"Hardcoded path token {token!r} found in inference.py"


def test_apply_bandpower_window_modes_and_errors() -> None:
    """apply_bandpower_window shared/per-channel shapes, float64 dtype, jit/vmap, errors."""
    rng = np.random.default_rng(0)
    cl_1d, cl_2d, cl_3d = rng.normal(size=(5,)), rng.normal(size=(3, 5)), rng.normal(size=(2, 3, 5))
    w_2d = rng.uniform(0.5, 2.0, size=(2, 5))  # deliberately non-unit row sums
    w_3d, w_4d = rng.uniform(0.1, 1.5, size=(3, 2, 5)), rng.uniform(0.1, 1.5, size=(2, 3, 2, 5))
    cl_copy = cl_2d.copy()

    out_1d, out_2d = apply_bandpower_window(cl_1d, w_2d), apply_bandpower_window(cl_2d, w_2d)
    out_3d_sh, out_3d_ch, out_4d_ch = apply_bandpower_window(cl_3d, w_2d), apply_bandpower_window(cl_2d, w_3d), apply_bandpower_window(cl_3d, w_4d)
    assert out_1d.shape == (2,) and out_1d.dtype == jnp.float64 and out_2d.shape == (3, 2) and out_2d.dtype == jnp.float64
    assert out_3d_sh.shape == (2, 3, 2) and out_3d_ch.shape == (3, 2) and out_4d_ch.shape == (2, 3, 2)
    np.testing.assert_allclose(out_1d, w_2d @ cl_1d, rtol=1e-14)
    np.testing.assert_allclose(out_2d, cl_2d @ w_2d.T, rtol=1e-14)
    np.testing.assert_allclose(out_3d_ch, np.einsum("cbl,cl->cb", w_3d, cl_2d), rtol=1e-14)
    np.testing.assert_allclose(out_4d_ch, np.einsum("ncbl,ncl->ncb", w_4d, cl_3d), rtol=1e-14)
    np.testing.assert_allclose(_JIT_APPLY_WIN(cl_2d, w_2d), out_2d, rtol=1e-14)
    np.testing.assert_allclose(_VMAP_APPLY_WIN(cl_3d, w_2d), out_3d_sh, rtol=1e-14)
    np.testing.assert_array_equal(cl_2d, cl_copy)

    for exc, args in (
        (TypeError, (np.ones(5, dtype=bool), w_2d)), (TypeError, (cl_1d, np.ones((2, 5), dtype=complex))),
        (ValueError, (np.array(1.0), w_2d)), (ValueError, (cl_1d, np.ones((5,)))),
        (ValueError, (cl_1d, np.ones((0, 5)))), (ValueError, (cl_1d, np.ones((2, 4)))),
        (ValueError, (cl_1d, np.full((2, 5), np.nan))), (ValueError, (cl_2d, np.ones((2, 2, 5)))),
    ):
        with pytest.raises(exc):
            apply_bandpower_window(*args)


def test_bandpower_slices_and_project_bandpowers_modes() -> None:
    """All 4 mapping window modes (shared 2D, per-ch 3D, block 2D, seq) + dense 2D matrix."""
    rng, n_ell = np.random.default_rng(1), 4
    slices = {("b1", "b1"): slice(0, 4), ("cib", "cib"): slice(4, 12), ("b1", "cib"): slice(12, 24), ("b1", "kappa"): slice(24, 32)}
    w_sh, w_3d, w_blk = rng.uniform(0.2, 1.0, size=(2, n_ell)), rng.uniform(0.2, 1.0, size=(2, 3, n_ell)), rng.uniform(0.2, 1.0, size=(5, 12))
    w_seq = [rng.uniform(0.2, 1.0, size=(1, n_ell)), rng.uniform(0.2, 1.0, size=(3, n_ell))]
    windows = {("b1", "b1"): w_sh, ("cib", "cib"): w_3d, ("b1", "cib"): w_blk, ("b1", "kappa"): w_seq}

    bp_sl = bandpower_slices(slices, windows, n_ell)
    assert bp_sl == {("b1", "b1"): slice(0, 2), ("cib", "cib"): slice(2, 8), ("b1", "cib"): slice(8, 13), ("b1", "kappa"): slice(13, 17)}
    vec = rng.normal(size=(32,))
    out = project_bandpowers(vec, slices, windows, n_ell)
    assert out.shape == (17,) and out.dtype == jnp.float64
    np.testing.assert_allclose(out[bp_sl[("b1", "b1")]], w_sh @ vec[:4], rtol=1e-14)
    np.testing.assert_allclose(out[bp_sl[("cib", "cib")]], np.einsum("cbl,cl->cb", w_3d, vec[4:12].reshape(2, 4)).ravel(), rtol=1e-14)
    np.testing.assert_allclose(out[bp_sl[("b1", "cib")]], w_blk @ vec[12:24], rtol=1e-14)
    np.testing.assert_allclose(out[bp_sl[("b1", "kappa")]], np.concatenate([w_seq[0] @ vec[24:28], w_seq[1] @ vec[28:32]]), rtol=1e-14)

    w_dense = rng.normal(size=(6, 32))
    out_d = project_bandpowers(vec, None, w_dense)
    assert out_d.shape == (6,) and out_d.dtype == jnp.float64
    np.testing.assert_allclose(out_d, w_dense @ vec, rtol=1e-14)
    np.testing.assert_allclose(_JIT_PROJ_DENSE(vec, w_dense), out_d, rtol=1e-14)


def test_bandpower_error_paths() -> None:
    """Key mismatches, bad slices, wrong shapes, non-finite windows, bool dtypes, missing args."""
    sl, w_ok, vec = {("a", "a"): slice(0, 8), ("b", "b"): slice(8, 12)}, {("a", "a"): np.ones((2, 4)), ("b", "b"): np.ones((1, 4))}, np.ones((12,))
    with pytest.raises(KeyError, match="missing"):
        bandpower_slices(sl, {("a", "a"): np.ones((2, 4))}, 4)
    with pytest.raises(KeyError, match="extra"):
        project_bandpowers(vec, sl, {**w_ok, ("c", "c"): np.ones((1, 4))}, 4)
    for args in ((vec, None, w_ok, 4), (vec, sl, w_ok, None)):
        with pytest.raises(ValueError, match="required"):
            project_bandpowers(*args)
    for bad_sl in ({}, {("a", "a"): slice(1, 8)}, {("a", "a"): slice(0, 8, 2)}, {("a", "a"): slice(4, 4)}, {("a", "a"): slice(None, 8)}, {("a", "a"): slice(0, 6), ("b", "b"): slice(8, 12)}):
        with pytest.raises(ValueError):
            bandpower_slices(bad_sl, {k: np.ones((1, 4)) for k in bad_sl}, 4)
    for bad_w in (
        {("a", "a"): np.ones((2, 3)), ("b", "b"): np.ones((1, 4))}, {("a", "a"): np.ones((0, 4)), ("b", "b"): np.ones((1, 4))},
        {("a", "a"): np.ones((3, 2, 4)), ("b", "b"): np.ones((1, 4))}, {("a", "a"): [np.ones((2, 4))], ("b", "b"): np.ones((1, 4))},
        {("a", "a"): [np.ones((2, 3)), np.ones((1, 4))], ("b", "b"): np.ones((1, 4))}, {("a", "a"): np.ones((1, 1, 1, 4)), ("b", "b"): np.ones((1, 4))},
        {("a", "a"): np.full((2, 4), np.inf), ("b", "b"): np.ones((1, 4))}, {("a", "a"): [np.full((1, 4), np.nan), np.ones((1, 4))], ("b", "b"): np.ones((1, 4))},
    ):
        with pytest.raises(ValueError):
            bandpower_slices(sl, bad_w, 4)
    for exc, fn in (
        (TypeError, lambda: bandpower_slices({("a", "a"): (0, 4)}, {("a", "a"): np.ones((1, 4))}, 4)),
        (TypeError, lambda: bandpower_slices(sl, np.ones((2, 4)), 4)),
        (ValueError, lambda: bandpower_slices({("a", "a"): slice(0, 6)}, {("a", "a"): np.ones((2, 4))}, 4)),
        (TypeError, lambda: project_bandpowers(vec, None, np.ones((2, 12), dtype=bool))),
        (ValueError, lambda: project_bandpowers(vec, None, np.ones((2, 10)))),
        (ValueError, lambda: project_bandpowers(np.ones((2, 6)), None, np.ones((2, 6)))),
        (ValueError, lambda: project_bandpowers(np.ones((10,)), sl, w_ok, 4)),
        (TypeError, lambda: bandpower_slices(sl, w_ok, True)), (ValueError, lambda: bandpower_slices(sl, w_ok, 0)),
    ):
        with pytest.raises(exc):
            fn()


def test_probe_scales_vector_contract_and_errors() -> None:
    """probe_scales_vector builds exact float64 positive scale vector and rejects bad inputs."""
    sl = {("g", "g"): slice(0, 2), ("g", "I"): slice(2, 5), ("I", "I"): slice(5, 7)}
    sc = {("g", "g"): 1e-7, ("g", "I"): np.sqrt(1e-5), ("I", "I"): 1e2}
    vec = probe_scales_vector(sl, sc)
    assert vec.shape == (7,) and vec.dtype == jnp.float64
    np.testing.assert_allclose(vec, [1e-7, 1e-7, np.sqrt(1e-5), np.sqrt(1e-5), np.sqrt(1e-5), 1e2, 1e2], rtol=1e-15)
    for exc, fn in (
        (KeyError, lambda: probe_scales_vector(sl, {("g", "g"): 1.0})), (TypeError, lambda: probe_scales_vector(sl, [1.0, 1.0, 1.0])),
        (ValueError, lambda: probe_scales_vector(sl, {**sc, ("g", "g"): 0.0})), (ValueError, lambda: probe_scales_vector(sl, {**sc, ("g", "g"): -1.0})),
        (ValueError, lambda: probe_scales_vector(sl, {**sc, ("g", "g"): float("nan")})), (ValueError, lambda: probe_scales_vector(sl, {**sc, ("g", "g"): float("inf")})),
        (TypeError, lambda: probe_scales_vector(sl, {**sc, ("g", "g"): True})),
    ):
        with pytest.raises(exc):
            fn()


def test_prepare_covariance_modes_pytree_and_errors() -> None:
    """precondition='diag'/'none'/custom scales, log_norm, pytree round-trip, concrete errors."""
    cov = _make_spd((1e-7, 1e-2, 1e2))
    cov_orig = cov.copy()
    c_diag = prepare_covariance(cov, precondition="diag")
    c_none = prepare_covariance(cov, precondition="none")
    c_cust = prepare_covariance(cov, scales=np.array([1e-6, 1e-1, 1e1], dtype=np.float64))
    assert (c_diag.preconditioner, c_none.preconditioner, c_cust.preconditioner) == ("diag", "none", "custom")
    np.testing.assert_array_equal(cov, cov_orig)

    sign, exact_ld = np.linalg.slogdet(cov)
    assert sign > 0
    for c in (c_diag, c_none, c_cust):
        assert c.L_tilde.dtype == jnp.float64 and c.scales.dtype == jnp.float64
        np.testing.assert_allclose(np.triu(c.L_tilde, k=1), 0.0, atol=0.0)
        recon = (c.scales[:, None] * (np.asarray(c.L_tilde) @ np.asarray(c.L_tilde).T)) * c.scales[None, :]
        np.testing.assert_allclose(recon, cov, rtol=1e-12)
        np.testing.assert_allclose(c.log_det, exact_ld, rtol=1e-12)
        np.testing.assert_allclose(c.log_norm, -0.5 * (exact_ld + 3 * np.log(2.0 * np.pi)), rtol=1e-12)

    leaves, td = jax.tree_util.tree_flatten(c_cust)
    rt = jax.tree_util.tree_unflatten(td, leaves)
    assert isinstance(rt, CholeskyCovariance) and rt.n_data == 3 and rt.preconditioner == "custom"
    np.testing.assert_array_equal(rt.L_tilde, c_cust.L_tilde)
    np.testing.assert_array_equal(rt.scales, c_cust.scales)

    asym = cov.copy()
    asym[0, 1] *= 1.5
    for exc, c_in, kw in (
        (ValueError, cov, {"precondition": "bad"}), (ValueError, cov, {"sym_rtol": -1e-9}), (TypeError, cov, {"sym_rtol": True}),
        (ValueError, np.ones((2, 3)), {}), (ValueError, np.ones((0, 0)), {}), (TypeError, np.eye(2, dtype=bool), {}),
        (TypeError, np.eye(2, dtype=complex), {}), (ValueError, np.array([[1.0, np.nan], [np.nan, 1.0]]), {}),
        (ValueError, np.array([[0.0, 0.0], [0.0, 1.0]]), {}), (ValueError, np.array([[-1.0, 0.0], [0.0, 1.0]]), {}),
        (ValueError, asym, {}), (ValueError, np.array([[1.0, 2.0], [2.0, 1.0]]), {}),
        (ValueError, np.eye(2), {"scales": np.ones((3,))}), (ValueError, np.eye(2), {"scales": np.array([1.0, 0.0])}),
        (ValueError, np.eye(2), {"scales": np.array([1.0, np.nan])}), (TypeError, np.eye(2), {"scales": np.array([True, True])}),
    ):
        with pytest.raises(exc):
            prepare_covariance(c_in, **kw)


def test_whiten_and_gaussian_loglike_contracts_and_errors() -> None:
    """whiten (1D/2D) and gaussian_loglike (include_norm True/False, raw/Cholesky) + errors."""
    cov = _make_spd((1e-2, 1.0, 1e1))
    chol = prepare_covariance(cov)
    m, d = np.array([0.02, 1.5, -5.0]), np.array([0.01, 1.1, -3.5])
    jmat, r = np.column_stack([m, d]), m - d
    y1, y2 = whiten(r, chol), whiten(jmat, chol)
    assert y1.shape == (3,) and y1.dtype == jnp.float64 and y2.shape == (3, 2)
    np.testing.assert_allclose(y1, whiten(r, cov), rtol=1e-13)
    chi2_ref = float(r @ np.linalg.solve(cov, r))
    np.testing.assert_allclose(jnp.dot(y1, y1), chi2_ref, rtol=1e-12)
    np.testing.assert_allclose(y2.T @ y2, jmat.T @ np.linalg.solve(cov, jmat), rtol=1e-12)

    ll_yes, ll_no = gaussian_loglike(m, d, chol, include_norm=True), gaussian_loglike(m, d, chol, include_norm=False)
    assert ll_yes.shape == () and ll_yes.dtype == jnp.float64
    np.testing.assert_allclose(ll_no, -0.5 * chi2_ref, rtol=1e-12)
    np.testing.assert_allclose(ll_yes - ll_no, chol.log_norm, rtol=1e-12)
    np.testing.assert_allclose(ll_yes, gaussian_loglike(m, d, cov, include_norm=True), rtol=1e-12)
    for exc, fn in (
        (ValueError, lambda: whiten(np.ones((2,)), chol)), (ValueError, lambda: whiten(np.ones((3, 2, 1)), chol)),
        (TypeError, lambda: whiten(np.ones((3,), dtype=bool), chol)), (TypeError, lambda: gaussian_loglike(m, d, chol, include_norm=1)),
        (TypeError, lambda: gaussian_loglike(m, d, chol, include_norm=jnp.array(True))),
        (ValueError, lambda: gaussian_loglike(m[:2], d, chol)), (ValueError, lambda: gaussian_loglike(m, d[:2], chol)),
    ):
        with pytest.raises(exc):
            fn()


def test_covariance_jit_vmap_eval_shape_and_traced_nan() -> None:
    """jit/vmap/eval_shape stability and NaN isolation on traced invalid covs/vectors."""
    good = _make_spd((1e-3, 1.0))
    batch_c = jnp.asarray(np.stack([
        good, np.array([[1.0, 2.0], [2.0, 1.0]]), np.array([[1.0, 0.8], [0.1, 1.0]]),
        np.array([[-1.0, 0.0], [0.0, 1.0]]), np.array([[1.0, np.nan], [np.nan, 1.0]]),
    ]))
    batch_m = jnp.asarray(np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [np.nan, 2.0], [1.0, 2.0]]))
    batch_d = jnp.zeros_like(batch_m)

    es_c = jax.eval_shape(_JIT_PREP, jax.ShapeDtypeStruct((2, 2), jnp.float64))
    es_ll = jax.eval_shape(_JIT_LOGLIKE, jax.ShapeDtypeStruct((2,), jnp.float64), jax.ShapeDtypeStruct((2,), jnp.float64), es_c)
    assert es_c.L_tilde.shape == (2, 2) and es_c.L_tilde.dtype == jnp.float64 and es_ll.shape == () and es_ll.dtype == jnp.float64

    c_eager, c_jit = prepare_covariance(good), _JIT_PREP(jnp.asarray(good))
    np.testing.assert_allclose(c_jit.L_tilde, c_eager.L_tilde, rtol=1e-14)
    np.testing.assert_allclose(_JIT_WHITEN(batch_m[0], c_jit), whiten(batch_m[0], c_eager), rtol=1e-14)
    np.testing.assert_allclose(_JIT_LOGLIKE(batch_m[0], batch_d[0], c_jit), gaussian_loglike(batch_m[0], batch_d[0], c_eager), rtol=1e-14)

    vc, vll = _VMAP_PREP(batch_c), _VMAP_LOGLIKE(batch_m, batch_d, batch_c)
    assert bool(jnp.all(jnp.isfinite(vc.L_tilde[0]))) and bool(jnp.all(jnp.isnan(vc.L_tilde[1:])))
    assert bool(jnp.isfinite(vc.log_det[0])) and bool(jnp.all(jnp.isnan(vc.log_det[1:])))
    assert bool(jnp.isfinite(vll[0])) and bool(jnp.all(jnp.isnan(vll[1:])))
    vy = _VMAP_WHITEN(batch_m[jnp.array([0, 3])], jnp.stack([good, good]))
    assert bool(jnp.all(jnp.isfinite(vy[0]))) and bool(jnp.all(jnp.isnan(vy[1])))
    y2 = _JIT_WHITEN(jnp.array([[1.0, np.nan], [2.0, 0.5]]), c_jit)
    assert bool(jnp.all(jnp.isfinite(y2[:, 0]))) and bool(jnp.all(jnp.isnan(y2[:, 1])))


def test_fisher_matrix_modes_priors_pytree_and_errors() -> None:
    """jac_mode fwd/rev, 1D & 2D PSD priors, FisherResult pytree, validation errors."""
    th0, cov = jnp.array([0.5, -0.3, 1.2]), _make_spd((1e-2, 0.5, 1.0, 2.0))
    res_fwd = fisher_matrix(_linear_model, th0, cov, param_names=("a", "b", "c"), jac_mode="fwd")
    res_rev = fisher_matrix(_linear_model, th0, cov, param_names=("a", "b", "c"), jac_mode="rev")
    assert res_fwd.fisher.shape == (3, 3) and res_fwd.fisher.dtype == jnp.float64 and res_fwd.jacobian.shape == (4, 3)
    np.testing.assert_allclose(res_fwd.fisher, res_rev.fisher, rtol=1e-13)
    np.testing.assert_allclose(res_fwd.whitened_jacobian.T @ res_fwd.whitened_jacobian, res_fwd.fisher, rtol=1e-13)
    assert fisher_matrix(_linear_model, th0, cov).param_names == ("p0", "p1", "p2")

    pp1 = np.array([0.0, 4.0, 9.0])
    r1 = fisher_matrix(_linear_model, th0, cov, prior_precision=pp1)
    assert r1.whitened_jacobian.shape == (7, 3)
    np.testing.assert_allclose(r1.fisher, res_fwd.fisher + np.diag(pp1), rtol=1e-13)
    pp2 = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, 0.0], [0.0, 0.0, 0.0]])  # rank-2 PSD
    r2 = fisher_matrix(_linear_model, th0, cov, prior_precision=pp2)
    np.testing.assert_allclose(r2.fisher, res_fwd.fisher + pp2, rtol=1e-13)
    np.testing.assert_allclose(r2.whitened_jacobian.T @ r2.whitened_jacobian, r2.fisher, rtol=1e-13)

    leaves, td = jax.tree_util.tree_flatten(r2)
    rt = jax.tree_util.tree_unflatten(td, leaves)
    assert isinstance(rt, FisherResult) and rt.param_names == r2.param_names
    np.testing.assert_array_equal(rt.fisher, r2.fisher)

    for exc, fn in (
        (TypeError, lambda: fisher_matrix("bad", th0, cov)), (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, jac_mode="hess")),
        (ValueError, lambda: fisher_matrix(_linear_model, np.ones((2, 2)), cov)), (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, param_names=("a", "a", "b"))),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, param_names=("a", "b"))), (ValueError, lambda: fisher_matrix(lambda x: x[:2], th0, cov)),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, prior_precision=np.array([1.0, -1.0, 0.0]))),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, prior_precision=np.ones((2,)))),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, prior_precision=np.ones((2, 2)))),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, prior_precision=np.ones((1, 1, 1)))),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, prior_precision=np.array([[1.0, 0.8, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]]))),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, prior_precision=np.array([[0.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]))),
        (ValueError, lambda: fisher_matrix(_linear_model, th0, cov, prior_precision=np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))),
    ):
        with pytest.raises(exc):
            fn()


def test_fisher_diagnostics_contracts_errors_and_pytree() -> None:
    """FisherDiagnostics full/singular/zero-col cases, summary, pytree, raw-F errors."""
    th0, cov = jnp.array([0.5, -0.3, 1.2]), _make_spd((1e-2, 0.5, 1.0, 2.0))
    res = fisher_matrix(_linear_model, th0, cov, param_names=("a", "b", "c"))
    diag, diag_raw = fisher_diagnostics(res), fisher_diagnostics(res.fisher, param_names=("a", "b", "c"))
    assert not diag.is_singular and int(diag.effective_rank) == 3 and diag.sigma_marg.dtype == jnp.float64
    np.testing.assert_allclose(diag.sigma_marg, diag_raw.sigma_marg, rtol=1e-12)
    np.testing.assert_allclose(diag.param_cov, np.linalg.inv(res.fisher), rtol=1e-12)
    assert bool(jnp.all(diag.degeneracy_factor >= 1.0 - 1e-12))

    w_sing = jnp.array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])  # singular & underdetermined (2 < 3)
    ds = fisher_diagnostics(FisherResult(w_sing.T @ w_sing, w_sing, w_sing, th0, ("x", "y", "z")))
    assert ds.is_singular and int(ds.effective_rank) == 2
    modes = ds.degenerate_modes(tol=1e-3, loading_threshold=0.1)
    assert len(modes) == 1 and modes[0]["mode"] == 2 and {k for k, _ in modes[0]["loadings"]} == {"x", "y"}
    summary = ds.format_summary(tol=1e-3)
    assert "rank=2/3" in summary and "Degenerate modes" in summary and "x" in summary
    assert fisher_diagnostics(np.array([[4.0, 0.0], [0.0, 0.0]])).is_singular
    assert np.isinf(float(fisher_diagnostics(np.array([[4.0, 0.0], [0.0, 0.0]])).sigma_marg[1]))

    leaves, td = jax.tree_util.tree_flatten(diag)
    rt = jax.tree_util.tree_unflatten(td, leaves)
    assert isinstance(rt, FisherDiagnostics) and rt.param_names == ("a", "b", "c") and rt.rcond == diag.rcond
    np.testing.assert_array_equal(rt.param_cov, diag.param_cov)

    for exc, fn in (
        (ValueError, lambda: fisher_diagnostics(res, rcond=-0.1)), (ValueError, lambda: fisher_diagnostics(res, rcond=1.0)),
        (TypeError, lambda: fisher_diagnostics(res, rcond=True)), (ValueError, lambda: ds.degenerate_modes(tol=0.0)),
        (ValueError, lambda: ds.degenerate_modes(loading_threshold=1.5)), (ValueError, lambda: fisher_diagnostics(np.ones((2, 3)))),
        (ValueError, lambda: fisher_diagnostics(np.array([[1.0, 0.8], [0.1, 1.0]]))),
        (ValueError, lambda: fisher_diagnostics(np.array([[-1.0, 0.0], [0.0, 1.0]]))),
        (ValueError, lambda: fisher_diagnostics(np.array([[0.0, 0.5], [0.5, 1.0]]))),
        (ValueError, lambda: fisher_diagnostics(np.array([[1.0, 2.0], [2.0, 1.0]]))),
        (ValueError, lambda: fisher_diagnostics(np.array([[1.0, np.nan], [np.nan, 1.0]]))),
    ):
        with pytest.raises(exc):
            fn()


def test_fisher_jit_vmap_eval_shape_and_traced_nan() -> None:
    """jit/vmap/eval_shape for Fisher & diagnostics + NaN propagation on traced bad inputs."""
    th0, cov = jnp.array([0.5, -0.3, 1.2]), jnp.asarray(_make_spd((1e-2, 0.5, 1.0, 2.0)))
    f_es = jax.eval_shape(_JIT_FISHER_FWD, th0, cov)
    d_es = jax.eval_shape(_JIT_DIAG_RES, f_es)
    assert f_es.fisher.shape == (3, 3) and f_es.fisher.dtype == jnp.float64 and d_es.effective_rank.dtype == jnp.int64

    f_jit, f_vmap = _JIT_FISHER_FWD(th0, cov), _VMAP_FISHER(jnp.stack([th0, th0 + 0.1]), jnp.stack([cov, 2.0 * cov]))
    np.testing.assert_allclose(f_vmap.fisher[0], f_jit.fisher, rtol=1e-13)
    np.testing.assert_allclose(_VMAP_DIAG_RES(f_vmap).sigma_marg[0], _JIT_DIAG_RES(f_jit).sigma_marg, rtol=1e-13)

    f_batch = jnp.asarray(np.stack([
        np.array([[2.0, 0.3], [0.3, 1.0]]), np.array([[1.0, 0.8], [0.1, 1.0]]),
        np.array([[-1.0, 0.0], [0.0, 1.0]]), np.array([[0.0, 0.5], [0.5, 1.0]]),
        np.array([[1.0, 2.0], [2.0, 1.0]]),
    ]))
    db = _VMAP_DIAG_RAW(f_batch)
    assert bool(jnp.all(jnp.isfinite(db.sigma_marg[0]))) and int(db.effective_rank[0]) == 2
    assert bool(jnp.all(jnp.isnan(db.sigma_marg[1:]))) and bool(jnp.all(db.effective_rank[1:] == 0))
    assert _JIT_DIAG_RAW(f_batch[4]).degenerate_modes() == []

    pp_batch = jnp.asarray(np.stack([np.eye(3), np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])]))
    fpb = _VMAP_FISHER_PP(th0, cov, pp_batch)
    assert bool(jnp.all(jnp.isfinite(fpb.fisher[0]))) and bool(jnp.all(jnp.isnan(fpb.fisher[1])))


def test_fisher_from_model_api_contracts(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    """fisher_from_model with/without windows, params override, param_names subset, errors."""
    model = _make_tiny_model(synthetic_grid, planck_bandpasses_512)
    probes = [("b1", "b1"), ("b1", "cib")]
    slices = model.vector_slices(probes)
    n_vec = sum(s.stop - s.start for s in slices.values())
    subset = model.free_params[:2]
    override = {subset[0]: model.defaults()[subset[0]] + 0.05}

    cov_full = jnp.eye(n_vec, dtype=jnp.float64) * 1e-2
    r_sub = fisher_from_model(model, cov_full, params=override, param_names=subset, probes=probes)
    assert isinstance(r_sub, FisherResult) and r_sub.param_names == subset
    assert r_sub.fisher.shape == (2, 2) and r_sub.jacobian.shape == (n_vec, 2)
    np.testing.assert_allclose(r_sub.theta0[0], override[subset[0]], rtol=1e-14)

    win = {("b1", "b1"): np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]), ("b1", "cib"): np.ones((1, 3)) / 3.0}
    bp_n = sum(s.stop - s.start for s in bandpower_slices(slices, win, model.limber_weights.Nell).values())
    r_win = fisher_from_model(model, jnp.eye(bp_n, dtype=jnp.float64) * 1e-2, params=override, param_names=subset, probes=probes, windows=win)
    assert r_win.jacobian.shape == (bp_n, 2) and r_win.fisher.shape == (2, 2) and bool(jnp.all(jnp.isfinite(r_win.fisher)))

    for exc, msg, fn in (
        (TypeError, "HaloModel", lambda: fisher_from_model("not_a_model", cov_full)),
        (TypeError, "Mapping", lambda: fisher_from_model(model, cov_full, params=[1.0, 2.0])),
        (KeyError, "Unknown parameter", lambda: fisher_from_model(model, cov_full, params={"no_such_param": 1.0})),
    ):
        with pytest.raises(exc, match=msg):
            fn()
