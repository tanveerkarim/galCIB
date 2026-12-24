"""Independent physics & numerical tests for Milestone 5 Unit 2 (``inference.py``)."""

import math
import warnings

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np
import numpy.testing as npt
import pytest
import scipy.linalg as spla

from galCIB import HaloModel
from galCIB.halo.structure import compute_halo_structure
from galCIB.inference import (
    CholeskyCovariance, FisherDiagnostics, FisherResult, apply_bandpower_window,
    bandpower_slices, fisher_diagnostics, fisher_from_model, fisher_matrix,
    gaussian_loglike, prepare_covariance, probe_scales_vector, project_bandpowers, whiten,
)
from galCIB.numerics.config import enable_x64
from galCIB.tracers.surveys import GalaxySurvey

enable_x64()

_ELL = jnp.array([30., 70., 120., 190., 280., 400., 560., 760., 1000., 1280., 1580., 1900.])
_BANDS = ("353", "545", "857")
_FULL_PARAMS = ("elg0.log10Mc", "elg0.As", "cib.log10Mpeak", "cib.log10L0", "cib.beta_dust", "cib.T0")
_DEG_PARAMS = _FULL_PARAMS + ("cib.eta_max", "cib.gamma_dust")

_struct_jit = jax.jit(compute_halo_structure, static_argnames=("halo_convention", "use_cb"))
_prep_jit = jax.jit(prepare_covariance, static_argnames=("precondition",))
_ll_jit = jax.jit(gaussian_loglike, static_argnames=("include_norm",))
_proj_dense_jit = jax.jit(lambda v, w: project_bandpowers(v, None, w))

def _tophat_win(n_ell: int, n_bp: int, row_scale: np.ndarray | None = None) -> np.ndarray:
    edges = np.linspace(0, n_ell, n_bp + 1, dtype=int)
    w = np.zeros((n_bp, n_ell), dtype=np.float64)
    for b in range(n_bp):
        w[b, edges[b] : edges[b + 1]] = 1.0 / (edges[b + 1] - edges[b])
    return w if row_scale is None else w * np.asarray(row_scale, dtype=np.float64)[:, None]

def _knox_cov(c_gg, c_gI, c_II, ell_eff, dell, f_sky: float = 0.25) -> np.ndarray:
    """Exact SPD Knox covariance ordered to match ``HaloModel.predict_vector``."""
    n_nu, n_bp = c_gI.shape
    pairs = [(0, 0)] + [(0, 1 + i) for i in range(n_nu)]
    pairs += [(1 + i, 1 + j) for i in range(n_nu) for j in range(i, n_nu)]
    cov = np.zeros((len(pairs) * n_bp, len(pairs) * n_bp), dtype=np.float64)
    for b in range(n_bp):
        m = np.zeros((1 + n_nu, 1 + n_nu), dtype=np.float64)
        m[0, 0], m[0, 1:], m[1:, 0], m[1:, 1:] = c_gg[b], c_gI[:, b], c_gI[:, b], c_II[:, :, b]
        norm = 1.0 / ((2.0 * ell_eff[b] + 1.0) * dell[b] * f_sky)
        for p, (a, c) in enumerate(pairs):
            for q, (d, e) in enumerate(pairs):
                cov[p * n_bp + b, q * n_bp + b] = norm * (m[a, d] * m[c, e] + m[a, e] * m[c, d])
    return 0.5 * (cov + cov.T)

def _scipy_chol(cov: np.ndarray, scales: np.ndarray):
    ct = (cov / scales[:, None]) / scales[None, :]
    fac = spla.cho_factor(0.5 * (ct + ct.T), lower=True)
    log_det = 2.0 * float(np.sum(np.log(np.diag(fac[0]))) + np.sum(np.log(scales)))
    return fac, log_det

def _scipy_ll(m, d, fac, scales, log_det, include_norm: bool = True) -> float:
    r = (m - d) / scales
    ll = -0.5 * float(np.dot(r, spla.cho_solve(fac, r)))
    return ll - 0.5 * (log_det + len(m) * math.log(2.0 * math.pi)) if include_norm else ll

def _cond(mat: np.ndarray) -> float:
    ev = spla.eigvalsh(0.5 * (mat + mat.T))
    assert float(ev[0]) > 0.0, f"Expected SPD matrix, got min eig={ev[0]:.3e}"
    return float(ev[-1] / ev[0])

def _fd_col(fn, th0: Array, idx: int, step: float) -> np.ndarray:
    return (np.asarray(fn(th0.at[idx].add(step))) - np.asarray(fn(th0.at[idx].add(-step)))) / (2.0 * step)

def _max_rel(got: np.ndarray, ref: np.ndarray, floor_frac: float = 1e-12) -> float:
    return float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), floor_frac * float(np.max(np.abs(ref)) + 1e-30))))

@pytest.fixture(scope="module")
def halo_env(camb_grid_mnu, planck_bandpasses_512):
    """DESI ELG x 3-band Planck HFI model, windows, and Knox SPD covariance."""
    g = camb_grid_mnu
    st = _struct_jit(g, halo_convention="canonical", use_cb=True)
    survey = GalaxySurvey.from_grid(
        g, dndz_per_deg2=1400.0 * jnp.exp(-0.5 * ((g.z - 0.95) / 0.25) ** 2) + 40.0,
        mag_alpha=jnp.full_like(g.z, 1.8), name="elg0",
    )
    model = HaloModel(
        g, _ELL, galaxy_surveys=survey, cib_sed_provider=planck_bandpasses_512, structure=st,
        cib_sfr="M21", cib_sed="Y23", gal_profile="mixed", cib_profile="nfw",
        color_correction="planck", color_correct_shot_noise=True, cib_units="Jy/sr",
    )
    p = {**model.defaults(), "elg0.sn_gg": 2.0e-7}
    sn_std = np.array([6.0, 12.0, 22.0])
    for i, li in enumerate(_BANDS):
        p[f"elg0.sn_gI_{li}"] = 0.25 * math.sqrt(p["elg0.sn_gg"]) * float(sn_std[i])
        for j in range(i, 3):
            p[f"cib.sn_II_{li}x{_BANDS[j]}"] = (1.0 if i == j else 0.45) * float(sn_std[i] * sn_std[j])

    ell_np = np.asarray(_ELL, dtype=np.float64)
    w_bp = _tophat_win(len(ell_np), 4)
    windows = {k: jnp.asarray(w_bp) for k in (("elg0", "elg0"), ("elg0", "cib"), ("cib", "cib"))}
    raw_sl = model.vector_slices(("gg", "gI", "II"))
    bp_sl = bandpower_slices(raw_sl, windows, len(ell_np))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        preds = model.predict(p, probes=("gg", "gI", "II"))
        vec_raw = model.predict_vector(p, probes=("gg", "gI", "II"))
    vec_bp = np.asarray(project_bandpowers(vec_raw, raw_sl, windows, len(ell_np)))
    c_gg = w_bp @ np.asarray(preds[("elg0", "elg0")].cl_tot)
    c_gI = np.asarray(preds[("elg0", "cib")].cl_tot) @ w_bp.T
    c_II = np.einsum("ij...l,bl->ijb", np.asarray(preds[("cib", "cib")].cl_tot), w_bp)
    cov = _knox_cov(c_gg, c_gI, c_II, w_bp @ ell_np, np.array([150., 250., 450., 650.]))
    return model, p, windows, raw_sl, bp_sl, vec_bp, cov

def test_knox_covariance_conditioning_and_scipy_parity(halo_env):
    """Preconditioned Cholesky beats block/raw kappa by orders of magnitude; matches SciPy."""
    _, _, _, _, bp_sl, vec_bp, cov = halo_env
    diag = np.diag(cov)
    dex_span = math.log10(float(np.max(diag) / np.min(diag)))
    assert dex_span >= 19.0, f"Expected >=19 dex diagonal range, got {dex_span:.2f}"

    ggnorm, IInorm = 1e-7, 1e2
    b_scales = np.asarray(probe_scales_vector(bp_sl, {("elg0", "elg0"): ggnorm, ("elg0", "cib"): math.sqrt(ggnorm * IInorm), ("cib", "cib"): IInorm}))
    k_block = _cond((cov / b_scales[:, None]) / b_scales[None, :])
    chol_d, chol_b = _prep_jit(cov, precondition="diag"), prepare_covariance(cov, scales=b_scales)
    s_d = np.asarray(chol_d.scales)
    k_diag = _cond((cov / s_d[:, None]) / s_d[None, :])
    assert k_diag < 1e-3 * k_block, f"diag kappa ({k_diag:.2e}) not << block ({k_block:.2e})"
    assert dex_span - math.log10(k_diag) > 15.0, "Expected >15 dex gain over raw kappa"

    fac_ref, ld_ref = _scipy_chol(cov, s_d)
    npt.assert_allclose(float(chol_d.log_det), ld_ref, rtol=1e-12, atol=0.0, err_msg="log_det vs SciPy")
    npt.assert_allclose(float(chol_d.log_det), float(chol_b.log_det), rtol=1e-13, atol=0.0, err_msg="diag vs block log_det")
    npt.assert_allclose(float(chol_d.log_norm), -0.5 * (ld_ref + len(vec_bp) * math.log(2.0 * math.pi)), rtol=1e-12, atol=0.0)

    # Drawn from N(vec_bp, C) (chi2 ~ N) so rounding isn't amplified by kappa_diag ~ 1e5.
    data = vec_bp + s_d * (np.tril(fac_ref[0]) @ np.random.default_rng(7).standard_normal(len(vec_bp)))
    for inc in (True, False):
        ll_ref = _scipy_ll(vec_bp, data, fac_ref, s_d, ld_ref, include_norm=inc)
        ll_d, ll_b = float(_ll_jit(vec_bp, data, chol_d, include_norm=inc)), float(_ll_jit(vec_bp, data, chol_b, include_norm=inc))
        npt.assert_allclose(ll_d, ll_ref, rtol=1e-12, atol=0.0, err_msg=f"loglike vs SciPy (inc={inc})")
        npt.assert_allclose(ll_d, ll_b, rtol=1e-13, atol=0.0, err_msg=f"diag vs block loglike (inc={inc})")
    w_res = np.asarray(whiten(vec_bp - data, chol_d))
    npt.assert_allclose(-0.5 * float(np.dot(w_res, w_res)), float(_ll_jit(vec_bp, data, chol_d, include_norm=False)), rtol=1e-13, atol=0.0)

def test_bandpower_window_linear_invariance_and_jacobian():
    """Non-unit row sums preserved; all mapping modes match explicit B_full and jacfwd == B_full."""
    rng, n_ell = np.random.default_rng(11), 10
    cl_1d, cl_3d = rng.uniform(1.0, 5.0, (n_ell,)), rng.uniform(0.1, 4.0, (2, 3, n_ell))
    row_scales = np.array([0.05, 0.73, 12.5, 1.5e4])
    w_sh4 = _tophat_win(n_ell, 4, row_scale=row_scales)
    npt.assert_allclose(np.asarray(apply_bandpower_window(cl_1d, w_sh4)), w_sh4 @ cl_1d, rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(apply_bandpower_window(np.ones(n_ell), w_sh4)), row_scales, rtol=1e-14, atol=0.0)
    w_per_ch = rng.normal(size=(3, 2, n_ell)) + 0.5
    npt.assert_allclose(np.asarray(apply_bandpower_window(cl_3d, w_per_ch)), np.einsum("cbl,acl->acb", w_per_ch, cl_3d), rtol=1e-14, atol=0.0)

    slices = {("g", "g"): slice(0, 10), ("g", "I"): slice(10, 30), ("I", "I"): slice(30, 60), ("x", "x"): slice(60, 80)}
    w_blk = rng.normal(size=(3, 10)) * 3.7
    w_sh = _tophat_win(n_ell, 2, row_scale=np.array([0.2, 850.0]))
    w_3d = rng.normal(size=(3, 2, n_ell)) * 0.4
    w_seq = (_tophat_win(n_ell, 1, np.array([4.2])), _tophat_win(n_ell, 3, np.array([0.1, 2.0, 9.0])))
    windows = {("g", "g"): w_blk, ("g", "I"): w_sh, ("I", "I"): w_3d, ("x", "x"): w_seq}
    b_full = spla.block_diag(w_blk, spla.block_diag(w_sh, w_sh), spla.block_diag(*w_3d), spla.block_diag(*w_seq))
    vec = rng.normal(size=(80,))
    assert [bandpower_slices(slices, windows, n_ell)[k].stop - bandpower_slices(slices, windows, n_ell)[k].start for k in slices] == [3, 4, 6, 4]
    npt.assert_allclose(np.asarray(project_bandpowers(vec, slices, windows, n_ell)), b_full @ vec, rtol=1e-14, atol=0.0)
    npt.assert_allclose(np.asarray(_proj_dense_jit(vec, b_full)), b_full @ vec, rtol=1e-14, atol=0.0)
    jac_proj = np.asarray(jax.jacfwd(lambda v: project_bandpowers(v, slices, windows, n_ell))(jnp.asarray(vec)))
    npt.assert_allclose(jac_proj, b_full, rtol=1e-14, atol=1e-14, err_msg="jacfwd(project_bandpowers) != B_full")

def test_gaussian_loglike_analytic_param_and_cov_gradients():
    """Analytic -A^T C^-1 (m - d), Hessian -A^T C^-1 A, and d logL / dC match SciPy."""
    rng = np.random.default_rng(23)
    scales_t = np.array([1e-6, 1e-3, 1.0, 1e2, 1e4])
    q = rng.normal(size=(5, 5))
    c_unit = 0.5 * (q @ q.T + (q @ q.T).T) + 0.5 * np.eye(5)
    cov = (c_unit * scales_t[:, None]) * scales_t[None, :]
    a_mat = rng.normal(size=(5, 3)) * scales_t[:, None]
    b_vec = rng.normal(size=(5,)) * scales_t
    th0 = np.array([0.4, -1.2, 0.7])
    data = a_mat @ th0 + b_vec + 0.8 * scales_t * rng.standard_normal(5)

    chol = _prep_jit(cov, precondition="diag")
    fn_th = jax.jit(lambda th: gaussian_loglike(a_mat @ th + b_vec, data, chol, include_norm=True))
    fac_c, _ = _scipy_chol(cov, scales_t)
    r_np = a_mat @ th0 + b_vec - data
    cinv_r = spla.cho_solve(fac_c, r_np / scales_t) / scales_t
    cinv = spla.cho_solve(fac_c, np.diag(1.0 / scales_t)) / scales_t[:, None]
    npt.assert_allclose(np.asarray(jax.grad(fn_th)(jnp.asarray(th0))), -(a_mat.T @ cinv_r), rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(jax.hessian(fn_th)(jnp.asarray(th0))), -(a_mat.T @ cinv @ a_mat), rtol=1e-11, atol=0.0)

    m_f, d_f = jnp.asarray(a_mat @ th0 + b_vec), jnp.asarray(data)
    g_cov_full = np.asarray(jax.grad(lambda c: gaussian_loglike(m_f, d_f, prepare_covariance(c, precondition="diag"), include_norm=True))(jnp.asarray(cov)))
    g_cov_nn = np.asarray(jax.grad(lambda c: gaussian_loglike(m_f, d_f, prepare_covariance(c, precondition="diag"), include_norm=False))(jnp.asarray(cov)))
    ref_full = 0.5 * (np.outer(cinv_r, cinv_r) - cinv)
    ref_nn = 0.5 * np.outer(cinv_r, cinv_r)
    npt.assert_allclose(g_cov_full, 0.5 * (ref_full + ref_full.T), rtol=1e-12, atol=1e-12 * float(np.max(np.abs(ref_full))))
    npt.assert_allclose(g_cov_nn, 0.5 * (ref_nn + ref_nn.T), rtol=1e-12, atol=1e-12 * float(np.max(np.abs(ref_nn))))

    # Scale-independent agreement between precondition="diag" and "none" on unit-scale problem.
    m_s, d_s = m_f / scales_t, d_f / scales_t
    g_s_diag = np.asarray(jax.grad(lambda c: gaussian_loglike(m_s, d_s, prepare_covariance(c, precondition="diag")))(jnp.asarray(c_unit)))
    g_s_none = np.asarray(jax.grad(lambda c: gaussian_loglike(m_s, d_s, prepare_covariance(c, precondition="none")))(jnp.asarray(c_unit)))
    npt.assert_allclose(g_s_none, g_s_diag, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(g_s_diag))))

def test_halomodel_gaussian_loglike_grad_vs_central_fd(halo_env):
    """jax.grad(gaussian_loglike) on HaloModel matches central FD (smooth <1e-6, Mpeak <5e-4)."""
    model, base_p, windows, raw_sl, _, vec_bp, cov = halo_env
    chol = _prep_jit(cov, precondition="diag")
    data = jnp.asarray(vec_bp * (1.0 + 0.02 * np.sin(np.arange(len(vec_bp)))))
    names = _FULL_PARAMS + ("hmalpha",)
    th0, n_ell = model.to_vector(base_p, names=names), model.limber_weights.Nell
    ll_fn = jax.jit(lambda th: gaussian_loglike(project_bandpowers(model.predict_vector(th, param_names=names, base_params=base_p, probes=("gg", "gI", "II")), raw_sl, windows, n_ell), data, chol))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        grad_ad = np.asarray(jax.jit(jax.grad(ll_fn))(th0))
        assert np.all(np.isfinite(grad_ad))
        for i, name in enumerate(names):
            fd = float(_fd_col(ll_fn, th0, i, 1e-4 if name == "cib.T0" else 1e-5))
            rel = abs(float(grad_ad[i]) - fd) / max(abs(fd), 1e-12)
            assert rel < (5e-4 if name == "cib.log10Mpeak" else 1e-6), f"{name}: AD={grad_ad[i]:.8e}, FD={fd:.8e}, rel={rel:.3e}"

def test_fisher_matrix_modes_scipy_parity_and_priors():
    """jacfwd == jacrev, F == J^T C^-1 J == W^T W >= 0, and 1D/2D PSD priors are additive."""
    rng = np.random.default_rng(31)
    scales = np.array([1e-5, 1e-2, 1.0, 1e3, 1e5])
    q = rng.normal(size=(5, 5))
    cov = ((q @ q.T + np.eye(5)) * scales[:, None]) * scales[None, :]
    chol = _prep_jit(cov, precondition="diag")
    a, th0 = rng.normal(size=(5, 3)) * scales[:, None], jnp.array([0.8, -0.3, 1.1])
    pred = lambda th: a @ jnp.array([jnp.exp(th[0]), th[1] ** 2 + 0.5 * th[2], jnp.sin(th[2])])  # noqa: E731

    res_f = fisher_matrix(pred, th0, chol, param_names=("p0", "p1", "p2"), jac_mode="fwd")
    res_r = fisher_matrix(pred, th0, chol, param_names=("p0", "p1", "p2"), jac_mode="rev")
    npt.assert_allclose(np.asarray(res_f.jacobian), np.asarray(res_r.jacobian), rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(res_f.fisher), np.asarray(res_r.fisher), rtol=1e-13, atol=0.0)

    fac, _ = _scipy_chol(cov, scales)
    j_np = np.asarray(res_f.jacobian)
    f_ref = j_np.T @ (spla.cho_solve(fac, j_np / scales[:, None]) / scales[:, None])
    f_np, w_np = np.asarray(res_f.fisher), np.asarray(res_f.whitened_jacobian)
    npt.assert_allclose(f_np, f_ref, rtol=1e-12, atol=0.0, err_msg="Fisher vs SciPy J^T C^-1 J")
    npt.assert_allclose(w_np.T @ w_np, f_np, rtol=1e-13, atol=0.0, err_msg="W^T W != F")
    ev_f = spla.eigvalsh(f_np)
    assert float(ev_f[0]) >= -1e-12 * float(ev_f[-1]), f"Fisher not PSD: min eig={ev_f[0]:.3e}"

    p1d, p2d = np.array([4.0, 0.0, 9.0]), np.outer([2.5, 0.0, -1.5], [2.5, 0.0, -1.5])
    for label, pp, pp_mat in (("1D", p1d, np.diag(p1d)), ("2D rank-1 PSD", p2d, p2d)):
        rp = fisher_matrix(pred, th0, chol, prior_precision=pp)
        npt.assert_allclose(np.asarray(rp.fisher), f_np + pp_mat, rtol=1e-13, atol=0.0, err_msg=f"{label} prior additivity")
        wp = np.asarray(rp.whitened_jacobian)
        npt.assert_allclose(wp.T @ wp, np.asarray(rp.fisher), rtol=1e-13, atol=0.0)
    # F2 (B3/B4): F(P) is affine in P -> dF/dP = I everywhere (incl. pp=0 & repeated evals),
    # and I1 (tiny-scale indefinite 2D prior / raw-F zero-diag rejection).
    pp_z = jnp.array([4.0, 0.0, 9.0])
    npt.assert_allclose(np.asarray(jax.grad(lambda p: jnp.sum(fisher_matrix(pred, th0, chol, prior_precision=p).fisher))(pp_z)), np.ones(3), rtol=1e-12, atol=0.0)
    p2_rep = jnp.diag(jnp.array([1.0, 1.0, 0.0]))
    npt.assert_allclose(np.asarray(jax.grad(lambda P: jnp.trace(fisher_matrix(pred, th0, chol, prior_precision=P).fisher))(p2_rep)), np.eye(3), rtol=1e-12, atol=1e-12)
    sm_pp = lambda p: fisher_diagnostics(fisher_matrix(pred, th0, chol, prior_precision=p).fisher).sigma_marg[1]  # noqa: E731
    g_sm = float(jax.grad(sm_pp)(pp_z)[1])
    fd_sm = (float(sm_pp(pp_z.at[1].set(1e-6))) - float(sm_pp(pp_z))) / 1e-6
    npt.assert_allclose(g_sm, fd_sm, rtol=1e-5, atol=0.0)
    with pytest.raises(ValueError):
        fisher_matrix(lambda th: th, jnp.zeros(2), jnp.eye(2), prior_precision=np.array([[1e-10, 2e-10], [2e-10, 1e-10]]))
    with pytest.raises(ValueError):
        fisher_diagnostics(np.array([[0.0, 1e-10], [1e-10, 1e-10]]))
    # I3: extreme 1e-200 column norm in FisherResult SVD path stays finite and full rank.
    tiny_w = jnp.array([[1e-200, 0.0], [0.0, 1.0]])
    assert int(fisher_diagnostics(FisherResult(tiny_w.T @ tiny_w, tiny_w, tiny_w, jnp.zeros(2), ("a", "b"))).effective_rank) == 2

def test_fisher_from_model_full_rank_parity_and_diagnostics(halo_env):
    """Full-rank DESI ELG x Planck HFI Fisher matches manual, FD, and SciPy SVD/pinv."""
    model, base_p, windows, raw_sl, _, _, cov = halo_env
    assert "cib.gamma_dust" in model.fixed_params and "cib.eta_max" in model.fixed_params
    chol, n_ell = _prep_jit(cov, precondition="diag"), model.limber_weights.Nell
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = fisher_from_model(model, chol, params=base_p, param_names=_FULL_PARAMS, probes=("gg", "gI", "II"), windows=windows)
        th0 = model.to_vector(base_p, names=_FULL_PARAMS)
        pred_fn = jax.jit(lambda th: project_bandpowers(model.predict_vector(th, param_names=_FULL_PARAMS, base_params=base_p, probes=("gg", "gI", "II")), raw_sl, windows, n_ell))
        res_man = fisher_matrix(pred_fn, th0, chol, param_names=_FULL_PARAMS)
        for i, name in enumerate(_FULL_PARAMS):
            rel = _max_rel(np.asarray(res.jacobian)[:, i], _fd_col(pred_fn, th0, i, 1e-4 if name == "cib.T0" else 1e-5))
            assert rel < (5e-4 if name == "cib.log10Mpeak" else 1e-5), f"{name}: FD rel={rel:.3e}"

    npt.assert_allclose(np.asarray(res.fisher), np.asarray(res_man.fisher), rtol=1e-13, atol=0.0)
    diag, diag_raw = fisher_diagnostics(res), fisher_diagnostics(res.fisher, param_names=_FULL_PARAMS)
    assert not diag.is_singular and int(diag.effective_rank) == len(_FULL_PARAMS)

    w_np = np.asarray(res.whitened_jacobian)
    d = np.sqrt(np.sum(w_np ** 2, axis=0))
    _, s_ref, vt_ref = spla.svd(w_np / d[None, :], full_matrices=False)
    cov_ref = ((vt_ref.T * (1.0 / s_ref ** 2)[None, :]) @ vt_ref) / np.outer(d, d)
    npt.assert_allclose(np.asarray(diag.singular_values), s_ref, rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(diag.param_cov), cov_ref, rtol=1e-11, atol=0.0)
    npt.assert_allclose(np.asarray(diag_raw.sigma_marg), np.asarray(diag.sigma_marg), rtol=1e-9, atol=0.0)
    su, sm, corr = np.asarray(diag.sigma_unmarg), np.asarray(diag.sigma_marg), np.asarray(diag.corr_matrix)
    assert np.all(sm >= su * (1.0 - 1e-12)), "Cramer-Rao violated"
    npt.assert_allclose(np.diag(corr), np.ones(len(_FULL_PARAMS)), rtol=1e-12, atol=0.0)
    assert np.all(np.abs(corr) <= 1.0 + 1e-12)

def test_fisher_degeneracy_eta_max_log10L0_and_gamma_dust(halo_env):
    """Unfixing eta_max & gamma_dust triggers exact null mode (<1e-12) and near-null (<1e-2)."""
    model, base_p, windows, _, _, _, cov = halo_env
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = fisher_from_model(model, _prep_jit(cov, precondition="diag"), params=base_p, param_names=_DEG_PARAMS, probes=("gg", "gI", "II"), windows=windows)
    j = np.asarray(res.jacobian)
    i_l0, i_eta = _DEG_PARAMS.index("cib.log10L0"), _DEG_PARAMS.index("cib.eta_max")
    # Analytic scaling: L_IR ~ eta_max * 10^log10L0 => dC/dlog10L0 = ln(10)*eta_max*dC/deta_max.
    npt.assert_allclose(j[:, i_l0], math.log(10.0) * base_p["cib.eta_max"] * j[:, i_eta], rtol=1e-12, atol=1e-12 * float(np.max(np.abs(j[:, i_l0]))))

    diag = fisher_diagnostics(res)
    ratios = np.asarray(diag.singular_values) / float(diag.singular_values[0])
    assert ratios[-1] < 1e-12, f"Expected exact eta_max-log10L0 null mode <1e-12, got {ratios[-1]:.3e}"
    assert ratios[-2] < 1e-2, f"Expected near-degenerate gamma_dust mode <1e-2, got {ratios[-2]:.3e}"
    assert diag.is_singular
    modes = diag.degenerate_modes(tol=1e-2)
    assert len(modes) >= 2
    assert {n for n, _ in modes[-1]["loadings"][:2]} == {"cib.eta_max", "cib.log10L0"}
    assert "cib.gamma_dust" in {n for n, _ in modes[-2]["loadings"]}
    assert "Degenerate modes" in diag.format_summary(tol=1e-2)

def test_fisher_diagnostics_parameter_rescaling_invariance():
    """W_hat singular_values, cond, corr, and deg_factor are invariant across 12 dex re-scaling."""
    rng, cov = np.random.default_rng(43), np.diag([1e-8, 1e-4, 1.0, 1e3, 1e6, 1e9])
    chol = _prep_jit(cov, precondition="diag")
    a = rng.normal(size=(6, 4)) * np.sqrt(np.diag(cov))[:, None]
    scales = np.array([1e-6, 1e-2, 1e2, 1e6])
    d1 = fisher_diagnostics(fisher_matrix(lambda th: a @ th, jnp.zeros(4), chol))
    d2 = fisher_diagnostics(fisher_matrix(lambda th: a @ (th * scales), jnp.zeros(4), chol))

    npt.assert_allclose(np.asarray(d2.singular_values), np.asarray(d1.singular_values), rtol=1e-12, atol=0.0)
    npt.assert_allclose(float(d2.condition_number), float(d1.condition_number), rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(d2.corr_matrix), np.asarray(d1.corr_matrix), rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(d2.degeneracy_factor), np.asarray(d1.degeneracy_factor), rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.abs(np.asarray(d2.eigenvectors)), np.abs(np.asarray(d1.eigenvectors)), rtol=1e-12, atol=1e-12)
    npt.assert_allclose(np.asarray(d2.sigma_unmarg) * scales, np.asarray(d1.sigma_unmarg), rtol=1e-12, atol=0.0)
    npt.assert_allclose(np.asarray(d2.sigma_marg) * scales, np.asarray(d1.sigma_marg), rtol=1e-12, atol=0.0)
    assert float(d2.raw_condition_number) > 1e18 * float(d1.raw_condition_number)

def test_fisher_zero_sensitivity_and_dropped_null_subspace():
    """Zero-sensitivity and dropped-subspace params report sigma_marg=inf, zero param_cov row/col."""
    w_zero = np.array([[2.0, 0.0, 0.5], [0.5, 0.0, 3.0], [1.0, 0.0, -1.0]])
    dz = fisher_diagnostics(fisher_matrix(lambda th: w_zero @ th, jnp.zeros(3), jnp.eye(3)))
    assert int(dz.effective_rank) == 2
    assert np.isinf(float(dz.sigma_unmarg[1])) and np.isinf(float(dz.sigma_marg[1])) and np.isinf(float(dz.degeneracy_factor[1]))
    npt.assert_array_equal(np.asarray(dz.param_cov)[1, :], 0.0)
    npt.assert_array_equal(np.asarray(dz.corr_matrix)[1, :], 0.0)
    npt.assert_allclose(np.asarray(dz.param_cov)[[0, 2]][:, [0, 2]], spla.inv(w_zero[:, [0, 2]].T @ w_zero[:, [0, 2]]), rtol=1e-13, atol=0.0)

    # 5 identical unit columns (s_max=sqrt(5)) + 1 orthogonal unit column (s=1.0) dropped at rcond=0.5.
    w_drop = np.zeros((2, 6))
    w_drop[0, :5], w_drop[1, 5] = 1.0, 1.0
    dd = fisher_diagnostics(fisher_matrix(lambda th: w_drop @ th, jnp.zeros(6), jnp.eye(2)), rcond=0.5)
    assert int(dd.effective_rank) == 1
    assert np.isfinite(float(dd.sigma_unmarg[5])) and np.isinf(float(dd.sigma_marg[5])) and np.isinf(float(dd.degeneracy_factor[5]))
    npt.assert_array_equal(np.asarray(dd.param_cov)[5, :], 0.0)
    npt.assert_array_equal(np.asarray(dd.corr_matrix)[5, :], 0.0)

def test_fisher_underdetermined_nullspace_orthogonality():
    """When N_data < N_p, effective_rank <= N_data, V is orthonormal, W @ v_null == 0."""
    a_base = np.random.default_rng(59).normal(size=(3, 7))
    a_base[2] = 0.7 * a_base[0] - 0.3 * a_base[1]  # exact rank = 2 < N_data=3 < N_p=7
    res = fisher_matrix(lambda th: a_base @ th, jnp.zeros(7), jnp.eye(3))
    diag = fisher_diagnostics(res)
    assert int(diag.effective_rank) == 2
    vt = np.asarray(diag.eigenvectors)
    npt.assert_allclose(vt @ vt.T, np.eye(7), rtol=1e-13, atol=1e-13)
    npt.assert_allclose(vt.T @ vt, np.eye(7), rtol=1e-13, atol=1e-13)
    w = np.asarray(res.whitened_jacobian)
    w_hat = w / np.sqrt(np.sum(w ** 2, axis=0))[None, :]
    npt.assert_allclose(w_hat @ vt[2:].T, 0.0, rtol=0.0, atol=1e-13)
    f_hat = w_hat.T @ w_hat
    npt.assert_allclose(f_hat @ spla.pinv(f_hat, rtol=1e-12) @ f_hat, f_hat, rtol=1e-12, atol=1e-12)
    # F1: multi-seed raw-F singular-rank resolution (sqrt(eps) floor prevents false full-rank).
    for seed in range(50):
        j_s = np.random.default_rng(1000 + seed).normal(size=(20, 4))
        j_s[:, 3] = j_s[:, 0] + 2.0 * j_s[:, 1]
        d_raw = fisher_diagnostics(j_s.T @ j_s)
        assert int(d_raw.effective_rank) == 3 and d_raw.is_singular, f"seed {seed}: rank={int(d_raw.effective_rank)}"

def test_vmap_grad_nan_isolation_covariances_and_vectors():
    """Invalid sibling covariances/vectors emit NaN with zero 0*NaN leakage into valid siblings."""
    c_ok0 = jnp.array([[4.0, 20.0, 0.005], [20.0, 1e4, 0.25], [0.005, 0.25, 1e-4]])  # strictly SPD (corr ~ 0.1-0.25)
    c_ok1 = jnp.array([[2.0, -0.3, 0.0], [-0.3, 3.0, 0.5], [0.0, 0.5, 5.0]])
    c_indef = jnp.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    c_negd = jnp.array([[-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    c_asym = jnp.array([[2.0, 0.5, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 2.0]])
    c_batch = jnp.stack([c_ok0, c_indef, c_negd, c_asym, c_ok1.at[0, 1].set(jnp.nan), c_ok1])

    m, d = jnp.array([1.2, -20.0, 0.005]), jnp.array([0.8, 10.0, -0.002])
    fn = lambda c, mv: gaussian_loglike(mv, d, prepare_covariance(c))  # noqa: E731
    vals, (g_c, g_m) = jax.jit(jax.vmap(jax.value_and_grad(fn, argnums=(0, 1)), in_axes=(0, None)))(c_batch, m)
    for idx in (0, 5):
        vr, (gcr, gmr) = jax.value_and_grad(fn, argnums=(0, 1))(c_batch[idx], m)
        assert np.isfinite(float(vals[idx])) and np.all(np.isfinite(np.asarray(g_c[idx]))) and np.all(np.isfinite(np.asarray(g_m[idx])))
        npt.assert_allclose(float(vals[idx]), float(vr), rtol=1e-13, atol=0.0)
        npt.assert_allclose(np.asarray(g_c[idx]), np.asarray(gcr), rtol=1e-13, atol=0.0)
        npt.assert_allclose(np.asarray(g_m[idx]), np.asarray(gmr), rtol=1e-13, atol=0.0)
    for idx in (1, 2, 3, 4):
        assert np.isnan(float(vals[idx]))
        npt.assert_array_equal(np.asarray(g_m[idx]), 0.0)
        npt.assert_array_equal(np.asarray(g_c[idx]), 0.0)  # B1: pre-Cholesky probe isolates indefinite g_c too.

    # B2: whiten post-division overflow emits NaN without leaking 0 * Inf into cov grad.
    _, (go_x, go_c) = jax.value_and_grad(lambda xv, c: jnp.sum(whiten(xv, prepare_covariance(c))), argnums=(0, 1))(jnp.array([1e200, 1.0]), jnp.diag(jnp.array([1e-300, 1.0])))
    npt.assert_array_equal(np.asarray(go_x), 0.0)
    npt.assert_array_equal(np.asarray(go_c), 0.0)

    chol_ok = prepare_covariance(c_ok1)
    m_batch = jnp.stack([m, m.at[1].set(jnp.nan), m.at[0].set(jnp.inf), 0.5 * m])
    mv_vals, mv_grads = jax.jit(jax.vmap(jax.value_and_grad(lambda mv: gaussian_loglike(mv, d, chol_ok))))(m_batch)
    for idx in (0, 3):
        assert np.isfinite(float(mv_vals[idx])) and np.all(np.isfinite(np.asarray(mv_grads[idx])))
    for idx in (1, 2):
        assert np.isnan(float(mv_vals[idx]))
        npt.assert_array_equal(np.asarray(mv_grads[idx]), 0.0)

def test_fisher_vmap_nan_isolation_and_pytree_roundtrip():
    """Traced invalid cov/prior stay isolated under vmap; all pytrees round-trip cleanly."""
    a = jnp.array([[1.0, 0.2], [0.3, 2.0], [-0.5, 1.0]])
    c_ok = jnp.array([[2.0, 0.4, 0.0], [0.4, 3.0, -0.2], [0.0, -0.2, 4.0]])
    c_bad = jnp.array([[1.0, 3.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    p_ok, p_bad = jnp.array([[1.0, 0.0], [0.0, 2.0]]), jnp.array([[1.0, 3.0], [3.0, 1.0]])

    def _run(c, pp):
        res = fisher_matrix(lambda th: a @ th, jnp.zeros(2), prepare_covariance(c), param_names=("a", "b"), prior_precision=pp)
        return res, fisher_diagnostics(res)

    res_b, diag_b = jax.jit(jax.vmap(_run))(jnp.stack([c_ok, c_bad, c_ok]), jnp.stack([p_ok, p_ok, p_bad]))
    res_ref, diag_ref = _run(c_ok, p_ok)
    npt.assert_allclose(np.asarray(res_b.fisher[0]), np.asarray(res_ref.fisher), rtol=1e-13, atol=0.0)
    npt.assert_allclose(np.asarray(diag_b.sigma_marg[0]), np.asarray(diag_ref.sigma_marg), rtol=1e-13, atol=0.0)
    assert int(diag_b.effective_rank[0]) == 2
    for idx in (1, 2):
        assert np.all(np.isnan(np.asarray(res_b.fisher[idx]))) and np.all(np.isnan(np.asarray(diag_b.sigma_marg[idx])))
        assert int(diag_b.effective_rank[idx]) == 0

    for obj, cls in ((prepare_covariance(c_ok), CholeskyCovariance), (res_ref, FisherResult), (diag_ref, FisherDiagnostics)):
        leaves, treedef = jax.tree_util.tree_flatten(obj)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(rebuilt, cls)
        for old, new in zip(leaves, jax.tree_util.tree_leaves(rebuilt), strict=True):
            npt.assert_array_equal(np.asarray(old), np.asarray(new))
