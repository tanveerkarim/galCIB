"""Software unit tests for Unit 4: ``galCIB.physics.cib.observables``.

Covers public exports, ``CIBSummary`` pytree/validation/batching contracts,
``jax.jit`` / ``jax.vmap`` / ``jax.eval_shape`` parity, ``sfrd`` dispatch on
:class:`SFRGrid` and :class:`CIBEmissivity`, strict concrete/traced error
paths across all public functions, and AST hygiene.
"""

import ast
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from galCIB.cosmology.grid import CosmologyGrid
from galCIB.halo.structure import HaloStructure
from galCIB.physics import cib
from galCIB.physics.cib import (
    M21_SFR_SPEC, NCEN_IR_ZHENG05_SPEC, Y23_SED_SPEC,
    BandpassSet, CIBEmissivity, CIBSummary, SFRGrid, TabulatedSED,
    cib_satellite_fraction, cib_summary, combine_cib_emissivity,
    effective_cib_bias, evaluate_cib_emissivity, mean_cib_halo_mass,
    mean_cib_intensity, mean_emissivity, sfrd,
)
from galCIB.physics.cib import observables as obs_mod

# Reusable module-level JIT / vmap callables (avoid repeated XLA compilation).
_NM_SUB = 41
_JIT_SFRD = jax.jit(sfrd)
_JIT_JBAR = jax.jit(mean_emissivity)
_JIT_INTENSITY = jax.jit(mean_cib_intensity, static_argnames=("units",))
_JIT_BIAS = jax.jit(effective_cib_bias)
_JIT_FSAT = jax.jit(cib_satellite_fraction)
_JIT_MEAN_MH = jax.jit(mean_cib_halo_mass)
_JIT_SUMMARY = jax.jit(cib_summary, static_argnames=("intensity_units",))

_SFR_AX = {k: (0 if k == "eta_max" else None) for k in M21_SFR_SPEC.required_params}
_SED_AX = {k: (0 if k == "T0" else None) for k in Y23_SED_SPEC.required_params}
_NCEN_AX = {k: (0 if k == "log10Mmin" else None) for k in NCEN_IR_ZHENG05_SPEC.required_params}
_JIT_VMAP_SFR = jax.jit(jax.vmap(
    lambda g, st, bp, sp: cib_summary(g, st, evaluate_cib_emissivity(g, bp, sfr_params=sp, Nm_sub=_NM_SUB)),
    in_axes=(None, None, None, _SFR_AX),
))
_JIT_VMAP_SED = jax.jit(jax.vmap(
    lambda g, st, bp, ep: cib_summary(g, st, evaluate_cib_emissivity(g, bp, sed_params=ep, Nm_sub=_NM_SUB)),
    in_axes=(None, None, None, _SED_AX),
))
_JIT_VMAP_NCEN = jax.jit(jax.vmap(
    lambda g, st, bp, np_: cib_summary(
        g, st, evaluate_cib_emissivity(g, bp, ncen_ir="Zheng05", ncen_ir_params=np_, Nm_sub=_NM_SUB)
    ),
    in_axes=(None, None, None, _NCEN_AX),
))


def _synth_structure(grid: CosmologyGrid) -> HaloStructure:
    nm, nz = grid.NMh, grid.Nz
    b_h = (
        jnp.linspace(0.7, 3.2, nm, dtype=jnp.float64)[:, None]
        * jnp.linspace(1.0, 1.8, nz, dtype=jnp.float64)[None, :]
    )
    ones = jnp.ones((nm, nz), dtype=jnp.float64)
    return HaloStructure(r_delta=ones, c=5.0 * ones, r_s=0.2 * ones, nu=ones, b_h=b_h)


def _synth_sfr_and_emissivity(
    grid: CosmologyGrid, n_bands: int = 2
) -> tuple[SFRGrid, CIBEmissivity]:
    m_s = jnp.linspace(1.0, 2.0, grid.NMh, dtype=jnp.float64)[:, None]
    z_s = jnp.linspace(0.5, 1.5, grid.Nz, dtype=jnp.float64)[None, :]
    sfr = SFRGrid(sfr_cen=m_s * z_s, sfr_sub=0.25 * m_s * z_s)
    bands = jnp.arange(1, n_bands + 1, dtype=jnp.float64)[:, None]
    snu = 1e-26 * bands * (1.0 + grid.z[None, :]) ** -1.2
    nu_eff = tuple(353.0 + 100.0 * i for i in range(n_bands))
    return sfr, combine_cib_emissivity(grid, sfr, snu, nu_eff_ghz=nu_eff)


def _make_summary(n_nu: int = 2, n_z: int = 5, **overrides) -> CIBSummary:
    base = dict(
        sfrd=jnp.ones((n_z,), dtype=jnp.float64),
        jbar=2.0 * jnp.ones((n_nu, n_z), dtype=jnp.float64),
        jbar_cen=1.5 * jnp.ones((n_nu, n_z), dtype=jnp.float64),
        jbar_sub=0.5 * jnp.ones((n_nu, n_z), dtype=jnp.float64),
        I_nu=3.0 * jnp.ones((n_nu,), dtype=jnp.float64),
        b_eff=1.2 * jnp.ones((n_nu, n_z), dtype=jnp.float64),
        f_sat=0.25 * jnp.ones((n_nu, n_z), dtype=jnp.float64),
        mean_Mh=1e12 * jnp.ones((n_nu, n_z), dtype=jnp.float64),
        nu_eff_ghz=tuple(353.0 + 100.0 * i for i in range(n_nu)),
        intensity_units="Jy/sr",
        use_little_h=False,
    )
    base.update(overrides)
    return CIBSummary(**base)


# --- 1. Public exports ---


def test_public_exports_and_identity() -> None:
    expected = {
        "CIBSummary", "sfrd", "mean_emissivity", "mean_cib_intensity",
        "effective_cib_bias", "cib_satellite_fraction", "mean_cib_halo_mass", "cib_summary",
    }
    assert expected.issubset(set(cib.__all__))
    assert all(getattr(cib, name) is getattr(obs_mod, name) for name in expected)


# --- 2. CIBSummary pytree contract & validation ---


def test_cib_summary_pytree_immutability_and_validation(
    synthetic_grid: CosmologyGrid,
) -> None:
    n_nu, n_z = 2, synthetic_grid.Nz
    summ = _make_summary(n_nu=n_nu, n_z=n_z)
    assert isinstance(summ, CIBSummary) and summ.n_bands == n_nu
    assert summ.intensity_units == "Jy/sr" and summ.use_little_h is False

    with pytest.raises(FrozenInstanceError):
        summ.intensity_units = "MJy/sr"  # type: ignore[misc]
    with pytest.raises(TypeError, match="use_little_h"):
        _make_summary(n_nu=n_nu, n_z=n_z, use_little_h=1)
    with pytest.raises(TypeError, match="units must be one of"):
        _make_summary(n_nu=n_nu, n_z=n_z, intensity_units=123)
    with pytest.raises(ValueError, match="Unsupported intensity units"):
        _make_summary(n_nu=n_nu, n_z=n_z, intensity_units="uK")
    with pytest.raises(ValueError, match="jbar must be 2D"):
        _make_summary(n_nu=n_nu, n_z=n_z, jbar=jnp.ones((n_nu,)))
    with pytest.raises(ValueError, match="sfrd shape"):
        _make_summary(n_nu=n_nu, n_z=n_z, sfrd=jnp.ones((n_z + 1,)))
    with pytest.raises(ValueError, match="I_nu shape"):
        _make_summary(n_nu=n_nu, n_z=n_z, I_nu=jnp.ones((n_nu + 1,)))
    for field in ("jbar_cen", "jbar_sub", "b_eff", "f_sat", "mean_Mh"):
        with pytest.raises(ValueError, match=f"{field} shape"):
            _make_summary(n_nu=n_nu, n_z=n_z, **{field: jnp.ones((n_nu, n_z + 1))})
    with pytest.raises(ValueError, match="jbar band count"):
        _make_summary(n_nu=n_nu, n_z=n_z, nu_eff_ghz=(353.0,))
    assert _make_summary(n_nu=n_nu, n_z=n_z, nu_eff_ghz=None).nu_eff_ghz is None

    # Direct tree_flatten/tree_unflatten (aux tuple) + jax.tree_util round-trip.
    raw_children, raw_aux = summ.tree_flatten()
    assert len(raw_children) == 8 and raw_aux == (summ.nu_eff_ghz, "Jy/sr", False)
    rebuilt_raw = CIBSummary.tree_unflatten(raw_aux, raw_children)
    assert (rebuilt_raw.nu_eff_ghz, rebuilt_raw.intensity_units, rebuilt_raw.use_little_h) == raw_aux

    children, treedef = jax.tree_util.tree_flatten(summ)
    rebuilt = jax.tree_util.tree_unflatten(treedef, children)
    for a, b in zip(children, jax.tree_util.tree_leaves(rebuilt), strict=True):
        np.testing.assert_array_equal(a, b)

    assert jax.tree_util.tree_map(lambda _: None, summ).I_nu is None
    assert jax.tree_util.tree_map(lambda x: x.dtype, summ).mean_Mh == jnp.float64
    stacked = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), summ, summ)
    assert stacked.jbar.shape == (2, n_nu, n_z) and stacked.n_bands == n_nu

    st = _synth_structure(synthetic_grid)
    _, em = _synth_sfr_and_emissivity(synthetic_grid, n_bands=3)
    es = jax.eval_shape(cib_summary, synthetic_grid, st, em)
    assert es.sfrd.shape == (n_z,) and es.I_nu.shape == (3,)
    assert es.jbar.shape == es.b_eff.shape == es.f_sat.shape == es.mean_Mh.shape == (3, n_z)
    assert all(leaf.dtype == jnp.float64 for leaf in jax.tree_util.tree_leaves(es))


# --- 3. JIT, static_argnames, vmap, and float64 preservation ---


def test_jit_static_units_and_summary_parity(
    synthetic_grid: CosmologyGrid,
    synthetic_grid_h: CosmologyGrid,
    m21_planck_sed_all: TabulatedSED,
) -> None:
    st = _synth_structure(synthetic_grid)
    sfr, em = _synth_sfr_and_emissivity(synthetic_grid, n_bands=2)
    nz = synthetic_grid.Nz

    eager_sum = cib_summary(synthetic_grid, st, em, intensity_units="Jy/sr")
    jit_sum = _JIT_SUMMARY(synthetic_grid, st, em, intensity_units="Jy/sr")
    jit_sum_mjy = _JIT_SUMMARY(synthetic_grid, st, em, intensity_units="MJy/sr")
    assert jit_sum.intensity_units == "Jy/sr" and jit_sum_mjy.intensity_units == "MJy/sr"
    assert jit_sum.nu_eff_ghz == em.nu_eff_ghz and jit_sum.use_little_h is False
    assert all(leaf.dtype == jnp.float64 for leaf in jax.tree_util.tree_leaves(jit_sum))
    for a, b in zip(jax.tree_util.tree_leaves(jit_sum), jax.tree_util.tree_leaves(eager_sum), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(jit_sum_mjy.I_nu, 1e-6 * jit_sum.I_nu, rtol=1e-14, atol=0.0)

    out_sfrd = _JIT_SFRD(synthetic_grid, em)
    out_jbar = _JIT_JBAR(synthetic_grid, em)
    out_i_jy = _JIT_INTENSITY(synthetic_grid, em, units="Jy/sr")
    out_i_mjy = _JIT_INTENSITY(synthetic_grid, em, units="MJy/sr")
    out_bias = _JIT_BIAS(synthetic_grid, st, em)
    out_fsat = _JIT_FSAT(synthetic_grid, em)
    out_mh = _JIT_MEAN_MH(synthetic_grid, em)
    assert out_sfrd.shape == (nz,) and out_i_jy.shape == (2,)
    assert out_jbar.shape == out_bias.shape == out_fsat.shape == out_mh.shape == (2, nz)
    for got, exp in (
        (out_sfrd, jit_sum.sfrd), (out_jbar, jit_sum.jbar), (out_i_jy, jit_sum.I_nu),
        (out_i_mjy, 1e-6 * out_i_jy), (out_bias, jit_sum.b_eff),
        (out_fsat, jit_sum.f_sat), (out_mh, jit_sum.mean_Mh),
    ):
        np.testing.assert_allclose(got, exp, rtol=1e-14, atol=0.0)

    # float32 inputs are promoted to float64 across all public functions.
    sfr32 = SFRGrid(sfr.sfr_cen.astype(jnp.float32), sfr.sfr_sub.astype(jnp.float32))
    raw_c, raw_aux = em.tree_flatten()
    em32 = CIBEmissivity.tree_unflatten(raw_aux, tuple(c.astype(jnp.float32) for c in raw_c))
    st32 = replace(st, b_h=st.b_h.astype(jnp.float32))
    assert sfrd(synthetic_grid, sfr32).dtype == jnp.float64
    for out in (mean_emissivity(synthetic_grid, em32), mean_cib_intensity(synthetic_grid, em32),
                effective_cib_bias(synthetic_grid, st32, em32), cib_satellite_fraction(synthetic_grid, em32),
                mean_cib_halo_mass(synthetic_grid, em32)):
        assert out.dtype == jnp.float64
    s32 = cib_summary(synthetic_grid, st32, em32)
    assert all(leaf.dtype == jnp.float64 for leaf in jax.tree_util.tree_leaves(s32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        em_h = evaluate_cib_emissivity(synthetic_grid_h, m21_planck_sed_all, Nm_sub=_NM_SUB)
    sum_h = _JIT_SUMMARY(synthetic_grid_h, _synth_structure(synthetic_grid_h), em_h, intensity_units="MJy/sr")
    assert sum_h.use_little_h is True and sum_h.n_bands == len(m21_planck_sed_all.nu_eff_ghz)
    assert sum_h.intensity_units == "MJy/sr"


def test_vmap_over_sfr_sed_and_ncen_params(
    synthetic_grid: CosmologyGrid, planck_bandpasses_512: BandpassSet
) -> None:
    st = _synth_structure(synthetic_grid)
    sfr_p, sed_p, ncen_p = dict(M21_SFR_SPEC.defaults()), dict(Y23_SED_SPEC.defaults()), dict(NCEN_IR_ZHENG05_SPEC.defaults())
    orig = (dict(sfr_p), dict(sed_p), dict(ncen_p))
    eta_b, t0_b, mmin_b = jnp.array([0.30, 0.42, 0.55]), jnp.array([19.0, 21.13, 24.0]), jnp.array([11.0, 11.8, 12.6])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b_sfr = _JIT_VMAP_SFR(synthetic_grid, st, planck_bandpasses_512, {**sfr_p, "eta_max": eta_b})
        b_sed = _JIT_VMAP_SED(synthetic_grid, st, planck_bandpasses_512, {**sed_p, "T0": t0_b})
        b_ncen = _JIT_VMAP_NCEN(synthetic_grid, st, planck_bandpasses_512, {**ncen_p, "log10Mmin": mmin_b})

    assert (sfr_p, sed_p, ncen_p) == orig
    assert b_sfr.n_bands == b_sed.n_bands == b_ncen.n_bands == 3
    assert b_sfr.I_nu.shape == b_sed.I_nu.shape == b_ncen.I_nu.shape == (3, 3)
    assert b_sfr.jbar.shape == (3, 3, synthetic_grid.Nz) and b_sfr.sfrd.shape == (3, synthetic_grid.Nz)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for i in range(3):
            ref_sfr = cib_summary(synthetic_grid, st, evaluate_cib_emissivity(
                synthetic_grid, planck_bandpasses_512, sfr_params={**sfr_p, "eta_max": float(eta_b[i])}, Nm_sub=_NM_SUB
            ))
            ref_sed = cib_summary(synthetic_grid, st, evaluate_cib_emissivity(
                synthetic_grid, planck_bandpasses_512, sed_params={**sed_p, "T0": float(t0_b[i])}, Nm_sub=_NM_SUB
            ))
            ref_nc = cib_summary(synthetic_grid, st, evaluate_cib_emissivity(
                synthetic_grid, planck_bandpasses_512, ncen_ir="Zheng05",
                ncen_ir_params={**ncen_p, "log10Mmin": float(mmin_b[i])}, Nm_sub=_NM_SUB
            ))
            # rtol=1e-11 accommodates XLA fused-vs-eager differences in deep erfc/Gaussian tails.
            np.testing.assert_allclose(b_sfr.sfrd[i], ref_sfr.sfrd, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(b_sfr.jbar[i], ref_sfr.jbar, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(b_sfr.jbar_cen[i], ref_sfr.jbar_cen, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(b_sfr.jbar_sub[i], ref_sfr.jbar_sub, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(b_sfr.I_nu[i], ref_sfr.I_nu, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(b_sed.b_eff[i], ref_sed.b_eff, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(b_ncen.f_sat[i], ref_nc.f_sat, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(b_ncen.mean_Mh[i], ref_nc.mean_Mh, rtol=1e-11, atol=0.0)


# --- 4. sfrd source dispatch & validation ---


def test_sfrd_accepts_sfr_grid_and_emissivity(
    synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid
) -> None:
    sfr, em = _synth_sfr_and_emissivity(synthetic_grid, n_bands=2)
    r_sfr, r_em = sfrd(synthetic_grid, sfr), sfrd(synthetic_grid, em)
    assert r_sfr.shape == (synthetic_grid.Nz,) and r_sfr.dtype == jnp.float64
    np.testing.assert_allclose(r_sfr, r_em, rtol=0.0, atol=0.0)

    em_masked = combine_cib_emissivity(
        synthetic_grid, sfr, em.snu, ncen_ir=jnp.full((synthetic_grid.NMh,), 0.5, dtype=jnp.float64)
    )
    assert bool(jnp.all(sfrd(synthetic_grid, em_masked) < r_sfr))

    with pytest.raises(TypeError, match="SFRGrid or CIBEmissivity"):
        sfrd(synthetic_grid, sfr.sfr_cen)  # type: ignore[arg-type]
    nm, nz = synthetic_grid.NMh, synthetic_grid.Nz
    with pytest.raises(ValueError, match="SFRGrid shapes"):
        sfrd(synthetic_grid, SFRGrid(jnp.ones((nm + 1, nz)), jnp.ones((nm, nz))))
    with pytest.raises(ValueError, match="SFRGrid shapes"):
        sfrd(synthetic_grid, SFRGrid(jnp.ones((nm, nz)), jnp.ones((nm, nz + 1))))
    with pytest.raises(ValueError, match="Unit-basis mismatch"):
        sfrd(synthetic_grid_h, em)
    raw_c, raw_aux = em.tree_flatten()
    with pytest.raises(ValueError, match="does not match"):
        sfrd(synthetic_grid, CIBEmissivity.tree_unflatten(raw_aux, tuple(c[..., :-1] for c in raw_c)))


# --- 5. Error paths & traced NaN isolation ---


def test_error_paths_across_public_functions(
    synthetic_grid: CosmologyGrid, synthetic_grid_h: CosmologyGrid
) -> None:
    st = _synth_structure(synthetic_grid)
    _, em = _synth_sfr_and_emissivity(synthetic_grid, n_bands=2)
    raw_c, raw_aux = em.tree_flatten()
    em_bad_shape = CIBEmissivity.tree_unflatten(raw_aux, tuple(c[..., :-1] for c in raw_c))
    em_2d = CIBEmissivity.tree_unflatten(raw_aux, (raw_c[0][0], *raw_c[1:]))
    st_bad = replace(st, b_h=st.b_h[:, :-1])

    for fn in (mean_emissivity, mean_cib_intensity, cib_satellite_fraction, mean_cib_halo_mass):
        with pytest.raises(TypeError, match="CIBEmissivity"):
            fn(synthetic_grid, "not_emissivity")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unit-basis mismatch"):
            fn(synthetic_grid_h, em)
        with pytest.raises(ValueError, match="does not match"):
            fn(synthetic_grid, em_bad_shape)
        with pytest.raises(ValueError, match="must be 3D"):
            fn(synthetic_grid, em_2d)

    for fn in (effective_cib_bias, cib_summary):
        with pytest.raises(TypeError, match="CIBEmissivity"):
            fn(synthetic_grid, st, "not_emissivity")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="HaloStructure"):
            fn(synthetic_grid, "not_structure", em)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unit-basis mismatch"):
            fn(synthetic_grid_h, st, em)
        with pytest.raises(ValueError, match="does not match"):
            fn(synthetic_grid, st, em_bad_shape)
        with pytest.raises(ValueError, match="must be 3D"):
            fn(synthetic_grid, st, em_2d)
        with pytest.raises(ValueError, match="b_h shape"):
            fn(synthetic_grid, st_bad, em)

    with pytest.raises(TypeError, match="units must be one of"):
        mean_cib_intensity(synthetic_grid, em, units=42)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported intensity units"):
        mean_cib_intensity(synthetic_grid, em, units="uK")
    with pytest.raises(TypeError, match="units must be one of"):
        cib_summary(synthetic_grid, st, em, intensity_units=42)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported intensity units"):
        cib_summary(synthetic_grid, st, em, intensity_units="uK")

    for bad_z in (synthetic_grid.z.at[0].set(-1.0), synthetic_grid.z.at[0].set(-1.5),
                  synthetic_grid.z.at[0].set(jnp.nan), synthetic_grid.z.at[0].set(jnp.inf)):
        g_bad = replace(synthetic_grid, z=bad_z)
        with pytest.raises(ValueError, match="grid.z"):
            mean_cib_intensity(g_bad, em)
        with pytest.raises(ValueError, match="grid.z"):
            cib_summary(g_bad, st, em)
    for bad_dchi in (synthetic_grid.dchi_dz.at[0].set(-1.0),
                     synthetic_grid.dchi_dz.at[0].set(jnp.nan),
                     synthetic_grid.dchi_dz.at[0].set(jnp.inf)):
        g_bad = replace(synthetic_grid, dchi_dz=bad_dchi)
        with pytest.raises(ValueError, match="grid.dchi_dz"):
            mean_cib_intensity(g_bad, em)
        with pytest.raises(ValueError, match="grid.dchi_dz"):
            cib_summary(g_bad, st, em)

    # Under jax.jit, traced invalid geometry / integrand values return isolated NaNs.
    r_z = _JIT_INTENSITY(replace(synthetic_grid, z=synthetic_grid.z.at[0].set(-1.0)), em, units="Jy/sr")
    r_d = _JIT_INTENSITY(replace(synthetic_grid, dchi_dz=synthetic_grid.dchi_dz.at[0].set(-1.0)), em, units="Jy/sr")
    assert bool(jnp.all(jnp.isnan(r_z))) and bool(jnp.all(jnp.isnan(r_d)))

    em_nan = CIBEmissivity.tree_unflatten(raw_aux, (raw_c[0].at[0, 0, 2].set(jnp.nan), *raw_c[1:]))
    r_nan = _JIT_SUMMARY(synthetic_grid, st, em_nan, intensity_units="Jy/sr")
    assert bool(jnp.isnan(r_nan.jbar_cen[0, 2])) and bool(jnp.all(jnp.isfinite(r_nan.jbar_cen[1])))
    assert bool(jnp.isnan(r_nan.jbar[0, 2])) and bool(jnp.all(jnp.isfinite(r_nan.jbar[1])))
    assert bool(jnp.isnan(r_nan.I_nu[0])) and bool(jnp.isfinite(r_nan.I_nu[1]))
    assert bool(jnp.all(jnp.isfinite(r_nan.sfrd)))
    for arr in (r_nan.b_eff, r_nan.f_sat, r_nan.mean_Mh):
        assert bool(jnp.isnan(arr[0, 2])) and bool(jnp.all(jnp.isfinite(arr[1])))
    em_zero = CIBEmissivity.tree_unflatten(raw_aux, (raw_c[0].at[0].set(0.0), raw_c[1].at[0].set(0.0), *raw_c[2:]))
    r_zero = _JIT_SUMMARY(synthetic_grid, st, em_zero, intensity_units="Jy/sr")
    assert bool(jnp.all(r_zero.jbar[0] == 0.0)) and bool(r_zero.I_nu[0] == 0.0)
    assert all(bool(jnp.all(jnp.isnan(a[0]))) and bool(jnp.all(jnp.isfinite(a[1]))) for a in (r_zero.b_eff, r_zero.f_sat, r_zero.mean_Mh))


# --- 6. AST hygiene ---


def test_observables_source_hygiene_relative_imports_paths_and_public_jax() -> None:
    obs_path = Path(obs_mod.__file__).resolve()
    banned_jax, banned_attrs = ("jax._src", "jax.experimental", "jax.extend"), {"_src", "experimental", "extend"}
    for path in (obs_path, obs_path.parent / "__init__.py"):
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
            elif isinstance(node, ast.Attribute) and node.attr in banned_attrs:
                if isinstance(node.value, ast.Name) and node.value.id == "jax":
                    raise AssertionError(f"Forbidden JAX attribute jax.{node.attr} in {path}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
                if isinstance(node.func.value, ast.Attribute):
                    assert node.func.value.attr != "config"
                elif isinstance(node.func.value, ast.Name):
                    assert node.func.value.id != "config"
