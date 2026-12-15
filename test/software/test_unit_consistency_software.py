"""Software-level unit tests for the Step 0 unit, massive-neutrino, and coordinate contract.

Covers API contracts, array shapes, ``float64`` dtypes, static ``bool`` type
enforcement, concrete validation and tracer-safety under ``jax.jit``, the
``use_little_h=True`` ``UserWarning`` lifecycle and ``stacklevel`` contract,
``halo.structure`` JIT/vmap execution after ``_density_h_factor`` removal, and
relative-import / stable-JAX hygiene on all touched ``src/`` files.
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
    HaloStructure,
    compute_halo_structure,
    diemer_kravtsov_concentration,
    lagrangian_radius,
    peak_height_nu,
    r_delta,
    sigma_R,
    sigma_R_and_dln_sigma_dlnM,
    tinker08_hmf,
)
from galCIB.numerics import enable_x64


# ---------------------------------------------------------------------------
# Tiny synthetic grids & fast module-scoped CAMB fixtures
# ---------------------------------------------------------------------------

_TINY_ZS = np.array([0.4, 1.0], dtype=np.float64)
_TINY_KS = np.geomspace(1e-2, 1.0, 5, dtype=np.float64)
_TINY_MH = np.geomspace(1e11, 1e14, 3, dtype=np.float64)
_FAST_KMAX = 1.5
_H0_DEFAULT = 67.66
_H_DEFAULT = _H0_DEFAULT / 100.0


def _make_physical_grid_kwargs(
    nz: int = 3,
    nk: int = 6,
    nm: int = 4,
    *,
    massive_nu: bool = True,
    c_km_s: float = 299792.458,
) -> dict:
    """Return minimal physical-unit (``use_little_h=False``) ``CosmologyGrid`` inputs."""
    z = np.linspace(0.2, 1.4, nz, dtype=np.float64)
    k = np.geomspace(1e-2, 10.0, nk, dtype=np.float64)
    mh = np.geomspace(1e11, 1e14, nm, dtype=np.float64)
    hz = _H0_DEFAULT * np.sqrt(0.3111 * (1.0 + z) ** 3 + 0.6889)
    chi = 800.0 + 1800.0 * z
    pk_k = 5e3 * (k / 0.05) ** (-1.5)
    pk_grid = pk_k[:, None] / ((1.0 + z[None, :]) ** 2)
    slope_k = np.linspace(0.8, -2.2, nk, dtype=np.float64)
    dlnpk = slope_k[:, None] - 0.05 * z[None, :]

    kwargs: dict = {
        "z": z,
        "k": k,
        "Mh": mh,
        "chi": chi,
        "Hz": hz,
        "H0": _H0_DEFAULT,
        "Om0": 0.3111 if massive_nu else 0.30966,
        "Ode0": 0.6889 if massive_nu else 0.69034,
        "Ob_z": np.linspace(0.06, 0.12, nz, dtype=np.float64),
        "Om_z": np.linspace(0.45, 0.85, nz, dtype=np.float64),
        "rho_crit": np.linspace(1.5e11, 5.0e11, nz, dtype=np.float64),
        "mean_density0": 3.95e10,
        "pk_grid": pk_grid,
        "dlnpk_dlnk": dlnpk,
        "hmf_grid": np.full((nm, nz), 1e-4, dtype=np.float64),
        "use_little_h": False,
        "c_km_s": c_km_s,
    }
    if massive_nu:
        kwargs.update(
            {
                "pk_cb_grid": pk_grid * 1.04,
                "Ocb0": 0.30966,
                "Onu0": 0.00144,
                "Ocb_z": np.linspace(0.448, 0.846, nz, dtype=np.float64),
                "Onu_z": np.linspace(0.002, 0.004, nz, dtype=np.float64),
                "mean_cb_density0": 3.93e10,
                "mnu": 0.06,
            }
        )
    return kwargs


def _make_little_h_twin_kwargs(phys_kwargs: dict) -> dict:
    """Convert physical-unit kwargs to the exact equivalent little-``h`` basis."""
    h = float(phys_kwargs["H0"]) / 100.0
    twin = dict(phys_kwargs)
    twin["k"] = np.asarray(phys_kwargs["k"], dtype=np.float64) / h
    twin["Mh"] = np.asarray(phys_kwargs["Mh"], dtype=np.float64) * h
    twin["chi"] = np.asarray(phys_kwargs["chi"], dtype=np.float64) * h
    twin["pk_grid"] = np.asarray(phys_kwargs["pk_grid"], dtype=np.float64) * (h**3)
    if "pk_cb_grid" in phys_kwargs:
        twin["pk_cb_grid"] = np.asarray(
            phys_kwargs["pk_cb_grid"], dtype=np.float64
        ) * (h**3)
    twin["hmf_grid"] = np.asarray(phys_kwargs["hmf_grid"], dtype=np.float64) / (h**3)
    twin["use_little_h"] = True
    return twin


@pytest.fixture
def grid_pair() -> tuple[CosmologyGrid, CosmologyGrid]:
    """Equivalent ``(use_little_h=False, use_little_h=True)`` massive-nu grids."""
    enable_x64()
    phys_kw = _make_physical_grid_kwargs(massive_nu=True)
    h_kw = _make_little_h_twin_kwargs(phys_kw)
    g_phys = CosmologyGrid.from_arrays(**phys_kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_h = CosmologyGrid.from_arrays(**h_kw)
    return g_phys, g_h


@pytest.fixture
def massless_grid_pair() -> tuple[CosmologyGrid, CosmologyGrid]:
    """Equivalent ``(use_little_h=False, use_little_h=True)`` massless grids."""
    enable_x64()
    phys_kw = _make_physical_grid_kwargs(massive_nu=False)
    h_kw = _make_little_h_twin_kwargs(phys_kw)
    g_phys = CosmologyGrid.from_arrays(**phys_kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g_h = CosmologyGrid.from_arrays(**h_kw)
    return g_phys, g_h


# ===========================================================================
# 1. CosmologyGrid accessors: shapes, float64 dtypes, little-h & use_cb
# ===========================================================================


class TestCosmologyGridAccessors:
    def test_all_property_shapes_dtypes_and_values(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid]
    ):
        g_phys, g_h = grid_pair
        h = float(g_phys.h)
        nz, nk, nm = g_phys.Nz, g_phys.Nk, g_phys.NMh

        expected_shapes = {
            "density_h_factor": (),
            "Mh_msun": (nm,),
            "log10Mh_msun": (nm,),
            "k_mpc_inv": (nk,),
            "chi_mpc": (nz,),
            "dchi_dz_mpc": (nz,),
            "rho_crit_grid": (nz,),
            "rho_crit_comoving_grid": (nz,),
            "mean_density0_grid": (),
            "mean_cb_density0_grid": (),
            "H0_over_c_grid": (),
            "Ez": (nz,),
        }

        for g in (g_phys, g_h):
            for prop, exp_shape in expected_shapes.items():
                val = getattr(g, prop)
                assert isinstance(val, jax.Array), f"{prop} is not a jax.Array"
                assert val.shape == exp_shape, (
                    f"{prop} (use_little_h={g.use_little_h}): "
                    f"expected {exp_shape}, got {val.shape}"
                )
                assert val.dtype == jnp.float64, (
                    f"{prop} (use_little_h={g.use_little_h}): "
                    f"expected float64, got {val.dtype}"
                )

        npt.assert_allclose(float(g_phys.density_h_factor), 1.0, rtol=1e-15)
        npt.assert_allclose(float(g_h.density_h_factor), 1.0 / (h * h), rtol=1e-15)

        # Physical (h-free) accessors are strictly invariant across use_little_h
        for prop in (
            "Mh_msun",
            "log10Mh_msun",
            "k_mpc_inv",
            "chi_mpc",
            "dchi_dz_mpc",
            "Ez",
        ):
            npt.assert_allclose(
                np.asarray(getattr(g_h, prop)),
                np.asarray(getattr(g_phys, prop)),
                rtol=1e-14,
                err_msg=f"{prop} is not h-invariant",
            )

        # Consistency identities on each basis
        npt.assert_allclose(
            np.asarray(g_h.log10Mh_msun),
            np.log10(np.asarray(g_h.Mh_msun)),
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(g_phys.Ez),
            np.asarray(g_phys.Hz / g_phys.H0),
            rtol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(g_phys.rho_crit_grid),
            np.asarray(g_phys.rho_crit),
            rtol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(g_h.rho_crit_grid),
            np.asarray(g_phys.rho_crit) / (h * h),
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(g_phys.rho_crit_comoving_grid),
            np.asarray(g_phys.rho_crit) / ((1.0 + np.asarray(g_phys.z)) ** 3),
            rtol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(g_h.rho_crit_comoving_grid),
            np.asarray(g_phys.rho_crit_comoving_grid) / (h * h),
            rtol=1e-14,
        )
        npt.assert_allclose(
            float(g_phys.mean_density0_grid),
            float(g_phys.mean_density0),
            rtol=1e-15,
        )
        npt.assert_allclose(
            float(g_h.mean_density0_grid),
            float(g_phys.mean_density0) / (h * h),
            rtol=1e-14,
        )
        npt.assert_allclose(
            float(g_phys.mean_cb_density0_grid),
            float(g_phys.mean_cb_density0),
            rtol=1e-15,
        )
        npt.assert_allclose(
            float(g_h.mean_cb_density0_grid),
            float(g_phys.mean_cb_density0) / (h * h),
            rtol=1e-14,
        )
        npt.assert_allclose(
            float(g_phys.H0_over_c_grid),
            float(g_phys.H0) / g_phys.c_km_s,
            rtol=1e-15,
        )
        npt.assert_allclose(
            float(g_h.H0_over_c_grid),
            100.0 / g_h.c_km_s,
            rtol=1e-14,
        )
        # Dimensionless product (H0 / c) * chi is strictly h-invariant
        npt.assert_allclose(
            np.asarray(g_h.H0_over_c_grid * g_h.chi),
            np.asarray(g_phys.H0_over_c_grid * g_phys.chi),
            rtol=1e-14,
        )
        # In little-h basis, H0_over_c_grid = 100 / c has exact zero derivative w.r.t. H0
        grad_h0_little_h = jax.grad(lambda h0: g_h.with_overrides(H0=h0).H0_over_c_grid)(
            g_h.H0
        )
        assert float(grad_h0_little_h) == 0.0

    def test_custom_c_km_s_propagates_to_H0_over_c_grid(self):
        enable_x64()
        c_custom = 300000.0
        phys_kw = _make_physical_grid_kwargs(massive_nu=False, c_km_s=c_custom)
        g_phys = CosmologyGrid.from_arrays(**phys_kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            g_h = CosmologyGrid.from_arrays(**_make_little_h_twin_kwargs(phys_kw))

        npt.assert_allclose(
            float(g_phys.H0_over_c_grid), _H0_DEFAULT / c_custom, rtol=1e-15
        )
        npt.assert_allclose(float(g_h.H0_over_c_grid), 100.0 / c_custom, rtol=1e-14)

    @pytest.mark.parametrize("use_cb", [True, False])
    def test_matter_selector_methods_shapes_dtypes_and_values(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        use_cb: bool,
    ):
        g_phys, g_h = grid_pair
        h = float(g_phys.h)
        nz, nk = g_phys.Nz, g_phys.Nk

        for g in (g_phys, g_h):
            rho0 = g.matter_density0_grid(use_cb=use_cb)
            pk = g.matter_pk_grid(use_cb=use_cb)
            om_z = g.matter_omega_z(use_cb=use_cb)
            fb = g.baryon_fraction(use_cb=use_cb)

            assert isinstance(rho0, jax.Array) and rho0.shape == ()
            assert rho0.dtype == jnp.float64
            assert isinstance(pk, jax.Array) and pk.shape == (nk, nz)
            assert pk.dtype == jnp.float64
            assert isinstance(om_z, jax.Array) and om_z.shape == (nz,)
            assert om_z.dtype == jnp.float64
            assert isinstance(fb, jax.Array) and fb.shape == (nz,)
            assert fb.dtype == jnp.float64

            exp_rho0 = g.mean_cb_density0_grid if use_cb else g.mean_density0_grid
            exp_pk = g.pk_cb_grid if use_cb else g.pk_grid
            exp_om = g.Ocb_z if use_cb else g.Om_z
            exp_fb = g.Ob_z / exp_om
            npt.assert_allclose(np.asarray(rho0), np.asarray(exp_rho0), rtol=1e-15)
            npt.assert_allclose(np.asarray(pk), np.asarray(exp_pk), rtol=1e-15)
            npt.assert_allclose(np.asarray(om_z), np.asarray(exp_om), rtol=1e-15)
            npt.assert_allclose(np.asarray(fb), np.asarray(exp_fb), rtol=1e-15)

        # Cross-basis scaling
        npt.assert_allclose(
            float(g_h.matter_density0_grid(use_cb=use_cb)),
            float(g_phys.matter_density0_grid(use_cb=use_cb)) / (h * h),
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(g_h.matter_pk_grid(use_cb=use_cb)),
            np.asarray(g_phys.matter_pk_grid(use_cb=use_cb)) * (h**3),
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(g_h.matter_omega_z(use_cb=use_cb)),
            np.asarray(g_phys.matter_omega_z(use_cb=use_cb)),
            rtol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(g_h.baryon_fraction(use_cb=use_cb)),
            np.asarray(g_phys.baryon_fraction(use_cb=use_cb)),
            rtol=1e-15,
        )

    def test_selector_defaults_are_use_cb_true_and_distinguish_massive_nu(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        massless_grid_pair: tuple[CosmologyGrid, CosmologyGrid],
    ):
        g_mnu, _ = grid_pair
        g_zero, _ = massless_grid_pair

        # Default equals use_cb=True and differs from use_cb=False when mnu > 0
        assert float(g_mnu.matter_density0_grid()) == float(
            g_mnu.matter_density0_grid(use_cb=True)
        )
        assert float(g_mnu.matter_density0_grid(use_cb=True)) != float(
            g_mnu.matter_density0_grid(use_cb=False)
        )
        npt.assert_array_equal(
            np.asarray(g_mnu.matter_pk_grid()),
            np.asarray(g_mnu.matter_pk_grid(use_cb=True)),
        )
        assert not np.allclose(
            np.asarray(g_mnu.matter_pk_grid(use_cb=True)),
            np.asarray(g_mnu.matter_pk_grid(use_cb=False)),
        )
        npt.assert_array_equal(
            np.asarray(g_mnu.matter_omega_z()),
            np.asarray(g_mnu.matter_omega_z(use_cb=True)),
        )
        assert not np.allclose(
            np.asarray(g_mnu.matter_omega_z(use_cb=True)),
            np.asarray(g_mnu.matter_omega_z(use_cb=False)),
        )
        npt.assert_array_equal(
            np.asarray(g_mnu.baryon_fraction()),
            np.asarray(g_mnu.baryon_fraction(use_cb=True)),
        )
        assert not np.allclose(
            np.asarray(g_mnu.baryon_fraction(use_cb=True)),
            np.asarray(g_mnu.baryon_fraction(use_cb=False)),
        )

        # Massless limit: use_cb=True and use_cb=False are identical
        npt.assert_allclose(
            float(g_zero.matter_density0_grid(use_cb=True)),
            float(g_zero.matter_density0_grid(use_cb=False)),
            rtol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(g_zero.matter_pk_grid(use_cb=True)),
            np.asarray(g_zero.matter_pk_grid(use_cb=False)),
            rtol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(g_zero.matter_omega_z(use_cb=True)),
            np.asarray(g_zero.matter_omega_z(use_cb=False)),
            rtol=1e-15,
        )
        npt.assert_allclose(
            np.asarray(g_zero.baryon_fraction(use_cb=True)),
            np.asarray(g_zero.baryon_fraction(use_cb=False)),
            rtol=1e-15,
        )

    @pytest.mark.parametrize("use_cb", [True, False])
    def test_baryon_fraction_double_where_ad_safety_and_immutability(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid], use_cb: bool
    ):
        g_phys, _ = grid_pair

        # Immutability check on frozen dataclass
        with pytest.raises(FrozenInstanceError):
            g_phys.use_little_h = True  # type: ignore[misc]

        # Build pytree-unflattened grids with invalid denominator (0.0) and
        # invalid numerator (NaN / Inf) slots to verify double-jnp.where AD
        # safety for BOTH use_cb=True (Ocb_z) and use_cb=False (Om_z) w.r.t.
        # both Ob_z and denominator without NaN leakage to valid siblings.
        children, treedef = jax.tree_util.tree_flatten(g_phys)
        field_names = [f.name for f in g_phys.__dataclass_fields__.values()][
            : len(children)
        ]
        ob_idx = field_names.index("Ob_z")
        denom_name = "Ocb_z" if use_cb else "Om_z"
        denom_idx = field_names.index(denom_name)

        def loss_valid_bins(ob_z: jax.Array, denom_z: jax.Array) -> jax.Array:
            new_children = list(children)
            new_children[ob_idx] = ob_z
            new_children[denom_idx] = denom_z
            g_tmp = jax.tree_util.tree_unflatten(treedef, new_children)
            fb = g_tmp.baryon_fraction(use_cb=use_cb)
            valid = (denom_z > 0.0) & jnp.isfinite(denom_z) & jnp.isfinite(ob_z)
            return jnp.sum(jnp.where(valid, fb, 0.0))

        # Case 1: non-positive denominator in bin 0; valid bins 1, 2
        denom_bad = jnp.array([0.0, 0.65, 0.85], dtype=jnp.float64)
        new_children = list(children)
        new_children[denom_idx] = denom_bad
        g_bad = jax.tree_util.tree_unflatten(treedef, new_children)
        fb_bad = g_bad.baryon_fraction(use_cb=use_cb)
        assert bool(jnp.isnan(fb_bad[0]))
        assert bool(jnp.all(jnp.isfinite(fb_bad[1:])))

        grad_ob, grad_denom = jax.grad(loss_valid_bins, argnums=(0, 1))(
            g_phys.Ob_z, denom_bad
        )
        assert grad_ob.shape == g_phys.Ob_z.shape and grad_ob.dtype == jnp.float64
        assert grad_denom.shape == denom_bad.shape and grad_denom.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(grad_ob)))
        assert bool(jnp.all(jnp.isfinite(grad_denom)))
        assert float(grad_ob[0]) == 0.0
        assert float(grad_denom[0]) == 0.0
        npt.assert_allclose(
            np.asarray(grad_ob[1:]), 1.0 / np.asarray(denom_bad[1:]), rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(grad_denom[1:]),
            -np.asarray(g_phys.Ob_z[1:]) / (np.asarray(denom_bad[1:]) ** 2),
            rtol=1e-14,
        )

        # Case 2: non-finite Ob_z in bin 0 (inf) alongside valid bins 1, 2
        ob_bad = jnp.array([jnp.inf, 0.09, 0.12], dtype=jnp.float64)
        denom_ok = jnp.array([0.45, 0.65, 0.85], dtype=jnp.float64)
        new_children_ob = list(children)
        new_children_ob[ob_idx] = ob_bad
        new_children_ob[denom_idx] = denom_ok
        fb_ob_bad = jax.tree_util.tree_unflatten(treedef, new_children_ob).baryon_fraction(
            use_cb=use_cb
        )
        assert bool(jnp.isnan(fb_ob_bad[0]))
        assert bool(jnp.all(jnp.isfinite(fb_ob_bad[1:])))

        grad_ob2, grad_denom2 = jax.grad(loss_valid_bins, argnums=(0, 1))(
            ob_bad, denom_ok
        )
        assert bool(jnp.all(jnp.isfinite(grad_ob2)))
        assert bool(jnp.all(jnp.isfinite(grad_denom2)))
        assert float(grad_ob2[0]) == 0.0
        assert float(grad_denom2[0]) == 0.0
        npt.assert_allclose(
            np.asarray(grad_ob2[1:]), 1.0 / np.asarray(denom_ok[1:]), rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(grad_denom2[1:]),
            -np.asarray(ob_bad[1:]) / (np.asarray(denom_ok[1:]) ** 2),
            rtol=1e-14,
        )

    def test_accessors_jit_vmap_and_eval_shape(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid]
    ):
        for g in grid_pair:

            def bundle(gr: CosmologyGrid) -> tuple[jax.Array, ...]:
                return (
                    gr.density_h_factor,
                    gr.Mh_msun,
                    gr.log10Mh_msun,
                    gr.k_mpc_inv,
                    gr.chi_mpc,
                    gr.dchi_dz_mpc,
                    gr.rho_crit_grid,
                    gr.rho_crit_comoving_grid,
                    gr.mean_density0_grid,
                    gr.mean_cb_density0_grid,
                    gr.H0_over_c_grid,
                    gr.Ez,
                    gr.matter_density0_grid(use_cb=True),
                    gr.matter_density0_grid(use_cb=False),
                    gr.matter_pk_grid(use_cb=True),
                    gr.matter_pk_grid(use_cb=False),
                    gr.matter_omega_z(use_cb=True),
                    gr.matter_omega_z(use_cb=False),
                    gr.baryon_fraction(use_cb=True),
                    gr.baryon_fraction(use_cb=False),
                )

            eager = bundle(g)
            jitted = jax.jit(bundle)(g)
            shapes = jax.eval_shape(bundle, g)
            for e, j, s in zip(eager, jitted, shapes, strict=True):
                npt.assert_allclose(np.asarray(j), np.asarray(e), rtol=1e-14)
                assert s.shape == e.shape
                assert s.dtype == jnp.float64

            # vmap over batched CosmologyGrid pytrees (both via with_overrides
            # and directly over stacked pytree leaves)
            scales = jnp.array([0.9, 1.0, 1.15], dtype=jnp.float64)
            vmapped = jax.vmap(
                lambda sc: bundle(g.with_overrides(Hz=g.Hz * sc, rho_crit=g.rho_crit * sc))
            )(scales)
            for i, sc in enumerate(scales):
                ref = bundle(g.with_overrides(Hz=g.Hz * sc, rho_crit=g.rho_crit * sc))
                for vm_arr, ref_arr in zip(vmapped, ref, strict=True):
                    npt.assert_allclose(
                        np.asarray(vm_arr[i]), np.asarray(ref_arr), rtol=1e-14
                    )

            stacked = jax.tree_util.tree_map(lambda x: jnp.stack([x, x], axis=0), g)
            vm_stacked = jax.vmap(bundle)(stacked)
            for vm_arr, e_arr in zip(vm_stacked, eager, strict=True):
                assert vm_arr.shape == (2, *e_arr.shape)
                assert vm_arr.dtype == jnp.float64
                npt.assert_allclose(np.asarray(vm_arr[0]), np.asarray(e_arr), rtol=1e-15)


# ===========================================================================
# 2. Strict static bool type enforcement on use_cb
# ===========================================================================


_INVALID_BOOL_VALUES = [
    0,
    1,
    "cb",
    "",
    "True",
    None,
    1.0,
    [True],
    np.bool_(True),
    np.bool_(False),
]


class TestStrictStaticBoolEnforcement:
    @pytest.mark.parametrize(
        "method_name",
        [
            "matter_density0_grid",
            "matter_pk_grid",
            "matter_omega_z",
            "baryon_fraction",
        ],
    )
    @pytest.mark.parametrize("bad_val", _INVALID_BOOL_VALUES)
    def test_non_bool_use_cb_raises_type_error(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        method_name: str,
        bad_val,
    ):
        g_phys, _ = grid_pair
        method = getattr(g_phys, method_name)
        with pytest.raises(TypeError, match="use_cb must be a bool"):
            method(use_cb=bad_val)

    @pytest.mark.parametrize(
        "method_name",
        [
            "matter_density0_grid",
            "matter_pk_grid",
            "matter_omega_z",
            "baryon_fraction",
        ],
    )
    def test_jax_bool_array_use_cb_raises_type_error(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        method_name: str,
    ):
        g_phys, _ = grid_pair
        method = getattr(g_phys, method_name)
        for arr_val in (jnp.array(True), jnp.array(False)):
            with pytest.raises(TypeError, match="use_cb must be a bool"):
                method(use_cb=arr_val)

    @pytest.mark.parametrize(
        "method_name",
        [
            "matter_density0_grid",
            "matter_pk_grid",
            "matter_omega_z",
            "baryon_fraction",
        ],
    )
    def test_use_cb_is_keyword_only(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        method_name: str,
    ):
        g_phys, _ = grid_pair
        method = getattr(g_phys, method_name)
        with pytest.raises(TypeError):
            method(True)

    @pytest.mark.parametrize("bad_val", [0, 1, "cb", None, jnp.array(True)])
    def test_halo_structure_propagates_non_bool_use_cb_type_error(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        bad_val,
    ):
        g_phys, _ = grid_pair
        r_lag = lagrangian_radius(g_phys)

        with pytest.raises(TypeError, match="use_cb must be a bool"):
            lagrangian_radius(g_phys, use_cb=bad_val)
        with pytest.raises(TypeError, match="use_cb must be a bool"):
            sigma_R(r_lag, g_phys, use_cb=bad_val)
        with pytest.raises(TypeError, match="use_cb must be a bool"):
            sigma_R_and_dln_sigma_dlnM(r_lag, g_phys, use_cb=bad_val)
        with pytest.raises(TypeError, match="use_cb must be a bool"):
            peak_height_nu(g_phys, use_cb=bad_val)
        with pytest.raises(TypeError, match="use_cb must be a bool"):
            tinker08_hmf(g_phys, use_cb=bad_val)
        with pytest.raises(TypeError, match="use_cb must be a bool"):
            diemer_kravtsov_concentration(g_phys, use_cb=bad_val)
        with pytest.raises(TypeError, match="use_cb must be a bool"):
            compute_halo_structure(g_phys, use_cb=bad_val)

    @pytest.mark.parametrize(
        "bad_flag",
        ["False", "True", 0, 1, None, np.bool_(False), np.bool_(True)],
    )
    def test_non_bool_use_little_h_raises_type_error(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        bad_flag,
    ):
        g_phys, _ = grid_pair
        kw = _make_physical_grid_kwargs(massive_nu=False)
        kw["use_little_h"] = bad_flag

        with pytest.raises(TypeError, match="use_little_h must be a bool"):
            Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                use_little_h=bad_flag,
            )
        with pytest.raises(TypeError, match="use_little_h must be a bool"):
            CosmologyGrid.from_arrays(**kw)
        with pytest.raises(TypeError, match="use_little_h must be a bool"):
            g_phys.with_overrides(use_little_h=bad_flag)

    def test_jax_bool_array_use_little_h_raises_type_error(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid]
    ):
        g_phys, _ = grid_pair
        for arr_flag in (jnp.array(False), jnp.array(True)):
            kw = _make_physical_grid_kwargs(massive_nu=False)
            kw["use_little_h"] = arr_flag
            with pytest.raises(TypeError, match="use_little_h must be a bool"):
                Cosmology(
                    _TINY_ZS,
                    _TINY_KS,
                    _TINY_MH,
                    preset="planck18_massless",
                    use_little_h=arr_flag,
                )
            with pytest.raises(TypeError, match="use_little_h must be a bool"):
                CosmologyGrid.from_arrays(**kw)
            with pytest.raises(TypeError, match="use_little_h must be a bool"):
                g_phys.with_overrides(use_little_h=arr_flag)


# ===========================================================================
# 3. Concrete validation in CosmologyGrid.from_arrays & jit tracer-safety
# ===========================================================================


class TestCosmologyGridConcreteValidationAndTracerSafety:
    @pytest.mark.parametrize(
        "bad_z",
        [
            [-1.0, 0.5, 1.0],
            [-1.5, 0.5, 1.0],
            [np.nan, 0.5, 1.0],
            [0.2, np.inf, 1.0],
            [0.2, -np.inf, 1.0],
        ],
    )
    def test_invalid_z_raises_value_error(self, bad_z):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=False)
        kw["z"] = np.array(bad_z, dtype=np.float64)
        with pytest.raises(ValueError, match="CosmologyGrid\\.z must be finite and > -1"):
            CosmologyGrid.from_arrays(**kw)

    def test_valid_negative_z_above_minus_one_and_zero_Ob_z_accepted(self):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=False)
        kw["z"] = np.array([-0.25, 0.0, 0.5], dtype=np.float64)
        kw["Ob_z"] = np.array([0.0, 0.05, 0.1], dtype=np.float64)
        g = CosmologyGrid.from_arrays(**kw)
        assert g.Nz == 3
        assert float(g.baryon_fraction(use_cb=True)[0]) == 0.0
        assert bool(jnp.all(jnp.isfinite(g.rho_crit_comoving_grid)))

    @pytest.mark.parametrize(
        "bad_ob",
        [
            [-1e-6, 0.05, 0.1],
            [0.05, np.nan, 0.1],
            [0.05, np.inf, 0.1],
            [0.05, -np.inf, 0.1],
        ],
    )
    def test_invalid_Ob_z_raises_value_error(self, bad_ob):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=False)
        kw["Ob_z"] = np.array(bad_ob, dtype=np.float64)
        with pytest.raises(
            ValueError, match="CosmologyGrid\\.Ob_z must be finite and >= 0"
        ):
            CosmologyGrid.from_arrays(**kw)

    @pytest.mark.parametrize(
        "bad_om",
        [
            [0.0, 0.5, 0.8],
            [-0.1, 0.5, 0.8],
            [0.3, np.nan, 0.8],
            [0.3, np.inf, 0.8],
            [0.3, -np.inf, 0.8],
        ],
    )
    def test_invalid_Om_z_raises_value_error(self, bad_om):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=False)
        kw["Om_z"] = np.array(bad_om, dtype=np.float64)
        with pytest.raises(
            ValueError,
            match="CosmologyGrid\\.Om_z must be finite and strictly positive",
        ):
            CosmologyGrid.from_arrays(**kw)

    @pytest.mark.parametrize(
        "bad_rho",
        [
            [0.0, 2e11, 4e11],
            [-1e11, 2e11, 4e11],
            [1e11, np.nan, 4e11],
            [1e11, np.inf, 4e11],
            [1e11, -np.inf, 4e11],
        ],
    )
    def test_invalid_rho_crit_raises_value_error(self, bad_rho):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=False)
        kw["rho_crit"] = np.array(bad_rho, dtype=np.float64)
        with pytest.raises(
            ValueError,
            match="CosmologyGrid\\.rho_crit must be finite and strictly positive",
        ):
            CosmologyGrid.from_arrays(**kw)

    @pytest.mark.parametrize(
        ("field", "bad_value", "pattern"),
        [
            ("k", np.array([1e-2, np.nan, 0.1, 0.5, 2.0, 10.0]), "CosmologyGrid\\.k"),
            ("Mh", np.array([1e11, np.inf, 1e13, 1e14]), "CosmologyGrid\\.Mh"),
            ("chi", np.array([800.0, np.nan, 3000.0]), "CosmologyGrid\\.chi"),
            ("Hz", np.array([70.0, np.inf, 150.0]), "CosmologyGrid\\.Hz"),
            ("H0", np.nan, "CosmologyGrid\\.H0"),
            ("Om0", np.inf, "CosmologyGrid\\.Om0"),
            ("Ocb0", np.nan, "CosmologyGrid\\.Ocb0"),
            ("Onu0", np.nan, "CosmologyGrid\\.Onu0"),
            ("mean_density0", np.nan, "CosmologyGrid\\.mean_density0"),
            ("mean_cb_density0", np.inf, "CosmologyGrid\\.mean_cb_density0"),
            ("Ocb_z", np.array([0.4, np.nan, 0.8]), "CosmologyGrid\\.Ocb_z"),
            ("Onu_z", np.array([0.002, np.inf, 0.004]), "CosmologyGrid\\.Onu_z"),
            ("mnu", np.nan, "CosmologyGrid\\.mnu"),
        ],
    )
    def test_non_finite_values_on_all_validated_fields_raise_value_error(
        self, field: str, bad_value, pattern: str
    ):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=True)
        kw[field] = bad_value
        with pytest.raises(ValueError, match=pattern):
            CosmologyGrid.from_arrays(**kw)

    @pytest.mark.parametrize("bad_c", [0.0, -299792.458, np.nan, np.inf, -np.inf])
    def test_invalid_c_km_s_raises_value_error(self, bad_c: float):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=False, c_km_s=bad_c)
        with pytest.raises(
            ValueError,
            match="CosmologyGrid\\.c_km_s must be finite and strictly positive",
        ):
            CosmologyGrid.from_arrays(**kw)

    def test_Ocb_z_exceeding_Om_z_raises_value_error(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid]
    ):
        enable_x64()
        g_phys, _ = grid_pair
        kw = _make_physical_grid_kwargs(massive_nu=True)
        kw["Ocb_z"] = np.asarray(kw["Om_z"], dtype=np.float64) * 1.05
        kw["Onu_z"] = np.full(kw["z"].size, 0.002, dtype=np.float64)
        with pytest.raises(ValueError, match="CosmologyGrid\\.Ocb_z must be <= Om_z"):
            CosmologyGrid.from_arrays(**kw)

        with pytest.raises(ValueError, match="CosmologyGrid\\.Ocb_z must be <= Om_z"):
            g_phys.with_overrides(Ocb_z=g_phys.Om_z * 1.05)

    def test_mixed_traced_and_bad_concrete_validation_still_raises(self):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=True)
        bad_rho = np.array([-1.0, 2e11, 4e11], dtype=np.float64)

        def build_traced_z_bad_rho(z_traced: jax.Array) -> CosmologyGrid:
            d = dict(kw)
            d["z"] = z_traced
            d["rho_crit"] = bad_rho
            return CosmologyGrid.from_arrays(**d)

        with pytest.raises(
            ValueError,
            match="CosmologyGrid\\.rho_crit must be finite and strictly positive",
        ):
            jax.jit(build_traced_z_bad_rho)(jnp.asarray(kw["z"], dtype=jnp.float64))

        # Also check traced chi alongside concrete invalid Ocb_z > Om_z
        def build_traced_chi_bad_ocb(chi_traced: jax.Array) -> CosmologyGrid:
            d = dict(kw)
            d["chi"] = chi_traced
            d["Ocb_z"] = np.asarray(kw["Om_z"], dtype=np.float64) * 1.1
            return CosmologyGrid.from_arrays(**d)

        with pytest.raises(ValueError, match="CosmologyGrid\\.Ocb_z must be <= Om_z"):
            jax.jit(build_traced_chi_bad_ocb)(jnp.asarray(kw["chi"], dtype=jnp.float64))

    def test_from_arrays_is_tracer_safe_under_jit_grad_and_vmap(self):
        enable_x64()
        kw = _make_physical_grid_kwargs(massive_nu=True)
        traced_keys = [
            "z",
            "k",
            "Mh",
            "chi",
            "Hz",
            "H0",
            "Om0",
            "Ode0",
            "Ob_z",
            "Om_z",
            "rho_crit",
            "mean_density0",
            "pk_grid",
            "pk_cb_grid",
            "dlnpk_dlnk",
            "hmf_grid",
            "Ocb0",
            "Onu0",
            "Ocb_z",
            "Onu_z",
            "mean_cb_density0",
            "mnu",
        ]
        traced_inputs = tuple(jnp.asarray(kw[k], dtype=jnp.float64) for k in traced_keys)

        def build_from_traced(*vals: jax.Array) -> CosmologyGrid:
            d = dict(zip(traced_keys, vals, strict=True))
            return CosmologyGrid.from_arrays(**d, use_little_h=False)

        eager_grid = build_from_traced(*traced_inputs)
        jit_grid = jax.jit(build_from_traced)(*traced_inputs)

        for e_leaf, j_leaf in zip(
            jax.tree_util.tree_leaves(eager_grid),
            jax.tree_util.tree_leaves(jit_grid),
            strict=True,
        ):
            npt.assert_allclose(np.asarray(j_leaf), np.asarray(e_leaf), rtol=1e-15)
            assert j_leaf.dtype == jnp.float64

        # Explicit jax.vmap over batched CosmologyGrid.from_arrays calls
        scales = jnp.array([0.85, 1.0, 1.2], dtype=jnp.float64)
        hz_batch = scales[:, None] * jnp.asarray(kw["Hz"], dtype=jnp.float64)[None, :]
        rho_batch = (scales[:, None] ** 2) * jnp.asarray(
            kw["rho_crit"], dtype=jnp.float64
        )[None, :]

        def build_vmapped(hz_i: jax.Array, rho_i: jax.Array) -> CosmologyGrid:
            d = dict(kw)
            d["Hz"] = hz_i
            d["rho_crit"] = rho_i
            return CosmologyGrid.from_arrays(**d)

        vm_grid = jax.vmap(build_vmapped)(hz_batch, rho_batch)
        assert vm_grid.Hz.shape == (3, kw["z"].size)
        assert vm_grid.rho_crit.shape == (3, kw["z"].size)
        for i in range(3):
            ref_i = build_vmapped(hz_batch[i], rho_batch[i])
            npt.assert_allclose(
                np.asarray(vm_grid.Ez[i]), np.asarray(ref_i.Ez), rtol=1e-14
            )
            npt.assert_allclose(
                np.asarray(vm_grid.rho_crit_comoving_grid[i]),
                np.asarray(ref_i.rho_crit_comoving_grid),
                rtol=1e-14,
            )
            npt.assert_allclose(
                np.asarray(vm_grid.dchi_dz[i]), np.asarray(ref_i.dchi_dz), rtol=1e-14
            )

        # Gradient through traced CosmologyGrid.from_arrays + accessors
        def scalar_obj(
            z: jax.Array,
            hz: jax.Array,
            ob_z: jax.Array,
            ocb_z: jax.Array,
            rho_c: jax.Array,
        ) -> jax.Array:
            g = CosmologyGrid.from_arrays(
                z=z,
                k=kw["k"],
                Mh=kw["Mh"],
                chi=kw["chi"],
                Hz=hz,
                H0=kw["H0"],
                Om0=kw["Om0"],
                Ode0=kw["Ode0"],
                Ob_z=ob_z,
                Om_z=kw["Om_z"],
                Ocb0=kw["Ocb0"],
                Onu0=kw["Onu0"],
                Ocb_z=ocb_z,
                Onu_z=kw["Onu_z"],
                rho_crit=rho_c,
                mean_density0=kw["mean_density0"],
                mean_cb_density0=kw["mean_cb_density0"],
                pk_grid=kw["pk_grid"],
                pk_cb_grid=kw["pk_cb_grid"],
                dlnpk_dlnk=kw["dlnpk_dlnk"],
                hmf_grid=kw["hmf_grid"],
                mnu=kw["mnu"],
                use_little_h=False,
            )
            return jnp.sum(g.Ez + g.baryon_fraction(use_cb=True) + g.rho_crit_comoving_grid * 1e-11)

        grads = jax.jit(jax.grad(scalar_obj, argnums=(0, 1, 2, 3, 4)))(
            jnp.asarray(kw["z"]),
            jnp.asarray(kw["Hz"]),
            jnp.asarray(kw["Ob_z"]),
            jnp.asarray(kw["Ocb_z"]),
            jnp.asarray(kw["rho_crit"]),
        )
        for gr in grads:
            assert gr.dtype == jnp.float64
            assert bool(jnp.all(jnp.isfinite(gr)))


# ===========================================================================
# 4. use_little_h=True UserWarning lifecycle & stacklevel contract
# ===========================================================================


class TestUseLittleHWarningContract:
    def test_cosmology_init_emits_warning_at_caller_frame_and_no_duplicate_on_to_jax_grid(
        self,
    ):
        custom_hmf = np.full((_TINY_MH.size, _TINY_ZS.size), 1e-4, dtype=np.float64)

        # use_little_h=False on massless preset emits ZERO warnings
        with warnings.catch_warnings(record=True) as caught_phys:
            warnings.simplefilter("always")
            cosmo_phys = Cosmology(
                _TINY_ZS,
                _TINY_KS,
                _TINY_MH,
                preset="planck18_massless",
                use_little_h=False,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )
        assert caught_phys == []

        # use_little_h=True emits exactly one UserWarning pointing to this caller frame
        with warnings.catch_warnings(record=True) as caught_h:
            warnings.simplefilter("always")
            call_line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
            cosmo_h = Cosmology(
                _TINY_ZS,
                _TINY_KS / cosmo_phys.h,
                _TINY_MH * cosmo_phys.h,
                preset="planck18_massless",
                use_little_h=True,
                hmf_grid=custom_hmf,
                camb_kmax=_FAST_KMAX,
            )

        little_h_warns = [
            w
            for w in caught_h
            if issubclass(w.category, UserWarning) and "use_little_h=True" in str(w.message)
        ]
        assert len(little_h_warns) == 1
        assert Path(little_h_warns[0].filename).resolve() == Path(__file__).resolve()
        assert little_h_warns[0].lineno == call_line

        # to_jax_grid() and CosmologyGrid.from_cosmology() emit ZERO duplicate warnings
        with warnings.catch_warnings(record=True) as caught_to_jax:
            warnings.simplefilter("always")
            g1 = cosmo_h.to_jax_grid()
            g2 = CosmologyGrid.from_cosmology(cosmo_h)
        assert caught_to_jax == []
        assert g1.use_little_h is True
        assert g2.use_little_h is True

    def test_from_arrays_warns_once_at_caller_frame(self):
        enable_x64()
        phys_kw = _make_physical_grid_kwargs(massive_nu=False)
        h_kw = _make_little_h_twin_kwargs(phys_kw)

        with warnings.catch_warnings(record=True) as caught_phys:
            warnings.simplefilter("always")
            _ = CosmologyGrid.from_arrays(**phys_kw)
        assert caught_phys == []

        with warnings.catch_warnings(record=True) as caught_h:
            warnings.simplefilter("always")
            call_line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
            g_h = CosmologyGrid.from_arrays(**h_kw)

        assert g_h.use_little_h is True
        assert len(caught_h) == 1
        assert issubclass(caught_h[0].category, UserWarning)
        assert "use_little_h=True" in str(caught_h[0].message)
        assert Path(caught_h[0].filename).resolve() == Path(__file__).resolve()
        assert caught_h[0].lineno == call_line

    def test_invalid_little_h_construction_emits_zero_warnings(self):
        enable_x64()
        h_kw = _make_little_h_twin_kwargs(_make_physical_grid_kwargs(massive_nu=False))

        # Invalid Cosmology(..., use_little_h=True, ...) raises with ZERO warnings
        with warnings.catch_warnings(record=True) as caught_cosmo:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="Unknown cosmology preset"):
                Cosmology(
                    _TINY_ZS,
                    _TINY_KS,
                    _TINY_MH,
                    preset="nonexistent_preset",
                    use_little_h=True,
                )
            with pytest.raises(ValueError, match="Custom hmf_grid expected shape"):
                Cosmology(
                    _TINY_ZS,
                    _TINY_KS,
                    _TINY_MH,
                    preset="planck18_massless",
                    use_little_h=True,
                    hmf_grid=np.ones((2, 2), dtype=np.float64),
                )
            with pytest.raises(ValueError, match="mnu must be finite and >= 0"):
                Cosmology(
                    _TINY_ZS,
                    _TINY_KS,
                    _TINY_MH,
                    preset="planck18_massless",
                    mnu=-0.1,
                    use_little_h=True,
                )
        assert caught_cosmo == [], f"Unexpected warnings on failed Cosmology: {caught_cosmo}"

        # Invalid CosmologyGrid.from_arrays(..., use_little_h=True, ...) raises with ZERO warnings
        with warnings.catch_warnings(record=True) as caught_grid:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="CosmologyGrid\\.dchi_dz expected shape"):
                CosmologyGrid.from_arrays(
                    **h_kw, dchi_dz=np.ones(h_kw["z"].size + 1, dtype=np.float64)
                )
            with pytest.raises(ValueError, match="CosmologyGrid\\.geom_factor expected shape"):
                CosmologyGrid.from_arrays(
                    **h_kw, geom_factor=np.ones(h_kw["z"].size + 1, dtype=np.float64)
                )
            with pytest.raises(ValueError, match="Quadrature weight shapes mismatch"):
                CosmologyGrid.from_arrays(
                    **h_kw, w_z=np.ones(h_kw["z"].size + 1, dtype=np.float64)
                )
            bad_rho_kw = dict(h_kw)
            bad_rho_kw["rho_crit"] = np.array([-1.0, 2e11, 4e11], dtype=np.float64)
            with pytest.raises(ValueError, match="CosmologyGrid\\.rho_crit"):
                CosmologyGrid.from_arrays(**bad_rho_kw)
        assert caught_grid == [], f"Unexpected warnings on failed from_arrays: {caught_grid}"

    def test_with_overrides_use_little_h_switch_missing_h_fields_raises(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid]
    ):
        g_phys, g_h = grid_pair
        required_h_fields = ("k", "Mh", "chi", "pk_grid", "pk_cb_grid", "hmf_grid")
        h_overrides = {f: getattr(g_h, f) for f in required_h_fields}
        phys_overrides = {f: getattr(g_phys, f) for f in required_h_fields}

        # Omitting all 6 fields on False -> True or True -> False raises with ZERO warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="Changing use_little_h.*missing"):
                g_phys.with_overrides(use_little_h=True)
            with pytest.raises(ValueError, match="Changing use_little_h.*missing"):
                g_h.with_overrides(use_little_h=False)

            # Omitting any single one of the 6 fields raises and names that field
            for omitted in required_h_fields:
                partial_h = {k: v for k, v in h_overrides.items() if k != omitted}
                with pytest.raises(ValueError, match=omitted):
                    g_phys.with_overrides(use_little_h=True, **partial_h)

                partial_phys = {
                    k: v for k, v in phys_overrides.items() if k != omitted
                }
                with pytest.raises(ValueError, match=omitted):
                    g_h.with_overrides(use_little_h=False, **partial_phys)
        assert caught == [], f"Unexpected warnings on rejected basis switch: {caught}"

    def test_with_overrides_warning_transitions(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid]
    ):
        g_phys, g_h = grid_pair
        h_fields = {
            "k": g_h.k,
            "Mh": g_h.Mh,
            "chi": g_h.chi,
            "pk_grid": g_h.pk_grid,
            "pk_cb_grid": g_h.pk_cb_grid,
            "hmf_grid": g_h.hmf_grid,
        }
        phys_fields = {
            "k": g_phys.k,
            "Mh": g_phys.Mh,
            "chi": g_phys.chi,
            "pk_grid": g_phys.pk_grid,
            "pk_cb_grid": g_phys.pk_cb_grid,
            "hmf_grid": g_phys.hmf_grid,
        }

        # False -> True (with all 6 converted h-dependent fields): emits ONE UserWarning at caller frame
        with warnings.catch_warnings(record=True) as caught_f2t:
            warnings.simplefilter("always")
            call_line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
            g_switched = g_phys.with_overrides(use_little_h=True, **h_fields)

        assert g_switched.use_little_h is True
        assert len(caught_f2t) == 1
        assert issubclass(caught_f2t[0].category, UserWarning)
        assert "use_little_h=True" in str(caught_f2t[0].message)
        assert Path(caught_f2t[0].filename).resolve() == Path(__file__).resolve()
        assert caught_f2t[0].lineno == call_line

        # True -> True (both implicit and explicit): ZERO warnings
        with warnings.catch_warnings(record=True) as caught_t2t:
            warnings.simplefilter("always")
            g_t2t_implicit = g_h.with_overrides(Hz=g_h.Hz * 1.01)
            g_t2t_explicit = g_h.with_overrides(use_little_h=True, Hz=g_h.Hz * 1.02)
        assert caught_t2t == []
        assert g_t2t_implicit.use_little_h is True
        assert g_t2t_explicit.use_little_h is True

        # False -> False (both implicit and explicit): ZERO warnings
        with warnings.catch_warnings(record=True) as caught_f2f:
            warnings.simplefilter("always")
            g_f2f_implicit = g_phys.with_overrides(Hz=g_phys.Hz * 1.01)
            g_f2f_explicit = g_phys.with_overrides(use_little_h=False, Hz=g_phys.Hz * 1.02)
        assert caught_f2f == []
        assert g_f2f_implicit.use_little_h is False
        assert g_f2f_explicit.use_little_h is False

        # True -> False (with all 6 converted physical fields): ZERO warnings
        with warnings.catch_warnings(record=True) as caught_t2f:
            warnings.simplefilter("always")
            g_t2f = g_h.with_overrides(use_little_h=False, **phys_fields)
        assert caught_t2f == []
        assert g_t2f.use_little_h is False

    def test_zero_warnings_under_jit_grad_vmap_eval_shape_and_pytree_roundtrip(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid]
    ):
        _, g_h = grid_pair
        assert g_h.use_little_h is True

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # 1. Pytree flatten / unflatten / tree_map
            children, aux = jax.tree_util.tree_flatten(g_h)
            g_rt = jax.tree_util.tree_unflatten(aux, children)
            g_mapped = jax.tree_util.tree_map(lambda x: x * 1.0, g_h)
            assert g_rt.use_little_h is True
            assert g_mapped.use_little_h is True

            # 2. jax.jit
            jit_out = jax.jit(
                lambda g: (
                    g.Mh_msun,
                    g.rho_crit_comoving_grid,
                    g.H0_over_c_grid,
                    g.baryon_fraction(use_cb=True),
                )
            )(g_h)
            assert all(bool(jnp.all(jnp.isfinite(a))) for a in jit_out)

            # 3. jax.grad (both w.r.t. pytree and via with_overrides True -> True)
            g_grad = jax.grad(
                lambda g: jnp.sum(g.Mh_msun) + jnp.sum(g.rho_crit_comoving_grid) * 1e-11
            )(g_h)
            assert isinstance(g_grad, CosmologyGrid)
            h0_grad = jax.grad(
                lambda h0: jnp.sum(g_h.with_overrides(H0=h0).chi_mpc)
            )(g_h.H0)
            assert bool(jnp.isfinite(h0_grad))

            # 4. jax.vmap (over scalar perturbation and over stacked pytree)
            scales = jnp.array([0.9, 1.0, 1.1], dtype=jnp.float64)
            vm_ez = jax.vmap(lambda s: g_h.with_overrides(Hz=g_h.Hz * s).Ez)(scales)
            assert vm_ez.shape == (3, g_h.Nz)

            stacked_h = jax.tree_util.tree_map(
                lambda x: jnp.stack([x, x], axis=0), g_h
            )
            vm_mh = jax.vmap(lambda g: g.Mh_msun)(stacked_h)
            assert vm_mh.shape == (2, g_h.NMh)

            # 5. jax.eval_shape
            ev = jax.eval_shape(
                lambda g: (g.Mh_msun, g.rho_crit_grid, g.matter_pk_grid(use_cb=True)),
                g_h,
            )
            assert ev[0].shape == (g_h.NMh,) and ev[0].dtype == jnp.float64
            assert ev[1].shape == (g_h.Nz,) and ev[1].dtype == jnp.float64
            assert ev[2].shape == (g_h.Nk, g_h.Nz) and ev[2].dtype == jnp.float64

        assert caught == [], f"Unexpected warnings during JAX transforms: {caught}"


# ===========================================================================
# 5. halo.structure: _density_h_factor removed & jit/vmap on both h conventions
# ===========================================================================


class TestHaloStructureRemovalAndLittleHExecution:
    def test_density_h_factor_removed_from_halo_structure(self):
        assert not hasattr(structure_mod, "_density_h_factor")
        assert "_density_h_factor" not in dir(structure_mod)

        src_path = Path(structure_mod.__file__).resolve()
        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(src_path))
        defined_names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        assert "_density_h_factor" not in defined_names
        assert "_density_h_factor" not in source

    @pytest.mark.parametrize("grid_idx", [0, 1], ids=["use_little_h=False", "use_little_h=True"])
    @pytest.mark.parametrize("use_cb", [True, False])
    @pytest.mark.parametrize("delta_wrt", ["mean", "crit"])
    def test_halo_structure_functions_jit_vmap_and_eval_shape(
        self,
        grid_pair: tuple[CosmologyGrid, CosmologyGrid],
        grid_idx: int,
        use_cb: bool,
        delta_wrt: str,
    ):
        g = grid_pair[grid_idx]
        nm, nz = g.NMh, g.Nz
        scales = jnp.array([0.85, 1.0, 1.15], dtype=jnp.float64)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            if delta_wrt == "mean":
                # lagrangian_radius
                rl_eager = lagrangian_radius(g, use_cb=use_cb)
                rl_jit = jax.jit(lambda gr: lagrangian_radius(gr, use_cb=use_cb))(g)
                rl_vm = jax.vmap(
                    lambda s: lagrangian_radius(
                        g.with_overrides(Mh=g.Mh * s), use_cb=use_cb
                    )
                )(scales)
                rl_ev = jax.eval_shape(
                    lambda gr: lagrangian_radius(gr, use_cb=use_cb), g
                )
                assert rl_eager.shape == (nm,) and rl_eager.dtype == jnp.float64
                assert rl_ev.shape == (nm,) and rl_ev.dtype == jnp.float64
                npt.assert_allclose(np.asarray(rl_jit), np.asarray(rl_eager), rtol=1e-14)
                for i, s in enumerate(scales):
                    ref = lagrangian_radius(g.with_overrides(Mh=g.Mh * s), use_cb=use_cb)
                    npt.assert_allclose(np.asarray(rl_vm[i]), np.asarray(ref), rtol=1e-14)

                # r_delta (comoving and physical)
                for comoving in (True, False):
                    rd_eager = r_delta(g, delta_h=200.0, comoving_radius=comoving)
                    rd_jit = jax.jit(
                        lambda gr, c=comoving: r_delta(
                            gr, delta_h=200.0, comoving_radius=c
                        )
                    )(g)
                    rd_vm = jax.vmap(
                        lambda s, c=comoving: r_delta(
                            g.with_overrides(rho_crit=g.rho_crit * s),
                            delta_h=200.0,
                            comoving_radius=c,
                        )
                    )(scales)
                    assert rd_eager.shape == (nm, nz) and rd_eager.dtype == jnp.float64
                    npt.assert_allclose(
                        np.asarray(rd_jit), np.asarray(rd_eager), rtol=1e-14
                    )
                    for i, s in enumerate(scales):
                        ref = r_delta(
                            g.with_overrides(rho_crit=g.rho_crit * s),
                            delta_h=200.0,
                            comoving_radius=comoving,
                        )
                        npt.assert_allclose(
                            np.asarray(rd_vm[i]), np.asarray(ref), rtol=1e-14
                        )

            # tinker08_hmf (both delta_wrt="mean" and delta_wrt="crit")
            hmf_eager = tinker08_hmf(
                g, delta_wrt=delta_wrt, use_cb=use_cb, _warn_interp=False
            )
            hmf_jit = jax.jit(
                lambda gr: tinker08_hmf(
                    gr, delta_wrt=delta_wrt, use_cb=use_cb, _warn_interp=False
                )
            )(g)
            hmf_vm = jax.vmap(
                lambda s: tinker08_hmf(
                    g.with_overrides(pk_grid=g.pk_grid * s, pk_cb_grid=g.pk_cb_grid * s),
                    delta_wrt=delta_wrt,
                    use_cb=use_cb,
                    _warn_interp=False,
                )
            )(scales)
            hmf_ev = jax.eval_shape(
                lambda gr: tinker08_hmf(
                    gr, delta_wrt=delta_wrt, use_cb=use_cb, _warn_interp=False
                ),
                g,
            )
            assert hmf_eager.shape == (nm, nz) and hmf_eager.dtype == jnp.float64
            assert hmf_ev.shape == (nm, nz) and hmf_ev.dtype == jnp.float64
            npt.assert_allclose(np.asarray(hmf_jit), np.asarray(hmf_eager), rtol=1e-14)
            for i, s in enumerate(scales):
                ref = tinker08_hmf(
                    g.with_overrides(pk_grid=g.pk_grid * s, pk_cb_grid=g.pk_cb_grid * s),
                    delta_wrt=delta_wrt,
                    use_cb=use_cb,
                    _warn_interp=False,
                )
                npt.assert_allclose(np.asarray(hmf_vm[i]), np.asarray(ref), rtol=1e-14)

            # compute_halo_structure (both delta_wrt="mean" and delta_wrt="crit")
            hs_eager = compute_halo_structure(g, delta_wrt=delta_wrt, use_cb=use_cb)
            hs_jit = jax.jit(
                lambda gr: compute_halo_structure(gr, delta_wrt=delta_wrt, use_cb=use_cb)
            )(g)
            hs_vm = jax.vmap(
                lambda s: compute_halo_structure(
                    g.with_overrides(pk_grid=g.pk_grid * s, pk_cb_grid=g.pk_cb_grid * s),
                    delta_wrt=delta_wrt,
                    use_cb=use_cb,
                )
            )(scales)
            hs_ev = jax.eval_shape(
                lambda gr: compute_halo_structure(gr, delta_wrt=delta_wrt, use_cb=use_cb),
                g,
            )
            assert isinstance(hs_eager, HaloStructure)
            assert isinstance(hs_jit, HaloStructure)
            assert isinstance(hs_ev, HaloStructure)
            assert hs_eager.delta_wrt == delta_wrt
            for field in ("r_delta", "c", "r_s", "nu", "b_h"):
                e_arr = getattr(hs_eager, field)
                j_arr = getattr(hs_jit, field)
                ev_arr = getattr(hs_ev, field)
                assert e_arr.shape == (nm, nz) and e_arr.dtype == jnp.float64
                assert ev_arr.shape == (nm, nz) and ev_arr.dtype == jnp.float64
                npt.assert_allclose(np.asarray(j_arr), np.asarray(e_arr), rtol=1e-14)
            for i, s in enumerate(scales):
                ref_hs = compute_halo_structure(
                    g.with_overrides(pk_grid=g.pk_grid * s, pk_cb_grid=g.pk_cb_grid * s),
                    delta_wrt=delta_wrt,
                    use_cb=use_cb,
                )
                for field in ("r_delta", "c", "r_s", "nu", "b_h"):
                    npt.assert_allclose(
                        np.asarray(getattr(hs_vm, field)[i]),
                        np.asarray(getattr(ref_hs, field)),
                        rtol=1e-14,
                    )

        assert caught == [], f"Unexpected warnings in halo.structure: {caught}"

    @pytest.mark.parametrize("delta_wrt", ["mean", "crit"])
    def test_halo_structure_cross_basis_unit_scaling(
        self, grid_pair: tuple[CosmologyGrid, CosmologyGrid], delta_wrt: str
    ):
        g_phys, g_h = grid_pair
        h = float(g_phys.h)

        npt.assert_allclose(
            np.asarray(lagrangian_radius(g_h)),
            np.asarray(lagrangian_radius(g_phys)) * h,
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(r_delta(g_h)),
            np.asarray(r_delta(g_phys)) * h,
            rtol=1e-14,
        )
        npt.assert_allclose(
            np.asarray(tinker08_hmf(g_h, delta_wrt=delta_wrt, _warn_interp=False)),
            np.asarray(tinker08_hmf(g_phys, delta_wrt=delta_wrt, _warn_interp=False))
            / (h**3),
            rtol=1e-13,
        )

        hs_phys = compute_halo_structure(g_phys, delta_wrt=delta_wrt)
        hs_h = compute_halo_structure(g_h, delta_wrt=delta_wrt)
        npt.assert_allclose(
            np.asarray(hs_h.r_delta), np.asarray(hs_phys.r_delta) * h, rtol=1e-14
        )
        npt.assert_allclose(
            np.asarray(hs_h.r_s), np.asarray(hs_phys.r_s) * h, rtol=1e-13
        )
        for inv_field in ("c", "nu", "b_h"):
            npt.assert_allclose(
                np.asarray(getattr(hs_h, inv_field)),
                np.asarray(getattr(hs_phys, inv_field)),
                rtol=1e-13,
            )


# ===========================================================================
# 6. Relative-import and stable public JAX API hygiene on touched src/ files
# ===========================================================================

_TOUCHED_SRC_REL_PATHS = (
    Path("cosmology/grid.py"),
    Path("cosmology/cosmology.py"),
    Path("halo/structure.py"),
)
_FORBIDDEN_JAX_SUBPACKAGES = ("_src", "experimental", "extend")


def _attr_chain(node: ast.AST) -> list[str]:
    """Extract dotted attribute chain from an ``ast.Attribute`` / ``ast.Name``."""
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


class TestTouchedSrcHygiene:
    @pytest.mark.parametrize("rel_path", _TOUCHED_SRC_REL_PATHS, ids=str)
    def test_100_percent_relative_internal_imports(self, rel_path: Path):
        pkg_root = Path(galCIB.__file__).resolve().parent
        py_file = pkg_root / rel_path
        assert py_file.exists(), f"Missing source file: {py_file}"

        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "galCIB" or alias.name.startswith("galCIB."):
                        violations.append(
                            f"{rel_path}:{node.lineno}: import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and (mod == "galCIB" or mod.startswith("galCIB.")):
                    violations.append(
                        f"{rel_path}:{node.lineno}: from {mod} import ..."
                    )
        assert violations == [], f"Absolute internal imports found: {violations}"

    @pytest.mark.parametrize("rel_path", _TOUCHED_SRC_REL_PATHS, ids=str)
    def test_stable_public_jax_api_only(self, rel_path: Path):
        pkg_root = Path(galCIB.__file__).resolve().parent
        py_file = pkg_root / rel_path
        assert py_file.exists()

        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        violations: list[str] = []
        forbidden_prefixes = tuple(f"jax.{sub}" for sub in _FORBIDDEN_JAX_SUBPACKAGES)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == p or alias.name.startswith(f"{p}.")
                        for p in forbidden_prefixes
                    ):
                        violations.append(
                            f"{rel_path}:{node.lineno}: import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == p or mod.startswith(f"{p}.") for p in forbidden_prefixes):
                    violations.append(
                        f"{rel_path}:{node.lineno}: from {mod} import ..."
                    )
                if mod == "jax":
                    for alias in node.names:
                        if alias.name in _FORBIDDEN_JAX_SUBPACKAGES:
                            violations.append(
                                f"{rel_path}:{node.lineno}: from jax import {alias.name}"
                            )
            elif isinstance(node, ast.Attribute):
                chain = _attr_chain(node)
                if (
                    len(chain) >= 2
                    and chain[0] == "jax"
                    and chain[1] in _FORBIDDEN_JAX_SUBPACKAGES
                ):
                    violations.append(
                        f"{rel_path}:{node.lineno}: {'.'.join(chain)}"
                    )
        assert violations == [], f"Private/unstable JAX API usage found: {violations}"

    @pytest.mark.parametrize("rel_path", _TOUCHED_SRC_REL_PATHS, ids=str)
    def test_no_hardcoded_absolute_paths_in_touched_src(self, rel_path: Path):
        pkg_root = Path(galCIB.__file__).resolve().parent
        py_file = pkg_root / rel_path
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        forbidden_roots = ("/global/", "/pscratch/", "/home/", "/Users/")
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for root in forbidden_roots:
                    if root in node.value:
                        violations.append(f"{rel_path}:{node.lineno}: {root}")
        assert violations == [], f"Hardcoded absolute path literals found: {violations}"
