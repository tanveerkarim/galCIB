"""Unit tests for confirmed galCIB physics conventions:
- User-defined Cosmology defaulting to Astropy Planck18
- Color correction applied after shot noise by default (Maniyar+21)
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np
import numpy.testing as npt
import pytest
from astropy.cosmology import FlatLambdaCDM, Planck18

from galCIB import (
    Cosmology,
    CosmologyGrid,
    PLANCK_CIB_COLOR_CORRECTIONS,
    PowerSpectrum3D,
    TracerHaloKernel,
    limber_project,
    symmetric_matrix_from_triu,
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _StubTracer:
    W_2d: Array
    halo_kernel: TracerHaloKernel
    name: str
    n_channels: int
    is_multichannel: bool
    color_correction: Array | None = None
    color_correct_shot_noise: bool = True
    shot_noise: Array | None = None
    use_little_h: bool = False

    @property
    def kind(self) -> str:
        return self.halo_kernel.kind

    def tree_flatten(self):
        return (self.W_2d, self.halo_kernel, self.color_correction, self.shot_noise), (
            self.name,
            self.n_channels,
            self.is_multichannel,
            self.color_correct_shot_noise,
            self.use_little_h,
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(
            W_2d=children[0],
            halo_kernel=children[1],
            color_correction=children[2],
            shot_noise=children[3],
            name=aux[0],
            n_channels=aux[1],
            is_multichannel=aux[2],
            color_correct_shot_noise=aux[3],
            use_little_h=aux[4],
        )


def _synth_grid(z: np.ndarray, k: np.ndarray) -> CosmologyGrid:
    mh = np.logspace(11, 13, 5)
    hz = np.full_like(z, 100.0)
    chi = np.linspace(1000.0, 3000.0, len(z))
    rho_c0 = 2.77536627e11 * 0.6766**2
    return CosmologyGrid.from_arrays(
        z=z,
        k=k,
        Mh=mh,
        chi=chi,
        Hz=hz,
        H0=67.66,
        Om0=0.3111,
        Ode0=0.6889,
        Ob_z=np.full_like(z, 0.049),
        Om_z=np.full_like(z, 0.3111),
        rho_crit=np.full_like(z, rho_c0),
        mean_density0=0.3111 * rho_c0,
        pk_grid=np.ones((len(k), len(z))),
        dlnpk_dlnk=np.zeros((len(k), len(z))),
        hmf_grid=np.ones((len(mh), len(z))),
        use_little_h=False,
    )


def test_cosmology_defaults_to_astropy_planck18():
    z = np.array([0.5, 1.0])
    k = np.logspace(-2, 0, 10)
    Mh = np.logspace(11, 13, 5)

    with pytest.warns(UserWarning, match="Massive neutrinos active"):
        cos = Cosmology(z, k, Mh, use_little_h=False)
    # Astropy Planck18.Om0 = 0.30966 is CDM+baryons (Ocb0); total matter Om0 = Ocb0 + Onu0 (~0.31107)
    npt.assert_allclose(cos.Ocb0, Planck18.Om0, rtol=1e-5)
    npt.assert_allclose(cos.Om0, cos.Ocb0 + cos.Onu0, rtol=1e-14)
    npt.assert_allclose(cos.Om0, Planck18.Om0 + Planck18.Onu0, rtol=2e-4)
    npt.assert_allclose(cos.H0, Planck18.H0.value, rtol=1e-5)
    npt.assert_allclose(cos.mnu, 0.06, rtol=1e-12)
    assert cos.pk_grid.shape == (len(k), len(z))
    assert cos.pk_cb_grid.shape == (len(k), len(z))
    assert cos.dlnpk_dlnk.shape == (len(k), len(z))
    assert cos.hmf_grid.shape == (len(Mh), len(z))
    # Massive neutrinos suppress total matter relative to CDM+baryons on small scales
    assert np.all(cos.pk_cb_grid[-1] > cos.pk_grid[-1])


def test_cosmology_accepts_preset_and_custom_astropy():
    z = np.array([0.5, 1.0])
    k = np.logspace(-2, 0, 10)
    Mh = np.logspace(11, 13, 5)

    cos_massless = Cosmology(z, k, Mh, preset="planck18_massless", use_little_h=False)
    npt.assert_allclose(cos_massless.Om0, 0.3111, rtol=1e-4)
    assert cos_massless.mnu == 0.0
    npt.assert_allclose(cos_massless.pk_cb_grid, cos_massless.pk_grid, rtol=0.0, atol=0.0)

    custom = FlatLambdaCDM(H0=70.0, Om0=0.30, Ob0=0.05, Tcmb0=2.7255)
    cos_custom = Cosmology(
        z, k, Mh, astropy_cosmo=custom, sigma8=0.80, ns=0.96, use_little_h=False
    )
    npt.assert_allclose(cos_custom.Om0, 0.30, rtol=1e-5)
    npt.assert_allclose(cos_custom.H0, 70.0, rtol=1e-5)
    assert cos_custom.mnu == 0.0


def test_cosmology_rejects_ambiguous_dual_specification():
    z = np.array([0.5, 1.0])
    k = np.logspace(-2, 0, 10)
    Mh = np.logspace(11, 13, 5)
    with pytest.raises(ValueError, match="at most one"):
        Cosmology(z, k, Mh, preset="planck18_massless", astropy_cosmo=Planck18)


def test_shot_noise_color_correction_order():
    z = np.linspace(0.5, 1.5, 5)
    k = np.logspace(-3, 1, 20)
    ells = jnp.array([100.0, 500.0, 1000.0], dtype=jnp.float64)
    nu_obs = (353, 545, 857)
    grid = _synth_grid(z, k)
    cc = np.array([PLANCK_CIB_COLOR_CORRECTIONS[nu] for nu in nu_obs], dtype=np.float64)

    ones_kz = jnp.ones((grid.Nk, grid.Nz), dtype=jnp.float64)
    k_stub = TracerHaloKernel(kind="nonlinear_field", pk_nl=ones_kz)
    gal = _StubTracer(
        W_2d=jnp.ones((1, grid.Nz), dtype=jnp.float64),
        halo_kernel=k_stub,
        name="elg",
        n_channels=1,
        is_multichannel=False,
        color_correct_shot_noise=False,
    )
    cib = _StubTracer(
        W_2d=jnp.ones((3, grid.Nz), dtype=jnp.float64),
        halo_kernel=k_stub,
        name="cib",
        n_channels=3,
        is_multichannel=True,
        color_correction=jnp.asarray(cc),
        color_correct_shot_noise=True,
    )

    p_gI = PowerSpectrum3D(
        jnp.zeros((1, 3, grid.Nk, grid.Nz)),
        jnp.full((1, 3, grid.Nk, grid.Nz), 3.0),
        jnp.full((1, 3, grid.Nk, grid.Nz), 3.0),
        "elg",
        "cib",
        False,
        False,
        "halo_model",
        1,
        3,
        False,
        2,
    )
    p_II = PowerSpectrum3D(
        jnp.zeros((3, 3, grid.Nk, grid.Nz)),
        jnp.full((3, 3, grid.Nk, grid.Nz), 2.0),
        jnp.full((3, 3, grid.Nk, grid.Nz), 2.0),
        "cib",
        "cib",
        True,
        False,
        "halo_model",
        3,
        3,
        False,
        2,
    )
    sn_gI = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    sn_II_triu = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    sn_II_mat = symmetric_matrix_from_triu(sn_II_triu, 3)

    # Default: Maniyar+21 (color-correct after adding shot noise)
    cgI_m21 = np.asarray(limber_project(grid, p_gI, gal, cib, ell=ells, shot_noise=sn_gI).cl_tot)[0]
    cgI_nosn = np.asarray(limber_project(grid, p_gI, gal, cib, ell=ells).cl_tot)[0]
    cgI_dop = np.asarray(
        limber_project(
            grid, p_gI, gal, cib, ell=ells, shot_noise=sn_gI, color_correct_shot_noise=False
        ).cl_tot
    )[0]

    cII_m21 = np.asarray(limber_project(grid, p_II, cib, ell=ells, shot_noise=sn_II_mat).cl_tot)
    cII_nosn = np.asarray(limber_project(grid, p_II, cib, ell=ells).cl_tot)
    cII_dop = np.asarray(
        limber_project(
            grid, p_II, cib, ell=ells, shot_noise=sn_II_mat, color_correct_shot_noise=False
        ).cl_tot
    )

    cc_gI = cc[:, None]
    cc_II = cc[:, None] * cc[None, :]
    npt.assert_allclose(cgI_m21, cgI_nosn + sn_gI[:, None] * cc_gI)
    npt.assert_allclose(cII_m21, cII_nosn + np.asarray(sn_II_mat)[:, :, None] * cc_II[:, :, None])
    npt.assert_allclose(cgI_dop, cgI_nosn + sn_gI[:, None])
    npt.assert_allclose(cII_dop, cII_nosn + np.asarray(sn_II_mat)[:, :, None])
    npt.assert_allclose(
        cgI_m21 - cgI_dop, np.broadcast_to(sn_gI[:, None] * (cc_gI - 1.0), cgI_m21.shape)
    )
    npt.assert_allclose(
        cII_m21 - cII_dop,
        np.broadcast_to(
            np.asarray(sn_II_mat)[:, :, None] * (cc_II[:, :, None] - 1.0), cII_m21.shape
        ),
    )
