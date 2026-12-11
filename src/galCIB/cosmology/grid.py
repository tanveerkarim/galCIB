"""Immutable JAX pytree container for precomputed cosmology grids.

In Phase 1 (Hybrid JAX), :class:`CosmologyGrid` bridges the fixed-cosmology
CAMB/Colossus/Astropy provider (:class:`Cosmology`) to all
downstream pure-JAX halo, galaxy, CIB, tracer, and power-spectrum modules.

In Phase 2, any differentiable cosmology backend (e.g., ``jax-cosmo``,
``CosmoPower-JAX``, or ``DISCO-EB``) can construct :class:`CosmologyGrid` via
:meth:`CosmologyGrid.from_arrays` inside ``jax.jit`` / ``jax.grad`` without
modifying any downstream physics module.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..numerics.config import enable_x64
from ..numerics.quadrature import simpson_weights

_SPEED_OF_LIGHT_KM_S = 299792.458


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CosmologyGrid:
    """Immutable JAX pytree holding cosmology background and structure grids.

    Default units correspond to ``use_little_h=False`` (physical / ``h``-free
    units):

    Attributes:
        z: Redshift grid, shape ``(Nz,)`` [dimensionless].
        k: Wavenumber grid, shape ``(Nk,)`` [``Mpc^-1`` or ``h Mpc^-1``].
        Mh: Halo mass grid, shape ``(NMh,)`` [``Msun`` or ``Msun / h``].
        log10Mh: ``log10(Mh)`` grid, shape ``(NMh,)`` [dex].
        chi: Comoving distance ``chi(z)``, shape ``(Nz,)`` [``Mpc`` or ``Mpc / h``].
        dchi_dz: ``d chi / d z``, shape ``(Nz,)`` [``Mpc`` or ``Mpc / h``].
        Hz: Hubble parameter ``H(z)``, shape ``(Nz,)`` [``km s^-1 Mpc^-1``].
        geom_factor: Limber geometric factor ``(d chi / dz) / chi^2``,
            shape ``(Nz,)`` [``Mpc^-1`` or ``h Mpc^-1``].
        H0: Hubble constant at ``z=0``, scalar ``()`` [``km s^-1 Mpc^-1``].
        h: Dimensionless Hubble parameter ``H0 / 100``, scalar ``()``.
        Om0: Present matter density parameter ``Omega_m,0``, scalar ``()``.
        Ode0: Present dark-energy density parameter ``Omega_Lambda,0``, scalar ``()``.
        Ob_z: Baryon density parameter ``Omega_b(z)``, shape ``(Nz,)``.
        Om_z: Matter density parameter ``Omega_m(z)``, shape ``(Nz,)``.
        rho_crit: Critical density ``rho_crit(z)``, shape ``(Nz,)`` [``Msun Mpc^-3``].
        mean_density0: Present mean matter density ``rho_m,0``, scalar ``()``
            [``Msun Mpc^-3``].
        pk_grid: Linear matter power spectrum ``P_lin(k, z)``, shape ``(Nk, Nz)``
            [``Mpc^3`` or ``(Mpc / h)^3``].
        dlnpk_dlnk: Logarithmic slope ``d ln P_lin / d ln k``, shape ``(Nk,)``
            [dimensionless].
        hmf_grid: Halo mass function ``d^2 N / (d log10 M_h dV)`` (including
            ``ln(10)`` factor), shape ``(NMh, Nz)`` [``Mpc^-3 dex^-1`` or
            ``h^3 Mpc^-3 dex^-1``].
        w_log10Mh: Composite Simpson weights along ``log10Mh``, shape ``(NMh,)``.
        w_z: Composite Simpson weights along ``z``, shape ``(Nz,)``.
        w_lnk: Composite Simpson weights along ``ln(k)``, shape ``(Nk,)``.
        use_little_h: Static boolean indicating whether ``k``, ``Mh``, ``chi``,
            ``pk_grid``, and ``hmf_grid`` carry little-``h`` factors.
        c_km_s: Speed of light in ``km s^-1`` (static metadata).
    """

    z: Array
    k: Array
    Mh: Array
    log10Mh: Array
    chi: Array
    dchi_dz: Array
    Hz: Array
    geom_factor: Array
    H0: Array
    h: Array
    Om0: Array
    Ode0: Array
    Ob_z: Array
    Om_z: Array
    rho_crit: Array
    mean_density0: Array
    pk_grid: Array
    dlnpk_dlnk: Array
    hmf_grid: Array
    w_log10Mh: Array
    w_z: Array
    w_lnk: Array
    use_little_h: bool = False
    c_km_s: float = _SPEED_OF_LIGHT_KM_S

    def tree_flatten(self) -> tuple[tuple[Array, ...], tuple[bool, float]]:
        children = (
            self.z,
            self.k,
            self.Mh,
            self.log10Mh,
            self.chi,
            self.dchi_dz,
            self.Hz,
            self.geom_factor,
            self.H0,
            self.h,
            self.Om0,
            self.Ode0,
            self.Ob_z,
            self.Om_z,
            self.rho_crit,
            self.mean_density0,
            self.pk_grid,
            self.dlnpk_dlnk,
            self.hmf_grid,
            self.w_log10Mh,
            self.w_z,
            self.w_lnk,
        )
        aux = (self.use_little_h, self.c_km_s)
        return children, aux

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[bool, float], children: tuple[Array, ...]
    ) -> "CosmologyGrid":
        use_little_h, c_km_s = aux_data
        return cls(*children, use_little_h=use_little_h, c_km_s=c_km_s)

    @property
    def Nz(self) -> int:
        """Number of redshift grid points."""
        return int(self.z.shape[0])

    @property
    def Nk(self) -> int:
        """Number of wavenumber grid points."""
        return int(self.k.shape[0])

    @property
    def NMh(self) -> int:
        """Number of halo mass grid points."""
        return int(self.Mh.shape[0])

    @classmethod
    def from_cosmology(cls, cosmo: Any) -> "CosmologyGrid":
        """Construct a ``float64`` :class:`CosmologyGrid` from a :class:`Cosmology`.

        Preserves the exact precomputed ``pk_grid``, ``hmf_grid``, ``chi``,
        ``dchi_dz``, ``geom_factor``, and unit convention of ``cosmo`` (including
        any externally injected reference ``pk_grid``).
        """
        enable_x64()
        z = jnp.asarray(cosmo.z, dtype=jnp.float64)
        k = jnp.asarray(cosmo.k, dtype=jnp.float64)
        Mh = jnp.asarray(cosmo.Mh, dtype=jnp.float64)
        log10Mh = jnp.asarray(cosmo.log10Mh, dtype=jnp.float64)

        return cls.from_arrays(
            z=z,
            k=k,
            Mh=Mh,
            chi=cosmo.chi,
            Hz=cosmo.Hz,
            H0=cosmo.H0,
            Om0=cosmo.Om0,
            Ode0=cosmo.Ode0,
            Ob_z=cosmo.Ob_z,
            Om_z=cosmo.Om_z,
            rho_crit=cosmo.rho_crit,
            mean_density0=cosmo.mean_density0,
            pk_grid=cosmo.pk_grid,
            dlnpk_dlnk=cosmo.dlnpk_dlnk,
            hmf_grid=cosmo.hmf_grid,
            log10Mh=log10Mh,
            dchi_dz=cosmo.dchi_dz,
            geom_factor=cosmo.geom_factor,
            use_little_h=bool(cosmo.use_little_h),
            c_km_s=float(cosmo.c),
        )

    @classmethod
    def from_arrays(
        cls,
        *,
        z: Any,
        k: Any,
        Mh: Any,
        chi: Any,
        Hz: Any,
        H0: Any,
        Om0: Any,
        Ode0: Any,
        Ob_z: Any,
        Om_z: Any,
        rho_crit: Any,
        mean_density0: Any,
        pk_grid: Any,
        dlnpk_dlnk: Any,
        hmf_grid: Any,
        log10Mh: Any | None = None,
        dchi_dz: Any | None = None,
        geom_factor: Any | None = None,
        w_log10Mh: Any | None = None,
        w_z: Any | None = None,
        w_lnk: Any | None = None,
        use_little_h: bool = False,
        c_km_s: float = _SPEED_OF_LIGHT_KM_S,
    ) -> "CosmologyGrid":
        """Build a validated :class:`CosmologyGrid` directly from arrays.

        Suitable for fast unit tests without CAMB/Colossus and for Phase 2
        differentiable cosmology providers.

        Raises:
            ValueError: If array ranks or shapes are inconsistent.
        """
        z_a = jnp.asarray(z, dtype=jnp.float64)
        k_a = jnp.asarray(k, dtype=jnp.float64)
        Mh_a = jnp.asarray(Mh, dtype=jnp.float64)

        if z_a.ndim != 1 or k_a.ndim != 1 or Mh_a.ndim != 1:
            raise ValueError(
                f"z, k, Mh must be 1D; got shapes {z_a.shape}, {k_a.shape}, {Mh_a.shape}."
            )
        nz, nk, nm = z_a.shape[0], k_a.shape[0], Mh_a.shape[0]
        if nz < 2 or nk < 2 or nm < 2:
            raise ValueError(
                f"z, k, Mh must each have length >= 2; got Nz={nz}, Nk={nk}, NMh={nm}."
            )

        # Validate positivity of k and Mh when concrete (skip under jax.jit/grad).
        try:
            if bool(jnp.any(k_a <= 0.0)):
                raise ValueError("CosmologyGrid.k must be strictly positive.")
            if bool(jnp.any(Mh_a <= 0.0)):
                raise ValueError("CosmologyGrid.Mh must be strictly positive.")
        except jax.errors.TracerBoolConversionError:
            pass

        log10Mh_a = (
            jnp.log10(Mh_a)
            if log10Mh is None
            else jnp.asarray(log10Mh, dtype=jnp.float64)
        )
        chi_a = jnp.asarray(chi, dtype=jnp.float64)
        Hz_a = jnp.asarray(Hz, dtype=jnp.float64)
        H0_a = jnp.asarray(H0, dtype=jnp.float64)
        h_a = H0_a / 100.0
        Om0_a = jnp.asarray(Om0, dtype=jnp.float64)
        Ode0_a = jnp.asarray(Ode0, dtype=jnp.float64)
        Ob_z_a = jnp.asarray(Ob_z, dtype=jnp.float64)
        Om_z_a = jnp.asarray(Om_z, dtype=jnp.float64)
        rho_crit_a = jnp.asarray(rho_crit, dtype=jnp.float64)
        mean_density0_a = jnp.asarray(mean_density0, dtype=jnp.float64)
        pk_a = jnp.asarray(pk_grid, dtype=jnp.float64)
        dlnpk_a = jnp.asarray(dlnpk_dlnk, dtype=jnp.float64)
        hmf_a = jnp.asarray(hmf_grid, dtype=jnp.float64)

        # Validate scalar parameters before using h_a in derived quantities.
        for name, scalar in (
            ("H0", H0_a),
            ("Om0", Om0_a),
            ("Ode0", Ode0_a),
            ("mean_density0", mean_density0_a),
        ):
            if scalar.ndim != 0:
                raise ValueError(
                    f"CosmologyGrid.{name} must be scalar (), got shape {scalar.shape}."
                )

        # Validate primary array shapes before computing derived dchi_dz / geom_factor.
        primary_shapes = {
            "log10Mh": (log10Mh_a, (nm,)),
            "chi": (chi_a, (nz,)),
            "Hz": (Hz_a, (nz,)),
            "Ob_z": (Ob_z_a, (nz,)),
            "Om_z": (Om_z_a, (nz,)),
            "rho_crit": (rho_crit_a, (nz,)),
            "dlnpk_dlnk": (dlnpk_a, (nk,)),
            "pk_grid": (pk_a, (nk, nz)),
            "hmf_grid": (hmf_a, (nm, nz)),
        }
        for name, (arr, exp_shape) in primary_shapes.items():
            if arr.shape != exp_shape:
                raise ValueError(
                    f"CosmologyGrid.{name} expected shape {exp_shape}, got {arr.shape}."
                )

        # Validate positivity of chi and Hz when concrete (skip under jax.jit/grad).
        try:
            if bool(jnp.any(chi_a <= 0.0)):
                raise ValueError("CosmologyGrid.chi must be strictly positive.")
            if bool(jnp.any(Hz_a <= 0.0)):
                raise ValueError("CosmologyGrid.Hz must be strictly positive.")
        except jax.errors.TracerBoolConversionError:
            pass

        if dchi_dz is None:
            dchi_dz_a = (c_km_s / Hz_a) * (h_a if use_little_h else 1.0)
        else:
            dchi_dz_a = jnp.asarray(dchi_dz, dtype=jnp.float64)
            if dchi_dz_a.shape != (nz,):
                raise ValueError(
                    f"CosmologyGrid.dchi_dz expected shape {(nz,)}, got {dchi_dz_a.shape}."
                )

        if geom_factor is None:
            geom_factor_a = dchi_dz_a / (chi_a * chi_a)
        else:
            geom_factor_a = jnp.asarray(geom_factor, dtype=jnp.float64)
            if geom_factor_a.shape != (nz,):
                raise ValueError(
                    f"CosmologyGrid.geom_factor expected shape {(nz,)}, got {geom_factor_a.shape}."
                )

        w_m = (
            simpson_weights(log10Mh_a)
            if w_log10Mh is None
            else jnp.asarray(w_log10Mh, dtype=jnp.float64)
        )
        w_z_a = (
            simpson_weights(z_a) if w_z is None else jnp.asarray(w_z, dtype=jnp.float64)
        )
        w_k = (
            simpson_weights(jnp.log(k_a))
            if w_lnk is None
            else jnp.asarray(w_lnk, dtype=jnp.float64)
        )

        if w_m.shape != (nm,) or w_z_a.shape != (nz,) or w_k.shape != (nk,):
            raise ValueError(
                f"Quadrature weight shapes mismatch: w_log10Mh={w_m.shape}, "
                f"w_z={w_z_a.shape}, w_lnk={w_k.shape}."
            )

        return cls(
            z=z_a,
            k=k_a,
            Mh=Mh_a,
            log10Mh=log10Mh_a,
            chi=chi_a,
            dchi_dz=dchi_dz_a,
            Hz=Hz_a,
            geom_factor=geom_factor_a,
            H0=H0_a,
            h=h_a,
            Om0=Om0_a,
            Ode0=Ode0_a,
            Ob_z=Ob_z_a,
            Om_z=Om_z_a,
            rho_crit=rho_crit_a,
            mean_density0=mean_density0_a,
            pk_grid=pk_a,
            dlnpk_dlnk=dlnpk_a,
            hmf_grid=hmf_a,
            w_log10Mh=w_m,
            w_z=w_z_a,
            w_lnk=w_k,
            use_little_h=bool(use_little_h),
            c_km_s=float(c_km_s),
        )
