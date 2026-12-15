"""Immutable JAX pytree container for precomputed cosmology grids.

In Phase 1 (Hybrid JAX), :class:`CosmologyGrid` bridges the fixed-cosmology
CAMB/Astropy provider (:class:`Cosmology`) to all downstream pure-JAX halo,
galaxy, CIB, tracer, and power-spectrum modules.

In Phase 2, any differentiable cosmology backend (e.g., ``jax-cosmo``,
``CosmoPower-JAX``, or ``DISCO-EB``) can construct :class:`CosmologyGrid` via
:meth:`CosmologyGrid.from_arrays` inside ``jax.jit`` / ``jax.grad`` without
modifying any downstream physics module.

Massive-Neutrino Convention
---------------------------
When ``mnu > 0`` (e.g., Astropy ``Planck18`` with ``sum m_nu = 0.06 eV``):

- ``Om0`` / ``Om_z`` / ``mean_density0`` / ``pk_grid`` represent **total**
  matter (CDM + baryons + massive neutrinos), used for background expansion,
  lensing, and magnification bias.
- ``Ocb0`` / ``Ocb_z`` / ``mean_cb_density0`` / ``pk_cb_grid`` represent
  **CDM + baryons** only, used for halo collapse (``R_L``, ``sigma(R)``,
  ``nu``, Tinker+2008 HMF, Tinker+2010 halo bias, and DK15 ``dlnpk_dlnk``)
  following the Castorina et al. (2014) / Costanzi et al. (2013) prescription.
- When ``mnu == 0``, CDM+baryon and total-matter quantities are identical.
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
        Om0: Present total matter density parameter ``Omega_m,0 = Omega_cb,0 + Omega_nu,0``,
            scalar ``()``.
        Ode0: Present dark-energy density parameter ``Omega_Lambda,0``, scalar ``()``.
        Ob_z: Baryon density parameter ``Omega_b(z)``, shape ``(Nz,)``.
        Om_z: Total matter density parameter ``Omega_m(z) = Omega_cb(z) + Omega_nu(z)``,
            shape ``(Nz,)``.
        rho_crit: Critical density ``rho_crit(z)``, shape ``(Nz,)`` [``Msun Mpc^-3``].
        mean_density0: Present mean total matter density ``rho_m,0``, scalar ``()``
            [``Msun Mpc^-3``].
        pk_grid: Linear total matter power spectrum ``P_mm(k, z)``, shape ``(Nk, Nz)``
            [``Mpc^3`` or ``(Mpc / h)^3``].
        dlnpk_dlnk: Logarithmic slope ``d ln P_cb(k, z) / d ln k``, shape ``(Nk, Nz)``
            [dimensionless].
        hmf_grid: Halo mass function ``d^2 N / (d log10 M_h dV)`` (including
            ``ln(10)`` factor), shape ``(NMh, Nz)`` [``Mpc^-3 dex^-1`` or
            ``h^3 Mpc^-3 dex^-1``].
        w_log10Mh: Composite Simpson weights along ``log10Mh``, shape ``(NMh,)``.
        w_z: Composite Simpson weights along ``z``, shape ``(Nz,)``.
        w_lnk: Composite Simpson weights along ``ln(k)``, shape ``(Nk,)``.
        pk_cb_grid: Linear CDM+baryon power spectrum ``P_cb(k, z)``, shape ``(Nk, Nz)``
            [``Mpc^3`` or ``(Mpc / h)^3``]. Equals ``pk_grid`` when ``mnu == 0``.
        Ocb0: Present CDM+baryon density parameter ``Omega_cb,0 = Omega_b,0 + Omega_c,0``,
            scalar ``()``.
        Onu0: Present massive-neutrino density parameter ``Omega_nu,0``, scalar ``()``.
        Ocb_z: CDM+baryon density parameter ``Omega_cb(z)``, shape ``(Nz,)``.
        Onu_z: Massive-neutrino density parameter ``Omega_nu(z)``, shape ``(Nz,)``.
        mean_cb_density0: Present mean CDM+baryon density ``rho_cb,0``, scalar ``()``
            [``Msun Mpc^-3``].
        mnu: Sum of neutrino masses ``sum m_nu``, scalar ``()`` [``eV``].
        use_little_h: Static boolean indicating whether ``k``, ``Mh``, ``chi``,
            ``pk_grid``, ``pk_cb_grid``, and ``hmf_grid`` carry little-``h`` factors.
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
    pk_cb_grid: Array
    Ocb0: Array
    Onu0: Array
    Ocb_z: Array
    Onu_z: Array
    mean_cb_density0: Array
    mnu: Array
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
            self.pk_cb_grid,
            self.Ocb0,
            self.Onu0,
            self.Ocb_z,
            self.Onu_z,
            self.mean_cb_density0,
            self.mnu,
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

    def with_overrides(self, **kwargs: Any) -> "CosmologyGrid":
        """Return a new validated :class:`CosmologyGrid` with selected fields replaced.

        Designed for plugging in custom external or emulated grids (for example,
        ``grid.with_overrides(hmf_grid=custom_hmf)``) while preserving pytree
        immutability and re-validating shapes and positivity constraints.

        Automatic derived-field resyncing (when not explicitly overridden):
        - ``Mh`` -> recomputes ``log10Mh`` and ``w_log10Mh``.
        - ``z`` -> recomputes ``w_z``; ``k`` -> recomputes ``w_lnk``.
        - ``Hz``, ``c_km_s``, ``use_little_h``, or ``H0`` (when
          ``use_little_h=True``) -> recomputes ``dchi_dz`` and ``geom_factor``.
        - ``chi`` or ``dchi_dz`` -> recomputes ``geom_factor``.
        - ``pk_grid`` -> updates ``pk_cb_grid`` **only** when ``mnu == 0``
          (massless grids); on massive-neutrino grids (``mnu > 0``),
          ``self.pk_cb_grid`` is preserved untouched unless ``pk_cb_grid`` is
          also explicitly passed.
        - ``Om0``, ``Ocb0``, ``Onu0``, ``mean_density0``, ``mean_cb_density0``
          are preserved verbatim unless explicitly overridden.
        - **Not auto-recomputed:** ``hmf_grid`` and ``dlnpk_dlnk`` are
          preserved verbatim when overriding ``pk_grid``, ``pk_cb_grid``,
          ``k``, ``Mh``, or ``Om0``; recompute them explicitly (e.g., via
          :func:`~galCIB.halo.tinker08_hmf`) or pass updated arrays alongside
          the override if consistency is required.

        Args:
            **kwargs: Subset of :meth:`from_arrays` keyword arguments to override.

        Returns:
            New :class:`CosmologyGrid` instance.

        Raises:
            ValueError: If an unknown override key is passed or any overridden
                array fails shape/positivity validation.
        """
        allowed = {
            "z",
            "k",
            "Mh",
            "log10Mh",
            "chi",
            "dchi_dz",
            "Hz",
            "geom_factor",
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
            "w_log10Mh",
            "w_z",
            "w_lnk",
            "use_little_h",
            "c_km_s",
        }
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(
                f"Unknown CosmologyGrid override field(s): {sorted(unknown)}."
            )

        eff_use_little_h = bool(kwargs.get("use_little_h", self.use_little_h))
        recompute_dchi = (
            "dchi_dz" not in kwargs
            and (
                "Hz" in kwargs
                or "c_km_s" in kwargs
                or "use_little_h" in kwargs
                or (eff_use_little_h and "H0" in kwargs)
            )
        )
        recompute_geom = "geom_factor" not in kwargs and (
            "chi" in kwargs or "dchi_dz" in kwargs or recompute_dchi
        )

        # On massless grids (mnu == 0), overriding pk_grid without pk_cb_grid
        # keeps pk_cb_grid in sync; on massive-neutrino grids (mnu > 0),
        # preserve self.pk_cb_grid so P_cb is never silently clobbered.
        if "pk_grid" in kwargs and "pk_cb_grid" not in kwargs:
            eff_mnu = jnp.asarray(kwargs.get("mnu", self.mnu), dtype=jnp.float64)
            new_pk = jnp.asarray(kwargs["pk_grid"], dtype=jnp.float64)
            if new_pk.shape == self.pk_cb_grid.shape:
                pk_cb_val: Any = jnp.where(eff_mnu == 0.0, new_pk, self.pk_cb_grid)
            else:
                pk_cb_val = self.pk_cb_grid
        else:
            pk_cb_val = self.pk_cb_grid

        base: dict[str, Any] = {
            "z": self.z,
            "k": self.k,
            "Mh": self.Mh,
            "log10Mh": (
                None if ("Mh" in kwargs and "log10Mh" not in kwargs) else self.log10Mh
            ),
            "chi": self.chi,
            "dchi_dz": None if recompute_dchi else self.dchi_dz,
            "Hz": self.Hz,
            "geom_factor": None if recompute_geom else self.geom_factor,
            "H0": self.H0,
            "Om0": self.Om0,
            "Ode0": self.Ode0,
            "Ob_z": self.Ob_z,
            "Om_z": self.Om_z,
            "rho_crit": self.rho_crit,
            "mean_density0": self.mean_density0,
            "pk_grid": self.pk_grid,
            "pk_cb_grid": pk_cb_val,
            "dlnpk_dlnk": self.dlnpk_dlnk,
            "hmf_grid": self.hmf_grid,
            "Ocb0": self.Ocb0,
            "Onu0": self.Onu0,
            "Ocb_z": self.Ocb_z,
            "Onu_z": self.Onu_z,
            "mean_cb_density0": self.mean_cb_density0,
            "mnu": self.mnu,
            "w_log10Mh": (
                None
                if (("Mh" in kwargs or "log10Mh" in kwargs) and "w_log10Mh" not in kwargs)
                else self.w_log10Mh
            ),
            "w_z": None if ("z" in kwargs and "w_z" not in kwargs) else self.w_z,
            "w_lnk": None if ("k" in kwargs and "w_lnk" not in kwargs) else self.w_lnk,
            "use_little_h": self.use_little_h,
            "c_km_s": self.c_km_s,
        }
        base.update(kwargs)
        return self.from_arrays(**base)

    @classmethod
    def from_cosmology(cls, cosmo: Any) -> "CosmologyGrid":
        """Construct a ``float64`` :class:`CosmologyGrid` from a :class:`Cosmology`.

        Preserves the exact precomputed ``pk_grid``, ``pk_cb_grid``, ``hmf_grid``,
        ``chi``, ``dchi_dz``, ``geom_factor``, and unit convention of ``cosmo``
        (including any externally injected reference ``pk_grid`` or custom
        ``hmf_grid``).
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
            pk_cb_grid=getattr(cosmo, "pk_cb_grid", None),
            Ocb0=getattr(cosmo, "Ocb0", None),
            Onu0=getattr(cosmo, "Onu0", None),
            Ocb_z=getattr(cosmo, "Ocb_z", None),
            Onu_z=getattr(cosmo, "Onu_z", None),
            mean_cb_density0=getattr(cosmo, "mean_cb_density0", None),
            mnu=getattr(cosmo, "mnu", 0.0),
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
        pk_cb_grid: Any | None = None,
        Ocb0: Any | None = None,
        Onu0: Any | None = None,
        Ocb_z: Any | None = None,
        Onu_z: Any | None = None,
        mean_cb_density0: Any | None = None,
        mnu: Any = 0.0,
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

        Suitable for fast unit tests without CAMB and for Phase 2
        differentiable cosmology providers. Optional massive-neutrino fields
        (``pk_cb_grid``, ``Ocb0``, ``Onu0``, ``Ocb_z``, ``Onu_z``,
        ``mean_cb_density0``, ``mnu``) default cleanly to the massless limit
        when omitted. ``dlnpk_dlnk`` may be passed with canonical 2D shape
        ``(Nk, Nz)`` or legacy 1D shape ``(Nk,)`` (broadcast to ``(Nk, Nz)``).

        Raises:
            ValueError: If array ranks, shapes, or positivity constraints are
                violated.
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

        # Validate positivity and finiteness of k and Mh when concrete (skip under jax.jit/grad).
        try:
            if bool(jnp.any(~jnp.isfinite(k_a) | (k_a <= 0.0))):
                raise ValueError("CosmologyGrid.k must be finite and strictly positive.")
            if bool(jnp.any(~jnp.isfinite(Mh_a) | (Mh_a <= 0.0))):
                raise ValueError("CosmologyGrid.Mh must be finite and strictly positive.")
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
        pk_cb_a = (
            pk_a
            if pk_cb_grid is None
            else jnp.asarray(pk_cb_grid, dtype=jnp.float64)
        )
        dlnpk_raw = jnp.asarray(dlnpk_dlnk, dtype=jnp.float64)
        hmf_a = jnp.asarray(hmf_grid, dtype=jnp.float64)

        if Ocb0 is not None and Ocb_z is None:
            raise ValueError(
                "CosmologyGrid.Ocb_z must be provided when Ocb0 is explicitly "
                "specified so z=0 and redshift-dependent CDM+baryon densities "
                "remain consistent."
            )
        Ocb0_a = Om0_a if Ocb0 is None else jnp.asarray(Ocb0, dtype=jnp.float64)
        Onu0_a = (
            Om0_a - Ocb0_a if Onu0 is None else jnp.asarray(Onu0, dtype=jnp.float64)
        )
        Ocb_z_a = Om_z_a if Ocb_z is None else jnp.asarray(Ocb_z, dtype=jnp.float64)
        Onu_z_a = (
            Om_z_a - Ocb_z_a if Onu_z is None else jnp.asarray(Onu_z, dtype=jnp.float64)
        )
        if mean_cb_density0 is None:
            mean_cb_density0_a = (
                mean_density0_a
                if Ocb0 is None
                else mean_density0_a * (Ocb0_a / Om0_a)
            )
        else:
            mean_cb_density0_a = jnp.asarray(mean_cb_density0, dtype=jnp.float64)
        mnu_a = jnp.asarray(mnu, dtype=jnp.float64)

        # Validate scalar parameters before using h_a in derived quantities.
        for name, scalar in (
            ("H0", H0_a),
            ("Om0", Om0_a),
            ("Ode0", Ode0_a),
            ("mean_density0", mean_density0_a),
            ("Ocb0", Ocb0_a),
            ("Onu0", Onu0_a),
            ("mean_cb_density0", mean_cb_density0_a),
            ("mnu", mnu_a),
        ):
            if scalar.ndim != 0:
                raise ValueError(
                    f"CosmologyGrid.{name} must be scalar (), got shape {scalar.shape}."
                )

        # Normalize dlnpk_dlnk to canonical 2D (Nk, Nz), accepting legacy 1D (Nk,).
        if dlnpk_raw.shape == (nk, nz):
            dlnpk_a = dlnpk_raw
        elif dlnpk_raw.shape == (nk,):
            dlnpk_a = jnp.broadcast_to(dlnpk_raw[:, None], (nk, nz))
        else:
            raise ValueError(
                f"CosmologyGrid.dlnpk_dlnk expected shape {(nk, nz)} or {(nk,)}, "
                f"got {dlnpk_raw.shape}."
            )

        # Validate primary array shapes before computing derived dchi_dz / geom_factor.
        primary_shapes = {
            "log10Mh": (log10Mh_a, (nm,)),
            "chi": (chi_a, (nz,)),
            "Hz": (Hz_a, (nz,)),
            "Ob_z": (Ob_z_a, (nz,)),
            "Om_z": (Om_z_a, (nz,)),
            "Ocb_z": (Ocb_z_a, (nz,)),
            "Onu_z": (Onu_z_a, (nz,)),
            "rho_crit": (rho_crit_a, (nz,)),
            "pk_grid": (pk_a, (nk, nz)),
            "pk_cb_grid": (pk_cb_a, (nk, nz)),
            "hmf_grid": (hmf_a, (nm, nz)),
        }
        for name, (arr, exp_shape) in primary_shapes.items():
            if arr.shape != exp_shape:
                raise ValueError(
                    f"CosmologyGrid.{name} expected shape {exp_shape}, got {arr.shape}."
                )

        # Validate positivity & finiteness of chi, Hz, H0, Om0, Ocb0, Onu0,
        # mean densities, and mnu >= 0 when concrete.
        try:
            if bool(jnp.any(~jnp.isfinite(chi_a) | (chi_a <= 0.0))):
                raise ValueError("CosmologyGrid.chi must be finite and strictly positive.")
            if bool(jnp.any(~jnp.isfinite(Hz_a) | (Hz_a <= 0.0))):
                raise ValueError("CosmologyGrid.Hz must be finite and strictly positive.")
            if not bool(jnp.isfinite(H0_a)) or bool(H0_a <= 0.0):
                raise ValueError("CosmologyGrid.H0 must be finite and strictly positive.")
            if not bool(jnp.isfinite(Om0_a)) or bool(Om0_a <= 0.0):
                raise ValueError("CosmologyGrid.Om0 must be finite and strictly positive.")
            if not bool(jnp.isfinite(Ocb0_a)) or bool(Ocb0_a <= 0.0):
                raise ValueError("CosmologyGrid.Ocb0 must be finite and strictly positive.")
            if bool(Ocb0_a > Om0_a * (1.0 + 1e-12)):
                raise ValueError("CosmologyGrid.Ocb0 must be <= Om0.")
            if not bool(jnp.isfinite(Onu0_a)) or bool(Onu0_a < -1e-15):
                raise ValueError("CosmologyGrid.Onu0 must be finite and >= 0.")
            if not bool(jnp.isfinite(mean_density0_a)) or bool(mean_density0_a <= 0.0):
                raise ValueError(
                    "CosmologyGrid.mean_density0 must be finite and strictly positive."
                )
            if not bool(jnp.isfinite(mean_cb_density0_a)) or bool(mean_cb_density0_a <= 0.0):
                raise ValueError(
                    "CosmologyGrid.mean_cb_density0 must be finite and strictly positive."
                )
            if bool(jnp.any(~jnp.isfinite(Ocb_z_a) | (Ocb_z_a <= 0.0))):
                raise ValueError("CosmologyGrid.Ocb_z must be finite and strictly positive.")
            if bool(jnp.any(~jnp.isfinite(Onu_z_a) | (Onu_z_a < -1e-15))):
                raise ValueError("CosmologyGrid.Onu_z must be finite and >= 0.")
            if not bool(jnp.isfinite(mnu_a)) or bool(mnu_a < 0.0):
                raise ValueError("CosmologyGrid.mnu must be finite and >= 0.")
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
            pk_cb_grid=pk_cb_a,
            Ocb0=Ocb0_a,
            Onu0=Onu0_a,
            Ocb_z=Ocb_z_a,
            Onu_z=Onu_z_a,
            mean_cb_density0=mean_cb_density0_a,
            mnu=mnu_a,
            use_little_h=bool(use_little_h),
            c_km_s=float(c_km_s),
        )
