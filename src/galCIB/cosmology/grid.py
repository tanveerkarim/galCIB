"""Immutable JAX pytree container for precomputed cosmology grids.

In Phase 1 (Hybrid JAX), :class:`CosmologyGrid` bridges the fixed-cosmology
CAMB/Astropy provider (:class:`Cosmology`) to all downstream pure-JAX halo,
galaxy, CIB, tracer, and power-spectrum modules.

In Phase 2, any differentiable cosmology backend (e.g., ``jax-cosmo``,
``CosmoPower-JAX``, or ``DISCO-EB``) can construct :class:`CosmologyGrid` via
:meth:`CosmologyGrid.from_arrays` inside ``jax.jit`` / ``jax.grad`` without
modifying any downstream physics module.

Canonical Repo-Wide Unit, Coordinate & Neutrino Contract
--------------------------------------------------------
By default, all ``galCIB`` (future ``galhalo``) theory modules operate in:

1. **No little-``h`` (``use_little_h=False``):** lengths in ``cMpc``,
   wavenumbers in ``cMpc^-1``, halo masses in ``Msun``. Opting into
   ``use_little_h=True`` emits a ``UserWarning`` reminding users that built-in
   defaults are in physical ``Msun`` / ``cMpc`` and all explicitly supplied
   parameters and custom functions must match the little-``h`` basis
   (``cMpc/h``, ``h cMpc^-1``, ``Msun/h``).
2. **Comoving space everywhere** for ``chi``, ``dchi_dz``, ``k``, ``R_L``,
   ``R_Delta``, ``r_s``, ``P(k, z)``, ``HMF``, ``nbar_g``, ``dj_nu``,
   ``jbar_nu``, and ``SFRD``. Proper ``rho_crit(z)`` [``Msun pMpc^-3``] is
   converted explicitly via :attr:`CosmologyGrid.rho_crit_grid` /
   :attr:`CosmologyGrid.rho_crit_comoving_grid`, and physical ``h``-free
   quantities are accessed via :attr:`CosmologyGrid.Mh_msun`,
   :attr:`CosmologyGrid.chi_mpc`, etc.
3. **Massive neutrinos active by default** (Astropy ``Planck18``,
   ``sum m_nu = 0.06 eV``):

   - ``Om0`` / ``Om_z`` / ``mean_density0`` / ``pk_grid`` represent **total**
     matter (CDM + baryons + massive neutrinos), used for background expansion
     (:attr:`Ez`), lensing, and magnification bias.
   - ``Ocb0`` / ``Ocb_z`` / ``mean_cb_density0`` / ``pk_cb_grid`` represent
     **CDM + baryons** only, used by default (``use_cb=True``) for halo
     collapse (``R_L``, ``sigma(R)``, ``nu``, Tinker+2008 HMF, Tinker+2010 halo
     bias, DK15 ``dlnpk_dlnk``) and baryonic accretion (:meth:`baryon_fraction`)
     following the Castorina et al. (2014) / Costanzi et al. (2013) prescription.
   - When ``mnu == 0``, CDM+baryon and total-matter quantities are identical.
"""

from dataclasses import dataclass
import math
from typing import Any
import warnings

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..numerics.config import enable_x64
from ..numerics.quadrature import simpson_weights

_SPEED_OF_LIGHT_KM_S = 299792.458


def _warn_little_h_basis(*, stacklevel: int = 3) -> None:
    """Emit standard ``UserWarning`` when opting into non-default ``use_little_h=True``."""
    warnings.warn(
        "use_little_h=True selected (non-default little-h comoving basis: "
        "cMpc/h, h cMpc^-1, Msun/h). Built-in galCIB model defaults are "
        "calibrated in the canonical h-free comoving basis "
        "(use_little_h=False: cMpc, cMpc^-1, Msun); ensure all explicitly "
        "passed parameters and any user-provided custom functions use "
        "matching little-h units.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _check_bool_flag(value: Any, name: str) -> bool:
    """Validate that a static selector flag is strictly a Python ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool (True or False), got {value!r}.")
    return value


def _try_concrete_np(val: Any) -> np.ndarray | None:
    """Return concrete ``float64`` NumPy array for ``val``, or ``None`` if JAX-traced."""
    try:
        return np.asarray(val, dtype=np.float64)
    except jax.errors.TracerArrayConversionError:
        return None


def _check_concrete_bounds(
    arr: np.ndarray | None,
    *,
    strict_gt: float | None = None,
    ge: float | None = None,
    message: str,
) -> None:
    """Validate finiteness and lower bound on a concrete NumPy array (no-op if traced)."""
    if arr is None:
        return
    bad = ~np.isfinite(arr)
    if strict_gt is not None:
        bad = bad | (arr <= strict_gt)
    if ge is not None:
        bad = bad | (arr < ge)
    if bool(np.any(bad)):
        raise ValueError(message)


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
        rho_crit: **Proper** critical density ``rho_crit(z)``, shape ``(Nz,)``
            [``Msun pMpc^-3``, always ``h``-free; use :attr:`rho_crit_grid` or
            :attr:`rho_crit_comoving_grid` for active grid units].
        mean_density0: Present **comoving** mean total matter density
            ``rho_m,0``, scalar ``()`` [``Msun cMpc^-3``, always ``h``-free;
            use :attr:`mean_density0_grid` for active grid units].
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
        mean_cb_density0: Present **comoving** mean CDM+baryon density
            ``rho_cb,0``, scalar ``()`` [``Msun cMpc^-3``, always ``h``-free;
            use :attr:`mean_cb_density0_grid` for active grid units].
        mnu: Sum of neutrino masses ``sum m_nu``, scalar ``()`` [``eV``].
        use_little_h: Static boolean indicating whether ``k``, ``Mh``,
            ``log10Mh``, ``chi``, ``dchi_dz``, ``geom_factor``, ``pk_grid``,
            ``pk_cb_grid``, ``hmf_grid``, and ``chi_star`` carry little-``h``
            factors.
        c_km_s: Speed of light in ``km s^-1`` (static metadata, strictly positive).
        chi_star: Optional comoving radial distance to CMB last scattering
            ``chi(z_*)``, scalar ``()`` [``cMpc`` or ``cMpc / h``].
        Ok0: Present spatial curvature density parameter ``Omega_k,0`` (static
            metadata, finite float, default ``0.0``).
        pk_nl_grid: Optional nonlinear total-matter power spectrum
            ``P_mm^nl(k, z)`` (e.g., from CAMB Halofit/HMCode), shape
            ``(Nk, Nz)`` [``cMpc^3`` or ``(cMpc / h)^3``].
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
    chi_star: Array | None = None
    Ok0: float = 0.0
    pk_nl_grid: Array | None = None

    def tree_flatten(self) -> tuple[tuple[Array | None, ...], tuple[bool, float, float]]:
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
            self.chi_star,
            self.pk_nl_grid,
        )
        aux = (self.use_little_h, self.c_km_s, self.Ok0)
        return children, aux

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[bool, float, float], children: tuple[Array | None, ...]
    ) -> "CosmologyGrid":
        use_little_h, c_km_s, ok0 = aux_data
        return cls(
            *children[:29],  # type: ignore[arg-type]
            use_little_h=use_little_h,
            c_km_s=c_km_s,
            chi_star=children[29],
            Ok0=ok0,
            pk_nl_grid=children[30],
        )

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

    # ------------------------------------------------------------------
    # Single-source-of-truth unit, coordinate, and neutrino accessors
    # ------------------------------------------------------------------

    @property
    def density_h_factor(self) -> Array:
        """Conversion factor from physical ``Msun Mpc^-3`` to grid mass/length^3 units.

        Returns scalar ``float64`` ``1.0`` when ``use_little_h=False``, or
        ``h^(-2)`` when ``use_little_h=True`` (since
        ``(Msun / h) / (Mpc / h)^3 = h^2 Msun Mpc^-3``). Always returns a JAX
        array matching ``self.h`` shape/dtype for uniform ``jax.vmap`` support.
        """
        if self.use_little_h:
            return jnp.power(self.h, -2.0)
        return jnp.ones_like(self.h)

    @property
    def Mh_msun(self) -> Array:
        """Halo mass grid in ``h``-free physical ``Msun``, shape ``(NMh,)``."""
        if self.use_little_h:
            return self.Mh / self.h
        return self.Mh

    @property
    def log10Mh_msun(self) -> Array:
        """``log10(Mh / Msun)`` in ``h``-free dex, shape ``(NMh,)``."""
        if self.use_little_h:
            return self.log10Mh - jnp.log10(self.h)
        return self.log10Mh

    @property
    def k_mpc_inv(self) -> Array:
        """Comoving wavenumber grid in ``h``-free ``cMpc^-1``, shape ``(Nk,)``."""
        if self.use_little_h:
            return self.k * self.h
        return self.k

    @property
    def chi_mpc(self) -> Array:
        """Comoving radial distance ``chi(z)`` in ``h``-free ``cMpc``, shape ``(Nz,)``."""
        if self.use_little_h:
            return self.chi / self.h
        return self.chi

    @property
    def chi_star_mpc(self) -> Array | None:
        """Comoving distance to CMB last scattering ``chi_*`` in ``h``-free ``cMpc``, scalar ``()`` or ``None``."""
        if self.chi_star is None:
            return None
        if self.use_little_h:
            return self.chi_star / self.h
        return self.chi_star

    @property
    def pk_nl_mpc3(self) -> Array | None:
        """Nonlinear total-matter ``P_mm^nl(k, z)`` in ``h``-free ``cMpc^3``, shape ``(Nk, Nz)`` or ``None``."""
        if self.pk_nl_grid is None:
            return None
        if self.use_little_h:
            return self.pk_nl_grid / (self.h * self.h * self.h)
        return self.pk_nl_grid

    @property
    def dchi_dz_mpc(self) -> Array:
        """Comoving ``d chi / d z`` in ``h``-free ``cMpc``, shape ``(Nz,)``."""
        if self.use_little_h:
            return self.dchi_dz / self.h
        return self.dchi_dz

    @property
    def rho_crit_grid(self) -> Array:
        """Proper critical density ``rho_crit(z)`` in active grid units, shape ``(Nz,)``.

        Units are ``Msun pMpc^-3`` (``use_little_h=False``) or
        ``(Msun / h) (pMpc / h)^-3`` (``use_little_h=True``).
        """
        return self.rho_crit * self.density_h_factor

    @property
    def rho_crit_comoving_grid(self) -> Array:
        """Comoving critical density ``rho_crit(z) / (1 + z)^3`` in grid units, shape ``(Nz,)``.

        Units are ``Msun cMpc^-3`` (``use_little_h=False``) or
        ``(Msun / h) (cMpc / h)^-3`` (``use_little_h=True``).
        """
        one_plus_z = 1.0 + self.z
        return self.rho_crit_grid / (one_plus_z * one_plus_z * one_plus_z)

    @property
    def mean_density0_grid(self) -> Array:
        """Present comoving total-matter density ``rho_m,0`` in grid units, scalar ``()``.

        Units are ``Msun cMpc^-3`` (``use_little_h=False``) or
        ``(Msun / h) (cMpc / h)^-3`` (``use_little_h=True``).
        """
        return self.mean_density0 * self.density_h_factor

    @property
    def mean_cb_density0_grid(self) -> Array:
        """Present comoving CDM+baryon density ``rho_cb,0`` in grid units, scalar ``()``.

        Units are ``Msun cMpc^-3`` (``use_little_h=False``) or
        ``(Msun / h) (cMpc / h)^-3`` (``use_little_h=True``).
        """
        return self.mean_cb_density0 * self.density_h_factor

    @property
    def H0_over_c_grid(self) -> Array:
        """``H_0 / c`` in active grid inverse-length units, scalar ``()``.

        Units are ``cMpc^-1`` when ``use_little_h=False``, or exact
        ``100 / c`` [``h cMpc^-1``] when ``use_little_h=True`` (with exact zero
        derivatives w.r.t. ``H0`` and ``h``) so lensing/magnification kernels
        ``W_mu`` match ``W_g`` units.
        """
        if self.use_little_h:
            return jnp.full_like(self.H0, 100.0 / self.c_km_s)
        return self.H0 / self.c_km_s

    @property
    def Ez(self) -> Array:
        """Exact dimensionless expansion rate ``E(z) = H(z) / H_0``, shape ``(Nz,)``."""
        return self.Hz / self.H0

    def matter_density0_grid(self, *, use_cb: bool = True) -> Array:
        """Comoving background matter density ``rho_0`` in active grid units, scalar ``()``.

        Units are ``Msun cMpc^-3`` (``use_little_h=False``) or
        ``(Msun / h) (cMpc / h)^-3`` (``use_little_h=True``).

        Args:
            use_cb: If ``True`` (default, Castorina+2014), returns CDM+baryon
                ``mean_cb_density0_grid``; if ``False``, returns total-matter
                ``mean_density0_grid``.

        Raises:
            TypeError: If ``use_cb`` is not a Python ``bool``.
        """
        cb = _check_bool_flag(use_cb, "use_cb")
        return self.mean_cb_density0_grid if cb else self.mean_density0_grid

    def matter_pk_grid(self, *, use_cb: bool = True) -> Array:
        """Linear matter power spectrum ``P(k, z)`` in active grid units, shape ``(Nk, Nz)``.

        Units are ``cMpc^3`` (``use_little_h=False``) or ``(cMpc / h)^3``
        (``use_little_h=True``).

        Args:
            use_cb: If ``True`` (default, Castorina+2014), returns CDM+baryon
                ``pk_cb_grid``; if ``False``, returns total-matter ``pk_grid``.

        Raises:
            TypeError: If ``use_cb`` is not a Python ``bool``.
        """
        cb = _check_bool_flag(use_cb, "use_cb")
        return self.pk_cb_grid if cb else self.pk_grid

    def matter_omega_z(self, *, use_cb: bool = True) -> Array:
        """Redshift-dependent matter density parameter ``Omega(z)`` [dimensionless], shape ``(Nz,)``.

        Args:
            use_cb: If ``True`` (default, Castorina+2014), returns ``Ocb_z``;
                if ``False``, returns total-matter ``Om_z``.

        Raises:
            TypeError: If ``use_cb`` is not a Python ``bool``.
        """
        cb = _check_bool_flag(use_cb, "use_cb")
        return self.Ocb_z if cb else self.Om_z

    def baryon_fraction(self, *, use_cb: bool = True) -> Array:
        """Cosmic baryon fraction ``f_b(z) = Omega_b(z) / Omega_matter(z)`` [dimensionless], shape ``(Nz,)``.

        Strictly ``h``-invariant and double-``jnp.where`` guarded on both
        numerator and denominator so non-positive or non-finite entries return
        ``NaN`` without ``0 * inf`` VJP leakage into valid siblings or shared
        upstream parameters.

        Args:
            use_cb: If ``True`` (default, Castorina+2014 collapsing matter),
                returns ``Ob_z / Ocb_z``; if ``False`` (total matter including
                free-streaming neutrinos), returns ``Ob_z / Om_z``.

        Raises:
            TypeError: If ``use_cb`` is not a Python ``bool``.
        """
        cb = _check_bool_flag(use_cb, "use_cb")
        denom = self.Ocb_z if cb else self.Om_z
        is_valid = (denom > 0.0) & jnp.isfinite(denom) & jnp.isfinite(self.Ob_z)
        safe_ob = jnp.where(is_valid, self.Ob_z, 0.0)
        safe_denom = jnp.where(is_valid, denom, 1.0)
        return jnp.where(is_valid, safe_ob / safe_denom, jnp.nan)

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
        - ``use_little_h`` transition (when ``chi_star`` is present and not
          explicitly overridden) -> rescales ``chi_star`` by ``new_h``
          (``False -> True``) or divides by old ``self.h`` (``True -> False``).
        - ``use_little_h`` transition (when ``pk_nl_grid`` is present and not
          explicitly overridden) -> rescales ``pk_nl_grid`` by ``new_h**3``
          (``False -> True``) or divides by old ``self.h**3`` (``True -> False``)
          on a pure unit flip; drops ``pk_nl_grid`` with a ``UserWarning`` if
          cosmology/grid shapes or concrete ``k``/``pk_grid``/``pk_cb_grid``
          content also changed beyond unit rescaling.
        - ``pk_nl_grid`` drop rule -> automatically dropped with a
          ``UserWarning`` whenever ``k``, ``z``, ``pk_grid``, ``pk_cb_grid``,
          ``H0``, ``Om0``, ``Ode0``, ``Ok0``, ``Ob_z``, ``Om_z``, ``Ocb0``,
          ``Ocb_z``, ``Onu0``, ``Onu_z``, ``rho_crit``, ``mean_density0``,
          ``mean_cb_density0``, ``Hz``, or ``mnu`` are overridden without
          passing a new ``pk_nl_grid``. (Note: ``h`` is a frozen dataclass field
          derived from ``H0`` and is not an override key.)
        - ``pk_grid`` -> updates ``pk_cb_grid`` **only** when ``mnu == 0``
          (massless grids); on massive-neutrino grids (``mnu > 0``),
          ``self.pk_cb_grid`` is preserved untouched unless ``pk_cb_grid`` is
          also explicitly passed.
        - ``Om0``, ``Ocb0``, ``Onu0``, ``mean_density0``, ``mean_cb_density0``
          are preserved verbatim unless explicitly overridden.
        - **Not auto-recomputed:** ``hmf_grid``, ``dlnpk_dlnk``, and ``chi_star``
          are preserved verbatim when overriding ``pk_grid``, ``pk_cb_grid``,
          ``k``, ``Mh``, ``chi``, ``H0``, or ``Om0`` (aside from the
          ``use_little_h`` unit rescaling of ``chi_star`` noted above).
          Recompute them explicitly (e.g., via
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
            "chi_star",
            "Ok0",
            "pk_nl_grid",
        }
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(
                f"Unknown CosmologyGrid override field(s): {sorted(unknown)}."
            )

        if "use_little_h" in kwargs:
            eff_use_little_h = _check_bool_flag(kwargs["use_little_h"], "use_little_h")
        else:
            eff_use_little_h = self.use_little_h

        if eff_use_little_h != self.use_little_h:
            required_h_fields = ("k", "Mh", "chi", "pk_grid", "pk_cb_grid", "hmf_grid")
            missing_h = [f for f in required_h_fields if f not in kwargs]
            if missing_h:
                raise ValueError(
                    f"Changing use_little_h ({self.use_little_h} -> {eff_use_little_h}) "
                    "in with_overrides requires explicitly passing all converted "
                    f"h-dependent grid arrays; missing {missing_h}. Construct a new "
                    "Cosmology(..., use_little_h=...) or CosmologyGrid.from_arrays(...) "
                    "to convert bases consistently."
                )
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

        if (
            eff_use_little_h != self.use_little_h
            and "chi_star" not in kwargs
            and self.chi_star is not None
        ):
            if eff_use_little_h:
                new_h = jnp.asarray(kwargs.get("H0", self.H0), dtype=jnp.float64) / 100.0
                chi_star_val: Array | None = self.chi_star * new_h
            else:
                chi_star_val = self.chi_star / self.h
        else:
            chi_star_val = self.chi_star

        _pk_nl_invalidating = frozenset(
            {
                "k",
                "z",
                "pk_grid",
                "pk_cb_grid",
                "H0",
                "Om0",
                "Ode0",
                "Ok0",
                "Ob_z",
                "Om_z",
                "Ocb0",
                "Ocb_z",
                "Onu0",
                "Onu_z",
                "rho_crit",
                "mean_density0",
                "mean_cb_density0",
                "Hz",
                "mnu",
            }
        )
        _pk_nl_cosmo = frozenset(
            {
                "z",
                "H0",
                "Om0",
                "Ode0",
                "Ok0",
                "Ob_z",
                "Om_z",
                "Ocb0",
                "Ocb_z",
                "Onu0",
                "Onu_z",
                "rho_crit",
                "mean_density0",
                "mean_cb_density0",
                "Hz",
                "mnu",
            }
        )
        if "pk_nl_grid" not in kwargs and self.pk_nl_grid is not None:
            if eff_use_little_h == self.use_little_h:
                hit = sorted(_pk_nl_invalidating.intersection(kwargs))
                if hit:
                    warnings.warn(
                        f"Dropping stale pk_nl_grid in CosmologyGrid.with_overrides "
                        f"because {hit} changed without passing pk_nl_grid.",
                        UserWarning,
                        stacklevel=2,
                    )
                    pk_nl_val: Array | None = None
                else:
                    pk_nl_val = self.pk_nl_grid
            else:
                k_shape_chg = (
                    "k" in kwargs
                    and jnp.asarray(kwargs["k"]).shape != self.k.shape
                )
                pk_shape_chg = (
                    "pk_grid" in kwargs
                    and jnp.asarray(kwargs["pk_grid"]).shape != self.pk_grid.shape
                )
                pkcb_shape_chg = (
                    "pk_cb_grid" in kwargs
                    and jnp.asarray(kwargs["pk_cb_grid"]).shape != self.pk_cb_grid.shape
                )
                hit_cosmo = sorted(_pk_nl_cosmo.intersection(kwargs))
                content_chg = False
                if not (hit_cosmo or k_shape_chg or pk_shape_chg or pkcb_shape_chg):
                    h_np = _try_concrete_np(self.h)
                    k_old_np = _try_concrete_np(self.k)
                    k_new_np = _try_concrete_np(kwargs["k"])
                    pk_old_np = _try_concrete_np(self.pk_grid)
                    pk_new_np = _try_concrete_np(kwargs["pk_grid"])
                    pkcb_old_np = _try_concrete_np(self.pk_cb_grid)
                    pkcb_new_np = _try_concrete_np(kwargs["pk_cb_grid"])
                    vals = (
                        h_np,
                        k_old_np,
                        k_new_np,
                        pk_old_np,
                        pk_new_np,
                        pkcb_old_np,
                        pkcb_new_np,
                    )
                    if all(v is not None for v in vals):
                        if any(not np.all(np.isfinite(v)) for v in vals):  # type: ignore[arg-type]
                            content_chg = True
                        else:
                            h_val = float(h_np)  # type: ignore[arg-type]
                            h3 = h_val * h_val * h_val
                            if eff_use_little_h:
                                k_exp = k_old_np / h_val  # type: ignore[operator]
                                pk_exp = pk_old_np * h3  # type: ignore[operator]
                                pkcb_exp = pkcb_old_np * h3  # type: ignore[operator]
                            else:
                                k_exp = k_old_np * h_val  # type: ignore[operator]
                                pk_exp = pk_old_np / h3  # type: ignore[operator]
                                pkcb_exp = pkcb_old_np / h3  # type: ignore[operator]
                            content_chg = not (
                                np.allclose(k_new_np, k_exp, rtol=1e-9, atol=0.0)  # type: ignore[arg-type]
                                and np.allclose(pk_new_np, pk_exp, rtol=1e-9, atol=0.0)  # type: ignore[arg-type]
                                and np.allclose(pkcb_new_np, pkcb_exp, rtol=1e-9, atol=0.0)  # type: ignore[arg-type]
                            )
                if hit_cosmo or k_shape_chg or pk_shape_chg or pkcb_shape_chg or content_chg:
                    warnings.warn(
                        "Dropping stale pk_nl_grid in CosmologyGrid.with_overrides "
                        "because cosmology, grid shapes, or concrete k/P(k) content "
                        "changed without passing pk_nl_grid.",
                        UserWarning,
                        stacklevel=2,
                    )
                    pk_nl_val = None
                elif eff_use_little_h:
                    new_h = jnp.asarray(kwargs.get("H0", self.H0), dtype=jnp.float64) / 100.0
                    pk_nl_val = self.pk_nl_grid * (new_h * new_h * new_h)
                else:
                    pk_nl_val = self.pk_nl_grid / (self.h * self.h * self.h)
        else:
            pk_nl_val = self.pk_nl_grid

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
            "chi_star": chi_star_val,
            "Ok0": self.Ok0,
            "pk_nl_grid": pk_nl_val,
        }
        base.update(kwargs)
        base["_warn_little_h"] = eff_use_little_h and not self.use_little_h
        base["_warn_stacklevel"] = 4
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
            chi_star=getattr(cosmo, "chi_star", None),
            Ok0=float(getattr(cosmo, "Ok0", 0.0)),
            pk_nl_grid=getattr(cosmo, "pk_nl_grid", None),
            _warn_little_h=False,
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
        chi_star: Any | None = None,
        Ok0: float = 0.0,
        pk_nl_grid: Any | None = None,
        _warn_little_h: bool = True,
        _warn_stacklevel: int = 3,
    ) -> "CosmologyGrid":
        """Build a validated :class:`CosmologyGrid` directly from arrays.

        Suitable for fast unit tests without CAMB and for Phase 2
        differentiable cosmology providers. Optional massive-neutrino fields
        (``pk_cb_grid``, ``Ocb0``, ``Onu0``, ``Ocb_z``, ``Onu_z``,
        ``mean_cb_density0``, ``mnu``) default cleanly to the massless limit
        when omitted. ``dlnpk_dlnk`` may be passed with canonical 2D shape
        ``(Nk, Nz)`` or legacy 1D shape ``(Nk,)`` (broadcast to ``(Nk, Nz)``).

        Raises:
            TypeError: If ``use_little_h`` is not a Python ``bool``.
            ValueError: If array ranks, shapes, ``c_km_s``, or positivity
                constraints are violated.

        Warns:
            UserWarning: When ``use_little_h=True`` is requested directly.
        """
        use_h_flag = _check_bool_flag(use_little_h, "use_little_h")
        c_val = float(c_km_s)
        if not math.isfinite(c_val) or c_val <= 0.0:
            raise ValueError(
                f"CosmologyGrid.c_km_s must be finite and strictly positive, got {c_km_s}."
            )
        ok0_val = float(Ok0)
        if not math.isfinite(ok0_val):
            raise ValueError(
                f"CosmologyGrid.Ok0 must be finite, got {Ok0}."
            )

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

        # Validate positivity and finiteness of raw concrete z, k, Mh independently
        # via NumPy so concrete closure values are still validated inside jax.jit.
        _check_concrete_bounds(
            _try_concrete_np(z),
            strict_gt=-1.0,
            message="CosmologyGrid.z must be finite and > -1.",
        )
        _check_concrete_bounds(
            _try_concrete_np(k),
            strict_gt=0.0,
            message="CosmologyGrid.k must be finite and strictly positive.",
        )
        _check_concrete_bounds(
            _try_concrete_np(Mh),
            strict_gt=0.0,
            message="CosmologyGrid.Mh must be finite and strictly positive.",
        )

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

        # Validate positivity & finiteness independently on raw concrete inputs
        # (via NumPy) so one traced field never skips concrete validation of
        # remaining fields, even inside jax.jit.
        _check_concrete_bounds(
            _try_concrete_np(chi),
            strict_gt=0.0,
            message="CosmologyGrid.chi must be finite and strictly positive.",
        )
        _check_concrete_bounds(
            _try_concrete_np(Hz),
            strict_gt=0.0,
            message="CosmologyGrid.Hz must be finite and strictly positive.",
        )
        _check_concrete_bounds(
            _try_concrete_np(H0),
            strict_gt=0.0,
            message="CosmologyGrid.H0 must be finite and strictly positive.",
        )
        om0_np = _try_concrete_np(Om0)
        _check_concrete_bounds(
            om0_np,
            strict_gt=0.0,
            message="CosmologyGrid.Om0 must be finite and strictly positive.",
        )
        ocb0_np = om0_np if Ocb0 is None else _try_concrete_np(Ocb0)
        _check_concrete_bounds(
            ocb0_np,
            strict_gt=0.0,
            message="CosmologyGrid.Ocb0 must be finite and strictly positive.",
        )
        if om0_np is not None and ocb0_np is not None and bool(ocb0_np > om0_np * (1.0 + 1e-12)):
            raise ValueError("CosmologyGrid.Ocb0 must be <= Om0.")
        onu0_np = (
            (om0_np - ocb0_np if (om0_np is not None and ocb0_np is not None) else None)
            if Onu0 is None
            else _try_concrete_np(Onu0)
        )
        if onu0_np is not None:
            onu0_tol = -1e-12 * float(om0_np) if om0_np is not None else -1e-15
            _check_concrete_bounds(
                onu0_np,
                ge=onu0_tol,
                message="CosmologyGrid.Onu0 must be finite and >= 0.",
            )
        rho0_np = _try_concrete_np(mean_density0)
        _check_concrete_bounds(
            rho0_np,
            strict_gt=0.0,
            message="CosmologyGrid.mean_density0 must be finite and strictly positive.",
        )
        if mean_cb_density0 is None:
            if Ocb0 is None:
                rhocb0_np = rho0_np
            elif rho0_np is not None and ocb0_np is not None and om0_np is not None:
                rhocb0_np = rho0_np * (ocb0_np / om0_np)
            else:
                rhocb0_np = None
        else:
            rhocb0_np = _try_concrete_np(mean_cb_density0)
        _check_concrete_bounds(
            rhocb0_np,
            strict_gt=0.0,
            message="CosmologyGrid.mean_cb_density0 must be finite and strictly positive.",
        )
        _check_concrete_bounds(
            _try_concrete_np(Ob_z),
            ge=0.0,
            message="CosmologyGrid.Ob_z must be finite and >= 0.",
        )
        omz_np = _try_concrete_np(Om_z)
        _check_concrete_bounds(
            omz_np,
            strict_gt=0.0,
            message="CosmologyGrid.Om_z must be finite and strictly positive.",
        )
        _check_concrete_bounds(
            _try_concrete_np(rho_crit),
            strict_gt=0.0,
            message="CosmologyGrid.rho_crit must be finite and strictly positive.",
        )
        ocbz_np = omz_np if Ocb_z is None else _try_concrete_np(Ocb_z)
        _check_concrete_bounds(
            ocbz_np,
            strict_gt=0.0,
            message="CosmologyGrid.Ocb_z must be finite and strictly positive.",
        )
        if omz_np is not None and ocbz_np is not None and bool(np.any(ocbz_np > omz_np * (1.0 + 1e-12))):
            raise ValueError("CosmologyGrid.Ocb_z must be <= Om_z.")
        onuz_np = (
            (omz_np - ocbz_np if (omz_np is not None and ocbz_np is not None) else None)
            if Onu_z is None
            else _try_concrete_np(Onu_z)
        )
        if onuz_np is not None:
            onuz_tol = -1e-12 * omz_np if omz_np is not None else -1e-15
            if bool(np.any(~np.isfinite(onuz_np) | (onuz_np < onuz_tol))):
                raise ValueError("CosmologyGrid.Onu_z must be finite and >= 0.")
        _check_concrete_bounds(
            _try_concrete_np(mnu),
            ge=0.0,
            message="CosmologyGrid.mnu must be finite and >= 0.",
        )

        if dchi_dz is None:
            dchi_dz_a = (c_val / Hz_a) * (h_a if use_h_flag else 1.0)
        else:
            dchi_dz_a = jnp.asarray(dchi_dz, dtype=jnp.float64)
            if dchi_dz_a.shape != (nz,):
                raise ValueError(
                    f"CosmologyGrid.dchi_dz expected shape {(nz,)}, got {dchi_dz_a.shape}."
                )

        if geom_factor is None:
            chi_raw = jax.lax.stop_gradient(chi_a)
            dchi_raw = jax.lax.stop_gradient(dchi_dz_a)
            bad_geom = (
                (~jnp.isfinite(chi_raw))
                | (chi_raw <= 0.0)
                | (~jnp.isfinite(dchi_raw))
            )
            safe_chi = jnp.where(bad_geom, 1.0, chi_a)
            safe_dchi = jnp.where(bad_geom, 0.0, dchi_dz_a)
            g_val = (safe_dchi / safe_chi) / safe_chi
            bad_geom = bad_geom | (~jnp.isfinite(jax.lax.stop_gradient(g_val)))
            geom_factor_a = jnp.where(bad_geom, jnp.nan, g_val)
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

        if chi_star is None:
            chi_star_a: Array | None = None
        else:
            chi_star_a = jnp.asarray(chi_star, dtype=jnp.float64)
            if chi_star_a.ndim != 0:
                raise ValueError(
                    f"CosmologyGrid.chi_star must be scalar (), got shape {chi_star_a.shape}."
                )
            _check_concrete_bounds(
                _try_concrete_np(chi_star),
                strict_gt=0.0,
                message="CosmologyGrid.chi_star must be finite and strictly positive.",
            )

        if pk_nl_grid is None:
            pk_nl_a: Array | None = None
        else:
            pk_nl_a = jnp.asarray(pk_nl_grid, dtype=jnp.float64)
            if pk_nl_a.shape != (nk, nz):
                raise ValueError(
                    f"CosmologyGrid.pk_nl_grid expected shape {(nk, nz)}, got {pk_nl_a.shape}."
                )
            _check_concrete_bounds(
                _try_concrete_np(pk_nl_grid),
                strict_gt=0.0,
                message="CosmologyGrid.pk_nl_grid must be finite and strictly positive.",
            )

        if use_h_flag and _warn_little_h:
            _warn_little_h_basis(stacklevel=_warn_stacklevel)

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
            use_little_h=use_h_flag,
            c_km_s=c_val,
            chi_star=chi_star_a,
            Ok0=ok0_val,
            pk_nl_grid=pk_nl_a,
        )
