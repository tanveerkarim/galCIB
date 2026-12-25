"""Fixed-cosmology CAMB provider supporting massive neutrinos and custom HMF overrides.

Computes exact background expansion (``H(z)``, ``chi(z)``, ``dchi/dz``,
``Omega_i(z)``, ``rho_crit(z)``), linear total-matter and CDM+baryon power
spectra (``P_mm(k, z)`` and ``P_cb(k, z)``), 2D logarithmic slope
``d ln P_cb(k, z) / d ln k``, and pure-JAX Tinker+2008 halo mass function
``hmf_grid`` directly via ``camb`` (zero Colossus dependency).

Massive-Neutrino Convention
---------------------------
When ``sum m_nu > 0`` (including the default Astropy ``Planck18`` cosmology
with ``m_nu = [0, 0, 0.06] eV``):

- ``Om0``, ``Om_z``, ``mean_density0``, and ``pk_grid`` correspond to **total**
  matter (CDM + baryons + massive neutrinos), matching CAMB and Planck 2018
  Table 2 (``Om0 ≈ 0.3111`` for ``Planck18``; note Astropy's ``Planck18.Om0 =
  0.30966`` is CDM + baryons only and excludes ``Onu0``).
- ``Ocb0``, ``Ocb_z``, ``mean_cb_density0``, ``pk_cb_grid``, and
  ``dlnpk_dlnk`` correspond to **CDM + baryons** only, used for halo collapse
  (``hmf_grid``, ``sigma(R)``, ``nu``, ``b_h``) following Castorina et al.
  (2014, arXiv:1311.1212) and Costanzi et al. (2013, arXiv:1311.1514).
"""

import math
import warnings
from typing import Any

import camb
import numpy as np
from astropy import constants as const
from astropy import units as u

# Physical critical density at H = 100 km s^-1 Mpc^-1:
#   3 * (100 km/s/Mpc)^2 / (8 pi G) in Msun Mpc^-3 (~2.775366272458e11)
_RHO_CRIT_100_MSUN_MPC3: float = float(
    (
        3.0 * (100.0 * u.km / u.s / u.Mpc) ** 2 / (8.0 * np.pi * const.G)
    ).to_value(u.Msun / u.Mpc**3)
)
_SPEED_OF_LIGHT_KM_S: float = 299792.458
_CAMB_MAX_DIRECT_REDSHIFTS: int = 100

# Named cosmology presets (Planck 2018 Table 2 Col. 6, TT,TE,EE+lowE+lensing+BAO)
COSMOLOGY_PRESETS: dict[str, dict[str, Any]] = {
    "planck18": {
        "H0": 67.66,
        "Ob0": 0.04897,
        "Odm0": 0.26069,
        "mnu": 0.06,
        "n_massive_neutrinos": 1,
        "Neff": 3.046,
        "Tcmb0": 2.7255,
        "Ok0": 0.0,
        "w0": -1.0,
        "wa": 0.0,
        "sigma8": 0.8102,
        "ns": 0.9665,
    },
    "planck18_massless": {
        "H0": 67.66,
        "Ob0": 0.0490,
        "Odm0": 0.3111 - 0.0490,
        "mnu": 0.0,
        "n_massive_neutrinos": 0,
        "Neff": 3.046,
        "Tcmb0": 2.7255,
        "Ok0": 0.0,
        "w0": -1.0,
        "wa": 0.0,
        "sigma8": 0.8102,
        "ns": 0.9665,
    },
}


def _eval_pk_with_low_k_extrap(
    pk_interp: Any,
    zs: np.ndarray,
    k_phys: np.ndarray,
    scale: float,
    ns: float,
) -> np.ndarray:
    """Evaluate ``P(k, z)`` from CAMB's ``PKInterpolator`` with primordial low-``k`` extension.

    CAMB's ``get_matter_power_interpolator`` clamps flat below ``pk_interp.kmin``
    (~``5e-5 Mpc^-1``). For any ``k < kmin`` (super-horizon scales where the
    transfer function ``T(k) -> 1``), extend continuously as
    ``P(k, z) = P(kmin, z) * (k / kmin)**ns`` so ``P(k)`` and ``dlnpk_dlnk``
    remain mutually consistent across arbitrary ``k`` grids.
    """
    kmin_camb = float(pk_interp.kmin)
    k_eval = np.maximum(k_phys, kmin_camb)
    pk = np.atleast_2d(pk_interp.P(zs, k_eval)).astype(np.float64).T * scale
    low_mask = k_phys < kmin_camb
    if np.any(low_mask):
        pk[low_mask, :] *= (k_phys[low_mask, None] / kmin_camb) ** ns
    return pk


def _extract_params_from_astropy(
    astro: Any,
    *,
    mnu_override: float | None,
    n_massive_override: int | None,
) -> dict[str, Any]:
    """Extract CAMB-compatible background parameters from an Astropy cosmology."""
    H0 = float(astro.H0.to_value(u.km / u.s / u.Mpc))
    if astro.Ob0 is None or not math.isfinite(float(astro.Ob0)) or float(astro.Ob0) <= 0.0:
        raise ValueError(
            "astropy_cosmo must specify a strictly positive baryon density Ob0 "
            "to initialize CAMB."
        )
    Ob0 = float(astro.Ob0)
    Odm0 = float(astro.Odm0)
    Tcmb0 = float(astro.Tcmb0.to_value(u.K))
    if Tcmb0 <= 0.0:
        warnings.warn(
            f"astropy_cosmo ({type(astro).__name__}) has Tcmb0={Tcmb0:g} K "
            "(no CMB radiation); substituting Tcmb0=2.7255 K for CAMB "
            "(adds radiation density Ogamma0 ~ 5.4e-5).",
            UserWarning,
            stacklevel=3,
        )
        Tcmb0 = 2.7255
    Neff = float(astro.Neff)
    Ok0 = float(astro.Ok0)
    if hasattr(astro, "wp") or hasattr(astro, "wz"):
        raise ValueError(
            f"Unsupported Astropy dark-energy cosmology {type(astro).__name__!r}: "
            "CAMB supports LambdaCDM, wCDM, and w0waCDM parameterizations."
        )
    w0 = float(getattr(astro, "w0", -1.0))
    wa = float(getattr(astro, "wa", 0.0))

    neutrino_hierarchy = "degenerate"
    if mnu_override is not None:
        mnu_val = float(mnu_override)
        if not math.isfinite(mnu_val) or mnu_val < 0.0:
            raise ValueError(f"mnu must be finite and >= 0, got {mnu_override}.")
        if n_massive_override is not None:
            n_mass = int(n_massive_override)
        else:
            n_mass = 0 if mnu_val == 0.0 else 1
    else:
        raw_mnu = getattr(astro, "m_nu", None)
        if raw_mnu is None:
            mnu_val = 0.0
            n_mass = 0
        else:
            m_arr = np.atleast_1d(raw_mnu.to_value(u.eV)).astype(np.float64)
            pos = m_arr[m_arr > 0.0]
            mnu_val = float(np.sum(pos))
            n_mass = int(pos.size)
            if n_mass > 1 and not np.allclose(pos, pos[0], rtol=1e-6):
                # Unequal mass eigenstates: distinguish normal vs inverted via
                # exact mass-splitting gaps on the full sorted spectrum
                # (delta_m32 < delta_m21 <=> inverted hierarchy, valid from
                # minimal to quasi-degenerate sum m_nu).
                m_sorted = np.sort(m_arr)
                if m_sorted.size >= 3:
                    neutrino_hierarchy = (
                        "inverted"
                        if (m_sorted[-1] - m_sorted[-2]) < (m_sorted[-2] - m_sorted[-3])
                        else "normal"
                    )
                else:
                    neutrino_hierarchy = "normal"
        if n_massive_override is not None:
            n_mass = int(n_massive_override)
            # Explicit eigenstate-count override supersedes Astropy's spectrum,
            # so use CAMB's degenerate hierarchy (otherwise CAMB ignores
            # num_massive_neutrinos under normal/inverted hierarchy).
            neutrino_hierarchy = "degenerate"

    if mnu_val == 0.0 and n_mass != 0:
        raise ValueError(
            f"n_massive_neutrinos must be 0 when mnu == 0, got {n_mass}."
        )
    if mnu_val > 0.0 and n_mass <= 0:
        raise ValueError(
            f"n_massive_neutrinos must be >= 1 when mnu > 0, got {n_mass}."
        )

    return {
        "H0": H0,
        "Ob0": Ob0,
        "Odm0": Odm0,
        "mnu": mnu_val,
        "n_massive_neutrinos": n_mass,
        "neutrino_hierarchy": neutrino_hierarchy,
        "Neff": Neff,
        "Tcmb0": Tcmb0,
        "Ok0": Ok0,
        "w0": w0,
        "wa": wa,
    }


class Cosmology:
    """Fixed-cosmology CAMB provider with massive-neutrino and HMF support.

    Defaults to Astropy ``Planck18`` (``H0=67.66``, ``Ob0=0.04897``,
    ``Odm0=0.26069``, ``m_nu=[0, 0, 0.06] eV``, ``sigma8=0.8102``,
    ``ns=0.9665``) evaluated directly in CAMB. Pass either ``astropy_cosmo``
    (any Astropy cosmology with ``Ob0``) or ``preset`` (``"planck18"`` or
    ``"planck18_massless"``).

    Args:
        zs: 1D redshift grid ``(Nz,)`` [dimensionless], ``z >= 0``.
        ks: 1D strictly increasing wavenumber grid ``(Nk,)`` in ``Mpc^-1``
            (or ``h Mpc^-1`` when ``use_little_h=True``).
        Mh: 1D strictly positive halo mass grid ``(NMh,)`` in ``Msun``
            (or ``Msun / h`` when ``use_little_h=True``).
        astropy_cosmo: Optional ``astropy.cosmology.Cosmology`` instance.
        preset: Optional named preset key in :data:`COSMOLOGY_PRESETS`
            (``"planck18"`` or ``"planck18_massless"``). Mutually exclusive
            with ``astropy_cosmo``.
        sigma8: Target linear total-matter ``sigma_8(z=0)`` (default ``0.8102``
            when ``As`` is ``None``). Mutually exclusive with ``As``.
        ns: Scalar spectral index ``n_s`` (default ``0.9665``).
        As: Optional primordial scalar amplitude ``A_s``. When provided,
            ``sigma8`` must be ``None`` and ``self.sigma8`` is read from CAMB.
        mnu: Optional override for sum of neutrino masses ``sum m_nu`` [eV].
        n_massive_neutrinos: Optional override for number of massive neutrino
            eigenstates.
        use_little_h: If ``True``, input/output ``k``, ``Mh``, ``chi``,
            ``dchi_dz``, ``chi_star``, ``pk_grid``, ``pk_cb_grid``, and
            ``hmf_grid`` use little-``h`` units and a ``UserWarning`` is emitted;
            ``False`` (default) uses canonical ``h``-free comoving units. Must be
            a Python ``bool``.
        hmf_grid: Optional user-supplied custom halo mass function array of
            shape ``(NMh, Nz)`` in the active unit convention
            (``Mpc^-3 dex^-1`` or ``h^3 Mpc^-3 dex^-1``). When supplied,
            bypasses internal pure-JAX Tinker+2008 HMF computation.
        hmf_delta_h: Overdensity threshold for internal Tinker+2008 HMF
            (default ``200.0``).
        hmf_delta_wrt: Overdensity reference for internal Tinker+2008 HMF
            (``"mean"`` or ``"crit"``, default ``"mean"``).
        hmf_use_cb: If ``True`` (default), apply Castorina+2014 / Costanzi+2013
            ``P_cb + rho_cb,0`` prescription in internal Tinker+2008 HMF.
        camb_kmax: Optional CAMB transfer ``kmax`` [``Mpc^-1``]. Defaults to
            ``max(1.25 * k_phys.max(), 20.0)`` with power-law extrapolation
            to ``1e4 Mpc^-1`` for high-``k`` HMF quadrature (converged to
            ``< 0.015%`` for ``M_h >= 1e9 Msun``; pass ``camb_kmax=150.0``
            for sub-percent HMF accuracy down to ``1e7 Msun``).
        compute_pk_nl: If ``True`` (default), also evaluate the nonlinear
            total-matter power spectrum ``P_mm^nl(k, z)`` via CAMB
            Halofit/HMCode on a cloned ``pars``/``results`` pair (leaving
            ``self.camb_params`` and ``self.camb_results`` untouched) and store
            it on ``self.pk_nl_grid``. Pass ``False`` for fast linear-only runs.
        halofit_version: CAMB nonlinear prescription name (validated against
            ``camb.nonlinear.halofit_version_names``; default ``"mead2020"``).

    Notes:
        For linear power spectra, CAMB is evaluated in a single pass with
        ``WantCls=False`` and rescaled linearly to target ``sigma8``;
        ``self.camb_results`` retains the initial unscaled ``As`` and
        ``self.camb_pk_scale`` stores the exact linear scaling factor
        ``(self.sigma8 / camb_results.get_sigma8_0())**2``. Also populates
        ``self.z_star`` (CAMB ``get_derived_params()["zstar"]``) and
        ``self.chi_star`` (comoving distance to ``z_star`` in ``cMpc`` or
        ``cMpc / h``).
    """

    def __init__(
        self,
        zs: Any,
        ks: Any,
        Mh: Any,
        *,
        astropy_cosmo: Any | None = None,
        preset: str | None = None,
        sigma8: float | None = None,
        ns: float | None = None,
        As: float | None = None,
        mnu: float | None = None,
        n_massive_neutrinos: int | None = None,
        use_little_h: bool = False,
        hmf_grid: Any | None = None,
        hmf_delta_h: float = 200.0,
        hmf_delta_wrt: str = "mean",
        hmf_use_cb: bool = True,
        camb_kmax: float | None = None,
        compute_pk_nl: bool = True,
        halofit_version: str = "mead2020",
    ) -> None:
        if preset is not None and astropy_cosmo is not None:
            raise ValueError(
                "Specify at most one of `preset` or `astropy_cosmo`."
            )
        if sigma8 is not None and As is not None:
            raise ValueError("Specify at most one of `sigma8` or `As`.")

        self.z = np.asarray(zs, dtype=np.float64)
        self.k = np.asarray(ks, dtype=np.float64)
        self.Mh = np.asarray(Mh, dtype=np.float64)
        if self.z.ndim != 1 or self.k.ndim != 1 or self.Mh.ndim != 1:
            raise ValueError(
                f"zs, ks, Mh must be 1D arrays; got shapes "
                f"{self.z.shape}, {self.k.shape}, {self.Mh.shape}."
            )
        if self.z.size < 1 or self.k.size < 2 or self.Mh.size < 1:
            raise ValueError(
                f"Expected len(zs)>=1, len(ks)>=2, len(Mh)>=1; got "
                f"({self.z.size}, {self.k.size}, {self.Mh.size})."
            )
        if np.any(~np.isfinite(self.z)) or np.any(self.z < 0.0):
            raise ValueError("zs must be finite and >= 0.")
        if self.z.size >= 2 and np.any(np.diff(self.z) <= 0.0):
            raise ValueError("zs must be strictly increasing.")
        if np.any(~np.isfinite(self.k)) or np.any(self.k <= 0.0):
            raise ValueError("ks must be finite and strictly positive.")
        if np.any(np.diff(self.k) <= 0.0):
            raise ValueError("ks must be strictly increasing.")
        if np.any(~np.isfinite(self.Mh)) or np.any(self.Mh <= 0.0):
            raise ValueError("Mh must be finite and strictly positive.")

        self.log10Mh = np.log10(self.Mh)
        if not isinstance(use_little_h, bool):
            raise TypeError(
                f"use_little_h must be a bool (True or False), got {use_little_h!r}."
            )
        self.use_little_h = use_little_h
        self.c = _SPEED_OF_LIGHT_KM_S
        self.preset = preset
        self.astropy_cosmo = astropy_cosmo
        self.hmf_delta_h = float(hmf_delta_h)
        self.hmf_delta_wrt = str(hmf_delta_wrt)
        self.hmf_use_cb = bool(hmf_use_cb)

        # Resolve cosmological parameter dictionary
        if preset is not None:
            if preset not in COSMOLOGY_PRESETS:
                raise ValueError(
                    f"Unknown cosmology preset {preset!r}. "
                    f"Available presets: {sorted(COSMOLOGY_PRESETS)}."
                )
            p = dict(COSMOLOGY_PRESETS[preset])
            p["neutrino_hierarchy"] = "degenerate"
            if mnu is not None:
                mnu_val = float(mnu)
                if not math.isfinite(mnu_val) or mnu_val < 0.0:
                    raise ValueError(f"mnu must be finite and >= 0, got {mnu}.")
                p["mnu"] = mnu_val
                p["n_massive_neutrinos"] = (
                    int(n_massive_neutrinos)
                    if n_massive_neutrinos is not None
                    else (0 if mnu_val == 0.0 else 1)
                )
            elif n_massive_neutrinos is not None:
                p["n_massive_neutrinos"] = int(n_massive_neutrinos)
            default_s8 = float(p["sigma8"])
            default_ns = float(p["ns"])
            source_astropy_om0: float | None = None
        else:
            if astropy_cosmo is None:
                from astropy.cosmology import Planck18

                astro = Planck18
            else:
                astro = astropy_cosmo
            p = _extract_params_from_astropy(
                astro,
                mnu_override=mnu,
                n_massive_override=n_massive_neutrinos,
            )
            default_s8 = 0.8102
            default_ns = 0.9665
            source_astropy_om0 = float(astro.Om0)

        # Validate scalar primordial / neutrino parameters
        ns_val = float(default_ns if ns is None else ns)
        if not math.isfinite(ns_val):
            raise ValueError(f"ns must be finite, got {ns}.")
        self.ns = ns_val

        if As is not None:
            as_val = float(As)
            if not math.isfinite(as_val) or as_val <= 0.0:
                raise ValueError(f"As must be finite and strictly positive, got {As}.")
            self._input_As: float | None = as_val
            self._target_sigma8: float | None = None
        else:
            s8_val = float(default_s8 if sigma8 is None else sigma8)
            if not math.isfinite(s8_val) or s8_val <= 0.0:
                raise ValueError(
                    f"sigma8 must be finite and strictly positive, got {sigma8}."
                )
            self._input_As = None
            self._target_sigma8 = s8_val

        # Shared (mnu, n_massive_neutrinos) invariant validation for all code paths
        mnu_final = float(p["mnu"])
        n_mass_final = int(p["n_massive_neutrinos"])
        if not math.isfinite(mnu_final) or mnu_final < 0.0:
            raise ValueError(f"mnu must be finite and >= 0, got {mnu_final}.")
        if mnu_final == 0.0 and n_mass_final != 0:
            raise ValueError(
                f"n_massive_neutrinos must be 0 when mnu == 0, got {n_mass_final}."
            )
        if mnu_final > 0.0 and n_mass_final <= 0:
            raise ValueError(
                f"n_massive_neutrinos must be >= 1 when mnu > 0, got {n_mass_final}."
            )

        self._cosmo_params = p
        self.H0 = float(p["H0"])
        self.h = self.H0 / 100.0
        self.Ok0: float = float(p["Ok0"])
        self.mnu = mnu_final
        self.n_massive_neutrinos = n_mass_final

        if hmf_grid is not None:
            hmf_arr = np.asarray(hmf_grid, dtype=np.float64)
            exp_shape = (self.Mh.size, self.z.size)
            if hmf_arr.shape != exp_shape:
                raise ValueError(
                    f"Custom hmf_grid expected shape {exp_shape}, got {hmf_arr.shape}."
                )
            self._custom_hmf_grid: np.ndarray | None = hmf_arr
        else:
            self._custom_hmf_grid = None

        if not isinstance(compute_pk_nl, bool):
            raise TypeError(
                f"compute_pk_nl must be a bool (True or False), got {compute_pk_nl!r}."
            )
        valid_hf = camb.nonlinear.halofit_version_names
        if not isinstance(halofit_version, str) or halofit_version not in valid_hf:
            raise ValueError(
                f"Unknown halofit_version {halofit_version!r}. "
                f"Available versions: {sorted(valid_hf)}."
            )
        self.halofit_version: str = halofit_version
        self.pk_nl_grid: np.ndarray | None = None

        self._load_camb(camb_kmax=camb_kmax)
        if compute_pk_nl:
            self.compute_pk_nl(halofit_version=halofit_version)

        if self.use_little_h:
            from .grid import _warn_little_h_basis

            _warn_little_h_basis(stacklevel=3)

        if self.mnu > 0.0:
            astropy_note = (
                f" Note that Astropy's cosmo.Om0={source_astropy_om0:.5f} "
                f"excludes Onu0={self.Onu0:.5f}."
                if source_astropy_om0 is not None
                else ""
            )
            warnings.warn(
                f"Massive neutrinos active (sum m_nu={self.mnu:.4f} eV, "
                f"n_massive={self.n_massive_neutrinos}): Cosmology defines "
                f"Om0={self.Om0:.5f} and Om_z as TOTAL matter (CDM + baryons + "
                f"massive neutrinos) and pk_grid as total-matter P_mm(k, z) "
                f"(for lensing/magnification).{astropy_note} "
                f"CDM+baryon quantities are stored in Ocb0={self.Ocb0:.5f}, "
                f"Ocb_z, mean_cb_density0, and pk_cb_grid (P_cb(k, z)): "
                f"HMF, sigma(R), peak height nu, dlnpk_dlnk, and pure-JAX "
                f"galCIB.halo Tinker+2010 halo bias b_h are defined with "
                f"respect to CDM+baryons (b_cb w.r.t. P_cb, per Castorina+2014 "
                f"/ Costanzi+2013; galCIB.powerspectra pairs b_cb with "
                f"pk_cb_grid for CDM+baryon tracers and uses total-matter "
                f"pk_grid / pk_nl_grid for lensing/magnification tracers).",
                UserWarning,
                stacklevel=2,
            )

        self._generate_mesh_grid()
        self.log10Mh_grid = np.log10(self.Mh_grid)
        self.geom_factor = np.divide(
            self.dchi_dz,
            self.chi * self.chi,
            out=np.full_like(self.chi, np.inf, dtype=np.float64),
            where=self.chi != 0.0,
        )

    def _generate_mesh_grid(self, use_mesh_grid: bool = True) -> None:
        """Build 3D ``(k, Mh, z)`` coordinate meshgrids on the Cosmology instance."""
        self.k_grid, self.Mh_grid, self.z_grid = np.meshgrid(
            self.k, self.Mh, self.z, indexing="ij"
        )

    def _load_camb(self, *, camb_kmax: float | None = None) -> None:
        """Run CAMB background + linear power spectra and compute pure-JAX HMF."""
        p = self._cosmo_params
        h2 = self.h * self.h
        ombh2 = p["Ob0"] * h2
        omch2 = p["Odm0"] * h2

        # Convert user k grid to physical Mpc^-1 for CAMB
        k_phys = self.k * self.h if self.use_little_h else self.k
        kmax_eff = (
            max(float(k_phys.max()) * 1.25, 20.0)
            if camb_kmax is None
            else float(camb_kmax)
        )
        if not math.isfinite(kmax_eff) or kmax_eff <= 0.0:
            raise ValueError(f"camb_kmax must be finite and positive, got {camb_kmax}.")
        extrap_kmax = max(1.0e4, float(k_phys.max()) * 2.0)

        # Build CAMB transfer redshift list (always includes z=0, >=2 pts so
        # get_matter_power_interpolator always returns a 2D RectBivariateSpline
        # supporting exact analytic dy=1 differentiation, <=100 pts, descending).
        z_unique = np.unique(np.concatenate(([0.0], self.z)))
        if z_unique.size == 1:
            z_unique = np.array([0.0, 0.01], dtype=np.float64)
        if z_unique.size <= _CAMB_MAX_DIRECT_REDSHIFTS:
            z_camb = np.sort(z_unique)[::-1]
        else:
            z_camb = np.linspace(
                float(z_unique.max()), 0.0, _CAMB_MAX_DIRECT_REDSHIFTS
            )

        As_init = 2.0e-9 if self._input_As is None else self._input_As
        camb_kwargs: dict[str, Any] = {
            "H0": self.H0,
            "ombh2": ombh2,
            "omch2": omch2,
            "omk": p["Ok0"],
            "mnu": self.mnu,
            "num_massive_neutrinos": self.n_massive_neutrinos,
            "nnu": p["Neff"],
            "TCMB": p["Tcmb0"],
            "ns": self.ns,
            "As": As_init,
            "WantTransfer": True,
            "WantCls": False,
        }
        if self.mnu > 0.0:
            camb_kwargs["neutrino_hierarchy"] = p.get("neutrino_hierarchy", "degenerate")
        if p["w0"] != -1.0 or p["wa"] != 0.0:
            camb_kwargs["w"] = p["w0"]
            camb_kwargs["wa"] = p["wa"]
            camb_kwargs["dark_energy_model"] = "ppf"

        pars = camb.set_params(**camb_kwargs)
        pars.set_matter_power(
            redshifts=[float(zi) for zi in z_camb],
            kmax=kmax_eff,
            silent=True,
        )
        results = camb.get_results(pars)
        self.camb_params = pars
        self.camb_results = results

        # Linear P(k, z) is strictly proportional to A_s -> single CAMB pass!
        s8_raw = float(results.get_sigma8_0())
        if self._target_sigma8 is not None:
            scale = (self._target_sigma8 / s8_raw) ** 2
            self.sigma8 = float(self._target_sigma8)
            self.As = float(As_init * scale)
        else:
            scale = 1.0
            self.sigma8 = s8_raw
            self.As = float(As_init)
        self.camb_pk_scale = float(scale)

        # Background quantities directly from CAMB
        self.Hz = np.asarray(
            [results.hubble_parameter(float(zi)) for zi in self.z], dtype=np.float64
        )
        chi_phys = np.asarray(
            [results.comoving_radial_distance(float(zi)) for zi in self.z],
            dtype=np.float64,
        )
        self.chi = chi_phys * self.h if self.use_little_h else chi_phys
        dchi_dz_phys = self.c / self.Hz
        self.dchi_dz = dchi_dz_phys * self.h if self.use_little_h else dchi_dz_phys

        derived = results.get_derived_params()
        self.z_star: float = float(derived["zstar"])
        chi_star_phys = float(results.comoving_radial_distance(self.z_star))
        self.chi_star: float = (
            chi_star_phys * self.h if self.use_little_h else chi_star_phys
        )

        self.Ob_z = np.asarray(
            [results.get_Omega("baryon", float(zi)) for zi in self.z], dtype=np.float64
        )
        Oc_z = np.asarray(
            [results.get_Omega("cdm", float(zi)) for zi in self.z], dtype=np.float64
        )
        self.Onu_z = np.asarray(
            [results.get_Omega("nu", float(zi)) for zi in self.z], dtype=np.float64
        )
        self.Ocb_z = self.Ob_z + Oc_z
        self.Om_z = self.Ocb_z + self.Onu_z

        Ob0_camb = float(results.get_Omega("baryon", 0.0))
        Oc0_camb = float(results.get_Omega("cdm", 0.0))
        self.Ocb0 = Ob0_camb + Oc0_camb
        self.Onu0 = float(results.get_Omega("nu", 0.0))
        self.Om0 = self.Ocb0 + self.Onu0
        self.Ode0 = float(results.get_Omega("de", 0.0))

        # Physical densities in Msun / Mpc^3
        self.rho_crit = _RHO_CRIT_100_MSUN_MPC3 * (self.Hz / 100.0) ** 2
        rho_crit0 = _RHO_CRIT_100_MSUN_MPC3 * (self.h * self.h)
        self.mean_density0 = self.Om0 * rho_crit0
        self.mean_cb_density0 = self.Ocb0 * rho_crit0

        # Power-spectrum interpolators in physical Mpc units
        pk_mm_interp = results.get_matter_power_interpolator(
            nonlinear=False,
            hubble_units=False,
            k_hunit=False,
            var1="delta_tot",
            var2="delta_tot",
            extrap_kmax=extrap_kmax,
            return_z_k=False,
        )
        if self.mnu > 0.0:
            pk_cb_interp = results.get_matter_power_interpolator(
                nonlinear=False,
                hubble_units=False,
                k_hunit=False,
                var1="delta_nonu",
                var2="delta_nonu",
                extrap_kmax=extrap_kmax,
                return_z_k=False,
            )
        else:
            pk_cb_interp = pk_mm_interp

        pk_mm_phys = _eval_pk_with_low_k_extrap(
            pk_mm_interp, self.z, k_phys, scale, self.ns
        )
        if self.mnu > 0.0:
            pk_cb_phys = _eval_pk_with_low_k_extrap(
                pk_cb_interp, self.z, k_phys, scale, self.ns
            )
        else:
            pk_cb_phys = pk_mm_phys.copy()

        # Exact 2D d ln P_cb(k, z) / d ln k via CAMB RectBivariateSpline's
        # analytic dy=1 derivative w.r.t. ln(k) (independent of user Nk
        # resolution, zero BAO spline aliasing, and machine-precision h-invariant).
        # Below CAMB's kmin (~5e-5 Mpc^-1), match the primordial P(k) ~ k^ns tail.
        kmin_cb = float(pk_cb_interp.kmin)
        k_eval_cb = np.maximum(k_phys, kmin_cb)
        dlnpk = np.atleast_2d(
            pk_cb_interp(self.z, np.log(k_eval_cb), dy=1, grid=True)
        ).astype(np.float64).T
        low_k_mask = k_phys < kmin_cb
        if np.any(low_k_mask):
            dlnpk[low_k_mask, :] = self.ns
        self.dlnpk_dlnk = dlnpk

        # Convert P(k, z) to requested unit convention
        if self.use_little_h:
            h3 = self.h**3
            self.pk_grid = pk_mm_phys * h3
            self.pk_cb_grid = pk_cb_phys * h3
        else:
            self.pk_grid = pk_mm_phys
            self.pk_cb_grid = pk_cb_phys

        # Halo mass function: use custom override or pure-JAX Tinker+2008 on
        # a high-k converged internal grid so low masses (down to 1e7 Msun)
        # are unaffected by user k_max truncation.
        if self._custom_hmf_grid is not None:
            self.hmf_grid = self._custom_hmf_grid.copy()
        else:
            self.hmf_grid = self._compute_hmf_grid(
                pk_mm_interp=pk_mm_interp,
                pk_cb_interp=pk_cb_interp,
                k_phys=k_phys,
                scale=scale,
            )

    def _compute_hmf_grid(
        self,
        *,
        pk_mm_interp: Any,
        pk_cb_interp: Any,
        k_phys: np.ndarray,
        scale: float,
    ) -> np.ndarray:
        """Compute converged Tinker+2008 HMF via pure-JAX ``tinker08_hmf``."""
        from ..halo.structure import tinker08_hmf
        from ..numerics.config import enable_x64
        from .grid import CosmologyGrid

        enable_x64()
        k_hmf = np.geomspace(
            min(float(k_phys[0]), 1.0e-4),
            max(float(k_phys[-1]), 1.0e3),
            601,
        )
        mh_phys = self.Mh / self.h if self.use_little_h else self.Mh

        # CosmologyGrid requires Nz >= 2 and NMh >= 2; pad safely inside CAMB's
        # evaluated [0, z_max] range when length == 1, and supply dummy w_z /
        # w_log10Mh (tinker08_hmf only integrates along w_lnk) so unsorted Mh
        # arrays remain supported.
        pad_z = self.z.size == 1
        pad_m = mh_phys.size == 1
        if pad_z:
            z0 = float(self.z[0])
            if z0 > 0.0:
                z_eval = np.array([0.0, z0], dtype=np.float64)
                z_keep_idx = 1
            else:
                z_eval = np.array([0.0, 0.01], dtype=np.float64)
                z_keep_idx = 0
        else:
            z_eval = self.z
            z_keep_idx = 0
        mh_eval = np.array([mh_phys[0], mh_phys[0] * 10.0]) if pad_m else mh_phys
        if pad_z:
            Hz_eval = np.array([self.Hz[0], self.Hz[0]])
            chi_eval = np.array([max(self.chi[0], 1.0), max(self.chi[0], 1.0) + 1.0])
            Ob_eval = np.array([self.Ob_z[0], self.Ob_z[0]])
            Om_eval = np.array([self.Om_z[0], self.Om_z[0]])
            Ocb_eval = np.array([self.Ocb_z[0], self.Ocb_z[0]])
            Onu_eval = np.array([self.Onu_z[0], self.Onu_z[0]])
            rho_eval = np.array([self.rho_crit[0], self.rho_crit[0]])
        else:
            Hz_eval = self.Hz
            # CosmologyGrid validates chi > 0; replace z=0 chi=0 safely for HMF-only grid
            chi_eval = np.where(self.chi > 0.0, self.chi, 1.0)
            Ob_eval = self.Ob_z
            Om_eval = self.Om_z
            Ocb_eval = self.Ocb_z
            Onu_eval = self.Onu_z
            rho_eval = self.rho_crit

        pk_mm_h = _eval_pk_with_low_k_extrap(
            pk_mm_interp, z_eval, k_hmf, scale, self.ns
        )
        pk_cb_h = (
            _eval_pk_with_low_k_extrap(pk_cb_interp, z_eval, k_hmf, scale, self.ns)
            if self.mnu > 0.0
            else pk_mm_h
        )

        hmf_grid_obj = CosmologyGrid.from_arrays(
            z=z_eval,
            k=k_hmf,
            Mh=mh_eval,
            chi=chi_eval,
            Hz=Hz_eval,
            H0=self.H0,
            Om0=self.Om0,
            Ode0=self.Ode0,
            Ob_z=Ob_eval,
            Om_z=Om_eval,
            Ocb0=self.Ocb0,
            Onu0=self.Onu0,
            Ocb_z=Ocb_eval,
            Onu_z=Onu_eval,
            rho_crit=rho_eval,
            mean_density0=self.mean_density0,
            mean_cb_density0=self.mean_cb_density0,
            pk_grid=pk_mm_h,
            pk_cb_grid=pk_cb_h,
            dlnpk_dlnk=np.zeros_like(pk_cb_h),
            hmf_grid=np.zeros((mh_eval.size, z_eval.size)),
            w_log10Mh=np.ones(mh_eval.size, dtype=np.float64),
            w_z=np.ones(z_eval.size, dtype=np.float64),
            mnu=self.mnu,
            use_little_h=False,
        )
        hmf_phys = np.asarray(
            tinker08_hmf(
                hmf_grid_obj,
                delta_h=self.hmf_delta_h,
                delta_wrt=self.hmf_delta_wrt,
                use_cb=self.hmf_use_cb,
            ),
            dtype=np.float64,
        )
        if pad_m:
            hmf_phys = hmf_phys[:1, :]
        if pad_z:
            hmf_phys = hmf_phys[:, z_keep_idx : z_keep_idx + 1]

        if self.use_little_h:
            return hmf_phys / (self.h**3)
        return hmf_phys

    def compute_pk_nl(
        self,
        *,
        halofit_version: str | None = None,
    ) -> np.ndarray:
        """Compute nonlinear total-matter ``P_mm^nl(k, z)`` via CAMB Halofit/HMCode.

        Clones ``self.camb_params`` and runs a fresh ``camb.get_results`` call
        with exact ``self.As`` so ``self.camb_params`` and ``self.camb_results``
        (linear unscaled reference) remain completely unmodified.

        Args:
            halofit_version: Optional override for CAMB nonlinear prescription
                name (defaults to ``self.halofit_version``).

        Returns:
            2D ``float64`` array ``P_mm^nl(k, z)`` of shape ``(Nk, Nz)`` in
            ``cMpc^3`` (``use_little_h=False``) or ``(cMpc / h)^3``
            (``use_little_h=True``).

        Raises:
            ValueError: If ``halofit_version`` is not a recognized CAMB name.
        """
        version = self.halofit_version if halofit_version is None else halofit_version
        valid_hf = camb.nonlinear.halofit_version_names
        if not isinstance(version, str) or version not in valid_hf:
            raise ValueError(
                f"Unknown halofit_version {version!r}. "
                f"Available versions: {sorted(valid_hf)}."
            )

        k_phys = self.k * self.h if self.use_little_h else self.k
        extrap_kmax = max(1.0e4, float(k_phys.max()) * 2.0)

        pars_nl = self.camb_params.copy()
        pars_nl.InitPower.set_params(As=self.As, ns=self.ns)
        pars_nl.NonLinear = camb.model.NonLinear_pk
        pars_nl.NonLinearModel.set_params(halofit_version=version)
        results_nl = camb.get_results(pars_nl)

        pk_nl_interp = results_nl.get_matter_power_interpolator(
            nonlinear=True,
            hubble_units=False,
            k_hunit=False,
            var1="delta_tot",
            var2="delta_tot",
            extrap_kmax=extrap_kmax,
            return_z_k=False,
        )
        pk_nl_phys = _eval_pk_with_low_k_extrap(
            pk_nl_interp, self.z, k_phys, 1.0, self.ns
        )
        if self.use_little_h:
            self.pk_nl_grid = pk_nl_phys * (self.h**3)
        else:
            self.pk_nl_grid = pk_nl_phys
        self.halofit_version = version
        return self.pk_nl_grid

    def get_pk_grid(self) -> np.ndarray:
        """Return the precomputed total-matter ``P_mm(k, z)`` grid."""
        return self.pk_grid

    def get_pk_nl_grid(self) -> np.ndarray | None:
        """Return the precomputed nonlinear total-matter ``P_mm^nl(k, z)`` grid, or ``None``."""
        return self.pk_nl_grid

    def get_pk_cb_grid(self) -> np.ndarray:
        """Return the precomputed CDM+baryon ``P_cb(k, z)`` grid."""
        return self.pk_cb_grid

    def get_hmf_grid(self) -> np.ndarray:
        """Return the precomputed ``HMF(Mh, z)`` grid."""
        return self.hmf_grid

    def get_k_range(self, use_little_h: bool) -> np.ndarray:
        """Return ``k`` converted from ``self.use_little_h`` to requested convention."""
        if use_little_h == self.use_little_h:
            return self.k
        if use_little_h:
            return self.k / self.h
        return self.k * self.h

    def get_Mh_range(self, use_little_h: bool) -> np.ndarray:
        """Return ``Mh`` converted from ``self.use_little_h`` to requested convention."""
        if use_little_h == self.use_little_h:
            return self.Mh
        if use_little_h:
            return self.Mh * self.h
        return self.Mh / self.h

    def to_jax_grid(self) -> Any:
        """Convert this fixed-cosmology object into an immutable JAX :class:`CosmologyGrid`.

        Note: :class:`CosmologyGrid` requires strictly positive ``chi`` (i.e. ``z > 0``)
        and at least 2 grid points along each axis (``Nz, Nk, NMh >= 2``).
        """
        from .grid import CosmologyGrid

        return CosmologyGrid.from_cosmology(self)

    def save_grids(self, filename: str) -> None:
        """Save precomputed ``(pk, pk_cb, dlnpk_dlnk, hmf, z, k, Mh)`` (and optional ``pk_nl``) grids to an ``.npz`` archive."""
        payload: dict[str, Any] = {
            "pk": self.pk_grid,
            "pk_cb": self.pk_cb_grid,
            "dlnpk_dlnk": self.dlnpk_dlnk,
            "z": self.z,
            "k": self.k,
            "hmf": self.hmf_grid,
            "Mh": self.Mh,
        }
        if self.pk_nl_grid is not None:
            payload["pk_nl"] = self.pk_nl_grid
            payload["halofit_version"] = np.asarray(self.halofit_version)
        np.savez(filename, **payload)

    @classmethod
    def load_grids(cls, filename: str) -> "Cosmology":
        """Load saved ``(pk, pk_cb, dlnpk_dlnk, hmf, z, k, Mh)`` (and optional ``pk_nl``) arrays from an ``.npz`` archive.

        Returns a lightweight partial instance holding only the saved grid arrays
        (not background quantities such as ``chi`` or ``Hz``; ``to_jax_grid()``
        is not supported on loaded shells).
        """
        with np.load(filename) as data:
            instance = cls.__new__(cls)
            instance.pk_grid = data["pk"].copy()
            instance.pk_cb_grid = (
                data["pk_cb"].copy() if "pk_cb" in data else data["pk"].copy()
            )
            if "dlnpk_dlnk" in data:
                instance.dlnpk_dlnk = data["dlnpk_dlnk"].copy()
            instance.pk_nl_grid = (
                data["pk_nl"].copy() if "pk_nl" in data else None
            )
            instance.halofit_version = (
                str(data["halofit_version"]) if "halofit_version" in data else "mead2020"
            )
            instance.z = data["z"].copy()
            instance.k = data["k"].copy()
            instance.hmf_grid = data["hmf"].copy()
            instance.hmf = instance.hmf_grid
            instance.Mh = data["Mh"].copy()
        return instance