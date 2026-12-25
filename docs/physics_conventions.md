# Physics & Conventions

This page summarizes the canonical defaults enforced throughout pure-JAX `galCIB`. For full provenance against pre-JAX code, `DopplerCIB` (`5ebdf04`), and literature derivations, see the [Legacy Physics Ledger](LEGACY_PHYSICS_LEDGER.md).

---

## 1. Units, Coordinates & Massive-Neutrino Contract

`galCIB` enforces a centralized contract accessed via `CosmologyGrid` properties and methods (`Mh_msun`, `chi_mpc`, `rho_crit_grid`, `rho_crit_comoving_grid`, `H0_over_c_grid`, `Ez`, `matter_density0_grid`, `matter_pk_grid`, `matter_omega_z`, `baryon_fraction`):

- **No little-$h$ by default (`use_little_h=False`):** Lengths are in $\mathrm{cMpc}$, wavenumbers in $\mathrm{cMpc}^{-1}$, and halo masses in $M_\odot$. Opting into `use_little_h=True` emits a `UserWarning` reminding callers that built-in defaults are in physical $M_\odot$/$\mathrm{cMpc}$ and custom parameters/functions must match the little-$h$ basis.
- **Comoving space everywhere:** $\chi(z)$, $d\chi/dz$, $k$, $R_L$, $R_\Delta$, $r_s$, $P(k, z)$, $\mathrm{HMF}$, $\bar{n}_g(z)$, $dj_\nu/d\log_{10}M_h$, $\bar{j}_\nu(z)$, and $\mathrm{SFRD}(z)$ are comoving. Non-comoving quantities (proper $\rho_{\rm crit}(z)$ and observed-frame SED flux $S_{\rm eff}$) are isolated explicitly:
  $$\frac{dj_\nu}{d\log_{10}M_h} = \chi^2(z)(1 + z)\,S_{\rm eff}(\nu_{\rm obs}, z)\,L_{\rm IR}(M_h, z), \qquad L_{\rm IR} = \frac{\mathrm{SFR}}{K_C}$$
  (with $\langle N_{\rm cen}^{\rm IR}\rangle$ weighting the central term).
- **Massive neutrinos active by default:** The default cosmology is Astropy `Planck18` via direct CAMB ($\sum m_\nu = 0.06\,\mathrm{eV}$, total matter $\Omega_{m,0} \approx 0.31107$, CDM+baryons $\Omega_{cb,0} = 0.30966$, $\Omega_{\nu,0} \approx 0.00141$, $\sigma_8 = 0.8102$, $n_s = 0.9665$). Use `preset="planck18_massless"` for legacy massless-neutrino regression checks.
  - **CDM+baryons (`use_cb=True`, Castorina+2014):** Halo collapse ($R_L$, $\sigma(R)$, $\nu$, Tinker+2008 HMF, Tinker+2010 $b_{cb}$, DK15 slope $d\ln P_{cb}/d\ln k$) and baryonic accretion ($f_b = \Omega_b / \Omega_{cb}$).
  - **Total matter:** Always for background expansion $E(z) = H(z)/H_0$; `use_cb=False` for gravitational lensing/magnification tracers ($W_\mu$, $W_\kappa$, $P_{mm}^{\rm nl}$).

---

## 2. Halo Structure, Profiles & Mass Definitions (`galCIB.halo`)

- **Default `halo_convention="canonical"`:** Evaluates Diemer & Kravtsov (2015) concentrations using **Lagrangian** peak height $\nu(R_L, z) = \delta_c / \sigma(R_L, z)$ and **comoving** radii $R_\Delta = (1 + z) R_{\Delta,\mathrm{phys}}$. Legacy parity requires explicit `halo_convention="legacy_dopplercib"` (emits a `UserWarning`).
- **Harmonized `mass_def="200m"`:** `compute_halo_structure` and `HaloModel` default to `mass_def="200m"` so $R_\Delta$, $c_\Delta$, $r_s$, Tinker+2008 HMF, and Tinker+2010 bias all share the same overdensity definition.
- **Exact differentiable mass-definition converter (`galCIB.halo.mass_defs`):** Converts NFW concentrations and halo masses between any `"<N>m"`, `"<N>c"`, and `"vir"` (Bryan & Norman 1998 flat-$\Lambda$CDM $\Delta_{\rm vir,c}(z)$) using Hu & Kravtsov (2003, Appendix C) with a custom implicit-function-theorem JVP rule.
- **Satellite radial profiles:**
  - `u_nfw`: Three-branch cancellation-free Fourier transform with Rocher+2023 §7.5 fixed-$r_{\rm vir}$ rescaling ($c_{\rm eff} = \lambda_{\rm NFW}\,c$; legacy `truncation_convention="legacy_fixed_c"` available).
  - `u_exp`: Rocher+2023 Eq. 7.7 / Fig. 16 1D radial shell distribution $\arctan(x)/x$ (legacy 3D density $(1+x^2)^{-2}$ via `exp_convention="legacy_density3d"`).
  - `u_mixed`: DESI ELG mixed exponential + NFW profile with smooth derivatives at $f_{\rm exp} \in \{0, 1\}$.

---

## 3. Galaxy HOD & CIB Physics (`galCIB.physics`)

- **Galaxy HODs (`galCIB.physics.galaxy`):** `DESI-ELG` (mHMQ central + conditional ELG satellite, `strict_conformity=True` by default), `GHOD`, and `Zheng05` (`strict_conformity=True` by default, Yan+2023 Eq. 2.11 natural-log `erfc` central scatter). Satellite occupations are evaluated in $\log_{10}M$ space with double-`jnp.where` guards and require $\alpha_{\rm sat} \ge 0$ by default (`allow_negative_alpha=True` opt-in for legacy parity). Survey angular density normalization ($dn/(dz\,d\mathrm{deg}^2)$) is decoupled from the pure-theory `HODObject`.
- **CIB SFR, SED & Emissivity (`galCIB.physics.cib`):** Fakhouri+2010 baryon accretion rate evaluated on `grid.Mh_msun`, `grid.baryon_fraction(use_cb=True)`, and `grid.Ez`; `eta_m21` and `eta_y23` SFR efficiency models with Tinker & Wetzel (2010) subhalo mass function; analytical Y23 SED integrated at runtime in the **observed frame** over exact composite-Simpson bandpass weights (`load_planck_bandpasses`), and pre-filtered tabulated M21 SED loaded via `load_m21_planck_sed`.

---

## 4. 3D Power Spectra (`galCIB.powerspectra.pk3d`)

- **Transition smoothing & low-$k$ damping:** Defaults to `DEFAULT_HMALPHA = 0.7` (Yan+2023 / HMCode) together with **Mead+2021 §4.3 low-$k$ 1-halo damping** (`one_halo_damping=True`):
  $$P_{1\mathrm{h}}^{\rm damped}(k, z) = \frac{(k / k_*(z))^4}{1 + (k / k_*(z))^4}\,P_{1\mathrm{h}}(k, z), \qquad k_*(z) = 0.05618\,\sigma_{8,\mathrm{cb}}(z)^{-1.013}\,h\,\mathrm{cMpc}^{-1}.$$
  Note that Yan et al. (2023) did not include this low-$k$ damping term. Pass `hmalpha=1.0, one_halo_damping=False` for plain undamped $P_{1\mathrm{h}} + P_{2\mathrm{h}}$.
- **1-halo pairing rules:**
  - Discrete auto-spectra ($g\times g$, $\nu\times\nu'$) exclude central–central self-pairs. Passing two discrete tracers of the same class with `is_auto=None` raises `ValueError` (prefer a single multi-channel `CIBTracer` with `tracer_b=None` for $\nu\times\nu'$).
  - Distinct discrete × discrete cross-spectra ($g\times I$) default to **Option B (`include_cross_cen_cen=False`)**: exclude the $k$-independent central–central zero-lag term (central overlap is absorbed into the free cross shot noise $S^{g\nu}$; satellite overlap remains in the profile-weighted $s\text{–}s$ term). Pass `include_cross_cen_cen=True` for `DopplerCIB` Eq. A13 parity.
  - Continuous-profile tracers (halo-model matter, future tSZ/kSZ) have no central/satellite split.
- **Massive-$\nu$ 2-halo & `halofit` pairing:**
  - `(use_cb=True, True)` $\to P_{cb}^{\rm lin}$
  - `(use_cb=False, False)` $\to P_{mm}^{\rm lin}$ (or $P_{mm}^{\rm nl}$ for `halofit × halofit`)
  - `(use_cb=True, False)` $\to \sqrt{P_{cb}^{\rm lin}\,P_{mm}^{\rm lin}}$ under `matter_model="halo_model"`
  - `discrete × halofit` (Option `ii-clean`) $\to b_{\rm eff}^X \sqrt{P_{cb}^{\rm lin} / P_{mm}^{\rm lin}}\,P_{mm}^{\rm nl}$ with $P_{1\mathrm{h}} = 0$ (valid on linear/quasi-linear scales; use `matter_model="halo_model"` for full 1h+2h $C_{I\kappa}$/$C_{g\kappa}$).

---

## 5. Limber Projection & Color Corrections (`galCIB.powerspectra.cl`)

- **Extended Limber wavenumber:** Defaults to $k = (\ell + 0.5)/\chi(z)$ (`limber_offset=0.5`); pass `limber_offset=0.0` for `DopplerCIB` parity.
- **CIB color corrections:** `CIBTracer(..., color_correction=None)` is opt-in so non-Planck bands are never shifted unexpectedly. Passing `color_correction="planck"` applies Planck HFI factors ($\nu I_\nu = \mathrm{const}$). Following Maniyar+2021 (p. 9), color corrections are applied **after** adding shot noise by default (`color_correct_shot_noise=True`); pass `False` for `DopplerCIB` best-fit table comparisons.
