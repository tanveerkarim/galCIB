# Legacy Physics Ledger (`galCIB` ↔ `DopplerCIB`)

This ledger records every known physics discrepancy between the legacy NumPy implementation (`src/galCIB/satprofile/`, `src/galCIB/galaxy/`, `src/galCIB/cib/`, inherited from `DopplerCIB`) and the canonical halo-model literature, together with exact source provenance, quantitative impact, and how to reproduce the legacy behavior when running regression parity checks.

Full symbolic and analytical derivations of the exponential profile Fourier transform variants, truncated NFW $\lambda_{\rm NFW}$ rescaling conventions, and overdensity like-for-like requirements are documented in [HALO_PROFILE_DERIVATIONS.tex](HALO_PROFILE_DERIVATIONS.tex).

![NFW and Mixed Halo Profiles in Real and Fourier Space](figures/halo_profiles_real_and_fourier.png)

---

## 1. Halo Structure & Profiles (`galCIB.halo` vs. legacy `SatProfile` / `DopplerCIB`)

**Status:** Canonical conventions are the default in `galCIB.halo` (`halo_convention="canonical"`). Legacy behavior remains reproducible via `compute_halo_structure(grid, halo_convention="legacy_dopplercib")` (which emits a `UserWarning` and also instructs `evaluate_profile` / `nfw_profile` / `exp_profile` / `mixed_profile` to use legacy `legacy_fixed_c` + `legacy_density3d` profile conventions). Legacy `src/galCIB/satprofile/` is left untouched during Phase 1 for head-to-head parity tests.

### 1.1 Provenance (Confirmed Directly in `DopplerCIB` and `rocher-2306.06319v3.pdf`)

Inspected directly in upstream `DopplerCIB` (git commit `5ebdf04`, *"colossus for hmf and bias, updated HOD for DESI ELG"*, `hmf_unfw_bias.py`) and in Rocher et al. (2023, `arXiv:2306.06319`):

| # | Quantity | Legacy `DopplerCIB` (`5ebdf04`) & `satprofile/` | Canonical Halo Model (`halo_convention="canonical"`) | Primary References |
|---|---|---|---|---|
| 1 | Peak height $\nu$ inside Diemer & Kravtsov (2015) $c_{200c}(\nu, n_k)$ | `hmf_unfw_bias.py:73-83, 282-306` (`nu_delta` → `nu_c` → `nu_to_c200c`) and `satprofile/utils.py:26, 98-108` evaluate $\nu = \delta_c / \sigma(R_{200c,\mathrm{phys}}, z)$ at the collapsed Eulerian radius $R_{200c,\mathrm{phys}}$. | Evaluates $\nu = \delta_c / \sigma(R_L, z)$ at the comoving **Lagrangian** radius $R_L = (3M/(4\pi\bar{\rho}_{m,0}))^{1/3}$ (`nu_def="lagrangian"`). | Diemer & Kravtsov (2015), *ApJ* 799, 108 ([arXiv:1407.4730](https://arxiv.org/abs/1407.4730), Eqs. 1, 9 & Table 3); Colossus `modelDiemer15fromM`; Asgari, Mead & Heymans (2023, [arXiv:2303.08752](https://arxiv.org/abs/2303.08752), §§3.1, 3.5). |
| 2 | Comoving vs. proper halo radius $R_{200c}$ / $r_s$ in $u(k r_s)$ | `hmf_unfw_bias.py:41-49, 307-332` and `satprofile/utils.py:80-96` compute **proper (physical)** $R_{200c,\mathrm{phys}} = (3M/(4\pi\cdot 200\,\rho_{\rm crit}(z)))^{1/3}$ and multiply $r_{s,\mathrm{phys}} = R_{200c,\mathrm{phys}}/c$ directly by **comoving** $k = (\ell + \delta_\ell)/\chi(z)$, omitting $(1+z)$. | Converts halo radius to **comoving** coordinates $R_{200c,\mathrm{com}} = (1 + z)\,R_{200c,\mathrm{phys}}$ (`comoving_radius=True`) so $q = k_{\rm com} r_{s,\mathrm{com}} = k_{\rm proper} r_{s,\mathrm{proper}}$. | Asgari, Mead & Heymans (2023, [arXiv:2303.08752](https://arxiv.org/abs/2303.08752), §3.5); Cooray & Sheth (2002, [astro-ph/0206508](https://arxiv.org/abs/astro-ph/0206508)). |
| 3 | `use_little_h=True` density units | `satprofile/utils.py:75, 93` divide $M_h$ (in $M_\odot/h$ when `use_little_h=True`) by physical $\rho$ (in $M_\odot/\mathrm{Mpc}^3$), causing $h$-invariance errors ($\nu$: `8.6%–23.4%`, $b_h$: `1.9%–61.6%` over $M \in [10^{10}, 10^{15}]\,M_\odot$, $z \in [0.01, 2.0]$). | `galCIB.halo` divides $\rho_{\rm crit}$ and $\bar{\rho}_{m,0}$ by $h^2$ when `grid.use_little_h=True`, restoring $\lesssim 2\times 10^{-15}$ $h$-invariance in both conventions. | `CosmologyGrid` unit contract (`GEMINI.md`). |
| 4 | Exponential satellite profile Fourier transform (`u_exp`) | `satprofile/default_models.py:44-56` assumes a **3D number density** $n(r) \propto e^{-r/(\tau r_s)}$, giving $u_{\rm exp}(x) = (1 + x^2)^{-2}$ (`exp_convention="legacy_density3d"`). | Implements Rocher+2023 Eq. (7.7) & Fig. 16 **1D radial shell distribution** $dN/dr \propto e^{-r/(\tau r_s)}$, giving $u_{\rm exp}(x) = \arctan(x) / x$ (`exp_convention="rocher1d"`). At $x = k\tau r_s = 1$, $u_B/u_A = \pi \approx 3.14\times$ (shifting $C_{gg}(\ell=1999)$ by `+5.0%` at the legacy e2e fit and `+11.4%` at Rocher Table 6 under canonical structure). | Rocher et al. (2023, [arXiv:2306.06319](https://arxiv.org/abs/2306.06319), §7.5 Eq. 7.7 & Fig. 16); [HALO_PROFILE_DERIVATIONS.tex](HALO_PROFILE_DERIVATIONS.tex) §2. |
| 5 | NFW $\lambda_{\rm NFW}$ truncation convention (`u_nfw`) | `satprofile/default_models.py:11-42` rescales $r_s \to r_s / \lambda_{\rm NFW}$ while holding $c_{\rm cut} = c$ fixed, moving the outer cutoff to $R_{\max}' = R_{200c}/\lambda_{\rm NFW}$ (`truncation_convention="legacy_fixed_c"`). At the legacy e2e fit $\lambda_{\rm NFW} = 0.0853$, this extends the halo to $11.7\,R_{200c}$. | Holds $R_{\max} = r_{\rm vir}$ fixed while setting $r_s \to r_s / \lambda_{\rm NFW}$ so $c_{\rm eff} = \lambda_{\rm NFW}\,c$ (`truncation_convention="fixed_rvir"`). Default mixed-profile parameters are Rocher+2023 Table 6 (`f_exp=0.58, tau_exp=6.14, lambda_NFW=0.67`). | Rocher et al. (2023, [arXiv:2306.06319](https://arxiv.org/abs/2306.06319), §7.5 p. 24 & Table 6); [HALO_PROFILE_DERIVATIONS.tex](HALO_PROFILE_DERIVATIONS.tex) §3. |
| 6 | Non-200 overdensity (`delta_h != 200`) & `200m` vs. `200c` harmonization | `satprofile/profile.py` computes $R_{\Delta c}$ at arbitrary $\Delta$ while pairing it with DK15 $c_{200c}$ (`r_s = R_Delta / c_200c`), biasing $r_s$ by `-37%` and $c$ by `+60%` at $M_{500c}=10^{14}\,M_\odot, z=0.5$. Additionally, `DopplerCIB` (`5ebdf04`) switched HMF/bias to `200m` while leaving $R$/$c$ on `200c`. | **Resolved (M5 Unit 3.1):** `galCIB.halo.mass_defs` implements exact differentiable Hu & Kravtsov (2003, ApJ 584, 702, Appendix C) NFW conversion (`200m ↔ 200c ↔ 500c ↔ vir`, BN98 Eq. 6 flat-$\Lambda$CDM). `compute_halo_structure(..., halo_convention="canonical")` defaults to harmonized `mass_def="200m"` (Option A, 1-step CCL-style: DK15 $c_{200c}(\nu(R_L)) \to c_{\rm mdef}$) and supports arbitrary `"<N>m"`, `"<N>c"`, and `"vir"` for `(R, c, r_s, b_h)`. *HMF note:* `grid.hmf_grid` defaults to `200m` and must be recomputed explicitly for non-`200m` `HaloModel` runs (`UserWarning` emitted). | Hu & Kravtsov (2003, App. C); Bryan & Norman (1998, Eq. 6); Diemer & Kravtsov (2015, Table 3); [HALO_PROFILE_DERIVATIONS.tex](HALO_PROFILE_DERIVATIONS.tex) §4. |

### 1.2 Quantitative Comparison (Concentration & $r_s$)

Evaluated on `colossus planck18` over $M \in [10^{10}, 10^{15}]\,M_\odot$, $z \in [0.01, 2.0]$, $k \in [10^{-4}, 50]\,\mathrm{Mpc}^{-1}$ (`Nk=500`):

- Legacy `c / Colossus(diemer15, original_params=True)` spans **`1.03×` to `3.11×`** (typically `~2.0×–3.1×` for galaxy and cluster masses; drops toward `~1.1×` only in the rare $M > 10^{14.5}\,M_\odot, z \ge 1.5$ corner; note legacy $\nu(R_{200c,\mathrm{phys}})$ also depends on $k_{\max}$).
  - $M = 10^{15}\,M_\odot, z = 0.01$: legacy `10.77` vs. Colossus `3.81` (`2.83×`).
  - $M = 3.16\times 10^{12}\,M_\odot, z = 1.0$: legacy `11.18` vs. Colossus `4.45` (`2.51×`, `original_params=True`; note `4.57` corresponds to Colossus `original_params=False`).
- Canonical `nu_def="lagrangian"` matches Colossus `diemer15(original_params=True)` to:
  - **`0.50%` median / `2.84%` max** using CAMB $P_{\rm lin}(k, z)$ and $d\ln P/d\ln k$ (residual dominated by CAMB BAO wiggles vs. Colossus's zero-baryon Eisenstein–Hu slope $n(k_R)$);
  - **`0.63%` max** when matching only the EH98 zero-baryon slope $n(k_R)$ (residual from CAMB vs. Colossus $\sigma(R_L)$);
  - **`< 10^{-15}`** when feeding both Colossus $\nu(R_L)$ and the EH98 zero-baryon slope $n(k_R)$ (exact formula parity).
- Combined with missing $(1+z)$, legacy $r_s$ at $z = 1, M \in [10^{12}, 10^{13}]\,M_\odot$ is **`4.8×–5.3×` too small** (`0.0120 Mpc` vs. `0.0579 Mpc` at $10^{12}\,M_\odot$).

### 1.3 Measured $C_\ell$ Impact (Zero Shot Noise, `test_end_to_end.py` Setup, `colossus planck18`)

Fractional change `(canonical_structure / legacy_dopplercib - 1) × 100%` holding profile functional forms fixed to legacy `SatProfile` (isolating items #1 & #2 above):

#### A. Pure NFW (`gal=nfw`, `cib=nfw` — `DopplerCIB` regime)

| Spectrum | $\ell=100$ | $\ell=300$ | $\ell=600$ | $\ell=1000$ | $\ell=1500$ | $\ell=1999$ |
|---|---:|---:|---:|---:|---:|---:|
| $C_{gg}$ | `-0.00%` | `-0.01%` | `-0.03%` | `-0.08%` | `-0.19%` | `-0.34%` |
| $C_{gI}$ 353 GHz | `-0.00%` | `-0.01%` | `-0.03%` | `-0.09%` | `-0.24%` | `-0.46%` |
| $C_{gI}$ 545 GHz | `-0.00%` | `-0.01%` | `-0.03%` | `-0.10%` | `-0.26%` | `-0.50%` |
| $C_{gI}$ 857 GHz | `-0.00%` | `-0.01%` | `-0.04%` | `-0.12%` | `-0.32%` | `-0.61%` |
| $C_{II}$ 353 GHz | `-0.00%` | `-0.00%` | `-0.01%` | `-0.05%` | `-0.13%` | `-0.28%` |
| $C_{II}$ 545 GHz | `-0.00%` | `-0.00%` | `-0.02%` | `-0.08%` | `-0.25%` | `-0.53%` |
| $C_{II}$ 857 GHz | `-0.00%` | `-0.01%` | `-0.05%` | `-0.23%` | `-0.70%` | `-1.40%` |

#### B. DESI ELG × Planck CIB (`gal=mixed ELG`, `cib=nfw`; legacy e2e fit `f_exp=0.317, tau_exp=5.22, lambda_NFW=0.0853`)

*Note:* The parameters `(0.317, 5.22, 0.0853)` are the legacy-convention end-to-end fit from `test/end2end/test_end_to_end.py:102` (not Rocher+2023 Table 6, which gives `f_exp=0.58, tau_exp=6.14, lambda_NFW=0.67`). Note also that Rocher+2023 Table 6 values were fitted in AbacusSummit using `r_98` / `r_25` proxy radii (§5.1) rather than DK15 $R_{200c}/c_{200c}$, so they serve as nominal canonical starting defaults rather than directly transferable priors; ELG profile parameters should be refitted under the canonical convention (`arctan(x)/x` + `fixed_rvir` + Lagrangian $\nu$ + comoving $R_{200c}$).

| Spectrum | Mode | $\ell=100$ | $\ell=300$ | $\ell=600$ | $\ell=1000$ | $\ell=1500$ | $\ell=1999$ |
|---|---|---:|---:|---:|---:|---:|---:|
| $C_{gg}$ | `nu=lagrangian` only | `-0.01%` | `-0.09%` | `-0.35%` | `-0.91%` | `-1.85%` | `-2.99%` |
| $C_{gg}$ | **canonical** (`lag` + `comoving`) | `-0.10%` | `-0.85%` | `-3.18%` | `-7.95%` | `-15.45%` | `-23.79%` |
| $C_{gI}$ 353 GHz | **canonical** | `-0.05%` | `-0.40%` | `-1.60%` | `-4.45%` | `-9.79%` | `-16.35%` |
| $C_{gI}$ 545 GHz | **canonical** | `-0.05%` | `-0.41%` | `-1.64%` | `-4.58%` | `-10.04%` | `-16.69%` |
| $C_{gI}$ 857 GHz | **canonical** | `-0.05%` | `-0.43%` | `-1.73%` | `-4.83%` | `-10.50%` | `-17.31%` |
| $C_{II}$ 353/545/857 | **canonical** | `0.00%` | `0.00%` | `-0.01 to -0.05%` | `-0.05 to -0.23%` | `-0.13 to -0.70%` | `-0.28 to -1.40%` |

#### C. NFW $\lambda_{\rm NFW}$ Truncation Sensitivity ($C_{gg}$ at $\ell=1999$ vs. `legacy_fixed_c`, canonical structure + legacy 3D exponential baseline)

| Truncation Reading | Legacy e2e fit ($\lambda_{\rm NFW}=0.0853$) | Rocher+2023 Table 6 ($\lambda_{\rm NFW}=0.67$) |
|---|---:|---:|
| Canonical `fixed_rvir` ($c \to \lambda c$, $r_s \to r_s/\lambda$, cutoff at $R_{200c}$) | `+33.8%` | `+0.2%` |
| Scaled cutoff ($c \to \lambda c$, $r_s$ unchanged, cutoff at $\lambda R_{200c}$) | `+34.5%` | `+0.3%` |

### 1.4 Open Science Follow-Ups (Tracked for Milestone 5)

1. **`200m` vs. `200c` mass-definition mismatch — RESOLVED in Milestone 5, Unit 3.1 (`feat/m5-nfw-mass-defs`):**
   - Previously (`DopplerCIB` `5ebdf04`, `hmf_unfw_bias.py:222, 377`), HMF (`tinker08`) and halo bias (`tinker10`) used `200m` while `r_delta` and DK15 `c_200c` remained on `200c`.
   - **Resolution:** Added pure-JAX `src/galCIB/halo/mass_defs.py` (exact HK03 Appendix C enclosed-mass conversion with 30-term small-$c$ Taylor branch at $c < 0.2$, 8-step log-space Newton solver, `@jax.custom_jvp` Implicit Function Theorem rule, BN98 Eq. 6 flat-$\Lambda$CDM $\Delta_{\rm vir,c}(z)$ for `|Ok0| < 1e-4`; `< 6e-16` parity vs. 50-digit `mpmath`, `~3e-8–4e-8` vs. Colossus `changeMassDefinition` root-finder, `<= 2.9e-15` round-trips over $c \in [10^{-4}, 10^4]$). Harmonized `compute_halo_structure(..., halo_convention="canonical")` and `HaloModel` to default to `mass_def="200m"` using **Option A (1-step CCL-style)**: evaluate DK15 $c_{200c}$ at $\nu(R_L(M_{\rm mdef}))$ and convert `200c -> mdef`. Legacy `halo_convention="legacy_dopplercib"` remains 100% untouched for `DopplerCIB` parity.
   - **Measured $r_s$ shift (`200m` harmonized vs. old `200c`-on-`200m`, Astropy `Planck18`, $M_h \in [10^{10}, 10^{15}]\,M_\odot$):**
     - $z = 0.01$: **`-6.8%` to `-12.0%`** (consistent with the inverse of the old `+10.5%` to `+16.5%` mismatch at $z=0$).
     - $z = 0.5$: **`-3.6%` to `-5.9%`**
     - $z = 1.0$: **`-2.1%` to `-3.0%`**
     - $z = 2.0$: **`-0.8%` to `-1.1%`**
     - *Option A (1-step) vs. 2-step iterative DK15 caveat (tracked with item #2 below):* Measured `(Option A - iterative) / iterative` over $M_h \in [10^{10}, 10^{15}]\,M_\odot$ with CAMB $d\ln P_{cb}/d\ln k$ (which includes BAO wiggles around $k_R \sim 0.2\text{–}0.35\,\mathrm{cMpc}^{-1}$): `200m`: **`-6.8%` to `+8.0%`** ($z \le 0.5$), `-0.9%` to `+3.0%` ($z=1$), `-0.2%` to `+1.2%` ($z=2$); `vir`: **`-13.3%` to `+10.3%`** ($z=0.01$), `-6.0%` to `+6.2%` ($z=0.5$); `500c`: **`-20.1%` to `+13.9%`** ($z=0.01$), `-14.0%` to `+6.8%` ($z=0.5$), `-8.0%` to `+3.7%` ($z=1$). On smooth zero-baryon EH98 $n(k_R)$ (Colossus), the pure `200m` Option A vs. 2-step offset is only `-0.5%` to `-0.7%` at $z=1$ and `-1.3%` to `-3.8%` at $z=0.01$.
     - *HMF matching & `"vir"` bias domain caveats:* `CosmologyGrid.hmf_grid` defaults to `200m` (and `tinker08_hmf` does not yet accept a redshift-array `delta_h` for `"vir"`); `HaloModel(mass_def != "200m")` emits a `UserWarning` reminding callers to supply a matching HMF. For `"vir"`, BN98 $\Delta_{\rm vir,m}(z)$ crosses below Tinker+2010's calibrated $\Delta_m \ge 200$ floor above $z \approx 1.0$ (`327.5` at $z=0.01$, `202.75` at $z=1.0$, `191.45` at $z=1.5$, `186.17` at $z=2.0$).
   - **Measured $C_\ell$ impact (`(C_ell[200m] / C_ell[old_200c_on_200m] - 1) × 100%`, Astropy `Planck18`, $\sum m_\nu = 0.06\,\mathrm{eV}$, `hmalpha=0.7`, `one_halo_damping=True`, `include_cross_cen_cen=False`, delta-bandpass 353/545/857 GHz):**
     | Spectrum | $\ell=100$ | $\ell=300$ | $\ell=1000$ | $\ell=2000$ |
     |---|---:|---:|---:|---:|
     | $C_{gg}$ (ELG mixed) | `+0.000%` | `+0.000%` | `+0.003%` | `+0.019%` |
     | $C_{gg}$ (NFW) | `-0.000%` | `-0.000%` | `-0.002%` | `-0.012%` |
     | $C_{gI}$ 353 / 545 / 857 GHz (mixed) | `-0.000%` | `-0.001%` | `-0.007%` to `-0.008%` | `-0.026%` / `-0.026%` / `-0.028%` |
     | $C_{gI}$ 353 / 545 / 857 GHz (NFW) | `-0.000%` | `-0.001%` | `-0.008%` | `-0.030%` / `-0.031%` / `-0.033%` |
     | $C_{II}$ 353 / 545 / 857 GHz | `-0.000%` | `-0.001%` to `-0.005%` | `-0.030%` / `-0.053%` / `-0.140%` | `-0.149%` / `-0.249%` / `-0.612%` |
2. **DK15 calibration choice:** `galCIB.halo` currently implements Diemer & Kravtsov (2015) Table 3 (`original_params=True` in Colossus) with CAMB $d\ln P/d\ln k$. Decide in Milestone 5 whether to keep DK15 (2015) or upgrade to Colossus's updated DK15 / Diemer & Joyce (2019, `diemer19`) calibration with zero-baryon Eisenstein–Hu $n(k_R)$.
3. **Rocher+2023 (`arXiv:2306.06319`) §7.5 text vs. Fig. 16 note:** Canonical `galCIB.halo` implements Rocher+2023 §7.5 literally (`r_s -> r_s / lambda_NFW` with fixed $r_{\rm vir} \implies c_{\rm eff} = \lambda_{\rm NFW} c$) and documents the distinction against Fig. 16's $r_{\rm cutoff} = \lambda_{\rm NFW} r_{\rm vir}$ curve in [HALO_PROFILE_DERIVATIONS.tex](HALO_PROFILE_DERIVATIONS.tex) §3 for the paper.
4. **High-$k$ truncation in `sigma_R` for very low masses ($M_h < 10^9\,M_\odot$):** On coarse `k_max = 10 Mpc^-1` grids, `sigma_R` silently truncates at `grid.k[-1]`, shifting $\nu$ by `+5.5%` at $10^9\,M_\odot$ and `+42%` at $10^7\,M_\odot$ (negligible `<= 0.1%` for $M_h \ge 10^{10}\,M_\odot$). Document minimum `k_max` recommendations for low-mass grids.

---

## 2. Galaxy HOD & Conformity Conventions (`galCIB.physics.galaxy` vs. legacy `galaxy/default_models.py`)

![Canonical Pure-JAX HOD Models and Summary Observables](figures/hod_models_and_observables.png)

**Status:** Pure-JAX HOD models (`ncen_ghod`, `ncen_mhmq`, `nsat_elg`, `ncen_zheng05`, `nsat_zheng05`), `HODOccupation`, pure-theory `HODObject`, `HOD_REGISTRY`, angular density scaling & converters (`comoving_volume_per_z_deg2`, `resolve_dndz_per_deg2`, `nbar_from_dndz_per_deg2`, `dndz_per_deg2_from_nbar`, `normalize_occupation_to_dndz`, `rescale_hod_to_dndz`), and summary observables (`galaxy_dndz_per_deg2`, `galaxy_number_density`, `effective_galaxy_bias`, `satellite_fraction`, `mean_halo_mass`, `galaxy_summary`) live cleanly under `src/galCIB/physics/galaxy/` (`models.py` and `observables.py`). Legacy `src/galCIB/galaxy/` remains 100% untouched during Phase 1 for end-to-end parity tests.

### 2.1 Confirmed Discrepancies & Canonical Decisions

| # | Quantity | Legacy `galaxy/default_models.py` & `PkBuilder` | Canonical Pure-JAX `galCIB.physics.galaxy` | Primary References |
|---|---|---|---|---|
| 1 | Central–satellite conformity & angular $dn/(dz\,d\mathrm{deg}^2)$ density normalization in `DESI-ELG` | `Nsat_ELG` is strictly unconditioned (no conformity); `DopplerCIB` (`Gal_halo.py`) uses unrescaled `Ac = 0.1`, `m1 = 10**13.84`, and no `N_cen` on satellites; `theory.md` $P_{gg}^{1h}$ uses independent pair moments $2N_c N_s u + N_s^2 u^2$. Pairing Rocher+2023 Table 6 parameters ($\alpha = +0.81$, $A_c = 0.1$, $A_s = 0.41$) without conformity inflates $f_{\rm sat}$ to `40.0%` (vs. `3.6%` with conformity / `3.4%` in Table 6) and shifts $\log_{10}\langle M_h\rangle$ by `+0.69 dex` at $z = 1.1$. | `HODObject` is strictly **pure theory** (decoupled from survey `dndz`), with `DESI-ELG` defaulting to **`strict_conformity=True`** (initial fixed `Ac = 0.1`, conditional `As = 0.41`). Survey angular density matching is performed separately via **`normalize_occupation_to_dndz`** (planned to be wired automatically with `GalaxySurvey` in Milestone 3 `GalaxyTracer`), accepting mutually exclusive, $h$-independent **`dndz_per_deg2`** [$\mathrm{deg}^{-2}$] OR **`(dndz_per_deg2_normed, Ntot_deg2)`** (zero allowed outside galaxy survey redshift support). Central and satellite occupations $\langle N_{\rm cen}\rangle, \langle N_{\rm sat}\rangle$ remain dimensionless (galaxies per halo), satisfying $\frac{dn}{dz\,d\mathrm{deg}^2}(z) = \int \left[\frac{dV}{dz\,d\mathrm{deg}^2}(z)\,\mathrm{HMF}\right](\langle N_{\rm cen}\rangle + \langle N_{\rm sat}\rangle)\,d\log_{10}M_h$ with $\frac{dV}{dz\,d\mathrm{deg}^2} = (\pi/180)^2 \chi^2 d\chi/dz$. *Provenance note:* Rocher+2023 is internally inconsistent on strict-conformity rescaling — §3.3 prose, `log10 M_1' = 13.84`, and Fig. 17 left reflect rescaled `As * 0.51`, whereas Table 6 `f_sat = 3.4%`, `f_1h = 6.9%`, and Fig. 17 right panel across all mass bins match unrescaled conditional `As = 0.41` (`3.61%` / `7.14%` vs. `1.87%` / `3.7%` if rescaled). Matching Rocher+2023's $\bar{n}_g = 10^{-3}\,(h/\mathrm{Mpc})^3$ at $z = 1.1$ on Astropy Planck18 requires effective `Ac ≈ 0.0807` at $h_{\rm Astropy} = 0.6766$ ($dn/(dz\,d\mathrm{deg}^2) \approx 2936\,\mathrm{deg}^{-2}$, factor `0.807` from `0.1`), or `Ac ≈ 0.0796` at $h_{\rm R23} = 0.6736$ ($3.0564\times 10^{-4}\,\mathrm{Mpc}^{-3} \leftrightarrow 2897\,\mathrm{deg}^{-2}$, factor `0.796`, vs. Table 6's `0.51` which matches non-conformity Eq. 3.6). Custom `HODObject(...)` requires explicit keyword-only `strict_conformity: bool`. | Rocher et al. (2023, [arXiv:2306.06319](https://arxiv.org/abs/2306.06319), §§3.3, 7.1, 7.5, Fig. 17 & Tables 2, 3, 6). |
| 2 | `Nsat_Z05` negative-base `NaN`, `heaviside(0, 1)`, and $\alpha_{\rm sat} < 0$ singularity | `np.heaviside(Mh - M0, 1) * ((Mh - M0)/M1_z)**alpha_sat` evaluates negative-base fractional powers before masking, returning **`NaN` for all $M_h < M_0$** when $\alpha_{\rm sat}$ is non-integer, and `heaviside(0, 1) = 1` at $M_h = M_0$. Also `PkBuilder` omits `ncen=` when calling `hod.nsat`, silently dropping the $N_{\rm cen}$ prefactor. Furthermore, negative $\alpha_{\rm sat} \in (-1, 0)$ creates an integrable $(M - M_0)^{\alpha_{\rm sat}}$ singularity at $M \to M_0^+$ that breaks fixed-grid Simpson quadrature (~`3.6%` error) and flips the sign of fixed-grid `jax.grad` w.r.t. `log10M0`. | `nsat_zheng05` & `nsat_elg` evaluate in $\log_{10}(M)$ space via $(1 - e^{-\ln(10)\Delta})^{\alpha}\exp(\alpha\ln(10)(\log_{10}M - \log_{10}M_1))$ with double-`jnp.where` guards: exact `0.0` value and finite `0.0` 1st–3rd derivatives for $M \le M_0$, cancellation-free 1st–3rd derivatives as $M \to M_0^+$, and `NaN` propagation. **`alpha_sat >= 0.0` is enforced by default** (raises `ValueError` on concrete `< 0` and returns `NaN` under `jax.jit`; `bounds=(0.0, 3.0)`), matching Rocher+2023 §§6–7.1 (all conformity fits have $\alpha_{\rm sat} \approx 0.72\text{–}0.97 > 0$). An explicit `allow_negative_alpha=True` opt-in (emitting `UserWarning`, enforcing `alpha_sat > -1.0`) is provided for legacy `test_end_to_end.py` (retired in Unit 1; pinned parity vectors, `-0.1983`) and Table 2 (`-0.26`/`-0.31`) parity. `Zheng05` defaults to `strict_conformity=True`. | Rocher et al. (2023, §§6–7.1, Tables 2, 6, 7, 9); Yan et al. (2023, [arXiv:2310.10848](https://arxiv.org/abs/2310.10848), Eq. 2.11); Zheng et al. (2005, [astro-ph/0408564](https://arxiv.org/abs/astro-ph/0408564), Eq. 5). |
| 3 | `Ncen_Z05` natural-log vs. $\log_{10}$ scatter | Uses $\ln(M / M_{\min}) / \sigma_{\ln M}$ (`sigma_lnM = 0.4`), matching Yan+2023 Eq. 2.11 / Eq. 2.40 (rather than Zheng+2005 Eq. 1's $\log_{10}(M/M_{\min})/\sigma_{\log M}$, which differs by $\ln 10 \approx 2.303\times$). Uses `0.5 * (1 + erf(x))` which cancels for $x < -5.9$. | Retains Yan+2023 Eq. 2.11 natural-log convention (`sigma_lnM = 0.4` default) for CIB $N_{\rm cen}^{\rm IR}$ continuity, evaluated via `0.5 * erfc(-x)` for cancellation-free low-mass tails, with optional fixed-0 $z/(1+z)$ slopes (`mup_Mmin`, `mup_M1`). | Yan et al. (2023, [arXiv:2310.10848](https://arxiv.org/abs/2310.10848), Eqs. 2.11, 2.40). |
| 4 | Mass parameterization, $M_\odot/h \to M_\odot$ units & mass-grid resolution | Mixed parameterization (`log10Mc`, `log10Mmin`, `mu0_M1` in dex; linear `M0`, `M1` in `Nsat_ELG` / `Nsat_Z05`). `GHOD` was defined (`Ncen_GHOD`) but unregistered. Reference grid `np.logspace(7, 15, 100)` (`0.081 dex`) under-resolves the steep mHMQ `erfc` edge (`sigmaM/gamma = 0.055 dex`), giving `±14%` error in `d n_cen / d log10Mc`. | All mass parameters uniformly in $\log_{10}(M)$ dex (`log10Mc`, `log10M0`, `log10M1` [`fixed=True` for ELG/GHOD per Rocher+2023 §3.3], `log10Mmin`). Defaults converted from Rocher+2023 Table 8 $h=0.6736$ $M_\odot/h$ to physical $M_\odot$ (`use_little_h=False`, $+\Delta = +0.1716\text{ dex}$): `DESI-ELG` (`Ac=0.1` [fixed], `As=0.41`, `alpha_sat=0.81`, `strict_conformity=True`), nominal `GHOD` (`Ac=1.0` [fixed], `As=0.625`, `alpha_sat=0.81`, `strict_conformity=False`; not a published fit). Angular density targets (`dndz_per_deg2` or `dndz_per_deg2_normed` + `Ntot_deg2`) are strictly $h$-independent. Emits `UserWarning` when default-filling physical-unit mass params on `use_little_h=True` grids, when `dlog10Mh` under-resolves `sigmaM/max(1,|gamma|)` (recommended `dlog10Mh <= 0.05 dex`), or when normalization forces `max(<N_cen>) > 1.0`. Note that `0 <= alpha_sat < 1` without conformity retains a mild grid-node cusp in `d/dlog10M0`. | Rocher et al. (2023, §3.3, Tables 2, 6, 8); `CosmologyGrid` unit contract. |

### 2.2 Open Follow-Up for Milestone 4 (`powerspectra`)

- Update `theory.md` and the pure-JAX `powerspectra` 1-halo galaxy power spectrum builder to consume `HODOccupation.cen_sat_pairs` ($\langle N_c N_s\rangle$) and `HODOccupation.sat_sat_pairs` ($\langle N_s(N_s-1)\rangle$) directly so strict-conformity and no-conformity HODs automatically use exact 1-halo pair statistics (with no division by $\langle N_c\rangle$).

---

## 3. Repo-Wide Unit, Massive-Neutrino & Coordinate Contract (Legacy `cib/` & `survey/` Audit)

**Status:** Locked as the canonical repo-wide contract across all pure-JAX modules via centralized accessors on `CosmologyGrid` (`Mh_msun`, `log10Mh_msun`, `k_mpc_inv`, `chi_mpc`, `dchi_dz_mpc`, `density_h_factor`, `rho_crit_grid`, `rho_crit_comoving_grid`, `mean_density0_grid`, `mean_cb_density0_grid`, `H0_over_c_grid`, `Ez`, `matter_density0_grid`, `matter_pk_grid`, `matter_omega_z`, `baryon_fraction`). Legacy `src/galCIB/{satprofile,galaxy,cib,survey,powerspectra}/` remain untouched during Phase 1 for `DopplerCIB` / `test_end_to_end.py` regression parity and will be retired module-by-module as pure-JAX replacements ship.

### 3.1 Canonical Default Basis

1. **No little-$h$ (`use_little_h=False`):** lengths in $\mathrm{cMpc}$, wavenumbers in $\mathrm{cMpc}^{-1}$, halo masses in $M_\odot$. Opting into `use_little_h=True` on `Cosmology`, `CosmologyGrid.from_arrays`, or `CosmologyGrid.with_overrides` (`False -> True`) emits a `UserWarning` reminding users that built-in defaults are in physical $M_\odot$/$\mathrm{cMpc}$ and all explicitly passed parameters and custom user functions must match the little-$h$ basis ($\mathrm{cMpc}/h$, $h\,\mathrm{cMpc}^{-1}$, $M_\odot/h$).
2. **Comoving space everywhere** for $\chi(z)$, $d\chi/dz$, $k$, $R_L$, $R_\Delta$, $r_s$, $P(k, z)$, $\mathrm{HMF}$, $\bar{n}_g(z)$, $dj_\nu/d\log_{10}M_h$, $\bar{j}_\nu(z)$, and $\mathrm{SFRD}(z)$. Inherently non-comoving quantities are isolated explicitly: proper $\rho_{\rm crit}(z)$ [$M_\odot\,\mathrm{pMpc}^{-3}$] converts via `rho_crit_grid` / `rho_crit_comoving_grid`, and observed-frame SED flux $S_{\rm eff}(\nu_{\rm obs}, z)$ [$\mathrm{Jy}\,L_\odot^{-1}$, carrying $1/(\chi_{\rm phys}^2(1+z))$] converts via $dj_\nu/d\log_{10}M_h = \chi^2(1+z)\,S_{\rm eff}\,L_{\rm IR}$.
3. **Massive neutrinos active by default** (Astropy `Planck18`, $\sum m_\nu = 0.06\,\mathrm{eV}$): CDM+baryons (`use_cb=True`, Castorina+2014) for halo collapse ($R_L, \sigma(R), \nu$, Tinker+08 HMF, Tinker+10 $b_{cb}$, DK15 $d\ln P_{cb}/d\ln k$) and baryonic accretion ($f_b = \Omega_b/\Omega_{cb}$); total matter ($\Omega_m, P_{mm}, E(z) = H(z)/H_0$) for background expansion and gravitational lensing/magnification bias.

### 3.2 Confirmed Legacy Discrepancies in `cib/` and `survey/` (All 5 Resolved in M3–M4)

| # | Quantity / File | Legacy NumPy Behavior | Quantitative Impact (at $h = 0.6766$, Astropy `Planck18`) | Pure-JAX Resolution | Status |
|---|---|---|---|---|---|
| 1 | BAR little-$h$ mass scaling (`cib/utils.py:70-72`, `cib/cibmodel.py:57`) | Divides `m` ($= h\,M_{\rm phys}$ in $M_\odot/h$) directly by `1e12` without converting $M_\odot/h \to M_\odot$ when `use_little_h=True` (and hardcodes `log10_m_min = 5` in grid units). | Biases $\mathrm{BAR}$, $\mathrm{SFR}$, and $dj_\nu$ by $h^{+1.1} \approx 0.65\times$ (**`-34.9%`**) on `use_little_h=True`. | Always evaluate MGR on `grid.Mh_msun`. | **Resolved** (M3, PR #14 `sfr.py`) |
| 2 | BAR baryon fraction & $E(z)$ (`cib/utils.py:65-72`) | Uses total-matter `Ob_z / Om_z` and flat matter+$\Lambda$ $\sqrt{\Omega_{m,0}(1+z)^3 + \Omega_{\Lambda,0}}$. | `Ob_z/Ocb_z` vs. `Ob_z/Om_z` differs by **`+0.455%`**; exact $E(z) = H(z)/H_0$ vs. $\sqrt{\Omega_{m,0}(1+z)^3 + \Omega_{\Lambda,0}}$ differs by `+0.02%` ($z=1$) to `+0.14%` ($z=10$). | Use `grid.baryon_fraction(use_cb=True)` and `grid.Ez` by default (with legacy toggles for `DopplerCIB` parity). | **Resolved** (M3, PR #14 `sfr.py`) |
| 3 | Y23 `S_eff` little-$h$ $\chi^2$ scaling (`cib/snumodel.py:57-58`) | Divides by `cosmo.chi**2 * (1+z)` ($h^2 \chi_{\rm phys}^2$), cancelling `CIBModel`'s `chi**2` and dropping the $h^2$ scaling needed for $dj_{\nu,h}$. | Isolating `S_eff` biases Y23 $C_{gI}$ by $h^{-2}$ (**`+118%`**) and $C_{II}$ by $h^{-4}$ (**`+377%`**) on `use_little_h=True` (combined with legacy BAR $h^{+1.1}$, net $dj_\nu$ scales as $h^{-0.9} \approx +42\%$). | Divide Y23 $\Theta_{\rm filt}$ by physical `grid.chi_mpc**2 * (1+z)` so $S_{\rm eff}$ is $h$-invariant ($\mathrm{Jy}\,L_\odot^{-1}$) and $dj_\nu = \chi^2(1+z) S_{\rm eff} L_{\rm IR}$ carries $h^2$. | **Resolved** (M3, PR #15 `sed.py` & PR #16 `emissivity.py`) |
| 4 | Y23 100 GHz bandpass clipping (`cib/snumodel.py:76`) | Default `_generate_nu_prime_grid()` starts at `100 GHz` with `left=0.0`, while Planck HFI 100 GHz extends down to `67.2 GHz`. | Clips **`-33.23%`** of 100 GHz bandpass flux for a $\nu^{3.5}$ dust spectrum (and `96–100 GHz` of 143 GHz). | Evaluate analytical Y23 SED directly on pre-weighted observed-frame bandpass quadrature nodes. | **Resolved** (M3, PR #15 `sed.py`) |
| 5 | Magnification kernel `W_mu` little-$h$ scaling (`survey/window.py:34-55`) | Multiplies physical `(H0 / c)**2` ($\mathrm{Mpc}^{-2}$) by `cosmo.chi` ($\mathrm{Mpc}/h$), yielding $W_{\mu,h} = h\,W_{\mu,\rm phys}$ instead of $W_{\mu,\rm phys}/h$. | Biases $W_\mu$ by $h^2$ (**`-54%`**) and $C_{\mu\mu}$ by $h^4$ (**`-79%`**) on `use_little_h=True`. | Use `grid.H0_over_c_grid` ($(H_0/c)/h$ when `use_little_h=True`) and total-matter `grid.Om0` in pure-JAX `galCIB.tracers.windows.magnification_window` (verified `< 6.3e-15` invariance). | **Resolved** (M4, Unit 1 `tracers/windows.py`) |

---

## 4. Pure-JAX CIB Halo Model (`galCIB.physics.cib` — Milestone 3 Complete)

**Status:** **Complete.** All four pure-JAX CIB units live cleanly under `src/galCIB/physics/cib/`:
- **Unit 1 (`sfr.py`, PR #14, `9af39ca`):** Fakhouri+2010 `baryon_accretion_rate`, `eta_m21` & `eta_y23` registered in `SFR_REGISTRY`, Tinker & Wetzel (2010) `tinker_wetzel10_shmf`, and vectorized affine-rescaled composite-Simpson subhalo quadrature (`evaluate_sfr` → `SFRGrid`).
- **Unit 2 (`sed.py`, PR #15, `a33062d`):** `BandpassSet`, `TabulatedSED`, `sed_y23`, `sed_m21`, `theta_y23`, `nu0_y23`, `doppler_alpha_y23`, `bandpass_doppler_alpha_y23`, and `SED_REGISTRY`.
- **Unit 3 (`emissivity.py`, PR #16, `b8685c6`):** `KENNICUTT_K`, `NCEN_IR_REGISTRY` (`"Zheng05"`, `"DESI-ELG"`, `"GHOD"`), `CIBEmissivity`, `combine_cib_emissivity`, and `evaluate_cib_emissivity`.
- **Unit 4 (`observables.py`, `feat/m3-jax-cib-observables`):** `CIBSummary`, `sfrd`, `mean_emissivity`, `mean_cib_intensity`, `effective_cib_bias`, `cib_satellite_fraction`, `mean_cib_halo_mass`, and `cib_summary`.

All four CIB legacy discrepancies (§3.2 items #1–#4) are resolved in pure JAX, while legacy `src/galCIB/cib/` remains 100% untouched during Phase 1 for `DopplerCIB` / `test_end_to_end.py` regression parity.

### 4.1 Recorded PR #14 (`sfr.py`) Convention & `theory.md` Notes

1. **M21 $\sigma_M(z) \le 0$ deliberate rejection for $z < 0.0043$ (`sfr.py`, `M21_SFR_SPEC`):**
   - Maniyar+2021 Table 2 defaults ($\sigma_{M,0} = 1.75$, $\tau = 1.17$, $z_c = 1.5$) yield $\sigma_{\rm high}(z) = \sigma_{M,0} - \tau(z_c - z) \le 0$ for $z \le 0.004274$ ($\sigma_{\rm high}(0) = -0.005$). Legacy NumPy / `DopplerCIB` square $\sigma_M$ so the sign is invisible.
   - Pure-JAX `eta_m21` deliberately rejects $\sigma_M(z) \le 0$ (`ValueError` on concrete input, `NaN` under `jax.jit`; likewise for prior-box draws violating $\sigma_{\rm high}(z_{\min}) > 0$). Physical Limber grids ($z \ge 0.01$) are unaffected; downstream likelihoods/HMC must map `NaN` to $-\infty$ log-likelihood or enforce $\sigma_{\rm high}(z_{\min}) > 0$.
2. **`theory.md:109` $M_h$ vs. $M_{hc}$ in subhalo $\mathrm{SFR}_I$ (`sfr.py`):**
   - `theory.md:109` writes $(m/M_h)\,\mathrm{SFR}(M_h)$, whereas pure-JAX `evaluate_sfr` evaluates $(m/M_{hc})\,\mathrm{SFR}(M_{hc})$ with $M_{hc} = (1 - f_{\rm sub}) M_h$ and TW10 SHMF evaluated at $m/M_h$, matching legacy `src/galCIB/cib/cibmodel.py:54-63,147` and `DopplerCIB` (alongside Fakhouri+2010 `(1 + 1.11 z)` vs. `theory.md:100` `1.1`).

---

## 5. Pure-JAX Generalized `Tracer` Abstraction (`galCIB.tracers` — Milestone 4, Unit 2)

**Status:** Implemented on `feat/m4-jax-tracers` (pending Tanveer sign-off + Option-B pass).

1. **Future-version note — ELG–CIB central/satellite cross-conformity:**
   - In Milestone 4 Unit 2, galaxy × CIB 1-halo cross-spectra treat galaxy occupation and CIB halo emissivity as conditionally independent given $M_h$: $(N_c + N_s u_g)(dj_{\nu,c} + dj_{\nu,s} u_I)$, where $N_s$ already encodes galaxy-side `strict_conformity`.
   - Future versions may model explicit central/satellite cross-conformity between DESI ELGs and CIB-emitting galaxies (e.g., correlating whether an ELG central/satellite shares the same star-forming subhalo or host central as the IR emission).
2. **Total-matter lensing & massive-neutrino cross-spectrum conventions (Tanveer-approved):**
   - Purely linear $P_{mm}$ is intentionally excluded from `MagnificationTracer` and `CMBLensingTracer`. Default is **`matter_model="halofit"`** (CAMB Halofit/HMCode `pk_nl_grid`, `halofit_version="mead2020"`, `Cosmology(compute_pk_nl=True)` by default; pass `compute_pk_nl=False` for fast linear-only runs). **`matter_model="halo_model"`** remains available as an opt-in ($U_m = (M_h/\bar{\rho}_{m,0})\,u_{\rm NFW}$ with the Cacciato+2012 / van den Bosch+2013 / Asgari+2023 Eq. 13 unresolved low-mass 2-halo bias counterterm $A(z) = 1 - \int \mathrm{HMF}(M_h/\bar{\rho}_{m,0}) b_h\,d\log_{10}M_h$, preserving exact Massara+2014 $(1-f_\nu)^2$ suppression in $P_{mm}^{1h}$).
   - **Unit 3 (`powerspectra`) 2-halo linear $P(k, z)$ pairing under massive neutrinos ($\sum m_\nu > 0$):**
     - `use_cb=True × use_cb=True` ($gg, gI, II$) $\to P_{cb}^{\rm lin}$
     - `use_cb=False × use_cb=False` ($\mu\mu, \kappa\kappa, \mu\kappa$) $\to P_{mm}^{\rm lin}$ (or `pk_nl` under `halofit`)
     - `use_cb=True × use_cb=False` ($g\mu, I\mu, g\kappa, I\kappa$) under `matter_model="halo_model"` $\to \sqrt{P_{cb}^{\rm lin}\,P_{mm}^{\rm lin}}$ (matches exact $P_{cb,m} \approx (1 - f_\nu) P_{cb}$ to `< 0.01%` and preserves exact Cauchy–Schwarz).
   - **Unit 3 `halofit` (`nonlinear_field`) cross-spectrum recipe (Tanveer Option `(ii-clean)` — Claude Round 1 `F1`):**
     - `halofit × halofit` ($\mu\mu, \kappa\kappa, \mu\kappa$) $\to P_{mm}^{\rm nl}(k, z)$ (CAMB `mead2020`).
     - `discrete × halofit` ($g\mu, I\mu, g\kappa, I\kappa$) $\to P_{Xm}(k, z) = b_{\rm eff}^X(z)\,\sqrt{P_{cb}^{\rm lin}/P_{mm}^{\rm lin}}\,P_{mm}^{\rm nl}(k, z)$ with **no separate 1-halo term** (avoids double-counting the 1h/nonlinear boost and avoids mixing HMCode2020 and halo-model DM; users needing full 1h+2h $C_{I\kappa}$/$C_{g\kappa}$ use `matter_model="halo_model"`).
     - Unit 2's `tracer_two_halo_integral` and `tracer_one_halo_auto_power` raise `ValueError` on `kind == "nonlinear_field"` so no caller can silently consume neutral elements.
3. **CIB color-correction default (Tanveer Option `(A)` — Claude Round 1 `F8`):**
   - `CIBTracer(..., color_correction=None)` remains opt-in (safe for non-Planck bands and unshifted legacy parity); pass `color_correction="planck"` (or explicit positive factors) to activate Planck HFI color corrections together with `color_correct_shot_noise=True`.

---

## 6. Pure-JAX 3D Power Spectra (`galCIB.powerspectra.pk3d` — Milestone 4, Unit 3)

**Status:** Implemented on `feat/m4-jax-pk` alongside untouched legacy `src/galCIB/powerspectra/{pk,utils}.py`.

1. **Transition smoothing default (`DEFAULT_HMALPHA = 0.7`) & Mead+2021 §4.3 low-$k$ 1-halo damping (`one_halo_damping=True`):**
   - Defaults to `hmalpha = 0.7` (Yan+2023 `arXiv:2310.10848` / HMCode transition matching Halofit) and emits a `UserWarning` whenever defaulted via `hmalpha=None`. Pass `hmalpha=1.0, one_halo_damping=False, include_cross_cen_cen=True` for plain undamped $P_{1h} + P_{2h}$ (`DopplerCIB` Eq. A13 / legacy `PkBuilder` parity, exact to `<= 2e-15`).
   - **HMCode-2020 low-$k$ 1-halo damping (default ON in `power_spectrum_3d`):** Implements Mead, Brieden, Tröster & Heymans (2021, *MNRAS* 502, 1401–1422, `arXiv:2009.01858`, §4.3 *"Large-scale damping of the one-halo term"* & Table 2):
     $$P_{1\mathrm{H}}^{\rm damped}(k, z) = \frac{(k/k_*(z))^4}{1 + (k/k_*(z))^4}\,P_{1\mathrm{H}}(k, z), \qquad k_*(z) = 0.05618\,\sigma_{8,\mathrm{cb}}(z)^{-1.013}\,h\,\mathrm{cMpc}^{-1}.$$
     Evaluated using CDM+baryon `sigma_R` (`use_cb=True`) at $R_8 = 8\,\mathrm{cMpc}/h$, so $k/k_*$ is strictly $h$-invariant. Branch-balanced at $k = k_*$ for overflow/underflow safety and smooth AD across all orders.
   - **Undamped low-$k$ boost (measured by Claude Round 1 at `k = 1e-3 cMpc^-1`):** Without Mead+2021 §4.3 damping, $(1 + x^{0.7})^{1/0.7}$ scales as $x^{0.7}$ for small $x = P_{1h}/P_{2h}$, boosting fiducial ELG/CIB/matter spectra by **`+3%–19%` relative to pure 2-halo** (**`+3%–13%` relative to undamped `hmalpha = 1.0` total**): ELG $P_{gg}$ (`strict_conformity=True`, `z≈1.24`) **`+12.8%`** vs `α=1` / **`+18.7%`** vs 2h; ELG $P_{gg}$ (`strict_conformity=False`) `+6.6%` / `+8.5%`; $P_{gI}(353)$ (`strict_conformity=True` / `False`) `+2.9%` / `+9.8%` vs `α=1` (`+3.4%` / `+13.4%` vs 2h); $P_{II}(353)$ (`z=1.04`) `+10.2%` / `+14.1%`; $P_{mm}$ (`z=1.04`) `+6.1%` / `+7.7%` (at `z=0.05`, $P_{mm}^{\rm hm}/P_{mm}^{\rm mead2020} = 1.175$). Enabling `one_halo_damping=True` suppresses the linear-scale tail to `< 1e-3` while preserving small-scale ($k \gtrsim 1\,\mathrm{cMpc}^{-1}$) power.
   - **Paper reminder note:** **Yan et al. (2023, `arXiv:2310.10848`) did NOT account for this Mead+2021 §4.3 low-$k$ 1-halo damping term.** Be sure to mention this explicitly in the paper when comparing against Y23's `hmalpha = 0.7` setup. Also note that Mead+2021 §4.3 damping was calibrated for matter (mass/momentum conservation); applied to discrete tracers it turns the $k \to 0$ 1-halo constant into a scale-dependent feature around $k_* \sim 0.05\text{–}0.19\,\mathrm{cMpc}^{-1}$ ($\ell \sim 100\text{–}700$).
2. **Explicit auto vs. cross contract (`is_auto`) & Option B cross `cen-cen` rule (`include_cross_cen_cen=False`):**
   - Pass `tracer_b=None` (canonical, safe under `jax.jit`/`jax.vmap`) or explicit `is_auto=True`/`False`. When `tracer_b is not None` and `is_auto is None`, passing two discrete tracers of the **same class** (`type(tracer_a) is type(tracer_b)`, e.g., `GalaxyTracer × GalaxyTracer` or `CIBTracer × CIBTracer`) raises `ValueError` identically under eager, `jax.jit`, `jax.vmap`, and `tree_map`. Prefer a single multi-channel `CIBTracer` for `ν × ν'` auto-spectra (separate single-band objects require `is_auto=True`, which only succeeds for separable SEDs).
   - **Option B (Tanveer-approved default `include_cross_cen_cen=False`):** Distinct discrete × discrete cross-spectra (e.g., `g × I`) exclude the `k`-independent `cen–cen` zero-lag term from $P_{gI}^{1h}$ (letting central same-galaxy overlap be absorbed cleanly into the free cross shot-noise parameter $S^{g\nu}$ without double-counting or unphysical `N_c` coupling between mHMQ and Zheng05 HODs; same-subhalo satellite pairs remain inside the profile-weighted `ss` term). Pass `include_cross_cen_cen=True` only for `DopplerCIB` Eq. A13 / legacy `PkBuilder` parity.
   - **Unit 4 note (`F4`):** Clustering-only 3D Cauchy–Schwarz need not hold without shot noise when discrete auto-spectra exclude `c–c` self-pairs (or for arbitrary distinct tracers); Unit 4 Limber $C_\ell$ tests should assert Cauchy–Schwarz **after** adding the shot-noise matrix.
3. **Massive-neutrino 2h pairing & Option `ii-clean`:**
   - Locked-in §5 rules implemented verbatim (`use_cb=(T,T) -> P_cb^lin`, `(F,F) -> P_mm^lin`, `(T,F) -> sqrt(P_cb^lin) * sqrt(P_mm^lin)`; `halofit x halofit -> P_mm^nl`; `discrete x halofit -> b_eff^X * sqrt(P_cb^lin / P_mm^lin) * P_mm^nl` with `p_1h = 0`; `continuous x halofit` raises `ValueError`).
   - **Validity caveat:** Option `ii-clean` matches linear pairing as $k \to 0$ and is intended for linear/quasi-linear scales ($k \lesssim 0.1\text{–}0.2\,\mathrm{cMpc}^{-1}$); on nonlinear scales it diverges from `halo_model` because $b_{\rm eff}^X$ omits satellite $u(k)$ attenuation and 1-halo cross-terms.
4. **Unit 2 Round 2 follow-ups (`R2-1`–`R2-3`) & Claude Round 1 `F3`:**
   - `R2-1`/`R2-2`/`F3`: `CosmologyGrid.with_overrides` docstring updated, `pk_nl_grid` drop sets (`_pk_nl_invalidating` / `_pk_nl_cosmo`) expanded to include `Ode0`, `Ok0`, `Ob_z`, `Om_z`, `Ocb0`, `Ocb_z`, `Onu0`, `Onu_z`, `rho_crit`, `mean_density0`, `mean_cb_density0`, and `Hz` (note `h` is a frozen dataclass field derived from `H0`, not an override key), and concrete `k`/`pk_grid`/`pk_cb_grid` content/shape/non-finite checks added on `use_little_h` flips.
   - `R2-3`: Same-`HaloStructure` requirement for continuous `halo_model` counterterms documented in `tracer_two_halo_integral`, `two_halo_power_spectrum`, and `power_spectrum_3d`.
