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
| 6 | Non-200 overdensity (`delta_h != 200`) | `satprofile/profile.py` computes $R_{\Delta c}$ at arbitrary $\Delta$ while pairing it with DK15 $c_{200c}$ (`r_s = R_Delta / c_200c`), biasing $r_s$ by `-37%` and $c$ by `+60%` at $M_{500c}=10^{14}\,M_\odot, z=0.5$. | `compute_halo_structure(..., halo_convention="canonical")` raises `ValueError` for `delta_h != 200.0` so $R_\Delta$ and $c_\Delta$ are always computed like-for-like until an explicit NFW mass-definition converter is added. | Diemer & Kravtsov (2015, Table 3); [HALO_PROFILE_DERIVATIONS.tex](HALO_PROFILE_DERIVATIONS.tex) §4. |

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

1. **`200m` vs. `200c` mass-definition mismatch:** Introduced in `DopplerCIB` commit `5ebdf04` (`hmf_unfw_bias.py:222, 377`), which switched HMF (`tinker08`) and halo bias (`tinker10`) to `200m` while leaving `r_delta` and DK15 `c_200c` on `200c`. Treating $M_{200m}$ as $M_{200c}$ shifts $r_s$ by `2.9%–3.6%` at $z=1$, `5.3%–7.4%` at $z=0.5$, and `10.5%–16.5%` at $z=0$; add a differentiable NFW mass-definition converter (`200m ↔ 200c ↔ 500c`) before adding tSZ/kSZ gas profiles (`200c`/`500c`).
2. **DK15 calibration choice:** `galCIB.halo` currently implements Diemer & Kravtsov (2015) Table 3 (`original_params=True` in Colossus) with CAMB $d\ln P/d\ln k$. Decide in Milestone 5 whether to keep DK15 (2015) or upgrade to Colossus's updated DK15 / Diemer & Joyce (2019, `diemer19`) calibration with zero-baryon Eisenstein–Hu $n(k_R)$.
3. **Rocher+2023 (`arXiv:2306.06319`) §7.5 text vs. Fig. 16 note:** Canonical `galCIB.halo` implements Rocher+2023 §7.5 literally (`r_s -> r_s / lambda_NFW` with fixed $r_{\rm vir} \implies c_{\rm eff} = \lambda_{\rm NFW} c$) and documents the distinction against Fig. 16's $r_{\rm cutoff} = \lambda_{\rm NFW} r_{\rm vir}$ curve in [HALO_PROFILE_DERIVATIONS.tex](HALO_PROFILE_DERIVATIONS.tex) §3 for the paper.
4. **High-$k$ truncation in `sigma_R` for very low masses ($M_h < 10^9\,M_\odot$):** On coarse `k_max = 10 Mpc^-1` grids, `sigma_R` silently truncates at `grid.k[-1]`, shifting $\nu$ by `+5.5%` at $10^9\,M_\odot$ and `+42%` at $10^7\,M_\odot$ (negligible `<= 0.1%` for $M_h \ge 10^{10}\,M_\odot$). Document minimum `k_max` recommendations for low-mass grids.
