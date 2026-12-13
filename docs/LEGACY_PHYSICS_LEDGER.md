# Legacy Physics Ledger (`galCIB` ↔ `DopplerCIB`)

This ledger records every known physics discrepancy between the legacy NumPy implementation (`src/galCIB/satprofile/`, `src/galCIB/galaxy/`, `src/galCIB/cib/`, inherited from `DopplerCIB`) and the canonical halo-model literature, together with exact source provenance, quantitative impact, and how to reproduce the legacy behavior when running regression parity checks.

---

## 1. Halo Structure & Profiles (`galCIB.halo` vs. legacy `SatProfile` / `DopplerCIB`)

**Status:** Canonical convention is now the default in `galCIB.halo` (`halo_convention="canonical"`). Legacy behavior remains reproducible via `compute_halo_structure(grid, halo_convention="legacy_dopplercib")` (which emits a `UserWarning`). Legacy `src/galCIB/satprofile/` is left untouched during Phase 1 for head-to-head parity tests.

### 1.1 Provenance (Confirmed Directly in `DopplerCIB`)

Inspected directly in `/pscratch/sd/t/tanveerk/DopplerCIB` (git commit `5ebdf04`, *"colossus for hmf and bias, updated HOD for DESI ELG"*, `hmf_unfw_bias.py`):

| # | Quantity | Legacy `DopplerCIB` (`5ebdf04`) & `satprofile/utils.py` | Canonical Halo Model (`halo_convention="canonical"`) | Primary References |
|---|---|---|---|---|
| 1 | Peak height $\nu$ inside Diemer & Kravtsov (2015) $c_{200c}(\nu, n_k)$ | `hmf_unfw_bias.py:73-83, 282-306` (`nu_delta` → `nu_c` → `nu_to_c200c`) and `satprofile/utils.py:26, 98-108` evaluate $\nu = \delta_c / \sigma(R_{200c,\mathrm{phys}}, z)$ at the collapsed Eulerian radius $R_{200c,\mathrm{phys}}$. | Evaluates $\nu = \delta_c / \sigma(R_L, z)$ at the comoving **Lagrangian** radius $R_L = (3M/(4\pi\bar{\rho}_{m,0}))^{1/3}$ (`nu_def="lagrangian"`). | Diemer & Kravtsov (2015), *ApJ* 799, 108 ([arXiv:1407.4730](https://arxiv.org/abs/1407.4730), Eqs. 1, 9 & Table 3); Colossus `modelDiemer15fromM`; Asgari, Mead & Heymans (2023, [arXiv:2303.08752](https://arxiv.org/abs/2303.08752), §§3.1, 3.5). |
| 2 | Comoving vs. proper halo radius $R_{200c}$ / $r_s$ in $u(k r_s)$ | `hmf_unfw_bias.py:41-49, 307-328` and `satprofile/utils.py:80-96` compute **proper (physical)** $R_{200c,\mathrm{phys}} = (3M/(4\pi\cdot 200\,\rho_{\rm crit}(z)))^{1/3}$ and multiply $r_{s,\mathrm{phys}} = R_{200c,\mathrm{phys}}/c$ directly by **comoving** $k = (\ell + \delta_\ell)/\chi(z)$, omitting $(1+z)$. | Converts halo radius to **comoving** coordinates $R_{200c,\mathrm{com}} = (1 + z)\,R_{200c,\mathrm{phys}}$ (`comoving_radius=True`) so $q = k_{\rm com} r_{s,\mathrm{com}} = k_{\rm proper} r_{s,\mathrm{proper}}$. | Asgari, Mead & Heymans (2023, [arXiv:2303.08752](https://arxiv.org/abs/2303.08752), §3.5); Cooray & Sheth (2002, [astro-ph/0206508](https://arxiv.org/abs/astro-ph/0206508)). |
| 3 | `use_little_h=True` density units | `satprofile/utils.py:75, 93` divide $M_h$ (in $M_\odot/h$ when `use_little_h=True`) by physical $\rho$ (in $M_\odot/\mathrm{Mpc}^3$), causing 8.5–42% $h$-invariance errors in $\nu$ and $b_h$. | `galCIB.halo` divides $\rho_{\rm crit}$ and $\bar{\rho}_{m,0}$ by $h^2$ when `grid.use_little_h=True`, restoring $<10^{-12}$ $h$-invariance in both conventions. | `CosmologyGrid` unit contract (`GEMINI.md`). |

### 1.2 Quantitative Comparison (Concentration & $r_s$)

- Across $M \in [10^{10}, 10^{15}]\,M_\odot$, $z \in [0.01, 2.0]$ (`planck18`):
  - Legacy `c / Colossus(diemer15, original_params=True)` spans **`0.96×` to `3.14×`** (typically `~2.0×–3.1×` for galaxy and cluster masses; drops toward `~1.1×` only in the rare $M > 10^{14.5}\,M_\odot, z \ge 1.5$ corner).
    - $M = 10^{15}\,M_\odot, z = 0.01$: legacy `10.77` vs. Colossus `3.81` (`2.83×`).
    - $M = 3.16\times 10^{12}\,M_\odot, z = 1.0$: legacy `11.18` vs. Colossus `4.57` (`2.45×`).
  - Canonical `nu_def="lagrangian"` matches Colossus `diemer15(original_params=True)` to **`0.5%` median** (`< 3.2%` max across the grid due to CAMB BAO wiggles vs. Colossus's zero-baryon Eisenstein–Hu $n(k_R)$; `< 0.05%` max when matched to EH98 $n(k_R)$).
  - Combined with missing $(1+z)$, legacy $r_s$ at $z = 1, M \in [10^{12}, 10^{13}]\,M_\odot$ is **`4.65×–5.3×` too small** (`0.012 Mpc` vs. `0.056 Mpc` at $10^{12}\,M_\odot$).

### 1.3 Measured $C_\ell$ Impact (Zero Shot Noise, `test_end_to_end.py` Setup, `colossus planck18`)

Fractional change `(canonical / legacy_dopplercib - 1) × 100%`:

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

#### B. Realistic DESI ELG × Planck CIB (`gal=mixed ELG`, `cib=nfw`; Rocher+2023 fiducial `f_exp=0.317, tau_exp=5.22, lambda_NFW=0.0853`)

| Spectrum | Mode | $\ell=100$ | $\ell=300$ | $\ell=600$ | $\ell=1000$ | $\ell=1500$ | $\ell=1999$ |
|---|---|---:|---:|---:|---:|---:|---:|
| $C_{gg}$ | `nu=lagrangian` only | `-0.01%` | `-0.09%` | `-0.35%` | `-0.91%` | `-1.85%` | `-2.99%` |
| $C_{gg}$ | **canonical** (`lag` + `comoving`) | `-0.10%` | `-0.85%` | `-3.18%` | `-7.95%` | `-15.45%` | `-23.79%` |
| $C_{gI}$ 353 GHz | **canonical** | `-0.05%` | `-0.40%` | `-1.60%` | `-4.45%` | `-9.79%` | `-16.35%` |
| $C_{gI}$ 545 GHz | **canonical** | `-0.05%` | `-0.41%` | `-1.64%` | `-4.58%` | `-10.04%` | `-16.69%` |
| $C_{gI}$ 857 GHz | **canonical** | `-0.05%` | `-0.43%` | `-1.73%` | `-4.83%` | `-10.50%` | `-17.31%` |
| $C_{II}$ 353/545/857 | **canonical** | `0.00%` | `0.00%` | `-0.01 to -0.05%` | `-0.05 to -0.23%` | `-0.13 to -0.70%` | `-0.28 to -1.40%` |

### 1.4 Open Science Follow-Ups (Tracked for Milestone 5)

1. **`200m` vs. `200c` mass-definition mismatch:** Introduced in `DopplerCIB` commit `5ebdf04` (`hmf_unfw_bias.py:222, 377`), which switched HMF (`tinker08`) and halo bias (`tinker10`) to `200m` while leaving `r_delta` and DK15 `c_200c` on `200c`. Treating $M_{200m}$ as $M_{200c}$ shifts $r_s$ by ~3% at $z=1$, 6–7% at $z=0.5$, and 12–17% at $z=0$; must be harmonized before adding tSZ/kSZ gas profiles (`200c`/`500c`).
2. **DK15 calibration choice:** `galCIB.halo` currently implements Diemer & Kravtsov (2015) Table 3 (`original_params=True` in Colossus) with CAMB $d\ln P/d\ln k$. Decide in Milestone 5 whether to keep DK15 (2015) or upgrade to Colossus's updated DK15 / Diemer & Joyce (2019, `diemer19`) calibration with zero-baryon Eisenstein–Hu $n(k_R)$.
3. **Rocher+2023 (`arXiv:2306.06319`) ELG $\lambda_{\rm NFW}$ truncation convention:** Confirm whether $\lambda_{\rm NFW}$ rescales $r_s \to r_s/\lambda_{\rm NFW}$ at fixed $c$ (extending truncation radius to $R_{\rm max} = R_{200c}/\lambda_{\rm NFW}$, current behavior matching legacy `satprofile/default_models.py`) or keeps truncation at $R_{200c}$ ($c \to \lambda_{\rm NFW} c$).
