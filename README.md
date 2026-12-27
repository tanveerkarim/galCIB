# galCIB

[![Tests](https://github.com/tanveerkarim/galCIB/actions/workflows/test.yml/badge.svg)](https://github.com/tanveerkarim/galCIB/actions/workflows/test.yml)
[![Build](https://github.com/tanveerkarim/galCIB/actions/workflows/build.yml/badge.svg)](https://github.com/tanveerkarim/galCIB/actions/workflows/build.yml)
[![Lint](https://github.com/tanveerkarim/galCIB/actions/workflows/lint.yml/badge.svg)](https://github.com/tanveerkarim/galCIB/actions/workflows/lint.yml)
[![Docs](https://github.com/tanveerkarim/galCIB/actions/workflows/docs.yml/badge.svg)](https://tanveerkarim.com/galCIB/)
![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue)
[![Release](https://img.shields.io/github/v/release/tanveerkarim/galCIB?include_prereleases)](https://github.com/tanveerkarim/galCIB/releases)

**Differentiable pure-JAX halo-model cosmology for 3D $P_{XY}(k, z)$, projected Limber $C_{XY}(\ell)$, Fisher forecasts, and HMC/NUTS inference.**

`galCIB` computes galaxy, Cosmic Infrared Background (CIB), magnification-bias ($\mu$), and CMB lensing ($\kappa$) auto- and cross-power spectra in pure, vectorized, `float64` JAX. Built on a direct CAMB backend with a generalized `Tracer` abstraction, it is designed for gradient-based inference.

---

## Key Features

- **Pure-JAX halo model (`galCIB.halo`, `galCIB.physics`):** Differentiable Diemer & Kravtsov (2015) concentrations, Tinker+2008 HMF & Tinker+2010 bias, exact Hu & Kravtsov (2003) / Bryan & Norman (1998) NFW mass-definition conversion (`200m ↔ 200c ↔ 500c ↔ vir`), Rocher+2023 mixed ELG profiles, pure-JAX HODs (`DESI-ELG`, `GHOD`, `Zheng05` with strict conformity support), and Maniyar+2021 / Yan+2023 CIB SFR, SED, and emissivity models.
- **Generalized `Tracer` & power-spectrum layer (`galCIB.tracers`, `galCIB.powerspectra`):** Unified `GalaxyTracer`, `CIBTracer`, `MagnificationTracer`, and `CMBLensingTracer` interfaces supporting multi-bin surveys, custom continuous-profile tracers, 1h–2h smoothing with Mead+2021 §4.3 low-$k$ damping, and Limber projection with exact bandpass color corrections.
- **High-level inference (`galCIB.model`, `galCIB.inference`):** Named dot-namespaced parameters via `HaloModel`, YAML/JSON configuration round-trips, stateless bandpower projection, preconditioned Cholesky Gaussian log-likelihoods, and exact `jax.hessian` / Jacobian Fisher matrices.
- **Lazy plotting (`galCIB.plotting`):** Optional astronomer-friendly helpers (`plot_windows`, `plot_cls`, `plot_profiles`, `plot_fisher_ellipse`) with lazy `matplotlib` imports so plotting stays out of core runtime dependencies.

---

## Installation

Requires Python **≥ 3.10**. Core runtime dependencies are `astropy`, `camb`, `jax` (CPU by default), `numpy`, `pyyaml`, and `scipy`.

```bash
# Editable install with uv (CPU JAX by default)
uv sync

# Optional: CUDA 12 GPU extra (e.g., Perlmutter A100 nodes)
uv sync --extra cuda12

# Optional: documentation build stack (Sphinx, myst-nb, furo)
uv sync --extra docs

# Optional: development tools (pytest, ruff, matplotlib, jupyter, healpy)
uv sync --dev
```

Or with `pip`:

```bash
pip install -e .
pip install -e ".[cuda12]"    # GPU support
pip install -e ".[docs]"      # Sphinx documentation
pip install matplotlib        # Required only for galCIB.plotting
```

---

## Quickstart

This minimal example mirrors [`examples/01_quickstart_halomodel.ipynb`](examples/01_quickstart_halomodel.ipynb) using the canonical defaults (Astropy `Planck18` with $\sum m_\nu = 0.06\,\mathrm{eV}$, physical $h$-free comoving units `use_little_h=False`, and `dlog10Mh = 0.05 dex` to resolve the DESI ELG central cutoff):

```python
import pickle
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from galCIB import (
    Cosmology,
    GalaxySurvey,
    HaloModel,
    cib_window,
    cmb_lensing_window,
    enable_x64,
    galaxy_window,
    magnification_window,
    normalize_pz,
    plot_cls,
    plot_windows,
)
from galCIB.physics.cib.emissivity import evaluate_cib_emissivity
from galCIB.physics.cib.observables import mean_emissivity
from galCIB.physics.cib.sed import load_planck_bandpasses
from galCIB.physics.cib.sfr import SFR_REGISTRY

enable_x64()

# 1. Fixed-cosmology CAMB grid (Astropy Planck18, sum m_nu = 0.06 eV, h-free)
z_grid = np.linspace(0.05, 4.0, 29)
k_grid = np.logspace(-3, 1, 70)
Mh_grid = np.logspace(8, 15, 141)
grid = Cosmology(z_grid, k_grid, Mh_grid, use_little_h=False).to_jax_grid()

# 2. Load galaxy n(z) and Planck HFI bandpasses
repo = Path(".")
with (repo / "data/minimal/gal/dndz_extended.p").open("rb") as fh:
    elg_raw = pickle.load(fh)
dndz = np.interp(z_grid, elg_raw["zrange"], np.mean(elg_raw["dndz"], axis=0), left=0.0, right=0.0)
elg_pz = normalize_pz(grid, jnp.asarray(dndz))
elg_survey = GalaxySurvey(
    pz=elg_pz,
    mag_alpha=jnp.full_like(elg_pz, 2.225),
    dndz_per_deg2=1200.0 * elg_pz,
    Ntot_deg2=jnp.asarray(1200.0),
    name="elg",
)
bp = load_planck_bandpasses(
    repo / "data/minimal/filters", nu_obs=(353.0, 545.0, 857.0), n_quad=512
)

# 3. Construct HaloModel & predict angular power spectra
ell = np.geomspace(30.0, 2000.0, 24)
model = HaloModel(
    grid,
    ell,
    galaxy_surveys=elg_survey,
    cib_sed_provider=bp,
    include_cmb_lensing=True,
    color_correction="planck",
    cib_sfr="M21",
    cib_sed="Y23",
    cib_ncen_ir="Zheng05",
    fixed_params={"cib.eta_max": 1.0},  # Break degeneracy with cib.log10L0
)
preds = model.predict()

# 4. Optional quick plots (lazy matplotlib import)
emiss = evaluate_cib_emissivity(
    grid,
    bp,
    sfr_model="M21",
    sed_model="Y23",
    sfr_params={**SFR_REGISTRY.get_spec("M21").defaults(), "eta_max": 1.0},
    ncen_ir="Zheng05",
)
plot_windows(
    grid,
    {
        "ELG W_g": galaxy_window(grid, elg_survey.pz),
        "Mag W_mu": magnification_window(grid, elg_survey.pz, mag_alpha=2.225),
        "CMB kappa": cmb_lensing_window(grid),
        "CIB 545": cib_window(grid, mean_emissivity(grid, emiss))[1],
    },
    normalize=True,
)
plot_cls(preds[("elg", "elg")], show_components=True, ell_factor=2)
```

---

## Canonical Physics & Conventions

All pure-JAX defaults follow the canonical contract documented in [`docs/LEGACY_PHYSICS_LEDGER.md`](docs/LEGACY_PHYSICS_LEDGER.md) and validated historically in [`THEORY_VALIDATION.md`](THEORY_VALIDATION.md):

| Aspect | Canonical Default | Notes / Legacy Parity |
|---|---|---|
| **Units & coordinates** | `use_little_h=False` ($\mathrm{cMpc}$, $\mathrm{cMpc}^{-1}$, $M_\odot$), comoving everywhere | Proper $\rho_{\rm crit}(z)$ and observed-frame $S_{\rm eff}$ isolated explicitly; `use_little_h=True` emits `UserWarning`. |
| **Cosmology & massive $\nu$** | Astropy `Planck18` ($\sum m_\nu = 0.06\,\mathrm{eV}$, $\Omega_{m,0}\approx 0.31107$, $\Omega_{cb,0}=0.30966$) | `use_cb=True` (CDM+baryons) for halo collapse & baryonic accretion; total matter for background $E(z)$ & lensing. `preset="planck18_massless"` available. |
| **Halo structure & mass def** | `halo_convention="canonical"`, harmonized `mass_def="200m"` | Lagrangian DK15 $\nu(R_L)$, comoving $R_\Delta$, exact differentiable HK03/BN98 conversion (`200m ↔ 200c ↔ 500c ↔ vir`). Pass `halo_convention="legacy_dopplercib"` for legacy parity. |
| **3D 1h–2h transition & damping** | `hmalpha=0.7`, `one_halo_damping=True` (Mead+2021 §4.3) | Suppresses the low-$k$ white-noise tail (`k_*` from $\sigma_{8,\mathrm{cb}}(z)$); Yan+2023 did not include this damping. Pass `hmalpha=1.0, one_halo_damping=False` for undamped `P_1h + P_2h`. |
| **1-halo pairing rules** | Option B (`include_cross_cen_cen=False`); discrete auto excludes `cen–cen` self-pairs | Central cross-overlap absorbed into free cross shot noise $S^{g\nu}$. Pass `include_cross_cen_cen=True` for `DopplerCIB` Eq. A13 parity. |
| **CIB color corrections** | `color_correct_shot_noise=True` (Maniyar+2021 order); `color_correction=None` opt-in | Pass `color_correction="planck"` on `CIBTracer`/`HaloModel` for Planck HFI bands ($\nu I_\nu = \mathrm{const}$). |
| **Limber wavenumber** | Extended Limber $k = (\ell + 0.5) / \chi(z)$ (`limber_offset=0.5`) | Pass `limber_offset=0.0` for `DopplerCIB` parity. |

---

## Tutorials

Five executed, RTD-ready notebooks live under [`examples/`](examples/):

| Notebook | Topic |
|---|---|
| [`01_quickstart_halomodel.ipynb`](examples/01_quickstart_halomodel.ipynb) | End-to-end DESI ELG × Planck CIB × CMB lensing `HaloModel`, plotting, and YAML/JSON round-trip |
| [`02_halo_physics_and_mass_defs.ipynb`](examples/02_halo_physics_and_mass_defs.ipynb) | Canonical `200m` structure, HK03/BN98 mass-def conversion, mixed profiles, 3D damping & $h$-invariance |
| [`03_custom_models_and_tracers.ipynb`](examples/03_custom_models_and_tracers.ipynb) | Tomographic multi-bin surveys, custom HOD/profile registration, and continuous tSZ-like `Tracer` |
| [`04_autodiff_fisher_and_hmc.ipynb`](examples/04_autodiff_fisher_and_hmc.ipynb) | Exact `jax.jacfwd` responses, Cholesky Fisher forecasts, leapfrog HMC demo, BlackJAX & NumPyro recipes |
| [`05_jit_vmap_and_gpu.ipynb`](examples/05_jit_vmap_and_gpu.ipynb) | JIT caching vs. warm execution, `jax.vmap` batching, and Perlmutter A100 GPU benchmark suite |

---

## Perlmutter A100 GPU Benchmarks

See [`jobs/gpu_bench/README.md`](jobs/gpu_bench/README.md) for the ready-to-launch `float64` GPU benchmark suite measuring initialization, JIT compilation, warm forward evaluation, `jax.value_and_grad`, `jax.jacfwd`, and `jax.vmap` chain batching on NERSC Perlmutter A100 nodes (with single-core CPU reference timings).

---

## Development & Testing

On shared CPU login nodes, keep JAX/BLAS single-threaded and bounded with `timeout`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

# Tests & lint
timeout 600 .venv/bin/pytest -q
.venv/bin/ruff check src/ test/

# Build Sphinx documentation locally (warnings treated as errors)
timeout 300 .venv/bin/sphinx-build -W -b html docs docs/_build/html
```

Verify the tutorial notebooks in headless mode via `python scripts/check_examples.py`.

---

## References & Citations

Key papers underpinning `galCIB`:

- **Doppler–CIB halo-model framework:** Maniyar, Ferraro & Schaan (2022), `arXiv:2204.05299` (`literature/doppler-cib-2204.05299v1.pdf`)
- **CIB halo model & color corrections:** Maniyar, Béthermin & Lagache (2021), *A&A* 645, A40 (`arXiv:2006.16329`)
- **Parametric CIB SED & `hmalpha`:** Yan, Maniyar & van Waerbeke (2023), `arXiv:2310.10848`
- **DESI ELG HOD & mixed profiles:** Rocher et al. (2023), *JCAP* 10, 016 (`arXiv:2306.06319`)
- **HMCode-2020 low-$k$ 1-halo damping:** Mead, Brieden, Tröster & Heymans (2021), *MNRAS* 502, 1401 (`arXiv:2009.01858`)
- **HMF & halo bias:** Tinker et al. (2008), *ApJ* 688, 709; Tinker et al. (2010), *ApJ* 724, 878
- **Concentration & mass definitions:** Diemer & Kravtsov (2015), *ApJ* 799, 108; Hu & Kravtsov (2003), *ApJ* 584, 702; Bryan & Norman (1998), *ApJ* 495, 80
- **Massive-neutrino halo bias:** Castorina et al. (2014), *JCAP* 02, 049; Costanzi et al. (2013), *JCAP* 12, 012
