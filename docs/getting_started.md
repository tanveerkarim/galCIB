# Getting Started

## Installation

`galCIB` requires Python **≥ 3.10**. Core runtime dependencies are strictly limited to `astropy`, `camb`, `jax`, `numpy`, `pyyaml`, and `scipy` (keeping `matplotlib` and Sphinx out of runtime requirements).

### Using `uv` (recommended)

```bash
# Core CPU-only JAX environment
uv sync

# Add CUDA 12 GPU support (e.g., Perlmutter A100 nodes)
uv sync --extra cuda12

# Add Sphinx documentation tools (furo, myst-nb, sphinx-copybutton)
uv sync --extra docs

# Add development tools (pytest, ruff, matplotlib, jupyter, healpy)
uv sync --dev
```

### Using `pip`

```bash
pip install -e .
pip install -e ".[cuda12]"    # GPU support
pip install -e ".[docs]"      # Sphinx documentation
pip install matplotlib        # Optional, required only for galCIB.plotting
```

### Floating-Point Precision

Always enable 64-bit precision before constructing grids or evaluating halo-model integrals, Limber projections, or covariance linear algebra:

```python
from galCIB import enable_x64

enable_x64()
```

---

## Minimal Quickstart

The example below mirrors [Tutorial 01 (`01_quickstart_halomodel.ipynb`)](tutorials/01_quickstart_halomodel.ipynb). It uses the canonical defaults: Astropy `Planck18` with massive neutrinos ($\sum m_\nu = 0.06\,\mathrm{eV}$), `use_little_h=False` ($\mathrm{cMpc}$, $\mathrm{cMpc}^{-1}$, $M_\odot$), `mass_def="200m"`, `hmalpha=0.7` with Mead+2021 §4.3 low-$k$ damping, and Option B cross 1-halo pairing.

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

# 1. Fixed-cosmology CAMB grid (dlog10Mh = 0.05 dex resolves the DESI-ELG cutoff)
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

# 3. Build HaloModel and predict spectra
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
    fixed_params={"cib.eta_max": 1.0},  # breaks degeneracy with cib.log10L0
)
preds = model.predict()

# 4. Inspect radial kernels & power spectra (lazy matplotlib import)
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

## YAML & JSON Configuration Serialization

`HaloModel` configurations serialize cleanly to YAML or JSON (including named parameters, fixed overrides, model selections, and optional `ell` grids) without storing heavy cosmology arrays or survey data tables:

```python
model.save_config("elg_cib.yaml", include_ell=True)
reloaded = HaloModel.load_config(
    "elg_cib.yaml",
    cosmology=grid,
    galaxy_surveys=elg_survey,
    cib_sed_provider=bp,
)
```

Lower-level helpers `galCIB.params.save_config` and `galCIB.params.load_config` expose the same serialization layer for custom pipelines.
