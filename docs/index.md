# galCIB Documentation

**`galCIB`** is a pure-JAX, differentiable halo-model cosmology package for computing 3D power spectra $P_{XY}(k, z)$, projected angular power spectra $C_{XY}(\ell)$, Fisher matrices, and HMC/NUTS posteriors for galaxies, the Cosmic Infrared Background (CIB), magnification bias ($\mu$), and CMB lensing ($\kappa$).

Built on a direct CAMB backend (zero Colossus dependency) with a generalized `Tracer` abstraction and self-describing `ModelRegistry`, `galCIB` runs in `float64` on both CPU and GPU (CUDA 12) and is architected to extend cleanly to continuous gas-profile tracers such as tSZ and kSZ (`galhalo`).

```{toctree}
:maxdepth: 2
:caption: User Guide

getting_started
physics_conventions
LEGACY_PHYSICS_LEDGER
gpu_hmc
```

```{toctree}
:maxdepth: 2
:caption: Tutorials

tutorials/index
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/index
```

## Quick Links

- **Getting Started:** Install `galCIB` (CPU or `cuda12`), build a `CosmologyGrid`, and run your first `HaloModel` prediction.
- **Physics & Conventions:** Canonical unit, coordinate, massive-neutrino, `200m` mass-definition, `hmalpha=0.7` + Mead+2021 §4.3 damping, Option B cross-1h, and color-correction defaults.
- **Tutorials:** Five pre-executed notebooks rendered directly from `examples/`.
- **API Reference:** Complete documentation of every public module and `galCIB.__all__` symbol.
- **Perlmutter GPU & HMC:** Benchmarks, `jax.vmap` batching, and BlackJAX/NumPyro integration guides.
