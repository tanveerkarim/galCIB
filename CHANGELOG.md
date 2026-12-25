# Changelog

All notable changes to `galCIB` will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versioning follows [PEP 440](https://peps.python.org/pep-0440/).

## [Unreleased]

### Planned for `v1.0.0`
- Finalize `LICENSE` terms (deferred during `v1.0.0b1` beta; All Rights Reserved in the interim).
- Streamline and declutter `README.md` and `examples/*.ipynb` tutorials.
- Unit 2 API UX polishes (`GalaxySurvey` 0D `mag_alpha` / unnormalized `pz` warning, `ModelRegistry.clone()`).
- Optional canonical `HaloModel.predict()` regression snapshot (`F6`), Read the Docs dependency pinning (`M3`), and CI docs-build check.

## [1.0.0b1] - 2026-12-25

First public beta of the pure-JAX `galCIB` halo-model package.

### Added
- **Pure-JAX halo-model stack (M1–M5):**
  - `galCIB.cosmology`: direct CAMB backend (zero Colossus dependency) with Astropy `Planck18` massive neutrinos ($\sum m_\nu = 0.06\,\mathrm{eV}$) and immutable `CosmologyGrid` pytrees.
  - `galCIB.numerics` & `galCIB.params`: pure-JAX quadratures, special functions, interpolators, `ModelRegistry`/`ModelSpec`/`ParamSpec`, and YAML/JSON config I/O.
  - `galCIB.halo`: canonical Lagrangian DK15 $\nu(R_L)$ + comoving $R_\Delta$, harmonized `mass_def="200m"`, differentiable HK03/BN98 NFW mass-definition converter (`200m ↔ 200c ↔ 500c ↔ vir`), and Rocher+2023 mixed/NFW/exponential satellite profiles.
  - `galCIB.physics.galaxy` & `galCIB.physics.cib`: pure-JAX HODs (`DESI-ELG`, `GHOD`, `Zheng05` with strict conformity), M21/Y23 SFR & TW10 SHMF, M21/Y23 SEDs & observed-frame Planck HFI bandpasses, differential emissivity, and summary observables.
  - `galCIB.tracers` & `galCIB.powerspectra`: generalized `Tracer` abstraction (`GalaxyTracer`, `CIBTracer`, `MagnificationTracer`, `CMBLensingTracer`), `GalaxySurvey`, radial windows, 3D $P_{XY}(k, z)$ (`hmalpha=0.7`, Mead+2021 §4.3 low-$k$ damping, Option B cross-1h, Option `ii-clean` halofit pairing), and Limber $C_{XY}(\ell)$ with Maniyar+2021 color-correction order.
  - `galCIB.model` & `galCIB.inference`: high-level `HaloModel` forward engine, stateless bandpower projection, preconditioned Cholesky Gaussian log-likelihood, and exact `jax.hessian`/Jacobian Fisher matrices.
- **Plotting, Tutorials & Documentation:**
  - `galCIB.plotting` with lazy `matplotlib` imports (optional `plot` extra).
  - Five pre-executed tutorial notebooks in `examples/` and smoke tests (`test/test_examples_smoke.py`, `scripts/check_examples.py`).
  - Sphinx + `myst-nb` (`furo`) Read the Docs site (`.readthedocs.yaml`, `docs/`) covering user guides, rendered tutorials, and full `galCIB.__all__` API reference.
- **Packaging & Citation:**
  - Added PEP 561 `src/galCIB/py.typed`, `CITATION.cff`, `plot` optional extra, `classifiers`, `keywords`, and `[project.urls]` in `pyproject.toml`.

### Changed / Removed (Breaking vs. `0.1.0`)
- Switched canonical defaults to `use_little_h=False` ($\mathrm{cMpc}$, $\mathrm{cMpc}^{-1}$, $M_\odot$), comoving coordinates, massive neutrinos active (`use_cb=True` for halo collapse & baryonic accretion; total matter for background & lensing), `mass_def="200m"`, `halo_convention="canonical"`, `hmalpha=0.7` + `one_halo_damping=True`, `include_cross_cen_cen=False`, `limber_offset=0.5`, and `color_correct_shot_noise=True`.
- Removed legacy pre-JAX NumPy modules (`clustering/`, `satprofile/`, `galaxy/`, `cib/`, `survey/`, `analysis/`, `powerspectra/{pk,utils}.py`, `utils/`) and legacy `notebooks/*.ipynb`.
- Package `__version__` is now derived dynamically from `importlib.metadata` with `"1.0.0b1"` fallback.
