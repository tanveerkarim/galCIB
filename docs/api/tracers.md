# Tracers, Surveys & Radial Windows (`galCIB.tracers`)

Generalized `Tracer` abstraction (`GalaxyTracer`, `CIBTracer`, `MagnificationTracer`, `CMBLensingTracer`), `GalaxySurvey`, and probe-agnostic radial window kernels.

```{eval-rst}
.. automodule:: galCIB.tracers
   :members:
   :show-inheritance:
```

## Module Constants

| Name | Value | Meaning |
|---|---|---|
| `PLANCK_CIB_COLOR_CORRECTIONS` | `{100.0: 1.076, 143.0: 1.017, 217.0: 1.119, 353.0: 1.097, 545.0: 1.068, 857.0: 0.995}` | Planck HFI CIB color-correction factors ($\nu I_\nu = \mathrm{const}$, Maniyar+2021 p. 9). |
| `VALID_MATTER_MODELS` | `('halo_model', 'halofit')` | Supported matter power-spectrum models for lensing tracers. |
