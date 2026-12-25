# High-Level Model & Inference (`galCIB.model`, `galCIB.inference`)

## `HaloModel` (`galCIB.model`)

```{eval-rst}
.. automodule:: galCIB.model
   :members:
   :show-inheritance:
```

## Bandpowers, Likelihood & Fisher Matrices (`galCIB.inference`)

```{eval-rst}
.. automodule:: galCIB.inference
   :members:
   :show-inheritance:
```

## Module Constants (`galCIB.inference`)

| Name | Value | Meaning |
|---|---|---|
| `DEFAULT_RCOND` | `1e-12` | Default relative eigenvalue threshold for Fisher diagnostics. |
| `DEFAULT_SYM_RTOL` | `1e-8` | Default symmetry tolerance for covariance/Fisher matrices. |
| `VALID_JAC_MODES` | `('fwd', 'rev')` | Supported JAX Jacobian modes (`jacfwd` / `jacrev`). |
| `VALID_PRECONDITIONERS` | `('diag', 'none')` | Supported covariance preconditioning strategies. |
