# Power Spectra (`galCIB.powerspectra`)

3D 1-halo / 2-halo power spectra with Mead+2021 §4.3 low-$k$ damping, Option B cross-1h rules, massive-$\nu$ pairing, and Limber angular projection $C_{XY}(\ell)$.

```{eval-rst}
.. automodule:: galCIB.powerspectra
   :members:
   :show-inheritance:
```

## Module Constants

| Name | Value | Meaning |
|---|---|---|
| `DEFAULT_HMALPHA` | `0.7` | Default 1h–2h transition smoothing exponent (Yan+2023 / HMCode). |
| `DEFAULT_LIMBER_OFFSET` | `0.5` | Default extended Limber offset ($k = (\ell + 0.5) / \chi(z)$). |
| `VALID_CIB_UNITS` | `('Jy/sr', 'MJy/sr')` | Supported CIB surface-brightness units. |
| `VALID_DECOMPOSITIONS` | `('halo_model', 'nonlinear_field')` | Supported 3D power-spectrum decomposition modes. |
| `VALID_INTERP_MODES` | `('log_log', 'lin_logk', 'lin_k')` | Supported Limber $P(k, z)$ interpolation modes. |
| `VALID_OOB_POLICIES` | `('zero', 'clamp', 'raise')` | Out-of-bounds $k$ policy during Limber projection. |
