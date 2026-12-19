"""Pure-JAX numerical primitives (precision, quadrature, special functions, interpolation).

Importing this module enables 64-bit JAX precision (``jax_enable_x64=True``)
so halo-model quadratures, special functions, and linear algebra run in
``float64`` by default.
"""

from .config import enable_x64
from .interp import Interp1DWeights, apply_interp1d, interp1d, precompute_interp1d
from .quadrature import simpson_integrate, simpson_weights, tail_simpson_weights
from .special import lambertw0, sici

enable_x64()

__all__ = [
    "enable_x64",
    "simpson_weights",
    "simpson_integrate",
    "tail_simpson_weights",
    "lambertw0",
    "sici",
    "Interp1DWeights",
    "precompute_interp1d",
    "apply_interp1d",
    "interp1d",
]
