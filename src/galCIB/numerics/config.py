"""Numerical precision and runtime configuration helpers for JAX."""

import jax


def enable_x64() -> None:
    """Enable 64-bit floating-point precision in JAX.

    Halo-model integrals (spanning many orders of magnitude in halo mass and
    wavenumber), Limber projections, and covariance linear algebra require
    ``float64`` precision. Call once at startup or before constructing grids.
    """
    jax.config.update("jax_enable_x64", True)
