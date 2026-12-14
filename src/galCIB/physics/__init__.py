"""Pure-JAX probe astrophysics models (decoupled from survey geometry).

Houses domain-specific astrophysical models for each cosmological probe:

- ``galaxy``: Halo Occupation Distribution (HOD) models, central–satellite
  conformity pair moments, angular ``dn / (dz ddeg^2)`` scaling, and summary
  observables.
- ``cib`` *(Milestone 2c)*: Star-formation rate, dust SED, subhalo emissivity.
- ``tsz`` / ``ksz`` *(future)*: Thermal and kinetic Sunyaev–Zel'dovich gas
  pressure and electron-density profiles.
"""

from . import galaxy

__all__ = ["galaxy"]
