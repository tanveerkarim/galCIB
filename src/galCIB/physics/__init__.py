"""Pure-JAX probe astrophysics models (decoupled from survey geometry).

Houses domain-specific astrophysical models for each cosmological probe:

- ``galaxy``: Halo Occupation Distribution (HOD) models, central–satellite
  conformity pair moments, angular ``dn / (dz ddeg^2)`` scaling, and summary
  observables.
- ``cib``: Star-formation rate (SFR), subhalo mass function (SHMF), dust SEDs,
  emissivity, and CIB observables.
- ``tsz`` / ``ksz`` *(future)*: Thermal and kinetic Sunyaev–Zel'dovich gas
  pressure and electron-density profiles.
"""

from . import cib, galaxy

__all__ = ["cib", "galaxy"]
