"""Regression guard on the pure-JAX gal x CIB agreement with DopplerCIB.

Uses ``test/reference/run_galxcib.py`` (pure JAX + direct CAMB backend, zero
Colossus) with ``preset="planck18_massless"`` (``Om0=0.31110``) against
``DopplerCIB`` (Astropy ``Om0=0.30966``) on shared inputs in
``test/reference/inputs/``.

``THEORY_VALIDATION.md`` §3b closed this comparison at 0.27%, with the residual
fully accounted for by ``Om0=0.31110`` vs ``0.30966`` entering the baryon
accretion rate. Tolerances here are set just outside that: 1% on normalisation
and 0.1% on flatness in ell and frequency.

Flatness is the stricter and more informative assertion. A normalisation shift
can come from a convention (and one does); an ell- or nu-dependent drift cannot,
so it would mean the halo model itself had changed.

Skipped when either ``data/cl_galxcib_dopplercib_planck.npz`` or
``data/plin_unit_Mpc_DopplerCIB.p`` is absent -- regenerate the reference
output with::

    python test/reference/gen_galxcib_reference.py

which requires ``../DopplerCIB`` checked out alongside this repo.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REF_DIR = Path(__file__).resolve().parent / "reference"
sys.path.insert(0, str(REF_DIR))

import run_galxcib as R  # noqa: E402

pytestmark = pytest.mark.skipif(
    not R.REFERENCE.exists() or not R.PK_REFERENCE.exists(),
    reason=(
        f"missing {R.REFERENCE.name} or {R.PK_REFERENCE.name}; "
        "see test/reference/gen_galxcib_reference.py"
    ),
)


@pytest.fixture(scope="module")
def ratios():
    return R.compare(verbose=False)


@pytest.mark.parametrize("nu", R.NU_OBS)
@pytest.mark.parametrize("term", ["1h", "2h", "tot"])
def test_normalisation_within_1pct(ratios, nu, term):
    r = ratios[("shared", nu)]
    med = np.median(r[term][r["sel"]])
    assert abs(med - 1.0) < 0.01, f"{term} at {nu} GHz: median ratio {med:.4f}"


@pytest.mark.parametrize("nu", R.NU_OBS)
@pytest.mark.parametrize("term", ["1h", "2h"])
def test_flat_in_ell(ratios, nu, term):
    """The ratio must not drift with scale -- that is the shape check."""
    r = ratios[("shared", nu)][term]
    spread = r.max() / r.min() - 1.0
    assert spread < 1e-3, f"{term} at {nu} GHz drifts {spread:.2%} across ell"


@pytest.mark.parametrize("term", ["1h", "2h", "tot"])
def test_flat_in_frequency(ratios, term):
    """A frequency-dependent residual would point at the SED or colour terms."""
    med = np.array([np.median(ratios[("shared", nu)][term]
                              [ratios[("shared", nu)]["sel"]])
                    for nu in R.NU_OBS])
    assert med.max() / med.min() - 1.0 < 1e-3, f"{term} spread across nu: {med}"
