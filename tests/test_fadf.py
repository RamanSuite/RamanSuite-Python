"""The Python Faddeeva function must match MATLAB's raman.util.fadf.

Reference values come from tools/make_fadf_reference.m, run in MATLAB.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import wofz

from ramansuite.util.fadf import fadf

DATA = Path(__file__).parent / "data" / "fadf_reference.csv"


@pytest.fixture(scope="module")
def reference():
    d = np.loadtxt(DATA, delimiter=",", skiprows=1)
    return d[:, 0] + 1j * d[:, 1], d[:, 2] + 1j * d[:, 3]


def test_matches_matlab(reference):
    z, w_matlab = reference
    w = fadf(z)
    scale = np.maximum(np.abs(w_matlab), 1e-300)
    rel = np.abs(w - w_matlab) / scale
    assert np.all(np.isfinite(w))
    assert rel.max() < 1e-12, f"worst relative difference {rel.max():.3g} at z={z[rel.argmax()]}"


def test_close_to_scipy(reference):
    # an independent check of the formulas themselves: the MATLAB file claims ~1e-13
    z, _ = reference
    rel = np.abs(fadf(z) - wofz(z)) / np.abs(wofz(z))
    assert rel.max() < 1e-11


def test_shapes_and_input_untouched():
    z = np.array([[0.5 - 0.2j, 9 + 1j], [0.001 + 0.0j, 3 + 0.001j]])
    before = z.copy()
    w = fadf(z)
    assert w.shape == z.shape
    assert np.array_equal(z, before)
    assert isinstance(fadf(1 + 1j), complex)
    assert fadf(np.array([], dtype=complex)).shape == (0,)
    assert fadf(np.array(0.3 + 0.4j)) == pytest.approx(complex(wofz(0.3 + 0.4j)), rel=1e-12)
