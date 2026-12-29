"""fit_set must fit a series the way MATLAB's fitSet does.

Reference: tests/data/fitset_reference.json, from tools/make_fitset_reference.m.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ramansuite.fit import Model, fit_set
from ramansuite.spectrum import Spectrum
from ramansuite.spectrum_set import SpectrumSet

REF = json.loads((Path(__file__).parent / "data" / "fitset_reference.json").read_text())


def vec(s):
    return np.array([float(v) for v in s.split(",")]) if s else np.zeros(0)


def the_set():
    x = vec(REF["x"])
    T = vec(REF["T"])
    Y = vec(REF["Y"]).reshape((T.size, x.size), order="F")
    sp = [Spectrum(x, Y[k], name=f"S_{int(t)}K", meta={"Temperature": float(t)})
          for k, t in enumerate(T)]
    return SpectrumSet(sp, name="series")


def the_model():
    M = Model()
    M = M.add("lorentzian", label="p1", p0=[196, 700, 9], lower=[185, 0, 1], upper=[205, np.inf, 40])
    M = M.add("lorentzian", label="p2", p0=[328, 350, 12], lower=[315, 0, 1], upper=[340, np.inf, 40])
    return M.add("linear", label="bg")


ARGS = {"descending_previous": dict(order="descending"),
        "asis_model": dict(seed="model"),
        "follow_outward": dict(order="outward", bounds="follow"),
        "custom_order": dict(order=[4, 1, 3])}  # MATLAB [5 2 4]


@pytest.mark.parametrize("run", REF["runs"], ids=[r["name"] for r in REF["runs"]])
def test_fit_set_matches_matlab(run):
    F = fit_set(the_set(), the_model(), range=(160, 440), **ARGS[run["name"]])
    assert F.order.tolist() == vec(run["order"]).astype(int).tolist()
    assert F.ok.astype(int).tolist() == vec(run["ok"]).astype(int).tolist()
    assert "|".join(F.errors) == run["errors"]

    P = F.param_table()
    cols = run["paramCols"].split(",")
    assert list(P.columns) == cols
    num = [c for c in cols if c != "Name"]
    got = P[num].to_numpy(dtype=float)
    want = vec(run["params"]).reshape(got.shape, order="F")
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=2e-5)

    np.testing.assert_allclose(F.gof_table()["R2"].to_numpy(dtype=float), vec(run["R2"]),
                               rtol=1e-8, equal_nan=True)
    K = F.peak_table()
    assert ",".join(K["Term"]) == run["peakTerm"]
    np.testing.assert_allclose(K["Temperature"], vec(run["peakT"]))
    np.testing.assert_allclose(K["Centre"], vec(run["Centre"]), rtol=1e-6)
    np.testing.assert_allclose(K["FWHM"], vec(run["FWHM"]), rtol=1e-5)


def test_series_tables_and_trend(tmp_path):
    F = fit_set(the_set(), the_model(), range=(160, 440), order="ascending")
    x, y, e, xl, yl = F.trend("p1", "Centre")
    # rows stay in the set's order (as in MATLAB), whatever order they were fitted in
    # (at 300 K the peak sits on its 185 lower bound, so that error is NaN, as in MATLAB)
    assert xl == "Temperature" and sorted(x) == [11, 40, 80, 160, 240, 300]
    assert np.isnan(e[x == 300]).all() and np.all(e[x != 300] > 0)
    x2, y2, e2, _, _ = F.trend("p1.xc")
    assert y2.size == 6
    files = F.write(tmp_path)
    assert len(files) == 3 and all(Path(f).exists() for f in files)


def test_a_failed_spectrum_keeps_its_row():
    S = the_set()
    s = S.get(2)
    S = S.set(2, s.with_y(np.full(s.n, np.nan)))
    F = fit_set(S, the_model(), range=(160, 440))
    assert not F.ok[2] and F.ok.sum() == 5
    assert "usable points" in F.errors[2]
    assert np.isnan(F.gof_table()["R2"][2])
