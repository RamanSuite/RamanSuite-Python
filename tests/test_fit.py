"""fit_spectrum must find what MATLAB's fitSpectrum finds.

Reference: tests/data/fit_reference.json, from tools/make_fit_reference.m.
The two sides use different solver code (scipy's trust-region reflective vs
MATLAB's lsqnonlin), so the parameters are compared against their own
standard errors: they must agree far inside one error bar.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fit_cases import kwargs_for, model_for, vec  # noqa: E402

from ramansuite.fit import Monitor, FitCancelled, fit_spectrum  # noqa: E402
from ramansuite.spectrum import Spectrum  # noqa: E402

REF = json.loads((Path(__file__).parent / "data" / "fit_reference.json").read_text())
CASES = {c["name"]: c for c in REF["cases"]}
# MATLAB's lsqnonlin stalls on this one (exit flag 0, R2 0.65, peaks left at
# their starts); it is checked on what the option promises instead.
STALLED_IN_MATLAB = {"background_le"}


def fit(name):
    c = CASES[name]
    s = Spectrum(vec(c["x"]), vec(c["y"]), name=name)
    return c, fit_spectrum(s, model_for(name), **kwargs_for(c["args"]))


def close(a, b, rtol, atol=0.0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b)), (a, b)
    ok = ~np.isnan(b)
    np.testing.assert_allclose(a[ok], b[ok], rtol=rtol, atol=atol)


@pytest.mark.parametrize("name", sorted(set(CASES) - STALLED_IN_MATLAB))
def test_fit_matches_matlab(name):
    c, R = fit(name)
    assert ",".join(R.param_names) == c["names"]
    P, SE = vec(c["P"]), vec(c["SE"])
    err = np.where(SE > 0, SE, np.nan)
    assert np.nanmax(np.abs(R.p - P) / err) < 1e-3, "parameters differ by more than 0.1% of an error bar"
    close(R.p, P, rtol=1e-5, atol=1e-9)
    close(R.se, SE, rtol=1e-4)
    assert np.array_equal(R.at_bound, vec(c["AtBound"]).astype(bool))
    assert np.array_equal(R.free, vec(c["Free"]).astype(bool))
    assert R.converged == (c["exitflag"] > 0)
    for k in ("R2", "adjR2", "RMSE", "chi2red", "SSE"):
        assert R.gof[k] == pytest.approx(c[k], rel=1e-7), k
    for k in ("AIC", "BIC"):
        assert R.gof[k] == pytest.approx(c[k], rel=1e-7, abs=1e-6), k
    assert R.gof["nFree"] == c["nFree"] and R.gof["dof"] == c["dof"]
    close(R.y_fit, vec(c["yFit"]), rtol=1e-6, atol=1e-6 * np.max(np.abs(vec(c["yFit"]))))
    n = R.p.size
    Cov = vec(c["Cov"]).reshape((n, n), order="F")
    scale = np.sqrt(np.outer(np.diag(Cov), np.diag(Cov)))
    assert np.all(np.abs(R.cov - Cov) <= 1e-4 * scale + 1e-300)

    T = R.peak_table()
    assert ",".join(r["Term"] for r in T) == c["peakTerm"]
    for k in ("Centre", "Height", "FWHM", "Area", "Fraction"):
        close([r[k] for r in T], vec(c[k]), rtol=1e-5)
    for k in ("Centre_err", "Height_err", "FWHM_err", "Area_err"):
        close([r[k] for r in T], vec(c[k]), rtol=1e-3)


def test_background_held_under_data():
    c, R = fit("background_le")
    assert R.gof["BgAbove"] == 0
    assert R.gof["R2"] >= c["R2"]  # MATLAB: 0.646; Python reaches the real fit
    assert R.gof["R2"] > 0.99
    x, y = R.x, R.y
    bg = R.eval_terms(x)[:, R.model.kind_mask("background")].sum(axis=1)
    assert np.max(bg - y) <= 1e-6 * (y.max() - y.min()) * 1.0001


def test_monitor_can_stop_a_fit():
    c = CASES["two_lorentz"]
    s = Spectrum(vec(c["x"]), vec(c["y"]))
    mon = Monitor(lambda info: True, period=0)
    with pytest.raises(FitCancelled):
        fit_spectrum(s, model_for("two_lorentz"), monitor=mon)
    seen = []
    mon = Monitor(lambda info: seen.append(info) or False, period=0)
    fit_spectrum(s, model_for("two_lorentz"), monitor=mon)
    assert seen and seen[-1]["Evaluations"] > 0 and math.isfinite(seen[-1]["Cost"])


def test_errors_are_named():
    c = CASES["two_lorentz"]
    s = Spectrum(vec(c["x"]), vec(c["y"]))
    from ramansuite.model import ModelError
    with pytest.raises(ModelError) as e:
        fit_spectrum(s, model_for("two_lorentz"), range=(1000, 2000))
    assert e.value.ident == "raman:fit:emptyRange"
    with pytest.raises(ModelError) as e:
        fit_spectrum(s, model_for("two_lorentz"), weights="cubed")
    assert e.value.ident == "raman:fit:badWeights"
