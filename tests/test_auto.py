"""Seeds, starting models and bounds must come out as MATLAB's do.

Reference: tests/data/auto_reference.json, from tools/make_auto_reference.m.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ramansuite.fit import (Model, auto_bounds, auto_model, detect_peaks, keep_height,
                            seed_peak, seed_peaks, seed_shape, set_resolution, term_shape)
from ramansuite.spectrum import Spectrum

REF = json.loads((Path(__file__).parent / "data" / "auto_reference.json").read_text())


def vec(s):
    return np.array([float(v) for v in s.split(",")]) if s else np.zeros(0)


X = vec(REF["x"])
Y1 = vec(REF["y1"])
KW = {"Sigma": "sigma", "Shoulders": "shoulders", "MaxPeaks": "max_peaks", "Range": "range",
      "Smooth": "smooth", "Scales": "scales", "Shape": "shape", "Background": "background",
      "Peaks": "peaks", "N": "n", "MinProminence": "min_prominence",
      "MinSeparation": "min_separation", "Baseline": "baseline"}


def kw(args):
    a = json.loads(args) if args else {}
    return {KW[k]: (tuple(v) if isinstance(v, list) and k == "Range" else v) for k, v in (a or {}).items()}


def close(a, b, rtol=1e-9, atol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


@pytest.mark.parametrize("case", REF["detect"], ids=[c["args"] for c in REF["detect"]])
def test_detect_peaks(case):
    T = detect_peaks(X, Y1, **kw(case["args"]))
    close(T["Position"], vec(case["Position"]))
    close(T["Height"], vec(case["Height"]), rtol=1e-8)
    close(T["Width"], vec(case["Width"]))
    close(T["Prominence"], vec(case["Prominence"]), rtol=1e-8)
    close(T["SNR"], vec(case["SNR"]), rtol=1e-8)
    assert ",".join(T["Kind"]) == case["Kind"]
    assert T.attrs["Sigma"] == pytest.approx(case["sigma"], rel=1e-12)
    assert T.attrs["Windows"] == vec(case["windows"]).astype(int).tolist()


@pytest.mark.parametrize("case", REF["automodel"], ids=[c["args"] for c in REF["automodel"]])
def test_auto_model(case):
    M, _ = auto_model(Spectrum(X, Y1), **kw(case["args"]))
    assert ",".join(M.param_names) == case["names"]
    close(M.start(), vec(case["start"]), rtol=1e-8)
    close(M.lower(), vec(case["lower"]), rtol=1e-8)
    close(M.upper(), vec(case["upper"]), rtol=1e-8)


@pytest.mark.parametrize("case", REF["seedpeak"], ids=[c["comp"] for c in REF["seedpeak"]])
def test_seed_peak(case):
    p0, lb, ub = seed_peak(case["comp"], 310, 450, 14)
    close(p0, vec(case["p0"]), rtol=1e-10)
    close(lb, vec(case["lb"]))
    close(ub, vec(case["ub"]))
    p1, lb1, ub1 = seed_peak(case["comp"], 310, -200, 3, centre_window=5, width_factor=2)
    close(p1, vec(case["p1"]), rtol=1e-10)
    close(lb1, vec(case["lb1"]))
    close(ub1, vec(case["ub1"]))


@pytest.mark.parametrize("case", REF["seedpeaks"], ids=[c["args"] for c in REF["seedpeaks"]])
def test_seed_peaks(case):
    T = seed_peaks(X, Y1, **kw(case["args"]))
    close(T["Position"], vec(case["Position"]))
    close(T["Height"], vec(case["Height"]), rtol=1e-9)
    close(T["Width"], vec(case["Width"]), rtol=1e-9)
    close(T["Prominence"], vec(case["Prominence"]), rtol=1e-9)


def ab_model():
    M = Model()
    M = M.add("lorentzian", label="p1", p0=[221, 850, 9])
    M = M.add("voigt", label="v", p0=[519, 6000, 3, 4])
    M = M.add("gaussian", label="w", p0=[700, 20, 10])
    M = M.add("quadratic", label="bg", p0=[80, 0.04, 0])
    M = M.add("expTail", label="tail")
    return M.add("logisticPlateau", label="plat")


def test_auto_bounds():
    r = REF["autobounds"]
    M = ab_model()
    assert ",".join(M.param_names) == r["names"]
    B1, n1 = auto_bounds(M, X, Y1)
    close(B1.lower(), vec(r["lo1"]), rtol=1e-8)
    close(B1.upper(), vec(r["hi1"]), rtol=1e-8)
    close(B1.start(), vec(r["start1"]), rtol=1e-12)
    assert "|".join(n1) == r["notes1"]
    Mf = M.set_param("p1.xc", lower=215, upper=228).lock_bounds("p1.xc", True)
    Mf = Mf.set_param("bg.a2", fixed=True)
    B2, n2 = auto_bounds(Mf, X, Y1, mode="fill")
    close(B2.lower(), vec(r["lo2"]), rtol=1e-8)
    close(B2.upper(), vec(r["hi2"]), rtol=1e-8)
    assert "|".join(n2) == r["notes2"]
    B3, _ = auto_bounds(M, X, Y1, only=["v", "bg"])
    close(B3.lower(), vec(r["lo3"]), rtol=1e-8)
    close(B3.upper(), vec(r["hi3"]), rtol=1e-8)


def test_seed_shape():
    r = REF["seedshape"]
    y2 = vec(r["y2"])
    Ms = Model().add("expTail", label="tail", p0=[10, 1000, 0])
    Ms = Ms.add("lorentzian", label="p1", p0=[300, 380, 12])
    Ms = Ms.add("lorentzian", label="p2", p0=[600, 240, 20])
    Ms, _ = auto_bounds(Ms, X, y2)
    close(seed_shape(Ms, "tail", X, y2).start(), vec(r["start1"]), rtol=1e-7)

    yp = vec(r["yp"])
    Mp = Model().add("logisticPlateau", label="plat").add("linear", label="bg")
    Mp, _ = auto_bounds(Mp, X, yp)
    close(Mp.lower(), vec(r["lo2"]), rtol=1e-8)
    close(Mp.upper(), vec(r["hi2"]), rtol=1e-8)
    close(seed_shape(Mp, "plat", X, yp).start(), vec(r["start2"]), rtol=1e-7)


def test_resolution_height_and_shape():
    r = REF["misc"]
    Mv = Model().add("voigt", label="v1", p0=[300, 2000, 4, 6])
    Mv = Mv.add("voigt", label="v2", p0=[500, 900, 1, 1]).add("lorentzian", label="l", p0=[600, 100, 10])
    assert ",".join(Mv.param_names) == r["names"]
    R1 = set_resolution(Mv, 3)
    close(R1.start(), vec(r["res1"]), rtol=1e-9)
    assert R1.fixed().astype(int).tolist() == vec(r["fixed1"]).astype(int).tolist()
    close(R1.lower(), vec(r["lo1"]), rtol=1e-9)
    close(R1.upper(), vec(r["hi1"]), rtol=1e-9)
    R2 = set_resolution(Mv, 8, fix=False, labels=["v2"])
    close(R2.start(), vec(r["res2"]), rtol=1e-9)
    assert R2.fixed().astype(int).tolist() == vec(r["fixed2"]).astype(int).tolist()
    K1 = keep_height(Mv.set_param("v1.wG", value=1), "v1", 150)
    close(K1.start(), vec(r["keep"]), rtol=1e-9)
    close(K1.upper(), vec(r["keepHi"]), rtol=1e-9)
    ts = []
    for comp, p in (("voigt", [300, 2000, 4, 6]), ("lorentzian", [200, 50, 7]),
                    ("fano", [250, 100, 10, 5]), ("dho", [200, 1e4, 10]), ("gaussian", [0, -5, 3])):
        ts.append(term_shape(comp, p))
    close(np.array(ts), vec(r["termshape"]).reshape((5, 3), order="F"), rtol=1e-10)
