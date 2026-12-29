"""Corrections and cleaning must give what MATLAB's raman.correct / raman.clean give.

Reference: tests/data/correct_reference.json, from tools/make_correct_reference.m.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from ramansuite import clean, correct
from ramansuite.spectrum import Spectrum, interp1
from ramansuite.spectrum_set import SpectrumSet
from ramansuite.util.smooth import smooth_loess

REF = json.loads((Path(__file__).parent / "data" / "correct_reference.json").read_text())
warnings.simplefilter("ignore")


def vec(s):
    return np.array([float(v) for v in s.split(",")]) if s else np.zeros(0)


def lor(x, xc, A, w):
    return A / (1 + 4 * ((x - xc) / w) ** 2)


X = vec(REF["x"])
Y = vec(REF["y"])
NOISE = 4 * np.sin(X * 2.3) * np.cos(X * 0.7) + 3 * np.sin(X * 7.1)
SP = [Spectrum(X, Y * (1 + 0.1 * k), name=f"s{k}", meta={"Temperature": t})
      for k, t in zip((1, 2, 3), (11.0, 80.0, 300.0))]
S = SpectrumSet(SP)


def mat(s, rows):
    return vec(s).reshape((rows, -1), order="F")


def close(a, b, rtol=1e-10, atol=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    if atol is None:
        atol = rtol * np.nanmax(np.abs(b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


def test_bose():
    b = REF["bose"]
    close(correct.bose_correct(S).Y, mat(b["set"], 3))
    close(correct.bose_correct(S, branch="auto", frequency=True).Y, mat(b["auto"], 3))
    close(correct.bose_correct(S, branch="antistokes", fourth=True, min_shift=20).Y, mat(b["anti"], 3))
    one = correct.bose_correct(SP[1])
    close(one.y, vec(b["one"]))
    assert one.y_unit == "chi"
    # one at a time gives the same as the whole set
    close(correct.bose_correct(S).Y[1], one.y)


def test_normalize():
    nm = REF["normalize"]
    for m in ("max", "area", "range", "region", "vector", "snv"):
        close(correct.normalize(SP[0], method=m, region=[100, 600]).y, vec(nm[m]))
    close(correct.normalize(SP[0], method="atX", norm_x=520.3).y, vec(nm["atX"]))
    close(correct.normalize(SP[0], method="value", value=7).y, vec(nm["value"]))


def dark():
    xd = np.linspace(-120, 950, 300)
    return Spectrum(xd, 50 + 0.01 * xd + 2 * np.sin(xd / 40) + 0.5 * np.cos(xd * 3.1), name="dark")


def test_dark():
    dk = REF["dark"]
    close(correct.dark_subtract(SP[0], dark()).y, vec(dk["raw"]))
    close(correct.dark_subtract(S, dark(), method="polynomial", order=4).Y, mat(dk["poly"], 3), rtol=1e-9)
    close(correct.dark_subtract(SP[0], dark(), smooth=5, scale=0.5, clip_negative=True).y,
          vec(dk["smooth"]))
    f, info = correct.dark_polynomial(dark(), 3)
    close(f([-500, 0, 400, 2000]), vec(dk["polyAt"]), rtol=1e-9)
    assert info["RMS"] == pytest.approx(dk["polyRMS"], rel=1e-9)
    assert info["R2"] == pytest.approx(dk["polyR2"], rel=1e-12)


XW = np.linspace(-150, 1000, 900)
WHITE = 1000 * (1 - np.exp(-((XW + 150) / 120))) * np.exp(-((XW - 600) / 900) ** 2) + 80 + 5 * np.sin(XW * 1.9)
WD = Spectrum(XW, 80 + 0 * XW)


def test_instrument_response():
    rs = REF["response"]
    w = Spectrum(XW, WHITE)
    R1, i1 = correct.instrument_response(w, dark=WD)
    close(R1.y, vec(rs["smooth"]))
    close(i1["smoothed"], vec(rs["smoothed"]))
    R2, _ = correct.instrument_response(w, dark=WD, response_fit="polynomial", poly_order=5)
    close(R2.y, vec(rs["poly"]), rtol=1e-9)
    R3, _ = correct.instrument_response(w, dark=WD, dark_fit=2, plateau_above=500, floor_scale=0.3,
                                        smooth_stage="after", normalize="atX", norm_x=400)
    close(R3.y, vec(rs["plateau"]), rtol=1e-9)
    R4, _ = correct.instrument_response(w, dark=WD, smooth=0.1, range=[0, 800])
    close(R4.x, vec(rs["rangeX"]))
    close(R4.y, vec(rs["range"]))
    xi = vec(rs["unevenX"])
    R5, _ = correct.instrument_response(Spectrum(xi, interp1(XW, WHITE, xi)), dark=WD, smooth=0.05)
    close(R5.y, vec(rs["uneven"]), rtol=1e-9)
    close(correct.apply_response(S, R1).Y, mat(rs["applied"], 3))


def test_loess_matches_curve_fitting_toolbox():
    lo = REF["loess"]
    close(smooth_loess(XW, WHITE, 0.04), vec(lo["u04"]), rtol=1e-12)
    close(smooth_loess(XW, WHITE, 15), vec(lo["u15"]), rtol=1e-12)
    xi = vec(REF["response"]["unevenX"])
    close(smooth_loess(xi, interp1(XW, WHITE, xi), 0.05), vec(lo["uneven"]), rtol=1e-11)


def test_baseline():
    bl = REF["baseline"]
    o, z = correct.baseline(SP[0])
    close(o.y, vec(bl["arpls"]), rtol=1e-8)
    close(z.y, vec(bl["base"]), rtol=1e-8)
    close(correct.baseline(SP[0], method="als", lam=1e5, p=0.02)[0].y, vec(bl["als"]), rtol=1e-8)
    close(correct.baseline(SP[0], region=[100, 700], lam=1e4)[0].y, vec(bl["region"]), rtol=1e-8)


def test_calibrate():
    cb = REF["calibrate"]
    si = Spectrum(X, lor(X, 521.9, 3000, 4) + lor(X, 302.1, 500, 6) + 20 + NOISE / 4, name="Si")
    o, c = correct.calibrate_axis(SP[0], reference=si, known=[520.7])
    assert c["offset"] == pytest.approx(cb["shift"], abs=1e-6)
    assert c["found"][0] == pytest.approx(cb["found"], abs=1e-6)
    assert c["error"][0] == pytest.approx(cb["err"], rel=1e-4)
    close(o.x, vec(cb["x"]), rtol=1e-9)
    _, c = correct.calibrate_axis(SP[0], reference=si, known=[520.7], method="voigt")
    assert c["found"][0] == pytest.approx(cb["voigt"], abs=1e-5)
    assert c["error"][0] == pytest.approx(cb["voigtErr"], rel=1e-3)
    _, c = correct.calibrate_axis(SP[0], reference=si, known=[301.5, 520.7], model="linear")
    assert c["offset"] == pytest.approx(cb["linOffset"], abs=1e-5)
    assert c["scale"] == pytest.approx(cb["linScale"], abs=1e-8)
    _, c = correct.calibrate_axis(SP[0], reference=si, known=[520.7], method="centroid")
    assert c["found"][0] == pytest.approx(cb["centroid"], rel=1e-12)
    _, c = correct.calibrate_axis(SP[0], reference=si, known=[520.7], window=[510, 535],
                                  params=[dict(Name="line.w", Value=4.5, Fixed=True,
                                               Lower=np.nan, Upper=np.nan)])
    assert c["found"][0] == pytest.approx(cb["override"], abs=1e-6)
    close(correct.calibrate_axis(S, offset=-1.25)[0].x, vec(cb["setX"]))


def spiky():
    ys = Y.copy()
    ys[299] += 800
    ys[499:501] += [600, 700]
    ys[649] += 90
    return SpectrumSet([Spectrum(X, ys, name="spiky"), SP[1]])


def test_cosmic_and_delete():
    cl = REF["clean"]
    Sc = spiky()
    C1, f1 = clean.cosmic(Sc)
    close(C1.Y, mat(cl["cosmic"], 2))
    close(f1[["Spectrum", "Position", "Points", "Height"]].to_numpy(float), mat(cl["found"], len(f1)))
    C2, f2 = clean.cosmic(Sc, threshold=3, width=1)
    close(C2.Y, mat(cl["cosmic2"], 2))
    if len(f2):
        close(f2[["Spectrum", "Position", "Points", "Height"]].to_numpy(float), mat(cl["found2"], len(f2)))
    else:
        assert cl["found2"] == ""
    close(clean.delete_points(Sc, [495, 505]).Y, mat(cl["bridge"], 2))
    P2 = clean.delete_points(Sc, [505, 495], how="cut")
    close(P2.Y, mat(cl["cut"], 2))
    close(P2.x, vec(cl["cutX"]))
    close(clean.delete_points(Sc, [100, 120], spectra=[1]).Y, mat(cl["bridge2"], 2))


def test_stitch():
    cl = REF["clean"]
    xa, xb, xc = np.linspace(80, 800, 500), np.linspace(700, 1500, 450), np.linspace(1400, 2000, 200)

    def g(x):
        return 100 + lor(x, 750, 400, 10) + lor(x, 1450, 300, 12) + 0.05 * x

    St = SpectrumSet([Spectrum(xb, 1.3 * g(xb), name="b"), Spectrum(xa, g(xa), name="a"),
                      Spectrum(xc, 0.8 * g(xc), name="c")])
    for how in ("scale", "average", "first"):
        J, info = clean.stitch(St, overlap=how)
        s1 = J.get(0)
        close(s1.x, vec(cl[f"stitchX_{how}"]))
        close(s1.y, vec(cl[f"stitch_{how}"]))
        close(info["Factor"], vec(cl[f"factor_{how}"]))
        close(info["Overlap"], vec(cl[f"overlap_{how}"]))
    J, info = clean.stitch(St, groups=[[0, 1]])
    assert J.n_spectra == cl["groupN"]
    close(info["Factor"], vec(cl["groupFactor"]))
