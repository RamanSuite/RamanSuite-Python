"""raman.peaks and raman.physics against MATLAB (tools/make_physics_reference.m).

MATLAB's fitted Series comes in through the portable format, so track, flag
and the derived tables are compared on identical input.
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ramansuite import peaks, physics, store
from ramansuite.model import from_expression

DATA = Path(__file__).parent / "data"
REF = store.decode(json.loads((DATA / "physics_reference.json").read_text(encoding="utf-8")))
F = REF["Series"]


@pytest.fixture(scope="module")
def K():
    return peaks.track(F)


def same_table(got: pd.DataFrame, want: pd.DataFrame, rtol=1e-12):
    assert list(got.columns) == list(want.columns)
    assert len(got) == len(want)
    for c in want.columns:
        a, b = got[c], want[c]
        if pd.api.types.is_bool_dtype(b):
            assert a.to_numpy(bool).tolist() == b.to_numpy(bool).tolist(), c
        elif pd.api.types.is_numeric_dtype(b):
            np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=rtol, atol=0,
                                       equal_nan=True, err_msg=c)
        else:
            assert [str(v) for v in a] == [str(v) for v in b], c


def test_track_table(K):
    assert K.var == REF["TracksVar"]
    same_table(K.data, REF["Tracks"], rtol=1e-8)   # Height/FWHM errors: finite differences
    assert K.n_flagged > 0          # the failed spectrum, the weak p3


def test_reflag_and_flag_options(K):
    K2 = K.reflag(jump_factor=2, r2_min=0.9999)
    assert K2.data["Flag"].tolist() == np.asarray(REF["Flag2"], bool).ravel().tolist()
    assert K2.data["Reason"].tolist() == list(REF["Reason2"])
    fl, why = peaks.flag(K.data, K.var, jump_factor=3, err_factor=2, narrow_factor=0.9)
    assert fl.tolist() == np.asarray(REF["Flag3"], bool).ravel().tolist()
    assert why == list(REF["Reason3"])


def test_relative_and_curve(K):
    v, e = peaks.relative_to(K.data, "Area", "p2")
    np.testing.assert_allclose(v, np.ravel(REF["RelV"]), rtol=1e-13, equal_nan=True)
    np.testing.assert_allclose(e, np.ravel(REF["RelE"]), rtol=1e-8, equal_nan=True)
    x, y, ee, rows = K.exclude([1, 4]).curve("p1", "FWHM", drop_flagged=True)
    np.testing.assert_array_equal(x, np.ravel(REF["CurveX"]))
    np.testing.assert_array_equal(y, np.ravel(REF["CurveY"]))
    np.testing.assert_array_equal(rows, np.ravel(REF["CurveRows"]).astype(int))
    Q = K.qc()
    same_table(Q, REF["QC"], rtol=1e-8)


def test_write_matches_matlab(K, tmp_path):
    K = peaks.Tracks(**{**K.__dict__, "names": {"p1": "A1g"}})
    K.write(tmp_path)
    mat = DATA / "physics_out"
    for f in ["aggregated/p1.txt", "aggregated/p2.txt", "aggregated/p3.txt"]:
        assert (tmp_path / f).read_text() == (mat / f).read_text(), f
    got = pd.read_csv(tmp_path / "series_tracks.csv")
    want = pd.read_csv(mat / "series_tracks.csv")
    assert list(got.columns) == list(want.columns)
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-13)
    assert (tmp_path / "series_qc.csv").read_text() == (mat / "series_qc.csv").read_text()


def close_params(p, want, keys, se_frac=1e-3, rtol=1e-6):
    for k in keys:
        a, b = p[k], float(want[k])
        tol = max(se_frac * float(want.get(k + "_err", 0) or 0), rtol * abs(b))
        assert abs(a - b) <= tol, (k, a, b)


def test_anharmonic(K):
    _, p = physics.anharmonic(K, "p1", "Centre", range=(10, 300))
    close_params(p, REF["pS"], ["w0", "C"])
    assert p["Range"] == (10, 300)
    _, p = physics.anharmonic(K, "p1", "FWHM")
    close_params(p, REF["pW"], ["G0", "A"])
    assert p["w0"] == REF["pW"]["w0"]          # the coldest centre, held
    _, p = physics.anharmonic(K, "p2", "Centre", model="balkanski", weights="none")
    close_params(p, REF["pB"], ["w0", "C"], se_frac=1e-2)


def test_order_parameter_and_trend():
    Tl, Il = np.ravel(REF["Tl"]), np.ravel(REF["Il"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, p = physics.order_parameter(Tl, Il, "Area", weights="none")
    # Tc lands on a sampled temperature, where the model has a kink: the two
    # solvers stop a little apart, Python's fit at least as good
    close_params(p, REF["pL"], ["Tc", "beta"], se_frac=0.3)
    assert p["RMSE"] <= REF["pL"]["RMSE"] * (1 + 1e-9)
    _, p = physics.order_parameter(Tl, Il, "Area", model="powerLaw", tc=185, fix_tc=True,
                                   weights="none")
    close_params(p, REF["pP"], ["M0", "beta", "C"], se_frac=0.05)
    assert p["Tc"] == 185
    c = from_expression("trend", "arrh", "w0 - A*exp(-Ea/(8.617e-5*x))",
                        defaults=[500, 20, 0.02], lower=[0, 0, 0], upper=[math.inf, math.inf, 5])
    _, p = physics.trend_fit(Tl, np.ravel(REF["yA"]), "Centre", component=c, weights="none")
    close_params(p, REF["pT"], ["w0", "A", "Ea"], se_frac=0.05)


def test_spectral_weight_external_weights():
    S = None
    # the set the series was fitted from: rebuild it from the fits' data
    from ramansuite.spectrum import Spectrum
    from ramansuite.spectrum_set import SpectrumSet
    x = np.linspace(150, 450, 301)
    T = [10, 40, 80, 120, 160, 200, 240, 280, 300]
    sp = []
    for k, t in enumerate(T, start=1):
        u = 1.4387768775039337 * 200 / (2 * t)
        xc1 = 201 - 1.2 * (1 + 2 / (math.exp(u) - 1))
        if t == 200:
            xc1 -= 6
        lor = lambda xc, A, w: A / (1 + 4 * ((x - xc) / w) ** 2)  # noqa: E731
        y = (lor(xc1, 800, 6 + 0.01 * t) + lor(330 - t / 100, 400 - t / 2, 10 + t / 50)
             + lor(400, 3, 6) + 40 + 3 * np.sin(x * 1.3 + k) * np.cos(x * 0.21))
        sp.append(Spectrum(x, y, name=f"S_{t}K", meta={"Temperature": t, "Polarization": "HV"}))
    S = SpectrumSet(sp, name="series")
    W = physics.spectral_weight(S, region=(180, 232), reference=300, baseline="endpoints")
    same_table(W, REF["W"], rtol=1e-10)
    W2 = physics.spectral_weight(S, region=(300, 360), baseline="linear", normalize="max")
    same_table(W2, REF["W2"], rtol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        E = physics.external(np.array([[300, 1], [100, 2], [200, 1.5], [50, 3], [250, 1.2]]),
                             onto=[60, 120, 280, 320], reference=200)
    same_table(E, REF["E"])
    w = physics.weights_from("errors", [1, 2, math.nan, 4, 0.5], 5)
    np.testing.assert_allclose(w, np.ravel(REF["wts"]), rtol=1e-15)
