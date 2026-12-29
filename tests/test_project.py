"""A RamanSuite 1.3.0 project must open in Python with the same spectra and fits.

Fixture: tests/data/legacy_project, built and exported by tools/make_legacy_project.m.
Reference: tests/data/legacy_reference.json (what MATLAB computed).
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ramansuite import store
from ramansuite.fit import Model, Result, Series
from ramansuite.project import LegacyProject, Project, model_from_struct, model_struct, write_table
from ramansuite.spectrum_set import SpectrumSet

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "legacy_reference.json").read_text())


def vec(s):
    return np.array([float(v) for v in s.split(",")]) if s else np.zeros(0)


@pytest.fixture(scope="module")
def legacy(tmp_path_factory):
    # a copy, so opening it (which updates project.json) leaves the fixture alone
    root = tmp_path_factory.mktemp("p") / "legacy_project"
    shutil.copytree(DATA / "legacy_project", root)
    for f in root.rglob("*.json"):   # copytree may give the .json an older time than the .mat
        f.touch()
    return LegacyProject(root)


def test_everything_was_exported(legacy):
    assert REF["exported"] == 6
    assert legacy.needs_export() == []


def test_spectra_and_metadata(legacy):
    S = legacy.raw()
    np.testing.assert_allclose(S.Y, vec(REF["rawY"]).reshape((4, -1), order="F"), rtol=1e-7)
    assert "|".join(S.meta["Name"]) == REF["rawNames"]
    np.testing.assert_array_equal(S.meta["Temperature"], vec(REF["rawT"]))
    assert "|".join(S.meta["Polarization"]) == REF["rawPol"]
    C = legacy.corrected()
    np.testing.assert_allclose(C.Y, vec(REF["corrY"]).reshape((4, -1), order="F"), rtol=1e-7)


def test_model_json_restores_as_in_matlab(legacy):
    # model.json names components only, so a formula component cannot come
    # back from it, in 1.3.0 either; the full model is in fits.json
    M = legacy.model()
    assert M.param_names == REF["modelNames"].split(",")[:7]
    np.testing.assert_allclose(M.start(), vec(REF["jsonModelStart"]))
    assert legacy.peak_names() == {"p1": "A1g", "p2": "B2g"}
    T = legacy.conditions()
    assert list(T["Value"]) == ["633 nm", "1800", "2 (25%)"]


def check_series(F):
    assert isinstance(F, Series)
    assert F.order.tolist() == vec(REF["seriesOrder"]).astype(int).tolist()
    assert F.ok.astype(int).tolist() == vec(REF["seriesOK"]).astype(int).tolist()
    K = F.peak_table()
    assert ",".join(K["Term"]) == REF["peakTerm"]
    np.testing.assert_allclose(K["Centre"], vec(REF["peakCentre"]), rtol=1e-12)
    np.testing.assert_allclose(K["FWHM"], vec(REF["peakFWHM"]), rtol=1e-9)
    np.testing.assert_allclose(K["Area"], vec(REF["peakArea"]), rtol=1e-9)
    np.testing.assert_allclose(K["Centre_err"], vec(REF["peakCentreErr"]), rtol=1e-9)
    P = F.param_table()
    cols = REF["paramCols"].split(",")
    got = P[cols].to_numpy(float)
    np.testing.assert_allclose(got, vec(REF["params"]).reshape(got.shape, order="F"), rtol=1e-12,
                               equal_nan=True)


def test_fits(legacy):
    F, single = legacy.fits()
    check_series(F)
    assert ",".join(single) == REF["singleNames"]
    R1 = single[REF["singleNames"].split(",")[0]]
    assert isinstance(R1, Result)
    np.testing.assert_array_equal(R1.p, vec(REF["r1P"]))
    np.testing.assert_array_equal(R1.se, vec(REF["r1SE"]))
    np.testing.assert_array_equal(R1.y_fit, vec(REF["r1yFit"]))
    np.testing.assert_array_equal(R1.cov.ravel(order="F"), vec(REF["r1Cov"]))
    assert R1.gof["R2"] == REF["r1R2"]
    # the fitted model evaluates in Python, formula component and all
    np.testing.assert_allclose(R1.eval([180, 250.5, 333]), vec(REF["r1EvalAt"]), rtol=1e-12)
    np.testing.assert_allclose(R1.eval(R1.x), R1.y_fit, rtol=1e-12)
    R2 = single[REF["singleNames"].split(",")[1]]
    np.testing.assert_array_equal(R2.p, vec(REF["r2P"]))
    assert R2.message == REF["r2Msg"]


def test_final_fits_snapshots_branches_recovery(legacy):
    check_series(legacy.final_fits())
    snaps = legacy.snapshots()
    assert [s["Name"] for s in snaps] == ["first", "second"]
    assert isinstance(snaps[1]["Model"], Model) and snaps[1]["Model"].ties()[6] == "p1.w"
    assert snaps[0]["When"].day == 20 and snaps[1]["Bg"] == "pos"
    br = legacy.branches()
    assert len(br) == 1 and br[0]["Name"] == "narrow" and br[0]["Use"] == ["p1", "p2"]
    check_series(br[0]["Series"])
    assert ",".join(br[0]["Model"].ties()) == REF["tieNames"]
    assert ",".join(br[0]["Model"].locked_bounds) == REF["locked"]
    B = legacy.recovery()
    assert isinstance(B["Raw"], SpectrumSet)
    np.testing.assert_array_equal(B["Raw"].Y, vec(REF["rawY"]).reshape((4, -1), order="F"))
    assert B["Raw"].meta["Polarization"].tolist() == REF["rawPol"].split("|")
    assert isinstance(B["FitResult"], Result) and B["Session"]["Weights"] == "none"


def test_portable_round_trip(legacy, tmp_path):
    F, single = legacy.fits()
    B = legacy.recovery()
    store.save(tmp_path / "fits.json", Batch=F, Single=list(single.values()), Raw=B["Raw"],
               When=B["When"], Note="ok", Nums=[1.0, float("nan")])
    d = store.load(tmp_path / "fits.json")
    check_series(d["Batch"])
    R = d["Single"][0]
    np.testing.assert_array_equal(R.p, vec(REF["r1P"]))
    np.testing.assert_allclose(R.eval([180, 250.5, 333]), vec(REF["r1EvalAt"]), rtol=1e-12)
    np.testing.assert_array_equal(d["Raw"].Y, B["Raw"].Y)
    assert d["When"] == B["When"] and d["Note"] == "ok"
    M = d["Batch"].template
    assert M.ties() == F.template.ties() and M.locked_bounds == F.template.locked_bounds


def test_project_writes_what_matlab_writes(legacy, tmp_path):
    S = legacy.raw()
    P = Project(tmp_path / "new", create=True, name="py")
    P.save_set(S, "raw.data", settings={"Folder": "C:\\data", "Pattern": "*.txt"})
    mat = legacy.project.folder("raw.data", create=False)
    py = P.folder("raw.data", create=False)
    for f in mat.glob("*.txt"):
        assert (py / f.name).read_bytes() == f.read_bytes(), f.name
    assert (py / "metadata.csv").read_text() == (mat / "metadata.csv").read_text()
    s = P.load_settings("raw.data")
    assert s["Folder"] == "C:\\data" and s["Section"] == "raw.data"
    back = LegacyProject(P.root).raw()
    np.testing.assert_array_equal(back.Y, S.Y)
    # conditions as MATLAB wrote them, text kept as text
    P.save_conditions(pd.DataFrame({"Field": ["Laser", "Filter"], "Value": ["633 nm", "2 (25%)"]}))
    assert list(P.load_conditions()["Value"]) == ["633 nm", "2 (25%)"]
    # model.json both ways
    M = legacy.fits()[0].template
    s = model_struct(M)
    assert model_from_struct(json.loads(json.dumps(s))).param_names[:6] == M.param_names[:6]
    # archive leaves the section in place, empty, and records what moved
    dest, moved = P.archive("raw")
    assert moved == ["01 Raw Data"] and not P.has_output("raw") and Path(dest, "archived.json").is_file()
    assert len(P.archives()) == 1
    assert P.archive("fit") == ("", [])
