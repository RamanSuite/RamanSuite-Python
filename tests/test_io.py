"""Reading files must give what MATLAB's raman.io gives.

Fixtures: tests/data/io_files (tools/make_io_fixtures.py).
Reference: tests/data/io_reference.json (tools/make_io_reference.m).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from ramansuite import io

DATA = Path(__file__).parent / "data"
FILES = DATA / "io_files"
REF = json.loads((DATA / "io_reference.json").read_text())
NAMES = (DATA / "io_names.txt").read_text(encoding="utf-8").split()
NAMES = [n for n in (DATA / "io_names.txt").read_text(encoding="utf-8").splitlines() if n]


def vec(s):
    return np.array([float(v) for v in s.split(",")]) if s else np.zeros(0)


def as_list(v):
    return v if isinstance(v, list) else [v]


@pytest.mark.parametrize("r", REF["files"], ids=[r["file"] for r in REF["files"]])
def test_read_file(r):
    p = FILES / r["file"]
    if r["sniffError"]:
        with pytest.raises(Exception) as e:
            io.sniff_text(p)
        assert getattr(e.value, "ident", "") == r["sniffError"]
    else:
        f = io.sniff_text(p)
        m = r["fmt"]
        # MATLAB keeps the tab as the two characters \t (it is passed through compose)
        assert (f.delimiter.replace("\t", "\\t"), f.header_lines, f.comment_char, f.decimal_comma, f.n_columns,
                "|".join(f.column_names), f.n_data_lines) == (
            m["Delimiter"], m["HeaderLines"], m["CommentChar"], m["DecimalComma"], m["nColumns"],
            m["ColumnNames"], m["nDataLines"])
    if r["error"]:
        with pytest.raises(Exception) as e:
            io.read(p)
        assert getattr(e.value, "ident", "") == r["error"]
        return
    got = as_list(io.read(p))
    want = as_list(r["spectra"])
    assert len(got) == len(want)
    for s, w in zip(got, want):
        assert s.name == w["name"] and s.x_unit == w["xUnit"]
        np.testing.assert_allclose(s.x, vec(w["x"]), rtol=1e-15)
        np.testing.assert_allclose(s.y, vec(w["y"]), rtol=1e-14)


def test_forced_columns():
    s = io.read(FILES / "comma.csv", y_column=3, x_column=1)
    np.testing.assert_allclose(s.y, vec(REF["forced"]["y"]), rtol=1e-15)
    got = io.read(FILES / "multicol_ws.txt", header_lines=1, y_column=[2, 4], sort=False)
    for s, w in zip(got, as_list(REF["forced2"])):
        assert s.name == w["name"]
        np.testing.assert_allclose(s.y, vec(w["y"]), rtol=1e-15)


def norm_meta(m):
    return {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in m.items()}


@pytest.mark.parametrize("i", range(len(NAMES)), ids=NAMES)
def test_default_rules(i):
    R = io.MetaRules.default()
    want = json.loads(REF["rules"][i]["meta"]) or {}
    # the reference was made with C:\data\run 5\<name>; the same folder written this computer's way
    f = os.path.join(os.sep + "data", "run 5", NAMES[i])
    got = R.apply(f)
    assert norm_meta(got) == pytest.approx(norm_meta(want))
    R2 = R.add("Run", r"run[ _](\d+)", source="path").add("Sample", r"^(\w+?)_", type="string", first=True)
    want2 = json.loads(REF["rules2"][i]) or {}
    assert norm_meta(R2.apply(f)) == pytest.approx(norm_meta(want2))


def test_rules_files_move_between_matlab_and_python(tmp_path):
    R = io.MetaRules.load(DATA / "rules_matlab.json")
    assert R.rules == io.MetaRules.default().rules
    R.save(tmp_path / "r.json")
    assert io.MetaRules.load(tmp_path / "r.json").rules == R.rules
    hdr = io.peek_header(FILES / "preamble.txt")
    got = io.MetaRules.default().add("LaserH", r"Laser=(\d+)", source="header").apply(FILES / "preamble.txt", hdr)
    assert norm_meta(got) == pytest.approx(norm_meta(json.loads(REF["hdr"])))


def test_scan_folder():
    # the reference was made on Windows, where *.* also takes names with no dot (README),
    # as MATLAB's dir does there; elsewhere that is *
    S, rep = io.scan_folder(FILES, pattern="*.*" if os.name == "nt" else "*")
    r = REF["scan"]
    assert "|".join(rep["File"]) == r["files"]
    assert "|".join(rep["Status"]) == r["status"]
    np.testing.assert_allclose(rep["Points"], vec(r["points"]), equal_nan=True)
    # a message may name a file by its full path, which differs from computer to computer
    def here(t):
        t = t.replace(str(FILES.parent.parent.parent), "<repo>").replace("C:\\RamanSuite\\python", "<repo>")
        return t.replace(os.sep, "\\")
    assert here("|".join(rep["Detail"])).casefold() == here(r["detail"]).casefold()
    assert "|".join(S.meta["Name"]) == r["names"]
    assert "|".join(S.vars) == r["vars"]
    S, rep = io.scan_folder(FILES, pattern="*.txt", recursive=True)
    r = REF["scanRec"]
    assert "|".join(rep["File"]) == r["files"]
    assert "|".join(S.meta["Name"]) == r["names"]
    assert "|".join(S.vars) == r["vars"]
    np.testing.assert_allclose(S.meta["Temperature"], vec(r["T"]), equal_nan=True)
