"""raman.report against MATLAB (tools/make_report_reference.m): the same
document gives the same HTML, LaTeX and outline; a draft written from the
same session gives the same paper."""

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import pytest  # noqa: E402

from ramansuite import peaks, store  # noqa: E402
from ramansuite.report import Document, draft, publish  # noqa: E402

DATA = Path(__file__).parent / "data"
REF = store.decode(json.loads((DATA / "report_reference.json").read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def doc():
    d = Document.load(DATA / "report_doc.json")
    d.Style, d.Paper, d.Columns = "article", "A4", 2
    return d


def lines_equal(got, want):
    # the one difference on purpose: no long dashes in the text (Bose-Einstein,
    # spin-phonon), where MATLAB writes an en dash
    for a, b in (("Bose&ndash;Einstein", "Bose-Einstein"), ("spin&ndash;phonon", "spin-phonon"),
                 ("Bose--Einstein", "Bose-Einstein"), ("spin--phonon", "spin-phonon")):
        want = want.replace(a, b)
    g, w = got.split("\n"), want.split("\n")
    for i, (a, b) in enumerate(zip(g, w)):
        assert a == b, f"line {i + 1}:\n  py : {a}\n  mat: {b}"
    assert len(g) == len(w)


def test_html(doc):
    lines_equal(doc.to_html(selected="id3"), REF["html"])
    lines_equal(doc.to_html(page=False), REF["body"])


def test_latex_and_outline(doc):
    lines_equal(doc.to_latex(), REF["tex"])
    assert "\n".join(doc.outline()) == REF["outline"]
    d = Document(**{**doc.__dict__, "Style": "magazine", "Paper": "Letter"})
    lines_equal(d.to_latex(), REF["texMag"])
    d = Document(**{**doc.__dict__, "Style": "thesis", "Columns": 1, "Paper": "Letter"})
    lines_equal(d.to_latex(), REF["texThesis"])
    lines_equal(d.to_html(page=False), REF["htmlThesis"])


def test_save_load_round_trip(doc, tmp_path):
    doc.save(tmp_path / "r.json")
    back = Document.load(tmp_path / "r.json")
    assert back.to_html() == doc.to_html()
    d, k = doc.add("text", text="new", at=0)
    assert k == 1 and d.Blocks[1]["Text"] == "new" and len(doc.Blocks) + 1 == len(d.Blocks)
    d, j = d.move(1, -1)
    assert j == 0 and d.Blocks[0]["Text"] == "new"
    d, j = d.duplicate(0)
    assert d.Blocks[1]["Text"] == "new" and d.Blocks[1]["Id"] != d.Blocks[0]["Id"]


def test_draft_matches_matlab(tmp_path):
    F = REF["F"]
    names = {"p1": "A_{1g}", "p2": "B2g"}
    app = SimpleNamespace(
        working=REF["B"], raw=REF["S"], final_fits=F, fits=None, fit_result=None,
        tracks=peaks.track(F), physics=REF["P"],
        physics_source=dict(term="p1", model="klemens", quantity="Centre"),
        project=None, custom_vars=[], version="1.3.0", physics_axes=None,
        peak_name=lambda t: names.get(str(t), str(t)),
        conditions_table=lambda: REF["cond"])
    d = draft(app, tmp_path)
    d.Date = "1 January 2026"
    for k, b in enumerate(d.Blocks, start=1):
        b["Id"] = f"id{k}"
    lines_equal(d.to_html(page=False), REF["draftHtml"])
    lines_equal(d.to_latex(), REF["draftTex"])
    figs = sorted(p.name for p in (tmp_path / "figures").glob("*.png"))
    assert ",".join(figs) == REF["draftFigs"]


def test_publish_html_and_tex(doc, tmp_path):
    files, log = publish(doc, tmp_path, formats=("html", "tex"))
    assert sorted(Path(f).name for f in files) == ["report.html", "report.tex"]
    assert (tmp_path / "katex" / "katex.min.js").is_file()
    assert (tmp_path / "style" / "article.css").is_file()
    assert log == []
