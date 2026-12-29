"""The published report page in a real browser (Playwright, the Edge or
Chrome already on the computer): every formula typeset by KaTeX, figures and
tables in place, no script errors, and the page prints to PDF."""

import json
import os
import sys
from pathlib import Path

import pytest

from ramansuite.report import Document, find_browser, publish

DATA = Path(__file__).parent / "data"

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    exe = find_browser()
    if not exe:
        pytest.skip("no Edge, Chrome or Chromium on this computer")
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, headless=True)
        yield b
        b.close()


@pytest.fixture()
def page_of(browser, tmp_path):
    def open_(doc):
        publish(doc, tmp_path, formats=("html",))
        pg = browser.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto((tmp_path / "report.html").resolve().as_uri())
        pg.wait_for_load_state("load")
        return pg, errors
    return open_


def test_report_page_typesets_and_lays_out(page_of):
    doc = Document.load(DATA / "report_doc.json")
    doc.Style, doc.Columns = "article", 2         # it was saved as a thesis chapter
    pg, errors = page_of(doc)
    assert errors == []
    # every $...$ and the displayed equation went through KaTeX, none failed
    assert pg.locator(".katex").count() >= 8
    assert pg.locator(".katex-error").count() == 0
    assert pg.locator(".katex-display").count() >= 2
    # numbering, the table and the references as written
    assert pg.locator("h2 .no").first.inner_text() == "1"
    assert pg.locator("table.data th").count() == 4      # two tables, two columns each
    assert pg.locator("ol.refs li").count() == 3
    assert pg.locator("figcaption .lab").all_inner_texts() == ["Figure 1.", "Figure 2."]
    assert pg.locator(".todo").count() >= 2          # the [[gaps]] are highlighted
    assert pg.locator(".sheet.two").count() == 1


def test_every_style_loads(page_of, tmp_path):
    doc = Document.load(DATA / "report_doc.json")
    for style in ("article", "magazine", "thesis"):
        d = Document(**{**doc.__dict__, "Style": style})
        pg, errors = page_of(d)
        assert errors == []
        href = pg.locator("#theme").get_attribute("href")
        assert href == f"style/{style}.css"
        # the style sheet really loaded
        assert pg.evaluate("document.styleSheets.length") >= 3


def test_page_prints_to_pdf(page_of, tmp_path):
    pg, _ = page_of(Document.load(DATA / "report_doc.json"))
    pdf = tmp_path / "p.pdf"
    pg.pdf(path=str(pdf), format="A4")
    assert pdf.read_bytes()[:5] == b"%PDF-"
