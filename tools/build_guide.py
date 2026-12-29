"""The user guide as one PDF, made from the help pages (HelpWindow.writeGuide).

A cover, the contents, then every page in the order of contents.json, each on
a new page, with its pictures. The help is the guide's only source, so the two
never differ. Printed by Edge or Chrome in headless mode.

    uv run python tools/build_guide.py [--out file.pdf]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "src" / "ramansuite_app" / "resources"
HELP = RES / "help"
OUT = RES / "RamanSuite_User_Guide.pdf"

PRINT_CSS = "\n".join([
    "@page { size: A4; margin: 16mm 15mm 18mm; }",
    "body { margin: 0; max-width: none; font-size: 11pt; }",
    ".page { break-before: page; }",
    ".cover { text-align: center; padding-top: 60mm; }",
    ".cover img { width: 46mm; } .ct { font-size: 40pt; font-style: normal; margin: 8mm 0 2mm; }",
    ".cs { font-size: 20pt; color: #24406a; margin: 0; } .cv { color: #6b7280; margin: 2mm; }",
    ".toc { break-before: page; } .toc ul { list-style: none; padding-left: 0; }",
    ".toc li { margin: 1.5mm 0 1.5mm 6mm; }",
    ".toc .part { font-weight: bold; margin: 4mm 0 1mm; color: #24406a; }",
    "figure.shot img { max-width: 100%; } h1 { font-size: 24pt; }",
    "figure { break-inside: avoid; }",
])


def guide_pages(items, part="", out=None):
    """The pages of contents.json in reading order, with the part each is in."""
    out = [] if out is None else out
    for it in items:
        if it.get("children"):
            guide_pages(it["children"], it.get("title", ""), out)
        elif it.get("page"):
            out.append(dict(title=it["title"], file=it["page"], part=part))
    return out


def build(pdf: Path = OUT) -> Path:
    sys.path.insert(0, str(HERE.parent / "src"))
    from ramansuite.report.publish import browser_pdf
    from ramansuite_app.session import VERSION
    spec = json.loads((HELP / "contents.json").read_text(encoding="utf-8"))
    css = (HELP / "style.css").read_text(encoding="utf-8")
    toc, body, part = [], [], ""
    for p in guide_pages(spec):
        if p["part"] != part:
            part = p["part"]
            if part:
                toc.append(f"<li class='part'>{part}</li>")
        toc.append(f"<li>{p['title']}</li>")
        html = (HELP / "pages" / p["file"]).read_text(encoding="utf-8")
        html = html.replace("{{version}}", VERSION)
        # links between pages are plain text on paper
        html = re.sub(r'<a data-page="[^"]*">(.*?)</a>', r"<i>\1</i>", html, flags=re.S)
        body.append(f"<section class='page'>{html}</section>")
    cover = ("<section class='cover'><img src='../RamanSuite_icon.png'>"
             "<h1 class='ct'>RamanSuite</h1><p class='cs'>User guide</p>"
             f"<p class='cv'>Version {VERSION}</p><p class='cv'>{date.today():%B %Y}</p></section>")
    html = ("<!doctype html><html><head><meta charset='utf-8'><style>" + css + "\n" + PRINT_CSS
            + "</style></head><body>" + cover + "<section class='toc'><h1>Contents</h1><ul>"
            + "".join(toc) + "</ul></section>" + "\n".join(body) + "</body></html>")
    tmp = HELP / "_guide.html"            # beside images/, so the pictures load
    tmp.write_text(html, encoding="utf-8")
    try:
        ok, msg = browser_pdf(tmp, pdf)
    finally:
        tmp.unlink(missing_ok=True)
    if not ok:
        raise SystemExit(msg)
    return pdf


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    p = build(Path(a.out))
    print("wrote", p, f"{p.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
