"""RamanSuite 2 against RamanSuite 1.3.0, screen by screen and file by file.

    design_ref/matlab/*.png   every stage, tab and window of 1.3.0 (tools/shoot_matlab_ui.m)
    design_ref/python/*.png   the same states in RamanSuite 2 (tools/shoot_python_ui.py)

The screens are laid side by side on one page and compared in a real browser
(Playwright: Edge or Chrome), which writes design_ref/compare.html, open it
to look at the two at once, and the score of each pair. The projects the
two runs leave behind are compared file by file (tools/compare_projects.py).

Make the references again after a change to either window:

    matlab -batch "cd('python/tools'); shoot_matlab_ui"
    uv run python tools/shoot_python_ui.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "design_ref"
MATLAB, PYTHON = REF / "matlab", REF / "python"

if not MATLAB.is_dir() or not PYTHON.is_dir():
    pytest.skip("no reference screens: run tools/shoot_matlab_ui.m and tools/shoot_python_ui.py",
                allow_module_level=True)


def shots(folder: Path) -> set[str]:
    return {p.stem for p in folder.glob("*.png")}


def test_every_matlab_screen_has_a_python_one():
    missing = sorted(shots(MATLAB) - shots(PYTHON))
    assert not missing, f"screens 1.3.0 has and RamanSuite 2 does not: {missing}"


def page(pairs) -> str:
    rows = "".join(
        f'<section data-name="{n}"><h2>{n} <span class=score></span></h2><div class=pair>'
        f'<figure><img class=m src="matlab/{n}.png"><figcaption>RamanSuite 1.3.0 (MATLAB)</figcaption></figure>'
        f'<figure><img class=p src="python/{n}.png"><figcaption>RamanSuite 2 (Python)</figcaption></figure>'
        "</div></section>" for n in pairs)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>RamanSuite screens</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:16px;background:#f8f2e7;color:#3b2f24}}
h2{{font-size:15px;margin:18px 0 6px}}.pair{{display:flex;gap:12px;flex-wrap:wrap}}
figure{{margin:0;flex:1 1 600px}}img{{width:100%;border:1px solid #ded0ba}}
figcaption{{font-size:12px;color:#8a7a66}}.score{{font-weight:normal;color:#8a7a66}}</style>
<script>
// Each pair at one size, grey, then the mean absolute difference (0 same, 1 opposite).
function load(src){{return new Promise(r=>{{const i=new Image();i.onload=()=>r(i);i.src=src;}});}}
async function score(a,b){{const W=340,H=212;const c=document.createElement('canvas');c.width=W;c.height=H;
 const g=c.getContext('2d');const px=[];for(const im of [a,b]){{g.drawImage(im,0,0,W,H);
 const d=g.getImageData(0,0,W,H).data;const v=new Float32Array(W*H);
 for(let k=0;k<W*H;k++)v[k]=(0.3*d[4*k]+0.59*d[4*k+1]+0.11*d[4*k+2])/255;px.push(v);}}
 let s=0;for(let k=0;k<W*H;k++)s+=Math.abs(px[0][k]-px[1][k]);return s/(W*H);}}
async function scoreAll(){{const out={{}};for(const sec of document.querySelectorAll('section')){{
 const [a,b]=await Promise.all([load(sec.querySelector('.m').src),load(sec.querySelector('.p').src)]);
 const v=await score(a,b);out[sec.dataset.name]=v;sec.querySelector('.score').textContent=
 '  difference '+v.toFixed(3);}}return out;}}
</script></head><body><h1 style="font-size:20px">RamanSuite 1.3.0 and RamanSuite 2, side by side</h1>
{rows}</body></html>"""


@pytest.fixture(scope="module")
def browser():
    pw = pytest.importorskip("playwright.sync_api")
    from ramansuite.report import find_browser
    exe = find_browser()
    if not exe:
        pytest.skip("no Edge, Chrome or Chromium on this computer")
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, headless=True,
                              args=["--allow-file-access-from-files"])
        yield b
        b.close()


def test_screens_side_by_side(browser):
    """Every pair on one page in a browser; each pair's difference is small
    enough that the two are the same screen (the same layout, cards, colours
    and plot), whatever the fonts and the anti-aliasing do."""
    pairs = sorted(shots(MATLAB) & shots(PYTHON))
    f = REF / "compare.html"
    f.write_text(page(pairs), encoding="utf-8")
    pg = browser.new_page(viewport={"width": 1400, "height": 900})
    pg.goto(f.as_uri())
    scores = pg.evaluate("scoreAll()")
    (REF / "compare.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    assert set(scores) == set(pairs)
    # the stages themselves: the same screen (a dark/light or a layout swap scores > 0.2)
    stages = {k: v for k, v in scores.items() if not k.startswith("w_")}
    bad = {k: round(v, 3) for k, v in stages.items() if v > 0.12}
    assert not bad, f"screens that differ from 1.3.0's: {bad} (see design_ref/compare.html)"


def test_outputs_match_matlab():
    """The project each run writes: the same files, the same numbers."""
    m = Path(tempfile.gettempdir()) / "rs_ui_ref" / "TFO"
    p = Path(tempfile.gettempdir()) / "rs_ui_ref_py" / "TFO"
    if not (m.is_dir() and p.is_dir()):
        pytest.skip("run tools/shoot_matlab_ui.m and tools/shoot_python_ui.py first")
    sys.path.insert(0, str(ROOT / "tools"))
    from compare_projects import compare, report
    r = compare(m, p)
    (REF / "outputs.txt").write_text(report(r), encoding="utf-8")
    # the raw data, the fits and the tracks are written as 1.3.0 writes them
    for f in ("01 Raw Data/data/10K.txt", "03 Fitting/parameters/params.csv",
              "03 Fitting/parameters/peaks.csv", "03 Fitting/peaks/tracks_tracks.csv"):
        assert f not in r["only_matlab"], f
        assert f not in r["differ"], (f, r["differ"].get(f))
