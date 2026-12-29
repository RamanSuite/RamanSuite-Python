"""Write a report: PDF, web page and/or LaTeX (publish.m, assets.m,
publish_browser.m, publish_latex.m).

Formats
  "pdf"       the report exactly as previewed, printed to PDF by the web
              browser on the computer (Edge, Chrome or Chromium)
  "html"      report.html with its figures, styles and KaTeX beside it
  "tex"       report.tex and its figures, for a journal or Overleaf
  "latexpdf"  report.tex compiled by pdflatex, if LaTeX is installed
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from .document import Document

RESOURCES = Path(__file__).parent / "resources"


def assets(folder) -> None:
    """KaTeX and the styles beside a report page (styles copied every time)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for src, dst in (("katex", "katex"), ("style", "style")):
        s, d = RESOURCES / src, folder / dst
        if src == "style" or not d.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True)


def publish(doc: Document, folder, *, formats=("pdf", "html"), name: str = "report"):
    """(files, log): what was written, and what went wrong if anything did."""
    folder = Path(folder)
    files, log = [], []
    assets(folder)
    html = folder / f"{name}.html"
    _write_text(html, doc.to_html())
    if "html" in formats:
        files.append(str(html))
    if "pdf" in formats:
        pdf = folder / f"{name}.pdf"
        ok, msg = browser_pdf(html, pdf)
        if ok:
            files.append(str(pdf))
        else:
            log.append(msg)
    if "tex" in formats or "latexpdf" in formats:
        tex = folder / f"{name}.tex"
        src = doc.Tex if doc.Tex.strip() else doc.to_latex()
        _write_text(tex, src)
        files.append(str(tex))
        # BibTeX references: references.bib beside the .tex, as it expects
        bib = doc.bibtex()
        if bib:
            _write_text(folder / "references.bib", bib)
            files.append(str(folder / "references.bib"))
        if "latexpdf" in formats:
            ok, msg, pdf = latex_pdf(tex)
            if ok:
                files.append(str(pdf))
            else:
                log.append(msg)
    if "html" not in formats and "pdf" not in formats:
        try:
            html.unlink()
        except OSError:
            pass
    return files, log


def _write_text(file: Path, s: str) -> None:
    file.write_text(s, encoding="utf-8", newline="")


@lru_cache(maxsize=1)
def find_browser() -> str:
    """A browser that can print a page to PDF, or ""."""
    c = []
    if sys.platform == "win32":
        for root in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", ""),
                     os.environ.get("LOCALAPPDATA", "")):
            if root:
                c += [Path(root, "Microsoft", "Edge", "Application", "msedge.exe"),
                      Path(root, "Google", "Chrome", "Application", "chrome.exe")]
    elif sys.platform == "darwin":
        c = [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
             Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
             Path("/Applications/Chromium.app/Contents/MacOS/Chromium")]
    else:
        for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            p = shutil.which(n)
            if p:
                c.append(Path(p))
    for f in c:
        if f.is_file():
            return str(f)
    return ""


def browser_pdf(html: Path, pdf: Path):
    """Print the page to PDF with a headless browser: (ok, message)."""
    exe = find_browser()
    if not exe:
        return False, ("No Edge, Chrome or Chromium was found to print the PDF. Open report.html "
                       "and print it to PDF, or publish via LaTeX.")
    if pdf.is_file():
        try:
            pdf.unlink()
        except OSError:
            pass
    url = Path(html).resolve().as_uri()
    # a profile of its own, or a browser already open takes the job and returns
    # at once with nothing printed (publish.m)
    import tempfile
    prof = Path(tempfile.gettempdir()) / "ramansuite_pdf_profile"
    cmd = [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--user-data-dir={prof}", "--no-first-run",
           "--run-all-compositor-stages-before-draw", "--virtual-time-budget=8000",
           f"--print-to-pdf={pdf}", url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        st = r.returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        out, st = str(e), -1
    ok = wait_for_file(pdf) if st == 0 else pdf.is_file()
    return ok, "" if ok else f"The browser could not print the PDF ({st}): {out}"


def wait_for_file(f: Path, timeout: float = 30.0) -> bool:
    """Edge on Windows hands a headless job to a process of its own and
    returns at once (exit code 0); the file comes a moment later. Wait for it
    to be there and to stop growing."""
    import time
    end = time.monotonic() + timeout
    last = -1
    while time.monotonic() < end:
        if f.is_file():
            n = f.stat().st_size
            if n > 0 and n == last:
                return True
            last = n
        time.sleep(0.25)
    return f.is_file() and f.stat().st_size > 0


@lru_cache(maxsize=1)
def find_latex() -> str:
    """pdflatex on this computer, or ""."""
    p = shutil.which("pdflatex")
    if p:
        return p
    c = []
    if sys.platform == "win32":
        c = [Path(os.environ.get("LOCALAPPDATA", ""), "Programs", "MiKTeX", "miktex", "bin", "x64",
                  "pdflatex.exe"),
             Path(os.environ.get("ProgramFiles", ""), "MiKTeX", "miktex", "bin", "x64", "pdflatex.exe")]
        c += sorted(Path("C:/texlive").glob("*/bin/windows/pdflatex.exe"))[-1:]
    else:
        c = [Path("/Library/TeX/texbin/pdflatex"), Path("/usr/bin/pdflatex"),
             Path("/usr/local/bin/pdflatex")]
    for f in c:
        if f.is_file():
            return str(f)
    return ""


def latex_pdf(tex: Path):
    """pdflatex twice in the folder of the .tex: (ok, message, pdf)."""
    tex = Path(tex)
    job = tex.stem + "_latex"
    pdf = tex.parent / f"{job}.pdf"
    exe = find_latex()
    if not exe:
        return False, ("pdflatex was not found. Install MiKTeX, TeX Live or MacTeX, or upload "
                       "report.tex and its figures to Overleaf."), pdf
    # with a references.bib: LaTeX, then BibTeX, then LaTeX twice more
    if (tex.parent / "references.bib").is_file() and "\\bibliography{" in tex.read_text(
            encoding="utf-8", errors="replace"):
        subprocess.run([exe, "-interaction=nonstopmode", f"-jobname={job}", tex.name], cwd=tex.parent,
                       capture_output=True, text=True, errors="replace")
        bt = str(Path(exe).with_name("bibtex" + Path(exe).suffix)) if Path(exe).parent != Path(".") else "bibtex"
        if Path(bt).is_file() or bt == "bibtex":
            try:
                subprocess.run([bt, job], cwd=tex.parent, capture_output=True, text=True, errors="replace")
            except OSError:
                pass
    for _ in range(2):
        r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", f"-jobname={job}",
                            tex.name], cwd=tex.parent, capture_output=True, text=True,
                           errors="replace")
        if r.returncode != 0:
            lines = r.stdout.splitlines()
            err = [s for s in lines if s.startswith("!") or "Error" in s] or lines[-7:]
            return False, "pdflatex stopped: " + " | ".join(s.strip() for s in err[:4]), pdf
    for e in (".aux", ".log", ".out", ".bbl", ".blg"):
        f = tex.parent / (job + e)
        if f.is_file():
            f.unlink()
    return pdf.is_file(), "", pdf
