"""A report as a list of blocks, written as a web page or as LaTeX (Document.m).

A report is a title block (title, authors, affiliation, date, abstract,
keywords) and a list of blocks, in order:

  heading     a section (level 1) or subsection (level 2), numbered
  text        paragraphs; maths in $...$ or $$...$$, **bold**, *italic*,
              and LaTeX commands such as \\textbf{}, \\emph{}, \\cite{}
  equation    one displayed, numbered equation, in LaTeX
  figure      an image with a numbered caption; width (0..1) and span
  table       rows of cells, the first row the header, with a caption
  references  one reference per line, numbered
  pagebreak   start a new page

The same document is drawn three ways: HTML for the preview and the PDF
(to_html), LaTeX for a journal or Overleaf (to_latex), and JSON to keep it
(save / load), the same JSON as RamanSuite 1.3.0.
"""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from ..util import mlab

TYPES = ("heading", "text", "equation", "figure", "table", "references", "pagebreak")
STYLES = ("article", "magazine", "thesis")
STYLE_NAMES = ("Scientific article", "Magazine feature", "Thesis chapter")

_S = re.S   # MATLAB's regexp lets "." match a newline


def new_id() -> str:
    return "b" + format(random.randint(1, 2 ** 31 - 1), "x") + format(random.randint(1, 2 ** 20), "x")


def block(type: str, *, text: str = "", caption: str = "", file: str = "", width: float = 1,
          span: bool = False, table=None, level: int = 1, source: str = "", id: str = "") -> dict:
    if type not in TYPES:
        raise ValueError(f"Block type must be one of {', '.join(TYPES)}; got {type}.")
    table = [list(r) for r in table] if table else []
    if not table and type == "table":
        table = [["Quantity", "Value"], ["", ""]]
    return dict(Id=id or new_id(), Type=type, Text=text, Caption=caption, File=file,
                Width=float(width), Span=bool(span), Table=table, Level=level, Source=source)


def _today() -> str:
    d = date.today()
    return f"{d.day} {d:%B %Y}"


@dataclass
class Document:
    Title: str = "Raman analysis"
    Authors: str = "Lorem Ipsum, Dolor Sit"
    Affiliation: str = "Lorem ipsum laboratory, Dolor sit amet university"
    Date: str = field(default_factory=_today)
    Abstract: str = ""
    Keywords: str = ""
    Style: str = "article"           # article | magazine | thesis
    Columns: float = 2
    Paper: str = "A4"                # A4 | Letter
    Blocks: list = field(default_factory=list)
    Tex: str = ""                    # LaTeX edited by hand; "" while made from the blocks

    # =========================================================================
    #  Editing (each returns a new document and the block's 0-based index)
    # =========================================================================
    def add(self, type: str, *, at: float = float("inf"), **kw):
        b = block(type, **kw)
        d = self._copy()
        k = int(min(at, len(d.Blocks) - 1)) + 1 if at != float("inf") else len(d.Blocks)
        d.Blocks.insert(k, b)
        return d, k

    def remove(self, k: int) -> "Document":
        d = self._copy()
        del d.Blocks[k]
        return d

    def move(self, k: int, step: int):
        j = k + step
        if j < 0 or j >= len(self.Blocks):
            return self, k
        d = self._copy()
        d.Blocks[k], d.Blocks[j] = d.Blocks[j], d.Blocks[k]
        return d, j

    def duplicate(self, k: int):
        d = self._copy()
        b = copy.deepcopy(d.Blocks[k])
        b["Id"] = new_id()
        d.Blocks.insert(k + 1, b)
        return d, k + 1

    def find(self, id: str):
        for k, b in enumerate(self.Blocks):
            if b["Id"] == id:
                return k
        return None

    def outline(self) -> list[str]:
        """One line per block, as the editor's list shows it."""
        n = self._numbers()
        L = []
        for k, b in enumerate(self.Blocks):
            t = b["Type"]
            if t == "heading":
                L.append(f"{n['sec'][k]}  {b['Text']}" if b["Level"] == 1
                         else f"     {n['sec'][k]}  {b['Text']}")
            elif t == "text":
                L.append("       ¶  " + _clip(b["Text"], 60))
            elif t == "equation":
                L.append(f"       Eq. ({n['eq'][k]})  " + _clip(b["Text"], 40))
            elif t == "figure":
                L.append(f"       Figure {n['fig'][k]}  " + _clip(b["Caption"], 46))
            elif t == "table":
                L.append(f"       Table {n['tab'][k]}  " + _clip(b["Caption"], 48))
            elif t == "references":
                L.append(f"References ({len(_ref_lines(b['Text']))})")
            elif t == "pagebreak":
                L.append("  ----  new page  ----")
        return L

    # =========================================================================
    #  As a web page
    # =========================================================================
    def to_html(self, *, page: bool = True, selected: str = "") -> str:
        n = self._numbers()
        cites = self.citations()
        cols = "two" if self.Columns >= 2 and self.Style != "thesis" else "one"
        h = [f'<div class="sheet {cols} {self.Paper.lower()}">',
             '<header class="front" data-block="front">',
             f'<h1 class="title">{_inline_html(self.Title)}</h1>']
        if self.Authors:
            h.append(f'<p class="authors">{_inline_html(self.Authors)}</p>')
        if self.Affiliation:
            h.append(f'<p class="affil">{_inline_html(self.Affiliation)}</p>')
        if self.Date:
            h.append(f'<p class="date">{_inline_html(self.Date)}</p>')
        if self.Abstract.strip():
            h.append('<div class="abstract"><span class="label">Abstract.</span> '
                     + _paras(self.Abstract, True) + "</div>")
        if self.Keywords:
            h.append(f'<p class="keywords"><b>Keywords:</b> {_inline_html(self.Keywords)}</p>')
        h.append("</header>")
        h.append('<div class="body">')
        for k, b in enumerate(self.Blocks):
            a = f' data-block="{b["Id"]}"'
            if b["Id"] == selected:
                a += ' class="sel"'
            t = b["Type"]
            if t == "heading":
                tag = "h3" if b["Level"] > 1 else "h2"
                h.append(f'<{tag}{a}><span class="no">{n["sec"][k]}</span>'
                         f"{_inline_html(b['Text'])}</{tag}>")
            elif t == "text":
                h.append(f"<div{a}>{_paras(b['Text'], False)}</div>")
            elif t == "equation":
                h.append(f'<div{_add_class(a, "eq")}><div class="math">$$'
                         f"{_esc(_strip_math(b['Text']))}$$</div><div class=\"no\">({n['eq'][k]})"
                         "</div></div>")
            elif t == "figure":
                c = "figure span" if b["Span"] else "figure"
                img = '<div class="todo">[choose an image for this figure]</div>'
                if b["File"]:
                    w = int(mlab.mround(100 * min(max(b["Width"], 0.2), 1)))
                    img = f'<img src="{_esc(b["File"].replace(chr(92), "/"))}" style="width:{w}%">'
                h.append(f"<figure{_add_class(a, c)}>{img}<figcaption><span class=\"lab\">Figure "
                         f"{n['fig'][k]}.</span> {_inline_html(b['Caption'])}</figcaption></figure>")
            elif t == "table":
                c = "tablewrap span" if b["Span"] else "tablewrap"
                h.append(f'<div{_add_class(a, c)}><div class="tcap"><span class="lab">Table '
                         f"{n['tab'][k]}.</span> {_inline_html(b['Caption'])}</div>"
                         f"{_table_html(b['Table'])}</div>")
            elif t == "references":
                # numbered in the order first cited, then the rest
                h.append(f'<div{a}><h2><span class="no"></span>References</h2><ol class="refs">'
                         + "".join(f"<li>{_inline_html(e['text'])}</li>" for e in cites["entries"])
                         + "</ol></div>")
            elif t == "pagebreak":
                h.append(f'<div class="pagebreak"></div><div{_add_class(a, "pagebreak-mark")}>'
                         "new page</div>")
        h.append("</div></div>")
        s = "\n".join(h)
        s = _number_cites(s, cites["keys"])
        if not page:
            return s
        return page_head(self.Style, self.Paper) + s + page_tail()

    def citations(self) -> dict:
        """The references and their numbers: KEYS in the order they are first
        cited in the text (\\cite{key}, \\cite{a,b}), then any never cited;
        ENTRIES in that order, each with its key and the line printed for it."""
        E = []
        for b in self.Blocks:
            if b["Type"] == "references":
                E += _ref_entries(b["Text"])
        cited = []
        for b in self.Blocks:
            src = str(b.get("Text", "")) + " " + str(b.get("Caption", ""))
            for m in re.finditer(r"\\cite\{([^{}]*)\}", src):
                for k in (s.strip() for s in m.group(1).split(",")):
                    if k and k not in cited:
                        cited.append(k)
        keys = [e["key"] for e in E]
        order = [k for k in cited if k in keys] + [k for k in keys if k not in cited]
        entries = [E[keys.index(k)] for k in order]
        return dict(keys=order, entries=entries)

    def bibtex(self) -> str:
        """The report's BibTeX, for references.bib: the entries written in its
        references blocks, and its plain one-line references as
        @misc{ref1, ...}. "" when there is none."""
        raw, plain = [], []
        for b in self.Blocks:
            if b["Type"] != "references":
                continue
            ents, lines = _split_bib(b["Text"])
            raw += ents
            plain += lines
        if not raw:
            return ""
        for i, x in enumerate(plain, start=1):
            raw.append(f"@misc{{ref{i},\n  note = {{{x}}}\n}}")
        return "\n\n".join(raw) + "\n"

    # =========================================================================
    #  As LaTeX
    # =========================================================================
    def to_latex(self) -> str:
        two = self.Columns >= 2 and self.Style != "thesis"
        o = "10pt,letterpaper" if self.Paper == "Letter" else "10pt,a4paper"
        if self.Style == "thesis":
            o = o.replace("10pt", "11pt")
        if two:
            o += ",twocolumn"
        t = ["\\documentclass[" + o + "]{article}",
             "\\usepackage[utf8]{inputenc}",
             "\\usepackage[T1]{fontenc}",
             "\\usepackage{amsmath,amssymb,graphicx,booktabs,xcolor}",
             "\\usepackage[margin=17mm]{geometry}",
             "\\usepackage[font=small,labelfont=bf]{caption}",
             "\\usepackage[hidelinks]{hyperref}",
             "\\setlength{\\columnsep}{7mm}"]
        if self.Style == "magazine":
            t += ["\\usepackage{helvet}",
                  "\\definecolor{accent}{HTML}{1F5FBF}",
                  "\\makeatletter",
                  "\\renewcommand\\section{\\@startsection{section}{1}{\\z@}"
                  "{-3ex plus -1ex}{1.2ex}{\\color{accent}\\large\\bfseries\\sffamily}}",
                  "\\renewcommand\\subsection{\\@startsection{subsection}{2}{\\z@}"
                  "{-2ex plus -1ex}{0.8ex}{\\normalsize\\bfseries\\sffamily}}",
                  "\\makeatother",
                  "\\setcounter{secnumdepth}{0}"]
        t += ["", "\\begin{document}"]
        front = []
        if self.Style == "magazine":
            front.append("{\\color{accent}\\sffamily\\bfseries\\Huge " + _tex_inline(self.Title) + "\\par}")
        else:
            front.append("{\\centering\\LARGE\\bfseries " + _tex_inline(self.Title) + "\\par}")
        front.append("\\vspace{3mm}")
        if self.Authors:
            front.append("{\\centering\\large " + _tex_inline(self.Authors) + "\\par}")
        if self.Affiliation:
            front.append("{\\centering\\small " + _tex_inline(self.Affiliation) + "\\par}")
        if self.Date:
            front.append("{\\centering\\small " + _tex_inline(self.Date) + "\\par}")
        if self.Abstract.strip():
            front.append("\\vspace{4mm}")
            front.append("\\noindent\\begin{minipage}{\\textwidth}\\small\\textbf{Abstract.} "
                         + _tex_paras(self.Abstract) + "\\end{minipage}")
        if self.Keywords:
            front.append("\\par\\vspace{2mm}\\noindent{\\small\\textbf{Keywords:} "
                         + _tex_inline(self.Keywords) + "}")
        front.append("\\vspace{6mm}")
        if two:
            t += ["\\twocolumn[{"] + front + ["}]"]
        else:
            t += front
        t.append("")
        for b in self.Blocks:
            star = "*" if two and b["Span"] else ""
            ty = b["Type"]
            if ty == "heading":
                cmd = "\\subsection" if b["Level"] > 1 else "\\section"
                t.append(cmd + "{" + _tex_inline(b["Text"]) + "}")
            elif ty == "text":
                t.append(_tex_paras(b["Text"]))
            elif ty == "equation":
                t.append("\\begin{equation}\n" + _tex_math(_strip_math(b["Text"])) + "\n\\end{equation}")
            elif ty == "figure":
                if not b["File"]:
                    continue
                t.append("\\begin{figure" + star + "}[tbp]\n\\centering\n\\includegraphics[width="
                         + "%.2f" % min(max(b["Width"], 0.2), 1) + "\\linewidth]{"
                         + b["File"].replace("\\", "/") + "}\n\\caption{" + _tex_inline(b["Caption"])
                         + "}\n\\end{figure" + star + "}")
            elif ty == "table":
                t.append("\\begin{table" + star + "}[tbp]\n\\centering\n\\caption{"
                         + _tex_inline(b["Caption"]) + "}\n" + _table_tex(b["Table"])
                         + "\\end{table" + star + "}")
            elif ty == "references":
                if self.bibtex():
                    # BibTeX: references.bib beside the .tex (publish writes
                    # it), every entry listed, cited or not
                    t.append("\\nocite{*}")
                    t.append("\\bibliographystyle{unsrt}")
                    t.append("\\bibliography{references}")
                else:
                    r = _ref_lines(b["Text"])
                    t.append("\\begin{thebibliography}{99}")
                    for i, x in enumerate(r, start=1):
                        t.append(f"\\bibitem{{ref{i}}} " + _tex_inline(x))
                    t.append("\\end{thebibliography}")
            elif ty == "pagebreak":
                t.append("\\clearpage")
            t.append("")
        t.append("\\end{document}")
        return "\n".join(t)

    # =========================================================================
    #  Keeping it
    # =========================================================================
    def save(self, file) -> None:
        S = {p: getattr(self, p) for p in ("Title", "Authors", "Affiliation", "Date", "Abstract",
                                           "Keywords", "Style", "Columns", "Paper", "Tex")}
        S["Blocks"] = [dict(b, Table=[[str(c) for c in r] for r in b["Table"]]) for b in self.Blocks]
        S["Version"] = 1
        Path(file).write_text(json.dumps(S, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def load(file) -> "Document":
        S = json.loads(Path(file).read_text(encoding="utf-8-sig"))
        d = Document()
        for p in ("Title", "Authors", "Affiliation", "Date", "Abstract", "Keywords", "Style",
                  "Paper", "Tex"):
            if p in S:
                d.__dict__[p] = "" if S[p] is None or S[p] == [] else str(S[p])
        if "Columns" in S:
            d.Columns = float(S["Columns"])
        L = S.get("Blocks") or []
        if isinstance(L, dict):          # MATLAB writes one block as an object
            L = [L]
        out = []
        for b in L:
            e = block("text", id="x")
            for f in e:
                if f not in b:
                    continue
                v = b[f]
                if f == "Table":
                    if not v:
                        v = []
                    elif isinstance(v[0], list):
                        v = [[str(c) for c in r] for r in v]
                    else:                    # one row, as MATLAB writes a 1-by-n array
                        v = [[str(c) for c in v]]
                elif f in ("Width",):
                    v = float(v)
                elif f == "Level":
                    v = int(v)
                elif f == "Span":
                    v = bool(v)
                else:
                    v = "" if v is None or v == [] else str(v)
                e[f] = v
            out.append(e)
        d.Blocks = out
        return d

    #, private ----------------------------------------------------------------
    def _copy(self) -> "Document":
        return copy.deepcopy(self)

    def _numbers(self) -> dict:
        nb = len(self.Blocks)
        n = dict(sec=[""] * nb, fig=[0] * nb, tab=[0] * nb, eq=[0] * nb)
        s1 = s2 = f = t = e = 0
        for k, b in enumerate(self.Blocks):
            ty = b["Type"]
            if ty == "heading":
                if b["Level"] <= 1:
                    s1 += 1
                    s2 = 0
                    n["sec"][k] = str(s1)
                else:
                    s2 += 1
                    n["sec"][k] = f"{s1}.{s2}"
            elif ty == "figure":
                f += 1
                n["fig"][k] = f
            elif ty == "table":
                t += 1
                n["tab"][k] = t
            elif ty == "equation":
                e += 1
                n["eq"][k] = e
        return n


def page_head(style: str, paper: str = "A4") -> str:
    """Everything above the report: styles, KaTeX, paper size."""
    return ('<!DOCTYPE html><html><head><meta charset="utf-8">\n'
            '<link rel="stylesheet" href="katex/katex.min.css">\n'
            '<link rel="stylesheet" href="style/base.css">\n'
            f'<link id="theme" rel="stylesheet" href="style/{style}.css">\n'
            f'<style id="paper">@page {{ size: {paper}; }}</style>\n'
            '<script src="katex/katex.min.js"></script>\n'
            '<script src="katex/contrib/auto-render.min.js"></script>\n'
            '</head><body><div id="root">\n')


def page_tail() -> str:
    return "\n</div><script>" + math_script() + \
        "typeset(document.getElementById('root'));</script></body></html>"


def math_script() -> str:
    """Typesets every $...$ and $$...$$ with KaTeX."""
    return ("function typeset(el){ if (window.renderMathInElement) "
            "renderMathInElement(el, {delimiters:["
            "{left:'$$',right:'$$',display:true},{left:'\\\\[',right:'\\\\]',display:true},"
            "{left:'$',right:'$',display:false},{left:'\\\\(',right:'\\\\)',display:false}],"
            "throwOnError:false, strict:'ignore'}); }\n")


# =============================================================================
#  Text to HTML
# =============================================================================
_PARA = re.compile(r"\r?\n\s*\r?\n")


def _paras(txt: str, inline: bool) -> str:
    p = [s.strip() for s in _PARA.split(str(txt))]
    p = [s for s in p if s]
    if not p:
        return ""
    if inline:
        return " ".join(_inline_html(s) for s in p)
    return "".join(f"<p>{_inline_html(s)}</p>" for s in p)


def _multi_replace(t: str, old, new) -> str:
    """MATLAB replace(str, old, new) with several patterns: one left-to-right pass."""
    rx = re.compile("|".join(re.escape(o) for o in old))
    m = dict(zip(old, new))
    return rx.sub(lambda g: m[g.group(0)], t)


_TODO = re.compile(r"\[\[(TODO|todo)?:?\s*([^\]]*?)\]\]", _S)
_BOLD = re.compile(r"\*\*(.+?)\*\*", _S)
_ITAL = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", _S)


def _inline_html(txt) -> str:
    parts, is_math = _split_math(str(txt))
    for i, p in enumerate(parts):
        if is_math[i]:
            parts[i] = _esc(p)
            continue
        t = _esc(p)
        t = _TODO.sub(lambda m: f'<span class="todo">[{m.group(2)}]</span>', t)
        t = _BOLD.sub(r"<b>\1</b>", t)
        t = _ITAL.sub(r"<i>\1</i>", t)
        t = re.sub(r"\\textbf\{([^{}]*)\}", r"<b>\1</b>", t)
        t = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", r"<i>\1</i>", t)
        t = re.sub(r"\\textsc\{([^{}]*)\}", r'<span style="font-variant:small-caps">\1</span>', t)
        t = re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", t)
        t = re.sub(r"\\cite\{([^{}]*)\}", r'<span class="cite" data-k="\1">[\1]</span>', t)
        t = re.sub(r"\\ref\{([^{}]*)\}", r"[\1]", t)
        t = re.sub(r"\\(textsuperscript)\{([^{}]*)\}", r"<sup>\2</sup>", t)
        t = _multi_replace(t, ["\\%", "\\&amp;", "\\#", "\\_", "---", "--", "``", "''", "~", "\\\\"],
                           ["%", "&amp;", "#", "_", "&mdash;", "&ndash;", "&ldquo;", "&rdquo;",
                            "&nbsp;", "<br>"])
        t = t.replace("\n", " ")
        parts[i] = t
    return "".join(parts)


_MATH = re.compile(r"(\$\$.+?\$\$|\\\[.+?\\\]|(?<!\\)\$[^$]+?(?<!\\)\$|\\\(.+?\\\))", _S)


def _split_math(t: str):
    """Text and maths, alternating: $$..$$, \\[..\\], $..$, \\(..\\)."""
    parts, is_math = [], []
    pos = 0
    for m in _MATH.finditer(t):
        parts.append(t[pos:m.start()])
        is_math.append(False)
        parts.append(m.group(0))
        is_math.append(True)
        pos = m.end()
    parts.append(t[pos:])
    is_math.append(False)
    return parts, is_math


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _add_class(a: str, c: str) -> str:
    if 'class="sel"' in a:
        return a.replace('class="sel"', f'class="{c} sel"')
    return a + f' class="{c}"'


def _table_html(C) -> str:
    if not C:
        return ""
    s = ('<table class="data"><thead><tr>' + "".join(f"<th>{_inline_html(c)}</th>" for c in C[0])
         + "</tr></thead><tbody>")
    for r in C[1:]:
        s += "<tr>" + "".join(f"<td>{_inline_html(c)}</td>" for c in r) + "</tr>"
    return s + "</tbody></table>"


def _ref_entries(t) -> list[dict]:
    """The references written in a block: BibTeX entries (each by its key,
    the line printed from its fields) and plain one-line references (keys
    ref1, ref2, ...)."""
    E = []
    ents, lines = _split_bib(t)
    for e in ents:
        f = _bib_fields(e)
        if "key_" in f:
            E.append(dict(key=f["key_"], text=_bib_line(f)))
    for i, x in enumerate(lines, start=1):
        E.append(dict(key=f"ref{i}", text=x))
    return E


def _split_bib(t):
    """BibTeX entries (@type{...}, braces balanced) and the plain lines left over."""
    t = str(t)
    ents, cut = [], [False] * len(t)
    for m in re.finditer(r"@\w+\s*\{", t):
        depth, e0 = 0, -1
        for j in range(m.start(), len(t)):
            if t[j] == "{":
                depth += 1
            elif t[j] == "}":
                depth -= 1
                if depth == 0:
                    e0 = j
                    break
        if e0 < 0:
            continue
        ents.append(t[m.start():e0 + 1])
        for j in range(m.start(), e0 + 1):
            cut[j] = True
    rest = "".join(c for c, x in zip(t, cut) if not x) if any(cut) else t
    lines = _ref_lines(rest)
    if ents:
        lines = [x for x in lines if not x.startswith("%")]
    return ents, lines


def _bib_fields(e) -> dict:
    """One BibTeX entry's key and fields (lower-case names), braces removed."""
    f = {}
    k = re.match(r"^@\w+\s*\{\s*([^,\s]+)\s*,", e)
    if not k:
        return f
    f["key_"] = k.group(1)
    for m in re.finditer(r'(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|"[^"]*"|\d+)', e):
        name = m.group(1).lower()
        v = m.group(2).strip()
        v = re.sub(r'^[{"]|[}"]$', "", v)
        v = re.sub(r"[{}]", "", v)
        f[name] = re.sub(r"\s+", " ", v).strip()
    return f


def _bib_line(f: dict) -> str:
    """A reference as printed: Authors, Title, Journal Volume, Pages (Year)."""
    g = lambda n: f.get(n, "")  # noqa: E731
    au = g("author")
    if au:
        a = [x.strip() for x in au.split(" and ")]
        for i, x in enumerate(a):
            if "," in x:                                   # "Last, First" -> "First Last"
                p = [y.strip() for y in x.split(",")]
                a[i] = (p[1] + " " + p[0]).strip()
        au = a[0] + " et al." if len(a) > 3 else ", ".join(a)
    src = g("journal") or g("booktitle") or g("publisher")
    bits = [b for b in (au, g("title"), (src + " " + g("volume")).strip(), g("pages")) if b]
    s = ", ".join(bits)
    if g("year"):
        s += f" ({g('year')})"
    if g("note") and not s:
        s = g("note")
    return s + "."


def _number_cites(s: str, keys) -> str:
    """The preview's citations as numbers: [1], [1, 3], in the order cited."""
    def num(m):
        ks = [k.strip() for k in m.group(1).split(",")]
        return '<span class="cite">[' + ", ".join(str(keys.index(k) + 1) if k in keys else "?"
                                                 for k in ks) + "]</span>"
    return re.sub(r'<span class="cite" data-k="([^"]*)">[^<]*</span>', num, s)


def _ref_lines(t) -> list[str]:
    r = [s.strip() for s in str(t).split("\n")]
    r = [s for s in r if s]
    return [re.sub(r"^\[?\d+[\].]\s*", "", s) for s in r]


def _strip_math(t) -> str:
    s = str(t).strip()
    s = re.sub(r"^\$\$(.*)\$\$$", r"\1", s, flags=_S)
    s = re.sub(r"^\\\[(.*)\\\]$", r"\1", s, flags=_S)
    s = re.sub(r"^\$(.*)\$$", r"\1", s, flags=_S)
    return s.strip()


def _clip(t, n: int) -> str:
    t = re.sub(r"\s+", " ", str(t))
    return t[:n - 1] + "..." if len(t) > n else t


# =============================================================================
#  Text to LaTeX
# =============================================================================
def _tex_paras(txt) -> str:
    p = [s.strip() for s in _PARA.split(str(txt))]
    p = [s for s in p if s]
    return "\n\n".join(_tex_inline(s) for s in p)


def _tex_inline(txt) -> str:
    """Your LaTeX commands kept, bare specials escaped, markdown and Unicode made LaTeX."""
    parts, is_math = _split_math(str(txt))
    a, text_form, _ = _unicode_map()
    for i, p in enumerate(parts):
        if is_math[i]:
            parts[i] = _tex_math(p)
            continue
        t = _TODO.sub(lambda m: f"\\textit{{[{m.group(2)}]}}", p)
        t = _BOLD.sub(lambda m: f"\\textbf{{{m.group(1)}}}", t)
        t = _ITAL.sub(lambda m: f"\\emph{{{m.group(1)}}}", t)
        t = re.sub(r"(?<!\\)([%&#_])", r"\\\1", t)
        t = re.sub(r"(?<!\\)\^", r"\\^{}", t)
        t = _multi_replace(t, a, text_form)
        parts[i] = t
    return "".join(parts)


def _tex_math(t) -> str:
    a, _, math_form = _unicode_map()
    return _multi_replace(str(t), a, math_form)


_UNI = [
    ("⁻¹", "$^{-1}$", "^{-1}"), ("⁻²", "$^{-2}$", "^{-2}"), ("²", "$^{2}$", "^{2}"),
    ("³", "$^{3}$", "^{3}"), ("÷", "$\\div$", "\\div "), ("×", "$\\times$", "\\times "),
    ("±", "$\\pm$", "\\pm "), ("°", "$^\\circ$", "^\\circ "), ("χ", "$\\chi$", "\\chi "),
    ("μ", "$\\mu$", "\\mu "), ("Δ", "$\\Delta$", "\\Delta "), ("ω", "$\\omega$", "\\omega "),
    ("Γ", "$\\Gamma$", "\\Gamma "), ("α", "$\\alpha$", "\\alpha "), ("β", "$\\beta$", "\\beta "),
    ("γ", "$\\gamma$", "\\gamma "), ("λ", "$\\lambda$", "\\lambda "), ("σ", "$\\sigma$", "\\sigma "),
    ("τ", "$\\tau$", "\\tau "), ("θ", "$\\theta$", "\\theta "), ("ν", "$\\nu$", "\\nu "),
    ("Å", "\\AA{}", "\\text{\\AA}"), ("≈", "$\\approx$", "\\approx "), ("≤", "$\\leq$", "\\leq "),
    ("≥", "$\\geq$", "\\geq "), ("→", "$\\to$", "\\to "), ("·", "$\\cdot$", "\\cdot "),
    ("\u2013", "--", "-"), ("\u2014", "---", "-"), ("’", "'", "'"),
    ("“", "``", ""), ("”", "''", ""), ("\u00a0", "~", "~")]


def _unicode_map():
    return [u[0] for u in _UNI], [u[1] for u in _UNI], [u[2] for u in _UNI]


def _table_tex(C) -> str:
    if not C:
        return ""
    nc = len(C[0])
    s = "\\begin{tabular}{" + "c" * nc + "}\n\\toprule\n"
    s += " & ".join(_tex_inline(c) for c in C[0]) + " \\\\\n\\midrule\n"
    for r in C[1:]:
        s += " & ".join(_tex_inline(c) for c in r) + " \\\\\n"
    return s + "\\bottomrule\n\\end{tabular}\n"
