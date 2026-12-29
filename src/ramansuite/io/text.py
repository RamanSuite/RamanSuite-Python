"""Delimited text: layout detection and reading (ports of sniffText.m and readText.m)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from ..spectrum import Spectrum, SpectrumError
from ..util.mlab import str2double


@dataclass(frozen=True)
class TextFormat:
    """What sniff_text found: everything needed to read the file again."""

    delimiter: str = "\t"
    header_lines: int = 0
    comment_char: str = ""
    decimal_comma: bool = False
    n_columns: int = 0
    column_names: tuple = ()
    n_data_lines: int = 0
    encoding: str = "UTF-8"
    confidence: float = 0.0
    file: str = ""

    def with_(self, **kw) -> "TextFormat":
        return replace(self, **kw)


def read_lines(file, n_max: Optional[int] = None) -> list[str]:
    """The file's lines: UTF-8 (a BOM dropped), CR stripped."""
    with open(file, "r", encoding="utf-8", errors="replace", newline="") as f:
        text = f.read() if n_max is None else _head(f, n_max)
    if text.startswith("﻿"):
        text = text[1:]
    lines = text.split("\n")
    if lines and lines[-1] == "" and text.endswith("\n"):
        lines = lines[:-1]
    lines = [ln[:-1] if ln.endswith("\r") else ln for ln in lines]
    return lines[:n_max] if n_max is not None else lines


def _head(f, n):
    out = []
    for _ in range(n):
        ln = f.readline()
        if not ln:
            break
        out.append(ln)
    return "".join(out)


# =========================================================================
#  sniffText
# =========================================================================
def sniff_text(file, *, sample_lines: int = 400, delimiter: str = "") -> TextFormat:
    """Work out the layout of a delimited text file by inspection."""
    file = str(file)
    if not Path(file).is_file():
        raise SpectrumError("raman:io:fileNotFound", f"No such file: {file}")
    lines = read_lines(file, sample_lines)
    if not lines:
        raise SpectrumError("raman:io:emptyFile", f"File is empty: {file}")

    comment = ""
    for ch in ("#", "%", "//", "!", "'"):
        n = sum(1 for ln in lines if ln.strip().startswith(ch))
        if 0 < n < len(lines):
            comment = ch
            break

    candidates = [delimiter] if delimiter else ["\t", ",", ";", "|", " "]
    best = dict(delim="\t", nCols=0, start=len(lines), count=0, decimalComma=False, score=-1)
    for d in candidates:
        for dec in (False, True):
            r = _score(lines, d, dec)
            if r["score"] > best["score"]:
                best = dict(r, delim=d, decimalComma=dec)
    if best["count"] == 0:
        raise SpectrumError(
            "raman:io:noDataFound",
            f"Could not find a numeric data block in {file}.\nInspected {len(lines)} lines. "
            f"The first looks like:\n  {lines[0]}\nIf this is a binary instrument file, it needs "
            "a dedicated reader (see ramansuite.io.importers).")

    header = best["start"]
    names: tuple = ()
    for k in range(header - 1, -1, -1):
        cand = lines[k].strip()
        if not cand:
            continue
        if comment and cand.startswith(comment):
            cand = cand[len(comment):].strip()
        cand = re.sub(r"^(columns?|channels?)\s*[:=]\s*", "", cand, flags=re.I)
        parts = _split_row(cand, best["delim"])
        if len(parts) == best["nCols"] and not all(_is_num_token(p, best["decimalComma"]) for p in parts):
            names = tuple(p.strip() for p in parts)
            break
    return TextFormat(delimiter=best["delim"], header_lines=header, comment_char=comment,
                      decimal_comma=best["decimalComma"], n_columns=best["nCols"],
                      column_names=names, n_data_lines=best["count"], encoding="UTF-8",
                      confidence=min(1.0, best["count"] / max(1, len(lines) - header)), file=file)


def _score(lines, delim, dec):
    """The longest run of trailing lines with one plural column count."""
    if dec:
        num = r"[-+]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][-+]?\d+)?"
    else:
        num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    num = r"(?:" + num + r"|[-+]?(?i:nan|inf))"
    if delim == " ":
        pat = re.compile(r"\s*" + num + r"(?:\s+" + num + r")*\s*", re.ASCII)
    else:
        pad = " *" if delim == "\t" else r"[ \t]*"
        pat = re.compile(r"\s*" + num + r"(?:" + pad + re.escape(delim) + pad + num + r")*\s*", re.ASCII)
    n = len(lines)
    cols = np.zeros(n, int)
    for i, ln in enumerate(lines):
        if pat.fullmatch(ln):
            cols[i] = len(ln.split()) if delim == " " else ln.count(delim) + 1
    r = dict(nCols=0, start=n, count=0, score=-1)
    nz = np.flatnonzero(cols > 0)
    if nz.size == 0:
        return r
    last = nz[-1]
    target = cols[last]
    if target < 2 and delim != " ":
        return r
    k = last
    while k >= 0 and cols[k] == target:
        k -= 1
    start = k + 1
    run = last - start + 1
    return dict(nCols=int(target), start=int(start), count=int(run),
                score=run * 10 + target - 0.5 * (delim == " ") - 0.25 * dec)


def _split_row(s, delim):
    if delim == " ":
        return [p for p in re.sub(r"\s+", " ", s).strip().split(" ") if p]
    return s.split(delim)


def _is_num_token(t, dec) -> bool:
    t = t.strip()
    has_comma = "," in t
    if dec:
        t = t.replace(",", ".")
    ok = (not np.isnan(str2double(t)) or t.lower() in ("nan", "inf", "-inf", "+inf")) and len(t) > 0
    if not dec:
        ok = ok and not has_comma
    return ok


# =========================================================================
#  readText
# =========================================================================
def read_text(file, *, x_column: int = 1, y_column=None, format: Optional[TextFormat] = None,
              delimiter: str = "", header_lines: int = -1, sort: bool = True, name: str = ""):
    """A Spectrum, or a list of them when the file holds several y columns.
    Column numbers are 1-based, as in the file (and in MATLAB)."""
    file = str(file)
    M = None
    fmt = None
    if not delimiter and header_lines < 0 and (format is None or not format.decimal_comma):
        M, fmt = _fast_numeric(file)
    if M is None:
        fmt = format if format is not None else sniff_text(file, delimiter=delimiter)
        if header_lines >= 0:
            fmt = fmt.with_(header_lines=int(header_lines))
        M = _read_numeric(file, fmt)
    if M is None or M.size == 0:
        raise SpectrumError("raman:io:noData", f"No numeric rows read from {file}.")
    if M.shape[1] < 2:
        raise SpectrumError("raman:io:tooFewColumns",
                            f"{file} parsed as {M.shape[1]} column(s); a spectrum needs at least an x "
                            f"and a y. Detected delimiter was '{fmt.delimiter}'; override it with "
                            "delimiter= if that is wrong.")
    xc = int(x_column)
    if xc < 1 or xc > M.shape[1]:
        raise SpectrumError("raman:io:badColumn",
                            f"XColumn {xc} is out of range; the file has {M.shape[1]} columns.")
    yc = [c for c in range(1, M.shape[1] + 1) if c != xc] if y_column is None or np.size(y_column) == 0 \
        else [int(c) for c in np.atleast_1d(y_column)]
    bad = [c for c in yc if c < 1 or c > M.shape[1]]
    if bad:
        raise SpectrumError("raman:io:badColumn",
                            f"YColumn {bad} is out of range; the file has {M.shape[1]} columns.")
    base = name or Path(file).stem
    x = M[:, xc - 1]
    out = []
    for c in yc:
        nm = base
        if len(yc) > 1:
            nm = (f"{base} / {fmt.column_names[c - 1]}" if fmt.column_names and c <= len(fmt.column_names)
                  else f"{base} / col{c}")
        s = Spectrum(x, M[:, c - 1], name=nm, source=file)
        if fmt.column_names and xc <= len(fmt.column_names):
            u = _unit_from_label(fmt.column_names[xc - 1])
            if u:
                s = s.with_(x_unit=u)
        if sort:
            s = s.sortx()
        s = s.add_history("readText", dict(file=file, delimiter=fmt.delimiter,
                                           headerLines=fmt.header_lines,
                                           decimalComma=fmt.decimal_comma, xColumn=xc, yColumn=c))
        out.append(s)
    return out[0] if len(out) == 1 else out


_LEAD_NUM = re.compile(r"^[-+]?(\d|\.\d)", re.ASCII)
_SCAN_NUM = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)$",
                       re.IGNORECASE | re.ASCII)


def _fast_numeric(file):
    """Whitespace- or tab-separated numbers under at most a few text lines;
    (None, None) for anything else."""
    with open(file, "r", encoding="utf-8", errors="replace", newline="") as f:
        txt = f.read()
    if txt.startswith("﻿"):
        txt = txt[1:]
    if not txt or any(c in txt for c in ",;|"):
        return None, None
    lines = txt.split("\n")
    n_lines = len(lines)
    hdr = 0
    names: tuple = ()
    while hdr < min(5, n_lines):
        line = lines[hdr].strip()
        if line and _LEAD_NUM.match(line):
            break
        if "\t" in line:
            names = tuple(p.strip() for p in re.split(r"\t+", line) if p != "") if line else ()
        elif line:
            names = tuple(line.split())
        hdr += 1
    if hdr == min(5, n_lines):
        return None, None
    body_lines = lines[hdr:]
    first = body_lines[0].strip()
    toks = first.split()
    n_cols = 0
    for t in toks:
        if not _SCAN_NUM.match(t):
            break
        n_cols += 1
    if n_cols < 2:
        return None, None
    vals = []
    for t in "\n".join(body_lines).split():
        if not _SCAN_NUM.match(t):
            return None, None
        vals.append(float(t))
    if len(vals) % n_cols:
        return None, None
    M = np.array(vals, dtype=float).reshape(-1, n_cols)
    M = M[np.isfinite(M[:, 0])]
    delim = "\t" if "\t" in first else " "
    if len(names) != n_cols:
        names = ()
    return M, TextFormat(delimiter=delim, header_lines=hdr, comment_char="", decimal_comma=False,
                         n_columns=n_cols, column_names=names, n_data_lines=M.shape[0],
                         encoding="", confidence=1.0, file=str(file))


def _read_numeric(file, fmt: TextFormat) -> np.ndarray:
    lines = read_lines(file)
    if fmt.header_lines > 0 and len(lines) > fmt.header_lines:
        lines = lines[fmt.header_lines:]
    lines = [ln.strip() for ln in lines]
    lines = [ln for ln in lines if ln]
    if fmt.comment_char:
        lines = [ln for ln in lines if not ln.startswith(fmt.comment_char)]
    if fmt.decimal_comma:
        if fmt.delimiter == ",":
            raise SpectrumError("raman:io:ambiguousComma",
                                f"{file} appears to use a comma as both delimiter and decimal mark; "
                                "pass delimiter= explicitly.")
        lines = [ln.replace(",", ".") for ln in lines]
    nc = fmt.n_columns
    M = np.full((len(lines), max(nc, 2)), np.nan)
    for k, ln in enumerate(lines):
        if fmt.delimiter == " ":
            p = ln.split()
        elif fmt.decimal_comma:
            p = [t for t in ln.split(fmt.delimiter) if t.strip()]
        else:
            p = ln.split(fmt.delimiter)   # an empty field is a missing value
        m = min(len(p), M.shape[1])
        M[k, :m] = [str2double(t) for t in p[:m]]
    M = M[:, :max(nc, 2)]
    return M[np.isfinite(M[:, 0])]


def _unit_from_label(label: str) -> str:
    m = re.search(r"\(([^)]+)\)", label)
    if m:
        return m.group(1)
    m = re.search(r"/\s*(\S+)\s*$", label)
    return m.group(1) if m else ""
