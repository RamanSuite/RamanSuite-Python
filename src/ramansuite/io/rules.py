"""Experiment variables read from file names (port of MetaRules.m).

A rule: Var, Pattern (a regular expression with one capturing group),
Source ("name", "path" or "header"), Type ("double" or "string"), an optional
Transform (MATLAB syntax, e.g. "@(v) v*60"), Unit and Enabled. The first rule
that matches wins for a given Var. Rules are saved as the same JSON the
MATLAB app writes, so rule files move between the two.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional

import pandas as pd

from ..model.expression import matlab_function
from ..spectrum import SpectrumError
from ..util.mlab import matlab_regex, str2double


@dataclass(frozen=True)
class Rule:
    Var: str
    Pattern: str
    Source: str = "name"
    Type: str = "double"
    Transform: str = ""
    Unit: str = ""
    Enabled: bool = True


class MetaRules:
    def __init__(self, rules=()):
        self.rules: tuple[Rule, ...] = tuple(rules)
        self._compiled: dict = {}

    #, editing (each returns a new set) -------------------------------------
    def add(self, var, pattern, *, source="name", type="double", transform="", unit="",
            enabled=True, first=False) -> "MetaRules":
        if source not in ("name", "path", "header"):
            raise SpectrumError("raman:io:badSource",
                                f"Source must be 'name', 'path' or 'header', got '{source}'.")
        if type not in ("double", "string"):
            raise SpectrumError("raman:io:badType", f"Type must be 'double' or 'string', got '{type}'.")
        try:
            re.compile(matlab_regex(pattern), re.ASCII)
        except re.error as e:
            raise SpectrumError("raman:io:badPattern",
                                f"Rule for '{var}' has an invalid pattern: {e}") from None
        p = str(pattern)
        groups = p.count("(") - p.count("(?:") - p.count("(?<") - p.count("(?=") - p.count("(?!")
        if groups < 1:
            warnings.warn(f"Rule for '{var}' has no capturing group; the whole match will be used.",
                          stacklevel=2)
        r = Rule(str(var), p, source, type, str(transform or ""), str(unit), bool(enabled))
        return MetaRules((r,) + self.rules if first else self.rules + (r,))

    def remove(self, var) -> "MetaRules":
        return MetaRules(r for r in self.rules if r.Var != var)

    def enable(self, var, tf: bool = True) -> "MetaRules":
        return MetaRules(replace(r, Enabled=bool(tf)) if r.Var == var else r for r in self.rules)

    #, use ------------------------------------------------------------------
    def apply(self, file, header_text: str = "") -> dict:
        """Variables extracted from one file (name, folder path and header)."""
        p = Path(str(file))
        subject = dict(name=p.name, path=str(p.parent) if str(p.parent) != "." else "",
                       header=str(header_text))
        m: dict = {}
        for r in self.rules:
            if not r.Enabled or r.Var in m:
                continue
            s = subject[r.Source]
            if not s:
                continue
            mt = self._regex(r.Pattern).search(s)
            if not mt:
                continue
            raw = mt.group(1) if mt.re.groups >= 1 else mt.group(0)
            raw = "" if raw is None else raw
            if r.Type == "double":
                # 11_6K and 11p6K read as 11.6, a widespread way of writing a decimal point
                v = str2double(raw.replace("_", ".").replace("p", "."))
                if math.isnan(v):
                    continue
            else:
                v = raw
            if r.Transform:
                try:
                    v = matlab_function(r.Transform)(v)
                except Exception as e:  # noqa: BLE001
                    warnings.warn(f"Transform for '{r.Var}' failed on '{raw}': {e}", stacklevel=2)
                    continue
            m[r.Var] = v
        return m

    def preview(self, target, *, pattern: str = "*.*", recursive: bool = False,
                read_header: bool = False) -> pd.DataFrame:
        """What the rules extract from a folder or a list of files."""
        files = resolve_files(target, pattern, recursive)
        if not files:
            raise SpectrumError("raman:io:noFiles", "No files matched.")
        rows = []
        for f in files:
            hdr = peek_header(f) if read_header else ""
            m = self.apply(f, hdr)
            rows.append({"File": Path(f).name, **m})
        T = rows_to_table(rows)
        return T[["File"] + [c for c in T.columns if c != "File"]]

    def save(self, file) -> None:
        """JSON, as the MATLAB app writes it (a list of rule objects)."""
        Path(file).write_text(json.dumps([asdict(r) for r in self.rules], indent=2), encoding="utf-8")

    @staticmethod
    def load(file) -> "MetaRules":
        r = json.loads(Path(file).read_text(encoding="utf-8"))
        if isinstance(r, dict):
            r = [r]
        return MetaRules(Rule(Var=str(d["Var"]), Pattern=str(d["Pattern"]),
                              Source=str(d.get("Source", "name")), Type=str(d.get("Type", "double")),
                              Transform=str(d.get("Transform") or ""), Unit=str(d.get("Unit") or ""),
                              Enabled=bool(d.get("Enabled", True))) for d in r)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.rules])

    def _regex(self, pattern):
        c = self._compiled.get(pattern)
        if c is None:
            c = re.compile(matlab_regex(pattern), re.ASCII)
            self._compiled[pattern] = c
        return c

    def __repr__(self):
        return f"MetaRules with {len(self.rules)} rule(s)"

    @staticmethod
    def default() -> "MetaRules":
        """A starting rule set for common Raman naming conventions."""
        o = MetaRules()
        # Temperature: "11_6K" / "11p6K" (11.6 K); plain "300K"; a "T=" or "T_" prefix.
        o = o.add("Temperature", r"(?<![\d.])(\d{1,3}(?:_\d|p\d{1,3}))\s*[kK](?![a-zA-Z])", unit="K")
        o = o.add("Temperature", r"(\d+(?:\.\d+)?)\s*[kK](?![a-zA-Z])", unit="K")
        o = o.add("Temperature", r"[Tt][_=\-]?(\d+(?:\.\d+)?)(?!\d|\.\d)", unit="K")
        o = o.add("Laser", r"(\d{3,4})\s*nm", unit="nm")
        o = o.add("Grating", r"[_\- ](\d{3,4})(?:[_\- ]|gr)", unit="lines/mm")
        o = o.add("Exposure", r"(\d+(?:\.\d+)?)\s*s(?![a-zA-Z])", unit="s")
        o = o.add("Accumulations", r"(\d+)\s*(?:acc|accum)", unit="")
        o = o.add("NDFilter", r"(\d+(?:\.\d+)?)[_\- ]*Filter", unit="")
        o = o.add("Power", r"(\d+(?:\.\d+)?)\s*mW", unit="mW")
        o = o.add("Objective", r"(\d+)\s*[xX](?![a-zA-Z])", unit="")
        o = o.add("Pressure", r"(\d+(?:\.\d+)?)\s*GPa", unit="GPa")
        o = o.add("Field", r"(\d+(?:\.\d+)?)\s*(?:Tesla|[T](?![a-zA-Z]))", unit="T")
        o = o.add("EField", r"(-?\d+(?:\.\d+)?)\s*kV/?cm", unit="kV/cm")
        o = o.add("Doping", r"(\d+(?:\.\d+)?)\s*%", unit="%")
        o = o.add("Time", r"(\d+(?:\.\d+)?)\s*(?:min|minutes?)", unit="min", transform="@(v)v*60")
        o = o.add("X", r"[_\- ][xX][=_\-]?(-?\d+(?:\.\d+)?)", unit="um")
        o = o.add("Y", r"[_\- ][yY][=_\-]?(-?\d+(?:\.\d+)?)", unit="um")
        o = o.add("Z", r"[_\- ][zZ][=_\-]?(-?\d+(?:\.\d+)?)", unit="um")
        o = o.add("Polarization", r"(HH|HV|VH|VV|XX|XY|ZZ)", type="string")
        o = o.add("Sample", r"^([A-Za-z][A-Za-z0-9]*)[_\- ]", type="string")
        # The guesses most likely to be spurious start disabled.
        return o.enable("Objective", False).enable("Field", False).enable("Grating", False)

    @staticmethod
    def minimal() -> "MetaRules":
        return MetaRules()


def resolve_files(target, pattern: str = "*.*", recursive: bool = False) -> list[str]:
    """Files in a folder matching PATTERN (sorted by name, case-sensitively, as
    MATLAB's dir lists them), or the given list of files."""
    if isinstance(target, (str, os.PathLike)) and Path(target).is_dir():
        root = Path(target)
        pat = "*" if pattern == "*.*" and os.name == "nt" else pattern
        out = []
        folders = [root] + (sorted((p for p in root.rglob("*") if p.is_dir()), key=str)
                            if recursive else [])
        for d in folders:
            names = sorted(e.name for e in os.scandir(d) if e.is_file())
            out += [str(d / n) for n in names if fnmatch.fnmatch(n.lower(), pat.lower())]
        return out
    if isinstance(target, (str, os.PathLike)):
        return [str(target)]
    return [str(t) for t in target]


def peek_header(file, n_lines: int = 30) -> str:
    try:
        with open(file, "r", encoding="utf-8", errors="replace") as f:
            return "\n".join(f.readline().rstrip("\r\n") for _ in range(n_lines)).rstrip("\n")
    except OSError:
        return ""


def rows_to_table(rows) -> pd.DataFrame:
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    cols = {}
    for f in fields:
        vals = [r.get(f, None) for r in rows]
        is_num = [isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals]
        if any(is_num) and all(a or v is None for a, v in zip(is_num, vals)):
            cols[f] = [float(v) if a else math.nan for v, a in zip(vals, is_num)]
        else:
            cols[f] = ["" if v is None else str(v) for v in vals]
    return pd.DataFrame(cols)
