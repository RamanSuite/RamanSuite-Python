"""The experiment variables a series can run in, one list (Variables.m).

    known()                      the built-in list
    label("Field")               "Magnetic field (T)"
    p = pattern("GPa")           regex: the number before GPa
    parse(names, p)              one value per name
    attach(T, V)                 join values onto a table by Name
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from . import mlab


def known() -> list[dict]:
    return [dict(Var="Temperature", Label="Temperature", Unit="K", Suffix="K"),
            dict(Var="Field", Label="Magnetic field", Unit="T", Suffix="T"),
            dict(Var="EField", Label="Electric field", Unit="kV/cm", Suffix="kV/cm"),
            dict(Var="Pressure", Label="Pressure", Unit="GPa", Suffix="GPa"),
            dict(Var="Doping", Label="Doping", Unit="%", Suffix="%")]


def find(var: str, custom=()) -> dict | None:
    """The definition of VAR, built in or yours, or None."""
    for L in (known(), list(custom or [])):
        for d in L:
            if str(d.get("Var", "")) == var:
                return dict(Var=str(d["Var"]), Label=str(d.get("Label", "")),
                            Unit=str(d.get("Unit", "")))
    return None


def label(var: str, custom=()) -> str:
    """An axis label: "Magnetic field (T)", or the name as given."""
    d = find(var, custom)
    if d is None:
        return var
    s = d["Label"]
    if d["Unit"]:
        s += f" ({d['Unit']})"
    return s


def pattern(text: str, where: str = "before") -> str:
    """A regular expression for "the number next to TEXT" (2_5 and 2p5 count as 2.5)."""
    num = r"(-?\d+(?:[._p]\d+)?)"
    t = re.escape(text.strip())
    if where == "after":
        return t + r"\s*[=_\-]?\s*" + num
    return num + r"\s*" + t + r"(?![A-Za-z])"


def parse(names, p: str) -> np.ndarray:
    """The number P captures in each name (the last match), NaN where none."""
    names = [str(n) for n in np.ravel(names)]
    v = np.full(len(names), np.nan)
    if not p:
        return v
    rx = re.compile(mlab.matlab_regex(p))
    for k, n in enumerate(names):
        m = rx.findall(n)
        if not m:
            continue
        s = m[-1] if isinstance(m[-1], str) else m[-1][0]
        v[k] = mlab.str2double(s.replace("_", ".").replace("p", "."))
    return v


def attach(T: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """Put the values in V onto T, matched by spectrum Name."""
    if V is None or T is None or V.empty or T.empty or "Name" not in T.columns:
        return T
    T = T.copy()
    vnames = [str(n) for n in V["Name"]]
    loc = {}
    for i, n in enumerate(vnames):
        loc.setdefault(n, i)
    idx = [loc.get(str(n), -1) for n in T["Name"]]
    tf = np.array([i >= 0 for i in idx], bool)
    src = np.array([max(i, 0) for i in idx], int)
    for c in V.columns:
        if c == "Name":
            continue
        col = V[c].to_numpy(float)
        if c in T.columns and pd.api.types.is_numeric_dtype(T[c]):
            out = T[c].to_numpy(float).copy()
        else:
            out = np.full(len(T), np.nan)
        out[tf] = col[src[tf]]
        T[c] = out
    return T
