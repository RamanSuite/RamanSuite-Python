"""The portable format: fits, models and spectra as exact JSON.

MATLAB 1.3.0 writes it with raman.project.exportPortable (from its .mat
files); RamanSuite 2 reads it with ``decode`` and writes it with ``encode``.
Numbers are exact: arrays are stored as their bytes (base64, little-endian,
MATLAB's column-major order), so NaN, Inf and the last digit survive.

Tags (keys of a JSON object) say what a value is:
  x_nd       numeric/logical array: base64, dtype, shape, order
  x_num      a non-finite scalar ("NaN", "Inf", "-Inf") or "missing"
  x_str      string array, with its shape
  x_cell     cell array, with its shape
  x_structs  struct array: elements, field names, shape
  x_datetime ISO 8601 text
  x_table    a table: column names, keys, data, height
  x_map      containers.Map: keys and values
  x_func     a MATLAB function handle, as text
  x_class    an object: its class, then its stored properties
  x_text     anything else, as displayed (kept as text)

Index conventions: MATLAB's 1-based ``Series.Order`` is 0-based in Python
and converted both ways here.
"""

from __future__ import annotations

import base64
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fit.model import Model, Term
from .fit.result import Result
from .fit.series import Series
from .model import Component, ModelError, params
from .model import get as get_component
from .model.expression import compile_expression
from .spectrum import Spectrum
from .spectrum_set import SpectrumSet

FORMAT = "ramansuite-portable"
_DT = {"f8": "<f8", "f4": "<f4", "i8": "<i8", "b1": "u1"}


# =========================================================================
#  reading
# =========================================================================
def load(file) -> dict:
    """A portable JSON file, every value decoded; the x_ header fields kept."""
    raw = json.loads(Path(file).read_text(encoding="utf-8"))
    return {k: (v if k.startswith("x_") else decode(v)) for k, v in raw.items()}


def decode(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool) or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [decode(e) for e in v]
    if not isinstance(v, dict):
        return v
    if "x_nd" in v:
        return _nd(v)
    if "x_num" in v:
        return {"NaN": math.nan, "Inf": math.inf, "-Inf": -math.inf}.get(v["x_num"], None)
    if "x_str" in v:
        return [str(s) for s in _as_list(v["x_str"])]
    if "x_cell" in v:
        return [decode(e) for e in _as_list(v["x_cell"])]
    if "x_structs" in v:
        return [decode(e) for e in _as_list(v["x_structs"])]
    if "x_datetime" in v:
        d = v["x_datetime"]
        return [_dt(s) for s in d] if isinstance(d, list) else _dt(d)
    if "x_table" in v:
        return _table(v)
    if "x_map" in v:
        return {str(k): decode(x) for k, x in zip(_as_list(v["keys"]), _as_list(v["values"]))}
    if "x_func" in v:
        return MatlabFunction(v["x_func"])
    if "x_class" in v:
        return _object(v)
    if "x_text" in v:
        return str(v["x_text"])
    return {k: decode(x) for k, x in v.items()}


class MatlabFunction(str):
    """A MATLAB function handle kept as its text."""


def _as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def _nd(v) -> np.ndarray:
    shape = [int(s) for s in _as_list(v.get("shape"))]
    b = base64.b64decode(v["x_nd"]) if v["x_nd"] else b""
    a = np.frombuffer(b, dtype=_DT.get(v.get("dtype", "f8"), "<f8")).copy()
    if v.get("dtype") == "b1":
        a = a.astype(bool)
    elif v.get("dtype") == "f8":
        a = a.astype(float)
    if shape and int(np.prod(shape)) == a.size:
        a = a.reshape(shape, order="F" if v.get("order", "F") == "F" else "C")
    # MATLAB row and column vectors become 1-D
    if a.ndim == 2 and (a.shape[0] == 1 or a.shape[1] == 1):
        a = a.ravel()
    return a


def _dt(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s))
    except ValueError:
        return str(s)


def _vector(x, n=None) -> np.ndarray:
    """A decoded value as a 1-D float array (a scalar comes back as a number)."""
    if x is None:
        return np.zeros(0)
    a = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
    return a


def _matrix(x, ncols=None, nrows=None) -> np.ndarray:
    if x is None:
        return np.zeros((0, 0 if ncols is None else ncols))
    a = np.asarray(x, dtype=float)
    if a.ndim < 2:
        if nrows is not None:
            a = a.reshape(nrows, -1) if a.size else np.zeros((nrows, 0))
        elif ncols:
            a = a.reshape(-1, ncols, order="F") if ncols > 1 else a.reshape(-1, 1)
        else:
            a = np.atleast_2d(a)
    return a


def _table(v) -> pd.DataFrame:
    cols = _as_list(v.get("columns"))
    keys = _as_list(v.get("keys")) or cols
    data = v.get("data") or {}
    h = int(v.get("height", 0) or 0)
    out = {}
    for c, k in zip(cols, keys):
        x = decode(data.get(k))
        if isinstance(x, np.ndarray):
            out[c] = x.ravel() if x.ndim > 1 and min(x.shape) == 1 else list(x) if x.ndim > 1 else x
        elif isinstance(x, list):
            out[c] = x
        elif x is None:
            out[c] = [None] * h
        else:
            out[c] = [x] * max(h, 1)
    return pd.DataFrame(out, index=range(h)) if out else pd.DataFrame(index=range(h))


def _strs(x) -> tuple:
    if x is None:
        return ()
    if isinstance(x, str):
        return (x,)
    return tuple(str(s) for s in x)


def _object(v) -> Any:
    cls = v["x_class"]
    f = {k: x for k, x in v.items() if k != "x_class"}
    if cls == "raman.model.Component":
        return _component(f)
    if cls == "raman.fit.Model":
        return _model(f)
    if cls == "raman.fit.Result":
        return _result(f)
    if cls == "raman.fit.Series":
        return _series(f)
    if cls == "raman.Spectrum":
        return _spectrum(f)
    if cls == "raman.SpectrumSet":
        return _spectrum_set(f)
    out = {k: decode(x) for k, x in f.items()}
    out["x_class"] = cls
    return out


def _component(f) -> Component:
    name = str(f["Name"])
    names = _strs(decode(f.get("ParamNames")))
    P = params(names, _vector(decode(f.get("Default"))), _vector(decode(f.get("Lower"))),
               _vector(decode(f.get("Upper"))),
               fixed=np.atleast_1d(np.asarray(decode(f.get("Fixed")), bool)).ravel(),
               unit=_strs(decode(f.get("Unit"))) or None,
               description=_strs(decode(f.get("ParamDescription"))) or None)
    source = str(f.get("Source", "builtin"))
    kind = str(f.get("Kind", "peak"))
    desc = str(f.get("Description", ""))
    expr = str(f.get("Expression", "") or "")
    if source in ("builtin", "user"):
        try:
            c = get_component(name)
            if c.param_names == names:
                # the library's formula, the saved table (defaults, bounds may differ)
                return c.with_(params=P, source=source)
        except ModelError:
            pass
    if expr:
        from .model.expression import from_expression
        c = from_expression(kind, name, expr, param_names=list(names), defaults=P.default,
                            lower=P.lower, upper=P.upper, unit=P.unit, description=P.description,
                            fixed=P.fixed, label=desc)
        return c
    fcn_text = str(f.get("Fcn", ""))
    try:
        fcn = matlab_handle(fcn_text, len(names))
    except ModelError:
        def fcn(p, x, _n=name):
            raise ModelError("raman:model:unavailable",
                             f"Component '{_n}' came from a MATLAB plugin that has no Python "
                             "version; add one to userlib to evaluate it.")
    c = Component(name=name, kind=kind, fcn=fcn, params=P, description=desc, source=source,
                  expression="")
    object.__setattr__(c, "matlab_fcn", fcn_text)
    return c


def matlab_handle(text: str, n_params: int):
    """A MATLAB @(p,x) handle with p(1)..p(n) inside, as a Python function."""
    m = re.match(r"^\s*@\s*\(\s*([A-Za-z]\w*)\s*,\s*([A-Za-z]\w*)\s*\)\s*(.+)$", text, re.S)
    if not m:
        raise ModelError("raman:model:parseFailed", f"Not a @(p,x) function: {text}")
    pn, xn, body = m.groups()
    body = re.sub(r"(?<![\w.])" + re.escape(pn) + r"\s*\(\s*(\d+)\s*\)", r"__p\1", body)
    names = [f"__p{k}" for k in range(1, n_params + 1)]
    return compile_expression(body, names, variable=xn)


def _model(f) -> Model:
    M = Model(name=str(f.get("Name", "") or ""))
    terms = []
    for t in _as_list(f.get("Terms")):
        comp = decode(t["Comp"])
        n = comp.n_params
        tie = _strs(decode(t.get("Tie")))
        terms.append(Term(label=str(t["Label"]), comp=comp,
                          p0=_vector(decode(t.get("P0"))),
                          lower=_vector(decode(t.get("Lower"))),
                          upper=_vector(decode(t.get("Upper"))),
                          fixed=np.atleast_1d(np.asarray(decode(t.get("Fixed")), bool)).ravel(),
                          tie=tie if len(tie) == n else ("",) * n))
    return M._copy(terms=tuple(terms), locked_bounds=_strs(decode(f.get("LockedBounds"))))


def _result(f) -> Result:
    d = {k: decode(x) for k, x in f.items()}
    M = d.get("Model")
    n_terms = M.n_terms if isinstance(M, Model) else None
    x = _vector(d.get("x"))
    gof = d.get("GOF") or {}
    R = Result(model=M, name=str(d.get("Name", "") or ""), source=str(d.get("Source", "") or ""),
               meta=d.get("Meta") or {}, x=x, y=_vector(d.get("y")), y_fit=_vector(d.get("yFit")),
               terms=_matrix(d.get("Terms"), ncols=n_terms) if x.size else np.zeros((0, n_terms or 0)),
               residual=_vector(d.get("Residual")), weights=_vector(d.get("Weights")),
               p=_vector(d.get("P")), se=_vector(d.get("SE")),
               ci=_matrix(d.get("CI"), ncols=2) if d.get("CI") is not None else np.zeros((0, 2)),
               at_bound=np.atleast_1d(np.asarray(d.get("AtBound", []), bool)).ravel(),
               free=np.atleast_1d(np.asarray(d.get("Free", []), bool)).ravel(),
               x_name=str(d.get("XName", "x")), y_name=str(d.get("YName", "y")),
               gof=dict(gof), solver=str(d.get("Solver", "")),
               exit_flag=float(d.get("ExitFlag", math.nan) if d.get("ExitFlag") is not None else math.nan),
               message=str(d.get("Message", "") or ""), converged=bool(d.get("Converged", False)),
               elapsed=float(d.get("Elapsed", math.nan) or math.nan),
               confidence=float(d.get("Confidence", 0.95)))
    n = R.p.size
    cov = d.get("Cov")
    R.cov = np.zeros((0, 0)) if cov is None or np.size(cov) == 0 else np.asarray(cov, float).reshape(n, n, order="F") \
        if np.ndim(cov) < 2 else np.asarray(cov, float)
    rng = _vector(d.get("Range"))
    R.range = (float(rng[0]), float(rng[1])) if rng.size == 2 else (-math.inf, math.inf)
    if R.terms.ndim == 2 and R.terms.shape[0] != x.size and R.terms.size == x.size * (n_terms or 0):
        R.terms = np.asarray(d.get("Terms"), float).reshape(x.size, n_terms, order="F")
    return R


def _series(f) -> Series:
    d = {k: decode(x) for k, x in f.items()}
    results = [r if isinstance(r, Result) else None for r in _as_list(d.get("Results"))]
    order = _vector(d.get("Order"))
    rng = _vector(d.get("Range"))
    errs = d.get("Errors")
    errs = [errs] if isinstance(errs, str) else list(errs or [""] * len(results))
    meta = d.get("Meta")
    return Series(results=results,
                  ok=np.atleast_1d(np.asarray(d.get("OK", []), bool)).ravel(),
                  errors=errs, template=d.get("Template"),
                  meta=meta if isinstance(meta, pd.DataFrame) else pd.DataFrame(),
                  name=str(d.get("Name", "") or ""),
                  range=(float(rng[0]), float(rng[1])) if rng.size == 2 else (-math.inf, math.inf),
                  order=(order - 1).astype(int), elapsed=float(d.get("Elapsed") or math.nan))


def _history(h):
    if h is None:
        return ()
    h = h if isinstance(h, list) else [h]
    return tuple(dict(op=str(e.get("op", "")), params=e.get("params") or {}, when=e.get("when"))
                 for e in h if isinstance(e, dict))


def _spectrum(f) -> Spectrum:
    d = {k: decode(x) for k, x in f.items()}
    return Spectrum(_vector(d.get("x")), _vector(d.get("y")), x_unit=str(d.get("xUnit", "cm^-1")),
                    y_unit=str(d.get("yUnit", "counts")), name=str(d.get("name", "") or ""),
                    meta=d.get("meta") if isinstance(d.get("meta"), dict) else {},
                    source=str(d.get("source", "") or ""), history=_history(d.get("history")))


def _spectrum_set(f) -> SpectrumSet:
    d = {k: decode(x) for k, x in f.items()}
    S = SpectrumSet(name=str(d.get("name", "") or ""))
    S.x = _vector(d.get("x"))
    Y = d.get("Y")
    S.Y = np.zeros((0, 0)) if Y is None else (np.atleast_2d(np.asarray(Y, float))
                                              if np.ndim(Y) >= 2 or S.x.size == 0
                                              else np.asarray(Y, float).reshape(-1, S.x.size))
    if S.x.size and S.Y.ndim == 2 and S.Y.shape[1] != S.x.size and S.Y.size == S.x.size:
        S.Y = S.Y.reshape(1, -1)
    S.ragged = [s for s in _as_list(d.get("ragged")) if isinstance(s, Spectrum)]
    S.meta = d.get("meta") if isinstance(d.get("meta"), pd.DataFrame) else pd.DataFrame()
    S.x_unit = str(d.get("xUnit", "cm^-1"))
    S.y_unit = str(d.get("yUnit", "counts"))
    S.history = list(_history(d.get("history")))
    return S


# =========================================================================
#  writing
# =========================================================================
def save(file, **values) -> None:
    """Write VALUES (name -> value) as a portable JSON file."""
    out = {"x_format": FORMAT, "x_version": 1, "x_source": "RamanSuite",
           "x_written": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "x_writer": "RamanSuite"}
    for k, v in values.items():
        out[k] = encode(v)
    tmp = Path(str(file) + ".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(file)


def _nd_out(a) -> dict:
    a = np.asarray(a)
    if a.dtype == bool:
        dt, b = "b1", a.astype(np.uint8)
    elif np.issubdtype(a.dtype, np.integer):
        dt, b = "i8", a.astype("<i8")
    else:
        dt, b = "f8", a.astype("<f8")
    shape = list(a.shape)
    if len(shape) == 1:
        shape = [1, shape[0]]
    elif len(shape) == 0:
        shape = [1, 1]
    return {"x_nd": base64.b64encode(np.asfortranarray(b).tobytes(order="F")).decode("ascii"),
            "dtype": dt, "shape": shape, "order": "F"}


def encode(v: Any) -> Any:
    if v is None:
        return []
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        x = float(v)
        if math.isfinite(x):
            return x
        return {"x_num": "NaN" if math.isnan(x) else ("Inf" if x > 0 else "-Inf")}
    if isinstance(v, str):
        return str(v)
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "biuf":
            return _nd_out(v)
        return {"x_str": [str(s) for s in v.ravel()], "shape": [1, v.size]}
    if isinstance(v, datetime):
        return {"x_datetime": v.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]}
    if isinstance(v, pd.DataFrame):
        return _table_out(v)
    if isinstance(v, Model):
        return _model_out(v)
    if isinstance(v, Component):
        return _component_out(v)
    if isinstance(v, Result):
        return _result_out(v)
    if isinstance(v, Series):
        return _series_out(v)
    if isinstance(v, Spectrum):
        return _spectrum_out(v)
    if isinstance(v, SpectrumSet):
        return _spectrum_set_out(v)
    if isinstance(v, dict):
        if "x_class" in v:
            return {k: (encode(x) if k != "x_class" else x) for k, x in v.items()}
        return {str(k): encode(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(s, str) for s in v):
            return {"x_str": list(v), "shape": [1, len(v)]}
        return {"x_cell": [encode(e) for e in v], "shape": [1, len(v)]}
    return {"x_text": str(v)}


def _strs_out(s) -> dict:
    return {"x_str": [str(t) for t in s], "shape": [1, len(s)]}


def _table_out(T: pd.DataFrame) -> dict:
    cols = [str(c) for c in T.columns]
    keys = [re.sub(r"\W", "_", c) or "x" for c in cols]
    data = {}
    for c, k in zip(T.columns, keys):
        col = T[c]
        if pd.api.types.is_bool_dtype(col):
            data[k] = _nd_out(col.to_numpy(bool).reshape(-1, 1))
        elif pd.api.types.is_numeric_dtype(col):
            data[k] = _nd_out(col.to_numpy(float).reshape(-1, 1))
        else:
            data[k] = {"x_str": ["" if x is None else str(x) for x in col], "shape": [len(col), 1]}
    return {"x_table": True, "columns": cols, "keys": keys, "data": data, "height": len(T)}


def _component_out(c: Component) -> dict:
    P = c.params
    return {"x_class": "raman.model.Component", "Name": c.name, "Kind": c.kind, "Source": c.source,
            "Description": c.description, "Fcn": getattr(c, "matlab_fcn", ""),
            "Expression": c.expression, "ParamNames": _strs_out(P.name),
            "Default": _nd_out(P.default), "Lower": _nd_out(P.lower), "Upper": _nd_out(P.upper),
            "Fixed": _nd_out(P.fixed), "Unit": _strs_out(P.unit),
            "ParamDescription": _strs_out(P.description)}


def _model_out(M: Model) -> dict:
    return {"x_class": "raman.fit.Model", "Name": M.name,
            "LockedBounds": _strs_out(M.locked_bounds),
            "Terms": [{"Label": t.label, "Comp": _component_out(t.comp), "P0": _nd_out(t.p0),
                       "Lower": _nd_out(t.lower), "Upper": _nd_out(t.upper),
                       "Fixed": _nd_out(t.fixed), "Tie": _strs_out(t.tie)} for t in M.terms]}


def _col(a) -> dict:
    return _nd_out(np.asarray(a, float).reshape(-1, 1))


def _result_out(R: Result) -> dict:
    return {"x_class": "raman.fit.Result", "Model": encode(R.model), "Name": R.name,
            "Source": R.source, "Meta": encode(R.meta), "x": _col(R.x), "y": _col(R.y),
            "yFit": _col(R.y_fit), "Terms": _nd_out(np.asarray(R.terms, float)),
            "Residual": _col(R.residual), "Weights": _col(R.weights), "P": _nd_out(R.p),
            "SE": _nd_out(R.se), "CI": _nd_out(np.asarray(R.ci, float).reshape(-1, 2)),
            "AtBound": _nd_out(np.asarray(R.at_bound, bool)), "Free": _nd_out(np.asarray(R.free, bool)),
            "Cov": _nd_out(np.asarray(R.cov, float)), "XName": R.x_name, "YName": R.y_name,
            "GOF": encode(R.gof), "Range": _nd_out(np.asarray(R.range, float)), "Solver": R.solver,
            "ExitFlag": encode(R.exit_flag), "Message": R.message, "Converged": bool(R.converged),
            "Elapsed": encode(R.elapsed), "Confidence": float(R.confidence)}


def _series_out(F: Series) -> dict:
    return {"x_class": "raman.fit.Series",
            "Results": {"x_cell": [_result_out(r) if r is not None else [] for r in F.results],
                        "shape": [1, len(F.results)]},
            "OK": _nd_out(np.asarray(F.ok, bool)), "Errors": _strs_out(F.errors),
            "Template": encode(F.template), "Meta": _table_out(F.meta), "Name": F.name,
            "Range": _nd_out(np.asarray(F.range, float)),
            "Order": _nd_out(np.asarray(F.order, float) + 1), "Elapsed": encode(F.elapsed)}


def _history_out(h) -> dict:
    return {"x_structs": [{"op": e["op"], "params": encode(e.get("params", {})),
                           "when": encode(e.get("when"))} for e in h],
            "fields": ["op", "params", "when"], "shape": [1, len(h)]}


def _spectrum_out(s: Spectrum) -> dict:
    return {"x_class": "raman.Spectrum", "x": _col(s.x), "y": _col(s.y), "xUnit": s.x_unit,
            "yUnit": s.y_unit, "name": s.name, "meta": encode(s.meta), "source": s.source,
            "history": _history_out(s.history)}


def _spectrum_set_out(S: SpectrumSet) -> dict:
    return {"x_class": "raman.SpectrumSet", "x": _col(S.x), "Y": _nd_out(np.asarray(S.Y, float)),
            "ragged": {"x_cell": [_spectrum_out(s) for s in S.ragged], "shape": [1, len(S.ragged)]},
            "meta": _table_out(S.meta), "xUnit": S.x_unit, "yUnit": S.y_unit, "name": S.name,
            "history": _history_out(S.history)}
