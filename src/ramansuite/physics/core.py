"""Shared pieces of the physics fits (pullCurve, weightsFrom, targetFor,
axisLabel, paramStruct, external)."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..model import ModelError
from ..spectrum import interp1
from ..util import mlab


def pull_curve(source, term="", quantity: str = "Centre", *, errors=None,
               drop_flagged: bool = False, var: str = ""):
    """(x, y, e, label, omega0) from a Tracks + track name, a table, or vectors.

    OMEGA0 is the lowest-x centre of that track when the source knows it, so a
    linewidth fit can fix its occupation factor to something measured.
    """
    from ..peaks import Tracks
    omega0 = math.nan
    label = term if isinstance(term, str) else ""

    if isinstance(source, Tracks):
        if not label:
            if len(source.terms) > 1:
                raise ModelError("raman:physics:whichTrack",
                                 f"This set has {len(source.terms)} tracks "
                                 f"({', '.join(source.terms)}); name the one to fit.")
            label = source.terms[0]
        x, y, e, _ = source.curve(label, quantity, drop_flagged=drop_flagged)
        try:
            xc, cc, _, _ = source.curve(label, "Centre", drop_flagged=drop_flagged)
            if cc.size:
                omega0 = float(cc[np.flatnonzero(xc == np.min(xc))[0]])
        except ModelError:
            pass
        return x, y, e, label, omega0

    if isinstance(source, pd.DataFrame):
        vn = list(source.columns)
        xv = var
        if not xv:
            for cand in ("Temperature", "Position", "Time", "Pressure", "Field", "X"):
                if cand in vn:
                    xv = cand
                    break
        if not xv or xv not in vn:
            raise ModelError("raman:physics:noXColumn",
                             f'Cannot tell which column is the abscissa. Pass var="..."; '
                             f"the table has: {', '.join(map(str, vn))}.")
        if quantity not in vn:
            raise ModelError("raman:physics:noYColumn",
                             f"The table has no column '{quantity}'. It has: "
                             f"{', '.join(map(str, vn))}.")
        if label and "Term" in vn:
            source = source[source["Term"].astype(str) == label]
        x = source[xv].to_numpy(float)
        y = source[quantity].to_numpy(float)
        e = (source[quantity + "_err"].to_numpy(float) if quantity + "_err" in vn
             else np.full(y.shape, np.nan))
        if "Centre" in vn and x.size:
            omega0 = float(source["Centre"].to_numpy(float)[np.flatnonzero(x == np.min(x))[0]]) \
                if np.any(x == np.min(x)) else math.nan
        if not label:
            label = quantity
    else:
        x = np.asarray(source, float).ravel()
        if not isinstance(term, str) and term is not None and np.size(term):
            y = np.asarray(term, float).ravel()
        else:
            raise ModelError("raman:physics:noY",
                             "Given a vector of x values, the second argument must be the "
                             "matching y values.")
        e = np.asarray(errors, float).ravel() if errors is not None and np.size(errors) \
            else np.full(y.shape, np.nan)
        label = quantity

    x, y, e = np.ravel(x), np.ravel(y), np.ravel(e)
    if x.size != y.size:
        raise ModelError("raman:physics:sizeMismatch",
                         f"x has {x.size} points but y has {y.size}.")
    if e.size != y.size:
        e = np.full(y.shape, np.nan)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y, e = x[keep], y[keep], e[keep]
    k = mlab.sort_index(x)
    x, y, e = x[k], y[k], e[k]
    if x.size < 3:
        raise ModelError("raman:physics:tooFewPoints",
                         f"Only {x.size} usable points: not enough to fit a temperature "
                         "dependence.")
    return x, y, e, label, omega0


def weights_from(spec, e, n: int) -> np.ndarray:
    """A Weights option plus an error column -> a weight vector.

    "errors": 1/sigma (uniform, with a warning, when most points have none);
    "none": uniform; a vector: used as given.
    """
    e = np.asarray(e, float).ravel()
    if not isinstance(spec, str) and spec is not None and np.size(spec):
        w = np.asarray(spec, float).ravel()
        if w.size != n:
            raise ModelError("raman:physics:badWeights",
                             f"A numeric Weights vector needs {n} entries, got {w.size}.")
        return w
    s = str(spec).lower()
    if s == "none":
        return np.ones(n)
    if s == "errors":
        with np.errstate(invalid="ignore"):
            good = np.isfinite(e) & (e > 0)
        ng = int(np.count_nonzero(good))
        if ng < 0.5 * n:
            if ng > 0:
                warnings.warn(f"Only {ng} of {n} points have a usable error bar, so the fit is "
                              "unweighted. Weighting a minority of points would bias the "
                              "result towards them.", stacklevel=3)
            return np.ones(n)
        w = np.ones(n)
        w[good] = 1.0 / e[good]
        w[~good] = np.median(w[good])
        return w / np.median(w)
    raise ModelError("raman:physics:badWeights",
                     f'Weights must be "errors", "none" or a vector; got "{spec}".')


def target_for(quantity: str) -> str:
    """Is this quantity a frequency ("shift") or a linewidth ("width")?"""
    q = quantity.lower()
    widthish = ("fwhm", "width", "gamma", "linewidth", "w", "wl", "wg", "g0", "hwhm")
    shiftish = ("centre", "center", "xc", "w0", "shift", "frequency", "omega", "position", "x0")
    if q in widthish or "width" in q or "fwhm" in q or "gamma" in q:
        return "width"
    if q in shiftish or "centre" in q or "center" in q or "shift" in q:
        return "shift"
    return "shift"


def axis_label(quantity: str, target: str = "shift") -> str:
    q = quantity.lower()
    if q in ("centre", "center", "xc"):
        return "Raman shift (cm^{-1})"
    if q in ("fwhm", "width", "gamma", "linewidth"):
        return "Linewidth (cm^{-1})"
    if q == "area":
        return "Integrated area (arb. units)"
    if q == "height":
        return "Peak height (arb. units)"
    return quantity + " (cm^{-1})" if target == "width" else quantity


def param_struct(R) -> dict:
    """A fit result as named constants and errors (term labels stripped)."""
    p = {}
    for i, name in enumerate(R.param_names):
        f = mlab.make_valid_name(name.split(".")[-1])
        p[f] = float(R.p[i])
        p[f + "_err"] = float(R.se[i])
    p["R2"] = R.gof["R2"]
    p["RMSE"] = R.gof["RMSE"]
    p["Range"] = tuple(R.range)
    p["nPoints"] = R.gof["nPoints"]
    p["Converged"] = R.converged
    return p


def external(source, *, onto=None, column: int = 2, invert: bool = False,
             reference: float = math.nan, ref_value: float = math.nan, method: str = "linear",
             extrapolate: bool = False, name: str = "") -> pd.DataFrame:
    """Another measurement (temperature, value) brought onto the same axis.

    COLUMN is 1-based, as in the file. Points outside the file's range are
    NaN unless EXTRAPOLATE. REFERENCE / REF_VALUE add Delta and AbsDelta.
    The details are in the table's .attrs.
    """
    if isinstance(source, (str, Path)):
        f = Path(source)
        if not f.is_file():
            raise ModelError("raman:physics:noFile", f"No such file: {f}")
        D = _readmatrix(f)
        c = min(column, D.shape[1]) - 1
        D = D[np.all(np.isfinite(D[:, [0, c]]), axis=1), :]
        name = name or f.stem
    elif isinstance(source, (np.ndarray, list, tuple)):
        D = np.atleast_2d(np.asarray(source, float))
    else:
        raise ModelError("raman:physics:badSource",
                         "external takes a file path or a numeric [x value] matrix; got a "
                         f"{type(source).__name__}.")
    if D.shape[1] < column:
        raise ModelError("raman:physics:noColumn",
                         f"Asked for column {column} but the data have only {D.shape[1]}.")
    x0 = D[:, 0].copy()
    v0 = D[:, column - 1].copy()
    if invert:
        with np.errstate(divide="ignore"):
            v0 = 1.0 / v0
    k = mlab.sort_index(x0)
    x0, v0 = x0[k], v0[k]
    good = np.isfinite(x0) & np.isfinite(v0)
    x0, v0 = x0[good], v0[good]

    if onto is None or np.size(onto) == 0:
        x, v = x0, v0
        outside = np.zeros(x.shape, bool)
    else:
        x = np.asarray(onto, float).ravel()
        v = interp1(x0, v0, x, method, extrap=extrapolate)
        outside = (x < np.min(x0)) | (x > np.max(x0))
        if outside.any():
            warnings.warn(f"{np.count_nonzero(outside)} of {x.size} points lie outside the "
                          f"external data ({np.min(x0):.4g} to {np.max(x0):.4g}). They are "
                          + ("extrapolated; check them." if extrapolate else "NaN."),
                          stacklevel=2)
    E = pd.DataFrame({"X": x, "Value": v, "Extrapolated": outside})
    ref = math.nan
    if not math.isnan(ref_value):
        ref = ref_value
    elif not math.isnan(reference):
        ref = float(interp1(x0, v0, [reference], method, extrap=True)[0])
    if not math.isnan(ref):
        E["Delta"] = v - ref
        E["AbsDelta"] = np.abs(v - ref)
    E.attrs.update(Name=name, Reference=ref, SourceRange=(float(np.min(x0)), float(np.max(x0))),
                   Column=column, Inverted=invert)
    return E


def _readmatrix(f: Path) -> np.ndarray:
    """readmatrix for a delimited numeric file: header lines become NaN rows."""
    from ..io.text import sniff_text
    try:
        fmt = sniff_text(f)
        delim = fmt.delimiter
    except Exception:  # noqa: BLE001 (fall back to whitespace)
        delim = None
    rows = []
    for line in Path(f).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if not line.strip():
            continue
        parts = (line.split(delim) if delim and delim not in (" ", "whitespace")
                 else line.split())
        rows.append([_num(p) for p in parts])
    if not rows:
        return np.zeros((0, 2))
    w = max(len(r) for r in rows)
    return np.array([r + [math.nan] * (w - len(r)) for r in rows], float)


def _num(s: str) -> float:
    try:
        return float(s.strip())
    except ValueError:
        return math.nan
