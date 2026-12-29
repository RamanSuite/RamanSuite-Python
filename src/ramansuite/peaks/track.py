"""Turn a fitted series into per-peak tracks with quality flags (track.m).

One row per peak per spectrum, ordered by the series variable, with every
fitted parameter, the derived centre / height / FWHM / area with errors and a
QC flag. Identity is not re-derived: sequential seeding in fit_set keeps a
label on one mode; this checks that claim and says where it breaks.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..fit.series import Series
from ..model import SPECTRAL_KINDS, ModelError
from ..util import mlab
from .flag import flag
from .relative import relative_to
from .tracks import Tracks

_NUMERIC_FILL = ("Centre", "Centre_err", "Height", "Height_err", "FWHM", "FWHM_err",
                 "Area", "Area_err", "Fraction", "R2")


def track(F: Series, *, var: str = "", r2_min: float = 0.90, jump_factor: float = 4,
          err_factor: float = 5, min_fraction: float = 0.01, kinds=("peak",)) -> Tracks:
    if not isinstance(F, Series):
        raise ModelError("raman:peaks:notASeries",
                         f"track expects a Series from fit_set; got a {type(F).__name__}.")
    if F.n_fitted == 0:
        raise ModelError("raman:peaks:noFits",
                         f"None of the {F.n_spectra} spectra in this series has a fit.")
    kinds = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    if kinds == ("all",):
        kinds = SPECTRAL_KINDS

    rows = []
    for k in range(F.n_spectra):
        R = F.results[k]
        head = _series_head(F, k)
        if R is None:
            # a spectrum that did not fit still gets its rows, so a gap in a
            # trend shows as a gap rather than as a missing point
            for lbl in _track_labels(F, kinds):
                r = dict(head)
                r["Term"] = lbl
                r["Component"] = ""
                for f in _NUMERIC_FILL:
                    r[f] = math.nan
                r.update(Converged=False, AtBound=False, Fitted=False, Params={})
                rows.append(r)
            continue
        for p in R.peak_table(kinds=kinds):
            r = dict(head)
            r["Term"] = p["Term"]
            r["Component"] = p["Component"]
            for f in ("Centre", "Centre_err", "Height", "Height_err", "FWHM", "FWHM_err",
                      "Area", "Area_err", "Fraction"):
                r[f] = p[f]
            r["R2"] = R.gof["R2"]
            r["Converged"] = bool(R.converged)
            r["AtBound"] = _term_at_bound(R, p["Term"])
            r["Fitted"] = True
            r["Params"] = _term_params(R, p["Term"])
            rows.append(r)

    T = _assemble(rows)
    v = var or _series_var(F, T)
    if v and v in T.columns:
        T = T.sort_values(["Term", v], kind="mergesort", na_position="last")
    elif len(T):
        T = T.sort_values(["Term", "Index"], kind="mergesort")
    T = T.reset_index(drop=True)

    fl, why = flag(T, v, r2_min=r2_min, jump_factor=jump_factor, err_factor=err_factor,
                   min_fraction=min_fraction)
    T["Flag"] = fl
    T["Reason"] = why
    n = len(T)
    T["RelIntensity"] = np.full(n, np.nan)
    T["RelIntensity_err"] = np.full(n, np.nan)
    if n:
        rv, re_ = relative_to(T, "Height", "strongest")
        T["RelIntensity"] = rv
        T["RelIntensity_err"] = re_
    return Tracks(data=T, var=v, name=F.name, series=F, excluded=np.zeros(n, bool),
                  thresholds=dict(R2Min=r2_min, JumpFactor=jump_factor, ErrFactor=err_factor,
                                  MinFraction=min_fraction))


# ---------------------------------------------------------------------------
def _track_labels(F, kinds):
    if F.template is None:
        return []
    return [t.label for t in F.template.terms if t.comp.kind in kinds]


def _series_head(F, k):
    s = {"Index": k + 1, "Name": ""}
    if not F.meta.empty and len(F.meta) > k:
        for c in F.meta.columns:
            if c == "Source":
                continue
            v = F.meta[c].iloc[k]
            s[c] = v
    return s


def _term_at_bound(R, label):
    m = np.array([n.startswith(label + ".") for n in R.param_names], bool)
    return bool(np.any(np.asarray(R.at_bound, bool)[m])) if m.size else False


def _term_params(R, label):
    s = {}
    for i, name in enumerate(R.param_names):
        if not name.startswith(label + "."):
            continue
        f = mlab.make_valid_name(name.split(".")[1])
        s[f] = float(R.p[i])
        s[f + "_err"] = float(R.se[i])
    return s


def _assemble(rows):
    """Row dicts -> one table, parameter fields spread into columns."""
    if not rows:
        return pd.DataFrame()
    n = len(rows)
    pnames, extra = [], []
    for r in rows:
        for f in r:
            if f not in extra:
                extra.append(f)
        for f in r.get("Params", {}):
            if f not in pnames:
                pnames.append(f)
    extra = [f for f in extra if f not in ("Index", "Name", "Params")]
    T = pd.DataFrame({"Index": np.array([r["Index"] for r in rows], np.int64),
                      "Name": [str(r["Name"]) for r in rows]})
    for c in extra:
        T[c] = _pack([r.get(c, None) for r in rows])
    for c in pnames:
        T[c] = np.array([r.get("Params", {}).get(c, math.nan) for r in rows], float)
    return T


def _is_missing(v):
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _pack(vals):
    """packColumn: logical if all logical, numeric if numbers or missing, else text."""
    if all(isinstance(v, (bool, np.bool_)) for v in vals):
        return np.array(vals, bool)
    num = [isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
           for v in vals]
    if all(nm or (_is_missing(v) and not isinstance(v, str)) for nm, v in zip(num, vals)):
        return np.array([float(v) if nm else math.nan for nm, v in zip(num, vals)], float)
    return ["" if _is_missing(v) else str(v) for v in vals]


def _numeric_col(T, c):
    return c in T.columns and pd.api.types.is_numeric_dtype(T[c]) and not pd.api.types.is_bool_dtype(T[c])


def _varies(T, c):
    v = T[c].to_numpy(float)
    return np.unique(v[np.isfinite(v)]).size > 1


def _series_var(F, T):
    for p in ("Temperature", "Position", "Time", "Pressure", "Field", "Z"):
        if _numeric_col(T, p) and _varies(T, p):
            return p
    if not F.meta.empty:
        for c in F.meta.columns:
            if _numeric_col(T, c) and _varies(T, c):
                return c
    return ""
