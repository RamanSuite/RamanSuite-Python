"""Integrate a window of every spectrum in a set (spectralWeight.m).

The model-free counterpart to fitting: no lineshape is assumed. The
integration error is sqrt(sum((dx * rel_error * y)^2)).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..fit.result import trapz
from ..model import ModelError
from ..spectrum_set import SpectrumSet
from ..util import mlab


def spectral_weight(S: SpectrumSet, *, region, baseline: str = "none", end_span: float = 5,
                    rel_error: float = 0.01, reference: float = math.nan, var: str = "",
                    normalize: str = "none") -> pd.DataFrame:
    if not isinstance(S, SpectrumSet):
        raise ModelError("raman:physics:notASet",
                         f"spectral_weight works on a SpectrumSet; got a {type(S).__name__}.")
    lo, hi = float(region[0]), float(region[1])
    if hi <= lo:
        raise ModelError("raman:physics:badRegion",
                         f"Region must be [lo hi] with hi > lo; got [{lo:g} {hi:g}].")
    n = S.n_spectra
    area = np.full(n, np.nan)
    err = np.full(n, np.nan)
    npts = np.full(n, np.nan)
    for k in range(n):
        s = S.get(k)
        m = (s.x >= lo) & (s.x <= hi) & np.isfinite(s.y)
        if np.count_nonzero(m) < 2:
            continue
        x, y = s.x[m], s.y[m]
        y = _subtract_baseline(x, y, baseline, end_span)
        area[k] = trapz(x, y)
        dx = np.mean(np.abs(np.diff(x)))
        err[k] = math.sqrt(np.sum((dx * rel_error * np.abs(y)) ** 2))
        npts[k] = x.size
    if np.all(np.isnan(area)):
        raise ModelError("raman:physics:emptyRegion",
                         f"No spectrum has data in [{lo:g} {hi:g}]. The set spans "
                         f"[{np.nanmin(S.x):g} {np.nanmax(S.x):g}].")
    W = _head_table(S, n)
    v = var or _pick_var(W)

    nm = normalize.lower()
    if nm == "max":
        ref = np.nanmax(area)
        err, area = err / ref, area / ref
    elif nm == "first":
        ref = area[np.flatnonzero(np.isfinite(area))[0]]
        err, area = err / ref, area / ref
    elif nm != "none":
        raise ModelError("raman:physics:badNormalize",
                         f'Normalize must be "none", "max" or "first"; got "{normalize}".')
    W["Area"] = area
    W["Area_err"] = err
    W["nPoints"] = npts

    if not math.isnan(reference):
        if not v:
            raise ModelError("raman:physics:noVariable",
                             'Reference needs a series variable to find the reference spectrum '
                             f"by. Pass var=\"...\"; the set has: {', '.join(W.columns)}.")
        vv = W[v].to_numpy(float)
        iref = int(mlab.vmin(np.abs(vv - reference))[1])
        a_ref, e_ref = area[iref], err[iref]
        if not math.isfinite(a_ref):
            raise ModelError("raman:physics:badReference",
                             f"The spectrum nearest {v} = {reference:g} has no area to subtract.")
        W["Delta"] = np.abs(area - a_ref)
        W["Delta_err"] = np.sqrt(err ** 2 + e_ref ** 2)
        W["RelPct"] = 100 * np.abs(area - a_ref) / abs(a_ref)
        W["RelPct_err"] = 100 * np.sqrt((err / abs(a_ref)) ** 2 + (area * e_ref / a_ref ** 2) ** 2)
        W.attrs.update(ReferenceRow=iref, ReferenceValue=float(vv[iref]), ReferenceArea=a_ref,
                       Region=(lo, hi), Baseline=baseline)
    else:
        W.attrs.update(Region=(lo, hi), Baseline=baseline)
    return W


def _subtract_baseline(x, y, baseline, end_span):
    b = baseline.lower()
    if b == "none":
        return y
    if b == "linear":
        return y - _line_through(x[0], y[0], x[-1], y[-1], x)
    if b == "endpoints":
        m = int(min(max(1, mlab.mround(end_span)), y.size // 2))
        y1, y2 = np.mean(y[:m]), np.mean(y[-m:])
        x1, x2 = np.mean(x[:m]), np.mean(x[-m:])
        return y - _line_through(x1, y1, x2, y2, x)
    raise ModelError("raman:physics:badBaseline",
                     f'Baseline must be "none", "linear" or "endpoints"; got "{baseline}".')


def _line_through(x1, y1, x2, y2, x):
    a1 = (y2 - y1) / max(mlab.EPS, x2 - x1)
    return y1 + a1 * (x - x1)


def _head_table(S, n):
    if S.meta.empty or len(S.meta) != n:
        return pd.DataFrame({"Index": np.arange(1, n + 1)})
    T = S.meta[[c for c in S.meta.columns if c != "Source"]].copy().reset_index(drop=True)
    T.insert(0, "Index", np.arange(1, n + 1))
    return T


def _pick_var(T):
    for c in ("Temperature", "Position", "Time", "Pressure", "Field", "Z"):
        if c in T.columns and pd.api.types.is_numeric_dtype(T[c]) \
                and not pd.api.types.is_bool_dtype(T[c]):
            v = T[c].to_numpy(float)
            if np.unique(v[np.isfinite(v)]).size > 1:
                return c
    return ""
