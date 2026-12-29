"""Correct the wavenumber axis against a reference standard (port of calibrateAxis.m)."""

from __future__ import annotations

import math
import warnings

import numpy as np

from ..fit.auto import seed_peak
from ..fit.fit_spectrum import fit_spectrum
from ..fit.model import Model
from ..model import get as get_component
from ..spectrum import Spectrum, SpectrumError, as_spectrum
from ..spectrum_set import SpectrumSet
from ..util import mlab


def calibrate_axis(s, *, reference=None, known=(), search: float = 15, window=None,
                   method: str = "lorentzian", offset=math.nan, model: str = "shift", params=()):
    """(corrected, cal). PARAMS: dicts with Name, Value, Fixed, Lower, Upper
    overriding the line fit (NaN = automatic)."""
    if not math.isnan(offset):
        cal = dict(offset=offset, scale=1, found=[], known=[], residual=[], error=[],
                   method="explicit", fit=[])
        return _apply_cal(s, cal), cal
    if reference is None or len(known) == 0:
        raise SpectrumError("raman:correct:noReference",
                            "Give either offset=, or both reference= and known=.")
    ref = as_spectrum(reference, "calibration standard")
    known = np.sort(np.asarray(known, dtype=float).ravel())
    found = np.full(known.size, np.nan)
    found_err = np.full(known.size, np.nan)
    fits = [None] * known.size
    W = None if window is None else np.atleast_2d(np.asarray(window, dtype=float))
    if W is not None and W.shape[0] not in (1, known.size):
        raise SpectrumError("raman:correct:badWindow",
                            f"Window must be one [lo hi], or one row per known line; got "
                            f"{W.shape[0]} rows for {known.size} line(s).")
    for k in range(known.size):
        if W is None:
            win = (known[k] - search, known[k] + search)
        elif W.shape[0] == 1:
            win = tuple(W[0])
        else:
            win = tuple(W[k])
        try:
            seg = ref.crop(win)
        except SpectrumError:
            a, b = ref.x_range
            raise SpectrumError(
                "raman:correct:lineNotInRange",
                f"The standard covers [{a:.4g} {b:.4g}] cm^-1, which does not include the search "
                f"window [{win[0]:.4g} {win[1]:.4g}] around the expected line at {known[k]:.4g}.")
        found[k], found_err[k], fits[k] = _locate(seg.x, seg.y, method, params)

    bad = np.isnan(found)
    if bad.any():
        raise SpectrumError("raman:correct:lineNotFound",
                            f"Could not locate the reference line(s) at {known[bad].tolist()} cm^-1. "
                            "Widen search= or check the standard spectrum.")
    if model == "linear" and known.size >= 2:
        p = mlab.polyfit(found, known, 1)
        scale, off = p[0], p[1]
        residual = known - np.polyval(p, found)
    elif model == "linear":
        raise SpectrumError("raman:correct:tooFewLines",
                            f"Model='linear' needs at least two known lines; {known.size} given.")
    else:
        scale = 1.0
        off = mlab.mean(known - found)
        residual = known - (found + off)
    cal = dict(offset=float(off), scale=float(scale), found=found, known=known, residual=residual,
               error=found_err, method=method, fit=fits)
    if abs(off) > 5 * search:
        warnings.warn(f"Calibration offset is {off:.4g} cm^-1, which is large. Check that the "
                      "right line was found before applying this.", stacklevel=2)
    return _apply_cal(s, cal), cal


def _apply_cal(s, cal):
    if isinstance(s, SpectrumSet):
        if s.is_shared:
            out = s.copy()
            out.x = cal["scale"] * out.x + cal["offset"]
            return out.add_history("calibrateAxis", dict(offset=cal["offset"], scale=cal["scale"]))
        return s.apply(lambda sp: _apply_cal(sp, cal), label="calibrateAxis", takes_index=False)
    return s.with_(x=cal["scale"] * s.x + cal["offset"]).add_history(
        "calibrateAxis", dict(offset=cal["offset"], scale=cal["scale"], method=cal["method"]))


def _locate(x, y, method, over):
    """(centre, its standard error, the fit it came from) in a cropped window."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if method == "max":
        return x[mlab.argmax(y)], math.nan, None
    if method == "centroid":
        w = y - mlab.vmin(y)[0]
        w[w < 0.1 * mlab.vmax(w)[0]] = 0
        return (math.nan if np.sum(w) == 0 else float(np.sum(x * w) / np.sum(w))), math.nan, None
    try:
        c = get_component(method)
    except Exception:  # noqa: BLE001
        raise SpectrumError("raman:correct:badMethod",
                            "Method must be 'centroid', 'max', or a peak in the model library "
                            f"(lorentzian, voigt, gaussian, pseudoVoigt, ...); got '{method}'.")
    if c.kind != "peak":
        raise SpectrumError("raman:correct:notAPeak",
                            f"'{method}' is a {c.kind}, not a peak; a calibration line has to be "
                            "fitted with a lineshape.")
    k = mlab.argmax(y)
    edge = max(1, int(mlab.mround(0.1 * y.size)))
    base = mlab.median(np.concatenate([y[:edge], y[-edge:]]))
    height = y[k] - base
    half = y >= base + height / 2
    width = mlab.vmax(x[half])[0] - mlab.vmin(x[half])[0]
    if not width > 0 or not math.isfinite(width):
        width = mlab.mrange(x) / 10
    try:
        p0, lb, ub = seed_peak(c, x[k], height, width)
        M = Model().add(c, label="line", p0=p0, lower=lb, upper=ub)
        M = M.add("linear", label="bg", seed_x=x, seed_y=y)
        M = _apply_overrides(M, over)
        R = fit_spectrum(Spectrum(x, y), M)
        names = R.param_names
        if "line.xc" not in names or not np.isfinite(R.p[names.index("line.xc")]):
            return x[k], math.nan, None
        j = names.index("line.xc")
        xc = float(R.p[j])
        se = float(R.se[j]) if R.se.size > j else math.nan
        if xc < mlab.vmin(x)[0] or xc > mlab.vmax(x)[0]:
            return x[k], math.nan, None
        return xc, se, R
    except SpectrumError as e:
        if getattr(e, "ident", "") == "raman:correct:badOverride":
            raise
        return x[k], math.nan, None
    except Exception:  # noqa: BLE001 - fall back to the raw maximum
        return x[k], math.nan, None


def _apply_overrides(M: Model, over):
    names = M.param_names
    for o in over or ():
        name = str(o["Name"])
        if name not in names:
            continue
        t, p = M.param_index(name)
        lo, hi = M.terms[t].lower[p], M.terms[t].upper[p]
        if np.isfinite(o.get("Lower", math.nan)):
            lo = o["Lower"]
        if np.isfinite(o.get("Upper", math.nan)):
            hi = o["Upper"]
        if lo >= hi:
            raise SpectrumError("raman:correct:badOverride",
                                f"{name}: the lower bound {lo:g} is not below the upper bound {hi:g}.")
        v = M.terms[t].p0[p]
        if np.isfinite(o.get("Value", math.nan)):
            v = o["Value"]
        fixed = bool(o.get("Fixed", False))
        if fixed and (v < lo or v > hi):
            raise SpectrumError("raman:correct:badOverride",
                                f"{name} is fixed at {v:g}, outside its bounds [{lo:g} {hi:g}].")
        v = min(max(v, lo), hi)
        M = M.set_param(name, lower=lo, upper=hi, value=v, fixed=fixed)
    return M
