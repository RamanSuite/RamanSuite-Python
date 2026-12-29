"""Ports of boseCorrect.m, normalize.m, darkSubtract.m, darkPolynomial.m,
matchGrid.m and applyResponse.m."""

from __future__ import annotations

import math
import warnings

import numpy as np

from ..spectrum import Spectrum, SpectrumError, as_spectrum, interp1
from ..spectrum_set import SpectrumSet
from ..util import mlab
from ..util.signal import movmean

_trapz = getattr(np, "trapezoid", None) or np.trapz


# =========================================================================
#  boseCorrect
# =========================================================================
def bose_correct(s, *, temperature=math.nan, branch: str = "stokes", frequency: bool = False,
                 fourth: bool = False, min_shift: float = 1, hc_over_kb: float = 1.4387768775039337):
    """Divide out the thermal population factor: n+1 (Stokes), n (anti-Stokes),
    or chosen per point from the sign of x ("auto"). Optionally also by w and
    w^4. |w| below MIN_SHIFT is left untouched. The result's y unit is "chi"."""
    if branch not in ("stokes", "antistokes", "auto"):
        raise SpectrumError("raman:correct:badBranch",
                            f"Branch must be 'stokes', 'antistokes' or 'auto', got '{branch}'.")
    opts = dict(temperature=temperature, branch=branch, frequency=frequency, fourth=fourth,
                min_shift=min_shift, hc_over_kb=hc_over_kb)
    if isinstance(s, SpectrumSet):
        if s.is_shared and s.n_spectra > 0:
            return _bose_set(s, opts)
        out = s.apply(lambda sp: bose_correct(sp, **opts), label="boseCorrect", takes_index=False)
        out.y_unit = "chi"
        return out

    T = temperature
    if math.isnan(T):
        T = float(s.get_meta("Temperature", math.nan))
    if math.isnan(T):
        raise SpectrumError("raman:correct:noTemperature",
                            f"No temperature for spectrum '{s.name}'. Pass temperature=, or add a "
                            "metadata rule so it is read from the filename.")
    if T <= 0:
        raise SpectrumError("raman:correct:badTemperature",
                            f"Temperature must be positive, got {T:g} K.")
    x = s.x
    u = hc_over_kb * np.abs(x) / T
    with np.errstate(divide="ignore"):
        n = 1 / np.expm1(u)
    if branch == "stokes":
        factor = n + 1
    elif branch == "antistokes":
        factor = n.copy()
    else:
        factor = n.copy()
        factor[x >= 0] = n[x >= 0] + 1
    if frequency:
        factor = factor * np.abs(x)
    if fourth:
        factor = factor * np.abs(x) ** 4
    y = s.y.copy()
    k = (np.abs(x) >= min_shift) & np.isfinite(factor) & (factor != 0)
    y[k] = y[k] / factor[k]
    out = s.with_y(y, "boseCorrect", dict(temperature=T, branch=branch, frequency=frequency,
                                          fourth=fourth, minShift=min_shift, hcOverKB=hc_over_kb,
                                          nUntouched=int(np.count_nonzero(~k))))
    return out.with_(y_unit="chi")


def _bose_set(S: SpectrumSet, o) -> SpectrumSet:
    n = S.n_spectra
    if math.isnan(o["temperature"]):
        T = (S.meta["Temperature"].to_numpy(dtype=float) if "Temperature" in S.vars
             else np.full(n, np.nan))
    else:
        T = np.full(n, float(o["temperature"]))
    bad = np.flatnonzero(np.isnan(T))
    if bad.size:
        raise SpectrumError("raman:correct:noTemperature",
                            f"No temperature for spectrum '{S.meta['Name'].iat[bad[0]]}'. Pass "
                            "temperature=, or add a metadata rule so it is read from the filename.")
    bad = np.flatnonzero(T <= 0)
    if bad.size:
        raise SpectrumError("raman:correct:badTemperature",
                            f"Temperature must be positive, got {T[bad[0]]:g} K.")
    x = S.x[None, :]
    ax = np.abs(x)
    U = o["hc_over_kb"] * ax / T[:, None]
    with np.errstate(divide="ignore"):
        N = 1 / np.expm1(U)
    if o["branch"] == "stokes":
        F = N + 1
    elif o["branch"] == "antistokes":
        F = N
    else:
        F = N + (x >= 0)
    if o["frequency"]:
        F = F * ax
    if o["fourth"]:
        F = F * ax ** 4
    Y = S.Y.copy()
    k = (ax >= o["min_shift"]) & np.isfinite(F) & (F != 0)
    Y[k] = Y[k] / F[k]
    out = S.copy()
    out.Y = Y
    out.y_unit = "chi"
    return out.add_history("boseCorrect", dict(n=n, branch=o["branch"], frequency=o["frequency"],
                                               fourth=o["fourth"], minShift=o["min_shift"],
                                               hcOverKB=o["hc_over_kb"]))


# =========================================================================
#  normalize
# =========================================================================
def normalize(s, *, method: str = "max", region=None, norm_x=math.nan, value=math.nan):
    """Scale by a convention: max, area, range, atX, region, vector, value, snv."""
    if isinstance(s, SpectrumSet):
        return s.apply(lambda sp: normalize(sp, method=method, region=region, norm_x=norm_x,
                                            value=value), label="normalize", takes_index=False)
    x, y = s.x, s.y
    if region is None or len(region) == 0:
        k = np.ones(x.shape, bool)
    else:
        k = (x >= region[0]) & (x <= region[1])
        if not k.any():
            raise SpectrumError("raman:correct:emptyRegion",
                                f"Region [{region[0]:g} {region[1]:g}] selects no points of '{s.name}'.")
    with np.errstate(all="ignore"):
        if method == "max":
            f = mlab.vmax(y[k])[0]
            y_out = y / f
        elif method == "area":
            f = float(_trapz(y[k], x[k]))
            y_out = y / f
        elif method == "vector":
            f = float(np.linalg.norm(y[k]))
            y_out = y / f
        elif method == "range":
            lo, hi = mlab.vmin(y[k])[0], mlab.vmax(y[k])[0]
            f = hi - lo
            y_out = (y - lo) / f
        elif method == "region":
            f = mlab.mean(y[k])
            y_out = y / f
        elif method == "value":
            f = value
            y_out = y / f
        elif method == "atX":
            if math.isnan(norm_x):
                raise SpectrumError("raman:correct:noNormX", "Method='atX' needs norm_x=.")
            f = float(interp1(x, y, [norm_x], "linear", True)[0])
            y_out = y / f
        elif method == "snv":
            f = mlab.std(y[k])
            y_out = (y - mlab.mean(y[k])) / f
        else:
            raise SpectrumError("raman:correct:badMethod",
                                f"Unknown normalisation '{method}'. Use max, area, range, atX, "
                                "region, vector or snv.")
    if not np.isfinite(f) or f == 0:
        raise SpectrumError("raman:correct:degenerateNormalizer",
                            f"Normalising '{s.name}' by method '{method}' gave a factor of {f:g}; the "
                            "spectrum is flat or empty over the chosen region.")
    return s.with_y(y_out, "normalize", dict(method=method, factor=f,
                                             region=[] if region is None else list(region)))


# =========================================================================
#  matchGrid / darkPolynomial / darkSubtract
# =========================================================================
def match_grid(ref: Spectrum, x, what: str = "reference") -> np.ndarray:
    """REF interpolated onto X; a warning when that means extrapolating."""
    x = np.asarray(x, dtype=float).ravel()
    if ref.x.shape == x.shape and np.array_equal(ref.x, x):
        return ref.y.copy()
    lo, hi = mlab.vmin(ref.x)[0], mlab.vmax(ref.x)[0]
    n_out = int(np.count_nonzero((x < lo) | (x > hi)))
    if n_out > 0:
        warnings.warn(f"{n_out} of {x.size} points lie outside the {what}'s range "
                      f"[{lo:.4g} {hi:.4g}]; those values are extrapolated.", stacklevel=3)
    return interp1(ref.x, ref.y, x, "linear", True)


def dark_polynomial(dark, order: int = 3):
    """(f, info): a polynomial fitted to the dark counts, held at its end
    values outside the measured range."""
    d = as_spectrum(dark, "dark reference")
    x, y = d.x, d.y
    k = np.isfinite(x) & np.isfinite(y)
    x, y = x[k], y[k]
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if x.size <= order:
        raise SpectrumError("raman:correct:darkTooShort",
                            f"A polynomial of order {order} needs more than {order} dark points; "
                            f"the dark has {x.size}.")
    mu = (mlab.mean(x), max(mlab.std(x), mlab.EPS))
    p = mlab.polyfit((x - mu[0]) / mu[1], y, int(order))
    lo, hi = x[0], x[-1]

    def f(xq):
        xq = np.asarray(xq, dtype=float).ravel()
        return np.polyval(p, (np.fmin(np.fmax(xq, lo), hi) - mu[0]) / mu[1])

    fit = f(x)
    r = y - fit
    info = dict(Order=int(order), RMS=math.sqrt(float(np.mean(r ** 2))),
                R2=1 - float(np.sum(r ** 2)) / max(float(np.sum((y - mlab.mean(y)) ** 2)), mlab.EPS),
                Range=(lo, hi), X=x, Y=y, Fit=fit, Residual=r, Name=d.name)
    return f, info


def dark_subtract(s, dark, *, scale: float = 1, clip_negative: bool = False, smooth: float = 0,
                  method: str = "raw", order: int = 3):
    """Subtract a dark reference (as measured, or a polynomial through it)."""
    if method not in ("raw", "polynomial"):
        raise SpectrumError("raman:correct:badMethod", 'method must be "raw" or "polynomial".')
    d = as_spectrum(dark, "dark reference")
    if smooth > 1:
        d = d.with_y(movmean(d.y, int(mlab.mround(smooth))), "smooth", dict(span=smooth))
    if method == "polynomial":
        dark_at = dark_polynomial(d, order)[0]
    else:
        def dark_at(xq):
            return match_grid(d, xq, "dark reference")
    info = dict(dark=d.name, method=method, scale=scale, clipNegative=clip_negative)
    if method == "polynomial":
        info["order"] = order

    if isinstance(s, SpectrumSet):
        if s.is_shared:
            yd = dark_at(s.x)
            out = s.copy()
            out.Y = s.Y - scale * yd[None, :]
            info["nNegative"] = int(np.count_nonzero(out.Y < 0))
            if clip_negative:
                out.Y[out.Y < 0] = 0
            return out.add_history("darkSubtract", info)
        return s.apply(lambda sp: dark_subtract(sp, d, scale=scale, clip_negative=clip_negative,
                                                method=method, order=order),
                       label="darkSubtract", takes_index=False)
    yd = dark_at(s.x)
    y = s.y - scale * yd
    info["nNegative"] = int(np.count_nonzero(y < 0))
    if clip_negative:
        y[y < 0] = 0
    return s.with_y(y, "darkSubtract", info)


# =========================================================================
#  applyResponse
# =========================================================================
def apply_response(s, resp, *, min_response: float = 1e-3):
    """Divide by an instrument response; points where it is below MIN_RESPONSE
    are left uncorrected and counted."""
    r = as_spectrum(resp, "instrument response")
    if isinstance(s, SpectrumSet):
        if s.is_shared:
            yr = _held_at(r, s.x)
            k = yr >= min_response
            out = s.copy()
            out.Y[:, k] = s.Y[:, k] / yr[k][None, :]
            return out.add_history("applyResponse", dict(minResponse=min_response,
                                                         nSkipped=int(np.count_nonzero(~k))))
        return s.apply(lambda sp: apply_response(sp, r, min_response=min_response),
                       label="applyResponse", takes_index=False)
    yr = _held_at(r, s.x)
    y = s.y.copy()
    k = yr >= min_response
    y[k] = y[k] / yr[k]
    return s.with_y(y, "applyResponse", dict(minResponse=min_response,
                                             nSkipped=int(np.count_nonzero(~k))))


def _held_at(r: Spectrum, x) -> np.ndarray:
    """The response at X, held at its end values outside its range."""
    lo, hi = mlab.vmin(r.x)[0], mlab.vmax(r.x)[0]
    return interp1(r.x, r.y, np.fmin(np.fmax(np.asarray(x, float), lo), hi), "linear")
