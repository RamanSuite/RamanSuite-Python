"""The spectral response curve from a white-light scan (port of instrumentResponse.m)."""

from __future__ import annotations

import math
import warnings

import numpy as np

from ..spectrum import Spectrum, SpectrumError, as_spectrum, interp1
from ..util import mlab
from ..util.smooth import smooth_loess
from .basic import dark_polynomial, match_grid

HAS_LOESS = True  # the Curve Fitting Toolbox's smooth(..., "loess") is ported


def instrument_response(white, *, dark=None, dark_fit=None, lamp=None, smooth: float = 0.04,
                        smooth_stage: str = "before", normalize: str = "max", norm_x=math.nan,
                        plateau_above=None, floor_scale=None, min_response: float = 1e-3,
                        response_fit: str = "smooth", poly_order: int = 6, range=None):
    """(response, info). See instrumentResponse.m for every option."""
    if response_fit not in ("smooth", "polynomial", "none"):
        raise SpectrumError("raman:correct:badResponseFit",
                            'response_fit must be "smooth", "polynomial" or "none".')
    w = as_spectrum(white, "white-light scan")
    if range is not None and len(range) == 2 and np.all(np.isfinite(range)) and range[1] > range[0]:
        w = w.crop(range)
    x = w.x
    y = w.y.copy()

    dark_used = "none"
    yd_raw = np.full(x.shape, np.nan)
    if dark is not None:
        d = as_spectrum(dark, "white-light dark")
        yd_raw = interp1(d.x, d.y, x, "linear")
        if dark_fit is None or np.size(dark_fit) == 0:
            yd = match_grid(d, x, "white-light dark")
            dark_used = "direct"
        else:
            order = int(np.asarray(dark_fit).ravel()[0])
            yd = dark_polynomial(d, order)[0](x)
            dark_used = f"poly{order}"
        y = y - yd
    else:
        yd = np.zeros(x.shape)
        warnings.warn("No dark frame given for the white-light scan; the detector offset "
                      "will be carried into the response curve.", stacklevel=2)
    raw_response = y.copy()

    if lamp is not None:
        L = as_spectrum(lamp, "lamp reference")
        yl = match_grid(L, x, "lamp reference")
        bad = yl <= 0
        if bad.any():
            raise SpectrumError("raman:correct:badLamp",
                                f"The lamp reference is zero or negative at {np.count_nonzero(bad)} "
                                "point(s); cannot divide by it.")
        y = y / yl

    if smooth_stage not in ("before", "after"):
        raise SpectrumError("raman:correct:badSmoothStage",
                            f"SmoothStage must be 'before' or 'after', got '{smooth_stage}'.")
    if response_fit == "smooth":
        def do_smooth(v):
            return _smooth_curve(x, v, smooth)
    elif response_fit == "polynomial":
        def do_smooth(v):
            return _poly_curve(x, v, poly_order)
    else:
        def do_smooth(v):
            return v
    if smooth_stage == "before":
        y = do_smooth(y)
    smoothed = y.copy()

    with np.errstate(all="ignore"):
        if normalize == "max":
            y = y / mlab.vmax(y)[0]
        elif normalize == "atX":
            if math.isnan(norm_x):
                raise SpectrumError("raman:correct:noNormX", "Normalize='atX' needs norm_x=.")
            y = y / float(interp1(x, y, [norm_x], "linear", True)[0])
        elif normalize != "none":
            raise SpectrumError("raman:correct:badNormalize",
                                f"Normalize must be 'max', 'atX' or 'none'; got '{normalize}'.")

    if plateau_above is not None and np.size(plateau_above):
        pa = float(np.asarray(plateau_above).ravel()[0])
        y[x >= pa] = 1
        if floor_scale is not None and np.size(floor_scale):
            fs = float(np.asarray(floor_scale).ravel()[0])
            k = x < pa
            if k.any():
                lo, hi = mlab.vmin(y[k])[0], mlab.vmax(y[k])[0]
                if hi > lo:
                    y[k] = fs + (y[k] - lo) * (1 - fs) / (hi - lo)

    before_fit = y.copy()
    if smooth_stage == "after":
        y = do_smooth(y)

    n_clamped = int(np.count_nonzero(y < min_response))
    if n_clamped > 0:
        warnings.warn(f"{n_clamped} response point(s) below {min_response:.3g} were clamped; "
                      "spectra there are not reliably correctable.", stacklevel=2)
        y = np.fmax(y, min_response)

    resp = Spectrum(x, y, name="instrument response", x_unit=w.x_unit, y_unit="relative")
    resp = resp.add_history("instrumentResponse", dict(
        dark=dark_used, lamp=lamp is not None, smooth=smooth, smoothStage=smooth_stage,
        normalize=normalize, nClamped=n_clamped))
    info = dict(x=x, white=w.y, dark=yd, darkRaw=yd_raw, rawResponse=raw_response,
                smoothed=smoothed, beforeFit=before_fit, response=y, darkUsed=dark_used)
    return resp, info


def _poly_curve(x, y, order):
    mu = (mlab.mean(x), max(mlab.std(x), mlab.EPS))
    p = mlab.polyfit((x - mu[0]) / mu[1], y, int(order))
    return np.polyval(p, (x - mu[0]) / mu[1])


def _smooth_curve(x, y, span):
    if span <= 0:
        return y
    return smooth_loess(x, y, span)
