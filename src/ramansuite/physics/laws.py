"""Temperature dependences fitted to a track (anharmonic.m, orderParameter.m, trendFit.m).

Each returns (R, p): the same Result a spectral fit returns, errors,
confidence intervals, at-bound flags, goodness of fit, and the fitted
constants as a plain dict.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from ..fit import Model, fit_spectrum
from ..model import Component, ModelError, get
from ..spectrum import Spectrum
from .core import axis_label, param_struct, pull_curve, target_for, weights_from


def anharmonic(source, term="", quantity: str = "Centre", *, model: str = "klemens",
               target: str = "auto", omega0: float = math.nan, free_omega0: bool = False,
               range=(-math.inf, math.inf), weights="errors", errors=None,
               drop_flagged: bool = False, multi_start: int = 5, confidence: float = 0.95,
               label: str = ""):
    """Klemens (three-phonon) or Balkanski (adds four-phonon) against temperature.

    The width models hold w0 in the occupation factor fixed: by default the
    lowest-temperature centre of the same track.
    """
    T, y, e, lbl, omega0_auto = pull_curve(source, term, quantity, errors=errors,
                                           drop_flagged=drop_flagged)
    if label:
        lbl = label
    if target == "auto":
        target = target_for(quantity)
    m = model.lower()
    if m == "klemens":
        comp = "klemensWidth" if target == "width" else "klemensShift"
    elif m == "balkanski":
        comp = "balkanskiWidth" if target == "width" else "balkanskiShift"
    else:
        raise ModelError("raman:physics:badModel",
                         f'Model must be "klemens" or "balkanski"; got "{model}".')
    M = Model(name=comp).add(comp, label="an", seed_x=T, seed_y=y)
    if target == "width":
        w0 = omega0
        if math.isnan(w0):
            w0 = omega0_auto
        if math.isnan(w0):
            raise ModelError("raman:physics:noOmega0",
                             f"The {comp} model needs the bare frequency w0 in its occupation "
                             "factor. Pass omega0=..., or fit the shift first and use its w0. "
                             "(It cannot be taken from a linewidth alone: the two are not "
                             "separable.)")
        M = M.set_param("an.w0", value=w0, fixed=not free_omega0, lower=min(w0 * 0.5, w0 - 50),
                        upper=max(w0 * 1.5, w0 + 50))
    w = weights_from(weights, e, y.size)
    s = Spectrum(T, y, name=lbl, x_unit="K", y_unit="cm^-1")
    R = fit_spectrum(s, M, range=range, weights=w, multi_start=multi_start,
                     confidence=confidence)
    R.x_name = "Temperature (K)"
    R.y_name = axis_label(quantity, target)
    R.name = lbl + "  " + comp
    return R, param_struct(R)


def order_parameter(source, term="", quantity: str = "Area", *, model: str = "landau",
                    tc: float = math.nan, fix_tc: bool = False, beta: float = math.nan,
                    fix_beta: bool = False, range=(-math.inf, math.inf), weights="errors",
                    errors=None, drop_flagged: bool = False, multi_start: int = 8,
                    confidence: float = 0.95, label: str = ""):
    """Critical behaviour: I(T) = A (Tc - T)^(2 beta) + C below Tc ("landau"),
    or M0 (1 - T/Tc)^beta + C ("powerLaw").

    Warns when Tc finished on its bound, or when fewer than three fitted
    points lie above it, both give a confident-looking wrong answer.
    """
    T, y, e, lbl, _ = pull_curve(source, term, quantity, errors=errors,
                                 drop_flagged=drop_flagged)
    if label:
        lbl = label
    m = model.lower()
    if m == "landau":
        comp, def_beta = "landauOP", 0.25
    elif m == "powerlaw":
        comp, def_beta = "powerLawOP", 0.35
    else:
        raise ModelError("raman:physics:badModel",
                         f'Model must be "landau" or "powerLaw"; got "{model}".')
    M = Model(name=comp).add(comp, label="op", seed_x=T, seed_y=y)
    if not math.isnan(tc):
        M = M.set_param("op.Tc", value=tc)
    if fix_tc:
        if math.isnan(tc):
            raise ModelError("raman:physics:noTc", "fix_tc needs a value: pass tc=... as well.")
        M = M.set_param("op.Tc", fixed=True)
    else:
        span = np.max(T) - np.min(T)
        M = M.set_param("op.Tc", lower=float(np.min(T)), upper=float(np.max(T) + 0.25 * span))
    b = def_beta if math.isnan(beta) else beta
    M = M.set_param("op.beta", value=b, fixed=fix_beta)
    w = weights_from(weights, e, y.size)
    s = Spectrum(T, y, name=lbl, x_unit="K", y_unit="a.u.")
    R = fit_spectrum(s, M, range=range, weights=w, multi_start=multi_start,
                     confidence=confidence)
    R.x_name = "Temperature (K)"
    R.y_name = axis_label(quantity, "shift")
    R.name = lbl + "  " + comp
    p = param_struct(R)

    names = R.param_names
    if "op.Tc" in names and not fix_tc:
        i = names.index("op.Tc")
        Tc = float(R.p[i])
        if R.at_bound[i]:
            warnings.warn(f"Tc finished on its bound ({Tc:.4g} K). The data do not constrain "
                          "it; measure through the transition, or fix Tc from another "
                          "measurement.", stacklevel=2)
        else:
            n_above = int(np.count_nonzero(R.x > Tc))
            if n_above < 3:
                warnings.warn(f"Only {n_above} of {R.gof['nPoints']} fitted points lie above the "
                              f"fitted Tc = {Tc:.4g} K. With the transition at the very edge of "
                              "the data, Tc and beta are an extrapolation rather than a "
                              f"measurement: this fit reached R^2 = {R.gof['R2']:.5f}, which "
                              "says nothing about whether Tc is right. Measure above the "
                              "transition, or fix Tc.", stacklevel=2)
    return R, p


def trend_fit(source, term="", quantity: str = "Centre", *, component="",
              range=(-math.inf, math.inf), weights="errors", errors=None,
              drop_flagged: bool = False, fix=(), start=None, multi_start: int = 5,
              confidence: float = 0.95, label: str = "", x_name: str = "", y_name: str = "",
              x_unit: str = "K"):
    """Any trend component (built-in, typed or a plugin) against any curve."""
    comp = component
    if isinstance(comp, str) and not comp:
        raise ModelError("raman:physics:noComponent",
                         'trend_fit needs a model: pass component="klemensShift", or any other '
                         'component of kind "trend". library(kind="trend") lists what is '
                         "available.")
    if not isinstance(comp, Component):
        comp = get(str(comp))
    if comp.kind != "trend":
        raise ModelError("raman:physics:notATrend",
                         f"'{comp.name}' is a {comp.kind} component. A trend fit runs against a "
                         "derived curve (omega(T), Gamma(T), area(T)), so it needs a "
                         'component of kind "trend".')
    x, y, e, lbl, _ = pull_curve(source, term, quantity, errors=errors,
                                 drop_flagged=drop_flagged)
    if label:
        lbl = label
    if x.size < 2:
        raise ModelError("raman:physics:tooFewPoints",
                         f"'{lbl}' gives {x.size} usable point(s); a trend needs at least two.")
    M = Model(name=comp.name).add(comp, label="tr", seed_x=x, seed_y=y)
    for f, v in (start or {}).items():
        M = M.set_param("tr." + f, value=v)
    for f in ([fix] if isinstance(fix, str) else fix):
        M = M.set_param("tr." + f, fixed=True)
    w = weights_from(weights, e, y.size)
    s = Spectrum(x, y, name=lbl, x_unit=x_unit, y_unit="")
    R = fit_spectrum(s, M, range=range, weights=w, multi_start=multi_start,
                     confidence=confidence)
    R.x_name = x_name or f"Temperature ({x_unit})"
    R.y_name = y_name or axis_label(quantity, target_for(quantity))
    R.name = lbl + "  " + comp.name
    return R, param_struct(R)
