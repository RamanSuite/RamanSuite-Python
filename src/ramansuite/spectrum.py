"""A single Raman spectrum: an x axis, a y axis, units and metadata (Spectrum.m).

A value object: every operation returns a new Spectrum and nothing is changed
behind your back. Each operation appends to HISTORY, which is what lets the
app answer "how was this trace produced?" later.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

import numpy as np
from scipy import interpolate


class SpectrumError(ValueError):
    def __init__(self, ident: str, message: str):
        super().__init__(message)
        self.ident = ident


@dataclass(frozen=True, eq=False)
class Spectrum:
    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    x_unit: str = "cm^-1"
    y_unit: str = "counts"
    name: str = ""
    meta: dict = field(default_factory=dict)   # arbitrary named variables (T, P, X, Y, t, ...)
    source: str = ""                           # originating file, if any
    history: tuple = ()                        # ({op, params, when}, ...)

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float).ravel()
        y = np.asarray(self.y, dtype=float).ravel()
        if x.size != y.size:
            raise SpectrumError("raman:Spectrum:sizeMismatch",
                                f"x has {x.size} points but y has {y.size}.")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)

    #, views ----------------------------------------------------------------
    @property
    def n(self) -> int:
        return self.x.size

    @property
    def x_range(self) -> tuple[float, float]:
        if self.x.size == 0:
            return (np.nan, np.nan)
        return (float(np.nanmin(self.x)), float(np.nanmax(self.x)))

    def with_(self, **kw) -> "Spectrum":
        return replace(self, **kw)

    #, operations -----------------------------------------------------------
    def add_history(self, op: str, params: dict | None = None) -> "Spectrum":
        """Record an operation in the provenance log."""
        h = dict(op=str(op), params=dict(params or {}), when=datetime.now())
        return replace(self, history=self.history + (h,))

    def sortx(self) -> "Spectrum":
        """Sort ascending in x and average duplicated abscissa values."""
        k = np.argsort(self.x, kind="stable")
        xs = self.x[k]
        ys = self.y[k]
        if xs.size > 1 and np.any(np.diff(xs) == 0):
            ux, g = np.unique(xs, return_inverse=True)
            sums = np.bincount(g, weights=ys, minlength=ux.size)
            counts = np.bincount(g, minlength=ux.size)
            xs, ys = ux, sums / counts
        return replace(self, x=xs, y=ys)

    def crop(self, rng) -> "Spectrum":
        """Restrict to an inclusive x range [lo, hi]."""
        lo, hi = float(rng[0]), float(rng[1])
        k = (self.x >= lo) & (self.x <= hi)
        if not k.any():
            a, b = self.x_range
            raise SpectrumError(
                "raman:Spectrum:emptyCrop",
                f"Range [{lo:g} {hi:g}] selects no points (data spans [{a:g} {b:g}]).")
        return replace(self, x=self.x[k], y=self.y[k]).add_history("crop", dict(range=[lo, hi]))

    def interp_to(self, x_new, *, method: str = "linear", extrap: bool = False) -> "Spectrum":
        """Resample onto a new abscissa (MATLAB interp1: NaN outside unless EXTRAP)."""
        x_new = np.asarray(x_new, dtype=float).ravel()
        y_new = interp1(self.x, self.y, x_new, method, extrap)
        return replace(self, x=x_new, y=y_new).add_history(
            "interpTo", dict(method=method, extrap=extrap, nPoints=x_new.size))

    def with_y(self, y_new, op: str = "withY", params: dict | None = None) -> "Spectrum":
        """Replace y, keeping x/meta and logging the operation."""
        y_new = np.asarray(y_new, dtype=float).ravel()
        if y_new.size != self.n:
            raise SpectrumError("raman:Spectrum:sizeMismatch",
                                f"Replacement y has {y_new.size} points, expected {self.n}.")
        return replace(self, y=y_new).add_history(op, params)

    def get_meta(self, name: str, default: Any = None) -> Any:
        return self.meta.get(name, default)

    def set_meta(self, name: str, value: Any) -> "Spectrum":
        m = copy.copy(self.meta)
        m[name] = value
        return replace(self, meta=m)

    def history_table(self) -> list[dict]:
        return [dict(op=h["op"], params=_struct2str(h["params"]), when=h["when"])
                for h in self.history]


def interp1(x, y, xq, method: str = "linear", extrap: bool = False) -> np.ndarray:
    """MATLAB interp1 for the methods the app uses."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    xq = np.asarray(xq, dtype=float).ravel()
    k = np.argsort(x, kind="stable")
    x, y = x[k], y[k]
    method = method.lower()
    if method == "linear":
        out = np.interp(xq, x, y)
        if extrap and x.size >= 2:
            lo = xq < x[0]
            hi = xq > x[-1]
            out[lo] = y[0] + (xq[lo] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
            out[hi] = y[-1] + (xq[hi] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
    elif method == "nearest":
        f = interpolate.interp1d(x, y, kind="nearest", bounds_error=False,
                                 fill_value="extrapolate" if extrap else np.nan)
        out = f(xq)
    elif method == "pchip":
        out = interpolate.PchipInterpolator(x, y, extrapolate=True)(xq)
    elif method in ("spline", "cubic"):
        f = (interpolate.CubicSpline(x, y) if method == "spline"
             else interpolate.PchipInterpolator(x, y))
        out = f(xq)
    elif method == "makima":
        out = interpolate.Akima1DInterpolator(x, y, method="makima", extrapolate=True)(xq)
    else:
        raise ValueError(f"interp1 method '{method}' is not supported.")
    if not extrap:
        out = np.where((xq < x[0]) | (xq > x[-1]), np.nan, out)
    return out


def _struct2str(d: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in d.items())


def as_spectrum(v, what: str = "reference") -> Spectrum:
    """Coerce a Spectrum, an [x y] matrix or an (x, y) pair into a Spectrum."""
    if isinstance(v, Spectrum):
        return v
    if isinstance(v, tuple) and len(v) == 2:
        return Spectrum(v[0], v[1], name=what)
    a = np.asarray(v, dtype=float) if not isinstance(v, (str, bytes)) else None
    if a is not None and a.ndim == 2 and a.shape[1] >= 2:
        return Spectrum(a[:, 0], a[:, 1], name=what)
    if isinstance(v, str):
        from .io import read  # noqa: PLC0415 - io is ported in phase 2
        return read(v)
    raise SpectrumError("raman:correct:badReference",
                        f"The {what} must be a Spectrum, a file path, or an [x y] matrix; "
                        f"got a {type(v).__name__}.")


def x_label(unit: str) -> str:
    return f"Raman shift ({unit})" if unit else "Raman shift"


def y_label(unit: str) -> str:
    """The y-axis label for spectra in this unit (raman.figures.yLabel)."""
    unit = str(unit)
    if unit == "chi":
        return "χ″(ω) (arb. units)"
    if not unit:
        return "Intensity"
    return f"Intensity ({unit})"
