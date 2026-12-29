"""A collection of Raman spectra sharing one metadata table (SpectrumSet.m).

The single data model for every measurement kind: a temperature series (meta
has Temperature), a line scan (Position), a map (X and Y), kinetics (Time), or
a lone spectrum (a set of one). Nothing here knows which it is holding.

STORAGE. When every spectrum shares one abscissa, the ordinate is a dense
nSpectra-by-nPoints matrix Y. Ragged sets keep a list of Spectrum and can be
put on a common grid with regrid().

Indices are 0-based in Python.
"""

from __future__ import annotations

import copy
import warnings
from datetime import datetime
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .spectrum import Spectrum, SpectrumError, interp1
from .util import mlab


class SpectrumSet:
    def __init__(self, spectra: Sequence[Spectrum] = (), *, name: str = "",
                 force_ragged: bool = False):
        self.x = np.zeros(0)            # shared abscissa (empty when ragged)
        self.Y = np.zeros((0, 0))       # nSpectra x nPoints (shared-grid case)
        self.ragged: list[Spectrum] = []
        self.meta = pd.DataFrame()
        self.x_unit = "cm^-1"
        self.y_unit = "counts"
        self.name = name
        self.history: list[dict] = []
        spectra = list(spectra)
        if not spectra:
            return
        self.x_unit = spectra[0].x_unit
        self.y_unit = spectra[0].y_unit
        units = sorted({s.x_unit for s in spectra})
        if len(units) > 1:
            warnings.warn(f"Spectra have differing x units ({', '.join(units)}); "
                          f"using {self.x_unit}.", stacklevel=2)
        if not force_ragged and _grids_match(spectra):
            self.x = spectra[0].x.copy()
            self.Y = np.vstack([s.y for s in spectra])
        else:
            self.ragged = spectra
        self.meta = _build_meta_table(spectra)

    #, copies -----------------------------------------------------------------
    def copy(self) -> "SpectrumSet":
        c = SpectrumSet.__new__(SpectrumSet)
        c.__dict__.update(self.__dict__)
        c.x = self.x.copy()
        c.Y = self.Y.copy()
        c.ragged = list(self.ragged)
        c.meta = self.meta.copy()
        c.history = list(self.history)
        return c

    #, views ------------------------------------------------------------------
    @property
    def is_shared(self) -> bool:
        return self.x.size > 0

    @property
    def n_spectra(self) -> int:
        return self.Y.shape[0] if self.is_shared else len(self.ragged)

    @property
    def n_points(self) -> float:
        return self.x.size if self.is_shared else np.nan

    @property
    def vars(self) -> list[str]:
        return list(self.meta.columns)

    def __len__(self) -> int:
        return self.n_spectra

    #, access -----------------------------------------------------------------
    def get(self, k: int) -> Spectrum:
        """One spectrum (0-based index)."""
        if self.is_shared:
            s = Spectrum(self.x, self.Y[k, :].copy(), x_unit=self.x_unit, y_unit=self.y_unit)
        else:
            s = self.ragged[k]
        meta = {} if self.meta.empty else {c: _plain(self.meta.iloc[k][c]) for c in self.meta.columns}
        return s.with_(name=self._meta_value(k, "Name", ""),
                       source=self._meta_value(k, "Source", ""),
                       meta=meta if meta else dict(s.meta))

    def set(self, k: int, s: Spectrum) -> "SpectrumSet":
        """Replace one spectrum."""
        out = self.copy()
        if out.is_shared:
            if s.x.shape != out.x.shape or not np.array_equal(s.x, out.x):
                s = s.interp_to(out.x, extrap=True)
            out.Y[k, :] = s.y
        else:
            out.ragged[k] = s
        return out

    def subset(self, k) -> "SpectrumSet":
        """Select spectra by index list or boolean mask."""
        k = np.asarray(k)
        if k.dtype == bool:
            k = np.flatnonzero(k)
        k = k.astype(int).ravel()
        out = self.copy()
        if out.is_shared:
            out.Y = out.Y[k, :]
        else:
            out.ragged = [out.ragged[i] for i in k]
        if not out.meta.empty:
            out.meta = out.meta.iloc[k].reset_index(drop=True)
        return out.add_history("subset", dict(n=int(k.size)))

    def sort_by(self, var: str, *, direction: str = "ascend") -> "SpectrumSet":
        """Order the set by a metadata variable."""
        self.require_var(var)
        k = mlab.sort_index(self.meta[var].to_numpy(), descending=direction == "descend")
        return self.subset(k).add_history("sortBy", dict(var=var))

    def require_var(self, var) -> None:
        """Error clearly when an analysis needs a variable the set lacks."""
        want = [var] if isinstance(var, str) else list(var)
        miss = [v for v in want if v not in self.vars]
        if miss:
            raise SpectrumError(
                "raman:SpectrumSet:missingVar",
                f"This set has no metadata variable '{', '.join(miss)}'.\n"
                f"Available: {', '.join(self.vars)}\n"
                "Add a rule (MetaRules) so it is read from the filename or file header.")

    def regrid(self, x_new=None, *, method: str = "linear") -> "SpectrumSet":
        """Put every spectrum on a common abscissa. With no target, the overlap
        of all spectra at the median point spacing (nothing extrapolated)."""
        if x_new is None or np.size(x_new) == 0:
            if self.is_shared:
                return self
            lo = max(mlab.vmin(s.x)[0] for s in self.ragged)
            hi = min(mlab.vmax(s.x)[0] for s in self.ragged)
            dx = mlab.median([mlab.median(np.diff(s.x)) for s in self.ragged])
            if not hi > lo:
                raise SpectrumError("raman:SpectrumSet:noOverlap",
                                    "Spectra share no common x range; cannot regrid.")
            x_new = _colon(lo, dx, hi)
        x_new = np.asarray(x_new, dtype=float).ravel()
        Ynew = np.zeros((self.n_spectra, x_new.size))
        for k in range(self.n_spectra):
            s = self.get(k)
            Ynew[k, :] = interp1(s.x, s.y, x_new, method, extrap=True)
        out = self.copy()
        out.x, out.Y, out.ragged = x_new, Ynew, []
        return out.add_history("regrid", dict(nPoints=int(x_new.size), method=method))

    def apply(self, fcn: Callable, *, label: str = "apply",
              progress: Optional[Callable[[int, int], None]] = None,
              takes_index: Optional[bool] = None) -> "SpectrumSet":
        """Map FCN over every spectrum. FCN(s) or FCN(s, k) returns a Spectrum."""
        import inspect
        n = self.n_spectra
        if takes_index is None:
            try:
                takes_index = len(inspect.signature(fcn).parameters) >= 2
            except (TypeError, ValueError):
                takes_index = False
        out = []
        for k in range(n):
            out.append(fcn(self.get(k), k) if takes_index else fcn(self.get(k)))
            if progress is not None:
                progress(k + 1, n)
        res = SpectrumSet(out, name=self.name)
        res.meta = self.meta.copy()        # preserve original metadata
        res.history = list(self.history)   # and provenance
        return res.add_history(label, dict(n=n))

    def add_history(self, op: str, params: dict | None = None) -> "SpectrumSet":
        out = self.copy()
        out.history.append(dict(op=op, params=dict(params or {}), when=datetime.now()))
        return out

    def cube(self, *, x_var: str = "X", y_var: str = "Y") -> np.ndarray:
        """Reshape a mapped set into an (nY x nX x nPoints) hypercube."""
        self.require_var([x_var, y_var])
        if not self.is_shared:
            raise SpectrumError("raman:SpectrumSet:notShared", "Regrid the set before building a cube.")
        xs = np.unique(self.meta[x_var].to_numpy())
        ys = np.unique(self.meta[y_var].to_numpy())
        if xs.size * ys.size != self.n_spectra:
            raise SpectrumError(
                "raman:SpectrumSet:notRectangular",
                f"Map is not a full rectangular grid ({xs.size} unique X x {ys.size} unique Y "
                f"= {xs.size * ys.size}, but the set holds {self.n_spectra} spectra).")
        ix = np.searchsorted(xs, self.meta[x_var].to_numpy())
        iy = np.searchsorted(ys, self.meta[y_var].to_numpy())
        C = np.full((ys.size, xs.size, self.x.size), np.nan)
        for k in range(self.n_spectra):
            C[iy[k], ix[k], :] = self.Y[k, :]
        return C

    def __repr__(self) -> str:
        s = "SpectrumSet" + (f" '{self.name}'" if self.name else "")
        s += f"\n    {self.n_spectra} spectra"
        if self.is_shared:
            s += f", shared grid of {self.x.size} points [{self.x[0]:.5g} {self.x[-1]:.5g}] {self.x_unit}"
        else:
            s += ", ragged grids"
        if not self.meta.empty:
            s += f"\n    variables: {', '.join(self.vars)}"
        return s

    #, private --------------------------------------------------------------------
    def _meta_value(self, k, field, default):
        if not self.meta.empty and field in self.meta.columns:
            v = self.meta.iloc[k][field]
            return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
        return default


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def _colon(lo, dx, hi) -> np.ndarray:
    """MATLAB lo:dx:hi."""
    n = int(np.floor((hi - lo) / dx * (1 + mlab.EPS) + 1e-10)) + 1
    return lo + dx * np.arange(n)


def _grids_match(spectra) -> bool:
    x1 = spectra[0].x
    return all(s.x.size == x1.size and np.array_equal(s.x, x1) for s in spectra)


def _is_num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and v == "")


def _build_meta_table(spectra) -> pd.DataFrame:
    """Union of every meta field across the set. A spectrum missing a field gets
    a typed blank (NaN or "")."""
    fields: list[str] = ["Name", "Source"]
    for s in spectra:
        for f in s.meta:
            if f not in fields:
                fields.append(f)
    n = len(spectra)
    cols = {}
    for f in fields:
        vals = []
        for s in spectra:
            if f == "Name":
                vals.append(s.name)
            elif f == "Source":
                vals.append(s.source)
            else:
                vals.append(s.meta.get(f, None))
        is_num = [_is_num(v) for v in vals]
        is_miss = [v is None or (isinstance(v, float) and np.isnan(v)) for v in vals]
        if all(a or b for a, b in zip(is_num, is_miss)) and any(is_num):
            cols[f] = np.array([float(v) if a else np.nan for v, a in zip(vals, is_num)])
        else:
            cols[f] = ["" if m else str(v) for v, m in zip(vals, is_miss)]
    return pd.DataFrame(cols, index=range(n))
