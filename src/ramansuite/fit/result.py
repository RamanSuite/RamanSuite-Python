"""The outcome of one fit: parameters, errors, goodness of fit, curves (Result.m).

ERRORS. Standard errors come from the covariance matrix (J'J)^-1 * SSE/(n - nFree),
with J the Jacobian of the *weighted* residual at the solution and nFree the
number of parameters the solver actually varied. A tied parameter is reported
with the error of the parameter it follows. A parameter that finished on a
bound has no meaningful error: its error is NaN and AtBound is flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..util import mlab
from .model import Model

_trapz = getattr(np, "trapezoid", None) or np.trapz


def trapz(x, y) -> float:
    return float(_trapz(np.asarray(y, dtype=float), np.asarray(x, dtype=float)))


@dataclass(eq=False)
class Result:
    model: Optional[Model] = None      # values = the solution
    name: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)

    x: np.ndarray = field(default_factory=lambda: np.zeros(0))         # abscissa actually fitted
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))         # data actually fitted
    y_fit: np.ndarray = field(default_factory=lambda: np.zeros(0))
    terms: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # nPoints x nTerms
    residual: np.ndarray = field(default_factory=lambda: np.zeros(0))   # y - yFit
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))

    p: np.ndarray = field(default_factory=lambda: np.zeros(0))          # all parameters, packed
    se: np.ndarray = field(default_factory=lambda: np.zeros(0))         # standard errors
    ci: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))    # one row per parameter
    at_bound: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    free: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # varied by the solver
    cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))   # full covariance
    x_name: str = "x"
    y_name: str = "y"

    gof: dict = field(default_factory=dict)  # R2 adjR2 RMSE SSE chi2red AIC BIC nFree dof ...
    range: tuple = (-math.inf, math.inf)
    solver: str = ""
    exit_flag: float = math.nan
    message: str = ""
    converged: bool = False
    elapsed: float = math.nan
    confidence: float = 0.95

    #, views ----------------------------------------------------------------
    @property
    def param_names(self) -> list[str]:
        return [] if self.model is None else self.model.param_names

    @property
    def n_points(self) -> int:
        return int(np.size(self.x))

    def eval(self, x_new) -> np.ndarray:
        """The fitted model on any abscissa."""
        return self.model.eval(self.p, x_new)

    def eval_terms(self, x_new) -> np.ndarray:
        """Each fitted term on any abscissa."""
        return self.model.eval_terms(self.p, x_new)

    #, errors on derived quantities -----------------------------------------
    def propagate(self, fcn: Callable[[np.ndarray], float], *, step: float = 1e-6):
        """The error on any quantity computed from the parameters.

        FCN takes the full parameter vector and returns a scalar. The error is
        sqrt(g' C g) with g the numerical gradient and C the covariance, so
        correlations are included. Returns (error, gradient); NaN error when
        there is no covariance to work from.
        """
        e, grad = math.nan, np.zeros(0)
        if self.cov.size == 0 or self.p.size == 0:
            return e, grad
        p = self.p
        n = p.size
        grad = np.zeros(n)
        try:
            f0 = fcn(p)
        except Exception:  # noqa: BLE001
            return e, grad
        if np.size(f0) != 1 or not np.isfinite(f0):
            return e, grad
        for i in range(n):
            if not self.free[i]:
                continue  # fixed: contributes nothing
            h = step * max(abs(p[i]), 1)
            up = p.copy()
            dn = p.copy()
            up[i] = p[i] + h
            dn[i] = p[i] - h
            try:
                grad[i] = (fcn(up) - fcn(dn)) / (2 * h)
            except Exception:  # noqa: BLE001
                grad[i] = np.nan
        if not np.all(np.isfinite(grad)):
            return e, grad
        v = grad @ self.cov @ grad
        if v >= 0:
            e = math.sqrt(v)
        return e, grad

    def correlation(self):
        """Parameter correlation matrix: (names, matrix)."""
        if self.cov.size == 0:
            return [], np.zeros((0, 0))
        d = np.sqrt(np.diag(self.cov)).astype(float)
        d[d == 0] = np.nan
        with np.errstate(all="ignore"):
            M = self.cov / np.outer(d, d)
        return self.param_names, M

    #, tables -------------------------------------------------------------------
    def param_table(self) -> list[dict]:
        """One row per parameter: value, error, CI, status."""
        rows = []
        for k, r in enumerate(self.model.param_table()):
            if r["Fixed"]:
                status = "fixed"
            elif r["Tie"]:
                status = "tied to " + r["Tie"]
            elif self.at_bound[k]:
                status = "AT BOUND"
            else:
                status = ""
            rows.append(dict(Term=r["Term"], Component=r["Component"], Parameter=r["Parameter"],
                             Value=r["Value"], StdErr=float(self.se[k]),
                             CI_low=float(self.ci[k, 0]), CI_high=float(self.ci[k, 1]),
                             Status=status, Unit=r["Unit"]))
        return rows

    def peak_table(self, *, kinds=("peak",), oversample: float = 8) -> list[dict]:
        """Physical descriptors of every peak term, measured off its curve.

        Centre, height, FWHM and integrated area mean the same thing for every
        lineshape. Where a parameter carries the centre directly (xc, w0, x0)
        its value and standard error are reported instead.
        """
        M = self.model
        kinds = (kinds,) if isinstance(kinds, str) else tuple(kinds)
        idx = [k for k, t in enumerate(M.terms) if t.comp.kind in kinds]
        if not idx:
            return []
        xf = self._fine_grid(oversample)
        Yt = M.eval_terms(self.p, xf)
        total = mlab.vmax(np.sum(np.abs(Yt), axis=1))[0]
        names = self.param_names
        off = np.concatenate([[0], np.cumsum([t.p0.size for t in M.terms])]).astype(int)
        rows = []
        for k in idx:
            t = M.terms[k]
            yk = Yt[:, k]
            ctr, hgt, fw = shape_stats(xf, yk)
            ar = trapz(xf, yk)
            frac = mlab.vmax(np.abs(yk))[0] / total if total > 0 else math.nan
            e4 = self._term_errors(M, k, np.arange(off[k], off[k + 1]), xf,
                                   np.array([ctr, hgt, fw, ar]))
            cerr = e4[0]
            for cand in ("xc", "w0", "x0", "centre", "center"):
                full = f"{t.label}.{cand}"
                if full in names:
                    hit = names.index(full)
                    ctr = float(self.p[hit])
                    cerr = float(self.se[hit])
                    break
            rows.append(dict(Term=t.label, Component=t.comp.name, Centre=ctr, Centre_err=cerr,
                             Height=hgt, Height_err=e4[1], FWHM=fw, FWHM_err=e4[2],
                             Area=ar, Area_err=e4[3], Fraction=frac))
        # sortrows by Centre: stable, NaN last
        rows.sort(key=lambda r: (math.isnan(r["Centre"]), r["Centre"] if not math.isnan(r["Centre"]) else 0))
        return rows

    def gof_row(self) -> dict:
        """Goodness of fit as one row, for stacking a series."""
        g = self.gof
        return dict(Name=self.name, R2=g["R2"], adjR2=g["adjR2"], RMSE=g["RMSE"],
                    chi2red=g["chi2red"], AIC=g["AIC"], BIC=g["BIC"], nFree=g["nFree"],
                    dof=g["dof"], Converged=self.converged, ExitFlag=self.exit_flag,
                    Seconds=self.elapsed)

    def __repr__(self) -> str:
        if self.model is None:
            return "Result (empty)"
        s = "Result" + (f" '{self.name}'" if self.name else "")
        s += (f"\n    {self.solver}, {self.model.n_terms} terms, {self.gof['nFree']} free "
              f"parameters, {self.n_points} points [{self.range[0]:.5g} {self.range[1]:.5g}]")
        s += (f"\n    R2 = {self.gof['R2']:.6f}   adjR2 = {self.gof['adjR2']:.6f}   "
              f"RMSE = {self.gof['RMSE']:.5g}   chi2red = {self.gof['chi2red']:.5g}")
        if not self.converged:
            s += f"\n    NOT CONVERGED (exitflag {self.exit_flag:g}): {self.message}"
        if self.at_bound.any():
            nb = [n for n, b in zip(self.param_names, self.at_bound) if b]
            s += f"\n    {len(nb)} parameter(s) at a bound: {', '.join(nb)}"
        return s

    #, private ------------------------------------------------------------------
    def _term_errors(self, M: Model, k: int, cols: np.ndarray, xf, f0) -> np.ndarray:
        """Errors on [centre height fwhm area] of term K."""
        e = np.full(4, np.nan)
        if self.cov.size == 0 or self.p.size == 0 or cols.size == 0:
            return e
        p = self.p
        free = self.free if self.free.size == p.size else np.ones(p.size, bool)
        comp = M.terms[k].comp
        pk = p[cols]
        G = np.zeros((cols.size, 4))
        for ii in range(cols.size):
            if not free[cols[ii]]:
                continue
            h = 1e-6 * max(abs(pk[ii]), 1)
            up = pk.copy()
            dn = pk.copy()
            up[ii] = pk[ii] + h
            dn[ii] = pk[ii] - h
            try:
                G[ii, :] = (all_stats(xf, comp.eval(up, xf)) - all_stats(xf, comp.eval(dn, xf))) / (2 * h)
            except Exception:  # noqa: BLE001
                G[ii, :] = np.nan
        C = self.cov[np.ix_(cols, cols)]
        for s in range(4):
            g = G[:, s]
            if not np.isfinite(f0[s]) or not np.all(np.isfinite(g)):
                continue
            v = g @ C @ g
            if v >= 0:
                e[s] = math.sqrt(v)
        return e

    def _fine_grid(self, factor: float) -> np.ndarray:
        if self.x.size < 2:
            return self.x.copy()
        n = max(self.x.size * max(1, int(mlab.mround(factor))), 200)
        return np.linspace(mlab.vmin(self.x)[0], mlab.vmax(self.x)[0], n)


def all_stats(x, y) -> np.ndarray:
    """[centre height fwhm area] of one curve."""
    y = np.asarray(y, dtype=float).ravel()
    c, h, f = shape_stats(x, y)
    return np.array([c, h, f, trapz(x, y)])


def shape_stats(x, y):
    """Centre, height and FWHM measured off a curve, for any lineshape."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    k = mlab.argmax(np.abs(y))
    hgt = float(y[k])
    ctr = float(x[k])
    # Parabolic refinement of the extremum, so the centre is not quantised.
    if 0 < k < n - 1:
        d1, d2, d3 = y[k - 1], y[k], y[k + 1]
        den = d1 - 2 * d2 + d3
        if den != 0:
            shift = 0.5 * (d1 - d3) / den
            if abs(shift) <= 1:
                ctr = float(x[k] + shift * (x[k + 1] - x[k - 1]) / 2)
    half = hgt / 2
    fw = math.nan
    above = y >= half if hgt >= 0 else y <= half
    if not above[k]:
        return ctr, hgt, fw
    left = np.flatnonzero(~above[:k + 1])
    iL = 0 if left.size == 0 else left[-1] + 1
    right = np.flatnonzero(~above[k:])
    iR = n - 1 if right.size == 0 else k + right[0] - 1
    if iL == 0 or iR == n - 1:
        return ctr, hgt, fw  # clipped: not a real width
    xl = _crossing(x[iL - 1], y[iL - 1], x[iL], y[iL], half)
    xr = _crossing(x[iR], y[iR], x[iR + 1], y[iR + 1], half)
    return ctr, hgt, float(xr - xl)


def _crossing(x1, y1, x2, y2, level):
    if y2 == y1:
        return x1
    return x1 + (level - y1) * (x2 - x1) / (y2 - y1)
