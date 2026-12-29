"""The fits of a whole SpectrumSet, kept with its metadata (port of Series.m).

    F = fit_set(S, M, range=(150, 400))
    F.gof_table()          # R2 / RMSE / convergence per spectrum
    F.param_table()        # wide: one row per spectrum
    F.peak_table()         # long: one row per peak per spectrum
    F.trend("p1", "Centre")  # centre vs Temperature, with error bars
    F.write("out/")        # the three tables as CSV

A failed spectrum keeps its row, with NaNs and the error message in
gof_table, rather than disappearing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..model import ModelError
from ..util import mlab
from .model import Model
from .result import Result


@dataclass(eq=False)
class Series:
    results: list = field(default_factory=list)   # Result or None per spectrum
    ok: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    errors: list = field(default_factory=list)
    template: Optional[Model] = None
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    name: str = ""
    range: tuple = (-math.inf, math.inf)
    order: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # 0-based
    elapsed: float = math.nan

    @property
    def n_spectra(self) -> int:
        return len(self.results)

    @property
    def n_fitted(self) -> int:
        return int(np.count_nonzero(self.ok))

    @property
    def vars(self) -> list[str]:
        return list(self.meta.columns)

    def get(self, k: int) -> Result:
        """One Result (0-based)."""
        if k < 0 or k >= self.n_spectra:
            raise ModelError("raman:fit:badIndex", f"Index {k} is outside 0..{self.n_spectra - 1}.")
        R = self.results[k]
        if R is None:
            raise ModelError("raman:fit:noResult", f"Spectrum {k} has no fit: {self.errors[k]}")
        return R

    def gof_table(self) -> pd.DataFrame:
        """One row per spectrum: did it fit, and how well."""
        n = self.n_spectra
        cols = {k: np.full(n, np.nan) for k in ("R2", "adjR2", "RMSE", "chi2red", "AIC", "BIC",
                                                 "nFree", "AtBound", "Seconds")}
        conv = np.zeros(n, bool)
        for k, R in enumerate(self.results):
            if R is None:
                continue
            g = R.gof
            for c in ("R2", "adjR2", "RMSE", "chi2red", "AIC", "BIC", "nFree"):
                cols[c][k] = g[c]
            conv[k] = R.converged
            cols["AtBound"][k] = np.count_nonzero(R.at_bound)
            cols["Seconds"][k] = R.elapsed
        T = self._meta_head()
        T["Fitted"] = np.asarray(self.ok, bool)
        T["Converged"] = conv
        for c in ("R2", "adjR2", "RMSE", "chi2red", "AIC", "BIC", "nFree", "AtBound", "Seconds"):
            T[c] = cols[c]
        T["Error"] = list(self.errors)
        return T

    def param_table(self, *, params=()) -> pd.DataFrame:
        """Wide: one row per spectrum, NAME and NAME_err per parameter."""
        names = self.param_names()
        if params:
            names = [n for n in names if n in params]
        n = self.n_spectra
        T = self._meta_head()
        for name in names:
            v = np.full(n, np.nan)
            e = np.full(n, np.nan)
            for k, R in enumerate(self.results):
                if R is None:
                    continue
                pn = R.param_names
                if name not in pn:
                    continue
                j = pn.index(name)
                v[k] = R.p[j]
                e[k] = R.se[j]
            col = mlab.make_valid_name(name)
            T[col] = v
            T[col + "_err"] = e
        return T

    def peak_table(self, *, kinds=("peak",)) -> pd.DataFrame:
        """Long: one row per peak per spectrum, with the metadata."""
        head = self._meta_head()
        rows = []
        for k, R in enumerate(self.results):
            if R is None:
                continue
            P = R.peak_table(kinds=kinds)
            if not P:
                continue
            for r in P:
                rows.append({**head.iloc[k].to_dict(), **r})
        return pd.DataFrame(rows)

    def param_names(self) -> list[str]:
        """Full parameter names, from the first successful fit."""
        for R in self.results:
            if R is not None:
                return R.param_names
        return [] if self.template is None else self.template.param_names

    def trend(self, term: str, quantity: str = "", *, against: str = ""):
        """One fitted quantity across the series: (x, y, err, x_label, y_label).

        QUANTITY is a peak_table column (Centre, Height, FWHM, Area) or
        omitted when TERM is a full parameter name ("p1.xc").
        """
        xvar = against or self._default_var()
        if "." in term:
            T = self.param_table(params=[term])
            col = mlab.make_valid_name(term)
            yv = T[col].to_numpy()
            ev = T[col + "_err"].to_numpy()
            ylab = term
        else:
            P = self.peak_table()
            if P.empty:
                raise ModelError("raman:fit:noPeaks", "No peak rows to plot.")
            k = P["Term"] == term
            if not k.any():
                raise ModelError("raman:fit:noSuchTerm",
                                 f"No term '{term}' in the results. Available: "
                                 f"{', '.join(sorted(P['Term'].unique()))}.")
            quantity = quantity or "Centre"
            T = P[k]
            yv = T[quantity].to_numpy(dtype=float)
            ev = (T[quantity + "_err"].to_numpy(dtype=float) if quantity + "_err" in T.columns
                  else np.full(yv.shape, np.nan))
            ylab = f"{term} {quantity}"
        if not xvar:
            xv = np.arange(1, yv.size + 1, dtype=float)
            xlab = "index"
        else:
            xv = T[xvar].to_numpy(dtype=float)
            xlab = xvar
        good = np.isfinite(xv) & np.isfinite(yv)
        return xv[good], yv[good], ev[good], xlab, ylab

    def write(self, folder, *, prefix: str = "") -> list[str]:
        """Save <name>_gof.csv, _params.csv and _peaks.csv."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        pre = prefix or self.name or "fit"
        pre = re.sub(r"[^\w\-]", "_", pre)
        files = []
        for tag, T in (("gof", self.gof_table()), ("params", self.param_table()),
                       ("peaks", self.peak_table())):
            if T.empty:
                continue
            f = folder / f"{pre}_{tag}.csv"
            T.to_csv(f, index=False)
            files.append(str(f))
        return files

    def __repr__(self) -> str:
        s = "Series" + (f" '{self.name}'" if self.name else "")
        s += f"\n    {self.n_fitted} of {self.n_spectra} spectra fitted"
        if not math.isnan(self.elapsed):
            s += f" in {self.elapsed:.1f} s"
        if self.template is not None:
            s += f"\n    model: {self.template.n_terms} terms ({', '.join(self.template.labels)})"
        bad = [str(k) for k in np.flatnonzero(~np.asarray(self.ok, bool))]
        if bad:
            s += f"\n    failed: {', '.join(bad)}"
        return s

    #, private ------------------------------------------------------------------
    def _meta_head(self) -> pd.DataFrame:
        """The metadata columns that belong on every output table."""
        n = self.n_spectra
        if self.meta.empty or len(self.meta) != n:
            return pd.DataFrame({"Index": np.arange(1, n + 1)})
        T = self.meta[[c for c in self.meta.columns if c != "Source"]].copy().reset_index(drop=True)
        T.insert(0, "Index", np.arange(1, n + 1))
        return T

    def _default_var(self) -> str:
        """The variable a series is most likely a series *in*."""
        if self.meta.empty:
            return ""
        for p in ("Temperature", "Position", "Time", "Pressure", "Field", "Z"):
            if p in self.vars and _numeric(self.meta[p]):
                col = self.meta[p].to_numpy(dtype=float)
                if np.unique(col[np.isfinite(col)]).size > 1:
                    return p
        for c in self.vars:
            if c == "Index":
                continue
            if _numeric(self.meta[c]):
                col = self.meta[c].to_numpy(dtype=float)
                if np.unique(col[np.isfinite(col)]).size > 1:
                    return c
        return ""


def _numeric(col: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
