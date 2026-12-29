"""One fitted peak followed across a series, with its quality flags (Tracks.m).

A flag never removes a point. It marks one, and exclude() is the only thing
that takes it out of a curve.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..model import ModelError
from ..util import mlab
from .flag import flag


@dataclass(eq=False)
class Tracks:
    data: pd.DataFrame = field(default_factory=pd.DataFrame)  # one row per peak per spectrum
    var: str = ""                                             # the series variable
    name: str = ""
    series: Optional[Any] = None                              # the fit Series behind it
    excluded: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    thresholds: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)                 # given peak names, by term label

    #, counts -------------------------------------------------------------------
    @property
    def n_rows(self) -> int:
        return len(self.data)

    @property
    def n_flagged(self) -> int:
        if self.data.empty or "Flag" not in self.data.columns:
            return 0
        return int(np.count_nonzero(self.data["Flag"].to_numpy(bool)))

    @property
    def n_excluded(self) -> int:
        return int(np.count_nonzero(self.excluded))

    @property
    def terms(self) -> list[str]:
        if self.data.empty:
            return []
        return list(dict.fromkeys(self.data["Term"].astype(str)))

    @property
    def quantities(self) -> list[str]:
        """Columns that can be plotted or fitted against var."""
        if self.data.empty:
            return []
        skip = {"Index", "Name", "Term", "Component", "Flag", "Reason", "Fitted", "Converged",
                "AtBound", self.var}
        out = []
        for c in self.data.columns:
            if c in skip or c.endswith("_err"):
                continue
            col = self.data[c]
            if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col) \
                    and np.any(np.isfinite(col.to_numpy(float))):
                out.append(c)
        return out

    # -------------------------------------------------------------------------------
    def get(self, term: str) -> pd.DataFrame:
        k = self.data["Term"].astype(str).to_numpy() == term
        if not k.any():
            raise ModelError("raman:peaks:noSuchTerm",
                             f"No track '{term}'. This set has: {', '.join(self.terms)}.")
        return self.data[k]

    def curve(self, term: str, quantity: str = "Centre", *, drop_flagged: bool = False):
        """(x, y, e, rows): a quantity against the series variable, ready to fit.

        Excluded rows and non-finite values are dropped; flagged rows are kept
        unless DROP_FLAGGED.
        """
        if not self.var:
            raise ModelError("raman:peaks:noVariable",
                             "This set has no numeric series variable to plot against. Set "
                             "var, or add a metadata rule so Temperature (or Position, Time, "
                             "...) is read from the filenames.")
        rows_all = np.flatnonzero(self.data["Term"].astype(str).to_numpy() == term)
        if rows_all.size == 0:
            raise ModelError("raman:peaks:noSuchTerm",
                             f"No track '{term}'. This set has: {', '.join(self.terms)}.")
        if quantity not in self.data.columns:
            raise ModelError("raman:peaks:noSuchQuantity",
                             f"No column '{quantity}'. Available: {', '.join(self.quantities)}.")
        x = self.data[self.var].to_numpy(float)[rows_all]
        y = self.data[quantity].to_numpy(float)[rows_all]
        if quantity + "_err" in self.data.columns:
            e = self.data[quantity + "_err"].to_numpy(float)[rows_all]
        else:
            e = np.full(y.shape, np.nan)
        keep = np.isfinite(x) & np.isfinite(y) & ~self.excluded[rows_all]
        if drop_flagged and "Flag" in self.data.columns:
            keep &= ~self.data["Flag"].to_numpy(bool)[rows_all]
        x, y, e, rows = x[keep], y[keep], e[keep], rows_all[keep]
        o = mlab.sort_index(x)
        return x[o], y[o], e[o], rows[o]

    # -------------------------------------------------------------------------------
    def exclude(self, rows) -> "Tracks":
        """Take rows out of every curve (bool mask or 0-based indices)."""
        ex = self.excluded.copy()
        rows = np.asarray(rows)
        if rows.dtype == bool:
            if rows.size != self.n_rows:
                raise ModelError("raman:peaks:badMask",
                                 f"A logical mask needs {self.n_rows} entries, got {rows.size}.")
            ex |= rows.ravel()
        else:
            ex[rows.astype(int)] = True
        return replace(self, excluded=ex)

    def include(self, rows=None) -> "Tracks":
        """Put excluded rows back (all of them when ROWS is omitted)."""
        ex = self.excluded.copy()
        if rows is None:
            ex[:] = False
        else:
            rows = np.asarray(rows)
            ex[rows.ravel() if rows.dtype == bool else rows.astype(int)] = False
        return replace(self, excluded=ex)

    def reflag(self, *, r2_min=math.nan, jump_factor=math.nan, err_factor=math.nan,
               min_fraction=math.nan) -> "Tracks":
        """Re-run the quality checks, optionally with new thresholds."""
        th = dict(self.thresholds)
        given = dict(R2Min=r2_min, JumpFactor=jump_factor, ErrFactor=err_factor,
                     MinFraction=min_fraction)
        default = dict(R2Min=0.90, JumpFactor=4, ErrFactor=5, MinFraction=0.01)
        for f in default:
            if not math.isnan(given[f]):
                th[f] = given[f]
            elif f not in th:
                th[f] = default[f]
        fl, why = flag(self.data, self.var, r2_min=th["R2Min"], jump_factor=th["JumpFactor"],
                       err_factor=th["ErrFactor"], min_fraction=th["MinFraction"])
        D = self.data.copy()
        D["Flag"] = fl
        D["Reason"] = why
        return replace(self, data=D, thresholds=th)

    def qc(self, *, all: bool = False) -> pd.DataFrame:
        """Just the rows the checks distrust, with the reason."""
        if self.data.empty:
            return pd.DataFrame()
        k = self.data["Flag"].to_numpy(bool) | self.excluded
        if all:
            k = np.ones(self.n_rows, bool)
        want = ["Index", "Name", self.var, "Term", "Centre", "Centre_err", "FWHM", "R2", "Reason"]
        cols = [c for c in dict.fromkeys(want) if c and c in self.data.columns]
        T = self.data.loc[k, cols].copy()
        T["Excluded"] = self.excluded[k]
        return T

    # -------------------------------------------------------------------------------
    def plot(self, term: str = "", quantity: str = "Centre", *, ax=None, show_flagged: bool = True,
             marker: str = "o"):
        """One track against the series variable, with error bars (matplotlib)."""
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        term = term or self.terms[0]
        x, y, e, _ = self.curve(term, quantity)
        if np.any(np.isfinite(e)) and np.any(e > 0):
            h = ax.errorbar(x, y, yerr=e, marker=marker, linestyle="-", linewidth=1.1, capsize=3)
        else:
            h = ax.plot(x, y, marker=marker, linestyle="-", linewidth=1.1)
        if show_flagged:
            k = self.data["Term"].astype(str).to_numpy() == term
            bad = k & (self.data["Flag"].to_numpy(bool) | self.excluded)
            if bad.any():
                ax.plot(self.data[self.var].to_numpy(float)[bad],
                        self.data[quantity].to_numpy(float)[bad], "x", markersize=10,
                        markeredgewidth=1.4, color=(0.85, 0.2, 0.2))
        ax.set_xlabel(self.var)
        ax.set_ylabel(f"{term}  {quantity}")
        ax.grid(True)
        return h

    # -------------------------------------------------------------------------------
    def write(self, folder, *, prefix: str = "", aggregated: bool = True,
              flags: bool = True) -> list[str]:
        """<name>_tracks.csv, <name>_qc.csv and aggregated/<term>.txt per peak."""
        from ..project import write_table
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        pre = prefix or self.name or "tracks"
        pre = re.sub(r"[^\w\-]", "_", pre, flags=re.ASCII)
        files = []
        T = self.data.copy()
        T["Excluded"] = self.excluded
        T.insert(list(T.columns).index("Term") + 1, "Peak", self.name_of(T["Term"]))
        if not flags:
            T = T.drop(columns=[c for c in ("Flag", "Reason") if c in T.columns])
        f = folder / f"{pre}_tracks.csv"
        write_table(T, f)
        files.append(str(f))
        Q = self.qc() if flags else pd.DataFrame()
        if len(Q):
            f = folder / f"{pre}_qc.csv"
            write_table(Q, f)
            files.append(str(f))
        if aggregated:
            agg = folder / "aggregated"
            agg.mkdir(exist_ok=True)
            for t in self.terms:
                files.append(self._write_aggregated_term(agg, t))
        return files

    def name_of(self, terms):
        """The given name of each term label, or the label itself."""
        if isinstance(terms, str):
            return str(self.names.get(terms, terms))
        return [str(self.names.get(str(t), str(t))) for t in terms]

    def __repr__(self) -> str:
        s = "Tracks" + (f" '{self.name}'" if self.name else "")
        s += f"\n    {self.n_rows} rows, {len(self.terms)} track(s): {', '.join(self.terms)}"
        if self.var:
            v = self.data[self.var].to_numpy(float)
            s += f"\n    against {self.var}, {np.nanmin(v):.5g} to {np.nanmax(v):.5g}"
        else:
            s += "\n    no series variable: ordered by index"
        s += (f"\n    {self.n_flagged} row(s) flagged; qc() shows why" if self.n_flagged
              else "\n    nothing flagged")
        if self.n_excluded:
            s += f"\n    {self.n_excluded} row(s) excluded by hand"
        return s

    #, private --------------------------------------------------------------------
    def _write_aggregated_term(self, folder: Path, term: str) -> str:
        T = self.get(term)
        names = self._parameter_names(term)
        f = folder / (mlab.make_valid_name(term) + ".txt")
        nm = self.name_of(term)
        hdr = self.var or "Index"
        cols = [hdr]
        for n in names:
            cols += [n, "+-" + n + "_err"]
        cols += ["FWHM", "+-FWHM_err", "Area", "+-Area_err"]
        with open(f, "w", encoding="utf-8", newline="") as fid:
            fid.write(f"Peak: {nm}  ({term})\n" if nm != term else f"Peak: {term}\n")
            fid.write("\t".join(cols) + "\n")
            xv = T[hdr].to_numpy(float)
            for i in range(len(T)):
                vals = [xv[i]]
                for n in names:
                    vals.append(T[n].to_numpy(float)[i])
                    ec = n + "_err"
                    vals.append(T[ec].to_numpy(float)[i] if ec in T.columns else math.nan)
                vals += [T[c].to_numpy(float)[i] for c in ("FWHM", "FWHM_err", "Area", "Area_err")]
                fid.write("\t".join(mlab.num2fmt("%.8g", v) for v in vals) + "\n")
        return str(f)

    def _parameter_names(self, term: str) -> list[str]:
        if self.series is None or self.series.template is None:
            return []
        M = self.series.template
        if term not in M.labels:
            return []
        t = M.terms[M.labels.index(term)]
        return [v for v in (mlab.make_valid_name(c) for c in t.comp.param_names)
                if v in self.data.columns]
