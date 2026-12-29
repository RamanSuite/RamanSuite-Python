"""The Spectral weight and Your analysis tabs of the Physics stage
(PhysicsStage.buildWeight / buildAnalysis and what they call).

Spectral weight: any number of regions, each integrated over every spectrum
(as it is, or less the spectrum at a reference), and each fitted with any
trend model; every region saved in a folder of its own.

Your analysis: any column against any column of the data the analysis made
-- the peak parameters, the spectral weight, the fit quality, the variables,
a bulk measurement, with new columns written as formulas (ratio = Area ./
Height), and any trend model fitted to it.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

from ramansuite import peaks as peaks_mod
from ramansuite import physics
from ramansuite.model import compile_expression, library, symbols_in
from ramansuite.spectrum import interp1
from ramansuite.util import mlab
from ramansuite.util import variables as V

from . import widgets as W

DATASETS = [("Peak parameters (one row per peak per spectrum)", "peaks"), ("Spectral weight (every region)", "weight"),
            ("Fit quality (per spectrum)", "quality"), ("Variables of each spectrum", "variables"),
            ("File loaded for comparison", "external")]


def difference_set(S, var: str, ref: float):
    """Each spectrum less the one measured nearest REF (in VAR):
    I(w, T) - I(w, T_ref), on each spectrum's own wavenumbers."""
    if var not in S.vars or not np.any(np.isfinite(S.meta[var].to_numpy(float))):
        raise ValueError(f"The spectra carry no {var} to find the reference by.")
    v = S.meta[var].to_numpy(float)
    k0 = int(np.nanargmin(np.abs(v - ref)))
    r = S.get(k0)
    return S.apply(lambda s: s.with_(y=s.y - interp1(r.x, r.y, s.x)), label="minusReference",
                   takes_index=False)


def add_derived(T: pd.DataFrame, ex: str) -> pd.DataFrame:
    """"name = expression" over the table's columns, element by element
    (MATLAB's syntax: .* ./ .^ and the usual functions)."""
    m = re.match(r"^\s*([A-Za-z]\w*)\s*=\s*(.+)$", ex)
    if not m:
        raise ValueError("Write it as  name = expression,  e.g.  ratio = Area ./ Height")
    name, body = m.group(1), m.group(2)
    used = [c for c in symbols_in(body) if c in T.columns]
    missing = [c for c in symbols_in(body) if c not in T.columns]
    if missing:
        raise ValueError(f"No column called {', '.join(missing)}. The table has: "
                         f"{', '.join(map(str, T.columns))}.")
    f = compile_expression(body, used)
    cols = [T[c].to_numpy(float) for c in used]
    out = np.array([float(np.real(f(np.array([c[i] for c in cols]), 0.0))) for i in range(len(T))])
    T = T.copy()
    T[name] = out
    return T


def _numeric(T, c) -> bool:
    return pd.api.types.is_numeric_dtype(T[c]) and not pd.api.types.is_bool_dtype(T[c])


# =========================================================================================
class WeightTab(QWidget):
    def __init__(self, stage):
        super().__init__()
        self.st = stage
        self.s = stage.s
        self.regions: list[dict] = []
        g = W.grid(self)
        ctrl = stage.ctrl
        g.addWidget(W.label("Spectra"), 0, 0)
        self.src = ctrl("phWeightSrc", W.combo(["(no data)"], data=[""],
                                               tip="Which spectra are integrated. Bose-corrected is "
                                                   "usually what you want when comparing temperatures."))
        g.addWidget(self.src, 0, 1, 1, 2)
        g.addWidget(W.button("Folder...", self.pick_folder, tip="Integrate the spectra of any folder instead"), 0, 3)
        g.addWidget(W.label("Against"), 1, 0)
        self.var = ctrl("swVar", W.combo(["Temperature (K)"], data=["Temperature"]))
        self.var.activated.connect(lambda *_: self.on_var())
        self.folder_name = ""
        g.addWidget(self.var, 1, 1, 1, 3)
        g.addWidget(W.label("Regions", bold=True), 2, 0)
        h = W.hbox()
        h.addWidget(W.label("area by trapezoidal integration", muted=True), 1)
        h.addWidget(W.button("Add", self.add_region))
        h.addWidget(W.button("Remove", self.remove_region))
        g.addLayout(h, 2, 1, 1, 3)
        self.table = W.Table(pd.DataFrame(dict(Use=[True], Name=["band 1"], From=[0.0], To=[0.0],
                                               Baseline=["linear"])),
                             editable=["Use", "Name", "From", "To", "Baseline"], min_rows=3, max_rows=8)
        self.table.setToolTip("One row per region, in cm⁻¹. Baseline: what is subtracted under the band "
                              "before integrating.")
        g.addWidget(self.table, 3, 0, 1, 4)
        g.addWidget(W.label("Point error"), 4, 0)
        self.rel_err = ctrl("phRelErr", W.spin(0.01, 0, 1, step=0.005, decimals=4, buttons=False,
                                               tip="Fractional intensity error assumed per point (0.01 = 1%)"))
        g.addWidget(self.rel_err, 4, 1)
        g.addWidget(W.label("reference"), 4, 2)
        self.ref = ctrl("phRefT", W.spin(0, -1e6, 1e6, decimals=2, buttons=False,
                                         tip="The value of the variable (e.g. 300 for 300 K) whose "
                                             "spectrum or area is the reference; 0 for none"))
        g.addWidget(self.ref, 4, 3)
        g.addWidget(W.label("Integrate"), 5, 0)
        self.mode = ctrl("swMode", W.combo(["each spectrum as it is",
                                            "each spectrum − the spectrum at the reference"],
                                           data=["plain", "difference"],
                                           tip="Difference: I(ω, T) − I(ω, T_ref) is integrated, so the area is "
                                               "the weight gained or lost relative to the reference"))
        g.addWidget(self.mode, 5, 1, 1, 3)
        g.addWidget(W.label("Fit"), 6, 0)
        self.qty = ctrl("swQty", W.combo(["Area", "|A − A(ref)|", "Change from ref. (%)"],
                                         data=["Area", "Delta", "RelPct"],
                                         tip="What is fitted and plotted. The last two need a ref. value."))
        g.addWidget(self.qty, 6, 1)
        self.norm = ctrl("swNorm", W.check("plot each ÷ its max", False, self.plot,
                                           tip="Display only: puts regions of different size on one scale"))
        g.addWidget(self.norm, 6, 2, 1, 2)
        g.addWidget(W.button("Integrate", self.integrate, primary=True), 7, 0, 1, 4)
        g.addWidget(W.label("Model"), 8, 0)
        self.model = ctrl("swModel", W.combo(sorted(library(kind="trend")), "powerLawT"))
        g.addWidget(self.model, 8, 1, 1, 2)
        g.addWidget(W.button("New model...", self.st.new_trend), 8, 3)
        g.addWidget(W.label("Fit over"), 9, 0)
        self.lo = ctrl("swLo", W.spin(0, -1e6, 1e6, decimals=2, buttons=False))
        self.hi = ctrl("swHi", W.spin(0, -1e6, 1e6, decimals=2, buttons=False))
        g.addWidget(self.lo, 9, 1)
        g.addWidget(W.label("to"), 9, 2)
        g.addWidget(self.hi, 9, 3)
        h = W.hbox()
        h.addWidget(W.button("Fit every region", self.fit_regions, primary=True))
        h.addWidget(W.button("Save every region", lambda: self.save(True),
                             tip="Areas, fits and curves of every region into 04 Physics/spectral "
                                 "weight, a folder per region"))
        g.addLayout(h, 10, 0, 1, 4)
        g.setRowStretch(11, 1)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        # ColumnWidth {100, '1x', 80, '1x'}
        g.setColumnMinimumWidth(0, 100)
        g.setColumnMinimumWidth(2, 80)
        self.folder_set = None

    #, what is integrated ----------------------------------------------------------------
    def refresh_sources(self) -> None:
        from .session import label_for
        keys = self.s.sources.keys()
        labs = [label_for(k) for k in keys]
        if self.folder_set is not None:
            keys, labs = keys + ["folder"], labs + [f"Folder: {self.folder_name}"]
        W.set_items(self.src, labs or ["(no data)"], keys or [""])
        if self.src.currentData() in ("", None) and keys:
            W.set_combo(self.src, self.s.sources.default() or keys[0])
        self.refresh_vars()

    def refresh_vars(self) -> None:
        """The against list for the spectral weight: every variable, those
        the spectra have no values for marked "(not set)", and your own
        (refreshWeightVars)."""
        S = self.weight_set()
        xs = [d["Var"] for d in V.known()] + [str(c.get("Var")) for c in (self.s.custom_vars or [])]
        have = []
        for x in xs:
            ok = False
            if S is not None and not S.meta.empty and x in S.meta.columns and _numeric(S.meta, x):
                ok = bool(np.any(np.isfinite(S.meta[x].to_numpy(float))))
            have.append(ok)
        labels = [V.label(x, self.s.custom_vars) + ("" if h else " (not set)") for x, h in zip(xs, have)]
        old = self.var.currentData()
        self.var.blockSignals(True)
        W.set_items(self.var, labels + ["Your own variable..."], xs + ["__new__"], keep=False)
        if old in xs and have[xs.index(old)]:
            W.set_combo(self.var, old)
        elif any(have):
            W.set_combo(self.var, xs[have.index(True)])
        self.var.blockSignals(False)
        self._var_prev = self.var.currentData()

    def on_var(self) -> None:
        """A variable with no values (or your own): asked for, in "What was
        varied", then chosen (onWeightVar, afterWeightVar)."""
        v = self.var.currentData()
        S = self.weight_set()
        if v != "__new__" and S is not None and v in S.meta.columns and _numeric(S.meta, v)                 and np.any(np.isfinite(S.meta[v].to_numpy(float))):
            self._var_prev = v
            return
        self.var.blockSignals(True)
        W.set_combo(self.var, getattr(self, "_var_prev", "Temperature"))
        self.var.blockSignals(False)
        var = self.st.app.define_variable("" if v == "__new__" else v)
        self.refresh_vars()
        if var:
            W.set_combo(self.var, var)

    def weight_set(self):
        """The spectra the areas are measured on, with every variable's values
        attached (weightSet)."""
        k = self.src.currentData()
        if k == "folder":
            S = self.folder_set
        else:
            S = self.s.sources.get(k) if k else None
        if S is None:
            S = self.s.working or self.s.raw
        vv = getattr(self.s, "var_values", None)
        if S is not None and not S.meta.empty and vv is not None and not vv.empty:
            S = S.copy() if hasattr(S, "copy") else S
            try:
                S.meta = V.attach(S.meta, vv)
            except Exception:  # noqa: BLE001
                pass
        return S

    def pick_folder(self, f: str = "") -> None:
        """The spectra of any folder, integrated instead (pickWeightFolder)."""
        if not f:
            f = QFileDialog.getExistingDirectory(self, "A folder of spectra to integrate")
            if not f:
                return
        from ramansuite.io import scan_folder
        try:
            S, _ = scan_folder(f, rules=self.s.rules)
            if "Temperature" in S.vars:
                S = S.sort_by("Temperature")
        except Exception as e:  # noqa: BLE001
            self.st.alert(str(e), "Could not read that folder")
            return
        self.folder_set = S
        self.folder_name = Path(f).name
        self.refresh_sources()
        W.set_combo(self.src, "folder")
        self.refresh_vars()
        self.s.say("%d spectra read from %s for the spectral weight.", S.n_spectra, f)

    def add_region(self, name: str = "", lo: float = math.nan, hi: float = math.nan,
                   baseline: str = "linear") -> None:
        D = self.table.df
        n = len(D) + 1
        if math.isnan(lo):
            lo = float(D["To"].iloc[-1]) if len(D) else 0.0
            hi = lo + (max(float(D["To"].iloc[-1] - D["From"].iloc[-1]), 20) if len(D) else 20)
        D = pd.concat([D, pd.DataFrame([dict(Use=True, Name=name or f"band {n}", From=float(lo),
                                             To=float(hi), Baseline=baseline)])], ignore_index=True)
        self.table.set_frame(D, editable=list(D.columns))

    def remove_region(self) -> None:
        rows = self.table.selected_rows() or [len(self.table.df) - 1]
        D = self.table.df.drop(index=rows).reset_index(drop=True)
        self.table.set_frame(D, editable=list(D.columns))

    def integrate(self):
        S = self.weight_set()
        if S is None:
            self.st.alert("Load and correct some data first.", "No data")
            return None
        T = self.table.df
        T = T[T["Use"].astype(bool)]
        if T.empty:
            self.st.alert("Add a region and tick Use.", "No region")
            return None
        bad = T["To"].astype(float) <= T["From"].astype(float)
        if bad.any():
            self.st.alert(f"Region '{T['Name'][bad].iloc[0]}' has To <= From.", "Region")
            return None
        var = self.var.currentData() or "Temperature"
        ref = self.ref.value() or math.nan
        if self.mode.currentData() == "difference":
            if math.isnan(ref):
                self.st.alert("Type the reference value (e.g. 300 for 300 K): its spectrum is what "
                              "every other is compared with.", "No reference")
                return None
            try:
                S = difference_set(S, var, ref)
            except Exception as e:  # noqa: BLE001
                self.st.alert(str(e), "Difference")
                return None
            ref = math.nan
        R = []
        try:
            for _, r in T.iterrows():
                Wt = physics.spectral_weight(S, region=(float(r["From"]), float(r["To"])),
                                             baseline=str(r["Baseline"]), rel_error=self.rel_err.value(),
                                             reference=ref, var=var)
                R.append(dict(Name=str(r["Name"]), Lo=float(r["From"]), Hi=float(r["To"]),
                              Baseline=str(r["Baseline"]), W=Wt, Fit=None))
        except Exception as e:  # noqa: BLE001
            self.st.alert(str(e), "Spectral weight failed")
            return None
        self.regions = R
        self.s.weight = R[0]["W"]
        self.st.weight = R[0]["W"]
        self.plot()
        self.report()
        if self.s.auto_save:
            self.save(False)
        return R

    def fit_regions(self):
        if not self.regions:
            self.integrate()
        if not self.regions:
            return None
        q = self.qty.currentData()
        var = self.var.currentData() or "Temperature"
        rng = (self.lo.value(), self.hi.value())
        rng = rng if rng[1] > rng[0] else (-math.inf, math.inf)
        d = V.find(var, self.s.custom_vars)
        fails = []
        for g in self.regions:
            Wt = g["W"]
            if q not in Wt.columns:
                self.st.alert("Set a ref. value and press Integrate to fit a change from it.", "No reference")
                return None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    g["Fit"], _ = physics.trend_fit(
                        Wt[var].to_numpy(float), Wt[q].to_numpy(float), "", component=self.model.currentText(),
                        errors=Wt[q + "_err"].to_numpy(float), range=rng, label=g["Name"],
                        x_name=V.label(var, self.s.custom_vars), y_name=_weight_label(q),
                        x_unit=d["Unit"] if d else "")
            except Exception as e:  # noqa: BLE001
                g["Fit"] = None
                fails.append(f"{g['Name']}: {e}")
        fits = [g["Fit"] for g in self.regions if g["Fit"] is not None]
        if fits:
            self.s.physics = fits[0]
            self.s.physics_source = dict(term="", quantity=q, model=self.model.currentText())
        self.plot()
        self.st.fits, self.st.names = fits, [g["Name"] for g in self.regions if g["Fit"] is not None]
        self.st.report(fits, self.st.names, ("Not fitted: " + "; ".join(fails)) if fails else "", tab="weight")
        if self.s.auto_save:
            self.save(False)
        return fits

    def table_all(self) -> pd.DataFrame:
        """Every region side by side: the variable, then each region's columns."""
        if not self.regions:
            return pd.DataFrame()
        var = self.var.currentData() or "Temperature"
        W0 = self.regions[0]["W"]
        T = W0[[c for c in ("Index", "Name", var) if c in W0.columns]].copy()
        for g in self.regions:
            p = mlab.make_valid_name(g["Name"])
            for c in g["W"].columns:
                if c in ("Area", "Area_err", "Delta", "Delta_err", "RelPct", "RelPct_err"):
                    T[f"{p}_{c}"] = g["W"][c].to_numpy()
        return T

    def plot(self) -> None:
        p = self.st.plot
        p.clear_all()
        if not self.regions:
            return
        var = self.var.currentData() or "Temperature"
        q = self.qty.currentData()
        cols = W.line_colours_matlab(len(self.regions))          # lines(n)
        for c, g in zip(cols, self.regions):
            Wt = g["W"]
            qq = q if q in Wt.columns else "Area"
            x, y = Wt[var].to_numpy(float), Wt[qq].to_numpy(float)
            e = Wt[qq + "_err"].to_numpy(float)
            sc = 1.0
            if self.norm.isChecked() and np.any(np.isfinite(y)):
                sc = 1 / np.nanmax(np.abs(y))
            p.line(x, y * sc, colour=c, width=1.0, symbol="o", symbol_size=6, name=g["Name"])
            p.errorbars(x, y * sc, e * sc, colour=c)
            if g["Fit"] is not None:
                xi = np.linspace(np.nanmin(x), np.nanmax(x), 300)
                p.line(xi, g["Fit"].eval(xi) * sc, colour=c, width=1.8, decimated=False)
        p.labels(V.label(var, self.s.custom_vars), _weight_label(q))
        p.nice_range()                 # MATLAB's automatic limits, error bars and all

    def source_label(self) -> str:
        k = self.src.currentData() or ""
        if k == "__folder__":
            return "folder " + str(getattr(self, "folder_name", ""))
        return self.s.sources.label_of(k) if k else self.src.currentText()

    def report(self) -> None:
        """The regions, their windows and their areas (PhysicsStage.reportWeight)."""
        from .stages.physics import _num
        rows = ""
        for g in self.regions:
            A = g["W"]["Area"].to_numpy(float)
            rows += (f"<tr><td>{g['Name']}</td><td class=v>{g['Lo']:g} to {g['Hi']:g}</td>"
                     f"<td class=u>cm⁻¹</td><td>{g['Baseline']}</td>"
                     f"<td class=v>{_num(np.nanmin(A))} to {_num(np.nanmax(A))}</td></tr>")
        how = "the spectra"
        if self.mode.currentData() == "difference":
            how = f"spectrum − spectrum at {self.ref.value():g}"
        html = ("<div class=wide><div class=h>Spectral weight</div>"
                f"<p class=muted>Trapezoidal integration of {how}, on {self.source_label()}.</p>"
                "<table><tr class=th><td>Region</td><td>window</td><td></td><td>baseline</td>"
                f"<td>area, min to max</td></tr>{rows}</table><p class=muted>Choose a model and press "
                "<b>Fit every region</b>.</p></div>")
        self.st.set_report("weight", html, f"Spectral weight of {len(self.regions)} regions")
        self.s.say("Spectral weight of %d region(s) computed.", len(self.regions))

    def save(self, loud: bool):
        P = self.s.project
        if P is None:
            if loud:
                self.st.alert("File > New project chooses where it is saved.", "No project")
            return None
        if not self.regions:
            return None
        from ramansuite.project import safe_name
        var = self.var.currentData() or "Temperature"
        for g in self.regions:
            sub = safe_name(g["Name"])
            P.save_table(g["W"], "physics.weight", f"{g['Name']} spectral weight", sub=sub)
            st = dict(Region=[g["Lo"], g["Hi"]], Baseline=g["Baseline"], MeasuredOn=self.src.currentText(),
                      RelError=self.rel_err.value(), Against=var)
            if g["Fit"] is not None:
                R = g["Fit"]
                P.save_table(pd.DataFrame(R.param_table()), "physics.weight", f"{g['Name']} fit parameters",
                             sub=sub)
                x = g["W"][var].to_numpy(float)
                xx = np.linspace(np.nanmin(x), np.nanmax(x), 300)
                P.save_table(pd.DataFrame(dict(x=xx, fit=R.eval(xx))), "physics.weight",
                             f"{g['Name']} fit curve", sub=sub)
                st.update(Model=self.model.currentText(), Fitted=self.qty.currentData(), R2=R.gof["R2"])
            P.save_settings("physics.weight", st, sub=sub)
        P.save_table(self.table_all(), "physics.weight", "all regions")
        self.s.wrote(P.folder("physics.weight"), "Spectral weight of %d region(s) saved.", len(self.regions))
        return P.folder("physics.weight")


def _weight_label(q: str) -> str:
    return {"Area": "Integrated area (arb. units)", "Delta": "|A − A(ref)| (arb. units)",
            "RelPct": "Change from the reference (%)"}.get(q, q)


# =========================================================================================
class AnalysisTab(QWidget):
    def __init__(self, stage):
        super().__init__()
        self.st = stage
        self.s = stage.s
        self.derived: dict[str, list[str]] = {}
        self.fit = None
        ctrl = stage.ctrl
        g = W.grid(self)
        g.addWidget(W.label("Data"), 0, 0)
        self.set = ctrl("anSet", W.combo([a for a, _ in DATASETS], data=[b for _, b in DATASETS],
                                         fn=self.refresh))
        g.addWidget(self.set, 0, 1, 1, 2)
        g.addWidget(W.button("Variables...", self.show_variables,
                             tip="What the fits give, by name (p1.Centre, ...), as columns over the "
                                 "series"), 0, 3)
        g.addWidget(W.label("Peak"), 1, 0)
        self.term = ctrl("anTerm", W.combo(["(all)"], data=["(all)"], fn=self.plot_data,
                                           tip="Peak parameters only: which peak's rows"))
        g.addWidget(self.term, 1, 1)
        g.addWidget(W.label("relative to"), 1, 2)
        self.rel = ctrl("anRel", W.combo(["nothing"], data=["none"], fn=self.plot_data,
                                         tip="Divide y by the same quantity of the strongest peak in "
                                             "each spectrum, or of a chosen peak"))
        g.addWidget(self.rel, 1, 3)
        g.addWidget(W.label("x"), 2, 0)
        self.x = ctrl("anX", W.combo(["-"], fn=self.plot_data))
        g.addWidget(self.x, 2, 1)
        g.addWidget(W.label("y"), 2, 2)
        self.y = ctrl("anY", W.combo(["-"], fn=self.on_y))
        g.addWidget(self.y, 2, 3)
        g.addWidget(W.label("error bars"), 3, 0)
        self.e = ctrl("anE", W.combo(["(none)"], fn=self.plot_data))
        g.addWidget(self.e, 3, 1, 1, 3)
        g.addWidget(W.label("New column"), 4, 0)
        self.expr = ctrl("anExpr", W.line_edit(placeholder="ratio = Area ./ Height",
                                               tip="name = any expression of the columns, element by "
                                                   "element (.* ./ .^), e.g.  shift = Centre - 690"))
        g.addWidget(self.expr, 4, 1, 1, 2)
        g.addWidget(W.button("Add", self.add_column), 4, 3)
        g.addWidget(W.label("Model"), 5, 0)
        self.model = ctrl("phTrend", W.combo(sorted(library(kind="trend")),
                                             tip="Any model: Klemens, Landau, power law, ... or yours"))
        g.addWidget(self.model, 5, 1, 1, 2)
        g.addWidget(W.button("New model...", self.st.new_trend), 5, 3)
        g.addWidget(W.label("Fit over"), 6, 0)
        self.lo = ctrl("anLo", W.spin(0, -1e9, 1e9, decimals=2, buttons=False))
        self.hi = ctrl("anHi", W.spin(0, -1e9, 1e9, decimals=2, buttons=False))
        g.addWidget(self.lo, 6, 1)
        g.addWidget(W.label("to"), 6, 2)
        g.addWidget(self.hi, 6, 3)
        h = W.hbox()
        h.addWidget(W.button("Plot", self.plot_data))
        h.addWidget(W.button("Fit", self.fit_it, primary=True))
        h.addWidget(W.button("Save", lambda: self.save(True), tip="Into 04 Physics/your analysis"))
        g.addLayout(h, 7, 0, 1, 4)
        g.setRowStretch(8, 1)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)

    #, the data ---------------------------------------------------------------------------
    def table(self, which: str = "") -> pd.DataFrame:
        which = which or self.set.currentData()
        T = pd.DataFrame()
        try:
            if which == "peaks" and self.s.tracks is not None:
                T = self.clean_peaks(self.s.tracks.data)
            elif which == "weight":
                T = self.st.weight_tab.table_all()
            elif which == "quality":
                F = self.s.final_fits or self.s.fits
                if F is not None:
                    T = F.gof_table()
            elif which == "variables":
                S = self.s.working or self.s.raw
                if S is not None:
                    T = S.meta.copy()
            elif which == "external" and self.s.external is not None:
                T = self.s.external.copy()
        except Exception:  # noqa: BLE001
            T = pd.DataFrame()
        if T.empty:
            return T
        if not self.s.var_values.empty and "Name" in T.columns:
            T = V.attach(T, self.s.var_values)
        for ex in self.derived.get(which, []):
            try:
                T = add_derived(T, ex)
            except Exception:  # noqa: BLE001
                pass
        return T

    def clean_peaks(self, T: pd.DataFrame) -> pd.DataFrame:
        drop = {"Fraction", "R2", "Converged", "AtBound", "Fitted", "Flag", "Reason", "Source",
                "Component"}
        return T[[c for c in T.columns if c not in drop]].copy()

    def refresh(self) -> None:
        T = self.table()
        if T.empty:
            W.set_items(self.x, ["-"])
            W.set_items(self.y, ["-"])
            W.set_items(self.e, ["(none)"])
            W.set_items(self.term, ["(all)"], ["(all)"])
            return
        num = [c for c in T.columns if _numeric(T, c) and not str(c).endswith("_err")]
        W.set_items(self.x, num)
        xv = next((c for c in ("Temperature", self.s.tracks.var if self.s.tracks is not None else "")
                   if c in num), None)
        if xv:
            W.set_combo(self.x, xv)
        W.set_items(self.y, num)
        yv = next((c for c in ("Centre", "Area") if c in num), None)
        if yv:
            W.set_combo(self.y, yv)
        W.set_items(self.e, ["(none)"] + [c for c in T.columns if str(c).endswith("_err")])
        if "Term" in T.columns:
            t = list(dict.fromkeys(T["Term"].astype(str)))
            W.set_items(self.term, ["(all)"] + [self.s.peak_name(x) for x in t], ["(all)"] + t)
            if t:
                W.set_combo(self.term, t[0])
            W.set_items(self.rel, ["nothing", "strongest peak"] + [f"peak {self.s.peak_name(x)}" for x in t],
                        ["none", "strongest"] + t)
        else:
            W.set_items(self.term, ["(all)"], ["(all)"])
            W.set_items(self.rel, ["nothing"], ["none"])
        self.term.setEnabled("Term" in T.columns)
        self.rel.setEnabled("Term" in T.columns)
        self.on_y()

    def on_y(self) -> None:
        want = (self.y.currentText() or "") + "_err"
        if self.e.findText(want) >= 0:
            self.e.setCurrentText(want)
        else:
            self.e.setCurrentText("(none)")
        self.plot_data()

    def xy(self):
        T = self.table()
        xn, yn = self.x.currentText(), self.y.currentText()
        if T.empty or xn not in T.columns or yn not in T.columns:
            return None
        ref = self.rel.currentData() if self.rel.isEnabled() else "none"
        rel_e = None
        if ref and ref != "none" and {"Term", "Index"} <= set(T.columns):
            v, rel_e = peaks_mod.relative_to(T, yn, ref)
            T = T.copy()
            T[yn] = v
        if "Term" in T.columns and self.term.currentData() not in ("(all)", None):
            keep = T["Term"].astype(str).to_numpy() == self.term.currentData()
            T = T[keep]
            if rel_e is not None:
                rel_e = rel_e[keep]
        x, y = T[xn].to_numpy(float), T[yn].to_numpy(float)
        en = self.e.currentText()
        if rel_e is not None:
            e = rel_e
        elif en != "(none)" and en in T.columns:
            e = T[en].to_numpy(float)
        else:
            e = np.full(y.shape, np.nan)
        o = np.argsort(x, kind="stable")
        return x[o], y[o], e[o], xn, yn

    def plot_data(self, R=None) -> None:
        p = self.st.plot
        r = self.xy()
        p.clear_all()
        if r is None:
            p.setTitle("Pick x and y")
            return
        x, y, e, xn, yn = r
        p.line(x, y, colour=(38, 38, 46), width=0, symbol="o", symbol_size=6, name=yn)
        if np.any(np.isfinite(e)):
            p.errorbars(x, y, e, colour=(38, 38, 46))
        if R is not None:
            xi = np.linspace(np.nanmin(x), np.nanmax(x), 400)
            p.line(xi, R.eval(xi), colour=(217, 51, 51), width=1.8, name=R.name, decimated=False)
        p.labels(V.label(xn, self.s.custom_vars), yn)
        p.nice_range()                 # MATLAB's automatic limits, error bars and all
        t = self.term.currentData()
        p.setTitle(self.s.peak_name(t) if t not in (None, "(all)") and self.term.isEnabled() else None)
        self.s.physics_data = pd.DataFrame(dict(x=x, y=y, err=e))

    def fit_it(self):
        r = self.xy()
        if r is None:
            self.st.alert("Pick a data set, x and y first.", "No data")
            return None
        x, y, e, xn, yn = r
        c = self.model.currentText()
        if not c or c == "(none)":
            self.st.alert("Pick a model, or press New model... to write one.", "No model")
            return None
        rng = (self.lo.value(), self.hi.value())
        rng = rng if rng[1] > rng[0] else (-math.inf, math.inf)
        d = V.find(xn, self.s.custom_vars)
        w = "errors" if np.any(np.isfinite(e) & (e > 0)) else "none"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                R, _ = physics.trend_fit(x, y, "", component=self.model.currentText(), errors=e,
                                         weights=w, range=rng, label=yn, x_name=xn, y_name=yn,
                                         x_unit=d["Unit"] if d else "")
        except Exception as e_:  # noqa: BLE001
            self.st.alert(str(e_), "Fit failed")
            return None
        self.fit = R
        self.s.physics = R
        self.s.physics_source = dict(term="", quantity=yn, model="custom")
        self.plot_data(R)
        self.st.fits, self.st.names = [R], [f"{yn} against {xn} · {self.model.currentText()}"]
        self.st.report([R], self.st.names, tab="analysis")
        if self.s.auto_save:
            self.save(False)
        return R

    def add_column(self, ex: str = ""):
        ex = (ex or self.expr.text()).strip()
        which = self.set.currentData()
        T = self.table()
        if T.empty:
            self.st.alert("This data set is empty.", "No data")
            return None
        try:
            T2 = add_derived(T, ex)
        except Exception as e:  # noqa: BLE001
            self.st.alert(str(e), "Could not make that column")
            return None
        self.derived.setdefault(which, []).append(ex)
        new = [c for c in T2.columns if c not in T.columns]
        self.refresh()
        if new:
            W.set_combo(self.y, new[0])
        self.s.say("New column: %s", ex)
        return T2

    def fitted_variables(self) -> pd.DataFrame:
        """Every fitted quantity of every peak, by name, over the series."""
        T = self.table("peaks")
        if T.empty or "Term" not in T.columns:
            return pd.DataFrame()
        xv = self.s.tracks.var if self.s.tracks is not None else ""
        qty = [c for c in T.columns if _numeric(T, c) and c not in ("Index", xv)]
        rows = []
        for t in dict.fromkeys(T["Term"].astype(str)):
            R = T[T["Term"].astype(str) == t]
            if xv in R.columns:
                R = R.sort_values(xv, kind="mergesort")
            p = mlab.make_valid_name(self.s.peak_name(t))
            for q in qty:
                v = R[q].to_numpy(float)
                rows.append(dict(Variable=f"{p}.{q}", n=v.size,
                                 Range=f"{np.nanmin(v):.4g} … {np.nanmax(v):.4g}" if v.size else "",
                                 Values=", ".join(f"{a:.4g}" for a in v[:3]) + (", …" if v.size > 3 else "")))
        return pd.DataFrame(rows)

    def show_variables(self) -> None:
        V_ = self.fitted_variables()
        if V_.empty:
            self.st.alert("There are no final fits yet: save them in stage 3 (Final save).",
                          "No variables")
            return
        # showVariables: one card of the variables by name, Close at the foot
        # (MATLAB's Send to workspace buttons have no Python counterpart)
        from PySide6.QtWidgets import QDialog
        from . import theme
        d = QDialog(self.st.window())
        d.setWindowTitle("Variables")
        d.setStyleSheet(theme.stylesheet())
        d.resize(780, 560)
        v = W.vbox(d, margins=(10, 10, 10, 10), spacing=8)
        c = W.Card("Fitted variables", fold=False, undock=False)
        t = W.Table(V_, fit_rows=False)
        t.setProperty("html", True)
        t.set_frame(V_)
        t.horizontalHeader().setStretchLastSection(True)
        t.setToolTip("peaks.<peak>.<quantity>: a column vector, one value per spectrum, in the order of "
                     + self.st.track_var())
        W.vbox(c.body).addWidget(t)
        W.TableTools(t, app=self.st.app, card=c, title="Fitted variables", pop_out=True)
        v.addWidget(c, 1)
        b = W.hbox(spacing=8)
        b.addStretch(1)
        k = W.button("Close", d.close)
        k.setFixedSize(90, 34)
        b.addWidget(k)
        v.addLayout(b)
        W.free_window(d)
        d.show()
        self.variables_window = d

    def save(self, loud: bool):
        """The data set's table, and the fit: its parameters, the data it was
        fitted to and its settings, into 04 Physics (saveAnalysis)."""
        P = self.s.project
        if P is None:
            if loud:
                self.st.alert("File > New project first.", "No project")
            return None
        from ramansuite.physics.core import param_struct
        from ramansuite.project import safe_name
        which = self.set.currentData()
        T = self.table(which)
        if T is not None and not T.empty:
            P.save_table(T, "physics.custom", f"{which} table")
        R = self.fit
        if R is not None:
            base = safe_name(R.name)
            P.save_table(pd.DataFrame(R.param_table()), "physics.custom", f"{base} parameters")
            D = getattr(self.s, "physics_data", None)
            if D is not None and not D.empty:
                P.save_table(D, "physics.custom", f"{base} data")
            s = param_struct(R)
            s.update(Model=self.model.currentText(), X=self.x.currentText(), Y=self.y.currentText())
            if which in self.derived:
                s["NewColumns"] = list(self.derived[which])
            P.save_settings("physics.custom", s, name=base + ".json")
        self.s.wrote(P.folder("physics.custom"), "Your analysis saved.")
        return P.folder("physics.custom")
