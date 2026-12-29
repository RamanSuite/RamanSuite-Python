"""Stage 5: the temperature dependence (PhysicsStage.m).

Three analyses as tabs, Klemens (anharmonic decay), Spectral weight
(region integrals and an order-parameter fit), Your analysis (any trend
model against any column), their inputs on the left, the fitted numbers
under them, the plot on the right.
"""

from __future__ import annotations

import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QFrame, QGridLayout, QLabel, QSizePolicy, QSplitter, QWidget

from ramansuite import physics
from ramansuite.model import library
from ramansuite.util import mlab

from .. import theme
from .. import widgets as W
from ..stage import Stage, deferred


class PhysicsStage(Stage):
    key = "physics"
    title = "Physics"

    def build(self) -> None:
        """The Physics workspace (PhysicsStage.build): the three analyses as
        pills across the top; the chosen one's inputs on the left with its
        fitted numbers under them, its plot on the right."""
        self.fits: list = []
        self.names: list = []
        self.shift_omega0 = math.nan
        self.shift_omega0_term = ""
        self.klemens_fits: list = []
        self.weight = None
        self.reports: dict[str, str] = {}
        self.report_plain = ""
        lay = W.vbox(self, spacing=6)
        self.tabs = W.PillTabs()
        self.tabs.bar.setFixedHeight(40)
        lay.addWidget(self.tabs.bar)
        sp = QSplitter(Qt.Horizontal)
        sp.setChildrenCollapsible(False)
        left = QSplitter(Qt.Vertical)
        left.setChildrenCollapsible(False)
        self.inputs = W.Card("Model inputs", fold=False)
        iv = W.vbox(self.inputs.body)
        iv.addWidget(W.scroller(self.tabs.pages))
        left.addWidget(self.inputs)
        self.tabs.addTab(self._klemens(), "  Klemens  ")
        from ..physics_tabs import AnalysisTab, WeightTab
        self.weight_tab = WeightTab(self)
        self.analysis_tab = AnalysisTab(self)
        self.tabs.addTab(self.weight_tab, "  Spectral weight  ")
        self.tabs.addTab(self.analysis_tab, "  Your analysis  ")
        self.tabs.currentChanged.connect(lambda *_: self.on_tab())
        res = W.Card("Fitted parameters", fold=False)
        rv = W.vbox(res.body, margins=(8, 6, 8, 8))
        from PySide6.QtWidgets import QTextBrowser
        self.result = QTextBrowser()
        self.result.setObjectName("phReport")
        self.result.setFrameShape(QFrame.NoFrame)
        self.result.setOpenLinks(False)
        rv.addWidget(self.result)
        self.reports = {}
        res.add_tool("", self.copy_result, icon="copy",
                     tip="Copy\nThe points on the plot, the fitted curve beside them, and the fitted "
                         "parameters, tab-separated, to paste into Excel or Origin")
        res.add_tool("", self.export, icon="export", tip="Export...")
        res.add_tool("", self.show_correlation, icon="correlation",
                     tip="Correlations\nHow closely the fitted parameters depend on each other")
        res.add_tool("", self.load_external, icon="compare",
                     tip="Compare with file...\nRead a bulk measurement (susceptibility, resistivity, ...)")
        left.addWidget(res)
        left.setStretchFactor(0, 1)
        left.setStretchFactor(1, 0)
        left.setSizes([500, 240])
        # RowHeight {'1x', 240}: the fitted numbers keep their 240 px as the
        # window changes, until the divider is dragged
        self._left_dragged = False
        left.splitterMoved.connect(lambda *_: setattr(self, "_left_dragged", True))
        _orig = left.resizeEvent

        def _resized(ev, orig=_orig, sp=left):
            orig(ev)
            tot = sum(sp.sizes())
            if not self._left_dragged and tot > 400:
                sp.setSizes([tot - 240, 240])
        left.resizeEvent = _resized
        sp.addWidget(left)
        right = W.Card("Result for this analysis")
        pv = W.vbox(right.body, margins=(6, 6, 6, 6))
        self.plot = W.Plot(title="Nothing fitted yet")
        pv.addWidget(self.plot)
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        self.first_sizes(sp, 480)
        lay.addWidget(sp, 1)
        self.s.physics_axes = None
        self.on_tab()

    # ---- tab 1: Klemens -------------------------------------------------------------------
    def _klemens(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(6, 6, 6, 6)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnMinimumWidth(0, 100)
        g.setColumnMinimumWidth(2, 70)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        g.addWidget(W.label("Peak"), 0, 0)
        self.term = self.ctrl("phTerm", W.combo(["(none)"], data=[""], fn=self.on_term,
                                                tip="A peak followed across the series in stage 4"))
        g.addWidget(self.term, 0, 1)
        g.addWidget(W.label("quantity"), 0, 2)
        self.qty = self.ctrl("phQty", W.combo(["Centre (shift)", "FWHM (width)"], data=["Centre", "FWHM"],
                                              fn=self.on_quantity,
                                              tip="Centre: the shift (softening). FWHM: the width (damping)."))
        g.addWidget(self.qty, 0, 3)
        g.addWidget(W.label("Phonon decay"), 1, 0)
        self.model = self.ctrl("phModel", W.combo(
            ["3-phonon (Klemens)", "3 + 4-phonon (Balkanski)", "both, compared"],
            data=["klemens", "balkanski", "both"], fn=self.draw_formula,
            tip="3-phonon: one optical phonon decays into two acoustic. 3 + 4: adds decay into three. "
                "Both: fits each and says whether the extra term is justified."))
        g.addWidget(self.model, 1, 1, 1, 3)
        g.addWidget(W.label("Temperature"), 2, 0)
        self.tmin = self.ctrl("phTmin", W.spin(0, -1e6, 1e6, buttons=False))
        self.tmax = self.ctrl("phTmax", W.spin(0, -1e6, 1e6, buttons=False))
        for s in (self.tmin, self.tmax):
            s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        g.addWidget(self.tmin, 2, 1)
        g.addWidget(W.label("to (K)"), 2, 2)
        g.addWidget(self.tmax, 2, 3)
        self.omega_row = [W.label("ω₀ (cm⁻¹)"),
                          self.ctrl("phOmega0", W.spin(0, 0, 1e6, buttons=False)),
                          W.button("from the shift fit", self.omega0_from_shift,
                                   tip="The width model needs the bare frequency; the Centre fit "
                                       "of the same peak determines it")]
        g.addWidget(self.omega_row[0], 3, 0)
        g.addWidget(self.omega_row[1], 3, 1)
        g.addWidget(self.omega_row[2], 3, 2, 1, 2)
        g.addWidget(W.label("Weights"), 4, 0)
        self.weights = self.ctrl("phWeights", W.combo(["errors", "none"],
                                                      tip="errors: each point weighted by its error bar"))
        g.addWidget(self.weights, 4, 1)
        self.extrap = self.ctrl("phExtrap", W.check("extrapolate", True, self.plot_fits,
                                                    tip="Continue the fitted curve, dotted, beyond "
                                                        "the fitted range"))
        g.addWidget(self.extrap, 4, 2, 1, 2)
        b = W.button("Full range", self.full_range)
        g.addWidget(b, 5, 0)
        b = W.button("Fit", self.fit_klemens, primary=True)
        b.setFixedHeight(34)
        g.addWidget(b, 6, 0, 1, 4)
        self.formula = QLabel()
        self.formula.setMinimumWidth(10)
        self.formula.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.formula.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.formula.setFixedHeight(132)
        g.addWidget(self.formula, 7, 0, 1, 4)
        for r in range(6):
            g.setRowMinimumHeight(r, 26)
        g.setRowStretch(8, 1)
        self.klemens_grid = g
        self.on_quantity()
        return w

    def on_theme(self) -> None:
        """The formula and the result page drawn again in the new colours."""
        self.draw_formula()
        self.on_tab()

    def on_tab(self) -> None:
        """Each tab shows its own result; the inputs card is named for what the
        analysis asks for, and is as tall as the tab's controls (onTab, fitInputs)."""
        i = max(self.tabs.currentIndex(), 0)
        tab = ("klemens", "weight", "analysis")[i]
        page = self.reports.get(tab) or "<p class=muted>Nothing fitted on this tab yet.</p>"
        self.result.setHtml(_report_page(page))
        self.inputs.set_title(("Model inputs", "Regions and integration", "Choose, derive and fit")[i])
        if i == 1:
            self.weight_tab.refresh_sources()
            self.weight_tab.plot()
        elif i == 2:
            self.analysis_tab.refresh()
        else:
            self.plot_fits()
        self.fit_inputs()

    def fit_inputs(self) -> None:
        """The inputs card as tall as the tab's controls; the fitted numbers
        under it take the rest of the column."""
        page = self.tabs.widget(max(self.tabs.currentIndex(), 0))
        if page is None:
            return
        want = page.sizeHint().height() + 34 + 8 + 4
        left = self.inputs.parentWidget()
        if isinstance(left, QSplitter):
            total = sum(left.sizes())
            if total > want + 120:
                left.setSizes([want, total - want])

    def current_tab(self) -> str:
        return ("klemens", "weight", "analysis")[max(self.tabs.currentIndex(), 0)]

    def set_report(self, tab: str, html: str, plain: str) -> None:
        """Keep a tab's result; show it if that tab is on screen."""
        self.reports[tab] = html
        self.report_plain = plain
        if self.current_tab() == tab:
            self.result.setHtml(_report_page(html))

    # =====================================================================================
    def on_show(self) -> None:
        self.refresh_terms()
        self.weight_tab.refresh_sources()

    def on_session(self, what, value) -> None:
        if what in ("final", "restored", "project", "peakNames"):
            self.refresh_terms()

    def refresh_terms(self) -> None:
        K = self.s.tracks
        if K is None and self.s.final_fits is not None:
            self.app.stages["peaks"].ensure_built()
            self.app.stages["peaks"].use_final_fits(quiet=True)
            K = self.s.tracks
        terms = K.terms if K is not None else []
        for c in (self.term,):
            W.set_items(c, [self.s.peak_name(t) for t in terms] or ["(none)"], terms or [""])
        if K is not None and K.var and self.tmax.value() == 0:
            self.full_range()

    def choose(self, term: str, qty: str) -> None:
        self.refresh_terms()
        W.set_combo(self.term, term)
        if qty in ("Centre", "FWHM"):
            W.set_combo(self.qty, qty)
        self.tabs.setCurrentIndex(0)

    def on_term(self) -> None:
        pass

    def on_quantity(self) -> None:
        width = self.qty.currentData() == "FWHM"
        for w in self.omega_row:
            w.setVisible(width)
        # the row closes up when it is not needed (showRow)
        self.klemens_grid.setRowMinimumHeight(3, 26 if width else 0)
        self.klemens_grid.setVerticalSpacing(6)
        self.draw_formula()

    def full_range(self) -> None:
        K = self.s.tracks
        if K is None or not K.var:
            return
        v = K.data[K.var].to_numpy(float)
        self.tmin.setValue(float(np.nanmin(v)))
        self.tmax.setValue(float(np.nanmax(v)))

    def omega0_from_shift(self) -> None:
        """w0 from the shift fit of this peak, or else the coldest measured
        centre, a start that can be typed over (omega0FromShift)."""
        term = self.term.currentData()
        if self.shift_omega0_term and self.shift_omega0_term == term and math.isfinite(self.shift_omega0):
            self.app.ctrl["phOmega0"].setValue(self.shift_omega0)
            self.s.say("w0 = %.4f cm^-1, from the shift fit of %s.", self.shift_omega0, self.shift_omega0_term)
            return
        K = self.s.tracks
        if K is None or not term:
            return
        try:
            x, c, _, _ = K.curve(term, "Centre")
            x, c = np.asarray(x, float), np.asarray(c, float)
            good = np.isfinite(x) & np.isfinite(c)
            if not good.any():
                return
            x, c = x[good], c[good]
            v = float(c[np.flatnonzero(x == x.min())[0]])
            self.app.ctrl["phOmega0"].setValue(v)
            self.s.say("w0 = %.4f cm^-1, the coldest measured centre of %s. Fit its Centre for a better one, "
                       "or type your own.", v, term)
        except Exception as e:  # noqa: BLE001
            self.s.say("%s", e)

    # =====================================================================================
    #  Fitting
    # =====================================================================================
    def fit_klemens(self):
        K = self.s.tracks
        term = self.term.currentData()
        if K is None or not term:
            self.alert("There are no peak parameters yet: Save as final in stage 3, then open Peaks.",
                       "Nothing to fit")
            return None
        q = self.qty.currentData()
        which = self.model.currentData()
        models = ["klemens", "balkanski"] if which == "both" else [which]
        rng = (self.tmin.value(), self.tmax.value())
        rng = rng if rng[1] > rng[0] else (-math.inf, math.inf)
        w0 = self.app.ctrl["phOmega0"].value() or math.nan
        fits = []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for m in models:
                    R, _ = physics.anharmonic(K, term, q, model=m, range=rng,
                                              weights=self.weights.currentText(), omega0=w0)
                    fits.append(R)
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Fit failed")
            return None
        self.fits = fits
        self.klemens_fits = fits
        R = fits[0]
        self.s.physics = R
        self.s.physics_fits = list(fits)
        self.s.physics_source = dict(term=term, quantity=q, model=which,
                                     FitRange=[float(self.tmin.value()), float(self.tmax.value())])
        if "an.w0" in R.param_names:
            i = R.param_names.index("an.w0")
            if not R.model.fixed()[i] and math.isfinite(R.p[i]):
                self.shift_omega0 = float(R.p[i])
                self.shift_omega0_term = term
        names = ["3-phonon (Klemens)", "3 + 4-phonon (Balkanski)"]
        if which == "balkanski":
            names = names[1:]
        self.names = names[:len(fits)]
        self.plot_fits()
        verdict = self.compare_note(fits) if len(fits) == 2 else ""
        self.report(fits, self.names, verdict)
        if self.s.auto_save:
            self.s.save_physics()
        return R

    def draw_formula(self) -> None:
        """The model being fitted, typeset, for the quantity and decay chosen
        (PhysicsStage.drawFormula)."""
        width = self.qty.currentData() == "FWHM"
        m = self.model.currentData()
        n3 = r"\left[1+\frac{2}{e^{x}-1}\right]"
        n4 = r"\left[1+\frac{3}{e^{y}-1}+\frac{3}{(e^{y}-1)^{2}}\right]"
        if width:
            three = r"$\Gamma(T)=\Gamma_0+A\," + n3 + "$"
            more = r"$\qquad\quad+\;B\," + n4 + "$"
        else:
            three = r"$\omega(T)=\omega_0-C\," + n3 + "$"
            more = r"$\qquad\quad-\;D\," + n4 + "$"
        xdef = r"$x=\frac{\hbar\omega_0}{2k_BT}$"
        ydef = r"$x=\frac{\hbar\omega_0}{2k_BT},\qquad y=\frac{\hbar\omega_0}{3k_BT}$"
        if m == "klemens":
            L = [("3-phonon", three), ("", xdef)]
        elif m == "balkanski":
            L = [("3 + 4", three), ("", more), ("", ydef)]
        else:
            L = [("3-phonon", three), ("3 + 4", three), ("", more), ("", ydef)]
        self.formula.setPixmap(_formula_pixmap(L, width, self.formula.width() or 440))

    def report(self, fits, names, verdict: str = "", tab: str = "klemens") -> None:
        """Each fit as parameter, value ± error, unit, with R², RMSE, AIC and
        the points under it (PhysicsStage.reportFits)."""
        html, plain = "", []
        for k, R in enumerate(fits):
            nm = names[min(k, len(names) - 1)]
            rows = ""
            for r in R.param_table():
                st = f"<span class=tag>{r['Status']}</span>" if r.get("Status") else ""
                e = r.get("StdErr", math.nan)
                err = f"± {_num(e)}" if e is not None and math.isfinite(e) and e > 0 else ""
                rows += (f"<tr><td class=p>{_symbol(r['Parameter'])}</td><td class=v>{_num(r['Value'])}</td>"
                         f"<td class=e>{err}</td><td class=u>{_unit(r.get('Unit', ''))}</td><td>{st}</td></tr>")
                plain.append(f"{r['Parameter']} {_num(r['Value'])} +- {_num(e)}")
            g = R.gof
            q = (f"R² = {g['R2']:.4f} &nbsp;·&nbsp; RMSE {_num(g['RMSE'])} &nbsp;·&nbsp; AIC {g['AIC']:.1f} "
                 f"&nbsp;·&nbsp; {int(g['nPoints'])} points")
            if not R.converged:
                q += " &nbsp;<span class=warn>did not converge</span>"
            html += f"<div class=fit><div class=h>{nm}</div><table>{rows}</table><div class=q>{q}</div></div>"
            plain.append(f"{nm}: R^2 {g['R2']:.6f}  AIC {g['AIC']:.2f}")
        if verdict:
            html += f"<div class=verdict>{verdict}</div>"
        self.set_report(tab, html, "\n".join(plain))
        if fits:
            self.s.say("%s: R^2 = %.6f", names[0], fits[0].gof["R2"])

    def compare_note(self, fits) -> str:
        """Is the four-phonon term worth its parameter?"""
        d = fits[0].gof["AIC"] - fits[1].gof["AIC"]
        if d > 2:
            return f"AIC falls by {d:.1f} with the 4-phonon term: it is justified."
        if d > -2:
            return (f"AIC changes by {d:.1f}: the data cannot tell the two apart; the simpler 3-phonon "
                    "fit is the safer reading.")
        return f"AIC rises by {-d:.1f}: the 4-phonon term is not supported."

    def track_var(self) -> str:
        K = self.s.tracks
        return K.var if K is not None and K.var else "Temperature"

    def draw_data(self, x, y, e, name: str, col=(38, 38, 46)) -> None:
        p = self.plot
        ok = np.isfinite(x) & np.isfinite(y)
        if np.any(np.isfinite(e[ok]) & (e[ok] > 0)):
            ee = np.where(np.isfinite(e[ok]), e[ok], 0)
            p.addItem(pg.ErrorBarItem(x=x[ok], y=y[ok], height=2 * ee, beam=0, pen=pg.mkPen(col, width=1)))
        p.plot(x[ok], y[ok], pen=None, symbol="o", symbolSize=6, symbolBrush=pg.mkBrush(col),
               symbolPen=pg.mkPen(col), name=name)

    def draw_fit(self, R, x, name: str, col, extrap: bool, scale: float = 1.0, style=Qt.SolidLine,
                 width: float = 1.8) -> None:
        """Solid over the fitted range, dotted beyond it when EXTRAP."""
        x = x[np.isfinite(x)]
        if x.size == 0:
            return
        lo, hi = max(float(x.min()), R.range[0]), min(float(x.max()), R.range[1])
        xi = np.linspace(lo, hi, 300)
        self.plot.line(xi, R.eval(xi) / scale, colour=col, width=width, style=style, name=name or None,
                       decimated=False)
        if extrap:
            for a, b in ((float(x.min()), lo), (hi, float(x.max()))):
                if b > a:
                    s = np.linspace(a, b, 60)
                    self.plot.line(s, R.eval(s) / scale, colour=col, width=1.4, style=Qt.DotLine,
                                   decimated=False)

    @deferred("plot")
    def plot_fits(self) -> None:
        """The data and the Klemens fit(s) (PhysicsStage.plotKlemens)."""
        if not self.built:
            return
        p = self.plot
        p.clear_all()
        p.drop_legend()
        if not self.fits:
            p.setTitle("Nothing fitted yet")
            return
        src = self.s.physics_source
        K = self.s.tracks
        try:
            x, y, e, _ = K.curve(src["term"], src["quantity"])
        except Exception:  # noqa: BLE001
            R0 = self.fits[0]
            x, y, e = R0.x, R0.y, np.full(R0.x.size, np.nan)
        x, y, e = (np.asarray(v, float) for v in (x, y, e))
        lg = p.add_legend(offset=(10, -10))
        self.draw_data(x, y, e, self.s.peak_name(src["term"]))
        cols = [(217, 51, 51), (38, 115, 217)]
        names = ["3-phonon", "3 + 4-phonon"]
        if src.get("model") == "balkanski":
            names, cols = names[1:], cols[1:]
        for k, R in enumerate(self.fits):
            dashed = len(self.fits) == 2 and names[k] == "3 + 4-phonon"
            self.draw_fit(R, x, names[k], cols[k], self.extrap.isChecked(),
                          style=Qt.DashLine if dashed else Qt.SolidLine, width=2.2 if dashed else 1.8)
        from ramansuite.util import variables as V
        p.labels(V.label(self.track_var(), self.s.custom_vars), _quantity_label(src["quantity"]))
        p.nice_range()
        p.setTitle(f"{self.s.peak_name(src['term'])}: {_quantity_label(src['quantity']).split(' (')[0]}")
        if self.s.external is not None:
            E = self.s.external
            p.line(E["X"], E["Value"], colour=(25, 51, 204), width=1.2, name=E.attrs.get("Name", "external"))
        import pandas as _pd
        self.s.physics_data = _pd.DataFrame({"x": x, "y": y, "err": e})

    #, the other tabs, by name (scripts and tests) -------------------------------------
    def integrate(self):
        return self.weight_tab.integrate()

    def fit_regions(self):
        return self.weight_tab.fit_regions()

    def fit_analysis(self):
        return self.analysis_tab.fit_it()

    def new_trend(self):
        """A trend model of your own: the custom function builder with the kind
        fixed (showCustomTrend)."""
        from ..fit_dialogs import ComponentBuilder

        def added(c):
            for cb in (self.weight_tab.model, self.analysis_tab.model):
                W.set_items(cb, sorted(library(kind="trend")))
                W.set_combo(cb, c.name)
            self.s.say("Registered '%s' (%s) with parameters %s. It is available for this session.",
                       c.name, c.kind, ", ".join(c.param_names))
        d = ComponentBuilder(self.app, kind="trend", on_added=added)
        W.free_window(d)
        d.show()
        self.builder = d
        return d

    # =====================================================================================
    #  Results
    # =====================================================================================
    def result_tables(self):
        R = self.s.physics
        if R is None:
            return pd.DataFrame(), pd.DataFrame()
        D = pd.DataFrame({"x": R.x, "y": R.y, "fit": R.y_fit, "residual": R.residual})
        return D, pd.DataFrame(R.param_table())

    def copy_tables(self):
        """What this tab shows: the data with each fit evaluated at its points,
        and each fit's parameters (copyResult)."""
        tab = self.current_tab()
        fits, names = [], []
        D = pd.DataFrame()
        if tab == "klemens":
            fits = list(self.klemens_fits or [])
            src = self.s.physics_source or {}
            names = ["3+4-phonon"] if src.get("model") == "balkanski" else ["3-phonon", "3+4-phonon"]
            P0 = self.s.physics_data
            if fits and P0 is not None and not P0.empty:
                xn, yn = self.track_var() or "x", self.qty.currentData() or "y"
                D = pd.DataFrame({xn: P0["x"].to_numpy(), yn: P0["y"].to_numpy(),
                                  yn + "_err": P0["err"].to_numpy()})
                for k, R in enumerate(fits):
                    D["fit " + names[k]] = R.eval(D[xn].to_numpy(float))
        elif tab == "weight":
            wt = self.weight_tab
            D = wt.table_all() if wt.regions else pd.DataFrame()
            var = wt.var.currentData()
            for g in wt.regions:
                R = g.get("Fit")
                if R is None or var not in D.columns:
                    continue
                D["fit " + g["Name"]] = R.eval(D[var].to_numpy(float))
                fits.append(R)
                names.append(g["Name"])
        else:
            at = self.analysis_tab
            r = at.xy()
            if r is not None:
                x, y, e, xn, yn = r
                D = pd.DataFrame({xn: x, yn: y, yn + "_err": e})
                if at.fit is not None:
                    D["fit"] = at.fit.eval(np.asarray(x, float))
                    fits, names = [at.fit], [at.model.currentText()]
        P = []
        for R, nm in zip(fits, names):
            T = pd.DataFrame(R.param_table())[["Parameter", "Value", "StdErr", "Unit", "Status"]]
            T.insert(0, "Fit", nm)
            T["R2"] = R.gof["R2"]
            P.append(T)
        return D, P

    def copy_result(self) -> None:
        from ramansuite.util.tables import table_text
        D, P = self.copy_tables()
        if D.empty:
            self.s.say("Nothing on this tab to copy yet.")
            return
        text, n = table_text(D, *P)
        self.app.copy_text(text)
        self.s.say("Copied %d rows and %d fit(s) to the clipboard.", len(D), len(P))

    def export(self, d: str = "") -> str:
        """Every fit and table of this stage, as CSV, where you say (exportPhysics)."""
        import re
        from ramansuite.project import write_table
        if not d:
            start = str(self.s.project.root) if self.s.project is not None else ""
            d = QFileDialog.getExistingDirectory(self, "Where should the analysis go?", start)
            if not d:
                return ""
        safe = lambda s: re.sub(r"\W", "_", str(s))  # noqa: E731 (makeValidName)
        try:
            for R in self.klemens_fits or []:
                write_table(pd.DataFrame(R.param_table()), f"{d}/{safe(R.name)}_parameters.csv")
            wt = self.weight_tab
            if wt.regions:
                write_table(wt.table_all(), f"{d}/spectral_weight_all_regions.csv")
                for g in wt.regions:
                    if g.get("Fit") is not None:
                        write_table(pd.DataFrame(g["Fit"].param_table()), f"{d}/{safe(g['Name'])}_fit.csv")
            if self.analysis_tab.fit is not None:
                write_table(pd.DataFrame(self.analysis_tab.fit.param_table()), f"{d}/your_analysis_fit.csv")
            if self.s.physics_data is not None and not self.s.physics_data.empty:
                write_table(self.s.physics_data, f"{d}/plotted_data.csv")
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Export failed")
            return ""
        self.s.say("Analysis written to %s", d)
        return d

    def show_correlation(self):
        """How closely the fitted parameters depend on each other (showCorrelation)."""
        R = self.s.physics
        if R is None:
            self.alert("Fit something first.", "No fit")
            return None
        names, C = R.correlation()
        T = pd.DataFrame(np.round(C, 3), columns=names)
        T.insert(0, "Parameter", names)
        from PySide6.QtWidgets import QDialog
        d = QDialog(self.window())
        d.setWindowTitle("Parameter correlations")
        d.setStyleSheet(theme.stylesheet())
        d.resize(560, 300)
        v = W.vbox(d, margins=(10, 10, 10, 10), spacing=10)
        t = W.Table(T, fit_rows=False)
        t.setToolTip("Above about 0.95, two parameters are close to one measurement and their separate error "
                     "bars are optimistic.")
        v.addWidget(t, 1)
        W.free_window(d)
        d.show()
        self.correlation_window = d
        return d

    def load_external(self, f: str = "") -> None:
        """A bulk measurement (susceptibility, magnetisation, resistivity...)
        to compare with (loadExternal)."""
        if not f:
            f, _ = QFileDialog.getOpenFileName(self, "Susceptibility, magnetisation, resistivity...", "",
                                               "Two-column data (*.txt *.csv *.dat);;All (*.*)")
            if not f:
                return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.s.external = physics.external(f)
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Could not read that file")
            return
        self.plot_fits()
        self.s.say("Loaded %s: it is in Your analysis, data 'File loaded for comparison', and in the Figures "
                   "stage.", Path(f).name)


# =========================================================================================
#  The report and the formula (PhysicsStage: reportPage, num, symbolOf, unitOf)
# =========================================================================================
def _report_page(body: str) -> str:
    """The result panel's page: the body in the window's font and colours."""
    c = theme.colors()
    h = theme.hex
    light = theme.resolved() == "light"
    rule = "#e3e6ec" if light else h(c["Soft"])
    verdict_bg = "#eef4ff" if light else h(c["Sub"])
    css = (f"body{{font-family:'{theme.font()}';font-size:14px;color:{h(c['Text'])};"
           f"background:{h(c['Card'])}}}"
           "p{margin:2px 0 6px 0}"
           f".h{{font-weight:600;color:{h(c['Accent'])};margin-bottom:3px}}"
           "td{padding:2px 10px 2px 0;white-space:nowrap}"
           f"tr.th td{{color:#6b7280;font-size:11.5px;border-bottom:1px solid {rule}}}"
           "td.p{font-style:italic}td.v{text-align:right}"
           "td.e{color:#4b5563}td.u{color:#6b7280}"
           ".q{color:#4b5563;font-size:11.5px;margin-top:3px}"
           ".tag{font-size:10.5px;color:#92400e;background:#fef3c7}"
           ".warn{color:#b91c1c}.muted{color:#6b7280}"
           f".verdict{{margin-top:6px;padding:5px 8px;background:{verdict_bg};"
           f"border-left:3px solid {h(c['Accent'])}}}")
    # Qt's rich text knows classes on a few tags only: put the style inline
    import re
    rules = dict(re.findall(r"\.([a-z]+)\{([^}]*)\}", css))
    rules_td = dict(re.findall(r"td\.([a-z]+)\{([^}]*)\}", css))
    rules.update({k: v for k, v in rules_td.items()})

    def inline(m):
        tag, cls = m.group(1), m.group(2)
        st = rules.get(cls, "")
        if tag == "td":
            st = "padding:2px 10px 2px 0;" + st
        return f'<{tag} style="{st}"'
    body = re.sub(r"<(div|span|td|tr|p) class=([a-z]+)", inline, body)
    body = body.replace("<table>", '<table cellspacing="0" cellpadding="0">')
    body = re.sub(r"<td>", '<td style="padding:2px 10px 2px 0">', body)
    return (f"<html><head><meta charset='utf-8'><style>body{{font-family:'{theme.font()}';font-size:14px;"
            f"color:{h(c['Text'])}}}</style></head><body>{body}</body></html>")


def _num(v) -> str:
    """Four significant figures, no exponent where it is not needed."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    return mlab.num2fmt("%.4g", v)


def _symbol(p) -> str:
    m = {"w0": "ω₀", "C": "C", "D": "D", "G0": "Γ₀", "A": "A", "B": "B", "Tc": "T<sub>c</sub>",
         "beta": "β", "c0": "c₀", "n": "n", "a0": "a₀", "a1": "a₁"}
    p = str(p).split(".")[-1]
    return m.get(p, p)


def _unit(u) -> str:
    return str(u or "").replace("cm^-1", "cm⁻¹").replace("^-1", "⁻¹")


def _quantity_label(q) -> str:
    return {"Centre": "Raman shift (cm⁻¹)", "FWHM": "FWHM (cm⁻¹)", "Height": "Height",
            "Area": "Integrated area"}.get(str(q), str(q))


def _formula_pixmap(lines, width: bool, px_width: int = 440):
    """The formula, typeset by matplotlib's mathtext: the label in the margin,
    the formula beside it (drawFormula), on the card's own colour."""
    from io import BytesIO

    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from PySide6.QtGui import QPixmap
    c = theme.colors()
    col = "#334766"
    muted = "#737887"
    matplotlib.rcParams["mathtext.fontset"] = "cm"     # typeset as LaTeX sets it
    dpi = 100
    fig = Figure(figsize=(max(px_width, 300) / dpi, 132 / dpi), dpi=dpi)
    fig.patch.set_facecolor(theme.hex(c["Card"]))
    n = len(lines)
    ys = [0.92 - k * min(0.26, 0.84 / max(n - 1, 1)) for k in range(n)]
    for k, (label, f) in enumerate(lines):
        if label:
            fig.text(0.0, ys[k], label, fontsize=10 * 0.8, color=muted, va="center")
        fs = (12 if k == n - 1 else 14) * 0.95
        fig.text(0.17, ys[k], f, fontsize=fs, color=col,
                 va="center")
    if width:
        fig.text(0.17, ys[-1] - 0.16, "ω₀ is held at the value from the shift fit.", fontsize=7.5,
                 color=muted)
    from ..fit_dialogs import sharp_ratio
    r = sharp_ratio()
    buf = BytesIO()
    # drawn at the screen's own pixels (at least twice over), never stretched
    fig.savefig(buf, format="png", dpi=dpi * r, facecolor=fig.get_facecolor())
    pm = QPixmap()
    pm.loadFromData(buf.getvalue())
    pm.setDevicePixelRatio(r)
    return pm
