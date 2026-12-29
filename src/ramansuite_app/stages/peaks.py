"""Stage 4: each peak's parameters across the series (PeaksStage.m).

    +- From final fits / 22 of 24 spectra ---  3 peaks · 22 fitted spectra  [⟳][tree][Continue] -+
    | Peak [..]  Plot [..]  Relative to [..]  Against [..]   [x] error bars  [x] join             |
    +- Plot -------------------------------+  +- Peak parameters ---------------------------------+
    |                                      |  | Use  Temperature  Shift  ±                        |
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QFrame, QSplitter

from ramansuite import peaks
from ramansuite.util import variables as V

from .. import theme
from .. import widgets as W
from ..stage import Stage, deferred

# A quantity's name in the language of the physics, and its unit.
LABELS = dict(Centre=("Raman shift (centre)", "cm⁻¹"), FWHM=("FWHM (linewidth)", "cm⁻¹"),
              Height=("Height", ""), Area=("Integrated area", ""),
              RelIntensity=("Relative intensity (÷ strongest peak)", ""),
              Fraction=("Share of the spectrum", ""), R2=("R² of the fit", ""))
QUANTITIES = [(v[0], k) for k, v in LABELS.items()][:5]


class PeaksStage(Stage):
    key = "peaks"
    title = "Peaks"

    def build(self) -> None:
        self._rows = np.zeros(0, int)
        self.last_against = "Temperature"
        lay = W.vbox(self, spacing=8)

        # ---- where the numbers come from, and what to plot: one card ----
        sel = W.Card("From final fits", fold=False)
        sel.setFixedHeight(78)
        self.banner = sel.title_label
        self.on_theme()
        self.summary = sel.add_label("No final fits yet")
        sel.add_tool("", self.use_final_fits, icon="import",
                     tip="Reload final fits: read the set accepted with Final save in stage 3 again")
        sel.add_tool("", lambda: self.app.stages["fit"].show_fit_tree(), icon="tree",
                     tip="Fit tree: the final fit and its snapshot branches")
        sel.add_tool("Continue to Physics", self.continue_to_physics, icon="arrow-right", primary=True,
                     tip="Open Physics with the first selected peak and this quantity chosen")
        h = W.hbox(sel.body, margins=(10, 6, 10, 6), spacing=8)
        h.addWidget(W.label("Peak", bold=True))
        self.term = self.ctrl("trackTerm", W.combo(["(none)"], data=[""], fn=self.refresh_plot,
                                                   tip="One peak, or all of them together on one plot"))
        h.addWidget(self.term, 10)
        h.addWidget(W.label("Plot", bold=True))
        self.qty = self.ctrl("trackQty", W.combo(["Raman shift (centre)"], data=["Centre"],
                                                 fn=self.refresh_plot))
        h.addWidget(self.qty, 12)
        h.addWidget(W.label("Relative to", bold=True))
        self.rel = self.ctrl("trackRel", W.combo(["nothing (absolute)"], data=["none"], fn=self.refresh_plot,
                                                 tip="Divide by the same quantity of the strongest peak "
                                                     "in each spectrum, or of a chosen peak"))
        h.addWidget(self.rel, 12)
        h.addWidget(W.label("Against", bold=True))
        self.against = self.ctrl("trackX", W.combo(
            ["Temperature (K)"], data=["Temperature"], fn=self.on_against,
            tip="What the series was measured against. A variable the file names did not give is "
                "asked for when you pick it."))
        h.addWidget(self.against, 10)
        self.err = self.ctrl("trackErr", W.check("error bars", True, self.refresh_plot))
        self.join = self.ctrl("trackJoin", W.check("join", True, self.refresh_plot,
                                                   tip="Join the points with a line"))
        h.addWidget(self.err)
        h.addWidget(self.join)
        lay.addWidget(sel)

        # ---- the plot and the numbers behind it, side by side ----
        sp = QSplitter(Qt.Horizontal)
        sp.setChildrenCollapsible(False)
        pc = W.Card("Plot", fold=False)
        pv = W.vbox(pc.body, margins=(6, 6, 6, 6))
        self.plot = W.Plot(title="No final fits yet", grid=True)
        pv.addWidget(self.plot)
        sp.addWidget(pc)
        tc = W.Card("Peak parameters", fold=False)
        tv = W.vbox(tc.body)
        self.table = W.Table(fit_rows=False, digits=6)
        self.table.setProperty("html", True)
        self.table.setProperty("empty", "Final fits appear here once saved in Fit")
        self.table.setFrameShape(QFrame.NoFrame)
        self.table.setToolTip("Untick Use to leave a point out of the plot, the export and the stage 5 fit")
        self.table.model_.edited.connect(self.on_edit)
        tv.addWidget(self.table)
        self.tools = W.TableTools(self.table, app=self.app, card=tc, title="Peak parameters",
                                  copy=False, export=False)
        tc.add_tool("", self.copy_table, icon="copy", tip="Copy the table, with its header")
        tc.add_tool("", lambda: self.tools.pop_out(), icon="maximize",
                    tip="Open the table large, in its own window")
        tc.add_tool("", self.export_tracks, icon="export",
                    tip="Export every peak's parameters, and one file per peak...")
        sp.addWidget(tc)
        sp.setStretchFactor(0, 3)
        sp.setStretchFactor(1, 2)
        self.first_sizes(sp, 680)
        lay.addWidget(sp, 1)

    # -------------------------------------------------------------------------------------
    def on_show(self) -> None:
        if self.s.tracks is None and self.s.final_fits is not None:
            self.use_final_fits(quiet=True)
        self.refresh_plot()

    def on_session(self, what, value) -> None:
        if what in ("final", "restored", "project") and self.s.final_fits is not None:
            self.use_final_fits(quiet=True)
        elif what == "peakNames":
            self.refresh_names()
            self.refresh_plot()

    def use_final_fits(self, quiet: bool = False) -> None:
        """Read every peak's parameters off the final fits."""
        F = self.s.final_fits
        if F is None:
            if not quiet:
                self.alert("There are no final fits yet. Fit the spectra in stage 3 and press Final fit.",
                           "No final fits")
            return
        try:
            K = peaks.track(F)
            K.names = dict(self.s.peak_names)
            self.s.tracks = K
            self.s.apply_variables()
            if not self.s.var_values.empty:
                K.data = V.attach(K.data, self.s.var_values)
        except Exception as e:  # noqa: BLE001
            if not quiet:
                self.alert(str(e), "Could not read the fits")
            return
        self.refresh_controls()
        self.refresh_plot()
        self.update_summary()
        if not quiet:
            self.s.say("Peak parameters from the final fits: %d peak(s), %d spectra.", len(K.terms),
                       F.n_fitted)

    def do_track(self) -> None:
        """The parameters of the fits as they stand; with no final fits yet the
        current fits are taken as final first."""
        if self.s.final_fits is None:
            self.s.final_fits = self.app.stages["fit"].final_series() \
                if hasattr(self.app.stages["fit"], "final_series") else self.s.fits
        if self.s.final_fits is None:
            self.alert("Fit the spectra first (stage 3).", "No fits")
            return
        self.use_final_fits(quiet=True)
        self.s.say("Peak parameters: %d peak(s) across %d spectra.", len(self.s.tracks.terms),
                   self.s.final_fits.n_fitted)
        if self.s.auto_save:
            self.s.save_tracks()

    # -------------------------------------------------------------------------------------
    def refresh_names(self) -> None:
        """The peak pickers, by the names given to them; chosen by label."""
        K = self.s.tracks
        if K is None:
            return
        lab = list(K.terms)
        shown = [self.s.peak_name(t) for t in lab]
        items, data = list(shown), list(lab)
        if len(lab) > 1:
            items.append("All peaks together")
            data.append("__all__")
        old = self.term.currentData()
        self.term.blockSignals(True)
        W.set_items(self.term, items, data, keep=False)
        W.set_combo(self.term, old if old in data else data[0])
        self.term.blockSignals(False)

    def refresh_controls(self) -> None:
        K = self.s.tracks
        if K is None or not self.built:
            return
        self.refresh_names()
        self.fill_relative()
        q = list(K.quantities) if hasattr(K, "quantities") else [k for _, k in QUANTITIES]
        first = ["Centre", "FWHM", "Height", "Area", "RelIntensity"]
        q = [x for x in first if x in q] + [x for x in q if x not in first] or ["Centre"]
        old = self.qty.currentData()
        self.qty.blockSignals(True)
        W.set_items(self.qty, [self.qty_label(x) for x in q], q, keep=False)
        W.set_combo(self.qty, old if old in q else q[0])
        self.qty.blockSignals(False)
        self.fill_against(K.var or "")

    def x_variables(self):
        """What can go on the x axis: the built-in variables, then yours, then
        any other numeric column that varies; "-- not set" on those without values."""
        xs = [d["Var"] for d in V.known()] + [c["Var"] for c in self.s.custom_vars]
        K = self.s.tracks
        if K is not None:
            qs = list(K.quantities) if hasattr(K, "quantities") else []
            skip = set(qs) | {"Flag", "Fitted", "Converged", "AtBound", "Index", "Use", "Excluded"}
            for c in K.data.columns:
                v = K.data[c]
                if c in skip or c in xs or str(c).endswith("_err") or not pd.api.types.is_numeric_dtype(v) \
                        or pd.api.types.is_bool_dtype(v):
                    continue
                if np.unique(v.to_numpy(float)[np.isfinite(v.to_numpy(float))]).size > 1:
                    xs.append(c)
        labels = [V.label(x, self.s.custom_vars) for x in xs]
        labels = [lb + ("" if self.has_values(x) else "  (not set)") for lb, x in zip(labels, xs)]
        return xs, labels

    def has_values(self, x: str) -> bool:
        K = self.s.tracks
        if K is None or x not in K.data.columns:
            return False
        v = K.data[x]
        return pd.api.types.is_numeric_dtype(v) and bool(np.isfinite(v.to_numpy(float)).any())

    def fill_against(self, prefer: str = "") -> None:
        xs, labels = self.x_variables()
        old = self.against.currentData()
        self.against.blockSignals(True)
        W.set_items(self.against, labels + ["Your own variable..."], xs + ["__new__"], keep=False)
        if old in xs and self.has_values(old):
            W.set_combo(self.against, old)
        elif prefer in xs and self.has_values(prefer):
            W.set_combo(self.against, prefer)
        else:
            have = [x for x in xs if self.has_values(x)]
            if have:
                W.set_combo(self.against, have[0])
        self.against.blockSignals(False)
        self.last_against = self.against.currentData()

    def on_against(self) -> None:
        """A variable picked: plot it, or first ask for it."""
        v = self.against.currentData() or ""
        if v != "__new__" and self.has_values(v):
            self.last_against = v
            self.refresh_plot()
            return
        self.against.blockSignals(True)
        W.set_combo(self.against, self.last_against)
        self.against.blockSignals(False)
        var = self.app.define_variable("" if v == "__new__" else v)
        if var:
            self.use_final_fits(quiet=True)
            self.fill_against(var)
            W.set_combo(self.against, var)
            self.last_against = var
            self.refresh_plot()

    def fill_relative(self) -> None:
        items = ["nothing (absolute)", "the strongest peak in each spectrum"]
        data = ["none", "strongest"]
        if self.s.tracks is not None:
            t = list(self.s.tracks.terms)
            items += ["peak " + self.s.peak_name(x) for x in t]
            data += t
        old = self.rel.currentData()
        self.rel.blockSignals(True)
        W.set_items(self.rel, items, data, keep=False)
        W.set_combo(self.rel, old if old in data else "none")
        self.rel.blockSignals(False)

    def relative_ref(self) -> str:
        return self.rel.currentData() or "none"

    def ref_name(self, ref: str) -> str:
        return "strongest peak" if ref == "strongest" else self.s.peak_name(ref)

    @staticmethod
    def qty_label(q: str) -> str:
        return LABELS[q][0] if q in LABELS else "parameter " + q

    @staticmethod
    def qty_unit(q: str) -> str:
        return LABELS[q][1] if q in LABELS else ""

    def selected_terms(self) -> list[str]:
        v = self.term.currentData()
        K = self.s.tracks
        if v == "__all__":
            return [t for t in (K.terms if K is not None else [])]
        return [v] if v else []

    # -------------------------------------------------------------------------------------
    def series(self, term: str, qty: str, xv: str):
        """One peak's QTY against XV, sorted by XV: (x, y, e, use, rows)."""
        K = self.s.tracks
        D = K.data
        y_all, e_all = peaks.relative_to(D, qty, self.relative_ref())
        rows = np.flatnonzero(D["Term"].astype(str).to_numpy() == term)
        x = D[xv].to_numpy(float)[rows] if xv in D.columns else np.full(rows.size, np.nan)
        y, e = np.asarray(y_all, float)[rows], np.asarray(e_all, float)[rows]
        use = ~np.asarray(K.excluded, bool)[rows]
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, e, use, rows = x[ok], y[ok], e[ok], use[ok], rows[ok]
        o = np.argsort(x, kind="stable")
        return x[o], y[o], e[o], use[o], rows[o]

    @deferred("plot")
    def refresh_plot(self) -> None:
        if not self.built:
            return
        p = self.plot
        p.clear_all()
        p.drop_legend()
        K = self.s.tracks
        if K is None:
            p.setTitle("No final fits yet")
            self.refresh_table()
            return
        terms = self.selected_terms()
        qty = self.qty.currentData() or "Centre"
        xv = self.against.currentData() or "Temperature"
        cols = W.line_colours_matlab(len(terms))
        join = self.join.isChecked()
        try:
            for i, t in enumerate(terms):
                x, y, e, use, _ = self.series(t, qty, xv)
                c = cols[i]
                if self.err.isChecked() and np.any(np.isfinite(e[use]) & (e[use] > 0)):
                    ee = np.where(np.isfinite(e[use]), e[use], 0)
                    p.addItem(pg.ErrorBarItem(x=x[use], y=y[use], height=2 * ee, beam=0,
                                              pen=pg.mkPen(c, width=1.2)))
                p.line(x[use], y[use], colour=c, width=1.2 if join else 0, symbol="o", symbol_size=7,
                       name=self.s.peak_name(t))
                if (~use).any():
                    p.plot(x[~use], y[~use], pen=None, symbol="o", symbolSize=7, symbolBrush=None,
                           symbolPen=pg.mkPen((166, 171, 184), width=1.2))
        except Exception as e:  # noqa: BLE001
            p.setTitle(str(e))
            return
        yl = self.qty_label(qty)
        u = self.qty_unit(qty)
        ref = self.relative_ref()
        if ref != "none":
            yl += " ÷ " + self.ref_name(ref)
        elif u:
            yl += f" ({u})"
        p.labels(V.label(xv, self.s.custom_vars), yl)
        p.nice_range()
        tq = self.qty_label(qty) + (" ÷ " + self.ref_name(ref) if ref != "none" else "")
        if len(terms) > 1:
            lg = p.add_legend()
            for it in p.getPlotItem().listDataItems():
                if it.name():
                    lg.addItem(it, it.name())
            p.setTitle(f"{tq}  vs  {V.label(xv, self.s.custom_vars)}")
        elif terms:
            p.setTitle(f"{self.s.peak_name(terms[0])}:  {tq}")
        self.refresh_table()

    def refresh_table(self) -> None:
        """The numbers on the plot, one row per point."""
        K = self.s.tracks
        if K is None:
            self.table.set_frame(pd.DataFrame())
            self._rows = np.zeros(0, int)
            return
        terms = self.selected_terms()
        qty = self.qty.currentData() or "Centre"
        xv = self.against.currentData() or "Temperature"
        U, P, X, Y, E, R = [], [], [], [], [], []
        for t in terms:
            x, y, e, use, rows = self.series(t, qty, xv)
            U += list(use)
            P += [self.s.peak_name(t)] * len(x)
            X += list(x)
            Y += list(y)
            E += list(e)
            R += list(rows)
        yn = "Shift" if qty == "Centre" else qty
        if self.relative_ref() != "none":
            yn += " (relative)"
        if len(terms) > 1:
            D = pd.DataFrame({"Use": pd.Series(U, dtype=bool), "Peak": P, xv: X, yn: Y, "±": E})
        else:
            D = pd.DataFrame({"Use": pd.Series(U, dtype=bool), xv: X, yn: Y, "±": E})
        self._rows = np.asarray(R, int)
        self.table.set_frame(D, editable=["Use"])
        self.table.setColumnWidth(0, 52)

    def on_edit(self, row: int, col: str, new, old) -> None:
        """The Use tick: leave a point out, or put it back."""
        K = self.s.tracks
        if K is None or col != "Use" or row >= self._rows.size:
            return
        K.excluded[int(self._rows[row])] = not bool(new)
        self.refresh_plot()
        self.update_summary()

    def exclude_selected(self, rows) -> None:
        """For scripts: leave out these rows of the tracks table."""
        if self.s.tracks is None:
            return
        self.s.tracks.excluded[list(rows)] = True
        self.refresh_plot()

    def include_all(self) -> None:
        if self.s.tracks is not None:
            self.s.tracks.excluded[:] = False
            self.refresh_plot()
            self.update_summary()

    def on_theme(self) -> None:
        """The banner and the summary in the new theme's colours."""
        self.banner.setStyleSheet(f"color: {theme.hex(theme.colors()['AccentDark'])};")
        self.update_summary()

    def update_summary(self) -> None:
        K = self.s.tracks
        if K is None:
            return
        F = self.s.final_fits
        n = F.n_fitted if F is not None else 0
        P = theme.plural
        txt = (f"{len(K.terms)} {P(len(K.terms), 'peak', 'peaks')}  ·  {n} fitted "
               f"{P(n, 'spectrum', 'spectra')}")
        ne = int(np.count_nonzero(K.excluded))
        if ne:
            txt += f"  ·  {ne} {P(ne, 'point', 'points')} left out"
        self.summary.setText(txt + "  ·  03 Fitting / final")
        self.summary.setStyleSheet("color: #334D73;" if theme.resolved() == "light"
                                   else f"color: {theme.hex(theme.colors()['AccentDark'])};")
        if F is not None:
            self.banner.setText(f"From final fits  /  {F.n_fitted} of {F.n_spectra} spectra")
            self.banner.setToolTip(self.banner.text())

    # -------------------------------------------------------------------------------------
    def copy_table(self) -> None:
        D = self.table.df
        if D.empty:
            return
        D = D[D["Use"].astype(bool)].iloc[:, 1:].copy()
        if "Peak" not in D.columns:
            t = self.selected_terms()
            D.insert(0, "Peak", self.s.peak_name(t[0]) if t else "")
        from ramansuite.util.tables import table_text
        self.app.copy_text(table_text(D)[0])
        self.s.say("Copied %d rows to the clipboard.", len(D))

    def export_tracks(self, folder: str = "") -> list:
        K = self.s.tracks
        if K is None:
            self.alert("There are no final fits to export yet.", "Nothing to export")
            return []
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Where should the peak parameters go?")
            if not folder:
                return []
        try:
            K.names = dict(self.s.peak_names)
            files = K.write(folder, flags=False)
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Export failed")
            return []
        self.s.say("Wrote %d file(s) to %s: every peak's parameters, and one file per peak.", len(files),
                   folder)
        return files

    def continue_to_physics(self) -> None:
        """Physics opens on the Klemens tab with this peak and quantity chosen."""
        self.app.show_stage("physics")
        terms = self.selected_terms()
        if not terms:
            return
        ph = self.app.stages["physics"]
        ph.ensure_built()
        ph.choose(terms[0], self.qty.currentData() or "Centre")
        self.s.say("Physics: %s", self.s.peak_name(terms[0]))
