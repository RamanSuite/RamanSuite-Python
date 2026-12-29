"""Stage 1: find and read the files, check the metadata (DataStage.m, Cleaning.m).

    +- Load ----------------------+  +- Spectra -----------------------------+
    | Folder [......]  Browse     |  | Show [..]          Colour by [..]     |
    | Pattern [..]  [ ] Recursive |  | Offset [..]        Normalise [..]     |
    | Sort by [..]  [ ] Regrid    |  | Background interval  lo  hi           |
    | [        Scan folder      ] |  |              the spectra              |
    +- Spectra and metadata ------+  +---------------------------------------+
    | the editable metadata table |
    +- Load report ---------------+
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout, QInputDialog, QMessageBox,
                               QProgressDialog, QSizePolicy, QWidget)

from ramansuite import clean
from ramansuite.correct import normalize
from ramansuite.io import scan_folder

from .. import theme
from .. import widgets as W
from ..stage import Stage, deferred


class DataStage(Stage):
    key = "data"
    title = "Data"

    def build(self) -> None:
        """The Data workspace (DataStage.build): Load, Spectra and metadata and
        the Load report on the left, each as tall as what it holds; the
        Spectra card on the right."""
        self.include = np.zeros(0, bool)
        self.meta_all = False
        self.clean_undo: list = []
        self.norm_previous = "none"
        left = QWidget()
        lv = W.vbox(left, spacing=8)

        # ---- Load ---------------------------------------------------------------
        load = W.Card("Load")
        load.setFixedHeight(188)
        g = W.grid(load.body, margins=(10, 8, 10, 8), spacing=6)
        g.setColumnMinimumWidth(0, 70)
        g.addWidget(W.label("Folder"), 0, 0)
        self.folder = self.ctrl("folder", W.line_edit(placeholder="the folder the spectra are in"))
        g.addWidget(self.folder, 0, 1)
        b = W.button("Browse", self.pick_folder)
        b.setFixedWidth(96)
        g.addWidget(b, 0, 2)
        g.addWidget(W.label("Pattern"), 1, 0)
        self.pattern = self.ctrl("pattern", W.line_edit("*.txt"))
        g.addWidget(self.pattern, 1, 1)
        self.recursive = self.ctrl("recursive", W.check("Recursive", tip="Look in the folders inside it too"))
        g.addWidget(self.recursive, 1, 2)
        g.addWidget(W.label("Sort by"), 2, 0)
        self.sortby = self.ctrl("sortby", W.combo(["(none)"], fn=self.on_sort))
        g.addWidget(self.sortby, 2, 1)
        self.regrid = self.ctrl("regrid", W.check("Regrid", tip="Put every spectrum on one common x axis"))
        g.addWidget(self.regrid, 2, 2)
        b = W.button("Scan folder", self.do_scan, primary=True)
        b.setFixedHeight(30)
        g.addWidget(b, 3, 0, 1, 3)
        for r in range(3):
            g.setRowMinimumHeight(r, 28)
        g.setColumnStretch(1, 1)
        g.setColumnMinimumWidth(2, 96)
        self.report_btn = load.add_tool("Report", self.toggle_report, icon="file-text",
                                        tip="What was read from each file, and what was skipped and why")
        load.add_tool("", self.show_rules, icon="settings",
                      tip="Metadata rules...\nHow each variable is read from the file names")
        self.cond_btn = load.add_tool("Conditions", self.show_conditions, icon="clipboard-list",
                                      tip="Measurement conditions: laser, grating, filter, acquisition")
        lv.addWidget(load)

        # ---- Spectra and metadata: edge to edge, the tools in the header --------------------
        meta = W.Card("Spectra and metadata")
        mv = W.vbox(meta.body)
        self.meta_table = W.Table(min_rows=3, max_rows=18)
        self.meta_table.setToolTip("Read from the file names; every cell can be edited. "
                                   "Include decides which spectra take part.")
        self.meta_table.setFrameShape(QFrame.NoFrame)
        self.meta_table.model_.edited.connect(self.on_meta_edit)
        self.meta_table.selectionModel().selectionChanged.connect(lambda *_: self.on_select())
        mv.addWidget(self.meta_table)
        self.meta_tools = W.TableTools(self.meta_table, app=self.app, card=meta, pop_out=False, buttons=[
            ("Tick all", lambda: self.tick_all(True), "Include every spectrum again", "check-all"),
            ("Untick all", lambda: self.tick_all(False),
             "Clear every tick, then tick just the ones you want to look at", "uncheck-all"),
            ("Columns", self.toggle_columns, "Every column, or just the name and the series variable",
             "table")])
        lv.addWidget(meta)
        self.meta_card = meta

        self.report_card = W.Card("Load report")
        rv = W.vbox(self.report_card.body)
        self.report_table = W.Table(min_rows=2, max_rows=10)
        self.report_table.setProperty("html", True)
        self.report_table.setProperty("empty", "Scan a folder to see what was read")
        self.report_table.setFrameShape(QFrame.NoFrame)
        rv.addWidget(self.report_table)
        W.TableTools(self.report_table, app=self.app, card=self.report_card, title="Load report", pop_out=True)
        self.report_card.setVisible(False)
        lv.addWidget(self.report_card)
        lv.addStretch(1)

        # ---- Spectra ---------------------------------------------------------------
        spec = W.Card("Spectra")
        sv = W.vbox(spec.body, margins=(10, 8, 10, 8), spacing=6)
        muted = dict(muted=True, bold=True)

        def row():
            w = QWidget()
            h = QGridLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setHorizontalSpacing(8)
            h.setColumnMinimumWidth(0, 80)
            h.setColumnMinimumWidth(2, 80)
            h.setColumnStretch(1, 1)
            h.setColumnStretch(3, 1)
            w.setFixedHeight(28)
            sv.addWidget(w)
            return h

        t1 = row()
        t1.addWidget(W.label("Show", **muted), 0, 0)
        self.show_which = self.ctrl("showWhich", W.combo(["ticked only", "all"], fn=self.refresh_plot,
                                                         tip="Draw every spectrum, or only the rows still "
                                                             "ticked in the metadata table"))
        t1.addWidget(self.show_which, 0, 1)
        t1.addWidget(W.label("Colour by", **muted), 0, 2)
        self.colorby = self.ctrl("colorby", W.combo(["(none)"], fn=self.on_colour_by,
                                                    tip="Colour each spectrum by the value of a variable. "
                                                        "Choose Pressure, a field or your own to type its "
                                                        "values in."))
        t1.addWidget(self.colorby, 0, 3)
        t2 = row()
        t2.addWidget(W.label("Offset", **muted), 0, 0)
        self.offset = self.ctrl("offset", W.spin(0, 0, 1e12, step=50, decimals=0, fn=self.refresh_plot,
                                                 tip="Lift each spectrum above the last, to see them apart "
                                                     "(a preview)"))
        self.offset.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        t2.addWidget(self.offset, 0, 1)
        t2.addWidget(W.label("Normalise", **muted), 0, 2)
        self.normalize = self.ctrl("normalize", W.combo(
            ["none", "max", "background level"], data=["none", "max", "region"], fn=self.on_norm,
            tip="none: as measured.\nmax: divide each spectrum by its own maximum.\n"
                "background level: divide by the mean over a background range you choose."))
        t2.addWidget(self.normalize, 0, 3)
        # The background interval, shown while background level is the normalisation.
        self.bg_row = QWidget()
        self.bg_row.setFixedHeight(28)
        bh = W.hbox(self.bg_row, spacing=6)
        bh.addWidget(W.label("Background interval (cm⁻¹)", muted=True))
        self.bg_lo = self.ctrl("bgLo", W.spin(0, -1e9, 1e9, decimals=4, buttons=False,
                                              tip="Low end of the background range, in the abscissa's "
                                                  "own units"))
        self.bg_hi = self.ctrl("bgHi", W.spin(0, -1e9, 1e9, decimals=4, buttons=False,
                                              tip="High end of the background range"))
        bh.addWidget(self.bg_lo, 1)
        bh.addWidget(self.bg_hi, 1)
        self.bg_pick_btn = self.ctrl("bgPick", W.button(
            "Pick", lambda: self.bg_pick.show(self.bg_pick_btn.isChecked()), checkable=True,
            tip="Then drag across a featureless stretch of the plot to set the background range"))
        self.bg_pick_btn.setFixedSize(56, 26)        # inside the 28 px row, edges and all
        bh.addWidget(self.bg_pick_btn)
        b = W.button("Range...", self.choose_background_range, tip="Choose the background range")
        b.setFixedSize(84, 26)
        bh.addWidget(b)
        sv.addWidget(self.bg_row)
        self.plot = W.Plot(title="No data loaded")
        sv.addWidget(self.plot, 1)
        self.bg_pick = W.RangePicker(self.plot, self.bg_lo, self.bg_hi, on_change=self.refresh_plot)
        spec.add_tool("Offset", lambda: self.save_variant("offset"), icon="save",
                      tip="Save offset\nWrite the offset spectra to 01 Raw Data/data offset")
        spec.add_tool("Normalised", lambda: self.save_variant("norm"), icon="save",
                      tip="Save normalised\nWrite the normalised spectra to 01 Raw Data/normalized/"
                          "<max or background>, with an offset subfolder when an offset is set")
        spec.add_tool("Save all variants", lambda: self.save_variant("all"), icon="save", primary=True,
                      tip="The data folder, and every variant the controls above describe")
        self.split(left, spec, 440)
        self.update_norm_controls()

    # =====================================================================================
    #  Loading
    # =====================================================================================
    def pick_folder(self) -> None:
        start = self.folder.text()
        if not start or not Path(start).is_dir():
            start = str(Path.cwd())
        f = QFileDialog.getExistingDirectory(self, "Folder of spectra", start)
        if not f:
            return
        self.folder.setText(f)
        # Looking inside the folder is not free (a network share, thousands of
        # files): hold the user off while it looks, then say what is in there,
        # so pressing Scan is not a guess
        dlg = W.busy_dialog(self, f"Looking in {f} ...", "Reading the folder")
        try:
            n = self.count_matching(f)
        except OSError:
            n = -1          # unreadable, or gone between choosing and looking
        finally:
            dlg.close()
        pat = self.pattern.text()
        if n < 0:
            self.s.say("Could not read %s.", f)
        elif n == 0:
            self.s.say("No files matching %s in %s · check the pattern, or tick Recursive.", pat, f)
        else:
            self.s.say("%d file(s) matching %s in %s. Press Scan folder to read them.", n, pat, f)

    def count_matching(self, folder: str) -> int:
        """How many files the current pattern would pick up (countMatching):
        the same pattern and Recursive tick Scan folder will use."""
        pat = self.pattern.text() or "*.txt"
        it = Path(folder).rglob(pat) if self.recursive.isChecked() else Path(folder).glob(pat)
        return sum(1 for p in it if p.is_file())

    def do_scan(self) -> None:
        folder = self.folder.text().strip()
        if not folder or not Path(folder).is_dir():
            self.alert("Pick a folder first.", "No folder")
            return
        dlg = W.busy_dialog(self, "Reading spectra...", "Scanning")
        try:
            S, rep = scan_folder(folder, pattern=self.pattern.text() or "*.*",
                                 recursive=self.recursive.isChecked(), rules=self.s.rules,
                                 regrid=self.regrid.isChecked())
        except Exception as e:  # noqa: BLE001
            dlg.close()
            self.alert(str(e), "Scan failed")
            return
        finally:
            dlg.close()
        self.adopt(S, rep, folder=folder)
        n_skip = int((rep["Status"] != "ok").sum()) if "Status" in rep.columns else 0
        note = f"; {n_skip} file(s) skipped, see the load report" if n_skip else ""
        self.s.say("Loaded %d spectra from %s%s", self.s.raw.n_spectra, folder, note)
        if not self.s.auto_save:
            return
        if self.s.project is None:
            self.s.say("Loaded %d spectra, not saved yet: File > New project picks the folder "
                       "they are kept in.", self.s.raw.n_spectra)
        else:
            self.save_variant("all")

    def adopt(self, S, rep=None, *, folder: str = "") -> None:
        self.s.adopt_raw(S, folder=folder)
        if rep is None or rep.empty:
            rep = pd.DataFrame({"File": list(self.s.raw.meta.get("Name", [])), "Status": "ok"})
        self.report_table.set_frame(rep)
        self.refresh_report_button()

    def on_session(self, what, value) -> None:
        if what in ("raw", "restored"):
            S = self.s.raw
            self.include = np.ones(S.n_spectra, bool) if S is not None else np.zeros(0, bool)
            self.s.include = self.include
            self.fill_pickers()
            self.show_meta_table()
            self.refresh_plot()
            self.refresh_conditions_button()
        elif what == "project":
            self.refresh_conditions_button()

    def on_sort(self) -> None:
        v = self.sortby.currentText()
        if self.s.raw is None or v == "(none)":
            return
        self.s.raw = self.s.raw.sort_by(v)
        self.s.working = self.s.raw
        self.s.sources.register("raw.data", self.s.raw)
        self.show_meta_table()
        self.refresh_plot()

    # =====================================================================================
    #  The metadata table
    # =====================================================================================
    def show_meta_table(self) -> None:
        S = self.s.raw
        if S is None:
            self.meta_table.set_frame(pd.DataFrame())
            return
        T = S.meta.copy()
        cols = list(T.columns)
        head = [c for c in ("Name",) if c in cols]
        tail = [c for c in ("Source",) if c in cols]
        T = T[head + [c for c in cols if c not in head + tail] + tail]
        if not self.meta_all:
            keep = head + [c for c in T.columns if c not in head + tail and _varies(T[c])]
            sv = self.s.series_var()
            if sv and sv not in keep:
                keep.append(sv)
            T = T[[c for c in T.columns if c in keep]]
        if self.include.size != len(T):
            self.include = np.ones(len(T), bool)
            self.s.include = self.include
        T.insert(0, "Include", self.include.copy())
        self.meta_table.set_frame(T, editable=[c for c in T.columns if c != "Source"])
        # Short form: the name takes the room, each value a fixed width.
        hd = self.meta_table.horizontalHeader()
        hd.setStretchLastSection(False)
        self.meta_table.setColumnWidth(0, 55)
        if not self.meta_all and T.shape[1] >= 3:
            from PySide6.QtWidgets import QHeaderView
            hd.setSectionResizeMode(1, QHeaderView.Stretch)
            for c in range(2, T.shape[1]):
                hd.setSectionResizeMode(c, QHeaderView.Interactive)
                self.meta_table.setColumnWidth(c, 90)
        else:
            from PySide6.QtWidgets import QHeaderView
            for c in range(T.shape[1]):
                hd.setSectionResizeMode(c, QHeaderView.Interactive)
            hd.setStretchLastSection(True)

    def toggle_columns(self) -> None:
        self.meta_all = not self.meta_all
        self.show_meta_table()
        self.s.say("Metadata: every column." if self.meta_all else "Metadata: name and series variable.")

    def tick_all(self, tf: bool) -> None:
        if self.s.raw is None:
            return
        self.include[:] = tf
        self.show_meta_table()
        self.refresh_plot()
        self.s.say("All %d spectra ticked." % self.include.size if tf
                   else "All spectra unticked: tick the ones you want on the plot.")

    def on_meta_edit(self, row: int, var: str, new, old) -> None:
        S = self.s.raw
        if S is None:
            return
        if var == "Include":
            self.include[row] = bool(new)
            self.s.include = self.include
            if self.show_which.currentText() == "ticked only":
                self.refresh_plot()
            return
        try:
            col = S.meta[var]
            if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
                S.meta.loc[S.meta.index[row], var] = float(new)
            else:
                S.meta.loc[S.meta.index[row], var] = new
        except Exception as e:  # noqa: BLE001
            self.meta_table.model_.df.iat[row, list(self.meta_table.df.columns).index(var)] = old
            self.alert(f"{var} does not take that value: {e}", "Could not set it")
            return
        self.s.sources.register("raw.data", S)
        if var in ("Temperature", self.colorby.currentText()):
            self.refresh_plot()
        self.s.say("%s of spectrum %d is now %s. Anything already corrected or fitted was made with "
                   "the old value; run it again to use this one.", var, row + 1, new)

    def on_select(self) -> None:
        rows = self.meta_table.selected_rows()
        if rows and self.app.stages["fit"].built:
            self.app.stages["fit"].select_spectrum(rows[0])

    def included(self) -> np.ndarray:
        return np.flatnonzero(self.include) if self.include.size else np.zeros(0, int)

    # =====================================================================================
    #  The plot
    # =====================================================================================
    def fill_pickers(self) -> None:
        S = self.s.raw
        if S is None:
            return
        nums = [v for v in S.vars if pd.api.types.is_numeric_dtype(S.meta[v])
                and not pd.api.types.is_bool_dtype(S.meta[v])
                and np.any(np.isfinite(S.meta[v].to_numpy(float)))]
        W.set_items(self.sortby, ["(none)"] + nums)
        self.refresh_colour_items()
        if "Temperature" in nums:
            for c in (self.sortby, self.colorby):
                c.blockSignals(True)
                W.set_combo(c, "Temperature")
                c.blockSignals(False)

    # ---- colour by (DataStage.refreshColourItems, onColourBy) ------------------------------
    def refresh_colour_items(self) -> None:
        """Every numeric variable the spectra have, then the measured variables
        they do not have yet, and one of your own: choosing one of those asks
        for its value spectrum by spectrum, then colours by it."""
        from ramansuite.util import variables as V
        d = self.colorby
        old = d.currentData()
        items, data = ["(none)"], ["(none)"]
        have = []
        S = self.s.raw
        if S is not None and not S.meta.empty:
            for v in S.vars:
                col = S.meta[v]
                if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col) \
                        and np.isfinite(col.to_numpy(float)).any():
                    have.append(v)
        for v in have:
            items.append(V.label(v, self.s.custom_vars))
            data.append(v)
        for k in V.known():
            if k["Var"] in have:
                continue
            items.append(f"{k['Label']} ({k['Unit']}): add values...")
            data.append("add:" + k["Var"])
        items.append("Your own variable...")
        data.append("add:")
        d.blockSignals(True)
        W.set_items(d, items, data=data, keep=False)
        W.set_combo(d, old if old in have else "(none)")
        d.blockSignals(False)

    def colour_var(self) -> str:
        v = self.colorby.currentData()
        return "" if not v or v == "(none)" or str(v).startswith("add:") else str(v)

    def on_colour_by(self) -> None:
        v = str(self.colorby.currentData() or "")
        if not v.startswith("add:"):
            self.refresh_plot()
            return
        prev = getattr(self, "_colour_prev", "(none)")
        self.colorby.blockSignals(True)
        W.set_combo(self.colorby, prev)
        self.colorby.blockSignals(False)
        if self.s.raw is None:
            self.alert("Load some spectra first.", "No spectra")
            return
        var = self.app.define_variable(v[4:])
        if var:
            self.show_meta_table()
            self.refresh_colour_items()
            W.set_combo(self.colorby, var)
            self.refresh_plot()

    # ---- normalisation and the background range ------------------------------------------
    def update_norm_controls(self) -> None:
        """The background range is shown only for background level; normalised
        spectra are of order 1, so the offset steps by 0.1 then, not 50."""
        on = self.normalize.currentData() == "region"
        self.bg_row.setVisible(on)
        self.bg_pick.show(on)
        if not on and self.bg_pick_btn.isChecked():
            self.bg_pick_btn.setChecked(False)
        self.offset.setSingleStep(50 if self.normalize.currentData() == "none" else 0.1)

    def on_norm(self) -> None:
        self.update_norm_controls()
        if self.normalize.currentData() == "region":
            # asked only when chosen by hand: a project reopening puts back
            # its saved range with it
            if not getattr(self.app, "restoring", False) and self.app.interactive:
                self.choose_background_range()
        else:
            self.norm_previous = self.normalize.currentData()
        self.refresh_plot()

    def data_span(self):
        S = self.s.raw
        if S is None or S.n_spectra == 0:
            return math.nan, math.nan
        lo = min(float(np.nanmin(S.get(k).x)) for k in range(S.n_spectra))
        hi = max(float(np.nanmax(S.get(k).x)) for k in range(S.n_spectra))
        return lo, hi

    def choose_background_range(self) -> None:
        """A small window for the background range (DataStage.chooseBackgroundRange):
        type the two ends, or Pick on the plot; Cancel without a range goes back
        to the normalisation set before."""
        from PySide6.QtWidgets import QDialog
        lo, hi = self.bg_lo.value(), self.bg_hi.value()
        span = self.data_span()
        if hi <= lo and all(math.isfinite(v) for v in span):
            lo, hi = span[0], span[0] + 0.1 * (span[1] - span[0])
        d = QDialog(self)
        d.setWindowTitle("Background range")
        d.setModal(True)
        d.resize(420, 200)
        g = W.grid(d, margins=(10, 10, 10, 10), spacing=8)
        # (Theme.quiet: "Each spectrum is divided by its mean over this range. Choose a
        # stretch with no peaks." is not on the panel)
        unit = "cm⁻¹"
        if self.s.raw is not None and self.s.raw.n_spectra:
            from ramansuite.figures import x_label
            unit = x_label(self.s.raw.x_unit, text=True)
        g.addWidget(W.label("from"), 1, 0)
        e_lo = W.spin(lo, -1e12, 1e12, decimals=6, buttons=False)
        g.addWidget(e_lo, 1, 1)
        t = W.label("to")
        t.setAlignment(Qt.AlignCenter)
        g.addWidget(t, 1, 2)
        e_hi = W.spin(hi, -1e12, 1e12, decimals=6, buttons=False)
        g.addWidget(e_hi, 1, 3)
        g.addWidget(W.label(unit, muted=True), 1, 4)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        have = (f"The data run from {span[0]:.4g} to {span[1]:.4g} {unit}."
                if all(math.isfinite(v) for v in span) else "")
        g.addWidget(W.label(have, muted=True), 2, 0, 1, 5)
        bw = QWidget()
        bh = W.hbox(bw)
        result = {"how": "cancel"}

        def use():
            if e_hi.value() <= e_lo.value():
                QMessageBox.warning(d, "Range", "The range needs from < to.")
                return
            result["how"] = "use"
            d.accept()

        def pick():
            result["how"] = "pick"
            d.accept()

        bh.addWidget(W.button("Use this range", use, primary=True), 1)
        bh.addWidget(W.button("Pick on the plot", pick,
                              tip="Close this and drag across the spectra behind it"), 1)
        bh.addWidget(W.button("Cancel", d.reject), 1)
        g.addWidget(bw, 3, 0, 1, 5)
        if self.app.interactive:
            d.exec()
        else:
            self._range_dialog = d          # tests and scripts drive it
            d.show()
            return
        if result["how"] == "use":
            self.bg_lo.setValue(e_lo.value())
            self.bg_hi.setValue(e_hi.value())
            self.refresh_plot()
        elif result["how"] == "pick":
            self.refresh_plot()
            self.bg_pick_btn.setChecked(True)
            self.bg_pick.show(True)
            self.s.say("Drag across a featureless stretch of the plot to set the background range.")
        elif self.bg_hi.value() <= self.bg_lo.value():
            prev = self.norm_previous if self.norm_previous in ("none", "max") else "none"
            self.normalize.blockSignals(True)
            W.set_combo(self.normalize, prev)
            self.normalize.blockSignals(False)
            self.update_norm_controls()
            self.refresh_plot()

    def background_region(self):
        a, b = self.bg_lo.value(), self.bg_hi.value()
        return (a, b) if b > a else None

    def normalized_set(self, S, method: str):
        if method == "none":
            return S
        if method == "region":
            r = self.background_region()
            if r is None:
                raise ValueError("Background normalisation divides by the mean over a range, so it "
                                 "needs one. Type the range, or drag across a featureless stretch.")
            return normalize(S, method="region", region=r)
        return normalize(S, method=method)

    @deferred("plot")
    def refresh_plot(self) -> None:
        """SpectrumSet.plotAll on the Data plot: everything, or what is ticked;
        normalised and offset as previews; coloured by a variable with its bar."""
        if not self.built:
            return
        p = self.plot
        S = self.s.raw
        p.clear_all()
        if S is None or S.n_spectra == 0:
            p.setTitle("No data loaded")
            return
        shown = np.arange(S.n_spectra)
        if self.show_which.currentText() == "ticked only":
            shown = self.included()
            if shown.size == 0:
                p.setTitle("Nothing ticked")
                return
        norm = self.normalize.currentData()
        waiting = norm == "region" and self.background_region() is None
        if norm != "none" and not waiting:
            try:
                S = self.normalized_set(S, norm)
            except Exception as e:  # noqa: BLE001
                self.s.say("Could not normalise: %s", e)
                waiting = True
        if norm != "none" and not waiting:
            self.s.sources.register("raw.norm", S)
        else:
            self.s.sources.forget("raw.norm")
        Vs = S.subset(shown) if shown.size < S.n_spectra else S
        cb = self.colour_var()
        cols, bar = W.line_colours(Vs, cb)
        off = self.offset.value()
        for i in range(Vs.n_spectra):
            s = Vs.get(i)
            p.line(s.x, s.y + i * off, colour=cols[i], width=1.1)
        self.bg_pick.reattach()
        from ramansuite.figures import x_label, y_label
        p.labels(_unicode_label(x_label(S.x_unit)), _unicode_label(y_label(S.y_unit)))
        p.colorbar(bar)
        p.nice_range()
        self.note_colours(Vs, cb)
        ttl = self.s.sample_name()
        if shown.size < self.s.raw.n_spectra:
            ttl += f"  ·  {shown.size} of {self.s.raw.n_spectra} shown"
        if waiting:
            ttl += "  ·  choose a background range"
        p.setTitle(ttl or None)

    def note_colours(self, Vs, cb: str) -> None:
        """Say so when the colour cannot tell spectra apart."""
        if not cb or cb not in Vs.vars:
            return
        col = Vs.meta[cb]
        if not pd.api.types.is_numeric_dtype(col):
            return
        v = col.to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            self.s.say("No spectrum has a value for %s, so they are all grey. Type the values into "
                       "the table.", cb)
        elif v.min() == v.max():
            self.s.say("Every spectrum has %s = %g, so they share one colour.", cb, v[0])

    # =====================================================================================
    #  Saving the display variants
    # =====================================================================================
    def save_variant(self, which: str) -> list:
        """One of the raw folders, or all of them (ProjectIO.saveRawVariant):
        "data", "offset", "norm", "normOffset" or "all"."""
        if self.s.project is None:
            self.alert("There is no project yet. File > New project chooses the folder everything "
                       "is written to.", "No project")
            return []
        S = self.s.raw
        if S is None:
            return []
        off = self.offset.value()
        norm = self.normalize.currentData()
        if which in ("offset", "normOffset") and off <= 0:
            self.alert("The offset is 0, so the offset folder would be a copy of the data folder. "
                       "Set an offset first.", "Nothing to offset")
            return []
        if which in ("norm", "normOffset") and norm == "none":
            self.alert("Normalise is set to none. Choose a convention first.", "Nothing to normalise")
            return []
        want_norm = which in ("norm", "normOffset") or (which == "all" and norm != "none")
        N = self.normalized_set(S, norm) if want_norm else None
        # Where the spectra first came from: after a reopen the folder box names
        # the project's own copy, and the original is kept from the settings.
        origin = self.folder.text()
        try:
            if Path(origin).resolve() == Path(self.s.project.folder("raw.data")).resolve():
                old = self.s.project.load_settings("raw")
                origin = str(old.get("Folder", origin))
        except (OSError, ValueError):
            pass
        sv = self.s.file_series_var(S)
        base = dict(Folder=origin, Pattern=self.pattern.text(), Recursive=self.recursive.isChecked(),
                    Regrid=self.regrid.isChecked(), SortBy=self.sortby.currentText(),
                    Included=int(self.included().size), nSpectra=S.n_spectra, NamedBy=sv,
                    Offset=off, Normalize=norm,
                    BackgroundRange=list(self.background_region() or []))
        return self.s.save_raw_variant(which, offset=off, norm=norm, normalized=N,
                                       region=self.background_region(), base=base)

    # =====================================================================================
    #  Report, rules, conditions
    # =====================================================================================
    def toggle_report(self) -> None:
        """Open the load report's card (as tall as its rows), or close it."""
        self.report_card.setVisible(not self.report_card.isVisible())
        self.refresh_report_button()

    def refresh_report_button(self) -> None:
        """"Report · 2", amber while any file was skipped or misread; "Report ✓"
        when every file was read (DataStage.refreshReportButton)."""
        b = self.report_btn
        T = self.report_table.df
        what = "Hide" if self.report_card.isVisible() else "Show"
        n = int((T["Status"].astype(str) != "ok").sum()) if "Status" in T.columns else 0
        if T.empty:
            b.setText("Report")
            b.setToolTip(f"{what} the load report")
            b.setStyleSheet("")
        elif n == 0:
            b.setText("Report ✓")
            b.setToolTip(f"{what} the load report: all {len(T)} files read")
            b.setStyleSheet("")
        else:
            b.setText(f"Report · {n}")
            b.setToolTip(f"{what} the load report: {n} issue{'s' if n != 1 else ''}")
            b.setStyleSheet("color: #9E5C05;")

    def show_rules(self) -> None:
        from ..dialogs import RulesDialog
        d = RulesDialog(self.app, self.s.rules, self.folder.text(), self.pattern.text(),
                        self.recursive.isChecked())
        if not d.exec():
            return
        # put the edited rules in force, and offer a rescan (applyRules)
        self.s.rules = d.rules
        self.s.say("%d rule(s) in force.", len(d.rules.rules))
        if self.s.raw is None or not self.app.interactive:
            return
        from PySide6.QtWidgets import QMessageBox
        m = QMessageBox(QMessageBox.Question, "Rescan",
                        "Rules only take effect when the files are read again. Rescan the folder now?",
                        parent=self)
        now = m.addButton("Rescan now", QMessageBox.AcceptRole)
        m.addButton("Later", QMessageBox.RejectRole)
        m.setDefaultButton(now)
        m.exec()
        if m.clickedButton() is now:
            self.do_scan()

    def show_conditions(self, required: bool = False) -> bool:
        from ..dialogs import ConditionsDialog
        d = ConditionsDialog(self.app, self.s.conditions_table(), required=required)
        if not d.exec():
            return False
        if True:
            T = d.table()
            self.s.conditions = T[T["Value"].astype(str).str.strip() != ""].reset_index(drop=True)
            self.s.save_conditions()
            self.refresh_conditions_button()
            self.refresh_plot()
            if self.s.project is None:
                self.s.say("Conditions noted. They are written into the project as soon as there is one.")
            else:
                n = int((self.s.conditions["Value"].astype(str).str.strip() != "").sum())
                self.s.wrote(self.s.project.root, "Measurement conditions saved (%d field(s)).", n)
        return True

    def refresh_conditions_button(self) -> None:
        """Say on the button whether they are done: "Conditions · 7", amber."""
        if not self.built:
            return
        n = len(self.s.missing_conditions())
        b = self.cond_btn
        if n == 0:
            b.setText("Conditions")
            b.setStyleSheet("")
        else:
            b.setText(f"Conditions · {n}")
            b.setStyleSheet("color: #BF5900;")
        b.setToolTip("Measurement conditions: laser, grating, filter, acquisition"
                     + (f" ({n} to fill)" if n else ""))

    # =====================================================================================
    #  Cleaning (Cleaning.m)
    # =====================================================================================
    def clean(self, what: str) -> None:
        S = self.s.raw
        if S is None:
            self.alert("Load some spectra first.")
            return
        try:
            if what == "cosmic":
                thr, ok = QInputDialog.getDouble(self, "Remove cosmic rays",
                                                 "Threshold (robust standard deviations)", 5, 1, 100, 1)
                if not ok:
                    return
                out, found = clean.cosmic(S, threshold=thr)
                msg = f"{len(found)} spike(s) removed"
            elif what == "delete":
                txt, ok = QInputDialog.getText(self, "Delete points", "Range to delete, lo hi (cm⁻¹)")
                if not ok or not txt.strip():
                    return
                lo, hi = (float(v) for v in txt.replace(",", " ").split()[:2])
                out = clean.delete_points(S, (lo, hi))
                msg = f"points between {lo:g} and {hi:g} bridged"
            elif what == "stitch":
                out, info = clean.stitch(S)
                msg = f"stitched into {out.n_spectra} spectra"
            else:
                return
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Cleaning failed")
            return
        self.clean_undo.append(S)
        self.s.adopt_raw(out)
        self.s.say("Cleaning: %s. Data cleaning > Undo takes it back.", msg)

    def undo_clean(self) -> None:
        if not self.clean_undo:
            self.s.say("Nothing to undo.")
            return
        self.s.adopt_raw(self.clean_undo.pop())
        self.s.say("The last cleaning was undone.")


def _unicode_label(s: str) -> str:
    """A TeX axis label as plain text: "Raman shift (cm^{-1})" -> "Raman shift (cm⁻¹)"."""
    return W.tex_text(s)


def _varies(col) -> bool:
    v = col.dropna()
    if pd.api.types.is_numeric_dtype(col):
        v = v[np.isfinite(v.to_numpy(float))]
    else:
        v = v.astype(str)
        v = v[v.str.len() > 0]
    return v.nunique() > 1
