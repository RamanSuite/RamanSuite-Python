"""Stage 3: build a model, fit one spectrum, then fit them all (FitStage.m,
ParamGrid.m, RangePicker.m, PeakDrag.m).

One model is shared by every spectrum. Fitting replaces its values with the
solution, so selecting another spectrum starts from the last answer. Seed
from data restarts it from the spectrum on screen.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pyqtgraph as pg
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFrame, QGridLayout, QHeaderView,
                               QInputDialog, QLabel, QMessageBox, QProgressDialog, QSizePolicy, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QWidget)

from ramansuite.fit import (FitCancelled, Model, Monitor, auto_bounds, auto_model, fit_set,
                            fit_spectrum, seed_shape)
from ramansuite.model import library
from ramansuite.model.library import get as library_get
from ramansuite.util import mlab

from .. import theme
from .. import widgets as W
from ..session import label_for
from ..stage import Stage, deferred


class FitStage(Stage):
    key = "fit"
    title = "Fit"

    def build(self) -> None:
        """The Fit workspace (FitStage.build):

            Source [....] Folder...   Spectrum [....]   Range [ ][ ] Pick Full
          +-------------------------+-------------------------------------+
          | Model | Fit options |   |  Spectrum and residual              |
          | Batch | Results | Snap. |                                     |
          +-------------------------+-------------------------------------+
          | Parameters:  Peaks                | Background and continuum   |
          +-------------------------------------+---------------------------+
          Fit spectrum  Fit all  Save progress  Final save...  Fit tree   R²  Details
        """
        self.model_before = None
        self.refine_note = ""
        self.selected_term = ""
        self.sel_param = ""
        self.custom_order: list[int] = []
        # what Auto-model looks for, remembered between its windows (AutoOpts)
        self.auto_opts = dict(Sigma=3.0, Shoulders=True, MaxPeaks=math.inf, Shape="lorentzian",
                              Background="linear")
        self.term_colors: dict = {}
        self.params_shown = True
        self.focused = False
        self.info_sel = None
        self.info_run = None
        c = theme.colors()
        lay = W.vbox(self, spacing=6)

        # ---- what is fitted -------------------------------------------------------------
        src = QFrame()
        src.setObjectName("card")
        src.setFixedHeight(38)
        sg = W.hbox(src, margins=(10, 4, 10, 4), spacing=6)
        sg.addWidget(W.label("Source", muted=True, bold=True))
        self.source = self.ctrl("fitSource", W.combo(["(no data)"], fn=self.on_source))
        sg.addWidget(self.source, 14)
        sg.addWidget(W.button("Folder...", self.pick_source_folder,
                              tip="Fit a folder of spectra that is not one of this project's own stages"))
        sg.addSpacing(12)
        sg.addWidget(W.label("Spectrum", muted=True, bold=True))
        self.spectrum = self.ctrl("fitSpectrum", W.combo(["(no data)"], fn=self.on_spectrum))
        sg.addWidget(self.spectrum, 12)
        sg.addSpacing(12)
        sg.addWidget(W.label("Range (cm⁻¹)", muted=True, bold=True))
        self.lo = self.ctrl("fitLo", W.spin(0, -1e9, 1e9, buttons=False))
        self.hi = self.ctrl("fitHi", W.spin(0, -1e9, 1e9, buttons=False))
        for w in (self.lo, self.hi):
            w.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            sg.addWidget(w, 5)
        self.fit_pick = self.ctrl("fitPick", W.button(
            "Pick", lambda: self.range_pick.arm(self.fit_pick.isChecked()), checkable=True,
            tip="Then drag across the plot to set the range the fit will use"))
        self.fit_pick.setFixedWidth(46)
        sg.addWidget(self.fit_pick)
        b = W.button("Full", self.full_range, tip="The whole spectrum")
        b.setFixedWidth(42)
        sg.addWidget(b)
        lay.addWidget(src)

        # ---- the inspector and the plot, over the parameters -------------------------------
        self.vsplit = QSplitter(Qt.Vertical)
        self.vsplit.setChildrenCollapsible(False)
        self.top = QSplitter(Qt.Horizontal)
        self.top.setChildrenCollapsible(False)
        insp = QFrame()
        insp.setObjectName("card")
        iv = W.vbox(insp, margins=(1, 1, 1, 1))
        self.tabs = QTabWidget()
        self.tabs.setObjectName("cardTabs")       # the card draws the edge, not the tabs too
        self.tabs.setDocumentMode(False)
        iv.addWidget(self.tabs)
        self.ctrl("fitTabs", self.tabs)
        self.tabs.addTab(self._model_tab(), "Model")
        self.tabs.addTab(self._options_tab(), "Fit options")
        self.tabs.addTab(self._batch_tab(), "Batch")
        self.tabs.addTab(self._results_tab(), "Results")
        self.tabs.addTab(self._snapshots_tab(), "Snapshots")
        self.top.addWidget(insp)
        self.top.addWidget(self._plot_card())
        self.top.setStretchFactor(1, 1)
        self.top.setSizes([380, 1000])
        self.first_sizes(self.top, 380)
        self.vsplit.addWidget(self.top)
        self.vsplit.addWidget(self._params_card())
        self.vsplit.setStretchFactor(0, 1)
        self.vsplit.setStretchFactor(1, 0)
        self.vsplit.splitterMoved.connect(lambda *_: setattr(self, "user_sized", True))
        _orig = self.vsplit.resizeEvent

        def _resized(ev, orig=_orig):
            orig(ev)
            px = getattr(self, "_params_px", 0)
            if px and self.params_shown and not getattr(self, "user_sized", False):
                tot = sum(self.vsplit.sizes())
                if tot > px + 150:
                    self.vsplit.setSizes([tot - px, px])
        self.vsplit.resizeEvent = _resized
        lay.addWidget(self.vsplit, 1)

        # ---- what runs and what keeps it, pinned ---------------------------------------
        act = QFrame()
        act.setObjectName("card")
        act.setFixedHeight(40)
        ag = W.hbox(act, margins=(8, 5, 8, 5), spacing=8)
        for text, fn, tip, w, primary in (
                ("Fit spectrum   F5", self.do_fit, "Fit the model to the spectrum on screen (F5)", 150, True),
                ("Fit all", self.do_fit_all, "Fit every spectrum of the source (Shift+F5); order and seed "
                                             "are in the Batch tab", 110, False),
                ("Save progress", self.save_progress, "Save where you are (every fit so far, the model and "
                                                      "the settings) to carry on later. Partial is fine; the "
                                                      "final set is not touched.", 120, False),
                ("Final save...", self.do_final_fit, "Save the parameters of every fitted spectrum to "
                                                     "03 Fitting/final, the set stages 4 and 5 use. Asks "
                                                     "first.", 120, False)):
            b = W.button(text, fn, primary=primary, tip=tip)
            b.setFixedWidth(w)
            ag.addWidget(b)
        b = W.button("Fit tree", self.show_fit_tree,
                     tip="The final fit and every snapshot fitted over the same spectra, side by side: "
                         "parameters, components and physics")
        W.set_icon(b, theme.icon("tree", "ink"))
        b.setFixedWidth(110)
        ag.addWidget(b)
        ag.addStretch(1)
        self.summary = QLabel("Not fitted yet")
        self.summary.setObjectName("fitSummary")
        ag.addWidget(self.summary)
        self.fit_flag = QLabel("")
        self.fit_flag.setObjectName("fitFlag")
        ag.addWidget(self.fit_flag)
        self.fit_details = W.button("Details...", self.show_fit_details,
                                    tip="Adjusted R^2, RMSE, chi^2, AIC/BIC, points, free parameters, "
                                        "solver, and anything held at a bound")
        self.fit_details.setEnabled(False)
        ag.addWidget(self.fit_details)
        lay.addWidget(act)
        self.clear_summary()
        self.update_run_summary()

    # ---- Model -----------------------------------------------------------------------------
    def _model_tab(self) -> QWidget:
        t = QWidget()
        g = QGridLayout(t)
        g.setContentsMargins(10, 10, 10, 8)
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(6)
        g.setColumnMinimumWidth(0, 78)
        g.setColumnStretch(1, 1)
        peaks = sorted(library(kind="peak"))
        bgs = sorted(library(kind=("background", "continuum")))
        lp = W.label("Peak")
        lp.setFixedHeight(26)
        g.addWidget(lp, 0, 0, Qt.AlignTop)
        self.peak_list = self.ctrl("peakList", W.combo(peaks, "lorentzian",
                                                       tip="The lineshape Add peak uses, and the one a click "
                                                           "on the plot places"))
        # the Peak row and, under it, the resolution row (shown for a shape
        # with a Gaussian width): one cell, so the hidden row takes no room
        peak_cell = QWidget()
        pv = W.vbox(peak_cell, spacing=6)
        ph = W.hbox(spacing=6)
        ph.addWidget(self.peak_list, 1)
        b = W.button("Add peak", self.add_peak, primary=True)
        b.setFixedWidth(104)                 # RowHeight {26, 26, 26, 30, 30, 0, 0, '1x', 28}
        b.setFixedHeight(26)
        ph.addWidget(b)
        pv.addLayout(ph)
        # for a shape with a Gaussian width: the instrument resolution
        self.res_row = QWidget()
        rh = W.hbox(self.res_row, spacing=4)
        rh.addWidget(W.label("wG", tip="Instrument resolution: the Gaussian FWHM every Voigt is given"))
        self.res_wg = self.ctrl("resWG", W.spin(0, 0, 1e6, buttons=False,
                                                tip="Instrument resolution (Gaussian FWHM, cm⁻¹). Every Voigt's "
                                                    "wG is set to it; 0 leaves wG free. Kept with the "
                                                    "measurement conditions."))
        self.res_wg.setFixedWidth(70)
        self.res_wg.editingFinished.connect(lambda: self.on_resolution(self.res_wg.value()))
        rh.addWidget(self.res_wg)
        rh.addWidget(W.label("cm⁻¹", muted=True))
        self.res_fix = self.ctrl("resFix", W.check(
            "fix", True, fn=lambda: self.on_resolution(self.res_wg.value()),
            tip="Hold wG at the resolution during the fit. Untick it to let wG start there and move; "
                "untick one peak's Fix in the grid to free just that one."))
        rh.addWidget(self.res_fix)
        rh.addStretch(1)
        pv.addWidget(self.res_row)
        g.addWidget(peak_cell, 0, 1, 1, 2)
        self.model_grid = g
        self.peak_list.currentIndexChanged.connect(lambda *_: self.sync_resolution())
        self.asked_resolution = False
        g.addWidget(W.label("Background"), 1, 0)
        self.bg_list = self.ctrl("bgList", W.combo(bgs, "linear"))
        g.addWidget(self.bg_list, 1, 1)
        b = W.button("Add background", self.add_background)
        b.setFixedWidth(104)
        b.setFixedHeight(26)
        g.addWidget(b, 1, 2)
        row = QWidget()
        h = W.hbox(row, spacing=6)
        h.addWidget(W.button("Auto-model", self.do_auto_model,
                             tip="Find the peaks in the spectrum and build a model of them"), 1)
        h.addWidget(W.button("Seed from data", self.seed_from_data,
                             tip="Restart every peak's values from the spectrum on screen"), 1)
        for i in range(h.count()):
            h.itemAt(i).widget().setFixedHeight(30)
        g.addWidget(row, 2, 0, 1, 3)
        b = W.button("New component...", self.custom_component,
                     tip="Your own lineshape or background, written as a formula")
        b.setFixedHeight(30)
        g.addWidget(b, 3, 0, 1, 3)
        self.model_info = W.InfoPanel(on_action=self.on_info_action)
        g.addWidget(W.scroller(self.model_info), 4, 0, 1, 3)
        g.setRowStretch(4, 1)
        row = QWidget()
        h = W.hbox(row, spacing=6)
        h.addWidget(W.button("Remove term", self.remove_term, tip="Remove the term whose row is selected"), 1)
        h.addWidget(W.button("Clear model", self.clear_model, tip="Remove every term"), 1)
        for i in range(h.count()):
            h.itemAt(i).widget().setFixedHeight(28)
        g.addWidget(row, 5, 0, 1, 3)
        for r in (0, 1):
            g.setRowMinimumHeight(r, 26)
        self.res_row.setVisible(False)
        return t

    # ---- Fit options --------------------------------------------------------------------------
    def _options_tab(self) -> QWidget:
        t = QWidget()
        t.setToolTip("How a fit runs: these apply to Fit spectrum, Fit all, refine and Fit this peak.")
        g = QGridLayout(t)
        g.setContentsMargins(10, 10, 10, 8)
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(6)
        g.setColumnMinimumWidth(0, 90)
        g.setColumnStretch(1, 1)
        rs = self.update_run_summary
        g.addWidget(W.label("Weights"), 0, 0)
        self.weights = self.ctrl("fitWeights", W.combo(
            ["none", "poisson", "inverse"], fn=rs,
            tip="none; poisson: each point by 1/sqrt(counts); inverse: by 1/|counts|"))
        g.addWidget(self.weights, 0, 1)
        g.addWidget(W.label("Solver"), 1, 0)
        self.solver = self.ctrl("fitSolver", W.combo(["auto", "lsqnonlin", "fminsearch"], fn=rs))
        g.addWidget(self.solver, 1, 1)
        g.addWidget(W.label("Restarts"), 2, 0)
        self.starts = self.ctrl("fitStarts", W.spin(1, 1, 50, integer=True, fn=rs,
                                                    tip="Fit again from perturbed starts and keep the best"))
        self.starts.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        g.addWidget(self.starts, 2, 1)
        g.addWidget(W.label("Bounds"), 3, 0)
        self.bounds = self.ctrl("fitBounds", W.combo(
            ["manual", "auto (data)"], data=["manual", "data"], fn=self.on_bounds_setting,
            tip="manual: the bounds in the grid, as you set them (any left infinite are given finite "
                "ones when a peak is added).\nauto (data): before every fit each peak's centre, width and "
                "amplitude bounds are read from the data: tight for a sharp peak, wider for a broad "
                "one. Tick Fix bounds to keep a parameter's own."))
        g.addWidget(self.bounds, 3, 1)
        g.addWidget(W.label("Background", tip="Background condition while fitting"), 4, 0)
        self.bg_rule = self.ctrl("fitBgRule", W.combo(
            ["each term ≥ 0", "free", "bg ≤ raw", "bg < raw", "0 ≤ bg ≤ raw", "0 < bg < raw"],
            data=["pos", "free", "le", "lt", "le0", "lt0"], fn=rs,
            tip="each term ≥ 0: every background and continuum term stays positive at every point (the "
                "default).\nfree: no condition.\nbg <= raw: the background (every term that is not a "
                "peak) is held at or below the data at every point.\nbg < raw: held strictly below it.\n"
                "0 ≤ bg ≤ raw, 0 < bg < raw: the same, never below zero, and every term positive.\n"
                "Applies to Fit this spectrum, Fit all and refine."))
        g.addWidget(self.bg_rule, 4, 1)
        self.auto_refine = self.ctrl("autoRefine", W.check(
            "Refine bounds after the fit", True, fn=rs,
            tip="After the fit, up to three more passes: any parameter resting on a bound has that bound "
                "eased out by a tenth of its range (never past the component's own limit), and the fit "
                "is run again from where it stopped. A pass is kept only if chi^2 improves.\nTurn this "
                "off to hold a peak exactly where you bounded it, and for the quickest fit."))
        g.addWidget(self.auto_refine, 5, 0, 1, 2)
        self.fit_on_select = self.ctrl("fitOnSelect", W.check(
            "Fit on spectrum selection", True, fn=rs,
            tip="Selecting a spectrum that has not been fitted fits it straight away, starting from "
                "the current solution"))
        g.addWidget(self.fit_on_select, 6, 0, 1, 2)
        # how far Sliding fit moves its window each time (0: to the next peak)
        g.addWidget(W.label("Sliding step"), 7, 0)
        self.slide_step = self.ctrl("slideStep", W.spin(
            0, 0, 1e9, buttons=False,
            tip="Sliding fit: how far the window's right edge moves each time. 0 moves it to just past "
                "the next peak."))
        self.slide_step.setSuffix(" cm⁻¹")              # ValueDisplayFormat "%.4g cm⁻¹"
        self.slide_step.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        g.addWidget(self.slide_step, 7, 1)
        g.setRowStretch(8, 1)
        g.addWidget(W.button("Reset to start", self.reset_model_values,
                             tip="Put the model back as it was before the last fit"), 9, 0, 1, 2)
        for r in (0, 1, 2, 3, 4, 7):
            g.setRowMinimumHeight(r, 26)
        return t

    # ---- Batch ---------------------------------------------------------------------------------
    def _batch_tab(self) -> QWidget:
        t = QWidget()
        g = QGridLayout(t)
        g.setContentsMargins(10, 10, 10, 8)
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(6)
        g.setColumnMinimumWidth(0, 90)
        g.setColumnStretch(1, 1)
        g.addWidget(W.label("Order"), 0, 0)
        self.order = self.ctrl("fitOrder", W.combo(
            ["low → high", "high → low", "custom..."], data=["ascending", "descending", "custom"],
            fn=lambda: self.on_order_setting(self.order.currentData()),
            tip="low → high / high → low: every spectrum, in order of the series variable "
                "(Temperature, ...).\ncustom: choose which spectra to fit, and in what order."))
        g.addWidget(self.order, 0, 1)
        g.addWidget(W.label("Seed", tip="Where each spectrum's fit starts"), 1, 0)
        self.seed = self.ctrl("fitSeed", W.combo(
            ["previous", "model", "data"], fn=self.update_run_summary,
            tip="previous: the neighbour's solution (best for a smooth series); model: the values in the "
                "table; data: measured from each spectrum"))
        g.addWidget(self.seed, 1, 1)
        self.batch_info = W.InfoPanel(on_action=self.on_info_action)
        g.addWidget(W.scroller(self.batch_info), 2, 0, 1, 2)
        g.setRowStretch(2, 1)
        b = W.button("Choose custom order...", lambda: self.on_order_setting("custom"),
                     tip="Tick the spectra to fit and put them in order")
        b.setFixedHeight(30)
        g.addWidget(b, 3, 0, 1, 2)
        b = W.button("Fit all", self.do_fit_all, primary=True,
                     tip="Fit every spectrum of the source, in this order (Shift+F5)")
        b.setFixedHeight(30)
        g.addWidget(b, 4, 0, 1, 2)
        for r in range(2):
            g.setRowMinimumHeight(r, 26)
        return t

    def _results_tab(self) -> QWidget:
        t = QWidget()
        t.setToolTip("Every fit so far, single and batch, for the source on screen")
        v = W.vbox(t, margins=(10, 10, 10, 8), spacing=6)
        for text, fn, tip in (
                ("Results...", self.show_results,
                 "The results tables: goodness of fit, parameters and peaks, per spectrum"),
                ("Export CSV...", self.export_fits,
                 "Write the parameter, peak and goodness-of-fit tables as CSV"),
                ("Copy the plot's data", self.copy_fit_data,
                 "x, the data, every component, the fit and the residual, tab-separated, for Origin or "
                 "Excel")):
            b = W.button(text, fn, tip=tip)
            b.setFixedHeight(30)
            v.addWidget(b)
        v.addStretch(1)
        return t

    def _snapshots_tab(self) -> QWidget:
        t = QWidget()
        t.setToolTip("A snapshot keeps the model as it is (shapes, values, bounds, names, range, "
                     "background rule and weights) to restore, undo or compare")
        v = W.vbox(t, margins=(10, 10, 10, 8), spacing=6)
        b = W.button("Save a snapshot now", lambda: self.snapshot_now())
        b.setFixedHeight(30)
        v.addWidget(b)
        b = W.button("Snapshots...", self.show_snapshots, primary=True,
                     tip="Save this fit (shapes, values, bounds, background) as a snapshot; restore, "
                         "undo or compare snapshots")
        b.setFixedHeight(30)
        v.addWidget(b)
        b = W.button("Fit tree", self.show_fit_tree,
                     tip="The final fit as the root, each snapshot fitted over the same spectra as a branch")
        W.set_icon(b, theme.icon("tree", "ink"))
        b.setFixedHeight(30)
        v.addWidget(b)
        v.addStretch(1)
        return t

    # ---- the plot --------------------------------------------------------------------------
    def _plot_card(self) -> QWidget:
        """A titled panel, as MATLAB draws uipanel(Title=...): the plot's own
        tools above it, the spectrum, and the residual under it."""
        right = QFrame()
        right.setObjectName("card")
        v = W.vbox(right, margins=(1, 1, 1, 1), spacing=0)
        head = QLabel("Spectrum and residual")
        head.setObjectName("panelTitle")
        v.addWidget(head)
        body = QWidget()
        pg_ = W.vbox(body, margins=(4, 4, 4, 4), spacing=4)
        # Two rows: the buttons drop under the tick boxes when the plot is too
        # narrow for one (fitPlotBar), rather than off its edge
        bar = QWidget()
        bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        bar.setMinimumWidth(40)
        bv = W.vbox(bar, spacing=4)
        top = QWidget()
        top.setFixedHeight(28)
        top.setMinimumWidth(40)
        top.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        th = W.hbox(top, spacing=10)
        row2 = QWidget()
        row2.setFixedHeight(28)
        r2 = W.hbox(row2, spacing=0)
        r2.addStretch(1)
        row2.hide()
        bv.addWidget(top)
        bv.addWidget(row2)
        self.plot_bar = (bar, th, row2, r2)
        self.show_components =self.ctrl("showComponents", W.check("components", True, self.refresh_plot))
        self.on_bg = self.ctrl("componentsOnBg", W.check(
            "on background", True, self.refresh_plot,
            tip="Draw each peak standing on the background terms instead of on zero. Display only: the "
                "fit is the same"))
        self.drag_peaks = self.ctrl("dragPeaks", W.check(
            "drag peaks", True, fn=lambda: self.on_drag_mode("drag"),
            tip="A hand over the plot: press on or near a peak or a background and drag it. Sideways "
                "moves its centre, up and down its height (a background slides up and down); the table "
                "follows as you drag. A centre dragged past its bounds takes them with it, unless Fix "
                "bounds is ticked; Fix holds a value still"))
        self.show_bounds = self.ctrl("showBounds", W.check(
            "drag bounds", True, self.refresh_plot,
            tip="Show the selected parameter's Lower and Upper as handles you can drag on the plot"))
        self.click_seed = self.ctrl("clickSeed", W.check(
            "click adds a peak", False, fn=lambda: self.on_drag_mode("seed"),
            tip="While this is on a press places a new peak of the shape chosen under Peak on the left, "
                "so the curves already there cannot be dragged"))
        from .. import prefs
        self.plot_grid = self.ctrl("plotGrid", W.check(
            "grid", bool(prefs.get("PlotGrid", True)), fn=self.set_plot_grid,
            tip="Grid lines on the plots: this one and every other"))
        # MATLAB's grid {'fit' x5, 0, '1x', 'fit' x3}: every control at its
        # natural width; only "grid", in the flexible column, gives way
        for w in (self.show_components, self.on_bg, self.drag_peaks, self.show_bounds, self.click_seed):
            w.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            th.addWidget(w)
        self.plot_grid.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        th.addWidget(self.plot_grid, 1)
        # Undo / redo the model, and the spectrum before / after this one (the
        # Spectrum picker above stays): beside Focus plot, so stepping through
        # a series is a click, or Left / Right
        def small(text, fn, tip):
            b = W.button(text, fn, tip=tip)
            b.setFixedSize(30, 26)
            return b
        undo = small("↶", self.app.undo, "Undo the last change to the model (Ctrl+Z)")
        redo = small("↷", self.app.redo, "Redo what Undo took back (Ctrl+Y)")
        self.fit_prev = self.ctrl("fitPrev", small("◀", lambda: self.step_spectrum(-1),
                                                   "Previous spectrum (Left arrow)"))
        self.fit_next = self.ctrl("fitNext", small("▶", lambda: self.step_spectrum(+1),
                                                   "Next spectrum (Right arrow)"))
        for b in (undo, redo):
            f = b.font()
            f.setPixelSize(14)
            b.setFont(f)
        self.focus_btn = self.ctrl("focusPlot", W.button(
            "⤢ Focus plot", lambda: self.focus_plot(self.focus_btn.isChecked()), checkable=True,
            tip="Give the plot the whole stage: the settings tabs and the parameters step aside. Press "
                "again to bring them back."))
        # Copy and Pop out as icons (their names in the tooltips), so the bar
        # fits a small window
        copy = small("", self.copy_fit_data,
                     "Copy\nx, the data, every component, the fit and the residual to the clipboard as "
                     "tab-separated columns, ready to paste into Origin or Excel")
        W.set_icon(copy, theme.icon("copy", "ink"))
        pop = small("", self.pop_out_fit, "Pop out\nThe fit in its own resizable window")
        W.set_icon(pop, theme.icon("undock", "ink"))
        self.focus_btn.setFixedHeight(26)
        # one group, 4 px apart (MATLAB's nav grid {0, 30, 30, 4, 30, 30, 'fit', 30, 30})
        nav = QWidget()
        nh = W.hbox(nav, spacing=4)
        for b in (undo, redo, None, self.fit_prev, self.fit_next, self.focus_btn, copy, pop):
            if b is None:
                nh.addSpacing(4)
                continue
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            nh.addWidget(b)
        nav.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        th.addWidget(nav)
        self.plot_tools = nav
        pg_.addWidget(bar)
        _orig = right.resizeEvent

        def _resized(ev, orig=_orig):
            orig(ev)
            self.fit_plot_bar()
        right.resizeEvent = _resized
        self.plot_card = right
        self.plot = W.Plot(title="No data loaded", grid=True)
        self.resid = W.Plot(grid=True)
        self.resid.setFixedHeight(88)
        self.resid.setXLink(self.plot)
        pg_.addWidget(self.plot, 1)
        pg_.addWidget(self.resid)
        v.addWidget(body, 1)
        self.range_pick = W.RangePicker(self.plot, self.lo, self.hi, on_change=self.on_range, edges=True)
        self.range_pick.button = self.fit_pick
        self.range_pick.say = self.s.say
        self.plot.scene().sigMouseClicked.connect(self.on_plot_click)
        from ..plot_drag import BoundHandles, PeakDrag
        self.bound_handles = BoundHandles(self)
        self.peak_drag = PeakDrag(self)
        return right

    def fit_plot_bar(self) -> None:
        """The row over the fit plot on one line when the plot is wide enough
        for it, on two (tick boxes, then the buttons on the right) when it is
        not, so no button is ever cut off (FitStage.fitPlotBar)."""
        bar, th, row2, r2 = self.plot_bar
        nav = self.plot_tools
        narrow = self.plot_card.width() < 820          # measured: the line takes ~805
        if narrow and row2.isHidden():
            th.removeWidget(nav)
            r2.addWidget(nav)
            row2.show()
        elif not narrow and not row2.isHidden():
            r2.removeWidget(nav)
            th.addWidget(nav)
            row2.hide()

    # ---- the parameters, full width -------------------------------------------------------
    PCOLS =["Term", "Name", "Parameter", "Value", "Fix", "Lower", "Upper", "Fix bounds", "Tie"]
    PWEIGHTS = [6, 5, 5, 7, 0, 6, 6, 0, 5]          # 0: a fixed width (the tick boxes)

    def _params_card(self) -> QWidget:
        par = QFrame()
        par.setObjectName("card")
        self.params_card = par
        pp = W.vbox(par, margins=(8, 4, 8, 6), spacing=4)
        hd = QWidget()
        hd.setFixedHeight(28)
        hh = W.hbox(hd, spacing=6)
        t = QLabel("Parameters")
        t.setObjectName("paramsTitle")
        hh.addWidget(t)
        self.param_note = QLabel("")
        self.param_note.setObjectName("cardNote")
        hh.addWidget(self.param_note, 1)
        self.peak_fit_buttons(hh)
        b = W.button("Copy", self.copy_params,
                     tip="Copy every parameter to the clipboard, as a table to paste into a spreadsheet: "
                         "term, name, parameter, value, its standard error once fitted, bounds and fixed")
        b.setFixedHeight(26)
        hh.addWidget(b)
        b = W.button("Background tool...", self.show_background_model,
                     tip="Model the background on its own: the spectrum with its peaks masked, any number "
                         "of background models tried and compared, the best sent to this fit")
        b.setFixedHeight(26)
        hh.addWidget(b)
        self.undock_btn = W.button("⧉ Undock", self.undock_params,
                                   tip="Open the parameter tables in a window of their own, large enough "
                                       "for many peaks")
        self.param_fold = W.button("▾ Hide", lambda: self.show_params(not self.params_shown),
                                   tip="Fold the parameter tables away to give the plot the room; press "
                                       "again to bring them back")
        for b in (self.undock_btn, self.param_fold):
            b.setFixedHeight(26)
            hh.addWidget(b)
        pp.addWidget(hd)
        self.param_split = QWidget()
        sp = QGridLayout(self.param_split)
        sp.setContentsMargins(0, 0, 0, 0)
        sp.setHorizontalSpacing(8)
        sp.setVerticalSpacing(2)
        for i, text in enumerate(("Peaks", "Background and continuum")):
            l = QLabel(text)
            l.setObjectName("paramsSub")
            l.setFixedHeight(17)
            sp.addWidget(l, 0, i)
        self.grid_peak = ParamTable(self, "peak")
        self.grid_bg = ParamTable(self, "bg")
        self.ctrl("paramTable", self.grid_peak)
        self.ctrl("bgTable", self.grid_bg)
        sp.addWidget(self.grid_peak, 1, 0)
        sp.addWidget(self.grid_bg, 1, 1)
        sp.setColumnStretch(0, 3)
        sp.setColumnStretch(1, 2)
        sp.setRowStretch(1, 1)
        pp.addWidget(self.param_split, 1)
        return par

    def ctrl_label(self, name, text):
        lb = W.label(text, muted=True)
        lb.setWordWrap(True)
        return lb

    # =====================================================================================
    #  What is fitted
    # =====================================================================================
    def on_show(self) -> None:
        self.sync_resolution()
        self.refresh_sources()
        self.refresh_grid()
        self.refresh_plot()

    def on_session(self, what, value) -> None:
        if what in ("raw", "working", "restored", "project"):
            self.refresh_sources()
            self.refresh_grid()
            self.refresh_plot()
        elif what == "model":
            self.refresh_grid()
            # a peak added (or any change to the model) while zoomed in keeps the zoom
            self.refresh_plot(keep_view=self.is_zoomed())
        elif what == "peakNames":
            self.refresh_grid()

    def refresh_sources(self) -> None:
        """The Source picker from the registry (refreshFitSources)."""
        if not self.built:
            return
        src = self.s.sources
        labels = src.labels()
        self.source.blockSignals(True)
        if not labels:
            W.set_items(self.source, ["(no data)"], keep=False)
            self.source.setToolTip("Scan a folder in stage 1; each stage then adds the data it produced "
                                   "to this list.")
        else:
            key = src.ensure_selection()
            W.set_items(self.source, labels, keep=False)
            W.set_combo(self.source, src.label_of(key))
            self.source.setToolTip(src.describe(key))
        self.source.blockSignals(False)
        self.refresh_spectra()

    def on_source(self) -> None:
        """Fit a different stage's output (onFitSourceChanged)."""
        key = self.s.sources.key_for_label(self.source.currentText())
        if not key:
            return
        dlg = None
        if self.s.sources.sets.get(key) is None:
            dlg = W.busy_dialog(self, "Reading that folder...", "Reading")
        try:
            ok = self.s.sources.select(key)
        finally:
            if dlg is not None:
                dlg.close()
        if not ok:
            self.alert(f"Nothing could be read for '{self.s.sources.label_of(key)}'. The folder it was "
                       "written to may have been moved or emptied.", "That source is not there")
            self.refresh_sources()
            return
        S = self.s.sources.current()
        self.refresh_spectra()
        self.s.say("Fitting %s, %d spectra.  %s", self.s.sources.label_of(key), S.n_spectra,
                   self.s.sources.folder_of(key))

    def source_set(self):
        S = self.s.sources.current()
        return S if S is not None else self.s.working

    def refresh_spectra(self) -> None:
        """Each spectrum by what it is and what has been done to it: "1.  10K"."""
        S = self.source_set()
        if S is None or S.n_spectra == 0:
            W.set_items(self.spectrum, ["(no data)"], [-1], keep=False)
            self.sync_spectrum_arrows()
            return
        shown = self.s.display_names(S, self.s.sources.selected)
        old = self.spectrum.currentData()
        self.spectrum.blockSignals(True)
        W.set_items(self.spectrum, [f"{k + 1}.  {n}" for k, n in enumerate(shown)], list(range(S.n_spectra)),
                    keep=False)
        W.set_combo(self.spectrum, old if isinstance(old, int) and 0 <= old < S.n_spectra else 0)
        self.spectrum.blockSignals(False)
        self.sync_spectrum_arrows()
        if self.hi.value() <= self.lo.value():
            self.full_range()
        else:
            self.refresh_plot()

    def fit_index(self) -> int:
        k = self.spectrum.currentData()
        return int(k) if isinstance(k, (int, float)) and k >= 0 else 0      # (a placeholder item has text)

    def spectrum_now(self):
        S = self.source_set()
        if S is None or S.n_spectra == 0:
            return None
        return S.get(min(self.fit_index(), S.n_spectra - 1))

    def select_spectrum(self, k: int) -> None:
        if 0 <= k < self.spectrum.count():
            self.spectrum.setCurrentIndex(k)

    def n_spectra_listed(self) -> int:
        return sum(1 for i in range(self.spectrum.count())
                   if isinstance(self.spectrum.itemData(i), int) and self.spectrum.itemData(i) >= 0)

    def step_spectrum(self, d: int) -> None:
        """The spectrum D places on in the picker (-1 the one before, +1 the one
        after), as if chosen there: its own fit is shown, or it is fitted (Fit
        on spectrum selection)."""
        if not self.built:
            return
        n = self.n_spectra_listed()
        if n == 0:
            return
        k = min(max(self.fit_index() + d, 0), n - 1)
        if k == self.fit_index():
            self.sync_spectrum_arrows()
            return
        self.select_spectrum(k)

    def sync_spectrum_arrows(self) -> None:
        """Previous / next greyed at either end of the series; their tooltips
        name where they go."""
        if not self.built:
            return
        n = self.n_spectra_listed()
        k = self.fit_index()
        self.fit_prev.setEnabled(n > 0 and k > 0)
        self.fit_next.setEnabled(n > 0 and k < n - 1)
        prev, nxt = "Previous spectrum (Left arrow)", "Next spectrum (Right arrow)"
        if n > 0 and k > 0:
            prev += "\n" + self.spectrum.itemText(k - 1)
        if n > 0 and k < n - 1:
            nxt += "\n" + self.spectrum.itemText(k + 1)
        self.fit_prev.setToolTip(prev)
        self.fit_next.setToolTip(nxt)

    def on_spectrum(self) -> None:
        """This spectrum's own answer, if it has one: from Fit all first, then
        from its last Fit this spectrum. Only with neither is the shared model
        drawn over it, or, with Fit on spectrum selection, fitted from the
        current solution (onFitSpectrumChanged)."""
        self.sync_spectrum_arrows()
        if self.load_fitted_for(self.fit_index()) or self.load_single_fit():
            self.refresh_plot()
            return
        if self.fit_on_select.isChecked() and self.s.model.n_terms and self.spectrum_now() is not None:
            self.do_fit()
            return
        self.note_carried_model()
        self.clear_summary()
        self.refresh_plot()

    @staticmethod
    def same_spectrum(R, s) -> bool:
        """Was result R fitted to spectrum s?"""
        return R is not None and s is not None and str(R.name) == str(s.name)

    def load_single_fit(self) -> bool:
        """Bring back this spectrum's own Fit this spectrum, only while it is
        still the same model (loadSingleFit)."""
        s = self.spectrum_now()
        if s is None or s.name not in self.s.single_fits:
            return False
        R = self.s.single_fits[s.name]
        M = self.s.model
        if M.n_terms and sorted(M.labels) != sorted(R.model.labels):
            return False
        self.adopt_fit(R)
        self.update_summary(R)
        self.s.say("Showing the fit for %s.", s.name)
        return True

    def load_fitted_for(self, k: int) -> bool:
        """Put the batch fit's answer for spectrum K back into the parameter
        grid, so fine-tuning one spectrum starts from what the batch found for
        it; out of the way when loading would be wrong (loadFittedFor)."""
        F = self.s.fits
        if F is None or not 0 <= k < F.n_spectra or not F.ok[k]:
            return False
        R = F.results[k]
        if R is None or R.model is None or R.model.n_terms == 0:
            return False
        M = self.s.model
        if M.n_terms and F.template is not None and sorted(M.labels) != sorted(F.template.labels):
            return False
        s = self.spectrum_now()
        if s is not None and s.name and R.name and not self.same_spectrum(R, s):
            return False
        self.model_before = self.s.model
        self.adopt_fit(R)
        self.update_summary(R)
        self.s.say("Loaded the fit for %s from the batch run · adjust it and press Fit this spectrum to "
                   "refine it.", R.name)
        return True

    def note_carried_model(self) -> None:
        """Say when the model shown came from another spectrum; nothing is
        changed (noteCarriedModel)."""
        R = self.s.fit_result
        if R is None or self.s.model.n_terms == 0:
            return
        s = self.spectrum_now()
        if s is None or not R.name:
            return
        if self.same_spectrum(R, s):
            self.s.say("Showing the fit for %s.", s.name)
            return
        self.s.say("Showing the fit from %s over %s · one model is shared by every spectrum. Seed from "
                   "data restarts it from this one.", R.name, s.name)

    def show_all_components(self) -> None:
        """Put the individual peaks on after a fit, for a model of more than
        one term (showAllComponents)."""
        if self.s.model.n_terms > 1:
            self.show_components.blockSignals(True)
            self.show_components.setChecked(True)
            self.show_components.blockSignals(False)

    def fit_range(self):
        a, b = self.range_pick.value()
        return (a, b) if b > a else (-math.inf, math.inf)

    def full_range(self) -> None:
        s = self.spectrum_now()
        if s is None:
            return
        self.lo.setValue(math.floor(float(np.nanmin(s.x))))
        self.hi.setValue(math.ceil(float(np.nanmax(s.x))))
        self.refresh_plot()

    def on_range(self) -> None:
        self.refresh_plot(keep_view=True)

    def fit_data(self, s):
        a, b = self.fit_range()
        k = (s.x >= a) & (s.x <= b) & np.isfinite(s.y)
        return s.x[k], s.y[k]

    def background_rule(self) -> str:
        return self.bg_rule.currentData() or "free"

    # =====================================================================================
    #  The model
    # =====================================================================================
    def prepare_model(self, M: Model, x, y, labels=()) -> Model:
        if M.n_terms == 0 or x.size < 5:
            return M
        mode = "data" if self.bounds.currentData() == "data" else "fill"
        try:
            M, _ = auto_bounds(M, x, y, mode=mode, only=labels)
        except Exception as e:  # noqa: BLE001
            self.s.say("Bounds could not be read from the data: %s", e)
        return M

    def add_term(self, name: str, *, at: float = math.nan) -> None:
        """Append a component, seeded from the data (FitStage.addTerm): a peak
        from what the model does not yet explain over the part on screen, or
, clicked on the plot, from the data around the press."""
        # a sloppy-Gaussian background is a set, placed where you say
        if name == "sloppyGauss" and not math.isfinite(at):
            self.add_sloppy_gauss()
            return
        s = self.spectrum_now()
        M = self.s.model
        try:
            if s is None:
                M2 = M.add(name)
            else:
                x, y = self.fit_data(s)
                if math.isfinite(at):
                    w = 0.03 * (np.nanmax(x) - np.nanmin(x))
                    k = np.abs(x - at) <= w
                    if k.sum() >= 5:
                        x, y = x[k], y[k]
                x, y = self.seed_data(name, x, y)
                M2 = M.add(name, seed_x=x, seed_y=y)
            M2 = self.finish_new_terms(M2, [M2.labels[-1]])
        except Exception as e:  # noqa: BLE001
            if not self.app.interactive and not self.isVisible():
                raise
            self.alert(str(e), "Could not add that component")
            return
        self.s.fit_result = None
        self.s.model = M2
        self.s.say("Added %s; the model now has %d terms, %d parameters.", name, M2.n_terms, M2.n_params)

    def add_sloppy_gauss(self) -> None:
        """Ask how many broad Gaussians make the background, and where they
        sit, then add them (and an offset, if asked) (addSloppyGauss)."""
        s = self.spectrum_now()
        if s is None:
            self.alert("Load and correct some data first.", "No data")
            return
        x, y = self.fit_data(s)
        from ..fit_dialogs import SloppyGaussDialog
        d = SloppyGaussDialog(self, x, y, self.s.model)
        if not self.app.interactive:
            d.add()                         # a script: the dialog's own defaults
        elif not d.exec():
            return
        if d.model is None:
            return
        self.s.fit_result = None
        self.s.model = self.prepare_model(d.model, x, y)
        self.s.say("Added %d sloppy Gaussian(s) at %s cm⁻¹.", len(d.centres),
                   ", ".join(f"{v:.0f}" for v in d.centres))

    def seed_data(self, name: str, x, y):
        """What a new peak is guessed from: the part of the plot on screen, and
        what the model does not yet explain."""
        try:
            comp = library_get(name)
        except Exception:  # noqa: BLE001
            return x, y
        if comp.kind != "peak":
            return x, y
        vb = self.plot.getPlotItem().getViewBox()
        a, b = self.fit_range()
        x0, x1 = vb.viewRange()[0]
        if math.isfinite(a) and (x0 > a + 1e-9 or x1 < b - 1e-9):
            k = (x >= x0) & (x <= x1)
            if k.sum() >= 5:
                x, y = x[k], y[k]
        M = self.s.model
        if M.n_terms:
            r = y - M.eval(M.start(), x)
            if np.isfinite(r).any() and np.nanmax(r) > 0:
                y = r
        return x, y

    def add_peak(self) -> None:
        self.add_term(self.peak_list.currentText())

    def add_background(self) -> None:
        self.add_term(self.bg_list.currentText())

    def remove_term(self, label: str = "") -> None:
        """Drop a term: LABEL, or the one the parameter grid is pointing at,
        or else the last one (FitStage.removeTerm)."""
        M = self.s.model
        if M.n_terms == 0:
            return
        if not label:
            label = self.selected_term
        if not label or label not in M.labels:
            label = M.labels[-1]
        self.s.fit_result = None
        if label == self.selected_term:
            self.selected_term, self.sel_param = "", ""
        self.s.model = M.remove(label)
        self.s.say("Removed term '%s'.", label)

    def delete_selected(self) -> None:
        """Delete: the term whose row is selected in the parameter tables goes
        (Ctrl+Z brings it back) (Commands.deleteSelected)."""
        label = self.selected_term
        if not label or label not in self.s.model.labels:
            self.s.say("Select a term's row first, then press Delete.")
            return
        self.remove_term(label)

    def set_fixed(self, label: str, names, tf: bool) -> None:
        """Fix (TF true) or free parameters NAMES of term LABEL."""
        M = self.s.model
        names = [names] if isinstance(names, str) else list(names)
        for nm in names:
            M = M.set_param(f"{label}.{nm}", fixed=tf)
        self.s.model = M
        self.s.say("%s %s: %s.", "Fixed" if tf else "Freed", label, ", ".join(names))

    def term_colours(self, M=None) -> list:
        """One colour per term: the default sequence, with any chosen from the
        plot's menu (Colour...) in their place."""
        M = self.s.model if M is None else M
        C = _lines(max(M.n_terms, 1))
        chosen = getattr(self, "term_colors", {})
        return [chosen.get(lab, C[k]) for k, lab in enumerate(M.labels)] or C

    def choose_colour(self, label: str) -> None:
        """The colour term LABEL is drawn in on the fit plot."""
        from PySide6.QtWidgets import QColorDialog
        labels = list(self.s.model.labels)
        c0 = self.term_colours()[labels.index(label)] if label in labels else (0, 0.45, 0.74)
        c = QColorDialog.getColor(QColor.fromRgbF(*c0), self, f"Colour of {label}")
        if not c.isValid():
            return
        if not hasattr(self, "term_colors"):
            self.term_colors = {}
        self.term_colors[label] = (c.redF(), c.greenF(), c.blueF())
        self.refresh_plot(keep_view=True)

    def is_zoomed(self) -> bool:
        """Has the person zoomed or panned the fit plot away from where it was drawn?"""
        H = self.plot._home
        if H is None:
            return False
        (hx, hy) = H[1]
        (cx, cy) = self.plot.getPlotItem().getViewBox().viewRange()
        tx = 1e-6 * max(1, abs(hx[1] - hx[0]))
        ty = 1e-6 * max(1, abs(hy[1] - hy[0]))
        return (any(abs(a - b) > tx for a, b in zip(cx, hx)) or
                any(abs(a - b) > ty for a, b in zip(cy, hy)))

    def home_view(self) -> None:
        """The whole fit range again, as the plot was drawn."""
        self.plot.home()

    def term_at(self, x: float, y: float) -> int:
        """The term whose curve passes nearest (X, Y) on the fit plot, within
        about 30 pixels; 0 if none (1-based, as MATLAB's)."""
        vb = self.plot.getPlotItem().getViewBox()
        yr = vb.viewRange()[1]
        per_pix = (yr[1] - yr[0]) / max(vb.height(), 1)
        best, t = math.inf, 0
        for k, xd, yd in getattr(self, "term_curves", []):
            if xd.size == 0 or x < xd.min() or x > xd.max():
                continue
            d = abs(float(np.interp(x, xd, yd)) - y) / per_pix
            if d < best:
                best, t = d, k
        return t if best <= 30 else 0

    def add_peak_at(self, pos: float, shape_name: str) -> None:
        """A new peak of SHAPE_NAME centred at POS, as tall as the data stands
        above what the model already accounts for there, as wide as fits the
        view (narrower when zoomed in) (FitStage.addPeakAt)."""
        s = self.spectrum_now()
        if s is None:
            return
        x, y = self.fit_data(s)
        if x.size == 0 or pos < x.min() or pos > x.max():
            return
        o = np.argsort(x)
        y_here = float(np.interp(pos, x[o], y[o]))
        M = self.s.model
        base = float(M.eval(M.start(), np.array([pos]))[0]) if M.n_terms else 0.0
        height = y_here - base
        span = float(x.max() - x.min())
        if self.is_zoomed():
            xr = self.plot.getPlotItem().getViewBox().viewRange()[0]
            span = min(span, xr[1] - xr[0])
        width = max(span / 40, 4 * float(np.median(np.abs(np.diff(x)))))
        from ramansuite.fit import seed_peak
        shape = library_get(shape_name)
        p0, lb, ub = seed_peak(shape, pos, height, width)
        try:
            M2 = M.add(shape, p0=p0, lower=lb, upper=ub)
            M2 = self.finish_new_terms(M2, [M2.labels[-1]])
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Could not add that peak")
            return
        self.s.fit_result = None
        self.s.model = M2
        self.s.say("Added a %s at %.1f %s (height %.4g).", shape.name, pos, s.x_unit, height)

    def plot_menu(self, x: float, y: float):
        """The right-click menu, for where it was opened: on a peak (or a
        background), that term, remove it, fix or free each of its
        parameters, its colour; anywhere, add a peak here (fillPlotMenu)."""
        from PySide6.QtWidgets import QMenu
        m = QMenu(self)
        M = self.s.model
        t = self.term_at(x, y)
        if t > 0:
            lab, T = M.labels[t - 1], M.terms[t - 1]
            a = m.addAction(f"{lab}, a {T.comp.name}")
            a.setEnabled(False)
            m.addAction(f"Remove {lab}", lambda lab=lab: self.remove_term(lab))
            # one line per parameter: what it is, its symbol and value; ticked
            # when it is held fixed, a click switches it
            fx = m.addMenu("Fix (ticked) or free")
            names = list(T.comp.param_names)
            desc = list(T.comp.params.description) if T.comp.params is not None else []
            for p, nm in enumerate(names):
                what = ""
                if p < len(desc):
                    import re
                    what = re.sub(r"\s*[\(\[].*$", "", str(desc[p]).strip())
                    if len(what) > 30:
                        what = what[:27] + "..."
                    if what:
                        what = what[0].upper() + what[1:]
                sym = "x_c" if nm == "xc" else nm              # Theme.paramLabel
                txt = f"{sym} = {float(T.p0[p]):.5g}"
                if what:
                    txt = what + "     " + txt
                a = fx.addAction(txt)
                a.setCheckable(True)
                a.setChecked(bool(T.fixed[p]))
                a.triggered.connect(lambda *_, lab=lab, nm=nm, f=bool(T.fixed[p]):
                                    self.set_fixed(lab, nm, not f))
            fx.addSeparator()
            fx.addAction("Fix all", lambda lab=lab, n=names: self.set_fixed(lab, n, True))
            fx.addAction("Free all", lambda lab=lab, n=names: self.set_fixed(lab, n, False))
            m.addAction("Colour...", lambda lab=lab: self.choose_colour(lab))
        if self.spectrum_now() is not None:
            # one entry: the shape chosen under Peak first (ticked), then the others
            if t > 0:
                m.addSeparator()
            shape = self.peak_list.currentText()
            sub = m.addMenu(f"Add a peak here (at {x:.4g})")
            shapes = [self.peak_list.itemText(i) for i in range(self.peak_list.count())]
            for nm in [shape] + [s for s in shapes if s != shape]:
                a = sub.addAction(nm)
                a.setCheckable(True)
                a.setChecked(nm == shape)
                a.triggered.connect(lambda *_, nm=nm: self.add_peak_at(x, nm))
        if self.is_zoomed():
            m.addSeparator()
            m.addAction("Whole range", self.home_view)
        return m

    def clear_model(self) -> None:
        """Every term gone, and the fits made with them (clearModel). The
        selection goes too, and the names given to the terms removed, so a new
        peak (labelled lorentzian1 again) starts with neither; once peaks have
        been followed (stage 4) the names are theirs, and kept. Ctrl+Z brings
        the terms back, and once more, their names."""
        labels = list(self.s.model.labels)
        named = {k: v for k, v in self.s.peak_names.items() if k in labels}
        if named and self.s.tracks is None:
            def put(state):
                self.s.peak_names = dict(state)
                self.s.emit("peakNames", self.s.peak_names)
            self.s.remember("peak names", lambda: dict(self.s.peak_names), put)
            for k in named:
                self.s.peak_names.pop(k, None)
            self.s.emit("peakNames", self.s.peak_names)
        self.selected_term, self.sel_param = "", ""
        self.s.fit_result = None
        self.s.fits = None
        self.s.single_fits.clear()
        self.s.model = Model()
        self.s.say("Model cleared.")

    def seed_from_data(self) -> None:
        """Re-seed every term from its component's own guess (seedFromData)."""
        s = self.spectrum_now()
        M = self.s.model
        if s is None or M.n_terms == 0:
            return
        x, y = self.fit_data(s)
        self.model_before = M
        M = M.auto_seed(x, y)
        # seeded widths are guesses, so a Voigt goes back to the resolution;
        # and the bounds follow the data
        self.s.fit_result = None
        self.s.model = self.finish_new_terms(M, [])
        self.s.say("Re-seeded from the data.")

    def do_auto_model(self) -> None:
        """Ask what to look for, then build a model from the data
        (FitStage.doAutoModel). Without a person at the window (a script, the
        tests) the model is built straight away, with the shapes in the pickers."""
        s = self.spectrum_now()
        if s is None:
            self.alert("Load and correct some data first.", "No data")
            return
        if self.app.interactive:
            from ..fit_dialogs import AutoModelDialog
            d = AutoModelDialog(self)
            W.free_window(d)
            d.show()
            return
        o = dict(self.auto_opts, Shape=self.peak_list.currentText(), Background=self.bg_list.currentText())
        self.apply_auto_model(o)

    def mark_candidates(self, T) -> None:
        """Show on the fit plot what Auto-model would use."""
        from ..fit_dialogs import candidate_lines
        for it in getattr(self, "auto_marks", []):
            try:
                self.plot.removeItem(it)
            except Exception:  # noqa: BLE001
                pass
        self.auto_marks = candidate_lines(self.plot, T)

    def apply_auto_model(self, o: dict) -> None:
        """Build the model Auto-model's settings describe. O has Sigma,
        Shoulders, MaxPeaks, Shape and Background (applyAutoModel)."""
        s = self.spectrum_now()
        if s is None:
            return
        bg = "" if o["Background"] == "(none)" else o["Background"]
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                M, seeds = auto_model(s, range=self.fit_range(), peaks=o["MaxPeaks"], sigma=o["Sigma"],
                                      shoulders=o["Shoulders"], shape=o["Shape"], background=bg)
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Auto-model failed")
            return
        M = self.finish_new_terms(M, [])
        self.s.fit_result = None
        self.s.model = M
        self.model_before = M
        if seeds is None or len(seeds) == 0:
            self.s.say("Auto-model: nothing stood %.1f sigma above the noise, so only a background was "
                       "built.", o["Sigma"])
        else:
            self.s.say("Auto-model: %d peaks at %s cm^-1 (%.1f sigma). Check them before fitting.",
                       len(seeds), ", ".join(f"{v:.1f}" for v in seeds["Position"]), o["Sigma"])

    def custom_component(self, kind: str = ""):
        """The custom function builder: a component of your own, from a
        formula (FitStage.showCustomComponent)."""
        from ..fit_dialogs import ComponentBuilder
        s = self.spectrum_now()
        xr = (math.floor(float(np.nanmin(s.x))), math.ceil(float(np.nanmax(s.x)))) if s is not None else (0, 1000)
        d = ComponentBuilder(self.app, kind=kind, x_range=xr, on_added=self.component_added)
        W.free_window(d)
        d.show()
        self.builder = d
        return d

    def component_added(self, c) -> None:
        """A component from the builder: one of the shapes from now on, chosen
        in its picker (customComponent)."""
        self.refresh_component_list()
        if c.kind != "trend":
            W.set_combo(self.peak_list if c.kind == "peak" else self.bg_list, c.name)
        self.s.say("Registered '%s' (%s) with parameters %s. It is available for this session.",
                   c.name, c.kind, ", ".join(c.param_names))

    def refresh_component_list(self) -> None:
        """The Peak and Background pickers from the library, keeping their choice."""
        for c, kinds in ((self.peak_list, "peak"), (self.bg_list, ("background", "continuum"))):
            v = c.currentText()
            W.set_items(c, sorted(library(kind=kinds)))
            W.set_combo(c, v)

    #, the parameter grid -----------------------------------------------------------------
    # =====================================================================================
    #  The parameter grids (ParamGrid.m)
    # =====================================================================================
    def split_params(self):
        """Parameter indices belonging to peaks, and the rest."""
        pk, bg = [], []
        i = 0
        for t in self.s.model.terms:
            m = len(t.p0)
            (pk if t.comp.kind == "peak" else bg).extend(range(i, i + m))
            i += m
        return pk, bg

    def refresh_grid(self) -> None:
        if not self.built:
            return
        M = self.s.model
        pk, bg = self.split_params()
        self.grid_peak.fill(M, pk)
        self.grid_bg.fill(M, bg)
        self.fit_params_height()
        self.select_param_row(self.sel_param)
        if not self.params_shown:
            self.show_params(False)
        self.update_sel_term_note(self.selected_term_index())

    def select_param_row(self, name: str) -> None:
        for t in (self.grid_peak, self.grid_bg):
            t.blockSignals(True)
            t.clearSelection()
            t.blockSignals(False)
        names = list(self.s.model.param_names)
        if name not in names:
            self.sel_param = ""
            return
        self.sel_param = name
        idx = names.index(name)
        for t in (self.grid_peak, self.grid_bg):
            if idx in t.rows:
                t.blockSignals(True)
                t.selectRow(t.rows.index(idx))
                t.blockSignals(False)
                return

    def on_param_select(self, which: str) -> None:
        """A row was clicked: highlight that term on the plot. Only one of the
        two sections holds a selection at a time."""
        mine, other = (self.grid_peak, self.grid_bg) if which == "peak" else (self.grid_bg, self.grid_peak)
        other.blockSignals(True)
        other.clearSelection()
        other.blockSignals(False)
        r = mine.selected_rows()
        if not r or r[0] >= len(mine.rows):
            self.sel_param = ""
            self.selected_term = ""
        else:
            self.sel_param = self.s.model.param_names[mine.rows[r[0]]]
            self.selected_term = self.sel_param.split(".")[0]
        self.refresh_plot(keep_view=True)
        if self.sel_param:
            from ..plot_drag import param_role
            M = self.s.model
            try:
                t = M.labels.index(self.selected_term)
                p = list(M.terms[t].comp.param_names).index(self.sel_param.split(".", 1)[1])
                role = param_role(M.terms[t].comp, p)
            except (ValueError, IndexError, AttributeError):
                role = ""
            if role == "none":
                self.s.hint("%s has no place on the plot; edit its bounds in the grid.", self.sel_param)
            else:
                self.s.hint("%s highlighted. Drag the lo/hi markers to set its bounds.", self.sel_param)

    def on_grid_select(self) -> None:
        self.on_param_select("peak" if self.grid_peak.selected_rows() else "bg")

    def selected_term_index(self) -> int:
        """1-based index of the term the highlighted parameter belongs to, or 0."""
        lbl = self.sel_param.split(".")[0] if self.sel_param else self.selected_term
        labels = list(self.s.model.labels)
        return labels.index(lbl) + 1 if lbl in labels else 0

    def on_param_edit(self, which: str, row: int, col: str, new) -> None:
        """A cell in one of the grids was changed (ParamGrid.onParamEdit)."""
        t = self.grid_peak if which == "peak" else self.grid_bg
        if row >= len(t.rows):
            self.refresh_grid()
            return
        M = self.s.model
        name = M.param_names[t.rows[row]]
        label = name.split(".")[0]
        locked = name in set(M.locked_bounds)
        try:
            if col == "Name":
                self.s.set_peak_name(label, str(new).strip())
                self.refresh_grid()
                return
            if col == "Value":
                ti, pi_ = M.param_index(name)
                T = M.terms[ti]
                pn = list(T.comp.param_names)
                is_width = T.comp.kind == "peak" and pn[pi_] in ("w", "wG", "wL", "Gamma", "gamma", "fwhm",
                                                                 "FWHM", "sigma")
                H0 = 0.0
                if is_width:
                    from ramansuite.fit import term_shape
                    H0 = term_shape(T.comp, T.p0)[2]
                M = M.set_param(name, value=_parse_num(new, name, "Value"))
                if is_width and H0 > 0:
                    from ramansuite.fit import keep_height
                    M = keep_height(M, T.label, H0)
            elif col in ("Lower", "Upper"):
                if locked:
                    raise ValueError(f"The bounds of {name} are fixed. Untick Fix bounds to change them.")
                v = _parse_num(new, name, col)
                M = M.set_param(name, lower=v) if col == "Lower" else M.set_param(name, upper=v)
            elif col == "Fix":
                M = M.set_param(name, fixed=bool(new))
            elif col == "Fix bounds":
                M = M.lock_bounds(name, bool(new))
            elif col == "Tie":
                M = M.set_param(name, tie=str(new).strip())
            else:
                return
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Cannot set that")
            self.refresh_grid()
            return
        self.s.model = M

    def fit_params_height(self) -> None:
        """The parameters strip, as tall as the longer of its two tables (3 to
        12 rows, then they scroll); not while folded, focused or undocked."""
        if not self.params_shown or self.focused or getattr(self, "param_win", None) is not None:
            return
        if getattr(self, "user_sized", False):
            return
        n = min(max(self.grid_peak.rowCount(), self.grid_bg.rowCount(), 3), 12)
        px = 34 + 19 + 26 + n * 23 + 14 + 22
        total = sum(self.vsplit.sizes()) or self.vsplit.height()
        if total > px + 150:
            self.vsplit.setSizes([total - px, px])
        self._params_px = px

    def show_params(self, show: bool) -> None:
        """Fold the parameter tables away to their header, or bring them back."""
        was = self.params_shown
        self.params_shown = bool(show)
        self.param_split.setVisible(show)
        sizes = self.vsplit.sizes()
        total = sum(sizes) or self.vsplit.height()
        if show:
            self.params_card.setMaximumHeight(16777215)
            self.param_fold.setText("▾ Hide")
            self.param_note.setText("")
            # the tables come back at the height they had
            px = getattr(self, "_open_px", 0) or getattr(self, "_params_px", 0)
            if not was and px and total > px + 150:
                self.vsplit.setSizes([total - px, px])
        else:
            if was and len(sizes) == 2 and sizes[1] > 40:
                self._open_px = sizes[1]
            # folded to its header at the foot: the plot takes the room (MATLAB)
            self.params_card.setMaximumHeight(40)
            if total > 40:
                self.vsplit.setSizes([total - 40, 40])
            self.param_fold.setText("▴ Show")
            M = self.s.model
            nP = sum(1 for t in M.terms if t.comp.kind == "peak")
            nB = M.n_terms - nP
            self.param_note.setText(f"{nP} {theme.plural(nP, 'peak', 'peaks')}  ·  "
                                    f"{nB} {theme.plural(nB, 'background term', 'background terms')}")

    def focus_plot(self, on: bool) -> None:
        """The plot alone: the settings tabs and the parameters step aside."""
        self.focused = bool(on)
        self.top.widget(0).setVisible(not on)
        if on:
            self._was_shown = self.params_shown
            self.show_params(False)
        elif getattr(self, "_was_shown", True):
            self.show_params(True)
        self.focus_btn.setChecked(bool(on))

    def peak_fit_buttons(self, row) -> None:
        """ "Fit this peak" and "Each peak", for a heading row (peakFitButtons)."""
        for text, fn, tip in (
                ("Fit this peak", lambda: self.fit_peaks_alone("selected"),
                 "Fit only the selected peak, over its own stretch of the spectrum (about 3 FWHM either "
                 "side), with every other peak and the background held as they are. The result becomes "
                 "its start values for Fit spectrum."),
                ("Each peak", lambda: self.fit_peaks_alone("each"),
                 "Fit every peak on its own in turn, strongest first, each with the others held: a good "
                 "start for the full fit. Nothing else changes."),
                ("Sliding fit", self.fit_sliding,
                 "Fit the spectrum on screen in a window growing from left to right: the first peak, "
                 "then each next peak the window reaches (or every Sliding step, Fit options), each fit "
                 "starting from the last, then Fit spectrum over the whole range. Not for the batch.")):
            b = W.button(text, fn, tip=tip)
            b.setFixedHeight(26)
            row.addWidget(b)

    def undock_params(self):
        """Both parameter tables in their own window, resizable and as tall as
        their rows (up to the screen); closing it, or Dock back, puts them
        back. The tables themselves move: one copy, nothing to keep in step."""
        from PySide6.QtWidgets import QDialog, QToolButton
        if getattr(self, "param_win", None) is not None:
            self.param_win.raise_()
            self.param_win.activateWindow()
            return self.param_win
        pk_t, bg_t = self.grid_peak, self.grid_bg
        np_ = max(pk_t.rowCount(), 3)
        nb = max(bg_t.rowCount(), 2)
        bg_px = round(28 + nb * 23.5 + 18)
        h = 8 + 28 + 4 + (28 + np_ * 23.5 + 16) + 4 + 26 + 4 + bg_px + 10
        scr = QApplication.primaryScreen()
        top = scr.availableGeometry().height() - 80 if scr is not None else 900
        d = QDialog(self.window())
        d.setWindowTitle("Fit parameters")
        d.resize(900, int(min(h, top)))
        g = W.vbox(d, margins=(10, 8, 10, 10), spacing=4)
        shown = {"peak": True, "bg": True}

        def fold_button(tip, which):
            b = QToolButton()
            b.setObjectName("cardTool")
            b.setToolTip(tip)
            W.set_icon(b, theme.icon("chevron-down", "tool"))
            b.setFixedSize(26, 26)
            b.clicked.connect(lambda *_: fold(which))
            return b

        hd = W.hbox(spacing=6)
        fold_pk = fold_button("Hide the peaks", "peak")
        hd.addWidget(fold_pk)
        lp = QLabel("Peaks")
        lp.setObjectName("paramsSub")
        hd.addWidget(lp, 1)
        self.peak_fit_buttons(hd)
        for b in (W.button("Snapshots...", self.show_snapshots),
                  W.button("Dock back", lambda: d.close(), primary=True)):
            b.setFixedHeight(26)
            hd.addWidget(b)
        hw = QWidget()
        hw.setFixedHeight(28)
        hw.setLayout(hd)
        g.addWidget(hw)
        sp = self.param_split.layout()
        sp.removeWidget(pk_t)
        sp.removeWidget(bg_t)
        g.addWidget(pk_t, 1)
        bh = W.hbox(spacing=6)
        fold_bg = fold_button("Hide the background", "bg")
        bh.addWidget(fold_bg)
        lb = QLabel("Background and continuum")
        lb.setObjectName("paramsSub")
        bh.addWidget(lb, 1)
        bw = QWidget()
        bw.setFixedHeight(26)
        bw.setLayout(bh)
        g.addWidget(bw)
        bg_t.setFixedHeight(bg_px)
        g.addWidget(bg_t)
        # in the panel, a note where the tables were
        self.undocked_note = W.button("Parameters are in their own window: click to bring it here",
                                      lambda: d.close())
        sp.addWidget(self.undocked_note, 1, 0, 1, 2)
        self.undock_btn.setEnabled(False)
        self.param_win = d
        self.s.say("Parameter tables undocked")

        def fold(which):
            # each table folds to its header on its own; what is still shown takes the room
            shown[which] = not shown[which]
            pk_t.setVisible(shown["peak"])
            bg_t.setVisible(shown["bg"])
            if shown["bg"] and not shown["peak"]:
                bg_t.setMinimumHeight(0)
                bg_t.setMaximumHeight(16777215)
                g.setStretchFactor(bg_t, 1)
            elif shown["bg"]:
                bg_t.setFixedHeight(bg_px)
                g.setStretchFactor(bg_t, 0)
            nP, nB = max(pk_t.rowCount(), 3), max(bg_t.rowCount(), 2)
            want = (8 + 28 + 4 + shown["peak"] * (28 + nP * 23.5 + 16) + 4 + 26 + 4
                    + shown["bg"] * (28 + nB * 23.5 + 18) + 10)
            geo = d.geometry()
            d.setGeometry(geo.x(), geo.y(), geo.width(), int(min(want, top)))
            for b, k, what in ((fold_pk, "peak", "peaks"), (fold_bg, "bg", "background")):
                W.set_icon(b, theme.icon("chevron-down" if shown[k] else "chevron-right", "tool"))
                b.setToolTip(("Hide the " if shown[k] else "Show the ") + what)

        def back(*_):
            g.removeWidget(pk_t)
            g.removeWidget(bg_t)
            sp.removeWidget(self.undocked_note)
            self.undocked_note.deleteLater()
            self.undocked_note = None
            pk_t.setVisible(True)
            bg_t.setVisible(True)
            bg_t.setMinimumHeight(0)
            bg_t.setMaximumHeight(16777215)
            sp.addWidget(pk_t, 1, 0)
            sp.addWidget(bg_t, 1, 1)
            self.param_win = None
            self.undock_btn.setEnabled(True)
            self.show_params(self.params_shown)
        d.finished.connect(back)
        W.free_window(d).show()
        return d

    # =====================================================================================
    #  The run's settings, as tiles (updateRunSummary, updateSelTermNote)
    # =====================================================================================
    def update_run_summary(self) -> None:
        if not hasattr(self, "model_info"):
            return
        I = W.InfoPanel.item
        onoff = lambda v: "on" if v else "off"  # noqa: E731
        kind = lambda v: "good" if v else "muted"  # noqa: E731
        bnd = self.bounds.currentText()
        self.info_run = W.InfoPanel.section("Run settings", [
            I("Weights", self.weights.currentText()), I("Solver", self.solver.currentText()),
            I("Restarts", self.starts.value()), I("Bounds", bnd), I("Background", self.bg_rule.currentText()),
            I("Refine", onoff(self.auto_refine.isChecked()), kind(self.auto_refine.isChecked())),
            I("Fit on select", onoff(self.fit_on_select.isChecked()), kind(self.fit_on_select.isChecked()))],
            action="Change...", key="options", cols=3)
        self.draw_model_info()
        S = self.source_set() if self.built or hasattr(self, "source") else None
        n = S.n_spectra if S is not None else None
        if self.order.currentData() == "custom":
            k = len(self.custom_order)
            sp = I("Spectra", "none chosen" if k == 0 else f"{k} chosen", "warn" if k == 0 else "")
            od = I("Order", "yours")
        else:
            sp = I("Spectra", str(n) if n is not None else "all")
            od = I("Order", self.order.currentText())
        self.batch_info.update([W.InfoPanel.section(
            "Fit all will fit", [sp, od, I("Seed", self.seed.currentText()), I("Bounds", bnd),
                                 I("Source", self.source.currentText())], cols=2,
            note="A spectrum that fails is named and skipped; the fits already done are kept."),
            self.info_run])

    def update_sel_term_note(self, t: int) -> None:
        M = self.s.model
        I = W.InfoPanel.item
        if t < 1 or t > M.n_terms:
            self.info_sel = W.InfoPanel.section(
                "Selected term", note="None: click a row of the parameters, or a curve on the plot")
        else:
            lab = M.labels[t - 1]
            nm = self.s.peak_name(lab)
            T = M.terms[t - 1]
            items = [I("Term", lab, "accent"), I("Shape", T.comp.name),
                     I("Kind", "peak" if T.comp.kind == "peak" else "background")]
            if nm != lab:
                items.append(I("Name", nm))
            self.info_sel = W.InfoPanel.section("Selected term", items, action="Fit this peak",
                                                key="fitpeak", cols=len(items))
        self.draw_model_info()

    def draw_model_info(self) -> None:
        S = [s for s in (self.info_sel, self.info_run) if s is not None]
        if S:
            self.model_info.update(S)

    def on_info_action(self, key: str) -> None:
        if key == "options":
            self.tabs.setCurrentIndex(1)
        elif key == "fitpeak":
            self.fit_peaks_alone("selected")

    def on_bounds_setting(self) -> None:
        self.on_bounds_mode()
        self.update_run_summary()

    def on_bounds_mode(self) -> None:
        """Switching to auto shows what the data give at once (onBoundsMode)."""
        if self.bounds.currentData() != "data" or self.s.model.n_terms == 0:
            return
        s = self.spectrum_now()
        if s is None:
            return
        x, y = self.fit_data(s)
        self.s.model = self.prepare_model(self.s.model, x, y)
        self.s.say("Bounds read from the data: each peak's centre, width and amplitude. They are read again "
                   "before every fit; tick Fix bounds to keep your own for a parameter.")

    def on_order_setting(self, v: str) -> None:
        if v == "custom":
            self.order.blockSignals(True)
            W.set_combo(self.order, "custom")
            self.order.blockSignals(False)
            self.on_batch_order()
        self.update_run_summary()

    def on_drag_mode(self, which: str) -> None:
        """drag peaks and click adds a peak both want the press; ticking one takes it from the other."""
        if which == "drag" and self.drag_peaks.isChecked():
            self.click_seed.blockSignals(True)
            self.click_seed.setChecked(False)
            self.click_seed.blockSignals(False)
        if which == "seed" and self.click_seed.isChecked():
            self.drag_peaks.blockSignals(True)
            self.drag_peaks.setChecked(False)
            self.drag_peaks.blockSignals(False)
        self.refresh_plot(keep_view=True)

    def set_plot_grid(self) -> None:
        """Grid lines on the app's plots, or not (kept between sessions)."""
        from .. import prefs
        on = self.plot_grid.isChecked()
        prefs.set("PlotGrid", bool(on))
        for st in self.app.stages.values():
            for p in st.findChildren(W.Plot):
                if p.grid_on or p in (self.plot, self.resid) or getattr(p, "wants_grid", False):
                    p.wants_grid = True
                    p.set_grid(on)

    # =====================================================================================
    #  The summary (updateFitSummary, clearFitSummary, fitDetailsTable)
    # =====================================================================================
    def update_summary(self, R) -> None:
        """R², large, coloured by how good it is; a red word if it needs a look."""
        r2 = R.gof["R2"]
        self.summary.setText(f"R²  {r2:.5f}")
        col = "#21803F" if r2 >= 0.99 else ("#B37A0D" if r2 >= 0.95 else "#BF3326")
        self.summary.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {col};")
        flags = []
        if not R.converged:
            flags.append("did not converge")
        nb = int(np.count_nonzero(R.at_bound))
        if nb:
            flags.append(f"{nb} at a bound")
        ba = R.gof.get("BgAbove", math.nan)
        if ba is not None and math.isfinite(ba) and ba > 0:
            flags.append("background outside its limits")
        self.fit_flag.setText("  ·  ".join(flags))
        self.fit_details.setEnabled(True)

    def clear_summary(self, text: str = "Not fitted yet") -> None:
        self.summary.setText(text)
        self.summary.setStyleSheet("font-size: 13px; color: #737380;")
        self.fit_flag.setText("")
        self.fit_details.setEnabled(False)

    def fit_details_table(self, R=None) -> pd.DataFrame:
        R = R or self.s.fit_result
        g = R.gof
        q = ["Spectrum", "R²", "Adjusted R²", "RMSE", "χ² reduced", "AIC", "BIC", "Points",
             "Free parameters", "Solver", "Converged", "Time (s)"]
        v = [R.name, f"{g['R2']:.6f}", f"{g['adjR2']:.6f}", mlab.num2fmt("%.5g", g["RMSE"]),
             mlab.num2fmt("%.5g", g["chi2red"]), mlab.num2fmt("%.5g", g["AIC"]),
             mlab.num2fmt("%.5g", g["BIC"]), str(int(g["nPoints"])),
             f"{int(g['nFree'])} of {R.model.n_params}", str(R.solver), str(bool(R.converged)).lower(),
             f"{R.elapsed:.2f}"]
        if np.any(R.at_bound):
            q.append("At a bound")
            v.append(", ".join(np.asarray(R.param_names)[np.asarray(R.at_bound, bool)]))
        ba = g.get("BgAbove", math.nan)
        if ba is not None and math.isfinite(ba):
            q.append("Background outside its limits")
            v.append(f"{int(ba)} point(s)")
        if self.refine_note.strip():
            q.append("Refine")
            v.append(self.refine_note.strip())
        return pd.DataFrame({"Quantity": q, "Value": v})

    def show_fit_details(self) -> None:
        R = self.s.fit_result
        if R is None:
            return
        from PySide6.QtWidgets import QDialog
        d = QDialog(self.window())
        d.setWindowTitle(f"Fit details · {R.name}")
        d.resize(460, 400)
        v = W.vbox(d, margins=(10, 10, 10, 10), spacing=10)
        t = W.Table(self.fit_details_table(R), fit_rows=False)
        t.setColumnWidth(0, 150)
        v.addWidget(t, 1)
        v.addWidget(W.button("Close", d.close))
        W.free_window(d).show()
        self._details = d

    # =====================================================================================
    #  Results, export, pop out, reset, folder, progress
    # =====================================================================================
    def export_fits(self, folder: str = "") -> list:
        """Write the result tables beside the data."""
        F, R = self.s.fits, self.s.fit_result
        if F is None and R is None:
            self.alert("Run a fit first.", "Nothing to export")
            return []
        if not folder:
            from PySide6.QtWidgets import QFileDialog
            folder = QFileDialog.getExistingDirectory(self, "Where should the fit results go?",
                                                      self.app.ctrl["folder"].text())
            if not folder:
                return []
        try:
            if F is not None:
                files = F.write(folder)
            else:
                from ramansuite.project import write_table
                files = [str(Path(folder) / "fit_params.csv"), str(Path(folder) / "fit_peaks.csv")]
                write_table(pd.DataFrame(R.param_table()), files[0])
                write_table(pd.DataFrame(R.peak_table()), files[1])
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Export failed")
            return []
        self.s.say("Wrote %d file(s) to %s", len(files), folder)
        return files

    def pop_out_fit(self):
        """The current fit in a figure of its own, for saving."""
        R = self.s.fit_result
        if R is None:
            self.alert("Fit a spectrum first.", "No fit")
            return None
        from PySide6.QtWidgets import QDialog
        d = QDialog(self.window())
        d.setWindowTitle(R.name)
        d.resize(900, 640)
        v = W.vbox(d, margins=(6, 6, 6, 6))
        canvas = W.mpl_canvas()
        from ramansuite.figures.recipes import fit_panel
        fit_panel(R, figure=canvas.figure)
        canvas.draw_idle()
        v.addWidget(canvas)
        W.free_window(d).show()
        self._popout = d
        return d

    def reset_model_values(self) -> None:
        """Undo a fit: put the start values back."""
        if self.model_before is None:
            self.s.say("Nothing to reset to: no fit has been run yet.")
            return
        self.s.model = self.model_before
        self.s.fit_result = None
        self.refresh_grid()
        self.refresh_plot()
        self.s.say("Parameters reset to the values before the last fit.")

    def pick_source_folder(self, folder: str = "") -> None:
        """Fit a folder that is not one of the project's."""
        if not folder:
            from PySide6.QtWidgets import QFileDialog
            start = str(self.s.project.root) if self.s.project is not None else self.app.ctrl["folder"].text()
            folder = QFileDialog.getExistingDirectory(self, "Folder of spectra to fit", start)
            if not folder:
                return
        key = self.s.sources.add_folder(folder, pattern=self.app.ctrl["pattern"].text())
        if not key:
            self.alert(f"No spectra could be read from {folder}.", "Nothing to fit")
            return
        S = self.s.sources.current()
        self.refresh_sources()
        self.s.say("Fitting the folder %s, %d spectra.", folder, S.n_spectra)

    def save_progress(self) -> None:
        """Save where you are, to carry on later: every fit so far, the model,
        the peak names and the window's settings."""
        P = self.s.project
        if P is None:
            self.alert("There is no project to save into. File > New project chooses one.", "No project")
            return
        if P.count_files("raw.data") == 0 and self.s.raw is not None:
            self.s.save_raw_variant("data")
        self.s.save_model()
        self.s.save_session()
        n = len(self.s.single_fits)
        if self.s.fits is not None:
            n = max(n, self.s.fits.n_fitted)
        W_ = self.source_set()
        m = W_.n_spectra if W_ is not None else 0
        self.s.wrote(P.folder("fit"), "Progress saved: %d of %d spectra fitted. Reopen the project to "
                                      "carry on from here.", n, m)

    def show_background_model(self):
        from ..background_window import BackgroundWindow
        s = self.spectrum_now()
        if s is None:
            self.alert("Load some data first.", "No data")
            return None
        w = W.free_window(BackgroundWindow(self))
        w.show()
        return w

    # =====================================================================================
    #  Fitting
    # =====================================================================================
    def _progress(self, title: str, what: str = ""):
        """The progress window every fit runs under: what is being fitted, how
        long it has taken, about how long is left, and Stop, which ends the
        run and keeps nothing from it (startProgress)."""
        what = self.short_name(what)
        dlg = W.progress_dialog(self, f"Starting {what}...", title)
        self.prog = dict(dlg=dlg, what=str(what), k=0, n=0, t0=None, stage="")
        # ten looks a second: the window answers between them
        mon = Monitor(self.fit_tick, period=0.1)
        dlg.canceled.connect(mon.stop)
        return dlg, mon

    @staticmethod
    def duration(sec: float) -> str:
        """12.3 s, or 4 min 05 s."""
        if not math.isfinite(sec):
            return "not known"
        if sec < 60:
            return f"{sec:.1f} s"
        return f"{int(sec // 60)} min {int(round(sec % 60)):02d} s"

    def fit_tick(self, info) -> bool:
        """A few times a second while a fit runs: the clock, and whether Stop
        has been pressed (fitTick)."""
        QApplication.processEvents()
        p = getattr(self, "prog", None)
        if not p or p["dlg"] is None:
            return False
        dlg = p["dlg"]
        if dlg.wasCanceled():
            W.progress_text(dlg, "Stopping. Nothing from this run will be kept...")
            return True
        stage = p["stage"] or "fitting"
        stage = stage[:1].upper() + stage[1:]
        head = f"{stage} {p['k']} of {p['n']}:  {p['what']}" if p["n"] > 0 else f"{stage} {p['what']}"
        if info.get("Stage"):
            head += f"  ({info['Stage']})"
        clock = "Elapsed " + self.duration(info.get("Elapsed", math.nan))
        last = getattr(self, "last_fit_seconds", math.nan)
        if p["n"] > 1 and p["k"] > 1 and p["t0"] is not None:
            per = (time.perf_counter() - p["t0"]) / (p["k"] - 1)
            clock += "   ·   about " + self.duration(per * (p["n"] - p["k"] + 1)) + " left"
            dlg.setRange(0, 1000)
            dlg.setValue(int(1000 * min(1, (p["k"] - 1) / p["n"])))
        elif p["n"] <= 1 and math.isfinite(last):
            clock += "   ·   the last fit took " + self.duration(last)
        W.progress_text(dlg, head, clock,
                        f"{info.get('Evaluations', 0)} evaluations  ·  sum of squares "
                        f"{info.get('Cost', math.nan):.4g}",
                        "Stop ends the fit now and keeps nothing from it.")
        return False

    def short_name(self, name) -> str:
        """A spectrum as the Spectrum list shows it ("12K"), not its file name."""
        S = self.source_set()
        name = str(name)
        if S is None or not name:
            return name
        names = getattr(self, "_short", None)
        if names is None or names[0] is not S:
            shown = self.s.display_names(S, self.s.sources.selected)
            names = (S, {str(S.get(k).name): shown[k] for k in range(S.n_spectra)})
            self._short = names
        return names[1].get(name, name)

    def prog_step(self, k: int, n: int, what: str, stage: str = "fitting") -> None:
        p = getattr(self, "prog", None)
        if not p:
            return
        p.update(k=k, n=n, what=self.short_name(what), stage=stage)
        if p["t0"] is None:
            p["t0"] = time.perf_counter()

    def _fit(self, s, M, mon):
        return fit_spectrum(s, M, range=self.fit_range(), weights=self.weights.currentText(),
                            solver=self.solver.currentText(), multi_start=self.starts.value(),
                            background=self.background_rule(), monitor=mon)

    def do_fit(self):
        s = self.spectrum_now()
        if s is None:
            self.alert("Load and correct some data first (stages 1-2).", "No data")
            return None
        if self.s.model.n_terms == 0:
            self.alert("The model is empty. Add a component, or press Auto-model to have one built "
                       "from the data.", "No model")
            return None
        self.model_before = self.s.model
        dlg, mon = self._progress("Fitting", s.name)
        try:
            x, y = self.fit_data(s)
            M0 = self.prepare_model(self.s.model, x, y)
            self.prog["stage"] = "fitting"
            R = self._fit(s, M0, mon)
            self.prog["stage"] = "refining"
            R, note = self.refine_fit(s, R, mon)
            self.last_fit_seconds = mon.elapsed()
        except FitCancelled:
            dlg.close()
            self.s.say("Fit stopped after %.1f s. Nothing was changed: the parameters are as they "
                       "were.", mon.elapsed())
            return None
        except Exception as e:  # noqa: BLE001
            dlg.close()
            self.alert(str(e), "Fit failed")
            return None
        dlg.close()
        self.adopt_fit(R)
        self.show_all_components()
        self.s.single_fits[s.name] = R
        F = self.s.fits
        k = self.fit_index()
        if F is not None and k < F.n_spectra and (F.results[k] is None or F.results[k].name == s.name):
            F.results[k] = R
            F.ok[k] = True
            F.errors[k] = ""
        self.refine_note = note
        self.update_summary(R)
        self.say_outcome(R)
        if self.s.auto_save:
            self.s.save_model()
        return R

    def adopt_fit(self, R) -> None:
        """The solution becomes the next seed."""
        self.s.fit_result = R
        self.s.model = R.model

    def refine_fit(self, s, R, mon):
        """Fit again until chi^2 stops improving, easing open any bound the
        solution has come to rest against (never past the component's own)."""
        if not self.auto_refine.isChecked():
            return R, ""
        best, widened = R, []
        for p in range(1, 4):
            M2, moved = _ease_bounds(best.model, best)
            if not moved and p > 1:
                break
            mon.reset(f"refine pass {p} of up to 3")
            try:
                R2 = self._fit(s, M2, mon)
            except FitCancelled:
                raise
            except Exception:  # noqa: BLE001
                break
            if not _better(R2, best):
                break
            best = R2
            widened += moved
        note = ("  Eased: " + ", ".join(dict.fromkeys(widened)) + ".") if widened else ""
        return best, note

    def say_outcome(self, R) -> None:
        """A single fit on the status line (sayFitOutcome): what it did, whether
        or not anything moved, refitting from a solution lands back on it."""
        moved = ""
        B = self.model_before
        if B is not None and B.n_params == np.size(R.p):
            p0 = B.start()
            step = np.abs(np.ravel(R.p) - p0) / np.maximum(np.abs(p0), 1e-12)
            if np.all(step < 1e-6):
                moved = "  Nothing moved: it was already at a minimum."
        at_bound = ""
        if np.any(R.at_bound):
            nm = R.param_names
            at_bound = "  Held at a bound: " + ", ".join(
                nm[i] for i in np.flatnonzero(R.at_bound)) + "."
        bad = "" if R.converged else "  DID NOT CONVERGE."
        self.s.say("Fitted %s: R^2 %.5f, RMSE %.4g.%s%s%s%s", R.name, R.gof["R2"], R.gof["RMSE"],
                   bad, at_bound, moved, self.refine_note)

    def do_fit_all(self):
        W_ = self.source_set()
        if W_ is None or W_.n_spectra == 0:
            self.alert("Load and correct some data first (stages 1-2).", "No data")
            return None
        if self.s.model.n_terms == 0:
            self.alert("The model is empty.", "No model")
            return None
        order = self.batch_order(W_)
        if order is None:
            self.s.say("Choose the spectra and their order, then press Fit all.")
            return None
        self.model_before = self.s.model
        dlg, mon = self._progress("Fitting the series", "")
        self.prog["t0"] = time.perf_counter()

        def prog(k, tot, name):
            """Before each spectrum of a batch: where it has got to (batchProgress)."""
            if dlg.wasCanceled():
                raise FitCancelled()
            name = self.short_name(name)
            self.prog.update(k=k, n=tot, what=name, stage="fitting")
            dlg.setRange(0, 1000)
            dlg.setValue(int(1000 * min(1, (k - 1) / max(tot, 1))))
            clock = ""
            if k > 1:
                el = time.perf_counter() - self.prog["t0"]
                clock = (f"Elapsed {self.duration(el)}   ·   about "
                         f"{self.duration(el / (k - 1) * (tot - k + 1))} left")
            W.progress_text(dlg, f"Fitting {k} of {tot}:  {name}", clock,
                            "Stop ends the run now and keeps nothing from it.")
            QApplication.processEvents()

        M0 = self.s.model
        prep = None
        if self.bounds.currentData() == "data":
            prep = lambda M, x, y: self.prepare_model(M, x, y)  # noqa: E731
        else:
            s1 = self.spectrum_now()
            if s1 is not None:
                M0 = self.prepare_model(M0, *self.fit_data(s1))
        try:
            F = fit_set(W_, M0, range=self.fit_range(), weights=self.weights.currentText(),
                        solver=self.solver.currentText(), multi_start=self.starts.value(),
                        background=self.background_rule(), order=order,
                        seed=self.seed.currentData(), monitor=mon, prepare=prep, progress=prog)
            F = self.refine_series(F, mon)
        except FitCancelled:
            dlg.close()
            # stopped: the run is thrown away whole; the fits from before it,
            # and the parameters, are as they were
            if self.model_before is not None:
                self.s.model = self.model_before
            self.s.say("Batch fit stopped after %.1f s. Nothing from it was kept; the fits and "
                       "parameters are as they were.", mon.elapsed())
            return None
        except Exception as e:  # noqa: BLE001
            dlg.close()
            self.alert(str(e), "Batch fit failed")
            return None
        dlg.close()
        self.s.fits = F
        k = self.fit_index()
        if k < F.n_spectra and F.results[k] is not None:
            self.adopt_fit(F.results[k])
            self.show_all_components()
            self.update_summary(F.results[k])
        self.refresh_plot()
        G = F.gof_table()
        worst = np.nanmin(G["R2"].to_numpy(float)) if F.n_fitted else math.nan
        asked = len(F.order)
        failed = asked - F.n_fitted
        msg = f"Fitted {F.n_fitted} of {asked} spectra in {F.elapsed:.1f} s.  worst R² = {worst:.5f}"
        bad = failed + int(np.count_nonzero(~G["Converged"].to_numpy(bool) & np.asarray(F.ok, bool)))
        if bad:
            msg += f"   {bad} need looking at: see Results."
        self.s.say(msg)
        if self.s.auto_save:
            self.s.save_fits(self.fit_settings())
        if failed and self.app.interactive:
            QMessageBox.warning(self, "Some fits failed",
                                f"{failed} of {asked} spectra did not fit. Their rows are kept in the "
                                "results with the reason, so nothing disappears silently.")
        self.s.emit("fits", F)
        return F

    def refine_series(self, F, mon):
        """Refine every spectrum in a batch, not just one: each carried on until
        its own chi^2 stops improving, easing open any bound it came to rest
        against (refineSeries). The batch's Stop stops this too."""
        if not self.auto_refine.isChecked() or F is None:
            return F
        S = self.source_set()
        if S is None:
            return F
        n = min(F.n_spectra, S.n_spectra)
        n_better = 0
        if getattr(self, "prog", None):
            self.prog.update(n=n, t0=time.perf_counter())
        for k in range(n):
            R = F.results[k]
            if R is None or not F.ok[k]:
                continue
            self.prog_step(k + 1, n, R.name, "refining")
            mon.reset("")
            try:
                R2, _ = self.refine_fit(S.get(k), R, mon)
            except FitCancelled:
                raise
            except Exception:  # noqa: BLE001 (this one keeps the fit the batch gave it)
                continue
            if _better(R2, R):
                F.results[k] = R2
                n_better += 1
        if n_better:
            self.s.note(f"refined {n_better} of {n} spectra further")
        return F

    def fit_settings(self) -> dict:
        a, b = self.fit_range()
        return dict(Range=[a, b], Weights=self.weights.currentText(), Solver=self.solver.currentText(),
                    Restarts=self.starts.value(), BatchOrder=self.order.currentData(),
                    Seed=self.seed.currentData(), Background=self.background_rule())

    def final_series(self):
        """Each spectrum's latest fit, gathered into one series: the batch
        result where there is one (Fit spectrum on a spectrum updates it), its
        own single fit where there is not (finalSeries)."""
        from ramansuite.fit.series import Series
        S = self.source_set()
        if S is None or S.n_spectra == 0:
            return None
        n = S.n_spectra
        res, ok, err = [None] * n, np.zeros(n, bool), ["not fitted"] * n
        B = self.s.fits
        tmpl = None
        for k in range(n):
            s = S.get(k)
            if B is not None and k < B.n_spectra and B.ok[k] and self.same_spectrum(B.results[k], s):
                R = B.results[k]
            else:
                R = self.s.single_fits.get(s.name)
            if R is not None:
                res[k], ok[k], err[k] = R, True, ""
                if tmpl is None:
                    tmpl = R.model
        if not ok.any():
            return None
        if B is not None and B.n_spectra == n and all(r is b for r, b in zip(res, B.results)):
            return B                         # the batch as it is: nothing added to it
        return Series(results=res, ok=ok, errors=err, template=tmpl, meta=S.meta.copy(),
                      name=B.name if B is not None else str(getattr(S, "name", "") or ""),
                      range=self.fit_range(), order=np.flatnonzero(ok))

    def _ask(self, title: str, text: str, yes: str, no: str, icon=QMessageBox.Question) -> bool:
        box = QMessageBox(icon, title, text, parent=self)
        a = box.addButton(yes, QMessageBox.AcceptRole)
        box.addButton(no, QMessageBox.RejectRole)
        box.setDefaultButton(a)
        box.exec()
        return box.clickedButton() is a

    def do_final_fit(self, confirm: bool | None = None):
        """Accept the fits, save them, and hand them to stage 4. Asks first:
        this is the set every later stage uses (doFinalFit)."""
        F = self.final_series()
        if F is None:
            self.alert("Nothing has been fitted yet. Fit the spectra first (Fit spectrum, or Fit all).",
                       "No fits")
            return None
        confirm = self.app.interactive if confirm is None else confirm
        if confirm:
            txt = "Peaks and Physics will use this accepted set.\nDestination: 03 Fitting / final"
            if F.n_fitted < F.n_spectra:
                txt += f"\n{F.n_spectra - F.n_fitted} of {F.n_spectra} spectra have no fit and will be left out"
                miss = [str(F.meta["Name"].iloc[k]) for k in range(F.n_spectra) if not F.ok[k]] \
                    if "Name" in F.meta else []
                if miss:
                    txt += ": " + ", ".join(miss[:6]) + (", ..." if len(miss) > 6 else "")
                txt += "."
            if self.s.final_fits is not None:
                txt += "\nThe final set already saved will be replaced."
            if not self._ask(f"Save {F.n_fitted} fitted {theme.plural(F.n_fitted, 'spectrum', 'spectra')} "
                             "as final?", txt, "Save as final", "Cancel"):
                return None
        self.s.final_fits = F
        msg = f"Final save: {F.n_fitted} of {F.n_spectra} spectra"
        if F.n_fitted < F.n_spectra:
            msg += f" ({F.n_spectra - F.n_fitted} without a fit are left out)"
        f = self.s.save_final_fits(msg + ", saved to 03 Fitting/final. Stage 4 plots their parameters.")
        if f is None:
            self.s.say(msg)
        self.s.emit("final", F)
        # the handoff: offered, never forced
        if confirm and self._ask("Saved as final", f"Final set saved: {F.n_fitted} / {F.n_spectra}.",
                                 "Open Peaks", "Stay here", QMessageBox.Information):
            self.app.show_stage("peaks")
        return F

    # =====================================================================================
    #  The plot
    # =====================================================================================
    def curve_span(self):
        s = self.spectrum_now()
        a, b = self.fit_range()
        if s is not None and not math.isfinite(a):
            a, b = float(np.nanmin(s.x)), float(np.nanmax(s.x))
        return (a, b) if math.isfinite(a) else (0.0, 1.0)

    def plot_label(self, s) -> str:
        """The fit plot's title: the value the series runs in ("11 K"), or the name."""
        units = dict(Temperature="K", Pressure="GPa", Field="T", Position="um", Time="s")
        for v, u in units.items():
            val = s.meta.get(v) if isinstance(getattr(s, "meta", None), dict) else None
            try:
                val = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                return f"{mlab.num2fmt('%g', val)} {u}"
        return str(s.name)

    @deferred("plot")
    def refresh_plot(self, keep_view: bool = False, model=None) -> None:
        """The spectrum, the points fitted, every term and the total, the range's
        edges, and the residual under it (FitStage.refreshFitPlot)."""
        if not self.built:
            return
        p, r = self.plot, self.resid
        self.term_curves = []
        had = bool(p.getPlotItem().listDataItems())
        vr = p.getPlotItem().getViewBox().viewRange() if keep_view and had else None
        p.clear_all()
        r.clear_all()
        s = self.spectrum_now()
        if s is None:
            p.setTitle("No data loaded")
            return
        a, b = self.fit_range()
        x, y = self.fit_data(s)
        p.line(s.x, s.y, colour=(191, 191, 204), width=0.8)
        p.plot(x, y, pen=None, symbol="o", symbolSize=4, symbolBrush=None,
               symbolPen=pg.mkPen((89, 89, 102), width=0.8))
        M = self.s.model if model is None else model
        R = self.s.fit_result if model is None else None
        fitted = R is not None and R.name == s.name
        sel = self.selected_term_index()
        self.update_sel_term_note(sel)
        pv = None
        if M.n_terms and x.size:
            xf = np.linspace(float(np.min(x)), float(np.max(x)), max(600, x.size))
            pv = M.start()
            if fitted and R.param_names == M.param_names and self.showing_kept_fit():
                pv = np.asarray(R.p, float)
            try:
                Yt = M.eval_terms(pv, xf)
            except Exception as e:  # noqa: BLE001
                self.s.say("Could not draw the model: %s", e)
                Yt = np.zeros((xf.size, 0))
            total = Yt.sum(axis=1) if Yt.size else np.zeros_like(xf)
            floors = np.zeros_like(Yt)
            base = np.zeros_like(xf)
            on_bg = self.on_bg.isChecked()
            if on_bg and Yt.size:
                Yt, base, floors = M.display_terms(Yt, xf)
            is_bg = np.array([t.comp.kind == "background" for t in M.terms])
            cmap = self.term_colours(M) if len(M.labels) == Yt.shape[1] else _lines(Yt.shape[1])
            self.term_curves = []           # what termAt finds: each term's curve, as drawn
            if 1 <= sel <= Yt.shape[1]:
                self.term_curves.append((sel, xf, Yt[:, sel - 1]))
                c = cmap[sel - 1]
                k = sel - 1
                floor_y = np.full_like(xf, min(0.0, float(np.nanmin(Yt[:, k])))) if is_bg[k] else floors[:, k]
                ok = np.isfinite(Yt[:, k]) & np.isfinite(floor_y)
                if ok.sum() >= 2:
                    up = pg.PlotDataItem(xf[ok], Yt[ok, k])
                    dn = pg.PlotDataItem(xf[ok], floor_y[ok])
                    fill = pg.FillBetweenItem(up, dn, brush=pg.mkBrush(*_rgb(c), int(0.13 * 255)))
                    p.addItem(fill)
                p.line(xf, Yt[:, k], colour=_rgb(c), width=2.4, decimated=False)
            if self.show_components.isChecked() and Yt.shape[1] > 1:
                for k in range(Yt.shape[1]):
                    if k == sel - 1:
                        continue
                    p.line(xf, Yt[:, k], colour=_rgb(cmap[k]), width=1.1 if sel else 1.3,
                           style=Qt.DashLine, decimated=False)
                    self.term_curves.append((k + 1, xf, Yt[:, k]))
            if on_bg and int(is_bg.sum()) > 1:
                p.line(xf, base, colour=(77, 77, 92), width=1.6, style=Qt.DashDotLine, decimated=False)
            p.line(xf, total, colour=(217, 38, 38) if fitted else (115, 115, 128), width=1.8,
                   decimated=False)
        from ramansuite.figures import x_label, y_label
        p.labels("", W.tex_text(y_label(s.y_unit)))
        # a little air either side of the fit range: the excluded data shows as
        # a shaded margin, and the edges sit inside the axes where they can be grabbed
        if math.isfinite(a):
            pad = max(0.10 * (b - a), 0.03 * (float(np.nanmax(s.x)) - float(np.nanmin(s.x))))
            p.getPlotItem().getViewBox().setXRange(a - pad, b + pad, padding=0)
            ys = [y] + ([total] if pv is not None and M.n_terms and x.size else [])
            yy = np.concatenate([np.asarray(v, float) for v in ys]) if ys else y
            yy = yy[np.isfinite(yy)]
            if yy.size:
                p.nice_y(float(yy.min()), float(yy.max()))
        else:
            p.nice_range()
        self.range_pick.draw_edges()
        self.bound_handles.items = []
        if self.show_bounds.isChecked() and self.sel_param and model is None:
            self.bound_handles.draw(self.sel_param)
        p.setTitle(self.plot_label(s))
        if fitted:
            r.line(R.x, R.residual, colour=(51, 102, 179), width=0.9)
            r.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen((153, 153, 153))))
        elif M.n_terms and pv is not None and x.size:
            try:
                r.line(x, y - M.eval(pv, x), colour=(128, 128, 140), width=0.9, style=Qt.DashLine)
                r.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen((153, 153, 153))))
            except Exception:  # noqa: BLE001
                pass
        r.labels(W.tex_text(x_label(s.x_unit)), "Residual")
        r.nice_range(x=False)
        if vr is not None:
            p._nice = None                     # the zoom kept, not MATLAB's limits
            p.getPlotItem().getViewBox().setRange(xRange=vr[0], yRange=vr[1], padding=0)

    def showing_kept_fit(self) -> bool:
        return True

    def on_plot_click(self, ev) -> None:
        """The right button opens the plot's menu (fillPlotMenu); with "click
        adds a peak" on, a press places a new peak there (onFitAxesClick)."""
        vb = self.plot.getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pt = vb.mapSceneToView(ev.scenePos())
        if getattr(ev, "button", lambda: Qt.LeftButton)() == Qt.RightButton:
            ev.accept()
            self.plot_menu(float(pt.x()), float(pt.y())).exec(ev.screenPos().toPoint())
            return
        if not self.click_seed.isChecked() or self.plot.mode or ev.double():
            return
        self.add_peak_at(float(pt.x()), self.peak_list.currentText())


    # =====================================================================================
    #  Tables, snapshots
    # =====================================================================================
    def fit_data_table(self) -> pd.DataFrame:
        """The fit plot as columns (fitDataTable): x, data, one column per
        component, the total and the residual, on the measured points of the
        fit range; from the start values when this spectrum is not fitted."""
        s = self.spectrum_now()
        if s is None:
            return pd.DataFrame()
        M = self.s.model
        R = self.s.fit_result
        if R is not None and self.same_spectrum(R, s):
            x, y, p = np.asarray(R.x, float), np.asarray(R.y, float), np.asarray(R.p, float)
            if p.size != M.n_params:
                M = R.model
        else:
            x, y = self.fit_data(s)
            p = M.start()
        D = pd.DataFrame({"x": x, "data": y})
        if M.n_terms > 0:
            Yt = M.eval_terms(p, x)
            total = Yt.sum(axis=1)
            # copied for pasting into Origin or Excel: every column at every x
            if self.on_bg.isChecked():
                Yt = M.display_terms(Yt, x, mode="stacked")[0]
            used = {"x", "data", "fit", "residual"}
            for j, lbl in enumerate(M.labels):
                n = mlab.make_valid_name(self.s.peak_name(lbl))
                while n in used:
                    n += "_1"
                used.add(n)
                D[n] = Yt[:, j]
            D["fit"] = total
            D["residual"] = y - total
        return D

    def copy_params(self) -> None:
        """Every parameter on the clipboard, tab separated with a header row:
        Term, Name, Parameter, Value, Std error (when this spectrum has been
        fitted with this model), Lower, Upper, Fixed (copyParams)."""
        M = self.s.model
        if M.n_terms == 0:
            self.alert("Add a peak or a background first.", "Nothing to copy")
            return
        R = self.s.fit_result
        se = None
        if (R is not None and self.same_spectrum(R, self.spectrum_now())
                and list(R.param_names) == list(M.param_names) and np.size(R.se) == len(M.param_names)):
            se = np.asarray(R.se, float)
        g = lambda v: mlab.num2fmt("%.10g", float(v))  # noqa: E731
        head = ["Term", "Name", "Parameter", "Value"] + (["Std error"] if se is not None else []) + \
               ["Lower", "Upper", "Fixed"]
        rows, k = ["\t".join(head)], 0
        for T in M.terms:
            for p, nm in enumerate(T.comp.param_names):
                r = [T.label, self.s.peak_name(T.label), nm, g(T.p0[p])]
                if se is not None:
                    r.append(g(se[k]))
                r += [g(T.lower[p]), g(T.upper[p]), "yes" if bool(T.fixed[p]) else "no"]
                rows.append("\t".join(r))
                k += 1
        QApplication.clipboard().setText("\n".join(rows))
        self.s.say("Copied %d parameters of %d terms%s to the clipboard.", k, M.n_terms,
                   " with their standard errors" if se is not None else "")

    def copy_fit_data(self) -> None:
        """The fit plot's numbers on the clipboard (copyFitData)."""
        T = self.fit_data_table()
        if T.empty:
            self.alert("Load a spectrum first.", "Nothing to copy")
            return
        head = "\t".join(map(str, T.columns))
        body = "\n".join("\t".join(mlab.num2fmt("%.10g", v) for v in row) for row in T.to_numpy(float))
        QApplication.clipboard().setText(head + "\n" + body)
        s = self.spectrum_now()
        R = self.s.fit_result
        what = "fit" if R is not None and self.same_spectrum(R, s) else "start values"
        self.s.say("Copied %d rows x %d columns (%s, %s) to the clipboard.", len(T), T.shape[1],
                   self.plot_label(s), what)

    def show_results(self) -> None:
        """The batch results as tables, plus a trend plot (showFitResults)."""
        if self.s.fits is None and self.s.fit_result is None:
            self.alert("Run a fit first.", "No results")
            return None
        from ..fit_dialogs import ResultsWindow
        w = ResultsWindow(self)
        W.free_window(w)
        w.show()
        return w

    def snapshot_now(self, name: str = "") -> int | None:
        from ..fit_tree import capture_snapshot
        if not name and self.app.interactive:
            name, ok = QInputDialog.getText(self, "Snapshot", "A name for the fit as it is now",
                                            text=f"Snapshot {len(self.s.snapshots) + 1}")
            if not ok:
                return None
        try:
            return capture_snapshot(self, name)
        except ValueError as e:
            self.alert(str(e), "Snapshot")
            return None

    def show_snapshots(self) -> None:
        from ..fit_tree import SnapshotWindow
        w = W.free_window(SnapshotWindow(self.app))
        w.show()
        return w

    def show_fit_tree(self) -> None:
        from ..fit_tree import FitTree
        w = W.free_window(FitTree(self.app))
        w.show()
        return w

    # =====================================================================================
    #  Peaks one at a time, the batch order, the resolution
    # =====================================================================================
    def fit_peaks_alone(self, which: str = "selected") -> bool:
        """One peak fitted by itself over its own stretch, centre ± 3 FWHM,
        with every other term held; or each peak in turn, strongest first.
        The fitted values become start values; nothing else changes."""
        s = self.spectrum_now()
        if s is None:
            self.alert("Load and correct some data first (stages 1-2).", "No data")
            return False
        M = self.s.model
        pk = [k for k, t in enumerate(M.terms) if t.comp.kind == "peak"]
        if not pk:
            self.alert("The model has no peaks to fit. Add one first.", "No peaks")
            return False
        from ramansuite.fit import term_shape
        if which == "selected":
            if self.selected_term not in M.labels or M.labels.index(self.selected_term) not in pk:
                self.alert("Select the peak first: click one of its rows in the parameters. (Each "
                           "peak fits them all, one at a time.)", "Which peak?")
                return False
            order = [M.labels.index(self.selected_term)]
        else:
            h = [term_shape(M.terms[k].comp, M.terms[k].p0)[2] for k in pk]
            order = [pk[i] for i in np.argsort(h)[::-1]]
        x, y = self.fit_data(s)
        rng = self.fit_range()
        if not all(math.isfinite(v) for v in rng):
            rng = (float(np.min(x)), float(np.max(x)))
        self.model_before = M
        dlg, mon = self._progress("Fitting", "peaks one at a time")
        done = []
        try:
            for n_, t in enumerate(order, start=1):
                self.prog_step(n_, len(order) * (len(order) > 1), f"{M.labels[t]} on its own")
                T = M.terms[t]
                free = [not T.fixed[j] and not T.tie[j] for j in range(T.comp.n_params)]
                if not any(free):
                    continue
                xp, fw, _ = term_shape(T.comp, T.p0)
                if not fw > 0:
                    fw = (rng[1] - rng[0]) / 20
                lo, hi = max(rng[0], xp - 3 * fw), min(rng[1], xp + 3 * fw)
                if np.count_nonzero((x >= lo) & (x <= hi)) < sum(free) + 3:
                    lo, hi = rng
                Ml = self.prepare_model(M, x, y, labels=[M.labels[t]])
                for k, lab in enumerate(Ml.labels):
                    if k == t:
                        continue
                    for pn in Ml.terms[k].comp.param_names:
                        Ml = Ml.set_param(f"{lab}.{pn}", tie="")
                        Ml = Ml.set_param(f"{lab}.{pn}", fixed=True)
                R = fit_spectrum(s, Ml, range=(lo, hi), weights=self.weights.currentText(),
                                 solver=self.solver.currentText(), monitor=mon)
                i0 = sum(M.terms[k].p0.size for k in range(t))
                p = R.p[i0:i0 + T.p0.size]
                Tn = Ml.terms[t]
                for j, pn in enumerate(T.comp.param_names):
                    nm = f"{M.labels[t]}.{pn}"
                    M = M.set_param(nm, lower=float(Tn.lower[j]), upper=float(Tn.upper[j]))
                    M = M.set_param(nm, value=float(min(max(p[j], Tn.lower[j]), Tn.upper[j])))
                done.append(f"{M.labels[t]} over {lo:.4g}-{hi:.4g}")
        except FitCancelled:
            dlg.close()
            self.s.say("Stopped. Nothing was changed: the parameters are as they were.")
            return False
        except Exception as e:  # noqa: BLE001
            dlg.close()
            self.alert(str(e), "Could not fit the peak")
            return False
        dlg.close()
        self.s.fit_result = None
        self.s._last_push = 0
        self.s.model = M
        self.summary.setText("Peaks fitted one at a time")
        if done:
            self.s.say("Fitted on its own, the rest held: %s. These are the start values now; "
                       "press Fit this spectrum to fit everything from here.", "; ".join(done))
        else:
            self.s.say("Nothing to fit: every parameter of that peak is fixed or tied.")
        return bool(done)

    def fit_sliding(self):
        """Fit the spectrum on screen in a window that grows from left to right
        (FitStage.fitSliding). The window starts at the left end of the fit
        range and first reaches just past the leftmost peak (3 FWHM); that is
        fitted with the background. Then its right edge moves on, to the next
        peak (Sliding step 0) or by the step set under Fit options, and every
        peak it has reached is fitted again together, each starting from where
        the last fit left it. The last fit covers the whole range; Fit spectrum
        then runs from there, with refine and every other setting. The spectrum
        on screen only, not the batch."""
        s = self.spectrum_now()
        if s is None:
            self.alert("Load and correct some data first (stages 1-2).", "No data")
            return None
        M = self.s.model
        peaks = [k for k, t in enumerate(M.terms) if t.comp.kind == "peak"]
        if not peaks:
            self.alert("The model has no peaks. Add some first.", "No peaks")
            return None
        from ramansuite.fit import term_shape
        x, y = self.fit_data(s)
        rng = self.fit_range()
        if not all(math.isfinite(v) for v in rng):
            rng = (float(np.min(x)), float(np.max(x)))
        # the peaks from left to right, each with its FWHM
        xc = np.zeros(len(peaks))
        fw = np.zeros(len(peaks))
        for i, k in enumerate(peaks):
            T = M.terms[k]
            xc[i], fw[i], _ = term_shape(T.comp, T.p0)
            if not fw[i] > 0:
                fw[i] = (rng[1] - rng[0]) / 20
        o = np.argsort(xc, kind="stable")
        xc, fw = xc[o], fw[o]
        peaks = [peaks[i] for i in o]
        # where the window's right edge stops
        dx = self.sliding_step()
        first = min(rng[1], xc[0] + 3 * fw[0])
        if dx > 0:
            edges = np.arange(first, rng[1] + dx * 1e-9, dx)    # first:dx:rng(2)
            edges = edges[edges <= rng[1]]
        else:
            edges = np.minimum(rng[1], xc + 3 * fw)
        edges = np.unique(np.concatenate([edges, [rng[1]]]))
        edges = edges[edges > rng[0] + 4 * float(np.median(np.diff(x)))]
        others = [M.labels[k] for k, t in enumerate(M.terms) if t.comp.kind != "peak"]
        self.model_before = M
        dlg, mon = self._progress("Fitting", "a window sliding left to right")
        n_fits = 0
        try:
            for n, e in enumerate(edges):
                # every peak whose left flank the window has reached
                inside = [peaks[i] for i in range(len(peaks)) if xc[i] - 1.5 * fw[i] < e]
                if not inside:
                    continue
                k = (x >= rng[0]) & (x <= e)
                keep = [M.labels[i] for i in inside] + others
                if np.count_nonzero(k) < 5:
                    continue
                Ml = M
                for lab in [l for l in M.labels if l not in keep]:
                    Ml = Ml.remove(lab)
                Ml = self.prepare_model(Ml, x[k], y[k])
                if sum(int(np.count_nonzero(~np.asarray(t.fixed, bool))) for t in Ml.terms) >= np.count_nonzero(k):
                    continue
                self.prog_step(n + 1, len(edges), f"{rng[0]:.4g} to {e:.4g}: "
                               + ", ".join(M.labels[i] for i in inside))
                mon.reset("")
                R = fit_spectrum(s, Ml, range=(rng[0], float(e)), weights=self.weights.currentText(),
                                 solver=self.solver.currentText(), background=self.background_rule(),
                                 monitor=mon)
                # the fitted values back into the whole model, by label, with
                # the bounds they were fitted in
                terms, i0 = list(M.terms), 0
                labels = list(M.labels)
                for Tn in Ml.terms:
                    m = Tn.p0.size
                    p = np.ravel(R.p)[i0:i0 + m]
                    i0 += m
                    terms[labels.index(Tn.label)] = Tn.with_(p0=np.fmin(np.fmax(p, Tn.lower), Tn.upper))
                M = M._copy(terms=tuple(terms))
                n_fits += 1
        except FitCancelled:
            dlg.close()
            self.s.model = self.model_before
            self.s.say("Stopped. Nothing was changed: the parameters are as they were.")
            return None
        except Exception as e:  # noqa: BLE001
            dlg.close()
            self.s.model = self.model_before
            self.alert(str(e), "Sliding fit failed")
            return None
        dlg.close()
        self.s.fit_result = None
        self.s._last_push = 0
        self.s.model = M
        self.s.say("Sliding window: %d fit(s), left to right over %.4g-%.4g; now the whole spectrum "
                   "from there.", n_fits, rng[0], rng[1])
        return self.do_fit()

    def sliding_step(self) -> float:
        """How far the sliding window moves each time, in the x units; 0 means
        one peak at a time."""
        return max(float(self.slide_step.value()), 0.0)

    def on_batch_order(self) -> None:
        if self.order.currentData() == "custom" and self.app.interactive:
            self.choose_custom_order()

    def choose_custom_order(self) -> list[int]:
        W_ = self.source_set()
        if W_ is None or W_.n_spectra == 0:
            self.alert("Load some spectra first.", "No data")
            return []
        from ..dialogs import OrderDialog
        d = OrderDialog(self.app, W_, self.custom_order)
        if d.exec():
            pick = d.order()
            self.custom_order = pick
            names = [d.names[k] for k in pick]
            self.s.say("Custom batch order: %d spectra, %s.", len(pick),
                       ", ".join(names[:4]) + (", ..." if len(pick) > 4 else ""))
        elif not self.custom_order:
            # nothing chosen before either: back to a plain order
            W.set_combo(self.order, "ascending")
        return self.custom_order

    def batch_order(self, W_):
        """What Fit all is given as its Order: a mode, or the indices chosen
        for a custom run (asking for them if needed) (batchOrder)."""
        v = self.order.currentData()
        if v != "custom":
            return v
        order = [k for k in self.custom_order if 0 <= k < W_.n_spectra]
        if not order:
            if self.app.interactive:
                self.choose_custom_order()
            return None
        return order

    def sync_resolution(self) -> None:
        r = self.s.resolution()
        self.res_wg.blockSignals(True)
        self.res_wg.setValue(r if math.isfinite(r) else 0)
        self.res_wg.blockSignals(False)
        from ramansuite.model import get
        try:
            show = "wG" in get(self.peak_list.currentText()).param_names
        except Exception:  # noqa: BLE001
            show = False
        self.res_row.setVisible(show)
        # its row closes up when the shape has no Gaussian width


    @staticmethod
    def has_gaussian_width(M, labels) -> bool:
        return any("wG" in t.comp.param_names for t in M.terms if not labels or t.label in labels)

    def on_resolution(self, r: float) -> None:
        self.s.set_resolution(r)
        if not r > 0:
            self.s.say("No instrument resolution: Voigt widths are left free.")
            return
        M = self.s.model
        if self.has_gaussian_width(M, []):
            from ramansuite.fit import set_resolution
            self.s.fit_result = None
            self.s._last_push = 0
            self.s.model = set_resolution(M, r, fix=self.res_fix.isChecked())
        self.s.say("Instrument resolution %.3g cm⁻¹: every Voigt's wG is %s, its wL set to keep the peak's "
                   "width and its area its height.", r,
                   "held at it" if self.res_fix.isChecked() else "started at it")

    def finish_new_terms(self, M, labels):
        """What every new term gets: finite bounds from the data, and, a
        Voigt, the instrument resolution, asked for once when not known."""
        s = self.spectrum_now()
        if s is not None:
            x, y = self.fit_data(s)
            M = self.prepare_model(M, x, y, labels=labels)
        if not self.has_gaussian_width(M, labels):
            return M
        r = self.s.resolution()
        if not math.isfinite(r) and self.app.interactive and not self.asked_resolution:
            self.asked_resolution = True
            from ..fit_dialogs import ResolutionDialog
            d = ResolutionDialog(self, hold=self.res_fix.isChecked())
            if d.exec() and d.value > 0:
                self.res_fix.setChecked(d.hold())
                self.s.set_resolution(d.value)
                r = d.value
        self.sync_resolution()
        if math.isfinite(r):
            from ramansuite.fit import set_resolution
            M = set_resolution(M, r, fix=self.res_fix.isChecked(), labels=labels)
        return M


def _better(A, B) -> bool:
    if A is None or not A.converged:
        return False

    def v(R):
        c = R.gof.get("chi2red", math.inf)
        return c if math.isfinite(c) else R.gof.get("SSE", math.inf)

    a, b = v(A), v(B)
    return math.isfinite(a) and math.isfinite(b) and a < b * (1 - 1e-6)


def _ease_bounds(M: Model, R):
    """Widen every bound the solution rests on, by a tenth of the interval,
    never past the component's own bound."""
    moved = []
    if R is None or M.n_terms == 0:
        return M, moved
    names = M.param_names
    lo, up, fx = M.lower(), M.upper(), M.fixed()
    lk = M.bounds_locked()
    atb = np.asarray(R.at_bound, bool)
    if atb.size != len(names):
        return M, moved
    for i in np.flatnonzero(atb):
        if fx[i] or lk[i]:
            continue
        try:
            t, p = M.param_index(names[i])
            dlo, dup = M.terms[t].comp.bounds()
        except Exception:  # noqa: BLE001
            continue
        v = float(R.p[i])
        span = up[i] - lo[i]
        if not math.isfinite(span) or span <= 0:
            span = max(abs(v), 1)
        step = 0.1 * span
        at_lo = math.isfinite(lo[i]) and abs(v - lo[i]) <= abs(v - up[i])
        try:
            if at_lo:
                want = lo[i] - step
                if p < len(dlo):
                    want = max(want, dlo[p])
                if want < lo[i] - np.spacing(lo[i]):
                    M = M.set_param(names[i], lower=float(want))
                    moved.append(names[i])
            elif math.isfinite(up[i]):
                want = up[i] + step
                if p < len(dup):
                    want = min(want, dup[p])
                if want > up[i] + np.spacing(up[i]):
                    M = M.set_param(names[i], upper=float(want))
                    moved.append(names[i])
        except Exception:  # noqa: BLE001
            pass
    return M, moved


# =========================================================================================
#  The parameter grid (ParamGrid.makeParamGrid, fillParamGrid, bandByTerm, markBounds)
# =========================================================================================
LINES = [(0, 0.447, 0.741), (0.850, 0.325, 0.098), (0.929, 0.694, 0.125), (0.494, 0.184, 0.556),
         (0.466, 0.674, 0.188), (0.301, 0.745, 0.933), (0.635, 0.078, 0.184)]


def _lines(n: int):
    """MATLAB's lines colormap: the axes colour order, repeated."""
    return [LINES[k % len(LINES)] for k in range(max(n, 1))]


def _rgb(c):
    return tuple(int(round(255 * v)) for v in c)


def _num_text(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "NaN"
    if math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return mlab.num2fmt("%.6g", v)


def _parse_num(raw, name, what) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    v = mlab.str2double(str(raw).strip())
    if math.isnan(v):
        raise ValueError(f"'{raw}' is not a number, so {what} of {name} was left alone.")
    return v


class ParamTable(QTableWidget):
    """One of the two parameter sections: Term, Name, Parameter, Value, Fix,
    Lower, Upper, Fix bounds, Tie. A term's name once, on its first row, in its
    curve's colour; one soft band per term; values pressed against a bound
    marked; fixed bounds greyed."""

    COLS = ["Term", "Name", "Parameter", "Value", "Fix", "Lower", "Upper", "Fix bounds", "Tie"]
    WEIGHTS = [6, 5, 5, 7, 0, 6, 6, 0, 5]
    FIXED = {4: 36, 7: 62}

    def __init__(self, stage, which: str):
        super().__init__(0, len(self.COLS))
        self.stage, self.which = stage, which
        self.rows: list[int] = []
        self.filling = False
        self.setHorizontalHeaderLabels(self.COLS)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(23)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.itemChanged.connect(self._changed)
        self.itemSelectionChanged.connect(lambda: self.filling or stage.on_param_select(which))

    def resizeEvent(self, ev):  # noqa: N802 (Qt's name)
        super().resizeEvent(ev)
        room = self.viewport().width() - sum(self.FIXED.values())
        tot = sum(self.WEIGHTS)
        for c, w in enumerate(self.WEIGHTS):
            self.setColumnWidth(c, self.FIXED[c] if c in self.FIXED else max(30, int(room * w / tot)))

    def selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.selectedIndexes()})

    def row_term(self, r: int) -> str:
        """The label of the term row R belongs to, or ""."""
        names = self.stage.s.model.param_names
        if not 0 <= r < len(self.rows) or self.rows[r] >= len(names):
            return ""
        return names[self.rows[r]].split(".")[0]

    def contextMenuEvent(self, ev):  # noqa: N802 (Qt's name)
        """Right-click a row: Remove that term (attachRemoveMenus, onParamMenu)."""
        from PySide6.QtWidgets import QMenu
        m = QMenu(self)
        lab = self.row_term(self.rowAt(ev.pos().y()))
        if lab:
            m.addAction(f"Remove {self.stage.s.peak_name(lab)}",
                        lambda lab=lab: self.stage.remove_term(lab))
        else:
            a = m.addAction("Remove term (right-click its row)")
            a.setEnabled(False)
        m.exec(ev.globalPos())

    def fill(self, M, rows) -> None:
        self.filling = True
        self.blockSignals(True)
        self.rows = list(rows)
        self.setRowCount(len(rows))
        names = list(M.param_names)
        T = M.param_table()
        locked = set(M.locked_bounds)
        labels = list(M.labels)
        cmap = _lines(len(labels))
        band = QColor.fromRgbF(0.960, 0.972, 0.988)
        prev, group = None, -1
        for i, k in enumerate(rows):
            row = T[k]
            term, par = row["Term"], row["Parameter"]
            value, lo, hi = row["Value"], row["Lower"], row["Upper"]
            fixed, tie = bool(row["Fixed"]), str(row["Tie"] or "")
            first = term != prev
            if first:
                group += 1
            prev = term
            nm = self.stage.s.peak_name(term)
            cells = [term if first else "", nm if first and nm != term else "",
                     "x_c" if par == "xc" else par, _num_text(value), None, _num_text(lo), _num_text(hi),
                     None, tie]
            for c, txt in enumerate(cells):
                it = QTableWidgetItem("" if txt is None else str(txt))
                flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
                if c in (4, 7):
                    flags |= Qt.ItemIsUserCheckable
                    on = fixed if c == 4 else names[k] in locked
                    it.setCheckState(Qt.Checked if on else Qt.Unchecked)
                elif c not in (0, 2):
                    flags |= Qt.ItemIsEditable
                it.setFlags(flags)
                if group % 2 == 1:
                    it.setBackground(band)
                self.setItem(i, c, it)
            if first:
                t = labels.index(term) if term in labels else group
                cc = cmap[t]
                head = self.item(i, 0)
                head.setForeground(QColor.fromRgbF(*(0.75 * v for v in cc)))
                f = head.font()
                f.setBold(True)
                head.setFont(f)
            if names[k] in locked:
                for c in (5, 6):
                    it = self.item(i, c)
                    it.setForeground(QColor.fromRgbF(0.45, 0.47, 0.52))
                    it.setBackground(QColor.fromRgbF(0.93, 0.94, 0.96))
                    f = it.font()
                    f.setItalic(True)
                    it.setFont(f)
            # a value pressed against a bound: amber, and the bound red
            span = hi - lo
            tol = 0.01 * span if math.isfinite(span) else 1e-3 * max(abs(value), 1)
            near_lo = not fixed and math.isfinite(lo) and value - lo <= tol
            near_hi = not fixed and math.isfinite(hi) and hi - value <= tol
            if near_lo or near_hi:
                it = self.item(i, 3)
                it.setBackground(QColor.fromRgbF(1.00, 0.90, 0.70))
                f = it.font()
                f.setBold(True)
                it.setFont(f)
                for c, on in ((5, near_lo), (6, near_hi)):
                    if on:
                        it = self.item(i, c)
                        it.setForeground(QColor.fromRgbF(0.78, 0.15, 0.10))
                        f = it.font()
                        f.setBold(True)
                        it.setFont(f)
        self.blockSignals(False)
        self.filling = False

    def _changed(self, it) -> None:
        if self.filling:
            return
        c = it.column()
        col = self.COLS[c]
        new = (it.checkState() == Qt.Checked) if c in (4, 7) else it.text()
        self.stage.on_param_edit(self.which, it.row(), col, new)
