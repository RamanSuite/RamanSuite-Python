"""Stage 2: the correction chain (CorrectStage.m).

    Chain input [....................................]  Reload input
    +- Correction sequence -+  +- Before / after ---------------------+
    | [ ] Dark subtraction  |  |  what the step read (or the input)   |
    | [ ] Wavenumber ...    |  |                                      |
    | 0 of 6 included       |  |  what it made (or the chain's end)   |
    +- 1 · Dark subtraction +  |                                      |
    | Reads [(follows: ...)]|  |                                      |
    | the step's settings   |  |                                      |
    | [Apply step][Save step]  |                                      |
    +-----------------------+  +--------------------------------------+
    [Apply all ticked] [Save all] [Reset to raw] [Provenance]

Six optional steps in the order they belong; the sequence ticks them into
the chain and selects which one's settings are shown.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QFrame, QGridLayout, QLabel,
                               QSplitter, QStackedWidget, QWidget)

from ramansuite import correct
from ramansuite.io import read

from .. import theme
from .. import widgets as W
from ..stage import Stage, deferred

STEPS = [
    dict(Name="dark", Key="corrected.dark", Enable="useDark", Source="srcDark", Title="Dark subtraction",
         Note="Subtract the dark or background reference", What="The dark-subtracted folder"),
    dict(Name="si", Key="corrected.si", Enable="useCal", Source="srcSi", Title="Wavenumber calibration",
         Note="Shift the wavenumber axis onto the standard", What="The Si-corrected folder"),
    dict(Name="filter", Key="corrected.filter", Enable="useResp", Source="srcFilter",
         Title="Filter correction", Note="Divide out the instrument (filter) response curve",
         What="The filter-corrected folder"),
    dict(Name="baseline", Key="corrected.baseline", Enable="useBaseline", Source="srcBaseline",
         Title="Baseline (fluorescence)",
         Note="Subtract a smooth baseline found by asymmetric least squares: fluorescence, a "
              "substrate. Not for a continuum that is physics; fit that instead",
         What="The baseline-subtracted folder"),
    dict(Name="norm", Key="corrected.norm", Enable="useNorm", Source="srcNorm", Title="Normalise",
         Note="Scale the spectra by a chosen convention", What="The normalised folder"),
    dict(Name="bose", Key="corrected.bose", Enable="useBose", Source="srcBose", Title="Bose thermal factor",
         Note="Remove the thermal population factor, using each spectrum's Temperature from the "
              "metadata; the result is χ″(ω)", What="The Bose-corrected folder"),
]
CAL_SHAPES = ["lorentzian", "voigt", "gaussian", "pseudoVoigt", "centroid", "max"]


def spec(name: str) -> dict:
    for s in STEPS:
        if s["Name"] == name:
            return s
    raise ValueError(f"No correction called '{name}'.")


class StepList(QWidget):
    """The sequence as flat rows (HtmlList, style "light"): a tick that puts a
    step in the chain, its name, "✓ applied" once run; the selected one lit."""

    selected = Signal(str)
    toggled = Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        v = W.vbox(self, margins=(0, 2, 0, 2), spacing=3)
        self.rows: dict[str, tuple] = {}
        for s in STEPS:
            row = QFrame()
            row.setObjectName("seqRow")
            row.setFixedHeight(33)
            row.setCursor(Qt.PointingHandCursor)
            row.setToolTip(s["Note"])
            h = W.hbox(row, margins=(12, 0, 12, 0), spacing=11)
            c = QCheckBox()
            c.setToolTip(f"Include {s['Title'].lower()} when the whole chain is applied")
            c.toggled.connect(lambda on, n=s["Name"]: self.toggled.emit(n, on))
            h.addWidget(c)
            lab = QLabel(s["Title"])
            lab.setObjectName("seqLabel")
            h.addWidget(lab, 1)
            note = QLabel("")
            note.setObjectName("seqNote")
            h.addWidget(note)
            row.mousePressEvent = lambda ev, n=s["Name"]: self.selected.emit(n)
            v.addWidget(row)
            self.rows[s["Name"]] = (row, c, lab, note)

    def update_rows(self, ticked: dict, applied: set, sel: str) -> None:
        for name, (row, c, lab, note) in self.rows.items():
            c.blockSignals(True)
            c.setChecked(bool(ticked.get(name)))
            c.blockSignals(False)
            row.setProperty("sel", name == sel)
            lab.setProperty("muted", not ticked.get(name))
            lab.setProperty("sel", name == sel)
            note.setText("✓ applied" if name in applied else "")
            for w in (row, lab):
                w.style().unpolish(w)
                w.style().polish(w)


class CorrectStage(Stage):
    key = "correct"
    title = "Correct"

    def build(self) -> None:
        self.records: list[dict] = []       # Steps: one row per step run, in chain order
        self.selected_step = "dark"
        self.showing = "chain"
        self.cal = None
        self.cal_params: list = []
        lay = W.vbox(self, spacing=6)

        # ---- what the chain starts from ---------------------------------------------------
        strip = QFrame()
        strip.setObjectName("card")
        strip.setFixedHeight(38)
        sh = W.hbox(strip, margins=(10, 4, 10, 4), spacing=8)
        sh.addWidget(W.label("Chain input", muted=True, bold=True))
        self.src = self.ctrl("correctSource", W.combo(["(no data)"], fn=self.on_source_changed))
        sh.addWidget(self.src, 1)
        b = W.button("Reload input", self.reload_input,
                     tip="Read that folder from disk again, discarding the copy held in memory")
        b.setFixedWidth(110)
        sh.addWidget(b)
        lay.addWidget(strip)

        # ---- the sequence, the selected step, the plots -------------------------------------
        mid = QSplitter(Qt.Horizontal)
        mid.setChildrenCollapsible(False)
        lm = QSplitter(Qt.Vertical)
        lm.setChildrenCollapsible(False)
        seq = W.Card("Correction sequence")
        seq.setFixedHeight(len(STEPS) * 36 + 62)
        sv = W.vbox(seq.body, margins=(6, 4, 6, 4), spacing=2)
        self.seq = StepList()
        self.seq.selected.connect(self.select_step)
        self.seq.toggled.connect(self.toggle_step)
        sv.addWidget(self.seq)
        self.seq_count = QLabel("")
        self.seq_count.setObjectName("cardNote")
        sv.addWidget(self.seq_count)
        sv.addStretch(1)
        # the chain's ticks are the stage's own controls, read and set everywhere
        for s in STEPS:
            self.ctrl(s["Enable"], self.seq.rows[s["Name"]][1])
        lm.addWidget(seq)

        self.insp = W.Card("Step settings")
        iv = W.vbox(self.insp.body)
        self.pages = QStackedWidget()
        iv.addWidget(W.scroller(self.pages))
        self.page_of: dict[str, QWidget] = {}
        for s in STEPS:
            self.pages.addWidget(self._step_page(s))
        lm.addWidget(self.insp)
        lm.setStretchFactor(1, 1)
        lm.setMinimumWidth(300)
        mid.addWidget(lm)

        right = W.Card("Before / after")
        rv = W.vbox(right.body, margins=(6, 6, 6, 6), spacing=4)
        self.before = W.Plot(title="Before")
        self.after = W.Plot(title="After")
        rv.addWidget(self.before, 1)
        rv.addWidget(self.after, 1)
        mid.addWidget(right)
        mid.setStretchFactor(1, 1)
        mid.setSizes([390, 1000])
        self.first_sizes(mid, 390)
        lay.addWidget(mid, 1)
        # the picker of which step is on show stays, hidden, for scripts
        self.show_pick = self.ctrl("correctShow", W.combo(["Whole chain: input -> end"], data=["chain"],
                                                          fn=lambda: self.show_step(
                                                              self.show_pick.currentData() or "chain")))
        self.show_pick.setToolTip("Which step's before and after to compare. Applying a step switches to it.")
        self.show_pick.setVisible(False)

        # ---- the whole chain at once, pinned at the foot ----------------------------------
        bar = QFrame()
        bar.setObjectName("card")
        bar.setFixedHeight(40)
        bh = W.hbox(bar, margins=(8, 4, 8, 4), spacing=6)
        bh.addWidget(W.button("Apply all ticked", self.do_correct, primary=True,
                              tip="Every ticked step in order, each on the last one's output, the "
                                  "same thing as pressing Apply down the list"))
        bh.addWidget(W.button("Save all", self.save_all_steps,
                              tip="Write every step that has been run, and the final folder, into "
                                  "02 Data Corrected"))
        bh.addWidget(W.button("Reset to raw", self.do_reset))
        bh.addWidget(W.button("Provenance", self.app.show_provenance,
                              tip="What was done to the data, step by step, with every setting"))
        self.chain_note = QLabel("")
        self.chain_note.setObjectName("cardNote")
        self.chain_note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        bh.addWidget(self.chain_note, 1)
        lay.addWidget(bar)

        self.sync_dark_order()
        self.sync_filter()
        self.sync_baseline()
        self.sync_norm()
        self.select_step(self.selected_step)

    # -------------------------------------------------------------------------------------
    #  One step's settings (stepCard, stepHeader)
    # -------------------------------------------------------------------------------------
    def _step_page(self, s: dict) -> QWidget:
        page = QWidget()
        g = QGridLayout(page)
        g.setContentsMargins(10, 8, 10, 8)
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(6)
        g.setColumnMinimumWidth(0, 110)
        g.setColumnStretch(1, 1)
        g.setColumnMinimumWidth(2, 76)
        g.setColumnMinimumWidth(3, 76)
        self.page_of[s["Name"]] = page
        r = 0

        def lab(text, row):
            # the settings' names read as labels: capitalised and bold
            t = W.label(text[:1].upper() + text[1:], bold=True)
            t.setFixedHeight(26)
            g.addWidget(t, row, 0)
            return t

        lab("reads", r)
        d = self.ctrl(s["Source"], W.combo(["(previous step)"],
                                           fn=lambda n=s["Name"]: self.on_step_input_changed(n)))
        d.setStyleSheet("font-size: 11px;")
        g.addWidget(d, r, 1, 1, 3)
        r += 1
        name = s["Name"]
        if name == "dark":
            lab("reference", r)
            self.dark_file = self.ctrl("darkFile", W.line_edit())
            self.dark_file.setReadOnly(True)
            g.addWidget(self.dark_file, r, 1, 1, 2)
            g.addWidget(W.button("Pick", lambda: self.pick_ref("dark")), r, 3)
            r += 1
            lab("subtract", r)
            self.dark_method = self.ctrl("darkMethod", W.combo(
                ["raw dark", "polynomial fit"], data=["raw", "polynomial"], fn=self.sync_dark_order,
                tip="raw: the dark counts, point by point.\npolynomial: fit a polynomial to the dark, "
                    "then subtract it at every x of the data, so no dark noise is added to the spectra."))
            g.addWidget(self.dark_method, r, 1)
            self.dark_order_label = W.label("order")
            self.dark_order_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(self.dark_order_label, r, 2)
            self.dark_order = self.ctrl("darkOrder", W.spin(3, 0, 12, integer=True,
                                                            tip="Order of the polynomial fitted to the dark"))
            g.addWidget(self.dark_order, r, 3)
            r += 1
            self.clip_neg = self.ctrl("clipNeg", W.check("clip negatives (display only)"))
            g.addWidget(self.clip_neg, r, 0, 1, 2)
            self.dark_show_fit = self.ctrl("darkShowFit", W.button(
                "Show fit...", self.show_dark_fit,
                tip="The dark, the polynomial fitted to it, and what is left over; it updates as the "
                    "order changes"))
            g.addWidget(self.dark_show_fit, r, 2, 1, 2)
            r += 1
        elif name == "si":
            lab("standard", r)
            self.si_file = self.ctrl("siFile", W.line_edit())
            self.si_file.setReadOnly(True)
            g.addWidget(self.si_file, r, 1, 1, 2)
            g.addWidget(W.button("Pick", lambda: self.pick_ref("si")), r, 3)
            r += 1
            lab("line / shape", r)
            sub = QWidget()
            sh = W.hbox(sub, spacing=4)
            self.known = self.ctrl("knownLine", W.spin(520.7, -1e6, 1e6, buttons=False,
                                                       tip="Where the standard's line really is: 520.7 "
                                                           "for Si, 1332.5 for diamond"))
            self.cal_shape = self.ctrl("calShape", W.combo(
                CAL_SHAPES, "lorentzian",
                tip="How to find the centre. A Lorentzian is the intrinsic line; a Voigt adds the "
                    "spectrometer's Gaussian response."))
            sh.addWidget(self.known, 1)
            sh.addWidget(self.cal_shape, 1)
            g.addWidget(sub, r, 1, 1, 3)
            r += 1
            lab("offset", r)
            self.cal_offset = self.ctrl("calOffset", W.spin(0, -1e6, 1e6, buttons=False,
                                                            tip="What is added to every wavenumber. Fit "
                                                                "the standard to measure it, or type one in."))
            g.addWidget(self.cal_offset, r, 1, 1, 2)
            b = W.button("Fit Si...", self.show_calibration, primary=True,
                         tip="Open the standard in a fitting window: drag the range, choose the "
                             "lineshape, and take the shift it implies")
            g.addWidget(b, r, 3)
            r += 1
        elif name == "filter":
            lab("white light", r)
            self.white_file = self.ctrl("whiteFile", W.line_edit(placeholder="the raw white-light spectrum"))
            self.white_file.setReadOnly(True)
            g.addWidget(self.white_file, r, 1, 1, 2)
            g.addWidget(W.button("Pick", lambda: self.pick_white("white")), r, 3)
            r += 1
            lab("its dark", r)
            self.wd_file = self.ctrl("whiteDarkFile", W.line_edit(placeholder="optional"))
            self.wd_file.setReadOnly(True)
            g.addWidget(self.wd_file, r, 1)
            g.addWidget(W.button("None", lambda: self.pick_white("none"), tip="Use no dark for the white light"),
                        r, 2)
            g.addWidget(W.button("Pick", lambda: self.pick_white("whiteDark")), r, 3)
            r += 1
            lab("dark as", r)
            self.wd_method = self.ctrl("wdMethod", W.combo(["raw dark", "polynomial fit"],
                                                           data=["raw", "polynomial"], value="polynomial fit",
                                                           fn=self.sync_filter))
            g.addWidget(self.wd_method, r, 1)
            o = W.label("order")
            o.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(o, r, 2)
            self.wd_order = self.ctrl("wdOrder", W.spin(4, 0, 12, integer=True, fn=self.sync_filter))
            g.addWidget(self.wd_order, r, 3)
            r += 1
            lab("response", r)
            self.resp_fit = self.ctrl("respFit", W.combo(
                ["smooth (loess)", "polynomial fit", "as measured"], data=["smooth", "polynomial", "none"],
                tip="How white minus dark is turned into a response curve", fn=self.sync_filter))
            g.addWidget(self.resp_fit, r, 1)
            self.resp_param_label = W.label("span")
            self.resp_param_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(self.resp_param_label, r, 2)
            self.resp_span = self.ctrl("respSpan", W.spin(0.04, 0.001, 1, buttons=False, fn=self.sync_filter,
                                                          tip="loess span, as a fraction of the range"))
            self.resp_order = self.ctrl("respOrder", W.spin(6, 1, 15, integer=True, fn=self.sync_filter))
            box = QWidget()
            bx = W.hbox(box)
            bx.addWidget(self.resp_span)
            bx.addWidget(self.resp_order)
            g.addWidget(box, r, 3)
            r += 1
            lab("x range", r)
            sub = QWidget()
            sh = W.hbox(sub, spacing=4)
            self.resp_lo = self.ctrl("respLo", W.spin(0, -1e9, 1e9, buttons=False, fn=self.sync_filter,
                                                      tip="0 to 0 means the range of the data being corrected"))
            self.resp_hi = self.ctrl("respHi", W.spin(0, -1e9, 1e9, buttons=False, fn=self.sync_filter,
                                                      tip="0 to 0 means the range of the data being corrected"))
            sh.addWidget(self.resp_lo, 1)
            sh.addWidget(self.resp_hi, 1)
            b = W.button("Data", self.filter_data_range, tip="Back to the range of the data")
            b.setFixedWidth(64)
            sh.addWidget(b)
            g.addWidget(sub, r, 1, 1, 3)
            r += 1
            lab("edge", r)
            sub = QWidget()
            sh = W.hbox(sub, spacing=4)
            self.edge_on = self.ctrl("edgeOn", W.check(
                "flat above", True, fn=self.sync_filter,
                tip="Above this wavenumber the response is 1; below it, the edge filter's slope is "
                    "rescaled into [floor 1]"))
            self.edge_cut = self.ctrl("edgeCut", W.spin(125, -1e9, 1e9, buttons=False, fn=self.sync_filter))
            self.edge_floor = self.ctrl("edgeFloor", W.spin(0.7, 0.01, 1, buttons=False, fn=self.sync_filter))
            sh.addWidget(self.edge_on)
            sh.addWidget(self.edge_cut, 1)
            sh.addWidget(W.label("floor"))
            sh.addWidget(self.edge_floor, 1)
            g.addWidget(sub, r, 1, 1, 3)
            r += 1
            g.addWidget(W.button("Show fit...", self.show_filter_fit,
                                 tip="Every curve: white light, dark and its fit, the response, and a "
                                     "spectrum before and after"), r, 1, 1, 3)
            r += 1
        elif name == "baseline":
            lab("method", r)
            self.base_method = self.ctrl("baseMethod", W.combo(
                ["arPLS (automatic)", "ALS (choose p)"], data=["arpls", "als"], fn=self.sync_baseline,
                tip="arPLS: the weights follow the noise below the baseline, so only the smoothness is "
                    "chosen.\nALS: points above the curve get weight p, below 1 - p."))
            g.addWidget(self.base_method, r, 1)
            self.base_label_p = W.label("p")
            self.base_label_p.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(self.base_label_p, r, 2)
            self.base_p = self.ctrl("baseP", W.spin(0.01, 1e-5, 0.5, buttons=False,
                                                    tip="Asymmetry: 0.001-0.05. Smaller hugs the bottom of "
                                                        "the noise."))
            g.addWidget(self.base_p, r, 3)
            r += 1
            lab("smoothness λ", r)
            self.base_lambda = self.ctrl("baseLambda", W.spin(
                1e6, 1, 1e12, buttons=False,
                tip="Larger: a stiffer, broader baseline. About 1e4 for a narrow feature over a few "
                    "hundred points; 1e6-1e8 for a slow fluorescence slope over thousands. Check it on "
                    "the Before plot."))
            g.addWidget(self.base_lambda, r, 1)
            r += 1
            lab("range", r)
            sub = QWidget()
            sh = W.hbox(sub, spacing=4)
            self.base_lo = self.ctrl("baseLo", W.spin(0, -1e9, 1e9, buttons=False,
                                                      tip="From, cm⁻¹. From = To = 0: the whole spectrum."))
            self.base_hi = self.ctrl("baseHi", W.spin(0, -1e9, 1e9, buttons=False,
                                                      tip="To, cm⁻¹. Outside the range the data are left "
                                                          "as they are."))
            sh.addWidget(self.base_lo, 1)
            sh.addWidget(self.base_hi, 1)
            g.addWidget(sub, r, 1, 1, 3)
            r += 1
        elif name == "norm":
            lab("divide by", r)
            self.norm_method = self.ctrl("normMethod", W.combo(
                ["max", "in a range", "user defined"], data=["max", "range", "value"], fn=self.sync_norm,
                tip="max: each spectrum's own maximum.\nin a range: its max, mean or area over the range "
                    "you give: normalise to one peak, or to a background level.\nuser defined: a "
                    "number you type."))
            g.addWidget(self.norm_method, r, 1, 1, 3)
            r += 1
            self.norm_detail_label = lab("range", r)
            sub = QWidget()
            sh = W.hbox(sub, spacing=4)
            self.norm_lo = self.ctrl("normLo", W.spin(0, -1e9, 1e9, buttons=False,
                                                      tip="Low end of the range, cm⁻¹"))
            self.norm_hi = self.ctrl("normHi", W.spin(0, -1e9, 1e9, buttons=False,
                                                      tip="High end of the range, cm⁻¹"))
            self.norm_stat = self.ctrl("normStat", W.combo(
                ["max", "mean", "area"], data=["max", "region", "area"],
                tip="What is taken over the range: the highest point (a peak), the mean (a background "
                    "level), or the area"))
            self.norm_stat.setFixedWidth(70)
            self.norm_value = self.ctrl("normValue", W.spin(1, -1e12, 1e12, buttons=False,
                                                            tip="Every spectrum is divided by this number"))
            for w in (self.norm_lo, self.norm_hi):
                sh.addWidget(w, 1)
            sh.addWidget(self.norm_stat)
            sh.addWidget(self.norm_value, 1)
            g.addWidget(sub, r, 1, 1, 3)
            r += 1
        for row in range(r):
            g.setRowMinimumHeight(row, 26)
        # run it, keep it: straight under the step's settings
        foot = QWidget()
        fh = W.hbox(foot, spacing=8)
        a = W.button("Apply step", lambda n=name: self.apply_step(n), primary=True,
                     tip="Run just this step, on the data it reads")
        a.setFixedHeight(32)
        fh.addWidget(a, 1)
        from ramansuite.project import rel_path
        sv = W.button("Save step", lambda k=s["Key"]: self.save_step(k),
                      tip="Write this step's spectra to " + rel_path(s["Key"]).replace("\\", "/"))
        sv.setFixedHeight(32)
        fh.addWidget(sv, 1)
        g.addWidget(foot, r, 0, 1, 4)
        g.setRowStretch(r + 1, 1)
        # MATLAB's fixed columns {110, '1x', 76, 76}: the page fits the
        # 390 px column and long words clip, never the card's right edge
        W.let_shrink(g)
        for i in range(g.count()):          # the two 76 px columns stay 76, so '1x' has the rest
            r_, c_, _, cs = g.getItemPosition(i)
            wd = g.itemAt(i).widget()
            if wd is not None and c_ >= 2:
                wd.setMaximumWidth(min(wd.maximumWidth(), 76 * cs + 6 * (cs - 1)))
        return page

    # -------------------------------------------------------------------------------------
    #  The sequence
    # -------------------------------------------------------------------------------------
    def select_step(self, name: str) -> None:
        """Open one step's settings, and show its own before and after if it
        has been applied."""
        s = spec(name)
        self.selected_step = name
        self.pages.setCurrentWidget(self.page_of[name])
        k = [x["Name"] for x in STEPS].index(name) + 1
        self.insp.set_title(f"{k} · {s['Title']}")
        self.refresh_cards()
        if any(r["Key"] == s["Key"] for r in self.records):
            if self.showing != name:
                self.show_step(name)
        elif self.showing != "chain":
            self.show_step("chain")

    def toggle_step(self, name: str, on: bool) -> None:
        self.refresh_step_inputs()

    def refresh_cards(self) -> None:
        """Each step ticked or not, the selected one lit, ✓ on those applied,
        how many the chain includes."""
        if not hasattr(self, "seq"):
            return
        ticked = {s["Name"]: self.app.ctrl[s["Enable"]].isChecked() for s in STEPS}
        done = {s["Name"] for s in STEPS if any(r["Key"] == s["Key"] for r in self.records)}
        self.seq.update_rows(ticked, done, self.selected_step)
        self.seq_count.setText(f"{sum(ticked.values())} of {len(STEPS)} included")

    def show_step(self, name: str) -> None:
        self.showing = name
        self.refresh_show_picker()
        self.redraw()

    def refresh_show_picker(self) -> None:
        items, data = ["Whole chain: input -> end"], ["chain"]
        for s in STEPS:
            if any(r["Key"] == s["Key"] for r in self.records):
                items.append(s["Title"])
                data.append(s["Name"])
        if self.showing not in data:
            self.showing = "chain"
        self.show_pick.blockSignals(True)
        W.set_items(self.show_pick, items, data=data, keep=False)
        W.set_combo(self.show_pick, self.showing)
        self.show_pick.blockSignals(False)

    # -------------------------------------------------------------------------------------
    #  Keeping the settings honest (syncDarkOrder, syncFilter, syncBaseline, syncNorm)
    # -------------------------------------------------------------------------------------
    def sync_dark_order(self) -> None:
        on = self.dark_method.currentData() == "polynomial"
        for w in (self.dark_order, self.dark_order_label, self.dark_show_fit):
            w.setEnabled(on)

    def sync_filter(self) -> None:
        has_dark = self.s.refs.get("whiteDark") is not None
        self.wd_method.setEnabled(has_dark)
        self.wd_order.setEnabled(has_dark and self.wd_method.currentData() == "polynomial")
        fit = self.resp_fit.currentData()
        self.resp_span.setVisible(fit == "smooth")
        self.resp_order.setVisible(fit == "polynomial")
        self.resp_param_label.setVisible(fit != "none")
        self.resp_param_label.setText("order" if fit == "polynomial" else "span")
        self.edge_cut.setEnabled(self.edge_on.isChecked())
        self.edge_floor.setEnabled(self.edge_on.isChecked())
        w = getattr(self, "_filter_window", None)
        if w is not None:
            try:
                w.refresh()
            except RuntimeError:
                self._filter_window = None

    def filter_data_range(self) -> None:
        self.resp_lo.setValue(0)
        self.resp_hi.setValue(0)
        self.sync_filter()

    def sync_baseline(self) -> None:
        on = self.base_method.currentData() == "als"
        self.base_p.setVisible(on)
        self.base_label_p.setVisible(on)

    def sync_norm(self) -> None:
        how = self.norm_method.currentData()
        self.norm_detail_label.setText({"range": "Range", "value": "Number"}.get(how, ""))
        for w in (self.norm_lo, self.norm_hi, self.norm_stat):
            w.setVisible(how == "range")
        self.norm_value.setVisible(how == "value")

    # -------------------------------------------------------------------------------------
    #  References
    # -------------------------------------------------------------------------------------
    def pick_ref(self, which: str, file: str = "") -> None:
        """Read a reference now (not on Apply), and keep it in the project."""
        if not file:
            file, _ = QFileDialog.getOpenFileName(self, f"Choose the {which} reference", "",
                                                  "Spectra (*.txt *.csv *.dat *.asc);;All (*.*)")
            if not file:
                return
        try:
            s = read(file)
            if isinstance(s, list):
                s = s[0]
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Could not read that file")
            return
        self.s.refs[which] = s
        box = dict(dark=self.dark_file, si=self.si_file, white=self.white_file, whiteDark=self.wd_file)
        box[which].setText(Path(file).name)
        self.s.save_references([which])
        self.s.say("Loaded %s reference: %s (%d points)", which, Path(file).name, len(s.x))

    def set_ref(self, which: str, file) -> None:
        self.pick_ref(which, str(file))

    def pick_white(self, which: str, file: str = "") -> None:
        if which == "none":
            self.s.refs["whiteDark"] = None
            self.wd_file.setText("(none)")
            self.s.save_references(["whiteDark"])
        else:
            self.pick_ref(which, file)
        self.sync_filter()

    def show_references(self) -> None:
        box = dict(dark=self.dark_file, si=self.si_file, white=self.white_file, whiteDark=self.wd_file)
        for k, b in box.items():
            r = self.s.refs.get(k)
            if r is not None:
                b.setText(str(r.name))
        self.sync_filter()

    def show_dark_fit(self):
        if self.s.refs.get("dark") is None:
            self.alert("Pick the dark reference first.", "No dark")
            return None
        from ..inspect_windows import DarkFitWindow
        w = W.free_window(DarkFitWindow(self))
        w.show()
        return w

    def show_filter_fit(self):
        if self.s.refs.get("white") is None:
            self.alert("Pick the white-light spectrum first.", "No white light")
            return None
        from ..inspect_windows import FilterWindow
        w = W.free_window(FilterWindow(self))
        self._filter_window = w
        w.show()
        return w

    def show_calibration(self):
        if self.s.refs.get("si") is None:
            self.alert("Pick the measured standard first: the Si spectrum from the spectrometer, next "
                       "to 'standard'.", "No standard")
            return None
        from ..inspect_windows import CalibrationWindow
        w = W.free_window(CalibrationWindow(self))
        w.show()
        return w

    def fit_standard(self, show: bool = False):
        """Fit the Si line and turn its position into an offset (fitStandard):
        the search widens only if the narrow one finds nothing."""
        si = self.s.refs.get("si")
        if si is None:
            self.alert("Pick the measured standard first: the Si spectrum from the spectrometer, next "
                       "to 'standard'.", "No standard")
            return None
        known = self.known.value()
        shape = self.cal_shape.currentText()
        if not math.isfinite(known) or known <= 0:
            self.alert("The known line position has to be a wavenumber: 520.7 for Si.",
                       "No line to look for")
            return None
        cal, used, err = None, math.nan, ""
        for w in (15, 40, 120):
            try:
                _, c = correct.calibrate_axis(si, reference=si, known=[known], method=shape, search=w,
                                              params=self.cal_params)
            except Exception as e:  # noqa: BLE001
                err = str(e)
                continue
            cal, used = c, w
            if shape in ("centroid", "max") or (c.get("fit") and c["fit"][0] is not None):
                break
        if cal is None:
            self.alert("The standard could not be fitted. " + err, "Calibration failed")
            return None
        cal["search"] = used
        cal["shape"] = shape
        self.cal = cal
        self.cal_offset.setValue(float(cal["offset"]))
        self.app.ctrl["useCal"].setChecked(True)
        fitted = bool(cal.get("fit")) and cal["fit"][0] is not None
        how = shape if fitted or shape in ("centroid", "max") else \
            shape + " (fit failed; the highest point was used)"
        e = _first(cal.get("error"))
        pm = f" +- {e:.3f}" if math.isfinite(e) else ""
        self.s.say("Standard: line at %.3f%s cm^-1 by %s, known %.4g, so every spectrum moves %+.3f cm^-1.",
                   _first(cal["found"]), pm, how, known, float(cal["offset"]))
        if show:
            self.show_calibration()
        return cal

    def cal_settings(self, off: float) -> dict:
        """What the Si folder records about its calibration (calSettings)."""
        s = dict(Standard=self.si_file.text(), KnownLine=self.known.value(),
                 Shape=self.cal_shape.currentText(), Offset=off)
        c = self.cal
        if not c:
            return s
        s["FoundAt"] = _first(c.get("found"))
        e = _first(c.get("error"))
        if math.isfinite(e):
            s["FoundError"] = e
        if "search" in c:
            s["SearchWindow"] = c["search"]
        rng = c.get("range")
        if rng is not None and len(rng) == 2:
            s["FitRangeLo"], s["FitRangeHi"] = float(rng[0]), float(rng[1])
        fit = c.get("fit")
        if fit and fit[0] is not None:
            s["FitR2"] = fit[0].gof["R2"]
        for o in self.cal_params:
            s["Param_" + str(o["Name"])] = (f"fixed={int(bool(o['Fixed']))} value={o['Value']:g} "
                                            f"lower={o['Lower']:g} upper={o['Upper']:g}")
        return s

    def response_options(self, S=None):
        """instrument_response's options from the card, and what to record."""
        kw = dict(smooth_stage="after", response_fit=self.resp_fit.currentData(),
                  smooth=self.resp_span.value(), poly_order=self.resp_order.value())
        st = dict(Response=self.resp_fit.currentData())
        if st["Response"] == "smooth":
            st["Span"] = self.resp_span.value()
        elif st["Response"] == "polynomial":
            st["Order"] = self.resp_order.value()
        if self.s.refs.get("whiteDark") is not None:
            kw["dark"] = self.s.refs["whiteDark"]
            st["DarkAs"] = self.wd_method.currentData()
            if st["DarkAs"] == "polynomial":
                kw["dark_fit"] = self.wd_order.value()
                st["DarkOrder"] = self.wd_order.value()
        else:
            st["DarkAs"] = "none"
        rng = [self.resp_lo.value(), self.resp_hi.value()]
        if not rng[1] > rng[0] and S is not None and S.n_spectra > 0:
            xs = np.concatenate([S.get(k).x for k in range(S.n_spectra)])
            rng = [float(np.nanmin(xs)), float(np.nanmax(xs))]
        if rng[1] > rng[0]:
            kw["range"] = rng
            st["RangeLo"], st["RangeHi"] = rng
        if self.edge_on.isChecked():
            kw["plateau_above"] = self.edge_cut.value()
            kw["floor_scale"] = self.edge_floor.value()
            st["FlatAbove"] = self.edge_cut.value()
            st["Floor"] = self.edge_floor.value()
        return kw, st

    # -------------------------------------------------------------------------------------
    #  What the chain reads (inputKey, refreshInputs, stepInputKey, autoInputOf)
    # -------------------------------------------------------------------------------------
    def on_show(self) -> None:
        self.sync_dark_order()
        self.sync_filter()
        self.sync_norm()
        self.refresh_cards()
        if self.s.raw is None:
            return
        self.refresh_inputs()
        self.redraw()

    def on_session(self, what, value) -> None:
        if what in ("raw", "restored", "project", "sources"):
            self.refresh_inputs()
            if what != "sources":
                self.redraw()
        if what == "refs":
            self.show_references()

    def input_key(self) -> str:
        k = self.s.sources.key_for_label(self.src.currentText())
        return k or "raw.data"

    def input_set(self):
        S = self.s.sources.get(self.input_key())
        return S if S is not None else self.s.raw

    def refresh_inputs(self) -> None:
        """The input picker lists the stage-1 folders."""
        keys = [k for k in self.s.sources.keys() if k.startswith("raw.") or k.startswith("folder:")]
        self.src.blockSignals(True)
        if not keys:
            W.set_items(self.src, ["(no data)"], keep=False)
            self.src.setToolTip("Scan a folder in stage 1 and save it; this then names the folder the "
                                "corrections read.")
        else:
            labels = [self.s.sources.label_of(k) for k in keys]
            old = self.src.currentText()
            W.set_items(self.src, labels, keep=False)
            W.set_combo(self.src, old if old in labels else labels[0])
            self.src.setToolTip(self.s.sources.describe(self.input_key()))
        self.src.blockSignals(False)
        self.refresh_step_inputs()

    def on_source_changed(self) -> None:
        S = self.input_set()
        if S is None:
            self.s.say("That folder could not be read.")
            return
        self.src.setToolTip(self.s.sources.describe(self.input_key()))
        self.redraw()
        self.s.say("Corrections will run on %s, %d spectra.  %s", self.s.sources.label_of(self.input_key()),
                   S.n_spectra, self.s.sources.folder_of(self.input_key()))

    def reload_input(self) -> None:
        key = self.input_key()
        folder = self.s.sources.folder_of(key)
        if not folder or not Path(folder).is_dir():
            self.alert("That source has not been written to a folder yet. Save the raw data in stage 1 "
                       "first.", "Nothing on disk")
            return
        S = self.s.sources.reload(key)
        if S is None:
            self.alert("Nothing could be read from " + folder, "Could not reload")
            return
        self.redraw()
        self.s.say("Reloaded %d spectra from %s.", S.n_spectra, folder)

    def step_input_key(self, name: str) -> str:
        d = self.app.ctrl[spec(name)["Source"]]
        v = d.currentText()
        if v.startswith("("):
            return ""
        return self.s.sources.key_for_label(v)

    def auto_input_of(self, name: str):
        """The step this one follows: the nearest above it that is ticked and
        has been run; nothing above it means the stage input."""
        i = [s["Name"] for s in STEPS].index(name)
        done = [r["Key"] for r in self.records]
        prev = ""
        for j in range(i - 1, -1, -1):
            s = STEPS[j]
            if self.app.ctrl[s["Enable"]].isChecked() and s["Key"] in done:
                prev = s["Key"]
                break
        label = self.s.sources.label_of(prev) if prev else self.s.sources.label_of(self.input_key())
        return prev, label

    def refresh_step_inputs(self) -> None:
        """Each step says what it is about to read: "(follows: ...)" unless
        it is pointed somewhere else."""
        labels = self.s.sources.labels()
        for s in STEPS:
            d = self.app.ctrl[s["Source"]]
            old = d.currentText()
            _, auto_label = self.auto_input_of(s["Name"])
            auto = f"(follows: {auto_label or 'nothing loaded'})"
            d.blockSignals(True)
            W.set_items(d, [auto] + labels, keep=False)
            W.set_combo(d, auto if old.startswith("(") or old not in labels else old)
            d.blockSignals(False)
            d.setToolTip(f"What {s['Title'].lower()} reads. It follows the step above unless you point "
                         "it somewhere else.")
        self.refresh_cards()

    def on_step_input_changed(self, name: str) -> None:
        _, label = self.input_for(name)
        self.s.say("%s will read %s.", spec(name)["Title"], label)

    def stage_input(self):
        """What the first step reads: the chosen folder, without the spectra
        unticked in stage 1."""
        S = self.input_set()
        if S is None or self.s.raw is None:
            return S
        if S.n_spectra == self.s.raw.n_spectra:
            keep = self.s.included()
            if keep.size < S.n_spectra:
                S = S.subset(keep)
        return S

    def input_for(self, name: str):
        key = self.step_input_key(name)
        if key:
            return self.s.sources.get(key), self.s.sources.label_of(key)
        prev, label = self.auto_input_of(name)
        if not prev:
            return self.stage_input(), label
        return next(r["S"] for r in self.records if r["Key"] == prev), label

    # -------------------------------------------------------------------------------------
    #  The steps
    # -------------------------------------------------------------------------------------
    def run_step(self, name: str, S):
        """One correction applied to one set: (S, settings, text, notes)."""
        notes = []
        if name == "dark":
            if self.s.refs.get("dark") is None:
                raise ValueError("Pick a dark reference first.")
            self.sync_dark_order()
            method = self.dark_method.currentData()
            order = self.dark_order.value()
            S = correct.dark_subtract(S, self.s.refs["dark"], clip_negative=self.clip_neg.isChecked(),
                                      method=method, order=order)
            st = dict(Reference=self.dark_file.text(), Method=method, ClipNegative=self.clip_neg.isChecked())
            if method == "polynomial":
                st["Order"] = order
            return S, st, "dark", notes
        if name == "si":
            off = self.cal_offset.value()
            if self.s.refs.get("si") is not None and off == 0:
                self.fit_standard(show=False)
                off = self.cal_offset.value()
            if off == 0:
                raise ValueError("There is no shift to apply. Pick the standard and fit it, or type an "
                                 "offset in.")
            S, _ = correct.calibrate_axis(S, offset=off)
            return S, self.cal_settings(off), "calib %+.3f" % off, notes
        if name == "filter":
            if self.s.refs.get("white") is None:
                raise ValueError("Pick a white-light reference first.")
            kw, st = self.response_options(S)
            self.s.response, _ = correct.instrument_response(self.s.refs["white"], **kw)
            S = correct.apply_response(S, self.s.response)
            st["White"] = _ref_name(self.s.refs.get("white"))
            st["WhiteDark"] = _ref_name(self.s.refs.get("whiteDark"))
            return S, st, "response", notes
        if name == "bose":
            S.require_var("Temperature")
            t = S.meta["Temperature"].to_numpy(float)
            bad = ~np.isfinite(t)
            if bad.all():
                raise ValueError("No spectrum has a usable Temperature, so the Bose correction cannot "
                                 "run. Check the metadata rules, or type the temperatures into the "
                                 "table in stage 1.")
            if bad.any():
                nm = list(S.meta["Name"][bad])
                notes.append(f"{int(bad.sum())} without Temperature ({', '.join(nm[:3])})")
                S = S.subset(np.flatnonzero(~bad))
            S = correct.bose_correct(S)
            return S, dict(Temperature="from the metadata", HCoverKB=1.4387768775039337), "bose", notes
        if name == "baseline":
            method = self.base_method.currentData()
            reg = sorted((self.base_lo.value(), self.base_hi.value()))
            reg = None if reg[0] == reg[1] else reg
            S, _ = correct.baseline(S, method=method, lam=self.base_lambda.value(), p=self.base_p.value(),
                                    region=reg)
            st = dict(Method=method, Lambda=self.base_lambda.value())
            if method == "als":
                st["P"] = self.base_p.value()
            if reg:
                st.update(RegionLo=reg[0], RegionHi=reg[1])
            return S, st, "baseline %s, lambda %.3g" % (method, st["Lambda"]), notes
        if name == "norm":
            how = self.norm_method.currentData()
            if how == "max":
                S = correct.normalize(S, method="max")
                st = dict(Method="max")
            elif how == "range":
                reg = (self.norm_lo.value(), self.norm_hi.value())
                if not reg[1] > reg[0]:
                    raise ValueError("Give the range to normalise over: from < to.")
                stat = self.norm_stat.currentData()
                S = correct.normalize(S, method=stat, region=reg)
                st = dict(Method={"max": "max", "region": "mean", "area": "area"}[stat] + " in range",
                          RegionLo=reg[0], RegionHi=reg[1])
            else:
                v = self.norm_value.value()
                if not math.isfinite(v) or v == 0:
                    raise ValueError("Give a non-zero number to divide by.")
                S = correct.normalize(S, method="value", value=v)
                st = dict(Method="user defined", DividedBy=v)
            return S, st, "normalise " + st["Method"], notes
        raise ValueError(f"No correction called '{name}'.")

    def record_step(self, s: dict, S, settings: dict, In, in_label: str) -> None:
        """Keep what a step produced, in chain order, with what it read."""
        row = dict(Key=s["Key"], Name=s["Name"], Title=s["Title"], S=S, Settings=settings, What=s["What"],
                   In=In, InLabel=in_label)
        self.records = [r for r in self.records if r["Key"] != s["Key"]] + [row]
        order = [x["Key"] for x in STEPS]
        self.records.sort(key=lambda r: order.index(r["Key"]) if r["Key"] in order else 99)
        self.s.working = S
        from ramansuite.project import rel_path
        self.s.note(f"{Path(rel_path(s['Key'])).name}: {S.n_spectra} spectra")
        self.refresh_cards()

    def apply_step(self, name: str) -> None:
        """Run one correction, on whatever it is set to read; the steps after
        it that read its output run again."""
        if self.s.raw is None:
            self.alert("Load a folder of spectra first (stage 1).", "No data")
            return
        s = spec(name)
        S, label = self.input_for(name)
        if S is None:
            self.alert(f"{s['Title']} has nothing to read. Load some data, or point it at a folder that "
                       "has some.", "No input")
            return
        if S.n_spectra == 0:
            self.alert("Every spectrum is unticked in stage 1, so there is nothing to correct. Tick the "
                       "ones to use.", "No spectra ticked")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            out, settings, _, notes = self.run_step(name, S)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            self.alert(str(e), s["Title"] + " failed")
            return
        QApplication.restoreOverrideCursor()
        self.record_step(s, out, settings, S, label)
        self.s.sources.register(s["Key"], out)
        redone, redone_keys, failed = self.rerun_after(s["Key"])
        if redone:
            out = self.records[-1]["S"]
        self.s.sources.select(s["Key"])
        self.app.ctrl[s["Enable"]].setChecked(True)
        self.refresh_step_inputs()
        self.show_step(name)
        msg = (f"{s['Title']}:  {label} -> {self.s.sources.label_of(s['Key'])}, {out.n_spectra} spectra.")
        if notes:
            msg += "   " + "; ".join(notes)
        if redone:
            msg += "   Redone on it: " + ", ".join(redone) + "."
        if failed:
            msg += "   Not redone: " + failed
        self.s.say("%s", msg)
        self.s.emit("working", self.s.working)
        if self.s.auto_save:
            self.save_step(s["Key"])
            for k in redone_keys:
                self.save_step(k)

    def rerun_after(self, key: str):
        """Run again the steps already run that read KEY's output, in order."""
        names, keys, failed = [], [], ""
        order = [s["Key"] for s in STEPS]
        if key not in order:
            return names, keys, failed
        changed = [key]
        for s in STEPS[order.index(key) + 1:]:
            if not any(r["Key"] == s["Key"] for r in self.records):
                continue
            src = self.step_input_key(s["Name"]) or self.auto_input_of(s["Name"])[0]
            if src not in changed:
                continue
            S, label = self.input_for(s["Name"])
            if S is None or S.n_spectra == 0:
                continue
            try:
                out, settings, *_ = self.run_step(s["Name"], S)
            except Exception as e:  # noqa: BLE001
                return names, keys, f"{s['Title']}: {e}"
            self.record_step(s, out, settings, S, label)
            self.s.sources.register(s["Key"], out)
            changed.append(s["Key"])
            names.append(s["Title"])
            keys.append(s["Key"])
        if names and self.s.sources.has("corrected.final"):
            self.s.sources.register("corrected.final", self.records[-1]["S"])
        return names, keys, failed

    def do_correct(self) -> None:
        """Every ticked step, in order, each on the last one's output."""
        if self.s.raw is None:
            self.alert("Load a folder of spectra first (stage 1).", "No data")
            return
        S = self.stage_input()
        if S is None or S.n_spectra == 0:
            self.alert("Every spectrum is unticked in stage 1, so there is nothing to correct. Tick the "
                       "ones to use.", "No spectra ticked")
            return
        n_in = self.input_set().n_spectra
        steps, notes = [], []
        if S.n_spectra < n_in:
            notes.append(f"{n_in - S.n_spectra} excluded by tick box")
        self.records = []
        in_label = self.s.sources.label_of(self.input_key())
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for s in STEPS:
                if not self.app.ctrl[s["Enable"]].isChecked():
                    continue
                In = S
                S, settings, text, more = self.run_step(s["Name"], S)
                steps.append(text)
                notes += more
                self.record_step(s, S, settings, In, in_label)
                in_label = s["Title"]
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            self.alert(str(e), "Correction failed")
            return
        QApplication.restoreOverrideCursor()
        self.s.working = S
        self.s.sources.register_stages(self.records)
        self.s.sources.register("corrected.final", S)
        self.s.sources.select(self.s.sources.default())
        self.refresh_step_inputs()
        msg = "Applied: " + " -> ".join(steps) if steps else "No correction steps were enabled."
        msg += f"   [{S.n_spectra} of {n_in} spectra]"
        if notes:
            msg += "   skipped: " + "; ".join(notes)
        if self.records:
            msg += "   fitting: " + self.s.sources.label_of(self.s.sources.selected)
        self.s.say("%s", msg)
        self.show_step("chain")
        self.s.emit("working", S)
        if self.s.auto_save:
            self.s.save_corrections(self.records, S)

    def do_reset(self) -> None:
        if self.s.raw is None:
            return
        self.s.working = self.s.raw
        self.s.sources.select("raw.data")
        self.s.say("Reset to raw.")
        self.show_step("chain")
        self.s.emit("working", self.s.raw)

    def save_step(self, key: str):
        """Write one correction's output into its own folder."""
        if self.s.project is None:
            self.alert("There is no project yet. File > New project chooses the folder everything is "
                       "written to.", "No project")
            return None
        r = next((r for r in self.records if r["Key"] == key), None)
        if r is None:
            from ramansuite.project import rel_path
            self.alert(f"The pipeline has not produced {rel_path(key).replace(chr(92), '/')}. Tick that "
                       "step and press Apply pipeline first.", "Nothing to save")
            return None
        f = self.s.save_correction_step(key, r["S"], r["Settings"], r["What"])
        if not f:
            return None
        self.s.wrote(f, "Wrote %d spectra to %s.", r["S"].n_spectra, Path(f).name)
        return f

    def save_all_steps(self) -> None:
        if self.s.project is None:
            self.alert("There is no project yet. File > New project chooses the folder everything is "
                       "written to.", "No project")
            return
        if not self.records:
            self.alert("Nothing has been corrected yet. Press Apply pipeline first.", "Nothing to save")
            return
        self.s.save_corrections(self.records, self.s.working)

    # -------------------------------------------------------------------------------------
    #  Before / after (plotBeforeAfter)
    # -------------------------------------------------------------------------------------
    @deferred("before")
    def redraw(self, k: int = 1) -> None:
        if not self.built or self.s.raw is None:
            return
        b, a = self.before, self.after
        b.clear_all()
        a.clear_all()
        cb = self.app.stages["data"].colour_var() if self.app.stages["data"].built else ""
        if self.showing != "chain":
            s = spec(self.showing)
            r = next((r for r in self.records if r["Key"] == s["Key"]), None)
            if r is not None and r["In"] is not None:
                W.plot_all(b, r["In"], cb, highlight=min(k, r["In"].n_spectra))
                b.setTitle("Before  ·  " + r["InLabel"])
                W.plot_all(a, r["S"], cb, highlight=min(k, r["S"].n_spectra))
                a.setTitle("After  ·  " + s["Title"])
                if s["Name"] == "baseline":
                    self.draw_baseline(r, k)
                return
        B = self.input_set() or self.s.raw
        W.plot_all(b, B, cb, highlight=min(k, B.n_spectra))
        b.setTitle(self.s.sources.label_of(self.input_key()))
        after = "Corrected"
        if self.s.working is not None:
            W.plot_all(a, self.s.working, cb, highlight=min(k, self.s.working.n_spectra))
            if self.s.sources.selected:
                after = self.s.sources.label_of(self.s.sources.selected)
        a.setTitle(after)

    def draw_baseline(self, r, k: int) -> None:
        """The curve subtracted, dashed over the highlighted spectrum."""
        i = min(k, r["In"].n_spectra) - 1
        if i < 0 or i >= r["S"].n_spectra:
            return
        bb, aa = r["In"].get(i), r["S"].get(i)
        if len(aa.y) != len(bb.y):
            return
        self.before.line(bb.x, bb.y - aa.y, colour=(217, 38, 38), width=1.6, style=Qt.DashLine)


def _ref_name(r) -> str:
    if r is None:
        return ""
    return str(getattr(r, "source", "") or getattr(r, "name", ""))


def _first(v) -> float:
    """The first of a value that may be one number or one per known line."""
    try:
        a = np.ravel(np.asarray(v, float))
        return float(a[0]) if a.size else math.nan
    except (TypeError, ValueError):
        return math.nan
