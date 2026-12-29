"""Stage 6: draw a figure and export it with the numbers behind it (FiguresStage.m).

The controls make a description (figures.studio's spec); the same
description is drawn into the preview and, at the export size, into the
saved image, so what is saved is what was previewed.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QAbstractItemView, QColorDialog, QFileDialog, QLabel, QListWidget,
                               QListWidgetItem, QPlainTextEdit, QPushButton, QSlider,
                               QSplitter, QWidget)

from ramansuite import figures, peaks
from ramansuite.util import variables as V

from .. import widgets as W
from ..session import label_for
from ..stage import Stage

FONTS = ["Arial", "Helvetica", "Calibri", "Times New Roman", "Cambria", "Garamond", "Georgia",
         "Palatino Linotype", "Courier New", "Consolas"]
CMAPS = ["turbo", "parula", "viridis", "jet", "hot", "cool", "winter", "copper", "blue-red", "gray"]
KINDS = ["spectra", "peaks", "fit", "physics", "script", "combine"]
KIND_LABELS = ["Spectra", "Peak parameters against a variable", "One fit with its components",
               "A plot from Physics or Peaks, as on screen", "Your own script",
               "Combine saved figures (panels, insets)"]
# the layouts, by what they do, for each kind
LAYOUTS = dict(
    spectra=(["overlay", "stack", "subplots", "heatmap"],
             ["All on one plot", "Stacked, one above the other", "One panel each",
              "Colour map (intensity vs variable)"]),
    peaks=(["overlay", "stack", "subplots"],
           ["All on one plot", "Stacked, one above the other", "One panel each"]),
    fit=(["fit"], ["Data, fit, components and residual"]),
    physics=(["copy"], ["As drawn on screen"]),
    script=(["script"], ["As your script draws it"]),
    combine=(["row", "column", "grid"], ["Side by side", "One above the other", "A grid"]))
LAYOUT_HELP = dict(
    overlay="Every trace on the same axes, coloured by the variable.",
    stack="Each trace lifted above the one before: the classic temperature series. Set the gap "
          "below, or leave it on auto.",
    subplots="A grid of small panels, one per trace, sharing the x axis.",
    heatmap="Intensity as colour: Raman shift across, the variable (temperature, field...) up.",
    fit="The data as points, the fit as a line, each component dashed, and the residual underneath.",
    copy="The plot exactly as the Physics (or Peaks) stage shows it, restyled with your font, sizes "
         "and colours.",
    script="Whatever your code draws. Font, ticks and labels from the Style and Text tabs are applied "
           "after it runs.",
    row="The panels side by side, (a), (b), ...; insets in a corner of the panel they belong to.",
    column="The panels one above the other, (a), (b), ...; insets in a corner of their panel.",
    grid="The panels in a grid, (a), (b), ...; insets in a corner of their panel.")
COMBINE_AS = ["panel", "inset"]
COMBINE_PANELS = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
COMBINE_CORNERS = ["top right", "top left", "bottom right", "bottom left"]
# what a figure template keeps: every setting of the Style tab and the size
TEMPLATE_KEYS = ["figFont", "figFontSize", "figFontColor", "figBoldTitle", "figBoldNums", "figLineW",
                 "figLineStyle", "figMarker", "figMarkerSize", "figMarkerFace", "figMarkerFaceColor",
                 "figMarkerEdge", "figMarkerEdgeColor", "figAlpha", "figErr", "figCap", "figColorMode",
                 "figCmap", "figColor", "figFill", "figFillAlpha", "figFillMode", "figFillColor",
                 "figFitColor", "figDataColor", "figCompStyle", "figResStyle", "figResColor", "figAxesW",
                 "figTickDir", "figTickLen", "figMinor", "figBox", "figGrid", "figBg", "figPlotBg",
                 "figSize", "figW", "figH"]
MINE = "Template: "                 # how a saved template is listed
FORGET = "Remove a template..."
PARTS = ["axes", "lines", "error bars", "fills", "text", "legend", "colour bar", "title", "x label",
         "y label", "x axis", "y axis", "layout", "figure"]
SIZES = [("Journal, one column", (8.5, 6.5)), ("Journal, 1.5 columns", (12, 8.5)),
         ("Journal, two columns", (17.8, 11)), ("Slide", (25, 14)), ("Poster", (30, 22)), ("Custom", None)]
EXAMPLE_SCRIPT = ("# The data are variables here: S (the spectra), K (the peak table), F (the fits),\n"
                  "# R (the fit on screen), P (the physics fit). Draw into ax, or ask for a grid:\n"
                  "#   a = panels(2, 1)\n"
                  "for k in range(S.n_spectra):\n"
                  "    s = S.get(k)\n"
                  "    ax.plot(s.x, s.y + 100 * k, lw=1)\n"
                  "ax.set_xlabel('Raman shift (cm$^{-1}$)')\n")


class ColourButton(QPushButton):
    def __init__(self, rgb, fn=None):
        super().__init__()
        self.rgb = tuple(rgb)
        self.fn = fn
        self.setMinimumWidth(46)
        self.setFixedHeight(24)
        self._paint()
        self.clicked.connect(self._pick)

    def _paint(self):
        # min-height/padding 0: the app's button rule would make it 30 px, past its row
        self.setStyleSheet("background: rgb(%d,%d,%d); border-radius: 3px; min-height: 0; padding: 0;"
                           % tuple(int(255 * v) for v in self.rgb))

    def _pick(self):
        from PySide6.QtGui import QColor
        c = QColorDialog.getColor(QColor.fromRgbF(*self.rgb), self)
        if c.isValid():
            self.rgb = (c.redF(), c.greenF(), c.blueF())
            self._paint()
            if self.fn:
                self.fn()


class Slider(QSlider):
    """MATLAB's uislider, without ticks: value() is LO..HI."""

    def __init__(self, value, lo, hi, fn=None, tip=""):
        super().__init__(Qt.Horizontal)
        self.lo, self.hi = float(lo), float(hi)
        self.setRange(0, 1000)
        self.setValue(value)
        if tip:
            self.setToolTip(tip)
        if fn is not None:
            self.sliderReleased.connect(fn)
            self.valueChanged.connect(lambda *_: None if self.isSliderDown() else fn())

    def value(self) -> float:  # noqa: D102
        return self.lo + (self.hi - self.lo) * super().value() / 1000

    def setValue(self, v) -> None:  # noqa: N802
        super().setValue(int(round(1000 * (float(v) - self.lo) / (self.hi - self.lo))))


class FiguresStage(Stage):
    key = "figures"
    title = "Figures"

    def build(self) -> None:
        self.moved: list = []
        self.notes: list = []
        self.shapes: list = []          # arrows, lines, boxes drawn on it
        self.shape_drag = None
        self.redraw_timer = QTimer(self)
        self.redraw_timer.setSingleShot(True)
        self.redraw_timer.timeout.connect(self.draw)
        lay = W.vbox(self, spacing=6)
        self.tabs = W.PillTabs()
        self.tabs.bar.setFixedHeight(40)
        lay.addWidget(self.tabs.bar)
        left = W.Card("Figure")
        lv = W.vbox(left.body, margins=(6, 6, 6, 6))
        lv.addWidget(self.tabs.pages)
        for name, fn in (("1 Data", self._data), ("2 Layout", self._layout), ("3 Style", self._style),
                         ("4 Text", self._text), ("5 Export", self._export), ("6 More", self._more)):
            self.tabs.addTab(W.scroller(fn()), name.split(" ", 1)[1])
        self.ctrl("figTabs", self.tabs)
        right = W.Card("Preview")
        rv = W.vbox(right.body, margins=(4, 4, 4, 4))
        self.canvas = W.mpl_canvas()
        rv.addWidget(self.canvas)
        self.message = W.label("", muted=True)
        self.message.setWordWrap(True)
        rv.addWidget(self.message)
        # the figure's actions, on the preview they act on
        self.live = self.ctrl("figLive", right.add_check("live", True,
                                                         tip="Redraw the preview as soon as anything changes"))
        right.add_tool("Text", self.add_note, icon="file-text",
                       tip="Add a text box to the figure: type it, then drag it where it goes. Right-click "
                           "it to turn, edit or remove it.")
        # shapes, from a list: picking one draws it, and the list says "Add shape" again
        self.shape_button = W.combo(["Add shape...", "Arrow", "Double arrow", "Line", "Rectangle", "Ellipse"],
                                    data=["", "arrow", "doublearrow", "line", "rectangle", "ellipse"],
                                    tip="Draw on the figure: an arrow, a double arrow, a line, a rectangle or "
                                        "an ellipse. Drag its ends (or corners) where they go, the middle to "
                                        "move it; right-click it for colour, fill, thickness, line style, or "
                                        "to remove it.")
        self.shape_button.currentIndexChanged.connect(lambda *_: self.on_shape_pick())
        right.adopt(self.shape_button, 112)
        right.add_tool("Redraw", self.draw, icon="run", tip="Draw the preview again from the settings (Ctrl+D)")
        right.add_tool("", self.show_pop_out, icon="maximize",
                       tip="Pop out\nOpen it in a figure window of its own, at the export's proportions")
        right.add_tool("Save figure", self.export, icon="save", primary=True,
                       tip="Into the project (05 Figures), named and captioned in the Export tab (Ctrl+E)")
        sp = QSplitter(Qt.Horizontal)
        sp.setChildrenCollapsible(False)
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        self.first_sizes(sp, 420)
        lay.addWidget(sp, 1)
        self.canvas.figure.rs_on_label_moved = self.label_moved
        # the right button's menus on text boxes and shapes; shapes dragged (noteMenus)
        self.canvas.mpl_connect("button_press_event", self.on_canvas_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_canvas_move)
        self.canvas.mpl_connect("button_release_event", self.on_canvas_release)
        self.on_kind()

    def changed(self) -> None:
        if self.built and self.isVisible() and self.live.isChecked():
            self.redraw_timer.start(250)

    def show_pop_out(self):
        """The figure in a window of its own, at the export's proportions."""
        from PySide6.QtWidgets import QDialog
        spec = self.figure_spec()
        d = QDialog(self.window())
        d.setWindowTitle(spec.get("Title") or "Figure")
        w_cm, h_cm = self.wcm.value(), self.hcm.value() if hasattr(self, "hcm") else 6.5
        d.resize(int(w_cm * 60), int(h_cm * 60) + 20)
        v = W.vbox(d, margins=(4, 4, 4, 4))
        c = W.mpl_canvas()
        v.addWidget(c)
        try:
            from ramansuite.figures.studio import studio
            studio(spec, c.figure)
            c.draw_idle()
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Could not draw it")
            return None
        W.free_window(d).show()
        self._popout = d
        return d

    # ---- tabs (buildData, buildLayout, buildStyle, buildText, buildExport, buildMore) -----------
    @staticmethod
    def _heading(g, r: int, text: str) -> None:
        """A bold heading across the tab, in the accent's dark (FiguresStage.heading)."""
        lb = QLabel(text)
        lb.setObjectName("sectionBlue")
        g.addWidget(lb, r, 0, 1, 2)

    @staticmethod
    def _quiet(text: str, target) -> None:
        """An explanation off the panel, into TARGET's tooltip (Theme.quiet)."""
        tip = target.toolTip()
        target.setToolTip((tip + "\n" + text) if tip else text)

    @staticmethod
    def _row(*ws, stretch=None) -> QWidget:
        """Controls side by side in one cell (a 1-row uigridlayout)."""
        w = QWidget()
        h = W.hbox(w, spacing=4)
        for i, x in enumerate(ws):
            h.addWidget(x, 1 if stretch is None else stretch[i])
        return w

    def _grid_tab(self, label_w: int, rows: int = 0):
        """A tab's grid: labels LABEL_W wide on the left, 8 px padding, 6 between rows."""
        w = QWidget()
        g = W.grid(w, margins=(8, 8, 8, 8), spacing=6)
        g.setColumnMinimumWidth(0, label_w)
        g.setColumnStretch(1, 1)
        return w, g

    def _data(self) -> QWidget:
        w = QWidget()
        v = W.vbox(w, margins=(8, 8, 8, 8), spacing=8)
        ch = self.changed
        v.addWidget(W.label("What do you want to plot?", bold=True))
        self.kind = self.ctrl("figKind", W.combo(KIND_LABELS, data=KINDS, fn=self.on_kind))
        v.addWidget(self.kind)

        # ---- spectra ----
        self.spec_w = QWidget()
        sg = W.grid(self.spec_w, margins=(0, 0, 0, 0), spacing=6)
        sg.setColumnMinimumWidth(0, 96)
        sg.setColumnStretch(1, 1)
        sg.addWidget(W.label("From"), 0, 0)
        self.source = self.ctrl("figSource", W.combo(["(nothing loaded)"], data=[""], fn=self.on_source,
                                                     tip="Which stage of the data: raw, corrected..."))
        sg.addWidget(self.source, 0, 1)
        sg.addWidget(W.label("Spectra"), 1, 0)
        picks = []
        for text, n, tip in (("All", 1, ""), ("Every 2nd", 2, ""), ("Every 5th", 5, ""),
                             ("Ends", 0, "The first and the last")):
            b = W.button(text, lambda n=n: self.pick_every(n), tip=tip)
            b.setFixedHeight(22)
            picks.append(b)
        sg.addWidget(self._row(*picks), 1, 1)
        self.spectra = QListWidget()
        self.spectra.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.spectra.setToolTip("Ctrl+click or Shift+click to choose several")
        self.spectra.itemSelectionChanged.connect(ch)
        sg.addWidget(self.spectra, 2, 0, 1, 2)
        sg.setRowStretch(2, 1)
        sg.addWidget(W.label("Colour / order by"), 3, 0)
        self.color_by = self.ctrl("figColorBy", W.combo(["(file order)"], data=[""], fn=ch))
        sg.addWidget(self.color_by, 3, 1)
        sg.addWidget(W.label("Raman shift"), 4, 0)
        self.lo = self.ctrl("figLo", W.spin(0, -1e9, 1e9, fn=ch, buttons=False))
        self.hi = self.ctrl("figHi", W.spin(0, -1e9, 1e9, fn=ch, buttons=False))
        for s in (self.lo, self.hi):
            s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        to = W.label("to")
        to.setAlignment(Qt.AlignCenter)
        to.setFixedWidth(20)
        sg.addWidget(self._row(self.lo, to, self.hi, stretch=[1, 0, 1]), 4, 1)
        sg.addWidget(W.label("Normalise"), 5, 0)
        self.norm = self.ctrl("figNorm", W.combo(
            ["no", "each to its maximum", "each to its area", "each to 0..1"],
            data=["none", "max", "area", "minmax"], fn=ch))
        sg.addWidget(self.norm, 5, 1)
        self.spec_note = W.label("", muted=True)
        sg.addWidget(self.spec_note, 6, 0, 1, 2)
        v.addWidget(self.spec_w, 1)

        # ---- peak parameters ----
        self.peak_w = QWidget()
        pg_ = W.grid(self.peak_w, margins=(0, 0, 0, 0), spacing=6)
        pg_.setColumnMinimumWidth(0, 96)
        pg_.setColumnStretch(1, 1)
        lb = W.label("Peaks")
        lb.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        pg_.addWidget(lb, 0, 0)
        self.peak_list = QListWidget()
        self.peak_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.peak_list.setToolTip("One peak, or several (Ctrl+click)")
        self.peak_list.itemSelectionChanged.connect(ch)
        self.peak_list.setFixedHeight(110)
        pg_.addWidget(self.peak_list, 0, 1)
        pg_.addWidget(W.label("Quantity"), 1, 0)
        self.qty = self.ctrl("figQty", W.combo(["Raman shift (centre)"], data=["Centre"], fn=ch))
        pg_.addWidget(self.qty, 1, 1)
        pg_.addWidget(W.label("relative to"), 2, 0)
        self.rel = self.ctrl("figRel", W.combo(["nothing (absolute)"], data=["none"], fn=ch))
        pg_.addWidget(self.rel, 2, 1)
        pg_.addWidget(W.label("against"), 3, 0)
        self.against = self.ctrl("figAgainst", W.combo(["Temperature (K)"], data=["Temperature"], fn=ch))
        pg_.addWidget(self.against, 3, 1)
        self.peak_note = W.label("", muted=True)
        self.peak_note.setWordWrap(True)
        self.peak_note.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        pg_.addWidget(self.peak_note, 4, 0, 1, 2)
        pg_.setRowStretch(4, 1)
        v.addWidget(self.peak_w, 1)

        # ---- one fit ----
        self.fit_w = QWidget()
        fg = W.grid(self.fit_w, margins=(0, 0, 0, 0), spacing=6)
        fg.setColumnMinimumWidth(0, 96)
        fg.setColumnStretch(1, 1)
        fg.addWidget(W.label("Spectrum"), 0, 0)
        self.fit_pick = self.ctrl("figFitPick", W.combo(["(no fit yet)"], data=[""], fn=ch))
        fg.addWidget(self.fit_pick, 0, 1)
        self.components = self.ctrl("figComponents", W.check("show each component", True, ch))
        fg.addWidget(self.components, 1, 1)
        self.residual = self.ctrl("figResidual", W.check("residual underneath", True, ch))
        fg.addWidget(self.residual, 2, 1)
        fg.setRowStretch(3, 1)
        v.addWidget(self.fit_w, 1)

        # ---- a plot from another stage ----
        self.copy_w = QWidget()
        cg = W.grid(self.copy_w, margins=(0, 0, 0, 0), spacing=6)
        cg.setColumnMinimumWidth(0, 96)
        cg.setColumnStretch(1, 1)
        cg.addWidget(W.label("Copy"), 0, 0)
        self.copy_from = self.ctrl("figCopyFrom", W.combo(["the Physics plot", "the Peaks plot"],
                                                          data=["physics", "tracks"], fn=ch))
        cg.addWidget(self.copy_from, 0, 1)
        self._quiet("Set the plot up in its own stage first (the Klemens fit, a spectral weight, your "
                    "analysis). It is copied as it is, then given your style.", self.copy_from)
        cg.setRowStretch(1, 1)
        v.addWidget(self.copy_w, 1)

        # ---- your own script ----
        self.script_w = QWidget()
        xg = W.vbox(self.script_w, spacing=4)
        xg.addWidget(W.label("Your Python code (draws into ax):", bold=True))
        self.code = QPlainTextEdit(EXAMPLE_SCRIPT)
        self.code.setLineWrapMode(QPlainTextEdit.NoWrap)
        f = self.code.font()
        f.setFamily("Consolas")
        self.code.setFont(f)
        xg.addWidget(self.code, 1)
        run = W.button("Run", self.draw, primary=True)        # bold in MATLAB: the accent
        xg.addWidget(self._row(
            run, W.button("Example", lambda: self.code.setPlainText(EXAMPLE_SCRIPT),
                          tip="Put the example script back"),
            W.button("Copy names", self.copy_names, tip="Copy the list of variables to the clipboard")))
        self.vars_box = QPlainTextEdit()
        self.vars_box.setReadOnly(True)
        self.vars_box.setFixedHeight(150)
        self.vars_box.setToolTip("The variables your script can use")
        f = self.vars_box.font()
        f.setFamily("Consolas")
        f.setPixelSize(11)
        self.vars_box.setFont(f)
        xg.addWidget(self.vars_box)
        v.addWidget(self.script_w, 1)

        # ---- figures saved earlier, combined ----
        # tick the saved figures to use; each is a panel, (a), (b) ..., or an
        # inset in a corner of one; made from each figure's .mplfig
        from PySide6.QtWidgets import QHeaderView, QTableWidget
        self.combine_w = QWidget()
        cg = W.grid(self.combine_w, margins=(0, 0, 0, 0), spacing=6)
        cg.setColumnMinimumWidth(0, 96)
        cg.setColumnStretch(1, 1)
        cg.addWidget(W.label("Saved figures to combine", bold=True), 0, 0, 1, 2)
        self.combine = QTableWidget(0, 6)
        self.combine.setHorizontalHeaderLabels(["Use", "Figure", "As", "In panel", "Corner", "Size"])
        self.combine.verticalHeader().setVisible(False)
        self.combine.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.combine.horizontalHeader()
        for c, wd in ((0, 36), (2, 62), (3, 62), (4, 92), (5, 48)):
            hh.setSectionResizeMode(c, QHeaderView.Fixed)
            self.combine.setColumnWidth(c, wd)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        self.combine.setToolTip("Tick the figures to use. A panel takes the next letter; an inset sits in a "
                                "corner of the panel named, at Size (a fraction of it). Save figure writes "
                                "the .mplfig they come from (tick fig in the Export tab).")
        self.combine.files = []
        cg.addWidget(self.combine, 1, 0, 1, 2)
        cg.setRowStretch(1, 1)
        cg.addWidget(W.label("Panel labels"), 2, 0)
        self.panel_labels = self.ctrl("figPanelLabels", W.combo(["(a)", "a", "(A)", "A", "none"], fn=ch))
        cg.addWidget(self.panel_labels, 2, 1)
        cg.addWidget(W.button("Refresh the list", self.fill_combine,
                              tip="Read the project's saved figures again"), 3, 0, 1, 2)
        v.addWidget(self.combine_w, 1)
        return w

    def _layout(self) -> QWidget:
        w = QWidget()
        g = W.grid(w, margins=(8, 8, 8, 8), spacing=8)
        g.setColumnMinimumWidth(0, 120)
        g.setColumnStretch(1, 1)
        ch = self.changed
        g.addWidget(W.label("How should it be arranged?", bold=True), 0, 0, 1, 2)
        self.layout_ = self.ctrl("figLayout", W.combo(["All on one plot"], data=["overlay"],
                                                      fn=self.on_layout))
        g.addWidget(self.layout_, 1, 0, 1, 2)
        g.addWidget(W.label("Stacked", bold=True), 2, 0, 1, 2)
        g.addWidget(W.label("Gap between traces"), 3, 0)
        self.offset = self.ctrl("figOffset", W.line_edit("auto", fn=ch, tip="A number in the y units, or auto"))
        g.addWidget(self.offset, 3, 1)
        self.labels = self.ctrl("figLabels", W.check("name each trace at its end", True, ch))
        g.addWidget(self.labels, 4, 0, 1, 2)
        self.stack_ticks = self.ctrl("figStackTicks", W.check("keep the y-axis numbers", False, ch))
        g.addWidget(self.stack_ticks, 5, 0, 1, 2)
        g.addWidget(W.label("One panel each", bold=True), 6, 0, 1, 2)
        g.addWidget(W.label("Columns (0 = auto)"), 7, 0)
        self.cols = self.ctrl("figCols", W.spin(0, 0, 12, integer=True, fn=ch))
        g.addWidget(self.cols, 7, 1)
        self.same_y = self.ctrl("figSameY", W.check("same y scale in every panel", False, ch))
        g.addWidget(self.same_y, 8, 0, 1, 2)
        g.setRowStretch(9, 1)
        return w

    def _style(self) -> QWidget:
        w, g = self._grid_tab(130)
        ch = self.changed
        r = 0

        def row(label, x):
            nonlocal r
            g.addWidget(W.label(label), r, 0)
            g.addWidget(x, r, 1)
            g.setRowMinimumHeight(r, 24)        # RowHeight 24, as every row of the tab
            r += 1

        def head(text):
            nonlocal r
            self._heading(g, r, text)
            g.setRowMinimumHeight(r, 24)
            r += 1

        # the ready-made styles, then the person's own: every setting of this
        # tab and the figure's size, saved under a name to use again
        self.preset = self.ctrl("figPreset", W.combo(self.preset_items(), fn=self.apply_preset))
        save_t = W.button("Save as template...", self.save_template,
                          tip="Keep every setting of this tab, and the figure's size, under a name: it is "
                              "offered here from then on, in every project")
        row("Ready-made style", self._row(self.preset, save_t, stretch=[1, 0]))
        head("Text")
        self.font = self.ctrl("figFont", W.combo(FONTS, "Arial", ch,
                                                 tip="Pick one, or type the name of any font on this computer"))
        self.font.setEditable(True)
        self.font.lineEdit().editingFinished.connect(ch)
        row("Font", self.font)
        self.font_size = self.ctrl("figFontSize", W.spin(11, 5, 40, integer=True, fn=ch))
        row("Size (pt)", self.font_size)
        self.font_color = self.ctrl("figFontColor", ColourButton((0, 0, 0), ch))
        row("Colour", self.font_color)
        self.bold_title = self.ctrl("figBoldTitle", W.check("title", True, ch))
        self.bold_nums = self.ctrl("figBoldNums", W.check("numbers", False, ch))
        row("Bold", self._row(self.bold_title, self.bold_nums))
        head("Lines and points")
        self.line_w = self.ctrl("figLineW", W.spin(1.2, 0.25, 8, step=0.25, fn=ch))
        row("Line width", self.line_w)
        self.line_style = self.ctrl("figLineStyle", W.combo(
            ["solid", "dashed", "dotted", "dash-dot", "no line (points only)"],
            data=["-", "--", ":", "-.", "none"], fn=ch))
        row("Line style", self.line_style)
        self.marker = self.ctrl("figMarker", W.combo(
            ["none", "circle", "square", "diamond", "triangle", "cross", "plus", "dot"],
            data=["none", "o", "s", "d", "^", "x", "+", "."], fn=ch))
        row("Marker", self.marker)
        self.marker_size = self.ctrl("figMarkerSize", W.spin(6, 1, 30, fn=ch))
        row("Marker size", self.marker_size)
        # the circles and dots: filled with the line's colour, hollow, or one
        # colour; their rim likewise
        self.marker_face = self.ctrl("figMarkerFace", W.combo(
            ["as the line", "hollow", "one colour"], data=["line", "none", "color"], fn=ch,
            tip="Inside each marker (circles, squares, the data points of a fit)"))
        self.marker_face_color = self.ctrl("figMarkerFaceColor", ColourButton((1, 1, 1), ch))
        row("Marker fill", self._row(self.marker_face, self.marker_face_color))
        self.marker_edge = self.ctrl("figMarkerEdge", W.combo(
            ["as the line", "one colour"], data=["line", "color"], fn=ch, tip="The rim of each marker"))
        self.marker_edge_color = self.ctrl("figMarkerEdgeColor", ColourButton((0, 0, 0), ch))
        row("Marker edge", self._row(self.marker_edge, self.marker_edge_color))
        self.alpha = self.ctrl("figAlpha", Slider(1, 0.1, 1, ch, tip="Left is see-through, right is solid"))
        row("Opacity", self.alpha)
        self.err = self.ctrl("figErr", W.check("show", True, ch))
        self.cap = self.ctrl("figCap", W.spin(3, 0, 20, fn=ch, tip="Cap width"))
        row("Error bars", self._row(self.err, self.cap))
        head("Colours")
        self.color_mode = self.ctrl("figColorMode", W.combo(
            ["by the variable (colour map)", "all one colour", "distinct colours"],
            data=["colormap", "single", "order"], fn=ch))
        row("Colour the traces", self.color_mode)
        self.cmap = self.ctrl("figCmap", W.combo(CMAPS, "turbo", ch))
        row("Colour map", self.cmap)
        self.single = self.ctrl("figColor", ColourButton((0, 0.45, 0.74), ch))
        row("One colour", self.single)
        self.fill = self.ctrl("figFill", W.check("", False, ch))
        self.fill.setFixedWidth(50)
        self.fill_alpha = self.ctrl("figFillAlpha", Slider(0.2, 0.05, 1, ch, tip="How solid the fill is"))
        row("Fill under curves", self._row(self.fill, self.fill_alpha, stretch=[0, 1]))
        self.fill_mode = self.ctrl("figFillMode", W.combo(["as the line", "one colour"], data=["same", "one"],
                                                          fn=ch))
        self.fill_color = self.ctrl("figFillColor", ColourButton((0.6, 0.7, 0.9), ch))
        row("Fill colour", self._row(self.fill_mode, self.fill_color))
        self.fit_color = self.ctrl("figFitColor", ColourButton((0.85, 0.12, 0.12), ch))
        self.data_color = self.ctrl("figDataColor", ColourButton((0.35, 0.37, 0.42), ch))
        row("Fit / data colour", self._row(self.fit_color, self.data_color))
        self.comp_style = self.ctrl("figCompStyle", W.combo(["dashed", "solid", "dotted", "dash-dot"],
                                                            data=["--", "-", ":", "-."], fn=ch))
        row("Fit components", self.comp_style)
        self.res_style = self.ctrl("figResStyle", W.combo(["line", "points", "stems", "shaded"],
                                                          data=["line", "points", "stems", "area"], fn=ch))
        self.res_color = self.ctrl("figResColor", ColourButton((0.35, 0.37, 0.42), ch))
        row("Residual", self._row(self.res_style, self.res_color))
        head("Axes and ticks")
        self.axes_w = self.ctrl("figAxesW", W.spin(1, 0.25, 5, step=0.25, fn=ch))
        row("Axis line width", self.axes_w)
        self.tick_dir = self.ctrl("figTickDir", W.combo(["inside", "outside", "both"], data=["in", "out", "both"],
                                                        fn=ch))
        row("Ticks", self.tick_dir)
        self.tick_len = self.ctrl("figTickLen", W.spin(0.015, 0, 0.1, step=0.005, fn=ch))
        row("Tick length", self.tick_len)
        self.minor = self.ctrl("figMinor", W.check("minor", False, ch))
        self.box = self.ctrl("figBox", W.check("box", True, ch))
        row("Minor ticks / box", self._row(self.minor, self.box))
        self.grid_ = self.ctrl("figGrid", W.combo(["none", "major", "major and minor"],
                                                  data=["off", "major", "minor"], fn=ch))
        row("Grid", self.grid_)
        self.bg = self.ctrl("figBg", ColourButton((1, 1, 1), ch))
        self.bg.setToolTip("Around the plot")
        self.plot_bg = self.ctrl("figPlotBg", ColourButton((1, 1, 1), ch))
        self.plot_bg.setToolTip("Inside the axes")
        row("Background", self._row(self.bg, self.plot_bg))
        g.setRowStretch(r, 1)
        return w

    def _text(self) -> QWidget:
        w, g = self._grid_tab(110)
        ch = self.changed
        r = 0

        def row(label, x):
            nonlocal r
            g.addWidget(W.label(label), r, 0)
            g.addWidget(x, r, 1)
            g.setRowMinimumHeight(r, 24)        # RowHeight 24, as every row of the tab
            r += 1

        self.interp = self.ctrl("figInterp", W.combo(
            ["TeX:  cm^{-1},  \\alpha,  x_0", "LaTeX:  $\\mathrm{cm}^{-1}$,  $\\alpha$", "plain text"],
            data=["tex", "latex", "none"], fn=ch))
        row("Text is written in", self.interp)
        self._quiet("Empty = automatic, a space = none. Used for the title, the axis labels, the legend, "
                    "the trace names and the tick numbers.", self.interp)
        self.title_ = self.ctrl("figTitle", W.line_edit(fn=ch, tip="Empty = automatic, a space = none"))
        row("Title", self.title_)
        self.xlabel = self.ctrl("figXLabel", W.line_edit(fn=ch))
        row("x-axis label", self.xlabel)
        self.ylabel = self.ctrl("figYLabel", W.line_edit(fn=ch))
        row("y-axis label", self.ylabel)
        self._heading(g, r, "Legend and colour bar")
        r += 1
        self.legend = self.ctrl("figLegend", W.combo(
            ["none", "best place", "top right", "top left", "bottom right", "bottom left", "outside, right"],
            data=["off", "best", "northeast", "northwest", "southeast", "southwest", "eastoutside"], fn=ch))
        row("Legend", self.legend)
        self.legend_box = self.ctrl("figLegendBox", W.check("frame round the legend", False, ch))
        row("", self.legend_box)
        self.colorbar = self.ctrl("figColorbar", W.check("", True, ch))
        self.colorbar.setFixedWidth(50)
        self.cb_label = self.ctrl("figCbLabel", W.line_edit(fn=ch, placeholder="its label (automatic)"))
        row("Colour bar", self._row(self.colorbar, self.cb_label, stretch=[0, 1]))
        self._heading(g, r, "Axes")
        r += 1
        self.xfrom = self.ctrl("figXFrom", W.line_edit("", placeholder="auto", fn=ch))
        self.xto = self.ctrl("figXTo", W.line_edit("", placeholder="auto", fn=ch))
        row("x from / to", self._row(self.xfrom, self.xto))
        self.yfrom = self.ctrl("figYFrom", W.line_edit("", placeholder="auto", fn=ch))
        self.yto = self.ctrl("figYTo", W.line_edit("", placeholder="auto", fn=ch))
        row("y from / to", self._row(self.yfrom, self.yto))
        self.logx = self.ctrl("figLogX", W.check("log x", False, ch))
        self.logy = self.ctrl("figLogY", W.check("log y", False, ch))
        self.revx = self.ctrl("figRevX", W.check("reverse x", False, ch))
        row("Scale", self._row(self.logx, self.logy, self.revx))
        self._heading(g, r, "Fit")
        r += 1
        self.res_label = self.ctrl("figResLabel", W.line_edit("Residual", fn=ch))
        row("Residual label", self.res_label)
        lb = QLabel("Trace names")
        lb.setObjectName("sectionBlue")
        lb.setToolTip("Type a new name to rename a trace")
        g.addWidget(lb, r, 0, 1, 2)
        r += 1
        self.names = W.Table(pd.DataFrame({"Name": pd.Series(dtype=str), "Shown as": pd.Series(dtype=str)}),
                             editable=["Shown as"], fit_rows=False)
        self.names.setFixedHeight(170)
        self.names.setToolTip("TeX or LaTeX as chosen above, e.g. $T_\\mathrm{N}$ = 120 K")
        self.names.model_.edited.connect(lambda *a: self.changed())
        g.addWidget(self.names, r, 0, 1, 2)
        g.setRowStretch(r + 1, 1)
        return w

    def _export(self) -> QWidget:
        w, g = self._grid_tab(110)
        r = 0

        def row(label, x):
            nonlocal r
            g.addWidget(W.label(label), r, 0)
            g.addWidget(x, r, 1)
            g.setRowMinimumHeight(r, 24)        # RowHeight 24, as every row of the tab
            r += 1

        self.size = self.ctrl("figSize", W.combo([s for s, _ in SIZES], fn=self.on_size))
        row("Size", self.size)
        self.wcm = self.ctrl("figW", W.spin(8.5, 2, 60, fn=self.custom_size, buttons=False))
        self.hcm = self.ctrl("figH", W.spin(6.5, 2, 60, fn=self.custom_size, buttons=False))
        for s in (self.wcm, self.hcm):
            s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        cm = W.label("cm")
        cm.setFixedWidth(24)
        row("Width x height", self._row(self.wcm, self.hcm, cm, stretch=[1, 1, 0]))
        self.dpi = self.ctrl("figDPI", W.combo(["300 dpi", "600 dpi", "1200 dpi"], 600, data=[300, 600, 1200]))
        row("Resolution", self.dpi)
        self.fmts = {}
        for f, on in (("PNG", True), ("PDF", True), ("SVG", False), ("TIF", False), ("FIG", False)):
            self.fmts[f] = self.ctrl("fig" + f, W.check(f.lower(), on))
        row("Formats", self._row(*self.fmts.values()))
        self._heading(g, r, "Save it in the project")
        r += 1
        self.name = self.ctrl("figName", W.line_edit(placeholder="e.g. Fig1_spectra (made from the plot if empty)"))
        row("Name", self.name)
        lb = W.label("Caption")
        lb.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        g.addWidget(lb, r, 0)
        self.caption = QPlainTextEdit()
        self.caption.setPlaceholderText("What the figure shows. The report uses it as the caption.")
        self.caption.setFixedHeight(48)
        g.addWidget(self.caption, r, 1)
        r += 1
        self.where = W.label("", muted=True)
        self.where.setWordWrap(True)
        g.addWidget(self.where, r, 0, 1, 2)
        r += 1
        save = W.button("Save in the project", self.export, primary=True,
                        tip="Into 05 Figures, in a folder named after the figure (Ctrl+E)")
        g.addWidget(self._row(save, W.button("Save elsewhere...", lambda: self.export(elsewhere=True))),
                    r, 0, 1, 2)
        r += 1
        g.addWidget(self._row(W.button("Copy to clipboard", self.copy_figure,
                                       tip="Paste straight into Word or PowerPoint"),
                              W.button("Open the figures folder", self.open_figures)), r, 0, 1, 2)
        r += 1
        self._heading(g, r, "Figures saved in this project")
        r += 1
        self.saved = QListWidget()
        self.saved.setToolTip("Double-click to open the folder of that figure")
        self._quiet("The Report stage picks its figures from this list.", self.saved)
        self.saved.itemDoubleClicked.connect(self.open_saved)
        self.saved.setFixedHeight(150)
        g.addWidget(self.saved, r, 0, 1, 2)
        r += 1
        g.addWidget(self._row(W.button("Add to the report", self.send_to_report,
                                       tip="Puts the selected figure at the end of the report, with its caption"),
                              W.button("Refresh the list", self.fill_saved)), r, 0, 1, 2)
        g.setRowStretch(r + 1, 1)
        return w

    def _more(self) -> QWidget:
        w = QWidget()
        v = W.vbox(w, margins=(8, 8, 8, 8), spacing=6)
        self.extra = W.Table(pd.DataFrame({"Part": pd.Series(dtype=str), "Property": pd.Series(dtype=str),
                                           "Value": pd.Series(dtype=str)}),
                             editable=["Part", "Property", "Value"], fit_rows=False)
        self._quiet("Set any property matplotlib has, on any part of the figure. Applied after everything "
                    "else. Values as in Python: 0.5, (1, 0, 0), 'none', True. Double-click a property "
                    "below to add it.", self.extra)
        self.extra.model_.edited.connect(lambda *a: self.changed())
        v.addWidget(self.extra, 1)
        v.addWidget(self._row(W.button("Add a row", lambda: self.add_extra("axes", "", "")),
                              W.button("Remove selected", self.remove_extra),
                              W.button("Clear all", self.clear_extra)))
        v.addWidget(W.label("What can be set:", bold=True))
        self.part = W.combo(PARTS, fn=self.list_properties)
        v.addWidget(self.part)
        self.prop_list = QListWidget()
        f = self.prop_list.font()
        f.setFamily("Consolas")
        self.prop_list.setFont(f)
        self.prop_list.setToolTip("Double-click to add it to the table with its current value")
        self.prop_list.itemDoubleClicked.connect(self.pick_property)
        v.addWidget(self.prop_list, 1)
        self.problems = QLabel("")
        self.problems.setStyleSheet("color: #BF3326;")
        self.problems.setWordWrap(True)
        v.addWidget(self.problems)
        return w

    # =====================================================================================
    def on_show(self) -> None:
        self.update_controls()
        self.fill_saved()

    def on_session(self, what, value) -> None:
        if what in ("raw", "working", "final", "restored", "project", "fits"):
            self.update_controls()

    def update_controls(self) -> None:
        """Refill every list from what is loaded now (updateFigureControls)."""
        self.fill_sources()
        self.fill_saved()
        self.fill_peaks()
        self.fill_fits()
        self.on_kind_quiet(self.kind.currentData())
        if self.kind.currentData() == "script":
            self.show_variables()

    def fill_sources(self) -> None:
        keys, labels = [], []
        if self.s.working is not None and self.s.working.n_spectra > 0:
            keys, labels = ["__working__"], ["The data being worked on"]
        for k in self.s.sources.keys():
            keys.append(k)
            labels.append(label_for(k))
        if not keys:
            W.set_items(self.source, ["(nothing loaded)"], [""])
        else:
            W.set_items(self.source, labels, keys)
        self.fill_spectra()

    def fill_spectra(self) -> None:
        S = self.spectrum_set()
        if S is None:
            self.spectra.clear()
            self.spec_note.setText("Load spectra in stage 1 first.")
            return
        n = S.n_spectra
        names = [S.get(k).name or f"Spectrum {k + 1}" for k in range(n)]
        if [self.spectra.item(k).text() for k in range(self.spectra.count())] != names:
            self.spectra.blockSignals(True)
            self.spectra.clear()
            for nm in names:
                self.spectra.addItem(nm)
            for k in range(n):
                self.spectra.item(k).setSelected(True)
            self.spectra.blockSignals(False)
        # what the spectra can be coloured and ordered by: a number that varies
        vs = []
        for v in S.vars:
            c = S.meta[v]
            if pd.api.types.is_numeric_dtype(c) and not pd.api.types.is_bool_dtype(c):
                x = c.to_numpy(float)
                if len(np.unique(x[np.isfinite(x)])) > 1:
                    vs.append(v)
        old = self.color_by.currentData()
        W.set_items(self.color_by, ["(file order)"] + [V.label(v, self.s.custom_vars) for v in vs],
                    [""] + vs, keep=False)
        if old in vs:
            W.set_combo(self.color_by, old)
        elif "Temperature" in vs:
            W.set_combo(self.color_by, "Temperature")
        elif vs:
            W.set_combo(self.color_by, vs[0])
        # the range: what was there, unless it lies outside these data
        lo, hi = self.span(S)
        if self.hi.value() <= self.lo.value() or self.lo.value() >= hi or self.hi.value() <= lo:
            self.lo.setValue(math.floor(lo))
            self.hi.setValue(math.ceil(hi))
        self.spec_note.setText("%d spectra, %g to %g cm⁻¹" % (n, round(lo), round(hi)))

    @staticmethod
    def span(S):
        if S.is_shared:
            return float(np.nanmin(S.x)), float(np.nanmax(S.x))
        lo, hi = math.inf, -math.inf
        for k in range(S.n_spectra):
            x = S.get(k).x
            lo, hi = min(lo, float(np.nanmin(x))), max(hi, float(np.nanmax(x)))
        return lo, hi

    def fill_peaks(self) -> None:
        K = self.s.tracks
        if K is None or K.data is None or K.data.empty:
            self.peak_list.clear()
            self.peak_note.setText("No peak parameters yet: fit the spectra (stage 3), press Final fit, "
                                   "then open stage 4.")
            return
        self.peak_note.setText("")
        t = list(K.terms)
        old = [it.data(Qt.UserRole) for it in self.peak_list.selectedItems()]
        keep = [x for x in old if x in t] or t[:1]
        self.peak_list.blockSignals(True)
        self.peak_list.clear()
        for x in t:
            it = QListWidgetItem(self.s.peak_name(x))
            it.setData(Qt.UserRole, x)
            self.peak_list.addItem(it)
            it.setSelected(x in keep)
        self.peak_list.blockSignals(False)
        from .peaks import LABELS
        q = list(K.quantities)
        first = ["Centre", "FWHM", "Height", "Area", "RelIntensity"]
        q = [x for x in first if x in q] + [x for x in q if x not in first]
        W.set_items(self.qty, [LABELS[x][0] if x in LABELS else "parameter " + x for x in q], q)
        W.set_items(self.rel, ["nothing (absolute)", "the strongest peak in each spectrum"]
                    + ["peak " + self.s.peak_name(x) for x in t], ["none", "strongest"] + t)
        # what the series ran against: the variables with values
        known = [d["Var"] for d in V.known()] + [d["Var"] for d in (self.s.custom_vars or [])]
        skip = set(K.quantities) | {"Flag", "Fitted", "Converged", "AtBound", "Index", "Use", "Excluded"}
        xs = list(known)
        for c in K.data.columns:
            col = K.data[c]
            if c in skip or c in xs or str(c).endswith("_err") or not pd.api.types.is_numeric_dtype(col):
                continue
            x = col.to_numpy(float)
            if len(np.unique(x[np.isfinite(x)])) > 1:
                xs.append(c)
        xs = [x for x in xs if x in K.data.columns and pd.api.types.is_numeric_dtype(K.data[x])
              and np.isfinite(K.data[x].to_numpy(float)).any()]
        xs = xs or ["Index"]
        W.set_items(self.against, [V.label(x, self.s.custom_vars) for x in xs], xs)

    def fill_fits(self) -> None:
        items, data = [], []
        if self.s.fit_result is not None:
            items.append("The fit on screen in stage 3")
            data.append("last")
        for src, tag in ((self.s.final_fits, "final"), (self.s.fits, "batch")):
            if src is None:
                continue
            for k, R in enumerate(src.results):
                if R is None:
                    continue
                items.append(R.name + ("  (fit all)" if tag == "batch" else ""))
                data.append(f"{tag}:{k}")
            if tag == "final" and len(data) > (1 if items and data[0] == "last" else 0):
                break
        if not items:
            W.set_items(self.fit_pick, ["(no fit yet)"], [""])
        else:
            W.set_items(self.fit_pick, items, data)

    def spectrum_set(self):
        k = self.source.currentData() if self.built else None
        if k == "__working__":
            S = self.s.working
        elif k:
            S = self.s.sources.get(k)
        else:
            S = self.s.working or self.s.raw
        return S if S is not None and S.n_spectra > 0 else None

    def on_source(self) -> None:
        self.fill_spectra()
        self.changed()

    def pick_every(self, n: int) -> None:
        """All, every 2nd, every 5th, or (0) the first and the last."""
        m = self.spectra.count()
        if not m:
            return
        pick = {0, m - 1} if n == 0 else set(range(0, m, n))
        self.spectra.blockSignals(True)
        for k in range(m):
            self.spectra.item(k).setSelected(k in pick)
        self.spectra.blockSignals(False)
        self.changed()

    def on_kind(self) -> None:
        k = self.kind.currentData()
        self.on_kind_quiet(k)
        if k == "script":
            self.show_variables()
        if k == "combine":
            self.fill_combine()
        self.fill_saved()
        self.on_layout()

    def fill_combine(self) -> None:
        """The project's saved figures that can be combined (those with a
        .mplfig), keeping what was set for any still there (fillCombine)."""
        from PySide6.QtWidgets import QCheckBox, QTableWidgetItem
        t = self.combine
        old = {f: self.combine_row(r) for r, f in enumerate(t.files)}
        rows, files = [], []
        P = self.s.project
        if P is not None:
            try:
                T = figures.saved(P.folder("figures", create=False))
            except Exception:  # noqa: BLE001
                T = pd.DataFrame()
            for k in range(len(T)):
                f = Path(T["Folder"].iloc[k]) / (T["Name"].iloc[k] + ".mplfig")
                if not f.is_file():
                    continue
                rows.append(old.get(str(f), dict(use=False, name=str(T["Name"].iloc[k]), role="panel",
                                                 host="(a)", corner="top right", size=0.4)))
                files.append(str(f))
        t.blockSignals(True)
        t.setRowCount(len(rows))
        for r, d in enumerate(rows):
            cb = QCheckBox()
            cb.setChecked(bool(d["use"]))
            cb.toggled.connect(lambda *_: self.changed())
            t.setCellWidget(r, 0, cb)
            it = QTableWidgetItem(d["name"])
            it.setFlags(Qt.ItemIsEnabled)
            t.setItem(r, 1, it)
            for c, items, key in ((2, COMBINE_AS, "role"), (3, COMBINE_PANELS, "host"),
                                  (4, COMBINE_CORNERS, "corner")):
                t.setCellWidget(r, c, W.combo(items, d[key], fn=self.changed))
            sp = W.spin(float(d["size"]), 0.15, 0.7, step=0.05, buttons=False, fn=self.changed)
            t.setCellWidget(r, 5, sp)
        t.files = files
        t.blockSignals(False)
        if not rows:
            t.setToolTip("No saved figure has a .mplfig yet: draw one, tick fig in the Export tab, then "
                         "Save figure.")

    def combine_row(self, r: int) -> dict:
        t = self.combine
        return dict(use=t.cellWidget(r, 0).isChecked(), name=t.item(r, 1).text(),
                    role=t.cellWidget(r, 2).currentText(), host=t.cellWidget(r, 3).currentText(),
                    corner=t.cellWidget(r, 4).currentText(), size=float(t.cellWidget(r, 5).value()))

    def combine_parts(self) -> dict:
        """What the combination is made of, from the table (combineParts)."""
        parts = []
        for r, f in enumerate(self.combine.files):
            d = self.combine_row(r)
            if not d["use"]:
                continue
            parts.append(dict(file=f, name=d["name"], role=d["role"],
                              host=ord(d["host"][1]) - ord("a") + 1, corner=d["corner"], size=d["size"]))
        return dict(parts=parts, labelStyle=self.panel_labels.currentText())

    def on_kind_quiet(self, k) -> None:
        for part, w in (("spectra", self.spec_w), ("peaks", self.peak_w), ("fit", self.fit_w),
                        ("physics", self.copy_w), ("script", self.script_w), ("combine", self.combine_w)):
            w.setVisible(part == k)
        data, labels = LAYOUTS.get(k, LAYOUTS["spectra"])
        old = self.layout_.currentData()
        self.layout_.blockSignals(True)
        W.set_items(self.layout_, labels, data, keep=False)
        if old in data:
            W.set_combo(self.layout_, old)
        self.layout_.blockSignals(False)
        self.layout_.setToolTip(LAYOUT_HELP.get(self.layout_.currentData(), ""))

    def on_layout(self) -> None:
        lay = self.layout_.currentData()
        self.layout_.setToolTip(LAYOUT_HELP.get(lay, ""))
        for c in (self.offset, self.labels, self.stack_ticks):
            c.setEnabled(lay == "stack")
        self.labels.setEnabled(lay == "stack" and self.kind.currentData() == "spectra")
        for c in (self.cols, self.same_y):
            c.setEnabled(lay == "subplots")
        self.changed()

    def on_size(self) -> None:
        wh = dict(SIZES).get(self.size.currentText())
        if not wh:
            return
        for s, v in ((self.wcm, wh[0]), (self.hcm, wh[1])):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def custom_size(self) -> None:
        self.size.blockSignals(True)
        W.set_combo(self.size, "Custom")
        self.size.blockSignals(False)

    # ---- the person's templates (presetItems, templates, saveTemplate, applyTemplate) ---------
    def preset_items(self) -> list:
        """The ready-made styles, the person's templates, and (when there are
        any) the way to remove one."""
        items = ["(choose to apply)", "Journal", "Presentation", "Screen"]
        T = self.templates()
        items += [MINE + d["name"] for d in T]
        if T:
            items.append(FORGET)
        return items

    @staticmethod
    def templates() -> list:
        """The figure styles saved by the person (name, values)."""
        import json
        from .. import prefs
        try:
            T = json.loads(prefs.get("FigureTemplates", "") or "[]")
            return [d for d in T if isinstance(d, dict) and "name" in d]
        except Exception:  # noqa: BLE001
            return []

    def _ctrl_value(self, w):
        from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox
        if isinstance(w, ColourButton):
            return list(w.rgb)
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QComboBox):
            d = w.currentData()
            return d if d is not None and w.isEditable() is False else w.currentText()
        if isinstance(w, (QAbstractSpinBox, Slider)) or hasattr(w, "value"):
            return float(w.value())
        return None

    def _set_ctrl_value(self, w, v) -> None:
        from PySide6.QtWidgets import QCheckBox, QComboBox
        if isinstance(w, ColourButton):
            w.rgb = tuple(float(c) for c in v)
            w._paint()
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(v))
        elif isinstance(w, QComboBox):
            W.set_combo(w, v)
        elif hasattr(w, "setValue"):
            w.setValue(v)

    def save_template(self, name: str = "") -> None:
        """This tab's settings and the figure's size, kept under a name (the
        same name replaces it) (saveTemplate)."""
        import json
        from PySide6.QtWidgets import QInputDialog
        from .. import prefs
        if not name:
            if not self.app.interactive:
                return
            name, ok = QInputDialog.getText(self, "Save as template", "Name of the template:", text="My style")
            if not ok:
                return
        name = str(name).strip()
        if not name:
            return
        v = {}
        for f in TEMPLATE_KEYS:
            w = self.app.ctrl.get(f)
            if w is not None:
                val = self._ctrl_value(w)
                if val is not None:
                    v[f] = val
        T = [d for d in self.templates() if d["name"] != name]
        T.append(dict(name=name, values=v))
        prefs.set("FigureTemplates", json.dumps(T))
        self.refresh_presets()
        self.s.say("Template '%s' saved: Ready-made style offers it from now on.", name)

    def refresh_presets(self) -> None:
        self.preset.blockSignals(True)
        W.set_items(self.preset, self.preset_items(), keep=False)
        self.preset.setCurrentIndex(0)
        self.preset.blockSignals(False)

    def apply_template(self, name: str) -> None:
        d = next((d for d in self.templates() if d["name"] == name), None)
        self.refresh_presets()
        if d is None:
            return
        for f, val in (d.get("values") or {}).items():
            w = self.app.ctrl.get(f)
            if w is None:
                continue
            try:
                self._set_ctrl_value(w, val)
            except Exception:  # noqa: BLE001
                pass
        self.changed()
        self.s.say("Template '%s' applied.", name)

    def forget_template(self, names=None) -> None:
        """Remove templates, chosen from a list (forgetTemplate)."""
        import json
        from .. import prefs
        T = self.templates()
        self.refresh_presets()
        if not T:
            return
        if names is None:
            if not self.app.interactive:
                return
            from PySide6.QtWidgets import QDialog, QListWidget
            dlg = QDialog(self.window())
            dlg.setWindowTitle("Remove templates")
            v = W.vbox(dlg, margins=(12, 12, 12, 12), spacing=8)
            v.addWidget(W.label("Templates to remove:"))
            lw = QListWidget()
            lw.setSelectionMode(QAbstractItemView.ExtendedSelection)
            lw.addItems([d["name"] for d in T])
            v.addWidget(lw)
            row = QWidget()
            h = W.hbox(row, spacing=8)
            h.addStretch(1)
            h.addWidget(W.button("OK", dlg.accept, primary=True))
            h.addWidget(W.button("Cancel", dlg.reject))
            v.addWidget(row)
            dlg.resize(280, 240)
            if not dlg.exec():
                return
            names = [it.text() for it in lw.selectedItems()]
        if not names:
            return
        T = [d for d in T if d["name"] not in names]
        prefs.set("FigureTemplates", json.dumps(T))
        self.refresh_presets()
        self.s.say("Template(s) removed.")

    def apply_preset(self) -> None:
        name = self.preset.currentText()
        if name.startswith(MINE):
            self.apply_template(name[len(MINE):])
            return
        if name == FORGET:
            self.forget_template()
            return
        v = dict(Journal=("Times New Roman", 9, 1.0, 0.8, "in", True, True, "off"),
                 Presentation=("Arial", 16, 2.0, 1.5, "out", False, False, "off"),
                 Screen=("Arial", 11, 1.2, 1.0, "in", False, True, "major")).get(self.preset.currentText())
        if v is None:
            return
        W.set_combo(self.font, v[0])
        self.font_size.setValue(v[1])
        self.line_w.setValue(v[2])
        self.axes_w.setValue(v[3])
        W.set_combo(self.tick_dir, v[4])
        self.minor.setChecked(v[5])
        self.box.setChecked(v[6])
        W.set_combo(self.grid_, v[7])
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(0)
        self.preset.blockSignals(False)
        self.changed()

    def show_variables(self) -> None:
        lines = []
        for k, v in self.script_variables().items():
            if v is None:
                continue
            what = type(v).__name__
            n = getattr(v, "n_spectra", None)
            if n is not None:
                what += f" ({n} spectra)"
            elif isinstance(v, pd.DataFrame):
                what += " (%d x %d)" % v.shape
            lines.append(f"{k:<4} {what}")
        self.vars_box.setPlainText("\n".join(lines))

    def copy_names(self) -> None:
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText("\n".join(l.split()[0] for l in self.vars_box.toPlainText().splitlines()
                                                   if l.strip()))

    def open_figures(self) -> None:
        if self.s.project is None:
            self.alert("Open or create a project first (File menu).", "No project")
            return
        self.app.reveal(self.s.project.folder("figures"))

    def open_saved(self, it) -> None:
        f = it.data(Qt.UserRole)
        if f:
            self.app.reveal(f)
            self.s.say("Opened %s", f)

    # =====================================================================================
    #  The description
    # =====================================================================================
    def figure_spec(self) -> dict:
        kind = self.kind.currentData()
        data, auto = self.figure_data(kind)
        it = self.interp.currentData()
        spec = dict(kind="copy" if kind == "physics" else kind, layout=self.layout_.currentData(),
                    data=data)
        if "termNames" in auto:
            spec["termNames"] = auto["termNames"]
        st = dict(Font=self.font.currentText().strip() or "Arial", FontSize=self.font_size.value(),
                  FontColor=self.font_color.rgb, TitleBold=self.bold_title.isChecked(),
                  BoldNumbers=self.bold_nums.isChecked(), LineWidth=self.line_w.value(),
                  LineStyle=self.line_style.currentData(), Marker=self.marker.currentData(),
                  MarkerSize=self.marker_size.value(), CapSize=self.cap.value(),
                  MarkerFace=self.marker_face.currentData(), MarkerFaceColor=self.marker_face_color.rgb,
                  MarkerEdge=self.marker_edge.currentData(), MarkerEdgeColor=self.marker_edge_color.rgb,
                  Alpha=self.alpha.value(), ErrorBars=self.err.isChecked(),
                  ColorMode=self.color_mode.currentData(), Colormap=self.cmap.currentText(),
                  SingleColor=self.single.rgb, DataColor=self.data_color.rgb,
                  FitColor=self.fit_color.rgb, Fill=self.fill.isChecked(),
                  FillAlpha=self.fill_alpha.value(), FillColorMode=self.fill_mode.currentData(),
                  FillColor=self.fill_color.rgb, ComponentStyle=self.comp_style.currentData(),
                  ResidualStyle=self.res_style.currentData(), ResidualColor=self.res_color.rgb,
                  Background=self.bg.rgb, PlotBackground=self.plot_bg.rgb, AxesWidth=self.axes_w.value(),
                  Box=self.box.isChecked(), Grid=self.grid_.currentData(),
                  MinorTicks=self.minor.isChecked(), TickDir=self.tick_dir.currentData(),
                  TickLength=self.tick_len.value())
        if kind == "peaks" and st["LineStyle"] == "-" and st["Marker"] == "none":
            st["Marker"] = "o"
        num = lambda e: _num(e.text())  # noqa: E731
        ren = [[str(a), str(b)] for a, b in zip(self.names.df.get("Name", []),
                                                self.names.df.get("Shown as", []))] \
            if not self.names.df.empty else []
        labels = dict(
            Title=self.title_.text() or auto.get("Title", ""),
            XLabel=self.xlabel.text() or auto.get("XLabel", ""),
            YLabel=self.ylabel.text() or auto.get("YLabel", ""),
            Legend=self.legend.currentData(), LegendBox=self.legend_box.isChecked(),
            Colorbar=self.colorbar.isChecked(),
            ColorbarLabel=self.cb_label.text() or auto.get("Colorbar", ""),
            XLim=(num(self.xfrom), num(self.xto)), YLim=(num(self.yfrom), num(self.yto)),
            LogX=self.logx.isChecked(), LogY=self.logy.isChecked(), ReverseX=self.revx.isChecked(),
            StackOffset=num(self.offset), StackLabels=self.labels.isChecked(),
            StackTicks=self.stack_ticks.isChecked(),
            Cols=self.cols.value() or math.nan, SameY=self.same_y.isChecked(),
            Components=self.components.isChecked(), Residual=self.residual.isChecked(),
            Interpreter=it, Rename=ren, ResidualLabel=self.res_label.text(),
            Moved=list(self.moved), Notes=list(self.notes), Shapes=list(self.shapes))
        spec["style"] = st
        spec["labels"] = labels
        spec["extra"] = self.extra.df.values.tolist() if not self.extra.df.empty else None
        self.title_.setPlaceholderText(auto.get("Title", ""))
        self.xlabel.setPlaceholderText(auto.get("XLabel", ""))
        self.ylabel.setPlaceholderText(auto.get("YLabel", ""))
        return spec

    def figure_data(self, kind):
        auto = dict(Title="", XLabel="", YLabel="", Colorbar="")
        if kind == "spectra":
            S = self.spectrum_set()
            if S is None:
                raise ValueError("Load a folder of spectra first (stage 1).")
            ks = sorted(i.row() for i in self.spectra.selectedIndexes())
            if not ks:
                raise ValueError("Choose at least one spectrum.")
            a, b = self.lo.value(), self.hi.value()
            if b <= a:
                a, b = -math.inf, math.inf
            cv = self.color_by.currentData() or ""
            d = V.find(cv, self.s.custom_vars) if cv else None
            unit = d["Unit"] if d else ""
            T = []
            for k in ks:
                s = S.get(k)
                m = (s.x >= a) & (s.x <= b)
                y = figures.normalize_trace(s.x[m], s.y[m], self.norm.currentData())
                v, nm = math.nan, s.name
                if cv:
                    v = float(S.meta[cv].iloc[k])
                    if math.isfinite(v):
                        nm = ("%g %s" % (v, unit)).strip()
                T.append(dict(x=s.x[m], y=y, name=nm, value=v))
            if cv:
                o = np.argsort([t["value"] for t in T], kind="stable")
                T = [T[i] for i in o]
            auto["XLabel"] = "Raman shift (cm^{-1})"
            auto["YLabel"] = ("Intensity (arb. units)" if self.norm.currentData() == "none"
                              else "Normalised intensity")
            if self.norm.currentData() == "none" and S.get(0).y_unit == "chi":
                auto["YLabel"] = "\\chi'' (arb. units)"
            if cv:
                auto["Colorbar"] = V.label(cv, self.s.custom_vars)
            if self.layout_.currentData() == "heatmap":
                auto["YLabel"] = auto["Colorbar"] or "Spectrum"
                auto["Colorbar"] = "Intensity"
            self._fill_names([t["name"] for t in T])
            return T, auto
        if kind == "peaks":
            K = self.s.tracks
            if K is None:
                raise ValueError("No peak parameters yet: Save as final in stage 3.")
            terms = [it.data(Qt.UserRole) for it in self.peak_list.selectedItems()]
            if not terms:
                raise ValueError("Choose at least one peak.")
            qty = self.qty.currentData() or "Centre"
            ref = self.rel.currentData() or "none"
            base = "Height" if qty == "RelIntensity" else qty
            if qty == "RelIntensity":
                ref = "strongest"
            y_all, e_all = peaks.relative_to(K.data, base, ref)
            xv = self.against.currentData() or "Index"
            x_all = K.data[xv].to_numpy(float) if xv in K.data.columns else K.data["Index"].to_numpy(float)
            P = []
            for t in terms:
                r = (K.data["Term"].astype(str).to_numpy() == t) & ~K.excluded
                x, y, e = x_all[r], y_all[r], e_all[r]
                ok = np.isfinite(x) & np.isfinite(y)
                x, y, e = x[ok], y[ok], e[ok]
                o = np.argsort(x, kind="stable")
                P.append(dict(x=x[o], y=y[o], e=e[o], name=self.s.peak_name(t)))
            auto["XLabel"] = V.label(xv, self.s.custom_vars)
            unit = {"Centre": "cm^{-1}", "FWHM": "cm^{-1}"}.get(qty, "")
            yl = {"Centre": "Raman shift", "RelIntensity": "Relative intensity"}.get(qty, qty)
            if ref == "strongest" and qty != "RelIntensity":
                yl += " ÷ strongest peak"
            elif ref not in ("none", "strongest"):
                yl += " ÷ " + self.s.peak_name(ref)
            elif unit:
                yl += f" ({unit})"
            auto["YLabel"] = yl
            self._fill_names([p["name"] for p in P])
            return P, auto
        if kind == "fit":
            R = self.chosen_fit()
            if R is None:
                raise ValueError("Nothing has been fitted yet (stage 3).")
            auto["XLabel"] = "Raman shift (cm^{-1})"
            auto["YLabel"] = "Intensity (arb. units)"
            auto["Title"] = R.name.replace("_", "\\_")
            auto["termNames"] = [self.s.peak_name(t) for t in R.model.labels]
            self._fill_names(auto["termNames"] + ["data", "fit"])
            return R, auto
        if kind == "physics":
            ph = self.app.stages["physics"]
            ax = getattr(ph, "mpl_axes", None)
            if ax is None:
                ax = self._physics_axes()
            if ax is None or not ax.get_lines():
                raise ValueError("That plot is empty: draw it in its own stage first.")
            auto["XLabel"] = ax.get_xlabel()
            auto["YLabel"] = ax.get_ylabel()
            return ax, auto
        if kind == "script":
            return dict(Code=self.code.toPlainText(), Vars=self.script_variables()), auto
        if kind == "combine":
            return self.combine_parts(), auto
        raise ValueError(kind)

    def _physics_axes(self):
        """The physics fit, drawn into matplotlib axes, for copying."""
        R = self.s.physics
        if R is None:
            return None
        from matplotlib.figure import Figure
        f = Figure()
        ax = f.add_subplot(111)
        ax.plot(R.x, R.y, "o", label="data")
        xi = np.linspace(float(np.min(R.x)), float(np.max(R.x)), 400)
        ax.plot(xi, R.eval(xi), "-", label="fit")
        ax.set_xlabel(R.x_name)
        ax.set_ylabel(R.y_name)
        self.s.physics_axes = ax
        return ax

    def chosen_fit(self):
        v = self.fit_pick.currentData() or "last"
        if v == "last":
            return self.s.fit_result
        F = self.s.final_fits if v.startswith("final") else self.s.fits
        k = int(v.split(":")[1])
        return F.results[k] if F is not None and k < F.n_spectra else None

    def script_variables(self) -> dict:
        s = self.s
        return dict(S=s.working or s.raw, Raw=s.raw, K=s.tracks, F=s.final_fits or s.fits,
                    R=s.fit_result, P=s.physics, T=s.tracks.data if s.tracks is not None else None)

    def _fill_names(self, names) -> None:
        """The rename table: one row per trace, keeping what was typed for a
        name that is still there (fillNames)."""
        old = {}
        if not self.names.df.empty:
            old = dict(zip(self.names.df["Name"], self.names.df["Shown as"]))
        if list(self.names.df.get("Name", [])) == list(names):
            return
        self.names.set_frame(pd.DataFrame({"Name": names, "Shown as": [old.get(n, "") for n in names]}),
                             editable=["Shown as"])

    # =====================================================================================
    def draw(self):
        if not self.built:
            return None
        try:
            spec = self.figure_spec()
            out = figures.studio(spec, self.canvas.figure)
        except Exception as e:  # noqa: BLE001
            self.canvas.figure.clf()
            self.canvas.draw_idle()
            self.message.setText(str(e))
            return None
        self.canvas.figure.rs_on_label_moved = self.label_moved
        if spec.get("kind") != "combine":           # its insets sit where the panels were laid out
            try:
                self.canvas.figure.tight_layout()
            except Exception:  # noqa: BLE001
                pass
        self.canvas.draw_idle()
        self.s.fig_data = out["data"]
        self._last_out = out
        self.s.say("Figure drawn")
        self.problems.setText("\n".join(out.get("problems", [])))
        self.message.setText("")
        return out

    def label_moved(self, tag: str, pos) -> None:
        """Remember where a label or legend was dragged (None after a
        double-click: forget it, so it is drawn in its own place). A text box
        (rs:note<k>) moves itself; double-clicked, it goes (labelMoved)."""
        if tag.startswith("rs:note"):
            try:
                k = int(tag[7:]) - 1
            except ValueError:
                return
            if not 0 <= k < len(self.notes):
                return
            if pos is None:
                del self.notes[k]
                self.draw()
                self.s.say("Text box removed.")
            else:
                self.notes[k]["pos"] = list(pos[:2])
            return
        self.moved = [m for m in self.moved if m["tag"] != tag]
        if pos is not None:
            self.moved.append(dict(tag=tag, pos=list(pos)))
            self.s.say("Moved. Double-click it to put it back; the export keeps it where it is.")
        else:
            self.s.say("Put back where it is drawn.")

    def add_note(self, txt: str = None, framed: bool = False, angle: float = 0.0) -> None:
        """Text on the figure: asked for, placed near the top middle of the
        plot, then dragged where it belongs. Plain text unless FRAMED (a box
        around it) (addNote)."""
        if txt is None:
            self.ask_text()                  # Add in it places the note
            return
        if not str(txt).strip():
            return
        ax = self.main_axes()
        pos = [0.5, 0.9]
        if ax is not None:
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            pos = [(x0 + x1) / 2, y0 + 0.88 * (y1 - y0)]
        self.notes.append(dict(text=str(txt), pos=pos, box=bool(framed), angle=float(angle)))
        self.draw()
        self.s.say("Text added. Drag it where it goes; right-click it to turn, edit or remove it.")

    def main_axes(self):
        """The axes notes and shapes are drawn on: the main plot."""
        axs = [a for a in self.canvas.figure.axes if a.get_label() != "<colorbar>"]
        return axs[0] if axs else None

    def ask_text(self, k: int = -1):
        """A small window asking for the text of a note, whether it is framed,
        and its angle; Add puts it on the figure. With K, text box K is
        edited instead (askText)."""
        from PySide6.QtWidgets import QDialog, QLineEdit
        editing = 0 <= k < len(self.notes)
        d = QDialog(self.window())
        d.setWindowTitle("Text box")
        d.setModal(True)
        v = W.vbox(d, margins=(12, 12, 12, 10), spacing=10)
        e = QLineEdit()
        e.setPlaceholderText("Text (TeX: x_c, \\omega_0, ^{\\circ}C ...)")
        e.setFixedHeight(30)
        v.addWidget(e)
        row = QWidget()
        h = W.hbox(row, spacing=8)
        framed = W.check("Box around it", False,
                         tip="A white box with a thin frame behind the text; off: the text alone")
        h.addWidget(framed)
        lb = W.label("Angle")
        lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h.addWidget(lb, 1)
        ang = W.spin(0, -180, 180, step=15, tip="Degrees, anticlockwise: 90 runs it up the side, 0 is upright")
        ang.setSuffix("°")
        ang.setFixedWidth(64)
        h.addWidget(ang)
        ok = W.button("Apply" if editing else "Add", d.accept, primary=True)
        ok.setFixedWidth(80)
        h.addWidget(ok)
        cancel = W.button("Cancel", d.reject)
        cancel.setFixedWidth(80)
        h.addWidget(cancel)
        row.setFixedHeight(32)
        v.addWidget(row)
        if editing:
            n = self.notes[k]
            e.setText(str(n["text"]))
            framed.setChecked(bool(n.get("box", False)))
            ang.setValue(float(n.get("angle", 0) or 0))
        d.resize(460, 124)
        e.setFocus()
        self.text_dialog = d
        if not self.app.interactive:
            return d
        if not d.exec():
            return d
        txt = e.text().strip()
        if not txt:
            return d
        if editing:
            self.notes[k].update(text=txt, box=framed.isChecked(), angle=float(ang.value()))
            self.draw()
        else:
            self.add_note(txt, framed.isChecked(), float(ang.value()))
        return d

    def set_note(self, k: int, field: str, v) -> None:
        """One property of text box K (angle, box, text), redrawn."""
        if not 0 <= k < len(self.notes):
            return
        self.notes[k][field] = v
        self.draw()

    def turn_note(self, k: int, by: float) -> None:
        a = (float(self.notes[k].get("angle", 0) or 0) + by + 180) % 360 - 180
        self.set_note(k, "angle", a)
        self.s.say("Text turned to %g°.", a)

    def ask_note_angle(self, k: int) -> None:
        """Any angle for text box K, in degrees."""
        from PySide6.QtWidgets import QInputDialog
        v, ok = QInputDialog.getDouble(self, "Rotate text", "Angle, degrees anticlockwise (0 = upright):",
                                       float(self.notes[k].get("angle", 0) or 0), -1e6, 1e6, 3)
        if ok and math.isfinite(v):
            self.set_note(k, "angle", (v + 180) % 360 - 180)

    def note_menu(self, k: int):
        """Turn it, edit it, frame it, remove it (noteMenus)."""
        from PySide6.QtWidgets import QMenu
        m = QMenu(self)
        m.addAction("Rotate 90° anticlockwise", lambda: self.turn_note(k, 90))
        m.addAction("Rotate 90° clockwise", lambda: self.turn_note(k, -90))
        m.addAction("Angle...", lambda: self.ask_note_angle(k))
        m.addAction("Upright", lambda: self.set_note(k, "angle", 0.0))
        m.addSeparator()
        m.addAction("Edit text...", lambda: self.ask_text(k))
        a = m.addAction("Box around it")
        a.setCheckable(True)
        boxed = bool(self.notes[k].get("box", False))
        a.setChecked(boxed)
        a.triggered.connect(lambda *_: self.set_note(k, "box", not boxed))
        m.addSeparator()
        m.addAction("Remove", lambda: self.label_moved(f"rs:note{k + 1}", None))
        return m

    # ---- shapes: arrows, lines, rectangles, ellipses ------------------------------------------
    def on_shape_pick(self) -> None:
        t = self.shape_button.currentData() or ""
        self.shape_button.blockSignals(True)
        self.shape_button.setCurrentIndex(0)
        self.shape_button.blockSignals(False)
        if t:
            self.add_shape(t)

    def add_shape(self, typ: str) -> None:
        """A shape of TYP in the middle of the plot, an arrow pointing down at
        it from a little above, then dragged where it belongs (addShape)."""
        ax = self.main_axes()
        if ax is None:
            self.s.say("Draw a figure first.")
            return
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        dx, dy = x1 - x0, y1 - y0
        x = (x0 + x1) / 2
        if typ == "arrow":
            p = [x, y0 + 0.85 * dy, x, y0 + 0.60 * dy]
        elif typ == "doublearrow":
            p = [x0 + 0.35 * dx, y0 + 0.7 * dy, x0 + 0.65 * dx, y0 + 0.7 * dy]
        elif typ == "line":
            p = [x0 + 0.35 * dx, y0 + 0.5 * dy, x0 + 0.65 * dx, y0 + 0.5 * dy]
        else:
            p = [x0 + 0.40 * dx, y0 + 0.40 * dy, x0 + 0.60 * dx, y0 + 0.65 * dy]
        self.shapes.append(dict(type=typ, x1=p[0], y1=p[1], x2=p[2], y2=p[3], color=None, width=None,
                                style="-", fill=None))
        self.draw()
        self.s.say("Drag its ends (or corners) where they go, the middle to move it; right-click it for "
                   "colour, fill, thickness, or to remove it.")

    def shape_width(self, k: int) -> float:
        w = self.line_w.value()
        if 0 <= k < len(self.shapes) and self.shapes[k].get("width"):
            w = self.shapes[k]["width"]
        return w

    def set_shape(self, k: int, field: str, v) -> None:
        if not 0 <= k < len(self.shapes):
            return
        self.shapes[k][field] = v
        self.draw()

    def shape_colour(self, k: int, field: str) -> None:
        c0 = self.shapes[k].get(field) or self.font_color.rgb
        from PySide6.QtGui import QColor
        c = QColorDialog.getColor(QColor.fromRgbF(*c0[:3]), self, "Colour")
        if c.isValid():
            self.set_shape(k, field, (c.redF(), c.greenF(), c.blueF()))

    def flip_shape(self, k: int) -> None:
        S = self.shapes[k]
        S["x1"], S["y1"], S["x2"], S["y2"] = S["x2"], S["y2"], S["x1"], S["y1"]
        self.draw()

    def remove_shape(self, k: int) -> None:
        if not 0 <= k < len(self.shapes):
            return
        del self.shapes[k]
        self.draw()
        self.s.say("Removed.")

    def shape_menu(self, k: int):
        """Colour, fill, thickness, line, point the other way, remove (shapeItemMenu)."""
        from PySide6.QtWidgets import QMenu
        m = QMenu(self)
        S = self.shapes[k]
        m.addAction("Colour...", lambda: self.shape_colour(k, "color"))
        if S["type"] in ("rectangle", "ellipse"):
            fl = m.addMenu("Fill")
            a = fl.addAction("None", lambda: self.set_shape(k, "fill", None))
            a.setCheckable(True)
            a.setChecked(S.get("fill") is None)
            a = fl.addAction("A colour (see-through)...", lambda: self.shape_colour(k, "fill"))
            a.setCheckable(True)
            a.setChecked(S.get("fill") is not None)
        th = m.addMenu("Thickness")
        for w in (0.5, 1, 1.5, 2, 3, 4):
            a = th.addAction(f"{w:g} pt", lambda w=w: self.set_shape(k, "width", w))
            a.setCheckable(True)
            a.setChecked(self.shape_width(k) == w)
        ln = m.addMenu("Line")
        cur = S.get("style") or "-"
        for sty, word in (("-", "Solid"), ("--", "Dashed"), (":", "Dotted")):
            a = ln.addAction(word, lambda sty=sty: self.set_shape(k, "style", sty))
            a.setCheckable(True)
            a.setChecked(cur == sty)
        if S["type"] == "arrow":
            m.addAction("Point the other way", lambda: self.flip_shape(k))
        m.addSeparator()
        m.addAction("Remove", lambda: self.remove_shape(k))
        return m

    def _hit(self, event, prefix: str):
        """The text box or shape (1-based number) under a press, or 0."""
        for ax in self.canvas.figure.axes:
            arts = list(ax.texts) if prefix == "rs:note" else list(ax.patches) + list(ax.lines)
            for a in reversed(arts):
                g = str(a.get_gid() or "")
                if g.startswith(prefix) and a.contains(event)[0]:
                    try:
                        return int(g[len(prefix):]), ax
                    except ValueError:
                        continue
        return 0, None

    def on_canvas_press(self, event) -> None:
        """The right button: a text box's or a shape's own menu. The left on a
        shape: the end (corner) nearer the press follows the mouse, or,
        pressed away from both, all of it (beginShapeDrag)."""
        from PySide6.QtGui import QCursor
        if event.button == 3:
            k, _ = self._hit(event, "rs:note")
            if 0 < k <= len(self.notes):
                self.note_menu(k - 1).exec(QCursor.pos())
                return
            k, _ = self._hit(event, "rs:shape")
            if 0 < k <= len(self.shapes):
                self.shape_menu(k - 1).exec(QCursor.pos())
            return
        if event.button != 1 or event.dblclick:
            return
        k, ax = self._hit(event, "rs:shape")
        if not 0 < k <= len(self.shapes) or event.xdata is None:
            return
        S = dict(self.shapes[k - 1])
        cp = (event.xdata, event.ydata)
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        nx, ny = (x1 - x0) or 1, (y1 - y0) or 1
        d1 = math.hypot((cp[0] - S["x1"]) / nx, (cp[1] - S["y1"]) / ny)
        d2 = math.hypot((cp[0] - S["x2"]) / nx, (cp[1] - S["y2"]) / ny)
        part = "middle"
        if min(d1, d2) < 0.03:
            part = "second" if d2 <= d1 else "first"
        self.shape_drag = dict(k=k, ax=ax, part=part, cp=cp, S=S)

    def on_canvas_move(self, event) -> None:
        d = self.shape_drag
        if d is None or event.inaxes is not d["ax"] or event.xdata is None:
            return
        S = dict(d["S"])
        dx, dy = event.xdata - d["cp"][0], event.ydata - d["cp"][1]
        if d["part"] in ("second", "middle"):
            S["x2"] += dx
            S["y2"] += dy
        if d["part"] in ("first", "middle"):
            S["x1"] += dx
            S["y1"] += dy
        self.shapes[d["k"] - 1] = S
        # redrawn in place: just this shape, not the figure
        ax = d["ax"]
        for a in list(ax.patches) + list(ax.lines):
            if a.get_gid() == f"rs:shape{d['k']}":
                a.remove()
        xl, yl = ax.get_xlim(), ax.get_ylim()
        figures.draw_shape(ax, S, d["k"], self.font_color.rgb, self.line_w.value())
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        self.canvas.draw_idle()

    def on_canvas_release(self, event) -> None:
        d, self.shape_drag = self.shape_drag, None
        if d is not None:
            self.draw()

    def clear_notes(self) -> None:
        self.notes, self.moved = [], []
        self.draw()

    def add_extra(self, part: str = "axes", prop: str = "", value: str = "") -> None:
        D = self.extra.df
        D = pd.concat([D, pd.DataFrame([[part, prop, value]], columns=D.columns)], ignore_index=True)
        self.extra.set_frame(D, editable=list(D.columns))
        self.changed()

    def remove_extra(self) -> None:
        rows = sorted({i.row() for i in self.extra.selectedIndexes()})
        if not rows:
            return
        D = self.extra.df.drop(index=rows).reset_index(drop=True)
        self.extra.set_frame(D, editable=list(D.columns))
        self.changed()

    def clear_extra(self) -> None:
        self.extra.set_frame(self.extra.df.iloc[0:0], editable=list(self.extra.df.columns))
        self.changed()

    def list_properties(self) -> None:
        """What the chosen part of the preview can be set to (listProperties)."""
        from ramansuite.figures.studio import _parts_of
        self.prop_list.clear()
        try:
            out = getattr(self, "_last_out", None) or dict(axes=list(self.canvas.figure.axes))
            hs = _parts_of(self.part.currentText(), self.canvas.figure, out)
        except Exception:  # noqa: BLE001
            hs = []
        if not hs:
            it = QListWidgetItem("(none on the preview: draw first)")
            it.setData(Qt.UserRole, "")
            self.prop_list.addItem(it)
            return
        h = hs[0]
        for name in sorted(h.properties()):
            if not hasattr(h, "set_" + name) or name in ("figure", "transform", "children", "clip_path"):
                continue
            v = h.properties()[name]
            if callable(v) or hasattr(v, "get_children"):
                continue
            it = QListWidgetItem("%-22s %s" % (name, _short(v)))
            it.setData(Qt.UserRole, name)
            self.prop_list.addItem(it)

    def pick_property(self, it) -> None:
        p = it.data(Qt.UserRole)
        if p:
            self.add_extra(self.part.currentText(), p, it.text()[len(p):].strip())

    def copy_figure(self) -> None:
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setPixmap(self.canvas.grab())
        self.s.say("Figure copied.")

    # =====================================================================================
    #  Export
    # =====================================================================================
    def section(self) -> str:
        k = self.kind.currentData()
        return "figures.raw" if k in ("spectra", "script") else "figures.fit" if k == "fit" \
            else "figures.physics"

    def default_name(self) -> str:
        k = self.kind.currentData()
        if k == "spectra":
            return "spectra_" + self.layout_.currentData()
        if k == "peaks":
            return "peaks_" + (self.qty.currentData() or "")
        if k == "fit":
            R = self.chosen_fit()
            return "fit_" + (R.name if R is not None else "")
        if k == "physics":
            return (self.copy_from.currentData() or "physics") + "_plot"
        if k == "combine":
            return "combined"
        return "figure"

    def notes_text(self) -> str:
        lines = [f"plot: {self.kind.currentData()}, {self.layout_.currentData()}"]
        if self.kind.currentData() == "spectra":
            S = self.spectrum_set()
            if S is not None:
                lines.append("data: %s, %d of %d spectra, %g to %g cm-1" % (
                    self.source.currentText(), len(self.spectra.selectedIndexes()), S.n_spectra,
                    self.lo.value(), self.hi.value()))
                if S.history:
                    lines.append("corrections: " + " -> ".join(h["op"] for h in S.history))
        elif self.kind.currentData() == "script":
            lines += ["script:", self.code.toPlainText()]
        if self.s.physics is not None:
            lines.append("physics: " + self.s.physics.name)
        return "\n".join(lines)

    def export(self, elsewhere: bool = False, name: str = ""):
        fmts = [f.lower() for f, c in self.fmts.items() if c.isChecked()]
        if not fmts:
            self.alert("Tick at least one format in the Export tab.", "No format")
            return None
        name = name or self.name.text().strip() or self.default_name()
        name = re.sub(r'[<>:"/\\|?*]', "_", name).strip() or "figure"
        P = self.s.project
        if elsewhere or P is None:
            f, _ = QFileDialog.getSaveFileName(self, "Save the figure as", name + ".png", "Image (*.png)")
            if not f:
                return None
            name = Path(f).stem
            folder = Path(f).parent / name
        else:
            folder = P.folder(self.section()) / name
            if folder.is_dir():
                i = 2
                while (folder.parent / f"{name}_{i}").is_dir():
                    i += 1
                if self.app.interactive:
                    from PySide6.QtWidgets import QMessageBox
                    a = QMessageBox.question(self, "Figure exists",
                                             f"A figure called '{name}' is already saved. Replace it?",
                                             QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
                    if a == QMessageBox.Cancel:
                        return None
                    if a == QMessageBox.No:
                        name = f"{name}_{i}"
                        folder = folder.parent / name
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=(self.wcm.value() / 2.54, self.hcm.value() / 2.54), facecolor="w")
        FigureCanvasAgg(fig)
        try:
            out = figures.studio(self.figure_spec(), fig)
            files = figures.export(fig, folder / name, data=out["data"], formats=fmts,
                                   resolution=self.dpi.currentData(),
                                   size=(self.wcm.value() / 2.54, self.hcm.value() / 2.54),
                                   notes=self.notes_text())
            cap = " ".join(self.caption.toPlainText().split())
            if cap:
                (folder / f"{name}_caption.txt").write_text(cap, encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Export failed")
            return None
        where = str(folder)
        if P is not None and str(folder).startswith(str(P.root)):
            where = str(folder.relative_to(P.root))
        self.where.setText(f"Saved: {where}  ({len(files)} files)")
        self.name.clear()
        self.fill_saved()
        self.s.wrote(folder, "Figure '%s' saved in %s", name, where)
        return folder / name

    def fill_saved(self) -> None:
        """The figures saved in this project, newest first (fillSaved)."""
        P = self.s.project
        if not self.where.text().startswith("Saved:"):
            if P is None:
                self.where.setText("No project open: Save asks where.")
            else:
                sec = P.folder(self.section(), create=False)
                try:
                    rel = str(Path(sec).relative_to(P.root))
                except ValueError:
                    rel = str(sec)
                self.where.setText(f"Saves into: {rel}{os.sep}<name>{os.sep}")
        self.saved.clear()
        if P is None:
            it = QListWidgetItem("(no project open: figures are saved where you choose)")
            it.setData(Qt.UserRole, "")
            self.saved.addItem(it)
            return
        T = figures.saved(P.folder("figures", create=False))
        if len(T) == 0:
            it = QListWidgetItem("(none yet)")
            it.setData(Qt.UserRole, "")
            self.saved.addItem(it)
            return
        for _, r in T.iterrows():
            # MATLAB's "d MMM HH:mm": the day without a leading zero
            m = r["Modified"]
            it = QListWidgetItem(f"{r['Name']} · {r['Section']}   {m.day} {m:%b %H:%M}")
            it.setData(Qt.UserRole, r["Folder"])
            self.saved.addItem(it)

    def send_to_report(self) -> None:
        it = self.saved.currentItem()
        if it is None or not it.data(Qt.UserRole):
            self.alert("Select a saved figure first.", "No figure")
            return
        rep = self.app.stages["report"]
        rep.ensure_built()
        rep.add_saved_figure(it.data(Qt.UserRole))
        self.s.say("Added to the report. Stage 7 shows it at the end.")


def _short(v) -> str:
    """A property's value, short (shortValue)."""
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, (bool, int, float)):
        return mlab_g(v)
    if isinstance(v, tuple) and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v):
        return "(" + ", ".join(mlab_g(x) for x in v) + ")"
    t = type(v).__name__
    return f"<{t}>"


def mlab_g(x) -> str:
    return "%g" % x if isinstance(x, float) else str(x)


def _num(t: str) -> float:
    try:
        return float(t)
    except ValueError:
        return math.nan
