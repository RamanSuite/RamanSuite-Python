"""Model the background on its own, then hand it to the fit (BackgroundWindow.m).

The spectrum on screen in the Fit stage, over its fit range. What the
background model is fitted to is chosen under "Fit to":

  the data, with the peaks masked   the peaks are found and left out, with a
                                    few FWHM around each and any ranges typed
                                    under "Also leave out";
  a curve through points I place    press Place points and click where the
                                    background is: the model is fitted to a
                                    smooth curve through those points;
  the data under a curve I place    the same points draw a line, and the data
                                    at or below it are background.

Build a background from any of the background and continuum components (several
at once, if it takes more than one; a sloppy Gaussian asks where its Gaussians
sit, as in the Fit stage), fit it, look at what is left over, or press
Compare to have every background model tried and ranked by AIC. Send to fit
replaces the background terms of the main model with these, with their fitted
values and bounds as starting point; tick "hold it fixed" to keep them there in
the main fit.

Three columns of cards: what counts as background and the model built of it;
the plot, its residual and how well it does; the model's parameters, each on a
card of its own. Undo and redo are the app's one history.
"""

from __future__ import annotations

import math
import re
import time

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QGridLayout, QHeaderView, QLabel,
                               QProgressDialog, QPushButton, QWidget)
from scipy.interpolate import PchipInterpolator

from ramansuite.fit import (FitCancelled, Model, Monitor, auto_bounds, detect_peaks, fit_spectrum,
                            seed_shape)
from ramansuite.model import library
from ramansuite.spectrum import Spectrum

from . import theme
from . import widgets as W

LINES = [(0.000, 0.447, 0.741), (0.850, 0.325, 0.098), (0.929, 0.694, 0.125), (0.494, 0.184, 0.556),
         (0.466, 0.674, 0.188), (0.301, 0.745, 0.933), (0.635, 0.078, 0.184)]
MODES = (("the data, with the peaks masked", "mask"),
         ("a curve through points I place", "curve"),
         ("the data under a curve I place", "under"))
RULES = (("each term ≥ 0", "pos"), ("0 ≤ background ≤ data, each term ≥ 0", "le0"), ("free", "free"))


def _rgb(c, a: float = 1.0):
    return tuple(int(round(255 * v)) for v in c) + ((int(round(255 * a)),) if a < 1 else ())


def _sig(v: float, n: int) -> float:
    return float(f"{v:.{n}g}") if np.isfinite(v) else math.nan


# The built-in components' functions as builtinComponents.m writes them, each
# p(k) by its parameter's name: what Formula.of reads off the function handle.
BUILTIN_FORMULAS = {
    "gaussian": "A .* exp(-4*log(2) .* ((x - xc)./w).^2)",
    "lorentzian": "A ./ (1 + 4*((x - xc)./w).^2)",
    "voigt": "voigtArea(p, x)",
    "pseudoVoigt": "A .* ( eta./(1 + 4*((x-xc)./w).^2) + (1-eta).*exp(-4*log(2).*((x-xc)./w).^2) )",
    "fano": "A .* (q + 2*(x-xc)./w).^2 ./ (q.^2 .* (1 + (2*(x-xc)./w).^2))",
    "dho": "A .* Gamma .* w0.^2 .* x ./ ((x.^2 - w0.^2).^2 + (Gamma.*x).^2)",
    "breitWigner": "A .* (1 + (x-xc)./(q.*w/2)).^2 ./ (1 + ((x-xc)./(w/2)).^2)",
    "constant": "c0 .* ones(size(x))",
    "linear": "a0 + a1.*x",
    "quadratic": "a0 + a1.*x + a2.*x.^2",
    "cubic": "a0 + a1.*x + a2.*x.^2 + a3.*x.^3",
    "qepDrude": "(A .* Gamma .* x) ./ (x.^2 + Gamma.^2)",
    "mfl": "A .* tanh(1.4388 .* x ./ (2 .* T))",
    "memoryFunction": "A .* x .* G ./ (x.^2 .* (1 + lambda).^2 + G.^2)",
    "expTail": "A .* exp(-x ./ tau) + c0",
    "powerLaw": "A .* (x + x0).^(-alpha) + c0",
    "constPower": "c0 + A .* x.^n",
    "boseTail": "A .* x ./ (1 - exp(-x ./ xT))",
    "sloppyGauss": "A .* exp(-4*log(2) .* ((x - xc)./w).^2)",
    "logisticPlateau": "A .* ( 1./(1 + exp(-(x - x1)./max(eps,w1))) - 1./(1 + exp(-(x - x2)./max(eps,w2))) )",
    "sigmoidEdge": "A ./ (1 + exp((x - x0)./max(eps,w)))",
    "stretchedExp": "A .* exp(-(x ./ x0).^beta)",
    "gaussianHump": "A .* exp(-4*log(2) .* ((x - xc)./w).^2)",
}


def library_names() -> list[str]:
    """The background and continuum components, as the library lists them:
    by kind, then by name (raman.model.library)."""
    from ramansuite.model.library import get as get_component
    names = list(library(kind=("background", "continuum")))
    return sorted(names, key=lambda n: (get_component(n).kind, n))


def component_formula(comp, lhs: str = "B") -> str:
    """A component's formula as mathtext, read off its own expression, a
    formula of your own as typed, a built-in one as MATLAB writes it
    (Formula.of); "" when nothing can be made of it."""
    from .fit_dialogs import formula_tex
    expr = getattr(comp, "expression", "") or BUILTIN_FORMULAS.get(comp.name, "")
    if not expr:
        return ""
    return formula_tex(str(expr), list(comp.param_names), lhs)


class _PlotMouse(QObject):
    """The background plot's presses (onAxesClick): with Place points pressed,
    a press on a point drags it, a right-click removes it, elsewhere a click
    places one; otherwise a press on the background curve drags it into shape
    (with Shift, up and down as a whole)."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        win.plot.viewport().installEventFilter(self)

    def _view(self, ev):
        vb = self.win.plot.getPlotItem().getViewBox()
        sp = self.win.plot.mapToScene(ev.position().toPoint())
        return vb, vb.mapSceneToView(sp), sp

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802 (Qt's name)
        w = self.win
        et = ev.type()
        if et == QEvent.MouseButtonPress:
            if not w.x.size or w.plot.mode:
                return False
            vb, pt, sp = self._view(ev)
            if not vb.sceneBoundingRect().contains(sp):
                return False
            px, py = float(pt.x()), float(pt.y())
            right = ev.button() == Qt.RightButton
            if w.place.isChecked():
                i = w.anchor_at(px, py)
                if i >= 0 and right:
                    w.remove_anchor(i)
                elif i >= 0:
                    w.begin_anchor_drag(i)
                elif not right:
                    w.place_anchor(px, py)
                return True
            if right or ev.button() != Qt.LeftButton:
                return False
            if w.near_curve(px, py, sp):
                w.begin_shape_drag((px, py), bool(ev.modifiers() & Qt.ShiftModifier))
                return w.drag is not None
            return False
        if et == QEvent.MouseMove and w.drag is not None:
            _, pt, _ = self._view(ev)
            if w.drag["kind"] == "anchor":
                w.move_anchor((float(pt.x()), float(pt.y())))
            else:
                w.move_shape((float(pt.x()), float(pt.y())))
            return True
        if et == QEvent.MouseButtonRelease and w.drag is not None:
            w.end_drag()
            return True
        return False


class _FormulaLabel(QLabel):
    """The model's formula: typeset again when its width changes, so it wraps
    onto as many lines as it needs (a LaTeX uilabel with WordWrap on)."""

    def __init__(self, on_resize):
        super().__init__("")
        self.on_resize = on_resize
        self._w = 0

    def resizeEvent(self, ev):  # noqa: N802 (Qt's name)
        super().resizeEvent(ev)
        if abs(self.width() - self._w) > 8:
            self._w = self.width()
            self.on_resize()


class BackgroundWindow(QDialog):
    def __init__(self, stage):
        super().__init__(stage.app)
        self.stage = stage
        self.app = stage.app
        self.s = stage.s
        self.model: Model = Model(name="background")
        self.result = None
        self.x = np.zeros(0)
        self.y = np.zeros(0)
        self.use = np.zeros(0, bool)
        self.anchors = np.zeros((0, 2))
        self.name = ""
        self.note = ""
        self.compared: list = []
        self.drag = None                # a drag in progress: a point, or the curve
        self.sel_name = ""              # the parameter selected ("term.param")
        self.sel_term = ""              # its term (Delete removes it)
        self.slider_param = ""          # the parameter a card's slider moves
        self.sliding = False            # a slide in progress (one undo step)
        self.closed_ = False
        self.build()
        self.reload()

    # =====================================================================================
    def build(self) -> None:
        self.setWindowTitle("Background model")
        self.setStyleSheet(theme.stylesheet())
        scr = QApplication.primaryScreen()
        av = scr.availableGeometry() if scr is not None else None
        w, h = 1440, 880
        if av is not None:
            w, h = min(w, av.width() - 40), min(h, av.height() - 60)
        self.resize(w, h)
        g = QGridLayout(self)
        g.setContentsMargins(10, 10, 10, 10)
        g.setHorizontalSpacing(8)
        g.setColumnStretch(1, 1)

        # ---- left: what is background, the model, what to do with it ----
        left = QWidget()
        left.setFixedWidth(400)
        L = W.vbox(left, spacing=8)
        what = W.Card("What is background", undock=False)
        what.setFixedHeight(178)
        m = W.grid(what.body, margins=(10, 8, 10, 8), spacing=6)
        m.setColumnMinimumWidth(1, 70)
        m.setColumnStretch(3, 1)
        m.addWidget(W.label("Fit to"), 0, 0)
        self.mode_box = W.combo([t for t, _ in MODES], data=[d for _, d in MODES], fn=self.on_mode,
                                tip="What the background model is fitted to")
        m.addWidget(self.mode_box, 0, 1, 1, 3)
        m.addWidget(W.label("Threshold"), 1, 0)
        self.sigma = W.spin(3, 0.5, 100, step=0.5, decimals=2, fn=self.remask,
                            tip="A peak stands this many noise sigmas above its surroundings. Low "
                                "values find noise as peaks and mask almost everything.")
        self.sigma.setFixedWidth(70)
        m.addWidget(self.sigma, 1, 1)
        m.addWidget(W.label("Mask width"), 1, 2)
        self.width_ = W.spin(1.5, 0.25, 10, step=0.25, decimals=2, fn=self.remask,
                             tip="How far either side of each peak is left out, in FWHM")
        self.width_.setSuffix(" × FWHM")
        m.addWidget(self.width_, 1, 3)
        m.addWidget(W.label("Also leave out"), 2, 0)
        self.extra = W.line_edit(placeholder="e.g. 140-170, 610-700", fn=self.remask,
                                 tip="Ranges to mask as well, as from-to pairs separated by commas")
        m.addWidget(self.extra, 2, 1, 1, 3)
        self.place = QPushButton("Place points")
        self.place.setCheckable(True)
        self.place.setToolTip("While pressed, a click on the plot places a point where the background "
                              "is; drag a point to move it, right-click it to remove it")
        self.place.toggled.connect(lambda *_: self.on_place())
        m.addWidget(self.place, 3, 0, 1, 2)
        m.addWidget(W.button("Clear points", self.clear_anchors), 3, 2)
        self.n_points = W.label("no points placed", muted=True)
        m.addWidget(self.n_points, 3, 3)
        L.addWidget(what)

        # The model: the shapes to add it from, its formula, its terms, what
        # it may do, how it stands.
        mc = W.Card("Background model", undock=False)
        mg = W.vbox(mc.body, margins=(10, 8, 10, 8), spacing=6)
        names = library_names()
        # the library exactly as tall as its tiles (three to a row, 68 px a
        # row; past five rows it scrolls)
        self.library = W.ModelLibrary(names=names, x=(0, 1000), on_pick=self.add_from_library)
        lib_h = min(math.ceil(len(names) / 3), 5) * 68 + 4
        lib = W.scroller(self.library)
        lib.setFixedHeight(lib_h)
        mg.addWidget(lib)
        self.formula = _FormulaLabel(self.draw_formula)
        self.formula.setAlignment(Qt.AlignCenter)
        self.formula.setWordWrap(True)
        self.formula.setMinimumWidth(1)       # a long formula wraps; it never widens the window
        mg.addWidget(self.formula, 1)
        t = W.hbox(spacing=6)
        t.addWidget(W.label("Term"))
        self.terms = W.combo(["(none)"], tip="The terms of the model; Remove (or Delete) takes the one shown "
                                             "away")
        self.terms.currentIndexChanged.connect(lambda *_: self.on_term_pick(self.terms.currentText()))
        t.addWidget(self.terms, 1)
        t.addWidget(W.button("Remove", self.remove_term))
        mg.addLayout(t)
        c = W.hbox(spacing=6)
        c.addWidget(W.label("Condition"))
        self.rule = W.combo([t for t, _ in RULES], data=[d for _, d in RULES], fn=self.draw,
                            tip="What the background may do: every term positive; also never above the "
                                "data; or anything")
        W.set_combo(self.rule, "pos")
        c.addWidget(self.rule, 1)
        mg.addLayout(c)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("color: rgb(51, 77, 115);")
        mg.addWidget(self.summary)
        # kept out of sight, as the record scripts and tests read: the
        # component list and the plain table
        self.comp = W.combo(names, "linear" if "linear" in names else None)
        self.comp.hide()
        self.table = W.Table(editable=("Value", "Lower", "Upper", "Fix"), fit_rows=False)
        self.table.model_.edited.connect(self.on_edit)
        self.table.hide()
        mg.addWidget(self.comp)
        mg.addWidget(self.table)
        mc.add_tool("Fit background", self.fit_background, icon="run", primary=True,
                    tip="Fit this model to the background points")
        mc.add_tool("", self.reload, icon="reset",
                    tip="Reset\nStart again from the fit's own background terms")
        L.addWidget(mc, 1)

        # ---- every model, ranked (folded until wanted) ----
        self.compare_card = cc = W.Card("Compare models", undock=False)
        cg = W.vbox(cc.body, margins=(10, 8, 10, 8))
        self.cmp = W.Table(fit_rows=False)
        self.cmp.setToolTip("Click a row to load that model")
        self.cmp.setSelectionMode(QAbstractItemView.SingleSelection)
        self.cmp.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cmp.selectionModel().selectionChanged.connect(lambda *_: self.pick_compared())
        cg.addWidget(self.cmp)
        cc.add_tool("Compare", self.compare, icon="batch",
                    tip="Compare models\nFit every background and continuum component (alone, and with "
                        "a constant) to the same points, ranked by AIC")
        L.addWidget(cc)

        # ---- what to do with it: a bar of the cards' own look ----
        bar = W.Card("", fold=False, undock=False)
        bar.head.hide()
        bar.rule.hide()
        bar.setFixedHeight(46)
        s = W.hbox(bar.body, margins=(8, 6, 8, 6), spacing=10)
        close = W.button("Close", self.close)
        close.setFixedWidth(80)
        s.addWidget(close)
        s.addStretch(1)
        self.hold = W.check("hold it fixed", False,
                            tip="Send every background parameter fixed, so the main fit moves only the "
                                "peaks on top of it")
        s.addWidget(self.hold)
        b = W.button("Send to fit", self.send_to_fit, primary=True,
                     tip="Replace the background terms of the main model with these, values and bounds "
                         "included")
        b.setFixedWidth(110)
        s.addWidget(b)
        L.addWidget(bar)
        g.addWidget(left, 0, 0)

        # ---- middle: the spectrum, the points, the background; how it does ----
        pc = W.Card("Background fit")
        # undo and redo: one history for every window of the app
        pc.add_tool("↶", self.app.undo, tip="Undo the last change, here or in the fit (Ctrl+Z)")
        pc.add_tool("↷", self.app.redo, tip="Redo (Ctrl+Y)")
        R = W.vbox(pc.body, margins=(6, 4, 6, 6), spacing=4)
        self.plot = W.Plot(grid=True)
        self.resid = W.Plot(grid=True)
        self.resid.setFixedHeight(130)
        self.resid.setXLink(self.plot)
        self.diag = W.InfoPanel()
        self.diag.setFixedHeight(64)
        R.addWidget(self.plot, 1)
        R.addWidget(self.resid)
        R.addWidget(self.diag)
        self.mouse = _PlotMouse(self)
        g.addWidget(pc, 0, 1)

        # ---- right: each parameter on a card ----
        par = W.Card("Parameters", undock=False)
        par.setFixedWidth(260)
        pv = W.vbox(par.body, margins=(6, 6, 6, 6))
        self.tuner = W.ParamTuner(on_change=self.on_row_change, compact=True)
        pv.addWidget(self.tuner)
        g.addWidget(par, 0, 2)
        cc.fold(True)
        # Delete removes the selected term, Ctrl+Z / Ctrl+Y the one history
        from PySide6.QtGui import QKeySequence, QShortcut
        for key, fn in (("Delete", self.delete_selected), ("Ctrl+Z", self.app.undo),
                        ("Ctrl+Y", self.app.redo)):
            QShortcut(QKeySequence(key), self, activated=fn)

    def closeEvent(self, ev):  # noqa: N802 (Qt's name)
        self.closed_ = True
        super().closeEvent(ev)

    # =====================================================================================
    def add_from_library(self, name: str) -> None:
        """A tile of the library clicked: that component is added, seeded from
        the background points."""
        W.set_combo(self.comp, name)
        self.add_term()

    def on_term_pick(self, label: str) -> None:
        if label and label != "(none)":
            self.sel_term = label

    def reload(self) -> None:
        """The spectrum and fit range on screen in the Fit stage, and the
        background terms its model has now. Points placed by hand are kept
        while the spectrum is the same one."""
        s = self.stage.spectrum_now()
        if s is None:
            return
        self.x, self.y = (np.asarray(v, float) for v in self.stage.fit_data(s))
        if s.name != self.name:
            self.anchors = np.zeros((0, 2))
        if self.model.n_terms and self.name:
            self.remember("reset")
        self.name = s.name
        M = Model(name="background")
        for T in self.s.model.terms:
            if T.comp.kind == "peak":
                continue
            M = M.add(T.comp, label=T.label, p0=T.p0, lower=T.lower, upper=T.upper, fixed=T.fixed)
        if M.n_terms == 0:
            M = M.add("linear", seed_x=self.x, seed_y=self.y)
        self.model = M
        self.result = None
        self.setWindowTitle("Background model · " + self.name)
        if self.x.size:
            self.library.show_names(library_names(),
                                    (float(np.min(self.x)), float(np.max(self.x))))
        self.remask()

    #, which points are background ----------------------------------------------------------
    def mode(self) -> str:
        return self.mode_box.currentData() or "mask"

    def remask(self) -> None:
        """Which data points are fitted, as "Fit to" says: all but the peaks
        found (each with a window of Mask width x its FWHM) and the ranges
        typed in; or those at or under the curve through the points placed.
        With "a curve through points I place" no data point is fitted, the
        curve is."""
        x, y = self.x, self.y
        self.note = ""
        mode = self.mode()
        use = np.ones(x.size, bool)
        if mode == "mask" and x.size >= 7:
            try:
                P = detect_peaks(x, y, sigma=self.sigma.value(), shoulders=True)
                for pos, wd in zip(P["Position"], P["Width"]):
                    w = max(wd, 2 * float(np.median(np.diff(x))))
                    use[np.abs(x - pos) <= self.width_.value() * w] = False
            except Exception:  # noqa: BLE001
                pass
        for a, b in self.extra_ranges():
            use[(x >= a) & (x <= b)] = False
        if mode == "curve":
            use[:] = False
            if not self.anchors.size:
                self.note = "Press Place points and click where the background is."
        elif mode == "under":
            if not self.anchors.size:
                use[:] = False
                self.note = ("Press Place points and click along the background: the data at or "
                             "under that line are fitted.")
            else:
                c, inside = self.curve_at(x)
                with np.errstate(invalid="ignore"):
                    use = use & inside & (y <= c + 2 * self.noise())
        if mode == "mask" and np.count_nonzero(use) < max(5, x.size * 0.05):
            self.note = ("Almost everything is masked: raise the threshold, lower Mask width, or "
                         "place points by hand.")
        self.use = use
        self.result = None
        self.sigma.setEnabled(mode == "mask")
        self.width_.setEnabled(mode == "mask")
        self.refresh_table()
        self.draw()

    def on_mode(self) -> None:
        if self.mode() != "mask" and not self.anchors.size and not self.place.isChecked():
            self.place.setChecked(True)          # on_place remasks
            return
        self.remask()

    def extra_ranges(self) -> list[tuple[float, float]]:
        """ "140-170, 610-700" as (from, to) pairs."""
        out = []
        t = self.extra.text().strip()
        if not t:
            return out
        for part in re.split(r"[,;]", t):
            v = [float(m.group(0)) for m in re.finditer(r"-?\d+(\.\d+)?", part)]
            if len(v) >= 2 and all(math.isfinite(z) for z in v[:2]):
                out.append(tuple(sorted(v[:2])))
        return out

    def noise(self) -> float:
        """The point-to-point noise of the spectrum, robustly."""
        if self.y.size < 3:
            return 0.0
        d = np.diff(self.y)
        s = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2)
        return s if math.isfinite(s) else 0.0

    def targets(self):
        """What the background model is fitted to: the data points in use, or
        the curve through the points placed, sampled at the data's own x
        between the first point and the last."""
        if self.mode() == "curve":
            A = self.anchors
            if not A.size:
                return np.zeros(0), np.zeros(0)
            if A.shape[0] == 1:
                return self.x.copy(), np.full(self.x.size, A[0, 1])
            ys, inside = self.curve_at(self.x)
            xs, ys = self.x[inside], ys[inside]
            if xs.size < A.shape[0]:
                xs, ys = A[:, 0].copy(), A[:, 1].copy()
            return xs, ys
        return self.x[self.use], self.y[self.use]

    #, points placed by hand ----------------------------------------------------------------
    def curve_at(self, xq):
        """The smooth curve through the points placed (shape-preserving cubic),
        and which xq lie between the first point and the last. One point is a
        flat line through it."""
        xq = np.asarray(xq, float)
        A = self.anchors
        c = np.full(xq.size, math.nan)
        inside = np.zeros(xq.size, bool)
        if not A.size:
            return c, inside
        if A.shape[0] == 1:
            return np.full(xq.size, A[0, 1]), np.ones(xq.size, bool)
        inside = (xq >= A[0, 0]) & (xq <= A[-1, 0])
        c[inside] = PchipInterpolator(A[:, 0], A[:, 1])(xq[inside])
        return c, inside

    def on_place(self) -> None:
        on = self.place.isChecked()
        vb = self.plot.getPlotItem().getViewBox()
        vb.setMouseEnabled(not on, not on)
        self.plot.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        if on and self.mode() == "mask":
            self.mode_box.blockSignals(True)
            W.set_combo(self.mode_box, "curve")
            self.mode_box.blockSignals(False)
        self.remask()

    def anchor_at(self, px: float, py: float) -> int:
        """The point placed within about 1.5% of the axes of (px, py), or -1."""
        A = self.anchors
        if not A.size:
            return -1
        (x0, x1), (y0, y1) = self.plot.getPlotItem().getViewBox().viewRange()
        d = np.hypot((A[:, 0] - px) / (x1 - x0), (A[:, 1] - py) / (y1 - y0))
        i = int(np.argmin(d))
        return i if d[i] < 0.015 else -1

    def place_anchor(self, px: float, py: float) -> None:
        """Add a point at (px, py)."""
        if not self.x.size or px < np.min(self.x) or px > np.max(self.x):
            return
        self.remember("place a point")
        A = self.anchors
        if A.size:
            A = A[~(np.abs(A[:, 0] - px) < np.spacing(px) * 10)]
        A = np.vstack([A.reshape(-1, 2), [px, py]])
        self.anchors = A[np.argsort(A[:, 0], kind="stable")]
        if self.mode() == "mask":
            self.mode_box.blockSignals(True)
            W.set_combo(self.mode_box, "curve")
            self.mode_box.blockSignals(False)
        self.remask()

    def remove_anchor(self, i: int) -> None:
        """Take point I away (a right-click on it)."""
        if not 0 <= i < self.anchors.shape[0]:
            return
        self.remember("remove a point")
        self.anchors = np.delete(self.anchors, i, axis=0)
        self.remask()

    def begin_anchor_drag(self, i: int) -> None:
        """Move point I with the mouse until it comes up."""
        self.remember("move a point")
        self.drag = dict(kind="anchor", i=i)

    def move_anchor(self, cp) -> None:
        g = self.drag
        if g is None or g["kind"] != "anchor":
            return
        x = min(max(cp[0], float(np.min(self.x))), float(np.max(self.x)))
        A = self.anchors.copy()
        A[g["i"]] = (x, cp[1])
        o = np.argsort(A[:, 0], kind="stable")
        self.anchors = A[o]
        g["i"] = int(np.flatnonzero(o == g["i"])[0])
        self.draw()

    def clear_anchors(self) -> None:
        self.remember("clear the points")
        self.anchors = np.zeros((0, 2))
        self.remask()

    #, reshaping the background with the mouse -------------------------------------------
    def near_curve(self, px: float, py: float, scene_pt=None) -> bool:
        """Is (px, py) within about 25 pixels of the model?"""
        M = self.model
        if M.n_terms == 0:
            return False
        yc = float(M.eval(M.start(), np.array([px]))[0])
        vb = self.plot.getPlotItem().getViewBox()
        if scene_pt is not None:
            d = abs(vb.mapViewToScene(QPointF(px, yc)).y() - scene_pt.y())
        else:
            yr = vb.viewRange()[1]
            d = abs(yc - py) / ((yr[1] - yr[0]) / max(vb.height(), 1))
        return d <= 25

    def begin_shape_drag(self, p, whole: bool) -> None:
        """The model follows the grabbed point. WHOLE: only the parameter that
        lifts it as a whole (a constant, an offset) moves; otherwise the free
        parameters change as little as they can elsewhere while the curve
        passes through the pointer, grabbed near an end it bends there, in
        the middle it bows."""
        M = self.model
        free, P0, lo, hi = self.packed(M)
        if not free.any():
            return
        xf = np.linspace(float(np.min(self.x)), float(np.max(self.x)), 300)
        fi = np.flatnonzero(free)
        J = np.zeros((xf.size, fi.size))
        j0 = np.zeros(fi.size)
        f0 = M.eval(P0, xf)
        g0 = float(M.eval(P0, np.array([p[0]]))[0])
        for k, i in enumerate(fi):
            h = 1e-4 * max(abs(P0[i]), 1)
            q = P0.copy()
            q[i] += h
            J[:, k] = (M.eval(q, xf) - f0) / h
            j0[k] = (float(M.eval(q, np.array([p[0]]))[0]) - g0) / h
        v = None
        if whole:
            # the parameter whose effect is the same everywhere
            mean = J.mean(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                c = J.std(axis=0, ddof=0) / np.maximum(np.abs(mean), np.finfo(float).eps)
            c[np.abs(mean) < np.finfo(float).eps] = math.inf
            k = int(np.argmin(c))
            if c[k] < 1e-3:
                v = np.zeros(fi.size)
                v[k] = 1
        if v is None:
            Lw = 0.15 * (float(np.max(self.x)) - float(np.min(self.x)))
            wgt = 1 - np.exp(-((xf - p[0]) / Lw) ** 2)
            A = J.T @ (wgt[:, None] * J)
            A = A + 1e-9 * max(np.trace(A), np.finfo(float).eps) * np.eye(A.shape[0])
            v = np.linalg.solve(A, j0)
        jv = float(j0 @ v)
        if not abs(jv) > np.finfo(float).eps:
            return
        self.remember("reshape the background")
        self.drag = dict(kind="shape", y0=p[1], P0=P0, fi=fi, dir=v / jv, lo=lo, hi=hi)
        self.plot.setCursor(Qt.SizeAllCursor)

    def move_shape(self, cp) -> None:
        g = self.drag
        if g is None or g["kind"] != "shape":
            return
        P = g["P0"].copy()
        P[g["fi"]] = P[g["fi"]] + g["dir"] * (cp[1] - g["y0"])
        P = np.minimum(np.maximum(P, g["lo"]), g["hi"])
        M = self.model.set_values(P)
        if self.breaks_more(M):          # held to the condition
            return
        self.model = M
        self.result = None
        self.draw_quick()

    def end_drag(self) -> None:
        self.plot.setCursor(Qt.CrossCursor if self.place.isChecked() else Qt.ArrowCursor)
        g, self.drag = self.drag, None
        if g is None:
            return
        if g["kind"] == "anchor":
            self.remask()
        else:
            self.refresh_table()
            self.draw()

    @staticmethod
    def packed(M: Model):
        """The model's values, bounds and which are free, packed."""
        free = np.array([not T.fixed[j] and not T.tie[j] for T in M.terms for j in range(T.p0.size)], bool)
        return free, M.start().copy(), M.lower().copy(), M.upper().copy()

    #, the condition (each term >= 0; also under the data) -------------------------------
    def violation(self, M: Model = None):
        """How far model M is outside the condition chosen under Condition (0:
        inside it), and what it does wrong, in words."""
        M = self.model if M is None else M
        if M.n_terms == 0 or not self.x.size:
            return 0.0, ""
        rule = self.rule.currentData() or "pos"
        if rule == "free":
            return 0.0, ""
        v, msg = 0.0, ""
        p = M.start()
        Yt = M.eval_terms(p, self.x)
        if Yt.size:
            i = int(np.nanargmin(Yt))
            lowest = float(Yt.flat[i])
            if lowest < 0:
                v = -lowest
                r = np.unravel_index(i, Yt.shape)[0]
                msg = f"goes below zero ({lowest:.4g} at {self.x[r]:.4g})"
        if rule == "le0":
            xs, ys = self.targets()
            if xs.size:
                slack = 0.0 if self.mode() == "curve" else 2 * self.noise()
                d = M.eval(p, xs) - ys - slack
                j = int(np.argmax(d))
                if d[j] > 0:
                    v += float(d[j])
                    txt = f"rises above the data (by {d[j]:.4g} at {xs[j]:.4g})"
                    msg = f"{msg} and {txt}" if msg else txt
        return v, msg

    def breaks_more(self, M: Model) -> bool:
        """Would M be further outside the condition than the model now? (A
        change that brings it back is always allowed.)"""
        v1, _ = self.violation(M)
        if v1 <= 0:
            return False
        v0, _ = self.violation(self.model)
        return v1 > v0 * (1 + 1e-9) + np.finfo(float).eps

    #, a card's slider ----------------------------------------------------------------------
    def on_slide(self, v: float, final: bool) -> None:
        """A card's slider moved: the parameter takes the value and the curve
        follows; on release the cards catch up."""
        if not self.slider_param:
            return
        if not self.sliding:
            self.remember("slide " + self.slider_param)
            self.sliding = True
        try:
            M = self.model.set_param(self.slider_param, value=v)
        except Exception:  # noqa: BLE001
            return
        if not self.breaks_more(M):      # held to the condition
            self.model = M
            self.result = None
            if final:
                self.draw()
            else:
                self.draw_quick()
        if final:
            self.sliding = False
            self.refresh_table()

    #, undo, redo: the app's one history ---------------------------------------------------
    def remember(self, what: str) -> None:
        self.s.remember("background model, " + what, self.state, self.restore)

    def state(self):
        if self.closed_:
            raise RuntimeError("The background window is closed.")
        return dict(model=self.model, anchors=self.anchors.copy(), result=self.result)

    def restore(self, S) -> None:
        self.model, self.anchors = S["model"], S["anchors"]
        self.remask()
        self.result = S["result"]
        self.draw()
        self.raise_()

    #, the model ----------------------------------------------------------------------------
    def _no_points(self) -> None:
        self.stage.alert("There are no background points yet: place some, or fit to the data with "
                         "the peaks masked.", "No points")

    def add_term(self) -> None:
        name = self.comp.currentText()
        xs, ys = self.targets()
        if xs.size < 2:
            self._no_points()
            return
        if name == "sloppyGauss":
            # a sloppy-Gaussian background is a set, placed where you say
            from .fit_dialogs import SloppyGaussDialog
            d = SloppyGaussDialog(self, xs, ys, self.model)
            if not self.app.interactive:
                d.add()
            elif not d.exec():
                return
            if d.model is not None:
                M, _ = auto_bounds(d.model, xs, ys, mode="fill")
                self.set_model(M, "add sloppy Gaussians")
            return
        try:
            M = self.model.add(name, seed_x=xs, seed_y=ys)
            M, _ = auto_bounds(M, xs, ys, only=[M.labels[-1]])
            M = seed_shape(M, M.labels[-1], xs, ys)
        except Exception as e:  # noqa: BLE001
            self.stage.alert(str(e), "Could not add that")
            return
        self.set_model(M, "add " + name)

    def set_model(self, M: Model, what: str = "change the model") -> None:
        self.remember(what)
        self.model, self.result = M, None
        self.refresh_table()
        self.draw()

    def delete_selected(self) -> None:
        """The Delete key: the selected term goes, not while a box is being
        typed in."""
        from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit
        if isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox)):
            return
        if self.model.n_terms == 0:
            return
        if not self.sel_term or self.sel_term not in self.model.labels:
            self.s.say("Select a term's row first, then press Delete.")
            return
        lab = self.sel_term
        self.sel_term = ""
        self.set_model(self.model.remove(lab), "remove " + lab)

    def remove_term(self) -> None:
        if self.model.n_terms == 0:
            return
        if self.sel_term and self.sel_term in self.model.labels:
            lab = self.sel_term
            self.sel_term = self.sel_name = ""
            self.set_model(self.model.remove(lab), "remove " + lab)
            return
        label = self.model.labels[-1]
        sel = self.table.selected_rows()
        if sel and len(self.table.df):
            label = str(self.row_names[sel[0]]).split(".")[0]
        self.set_model(self.model.remove(label), "remove " + label)

    def refresh_table(self) -> None:
        M = self.model
        P = M.param_table()
        self.row_names = [f"{r['Term']}.{r['Parameter']}" for r in P]
        # each term named once, on its first row, as in the fit's tables
        rows, prev = [], None
        for r in P:
            rows.append(dict(Term="" if r["Term"] == prev else r["Term"], Parameter=r["Parameter"],
                             Value=r["Value"], Lower=r["Lower"], Upper=r["Upper"], Fix=bool(r["Fixed"])))
            prev = r["Term"]
        self.table.set_frame(pd.DataFrame(rows, columns=["Term", "Parameter", "Value", "Lower", "Upper", "Fix"]))
        self.refresh_model_view()

    def draw_formula(self) -> None:
        """B(x) = each term's own formula added up, wrapped to the width there is."""
        rhs, names = getattr(self, "_formula_rhs", ([], ""))
        if not rhs:
            self.formula.setText(names)
            return
        from .fit_dialogs import tex_pixmap, tex_wrap
        width = max(self.formula.width() - 16, 200)
        pm = tex_pixmap(tex_wrap("B(x)", rhs, 14, width), 14, max_width=int(width))
        if pm is not None:
            self.formula.setPixmap(pm)
        else:
            self.formula.setText(names)

    def refresh_model_view(self) -> None:
        """The parameter cards, the formula and the list of terms, from the
        model as it is."""
        M = self.model
        cards = []
        for T in M.terms:
            names = list(T.comp.param_names)
            desc = list(T.comp.params.description) if T.comp.params is not None else [""] * len(names)
            for i, nm in enumerate(names):
                what = re.sub(r"\s*[\(\[].*$", "", str(desc[i] if i < len(desc) else "")).strip()
                if what:
                    what = what[0].upper() + what[1:]
                if M.n_terms > 1:
                    what = f"{T.label}   {what}"
                a, b = self.track(float(T.p0[i]), float(T.lower[i]), float(T.upper[i]))
                cards.append(dict(name=f"{T.label}.{nm}", symbol="x_c" if nm == "xc" else nm, what=what,
                                  value=float(T.p0[i]), lower=float(T.lower[i]), upper=float(T.upper[i]),
                                  fixed=bool(T.fixed[i]), tmin=a, tmax=b))
        self.tuner.update_cards(cards)
        # the formula: each term's own, added up
        from .fit_dialogs import tex_pixmap
        rhs = []
        for T in M.terms:
            f = component_formula(T.comp, "B")
            if f:
                rhs.append(f.split("B = ", 1)[1].strip("$"))
        self.formula.setToolTip(" + ".join(t.comp.name for t in M.terms))
        self._formula_rhs = (rhs, " + ".join(t.comp.name for t in M.terms))
        self.draw_formula()
        labs = list(M.labels)
        self.terms.blockSignals(True)
        if not labs:
            W.set_items(self.terms, ["(none)"], keep=False)
        else:
            W.set_items(self.terms, labs, keep=False)
            if self.sel_term not in labs:
                self.sel_term = labs[-1]
            W.set_combo(self.terms, self.sel_term)
        self.terms.blockSignals(False)

    @staticmethod
    def track(v: float, lo: float, hi: float):
        """A card's slider track: the value with room either side (a quarter
        of it, four times over), taking in a bound that is near; a far bound
        sits at the end of the track."""
        s = 0.25 * abs(v)
        if s == 0:
            s = 1.0
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                s = (hi - lo) / 10
        a, b = v - 4 * s, v + 4 * s
        if math.isfinite(lo) and lo > a:
            a = lo - 0.5 * s
        if math.isfinite(hi) and hi < b:
            b = hi + 0.5 * s
        if not b > a:
            a, b = v - 1, v + 1
        return a, b

    def on_row_change(self, name: str, field: str, v, final: bool) -> None:
        """A card's slider moved, or a value, bound or Fix was typed or
        ticked there."""
        self.sel_name = name
        self.sel_term = name.split(".")[0]
        if field == "Slide":
            self.slider_param = name
            self.on_slide(float(v), final)
            return
        M = self.model
        try:
            kw = {"Value": "value", "Lower": "lower", "Upper": "upper", "Fix": "fixed"}[field]
            M = M.set_param(name, **{kw: bool(v) if field == "Fix" else float(v)})
        except Exception as e:  # noqa: BLE001
            self.stage.alert(str(e), "Cannot set that")
            self.refresh_table()
            return
        self.set_model(M, "edit " + name)

    def on_edit(self, r: int, col: str, new, _old) -> None:
        name = self.row_names[r]
        M = self.model
        try:
            kw = {"Value": "value", "Lower": "lower", "Upper": "upper", "Fix": "fixed"}[col]
            M = M.set_param(name, **{kw: bool(new) if col == "Fix" else float(new)})
        except Exception as e:  # noqa: BLE001
            self.stage.alert(str(e), "Cannot set that")
        self.set_model(M, "edit " + name)

    #, fitting it ---------------------------------------------------------------------------
    def fit_model(self, M: Model, mon=None):
        """M fitted to the background points alone."""
        xs, ys = self.targets()
        if xs.size < 2:
            raise ValueError("There are no background points to fit: place some, or fit to the data "
                             "with the peaks masked.")
        s = Spectrum(xs, ys, name=self.name + " (background)")
        M, _ = auto_bounds(M, xs, ys, mode="fill")
        # The points are background already, noise and all: "<= data" means
        # within the noise of them. A curve placed by hand has none.
        slack = 0.0 if self.mode() == "curve" else 2 * self.noise()
        rule = self.rule.currentData() or "pos"
        R = fit_spectrum(s, M, background=rule, background_slack=slack, monitor=mon)
        # Held under the data from the start, a shape can be trapped far from
        # where it belongs: fitted with only "each term >= 0" first and held
        # under the data from there often does better, the better is kept.
        if rule in ("le", "lt", "le0", "lt0"):
            try:
                R0 = fit_spectrum(s, M, background="pos", monitor=mon)
                R1 = fit_spectrum(s, R0.model, background=rule, background_slack=slack, monitor=mon)
                if R1.gof["SSE"] < R.gof["SSE"]:
                    R = R1
            except FitCancelled:
                raise
            except Exception:  # noqa: BLE001
                pass
        return R

    def _dialog(self, title: str, text: str, n: int = 0):
        dlg = QProgressDialog(text, "Stop", 0, n, self)
        dlg.setWindowTitle(title)
        dlg.setMinimumDuration(600)
        dlg.setWindowModality(Qt.WindowModal)
        return dlg

    def fit_background(self) -> None:
        if self.model.n_terms == 0:
            self.stage.alert("Add a component first.", "No model")
            return
        dlg = self._dialog("Fitting the background", "Fitting...")

        def tell(info):
            dlg.setLabelText("Fitting...  %.1f s, %d evaluations" % (info["Elapsed"], info["Evaluations"]))
            QApplication.processEvents()
            return dlg.wasCanceled()

        try:
            R = self.fit_model(self.model, Monitor(tell))
        except FitCancelled:
            dlg.close()
            return
        except Exception as e:  # noqa: BLE001
            dlg.close()
            self.stage.alert(str(e), "Fit failed")
            return
        dlg.close()
        self.remember("fit")
        self.result = R
        self.model = R.model
        self.refresh_table()
        self.draw()

    def compare(self) -> pd.DataFrame:
        """Every background and continuum component, alone and with a constant
        offset, fitted to the same points; ranked by AIC. The model being
        built is in the list too."""
        xs, ys = self.targets()
        if xs.size < 2:
            self._no_points()
            return pd.DataFrame()
        self.compare_card.fold(False)
        names = [n for n in sorted(library(kind=("background", "continuum"))) if n != "sloppyGauss"]
        cands, labels = [], []
        if self.model.n_terms:
            cands.append(self.model)
            labels.append("this model: " + " + ".join(t.comp.name for t in self.model.terms))
        for nm in names:
            for with_c in (False, True):
                if with_c and nm in ("constant", "linear", "quadratic", "cubic"):
                    continue
                try:
                    M = Model().add(nm, seed_x=xs, seed_y=ys)
                    if with_c:
                        M = M.add("constant", seed_x=xs, seed_y=ys)
                    M, _ = auto_bounds(M, xs, ys)
                    M = seed_shape(M, M.labels[0], xs, ys)
                except Exception:  # noqa: BLE001
                    continue
                cands.append(M)
                labels.append(nm + " + constant" if with_c else nm)
        n = len(cands)
        dlg = self._dialog("Comparing background models", "Starting...", n)
        mon = Monitor(lambda info: (QApplication.processEvents(), dlg.wasCanceled())[1])
        rows, kept = [], []
        t0 = time.perf_counter()
        for i in range(n):
            if dlg.wasCanceled():
                break
            left = ""
            if i > 0:
                left = "   ·   about %.0f s left" % ((time.perf_counter() - t0) / i * (n - i))
            dlg.setValue(i)
            dlg.setLabelText("%d of %d: %s%s" % (i + 1, n, labels[i], left))
            QApplication.processEvents()
            try:
                r = self.fit_model(cands[i], mon)
            except FitCancelled:
                break
            except Exception:  # noqa: BLE001
                continue
            g = r.gof
            rows.append({"Model": labels[i], "R²": round(g["R2"], 5), "χ²ᵣ": _sig(g["chi2red"], 4),
                         "AIC": round(g["AIC"]), "Free": int(g["nFree"])})
            kept.append(r)
        dlg.close()
        T = pd.DataFrame(rows, columns=["Model", "R²", "χ²ᵣ", "AIC", "Free"])
        o = np.argsort(T["AIC"].to_numpy(float), kind="stable") if len(T) else []
        T = T.iloc[o].reset_index(drop=True)
        self.compared = [kept[i] for i in o]
        self.cmp.blockSignals(True)
        self.cmp.set_frame(T)
        self.cmp.blockSignals(False)
        self.cmp.setColumnWidth(1, 64)
        self.cmp.setColumnWidth(2, 64)
        self.cmp.setColumnWidth(3, 60)
        if len(T):
            self.cmp.model_.row_colours = {0: QColor.fromRgbF(0.88, 0.96, 0.88)}
            self.summary.setText("Best by AIC: %s (R² %.5f). Click a row to load it, then Send to "
                                 "the fit." % (T["Model"].iloc[0], T["R²"].iloc[0]))
        else:
            self.summary.setText("No background model could be fitted to these points.")
        return T

    def pick_compared(self) -> None:
        sel = self.cmp.selected_rows()
        if not sel or sel[0] >= len(self.compared):
            return
        R = self.compared[sel[0]]
        self.remember("load a compared model")
        self.result = R
        self.model = R.model
        self.refresh_table()
        self.draw()

    #, into the main fit --------------------------------------------------------------------
    def send_to_fit(self) -> None:
        """Replace the main model's background terms with these; held fixed
        there, if "hold it fixed" is ticked."""
        B = self.model
        if B.n_terms == 0:
            self.stage.alert("There is no background to send.", "Nothing to send")
            return
        pin = self.hold.isChecked()
        M = self.s.model
        old = [lab for lab, pk in zip(M.labels, M.kind_mask("peak")) if not pk]
        for lab in old:
            M = M.remove(lab)
        for T in B.terms:
            lab = "" if T.label in M.labels else T.label
            fx = np.ones_like(T.fixed, bool) if pin else T.fixed
            M = M.add(T.comp, label=lab, p0=T.p0, lower=T.lower, upper=T.upper, fixed=fx)
        self.stage.model_before = self.s.model
        self.s.fit_result = None
        self.s._last_push = 0
        self.s.model = M
        what = " + ".join(t.comp.name for t in B.terms)
        how = ", held fixed" if pin else ""
        if not old:
            self.s.say("Background sent to the fit: %s%s.", what, how)
        else:
            self.s.say("Background sent to the fit: %s%s, in place of %s.", what, how, ", ".join(old))
        self.app.activateWindow()

    # =====================================================================================
    def draw(self) -> None:
        p, r = self.plot, self.resid
        p.clear_all()
        r.clear_all()
        p.drop_legend()
        self.curve_items = {}
        x, y, k = self.x, self.y, self.use
        if not x.size:
            return
        p.add_legend()
        mode = self.mode()
        A = self.anchors
        p.line(x, y, colour=_rgb((0.82, 0.83, 0.86)), width=1, name="spectrum")
        if mode != "curve":
            what = "data under your line" if mode == "under" else "background points"
            for sel, col, size, nm in ((~k, (0.80, 0.80, 0.84), 3, "not fitted"),
                                       (k, (0.25, 0.30, 0.40), 3.5, what)):
                if sel.any():
                    p.plot(x[sel], y[sel], pen=None, symbol="o", symbolSize=size,
                           symbolBrush=pg.mkBrush(_rgb(col)), symbolPen=None, name=nm)
        if A.shape[0] >= 1:
            xs_, ys_ = self.curve_path()
            p.line(xs_, ys_, colour=_rgb((0.10, 0.55, 0.30)), width=1.6, name="your curve",
                   style=Qt.DashLine if mode == "under" else Qt.SolidLine, decimated=False)
            p.plot(A[:, 0], A[:, 1], pen=None, symbol="o", symbolSize=8,
                   symbolBrush=pg.mkBrush(_rgb((0.95, 0.55, 0.10))),
                   symbolPen=pg.mkPen(_rgb((0.55, 0.25, 0.0))), name="your points")
        M = self.model
        xs, ys = self.targets()
        if M.n_terms:
            xf = np.linspace(float(np.min(x)), float(np.max(x)), 800)
            Yt = M.eval_terms(M.start(), xf)
            terms = []
            if M.n_terms > 1:
                for t in range(M.n_terms):
                    terms.append(p.line(xf, Yt[:, t], colour=_rgb(LINES[t % len(LINES)]), width=1.1,
                                        style=Qt.DashLine, name=M.labels[t], decimated=False))
            col = (0.85, 0.15, 0.15) if self.result is not None else (0.45, 0.45, 0.50)
            tot = p.line(xf, Yt.sum(axis=1), colour=_rgb(col), width=2, name="background model",
                         decimated=False)
            self.curve_items = dict(xf=xf, terms=terms, total=tot)
            if xs.size:
                res = ys - M.eval(M.start(), xs)
                self.curve_items["resid"] = r.plot(xs, res, pen=None, symbol="o", symbolSize=3,
                                                   symbolBrush=pg.mkBrush(_rgb((0.20, 0.34, 0.60))),
                                                   symbolPen=None)
                r.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(_rgb((0.6, 0.6, 0.6)))))
        from ramansuite.figures import x_label
        p.labels("", "Intensity")
        r.labels(W.tex_text(x_label("cm^-1")), "Data − model")
        p.nice_range()
        r.nice_range(x=False)

        nA = A.shape[0]
        if nA == 0:
            self.n_points.setText("no points placed")
        elif self.place.isChecked():
            self.n_points.setText("%d placed  ·  click one to remove" % nA)
        else:
            self.n_points.setText("%d point(s) placed" % nA)

        on_what = "%d background points (of %d)" % (xs.size, x.size)
        if mode == "curve":
            on_what = "your curve through %d point(s)" % nA
        comps = " + ".join(t.comp.name for t in M.terms)
        # the spectrum as the title; where the background stands, quieter, underneath
        if M.n_terms == 0:
            sub = "No component yet"
            txt = ("Fitting to " + on_what + ". " + self.note).strip()
        elif self.result is None:
            sub = "Start values (not fitted yet)"
            txt = ("%s, to be fitted to %s. %s" % (comps, on_what, self.note)).strip()
        else:
            g = self.result.gof
            sub = "Background fitted      R² = %.4f      reduced χ² = %.4g" % (g["R2"], g["chi2red"])
            txt = "%s: R² %.5f on %s, AIC %.1f." % (comps, g["R2"], on_what, g["AIC"])
            if g["R2"] < 0:
                txt += (" R² below 0: a flat line would do better, as this shape cannot follow these "
                        "points on its own (add a constant, or press Compare)")
                if (self.rule.currentData() or "") in ("le0", "le", "lt", "lt0"):
                    txt += ", or it is held under the data"
                txt += "."
        p.setTitle(self.name, subtitle=sub)
        # outside the condition (a start value, a slide, a drag): said in red;
        # Fit background brings it inside
        bad, why = self.violation(M)
        if bad > 0:
            cond = self.rule.currentText()
            txt = (f"Caution: the background {why}, outside '{cond}'. Fit background brings it inside.\n"
                   + txt)
            self.summary.setStyleSheet("color: rgb(191, 51, 38);")
        else:
            self.summary.setStyleSheet("color: rgb(51, 77, 115);")
        self.summary.setText(txt)
        self.show_diagnostics()

    def show_diagnostics(self) -> None:
        """How the model does against what it is fitted to, as tiles: RMSE,
        mean residual, R², free parameters, points."""
        I = W.InfoPanel.item
        M = self.model
        xs, ys = self.targets()
        if M.n_terms == 0 or not xs.size:
            self.diag.update([W.InfoPanel.section("", [I("RMSE", "none", "muted"), I("Mean residual", "none", "muted"),
                                                       I("Free parameters", "0", "muted"),
                                                       I("Points", str(xs.size), "muted")], cols=5)])
            return
        r = ys - M.eval(M.start(), xs)
        n_free = int(sum(np.count_nonzero([not T.fixed[j] and not T.tie[j] for j in range(T.p0.size)])
                         for T in M.terms))
        r2 = 1 - float(np.sum(r ** 2)) / max(float(np.sum((ys - np.mean(ys)) ** 2)), np.finfo(float).eps)
        kind = "good" if r2 >= 0.5 else "warn"
        if self.result is None:
            kind = "muted"
        self.diag.update([W.InfoPanel.section("", [
            I("RMSE", f"{math.sqrt(float(np.mean(r ** 2))):.4g}"),
            I("Mean residual", f"{float(np.mean(r)):.4g}"),
            I("R²", f"{r2:.4f}", kind),
            I("Free parameters", str(n_free)),
            I("Points", str(xs.size))], cols=5)])

    def draw_quick(self) -> None:
        """While a slider or a drag moves: only the model's curves and the
        residual change, in place; DRAW follows on release."""
        C = getattr(self, "curve_items", {})
        M = self.model
        if not C or M.n_terms == 0:
            self.draw()
            return
        xf = C["xf"]
        Yt = M.eval_terms(M.start(), xf)
        if M.n_terms > 1 and Yt.shape[1] != len(C["terms"]):
            self.draw()
            return
        C["total"].setData(xf, Yt.sum(axis=1))
        C["total"].setPen(pg.mkPen(_rgb((0.45, 0.45, 0.50)), width=2))
        for t, item in enumerate(C["terms"]):
            item.setData(xf, Yt[:, t])
        if "resid" in C:
            xs, ys = self.targets()
            C["resid"].setData(xs, ys - M.eval(M.start(), xs))

    def curve_path(self):
        """The curve through the points placed, finely, to draw."""
        A = self.anchors
        if A.shape[0] == 1:
            return np.array([np.min(self.x), np.max(self.x)]), np.array([A[0, 1], A[0, 1]])
        xs = np.linspace(A[0, 0], A[-1, 0], 400)
        return xs, self.curve_at(xs)[0]
