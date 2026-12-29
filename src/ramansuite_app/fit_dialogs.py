"""The Fit stage's own windows (FitStage.m): Auto-model with its live preview,
the instrument resolution asked for a first Voigt, and the sloppy-Gaussian
background."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QGridLayout, QLabel, QWidget

from ramansuite.model import library

from . import theme
from . import widgets as W


def _muted(text: str) -> QLabel:
    lab = W.label(text, muted=True)
    return lab


def _buttons(dlg: QDialog, lay, primary: tuple, other: tuple, *, widths=(110, 90), lead: bool = True):
    """A row of two buttons on the right (a flexible gap first, as MATLAB's
    {'1x', 110, 90}); the first is the bold one."""
    row = QWidget()
    h = W.hbox(row, spacing=8)
    if lead:
        h.addStretch(1)
    b1 = W.button(primary[0], primary[1], primary=True, tip=primary[2] if len(primary) > 2 else "")
    b2 = W.button(other[0], other[1], tip=other[2] if len(other) > 2 else "")
    for b, w in zip((b1, b2), widths):
        if w:
            b.setFixedWidth(w)
        else:
            h.setStretchFactor(b, 1)
        h.addWidget(b, 0 if w else 1)
    row.setFixedHeight(32)
    lay.addWidget(row)
    return b1, b2


# =========================================================================================
#  Auto-model (FitStage.doAutoModel, markCandidates)
# =========================================================================================
class AutoModelDialog(QDialog):
    """Ask what to look for, then build a model from the data: the detection
    settings, the peak shape and background, and what those settings find,
    live (the candidates also drawn on the fit plot)."""

    def __init__(self, stage):
        super().__init__(stage.app)
        self.stage = stage
        self.setWindowTitle("Auto-model")
        self.setStyleSheet(theme.stylesheet())
        self.resize(480, 600)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        c = theme.colors()
        self.setStyleSheet(theme.stylesheet() + f"QDialog {{ background: {theme.hex(c['Workspace'])}; }}")
        a = stage.auto_opts
        peaks = sorted(library(kind="peak"))
        bgs = ["(none)"] + sorted(library(kind=("background", "continuum")))
        lay = W.vbox(self, margins=(10, 10, 10, 10), spacing=8)

        # ---- what counts as a peak ----
        card = W.Card("Detection", fold=False, undock=False)
        card.setFixedHeight(150)
        d = QGridLayout(card.body)
        d.setContentsMargins(10, 8, 10, 8)
        d.setHorizontalSpacing(8)
        d.setVerticalSpacing(6)
        d.addWidget(W.label("Threshold"), 0, 0)
        self.sig = W.spin(a["Sigma"], 0.5, 100, step=0.5, fn=self.preview,
                          tip="A peak must stand this many times the noise above the valleys either side "
                              "of it")
        self.sig.setFixedWidth(90)
        d.addWidget(self.sig, 0, 1)
        d.addWidget(_muted("× noise σ"), 0, 2)
        self.sh = W.check("Include shoulders", a["Shoulders"], self.preview,
                          tip="Overlapping peaks that make no maximum of their own, found where the "
                              "curvature dips")
        d.addWidget(self.sh, 1, 0, 1, 3)
        self.lim = W.check("Keep only the strongest", math.isfinite(a["MaxPeaks"]), self.preview)
        d.addWidget(self.lim, 2, 0)
        mp = a["MaxPeaks"] if math.isfinite(a["MaxPeaks"]) else 30
        self.n = W.spin(min(max(mp, 1), 30), 1, 30, integer=True, fn=self.preview)
        self.n.setFixedWidth(90)
        d.addWidget(self.n, 2, 1)
        d.addWidget(_muted("peaks"), 2, 2)
        d.setColumnStretch(2, 1)
        for r in range(3):
            d.setRowMinimumHeight(r, 26)
        lay.addWidget(card)

        # ---- what to build ----
        card = W.Card("Model", fold=False, undock=False)
        card.setFixedHeight(112)
        m = QGridLayout(card.body)
        m.setContentsMargins(10, 8, 10, 8)
        m.setHorizontalSpacing(8)
        m.setVerticalSpacing(6)
        m.addWidget(W.label("Peak shape"), 0, 0)
        self.shape = W.combo(peaks, a["Shape"] if a["Shape"] in peaks else peaks[0])
        m.addWidget(self.shape, 0, 1)
        m.addWidget(W.label("Background"), 1, 0)
        self.bg = W.combo(bgs, a["Background"] if a["Background"] in bgs else bgs[0])
        m.addWidget(self.bg, 1, 1)
        m.setColumnStretch(1, 1)
        lay.addWidget(card)

        # ---- what these settings find, live ----
        card = W.Card("Found", fold=False, undock=False)
        self.found = W.InfoPanel()
        fv = W.vbox(card.body, margins=(0, 0, 0, 0))
        fv.addWidget(W.scroller(self.found))
        lay.addWidget(card, 1)

        b, _ = _buttons(self, lay, ("Build", self.build, "Replace the model with these peaks on this background"),
                        ("Cancel", self.close))
        W.set_icon(b, theme.icon("run", "on"))
        self.preview()

    def current(self) -> dict:
        o = dict(Sigma=float(self.sig.value()), Shoulders=self.sh.isChecked(), MaxPeaks=math.inf,
                 Shape=self.shape.currentText(), Background=self.bg.currentText())
        if self.lim.isChecked():
            o["MaxPeaks"] = int(self.n.value())
        return o

    def preview(self) -> None:
        if not hasattr(self, "found"):
            return
        self.n.setEnabled(self.lim.isChecked())
        o = self.current()
        st = self.stage
        s = st.spectrum_now()
        if s is None:
            return
        from ramansuite.fit.auto import detect_peaks
        x, y = st.fit_data(s)
        try:
            T = detect_peaks(x, y, sigma=o["Sigma"], shoulders=o["Shoulders"], max_peaks=o["MaxPeaks"])
        except Exception as e:  # noqa: BLE001
            self.found.update([W.InfoPanel.section("Detected", [], note=str(e))])
            return
        I = W.InfoPanel.item
        n = len(T)
        nsh = int((T["Kind"] == "shoulder").sum()) if n else 0
        sig = T.attrs.get("Sigma", math.nan)
        head = [I("Noise σ", f"{sig:.3g}", "muted", "Estimated from the point-to-point scatter"),
                I("Peaks", str(n - nsh), "bad" if n == 0 else "good",
                  f"Standing {o['Sigma']:.1f} σ above the valleys either side"),
                I("Shoulders", str(nsh), "warn" if nsh > 0 else "muted")]
        S = [W.InfoPanel.section("Detected", head)]
        if n == 0:
            S.append(W.InfoPanel.section("Positions", [],
                                         note=f"Nothing above {o['Sigma']:.1f} σ; lower the threshold"))
        else:
            its = []
            for i in range(n):
                sh = T["Kind"].iat[i] == "shoulder"
                its.append(I("Shoulder" if sh else f"Peak {i + 1}", f"{T['Position'].iat[i]:.1f}",
                             "warn" if sh else "accent", "cm⁻¹"))
            S.append(W.InfoPanel.section("Positions (cm⁻¹)", its, cols=4))
        self.found.update(S)
        st.mark_candidates(T)

    def build(self) -> None:
        o = self.current()
        self.stage.auto_opts = o
        self.stage.mark_candidates(None)
        self.done_ = True
        self.close()
        self.stage.apply_auto_model(o)

    def closeEvent(self, ev):  # noqa: N802 (Qt's name)
        if not getattr(self, "done_", False):
            self.stage.auto_opts = self.current()
            self.stage.mark_candidates(None)
        super().closeEvent(ev)


def candidate_lines(plot, T) -> list:
    """The candidates Auto-model would use, as dashed lines on PLOT: green
    for a peak, amber for a shoulder, each labelled with its position."""
    items = []
    if T is None or len(T) == 0:
        return items
    for i in range(len(T)):
        c = (204, 115, 13) if T["Kind"].iat[i] == "shoulder" else (26, 115, 51)
        pos = float(T["Position"].iat[i])
        ln = pg.InfiniteLine(pos, angle=90, pen=pg.mkPen(c, width=1.2, style=Qt.DashLine),
                             label=f"{pos:.1f}", labelOpts=dict(position=0.95, color=c, movable=False))
        ln.setZValue(50)
        plot.addItem(ln)
        items.append(ln)
    return items


# =========================================================================================
#  The results (FitStage.showFitResults, updateTrendPlot)
# =========================================================================================
def shown_params(T):
    """A parameter table as read on screen: xc is x_c (shownParams)."""
    import re
    T = pd.DataFrame(T).copy()
    if "Parameter" in T.columns:
        T["Parameter"] = [("x_c" if str(v) == "xc" else re.sub(r"\.xc$", ".x_c", str(v))) for v in T["Parameter"]]
    T.columns = [re.sub(r"(^|_)xc$", r"\1x_c", str(c)) for c in T.columns]
    return T


def _table_card(title: str, D, app):
    card = W.Card(title, fold=False, undock=False)
    t = W.Table(D, fit_rows=False)
    t.setProperty("html", True)
    t.set_frame(D)
    W.vbox(card.body).addWidget(t)
    W.TableTools(t, app=app, card=card, title=title, pop_out=True)
    card.table = t
    return card


class ResultsWindow(QDialog):
    """The batch results as tables, plus a trend plot; with one fit and no
    batch, that fit's parameters and peaks."""

    def __init__(self, stage):
        super().__init__(stage.app)
        self.stage = stage
        app = stage.app
        self.setStyleSheet(theme.stylesheet())
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        F, R = stage.s.fits, stage.s.fit_result
        if F is None:
            self.setWindowTitle("Fit result")
            self.resize(900, 480)
            g = W.vbox(self, margins=(10, 10, 10, 10), spacing=10)
            g.addWidget(_table_card("Parameters", shown_params(R.param_table()), app), 1)
            g.addWidget(_table_card("Peaks", pd.DataFrame(R.peak_table()), app), 1)
            return
        self.setWindowTitle("Fit results · " + str(getattr(F, "name", "")))
        self.resize(1060, 620)
        g = W.vbox(self, margins=(10, 10, 10, 10), spacing=10)
        from PySide6.QtWidgets import QTabWidget
        tg = QTabWidget()
        G = F.gof_table()
        for title, D in (("Goodness of fit", G), ("Peaks", F.peak_table()),
                         ("All parameters", shown_params(F.param_table()))):
            tab = QWidget()
            W.vbox(tab, margins=(10, 10, 10, 10)).addWidget(_table_card(title, D, app))
            tg.addTab(tab, title)
        # ---- the trend ----
        t4 = QWidget()
        g4 = W.vbox(t4, margins=(10, 10, 10, 10), spacing=6)
        top = QWidget()
        top.setFixedHeight(30)
        h = W.hbox(top, spacing=10)
        tmpl = F.template
        terms = [t.label for t in tmpl.terms if t.comp.kind == "peak"] or list(tmpl.labels)
        lab = W.label("Term")
        lab.setFixedWidth(44)
        h.addWidget(lab)
        self.term = W.combo(terms, fn=self.update_trend)
        h.addWidget(self.term, 1)
        lab = W.label("Quantity")
        lab.setFixedWidth(62)
        h.addWidget(lab)
        self.qty = W.combo(["Centre", "FWHM", "Height", "Area"], fn=self.update_trend)
        h.addWidget(self.qty, 1)
        lab = W.label("Against")
        lab.setFixedWidth(62)
        h.addWidget(lab)
        skip = {"R2", "adjR2", "RMSE", "chi2red", "AIC", "BIC", "nFree", "AtBound", "Seconds"}
        num_vars = []
        for v in G.columns:
            col = G[v]
            if v in skip or not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                continue
            vals = col.to_numpy(float)
            if np.unique(vals[np.isfinite(vals)]).size > 1:
                num_vars.append(str(v))
        self.var = W.combo(num_vars or ["Index"], fn=self.update_trend)
        h.addWidget(self.var, 1)
        g4.addWidget(top)
        self.plot = W.Plot(grid=True)
        g4.addWidget(self.plot, 1)
        tg.addTab(t4, "Trend")
        g.addWidget(tg, 1)
        row = QWidget()
        b = W.hbox(row, spacing=6)
        self.tabs = tg
        for text, fn in (("Save CSVs...", stage.export_fits),
                         ("Copy", self.copy_table),          # MATLAB: Send tables to workspace
                         ("Close", self.close)):
            b.addWidget(W.button(text, fn), 1)
        row.setFixedHeight(34)
        g.addWidget(row)
        self.update_trend()

    def update_trend(self) -> None:
        if not hasattr(self, "plot"):
            return
        F = self.stage.s.fits
        p = self.plot
        p.clear_all()
        if F is None:
            return
        against = self.var.currentText()
        try:
            xv, yv, ev, xlab, ylab = F.trend(self.term.currentText(), self.qty.currentText(),
                                             against=against)
        except Exception as e:  # noqa: BLE001
            p.setTitle(str(e))
            return
        c = theme.plot_colors()["accent"]
        if np.any(np.isfinite(ev)):
            p.errorbars(xv, yv, ev, colour=c)
        p.line(xv, yv, colour=c, width=1.1, symbol="o", symbol_size=6, decimated=False)
        p.labels(xlab, ylab)
        p.nice_range()

    def copy_table(self) -> None:
        """The table on the tab in view to the clipboard (the trend: its points)."""
        from PySide6.QtWidgets import QApplication
        w = self.tabs.currentWidget()
        cards = w.findChildren(W.Card)
        if cards and hasattr(cards[0], "table"):
            QApplication.clipboard().setText(cards[0].table.text())
            self.stage.s.say("Copied the %s table.", self.tabs.tabText(self.tabs.currentIndex()))
            return
        F = self.stage.s.fits
        try:
            xv, yv, ev, xlab, ylab = F.trend(self.term.currentText(), self.qty.currentText(),
                                             against=self.var.currentText())
        except Exception:  # noqa: BLE001
            return
        lines = [f"{xlab}\t{ylab}\t{ylab} error"] + [f"{a:.10g}\t{b:.10g}\t{e:.10g}" for a, b, e in zip(xv, yv, ev)]
        QApplication.clipboard().setText("\n".join(lines))


# =========================================================================================
#  The instrument resolution (FitStage.askResolution)
# =========================================================================================
class ResolutionDialog(QDialog):
    """The first Voigt of a session, with no resolution known: ask for it once."""

    def __init__(self, parent, hold: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Instrument resolution")
        self.setStyleSheet(theme.stylesheet())
        self.setModal(True)
        self.value = math.nan
        g = QGridLayout(self)
        g.setContentsMargins(14, 12, 14, 12)
        g.setVerticalSpacing(8)
        g.setHorizontalSpacing(8)
        lab = QLabel("A Voigt is the spectrometer's Gaussian response convolved with the line's own "
                     "Lorentzian. Give the instrument resolution (the Gaussian FWHM) and every Voigt's wG "
                     "is set to it.")
        lab.setWordWrap(True)
        lab.setObjectName("muted")
        g.addWidget(lab, 0, 0, 1, 3)
        g.addWidget(W.label("Resolution"), 1, 0)
        self.e = W.spin(2.5, 0, 1e9, buttons=False)
        self.e.setFixedWidth(90)
        g.addWidget(self.e, 1, 1)
        g.addWidget(_muted("cm⁻¹ (Gaussian FWHM)"), 1, 2)
        self.fx = W.check("Hold wG there during the fit", hold)
        g.addWidget(self.fx, 2, 0, 1, 3)
        row = QWidget()
        h = W.hbox(row, spacing=8)
        b1 = W.button("Use it", self.use, primary=True)
        b2 = W.button("Leave wG free", self.reject)
        h.addWidget(b1, 1)
        h.addWidget(b2, 1)
        g.addWidget(row, 3, 0, 1, 3)
        g.setColumnStretch(2, 1)
        for r in (1, 2):
            g.setRowMinimumHeight(r, 26)
        g.setRowMinimumHeight(3, 32)
        self.resize(420, self.sizeHint().height())

    def use(self) -> None:
        self.value = float(self.e.value())
        self.accept()

    def hold(self) -> bool:
        return self.fx.isChecked()


# =========================================================================================
#  The sloppy-Gaussian background (FitStage.askSloppyGauss)
# =========================================================================================
class SloppyGaussDialog(QDialog):
    """How many broad Gaussians make the background, where, how wide, how far
    each may move; they (and an offset, if asked) are added to M0. Used by the
    Fit stage and by the background window alike."""

    def __init__(self, parent, x, y, M0):
        super().__init__(parent)
        self.setWindowTitle("Sloppy Gaussian background")
        self.setStyleSheet(theme.stylesheet())
        self.setModal(True)
        self.resize(440, 330)
        self.x, self.y, self.M0 = np.asarray(x, float), np.asarray(y, float), M0
        self.model, self.centres = None, []
        self.span = float(np.max(self.x) - np.min(self.x))
        lay = W.vbox(self, margins=(14, 12, 14, 12), spacing=10)
        card = W.Card("Gaussians", fold=False, undock=False)
        d = QGridLayout(card.body)
        d.setContentsMargins(10, 8, 10, 8)
        d.setVerticalSpacing(6)
        d.setHorizontalSpacing(8)
        d.addWidget(W.label("Number"), 0, 0)
        self.nF = W.spin(2, 1, 10, integer=True, fn=self.spread)
        d.addWidget(self.nF, 0, 1)
        d.addWidget(W.label("Centres"), 1, 0)
        from PySide6.QtWidgets import QLineEdit
        self.cF = QLineEdit()
        self.cF.setToolTip("Where each Gaussian sits, separated by commas")
        d.addWidget(self.cF, 1, 1)
        d.addWidget(_muted("cm⁻¹"), 1, 2)
        d.addWidget(W.label("Width (FWHM)"), 2, 0)
        self.wF = W.spin(round(self.span / 2), 1e-12, 1e12, buttons=False,
                         tip="Starting width of each Gaussian; the fit refines it")
        d.addWidget(self.wF, 2, 1)
        d.addWidget(_muted("cm⁻¹"), 2, 2)
        d.addWidget(W.label("Centres may move"), 3, 0)
        self.mvF = W.spin(round(self.span / 4), 0, 1e12, buttons=False,
                          tip="How far the fit may move each centre; 0 holds it fixed")
        d.addWidget(self.mvF, 3, 1)
        d.addWidget(_muted("± cm⁻¹"), 3, 2)
        self.offF = W.check("Add a constant offset too",
                            M0.n_terms == 0 or not bool(np.any(M0.kind_mask("background"))),
                            tip="Each Gaussian has height ≥ 0, so the sum can bend but never dips below the "
                                "offset.")
        d.addWidget(self.offF, 4, 0, 1, 3)
        d.setColumnStretch(1, 1)
        for r in range(5):
            d.setRowMinimumHeight(r, 26)
        lay.addWidget(card)
        self.msg = QLabel("")                       # a complaint, when there is one
        self.msg.setWordWrap(True)
        self.msg.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lay.addWidget(self.msg, 1)
        row = QWidget()
        h = W.hbox(row, spacing=8)
        h.addWidget(W.button("Add", self.add, primary=True), 1)
        h.addWidget(W.button("Cancel", self.reject), 1)
        row.setFixedHeight(32)
        lay.addWidget(row)
        self.spread()

    def spread(self) -> None:
        """Evenly over the fit range, a half-step in from each end."""
        n = int(self.nF.value())
        xc = np.min(self.x) + self.span * (np.arange(1, n + 1) - 0.5) / n
        self.cF.setText(", ".join(f"{v:.0f}" for v in xc))
        self.wF.setValue(round(self.span / n))
        self.mvF.setValue(round(self.span / (2 * n)))

    def add(self) -> None:
        import re
        parts = re.split(r"\s*,\s*", self.cF.text().replace(";", ",").strip())
        xc = []
        for p in parts:
            try:
                v = float(p)
            except ValueError:
                continue
            if math.isfinite(v):
                xc.append(v)
        if not xc:
            self.msg.setText("Give at least one centre, e.g. 650, 750.")
            self.msg.setStyleSheet("color: #bf4026;")
            return
        w, mv = float(self.wF.value()), float(self.mvF.value())
        x, y = self.x, self.y
        M = self.M0
        if self.offF.isChecked():
            M = M.add("constant", p0=[max(float(np.min(y)), 0.0)])
        for c in xc:
            near = np.abs(x - c) <= w / 2
            if not near.any():
                near = np.ones_like(x, bool)
            h = max(0.3 * (float(np.min(y[near])) - max(float(np.min(y)), 0.0)), 0.0)
            M = M.add("sloppyGauss", p0=[h, c, w],
                      lower=[0, c - mv, max(w / 20, np.finfo(float).eps)],
                      upper=[math.inf, c + mv, 4 * self.span], fixed=[False, mv == 0, False])
        self.model, self.centres = M, xc
        self.accept()


# =========================================================================================
#  The formula as mathematics (Formula.ofExpression)
# =========================================================================================
GREEK = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "kappa", "lambda",
         "mu", "nu", "xi", "pi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega",
         "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi", "Omega")


def formula_tex(expr: str, names=(), lhs: str = "f(x)") -> str:
    """An expression in x and the parameters NAMES, as mathtext: what the fit
    guards with is left out (max(eps, ...)), products are dots, names like
    c0 get their subscript and Greek names their letter. "" when empty."""
    import re
    e = str(expr).strip()
    if not e:
        return ""
    e = re.sub(r"max\(\s*eps\s*,\s*([^()]+?)\s*\)", r"\1", e)
    e = e.replace(".*", "*").replace("./", "/").replace(".^", "^").replace("ones(size(x))", "1")

    def word(m):
        w = m.group(0)
        if w in GREEK:
            return "\\" + w
        g = re.fullmatch(r"([A-Za-z]+)(\d+)", w)
        if g and g.group(1) in GREEK:
            return "\\" + g.group(1) + "_{" + g.group(2) + "}"
        if g:
            return g.group(1) + "_{" + g.group(2) + "}"
        if w in ("exp", "log", "sin", "cos", "tan", "tanh", "sinh", "cosh", "sqrt"):
            return "\\" + ("mathrm{sqrt}" if w == "sqrt" else w)
        return w
    t = re.sub(r"(?<![\d.])[A-Za-z_]\w*", word, e)
    t = t.replace("*", r" \cdot ")
    t = re.sub(r"\^\(([^()]*)\)", r"^{\1}", t)
    return f"${lhs} = {t}$"


def tex_wrap(lhs: str, parts: list, px: float, width: float) -> str:
    """LHS = PARTS[0] + PARTS[1] + ... as lines of mathtext no wider than
    WIDTH pixels at PX (a LaTeX label with WordWrap on): each line after the
    first starts with "+"."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser
    parser = MathTextParser("path")
    prop = FontProperties(size=px * 0.75)

    def w(s):
        try:
            return parser.parse(f"${s}$", dpi=100, prop=prop).width
        except Exception:  # noqa: BLE001
            return 0.0

    lines, cur = [], f"{lhs} = {parts[0]}" if parts else ""
    for p in parts[1:]:
        if w(f"{cur} + {p}") <= width:
            cur = f"{cur} + {p}"
        else:
            lines.append(cur)
            cur = f"+ {p}"
    lines.append(cur)
    return "\n".join(f"${t}$" for t in lines if t)


def tex_pixmap(s: str, px: float = 17, colour=None, max_width: int = 900):
    """S typeset by matplotlib's mathtext as a pixmap on a clear ground; None
    when it cannot be typeset."""
    from io import BytesIO

    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from PySide6.QtGui import QPixmap
    if not s:
        return None
    col = colour or theme.hex(theme.colors()["Text"])
    try:
        matplotlib.rcParams["mathtext.fontset"] = "cm"
        fig = Figure(figsize=(max_width / 100, 0.6), dpi=100)
        fig.text(0.5, 0.5, s, fontsize=px * 0.75, color=col, ha="center", va="center",
                 multialignment="center", linespacing=1.6)
        r = sharp_ratio()
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100 * r, transparent=True, bbox_inches="tight", pad_inches=0.04)
    except Exception:  # noqa: BLE001
        return None
    pm = QPixmap()
    pm.loadFromData(buf.getvalue())
    pm.setDevicePixelRatio(r)
    return pm


USERLIB_PREFIX = {"background": "bg_", "peak": "peak_", "continuum": "cont_", "trend": "trend_"}


def userlib_folder():
    """Your own components, one Python file each (the library loads them at start)."""
    from ramansuite.util.perf import settings_folder
    return settings_folder() / "userlib"


def save_user_component(kind, name, expr, defaults, lower, upper):
    """A component as a plugin file: <userlib>/<bg_|peak_|cont_|trend_><name>.py,
    a function of the file's name that returns it. Returns the file."""
    import re
    stem = USERLIB_PREFIX.get(kind, "bg_") + re.sub(r"\W", "_", name)
    nums = lambda a: "[" + ", ".join(repr(float(v)) for v in a) + "]"  # noqa: E731
    text = (f'"""{name}: a {kind} component made with the component builder of RamanSuite."""\n\n'
            "from ramansuite.model import from_expression\n\n\n"
            f"def {stem}():\n"
            f"    return from_expression({kind!r}, {name!r}, {expr!r},\n"
            f"                           defaults={nums(defaults)},\n"
            f"                           lower={nums(lower)},\n"
            f"                           upper={nums(upper)})\n")
    folder = userlib_folder()
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{stem}.py"
    f.write_text(text, encoding="utf-8")
    return f


def sharp_ratio() -> float:
    """How many image pixels to draw per screen point so typeset formulas
    stay sharp: the screen's scaling, twice over, and never under 2."""
    import math

    from PySide6.QtGui import QGuiApplication
    scr = QGuiApplication.primaryScreen()
    dpr = scr.devicePixelRatio() if scr is not None else 1.0
    return float(max(2, math.ceil(2 * dpr)))


# =========================================================================================
#  The custom function builder (FitStage.showCustomComponent, builderPreview,
#  syncParamTable, customComponent)
# =========================================================================================
class ComponentBuilder(QDialog):
    """A component of your own, from a formula: its name and kind; the
    expression, shown as mathematics as it is typed and checked; one row per
    parameter it uses (value and bounds) with a slider each; and the curve it
    draws, live. Add to library makes it one of the components. KIND fixes
    the kind (the Physics stage: "trend")."""

    KINDS = [("Background", "background"), ("Peak", "peak"), ("Continuum", "continuum"), ("Trend", "trend")]

    def __init__(self, parent, *, kind: str = "", x_range=(0, 1000), on_added=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLineEdit, QTableWidget
        self.on_added = on_added
        self.component = None
        self.seen: dict = {}
        self.setWindowTitle("Custom function builder")
        self.setStyleSheet(theme.stylesheet())
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self.resize(1020, 720)
        g = W.vbox(self, margins=(12, 10, 12, 12), spacing=8)

        # ---- its name and kind ----
        top = QWidget()
        top.setFixedHeight(50)
        tg = QGridLayout(top)
        tg.setContentsMargins(0, 0, 0, 0)
        tg.setVerticalSpacing(3)
        tg.setHorizontalSpacing(12)
        tg.addWidget(W.label("Function name", bold=True), 0, 0)
        tg.addWidget(W.label("Category", bold=True), 0, 1)
        self.name = QLineEdit("myBackground")
        tg.addWidget(self.name, 1, 0)
        self.kind = W.combo([k for k, _ in self.KINDS], data=[v for _, v in self.KINDS])
        tg.addWidget(self.kind, 1, 1)
        tg.setColumnStretch(0, 1)               # {'1x', '1x'}
        tg.setColumnStretch(1, 1)
        g.addWidget(top)

        # ---- the expression, as typed and as mathematics ----
        ec = W.Card("Mathematical expression", fold=False, undock=False)
        ec.setFixedHeight(156)
        ec.add_tool("Syntax help", self.syntax, icon="help", tip="How to write the expression")
        ev = W.vbox(ec.body, margins=(10, 8, 10, 6), spacing=4)
        self.expr = QLineEdit("A*exp(-x/tau) + c0")
        f = self.expr.font()
        f.setFamily("Consolas")
        f.setPixelSize(14)
        self.expr.setFont(f)
        self.expr.setFixedHeight(30)
        ev.addWidget(self.expr)
        self.tex = QLabel("")
        self.tex.setAlignment(Qt.AlignCenter)
        ev.addWidget(self.tex, 1)
        self.msg = QLabel("")
        ff = self.msg.font()
        ff.setPixelSize(11)
        self.msg.setFont(ff)
        self.msg.setFixedHeight(18)
        ev.addWidget(self.msg)
        g.addWidget(ec)

        # ---- its parameters, and the curve it draws ----
        mid = QWidget()
        mh = W.hbox(mid, spacing=8)
        pc = W.Card("Parameters", fold=False, undock=False)
        pv = W.vbox(pc.body, margins=(8, 6, 8, 8), spacing=6)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Parameter", "Initial", "Min", "Max"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFixedHeight(132)
        self.table.itemChanged.connect(lambda *_: self.changed(False))
        pv.addWidget(self.table)
        self.tuner = W.ParamTuner(on_change=self.tuned, show_lock=False)
        pv.addWidget(self.tuner, 1)
        mh.addWidget(pc, 100)
        vc = W.Card("Live preview", fold=False, undock=False)
        vv = W.vbox(vc.body, margins=(6, 4, 8, 6), spacing=4)
        self.plot = W.Plot(grid=True)
        vv.addWidget(self.plot, 1)
        xr = QWidget()
        xr.setFixedHeight(26)
        xh = W.hbox(xr, spacing=6)
        xh.addWidget(W.label("Range"))
        self.lo = W.spin(float(x_range[0]), -1e12, 1e12, buttons=False, fn=lambda: self.changed(False))
        self.hi = W.spin(float(x_range[1]), -1e12, 1e12, buttons=False, fn=lambda: self.changed(False))
        self.lo.setFixedWidth(90)
        self.hi.setFixedWidth(90)
        xh.addWidget(self.lo)
        xh.addWidget(W.label("to"))
        xh.addWidget(self.hi)
        xh.addStretch(1)
        vv.addWidget(xr)
        mh.addWidget(vc, 115)
        g.addWidget(mid, 1)

        # ---- add it ----
        row = QWidget()
        row.setFixedHeight(34)
        h = W.hbox(row, spacing=8)
        h.addStretch(1)
        b = W.button("Cancel", self.close)
        b.setFixedWidth(96)
        h.addWidget(b)
        b = W.button("Add to library", lambda: self.build(True), primary=True)
        W.set_icon(b, theme.icon("plus", "on"))
        b.setFixedWidth(140)
        h.addWidget(b)
        g.addWidget(row)

        start = [("A", 500, 0, math.inf), ("tau", 150, 1, math.inf), ("c0", 20, -math.inf, math.inf)]
        if kind:
            W.set_combo(self.kind, kind)
            self.kind.setEnabled(False)
        if kind == "trend":
            self.setWindowTitle("New trend model")
            self.name.setText("myTrend")
            self.expr.setText("w0 - A*exp(-Ea/(8.617e-5*x))")
            start = [("w0", 500, 0, math.inf), ("A", 20, 0, math.inf), ("Ea", 0.05, 0, 5)]
            self.lo.blockSignals(True)
            self.hi.blockSignals(True)
            self.lo.setValue(1)
            self.hi.setValue(300)
            self.lo.blockSignals(False)
            self.hi.blockSignals(False)
        self.set_rows(start)
        # everything follows the formula and the values as they change
        self.expr.textEdited.connect(lambda *_: self.changed(True))
        self.expr.editingFinished.connect(lambda: self.changed(True))
        self.kind.currentIndexChanged.connect(lambda *_: self.changed(False))
        self.changed(True)

    #, the table ------------------------------------------------------------------------
    def set_rows(self, rows) -> None:
        from PySide6.QtWidgets import QTableWidgetItem
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                it = QTableWidgetItem(str(v) if c == 0 else W.tuner_fmt(float(v)) if isinstance(v, (int, float))
                                      else str(v))
                if c == 0:
                    it.setFlags(Qt.ItemIsEnabled)
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)

    def rows(self) -> list:
        out = []
        for r in range(self.table.rowCount()):
            cells = [self.table.item(r, c).text() if self.table.item(r, c) else "" for c in range(4)]
            out.append([cells[0]] + cells[1:])
        return out

    def values(self):
        """(names, values) with values an n x 3 array: initial, min, max (NaN
        where a cell is not a number; inf typed as text works)."""
        rows = self.rows()
        names = [r[0] for r in rows]
        vals = np.array([[W.tuner_number(v) for v in r[1:]] for r in rows], float).reshape(-1, 3)
        return names, vals

    def sync_table(self) -> None:
        """One row per parameter of the formula, in the order the symbols first
        appear, keeping the values of rows that survive, and of every row
        ever shown, so typing t, ta, tau keeps what was entered for tau."""
        from ramansuite.model import symbols_in
        try:
            p = symbols_in(self.expr.text())
        except Exception as e:  # noqa: BLE001
            self.msg.setText(str(e))
            return
        for row in self.rows():
            self.seen[row[0]] = row
        self.set_rows([self.seen.get(k, [k, 1, -math.inf, math.inf]) for k in p])
        self.msg.setText("" if p else "The formula has no parameters yet.")

    #, what follows a change ---------------------------------------------------------------
    def changed(self, retable: bool) -> None:
        if retable:
            self.sync_table()
        self.preview(True)

    def tuned(self, name: str, field: str, v, final: bool) -> None:
        """A parameter's slider or box moved: into the table, and the curve
        follows (the cards are left alone while a slider is held)."""
        names = [r[0] for r in self.rows()]
        if name not in names:
            return
        k = names.index(name)
        col = {"Slide": 1, "Value": 1, "Lower": 2, "Upper": 3}.get(field)
        if col is None:
            return
        self.table.blockSignals(True)
        self.table.item(k, col).setText(W.tuner_fmt(float(v)))
        self.table.blockSignals(False)
        self.preview(field != "Slide" or final)

    def preview(self, cards: bool) -> None:
        """The expression as mathematics, whether it works, and the curve it
        draws over the range."""
        names, vals = self.values()
        pm = tex_pixmap(formula_tex(self.expr.text(), names), 17, max_width=900)
        if pm is not None:
            self.tex.setPixmap(pm)
        else:
            self.tex.setText(self.expr.text())
        ok = bool(names) and bool(np.all(np.isfinite(vals[:, 0])))
        err = ""
        x = y = None
        if ok:
            try:
                from ramansuite.model import from_expression
                c = from_expression(self.kind.currentData(), "preview", self.expr.text(), param_names=names,
                                    defaults=vals[:, 0], lower=np.fmin(vals[:, 1], vals[:, 0]),
                                    upper=np.fmax(vals[:, 2], vals[:, 0]))
                lo, hi = float(self.lo.value()), float(self.hi.value())
                if not hi > lo:
                    hi = lo + 1
                x = np.linspace(lo, hi, 600)
                y = np.asarray(c.eval(vals[:, 0], x), float).ravel()
                if not np.all(np.isfinite(y)):
                    raise ValueError("The expression is not finite everywhere on this range.")
            except Exception as e:  # noqa: BLE001
                ok, err = False, str(e)
        elif not names:
            err = "The expression has no parameters yet."
        else:
            err = "Every initial value must be a number."
        if ok:
            self.msg.setText(f"✓  Valid expression,  {len(names)} {theme.plural(len(names), 'parameter', 'parameters')}")
            self.msg.setStyleSheet("color: #298c4d;")
            self.plot.clear_all()
            self.plot.line(x, y, colour=theme.plot_colors()["accent"], width=2, decimated=False)
            from ramansuite.figures import x_label
            self.plot.labels(W.tex_text(x_label("cm^-1")), "Intensity (a.u.)")
            self.plot.nice_range()
        else:
            self.msg.setText("✗  " + err)
            self.msg.setStyleSheet("color: #bf3326;")
        if cards:
            C = []
            for i, nm in enumerate(names):
                v = vals[i, 0]
                if not math.isfinite(v):
                    continue
                sp = 0.5 * abs(v) or 1.0
                a, b = v - 2 * sp, v + 2 * sp
                if math.isfinite(vals[i, 1]) and vals[i, 1] > a:
                    a = vals[i, 1]
                if math.isfinite(vals[i, 2]) and vals[i, 2] < b:
                    b = vals[i, 2]
                if not b > a:
                    a, b = v - 1, v + 1
                C.append(dict(name=nm, symbol=nm, what="", value=v, lower=vals[i, 1], upper=vals[i, 2],
                              fixed=False, tmin=a, tmax=b))
            self.tuner.update_cards(C)

    def syntax(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(
            self, "Syntax",
            "Write f(x) in MATLAB syntax with x as the variable:\n\n   A*exp(-x/tau) + c0\n"
            "   A./(1 + ((x - xc)/w).^2)\n   a0 + a1*x + a2*x^2\n\nEvery other name is a parameter (a row "
            "of the table). Functions: exp, log, sqrt, sin, cos, tanh, abs, ... * / ^ work element by "
            "element. Greek names (tau, Gamma, ...) are shown as letters.")

    def build(self, register: bool = True):
        """Build the component the window describes and add it to the library."""
        self.msg.setText("")
        names, vals = self.values()
        if not names:
            self.msg.setText("The formula has no parameters yet.")
            return None
        bad = np.argwhere(np.isnan(vals))
        if bad.size:
            r, c = bad[0]
            self.msg.setText(f"{['Value', 'Lower', 'Upper'][c]} of {names[r]} is not a number.")
            return None
        k = np.flatnonzero(vals[:, 1] > vals[:, 2])
        if k.size:
            self.msg.setText(f"Lower is above Upper for {names[k[0]]}.")
            return None
        k = np.flatnonzero((vals[:, 0] < vals[:, 1]) | (vals[:, 0] > vals[:, 2]))
        if k.size:
            self.msg.setText(f"The value of {names[k[0]]} lies outside its bounds.")
            return None
        try:
            from ramansuite.model import from_expression
            c = from_expression(self.kind.currentData(), self.name.text().strip(), self.expr.text(),
                                defaults=vals[:, 0], lower=vals[:, 1], upper=vals[:, 2])
            c.validate()
        except Exception as e:  # noqa: BLE001
            self.msg.setText(str(e))
            return None
        if not register:
            return c
        from ramansuite.model import register as reg
        reg(c)
        # kept as a file in userlib: offered in every project from now on, and
        # can be given to a colleague (customComponent writes a .m file)
        try:
            f = save_user_component(self.kind.currentData(), self.name.text().strip(), self.expr.text(),
                                    vals[:, 0], vals[:, 1], vals[:, 2])
            self.msg.setText(f"Saved as {f.name} in your component library.")
        except OSError as e:
            self.msg.setText(f"Added for this session; it could not be saved: {e}")
        self.component = c
        self.close()
        if self.on_added is not None:
            self.on_added(c)
        return c
