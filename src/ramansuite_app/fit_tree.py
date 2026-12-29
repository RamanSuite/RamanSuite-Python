"""The snapshot window and the Fit tree (SnapshotWindow.m, FitTree.m, and the
branch methods of FitStage.m).

A snapshot keeps the model as it stands, shapes, values, bounds, names,
range, background, weights, to come back to. Fitted over the spectra of
the final fit, a snapshot becomes a branch: its own series, peak tracks,
choice of components and physics, in 03 Fitting/final/branches/<name>.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QItemSelectionModel, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QGridLayout, QInputDialog, QListWidget, QListWidgetItem,
                               QMessageBox, QSplitter, QWidget)

from ramansuite import peaks, physics
from ramansuite.fit import FitCancelled, fit_set
from ramansuite.util import mlab

from . import theme
from . import widgets as W


# =========================================================================================
#  Snapshots
# =========================================================================================
def capture_snapshot(stage, name: str = "") -> int:
    """Keep the fit as it stands under NAME; returns its index."""
    s = stage.s
    if s.model.n_terms == 0:
        raise ValueError("The model is empty; there is nothing to keep.")
    name = name or f"Snapshot {len(s.snapshots) + 1}"
    sp = stage.spectrum_now()
    R = s.fit_result if s.fit_result is not None and sp is not None and \
        s.fit_result.name == sp.name else None
    s.snapshots.append(dict(Name=name, When=datetime.now(), Spectrum=sp.name if sp else "",
                            Model=s.model, PeakNames=dict(s.peak_names),
                            Range=list(stage.fit_range()), Bg=stage.background_rule(),
                            Weights=stage.weights.currentText(), Result=R))
    s.save_snapshots()
    s.say("Snapshot '%s' saved: %d terms, %d parameters.", name, s.model.n_terms, s.model.n_params)
    return len(s.snapshots) - 1


def restore_snapshot(stage, k: int) -> None:
    s = stage.s
    S = s.snapshots[k]
    stage.model_before = s.model
    s._last_push = 0
    s.model = S["Model"]
    s.peak_names.update(S.get("PeakNames") or {})
    r = S.get("Range") or [math.nan, math.nan]
    if all(math.isfinite(v) for v in r):
        stage.lo.setValue(r[0])
        stage.hi.setValue(r[1])
    W.set_combo(stage.bg_rule, S.get("Bg", "free"))
    W.set_combo(stage.weights, S.get("Weights", "none"))
    sp = stage.spectrum_now()
    R = S.get("Result")
    s.fit_result = R if R is not None and sp is not None and R.name == sp.name else None
    stage.refresh_grid()
    stage.refresh_plot()
    s.say("Snapshot '%s' restored. Undo in the Snapshots window goes back to what was there.", S["Name"])


def snapshot_stats(stage, ks) -> pd.DataFrame:
    """How well each snapshot fits the spectrum on screen, measured the same
    way for all: R², RMSE and AIC over its own range."""
    sp = stage.spectrum_now()
    rows = []
    for k in ks:
        S = stage.s.snapshots[k]
        r = dict(Snapshot=S["Name"], R2=math.nan, RMSE=math.nan, AIC=math.nan, FreeParams=math.nan)
        if sp is not None:
            lo, hi = S["Range"]
            m = (sp.x >= lo) & (sp.x <= hi) & np.isfinite(sp.y)
            if m.sum() >= 3:
                x, y = sp.x[m], sp.y[m]
                M = S["Model"]
                yf = M.eval(M.start(), x)
                sse = float(np.sum((y - yf) ** 2))
                n = y.size
                nf = int(np.count_nonzero(~M.fixed()))
                r.update(R2=1 - sse / float(np.sum((y - np.mean(y)) ** 2)), RMSE=math.sqrt(sse / n),
                         AIC=n * math.log(sse / n) + 2 * nf, FreeParams=nf)
        rows.append(r)
    return pd.DataFrame(rows)


def side_by_side(stage, ks) -> pd.DataFrame:
    """The peaks only: xc and width, one row per peak, each snapshot beside the others."""
    S = [stage.s.snapshots[k] for k in ks]

    def pick(M, lab, q):
        try:
            return float(M.start()[M.param_names.index(f"{lab}.{q}")])
        except ValueError:
            return math.nan

    labs, pos = [], []
    for sn in S:
        M = sn["Model"]
        for t, pk in zip(M.labels, M.kind_mask("peak")):
            if pk and t not in labs:
                labs.append(t)
                pos.append(pick(M, t, "xc"))
    o = np.argsort(np.nan_to_num(pos, nan=np.inf), kind="stable")
    labs = [labs[i] for i in o]
    T = pd.DataFrame({"Peak": [stage.s.peak_name(t) for t in labs]})
    for q in ("xc", "w"):
        for i, sn in enumerate(S, start=1):
            T[f"{q} · S{i}"] = [pick(sn["Model"], t, q) if t in sn["Model"].labels else math.nan
                                for t in labs]
    return T


LINES = [(0.000, 0.447, 0.741), (0.850, 0.325, 0.098), (0.929, 0.694, 0.125), (0.494, 0.184, 0.556),
         (0.466, 0.674, 0.188), (0.301, 0.745, 0.933), (0.635, 0.078, 0.184)]


def _param_label(q: str) -> str:
    """Theme.paramLabel: the centre reads x_c on screen."""
    return "x_c" if q == "xc" else q


class SnapshotWindow(QDialog):
    """Saved versions of the fit: keep, restore, undo, compare (SnapshotWindow.m).

    On top the snapshots, their actions in the card's header, and a name to
    save the fit as it stands under; under them the chosen snapshots drawn
    on the spectrum on screen, and their fit quality and peaks side by side."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.stage = app.stages["fit"]
        self.setWindowTitle("Fit snapshots")
        self.resize(1180, 640)
        g = QGridLayout(self)
        g.setContentsMargins(10, 10, 10, 10)
        g.setSpacing(8)
        g.setColumnStretch(0, 125)
        g.setColumnStretch(1, 100)
        self.grid = g
        # ---- the snapshots, their actions in the header ----
        sc = W.Card("Snapshots", fold=False, undock=False)
        sc.add_tool("", self.restore, icon="reset",
                    tip="Restore: put the selected snapshot back into the Fit panel")
        sc.add_tool("", self.compare, icon="compare",
                    tip="Compare the selected snapshots (Ctrl+click several) on the spectrum on screen")
        sc.add_tool("", self.undo, icon="undo", tip="Undo the last fit (or restore)")
        sc.add_tool("", self.remove, icon="delete", tip="Delete the selected")
        sc.add_tool("", self.stage.show_fit_tree, icon="tree",
                    tip="Fit tree: each snapshot fitted over the same spectra as a branch")
        self.snap_card = sc
        L = W.vbox(sc.body, margins=(8, 8, 8, 4), spacing=6)
        q = W.hbox(spacing=6)
        self.name = W.line_edit(placeholder="Name, e.g. 3 Lorentzians + linear",
                                tip="A name for the fit as it is now")
        self.name.setFixedWidth(360)
        self.name.returnPressed.connect(self.save)
        q.addWidget(self.name)
        q.addWidget(W.button("Save current", self.save, primary=True,
                             tip="Keep the fit as it is now: shapes, values, bounds, names, range, "
                                 "background and weights"))
        q.addStretch(1)
        L.addLayout(q)
        self.list = W.Table(editable=("Name",), fit_rows=False)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setToolTip("Double-click a name to rename. Ctrl+click to choose several. "
                             "R² is the snapshot's own fit.")
        self.list.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.list.model_.edited.connect(self.rename)
        self.list.selectionModel().selectionChanged.connect(lambda *_: self.compare_selected())
        L.addWidget(self.list, 1)
        g.addWidget(sc, 0, 0, 1, 2)
        # ---- the comparison and the numbers side by side ----
        pc = W.Card("Comparison", fold=False, undock=False)
        self.plot = W.Plot(grid=True)
        W.vbox(pc.body, margins=(4, 4, 4, 4)).addWidget(self.plot)
        g.addWidget(pc, 1, 0)
        tc = W.Card("Side by side", fold=False, undock=False)
        tv = W.vbox(tc.body, margins=(0, 0, 0, 0), spacing=2)
        self.quality = W.InfoPanel()
        self.quality.setFixedHeight(96)
        tv.addWidget(self.quality)
        self.table = W.Table(fit_rows=False)
        self.table.setProperty("html", True)
        self.table.setProperty("empty", "Pick snapshots to compare")
        W.TableTools(self.table, title="Side by side", app=app, card=tc, pop_out=True)
        tv.addWidget(self.table, 1)
        g.addWidget(tc, 1, 1)
        g.setRowStretch(1, 1)
        self.refresh()
        # something to look at from the start: every snapshot (up to four)
        n = len(self.app.session.snapshots)
        if n:
            self.select(range(min(n, 4)))

    # ---- the list -------------------------------------------------------------------------
    def refresh(self) -> None:
        S = self.app.session.snapshots
        rows = []
        for s in S:
            w = s.get("When")
            R = s.get("Result")
            r2 = (R.gof or {}).get("R2", math.nan) if R is not None else math.nan
            rows.append({"Name": s["Name"],
                         "Saved": f"{w:%d %b %H:%M}" if isinstance(w, datetime) else "",
                         "Spectrum": s.get("Spectrum", ""),
                         "Peaks": int(np.count_nonzero(s["Model"].kind_mask("peak"))),
                         "R²": f"{r2:.5f}" if math.isfinite(r2) else "-"})
        self.list.blockSignals(True)
        self.list.set_frame(pd.DataFrame(rows, columns=["Name", "Saved", "Spectrum", "Peaks", "R²"]))
        self.list.blockSignals(False)
        self.list.setColumnWidth(1, 110)
        self.list.setColumnWidth(3, 60)
        # the list's card as tall as its rows (2 to 8, scrolling after)
        n = len(S)
        self.snap_card.setFixedHeight(round(34 + 8 + 30 + 6 + 28 + min(max(n, 2), 8) * 23.5 + 18))

    def select(self, ks) -> None:
        sm = self.list.selectionModel()
        sm.clearSelection()
        for k in ks:
            sm.select(self.list.model_.index(k, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)

    def selected(self) -> list[int]:
        n = len(self.app.session.snapshots)
        return [k for k in self.list.selected_rows() if 0 <= k < n]

    def compare_selected(self) -> None:
        """Picking rows compares them at once."""
        if self.selected():
            self.compare()

    def save(self) -> None:
        try:
            capture_snapshot(self.stage, self.name.text().strip())
        except ValueError as e:
            QMessageBox.warning(self, "Nothing to save", str(e))
            return
        self.name.clear()
        self.refresh()
        self.select([len(self.app.session.snapshots) - 1])

    keep = save

    def restore(self) -> None:
        k = self.selected()
        if len(k) != 1:
            QMessageBox.information(self, "Restore", "Select one snapshot to restore.")
            return
        restore_snapshot(self.stage, k[0])

    def undo(self) -> None:
        self.stage.reset_model_values()

    def remove(self) -> None:
        k = self.selected()
        if not k:
            return
        if self.app.interactive:
            b = QMessageBox.warning(self, "Delete", f"Delete {len(k)} snapshot(s)?",
                                    QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if b != QMessageBox.Yes:
                return
        for i in reversed(k):
            del self.app.session.snapshots[i]
        self.app.session.save_snapshots()
        self.refresh()

    def rename(self, r: int, col: str, new, _old) -> None:
        S = self.app.session.snapshots
        if col != "Name" or r >= len(S) or not str(new).strip():
            return
        S[r]["Name"] = str(new).strip()
        self.app.session.save_snapshots()

    # ---- the comparison --------------------------------------------------------------------
    def compare(self, ks=None) -> pd.DataFrame:
        """The chosen snapshots on the spectrum now on screen."""
        ks = self.selected() if ks is None else list(ks)
        if not ks:
            if self.app.interactive:
                QMessageBox.information(self, "Compare",
                                        "Select the snapshots to compare (Ctrl+click for several).")
            return pd.DataFrame()
        p = self.plot
        p.clear_all()
        p.drop_legend()
        sp = self.stage.spectrum_now()
        if sp is None:
            p.setTitle("No spectrum on screen")
            return pd.DataFrame()
        p.add_legend()
        S = [self.app.session.snapshots[k] for k in ks]
        lo = min(s["Range"][0] for s in S)
        hi = max(s["Range"][1] for s in S)
        m = (sp.x >= lo) & (sp.x <= hi)
        p.line(sp.x[m], sp.y[m], colour=(140, 145, 158), width=0, symbol="o", symbol_size=3,
               name=sp.name)
        for i, s in enumerate(S):
            a, b = s["Range"]
            if not (math.isfinite(a) and math.isfinite(b)):
                a, b = float(np.min(sp.x)), float(np.max(sp.x))
            x = np.linspace(a, b, 800)
            c = tuple(int(round(255 * v)) for v in LINES[i % len(LINES)])
            p.line(x, s["Model"].eval(s["Model"].start(), x), colour=c, width=1.8, name=s["Name"],
                   decimated=False)
        from ramansuite.figures import x_label
        p.labels(W.tex_text(x_label(sp.x_unit)), "Intensity")
        p.setTitle(f"Snapshots on {sp.name}")
        p.nice_range()
        T = self.side_by_side(ks)
        self.table.set_frame(T)
        return T

    def side_by_side(self, ks) -> pd.DataFrame:
        """Fit quality as tiles, R² and AIC on the spectrum on screen, the
        best (lowest AIC) marked, and the peaks only: x_c and width, each
        snapshot beside the others."""
        st = snapshot_stats(self.stage, ks)
        S = [self.app.session.snapshots[k] for k in ks]
        n = len(S)
        aic = st["AIC"].astype(float).to_numpy()
        best = int(np.nanargmin(aic)) if np.isfinite(aic).any() else -1
        I = W.InfoPanel.item
        its = []
        for i in range(n):
            tag, kind = f"S{i + 1}  {S[i]['Name']}", ""
            if n > 1 and i == best:
                kind, tag = "good", tag + "  · best"
            r = st.iloc[i]
            its.append(I(tag, f"R² {r['R2']:.4f}   AIC {r['AIC']:.0f}", kind,
                         f"RMSE {r['RMSE']:.4g}, {r['FreeParams']:.0f} free parameters"))
        self.quality.update([W.InfoPanel.section("Fit quality", its, cols=min(n, 3))])
        self.quality.setFixedHeight(34 + 50 * math.ceil(n / 3) + 6)
        T = side_by_side(self.stage, ks)
        T.columns = ["Peak"] + [f"{_param_label(c.split(' · ')[0])} · {c.split(' · ')[1]}"
                                for c in T.columns[1:]]
        for c in T.columns[1:]:
            T[c] = [float(f"{v:.4g}") if np.isfinite(v) else math.nan for v in T[c]]
        return T


# =========================================================================================
#  Branches
# =========================================================================================
def fit_branch(app, name: str) -> dict:
    """Fit snapshot NAME over the spectra of the final fit, each seeded from
    the one before, and keep it as a branch."""
    s = app.session
    stage = app.stages["fit"]
    S = next((x for x in s.snapshots if x["Name"] == name), None)
    if S is None:
        raise ValueError(f"There is no snapshot called '{name}'.")
    Wset = stage.source_set()
    if Wset is None or Wset.n_spectra == 0:
        raise ValueError("Load the spectra first.")
    idx = np.arange(Wset.n_spectra)
    F0 = s.final_fits
    if F0 is not None and len(F0.ok) == Wset.n_spectra and np.any(F0.ok):
        idx = np.flatnonzero(F0.ok)
    for v in ("Temperature", "Pressure", "Field", "Time"):
        if v in Wset.vars:
            o = np.argsort(Wset.meta[v].to_numpy(float)[idx], kind="stable")
            idx = idx[o]
            break
    dlg, mon = stage._progress(f"Fitting the branch '{name}'", name)
    prep = (lambda M, x, y: stage.prepare_model(M, x, y)) if stage.bounds.currentData() == "data" else None
    try:
        F = fit_set(Wset, S["Model"], range=tuple(S["Range"]), weights=S["Weights"] or "none",
                    solver=stage.solver.currentText(), multi_start=stage.starts.value(),
                    background=S["Bg"] or "free", order=idx, seed="previous", monitor=mon,
                    prepare=prep)
    finally:
        dlg.close()
    K = peaks.track(F)
    B = dict(Name=name, When=datetime.now(), Model=S["Model"], Range=list(S["Range"]), Bg=S["Bg"],
             Weights=S["Weights"], Series=F, Tracks=K, Use=list(K.terms), Physics=None)
    i = s.branch_index(name)
    if i is None:
        s.branches.append(B)
    else:
        s.branches[i] = B
    s.save_branch(name)
    s.say("Branch '%s': %d of %d spectra fitted.", name, F.n_fitted, idx.size)
    return B


def branch_physics(app, K, terms, quantity: str, model: str):
    """The anharmonic fit of each chosen component of one node: a row of
    constants per component, and the points and curve to draw."""
    rows, curves = [], []
    for t in terms:
        c = dict(term=t, x=np.zeros(0), y=np.zeros(0), e=np.zeros(0), xf=np.zeros(0),
                 yf=np.zeros(0), ok=False, msg="")
        try:
            c["x"], c["y"], c["e"], _ = K.curve(t, quantity)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                R, p = physics.anharmonic(K, t, quantity, model=model)
            xf = np.linspace(np.min(c["x"]), np.max(c["x"]), 200)
            c.update(xf=xf, yf=R.eval(xf), ok=True)
            r = dict(Peak=t, Name=app.session.peak_name(t), Quantity=quantity, Model=model)
            r.update({k: v for k, v in p.items() if k != "Range" and isinstance(v, (int, float))})
            rows.append(r)
        except Exception as e:  # noqa: BLE001
            c["msg"] = str(e)
        curves.append(c)
    return pd.DataFrame(rows), curves


class TreeDiagram(QWidget):
    """The fits as a tree, drawn as TreeDiagram.m draws its SVG: one row of
    30 px per node, 24 px of indent per level, a curved link from parent to
    child, a dot (filled: fitted; dashed: not yet), the node on show on a
    tinted bar, and its peaks as chips under it, click one to use it or not.

    NODE: dict(id, label, kind "root"|"branch"|"todo", sub, tip, chips, children);
    a chip: dict(label, term, on, tip)."""

    ROW, IND, PADX, PADY = 30, 24, 16, 20

    def __init__(self, on_select=None, on_toggle=None, on_fit=None, parent=None):
        super().__init__(parent)
        self.on_select, self.on_toggle, self.on_fit = on_select, on_toggle, on_fit
        self.root, self.sel = None, ""
        self._hits: list = []           # (rect, what, node, chip)
        self.setMouseTracking(True)
        self.setMinimumHeight(60)

    @staticmethod
    def node(id_, label, kind, *, sub="", tip="", chips=(), children=()):
        return dict(id=id_, label=label, kind=kind, sub=sub, tip=tip, chips=list(chips),
                    children=list(children))

    @staticmethod
    def chip(label, term, on=True, tip=""):
        return dict(label=label, term=term, on=on, tip=tip)

    def update(self, root=None, sel: str = "") -> None:  # noqa: A003 (TreeDiagram.update)
        self.root, self.sel = root, sel
        self.repaint()

    def _layout(self, width):
        nodes, links = [], []
        y = [self.PADY]

        def lay(n, dep):
            n["x"], n["y"] = self.PADX + dep * self.IND, y[0]
            y[0] += self.ROW
            n["cl"] = []
            if n.get("chips"):
                x0 = n["x"] + 14
                avail = max(170, width - x0 - 18)
                cx, cy = 0, y[0] - 6
                fm = self.fontMetrics()
                for c in n["chips"]:
                    w = fm.horizontalAdvance(str(c["label"])) + 26
                    if cx > 0 and cx + w > avail:
                        cx, cy = 0, cy + 25
                    n["cl"].append((c, x0 + cx, cy, w))
                    cx += w + 6
                y[0] = cy + 25 + 4
            nodes.append(n)
            for ch in n.get("children", []):
                links.append((n, ch))
                lay(ch, dep + 1)

        if self.root is not None:
            lay(self.root, 0)
        return nodes, links, y[0] + 6

    def sizeHint(self):  # noqa: N802
        return QSize(280, 200)

    def paintEvent(self, ev):  # noqa: N802 (Qt's name)
        from PySide6.QtGui import QFont, QPainter, QPainterPath, QPen
        c = theme.colors()
        H = lambda k: QColor(theme.hex(c[k]))  # noqa: E731
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), H("Card"))
        self._hits = []
        if self.root is None:
            p.end()
            return
        nodes, links, need = self._layout(self.width())
        if self.minimumHeight() != need:
            self.setMinimumHeight(need)
        p.setPen(QPen(H("Line"), 1.4))
        p.setBrush(Qt.NoBrush)
        for a, b in links:
            r = 7
            path = QPainterPath()
            path.moveTo(a["x"], a["y"] + 6)
            path.lineTo(a["x"], b["y"] - r)
            path.quadTo(a["x"], b["y"], a["x"] + r, b["y"])
            path.lineTo(b["x"] - 6, b["y"])
            p.drawPath(path)
        f = QFont(theme.font())
        for n in nodes:
            kind = n["kind"]
            sel = n["id"] == self.sel
            r = 7.5 if kind == "root" else 6.2
            bar = QRectF(n["x"] - r - 5, n["y"] - 12, max(160, self.width() - n["x"] - 6), 24)
            if sel:
                p.setPen(Qt.NoPen)
                p.setBrush(H("Tint"))
                p.drawRoundedRect(bar, 6, 6)
            if kind == "todo":
                pen = QPen(H("AccentDark") if sel else H("Muted"), 3.2 if sel else 1.6)
                pen.setDashPattern([3 / pen.widthF(), 2 / pen.widthF()])
                p.setPen(pen)
                p.setBrush(H("Card"))
            else:
                p.setPen(QPen(H("AccentDark"), 3.2 if sel else 1.6))
                p.setBrush(H("Accent"))
            p.drawEllipse(QPointF(n["x"], n["y"]), r, r)
            f.setPixelSize(14 if kind == "root" else 13)
            f.setBold(kind == "root" or sel)
            p.setFont(f)
            p.setPen(H("AccentDark") if sel else H("Text"))
            x = n["x"] + r + 7
            p.drawText(QPointF(x, n["y"] + 4), n["label"])
            x += p.fontMetrics().horizontalAdvance(n["label"]) + 6
            if n.get("sub"):
                f.setPixelSize(11)
                f.setBold(False)
                p.setFont(f)
                p.setPen(H("Muted"))
                p.drawText(QPointF(x, n["y"] + 4), n["sub"])
            self._hits.append((bar, "node", n, None))
            f.setPixelSize(12)
            f.setBold(False)
            p.setFont(f)
            for ch, cx, cy, w in n["cl"]:
                on = ch.get("on", True)
                rect = QRectF(cx, cy - 10, w, 20)
                p.setPen(QPen(H("Line"), 1))
                p.setBrush(H("Card"))
                p.drawRoundedRect(rect, 10, 10)
                p.setPen(QPen(H("Accent"), 1.4))
                p.setBrush(H("Accent") if on else H("Card"))
                p.drawEllipse(QPointF(cx + 11, cy), 3.6, 3.6)
                ff = QFont(f)
                ff.setStrikeOut(not on)
                p.setFont(ff)
                p.setPen(H("Text") if on else H("Muted"))
                p.drawText(QPointF(cx + 20, cy + 4), str(ch["label"]))
                p.setFont(f)
                self._hits.append((rect, "chip", n, ch))
        p.end()

    def _hit(self, pos):
        for rect, what, n, ch in reversed(self._hits):     # chips are drawn last, so first
            if rect.contains(QPointF(pos)):
                return what, n, ch
        return None, None, None

    def mouseMoveEvent(self, ev):  # noqa: N802
        what, n, ch = self._hit(ev.position())
        self.setCursor(Qt.PointingHandCursor if what else Qt.ArrowCursor)
        self.setToolTip((ch.get("tip") or ch["label"]) if what == "chip" else
                        (n.get("tip") or (n["label"] + ("  " + n["sub"] if n.get("sub") else "")))
                        if what == "node" else "")

    def mousePressEvent(self, ev):  # noqa: N802
        what, n, ch = self._hit(ev.position())
        if what == "chip" and self.on_toggle:
            self.on_toggle(n["id"], ch["term"])
        elif what == "node" and self.on_select:
            self.on_select(n["id"])

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        what, n, _ = self._hit(ev.position())
        if what == "node" and n["kind"] == "todo" and self.on_fit:
            self.on_fit(n["id"])


class FitTree(QDialog):
    """The final fit and its branches, side by side (FitTree.m).

    For the node picked: what it is, its components (each used or not), every
    parameter of the components in use, spectrum by spectrum, and the physics
    of the components in use, previewed in one click and saved into the
    node's own folder. Every node keeps its own choice and its own physics."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.s = app.session
        self.sel = ""            # "" = the final fit; else a snapshot's name
        self.last: dict = {}     # the last physics preview, per node
        self.comparing = False
        self.setWindowTitle("Fit tree")
        self.resize(1440, 840)
        c = theme.colors()
        g = QGridLayout(self)
        g.setContentsMargins(10, 10, 10, 10)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(8)
        g.setColumnMinimumWidth(0, 300)
        g.setColumnStretch(1, 12)
        g.setColumnStretch(2, 10)
        g.setRowStretch(0, 1)

        # ---- the tree ----
        tc = W.Card("Fits", fold=False, undock=False)
        tc.setFixedWidth(300)
        tc.add_tool("", self.fit_selected, icon="run", tip="Fit this snapshot over the spectra of the final fit")
        tc.add_tool("", self.fit_all, icon="batch", tip="Fit every snapshot that is not a branch yet")
        tc.add_tool("", self.open_folder, icon="project", tip="Open this node's folder")
        self.tree = TreeDiagram(on_select=self.pick, on_toggle=self.toggle, on_fit=self.fit_node)
        W.vbox(tc.body).addWidget(W.scroller(self.tree))
        g.addWidget(tc, 0, 0)

        # ---- the node: what it is, its components, its parameters ----
        mid = QWidget()
        mv = W.vbox(mid, spacing=8)
        self.info_card = W.Card("Final fit", fold=False, undock=False)
        self.info_card.setFixedHeight(176)
        self.info = W.InfoPanel(on_action=self.on_action)
        W.vbox(self.info_card.body).addWidget(self.info)
        mv.addWidget(self.info_card)
        self.comp_card = cc = W.Card("Components", fold=False, undock=False)
        cc.add_tool("", lambda: self.use_all(True), icon="check-all", tip="Use every component")
        cc.add_tool("", lambda: self.use_all(False), icon="uncheck-all", tip="Use none")
        self.comp = W.Table(pd.DataFrame(columns=COMP_COLS), fit_rows=False)
        self.comp.setProperty("html", True)
        self.comp.setProperty("stretch", "Peak")
        self.comp.setProperty("empty", "Not fitted yet")
        self.comp.model_.edited.connect(self.on_use)
        W.vbox(cc.body).addWidget(self.comp)
        cc.setFixedHeight(150)
        mv.addWidget(cc)
        pc = W.Card("Parameters", fold=False, undock=False)
        self.params = W.Table(fit_rows=False)
        self.params.setProperty("html", True)
        self.params.setProperty("empty", "No components in use")
        W.vbox(pc.body).addWidget(self.params)
        W.TableTools(self.params, app=app, card=pc, title="Parameters", pop_out=True)
        mv.addWidget(pc, 1)
        g.addWidget(mid, 0, 1)

        # ---- the physics of the node, or the branches compared ----
        ph = W.Card("Physics", fold=False, undock=False)
        self.phys_card = ph
        self.btn_mode = ph.add_tool("Compare", self.set_mode, icon="compare",
                                    tip="Compare the branches over the whole series: a peak's position, "
                                        "width or height, or R², branch beside branch")
        self.btn_preview = ph.add_tool("Preview", self.preview, icon="physics", primary=True,
                                       tip="Fit the components in use against the series variable")
        self.btn_save = ph.add_tool("", self.save_physics, icon="save",
                                    tip="Save this physics into the node's folder (physics/)")
        host = W.vbox(ph.body, margins=(6, 6, 6, 6), spacing=6)
        # one node's physics
        self.phys_w = QWidget()
        pv = W.vbox(self.phys_w, spacing=6)
        q = W.hbox(spacing=8)
        q.addWidget(W.label("Of"))
        self.qty = W.combo(["Position", "Width (FWHM)"], data=["Centre", "FWHM"])
        q.addWidget(self.qty, 1)
        q.addWidget(W.label("Model"))
        self.model = W.combo(["Klemens (3-phonon)", "Balkanski (3+4)"], data=["klemens", "balkanski"])
        q.addWidget(self.model, 1)
        pv.addLayout(q)
        self.plot = W.Plot(grid=True)
        pv.addWidget(self.plot, 1)
        self.phys = W.InfoPanel()
        self.phys.setFixedHeight(170)
        pv.addWidget(W.scroller(self.phys))
        host.addWidget(self.phys_w, 1)
        # the branches compared
        self.cmp_w = QWidget()
        cv = W.vbox(self.cmp_w, spacing=6)
        q = W.hbox(spacing=8)
        q.addWidget(W.label("Of"))
        self.cmp_qty = W.combo(["Position (x_c)", "Width (FWHM)", "Height", "R² per spectrum"],
                               data=["Centre", "FWHM", "Height", "R2"], fn=self.draw_compare)
        q.addWidget(self.cmp_qty, 1)
        self.peak_label = W.label("Peak")
        q.addWidget(self.peak_label)
        self.peak = W.combo(["-"], data=[""], fn=self.draw_compare,
                            tip="A peak of the node on show; in the other branches the peak nearest to "
                                "it in position is taken")
        q.addWidget(self.peak, 1)
        cv.addLayout(q)
        self.cmp_plot = W.Plot(grid=True)
        cv.addWidget(self.cmp_plot, 1)
        self.cmp_info = W.InfoPanel()
        self.cmp_info.setFixedHeight(120)
        cv.addWidget(W.scroller(self.cmp_info))
        self.cmp_w.setVisible(False)
        host.addWidget(self.cmp_w, 1)
        g.addWidget(ph, 0, 2)

        # ---- foot ----
        self.path = W.ElidedLabel("") if hasattr(W, "ElidedLabel") else W.label("")
        self.path.setStyleSheet(f"color: {theme.hex(c['Muted'])};")
        g.addWidget(self.path, 1, 0, 1, 2)
        b = W.button("Close", self.reject)
        b.setFixedWidth(90)
        foot = W.hbox()
        foot.addStretch(1)
        foot.addWidget(b)
        g.addLayout(foot, 1, 2)
        self.refresh_tree()
        self.show_node("")

    #, the tree -------------------------------------------------------------------------
    def node_data(self, name: str):
        """(tracks, model, series, components in use) of a node."""
        if not name:
            F = self.s.final_fits
            if F is None:
                return None, None, None, []
            K = self.s.tracks
            if K is None:
                try:
                    K = peaks.track(F)
                except Exception:  # noqa: BLE001
                    return None, None, None, []
            use = list(self.s.root_choice.get("Use") or []) or list(K.terms)
            return K, F.template, F, [t for t in use if t in K.terms]
        i = self.s.branch_index(name)
        if i is None:
            return None, None, None, []
        B = self.s.branches[i]
        K = B["Tracks"]
        return K, B["Model"], B["Series"], [t for t in B["Use"] if t in K.terms]

    def node_sub(self, name: str, n_fitted: int) -> str:
        """"22  ·  3 of 5 peaks", what a node holds."""
        K, _, _, use = self.node_data(name)
        s = str(n_fitted)
        if K is not None:
            n = len(K.terms)
            s += f"  ·  {n} peaks" if len(use) == n else f"  ·  {len(use)} of {n} peaks"
        return s

    def comp_chips(self, name: str) -> list:
        """The peaks of the node on show, as chips on its row."""
        if name != self.sel:
            return []
        K, _, _, use = self.node_data(name)
        if K is None:
            return []
        return [TreeDiagram.chip(self.s.peak_name(t), t, t in use,
                                 "In use: click to leave it out" if t in use else "Left out: click to use it")
                for t in K.terms]

    def refresh_tree(self) -> None:
        N = TreeDiagram.node
        kids = []
        for S in self.s.snapshots:
            nm = S["Name"]
            i = self.s.branch_index(nm)
            if i is None:
                kids.append(N(nm, nm, "todo", sub="not fitted",
                              tip=f"{nm}: not fitted yet. Double-click to fit it over the spectra of the "
                                  "final fit."))
            else:
                kids.append(N(nm, nm, "branch", sub=self.node_sub(nm, self.s.branches[i]["Series"].n_fitted),
                              chips=self.comp_chips(nm)))
        F = self.s.final_fits
        if F is None:
            root = N("", "Final fit", "todo", sub="not saved yet", children=kids,
                     tip="Save a final fit in the Fit stage (Final save)")
        else:
            root = N("", "Final fit", "root", sub=self.node_sub("", F.n_fitted), chips=self.comp_chips(""),
                     children=kids)
        self.tree.update(root, self.sel)

    def pick(self, name) -> None:
        self.show_node(name)

    def toggle(self, name, term) -> None:
        """A peak chip clicked: in use, or not."""
        if (name or "") != self.sel:
            self.show_node(name)
        K, _, _, use = self.node_data(self.sel)
        if K is None:
            return
        use = [u for u in use if u != term] if term in use else use + [term]
        self.set_use([t for t in K.terms if t in use])

    def show_node(self, name: str) -> None:
        """Fill the right-hand side for node NAME."""
        self.sel = name or ""
        self.refresh_tree()
        K, M, F, use = self.node_data(self.sel)
        I = W.InfoPanel.item
        self.info_card.set_title(self.sel or "Final fit")
        folder = self.s.branch_folder(self.sel, create=False)
        self.path.setText(str(folder or ""))
        self.path.setToolTip(str(folder or ""))
        if K is None:
            act, key = ("Fit this branch", "fit") if self.sel else ("", "")
            note = "Not fitted yet" if self.sel else "No final fit saved yet (Fit stage: Final save)"
            self.info.update([W.InfoPanel.section("Branch", [], note=note, action=act, key=key)])
            self.comp.set_frame(pd.DataFrame(columns=COMP_COLS))
            self.params.set_frame(pd.DataFrame())
            self.draw_physics(None, [])
            return
        G = F.gof_table()
        r2 = float(np.nanmedian(G["R2"].to_numpy(float))) if len(G) else math.nan
        rng = "%.0f - %.0f" % tuple(F.range) if F.range is not None and all(
            math.isfinite(v) for v in F.range) else "all"
        nok = len(F.ok)
        items = [I("Spectra", f"{F.n_fitted} / {nok}", "good" if F.n_fitted == nok else "warn"),
                 I("Components", f"{len(use)} of {len(K.terms)} used", "accent"),
                 I("Median R²", f"{r2:.4f}", "good" if r2 > 0.98 else "warn"),
                 I("Range (cm⁻¹)", rng, "muted"),
                 I("Terms", ", ".join(M.labels) if M is not None else "", "muted")]
        self.info.update([W.InfoPanel.section("Root" if not self.sel else "Branch", items,
                                              action="Open folder", key="open", cols=3)])
        self.fill_components(K, use)
        self.fill_params(K, use)
        L = self.last.get(self.sel or "root")
        if L is not None:
            self.draw_physics(L["T"], L["curves"], K)
        else:
            self.draw_physics(None, [])
        if self.comparing:                  # compared from the node now on show
            self.fill_compare_peaks()
            self.draw_compare()

    def fill_components(self, K, use) -> None:
        D = K.data
        rows = []
        for t in K.terms:
            r = D["Term"].astype(str).to_numpy() == t
            rows.append({"Use": t in use, "Peak": self.s.peak_name(t),
                         "Shape": str(D["Component"][r].iloc[0]) if r.any() and "Component" in D else "",
                         "x_c": round(float(np.nanmedian(D["Centre"][r])), 2) if "Centre" in D else math.nan,
                         "FWHM": round(float(np.nanmedian(D["FWHM"][r])), 2) if "FWHM" in D else math.nan})
        self._terms = list(K.terms)
        self.comp.set_frame(pd.DataFrame(rows, columns=COMP_COLS), editable=["Use"])
        # the card as tall as its components: no empty box, no scroll for the usual handful
        self.comp_card.setFixedHeight(int(min(34 + 44 + max(len(rows), 1) * 30 + 52, 360) * 0.75))

    def fill_params(self, K, use) -> None:
        D = K.data
        keep = [c for c in ["Name", K.var, "Term", "Centre", "Centre_err", "FWHM", "FWHM_err", "Height",
                            "Height_err", "Area", "Area_err"] if c and c in D.columns]
        P = D.loc[D["Term"].astype(str).isin(use), keep].copy()
        if "Term" in P:
            P["Term"] = [self.s.peak_name(t) for t in P["Term"]]
        for v in P.columns:
            if pd.api.types.is_float_dtype(P[v]):
                P[v] = [float("%.4g" % x) if math.isfinite(x) else x for x in P[v]]
        self.params.set_frame(P.reset_index(drop=True))

    #, components in use ----------------------------------------------------------------
    def on_use(self, row, col, new, old) -> None:
        K, _, _, use = self.node_data(self.sel)
        if K is None:
            return
        t = self._terms[row]
        use = [u for u in use if u != t] + ([t] if new else [])
        self.set_use([u for u in K.terms if u in use])

    def use_all(self, on: bool) -> None:
        K, _, _, _ = self.node_data(self.sel)
        if K is not None:
            self.set_use(list(K.terms) if on else [])

    def set_use(self, use) -> None:
        """This node's components in use, its own, saved with it."""
        if not self.sel:
            self.s.root_choice["Use"] = list(use)
        else:
            self.s.branches[self.s.branch_index(self.sel)]["Use"] = list(use)
        self.s.save_branch(self.sel)
        self.show_node(self.sel)

    def on_action(self, key) -> None:
        if key == "fit":
            self.fit_selected()
        elif key == "open":
            self.open_folder()

    #, fitting the branches ---------------------------------------------------------------
    def fit_node(self, name) -> None:
        self.sel = name or ""
        self.fit_selected()

    def fit_selected(self) -> None:
        if not self.sel:
            QMessageBox.information(self, "Final fit", "The final fit is made in the Fit stage (Final save). "
                                    "Pick a snapshot to fit it as a branch.")
            return
        self.fit_one(self.sel)
        self.show_node(self.sel)

    def fit_all(self) -> None:
        todo = [S["Name"] for S in self.s.snapshots if self.s.branch_index(S["Name"]) is None]
        if not todo:
            self.s.say("Every snapshot is a branch already.")
            return
        for nm in todo:
            if not self.fit_one(nm):
                break
        self.show_node(self.sel)

    def fit_one(self, name: str) -> bool:
        try:
            fit_branch(self.app, name)
            return True
        except FitCancelled:
            self.s.say("Stopped; nothing from that run was kept.")
        except Exception as e:  # noqa: BLE001
            if self.app.interactive:
                QMessageBox.warning(self, f"Could not fit '{name}'", str(e))
            self.s.say("Could not fit '%s': %s", name, e)
        return False

    def open_folder(self) -> None:
        f = self.s.branch_folder(self.sel, create=False)
        if f is None or not f.is_dir():
            QMessageBox.information(self, "No folder", "This node has no folder yet: fit it (a branch) or save "
                                    "the final fit first.")
            return
        self.app.reveal(f)

    #, physics ------------------------------------------------------------------------------
    def preview(self):
        K, _, _, use = self.node_data(self.sel)
        msg = ("Fit this node first.", "Nothing fitted") if K is None else \
            ("Tick at least one component under Components.", "No components") if not use else \
            ("The spectra carry no series variable (Temperature, ...) to fit against.", "No variable") \
            if not K.var else None
        if msg:
            if self.app.interactive:
                QMessageBox.information(self, msg[1], msg[0])
            self.s.say(msg[0])
            return None
        q = self.qty.currentData()
        T, curves = branch_physics(self.app, K, use, q, self.model.currentData())
        self.last[self.sel or "root"] = dict(T=T, curves=curves, qty=q, model=self.model.currentData())
        self.draw_physics(T, curves, K)
        return T

    def draw_physics(self, T, curves, K=None) -> None:
        p = self.plot
        p.clear_all()
        p.drop_legend()
        if not curves:
            self.phys.update([W.InfoPanel.section("Constants", [], note="Preview fits the components in use")])
            return
        cols = W.line_colours_matlab(len(curves))
        p.add_legend()
        for c, col in zip(curves, cols):
            if c["x"].size == 0:
                continue
            p.line(c["x"], c["y"], colour=col, width=0, symbol="o", symbol_size=5,
                   name=self.s.peak_name(c["term"]))
            if c["e"].size and np.any(np.isfinite(c["e"])):
                p.errorbars(c["x"], c["y"], c["e"], colour=col)
            if c["ok"]:
                p.line(c["xf"], c["yf"], colour=col, width=1.6, decimated=False)
        if K is not None:
            p.labels(K.var, "Raman shift (cm⁻¹)" if self.qty.currentData() == "Centre" else "FWHM (cm⁻¹)")
        p.nice_range()
        # the constants, one section per component
        I = W.InfoPanel.item
        S = []
        for c in curves:
            nm = self.s.peak_name(c["term"])
            if not c["ok"]:
                S.append(W.InfoPanel.section(nm, [], note=c.get("msg", "")))
                continue
            r = T[T["Peak"] == c["term"]] if T is not None and "Peak" in T else pd.DataFrame()
            its = []
            if len(r):
                r = r.iloc[0]
                for v in r.index:
                    if v in ("Peak", "Name", "Quantity", "Model", "nPoints", "RMSE") or str(v).endswith("_err"):
                        continue
                    val = r[v]
                    if not isinstance(val, (int, float, np.integer, np.floating)):
                        continue
                    txt = "%.4g" % val
                    ev = f"{v}_err"
                    if ev in r.index and math.isfinite(float(r[ev])):
                        txt += " ± %.2g" % r[ev]
                    its.append(I(str(v), txt, ("good" if val > 0.95 else "warn") if v == "R2" else ""))
            S.append(W.InfoPanel.section(nm, its, cols=4))
        self.phys.update(S)

    def save_physics(self):
        L = self.last.get(self.sel or "root")
        if L is None:
            QMessageBox.information(self, "Nothing to save", "Preview first: the physics saved is what is on show.")
            return None
        f = self.s.branch_folder(self.sel)
        if f is None:
            QMessageBox.information(self, "No project", "There is no project to save into.")
            return None
        _, _, _, use = self.node_data(self.sel)
        st = dict(Node=self.sel or "Final fit", Quantity=L["qty"], Model=L["model"],
                  Components=", ".join(use), Saved=datetime.now().strftime("%Y-%m-%d %H:%M"))
        d = f / "physics"
        d.mkdir(parents=True, exist_ok=True)
        from ramansuite.project import write_json, write_table
        if not L["T"].empty:
            write_table(L["T"], d / "anharmonic.csv")
        try:
            from pyqtgraph.exporters import ImageExporter
            ImageExporter(self.plot.getPlotItem()).export(str(d / "anharmonic.png"))
        except Exception:  # noqa: BLE001
            pass
        write_json(d / "settings.json", st)
        P = dict(Settings=st, Table=L["T"])
        if not self.sel:
            self.s.root_choice["Physics"] = P
        else:
            self.s.branches[self.s.branch_index(self.sel)]["Physics"] = P
        self.s.save_branch(self.sel)
        self.s.wrote(d, "Physics of '%s' saved.", st["Node"])
        return d

    #, compare: the branches over the whole series --------------------------------------
    def set_mode(self) -> None:
        """The right-hand card: Physics of one node, or Compare."""
        self.comparing = not self.comparing
        self.cmp_w.setVisible(self.comparing)
        self.phys_w.setVisible(not self.comparing)
        self.btn_preview.setVisible(not self.comparing)
        self.btn_save.setVisible(not self.comparing)
        if self.comparing:
            self.phys_card.set_title("Compare branches")
            self.btn_mode.setText("Physics")
            W.set_icon(self.btn_mode, theme.icon("physics", "tool"))
            self.fill_compare_peaks()
            self.draw_compare()
        else:
            self.phys_card.set_title("Physics")
            self.btn_mode.setText("Compare")
            W.set_icon(self.btn_mode, theme.icon("compare", "tool"))

    # kept for scripts and tests written against the first version
    compare_mode = set_mode

    def fill_compare_peaks(self) -> None:
        K, _, _, _ = self.node_data(self.sel)
        if K is None:
            W.set_items(self.peak, ["-"], [""], keep=False)
            return
        old = self.peak.currentData()
        W.set_items(self.peak, [self.s.peak_name(t) for t in K.terms], list(K.terms), keep=False)
        W.set_combo(self.peak, old if old in K.terms else K.terms[0])

    def draw_compare(self) -> pd.DataFrame:
        """Every fitted node over the series, one line each."""
        if not self.comparing:
            return pd.DataFrame()
        p = self.cmp_plot
        p.clear_all()
        p.drop_legend()
        q = self.cmp_qty.currentData()
        self.peak.setEnabled(q != "R2")
        self.peak_label.setEnabled(q != "R2")
        nodes = ([""] if self.s.final_fits is not None else []) + [b["Name"] for b in self.s.branches]
        K0, _, _, _ = self.node_data(self.sel)
        ref = self.peak.currentData() or ""
        c0 = math.nan
        if K0 is not None and ref:
            c0 = float(np.nanmedian(K0.data["Centre"][K0.data["Term"].astype(str) == ref]))
        I = W.InfoPanel.item
        its, rows = [], []
        cols = W.line_colours_matlab(max(len(nodes), 1))
        p.add_legend()
        for col, nd in zip(cols, nodes):
            K, _, F, _ = self.node_data(nd)
            if K is None or not K.var:
                continue
            nm = nd or "Final fit"
            r2 = float(np.nanmedian(F.gof_table()["R2"].to_numpy(float)))
            D = K.data
            if q == "R2":
                r = D["Term"].astype(str) == K.terms[0]
                x, y, e = D[K.var][r].to_numpy(float), D["R2"][r].to_numpy(float), None
                lab, val = nm, f"R² {r2:.4f}"
            else:
                if not math.isfinite(c0):
                    continue
                med = [float(np.nanmedian(D["Centre"][D["Term"].astype(str) == t])) for t in K.terms]
                t = K.terms[int(np.nanargmin(np.abs(np.array(med) - c0)))]
                x, y, e, _ = K.curve(t, q)
                lab = f"{nm}  ({self.s.peak_name(t)})"
                val = f"{np.nanmedian(y):.4g}   R² {r2:.4f}"
            p.line(x, y, colour=col, width=1.4, symbol="o", symbol_size=5, name=lab)
            if e is not None and np.any(np.isfinite(e)):
                p.errorbars(x, y, e, colour=col)
            its.append(I(lab, val, "accent" if nd == self.sel else ""))
            rows.append(dict(Branch=lab, Median=val))
        if K0 is not None:
            p.labels(K0.var, {"Centre": "Raman shift (cm⁻¹)", "FWHM": "FWHM (cm⁻¹)",
                              "Height": "Height", "R2": "R²"}[q])
        p.nice_range()
        self.cmp_info.update([W.InfoPanel.section("Median of each" if q == "R2" else "Median over the series",
                                                  its, cols=2)])
        return pd.DataFrame(rows)


COMP_COLS = ["Use", "Peak", "Shape", "x_c", "FWHM"]
