"""The pieces every stage is built from (Card.m, HtmlTable.m, TableFit.m,
RangePicker.m, TableTools.m): a titled card that folds and undocks, a table
over a DataFrame that sizes itself to its rows, fast plots, a range picked by
dragging on a plot."""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QSizePolicy, QSpinBox, QStyle, QStyledItemDelegate, QTableView,
                               QToolButton,
                               QVBoxLayout, QWidget)

from ramansuite.util import mlab
from ramansuite.util.perf import decimate

from . import theme


# =============================================================================
#  Card
# =============================================================================
class ElidedLabel(QLabel):
    """A label that gives way with an ellipsis ("Spectra...") when it has not
    the room, whole in its tooltip, as a card's title gives way to its tools."""

    def paintEvent(self, ev):  # noqa: N802 (Qt's name)
        from PySide6.QtGui import QPainter
        p = QPainter(self)
        fm = self.fontMetrics()
        r = self.contentsRect()
        t = fm.elidedText(self.text(), Qt.ElideRight, r.width())
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(r, int(self.alignment()), t)

    def minimumSizeHint(self):  # noqa: N802
        return QSize(20, super().minimumSizeHint().height())


class Card(QFrame):
    """One module of a stage (Card.m): a 34 px header with its bold title and
    room for tools, a fold button (chevron) and an undock button, a 1 px rule,
    and the body. Folded, only the header is left; undocked, the body moves to
    a window of its own and comes back when that window closes."""

    changed = Signal()

    def __init__(self, title: str = "", parent=None, *, undock: bool = True, fold: bool = True):
        super().__init__(parent)
        self.setObjectName("card")
        self.title = title
        self.folded = False
        self.undocked = False
        self.window_: Optional[QDialog] = None
        self.find_field: Optional[QLineEdit] = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        self.head = QFrame(self)
        self.head.setObjectName("cardHead")
        self.head.setFixedHeight(34)
        h = QHBoxLayout(self.head)
        h.setContentsMargins(10, 4, 4, 4)
        h.setSpacing(3)
        self.title_label = ElidedLabel(title)
        self.title_label.setObjectName("cardTitle")
        self.title_label.setToolTip(title)
        self.title_label.setMinimumWidth(20)
        self.title_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        h.addWidget(self.title_label, 1)
        self.tools = QHBoxLayout()
        self.tools.setSpacing(4)
        h.addLayout(self.tools)
        self.fold_btn = self._square("chevron-down", "Fold " + title, self.toggle_fold) if fold else None
        self.dock_btn = self._square("undock", f"Open {title} in its own window", self.toggle_dock) \
            if undock else None
        for b in (self.fold_btn, self.dock_btn):
            if b is not None:
                h.addWidget(b)
        lay.addWidget(self.head)
        self.rule = QFrame(self)
        self.rule.setObjectName("cardRule")
        self.rule.setFixedHeight(1)
        lay.addWidget(self.rule)
        self.body = QWidget(self)
        self.body.setObjectName("cardBody")
        lay.addWidget(self.body, 1)

    # ---- the header -----------------------------------------------------------------
    def _square(self, icon: str, tip: str, fn) -> QToolButton:
        b = QToolButton(self.head)
        b.setObjectName("cardTool")
        b.setToolTip(tip)
        set_icon(b, theme.icon(icon, "tool"))
        b.setFixedSize(26, 26)
        b.clicked.connect(lambda *_: fn())
        return b

    def add_tool(self, text: str, fn: Callable, *, tip: str = "", icon: str = "",
                 primary: bool = False, checkable: bool = False) -> QToolButton:
        """A compact action in the header, before fold and undock (Card.addTool):
        with an ICON and no TEXT a square icon button, with both the icon and a
        short word; PRIMARY makes it the card's accent action."""
        b = QToolButton(self.head)
        b.setObjectName("cardTool")
        b.setText(text)
        b.setToolTip(tip)
        b.setCheckable(checkable)
        b.setFixedHeight(26)
        if primary:
            b.setProperty("primary", True)
        if icon:
            f = theme.icon(icon, "toolon" if primary else "tool")
            if f:
                set_icon(b, f)
                b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if text else Qt.ToolButtonIconOnly)
        if icon and not text:
            b.setFixedWidth(26)
        b.clicked.connect(lambda *_: fn())
        self.tools.addWidget(b)
        return b

    def adopt(self, widget: QWidget, width: int = 0) -> QWidget:
        """Any control in the header, among the tools (Card.adopt)."""
        widget.setParent(self.head)
        if width:
            widget.setFixedWidth(width)
        widget.setFixedHeight(26)
        self.tools.addWidget(widget)
        return widget

    def add_check(self, text: str, value: bool = False, fn: Callable = None, *, tip: str = ""):
        """A tick box in the header (an option of the card's)."""
        c = QCheckBox(text)
        c.setChecked(value)
        c.setToolTip(tip)
        c.setStyleSheet("font-size: 11px;")
        if fn is not None:
            c.toggled.connect(lambda *_: fn())
        self.tools.addWidget(c)
        return c

    def add_label(self, text: str = "", *, tip: str = "") -> QLabel:
        """A short read-out in the header ("7 rows")."""
        lb = QLabel(text)
        lb.setObjectName("cardNote")
        lb.setToolTip(tip)
        lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.tools.addWidget(lb)
        return lb

    def add_find(self, changing: Callable, *, tip: str = "Find: keeps the rows that contain this",
                 width: int = 96) -> QLineEdit:
        """A Find box in the header: CHANGING(text) as it is typed."""
        im = QLabel()
        im.setPixmap(QIcon(theme.icon("search", "tool")).pixmap(14, 14))
        im._rs_pix = ("search", "tool", 14)
        im.setFixedWidth(16)
        self.tools.addWidget(im)
        e = QLineEdit()
        e.setPlaceholderText("Find")
        e.setToolTip(tip)
        e.setFixedWidth(width)
        e.setStyleSheet("font-size: 11px;")
        e.textChanged.connect(lambda t: changing(t))
        self.tools.addWidget(e)
        self.find_field = e
        return e

    def adopt(self, w: QWidget, width: int = 0) -> None:
        """Move an existing control into the header's tools."""
        f = w.font()
        f.setPointSizeF(8.25)
        if width:
            w.setFixedWidth(width)
        self.tools.addWidget(w)

    def set_title(self, t: str) -> None:
        self.title = t
        self.title_label.setText(t + ("   ·   in its own window" if self.undocked else ""))
        self.title_label.setToolTip(t)
        if self.window_ is not None:
            self.window_.setWindowTitle(t)

    # ---- fold, undock -------------------------------------------------------------------
    def toggle_fold(self) -> None:
        self.fold(not self.folded)

    def fold(self, tf: bool) -> None:
        tf = bool(tf)
        if tf == self.folded or self.undocked:
            return
        self.folded = tf
        self.body.setVisible(not tf)
        self.rule.setVisible(not tf)
        if self.fold_btn:
            set_icon(self.fold_btn, theme.icon("chevron-right" if tf else "chevron-down", "tool"))
            self.fold_btn.setToolTip(("Show " if tf else "Fold ") + self.title)
        self.setMaximumHeight(36 if tf else 16777215)
        self.changed.emit()

    def toggle_dock(self) -> None:
        if self.undocked:
            self.dock()
        else:
            self.undock()

    def retheme(self) -> None:
        """An undocked card's muted title, in the new theme's colour."""
        if getattr(self, "undocked", False):
            self.title_label.setStyleSheet(f"color: {theme.hex(theme.colors()['Muted'])};")

    def undock(self) -> None:
        """The card's contents in a window of their own."""
        if self.window_ is not None:
            self.window_.raise_()
            return
        if self.folded:
            self.fold(False)
        w = QDialog(self.window())
        w.setWindowTitle(self.title)
        w.resize(max(420, self.width()), max(300, self.height()))
        p = self.mapToGlobal(self.rect().topLeft())
        w.move(p.x() + 30, p.y() + 30)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        self.layout().removeWidget(self.body)
        self.body.setParent(w)
        lay.addWidget(self.body)
        self.body.show()
        w.finished.connect(self.dock)
        self.window_ = w
        self.undocked = True
        self.rule.setVisible(False)
        self.setMaximumHeight(36)
        self.title_label.setText(self.title + "   ·   in its own window")
        self.title_label.setProperty("muted", True)
        self.title_label.setStyleSheet(f"color: {theme.hex(theme.colors()['Muted'])};")
        if self.dock_btn:
            set_icon(self.dock_btn, theme.icon("dock", "tool"))
            self.dock_btn.setToolTip(f"Put {self.title} back here")
        if self.fold_btn:
            self.fold_btn.setEnabled(False)
        free_window(w).show()
        self.changed.emit()

    def dock(self, *_):
        """Back in the card, where it was; the window closes."""
        if self.window_ is None:
            return
        w, self.window_ = self.window_, None
        self.body.setParent(self)
        self.layout().addWidget(self.body, 1)
        self.body.show()
        w.deleteLater()
        self.undocked = False
        self.rule.setVisible(True)
        self.setMaximumHeight(16777215)
        self.title_label.setText(self.title)
        self.title_label.setStyleSheet("")
        if self.dock_btn:
            set_icon(self.dock_btn, theme.icon("undock", "tool"))
            self.dock_btn.setToolTip(f"Open {self.title} in its own window")
        if self.fold_btn:
            self.fold_btn.setEnabled(True)
        self.changed.emit()


class TableTools:
    """The tools over a table (TableTools.m): its row count, the table's own
    actions as icon buttons, Find (marks the matching cells, Enter steps
    through them), Copy and Export, in the CARD's header when the table
    fills a card, otherwise in a strip of their own above it."""

    def __init__(self, table: "Table", *, title: str = "", app=None, card: "Card" = None,
                 buttons=(), copy: bool = True, export: bool = True, pop_out: bool | None = None):
        # POP_OUT left out: as MATLAB, a strip has it (HtmlTable), a card does
        # not (TableTools); a card drawn as MATLAB's HtmlTable passes True
        if pop_out is None:
            pop_out = card is None
        self.table, self.title, self.app = table, title, app
        self.hits: list = []
        self.hit = 0
        if card is not None:
            self.count = card.add_label("")
            for b in buttons:
                text, fn = b[0], b[1]
                tip = b[2] if len(b) > 2 else ""
                ic = b[3] if len(b) > 3 else ""
                if ic:
                    tip = text + ("\n" + tip if tip else "")
                    text = ""
                card.add_tool(text, fn, icon=ic, tip=tip)
            self.find_field = card.add_find(self.find)
            self.find_field.returnPressed.connect(self.next)
            if copy:
                card.add_tool("", self.copy, icon="copy", tip="Copy the table, with its header")
            if export:
                card.add_tool("", self.export, icon="export", tip="Export the table as CSV...")
            if pop_out:
                card.add_tool("", self.pop_out, icon="maximize", tip="Open the table large, in its own window")
            self.bar = None
        else:
            self.bar = QWidget()
            h = hbox(self.bar, spacing=4)
            if title:
                t = QLabel(title)
                t.setStyleSheet("font-weight: bold;")
                h.addWidget(t)
            self.count = QLabel("")
            self.count.setObjectName("cardNote")
            h.addWidget(self.count)
            h.addStretch(1)
            for b in buttons:
                text, fn = b[0], b[1]
                tip = b[2] if len(b) > 2 else ""
                ic = b[3] if len(b) > 3 else ""
                q = QToolButton()
                q.setObjectName("cardTool")
                q.setFixedHeight(26)
                if ic:
                    set_icon(q, theme.icon(ic, "tool"))
                    q.setFixedWidth(26)
                    q.setToolTip(text + ("\n" + tip if tip else ""))
                else:
                    q.setText(text)
                    q.setToolTip(tip)
                q.clicked.connect(lambda *_, f=fn: f())
                h.addWidget(q)
            h.addSpacing(6)
            im = QLabel()
            im.setPixmap(QIcon(theme.icon("search", "tool")).pixmap(14, 14))
            im._rs_pix = ("search", "tool", 14)
            h.addWidget(im)
            self.find_field = QLineEdit()
            self.find_field.setPlaceholderText("Find")
            self.find_field.setFixedWidth(120)
            self.find_field.setToolTip("Marks every cell that contains this; Enter goes to the next")
            self.find_field.textChanged.connect(self.find)
            self.find_field.returnPressed.connect(self.next)
            h.addWidget(self.find_field)
            for on, ic, tip, fn in ((copy, "copy", "Copy the table, with its header", self.copy),
                                    (export, "export", "Export the table as CSV...", self.export),
                                    (pop_out, "maximize", "Open the table large, in its own window",
                                     self.pop_out)):
                if on:
                    q = QToolButton()
                    q.setObjectName("cardTool")
                    set_icon(q, theme.icon(ic, "tool"))
                    q.setFixedSize(26, 26)
                    q.setToolTip(tip)
                    q.clicked.connect(lambda *_, f=fn: f())
                    h.addWidget(q)
        table.tools = self
        table.model_.modelReset.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        n = self.table.model_.rowCount()
        self.count.setText(f"{n} {theme.plural(n, 'row', 'rows')}")
        if self.find_field.text().strip():
            self.find(self.find_field.text())

    def find(self, q: str) -> int:
        """Mark the cells containing Q (any case); scroll to the first."""
        q = str(q).strip().lower()
        m = self.table.model_
        self.hits = []
        if q:
            for r in range(m.rowCount()):
                for c in range(m.columnCount()):
                    if q in str(m.data(m.index(r, c)) or "").lower():
                        self.hits.append((r, c))
        m.marks = set(self.hits)
        m.layoutChanged.emit()
        n = m.rowCount()
        if not q:
            self.count.setText(f"{n} {theme.plural(n, 'row', 'rows')}")
            return 0
        self.hit = 0
        if self.hits:
            self.table.scrollTo(m.index(*self.hits[0]))
        k = len(self.hits)
        self.count.setText(f"{n} {theme.plural(n, 'row', 'rows')}  ·  {k} {theme.plural(k, 'match', 'matches')}")
        return k

    def next(self) -> None:
        if not self.hits:
            self.find(self.find_field.text())
        if not self.hits:
            return
        self.hit = (self.hit + 1) % len(self.hits)
        self.table.scrollTo(self.table.model_.index(*self.hits[self.hit]))

    def copy(self) -> str:
        txt = self.table.text()
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(txt)
        if self.app is not None:
            self.app.show_status(f"Copied {self.table.model_.rowCount()} rows to the clipboard")
        return txt

    def export(self, file: str = "") -> None:
        if not file:
            from PySide6.QtWidgets import QFileDialog
            import re
            nm = re.sub(r"[^a-z0-9]+", "_", self.title.lower()) or "table"
            file, _ = QFileDialog.getSaveFileName(self.table, "Export the table", nm + ".csv",
                                                  "CSV (*.csv)")
            if not file:
                return
        self.table.df.to_csv(file, index=False)
        if self.app is not None:
            self.app.show_status(f"Table written: {file}")

    def pop_out(self):
        d = QDialog(self.table.window())
        d.setWindowTitle(self.title or "Table")
        d.resize(1000, 640)
        v = vbox(d, margins=(10, 10, 10, 10), spacing=3)
        t = Table(fit_rows=False)
        t.setProperty("html", True)
        t.set_frame(self.table.df.copy())
        tt = TableTools(t, title=self.title or "Table", app=self.app, pop_out=False)
        v.addWidget(tt.bar)
        v.addWidget(t, 1)
        free_window(d).show()
        return d


def titled_panel(title: str):
    """A panel with its title on top (uipanel(Title=...)): (the panel, its body)."""
    p = QFrame()
    p.setObjectName("card")
    v = QVBoxLayout(p)
    v.setContentsMargins(1, 1, 1, 1)
    v.setSpacing(0)
    t = QLabel(title)
    t.setObjectName("panelTitle")
    v.addWidget(t)
    r = QFrame()
    r.setObjectName("cardRule")
    r.setFixedHeight(1)
    v.addWidget(r)
    body = QWidget()
    body.setObjectName("panelBody")
    v.addWidget(body, 1)
    body.setContentsMargins(6, 6, 6, 6)
    return p, body


# Windows of their own (RamanApp.own): every MATLAB uifigure is a window like any
# other, minimise, maximise, its own button on the taskbar, that goes when
# the application closes. A Qt dialog owned by the main window has neither.
OWNED: list = []


from PySide6.QtWidgets import QProgressBar  # noqa: E402


class BusyBar(QProgressBar):
    """A thin bar. With no end known (range 0 to 0) a short accent segment
    runs along it, as MATLAB's indeterminate uiprogressdlg does. It moves on
    its own timer while the window is idle, and on every busy.tick() and
    progress_text() while work holds the window, so it never stands still."""

    LIVE: list = []

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtCore import QTimer
        self.setTextVisible(False)
        self.setFixedHeight(8)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(30)
        BusyBar.LIVE.append(self)
        self.destroyed.connect(lambda *_: BusyBar.forget())
        from ramansuite.util import busy
        busy.set_hook(BusyBar.pulse)

    @staticmethod
    def forget() -> None:
        from shiboken6 import isValid
        BusyBar.LIVE[:] = [b for b in BusyBar.LIVE if isValid(b)]

    @staticmethod
    def pulse() -> None:
        """Redraw every busy bar on screen now (the hook of ramansuite.util.busy)."""
        from shiboken6 import isValid
        for b in list(BusyBar.LIVE):
            if isValid(b) and b.isVisible():
                b.repaint()

    def paintEvent(self, ev):  # noqa: N802 (Qt's name)
        if self.maximum() > self.minimum():
            return super().paintEvent(ev)
        import time

        from PySide6.QtCore import QRectF
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        rad = r.height() / 2
        p.setPen(QColor(theme.hex(c["Line"])))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r, rad, rad)
        seg = max(48.0, r.width() / 4)
        phase = (time.perf_counter() % 1.4) / 1.4
        x = r.left() - seg + phase * (r.width() + seg)
        p.setClipRect(r)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.hex(c["Accent"])))
        p.drawRoundedRect(QRectF(x, r.top(), seg, r.height()), rad, rad)
        p.end()


def release_web_view(view) -> None:
    """A web view's page deleted before the view itself (and before the web
    engine's profile, at exit). In the other order Qt WebEngine can crash
    while the window is deleted: seen on Linux."""
    if view is None or not hasattr(view, "page"):
        return
    try:
        view.stop()
        view.page().deleteLater()
    except RuntimeError:                  # already deleted with its window
        pass


def _hold_queued(parent, on: bool) -> None:
    """While a busy window is put on screen, work queued for later (the
    stages built after start-up) waits: see MainWindow._build_rest."""
    win = parent.window() if parent is not None else None
    if win is not None and hasattr(win, "_hold"):
        win._hold += 1 if on else -1


def show_now(d) -> None:
    """D on screen and painted at once: the event loop runs for a moment
    (no clicks or keys), with queued work held back."""
    from PySide6.QtCore import QEventLoop
    d.show()
    _hold_queued(d.parentWidget(), True)
    try:
        for _ in range(3):
            QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
    finally:
        _hold_queued(d.parentWidget(), False)
    d.repaint()


def progress_dialog(parent, text: str, title: str, cancel: str = "Stop"):
    """The window a long job runs under (uiprogressdlg): shown at once, so a
    click is answered straight away, with what is happening as a bold first
    line, the details under it in grey, and a running bar. Set the text with
    progress_text(). CANCEL None: no button (cannot be stopped)."""
    from PySide6.QtWidgets import QProgressDialog
    d = QProgressDialog("", cancel, 0, 0, parent)
    d.setWindowTitle(title)
    d.setWindowModality(Qt.WindowModal)
    d.setMinimumDuration(0)
    d.setMinimumWidth(460)
    lab = QLabel()
    lab.setTextFormat(Qt.RichText)
    # the lines are broken by hand: no wrapping, so the window is as tall
    # as its text and the bar sits right under it
    lab.setWordWrap(False)
    lab.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    lab.setContentsMargins(4, 4, 4, 4)
    d.setLabel(lab)
    d.setBar(BusyBar())
    d.setRange(0, 0)            # setBar keeps the new bar's 0 to 100: no end known
    progress_text(d, text)
    show_now(d)
    return d


def busy_dialog(parent, text: str, title: str = "RamanSuite"):
    """A window for work that cannot be stopped and has no known end
    (uiprogressdlg with Indeterminate on): TEXT and a running bar."""
    return progress_dialog(parent, text, title, cancel=None)


def progress_text(dlg, head: str, *lines: str) -> None:
    """The progress window's text: HEAD bold, each of LINES under it, muted."""
    from html import escape
    muted = theme.hex(theme.colors()["Muted"])
    body = "".join(f"<br><span style='color:{muted}'>{escape(t)}</span>" for t in lines if t)
    dlg.setLabelText(f"<span style='font-size:13px; font-weight:600'>{escape(head)}</span>{body}")
    BusyBar.pulse()


def free_window(w: QWidget) -> QWidget:
    """W as a window of its own, closed with the main window (close_owned)."""
    from shiboken6 import isValid
    owner = w.parentWidget()
    owner = owner.window() if owner is not None else QApplication.activeWindow()
    w.setParent(None)
    w.setWindowFlags(Qt.Window | Qt.WindowTitleHint | Qt.WindowSystemMenuHint
                     | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
    # with no parent Qt no longer centres it over the window it came from: we do
    w._rs_over = owner
    OWNED[:] = [x for x in OWNED if isValid(x) and x.isVisible()] + [w]
    return w


def keep_on_screen(w: QWidget) -> None:
    """A window just shown, whole on its screen: no taller or wider than the
    screen's free area (as far as its contents allow) and moved so that its
    title bar, minimise, maximise, close, is in view. A window of its own
    (free_window) is first centred over the window it came from. Called for
    every window as it is shown (theme's app-wide filter)."""
    from shiboken6 import isValid
    if not isValid(w) or not w.isVisible() or w.isMaximized() or w.isFullScreen():
        return
    over = w.__dict__.pop("_rs_over", None)
    scr = (over.screen() if over is not None and isValid(over) else None) or w.screen() \
        or QApplication.primaryScreen()
    if scr is None:
        return
    av = scr.availableGeometry()
    fr = w.frameGeometry()
    dw, dh = fr.width() - w.width(), fr.height() - w.height()       # the frame and title bar
    if fr.width() > av.width() or fr.height() > av.height():
        w.resize(max(w.minimumWidth(), min(w.width(), av.width() - dw)),
                 max(w.minimumHeight(), min(w.height(), av.height() - dh)))
        fr = w.frameGeometry()
    x, y = fr.x(), fr.y()
    if over is not None and isValid(over) and over.isVisible():
        c = over.frameGeometry().center()
        x, y = c.x() - fr.width() // 2, c.y() - fr.height() // 2
    x = max(av.left(), min(x, av.right() + 1 - fr.width()))
    y = max(av.top(), min(y, av.bottom() + 1 - fr.height()))    # the title bar never above the top
    if (x, y) != (fr.x(), fr.y()):
        w.move(x, y)


def close_owned() -> None:
    """The windows the main window opened close, and are deleted, with it: while
    Qt still runs, not later as Python shuts down (a crash on Linux)."""
    from shiboken6 import isValid
    for w in list(OWNED):
        if isValid(w):
            try:
                w.close()
                w.deleteLater()
            except RuntimeError:
                pass
    OWNED.clear()


def scroller(w: QWidget) -> QWidget:
    """W in a frameless area that scrolls up and down when it has not the room."""
    from PySide6.QtWidgets import QScrollArea
    a = QScrollArea()
    a.setWidget(w)
    a.setWidgetResizable(True)
    a.setFrameShape(QFrame.NoFrame)
    a.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    a.setMinimumHeight(40)
    return a


def let_shrink(layout) -> None:
    """Every widget in LAYOUT (and in the rows nested in it) may be narrower
    than its words, as in a MATLAB grid of fixed columns: the text clips
    inside the control, and the layout never runs past its card."""
    for i in range(layout.count()):
        it = layout.itemAt(i)
        w = it.widget()
        if w is not None:
            if w.minimumWidth() != w.maximumWidth():     # a fixed width stays
                w.setMinimumWidth(1)
            if w.layout() is not None:
                let_shrink(w.layout())
        elif it.layout() is not None:
            let_shrink(it.layout())


def retheme(root: QWidget) -> None:
    """After a change of theme, without building anything again: every icon
    looked up anew (set_icon remembers which it was), and every widget that
    has a retheme() of its own (plots, their bars) given the new colours.
    The style sheet itself is theme.apply's."""
    for w in [root] + root.findChildren(QWidget):
        req = getattr(w, "_rs_icon", None)
        if req:
            set_icon(w, theme.icon(*req))
        pix = getattr(w, "_rs_pix", None)
        if pix:
            w.setPixmap(QIcon(theme.icon(pix[0], pix[1])).pixmap(pix[2], pix[2]))
        f = getattr(type(w), "retheme", None)
        if callable(f):
            f(w)


def grid(parent: QWidget, *, margins=(10, 8, 10, 8), spacing=6) -> QGridLayout:
    g = QGridLayout(parent)
    g.setContentsMargins(*margins)
    g.setHorizontalSpacing(spacing)
    g.setVerticalSpacing(spacing)
    return g


def vbox(parent: QWidget = None, *, margins=(0, 0, 0, 0), spacing=8) -> QVBoxLayout:
    v = QVBoxLayout(parent) if parent is not None else QVBoxLayout()
    v.setContentsMargins(*margins)
    v.setSpacing(spacing)
    return v


def hbox(parent: QWidget = None, *, margins=(0, 0, 0, 0), spacing=6) -> QHBoxLayout:
    h = QHBoxLayout(parent) if parent is not None else QHBoxLayout()
    h.setContentsMargins(*margins)
    h.setSpacing(spacing)
    return h


def label(text: str, *, muted: bool = False, bold: bool = False, tip: str = "") -> QLabel:
    lb = QLabel(text)
    if muted:
        lb.setProperty("muted", True)
    if bold:
        lb.setStyleSheet("font-weight: bold;")
    if tip:
        lb.setToolTip(tip)
    return lb


# The line icons on buttons, as MATLAB draws them: 20 px (the SVGs keep a
# sixth of air round the drawing), with clear air between icon and words.
# The one place to change the size of every button icon in the application.
ICON_PX = 20
ICON_GAP = 6          # on a button with room to spare; 4 on a tight one
ICON_GAP_MIN = 4
TOOL_ICON_PX = 14     # on a card's header tool with words
_padded_cache: dict = {}


def padded_icon(icon: QIcon, size: int = ICON_PX, gap: int = ICON_GAP) -> QIcon:
    """ICON drawn SIZE px square with GAP px of nothing after it: Qt puts a
    fixed 4 px between a button's icon and its words, MATLAB more."""
    out = QIcon()
    for s in (1, 2):
        pm = QPixmap((size + gap) * s, size * s)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        icon.paint(p, QRect(0, 0, size * s, size * s))
        p.end()
        pm.setDevicePixelRatio(s)
        out.addPixmap(pm)
    return out


def set_icon(b, icon) -> None:
    """Give a button (QPushButton or QToolButton) one of the line icons, a
    file or a QIcon: beside its words when it has some, alone otherwise."""
    req = getattr(icon, "req", None)
    b._rs_icon = req                 # looked up again when the theme changes (retheme)
    if isinstance(b, IconButton):
        b.setIcon(icon if isinstance(icon, QIcon) else QIcon(icon) if icon else QIcon())
        return
    ic = icon if isinstance(icon, QIcon) else (QIcon(icon) if icon else QIcon())
    if ic.isNull():
        b.setIcon(QIcon())
        return
    if b.text():
        # a card's header tool is small (Card.addTool: 11 px words, the icon
        # scaled to its 26 px height); every other button has the full icon
        px, gap = (TOOL_ICON_PX, 0) if b.objectName() == "cardTool" else (ICON_PX, ICON_GAP)
        key = (icon, px, gap) if isinstance(icon, str) else None
        pi = _padded_cache.get(key) if key else None
        if pi is None:
            pi = padded_icon(ic, px, gap)
            if key:
                _padded_cache[key] = pi
        b.setIcon(pi)
        b.setIconSize(QSize(px + gap, px))
    else:
        b.setProperty("iconOnly", True)
        b.setIcon(ic)
        b.setIconSize(QSize(ICON_PX, ICON_PX))


class IconButton(QPushButton):
    """A button with its icon beside the words, dropped when the button is
    too narrow for both, as MATLAB draws it."""

    def __init__(self, text: str, icon_file: str = ""):
        super().__init__(text)
        self._icon = None
        if icon_file:
            self.setIcon(QIcon(icon_file))
            self._rs_icon = getattr(icon_file, "req", None)

    def setIcon(self, icon: QIcon) -> None:  # noqa: N802 (Qt's name)
        """Any icon given, by the app or by a stage, drawn the MATLAB size."""
        self._icon = None if icon is None or icon.isNull() else icon
        self._gap = None             # a new icon is padded anew
        self._show_icon()

    def setText(self, text: str) -> None:  # noqa: N802 (Qt's name)
        super().setText(text)
        self._show_icon()

    def _px(self) -> int:
        """MATLAB fits a button's icon to its height: the full 20 px on a
        button of the usual height, smaller on a short one (a 26 px heading
        row: 14 px)."""
        h = self.maximumHeight()
        return ICON_PX if h >= 32 else int(max(12, min(ICON_PX, h - 12)))

    def _show_icon(self) -> None:
        ic = self._icon
        px = self._px()
        if ic is None:
            QPushButton.setIcon(self, QIcon())
            return
        if not self.text():
            QPushButton.setIcon(self, ic)
            self.setIconSize(QSize(px, px))
            return
        if not self._fits():
            QPushButton.setIcon(self, QIcon())
            self._gap = None
            return
        g = self._want_gap()
        if (g, px) != getattr(self, "_gap", None) or QPushButton.icon(self).isNull():
            self._gap = (g, px)
            QPushButton.setIcon(self, padded_icon(ic, px, g))
            self.setIconSize(QSize(px + g, px))

    def _want_gap(self) -> int:
        """MATLAB's air between icon and words grows with the room the button
        has to spare: 4 px on a tight button, up to 6 on a wide one."""
        spare = self.width() - (self.fontMetrics().horizontalAdvance(self.text()) + self._px() + 12)
        return int(min(ICON_GAP, max(ICON_GAP_MIN, ICON_GAP_MIN + spare // 12)))

    def _fits(self) -> bool:
        # until it is laid out the button has no width of its own: assume room
        if not self.isVisible() and self.width() <= 100:
            return True
        need = self.fontMetrics().horizontalAdvance(self.text()) + self._px() + ICON_GAP_MIN + 12
        return self.width() >= need

    def sizeHint(self):  # noqa: N802 (Qt's name)
        """As wide as MATLAB's 'fit' button: the words, the icon and 5 px a
        side (Qt's own hint adds margins MATLAB does not have)."""
        s = super().sizeHint()
        if not self.text():
            return s
        w = self.fontMetrics().horizontalAdvance(self.text()) + 2 * 5 + 2
        if self._icon is not None:
            w += self._px() + ICON_GAP_MIN
        return QSize(min(s.width(), max(w, 40)), s.height())

    def minimumSizeHint(self):  # noqa: N802 (Qt's name)
        return self.sizeHint()

    def setFixedHeight(self, h: int) -> None:  # noqa: N802 (Qt's name)
        """Kept as asked: the style sheet's min-height (20 + padding + border =
        30 px) is applied when the button is polished, after this, and would
        make a 26 px button 30, taller than its row, its bottom edge cut."""
        self._fixed_h = int(h)
        QPushButton.setFixedHeight(self, h)

    def setFixedSize(self, *a) -> None:  # noqa: N802 (Qt's name)
        """The same for a size: its height kept against the style sheet."""
        s = a[0] if len(a) == 1 else QSize(int(a[0]), int(a[1]))
        self.setFixedWidth(s.width())
        self.setFixedHeight(s.height())

    def event(self, ev):  # noqa: D401 (Qt's name)
        r = super().event(ev)
        h = getattr(self, "_fixed_h", None)
        if h is not None and (self.minimumHeight() != h or self.maximumHeight() != h):
            QPushButton.setFixedHeight(self, h)
        return r

    def resizeEvent(self, ev):  # noqa: N802 (Qt's name)
        super().resizeEvent(ev)
        if self._icon is None:
            return
        if not self.text():
            if self.iconSize().width() != self._px():
                self._show_icon()
            return
        if self._fits() == self.icon().isNull() or (
                not self.icon().isNull() and (self._want_gap(), self._px()) != getattr(self, "_gap", None)):
            self._show_icon()


def button(text: str, fn: Callable = None, *, tip: str = "", primary: bool = False,
           checkable: bool = False) -> QPushButton:
    """A button; its icon by what it says (Theme.buttonIcons), white on the
    accent one. A state button (CHECKABLE) has none, as in MATLAB."""
    f = "" if checkable else theme.button_icon(text, primary)
    b = IconButton(text, f)
    if tip:
        b.setToolTip(tip)
    if primary:
        b.setProperty("primary", True)
    b.setCheckable(checkable)
    if fn is not None:
        b.clicked.connect(lambda *_: fn())
    return b


def combo(items, value=None, fn: Callable = None, *, data=None, tip: str = "") -> QComboBox:
    c = QComboBox()
    # as narrow as the panel needs: the longest item does not set the width
    c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(6)
    c.setMinimumWidth(70)
    data = list(items) if data is None else list(data)
    for t, d in zip(items, data):
        c.addItem(str(t), d)
    if value is not None:
        set_combo(c, value)
    if tip:
        c.setToolTip(tip)
    if fn is not None:
        c.currentIndexChanged.connect(lambda *_: fn())
    return c


def set_combo(c: QComboBox, value) -> None:
    i = c.findData(value)
    if i < 0:
        i = c.findText(str(value))
    if i >= 0:
        c.setCurrentIndex(i)
    elif c.isEditable() and value is not None:
        # an editable drop-down takes what is typed (MATLAB's Editable="on")
        c.setEditText(str(value))


def set_items(c: QComboBox, items, data=None, keep: bool = True) -> None:
    """New items, keeping the selection where it still exists."""
    cur = c.currentData()
    c.blockSignals(True)
    c.clear()
    data = list(items) if data is None else list(data)
    for t, d in zip(items, data):
        c.addItem(str(t), d)
    if keep and cur is not None:
        set_combo(c, cur)
    c.blockSignals(False)


class GSpin(QDoubleSpinBox):
    """A number field that shows its value as MATLAB does (%.6g: 0, 633,
    1e-05), not with a fixed count of decimals."""

    def textFromValue(self, v: float) -> str:  # noqa: N802 (Qt's name)
        return mlab.num2fmt("%.6g", v) if math.isfinite(v) else ""

    def wheelEvent(self, ev):  # noqa: N802 (Qt's name)
        if self.property("plain"):
            ev.ignore()
            return
        super().wheelEvent(ev)

    def _bare(self, t: str) -> str:
        sf = self.suffix()
        t = t.strip()
        return t[:-len(sf.strip())].strip() if sf.strip() and t.endswith(sf.strip()) else t

    def valueFromText(self, t: str) -> float:  # noqa: N802
        v = mlab.str2double(self._bare(t))
        return self.value() if math.isnan(v) else v

    def validate(self, t, pos):
        from PySide6.QtGui import QValidator
        s = self._bare(t)
        if s in ("", "-", "+", ".", "-.", "e", "E") or s.lower().endswith(("e", "e-", "e+")):
            return QValidator.Intermediate, t, pos
        try:
            float(s)
            return QValidator.Acceptable, t, pos
        except ValueError:
            return QValidator.Invalid, t, pos


def spin(value=0.0, lo=-1e12, hi=1e12, *, step=1.0, decimals=4, fn: Callable = None,
         tip: str = "", integer: bool = False, buttons: bool = True):
    """A number field (uispinner with BUTTONS, uieditfield "numeric" without)."""
    s = QSpinBox() if integer else GSpin()
    if integer:
        s.setRange(int(max(lo, -2 ** 31)), int(min(hi, 2 ** 31 - 1)))
        s.setValue(int(value))
    else:
        s.setDecimals(max(decimals, 10))
        s.setRange(lo, hi)
        s.setValue(value)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)     # a uispinner, a numeric edit field: right
    s.setMinimumWidth(64)       # a wide range must not make the field wide
    if not buttons:
        # a plain number field (uieditfield "numeric"): the step buttons are
        # squeezed to nothing by the style sheet, NoButtons together with a
        # styled box collapses the field to a pixel (a Qt quirk)
        s.setProperty("plain", True)
        s.style().unpolish(s)
        s.style().polish(s)
        s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)     # as a numeric edit field reads
    if tip:
        s.setToolTip(tip)
    if fn is not None:
        s.valueChanged.connect(lambda *_: fn())
    return s


def check(text: str, value: bool = False, fn: Callable = None, *, tip: str = "") -> QCheckBox:
    c = QCheckBox(text)
    c.setChecked(value)
    if tip:
        c.setToolTip(tip)
    if fn is not None:
        c.toggled.connect(lambda *_: fn())
    return c


def line_edit(value: str = "", *, placeholder: str = "", fn: Callable = None, tip: str = ""):
    e = QLineEdit(value)
    e.setPlaceholderText(placeholder)
    if tip:
        e.setToolTip(tip)
    if fn is not None:
        e.editingFinished.connect(lambda *_: fn())
    return e


# =============================================================================
#  Tables over DataFrames
# =============================================================================
class FrameModel(QAbstractTableModel):
    """A DataFrame as a table. Editable columns are named; a bool column
    shows as a check box. Edits go to the frame and are announced."""

    edited = Signal(int, str, object, object)   # row, column, new value, old value

    def __init__(self, df: Optional[pd.DataFrame] = None, *, editable=(), digits: int = 6):
        super().__init__()
        self.df = pd.DataFrame() if df is None else df
        self.editable = set(editable)
        self.digits = digits
        self.row_colours: dict[int, QColor] = {}
        self.marks: set = set()          # the cells Find marked

    def set_frame(self, df: pd.DataFrame, *, editable=None) -> None:
        self.beginResetModel()
        self.df = df.reset_index(drop=True) if df is not None else pd.DataFrame()
        if editable is not None:
            self.editable = set(editable)
        self.row_colours = {}
        self._bool_key = None
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.df.columns)

    def _is_bool(self, c) -> bool:
        # asked for every cell at every repaint: the column types are read once
        # per frame (a pandas column per call made a table slow to draw)
        df = self.df
        key = (id(df), df.shape)
        if getattr(self, "_bool_key", None) != key:
            self._bool_cols = [pd.api.types.is_bool_dtype(t) for t in df.dtypes]
            self._bool_key = key
        return c < len(self._bool_cols) and self._bool_cols[c]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        v = self.df.iat[r, c]
        if self._is_bool(c):
            if role == Qt.CheckStateRole:
                return Qt.Checked if bool(v) else Qt.Unchecked
            return None
        if role in (Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole):
            return self.text(v, edit=role == Qt.EditRole)
        if role == Qt.TextAlignmentRole:
            if isinstance(v, (int, float, np.integer, np.floating)):
                return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.BackgroundRole:
            if (r, c) in self.marks:
                return QColor.fromRgbF(1.00, 0.93, 0.60)
            if r in self.row_colours:
                return self.row_colours[r]
        if role == Qt.FontRole and (r, c) in self.marks:
            from PySide6.QtGui import QFont
            f = QFont()
            f.setBold(True)
            return f
        return None

    def text(self, v, edit: bool = False) -> str:
        if v is None:
            return ""
        if isinstance(v, (float, np.floating)):
            if math.isnan(v):
                return ""
            return mlab.num2fmt(f"%.{self.digits}g", v)
        if isinstance(v, (np.integer,)):
            return str(int(v))
        if hasattr(v, "strftime"):
            return v.strftime("%Y-%m-%d %H:%M")
        return str(v)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self.df.columns[section]) if section < len(self.df.columns) else ""
        names = getattr(self, "row_names", None)
        return names[section] if names and section < len(names) else str(section + 1)

    def flags(self, index):
        f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        name = str(self.df.columns[index.column()])
        if name in self.editable:
            f |= Qt.ItemIsUserCheckable if self._is_bool(index.column()) else Qt.ItemIsEditable
        return f

    def setData(self, index, value, role=Qt.EditRole):
        r, c = index.row(), index.column()
        name = str(self.df.columns[c])
        old = self.df.iat[r, c]
        self._bool_key = None           # an edit may change the column's type
        if self._is_bool(c) and role == Qt.CheckStateRole:
            new = (value == Qt.Checked or value == Qt.Checked.value or value is True)
        elif role == Qt.EditRole:
            col = self.df.iloc[:, c]
            if pd.api.types.is_numeric_dtype(col):
                new = mlab.str2double(str(value)) if str(value).strip() else math.nan
                if math.isnan(new) and str(value).strip():
                    return False
            else:
                new = str(value)
        else:
            return False
        self.df.iat[r, c] = new
        self.dataChanged.emit(index, index)
        self.edited.emit(r, name, new, old)
        return True


class TintDelegate(QStyledItemDelegate):
    """Paints a cell's own background (the model's BackgroundRole: a tinted
    row, a Find mark) under its text, Qt drops it once the style sheet
    styles the table's items, as theme.py does for the row hairlines."""

    def paint(self, painter, option, index):
        bg = index.data(Qt.BackgroundRole)
        if bg is not None:
            painter.fillRect(option.rect, bg)
        # MATLAB's tables mark the clicked cell by its row only: no focus frame
        option.state &= ~QStyle.State_HasFocus
        super().paint(painter, option, index)


class Table(QTableView):
    """A table over a DataFrame that is as tall as its rows (between MIN_ROWS
    and MAX_ROWS), with copy to the clipboard."""

    def __init__(self, df=None, *, editable=(), min_rows: int = 3, max_rows: int = 18,
                 fit_rows: bool = True, digits: int = 6, parent=None):
        super().__init__(parent)
        self.model_ = FrameModel(df, editable=editable, digits=digits)
        self.setModel(self.model_)
        self.setItemDelegate(TintDelegate(self))
        self.min_rows, self.max_rows, self.fit_rows = min_rows, max_rows, fit_rows
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(23)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setShowGrid(False)
        self.tools = None
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                             | QAbstractItemView.AnyKeyPressed)
        self.model_.modelReset.connect(self._fit)

    @property
    def df(self) -> pd.DataFrame:
        return self.model_.df

    def paintEvent(self, ev):  # noqa: N802 (Qt's name)
        super().paintEvent(ev)
        # HtmlTable's Empty: with no rows, a line saying what will be here
        # (.empty{padding:28px; text-align:center; color:muted})
        if self.model_.rowCount() == 0:
            t = self.property("empty")
            if t is None and self.property("html"):
                t = "Nothing here yet"
            if t:
                p = QPainter(self.viewport())
                p.setPen(QColor(theme.hex(theme.colors()["Muted"])))
                r = self.viewport().rect().adjusted(28, 28, -28, -28)
                p.drawText(r, int(Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap), str(t))
                p.end()

    def event(self, e):
        # drawn as MATLAB's HtmlTable: td padding 5px 10px at 12.5px (28 px a
        # row), th padding 7px 10px (30 px); a uitable keeps 23
        if e.type() == QEvent.DynamicPropertyChange and bytes(e.propertyName()) == b"html":
            on = bool(self.property("html"))
            self.verticalHeader().setDefaultSectionSize(28 if on else 23)
            self.horizontalHeader().setMinimumHeight(30 if on else 0)
            self._fit()
        return super().event(e)

    def set_frame(self, df: pd.DataFrame, *, editable=None) -> None:
        self.model_.set_frame(df, editable=editable)
        # a table drawn as MATLAB's HtmlTable keeps its columns as wide as
        # what is in them: the last one is not stretched to the edge
        if self.property("html"):
            self.horizontalHeader().setStretchLastSection(False)
        self.resizeColumnsToContents()
        for c in range(self.model_.columnCount()):
            self.setColumnWidth(c, min(max(self.columnWidth(c), 50), 240))
        # the column MATLAB gives '1x' takes what is left of the width
        st = self.property("stretch")
        if st is not None:
            h = self.horizontalHeader()
            cols = [str(c) for c in df.columns]
            k = cols.index(st) if isinstance(st, str) and st in cols else (st if isinstance(st, int) else -1)
            for c in range(self.model_.columnCount()):
                h.setSectionResizeMode(c, QHeaderView.Stretch if c == k else QHeaderView.Interactive)

    def selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.selectionModel().selectedRows()})

    def _fit(self):
        if not self.fit_rows:
            return
        n = min(max(self.model_.rowCount(), self.min_rows), self.max_rows)
        h = self.horizontalHeader().height() or 24
        self.setMinimumHeight(h + n * self.verticalHeader().defaultSectionSize() + 4)

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        if self.fit_rows:
            n = min(max(self.model_.rowCount(), self.min_rows), self.max_rows)
            s.setHeight(max(26, self.horizontalHeader().minimumHeight()) + n * self.verticalHeader().defaultSectionSize() + 4)
        return s

    def text(self) -> str:
        from ramansuite.util.tables import table_text
        return table_text(self.df)[0]


# =============================================================================
#  Plots
# =============================================================================
def configure_plots() -> None:
    pc = theme.plot_colors()
    pg.setConfigOptions(antialias=True, background=pc["background"], foreground=pc["foreground"])


def nice_limits(lo: float, hi: float, most: int = 10) -> tuple[float, float]:
    """MATLAB's automatic axis limits: the data's range widened to the ticks
    around it (a step of 1, 2 or 5 times a power of ten, 4 to 10 of them)."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return 0.0, 1.0
    if hi <= lo:
        d = abs(lo) * 0.1 or 1.0
        return lo - d, hi + d
    step = nice_step(lo, hi, most)
    a = math.floor(lo / step + 1e-9) * step
    b = math.ceil(hi / step - 1e-9) * step
    return a, b


def nice_step(lo: float, hi: float, most: int = 10) -> float:
    """The tick step MATLAB would choose: 1, 2, 2.5 or 5 times a power of ten,
    at most MOST ticks across the range."""
    span = abs(hi - lo)
    if not math.isfinite(span) or span <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(span / most))
    for m in (1, 2, 5, 10, 20):
        # a little slack: the limits are drawn a hair wider than the ticks
        # (nice_range), which must not push the step up to the next size
        if span / (m * p) <= most * (1 + 1e-3):
            return m * p
    return 20 * p


def label_style(px: int = 13) -> dict:
    """An axis label as MATLAB writes it: the interface's typeface, muted,
    a little larger than the tick labels."""
    return {"color": theme.hex(theme.colors()["Muted"]), "font-size": f"{px}px",
            "font-family": theme.font()}


def ticks_for(size: float, orientation: str = "left") -> int:
    """How many ticks MATLAB fits along an axis this many pixels long: about
    one per 60 px across, one per 25 px up; 3 to 10 (a 140 px fit plot is
    ticked 0, 200, ... 1000 as MATLAB ticks it)."""
    per = 60 if orientation in ("top", "bottom") else 25
    return int(min(10, max(3, size // per)))


class MatlabAxis(pg.AxisItem):
    """An axis ticked as MATLAB ticks it: one level of ticks at a round step,
    labelled out to the ends, no minor ticks, the labels as short as they
    can be (199.5, 199, 198.5)."""

    def tickStrings(self, values, scale, spacing):  # noqa: N802 (pyqtgraph's name)
        out = []
        for v in values:
            v = v * scale
            if abs(v) < 1e-12 * max(1.0, abs(spacing)):
                v = 0.0
            out.append(mlab.num2fmt("%.6g", round(v, 10)))
        return out

    def boundingRect(self):  # noqa: N802 (Qt's name)
        """Room for the labels at the two ends, half of which stands past the
        axis: pyqtgraph allows it without a grid but drops those labels (0 and
        1000, -2 and 2) once the grid is on; MATLAB always draws them."""
        br = super().boundingRect()
        if self.grid is not False and self.linkedView() is not None:
            r = self.mapRectFromParent(self.geometry())
            r = r.adjusted(0, -15, 0, 15) if self.orientation in ("left", "right") else r.adjusted(-15, 0, 15, 0)
            br = br | r
        return br

    def tickSpacing(self, minVal, maxVal, size):  # noqa: N802 (pyqtgraph's name)
        if not (math.isfinite(minVal) and math.isfinite(maxVal)) or maxVal <= minVal:
            return super().tickSpacing(minVal, maxVal, size)
        return [(nice_step(minVal, maxVal, ticks_for(size, self.orientation)), 0)]


class PlotToolbar(QFrame):
    """MATLAB's axes toolbar: at the top right of a plot while the pointer is
    over it, export, data tips, pan, zoom in, zoom out, restore view. A mode
    stays on (its button pressed, the bar kept up) until pressed again. Zoom
    out is not a mode: each press zooms out at once, about the middle."""

    BUTTONS = (("export", "export", "Export"),
               ("datatip", "datatip", "Data tips"),
               ("pan", "hand", "Pan"),
               ("zoomin", "zoom-in", "Zoom in"),
               ("zoomout", "zoom-out", "Zoom out"),
               ("home", "home", "Restore view"))

    def __init__(self, plot: "Plot"):
        super().__init__(plot)
        self.plot = plot
        self.setObjectName("plotToolbar")
        h = QHBoxLayout(self)
        h.setContentsMargins(3, 2, 3, 2)
        h.setSpacing(1)
        self.buttons: dict[str, QToolButton] = {}
        for key, icon, tip in self.BUTTONS:
            b = QToolButton(self)
            b.setIconSize(QSize(16, 16))
            b.setFixedSize(24, 22)
            b.setToolTip(tip)
            b.setCheckable(key in ("datatip", "pan", "zoomin"))
            b.clicked.connect(lambda *_, k=key: self.press(k))
            h.addWidget(b)
            self.buttons[key] = b
        self.retheme()
        self.adjustSize()
        self.hide()

    def retheme(self) -> None:
        """The bar's colours and icons, for the theme in force."""
        c = theme.colors()
        self.setStyleSheet(
            f"QFrame#plotToolbar {{ background: {theme.hex(c['Card'])}; border: 1px solid "
            f"{theme.hex(c['Border'])}; border-radius: 6px; }}"
            f"QToolButton {{ background: transparent; border: none; border-radius: 4px; padding: 0; "
            f"min-height: 0; }}"
            f"QToolButton:hover {{ background: {theme.hex(c['Hover'])}; }}"
            f"QToolButton:checked {{ background: {theme.hex(c['Tint'])}; }}")
        for key, icon, _ in self.BUTTONS:
            self.buttons[key].setIcon(theme.tinted(icon, c["Muted"], 16))

    def place(self) -> None:
        vb = self.plot.getPlotItem().getViewBox()
        r = self.plot.mapFromScene(vb.sceneBoundingRect()).boundingRect()
        right = r.right() if r.width() > 40 else self.plot.width() - 8
        top = r.top() if r.height() > 40 else 6
        self.move(max(0, right - self.width() - 4), max(0, top + 4))
        self.raise_()

    def press(self, key: str) -> None:
        p = self.plot
        if key == "home":
            p.home()
            return
        if key == "export":
            p.export_menu(self.buttons["export"])
            return
        if key == "zoomout":
            p.zoom_out()
            return
        p.set_mode("" if p.mode == key else key)

    def sync(self) -> None:
        for k, b in self.buttons.items():
            if b.isCheckable():
                b.setChecked(self.plot.mode == k)
        if self.plot.mode:
            self.place()
            self.show()


class Plot(pg.PlotWidget):
    """A fast live plot drawn like MATLAB's axes: white inside a box, ticks
    inward, muted axes, a bold title, MATLAB's automatic limits, an optional
    colour bar on the right (SpectrumSet.plotAll, Theme.styleOne for UIAxes)."""

    def __init__(self, parent=None, *, title: str = "", grid: bool = False):
        super().__init__(parent, axisItems={k: MatlabAxis(k) for k in ("left", "bottom", "top", "right")})
        pi = self.getPlotItem()
        vb = pi.getViewBox()
        # MATLAB's axes: drag pans, the wheel zooms, a double-click restores the
        # view; no auto-range "A" button and no right-click menu
        vb.setMouseMode(pg.ViewBox.PanMode)
        vb.setDefaultPadding(0.0)
        vb.setMenuEnabled(False)
        pi.setMenuEnabled(False)
        pi.hideButtons()
        self._nice = None
        self._home = None
        self._setting = False
        self.mode = ""
        self.tips: list = []
        vb.sigRangeChangedManually.connect(self._manual_range)
        self.scene().sigMouseClicked.connect(self._on_click)
        self.toolbar = PlotToolbar(self)
        pi.layout.setContentsMargins(4, 4, 14, 4)     # room for the last tick label
        self.legend = None
        self.cbar = None
        # the grid where MATLAB calls Theme.plotGrid (on unless turned off)
        self.grid_on = bool(grid and _prefs_get("PlotGrid", True))
        f = QFont(theme.font())
        f.setPixelSize(12)
        for name in ("left", "bottom", "top", "right"):
            pi.showAxis(name, True)
            ax = self.getAxis(name)
            ax.setTickFont(f)
            ax.setStyle(tickLength=-5, tickTextOffset=4, hideOverlappingLabels=False)
            if name in ("top", "right"):
                ax.setStyle(showValues=False)
        self._colours()
        self.title_text = ""
        self.setTitle(title)
        self.showGrid(x=self.grid_on, y=self.grid_on, alpha=0.18)

    def _colours(self) -> None:
        """The card behind the plot, the white axes and the muted ticks."""
        c = theme.colors()
        self.setBackground(theme.hex(c["Card"]))
        self.getPlotItem().getViewBox().setBackgroundColor(
            "#ffffff" if not theme.is_dark() else theme.hex(c["Card"]))
        muted = theme.hex(c["Muted"])
        for name in ("left", "bottom", "top", "right"):
            ax = self.getAxis(name)
            ax.setPen(pg.mkPen(muted, width=1))
            ax.setTextPen(pg.mkPen(muted))

    def retheme(self) -> None:
        """New colours after a change of theme; what is drawn is redrawn by
        its stage."""
        self._colours()
        self.setTitle(self.title_text, self.subtitle_text)
        if getattr(self, "_labels", None):
            self.labels(*self._labels)
        if self.cbar is not None:
            muted = theme.hex(theme.colors()["Muted"])
            ax = self.cbar.getAxis("right")
            ax.setPen(pg.mkPen(muted))
            ax.setTextPen(pg.mkPen(muted))

    # ---- text --------------------------------------------------------------------------
    def setTitle(self, title=None, subtitle: str = "", **kw) -> None:  # noqa: N802 (Qt's name)
        """The bold title, and (MATLAB's subtitle) a quieter line under it."""
        self.title_text = title or ""
        self.subtitle_text = subtitle or ""
        c = theme.colors()
        if title:
            html = f'<span style="font-family:{theme.font()}; font-weight:bold">{_html(title)}</span>'
            if subtitle:
                html += (f'<br><span style="font-family:{theme.font()}; font-weight:normal; '
                         f'color:{theme.hex(c["Muted"])}; font-size:10pt">{_html(subtitle)}</span>')
            self.getPlotItem().setTitle(html, color=theme.hex(c["Text"]), size="11pt")
        else:
            self.getPlotItem().setTitle(None)
        # two lines need the room of two
        pi = self.getPlotItem()
        if subtitle:
            pi.layout.setRowFixedHeight(0, 44)
            self._two_line = True
        elif getattr(self, "_two_line", False):
            pi.layout.setRowMinimumHeight(0, 0)
            pi.layout.setRowMaximumHeight(0, 16777215)
            self._two_line = False

    def clear_all(self, title: str = "") -> None:
        self.clear()
        self._nice = None
        self.tips = []
        if self.legend is not None:
            self.legend.clear()
        self.colorbar(None)
        self.setTitle(title or None)

    def labels(self, x: str = "", y: str = "") -> None:
        self._labels = (x, y)
        st = label_style()
        self.setLabel("bottom", x, **st)
        self.setLabel("left", y, **st)

    def drop_legend(self) -> None:
        """Take the legend away (the next add_legend makes a new one)."""
        if self.legend is not None:
            try:
                sc = self.legend.scene()
                if sc is not None:
                    sc.removeItem(self.legend)
            except RuntimeError:
                pass
            self.getPlotItem().legend = None
            self.legend = None

    def add_legend(self, offset=(-10, 10)):
        """A legend, boxless: OFFSET from a corner (pyqtgraph: positive x from
        the left, negative y from the bottom)."""
        if self.legend is None:
            self.legend = self.addLegend(offset=offset, brush=None, pen=None,
                                         labelTextColor=theme.hex(theme.colors()["Text"]))
        return self.legend

    # ---- limits ------------------------------------------------------------------------
    def nice_range(self, *, x: bool = True, y: bool = True) -> None:
        """MATLAB's limits for what is drawn: tight to the data, out to the ticks."""
        xs, ys = [], []
        marks = []
        for it in self.getPlotItem().listDataItems():
            try:
                xd, yd = it.getData()
            except Exception:  # noqa: BLE001
                continue
            if xd is None or yd is None or len(xd) == 0:
                continue
            xd = np.asarray(xd, float)
            yd = np.asarray(yd, float)
            k = np.isfinite(xd) & np.isfinite(yd)
            if k.any():
                xs += [xd[k].min(), xd[k].max()]
                ys += [yd[k].min(), yd[k].max()]
                opts = getattr(it, "opts", {}) or {}
                if opts.get("symbol") is not None or isinstance(it, pg.ScatterPlotItem):
                    size = float(opts.get("symbolSize", opts.get("size", 7)) or 7)
                    marks.append((xd[k], yd[k], size / 2 + 1.5))
        # error bars count, whole, as MATLAB's errorbar limits do
        for it in self.getPlotItem().items:
            if isinstance(it, pg.ErrorBarItem):
                o = it.opts
                if o.get("x") is None or o.get("y") is None:
                    continue
                ex, ey = np.asarray(o["x"], float), np.asarray(o["y"], float)

                def half(key, pair):
                    v = o.get(pair)
                    if v is None and o.get(key) is not None:
                        v = np.asarray(o[key], float) / 2
                    return np.zeros_like(ey) if v is None else np.broadcast_to(np.asarray(v, float), ey.shape)
                lo_y, hi_y = ey - half("height", "bottom"), ey + half("height", "top")
                lo_x, hi_x = ex - half("width", "left"), ex + half("width", "right")
                for arr, out in ((lo_y, ys), (hi_y, ys), (lo_x, xs), (hi_x, xs)):
                    a = arr[np.isfinite(arr)]
                    if a.size:
                        out += [a.min(), a.max()]
        if not xs:
            return
        self._marks = marks
        self._nice = ((min(xs), max(xs)) if x else None, (min(ys), max(ys)) if y else None)
        self._apply_nice()

    def _room_for_marks(self, a: float, b: float, axis: int, px: float) -> tuple:
        """MATLAB draws a marker whole when its point is inside the axes; here
        the box clips what crosses it. So a limit with markers sitting on it
        moves out by a marker's radius, no more."""
        marks = self.__dict__.get("_marks") or []
        if not marks or px <= 0 or b <= a:
            return a, b
        upp = (b - a) / px
        lo_pad = hi_pad = 0.0
        for mx, my, r in marks:
            v = mx if axis == 0 else my
            if v.size == 0:
                continue
            d = r * upp
            if np.any(np.abs(v - a) < d):
                lo_pad = max(lo_pad, d)
            if np.any(np.abs(v - b) < d):
                hi_pad = max(hi_pad, d)
        return a - lo_pad, b + hi_pad

    def nice_y(self, lo: float, hi: float) -> None:
        """MATLAB's limits on y alone, for data LO..HI (x is set by the caller)."""
        self._marks = []
        self._nice = (None, (lo, hi))
        self._apply_nice()

    def _apply_nice(self) -> None:
        """The limits out to the ticks the axes will draw at their size now,
        again whenever the plot is resized, as MATLAB's automatic limits are,
        until the range is zoomed or panned by hand."""
        if self._nice is None:
            return
        xr, yr = self._nice
        vb = self.getPlotItem().getViewBox()
        w = vb.width() if vb.width() > 20 else self.width() - 80
        h = vb.height() if vb.height() > 20 else self.height() - 70
        # a hair wider than the limits, so the ticks at the two ends are drawn
        self._setting = True
        try:
            if xr is not None:
                a, b = nice_limits(*xr, ticks_for(w, "bottom"))
                a, b = self._room_for_marks(a, b, 0, w)
                vb.setXRange(a - 1e-4 * (b - a), b + 1e-4 * (b - a), padding=0)
            if yr is not None:
                a, b = nice_limits(*yr, ticks_for(h, "left"))
                a, b = self._room_for_marks(a, b, 1, h)
                vb.setYRange(a - 1e-4 * (b - a), b + 1e-4 * (b - a), padding=0)
        finally:
            self._setting = False
        self._home = (self._nice, vb.viewRange())

    def _manual_range(self, *a) -> None:
        self._nice = None

    # ---- the axes toolbar (MATLAB's: export, data tips, pan, zoom, restore view) ----
    def home(self) -> None:
        """Restore view: the limits the plot was last drawn with."""
        vb = self.getPlotItem().getViewBox()
        if self._home is None:
            vb.autoRange(padding=0)
            self.nice_range()
            return
        nice, (xr, yr) = self._home
        vb.setRange(xRange=xr, yRange=yr, padding=0)
        if nice is not None:
            self._nice = nice
            self._apply_nice()

    def zoom_out(self, factor: float = 2.0) -> None:
        """Zoom out by FACTOR about the middle of the view (the toolbar's zoom
        out: one press, one step, no click on the plot needed)."""
        vb = self.getPlotItem().getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        vb.scaleBy((factor, factor), center=pg.Point((x0 + x1) / 2, (y0 + y1) / 2))
        self._nice = None

    def set_mode(self, mode: str) -> None:
        """'' (drag pans), 'pan', 'zoomin' (a click zooms in, a drag zooms to
        the box), 'zoomout' (a click zooms out) or 'datatip' (a click labels
        the nearest point). While a mode is on, a click on the plot does only
        that, it does not also add a peak or a point."""
        self.mode = mode
        vb = self.getPlotItem().getViewBox()
        vb.setMouseMode(pg.ViewBox.RectMode if mode == "zoomin" else pg.ViewBox.PanMode)
        vb.setMouseEnabled(mode != "datatip", mode != "datatip")
        self.setCursor(Qt.CrossCursor if mode in ("zoomin", "zoomout", "datatip") else Qt.ArrowCursor)
        self.toolbar.sync()

    def _on_click(self, ev) -> None:
        vb = self.getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pt = vb.mapSceneToView(ev.scenePos())
        if ev.double() and not self.mode:
            self.home()
        elif self.mode == "zoomin":
            vb.scaleBy((0.5, 0.5), center=pt)
            self._nice = None
        elif self.mode == "zoomout":
            vb.scaleBy((2, 2), center=pt)
            self._nice = None
        elif self.mode == "datatip":
            self.data_tip(ev.scenePos())

    def data_tip(self, scene_pos):
        """A tip on the data point nearest SCENE_POS: its x and y."""
        vb = self.getPlotItem().getViewBox()
        best = None
        for it in self.getPlotItem().listDataItems():
            try:
                xd, yd = it.getData()
            except Exception:  # noqa: BLE001
                continue
            if xd is None or len(xd) == 0:
                continue
            xd = np.asarray(xd, float)
            yd = np.asarray(yd, float)
            k = np.isfinite(xd) & np.isfinite(yd)
            if not k.any():
                continue
            xd, yd = xd[k], yd[k]
            P = [vb.mapViewToScene(pg.Point(float(a), float(b))) for a, b in
                 zip(xd[:: max(1, xd.size // 4000)], yd[:: max(1, xd.size // 4000)])]
            d = np.array([(q.x() - scene_pos.x()) ** 2 + (q.y() - scene_pos.y()) ** 2 for q in P])
            i = int(np.argmin(d))
            if best is None or d[i] < best[0]:
                step = max(1, xd.size // 4000)
                best = (d[i], xd[i * step], yd[i * step])
        if best is None or best[0] > 40 ** 2:
            return None
        _, x, y = best
        c = theme.colors()
        dot = pg.ScatterPlotItem([x], [y], size=7, brush=pg.mkBrush(theme.hex(c["Text"])), pen=None)
        txt = pg.TextItem(html=f'<span style="font-family:{theme.font()}; font-size:11px; color:#222222">'
                               f'X {mlab.num2fmt("%.6g", x)}<br>Y {mlab.num2fmt("%.6g", y)}</span>',
                          anchor=(0, 1.1), fill=pg.mkBrush(255, 255, 255, 235), border=pg.mkPen("#9a9a9a"))
        # above the point, or below it near the top; left of it near the right edge
        (x0, x1), (y0, y1) = vb.viewRange()
        fx = (x - x0) / (x1 - x0) if x1 > x0 else 0.5
        fy = (y - y0) / (y1 - y0) if y1 > y0 else 0.5
        txt.setAnchor((1.05 if fx > 0.75 else -0.05, -0.1 if fy > 0.6 else 1.1))
        txt.setPos(x, y)
        for item in (dot, txt):
            self.addItem(item, ignoreBounds=True)
        self.tips.append((dot, txt))
        return x, y

    def export_menu(self, anchor) -> None:
        from PySide6.QtWidgets import QMenu
        m = QMenu(self)
        m.addAction("Save as...", self.save_image)
        m.addAction("Copy as image", self.copy_image)
        m.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def _image(self):
        self.toolbar.hide()
        img = self.grab()
        return img

    def save_image(self, file: str = "") -> str:
        from PySide6.QtWidgets import QFileDialog
        if not file:
            file, _ = QFileDialog.getSaveFileName(self, "Save the plot", "plot.png",
                                                  "PNG image (*.png);;JPEG image (*.jpg)")
        if file:
            self._image().save(file)
        return file

    def copy_image(self) -> None:
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setPixmap(self._image())

    def enterEvent(self, ev):  # noqa: N802 (Qt's name)
        super().enterEvent(ev)
        self.toolbar.place()
        self.toolbar.show()

    def leaveEvent(self, ev):  # noqa: N802 (Qt's name)
        super().leaveEvent(ev)
        if not self.mode:
            self.toolbar.hide()

    def resizeEvent(self, ev):  # noqa: N802 (Qt's name)
        super().resizeEvent(ev)
        if self.__dict__.get("_nice") is not None:     # (none while it is being built)
            self._apply_nice()
        if self.__dict__.get("cbar") is not None:
            self._settle()
        tb = self.__dict__.get("toolbar")
        if tb is not None:
            tb.place()

    # ---- the colour bar --------------------------------------------------------------------
    def colorbar(self, cbar) -> None:
        """A colour bar on the right, labelled (CBAR: dict map, lim, label), or none."""
        pi = self.getPlotItem()
        if cbar is None:
            if self.cbar is not None:
                try:
                    self.getPlotItem().layout.removeItem(self.cbar)
                    self.cbar.setParentItem(None)
                    self.scene().removeItem(self.cbar)
                except Exception:  # noqa: BLE001
                    pass
                self.cbar = None
            if getattr(self, "cbar_title", None) is not None:
                try:
                    self.getPlotItem().layout.removeItem(self.cbar_title)
                    self.scene().removeItem(self.cbar_title)
                except Exception:  # noqa: BLE001
                    pass
                self.cbar_title = None
            return
        cmap = pg.ColorMap(np.linspace(0, 1, len(cbar["map"])),
                           [tuple(int(round(255 * v)) for v in rgb) for rgb in cbar["map"]])
        lo, hi = cbar["lim"]
        if self.cbar is None:
            self.cbar = pg.ColorBarItem(values=(lo, hi), colorMap=cmap, interactive=False,
                                        width=14, orientation="vertical")
            pi.layout.addItem(self.cbar, 2, 5)
            c = theme.colors()
            f = QFont(theme.font())
            f.setPixelSize(11)
            ax = self.cbar.getAxis("right")
            ax.setPen(pg.mkPen(theme.hex(c["Muted"])))
            ax.setTextPen(pg.mkPen(theme.hex(c["Muted"])))
            ax.setTickFont(f)
        else:
            self.cbar.setColorMap(cmap)
            self.cbar.setLevels((lo, hi))
        # written across the top of the bar, short ("T (K)"): run down its side,
        # the label fell outside a plot in a card and was cut off (plotAll)
        title = short_bar_label(cbar.get("label", ""))
        if getattr(self, "cbar_title", None) is None:
            self.cbar_title = pg.LabelItem("", justify="center")
            pi.layout.addItem(self.cbar_title, 1, 5)
        self.cbar_title.setText(title, color=theme.hex(theme.colors()["Muted"]), size="11px")
        self._settle()

    def _settle(self) -> None:
        """Lay the plot's items out now. Added while the plot is hidden (a
        stage not on screen), an item such as the colour bar is otherwise
        left at the top-left corner until something else forces a layout."""
        lay = self.getPlotItem().layout
        lay.invalidate()
        lay.activate()

    def showEvent(self, ev):  # noqa: N802 (Qt's name)
        super().showEvent(ev)
        if self.__dict__.get("cbar") is not None:
            self._settle()
            # and again once the stage has its final size
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, lambda: self.cbar is not None and self._settle())

    def set_grid(self, on: bool) -> None:
        self.grid_on = bool(on)
        self.showGrid(x=self.grid_on, y=self.grid_on, alpha=0.18)

    # ---- drawing ---------------------------------------------------------------------------
    def line(self, x, y, *, colour=None, width: float = 1.1, name: str = None, style=None,
             decimated: bool = True, symbol=None, symbol_size: float = 5):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if decimated and symbol is None:
            x, y = decimate(x, y)
        pen = pg.mkPen(colour if colour is not None else theme.plot_colors()["accent"], width=width,
                       style=style or Qt.SolidLine) if width > 0 else None
        kw = {}
        if symbol is not None:
            c = colour if colour is not None else theme.plot_colors()["accent"]
            kw = dict(symbol=symbol, symbolSize=symbol_size, symbolBrush=pg.mkBrush(c),
                      symbolPen=pg.mkPen(c))
        return self.plot(x, y, pen=pen, name=name, **kw)

    def errorbars(self, x, y, e, *, colour=None):
        e = np.where(np.isfinite(e), e, 0)
        c = colour if colour is not None else theme.plot_colors()["accent"]
        item = pg.ErrorBarItem(x=np.asarray(x, float), y=np.asarray(y, float), height=2 * e,
                               beam=0, pen=pg.mkPen(c, width=1))
        self.addItem(item)
        return item


def plot_all(p: "Plot", S, colour_by: str = "", *, offset: float = 0.0, highlight: int = 0):
    """A whole set on P, coloured by a variable with its bar (SpectrumSet.plotAll):
    lines 1.1 wide, the HIGHLIGHT-th (1-based) 2.4 wide, axis labels from the units."""
    from ramansuite.figures import x_label, y_label
    if S is None or S.n_spectra == 0:
        return []
    cols, bar = line_colours(S, colour_by)
    out = []
    for i in range(S.n_spectra):
        s = S.get(i)
        out.append(p.line(s.x, s.y + i * offset, colour=cols[i], width=2.4 if i + 1 == highlight else 1.1))
    p.labels(tex_text(x_label(S.x_unit)), tex_text(y_label(S.y_unit)))
    p.colorbar(bar)
    p.nice_range()
    return out


def tex_text(s: str) -> str:
    """A TeX label as plain text for a live plot: "Raman shift (cm^{-1})" ->
    "Raman shift (cm⁻¹)", "\\omega_0" -> "ω₀"."""
    s = str(s)
    for a, b in (("^{-1}", "⁻¹"), ("^-1", "⁻¹"), ("^{-2}", "⁻²"), ("^{2}", "²"), ("^2", "²"),
                 (r"\mu ", "µ"), (r"\mu", "µ"), (r"\omega", "ω"), (r"\Gamma", "Γ"), (r"\gamma", "γ"),
                 (r"\chi", "χ"), (r"\Delta", "Δ"), (r"\alpha", "α"), (r"\beta", "β"), ("_0", "₀"),
                 ("_{0}", "₀"), ("{", ""), ("}", "")):
        s = s.replace(a, b)
    return s


def short_bar_label(label: str) -> str:
    """A colour bar's title, short enough to sit across the top of the bar:
    "Temperature (K)" -> "T (K)". A variable without a usual symbol keeps its
    name (shortBarLabel)."""
    import re
    t = str(label)
    sym = dict(Temperature="T", Pressure="P", Field="B", Time="t", Position="x", Power="P")
    m = re.match(r"^\s*([A-Za-z]+)\s*(\(.*\))?\s*$", t)
    if not m or m.group(1) not in sym:
        return t
    return (sym[m.group(1)] + " " + (m.group(2) or "")).strip()


def _html(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _prefs_get(name, default):
    from . import prefs
    return prefs.get(name, default)


def line_colours(S, var: str = "", cmap: str = "turbo"):
    """One colour per spectrum by the value of VAR, and the colour bar to read
    them against, or None (SpectrumSet.lineColours): no VAR, or one that is
    not a number, tells them apart by their place; one value for all gives
    one colour; a spectrum with no value is grey."""
    from ramansuite.figures import colormap
    n = S.n_spectra
    v = None
    if var and var in S.vars and pd.api.types.is_numeric_dtype(S.meta[var]) \
            and not pd.api.types.is_bool_dtype(S.meta[var]):
        v = S.meta[var].to_numpy(float)
    if v is None or not np.isfinite(v).any():
        m = colormap(cmap, max(n, 2))
        return [rgb255(m[k]) for k in range(n)], None
    ok = np.isfinite(v)
    lo, hi = float(v[ok].min()), float(v[ok].max())
    cols = [rgb255((0.62, 0.62, 0.66))] * n
    if hi == lo:
        return [rgb255((0.15, 0.35, 0.65)) if ok[i] else cols[i] for i in range(n)], None
    m = colormap(cmap, 256)
    for i in range(n):
        if ok[i]:
            cols[i] = rgb255(m[int(round((v[i] - lo) / (hi - lo) * 255))])
    from ramansuite.util.variables import label
    try:
        lab = label(var)
    except Exception:  # noqa: BLE001
        lab = var
    return cols, dict(map=np.asarray(m), lim=(lo, hi), label=lab)


def rgb255(c) -> tuple:
    return tuple(int(round(255 * v)) for v in c[:3])


def turbo(n: int):
    from ramansuite.figures import colours
    return [rgb255(c) for c in colours("turbo", max(n, 1))]


class RangePicker:
    """A lo/hi pair picked on a plot (RangePicker.m): the number fields and
    the plot stay in step. As a shaded band (the Data stage's background
    range), or, EDGES, as the fit's range: the outside shaded, two edges
    to drag, "fit from" and "fit to" beside them. Pick arms a drag that sets
    the range afresh."""

    GREY = (107, 115, 133)

    def __init__(self, plot: Plot, lo: QDoubleSpinBox, hi: QDoubleSpinBox, *,
                 on_change: Callable = None, colour=(51, 115, 204, 26), edges: bool = False):
        self.plot, self.lo, self.hi, self.on_change = plot, lo, hi, on_change
        self.edges = edges
        self.region = pg.LinearRegionItem(values=(lo.value(), hi.value()), brush=pg.mkBrush(*colour),
                                          movable=True)
        self.region.setZValue(-10)
        self.region.sigRegionChangeFinished.connect(self._from_region)
        lo.valueChanged.connect(self._from_fields)
        hi.valueChanged.connect(self._from_fields)
        self.visible = False
        self.armed = False
        self.edge_items: list = []
        self.say: Callable | None = None      # the status line (App.say), when there is one

    def show(self, tf: bool = True) -> None:
        if tf and not self.visible:
            self.plot.addItem(self.region)
        elif not tf and self.visible:
            self.plot.removeItem(self.region)
        self.visible = tf

    def reattach(self) -> None:
        """After plot.clear(): put the region back if it was showing."""
        if self.visible:
            self.plot.addItem(self.region)

    def arm(self, on: bool) -> None:
        """Pick: a band to drag across the plot; letting go sets the range."""
        self.armed = bool(on)
        if self.say:
            self.say("Drag across the plot to set the range. Press Pick again to cancel." if on
                     else "Range pick cancelled.")
        if on:
            vb = self.plot.getPlotItem().getViewBox()
            x0, x1 = vb.viewRange()[0]
            a, b = self.value()
            if not b > a:
                a, b = x0 + 0.3 * (x1 - x0), x0 + 0.7 * (x1 - x0)
            self.region.setRegion((a, b))
        self.show(on)

    def draw_edges(self) -> None:
        """The range as a shaded exterior with two draggable edges, only when
        the axes show more than the range itself."""
        self.edge_items = []
        if self.armed:
            self.reattach()
            return
        lo, hi = self.lo.value(), self.hi.value()
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            return
        vb = self.plot.getPlotItem().getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        if lo <= x0 and hi >= x1:
            return
        g = self.GREY
        for a, b in ((x0, lo), (hi, x1)):
            if b > a:
                sh = pg.LinearRegionItem(values=(a, b), brush=pg.mkBrush(*g, 28), movable=False,
                                         pen=pg.mkPen(None))
                sh.setZValue(-20)
                for ln in sh.lines:
                    ln.setPen(pg.mkPen(None))
                self.plot.addItem(sh)
                self.edge_items.append(sh)
        for side, v in (("lower", lo), ("upper", hi)):
            ln = pg.InfiniteLine(v, angle=90, movable=True, pen=pg.mkPen(g, width=1.6),
                                 hoverPen=pg.mkPen((38, 107, 204), width=2.2))
            ln.addMarker(">|" if side == "lower" else "|<", position=0.94, size=9)
            lab = pg.TextItem("fit from " + mlab.num2fmt("%g", v) if side == "lower"
                              else "fit to " + mlab.num2fmt("%g", v),
                              color=(64, 64, 72) if not theme.is_dark() else theme.hex(theme.colors()["Muted"]),
                              anchor=(1, 1) if side == "lower" else (0, 1))
            f = QFont(theme.font())
            f.setPixelSize(10)
            lab.setFont(f)
            lab.setPos(v, y0 + 0.03 * (y1 - y0))
            # outside the edge, in the shaded margin, as MATLAB puts it; but
            # inside when the margin is narrower than the words, never cut
            from PySide6.QtGui import QFontMetrics
            room = (v - x0 if side == "lower" else x1 - v) * vb.width() / max(x1 - x0, 1e-12)
            if QFontMetrics(f).horizontalAdvance(lab.textItem.toPlainText()) + 8 > room:
                lab.setAnchor((0, 1) if side == "lower" else (1, 1))
            ln.side = side
            ln.sigPositionChangeFinished.connect(self._from_edge)
            self.plot.addItem(ln)
            self.plot.addItem(lab)
            self.edge_items += [ln, lab]

    def _from_edge(self, ln):
        w = self.lo if ln.side == "lower" else self.hi
        w.setValue(float(ln.value()))

    def _from_region(self):
        a, b = self.region.getRegion()
        for w, v in ((self.lo, a), (self.hi, b)):
            w.blockSignals(True)
            w.setValue(float(v))
            w.blockSignals(False)
        picked = self.armed and self.edges
        if picked:
            self.armed = False
            self.show(False)
            btn = getattr(self, "button", None)
            if btn is not None:
                btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(False)
        if self.on_change:
            self.on_change()
        if picked and self.say:
            self.say("Range set to %.6g - %.6g.", a, b)

    def _from_fields(self):
        self.region.blockSignals(True)
        self.region.setRegion((self.lo.value(), self.hi.value()))
        self.region.blockSignals(False)
        if self.on_change:
            self.on_change()

    def value(self):
        a, b = sorted((self.lo.value(), self.hi.value()))
        return a, b


# =============================================================================
#  matplotlib inside the window (the Figures stage draws with studio)
# =============================================================================
def mpl_canvas(parent=None):
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6, 4.5), facecolor="white")
    canvas = FigureCanvasQTAgg(fig)
    canvas.setParent(parent)
    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    return canvas


# =============================================================================
#  Information as tiles (InfoPanel.m)
# =============================================================================
class InfoPanel(QWidget):
    """Sections of key / value tiles: a small uppercase title, an optional
    link on the right (ON_ACTION(key)), the tiles in COLS columns, or a
    dashed note. Each value is coloured by its kind: "", good, warn, bad,
    muted, accent."""

    def __init__(self, parent=None, *, on_action: Callable = None):
        super().__init__(parent)
        self.on_action = on_action
        self.sections: list[dict] = []
        self.lay = vbox(self, margins=(1, 2, 1, 2), spacing=12)
        self.lay.addStretch(1)

    @staticmethod
    def item(k, v, kind: str = "", tip: str = "") -> dict:
        return dict(k=str(k), v=str(v), kind=kind, tip=tip)

    @staticmethod
    def section(title: str, items=(), *, note: str = "", action: str = "", key: str = "",
                cols: int = 3) -> dict:
        return dict(title=title, items=list(items or []), note=note, action=action, key=key, cols=cols)

    def update(self, sections=None) -> None:
        if sections is not None:
            self.sections = list(sections)
        while self.lay.count():
            it = self.lay.takeAt(0)
            w = it.widget()
            if w is not None:
                # hidden, not unparented: a section added a moment ago still has
                # a show queued, and without a parent it would show as a window
                w.hide()
                w.deleteLater()
        for s in self.sections:
            sec = QWidget()
            sv = vbox(sec, spacing=6)
            hd = hbox(spacing=4)
            t = QLabel(s["title"].upper())
            t.setObjectName("infoTitle")
            hd.addWidget(t, 1)
            if s["action"]:
                a = QPushButton(s["action"])
                a.setObjectName("infoLink")
                a.setCursor(Qt.PointingHandCursor)
                a.clicked.connect(lambda *_, k=s["key"]: self.act(k))
                hd.addWidget(a)
            sv.addLayout(hd)
            if s["items"]:
                g = QGridLayout()
                g.setSpacing(6)
                cols = max(1, int(s["cols"]))
                for i, d in enumerate(s["items"]):
                    tile = QFrame()
                    tile.setObjectName("infoTile")
                    tile.setProperty("kind", d.get("kind", ""))
                    if d.get("tip"):
                        tile.setToolTip(d["tip"])
                    tv = vbox(tile, margins=(9, 5, 9, 5), spacing=1)
                    k = ElidedLabel(d["k"])
                    k.setObjectName("infoKey")
                    v = ElidedLabel(d["v"])
                    v.setObjectName("infoValue")
                    v.setProperty("kind", d.get("kind", ""))
                    # the lines as tall as the page's (a tile 40 px, as MATLAB draws it)
                    k.setFixedHeight(13)
                    v.setFixedHeight(16)
                    tv.addWidget(k)
                    tv.addWidget(v)
                    g.addWidget(tile, i // cols, i % cols)
                for c in range(cols):
                    g.setColumnStretch(c, 1)
                sv.addLayout(g)
            if s["note"]:
                n = QLabel(s["note"])
                n.setObjectName("infoNote")
                n.setWordWrap(True)
                sv.addWidget(n)
            self.lay.addWidget(sec)
        self.lay.addStretch(1)

    def act(self, key: str) -> None:
        if self.on_action is not None:
            self.on_action(key)

    def text(self) -> str:
        L = []
        for s in self.sections:
            L.append(s["title"].upper())
            if s["items"]:
                L.append("  ·  ".join(f"{i['k']}: {i['v']}" for i in s["items"]))
            if s["note"]:
                L.append(s["note"])
        return "\n".join(L)


# MATLAB's axes colour order (the lines colormap): the colour of each curve.
MATLAB_LINES = [(0, 0.447, 0.741), (0.850, 0.325, 0.098), (0.929, 0.694, 0.125), (0.494, 0.184, 0.556),
                (0.466, 0.674, 0.188), (0.301, 0.745, 0.933), (0.635, 0.078, 0.184)]


def line_colours_matlab(n: int) -> list[tuple]:
    """N colours of MATLAB's lines colormap, as 0-255 tuples."""
    return [rgb255(MATLAB_LINES[k % len(MATLAB_LINES)]) for k in range(max(n, 1))]


# =============================================================================
#  Pill tabs (PillTabs.m, HtmlList "tabs")
# =============================================================================
class PillTabs(QWidget):
    """Tabs drawn as a row of pills: rounded, bordered, the chosen one in the
    accent's tint. The bar and the pages may live apart (the pages in a card
    of their own): BAR is the strip of pills, PAGES the stack."""

    currentChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QStackedWidget
        self.bar = QWidget()
        self.bar.setObjectName("pillBar")
        self.bar_lay = hbox(self.bar, margins=(2, 3, 2, 3), spacing=8)
        self.bar_lay.addStretch(1)
        self.pages = QStackedWidget()
        self.buttons: list[QPushButton] = []
        self.titles: list[str] = []

    def addTab(self, page: QWidget, title: str) -> int:  # noqa: N802 (QTabWidget's name)
        b = QPushButton(title.strip())
        b.setObjectName("pill")
        b.setCheckable(True)
        b.setFixedHeight(32)
        b.setCursor(Qt.PointingHandCursor)
        k = len(self.buttons)
        b.clicked.connect(lambda *_, k=k: self.setCurrentIndex(k))
        self.bar_lay.insertWidget(self.bar_lay.count() - 1, b)
        self.buttons.append(b)
        self.titles.append(title.strip())
        self.pages.addWidget(page)
        if k == 0:
            b.setChecked(True)
        return k

    def count(self) -> int:
        return len(self.buttons)

    def currentIndex(self) -> int:  # noqa: N802
        return self.pages.currentIndex()

    def setCurrentIndex(self, k: int) -> None:  # noqa: N802
        if not 0 <= k < len(self.buttons):
            return
        changed = k != self.pages.currentIndex()
        self.pages.setCurrentIndex(k)
        for i, b in enumerate(self.buttons):
            b.setChecked(i == k)
        if changed:
            self.currentChanged.emit(k)

    def widget(self, k: int) -> QWidget:
        return self.pages.widget(k)

    def tabText(self, k: int) -> str:  # noqa: N802
        return self.titles[k]


# =============================================================================
#  ParamTuner (ParamTuner.m): a model's parameters as cards, each with a
#  three-handle slider
# =============================================================================
def tuner_fmt(v: float) -> str:
    """A number as the cards write it: Inf, 1.2340e+5 when very large or
    small, else up to six significant figures."""
    v = float(v)
    if not math.isfinite(v):
        return "Inf" if v > 0 else "-Inf"
    a = abs(v)
    if a != 0 and (a < 1e-3 or a >= 1e5):
        m, e = f"{v:.4e}".split("e")
        return f"{m}e{int(e):+d}"
    return f"{v:.6g}"


def tuner_number(text: str) -> float:
    """What was typed in a card's box: inf, -inf, ∞ and plain numbers; NaN
    for anything else."""
    t = str(text).strip().lower()
    if t in ("inf", "+inf", "∞"):
        return math.inf
    if t in ("-inf", "−∞", "-∞"):
        return -math.inf
    try:
        return float(t)
    except ValueError:
        return math.nan


class _TunerTrack(QWidget):
    """The slider of one card: the track from TMIN to TMAX, the span between
    the bounds tinted, the bounds as two round handles and the value as a
    bar between them. A handle dragged moves its value; the value stays
    between the bounds."""

    def __init__(self, card):
        super().__init__(card)
        self.card = card
        self.setFixedHeight(30)
        self.setMouseTracking(True)
        self.grab = ""

    def _x(self, v: float) -> float:
        c = self.card
        t0, t1 = c.t0, c.t1
        f = 0.0 if t1 <= t0 else (v - t0) / (t1 - t0)
        f = min(max(f, 0.0), 1.0)
        return 8 + f * (self.width() - 16)

    def _v(self, x: float) -> float:
        c = self.card
        f = min(max((x - 8) / max(self.width() - 16, 1), 0.0), 1.0)
        return c.t0 + f * (c.t1 - c.t0)

    def paintEvent(self, ev):  # noqa: N802 (Qt's name)
        c = self.card
        th = theme.colors()
        acc = QColor.fromRgbF(*th["Accent"][:3])
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if c.fixed:
            p.setOpacity(0.45)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#E1E6EE"))
        p.drawRoundedRect(8, 13, self.width() - 16, 4, 2, 2)
        a, b = self._x(c.lo), self._x(c.hi)
        span = QColor(acc)
        span.setAlphaF(0.35)
        p.setBrush(span)
        p.drawRoundedRect(int(a), 13, max(int(b - a), 0), 4, 2, 2)
        from PySide6.QtGui import QPen
        p.setBrush(QColor.fromRgbF(*th["Card"][:3]))
        p.setPen(QPen(acc, 2))
        for x in (a, b):
            p.drawEllipse(int(x) - 7, 15 - 7, 14, 14)
        p.setPen(Qt.NoPen)
        p.setBrush(acc)
        x = self._x(c.v)
        p.drawRoundedRect(int(x) - 6, 15 - 11, 12, 22, 5, 5)
        p.end()

    def mousePressEvent(self, ev):  # noqa: N802
        c = self.card
        x = ev.position().x()
        near = sorted(((abs(x - self._x(c.v)), "v"), (abs(x - self._x(c.lo)), "l"),
                       (abs(x - self._x(c.hi)), "u")), key=lambda t: (t[0], t[1] != "v"))
        if near[0][0] > 12:
            return
        which = near[0][1]
        if which == "v" and c.fixed:
            return
        self.grab = which
        c.tuner.dragging = True
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, ev):  # noqa: N802
        c = self.card
        if not self.grab:
            near = min(abs(ev.position().x() - self._x(v)) for v in (c.v, c.lo, c.hi))
            self.setCursor(Qt.OpenHandCursor if near <= 12 else Qt.ArrowCursor)
            return
        v = self._v(ev.position().x())
        if self.grab == "v":
            c.v = min(max(v, c.lo), c.hi)
            c.show_value()
            c.tuner.emit(c.name, "Slide", c.v, False)
        elif self.grab == "l":
            c.lo = min(v, c.v)
            c.lower_box.setText(tuner_fmt(c.lo))
        else:
            c.hi = max(v, c.v)
            c.upper_box.setText(tuner_fmt(c.hi))
        self.update()

    def mouseReleaseEvent(self, ev):  # noqa: N802
        c = self.card
        which, self.grab = self.grab, ""
        c.tuner.dragging = False
        self.setCursor(Qt.OpenHandCursor)
        if which == "v":
            c.tuner.emit(c.name, "Slide", c.v, True)
        elif which:
            c.tuner.emit(c.name, "Lower" if which == "l" else "Upper", c.lo if which == "l" else c.hi, True)
        if not c.underMouse():
            c.leave()


class _TunerCard(QFrame):
    """One parameter: its symbol and what it is, its value and a lock (Fix);
    the slider; boxes for the lower bound, the value and the upper bound.
    Compact: one line and a thin bar, the rest while the pointer is on it."""

    def __init__(self, tuner, c: dict):
        super().__init__()
        self.tuner = tuner
        self.name = str(c["name"])
        self.fixed = bool(c.get("fixed", False))
        self.v = float(c["value"])
        lo, hi = float(c["lower"]), float(c["upper"])
        self.t0, self.t1 = float(c["tmin"]), float(c["tmax"])
        if not self.t1 > self.t0:
            self.t1 = self.t0 + 1
        self.lo = lo if math.isfinite(lo) else self.t0
        self.hi = hi if math.isfinite(hi) else self.t1
        th = theme.colors()
        bd, mut = theme.hex(th["Border"]), theme.hex(th["Muted"])
        self.setObjectName("tunerCard")
        card = theme.hex(th["Card"])
        # fixed: a shade off the card (#FAFBFD on white)
        tint = theme.hex(tuple(0.9 * a + 0.1 * b for a, b in zip(th["Card"][:3], th["Border"][:3])))
        bg = tint if self.fixed else card
        self.setStyleSheet(
            f"QFrame#tunerCard {{ border: 1px solid {bd}; border-radius: 10px; background: {bg}; }}"
            f"QFrame#tunerCard QLabel {{ background: transparent; border: none; }}")
        v = QVBoxLayout(self)
        compact = tuner.compact
        v.setContentsMargins(10, 7, 10, 7) if compact else v.setContentsMargins(12, 9, 12, 10)
        v.setSpacing(4)
        hd = QHBoxLayout()
        hd.setSpacing(8)
        sym = QLabel(str(c.get("symbol", self.name)))
        f = sym.font()
        f.setBold(True)
        f.setPixelSize(13)
        sym.setFont(f)
        hd.addWidget(sym)
        what = ElidedLabel(str(c.get("what", "") or ""))
        what.setStyleSheet(f"color: {mut};")
        what.setToolTip(self.name)
        what.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        hd.addWidget(what, 1)
        self.value_box = self._box(tuner_fmt(self.v), "Value")
        self.value_box.setFixedWidth(84 if compact else 96)
        self.value_box.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        hd.addWidget(self.value_box)
        if tuner.show_lock:
            L = QToolButton()
            L.setCheckable(True)
            L.setChecked(self.fixed)
            L.setFixedSize(24 if compact else 26, 24 if compact else 26)
            L.setIcon(QIcon(theme.icon("lock", "on" if self.fixed else "ink")))
            L.setToolTip("Fixed: click to free it" if self.fixed else "Free: click to fix it")
            acc = theme.hex(th["Accent"])
            L.setStyleSheet(
                f"QToolButton {{ border: 1px solid {acc if self.fixed else bd}; border-radius: 7px; "
                f"background: {acc if self.fixed else card}; }}")
            L.clicked.connect(lambda *_: tuner.emit(self.name, "Fix", not self.fixed, True))
            hd.addWidget(L)
        v.addLayout(hd)
        self.mini = None
        if compact:
            self.mini = QWidget()
            self.mini.setFixedHeight(5)
            self.mini.paintEvent = self._paint_mini
            v.addWidget(self.mini)
        self.more = QWidget()
        mv = QVBoxLayout(self.more)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(2)
        self.track = _TunerTrack(self)
        mv.addWidget(self.track)
        ends = QHBoxLayout()
        a, b = QLabel(tuner_fmt(self.t0)), QLabel(tuner_fmt(self.t1))
        for lab in (a, b):
            ff = lab.font()
            ff.setPixelSize(11)
            lab.setFont(ff)
            lab.setStyleSheet(f"color: {mut};")
        ends.addWidget(a)
        ends.addStretch(1)
        ends.addWidget(b)
        mv.addLayout(ends)
        row = QGridLayout()
        row.setHorizontalSpacing(8)
        row.setVerticalSpacing(2)
        self.lower_box = self._box(str(c.get("lowerText", tuner_fmt(lo))), "Lower")
        self.mid_box = self._box(tuner_fmt(self.v), "Value")
        self.upper_box = self._box(str(c.get("upperText", tuner_fmt(hi))), "Upper")
        boxes = [("Lower bound", self.lower_box), ("Value", self.mid_box), ("Upper bound", self.upper_box)]
        if compact:
            boxes = [boxes[0], boxes[2]]
            self.mid_box.hide()
        for k, (t, w) in enumerate(boxes):
            lab = QLabel(t)
            ff = lab.font()
            ff.setPixelSize(11)
            lab.setFont(ff)
            lab.setStyleSheet(f"color: {mut};")
            row.addWidget(lab, 0, k)
            row.addWidget(w, 1, k)
        mv.addLayout(row)
        v.addWidget(self.more)
        if compact and c["name"] != tuner.hover:
            self.more.hide()

    def _box(self, text: str, field: str) -> QLineEdit:
        e = QLineEdit(text)
        e.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        e.setFixedHeight(24)
        e.setMinimumWidth(36)
        e.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        e.editingFinished.connect(lambda e=e, f=field: self._typed(e, f))
        return e

    def _typed(self, e: QLineEdit, field: str) -> None:
        v = tuner_number(e.text())
        if math.isnan(v):
            return
        self.tuner.emit(self.name, field, v, True)

    def show_value(self) -> None:
        for b in (self.value_box, self.mid_box):
            b.setText(tuner_fmt(self.v))
        if self.mini is not None:
            self.mini.update()

    def _paint_mini(self, ev) -> None:
        p = QPainter(self.mini)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.mini.width()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#E1E6EE"))
        p.drawRoundedRect(2, 1, w - 4, 3, 1.5, 1.5)
        acc = QColor.fromRgbF(*theme.colors()["Accent"][:3])

        def x(v):
            f = 0.0 if self.t1 <= self.t0 else (v - self.t0) / (self.t1 - self.t0)
            return 2 + min(max(f, 0.0), 1.0) * (w - 4)
        span = QColor(acc)
        span.setAlphaF(0.35)
        p.setBrush(span)
        p.drawRoundedRect(int(x(self.lo)), 1, max(int(x(self.hi) - x(self.lo)), 0), 3, 1.5, 1.5)
        p.setBrush(acc)
        p.drawRoundedRect(int(x(self.v)) - 2, 0, 4, 5, 2, 2)
        p.end()

    def enterEvent(self, ev):  # noqa: N802 (Qt's name)
        if self.tuner.compact:
            self.tuner.hover = self.name
            self.more.show()
        super().enterEvent(ev)

    def leaveEvent(self, ev):  # noqa: N802
        self.leave()
        super().leaveEvent(ev)

    def leave(self) -> None:
        if not self.tuner.compact or self.tuner.dragging:
            return
        fw = QApplication.focusWidget()
        if fw is not None and self.isAncestorOf(fw):
            return
        if self.tuner.hover == self.name:
            self.tuner.hover = None
        self.more.hide()


class ParamTuner(QWidget):
    """A model's parameters as cards, each with a three-handle slider
    (ParamTuner.m). ON_CHANGE(name, field, v, final) gets FIELD "Slide" (the
    value handle; FINAL false while it moves, true on release), "Lower" /
    "Upper" (a bound handle, on release, or typed), "Value" (typed) or "Fix".
    SHOW_LOCK false: no Fix lock. COMPACT: one line per parameter, the slider
    while the pointer is on it."""

    def __init__(self, parent=None, *, on_change: Callable = None, show_lock: bool = True,
                 compact: bool = False):
        super().__init__(parent)
        from PySide6.QtWidgets import QScrollArea
        self.on_change = on_change
        self.show_lock = show_lock
        self.compact = compact
        self.hover = None
        self.dragging = False
        self.cards: list[_TunerCard] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.NoFrame)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(4, 2, 4, 6)
        self.lay.setSpacing(6 if compact else 8)
        self.area.setWidget(self.body)
        outer.addWidget(self.area)
        self.update_cards([])

    def emit(self, name: str, field: str, v, final: bool) -> None:
        if self.on_change is not None:
            self.on_change(name, field, v, final)

    def update_cards(self, cards) -> None:
        """CARDS: dicts with name ("term.param"), symbol, what, value, lower,
        upper, fixed, tmin, tmax (the ends of the track)."""
        if self.dragging:
            return
        while self.lay.count():
            it = self.lay.takeAt(0)
            if it.widget() is not None:
                it.widget().hide()
                it.widget().deleteLater()
        self.cards = []
        if not cards:
            e = QLabel("Add a component to tune it here")
            e.setAlignment(Qt.AlignCenter)
            e.setProperty("muted", True)
            e.setContentsMargins(16, 16, 16, 16)
            self.lay.addWidget(e)
        for c in cards:
            c = dict(c)
            c.setdefault("lowerText", tuner_fmt(c["lower"]))
            c.setdefault("upperText", tuner_fmt(c["upper"]))
            k = _TunerCard(self, c)
            self.cards.append(k)
            self.lay.addWidget(k)
        self.lay.addStretch(1)

    def card(self, name: str):
        return next((k for k in self.cards if k.name == name), None)


# =============================================================================
#  ModelLibrary (ModelLibrary.m): components to add, as tiles each drawing its
#  own shape
# =============================================================================
def library_label(nm: str) -> str:
    """ "logisticPlateau" -> "Logistic plateau"; acronyms kept as such."""
    import re
    known = {"mfl": "MFL", "qepDrude": "QEP Drude", "boseTail": "Bose tail"}
    if nm in known:
        return known[nm]
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(nm)).lower()
    return s[:1].upper() + s[1:]


def _thumb_params(c, p, X):
    """Defaults that show the shape inside X: a centre or edge inside it, a
    width a fraction of it, a positive amplitude."""
    mid, span = (X[0] + X[1]) / 2, X[1] - X[0]
    p = np.array(p, float)
    for i, nm in enumerate(str(n).lower() for n in c.param_names):
        if nm in ("xc", "x0"):
            p[i] = mid
        elif nm == "x1":
            p[i] = X[0] + 0.3 * span
        elif nm == "x2":
            p[i] = X[0] + 0.7 * span
        elif nm in ("w", "w1", "w2"):
            p[i] = span / 12
        elif nm in ("tau", "xt"):
            p[i] = span / 5
        elif nm == "gamma":
            p[i] = span / 6
        elif nm == "a":
            p[i] = max(abs(p[i]) if math.isfinite(p[i]) else 0, 1)
        elif nm == "a1":
            p[i] = 1
        elif nm == "a2":
            p[i] = 1 / span
        elif nm == "a3":
            p[i] = 1 / span ** 2
        elif nm == "alpha":
            p[i] = 1
        elif nm == "beta":
            p[i] = 0.8
        elif nm == "n":
            p[i] = 0.6
    return p


class _LibraryTile(QFrame):
    def __init__(self, lib, name, label, kind, pts, tip):
        super().__init__()
        self.lib, self.name, self.pts = lib, name, pts
        self.continuum = kind == "continuum"
        self.setObjectName("libTile")
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(f"{tip or label}  (click to add)")
        self.setFixedHeight(62)
        th = theme.colors()
        bd, acc, card = theme.hex(th["Border"]), theme.hex(th["Accent"]), theme.hex(th["Card"])
        self.setStyleSheet(f"QFrame#libTile {{ border: 1px solid {bd}; border-radius: 9px; background: {card}; }}"
                           f"QFrame#libTile:hover {{ border-color: {acc}; }}"
                           f"QFrame#libTile QLabel {{ border: none; background: transparent; }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(5, 5, 5, 4)
        v.setSpacing(2)
        self.art = QWidget()
        self.art.setFixedHeight(34)
        self.art.paintEvent = self._paint
        v.addWidget(self.art)
        lab = ElidedLabel(label)
        lab.setAlignment(Qt.AlignCenter)
        f = lab.font()
        f.setPixelSize(12)
        lab.setFont(f)
        if self.continuum:
            lab.setStyleSheet(f"color: {theme.hex(th['Muted'])};")
        v.addWidget(lab)

    def _paint(self, ev) -> None:
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QPen, QPolygonF
        p = QPainter(self.art)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.art.width(), self.art.height()
        sx, sy = w / 100, h / 40
        p.setPen(QPen(QColor("#C9D0DA"), 1))
        p.drawLine(QPointF(4 * sx, 37 * sy), QPointF(96 * sx, 37 * sy))
        p.drawLine(QPointF(4 * sx, 3 * sy), QPointF(4 * sx, 37 * sy))
        p.setPen(QPen(QColor.fromRgbF(*theme.colors()["Accent"][:3]), 1.8))
        p.drawPolyline(QPolygonF([QPointF(a * sx, b * sy) for a, b in self.pts]))
        p.end()

    def mouseReleaseEvent(self, ev):  # noqa: N802 (Qt's name)
        if ev.button() == Qt.LeftButton and self.rect().contains(ev.position().toPoint()):
            self.lib.pick(self.name)


class ModelLibrary(QWidget):
    """Components to add, as tiles each drawing its own shape: each tile draws
    the component over X with its default parameters, so the shape says what
    it is before its name does. A click adds it (ON_PICK(name))."""

    def __init__(self, parent=None, *, names=(), x=(0, 1000), on_pick: Callable = None, cols: int = 3):
        super().__init__(parent)
        self.on_pick = on_pick
        self.cols = cols
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(2, 2, 2, 2)
        self.grid.setSpacing(6)
        self.tiles: list = []
        self.show_names(names, x)

    def show_names(self, names, X) -> None:
        from ramansuite.model.library import get as get_component
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget() is not None:
                it.widget().hide()
                it.widget().deleteLater()
        self.tiles = []
        x = np.linspace(X[0], X[1], 60)
        for nm in names:
            try:
                c = get_component(str(nm))
                p = _thumb_params(c, np.asarray(c.params.default, float), X)
                y = np.asarray(c.eval(p, x), float).ravel()
            except Exception:  # noqa: BLE001
                continue
            y = np.where(np.isfinite(y), y, 0.0)
            lo, hi = float(y.min()), float(y.max())
            yy = np.full(y.size, 0.5) if hi - lo < np.spacing(max(abs(lo), abs(hi), 1)) * 100 else (y - lo) / (hi - lo)
            px = 4 + 92 * (x - X[0]) / (X[1] - X[0])
            py = 40 - (4 + 32 * yy)
            t = _LibraryTile(self, str(nm), library_label(str(nm)), c.kind, list(zip(px, py)), c.description)
            k = len(self.tiles)
            self.grid.addWidget(t, k // self.cols, k % self.cols)
            self.tiles.append(t)
        for c in range(self.cols):
            self.grid.setColumnStretch(c, 1)

    def pick(self, name: str) -> None:
        if self.on_pick is not None and name:
            self.on_pick(name)
