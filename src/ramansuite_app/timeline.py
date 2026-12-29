"""A readable list of things that happened (Timeline.m).

Used by the Provenance window (what was done to the data, in order) and the
Session log (everything the session did, newest first). Each entry is a row:
a time, a title in words, its settings as small key/value chips, and, for a
save, the folder it went to, as a link.

    T = Timeline(mode="steps", on_open=lambda folder: ...)
    T.update(entries)

ENTRIES is a list of dicts with
    time     "17:44:00"
    title    "Dark subtraction"
    chips    a list of (k, v, tip): one per setting
    detail   a line of plain text, or ""
    folder   the full folder a save went to, or ""
    short    the folder as shown (the last parts of it), or ""
    kind     "step" | "save" | "info" | "bad"  (the colour of its dot)

MODE "steps" numbers the rows and joins them with a line, as a chain; "log"
adds a search box and a Saves-only filter above them.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLayout, QLineEdit, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from . import theme

# the dots' colours: ring, fill, mark (Timeline.m's .save / .bad / .info)
_DOT = dict(save=("#2E7D4F", "#E8F5EE", "#2E7D4F"), bad=("#C0392B", "#FDECEA", "#C0392B"))
_OP_TITLES = dict(
    scanFolder="Folder read", readFile="File read", subset="Spectra chosen", sortBy="Sorted",
    darkSubtract="Dark subtraction", calibrateAxis="Wavenumber calibration",
    applyResponse="Filter correction", filterCorrect="Filter correction", baseline="Baseline removed",
    subtractBaseline="Baseline removed", normalize="Normalised", boseCorrect="Bose thermal factor",
    bose="Bose thermal factor", crop="Cropped", regrid="Put on one axis", offset="Offset",
    despike="Spikes removed", smooth="Smoothed")


def words(name: str) -> str:
    """A camelCase name in words: "clipNegative" -> "clip negative"."""
    w = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name)).lower()
    return re.sub(r"^n ", "", w)                 # nLoaded -> loaded


def op_title(op: str) -> str:
    """What an operation in a spectrum's history is called."""
    if op in _OP_TITLES:
        return _OP_TITLES[op]
    w = words(op)
    return w[:1].upper() + w[1:]


def value_text(v) -> tuple[str, str]:
    """A setting's value, short, and the whole of it for a tooltip."""
    tip = ""
    if v is None or (hasattr(v, "__len__") and not isinstance(v, str) and len(v) == 0) or v == "":
        return "", ""
    if isinstance(v, (bool, np.bool_)):
        txt = "on" if v else "off"
    elif isinstance(v, (int, float, np.integer, np.floating)):
        txt = "%.6g" % v
    elif isinstance(v, (list, tuple, np.ndarray)) and all(isinstance(x, (int, float, np.integer, np.floating))
                                                           for x in np.ravel(v)):
        a = np.ravel(v)
        txt = "[" + "  ".join("%.4g" % x for x in a) + "]" if a.size <= 6 else f"{a.size} values"
    elif isinstance(v, (str, list, tuple)):
        s = ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
        txt = s
        if ("\\" in s or "/" in s) and len(s) > 30:
            txt, tip = "…\\" + Path(s).name, s
    elif isinstance(v, datetime):
        txt = v.strftime("%Y-%m-%d %H:%M")
    elif isinstance(v, dict):
        txt = f"{len(v)} fields"
    else:
        txt = type(v).__name__
    if len(txt) > 48:
        tip, txt = txt, txt[:45] + "…"
    return txt, tip


def chips(p) -> list:
    """A settings dict as chips: one per field, empty ones left out."""
    out = []
    if not isinstance(p, dict):
        return out
    for k, v in p.items():
        txt, tip = value_text(v)
        if txt:
            out.append((words(k), txt, tip))
    return out


def short_path(p: str) -> str:
    """Enough of a path to recognise it (ProjectIO.shortPath)."""
    parts = [x for x in re.split(r"[\\/]", str(p)) if x]
    if len(parts) <= 2:
        return str(p)
    import os
    return "..." + os.sep + os.sep.join(parts[-2:])


class FlowLayout(QLayout):
    """Items left to right, wrapping onto the next line (CSS flex-wrap)."""

    def __init__(self, parent=None, spacing: int = 5):
        super().__init__(parent)
        self._items = []
        self._gap = spacing

    def addItem(self, item):  # noqa: N802 (Qt's name)
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, w):  # noqa: N802
        return self._place(QRect(0, 0, w, 0), True)

    def setGeometry(self, r):  # noqa: N802
        super().setGeometry(r)
        self._place(r, False)

    def sizeHint(self):  # noqa: N802
        return self.minimumSize()

    def minimumSize(self):  # noqa: N802
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, r, test: bool) -> int:
        m = self.contentsMargins()
        x, y, line = r.x() + m.left(), r.y() + m.top(), 0
        right = r.right() - m.right()
        for it in self._items:
            hs = it.sizeHint()
            if x + hs.width() > right and line > 0:
                x, y, line = r.x() + m.left(), y + line + self._gap, 0
            if not test:
                it.setGeometry(QRect(QPoint(x, y), hs))
            x += hs.width() + self._gap
            line = max(line, hs.height())
        return y + line - r.y() + m.bottom()


class _Row(QWidget):
    """One entry: the rail and its dot on the left, the card beside it."""

    def __init__(self, e: dict, number: str, steps: bool, last: bool, on_open: Callable | None):
        super().__init__()
        self.kind = e.get("kind", "info") or "info"
        self.number, self.steps, self.last = number, steps, last
        c = theme.colors()
        h = QHBoxLayout(self)
        h.setContentsMargins(14 + 18, 10, 12, 10)       # the rail at 14 px, the card 18 px past it
        card = QFrame()
        card.setObjectName("tlCard")
        card.setStyleSheet(f"QFrame#tlCard {{ background: {theme.hex(c['Button'])}; "
                           f"border: 1px solid {theme.hex(c['Border'])}; border-radius: 8px; }}"
                           f"QFrame#tlCard:hover {{ border-color: {theme.hex(c['Line'])}; }}")
        v = QVBoxLayout(card)
        v.setContentsMargins(12, 8, 12, 8)
        v.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(10)
        t = QLabel(e.get("title", ""))
        t.setWordWrap(True)
        t.setStyleSheet("font-weight: 600; font-size: 13px;")
        head.addWidget(t, 1)
        tm = QLabel(e.get("time", ""))
        tm.setStyleSheet(f"color: {theme.hex(c['Muted'])}; font-size: 11.5px;")
        head.addWidget(tm, 0, Qt.AlignTop)
        v.addLayout(head)
        ch = e.get("chips") or []
        if ch:
            flow = QWidget()
            fl = FlowLayout(flow, spacing=5)
            fl.setContentsMargins(0, 2, 0, 0)
            for k, val, tip in ch:
                chip = QLabel(f'<span style="color:{theme.hex(c["Muted"])}">{_esc(k)}</span>'
                              f'&nbsp;&nbsp;{_esc(val)}')
                chip.setStyleSheet(f"border: 1px solid {theme.hex(c['Border'])}; border-radius: 5px; "
                                   "padding: 1px 6px; font-size: 11.5px;")
                if tip:
                    chip.setToolTip(tip)
                fl.addWidget(chip)
            v.addWidget(flow)
        if e.get("detail"):
            d = QLabel(e["detail"])
            d.setWordWrap(True)
            d.setStyleSheet(f"color: {theme.hex(c['Muted'])}; font-size: 12px;")
            v.addWidget(d)
        if e.get("folder"):
            a = QPushButton("📁 " + (e.get("short") or e["folder"]))
            a.setObjectName("link")
            a.setCursor(Qt.PointingHandCursor)
            a.setToolTip(e["folder"] + "  (click to open)")
            a.setStyleSheet("text-align: left; font-size: 12px;")
            if on_open is not None:
                a.clicked.connect(lambda *_, f=e["folder"]: on_open(f))
            v.addWidget(a, 0, Qt.AlignLeft)
        h.addWidget(card)

    def paintEvent(self, ev):  # noqa: N802 (Qt's name)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = theme.colors()
        x = 14 + 1
        if not self.last:
            p.setPen(QPen(QColor("#E1E6EE") if theme.resolved() == "light" else QColor(theme.hex(c["Border"])), 2))
            p.drawLine(x, 0, x, self.height())
        elif not self.steps:
            pass
        r = 10 if self.steps else 8
        top = 10 + 10 if self.steps else 10 + 12
        ring, fill, mark = _DOT.get(self.kind, ("#B6C2D3" if theme.resolved() == "light"
                                                else theme.hex(c["Line"]), theme.hex(c["Card"]),
                                                theme.hex(c["AccentDark"])))
        if self.kind == "step":
            ring, fill, mark = theme.hex(c["Accent"]), theme.hex(c["Card"]), theme.hex(c["AccentDark"])
        p.setPen(QPen(QColor(ring), 2))
        p.setBrush(QColor(fill))
        rect = QRectF(x - r + 1, top - r + 1, 2 * r - 2, 2 * r - 2)
        p.drawEllipse(rect)
        txt = self.number if self.steps else {"save": "✓", "bad": "!"}.get(self.kind, "")
        if txt:
            f = QFont(theme.font())
            f.setPixelSize(10 if self.steps else 9)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(mark))
            p.drawText(rect, Qt.AlignCenter, txt)
        p.end()


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Timeline(QWidget):
    def __init__(self, mode: str = "steps", on_open: Callable | None = None, parent=None):
        super().__init__(parent)
        if mode not in ("steps", "log"):
            raise ValueError("mode must be steps or log")
        self.mode, self.on_open = mode, on_open
        self.entries: list[dict] = []
        self.only_saves = False
        c = theme.colors()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QWidget()
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(14, 10, 14, 6)
        bh.setSpacing(8)
        self.q = QLineEdit()
        self.q.setPlaceholderText("Search the log")
        self.q.setFixedHeight(28)
        self.q.textChanged.connect(self.draw)
        bh.addWidget(self.q, 1)
        seg = QFrame()
        seg.setObjectName("tlSeg")
        seg.setStyleSheet(f"QFrame#tlSeg {{ border: 1px solid {theme.hex(c['Border'])}; border-radius: 7px; }}"
                          "QFrame#tlSeg QPushButton { border: none; border-radius: 0; padding: 4px 12px;"
                          f" font-size: 12px; background: {theme.hex(c['Input'])}; min-height: 0; }}"
                          "QFrame#tlSeg QPushButton:checked {"
                          f" background: {theme.hex(c['Tint'])}; color: {theme.hex(c['AccentDark'])};"
                          " font-weight: 600; }")
        sh = QHBoxLayout(seg)
        sh.setContentsMargins(1, 1, 1, 1)
        sh.setSpacing(0)
        self.seg_all = QPushButton("All")
        self.seg_saves = QPushButton("Saves only")
        for b, only in ((self.seg_all, False), (self.seg_saves, True)):
            b.setCheckable(True)
            b.clicked.connect(lambda *_, o=only: self.set_only(o))
            sh.addWidget(b)
        self.seg_all.setChecked(True)
        bh.addWidget(seg)
        self.count = QLabel("")
        self.count.setStyleSheet(f"color: {theme.hex(c['Muted'])}; font-size: 12px;")
        bh.addWidget(self.count)
        bar.setVisible(mode == "log")
        v.addWidget(bar)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.NoFrame)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        v.addWidget(self.area, 1)

    def update(self, entries=None) -> None:  # noqa: A003 (Timeline.update)
        if entries is not None:
            self.entries = list(entries)
        self.draw()

    def set_only(self, only: bool) -> None:
        self.only_saves = only
        self.seg_all.setChecked(not only)
        self.seg_saves.setChecked(only)
        self.draw()

    def shown(self) -> list[tuple[int, dict]]:
        q = self.q.text().strip().lower()
        out = []
        for i, e in enumerate(self.entries):
            if self.only_saves and e.get("kind") != "save":
                continue
            hay = " ".join([e.get("title", ""), e.get("detail", ""), e.get("short", "")]
                           + [f"{k} {v}" for k, v, _ in (e.get("chips") or [])]).lower()
            if q and q not in hay:
                continue
            out.append((i, e))
        return out

    def draw(self) -> None:
        body = QWidget()
        lv = QVBoxLayout(body)
        lv.setContentsMargins(14, 6, 14, 14)
        lv.setSpacing(0)
        rows = self.shown()
        for j, (i, e) in enumerate(rows):
            lv.addWidget(_Row(e, str(i + 1), self.mode == "steps", j == len(rows) - 1, self.on_open))
        if not rows:
            lb = QLabel("Nothing matches." if self.entries else "Nothing recorded yet.")
            lb.setStyleSheet(f"color: {theme.hex(theme.colors()['Muted'])}; padding: 24px 14px;")
            lv.addWidget(lb)
        lv.addStretch(1)
        self.area.setWidget(body)
        self.count.setText(f"{len(rows)} of {len(self.entries)}")

    def open(self, folder: str) -> None:
        """As if the link to FOLDER were clicked."""
        if self.on_open is not None:
            self.on_open(str(folder))

    def text(self) -> str:
        """The entries as plain lines, for the clipboard."""
        L = []
        for e in self.entries:
            s = f"{e.get('time', '')}  {e.get('title', '')}"
            if e.get("chips"):
                s += "   " + ",  ".join(f"{k} {v}" for k, v, _ in e["chips"])
            if e.get("detail"):
                s += "   " + e["detail"]
            if e.get("folder"):
                s += "   -> " + e["folder"]
            L.append(s)
        return "\n".join(L)
