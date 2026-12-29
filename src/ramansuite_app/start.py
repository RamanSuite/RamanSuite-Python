"""The start screen and the title card (StartDialog.m, Splash.m).

The start screen: on the left the name and version on navy; on the right
Start, Continue (the last project), Open project... and New project...,
the recent projects (x takes one off the list; the folder stays) and Not now.
It opens on the title card for a moment, and once a choice is made it stays
up as the loading card ("Opening TbFeO3..."), so no second window has to be
made just to say the app is coming.

The title card, as Splash.m lays it out: the name across the middle, a Raman
spectrum (a sum of Lorentzians) drawing itself on behind it, who made it
bottom left, the version bottom right.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEventLoop, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget)

from . import prefs, theme

RESOURCES = Path(__file__).parent / "resources"
CREDIT = "Q² Lab,  IIT Delhi"
LAB = "Department of Physics"


def stamp() -> str:
    from .session import VERSION
    return "Version " + VERSION


def trace():
    """The mark: peaks on a falling continuum, in card units (0..1 both ways)."""
    u = np.linspace(0, 1, 460)
    w = 80 + u * 820
    peaks = [(148, 0.80, 5), (236, 0.40, 7), (336, 0.62, 6), (468, 1.00, 5),
             (612, 0.44, 8), (742, 0.55, 6), (838, 0.24, 10)]
    v = 0.09 + 0.10 * np.exp(-w / 620)
    for c, a, g in peaks:
        v = v + a * g ** 2 / ((w - c) ** 2 + g ** 2)
    v = v / v.max()
    return 0.055 + u * 0.89, 0.30 + v * 0.30


def short_path(p: str) -> str:
    """The last two folders of a path: enough to recognise it."""
    parts = [s for s in Path(p).parts if s.strip("\\/")]
    return p if len(parts) <= 3 else "...\\" + "\\".join(parts[-2:])


def when_text(p: str) -> str:
    """When a project folder was last changed, in words."""
    try:
        w = datetime.fromtimestamp(Path(p).stat().st_mtime)
    except OSError:
        return ""
    dt = (datetime.now() - w).total_seconds()
    if dt < 60:
        return "just now"
    if dt < 3600:
        return "%d min ago" % (dt // 60)
    if dt < 86400:
        return "%d h ago" % (dt // 3600)
    if dt < 7 * 86400:
        return "%d d ago" % (dt // 86400)
    return f"{w.day} {w:%b %Y}"


def _q(rgb, alpha: float = 1.0) -> QColor:
    c = QColor(theme.hex(rgb))
    c.setAlphaF(alpha)
    return c


def _font(px: float, bold: bool = False) -> QFont:
    f = QFont(theme.font())
    f.setPixelSize(int(round(px)))
    f.setBold(bold)
    return f


# =========================================================================================
class TitleCard(QWidget):
    """The title card, painted: the spectrum draws itself on in 0.9 s and the
    shade under it fades in; with a message, a spinner and the message."""

    DRAW = 0.9

    def __init__(self, parent=None):
        super().__init__(parent)
        self.msg = ""
        self.x, self.y = trace()
        self.t0 = time.monotonic()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    def restart(self) -> None:
        self.t0 = time.monotonic()
        self.timer.start(16)

    def set_message(self, msg: str) -> None:
        self.msg = msg
        if msg:
            self.timer.start(30)
        self.update()

    def _tick(self) -> None:
        self.update()
        if not self.msg and time.monotonic() - self.t0 > 1.3:
            self.timer.stop()

    def paintEvent(self, _ev):  # noqa: N802 (Qt's name)
        c = theme.colors()
        W, H = self.width(), self.height()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), _q(c["Card"]))
        t = time.monotonic() - self.t0
        px, py = self.x * W, (1 - self.y) * H
        # the shade fades in, the line draws on (CSS ease-out)
        a = min(max((t - 0.35) / 0.8, 0), 1)
        if a > 0:
            pts = [QPointF(u, v) for u, v in zip(px, py)] + [QPointF(px[-1], 0.7 * H), QPointF(px[0], 0.7 * H)]
            p.setPen(Qt.NoPen)
            p.setBrush(_q(c["Accent"], 0.10 * a))
            p.drawPolygon(QPolygonF(pts))
        u = min(t / self.DRAW, 1)
        f = 1 - (1 - u) ** 2.2
        m = max(2, int(round(f * px.size)))
        path = QPainterPath(QPointF(px[0], py[0]))
        for k in range(1, m):
            path.lineTo(px[k], py[k])
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(_q(c["Accent"]), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path)
        # the wordmark
        p.setPen(_q(c["Text"]))
        p.setFont(_font(42, True))
        p.drawText(QRectF(0, 0.20 * H - 30, W, 60), Qt.AlignCenter, "RamanSuite")
        p.setPen(_q(c["Muted"]))
        p.setFont(_font(13))
        p.drawText(QRectF(0, 0.305 * H - 12, W, 24), Qt.AlignCenter, "Raman spectroscopy analysis")
        # what is being opened
        if self.msg:
            fm = p.fontMetrics()
            txt = self.msg + "..."
            tw = fm.horizontalAdvance(txt)
            x0 = (W - (16 + 10 + tw)) / 2
            yc = 0.73 * H
            p.setPen(QPen(_q(c["Border"]), 2))
            p.drawEllipse(QRectF(x0 + 1, yc - 7, 14, 14))
            p.setPen(QPen(_q(c["Accent"]), 2, Qt.SolidLine, Qt.RoundCap))
            ang = int((t % 0.9) / 0.9 * 360 * 16)
            p.drawArc(QRectF(x0 + 1, yc - 7, 14, 14), 90 * 16 - ang, 90 * 16)
            p.setPen(_q(c["Muted"]))
            p.drawText(QRectF(x0 + 26, yc - 12, tw + 4, 24), Qt.AlignLeft | Qt.AlignVCenter, txt)
        # the rule, who made it and which build
        p.setPen(QPen(_q(c["Border"]), 1))
        y = round(0.825 * H) + 0.5
        p.drawLine(QPointF(0.055 * W, y), QPointF(0.945 * W, y))
        top = 0.855 * H
        L, R = 0.055 * W, 0.945 * W
        for text, px_, bold, col, dy in ((CREDIT, 13, True, "Text", 0), (LAB, 12, False, "Muted", 22)):
            p.setFont(_font(px_, bold))
            p.setPen(_q(c[col]))
            p.drawText(QRectF(L, top + dy, W, 22), Qt.AlignLeft | Qt.AlignVCenter, text)
        for text, px_, bold, col, dy in ((stamp(), 13, True, "Text", 0),
                                         (str(datetime.now().year), 12, False, "Muted", 22)):
            p.setFont(_font(px_, bold))
            p.setPen(_q(c[col]))
            p.drawText(QRectF(0, top + dy, R, 22), Qt.AlignRight | Qt.AlignVCenter, text)
        p.end()


class Splash(QWidget):
    """The title card on its own (Splash.m), 620 x 360, while the window is
    assembled, when the start screen was not shown."""

    def __init__(self):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint)
        self.setFixedSize(620, 360)
        self.card = TitleCard(self)
        self.card.setGeometry(0, 0, 620, 360)
        scr = QApplication.primaryScreen()
        if scr is not None:
            self.move(scr.availableGeometry().center() - self.rect().center())

    def say(self, text: str) -> None:
        QApplication.processEvents()

    def finish(self, _w=None) -> None:
        self.close()


# =========================================================================================
class _Click(QFrame):
    """A frame that is a button: the Continue card, a tile, a recent row."""
    clicked = Signal()

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setObjectName(name)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)

    def mouseReleaseEvent(self, ev):  # noqa: N802 (Qt's name)
        if ev.button() == Qt.LeftButton and self.rect().contains(ev.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(ev)


class _Row(_Click):
    """One recent project: its icon, name and folder, when, and x on hover."""
    forget = Signal()

    def __init__(self, path: str):
        super().__init__("startRow")
        c = theme.colors()
        self.setToolTip(path)
        h = QHBoxLayout(self)
        h.setContentsMargins(12, 9, 12, 9)
        h.setSpacing(12)
        ic = QLabel()
        ic.setPixmap(theme.tinted("project", c["Muted"], 17).pixmap(17, 17))
        h.addWidget(ic)
        t = QVBoxLayout()
        t.setSpacing(1)
        n = QLabel(Path(path).name or path)
        n.setObjectName("startRowName")
        sp = QLabel(short_path(path))
        sp.setObjectName("startSmall")
        t.addWidget(n)
        t.addWidget(sp)
        h.addLayout(t, 1)
        w = QLabel(when_text(path))
        w.setObjectName("startSmall")
        h.addWidget(w)
        self.x = QPushButton("×")
        self.x.setObjectName("startForget")
        self.x.setFixedSize(24, 24)
        self.x.setCursor(Qt.PointingHandCursor)
        self.x.setToolTip("Remove from the list (the folder stays)")
        self.x.clicked.connect(self.forget.emit)
        self.x.setVisible(False)
        h.addWidget(self.x)

    def enterEvent(self, ev):  # noqa: N802 (Qt's name)
        self.x.setVisible(True)
        super().enterEvent(ev)

    def leaveEvent(self, ev):  # noqa: N802 (Qt's name)
        self.x.setVisible(False)
        super().leaveEvent(ev)


def _css() -> str:
    c = theme.colors()
    h = theme.hex
    return f"""
QDialog#start {{ background: {h(c['Workspace'])}; }}
QFrame#startSide {{ background: {h(c['Navy'])}; }}
QLabel#startName {{ color: #ffffff; font-size: 21px; font-weight: bold; }}
QLabel#startVer {{ color: {h(c['NavyText'])}; font-size: 11px; }}
QLabel#startH2 {{ font-size: 18px; font-weight: bold; color: {h(c['Text'])}; }}
QLabel#startH3 {{ font-size: 11px; font-weight: bold; color: {h(c['Muted'])}; letter-spacing: 1px; }}
QFrame#startCont {{ background: {h(c['Accent'])}; border-radius: 10px; }}
QFrame#startCont:hover {{ background: {h(c['AccentDark'])}; }}
QFrame#startCont QLabel {{ color: #ffffff; background: transparent; }}
QFrame#startContIcon {{ background: rgba(255, 255, 255, 40); border-radius: 9px; }}
QLabel#startContT {{ font-size: 11px; letter-spacing: 1px; }}
QLabel#startContN {{ font-size: 16px; font-weight: bold; }}
QLabel#startContP {{ font-size: 11px; }}
QFrame#startTile {{ background: {h(c['Card'])}; border: 1px solid {h(c['Border'])}; border-radius: 10px; }}
QFrame#startTile:hover {{ border-color: {h(c['Accent'])}; }}
QFrame#startTile QLabel {{ background: transparent; border: none; }}
QFrame#startTileIcon {{ background: {h(c['Tint'])}; border: none; border-radius: 8px; }}
QLabel#startTileText {{ font-size: 13px; font-weight: bold; }}
QScrollArea#startList {{ background: {h(c['Card'])}; border: 1px solid {h(c['Border'])}; border-radius: 10px; }}
QScrollArea#startList > QWidget > QWidget {{ background: transparent; }}
QFrame#startRow {{ background: transparent; border: none; border-bottom: 1px solid {h(c['Soft'])}; }}
QFrame#startRow:hover {{ background: {h(c['Hover'])}; }}
QFrame#startRow QLabel {{ background: transparent; border: none; }}
QLabel#startRowName {{ font-weight: 600; }}
QLabel#startSmall {{ font-size: 11px; color: {h(c['Muted'])}; }}
QPushButton#startForget {{ background: transparent; border: none; border-radius: 6px; padding: 0;
    min-height: 0; font-size: 15px; color: {h(c['Muted'])}; }}
QPushButton#startForget:hover {{ background: {h(c['Tint'])}; color: {h(c['Text'])}; }}
QPushButton#startSkip {{ padding: 7px 18px; border-radius: 8px; background: {h(c['Card'])};
    border: 1px solid {h(c['Border'])}; }}
QPushButton#startSkip:hover {{ border-color: {h(c['Accent'])}; }}
QPushButton#startSkip:disabled {{ color: {h(c['Muted'])}; }}
QPushButton#startGo {{ padding: 7px 18px; border-radius: 8px; background: {h(c['Accent'])}; color: #ffffff;
    border: 1px solid {h(c['Accent'])}; font-weight: 600; }}
QPushButton#startGo:disabled {{ background: {h(c['Border'])}; border-color: {h(c['Border'])}; }}
QLineEdit#startInp {{ padding: 6px 10px; border-radius: 8px; border: 1px solid {h(c['Border'])};
    background: {h(c['Card'])}; }}
QLineEdit#startInp:focus {{ border-color: {h(c['Accent'])}; }}
QListWidget#startBrList {{ background: {h(c['Card'])}; border: 1px solid {h(c['Border'])}; border-radius: 10px;
    padding: 2px; }}
QListWidget#startBrList::item {{ padding: 7px 8px; border-bottom: 1px solid {h(c['Soft'])}; }}
QListWidget#startBrList::item:hover {{ background: {h(c['Hover'])}; }}
"""


class StartDialog(QDialog):
    """Which project to work in: Continue, Open, New, a recent one, or Not
    now. CHOICE is ("open" | "new", folder), ("skip", "") or ("quit", "")."""

    W, H, H_EMPTY, H_CARD = 820, 520, 260, 480

    def __init__(self):
        super().__init__(None)
        self.setObjectName("start")
        self.setWindowTitle("RamanSuite")
        self.setStyleSheet(_css())
        self.choice = ("quit", "")
        self.decided = False
        self.recent = prefs.recent_projects()
        self.stack = QStackedWidget(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack)
        self.page = QWidget()
        self.stack.addWidget(self.page)
        self.card = TitleCard()
        self.stack.addWidget(self.card)
        self.build()
        self.resize(self.W, self.H if self.recent else self.H_EMPTY)
        scr = QApplication.primaryScreen()
        if scr is not None:
            self.move(scr.availableGeometry().center() - self.rect().center())

    # ---- the page ----------------------------------------------------------------------
    def build(self) -> None:
        c = theme.colors()
        body = QHBoxLayout(self.page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        side = QFrame()
        side.setObjectName("startSide")
        side.setFixedWidth(220)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(22, 28, 22, 20)
        sv.setSpacing(0)
        logo = QLabel()
        pm = QPixmap(str(RESOURCES / "RamanSuite_128.png"))
        if not pm.isNull():
            logo.setPixmap(pm.scaled(44, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        sv.addWidget(logo)
        sv.addSpacing(14)
        nm = QLabel("RamanSuite")
        nm.setObjectName("startName")
        sv.addWidget(nm)
        sv.addSpacing(6)
        from .session import VERSION
        ver = QLabel("v" + VERSION)
        ver.setObjectName("startVer")
        sv.addWidget(ver)
        sv.addStretch(1)
        body.addWidget(side)

        self.main_stack = QStackedWidget()
        choices = QWidget()
        main = QVBoxLayout(choices)
        main.setContentsMargins(28, 26, 28, 18)
        main.setSpacing(0)
        h2 = QLabel("Start")
        h2.setObjectName("startH2")
        main.addWidget(h2)
        main.addSpacing(14)
        if self.recent:
            r = self.recent[0]
            cont = _Click("startCont")
            cont.setToolTip(r)
            ch = QHBoxLayout(cont)
            ch.setContentsMargins(16, 14, 16, 14)
            ch.setSpacing(14)
            box = QFrame()
            box.setObjectName("startContIcon")
            box.setFixedSize(38, 38)
            bl = QHBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            il = QLabel()
            il.setPixmap(theme.tinted("run", "#ffffff", 20).pixmap(20, 20))
            il.setAlignment(Qt.AlignCenter)
            bl.addWidget(il)
            ch.addWidget(box)
            tv = QVBoxLayout()
            tv.setSpacing(1)
            for text, name in (("CONTINUE", "startContT"), (Path(r).name or r, "startContN"),
                               (short_path(r) + "  ·  " + when_text(r), "startContP")):
                lb = QLabel(text)
                lb.setObjectName(name)
                tv.addWidget(lb)
            ch.addLayout(tv, 1)
            cont.clicked.connect(lambda r=r: self.decide("recent", r))
            main.addWidget(cont)
            main.addSpacing(12)
        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        for text, icon, tip, what in (("Open project...", "project", "Open a project folder made earlier", "open"),
                                      ("New project...", "plus", "Choose an empty folder, or make one", "new")):
            t = _Click("startTile")
            t.setToolTip(tip)
            th = QHBoxLayout(t)
            th.setContentsMargins(14, 12, 14, 12)
            th.setSpacing(12)
            box = QFrame()
            box.setObjectName("startTileIcon")
            box.setFixedSize(34, 34)
            bl = QHBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            il = QLabel()
            il.setPixmap(theme.tinted(icon, c["Accent"], 18).pixmap(18, 18))
            il.setAlignment(Qt.AlignCenter)
            bl.addWidget(il)
            th.addWidget(box)
            lb = QLabel(text)
            lb.setObjectName("startTileText")
            th.addWidget(lb, 1)
            t.clicked.connect(lambda w=what: self.decide(w, ""))
            tiles.addWidget(t)
        main.addLayout(tiles)
        if self.recent:
            main.addSpacing(20)
            h3 = QLabel("RECENT")
            h3.setObjectName("startH3")
            main.addWidget(h3)
            main.addSpacing(8)
            self.list = QScrollArea()
            self.list.setObjectName("startList")
            self.list.setWidgetResizable(True)
            self.list.setFrameShape(QFrame.NoFrame)
            inner = QWidget()
            self.rows = QVBoxLayout(inner)
            self.rows.setContentsMargins(1, 1, 1, 1)
            self.rows.setSpacing(0)
            self.fill_rows()
            self.list.setWidget(inner)
            main.addWidget(self.list, 1)
        else:
            main.addStretch(1)
        main.addSpacing(14)
        foot = QHBoxLayout()
        foot.addStretch(1)
        skip = QPushButton("Not now")
        skip.setObjectName("startSkip")
        skip.setToolTip("Open the application without a project (File > Open project or New project later)")
        skip.clicked.connect(lambda: self.decide("skip", ""))
        foot.addWidget(skip)
        main.addLayout(foot)
        self.main_stack.addWidget(choices)
        self.main_stack.addWidget(self._browse_page())
        body.addWidget(self.main_stack, 1)

    # ---- choosing a folder, in the page (startBrowse, listFolder, pick, check) ----------
    def _browse_page(self) -> QWidget:
        from PySide6.QtWidgets import QLineEdit, QListWidget
        w = QWidget()
        w.setObjectName("startBrowse")
        v = QVBoxLayout(w)
        v.setContentsMargins(28, 26, 28, 18)
        v.setSpacing(0)
        self.br_title = QLabel("")
        self.br_title.setObjectName("startH2")
        v.addWidget(self.br_title)
        v.addSpacing(14)
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.br_up = QPushButton("↑ Up")
        self.br_up.setObjectName("startSkip")
        self.br_up.setToolTip("The folder above")
        self.br_up.clicked.connect(lambda: self.list_folder(self.br_up_path))
        bar.addWidget(self.br_up)
        self.br_path = QLineEdit()
        self.br_path.setObjectName("startInp")
        self.br_path.setPlaceholderText("Drives")
        self.br_path.setToolTip("Type a folder and press Enter")
        self.br_path.returnPressed.connect(lambda: self.list_folder(self.br_path.text()))
        bar.addWidget(self.br_path, 1)
        nat = QPushButton("Windows dialog...")
        nat.setObjectName("startSkip")
        nat.setToolTip("Choose in the Windows folder dialog instead")
        nat.clicked.connect(self.native_browse)
        bar.addWidget(nat)
        v.addLayout(bar)
        v.addSpacing(10)
        self.br_list = QListWidget()
        self.br_list.setObjectName("startBrList")
        self.br_list.itemClicked.connect(self._br_click)
        v.addWidget(self.br_list, 1)
        v.addSpacing(12)
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.br_mk_row = QWidget()
        self.br_mk_row.setFixedWidth(330)
        mk = QHBoxLayout(self.br_mk_row)
        mk.setContentsMargins(0, 0, 0, 0)
        mk.setSpacing(8)
        self.br_name = QLineEdit()
        self.br_name.setObjectName("startInp")
        self.br_name.setPlaceholderText("New folder name")
        mk.addWidget(self.br_name, 1)
        b = QPushButton("Make folder")
        b.setObjectName("startSkip")
        b.clicked.connect(lambda: (self.make_folder(self.br_name.text()), self.br_name.clear()))
        mk.addWidget(b)
        foot.addWidget(self.br_mk_row)
        foot.addStretch(1)
        b = QPushButton("Cancel")
        b.setObjectName("startSkip")
        b.clicked.connect(self.end_browse)
        foot.addWidget(b)
        self.br_go = QPushButton("")
        self.br_go.setObjectName("startGo")
        self.br_go.clicked.connect(lambda: self.pick(self.br_here))
        foot.addWidget(self.br_go)
        v.addLayout(foot)
        self.browse_what = ""
        self.br_here = ""
        self.br_up_path = ""
        return w

    @staticmethod
    def is_project(d) -> bool:
        return bool(str(d)) and (Path(d) / "project.json").is_file()

    def start_browse(self, what: str) -> None:
        """The page turns into a folder list: where the last project was, its
        folders (projects marked), up, the drives."""
        self.browse_what = what
        import os
        start = str(Path(self.recent[0]).parent) if self.recent else os.getcwd()
        if not Path(start).is_dir():
            start = os.getcwd()
        if self.height() < 480:                    # room for the list
            g = self.geometry()
            g.setTop(g.top() - (520 - g.height()) // 2)
            g.setHeight(520)
            self.setGeometry(g)
        self.main_stack.setCurrentIndex(1)
        self.list_folder(start)

    def list_folder(self, path: str) -> None:
        """PATH's folders into the page ("" lists the drives)."""
        from PySide6.QtWidgets import QListWidgetItem
        import os
        path = str(path or "").strip()
        if path and not Path(path).is_dir():
            return
        items, up = [], ""
        if not path:
            for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                r = f"{c}:\\"
                if os.path.isdir(r):
                    items.append((r, r, False))
        else:
            path = str(Path(path).resolve())
            parent = str(Path(path).parent)
            up = "" if parent == path else parent
            try:
                names = [d.name for d in Path(path).iterdir() if d.is_dir()
                         and not d.name.startswith((".", "$"))]
            except OSError:
                names = []
            for nm in sorted(names, key=str.lower):
                full = str(Path(path) / nm)
                items.append((nm, full, self.is_project(full)))
        new = self.browse_what == "new"
        self.br_title.setText("New project: choose or make its folder" if new else "Open a project")
        self.br_go.setText("Make the project here" if new else "Open this folder")
        self.br_go.setEnabled(bool(path))
        self.br_path.setText(path)
        self.br_up.setEnabled(bool(path))
        self.br_mk_row.setVisible(bool(path))
        self.br_list.clear()
        c = theme.colors()
        if not items:
            it = QListWidgetItem("No folders in here")
            it.setFlags(Qt.NoItemFlags)
            self.br_list.addItem(it)
        for name, full, proj in items:
            sub = ("RamanSuite project: click to open it" if self.browse_what == "open"
                   else "already a RamanSuite project") if proj else ""
            it = QListWidgetItem(theme.tinted("project" if proj else "data",
                                              c["Accent"] if proj else c["Muted"], 17),
                                 name + (f"\n{sub}" if sub else ""))
            it.setData(Qt.UserRole, (full, proj))
            it.setToolTip(full)
            if proj:
                it.setForeground(QColor.fromRgbF(*c["Accent"][:3]))
            self.br_list.addItem(it)
        self.br_here = path
        self.br_up_path = up

    def _br_click(self, it) -> None:
        d = it.data(Qt.UserRole)
        if not d:
            return
        full, proj = d
        if proj and self.browse_what == "open":
            self.pick(full)
        else:
            self.list_folder(full)

    def end_browse(self) -> None:
        self.main_stack.setCurrentIndex(0)

    def pick(self, path: str) -> None:
        """Use PATH: open it, or make the project there, after the same
        questions as ever (a folder that is not a project, a project picked
        as new)."""
        p, what = self.check(self.browse_what, path)
        if not p:
            return                                      # still browsing
        self.end_browse()
        self.choose(what, p)

    def check(self, what: str, d: str):
        """Folder D for WHAT, asked about when it does not fit: ("", what) to
        stay and choose again."""
        from PySide6.QtWidgets import QMessageBox
        if not d or not Path(d).is_dir():
            return "", what
        nm = Path(d).name or d
        proj = self.is_project(d)
        if what == "open" and not proj:
            box = QMessageBox(QMessageBox.Warning, "Open project", f"'{nm}' is not a RamanSuite project.",
                              parent=self)
            mk = box.addButton("Create a project here", QMessageBox.AcceptRole)
            other = box.addButton("Choose another folder", QMessageBox.RejectRole)
            box.setDefaultButton(other)
            box.exec()
            return (d, "new") if box.clickedButton() is mk else ("", what)
        if what == "new" and proj:
            box = QMessageBox(QMessageBox.Information, "New project",
                              f"'{nm}' is already a RamanSuite project.", parent=self)
            op = box.addButton("Open it", QMessageBox.AcceptRole)
            box.addButton("Choose another folder", QMessageBox.RejectRole)
            box.setDefaultButton(op)
            box.exec()
            return (d, "open") if box.clickedButton() is op else ("", what)
        return d, what

    def make_folder(self, name: str) -> None:
        """A new folder NAME in the folder on show, entered."""
        from PySide6.QtWidgets import QMessageBox
        name = str(name).strip()
        if not name or not self.br_here:
            return
        if any(ch in name for ch in '\\/:*?"<>|'):
            QMessageBox.warning(self, "New folder", 'A folder name cannot contain \\ / : * ? " < > |')
            return
        target = Path(self.br_here) / name
        try:
            target.mkdir(exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Could not make the folder", str(e))
            return
        self.list_folder(str(target))

    def native_browse(self) -> None:
        """The Windows folder dialog instead, for those who want it."""
        ttl = "Choose or create the project folder" if self.browse_what == "new" else "Open a project folder"
        d = QFileDialog.getExistingDirectory(self, ttl, self.br_here)
        if not d:
            return
        self.list_folder(d)
        self.pick(d)

    def fill_rows(self) -> None:
        while self.rows.count():
            it = self.rows.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
        for p in self.recent:
            r = _Row(p)
            r.clicked.connect(lambda p=p: self.decide("recent", p))
            r.forget.connect(lambda p=p: self.forget(p))
            self.rows.addWidget(r)
        self.rows.addStretch(1)

    def forget(self, path: str) -> None:
        """Take a project off the recent list; the folder stays."""
        prefs.forget_one(path)
        self.recent = prefs.recent_projects()
        self.fill_rows()

    # ---- the card ----------------------------------------------------------------------
    def loading(self, msg: str) -> None:
        """The screen as the title card: the name, the spectrum drawing itself
        on, who made it, and, with MSG, what is being opened."""
        if self.height() < self.H_CARD:
            g = self.geometry()
            g.setTop(g.top() - (self.H_CARD - g.height()) // 2)
            g.setHeight(self.H_CARD)
            self.setGeometry(g)
        self.card.set_message(msg)
        self.card.restart()
        self.stack.setCurrentWidget(self.card)
        QApplication.processEvents()

    def intro(self, seconds: float = 2.0) -> None:
        """The title card first, then the choices, unless one was made."""
        geo = self.geometry()
        self.loading("")

        def end():
            if self.decided or not self.isVisible():
                return
            self.stack.setCurrentWidget(self.page)
            self.setGeometry(geo)
        QTimer.singleShot(int(seconds * 1000), end)

    def say(self, text: str) -> None:
        QApplication.processEvents()

    def finish(self, _w=None) -> None:
        self.card.timer.stop()
        self.decided = True
        self.close()

    # ---- the choice --------------------------------------------------------------------
    def decide(self, what: str, path: str) -> None:
        """The choice. Open and New choose their folder here first, in the
        start screen's own page (startBrowse): no second window, and Cancel is
        straight back to it."""
        if what in ("open", "new"):
            self.start_browse(what)
            return
        self.choose(what, path)

    def choose(self, what: str, path: str) -> None:
        if what in ("open", "new"):
            self.choice = (what, path)
        elif what == "recent":
            self.choice = ("open", path)
        else:
            self.choice = ("skip", "")
        self.decided = True
        name = Path(self.choice[1]).name if self.choice[1] else ""
        self.loading("Opening " + name if name else "Opening RamanSuite")
        self.raise_()

    def closeEvent(self, ev):  # noqa: N802 (Qt's name)
        if self.decided and self.card.timer.isActive():
            ev.ignore()                  # the loading card goes when the window is ready
            return
        super().closeEvent(ev)

    @staticmethod
    def ask():
        """The start screen on its own, before anything else is built: waits
        for the choice; returns it, and the screen, left up as the loading
        card, or None when it was closed (CHOICE is then ("quit", ""))."""
        d = StartDialog()
        d.show()
        d.intro()
        loop = QEventLoop()
        t = QTimer()
        t.timeout.connect(lambda: (d.decided or not d.isVisible()) and loop.quit())
        t.start(50)
        loop.exec()
        t.stop()
        if not d.decided:
            d.deleteLater()
            return ("quit", ""), None
        return d.choice, d
