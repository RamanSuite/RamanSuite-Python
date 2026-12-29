"""The help, as a classic help viewer (HelpWindow.m).

Toolbar (Hide, Back, Forward, Home, Print, User guide), and on the left
Contents, Index and Search; the page on the right. The pages are ordinary
HTML files in resources/help/pages, and contents.json lists them, their
order, the books they sit in, and the words that find them in the Index.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QDialog, QLabel, QListWidget, QListWidgetItem, QSplitter, QTabWidget,
                               QTreeWidget, QTreeWidgetItem, QWidget)

from . import widgets as W

FOLDER = Path(__file__).parent / "resources" / "help"
GUIDE = Path(__file__).parent / "resources" / "RamanSuite_User_Guide.pdf"
HOME = "welcome"

_LINK_JS = ("document.addEventListener('click',function(e){var a=e.target.closest('a[data-page]');"
            "if(a){e.preventDefault();document.title='page:'+a.getAttribute('data-page')+':'+Date.now();}});")


def load_pages() -> tuple[list, list[dict]]:
    """(the contents tree as read, every page: id, title, file, keywords)."""
    spec = json.loads((FOLDER / "contents.json").read_text(encoding="utf-8"))
    pages = []

    def collect(items):
        for it in items:
            if it.get("page"):
                pages.append(dict(id=Path(it["page"]).stem, title=it["title"], file=it["page"],
                                  keywords=list(it.get("keywords", []))))
            collect(it.get("children", []))

    collect(spec)
    return spec, pages


class HelpWindow(QDialog):
    def __init__(self, app=None, page: str = HOME):
        super().__init__(app)
        self.app = app
        # gone once closed (a new one opens each time): its web page is not kept in memory
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle("RamanSuite Help")
        self.resize(1040, 700)
        self.spec, self.pages = load_pages()
        self.css = (FOLDER / "style.css").read_text(encoding="utf-8")
        self.history: list[str] = []
        self.at = -1
        self.text: dict[str, str] = {}
        lay = W.vbox(self, margins=(0, 0, 0, 0), spacing=0)
        # ---- toolbar ----
        tb = QWidget()
        tb.setFixedHeight(46)
        bar = W.hbox(tb, margins=(8, 6, 8, 6), spacing=4)

        def mk(text, tip, fn, width):
            b = W.button(text, fn, tip=tip)
            b.setFixedWidth(width)
            bar.addWidget(b)
            return b

        self.hide_btn = mk("◧  Hide", "Hide or show the contents", self.toggle, 70)
        self.back = mk("◀  Back", "The page before", lambda: self.step(-1), 70)
        self.fwd = mk("Forward  ▶", "The page after", lambda: self.step(1), 80)
        mk("⌂  Home", "Welcome page", lambda: self.go(HOME), 70)
        mk("⎙  Print", "Print this page, or save it as PDF", self.print_page, 70)
        bar.addStretch(1)
        mk("User guide (PDF)", "The full guide as a PDF", self.open_pdf, 160)
        lay.addWidget(tb)
        # ---- left: contents, index, search; right: the page ----
        body = QWidget()
        bl = W.hbox(body, margins=(6, 6, 6, 6), spacing=6)
        self.split = QSplitter(Qt.Horizontal)
        self.side = QTabWidget()
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemClicked.connect(self.on_tree)
        self._add_nodes(self.tree.invisibleRootItem(), self.spec)
        self.side.addTab(self.tree, "Contents")
        iw = QWidget()
        iv = W.vbox(iw, margins=(4, 4, 4, 4), spacing=6)
        self.filter = W.line_edit(placeholder="Type a word")
        self.filter.textChanged.connect(self.fill_index)
        iv.addWidget(self.filter)
        self.index = QListWidget()
        self.index.itemClicked.connect(lambda it: self.go(it.data(Qt.UserRole)))
        iv.addWidget(self.index)
        self.side.addTab(iw, "Index")
        sw = QWidget()
        sv = W.vbox(sw, margins=(4, 4, 4, 4), spacing=6)
        self.q = W.line_edit(placeholder="Words to find")
        self.q.returnPressed.connect(self.search)
        sv.addWidget(self.q)
        sv.addWidget(W.button("List topics", self.search))
        self.hits = QListWidget()
        self.hits.itemClicked.connect(lambda it: it.data(Qt.UserRole) and self.go(it.data(Qt.UserRole)))
        sv.addWidget(self.hits)
        self.side.addTab(sw, "Search")
        self.split.addWidget(self.side)
        right = QWidget()
        rv = W.vbox(right, spacing=0)
        self.title = QLabel("")
        self.title.setFixedHeight(40)
        self.title.setStyleSheet("background: #7899BA; color: #ffffff; font-size: 20px; padding-left: 8px;")
        rv.addWidget(self.title)
        try:
            from PySide6.QtWebEngineWidgets import QWebEngineView
            self.view = QWebEngineView()
            self.view.titleChanged.connect(self.on_title)
        except Exception:  # noqa: BLE001
            from PySide6.QtWidgets import QTextBrowser
            self.view = QTextBrowser()
        rv.addWidget(self.view, 1)
        self.split.addWidget(right)
        self.split.setSizes([260, 780])
        bl.addWidget(self.split)
        lay.addWidget(body, 1)
        self.fill_index()
        self.go(page)

    def closeEvent(self, ev) -> None:
        W.release_web_view(self.view)     # a closed help window is not shown again
        super().closeEvent(ev)

    def _add_nodes(self, parent, items) -> None:
        for it in items:
            n = QTreeWidgetItem([it["title"]])
            n.setData(0, Qt.UserRole, Path(it["page"]).stem if it.get("page") else "")
            # a book for a section, a page for a page (HelpWindow.addNodes)
            n.setIcon(0, QIcon(str(FOLDER / "icons" / ("book.png" if "children" in it else "page.png"))))
            parent.addChild(n)
            self._add_nodes(n, it.get("children", []))

    #, pages ------------------------------------------------------------------------------
    def page(self, pid: str):
        return next((p for p in self.pages if p["id"] == pid), None)

    def html(self, pid: str) -> str:
        p = self.page(pid)
        body = (FOLDER / "pages" / p["file"]).read_text(encoding="utf-8")
        ver = getattr(getattr(self.app, "session", None), "version", "")
        body = body.replace("{{version}}", ver)
        return (f"<!doctype html><html><head><meta charset='utf-8'><style>{self.css}</style></head>"
                f"<body>{body}<script>{_LINK_JS}</script></body></html>")

    def go(self, pid: str, record: bool = True) -> bool:
        p = self.page(pid)
        if p is None:
            return False
        html = self.html(pid)
        base = QUrl.fromLocalFile(str(FOLDER) + "/")
        if hasattr(self.view, "setHtml"):
            try:
                self.view.setHtml(html, base)
            except TypeError:
                self.view.setHtml(html)
        self.title.setText("  " + p["title"])
        if record:
            self.history = self.history[:self.at + 1] + [pid]
            self.at = len(self.history) - 1
        self.back.setEnabled(self.at > 0)
        self.fwd.setEnabled(self.at < len(self.history) - 1)
        self._select(self.tree.invisibleRootItem(), pid)
        return True

    @property
    def current(self) -> str:
        return self.history[self.at] if 0 <= self.at < len(self.history) else ""

    def step(self, d: int) -> None:
        k = self.at + d
        if 0 <= k < len(self.history):
            self.at = k
            self.go(self.history[k], record=False)

    def _select(self, parent, pid) -> bool:
        for i in range(parent.childCount()):
            n = parent.child(i)
            if n.data(0, Qt.UserRole) == pid:
                self.tree.setCurrentItem(n)
                p = n.parent()
                while p is not None:
                    p.setExpanded(True)
                    p = p.parent()
                return True
            if self._select(n, pid):
                return True
        return False

    def on_tree(self, item, _col=0) -> None:
        pid = item.data(0, Qt.UserRole)
        if not pid:
            item.setExpanded(True)
            if item.childCount() and item.child(0).data(0, Qt.UserRole):
                self.go(item.child(0).data(0, Qt.UserRole))
            return
        if self.current != pid:
            self.go(pid)

    def on_title(self, t: str) -> None:
        if t.startswith("page:"):
            self.go(t.split(":")[1])

    #, index and search ---------------------------------------------------------------------
    def fill_index(self) -> None:
        f = self.filter.text().strip().lower()
        rows = sorted(((w, p["id"]) for p in self.pages for w in [p["title"]] + p["keywords"]
                       if not f or f in w.lower()), key=lambda r: r[0].lower())
        self.index.clear()
        for w, pid in rows:
            it = QListWidgetItem(w)
            it.setData(Qt.UserRole, pid)
            self.index.addItem(it)

    def search(self, query: str = "") -> list[str]:
        """Every page holding all the words, most mentions first."""
        q = [w for w in (query or self.q.text()).lower().split() if w]
        self.hits.clear()
        if not q:
            return []
        if not self.text:
            for p in self.pages:
                t = re.sub(r"<[^>]+>", " ", (FOLDER / "pages" / p["file"]).read_text(encoding="utf-8"))
                self.text[p["id"]] = (t + " " + p["title"] + " " + " ".join(p["keywords"])).lower()
        score = {}
        for pid, t in self.text.items():
            c = [t.count(w) for w in q]
            if all(c):
                score[pid] = sum(c)
        found = sorted(score, key=lambda k: -score[k])
        if not found:
            it = QListWidgetItem("(nothing found)")
            it.setData(Qt.UserRole, "")
            self.hits.addItem(it)
        for pid in found:
            it = QListWidgetItem(self.page(pid)["title"])
            it.setData(Qt.UserRole, pid)
            self.hits.addItem(it)
        return found

    #, the rest ------------------------------------------------------------------------------
    def toggle(self) -> None:
        vis = not self.side.isVisible()
        self.side.setVisible(vis)
        self.hide_btn.setText("◧  Hide" if vis else "◨  Show")

    def print_page(self) -> None:
        """The page in the browser, which prints it and saves it as PDF too."""
        import tempfile
        f = Path(tempfile.gettempdir()) / "RamanSuite help.html"
        f.write_text(self.html(self.current).replace("<head>", f"<head><base href='{FOLDER.as_uri()}/'>"),
                     encoding="utf-8")
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(f)))

    def open_pdf(self) -> None:
        from PySide6.QtGui import QDesktopServices
        if GUIDE.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(GUIDE)))
