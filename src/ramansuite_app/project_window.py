"""What the project folder looks like and what is in it (ProjectIO.showStructure,
fillProjectTree, describeNode, showArchives).

The folders as they are on disk on the left, walked from the folder rather
than from the layout, so a folder you made yourself shows beside the ones the
app makes, and Refresh picks up anything created since, and on the right the
folder picked: what it is for, what is in it, and its files, newest first.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QDialog, QLabel, QTreeWidget, QTreeWidgetItem, QWidget

from ramansuite.project.layout import layout

from . import theme
from . import widgets as W


def size_text(n: float) -> str:
    """Bytes as a person reads them: 812 B, 14 kB, 3.2 MB."""
    if n < 1024:
        return f"{int(n)} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.0f} kB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MB"
    return f"{n / 1024 ** 3:.1f} GB"


class ProjectWindow(QDialog):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        P = app.session.project
        self.root = Path(P.root)
        self.setWindowTitle("Project structure")
        self.setStyleSheet(theme.stylesheet())
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.resize(980, 640)
        g = W.grid(self, margins=(10, 10, 10, 10), spacing=8)
        g.setColumnStretch(0, 100)
        g.setColumnStretch(1, 115)

        # ---- left: the folders, as they are on disk ----
        left = W.Card(self.root.name, fold=False, undock=False)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setToolTip("The project's folders as they are on disk. Beside each folder of data sits a "
                             "settings.json recording what produced it.")
        W.vbox(left.body, margins=(4, 4, 4, 4)).addWidget(self.tree)
        left.add_tool("", self.fill_tree, icon="reset",
                      tip="Read the folder again, picking up anything created since")
        left.add_tool("", lambda: self.open_folder(str(self.root)), icon="project",
                      tip="Open the project folder")
        g.addWidget(left, 0, 0)

        # ---- right: the folder picked ----
        self.right = W.Card("Folder", fold=False, undock=False)
        rv = W.vbox(self.right.body, margins=(0, 0, 0, 0), spacing=6)
        self.info = W.InfoPanel(on_action=self.open_folder)
        self.info.setFixedHeight(196)
        rv.addWidget(self.info)
        fc = W.Card("Files", fold=False, undock=False)
        self.files = W.Table(pd.DataFrame(columns=["Name", "Size", "Changed"]), fit_rows=False)
        self.files.setProperty("html", True)
        self.files.setProperty("stretch", "Name")
        self.files.setProperty("empty", "No files")
        W.vbox(fc.body).addWidget(self.files)
        W.TableTools(self.files, app=app, card=fc, title="Files", pop_out=True)
        rv.addWidget(fc, 1)
        g.addWidget(self.right, 0, 1)
        self.tree.currentItemChanged.connect(lambda *_: self.describe())

        # ---- the path, and the rest ----
        bar = QWidget()
        bar.setFixedHeight(34)
        h = W.hbox(bar, spacing=8)
        path = W.label(str(self.root), muted=True, tip=str(self.root))
        h.addWidget(path, 1)
        b = W.button("What has been superseded", self.show_archives)
        W.set_icon(b, theme.icon("history", "ink"))
        h.addWidget(b)
        close = W.button("Close", self.close)
        close.setFixedWidth(90)
        h.addWidget(close)
        g.addWidget(bar, 1, 0, 1, 2)
        g.setRowStretch(0, 1)
        self.fill_tree()

    #, the tree -----------------------------------------------------------------------------
    def fill_tree(self) -> None:
        """Build the tree from what is actually on disk (fillProjectTree)."""
        self.tree.clear()
        L = layout()
        self.what_by_path = {str(Path(p)).lower(): w for p, w in zip(L["Path"], L["What"])}
        top = QTreeWidgetItem([self.root.name])
        top.setIcon(0, QIcon(theme.icon("project", "tool")))
        top.setData(0, Qt.UserRole, (str(self.root), "Everything this analysis produced"))
        self.tree.addTopLevelItem(top)
        self.add_children(top, self.root, "")
        top.setExpanded(True)
        if top.childCount():
            top.child(0).setExpanded(True)
        self.tree.setCurrentItem(top)
        self.describe()

    def add_children(self, parent, folder: Path, rel: str) -> None:
        """One node per subfolder, with its file count (addChildFolders)."""
        try:
            subs = sorted((d for d in folder.iterdir() if d.is_dir()), key=lambda d: d.name.lower())
        except OSError:
            return
        for d in subs:
            rel_here = str(Path(rel) / d.name) if rel else d.name
            try:
                n_files = sum(1 for f in d.iterdir() if f.is_file())
            except OSError:
                n_files = 0
            what = self.what_by_path.get(rel_here.lower(), "")
            label = d.name + (f"  ·  {n_files}" if n_files else "")
            node = QTreeWidgetItem([label])
            node.setIcon(0, QIcon(theme.icon("project", "tool")))
            node.setData(0, Qt.UserRole, (str(d), what))
            parent.addChild(node)
            self.add_children(node, d, rel_here)

    def describe(self) -> None:
        """The folder picked: what it is for, what is in it, and its files
        (describeNode)."""
        it = self.tree.currentItem()
        if it is None:
            return
        p, what = it.data(0, Qt.UserRole)
        p = Path(p)
        self.right.title_label.setText(p.name)
        self.right.title_label.setToolTip(p.name)
        try:
            kids = list(p.iterdir())
        except OSError:
            kids = []
        F = [f for f in kids if f.is_file()]
        n_sub = sum(1 for f in kids if f.is_dir())
        size = sum(f.stat().st_size for f in F)
        last = "never"
        if F:
            m = max(f.stat().st_mtime for f in F)
            last = datetime.fromtimestamp(m).strftime("%d %b %Y  %H:%M")
        has_settings = any(f.name.lower() == "settings.json" for f in F)
        I = W.InfoPanel.item
        items = [I("Files", str(len(F)), "muted" if not F else ""),
                 I("Subfolders", str(n_sub), "muted" if n_sub == 0 else ""),
                 I("Size", size_text(size), "muted"),
                 I("Last change", last, "muted"),
                 I("Settings", "recorded" if has_settings else "none", "good" if has_settings else "muted",
                   "settings.json: what produced this folder, read back to restore the values")]
        self.info.update([W.InfoPanel.section("Holds", items, action="Open", key=str(p), note=what)])
        F.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        self.files.set_frame(pd.DataFrame({
            "Name": [f.name for f in F], "Size": [size_text(f.stat().st_size) for f in F],
            "Changed": [datetime.fromtimestamp(f.stat().st_mtime).strftime("%d %b  %H:%M") for f in F]},
            columns=["Name", "Size", "Changed"]))

    def open_folder(self, f: str) -> None:
        reveal = getattr(self.app, "reveal", None)
        if callable(reveal):
            reveal(f)

    #, the archive ---------------------------------------------------------------------------
    def show_archives(self):
        """What was replaced by a later run (showArchives)."""
        T = self.app.session.project.archives()
        d = QDialog(self)
        d.setWindowTitle("Archive")
        d.setStyleSheet(theme.stylesheet())
        d.resize(720, 360)
        v = W.vbox(d, margins=(10, 10, 10, 10), spacing=8)
        if T.empty:
            lab = QLabel("Nothing has been superseded yet.")
            lab.setStyleSheet("color: rgb(77, 102, 77);")
        else:
            lab = QLabel("Output that was replaced by a later run. Each folder keeps the same structure "
                         "inside,\nso an old analysis stays readable and stays comparable with the one that "
                         "replaced it.")
            lab.setProperty("muted", True)
        v.addWidget(lab)
        T = T.copy()
        if "When" in T.columns:
            T["When"] = [w.strftime("%d %b %Y  %H:%M") if w is not None and not pd.isna(w) else ""
                         for w in T["When"]]
        t = W.Table(T, fit_rows=False)
        v.addWidget(t, 1)
        W.free_window(d)
        d.show()
        self.archive_window = d
        return d
