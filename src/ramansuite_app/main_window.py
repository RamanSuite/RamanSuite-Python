"""The RamanSuite window (RamanApp.m, Commands.m): a rail of seven stages on
the left, the stage on screen beside it, one status bar underneath.

The window is a thin shell over the ramansuite library and a Session: every
button calls the same function a script would, and

    app.session.working      # whatever the pipeline has produced

is always a SpectrumSet that can be pulled back out.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QSizePolicy, QStackedWidget, QStatusBar, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget, QInputDialog)

import numpy as np
import pandas as pd

from ramansuite.util import perf

from . import prefs, theme
from . import widgets as W
from .session import Recovery, Session

RESOURCES = Path(__file__).parent / "resources"

STAGE_ORDER = ["data", "correct", "fit", "peaks", "physics", "figures", "report"]
STAGE_LABEL = ["1  Data", "2  Correct", "3  Fit", "4  Peaks", "5  Physics", "6  Figures", "7  Report"]
STAGE_HINT = ["Find and read the files, and check the metadata",
              "Dark, calibration, instrument response, Bose, normalise",
              "Build a model, fit one spectrum, then fit them all",
              "Follow each peak across the series and flag jumps",
              "Fit the temperature dependence, with errors and R^2",
              "Draw a figure and export it with the numbers behind it",
              "Write it up as a paper, edit it, publish it"]
STAGE_HELP = [
    "Point at a folder and press Scan folder. Every file matching the pattern is read, and the rules "
    "pull variables such as temperature out of the file names.\n\nCheck the metadata table "
    "afterwards: every cell is editable, so a temperature written 11_6K in one file and 11.6K in the "
    "next is repaired here rather than by rewriting a regular expression.\n\nUntick a row to leave "
    "that spectrum out. Show controls whether the plot plots everything or only what is ticked.\n\n"
    "Leaves behind: the spectra as loaded, in 01 Raw Data.",
    "Five corrections, in the order they belong: dark subtraction, wavenumber calibration against a "
    "standard, instrument response, the Bose thermal factor, and normalisation.\n\nEach is optional, "
    "each has its own Apply and Save, and each writes its own folder recording the settings that "
    "produced it. Tick what this measurement needs and skip the rest.\n\nThe Bose correction needs a "
    "temperature for every spectrum: comparing intensities between temperatures without dividing out "
    "the thermal population compares the population as much as the physics.\n\nLeaves behind: one "
    "folder per step in 02 Data Corrected.",
    "Build a model and fit it. Auto-model proposes one from the data, or pick a lineshape and press "
    "Add peak, then a background.\n\nOne model is shared by every spectrum. Fitting replaces its "
    "values with the solution, so selecting another spectrum starts from the last answer: helpful "
    "between neighbouring temperatures, misleading between distant ones. Seed from data restarts it "
    "from the spectrum on screen.\n\nLeaves behind: the model, the parameters and a curve per "
    "spectrum in 03 Fitting.",
    "Turns the batch fit into one row per peak per spectrum, and follows each peak across the "
    "series.\n\nFlags mark fits that went bad. A flag never drops a point: it marks it, and you "
    "decide whether to exclude it.\n\nNeeds a Fit all first: there is nothing to follow until "
    "every spectrum has been fitted.\n\nLeaves behind: the tracks and a quality report in "
    "03 Fitting/peaks.",
    "Fits how a fitted quantity changes with temperature: Klemens anharmonic decay, an order "
    "parameter, integrated spectral weight, or a trend you write yourself.\n\nRead the correlations "
    "before believing two numbers. A shift fit whose w0 and anharmonic coefficient correlate at "
    "0.999 has determined one number, not two.\n\nLeaves behind: the fit, its errors and the curve "
    "in 04 Physics.",
    "Pick what to plot, press Draw, then Export.\n\nThe image, the CSV of the numbers behind it and "
    "a note of what produced it are written together, so a figure can always be traced back to the "
    "data and the settings that made it.\n\nLeaves behind: the figures in 05 Figures.",
    "Write the draft turns the analysis into a paper: abstract, experimental details, results with "
    "figures, tables and equations, and references. Gaps only you can fill are highlighted.\n\nEdit "
    "it block by block (maths in LaTeX), or edit the LaTeX source itself. Choose the look: "
    "scientific article, magazine feature or thesis chapter.\n\nPublish writes a PDF exactly as "
    "previewed, a PDF typeset by LaTeX, the LaTeX source for a journal or Overleaf, or a web page."
    "\n\nLeaves behind: the report, its figures and its source in 06 Report."]

# The folder each stage writes to, relative to the project (RamanApp.stageFolder).
STAGE_DIR = dict(data="01 Raw Data", correct="02 Data Corrected", fit="03 Fitting",
                 peaks="03 Fitting/peaks", physics="04 Physics", figures="05 Figures",
                 report="06 Report")

STAGE_FOLDER = dict(data="raw", correct="corrected", fit="fit", peaks="fit.peaks",
                    physics="physics", figures="figures", report="report")


class MainWindow(QMainWindow):
    def __init__(self, *, session: Session | None = None, interactive: bool = False,
                 build_all: bool = True):
        super().__init__()
        self.session = session or Session()
        self.interactive = interactive
        self._hold = 0          # > 0 while a busy window goes up (W.show_now)
        self.ctrl: dict = {}
        self.stage = "data"
        self.recovery = Recovery(self.session)
        self.setWindowTitle(f"RamanSuite {self.session.version}")
        ic = RESOURCES / "RamanSuite_48.png"
        if ic.is_file():
            self.setWindowIcon(QIcon(str(ic)))
        self.resize(1360, 830)
        W.configure_plots()
        theme.apply(QApplication.instance())
        # your own components (the component builder's files) join the library
        from ramansuite.model.library import set_userlib
        from .fit_dialogs import userlib_folder
        set_userlib(userlib_folder())
        self.session.ui_settings = self.settings_values
        self.session.listeners.append(self._on_session)
        self.session.auto_save = bool(prefs.get("AutoSave", True))

        from .stages import make_stages
        self.stages = make_stages(self)
        self._build()
        self._build_menus()
        for k in (STAGE_ORDER if build_all else ["data"]):
            self.stages[k].ensure_built()
        self.show_stage("data")
        self.refresh_project_bar()
        self.refresh_commands()
        from .habits import Habits
        self.habits = Habits(self)
        if build_all:
            self.habits.start()

        # The Report preview (Qt WebEngine) draws through the graphics card. A
        # window first shown without such a part is torn down and made again
        # the first time one appears, which looks as if the program restarted.
        # An empty Qt Quick part, hidden, makes the window that kind at once.
        from PySide6.QtGui import QGuiApplication
        if QGuiApplication.platformName() not in ("offscreen", "minimal"):
            try:
                from PySide6.QtQuickWidgets import QQuickWidget
                self._gpu_seed = QQuickWidget(self)
                self._gpu_seed.setGeometry(0, 0, 1, 1)
                self._gpu_seed.hide()
            except Exception:  # noqa: BLE001 (no Qt Quick: Report opens as before)
                pass

        # The other stages are built a moment after the window shows.
        if not build_all:
            QTimer.singleShot(300, self._build_rest)
        # A backup every few minutes, offered back after a crash.
        self.backup_timer = QTimer(self)
        self.backup_timer.timeout.connect(lambda: self.backup_now(quiet=True))
        if prefs.get("Backup", True):
            self.backup_timer.start(int(float(prefs.get("BackupMinutes", 5)) * 60_000))

    # =====================================================================================
    #  Building
    # =====================================================================================
    def _build(self) -> None:
        """The sidebar runs the full height on the left; the workspace and the
        status strip share the rest (RamanApp.build)."""
        central = QWidget()
        central.setObjectName("workspace")
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_rail())

        right = QWidget()
        right.setObjectName("workspace")
        rv = W.vbox(right, spacing=0)
        # The stage's name, and only that.
        head = QFrame()
        head.setObjectName("stageHead")
        head.setFixedHeight(40)
        hh = W.hbox(head, margins=(16, 4, 16, 4))
        self.stage_title = QLabel("")
        self.stage_title.setObjectName("stageTitle")
        hh.addWidget(self.stage_title)
        hh.addStretch(1)
        rv.addWidget(head)
        self.stack = QStackedWidget()
        body = QWidget()
        body.setObjectName("workspace")
        bl = W.vbox(body, margins=(10, 6, 10, 10))
        bl.addWidget(self.stack)
        rv.addWidget(body, 1)
        for k in STAGE_ORDER:
            self.stack.addWidget(self.stages[k])
        rv.addWidget(self._build_status_bar())
        outer.addWidget(right, 1)
        self.setCentralWidget(central)

    def _build_rail(self) -> QFrame:
        """The app's mark and name; the seven stages, each with its icon; the
        project's output folders; Stage help | Settings (RamanApp.buildRail)."""
        c = theme.colors()
        rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(196)
        self.rail = rail
        v = W.vbox(rail, margins=(12, 10, 12, 14), spacing=6)
        top = QWidget()
        top.setFixedHeight(40)
        th = W.hbox(top, spacing=8)
        logo = QLabel()
        ic = RESOURCES / "RamanSuite_48.png"
        if ic.is_file():
            from PySide6.QtGui import QPixmap
            pm = QPixmap(str(ic))
            pm.setDevicePixelRatio(48 / 34)
            logo.setPixmap(pm)
        logo.setFixedWidth(34)
        th.addWidget(logo)
        name = QLabel("RamanSuite")
        name.setObjectName("railName")
        th.addWidget(name, 1)
        # a chevron folds the sidebar to its stage icons and opens it again
        # (Ctrl+B): an icon in the rail's own colour, not a boxed button
        self.rail_toggle = QPushButton("")
        self.rail_toggle.setObjectName("railToggle")
        self.rail_toggle.setFixedSize(26, 26)
        self.rail_toggle.setIconSize(QSize(16, 16))
        self.rail_toggle.setCursor(Qt.PointingHandCursor)
        self.rail_toggle.clicked.connect(lambda: self.toggle_rail())
        th.addWidget(self.rail_toggle)
        v.addWidget(top)
        ver = QLabel("v" + self.session.version)
        ver.setObjectName("railVersion")
        ver.setFixedHeight(14)
        v.addWidget(ver)
        self.rail_parts = [logo, name, ver]

        # The seven stages: flat rows, each with its icon, the one on screen filled.
        stages = QWidget()
        sv = W.vbox(stages, margins=(0, 2, 0, 2), spacing=3)
        self.rail_buttons: dict[str, QPushButton] = {}
        for k, (key, lab, hint) in enumerate(zip(STAGE_ORDER, STAGE_LABEL, STAGE_HINT), start=1):
            b = QPushButton(lab.replace("  ", " "))
            b.setObjectName("railStage")
            b.setCheckable(True)
            b.setFixedHeight(38)
            b.setIconSize(QSize(18, 18))
            b.setToolTip(f"{hint}   (Ctrl+{k})")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda *_, key=key: self.show_stage(key))
            sv.addWidget(b)
            self.rail_buttons[key] = b
        stages.setFixedHeight(len(STAGE_ORDER) * 41 + 6)
        v.addWidget(stages)

        # The project's folders, in the space under the pipeline.
        holder = QWidget()
        hv = W.vbox(holder, margins=(0, 4, 0, 4), spacing=3)
        head = QLabel("PROJECT OUTPUTS")
        head.setObjectName("railHead")
        hv.addWidget(head)
        self.last_label = QLabel("")
        self.last_label.setObjectName("railLast")
        self.last_label.setWordWrap(True)
        hv.addWidget(self.last_label)
        self.project_tree = QTreeWidget()
        self.project_tree.setObjectName("projectTree")
        self.project_tree.setHeaderHidden(True)
        self.project_tree.setIndentation(18)
        # long names are not cut short: the column is as wide as its widest
        # name, and a scroll bar under the tree reaches the rest
        self.project_tree.setTextElideMode(Qt.ElideNone)
        self.project_tree.header().setStretchLastSection(False)
        self.project_tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.project_tree.setHorizontalScrollMode(QTreeWidget.ScrollPerPixel)
        self.project_tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.project_tree.itemDoubleClicked.connect(
            lambda it, _: self.reveal(it.data(0, Qt.UserRole)))
        self.project_tree.itemExpanded.connect(self._fill_files)
        self.project_tree.itemClicked.connect(self._describe_item)
        self.project_tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.project_tree.customContextMenuRequested.connect(self._tree_menu)
        hv.addWidget(self.project_tree, 1)
        v.addWidget(holder, 1)
        self.rail_fill = QWidget()             # takes the room the folders leave, when folded
        self.rail_fill.setVisible(False)
        v.addWidget(self.rail_fill, 1)

        links = QWidget()
        links.setFixedHeight(24)
        lh = W.hbox(links, spacing=0)
        for i, (text, fn, tip) in enumerate((
                ("Stage help", self.show_stage_help,
                 "What the stage you are on does: what it needs and what it leaves behind"),
                ("Settings", self.show_settings,
                 "Theme (light, dark, system), saving, this machine's hardware, recent projects"))):
            if i:
                bar = QLabel("|")
                bar.setObjectName("railSep")
                lh.addWidget(bar)
            b = QPushButton(text)
            b.setObjectName("railLink")
            b.setToolTip(tip)
            b.clicked.connect(fn)
            b.setCursor(Qt.PointingHandCursor)
            lh.addWidget(b)
        lh.addStretch(1)
        v.addWidget(links)
        self.rail_parts += [holder, links]
        self.toggle_rail(bool(prefs.get("RailFolded", False)), remember=False)
        return rail

    def toggle_rail(self, folded: bool | None = None, remember: bool = True) -> None:
        """Fold the sidebar to a strip of stage icons, or open it again (Ctrl+B,
        or its « and » button); the choice is kept for next time."""
        if folded is None:
            folded = self.rail.width() > 100
        self.rail.setFixedWidth(60 if folded else 196)
        for w in self.rail_parts:
            w.setVisible(not folded)
        self.rail_fill.setVisible(folded)
        for k, b in self.rail_buttons.items():
            label = STAGE_LABEL[STAGE_ORDER.index(k)].replace("  ", " ")
            b.setText("" if folded else label)
            if b.property("tip0") is None:
                b.setProperty("tip0", b.toolTip())
            b.setToolTip(label + "\n" + b.property("tip0") if folded else b.property("tip0"))
            b.setProperty("folded", folded)
            b.style().unpolish(b)
            b.style().polish(b)
        self.rail_toggle.setIcon(self._fold_icon(folded))
        self.rail_toggle.setToolTip(("Show the sidebar" if folded else "Hide the sidebar") + "   (Ctrl+B)")
        if remember:
            prefs.set("RailFolded", bool(folded))

    @staticmethod
    def _fold_icon(folded: bool) -> QIcon:
        """The fold chevron in the rail's text colour: pointing left to fold,
        right (when FOLDED) to open again."""
        from PySide6.QtGui import QTransform
        ic = theme.tinted("chevron", theme.colors()["NavyText"], 16)
        if folded:
            return ic
        return QIcon(ic.pixmap(32, 32).transformed(QTransform().rotate(180)))

    def _build_status_bar(self) -> QWidget:
        """Ready | what is loaded | Output: the stage's folder | Open folder |
        the last thing written | Save | Auto save | Log (RamanApp.buildStatusBar)."""
        bar = QFrame()
        bar.setObjectName("statusBar")
        bar.setFixedHeight(30)
        h = W.hbox(bar, margins=(8, 3, 8, 3), spacing=8)

        def rule():
            r = QFrame()
            r.setObjectName("statusRule")
            r.setFixedWidth(1)
            h.addWidget(r)

        def pane(text, stretch=0):
            lb = QLabel(text)
            lb.setObjectName("statusPane")
            lb.setMinimumWidth(10)
            if stretch:
                lb.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            h.addWidget(lb, stretch)
            return lb

        def link(text, fn, tip="", bold=False, stretch=0):
            b = QPushButton(text)
            b.setObjectName("statusLink")
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            if bold:
                b.setProperty("bold", True)
            if stretch:
                b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            b.clicked.connect(lambda *_: fn())
            if stretch:
                box = QWidget()
                bh = W.hbox(box)
                bh.addWidget(b)
                bh.addStretch(1)
                b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
                h.addWidget(box, stretch)
            else:
                h.addWidget(b)
            return b

        self.status = pane("Ready", 2)
        rule()
        self.crumb = pane("")
        self.crumb.setProperty("bold", True)
        rule()
        self.project_path = pane("", 1)
        rule()
        link("Open folder", self.open_stage_folder, "Open the folder this stage writes to")
        rule()
        self.saved_link = link("nothing saved yet", self.open_last_folder,
                               "Open the folder this was written to", stretch=1)
        rule()
        link("Save", self.save_all, "Save everything into the project now (Ctrl+S)", bold=True)
        rule()
        self.auto_link = link("", lambda: self.set_auto_save(not self.session.auto_save))
        self.show_auto_save()
        rule()
        link("Log", self.show_events, "Every message and everything that has happened this session")
        return bar

    # The command table (Commands.table): every command once. Menu "" keeps
    # it off the menu bar, MATLAB hides the Data cleaning commands and
    # "What it has learned..." that way; their keys and functions stay.
    def _command_table(self):
        d = lambda: self.stages["data"]  # noqa: E731
        return [
            ("newProject", "File", "New project...", "ctrl+n", self.new_project),
            ("openProject", "File", "Open project...", "ctrl+o", self.open_project),
            ("saveSession", "File", "Save", "ctrl+s", self.save_all),
            ("backup", "File", "Back up now", "", self.backup_now),
            ("structure", "File", "Show project structure", "", self.show_structure),
            ("quit", "File", "Close window", "ctrl+w", self.close),
            ("undo", "Edit", "Undo", "ctrl+z", self.undo),
            ("redo", "Edit", "Redo", "ctrl+y", self.redo),
            ("prefs", "Edit", "Settings...", "", self.show_settings),
            ("hardware", "Edit", "Hardware and speed...", "", self.show_performance),
            ("habits", "", "What it has learned...", "", self.show_habits),
            ("forget", "Edit", "Forget recent projects", "", self.forget_recent),
            ("rail", "Edit", "Hide or show the sidebar", "ctrl+b", lambda: self.toggle_rail()),
            ("cosmic", "", "Remove cosmic rays...", "", lambda: d().clean("cosmic")),
            ("stitch", "", "Stitch spectra...", "", lambda: d().clean("stitch")),
            ("deletePts", "", "Delete points...", "", lambda: d().clean("delete")),
            ("undoClean", "", "Undo the last cleaning", "", lambda: d().undo_clean()),
            ("provenance", "", "What was done to the data...", "", self.show_provenance),
            *[("stage" + key.capitalize(), "", STAGE_LABEL[k], f"ctrl+{k + 1}",
               (lambda key=key: self.show_stage(key))) for k, key in enumerate(STAGE_ORDER)],
            ("fit", "", "Fit this spectrum", "f5", lambda: self.stages["fit"].do_fit()),
            ("fitAll", "", "Fit all", "shift+f5", lambda: self.stages["fit"].do_fit_all()),
            # whatever the Fit stage shows, so no "Needs"
            ("prevSpectrum", "", "Previous spectrum (Fit)", "leftarrow", lambda: self.step_spectrum(-1)),
            ("nextSpectrum", "", "Next spectrum (Fit)", "rightarrow", lambda: self.step_spectrum(+1)),
            ("prevSpectrum2", "", "Previous spectrum (Fit)", "ctrl+leftarrow", lambda: self.step_spectrum(-1)),
            ("nextSpectrum2", "", "Next spectrum (Fit)", "ctrl+rightarrow", lambda: self.step_spectrum(+1)),
            ("deleteTerm", "", "Remove the selected term (Fit)", "delete", self.delete_selected),
            ("draw", "", "Draw the figure", "ctrl+d", lambda: self.stages["figures"].draw()),
            ("export", "", "Save the figure", "ctrl+e", lambda: self.stages["figures"].export()),
            ("help", "Help", "Help contents", "f1", self.show_help),
            ("tour", "Help", "Quick tour", "", self.quick_tour),
            ("guide", "Help", "User guide (PDF)", "", self.show_guide),
            ("keys", "Help", "Keyboard shortcuts", "", self.show_shortcuts),
            ("home", "Help", "RamanSuite home page", "", self.open_home),
            ("report", "Help", "Report a problem...", "", self.report_problem),
            ("updates", "Help", "Check for updates...", "", self.check_updates),
            ("about", "Help", "About RamanSuite", "", self.show_about),
            ("uninstall", "Help", "Uninstall RamanSuite...", "", self.uninstall),
        ]

    @staticmethod
    def key_label(k: str) -> str:
        """ctrl+n -> Ctrl+N, shift+f5 -> Shift+F5 (Commands.keyLabel)."""
        parts = [{"leftarrow": "Left", "rightarrow": "Right", "uparrow": "Up",
                  "downarrow": "Down"}.get(p, p) for p in k.split("+")]
        return "+".join(p.upper() if len(p) == 1 or p[0] in "fF" and p[1:].isdigit()
                        else p[:1].upper() + p[1:] for p in parts)

    # The keys only the Fit stage answers (Commands.stepSpectrum, deleteSelected,
    # typing): anywhere else, or in a box text is typed in, the key is that
    # widget's as if no shortcut had it.
    def _typing(self) -> bool:
        from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit
        return isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit))

    def _pass_key(self, key, mods=Qt.NoModifier) -> None:
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent
        fw = QApplication.focusWidget()
        if fw is None:
            return
        # the keys' own shortcuts stand aside while the key is delivered, or
        # it would come straight back here
        mine = [self.actions[i].key_action for i in
                ("prevSpectrum", "nextSpectrum", "prevSpectrum2", "nextSpectrum2", "deleteTerm")
                if i in self.actions and hasattr(self.actions[i], "key_action")]
        was = [a.isEnabled() for a in mine]
        for a in mine:
            a.setEnabled(False)
        try:
            for t in (QEvent.KeyPress, QEvent.KeyRelease):
                QApplication.sendEvent(fw, QKeyEvent(t, key, mods))
        finally:
            for a, on in zip(mine, was):
                a.setEnabled(on)

    def step_spectrum(self, d: int) -> None:
        """Left / Right (and with Ctrl): the spectrum before or after, on the
        Fit stage; elsewhere the keys do what they would."""
        if getattr(self, "stage", "") != "fit" or self._typing():
            mods = Qt.ControlModifier if QApplication.keyboardModifiers() & Qt.ControlModifier else Qt.NoModifier
            self._pass_key(Qt.Key_Left if d < 0 else Qt.Key_Right, mods)
            return
        self.stages["fit"].step_spectrum(d)

    def delete_selected(self) -> None:
        """Delete: on the Fit stage, the term whose row is selected in the
        parameter tables goes (Ctrl+Z brings it back)."""
        if getattr(self, "stage", "") != "fit" or self._typing():
            self._pass_key(Qt.Key_Delete)
            return
        self.stages["fit"].delete_selected()

    def _build_menus(self) -> None:
        """The menu bar from the command table (Commands.build): the key in
        the item's text, as "New project...   (Ctrl+N)"; separators where one
        group ends; File > Recent projects last."""
        mb = self.menuBar()
        self.actions: dict[str, QAction] = {}
        self.commands = self._command_table()
        menus = {}
        for name in ("File", "Edit", "Help"):
            menus[name] = mb.addMenu(f"  {name}  ")
        for id_, menu, label, key, fn in self.commands:
            text = label + (f"   ({self.key_label(key)})" if key and menu else "")
            a = QAction(text, self)
            a.triggered.connect(lambda *_, fn=fn: (fn(), self.refresh_commands()))
            if key:
                # the key is in the item's text, as MATLAB writes it, not in a
                # column of its own: the key itself is the window's
                k = QAction(self)
                k.setShortcut(QKeySequence(self.key_label(key)))
                k.setShortcutContext(Qt.WindowShortcut)
                k.triggered.connect(a.trigger)
                self.addAction(k)
                a.key_action = k
            self.actions[id_] = a
            if menu:
                if id_ in ("quit", "prefs", "forget", "rail", "home", "updates", "about", "uninstall"):
                    menus[menu].addSeparator()
                menus[menu].addAction(a)
        menus["File"].addSeparator()
        self.recent_menu = menus["File"].addMenu("Recent projects")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._fill_recent()

    def forget_recent(self) -> None:
        prefs.forget_recent()
        self._fill_recent()
        self.session.say("Recent projects forgotten.")

    # What each command needs before it is offered (Commands.canRun).
    NEEDS = dict(structure="project", cosmic="raw", stitch="raw", deletePts="raw", undoClean="raw",
                 provenance="working", fit="model", fitAll="model", draw="working",
                 export="working")

    def can_run(self, needs: str) -> bool:
        s = self.session
        if needs == "project":
            return s.project is not None
        if needs == "raw":
            return s.raw is not None
        if needs == "working":
            return s.working is not None or s.raw is not None
        if needs == "model":
            return s.model.n_terms > 0 and (s.working is not None or s.raw is not None)
        return True

    def refresh_commands(self) -> None:
        """A command is dead until its input exists; its key is dead with it."""
        for k, need in self.NEEDS.items():
            a = self.actions.get(k)
            if a is not None:
                a.setEnabled(self.can_run(need))

    def _build_rest(self) -> None:
        if getattr(self, "_hold", 0) > 0:          # a busy window is going up: later
            QTimer.singleShot(100, self._build_rest)
            return
        for k in STAGE_ORDER:
            if not self.stages[k].built:
                self.stages[k].ensure_built()
                QTimer.singleShot(50, self._build_rest)
                return
        if not self.habits.watched:
            self.habits.start()

    # =====================================================================================
    #  Stages
    # =====================================================================================
    def show_stage(self, key: str) -> None:
        if key not in self.stages:
            return
        st = self.stages[key]
        fresh = not st.built
        before = set(self.ctrl)
        st.ensure_built()
        self.stage = key
        self.stack.setCurrentWidget(st)
        for k, b in self.rail_buttons.items():
            on = k == key
            b.setChecked(on)
            b.setIcon(theme.tinted(k, "#FFFFFF" if on else theme.colors()["NavyText"]))
        # Coming back to a stage when nothing it shows has changed (no new data,
        # model or fit, and every setting as it was) costs no redraw: what it
        # drew when it was left is still right.
        sig = self._view_state()
        if fresh or getattr(st, "_seen", None) != sig:
            st.on_show()
            st._seen = self._view_state()
        st.redraw_pending()             # what waited while it was hidden
        if fresh:
            self.restore_built(set(self.ctrl) - before)
        self.refresh_header()

    def _view_state(self):
        """What a stage's picture depends on: how many things have happened to
        the session, every setting, the theme and the plot detail."""
        from ramansuite.util import perf
        v = self.settings_values()
        v.pop("Stage", None)
        return (getattr(self, "_events", 0), theme.resolved(), perf.settings().get("PlotPoints"),
                tuple(sorted((k, repr(x)) for k, x in v.items())))

    def show_stage_help(self) -> None:
        self.show_help(self.stage)

    # =====================================================================================
    #  Status
    # =====================================================================================
    def _on_session(self, what: str, value) -> None:
        if what != "status":
            self._events = getattr(self, "_events", 0) + 1     # a stage shown later redraws
        if what == "status":
            self.show_status(value)
        elif what == "wrote":
            text, folder = value
            self.show_status(text)
            self.saved_link.setText(_short_path(folder))
            self.saved_link.setToolTip(str(folder))
            self.refresh_project_tree()
        elif what == "project":
            self.refresh_project_bar()
        self.refresh_commands()
        if what == "status":
            return
        for st in self.stages.values():
            if st.built:
                st.on_session(what, value)
        if what in ("raw", "project", "restored"):
            self.refresh_header()

    def show_status(self, txt: str) -> None:
        """The message's first phrase; the whole message is the tooltip."""
        import re
        txt = str(txt)
        short = re.sub(r"(\.\s{2}|\.\s*$|\s+(-{2}|—|–)\s+).*", "", txt, flags=re.S)
        if len(short) > 90:
            short = short[:87] + "..."
        self.status.setText(short or "Ready")
        self.status.setToolTip(txt)
        self.refresh_header()

    def refresh_header(self) -> None:
        """The stage's title, what it is working on, the window's title and
        the Output pane (RamanApp.refreshHeader)."""
        if not hasattr(self, "stage_title"):
            return
        k = STAGE_ORDER.index(self.stage)
        self.stage_title.setText(STAGE_LABEL[k].split("  ", 1)[1])
        s = self.session
        S = s.raw
        ver = f"RamanSuite {s.version}"
        if S is not None and S.n_spectra > 0:
            nm = s.sample_name()
            parts = [nm, f"{S.n_spectra} spectra"]
            v = s.series_var()
            if v:
                parts.append(f"{v} series")
            self.setWindowTitle(f"{ver}  /  {nm}")
        elif s.project is not None:
            parts = [s.project.name, "no spectra yet"]
            self.setWindowTitle(f"{ver}  /  {s.project.name}")
        else:
            parts = ["No data"]
            self.setWindowTitle(ver)
        self.crumb.setText("  ·  ".join(p for p in parts if p))
        p = self.project_path
        if s.project is None:
            p.setText("No project")
            p.setProperty("muted", True)
            p.setToolTip("Output is asked for each time it is saved. File > New project to set one.")
        else:
            f = STAGE_DIR[self.stage]
            p.setText("Output: " + f.replace("/", " / "))
            p.setProperty("muted", False)
            p.setToolTip(str(Path(s.project.root) / f))
        p.style().unpolish(p)
        p.style().polish(p)

    def refresh_project_bar(self) -> None:
        self.refresh_header()
        self.refresh_project_tree()

    # ---- the project's folders in the rail (ProjectTree.m) --------------------------------
    def refresh_project_tree(self) -> None:
        """Every folder of the project with how many files it holds; expanding
        one lists its files. The three written to last are bold and lit, the
        latest dotted, and the line above says where and when."""
        import time as _time
        t = self.project_tree
        t.clear()
        P = self.session.project
        lit = QColor.fromRgbF(0.08, 0.33, 0.78)
        if P is None:
            QTreeWidgetItem(t, ["No project open"])
            self.last_label.setText("")
            t.setToolTip("File > New project, or Open project.")
            return
        root = Path(P.root)
        try:
            dirs, files = [], []
            for top in sorted(x for x in root.iterdir() if x.is_dir() and not x.name.startswith(".")):
                if top.name == "Settings":
                    continue
                dirs.append(top)
                if top.name == "Archive":
                    continue
                for q in top.rglob("*"):
                    if any(part.startswith(".") for part in q.relative_to(root).parts):
                        continue
                    (dirs if q.is_dir() else files).append(q)
        except OSError:
            return
        files = [f for f in files if f.suffix.lower() not in (".json", ".mat")]
        info = {d: [0, -math.inf] for d in dirs}
        for f in files:
            if f.parent in info:
                i = info[f.parent]
                i[0] += 1
                try:
                    i[1] = max(i[1], f.stat().st_mtime)
                except OSError:
                    pass
        top_item = QTreeWidgetItem(t, [P.name])
        top_item.setData(0, Qt.UserRole, str(root))
        nodes = {root: top_item}
        for d in sorted(dirs, key=lambda d: (len(d.relative_to(root).parts), str(d).lower())):
            parent = nodes.get(d.parent)
            if parent is None:
                continue
            n, _ = info[d]
            it = QTreeWidgetItem(parent, [d.name + (f"  ({n})" if n else "")])
            it.setData(0, Qt.UserRole, str(d))
            it.setData(0, Qt.UserRole + 1, "folder")
            if n:
                ph = QTreeWidgetItem(it, ["..."])
                ph.setData(0, Qt.UserRole + 1, "placeholder")
            nodes[d] = it
        top_item.setExpanded(True)
        recent = sorted((d for d in dirs if math.isfinite(info[d][1])), key=lambda d: -info[d][1])[:3]
        f = QFont(t.font())
        f.setBold(True)
        for k, d in enumerate(recent):
            it = nodes.get(d)
            if it is None:
                continue
            it.setFont(0, f)
            it.setForeground(0, lit)
            p = it.parent()
            while p is not None:
                p.setExpanded(True)
                p = p.parent()
            if k == 0:
                it.setText(0, "● " + it.text(0))
        if recent:
            d = recent[0]
            rel = " / ".join(d.relative_to(root).parts)
            self.last_label.setText(f"Last: {rel},  {_ago(_time.time() - info[d][1])}")
        else:
            self.last_label.setText("")
        t.setToolTip(f"{len(dirs)} folders, {len(files)} files. Click a folder, then hover for when "
                     "it was last updated; double-click to open it.")

    def _fill_files(self, it) -> None:
        """A folder's files, the first time it is opened."""
        kids = [it.child(i) for i in range(it.childCount())]
        ph = [k for k in kids if k.data(0, Qt.UserRole + 1) == "placeholder"]
        if not ph:
            return
        for k in ph:
            it.removeChild(k)
        d = Path(it.data(0, Qt.UserRole))
        try:
            fs = sorted(f for f in d.iterdir() if f.is_file()
                        and f.suffix.lower() not in (".json", ".mat"))
        except OSError:
            return
        for f in fs:
            c = QTreeWidgetItem(it, [f.name])
            c.setData(0, Qt.UserRole, str(f))
            c.setData(0, Qt.UserRole + 1, "file")

    def _describe_item(self, it, _col=0) -> None:
        import time as _time
        p = it.data(0, Qt.UserRole)
        if not p:
            return
        p = Path(p)
        try:
            if p.is_file():
                st = p.stat()
                txt = (f"{p.name}\nupdated {_time.strftime('%d %b %Y %H:%M', _time.localtime(st.st_mtime))}, "
                       f"{_size_text(st.st_size)}")
            else:
                fs = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() not in (".json", ".mat")]
                if fs:
                    m = max(f.stat().st_mtime for f in fs)
                    txt = (f"{len(fs)} file(s), last updated "
                           f"{_time.strftime('%d %b %Y %H:%M', _time.localtime(m))} ({_ago(_time.time() - m)})")
                else:
                    txt = "empty"
        except OSError:
            return
        it.setToolTip(0, txt)

    def _tree_menu(self, pos) -> None:
        from PySide6.QtWidgets import QMenu
        it = self.project_tree.itemAt(pos)
        m = QMenu(self)
        m.addAction("Open folder", lambda: it is not None and self.reveal(it.data(0, Qt.UserRole)))
        m.addAction("Copy path", lambda: it is not None and self.copy_text(str(it.data(0, Qt.UserRole))))
        m.addAction("Refresh", self.refresh_project_tree)
        m.exec(self.project_tree.viewport().mapToGlobal(pos))

    def define_variable(self, var: str = "") -> str:
        """Ask the value of a variable for each spectrum, keep them and put them
        on the loaded data (RamanApp.defineVariable, setVariable). Returns the
        variable's name, or "" when cancelled."""
        from ramansuite.util import variables as V

        from .dialogs import VariableDialog
        if self.session.raw is None:
            self.alert("Load some spectra first.", "No spectra")
            return ""
        d = VariableDialog(self, var)
        if not d.exec():
            return ""
        df = d.values()
        var = getattr(d, "var", var) or ""
        if not var:
            return ""
        s = self.session
        if V.find(var) is None:
            s.custom_vars = [c for c in s.custom_vars if c.get("Var") != var] + [
                dict(Var=var, Label=getattr(d, "label_", var), Unit=getattr(d, "unit_", ""))]
        s.var_values = V.attach(df, s.var_values) if not s.var_values.empty else df
        s.apply_variables()
        if s.project is not None:
            s.save_variables()
        n = int(np.isfinite(pd.to_numeric(df[var], errors="coerce")).sum()) if var in df else 0
        s.say("%s set for %d spectra.", V.label(var, s.custom_vars), n)
        return var

    def show_auto_save(self) -> None:
        on = self.session.auto_save
        self.auto_link.setText("Auto save: " + ("on" if on else "off"))
        self.auto_link.setToolTip(
            ("Each stage writes its output into the project as it runs. Click to turn off." if on else
             "Nothing is written until you Save (Ctrl+S). Click to turn on.")
            + " A recovery backup is kept either way.")

    def set_auto_save(self, tf: bool) -> None:
        self.session.auto_save = bool(tf)
        prefs.set("AutoSave", bool(tf))
        self.show_auto_save()
        self.session.say("Auto save %s.", "on: each stage saves as it runs" if tf else
                         "off: use Save (Ctrl+S) to write into the project")

    def show_events(self) -> None:
        from .dialogs import EventLog
        EventLog(self).exec()

    # =====================================================================================
    #  Folders
    # =====================================================================================
    def reveal(self, path) -> None:
        if not path:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_stage_folder(self) -> None:
        P = self.session.project
        if P is None:
            self.alert("There is no project yet: File > New project picks the folder output goes to.")
            return
        self.reveal(P.folder(STAGE_FOLDER[self.stage]))

    def open_last_folder(self) -> None:
        f = self.session.last_folder()
        if not f or not Path(f).is_dir():
            self.alert("Nothing has been written yet.", "No folder")
            return
        self.reveal(f)

    # =====================================================================================
    #  Projects
    # =====================================================================================
    def new_project(self, root: str = "") -> None:
        if not root:
            root = QFileDialog.getExistingDirectory(self, "A folder for the new project (empty, or new)")
        if not root:
            return
        self.session.new_project(root)
        self.backup_now()

    def open_project(self, root: str = "") -> None:
        if not root:
            root = QFileDialog.getExistingDirectory(self, "Open a project folder")
        if not root:
            return
        P0 = self.session.project
        if P0 is not None and Path(P0.root).resolve() == Path(root).resolve():
            self.session.say("'%s' is already open in this window.", P0.name)
            return None
        from ramansuite.project import LegacyProject
        L = LegacyProject(root)
        need = L.needs_export()
        # a "No" is remembered for those files as they are: asked again only
        # when one of them changes (MATLAB saved it again)
        declined = dict(prefs.get("MatDeclined", {}) or {})
        stamp = {str(p): round(p.stat().st_mtime) for p in need}
        if need and all(declined.get(k) == v for k, v in stamp.items()):
            need = []
        if need and self.interactive:
            r = QMessageBox.question(
                self, "A RamanSuite 1.3 project",
                f"{len(need)} file(s) of this project are MATLAB .mat files. Their fits, snapshots "
                "and backup can be read once MATLAB has written a JSON copy beside each (the .mat "
                "files are left as they are).\n\nRun MATLAB to do that now? (about a minute)")
            if r == QMessageBox.Yes:
                from ramansuite.project import export_with_matlab, find_matlab
                if find_matlab():
                    self.show_status("Exporting the .mat files with MATLAB...")
                    QApplication.processEvents()
                    try:
                        export_with_matlab(root)
                    except Exception as e:  # noqa: BLE001
                        self.alert(f"MATLAB could not export the project: {e}")
                else:
                    self.alert("MATLAB was not found on this computer. In MATLAB, run "
                               "raman.project.exportPortable(folder) once.")
            else:
                declined.update(stamp)
                prefs.set("MatDeclined", declined)
        # The window's saved settings are read before anything is opened:
        # stages that save as they rebuild would otherwise overwrite them.
        from ramansuite.project import Project
        try:
            sess = Project(root).load_session()
        except Exception:  # noqa: BLE001
            sess = {}
        auto = self.session.auto_save
        self.session.auto_save = False
        # opening walks the whole folder and reads spectra back off disk: say so
        # shown and painted now; queued work (the stages built after start-up)
        # is held back, so it never runs in the middle of opening
        from PySide6.QtWidgets import QWidget
        dlg = W.busy_dialog(self, f"Reading {root} ...", "Opening project") if self.interactive else QWidget()
        try:
            found = self.session.open_project(root)
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Could not open that folder")
            return
        finally:
            dlg.close()
            self.session.auto_save = auto
        self._saved_settings = {}
        if sess:
            self.apply_settings(sess)
        if self.recovery.crashed():
            self.offer_recovery()
        self.recovery.take_lock()
        return found

    def _fill_recent(self) -> None:
        m = self.recent_menu
        m.clear()
        r = prefs.recent_projects()
        if not r:
            a = m.addAction("(none yet)")
            a.setEnabled(False)
        for p in r:
            m.addAction(str(p), lambda p=p: self.open_project(p))

    def save_all(self) -> None:
        if self.session.project is None:
            if self.interactive:
                self.new_project()
            if self.session.project is None:
                self.show_status("Nothing saved: there is no project. File > New project picks one.")
                return
        self.session.save_all()

    def show_structure(self):
        """What the project folder looks like and what is in it (showStructure)."""
        if self.session.project is None:
            self.alert("No project yet. Use New... to choose a folder; everything the app produces is "
                       "written there in a fixed structure.", "No project")
            return None
        from .project_window import ProjectWindow
        w = W.free_window(ProjectWindow(self))
        w.show()
        self.structure_window = w
        return w

    #, settings: every named control ------------------------------------------------------
    def settings_values(self) -> dict:
        from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit,
                                       QSpinBox, QAbstractButton)
        # a stage is built the first time it is shown: until then its controls
        # do not exist, and what the project had saved for them is kept as it was
        s = dict(self.__dict__.get("_saved_settings") or {})
        for name, c in self.ctrl.items():
            try:
                if isinstance(c, QLineEdit):
                    s[name] = c.text()
                elif isinstance(c, QComboBox):
                    d = c.currentData()
                    s[name] = d if isinstance(d, (str, int, float)) else c.currentText()
                elif isinstance(c, (QSpinBox, QDoubleSpinBox)):
                    s[name] = c.value()
                elif isinstance(c, QCheckBox) or (isinstance(c, QAbstractButton) and c.isCheckable()):
                    s[name] = bool(c.isChecked())
            except RuntimeError:
                continue
        s["Stage"] = self.stage
        return s

    def apply_settings(self, s: dict) -> int:
        """Put saved control values back. Those of a stage not built yet are
        kept and put back when it is built (restore_built)."""
        self._saved_settings = {k: v for k, v in s.items() if k != "Stage"}
        n = self._apply_values(s)
        st = s.get("Stage")
        if st in self.stages:
            self.show_stage(st)
        return n

    def restore_built(self, names) -> int:
        """A stage was just built: its controls (NAMES) take the saved values."""
        saved = self.__dict__.get("_saved_settings") or {}
        return self._apply_values({k: saved[k] for k in names if k in saved})

    def _apply_values(self, s: dict) -> int:
        """Saved values into the controls that exist (unknown names are
        skipped). Meanwhile self.restoring is true: a control whose change
        opens a window (Normalise: background level asks for its range) does
        not, as a MATLAB callback does not run when code sets the value."""
        self.restoring = True
        try:
            return self._apply_values_now(s)
        finally:
            self.restoring = False

    def _apply_values_now(self, s: dict) -> int:
        from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit,
                                       QSpinBox, QAbstractButton)
        n = 0
        for name, v in s.items():
            c = self.ctrl.get(name)
            if c is None:
                continue
            try:
                if isinstance(c, QLineEdit):
                    c.setText(str(v))
                elif isinstance(c, QComboBox):
                    W.set_combo(c, v)
                elif isinstance(c, QSpinBox):
                    c.setValue(int(v))
                elif isinstance(c, QDoubleSpinBox):
                    c.setValue(float(v))
                elif isinstance(c, (QCheckBox, QAbstractButton)):
                    c.setChecked(bool(v))
                else:
                    continue
                n += 1
            except (TypeError, ValueError, RuntimeError):
                continue
        return n

    # =====================================================================================
    #  Undo, backup
    # =====================================================================================
    def undo(self) -> None:
        if not self.session.undo():
            self.show_status("Nothing to undo")
        else:
            self.show_status("Undone")

    def redo(self) -> None:
        if not self.session.redo():
            self.show_status("Nothing to redo")
        else:
            self.show_status("Redone")

    def backup_now(self, quiet: bool = False) -> None:
        """Back up now (Recovery.backup): said on the status line when asked
        for, only noted in the log when the timer does it."""
        try:
            f = self.recovery.backup_now()
        except Exception as e:  # noqa: BLE001 (a backup must never interrupt)
            if not quiet:
                self.alert(f"The backup could not be written: {e}", "Back up now")
            return
        if quiet:
            if f is not None:
                self.session.note("recovery backup written", str(f.parent))
            return
        # asked for: say what was kept, where, and what it is for
        if f is None:
            text = "There is nothing to back up yet: load some spectra first."
        else:
            text = (f"Backed up the data, the model and the fits to\n{f.parent}\n\nIf RamanSuite closes "
                    "unexpectedly, it offers this back the next time it starts. A backup is also made "
                    "every few minutes on its own (Settings > Recovery backup).")
            self.session.say("Backed up to %s.", f.parent)
        if self.interactive:
            QMessageBox.information(self, "Back up now", text)

    def offer_recovery(self) -> None:
        B = self.recovery.load()
        if B is None:
            return
        if not self.interactive:
            return
        # what the backup holds (Recovery.describe)
        bits = []
        if B.get("Raw") is not None:
            bits.append(f"{B['Raw'].n_spectra} spectra")
        M = B.get("Model")
        if M is not None and getattr(M, "n_terms", 0) > 0:
            bits.append(f"a model of {M.n_terms} terms")
        if B.get("Fits") is not None:
            bits.append(f"{B['Fits'].n_fitted} fits")
        if B.get("Snapshots"):
            bits.append(f"{len(B['Snapshots'])} snapshots")
        what = ", ".join(bits) or "the window's settings"
        w = B.get("When")
        when = f"{w.day} {w:%b %H:%M}" if hasattr(w, "strftime") else str(w)
        box = QMessageBox(QMessageBox.Question, "Restore unsaved work?",
                          f"RamanSuite did not close properly last time. Work backed up at {when} can be "
                          f"restored: {what}.", parent=self)
        yes = box.addButton("Restore", QMessageBox.AcceptRole)
        box.addButton("Not now", QMessageBox.RejectRole)
        box.setDefaultButton(yes)
        box.exec()
        if box.clickedButton() is yes:
            self.recovery.restore(B)

    # =====================================================================================
    #  Dialogs
    # =====================================================================================
    def copy_text(self, text: str) -> None:
        QApplication.clipboard().setText(text)
        self.show_status("Copied to the clipboard")

    def alert(self, text: str, title: str = "RamanSuite") -> None:
        self.session.say(str(text))
        if self.interactive:
            QMessageBox.warning(self, title, str(text))

    def retheme(self) -> None:
        """The theme chosen in Settings, put on at once in every open window:
        nothing is closed, rebuilt or read again, so nothing is lost. The
        style sheet and palette change (theme.apply); icons and the colours
        widgets set themselves follow (W.retheme, Stage.on_theme); and each
        stage redraws its plots when it is next on screen (its view state
        holds the theme)."""
        app = QApplication.instance()
        if getattr(app, "_rs_theme", None) == theme.resolved():
            return
        from PySide6.QtGui import QGuiApplication
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)     # every widget restyles: a second or two
        self.setUpdatesEnabled(False)
        try:
            theme.apply(app)
            W.configure_plots()
            for top in app.topLevelWidgets():
                if top is self or top.isVisible():
                    W.retheme(top)
            for st in self.stages.values():
                if st.built:
                    st.on_theme()
            self.show_stage(self.stage)          # the rail's icons; this stage redrawn
            self.rail_toggle.setIcon(self._fold_icon(self.rail.width() < 100))
        finally:
            self.setUpdatesEnabled(True)
            QGuiApplication.restoreOverrideCursor()
        for top in app.topLevelWidgets():
            if top.isVisible():
                top.update()

    def restart(self) -> None:
        """Close the window and open it again (in a new theme), on the same project."""
        root = str(self.session.project.root) if self.session.project is not None else ""
        try:
            self.session.save_session()
        except Exception:  # noqa: BLE001
            pass
        theme.apply(QApplication.instance())
        w = MainWindow(interactive=self.interactive, build_all=False)
        w.show()
        if root:
            w.open_project(root)
        self._successor = w
        QApplication.instance()._rs_main = w
        self.close()

    def show_settings(self) -> None:
        from .dialogs import SettingsDialog
        SettingsDialog(self).exec()

    def show_performance(self) -> None:
        from .dialogs import PerformanceDialog
        PerformanceDialog(self).exec()

    def show_provenance(self) -> None:
        S = self.session.working
        if S is None:
            QMessageBox.warning(self, "No provenance", "Nothing has been loaded yet.")
            return
        from .dialogs import ProvenanceWindow
        from .session import label_for
        name = "Working data"
        try:
            name = label_for(self.session.sources.selected) or name
        except Exception:  # noqa: BLE001
            pass
        ProvenanceWindow(self, S, name).exec()

    def show_help(self, page: str = ""):
        from .help import HelpWindow
        w = W.free_window(HelpWindow(self, page or self.stage))
        w.show()
        return w

    def show_guide(self) -> None:
        from .help import GUIDE
        if not GUIDE.is_file():
            self.alert(f"The guide is at\n{GUIDE}", "User guide")
            return
        self.reveal(GUIDE)
        self.session.say("Opened the user guide.")

    def show_habits(self):
        from .dialogs import HabitsDialog
        d = W.free_window(HabitsDialog(self))
        d.show()
        return d

    def quick_tour(self) -> None:
        from .dialogs import QuickTour
        self.tour = QuickTour(self)
        self.tour.start()

    def show_shortcuts(self) -> None:
        """Every key the window answers to, from the command table
        (Commands.showShortcuts)."""
        import re

        import pandas as pd
        from PySide6.QtWidgets import QDialog, QHeaderView
        rows = [(self.key_label(key), re.sub(r"^\d+\s+", "", label).strip())
                for _id, _menu, label, key, _fn in self.commands if key]
        d = QDialog(self)
        d.setWindowTitle("Keyboard shortcuts")
        v = QVBoxLayout(d)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)
        t = W.Table(pd.DataFrame(rows, columns=["Shortcut", "Command"]), min_rows=len(rows),
                    max_rows=len(rows))
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        v.addWidget(t, 1)
        b = QHBoxLayout()
        b.addStretch(1)
        c = W.button("Close", d.close)
        c.setFixedWidth(90)
        b.addWidget(c)
        v.addLayout(b)
        # as tall as the table, every row in view (Qt's rows are lower than MATLAB's)
        t.resizeRowsToContents()
        th = t.horizontalHeader().sizeHint().height() + t.verticalHeader().length() + 2 * t.frameWidth() + 2
        t.setMinimumHeight(th)
        d.resize(420, th + 2 * 10 + 8 + c.sizeHint().height())
        W.free_window(d).show()
        return d

    def show_about(self) -> None:
        from .dialogs import AboutDialog
        d = AboutDialog(self)
        d.show()
        return d

    def open_home(self) -> None:
        """The official website."""
        from .links import WEBSITE
        webbrowser.open(WEBSITE)

    def report_problem(self) -> None:
        from .links import issue_url
        info = perf.detect()
        # the last things the window did, to be read and sent with it
        last = [f"{e.when:%H:%M:%S}  {e.text}" for e in self.session.events[-15:]]
        body = ("**What happened**\n\n\n**What you expected**\n\n\n**Steps to reproduce**\n1. \n\n---\n"
                f"RamanSuite {self.session.version} · Python {info['Python']} · {info['OS']}\n\n"
                "<details><summary>Last messages</summary>\n\n```\n" + "\n".join(last) + "\n```\n</details>")
        u = issue_url("", body)
        if u:
            webbrowser.open(u)
            self.session.say("The problem report opened in your browser: add what happened, then Submit.")
        else:
            self.alert("No repository is set for this copy. Settings > Repository says where problems "
                       "are reported.")

    def uninstall(self) -> None:
        from .uninstall import uninstall
        uninstall(self)

    def check_updates(self) -> None:
        from .dialogs import check_updates
        check_updates(self)

    # =====================================================================================
    def closeEvent(self, ev) -> None:
        self.backup_timer.stop()
        try:
            if self.session.project is not None and self.session.auto_save:
                self.session.save_session()
        except Exception:  # noqa: BLE001
            pass
        self.recovery.release()
        for st in self.stages.values():
            close = getattr(st, "on_close", None)
            if close:
                close()
        W.close_owned()                  # the windows it opened go with it (RamanApp.own)
        super().closeEvent(ev)


def _short_path(p) -> str:
    """Enough of a path to recognise it in a status bar (ProjectIO.shortPath)."""
    parts = [x for x in str(p).replace("/", os.sep).split(os.sep) if x]
    return str(p) if len(parts) <= 2 else "..." + os.sep + os.sep.join(parts[-2:])


def _ago(sec: float) -> str:
    if sec < 60:
        return "just now"
    if sec < 3600:
        m = int(sec // 60)
        return f"{m} min ago"
    if sec < 86400:
        h = int(sec // 3600)
        return f"{h} h ago"
    d = int(sec // 86400)
    return f"{d} day{'s' if d > 1 else ''} ago"


def _size_text(b: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if b < 1024 or unit == "GB":
            return f"{b:.0f} {unit}" if unit == "bytes" else f"{b:.1f} {unit}"
        b /= 1024
    return ""


def _short(p) -> str:
    p = str(p)
    return p if len(p) <= 48 else p[:18] + "…" + p[-28:]


def _params_text(d) -> str:
    from ramansuite.spectrum import _struct2str
    try:
        return _struct2str(dict(d))
    except Exception:  # noqa: BLE001
        return str(d)



