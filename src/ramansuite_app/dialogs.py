"""The windows the app opens besides the main one (SettingsWindow.m,
PerformanceDialog.m, StartDialog.m, Splash.m, QuickTour.m, VariableDialog.m,
SnapshotWindow.m, the rules and conditions editors, Links.m)."""

from __future__ import annotations

import json
import math
import os
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
                               QPushButton, QSplashScreen, QTabWidget, QVBoxLayout, QWidget)

from ramansuite.util import perf

from . import prefs, theme
from . import widgets as W

RESOURCES = Path(__file__).parent / "resources"


class _Dialog(QDialog):
    def __init__(self, parent, title: str, size=(640, 460)):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(*size)
        self.setStyleSheet(theme.stylesheet())
        self.lay = W.vbox(self, margins=(12, 12, 12, 12))

    def buttons(self, ok: str = "OK", cancel: bool = True) -> QDialogButtonBox:
        b = QDialogButtonBox((QDialogButtonBox.Ok | QDialogButtonBox.Cancel) if cancel
                             else QDialogButtonBox.Close)
        if cancel:
            okb = b.button(QDialogButtonBox.Ok)
            okb.setText(ok)
            okb.setProperty("primary", True)        # MATLAB's bold button: the accent
            okb.style().unpolish(okb)
            okb.style().polish(okb)
            b.accepted.connect(self.accept)
            b.rejected.connect(self.reject)
        else:
            b.rejected.connect(self.reject)
            b.button(QDialogButtonBox.Close).clicked.connect(self.reject)
        self.lay.addWidget(b)
        return b


class TableDialog(_Dialog):
    """One or more tables, with copy."""

    def __init__(self, parent, title: str, T: pd.DataFrame, extra: dict | None = None):
        super().__init__(parent, title, (900, 520))
        tabs = QTabWidget()
        self.tables = []
        for name, D in [(title, T)] + list((extra or {}).items()):
            t = W.Table(D, fit_rows=False)
            self.tables.append(t)
            tabs.addTab(t, name)
        self.lay.addWidget(tabs)
        h = W.hbox()
        h.addWidget(W.button("Copy", lambda: QApplication.clipboard().setText(
            self.tables[tabs.currentIndex()].text())))
        h.addStretch(1)
        self.lay.addLayout(h)
        self.buttons(cancel=False)


class _TimelineWindow(_Dialog):
    """A heading with its count, a Timeline, and the buttons along the bottom
    (RamanApp.showEvents, CorrectStage.showProvenance)."""

    def __init__(self, app, title: str, heading: str, count: str, mode: str, size):
        super().__init__(app, title, size)
        from .timeline import Timeline
        self.app = app
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(0)
        head = QWidget()
        head.setFixedHeight(40 if mode == "log" else 44)
        h = W.hbox(head, margins=(16, 8, 16, 0), spacing=10)
        t = QLabel(heading)
        t.setStyleSheet("font-size: 15px; font-weight: bold;")
        h.addWidget(t, 1)
        h.addWidget(W.label(count, muted=True))
        self.lay.addWidget(head)
        self.timeline = Timeline(mode, on_open=self.open_folder)
        self.lay.addWidget(self.timeline, 1)
        self.bar = W.hbox(margins=(16, 8, 16, 10), spacing=8)
        self.bar.addStretch(1)
        self.lay.addLayout(self.bar)

    def add_button(self, text, fn, width, tip=""):
        b = W.button(text, fn, tip=tip)
        b.setFixedWidth(width)
        self.bar.addWidget(b)
        return b

    def open_folder(self, f: str) -> None:
        if not f or not Path(f).is_dir():
            QMessageBox.warning(self, "No folder", "That folder is no longer there.")
            return
        self.app.reveal(f)

    def copy(self) -> None:
        QApplication.clipboard().setText(self.timeline.text())


class EventLog(_TimelineWindow):
    """The whole session, newest first, with its folders (RamanApp.showEvents)."""

    def __init__(self, app):
        ev = list(reversed(app.session.events))
        n_saved = sum(1 for e in ev if e.folder)
        super().__init__(app, "Session log", "Session log",
                         "%d %s  ·  %d %s" % (len(ev), theme.plural(len(ev), "event", "events"), n_saved,
                                              theme.plural(n_saved, "save", "saves")), "log", (900, 620))
        self.events = ev
        self.timeline.update(self.entries(ev))
        self.add_button("Copy", self.copy, 110, "The log as text, to the clipboard")
        self.add_button("Export...", self.export, 160, "The log as a table, to a CSV file")
        self.add_button("Close", self.reject, 90)

    @staticmethod
    def entries(ev) -> list:
        """The log's rows as Timeline entries: the first sentence as the title,
        the rest under it, a save's folder as a link (RamanApp.logEntries)."""
        import re
        from .timeline import short_path
        E = []
        for e in ev:
            txt = re.sub(r"\s{2,}", "  ", str(e.text)).strip()
            m = re.match(r"^(.*?[.!?])\s+(\S.*)$", txt, re.S)
            ttl, det = (m.group(1), m.group(2)) if m else (txt, "")
            ttl = re.sub(r"\.$", "", ttl)
            kind = "info"
            if e.folder:
                kind = "save"
            elif any(w in txt.lower() for w in ("failed", "error", "could not", "cannot")):
                kind = "bad"
            E.append(dict(time=e.when.strftime("%H:%M:%S"), title=ttl, chips=[], detail=det,
                          folder=e.folder or "", short=short_path(e.folder) if e.folder else "", kind=kind))
        return E

    def export(self) -> None:
        f, _ = QFileDialog.getSaveFileName(self, "Save the log as", "RamanSuite_log.csv", "CSV (*.csv)")
        if f:
            pd.DataFrame(dict(Time=[e.when for e in self.events], Event=[e.text for e in self.events],
                              Folder=[e.folder for e in self.events])).to_csv(f, index=False)


class ProvenanceWindow(_TimelineWindow):
    """What was done to the working data, step by step (CorrectStage.showProvenance)."""

    def __init__(self, app, S, name: str = "Working data"):
        from .timeline import chips, op_title, short_path
        E = []
        for h in S.history:
            p = dict(h.get("params") or {})
            folder = short = ""
            t = p.get("target")
            if t and Path(str(t)).is_dir():           # a folder read or written is a link, not a chip
                folder, short = str(t), short_path(t)
                p.pop("target")
            when = h.get("when", "")
            when = when.strftime("%H:%M:%S") if hasattr(when, "strftime") else str(when)[-8:]
            E.append(dict(time=when, title=op_title(h.get("op", "")), chips=chips(p), detail="",
                          folder=folder, short=short, kind="step"))
        n = S.n_spectra
        super().__init__(app, "Provenance", name,
                         "%d %s  ·  %d %s" % (n, theme.plural(n, "spectrum", "spectra"), len(E),
                                              theme.plural(len(E), "step", "steps")), "steps", (820, 560))
        self.timeline.update(E)
        self.add_button("Copy", self.copy, 110, "The steps as text, to the clipboard")
        self.add_button("Close", self.reject, 90)


class ThemeTile(QFrame):
    """One theme, as a little picture of the window in it (SettingsWindow.pickerPage)."""

    def __init__(self, key: str, label: str, icon: str, side: str, bg: str, card: str, line: str, pick):
        super().__init__()
        self.key = key
        self.setObjectName("themeTile")
        self.setCursor(Qt.PointingHandCursor)
        self.mousePressEvent = lambda ev: pick(key)
        v = W.vbox(self, margins=(0, 0, 0, 0), spacing=0)
        pv = QFrame()
        pv.setObjectName("themePreview")
        pv.setStyleSheet(f"QFrame#themePreview {{ background: {bg}; border-top-left-radius: 9px; "
                         "border-top-right-radius: 9px; }")
        ph = W.hbox(pv, margins=(8, 8, 8, 8), spacing=5)
        r = QFrame()
        r.setStyleSheet(f"background: {side}; border-radius: 5px;")
        r.setFixedWidth(40)
        ph.addWidget(r)
        m = QFrame()
        m.setStyleSheet(f"background: {card}; border-radius: 5px;")
        mv = W.vbox(m, margins=(6, 6, 6, 6), spacing=4)
        for col, wpc in ((line, 0.7), (line, 0.45), ("#266BCC", 0.3)):
            bar = QFrame()
            bar.setFixedHeight(7)
            bar.setStyleSheet(f"background: {col}; border-radius: 3px;")
            row = W.hbox(spacing=0)
            row.addWidget(bar, int(100 * wpc))
            row.addStretch(int(100 * (1 - wpc)))
            mv.addLayout(row)
        mv.addStretch(1)
        ph.addWidget(m, 1)
        v.addWidget(pv, 1)
        lb = QFrame()
        lb.setObjectName("themeLabel")
        lh = W.hbox(lb, margins=(10, 7, 10, 7), spacing=7)
        ic = QLabel()
        ic.setPixmap(theme.tinted(icon, theme.colors()["Text"], 16).pixmap(16, 16))
        lh.addWidget(ic)
        t = QLabel(label)
        t.setStyleSheet("font-weight: 600;")
        lh.addWidget(t)
        self.note = QLabel("")
        self.note.setObjectName("cardNote")
        lh.addWidget(self.note)
        lh.addStretch(1)
        self.tick = QLabel("✓")
        self.tick.setStyleSheet(f"color: {theme.hex(theme.colors()['Accent'])}; font-size: 14px;")
        lh.addWidget(self.tick)
        v.addWidget(lb)

    def set_on(self, on: bool) -> None:
        self.setProperty("on", on)
        self.tick.setVisible(on)
        self.style().unpolish(self)
        self.style().polish(self)


class SettingsDialog(_Dialog):
    """Settings (SettingsWindow.m): the theme, saving, this machine, recent
    projects, each change kept as it is made."""

    def __init__(self, app):
        super().__init__(app, "Settings", (820, 660))
        self.app = app
        self.started = theme.resolved()
        self.lay.setSpacing(8)
        ap = W.Card("Appearance", undock=False, fold=False)
        ap.setFixedHeight(228)
        ag = QGridLayout(ap.body)
        ag.setContentsMargins(12, 8, 12, 10)
        ag.setVerticalSpacing(6)
        ag.setHorizontalSpacing(10)
        row = W.hbox(spacing=12)
        self.tiles = {}
        for k, lbl, ic, side, bg, card, line in (
                ("light", "Light", "theme-sun", "#1B2842", "#FFFFFF", "#FFFFFF", "#D6DEE8"),
                ("sepia", "Sepia", "theme-paper", "#3E3024", "#F8F2E7", "#F8F2E7", "#D7C7B0"),
                ("dark", "Dark", "theme-moon", "#121826", "#232833", "#232833", "#3A4152"),
                ("system", "System", "theme-monitor", "#1B2842",
                 "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0.5 #EFF1F5, stop:0.5001 #191D26)",
                 "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0.5 #FFFFFF, stop:0.5001 #232833)", "#8A93A3")):
            t = ThemeTile(k, lbl, ic, side, bg, card, line, self.choose_theme)
            self.tiles[k] = t
            row.addWidget(t, 1)
        ag.addLayout(row, 0, 0, 1, 2)
        self.theme_note = W.label("", muted=True)
        ag.addWidget(self.theme_note, 1, 0)
        self.restart_btn = W.button("Restart now", self.restart, primary=True,
                                    tip="Close and reopen the window in the new theme, on the same project")
        self.restart_btn.setIcon(QIcon(theme.icon("reset", "on")))
        ag.addWidget(self.restart_btn, 1, 1)
        ag.setRowStretch(0, 1)
        ag.setRowMinimumHeight(1, 28)
        self.lay.addWidget(ap)

        sv = W.Card("Saving", undock=False, fold=False)
        sv.setFixedHeight(190)
        sg = QGridLayout(sv.body)
        sg.setContentsMargins(12, 10, 12, 10)
        sg.setVerticalSpacing(10)
        sg.setHorizontalSpacing(12)
        sg.setColumnMinimumWidth(0, 170)
        sg.setColumnStretch(1, 1)
        sg.addWidget(W.label("Auto save", bold=True), 0, 0)
        self.auto = W.check("Write the output as each stage runs", app.session.auto_save,
                            fn=lambda: self.app.set_auto_save(self.auto.isChecked()),
                            tip="Off: nothing is written until you Save (Ctrl+S, or Save in the status bar)")
        sg.addWidget(self.auto, 0, 1)
        sg.addWidget(W.label("Recovery backup", bold=True), 1, 0)
        bk = W.hbox(spacing=8)
        self.backup = W.check("Back up everything every", bool(prefs.get("Backup", True)),
                              fn=self.set_backup,
                              tip="Kept in the project's Settings/recovery folder; offered back if "
                                  "RamanSuite crashes or hangs")
        self.minutes = W.spin(float(prefs.get("BackupMinutes", 5)), 1, 60, integer=True, fn=self.set_backup)
        self.minutes.setFixedWidth(70)
        self.minutes.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        bk.addWidget(self.backup)
        bk.addWidget(self.minutes)
        bk.addWidget(W.label("min"))
        bk.addStretch(1)
        sg.addLayout(bk, 1, 1)
        sg.addWidget(W.label("When output exists", bold=True), 2, 0)
        self.policy = W.combo(["Ask me each time", "Move the old output to an archive", "Replace it"],
                              data=["ask", "archive", "replace"], value=app.session.overwrite_policy,
                              fn=self.set_policy)
        sg.addWidget(self.policy, 2, 1)
        sg.addWidget(W.label("Updates", bold=True), 3, 0)
        self.updates = W.check("Ask when a new version is out", bool(prefs.get("CheckUpdates", True)),
                               fn=lambda: prefs.set("CheckUpdates", self.updates.isChecked()),
                               tip="Once a day, a few seconds after start, GitHub is asked for the newest "
                                   "release; nothing about you or your data is sent")
        sg.addWidget(self.updates, 3, 1)
        self.lay.addWidget(sv)

        mc = W.Card("This machine", undock=False, fold=False)
        mc.setFixedHeight(92)
        mh = W.hbox(mc.body, margins=(12, 10, 12, 10), spacing=12)
        ml = W.label(self.machine_text(), muted=True)
        ml.setWordWrap(True)
        mh.addWidget(ml, 1)
        b = W.button("Hardware and speed...", app.show_performance)
        b.setIcon(QIcon(theme.icon("settings", "ink")))
        mh.addWidget(b)
        self.lay.addWidget(mc)

        rc = W.Card("Recent projects", undock=False, fold=False)
        rc.setFixedHeight(92)
        rh = W.hbox(rc.body, margins=(12, 10, 12, 10), spacing=12)
        self.recent = W.label("", muted=True)
        rh.addWidget(self.recent, 1)
        b = W.button("Clear the list", self.clear_recent, tip="Forget the recent projects (the folders are "
                                                              "not touched)")
        b.setIcon(QIcon(theme.icon("delete", "ink")))
        rh.addWidget(b)
        self.lay.addWidget(rc)
        self.refresh_recent()

        bh = W.hbox()
        bh.addStretch(1)
        c = W.button("Close", self.accept, tip="Changes are kept as they are made")
        c.setFixedWidth(100)
        bh.addWidget(c)
        self.lay.addLayout(bh)
        self.refresh_theme()

    # the theme -------------------------------------------------------------------------
    def choose_theme(self, m: str) -> None:
        theme.set_mode(m)
        # put on at once, in every open window: no restart
        retheme = getattr(self.app, "retheme", None)
        if retheme is not None:
            retheme()
        self.refresh_theme()

    @property
    def theme(self):
        """For scripts: the chosen mode, as a combo would give it."""
        dlg = self

        class _Mode:
            def setCurrentText(self, m):  # noqa: N802
                dlg.choose_theme(m)

            def currentText(self):  # noqa: N802
                return theme.mode()
        return _Mode()

    def refresh_theme(self) -> None:
        m = theme.mode()
        for k, t in self.tiles.items():
            t.set_on(k == m)
        sysm = theme.resolved_system() if hasattr(theme, "resolved_system") else ""
        self.tiles["system"].note.setText(f"({sysm} now)" if sysm else "")
        # only if the theme could not be put on live is a restart offered
        changed = theme.resolved() != getattr(QApplication.instance(), "_rs_theme", theme.resolved())
        self.restart_btn.setVisible(changed)
        self.theme_note.setText("The open windows change when RamanSuite restarts." if changed else "")

    def restart(self) -> None:
        if self.app.interactive and QMessageBox.question(
                self, "Restart RamanSuite", "The window closes and opens again in the new theme, on the same "
                "project. Work not yet saved in this window is lost.") != QMessageBox.Yes:
            return
        self.accept()
        self.app.restart()

    # saving ------------------------------------------------------------------------------
    def set_backup(self) -> None:
        prefs.set("Backup", self.backup.isChecked())
        prefs.set("BackupMinutes", max(1, int(self.minutes.value())))
        if self.backup.isChecked():
            self.app.backup_timer.start(int(self.minutes.value() * 60_000))
        else:
            self.app.backup_timer.stop()

    def set_policy(self) -> None:
        self.app.session.overwrite_policy = self.policy.currentData()
        prefs.set("OverwritePolicy", self.policy.currentData())

    def refresh_recent(self) -> None:
        n = len(prefs.recent_projects())
        self.recent.setText(f"{n} {theme.plural(n, 'project', 'projects')} remembered")

    def clear_recent(self) -> None:
        prefs.forget_recent()
        try:
            self.app._fill_recent()
        except Exception:  # noqa: BLE001
            pass
        self.refresh_recent()

    @staticmethod
    def machine_text() -> str:
        t = "Threads, worker pool, GPU and plot detail for this computer."
        try:
            from ramansuite.util.perf import detect
            I = detect()
            t = f"{I.get('CPU', '')}  ·  {I.get('Cores', '')} cores  ·  {I.get('AutoThreads', '')} maths threads"
        except Exception:  # noqa: BLE001
            pass
        return t


class PerformanceDialog(_Dialog):
    """Hardware & speed (PerformanceDialog.m): this machine, a preset, the
    maths threads and the worker pool, the GPU and how much of each line is drawn."""

    PLOT_ITEMS = ["All points (sharpest)", "8000 per line", "4000 per line", "1500 per line (fastest)"]
    PLOT_DATA = [0, 8000, 4000, 1500]

    def __init__(self, app):
        super().__init__(app, "Hardware & speed", (660, 528))
        self.app = app
        self.info = perf.detect()
        self.gpu_probed = False
        self.lay.setContentsMargins(14, 12, 14, 12)
        self.lay.setSpacing(10)
        I = self.info

        p, m = W.titled_panel("This machine")
        g = QGridLayout(m)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(4)
        g.setHorizontalSpacing(10)
        self.hw = {}
        for k, name in enumerate(("System", "Processor", "Memory", "GPU")):
            g.setRowMinimumHeight(k, 20)
            g.addWidget(W.label(name, muted=True), k, 0)
            v = W.label("")
            self.hw[name] = v
            g.addWidget(v, k, 1, 1, 2)
        self.gpu_btn = W.button("Check GPU", self.probe_gpu, tip="Look for a usable NVIDIA GPU (takes a few "
                                                                 "seconds)")
        self.gpu_btn.setFixedHeight(22)
        g.addWidget(self.gpu_btn, 3, 3)
        g.setColumnStretch(1, 1)
        self.lay.addWidget(p)

        p, m = W.titled_panel("Preset")
        g = QGridLayout(m)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(10)
        rec = perf.recommend(I)
        names = dict(low="Low-spec", balanced="Balanced", high="High-end")
        self.preset = W.combo([f"Auto ({names.get(rec, rec)} for this machine)", "Low-spec", "Balanced",
                               "High-end", "Custom"], data=["auto", "low", "balanced", "high", "custom"],
                              fn=self.on_preset)
        self.preset.setFixedWidth(220)
        self.preset.setFixedHeight(26)
        # Theme.quiet: the explanation goes to the dropdown's tooltip
        self.preset.setToolTip("Low-spec suits ≤ 2 cores or < 4 GB memory: no worker pool, light plots. "
                               "High-end uses all fast cores, a worker pool and full-detail plots.")
        g.addWidget(self.preset, 0, 0)
        self.preset_note = W.label("", muted=True)
        g.addWidget(self.preset_note, 0, 1)
        g.setColumnStretch(1, 1)
        self.lay.addWidget(p)

        p, m = W.titled_panel("Processor")
        g = QGridLayout(m)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(6)
        g.setHorizontalSpacing(10)
        g.setColumnMinimumWidth(0, 150)
        g.addWidget(W.label("Maths threads"), 0, 0)
        self.threads = W.spin(I["AutoThreads"], 1, max(1, I["Logical"]), integer=True, fn=self.custom,
                              tip="How many CPU threads the maths may use")
        self.threads.setFixedWidth(120)
        g.addWidget(self.threads, 0, 1)
        self.all_cores = W.check("automatic", True, fn=self.custom,
                                 tip=f"The library's own choice: {I['AutoThreads']} here.")
        g.addWidget(self.all_cores, 0, 2)
        g.addWidget(W.label(f"automatic = {I['AutoThreads']} of {I['Cores']} cores", muted=True), 0, 3)
        g.addWidget(W.label("Worker pool"), 1, 0)
        self.workers = W.combo(["Off", "Threads", "Processes"], data=["off", "threads", "processes"],
                               fn=self.custom, tip="Threads: light and quick to start. Processes: separate "
                                                   "Pythons, more memory, start slowly")
        self.workers.setFixedWidth(120)
        g.addWidget(self.workers, 1, 1)
        g.addWidget(W.label("workers"), 1, 2)
        n = max(1, I["Cores"])
        self.nworkers = W.combo(["automatic"] + [str(k) for k in range(1, n + 1)], data=list(range(n + 1)),
                                fn=self.custom)
        g.addWidget(self.nworkers, 1, 3)
        self.pool_note = W.label("", muted=True)
        self.pool_note.setWordWrap(True)
        g.addWidget(self.pool_note, 2, 0, 1, 4)
        g.setColumnStretch(3, 1)
        self.lay.addWidget(p)

        p, m = W.titled_panel("GPU and display")
        g = QGridLayout(m)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(6)
        g.setHorizontalSpacing(10)
        g.setColumnMinimumWidth(0, 150)
        g.addWidget(W.label("GPU"), 0, 0)
        self.gpu = W.combo(["Off", "Auto (large data sets only)", "Always"], data=["off", "auto", "on"],
                           fn=self.custom, tip="A GPU only pays for large sets (maps, long series): copying "
                                               "one spectrum to the card costs more than it saves.")
        g.addWidget(self.gpu, 0, 1)
        self.gpu_note = W.label("", muted=True)
        g.addWidget(self.gpu_note, 1, 0, 1, 2)
        g.addWidget(W.label("Plot detail"), 2, 0)
        self.plot = W.combo(self.PLOT_ITEMS, data=self.PLOT_DATA, fn=self.custom,
                            tip="Lines are thinned for drawing only, keeping every peak's top and bottom; "
                                "the data are never changed")
        g.addWidget(self.plot, 2, 1)
        self.defer = W.check("Hidden tabs redraw only when opened", False, fn=self.custom,
                             tip="Loading or fitting does not redraw tabs you are not looking at; they "
                                 "catch up the moment you open them")
        g.addWidget(self.defer, 3, 0, 1, 2)
        g.setColumnStretch(1, 1)
        self.lay.addWidget(p)
        self.lay.addStretch(1)
        # rows of fixed height (MATLAB RowHeight 26)
        for w in (self.threads, self.workers, self.nworkers, self.gpu, self.plot):
            w.setFixedHeight(26)
        # "Where each setting is used": off the page, each row goes to its own
        # control's tooltip
        use = [(self.threads, "Every calculation: fits, corrections, smoothing."),
               (self.workers, "Fit all of 16 or more spectra with Seed = model or data (Seed = previous "
                              "starts each fit from the last, so it runs in order).  Restarts of 8 or "
                              "more.  Corrections of 200 or more spectra."),
               (self.workers, "A thread pool starts in 1-2 s; a process pool in about 30 s and uses "
                              "much more memory."),
               (self.gpu, "Bose correction of large sets.  One spectrum is too small to gain from it."),
               (self.plot, "Every plot.  Lines are thinned for drawing only; each peak's top is always "
                           "kept."),
               (self.defer, "A tab you are not looking at catches up when you open it.")]
        for w, t in use:
            tip = w.toolTip()
            w.setToolTip((tip + "\n" if tip else "") + "Used for: " + t)

        b = W.hbox(spacing=8)
        u = W.button("Use recommended", lambda: self.show_settings(perf.preset("auto", self.info)))
        u.setFixedHeight(34)
        b.addWidget(u, 1)
        s = W.button("Save", self.save, primary=True)
        s.setFixedSize(120, 34)
        b.addWidget(s)
        c = W.button("Cancel", self.reject)
        c.setFixedSize(120, 34)
        b.addWidget(c)
        self.lay.addLayout(b)
        self.show_settings(perf.settings())
        # fitHeight: the window as tall as what it holds, no empty band at the foot
        self.resize(self.width(), self.sizeHint().height())

    def show_settings(self, s: dict) -> None:
        I = self.info
        self._quiet = True
        self.hw["System"].setText(f"{I['OS']}  ·  Python {I['Python']}")
        self.hw["Processor"].setText(f"{I['CPU']}  ·  {I['Cores']} cores, {I['Logical']} threads")
        ram = I.get("RAMGB", math.nan)
        self.hw["Memory"].setText(f"{ram:.1f} GB" if math.isfinite(ram) else "unknown")
        self.show_gpu()
        W.set_combo(self.preset, s["Preset"])
        self.all_cores.setChecked(s["Threads"] <= 0)
        self.threads.setValue(int(min(max(1, s["Threads"] if s["Threads"] > 0 else I["AutoThreads"]),
                                      self.threads.maximum())))
        W.set_combo(self.workers, s["Workers"])
        W.set_combo(self.nworkers, min(int(s["NWorkers"]), self.nworkers.count() - 1))
        W.set_combo(self.gpu, s.get("GPU", "off"))
        k = int(np.argmin([abs(d - s["PlotPoints"]) for d in self.PLOT_DATA]))
        self.plot.setCurrentIndex(k)
        self.defer.setChecked(bool(s["DeferHidden"]))
        self._quiet = False
        self.sync()

    def current(self) -> dict:
        s = perf.defaults()
        s.update(Preset=self.preset.currentData(),
                 Threads=0 if self.all_cores.isChecked() else self.threads.value(),
                 Workers=self.workers.currentData(), NWorkers=self.nworkers.currentData(),
                 GPU=self.gpu.currentData(), PlotPoints=self.plot.currentData(),
                 DeferHidden=self.defer.isChecked())
        return s

    def on_preset(self) -> None:
        if getattr(self, "_quiet", False):
            return
        v = self.preset.currentData()
        if v == "custom":
            self.sync()
            return
        self.show_settings(perf.preset(v, self.info))

    def custom(self) -> None:
        if getattr(self, "_quiet", False):
            return
        self._quiet = True
        W.set_combo(self.preset, "custom")
        self._quiet = False
        self.sync()

    def sync(self) -> None:
        self.threads.setEnabled(not self.all_cores.isChecked())
        self.nworkers.setEnabled(self.workers.currentData() != "off")
        self.pool_note.setText("No pool running")
        self.pool_note.setToolTip("A pool is started the first time it is needed, never at launch.")
        self.gpu.setEnabled(self.gpu_ready())
        self.preset_note.setText({"auto": "From this machine", "custom": "Custom"}.get(self.preset.currentData(), ""))

    def gpu_ready(self) -> bool:
        return bool(self.info.get("GPUReady", False))

    def show_gpu(self) -> None:
        I = self.info
        if self.gpu_probed and I.get("GPUName"):
            mem = I.get("GPUMemGB", math.nan)
            self.hw["GPU"].setText(I["GPUName"] + (f"  ·  {mem:.1f} GB" if math.isfinite(mem) else ""))
        elif self.gpu_probed:
            self.hw["GPU"].setText("none found")
        else:
            self.hw["GPU"].setText("not checked yet")
        # as MATLAB: the note says something only once the GPU has been checked
        self.gpu_note.setText(str(I.get("GPUNote", "")) if self.gpu_probed else "")
        self.gpu_btn.setEnabled(not self.gpu_probed)

    def probe_gpu(self) -> None:
        """Look for the graphics card. RamanSuite 2 has no GPU maths (in 1.3.0
        only the Bose correction of large maps used one), so the card is shown
        but the GPU setting stays off."""
        from PySide6.QtGui import QGuiApplication
        d = W.busy_dialog(self, "Looking for a GPU...", "Checking")
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            g = perf.find_gpu()
        finally:
            QGuiApplication.restoreOverrideCursor()
            d.close()
        note = ("Found, but RamanSuite has no GPU path: everything runs on the CPU." if g
                else "No graphics card found: everything runs on the CPU.")
        self.info.update(GPUReady=False, GPUName=g.get("Name", ""), GPUMemGB=g.get("MemGB", math.nan),
                         GPUNote=note)
        self.gpu_probed = True
        self.show_gpu()
        self.sync()

    def save(self) -> None:
        s = self.current()
        old = perf.settings()
        perf.save(s)
        self.accept()
        if old["PlotPoints"] != s["PlotPoints"]:
            st = self.app.stages.get(self.app.stage)
            if st is not None and st.built:
                st.on_show()
        thr = f"{s['Threads']} threads" if s["Threads"] > 0 else "automatic threads"
        pts = f"{s['PlotPoints']} points per line" if s["PlotPoints"] > 0 else "all points"
        self.app.session.say("Hardware & speed saved: %s, %s, worker pool %s, GPU %s.", thr, pts, s["Workers"],
                             s["GPU"])


class _ChoiceDelegate(W.TintDelegate):
    """A cell edited by picking from a list (MATLAB's ColumnFormat {'a', 'b'})."""

    def __init__(self, parent, items):
        super().__init__(parent)
        self.items = list(items)

    def createEditor(self, parent, option, index):  # noqa: N802 (Qt's name)
        from PySide6.QtWidgets import QComboBox
        c = QComboBox(parent)
        c.addItems(self.items)
        return c

    def setEditorData(self, editor, index):  # noqa: N802
        i = editor.findText(str(index.data(Qt.EditRole)))
        editor.setCurrentIndex(max(i, 0))

    def setModelData(self, editor, model, index):  # noqa: N802
        model.setData(index, editor.currentText(), Qt.EditRole)


class _MonoDelegate(W.TintDelegate):
    """A column in a fixed-width face (HtmlTable Mono): the patterns."""

    def initStyleOption(self, option, index):  # noqa: N802
        super().initStyleOption(option, index)
        option.font.setFamily("Consolas")


RULE_COLS = ["On", "Measures", "Variable", "Read from", "Type", "Pattern (one ( ) group = the number kept)"]


class RulesDialog(_Dialog):
    """Edit, add and test the rules that read the file names (DataStage.showRules).

    Three cards, add a variable, the rules, what they read, and the one
    decision at the foot. RESCAN is True after Apply and rescan."""

    def __init__(self, app, rules, folder: str, pattern: str, recursive: bool = False):
        super().__init__(app, "Metadata rules", (1080, 760))
        from PySide6.QtWidgets import QSplitter
        from ramansuite.util import variables as V
        self.app_, self.rules, self.old = app, rules, rules
        self.folder, self.pattern, self.recursive = folder, pattern or "*.*", recursive
        self.lay.setContentsMargins(10, 10, 10, 10)
        self.lay.setSpacing(8)
        self.K = V.known()
        self.files = self._folder_files()

        # ---- add a variable: the easy way ----
        add = W.Card("Add a variable", undock=False)
        add.setFixedHeight(150)
        q = W.grid(add.body, margins=(10, 8, 10, 8), spacing=6)
        q.setHorizontalSpacing(8)
        for c, w in enumerate((70, 190, 50, 110, 40, 70, 0, 110)):
            q.setColumnMinimumWidth(c, w)
        q.setColumnStretch(6, 1)
        q.addWidget(W.label("Measured"), 0, 0)
        self.qv = W.combo([f"{d['Label']} ({d['Unit']})" for d in self.K] + ["Your own..."],
                          data=[d["Var"] for d in self.K] + ["custom"], fn=self.quick)
        q.addWidget(self.qv, 0, 1)
        q.addWidget(W.label("name"), 0, 2)
        self.qn = W.line_edit(placeholder="e.g. Angle")
        q.addWidget(self.qn, 0, 3)
        q.addWidget(W.label("unit"), 0, 4)
        self.qu = W.line_edit(placeholder="deg")
        q.addWidget(self.qu, 0, 5)
        q.addWidget(W.button("Add this rule", self.add_quick, primary=True), 0, 7)
        q.addWidget(W.label("Number"), 1, 0)
        self.qw = W.combo(["comes before the text", "comes after the text"], data=["before", "after"],
                          fn=self.quick)
        q.addWidget(self.qw, 1, 1)
        self.qt = W.line_edit("K", placeholder="K, GPa, T, kV/cm, %, x=")
        self.qt.textChanged.connect(lambda t: self.quick(t))
        q.addWidget(self.qt, 1, 2, 1, 2)
        self.qr = W.label("", muted=True)
        f = self.qr.font()
        f.setFamily("Consolas")
        self.qr.setFont(f)
        q.addWidget(self.qr, 1, 4, 1, 4)
        self.qe = QLabel("")
        self.qe.setWordWrap(True)
        self.qe.setStyleSheet("color: %s;" % ("#334766" if theme.resolved() == "light"
                                               else theme.hex(theme.colors()["AccentDark"])))
        q.addWidget(self.qe, 2, 0, 1, 8)

        # ---- every rule in force ----
        rc = W.Card("Rules")
        self.table = W.Table(self._display(rules), editable=["On", "Variable", "Read from", "Type",
                                                              RULE_COLS[5]], fit_rows=False)
        self.table.setProperty("html", True)
        self.table.setToolTip("Read from:  name = the file name,  path = the folders above it,  "
                              "header = the first lines inside the file")
        self.table.setItemDelegateForColumn(3, _ChoiceDelegate(self.table, ["name", "path", "header"]))
        self.table.setItemDelegateForColumn(4, _ChoiceDelegate(self.table, ["double", "string"]))
        self.table.setItemDelegateForColumn(5, _MonoDelegate(self.table))
        W.vbox(rc.body).addWidget(self.table)
        self.tools = W.TableTools(self.table, app=app, card=rc, title="Rules", pop_out=False)
        rc.add_tool("", self.add_row, icon="plus", tip="Add a blank rule")
        rc.add_tool("", self.remove_row, icon="delete",
                    tip="Remove selected\nThe rule whose row is selected")
        rc.add_tool("", self.load, icon="import", tip="Load...\nA rule set saved earlier")
        rc.add_tool("", self.save, icon="save", tip="Save as...\nThis rule set, to use again")
        rc.add_tool("Test", self.test, icon="run", tip="What these rules read from the files in the folder")
        self.table.model_.edited.connect(lambda *a: self.test())

        # ---- what the rules read ----
        pc = W.Card("What the rules read from your files")
        self.preview = W.Table(fit_rows=False)
        self.preview.setProperty("html", True)
        self.preview.setProperty("empty", "Press Test to see what the rules read")
        W.vbox(pc.body).addWidget(self.preview)
        W.TableTools(self.preview, app=app, card=pc, title="What the rules read", pop_out=True)

        sp = QSplitter(Qt.Vertical)
        sp.setChildrenCollapsible(False)
        sp.setHandleWidth(8)
        for w in (add, rc, pc):
            sp.addWidget(w)
        sp.setStretchFactor(1, 14)
        sp.setStretchFactor(2, 10)
        self.lay.addWidget(sp, 1)
        b = W.hbox(spacing=8)
        b.addStretch(1)
        c = W.button("Close", self.reject)
        c.setFixedWidth(100)
        b.addWidget(c)
        a = W.button("Apply and rescan", self.accept, primary=True)
        a.setFixedWidth(170)
        b.addWidget(a)
        self.lay.addLayout(b)
        self.quick()
        self.test()

    # ---- the quick rule ----
    def _folder_files(self) -> list:
        from ramansuite.io.rules import resolve_files
        try:
            if self.folder and Path(self.folder).is_dir():
                return [str(f) for f in resolve_files(self.folder, self.pattern, False)]
        except Exception:  # noqa: BLE001
            pass
        return []

    def quick(self, typing=None) -> None:
        """The rule the boxes describe, and what it reads from the first file."""
        from ramansuite.util import variables as V
        v = self.qv.currentData()
        own = v == "custom"
        self.qn.setEnabled(own)
        self.qu.setEnabled(own)
        if typing is None and not own:
            d = next(d for d in self.K if d["Var"] == v)
            self.qn.setText(d["Label"])
            self.qu.setText(d["Unit"])
        txt = self.qt.text() if typing is None else str(typing)
        if not txt.strip():
            self.qr.setText("")
            self.qe.setText("Type the text that sits next to the number.")
            return
        pat = V.pattern(txt, self.qw.currentData())
        self.qr.setText("pattern  " + pat)
        if not self.files:
            self.qe.setText("Choose a folder in stage 1 to see what this reads.")
            return
        nm = [Path(f).stem for f in self.files]
        vals = V.parse(nm, pat)
        ok = np.isfinite(vals)
        if not ok.any():
            self.qe.setText("Reads nothing from %s (or any of the %d files)." % (nm[0], len(nm)))
        else:
            k = int(np.argmax(ok))
            self.qe.setText("%s   →   %g          (%d of %d files have a value)"
                            % (nm[k], vals[k], int(ok.sum()), len(nm)))

    def add_quick(self) -> None:
        import re
        from ramansuite.util import variables as V
        v = self.qv.currentData()
        s = self.app_.session
        if v == "custom":
            lab = self.qn.text().strip()
            if not lab:
                QMessageBox.warning(self, "No name", "Give the variable a name.")
                return
            v = re.sub(r"\W", "", lab.replace(" ", "_")) or "Var"
            if v[0].isdigit():
                v = "x" + v
            if V.find(v) is None:
                C = [c for c in (s.custom_vars or []) if str(c.get("Var")) != v]
                C.append(dict(Var=v, Label=lab, Unit=self.qu.text()))
                s.custom_vars = C
                if s.project is not None and hasattr(s, "save_variables"):
                    s.save_variables()
        if not self.qt.text().strip():
            return
        pat = V.pattern(self.qt.text(), self.qw.currentData())
        D = self.table.df
        at = next((i for i in range(len(D)) if str(D["Variable"].iloc[i]) == v), len(D))
        row = pd.DataFrame([{RULE_COLS[0]: True, RULE_COLS[1]: V.label(v, s.custom_vars), RULE_COLS[2]: v,
                             RULE_COLS[3]: "name", RULE_COLS[4]: "double", RULE_COLS[5]: pat}])
        D = pd.concat([D.iloc[:at], row, D.iloc[at:]], ignore_index=True)
        self.table.set_frame(D)
        self.table.selectRow(at)
        self.table.scrollTo(self.table.model_.index(at, 0))
        self.test()

    # ---- the table ----
    def _display(self, R) -> pd.DataFrame:
        """The rules as the window shows them: on/off first, then what each
        one measures in words (rulesDisplay)."""
        from ramansuite.util import variables as V
        cv = self.app_.session.custom_vars
        return pd.DataFrame({RULE_COLS[0]: [bool(r.Enabled) for r in R.rules],
                             RULE_COLS[1]: [V.label(r.Var, cv) for r in R.rules],
                             RULE_COLS[2]: [r.Var for r in R.rules],
                             RULE_COLS[3]: [r.Source for r in R.rules],
                             RULE_COLS[4]: [r.Type for r in R.rules],
                             RULE_COLS[5]: [r.Pattern for r in R.rules]}, columns=RULE_COLS)

    def _rules(self):
        """A rule set from the table; a transform (and unit) that came with a
        rule is kept while the rule still says the same thing (rulesFrom)."""
        from ramansuite.io.rules import MetaRules
        R = MetaRules.minimal()
        for r in self.table.df.itertuples(index=False):
            var, pat = str(r[2]).strip(), str(r[5])
            if not var or not pat:
                continue
            old = next((o for o in self.old.rules if o.Var == var and o.Pattern == pat), None)
            R = R.add(var, pat, source=str(r[3]), type=str(r[4]), enabled=bool(r[0]),
                      transform=old.Transform if old else "", unit=old.Unit if old else "")
        return R

    def add_row(self) -> None:
        D = pd.concat([self.table.df, pd.DataFrame([[True, "MyVariable", "MyVariable", "name", "double",
                                                     r"(\d+(?:\.\d+)?)\s*unit"]], columns=RULE_COLS)],
                      ignore_index=True)
        self.table.set_frame(D)
        self.table.selectRow(len(D) - 1)

    def remove_row(self) -> None:
        rows = self.table.selected_rows()
        if not rows:
            QMessageBox.warning(self, "Nothing selected", "Select the row to remove first.")
            return
        self.table.set_frame(self.table.df.drop(index=rows[:1]).reset_index(drop=True))

    def load(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Open a rule set", "", "Rule sets (*.json)")
        if not f:
            return
        from ramansuite.io.rules import MetaRules
        try:
            R = MetaRules.load(f)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Could not read that file", str(e))
            return
        self.old = R
        self.table.set_frame(self._display(R))
        self.app_.session.say("Loaded %d rule(s) from %s.", len(R.rules), Path(f).name)

    def save(self) -> None:
        f, _ = QFileDialog.getSaveFileName(self, "Save the rules as", "metadata rules.json",
                                           "Rule sets (*.json)")
        if not f:
            return
        try:
            self._rules().save(f)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Could not save the rules", str(e))
            return
        self.app_.session.wrote(str(Path(f).parent), "Rules saved as %s.", Path(f).name)

    def test(self) -> None:
        """What this rule set makes of the files in the folder (testRules)."""
        if not self.folder or not Path(self.folder).is_dir():
            self.preview.set_frame(pd.DataFrame({"Test": ["Choose a folder in stage 1 first."]}))
            return
        try:
            T = self._rules().preview(self.folder, pattern=self.pattern, recursive=self.recursive)
        except Exception as e:  # noqa: BLE001
            self.preview.set_frame(pd.DataFrame({"Problem": [str(e)]}))
            return
        self.preview.set_frame(T.iloc[:40].reset_index(drop=True))

    def accept(self) -> None:
        try:
            self.rules = self._rules()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "That rule cannot be used", str(e))
            return
        super().accept()


class ConditionsDialog(_Dialog):
    """The master file (DataStage.showConditions): what was the same for every
    spectrum. The fields the report needs come first, marked, and tinted while
    empty. REQUIRED refuses to save until they are filled."""

    def __init__(self, app, T: pd.DataFrame, required: bool = False):
        super().__init__(app, "Measurement conditions", (640, 600))
        from .session import REPORT_FIELDS
        self.required = required
        T = T[["Field", "Value"]].copy().astype(str)
        need = T["Field"].isin(REPORT_FIELDS)
        T[""] = np.where(need, "needed for the report", "")
        T = pd.concat([T[need], T[~need]], ignore_index=True)
        if required:
            msg = W.label("Fill every field marked 'needed for the report' ('none' where it does not apply).",
                          muted=True)
            msg.setWordWrap(True)
            self.lay.addWidget(msg)
        self.t = W.Table(T, editable=["Value"], fit_rows=False)
        self.t.horizontalHeader().setStretchLastSection(False)
        self.t.setColumnWidth(0, 200)
        self.t.setColumnWidth(2, 150)
        self.t.horizontalHeader().setSectionResizeMode(1, __import__("PySide6.QtWidgets", fromlist=["QHeaderView"]).QHeaderView.Stretch)
        self.t.model_.edited.connect(lambda *a: self.mark())
        self.lay.addWidget(self.t, 1)
        h = W.hbox(spacing=6)
        h.addWidget(W.button("Save", self.save, primary=True), 1)
        h.addWidget(W.button("Add a field", self.add, tip="Appends a blank line: type the name of anything "
                                                          "the list does not already have"), 1)
        h.addWidget(W.button("Cancel", self.reject), 1)
        self.lay.addLayout(h)
        self.mark()

    def mark(self) -> None:
        """Colour what the report still needs."""
        D = self.t.df
        tint = QColor.fromRgbF(1, 0.93, 0.82)
        self.t.model_.row_colours = {i: tint for i in range(len(D))
                                     if D.iloc[i, 2] and not str(D.iloc[i, 1]).strip()}
        self.t.viewport().update()

    def add(self) -> None:
        D = pd.concat([self.t.df, pd.DataFrame([{"Field": "", "Value": "", "": ""}])], ignore_index=True)
        self.t.set_frame(D, editable=["Field", "Value"])
        self.mark()

    def save(self) -> None:
        D = self.t.df
        miss = [f for f, v, r in D.itertuples(index=False) if r and not str(v).strip()]
        if self.required and miss:
            QMessageBox.warning(self, "Not complete", "Still needed for the report:\n"
                                + "\n".join("  " + m for m in miss))
            return
        self.accept()

    def table(self) -> pd.DataFrame:
        D = self.t.df[["Field", "Value"]].copy()
        return D[D["Field"].astype(str).str.strip() != ""].reset_index(drop=True)


class VariableDialog(_Dialog):
    """Say what a series was measured against, and its values (VariableDialog.m).

    The value of the variable for each spectrum is read from its file name by
    saying what text sits next to the number, "GPa" in 12.5GPa, "T" in 2T,
    "x=" in x=0.15, with no regular expression to write. The result is shown
    at once and every value can be typed over, so a name the rule cannot read
    is fixed by hand. (The expression it builds is shown, and can be edited,
    for anyone who wants one.) values() is a table with a Name column and one
    column named after the variable; var, label_ and unit_ say which.
    """

    def __init__(self, app, var: str = ""):
        super().__init__(app, "What was varied", (620, 640))
        from PySide6.QtWidgets import QGroupBox, QLineEdit
        from ramansuite.util import variables as V
        self.V = V
        self.setModal(True)
        self.lay.setContentsMargins(14, 12, 14, 12)
        self.lay.setSpacing(10)
        S = app.session.raw
        n = S.n_spectra if S is not None else 0
        self.names = [S.get(k).name for k in range(n)]
        src = list(S.meta["Source"]) if S is not None and "Source" in S.vars else list(self.names)
        self.files = [str(f) for f in src]
        self.var = self.label_ = self.unit_ = ""
        self.K = V.known()
        items = [f"{d['Label']} ({d['Unit']})" for d in self.K] + ["Your own..."]
        data = [d["Var"] for d in self.K] + ["custom"]

        # ---- the variable ----
        gb = QGroupBox("Variable")
        m = QGridLayout(gb)
        m.setHorizontalSpacing(8)
        m.setVerticalSpacing(6)
        m.addWidget(W.label("Measured"), 0, 0)
        self.var_box = W.combo(items, data=data, fn=self.on_var)
        m.addWidget(self.var_box, 0, 1, 1, 3)
        m.addWidget(W.label("Name"), 1, 0)
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. Strain")
        self.name.editingFinished.connect(self.preview)
        m.addWidget(self.name, 1, 1)
        m.addWidget(W.label("unit"), 1, 2)
        self.unit = QLineEdit()
        self.unit.setPlaceholderText("e.g. %")
        self.unit.setFixedWidth(110)
        m.addWidget(self.unit, 1, 3)
        m.setColumnMinimumWidth(0, 70)
        m.setColumnStretch(1, 1)
        self.lay.addWidget(gb)

        # ---- reading it from the file names ----
        gb = QGroupBox("Read it from the file names")
        m = QGridLayout(gb)
        m.setHorizontalSpacing(8)
        m.setVerticalSpacing(6)
        m.addWidget(W.label("Number"), 0, 0)
        self.where = W.combo(["comes before", "comes after", "is not in the names"],
                             data=["before", "after", "none"], fn=self.preview)
        self.where.setFixedWidth(150)
        m.addWidget(self.where, 0, 1)
        m.addWidget(W.label("the text"), 0, 2)
        self.text = QLineEdit()
        self.text.setPlaceholderText("GPa, T, K, x=, %")
        self.text.textEdited.connect(lambda *_: self.preview())
        m.addWidget(self.text, 0, 3)
        m.addWidget(W.label("Pattern", muted=True), 1, 0)
        self.regex = QLineEdit()
        f = self.regex.font()
        f.setFamily("Consolas")
        self.regex.setFont(f)
        self.regex.setToolTip("Built from the two boxes above. Edit it only if you know regular expressions; "
                              "one (...) group = the number.")
        self.regex.editingFinished.connect(lambda: self.preview(from_regex=True))
        m.addWidget(self.regex, 1, 1, 1, 3)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        m.addWidget(self.note, 2, 0, 1, 4)
        m.setColumnMinimumWidth(0, 70)
        m.setColumnMinimumWidth(2, 90)
        m.setColumnStretch(3, 1)
        self.lay.addWidget(gb)

        # ---- the values, editable ----
        self.t = W.Table(pd.DataFrame(columns=["Spectrum", "File", "Value"]), editable=["Value"],
                         fit_rows=False)
        self.lay.addWidget(self.t, 1)
        row = QWidget()
        h = W.hbox(row, spacing=8)
        h.addWidget(W.label("Type over any value the names do not give.", muted=True), 1)
        ok = W.button("Use these values", self.done_, primary=True)
        ok.setFixedWidth(120)
        h.addWidget(ok)
        cancel = W.button("Cancel", self.reject)
        cancel.setFixedWidth(120)
        h.addWidget(cancel)
        row.setFixedHeight(34)
        self.lay.addWidget(row)

        if var and var in data:
            W.set_combo(self.var_box, var)
        elif var:
            W.set_combo(self.var_box, "custom")
            self.name.setText(var)
        self.on_var()

    def on_var(self) -> None:
        v = self.var_box.currentData()
        on = v == "custom"
        self.name.setEnabled(on)
        self.unit.setEnabled(on)
        if not on:
            d = next(k for k in self.K if k["Var"] == v)
            self.name.setText(d["Label"])
            self.unit.setText(d["Unit"])
            self.text.setText(d["Suffix"])
            W.set_combo(self.where, "before")
        self.preview()

    def preview(self, from_regex: bool = False) -> None:
        """Read every name with the current rule, show the values."""
        txt = self.text.text()
        where = self.where.currentData()
        if not from_regex:
            self.regex.setText("" if where == "none" or not txt.strip() else self.V.pattern(txt, where))
        p = self.regex.text()
        # the file name without its folder: a folder called 300K must not give
        # every spectrum in it the same temperature
        src = [Path(f).stem or n for f, n in zip(self.files, self.names)]
        bad = ""
        try:
            v = self.V.parse(src, p)
            # a name that was cut down to the value (11K) still says it
            miss = np.isnan(v)
            if miss.any():
                v[miss] = self.V.parse([n for n, m in zip(self.names, miss) if m], p)
        except Exception as e:  # noqa: BLE001
            v = np.full(len(self.names), np.nan)
            bad = f"That pattern is not valid: {e}"
        old = self.t.df
        D = pd.DataFrame({"Spectrum": self.names, "File": src, "Value": v})
        # values typed by hand survive a change of rule where it finds none
        if len(old) == len(v) and "Value" in old:
            ov = pd.to_numeric(old["Value"], errors="coerce").to_numpy(float)
            keep = np.isnan(v) & np.isfinite(ov)
            D.loc[keep, "Value"] = ov[keep]
        self.t.set_frame(D, editable=["Value"])
        n = int(np.isfinite(pd.to_numeric(D["Value"], errors="coerce")).sum())
        if bad:
            self.note.setText(bad)
            self.note.setStyleSheet("color: rgb(191, 64, 38);")
        else:
            self.note.setText(f"{n} of {len(v)} spectra have a value.")
            self.note.setStyleSheet("color: rgb(97, 105, 122);")

    def done_(self) -> None:
        import re
        v = self.var_box.currentData()
        if v == "custom":
            lab = self.name.text().strip()
            if not lab:
                QMessageBox.warning(self, "No name", "Give the variable a name.")
                return
            var = re.sub(r"\W", "_", lab)
            if not re.match(r"[A-Za-z]", var):
                var = "x" + var
            self.var, self.label_, self.unit_ = var, lab, self.unit.text()
        else:
            d = self.V.find(v)
            self.var, self.label_, self.unit_ = d["Var"], d["Label"], d["Unit"]
        D = self.t.df
        if not np.isfinite(pd.to_numeric(D["Value"], errors="coerce")).any():
            QMessageBox.warning(self, "No values", "No spectrum has a value yet. Say what text sits next to "
                                                   "the number, or type the values in.")
            return
        self.accept()

    def values(self) -> pd.DataFrame:
        D = self.t.df
        return pd.DataFrame({"Name": list(D["Spectrum"]),
                             self.var: pd.to_numeric(D["Value"], errors="coerce").to_numpy(float)})


class FormulaDialog(_Dialog):
    """A component of your own, typed as a formula in x."""

    def __init__(self, app, kind: str = "peak"):
        super().__init__(app, "A component of your own", (600, 420))
        self.component = None
        w = QWidget()
        g = W.grid(w, margins=(0, 0, 0, 0))
        g.addWidget(W.label("Name"), 0, 0)
        self.name = W.line_edit("mypeak" if kind != "trend" else "mytrend")
        g.addWidget(self.name, 0, 1)
        g.addWidget(W.label("Kind"), 1, 0)
        self.kind = W.combo(["peak", "background", "continuum", "trend"], kind)
        g.addWidget(self.kind, 1, 1)
        g.addWidget(W.label("Formula in x"), 2, 0)
        self.expr = W.line_edit("A ./ (1 + ((x - xc)./w).^2)" if kind != "trend"
                                else "w0 - A*exp(-Ea/(8.617e-5*x))")
        g.addWidget(self.expr, 2, 1)
        g.addWidget(W.label("Start values"), 3, 0)
        self.defaults = W.line_edit("", placeholder="one per parameter, in order (optional)")
        g.addWidget(self.defaults, 3, 1)
        self.params = W.label("", muted=True)
        g.addWidget(self.params, 4, 1)
        self.expr.textChanged.connect(self.show_params)
        self.show_params()
        g.setRowStretch(5, 1)
        g.setColumnStretch(1, 1)
        self.lay.addWidget(w)
        self.buttons("Create")

    def show_params(self) -> None:
        from ramansuite.model import symbols_in
        try:
            self.params.setText("Parameters: " + ", ".join(symbols_in(self.expr.text())))
        except Exception as e:  # noqa: BLE001
            self.params.setText(str(e))

    def accept(self) -> None:
        from ramansuite.model import from_expression
        kw = {}
        if self.defaults.text().strip():
            kw["defaults"] = [float(v) for v in self.defaults.text().replace(",", " ").split()]
        try:
            self.component = from_expression(self.kind.currentText(), self.name.text().strip(),
                                             self.expr.text(), **kw)
            self.component.validate()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Formula", str(e))
            return
        super().accept()


class OrderDialog(_Dialog):
    """The spectra Fit all fits, and their order (chooseCustomOrder):
    tick what to fit; move a row up or down to set the sequence, each fit
    starts from the one before it."""

    def __init__(self, app, S, order=()):
        super().__init__(app, "Custom batch order", (460, 520))
        self.setModal(True)
        self.lay.setContentsMargins(12, 10, 12, 10)
        self.lay.setSpacing(8)
        n = S.n_spectra
        self.names = [S.get(k).name for k in range(n)]
        self.T = S.meta["Temperature"].to_numpy(float) if "Temperature" in S.vars else np.full(n, np.nan)
        # start from the last custom choice, or everything low to high
        prev = [k for k in order if 0 <= k < n]
        if not prev:
            self.rows = list(np.argsort(self.T, kind="stable"))   # sort(T): NaN last
            self.ticked = [True] * n
        else:
            self.rows = prev + [k for k in range(n) if k not in prev]
            self.ticked = [k in prev for k in self.rows]
        self.t = W.Table(fit_rows=False)
        # Theme.quiet: the explanation is the table's tooltip
        self.t.setToolTip("Tick the spectra to fit. They are fitted from the top down, each starting from "
                          "the one before it.")
        self.lay.addWidget(self.t, 1)
        mv = QWidget()
        h = W.hbox(mv, spacing=6)
        for text, fn in (("▲ Up", lambda: self.move(-1)), ("▼ Down", lambda: self.move(+1)),
                         ("low → high", lambda: self.sort(False)), ("high → low", lambda: self.sort(True)),
                         ("All / none", self.toggle_all)):
            h.addWidget(W.button(text, fn), 1)
        mv.setFixedHeight(30)
        self.lay.addWidget(mv)
        b = QWidget()
        h = W.hbox(b, spacing=8)
        h.addWidget(W.button("Use this order", self.use, primary=True), 1)
        h.addWidget(W.button("Cancel", self.reject), 1)
        b.setFixedHeight(32)
        self.lay.addWidget(b)
        self.show_rows()

    def show_rows(self, sel: int = -1) -> None:
        n = len(self.rows)
        D = pd.DataFrame({"Fit": list(self.ticked), "#": np.arange(1, n + 1),
                          "Spectrum": [self.names[k] for k in self.rows],
                          "T (K)": [self.T[k] for k in self.rows]})
        self.t.set_frame(D, editable=["Fit"])
        # ColumnWidth {40, 40, 'auto', 70}: the names take what is left
        from PySide6.QtWidgets import QHeaderView
        hh = self.t.horizontalHeader()
        for c, w in ((0, 40), (1, 40), (3, 70)):
            hh.setSectionResizeMode(c, QHeaderView.Fixed)
            self.t.setColumnWidth(c, w)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        if not getattr(self, "_wired", False):
            self.t.model_.edited.connect(self._edited)
            self._wired = True
        if sel >= 0:
            self.t.selectRow(sel)

    def _edited(self, *a) -> None:
        self.ticked = [bool(v) for v in self.t.df["Fit"]]

    def move(self, d: int) -> None:
        s = self.t.selected_rows()
        if not s:
            return
        i = s[0]
        j = i + d
        if not 0 <= j < len(self.rows):
            return
        self._edited()
        self.rows[i], self.rows[j] = self.rows[j], self.rows[i]
        self.ticked[i], self.ticked[j] = self.ticked[j], self.ticked[i]
        self.show_rows(j)

    def sort(self, descending: bool) -> None:
        self._edited()
        t = np.array([self.T[k] for k in self.rows])
        # sort(T, dir): NaN last either way, ties in their order
        o = np.argsort(-t if descending else t, kind="stable")
        self.rows = [self.rows[i] for i in o]
        self.ticked = [self.ticked[i] for i in o]
        self.show_rows()

    def toggle_all(self) -> None:
        self._edited()
        v = not all(self.ticked)
        self.ticked = [v] * len(self.rows)
        self.show_rows()

    def use(self) -> None:
        self._edited()
        if not any(self.ticked):
            QMessageBox.warning(self, "Nothing chosen", "Tick at least one spectrum.")
            return
        self.accept()

    def order(self) -> list[int]:
        self._edited()
        return [int(k) for k, f in zip(self.rows, self.ticked) if f]


class HabitsDialog(_Dialog):
    """What RamanSuite has learned: the values this window starts with."""

    def __init__(self, app):
        super().__init__(app, "What RamanSuite has learned", (660, 460))
        self.app = app
        # (Theme.quiet: "The values this window starts with, learned by watching which ones
        # you pick..." is not on the panel)
        self.t = W.Table(app.habits.report(), fit_rows=False)
        self.t.setProperty("empty", "Nothing yet. Change something and it will start counting.")
        self.lay.addWidget(self.t)
        self.learn = W.check("learn from what I do", app.habits.learning,
                             lambda: app.habits.set_learning(self.learn.isChecked()))
        self.lay.addWidget(self.learn)
        h = W.hbox()
        h.addWidget(W.button("Forget all of it", self.forget))
        h.addWidget(W.button("Copy", lambda: app.copy_text(self.t.text())))
        h.addStretch(1)
        self.lay.addLayout(h)
        self.buttons(cancel=False)

    def forget(self) -> None:
        self.app.habits.forget()
        self.t.set_frame(self.app.habits.report())
        self.app.show_status("Forgot every learned default.")


class PublishDialog(_Dialog):
    def __init__(self, app):
        super().__init__(app, "Publish", (420, 260))
        from ramansuite.report import find_browser, find_latex
        self.c = dict(
            pdf=W.check("PDF, exactly as previewed", True,
                        tip="" if find_browser() else "Needs Edge, Chrome or Chromium"),
            latexpdf=W.check("PDF typeset by LaTeX", False,
                             tip="" if find_latex() else "Needs pdflatex (MiKTeX, TeX Live)"),
            tex=W.check("LaTeX source, for a journal or Overleaf", True),
            html=W.check("Web page", False))
        for c in self.c.values():
            self.lay.addWidget(c)
        self.buttons("Publish")

    def formats(self) -> tuple:
        return tuple(k for k, c in self.c.items() if c.isChecked())


# =========================================================================================
#  Start: the title card and the project question
# =========================================================================================
from .start import Splash, StartDialog  # noqa: E402,F401  (StartDialog.m, Splash.m)


class QuickTour(QDialog):
    """A short guided walk through the window, stage by stage (QuickTour.m):
    a small card beside the window, one step at a time, what the stage on
    show is for and the one thing to do there. Next moves the window on to
    the next stage; Back, Close. This is where the explanations live; the
    panels themselves stay free of them."""

    # stage, title, text
    STEPS = [
        ("", "Welcome to RamanSuite",
         "Seven stages on the left take a folder of spectra to a written report. Each one writes into the "
         "project folder, so nothing is lost between them. Next walks through them."),
        ("data", "1  Data",
         "Scan a folder of spectra. The file names give the temperature (and anything else they say); what "
         "every file shares becomes the measurement conditions. Untick a spectrum to leave it out."),
        ("correct", "2  Correct",
         "Tick the corrections to apply (dark, wavenumber, filter, baseline, normalise, Bose) and pick one to "
         "set it up. Before / after shows what it did."),
        ("fit", "3  Fit",
         "Build a model: add peaks (or click on the plot), a background, then Fit spectrum or Fit all. "
         "Snapshots keep versions of the model; Final save hands the set to Peaks."),
        ("peaks", "4  Peaks",
         "Every peak followed across the series: position, width, height against temperature. Untick a "
         "point to leave it out of what follows."),
        ("physics", "5  Physics",
         "Fit how a peak changes with temperature (Klemens), integrate spectral weight, or take the fitted "
         "variables into your own analysis."),
        ("figures", "6  Figures",
         "Publication figures from any stage: style, labels, text on the figure, then Save figure: the "
         "image, its numbers and its settings together."),
        ("report", "7  Report",
         "A draft of the paper from what was done: edit it, then publish as PDF, LaTeX or a web page."),
        ("", "Saving and help",
         "The bar at the bottom: Save writes everything into the project; Auto save does it as each stage "
         "runs; a recovery backup is kept either way. Help (F1) explains each stage in full."),
    ]

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.k = 0
        self.setWindowTitle("Quick tour")
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setFixedSize(380, 230)
        c = theme.colors()
        H = theme.hex
        font = theme.font()
        self.setStyleSheet(
            f"QDialog {{ background: {H(c['Card'])}; }}"
            f"QLabel {{ color: {H(c['Text'])}; font-family: '{font}'; background: transparent; }}"
            f"QLabel#tourK {{ font-size: 11px; color: {H(c['Muted'])}; letter-spacing: 1px; }}"
            f"QLabel#tourT {{ font-size: 17px; font-weight: bold; }}"
            f"QLabel#tourX {{ font-size: 13px; }}"
            f"QPushButton {{ font-size: 12.5px; padding: 6px 14px; border-radius: 7px; min-height: 0;"
            f" border: 1px solid {H(c['Line'])}; background: {H(c['Card'])}; color: {H(c['Text'])}; }}"
            f"QPushButton#pr {{ background: {H(c['Accent'])}; border-color: {H(c['AccentDark'])}; color: white;"
            f" font-weight: 600; }}"
            f"QPushButton#gh {{ border-color: transparent; background: transparent; color: {H(c['Muted'])}; }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 12)
        v.setSpacing(0)
        self.kl = QLabel("")
        self.kl.setObjectName("tourK")
        v.addWidget(self.kl)
        v.addSpacing(4)
        self.tl = QLabel("")
        self.tl.setObjectName("tourT")
        v.addWidget(self.tl)
        v.addSpacing(8)
        self.xl = QLabel("")
        self.xl.setObjectName("tourX")
        self.xl.setWordWrap(True)
        self.xl.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        v.addWidget(self.xl, 1)
        self.dots = QLabel("")
        v.addSpacing(10)
        v.addWidget(self.dots)
        v.addSpacing(10)
        bar = QHBoxLayout()
        bar.setSpacing(8)
        close = QPushButton("Close")
        close.setObjectName("gh")
        close.setToolTip("End the tour. Help > Quick tour starts it again.")
        close.clicked.connect(self.close)
        bar.addWidget(close)
        bar.addStretch(1)
        self.back = QPushButton("Back")
        self.back.setToolTip("The step before")
        self.back.clicked.connect(lambda: self.show_step(self.k - 1))
        bar.addWidget(self.back)
        self.next = QPushButton("Next")
        self.next.setObjectName("pr")
        self.next.setToolTip("The next step; the stage it describes opens behind the tour")
        self.next.clicked.connect(self.go_next)
        bar.addWidget(self.next)
        v.addLayout(bar)

    def start(self) -> None:
        # in the middle of the window, where it is read first
        g = self.app.frameGeometry()
        self.move(g.center().x() - self.width() // 2, g.center().y() - self.height() // 2)
        self.show()
        self.show_step(0)

    def show_step(self, k: int) -> None:
        n = len(self.STEPS)
        self.k = max(0, min(n - 1, k))
        stage, title, text = self.STEPS[self.k]
        if stage:
            try:
                self.app.show_stage(stage)
            except Exception:  # noqa: BLE001
                pass
        self.kl.setText(f"{self.k + 1} OF {n}")
        self.tl.setText(title)
        self.xl.setText(text)
        c = theme.colors()
        self.dots.setText("".join(
            f'<span style="color:{theme.hex(c["Accent"] if i == self.k else c["Line"])}; font-size:11px">'
            "●</span>&nbsp;" for i in range(n)))
        self.back.setVisible(self.k > 0)
        self.next.setText("Done" if self.k >= n - 1 else "Next")
        self.raise_()

    def go_next(self) -> None:
        if self.k >= len(self.STEPS) - 1:
            self.close()
            return
        self.show_step(self.k + 1)

    def closeEvent(self, ev):  # noqa: N802 (Qt's name)
        prefs.set("TourSeen", True)
        super().closeEvent(ev)


def check_updates(app) -> None:
    """The latest release of the repository, against this version (Links.latest)."""
    from . import links
    if links.store_package():
        # the Store's copy: the Store updates it, nothing is downloaded here
        box = QMessageBox(QMessageBox.Information, "Check for updates",
                          "This copy of RamanSuite comes from the Microsoft Store, which keeps it "
                          "up to date.", parent=app)
        store = box.addButton("Open the Store's updates", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is store:
            import os
            os.startfile(links.STORE_UPDATES)
        return
    repo = links.repository()
    if not repo:
        QMessageBox.information(app, "Updates", "No repository is set for this copy of RamanSuite. "
                                "Settings > Repository says where its releases are.")
        return
    d = W.busy_dialog(app, "Asking GitHub...", "Check for updates")
    try:
        tag, page, asset = links.latest_release()
    except Exception as e:  # noqa: BLE001
        d.close()
        if getattr(e, "code", None) == 404:
            # a private repository, or one with no release yet, answers "not found"
            QMessageBox.information(app, "Check for updates",
                                    f"No release is published at {repo} yet, so there is nothing newer "
                                    f"than {links.version()}.")
        else:
            QMessageBox.warning(app, "Check for updates", f"Could not reach GitHub: {e}")
        return
    d.close()
    have = links.version()
    if not links.newer(tag, have):
        QMessageBox.information(app, "Up to date", f"RamanSuite {have} is the latest version.")
        return
    from .updates import offer_update
    offer_update(app, tag, page, asset, asked=True)


class AboutDialog(QDialog):
    """About RamanSuite (Commands.showAbout): what this is, who made it, the
    institute and the lab, on one white page, so the logos (white
    backgrounds) sit in it rather than on top of it."""

    def __init__(self, app):
        super().__init__(app)
        import platform
        from PySide6.QtGui import QMovie
        self.app = app
        self.setWindowTitle("About RamanSuite")
        self.setModal(True)
        self.setFixedSize(430, 345)
        th = theme.colors()
        ink, muted = ("#202020", "#6E6E6E") if theme.is_dark() else (theme.hex(th["Text"]),
                                                                      theme.hex(th["Muted"]))
        self.setObjectName("aboutPage")
        self.setStyleSheet(f"#aboutPage {{ background: #FFFFFF; }} #aboutPage QLabel {{ color: {ink}; }}")
        # who made it: resources/credits.json, read by the installer too
        try:
            cr = json.loads((RESOURCES / "credits.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cr = {}
        g = QGridLayout(self)
        g.setContentsMargins(20, 18, 20, 14)
        g.setVerticalSpacing(4)
        g.setHorizontalSpacing(16)
        g.setColumnMinimumWidth(0, 56)
        g.setColumnStretch(1, 1)
        im = QLabel()
        im.setPixmap(QPixmap(str(RESOURCES / "RamanSuite_48.png")))
        im.setAlignment(Qt.AlignCenter)
        im.setFixedWidth(56)
        g.addWidget(im, 0, 0, 2, 1)
        name = QLabel("RamanSuite")
        name.setStyleSheet("font-size: 20px; font-weight: bold;")
        g.addWidget(name, 0, 1)
        ver = QLabel(f"Version {app.session.version}")
        ver.setStyleSheet(f"color: {muted};")
        g.addWidget(ver, 1, 1)
        what = QLabel("Raman analysis tool")
        what.setAlignment(Qt.AlignLeft | Qt.AlignBottom)
        what.setFixedHeight(30)
        g.addWidget(what, 2, 0, 1, 2)
        # the names on one line, as the installer gives them; the lab under
        names = ", ".join(str(cr[k]) for k in ("Author", "Supervisor") if str(cr.get(k, "")).strip())
        who = "\n".join(t for t in (names, str(cr.get("Lab", "")).strip()) if t)
        lw = QLabel(who)
        lw.setWordWrap(True)
        g.addWidget(lw, 3, 0, 1, 2)
        # the institute and the lab: IIT Delhi's crest, and the Q² Lab logo playing
        logos = QWidget()
        lg = QHBoxLayout(logos)
        lg.setContentsMargins(0, 6, 0, 0)
        lg.setSpacing(18)
        box = QSize((430 - 40 - 18) // 2, 130 - 6)
        # drawn at the screen's own pixels (Windows scaling: 1.25 px a point
        # and more) and smoothly, QMovie's own scaling is nearest-pixel, jagged
        dpr = app.devicePixelRatioF() if app is not None else 1.0

        def fit(img):
            pm = QPixmap.fromImage(img).scaled(box * dpr, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            return pm

        crest = QLabel()
        crest.setAlignment(Qt.AlignCenter)
        p = RESOURCES / "logos" / "1_IITD.png"
        if p.is_file():
            crest.setPixmap(fit(QPixmap(str(p)).toImage()))
        lg.addWidget(crest, 1)
        lab = QLabel()
        lab.setAlignment(Qt.AlignCenter)
        p = RESOURCES / "Q2Lab_animated.gif"
        if p.is_file():
            self.movie = QMovie(str(p), parent=self)
            self.movie.setCacheMode(QMovie.CacheAll)
            self.movie.frameChanged.connect(lambda _n: lab.setPixmap(fit(self.movie.currentImage())))
            self.movie.start()
        lg.addWidget(lab, 1)
        logos.setFixedHeight(130)
        g.addWidget(logos, 4, 0, 1, 2)
        py = QLabel(f"Python {platform.python_version()}")
        py.setStyleSheet(f"color: {muted};")
        py.setToolTip(f"Installed at {Path(__file__).resolve().parent.parent}")
        g.addWidget(py, 5, 0, 1, 2)
        b = QHBoxLayout()
        b.setSpacing(8)
        b.addStretch(1)
        for text, fn in (("Help", self.help_then_close), ("Close", self.close)):
            btn = W.button(text, fn)
            btn.setFixedSize(90, 26)
            b.addWidget(btn)
        g.addLayout(b, 6, 0, 1, 2)
        g.setRowMinimumHeight(6, 34)
        g.setRowStretch(3, 1)

    def help_then_close(self) -> None:
        self.close()
        self.app.show_help()
