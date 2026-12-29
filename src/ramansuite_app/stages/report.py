"""Stage 7: write it up as a paper, edit it, publish it (ReportStage.m).

The document is a list of blocks. Write the draft makes one from the
analysis; each block is edited on the left, the page is previewed on the
right exactly as it will print, and double-clicking anything in the preview
selects it for editing. Publish writes a PDF as previewed, the LaTeX source
(and a PDF from it, if LaTeX is installed) and a web page.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtWidgets import (QApplication, QFileDialog, QGridLayout, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QPlainTextEdit, QSplitter, QWidget)

from ramansuite.report import STYLE_NAMES, STYLES, TYPES, Document, assets, draft, publish

from .. import widgets as W
from ..stage import Stage

_DBLCLICK_JS = ("document.addEventListener('dblclick', function(e){ var n = e.target;"
                " while (n && !(n.dataset && n.dataset.block)) n = n.parentElement;"
                " if (n) document.title = 'edit:' + n.dataset.block + ':' + Date.now(); });")


class ReportStage(Stage):
    key = "report"
    title = "Report"

    def build(self) -> None:
        """The Report workspace (ReportStage.build): Start / Edit / LaTeX /
        Publish as pills across the top; the tab on the left, the page itself
        on the right."""
        self.doc = Document()
        self.sel = -1
        self.last_pdf = ""
        self.tmp = Path(tempfile.mkdtemp(prefix="ramansuite_report_"))
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.refresh_preview)
        lay = W.vbox(self, spacing=6)
        self.tabs = W.PillTabs()
        self.tabs.bar.setFixedHeight(40)
        lay.addWidget(self.tabs.bar)
        self.ctrl("repTabs", self.tabs)
        left = W.Card("Report")
        lv = W.vbox(left.body, margins=(6, 6, 6, 6))
        lv.addWidget(self.tabs.pages)
        self.tabs.addTab(W.scroller(self._start()), "Start")
        self.tabs.addTab(self._edit(), "Edit")
        self.tabs.addTab(self._latex(), "LaTeX")
        self.tabs.addTab(self._publish(), "Publish")
        right = W.Card("Page preview")
        rv = W.vbox(right.body)
        try:
            from PySide6.QtWebEngineWidgets import QWebEngineView
            self.view = QWebEngineView()
            self.view.titleChanged.connect(self.on_preview_title)
            rv.addWidget(self.view)
        except Exception:  # noqa: BLE001 (no web engine: the page is opened in the browser)
            self.view = None
            rv.addWidget(W.label("The preview needs Qt WebEngine.", muted=True))
        sp = QSplitter(Qt.Horizontal)
        sp.setChildrenCollapsible(False)
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        self.first_sizes(sp, 440)
        lay.addWidget(sp, 1)
        self.load_folder()
        self.refresh_all()

    # ---- 1 Start ---------------------------------------------------------------------------
    def _start(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(8, 8, 8, 8)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnMinimumWidth(0, 92)
        g.setColumnStretch(1, 1)
        self.front = {}
        r = 0
        for f, name in (("Title", "repTitle"), ("Authors", "repAuthors"), ("Affiliation", "repAffil"),
                        ("Date", "repDate"), ("Keywords", "repKeywords")):
            g.addWidget(W.label(f), r, 0)
            e = self.ctrl(name, W.line_edit(fn=lambda f=f: self.set_meta(f)))
            if f == "Authors":
                e.setPlaceholderText("Name Surname, Name Surname")
            self.front[f] = e
            g.addWidget(e, r, 1)
            r += 1
        g.addWidget(W.label("Look"), r, 0)
        self.style = self.ctrl("repStyle", W.combo(list(STYLE_NAMES), data=list(STYLES),
                                                   fn=lambda: self.set_meta("Style")))
        g.addWidget(self.style, r, 1)
        r += 1
        g.addWidget(W.label("Columns"), r, 0)
        self.columns = self.ctrl("repColumns", W.combo(["two (journal)", "one"], data=[2, 1],
                                                       fn=lambda: self.set_meta("Columns")))
        g.addWidget(self.columns, r, 1)
        r += 1
        g.addWidget(W.label("Paper"), r, 0)
        self.paper = self.ctrl("repPaper", W.combo(["A4", "US Letter"], data=["A4", "Letter"],
                                                   fn=lambda: self.set_meta("Paper")))
        g.addWidget(self.paper, r, 1)
        r += 1
        g.addWidget(W.label("Abstract", bold=True), r, 0, 1, 2)
        r += 1
        self.abstract = self.ctrl("repAbstract", QPlainTextEdit())
        self.abstract.setFixedHeight(110)
        self.abstract.textChanged.connect(lambda: self.set_meta("Abstract"))
        g.addWidget(self.abstract, r, 0, 1, 2)
        r += 1
        h = W.label("Write the draft from the analysis", bold=True)
        h.setObjectName("sectionBlue")
        g.addWidget(h, r, 0, 1, 2)
        r += 1
        q = QGridLayout()
        q.setHorizontalSpacing(4)
        q.setVerticalSpacing(2)
        parts = [("spectra", "Spectra"), ("fit", "A fit + its equations"), ("peaks", "Peaks vs variable"),
                 ("physics", "Anharmonic fit"), ("tables", "Tables of numbers"), ("figures", "Exported figures")]
        for k, (key, text) in enumerate(parts):
            c = self.ctrl("repInc_" + key, W.check(text, True))
            # Theme.quiet: the explanation goes to the checkboxes' tooltip
            c.setToolTip("Figures, tables, equations and the numbers in the text come from your analysis. "
                         "Gaps only you can fill are marked [[like this]].")
            q.addWidget(c, k // 3, k % 3)
        g.addLayout(q, r, 0, 1, 2)
        r += 1
        self.cond_btn = self.ctrl("repCondBtn", W.button(
            "Measurement conditions...", self.show_conditions,
            tip="Sample, instrument, laser, grating, objective, acquisition, cryostat: the Experimental "
                "section is written from them"))
        b = W.button("Write the draft", self.write_draft, primary=True)
        q = W.hbox(spacing=6)
        q.addWidget(self.cond_btn, 1)
        q.addWidget(b, 1)
        g.addLayout(q, r, 0, 1, 2)
        r += 1
        self.start_note = W.label("", muted=True)
        self.start_note.setWordWrap(True)
        self.start_note.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        g.addWidget(self.start_note, r, 0, 1, 2)
        g.setRowStretch(r, 1)
        for i in range(9):
            g.setRowMinimumHeight(i, 24)
        return w

    # ---- 2 Edit ----------------------------------------------------------------------------
    def _edit(self) -> QWidget:
        w = QWidget()
        v = W.vbox(w, margins=(8, 8, 8, 8), spacing=6)
        self.outline = self.ctrl("repOutline", QListWidget())
        self.outline.setStyleSheet("font-family: Consolas;")
        self.outline.currentRowChanged.connect(self.on_select)
        v.addWidget(self.outline, 10)
        for row in ((("+ Section", lambda: self.add_block("heading")), ("+ Text", lambda: self.add_block("text")),
                     ("+ Equation", lambda: self.add_block("equation")),
                     ("+ Figure", lambda: self.add_block("figure"))),
                    (("+ Table", lambda: self.add_block("table")),
                     ("+ References", lambda: self.add_block("references")),
                     ("+ New page", lambda: self.add_block("pagebreak")),
                     ("+ Subsection", lambda: self.add_block("heading", 2))),
                    (("Move up", lambda: self.move(-1)), ("Move down", lambda: self.move(1)),
                     ("Duplicate", self.duplicate), ("Delete", self.remove))):
            h = W.hbox(spacing=4)
            for text, fn in row:
                b = W.button(text, fn)
                b.setFixedHeight(26)
                h.addWidget(b, 1)
            v.addLayout(h)
        card = W.Card("Selected block", undock=False)
        e = QGridLayout(card.body)
        e.setContentsMargins(6, 6, 6, 6)
        e.setHorizontalSpacing(6)
        e.setVerticalSpacing(5)
        e.setColumnMinimumWidth(0, 70)
        e.setColumnStretch(1, 1)
        self.rows = {}
        self.lab_level = W.label("Level")
        self.level = self.ctrl("repLevel", W.combo(["Section", "Subsection"], data=[1, 2],
                                                   fn=lambda: self.set_field("Level", self.level.currentData())))
        self.rows["level"] = (self.lab_level, self.level)
        self.text_label = W.label("Text")
        self.text_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.text = self.ctrl("repText", QPlainTextEdit())
        self.text.textChanged.connect(lambda: self.set_field("Text", self.text.toPlainText(), live=True))
        self.rows["text"] = (self.text_label, self.text)
        self.hint = W.label("", muted=True)
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("font-size: 10px;")
        self.rows["hint"] = (self.hint,)
        self.lab_caption = W.label("Caption")
        self.caption = self.ctrl("repCaption", W.line_edit(fn=lambda: self.set_field("Caption",
                                                                                     self.caption.text())))
        self.rows["caption"] = (self.lab_caption, self.caption)
        self.lab_image = W.label("Image")
        img = QWidget()
        ih = W.hbox(img, spacing=4)
        self.fig_btns = [W.button("Pick a saved figure...", self.pick_figure, primary=True,
                                  tip="The figures saved in this project (05 Figures), or any image"),
                         W.button("From the Figures stage", self.image_from_figures,
                                  tip="The figure set up in stage 6, at its export size")]
        for b in self.fig_btns:
            ih.addWidget(b, 1)
        # for a references block, in the same row: a BibTeX file read in
        self.bib_btn = self.ctrl("repBibBtn", W.button(
            "Load a .bib file...", self.load_bib,
            tip="Read the entries of a BibTeX file into this block; cite them in the text as \\cite{key}"))
        ih.addWidget(self.bib_btn, 1)
        self.rows["file"] = (self.lab_image, img)
        self.lab_width = W.label("Width")
        wd = QWidget()
        wh = W.hbox(wd, spacing=8)
        from PySide6.QtWidgets import QSlider
        self.width = self.ctrl("repWidth", QSlider(Qt.Horizontal))
        self.width.setRange(20, 100)
        self.width.setValue(100)
        self.width.valueChanged.connect(lambda v: self.set_field("Width", v / 100))
        self.span = self.ctrl("repSpan", W.check("across both columns", False,
                                                 lambda: self.set_field("Span", self.span.isChecked())))
        wh.addWidget(self.width, 1)
        wh.addWidget(self.span)
        self.rows["width"] = (self.lab_width, wd)
        self.table = self.ctrl("repTable", W.Table(min_rows=3, max_rows=10, fit_rows=False))
        self.table.verticalHeader().setVisible(True)
        self.table.model_.edited.connect(lambda *a: self.set_field("Table", self._table_cells()))
        self.rows["table"] = (self.table,)
        tb = QWidget()
        th = W.hbox(tb, spacing=4)
        for text, what in (("+ Row", "addRow"), ("+ Column", "addCol"), ("- Row", "delRow"),
                           ("- Column", "delCol"), ("Paste", "paste")):
            b = W.button(text, lambda what=what: self.table_edit(what))
            if what == "paste":
                b.setToolTip("Paste cells copied from Excel or Origin")
            th.addWidget(b, 1)
        self.rows["tablebtns"] = (tb,)
        self.nothing = W.label("No block selected", muted=True)
        self.rows["nothing"] = (self.nothing,)
        for r, key in enumerate(("level", "text", "hint", "caption", "file", "width", "table", "tablebtns",
                                 "nothing")):
            ws = self.rows[key]
            if len(ws) == 2:
                e.addWidget(ws[0], r, 0)
                e.addWidget(ws[1], r, 1)
            else:
                e.addWidget(ws[0], r, 0, 1, 2)
        self.edit_grid = e
        v.addWidget(card, 16)
        return w

    # ---- 3 LaTeX ---------------------------------------------------------------------------
    def _latex(self) -> QWidget:
        w = QWidget()
        v = W.vbox(w, margins=(8, 8, 8, 8), spacing=6)
        self.tex = self.ctrl("repTex", QPlainTextEdit())
        # Theme.quiet: the explanation is the editor's tooltip, not a line on the panel
        self.tex.setToolTip("The report as LaTeX. Edit anything: from then on Publish uses your version. "
                            "'Make again' throws your edits away and rebuilds it.")
        self.tex.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.tex.setStyleSheet("font-family: Consolas; font-size: 11px;")
        self.tex.textChanged.connect(self.on_tex)
        v.addWidget(self.tex, 1)
        h = W.hbox(spacing=4)
        h.addWidget(W.button("Make again from the document", self.remake_tex), 1)
        h.addWidget(W.button("Compile PDF", lambda: self.publish(["latexpdf"], quiet=True), primary=True), 1)
        h.addWidget(W.button("Copy all", lambda: self.app.copy_text(self.tex_source())), 1)
        v.addLayout(h)
        self.latex_note = self.ctrl("repLatexNote", W.label("", muted=True))
        self.latex_note.setWordWrap(True)
        self.latex_note.setFixedHeight(40)
        self.latex_note.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        v.addWidget(self.latex_note)
        return w

    # ---- 4 Publish -------------------------------------------------------------------------
    def _publish(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(8, 8, 8, 8)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnMinimumWidth(0, 92)
        g.setColumnStretch(1, 1)
        g.addWidget(W.label("File name"), 0, 0)
        self.rep_name = self.ctrl("repName", W.line_edit("RamanSuite report"))
        g.addWidget(self.rep_name, 0, 1)
        self.fmt = {}
        for r, (key, name, text, on) in enumerate((
                ("pdf", "repFmtPDF", "PDF, exactly as the preview", True),
                ("latexpdf", "repFmtLatexPDF", "PDF typeset by LaTeX (pdflatex)", False),
                ("tex", "repFmtTex", "LaTeX source and figures (for a journal or Overleaf)", True),
                ("html", "repFmtHTML", "Web page (HTML)", False)), start=1):
            self.fmt[key] = self.ctrl(name, W.check(text, on))
            g.addWidget(self.fmt[key], r, 0, 1, 2)
        self.folder_label = self.ctrl("repFolderLabel", W.label("", muted=True))
        g.addWidget(self.folder_label, 5, 0, 1, 2)
        b = W.button("Publish", lambda: self.publish(), primary=True)
        b.setFixedHeight(30)
        g.addWidget(b, 6, 0, 1, 2)
        h = W.hbox(spacing=4)
        h.addWidget(W.button("Open the PDF", self.open_report), 1)
        h.addWidget(W.button("Open the folder", lambda: self.app.reveal(self.folder())), 1)
        h.addWidget(W.button("Save a copy...", self.save_copy), 1)
        g.addLayout(h, 7, 0, 1, 2)
        self.status = self.ctrl("repStatus", W.label(""))
        self.status.setWordWrap(True)
        self.status.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        g.addWidget(self.status, 8, 0, 2, 2)
        g.setRowStretch(9, 1)
        for i in range(6):
            g.setRowMinimumHeight(i, 22)
        return w

    # =====================================================================================
    def on_show(self) -> None:
        """A project opened since the last visit has its own report."""
        if self.folder() != getattr(self, "folder_now", None):
            self.load_folder()
            self.refresh_all()
        self.refresh_conditions_note()
        self.latex_note.setText(self.latex_note_text())
        self.preview_timer.start(50)

    def on_session(self, what, value) -> None:
        if what in ("project", "restored"):
            self.load_folder()
            self.refresh_all()

    def folder(self) -> Path:
        return self.s.project.folder("report") if self.s.project is not None else self.tmp

    def load_folder(self) -> None:
        """The report of the project now open, or a new one."""
        f = self.folder()
        self.folder_now = f
        (f / "figures").mkdir(parents=True, exist_ok=True)
        assets(f)
        j = f / "report.json"
        self.doc = Document()
        if j.is_file():
            try:
                self.doc = Document.load(j)
            except Exception:  # noqa: BLE001
                pass
        from .. import prefs
        if not self.doc.Authors and prefs.get("reportAuthors"):
            self.doc.Authors = str(prefs.get("reportAuthors"))
            self.doc.Affiliation = str(prefs.get("reportAffiliation", "") or "")
        if self.s.project is not None and self.doc.Title == "Raman analysis":
            self.doc.Title = f"Raman spectroscopy of {self.s.project.name}"
        self.sel = -1
        self.folder_label.setText(f"Into: {f}")

    def changed(self) -> None:
        """Keep the report on disk as it is on screen."""
        try:
            self.doc.save(self.folder() / "report.json")
        except Exception:  # noqa: BLE001
            pass
        if self.doc.Authors:
            from .. import prefs
            prefs.set("reportAuthors", self.doc.Authors)
            prefs.set("reportAffiliation", self.doc.Affiliation)

    # ---- the draft ------------------------------------------------------------------------
    def write_draft(self, confirm: bool | None = None, require_conditions: bool = True) -> None:
        """Replace the report with a draft written from the analysis."""
        confirm = self.app.interactive if confirm is None else confirm
        miss = self.s.missing_conditions()
        if require_conditions and miss:
            if not confirm:
                raise ValueError("The measurement conditions the report needs are not filled in: "
                                 + ", ".join(miss) + ".")
            self.s.say("The report needs the measurement conditions first.")
            if not self.show_conditions(required=True):
                return
        if confirm and self.doc.Blocks:
            if QMessageBox.question(self, "Write the draft", "This replaces the report as it is now, with "
                                    "your edits. Write a new draft?",
                                    QMessageBox.Yes | QMessageBox.Cancel) != QMessageBox.Yes:
                return
        inc = [p for p in ("spectra", "fit", "peaks", "physics", "tables", "figures")
               if self.app.ctrl["repInc_" + p].isChecked()]
        old = self.doc
        dlg = None
        if confirm:
            dlg = W.busy_dialog(self, "Writing the draft and drawing its figures...", "Report")
        try:
            d = draft(self.s, self.folder(), include=inc, style=old.Style, authors=old.Authors,
                      affiliation=old.Affiliation)
        except Exception as e:  # noqa: BLE001
            if dlg is not None:
                dlg.close()
            self.alert(str(e), "Could not write the draft")
            return
        if dlg is not None:
            dlg.close()
        d.Columns, d.Paper = old.Columns, old.Paper
        self.doc = d
        self.sel = -1
        self.changed()
        self.refresh_all()
        n = len(d.Blocks)
        self.start_note.setText(f"Draft written: {n} blocks. Fill the highlighted gaps in 2 Edit, then "
                                "Publish.")
        self.s.say("Report draft written. Fill the highlighted gaps, then Publish.")

    def show_conditions(self, required: bool = False) -> bool:
        st = self.app.stages["data"]
        st.ensure_built()
        st.show_conditions(required=required)
        self.refresh_conditions_note()
        return not (required and self.s.missing_conditions())

    def refresh_conditions_note(self) -> None:
        miss = self.s.missing_conditions()
        b = self.cond_btn
        if not miss:
            b.setText("Measurement conditions")
            b.setStyleSheet("")
        else:
            b.setText(f"Measurement conditions ({len(miss)} to fill)")
            b.setStyleSheet("color: #BF5900;")

    # ---- blocks ----------------------------------------------------------------------------
    def add_block(self, type_: str, level: int = 1, pick: bool = True) -> None:
        texts = dict(heading="New section" if level == 1 else "New subsection",
                     text=r"Write here. Maths: $\omega_0$ = 350 cm$^{-1}$.",
                     equation=r"\omega(T) = \omega_0 - A\left[1 + 2n(\omega_0/2)\right]",
                     references="Author, Title, Journal Volume, Page (Year).")
        at = self.sel if self.sel >= 0 else len(self.doc.Blocks) - 1
        self.doc, k = self.doc.add(type_, at=at, text=texts.get(type_, ""), level=level)
        self.sel = k
        self.changed()
        self.refresh_outline()
        self.refresh_editor()
        self.preview_timer.start(50)
        self.tabs.setCurrentIndex(1)
        if type_ == "figure" and pick and self.app.interactive:
            self.pick_figure()

    def move(self, step: int) -> None:
        if self.sel < 0:
            return
        self.doc, self.sel = self.doc.move(self.sel, step)
        self.changed()
        self.refresh_outline()
        self.preview_timer.start(50)

    def duplicate(self) -> None:
        if self.sel < 0:
            return
        self.doc, self.sel = self.doc.duplicate(self.sel)
        self.changed()
        self.refresh_outline()
        self.preview_timer.start(50)

    def remove(self) -> None:
        if self.sel < 0:
            return
        k = self.sel
        self.doc = self.doc.remove(k)
        n = len(self.doc.Blocks)
        self.sel = min(k, n - 1) if n else -1
        self.changed()
        self.refresh_outline()
        self.refresh_editor()
        self.preview_timer.start(50)

    def on_select(self, row: int) -> None:
        if row < 0 or row >= len(self.doc.Blocks):
            return
        self.sel = row
        self.refresh_editor()
        self.preview_timer.start(50)

    def set_field(self, f: str, v, live: bool = False) -> None:
        if not (0 <= self.sel < len(self.doc.Blocks)) or getattr(self, "_filling", False):
            return
        self.doc.Blocks[self.sel][f] = v
        self.preview_timer.start(400)
        if live:
            return
        self.changed()
        item = self.outline.item(self.sel)
        if item is not None:
            item.setText(self.doc.outline()[self.sel])

    def set_meta(self, f: str) -> None:
        if getattr(self, "_filling", False):
            return
        if f == "Abstract":
            v = self.abstract.toPlainText()
        elif f == "Style":
            v = self.style.currentData()
        elif f == "Columns":
            v = float(self.columns.currentData())
        elif f == "Paper":
            v = self.paper.currentData()
        else:
            v = self.front[f].text()
        setattr(self.doc, f, v)
        self.changed()
        self.preview_timer.start(400)

    # ---- figures in the report ------------------------------------------------------------------
    def figures_root(self):
        return self.s.project.folder("figures", create=False) if self.s.project is not None else None

    def pick_figure(self) -> None:
        """Choose from the figures saved in this project, with a preview and the
        caption saved with each, or browse."""
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QDialog
        from ramansuite.figures import saved
        root = self.figures_root()
        T = saved(root) if root is not None else pd.DataFrame()
        d = QDialog(self.window())
        d.setWindowTitle("Figures in this project")
        d.resize(860, 520)
        g = QGridLayout(d)
        g.setColumnMinimumWidth(0, 320)
        g.setColumnStretch(1, 1)
        where = str(root) if root is not None else "No project open: browse for an image."
        g.addWidget(W.label(where, muted=True), 0, 0, 1, 2)
        lb = QListWidget()
        g.addWidget(lb, 1, 0)
        rw = QWidget()
        rv = W.vbox(rw)
        im = QLabel()
        im.setAlignment(Qt.AlignCenter)
        cap = W.label("")
        cap.setWordWrap(True)
        cap.setStyleSheet("font-style: italic;")
        src = W.label("", muted=True)
        src.setWordWrap(True)
        rv.addWidget(im, 1)
        rv.addWidget(cap)
        rv.addWidget(src)
        g.addWidget(rw, 1, 1)
        if T.empty:
            lb.addItem("(no figures saved yet)")
        else:
            for _, r in T.iterrows():
                lb.addItem(f"{r['Name']} · {r['Section']}")

        def show(i):
            if T.empty or i < 0:
                return
            r = T.iloc[i]
            pm = QPixmap(str(r["Image"]))
            im.setPixmap(pm.scaled(480, 360, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            cap.setText(str(r["Caption"]) or "(no caption saved)")
            src.setText(str(r["Image"]))

        def use():
            i = lb.currentRow()
            if T.empty or i < 0:
                return
            d.accept()
            self.use_image(Path(T.iloc[i]["Image"]), str(T.iloc[i]["Caption"]))

        def browse():
            d.reject()
            f, _ = QFileDialog.getOpenFileName(self, "Image for this figure", "", "Images (png, jpg) (*.png *.jpg *.jpeg)")
            if f:
                self.use_image(Path(f), "")
        lb.currentRowChanged.connect(show)
        lb.itemDoubleClicked.connect(lambda *_: use())
        h = W.hbox(spacing=6)
        h.addWidget(W.button("Use this figure", use, primary=True), 1)
        h.addWidget(W.button("Browse for another image...", browse), 1)
        h.addWidget(W.button("Cancel", d.reject), 1)
        g.addLayout(h, 2, 0, 1, 2)
        if not T.empty:
            lb.setCurrentRow(0)
        d.exec()

    def use_image(self, file: Path, caption: str = "") -> None:
        """FILE for the selected figure block (a new one if none is), copied
        beside the report so the report travels with its figures."""
        import re
        k = self.sel
        if not (0 <= k < len(self.doc.Blocks)) or self.doc.Blocks[k]["Type"] != "figure":
            self.doc, k = self.doc.add("figure", at=max(k, -1))
            self.sel = k
        dst = re.sub(r"[^\w-]", "_", file.stem) + file.suffix.lower()
        (self.folder() / "figures").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, self.folder() / "figures" / dst)
        src = str(file)
        if self.s.project is not None:
            try:
                src = str(file.resolve().relative_to(Path(self.s.project.root).resolve()))
            except ValueError:
                pass
        b = self.doc.Blocks[k]
        b["File"] = "figures/" + dst
        b["Source"] = src
        if not b.get("Caption") and caption:
            b["Caption"] = caption
        self.changed()
        self.refresh_outline()
        self.refresh_editor()
        self.preview_timer.start(50)
        self.s.say("Figure from %s", src)

    def add_saved_figure(self, image) -> None:
        """A saved figure as a new block at the end, with the caption saved beside it."""
        from ramansuite.figures import saved
        image = Path(image)
        if image.is_dir():
            imgs = sorted(image.glob("*.png")) or sorted(image.glob("*.jpg"))
            if not imgs:
                return
            image = imgs[0]
        cap = ""
        try:
            T = saved(image.parent.parent.parent)
            m = T[T["Image"].astype(str) == str(image)]
            if len(m):
                cap = str(m["Caption"].iloc[0])
        except Exception:  # noqa: BLE001
            pass
        self.doc, self.sel = self.doc.add("figure")
        self.use_image(image, cap)

    def image_from_figures(self) -> None:
        """The figure set up in stage 6, drawn at its export size."""
        import time
        fg = self.app.stages["figures"]
        fg.ensure_built()
        fig = fg.draw()
        if fig is None:
            return
        dst = f"figure_{time.strftime('%H%M%S')}.png"
        (self.folder() / "figures").mkdir(parents=True, exist_ok=True)
        fg.canvas.figure.savefig(self.folder() / "figures" / dst, dpi=300, facecolor="white")
        self.set_field("File", "figures/" + dst)
        b = self.doc.Blocks[self.sel] if 0 <= self.sel < len(self.doc.Blocks) else None
        if b is not None and not b.get("Caption"):
            t = ""
            for ax in fg.canvas.figure.axes:
                if ax.get_title():
                    t = ax.get_title()
                    break
            self.set_field("Caption", t + ("." if t else ""))
        self.refresh_editor()

    # ---- tables ------------------------------------------------------------------------------
    def _table_cells(self):
        return [[str(v) for v in r] for r in self.table.df.values.tolist()]

    def table_edit(self, what: str) -> None:
        C = self._table_cells() or [["", ""]]
        if what == "addRow":
            C.append([""] * len(C[0]))
        elif what == "addCol":
            C = [r + [""] for r in C]
        elif what == "delRow" and len(C) > 1:
            C.pop()
        elif what == "delCol" and len(C[0]) > 1:
            C = [r[:-1] for r in C]
        elif what == "paste":
            from PySide6.QtWidgets import QApplication
            s = QApplication.clipboard().text().rstrip("\n")
            if not s:
                return
            cells = [ln.rstrip("\r").split("\t") for ln in s.split("\n")]
            w = max(len(c) for c in cells)
            C = [c + [""] * (w - len(c)) for c in cells]
        self.set_field("Table", C)
        self.refresh_editor()

    # ---- LaTeX -------------------------------------------------------------------------------
    def on_tex(self) -> None:
        if getattr(self, "_filling", False):
            return
        self.doc.Tex = self.tex.toPlainText()
        self.changed()
        self.latex_note.setText("Edited by hand: Publish uses this version. " + self.latex_note_text())

    def remake_tex(self) -> None:
        self.doc.Tex = ""
        self.changed()
        self.refresh_tex()
        self.latex_note.setText("Made again from the document. " + self.latex_note_text())

    def tex_source(self) -> str:
        return self.doc.Tex if self.doc.Tex.strip() else self.doc.to_latex()

    @staticmethod
    def latex_note_text() -> str:
        from ramansuite.report import find_latex
        return ("pdflatex found" if find_latex() else
                "No LaTeX installed: publish the LaTeX source and compile it on Overleaf, or install "
                "MiKTeX / TeX Live.")

    # ---- publishing ----------------------------------------------------------------------------
    def publish(self, formats=None, quiet: bool = False):
        """Write the formats ticked in 4 Publish (or FORMATS)."""
        if formats is None:
            formats = [k for k, c in self.fmt.items() if c.isChecked()]
        if not formats:
            self.alert("Tick at least one format.", "Nothing to publish")
            return [], []
        if not self.doc.Blocks:
            self.alert("The report is empty. Write the draft in 1 Start, or add blocks in 2 Edit.",
                       "Nothing to publish")
            return [], []
        name = self.rep_name.text()
        for ch in '\\/:*?"<>|':
            name = name.replace(ch, "_")
        name = name.strip() or "report"
        try:
            files, log = publish(self.doc, self.folder(), formats=formats, name=name)
        except Exception as e:  # noqa: BLE001
            self.alert(str(e), "Could not publish")
            return [], []
        pdfs = [f for f in files if str(f).endswith(".pdf")]
        if pdfs:
            self.last_pdf = str(pdfs[-1])
        names = ", ".join(Path(f).name for f in files)
        msg = "Written: " + names + ("\n\n" + "\n".join(log) if log else "")
        self.status.setText(msg)
        if "latexpdf" in formats:
            self.latex_note.setText(msg)
        if files:
            self.s.wrote(self.folder(), "Report published: %s", names)
        if log and not quiet:
            self.alert("\n".join(log), "Some of it was not written")
        return files, log

    def open_report(self) -> None:
        f = Path(self.last_pdf) if self.last_pdf else None
        if f is None or not f.is_file():
            pdfs = sorted(self.folder().glob("*.pdf"), key=lambda p: p.stat().st_mtime)
            if not pdfs:
                self.alert("No PDF yet. Press Publish.", "Nothing to open")
                return
            f = pdfs[-1]
        self.app.reveal(f)

    def save_copy(self) -> None:
        f = Path(self.last_pdf) if self.last_pdf else None
        if f is None or not f.is_file():
            self.alert("No PDF yet. Press Publish.", "Nothing to save")
            return
        t, _ = QFileDialog.getSaveFileName(self, "Save a copy of the report", str(f), "PDF (*.pdf)")
        if t:
            shutil.copyfile(f, t)
            self.s.wrote(Path(t).parent, "Report copied to %s", t)

    # ---- keeping the screen in step ----------------------------------------------------------------
    def refresh_all(self) -> None:
        if not self.built:
            return
        d = self.doc
        self._filling = True
        for f, e in self.front.items():
            e.setText(str(getattr(d, f) or ""))
        self.abstract.setPlainText(d.Abstract)
        W.set_combo(self.style, d.Style)
        W.set_combo(self.columns, int(d.Columns))
        W.set_combo(self.paper, d.Paper)
        self._filling = False
        self.refresh_outline()
        self.refresh_editor()
        self.refresh_tex()
        self.latex_note.setText(self.latex_note_text())
        self.preview_timer.start(50)

    def refresh_outline(self) -> None:
        lb = self.outline
        lb.blockSignals(True)
        lb.clear()
        if not self.doc.Blocks:
            lb.addItem("(empty: write the draft in 1 Start, or add blocks)")
        else:
            for line in self.doc.outline():
                lb.addItem(QListWidgetItem(line))
            if 0 <= self.sel < lb.count():
                lb.setCurrentRow(self.sel)
        lb.blockSignals(False)

    def load_bib(self, file: str = "") -> int:
        """A BibTeX file's entries, added to the selected references block
        (kept in the report: no file to lose) (loadBib)."""
        import re
        b = self.doc.Blocks[self.sel] if 0 <= self.sel < len(self.doc.Blocks) else None
        if b is None or b["Type"] != "references":
            return 0
        if not file:
            from PySide6.QtWidgets import QFileDialog
            file, _ = QFileDialog.getOpenFileName(self, "BibTeX file", "", "BibTeX (*.bib)")
            if not file:
                return 0
        txt = Path(file).read_text(encoding="utf-8", errors="replace")
        old = str(b.get("Text", "")).strip()
        if old == "Author, Title, Journal Volume, Page (Year).":
            old = ""
        new = (old + "\n\n" + txt.strip()).strip()
        self.set_field("Text", new)
        self.text.blockSignals(True)
        self.text.setPlainText(new)
        self.text.blockSignals(False)
        n = len(re.findall(r"@\w+\s*\{", txt))
        self.s.say("%d reference(s) read from %s. Cite them in the text as \\cite{key}.", n, Path(file).name)
        return n

    def refresh_editor(self) -> None:
        """Show the rows the selected block's type uses (refreshEditor)."""
        b = self.doc.Blocks[self.sel] if 0 <= self.sel < len(self.doc.Blocks) else None
        t = b["Type"] if b else "none"
        show = dict(heading="level text", text="text hint", equation="text hint",
                    figure="hint caption file width", table="hint caption width table tablebtns",
                    references="text hint file", pagebreak="nothing", none="nothing")
        on = set(show.get(t, "nothing").split())
        for key, ws in self.rows.items():
            for x in ws:
                x.setVisible(key in on)
        # RowHeight {24, '1x', 40, 24, 26, 24, '1x', 26, 24}: the text and the
        # table take the height; without them the rows sit at the top
        e = self.edit_grid
        e.setRowStretch(1, 1 if "text" in on else 0)
        e.setRowStretch(6, 1 if "table" in on else 0)
        e.setRowStretch(9, 0 if on & {"text", "table"} else 1)
        # the file row is the figure's image, or a references block's BibTeX
        for fb in self.fig_btns:
            fb.setVisible(t == "figure")
        self.bib_btn.setVisible(t == "references")
        self.lab_image.setText("BibTeX" if t == "references" else "Image")
        self.nothing.setText("A new page starts here." if t == "pagebreak" else "No block selected")
        if b is None:
            return
        self._filling = True
        self.text.setPlainText(b.get("Text", ""))
        self.text_label.setText("Text")
        tip, hint = "", ""
        if t == "heading":
            W.set_combo(self.level, min(max(int(b.get("Level", 1)), 1), 2))
            self.text_label.setText("Title")
        elif t == "text":
            tip = (r"Maths in LaTeX: $\omega_0$ in the line, $$...$$ on its own. **bold**, *italic*, "
                   r"\textbf{}, \emph{}. A blank line starts a new paragraph. [[ ]] marks a gap to fill.")
        elif t == "equation":
            self.text_label.setText("LaTeX")
            tip = r"One displayed equation, numbered, e.g. \Gamma(T) = \Gamma_0 + A[1 + 2n(\omega_0/2)]"
        elif t == "references":
            self.text_label.setText("One per line")
            tip = "Numbered [1], [2]... in this order. Cite them in the text as [1]."
        elif t == "table":
            tip = r"The first row is the header. Cells take maths: $\omega_0$ (cm$^{-1}$)."
            self.table.setToolTip(tip)
        elif t == "figure":
            f = b.get("File", "")
            hint = "No image yet" if not f else "Image: " + f + (
                f"   (from {b['Source']})" if b.get("Source") else "")
        self.hint.setText(hint)
        self.text.setToolTip(tip)
        self.caption.setText(b.get("Caption", ""))
        self.width.setValue(round(100 * min(max(float(b.get("Width", 1) or 1), 0.2), 1)))
        self.span.setChecked(bool(b.get("Span", False)))
        if t == "table":
            C = b.get("Table") or [["", ""]]
            nc = max(len(r) for r in C)
            cols = [chr(65 + i) for i in range(nc)]
            self.table.set_frame(pd.DataFrame([list(r) + [""] * (nc - len(r)) for r in C], columns=cols),
                                 editable=cols)
            self.table.model_.row_names = ["Header"] + [str(i) for i in range(1, len(C))]
        self._filling = False

    def refresh_tex(self) -> None:
        self._filling = True
        self.tex.setPlainText(self.tex_source())
        self._filling = False

    #, preview --------------------------------------------------------------------------
    def page_file(self) -> Path:
        f = self.folder()
        assets(f)
        html = self.doc.to_html(selected=self.doc.Blocks[self.sel]["Id"]
                                if 0 <= self.sel < len(self.doc.Blocks) else "")
        html = html.replace("</body>", f"<script>{_DBLCLICK_JS}</script></body>")
        p = f / "preview.html"
        p.write_text(html, encoding="utf-8")
        return p

    def refresh_preview(self) -> None:
        if not self.built or self.view is None or not self.isVisible():
            return
        try:
            p = self.page_file()
        except Exception as e:  # noqa: BLE001
            self.s.say("Preview failed: %s", e)
            return
        self.view.setZoomFactor(max(0.4, min(1.0, (self.view.width() - 24) / 840)))
        self.view.load(QUrl.fromLocalFile(str(p)))

    def on_preview_title(self, t: str) -> None:
        """Double-click on the page: that block in the editor."""
        if not t.startswith("edit:"):
            return
        bid = t.split(":")[1]
        if bid == "front":
            self.tabs.setCurrentIndex(0)
            return
        k = self.doc.find(bid)
        if k is not None:
            self.tabs.setCurrentIndex(1)
            self.outline.setCurrentRow(k)

    def open_in_browser(self) -> None:
        self.app.reveal(self.page_file())

    def save_doc(self) -> None:
        self.changed()

    def on_close(self) -> None:
        if getattr(self, "tmp", None):           # (none if the stage was never built)
            shutil.rmtree(self.tmp, ignore_errors=True)
        W.release_web_view(getattr(self, "view", None))
        if hasattr(self, "preview_timer"):
            self.preview_timer.stop()
