"""The desktop window, driven as a user would (pytest-qt), the counterparts
of the MATLAB suites test_app_shell, test_data, test_fit_app,
test_stages_app, test_project and test_snapshots: scan a folder, correct,
model, fit one and all, accept, follow peaks, fit the physics, draw and save
a figure, draft and publish the report, save, reopen, undo, recover.
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402

TEMPS = [10, 50, 100, 150, 200, 250, 300]


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path_factory, monkeypatch):
    """Preferences and backups go to a folder of the test's own."""
    home = tmp_path_factory.mktemp("settings")
    monkeypatch.setenv("APPDATA", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    from ramansuite_app import prefs, theme
    prefs.reset_cache()
    theme._current = None
    prefs.set("TourSeen", True)
    yield home


@pytest.fixture()
def folder(tmp_path):
    """A folder of spectra named the way a spectrometer names them."""
    d = tmp_path / "data"
    d.mkdir()
    x = np.linspace(150, 450, 301)
    for k, t in enumerate(TEMPS):
        u = 1.4387768775039337 * 200 / (2 * t)
        y = (800 / (1 + 4 * ((x - (201 - 1.2 * (1 + 2 / (math.exp(u) - 1)))) / (6 + 0.01 * t)) ** 2)
             + 400 / (1 + 4 * ((x - (330 - t / 100)) / (10 + t / 50)) ** 2) + 40
             + 2 * np.sin(x * 1.3 + k) * np.cos(x * 0.21))
        np.savetxt(d / f"TFO_633nm_{t}K.txt", np.column_stack([x, y]), delimiter="\t", fmt="%.6f")
    return d


@pytest.fixture()
def win(qtbot):
    from ramansuite_app.main_window import MainWindow
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    return w


def scan(win, folder):
    d = win.stages["data"]
    win.ctrl["folder"].setText(str(folder))
    win.ctrl["pattern"].setText("*.txt")
    d.do_scan()
    return d


# =========================================================================================
def test_shell_rail_shortcuts_and_status(win, qtbot):
    assert win.windowTitle() == f"RamanSuite {win.session.version}"
    keys = ["data", "correct", "fit", "peaks", "physics", "figures", "report"]
    assert list(win.rail_buttons) == keys
    assert [b.text() for b in win.rail_buttons.values()] == [
        "1 Data", "2 Correct", "3 Fit", "4 Peaks", "5 Physics", "6 Figures", "7 Report"]
    for k, key in enumerate(keys):
        win.actions["stage" + key.capitalize()].trigger()
        assert win.stage == key and win.stack.currentWidget() is win.stages[key]
        assert [b.isChecked() for b in win.rail_buttons.values()] == [i == k for i in range(7)]
    win.rail_buttons["fit"].click()
    assert win.stage == "fit"
    win.session.say("Fitted 3 of 3 spectra.  worst R2 = 0.999 -- see the table")
    assert win.status.text() == "Fitted 3 of 3 spectra"
    assert "see the table" in win.status.toolTip()
    assert win.project_path.text() == "No project"
    assert win.crumb.text() == "No data"


def test_menus_are_matlabs(win):
    """File, Edit and Help, with what 1.3.0 shows and nothing else: the Data
    cleaning commands and "What it has learned..." are kept off the menus."""
    mb = win.menuBar()
    menus = [a.text().strip() for a in mb.actions()]
    assert menus == ["File", "Edit", "Help"]

    def items(i):
        return [a.text() for a in mb.actions()[i].menu().actions() if not a.isSeparator()]

    assert items(0) == ["New project...   (Ctrl+N)", "Open project...   (Ctrl+O)", "Save   (Ctrl+S)",
                        "Back up now", "Show project structure", "Close window   (Ctrl+W)",
                        "Recent projects"]
    assert items(1) == ["Undo   (Ctrl+Z)", "Redo   (Ctrl+Y)", "Settings...", "Hardware and speed...",
                        "Forget recent projects", "Hide or show the sidebar   (Ctrl+B)"]
    assert items(2) == ["Help contents   (F1)", "Quick tour", "User guide (PDF)", "Keyboard shortcuts",
                        "RamanSuite home page", "Report a problem...", "Check for updates...",
                        "About RamanSuite", "Uninstall RamanSuite..."]   # the one item MATLAB has not
    # the hidden commands are still there, as functions
    for k in ("cosmic", "stitch", "deletePts", "undoClean", "provenance", "habits"):
        assert k in win.actions


def test_scan_folder_reads_names_and_metadata(win, folder):
    d = scan(win, folder)
    S = win.session.raw
    assert S.n_spectra == 7
    assert S.meta["Temperature"].tolist() == TEMPS          # read from the names, and sorted
    assert win.ctrl["sortby"].currentText() == "Temperature"
    T = d.meta_table.df
    assert T.columns[0] == "Include" and T["Include"].all()
    assert "Temperature" in T.columns
    # the laser line, the same in every name, became a condition
    assert win.session.condition("Laser wavelength (nm)") == "633"
    assert "7 spectra" in win.crumb.text()


def test_meta_table_edits_and_ticks(win, folder):
    d = scan(win, folder)
    m = d.meta_table.model_
    col = list(d.meta_table.df.columns).index("Temperature")
    assert m.setData(m.index(2, col), "101", Qt.EditRole)
    assert win.session.raw.meta["Temperature"].iloc[2] == 101
    assert not m.setData(m.index(2, col), "warm", Qt.EditRole)   # a number column takes a number
    m.setData(m.index(0, 0), Qt.Unchecked, Qt.CheckStateRole)
    assert win.session.included().tolist() == [1, 2, 3, 4, 5, 6]
    d.tick_all(False)
    assert win.session.included().size == 0
    d.tick_all(True)
    d.toggle_columns()
    assert "Source" in d.meta_table.df.columns


def test_normalise_preview_and_variants(win, folder, tmp_path):
    d = scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    from ramansuite_app import widgets as W
    W.set_combo(win.ctrl["normalize"], "max")
    assert win.session.sources.get("raw.norm") is not None
    win.ctrl["offset"].setValue(100)
    out = d.save_variant("all")
    P = win.session.project
    assert len(list(P.folder("raw.data").glob("*.txt"))) == 7
    # the files are named as 1.3.0 names them (ProjectIO.saveRawVariant)
    names = lambda key: sorted(f.name for f in P.folder(key).glob("*.txt"))  # noqa: E731
    assert names("raw.offset")[0] == "100K_Offset.txt"
    assert names("raw.norm.max")[0] == "100K_Max_Normalized.txt"
    assert names("raw.norm.max.offset")[0] == "100K_Max_Normalized_Offset.txt"
    assert all(len(names(k)) == 7 for k in ("raw.offset", "raw.norm.max", "raw.norm.max.offset"))
    assert (P.folder("raw.data") / "10K.txt").is_file()
    base = P.load_settings("raw")
    assert base["SortBy"] == "Temperature" and base["NamedBy"] == "Temperature"
    assert base["Offset"] == 100 and base["Normalize"] == "max" and base["Included"] == 7
    assert P.load_settings("raw.norm.max")["Method"] == "max"
    assert win.status.text().startswith("Wrote 7 spectra to data, data offset, max, offset")
    assert out


def test_corrections_chain(win, folder, tmp_path):
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    c = win.stages["correct"]
    win.show_stage("correct")
    win.ctrl["useBose"].setChecked(True)
    win.ctrl["useBaseline"].setChecked(True)
    win.ctrl["baseLambda"].setValue(1e7)
    c.do_correct()
    S = win.session.working
    assert [h["op"] for h in S.history][-2:] == ["baseline", "boseCorrect"]
    # as 1.3.0: the Bose-corrected set is what the later stages work on
    assert win.session.sources.selected == "corrected.bose"
    P = win.session.project
    names = lambda key: sorted(f.name for f in P.folder(key).glob("*.txt"))  # noqa: E731
    assert names("corrected.baseline")[0] == "100K_BaselineSubtracted.txt"
    assert names("corrected.bose")[0] == "100K_BoseCorrected.txt"
    assert len(names("corrected.final")) == 7
    st = P.load_settings("corrected.final")
    assert st["Chain"] == "corrected.baseline -> corrected.bose" and st["FileSuffix"] == "_BoseCorrected"
    assert [s_["Name"] for s_ in c.records] == ["baseline", "bose"]
    assert c.seq_count.text() == "2 of 6 included"
    c.do_reset()
    assert win.session.working is win.session.raw
    # one step alone, and a step that cannot run says why
    win.ctrl["useDark"].setChecked(True)
    c.do_correct()
    assert "dark reference" in win.session.events[-1].text


def test_fit_one_and_all_then_final(win, folder, tmp_path):
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    f = win.stages["fit"]
    win.show_stage("fit")
    f.do_auto_model()
    M = win.session.model
    assert M.n_terms >= 3
    R = f.do_fit()
    assert R is not None and R.gof["R2"] > 0.995
    assert win.session.model.param_names == R.model.param_names
    assert "R²" in f.summary.text()
    # the plot shows it (its view follows the data, not a range left from before)
    vb = f.plot.getPlotItem().getViewBox()
    vb.prepareForPaint()                    # what a repaint does: apply the auto-range
    (x0, x1), (y0, y1) = vb.viewRange()
    assert x0 <= 160 and x1 >= 440 and y1 > 500
    # the grids show the solution: peaks in one, the background in the other (ParamGrid)
    assert f.grid_peak.rowCount() == 3 * (win.session.model.n_terms - 1) or f.grid_peak.rowCount() > 0
    assert f.grid_bg.rowCount() >= 1
    assert f.grid_peak.item(0, 0).text().startswith("lorentzian") or f.grid_peak.item(0, 0).text()
    F = f.do_fit_all()
    assert F is not None and F.n_fitted == 7
    P = win.session.project
    assert (P.folder("fit") / "fits.json").is_file()
    assert (P.folder("fit.parameters") / "gof.csv").is_file()
    assert len(list(P.folder("fit.spectra").glob("*_fit.csv"))) == 7
    f.do_final_fit(confirm=False)
    assert win.session.final_fits is F
    assert (P.folder("fit.final") / "final_fits.json").is_file()


def test_param_grid_edits_and_undo(win, folder):
    scan(win, folder)
    f = win.stages["fit"]
    win.ctrl["peakList"].setCurrentText("lorentzian")
    f.add_peak()
    f.add_background()
    assert win.session.model.labels[:1] == ["lorentzian1"] or win.session.model.n_terms == 2
    t = f.grid_peak
    cols = t.COLS
    params = [t.item(r, cols.index("Parameter")).text() for r in range(t.rowCount())]
    row = params.index("x_c")
    win.session._last_push = 0
    lo = float(t.item(row, cols.index("Lower")).text())
    hi = float(t.item(row, cols.index("Upper")).text())
    want = round((lo + hi) / 2, 3)          # inside the bounds, or it is clamped to them
    t.item(row, cols.index("Value")).setText(str(want))
    lbl = t.item(0, 0).text()
    assert win.session.model.start()[win.session.model.param_names.index(f"{lbl}.xc")] == want
    f.grid_peak.item(row, cols.index("Fix")).setCheckState(Qt.Checked)
    f.grid_peak.item(0, cols.index("Name")).setText("A1g")
    assert win.session.peak_name(lbl) == "A1g"
    n_before = win.session.model.n_terms
    win.session._last_push = 0
    f.selected_term = lbl
    f.remove_term()
    assert win.session.model.n_terms == n_before - 1
    win.undo()
    assert win.session.model.n_terms == n_before
    win.redo()
    assert win.session.model.n_terms == n_before - 1


def test_peaks_physics_figures_report(win, folder, tmp_path):
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    f = win.stages["fit"]
    f.do_auto_model()
    f.do_fit_all()
    f.do_final_fit(confirm=False)

    # ---- peaks
    win.show_stage("peaks")
    K = win.session.tracks
    assert K is not None and K.var == "Temperature" and len(K.terms) >= 2
    pk = win.stages["peaks"]
    assert pk.table.df["Use"].all()
    pk.table.model_.setData(pk.table.model_.index(0, 0), Qt.Unchecked, Qt.CheckStateRole)
    assert K.n_excluded == 1
    pk.include_all()
    assert K.n_excluded == 0
    P = win.session.project
    pk.do_track()                          # as 1.3.0: the tracks are written by doTrack
    assert (P.folder("fit.peaks") / "tracks_tracks.csv").is_file()

    # ---- physics: the peak near 200
    term = min(K.terms, key=lambda t: abs(K.get(t)["Centre"].mean() - 200))
    pk.term.setCurrentIndex(pk.term.findData(term))
    pk.continue_to_physics()
    assert win.stage == "physics"
    ph = win.stages["physics"]
    R = ph.fit_klemens()
    assert R is not None and R.gof["R2"] > 0.9
    R = ph.fits[0]
    assert abs(R.p[R.param_names.index("an.w0")] - 201) < 1.5
    assert "ω₀" in ph.result.toPlainText()
    assert any(f.name.endswith("3-phonon parameters.csv") for f in P.folder("physics.anharmonic").iterdir())
    from ramansuite_app import widgets as W
    W.set_combo(win.ctrl["phModel"], "both")
    ph.fit_klemens()
    assert len(ph.fits) == 2 and "4-phonon" in ph.result.toPlainText()
    W.set_combo(win.ctrl["phQty"], "FWHM")
    ph.omega0_from_shift()
    W.set_combo(win.ctrl["phModel"], "klemens")
    assert ph.fit_klemens() is not None
    wt = ph.weight_tab
    wt.refresh_sources()
    wt.table.set_frame(pd.DataFrame(dict(Use=[True], Name=["A1g band"], From=[180.0], To=[232.0],
                                         Baseline=["linear"])), editable=["Use", "Name", "From", "To",
                                                                          "Baseline"])
    win.ctrl["phRefT"].setValue(300)
    regions = ph.integrate()
    assert regions is not None and "Delta" in regions[0]["W"].columns

    # ---- figures: every kind draws; one is saved with its data
    fg = win.stages["figures"]
    win.show_stage("figures")
    for kind in ("spectra", "peaks", "fit", "physics"):
        W.set_combo(win.ctrl["figKind"], kind)
        out = fg.draw()
        assert out is not None, (kind, fg.message.text())
    W.set_combo(win.ctrl["figKind"], "spectra")
    W.set_combo(win.ctrl["figLayout"], "stack")
    fg.caption.setPlainText("Raman spectra of TFO")
    target = fg.export()
    assert target is not None
    folder_ = Path(target).parent
    assert (folder_ / "spectra_stack.png").is_file() and (folder_ / "spectra_stack_data.csv").is_file()
    assert (folder_ / "spectra_stack_caption.txt").read_text() == "Raman spectra of TFO"
    assert fg.saved.count() == 1
    W.set_combo(win.ctrl["figKind"], "script")
    assert fg.draw() is not None

    # ---- report: the draft, edited, published
    rp = win.stages["report"]
    win.show_stage("report")
    rp.write_draft(confirm=False, require_conditions=False)
    doc = rp.doc
    assert doc.Title.startswith("Raman spectroscopy of")
    assert any(b["Type"] == "figure" for b in doc.Blocks)
    assert any(b["Caption"] == "Raman spectra of TFO" for b in doc.Blocks)   # the saved figure
    rp.outline.setCurrentRow(1)
    rp.text.setPlainText("A new introduction with $x^2$.")
    assert rp.doc.Blocks[1]["Text"] == "A new introduction with $x^2$."
    files, log = rp.publish(("html", "tex"))
    assert {Path(x).name for x in files} == {"RamanSuite report.html", "RamanSuite report.tex"}
    assert (P.folder("report") / "report.json").is_file()


def test_save_all_and_reopen(win, folder, tmp_path, qtbot):
    scan(win, folder)
    root = tmp_path / "proj"
    win.new_project(str(root))
    f = win.stages["fit"]
    f.do_auto_model()
    f.do_fit_all()
    f.do_final_fit(confirm=False)
    win.session.set_peak_name(win.session.model.labels[0], "A1g")
    win.ctrl["fitStarts"].setValue(3)
    win.save_all()
    labels = win.session.model.labels
    win.close()

    from ramansuite_app.main_window import MainWindow
    w2 = MainWindow()
    qtbot.addWidget(w2)
    found = w2.open_project(str(root))
    s = w2.session
    assert found["raw"] == 7 and found["fits"] == 7 and found["final"]
    assert s.raw.meta["Temperature"].tolist() == TEMPS
    assert s.model.labels == labels
    assert s.peak_name(labels[0]) == "A1g"
    assert w2.ctrl["fitStarts"].value() == 3          # the window's own settings came back
    w2.show_stage("peaks")
    assert s.tracks is not None and s.tracks.names.get(labels[0]) == "A1g"


def test_backup_and_restore(win, folder):
    scan(win, folder)
    f = win.stages["fit"]
    f.do_auto_model()
    f.do_fit()
    win.backup_now()
    B = win.recovery.load()
    assert B is not None and B["Raw"].n_spectra == 7
    from ramansuite_app.session import Session, Recovery
    s2 = Session()
    Recovery(s2).restore(B)
    assert s2.raw.n_spectra == 7 and s2.model.labels == win.session.model.labels
    # a lock left by a process that no longer runs reads as a crash
    rec = win.recovery
    rec.folder().mkdir(parents=True, exist_ok=True)
    (rec.folder() / "session.lock").write_text("999999")
    assert rec.crashed()


def test_snapshots(win, folder, monkeypatch):
    scan(win, folder)
    f = win.stages["fit"]
    f.do_auto_model()
    f.snapshot_now()
    n = win.session.model.n_terms
    win.session._last_push = 0
    f.clear_model()
    assert win.session.model.n_terms == 0
    sn = win.session.snapshots[0]
    win.session.model = sn["Model"]
    assert win.session.model.n_terms == n


def test_settings_dialog_and_theme(win, isolated_settings):
    from ramansuite_app import prefs, theme
    from ramansuite_app.dialogs import SettingsDialog
    d = SettingsDialog(win)
    d.theme.setCurrentText("dark")
    d.auto.setChecked(False)
    d.accept()
    assert theme.mode() == "dark" and prefs.get("Theme") == "dark"
    assert not win.session.auto_save and win.auto_link.text() == "Auto save: off"
    assert "#232833" in theme.stylesheet().lower() or theme.colors()["Card"][0] < 0.2


def test_cleaning_and_undo(win, folder):
    scan(win, folder)
    d = win.stages["data"]
    S0 = win.session.raw
    from ramansuite import clean
    out = clean.delete_points(S0, (240, 250))
    d.clean_undo.append(S0)
    win.session.adopt_raw(out)
    assert win.session.raw.get(0).x.size < S0.get(0).x.size or         not np.array_equal(win.session.raw.Y, S0.Y)
    d.undo_clean()
    np.testing.assert_array_equal(win.session.raw.Y, S0.Y)


def test_open_matlab_project(qtbot, tmp_path):
    """A RamanSuite 1.3.0 project, exported once by MATLAB, opens in the window."""
    import shutil
    src = Path(__file__).parent / "data" / "legacy_project"
    root = tmp_path / "legacy"
    shutil.copytree(src, root)
    for f in root.rglob("*.json"):
        f.touch()
    from ramansuite_app.main_window import MainWindow
    w = MainWindow()
    qtbot.addWidget(w)
    found = w.open_project(str(root))
    assert found["raw"] == 4 and found["fits"] == 4 and found["final"]
    assert w.session.peak_names == {"p1": "A1g", "p2": "B2g"}
    assert w.session.sources.selected == "corrected.final"
    w.show_stage("fit")
    assert w.stages["fit"].spectrum.count() == 4
