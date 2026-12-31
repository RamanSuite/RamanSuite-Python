"""The rest of the window, the counterparts of the MATLAB suites test_app_shell,
test_data, test_fit_app, test_stages_app, test_snapshots, test_habits and
test_feedback: commands and keys, recent projects, the inspection windows,
dragging bounds and peaks, fitting a peak alone, the custom batch order, the
resolution, snapshots and the Fit tree, spectral weight over regions, your own
columns and models, the help, and the habits.
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeySequence  # noqa: E402

TEMPS = [10, 50, 100, 150, 200, 250, 300]


def lor(x, xc, A, w):
    return A / (1 + 4 * ((x - xc) / w) ** 2)


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path_factory, monkeypatch):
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
    d = tmp_path / "data"
    d.mkdir()
    x = np.linspace(150, 450, 301)
    for k, t in enumerate(TEMPS):
        u = 1.4387768775039337 * 200 / (2 * t)
        y = (lor(x, 201 - 1.2 * (1 + 2 / (math.exp(u) - 1)), 800, 6 + 0.01 * t)
             + lor(x, 330 - t / 100, 400, 10 + t / 50) + 40 + 2 * np.sin(x * 1.3 + k) * np.cos(x * 0.21))
        np.savetxt(d / f"TFO_633nm_{t}K.txt", np.column_stack([x, y]), delimiter="\t", fmt="%.6f")
    refs = tmp_path / "refs"
    refs.mkdir()
    xs = np.linspace(480, 560, 321)
    np.savetxt(refs / "si.txt", np.column_stack([xs, lor(xs, 521.9, 5000, 4) + 30]), delimiter="\t")
    np.savetxt(refs / "dark.txt", np.column_stack([x, 5 + 0.01 * x + 1e-5 * (x - 300) ** 2
                                                   + 0.2 * np.sin(x)]), delimiter="\t")
    np.savetxt(refs / "white.txt", np.column_stack([x, 2000 * np.exp(-((x - 320) / 260) ** 2)
                                                    + 3 * np.sin(x / 7)]), delimiter="\t")
    return d


@pytest.fixture()
def win(qtbot):
    from ramansuite_app.main_window import MainWindow
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    return w


def scan(win, folder):
    win.ctrl["folder"].setText(str(folder))
    win.ctrl["pattern"].setText("*.txt")
    win.stages["data"].do_scan()


def fitted(win, folder, tmp_path, final=True):
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    f = win.stages["fit"]
    f.do_auto_model()
    f.do_fit()
    f.do_fit_all()
    if final:
        f.do_final_fit(confirm=False)
    return f


def two_lorentzians(win):
    from ramansuite.fit import Model
    f = win.stages["fit"]
    M = Model().add("lorentzian", label="p1", p0=[199, 700, 8], lower=[185, 0, 1], upper=[215, 5000, 30])
    M = M.add("lorentzian", label="p2", p0=[329, 350, 12], lower=[315, 0, 1], upper=[345, 5000, 40])
    M = M.add("constant", label="bg", p0=[40])
    win.session._last_push = 0
    win.session.model = M
    return f


# =========================================================================================
#  The shell (test_app_shell)
# =========================================================================================
def test_commands_keys_and_dead_commands(win, folder):
    keys = [a.shortcut().toString() for a in win.actions.values() if not a.shortcut().isEmpty()]
    assert len(keys) == len(set(keys)), "no two commands share a shortcut"
    titles = [a.text().strip() for a in win.menuBar().actions()]
    assert titles == ["File", "Edit", "Help"]
    # dead until their input exists, and the key with them
    assert not win.actions["fit"].isEnabled() and not win.actions["structure"].isEnabled()
    assert win.actions["newProject"].isEnabled()
    scan(win, folder)
    assert not win.actions["fit"].isEnabled()          # a model is needed first
    win.ctrl["peakList"].setCurrentText("lorentzian")
    win.stages["fit"].add_peak()
    assert win.actions["fit"].isEnabled() and win.actions["fitAll"].isEnabled()
    assert win.actions["draw"].isEnabled()
    win.actions["stageFit"].trigger()
    assert win.stage == "fit"
    win.actions["stageFigures"].trigger()
    assert win.stage == "figures"
    # an F5 on a live command fits the spectrum on screen
    win.show_stage("fit")
    n = len(win.session.events)
    win.actions["fit"].trigger()
    assert win.session.fit_result is not None and len(win.session.events) > n


def test_recent_projects(win, tmp_path, isolated_settings):
    from ramansuite_app import prefs
    import tempfile
    win.new_project(str(Path(tempfile.gettempdir()) / "rs_scratch_test"))
    assert prefs.recent_projects() == []        # a scratch project is not remembered
    prefs.set("RememberScratch", True)          # (the test's own folders are scratch too)
    a, b = isolated_settings / "A", isolated_settings / "B"
    for f in (a, b):
        win.new_project(str(f))
    assert prefs.recent_projects() == [str(b.resolve()), str(a.resolve())]
    win.new_project(str(a))
    assert prefs.recent_projects() == [str(a.resolve()), str(b.resolve())]   # to the top, once
    import shutil
    shutil.rmtree(b)
    assert prefs.recent_projects() == [str(a.resolve())]                      # gone: dropped
    win._fill_recent()
    assert [x.text() for x in win.recent_menu.actions()] == [str(a.resolve())]


def test_settings_and_help_windows_open(win, qtbot):
    from ramansuite_app.dialogs import PerformanceDialog, SettingsDialog
    for D in (SettingsDialog, PerformanceDialog):
        d = D(win)
        qtbot.addWidget(d)
        d.show()
        assert d.isVisible()
        d.reject()
    h = win.show_help()
    qtbot.addWidget(h)
    assert h.current == "data"             # opens on the stage on screen
    assert h.go("fit") and h.title.text().strip() == "3  Fit"
    h.step(-1)
    assert h.current == "data"
    found = h.search("Klemens")
    assert "physics" in found
    h.filter.setText("bose")
    assert h.index.count() >= 1
    assert all("bose" in h.index.item(i).text().lower() for i in range(h.index.count()))
    from ramansuite_app.help import GUIDE
    assert GUIDE.is_file()


# =========================================================================================
#  Data and corrections (test_data)
# =========================================================================================
def test_inspection_windows(win, folder, qtbot):
    scan(win, folder)
    c = win.stages["correct"]
    refs = folder.parent / "refs"
    assert c.show_dark_fit() is None and c.show_calibration() is None   # nothing picked yet
    c.set_ref("dark", refs / "dark.txt")
    w = c.show_dark_fit()
    qtbot.addWidget(w)
    win.ctrl["darkOrder"].setValue(2)
    info = w.refresh()
    assert info["Order"] == 2 and info["R2"] > 0.5 and w.order.text() == "2"
    c.set_ref("white", refs / "white.txt")
    fw = c.show_filter_fit()
    qtbot.addWidget(fw)
    T = fw.compare_orders()
    assert T["Order"].tolist() == list(range(1, 13)) and (T["Note"] == "best AIC").sum() == 1
    from ramansuite_app import widgets as W
    W.set_combo(fw.view, "fit")
    assert fw.refresh() is not None
    c.set_ref("si", refs / "si.txt")
    c.fit_standard()                           # Fit Si... measures it (picking it only reads it)
    # the Si line is fitted, not read off the highest pixel: the offset is 520.7 - 521.9
    assert abs(win.ctrl["calOffset"].value() - (520.7 - 521.9)) < 0.01
    cw = c.show_calibration()
    qtbot.addWidget(cw)
    cal = cw.fit()
    assert abs(cal["offset"] + 1.2) < 0.01 and cw.fit_result() is not None
    for shape in ("gaussian", "voigt"):
        cw.shape.setCurrentText(shape)
        assert abs(cw.fit()["offset"] + 1.2) < 0.05     # they agree
    win.ctrl["calOffset"].setValue(0)
    cw.use_offset()
    assert abs(win.ctrl["calOffset"].value() + 1.2) < 0.05 and win.ctrl["useCal"].isChecked()
    win.new_project(str(folder.parent / "proj"))
    out = cw.save_to_project()
    assert any(p.suffix == ".csv" for p in out.iterdir())


# =========================================================================================
#  The fit stage (test_fit_app)
# =========================================================================================
def test_bound_handles(win, folder):
    scan(win, folder)
    f = two_lorentzians(win)
    win.show_stage("fit")
    win.ctrl["showBounds"].setChecked(True)
    t = f.grid_peak
    rows = [t.item(r, 2).text() for r in range(t.rowCount())]
    t.selectRow(rows.index("x_c"))
    assert f.sel_param == "p1.xc"
    h = f.bound_handles.items
    assert len(h) == 2 and all(abs(x.angle - 90) < 1e-9 for x in h)      # two vertical handles
    lo = h[0]
    lo.setValue(188.0)
    lo.sigPositionChangeFinished.emit(lo)
    assert win.session.model.lower()[win.session.model.param_names.index("p1.xc")] == 188.0
    # a width bound drags by its half-maximum edge
    t.selectRow(rows.index("w"))
    h = f.bound_handles.items
    up = h[1]
    xc = win.session.model.start()[0]
    up.setValue(xc + 10)
    up.sigPositionChangeFinished.emit(up)
    assert abs(win.session.model.upper()[win.session.model.param_names.index("p1.w")] - 20) < 1e-9
    # a lower bound cannot be dragged past its upper
    lo = f.bound_handles.items[0]
    lo.setValue(xc + 40)
    lo.sigPositionChangeFinished.emit(lo)
    M = win.session.model
    i = M.param_names.index("p1.w")
    assert M.lower()[i] <= M.upper()[i]
    # a background constant has no geometry: no handles
    f.grid_bg.selectRow(0)
    assert f.bound_handles.items == []
    win.ctrl["showBounds"].setChecked(False)
    f.refresh_plot()
    assert f.bound_handles.items == []


def test_peak_drag(win, folder):
    scan(win, folder)
    f = two_lorentzians(win)
    win.show_stage("fit")
    pdg = f.peak_drag
    M = win.session.model
    hit = pdg.pick(199, 700)
    assert hit is not None and M.labels[hit[0]] == "p1"
    pdg.begin(hit, 199, hit[1])
    pdg.move(203, hit[1])                    # sideways moves its centre
    pdg.end()
    M = win.session.model
    assert abs(M.start()[0] - 203) < 1e-9 and abs(M.start()[1] - 700) < 1e-6
    hit = pdg.pick(203, 700)
    pdg.begin(hit, 203, hit[1])
    pdg.move(203, hit[1] + (hit[1] - hit[2]))   # up: twice the height above its floor
    pdg.end()
    assert abs(win.session.model.start()[1] - 1400) < 1e-6
    # past its bounds, a centre takes them with it ...
    hit = pdg.pick(203, 1400)
    pdg.begin(hit, 203, hit[1])
    pdg.move(220, hit[1])
    pdg.end()
    M = win.session.model
    assert M.start()[0] == 220 and M.upper()[0] >= 220 and M.lower()[0] > 185
    # ... unless its bounds are fixed
    win.session.model = M.lock_bounds("p1.xc", True)
    hit = pdg.pick(220, 1400)
    pdg.begin(hit, 220, hit[1])
    pdg.move(260, hit[1])
    pdg.end()
    M = win.session.model
    assert M.start()[0] == M.upper()[0] < 260
    # a fixed centre stays put while the height moves
    win.session.model = M.lock_bounds("p1.xc", False).set_param("p1.xc", fixed=True)
    c0 = win.session.model.start()[0]
    hit = pdg.pick(c0, 1400)
    pdg.begin(hit, c0, hit[1])
    pdg.move(c0 + 5, hit[1] / 2)
    pdg.end()
    assert win.session.model.start()[0] == c0 and win.session.model.start()[1] < 1400
    # a background slides up and down, not sideways
    from ramansuite_app.plot_drag import PeakDrag
    ic, hs = PeakDrag.handles(win.session.model, 2)
    assert ic is None and hs is not None and hs[1] == 0     # its level, never sideways
    # and Undo takes a drag back
    win.undo()
    assert win.session.model.start()[0] == c0


def test_fit_peak_alone_order_and_resolution(win, folder, monkeypatch):
    scan(win, folder)
    f = two_lorentzians(win)
    f.selected_term = "p2"
    before = win.session.model.start()
    assert f.fit_peaks_alone("selected")
    after = win.session.model.start()
    assert np.array_equal(after[:3], before[:3])            # the others held
    assert abs(after[3] - 330) < 1 and not np.allclose(after[3:6], before[3:6])
    assert f.fit_peaks_alone("each")
    # the custom order: chosen spectra in the order given
    from ramansuite_app import widgets as W
    W.set_combo(win.ctrl["fitOrder"], "custom")
    f.custom_order = [6, 0, 3]
    F = f.do_fit_all()
    assert F.order.tolist() == [6, 0, 3] and F.n_fitted == 3
    # the resolution: recorded with the conditions, given to every Voigt
    f.on_resolution(2.5)
    assert win.session.resolution() == 2.5
    assert win.session.condition("Instrument resolution (cm⁻¹)") == "2.5"
    win.ctrl["peakList"].setCurrentText("voigt")
    f.add_peak()
    M = win.session.model
    lbl = M.labels[-1]
    i = M.param_names.index(f"{lbl}.wG")
    assert M.start()[i] == 2.5 and M.fixed()[i]
    assert f.res_row.isVisible() or f.res_row.isVisibleTo(f)


# =========================================================================================
#  Snapshots and the Fit tree (test_snapshots)
# =========================================================================================
def test_snapshots_compare_restore_and_reopen(win, folder, tmp_path, qtbot):
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    f = win.stages["fit"]
    from ramansuite.fit import Model
    win.session.model = Model().add("lorentzian", label="p1", p0=[200, 700, 8]).add("constant", label="bg", p0=[40])
    f.do_fit()
    assert f.snapshot_now("one peak") == 0
    win.session._last_push = 0
    f.do_auto_model()
    f.do_fit()
    assert f.snapshot_now("two peaks") == 1
    S = win.session.snapshots
    assert [s["Name"] for s in S] == ["one peak", "two peaks"] and S[0]["Result"] is not None
    from ramansuite_app.fit_tree import SnapshotWindow, restore_snapshot, snapshot_stats
    st = snapshot_stats(f, [0, 1])
    assert st["AIC"].iloc[1] < st["AIC"].iloc[0]        # the two-peak model is better
    sw = SnapshotWindow(win)
    qtbot.addWidget(sw)
    assert len(sw.list.df) == 2 and list(sw.list.df.columns) == ["Name", "Saved", "Spectrum", "Peaks", "R²"]
    T = sw.compare([0, 1])
    tiles = sw.quality.sections[0]["items"]
    assert "best" in tiles[1]["k"] and len(T) >= 2 and "x_c · S1" in T.columns
    labels_two = list(win.session.model.labels)
    win.session._last_push = 0
    restore_snapshot(f, 0)
    assert win.session.model.labels == ["p1", "bg"]
    win.undo()
    assert win.session.model.labels == labels_two
    assert (win.session.project.folder("fit") / "snapshots.json").is_file()
    win.close()
    from ramansuite_app.main_window import MainWindow
    w2 = MainWindow()
    qtbot.addWidget(w2)
    w2.open_project(str(tmp_path / "proj"))
    assert [s["Name"] for s in w2.session.snapshots] == ["one peak", "two peaks"]
    assert w2.session.snapshots[0]["Model"].labels == ["p1", "bg"]


def test_fit_tree_branches(win, folder, tmp_path, qtbot):
    f = fitted(win, folder, tmp_path)
    f.snapshot_now("auto")
    from ramansuite.fit import Model
    win.session._last_push = 0
    win.session.model = (Model().add("gaussian", label="g1", p0=[200, 700, 8])
                         .add("gaussian", label="g2", p0=[329, 350, 12]).add("constant", label="bg", p0=[40]))
    f.snapshot_now("gaussians")
    from ramansuite_app.fit_tree import FitTree
    t = FitTree(win)
    qtbot.addWidget(t)
    root = t.tree.root
    assert root["label"] == "Final fit" and len(root["children"]) == 2
    assert root["children"][1]["sub"] == "not fitted" and root["children"][1]["kind"] == "todo"
    t.fit_all()
    assert len(win.session.branches) == 2
    B = win.session.branches[1]
    assert B["Series"].n_fitted == 7 and (win.session.branch_folder("gaussians") / "branch.json").is_file()
    assert (win.session.branch_folder("gaussians") / "branch_peaks.csv").is_file()
    # a branch's choice of components is its own
    t.show_node("gaussians")
    t.comp.model_.setData(t.comp.model_.index(1, 0), Qt.Unchecked, Qt.CheckStateRole)
    assert win.session.branches[1]["Use"] == ["g1"]
    assert win.session.root_choice.get("Use", []) in ([], list(win.session.tracks.terms))
    # physics previews in one click and saves into the branch
    T = t.preview()
    assert len(T) == 1 and abs(T["w0"].iloc[0] - 201) < 2
    d = t.save_physics()
    assert (d / "anharmonic.csv").is_file() and (d / "settings.json").is_file()
    # the tree compares the branches over the series
    t.compare_mode()
    t.show_node("")
    C = t.draw_compare()
    assert len(C) == 3
    # and everything comes back from the project
    win.close()
    from ramansuite_app.main_window import MainWindow
    w2 = MainWindow()
    qtbot.addWidget(w2)
    w2.open_project(str(tmp_path / "proj"))
    assert [b["Name"] for b in w2.session.branches] == ["auto", "gaussians"]
    assert w2.session.branches[1]["Use"] == ["g1"]


def test_undo_redo_keys_and_clean_close(win, folder):
    scan(win, folder)
    f = two_lorentzians(win)
    n = win.session.model.n_terms
    win.session._last_push = 0
    f.selected_term = "p2"
    f.remove_term()
    win.actions["undo"].trigger()
    assert win.session.model.n_terms == n
    win.actions["redo"].trigger()
    assert win.session.model.n_terms == n - 1
    win.recovery.take_lock()
    lock = win.recovery.folder() / "session.lock"
    assert lock.is_file()
    win.close()
    assert not lock.is_file()      # a clean close leaves no lock behind


# =========================================================================================
#  Peaks, physics, figures, report (test_stages_app)
# =========================================================================================
@pytest.fixture()
def own_library():
    """Models registered by a test leave with it."""
    import importlib
    lib = importlib.import_module("ramansuite.model.library")
    before = dict(lib._SESSION)
    yield
    lib._SESSION.clear()
    lib._SESSION.update(before)


def test_weight_regions_columns_and_your_models(win, folder, tmp_path, own_library):
    fitted(win, folder, tmp_path)
    win.show_stage("physics")
    ph = win.stages["physics"]
    wt = ph.weight_tab
    wt.refresh_sources()
    wt.table.set_frame(pd.DataFrame(dict(Use=[True], Name=["A1g"], From=[180.0], To=[222.0],
                                         Baseline=["linear"])), editable=["Use", "Name", "From", "To", "Baseline"])
    wt.add_region()
    wt.add_region("B2g", 310, 350, "endpoints")
    win.ctrl["phRefT"].setValue(300)
    R = ph.integrate()
    assert [g["Name"] for g in R] == ["A1g", "band 2", "B2g"]
    assert all("Delta" in g["W"].columns for g in R)
    from ramansuite_app import widgets as W
    W.set_combo(win.ctrl["swMode"], "difference")
    R = ph.integrate()
    assert abs(R[0]["W"]["Area"].iloc[-1]) < 1e-9       # the reference less itself
    W.set_combo(win.ctrl["swMode"], "plain")
    ph.integrate()
    W.set_combo(win.ctrl["swModel"], "linearT")
    fits = ph.fit_regions()
    assert len(fits) == 3
    P = win.session.project
    assert (P.folder("physics.weight") / "all regions.csv").is_file()
    assert (P.folder("physics.weight") / "B2g" / "B2g fit parameters.csv").is_file()
    # your analysis: a column made from a formula, a model you wrote
    an = ph.analysis_tab
    ph.tabs.setCurrentIndex(2)
    W.set_combo(win.ctrl["anSet"], "peaks")
    an.refresh()
    T = an.add_column("ratio = Area ./ Height")
    assert np.allclose(T["ratio"], T["Area"] / T["Height"])
    assert win.ctrl["anY"].currentText() == "ratio"
    W.set_combo(win.ctrl["anY"], "Centre")
    from ramansuite.model import from_expression, register
    register(from_expression("trend", "myline", "a0 + a1*x", defaults=[200, -0.01]))
    ph.weight_tab.model.addItem("myline")
    W.set_items(win.ctrl["phTrend"], ["myline", "linearT"])
    R = an.fit_it()
    assert R is not None and R.param_names == ["tr.a0", "tr.a1"] and R.gof["R2"] > 0.9
    V = an.fitted_variables()
    assert any(v.endswith(".Centre") for v in V["Variable"])
    assert an.save(True) is not None
    from ramansuite.physics import trend_fit
    with pytest.raises(Exception):
        trend_fit(np.arange(5.0), np.arange(5.0), "", component="lorentzian")


def test_figure_style_names_and_properties(win, folder, tmp_path):
    fitted(win, folder, tmp_path)
    fg = win.stages["figures"]
    win.show_stage("figures")
    from ramansuite_app import widgets as W
    W.set_combo(win.ctrl["figFont"], "DejaVu Serif")
    win.ctrl["figFontSize"].setValue(14)
    win.ctrl["figMinor"].setChecked(True)
    out = fg.draw()
    ax = out["axes"][0]
    lab = ax.get_xticklabels()[0]
    assert lab.get_fontfamily()[0] == "DejaVu Serif" and lab.get_fontsize() == 14
    fg.names.model_.setData(fg.names.model_.index(0, 1), "ten kelvin", Qt.EditRole)
    fg.add_extra() if False else None
    fg.extra.set_frame(pd.DataFrame([["lines", "linewidth", "3"]], columns=["Part", "Property", "Value"]),
                       editable=["Part", "Property", "Value"])
    W.set_combo(win.ctrl["figLegend"], "northeast")
    out = fg.draw()
    ax = out["axes"][0]
    assert any(t.get_text() == "ten kelvin" for t in ax.get_legend().get_texts())
    assert all(l.get_linewidth() == 3 for l in ax.get_lines())


# =========================================================================================
#  Habits (test_habits)
# =========================================================================================
def test_habits(win, qtbot):
    from ramansuite_app import habits as H
    hb = win.habits
    c = win.ctrl["fitWeights"]
    assert "fitWeights" in hb.watched and "folder" not in hb.watched
    c.setCurrentText("poisson")                       # the app changing it teaches nothing
    assert "fitWeights" not in H.store()
    hb.on_changed("fitWeights")
    from ramansuite_app.main_window import MainWindow
    w2 = MainWindow()
    qtbot.addWidget(w2)
    assert w2.ctrl["fitWeights"].currentText() == "none"     # one choice is not a habit
    hb.on_changed("fitWeights")
    hb.on_changed("fitWeights")
    w3 = MainWindow()
    qtbot.addWidget(w3)
    assert w3.ctrl["fitWeights"].currentText() == "poisson"  # three of the same is
    c.setCurrentText("none")
    for _ in range(4):
        hb.on_changed("fitWeights")
    e = H.store()["fitWeights"]
    assert H.confident(e) == ("none", True)          # changing your mind changes it, in fewer
    hb.on_changed("folder")
    assert "folder" not in H.store()                 # nothing about the dataset is learned
    H.store()["fitWeights"]["Value"][0] = "gone"
    assert not hb.set_value(c, "gone", "string")     # a value no longer offered is left alone
    hb.set_learning(False)
    n = H.store()["fitWeights"]["N"]
    hb.on_changed("fitWeights")
    assert H.store()["fitWeights"]["N"] == n         # switched off, it stops counting
    hb.forget()
    assert H.store() == {}
    d = win.show_habits()
    qtbot.addWidget(d)
    assert d.t.df.empty


def test_habits_lose_to_a_projects_settings(win, folder, tmp_path, qtbot):
    from ramansuite_app import habits as H
    from ramansuite_app import prefs
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    win.ctrl["fitStarts"].setValue(4)
    win.session.save_session()
    prefs.set(H.PREF, {"fitStarts": dict(Value=["7.0"], Weight=[3.0], Type="double", N=3)})
    from ramansuite_app.main_window import MainWindow
    w2 = MainWindow()
    qtbot.addWidget(w2)
    assert w2.ctrl["fitStarts"].value() == 7          # a habit fills a new window
    w2.open_project(str(tmp_path / "proj"))
    assert w2.ctrl["fitStarts"].value() == 4          # the project's own settings win


# =========================================================================================
#  Cards and moved labels (test_snapshots: undock; test_draggable)
# =========================================================================================
def test_cards_undock_and_dock_back(win, folder):
    scan(win, folder)
    f = win.stages["fit"]
    from ramansuite_app.widgets import Card
    card = next(c for c in win.stages["data"].findChildren(Card) if c.title == "Spectra")
    body = card.body
    card.undock()
    assert card.window_ is not None and body.parent() is card.window_
    card.window_.reject()
    assert card.window_ is None and body.parent() is card
    card.fold(True)
    assert not body.isVisible() and card.fold_btn.toolTip() == "Show Spectra"
    card.fold(False)


def test_moved_labels_are_kept(win, folder, tmp_path):
    fitted(win, folder, tmp_path, final=False)
    fg = win.stages["figures"]
    win.show_stage("figures")
    from ramansuite_app import widgets as W
    W.set_combo(win.ctrl["figLayout"], "stack")
    out = fg.draw()
    tags = [t.get_gid() for t in out["axes"][0].texts if str(t.get_gid() or "").startswith("rs:stack:")]
    assert tags
    fg.label_moved(tags[0], [300.0, 2500.0])        # what a drag reports on release
    out = fg.draw()
    t = next(t for t in out["axes"][0].texts if t.get_gid() == tags[0])
    assert tuple(t.get_position()) == (300.0, 2500.0)
    fg.label_moved(tags[0], None)                   # a double-click puts it back
    out = fg.draw()
    t = next(t for t in out["axes"][0].texts if t.get_gid() == tags[0])
    assert tuple(t.get_position()) != (300.0, 2500.0)


def test_background_window(win, folder, tmp_path, qtbot):
    """BackgroundWindow.m: mask the peaks, fit, compare, place points, send."""
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    f = win.stages["fit"]
    f.do_auto_model()
    w = f.show_background_model()
    qtbot.addWidget(w)
    assert w.mode() == "mask" and 0 < w.use.sum() < w.x.size       # the peaks masked
    assert all(t.comp.kind != "peak" for t in w.model.terms)
    w.fit_background()
    assert w.result is not None and "Background fitted" in w.plot.getPlotItem().titleLabel.text
    T = w.compare()
    assert len(T) > 3 and list(T.columns) == ["Model", "R²", "χ²ᵣ", "AIC", "Free"]
    assert T["AIC"].is_monotonic_increasing
    w.cmp.selectRow(0)
    assert w.result is w.compared[0]
    # points by hand: two make a curve the model is fitted to
    W_ = w.width_
    W_.lineEdit().setText("2 × FWHM")
    assert W_.valueFromText(W_.lineEdit().text()) == 2
    w.place.setChecked(True)
    assert w.mode() == "curve"
    w.place_anchor(160, 45)
    w.place_anchor(440, 42)
    xs, ys = w.targets()
    assert xs.size > 100 and abs(ys[0] - 45) < 1
    i = w.anchor_at(160, 45)                                        # a right-click on a point removes it
    assert i == 0
    w.remove_anchor(i)
    assert w.anchors.shape[0] == 1
    w.hold.setChecked(True)
    peaks = [l for l, pk in zip(win.session.model.labels, win.session.model.kind_mask("peak")) if pk]
    w.send_to_fit()
    M = win.session.model
    assert [l for l, pk in zip(M.labels, M.kind_mask("peak")) if pk] == peaks
    bg = [t for t in M.terms if t.comp.kind != "peak"]
    assert bg and all(t.fixed.all() for t in bg)
    assert "Background sent to the fit" in win.session.events[-1].text


def test_undock_parameters(win, folder, tmp_path, qtbot):
    """FitStage.undockParams: both tables move to "Fit parameters" and back."""
    scan(win, folder)
    f = win.stages["fit"]
    f.do_auto_model()
    d = f.undock_params()
    assert d.windowTitle() == "Fit parameters" and f.grid_peak.window() is d and f.grid_bg.window() is d
    assert not f.undock_btn.isEnabled() and f.undocked_note is not None
    assert f.undock_params() is d                       # a second press brings it forward
    d.close()
    assert f.grid_peak.window() is win and f.param_win is None and f.undock_btn.isEnabled()
    assert f.param_fold.text() == "▾ Hide"
    f.show_params(False)
    assert f.param_fold.text() == "▴ Show"


def test_no_stray_windows(win, folder, qtbot):
    """Rebuilding an info panel twice in a row must not show its old pieces as
    windows of their own (the blank "RamanSuite" window over the Fit stage)."""
    from PySide6.QtWidgets import QApplication
    scan(win, folder)
    win.show_stage("fit")
    for _ in range(10):
        QApplication.processEvents()
    stray = [w for w in QApplication.topLevelWidgets()
             if w.isVisible() and w is not win and type(w).__name__ == "QWidget"]
    assert not stray


def test_colorbar_stays_right(win, folder, qtbot):
    """A colour bar added while its stage is hidden sits right of the axes once
    the stage is shown, not in the top-left corner."""
    from PySide6.QtWidgets import QApplication
    scan(win, folder)
    win.show_stage("correct")
    win.show_stage("fit")
    c = win.stages["correct"]
    c.redraw()                       # drawn while hidden, as a session change does
    win.show_stage("correct")
    for _ in range(5):
        QApplication.processEvents()
    plots = [p for p in c.findChildren(__import__("ramansuite_app.widgets", fromlist=["Plot"]).Plot)
             if p.cbar is not None and p.isVisible()]
    assert plots
    for p in plots:
        vb = p.getPlotItem().getViewBox()
        assert p.cbar.mapRectToScene(p.cbar.boundingRect()).left() > vb.mapRectToScene(vb.boundingRect()).right() - 1


def test_plot_toolbar(win, folder, qtbot):
    """MATLAB's axes toolbar on every plot: restore view after a zoom, zoom
    modes, data tips; no pyqtgraph "A" button or right-click menu."""
    import pyqtgraph as pg
    scan(win, folder)
    win.show_stage("fit")
    f = win.stages["fit"]
    p = f.plot
    vb = p.getPlotItem().getViewBox()
    vb.prepareForPaint()
    home = [tuple(r) for r in vb.viewRange()]
    assert not p.getPlotItem().autoBtn.isVisible() and not vb.menuEnabled()
    assert set(p.toolbar.buttons) == {"export", "datatip", "pan", "zoomin", "zoomout", "home"}
    vb.scaleBy((0.3, 0.3))
    assert vb.viewRange()[0][1] - vb.viewRange()[0][0] < 0.5 * (home[0][1] - home[0][0])
    p.toolbar.press("home")
    vb.prepareForPaint()
    assert [tuple(round(v, 6) for v in r) for r in vb.viewRange()] == \
        [tuple(round(v, 6) for v in r) for r in home]
    # zoom out is one step per press, about the middle, and no mode
    p.toolbar.press("zoomout")
    wide = vb.viewRange()
    assert p.mode == "" and not p.toolbar.buttons["zoomout"].isCheckable()
    assert abs((wide[0][1] - wide[0][0]) - 2 * (home[0][1] - home[0][0])) < 1e-6 * (home[0][1] - home[0][0])
    assert abs((wide[0][0] + wide[0][1]) - (home[0][0] + home[0][1])) < 1e-6 * (home[0][1] - home[0][0])
    p.toolbar.press("zoomout")
    assert vb.viewRange()[0][1] - vb.viewRange()[0][0] > 3.9 * (home[0][1] - home[0][0])
    p.toolbar.press("home")
    p.toolbar.press("zoomin")
    assert p.mode == "zoomin" and vb.state["mouseMode"] == pg.ViewBox.RectMode
    assert p.toolbar.buttons["zoomin"].isChecked()
    n = win.session.model.n_terms
    f.click_seed.setChecked(True)

    class Ev:                                    # a click in the middle of the axes
        def scenePos(self):
            return vb.sceneBoundingRect().center()

        def double(self):
            return False
    f.on_plot_click(Ev())
    assert win.session.model.n_terms == n          # the zoom mode took the click
    p.toolbar.press("datatip")
    s = f.spectrum_now()
    i = s.x.size // 2
    tip = p.data_tip(vb.mapViewToScene(pg.Point(float(s.x[i]), float(s.y[i]))))
    assert tip is not None and abs(tip[0] - s.x[i]) < 5 and p.tips
    p.toolbar.press("datatip")
    assert p.mode == ""


def test_settings_of_unbuilt_stage(folder, tmp_path, qtbot):
    """The Fit stage is built when first shown: the range and weights the
    project saved still reach it, and saving before it is shown keeps them."""
    from ramansuite_app.main_window import MainWindow
    w1 = MainWindow(build_all=False)
    qtbot.addWidget(w1)
    scan(w1, folder)
    w1.new_project(str(tmp_path / "proj"))
    w1.show_stage("fit")
    f = w1.stages["fit"]
    f.lo.setValue(180)
    f.hi.setValue(400)
    W_ = __import__("ramansuite_app.widgets", fromlist=["set_combo"])
    W_.set_combo(f.weights, "inverse")
    w1.show_stage("data")                          # reopened on Data: Fit not built
    w1.session.save_session()
    w1.close()
    w2 = MainWindow(build_all=False)
    qtbot.addWidget(w2)
    w2.open_project(str(tmp_path / "proj"))
    assert not w2.stages["fit"].built
    s = w2.settings_values()                       # saved again before Fit is shown
    assert s["fitLo"] == 180 and s["fitWeights"] == "inverse"
    w2.show_stage("fit")
    f2 = w2.stages["fit"]
    assert f2.fit_range() == (180, 400) and f2.weights.currentText() == "inverse"


def test_windows_of_their_own(win, qtbot):
    """Help and the other tool windows are windows like any other (each MATLAB
    uifigure is): minimise and maximise work, and they close with the app."""
    from PySide6.QtCore import Qt
    h = win.show_help("fit")
    t = win.stages["fit"].show_fit_tree()
    for w in (h, t):
        fl = w.windowFlags()
        assert w.parent() is None and fl & Qt.WindowMinimizeButtonHint and fl & Qt.WindowMaximizeButtonHint
    h.showMinimized()
    assert h.isMinimized()
    win.close()
    assert not h.isVisible() and not t.isVisible()


def test_buttons_keep_their_height(win, qtbot):
    """A button given a height keeps it once the style sheet is applied (its
    min-height made 26 px buttons 30, their bottom cut by a 28 px row)."""
    from ramansuite_app import widgets as W
    win.show_stage("fit")
    f = win.stages["fit"]
    qtbot.wait(20)
    for b in (f.focus_btn, f.undock_btn):
        assert b.height() == 26, b.text()
        assert b.geometry().bottom() < b.parentWidget().height()



def test_windows_on_screen(win, folder, qtbot):
    """A window opened (or left) off the screen comes back whole, its title
    bar, minimise, maximise, close, in view."""
    from ramansuite_app import widgets as W
    scan(win, folder)
    win.show_stage("fit")
    w = win.stages["fit"].show_background_model()
    qtbot.wait(20)
    av = w.screen().availableGeometry()
    w.move(av.left() - 300, av.top() - 400)
    W.keep_on_screen(w)
    fr = w.frameGeometry()
    assert fr.top() >= av.top() and fr.left() >= av.left()
    w.close()


def test_gpu_found():
    """Check GPU names the card the driver reports (it needed CuPy before)."""
    from ramansuite.util import perf
    g = perf.find_gpu()
    assert g == {} or (g["Name"] and "NVIDIA" in g)


def test_shortcuts_window(win, qtbot):
    """Help > Keyboard shortcuts lists every key of the command table."""
    d = win.show_shortcuts()
    from ramansuite_app import widgets as W
    t = d.findChild(W.Table)
    keys = [k for *_, k, _fn in [(c[0], c[1], c[2], c[3], c[4]) for c in win.commands] if k]
    assert len(t.df) == len(keys) and "F5" in list(t.df["Shortcut"])
    d.close()


def test_about_window(win, qtbot):
    d = win.show_about()
    assert d.windowTitle() == "About RamanSuite" and d.movie is not None
    d.close()
