"""The Fit stage's MATLAB features added for parity (FitStage.m): previous /
next spectrum on the plot bar and the arrow keys, the plot's right-click menu
(remove, fix or free, colour, add a peak here, whole range), Remove on a
parameter row, Sliding fit, Auto-model with its options, the sloppy-Gaussian
background and the resolution asked for a first Voigt."""

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402

from test_app_tools import folder, isolated_settings, scan, two_lorentzians, win  # noqa: E402,F401


def _menu_texts(menu):
    out = []
    for a in menu.actions():
        if a.isSeparator():
            continue
        out.append(a.text())
        if a.menu() is not None:
            out += ["  " + t for t in _menu_texts(a.menu())]
    return out


def test_step_spectrum_and_keys(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = win.stages["fit"]
    f.fit_on_select.setChecked(False)
    assert f.fit_index() == 0
    assert not f.fit_prev.isEnabled() and f.fit_next.isEnabled()
    assert f.spectrum.itemText(1) in f.fit_next.toolTip()
    f.step_spectrum(+1)
    assert f.fit_index() == 1 and f.fit_prev.isEnabled()
    win.step_spectrum(+1)                         # Right arrow, on the Fit stage
    assert f.fit_index() == 2
    win.step_spectrum(-1)
    assert f.fit_index() == 1
    n = f.n_spectra_listed()
    for _ in range(n + 2):
        f.step_spectrum(+1)
    assert f.fit_index() == n - 1 and not f.fit_next.isEnabled()
    # elsewhere the keys are not the Fit stage's
    win.show_stage("data")
    win.step_spectrum(-1)
    assert f.fit_index() == n - 1
    assert win.key_label("ctrl+leftarrow") == "Ctrl+Left"


def test_plot_menu_fix_colour_remove(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = two_lorentzians(win)
    f.refresh_plot()
    vb = f.plot.getPlotItem().getViewBox()
    vb.prepareForPaint()
    # on the first peak's curve, at its top
    M = win.session.model
    t = f.term_at(199.0, float(M.eval_terms(M.start(), np.array([199.0]))[0, 0]))
    assert t == 1
    m = f.plot_menu(199.0, float(M.eval_terms(M.start(), np.array([199.0]))[0, 0]))
    texts = _menu_texts(m)
    assert texts[0] == "p1, a lorentzian" and "Remove p1" in texts
    assert "Fix (ticked) or free" in texts and "  Fix all" in texts and "  Free all" in texts
    assert "Colour..." in texts and any(s.startswith("Add a peak here (at 199") for s in texts)
    assert "Whole range" not in texts
    # away from every curve: only "Add a peak here"
    far = f.plot_menu(400.0, 1e6)
    assert [s for s in _menu_texts(far) if not s.startswith("  ")] == ["Add a peak here (at 400)"]
    f.set_fixed("p1", ["xc", "w"], True)
    assert list(win.session.model.terms[0].fixed[[0, 2]]) == [True, True]
    f.set_fixed("p1", win.session.model.terms[0].comp.param_names, False)
    assert not win.session.model.terms[0].fixed.any()
    f.term_colors["p2"] = (0.1, 0.2, 0.3)
    assert f.term_colours()[1] == (0.1, 0.2, 0.3)
    # zoomed: Whole range comes back
    vb.scaleBy((0.5, 0.5))
    assert f.is_zoomed() and "Whole range" in _menu_texts(f.plot_menu(400.0, 1e6))
    # a peak added from the menu, then removed by name
    n = win.session.model.n_terms
    f.add_peak_at(260.0, "gaussian")
    assert win.session.model.n_terms == n + 1 and win.session.model.terms[-1].comp.name == "gaussian"
    lab = win.session.model.labels[-1]
    f.remove_term(lab)
    assert lab not in win.session.model.labels


def test_param_row_remove_and_delete_key(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = two_lorentzians(win)
    assert f.grid_peak.row_term(0) == "p1" and f.grid_peak.row_term(99) == ""
    f.selected_term = ""
    win.delete_selected()                          # nothing selected: nothing goes
    assert win.session.model.n_terms == 3
    f.selected_term = "p2"
    win.delete_selected()
    assert win.session.model.labels == ["p1", "bg"]


def test_sliding_fit(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = two_lorentzians(win)
    f.fit_on_select.setChecked(False)
    R = f.fit_sliding()
    assert R is not None and R.gof["R2"] > 0.98
    assert any("Sliding window" in e.text for e in win.session.events)
    # a step instead of one peak at a time
    f.slide_step.setValue(50)
    assert f.sliding_step() == 50
    R2 = f.fit_sliding()
    assert R2 is not None and R2.gof["R2"] > 0.98


def test_auto_model_options_and_candidates(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = win.stages["fit"]
    f.apply_auto_model(dict(f.auto_opts, MaxPeaks=1, Background="(none)"))
    M = win.session.model
    assert sum(t.comp.kind == "peak" for t in M.terms) == 1
    assert all(t.comp.kind == "peak" for t in M.terms)
    from ramansuite.fit.auto import detect_peaks
    x, y = f.fit_data(f.spectrum_now())
    T = detect_peaks(x, y)
    f.mark_candidates(T)
    assert len(f.auto_marks) == len(T) > 0
    f.mark_candidates(None)
    assert f.auto_marks == []
    from ramansuite_app.fit_dialogs import AutoModelDialog
    d = AutoModelDialog(f)
    assert len(f.auto_marks) == len(T)            # the preview draws them
    d.lim.setChecked(True)
    d.n.setValue(1)
    d.build()
    assert f.auto_marks == [] and f.auto_opts["MaxPeaks"] == 1
    assert sum(t.comp.kind == "peak" for t in win.session.model.terms) == 1


def test_sloppy_gauss_and_resolution_dialogs(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = win.stages["fit"]
    f.add_term("sloppyGauss")                      # the dialog's own defaults, without a person
    M = win.session.model
    assert [t.comp.name for t in M.terms].count("sloppyGauss") == 2
    assert "constant" in [t.comp.name for t in M.terms]
    from ramansuite_app.fit_dialogs import ResolutionDialog, SloppyGaussDialog
    x, y = f.fit_data(f.spectrum_now())
    d = SloppyGaussDialog(f, x, y, M.__class__())
    d.nF.setValue(3)
    assert len(d.cF.text().split(",")) == 3
    d.cF.setText("")
    d.add()
    assert d.model is None and "at least one centre" in d.msg.text()
    d.cF.setText("200; 300")
    d.mvF.setValue(0)
    d.add()
    assert d.centres == [200.0, 300.0] and all(t.fixed[1] for t in d.model.terms if t.comp.name == "sloppyGauss")
    r = ResolutionDialog(f, hold=False)
    assert not r.hold()
    r.e.setValue(3.2)
    r.use()
    assert r.value == 3.2 and r.result() == 1


def test_results_window(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = two_lorentzians(win)
    f.fit_on_select.setChecked(False)
    f.do_fit()
    w = f.show_results()                          # one fit, no batch: parameters and peaks
    assert w.windowTitle() == "Fit result"
    w.close()
    f.do_fit_all()
    w = f.show_results()
    assert w.windowTitle().startswith("Fit results")
    assert [w.tabs.tabText(i) for i in range(w.tabs.count())] == \
        ["Goodness of fit", "Peaks", "All parameters", "Trend"]
    assert w.term.currentText() == "p1" and w.var.currentText() == "Index"
    assert "Temperature" in [w.var.itemText(i) for i in range(w.var.count())]
    items = w.plot.getPlotItem().listDataItems()
    assert items and len(items[0].getData()[0]) == 7
    w.qty.setCurrentText("FWHM")
    assert w.plot.getPlotItem().listDataItems()
    w.tabs.setCurrentIndex(3)
    w.copy_table()
    from PySide6.QtWidgets import QApplication
    assert QApplication.clipboard().text().startswith("Index\tp1 FWHM")
    from ramansuite_app.fit_dialogs import shown_params
    import pandas as pd
    T = shown_params(pd.DataFrame({"Parameter": ["xc", "A"], "p1_xc": [1, 2]}))
    assert list(T["Parameter"]) == ["x_c", "A"] and list(T.columns) == ["Parameter", "p1_x_c"]
    w.close()


def test_component_builder_and_tuner(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = win.stages["fit"]
    d = f.custom_component()
    assert d.windowTitle() == "Custom function builder" and d.name.text() == "myBackground"
    assert [r[0] for r in d.rows()] == ["A", "tau", "c0"]
    assert d.msg.text().startswith("✓") and len(d.tuner.cards) == 3
    assert d.plot.getPlotItem().listDataItems()
    # typing through a symbol keeps the values of the one it leads to
    d.expr.setText("A*exp(-x/t) + c0")
    d.changed(True)
    d.expr.setText("A*exp(-x/tau) + c0")
    d.changed(True)
    assert d.rows()[1][1] == "150"
    # a slider moved: into the table
    d.tuned("A", "Slide", 321.0, True)
    assert d.rows()[0][1] == "321"
    d.tuned("A", "Lower", 10.0, True)
    assert d.rows()[0][2] == "10"
    # complaints
    d.table.item(0, 1).setText("abc")
    assert d.build() is None and "Value of A is not a number" in d.msg.text()
    d.table.item(0, 1).setText("5")
    assert d.build() is None and "outside its bounds" in d.msg.text()
    d.table.item(0, 1).setText("321")
    d.name.setText("myDecay")
    c = d.build()
    assert c is not None and c.name == "myDecay" and c.kind == "background"
    assert f.bg_list.currentText() == "myDecay"
    from ramansuite_app.fit_dialogs import formula_tex
    assert formula_tex("A*exp(-x/tau) + c0") == r"$f(x) = A \cdot \exp(-x/\tau) + c_{0}$"
    t = win.stages["physics"]
    win.show_stage("physics")
    d2 = t.new_trend()
    assert d2.windowTitle() == "New trend model" and not d2.kind.isEnabled()
    assert [r[0] for r in d2.rows()] == ["w0", "A", "Ea"]
    d2.close()
    from ramansuite.model import register
    register("clear")                       # the session's own components go with it


def test_tuner_widget(qtbot):
    from ramansuite_app import widgets as W
    got = []
    t = W.ParamTuner(on_change=lambda *a: got.append(a))
    qtbot.addWidget(t)
    t.update_cards([dict(name="p.A", symbol="A", what="height", value=5, lower=0, upper=float("inf"),
                         fixed=False, tmin=0, tmax=10)])
    k = t.card("p.A")
    assert k.lower_box.text() == "0" and k.upper_box.text() == "Inf" and k.hi == 10
    k.value_box.setText("7")
    k.value_box.editingFinished.emit()
    assert got[-1] == ("p.A", "Value", 7.0, True)
    k.upper_box.setText("inf")
    k.upper_box.editingFinished.emit()
    assert got[-1] == ("p.A", "Upper", float("inf"), True)
    assert W.tuner_fmt(1e6) == "1.0000e+6" and W.tuner_fmt(150) == "150"
    c = W.ParamTuner(compact=True)
    qtbot.addWidget(c)
    c.update_cards([dict(name="q", symbol="q", value=1, lower=0, upper=2, tmin=0, tmax=2)])
    assert c.card("q").more.isHidden()


def test_spectrum_change_brings_its_own_fit(win, folder):
    scan(win, folder)
    win.show_stage("fit")
    f = two_lorentzians(win)
    f.fit_on_select.setChecked(False)
    f.show_components.setChecked(False)
    F = f.do_fit_all()
    assert F is not None and f.show_components.isChecked()       # on after a fit
    f.step_spectrum(+1)
    k = f.fit_index()
    assert win.session.fit_result is F.results[k]
    assert any("from the batch run" in e.text for e in win.session.events[-3:])
    xc = win.session.model.start()[win.session.model.param_names.index("p1.xc")]
    assert abs(xc - F.results[k].model.start()[0]) < 1e-9
    # a changed model: the batch answer is not loaded over it
    win.session._last_push = 0
    f.add_peak_at(260.0, "gaussian")
    f.step_spectrum(+1)
    assert win.session.model.n_terms == 4 and win.session.fit_result is None


def test_background_window_parity(win, folder):
    """BackgroundWindow.m as it is now: the library of shapes, the formula, the
    term picker, the parameter cards, dragging the curve, the condition and
    the one history for undo."""
    scan(win, folder)
    win.show_stage("fit")
    f = win.stages["fit"]
    f.do_auto_model()
    w = f.show_background_model()
    names = [t.name for t in w.library.tiles]
    assert "linear" in names and "expTail" in names and "lorentzian" not in names
    n0 = w.model.n_terms
    w.add_from_library("constant")
    assert w.model.n_terms == n0 + 1
    # the picker keeps the term it was on (refreshModelView)
    assert w.terms.currentText() == w.model.labels[0] and w.terms.count() == w.model.n_terms
    assert w.formula.pixmap() is not None and not w.formula.pixmap().isNull()
    # every parameter a card; a card's value typed is the model's
    assert [k.name for k in w.tuner.cards] == [f"{T.label}.{nm}" for T in w.model.terms
                                                for nm in T.comp.param_names]
    lab = w.model.labels[-1]
    w.on_row_change(f"{lab}.c0", "Value", 7.5, True)
    assert w.model.start()[w.model.param_names.index(f"{lab}.c0")] == 7.5
    # Ctrl+Z here is the app's one history: the window's own steps come back
    win.undo()
    assert w.model.start()[w.model.param_names.index(f"{lab}.c0")] != 7.5
    win.undo()
    assert w.model.n_terms == n0
    win.redo()
    assert w.model.n_terms == n0 + 1
    # the selected term goes with Remove
    w.sel_term = lab
    w.remove_term()
    assert lab not in w.model.labels
    # a slide moves the value; the condition holds it (each term >= 0)
    name = w.tuner.cards[0].name
    w.on_row_change(name, "Slide", w.model.start()[0] + 1, False)
    w.on_row_change(name, "Slide", w.model.start()[0], True)
    assert not w.sliding
    W_ = w.model
    v, msg = w.violation(W_.set_values(W_.start() - 1e6))
    assert v > 0 and "below zero" in msg
    # dragging the curve: it passes through the pointer
    x0 = float(np.median(w.x))
    y0 = float(w.model.eval(w.model.start(), np.array([x0]))[0])
    w.begin_shape_drag((x0, y0), True)
    assert w.drag is not None and w.drag["kind"] == "shape"
    w.move_shape((x0, y0 + 5))
    w.end_drag()
    y1 = float(w.model.eval(w.model.start(), np.array([x0]))[0])
    assert abs(y1 - (y0 + 5)) < 1e-6
    # the diagnostics as tiles
    assert [it["k"] for it in w.diag.sections[0]["items"]] == ["RMSE", "Mean residual", "R²",
                                                                 "Free parameters", "Points"]
    assert w.compare_card.folded
    w.close()
    win.undo()                                     # a closed window's step is gone: no error
