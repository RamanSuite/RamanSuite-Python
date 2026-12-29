"""The Figures stage's MATLAB features added for parity (FiguresStage.m,
studio.m, drawShape.m): combining saved figures, shapes and their menus, the
text box window and its menu, marker fill and edge, and figure templates."""

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_app_tools import folder, isolated_settings, scan, win  # noqa: E402,F401


def _texts(menu):
    out = []
    for a in menu.actions():
        if a.isSeparator():
            continue
        out.append(a.text())
        if a.menu() is not None:
            out += ["  " + t for t in _texts(a.menu())]
    return out


def _figures(win, folder, tmp_path):
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    win.show_stage("figures")
    f = win.stages["figures"]
    f.pick_every(1)
    f.draw()
    return f


def test_shapes_and_their_menu(win, folder, tmp_path):
    f = _figures(win, folder, tmp_path)
    assert [f.shape_button.itemText(i) for i in range(f.shape_button.count())] == \
        ["Add shape...", "Arrow", "Double arrow", "Line", "Rectangle", "Ellipse"]
    f.shape_button.setCurrentIndex(1)                      # picking one draws it
    assert f.shape_button.currentIndex() == 0 and len(f.shapes) == 1 and f.shapes[0]["type"] == "arrow"
    ax = f.main_axes()
    assert any(str(a.get_gid()) == "rs:shape1" for a in ax.patches)
    m = _texts(f.shape_menu(0))
    assert m[:1] == ["Colour..."] and "Thickness" in m and "  2 pt" in m and "Line" in m
    assert "Point the other way" in m and m[-1] == "Remove" and "Fill" not in m
    S = dict(f.shapes[0])
    f.flip_shape(0)
    assert (f.shapes[0]["x1"], f.shapes[0]["y1"]) == (S["x2"], S["y2"])
    f.set_shape(0, "width", 3)
    assert f.shape_width(0) == 3
    f.add_shape("rectangle")
    assert "Fill" in _texts(f.shape_menu(1)) and "  A colour (see-through)..." in _texts(f.shape_menu(1))
    f.set_shape(1, "fill", (0.9, 0.2, 0.2))
    f.remove_shape(0)
    assert len(f.shapes) == 1 and f.shapes[0]["type"] == "rectangle"
    # in the spec, so the export draws them too
    assert f.figure_spec()["labels"]["Shapes"] == f.shapes


def test_text_boxes_and_their_menu(win, folder, tmp_path):
    f = _figures(win, folder, tmp_path)
    f.add_note("A_{1g}", framed=True, angle=0)
    assert f.notes[0]["box"] and f.notes[0]["angle"] == 0
    assert _texts(f.note_menu(0)) == ["Rotate 90° anticlockwise", "Rotate 90° clockwise", "Angle...", "Upright",
                                      "Edit text...", "Box around it", "Remove"]
    f.turn_note(0, 90)
    assert f.notes[0]["angle"] == 90
    t = [x for x in f.main_axes().texts if x.get_gid() == "rs:note1"][0]
    assert t.get_rotation() == 90
    f.turn_note(0, 180)
    assert f.notes[0]["angle"] == -90
    f.set_note(0, "angle", 0.0)
    d = f.ask_text(0)                                      # the window, editing note 1
    assert d.windowTitle() == "Text box"
    f.label_moved("rs:note1", None)                        # Remove (or a double-click)
    assert f.notes == []


def test_marker_fill_edge_and_templates(win, folder, tmp_path):
    f = _figures(win, folder, tmp_path)
    from ramansuite_app import widgets as W
    W.set_combo(f.marker, "o")
    W.set_combo(f.marker_face, "none")
    W.set_combo(f.marker_edge, "color")
    f.marker_edge_color.rgb = (0.1, 0.2, 0.3)
    f.draw()
    ln = [h for h in f.main_axes().get_lines() if h.get_marker() == "o"][0]
    assert ln.get_markerfacecolor() == "none"
    assert np.allclose(ln.get_markeredgecolor()[:3], (0.1, 0.2, 0.3))
    from ramansuite.figures.studio import marker_colours
    assert marker_colours((1, 0, 0), dict(MarkerFace="line"), hollow=True)["markerfacecolor"] == "none"
    # a template keeps the tab, and brings it back
    f.font_size.setValue(17)
    f.save_template("Mine")
    assert "Template: Mine" in [f.preset.itemText(i) for i in range(f.preset.count())]
    assert f.preset.itemText(f.preset.count() - 1) == "Remove a template..."
    f.font_size.setValue(9)
    W.set_combo(f.marker_face, "line")
    f.apply_template("Mine")
    assert f.font_size.value() == 17 and f.marker_face.currentData() == "none"
    f.forget_template(["Mine"])
    assert "Template: Mine" not in [f.preset.itemText(i) for i in range(f.preset.count())]


def test_combine_saved_figures(win, folder, tmp_path):
    f = _figures(win, folder, tmp_path)
    f.fmts["FIG"].setChecked(True)
    a = f.export(name="one")
    W_ = win.stages["figures"]
    from ramansuite_app import widgets as W
    W.set_combo(f.layout_, "stack")
    b = f.export(name="two")
    assert (a.parent / "one.mplfig").is_file() and (b.parent / "two.mplfig").is_file()
    W.set_combo(f.kind, "combine")
    assert f.combine_w.isVisibleTo(f) and f.combine.rowCount() == 2
    assert [f.layout_.itemText(i) for i in range(f.layout_.count())] == \
        ["Side by side", "One above the other", "A grid"]
    for r in range(2):
        f.combine.cellWidget(r, 0).setChecked(True)
    W.set_combo(f.combine.cellWidget(1, 2), "inset")
    out = f.draw()
    assert out is not None and len(out["axes"]) == 2
    assert list(out["data"]["As"]) == ["panel (a)", "inset in (a)"]
    assert f.default_name() == "combined"
    W_.fill_combine()                                      # kept what was set
    assert f.combine.cellWidget(1, 2).currentText() == "inset"


def test_project_window_and_archive(win, folder, tmp_path):
    scan(win, folder)
    win.new_project(str(tmp_path / "proj"))
    w = win.show_structure()
    assert w.windowTitle() == "Project structure"
    top = w.tree.topLevelItem(0)
    assert top.text(0) == "proj" and top.childCount() > 0
    names = [top.child(i).text(0).split("  ·  ")[0] for i in range(top.childCount())]
    assert "01 Raw Data" in names
    w.tree.setCurrentItem(top.child(names.index("01 Raw Data")))
    assert w.right.title_label.text() == "01 Raw Data"
    assert [it["k"] for it in w.info.sections[0]["items"]] == ["Files", "Subfolders", "Size", "Last change",
                                                              "Settings"]
    a = w.show_archives()
    assert a.windowTitle() == "Archive"
    a.close()
    w.close()


def test_report_bibtex(win, folder, tmp_path):
    scan(win, folder)
    win.show_stage("report")
    r = win.stages["report"]
    from ramansuite.report import Document
    bib = tmp_path / "refs.bib"
    bib.write_text("@article{k1, author={Doe, J.}, title={A}, journal={PRB}, year={2020}}\n"
                   "@book{k2, author={Roe, R.}, title={B}, publisher={Wiley}, year={2010}}\n", encoding="utf-8")
    r.doc, k = r.doc.add("references")
    r.sel = k
    r.refresh_editor()
    assert not r.bib_btn.isHidden() and r.lab_image.text() == "BibTeX"
    assert all(b.isHidden() for b in r.fig_btns)
    assert r.load_bib(str(bib)) == 2
    assert "@article{k1" in r.doc.Blocks[k]["Text"]
    d = Document()
    d, _ = d.add("text", text=r"First \cite{k2}, then \cite{k1, k2}.")
    d, _ = d.add("references", text=bib.read_text(encoding="utf-8"))
    c = d.citations()
    assert c["keys"] == ["k2", "k1"] and c["entries"][0]["text"] == "R. Roe, B, Wiley (2010)."
    assert '<span class="cite">[2, 1]</span>' in d.to_html(page=False)
    assert r"\bibliography{references}" in d.to_latex() and d.bibtex().startswith("@article{k1")


def test_what_was_varied(win, folder):
    scan(win, folder)
    from ramansuite_app.dialogs import VariableDialog
    d = VariableDialog(win, "Temperature")
    assert d.windowTitle() == "What was varied"
    assert d.text.text() == "K" and d.where.currentData() == "before"
    assert list(d.t.df["Value"]) == [10, 50, 100, 150, 200, 250, 300]
    assert d.note.text() == "7 of 7 spectra have a value."
    d.where.setCurrentIndex(2)                 # is not in the names: the values typed by hand stay
    assert np.isfinite(d.t.df["Value"]).all() and d.regex.text() == ""
    from ramansuite_app import widgets as W
    W.set_combo(d.var_box, "custom")
    d.name.setText("My strain")
    d.done_()
    assert d.var == "My_strain" and list(d.values().columns) == ["Name", "My_strain"]


def test_start_screen_browses_in_its_page(tmp_path, monkeypatch):
    from ramansuite_app.start import StartDialog
    d = StartDialog()
    (tmp_path / "a").mkdir()
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "project.json").write_text("{}", encoding="utf-8")
    d.decide("new", "")
    assert d.main_stack.currentIndex() == 1 and d.br_title.text() == "New project: choose or make its folder"
    d.list_folder(str(tmp_path))
    names = [d.br_list.item(i).text().split("\n")[0] for i in range(d.br_list.count())]
    assert names == ["a", "proj"] and "already a RamanSuite project" in d.br_list.item(1).text()
    d.make_folder("made")
    assert (tmp_path / "made").is_dir() and d.br_here.endswith("made")
    d.pick(d.br_here)
    assert d.choice == ("new", str(tmp_path / "made")) and d.decided
    d.close()
    e = StartDialog()
    e.decide("open", "")
    assert e.br_go.text() == "Open this folder"
    e.end_browse()
    assert e.main_stack.currentIndex() == 0
    e.close()


def test_quick_tour_walks_the_stages(win):
    win.quick_tour()
    t = win.tour
    assert t.tl.text() == "Welcome to RamanSuite" and t.kl.text() == "1 OF 9" and not t.back.isVisible()
    t.go_next()
    assert win.stage == "data" and t.tl.text() == "1  Data"
    for _ in range(7):
        t.go_next()
    assert t.next.text() == "Done"
    t.close()


def test_physics_copy_export_correlation(win, folder, tmp_path):
    from test_app_tools import fitted
    fitted(win, folder, tmp_path)
    win.show_stage("physics")
    ph = win.stages["physics"]
    ph.copy_result()
    assert win.session.events[-1].text == "Nothing on this tab to copy yet."
    assert ph.fit_klemens() is not None
    D, P = ph.copy_tables()
    assert len(D) > 3 and any(c.startswith("fit ") for c in D.columns) and P[0].columns[0] == "Fit"
    ph.copy_result()
    assert win.session.events[-1].text.startswith("Copied ")
    out = tmp_path / "out"
    out.mkdir()
    ph.export(str(out))
    assert any(f.name.endswith("_parameters.csv") for f in out.iterdir())
    w = ph.show_correlation()
    assert w.windowTitle() == "Parameter correlations"
    w.close()
    wt = ph.weight_tab
    wt.refresh_vars()
    items = [wt.var.itemText(i) for i in range(wt.var.count())]
    assert items[-1] == "Your own variable..." and any("(not set)" in s for s in items)
    assert wt.var.currentData() == "Temperature"
