"""The pictures of the help pages (resources/help/images), taken from this
application as it is now: a demo series like the one the help describes
(TbFeO3, ten temperatures from 11 to 300 K, three phonons that soften as it
warms), carried through every stage. Run it after the interface changes,
then tools/build_guide.py for the PDF.

    uv run python tools/make_help_shots.py [--out folder] [--only stage_fit,overview]

With --website FOLDER the website's screenshots are made instead: the light
theme, WebP, under the names the site uses (1_data.webp ... 7_report.webp, and
the Background tool and Snapshots windows), into FOLDER (its assets/screens).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src" / "ramansuite_app" / "resources" / "help" / "images"
TEMPS = [11, 25, 50, 75, 100, 125, 150, 200, 250, 300]


def series(folder: Path) -> None:
    """Ten spectra, 100 to 560 cm-1: phonons near 220, 345 and 450 cm-1 that
    shift and broaden with temperature (three-phonon decay), on a weak sloping
    background, with counting noise."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    x = np.linspace(100, 560, 921)
    phonons = [(224, 2.2, 9, 2600), (348, 1.6, 4.5, 1900), (452, 1.9, 6, 1500)]
    for t in TEMPS:
        y = 300 + 0.25 * (560 - x)
        for c0, C, w0, a in phonons:
            u = 1.4387768775039337 * c0 / (2 * t)
            nb = 1 + 2 / np.expm1(u)
            c = c0 - C * nb
            w = w0 * (0.6 + 0.4 * nb)
            amp = a * (1.0 if c0 != 348 else 0.55 + 0.45 * np.exp(-t / 120))
            y = y + amp / (1 + 4 * ((x - c) / w) ** 2)
        y = y + rng.normal(0, 1, x.size) * np.sqrt(np.maximum(y, 1)) * 0.6
        with open(folder / f"TFO_633nm_{t}K.txt", "w") as f:
            for a_, b_ in zip(x, y):
                f.write(f"{a_:.6f}\t{b_:.4f}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", default="")
    ap.add_argument("--website", default="", help="the website's assets/screens folder")
    a = ap.parse_args(argv)
    web = Path(a.website) if a.website else None
    out = web or Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = {s for s in a.only.split(",") if s}

    # a folder with no one's name in its path: it shows in the pictures
    work = Path(os.environ.get("PUBLIC", tempfile.gettempdir())) / "RamanSuite demo"
    shutil.rmtree(work, ignore_errors=True)
    os.environ["APPDATA"] = str(work / "settings")
    os.environ["XDG_CONFIG_HOME"] = str(work / "settings")
    data = work / "Raman" / "TbFeO3 series"
    series(data)

    # offscreen, so nothing opens on the desktop, on a 1920 x 1080 screen (the default
    # 800 x 600 one squeezes the windows), with the system's fonts so text is drawn;
    # a relative path, since Qt splits the platform's arguments at every ":"
    # the website's pictures at twice the pixels (sharp when scaled, and on high-resolution screens)
    dpr = 2 if web else 1
    Path("screen.json").write_text('{"screens": [{"name": "S", "x": 0, "y": 0, "width": %d, '
                                   '"height": %d, "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}]}'
                                   % (1920 * dpr, 1080 * dpr))     # as much room at double scale
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen:configfile=screen.json")
    if web:
        os.environ["QT_SCALE_FACTOR"] = "2"          # every grab at twice the pixels
    if sys.platform == "win32":
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from ramansuite_app import prefs, theme
    prefs.set("Theme", "light")
    prefs.set("TourSeen", True)
    theme.apply(app)
    from ramansuite_app.main_window import MainWindow
    w = MainWindow(interactive=False, build_all=True)
    w.resize(1360, 852)
    w.show()

    def settle(n=10):
        for _ in range(n):
            app.processEvents()

    def wait_s(sec):
        import time
        end = time.time() + sec
        while time.time() < end:
            app.processEvents()

    def shot(name, widget=None, wait=10, screen=False):
        settle(wait)
        if only and name not in only:
            return
        pm = (widget or w).grab()
        if screen:
            web_into(pm)
        if web is None and (pm.devicePixelRatio() != 1 or pm.width() > 1360):
            pm = pm.scaledToWidth(1360, Qt.SmoothTransformation)
        save(pm, name)

    # the website's names for the pictures it shows
    WEB = {"stage_data": "1_data", "stage_correct": "2_correct", "stage_fit": "3_fit",
           "stage_peaks": "4_peaks", "stage_physics": "5_physics", "stage_figures": "6_figures",
           "stage_report": "7_report", "w_background": "w_background", "w_snapshots": "w_snapshots"}

    def save(pm, name):
        if web is None:
            if not name.startswith("w_"):
                pm.save(str(out / f"{name}.png"))
                print("shot", name)
            return
        if name in WEB:
            pm.save(str(out / f"{WEB[name]}.webp"), "WEBP", 90)
            print("shot", WEB[name])

    def web_into(pm):
        """The report's page preview, which a grab cannot draw (the web view
        draws on the graphics card): the same page printed by the browser in
        headless mode, at the preview's size and zoom, painted where it sits."""
        import subprocess
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QPainter, QPixmap
        from ramansuite.report.publish import find_browser
        rp = w.stages["report"]
        v = rp.view
        exe = find_browser()
        if v is None or not exe or not v.isVisible():
            return
        page = rp.page_file()
        z = max(0.4, min(1.0, (v.width() - 24) / 840))
        png = work / "preview.png"
        png.unlink(missing_ok=True)
        subprocess.run([exe, "--headless", "--disable-gpu", "--hide-scrollbars",
                        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=8000",
                        f"--force-device-scale-factor={z * pm.devicePixelRatio():.4f}",
                        f"--window-size={int(v.width() / z)},{int(v.height() / z)}",
                        f"--screenshot={png}", page.as_uri()], timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        from ramansuite.report.publish import wait_for_file
        if not wait_for_file(png):
            return
        at = v.mapTo(w, QPoint(0, 0))
        p = QPainter(pm)
        from PySide6.QtCore import QRect
        p.drawPixmap(QRect(at.x(), at.y(), v.width(), v.height()), QPixmap(str(png)))   # logical place, full pixels
        p.end()

    def window(name, open_fn):
        """A window the app opens: grabbed whether it waits (modal) or not."""
        if only and name not in only:
            return
        before = set(QApplication.topLevelWidgets())
        grabbed = []

        def grab_modal():
            m = QApplication.activeModalWidget()
            if m is not None:
                settle(20)
                save(m.grab(), name)
                grabbed.append(m)
                m.close()
        t = QTimer()
        t.setSingleShot(True)
        t.timeout.connect(grab_modal)
        t.start(700)
        r = open_fn()
        t.stop()
        if grabbed:
            print("shot", name)
            return
        settle(20)
        new = [x for x in QApplication.topLevelWidgets() if x not in before and x.isVisible()]
        win = r if hasattr(r, "grab") and r is not w else (new[0] if new else None)
        if win is None:
            print(name, ": no window")
            return
        save(win.grab(), name)
        win.close()

    w.new_project(str(work / "TbFeO3 demo"))
    settle()
    s = w.session

    # ---- 1 Data
    w.show_stage("data")
    d = w.stages["data"]
    d.folder.setText(str(data))
    d.do_scan()
    # the picture shows the folder by its own name, not where it sits on this computer
    d.folder.setText(data.name)
    d.folder.setCursorPosition(0)
    W_ = __import__("ramansuite_app.widgets", fromlist=["set_combo"])
    W_.set_combo(d.colorby, "Temperature")
    shot("stage_data")
    import pandas as pd
    from ramansuite_app.session import REPORT_FIELDS
    vals = {"Sample": "TbFeO3 single crystal", "Instrument": "Horiba LabRAM HR Evolution",
            "Laser wavelength (nm)": "633", "Laser power (mW)": "1", "Grating (lines/mm)": "1800",
            "Objective": "50x long working distance", "Acquisition time (s)": "120", "Accumulations": "3",
            "Cryostat / sample environment": "Closed-cycle helium cryostat, 10 to 300 K"}
    s.conditions = pd.DataFrame({"Field": list(REPORT_FIELDS),
                                 "Value": [vals.get(f, "given") for f in REPORT_FIELDS]})
    window("conditions", d.show_conditions)

    # ---- 2 Correct: a baseline taken off, before and after
    w.show_stage("correct")
    c = w.stages["correct"]
    c.seq.rows["baseline"][1].setChecked(True)
    c.select_step("baseline")
    try:
        c.do_correct()
    except Exception as e:  # noqa: BLE001
        print("correct:", e)
    shot("stage_correct")

    # ---- 3 Fit: three Lorentzians on a linear background
    w.show_stage("fit")
    f = w.stages["fit"]
    from ramansuite.fit import seed_peak
    from ramansuite.model.library import get
    f.add_term("linear")
    M = s.model
    shape = get("lorentzian")
    for c0, h, wd in ((222, 2600, 9), (347, 1500, 5), (450, 1500, 6)):
        p0, lb, ub = seed_peak(shape, c0, h, wd)
        M = M.add(shape, p0=p0, lower=lb, upper=ub)
    s.model = M
    f.do_fit()
    shot("stage_fit")
    shot("overview")
    if web is not None:                     # two of the Fit stage's windows, for the website
        f.snapshot_now("Three Lorentzians")
        window("w_snapshots", f.show_snapshots)
        window("w_background", f.show_background_model)
    f.do_fit_all()
    f.do_final_fit(confirm=False)

    # ---- 4 Peaks: every phonon against temperature
    p = w.stages["peaks"]
    p.do_track()
    w.show_stage("peaks")
    p.term.setCurrentIndex(max(0, p.term.findData(s.tracks.terms[0])))
    p.refresh_plot()
    shot("stage_peaks")

    # ---- 5 Physics: 3-phonon and 3 + 4-phonon, compared
    w.show_stage("physics")
    ph = w.stages["physics"]
    W_.set_combo(ph.model, "both")
    ph.full_range()
    ph.fit_klemens()
    shot("stage_physics")
    ph.tabs.setCurrentIndex(1)
    wt = ph.weight_tab
    wt.table.set_frame(wt.table.df.iloc[0:0], editable=list(wt.table.df.columns))
    wt.add_region("220 mode", 195, 250)
    wt.add_region("345 mode", 330, 365)
    try:
        wt.integrate()
    except Exception as e:  # noqa: BLE001
        print("weight:", e)
    shot("physics_weight")
    ph.tabs.setCurrentIndex(2)
    shot("physics_analysis")
    ph.tabs.setCurrentIndex(0)

    # ---- 6 Figures
    w.show_stage("figures")
    fg = w.stages["figures"]
    W_.set_combo(fg.kind, "spectra")
    W_.set_combo(fg.layout_, "stack")
    W_.set_combo(fg.color_by, "Temperature")
    fg.draw()
    shot("stage_figures")
    W_.set_combo(fg.kind, "peaks")
    settle()
    fg.peak_list.selectAll()
    W_.set_combo(fg.layout_, "subplots")
    fg.draw()
    shot("figures_peaks")
    W_.set_combo(fg.kind, "spectra")
    W_.set_combo(fg.layout_, "stack")
    fg.draw()
    fg.tabs.setCurrentIndex(2)
    shot("figures_style")
    fg.tabs.setCurrentIndex(5)
    shot("figures_more")
    fg.tabs.setCurrentIndex(0)
    W_.set_combo(fg.kind, "script")
    fg.draw()
    shot("figures_script")
    W_.set_combo(fg.kind, "spectra")

    # ---- 7 Report: the draft as an article, its LaTeX, as a magazine feature
    w.show_stage("report")
    rp = w.stages["report"]
    rp.write_draft(confirm=False)
    settle(60)
    shot("stage_report", wait=60, screen=True)
    rp.tabs.setCurrentIndex(2)
    shot("report_latex", wait=40, screen=True)
    rp.tabs.setCurrentIndex(0)
    W_.set_combo(rp.style, "magazine")
    rp.refresh_preview()
    shot("report_magazine", wait=80, screen=True)

    # ---- the windows
    window("hardware", w.show_performance)
    w.close()
    print("pictures in", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
