"""Screenshots of the RamanSuite 2 window in the same states as
tools/shoot_matlab_ui.m takes of 1.3.0, the same synthetic series, the same
model, every stage, every tab, the windows, into design_ref/python, so the
two can be laid side by side (tests/test_ui_parity.py).

    uv run python tools/shoot_python_ui.py [--only 3_fit,4_peaks]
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
OUT = HERE.parent / "design_ref" / "python"


def series(folder: Path) -> None:
    """The series shoot_matlab_ui.m writes, number for number."""
    folder.mkdir(parents=True, exist_ok=True)
    x = np.linspace(150, 450, 301)
    for k, t in enumerate([10, 50, 100, 150, 200, 250, 300], start=1):
        u = 1.4387768775039337 * 200 / (2 * t)
        y = (800 / (1 + 4 * ((x - (201 - 1.2 * (1 + 2 / (np.exp(u) - 1)))) / (6 + 0.01 * t)) ** 2)
             + 400 / (1 + 4 * ((x - (330 - t / 100)) / (10 + t / 50)) ** 2) + 40
             + 2 * np.sin(x * 1.3 + k) * np.cos(x * 0.21))
        with open(folder / f"TFO_633nm_{t}K.txt", "w") as f:
            for a, b in zip(x, y):
                f.write(f"{a:.15g}\t{b:.15g}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated shot names")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    only = {s for s in a.only.split(",") if s}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.gettempdir()) / "rs_ui_ref_py"
    shutil.rmtree(work, ignore_errors=True)
    os.environ["APPDATA"] = str(work / "settings")          # a clean settings folder
    os.environ["XDG_CONFIG_HOME"] = str(work / "settings")
    data = work / "data"
    series(data)

    # offscreen, so nothing opens on the desktop; the Windows fonts, so text is drawn
    # a 1920 x 1080 screen: the default 800 x 600 one clamps the tool windows
    # (a relative path: Qt splits the platform's arguments at every ":")
    scr = Path("screen.json").resolve()
    scr.write_text('{"screens": [{"name": "S", "x": 0, "y": 0, "width": 1920, "height": 1080, '
                   '"logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}]}')
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen:configfile=screen.json")
    if sys.platform == "win32":
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from ramansuite_app import prefs, theme
    prefs.set("Theme", "sepia")
    prefs.set("TourSeen", True)
    theme.apply(app)
    from ramansuite_app.main_window import MainWindow
    w = MainWindow(interactive=False, build_all=True)
    w.show()
    w.resize(1360, 852)          # 1360 x 830 of window, as RamanApp opens, and the menu bar

    def settle(n=8):
        for _ in range(n):
            app.processEvents()

    def shot(name, widget=None):
        settle()
        if widget is None and w.size().height() != 852:
            w.resize(1360, 852)
            settle()
        if only and name not in only:
            return
        (widget or w).grab().save(str(out / f"{name}.png"))
        print("shot", name)

    w.new_project(str(work / "TFO"))
    settle()

    # ---- 1 Data, 2 Correct
    w.show_stage("data")
    d = w.stages["data"]
    d.folder.setText(str(data))
    d.do_scan()
    shot("1_data")
    w.show_stage("correct")
    shot("2_correct")

    # ---- 3 Fit: a linear background and two Lorentzians seeded at 200 and 330
    w.show_stage("fit")
    f = w.stages["fit"]
    from ramansuite.fit import seed_peak
    from ramansuite.model.library import get
    f.add_term("linear")
    M = w.session.model
    shape = get("lorentzian")
    for c0 in (200, 330):
        p0, lb, ub = seed_peak(shape, c0, 700, 8)
        M = M.add(shape, p0=p0, lower=lb, upper=ub)
    w.session.model = M
    f.do_fit()
    shot("3_fit")
    names = ["3b_fit_options", "3c_fit_batch", "3d_fit_results", "3e_fit_snapshots"]
    for k, n in enumerate(names, start=1):
        if k < getattr(f, "tabs", None).count() if hasattr(f, "tabs") else 0:
            f.tabs.setCurrentIndex(k)
            shot(n)
    if hasattr(f, "tabs"):
        f.tabs.setCurrentIndex(0)
    f.do_fit_all()
    f.do_final_fit(confirm=False)

    # ---- 4 Peaks
    p = w.stages["peaks"]
    p.do_track()
    w.show_stage("peaks")
    shot("4_peaks")

    # ---- 5 Physics, its three tabs
    w.show_stage("physics")
    ph = w.stages["physics"]
    ph.full_range()
    ph.fit_klemens()
    shot("5_physics")
    ph.tabs.setCurrentIndex(1)
    shot("5b_physics_weight")
    ph.tabs.setCurrentIndex(2)
    shot("5c_physics_analysis")
    ph.tabs.setCurrentIndex(0)

    # ---- 6 Figures, its tabs
    w.show_stage("figures")
    fg = w.stages["figures"]
    fg.draw()
    shot("6_figures")
    for k in range(1, fg.tabs.count()):
        fg.tabs.setCurrentIndex(k)
        shot(f"6{chr(ord('a') + k)}_figures_tab{k + 1}")
    fg.tabs.setCurrentIndex(0)

    # ---- 7 Report, its tabs
    w.show_stage("report")
    rp = w.stages["report"]
    try:
        rp.write_draft(confirm=False)       # as 1.3.0 does it: refused while the conditions are not filled
    except Exception as e:  # noqa: BLE001
        print("draft:", e)
    settle(40)
    shot("7_report")
    for k in range(1, rp.tabs.count()):
        rp.tabs.setCurrentIndex(k)
        settle(20)
        shot(f"7{chr(ord('a') + k)}_report_tab{k + 1}")
    rp.tabs.setCurrentIndex(0)

    # ---- the windows
    w.show_stage("fit")

    def window(name, open_fn):
        if only and name not in only:
            return
        before = set(QApplication.topLevelWidgets())
        grabbed = []

        def grab_modal():
            m = QApplication.activeModalWidget()
            if m is not None:
                settle(20)
                m.grab().save(str(out / f"{name}.png"))
                grabbed.append(m)
                m.close()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(grab_modal)
        timer.start(600)
        try:
            r = open_fn()
            timer.stop()                 # a window that did not wait: no stray grab of the next one
            if grabbed:
                print("shot", name)
                return
        except Exception as e:  # noqa: BLE001
            print(name, "failed:", e)
            return
        settle(20)
        new = [x for x in QApplication.topLevelWidgets() if x not in before and x.isVisible()]
        win = r if hasattr(r, "grab") and r is not w else (new[0] if new else None)
        if win is None:
            print(name, ": no window")
            return
        win.grab().save(str(out / f"{name}.png"))
        print("shot", name)
        win.close()

    if not w.session.snapshots:
        f.snapshot_now("Auto model")
    window("w_snapshots", f.show_snapshots)
    window("w_background", f.show_background_model)
    window("w_params", f.undock_params)
    window("w_fittree", f.show_fit_tree)
    window("w_settings", w.show_settings)
    window("w_hardware", w.show_performance)
    window("w_conditions", d.show_conditions)
    window("w_rules", d.show_rules)
    window("w_log", w.show_events)
    window("w_help", lambda: w.show_help("fit"))
    w.close()
    print("screenshots in", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
