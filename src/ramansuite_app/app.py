"""Start RamanSuite: the title card, the project question, the window
(RamanSuite.m, StartDialog.m, Splash.m)."""

from __future__ import annotations

import argparse
import sys
import time

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from . import prefs


def main(argv=None) -> int:
    """Start RamanSuite. Whatever goes wrong on the way is reported in
    RamanSuite's own window (why, and Report the problem as a GitHub issue),
    never as a bare traceback."""
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        return _start(argv)
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        from . import crash
        crash.fatal(e, show="--self-test" not in args)
        return 1


def _start(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ramansuite", description="RamanSuite")
    ap.add_argument("project", nargs="?", default="", help="a project folder to open")
    ap.add_argument("--new", action="store_true", help="make a new project in that folder")
    ap.add_argument("--no-start", action="store_true", help="do not ask for a project")
    ap.add_argument("--self-test", metavar="FILE", default="",
                    help="check this installation (no window shown) and write the result to FILE")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test(a.self_test)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("RamanSuite")
    app.setOrganizationName("RamanSuite")
    # a report of any failure, and of a last run that ended without closing
    from . import crash
    left = crash.install()
    app.aboutToQuit.connect(crash.clean_exit)
    from ramansuite.util import perf
    perf.apply()                    # the maths threads chosen under Hardware & speed
    from . import theme
    theme.apply(app)
    from .dialogs import Splash, StartDialog
    from .main_window import RESOURCES, MainWindow
    ic = RESOURCES / "RamanSuite_256.png"
    if ic.is_file():
        app.setWindowIcon(QIcon(str(ic)))

    how, folder = ("new" if a.new else "open", a.project) if a.project else ("none", "")
    card = None
    if not a.project and not a.no_start:
        (how, folder), card = StartDialog.ask()
        if how == "quit":                 # the start screen was closed
            return 0
        if how == "skip":
            how, folder = "none", ""
    if card is None:
        card = Splash()
        card.show()
        app.processEvents()
    t0 = time.monotonic()
    w = MainWindow(interactive=True, build_all=False)
    crash.attach(w)
    warm_up()
    # a new version is offered when there is one (in the background, once a day)
    from .updates import UpdateService
    w.updates = UpdateService(w)
    w.updates.start()
    if folder:
        if how == "new":
            w.new_project(folder)
        else:
            w.open_project(folder)
    else:
        w.recovery.take_lock()
    # the card stays up long enough to be read
    QTimer.singleShot(max(0, int(1800 - 1000 * (time.monotonic() - t0))),
                      lambda: (card.finish(w), w.show()))
    if left:
        QTimer.singleShot(2400, lambda: crash.offer(left))
    elif not prefs.get("TourSeen", False):
        QTimer.singleShot(2500, w.quick_tour)
    return app.exec()


def warm_up() -> None:
    """The slow first-time work, done in the background while the window is
    already in use, so no click waits for it:

    * matplotlib lists the computer's fonts the first time it runs (2 to 3 s;
      afterwards it reads the list it kept);
    * the web engine's library (about 190 MB, used by Report and Help) is read
      once, so the virus scanner's first look at it, and the disk, are done
      before Report is built.
    """
    import threading

    def run():
        try:
            import matplotlib.font_manager  # noqa: F401 (builds or reads the font list)
        except Exception:  # noqa: BLE001
            pass
        try:
            from pathlib import Path

            import PySide6
            f = Path(PySide6.__file__).parent / "Qt6WebEngineCore.dll"
            if f.is_file():
                with open(f, "rb") as h:
                    while h.read(8 << 20):
                        pass
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=run, name="warm-up", daemon=True).start()


def self_test(out: str) -> int:
    """Check an installation without showing anything: every stage builds, a
    small series is fitted, a figure drawn, the report page rendered by the
    web engine. Writes OK (or what failed) to OUT; returns 0 when all is well."""
    import os
    import tempfile
    import traceback
    from pathlib import Path

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    lines = []
    ok = True

    def step(name, fn):
        nonlocal ok
        t0 = time.monotonic()
        try:
            r = fn()
            lines.append(f"ok    {name}  ({time.monotonic() - t0:.1f} s){'  ' + r if isinstance(r, str) else ''}")
            return r
        except Exception:  # noqa: BLE001
            ok = False
            lines.append(f"FAIL  {name}\n" + traceback.format_exc())
            return None

    tmp = Path(tempfile.mkdtemp(prefix="ramansuite_selftest_"))
    os.environ["APPDATA"] = str(tmp / "settings")          # leave the user's settings alone
    os.environ["XDG_CONFIG_HOME"] = str(tmp / "settings")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    try:
        import numpy as np
        from ramansuite.spectrum import Spectrum
        from ramansuite.spectrum_set import SpectrumSet

        from .main_window import MainWindow

        w = step("window with every stage", lambda: MainWindow())
        x = np.linspace(150, 450, 301)
        sp = [Spectrum(x, 800 / (1 + 4 * ((x - 200 + t / 100) / 7) ** 2) + 40 + 0.5 * np.sin(x * 1.3) * np.cos(x * 0.21),
                       name=f"S_{t}K", meta={"Temperature": t}) for t in (10, 100, 200, 300)]
        if w is not None:
            step("data", lambda: w.session.adopt_raw(SpectrumSet(sp, name="selftest")))
            f = w.stages["fit"]
            step("auto-model", lambda: f.do_auto_model() or f"{w.session.model.n_terms} terms")
            R = step("fit one", lambda: f.do_fit())
            step("fit all", lambda: f"{f.do_fit_all().n_fitted} fitted")
            step("final", lambda: f.do_final_fit(confirm=False) and None)
            w.show_stage("peaks")
            w.show_stage("physics")

            def phys():
                R = w.stages["physics"].fit_klemens()
                if R is None:
                    raise RuntimeError("the Klemens fit did not run")
                return f"w0 = {R.p[0]:.2f}"

            step("physics", phys)
            fg = w.stages["figures"]
            step("figure", lambda: "drawn" if fg.draw() is not None else (_ for _ in ()).throw(
                RuntimeError(fg.message.text())))
            rp = w.stages["report"]
            w.show_stage("report")

            def report():
                from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: F401
                rp.write_draft(confirm=False, require_conditions=False)
                p = rp.page_file()
                return f"{len(rp.doc.Blocks)} blocks, {p.stat().st_size} bytes"

            step("report and web engine", report)
            if R is not None:
                lines.append(f"      R2 of the test fit {R.gof['R2']:.5f}")

            def close():
                # the window and its web views deleted while Qt still runs: deleted
                # later, as Python shuts down, Qt WebEngine crashes (seen on Linux)
                from PySide6.QtCore import QEvent
                w.close()
                w.deleteLater()
                QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
                app.processEvents()

            step("close", close)
    except Exception:  # noqa: BLE001
        ok = False
        lines.append("FAIL  start\n" + traceback.format_exc())
    lines.insert(0, ("OK" if ok else "FAILED") + f"  RamanSuite self-test, Python {sys.version.split()[0]}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
