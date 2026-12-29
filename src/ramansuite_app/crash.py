"""When RamanSuite fails: a report of what happened and why, kept on disk and
offered to be sent.

Three kinds of failure are caught:

* a Python error nobody handled (a bug in a button's action, say): the
  window stays open; the error, where it happened and the last things done
  are written to a report, and a dialog offers to show or send it.
* the program killed from inside (a crash in Qt or another library):
  faulthandler writes the Python stack of every thread at that moment to
  native.log, which survives the crash.
* the program gone without closing (a crash, killed, power cut): a marker
  written at start and removed at a clean exit is still there next time, so
  the next start makes the report from what the last run left and offers it.

Everything lives in <settings>/crash: running.json (the marker), last_run.log
(the messages of the run, written as they happen), native.log, and one
crash_YYYYmmdd_HHMMSS.txt per report.
"""

from __future__ import annotations

import faulthandler
import json
import os
import platform
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

_log = None             # last_run.log, open for the whole run
_native = None          # native.log, held open for faulthandler
_shown: set = set()     # errors already put in front of the user this run
_window = None          # the main window, once there is one


def folder() -> Path:
    from ramansuite.util.perf import settings_folder
    f = settings_folder() / "crash"
    f.mkdir(parents=True, exist_ok=True)
    return f


def _version() -> str:
    try:
        from .session import VERSION
        return VERSION
    except Exception:  # noqa: BLE001
        return "?"


def system_text() -> str:
    """The version, the system and the memory: what a report always says."""
    lines = [f"RamanSuite {_version()}",
             f"Python {platform.python_version()} on {platform.platform()}"]
    try:
        import PySide6
        lines.append(f"Qt for Python {PySide6.__version__}")
    except Exception:  # noqa: BLE001
        pass
    mem = memory_text()
    if mem:
        lines.append(mem)
    return "\n".join(lines)


def memory_text() -> str:
    """Physical memory and what is free of it (Windows), or ""."""
    if sys.platform != "win32":
        return ""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("pagetotal", ctypes.c_ulonglong), ("pageavail", ctypes.c_ulonglong),
                        ("vtotal", ctypes.c_ulonglong), ("vavail", ctypes.c_ulonglong),
                        ("ext", ctypes.c_ulonglong)]
        m = MS()
        m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        gb = 1024 ** 3
        return (f"Memory: {m.avail / gb:.1f} GB free of {m.total / gb:.1f} GB "
                f"(page file {m.pageavail / gb:.1f} GB free of {m.pagetotal / gb:.1f} GB)")
    except Exception:  # noqa: BLE001
        return ""


# -----------------------------------------------------------------------------
#  The run
# -----------------------------------------------------------------------------
def install() -> dict | None:
    """Watch this run. Returns what the last run left if it did not close
    cleanly (offer it with offer_last()), else None."""
    global _log, _native
    f = folder()
    left = _left_by_last_run(f)
    try:
        _log = open(f / "last_run.log", "w", encoding="utf-8", buffering=1)
    except OSError:
        _log = None
    try:
        _native = open(f / "native.log", "w", encoding="utf-8")
        faulthandler.enable(file=_native, all_threads=True)
    except (OSError, RuntimeError):
        _native = None
    try:
        (f / "running.json").write_text(json.dumps(dict(
            pid=os.getpid(), started=datetime.now().isoformat(timespec="seconds"),
            version=_version(), memory=memory_text())), encoding="utf-8")
    except OSError:
        pass
    sys.excepthook = _on_error
    threading.excepthook = lambda a: _on_error(a.exc_type, a.exc_value, a.exc_traceback)
    return left


def attach(window) -> None:
    """The main window: its messages go to last_run.log as they are said."""
    global _window
    _window = window


def note(text: str) -> None:
    """One message of the run, kept on disk at once (it outlives a crash)."""
    if _log is not None:
        try:
            _log.write(f"{datetime.now():%H:%M:%S}  {text}\n")
        except (OSError, ValueError):
            pass


def clean_exit() -> None:
    """A clean close: the marker goes, so the next start reports nothing."""
    try:
        faulthandler.disable()
    except Exception:  # noqa: BLE001
        pass
    for h in (_native, _log):
        try:
            if h is not None:
                h.close()
        except OSError:
            pass
    try:
        (folder() / "running.json").unlink(missing_ok=True)
    except OSError:
        pass


def _left_by_last_run(f: Path) -> dict | None:
    marker = f / "running.json"
    if not marker.is_file():
        return None
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    # the list of loaded modules faulthandler adds says nothing about why
    native = "\n".join(ln for ln in _read(f / "native.log").splitlines()
                       if not ln.startswith("Extension modules"))
    last = _read(f / "last_run.log")
    marker.unlink(missing_ok=True)
    why = explain_native(native) if native.strip() else (
        "No error was recorded before it closed. It may have been ended from outside (Task Manager, "
        "a shut down, a power cut), or Windows may have stopped it when the computer ran out of memory.")
    text = "\n\n".join([
        "RamanSuite closed without being closed.",
        f"Started {info.get('started', '?')}, version {info.get('version', '?')}. "
        f"At start: {info.get('memory', '') or 'memory not known'}.",
        "Likely cause\n" + why,
        "What it was doing (stack of every thread when it stopped)\n" + (native.strip() or "(nothing recorded)"),
        "The last messages\n" + "\n".join(last.strip().splitlines()[-40:]),
        "This computer now\n" + system_text()])
    path = _write_report(text)
    return dict(text=text, path=path, why=why)


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def explain_native(native: str) -> str:
    """A plain reading of faulthandler's dump: what kind of failure, and in
    which part of RamanSuite."""
    kind = "The program failed inside a library it uses."
    if "access violation" in native.lower() or "segmentation fault" in native.lower():
        kind = ("The program read memory it did not own (an access violation) inside a library it uses, "
                "often Qt drawing a window or a plot.")
    elif "stack overflow" in native.lower():
        kind = "The program ran out of stack (a function calling itself without end)."
    elif "aborted" in native.lower() or "abort" in native.lower():
        kind = "A library stopped the program on purpose (abort), having found itself in a bad state."
    where = ""
    for line in native.splitlines():
        s = line.strip()
        if s.startswith("File ") and ("ramansuite" in s.lower()):
            where = s
            break
    if where:
        kind += f" The last RamanSuite code running: {where}."
    mem = memory_text()
    if mem:
        kind += f" {mem}."
    return kind


# -----------------------------------------------------------------------------
#  An error nobody handled
# -----------------------------------------------------------------------------
def _on_error(etype, value, tb) -> None:
    if etype is KeyboardInterrupt:
        sys.__excepthook__(etype, value, tb)
        return
    trace = "".join(traceback.format_exception(etype, value, tb))
    sys.stderr.write(trace)
    where = ""
    for fr in reversed(traceback.extract_tb(tb)):
        if "ramansuite" in fr.filename.lower():
            where = f"{Path(fr.filename).name}, line {fr.lineno}, in {fr.name}"
            break
    last = ""
    try:
        if _window is not None:
            last = "\n".join(f"{e.when:%H:%M:%S}  {e.text}" for e in _window.session.events[-25:])
    except Exception:  # noqa: BLE001
        pass
    why = f"{etype.__name__}: {value}" + (f"\nIn {where}." if where else "")
    text = "\n\n".join([
        "An error in RamanSuite that nothing caught. The window stayed open; what was being done "
        "did not finish.",
        "Why\n" + why,
        "Where (the full trace)\n" + trace.strip(),
        "The last messages\n" + (last or "(none)"),
        "This computer\n" + system_text()])
    path = _write_report(text)
    note(f"ERROR {etype.__name__}: {value}  (report: {path.name if path else 'not written'})")
    key = (etype.__name__, where)
    if key in _shown:
        return
    _shown.add(key)
    try:
        offer(dict(text=text, path=path, why=why), title="Something went wrong",
              lead="An error stopped what was being done. RamanSuite is still running; save your work "
                   "to be safe. Please report it: Report the problem opens a GitHub issue with the "
                   "details filled in, for you to read and submit.")
    except Exception:  # noqa: BLE001
        pass


def fatal(e: BaseException, show: bool = True) -> None:
    """RamanSuite could not start or stopped with an error: the report
    written, and offered (Report the problem opens a GitHub issue)."""
    trace = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    sys.stderr.write(trace)
    why = f"{type(e).__name__}: {e}"
    text = "\n\n".join(["RamanSuite stopped with an error.", "Why\n" + why,
                        "Where (the full trace)\n" + trace.strip(), "This computer\n" + system_text()])
    path = _write_report(text)
    note(f"FATAL {why}")
    if not show:
        return
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv[:1])  # noqa: F841 (the window needs one)
        offer(dict(text=text, path=path, why=why), title="RamanSuite stopped",
              lead="RamanSuite stopped because of an error. Please report it, so it can be fixed: "
                   "Report the problem opens a GitHub issue with the details filled in, for you to "
                   "read and submit.")
    except Exception:  # noqa: BLE001
        pass


def _write_report(text: str) -> Path | None:
    try:
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        p = folder() / f"crash_{stamp}.txt"
        k = 2
        while p.exists():                              # two in one second: both kept
            p = folder() / f"crash_{stamp}_{k}.txt"
            k += 1
        p.write_text(text + "\n", encoding="utf-8")
        old = sorted(folder().glob("crash_*.txt"))[:-20]      # keep the last twenty
        for o in old:
            o.unlink(missing_ok=True)
        return p
    except OSError:
        return None


# -----------------------------------------------------------------------------
#  Putting a report in front of the user
# -----------------------------------------------------------------------------
def offer(report: dict, *, title: str = "RamanSuite closed unexpectedly", lead: str = "") -> None:
    """Why, in a line or two; the report itself under Show details; Report
    the problem opens a GitHub issue with it filled in."""
    from PySide6.QtWidgets import QApplication, QMessageBox
    if QApplication.instance() is None:
        return
    parent = _window if _window is not None and _window.isVisible() else None
    box = QMessageBox(QMessageBox.Warning, title,
                      (lead or "The last time, RamanSuite closed without being closed. Please report "
                               "it: Report the problem opens a GitHub issue with the details filled "
                               "in, for you to read and submit.") + "\n\n"
                      + report.get("why", ""), parent=parent)
    box.setDetailedText(report.get("text", ""))
    send = box.addButton("Report the problem", QMessageBox.AcceptRole)
    show = box.addButton("Open the report", QMessageBox.ActionRole) if report.get("path") else None
    box.addButton("Close", QMessageBox.RejectRole)
    box.exec()
    c = box.clickedButton()
    if c is send:
        send_report(report)
    elif show is not None and c is show:
        try:
            os.startfile(str(report["path"]))  # noqa: S606 (Windows: opens it in the text editor)
        except (AttributeError, OSError):
            pass


def send_report(report: dict) -> None:
    """A new issue on the repository, the report in it (cut to what a web
    address can carry); the full file is named so it can be attached."""
    import webbrowser
    from PySide6.QtWidgets import QMessageBox
    from .links import issue_url
    text = report.get("text", "")
    if len(text) > 5500:
        text = text[:5500] + "\n... (cut; the whole report is in the file named below)"
    body = ("**What I was doing**\n\n\n**The report**\n\n```\n" + text + "\n```\n\n"
            f"Report file: `{report.get('path', '')}`")
    first = (report.get("why", "") or "RamanSuite failed").splitlines()[0]
    u = issue_url("Crash: " + first[:80], body)
    if u:
        webbrowser.open(u)
    else:
        QMessageBox.information(None, "Report the problem",
                                f"No repository is set for this copy. The report is at\n{report.get('path', '')}")
