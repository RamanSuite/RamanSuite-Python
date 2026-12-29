"""What every stage has in common (Stage.m)."""

from __future__ import annotations

import traceback

from PySide6.QtWidgets import QMessageBox, QSplitter, QWidget
from PySide6.QtCore import Qt

from . import widgets as W


def deferred(widget: str):
    """A redraw that waits until it can be seen ("Hidden tabs redraw only
    when opened", Hardware & speed): while the window is up but WIDGET (an
    attribute of the stage: its plot) is not on screen, the call is noted, the
    latest arguments kept, and made when the stage is shown (redraw_pending).
    A plot undocked into a window of its own is on screen, so it redraws."""
    import functools

    def deco(fn):
        @functools.wraps(fn)
        def call(self, *a, **k):
            w = getattr(self, widget, None)
            if w is not None and self.app.interactive and self.window().isVisible() and not w.isVisible():
                from ramansuite.util import perf
                if perf.settings().get("DeferHidden", True):
                    self.__dict__.setdefault("_dirty", {})[fn.__name__] = (a, k)
                    return None
            d = self.__dict__.get("_dirty")
            if d:
                d.pop(fn.__name__, None)
            return fn(self, *a, **k)
        return call
    return deco


class Stage(QWidget):
    key = ""
    title = ""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.s = app.session
        self.built = False

    #, life cycle ------------------------------------------------------------------
    def ensure_built(self) -> None:
        if not self.built:
            self.built = True
            before = set(self.app.ctrl)
            self.build()
            restore = getattr(self.app, "restore_built", None)
            if restore is not None:
                restore(set(self.app.ctrl) - before)

    def redraw_pending(self) -> None:
        """Draw what was left undrawn while the stage was hidden (deferred)."""
        dirty = self.__dict__.pop("_dirty", None)
        for name, (a, k) in (dirty or {}).items():
            getattr(self, name)(*a, **k)

    def build(self) -> None:  # pragma: no cover - each stage builds its own
        pass

    def on_show(self) -> None:
        """Called each time the stage comes on screen."""

    def on_session(self, what: str, value) -> None:
        """Something in the session changed (raw, model, project ...)."""

    def on_theme(self) -> None:
        """The theme changed: colours the stage set itself (not by the style
        sheet, not in a plot) set again. Plots are redrawn by on_show."""

    #, helpers ------------------------------------------------------------------------
    def ctrl(self, name: str, w):
        """Register a control by its MATLAB name, so its value is part of the
        saved session and tests can drive it."""
        self.app.ctrl[name] = w
        return w

    def first_sizes(self, sp: QSplitter, first: int) -> None:
        """Hold the splitter's first pane at FIRST pixels as the window
        resizes, as MATLAB's fixed column does, until the gap is dragged."""
        sp._rs_first = first
        sp.splitterMoved.connect(lambda *_: setattr(sp, "_rs_first", None))
        orig = sp.resizeEvent

        def resized(ev, sp=sp, orig=orig):
            orig(ev)
            f = getattr(sp, "_rs_first", None)
            if f is not None and sp.width() > f + 150:
                total = sp.width() - sp.handleWidth()
                sp.blockSignals(True)
                sp.setSizes([f, total - f])
                sp.blockSignals(False)
        sp.resizeEvent = resized

    def split(self, left: QWidget, right: QWidget, left_width: int = 420) -> QSplitter:
        sp = QSplitter(Qt.Horizontal, self)
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setStretchFactor(0, 0)
        sp.setStretchFactor(1, 1)
        sp.setSizes([left_width, 900])
        sp.setChildrenCollapsible(False)
        self.first_sizes(sp, left_width)
        lay = W.vbox(self)
        lay.addWidget(sp)
        return sp

    def alert(self, text: str, title: str = "RamanSuite") -> None:
        self.app.alert(text, title)

    def guard(self, fn, what: str = ""):
        """Run FN; an error is said in a dialog and the log, not a traceback."""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            self.s.events.append(__import__("ramansuite_app.session", fromlist=["Event"]).Event(
                __import__("datetime").datetime.now(), traceback.format_exc()))
            self.alert(str(e), what or "Something went wrong")
            return None
