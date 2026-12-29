"""Controls cut off by the box they sit in, a button or field taller or
wider than its row, so its edge is not drawn. Goes through the same states as
tools/shoot_python_ui.py (every stage, every tab, the windows) and lists each
control whose rectangle passes outside one of its parents.

    uv run python tools/check_clipped.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FOUND: dict = {}


def where(w) -> str:
    """The control by its text, or its tooltip, or its class."""
    for get in ("text", "currentText", "placeholderText"):
        f = getattr(w, get, None)
        if callable(f):
            try:
                t = f()
            except TypeError:
                continue
            if t:
                return f"{type(w).__name__} '{t[:40]}'"
    tip = w.toolTip()
    return f"{type(w).__name__} ({tip[:50]!r})" if tip else type(w).__name__


def inspect(root, shot: str) -> None:
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import (QAbstractButton, QAbstractScrollArea, QAbstractSpinBox, QComboBox,
                                   QLineEdit)
    from PySide6.QtWidgets import QWidget
    kinds = (QAbstractButton, QComboBox, QAbstractSpinBox, QLineEdit)
    for w in root.findChildren(QWidget):
        if not isinstance(w, kinds) or not w.isVisible() or w.width() <= 0 or w.height() <= 0:
            continue
        # a spin box's own line edit and buttons, a combo's: inside their control
        if isinstance(w.parent(), (QAbstractSpinBox, QComboBox)):
            continue
        p, child = w.parentWidget(), w
        top_left, size = QPoint(0, 0), w.size()
        while p is not None and child is not root:
            top_left = child.mapToParent(top_left)
            # inside a scrolled view the edge is the view's, and moving is allowed
            if isinstance(p.parentWidget(), QAbstractScrollArea) and p is p.parentWidget().viewport():
                break
            r = p.rect()
            cut = (max(0, -top_left.y()) + max(0, top_left.y() + size.height() - r.height()),
                   max(0, -top_left.x()) + max(0, top_left.x() + size.width() - r.width()))
            if cut[0] >= 2 or cut[1] >= 2:
                key = (shot, where(w))
                if key not in FOUND:
                    FOUND[key] = (f"{w.width()}x{w.height()} in {type(p).__name__} {r.width()}x{r.height()}"
                                  f" (cut {cut[0]} px high, {cut[1]} px wide)")
                break
            child, p = p, p.parentWidget()


def main() -> int:
    import shoot_python_ui as shoot
    from PySide6.QtWidgets import QWidget
    grab = QWidget.grab
    current = {"n": 0}

    def grab_and_check(self, *a, **k):
        current["n"] += 1
        inspect(self, f"{current['n']:02d} " + (str(getattr(self, "stage", "")) or self.windowTitle()))
        return grab(self, *a, **k)

    QWidget.grab = grab_and_check
    out = Path(tempfile.gettempdir()) / "rs_clip_shots"
    rc = shoot.main(["--out", str(out)])
    for (shot, what), how in sorted(FOUND.items()):
        print(f"{shot:28s} {what:60s} {how}")
    print(len(FOUND), "cut off")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
