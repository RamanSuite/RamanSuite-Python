"""A sign of life from long loops (reading a folder, opening a project).

The library knows nothing of windows: a loop calls tick() as it goes, and a
program that shows a busy bar sets a hook that redraws it. Without a hook,
tick() costs next to nothing.
"""

from __future__ import annotations

import time

_hook = None
_last = 0.0


def set_hook(fn) -> None:
    """FN() is called from tick(), at most twenty times a second; None stops it."""
    global _hook
    _hook = fn


def tick() -> None:
    global _last
    if _hook is None:
        return
    t = time.perf_counter()
    if t - _last < 0.05:
        return
    _last = t
    try:
        _hook()
    except Exception:  # noqa: BLE001 - a redraw must never stop the work
        pass
