"""RamanSuite 2: the desktop window (PySide6), over the ramansuite library.

    python -m ramansuite_app            # or the "ramansuite" command
"""

from .session import VERSION, Session

__all__ = ["Session", "VERSION", "main"]


def main(argv=None) -> int:
    from .app import main as _main
    return _main(argv)
