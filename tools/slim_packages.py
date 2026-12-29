"""Fewer files in the installer, for a quicker install (run by build_msi.ps1).

* Type stubs (.pyi) go: only editors read them, never the program.
* The libraries are shipped compiled only: each module's .py is compiled to a
  .pyc in its place (Python loads a lone .pyc as it would the source) and the
  .py removed. That halves the libraries' files. Qt for Python (PySide6,
  shiboken6) keeps its sources, which it can read at run time, and so does
  RamanSuite itself, so a crash report shows the lines of its own code.

    python tools/slim_packages.py build/ramansuite-app/windows/app/src/app_packages
"""

from __future__ import annotations

import py_compile
import shutil
import sys
from pathlib import Path

KEEP_SOURCE = {"PySide6", "shiboken6"}


def slim(packages: Path) -> tuple[int, int]:
    stubs = compiled = 0
    for f in packages.rglob("*.pyi"):
        f.unlink()
        stubs += 1
    for top in sorted(p for p in packages.iterdir() if p.is_dir()):
        if top.name in KEEP_SOURCE or top.name.endswith((".dist-info", ".data")):
            continue
        for d in list(top.rglob("__pycache__")):
            shutil.rmtree(d, ignore_errors=True)
        for f in list(top.rglob("*.py")):
            py_compile.compile(str(f), cfile=str(f.with_suffix(".pyc")), doraise=True,
                               invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
            f.unlink()
            compiled += 1
    for f in packages.glob("*.py"):                 # loose modules at the top
        py_compile.compile(str(f), cfile=str(f.with_suffix(".pyc")), doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
        f.unlink()
        compiled += 1
    return stubs, compiled


def main() -> int:
    packages = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parents[1] / "build" / "ramansuite-app" / "windows" / "app" / "src" / "app_packages"
    s, c = slim(packages)
    print(f"removed {s} type stubs; {c} library modules shipped compiled only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
