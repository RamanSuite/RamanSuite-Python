"""The user's preferences, kept as JSON in the settings folder (Prefs.m)."""

from __future__ import annotations

import json
from pathlib import Path

from ramansuite.util.perf import settings_folder

_CACHE: dict | None = None


def _file() -> Path:
    return settings_folder() / "preferences.json"


def _load() -> dict:
    global _CACHE
    if _CACHE is None:
        try:
            _CACHE = json.loads(_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # The first run: start from what RamanSuite 1.3.0 remembered in
            # MATLAB (theme, saving, recent projects, report authors), if anything.
            _CACHE = from_matlab()
            if _CACHE:
                _write(_CACHE)
    return _CACHE


# MATLAB's names (Prefs.m, group "RamanSuite") -> the names used here.
_MATLAB_NAMES = {"Theme": "Theme", "AutoSave": "AutoSave", "Recent": "RecentProjects",
                 "reportAuthors": "reportAuthors", "reportAffiliation": "reportAffiliation",
                 "PlotGrid": "PlotGrid", "TourSeen": "TourSeen"}


def matlab_prefs_files() -> list[Path]:
    """MATLAB's preference files, newest release first."""
    import os
    import sys
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", "")) / "MathWorks" / "MATLAB"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "MathWorks" / "MATLAB"
    else:
        base = Path.home() / ".matlab"
    try:
        return sorted(base.glob("R20*/matlabprefs.mat"), reverse=True)
    except OSError:
        return []


def from_matlab(files=None) -> dict:
    """The RamanSuite preferences MATLAB keeps (getpref("RamanSuite", ...)), or {}."""
    for f in (matlab_prefs_files() if files is None else files):
        try:
            import numpy as np
            from scipy.io import loadmat
            d = loadmat(str(f), squeeze_me=True, struct_as_record=False)
            g = getattr(d.get("Preferences"), "RamanSuite", None)
        except Exception:  # noqa: BLE001 (an unreadable file is no preferences)
            continue
        if g is None:
            continue
        out = {}
        for m, name in _MATLAB_NAMES.items():
            if not hasattr(g, m):
                continue
            v = getattr(g, m)
            if isinstance(v, np.ndarray):
                v = [str(x) for x in v.ravel()] if v.dtype.kind in "OUS" else v.tolist()
            elif isinstance(v, (np.bool_, bool)):
                v = bool(v)
            elif isinstance(v, (np.integer, np.floating)):
                v = v.item()
            if name == "RecentProjects" and isinstance(v, str):
                v = [v]
            if name in ("AutoSave", "PlotGrid", "TourSeen") and not isinstance(v, bool):
                try:
                    v = bool(v)
                except (TypeError, ValueError):
                    continue
            out[name] = v
        if out:
            return out
    return {}


def _write(d: dict) -> None:
    try:
        f = _file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d, indent=2, default=str), encoding="utf-8")
    except OSError:
        pass


def get(name: str, default=None):
    return _load().get(name, default)


def set(name: str, value) -> None:  # noqa: A001 (the MATLAB name)
    d = _load()
    d[name] = value
    _write(d)


def recent_projects() -> list[str]:
    return [p for p in get("RecentProjects", []) if Path(p).is_dir()]


def add_recent(folder) -> None:
    """Remember a project, newest first, once. A project in the temporary
    folder is a scratch run, not remembered unless RememberScratch is set."""
    import tempfile
    f = Path(folder).resolve()
    tmp = Path(tempfile.gettempdir()).resolve()
    if not get("RememberScratch", False) and (f == tmp or tmp in f.parents):
        return
    r = [str(f)] + [p for p in get("RecentProjects", []) if Path(p).resolve() != f]
    set("RecentProjects", r[:10])


def forget_recent() -> None:
    set("RecentProjects", [])


def forget_one(folder) -> None:
    """Take one project off the recent list; the folder stays."""
    f = Path(folder).resolve()
    set("RecentProjects", [p for p in get("RecentProjects", []) if Path(p).resolve() != f])


def reset_cache() -> None:
    """Forget what was read (tests point the settings folder elsewhere)."""
    global _CACHE
    _CACHE = None
