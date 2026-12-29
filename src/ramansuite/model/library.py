"""The catalogue of model components (port of library.m, register.m, get.m).

Assembled from three sources, later ones winning:

    1. built-ins        builtin_components() and trend_components()
    2. user plugins     <userlib>/{bg_,peak_,cont_,trend_}*.py, each defining a
                        function of the file's name that returns a Component
    3. session          anything passed to register()

So a user plugin replaces the built-in of the same name without any edit to
the app, and a session registration overrides both.
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path
from typing import Iterable, Optional

from .builtin import builtin_components
from .component import Component, ModelError
from .trend import trend_components

_CACHE: Optional[dict[str, Component]] = None
_SESSION: dict[str, Component] = {}
_USERLIB: Optional[Path] = None


def set_userlib(folder) -> None:
    """Where user plugin files live. The next library() call rescans."""
    global _USERLIB, _CACHE
    _USERLIB = Path(folder) if folder else None
    _CACHE = None


def library(*, refresh: bool = False, kind: str | Iterable[str] = "") -> dict[str, Component]:
    """Name -> Component. KIND may be one kind or a list of kinds."""
    global _CACHE
    if _CACHE is None or refresh:
        _CACHE = _build_catalogue()
    L = dict(_CACHE)
    L.update(_SESSION)
    if kind:
        want = {kind} if isinstance(kind, str) else set(kind)
        L = {k: c for k, c in L.items() if c.kind in want}
    return L


def library_table(**kw) -> list[dict]:
    """The catalogue as rows for display, sorted by kind then name."""
    rows = [dict(Name=c.name, Kind=c.kind, nParams=c.n_params, Source=c.source,
                 Parameters=", ".join(c.param_names), Description=c.description)
            for c in library(**kw).values()]
    return sorted(rows, key=lambda r: (r["Kind"], r["Name"]))


def register(c: Component | str | None = None) -> dict[str, Component]:
    """Add C to the session library; register("clear") empties it."""
    global _SESSION
    if c is None:
        return _SESSION
    if isinstance(c, str):
        if c == "clear":
            _SESSION = {}
            return _SESSION
        raise ModelError("raman:model:notAComponent",
                         f"register expects a Component, got the text '{c}'.")
    if not isinstance(c, Component):
        raise ModelError("raman:model:notAComponent",
                         f"register expects a Component, got a {type(c).__name__}.")
    c.validate()
    _SESSION[c.name] = c
    return _SESSION


def get(name: str) -> Component:
    """Fetch a component by name; unknown names fail with suggestions."""
    L = library()
    name = str(name)
    if name in L:
        return L[name]
    # Case-insensitive rescue: the name is nearly always just miscapitalised.
    for k in L:
        if k.lower() == name.lower():
            return L[k]
    near = [k for k in L if name.lower() in k.lower() or k.lower() in name.lower()]
    msg = f"No model component named '{name}'."
    if near:
        msg += f"\nDid you mean: {', '.join(near)}?"
    msg += f"\nAvailable: {', '.join(sorted(L))}"
    msg += "\nTo add your own, see ramansuite.model.from_expression or drop a plugin in userlib."
    raise ModelError("raman:model:unknownComponent", msg)


def _build_catalogue() -> dict[str, Component]:
    M: dict[str, Component] = {}
    for c in builtin_components():
        M[c.name] = c
    for c in trend_components():
        M[c.name] = c
    if _USERLIB is not None and _USERLIB.is_dir():
        for pre in ("bg_", "peak_", "cont_", "trend_"):
            for f in sorted(_USERLIB.glob(pre + "*.py")):
                c = _load_plugin(f)
                if c is not None:
                    M[c.name] = c
    return M


def _load_plugin(f: Path) -> Optional[Component]:
    try:
        spec = importlib.util.spec_from_file_location(f"ramansuite_userlib.{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        c = getattr(mod, f.stem)()
    except Exception as e:  # noqa: BLE001 - a broken plugin is skipped, as in MATLAB
        warnings.warn(f"Skipping component file '{f.name}': {e}", stacklevel=3)
        return None
    if not isinstance(c, Component):
        warnings.warn(f"Skipping '{f.name}': it returned a {type(c).__name__}, not a Component.",
                      stacklevel=3)
        return None
    try:
        c.validate()
    except ModelError as e:
        warnings.warn(f"Skipping '{f.name}': {e}", stacklevel=3)
        return None
    return c.with_(source="user")
