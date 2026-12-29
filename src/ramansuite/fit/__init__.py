"""Fitting: models built from components, and the fitting engine (+raman/+fit).

The names below are loaded when first used, not when the package is imported:
the engine (SciPy's optimiser and statistics) costs about a second to load,
and a program that only reads a project should not wait for it.
"""

from importlib import import_module

_WHERE = {
    "auto_bounds": "auto", "auto_model": "auto", "detect_peaks": "auto", "keep_height": "auto",
    "seed_peak": "auto", "seed_peaks": "auto", "seed_shape": "auto", "set_resolution": "auto",
    "term_shape": "auto",
    "fit_order": "fit_set", "fit_set": "fit_set",
    "fit_spectrum": "fit_spectrum",
    "Model": "model", "Term": "model",
    "FitCancelled": "monitor", "Monitor": "monitor",
    "Result": "result", "shape_stats": "result",
    "Series": "series",
}

__all__ = list(_WHERE)


def __getattr__(name):
    mod = _WHERE.get(name)
    if mod is None:
        raise AttributeError(f"module 'ramansuite.fit' has no attribute '{name}'")
    value = getattr(import_module(f".{mod}", __name__), name)
    globals()[name] = value              # once loaded, a plain attribute
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


# fit_spectrum and fit_set are each a module and the function in it. Importing
# a module binds it on its package, which would put the module where the
# function belongs; the names are kept for the functions (the modules stay
# reachable as ramansuite.fit.fit_spectrum through sys.modules and imports).
import sys as _sys  # noqa: E402
import types as _types  # noqa: E402


class _FitPackage(_types.ModuleType):
    def __setattr__(self, name, value):
        if isinstance(value, _types.ModuleType) and _WHERE.get(name) == name:
            return
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _FitPackage
