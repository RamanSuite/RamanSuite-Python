"""Model components: the shapes a spectrum or a trend is fitted with (+raman/+model)."""

from .builtin import builtin_components
from .component import (SPECTRAL_KINDS, VALID_KINDS, Component, ModelError, Params,
                        params)
from .expression import compile_expression, from_expression, symbols_in
from .library import get, library, library_table, register, set_userlib
from .trend import trend_components

__all__ = [
    "Component", "ModelError", "Params", "params", "VALID_KINDS", "SPECTRAL_KINDS",
    "builtin_components", "trend_components", "from_expression", "compile_expression",
    "symbols_in", "library", "library_table", "register", "get", "set_userlib",
]
