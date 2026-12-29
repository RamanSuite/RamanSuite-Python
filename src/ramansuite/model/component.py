"""One additive term of a spectral model: a peak, background or continuum.

Port of ``+raman/+model/Component.m`` and ``+raman/+model/params.m``.

A model is a *sum of components*. A component bundles a name, a kind, a
function of (parameters, x) and a description of its parameters (defaults
and bounds). Parameter vectors are 0-based numpy arrays: MATLAB's ``p(1)``
is ``p[0]`` here.

KIND is "peak", "background" or "continuum" for a term of a spectrum, or
"trend" for a term of a derived curve, omega(T), Gamma(T), area(T).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import numpy as np

VALID_KINDS = ("peak", "background", "continuum", "trend")
SPECTRAL_KINDS = ("peak", "background", "continuum")


class ModelError(ValueError):
    """A model or component is not usable; ``ident`` matches the MATLAB error id."""

    def __init__(self, ident: str, message: str):
        super().__init__(message)
        self.ident = ident


@dataclass(frozen=True)
class Params:
    """The parameter table: one entry per parameter (``raman.model.params``)."""

    name: tuple[str, ...]
    default: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    fixed: np.ndarray
    unit: tuple[str, ...]
    description: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.name)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Params):
            return NotImplemented
        return (self.name == other.name and self.unit == other.unit
                and self.description == other.description
                and np.array_equal(self.default, other.default)
                and np.array_equal(self.lower, other.lower)
                and np.array_equal(self.upper, other.upper)
                and np.array_equal(self.fixed, other.fixed))


def params(names, defaults, lower=None, upper=None, *, fixed=None, unit=None,
           description=None) -> Params:
    """Build the parameter table a Component expects.

    LOWER and UPPER default to -Inf / +Inf; FIXED to False; UNIT and
    DESCRIPTION to empty strings.
    """
    if isinstance(names, str):
        names = [names]
    names = tuple(str(n) for n in names)
    n = len(names)

    def vec(v, fill, what, dtype=float):
        if v is None:
            return np.full(n, fill, dtype=dtype)
        a = np.atleast_1d(np.asarray(v, dtype=dtype)).ravel()
        if a.size != n:
            raise ModelError("raman:model:params:size",
                             f"{what} has {a.size} entries but there are {n} parameter names.")
        return a

    def strs(v, what):
        if v is None:
            return ("",) * n
        if isinstance(v, str):
            v = [v]
        v = tuple(str(s) for s in v)
        if len(v) != n:
            raise ModelError("raman:model:params:size",
                             f"{what} has {len(v)} entries but there are {n} parameter names.")
        return v

    d = vec(defaults, np.nan, "Defaults")
    lo = vec(lower, -np.inf, "Lower")
    hi = vec(upper, np.inf, "Upper")
    fx = vec(fixed, False, "Fixed", dtype=bool)
    un = strs(unit, "Unit")
    de = strs(description, "Description")

    if len(set(names)) != n:
        dup = sorted({s for s in names if names.count(s) > 1})
        raise ModelError("raman:model:params:duplicate",
                         f"Duplicate parameter name(s): {', '.join(dup)}.")
    for a in (d, lo, hi, fx):
        a.setflags(write=False)
    return Params(names, d, lo, hi, fx, un, de)


Fcn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True, eq=False)
class Component:
    """One term of a model. Immutable, like the MATLAB value class."""

    name: str
    kind: str = "background"
    fcn: Fcn = field(default=lambda p, x: np.zeros(np.shape(x)))
    params: Optional[Params] = None
    guess: Optional[Callable[[np.ndarray, np.ndarray], Sequence[float]]] = None
    description: str = ""
    source: str = "builtin"  # "builtin" | "user" | "expression"
    # Optional p, x -> nPoints-by-nParams matrix of df/dp.
    jac: Optional[Fcn] = None
    # For formula components: the formula as typed, so it can be saved.
    expression: str = ""

    def __post_init__(self):
        object.__setattr__(self, "kind", str(self.kind).lower())
        self.validate()

    #, read-only views ----------------------------------------------------
    @property
    def n_params(self) -> int:
        return 0 if self.params is None else len(self.params)

    @property
    def param_names(self) -> tuple[str, ...]:
        return () if self.params is None else self.params.name

    def with_(self, **changes) -> "Component":
        """A copy with some fields changed (MATLAB: assign to a copy)."""
        return replace(self, **changes)

    #, checks -------------------------------------------------------------
    def validate(self) -> None:
        """Check the component is self-consistent before it is used."""
        if not self.name:
            raise ModelError("raman:model:noName", "A Component needs a Name.")
        if self.kind not in VALID_KINDS:
            raise ModelError(
                "raman:model:badKind",
                f"Component '{self.name}' has Kind '{self.kind}'; expected one of: "
                f"{', '.join(VALID_KINDS)}.")
        if self.params is None or len(self.params) == 0:
            raise ModelError("raman:model:noParams",
                             f"Component '{self.name}' declares no parameters.")
        if not callable(self.fcn):
            raise ModelError("raman:model:badSignature",
                             f"Component '{self.name}': Fcn must be a function of (p, x).")
        P = self.params
        bad = P.lower > P.upper
        if bad.any():
            raise ModelError(
                "raman:model:badBounds",
                f"Component '{self.name}': parameter '{P.name[int(np.argmax(bad))]}' "
                "has Lower > Upper.")
        out = (P.default < P.lower) | (P.default > P.upper)
        if out.any():
            raise ModelError(
                "raman:model:defaultOutOfBounds",
                f"Component '{self.name}': default for '{P.name[int(np.argmax(out))]}' "
                "lies outside its bounds.")

    #, use ----------------------------------------------------------------
    def eval(self, p, x) -> np.ndarray:
        """Evaluate the component, with errors attributed to the component."""
        p = np.asarray(p, dtype=float).ravel()
        x = np.asarray(x, dtype=float).ravel()
        if p.size != self.n_params:
            raise ModelError(
                "raman:model:paramCount",
                f"Component '{self.name}' expects {self.n_params} parameters "
                f"({', '.join(self.param_names)}) but received {p.size}.")
        try:
            with np.errstate(all="ignore"):
                y = self.fcn(p, x)
        except Exception as e:  # noqa: BLE001 - re-raised with the component named
            raise ModelError("raman:model:evalFailed",
                             f"Component '{self.name}' failed to evaluate: {e}") from e
        y = np.asarray(y).ravel()
        if y.size != x.size:
            raise ModelError(
                "raman:model:badOutputSize",
                f"Component '{self.name}' returned {y.size} values for {x.size} x points. "
                "Make sure the function is vectorised.")
        if np.iscomplexobj(y):
            if np.any(y.imag != 0):
                raise ModelError(
                    "raman:model:complexOutput",
                    f"Component '{self.name}' returned complex values; take real() inside "
                    "the function if that is intended.")
            y = y.real
        return y.astype(float, copy=False)

    def initial(self, x=None, y=None) -> np.ndarray:
        """Starting parameters: from Guess when supplied, else Defaults."""
        if self.guess is not None and x is not None and np.size(x) > 0:
            try:
                x = np.asarray(x, dtype=float).ravel()
                y = np.asarray(y, dtype=float).ravel()
                with np.errstate(all="ignore"):
                    p0 = np.asarray(self.guess(x, y), dtype=float).ravel()
                if p0.size == self.n_params:
                    return p0
                warnings.warn(
                    f"Guess for '{self.name}' returned {p0.size} values, expected "
                    f"{self.n_params}; using defaults.", stacklevel=2)
            except Exception as e:  # noqa: BLE001 - the MATLAB code warns and falls back
                warnings.warn(f"Guess for '{self.name}' failed ({e}); using defaults.",
                              stacklevel=2)
        return np.array(self.params.default, dtype=float)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lb = np.array(self.params.lower, dtype=float)
        ub = np.array(self.params.upper, dtype=float)
        f = self.params.fixed
        d = self.params.default
        lb[f] = d[f]
        ub[f] = d[f]
        return lb, ub

    def __repr__(self) -> str:
        s = f"Component '{self.name}' [{self.kind}, {self.source}]"
        if self.description:
            s += f"\n    {self.description}"
        return s + f"\n    {self.n_params} parameters: {', '.join(self.param_names)}"
