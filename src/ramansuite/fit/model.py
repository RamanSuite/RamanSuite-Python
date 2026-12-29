"""A composite spectral model: a sum of named Component terms (port of Model.m).

A model is a list of *terms*. Each term is one component from the library
together with a short instance LABEL and its own start value, bounds, fixed
flags and ties. Every parameter has a full name "label.param", e.g. "ph1.xc".

    M = Model()
    M = M.add("lorentzian", label="ph1", p0=[195, 500, 8])
    M = M.add("lorentzian", label="ph2", p0=[233, 300, 12])
    M = M.add("quadratic")
    M = M.set_param("ph2.w", tie="ph1.w")      # one shared width
    M = M.set_param("ph1.xc", lower=190, upper=200)

Like the MATLAB value class, every method that changes the model returns a
new one and leaves the original as it was.

FIXED vs TIED. A fixed parameter is held at its start value. A tied
parameter is forced equal to another parameter, which is then the only one
varied. Both are handled by reducing the parameter vector before the solver
sees it (see ``reduce``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from ..model import Component, ModelError
from ..model import get as get_component
from ..util import mlab


@dataclass(frozen=True)
class Term:
    label: str
    comp: Component
    p0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    fixed: np.ndarray
    tie: tuple[str, ...]

    def with_(self, **kw) -> "Term":
        return replace(self, **kw)


class Model:
    def __init__(self, spec=None, *, name: str = ""):
        self.terms: tuple[Term, ...] = ()
        self.name = name
        # Parameters whose Lower and Upper are fixed by the user ("label.param"):
        # nothing changes them on its own.
        self.locked_bounds: tuple[str, ...] = ()
        if spec is None:
            return
        if isinstance(spec, (str, Component)):
            spec = [spec]
        m = self
        for s in spec:
            m = m.add(s)
        self.terms = m.terms

    #, copies -------------------------------------------------------------
    def _copy(self, **kw) -> "Model":
        m = Model.__new__(Model)
        m.terms = kw.get("terms", self.terms)
        m.name = kw.get("name", self.name)
        m.locked_bounds = kw.get("locked_bounds", self.locked_bounds)
        return m

    #, read-only views ----------------------------------------------------
    @property
    def n_terms(self) -> int:
        return len(self.terms)

    @property
    def n_params(self) -> int:
        return sum(t.p0.size for t in self.terms)

    @property
    def labels(self) -> list[str]:
        return [t.label for t in self.terms]

    @property
    def param_names(self) -> list[str]:
        """Full "label.param" names, in packing order."""
        return [f"{t.label}.{n}" for t in self.terms for n in t.comp.param_names]

    # -----------------------------------------------------------------------
    def add(self, comp, *, label: str = "", p0=None, lower=None, upper=None, fixed=None,
            tie=None, seed_x=None, seed_y=None) -> "Model":
        """Append a term. SEED_X/SEED_Y seed it from data with the component's Guess."""
        if not isinstance(comp, Component):
            comp = get_component(str(comp))
        comp.validate()

        if not label:
            label = self._unique_label(comp.name)
        elif label in self.labels:
            raise ModelError(
                "raman:fit:duplicateLabel",
                f"This model already has a term labelled '{label}'. Labels must "
                "be unique: they are how parameters are named.")
        if not mlab.is_valid_name(label):
            raise ModelError(
                "raman:fit:badLabel",
                f"Label '{label}' is not a valid identifier (letters, digits and "
                "underscore, not starting with a digit).")

        k = comp.n_params
        if seed_x is not None and np.size(seed_x) > 0:
            P0 = comp.initial(seed_x, seed_y)
        else:
            P0 = np.array(comp.params.default, dtype=float)
        t = dict(P0=P0,
                 Lower=np.array(comp.params.lower, dtype=float),
                 Upper=np.array(comp.params.upper, dtype=float),
                 Fixed=np.array(comp.params.fixed, dtype=bool),
                 Tie=("",) * k)
        for field, value in (("P0", p0), ("Lower", lower), ("Upper", upper),
                             ("Fixed", fixed), ("Tie", tie)):
            t = _override(t, field, value, label, k)
        t["P0"] = np.fmin(np.fmax(t["P0"], t["Lower"]), t["Upper"])
        term = Term(label, comp, t["P0"], t["Lower"], t["Upper"], t["Fixed"], t["Tie"])
        return self._copy(terms=self.terms + (term,))

    def remove(self, label) -> "Model":
        """Drop a term by label (or 0-based index), clearing ties into it."""
        k = label if isinstance(label, (int, np.integer)) else self.term_index(label)
        gone = self.terms[k].label
        terms = list(self.terms)
        del terms[k]
        terms = [t.with_(tie=tuple("" if s.startswith(gone + ".") else s for s in t.tie))
                 for t in terms]
        return self._copy(terms=tuple(terms))

    def term_index(self, label) -> int:
        """0-based index of a term from its label."""
        for i, t in enumerate(self.terms):
            if t.label == str(label):
                return i
        raise ModelError("raman:fit:noSuchTerm",
                         f"No term labelled '{label}'. This model has: {', '.join(self.labels)}.")

    def param_index(self, full_name) -> tuple[int, int]:
        """Locate "label.param" -> (term index, parameter index), both 0-based."""
        parts = str(full_name).split(".")
        if len(parts) != 2:
            raise ModelError("raman:fit:badParamName",
                             f"Parameter names are 'label.param'; got '{full_name}'.")
        t = self.term_index(parts[0])
        names = self.terms[t].comp.param_names
        if parts[1] not in names:
            raise ModelError(
                "raman:fit:noSuchParam",
                f"Term '{parts[0]}' ({self.terms[t].comp.name}) has no parameter "
                f"'{parts[1]}'. It has: {', '.join(names)}.")
        return t, names.index(parts[1])

    def lock_bounds(self, full_name: str, tf: bool) -> "Model":
        """Fix (TF true) or free one parameter's bounds."""
        self.param_index(full_name)  # validates the name
        locked = tuple(s for s in self.locked_bounds if s != full_name)
        if tf:
            locked += (full_name,)
        return self._copy(locked_bounds=locked)

    def bounds_locked(self) -> np.ndarray:
        """Boolean over all parameters: bounds fixed or not."""
        return np.array([n in self.locked_bounds for n in self.param_names], dtype=bool)

    def set_param(self, full_name: str, *, value=None, lower=None, upper=None, fixed=None,
                  tie: Optional[str] = None) -> "Model":
        """Change one parameter's value, bounds, fixed flag or tie.

        None leaves a setting as it is; tie="" removes a tie.
        """
        t, p = self.param_index(full_name)
        T = self.terms[t]
        P0, lo, hi, fx, ti = (T.p0.copy(), T.lower.copy(), T.upper.copy(), T.fixed.copy(),
                              list(T.tie))
        if lower is not None and not np.isnan(lower):
            lo[p] = lower
        if upper is not None and not np.isnan(upper):
            hi[p] = upper
        if value is not None and not np.isnan(value):
            P0[p] = value
        if fixed is not None:
            fx[p] = bool(fixed)
        if tie is not None:
            if tie:
                if tie == full_name:
                    raise ModelError("raman:fit:selfTie",
                                     f"'{full_name}' cannot be tied to itself.")
                self.param_index(tie)  # validates that the target exists
            ti[p] = tie
        if lo[p] > hi[p]:
            raise ModelError(
                "raman:fit:badBounds",
                f"'{full_name}': lower bound {lo[p]:g} is above upper bound {hi[p]:g}.")
        P0[p] = np.fmin(np.fmax(P0[p], lo[p]), hi[p])
        terms = list(self.terms)
        terms[t] = T.with_(p0=P0, lower=lo, upper=hi, fixed=fx, tie=tuple(ti))
        return self._copy(terms=tuple(terms))

    # -----------------------------------------------------------------------
    #  Vector form
    # -----------------------------------------------------------------------
    def start(self) -> np.ndarray:
        return self._gather("p0")

    def lower(self) -> np.ndarray:
        return self._gather("lower")

    def upper(self) -> np.ndarray:
        return self._gather("upper")

    def fixed(self) -> np.ndarray:
        return self._gather("fixed").astype(bool)

    def ties(self) -> list[str]:
        return [s for t in self.terms for s in t.tie]

    def set_values(self, p) -> "Model":
        """Write a packed parameter vector back into the terms."""
        p = np.asarray(p, dtype=float).ravel()
        if p.size != self.n_params:
            raise ModelError("raman:fit:paramCount",
                             f"This model has {self.n_params} parameters but received {p.size}.")
        terms, i = [], 0
        for t in self.terms:
            m = t.p0.size
            terms.append(t.with_(p0=p[i:i + m].copy()))
            i += m
        return self._copy(terms=tuple(terms))

    def auto_seed(self, x, y, *, only: Sequence[str] = ()) -> "Model":
        """Re-seed terms from the data using each component's Guess. Terms whose
        component supplies no Guess keep their current start values."""
        terms = []
        for t in self.terms:
            if (only and t.label not in only) or t.comp.guess is None:
                terms.append(t)
                continue
            p = t.comp.initial(x, y)
            terms.append(t.with_(p0=np.fmin(np.fmax(p, t.lower), t.upper)))
        return self._copy(terms=tuple(terms))

    # -----------------------------------------------------------------------
    #  Reduction: full parameter vector <-> the free ones the solver sees
    # -----------------------------------------------------------------------
    def reduce(self):
        """Map the model onto its independent (free) parameters.

        Returns (q0, ql, qu, expand, root): start values and bounds for the free
        parameters only, EXPAND(q) -> the full vector, and ROOT[i], the 0-based
        index of the parameter that parameter i follows (itself, when untied).
        """
        n = self.n_params
        names = self.param_names
        tie = self.ties()
        p0 = self.start()
        lb = self.lower()
        ub = self.upper()
        fx = self.fixed()

        root = np.arange(n)
        for i in range(n):
            seen = [i]
            j = i
            while tie[j]:
                if tie[j] not in names:
                    raise ModelError("raman:fit:danglingTie",
                                     f"'{names[i]}' is tied to '{tie[j]}', which is not in the model.")
                nxt = names.index(tie[j])
                if nxt in seen:
                    raise ModelError("raman:fit:circularTie",
                                     f"Circular tie involving '{names[i]}'.")
                seen.append(nxt)
                j = nxt
            root[i] = j

        # A parameter tied to a fixed one is itself fixed, and follows the
        # root's start value rather than its own.
        p0 = p0[root]
        fx = fx[root]

        is_root = root == np.arange(n)
        free_roots = np.flatnonzero(is_root & ~fx)

        q0 = p0[free_roots]
        ql = lb[free_roots]
        qu = ub[free_roots]

        slot = np.full(n, -1)
        slot[free_roots] = np.arange(free_roots.size)
        s = slot[root]
        live = s >= 0
        base = p0.copy()

        def expand(q):
            p = base.copy()
            p[live] = np.asarray(q, dtype=float).ravel()[s[live]]
            return p

        return q0, ql, qu, expand, root

    # -----------------------------------------------------------------------
    #  Evaluation
    # -----------------------------------------------------------------------
    def eval(self, p, x) -> np.ndarray:
        """Total model: the sum of every term."""
        return np.sum(self.eval_terms(p, x), axis=1)

    def eval_terms(self, p, x) -> np.ndarray:
        """Each term separately, as an nPoints-by-nTerms matrix."""
        p = np.asarray(p, dtype=float).ravel()
        x = np.asarray(x, dtype=float).ravel()
        if p.size != self.n_params:
            raise ModelError("raman:fit:paramCount",
                             f"This model has {self.n_params} parameters but received {p.size}.")
        Yt = np.zeros((x.size, self.n_terms))
        i = 0
        for k, t in enumerate(self.terms):
            m = t.p0.size
            Yt[:, k] = t.comp.eval(p[i:i + m], x)
            i += m
        return Yt

    def display_terms(self, Yt, x=None, *, mode: str = "peaks", extent: float = 0.01):
        """The terms as they are drawn: each peak standing on the background
        rather than on zero, but kept apart from it. Returns (Yd, base, floors).

        A peak is drawn over its own extent only (where it is above 1% of its
        height; NaN elsewhere), lifted onto a straight line that meets the
        background at the two ends of that extent. A continuum stands on the
        whole background; background columns are returned as they are.
        mode="stacked" is the additive view: every peak and continuum plus the
        whole background, at every x.
        """
        if mode not in ("peaks", "stacked"):
            raise ValueError("mode must be 'peaks' or 'stacked'")
        Yt = np.asarray(Yt, dtype=float)
        is_bg = self.kind_mask("background")
        n = Yt.shape[0]
        base = np.sum(Yt[:, is_bg], axis=1)
        if x is None or np.size(x) != n:
            x = np.arange(1, n + 1, dtype=float)
        x = mlab.column(x)
        Yd = Yt.copy()
        floors = np.zeros(Yt.shape)
        for k in range(Yt.shape[1]):
            if is_bg[k]:
                continue
            if mode == "stacked" or self.terms[k].comp.kind != "peak":
                Yd[:, k] = Yt[:, k] + base
                floors[:, k] = base
                continue
            y = Yt[:, k]
            top = mlab.vmax(np.abs(y))[0]
            on = np.abs(y) >= extent * top
            if not (top > 0) or not on.any():
                Yd[:, k] = np.nan
                floors[:, k] = np.nan
                continue
            idx = np.flatnonzero(on)
            l, r = idx[0], idx[-1]
            fl = np.full(n, np.nan)
            if r > l:
                fl[l:r + 1] = base[l] + (base[r] - base[l]) * (x[l:r + 1] - x[l]) / (x[r] - x[l])
            else:
                fl[l] = base[l]
            Yd[:, k] = y + fl
            floors[:, k] = fl
        return Yd, base, floors

    def eval_at(self, x) -> np.ndarray:
        """The model at its current start (or fitted) values."""
        return self.eval(self.start(), x)

    def kind_mask(self, kind: str) -> np.ndarray:
        """Boolean over terms: "peak", "background" or "continuum"."""
        return np.array([t.comp.kind == kind for t in self.terms], dtype=bool)

    # -----------------------------------------------------------------------
    def param_table(self) -> list[dict]:
        """Every parameter as one row, what the app's grid shows."""
        rows = []
        for t in self.terms:
            P = t.comp.params
            for j, pn in enumerate(P.name):
                rows.append(dict(Term=t.label, Component=t.comp.name, Parameter=pn,
                                 Value=float(t.p0[j]), Lower=float(t.lower[j]),
                                 Upper=float(t.upper[j]), Fixed=bool(t.fixed[j]),
                                 Tie=t.tie[j], Unit=P.unit[j], Description=P.description[j]))
        return rows

    def __repr__(self) -> str:
        s = "Model" + (f" '{self.name}'" if self.name else "")
        s += f"\n    {self.n_terms} terms, {self.n_params} parameters"
        try:
            s += f" ({self.reduce()[0].size} free)"
        except ModelError:
            s += " (ties unresolved)"
        for t in self.terms:
            s += f"\n      {t.label:<12} {t.comp.name:<16} [{' '.join(f'{v:.4g}' for v in t.p0)}]"
        return s

    #, private ------------------------------------------------------------
    def _gather(self, field: str) -> np.ndarray:
        if not self.terms:
            return np.zeros(0)
        return np.concatenate([np.asarray(getattr(t, field), dtype=float) for t in self.terms])

    def _unique_label(self, base: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_]", "", str(base))
        if not base or not base[0].isalpha():
            base = "c" + base
        existing = self.labels
        k = 1
        label = f"{base}{k}"
        while label in existing:
            k += 1
            label = f"{base}{k}"
        return label


def _override(t: dict, field: str, value, label: str, k: int) -> dict:
    if value is None:
        return t
    if field == "Tie":
        v = (value,) if isinstance(value, str) else tuple(str(s) for s in value)
        if len(v) == 0:
            return t
    else:
        v = np.atleast_1d(np.asarray(value, dtype=bool if field == "Fixed" else float)).ravel()
        if v.size == 0:
            return t
    if len(v) != k:
        raise ModelError("raman:fit:optionSize",
                         f"Term '{label}' takes {k} values for {field}, but {len(v)} were given.")
    t[field] = v if field == "Tie" else v.copy()
    return t
