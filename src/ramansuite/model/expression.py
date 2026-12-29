"""Model components from a formula typed as text.

Port of ``fromExpression.m`` and ``symbolsIn.m``. Formulas are written in
MATLAB syntax (the same text the MATLAB app accepted and saved), and are
read with MATLAB's rules:

* ``*  /  ^`` are elementwise, exactly as ``.*  ./  .^`` (fromExpression
  vectorises them); ``\\`` and ``.\\`` are left division.
* Precedence, highest first: ``^`` (left-associative, so ``2^3^2`` is 64,
  and ``2^-2`` is allowed), unary ``+ - ~``, ``* / \\``, ``+ -``,
  comparisons, ``&``, ``|``, ``&&``, ``||``.
* Functions use MATLAB's names and behaviour: ``max(a,b)`` ignores NaN,
  ``sqrt``/``log`` of a negative number are complex, ``round`` takes halves
  away from zero, ``mod(a,0)`` is ``a``.

Only a single mathematical expression is accepted, no assignment, no
statement separators, no indexing, so a formula box cannot run code.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Sequence

import numpy as np
from scipy import special

from ..util import mlab
from .component import Component, ModelError, params

# --------------------------------------------------------------------------
#  Functions a formula may call: MATLAB name -> (callable, number of inputs)
# --------------------------------------------------------------------------


def _real_only(fn):
    def f(*a):
        with np.errstate(all="ignore"):
            r = fn(*a)
        return float(r) if np.ndim(r) == 0 else r
    return f


def _heaviside(x):
    return np.heaviside(np.asarray(x, dtype=float), 0.5)


def _gamma(x):
    """MATLAB gamma: Inf at the negative integers (scipy gives NaN there)."""
    x = np.asarray(x, dtype=float)
    return np.where((x < 0) & (x == np.floor(x)), np.inf, special.gamma(x))


def _gammaln(x):
    x = np.asarray(x, dtype=float)
    return np.where(x < 0, np.inf, special.gammaln(x))


FUNCTIONS: dict[str, tuple[Callable, int | tuple[int, ...]]] = {
    "abs": (np.abs, 1), "sign": (_real_only(np.sign), 1),
    "sqrt": (mlab.sqrt, 1), "exp": (_real_only(np.exp), 1),
    "log": (mlab.log, 1), "log10": (mlab.log10, 1), "log2": (mlab.log2, 1),
    "log1p": (mlab.log1p, 1), "expm1": (_real_only(np.expm1), 1),
    "sin": (_real_only(np.sin), 1), "cos": (_real_only(np.cos), 1),
    "tan": (_real_only(np.tan), 1),
    "sec": (_real_only(lambda x: 1 / np.cos(x)), 1),
    "csc": (_real_only(lambda x: 1 / np.sin(x)), 1),
    "cot": (_real_only(lambda x: 1 / np.tan(x)), 1),
    "asin": (mlab.asin, 1), "acos": (mlab.acos, 1), "atan": (_real_only(np.arctan), 1),
    "atan2": (_real_only(np.arctan2), 2),
    "sinh": (_real_only(np.sinh), 1), "cosh": (_real_only(np.cosh), 1),
    "tanh": (_real_only(np.tanh), 1),
    "sech": (_real_only(lambda x: 1 / np.cosh(x)), 1),
    "csch": (_real_only(lambda x: 1 / np.sinh(x)), 1),
    "coth": (_real_only(lambda x: 1 / np.tanh(x)), 1),
    "asinh": (_real_only(np.arcsinh), 1), "acosh": (mlab.acosh, 1),
    "atanh": (mlab.atanh, 1),
    "sinpi": (_real_only(lambda x: np.sin(np.pi * x)), 1),
    "cospi": (_real_only(lambda x: np.cos(np.pi * x)), 1),
    "floor": (_real_only(np.floor), 1), "ceil": (_real_only(np.ceil), 1),
    "round": (mlab.mround, 1), "fix": (_real_only(np.trunc), 1),
    "mod": (mlab.mod, 2), "rem": (mlab.rem, 2),
    "max": (mlab.fmax, 2), "min": (mlab.fmin, 2),
    "real": (np.real, 1), "imag": (np.imag, 1), "conj": (np.conj, 1),
    "angle": (np.angle, 1), "hypot": (_real_only(np.hypot), 2),
    "power": (mlab.power, 2), "nthroot": (mlab.nthroot, 2),
    "erf": (_real_only(special.erf), 1), "erfc": (_real_only(special.erfc), 1),
    "erfcx": (_real_only(special.erfcx), 1), "erfinv": (_real_only(special.erfinv), 1),
    "gamma": (_real_only(_gamma), 1), "gammaln": (_real_only(_gammaln), 1),
    "beta": (_real_only(special.beta), 2),
    "besselj": (_real_only(special.jv), 2), "bessely": (_real_only(special.yv), 2),
    "besseli": (_real_only(special.iv), 2), "besselk": (_real_only(special.kv), 2),
    "sinc": (_real_only(np.sinc), 1), "heaviside": (_heaviside, 1),
    "deg2rad": (_real_only(np.deg2rad), 1), "rad2deg": (_real_only(np.rad2deg), 1),
}

CONSTANTS = {"pi": math.pi, "Inf": math.inf, "inf": math.inf, "NaN": math.nan,
             "nan": math.nan, "eps": mlab.EPS, "i": 1j, "j": 1j}

# Names symbols_in never treats as parameters (symbolsIn.m's list).
_NOT_PARAMS = ("x", "pi", "Inf", "inf", "NaN", "nan", "eps", "i", "j")


# --------------------------------------------------------------------------
#  symbolsIn
# --------------------------------------------------------------------------
def symbols_in(expr: str) -> list[str]:
    """The free parameters of a formula, in the order they first appear.

    symbols_in("A*exp(-x/tau) + c0")  ->  ["A", "tau", "c0"]

    Every name is a parameter except x, the constants, and anything called
    as a function. A letter inside a number (the e in 1e3, the i in 2i) is
    part of the number, not a name.
    """
    expr = str(expr).strip()
    if not expr:
        return []
    out: list[str] = []
    for tok in _tokens(expr):
        if tok[0] != "name":
            continue
        name, is_call = tok[1], tok[3]
        if is_call or name in _NOT_PARAMS or name in out:
            continue
        out.append(name)
    return out


# --------------------------------------------------------------------------
#  Tokeniser
# --------------------------------------------------------------------------
_NUMBER = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?([ij](?![A-Za-z0-9_]))?")
_NAME = re.compile(r"[A-Za-z_]\w*")
_OPS = ("&&", "||", "<=", ">=", "==", "~=", ".*", "./", ".\\", ".^",
        "+", "-", "*", "/", "\\", "^", "(", ")", ",", "<", ">", "&", "|", "~")


def _tokens(expr: str):
    """(kind, value, position, is_call) tuples."""
    toks = []
    i, n = 0, len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
            continue
        m = _NUMBER.match(expr, i)
        if m and (c.isdigit() or (c == "." and i + 1 < n and expr[i + 1].isdigit())):
            text = m.group(0)
            imag = bool(m.group(1))
            num = text[:-1] if imag else text
            v = float(num.replace("d", "e").replace("D", "e"))
            toks.append(("num", complex(0, v) if imag else v, i, False))
            i = m.end()
            continue
        m = _NAME.match(expr, i)
        if m:
            j = m.end()
            while j < n and expr[j].isspace():
                j += 1
            toks.append(("name", m.group(0), i, j < n and expr[j] == "("))
            i = m.end()
            continue
        for op in _OPS:
            if expr.startswith(op, i):
                toks.append(("op", op, i, False))
                i += len(op)
                break
        else:
            raise ModelError("raman:model:parseFailed",
                             f"Could not parse the expression '{expr}': "
                             f"unexpected character '{c}' at position {i + 1}.")
    return toks


# --------------------------------------------------------------------------
#  Parser: MATLAB precedence -> a tree of closures f(p, x)
# --------------------------------------------------------------------------
class _Parser:
    def __init__(self, expr: str, slots: dict[str, int], variable: str = "x"):
        self.expr = expr
        self.toks = _tokens(expr)
        self.k = 0
        self.slots = slots
        self.variable = variable

    def fail(self, msg: str):
        raise ModelError("raman:model:parseFailed",
                         f"Could not parse the expression '{self.expr}': {msg}")

    def peek(self):
        return self.toks[self.k] if self.k < len(self.toks) else None

    def take_op(self, *ops):
        t = self.peek()
        if t is not None and t[0] == "op" and t[1] in ops:
            self.k += 1
            return t[1]
        return None

    def parse(self):
        if not self.toks:
            self.fail("it is empty.")
        f = self.oror()
        if self.peek() is not None:
            self.fail(f"unexpected '{self.peek()[1]}'.")
        return f

    def _binary(self, sub, table):
        f = sub()
        while True:
            op = self.take_op(*table)
            if op is None:
                return f
            g = sub()
            f = _bin(table[op], f, g)

    def oror(self):
        return self._binary(self.andand, {"||": _logic_or})

    def andand(self):
        return self._binary(self.oror_el, {"&&": _logic_and})

    def oror_el(self):
        return self._binary(self.and_el, {"|": _logic_or})

    def and_el(self):
        return self._binary(self.compare, {"&": _logic_and})

    def compare(self):
        return self._binary(self.additive, {
            "<": _cmp(np.less), "<=": _cmp(np.less_equal), ">": _cmp(np.greater),
            ">=": _cmp(np.greater_equal), "==": _cmp(np.equal), "~=": _cmp(np.not_equal)})

    def additive(self):
        return self._binary(self.multiplicative, {"+": np.add, "-": np.subtract})

    def multiplicative(self):
        return self._binary(self.unary, {
            "*": _mul, ".*": _mul, "/": _div, "./": _div,
            "\\": _ldiv, ".\\": _ldiv})

    def unary(self):
        op = self.take_op("-", "+", "~")
        if op is None:
            return self.power()
        f = self.unary()
        return _un(op, f)

    def power(self):
        f = self.postfix()
        while self.take_op("^", ".^"):
            # MATLAB: the right operand may carry its own signs (2^-2),
            # and chained powers group to the left.
            signs = []
            while (op := self.take_op("-", "+", "~")) is not None:
                signs.append(op)
            g = self.postfix()
            for op in reversed(signs):
                g = _un(op, g)
            f = _bin(mlab.power, f, g)
        return f

    def postfix(self):
        t = self.peek()
        if t is None:
            self.fail("it ends too early.")
        self.k += 1
        kind, val, pos, is_call = t
        if kind == "num":
            return lambda p, x, v=val: v
        if kind == "op" and val == "(":
            f = self.oror()
            if not self.take_op(")"):
                self.fail("a bracket is not closed.")
            return f
        if kind == "name":
            if is_call:
                return self.call(val)
            if val == self.variable:
                return lambda p, x: x
            if val in self.slots:
                i = self.slots[val]
                return lambda p, x, i=i: p[i]
            if val in CONSTANTS:
                return lambda p, x, v=CONSTANTS[val]: v
            self.fail(f"'{val}' is not a parameter, x, or a known constant.")
        self.fail(f"unexpected '{val}'.")

    def call(self, name):
        self.take_op("(")
        if name not in FUNCTIONS:
            self.fail(f"'{name}' is not a function a formula can use. Known: "
                      f"{', '.join(sorted(FUNCTIONS))}.")
        fn, nargs = FUNCTIONS[name]
        args = []
        if not self.take_op(")"):
            while True:
                args.append(self.oror())
                if self.take_op(")"):
                    break
                if not self.take_op(","):
                    self.fail(f"expected ',' or ')' in the call to {name}.")
        want = nargs if isinstance(nargs, tuple) else (nargs,)
        if len(args) not in want:
            self.fail(f"{name} takes {' or '.join(map(str, want))} input(s), "
                      f"got {len(args)}.")
        return lambda p, x, fn=fn, args=tuple(args): fn(*(a(p, x) for a in args))


def _scale(z, r):
    """complex z times real r part by part, as MATLAB does: (-Inf+0i)*1.5 is
    -Inf+0i, where a full complex product would give a NaN imaginary part."""
    z = np.asarray(z)
    r = np.asarray(r, dtype=float)
    shape = np.broadcast_shapes(z.shape, r.shape)
    out = np.empty(shape, dtype=complex)
    out.real = np.real(z) * r
    out.imag = np.imag(z) * r
    return out if out.ndim else complex(out)


def _mul(a, b):
    ca, cb = np.iscomplexobj(a), np.iscomplexobj(b)
    if ca and not cb:
        return _scale(a, b)
    if cb and not ca:
        return _scale(b, a)
    return np.multiply(a, b)


def _div(a, b):
    if np.iscomplexobj(a) and not np.iscomplexobj(b):
        return _cdiv_real(a, b)
    return np.true_divide(a, b)


def _cdiv_real(z, r):
    z = np.asarray(z)
    r = np.asarray(r, dtype=float)
    shape = np.broadcast_shapes(z.shape, r.shape)
    out = np.empty(shape, dtype=complex)
    out.real = np.real(z) / r
    out.imag = np.imag(z) / r
    return out if out.ndim else complex(out)


def _ldiv(a, b):
    return _div(b, a)


def _re(v):
    return np.real(v) if np.iscomplexobj(v) else v


def _cmp(fn):
    return lambda a, b: fn(_re(a), _re(b)).astype(float) if np.ndim(a) or np.ndim(b) \
        else float(fn(_re(a), _re(b)))


def _logic_and(a, b):
    r = np.logical_and(np.asarray(a) != 0, np.asarray(b) != 0)
    return r.astype(float) if r.ndim else float(r)


def _logic_or(a, b):
    r = np.logical_or(np.asarray(a) != 0, np.asarray(b) != 0)
    return r.astype(float) if r.ndim else float(r)


def _bin(fn, f, g):
    return lambda p, x: fn(f(p, x), g(p, x))


def _un(op, f):
    if op == "-":
        return lambda p, x: -f(p, x)
    if op == "+":
        return f
    return lambda p, x: _logic_not(f(p, x))


def _logic_not(a):
    r = np.asarray(a) == 0
    return r.astype(float) if r.ndim else float(r)


def compile_expression(expr: str, names: Sequence[str], variable: str = "x") -> Callable:
    """The formula as a function f(p, x), parameters in the order NAMES.
    VARIABLE is the name the formula uses for x."""
    slots = {n: k for k, n in enumerate(names)}
    tree = _Parser(expr, slots, variable).parse()

    def fcn(p, x):
        with np.errstate(all="ignore"):
            return tree(np.asarray(p, dtype=float).ravel(), x)

    fcn.expression = expr
    return fcn


def matlab_function(text: str) -> Callable:
    """A one-argument MATLAB anonymous function, "@(v) v*60", as a Python
    function, how saved metadata-rule transforms are read back."""
    m = re.match(r"^\s*@\s*\(\s*([A-Za-z]\w*)\s*\)\s*(.+)$", str(text), re.S)
    if not m:
        raise ModelError("raman:model:parseFailed",
                         f"'{text}' is not a one-argument function such as @(v) v*60.")
    f = compile_expression(m.group(2), [], variable=m.group(1))

    def g(v):
        r = f(np.zeros(0), v)
        return float(r) if np.ndim(r) == 0 else r

    g.text = str(text)
    return g


# --------------------------------------------------------------------------
#  fromExpression
# --------------------------------------------------------------------------
def from_expression(kind: str, name: str, expr: str, *, param_names=None, defaults=None,
                    lower=None, upper=None, unit=None, description=None, fixed=None,
                    label: str = "", register: bool = False) -> Component:
    """Build a model component from a formula typed as text.

    Write the formula in terms of x; every other symbol becomes a fitted
    parameter, in the order it first appears (or in PARAM_NAMES' order).

    Example
        c = from_expression("background", "expTail", "A*exp(-x/tau) + c0",
                            defaults=[500, 150, 20], lower=[0, 1, 0], upper=[1e5, 1e4, 1e4])
    """
    expr = str(expr).strip()
    if not expr:
        raise ModelError("raman:model:emptyExpression", "The expression is empty.")

    # --- Reject anything that is not a single mathematical expression ------
    # (So, as in MATLAB, == <= >= ~= are refused too; < and > are allowed.)
    if any(ch in expr for ch in (";", "=", "@", "!", "`")):
        raise ModelError(
            "raman:model:unsafeExpression",
            "The expression may only be a single formula: no ';', '=', '@' or shell "
            f"characters. Received: {expr}")

    symbols = symbols_in(expr)
    if not param_names:
        pnames = symbols
    else:
        pnames = [str(s) for s in param_names]
        unknown = [s for s in symbols if s not in pnames]
        if unknown:
            raise ModelError(
                "raman:model:unknownSymbol",
                f"The expression uses '{', '.join(unknown)}', which is not in the declared "
                f"parameter list ({', '.join(pnames)}) and is not a known function or 'x'.")
    if not pnames:
        raise ModelError(
            "raman:model:noParameters",
            f"The expression '{expr}' has no free parameters: it depends only on x, "
            "so there is nothing to fit.")

    n = len(pnames)
    d = _fill_or(defaults, np.ones(n), n, "Defaults")
    lo = _fill_or(lower, -np.inf * np.ones(n), n, "Lower")
    hi = _fill_or(upper, np.inf * np.ones(n), n, "Upper")
    un = _fill_or_str(unit, n)
    de = _fill_or_str(description, n)
    fx = np.zeros(n, bool) if fixed is None or np.size(fixed) == 0 else fixed

    # Defaults of 1 can sit outside user-supplied bounds; nudge them inside
    # rather than failing, since the bounds are the deliberate statement of intent.
    if defaults is None or np.size(defaults) == 0:
        d = np.fmin(np.fmax(d, lo), hi)
        d[~np.isfinite(d)] = 1

    fcn = compile_expression(expr, pnames)

    # Smoke-test it before handing it to the fitter.
    try:
        probe = np.asarray(fcn(d, np.linspace(1, 100, 7)))
    except ModelError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ModelError("raman:model:evalFailed",
                         f"The expression '{expr}' does not evaluate: {e}") from e
    if probe.size != 7:
        raise ModelError(
            "raman:model:notVectorised",
            f"The expression '{expr}' returned {probe.size} values for 7 x points; it "
            "must be elementwise in x.")

    c = Component(name=name, kind=kind, fcn=fcn,
                  params=params(pnames, d, lo, hi, fixed=fx, unit=un, description=de),
                  description=label or expr, source="expression", expression=expr)
    if register:
        from .library import register as reg
        reg(c)
    return c


def _fill_or(v, dflt, n, what):
    if v is None or np.size(v) == 0:
        return np.array(dflt, dtype=float)
    v = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    if v.size == 1:
        return np.repeat(v, n)
    if v.size != n:
        raise ModelError(
            "raman:model:sizeMismatch",
            f"{what} has {v.size} entries but the expression has {n} parameter(s). Give one "
            "value per parameter, one value for all of them, or none at all.")
    return v.copy()


def _fill_or_str(v, n):
    if v is None or (not isinstance(v, str) and len(v) == 0):
        return [""] * n
    if isinstance(v, str):
        return [v] * n
    v = [str(s) for s in v]
    return v * n if len(v) == 1 else v
