"""MATLAB semantics for the handful of built-ins whose numpy namesakes differ.

The port keeps every formula as written in MATLAB. Where a MATLAB built-in
behaves differently from the obvious numpy call, NaN handling in max/min,
rounding of halves, powers of negative numbers, the formula calls one of
these instead, so the numbers come out the same.
"""

from __future__ import annotations

import math

import numpy as np

EPS = float(np.finfo(float).eps)  # MATLAB eps, 2.220446049250313e-16
HC_OVER_KB = 1.4387768775039337  # cm K, CODATA 2018 (as in the MATLAB files)


# --- two-argument max/min: MATLAB ignores NaN ----------------------------------
def fmax(a, b):
    """MATLAB max(a, b): elementwise, NaN loses to a number."""
    r = np.fmax(a, b)
    return float(r) if np.ndim(r) == 0 else r


def fmin(a, b):
    """MATLAB min(a, b): elementwise, NaN loses to a number."""
    r = np.fmin(a, b)
    return float(r) if np.ndim(r) == 0 else r


# --- one-argument max/min over a vector -----------------------------------------
def vmax(y):
    """MATLAB [m, k] = max(y) for a vector: NaN skipped; all NaN gives (NaN, 0).

    k is a 0-based index (MATLAB's k minus one).
    """
    y = np.asarray(y, dtype=float).ravel()
    if y.size == 0:
        return np.nan, -1
    ok = ~np.isnan(y)
    if not ok.any():
        return np.nan, 0
    k = int(np.nanargmax(y))
    return float(y[k]), k


def vmin(y):
    """MATLAB [m, k] = min(y) for a vector, as vmax."""
    y = np.asarray(y, dtype=float).ravel()
    if y.size == 0:
        return np.nan, -1
    ok = ~np.isnan(y)
    if not ok.any():
        return np.nan, 0
    k = int(np.nanargmin(y))
    return float(y[k]), k


def argmax(y):
    return vmax(y)[1]


def argmin(y):
    return vmin(y)[1]


def mrange(x):
    """MATLAB range(x) for a vector: max - min, NaN ignored."""
    return vmax(x)[0] - vmin(x)[0]


# --- statistics with MATLAB's defaults (NaN propagates) -------------------------
def mean(x):
    x = np.asarray(x, dtype=float).ravel()
    return float(np.mean(x)) if x.size else np.nan


def median(x):
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0 or np.isnan(x).any():
        return np.nan
    return float(np.median(x))


def std(x):
    """MATLAB std(x): normalised by N-1 (0 for a single value)."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return np.nan
    if x.size == 1:
        return 0.0 if np.isfinite(x[0]) else np.nan
    return float(np.std(x, ddof=1))


def mround(x):
    """MATLAB round: halves away from zero (numpy rounds them to even)."""
    x = np.asarray(x, dtype=float)
    r = np.sign(x) * np.floor(np.abs(x) + 0.5)
    return float(r) if r.ndim == 0 else r


def polyfit(x, y, n):
    """MATLAB polyfit(x, y, n): coefficients highest power first."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    V = np.vander(x, n + 1)
    c, *_ = np.linalg.lstsq(V, y, rcond=None)
    return c


def mldivide(A, b):
    """MATLAB A \\ b for a full-rank (square or tall) A."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if A.shape[0] == A.shape[1]:
        return np.linalg.solve(A, b)
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c


# --- powers and roots that turn complex the way MATLAB's do ---------------------
def _narrow(z):
    """MATLAB drops an all-zero imaginary part; so do we."""
    if np.iscomplexobj(z) and not np.any(np.imag(z) != 0):
        z = np.real(z)
    return z


def power(a, b):
    """MATLAB a.^b: a negative base to a non-integer power is complex."""
    with np.errstate(all="ignore"):
        a_arr = np.asarray(a)
        b_arr = np.asarray(b)
        if np.iscomplexobj(a_arr) or np.iscomplexobj(b_arr):
            return _narrow(np.power(a_arr.astype(complex), b_arr))
        a_f = a_arr.astype(float)
        b_f = b_arr.astype(float)
        bad = (a_f < 0) & np.isfinite(b_f) & (b_f != np.round(b_f))
        if np.any(bad):
            return _narrow(np.power(a_f.astype(complex), b_f))
        r = np.power(a_f, b_f)
        return float(r) if np.ndim(r) == 0 else r


def _promote(fn, bad):
    def f(x):
        with np.errstate(all="ignore"):
            x = np.asarray(x)
            if np.iscomplexobj(x) or np.any(bad(x)):
                return _narrow(fn(x.astype(complex)))
            r = fn(x.astype(float))
            return float(r) if np.ndim(r) == 0 else r
    return f


sqrt = _promote(np.sqrt, lambda x: x < 0)
log = _promote(np.log, lambda x: x < 0)
log10 = _promote(np.log10, lambda x: x < 0)
log2 = _promote(np.log2, lambda x: x < 0)
log1p = _promote(np.log1p, lambda x: x < -1)
asin = _promote(np.arcsin, lambda x: np.abs(x) > 1)
acos = _promote(np.arccos, lambda x: np.abs(x) > 1)
acosh = _promote(np.arccosh, lambda x: x < 1)
atanh = _promote(np.arctanh, lambda x: np.abs(x) > 1)


def mod(a, b):
    """MATLAB mod: result has the sign of b, and mod(a, 0) = a."""
    with np.errstate(all="ignore"):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        r = np.where(b == 0, a, a - np.floor(a / np.where(b == 0, 1, b)) * b)
        return float(r) if r.ndim == 0 else r


def rem(a, b):
    """MATLAB rem: result has the sign of a."""
    with np.errstate(all="ignore"):
        r = np.fmod(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        return float(r) if np.ndim(r) == 0 else r


def nthroot(x, n):
    """MATLAB nthroot: the real n-th root (negative x needs odd n)."""
    x = np.asarray(x, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(all="ignore"):
        r = np.sign(x) * np.abs(x) ** (1.0 / n)
        r = np.where((x < 0) & (np.mod(n, 2) != 1), np.nan, r)
    return float(r) if np.ndim(r) == 0 else r


def sort_index(v, descending: bool = False) -> np.ndarray:
    """MATLAB [~, k] = sort(v) / sort(v, "descend"), as 0-based indices.

    Stable for equal values. Numbers: NaN last when ascending, first when
    descending. Text: by character code.
    """
    v = np.asarray(v)
    if v.dtype.kind in "fiub":
        a = v.astype(float).ravel()
        nan = np.isnan(a)
        idx = np.arange(a.size)
        ok = idx[~nan]
        if descending:
            # stable descending: sort by -value, equal values keep their order
            ok = ok[np.argsort(-a[ok], kind="stable")]
            return np.concatenate([idx[nan], ok])
        ok = ok[np.argsort(a[ok], kind="stable")]
        return np.concatenate([ok, idx[nan]])
    s = [str(t) for t in v.ravel()]
    # Python's sort is stable in both directions, as MATLAB's is.
    return np.array(sorted(range(len(s)), key=lambda i: s[i], reverse=descending), dtype=int)


def make_valid_name(s: str) -> str:
    """MATLAB matlab.lang.makeValidName for the names the app builds."""
    import re
    t = re.sub(r"\s+(\w)", lambda m: m.group(1).upper(), str(s).strip())
    t = re.sub(r"[^A-Za-z0-9_]", "_", t)
    if not t or not t[0].isalpha():
        t = "x" + t
    return t[:63]


_STR2DOUBLE = None


def str2double(s) -> float:
    """MATLAB str2double for real numbers: surrounding blanks allowed, commas
    read as thousands separators, Inf/NaN accepted; anything else is NaN."""
    import re
    global _STR2DOUBLE
    if _STR2DOUBLE is None:
        _STR2DOUBLE = re.compile(
            r"^[+-]?(?:(?:\d[\d,]*\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?|inf|nan)$", re.IGNORECASE)
    t = str(s).strip()
    if not _STR2DOUBLE.match(t):
        return math.nan
    t = t.replace(",", "").replace("d", "e").replace("D", "e")
    try:
        return float(t)
    except ValueError:
        return math.nan


def matlab_regex(pattern: str) -> str:
    """A MATLAB regular expression in Python's syntax: named groups (?<name>...)
    become (?P<name>...). Use with re.ASCII, as MATLAB's \\w \\d \\s are ASCII."""
    import re
    return re.sub(r"\(\?<(?![=!])(\w+)>", r"(?P<\1>", str(pattern))


def column(x):
    """x as a float 1-D array (MATLAB's x(:))."""
    return np.asarray(x, dtype=float).ravel()


def is_valid_name(s: str) -> bool:
    """MATLAB isvarname: a letter, then letters, digits or underscores (max 63)."""
    return bool(s) and len(s) <= 63 and s[0].isascii() and s[0].isalpha() and all(
        c.isascii() and (c.isalnum() or c == "_") for c in s)


SQRT_PI = math.sqrt(math.pi)


def num2fmt(spec: str, v) -> str:
    """One number through a C format, NaN and Inf spelt as MATLAB's sprintf spells them."""
    v = float(v)
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return spec % v
