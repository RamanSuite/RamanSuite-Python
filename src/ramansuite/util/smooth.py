"""Local quadratic regression smoothing: MATLAB's smooth(x, y, span, "loess").

Curve Fitting Toolbox's smooth.m does this two ways and the port keeps both:
on an evenly spaced x a fixed odd window whose weights are worked out once
and applied as a filter (with the ends done point by point), otherwise a
k-nearest-neighbour fit at every point. Weights are tricube, applied to the
rows of the least-squares problem as their square roots ((1-d^3)^1.5).
"""

from __future__ import annotations

import math

import numpy as np

EPS = float(np.finfo(float).eps)


def smooth_loess(x, y, span) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    if span < 1:
        span = math.ceil(span * n)
    span = int(math.floor(span))
    span = min(span, n)
    c = y.copy()
    if span <= 1 or n < 3:
        return c
    diffx = np.diff(x)
    if _uniform(diffx, x, y):
        span = 2 * (span // 2) + 1
        return _unifloess(y, span)
    return _loess_nonuniform(x, y, span)


def _uniform(diffx, x, y) -> bool:
    if np.any(np.isnan(y)) or np.any(np.isnan(x)):
        return False
    return bool(np.all(np.abs(np.diff(diffx)) <= EPS * max(abs(x[0]), abs(x[-1]))))


def _unifloess(y, span) -> np.ndarray:
    n = y.size
    if span > n:
        span = n if n % 2 else n - 1
    halfw = (span - 1) // 2
    d = np.abs(np.arange(1 - halfw, halfw, dtype=float))
    dmax = halfw
    x1 = np.arange(2, span, dtype=float) - (halfw + 1)
    weight = (1 - (d / dmax) ** 3) ** 1.5
    v = np.column_stack([np.ones(x1.size), x1, x1 ** 2])
    V = v * weight[:, None]
    Q, _ = np.linalg.qr(V)
    alpha = Q[halfw - 1, :] @ Q.T
    alpha = alpha * weight
    ys = np.convolve(y, alpha)[:n]          # filter(alpha, 1, y)
    out = ys.copy()
    out[halfw:n - halfw] = ys[span - 2:n - 1]
    x1 = np.arange(1, span, dtype=float)
    v = np.column_stack([np.ones(x1.size), x1, x1 ** 2])
    for j in range(1, halfw + 1):
        dd = np.abs(x1 - j)
        w = (1 - (dd / (span - j)) ** 3) ** 1.5
        V = v * w[:, None]
        Q, _ = np.linalg.qr(V)
        a = (Q[j - 1, :] @ Q.T) * w
        out[j - 1] = a @ y[:span - 1]
        out[n - j] = a @ y[::-1][:span - 1]
    return out


def _loess_nonuniform(x, y, span) -> np.ndarray:
    n = y.size
    c = y.copy()
    seps = math.sqrt(EPS)
    diffs = np.concatenate([[1.0], np.diff(x), [1.0]])
    finite = ~np.isnan(y)
    for i in range(n):
        if diffs[i] == 0:
            c[i] = c[i - 1]
            continue
        if np.count_nonzero(finite) <= span:
            idx = np.flatnonzero(finite)
        else:
            d = np.abs(x - x[i])
            dk = np.sort(d[finite])[span - 1]
            idx = np.flatnonzero((d <= dk) & finite)
        x1 = x[idx] - x[i]
        d1 = np.abs(x1)
        y1 = y[idx]
        maxd = d1.max()
        dn = d1 / maxd if maxd > 0 else d1
        w = (1 - dn ** 3) ** 1.5
        if np.all(w < seps):
            w[:] = 1
        v = np.column_stack([np.ones(x1.size), x1, x1 * x1]) * w[:, None]
        y1 = w * y1
        if v.shape[0] == v.shape[1]:
            v = np.vstack([v, np.zeros(v.shape[1])])
            y1 = np.append(y1, 0.0)
        b, *_ = np.linalg.lstsq(v, y1, rcond=None)
        c[i] = b[0]
    return c
