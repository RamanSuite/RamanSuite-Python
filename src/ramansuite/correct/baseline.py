"""Smooth baseline by asymmetric penalised least squares (port of baseline.m).

    minimise  sum_i w_i (y_i - z_i)^2  +  lambda * sum_i (d^2 z_i)^2

"arpls" (Baek et al., Analyst 140 (2015) 250, the default) sets the weights
from the noise of the points below the baseline; "als" (Eilers & Boelens 2005)
gives points above weight P and below 1 - P.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..spectrum import SpectrumError
from ..spectrum_set import SpectrumSet
from ..util import mlab


def baseline(s, *, method: str = "arpls", lam: float = 1e6, p: float = 0.01, max_iter: int = 50,
             region=None):
    """(corrected, baseline). LAM is MATLAB's Lambda (smoothness)."""
    if method not in ("arpls", "als"):
        raise SpectrumError("raman:correct:badMethod", 'method must be "arpls" or "als".')
    if not lam > 0 or not (0 < p <= 0.5) or max_iter < 1:
        raise SpectrumError("raman:correct:badOption", "lam > 0, 0 < p <= 0.5 and max_iter >= 1.")
    if isinstance(s, SpectrumSet):
        out, base = s, s
        for k in range(s.n_spectra):
            a, b = baseline(s.get(k), method=method, lam=lam, p=p, max_iter=max_iter, region=region)
            out = out.set(k, a)
            base = base.set(k, b)
        return out.add_history("baseline", dict(method=method, lambda_=lam, p=p,
                                                region=[] if region is None else list(region))), base
    x, y = s.x, s.y
    k = np.isfinite(y)
    if region is not None and len(region):
        r = sorted(region)
        k = k & (x >= r[0]) & (x <= r[1])
    if np.count_nonzero(k) < 5:
        raise SpectrumError("raman:correct:baselineRange",
                            f"Too few points of '{s.name}' to find a baseline ({np.count_nonzero(k)}).")
    z = np.zeros(y.shape)
    z[k] = _fit_baseline(y[k], method, lam, p, max_iter)
    params = dict(method=method, lambda_=lam, p=p, region=[] if region is None else list(region))
    return s.with_y(y - z, "baseline", params), s.with_y(z, "baseline (the curve subtracted)", params)


def _fit_baseline(y, method, lam, p, max_iter):
    n = y.size
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    H = lam * (D.T @ D)
    w = np.ones(n)
    for _ in range(int(max_iter)):
        W = sparse.diags(w, 0, shape=(n, n), format="csc")
        z = spsolve((W + H).tocsc(), w * y)
        d = y - z
        if method == "als":
            w_new = p * (d > 0) + (1 - p) * (d <= 0)
        else:
            dn = d[d < 0]
            if dn.size < 2:
                break
            m = mlab.mean(dn)
            sd = mlab.std(dn)
            if not sd > 0:
                break
            # A logistic step: about 1 below the noise band, about 0 above it
            w_new = 1 / (1 + np.exp(np.fmin(2 * (d - (2 * sd - m)) / sd, 700)))
        if np.linalg.norm(w - w_new) / max(np.linalg.norm(w), mlab.EPS) < 1e-6:
            w = w_new
            break
        w = w_new
    W = sparse.diags(w, 0, shape=(n, n), format="csc")
    return spsolve((W + H).tocsc(), w * y)
