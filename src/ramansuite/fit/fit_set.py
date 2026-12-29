"""Fit one model to every spectrum in a set, seeding each from the last (fitSet.m).

SEQUENTIAL SEEDING is the point: neighbouring spectra look almost identical, so
the previous solution is a far better guess than any default, and it keeps a
peak label on the same physical mode all the way along.

Options
  order    "ascending" | "descending" (by the series variable), "asis"
           (default), "reverse", "outward" (start first, then both ways), or a
           list of 0-based spectrum indices: exactly those, in that order.
  start    index to begin from, for "outward" (default: the middle)
  seed     "previous" (default) | "model" | "data"
  bounds   "model" (default) | "follow" (centre windows slide with the seed)
  range, weights, solver, multi_start, jitter, background, confidence,
  max_iterations: passed to fit_spectrum.
  progress fn(j, n, name) called before each fit (j counts from 1)
  monitor  one Monitor for every fit, so one stop button stops the run
  prepare  fn(M, x, y) -> M, applied to each starting model with that
           spectrum's data in the fit range (e.g. auto_bounds)
  verbose  print a line per spectrum
  continue_on_error  record a failure and carry on (default True)
"""

from __future__ import annotations

import builtins
import math
import sys
import time

import numpy as np

from ..model import ModelError
from ..spectrum_set import SpectrumSet
from ..util import mlab
from .fit_spectrum import fit_spectrum
from .model import Model
from .monitor import FitCancelled
from .series import Series


def fit_set(S: SpectrumSet, model, *, range=(-math.inf, math.inf), weights="none",
            solver="auto", seed="previous", bounds="model", order="asis", start=None,
            multi_start=1, jitter=0.08, background="free", confidence=0.95,
            max_iterations=600, progress=None, monitor=None, prepare=None, verbose=False,
            continue_on_error=True) -> Series:
    if not isinstance(S, SpectrumSet):
        raise ModelError("raman:fit:notASet",
                         f"fit_set expects a SpectrumSet; got a {type(S).__name__}. For one "
                         "spectrum use fit_spectrum.")
    if not isinstance(model, Model):
        model = Model(model)
    n = S.n_spectra
    if n == 0:
        raise ModelError("raman:fit:emptySet", "The set holds no spectra.")
    if seed not in ("previous", "model", "data"):
        raise ModelError("raman:fit:badSeed",
                         f'Seed must be "previous", "model" or "data"; got "{seed}".')

    seq = fit_order(order, start, n, S)
    results = [None] * n
    errs = [""] * n
    ok = np.zeros(n, bool)
    for k in set(builtins.range(n)) - set(seq.tolist()):
        errs[k] = "not selected"

    current = model
    t0 = time.perf_counter()
    seed_mode = "data" if seed == "data" else "model"

    for j, k in enumerate(seq):
        s = S.get(k)
        if progress is not None:
            progress(j + 1, seq.size, s.name)
        use = current if seed == "previous" else model
        if bounds == "follow" and seed == "previous":
            use = _recentre_bounds(use, model)
        try:
            if prepare is not None:
                kx = (s.x >= range[0]) & (s.x <= range[1]) & np.isfinite(s.y)
                use = prepare(use, s.x[kx], s.y[kx])
            R = fit_spectrum(s, use, range=range, weights=weights, solver=solver,
                             seed=seed_mode, multi_start=multi_start, jitter=jitter,
                             background=background, monitor=monitor, confidence=confidence,
                             max_iterations=max_iterations)
            results[k] = R
            ok[k] = True
            if seed == "previous":
                # Carry the solution forward but keep the *original* bounds.
                current = model.set_values(R.p)
            if verbose:
                print(f"  [{j + 1:3d}/{seq.size:3d}] {s.name:<28} R2 = {R.gof['R2']:.5f}  "
                      f"RMSE = {R.gof['RMSE']:.4g}{_bound_note(R)}")
        except FitCancelled:
            raise
        except Exception as e:  # noqa: BLE001 - recorded, and the run carries on
            errs[k] = str(e)
            if verbose:
                print(f"  [{j + 1:3d}/{seq.size:3d}] {s.name:<28} FAILED: {e}", file=sys.stderr)
            if not continue_on_error:
                raise

    F = Series(results=results, ok=ok, errors=errs, template=model, meta=S.meta.copy(),
               name=S.name, range=tuple(range), order=seq,
               elapsed=time.perf_counter() - t0)
    if verbose:
        print(f"  {F.n_fitted} of {n} fitted in {F.elapsed:.1f} s")
    return F


def fit_order(mode, start, n: int, S: SpectrumSet) -> np.ndarray:
    """The 0-based sequence the spectra are fitted in."""
    if not isinstance(mode, str):
        seq = []
        for v in np.asarray(mode, dtype=float).ravel():
            if not np.isfinite(v):
                continue
            k = int(mlab.mround(v))
            if 0 <= k < n and k not in seq:
                seq.append(k)
        if not seq:
            raise ModelError("raman:fit:emptyOrder",
                             f"The custom order names no spectrum between 0 and {n - 1}.")
        return np.array(seq, dtype=int)
    m = mode.lower()
    if m in ("ascending", "descending"):
        v = np.arange(n, dtype=float)
        if not S.meta.empty:
            for cand in ("Temperature", "Pressure", "Field", "Position", "Time"):
                if cand in S.vars:
                    col = S.meta[cand]
                    if col.dtype.kind in "fi" and np.all(np.isfinite(col.to_numpy(dtype=float))):
                        v = col.to_numpy(dtype=float)
                        break
        return mlab.sort_index(v, descending=m == "descending")
    if m == "asis":
        return np.arange(n)
    if m == "reverse":
        return np.arange(n - 1, -1, -1)
    if m == "outward":
        st = max(0, int(mlab.mround(n / 2)) - 1) if start is None else int(mlab.mround(start))
        st = min(max(st, 0), n - 1)
        seq = [st]
        up, dn = st + 1, st - 1
        while up <= n - 1 or dn >= 0:
            if up <= n - 1:
                seq.append(up)
                up += 1
            if dn >= 0:
                seq.append(dn)
                dn -= 1
        return np.array(seq, dtype=int)
    raise ModelError("raman:fit:badOrder",
                     'Order must be "ascending", "descending", "asis", "reverse", "outward" '
                     f'or a list of indices; got "{mode}".')


def _recentre_bounds(M: Model, template: Model) -> Model:
    """Slide each centre's window along with the carried-forward seed."""
    names = M.param_names
    tw = template.param_names
    lo, hi = template.lower(), template.upper()
    v = M.start()
    lk = M.bounds_locked()
    for i, name in enumerate(names):
        if lk[i] or name.split(".")[1] not in ("xc", "w0", "x0") or name not in tw:
            continue
        j = tw.index(name)
        if not (math.isfinite(lo[j]) and math.isfinite(hi[j])):
            continue
        win = (hi[j] - lo[j]) / 2
        M = M.set_param(name, lower=v[i] - win, upper=v[i] + win)
    return M


def _bound_note(R) -> str:
    nb = int(np.count_nonzero(R.at_bound))
    if nb == 0 and R.converged:
        return ""
    if not R.converged:
        return "   <- did not converge"
    return f"   <- {nb} at bound"
