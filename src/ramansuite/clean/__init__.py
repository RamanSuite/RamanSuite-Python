"""Cleaning: cosmic rays, bad points, joining windows (+raman/+clean).

Ports of cosmic.m, deletePoints.m and stitch.m. Spectrum indices are 0-based.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..spectrum import Spectrum, interp1
from ..spectrum_set import SpectrumSet
from ..util import mlab


# =========================================================================
#  cosmic
# =========================================================================
def cosmic(S: SpectrumSet, *, threshold: float = 5, width: int = 3, spectra=None):
    """(cleaned set, found): cosmic-ray spikes found from the modified z-score
    of the first differences (Whitaker & Hayes 2018) and bridged."""
    if not threshold > 0 or width < 1 or int(width) != width:
        raise ValueError("threshold must be positive and width a positive integer.")
    k = list(range(S.n_spectra)) if spectra is None or len(spectra) == 0 else [int(i) for i in spectra]
    rows = []
    for i in k:
        s = S.get(i)
        y, runs = _repair(s.x, s.y, threshold, int(width))
        if not runs:
            continue
        for a, b in runs:
            diff = s.y[a:b + 1] - y[a:b + 1]
            peak, j = mlab.vmax(diff)
            rows.append(dict(Spectrum=i, Name=s.name, Position=s.x[a + j], Points=b - a + 1,
                             Height=peak))
        S = S.set(i, s.with_(y=y))
    found = pd.DataFrame(rows, columns=["Spectrum", "Name", "Position", "Points", "Height"])
    S = S.add_history("cosmic", dict(threshold=threshold, width=width, spectra=k,
                                     spikes=len(found)))
    return S, found


def _repair(x, y, thr, width):
    """The spikes of one spectrum, bridged. RUNS is [(first, last)] per spike."""
    runs = []
    y = np.asarray(y, float).copy()
    n = y.size
    if n < 5:
        return y, runs
    d = np.diff(y)
    med = mlab.median(d)
    mad = mlab.median(np.abs(d - med))
    if mad == 0:
        mad = mlab.mean(np.abs(d - med)) / 1.2533
    if not mad > 0:
        return y, runs
    z = 0.6745 * (d - med) / mad
    y0 = y.copy()
    nz = z.size
    j = 0  # MATLAB j = 1: the step from point j into point j+1
    while j < nz:
        if z[j] > thr:
            jump = y0[j + 1] - y0[j]
            b = -1
            for m in range(1, min(width, nz - j - 1) + 1):
                if z[j + m] < -thr and y0[j + m + 1] - y0[j] < jump / 2:
                    b = j + m  # last point of the spike
                    break
            a = j + 1  # first point of the spike
            quiet = (j == 0 or abs(z[j - 1]) < thr) and (b + 1 > nz - 1 or abs(z[b + 1]) < thr)
            if b >= 0 and quiet and a > 0 and b < n - 1:
                y[a:b + 1] = interp1([x[a - 1], x[b + 1]], [y0[a - 1], y0[b + 1]], x[a:b + 1])
                runs.append((a, b))
                j = b + 1
                continue
        j += 1
    return y, runs


# =========================================================================
#  deletePoints
# =========================================================================
def delete_points(S: SpectrumSet, rng, *, spectra=None, how: str = "bridge") -> SpectrumSet:
    """Bridge (straight line from the neighbours) or cut the points lo <= x <= hi."""
    if how not in ("bridge", "cut"):
        raise ValueError('how must be "bridge" or "cut".')
    lo, hi = sorted(float(v) for v in rng)
    k = list(range(S.n_spectra)) if spectra is None or len(spectra) == 0 else [int(i) for i in spectra]
    if how == "cut":
        out = S.copy()
        if out.is_shared:
            keep = ~((out.x >= lo) & (out.x <= hi))
            if keep.all():
                return S
            out.x = out.x[keep]
            out.Y = out.Y[:, keep]
        else:
            new = []
            for s in out.ragged:
                keep = ~((s.x >= lo) & (s.x <= hi))
                new.append(s.with_(x=s.x[keep], y=s.y[keep]))
            out.ragged = new
        return out.add_history("deletePoints", dict(range=[lo, hi], how="cut", spectra="all"))
    n = 0
    for i in k:
        s = S.get(i)
        inside = (s.x >= lo) & (s.x <= hi)
        if not inside.any() or np.count_nonzero(~inside) < 2:
            continue
        y = s.y.copy()
        y[inside] = interp1(s.x[~inside], y[~inside], s.x[inside], "linear", True)
        S = S.set(i, s.with_(y=y))
        n += 1
    return S.add_history("deletePoints", dict(range=[lo, hi], how="bridge", spectra=k, n=n))


# =========================================================================
#  stitch
# =========================================================================
def stitch(S: SpectrumSet, *, groups=None, overlap: str = "scale"):
    """(joined set, info): spectra measured in overlapping windows joined into
    one per group, in order of where each window starts."""
    if overlap not in ("scale", "average", "first"):
        raise ValueError('overlap must be "scale", "average" or "first".')
    if groups is None or len(groups) == 0:
        groups = [list(range(S.n_spectra))]
    elif np.ndim(groups[0]) == 0:
        groups = [list(groups)]
    spectra = [S.get(i) for i in range(S.n_spectra)]
    drop = np.zeros(S.n_spectra, bool)
    rows = []
    for gi, grp in enumerate(groups):
        members = []
        for m in grp:
            m = int(mlab.mround(m))
            if 0 <= m < S.n_spectra and m not in members:
                members.append(m)
        if len(members) < 2:
            continue
        starts = [mlab.vmin(spectra[m].x)[0] for m in members]
        members = [members[i] for i in mlab.sort_index(np.array(starts))]
        joined = spectra[members[0]]
        o = np.argsort(joined.x, kind="stable")
        xj, yj = joined.x[o], joined.y[o]
        for m in members[1:]:
            s = spectra[m]
            o = np.argsort(s.x, kind="stable")
            xj, yj, wdt, f = _join(xj, yj, s.x[o], s.y[o], overlap)
            rows.append(dict(Group=gi, Window=m, Overlap=wdt, Factor=f))
        spectra[members[0]] = Spectrum(xj, yj, x_unit=joined.x_unit, y_unit=joined.y_unit,
                                       name=joined.name, meta=joined.meta, source=joined.source)
        drop[members[1:]] = True
    keep = np.flatnonzero(~drop)
    S2 = SpectrumSet([spectra[i] for i in keep], name=S.name, force_ragged=True)
    if not S.meta.empty:
        S2.meta = S.meta.iloc[keep].reset_index(drop=True)
    S2.history = list(S.history)
    info = pd.DataFrame(rows, columns=["Group", "Window", "Overlap", "Factor"])
    S2 = S2.add_history("stitch", dict(groups=groups, overlap=overlap,
                                       factors=info["Factor"].tolist()))
    return S2, info


def _join(xa, ya, xb, yb, how):
    """Window B joined onto A (A starts first)."""
    lo = max(mlab.vmin(xa)[0], mlab.vmin(xb)[0])
    hi = min(mlab.vmax(xa)[0], mlab.vmax(xb)[0])
    f = 1.0
    if not hi > lo:
        tail = xb > mlab.vmax(xa)[0]
        return np.concatenate([xa, xb[tail]]), np.concatenate([ya, yb[tail]]), 0.0, f
    width = hi - lo
    in_a = (xa >= lo) & (xa <= hi)
    if how == "scale" and np.count_nonzero(in_a) >= 3:
        yA = ya[in_a]
        b_on_a = interp1(xb, yb, xa[in_a], "linear")
        ok = np.isfinite(b_on_a)
        den = float(np.sum(b_on_a[ok] ** 2))
        if np.count_nonzero(ok) >= 3 and den > 0:
            f = float(np.sum(yA[ok] * b_on_a[ok]) / den)
    yb = f * yb
    before = xa < lo
    after = xb > hi
    x = np.concatenate([xa[before], xa[in_a], xb[after]])
    if how == "first":
        yo = ya[in_a]
    else:
        t = (xa[in_a] - lo) / (hi - lo)
        b_on = interp1(xb, yb, xa[in_a], "linear", True)
        yo = (1 - t) * ya[in_a] + t * b_on
    y = np.concatenate([ya[before], yo, yb[after]])
    tail_a = xa > hi
    if tail_a.any() and mlab.vmax(xb)[0] < mlab.vmax(xa)[0]:
        x = np.concatenate([x, xa[tail_a]])
        y = np.concatenate([y, ya[tail_a]])
    _, first = np.unique(x, return_index=True)
    first = np.sort(first)  # unique(x, "stable")
    x, y = x[first], y[first]
    o = np.argsort(x, kind="stable")
    return x[o], y[o], width, f
