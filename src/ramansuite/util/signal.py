"""MATLAB signal helpers the fitting code relies on: movmean and findpeaks.

``findpeaks`` follows the Signal Processing Toolbox's order of work, which is
not scipy.signal.find_peaks's: local maxima (the first point of a flat top),
then prominence and the half-prominence width from the prominence bases, then
MinPeakProminence, then MinPeakDistance (tallest first, in x units), and the
peaks returned in x order.
"""

from __future__ import annotations

import numpy as np


def movmean(y, k) -> np.ndarray:
    """MATLAB movmean(y, k): centred window, shrinking at the ends.
    An even k takes k/2 points before and k/2-1 after."""
    y = np.asarray(y, dtype=float).ravel()
    k = int(k)
    n = y.size
    if k <= 1 or n == 0:
        return y.copy()
    before = k // 2 if k % 2 == 0 else (k - 1) // 2
    after = k // 2 - 1 if k % 2 == 0 else (k - 1) // 2
    c = np.concatenate([[0.0], np.cumsum(y)])
    i = np.arange(n)
    lo = np.maximum(i - before, 0)
    hi = np.minimum(i + after, n - 1)
    return (c[hi + 1] - c[lo]) / (hi - lo + 1)


def findpeaks(y, x=None, *, min_peak_prominence: float = 0.0, min_peak_distance: float = 0.0):
    """[pks, locs, widths, proms] = findpeaks(y, x, MinPeakProminence=..., MinPeakDistance=...)."""
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    x = np.arange(1, n + 1, dtype=float) if x is None else np.asarray(x, dtype=float).ravel()
    empty = (np.zeros(0),) * 4
    if n < 3:
        return empty

    ipk = _local_maxima(y)
    if ipk.size == 0:
        return empty

    # prominence and its bases
    prom = np.zeros(ipk.size)
    ilb = np.zeros(ipk.size, int)
    irb = np.zeros(ipk.size, int)
    for j, i in enumerate(ipk):
        L = i
        while L > 0 and y[L - 1] <= y[i]:
            L -= 1
        R = i
        while R < n - 1 and y[R + 1] <= y[i]:
            R += 1
        seg_l = y[L:i + 1]
        seg_r = y[i:R + 1]
        il = L + int(np.argmin(seg_l))
        ir = i + int(np.argmin(seg_r))
        ilb[j], irb[j] = il, ir
        prom[j] = y[i] - max(y[il], y[ir])

    keep = prom >= min_peak_prominence
    ipk, prom, ilb, irb = ipk[keep], prom[keep], ilb[keep], irb[keep]
    if ipk.size == 0:
        return empty

    # widths at half prominence
    wid = np.zeros(ipk.size)
    for j, i in enumerate(ipk):
        ref = y[i] - prom[j] / 2
        a = i
        while a >= ilb[j] and y[a] > ref:
            a -= 1
        xl = x[ilb[j]] if a < ilb[j] else _linterp(x[a], x[a + 1], y[a], y[a + 1], ref)
        b = i
        while b <= irb[j] and y[b] > ref:
            b += 1
        xr = x[irb[j]] if b > irb[j] else _linterp(x[b], x[b - 1], y[b], y[b - 1], ref)
        wid[j] = xr - xl

    # separation: the tallest first, anything within the distance of it goes
    if min_peak_distance > 0 and ipk.size > 1:
        order = np.argsort(-y[ipk], kind="stable")
        locs = x[ipk][order]
        delete = np.zeros(order.size, bool)
        for i in range(order.size):
            if not delete[i]:
                delete |= (locs >= locs[i] - min_peak_distance) & (locs <= locs[i] + min_peak_distance)
                delete[i] = False
        sel = np.sort(order[~delete])
        ipk, prom, wid = ipk[sel], prom[sel], wid[sel]

    return y[ipk], x[ipk], wid, prom


def _local_maxima(y) -> np.ndarray:
    """Indices of local maxima; a flat top counts once, at its first point."""
    n = y.size
    t = np.concatenate([[np.nan], y, [np.nan]])
    idx = np.arange(n + 2)
    neq = np.concatenate([[True], t[1:] != t[:-1]])
    # NaN != NaN is True, which keeps both padding NaNs, as in MATLAB
    tv = t[neq]
    ti = idx[neq]
    s = np.sign(np.diff(tv))
    s = np.where(np.isnan(s), 0, s)
    # MATLAB: sign(diff([NaN y NaN])) gives NaN at the ends, never a turn
    d = np.diff(s)
    imax = np.flatnonzero(d < 0) + 1
    # a maximum needs a rise before and a fall after
    ok = (s[imax - 1] > 0) & (s[imax] < 0)
    return ti[imax[ok]] - 1


def _linterp(xa, xb, ya, yb, ref):
    if yb == ya:
        return xa
    return xa + (xb - xa) * (ref - ya) / (yb - ya)
