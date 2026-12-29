"""Starting models, seeds and bounds read from the data.

Ports of detectPeaks.m, autoModel.m, seedPeak.m, seedPeaks.m, seedShape.m,
autoBounds.m, setResolution.m, keepHeight.m and termShape.m. Every rule,
threshold and constant is the MATLAB one; indices are 0-based.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from ..model import Component, ModelError
from ..model import get as get_component
from ..spectrum import Spectrum, as_spectrum, interp1
from ..util import mlab
from ..util.mlab import EPS
from ..util.signal import findpeaks, movmean
from .model import Model

CENTRE = ("xc", "w0", "x0", "centre", "center", "pos")
WIDTH = ("w", "wG", "wL", "Gamma", "gamma", "fwhm", "FWHM", "sigma")
AMP = ("A", "I", "amp", "Amplitude", "height", "h")


# =========================================================================
#  termShape / keepHeight / setResolution
# =========================================================================
def term_shape(comp, p):
    """(x_peak, fwhm, height) of one peak term, measured off its own curve."""
    if not isinstance(comp, Component):
        comp = get_component(str(comp))
    pn = list(comp.param_names)
    p = np.asarray(p, dtype=float).ravel()
    ic = next((i for i, n in enumerate(pn) if n in CENTRE + ()), None)
    iw = np.array([n in WIDTH for n in pn])
    xc = 0.0 if ic is None else p[ic]
    W = float(np.sum(np.abs(p[iw])))
    if not W > 0:
        W = max(abs(xc), 1) * 0.05
    xs = np.linspace(xc - 25 * W, xc + 25 * W, 8001)
    x_peak, fwhm, height = xc, math.nan, 0.0
    try:
        f = comp.eval(p, xs)
    except Exception:  # noqa: BLE001
        return x_peak, fwhm, height
    height, k = mlab.vmax(f)
    x_peak = xs[k]
    if not height > 0:
        return x_peak, fwhm, 0.0
    above = f >= height / 2
    l = k
    while l > 0 and above[l - 1]:
        l -= 1
    r = k
    while r < xs.size - 1 and above[r + 1]:
        r += 1
    return x_peak, xs[r] - xs[l], height


def keep_height(M: Model, label: str, height: float) -> Model:
    """Rescale a peak's amplitude so it is HEIGHT tall again."""
    t = M.term_index(label)
    T = M.terms[t]
    pn = list(T.comp.param_names)
    ia = next((i for i, n in enumerate(pn) if n in AMP), None)
    if ia is None or not height > 0:
        return M
    _, _, now = term_shape(T.comp, T.p0)
    if not now > 0:
        return M
    v = T.p0[ia] * height / now
    name = f"{T.label}.{pn[ia]}"
    if v > T.upper[ia]:
        M = M.set_param(name, upper=v * 1.5)
    return M.set_param(name, value=v)


def set_resolution(M: Model, res: float, *, fix: bool = True, labels=()) -> Model:
    """Put the instrument resolution into every Voigt's wG, keeping each peak's
    FWHM (through wL) and height (through A). Voigt FWHM after Olivero &
    Longbothum (1977): F = 0.5346 wL + sqrt(0.2166 wL^2 + wG^2)."""
    if not res > 0:
        raise ModelError("raman:fit:badResolution", "The resolution must be positive.")
    for t in range(M.n_terms):
        T = M.terms[t]
        pn = list(T.comp.param_names)
        if "wG" not in pn or "wL" not in pn:
            continue
        if labels and T.label not in labels:
            continue
        iG, iL = pn.index("wG"), pn.index("wL")
        _, F, H = term_shape(T.comp, T.p0)
        if not F > 0:
            F = 0.5346 * T.p0[iL] + math.sqrt(0.2166 * T.p0[iL] ** 2 + T.p0[iG] ** 2)
        wL = _lorentz_part(F, res)
        base = T.label + "."
        M = _widen(M, base + "wG", res)
        M = M.set_param(base + "wG", value=res, fixed=fix)
        if not T.fixed[iL]:
            M = _widen(M, base + "wL", wL)
            M = M.set_param(base + "wL", value=wL)
        if H > 0:
            M = keep_height(M, T.label, H)
    return M


def _lorentz_part(F, G):
    """The wL that, with wG = G, gives a Voigt of FWHM F."""
    if F <= G * 1.0001:
        return max(0.02 * G, 1e-3)
    a, b, c = 0.0692, -1.0692 * F, F ** 2 - G ** 2
    wL = (-b - math.sqrt(max(b ** 2 - 4 * a * c, 0))) / (2 * a)
    return max(wL, 1e-3)


def _widen(M: Model, name: str, v: float) -> Model:
    t, p = M.param_index(name)
    if name in M.locked_bounds:
        return M
    if v < M.terms[t].lower[p]:
        M = M.set_param(name, lower=v)
    if v > M.terms[t].upper[p]:
        M = M.set_param(name, upper=v)
    return M


# =========================================================================
#  seedPeak
# =========================================================================
def seed_peak(comp, pos: float, height: float, width: float, *, centre_window=math.nan,
              width_factor: float = 6, bound: bool = True):
    """(p0, lb, ub) placing any peak component at POS, about HEIGHT tall and
    WIDTH wide. The amplitude is found numerically, so "A" may mean a height,
    an area or anything else."""
    if not isinstance(comp, Component):
        comp = get_component(str(comp))
    width = max(abs(width), 1e-3)
    names = list(comp.param_names)
    p0 = np.array(comp.params.default, dtype=float)
    lb = np.array(comp.params.lower, dtype=float)
    ub = np.array(comp.params.upper, dtype=float)
    is_c = np.array([n in CENTRE for n in names])
    is_w = np.array([n in WIDTH for n in names])
    p0[is_c] = pos
    nw = int(is_w.sum())
    if nw == 1:
        p0[is_w] = width
    elif nw > 1:
        p0[is_w] = 0.6 * width

    ia = next((i for i, n in enumerate(names) if n in AMP), None)
    if ia is None:
        ia = next((i for i in range(len(names)) if not is_c[i] and not is_w[i]), None)
    if ia is not None and height != 0:
        probe = p0.copy()
        if probe[ia] == 0:
            probe[ia] = 1
        xp = _colon(pos - 4 * width, width / 20, pos + 4 * width)
        if xp.size < 10:
            xp = np.linspace(pos - 4 * width, pos + 4 * width, 200)
        try:
            yp = comp.eval(probe, xp)
            peak = mlab.vmax(np.abs(yp))[0]
            if np.isfinite(peak) and peak > 0:
                p0[ia] = probe[ia] * height / peak * _sign1(yp)
        except Exception:  # noqa: BLE001 - keeps its defaults, as in MATLAB
            pass

    if bound:
        win = 3 * width if math.isnan(centre_window) else centre_window
        lb[is_c] = np.fmax(lb[is_c], pos - win)
        ub[is_c] = np.fmin(ub[is_c], pos + win)
        f = max(width_factor, 1.01)
        lb[is_w] = np.fmax(lb[is_w], width / f * 0.1)
        ub[is_w] = np.fmin(ub[is_w], width * f)

    bad = lb > ub
    lb[bad] = comp.params.lower[bad]
    ub[bad] = comp.params.upper[bad]
    p0 = np.fmin(np.fmax(p0, lb), ub)
    return p0, lb, ub


def _sign1(y):
    k = mlab.argmax(np.abs(y))
    s = float(np.sign(y[k]))
    return 1.0 if s == 0 else s


def _colon(a, step, b) -> np.ndarray:
    """MATLAB a:step:b."""
    if step == 0 or (b - a) / step < 0 or not np.isfinite((b - a) / step):
        return np.zeros(0)
    n = int(math.floor((b - a) / step + 1e-10)) + 1
    return a + step * np.arange(n)


# =========================================================================
#  detectPeaks
# =========================================================================
def detect_peaks(x, y=None, *, sigma: float = 3, shoulders: bool = True, max_peaks=math.inf,
                 smooth: float = 5, scales: float = 4, min_separation=math.nan,
                 range=(-math.inf, math.inf)) -> pd.DataFrame:
    """Peaks where the slope turns, kept only Sigma times the noise above their
    surroundings; shoulders from dips in the curvature. One row per peak, in
    x order: Position, Height, Width, Prominence, SNR, Kind. The noise sigma,
    threshold and windows are in the frame's ``attrs``."""
    if isinstance(x, Spectrum):
        x, y = x.x, x.y
    x = mlab.column(x)
    y = mlab.column(y)
    k = (x >= range[0]) & (x <= range[1]) & np.isfinite(x) & np.isfinite(y)
    x, y = x[k], y[k]
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    n = x.size
    T = _empty_peaks()
    if n < 7:
        return T
    dx = mlab.median(np.diff(x))

    d = np.diff(y)
    sig = 1.4826 * mlab.median(np.abs(d - mlab.median(d))) / math.sqrt(2)
    if not sig > 0:
        sig = float(np.spacing(mlab.vmax(np.abs(y))[0]))

    w = max(5, 2 * math.floor(smooth / 2) + 1)
    cols = {k: [] for k in ("pos", "hgt", "prom", "wid", "snr", "kind")}
    used = []
    for _ in np.arange(max(1, int(mlab.mround(scales)))):
        if w > math.floor(n / 3):
            break
        C = _detect_at(x, y, w, dx, sig, sigma, shoulders)
        for key in cols:
            cols[key].extend(C[key])
        used.append(w)
        w = 2 * w + 1
    pos = np.array(cols["pos"], dtype=float)
    if pos.size == 0:
        return T
    hgt = np.array(cols["hgt"], dtype=float)
    prom = np.array(cols["prom"], dtype=float)
    wid = np.array(cols["wid"], dtype=float)
    snr = np.array(cols["snr"], dtype=float)
    kind = np.array(cols["kind"], dtype=object)

    # One detection per peak: the finest scale to claim a place keeps it.
    sep = min_separation if math.isfinite(min_separation) else 3 * dx
    keep = np.zeros(pos.size, bool)
    best = snr.copy()
    for i in np.arange(pos.size):
        lim = np.fmax(sep, 0.5 * np.fmin(wid[i], wid))
        near = keep & (np.abs(pos - pos[i]) < lim)
        if near.any():
            j = int(np.flatnonzero(near)[0])
            best[j] = max(best[j], snr[i])
        else:
            keep[i] = True
    snr = best
    # No seed is wider than the gap to its nearest neighbour.
    idx = np.flatnonzero(keep)
    if idx.size > 1:
        p = pos[idx]
        for j in np.arange(idx.size):
            gap = np.min(np.abs(np.delete(p, j) - p[j]))
            wid[idx[j]] = min(wid[idx[j]], gap)
    if math.isfinite(max_peaks):
        idx = np.flatnonzero(keep)
        o2 = mlab.sort_index(snr[idx], descending=True)
        keep[idx[o2[max(1, int(mlab.mround(max_peaks))):]]] = False
    T = pd.DataFrame(dict(Position=pos[keep], Height=hgt[keep], Width=wid[keep],
                          Prominence=prom[keep], SNR=snr[keep], Kind=list(kind[keep])))
    T = T.iloc[mlab.sort_index(T["Position"].to_numpy())].reset_index(drop=True)
    T.attrs = dict(Sigma=sig, Threshold=sigma, Windows=used)
    return T


def _empty_peaks() -> pd.DataFrame:
    return pd.DataFrame(dict(Position=pd.Series(dtype=float), Height=pd.Series(dtype=float),
                             Width=pd.Series(dtype=float), Prominence=pd.Series(dtype=float),
                             SNR=pd.Series(dtype=float), Kind=pd.Series(dtype=object)))


def _detect_at(x, y, w, dx, sigma, thresh, shoulders) -> dict:
    """Maxima and shoulders at one smoothing window."""
    n = y.size
    h = (w - 1) // 2
    ys, d1, d2, c0, c2 = _savgol(y, w, dx)
    sigS = sigma * np.linalg.norm(c0)
    sigC = sigma * np.linalg.norm(c2) * 2 / dx ** 2
    inner = np.zeros(n, bool)
    inner[h:n - h] = True
    out = {k: [] for k in ("pos", "hgt", "prom", "wid", "snr", "kind")}

    # maxima: the slope turns from + to -
    turn = np.flatnonzero((d1[:-1] > 0) & (d1[1:] <= 0))
    pick = np.unique(turn + (ys[turn + 1] > ys[turn]))
    pick = pick[inner[pick]]
    valley = np.concatenate([[0], np.flatnonzero((d1[:-1] < 0) & (d1[1:] >= 0)) + 1, [n - 1]])
    for i in pick:
        left = valley[valley < i]
        L = left[-1] if left.size else 0
        right = valley[valley > i]
        R = right[0] if right.size else n - 1
        il = L + int(np.argmin(ys[L:i + 1]))
        vl = ys[il]
        ir = i + int(np.argmin(ys[i:R + 1]))
        vr = ys[ir]
        p = ys[i] - max(vl, vr)
        if p < thresh * sigS:
            continue
        base = vl + (vr - vl) * (x[i] - x[il]) / max(x[ir] - x[il], EPS)
        hh = ys[i] - base
        out["pos"].append(x[i])
        out["hgt"].append(max(hh, p))
        out["prom"].append(p)
        out["wid"].append(_half_width(x, ys, i, ys[i] - max(hh, p) / 2, dx))
        out["snr"].append(p / sigS)
        out["kind"].append("peak")

    if shoulders:
        m = np.flatnonzero((d2[1:-1] < d2[:-2]) & (d2[1:-1] <= d2[2:])) + 1
        m = m[inner[m] & (d2[m] < 0)]
        pk0 = np.array(out["pos"], dtype=float)
        wd0 = np.array(out["wid"], dtype=float)
        for i in m:
            if -d2[i] < thresh * sigC:
                continue
            if pk0.size and np.any(np.abs(x[i] - pk0) < np.fmax(0.5 * wd0, 3 * dx)):
                continue
            a = np.flatnonzero(d2[:i + 1] >= 0)
            b = np.flatnonzero(d2[i:] >= 0)
            da = x[i] - x[a[-1]] if a.size else math.inf
            db = x[b[0] + i] - x[i] if b.size else math.inf
            half = min(da, db)
            if not math.isfinite(half):
                continue
            fw = max(2 * math.sqrt(3) * half, 3 * dx)
            hh = -d2[i] * fw ** 2 / 8  # Lorentzian: y''(0) = -8 H / FWHM^2
            if not hh > thresh * sigS:
                continue
            out["pos"].append(x[i])
            out["hgt"].append(hh)
            out["prom"].append(hh)
            out["wid"].append(fw)
            out["snr"].append(-d2[i] / sigC)
            out["kind"].append("shoulder")
    return out


def _savgol(y, w, dx):
    """Savitzky-Golay smoothing and first two derivatives, quadratic fit, as
    convolutions. Half a window at each end is left as the data."""
    n = y.size
    h = (w - 1) // 2
    t = np.arange(-h, h + 1, dtype=float)
    A = np.column_stack([np.ones(w), t, t ** 2])
    Cf = np.linalg.solve(A.T @ A, A.T)
    c0, c1, c2 = Cf[0], Cf[1], Cf[2]
    ys = np.convolve(y, c0[::-1], mode="same")
    d1 = np.convolve(y, c1[::-1], mode="same") / dx
    d2 = 2 * np.convolve(y, c2[::-1], mode="same") / dx ** 2
    e = np.r_[0:h, n - h:n]
    g1 = np.gradient(y, dx)
    g2 = np.gradient(g1, dx)
    ys[e], d1[e], d2[e] = y[e], g1[e], g2[e]
    return ys, d1, d2, c0, c2


def _half_width(x, ys, i, level, dx):
    n = ys.size
    a = np.flatnonzero(ys[:i + 1] < level)
    b = np.flatnonzero(ys[i:] < level)
    a = a[-1] if a.size else 0
    b = b[0] + i if b.size else n - 1
    return max(x[b] - x[a], 3 * dx)


# =========================================================================
#  autoModel
# =========================================================================
def auto_model(s, *, range=(-math.inf, math.inf), peaks=math.inf, sigma: float = 3,
               shoulders: bool = True, shape: str = "lorentzian", background: str = "linear",
               labels=(), min_separation=math.nan, smooth: float = 5, name: str = ""):
    """A starting model: a background plus one peak term per candidate.
    Returns (model, seeds). PEAKS is a count or a list of positions."""
    if not isinstance(s, Spectrum):
        s = as_spectrum(s, "spectrum")
    k = (s.x >= range[0]) & (s.x <= range[1]) & np.isfinite(s.y)
    if np.count_nonzero(k) < 5:
        raise ModelError("raman:fit:emptyRange",
                         f"Range [{range[0]:g} {range[1]:g}] leaves too few points "
                         f"({np.count_nonzero(k)}).")
    x, y = s.x[k], s.y[k]
    M = Model(name=name)
    if background:
        M = M.add(get_component(background), label="bg", seed_x=x, seed_y=y)

    if np.ndim(peaks) > 0 and np.size(peaks) > 1:
        pos = np.asarray(peaks, dtype=float).ravel()
        wid = np.full(pos.size, max((mlab.vmax(x)[0] - mlab.vmin(x)[0]) / 40,
                                    10 * mlab.median(np.abs(np.diff(x)))))
        a1 = (y[-1] - y[0]) / max(EPS, x[-1] - x[0])
        base = y[0] + a1 * (pos - x[0])
        hgt = interp1(x, y, pos, "linear", extrap=True) - base
        seeds = pd.DataFrame(dict(Position=pos, Height=hgt, Width=wid, Prominence=hgt))
    else:
        n = float(np.asarray(peaks).ravel()[0]) if np.ndim(peaks) else float(peaks)
        seeds = detect_peaks(x, y, sigma=sigma, shoulders=shoulders, max_peaks=n,
                             min_separation=min_separation, smooth=smooth)
    if seeds.empty:
        warnings.warn(f"No peak stood {sigma:g} sigma above the noise in "
                      f"[{mlab.vmin(x)[0]:g} {mlab.vmax(x)[0]:g}]; the model has only a "
                      "background. Lower Sigma or give explicit positions.", stacklevel=2)
        return M, seeds

    comp = get_component(shape)
    if comp.kind != "peak":
        warnings.warn(f"Component '{comp.name}' is a {comp.kind}, not a peak; using it anyway.",
                      stacklevel=2)
    for i in np.arange(len(seeds)):
        label = labels[i] if i < len(labels) else f"p{i + 1}"
        p0, lb, ub = seed_peak(comp, seeds["Position"].iat[i], seeds["Height"].iat[i],
                               seeds["Width"].iat[i], width_factor=3,
                               centre_window=seeds["Width"].iat[i])
        M = M.add(comp, label=label, p0=p0, lower=lb, upper=ub)
    return M, seeds


# =========================================================================
#  seedPeaks
# =========================================================================
def seed_peaks(x, y=None, *, n: float = 6, range=(-math.inf, math.inf),
               min_prominence: float = 0.02, min_separation=math.nan, smooth: float = 5,
               baseline: str = "linear") -> pd.DataFrame:
    """Candidate peak positions to seed a fit with (findpeaks on a lightly
    smoothed, baseline-levelled copy); Position, Height, Width, Prominence."""
    if isinstance(x, Spectrum):
        x, y = x.x, x.y
    x = mlab.column(x)
    y = mlab.column(y)
    if x.size != y.size:
        raise ModelError("raman:fit:sizeMismatch", f"x has {x.size} points but y has {y.size}.")
    k = (x >= range[0]) & (x <= range[1]) & np.isfinite(y)
    x, y = x[k], y[k]
    empty = pd.DataFrame(dict(Position=[], Height=[], Width=[], Prominence=[]), dtype=float)
    if x.size < 5:
        return empty
    yd = y.copy()
    if baseline == "linear":
        a1 = (y[-1] - y[0]) / max(EPS, x[-1] - x[0])
        yd = y - (y[0] + a1 * (x - x[0]))
    ys = movmean(yd, max(1, int(mlab.mround(smooth))))
    span = mlab.vmax(ys)[0] - mlab.vmin(ys)[0]
    if span <= 0:
        return empty
    min_prom = min_prominence * span
    min_sep = 0.01 * (mlab.vmax(x)[0] - mlab.vmin(x)[0]) if math.isnan(min_separation) else min_separation
    pk, pos, wid, prom = findpeaks(ys, x, min_peak_prominence=min_prom, min_peak_distance=min_sep)
    if pos.size == 0:
        return empty
    ord_ = mlab.sort_index(prom, descending=True)[:min(prom.size, max(1, int(mlab.mround(n))))]
    pos, pk, prom, wid = pos[ord_], pk[ord_], prom[ord_], wid[ord_]
    hgt = interp1(x, y, pos, "linear", True) - interp1(x, y - yd, pos, "linear", True)
    bad = ~np.isfinite(hgt)
    hgt[bad] = pk[bad]
    wid[~np.isfinite(wid) | (wid <= 0)] = max(min_sep, (mlab.vmax(x)[0] - mlab.vmin(x)[0]) / 50)
    T = pd.DataFrame(dict(Position=pos, Height=hgt, Width=wid, Prominence=prom))
    return T.iloc[mlab.sort_index(T["Position"].to_numpy())].reset_index(drop=True)


# =========================================================================
#  seedShape
# =========================================================================
def seed_shape(M: Model, label: str, x, y) -> Model:
    """Start one term where it fits the data best, by a coarse grid over its
    nonlinear parameters with the linear ones solved by least squares."""
    x = mlab.column(x)
    y = mlab.column(y)
    if label not in M.labels or x.size < 3:
        return M
    t = M.labels.index(label)
    T = M.terms[t]
    c = T.comp
    p = T.p0.copy()
    lb, ub = T.lower.copy(), T.upper.copy()
    np_ = p.size
    movable = ~T.fixed & np.array([s == "" for s in T.tie])

    others = M.eval(M.start(), x) - _safe_eval(c, p, x)
    target = y - others
    lin = np.array([bool(movable[a]) and _is_linear(c, p, a, x) for a in range(np_)])
    srch = np.flatnonzero(movable & ~lin & np.isfinite(lb) & np.isfinite(ub) & (ub > lb))
    lin_idx = np.flatnonzero(lin)
    if lin_idx.size == 0 and srch.size == 0:
        return M

    vals = []
    for a in srch:
        if lb[a] > 0 and ub[a] / lb[a] > 30:
            v = np.logspace(math.log10(lb[a]), math.log10(ub[a]), 9)[1:-1]
        else:
            v = np.linspace(lb[a], ub[a], 9)[1:-1]
        vals.append(np.unique(np.append(v, p[a])))
    nv = [v.size for v in vals]
    total = int(np.prod(nv)) if nv else 1
    cap = 800
    if total > cap:
        rs = np.random.RandomState(1)  # MATLAB RandStream("mt19937ar", Seed=1)
        pick = np.ceil(rs.random_sample(cap) * total).astype(int)
    else:
        pick = np.arange(1, total + 1)

    best = p.copy()
    best_sse = float(np.sum((target - _safe_eval(c, p, x)) ** 2))
    for i in pick:
        q = p.copy()
        if srch.size:
            sub = np.unravel_index(i - 1, nv, order="F")
            for kk, a in enumerate(srch):
                q[a] = vals[kk][sub[kk]]
        q, sse = _solve_linear(c, q, lin_idx, lb, ub, x, target)
        if sse < best_sse:
            best_sse, best = sse, q
    if not np.array_equal(best, p):
        for a in range(np_):
            if movable[a] and best[a] != p[a]:
                M = M.set_param(f"{T.label}.{c.param_names[a]}", value=best[a])
    return M


def _solve_linear(c, q, lin_idx, lb, ub, x, target):
    sse = math.inf
    f0 = _safe_eval(c, q, x)
    if not np.all(np.isfinite(f0)):
        return q, sse
    if lin_idx.size:
        G = np.zeros((x.size, lin_idx.size))
        base = q.copy()
        base[lin_idx] = 0
        g0 = _safe_eval(c, base, x)
        for kk, a in enumerate(lin_idx):
            e = base.copy()
            e[a] = 1
            G[:, kk] = _safe_eval(c, e, x) - g0
        if np.all(np.isfinite(G)) and np.all(np.isfinite(g0)):
            coef, *_ = np.linalg.lstsq(G, target - g0, rcond=None)  # lsqminnorm
            coef = np.fmin(np.fmax(coef, lb[lin_idx]), ub[lin_idx])
            q = q.copy()
            q[lin_idx] = coef
            f0 = _safe_eval(c, q, x)
    if np.all(np.isfinite(f0)):
        sse = float(np.sum((target - f0) ** 2))
    return q, sse


def _is_linear(c, p, a, x) -> bool:
    h = max(abs(p[a]), 1)
    q = p.copy()
    q[a] = p[a] - h
    f0 = _safe_eval(c, q, x)
    q[a] = p[a]
    f1 = _safe_eval(c, q, x)
    q[a] = p[a] + h
    f2 = _safe_eval(c, q, x)
    q[a] = p[a] + 3 * h
    f3 = _safe_eval(c, q, x)
    F = np.concatenate([f0, f1, f2, f3])
    if not np.all(np.isfinite(F)):
        return False
    sc = max(np.max(np.abs(F)), EPS)
    return bool(np.max(np.abs(f2 - f0)) > 1e-9 * sc
                and np.max(np.abs(f2 - 2 * f1 + f0)) <= 1e-8 * sc
                and np.max(np.abs((f3 - f2) / 2 - (f2 - f0) / 2)) <= 1e-8 * sc)


def _safe_eval(c, p, x):
    try:
        return c.eval(p, x)
    except Exception:  # noqa: BLE001
        return np.full(x.shape, np.nan)


# =========================================================================
#  autoBounds
# =========================================================================
AB_CENTRE = ("xc", "w0", "x0", "centre", "center", "pos", "x1", "x2")
AB_WIDTH = ("w", "wG", "wL", "Gamma", "gamma", "fwhm", "FWHM", "sigma", "w1", "w2", "tau", "xT")


def auto_bounds(M: Model, x, y, *, mode: str = "data", only=()):
    """Finite bounds for every free parameter, read from the data.
    Returns (model, notes). MODE "fill" only replaces infinite bounds."""
    if mode not in ("data", "fill"):
        raise ModelError("raman:fit:badMode", 'mode must be "data" or "fill".')
    notes: list[str] = []
    x = mlab.column(x)
    y = mlab.column(y)
    k = np.isfinite(x) & np.isfinite(y)
    x, y = x[k], y[k]
    if x.size < 5 or M.n_terms == 0:
        return M, notes
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    dx = mlab.median(np.diff(x))
    if not dx > 0:
        dx = (mlab.vmax(x)[0] - mlab.vmin(x)[0]) / x.size
    span = mlab.vmax(x)[0] - mlab.vmin(x)[0]
    Ymax = mlab.vmax(np.abs(y))[0]
    d = np.diff(y)
    noise = 1.4826 * mlab.median(np.abs(d - mlab.median(d))) / math.sqrt(2)
    ctx = dict(x=x, y=y, dx=dx, span=span, Ymax=Ymax, noise=noise)

    names = M.param_names
    locked = M.bounds_locked()
    ties = M.ties()
    fixed = M.fixed()
    lo, hi, v = M.lower(), M.upper(), M.start()

    i0 = 0
    for T in M.terms:
        c = T.comp
        m = T.p0.size
        ii = np.arange(i0, i0 + m)
        i0 += m
        if only and T.label not in only:
            continue
        pn = list(c.param_names)
        dlo, dup = c.bounds()
        p = T.p0
        new_lo, new_hi = lo[ii].copy(), hi[ii].copy()
        if c.kind == "peak":
            new_lo, new_hi, note = _peak_bounds(c, p, pn, new_lo, new_hi, ctx)
        else:
            new_lo, new_hi, note = _background_bounds(c, p, pn, new_lo, new_hi, ctx)
        notes.append(f"{T.label}: {note}")
        new_lo = np.fmax(new_lo, dlo)
        new_hi = np.fmin(new_hi, dup)
        new_lo = np.fmin(new_lo, p)
        new_hi = np.fmax(new_hi, p)
        for a in range(m):
            j = ii[a]
            if fixed[j] or locked[j] or ties[j]:
                continue
            if mode == "fill":
                if np.isinf(lo[j]) and np.isfinite(new_lo[a]):
                    lo[j] = new_lo[a]
                if np.isinf(hi[j]) and np.isfinite(new_hi[a]):
                    hi[j] = new_hi[a]
            else:
                if np.isfinite(new_lo[a]):
                    lo[j] = new_lo[a]
                if np.isfinite(new_hi[a]):
                    hi[j] = new_hi[a]
            if lo[j] >= hi[j]:
                pad = max(abs(v[j]), 1) * 1e-3
                lo[j], hi[j] = v[j] - pad, v[j] + pad

    for j, name in enumerate(names):
        if fixed[j] or locked[j] or ties[j]:
            continue
        M = M.set_param(name, lower=lo[j], upper=hi[j])
    return M, notes


def _shape_of(c, p, ctx):
    x, span = ctx["x"], ctx["span"]
    xs = np.linspace(mlab.vmin(x)[0] - 0.1 * span, mlab.vmax(x)[0] + 0.1 * span, 6001)
    try:
        f = c.eval(p, xs)
    except Exception:  # noqa: BLE001
        return math.nan, math.nan, 0.0
    H, k = mlab.vmax(f)
    xp = xs[k]
    if not H > 0:
        return xp, math.nan, 0.0
    above = f >= H / 2
    l = k
    while l > 0 and above[l - 1]:
        l -= 1
    r = k
    while r < xs.size - 1 and above[r + 1]:
        r += 1
    return xp, xs[r] - xs[l], H


def _measure(xc, F0, ctx):
    x, y, dx, noise = ctx["x"], ctx["y"], ctx["dx"], ctx["noise"]
    s = dict(ok=False, x=xc, F=math.nan, H=math.nan, hwl=math.nan, hwr=math.nan)
    W = max(F0, 5 * dx)
    near = np.abs(x - xc) <= W
    wide = np.abs(x - xc) <= 3 * W
    if np.count_nonzero(near) < 3 or np.count_nonzero(wide) < 5:
        return s
    floor_y = mlab.vmin(y[wide])[0]
    xi = np.flatnonzero(near)
    ym, kk = mlab.vmax(y[xi])
    k = xi[kk]
    H = ym - floor_y
    if not H > 3 * max(noise, EPS):
        return s
    half = floor_y + H / 2
    l = k
    while l > 0 and y[l - 1] >= half and abs(x[l - 1] - xc) <= 3 * W:
        l -= 1
    r = k
    while r < x.size - 1 and y[r + 1] >= half and abs(x[r + 1] - xc) <= 3 * W:
        r += 1
    xl, xr = x[l], x[r]
    if l > 0:
        xl = _interp2(y[l - 1], y[l], x[l - 1], x[l], half)
    if r < x.size - 1:
        xr = _interp2(y[r], y[r + 1], x[r], x[r + 1], half)
    F = xr - xl
    if not F > dx:
        return s
    return dict(ok=True, x=x[k], F=F, H=H, hwl=x[k] - xl, hwr=xr - x[k])


def _interp2(y1, y2, x1, x2, yq):
    """MATLAB interp1([y1 y2], [x1 x2], yq): NaN outside, sorted by y."""
    if y1 == y2:
        return math.nan if yq != y1 else x1
    if y1 > y2:
        y1, y2, x1, x2 = y2, y1, x2, x1
    if yq < y1 or yq > y2:
        return math.nan
    return x1 + (yq - y1) * (x2 - x1) / (y2 - y1)


def _peak_bounds(c, p, pn, nl, nh, ctx):
    dx, span, noise, y = ctx["dx"], ctx["span"], ctx["noise"], ctx["y"]
    ic = next((i for i, n in enumerate(pn) if n in AB_CENTRE), None)
    iw = [i for i, n in enumerate(pn) if n in AB_WIDTH]
    ia = next((i for i, n in enumerate(pn) if n in AMP), None)
    if ia is None:
        ia = next((i for i in range(len(pn)) if i != ic and i not in iw), None)
    own_x, own_F, own_H = _shape_of(c, p, ctx)
    xc = own_x if ic is None else p[ic]
    F0 = own_F if own_F > 0 else max(span / 40, 4 * dx)
    meas = _measure(xc, F0, ctx)
    if meas["ok"]:
        F, H = meas["F"], meas["H"]
        note = f"measured at {meas['x']:.4g}: FWHM {F:.3g}, height {H:.3g}"
    else:
        F, H = F0, mlab.vmax(y)[0] - mlab.vmin(y)[0]
        note = "too weak to measure; bounded from its own shape"
    if ic is not None:
        if meas["ok"]:
            dl = max(0.5 * meas["hwl"], 2 * dx)
            dr = max(0.5 * meas["hwr"], 2 * dx)
            nl[ic] = min(xc, meas["x"]) - dl
            nh[ic] = max(xc, meas["x"]) + dr
        else:
            nl[ic] = xc - max(F, 3 * dx)
            nh[ic] = xc + max(F, 3 * dx)
    for a in iw:
        nl[a] = max(0.01, dx / 10) if pn[a] in ("wG", "wL") else max(dx / 2, F / 4)
        nh[a] = 3 * F
    if ia is not None:
        q = p.copy()
        for a in iw:
            q[a] = max(nh[a], p[a])
        if q[ia] == 0:
            q[ia] = 1
        _, _, h_wide = _shape_of(c, q, ctx)
        if h_wide > 0:
            nh[ia] = abs(q[ia]) * 1.5 * max(H, noise) / h_wide
        else:
            nh[ia] = max(abs(p[ia]), 1) * 10
        nl[ia] = 0
    for a in np.flatnonzero(~np.isfinite(nl) | ~np.isfinite(nh)):
        s = max(abs(p[a]), 1)
        if not np.isfinite(nl[a]):
            nl[a] = p[a] - 10 * s
        if not np.isfinite(nh[a]):
            nh[a] = p[a] + 10 * s
    return nl, nh, note


def _background_bounds(c, p, pn, nl, nh, ctx):
    x, dx, span, Ymax = ctx["x"], ctx["dx"], ctx["span"], ctx["Ymax"]
    note = "bounded by the data's range"
    is_pos = np.array([n in AB_CENTRE for n in pn])
    is_wid = np.array([n in AB_WIDTH and n not in AMP for n in pn])
    npar = len(pn)
    lin = np.zeros(npar, bool)
    G = np.zeros((x.size, npar))
    for a in range(npar):
        lin[a], g0, g1 = _linear_in(c, p, a, x)
        if lin[a]:
            G[:, a] = g1 - g0
    K_joint = _joint_limits(G[:, lin], Ymax)
    kj = np.zeros(npar)
    kj[lin] = K_joint
    dl, _ = c.bounds()
    for a in range(npar):
        if lin[a]:
            unit = mlab.vmax(np.abs(G[:, a]))[0]
            if kj[a] > 0:
                K = kj[a]
            elif unit > 0:
                K = 2 * Ymax / unit
            else:
                K = 10 * max(abs(p[a]), 1)
            nl[a] = 0 if (pn[a] in AMP + ("c0",) or dl[a] >= 0) else -K
            nh[a] = K
        elif is_pos[a]:
            nl[a] = mlab.vmin(x)[0] - span
            nh[a] = mlab.vmax(x)[0] + span
        elif is_wid[a]:
            nl[a] = dx / 2
            nh[a] = 10 * span
        else:
            s = max(abs(p[a]), 1)
            nl[a] = p[a] - 10 * s
            nh[a] = p[a] + 10 * s
        if not np.isfinite(nl[a]):
            nl[a] = p[a] - 10 * max(abs(p[a]), 1)
        if not np.isfinite(nh[a]):
            nh[a] = p[a] + 10 * max(abs(p[a]), 1)
    return nl, nh, note


def _linear_in(c, p, a, x):
    """Is the term an affine function of parameter A? (and g0, g1)."""
    h = max(abs(p[a]), 1)
    try:
        q = p.copy()
        q[a] = 0
        g0 = c.eval(q, x)
        q[a] = 1
        g1 = c.eval(q, x)
        q[a] = 2
        g2 = c.eval(q, x)
        q[a] = p[a] - h
        f0 = c.eval(q, x)
        q[a] = p[a]
        f1 = c.eval(q, x)
        q[a] = p[a] + h
        f2 = c.eval(q, x)
    except Exception:  # noqa: BLE001
        return False, None, None
    all6 = np.concatenate([g0, g1, g2, f0, f1, f2])
    if not np.all(np.isfinite(all6)):
        return False, g0, g1
    sc = max(np.max(np.abs(all6)), EPS)
    unit = np.max(np.abs(g1 - g0))
    ok = bool(unit > 1e-9 * sc
              and np.max(np.abs(g2 - 2 * g1 + g0)) <= 1e-8 * sc
              and np.max(np.abs(f2 - 2 * f1 + f0)) <= 1e-8 * sc
              and np.max(np.abs((f2 - f0) / (2 * h) - (g1 - g0))) <= 1e-8 * sc)
    return ok, g0, g1


def _joint_limits(G, Ymax):
    """Bounds on the coefficients of a term linear in several parameters at once."""
    m = G.shape[1]
    K = np.zeros(m)
    if m < 2:
        return K
    d = np.linalg.norm(G, axis=0)
    if np.any(d == 0) or not np.all(np.isfinite(d)):
        return K
    Gs = G / d
    A = Gs.T @ Gs
    c = np.linalg.cond(A, 1)
    if not np.isfinite(c) or 1 / c < 1e-13:
        return K
    v = np.diag(np.linalg.inv(A))
    K = 2 * Ymax * math.sqrt(G.shape[0]) * np.sqrt(np.fmax(v, 0)) / d
    K[~np.isfinite(K)] = 0
    return K
