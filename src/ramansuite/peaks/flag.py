"""The quality checks applied to a track table (flag.m).

Row checks: not fitted / not converged / at bound / NaN / low R2 / weak.
Track checks (each track against its own neighbours): jump, big error,
narrow, off by default, because a mode that moves fast near a transition
is the result, not a defect.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _raise(flag, reason, m, msg):
    """Append MSG (scalar or one per row of M) to the reasons of rows M."""
    rows = np.flatnonzero(m)
    if rows.size == 0:
        return
    msgs = [msg] * rows.size if isinstance(msg, str) else list(msg)
    for i, s in zip(rows, msgs):
        reason[i] = (reason[i] + "; " + s) if reason[i] else s
        flag[i] = True


def _median(v):
    return float(np.median(v)) if v.size else math.nan


def flag(T: pd.DataFrame, var: str = "", *, r2_min: float = 0.90, jump_factor: float = math.inf,
         err_factor: float = math.inf, min_fraction: float = 0.01, narrow_factor: float = 0.0):
    """(flag, reason): a bool per row and a readable reason."""
    n = len(T)
    flg = np.zeros(n, bool)
    reason = [""] * n
    has = T.columns.__contains__

    unfit = ~T["Fitted"].to_numpy(bool) if has("Fitted") else np.zeros(n, bool)
    fitted = ~unfit
    _raise(flg, reason, unfit, "not fitted")
    if has("Converged"):
        _raise(flg, reason, fitted & ~T["Converged"].to_numpy(bool), "not converged")
    if has("AtBound"):
        _raise(flg, reason, fitted & T["AtBound"].to_numpy(bool), "at bound")
    done = ~fitted
    for c in ("Centre", "Centre_err", "FWHM", "FWHM_err", "Area"):
        if not has(c):
            continue
        m = ~done & ~np.isfinite(T[c].to_numpy(float))
        _raise(flg, reason, m, c + " is not a number")
        done = done | m
    if has("R2"):
        r2 = T["R2"].to_numpy(float)
        with np.errstate(invalid="ignore"):
            m = fitted & np.isfinite(r2) & (r2 < r2_min)
        _raise(flg, reason, m, ["low R2 (%.4f)" % v for v in r2[m]])
    if has("Fraction"):
        fr = T["Fraction"].to_numpy(float)
        with np.errstate(invalid="ignore"):
            m = fitted & np.isfinite(fr) & (fr < min_fraction)
        _raise(flg, reason, m, ["weak (%.1f%% of the spectrum)" % (100 * v) for v in fr[m]])

    if not has("Term") or n == 0:
        return flg, reason

    terms = T["Term"].astype(str).to_numpy()
    for g in sorted(set(terms)):
        k = np.flatnonzero(terms == g)
        if k.size < 3:
            continue
        if has("Centre"):
            c = T["Centre"].to_numpy(float)[k]
            d = np.abs(np.diff(c))
            med = _median(d[np.isfinite(d)])
            if math.isfinite(med) and med > 0:
                with np.errstate(invalid="ignore"):
                    hits = np.flatnonzero(d > jump_factor * med)
                for i in hits:
                    _raise(flg, reason, _one(n, k[i + 1]),
                           "jump of %.3g (typical step %.3g)" % (d[i], med))
        if has("Centre_err"):
            e = T["Centre_err"].to_numpy(float)[k]
            with np.errstate(invalid="ignore"):
                med_e = _median(e[np.isfinite(e) & (e > 0)])
            if math.isfinite(med_e) and med_e > 0:
                with np.errstate(invalid="ignore"):
                    hits = np.flatnonzero(e > err_factor * med_e)
                for i in hits:
                    _raise(flg, reason, _one(n, k[i]),
                           "centre error %.3g vs typical %.3g" % (e[i], med_e))
        if has("FWHM"):
            w = T["FWHM"].to_numpy(float)[k]
            med_w = _median(w[np.isfinite(w)])
            if math.isfinite(med_w) and med_w > 0:
                with np.errstate(invalid="ignore"):
                    hits = np.flatnonzero(w < narrow_factor * med_w)
                for i in hits:
                    _raise(flg, reason, _one(n, k[i]),
                           "FWHM %.3g, far below the track median %.3g" % (w[i], med_w))
    return flg, reason


def _one(n, i):
    m = np.zeros(n, bool)
    m[i] = True
    return m
