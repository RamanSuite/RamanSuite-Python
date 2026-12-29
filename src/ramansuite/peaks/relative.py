"""A peak quantity divided by that of a reference, spectrum by spectrum (relativeTo.m)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def relative_to(T: pd.DataFrame, qty: str, ref: str = "strongest"):
    """(v, e) for every row of the peak table T.

    REF "strongest": the largest QTY of any peak in that spectrum (reads 1);
    a peak label: that peak's QTY in the same spectrum; "" or "none": QTY.
    """
    q = T[qty].to_numpy(dtype=float)
    eq = np.full(q.shape, np.nan)
    if qty + "_err" in T.columns:
        eq = T[qty + "_err"].to_numpy(dtype=float)
    if ref in ("", "none"):
        return q.copy(), eq.copy()
    idx = T["Index"].to_numpy()
    if ref == "strongest":
        r = np.empty(q.shape)
        for g in np.unique(idx):
            m = idx == g
            z = q[m]
            z = z[np.isfinite(z)]
            r[m] = np.max(np.concatenate([z, [-np.inf]]))
        er = np.zeros(r.shape)
    else:
        is_ref = T["Term"].astype(str).to_numpy() == ref
        r = np.full(q.shape, np.nan)
        er = np.full(q.shape, np.nan)
        ref_rows = np.flatnonzero(is_ref)
        ref_idx = idx[ref_rows]
        for i in range(q.size):
            hit = np.flatnonzero(ref_idx == idx[i])
            if hit.size:
                r[i] = q[ref_rows[hit[0]]]
                er[i] = eq[ref_rows[hit[0]]]
    with np.errstate(all="ignore"):
        v = q / r
        v[~np.isfinite(r) | (r == 0)] = np.nan
        e = np.abs(v) * np.sqrt((eq / q) ** 2 + (er / r) ** 2)
    return v, e
