"""Small pieces every figure uses (colours.m, defaultVar.m, xLabel.m, yLabel.m,
normalizeTrace.m, traceTable.m, selectSpectra.m, saved.m, style.m)."""

from __future__ import annotations

import json
import math
import re
import warnings
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..fit.result import trapz
from ..model import ModelError

_HERE = Path(__file__).parent


@lru_cache(maxsize=1)
def _maps() -> dict:
    """MATLAB's colour maps, 256 rows each, as MATLAB R2024b computes them."""
    return {k: np.asarray(v, float) for k, v in
            json.loads((_HERE / "colormaps.json").read_text()).items()}


def colormap(name: str, n: int) -> np.ndarray:
    """feval(name, n): n rows of a MATLAB colour map (or viridis / blue-red)."""
    n = max(int(n), 1)
    name = str(name)
    if name == "viridis":     # the five-stop viridis of the Figures stage
        base = np.array([[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551],
                         [0.369, 0.789, 0.383], [0.993, 0.906, 0.144]])
        return _interp_rows(np.linspace(0, 1, 5), base, np.linspace(0, 1, n))
    if name == "blue-red":
        base = np.array([[0.15, 0.3, 0.75], [0.8, 0.8, 0.8], [0.75, 0.15, 0.15]])
        return _interp_rows(np.array([0, 0.5, 1]), base, np.linspace(0, 1, n))
    maps = _maps()
    if name == "lines":
        L = maps["lines"]
        return L[np.arange(n) % L.shape[0]]
    if name not in maps:
        raise KeyError(name)
    base = maps[name]
    return _interp_rows(np.linspace(0, 1, base.shape[0]), base, np.linspace(0, 1, n))


def _interp_rows(t0, base, t):
    return np.column_stack([np.interp(t, t0, base[:, j]) for j in range(base.shape[1])])


def colours(name: str = "turbo", n: int = 8) -> np.ndarray:
    """N rows of a colour map, falling back to parula; always at least one."""
    n = max(round(n), 1)
    try:
        C = colormap(name, max(n, 2))
    except KeyError:
        C = colormap("parula", max(n, 2))
    return C[:n]


def default_var(S) -> str:
    """The variable a set is most likely a series in."""
    from ..spectrum_set import SpectrumSet
    if isinstance(S, SpectrumSet):
        if S.meta.empty:
            return ""
        T = S.meta
    elif isinstance(S, pd.DataFrame):
        T = S
    else:
        return ""
    for c in ("Temperature", "Position", "Time", "Pressure", "Field", "Z"):
        if c in T.columns and _numeric(T[c]) and _varies(T[c]):
            return c
    for c in T.columns:
        if c == "Index":
            continue
        if _numeric(T[c]) and _varies(T[c]):
            return str(c)
    return ""


def _numeric(col) -> bool:
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


def _varies(col) -> bool:
    v = col.to_numpy(float)
    return np.unique(v[np.isfinite(v)]).size > 1


def x_label(unit="cm^-1", *, text: bool = False) -> str:
    """The x-axis label for spectra in this unit (TeX), or the unit as plain text."""
    u = str(unit) or "cm^-1"
    if text:
        for a, b in (("cm^{-1}", "cm⁻¹"), ("cm^-1", "cm⁻¹"), ("^{-1}", "⁻¹"), ("^-1", "⁻¹")):
            u = u.replace(a, b)
        return u
    u = u.replace("^{-1}", "^-1")
    return "Raman shift (" + u.replace("^-1", "^{-1}") + ")"


def y_label(unit) -> str:
    unit = str(unit)
    if unit == "chi":
        return "χ″(ω) (arb. units)"
    if not unit:
        return "Intensity"
    return f"Intensity ({unit})"


def normalize_trace(x, y, how: str = "none") -> np.ndarray:
    """Scale one trace for display: none / max / area / minmax."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel().copy()
    if y.size == 0:
        return y
    h = how.lower()
    if h == "none":
        return y
    if h == "max":
        m = np.nanmax(y)
        return y / m if m != 0 else y
    if h == "area":
        a = trapz(x, y)
        return y / a if a != 0 else y
    if h == "minmax":
        lo, hi = np.nanmin(y), np.nanmax(y)
        return (y - lo) / (hi - lo) if hi > lo else y
    raise ModelError("raman:figures:badNormalize",
                     f'Normalize must be "none", "max", "area" or "minmax"; got "{how}".')


def trace_table(X, Y, labels, vals, var_name: str = "", offsets=None) -> pd.DataFrame:
    """The numbers behind a multi-trace figure, one row per plotted point."""
    n = len(X)
    offsets = np.zeros(n) if offsets is None or len(offsets) == 0 else np.asarray(offsets, float)
    tr, val, xs, ys, yp = [], [], [], [], []
    for t in range(n):
        m = len(X[t])
        if m == 0:
            continue
        tr += [str(labels[t])] * m
        val += [float(vals[t])] * m
        xs.append(np.asarray(X[t], float))
        ys.append(np.asarray(Y[t], float))
        yp.append(np.asarray(Y[t], float) + offsets[t])
    cat = (lambda a: np.concatenate(a) if a else np.zeros(0))
    D = pd.DataFrame({"Trace": tr, var_name or "Value": np.array(val, float), "x": cat(xs),
                      "y": cat(ys), "y_plotted": cat(yp)})
    if np.all(D["y"].to_numpy() == D["y_plotted"].to_numpy()):
        D = D.drop(columns="y_plotted")
    return D


def select_spectra(S, sel=None, var: str = "") -> np.ndarray:
    """Indices (0-based) from [] (all), 1-based indices, a bool mask, or values of VAR."""
    n = S.n_spectra
    if sel is None or (np.size(sel) == 0):
        return np.arange(n)
    sel = np.asarray(sel)
    if sel.dtype == bool:
        return np.flatnonzero(sel.ravel())
    sel = sel.ravel()
    if sel.dtype.kind in "fiu":
        s = sel.astype(float)
        looks_like_index = np.all(s == np.round(s)) and np.all(s >= 1) and np.all(s <= n)
    else:
        looks_like_index = False
    if not var or var not in S.vars:
        if not looks_like_index:
            raise ModelError("raman:figures:badSelect",
                             f"Select values {sel.tolist()} are not valid indices (1..{n}) and "
                             "no numeric variable was given to match them against.")
        return sel.astype(int) - 1
    v = S.meta[var]
    if not _numeric(v):
        sv = [str(t) for t in sel]
        return np.flatnonzero([str(t) in sv for t in v])
    v = v.to_numpy(float)
    k = []
    for s in sel.astype(float):
        dist = np.abs(v - s)
        j = int(np.nanargmin(dist))
        k.append(j)
        if dist[j] > 0.02 * max(abs(s), 1):
            warnings.warn(f"No spectrum at {var} = {s:g}; using the nearest, {v[j]:g}.",
                          stacklevel=2)
    return np.array(list(dict.fromkeys(k)), int)


def saved(root) -> pd.DataFrame:
    """Every figure saved in a project's 05 Figures folder, newest first."""
    cols = ["Name", "Section", "Image", "Caption", "Folder", "Modified"]
    root = Path(root) if root else None
    if root is None or not root.is_dir():
        return pd.DataFrame(columns=cols)
    files = [*root.rglob("*.png"), *root.rglob("*.jpg"), *root.rglob("*.tif")]
    rows, seen = [], set()
    for f in files:
        key = f.with_suffix("")
        if key in seen:
            continue
        seen.add(key)
        rel = f.parent.relative_to(root).parts
        sec = rel[0] if rel else ""
        cf = f.parent / (f.stem + "_caption.txt")
        cap = cf.read_text(encoding="utf-8", errors="replace").strip() if cf.is_file() else ""
        rows.append([f.stem, sec, str(f), cap, str(f.parent),
                     datetime.fromtimestamp(f.stat().st_mtime)])
    T = pd.DataFrame(rows, columns=cols)
    return T.sort_values("Modified", ascending=False, kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------------
# Text: MATLAB's TeX subset -> matplotlib mathtext
# ---------------------------------------------------------------------------------
_TEX = re.compile(r"(\\[A-Za-z]+|[\^_](\{[^{}]*\}|.))")


def tex(s: str, interpreter: str = "tex") -> str:
    """A label written for MATLAB's TeX interpreter, for matplotlib.

    ^{..}, _{..}, ^x, \\alpha ... become mathtext; \\_ is an underscore; any $
    is kept literal. interpreter "none" shows the text as typed.
    """
    s = str(s)
    if interpreter == "none":
        return s.replace("$", r"\$")
    if interpreter == "latex":
        return s
    out = []
    i = 0
    s = s.replace("$", r"\$")
    while i < len(s):
        if s.startswith(r"\_", i) or s.startswith(r"\^", i) or s.startswith(r"\{", i) \
                or s.startswith(r"\}", i) or s.startswith(r"\\", i):
            out.append(s[i + 1])
            i += 2
            continue
        if s.startswith(r"\$", i):
            out.append(r"\$")
            i += 2
            continue
        m = _TEX.match(s, i)
        if m:
            tok = m.group(0)
            if tok.startswith("\\") and tok[1:] in ("bf", "it", "rm"):
                i = m.end()
                continue
            out.append("$" + tok + "$")
            i = m.end()
            continue
        out.append(s[i])
        i += 1
    return "".join(out).replace("$$", "")


def style(ax, *, font: str = "Times New Roman", font_size: float = 11, label_size: float = 12,
          line_width: float = 1.0, tick_dir: str = "in", minor_ticks: bool = True,
          tick_length: float = 0.022, box: bool = True, grid: bool = False,
          bold: bool = False) -> None:
    """The journal axis style used throughout the project (style.m)."""
    axs = np.atleast_1d(ax).ravel()
    for a in axs:
        if a is None:
            continue
        L = _tick_points(a, tick_length)
        a.tick_params(axis="both", which="major", direction=tick_dir, length=L,
                      width=line_width, labelsize=font_size, top=box, right=box)
        a.tick_params(axis="both", which="minor", direction=tick_dir, length=L * 0.5,
                      width=line_width * 0.8, top=box, right=box)
        if minor_ticks:
            a.minorticks_on()
        else:
            a.minorticks_off()
        for sp in a.spines.values():
            sp.set_linewidth(line_width)
        a.spines["top"].set_visible(box)
        a.spines["right"].set_visible(box)
        a.grid(grid)
        a.set_axisbelow(False)
        for t in a.get_xticklabels() + a.get_yticklabels():
            t.set_fontfamily(font)
            t.set_fontweight("bold" if bold else "normal")
        for lab in (a.xaxis.label, a.yaxis.label, a.title):
            lab.set_fontfamily(font)
            lab.set_fontsize(label_size)
        lg = a.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                t.set_fontfamily(font)
                t.set_fontsize(max(font_size - 1, 6))
            lg.set_frame_on(False)
    if axs.size and axs[0] is not None:
        from .draggable import draggable
        draggable(axs[0].figure)


def _tick_points(ax, frac):
    """MATLAB's TickLength is a fraction of the longest axis; matplotlib wants points."""
    try:
        bb = ax.get_window_extent()
        longest = max(bb.width, bb.height) * 72 / ax.figure.dpi
    except Exception:  # noqa: BLE001
        longest = 300
    return max(2.0, frac * longest)
