"""Ready-made publication figures (waterfall.m, overlay.m, fitPanel.m,
trendPanel.m, dualAxis.m, export.m), drawn with matplotlib.

Each recipe returns (ax, data): the axes and the exact numbers plotted, so
export() can write the figure and its data side by side.
"""

from __future__ import annotations

import math
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..model import ModelError
from ..util import mlab
from .basic import (colours, default_var, normalize_trace, select_spectra, style, tex,
                    trace_table, x_label)


def _new_axes(size):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=size, facecolor="w")
    return fig.add_subplot(111)


def _clear(ax):
    ax.cla()
    return ax


def _gather(S, k, rng, normalize, cb):
    n = len(k)
    X, Y, labels, vals = [None] * n, [None] * n, [""] * n, np.full(n, np.nan)
    numeric = bool(cb) and cb in S.vars and pd.api.types.is_numeric_dtype(S.meta[cb]) \
        and not pd.api.types.is_bool_dtype(S.meta[cb])
    for i, j in enumerate(k):
        s = S.get(int(j))
        m = (s.x >= rng[0]) & (s.x <= rng[1]) & np.isfinite(s.y)
        X[i] = s.x[m]
        Y[i] = normalize_trace(X[i], s.y[m], normalize)
        labels[i] = s.name
        if numeric:
            vals[i] = float(S.meta[cb].iloc[int(j)])
    return X, Y, labels, vals, numeric


def waterfall(S, *, range=(-math.inf, math.inf), offset="auto", color_by: str = "",
              colormap: str = "turbo", normalize: str = "none", label: str = "none",
              colorbar: bool = True, select=None, ax=None, line_width: float = 1.2):
    """A stack of spectra offset up the page, coloured by a variable."""
    from ..spectrum_set import SpectrumSet
    if not isinstance(S, SpectrumSet):
        raise ModelError("raman:figures:notASet",
                         f"waterfall works on a SpectrumSet; got a {type(S).__name__}.")
    k = select_spectra(S, select, color_by)
    cb = color_by or default_var(S)
    n = len(k)
    if n == 0:
        raise ModelError("raman:figures:noSpectra", "The selection is empty.")
    X, Y, labels, vals, _ = _gather(S, k, range, normalize, cb)
    off = offset
    if isinstance(off, str) and off == "auto":
        spans = np.array([np.max(y) - np.min(y) if y.size else np.nan for y in Y])
        good = spans[np.isfinite(spans) & (spans > 0)]
        off = 0.55 * float(np.median(good)) if good.size else math.nan
        if not math.isfinite(off):
            off = 0.0
    elif isinstance(off, str):
        raise ModelError("raman:figures:badOffset", 'Offset must be a number or "auto".')
    off = float(off)

    ax = _clear(ax) if ax is not None else _new_axes((6.0, 4.6))
    cmap = colours(colormap, n)
    for i in np.arange(n):
        ax.plot(X[i], Y[i] + i * off, linewidth=line_width, color=cmap[i])
    if label == "right":
        for i in np.arange(n):
            if X[i].size == 0:
                continue
            txt = labels[i] if not math.isfinite(vals[i]) else "%g" % vals[i]
            ax.text(X[i][-1], Y[i][-1] + i * off, "  " + txt, va="center", fontsize=8,
                    color=cmap[i])
    ax.set_xlabel(tex(x_label(S.x_unit)))
    ax.set_ylabel("Intensity (arb. units)" if off == 0 else "Intensity (arb. units, offset)")
    if all(math.isfinite(r) for r in range):
        ax.set_xlim(range)
    style(ax)
    if colorbar and np.any(np.isfinite(vals)) and np.nanmin(vals) < np.nanmax(vals):
        _colorbar(ax, cmap, np.nanmin(vals), np.nanmax(vals), cb)
    data = trace_table(X, Y, labels, vals, cb, np.arange(n) * off)
    return ax, data


def _colorbar(ax, cmap, lo, hi, label):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    sm = ScalarMappable(norm=Normalize(lo, hi), cmap=ListedColormap(cmap))
    cb = ax.figure.colorbar(sm, ax=ax)
    cb.set_label(label)
    return cb


def overlay(S, *, range=(-math.inf, math.inf), select=None, color_by: str = "",
            normalize: str = "none", colormap: str = "turbo", legend: str = "on",
            legend_unit: str = "", location: str = "northoutside", y_from_zero: bool = True,
            line_width: float = 1.6, ax=None):
    """Selected spectra on one pair of axes, for a zoomed comparison."""
    from ..spectrum_set import SpectrumSet
    if not isinstance(S, SpectrumSet):
        raise ModelError("raman:figures:notASet",
                         f"overlay works on a SpectrumSet; got a {type(S).__name__}.")
    cb = color_by or default_var(S)
    k = select_spectra(S, select, cb)
    n = len(k)
    if n == 0:
        raise ModelError("raman:figures:noSpectra", "The selection is empty.")
    X, Y, labels, vals, entries = [None] * n, [None] * n, [""] * n, np.full(n, np.nan), [""] * n
    numeric = bool(cb) and cb in S.vars and pd.api.types.is_numeric_dtype(S.meta[cb]) \
        and not pd.api.types.is_bool_dtype(S.meta[cb])
    for i, j in enumerate(k):
        s = S.get(int(j))
        m = (s.x >= range[0]) & (s.x <= range[1]) & np.isfinite(s.y)
        labels[i] = s.name
        if not m.any():
            warnings.warn(f"{s.name} has no data in [{range[0]:g} {range[1]:g}] and is left out.",
                          stacklevel=2)
            X[i], Y[i] = np.zeros(0), np.zeros(0)
            continue
        X[i] = s.x[m]
        Y[i] = normalize_trace(s.x[m], s.y[m], normalize)
        if numeric:
            vals[i] = float(S.meta[cb].iloc[int(j)])
            entries[i] = "%g" % vals[i] + (" " + legend_unit if legend_unit else "")
        else:
            entries[i] = s.name

    ax = _clear(ax) if ax is not None else _new_axes((5.8, 4.2))
    cmap = colours(colormap, n)
    h = [None] * n
    for i in np.arange(n):
        if X[i].size == 0:
            continue
        h[i], = ax.plot(X[i], Y[i], linewidth=line_width, color=cmap[i])
    ax.set_xlabel(tex(x_label(S.x_unit)))
    ax.set_ylabel("Intensity (arb. units)" if normalize == "none"
                  else "Normalised intensity (arb. units)")
    if all(math.isfinite(r) for r in range):
        ax.set_xlim(range)
    if y_from_zero:
        allY = np.concatenate([y for y in Y if y.size]) if any(y.size for y in Y) else np.zeros(0)
        if allY.size and np.min(allY) >= 0:
            ax.set_ylim(0, 1.05 * np.max(allY))
    drawn = [i for i in np.arange(n) if h[i] is not None]
    if legend == "on" and drawn:
        _legend(ax, [h[i] for i in drawn], [entries[i] for i in drawn], location, horizontal=True)
    style(ax)
    return ax, trace_table(X, Y, labels, vals, cb)


_LOC = {"north": "upper center", "south": "lower center", "east": "center right",
        "west": "center left", "northeast": "upper right", "northwest": "upper left",
        "southeast": "lower right", "southwest": "lower left", "best": "best"}


def _legend(ax, handles, entries, location, horizontal=False, **kw):
    """A legend placed as MATLAB places it ("...outside" sits beyond the axes)."""
    loc = str(location).lower()
    ncol = len(entries) if horizontal else 1
    if loc.endswith("outside"):
        base = loc[:-7]
        anchors = {"north": ((0.5, 1.02), "lower center"), "south": ((0.5, -0.15), "upper center"),
                   "east": ((1.02, 0.5), "center left"), "west": ((-0.15, 0.5), "center right"),
                   "northeast": ((1.02, 1), "upper left"), "southeast": ((1.02, 0), "lower left")}
        anchor, l = anchors.get(base, ((0.5, 1.02), "lower center"))
        return ax.legend(handles, entries, loc=l, bbox_to_anchor=anchor, ncol=ncol,
                         frameon=False, **kw)
    return ax.legend(handles, entries, loc=_LOC.get(loc, "best"), ncol=ncol, frameon=False, **kw)


def fit_panel(R, *, components: bool = True, on_background: bool = True, residual: bool = True,
              range=(math.nan, math.nan), fill: bool = False, title: str = "<auto>",
              figure=None, axes=None, colormap: str = "lines", oversample: float = 6):
    """One spectral fit: data, components, total, residual strip underneath."""
    import matplotlib.pyplot as plt
    if axes is not None:
        ax = list(np.atleast_1d(axes))
        if len(ax) < 2:
            residual = False
        for a in ax:
            a.cla()
    else:
        fig = figure if figure is not None else plt.figure(figsize=(5.4, 4.4), facecolor="w")
        fig.clf()
        if residual:
            gs = fig.add_gridspec(4, 1, hspace=0.05)
            a = fig.add_subplot(gs[0:3, 0])
            ax = [a, fig.add_subplot(gs[3, 0], sharex=a)]
        else:
            ax = [fig.add_subplot(111)]
    rng = tuple(range)
    if any(math.isnan(v) for v in rng):
        rng = tuple(R.range)
    xf = np.linspace(rng[0], rng[1], int(max(600, oversample * R.x.size)))
    M = R.model
    Yt = M.eval_terms(R.p, xf)
    yt = np.sum(Yt, axis=1)
    floors = np.zeros(Yt.shape)
    if on_background:
        Yt, _, floors = M.display_terms(Yt, xf)
    is_bg = M.kind_mask("background")
    a = ax[0]
    if components and Yt.shape[1] > 1:
        cmap = colours(colormap, Yt.shape[1])
        for k in np.arange(Yt.shape[1]):
            if fill:
                fy = np.zeros(xf.shape) if is_bg[k] else floors[:, k]
                kk = np.isfinite(Yt[:, k]) & np.isfinite(fy)
                a.fill_between(xf[kk], Yt[kk, k], fy[kk], color=cmap[k], alpha=0.18,
                               linewidth=0)
            a.plot(xf, Yt[:, k], "--", linewidth=1.0, color=cmap[k])
    a.plot(R.x, R.y, "o", markersize=3.2, markerfacecolor="none",
           markeredgecolor=(0.35, 0.35, 0.4), markeredgewidth=0.5)
    a.plot(xf, yt, "-", linewidth=1.8, color=(0.85, 0.15, 0.15))
    a.set_ylabel(tex(R.y_name))
    a.set_xlim(rng)
    ttl = title
    if ttl == "<auto>":
        ttl = f"{R.name}   R^2 = {R.gof['R2']:.5f}"
    if ttl:
        a.set_title(tex(ttl, "none"))
    if residual:
        b = ax[1]
        b.plot(R.x, R.residual, "-", linewidth=0.9, color=(0.2, 0.4, 0.7))
        b.axhline(0, color=(0.6, 0.6, 0.6), linewidth=0.5)
        b.set_ylabel("residual")
        b.set_xlabel(tex(R.x_name))
        b.set_xlim(rng)
        a.tick_params(labelbottom=False)
    else:
        a.set_xlabel(tex(R.x_name))
    style(ax)
    D = pd.DataFrame({"x": R.x, "y": R.y, "y_fit": R.y_fit, "residual": R.residual})
    Tx = M.eval_terms(R.p, R.x)
    for k, lbl in enumerate(M.labels):
        D[mlab.make_valid_name(lbl)] = Tx[:, k]
    data = {"curve": D, "parameters": pd.DataFrame(R.param_table()),
            "peaks": pd.DataFrame(R.peak_table())}
    return ax, data


def trend_panel(source, term="", quantity: str = "Centre", *, fit=None, band: bool = False,
                join: str = "-", extrapolate: bool = True, show_flagged: bool = True,
                colour=(0.10, 0.35, 0.75), fit_colour=(0, 0, 0), marker: str = "o",
                marker_size: float = 6, ax=None, errors=None, drop_flagged: bool = False):
    """A fitted quantity against temperature, with its physics fit: solid over
    the fitted range, dotted outside it."""
    from ..peaks import Tracks
    from ..physics import axis_label, param_struct, pull_curve, target_for
    x, y, e, label, _ = pull_curve(source, term, quantity, errors=errors,
                                   drop_flagged=drop_flagged)
    ax = _clear(ax) if ax is not None else _new_axes((5.0, 3.9))
    col = np.asarray(colour, float)
    ls = "none" if join == "none" else join
    if band and np.any(np.isfinite(e) & (e > 0)):
        ee = np.where(np.isfinite(e), e, 0)
        ax.fill_between(x, y - ee, y + ee, color=col, alpha=0.18, linewidth=0)
    with np.errstate(invalid="ignore"):
        has_err = np.any(np.isfinite(e) & (e > 0))
    if has_err:
        h = ax.errorbar(x, y, yerr=e, linestyle=ls, marker=marker, markersize=marker_size,
                        color=col * 0.6, markerfacecolor=col, linewidth=1.0, capsize=4, zorder=5)
    else:
        h = ax.plot(x, y, linestyle=ls, marker=marker, markersize=marker_size, color=col * 0.6,
                    markerfacecolor=col, linewidth=1.0, zorder=5)
    if show_flagged and isinstance(source, Tracks):
        K = source
        t = term or K.terms[0]
        bad = (K.data["Term"].astype(str).to_numpy() == t) & \
              (K.data["Flag"].to_numpy(bool) | K.excluded)
        if bad.any() and K.var:
            ax.plot(K.data[K.var].to_numpy(float)[bad], K.data[quantity].to_numpy(float)[bad], "x",
                    markersize=10, markeredgewidth=1.4, color=(0.85, 0.2, 0.2), label="flagged",
                    zorder=6)
    data = pd.DataFrame({"x": x, "y": y, "y_err": e})
    if fit is not None:
        from ..fit import Result
        if not isinstance(fit, Result):
            raise ModelError("raman:figures:badFit",
                             f"Fit must be a Result from physics.*; got a {type(fit).__name__}.")
        lo, hi = fit.range
        xin = np.linspace(lo, hi, 400)
        fc = np.asarray(fit_colour, float)
        ax.plot(xin, fit.eval(xin), "-", linewidth=1.8, color=fc, label="fit")
        if extrapolate:
            if np.min(x) < lo:
                xe = np.linspace(np.min(x), lo, 200)
                ax.plot(xe, fit.eval(xe), ":", linewidth=1.8, color=fc)
            if np.max(x) > hi:
                xe = np.linspace(hi, np.max(x), 200)
                ax.plot(xe, fit.eval(xe), ":", linewidth=1.8, color=fc)
        data["y_fit"] = fit.eval(x)
        data["InFitRange"] = (x >= lo) & (x <= hi)
        data.attrs.update(param_struct(fit))
    xv = "Temperature (K)"
    if isinstance(source, Tracks) and source.var:
        xv = "Temperature (K)" if source.var == "Temperature" else source.var
    ax.set_xlabel(xv)
    ax.set_ylabel(tex(axis_label(quantity, target_for(quantity))))
    if label:
        ax.set_title(label)
    style(ax)
    return ax, data


def dual_axis(x, y1, *, y2, err1=None, err2=None,
              label1: str = "Integrated Raman area (arb. units)", label2: str = "",
              xlabel: str = "Temperature (K)", name1: str = "Raman", name2: str = "external",
              colour1=(0.85, 0.10, 0.10), colour2=(0.10, 0.20, 0.80), style1: str = "errorbar",
              style2: str = "line", y_from_zero: bool = True, zero_line: bool = True,
              legend: str = "on", ax=None):
    """Two quantities against one abscissa, on left and right axes; neither rescaled."""
    x = np.asarray(x, float).ravel()
    y1 = np.asarray(y1, float).ravel()
    y2 = np.asarray(y2, float).ravel()
    if y2.size != x.size:
        raise ModelError("raman:figures:sizeMismatch", f"Y2 has {y2.size} points but x has {x.size}.")
    if y1.size != x.size:
        raise ModelError("raman:figures:sizeMismatch", f"y1 has {y1.size} points but x has {x.size}.")
    e1 = None if err1 is None or np.size(err1) == 0 else np.asarray(err1, float).ravel()
    e2 = None if err2 is None or np.size(err2) == 0 else np.asarray(err2, float).ravel()
    ax = _clear(ax) if ax is not None else _new_axes((4.8, 3.8))
    c1, c2 = np.asarray(colour1, float), np.asarray(colour2, float)
    h1 = _draw_series(ax, x, y1, e1, style1, c1)
    ax.set_ylabel(label1)
    if zero_line:
        ax.axhline(0, linestyle="--", color=(0.35, 0.35, 0.35), linewidth=0.9)
    if y_from_zero and np.min(y1) >= 0:
        top = np.max(y1 + (np.zeros(y1.shape) if e1 is None else e1))
        if math.isfinite(top) and top > 0:
            ax.set_ylim(0, 1.10 * top)
    ax2 = ax.twinx()
    h2 = _draw_series(ax2, x, y2, e2, style2, c2)
    ax2.set_ylabel(label2 or name2, color=c2)
    ax2.tick_params(axis="y", colors=c2)
    ax.set_xlabel(xlabel)
    style(ax)
    style(ax2, box=False)
    ax.spines["right"].set_visible(False)
    ax2.spines["right"].set_color(c2)
    if legend == "on":
        _legend(ax, [h1, h2], [name1, name2], "northoutside", horizontal=True)
    data = pd.DataFrame({"x": x, "y_left": y1, "y_left_err": _pad(e1, x.size), "y_right": y2,
                         "y_right_err": _pad(e2, x.size)})
    return (ax, ax2), data


def _draw_series(ax, x, y, e, style_, colour):
    s = style_.lower()
    if s == "errorbar":
        if e is None or not np.any(np.isfinite(e)):
            return ax.plot(x, y, "o", markersize=5.5, linewidth=1.4, color=colour * 0.5,
                           markerfacecolor=colour)[0]
        return ax.errorbar(x, y, yerr=e, fmt="o", markersize=5.5, linewidth=1.4,
                           color=colour * 0.5, markerfacecolor=colour, capsize=5)
    if s == "line":
        return ax.plot(x, y, "-", linewidth=1.6, color=colour)[0]
    if s == "marker":
        return ax.plot(x, y, "o", markersize=5, linewidth=1.2, color=colour * 0.5,
                       markerfacecolor=colour, linestyle="none")[0]
    raise ModelError("raman:figures:badStyle",
                     f'Style must be "errorbar", "line" or "marker"; got "{style_}".')


def _pad(e, n):
    v = np.full(n, np.nan)
    if e is not None:
        m = min(n, e.size)
        v[:m] = e[:m]
    return v


# ---------------------------------------------------------------------------------
def export(target, file, *, data=None, formats=("png", "pdf"), resolution: float = 600,
           size=None, notes: str = "", overwrite: bool = True) -> list[str]:
    """Save a figure with the numbers behind it and a note of what made it.

    TARGET is an Axes (or a tuple of them) or a Figure. Formats: png, pdf,
    tif, eps, svg, and "fig": the figure itself (<name>.mplfig), which a
    combination of saved figures is made from.
    """
    from matplotlib.figure import Figure
    if isinstance(target, Figure):
        fig = target
    else:
        first = np.atleast_1d(target).ravel()[0] if isinstance(target, (tuple, list, np.ndarray)) \
            else target
        fig = getattr(first, "figure", None)
        if fig is None:
            raise ModelError("raman:figures:badTarget",
                             f"export takes an axes or a figure; got a {type(target).__name__}.")
    file = Path(file)
    folder = file.parent if str(file.parent) else Path(".")
    folder.mkdir(parents=True, exist_ok=True)
    base = file.name
    if size is not None:
        if len(size) != 2:
            raise ModelError("raman:figures:badSize", "Size must be [width height] in inches.")
        fig.set_size_inches(size[0], size[1])
    files = []
    for fmt in formats:
        out = folder / f"{base}.{fmt}"
        if not overwrite and out.is_file():
            raise ModelError("raman:figures:exists", f"{out} already exists and overwrite is False.")
        if fmt == "fig":
            # the figure itself, to combine later (MATLAB's .fig): matplotlib's own
            out = folder / f"{base}.mplfig"
            try:
                import pickle
                with open(out, "wb") as f:
                    pickle.dump(fig, f)
                files.append(str(out))
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"Could not write {out}: {e}", stacklevel=2)
            continue
        try:
            fig.savefig(out, dpi=resolution, facecolor="white", bbox_inches="tight",
                        format="tiff" if fmt == "tif" else fmt)
            files.append(str(out))
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"Could not write {out}: {e}", stacklevel=2)
    files += _write_data(data, folder, base)
    prov = folder / f"{base}_about.txt"
    try:
        with open(prov, "w", encoding="utf-8", newline="") as f:
            f.write(f"{base}\n")
            f.write(f"written {datetime.now():%Y-%m-%d %H:%M:%S} by RamanSuite\n")
            if notes:
                f.write(f"\n{notes}\n")
            if isinstance(data, pd.DataFrame) and data.attrs:
                f.write("\nfit constants\n")
                for k, v in data.attrs.items():
                    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                        f.write(f"  {k:<14s} {mlab.num2fmt('%.8g', v)}\n")
                    elif isinstance(v, (tuple, list, np.ndarray)) and np.size(v) and \
                            np.asarray(v).dtype.kind in "fiu":
                        f.write(f"  {k:<14s} [{' '.join(mlab.num2fmt('%.6g', t) for t in np.ravel(v))}]\n")
            f.write("\nfiles\n")
            for g in files:
                f.write(f"  {g}\n")
        files.append(str(prov))
    except OSError:
        pass
    return files


def _write_data(D, folder: Path, base: str) -> list[str]:
    from ..project import write_table
    files = []
    if D is None:
        return files
    if isinstance(D, pd.DataFrame):
        out = folder / f"{base}_data.csv"
        write_table(D, out)
        files.append(str(out))
    elif isinstance(D, dict):
        for k, v in D.items():
            if not isinstance(v, pd.DataFrame):
                continue
            out = folder / f"{base}_{k}.csv"
            write_table(v, out)
            files.append(str(out))
    else:
        warnings.warn(f"Data must be a table or a dict of tables; got a {type(D).__name__}. "
                      "Nothing was written beside the image.", stacklevel=3)
    return files
