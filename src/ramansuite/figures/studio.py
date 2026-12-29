"""Draw a figure from its description, into any matplotlib Figure (studio.m).

    out = studio(spec, fig)

The same SPEC drawn into the preview canvas and into an export figure gives
the same picture, the Figures stage uses this for both.

spec["kind"] and spec["layout"]:
  "spectra"  data: list of dict(x, y, name, value)
             layout "overlay" | "stack" | "subplots" | "heatmap"
  "peaks"    data: list of dict(x, y, e, name); layout "overlay" | "stack" | "subplots"
  "fit"      data: a fit Result, data, fit, each component, residual underneath
  "copy"     data: matplotlib Axes on screen, copied and restyled
  "script"   data: dict(Code=python code, Vars=dict of variables). The code
             draws into AX, or calls PANELS(rows, cols) for a grid of axes.
  "combine"  data: dict(parts=[dict(file, name, role "panel"|"inset", host,
             corner, size)], labelStyle="(a)"|"a"|"(A)"|"A"|"none");
             layout "row" | "column" | "grid". Figures saved earlier (their
             .mplfig), each a panel or an inset in a corner of one.

spec["style"] and spec["labels"] hold everything else (see defaults());
fields left out take the defaults. out["axes"] are the axes drawn,
out["data"] the numbers behind them, out["problems"] what of spec["extra"]
could not be applied.
"""

from __future__ import annotations

import ast
import copy
import math

import numpy as np
import pandas as pd

from ..model import ModelError
from ..util import mlab
from .basic import colormap, tex

_MARKERS = {"none": "None", "o": "o", "s": "s", "square": "s", "^": "^", "v": "v", ">": ">",
            "<": "<", "d": "D", "diamond": "D", "x": "x", "+": "+", "*": "*", ".": ".",
            "p": "p", "pentagram": "*", "h": "h", "hexagram": "h", "_": "_", "|": "|"}
_LINES = {"none": "None", "-": "-", "--": "--", ":": ":", "-.": "-."}
# MATLAB's colour bar: slim (about a fortieth of its height wide), close to the axes
_CBAR = dict(aspect=40, pad=0.03)


def defaults() -> dict:
    return dict(
        kind="spectra", layout="overlay", data=None,
        style=dict(
            Font="Arial", FontSize=11, FontColor=(0, 0, 0), TitleBold=True, BoldNumbers=False,
            LineWidth=1.2, LineStyle="-", Marker="none", MarkerSize=6, CapSize=3, Alpha=1,
            MarkerFace="line", MarkerFaceColor=(1, 1, 1), MarkerEdge="line", MarkerEdgeColor=(0, 0, 0),
            ErrorBars=True, ColorMode="colormap", Colormap="turbo", SingleColor=(0, 0.45, 0.74),
            DataColor=(0.35, 0.37, 0.42), FitColor=(0.85, 0.12, 0.12), Fill=False,
            FillAlpha=0.2, FillColorMode="same", FillColor=(0.6, 0.7, 0.9),
            ComponentStyle="--", ResidualStyle="line", ResidualColor=(0.35, 0.37, 0.42),
            Background=(1, 1, 1), PlotBackground=(1, 1, 1), AxesWidth=1, Box=True, Grid="off",
            MinorTicks=False, TickDir="in", TickLength=0.015),
        labels=dict(
            Title="", XLabel="", YLabel="", Legend="off", LegendBox=False, Colorbar=True,
            ColorbarLabel="", XLim=(math.nan, math.nan), YLim=(math.nan, math.nan), LogX=False,
            LogY=False, ReverseX=False, StackOffset=math.nan, StackLabels=True,
            StackTicks=False, Cols=math.nan, SameY=False, Components=True, Residual=True,
            Interpreter="tex", Rename=[], ResidualLabel="Residual", DataName="data",
            FitName="fit", Moved=[], Notes=[], Shapes=[]),
        extra=None)


def studio(spec: dict, fig=None) -> dict:
    if fig is None:
        import matplotlib.pyplot as plt
        fig = plt.figure(facecolor="w")
    st = _with_defaults(spec)
    st = _with_labels(st)
    s, L = st["style"], st["labels"]
    fig.clf()
    fig.set_facecolor(_rgb(s["Background"]))

    kind = st["kind"]
    if kind == "spectra":
        out = _draw_spectra(st, fig)
    elif kind == "peaks":
        out = _draw_peaks(st, fig)
    elif kind == "fit":
        out = _draw_fit(st, fig)
    elif kind == "copy":
        out = _draw_copy(st, fig)
    elif kind == "script":
        out = _draw_script(st, fig)
    elif kind == "combine":
        out = _draw_combine(st, fig)
    else:
        raise ModelError("raman:figures:badKind", f"Unknown figure kind '{kind}'.")

    it = L["Interpreter"]
    fc = _rgb(s["FontColor"])
    for ax in out["axes"]:
        _style_axes(ax, s)
        xl = L["XLim"]
        if all(math.isfinite(v) for v in xl) and xl[1] > xl[0]:
            ax.set_xlim(xl)
        if L["ReverseX"] and not ax.xaxis_inverted():
            ax.invert_xaxis()
        if L["LogX"]:
            ax.set_xscale("log")
    for ax in out["main"]:
        yl = L["YLim"]
        if all(math.isfinite(v) for v in yl) and yl[1] > yl[0]:
            ax.set_ylim(yl)
        if L["LogY"]:
            ax.set_yscale("log")

    font = dict(fontfamily=s["Font"], color=fc)
    if out["shared"]:
        if L["XLabel"]:
            fig.supxlabel(tex(L["XLabel"], it), fontsize=s["FontSize"], **font)
        if L["YLabel"]:
            fig.supylabel(tex(L["YLabel"], it), fontsize=s["FontSize"], **font)
    elif out["main"]:
        if L["XLabel"]:
            out["bottom"].set_xlabel(tex(L["XLabel"], it), fontsize=s["FontSize"], **font)
        if L["YLabel"]:
            out["main"][0].set_ylabel(tex(L["YLabel"], it), fontsize=s["FontSize"], **font)
    if L["Title"]:
        w = "bold" if s["TitleBold"] else "normal"
        if out["shared"] or not out["main"] or len(out["axes"]) > 1 and kind != "fit":
            fig.suptitle(tex(L["Title"], it), fontsize=s["FontSize"] + 2, fontweight=w, **font)
        else:
            out["main"][0].set_title(tex(L["Title"], it), fontsize=s["FontSize"] + 2,
                                     fontweight=w, **font)

    for ia, ax in enumerate(out["main"]):
        named = [h for h in ax.get_lines() + list(ax.containers)
                 if str(h.get_label() or "") and not str(h.get_label()).startswith("_")]
        if L["Legend"] != "off" and named and not out["shared"]:
            from .recipes import _legend
            lg = _legend(ax, named, [h.get_label() for h in named], L["Legend"])
            lg.set_frame_on(bool(L["LegendBox"]))
            lg.set_gid(f"rs:legend:{ia + 1}")
            for t in lg.get_texts():
                t.set_color(fc)
                t.set_fontfamily(s["Font"])
                t.set_fontsize(s["FontSize"] * 0.9)
            lg.get_frame().set_facecolor(_rgb(s["PlotBackground"]))
        elif kind != "script" and ax.get_legend() is not None:
            ax.get_legend().remove()
    cb = out.get("cbar")
    if cb is not None:
        cb.ax.tick_params(colors=fc, labelsize=s["FontSize"] * 0.9, width=s["AxesWidth"])
        cb.outline.set_linewidth(s["AxesWidth"])
        cb.ax.yaxis.label.set_color(fc)
        cb.ax.yaxis.label.set_fontfamily(s["Font"])
        for t in cb.ax.get_yticklabels():
            t.set_fontfamily(s["Font"])

    if L.get("Notes"):
        _draw_notes(L["Notes"], out["axes"], s)
    if L.get("Shapes"):
        _draw_shapes(L["Shapes"], out["axes"], s)
    _place_moved(L["Moved"], fig)
    from .draggable import draggable
    draggable(fig)
    out["problems"] = _apply_extra(st.get("extra"), fig, out)
    return out


# ---------------------------------------------------------------------------------
#  What is drawn
# ---------------------------------------------------------------------------------
def _blank():
    return dict(axes=[], main=[], bottom=None, shared=False, cbar=None, data=pd.DataFrame())


def _draw_spectra(st, fig):
    T, s, L = list(st["data"] or []), st["style"], st["labels"]
    n = len(T)
    if n == 0:
        raise ModelError("raman:figures:nothing", "Choose at least one spectrum to plot.")
    vals = np.array([_num(t.get("value", math.nan)) for t in T])
    cols = _trace_colours(s, vals, n)
    out = _blank()
    layout = st["layout"]
    it = L["Interpreter"]
    if layout == "subplots":
        axs = _tiles(fig, n, L["Cols"])
        for k in range(n):
            _line1(axs[k], T[k]["x"], T[k]["y"], cols[k], s, T[k]["label"])
            axs[k].set_title(tex(T[k]["label"], it), fontweight="normal", fontfamily=s["Font"],
                             color=_rgb(s["FontColor"]))
        _link(axs, L["SameY"])
        out.update(axes=axs, main=axs, shared=n > 1, bottom=axs[-1])
    elif layout == "heatmap":
        ax = fig.add_subplot(111)
        x0 = np.asarray(T[0]["x"], float).ravel()
        v = vals.copy()
        if np.all(np.isnan(v)):
            v = np.arange(1, n + 1, dtype=float)
        o = mlab.sort_index(v)
        v = v[o]
        T = [T[i] for i in o]
        from ..spectrum import interp1
        Z = np.vstack([interp1(t["x"], t["y"], x0) for t in T])
        if n == 1:
            Z = np.vstack([Z, Z])
            v = np.array([v[0], v[0] + 1])
        from matplotlib.colors import ListedColormap
        pm = ax.pcolormesh(x0, v, Z, shading="gouraud", cmap=ListedColormap(colormap(s["Colormap"], 256)),
                           alpha=s["Alpha"])
        ax.set_xlim(np.nanmin(x0), np.nanmax(x0))
        ax.set_ylim(np.min(v), np.max(v))
        out["cbar"] = fig.colorbar(pm, ax=ax, **_CBAR)
        out["cbar"].set_label(tex(L["ColorbarLabel"], it))
        out.update(axes=[ax], main=[ax], bottom=ax)
    else:                                                     # overlay, stack
        ax = fig.add_subplot(111)
        off = 0.0
        if layout == "stack":
            off = _num(L["StackOffset"])
            if not math.isfinite(off):
                spans = np.array([np.nanmax(t["y"]) - np.nanmin(t["y"]) for t in T])
                off = 0.6 * float(np.nanmedian(spans)) if np.any(np.isfinite(spans)) else 0.0
        for k in range(n):
            x = np.asarray(T[k]["x"], float).ravel()
            y = np.asarray(T[k]["y"], float).ravel() + k * off
            if s["Fill"]:
                ax.fill_between(x, y, np.full(y.shape, np.nanmin(y)), color=_fill_colour(cols[k], s),
                                alpha=s["FillAlpha"], linewidth=0)
            _line1(ax, x, y, cols[k], s, T[k]["label"])
            if layout == "stack" and L["StackLabels"] and x.size:
                i = int(np.nanargmax(x))
                ax.text(x[i], y[i], " " + tex(T[k]["label"], it), color=cols[k],
                        fontfamily=s["Font"], fontsize=s["FontSize"] * 0.85, va="center",
                        gid=f"rs:stack:{T[k]['name']}")
        ax.autoscale(enable=True, tight=True)
        ax.relim()
        ax.autoscale_view(tight=True)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0 - 0.04 * (y1 - y0), y1 + 0.04 * (y1 - y0))
        if layout == "stack" and L["StackLabels"]:
            x0_, x1_ = ax.get_xlim()
            ax.set_xlim(x0_, x1_ + 0.14 * (x1_ - x0_))
        if layout == "stack" and off != 0 and not L["StackTicks"]:
            ax.set_yticks([])
        out.update(axes=[ax], main=[ax], bottom=ax)
        if s["ColorMode"] == "colormap" and L["Colorbar"] and np.any(np.isfinite(vals)) \
                and np.nanmin(vals) < np.nanmax(vals):
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import ListedColormap, Normalize
            sm = ScalarMappable(norm=Normalize(np.nanmin(vals), np.nanmax(vals)),
                                cmap=ListedColormap(colormap(s["Colormap"], 256)))
            out["cbar"] = fig.colorbar(sm, ax=ax, **_CBAR)
            out["cbar"].set_label(tex(L["ColorbarLabel"], it))
    parts = [pd.DataFrame({"Spectrum": [str(t["name"])] * np.size(t["x"]),
                           "x": np.asarray(t["x"], float).ravel(),
                           "y": np.asarray(t["y"], float).ravel()}) for t in T]
    out["data"] = pd.concat(parts, ignore_index=True)
    return out


def _draw_peaks(st, fig):
    P, s, L = list(st["data"] or []), st["style"], st["labels"]
    n = len(P)
    if n == 0:
        raise ModelError("raman:figures:nothing", "Choose at least one peak to plot.")
    cols = _trace_colours(s, np.arange(1, n + 1, dtype=float), n)
    out = _blank()
    it = L["Interpreter"]
    if st["layout"] == "subplots":
        axs = _tiles(fig, n, L["Cols"])
        for k in range(n):
            _series1(axs[k], P[k], cols[k], s, it)
            axs[k].set_title(tex(P[k]["label"], it), fontweight="normal", fontfamily=s["Font"],
                             color=_rgb(s["FontColor"]))
        _link(axs, L["SameY"])
        out.update(axes=axs, main=axs, shared=n > 1, bottom=axs[-1])
    else:
        ax = fig.add_subplot(111)
        off = 0.0
        if st["layout"] == "stack":
            off = _num(L["StackOffset"])
            if not math.isfinite(off):
                spans = np.array([np.nanmax(q["y"]) - np.nanmin(q["y"]) for q in P])
                off = 1.2 * float(np.nanmax(spans))
        for k in range(n):
            q = dict(P[k])
            q["y"] = np.asarray(q["y"], float) + k * off
            _series1(ax, q, cols[k], s, it)
        out.update(axes=[ax], main=[ax], bottom=ax)
    parts = [pd.DataFrame({"Peak": [str(q["name"])] * np.size(q["x"]),
                           "x": np.asarray(q["x"], float).ravel(),
                           "y": np.asarray(q["y"], float).ravel(),
                           "error": np.asarray(q.get("e", np.full(np.size(q["x"]), np.nan)),
                                               float).ravel()}) for q in P]
    out["data"] = pd.concat(parts, ignore_index=True)
    return out


def _draw_fit(st, fig):
    R, s, L = st["data"], st["style"], st["labels"]
    out = _blank()
    it = L["Interpreter"]
    if L["Residual"]:
        gs = fig.add_gridspec(4, 1, hspace=0.06)
        ax = fig.add_subplot(gs[0:3, 0])
    else:
        ax = fig.add_subplot(111)
    rng = tuple(R.range)
    if not all(math.isfinite(v) for v in rng):
        rng = (float(np.min(R.x)), float(np.max(R.x)))
    xf = np.linspace(rng[0], rng[1], int(max(600, 6 * R.x.size)))
    M = R.model
    Yt = M.eval_terms(R.p, xf)
    yt = np.sum(Yt, axis=1)
    Yd, _, floors = M.display_terms(Yt, xf)
    is_bg = M.kind_mask("background")
    names = list(M.labels)
    tn = st.get("termNames")
    if tn is not None and len(tn) == len(names):
        names = [str(v) for v in tn]
    names = [_shown_name(v, L) for v in names]
    L = dict(L)
    L["DataName"] = _shown_name(L["DataName"], L)
    L["FitName"] = _shown_name(L["FitName"], L)
    cols = _trace_colours(s, np.arange(1, Yd.shape[1] + 1, dtype=float), Yd.shape[1])
    if L["Components"]:
        for k in range(Yd.shape[1]):
            if s["Fill"]:
                fy = np.zeros(xf.shape) if is_bg[k] else floors[:, k]
                kk = np.isfinite(Yd[:, k]) & np.isfinite(fy)
                ax.fill_between(xf[kk], Yd[kk, k], fy[kk], color=_fill_colour(cols[k], s),
                                alpha=s["FillAlpha"], linewidth=0)
            ax.plot(xf, Yd[:, k], linestyle=_LINES.get(s["ComponentStyle"], "--"),
                    linewidth=s["LineWidth"] * 0.8, color=cols[k], alpha=s["Alpha"],
                    label=tex(names[k], it))
    dm = s["Marker"] if s["Marker"] != "none" else "o"
    # the data points are hollow in the data colour unless a fill or an edge
    # colour of their own is chosen (Marker fill / Marker edge)
    ax.plot(R.x, R.y, linestyle="None", marker=_MARKERS.get(dm, "o"),
            markersize=s["MarkerSize"] * 0.7, label=tex(L["DataName"], it),
            **marker_colours(_rgb(s["DataColor"]), s, hollow=True))
    ax.plot(xf, yt, "-", linewidth=s["LineWidth"] * 1.5, color=_rgb(s["FitColor"]),
            alpha=s["Alpha"], label=tex(L["FitName"], it))
    ax.set_xlim(rng)
    out.update(axes=[ax], main=[ax], bottom=ax)
    if L["Residual"]:
        b = fig.add_subplot(gs[3, 0], sharex=ax)
        rc = _rgb(s["ResidualColor"])
        rs = s["ResidualStyle"]
        if rs == "points":
            b.plot(R.x, R.residual, "o", markersize=s["MarkerSize"] * 0.5, markeredgecolor=rc,
                   markerfacecolor=rc)
        elif rs == "stems":
            b.vlines(R.x, 0, R.residual, color=rc, linewidth=s["LineWidth"] * 0.6)
        elif rs == "area":
            b.fill_between(R.x, R.residual, 0, color=rc, alpha=s["FillAlpha"], edgecolor=rc)
        else:
            b.plot(R.x, R.residual, "-", linewidth=s["LineWidth"] * 0.8, color=rc, alpha=s["Alpha"])
        b.axhline(0, color=(0.6, 0.6, 0.6), linewidth=0.6)
        b.set_ylabel(tex(L["ResidualLabel"], it), fontfamily=s["Font"], color=_rgb(s["FontColor"]))
        ax.tick_params(labelbottom=False)
        b.set_xlim(rng)
        out.update(axes=[ax, b], bottom=b)
    D = pd.DataFrame({"x": R.x, "data": R.y, "fit": R.y_fit, "residual": R.residual})
    Tx = M.eval_terms(R.p, R.x)
    for k, nm in enumerate(names):
        D[mlab.make_valid_name(nm)] = Tx[:, k]
    out["data"] = D
    return out


def _draw_copy(st, fig):
    src, s = st["data"], st["style"]
    out = _blank()
    ax = fig.add_subplot(111)
    for h in src.get_lines():
        has = h.get_marker() not in ("None", "", None, "none")
        mc = marker_colours(h.get_color(), s) if has else {}
        ax.plot(*h.get_data(), color=h.get_color(), linestyle=h.get_linestyle(),
                marker=h.get_marker(), label=h.get_label(), alpha=h.get_alpha(),
                linewidth=s["LineWidth"], markersize=s["MarkerSize"] if has else None, **mc)
    for t in src.texts:
        ax.text(*t.get_position(), t.get_text(), color=t.get_color(), fontsize=t.get_fontsize())
    ax.set_xlim(src.get_xlim())
    ax.set_ylim(src.get_ylim())
    ax.set_xscale(src.get_xscale())
    ax.set_yscale(src.get_yscale())
    out.update(axes=[ax], main=[ax], bottom=ax, data=_lines_table(ax))
    return out


def _draw_combine(st, fig):
    """Figures saved earlier, as one: panels side by side, one above the other
    or in a grid, each labelled (a), (b) ...; others as insets in a corner of
    a panel (drawCombine). Each part is read from its saved figure
    (<name>.mplfig, which Save figure writes with "fig" ticked) and copied in
, lines, points, limits, labels, colour bar, legend, so the Style tab
    then dresses every part alike."""
    out = _blank()
    C = st["data"] or {}
    P = list(C.get("parts", []))
    if not P:
        raise ModelError("raman:figures:nothingToCombine", "Tick the saved figures to combine (the Data tab).")
    panels = [q for q in P if q.get("role", "panel") == "panel"]
    insets = [q for q in P if q.get("role", "panel") != "panel"]
    n = len(panels)
    if n == 0:
        raise ModelError("raman:figures:noPanel", "Make at least one of the ticked figures a panel.")
    lay = st.get("layout", "row")
    if lay == "column":
        r, c = n, 1
    elif lay == "grid":
        c = math.ceil(math.sqrt(n))
        r = math.ceil(n / c)
    else:
        r, c = 1, n
    s = st["style"]
    axs, names, roles = [], [], []
    for k, q in enumerate(panels):
        ax = fig.add_subplot(r, c, k + 1)
        _copy_saved(q["file"], ax)
        axs.append(ax)
        lab = _panel_label(k + 1, C.get("labelStyle", "(a)"))
        names.append(q.get("name", ""))
        roles.append("panel " + lab)
        if lab:
            t = ax.text(0.03, 0.97, lab, transform=ax.transAxes, va="top", ha="left", fontweight="bold",
                        fontfamily=s["Font"], fontsize=s["FontSize"] + 1, color=_rgb(s["FontColor"]))
            t.set_gid(f"rs:panel{k + 1}")
    try:
        fig.tight_layout()
    except Exception:  # noqa: BLE001
        pass
    # insets: placed once the panels have their size, in a corner of their panel
    iax = []
    for k, q in enumerate(insets):
        h = min(max(int(round(q.get("host", 1))), 1), n)
        hp = axs[h - 1].get_position()
        sz = min(max(float(q.get("size", 0.4)), 0.15), 0.7)
        m = 0.05
        w, hh = sz * hp.width, sz * hp.height
        corner = q.get("corner", "top right")
        if corner == "top left":
            x, y = hp.x0 + m * hp.width + 0.06 * hp.width, hp.y0 + hp.height * (1 - m) - hh
        elif corner == "bottom left":
            x, y = hp.x0 + m * hp.width + 0.06 * hp.width, hp.y0 + m * hp.height + 0.08 * hp.height
        elif corner == "bottom right":
            x, y = hp.x0 + hp.width * (1 - m) - w, hp.y0 + m * hp.height + 0.08 * hp.height
        else:
            x, y = hp.x0 + hp.width * (1 - m) - w, hp.y0 + hp.height * (1 - m) - hh
        a = fig.add_axes([x, y, w, hh])
        a.set_gid(f"rs:inset{k + 1}")
        _copy_saved(q["file"], a)
        iax.append(a)
        names.append(q.get("name", ""))
        roles.append("inset in " + _panel_label(h, "(a)"))
    out.update(axes=axs + iax, main=[], bottom=axs[-1], shared=False)
    out["data"] = pd.DataFrame({"Figure": names, "As": roles})
    return out


def _panel_label(k: int, style) -> str:
    """ "(a)", "a", "A", "(A)" or "" for panel K."""
    letter = chr(ord("a") + k - 1)
    style = str(style)
    if style == "a":
        return letter
    if style == "A":
        return letter.upper()
    if style == "(A)":
        return f"({letter.upper()})"
    if style == "none":
        return ""
    return f"({letter})"


def _copy_saved(file, ax) -> None:
    """The main plot of the saved figure FILE copied into AX (copySaved): what
    is drawn, the limits and scales, the labels, a colour bar and a legend if
    it had them."""
    import pickle
    from pathlib import Path
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection, QuadMesh
    from matplotlib.image import AxesImage
    file = Path(file)
    if not file.is_file():
        raise ModelError("raman:figures:noFig", f"{file} is missing: save that figure again (Save figure "
                         "writes the .mplfig the combination is made from, with fig ticked).")
    with open(file, "rb") as f:
        src_fig = pickle.load(f)  # noqa: S301 (the project's own saved figure)
    A = [a for a in src_fig.axes if a.get_label() != "<colorbar>"
         and not str(a.get_gid() or "").startswith("rs:inset")]
    if not A:
        raise ModelError("raman:figures:noAxes", f"{file} has no plot in it.")
    # the largest axes is the main plot
    src = max(A, key=lambda a: a.get_position().width * a.get_position().height)
    mappable = None
    for h in src.get_lines():
        ax.plot(*h.get_data(), color=h.get_color(), linestyle=h.get_linestyle(), linewidth=h.get_linewidth(),
                marker=h.get_marker(), markersize=h.get_markersize(), label=h.get_label(), alpha=h.get_alpha(),
                markerfacecolor=h.get_markerfacecolor(), markeredgecolor=h.get_markeredgecolor())
    for col in src.collections:
        try:
            if isinstance(col, QuadMesh):
                m = ax.pcolormesh(*_mesh_xy(col), col.get_array().reshape(_mesh_shape(col)),
                                  cmap=col.get_cmap(), norm=col.norm, shading="auto")
                mappable = m
            elif isinstance(col, PathCollection):
                off = col.get_offsets()
                ax.scatter(off[:, 0], off[:, 1], s=col.get_sizes(), c=col.get_facecolors(),
                           edgecolors=col.get_edgecolors(), label=col.get_label(), alpha=col.get_alpha())
            elif isinstance(col, (PolyCollection, LineCollection)):
                cls = type(col)
                segs = ([p.vertices for p in col.get_paths()] if isinstance(col, PolyCollection)
                        else col.get_segments())
                kw = dict(facecolors=col.get_facecolors(), edgecolors=col.get_edgecolors(),
                          linewidths=col.get_linewidths(), alpha=col.get_alpha())
                if isinstance(col, LineCollection):
                    kw = dict(colors=col.get_colors(), linewidths=col.get_linewidths(), alpha=col.get_alpha())
                ax.add_collection(cls(segs, **kw))
        except Exception:  # noqa: BLE001 (what cannot be copied is left out)
            continue
    for im in src.images:
        if isinstance(im, AxesImage):
            mappable = ax.imshow(im.get_array(), extent=im.get_extent(), cmap=im.get_cmap(), norm=im.norm,
                                 aspect="auto", origin=im.origin)
    for tx in src.texts:
        if str(tx.get_gid() or "").startswith("rs:panel"):
            continue
        ax.text(*tx.get_position(), tx.get_text(), color=tx.get_color(), fontsize=tx.get_fontsize(),
                transform=ax.transAxes if tx.get_transform() == src.transAxes else ax.transData,
                ha=tx.get_ha(), va=tx.get_va(), rotation=tx.get_rotation())
    ax.set_xscale(src.get_xscale())
    ax.set_yscale(src.get_yscale())
    ax.set_xlim(src.get_xlim())
    ax.set_ylim(src.get_ylim())
    ax.set_frame_on(src.get_frame_on())
    ax.set_xlabel(src.get_xlabel())
    ax.set_ylabel(src.get_ylabel())
    if src.get_title():
        ax.set_title(src.get_title())
    cbs = [a for a in src_fig.axes if a.get_label() == "<colorbar>"]
    if cbs and mappable is not None:
        cb = ax.figure.colorbar(mappable, ax=ax, **_CBAR)
        cb.set_label(cbs[0].get_ylabel())
    lg = src.get_legend()
    if lg is not None and lg.get_visible():
        ax.legend(loc=lg._loc, frameon=lg.get_frame_on())


def _mesh_shape(col):
    c = getattr(col, "_coordinates", None)
    return (c.shape[0] - 1, c.shape[1] - 1) if c is not None else (-1,)


def _mesh_xy(col):
    c = col._coordinates
    return c[..., 0], c[..., 1]


def _draw_script(st, fig):
    """Run the user's own Python code, with the data as named variables."""
    out = _blank()
    made = {"axes": [fig.add_subplot(111)]}

    def panels(rows, cols=1):
        fig.clf()
        made["axes"] = [fig.add_subplot(rows, cols, i + 1) for i in range(rows * cols)]
        return made["axes"]

    ns = {"np": np, "pd": pd, "ax": made["axes"][0], "fig": fig, "panels": panels}
    ns.update(dict(st["data"].get("Vars", {}) or {}))
    try:
        exec(compile(str(st["data"].get("Code", "")), "<figure script>", "exec"), ns)  # noqa: S102
    except Exception as e:  # noqa: BLE001
        raise ModelError("raman:figures:script", f"Your script stopped: {e}") from e
    axs = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    out.update(axes=axs, main=axs, bottom=axs[-1] if axs else None, shared=False)
    parts = [_lines_table(None)] + [_lines_table(a) for a in axs]
    out["data"] = pd.concat(parts, ignore_index=True)
    return out


def _lines_table(ax):
    D = pd.DataFrame({"Series": pd.Series(dtype=str), "x": pd.Series(dtype=float),
                      "y": pd.Series(dtype=float)})
    if ax is None:
        return D
    parts = [D]
    for h in ax.get_lines():
        x, y = h.get_data()
        if np.size(x) < 2:
            continue
        lab = str(h.get_label() or "")
        if lab.startswith("_"):
            lab = ""
        parts.append(pd.DataFrame({"Series": [lab] * np.size(x), "x": np.asarray(x, float),
                                   "y": np.asarray(y, float)}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------
#  Pieces
# ---------------------------------------------------------------------------------
def _tiles(fig, n, cols):
    nc = _num(cols)
    nc = round(nc) if math.isfinite(nc) and nc >= 1 else math.ceil(math.sqrt(n))
    nc = min(nc, n)
    nr = math.ceil(n / nc)
    return [fig.add_subplot(nr, nc, k + 1) for k in range(n)]


def _link(axs, same_y):
    if len(axs) < 2:
        return
    for a in axs[1:]:
        a.sharex(axs[0])
        if same_y:
            a.sharey(axs[0])


def marker_colours(col, s, hollow: bool = False) -> dict:
    """A marker's fill and rim, as the style says: as the line (COL), hollow,
    or one colour (markerColours). HOLLOW: "as the line" means no fill (the
    data points of a fit)."""
    face, edge = str(s.get("MarkerFace", "line")), str(s.get("MarkerEdge", "line"))
    if face == "none":
        fc = "none"
    elif face == "color":
        fc = _rgb(s.get("MarkerFaceColor", (1, 1, 1)))
    else:
        fc = "none" if hollow else col
    ec = _rgb(s.get("MarkerEdgeColor", (0, 0, 0))) if edge == "color" else col
    return dict(markerfacecolor=fc, markeredgecolor=ec)


def _line1(ax, x, y, col, s, name):
    mk = _MARKERS.get(str(s["Marker"]), "None")
    kw = {}
    if mk != "None":
        kw = marker_colours(col, s)
    return ax.plot(x, y, linestyle=_LINES.get(str(s["LineStyle"]), "-"), linewidth=s["LineWidth"],
                   marker=mk, markersize=s["MarkerSize"], color=col, alpha=s["Alpha"],
                   label=tex(name, "tex"), **kw)[0]


def _series1(ax, q, col, s, it):
    mk = str(s["Marker"])
    if mk == "none" and s["LineStyle"] == "none":
        mk = "o"
    m = _MARKERS.get(mk, "None")
    e = np.asarray(q.get("e", np.full(np.size(q["x"]), np.nan)), float).ravel()
    ls = _LINES.get(str(s["LineStyle"]), "-")
    with np.errstate(invalid="ignore"):
        has = np.any(np.isfinite(e) & (e > 0))
    if s["ErrorBars"] and has:
        e = np.where(np.isfinite(e), e, 0)
        mc = marker_colours(col, s) if m != "None" else {}
        h = ax.errorbar(q["x"], q["y"], yerr=e, linestyle=ls, linewidth=s["LineWidth"], marker=m,
                        markersize=s["MarkerSize"], color=col, capsize=s["CapSize"],
                        label=tex(q["label"], it), **mc)
    else:
        mc = marker_colours(col, s) if m != "None" else {}
        h = ax.plot(q["x"], q["y"], linestyle=ls, linewidth=s["LineWidth"], marker=m,
                    markersize=s["MarkerSize"], color=col, alpha=s["Alpha"],
                    label=tex(q["label"], it), **mc)[0]
    return h


def _style_axes(ax, s):
    fc = _rgb(s["FontColor"])
    ax.set_facecolor(_rgb(s["PlotBackground"]))
    for sp in ax.spines.values():
        sp.set_linewidth(s["AxesWidth"])
        sp.set_color(fc)
    ax.spines["top"].set_visible(bool(s["Box"]))
    ax.spines["right"].set_visible(bool(s["Box"]))
    td = {"in": "in", "out": "out", "both": "inout"}.get(str(s["TickDir"]), "in")
    from .basic import _tick_points
    L = _tick_points(ax, s["TickLength"])
    ax.tick_params(which="major", direction=td, length=L, width=s["AxesWidth"], colors=fc,
                   labelsize=s["FontSize"], top=bool(s["Box"]), right=bool(s["Box"]))
    ax.tick_params(which="minor", direction=td, length=L * 0.5, width=s["AxesWidth"] * 0.8,
                   colors=fc, top=bool(s["Box"]), right=bool(s["Box"]))
    if s["MinorTicks"]:
        ax.minorticks_on()
    else:
        ax.minorticks_off()
    ax.grid(False, which="both")
    if s["Grid"] == "major":
        ax.grid(True, which="major")
    elif s["Grid"] == "minor":
        ax.minorticks_on()
        ax.grid(True, which="both")
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontfamily(s["Font"])
        t.set_fontweight("bold" if s["BoldNumbers"] else "normal")
    for lab in (ax.xaxis.label, ax.yaxis.label):
        lab.set_fontfamily(s["Font"])
        lab.set_color(fc)
    ax.title.set_color(fc)
    ax.set_axisbelow(False)


def _trace_colours(s, v, n):
    mode = s["ColorMode"]
    if mode == "single":
        return np.tile(_rgb(s["SingleColor"]), (n, 1))
    if mode == "order":
        return colormap("lines", n)
    c = colormap(s["Colormap"], 256)
    v = np.asarray(v, float).ravel()
    if np.all(~np.isfinite(v)) or np.nanmin(v) == np.nanmax(v):
        v = np.arange(1, n + 1, dtype=float)
    t = (v - np.nanmin(v)) / max(np.nanmax(v) - np.nanmin(v), mlab.EPS)
    t[~np.isfinite(t)] = 0
    if n > 1:
        t = 0.04 + 0.88 * t
    g = np.linspace(0, 1, 256)
    return np.column_stack([np.interp(t, g, c[:, j]) for j in range(3)])


def _fill_colour(col, s):
    return _rgb(s["FillColor"]) if s["FillColorMode"] == "one" else col


def _rgb(c):
    if isinstance(c, str):
        return c
    return tuple(float(v) for v in np.ravel(c)[:3])


def _num(v) -> float:
    try:
        return float(np.ravel(v)[0]) if np.size(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def _with_defaults(spec):
    st = defaults()
    for f, v in spec.items():
        if f in ("style", "labels") and isinstance(v, dict):
            st[f].update(v)
        else:
            st[f] = v
    st["kind"] = str(st["kind"])
    st["layout"] = str(st["layout"])
    st["labels"]["Interpreter"] = str(st["labels"]["Interpreter"])
    for k in ("Moved", "Notes", "Rename"):
        v = st["labels"].get(k)
        st["labels"][k] = [] if v is None else list(v) if not isinstance(v, dict) else [v]
    return st


def _with_labels(st):
    if st["kind"] not in ("spectra", "peaks") or not st["data"]:
        return st
    st["data"] = [dict(d, label=_shown_name(d["name"], st["labels"])) for d in st["data"]]
    return st


def _shown_name(n, L):
    """Your name for a trace if you gave one, exactly as typed; otherwise its
    own name, with any underscore kept an underscore."""
    s = _rename(n, L["Rename"])
    if s == str(n) and L["Interpreter"] != "none":
        s = s.replace("_", "\\_")
    return s


def _rename(n, R):
    n = str(n)
    for row in R or []:
        if len(row) >= 2 and str(row[0]) == n and str(row[1]).strip():
            return str(row[1])
    return n


def _draw_notes(notes, axs, s):
    if not notes or not axs:
        return
    ax = axs[0]
    for k, n in enumerate(notes, start=1):
        t = ax.text(n["pos"][0], n["pos"][1], tex(n["text"], "tex"), gid=f"rs:note{k}",
                    fontfamily=s["Font"], fontsize=s["FontSize"], color=_rgb(s["FontColor"]),
                    clip_on=True)
        if n.get("box"):
            t.set_bbox(dict(facecolor="white", edgecolor=(0.55, 0.57, 0.62), pad=4))
        # turned, if it was (degrees, anticlockwise)
        a = n.get("angle", 0) or 0
        if math.isfinite(a) and a != 0:
            t.set_rotation(a)


def _draw_shapes(shapes, axs, s):
    """The shapes added on the figure (arrows, lines, rectangles, ellipses),
    on the main plot, in data units (drawShapes); a shape does not stretch
    the axes."""
    if not shapes or not axs:
        return
    ax = axs[0]
    xl, yl = ax.get_xlim(), ax.get_ylim()
    for k, S in enumerate(shapes, start=1):
        draw_shape(ax, S, k, s["FontColor"], s["LineWidth"])
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def draw_shape(ax, S, k, colour, width):
    """One shape added on a figure, drawn into AX in data units (drawShape.m):
    S["type"] "arrow", "doublearrow", "line", "rectangle" or "ellipse", from
    (x1, y1) to (x2, y2), an arrow points at the second; a rectangle or
    ellipse fills the box they span, with S's color, width, style ("-",
    "--", ":") and fill (a colour, see-through, or None) where given, COLOUR
    and WIDTH otherwise. Every part has the gid rs:shape<K>."""
    from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
    col = _rgb(S["color"]) if S.get("color") is not None and len(S["color"]) == 3 else _rgb(colour)
    w = S["width"] if S.get("width") else width
    ls = S.get("style") or "-"
    fillc = S.get("fill")
    typ = S.get("type") or "arrow"
    x1, y1, x2, y2 = (float(S[k_]) for k_ in ("x1", "y1", "x2", "y2"))
    gid = f"rs:shape{k}"
    out = []
    if typ in ("arrow", "doublearrow"):
        # the head a few points long, more for a thicker line, kept its shape on screen
        style = "<|-|>" if typ == "doublearrow" else "-|>"
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9 + 2.5 * w,
                            color=col, linewidth=w, linestyle=ls, shrinkA=0, shrinkB=0, clip_on=False)
        ax.add_patch(a)
        out.append(a)
    elif typ == "line":
        out += ax.plot([x1, x2], [y1, y2], color=col, linewidth=w, linestyle=ls, clip_on=False,
                       scalex=False, scaley=False, label="_nolegend_")
    elif typ in ("rectangle", "ellipse"):
        fc = _rgb(fillc) if fillc is not None and len(fillc) == 3 else col
        fa = 0.25 if fillc is not None and len(fillc) == 3 else 0.0
        if typ == "rectangle":
            p = Rectangle((min(x1, x2), min(y1, y2)), abs(x2 - x1), abs(y2 - y1))
        else:
            p = Ellipse(((x1 + x2) / 2, (y1 + y2) / 2), abs(x2 - x1), abs(y2 - y1))
        p.set_facecolor((*fc[:3], fa))
        p.set_edgecolor(col)
        p.set_linewidth(w)
        p.set_linestyle(ls)
        p.set_clip_on(False)
        ax.add_patch(p)
        out.append(p)
    for h in out:
        h.set_gid(gid)
    return out


def _place_moved(moved, fig):
    from matplotlib.legend import Legend
    for m in moved or []:
        pos = m.get("pos")
        if pos is None or np.size(pos) == 0:
            continue
        h = _find_gid(fig, m.get("tag", ""))
        if h is None:
            continue
        if isinstance(h, Legend):
            h.set_loc((float(pos[0]), float(pos[1])))
        else:
            h.set_position((float(pos[0]), float(pos[1])))


def _find_gid(fig, tag):
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is not None and lg.get_gid() == tag:
            return lg
        for t in ax.texts:
            if t.get_gid() == tag:
                return t
    return None


def _apply_extra(E, fig, out) -> list[str]:
    """Any property of any part, by name: rows of (Part, Property, Value).

    Property names are matplotlib's; MATLAB's (LineWidth, FontName ...) work
    too, as their lower-case forms are matplotlib's. Values are read as
    literals only (numbers, lists, quoted text, true/false), so a typed value
    never runs code.
    """
    problems = []
    if E is None:
        return problems
    if isinstance(E, pd.DataFrame):
        E = E.values.tolist()
    for row in E:
        part, prop, raw = str(row[0]), str(row[1]).strip(), str(row[2])
        if not prop:
            continue
        v = _value_of(raw)
        hs = _parts_of(part, fig, out)
        if not hs:
            problems.append(f"{part}: there is none on this figure")
            continue
        try:
            for h in hs:
                _set_prop(h, prop, v)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{part} {prop}: {e}")
    return problems


def _set_prop(h, prop, v):
    p = prop.lower()
    if isinstance(v, str) and v in ("on", "off"):
        v = v == "on"
    if isinstance(v, list) and len(v) in (3, 4) and all(isinstance(t, (int, float)) for t in v) \
            and ("color" in p or "colour" in p):
        v = tuple(v)
    aliases = {"fontname": "fontfamily", "xdir": None, "markerfacecolor": "markerfacecolor"}
    if p in aliases and aliases[p]:
        p = aliases[p]
    if p == "xdir" and hasattr(h, "invert_xaxis"):
        if (v == "reverse") != h.xaxis_inverted():
            h.invert_xaxis()
        return
    h.set(**{p: v})


def _value_of(raw: str):
    t = raw.strip()
    if t == "true":
        return True
    if t == "false":
        return False
    if len(t) >= 2 and t[0] in "'\"" and t[-1] == t[0]:
        return t[1:-1]
    s = t
    if s.startswith("[") and s.endswith("]") and "," not in s:
        s = "[" + ",".join(s[1:-1].split()) + "]"
    try:
        v = ast.literal_eval(s)
        if isinstance(v, tuple):
            v = list(v)
        return v
    except (ValueError, SyntaxError):
        return t


def _parts_of(part, fig, out):
    ax = out["axes"]
    if not ax and part not in ("figure", "layout"):
        return []
    if part == "axes":
        return list(ax)
    if part == "lines":
        return [h for a in fig.axes for h in a.get_lines()]
    if part == "error bars":
        return [c for a in fig.axes for c in a.containers]
    if part == "fills":
        return [h for a in fig.axes for h in a.collections]
    if part == "text":
        return [t for a in fig.axes for t in a.texts]
    if part == "legend":
        return [a.get_legend() for a in fig.axes if a.get_legend() is not None]
    if part == "colour bar":
        return [out["cbar"].ax] if out.get("cbar") is not None else []
    if part == "title":
        h = [a.title for a in ax]
        if fig._suptitle is not None:
            h.append(fig._suptitle)
        return h
    if part == "x label":
        return [a.xaxis.label for a in ax]
    if part == "y label":
        return [a.yaxis.label for a in ax]
    if part == "x axis":
        return [a.xaxis for a in ax]
    if part == "y axis":
        return [a.yaxis for a in ax]
    if part in ("layout", "figure"):
        return [fig]
    return []
