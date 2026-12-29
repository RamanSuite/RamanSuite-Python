"""Direct manipulation on the fit plot (BoundHandles.m, PeakDrag.m).

BoundHandles: the selected parameter's Lower and Upper drawn on the plot as
two lines you can drag, vertical for a centre or a width, horizontal for an
amplitude. Dragging one sets that bound (never past the other).

PeakDrag: with "drag peaks" on, press on a term's curve (or near it) and
drag. Sideways moves its centre, up and down its height; the grabbed point
stays under the pointer. A term proportional to one parameter is scaled by
it, a term with an additive offset is lifted by it. Fixed or tied parameters
do not move; a centre dragged past its bounds takes them along the same
width apart, unless its bounds are fixed (Fix bounds), where it stops.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPointF, Qt

WIDTHS = ("w", "wg", "wl", "width", "fwhm", "gamma", "sigma", "hwhm")
CENTRES = ("xc", "x0", "w0", "centre", "center", "mu", "pos", "peak")
HEIGHTS = ("a", "h", "amp", "height", "i0", "y0")


def param_role(comp, p: int) -> str:
    """"centre", "width", "amplitude" or "none" for parameter P of COMP."""
    P = comp.params
    nm = str(P.name[p]).lower()
    unit = str(P.unit[p]).lower().strip() if P.unit is not None else ""
    desc = str(P.description[p]).lower() if P.description is not None else ""
    if nm in WIDTHS or "fwhm" in desc or "width" in desc or "damping" in desc:
        return "width"
    if nm in CENTRES or "centre" in desc or "center" in desc or "frequency" in desc:
        return "centre"
    if "height" in desc or "amplitude" in desc or (not desc and nm in HEIGHTS and unit in ("a.u.", "counts")):
        return "amplitude"
    return "none"


def term_centre(M, t: int) -> float:
    T = M.terms[t]
    for p in range(T.comp.n_params):
        if param_role(T.comp, p) == "centre":
            return float(T.p0[p])
    return math.nan


def baseline_at(M, t: int, xq: float) -> float:
    if M.n_terms < 2 or not math.isfinite(xq):
        return 0.0
    Yt = M.eval_terms(M.start(), [xq])[0]
    return float(np.sum(Yt) - Yt[t])


class BoundHandles:
    def __init__(self, stage):
        self.stage = stage
        self.items = []

    def clear(self) -> None:
        for it in self.items:
            try:
                self.stage.plot.removeItem(it)
            except Exception:  # noqa: BLE001
                pass
        self.items = []

    def draw(self, full_name: str) -> None:
        """Handles for the bounds of parameter FULL_NAME ("p1.xc")."""
        self.clear()
        s = self.stage.s
        M = s.model
        if not full_name or M.n_terms == 0:
            return
        try:
            t, p = M.param_index(full_name)
        except Exception:  # noqa: BLE001
            return
        role = param_role(M.terms[t].comp, p)
        if role == "none":
            return
        anchor = term_centre(M, t)
        base = 0.0
        if role == "width" and not math.isfinite(anchor):
            return
        if role == "amplitude":
            vb = self.stage.plot.getPlotItem().getViewBox()
            if not math.isfinite(anchor):
                anchor = float(np.mean(vb.viewRange()[0]))
            base = baseline_at(M, t, anchor)
        from . import widgets as W
        col = W.turbo(max(M.n_terms, 2))[t]
        T = M.terms[t]
        for side, v in (("lower", float(T.lower[p])), ("upper", float(T.upper[p]))):
            if not math.isfinite(v):
                continue
            pos, vertical = self.to_axis(role, v, anchor, base)
            line = pg.InfiniteLine(pos=pos, angle=90 if vertical else 0, movable=True,
                                   pen=pg.mkPen(col, width=1.6),
                                   hoverPen=pg.mkPen(col, width=3),
                                   label=f"{T.comp.params.name[p]} {'lo' if side == 'lower' else 'hi'}"
                                         " {value:.4g}",
                                   labelOpts=dict(position=0.92 if vertical else 0.9, color=col,
                                                  movable=False))
            line.setZValue(20)
            line._rs = dict(name=full_name, side=side, role=role, anchor=anchor, base=base, t=t, p=p)
            if role == "width":
                line.label.setFormat(f"{T.comp.params.name[p]} {'lo' if side == 'lower' else 'hi'}"
                                     f" {v:.4g}")
            line.sigPositionChangeFinished.connect(self._moved)
            self.stage.plot.addItem(line)
            self.items.append(line)

    @staticmethod
    def to_axis(role, v, anchor, base):
        if role == "centre":
            return v, True
        if role == "width":
            return anchor + v / 2, True
        return base + v, False

    @staticmethod
    def from_axis(role, pos, anchor, base):
        if role == "centre":
            return pos
        if role == "width":
            return 2 * abs(pos - anchor)
        return pos - base

    def _moved(self, line) -> None:
        d = line._rs
        s = self.stage.s
        M = s.model
        T = M.terms[d["t"]]
        v = self.from_axis(d["role"], float(line.value()), d["anchor"], d["base"])
        if d["side"] == "lower":
            v = min(v, float(T.upper[d["p"]]))
            M = M.set_param(d["name"], lower=v)
        else:
            v = max(v, float(T.lower[d["p"]]))
            M = M.set_param(d["name"], upper=v)
        s._last_push = 0
        s.model = M
        s.say("%s: %s bound set to %.6g.", d["name"], d["side"], v)


class PeakDrag(QObject):
    """Pick a term up off the fit plot and move it."""

    GRAB = 25   # how near a press must be to a curve, in pixels

    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        self.drag = None
        stage.plot.viewport().installEventFilter(self)

    def enabled(self) -> bool:
        try:
            c = self.stage.app.ctrl.get("dragPeaks")
            return c is not None and c.isChecked()
        except RuntimeError:          # the window is closing: its widgets are gone
            return False

    #, which term is under the pointer -----------------------------------------------------
    def _view(self, ev):
        vb = self.stage.plot.getPlotItem().getViewBox()
        sp = self.stage.plot.mapToScene(ev.position().toPoint())
        return vb, vb.mapSceneToView(sp), sp

    def pick(self, x: float, y: float, scene_pt=None):
        """(term index, displayed value at x, floor at x) of the nearest curve."""
        st = self.stage
        M = st.s.model
        if M.n_terms == 0:
            return None
        xf = np.linspace(*st.curve_span(), 1200)
        Yt = M.eval_terms(M.start(), xf)
        Yd, _, floors = M.display_terms(Yt, xf)
        i = int(np.argmin(np.abs(xf - x)))
        vb = st.plot.getPlotItem().getViewBox()
        best, dist = None, math.inf
        for t in range(Yd.shape[1]):
            yv = Yd[i, t]
            if not math.isfinite(yv):
                continue
            if scene_pt is not None:
                d = abs(vb.mapViewToScene(QPointF(xf[i], yv)).y() - scene_pt.y())
            else:
                d = abs(yv - y)
            if d < dist:
                best, dist = t, d
        if best is None or (scene_pt is not None and dist > self.GRAB):
            return None
        fl = floors[i, best] if math.isfinite(floors[i, best]) else 0.0
        if M.terms[best].comp.kind == "background":
            fl = 0.0
        return best, float(Yd[i, best]), float(fl)

    #, the parameters a drag moves ------------------------------------------------------------
    @staticmethod
    def handles(M, t):
        """(centre index or None, (kind, index) of the height parameter or None)."""
        T = M.terms[t]
        c = T.comp
        free = [not T.fixed[j] and not T.tie[j] for j in range(c.n_params)]
        ic = next((j for j in range(c.n_params) if param_role(c, j) == "centre" and free[j]), None)
        xs = np.linspace(-1, 1, 7) * (abs(term_centre(M, t)) + 10) + (term_centre(M, t)
                                                                    if math.isfinite(term_centre(M, t)) else 0)
        y0 = c.eval(T.p0, xs)
        hs = None
        for j in range(c.n_params):
            if not free[j] or j == ic or T.p0[j] == 0:
                continue
            p2 = T.p0.copy()
            p2[j] *= 2
            try:
                if np.allclose(c.eval(p2, xs), 2 * y0, rtol=1e-6, atol=1e-12) and np.any(y0 != 0):
                    hs = ("scale", j)
                    break
            except Exception:  # noqa: BLE001
                continue
        if hs is None:
            for j in range(c.n_params):
                if not free[j] or j == ic:
                    continue
                p2 = T.p0.copy()
                p2[j] += 1
                try:
                    if np.allclose(c.eval(p2, xs), y0 + 1, rtol=1e-9, atol=1e-9):
                        hs = ("offset", j)
                        break
                except Exception:  # noqa: BLE001
                    continue
        return ic, hs

    #, the drag -------------------------------------------------------------------------------
    def eventFilter(self, obj, ev) -> bool:
        if not self.enabled():
            return False
        et = ev.type()
        if et == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            vb, pt, sp = self._view(ev)
            hit = self.pick(pt.x(), pt.y(), sp)
            if hit is None:
                return False
            self.begin(hit, pt.x(), pt.y())
            return True
        if et == QEvent.MouseMove and self.drag is not None:
            _, pt, _ = self._view(ev)
            self.move(pt.x(), pt.y())
            return True
        if et == QEvent.MouseButtonRelease and self.drag is not None:
            self.end()
            return True
        return False

    def begin(self, hit, x0, y0) -> None:
        t, yshow, floor = hit
        M = self.stage.s.model
        ic, hs = self.handles(M, t)
        T = M.terms[t]
        self.drag = dict(t=t, x0=x0, y0=y0, floor=floor, ic=ic, hs=hs, M0=M,
                         c0=float(T.p0[ic]) if ic is not None else math.nan,
                         h0=float(T.p0[hs[1]]) if hs else math.nan, grab=yshow, preview=M)
        self.stage.selected_term = M.labels[t]

    def move(self, x, y) -> None:
        d = self.drag
        M = d["M0"]
        lbl = M.labels[d["t"]]
        T = M.terms[d["t"]]
        pn = T.comp.param_names
        if d["ic"] is not None:
            name = f"{lbl}.{pn[d['ic']]}"
            c = d["c0"] + (x - d["x0"])
            lo, hi = float(T.lower[d["ic"]]), float(T.upper[d["ic"]])
            if name in M.locked_bounds:
                c = min(max(c, lo), hi)
            else:
                if c < lo:
                    M = M.set_param(name, lower=c, upper=hi - (lo - c))
                elif c > hi:
                    M = M.set_param(name, upper=c, lower=lo + (c - hi))
            M = M.set_param(name, value=c)
        if d["hs"] is not None:
            kind, j = d["hs"]
            name = f"{lbl}.{pn[j]}"
            if kind == "scale":
                den = d["grab"] - d["floor"]
                v = d["h0"] * (y - d["floor"]) / den if den != 0 else d["h0"]
            else:
                v = d["h0"] + (y - d["y0"])
            v = min(max(v, float(T.lower[j])), float(T.upper[j]))
            M = M.set_param(name, value=v)
        d["preview"] = M
        self.stage.refresh_plot(keep_view=True, model=M)
        self.stage.s.hint("Moving %s: %s", lbl, self.describe(M, d))

    @staticmethod
    def describe(M, d) -> str:
        """"x_c = 199.8, A = 800": what the drag changes, as it is now."""
        T = M.terms[d["t"]]
        pn = T.comp.param_names
        js = [j for j in (d["ic"], d["hs"][1] if d["hs"] else None) if j is not None]
        return ", ".join(f"{pn[j]} = {float(T.p0[j]):.6g}" for j in js)

    def end(self) -> None:
        d, self.drag = self.drag, None
        s = self.stage.s
        s._last_push = 0
        s.fit_result = None
        s.model = d["preview"]
        M, t, ic = d["preview"], d["t"], d["ic"]
        msg = self.describe(M, d)
        if ic is not None and float(M.terms[t].lower[ic]) != float(d["M0"].terms[t].lower[ic]):
            msg += (f" (its bounds moved with it: {float(M.terms[t].lower[ic]):.6g} to "
                    f"{float(M.terms[t].upper[ic]):.6g})")
        s.say("Moved %s: %s.", M.labels[t], msg)
