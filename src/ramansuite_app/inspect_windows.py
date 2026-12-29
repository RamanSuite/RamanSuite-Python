"""Windows that show what a correction did (CorrectStage.showDarkFit,
showFilterFit, CalibrationDialog.m): a correction is a fit, and a fit you
cannot see is a number you have to take on trust."""

from __future__ import annotations

import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QWidget

from ramansuite import correct

from . import widgets as W


class DarkFitWindow(QDialog):
    """The polynomial fitted to the dark, and how well it fits."""

    def __init__(self, stage):
        super().__init__(stage.app)
        self.stage = stage
        self.setWindowTitle("Dark: polynomial fit")
        self.resize(760, 560)
        lay = W.vbox(self, margins=(12, 10, 12, 10))
        h = W.hbox(spacing=24)
        self.order = W.label("…", bold=True)
        self.rms = W.label("…", bold=True)
        self.r2 = W.label("…", bold=True)
        for cap, w in (("ORDER", self.order), ("RMS OF RESIDUAL", self.rms), ("R²", self.r2)):
            v = W.vbox(spacing=0)
            v.addWidget(W.label(cap, muted=True))
            v.addWidget(w)
            h.addLayout(v)
        h.addStretch(1)
        lay.addLayout(h)
        self.plot = W.Plot()
        self.plot.add_legend()
        self.res = W.Plot()
        self.res.setMaximumHeight(140)
        self.res.setXLink(self.plot)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.res)
        self.refresh()

    def refresh(self):
        d = self.stage.s.refs.get("dark")
        if d is None:
            return None
        order = self.stage.dark_order.value()
        try:
            _, info = correct.dark_polynomial(d, order)
        except Exception as e:  # noqa: BLE001
            self.plot.setTitle(str(e))
            return None
        p = self.plot
        p.clear_all(info["Name"])
        p.line(info["X"], info["Y"], colour=(140, 148, 166), width=0, symbol="o", symbol_size=3,
               name="dark (measured)")
        p.line(info["X"], info["Fit"], colour=(204, 38, 38), width=2,
               name=f"polynomial, order {order}", decimated=False)
        p.labels("", "Dark counts")
        self.res.clear_all()
        self.res.line(info["X"], info["Residual"], colour=(51, 87, 153), width=1)
        self.res.labels("Raman shift (cm⁻¹)", "residual")
        self.order.setText(str(order))
        self.rms.setText(f"{info['RMS']:.3g} counts")
        self.r2.setText(f"{info['R2']:.5f}")
        return info


class FilterWindow(QDialog):
    """Every curve of the filter correction, or only the response and its fit
    with a table of how well each polynomial order does."""

    def __init__(self, stage):
        super().__init__(stage.app)
        self.stage = stage
        self.setWindowTitle("Filter correction")
        self.resize(1000, 860)
        lay = W.vbox(self, margins=(12, 10, 12, 10), spacing=4)
        top = W.hbox()
        self.info = W.label("", muted=True)
        top.addWidget(self.info, 1)
        top.addWidget(W.label("View"))
        self.view = W.combo(["All curves", "Response fit only"], data=["all", "fit"], fn=self.refresh,
                            tip="Response fit only: the normalised white light, the curve fitted to it, what "
                                "is left over, and how each polynomial order does, to choose the fit first")
        top.addWidget(self.view)
        self.dark_on = W.check("Show dark fit", True, self.refresh)
        top.addWidget(self.dark_on)
        top.addWidget(W.label("Spectrum"))
        self.spec = W.combo([], fn=self.refresh)
        top.addWidget(self.spec)
        lay.addLayout(top)
        self.ax = [W.Plot() for _ in range(4)]
        for a in self.ax:
            a.add_legend()
            lay.addWidget(a, 1)
        for a in self.ax[1:]:
            a.setXLink(self.ax[0])
        fit = W.Card("Fit to the response", fold=False, undock=False)
        g = W.grid(fit.body)
        g.addWidget(W.label("fit"), 0, 0)
        self.fit = W.combo(["smooth", "polynomial", "none"], stage.resp_fit.currentData(),
                           fn=lambda: self.mirror(stage.resp_fit, self.fit.currentText()))
        g.addWidget(self.fit, 0, 1)
        g.addWidget(W.label("order"), 1, 0)
        self.ord = W.spin(stage.resp_order.value(), 1, 20, integer=True,
                          fn=lambda: self.mirror(stage.resp_order, self.ord.value()))
        g.addWidget(self.ord, 1, 1)
        g.addWidget(W.label("span"), 2, 0)
        self.span = W.spin(stage.resp_span.value(), 0, 1, step=0.01, decimals=3,
                           fn=lambda: self.mirror(stage.resp_span, self.span.value()))
        g.addWidget(self.span, 2, 1)
        # (Theme.quiet: MATLAB's hint "Click a row of the table to use that order." is hidden)
        self.compare = W.Table(fit_rows=False)
        self.compare.clicked.connect(self.pick_order)
        g.addWidget(self.compare, 0, 2, 4, 1)
        g.setColumnStretch(2, 1)
        self.fit_card = fit
        lay.addWidget(fit)
        S = stage.stage_input()
        if S is not None:
            W.set_items(self.spec, [S.get(k).name for k in range(S.n_spectra)], list(range(S.n_spectra)))
        self.refresh()

    def mirror(self, ctrl, v) -> None:
        if hasattr(ctrl, "setCurrentText") and isinstance(v, str):
            W.set_combo(ctrl, v)
        else:
            ctrl.setValue(v)
        self.refresh()

    def pick_order(self, index) -> None:
        k = int(self.compare.df["Order"].iloc[index.row()])
        W.set_combo(self.stage.resp_fit, "polynomial")
        self.stage.resp_order.setValue(k)
        self.fit.setCurrentText("polynomial")
        self.ord.setValue(k)

    def options(self):
        """The filter card's options, exactly as the correction uses them."""
        kw, _ = self.stage.response_options(self.stage.stage_input())
        return kw

    def refresh(self):
        st = self.stage
        white = st.s.refs.get("white")
        if white is None:
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                R, info = correct.instrument_response(white, **self.options())
        except Exception as e:  # noqa: BLE001
            self.ax[1].setTitle(str(e))
            return None
        x = info["x"]
        for a in self.ax:
            a.clear_all()
            a.enableAutoRange()
        if self.view.currentData() == "fit":
            return self.draw_fit(info)
        for a in self.ax:
            a.setVisible(True)
        self.fit_card.setVisible(True)
        has_dark = np.any(np.isfinite(np.asarray(info["darkRaw"], float))) \
            if info["darkRaw"] is not None else False
        fitted = has_dark and info["darkUsed"] != "direct"
        a0 = self.ax[0]
        a0.setVisible(bool(self.dark_on.isChecked() and has_dark))
        if a0.isVisible():
            a0.line(x, info["darkRaw"], colour=(158, 163, 179), width=0, symbol="o", symbol_size=3,
                    name="dark")
            if fitted:
                a0.line(x, info["dark"], colour=(204, 38, 38), width=1.8, name="dark fit")
            a0.setTitle("Dark of the white light")
        a1 = self.ax[1]
        a1.line(x, info["white"], colour=(38, 38, 46), width=1, name="white light")
        if has_dark:
            a1.line(x, info["dark"] if fitted else info["darkRaw"], colour=(204, 38, 38), width=1.5,
                    name="dark fit" if fitted else "dark")
        a1.line(x, info["rawResponse"], colour=(31, 89, 204), width=1, name="white light − dark")
        a1.setTitle("White light")
        a2 = self.ax[2]
        a2.line(x, info["beforeFit"], colour=(179, 189, 224), width=1, name="normalised white light")
        a2.line(x, info["response"], colour=(191, 26, 153), width=2, name="response used")
        a2.setTitle("Filter response")
        a3 = self.ax[3]
        S = st.stage_input()
        k = self.spec.currentData()
        if S is not None and k is not None and 0 <= k < S.n_spectra:
            s = S.get(int(k))
            c = correct.apply_response(s, R)
            a3.line(s.x, s.y, colour=(158, 163, 179), width=2.2, name="before")
            a3.line(c.x, c.y, colour=(217, 26, 26), width=1, name="after")
            a3.setTitle(f"Spectrum {s.name}: before and after correction")
        else:
            a3.setTitle("No spectra loaded to correct")
        a3.labels("Raman shift (cm⁻¹)", "Counts")
        self.compare.set_frame(self.compare_orders())
        self.info.setText(f"response: {st.resp_fit.currentData()}   ·   x {np.min(x):.4g} to "
                          f"{np.max(x):.4g}")
        return info

    def draw_fit(self, info):
        x = info["x"]
        for a, vis in zip(self.ax, (False, False, True, True)):
            a.setVisible(vis)
        a2, a3 = self.ax[2], self.ax[3]
        a2.line(x, info["beforeFit"], colour=(140, 158, 217), width=1, name="normalised white light")
        a2.line(x, info["response"], colour=(191, 26, 153), width=2, name="fitted response")
        a2.setTitle("Filter response and the curve fitted to it")
        r = np.asarray(info["beforeFit"]) - np.asarray(info["response"])
        a3.line(x, r, colour=(51, 87, 153), width=1)
        a3.setTitle("Left over: normalised white light minus the fit")
        a3.labels("Raman shift (cm⁻¹)", "Residual")
        T = self.compare_orders()
        self.compare.set_frame(T)
        self.info.setText(f"RMS left over {math.sqrt(float(np.nanmean(r ** 2))):.3g}")
        return T

    def compare_orders(self) -> pd.DataFrame:
        """The response fitted with every polynomial order from 1 to 12: what
        is left over, and the AIC that weighs it against the coefficients."""
        st = self.stage
        white = st.s.refs.get("white")
        kw = self.options()
        kw.pop("response_fit")
        kw.pop("poly_order")
        rows = []
        for o in range(1, 13):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, info = correct.instrument_response(white, response_fit="polynomial",
                                                          poly_order=o, **kw)
            except Exception:  # noqa: BLE001
                rows.append(dict(Order=o, RMS=math.nan, AIC=math.nan))
                continue
            r = np.asarray(info["beforeFit"]) - np.asarray(info["response"])
            n = r.size
            rows.append(dict(Order=o, RMS=math.sqrt(float(np.mean(r ** 2))),
                             AIC=n * math.log(max(float(np.sum(r ** 2)), np.finfo(float).eps) / n)
                             + 2 * (o + 1)))
        T = pd.DataFrame(rows)
        T["Note"] = ""
        if T["AIC"].notna().any():
            T.loc[int(T["AIC"].idxmin()), "Note"] = "best AIC"
        if st.resp_fit.currentData() == "polynomial":
            u = T["Order"] == st.resp_order.value()
            T.loc[u, "Note"] = (T.loc[u, "Note"] + "  in use").str.strip()
        return T


class CalibrationWindow(QDialog):
    """Fit the wavenumber standard (CalibrationDialog.m): the settings and the
    result on the left, the line and its residual on the right, what to do
    with the answer along the foot."""

    SHAPES = ["lorentzian", "voigt", "gaussian", "pseudoVoigt", "centroid", "max"]

    def __init__(self, stage):
        super().__init__(stage.app)
        from . import theme
        self.stage = stage
        self.cal = None
        self.problem = ""
        self.setWindowTitle("Fit the wavenumber standard")
        self.setStyleSheet(theme.stylesheet())
        self.resize(1000, 660)
        outer = W.vbox(self, margins=(10, 10, 10, 10), spacing=8)
        g = W.hbox(spacing=8)
        outer.addLayout(g, 1)
        left = W.vbox(spacing=8)
        lw = QWidget()
        lw.setFixedWidth(300)
        lw.setLayout(left)
        left.setContentsMargins(0, 0, 0, 0)
        g.addWidget(lw)

        # ---- settings ----
        sc = W.Card("Settings", fold=False, undock=False)
        sc.setFixedHeight(210)
        sc.add_tool("Fit", self.fit, icon="run", primary=True, tip="Fit the line over this range")
        s = W.grid(sc.body, margins=(12, 10, 12, 10), spacing=8)
        s.setHorizontalSpacing(6)
        s.setColumnMinimumWidth(0, 56)
        b = W.label("Range")
        b.setStyleSheet("font-weight: bold;")
        s.addWidget(b, 0, 0)
        self.lo = W.spin(0, -1e5, 1e5, decimals=2, buttons=False)
        self.hi = W.spin(0, -1e5, 1e5, decimals=2, buttons=False)
        s.addWidget(self.lo, 0, 1)
        s.addWidget(self.hi, 0, 2)
        self.pick = W.button("Pick", lambda: self.on_pick(self.pick.isChecked()), checkable=True,
                             tip="Shows the whole standard; drag across it to set the range the line is "
                                 "fitted over")
        s.addWidget(self.pick, 0, 3)
        s.addWidget(W.button("Auto range", self.auto_range,
                             tip="A window around the tallest point of the standard"), 1, 1, 1, 3)
        b = W.label("Shape")
        b.setStyleSheet("font-weight: bold;")
        s.addWidget(b, 2, 0)
        self.shape = W.combo(self.SHAPES, stage.cal_shape.currentText(), fn=self.fit)
        s.addWidget(self.shape, 2, 1, 1, 3)
        b = W.label("Known")
        b.setStyleSheet("font-weight: bold;")
        s.addWidget(b, 3, 0)
        self.known = W.spin(stage.known.value(), 0, 1e5, decimals=3, buttons=False, fn=self.fit,
                            tip="Where the line really is: 520.7 for Si")
        s.addWidget(self.known, 3, 1)
        s.addWidget(W.label("cm⁻¹", muted=True), 3, 2)
        for r in range(4):
            s.setRowMinimumHeight(r, 26)
        s.setRowStretch(4, 1)
        s.setColumnStretch(1, 1)
        s.setColumnStretch(2, 1)
        left.addWidget(sc)

        # ---- the result, as tiles ----
        rc = W.Card("Result", fold=False, undock=False)
        rv = W.vbox(rc.body, margins=(10, 8, 10, 8))
        self.info = W.InfoPanel()
        rv.addWidget(self.info)
        rv.addStretch(1)
        left.addWidget(rc, 1)
        # the read-outs as text, for scripts and tests; the tiles show the same
        self.r_centre = self.r_width = self.r_shift = self.r_r2 = "none"
        self.summary = W.label("")
        self.summary.setVisible(False)

        # ---- the line and its residual ----
        pc = W.Card("Standard and fit")
        pv = W.vbox(pc.body, margins=(6, 4, 6, 6), spacing=2)
        self.plot = W.Plot()
        pv.addWidget(self.plot, 1)
        self.res = W.Plot()
        self.res.setFixedHeight(120)
        self.res.labels("", "residual")
        pv.addWidget(self.res)
        g.addWidget(pc, 1)
        self.range = W.RangePicker(self.plot, self.lo, self.hi, on_change=self.on_range, edges=True)
        self.range.button = self.pick
        self.range.say = stage.s.say

        # ---- what to do with it ----
        h = W.hbox(spacing=8)
        c = W.button("Close", self.close)
        c.setFixedSize(90, 34)
        h.addWidget(c)
        h.addStretch(1)
        b = W.button("Save to the project", self.save_to_project,
                     tip="Parameters, the curve behind the plot and the figure, into 02 Data "
                         "Corrected/calibration")
        b.setFixedHeight(34)
        h.addWidget(b)
        b = W.button("Use this offset", self.use_offset, primary=True,
                     tip="Put the shift this fit implies into the correction pipeline")
        b.setFixedHeight(34)
        h.addWidget(b)
        outer.addLayout(h)

        # start on the window the pipeline would have used, so pressing Fit
        # straight away gives the same answer as not opening this at all
        self._quiet = True
        self.set_range(getattr(stage, "cal_range", None))
        self._quiet = False
        self.fit()

    def standard(self):
        return self.stage.s.refs.get("si")

    # ---- the range ----
    def set_range(self, r) -> None:
        si = self.standard()
        if si is None:
            return
        known = self.known.value()
        if r is None or len(r) != 2 or not all(math.isfinite(v) for v in r) or r[1] <= r[0]:
            r = (known - 15, known + 15)
        a, b = max(r[0], float(np.min(si.x))), min(r[1], float(np.max(si.x)))
        if b <= a:
            a, b = float(np.min(si.x)), float(np.max(si.x))
        for w, v in ((self.lo, a), (self.hi, b)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.stage.cal_range = (a, b)

    def value(self):
        a, b = self.lo.value(), self.hi.value()
        si = self.standard()
        if b <= a and si is not None:
            a, b = float(np.min(si.x)), float(np.max(si.x))
        return a, b

    def auto_range(self) -> None:
        """A window around the line, wherever it actually is: around the
        tallest point rather than the known position."""
        si = self.standard()
        if si is None:
            return
        k = int(np.nanargmax(si.y))
        self.set_range((float(si.x[k]) - 15, float(si.x[k]) + 15))
        self.fit()

    def on_range(self) -> None:
        if getattr(self, "_quiet", False):
            return
        self.stage.cal_range = self.value()
        self.fit()

    def on_pick(self, on: bool) -> None:
        """Picking needs the whole standard on screen to drag across; once the
        range is set, the plot closes in on it again."""
        self.range.arm(on)
        self.draw()

    # ---- the fit ----
    def fit(self):
        si = self.standard()
        if si is None:
            return None
        r = self.value()
        shape = self.shape.currentText()
        try:
            _, cal = correct.calibrate_axis(si, reference=si, known=[self.known.value()], method=shape,
                                            window=[r], params=getattr(self.stage, "cal_params", None))
        except Exception as e:  # noqa: BLE001
            # nothing from the last range is kept: the plot says why
            self.cal = None
            self.problem = str(e)
            self.summary.setText(self.problem)
            self.draw()
            return None
        cal = dict(cal, shape=shape, range=r, standard=si.name)
        self.cal = cal
        self.problem = ""
        self.stage.cal = cal
        self.draw()
        return cal

    def fit_result(self):
        if self.cal is None:
            return None
        f = self.cal.get("fit")
        if isinstance(f, (list, tuple, np.ndarray)) and len(f):
            f = f[0]
        return f if hasattr(f, "gof") else None

    @staticmethod
    def width_of(R) -> float:
        """The fitted FWHM, measured off the curve (a Voigt's parameters are not it)."""
        try:
            T = R.peak_table()
            return float(T[0]["FWHM"]) if T else math.nan
        except Exception:  # noqa: BLE001
            return math.nan

    def draw(self) -> None:
        """The standard over the range now chosen, shaded outside it, and the
        fit when there is one."""
        import pyqtgraph as pg
        si = self.standard()
        p, rp = self.plot, self.res
        p.clear_all()
        rp.clear_all()
        if si is None:
            return
        self.range.reattach()
        r = self.value()
        picking = self.pick.isChecked()
        if picking:
            xl = (float(np.min(si.x)), float(np.max(si.x)))
        else:
            pad = 0.10 * (r[1] - r[0])
            xl = (max(float(np.min(si.x)), r[0] - pad), min(float(np.max(si.x)), r[1] + pad))
            if not xl[1] > xl[0]:
                xl = (float(np.min(si.x)), float(np.max(si.x)))
        p.line(si.x, si.y, colour=(158, 166, 179), width=0.5)
        k = (si.x >= r[0]) & (si.x <= r[1])
        p.line(si.x[k], si.y[k], colour=(102, 107, 122), width=0, symbol="o", symbol_size=4)
        R = self.fit_result()
        if R is not None:
            xf = np.linspace(float(np.min(R.x)), float(np.max(R.x)), 4 * len(R.x))
            Yt = np.atleast_2d(R.eval_terms(xf))
            if Yt.shape[0] != xf.size:
                Yt = Yt.T
            cols = W.line_colours_matlab(max(Yt.shape[1], 2))
            for j in range(Yt.shape[1]):
                p.line(xf, Yt[:, j], colour=cols[j], width=1.0, style=Qt.DashLine, decimated=False)
            p.line(xf, Yt.sum(axis=1), colour=(204, 38, 38), width=1.6, decimated=False)
            rp.line(R.x, R.residual, colour=(51, 87, 153), width=1)
            rp.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen((191, 191, 204))))
        v = si.y[(si.x >= xl[0]) & (si.x <= xl[1])]
        if v.size and np.all(np.isfinite([np.min(v), np.max(v)])) and np.max(v) > np.min(v):
            yl = (float(np.min(v)) - 0.05 * float(np.ptp(v)), float(np.max(v)) + 0.08 * float(np.ptp(v)))
        else:
            yl = None
        p.setXRange(*xl, padding=0)
        rp.setXRange(*xl, padding=0)
        if yl is not None:
            p.setYRange(*yl, padding=0)
        # what is shaded is what was left out of the fit
        for a, b in ((xl[0], r[0]), (r[1], xl[1])):
            if b > a:
                sh = pg.LinearRegionItem(values=(a, b), brush=pg.mkBrush(107, 115, 133, 28), movable=False,
                                         pen=pg.mkPen(None))
                for ln in sh.lines:
                    ln.setPen(pg.mkPen(None))
                sh.setZValue(-20)
                p.addItem(sh)
        from ramansuite.figures import x_label
        p.labels("Raman shift (" + x_label(getattr(si, "x_unit", "cm^-1"), text=True) + ")", "Intensity")
        rp.labels("", "residual")
        cal = self.cal
        if cal is None:
            self.r_centre = self.r_width = self.r_shift = self.r_r2 = "none"
            msg = self.problem or "No fit over this range."
            p.setTitle(f'<span style="color:#B33326">{msg}</span>')
            self.show_result(msg)
            return
        found = float(np.ravel(cal["found"])[0])
        known = float(np.ravel(cal["known"])[0])
        for x, txt, col, st, anchor in ((found, f"found {found:.3f}", (51, 87, 153), Qt.SolidLine, (0, 0)),
                                        (known, f"known {known:.4g}", (166, 64, 64), Qt.DashLine, (0, 1))):
            ln = pg.InfiniteLine(x, angle=90, pen=pg.mkPen(col, width=1.2, style=st),
                                 label=txt, labelOpts=dict(color=col, position=0.95 if anchor[1] == 0
                                                           else 0.05, anchor=anchor))
            p.addItem(ln)
        p.setTitle(si.name)
        self.summary.setText(self.summary_text())
        err = float(np.ravel(cal["error"])[0]) if np.size(cal["error"]) else math.nan
        self.r_centre = f"{found:.3f}" + (f" ± {err:.3f}" if math.isfinite(err) else "") + " cm⁻¹"
        w = self.width_of(R) if R is not None else math.nan
        self.r_width = f"{w:.3f} cm⁻¹" if math.isfinite(w) else "none"
        self.r_shift = f"{cal['offset']:+.3f} cm⁻¹"
        self.r_r2 = f"{R.gof['R2']:.5f}" if R is not None else "no fit"
        self.show_result("")

    def show_result(self, problem: str) -> None:
        """The read-outs as tiles: where the line is, how wide, how far every
        axis moves, how well it fitted."""
        I = W.InfoPanel.item
        if problem:
            self.info.update([W.InfoPanel.section("Result", [], note=problem)])
            return
        r2 = self.r_r2
        try:
            v = float(r2)
            k = "good" if v >= 0.99 else ("warn" if v < 0.95 else "")
        except ValueError:
            k = ""
        num = lambda t: str(t).replace(" cm⁻¹", "").strip()   # noqa: E731
        cen = num(self.r_centre)
        self.info.update([W.InfoPanel.section("", [
            I("Centre (cm⁻¹)", cen.split(" ")[0], "accent", cen), I("FWHM (cm⁻¹)", num(self.r_width)),
            I("Axis shift (cm⁻¹)", num(self.r_shift), "accent"), I("R²", r2, k)], cols=2,
            note=f"Known {self.known.value():.4g}: every spectrum's axis moves by {self.r_shift}.")])

    def summary_text(self) -> str:
        c = self.cal
        found = float(np.ravel(c["found"])[0])
        err = float(np.ravel(c["error"])[0]) if np.size(c["error"]) else math.nan
        t = (f"{c['shape']} over [{c['range'][0]:.4g} {c['range'][1]:.4g}]:  centre {found:.3f}"
             + (f" +- {err:.3f}" if math.isfinite(err) else "") + " cm^-1")
        R = self.fit_result()
        if R is not None:
            w = self.width_of(R)
            if math.isfinite(w):
                t += f",  FWHM {w:.3f}"
            t += f",  R^2 {R.gof['R2']:.5f}"
        else:
            t += "   (no lineshape fitted: this is the highest point, so it is only as good as the pixel spacing)"
        return t + f"\nKnown {float(np.ravel(c['known'])[0]):.4g}, so every spectrum's axis moves by " \
                   f"{c['offset']:+.3f} cm^-1."

    # ---- what to do with it ----
    def use_offset(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        if self.cal is None:
            QMessageBox.warning(self, "Nothing to use", "Fit the line first.")
            return
        st = self.stage
        st.cal_offset.setValue(float(self.cal["offset"]))
        st.app.ctrl["useCal"].setChecked(True)
        st.cal_shape.setCurrentText(self.cal["shape"])
        st.known.setValue(float(np.ravel(self.cal["known"])[0]))
        st.s.say("Offset %+.3f cm^-1 from the standard; it is applied when the pipeline is run.",
                 self.cal["offset"])

    def save_to_project(self):
        """The parameters, the curve and the figure (saveToProject)."""
        from PySide6.QtWidgets import QMessageBox
        s = self.stage.s
        if self.cal is None:
            QMessageBox.warning(self, "Nothing to save", "Fit the line first.")
            return None
        if s.project is None:
            QMessageBox.warning(self, "No project", "There is no project yet. File > New project chooses "
                                "the folder everything is written to.")
            return None
        from ramansuite.project import safe_name, write_table
        folder = s.project.folder("corrected.calibration")
        base = safe_name(f"{self.cal['standard']} calibration")
        R = self.fit_result()
        # the numbers first: a figure whose numbers cannot be recovered is not evidence
        if R is not None:
            write_table(pd.DataFrame(R.param_table()), folder / f"{base} parameters.csv")
        si = self.standard()
        lo, hi = self.cal["range"]
        m = (si.x >= lo) & (si.x <= hi)
        D = pd.DataFrame({"x": si.x[m], "y": si.y[m]})
        if R is not None:
            D["fit"] = R.eval(si.x[m])
            D["residual"] = D["y"] - D["fit"]
        write_table(D, folder / f"{base} curve.csv")
        try:
            from pyqtgraph.exporters import ImageExporter
            ImageExporter(self.plot.getPlotItem()).export(str(folder / f"{base}.png"))
        except Exception as e:  # noqa: BLE001
            s.say("The calibration figure could not be written: %s", e)
        s.project.save_settings("corrected.calibration", dict(
            Standard=self.cal["standard"], Shape=self.cal["shape"], RangeLo=lo, RangeHi=hi,
            Known=float(np.ravel(self.cal["known"])[0]), Found=float(np.ravel(self.cal["found"])[0]),
            Offset=float(self.cal["offset"]), Saved=datetime.now().strftime("%Y-%m-%d %H:%M")))
        s.wrote(folder, "Calibration saved: %s, %s and the figure.", base + " parameters.csv",
                base + " curve.csv")
        return folder
