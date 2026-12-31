"""A first draft of the report, written from the analysis (draft.m).

    doc = draft(app, folder)

APP is whatever holds the session, the desktop app's state, or any object
with these attributes (missing ones count as empty):

    working, raw            SpectrumSet
    final_fits, fits        fit Series
    fit_result              a single fit Result
    tracks                  peaks.Tracks
    physics                 the physics fit Result
    physics_source          dict(term=, model=, quantity=)
    physics_axes            the matplotlib Axes of the physics plot
    project                 project.Project
    custom_vars             the user's own variables (list of dicts)
    version                 "0.1.1"
    peak_name(label)        the name given to a peak, or the label
    conditions_table()      DataFrame Field/Value of measurement conditions

The figures are drawn into FOLDER/figures by figures.studio. What only you
know (the sample, the instrument, the interpretation) is left as
[[highlighted gaps]].
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..util import mlab
from ..util import variables as V
from .document import Document


def _get(app, name, default=None):
    return getattr(app, name, default)


def _peak_name(app, t):
    f = _get(app, "peak_name")
    if callable(f):
        return str(f(t))
    return str(t)


def draft(app, folder, *, include=("spectra", "fit", "peaks", "physics", "figures", "tables"),
          style: str = "article", title: str = "", authors: str = "",
          affiliation: str = "") -> Document:
    fig_dir = Path(folder) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    inc = lambda w: w in include  # noqa: E731
    doc = Document(Style=style)
    doc.Authors, doc.Affiliation = authors, affiliation
    fstyle = _fig_style(style)
    custom = _get(app, "custom_vars", []) or []

    # ---- what there is ------------------------------------------------------
    S = _get(app, "working")
    if S is None or S.n_spectra == 0:
        S = _get(app, "raw")
    have_s = S is not None and S.n_spectra > 0
    var, unit, vals = "", "", np.zeros(0)
    if have_s:
        for v in ("Temperature", "Field", "EField", "Pressure", "Doping"):
            if v in S.vars and pd.api.types.is_numeric_dtype(S.meta[v]) \
                    and np.any(np.isfinite(S.meta[v].to_numpy(float))):
                var, vals = v, S.meta[v].to_numpy(float)
                break
        if var:
            d = V.find(var, custom)
            if d:
                unit = d["Unit"]
    var_word = V.label(var, custom).lower()
    var_word = re.sub(r"\s*\(.*\)$", "", var_word).strip()
    F = _get(app, "final_fits") or _get(app, "fits")
    R0 = _base_fit(app, F, S, var)
    K = _get(app, "tracks")
    have_k = K is not None and not K.data.empty
    P = _get(app, "physics")
    src = _get(app, "physics_source") or {}

    cond = _conditions_of(app)
    name = "the sample"
    proj = _get(app, "project")
    if proj is not None:
        name = str(proj.name)
    if cond["Sample"]:
        name = cond["Sample"]
    doc.Title = title
    if not doc.Title:
        doc.Title = "Raman spectroscopy of " + name
        if var:
            doc.Title += " as a function of " + var_word
    doc.Keywords = "Raman spectroscopy; phonons"
    if P is not None:
        doc.Keywords += "; anharmonicity"

    # ---- abstract --------------------------------------------------------------
    sample_word = cond["Sample"] or "[[the sample]]"
    ab = "Raman spectra of " + sample_word + " were measured"
    if have_s and vals.size and np.any(np.isfinite(vals)):
        ab += " at %d %ss between %s and %s %s" % (S.n_spectra, var_word, _num(np.nanmin(vals)),
                                                   _num(np.nanmax(vals)), unit)
    ab += "."
    if have_k:
        ab += " " + _peak_summary(app, K, True)
    if P is not None:
        nums = _physics_numbers(P)
        who = "the mode"
        if "term" in src:
            who = _peak_name(app, str(src["term"]))
        ab += (" The temperature dependence of " + _tex_name(who) + " follows anharmonic phonon "
               "decay" + (", with " + nums if nums else "") + ".")
    ab += " [[State the main conclusion in one sentence.]]"
    doc.Abstract = ab

    # ---- 1 Introduction ------------------------------------------------------------
    doc, _ = doc.add("heading", text="Introduction")
    doc, _ = doc.add("text", text="[[Introduce the material: its structure, what is known about "
                                  "it, and the question this Raman study answers.]]")

    # ---- 2 Experimental ------------------------------------------------------------
    doc, _ = doc.add("heading", text="Experimental details")
    t = _experimental_text(cond)
    if have_s:
        lo, hi = _span(S)
        t += " The spectra cover %s to %s cm⁻¹" % (_num(lo), _num(hi))
        if vals.size and np.any(np.isfinite(vals)):
            t += " and were taken at %d %ss from %s to %s %s" % (
                S.n_spectra, var_word, _num(np.nanmin(vals)), _num(np.nanmax(vals)), unit)
        t += "."
        steps = _corrections(S)
        if steps:
            t += "\n\nBefore fitting, " + _list_words(steps) + "."
    t += " The analysis was made with RamanSuite " + str(_get(app, "version", "2")) + "."
    doc, _ = doc.add("text", text=t)

    # ---- 3 Results -------------------------------------------------------------------
    doc, _ = doc.add("heading", text="Results and discussion")
    nf = 0
    if have_s and inc("spectra"):
        doc, _ = doc.add("heading", text="Raman spectra", level=2)
        nf += 1
        f = _draw_fig(_spectra_spec(S, var, unit, fstyle), fig_dir / "spectra.png", (8.6, 9.5))
        doc, _ = doc.add("text", text="Figure %d shows the spectra" % nf
                         + (", offset for clarity and labelled by " + var_word if var else "")
                         + ". [[Point out the modes, their symmetries, and what changes across "
                           "the series.]]")
        doc, _ = doc.add("figure", file="figures/" + f, width=1,
                         caption="Raman spectra" + (" at the " + var_word + "s indicated" if var else "")
                         + ", offset vertically.")

    if R0 is not None and inc("fit"):
        doc, _ = doc.add("heading", text="Line-shape analysis", level=2)
        words, eqs = _model_words(R0.model)
        t = "Each spectrum was fitted with " + words + " by weighted least squares."
        if F is not None:
            r2 = np.array([_gof_r2(F, k) for k in range(F.n_spectra)])
            r2 = r2[np.isfinite(r2)]
            if r2.size:
                t += " Every fit reaches $R^2 \\geq %.4f$." % np.min(r2)
        doc, _ = doc.add("text", text=t)
        for e in eqs:
            doc, _ = doc.add("equation", text=e)
        nf += 1
        sp = dict(kind="fit", layout="fit", data=R0, style=dict(fstyle),
                  termNames=[_peak_name(app, lbl) for lbl in R0.model.labels],
                  labels=dict(XLabel="Raman shift (cm^{-1})", YLabel="Intensity (arb. units)",
                              Legend="off", Interpreter="tex"))
        f = _draw_fig(sp, fig_dir / "fit.png", (8.6, 8))
        doc, _ = doc.add("figure", file="figures/" + f, width=1,
                         caption="Fit of the spectrum " + _tex_name(R0.name) + ": data (points), "
                         "fit (line) and components (dashed), with the residual underneath.")
        if inc("tables"):
            T = _peak_rows(app, R0)
            if T:
                doc, _ = doc.add("table", table=T, span=len(T[0]) > 3,
                                 caption="Line-shape parameters of " + _tex_name(R0.name)
                                 + ". Numbers in brackets are the standard errors in the last digits.")

    if have_k and inc("peaks") and K.var:
        doc, _ = doc.add("heading", text="Temperature dependence of the phonons", level=2)
        if K.var != "Temperature":
            doc.Blocks[-1]["Text"] = "Dependence of the phonons on " + var_word
        t = _peak_summary(app, K, False)
        nf1 = nf + 1
        nf += 2
        doc, _ = doc.add("text", text="Figures %d and %d follow the centre and the width of each "
                         "mode. " % (nf1, nf1 + 1) + t
                         + " [[Interpret: anharmonic decay, spin-phonon coupling, a structural change?]]")
        for q in ("Centre", "FWHM"):
            sp = _peak_spec(app, K, q, fstyle)
            f = _draw_fig(sp, fig_dir / f"peaks_{q.lower()}.png", (17.8, 5.5))
            what = "Linewidth (FWHM)" if q == "FWHM" else "Raman shift"
            doc, _ = doc.add("figure", file="figures/" + f, width=1, span=True,
                             caption=what + " of each mode against " + var_word + ". Error bars "
                             "are the standard errors of the fits.")

    if P is not None and inc("physics"):
        doc, _ = doc.add("heading", text="Anharmonic phonon decay", level=2)
        model = str(src.get("model", "klemens"))
        q = str(src.get("quantity", ""))
        width = q == "FWHM"
        doc, _ = doc.add("text", text="In the Klemens model [1] an optical phonon decays into two "
                         "acoustic phonons of opposite momenta"
                         + (", and in the extension of Balkanski et al. [2] also into three"
                            if model != "klemens" else "") + ". "
                         + ("Its width then grows as" if width else "Its frequency then follows"))
        for e in _klemens_eq(model, width):
            doc, _ = doc.add("equation", text=e)
        doc, _ = doc.add("text", text="with $n(\\omega) = 1/(e^{\\hbar\\omega/k_BT} - 1)$ the "
                         "Bose-Einstein occupation. The fit gives " + _physics_numbers(P)
                         + ", with $R^2 = " + "%.4f" % P.gof["R2"] + "$.")
        ax = _get(app, "physics_axes")
        if ax is not None and ax.get_lines():
            nf += 1
            sp = dict(kind="copy", layout="copy", data=ax, style=dict(fstyle),
                      labels=dict(XLabel=_tex_units(ax.get_xlabel()),
                                  YLabel=_tex_units(ax.get_ylabel()), Legend="best"))
            f = _draw_fig(sp, fig_dir / "physics.png", (8.6, 7))
            doc, _ = doc.add("figure", file="figures/" + f, width=1,
                             caption=("Linewidth" if width else "Raman shift") + " of "
                             + _tex_name(_peak_name(app, str(src.get("term", ""))))
                             + " against temperature, with the fit of the anharmonic model (line).")
        if inc("tables"):
            doc, _ = doc.add("table", table=_physics_rows(P),
                             caption="Parameters of the anharmonic fit, with standard errors.")

    # ---- figures saved by hand ---------------------------------------------------------
    if inc("figures") and proj is not None:
        from ..figures import saved
        T = saved(proj.folder("figures", create=False))
        if len(T):
            T = T.iloc[::-1]
            doc, _ = doc.add("heading", text="Further figures", level=2)
            for _, row in T.iterrows():
                img = Path(row["Image"])
                dst = re.sub(r"[^\w-]", "_", img.stem, flags=re.ASCII) + img.suffix.lower()
                shutil.copyfile(img, fig_dir / dst)
                cap = row["Caption"] or f"[[Caption for {row['Name']}.]]"
                try:
                    rel = str(img.relative_to(proj.root))
                except ValueError:
                    rel = str(img)
                doc, _ = doc.add("figure", file="figures/" + dst, width=1, caption=cap, source=rel)

    # ---- 4 Conclusions and references --------------------------------------------------
    doc, _ = doc.add("heading", text="Conclusions")
    doc, _ = doc.add("text", text="[[Summarise what was found and what it means.]]")
    refs = ("P. G. Klemens, Anharmonic decay of optical phonons, Phys. Rev. 148, 845 (1966).\n"
            "M. Balkanski, R. F. Wallis and E. Haro, Anharmonic effects in light scattering due to "
            "optical phonons in silicon, Phys. Rev. B 28, 1928 (1983).")
    doc, _ = doc.add("references", text=refs)
    return doc


# =============================================================================
#  The figures
# =============================================================================
def _fig_style(style):
    s = dict(Font="Arial", FontSize=9, LineWidth=1, AxesWidth=0.8, TickDir="in", MinorTicks=True,
             Box=True, MarkerSize=4)
    if style != "magazine":
        s["Font"] = "Times New Roman"
    return s


def _draw_fig(spec, file: Path, size_cm) -> str:
    from matplotlib.figure import Figure

    from ..figures import studio
    fig = Figure(figsize=(size_cm[0] / 2.54, size_cm[1] / 2.54), facecolor="w")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    studio(spec, fig)
    fig.savefig(file, dpi=300, facecolor="white", bbox_inches="tight")
    return file.name


def _spectra_spec(S, var, unit, style):
    n = S.n_spectra
    k = np.unique(np.round(np.linspace(1, n, min(n, 12))).astype(int)) - 1
    T = []
    for i in k:
        s = S.get(int(i))
        v, nm = math.nan, str(s.name)
        if var:
            v = float(S.meta[var].iloc[int(i)])
            nm = ("%g %s" % (v, unit)).strip()
        T.append(dict(x=s.x, y=s.y, name=nm, value=v))
    if var:
        o = mlab.sort_index(np.array([t["value"] for t in T]))
        T = [T[i] for i in o]
    st = dict(style, ColorMode="colormap", Colormap="turbo")
    return dict(kind="spectra", layout="stack", data=T, style=st,
                labels=dict(XLabel="Raman shift (cm^{-1})", YLabel="Intensity (arb. units)",
                            Colorbar=False, StackLabels=True, Interpreter="tex"))


def _peak_spec(app, K, q, style):
    P = []
    for t in K.terms:
        r = (K.data["Term"].astype(str).to_numpy() == t) & ~K.excluded
        x = K.data[K.var].to_numpy(float)[r]
        y = K.data[q].to_numpy(float)[r]
        e = K.data[q + "_err"].to_numpy(float)[r] if q + "_err" in K.data.columns \
            else np.full(y.shape, np.nan)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, e = x[ok], y[ok], e[ok]
        o = mlab.sort_index(x)
        P.append(dict(x=x[o], y=y[o], e=e[o], name=_peak_name(app, t)))
    yl = "FWHM (cm^{-1})" if q == "FWHM" else "Raman shift (cm^{-1})"
    return dict(kind="peaks", layout="subplots", data=P, style=dict(style, Marker="o", ColorMode="order"),
                labels=dict(XLabel=V.label(K.var, _get(app, "custom_vars", []) or []), YLabel=yl,
                            Cols=min(len(P), 4), Interpreter="tex"))


# =============================================================================
#  The words
# =============================================================================
def _base_fit(app, F, S, var):
    """The fit at the lowest value of the series variable."""
    R = None
    if F is not None:
        ok = np.flatnonzero(np.asarray(F.ok, bool))
        if ok.size:
            k = int(ok[0])
            if var and S is not None and len(S.meta.get(var, [])) >= ok.max() + 1:
                v = S.meta[var].to_numpy(float)[ok]
                k = int(ok[mlab.vmin(v)[1]])
            R = F.get(k)
    if R is None:
        R = _get(app, "fit_result")
    return R


def _gof_r2(F, k):
    if not F.ok[k]:
        return math.nan
    try:
        return float(F.get(k).gof["R2"])
    except Exception:  # noqa: BLE001
        return math.nan


def _model_words(M):
    names = [t.comp.name.lower() for t in M.terms]
    kinds = [t.comp.kind for t in M.terms]
    pk = [n for n, k in zip(names, kinds) if k == "peak"]
    bg = [n for n, k in zip(names, kinds) if k != "peak"]
    parts = []
    for u in dict.fromkeys(pk):
        n = pk.count(u)
        parts.append(_count_word(n) + " " + _shape_name(u) + (" peaks" if n > 1 else " peak"))
    words = _list_words(parts)
    if bg:
        words += " on a " + _list_words([_shape_name(u) for u in dict.fromkeys(bg)]) + " background"
    eqs = [e for e in (_shape_eq(u) for u in dict.fromkeys(pk)) if e]
    return words, eqs


def _shape_name(n):
    return {"lorentzian": "Lorentzian", "gaussian": "Gaussian", "pseudovoigt": "pseudo-Voigt",
            "pvoigt": "pseudo-Voigt", "voigt": "Voigt", "fano": "Fano", "constant": "constant",
            "linear": "linear"}.get(n, n)


def _shape_eq(n):
    if n == "lorentzian":
        return "I_L(\\omega) = \\frac{H}{1 + 4(\\omega - \\omega_0)^2/\\Gamma^2}"
    if n == "gaussian":
        return ("I_G(\\omega) = H \\exp\\!\\left[-4\\ln 2\\,\\frac{(\\omega - \\omega_0)^2}"
                "{\\Gamma^2}\\right]")
    if n in ("pseudovoigt", "pvoigt"):
        return "I(\\omega) = \\eta\\, I_L(\\omega) + (1 - \\eta)\\, I_G(\\omega)"
    if n == "fano":
        return ("I_F(\\omega) = A\\,\\frac{(q + \\varepsilon)^2}{1 + \\varepsilon^2}, \\quad "
                "\\varepsilon = \\frac{2(\\omega - \\omega_0)}{\\Gamma}")
    if n == "voigt":
        return "I_V(\\omega) = A \\int G(\\omega')\\, L(\\omega - \\omega_0 - \\omega')\\, d\\omega'"
    return ""


def _klemens_eq(model, width):
    q, s, c, d = "\\omega(T) = \\omega_0", "-", "C", "D"
    if width:
        q, s, c, d = "\\Gamma(T) = \\Gamma_0", "+", "A", "B"
    three = c + "\\left[1 + 2n\\!\\left(\\tfrac{\\omega_0}{2}\\right)\\right]"
    four = d + ("\\left[1 + 3n\\!\\left(\\tfrac{\\omega_0}{3}\\right) + "
                "3n^2\\!\\left(\\tfrac{\\omega_0}{3}\\right)\\right]")
    if model == "klemens":
        return [f"{q} {s} {three}"]
    return [f"{q} {s} {three} {s} {four}"]


def _physics_numbers(P):
    bits = []
    for r in P.param_table():
        if r["Status"] == "fixed":
            continue
        bits.append("$" + _symbol_of(r["Parameter"]) + " = " + _val_err(r["Value"], r["StdErr"]) + "$")
    return _list_words(bits)


def _physics_rows(P):
    C = [["Parameter", "Value"]]
    for r in P.param_table():
        v = _val_err(r["Value"], r["StdErr"])
        if r["Status"] == "fixed":
            v += " (fixed)"
        C.append(["$" + _symbol_of(r["Parameter"]) + "$", "$" + v + "$"])
    return C


def _symbol_of(p):
    m = {"w0": "\\omega_0", "A": "A", "B": "B", "G0": "\\Gamma_0", "C": "C", "D": "D"}
    return m.get(str(p), "\\mathrm{" + str(p).replace("_", "\\_") + "}")


def _peak_rows(app, R):
    try:
        T = R.peak_table()
    except Exception:  # noqa: BLE001
        return []
    if not T:
        return []
    C = [["Mode", "$\\omega_0$ (cm⁻¹)", "$\\Gamma$ (cm⁻¹)", "Height", "Area"]]
    for r in T:
        row = [_peak_name(app, r["Term"])]
        for q in ("Centre", "FWHM", "Height", "Area"):
            row.append("$" + _val_err(r.get(q, math.nan), r.get(q + "_err", math.nan)) + "$")
        C.append(row)
    return C


def _peak_summary(app, K, short):
    v = K.var
    if not v:
        return ""
    d = V.find(v, _get(app, "custom_vars", []) or [])
    u = d["Unit"] if d else ""
    bits = []
    terms = K.data["Term"].astype(str).to_numpy()
    xall = K.data[v].to_numpy(float)
    for t in K.terms:
        r = np.flatnonzero((terms == t) & ~K.excluded)
        x = xall[r]
        ok = np.isfinite(x)
        if np.count_nonzero(ok) < 2:
            continue
        r, x = r[ok], x[ok]
        i1, i2 = mlab.vmin(x)[1], mlab.vmax(x)[1]
        c1, c2 = K.data["Centre"].iloc[r[i1]], K.data["Centre"].iloc[r[i2]]
        b = "the mode at " + _num(c1) + " cm⁻¹ (" + _peak_name(app, t) + ")"
        if c2 < c1:
            b += " softens by " + _num(c1 - c2) + " cm⁻¹"
        else:
            b += " hardens by " + _num(c2 - c1) + " cm⁻¹"
        if "FWHM" in K.data.columns and not short:
            w1, w2 = K.data["FWHM"].iloc[r[i1]], K.data["FWHM"].iloc[r[i2]]
            b += " and its width goes from " + _num(w1) + " to " + _num(w2) + " cm⁻¹"
        bits.append(b)
        if short and len(bits) >= 2:
            break
    if not bits:
        return ""
    x = xall[np.isfinite(xall)]
    return "From " + _num(np.min(x)) + " to " + _num(np.max(x)) + " " + u + ", " + _list_words(bits) + "."


_SAY = [("darkSubtract", "the detector dark counts were subtracted"),
        ("calibrateAxis", "the Raman shift was calibrated against the Si line at 520.7 cm⁻¹"),
        ("applyResponse", "the spectra were divided by the instrument response measured with a "
                          "white-light source"),
        ("instrumentResponse", "the spectra were divided by the instrument response measured with "
                               "a white-light source"),
        ("boseCorrect", "the Bose-Einstein factor was divided out, giving the Raman "
                        "susceptibility $\\chi''(\\omega)$"),
        ("normalize", "each spectrum was normalised")]


def _corrections(S):
    if not S.history:
        return []
    ops = [h.get("op") for h in S.history]
    steps = []
    for op, say in _SAY:
        if op in ops and say not in steps:
            steps.append(say)
    return steps


def _span(S):
    if S.is_shared:
        return float(np.nanmin(S.x)), float(np.nanmax(S.x))
    s = S.get(0)
    return float(np.nanmin(s.x)), float(np.nanmax(s.x))


def _val_err(v, e) -> str:
    """350.12(3): the standard error in the last digits."""
    v, e = float(v), float(e)
    if not math.isfinite(v):
        return "n/a"
    if not math.isfinite(e) or e <= 0:
        return _num(v)
    d = max(0, -math.floor(math.log10(e)) + 1)
    d = min(d, 6)
    ee = int(mlab.mround(e * 10 ** d))
    if ee >= 100:
        d = max(d - 1, 0)
        ee = int(mlab.mround(e * 10 ** d))
    if d == 0:
        return "%.0f(%d)" % (v, ee)
    return "%.*f(%d)" % (d, v, ee)


def _num(v) -> str:
    v = float(v)
    s = "%.1f" % v if abs(v) >= 10 else "%.2f" % v
    return re.sub(r"\.0$", "", s)


def _tex_name(n) -> str:
    return str(n).replace("_", "\\_")


def _count_word(n) -> str:
    w = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    return w[n - 1] if n <= len(w) else str(n)


def _list_words(b) -> str:
    b = [str(x) for x in b]
    if not b:
        return ""
    if len(b) == 1:
        return b[0]
    if len(b) == 2:
        return b[0] + " and " + b[1]
    return ", ".join(b[:-1]) + " and " + b[-1]


def _tex_units(s) -> str:
    s = " ".join(s) if isinstance(s, (list, tuple)) else str(s)
    return s.replace("⁻¹", "^{-1}").replace("⁻²", "^{-2}").replace("²", "^{2}")


# =============================================================================
#  The measurement conditions
# =============================================================================
_KEYS = [("Sample", "Sample"), ("Instrument", "Instrument"), ("Laser wavelength (nm)", "Laser"),
         ("Laser power (mW)", "Power"), ("Grating (lines/mm)", "Grating"), ("Objective", "Objective"),
         ("Acquisition time (s)", "Time"), ("Accumulations", "Accumulations"),
         ("Cryostat / sample environment", "Cryostat"), ("Polarization", "Polarization"),
         ("Geometry", "Geometry"), ("Filter", "Filter"), ("Slit / pinhole (um)", "Slit"),
         ("Detector temperature (C)", "Detector")]


def _conditions_of(app) -> dict:
    T = None
    f = _get(app, "conditions_table")
    if callable(f):
        T = f()
    c = {}
    for key, fld in _KEYS:
        v = ""
        if T is not None and not T.empty:
            hit = T.index[T["Field"].astype(str) == key]
            if len(hit):
                v = str(T.loc[hit[0], "Value"]).strip()
        if v.lower() in ("none", "n/a", "na", "-", "nan"):
            v = ""
        c[fld] = v
    return c


def _experimental_text(c) -> str:
    gap = lambda v, what: v if v else "[[" + what + "]]"  # noqa: E731
    t = ("Raman spectra were recorded on " + gap(c["Instrument"], "spectrometer") + " with "
         + gap(c["Laser"], "wavelength") + " nm excitation at " + gap(c["Power"], "power")
         + " mW, a " + gap(c["Grating"], "grating") + " lines/mm grating and a "
         + gap(c["Objective"], "objective") + " objective")
    if c["Slit"]:
        t += ", with a " + c["Slit"] + " $\\mu$m slit"
    t += (". Each spectrum is " + gap(c["Accumulations"], "number of") + " accumulation"
          + ("" if c["Accumulations"] == "1" else "s") + " of " + gap(c["Time"], "time") + " s")
    if c["Detector"]:
        t += ", on a detector cooled to " + c["Detector"] + " $^\\circ$C"
    t += "."
    if c["Cryostat"]:
        t += " The sample was held in " + c["Cryostat"] + "."
    extra = []
    if c["Geometry"]:
        extra.append("in " + c["Geometry"] + " geometry")
    if c["Polarization"]:
        extra.append("with " + c["Polarization"] + " polarisation")
    if c["Filter"]:
        extra.append("through " + c["Filter"])
    if extra:
        t += " Spectra were collected " + _list_words(extra) + "."
    return t
