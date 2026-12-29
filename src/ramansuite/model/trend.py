"""Components for curves *derived* from fits, not for spectra.

Port of ``trendComponents.m``. In every one of these the abscissa is
TEMPERATURE IN KELVIN, not wavenumber.

Anharmonic decay
  klemensShift     w(T) = w0 - C[1 + 2/(e^u - 1)],            u = hc*w0/2kT
  klemensWidth     G(T) = G0 + A[1 + 2/(e^u - 1)]
  balkanskiShift   adds the four-phonon term, u -> hc*w0/3kT
  balkanskiWidth   likewise for the linewidth

Critical behaviour
  landauOP         I(T) = A(Tc - T)^(2b) + C  below Tc, C above
  powerLawOP       M(T) = M0(1 - T/Tc)^b + C  below Tc, C above

Plain trends
  linearT, constantT, powerLawT, expDecayT

CONSTANTS. hc/k_B = 1.4387768775 cm.K (CODATA 2018). The three-phonon
occupation factor is written with w0, the *bare* frequency being fitted,
inside the exponent, which is what makes klemensShift mildly self-consistent
and is what the original scripts did.
"""

from __future__ import annotations

import numpy as np

from ..util import mlab
from ..util.mlab import EPS, HC_OVER_KB, fmax, fmin, mround, vmax, vmin
from .component import Component
from .component import params as P


def trend_components() -> list[Component]:
    C: list[Component] = []
    mk = Component

    # =====================================================================
    #  Anharmonic phonon decay
    # =====================================================================
    C.append(mk(
        name="klemensShift", kind="trend",
        fcn=lambda p, T: p[0] - p[1] * nB3(p[0], T),
        params=P(["w0", "C"], [200, 1], [0, 0], [np.inf, 100],
                 unit=["cm^-1", "cm^-1"],
                 description=["Bare (T=0) frequency", "Three-phonon coupling"]),
        guess=lambda T, y: [max_at(T, y, "min"), fmax(0.5, (vmax(y)[0] - vmin(y)[0]) / 2)],
        description="Klemens three-phonon decay of the frequency: one optical "
                    "phonon into two acoustic phonons of half its energy"))

    C.append(mk(
        name="klemensWidth", kind="trend",
        fcn=lambda p, T: p[0] + p[1] * nB3(p[2], T),
        params=P(["G0", "A", "w0"], [1, 1, 200], [0, 0, 1], [np.inf, 100, np.inf],
                 unit=["cm^-1", "cm^-1", "cm^-1"],
                 fixed=[False, False, True],
                 description=["Residual (T=0) linewidth", "Three-phonon coupling",
                              "Bare frequency; fix it to the value from the shift fit"]),
        guess=lambda T, y: [fmax(vmin(y)[0], 0), fmax(0.5, (vmax(y)[0] - vmin(y)[0]) / 2), 200],
        description="Klemens three-phonon broadening. w0 ships FIXED: fitting it "
                    "against a linewidth alone is not identifiable; take it from "
                    "the frequency fit or from the measured low-T centre"))

    C.append(mk(
        name="balkanskiShift", kind="trend",
        fcn=lambda p, T: p[0] - p[1] * nB3(p[0], T) - p[2] * nB4(p[0], T),
        params=P(["w0", "C", "D"], [200, 1, 0.1], [0, 0, 0], [np.inf, 100, 100],
                 unit=["cm^-1", "cm^-1", "cm^-1"],
                 description=["Bare (T=0) frequency", "Three-phonon coupling",
                              "Four-phonon coupling"]),
        guess=lambda T, y: [max_at(T, y, "min"), fmax(0.5, (vmax(y)[0] - vmin(y)[0]) / 2), 0.05],
        description="Balkanski: Klemens plus the four-phonon channel. Worth the "
                    "extra parameter only when the data curve upward at high T"))

    C.append(mk(
        name="balkanskiWidth", kind="trend",
        fcn=lambda p, T: p[0] + p[1] * nB3(p[3], T) + p[2] * nB4(p[3], T),
        params=P(["G0", "A", "B", "w0"], [1, 1, 0.1, 200], [0, 0, 0, 1],
                 [np.inf, 100, 100, np.inf],
                 unit=["cm^-1", "cm^-1", "cm^-1", "cm^-1"],
                 fixed=[False, False, False, True],
                 description=["Residual linewidth", "Three-phonon coupling",
                              "Four-phonon coupling", "Bare frequency; fix it"]),
        guess=lambda T, y: [fmax(vmin(y)[0], 0), fmax(0.5, (vmax(y)[0] - vmin(y)[0]) / 2),
                            0.05, 200],
        description="Balkanski four-phonon broadening, w0 fixed as above"))

    # =====================================================================
    #  Critical behaviour
    # =====================================================================
    C.append(mk(
        name="landauOP", kind="trend",
        fcn=lambda p, T: p[3] + p[0] * mlab.power(fmax(p[1] - T, 0), 2 * p[2]),
        params=P(["A", "Tc", "beta", "C"], [1, 150, 0.25, 0],
                 [0, 1, 0.05, -np.inf], [np.inf, 1e4, 1, np.inf],
                 unit=["a.u.", "K", "", "a.u."],
                 description=["Amplitude", "Critical temperature",
                              "Critical exponent", "Background above Tc"]),
        guess=lambda T, y: landau_guess(T, y),
        description="Order parameter squared: I(T) = A(Tc-T)^2b + C below Tc, "
                    "C above. The form for an intensity or area that follows M^2"))

    C.append(mk(
        name="powerLawOP", kind="trend",
        fcn=lambda p, T: p[3] + p[0] * mlab.power(fmax(1 - T / p[1], 0), p[2]),
        params=P(["M0", "Tc", "beta", "C"], [1, 150, 0.35, 0],
                 [0, 1, 0.05, -np.inf], [np.inf, 1e4, 1, np.inf],
                 unit=["a.u.", "K", "", "a.u."],
                 description=["Amplitude at T=0", "Critical temperature",
                              "Critical exponent", "Background above Tc"]),
        guess=lambda T, y: power_law_guess(T, y),
        description="Order parameter itself: M(T) = M0(1-T/Tc)^b + C. Use this "
                    "for a quantity linear in the order parameter (a splitting, a "
                    "frequency shift); use landauOP for one quadratic in it"))

    # =====================================================================
    #  Plain trends, for baselines and sanity checks
    # =====================================================================
    C.append(mk(
        name="constantT", kind="trend",
        fcn=lambda p, T: p[0] * np.ones(np.shape(T)),
        params=P("c0", 0, -np.inf, np.inf, description="Level"),
        guess=lambda T, y: mlab.mean(y),
        description="A constant, for testing whether a trend is a trend at all"))

    C.append(mk(
        name="linearT", kind="trend",
        fcn=lambda p, T: p[0] + p[1] * T,
        params=P(["a0", "a1"], [0, 0], [-np.inf, -np.inf], [np.inf, np.inf],
                 unit=["a.u.", "per K"], description=["Intercept", "Slope"]),
        guess=lambda T, y: lin_guess_T(T, y),
        description="Straight line in temperature"))

    C.append(mk(
        name="powerLawT", kind="trend",
        fcn=lambda p, x: p[0] * mlab.power(np.abs(x), p[1]) + p[2],
        params=P(["A", "n", "c0"], [1, 1, 0], [-np.inf, -10, -np.inf], [np.inf, 10, np.inf],
                 description=["Amplitude", "Exponent", "Offset"]),
        guess=lambda x, y: pow_guess(x, y),
        description="Power law, y = A*x^n + c0: a spectral weight or width "
                    "against temperature (or any variable)"))

    C.append(mk(
        name="expDecayT", kind="trend",
        fcn=lambda p, T: p[2] + p[0] * np.exp(-T / p[1]),
        params=P(["A", "T0", "c0"], [1, 100, 0], [0, 1, -np.inf], [np.inf, 1e5, np.inf],
                 unit=["a.u.", "K", "a.u."],
                 description=["Amplitude", "Decay temperature", "Offset"]),
        description="Exponential decay in temperature"))
    return C


# =====================================================================
#  Occupation factors
# =====================================================================
def nB3(w0, T):
    """1 + 2n(w0/2): the three-phonon (Klemens) factor."""
    u = HC_OVER_KB * w0 / (2 * fmax(T, EPS))
    return 1 + 2 / (np.exp(fmin(u, 700)) - 1)


def nB4(w0, T):
    """1 + 3n + 3n^2 at w0/3: the four-phonon (Balkanski) factor."""
    u = HC_OVER_KB * w0 / (3 * fmax(T, EPS))
    e = np.exp(fmin(u, 700)) - 1
    return 1 + 3 / e + 3 / e ** 2


# =====================================================================
#  Seeds
# =====================================================================
def max_at(T, y, which):
    k = vmin(T)[1] if which == "min" else vmax(T)[1]
    return y[k]


def landau_guess(T, y):
    """Above-Tc level from the hottest quarter; Tc where the curve leaves it."""
    T = mlab.column(T)
    y = mlab.column(y)
    k = np.argsort(T, kind="stable")
    Ts = T[k]
    ys = y[k]
    n = Ts.size
    tail = ys[int(max(1, mround(0.75 * n))) - 1:n]
    C = mlab.median(tail)
    spread = mlab.std(tail)
    if not np.isfinite(spread) or spread == 0:
        spread = 0.05 * vmax(np.abs(ys) + EPS)[0]
    hits = np.flatnonzero(np.abs(ys - C) > 3 * spread)
    if hits.size == 0 or hits[-1] + 1 >= n:
        Tc = mlab.mean([Ts[0], Ts[-1]])
    else:
        Tc = Ts[hits[-1] + 1]
    A = fmax((vmax(ys)[0] - C) / mlab.power(fmax(Tc - vmin(Ts)[0], 1), 2 * 0.25), EPS)
    return [A, Tc, 0.25, C]


def power_law_guess(T, y):
    q = landau_guess(T, y)
    return [fmax(vmax(y)[0] - q[3], EPS), q[1], 0.35, q[3]]


def lin_guess_T(T, y):
    T = mlab.column(T)
    y = mlab.column(y)
    k = np.argsort(T, kind="stable")
    Ts = T[k]
    ys = y[k]
    a1 = (ys[-1] - ys[0]) / fmax(EPS, Ts[-1] - Ts[0])
    return [ys[0] - a1 * Ts[0], a1]


def pow_guess(x, y):
    """A straight line on log-log axes: a start the fit can refine."""
    x = mlab.column(x)
    y = mlab.column(y)
    k = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(k) < 2:
        return [1, 1, 0]
    c = mlab.polyfit(np.log(x[k]), np.log(y[k]), 1)
    return [np.exp(c[1]), c[0], 0]
