"""The components shipped with the app (port of ``builtinComponents.m``).

Peaks       gaussian lorentzian voigt pseudoVoigt fano dho breitWigner
Backgrounds constant linear quadratic cubic qepDrude mfl memoryFunction expTail powerLaw
            constPower boseTail sloppyGauss
Continua    logisticPlateau sigmoidEdge stretchedExp gaussianHump

Parameter conventions used throughout:
    xc   centre            (cm^-1)
    A    area or amplitude (see each Description)
    w    FWHM              (cm^-1)

Every formula is the MATLAB one with p(k) written p[k-1]. MATLAB's two-argument
max/min and its powers of negative numbers go through ``ramansuite.util.mlab``
so NaN and complex cases behave as they do in MATLAB.
"""

from __future__ import annotations

import math

import numpy as np

from ..util import mlab
from ..util.fadf import fadf
from ..util.mlab import EPS, argmax, fmax, mrange, vmax, vmin
from .component import Component
from .component import params as P

HC_K = 1.4387768775039337        # hc / kB in cm K: hbar w / kB T = HC_K x / T, x in cm^-1
KB_CM = 1 / HC_K                 # kB in cm^-1 per kelvin (0.695)


def _memory_function(p, x):
    """A x G / (x^2 (1 + lambda)^2 + G^2), G = Gimp + C (x^2 + (beta kB T)^2)^(alpha / 2)."""
    A, gimp, c, beta, alpha, lam, T = p[:7]
    G = gimp + c * (x ** 2 + (beta * KB_CM * T) ** 2) ** (alpha / 2)
    return A * x * G / (x ** 2 * (1 + lam) ** 2 + G ** 2)


LN2 = math.log(2)
SQRT2 = math.sqrt(2)
SQRT_2PI = math.sqrt(2 * math.pi)


def builtin_components() -> list[Component]:
    C: list[Component] = []
    mk = Component

    # =====================================================================
    #  PEAKS
    # =====================================================================
    C.append(mk(
        name="gaussian", kind="peak",
        fcn=lambda p, x: p[1] * np.exp(-4 * LN2 * ((x - p[0]) / p[2]) ** 2),
        params=P(["xc", "A", "w"], [200, 100, 10], [0, 0, 0.1], [np.inf, np.inf, 500],
                 unit=["cm^-1", "a.u.", "cm^-1"],
                 description=["Centre", "Peak height", "FWHM"]),
        guess=lambda x, y: [x[argmax(y)], vmax(y)[0] - vmin(y)[0], fwhm_guess(x, y)],
        jac=lambda p, x: gauss_jac(p, x),
        description="Gaussian, height-parameterised"))

    C.append(mk(
        name="lorentzian", kind="peak",
        fcn=lambda p, x: p[1] / (1 + 4 * ((x - p[0]) / p[2]) ** 2),
        params=P(["xc", "A", "w"], [200, 100, 10], [0, 0, 0.1], [np.inf, np.inf, 500],
                 unit=["cm^-1", "a.u.", "cm^-1"],
                 description=["Centre", "Peak height", "FWHM"]),
        guess=lambda x, y: [x[argmax(y)], vmax(y)[0] - vmin(y)[0], fwhm_guess(x, y)],
        jac=lambda p, x: lorentz_jac(p, x),
        description="Lorentzian, height-parameterised. The default phonon lineshape"))

    C.append(mk(
        name="voigt", kind="peak",
        fcn=lambda p, x: voigt_area(p, x),
        params=P(["xc", "A", "wG", "wL"], [200, 100, 5, 5], [0, 0, 0.01, 0.01],
                 [np.inf, np.inf, 500, 500],
                 unit=["cm^-1", "a.u.", "cm^-1", "cm^-1"],
                 description=["Centre", "Integrated area", "Gaussian FWHM", "Lorentzian FWHM"]),
        guess=lambda x, y: voigt_guess(x, y),
        jac=lambda p, x: voigt_jac(p, x),
        description="Voigt via the Faddeeva function: Gaussian instrument "
                    "resolution convolved with a Lorentzian intrinsic width"))

    C.append(mk(
        name="pseudoVoigt", kind="peak",
        fcn=lambda p, x: p[1] * (p[3] / (1 + 4 * ((x - p[0]) / p[2]) ** 2)
                                 + (1 - p[3]) * np.exp(-4 * LN2 * ((x - p[0]) / p[2]) ** 2)),
        params=P(["xc", "A", "w", "eta"], [200, 100, 10, 0.5], [0, 0, 0.1, 0],
                 [np.inf, np.inf, 500, 1],
                 unit=["cm^-1", "a.u.", "cm^-1", ""],
                 description=["Centre", "Peak height", "FWHM", "Lorentzian fraction 0-1"]),
        guess=lambda x, y: [x[argmax(y)], vmax(y)[0] - vmin(y)[0], fwhm_guess(x, y), 0.5],
        jac=lambda p, x: pseudo_voigt_jac(p, x),
        description="Pseudo-Voigt: linear blend of Lorentzian and Gaussian. "
                    "Cheaper than a true Voigt and usually indistinguishable"))

    C.append(mk(
        name="fano", kind="peak",
        fcn=lambda p, x: p[1] * (p[3] + 2 * (x - p[0]) / p[2]) ** 2
        / (p[3] ** 2 * (1 + (2 * (x - p[0]) / p[2]) ** 2)),
        params=P(["xc", "A", "w", "q"], [200, 100, 10, 5], [0, 0, 0.1, -1e3],
                 [np.inf, np.inf, 500, 1e3],
                 unit=["cm^-1", "a.u.", "cm^-1", ""],
                 description=["Centre", "Amplitude", "FWHM",
                              "Asymmetry (|q|->Inf gives Lorentzian)"]),
        description="Fano lineshape: a discrete phonon interfering with a "
                    "continuum. Normalised so A is the height as |q|->Inf"))

    C.append(mk(
        name="dho", kind="peak",
        fcn=lambda p, x: p[1] * p[2] * p[0] ** 2 * x
        / ((x ** 2 - p[0] ** 2) ** 2 + (p[2] * x) ** 2),
        params=P(["w0", "A", "Gamma"], [200, 1e4, 10], [0, 0, 0.01], [np.inf, np.inf, 1e3],
                 unit=["cm^-1", "a.u.", "cm^-1"],
                 description=["Bare frequency", "Strength", "Damping"]),
        description="Damped harmonic oscillator. The physically correct form for "
                    "an overdamped or strongly damped mode, where a Lorentzian fails"))

    C.append(mk(
        name="breitWigner", kind="peak",
        fcn=lambda p, x: p[1] * (1 + (x - p[0]) / (p[3] * p[2] / 2)) ** 2
        / (1 + ((x - p[0]) / (p[2] / 2)) ** 2),
        params=P(["xc", "A", "w", "q"], [200, 100, 10, 5], [0, 0, 0.1, -1e3],
                 [np.inf, np.inf, 500, 1e3],
                 unit=["cm^-1", "a.u.", "cm^-1", ""],
                 description=["Centre", "Amplitude", "FWHM", "Asymmetry"]),
        description="Breit-Wigner-Fano in the convention common in carbon Raman"))

    # =====================================================================
    #  BACKGROUNDS
    # =====================================================================
    C.append(mk(
        name="constant", kind="background",
        fcn=lambda p, x: p[0] * np.ones(np.shape(x)),
        params=P("c0", 0, -np.inf, np.inf, unit="a.u.", description="Offset"),
        guess=lambda x, y: vmin(y)[0],
        jac=lambda p, x: np.ones((np.size(x), 1)),
        description="Flat offset"))

    C.append(mk(
        name="linear", kind="background",
        fcn=lambda p, x: p[0] + p[1] * x,
        params=P(["a0", "a1"], [0, 0], [-np.inf, -np.inf], [np.inf, np.inf],
                 description=["Intercept", "Slope"]),
        guess=lambda x, y: lin_guess(x, y),
        jac=lambda p, x: np.column_stack([np.ones(np.size(x)), mlab.column(x)]),
        description="Straight line"))

    C.append(mk(
        name="quadratic", kind="background",
        fcn=lambda p, x: p[0] + p[1] * x + p[2] * x ** 2,
        params=P(["a0", "a1", "a2"], [0, 0, 0], [-np.inf] * 3, [np.inf] * 3,
                 description=["Constant", "Linear", "Quadratic"]),
        guess=lambda x, y: poly_guess(x, y, 2),
        jac=lambda p, x: np.column_stack([np.ones(np.size(x)), mlab.column(x),
                                          mlab.column(x) ** 2]),
        description="Quadratic polynomial"))

    C.append(mk(
        name="cubic", kind="background",
        fcn=lambda p, x: p[0] + p[1] * x + p[2] * x ** 2 + p[3] * x ** 3,
        params=P(["a0", "a1", "a2", "a3"], [0, 0, 0, 0], [-np.inf] * 4, [np.inf] * 4),
        guess=lambda x, y: poly_guess(x, y, 3),
        jac=lambda p, x: np.column_stack([np.ones(np.size(x)), mlab.column(x),
                                          mlab.column(x) ** 2, mlab.column(x) ** 3]),
        description="Cubic polynomial"))

    C.append(mk(
        name="qepDrude", kind="background",
        fcn=lambda p, x: (p[0] * p[1] * x) / (x ** 2 + p[1] ** 2),
        params=P(["A", "Gamma"], [200, 250], [0, 1], [1e5, 5e3],
                 unit=["a.u.", "cm^-1"],
                 description=["Strength", "Relaxation rate"]),
        description="Quasi-elastic peak / Drude relaxational background. "
                    "Peaks at x = Gamma and decays as 1/x"))

    # Marginal Fermi liquid (Varma): chi''(w, T) = A tanh(hbar w / 2 kB T), linear in w
    # below kB T and flat above, odd in w. With x in cm^-1, hbar w / kB = HC_K * x kelvin.
    C.append(mk(
        name="mfl", kind="background",
        fcn=lambda p, x: p[0] * np.tanh(HC_K * x / (2 * p[1])),
        params=P(["A", "T"], [200, 300], [0, 1], [1e5, 2000],
                 unit=["a.u.", "K"],
                 description=["Strength", "Temperature (the spectrum's: fix it)"]),
        description="Marginal Fermi liquid electronic continuum, A tanh(hbar w / 2 kB T)"))

    # Generalized memory function: chi''(x, T) = A x G / (x^2 (1 + lambda)^2 + G^2),
    # G(x, T) = Gimp + C (x^2 + (beta kB T)^2)^(alpha / 2). alpha = 2: Fermi liquid;
    # alpha = 1: marginal Fermi liquid; lambda (taken constant) the mass renormalisation.
    C.append(mk(
        name="memoryFunction", kind="background",
        fcn=lambda p, x: _memory_function(p, x),
        params=P(["A", "Gimp", "Calpha", "beta", "alpha", "lambda", "T"],
                 [500, 20, 0.5, 1, 1, 0, 300],
                 [0, 0, 0, 0, 0.2, 0, 1],
                 [1e6, 5e3, 1e3, 50, 3, 20, 2000],
                 unit=["a.u.", "cm^-1", "cm^(1-alpha)", "", "", "", "K"],
                 description=["Spectral amplitude", "Impurity scattering", "Interaction scattering coefficient",
                              "Relative thermal contribution", "Scattering exponent",
                              "Mass renormalisation", "Temperature (the spectrum's: fix it)"]),
        description="Generalized memory function: FL (alpha = 2) to MFL (alpha = 1) electronic continuum"))

    C.append(mk(
        name="expTail", kind="background",
        fcn=lambda p, x: p[0] * np.exp(-x / p[1]) + p[2],
        params=P(["A", "tau", "c0"], [500, 150, 0], [0, 1, -np.inf], [1e6, 1e4, np.inf],
                 unit=["a.u.", "cm^-1", "a.u."],
                 description=["Amplitude", "Decay constant", "Offset"]),
        description="Exponential tail on a pedestal, for stray light near the notch"))

    C.append(mk(
        name="powerLaw", kind="background",
        fcn=lambda p, x: p[0] * mlab.power(x + p[1], -p[2]) + p[3],
        params=P(["A", "x0", "alpha", "c0"], [1e3, 10, 0.7, 0], [0, 0.01, 0, -np.inf],
                 [1e8, 1e3, 5, np.inf],
                 description=["Amplitude", "Softening offset", "Exponent", "Offset"]),
        description="Power-law decay, regularised at x=0 by x0"))

    C.append(mk(
        name="constPower", kind="background",
        fcn=lambda p, x: p[0] + p[1] * mlab.power(x, p[2]),
        params=P(["c0", "A", "n"], [0, 1, 0.5], [-np.inf, 0, -3], [np.inf, 1e6, 3],
                 description=["Offset", "Amplitude", "Exponent"]),
        description="Constant plus a free-exponent power law"))

    C.append(mk(
        name="boseTail", kind="background",
        fcn=lambda p, x: p[0] * x / (1 - np.exp(-x / p[1])),
        params=P(["A", "xT"], [1, 80], [0, 1], [1e6, 1e4],
                 unit=["a.u.", "cm^-1"],
                 description=["Amplitude", "Thermal scale kT/hc"]),
        description="Bose-Einstein weighted continuum, for spectra that were "
                    "not thermal-factor corrected"))

    C.append(mk(
        name="sloppyGauss", kind="background",
        fcn=lambda p, x: p[0] * np.exp(-4 * LN2 * ((x - p[1]) / p[2]) ** 2),
        params=P(["A", "xc", "w"], [100, 400, 300], [0, -np.inf, 1], [np.inf] * 3,
                 unit=["a.u.", "cm^-1", "cm^-1"],
                 description=["Height", "Centre", "FWHM"]),
        guess=lambda x, y: [fmax(vmin(y)[0], 0), (vmin(x)[0] + vmax(x)[0]) / 2,
                            vmax(x)[0] - vmin(x)[0]],
        description="Sloppy Gaussian: a broad, non-negative Gaussian background. "
                    "Several of them, at centres you choose, follow a curved "
                    "baseline that no polynomial does"))

    # =====================================================================
    #  CONTINUA
    # =====================================================================
    C.append(mk(
        name="logisticPlateau", kind="continuum",
        fcn=lambda p, x: p[0] * (1 / (1 + np.exp(-(x - p[1]) / fmax(EPS, p[3])))
                                 - 1 / (1 + np.exp(-(x - p[2]) / fmax(EPS, p[4])))),
        params=P(["A", "x1", "x2", "w1", "w2"], [300, 200, 370, 5, 10],
                 [0, 0, 0, 0.1, 0.1], [1e5, np.inf, np.inf, 200, 200],
                 unit=["a.u.", "cm^-1", "cm^-1", "cm^-1", "cm^-1"],
                 description=["Plateau height", "Rise centre", "Fall centre",
                              "Rise width", "Fall width"]),
        description="Asymmetric rise-flat-decay window. Models a bounded "
                    "two-magnon or multi-phonon continuum without forcing a "
                    "symmetric peak shape"))

    C.append(mk(
        name="sigmoidEdge", kind="continuum",
        fcn=lambda p, x: p[0] / (1 + np.exp((x - p[1]) / fmax(EPS, p[2]))),
        params=P(["A", "x0", "w"], [1e3, 300, 40], [0, 0, 0.1], [1e6, np.inf, 500],
                 description=["Height", "Edge position", "Edge width"]),
        description="Single logistic edge (step down)"))

    C.append(mk(
        name="stretchedExp", kind="continuum",
        fcn=lambda p, x: p[0] * np.exp(-mlab.power(x / p[1], p[2])),
        params=P(["A", "x0", "beta"], [1e3, 200, 0.6], [0, 1, 0.05], [1e6, 1e4, 3],
                 description=["Amplitude", "Scale", "Stretch exponent"]),
        description="Kohlrausch stretched exponential"))

    C.append(mk(
        name="gaussianHump", kind="continuum",
        fcn=lambda p, x: p[0] * np.exp(-4 * LN2 * ((x - p[1]) / p[2]) ** 2),
        params=P(["A", "xc", "w"], [500, 400, 200], [0, 0, 1], [1e6, np.inf, 5e3],
                 description=["Height", "Centre", "FWHM"]),
        description="Broad Gaussian hump, for a featureless scattering band"))
    return C


# =====================================================================
#  helpers
# =====================================================================
def voigt_area(p, x):
    """Area-normalised Voigt. p = [xc A wG wL], both widths as FWHM."""
    sigma = p[2] / (2 * math.sqrt(2 * LN2))
    gamma = p[3] / 2
    sigma = fmax(sigma, EPS)
    z = ((np.asarray(x, dtype=float) - p[0]) + 1j * gamma) / (sigma * SQRT2)
    return p[1] / (sigma * SQRT_2PI) * np.real(fadf(z))


def voigt_jac(p, x):
    """d/d[xc A wG wL] of the area-normalised Voigt, from one Faddeeva call:
    w'(z) = -2 z w(z) + 2i/sqrt(pi), so every derivative follows from w(z)."""
    c = 2 * math.sqrt(2 * LN2)
    sigma = fmax(p[2] / c, EPS)
    gamma = p[3] / 2
    z = ((mlab.column(x) - p[0]) + 1j * gamma) / (sigma * SQRT2)
    w = fadf(z)
    dw = -2 * z * w + 2j / math.sqrt(math.pi)
    k = 1 / (sigma * SQRT_2PI)
    J = np.zeros((np.size(x), 4))
    J[:, 0] = p[1] * k * np.real(-dw) / (sigma * SQRT2)
    J[:, 1] = k * np.real(w)
    J[:, 2] = p[1] * k / sigma * (-np.real(w) - np.real(z * dw)) / c
    J[:, 3] = p[1] * k * np.real(1j * dw) / (sigma * SQRT2) / 2
    return J


def voigt_guess(x, y):
    """The tallest point, its width shared between wG and wL so the Voigt's FWHM
    comes out near the measured one, and the area that gives the measured
    height, the area, not the height, is what A means here."""
    F = fwhm_guess(x, y)
    a = F / 1.6376  # wG = wL = a gives a Voigt FWHM of about F
    H = vmax(y)[0] - vmin(y)[0]
    peak = float(voigt_area(np.array([0, 1, a, a]), 0))
    A = H / fmax(peak, EPS)
    return [x[argmax(y)], A, a, a]


def gauss_jac(p, x):
    d = mlab.column(x) - p[0]
    e = np.exp(-4 * LN2 * (d / p[2]) ** 2)
    f = p[1] * e
    return np.column_stack([f * 8 * LN2 * d / p[2] ** 2, e, f * 8 * LN2 * d ** 2 / p[2] ** 3])


def lorentz_jac(p, x):
    d = mlab.column(x) - p[0]
    D = 1 + 4 * (d / p[2]) ** 2
    return np.column_stack([8 * p[1] * d / (p[2] ** 2 * D ** 2), 1 / D,
                            8 * p[1] * d ** 2 / (p[2] ** 3 * D ** 2)])


def pseudo_voigt_jac(p, x):
    d = mlab.column(x) - p[0]
    u = d / p[2]
    L = 1 / (1 + 4 * u ** 2)
    G = np.exp(-4 * LN2 * u ** 2)
    eta = p[3]
    dXc = 8 * u * L ** 2 / p[2] * eta + 8 * LN2 * u * G / p[2] * (1 - eta)
    dW = 8 * u ** 2 * L ** 2 / p[2] * eta + 8 * LN2 * u ** 2 * G / p[2] * (1 - eta)
    return np.column_stack([p[1] * dXc, eta * L + (1 - eta) * G, p[1] * dW, p[1] * (L - G)])


def fwhm_guess(x, y):
    """Crude width estimate: span where y exceeds half its range. Only ever a seed."""
    x = mlab.column(x)
    y = mlab.column(y)
    y = y - vmin(y)[0]
    k = y >= vmax(y)[0] / 2
    if np.count_nonzero(k) < 2:
        w = fmax(mrange(x) / 20, EPS)
    else:
        w = vmax(x[k])[0] - vmin(x[k])[0]
    return fmax(w, 1e-3)


def lin_guess(x, y):
    """Line through the two ends: robust enough as a starting point."""
    a1 = (y[-1] - y[0]) / fmax(EPS, x[-1] - x[0])
    return [y[0] - a1 * x[0], a1]


def poly_guess(x, y, n):
    """Least-squares polynomial of degree n, coefficients lowest first. The
    powers of x are scaled to 1 while solving, so a cubic in x ~ 1000 is
    still well conditioned."""
    x = mlab.column(x)
    y = mlab.column(y)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size <= n:
        return [vmin(np.append(y, 0))[0]] + [0.0] * n
    s = vmax(np.abs(x))[0]
    if s == 0:
        s = 1
    k = np.arange(n + 1)
    c = mlab.mldivide((x[:, None] / s) ** k, y)
    return c / s ** k
