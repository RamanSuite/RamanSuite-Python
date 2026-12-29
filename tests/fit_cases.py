"""The models of tools/make_fit_reference.m, built the same way in Python."""

import json
import math

import numpy as np

from ramansuite.fit import Model
from ramansuite.model import from_expression

ARG = {"Weights": "weights", "Range": "range", "Solver": "solver", "MultiStart": "multi_start",
       "Background": "background"}


def base_model():
    M = Model()
    M = M.add("lorentzian", label="ph1", p0=[298, 800, 10])
    M = M.add("lorentzian", label="ph2", p0=[338, 400, 12])
    return M.add("quadratic", label="bg")


def gauss_model():
    M = Model().add("gaussian", label="g", p0=[495, 600, 25])
    return M.add("constant", label="c")


def model_for(name: str) -> Model:
    M = base_model()
    if name in ("two_lorentz", "two_lorentz_poisson_range", "background_le", "multistart"):
        return M
    if name == "tied_fixed":
        M = M.set_param("ph2.w", tie="ph1.w")
        return M.set_param("bg.a2", value=2e-5, fixed=True)
    if name == "voigt_fixed_wG":
        Mv = Model().add("voigt", label="v", p0=[418, 2500, 4, 5], fixed=[False, False, True, False])
        return Mv.add("linear", label="bg")
    if name == "at_bound":
        return M.set_param("ph1.w", upper=8)
    if name in ("fminsearch", "lsq_same_problem"):
        return gauss_model()
    if name == "formula_pseudovoigt":
        c = from_expression("background", "expTail", "A*exp(-x/tau) + c0",
                            defaults=[200, 150, 20], lower=[0, 1, -math.inf],
                            upper=[1e5, 1e4, math.inf])
        Me = Model().add(c, label="tail")
        return Me.add("pseudoVoigt", label="pv", p0=[452, 250, 12, 0.5])
    raise KeyError(name)


def kwargs_for(args_json: str) -> dict:
    a = json.loads(args_json) if args_json else {}
    out = {}
    for k, v in (a or {}).items():
        out[ARG[k]] = tuple(v) if isinstance(v, list) else v
    return out


def vec(s):
    return np.array([float(v) for v in s.split(",")]) if s else np.zeros(0)
