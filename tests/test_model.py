"""The Python model layer must compute what MATLAB's does.

Reference: tests/data/model_reference.json, written by tools/make_model_reference.m.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ramansuite.fit import Model
from ramansuite.model import ModelError, from_expression, library, symbols_in

REF = json.loads((Path(__file__).parent / "data" / "model_reference.json").read_text())


def vec(s):
    return np.array([float(v) for v in s.split(",")]) if s else np.zeros(0)


def same(a, b, rtol=1e-12):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    fin = np.isfinite(b)
    assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN in different places"
    assert np.array_equal(a[np.isinf(b)], b[np.isinf(b)]), "Inf differs"
    scale = np.max(np.abs(b[fin])) if fin.any() else 1.0
    err = np.max(np.abs(a[fin] - b[fin])) if fin.any() else 0.0
    assert err <= rtol * max(scale, 1e-300), f"max difference {err:.3g} (scale {scale:.3g})"


COMPS = {c["name"]: c for c in REF["components"]}


def test_same_catalogue():
    assert set(library()) == set(COMPS)


@pytest.mark.parametrize("name", sorted(COMPS))
def test_component_definition(name):
    r = COMPS[name]
    c = library()[name]
    assert c.kind == r["kind"]
    assert ",".join(c.param_names) == r["params"]
    same(c.params.default, vec(r["default"]))
    same(c.params.lower, vec(r["lower"]))
    same(c.params.upper, vec(r["upper"]))
    assert np.array_equal(c.params.fixed, vec(r["fixed"]).astype(bool))


@pytest.mark.parametrize("name", sorted(COMPS))
def test_component_values_and_jacobian(name):
    r = COMPS[name]
    c = library()[name]
    x = vec(r["x"])
    for s in r["sets"]:
        p = vec(s["p"])
        with np.errstate(all="ignore"):
            v = np.asarray(c.fcn(p, x))
        v = np.broadcast_to(v, x.shape)
        same(np.real(v), vec(s["re"]))
        same(np.imag(v), vec(s["im"]))
        if s["evalError"]:
            with pytest.raises(ModelError) as e:
                c.eval(p, x)
            assert e.value.ident == s["evalError"]
        else:
            c.eval(p, x)
        if s["jac"]:
            J = vec(s["jac"]).reshape((x.size, -1), order="F")
            same(c.jac(p, x), J)


@pytest.mark.parametrize("name", sorted(n for n in COMPS if COMPS[n]["guess"]))
def test_component_guess(name):
    r = COMPS[name]
    c = library()[name]
    same(c.initial(vec(r["x"]), vec(r["y"])), vec(r["guess"]), rtol=1e-9)


@pytest.mark.parametrize("f", REF["formulas"], ids=[f["expr"] for f in REF["formulas"]])
def test_formula(f):
    assert ",".join(symbols_in(f["expr"])) == f["symbols"]
    if f["error"]:
        with pytest.raises(ModelError) as e:
            from_expression("background", "f", f["expr"])
        assert e.value.ident == f["error"]
        return
    c = from_expression("background", "f", f["expr"])
    assert ",".join(c.param_names) == f["params"]
    same(c.params.default, vec(f["default"]))
    x = np.array([-20, -3, 0, 0.5, 1, 2] + list(np.linspace(3, 400, 40)))
    v = np.broadcast_to(np.asarray(c.fcn(vec(f["p"]), x)), x.shape)
    same(np.real(v), vec(f["values"]))
    same(np.imag(v), vec(f["im"]))


def test_defaults_nudged_into_bounds():
    c = from_expression("background", "g", "A*x + B + C", lower=[2, -np.inf, -5],
                        upper=[np.inf, -3, -4])
    same(c.params.default, vec(REF["nudged"]))


def test_formula_refuses_code():
    for bad in ("A; delete(x)", "A = 3", "@(x) x", "A == x"):
        with pytest.raises(ModelError) as e:
            from_expression("background", "f", bad)
        assert e.value.ident == "raman:model:unsafeExpression"
    with pytest.raises(ModelError):
        from_expression("background", "f", "A*system(x)")
    with pytest.raises(ModelError):
        from_expression("background", "f", "A*__import__(x)")


def build_model():
    M = Model()
    M = M.add("lorentzian", label="ph1", p0=[195, 500, 8])
    M = M.add("lorentzian", label="ph2", p0=[233, 300, 12])
    M = M.add("voigt", label="v1", p0=[300, 2000, 4, 3])
    M = M.add("quadratic")
    M = M.add("logisticPlateau")
    M = M.set_param("ph2.w", tie="ph1.w")
    M = M.set_param("v1.wG", fixed=True)
    M = M.set_param("ph1.xc", lower=190, upper=200, value=250)
    M = M.set_param("quadratic1.a2", value=1e-4)
    M = M.set_param("quadratic1.a0", value=20)
    return M


def test_model_matches_matlab():
    r = REF["model"]
    M = build_model()
    assert ",".join(M.param_names) == r["names"]
    same(M.start(), vec(r["start"]))
    same(M.lower(), vec(r["lower"]))
    same(M.upper(), vec(r["upper"]))
    assert np.array_equal(M.fixed(), vec(r["fixed"]).astype(bool))
    q0, ql, qu, expand, root = M.reduce()
    same(q0, vec(r["q0"]))
    same(ql, vec(r["ql"]))
    same(qu, vec(r["qu"]))
    assert np.array_equal(root, vec(r["root"]).astype(int))
    same(expand(q0 * 1.1), vec(r["expanded"]))

    x = vec(r["x"])
    n = x.size
    Yt = M.eval_terms(M.start(), x)
    same(Yt, vec(r["Yt"]).reshape((n, -1), order="F"))
    Yd, base, floors = M.display_terms(Yt, x)
    same(Yd, vec(r["Yd"]).reshape((n, -1), order="F"))
    same(base, vec(r["base"]))
    same(floors, vec(r["floors"]).reshape((n, -1), order="F"))
    Ys, _, fS = M.display_terms(Yt, x, mode="stacked")
    same(Ys, vec(r["Ys"]).reshape((n, -1), order="F"))
    same(fS, vec(r["floorsS"]).reshape((n, -1), order="F"))

    assert ",".join(Model(["lorentzian", "lorentzian", "linear"]).labels) == r["autoLabels"]
    Mr = M.remove("ph1")
    assert ",".join(Mr.labels) == r["removedLabels"]
    assert ",".join(Mr.ties()) == r["removedTies"]


def test_model_is_a_value():
    M = build_model()
    before = M.start().copy()
    M.set_param("ph1.A", value=1)
    M.add("gaussian")
    M.remove("ph2")
    assert np.array_equal(M.start(), before) and M.n_terms == 5


def test_model_errors():
    M = build_model()
    with pytest.raises(ModelError, match="already has a term"):
        M.add("gaussian", label="ph1")
    with pytest.raises(ModelError, match="tied to itself"):
        M.set_param("ph1.w", tie="ph1.w")
    with pytest.raises(ModelError, match="Circular"):
        M.set_param("ph1.w", tie="ph2.w").reduce()
    with pytest.raises(ModelError, match="no parameter"):
        M.param_index("ph1.zz")
