"""Fit a composite model to one spectrum (port of fitSpectrum.m).

    R = fit_spectrum(s, M, range=(150, 260), weights="poisson", multi_start=5)

Options
  range        (lo, hi) window actually fitted (default: everything)
  weights      "none" | "poisson" | "inverse" | numeric vector
  solver       "auto" | "lsqnonlin" | "lsqcurvefit" | "fminsearch"
               "lsqnonlin" (and "auto", "lsqcurvefit") is the bounded
               trust-region least-squares solve, done here by
               scipy.optimize.least_squares (method "trf"), the same family
               of algorithm as MATLAB's lsqnonlin. "fminsearch" is the
               Nelder-Mead fallback with the bounds folded into a transform.
  seed         "model" (default) | "data"
  multi_start  n > 1 repeats the fit from jittered starts and keeps the best
  jitter       relative scatter of those restarts (default 0.08)
  background   "free" | "pos" | "le" | "lt" | "le0" | "lt0" (see fitSpectrum.m)
  background_slack  how far above the data the background may rise first
  monitor      a Monitor, or a function info -> True to stop
  confidence   for the reported interval (default 0.95)
  max_iterations, max_function_evaluations, function_tolerance, step_tolerance
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import optimize, stats

from ..model import ModelError
from ..model import get as get_component
from ..spectrum import Spectrum, as_spectrum, y_label
from ..util import mlab
from ..util.fminsearch import fminsearch
from .model import Model
from .monitor import FitCancelled, Monitor
from .result import Result

SQRT_EPS = math.sqrt(mlab.EPS)
_CONDS = {"pos": "every background term >= 0", "le": "y_bg <= y_raw", "lt": "y_bg < y_raw",
          "le0": "0 <= y_bg <= y_raw, every term >= 0",
          "lt0": "0 < y_bg < y_raw, every term >= 0"}


def fit_spectrum(s, model, *, range=(-math.inf, math.inf), weights="none", solver="auto",
                 seed="model", multi_start=1, jitter=0.08, background="free",
                 background_slack=0.0, monitor=None, confidence=0.95, max_iterations=600,
                 max_function_evaluations=2e5, function_tolerance=1e-10,
                 step_tolerance=1e-10) -> Result:
    t0 = time.perf_counter()
    if background not in _CONDS and background != "free":
        raise ModelError("raman:fit:badBackground",
                         'background must be "free", "pos", "le", "lt", "le0" or "lt0".')
    if not (background_slack >= 0 and math.isfinite(background_slack)):
        raise ModelError("raman:fit:badSlack", "background_slack must be finite and >= 0.")
    opts = dict(max_iterations=max_iterations, max_function_evaluations=max_function_evaluations,
                function_tolerance=function_tolerance, step_tolerance=step_tolerance)

    # ---- data ---------------------------------------------------------------
    if not isinstance(s, Spectrum):
        s = as_spectrum(s, "spectrum")
    if not isinstance(model, Model):
        model = Model(model)
    if model.n_terms == 0:
        raise ModelError("raman:fit:emptyModel",
                         'The model has no terms. Add at least one component, e.g. '
                         'M = M.add("lorentzian").')

    keep = (s.x >= range[0]) & (s.x <= range[1]) & np.isfinite(s.y)
    if np.count_nonzero(keep) < 3:
        a, b = s.x_range
        raise ModelError(
            "raman:fit:emptyRange",
            f"Range [{range[0]:g} {range[1]:g}] leaves {np.count_nonzero(keep)} usable points; "
            f"the spectrum spans [{a:g} {b:g}].")
    x = s.x[keep]
    y = s.y[keep]
    n = x.size

    w = _resolve_weights(weights, y, keep)

    if seed == "data":
        model = model.auto_seed(x, y)

    # ---- reduce to the free parameters --------------------------------------
    q0, ql, qu, expand, root = model.reduce()
    n_free = q0.size
    if n_free == 0:
        raise ModelError("raman:fit:nothingToFit",
                         "Every parameter in this model is fixed or tied to a fixed one.")
    if n_free >= n:
        raise ModelError(
            "raman:fit:underdetermined",
            f"{n_free} free parameters against {n} data points. Narrow the model or "
            "widen the range.")

    # Evaluated once through the model itself, which checks every component and
    # names the one that fails; after that the terms are called directly.
    model.eval_terms(model.start(), x)

    # Which free parameter each full parameter follows (-1: fixed).
    nP = model.n_params
    slot = np.full(nP, -1)
    free_roots = _unique_free_roots(model, root)
    slot[free_roots] = np.arange(n_free)
    s_full = slot[root]
    free = s_full >= 0

    # ---- the problem the solver sees ---------------------------------------
    is_bg = ~model.kind_mask("peak")
    rule = background
    use_bg = rule != "free" and bool(is_bg.any())
    tol = 1e-6 * max(mlab.vmax(y)[0] - mlab.vmin(y)[0], mlab.EPS)
    margin = 2 * tol if rule.startswith("lt") else 0.0
    pen = dict(on=use_bg,
               upper=use_bg and rule in ("le", "lt", "le0", "lt0"),
               floor_at=-math.inf,
               each=use_bg and rule in ("pos", "le0", "lt0"),
               margin=margin, tol=tol, is_bg=is_bg,
               w_pen=1e3 * np.fmax(w, mlab.EPS))
    if use_bg and rule.endswith("0"):
        pen["floor_at"] = margin
    # Slack lets the background reach that far above the data before the
    # "<= data" rule bites.
    pen["margin"] = margin - background_slack

    mon = monitor
    if mon is not None and not isinstance(mon, Monitor):
        mon = Monitor(mon)

    C = _Problem(model, x, y, w, expand, s_full, n_free, pen, mon)
    plain = C.copy_plain()

    def solve_resid(q):
        return C.objective(q, 1.0)[0]

    # ---- solve --------------------------------------------------------------
    solver = _choose_solver(solver)
    starts = q0[None, :]
    if multi_start > 1:
        starts = _jitter_starts(q0, ql, qu, int(multi_start), jitter)

    best = dict(cost=math.inf, q=q0, flag=math.nan, msg="")
    last_err = None
    nS = starts.shape[0]
    # Restarts look for a better minimum. Once two different starts have come
    # down to the same best one, the rest almost never find another, so the
    # search stops there.
    hits = 0
    for k in np.arange(nS):
        if mon is not None and nS > 1:
            mon.stage = f"start {k + 1} of {nS}"
        try:
            q, flag, msg = _run_solver(solver, C, 1.0, starts[k, :], ql, qu, opts)
        except FitCancelled:
            raise
        except Exception as e:  # noqa: BLE001 - a failed start is skipped, as in MATLAB
            last_err = e
            continue
        c = float(np.sum(solve_resid(q) ** 2))
        same = math.isfinite(best["cost"]) and abs(c - best["cost"]) <= 1e-7 * max(best["cost"], mlab.EPS)
        if c < best["cost"] and not same:
            best = dict(cost=c, q=q, flag=flag, msg=msg)
            hits = 1
        elif same:
            hits += 1
            if c < best["cost"]:
                best = dict(cost=c, q=q, flag=flag, msg=msg)
        if hits >= 2 and k + 1 >= 3:
            break
    if not math.isfinite(best["cost"]):
        if last_err is not None:
            raise last_err
        raise ModelError("raman:fit:failed", "The fit produced no finite solution.")

    q = best["q"]
    # A penalty is soft: stiffen it and carry on until nothing is outside.
    if use_bg:
        stiff = 1.0
        for _ in np.arange(4):
            if C.breaches(q) == 0:
                break
            stiff *= 10
            if mon is not None:
                mon.stage = "holding the background"
            try:
                q2, flag2, msg2 = _run_solver(solver, C, stiff, q, ql, qu, opts)
            except FitCancelled:
                raise
            except Exception:  # noqa: BLE001
                break
            q = q2
            best["flag"] = flag2
            best["msg"] = msg2
    p = expand(q)
    fitted = model.set_values(p)

    # ---- curves and residuals -----------------------------------------------
    Yt = C.eval_terms(p)
    y_fit = np.sum(Yt, axis=1)
    res = y - y_fit

    # ---- errors -------------------------------------------------------------
    # The Jacobian of the plain weighted residual, without the penalty rows.
    _, J = plain.objective(q, 1.0, want_jac=True)
    dof = max(n - n_free, 1)
    s2 = float(np.sum((w * res) ** 2) / dof)
    se_q = np.full(n_free, np.nan)
    cov_q = None
    try:
        JtJ = J.T @ J
        if _rcond(JtJ) > mlab.EPS:
            cov_q = np.linalg.inv(JtJ) * s2
        else:
            cov_q = np.linalg.pinv(JtJ) * s2
        d = np.diag(cov_q).copy()
        d[d < 0] = np.nan
        se_q = np.sqrt(d)
    except Exception:  # noqa: BLE001 - leave the errors as NaN rather than invent them
        pass

    at_bound_q = _bound_flags(q, ql, qu)
    se_q[at_bound_q] = np.nan

    # Spread the free-parameter errors back over the full vector.
    se = np.zeros(nP)
    at_bound = np.zeros(nP, bool)
    se[free] = se_q[s_full[free]]
    at_bound[free] = at_bound_q[s_full[free]]

    # The full covariance matrix, tied parameters and all.
    Cov = np.zeros((nP, nP))
    if cov_q is not None:
        G = np.zeros((nP, n_free))
        idx = np.flatnonzero(free)
        G[idx, s_full[idx]] = 1
        Cov = G @ cov_q @ G.T

    tcrit = _t_multiplier(confidence, dof)
    ci = np.column_stack([p - tcrit * se, p + tcrit * se])
    ci[np.isnan(se), :] = np.nan

    # ---- goodness of fit ----------------------------------------------------
    SSE = float(np.sum(res ** 2))
    SST = float(np.sum((y - mlab.mean(y)) ** 2))
    gof = dict(SSE=SSE)
    gof["R2"] = 1 - SSE / max(SST, mlab.EPS)
    gof["adjR2"] = 1 - (1 - gof["R2"]) * (n - 1) / max(n - n_free - 1, 1)
    gof["RMSE"] = math.sqrt(SSE / dof)
    gof["chi2red"] = float(np.sum((w * res) ** 2) / dof)
    with np.errstate(divide="ignore"):
        lg = float(np.log(SSE / n))
    gof["AIC"] = n * lg + 2 * n_free
    gof["BIC"] = n * lg + n_free * math.log(n)
    gof["nFree"] = n_free
    gof["dof"] = dof
    gof["nPoints"] = n
    gof["BgAbove"] = C.breaches(q) if use_bg else math.nan

    # ---- assemble -----------------------------------------------------------
    R = Result(model=fitted, name=s.name, source=s.source, meta=dict(s.meta),
               x=x, y=y, y_fit=y_fit, terms=Yt, residual=res, weights=w,
               p=p, se=se, ci=ci, at_bound=at_bound, free=free, cov=Cov, gof=gof,
               x_name=f"Raman shift ({s.x_unit})", y_name=y_label(s.y_unit),
               range=(float(mlab.vmin(x)[0]), float(mlab.vmax(x)[0])),
               solver=solver, exit_flag=best["flag"], message=str(best["msg"]),
               confidence=confidence)
    if use_bg:
        R.message += (f" [background held to {_CONDS[rule]}; {gof['BgAbove']} point(s) outside]")
    R.converged = bool(best["flag"] > 0)
    R.elapsed = time.perf_counter() - t0
    return R


# =========================================================================
#  The problem, compiled once: every term's function, derivative and place
#  in the parameter vector, so a step costs nothing but arithmetic.
# =========================================================================
class _Problem:
    def __init__(self, model: Model, x, y, w, expand, s_full, n_free, pen, mon):
        self.fcn, self.jac, self.idx = [], [], []
        i = 0
        for t in model.terms:
            m = t.p0.size
            self.fcn.append(t.comp.fcn)
            self.jac.append(_jacobian_of(t.comp))
            self.idx.append(np.arange(i, i + m))
            i += m
        nP = i
        self.x, self.y, self.w = x, y, w
        self.expand = expand
        self.live = s_full >= 0
        self.live_idx = np.flatnonzero(self.live)
        self.n_free = n_free
        # Free parameter s collects the columns of every parameter that follows it.
        self.Gs = np.zeros((self.live_idx.size, n_free))
        self.Gs[np.arange(self.live_idx.size), s_full[self.live_idx]] = 1
        self.ub = model.upper()
        self.bg_param = np.zeros(nP, bool)
        for k in np.flatnonzero(pen["is_bg"]):
            self.bg_param[self.idx[k]] = True
        self.pen = pen
        self.mon = mon

    def copy_plain(self) -> "_Problem":
        c = _Problem.__new__(_Problem)
        c.__dict__.update(self.__dict__)
        c.pen = dict(self.pen, on=False)
        c.mon = None
        return c

    def eval_terms(self, p) -> np.ndarray:
        x = self.x
        Yt = np.zeros((x.size, len(self.fcn)))
        out = []
        for k, f in enumerate(self.fcn):
            with np.errstate(all="ignore"):
                v = np.asarray(f(p[self.idx[k]], x)).ravel()
            if np.iscomplexobj(v):
                if np.any(v.imag != 0):
                    raise ModelError("raman:fit:complexValues",
                                     "The model returned complex values; the solver needs real ones.")
                v = v.real
            out.append(np.broadcast_to(v, x.shape))
        if out:
            Yt = np.column_stack(out)
        return Yt

    def term_jacobian(self, p, Yt) -> np.ndarray:
        """d(term)/dp for every parameter that moves. Each term is differentiated
        on its own, analytically when it can be, otherwise by a forward
        difference of that term alone."""
        x = self.x
        Jp = np.zeros((x.size, p.size))
        for k, f in enumerate(self.fcn):
            ii = self.idx[k]
            lv = self.live[ii]
            if not lv.any():
                continue
            pk = p[ii]
            jac = self.jac[k]
            if jac is not None:
                try:
                    with np.errstate(all="ignore"):
                        Jk = np.asarray(jac(pk, x), dtype=float)
                    if Jk.shape == (x.size, ii.size) and np.all(np.isfinite(Jk)):
                        Jp[:, ii] = Jk
                        continue
                except Exception:  # noqa: BLE001 - fall through to finite differences
                    pass
            for a in np.flatnonzero(lv):
                j = ii[a]
                h = SQRT_EPS * max(abs(pk[a]), 1)
                if pk[a] + h > self.ub[j]:
                    h = -h
                v = pk.copy()
                v[a] = v[a] + h
                with np.errstate(all="ignore"):
                    fv = np.real(np.asarray(f(v, x))).ravel()
                Jp[:, j] = (np.broadcast_to(fv, x.shape) - Yt[:, k]) / h
        return Jp

    def _to_q(self, M) -> np.ndarray:
        return M[:, self.live_idx] @ self.Gs

    def objective(self, q, stiff: float, want_jac: bool = False):
        """The weighted residual, then the penalty rows of the background
        condition, and their Jacobian with respect to the free parameters."""
        p = self.expand(q)
        Yt = self.eval_terms(p)
        r = self.w * (np.sum(Yt, axis=1) - self.y)
        P = self.pen
        if P["on"]:
            wp = stiff * P["w_pen"]
            b = np.sum(Yt[:, P["is_bg"]], axis=1)
            rows = [r]
            if P["upper"]:
                rows.append(wp * np.maximum(0, b - (self.y - P["margin"])))
            if math.isfinite(P["floor_at"]):
                rows.append(wp * np.maximum(0, P["floor_at"] - b))
            if P["each"]:
                for k in np.flatnonzero(P["is_bg"]):
                    rows.append(wp * np.maximum(0, -Yt[:, k]))
            r = np.concatenate(rows)
        if self.mon is not None:
            self.mon.poll(float(np.sum(r ** 2)))
        if not want_jac:
            return r, None

        Jp = self.term_jacobian(p, Yt)
        J = self.w[:, None] * self._to_q(Jp)
        if P["on"]:
            JpB = Jp.copy()
            JpB[:, ~self.bg_param] = 0
            JqB = self._to_q(JpB)
            Js = [J]
            if P["upper"]:
                Js.append((wp * (b - (self.y - P["margin"]) > 0))[:, None] * JqB)
            if math.isfinite(P["floor_at"]):
                Js.append(-(wp * (P["floor_at"] - b > 0))[:, None] * JqB)
            if P["each"]:
                for k in np.flatnonzero(P["is_bg"]):
                    Jk = np.zeros(Jp.shape)
                    Jk[:, self.idx[k]] = Jp[:, self.idx[k]]
                    Js.append(-(wp * (Yt[:, k] < 0))[:, None] * self._to_q(Jk))
            J = np.vstack(Js)
        return r, J

    def breaches(self, q) -> int:
        """How many points break the background condition by more than TOL."""
        P = self.pen
        Yt = self.eval_terms(self.expand(q))
        b = np.sum(Yt[:, P["is_bg"]], axis=1)
        bad = np.zeros(b.shape, bool)
        if P["upper"]:
            bad |= b > self.y - P["margin"] + P["tol"]
        if math.isfinite(P["floor_at"]):
            bad |= b < P["floor_at"] - P["tol"]
        if P["each"]:
            bad |= np.any(Yt[:, P["is_bg"]] < -P["tol"], axis=1)
        return int(np.count_nonzero(bad))


def _jacobian_of(c):
    """A component's own derivative function, if it has one. A model saved
    before derivatives existed still gets them for the built-ins."""
    try:
        if c.jac is not None:
            return c.jac
        if c.source == "builtin":
            b = get_component(c.name)
            if b.jac is not None and b.param_names == c.param_names:
                return b.jac
    except Exception:  # noqa: BLE001
        return None
    return None


# -------------------------------------------------------------------------
def _resolve_weights(spec, y, keep) -> np.ndarray:
    if not isinstance(spec, str):
        v = np.asarray(spec, dtype=float).ravel()
        if v.size == keep.size:
            v = v[keep]
        elif v.size != y.size:
            raise ModelError(
                "raman:fit:badWeights",
                "A numeric Weights vector must have one entry per point "
                f"({y.size} in range, {keep.size} in the spectrum); got {v.size}.")
        if np.any(v < 0) or not np.all(np.isfinite(v)):
            raise ModelError("raman:fit:badWeights", "Weights must be finite and non-negative.")
        return v
    s = spec.lower()
    if s == "none":
        return np.ones(y.shape)
    if s == "poisson":
        return 1 / np.sqrt(np.fmax(y, 1))
    if s == "inverse":
        return 1 / np.fmax(np.abs(y), mlab.EPS)
    raise ModelError("raman:fit:badWeights",
                     f'Weights must be "none", "poisson", "inverse" or a vector; got "{spec}".')


def _choose_solver(want: str) -> str:
    w = str(want).lower()
    if w in ("auto", "lsqnonlin", "lsqcurvefit"):
        return "lsqnonlin"  # lsqcurvefit is the same algorithm on this residual
    if w == "fminsearch":
        return "fminsearch"
    raise ModelError("raman:fit:badSolver",
                     'Solver must be "auto", "lsqnonlin", "lsqcurvefit" or "fminsearch"; '
                     f'got "{want}".')


# MATLAB lsqnonlin exit flags from scipy's status codes.
_FLAG = {1: 1, 2: 3, 3: 2, 4: 3, 0: 0, -1: -2}
_MSG = {1: "Local minimum found: the first-order optimality measure is below the tolerance.",
        2: "Local minimum possible: change in residual below FunctionTolerance.",
        3: "Local minimum possible: change in x below StepTolerance.",
        4: "Local minimum possible: change in residual and in x below tolerance.",
        0: "Solver stopped prematurely: the maximum number of iterations was reached.",
        -1: "The bounds are inconsistent."}


def _run_solver(solver, C: _Problem, stiff, q0, ql, qu, opts):
    if solver == "lsqnonlin":
        return _lsqnonlin(C, stiff, q0, ql, qu, opts)
    return _fminsearch_bounded(lambda v: float(np.sum(C.objective(v, stiff)[0] ** 2)),
                               q0, ql, qu, opts)


def _lsqnonlin(C: _Problem, stiff, q0, ql, qu, opts):
    """Bounded trust-region least squares, residual and Jacobian in one call."""
    q0 = np.asarray(q0, dtype=float)
    pinned = ql == qu  # lsqnonlin holds a variable whose bounds meet; scipy needs lb < ub
    move = ~pinned
    base = np.fmin(np.fmax(q0, ql), qu)  # lsqnonlin projects a start outside the bounds
    cache = {}

    def full(z):
        q = base.copy()
        q[move] = z
        return q

    def both(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            r, J = C.objective(full(z), stiff, want_jac=True)
            cache[key] = (r, J[:, move])
        return cache[key]

    if not move.any():
        return base, 1, "Every free parameter is held by its bounds."
    from ..util.perf import solver_threads
    with solver_threads():
        sol = optimize.least_squares(
            lambda z: both(z)[0], base[move], jac=lambda z: both(z)[1],
            bounds=(ql[move], qu[move]), method="trf", x_scale="jac",
            ftol=opts["function_tolerance"], xtol=opts["step_tolerance"], gtol=1e-10,
            max_nfev=int(min(opts["max_iterations"], opts["max_function_evaluations"])))
    return full(sol.x), _FLAG.get(sol.status, sol.status), _MSG.get(sol.status, sol.message)


def _fminsearch_bounded(cost, q0, ql, qu, opts):
    """Nelder-Mead with the bounds folded into a transform (as in fminsearchbnd)."""
    z0 = _to_free(q0, ql, qu)
    z, _, flag, out = fminsearch(lambda v: cost(_to_bounded(v, ql, qu)), z0,
                                 max_iter=opts["max_iterations"] * 20,
                                 max_fun_evals=opts["max_function_evaluations"],
                                 tol_fun=opts["function_tolerance"], tol_x=opts["step_tolerance"])
    return _to_bounded(z, ql, qu), flag, out["message"]


def _to_free(q, ql, qu):
    z = np.array(q, dtype=float)
    for i in range(z.size):
        lo, hi = ql[i], qu[i]
        if math.isfinite(lo) and math.isfinite(hi):
            t = 2 * (q[i] - lo) / max(hi - lo, mlab.EPS) - 1
            z[i] = math.asin(max(-1, min(1, t)))
        elif math.isfinite(lo):
            z[i] = math.sqrt(max(q[i] - lo, 0))
        elif math.isfinite(hi):
            z[i] = math.sqrt(max(hi - q[i], 0))
    return z


def _to_bounded(z, ql, qu):
    q = np.array(z, dtype=float)
    for i in range(q.size):
        lo, hi = ql[i], qu[i]
        if math.isfinite(lo) and math.isfinite(hi):
            q[i] = lo + (hi - lo) * (math.sin(z[i]) + 1) / 2
        elif math.isfinite(lo):
            q[i] = lo + z[i] ** 2
        elif math.isfinite(hi):
            q[i] = hi - z[i] ** 2
    return q


def _jitter_starts(q0, ql, qu, n, rel):
    """Repeatable jittered restarts (a fixed seed, as in MATLAB)."""
    S = np.zeros((n, q0.size))
    S[0, :] = q0
    scale = np.abs(q0)
    scale[scale == 0] = 1
    span = qu - ql
    finite = np.isfinite(span)
    scale[finite] = np.fmin(scale[finite], span[finite])
    rs = np.random.RandomState(5489)  # MATLAB rng(0, "twister") seeds the twister with 5489
    for k in range(1, n):
        S[k, :] = np.fmin(np.fmax(q0 + rel * scale * rs.standard_normal(q0.size), ql), qu)
    return S


def _bound_flags(q, ql, qu, tol=1e-6):
    b = np.zeros(q.size, bool)
    for i in range(q.size):
        sc = max(1, abs(q[i]))
        if math.isfinite(ql[i]) and abs(q[i] - ql[i]) <= tol * sc:
            b[i] = True
        if math.isfinite(qu[i]) and abs(q[i] - qu[i]) <= tol * sc:
            b[i] = True
    return b


def _unique_free_roots(model: Model, root) -> np.ndarray:
    fx = model.fixed()[root]
    return np.flatnonzero((root == np.arange(model.n_params)) & ~fx)


def _t_multiplier(conf, dof):
    """Student-t quantile (tinv)."""
    return float(stats.t.ppf(1 - (1 - conf) / 2, dof))


def _rcond(A) -> float:
    """Reciprocal condition number in the 1-norm (MATLAB rcond, computed exactly)."""
    try:
        c = np.linalg.cond(A, 1)
    except np.linalg.LinAlgError:
        return 0.0
    return 0.0 if not np.isfinite(c) or c == 0 else 1.0 / c
