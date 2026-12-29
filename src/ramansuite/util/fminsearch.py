"""Nelder-Mead simplex search with MATLAB fminsearch's rules.

The algorithm of Lagarias, Reeds, Wright and Wright, "Convergence properties
of the Nelder-Mead simplex method in low dimensions", SIAM J. Optim. 9 (1998)
112-147, with the conventions MATLAB's fminsearch uses: the initial simplex
(5% steps, 0.00025 for zero entries), coefficients rho=1, chi=2, psi=0.5,
sigma=0.5, sorting after each iteration, and the stopping test on both the
function values and the simplex size. So a fit run without the bounded
least-squares solver takes the same path here as in MATLAB.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def fminsearch(fun: Callable[[np.ndarray], float], x0, *, max_iter=None, max_fun_evals=None,
               tol_x: float = 1e-4, tol_fun: float = 1e-4):
    """Minimise FUN from X0. Returns (x, fval, exitflag, output)."""
    x0 = np.asarray(x0, dtype=float)
    shape = x0.shape
    x0 = x0.ravel()
    n = x0.size
    maxiter = 200 * n if max_iter is None else max_iter
    maxfun = 200 * n if max_fun_evals is None else max_fun_evals

    def f(v):
        return float(fun(v.reshape(shape)))

    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    onesn = np.zeros(n, dtype=int)

    v = np.zeros((n, n + 1))
    fv = np.zeros(n + 1)
    v[:, 0] = x0
    fv[0] = f(x0)
    func_evals = 1
    itercount = 0
    how = ""

    # Initial simplex: 5% of each component, or 0.00025 where it is zero.
    usual_delta = 0.05
    zero_term_delta = 0.00025
    for j in range(n):
        y = x0.copy()
        if y[j] != 0:
            y[j] = (1 + usual_delta) * y[j]
        else:
            y[j] = zero_term_delta
        v[:, j + 1] = y
        fv[j + 1] = f(y)
    order = np.argsort(fv, kind="stable")
    fv = fv[order]
    v = v[:, order]
    how = "initial simplex"
    itercount += 1
    func_evals = n + 1

    while func_evals < maxfun and itercount < maxiter:
        if (np.max(np.abs(fv[0] - fv[1:])) <= max(tol_fun, 10 * np.spacing(abs(fv[0])))
                and np.max(np.abs(v[:, 1:] - v[:, onesn]))
                <= max(tol_x, 10 * np.spacing(abs(np.max(v[:, 0]))))):
            break

        # Reflect through the centroid of the best n points.
        xbar = np.sum(v[:, :n], axis=1) / n
        xr = (1 + rho) * xbar - rho * v[:, -1]
        fxr = f(xr)
        func_evals += 1

        if fxr < fv[0]:
            # Try to expand.
            xe = (1 + rho * chi) * xbar - rho * chi * v[:, -1]
            fxe = f(xe)
            func_evals += 1
            if fxe < fxr:
                v[:, -1] = xe
                fv[-1] = fxe
                how = "expand"
            else:
                v[:, -1] = xr
                fv[-1] = fxr
                how = "reflect"
        else:  # fv[0] <= fxr
            if fxr < fv[n - 1]:
                v[:, -1] = xr
                fv[-1] = fxr
                how = "reflect"
            else:  # fxr >= fv[n-1]: contract
                if fxr < fv[-1]:
                    # Contract outside.
                    xc = (1 + psi * rho) * xbar - psi * rho * v[:, -1]
                    fxc = f(xc)
                    func_evals += 1
                    if fxc <= fxr:
                        v[:, -1] = xc
                        fv[-1] = fxc
                        how = "contract outside"
                    else:
                        how = "shrink"
                else:
                    # Contract inside.
                    xcc = (1 - psi) * xbar + psi * v[:, -1]
                    fxcc = f(xcc)
                    func_evals += 1
                    if fxcc < fv[-1]:
                        v[:, -1] = xcc
                        fv[-1] = fxcc
                        how = "contract inside"
                    else:
                        how = "shrink"
                if how == "shrink":
                    for j in range(1, n + 1):
                        v[:, j] = v[:, 0] + sigma * (v[:, j] - v[:, 0])
                        fv[j] = f(v[:, j])
                    func_evals += n
        order = np.argsort(fv, kind="stable")
        fv = fv[order]
        v = v[:, order]
        itercount += 1

    x = v[:, 0].reshape(shape)
    fval = float(fv[0])
    if func_evals >= maxfun:
        exitflag = 0
        msg = ("Exiting: Maximum number of function evaluations has been exceeded\n"
               f" - increase MaxFunEvals option.\n Current function value: {fval:f} \n")
    elif itercount >= maxiter:
        exitflag = 0
        msg = ("Exiting: Maximum number of iterations has been exceeded\n"
               f" - increase MaxIter option.\n Current function value: {fval:f} \n")
    else:
        exitflag = 1
        msg = ("Optimization terminated:\n the current x satisfies the termination criteria "
               f"using OPTIONS.TolX of {tol_x:e} \n and F(X) satisfies the convergence "
               f"criteria using OPTIONS.TolFun of {tol_fun:e} \n")
    out = dict(iterations=itercount, funcCount=func_evals, algorithm="Nelder-Mead simplex direct search",
               message=msg, how=how)
    return x, fval, exitflag, out
