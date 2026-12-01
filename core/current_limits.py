"""Total-current limit for a coil array: sum_i |I_i| <= cap.

The amplifier supplies every channel's magnitude, so a sign does not cancel: twelve channels at +-3 A could ask
for 36 A, and the supply is good for 30 A. Each channel's own +-limit stays as it was; this adds the one
constraint that couples them.

The scipy solvers in this package (L-BFGS-B) take per-variable bounds only. `l1_capped_minimize` re-solves the
same objective with SLSQP after splitting each capped variable into a positive and a negative part,
x = p - n with p, n >= 0, which turns sum |x| <= cap into one linear inequality sum(p + n) <= cap. A solution
already inside the cap is returned untouched, so a run that never reaches 30 A behaves exactly as before.
The cvxpy solvers state the cap directly (`controllability_audit._solve_ls(l1=...)`).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

#: Slack, in A, below which a total is treated as within the cap (solver round-off).
TOL_A = 1e-6


def total_current(currents) -> float:
    """sum |I|, in A."""
    return float(np.sum(np.abs(np.asarray(currents, dtype=float))))


def within(currents, cap) -> bool:
    return cap is None or cap <= 0 or total_current(currents) <= float(cap) + TOL_A


def l1_capped_minimize(fun_grad, x0, bounds, capped, cap, maxiter: int = 1000):
    """Minimise fun(x) over box `bounds` with sum |x[capped]| <= cap.

    fun_grad : x -> (value, gradient), the same callable L-BFGS-B was given with jac=True
    x0       : a starting point (any; it is pulled inside the box and the cap first)
    bounds   : list of (lo, hi) per variable; the capped ones must satisfy lo <= 0 <= hi
    capped   : indices of the variables the cap applies to (the coil currents)
    Returns (x, scipy result).
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    capped = np.asarray(capped, dtype=int)
    free = np.setdiff1d(np.arange(n), capped)
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    if np.any(lo[capped] > 0) or np.any(hi[capped] < 0):
        raise ValueError("capped variables need lo <= 0 <= hi")

    # Start inside: clip to the box, then shrink the capped block onto the cap.
    x0 = np.clip(x0, lo, hi)
    t = np.abs(x0[capped]).sum()
    if t > cap:
        x0[capped] *= cap / t
    p0, m0 = np.maximum(x0[capped], 0), np.maximum(-x0[capped], 0)
    z0 = np.concatenate([x0[free], p0, m0])
    k = capped.size

    def unpack(z):
        x = np.empty(n)
        x[free] = z[:free.size]
        x[capped] = z[free.size:free.size + k] - z[free.size + k:]
        return x

    def fz(z):
        v, g = fun_grad(unpack(z))
        g = np.asarray(g, float)
        return v, np.concatenate([g[free], g[capped], -g[capped]])

    zb = ([(lo[i], hi[i]) for i in free] + [(0.0, hi[i]) for i in capped] + [(0.0, -lo[i]) for i in capped])
    A = np.concatenate([np.zeros(free.size), np.ones(2 * k)])
    cons = [{"type": "ineq", "fun": lambda z: cap - A @ z, "jac": lambda z: -A}]
    res = minimize(fz, z0, jac=True, bounds=zb, constraints=cons, method="SLSQP",
                   options={"maxiter": maxiter, "ftol": 1e-14})
    x = unpack(res.x)
    # SLSQP can end a hair outside; put it back on the cap rather than report a breach of round-off size.
    t = np.abs(x[capped]).sum()
    if t > cap:
        x[capped] *= cap / t
    return np.clip(x, lo, hi), res
