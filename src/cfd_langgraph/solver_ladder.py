"""Generic tests for a solver that adds new physics: the solver test ladder.

A solver the framework did not ship (a third-party one, or one an agent
writes) is trusted only as far as the tests it passes. The ladder is the
same for any physics and goes from cheap to expensive:

1. it builds and runs on the installed OpenFOAM (scripts/shelf_install.py);
2. with its new physics switched off, it matches the solver it extends;
3. manufactured solution: it solves the equations it claims, at the order
   of accuracy its schemes promise;
4. conserved quantities balance and bounded fields stay in their bounds;
5. its result converges with the mesh;
6. a standard case agrees with a reference that does not come from the
   solver (solvers/<name>/checks.py).

This module is step 3, without OpenFOAM: the source term that makes a
smooth field an exact solution, the error of a computed field, the observed
order of accuracy over a series of meshes, and the verdict.
scripts/ladder_mms.py runs the cases. Code gives the verdict; nothing here
asks a model.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple, Union

import sympy as sp

# A scheme of design order p cuts the error by 2**p when the cells are
# halved. Pass: on each of the JUDGED_PAIRS finest pairs of meshes the
# measured order is within ORDER_SLACK of DESIGN_ORDER. Coarser pairs are
# reported, not judged: coarse meshes may not show the clean rate yet. An
# order well above the design order is not a bonus but a sign that errors
# cancel, so it fails too. A pass is evidence over the meshes tested, not a
# proof that the code is right.
DESIGN_ORDER = 2.0
ORDER_SLACK = 0.3
JUDGED_PAIRS = 2

X, Y = sp.symbols("x y", real=True)
# Smooth, and zero on every wall of the unit square, so a case needs only
# plain fixedValue 0 boundaries. The exponential tilt matters: with a plain
# sine product T_xx = T_yy = -pi^2 T, so a wrong operator such as
# 0.15 T_xx + 0.05 T_yy gives the same source as 0.1 (T_xx + T_yy) and
# passes, and a slightly wrong source can cancel the discretisation error.
# Here the x and y derivatives differ and are not proportional to T.
EXACT = sp.sin(sp.pi * X) * sp.sin(sp.pi * Y) * sp.exp(X / 2 + Y / 4)


def manufactured_source(exact: sp.Expr = EXACT, velocity: Tuple[float, float] = (0.0, 0.0),
                        diffusivity: Union[float, Tuple[float, float]] = 1.0) -> sp.Expr:
    """The source S that makes ``exact`` the solution of the steady
    convection-diffusion equation  U . grad(T) - D laplacian(T) = S,  for a
    uniform velocity U (so div(U T) = U . grad(T)) and a constant D. With
    U = 0 this is the steady diffusion equation. A pair (Dx, Dy) gives the
    source of the direction-dependent operator -(Dx T_xx + Dy T_yy); the
    tests use it to stand for a solver whose operator differs from the one
    claimed."""
    ux, uy = (sp.nsimplify(v) for v in velocity)
    pair = diffusivity if isinstance(diffusivity, (tuple, list)) else (diffusivity, diffusivity)
    dx, dy = (sp.nsimplify(v) for v in pair)
    s = (ux * sp.diff(exact, X) + uy * sp.diff(exact, Y)
         - dx * sp.diff(exact, X, 2) - dy * sp.diff(exact, Y, 2))
    return sp.simplify(s)


def source_cpp(expr: sp.Expr) -> str:
    """C++ for ``expr`` at a cell centre, for OpenFOAM's coded fvModel. The
    code it goes into defines the scalars x, y and pi (M_PI is not defined
    under strict C++)."""
    return sp.ccode(expr.subs(sp.pi, sp.Symbol("pi")))


def exact_values(points: Sequence[Sequence[float]], exact: sp.Expr = EXACT) -> List[float]:
    """``exact`` at each point (x, y[, z])."""
    f = sp.lambdify((X, Y), exact, "math")
    return [float(f(p[0], p[1])) for p in points]


def l2_error(values: Sequence[float], exact: Sequence[float], volumes: Sequence[float]) -> float:
    """Volume-weighted root-mean-square of ``values - exact``."""
    if not values or not len(values) == len(exact) == len(volumes):
        raise ValueError(f"field lengths differ or are zero: {len(values)}, {len(exact)}, {len(volumes)}")
    total = math.fsum(volumes)
    return math.sqrt(math.fsum(v * (a - b) ** 2 for a, b, v in zip(values, exact, volumes)) / total)


def observed_orders(h: Sequence[float], errors: Sequence[float]) -> List[float]:
    """The order between each pair of successive meshes,
    log(e_coarse / e_fine) / log(h_coarse / h_fine); NaN where an error is
    zero or not a finite number."""
    def usable(e: float) -> bool:
        return math.isfinite(e) and e > 0
    return [math.log(errors[i] / errors[i + 1]) / math.log(h[i] / h[i + 1])
            if usable(errors[i]) and usable(errors[i + 1]) else float("nan")
            for i in range(len(errors) - 1)]


def fitted_order(h: Sequence[float], errors: Sequence[float]) -> float:
    """Least-squares slope of log(error) against log(h), over all meshes."""
    pts = [(math.log(a), math.log(b)) for a, b in zip(h, errors) if a > 0 and math.isfinite(b) and b > 0]
    if len(pts) < 2:
        return float("nan")
    mx = math.fsum(p[0] for p in pts) / len(pts)
    my = math.fsum(p[1] for p in pts) / len(pts)
    return (math.fsum((p[0] - mx) * (p[1] - my) for p in pts)
            / math.fsum((p[0] - mx) ** 2 for p in pts))


def verdict(h: Sequence[float], errors: Sequence[float], design_order: float = DESIGN_ORDER,
            slack: float = ORDER_SLACK, judged_pairs: int = JUDGED_PAIRS) -> Dict[str, Any]:
    """Pass when every error is a finite number, the error falls on every
    refinement, and on each of the ``judged_pairs`` finest pairs of meshes
    the order is within ``slack`` of ``design_order``."""
    if len(h) != len(errors) or len(errors) < judged_pairs + 1:
        raise ValueError(f"need as many mesh sizes as errors, and at least {judged_pairs + 1} meshes")
    if any(b >= a for a, b in zip(h, h[1:])):
        raise ValueError("mesh sizes must get smaller")
    orders = observed_orders(h, errors)
    judged = orders[-judged_pairs:]
    low, high = design_order - slack, design_order + slack
    passed = False
    if not all(math.isfinite(e) for e in errors):
        reason = "an error is not a finite number"
    elif not all(b < a for a, b in zip(errors, errors[1:])):
        reason = "the error does not fall on every refinement"
    elif not all(math.isfinite(o) for o in judged):
        reason = ("the error is zero, so no order can be measured; use an exact solution "
                  "the schemes cannot represent")
    elif min(judged) < low:
        reason = (f"order {min(judged):.2f} on the finest meshes, below the {low:.2f} required "
                  f"(design order {design_order:g})")
    elif max(judged) > high:
        reason = (f"order {max(judged):.2f} on the finest meshes, above {high:.2f}: faster than the "
                  f"design order {design_order:g}, so errors may be cancelling")
    else:
        passed = True
        reason = (f"orders {', '.join(f'{o:.2f}' for o in judged)} on the finest meshes "
                  f"({low:.2f} to {high:.2f} required, design order {design_order:g})")
    return {"passed": passed, "reason": reason, "orders": orders, "judged_orders": judged,
            "finest_order": orders[-1], "fitted_order": fitted_order(h, errors),
            "required_order": [low, high], "design_order": design_order}
