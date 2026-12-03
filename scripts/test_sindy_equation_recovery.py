#!/usr/bin/env python3
"""Equation discovery from data: pysindy is installed, and it recovers a known PDE.

A fitted-model candidate that looks for a governing equation needs more than
generic sparse regression (scikit-learn's Lasso): candidate terms built from
derivatives of the data, the derivatives themselves, and a thresholded fit
that returns a readable equation. pysindy does all of that, and the candidate
brief forbids installing a package at run time ("do not install, upgrade, or
vendor anything"). So pysindy is a requirement, and the environment probe must
name it, or the agent is told it is absent.

No OpenFOAM, no LLM calls:
  1. requirements.txt, pyproject.toml and the environment probe in
     scripts/surrogate_agentic.py all list pysindy;
  2. PDE-FIND recovers viscous Burgers, u_t = -u u_x + nu u_xx with nu = 0.1,
     from a field simulated here: exactly those two terms, each coefficient
     within 2 %. (Measured with pysindy 2.1.0: -1.0010 and 0.1002, the same
     two terms for every threshold from 0.5 to 2.0; 0.3 s.)

Run: python scripts/test_sindy_equation_recovery.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILURES: list[str] = []


def check(name: str, cond: object, detail: str = "") -> None:
    if cond:
        print(f"[PASS] {name}")
    else:
        FAILURES.append(name)
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))


def test_pysindy_is_required_and_probed() -> None:
    # The probe list is read from the source, not imported, so this check needs none of the agent stack.
    tree = ast.parse((ROOT / "scripts" / "surrogate_agentic.py").read_text())
    probe = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_LIBRARY_PROBE_LIST" for t in node.targets)
    )
    check("the environment probe lists pysindy", "pysindy" in probe)
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    check("requirements.txt requires pysindy", any(line.strip().startswith("pysindy") for line in requirements))
    check("pyproject.toml requires pysindy", '"pysindy' in (ROOT / "pyproject.toml").read_text())


def _burgers(nu: float = 0.1, nx: int = 256, nt: int = 101, t_end: float = 10.0):
    """Viscous Burgers on the periodic domain [-8, 8): spectral derivatives in x, RK45 in time."""
    import numpy as np
    from scipy.integrate import solve_ivp

    x = np.linspace(-8.0, 8.0, nx, endpoint=False)
    k = 2 * np.pi * np.fft.fftfreq(nx, d=16.0 / nx)

    def rhs(_t, u):
        uh = np.fft.fft(u)
        return -u * np.real(np.fft.ifft(1j * k * uh)) + nu * np.real(np.fft.ifft(-(k ** 2) * uh))

    t = np.linspace(0.0, t_end, nt)
    u = solve_ivp(rhs, (0.0, t_end), np.exp(-(x + 2.0) ** 2), t_eval=t, rtol=1e-8, atol=1e-10).y
    return x, t, u


def test_pde_find_recovers_burgers() -> None:
    try:
        import pysindy as ps
    except ImportError:
        check("pysindy importable", False, detail="not installed: pip install -r requirements.txt")
        return
    x, t, u = _burgers()
    library = ps.PDELibrary(
        function_library=ps.PolynomialLibrary(degree=2, include_bias=False),
        derivative_order=2, spatial_grid=x, include_bias=True,
        differentiation_method=ps.FiniteDifference, diff_kwargs={"is_uniform": True, "periodic": True},
    )
    model = ps.SINDy(feature_library=library, optimizer=ps.STLSQ(threshold=1.0, alpha=1e-5, normalize_columns=True))
    model.fit(u[:, :, None], t=t[1] - t[0])
    found = {n: round(float(c), 4) for n, c in zip(model.get_feature_names(), model.coefficients()[0]) if c != 0}
    check("exactly the terms u u_x and u_xx", set(found) == {"x0x0_1", "x0_11"}, detail=f"found {found}")
    uux, uxx = found.get("x0x0_1", 0.0), found.get("x0_11", 0.0)
    check("u u_x coefficient within 2 % of -1", abs(uux + 1.0) < 0.02, detail=f"{uux:.4f}")
    check("u_xx coefficient within 2 % of 0.1", abs(uxx - 0.1) < 0.002, detail=f"{uxx:.4f}")


def main() -> int:
    for test in (test_pysindy_is_required_and_probed, test_pde_find_recovers_burgers):
        try:
            test()
        except Exception as exc:  # noqa: BLE001 — a raising test is a failing test
            check(test.__name__, False, detail=f"{type(exc).__name__}: {exc}")
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S): " + ", ".join(FAILURES))
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
