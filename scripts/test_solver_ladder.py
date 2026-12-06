"""The manufactured-solution check, step 3 of the solver test ladder
(cfd_langgraph.solver_ladder): the source term, the order of accuracy and
the verdict. With --openfoam it also runs OpenFOAM and shows that the check
passes two correct set-ups and fails a first-order scheme and a wrong source.

Run: python scripts/test_solver_ladder.py
     python scripts/test_solver_ladder.py --openfoam /opt/openfoam10   (runs OpenFOAM, several minutes)
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import sympy as sp  # noqa: E402

from cfd_langgraph import solver_ladder as ladder  # noqa: E402

H = [1 / 16, 1 / 32, 1 / 64, 1 / 128]


SINE = sp.sin(sp.pi * ladder.X) * sp.sin(sp.pi * ladder.Y)


def test_source_pure_diffusion() -> None:
    s = ladder.manufactured_source(SINE, velocity=(0, 0), diffusivity=0.1)
    assert sp.simplify(s - 2 * sp.pi ** 2 * sp.Rational(1, 10) * SINE) == 0, s


def test_wrong_operator_changes_the_source() -> None:
    # With a plain sine product a direction-dependent wrong operator gives the
    # same source as the right one, so no run could catch it; with the tilted
    # default field it gives a different source.
    same = (ladder.manufactured_source(SINE, diffusivity=(0.15, 0.05))
            - ladder.manufactured_source(SINE, diffusivity=0.1))
    assert sp.simplify(same) == 0, same
    differs = (ladder.manufactured_source(diffusivity=(0.15, 0.05))
               - ladder.manufactured_source(diffusivity=0.1))
    assert abs(float(differs.subs({ladder.X: 0.3, ladder.Y: 0.7}))) > 1e-3, differs


def test_source_with_convection() -> None:
    s = ladder.manufactured_source(SINE, velocity=(1.0, 0.5), diffusivity=0.1)
    x, y, pi = 0.3, 0.7, math.pi
    hand = (1.0 * pi * math.cos(pi * x) * math.sin(pi * y)
            + 0.5 * pi * math.sin(pi * x) * math.cos(pi * y)
            + 2 * pi ** 2 * 0.1 * math.sin(pi * x) * math.sin(pi * y))
    got = float(s.subs({ladder.X: x, ladder.Y: y}))
    assert abs(got - hand) < 1e-12, (got, hand)


def test_source_cpp() -> None:
    code = ladder.source_cpp(ladder.manufactured_source(velocity=(1.0, 0.5), diffusivity=0.1))
    assert "M_PI" not in code and "pi" in code and "x" in code and "y" in code, code


def test_orders_from_made_up_errors() -> None:
    second = ladder.observed_orders(H, [3.0 * h ** 2 for h in H])
    first = ladder.observed_orders(H, [3.0 * h for h in H])
    assert all(abs(o - 2) < 1e-9 for o in second), second
    assert all(abs(o - 1) < 1e-9 for o in first), first
    assert abs(ladder.fitted_order(H, [3.0 * h ** 2 for h in H]) - 2) < 1e-9


def test_verdict() -> None:
    assert ladder.verdict(H, [3.0 * h ** 2 for h in H])["passed"]
    assert not ladder.verdict(H, [3.0 * h for h in H])["passed"]
    stalled = ladder.verdict(H, [0.025 + h ** 2 for h in H])
    assert not stalled["passed"] and stalled["finest_order"] < 0.1, stalled
    rising = ladder.verdict(H, [1e-3, 5e-4, 6e-4, 1e-4])
    assert not rising["passed"] and "does not fall" in rising["reason"], rising
    # The coarsest pair is not judged: a slow start with a clean finish passes.
    assert ladder.verdict(H, [1e-3, 6e-4, 1.5e-4, 3.75e-5])["passed"]
    # One clean pair is not enough: the two finest pairs are judged.
    assert not ladder.verdict(H, [4e-3, 2e-3, 1e-3, 2.5e-4])["passed"]
    # Much faster than the design order is a sign of cancelling errors.
    fast = ladder.verdict(H, [1e-3, 2.5e-4, 3e-5, 7.5e-6])
    assert not fast["passed"] and "cancelling" in fast["reason"], fast
    # Errors that are not finite numbers fail; they do not crash the verdict.
    for bad in ([1e-3, float("nan"), 1e-4, 2.5e-5], [float("inf"), 1e-3, 2.5e-4, 6.25e-5],
                [1e-3, 2.5e-4, 6.25e-5, float("inf")]):
        assert not ladder.verdict(H, bad)["passed"], bad


def test_l2_error() -> None:
    assert abs(ladder.l2_error([1.0, 3.0], [0.0, 0.0], [1.0, 1.0]) - math.sqrt(5.0)) < 1e-12
    assert abs(ladder.l2_error([1.0, 3.0], [0.0, 0.0], [3.0, 1.0]) - math.sqrt(3.0)) < 1e-12


SECOND, FIRST, STALLS = (1.7, 2.3), (0.7, 1.3), (-0.3, 0.3)
# (solver, div scheme, source scale, operator the source is made for,
#  should pass, range the finest order must fall in, what it shows)
OPENFOAM_CASES = [
    ("laplacianFoam", "Gauss linear", 1.0, None, True, SECOND, "correct code passes"),
    ("scalarTransportFoam", "Gauss linear", 1.0, None, True, SECOND, "correct code passes, with convection"),
    ("scalarTransportFoam", "Gauss linearUpwind grad(T)", 1.0, None, True, SECOND,
     "a second-order scheme with an explicit correction passes once iterated"),
    ("scalarTransportFoam", "Gauss upwind", 1.0, None, False, FIRST, "a first-order scheme is caught"),
    ("scalarTransportFoam", "Gauss linear", 1.05, None, False, STALLS, "a 5 % wrong source is caught"),
    ("laplacianFoam", "Gauss linear", 1.0, (0.15, 0.05), False, STALLS,
     "an operator other than the one claimed is caught"),
]


def openfoam_tests(openfoam: str) -> int:
    import ladder_mms
    from cfd_langgraph.openfoam_version import get_profile

    profile = get_profile(openfoam)
    if (profile.get("fork"), str(profile.get("version"))) not in ladder_mms.SUPPORTED:
        print(f"[SKIP] OpenFOAM cases: {profile.get('label') or openfoam} is not supported yet")
        return 0
    failed = 0
    for solver, div, scale, claimed, should_pass, (lo, hi), what in OPENFOAM_CASES:
        label = f"{solver}, {div}, source x{scale}" + (f" for D={claimed}" if claimed else "")
        try:
            with tempfile.TemporaryDirectory(prefix="ladder_mms_") as tmp:
                r = ladder_mms.run_mms(solver, openfoam, Path(tmp), div=div, source_scale=scale,
                                       source_diffusivity=claimed)
        except Exception as exc:  # a case that does not run is a failed test, not a crash
            failed += 1
            print(f"FAIL {label}: did not run: {str(exc)[-600:]}")
            continue
        # Not only the verdict: the failure must happen for the claimed reason
        # (a first-order rate, or an error that stalls), with finite errors.
        ok = (r["passed"] == should_pass and all(math.isfinite(row["error"]) for row in r["rows"])
              and lo <= r["finest_order"] <= hi)
        failed += not ok
        orders = " ".join(f"{o:.2f}" for o in r["orders"])
        print(f"{'ok  ' if ok else 'FAIL'} {label}: orders {orders} -> {'pass' if r['passed'] else 'fail'}"
              f" ({what}; finest error {r['rows'][-1]['error']:.2e})")
    # A program that cannot be started is a case that did not run (exit 2), not
    # an accuracy failure (exit 1).
    import contextlib
    import io

    def missing_program(*args, **kwargs):
        raise FileNotFoundError("postProcess: not found")
    real_run, ladder_mms.run_mms = ladder_mms.run_mms, missing_program
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code = ladder_mms.main(["--solver", "laplacianFoam", "--openfoam", openfoam])
    finally:
        ladder_mms.run_mms = real_run
    failed += code != 2
    print(f"{'ok  ' if code == 2 else 'FAIL'} a program that cannot be started: exit {code} (2 = did not run)")
    return failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--openfoam", help="also run the OpenFOAM cases with this installation (several minutes)")
    args = ap.parse_args()
    tests = [test_source_pure_diffusion, test_wrong_operator_changes_the_source, test_source_with_convection,
             test_source_cpp,
             test_orders_from_made_up_errors, test_verdict, test_l2_error]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
    if args.openfoam:
        failed += openfoam_tests(args.openfoam)
    else:
        print("[SKIP] OpenFOAM cases: pass --openfoam <installation> to run them")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
