"""Manufactured-solution check, step 3 of the solver test ladder
(cfd_langgraph.solver_ladder), on a stock OpenFOAM solver.

For each mesh it writes a steady 2D case on the unit square, adds the
manufactured source through OpenFOAM's coded fvModel (the solver is not
changed), iterates it until the equation is solved, and measures the error
against the exact field. The verdict is the observed order of accuracy on
the finest meshes.

Supported for now: openfoam.org 10 with laplacianFoam and
scalarTransportFoam, the only installation this was tested on.

Run:  python scripts/ladder_mms.py --solver scalarTransportFoam --div "Gauss linear" --openfoam /opt/openfoam10
Exit: 0 pass, 1 fail, 2 not supported or a case did not run.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cfd_langgraph import solver_ladder as ladder  # noqa: E402

SUPPORTED = {("openfoam.org", "10"): ("laplacianFoam", "scalarTransportFoam")}
CONVECTS = {"scalarTransportFoam"}
MESHES = (16, 32, 64, 128)
DIFFUSIVITY = 0.1
# Cell Peclet number |U| h / D is 0.70 on the coarsest mesh, so central
# differencing of the convection term stays smooth.
VELOCITY = (1.0, 0.5)
# Each case is iterated until its equation is solved (residual below
# RESIDUAL), so schemes with an explicit correction, such as linearUpwind,
# are judged on their converged answer and not on a first sweep.
MAX_ITERATIONS = 200
RESIDUAL = 1e-10


def _foam(cls: str, obj: str, body: str) -> str:
    return ("FoamFile\n{\n    format      ascii;\n"
            f"    class       {cls};\n    object      {obj};\n}}\n\n{body}")


def case_files(solver: str, n: int, div: str, source_code: str, diffusivity: float,
               velocity: Tuple[float, float], source_scale: float = 1.0) -> Dict[str, str]:
    """The files of one case, by path relative to the case folder."""
    ux, uy = velocity
    fv_models = (
        "mmsSource\n{\n    type            coded;\n    selectionMode   all;\n    field           T;\n\n"
        "    codeInclude\n    #{\n        #include \"mathematicalConstants.H\"\n    #};\n\n"
        "    codeAddSup\n    #{\n"
        "        const scalar pi = constant::mathematical::pi;\n"
        "        const vectorField& C = mesh().C();\n"
        "        const scalarField& V = mesh().V();\n"
        "        scalarField& Su = eqn.source();\n"
        "        forAll(C, i)\n        {\n"
        "            const scalar x = C[i].x();\n"
        "            const scalar y = C[i].y();\n"
        f"            Su[i] -= {source_scale!r}*({source_code})*V[i];\n"
        "        }\n    #};\n}\n")
    files = {
        "system/blockMeshDict": _foam("dictionary", "blockMeshDict", f"""convertToMeters 1;

vertices
(
    (0 0 0) (1 0 0) (1 1 0) (0 1 0)
    (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1)
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading (1 1 1)
);

boundary
(
    walls
    {{
        type patch;
        faces ((0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2));
    }}
    frontAndBack
    {{
        type empty;
        faces ((0 3 2 1) (4 5 6 7));
    }}
);
"""),
        "system/controlDict": _foam("dictionary", "controlDict", f"""application     {solver};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {MAX_ITERATIONS};
deltaT          1;
writeControl    timeStep;
writeInterval   {MAX_ITERATIONS};
purgeWrite      0;
writeFormat     ascii;
writePrecision  17;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;
"""),
        "system/fvSchemes": _foam("dictionary", "fvSchemes", f"""ddtSchemes {{ default steadyState; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{ default none; div(phi,T) {div}; }}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
"""),
        "system/fvSolution": _foam("dictionary", "fvSolution", f"""solvers
{{
    T {{ solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; maxIter 1000; }}
}}
SIMPLE
{{
    nNonOrthogonalCorrectors 0;
    residualControl {{ T {RESIDUAL!r}; }}
}}
"""),
        "constant/physicalProperties": _foam("dictionary", "physicalProperties",
                                             f"DT              DT [0 2 -1 0 0 0 0] {diffusivity!r};\n"),
        "constant/fvModels": _foam("dictionary", "fvModels", fv_models),
        "0/T": _foam("volScalarField", "T", """dimensions      [0 0 0 1 0 0 0];
internalField   uniform 0;
boundaryField
{
    walls { type fixedValue; value uniform 0; }
    frontAndBack { type empty; }
}
"""),
    }
    if solver in CONVECTS:
        files["0/U"] = _foam("volVectorField", "U", f"""dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({ux!r} {uy!r} 0);
boundaryField
{{
    walls {{ type fixedValue; value uniform ({ux!r} {uy!r} 0); }}
    frontAndBack {{ type empty; }}
}}
""")
    return files


_LIST = re.compile(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(")
_UNIFORM = re.compile(r"internalField\s+uniform\s+([^;]+);")


def read_internal_field(path: Path, n_cells: Optional[int] = None) -> List[Any]:
    """Cell values of an ASCII field file: floats, or tuples for vectors. A
    uniform field (OpenFOAM writes one when all values are equal) needs
    ``n_cells``."""
    text = path.read_text()
    m = _LIST.search(text)
    if m:
        kind, n, start = m.group(1), int(m.group(2)), m.end()
        if kind == "scalar":
            values: List[Any] = [float(t) for t in text[start:text.index(")", start)].split()]
        else:
            values = [tuple(float(t) for t in g.split())
                      for g in re.findall(r"\(([^()]*)\)", text[start:])[:n]]
        if len(values) != n:
            raise ValueError(f"{path}: expected {n} values, read {len(values)}")
        return values
    m = _UNIFORM.search(text)
    if m and n_cells:
        raw = m.group(1).strip()
        value = tuple(float(t) for t in raw.strip("()").split()) if raw.startswith("(") else float(raw)
        return [value] * n_cells
    raise ValueError(f"cannot read the internalField of {path}")


def _run(cmd: List[str], case: Path, env: Dict[str, str], timeout: int) -> None:
    proc = subprocess.run(cmd, cwd=str(case), env=env, capture_output=True, text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    (case / ("log." + ".".join(c for c in cmd if not c.startswith("-")))).write_text(out)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {proc.returncode} in {case}:\n{out[-1500:]}")


def _latest_time(case: Path) -> Path:
    def number(name: str) -> Optional[float]:
        try:
            return float(name)
        except ValueError:
            return None
    times = [d for d in case.iterdir() if d.is_dir() and number(d.name) is not None]
    return max(times, key=lambda d: float(d.name))


def run_mms(solver: str, openfoam_path: str, work_dir: Path, meshes: Sequence[int] = MESHES,
            div: str = "Gauss linear", diffusivity: float = DIFFUSIVITY,
            velocity: Tuple[float, float] = VELOCITY, source_scale: float = 1.0,
            source_diffusivity: Optional[Union[float, Tuple[float, float]]] = None,
            timeout: int = 1800) -> Dict[str, Any]:
    """Run the check on each mesh in ``work_dir`` and judge it.
    ``source_scale`` other than 1, or a ``source_diffusivity`` other than
    the solver's own, makes the source for a different equation than the one
    the solver solves; the tests use them to show that the check catches a
    solver whose equation is not the one claimed. Its programs run on the
    host, so it is refused in a folder of a study exposed to solver code
    nobody reviewed (cfd_langgraph.case_sandbox)."""
    from cfd_langgraph import case_sandbox
    from cfd_langgraph.foam_native.openfoam_env import resolve_openfoam_env

    why = case_sandbox.marked(Path(work_dir))
    if why:
        raise case_sandbox.Refused(f"the accuracy check does not run there: {why}")
    if solver not in CONVECTS:
        velocity = (0.0, 0.0)
    claimed = diffusivity if source_diffusivity is None else source_diffusivity
    code = ladder.source_cpp(ladder.manufactured_source(velocity=velocity, diffusivity=claimed))
    env = dict(resolve_openfoam_env(openfoam_path))
    rows: List[Dict[str, Any]] = []
    compiled: Optional[Path] = None
    for n in meshes:
        case = Path(work_dir) / f"{solver}_{n}"
        if case.exists():
            raise RuntimeError(f"{case} already exists; not overwriting it (use an empty --work-dir)")
        for rel, text in case_files(solver, n, div, code, diffusivity, velocity, source_scale).items():
            (case / rel).parent.mkdir(parents=True, exist_ok=True)
            (case / rel).write_text(text)
        if compiled is not None:
            # Same source code on every mesh: reuse the library the first
            # case compiled instead of compiling it again.
            shutil.copytree(compiled, case / "dynamicCode")
        start = time.time()
        for cmd in (["blockMesh"], [solver], ["postProcess", "-func", "writeCellCentres", "-latestTime"],
                    ["postProcess", "-func", "writeCellVolumes", "-latestTime"]):
            _run(cmd, case, env, timeout)
        if compiled is None and (case / "dynamicCode").is_dir():
            compiled = case / "dynamicCode"
        converged = re.search(r"solution converged in (\d+) iterations", (case / f"log.{solver}").read_text())
        if not converged:
            raise RuntimeError(f"{solver} did not reach a residual of {RESIDUAL:g} in {MAX_ITERATIONS} "
                               f"iterations on the {n}x{n} mesh (see {case}/log.{solver})")
        latest = _latest_time(case)
        # Centres first: they are never uniform, and give the cell count a
        # uniform T (a solver that ignores the source) needs.
        centres = read_internal_field(latest / "C")
        values = read_internal_field(latest / "T", len(centres))
        volumes = read_internal_field(latest / "V", len(centres))
        rows.append({"n": n, "cells": len(values), "h": 1.0 / n, "iterations": int(converged.group(1)),
                     "error": ladder.l2_error(values, ladder.exact_values(centres), volumes),
                     "seconds": round(time.time() - start, 1)})
    result = ladder.verdict([r["h"] for r in rows], [r["error"] for r in rows])
    for row, order in zip(rows[1:], result["orders"]):
        row["order"] = order
    return {"solver": solver, "div": div if solver in CONVECTS else None, "diffusivity": diffusivity,
            "velocity": list(velocity), "source_scale": source_scale, "source_diffusivity": claimed,
            "source": code, "rows": rows, **result}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Manufactured-solution check of a stock OpenFOAM solver.")
    ap.add_argument("--solver", required=True, help="laplacianFoam or scalarTransportFoam")
    ap.add_argument("--openfoam", required=True, help="the OpenFOAM installation, e.g. /opt/openfoam10")
    ap.add_argument("--div", default="Gauss linear", help="scheme for div(phi,T) (scalarTransportFoam)")
    ap.add_argument("--meshes", type=int, nargs="+", default=list(MESHES), help="cells per side")
    ap.add_argument("--work-dir", help="keep the cases here (default: a temporary folder, removed after)")
    args = ap.parse_args(argv)

    from cfd_langgraph.openfoam_version import get_profile

    profile = get_profile(args.openfoam)
    if not profile.get("ok"):
        print(json.dumps({"passed": False, "error": profile.get("error")}))
        return 2
    allowed = SUPPORTED.get((profile.get("fork"), str(profile.get("version"))), ())
    if args.solver not in allowed:
        tested = ", ".join(f"{s} on {f} {v}" for (f, v), ss in SUPPORTED.items() for s in ss)
        print(json.dumps({"passed": False, "error": f"not supported yet: {args.solver} on "
                          f"{profile.get('label')} (tested: {tested})"}))
        return 2
    try:
        if args.work_dir:
            result = run_mms(args.solver, args.openfoam, Path(args.work_dir), args.meshes, args.div)
        else:
            with tempfile.TemporaryDirectory(prefix="ladder_mms_") as tmp:
                result = run_mms(args.solver, args.openfoam, Path(tmp), args.meshes, args.div)
    # OSError too: a program the installation lacks or a folder that cannot be
    # written is a case that did not run (2), not an accuracy failure (1).
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"passed": False, "error": str(exc)[-2000:]}))
        return 2

    print(f"{'cells':>7} {'h':>9} {'error':>11} {'order':>6} {'seconds':>8}")
    for r in result["rows"]:
        order = f"{r['order']:.2f}" if "order" in r else "-"
        print(f"{r['cells']:>7} {r['h']:>9.5f} {r['error']:>11.3e} {order:>6} {r['seconds']:>8}")
    print(f"verdict: {'PASS' if result['passed'] else 'FAIL'}: {result['reason']}")
    print(f"METRIC mms_finest_order: {result['finest_order']:.4f}")
    print(f"METRIC mms_finest_error: {result['rows'][-1]['error']:.6e}")
    print(json.dumps(result, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
