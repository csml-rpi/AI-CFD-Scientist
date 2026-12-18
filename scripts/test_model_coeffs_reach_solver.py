#!/usr/bin/env python3
"""Coefficients a case sets under <model>Coeffs reach the solver.

kOmegaSSTLM in OpenFOAM 10 builds its SST base without passing its own name,
so every coefficient is read from the RAS dictionary itself and anything under
kOmegaSSTLMCoeffs is ignored. On the SD7003 studies candidates set their
coefficients there and were scored on the defaults (one fit gave 5.159 at all
seven of its points; a ca1 sweep ran at ca1 2 throughout).

1. The echoed dictionary shows an ignored standard coefficient (detection).
2. A command run in the sandbox copies the block's entries to the RAS level,
   says so, and leaves values already there alone.
3. A serial launch from inside a script, after the script rewrote the file,
   gets the same copy from the solver wrapper.
4. The solver then runs with the case's value (a1 0.15), not the default 0.31.

Needs OpenFOAM 10 at /mnt/sda1/openfoam10 for 2-4.
Run: python scripts/test_model_coeffs_reach_solver.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cfd_langgraph import coeff_check as cc  # noqa: E402

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f": {detail}"))
    if not ok:
        FAILURES.append(label)


ECHO = """Selecting RAS turbulence model kOmegaSSTLM
RAS
{
    model           kOmegaSSTLM;
    kOmegaSSTLMCoeffs
    {
        a1              0.15;
        ca1             1.7;
    }
    printCoeffs     on;
    a1              0.31;
    b1              1;
}
"""
print("== 1. detection from the echoed dictionary")
found = cc.ignored_coefficients(ECHO)
check("a1 set to 0.15 but run at 0.31 is reported",
      found == [{"model": "kOmegaSSTLM", "coefficient": "a1", "set": "0.15", "used": "0.31"}], found)
check("a model whose Coeffs block is read reports nothing",
      cc.ignored_coefficients(ECHO.replace("    a1              0.31;\n", "")) == [])

MT = """FoamFile
{{
    format      ascii;
    class       dictionary;
    object      momentumTransport;
}}
simulationType RAS;
RAS
{{
    model           kOmegaSSTLM;
    turbulence      on;
    printCoeffs     on;
    {extra}
    kOmegaSSTLMCoeffs
    {{
        a1  0.15;
    }}
}}
"""
FOAM = Path("/mnt/sda1/openfoam10")
if not (FOAM / "etc" / "bashrc").is_file():
    print("OpenFOAM 10 not found; skipping 2-4")
else:
    import code_mod_agentic as m

    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp:
        run, starter = Path(tmp) / "run", Path(tmp) / "starter"
        case = run / "case"
        (case / "constant").mkdir(parents=True)
        starter.mkdir()
        (case / "constant" / "momentumTransport").write_text(MT.format(extra="b1 0.9;"))
        sb = m.Sandbox(run_dir=run, starter_case=starter, wm_project_dir=FOAM)

        print("== 2. a sandbox command")
        r = sb.run_bash("foamDictionary constant/momentumTransport -entry RAS/a1 -value", cwd=str(case))
        check("the RAS level now holds a1 0.15", r.get("stdout", "").strip() == "0.15", r)
        check("the agent is told what was copied", "a1 0.15" in (r.get("coefficients_note") or ""), r)
        r = sb.run_bash("foamDictionary constant/momentumTransport -entry RAS/b1 -value", cwd=str(case))
        check("a value already at the RAS level is left alone", r.get("stdout", "").strip() == "0.9", r)
        r = sb.run_bash("true", cwd=str(case))
        check("nothing is copied twice", not r.get("coefficients_note"), r)
        from cfd_langgraph.manager import tools as T

        ran = T._coefficients_run(case)
        check("the record reads the values the case runs with", ran.get("a1") == "0.15" and ran.get("b1") == "0.9", ran)

        print("== 3. a serial launch from a script, after the script rewrote the file")
        script = case / "sweep.sh"
        script.write_text(
            "cat > constant/momentumTransport <<'X'\n"
            + MT.format(extra="").replace("a1  0.15", "a1  0.2").replace("{{", "{").replace("}}", "}")
            + "X\nsimpleFoam -help >/dev/null 2>&1\n"
            "foamDictionary constant/momentumTransport -entry RAS/a1 -value\n")
        r = sb.run_bash("bash sweep.sh", cwd=str(case))
        check("the wrapper copied the new a1 before the solver started",
              r.get("stdout", "").strip().splitlines()[-1:] == ["0.2"], r)

    print("== 4. the solver runs with the case's value")
    import shutil
    import subprocess

    src = Path("/mnt/sda1/somasn_cfd_scientist_experiments/experiments_for_paper/framework_comparisons/"
               "sd7003lm_trial_1/arms/arbor/workspace/baseline")
    if not (src / "constant" / "polyMesh").is_dir():
        print("SD7003 baseline case not found; skipping 4")
    else:
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp:
            case = Path(tmp) / "case"
            case.mkdir()
            for d in ("0", "constant", "system"):
                shutil.copytree(src / d, case / d)
            bashrc = str(FOAM / "etc" / "bashrc")
            for args in (["system/controlDict", "-entry", "endTime", "-set", "1"],
                         ["system/controlDict", "-entry", "writeInterval", "-set", "1"],
                         ["system/controlDict", "-entry", "startFrom", "-set", "startTime"],
                         ["system/controlDict", "-entry", "functions", "-set", "{}"],
                         ["constant/momentumTransport", "-entry", "RAS/kOmegaSSTLMCoeffs", "-set", "{ a1 0.15; }"]):
                cc._foam_dictionary(args, bashrc, case)
            cc.mirror_model_coeffs(case, bashrc)
            out = subprocess.run(["bash", "-c", f". {bashrc} >/dev/null 2>&1 && simpleFoam"], cwd=case,
                                 capture_output=True, text=True, timeout=900).stdout
            echoed = cc.echoed_model_dicts(out)
            check("the solver ran with a1 0.15", bool(echoed) and echoed[0].get("a1") == "0.15",
                  echoed[0].get("a1") if echoed else "no echo")
            check("and nothing set is reported ignored", cc.ignored_coefficients(out) == [])

print()
print("FAILURES:", FAILURES if FAILURES else "none")
sys.exit(1 if FAILURES else 0)
