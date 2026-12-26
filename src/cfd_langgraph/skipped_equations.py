"""Finds equations a solver writes a line for but does not solve.

OpenFOAM leaves an equation as it is when its starting error is already below
the tolerance in system/fvSolution ("No Iterations 0"). At a very small time
step that can hold on every step: on pitching_wing_rans_vs_iddes_20261214 a
tolerance of 1e-05 left nuTilda untouched in 99.9% of the steps, so every run
carried a frozen turbulence field while its forces looked healthy, and 680
node-hours went by before anyone saw it.

A flow that has truly settled also stops needing iterations. It is told apart
by the pressure equation: here the flow still changes (its starting error
stays above ``FLOW_CHANGING``) while the skipped field does not.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

WINDOW = 100          # the latest solves of each field that are judged
MIN_SOLVES = 200      # fewer than this says nothing yet
SKIPPED = 0.95
FLOW_CHANGING = 1e-3
TAIL_BYTES = 4_000_000

# One line per field: name, solves seen, of the latest WINDOW those skipped,
# and the largest starting error among them.
AWK = (
    '/Solving for / { f=""; r=""; it=""; '
    'for (i=1;i<NF;i++) { if ($i=="for" && f=="") f=$(i+1); if ($i=="Initial") r=$(i+3); '
    'if ($i=="Iterations") it=$(i+1) } sub(",","",f); sub(",","",r); '
    'if (f=="" || r=="" || it=="") next; k=n[f]++%' + str(WINDOW) + '; s[f,k]=(it+0==0); e[f,k]=r+0 } '
    'END { for (f in n) { m=n[f]<' + str(WINDOW) + '?n[f]:' + str(WINDOW) + '; a=0; b=0; '
    'for (k=0;k<m;k++) { a+=s[f,k]; if (e[f,k]>b) b=e[f,k] } print f, n[f], a/m, b } }')


def command(log: str) -> str:
    """Shell command that prints the table for one log (a quoted path)."""
    return f"tail -c {TAIL_BYTES} {log} | LC_ALL=C awk '{AWK}'"


def not_solved(table: str) -> List[str]:
    """The fields of one log that are being skipped while the flow changes."""
    rows: Dict[str, Tuple[int, float, float]] = {}
    for line in table.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            rows[parts[0]] = (int(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError:
            continue
    pressure = [v[2] for f, v in rows.items() if f.split(".")[0] in ("p", "p_rgh", "pd")]
    if not pressure or max(pressure) <= FLOW_CHANGING:
        return []
    skipped = {f for f, (n, share, worst) in rows.items()
               if n >= MIN_SOLVES and share >= SKIPPED and worst > 0}
    # One velocity component may have nothing to solve (a 2-D or symmetric
    # flow), and the pressure step updates it anyway; all of them may not.
    velocity = {f for f in rows if f.split(".")[0] in ("Ux", "Uy", "Uz")}
    if not velocity <= skipped:
        skipped -= velocity
    return sorted(f for f in skipped if f.split(".")[0] not in ("p", "p_rgh", "pd", "pcorr", "pcorrFinal"))


def advice(fields: List[str], log: str) -> str:
    return (f"{log}: the equation for {', '.join(fields)} is not being solved. In the latest {WINDOW} solves the "
            "solver did 0 iterations because the starting error was already below the tolerance in "
            "system/fvSolution, so the field stays as it was while the flow goes on changing. The results are not "
            "those of the chosen model. Lower that field's tolerance well below its starting error and give it "
            "minIter 1 (the Final entry too), then run again from a time before the field stopped changing.")


def check_case(case_dir: Path) -> List[str]:
    """What to say about the logs of a case solved on this machine."""
    out: List[str] = []
    for log in sorted(Path(case_dir).glob("log.*")):
        if not log.is_file():
            continue
        try:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - TAIL_BYTES))
                text = stream.read()
            if b"Solving for " not in text:
                continue
            done = subprocess.run(["awk", AWK], input=text, capture_output=True, timeout=60,
                                  env={"LC_ALL": "C", "PATH": "/usr/bin:/bin:/usr/local/bin"})
        except (OSError, subprocess.SubprocessError):
            continue
        fields = not_solved(done.stdout.decode(errors="replace"))
        if fields:
            out.append(advice(fields, log.name))
    return out


def messages_off(control_dict: str) -> bool:
    """Whether a controlDict switches off the lines this check reads."""
    tokens: List[str] = []
    for line in control_dict.splitlines():
        tokens += line.split("//")[0].replace(";", " ; ").split()
    return any(a.lower() == "solverperformance" and b == "0" for a, b in zip(tokens, tokens[1:]))


MESSAGES_OFF = ("switches off the solver's messages (DebugSwitches { SolverPerformance 0; }), so nobody could see "
                "an equation that is not being solved. Set SolverPerformance 1 or remove the entry")
