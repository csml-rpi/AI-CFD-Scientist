#!/usr/bin/env python3
"""An equation the solver skips is noticed; a settled or 2-D flow is not blamed,
and a user's message given to a helper agent reaches the main agent too.
(pitching_wing_rans_vs_iddes_20261214, 2026-12-26.)

Run: python scripts/test_skipped_equations.py
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cfd_langgraph import skipped_equations as S  # noqa: E402
from cfd_langgraph.cli import activity, repl  # noqa: E402
from cfd_langgraph.hpc import perlmutter as P  # noqa: E402


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        sys.exit(1)


def log(steps, fields):
    """fields: name -> (starting error, iterations), each a function of the step."""
    out = []
    for n in range(steps):
        out.append(f"Time = {n}s\n")
        out += [f"DILUPBiCG:  Solving for {f}, Initial residual = {r(n)}, Final residual = 1e-07, No Iterations {i(n)}"
                for f, (r, i) in fields.items()]
    return "\n".join(out)


def c(v):
    return lambda n: v


def said(steps, **fields):
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "log.pimpleFoam").write_text(log(steps, fields))
        return S.check_case(Path(tmp))


busy = {"Ux": (c(1e-4), c(1)), "Uy": (c(1e-4), c(1)), "p": (c(0.02), c(5))}
frozen = (c(6.3e-6), c(0))
r = said(300, **busy, nuTilda=frozen)
check(len(r) == 1 and "nuTilda" in r[0] and "Ux" not in r[0], "a skipped turbulence equation is noticed")
check("k" in said(600, **busy, k=(c(1e-6), lambda n: int(n < 300)))[0].split("for ")[1].split(" is")[0],
      "one that stops being solved partway is noticed")
check(not said(300, **busy, nuTilda=(c(1e-4), c(1))), "a solved equation is not")
check(not said(50, **busy, nuTilda=frozen), "a few steps say nothing yet")
check(not said(300, Ux=frozen, Uy=frozen, p=(c(1e-7), c(0)), k=frozen), "a settled flow is not blamed")
check(not said(300, Ux=frozen, Uy=(c(1e-4), c(1)), p=(c(0.02), c(5))), "one idle velocity component is not blamed")
check(not said(300, **busy, k=(c(0), c(0))), "a field that is zero is not blamed")
check(S.messages_off("DebugSwitches\n{\n  SolverPerformance 0;\n}") and not S.messages_off("// SolverPerformance 0;")
      and not S.messages_off("DebugSwitches { SolverPerformance 1; }"), "switched-off solver messages are seen")

cmds = "decomposePar -case a > log.d 2>&1\nsrun -n 4 pimpleFoam -parallel -case a > log.s 2>&1\npimpleFoam > log.t 2>&1"
check(P.solving_cases(cmds) == ["a", "."] and P._job_logs(cmds) == ["log.d", "log.s", "log.t"],
      "the folders solved in and the logs written are found")

import subprocess  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "log.s").write_text(log(300, {**busy, "nuTilda": frozen}))
    P.run_remote = lambda pm, cmd, limit_s=0: (
        lambda d: (d.returncode, d.stdout))(subprocess.run(["bash", "-c", cmd], capture_output=True, text=True))
    r = P._not_solved(None, {"commands": cmds}, tmp)
    check(len(r) == 1 and r[0].startswith("log.s") and "nuTilda" in r[0], "a Perlmutter job's logs are read the same way")

own = NS(tool_calls=[{"name": "hpc_overview", "args": {}}])
graph = NS(get_state=lambda cfg: NS(values={"messages": [own]}))
check(not repl._paused_in_helper(graph, {}, [{"name": "hpc_overview", "args": {}}]), "the main agent's own pause")
check(repl._paused_in_helper(graph, {}, [{"name": "hpc_job_status", "args": {"job_id": "1"}}]), "a helper's pause")

from cfd_langgraph.manager.deep_agent import build_user_message_middleware  # noqa: E402

middleware = build_user_message_middleware()
check(middleware.before_model({}, None) is None, "no message, nothing added")
activity.MAIN_AGENT_MESSAGES.append("submit nothing more")
got = middleware.before_model({}, None)
check("submit nothing more" in got["messages"][0].content and middleware.before_model({}, None) is None,
      "the main agent reads it once")
