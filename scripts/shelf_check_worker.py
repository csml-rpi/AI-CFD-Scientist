#!/usr/bin/env python3
"""Run one hook of an agent-written checks.py, inside the sandbox.

  shelf_check_worker.py <prepare|measure> <checks.py> <function> <case> <ctx json>

Started by cfd_langgraph.shelf_agent for each phase of a check, each time in
a fresh sandboxed process (prepare with the case writable; measure with it
read-only, once before the run and once after). It imports checks.py, calls
the one function, and prints its result as the last line, marked. The
framework reads only that line, keeps only finite numbers, and judges them
against the expectations it read from checks.py's syntax tree, so nothing
done here (changing CHECKS, writing a record) can change the verdict.
Standard library only: it runs with the interpreter's isolated flag.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

MARK = "@@SHELF_RESULT@@"


def _run(cmd: str, cwd, timeout: float = 3600) -> dict:
    """ctx["run"]: a shell command in the same sandbox."""
    started = time.monotonic()
    try:
        proc = subprocess.run(["bash", "-c", cmd], cwd=str(cwd), capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = -9, "", f"timed out after {timeout}s"
    return {"rc": rc, "stdout": out[-4000:], "stderr": err[-4000:],
            "seconds": round(time.monotonic() - started, 1)}


def main() -> int:
    phase, checks_py, func, case, ctx_json = sys.argv[1:6]
    given = json.loads(ctx_json)
    spec = importlib.util.spec_from_file_location("agent_checks", checks_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = {"src": Path(given["src"]), "bdir": Path(given["bdir"]), "profile": given.get("profile") or {},
           "env": dict(os.environ), "run": _run}
    out = getattr(module, func)(Path(case), ctx)
    if phase == "prepare":
        result = {"ok": True}
    else:
        values = {}
        if isinstance(out, dict):
            for key, value in list(out.items())[:100]:
                if isinstance(key, str) and isinstance(value, (int, float)) and not isinstance(value, bool) \
                        and math.isfinite(value):
                    values[key[:100]] = float(value)
        result = {"values": values}
    sys.stdout.write("\n" + MARK + json.dumps(result) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
