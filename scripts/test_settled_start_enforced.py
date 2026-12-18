#!/usr/bin/env python3
"""A run that restarts from rest in a study whose runs continue a settled flow
is not compared with the baseline.

On the SD7003 studies build agents ran potentialFoam on the settled 0/ the
starter handed them, as the usual case setup does; stock LM run that way
scored 16-46% "better" than the baseline with no model change. The start
case now records fingerprints of the settled flow (mesh_assessment.
make_start_case) and scoring checks them (tools._reinitialised_settled_fields).

Run: python scripts/test_settled_start_enforced.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cfd_langgraph import mesh_assessment as ma  # noqa: E402
from cfd_langgraph.manager import tools as T  # noqa: E402

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f": {detail}"))
    if not ok:
        FAILURES.append(label)


CD = """FoamFile { format ascii; class dictionary; object controlDict; }
application simpleFoam;
startFrom startTime;
startTime 0;
endTime 500;
deltaT 1;
writeControl timeStep;
writeInterval 500;
"""

with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp:
    level, dest = Path(tmp) / "level", Path(tmp) / "start"
    for d in ("0", "500", "constant", "system"):
        (level / d).mkdir(parents=True)
    (level / "system" / "controlDict").write_text(CD)
    for name in ("U", "p", "k"):
        (level / "0" / name).write_text(f"{name} initial\n")
        (level / "500" / name).write_text(f"{name} settled\n")
    decision = ma.StartDecision(from_settled_state=True, settled_time=500.0, run_length=500.0,
                                averaging_start=None, reason="test")
    ma.make_start_case(level, dest, decision)
    doc = json.loads((dest / "start_decision.json").read_text())
    check("the start case records fingerprints of U and p only",
          sorted(doc.get("settled_field_sha256", {})) == ["U", "p"], doc.get("settled_field_sha256"))
    check("a case that continues the settled flow passes", T._reinitialised_settled_fields(dest, doc) == [])
    (dest / "0" / "k").write_text("k reset by the model\n")
    check("resetting a turbulence field is not a restart", T._reinitialised_settled_fields(dest, doc) == [])
    (dest / "0" / "U").write_text("U from potentialFoam\n")
    check("a rewritten 0/U is caught", T._reinitialised_settled_fields(dest, doc) == ["U"])
    old = {k: v for k, v in doc.items() if k != "settled_field_sha256"}
    check("a decision from before the fingerprints is not judged", T._reinitialised_settled_fields(dest, old) == [])
    check("a study that starts from rest is not judged",
          T._reinitialised_settled_fields(dest, {**doc, "from_settled_state": False}) == [])

print()
print("FAILURES:", FAILURES if FAILURES else "none")
sys.exit(1 if FAILURES else 0)
