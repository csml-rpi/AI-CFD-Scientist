#!/usr/bin/env python3
"""A sound run is not marked REVISE because the review's own tools failed.

On gemma4_test_20261224/cavity_r1 both finished cases came back REVISE with
nothing to change: the figure script crashed on its last figure, all the
finished ones were deleted, and the text-only review that followed was never
asked whether the requirement was met, which was then read as "no".

Run: python scripts/test_review_fallbacks.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from langchain_core.runnables import RunnableLambda  # noqa: E402

from cfd_langgraph import viz_creator as V  # noqa: E402
from cfd_langgraph.agents.interpreter_agent import ResultsInterpreterAgent  # noqa: E402


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        sys.exit(1)


def text_review(reply, rc=0):
    agent = ResultsInterpreterAgent.__new__(ResultsInterpreterAgent)
    agent.prompts, agent.llm = {}, RunnableLambda(lambda _: NS(content=reply))
    return agent._text_only_interpret("req", "log", {"returncode": rc})


r = text_review(json.dumps({"rerun_required": False, "summary": "Converged."}))
check(r["requirement_met"] and not r["rerun_required"], "no rerun and no answer on the requirement: met")
r = text_review(json.dumps({"rerun_required": False, "requirement_met": False}))
check(not r["requirement_met"] and not r["rerun_required"], "an actual 'not met' is kept")
r = text_review(json.dumps({"rerun_required": True}))
check(not r["requirement_met"] and r["rerun_required"], "a rerun never meets the requirement")
r = text_review("no json here")
check(not r["requirement_met"], "a reply that cannot be read meets nothing")
r = text_review("{}", rc=1)
check(not r["requirement_met"] and r["rerun_required"], "a crashed solver meets nothing")
r = text_review(json.dumps({"rerun_required": False, "simulation_success": False}))
check(not r["requirement_met"], "a run said to have failed meets nothing")

SCRIPT = """import sys
from PIL import Image
for i in range(%d):
    Image.new("RGB", (40, 40), (i * 40, 0, 0)).save(f"{sys.argv[2]}/fig{i}.png")
open(sys.argv[2] + "/cut.png", "wb").write(b"\\x89PNG broken")
raise SystemExit(1)
"""
with tempfile.TemporaryDirectory() as tmp:
    case = Path(tmp) / "case"
    (case / "1").mkdir(parents=True)
    replies = iter([SCRIPT % 3, SCRIPT % 1])
    V.create_langchain_llm = lambda *a, **k: NS(invoke=lambda _: NS(content=next(replies)))
    out = V.viz_creator(model="m", foam_output_dir=case, viz_dir=case / "viz", what_to_visualize="x",
                        user_requirement="y", max_retries=2)
    names = sorted(Path(p).name for p in out["images"])
    check(out["ok"] and out["incomplete"] and names == ["fig0.png", "fig1.png", "fig2.png"],
          "the best attempt's finished figures are kept, the cut-off one is not")
    check(sorted(p.name for p in (case / "viz").glob("*.png")) == names, "and only those are on disk")
