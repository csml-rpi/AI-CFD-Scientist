#!/usr/bin/env python3
"""A score is the candidate's own result.

1. A field the case copied from the baseline is not its result: on
   ph_codex_20260902_1806, 59 hill candidates (startFrom latestTime on the
   starter's copied 5000) were scored on that copy and recorded as 0%.
2. startFrom latestTime is not reported as a cold start from startTime 0.
3. A final re-training that copies weights the candidate already had is not
   a re-training (AirfRANS headline: model/frozen/seed*.pt copied in).

Run: python scripts/test_scored_result_is_own.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cfd_langgraph.manager import tools as T  # noqa: E402

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f": {detail}"))
    if not ok:
        FAILURES.append(label)


with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp:
    base, cand = Path(tmp) / "base", Path(tmp) / "cand"
    for c in (base, cand):
        (c / "system").mkdir(parents=True)
        (c / "5000").mkdir()
    for name, text in (("U", "U settled"), ("p", "p settled"), ("nut", "nut settled")):
        (base / "5000" / name).write_text(text)
        (cand / "5000" / name).write_text(text)
    (base / "5000" / "wallShearStress").write_text("tau from baseline run")
    (cand / "5000" / "wallShearStress").write_text("tau rewritten by postProcess")
    print("== 1. a copied field")
    check("a 5000 whose U and p are the baseline's is a copy, whatever post-processing rewrote",
          T._same_time_folder(cand, base, 5000.0))
    (cand / "5000" / "U").write_text("U computed by the candidate")
    check("a 5000 the candidate computed is not", not T._same_time_folder(cand, base, 5000.0))
    check("a time neither case has is not", not T._same_time_folder(cand, base, 7000.0))

    print("== 2. the run window")
    (cand / "system" / "controlDict").write_text("startFrom latestTime;\nstartTime 0;\nendTime 6000;\n")
    w = T._run_window(cand)
    check("startFrom latestTime: the start is unknown, not 0",
          w.get("run_start_time") is None and w.get("start_from") == "latestTime", w)
    (cand / "system" / "controlDict").write_text("startFrom startTime;\nstartTime 0;\nendTime 6000;\n")
    check("startFrom startTime reads startTime", T._run_window(cand).get("run_start_time") == 0.0)

    print("== 3. the final re-training")
    c = Path(tmp) / "cand_x"
    (c / "model" / "frozen").mkdir(parents=True)
    (c / "final_test" / "models" / "seed0").mkdir(parents=True)
    weights = bytes(range(256)) * 64
    (c / "model" / "frozen" / "seed0.pt").write_bytes(weights)
    (c / "final_test" / "models" / "seed0" / "backbone.pt").write_bytes(weights)
    (c / "final_test" / "models" / "seed0" / "head.pt").write_bytes(bytes(reversed(weights)))
    (c / "model" / "settings.json").write_text("{}" + " " * 5000)
    (c / "final_test" / "models" / "seed0" / "settings.json").write_text("{}" + " " * 5000)
    got = T._models_copied_not_trained(c, c / "final_test" / "models")
    check("weights copied in are reported", got == ["models/seed0/backbone.pt is a copy of model/frozen/seed0.pt"], got)
    (c / "model" / "frozen" / "seed0.pt").unlink()
    check("freshly trained weights and copied settings files are not",
          T._models_copied_not_trained(c, c / "final_test" / "models") == [])

print("== 4. a baseline scored as infinite")
check("the largest float counts as infinite (codex_sol56_none PALMO baselines)",
      T._effectively_infinite(1.7976931348623157e308) and T._effectively_infinite(float("inf")))
check("an ordinary baseline does not", not T._effectively_infinite(235.8) and not T._effectively_infinite(None))

print()
print("FAILURES:", FAILURES if FAILURES else "none")
sys.exit(1 if FAILURES else 0)
