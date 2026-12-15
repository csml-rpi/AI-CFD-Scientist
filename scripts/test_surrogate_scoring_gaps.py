#!/usr/bin/env python3
"""Three scoring gaps found on the Qwen PALMO surrogate runs
(qwen_27b_nothink/palmo_r2..r4), driven through the real oed_score_candidate on
a small synthetic surrogate study: a stand-in scorer that refuses a file with
missing rows, as the PALMO scorer does. No model call, no credentials.

  1. A build that stopped (killed, out of turns) after writing a complete
     prediction set scored nothing. The newest set it wrote that the study's
     scorer accepts is now scored, found through the file ledger, and flagged
     scored_from_unfinished_build. A build that finished cleanly without
     delivering stays a failure; a stopped build with no complete set still
     scores nothing, and a standing "incomplete" verdict still refuses then.
  3. The record (and validation_score.json) carries the score's parts: each
     component, the one that binds, and each metric's spread over seeds as the
     scorer wrote it.
  4. A candidate whose prediction files are byte-identical to an earlier one's
     is recorded as its duplicate (NO_OP, named), whether or not the earlier one
     has entered history yet, in any family.

Run: python scripts/test_surrogate_scoring_gaps.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cfd_langgraph import file_ledger  # noqa: E402
from cfd_langgraph.config import Settings  # noqa: E402
import cfd_langgraph.manager.tools as T  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: object, detail: object = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + ("" if cond else f" -- {str(detail)[:1500]}"))
    if not cond:
        FAILURES.append(name)


ROWS = 40
TRUTH_A = [0.1 * i for i in range(ROWS)]
TRUTH_B = [1.0 + 0.05 * i for i in range(ROWS)]

# The study's scorer behind the adapter contract: every file must hold columns
# x,a,b and every x in 0..ROWS-1 exactly once, or it refuses (nan, exit 2).
ADAPTER = f'''
import argparse, csv, json, os, statistics, sys
ap = argparse.ArgumentParser()
ap.add_argument("--case"); ap.add_argument("--reference"); ap.add_argument("--metric-name"); ap.add_argument("--baseline-time")
a = ap.parse_args()
names = ["worst_ratio", "mae_a", "mae_b", "ratio_a", "ratio_b"]
def refuse(why):
    print("ADAPTER_WARNING:", why)
    for n in names: print(f"METRIC {{n}}: nan")
    sys.exit(2)
pred = os.path.join(a.case, "predictions") if os.path.isdir(os.path.join(a.case, "predictions")) else a.case
files = sorted(os.path.join(r, f) for r, _, fs in os.walk(pred) for f in fs)
if not files: refuse("no files")
TA, TB = {TRUTH_A!r}, {TRUTH_B!r}
ea, eb = [], []
for f in files:
    try:
        rows = list(csv.DictReader(open(f)))
    except Exception as exc:
        refuse(f"{{f}}: {{exc}}")
    if not rows or set(rows[0]) != {{"x", "a", "b"}}: refuse(f"{{f}}: wrong columns")
    xs = sorted(int(float(r["x"])) for r in rows)
    if xs != list(range({ROWS})): refuse(f"{{f}}: missing or repeated rows")
    ea.append(sum(abs(float(r["a"]) - TA[int(float(r["x"]))]) for r in rows) / len(rows))
    eb.append(sum(abs(float(r["b"]) - TB[int(float(r["x"]))]) for r in rows) / len(rows))
def stats(v):
    sd = statistics.stdev(v) if len(v) > 1 else 0.0
    return {{"mean": sum(v) / len(v), "std": sd, "min": min(v), "max": max(v), "n_seeds": len(v)}}
summary = {{"headline": {{"a": stats(ea), "b": stats(eb)}}, "files": [os.path.basename(f) for f in files]}}
ra = max(max(ea), summary["headline"]["a"]["mean"] + summary["headline"]["a"]["std"]) / 0.01
rb = max(max(eb), summary["headline"]["b"]["mean"] + summary["headline"]["b"]["std"]) / 0.05
dest = os.environ.get("CFD_SCIENTIST_SCORER_OUTPUT_DIR")
if dest:
    os.makedirs(dest, exist_ok=True); json.dump(summary, open(os.path.join(dest, "summary.json"), "w"))
print("METRIC worst_ratio:", repr(max(ra, rb)))
print("METRIC mae_a:", repr(summary["headline"]["a"]["mean"]))
print("METRIC mae_b:", repr(summary["headline"]["b"]["mean"]))
print("METRIC ratio_a:", repr(ra))
print("METRIC ratio_b:", repr(rb))
'''


def pred_csv(path: Path, err_a: float, err_b: float, rows: int = ROWS, mtime: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["x,a,b"] + [f"{i},{TRUTH_A[i] + err_a},{TRUTH_B[i] - err_b}" for i in range(rows)]
    path.write_text("\n".join(lines) + "\n")
    if mtime:
        os.utime(path, (mtime, mtime))
    return path


def study() -> tuple[Path, Path, dict]:
    out = Path(tempfile.mkdtemp())
    (out / "study_mode.json").write_text(json.dumps({"mode": "surrogate"}))
    disc = out / "open_ended_discovery"
    disc.mkdir()
    adapter = out / "adapter.py"
    adapter.write_text(ADAPTER)
    specs = [{"name": "worst_ratio", "direction": "min", "primary": True},
             {"name": "mae_a", "direction": "min"}, {"name": "mae_b", "direction": "min"},
             {"name": "ratio_a", "direction": "min"}, {"name": "ratio_b", "direction": "min"}]
    (disc / "metric_specs.json").write_text(json.dumps(specs))
    (disc / "bound_comparators.json").write_text(json.dumps(
        {s["name"]: {"path": str(adapter), "origin": "surrogate_adapter", "selftest_ok": True,
                     "scorer_seconds": 1} for s in specs}))
    (disc / "objective_contract.json").write_text(json.dumps({"reference_files": []}))
    (disc / "search_config.json").write_text(json.dumps(
        {"topic": "t", "total_budget": 10, "baseline_direction": "min", "target_improvement_pct": 10}))
    (disc / "baseline_score.json").write_text(json.dumps(
        {"metric": "worst_ratio", "value": 50.0, "direction": "min", "verified": True}))
    (disc / "history.json").write_text("[]")
    T._diagnose_null_score = lambda *a, **k: {"ok": True, "cause": "stub", "category": "x",
                                              "repairable": False, "score_anyway": False}
    with contextlib.redirect_stdout(io.StringIO()):
        built = T.build_manager_tools(Settings(), out)
    tools = {getattr(f, "__name__", ""): f for v in built.values() if isinstance(v, list) for f in v}
    return out, disc, tools


def candidate(out: Path, disc: Path, name: str, result: dict, family: str, write) -> Path:
    """A candidate whose build wrote files; recorded in the ledger as the
    build tool's wrapper records them."""
    cand = disc / f"cand_{name}"
    cand.mkdir()
    props = json.loads((disc / "proposals.json").read_text()) if (disc / "proposals.json").is_file() else {}
    props[name] = {"strategy": "offline_fit", "target_family": family}
    (disc / "proposals.json").write_text(json.dumps(props))
    before = file_ledger.snapshot(out)
    write(cand)
    (cand / "agentic_result.json").write_text(json.dumps({"case_dir": str(cand), **result}))
    file_ledger.record_changes(out, out, before, file_ledger.snapshot(out),
                               "manager: oed_run_code_mod_candidate", "tool")
    return cand


def score(tools: dict, cand: Path, name: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return tools["oed_score_candidate"](str(cand), str(cand), "code_mod", name, f"model {name}")


KILLED = {"status": "KILLED", "aborted_reason": "[timeout] surrogate_agentic.py exceeded 10800s and was killed.",
          "agent_final_payload": {}, "produced_predictions": False}

# --------------------------------------------------------------------------- 1
print("== 1. a stopped build that already wrote a complete prediction set")
out, disc, tools = study()


def killed_files(c: Path) -> None:
    for s in range(3):                                   # complete, oldest
        pred_csv(c / "scratch" / f"p_seed{s}.csv", 0.004 + 0.001 * s, 0.01, mtime=1000)
    (c / "scratch" / "notes.json").write_text("{}")      # not a prediction
    os.utime(c / "scratch" / "notes.json", (1500, 1500))
    pred_csv(c / "scratch" / "v2" / "p_seed0.csv", 0.001, 0.001, rows=ROWS - 3, mtime=2000)  # newest, incomplete


cand = candidate(out, disc, "killed", KILLED, "fam_k", killed_files)
r = score(tools, cand, "killed")
check("it is scored", r.get("ok") and r.get("valid_case") and (r.get("score") or {}).get("value"), r)
check("flagged as scored from an unfinished build", r.get("scored_from_unfinished_build") is True, r)
check("on the complete set, not the newer one with missing rows",
      sorted(Path(p).name for p in r.get("unfinished_build_scored_files") or []) ==
      ["p_seed0.csv", "p_seed1.csv", "p_seed2.csv"]
      and all("/v2/" not in p for p in r.get("unfinished_build_scored_files") or []), r)
check("the note says it is not a clean finish and why the build stopped",
      "NOT A CLEAN FINISH" in str(r.get("unfinished_build_note"))
      and "10800s" in str(r.get("unfinished_build_note")), r.get("unfinished_build_note"))
check("the sets the scorer refused are listed",
      [t.get("accepted") for t in r.get("unfinished_build_sets_tried") or []][-1] is True
      and any(t.get("accepted") is False and t.get("folder", "").endswith("v2")
              for t in r.get("unfinished_build_sets_tried") or []), r.get("unfinished_build_sets_tried"))
check("scored_submission_files are the files scored", len(r.get("scored_submission_files") or []) == 3, r)
saved = json.loads((cand / "candidate_record.json").read_text())
check("the flag is in candidate_record.json too", saved.get("scored_from_unfinished_build") is True)

print("== 1b. a clean finish that delivered nothing stays a failure")
clean = candidate(out, disc, "clean", {"status": "FAILED", "finished_cleanly": True,
                                       "agent_final_payload": {"done": True}, "produced_predictions": False},
                  "fam_c", lambda c: [pred_csv(c / "scratch" / f"p_seed{s}.csv", 0.002, 0.01) for s in range(3)])
r = score(tools, clean, "clean")
check("not rescued", not r.get("scored_from_unfinished_build") and r.get("status") == "FAILED", r)

print("== 1c. a stopped build with no complete set")
partial = candidate(out, disc, "partial", KILLED, "fam_p",
                    lambda c: pred_csv(c / "predictions" / "p_seed0.csv", 0.002, 0.01, rows=ROWS - 1))
r = score(tools, partial, "partial")
check("scores nothing, unflagged", r.get("status") == "FAILED" and not r.get("scored_from_unfinished_build"), r)
(partial / "unclean_finish_diagnosis.json").write_text(json.dumps(
    {"ok": True, "verdict": "extend", "model_is_complete": False, "cause": "stopped mid-fit"}))
r = score(tools, partial, "partial")
check("with a standing 'incomplete' verdict it still refuses",
      r.get("ok") is False and "Refusing to score" in str(r.get("error")), r)

print("== 1d. a standing 'incomplete' verdict, but a complete set was written")
verdict = candidate(out, disc, "verdict", KILLED, "fam_v",
                    lambda c: [pred_csv(c / "predictions" / f"p_seed{s}.csv", 0.003, 0.02) for s in range(2)])
(verdict / "unclean_finish_diagnosis.json").write_text(json.dumps(
    {"ok": True, "verdict": "extend", "model_is_complete": False, "cause": "was tuning a v2"}))
r = score(tools, verdict, "verdict")
check("scored and flagged", r.get("valid_case") and r.get("scored_from_unfinished_build") is True, r)
check("the verdict travels with the record",
      (r.get("unfinished_build_diagnosis") or {}).get("cause") == "was tuning a v2", r)

# --------------------------------------------------------------------------- 3
print("== 3. the score's parts")
OK = {"status": "OK", "finished_cleanly": True, "agent_final_payload": {"done": True}, "produced_predictions": True}
errs = [(0.004, 0.01), (0.005, 0.012), (0.009, 0.011)]
ok1 = candidate(out, disc, "ok1", OK, "fam_1",
                lambda c: [pred_csv(c / "predictions" / f"p_seed{s}.csv", *errs[s]) for s in range(3)])
r = score(tools, ok1, "ok1")
parts = r.get("score_components") or {}
check("components are the other metrics the scorer reported",
      set(parts.get("components") or {}) == {"mae_a", "mae_b", "ratio_a", "ratio_b"}, parts)
mv = (r.get("metric_vector") or {}).get("metrics") or {}
want_bind = "ratio_a" if mv.get("ratio_a", 0) >= mv.get("ratio_b", 0) else "ratio_b"
check("binding names the term that sets the primary", parts.get("binding") == want_bind, (parts, mv))
seed_a = (parts.get("per_seed") or {}).get("mae_a") or {}
check("per-seed spread is the scorer's own block, found where it wrote it",
      seed_a.get("found_at") == "summary.json.headline.a" and seed_a.get("n_seeds") == 3
      and abs(seed_a.get("max", 0) - 0.009) < 1e-12, seed_a)
check("worst seed vs spread is given",
      isinstance(seed_a.get("worst_seed_minus_mean_in_std"), float)
      and seed_a["worst_seed_minus_mean_in_std"] > 1.0, seed_a)
check("a metric with no block in the scorer output gets none (not invented)",
      "worst_ratio" not in (parts.get("per_seed") or {}) and "ratio_a" not in (parts.get("per_seed") or {}), parts)
check("_score_components with no scorer output returns components only",
      set(T._score_components(mv, [], "worst_ratio", None)) <= {"components", "binding"})

# --------------------------------------------------------------------------- 4
print("== 4. byte-identical predictions")
ok2 = candidate(out, disc, "ok2", OK, "fam_2", lambda c: [
    shutil.copy(ok1 / "predictions" / f"p_seed{s}.csv", (c / "predictions").mkdir(exist_ok=True)
                or c / "predictions" / f"q_{s}.csv") for s in range(3)])
r = score(tools, ok2, "ok2")
check("named as a duplicate of the earlier candidate, before either is in history",
      r.get("duplicate_of") == "ok1" and r.get("status") == "NO_OP" and r.get("no_op") is True, r)
check("the result says it is not a new idea", "not a new idea" in str(r.get("same_flow_as")), r.get("same_flow_as"))
check("both carry the same prediction-set digest",
      r.get("prediction_set_sha256") == json.loads((ok1 / "candidate_record.json").read_text())
      .get("prediction_set_sha256"))
ok3 = candidate(out, disc, "ok3", OK, "fam_1",
                lambda c: [pred_csv(c / "predictions" / f"p_seed{s}.csv", 0.0041, 0.01) for s in range(3)])
r = score(tools, ok3, "ok3")
check("different predictions are not a duplicate", not r.get("duplicate_of") and r.get("status") != "NO_OP", r)
# Once ok1 is in history (and its record gone), the same family still matches.
hist = [json.loads((ok1 / "candidate_record.json").read_text())]
(disc / "history.json").write_text(json.dumps(hist))
(ok1 / "candidate_record.json").unlink()
ok4 = candidate(out, disc, "ok4", OK, "fam_1", lambda c: shutil.copytree(ok1 / "predictions", c / "predictions"))
r = score(tools, ok4, "ok4")
check("found through history too, in the same family", r.get("duplicate_of") == "ok1", r)
r = score(tools, ok4, "ok4")
check("re-scoring a candidate does not make it its own duplicate", r.get("duplicate_of") == "ok1", r)

print()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "ALL PASSED")
sys.exit(1 if FAILURES else 0)
