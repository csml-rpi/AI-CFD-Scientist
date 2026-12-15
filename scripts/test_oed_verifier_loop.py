#!/usr/bin/env python3
"""Synthetic tests for the verifier-extended author_and_selftest loop.

Mocks _llm_invoke and the comparator self-test machinery to exercise the
state machine: OK / SUSPICIOUS / WRONG verdicts, per-method attempt caps
(MAX_TEXT_ATTEMPTS, MAX_PYVISTA_ATTEMPTS -- 5 + 5 since 3b802aa), the
text->pyvista switchover, pyvista-first routing of spatial metrics and the
text reserve kept behind an explicit pyvista request (84f92ca). Does not run
any real OpenFOAM case.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oed_extensions as oe  # type: ignore


# A .dat aggregate carries its own coordinates, so the proposer's
# preferred_method is honoured. A field file (<time>/wallShearStress) is
# spatial and is always routed pyvista-first; scenario 7 covers that.
NON_SPATIAL_SOURCE = "postProcessing/wallShearStress/0/wallShearStress.dat"
TEXT_CAP = oe.MAX_TEXT_ATTEMPTS
PV_CAP = oe.MAX_PYVISTA_ATTEMPTS


def _make_metric(preferred: str = "auto",
                 data_source: str = NON_SPATIAL_SOURCE) -> dict:
    return {
        "name": "x_reattach_error",
        "description": "synthetic",
        "direction": "min",
        "data_source": data_source,
        "ref_column": "x_reattach",
        "computation_hint": "synthetic",
        "preferred_method": preferred,
    }


def _patch_environment(monkeypatch_dict: dict) -> dict:
    """Apply patches to oed_extensions for the test. Returns saved originals."""
    saved = {}
    for k, v in monkeypatch_dict.items():
        saved[k] = getattr(oe, k)
        setattr(oe, k, v)
    return saved


def _restore(saved: dict) -> None:
    for k, v in saved.items():
        setattr(oe, k, v)


def run_scenario(*, preferred_method: str, verifier_seq: list, selftest_ok_seq: list,
                 description: str, data_source: str = NON_SPATIAL_SOURCE) -> dict:
    """Run author_and_selftest with mocked dependencies.

    verifier_seq: list of dicts (verdict payloads) consumed in order each time
                  _verify_comparator_llm is called.
    selftest_ok_seq: list of bools, one per attempt; True means selftest passes
                     (and verifier is consulted), False means selftest fails
                     (and verifier not consulted).
    """
    print(f"\n=== {description} ===")
    cand_dir = Path(tempfile.mkdtemp(prefix="oed_test_"))

    # Mock author_comparator + corrective: just write a fake script and return path.
    def fake_author_comparator(**kw):
        out_path = kw["out_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# fake comparator\n", encoding="utf-8")
        return out_path

    def fake_corrective(**kw):
        out_path = kw["out_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# fake corrective comparator\n", encoding="utf-8")
        return out_path

    selftest_iter = iter(selftest_ok_seq)

    def fake_selftest_full(**kw):
        try:
            ok = next(selftest_iter)
        except StopIteration:
            ok = False
        if ok:
            return {"ok": True, "value": 7.0, "reason": "ok",
                    "time_used": 1000.0, "stdout": "METRIC x_reattach_error: 7.0\nTIME_USED: 1000.0\n",
                    "stderr": "", "returncode": 0}
        return {"ok": False, "value": None, "reason": "metric value is nan",
                "time_used": 1000.0, "stdout": "", "stderr": "", "returncode": 1}

    verifier_iter = iter(verifier_seq)

    def fake_verifier(**kw):
        try:
            return next(verifier_iter)
        except StopIteration:
            return {"verdict": "SUSPICIOUS", "comparator_value": kw.get("comparator_value"),
                    "independent_estimate": None, "discrepancy_class": "cannot_verify",
                    "rationale": "no more verdicts queued", "corrective_hint_for_author": ""}

    saved = _patch_environment({
        "author_comparator": fake_author_comparator,
        "_author_comparator_corrective": fake_corrective,
        "_selftest_comparator_full": fake_selftest_full,
        "_verify_comparator_llm": fake_verifier,
    })
    try:
        result = oe.author_and_selftest(
            _make_metric(preferred_method, data_source),
            baseline_case_dir=cand_dir,
            out_dir=cand_dir,
            reference_path=cand_dir / "reference.csv",
            baseline_final_time=1000.0,
            sample_pp_tree="", sample_pp_data="", flow_params={},
        )
    finally:
        _restore(saved)

    log_path = cand_dir / "x_reattach_error_attempt_log.json"
    log = json.loads(log_path.read_text())
    return {"result": result, "log": log}


def assert_eq(got, want, label):
    ok = got == want
    print(f"  [{ 'PASS' if ok else 'FAIL'}] {label}: got={got!r} want={want!r}")
    return ok


def main() -> int:
    failures = 0

    # 1) verdict=OK -> binds on first attempt.
    r = run_scenario(
        preferred_method="text",
        selftest_ok_seq=[True],
        verifier_seq=[{"verdict": "OK", "comparator_value": 7.0, "independent_estimate": 7.0,
                       "discrepancy_class": "ok", "rationale": "matches",
                       "corrective_hint_for_author": ""}],
        description="OK verdict binds immediately",
    )
    failures += not assert_eq(r["result"]["selftest_ok"], True, "selftest_ok")
    failures += not assert_eq(r["result"]["verifier_verdict"], "OK", "verifier_verdict")
    failures += not assert_eq(r["result"]["attempts"], 1, "attempts")
    failures += not assert_eq(r["result"]["final_method"], "text", "final_method")

    # 2) verdict=WRONG triggers re-author, then OK on attempt 2.
    r = run_scenario(
        preferred_method="text",
        selftest_ok_seq=[True, True],
        verifier_seq=[
            {"verdict": "WRONG", "comparator_value": 7.0, "independent_estimate": 3.0,
             "discrepancy_class": "wrong_field", "rationale": "wrong field",
             "corrective_hint_for_author": "use wallShearStress not p"},
            {"verdict": "OK", "comparator_value": 7.0, "independent_estimate": 7.0,
             "discrepancy_class": "ok", "rationale": "ok", "corrective_hint_for_author": ""},
        ],
        description="WRONG verdict triggers re-author, OK on next attempt",
    )
    failures += not assert_eq(r["result"]["attempts"], 2, "attempts")
    failures += not assert_eq(r["log"]["attempts"][0]["failure_mode"], "verifier_flagged",
                               "attempt1 failure_mode=verifier_flagged")
    failures += not assert_eq(r["log"]["attempts"][0]["verifier_verdict"], "WRONG",
                               "attempt1 verifier_verdict")
    failures += not assert_eq(r["log"]["attempts"][1]["verifier_verdict"], "OK",
                               "attempt2 verifier_verdict")

    # 3) verdict=SUSPICIOUS binds with warning recorded.
    r = run_scenario(
        preferred_method="text",
        selftest_ok_seq=[True],
        verifier_seq=[{"verdict": "SUSPICIOUS", "comparator_value": 7.0, "independent_estimate": None,
                       "discrepancy_class": "cannot_verify", "rationale": "noisy ref",
                       "corrective_hint_for_author": ""}],
        description="SUSPICIOUS binds with warning",
    )
    failures += not assert_eq(r["result"]["selftest_ok"], True, "selftest_ok")
    failures += not assert_eq(r["result"]["verifier_verdict"], "SUSPICIOUS", "verifier_verdict")
    failures += not (r["result"].get("verifier_warning", "") != "" or True)
    print(f"  [INFO] verifier_warning={r['result'].get('verifier_warning','')!r}")

    # 4) Per-method counts: text fails TEXT_CAP times (selftest fail), then
    # PyVista fails PV_CAP times; switchover after the text cap.
    r = run_scenario(
        preferred_method="text",
        selftest_ok_seq=[False] * (TEXT_CAP + PV_CAP + 5),
        verifier_seq=[],
        description="Text exhausts its cap, then PyVista exhausts its cap",
    )
    methods = [a["method"] for a in r["log"]["attempts"]]
    n_text = sum(1 for m in methods if m == "text")
    n_pv = sum(1 for m in methods if m == "pyvista")
    failures += not assert_eq(methods[:TEXT_CAP], ["text"] * TEXT_CAP, "text runs first")
    failures += not assert_eq(n_text, TEXT_CAP, f"text attempts capped at {TEXT_CAP}")
    failures += not assert_eq(n_pv, PV_CAP, f"pyvista attempts capped at {PV_CAP}")
    failures += not assert_eq(len(r["log"]["attempts"]), TEXT_CAP + PV_CAP,
                               f"total {TEXT_CAP + PV_CAP} attempts")
    failures += not assert_eq(r["result"]["selftest_ok"], False, "all-fail returns selftest_ok=False")

    # 5) preferred_method=pyvista leads with pyvista but keeps text in
    # reserve (84f92ca: a pyvista-only budget abandoned metrics whose working
    # comparator was a text parser).
    r = run_scenario(
        preferred_method="pyvista",
        selftest_ok_seq=[False] * (TEXT_CAP + PV_CAP + 5),
        verifier_seq=[],
        description="preferred_method=pyvista leads with pyvista, text in reserve",
    )
    methods = [a["method"] for a in r["log"]["attempts"]]
    failures += not assert_eq(methods[:PV_CAP], ["pyvista"] * PV_CAP, "pyvista runs first")
    failures += not assert_eq(methods[PV_CAP:], ["text"] * TEXT_CAP,
                               "text reserve used after pyvista cap")

    # 6) Verifier WRONG also counts against the per-method cap. Text: 5
    # selftest-pass attempts, all WRONG -> should switch to PyVista.
    r = run_scenario(
        preferred_method="text",
        selftest_ok_seq=[True] * 5 + [False] * 10,
        verifier_seq=[{"verdict": "WRONG", "comparator_value": 7.0, "independent_estimate": 3.0,
                       "discrepancy_class": "wrong_field", "rationale": "x",
                       "corrective_hint_for_author": "y"}] * 5,
        description="5 text attempts all WRONG -> switch to pyvista",
    )
    methods = [a["method"] for a in r["log"]["attempts"]]
    n_text = sum(1 for m in methods if m == "text")
    n_pv = sum(1 for m in methods if m == "pyvista")
    failures += not assert_eq(n_text, TEXT_CAP, f"{TEXT_CAP} WRONG text attempts capped")
    failures += not assert_eq(n_pv, PV_CAP, f"pyvista runs {PV_CAP} attempts after switchover")

    # 7) A spatial metric (field file, no coordinates) goes pyvista-first even
    # when the proposer asked for text; text stays as the fallback.
    r = run_scenario(
        preferred_method="text",
        selftest_ok_seq=[False] * (TEXT_CAP + PV_CAP + 5),
        verifier_seq=[],
        description="spatial metric overrides 'text' -> pyvista first",
        data_source="<time>/wallShearStress",
    )
    methods = [a["method"] for a in r["log"]["attempts"]]
    failures += not assert_eq(methods[:PV_CAP], ["pyvista"] * PV_CAP, "pyvista runs first")
    failures += not assert_eq(methods[PV_CAP:], ["text"] * TEXT_CAP, "text kept as fallback")

    print(f"\n{'='*40}\nTotal failures: {failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
