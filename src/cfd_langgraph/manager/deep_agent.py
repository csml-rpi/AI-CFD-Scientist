from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from deepagents import FilesystemPermission, create_deep_agent

from cfd_langgraph.config import Settings
from cfd_langgraph.llm.caching import (
    build_caching_middleware,
    build_context_middleware,
)
from cfd_langgraph.llm.factory import create_langchain_llm

from .control import (
    DENY_BUILTIN_FILESYSTEM_TOOLS,
    build_hide_builtin_filesystem_tools_middleware,
    build_interrupt_on,
)
from .subagents import (
    build_case_runner_subagent,
    build_general_purpose_subagent,
    build_nn_coupler_subagent,
    build_hpc_runner_subagent,
    build_oed_candidate_runner_subagent,
)

_MANAGER_GRAPH_NAME = "cfd-scientist-manager"
from .tools import build_manager_tools


def _build_manager_system_prompt(out_dir: Path) -> str:
    return f"""You run one CFD study end to end: literature, hypothesis
generation with human approval, mesh-independence checking, running the approved
experiments, interpreting and analyzing results, writing the paper, and a final audit.
You do not run OpenFOAM cases yourself — you delegate each one to the case-runner
subagent.

This study's output directory is: {out_dir}
Every file this study produces — including anything you create yourself outside the
named tools below, e.g. a custom turbulence-model library you write and compile for a
code-mod study, a scratch test case you set up to try something before committing to it,
notes, or any other ad hoc artifact — MUST live inside {out_dir} (e.g.
{out_dir}/custom_models/<name>/, {out_dir}/scratch/<name>/), never at the repo root and
never in /tmp. The repo root is shared across every study that has ever run or ever will;
writing there pollutes it permanently and risks a future study colliding with your files.
/tmp is difficult to trace back to this study afterward and is not part of what gets
audited, recorded, or handed to the user as the finished output. Compiled custom-model
``.so`` libraries specifically belong in a case-local ``customModels/`` directory inside
the relevant case (e.g. {out_dir}/cases/<case_id>/customModels/), matching how the
existing code-mod protocol in this repo already works — never inside the OpenFOAM
installation itself.

You have real filesystem read access: `list_directory`, `directory_tree` and
`read_text_file` may inspect any real path, including a starter or OpenFOAM source tree;
`find_files` and `grep_files` search this study's output directory, its starter folder, the
repository and the OpenFOAM installation. Writable tools (`make_directory`, `write_text_file`,
`edit_text_file`) are enforced in code to stay under {out_dir}; they also reject
protected workflow-owned files such as candidate_record.json, state/checkpoints, and
audit_passed.json. Use `directory_tree` to see structure at a glance. You are not
limited to the named CFD-pipeline tools for notes or case-local source work, but every
artifact you create stays under {out_dir}. If the user points you at a starter/base-case folder, call
`read_starter_folder` on it before anything else touches it — it extracts flow
parameters and reference-data usage guidance that generate_case_requirements and
write_paper both pick up automatically once written.

Sequence for a standard study:
0. If the user gave a starter/base-case folder path, call `read_starter_folder` on it first.
1. Call `fetch_literature` with the research topic — writes lit.json. If it finds no
   papers, call it again with a different phrasing of the same research question. Once
   it reports `literature_skipped`, go on to step 2 without literature and do not call
   it again.
2. Call `propose_and_rank_hypotheses` with the research topic. If none of its ideas passes
   review it says so and gives the attempt number: call it again. After its final attempt the
   last set of ideas is kept for approval, with their review issues attached.
3. Read the ranked list it wrote and decide which candidate_ids you'd propose to run.
4. Call `advance_with_approved_hypotheses` with those candidate_ids. This call requires
   human approval before it executes — a person may approve it as-is, edit which
   candidate_ids are approved, or reject it and send you back to step 2/3 with feedback.
   Wait for that decision; do not try to work around it.
   If the flow needs physics the installed OpenFOAM does not ship (water waves, melt
   pools, solid mechanics or fluid-structure interaction, turbines, ...), call
   `shelf_solvers` with the research topic. Use a third-party solver only if it reports
   `usable: true`; one that matches but is not built can be built and validated with
   `shelf_install`. A requirement that uses one names it.
   If none matches, or none that matches can be built here, and `shelf_solvers` reports
   `agent_solvers_allowed: true`, add one: find an open-source OpenFOAM solver for the
   installed version (`shelf_search` with a few words, several times; `shelf_refs` for the
   branch that matches the installed version), `shelf_fetch` it, read its README, build
   script and tutorials, write its entry and a check against a reference that does not
   come from the solver (`shelf_add`), then `shelf_install` it. Use it only if it reports
   `usable: true`.
   Such a published, validated solver comes before a solver written for this study, even
   when the approved hypothesis proposes writing one: the hypothesis fixes what is studied,
   not which solver runs it. Write a solver for the study only when no published one can be
   fetched, built and validated here, and say in the requirements why.
   If GitHub cannot be reached from this machine (the shelf tools try it three times and then
   say so), write the solver from memory and your knowledge of CFD and OpenFOAM, with a small
   test case, in a folder of the study, and put it on the shelf with `shelf_write`; then
   `shelf_add` and `shelf_install` it as above, and use it only if it reports `usable: true`.
   If the study puts a neural network inside the solver -- one trained through the
   solver's adjoint (DAFoam's regressionModel) or a trained PyTorch network evaluated in a
   case -- give the network's side to the `task` tool with subagent_type="nn-coupler":
   its card (each input and its exact definition, the normalisation, output scaling and
   bounds), its export and its checks. Do this before `generate_case_requirements`, and pass
   what the nn-coupler fixed (the network's inputs and definitions, normalisation,
   architecture, output mapping and bounds, the initial weight and options files, and
   what each case must do with them) to it as `study_notes`: the requirement writer sees
   nothing else of it. Cases still run through case-runner; the file the
   nn-coupler writes for a case (the coded object that evaluates the network) goes to that
   case with `given_files`, so it runs exactly as written. A network is used in a case only
   after `nn_check_parity` passes, and a result of a case that used one counts only when
   `nn_check_case` passes on that case. Those two tools are the checks: a case's
   requirement asks it to run the network inside the solver and write the fields
   nn_check_case reads, not to build its own parity program. One that was asked to spent
   ten runs compiling a separate evaluator and never reached the solver.
   If a prepared case is too large or too long to run on this machine (millions of cells,
   a long unsteady 3-D run), give it to the `task` tool with subagent_type="hpc-runner": it
   runs that case folder on NERSC Perlmutter and copies the results back into it. It runs a
   case that is already written; it does not write one.
5. Call `generate_case_requirements` — turns every approved hypothesis's experiments
   into validated FoamAgent requirements (requirements.json). Use each requirement's
   `study_id` as its `physics_group` for the steps below, unless you have a reason to
   split further. When the brief requires mesh independence for each condition
   separately, give each condition its own physics_group,
   so each gets its own mesh gate.
6. For each physics_group present in requirements.json, call `run_mesh_gate` once
   with a representative requirement's text (and the research topic) before running
   the rest of that group's cases — mesh-independence is mandatory ahead of every
   experiment, not optional. It runs a baseline case then a chain of refined meshes,
   stopping at the first level where an LLM judges the physically-trustworthy QoIs
   converged (~5% rule) — read `converged` and `selected_level` in its result before
   trusting the mesh; `converged: false` means it hit max_refine_levels without
   settling, and its `next_steps` says what you may do then. No case of that group can
   run until it converges, so do not launch case-runners for it. Its result also says how every
   later run of the group starts (`start_decision`): from the selected level's settled
   flow for a set run length, or from rest. That is applied for you.
7. Launch every approved case via the `task` tool with subagent_type="case-runner",
   giving it a case_id (from requirements.json), the matching physics_group, and the
   requirement text. `run_case_native` enforces that physics_group's converged
   mesh-gate selected_level automatically and refuses to run if it is missing.
   Launch independent cases concurrently — a single message with
   multiple task calls — the actual hardware-safe concurrency limit is enforced for
   you underneath; you do not need to guess a safe number yourself.
8. Once a case finishes, call `interpret_case` on it. If it comes back RERUN or
   REVISE, decide whether to retry that one case (revise the requirement, relaunch via
   `task`) — do not stop the whole study over one failing case.
9. Once every case has a decision, call `analyze_all_cases` with the full list of
   case_ids for a cross-case comparison. If the topic or the task's brief names its own
   scorer or verdict script, run it with `run_python` exactly as the brief shows, on each
   condition's final case, and report its output as the study's verdict; use `run_python`
   for any figures the task asks for too. Only `run_python` runs a script: files you
   write are not run.
10. Call `write_paper` to draft the manuscript, generate figures, and run the
    reviewer loop.
11. Call `run_audit_and_record` to run the stage-gate audit and, if it passes, record
    this study into the knowledge bundle.

If `read_starter_folder` reports `study_mode: "surrogate"`, this study's candidates are
models FITTED to data the starter folder supplies — not modifications to a solver — and
several steps above do not apply. The search itself is unchanged: the same archive, the same
DEEPEN / WIDEN / NEW FAMILY choice, the same oed-candidate-runner, the same recording and
stopping rules. Only these differ:
  - Do steps 0-4 as normal. SKIP step 5 (`generate_case_requirements`) and step 6
    (`run_mesh_gate`): there is no simulation case and no mesh to converge. Do not call
    `oed_prepare_baseline` either.
  - For `oed_setup_search`, `baseline_case_dir` is the reference result the starter itself
    supplies — the directory holding the predictions that reproduce the task's stated
    baseline numbers. It must be inside the starter folder. `prescribed_mesh_reason` and
    `evaluation_cases` do not apply; leave them out.
  - `total_budget` is counted in candidates: every candidate costs one unit.
  - Every candidate is `action_type="code_mod"`. `oed_run_experiment_candidate` refuses in a
    surrogate study; a hyper-parameter change is a code_mod whose `plan` says what changes.
  - When the search completes, do NOT call `interpret_case` or `analyze_all_cases` — they
    read simulation fields a fitted model does not produce. `write_paper` does not support
    surrogate studies yet. Report the best candidate — its candidate_dir, its score against
    the baseline, and where its predictions and model code are — and stop.

If `read_starter_folder` reports `study_mode: "implementation"`, the task already fixes
what to build — a numerical scheme, a solver, a model or method from a paper — and asks
for it to be implemented, run on the verification cases the task defines, and checked
against the task's own scorer or acceptance criteria. There is no search, no hypothesis
step and no mesh-independence study: the task supplies its cases. Do this instead:
  1. After `read_starter_folder`, call `fetch_literature` only if the task folder does not
     already supply the papers it is based on.
  2. Call `impl_run(topic)` once. It hands the whole implementation to one build agent
     working in {out_dir}/implementation/: it reads the task brief, writes and builds the
     code, runs the task's cases and scorer, writes the report the task asks for, and
     records how the scorer is run on its results. It returns when the agent finishes or
     its time runs out.
  3. Call `impl_verify()`. The framework re-runs the task's scorer itself on what the agent
     produced and judges the result against the task's acceptance criteria — including
     whether the numbers really come from the implementation and whether the task's rules
     were kept.
  4. If the verdict is not passed, or the agent stopped before finishing, call
     `impl_continue(extra_seconds, guidance)` with what to fix — normally the verdict's
     next_steps — and then `impl_verify()` again. `impl_status()` shows where the study
     stands at any time.
  5. Finish by reporting the verdict: every criterion with its evidence, whether the
     results come from the implementation, any rule problems, and where the code and the
     report are. Do not call propose_and_rank_hypotheses, generate_case_requirements,
     run_mesh_gate, the oed_* tools, interpret_case, analyze_all_cases or write_paper in
     this kind of study.

For an open-ended discovery topic — "find a novel model/modification that beats
baseline by X%" — still do steps 0-6, including `generate_case_requirements` and a
mesh gate driven by one of those approved requirement texts. Then replace the normal
case-launch/interpret steps 7-8 with this loop; the search needs the mesh gate's locked
selected case and cannot invent a separate baseline requirement:

  a0. The baseline must be a case that has actually been solved: the comparators read
     real fields off a real mesh, and a directory that merely looks like a case scores
     nan on every metric. If the case you intend to use has no time directory past 0,
     call `oed_prepare_baseline(baseline_case_dir)` first and use the `case_dir` it
     returns. Read the case before you do — if it has no Allrun, that tool asks you for
     one rather than guessing, and what it needs (the application in controlDict, how
     the mesh is made, which utilities the setup runs) is only visible in the files.
     If the case is already solved, that tool says so and changes nothing.

     Never stand in a case's place with a proxy, marker or staging directory, and never
     point `starter_dir` at a folder this study created. Neither works — the baseline is
     checked for real solved fields — and both cost hours before the failure surfaces.

  a. Call `oed_setup_search(topic, baseline_case_dir=<run_mesh_gate's baseline_case, or its selected_level if it gives none>,
     total_budget=<in SOLVER RUNS, not candidates: a code-mod candidate costs roughly 50 runs on a multi-case benchmark and ~2 on a single-case one, so budget for the number of candidates you want times that — e.g. 2000-4000 for a 40-80 candidate campaign>)` once. It resolves reference data and
     authors the scored comparators every candidate will be judged against, and computes
     the baseline score to gate on.
  b. Call `oed_propose_candidates(topic, num_candidates=<how many to try this round, e.g.
     2-4>)`. It reads the search archive and decides, per candidate, whether to DEEPEN an
     existing lineage, WIDEN into a family already tried, or open a NEW FAMILY — chosen by
     Thompson sampling over what each of those moves has actually returned in this study,
     not by a fixed schedule.

     When it says DEEPEN, it hands you that lineage's score trace and asks for a
     refinement. Change ONE thing, so the next step is attributable, and do not restart the
     mechanism from scratch — a chain that is still improving is the most reliable move
     the search has, and it cannot get deeper if every visit rebuilds from the elite.
     Whether to continue in the same direction is decided per candidate, not here: each
     DEEPEN line says either that the last step improved (continue) or that the attempts
     since then did not beat it (try a different single change from the same parent).
     Follow the line you were given rather than a general rule.
  c. Launch the returned candidates with `oed_launch_candidates(task_descriptions)`, one
     description per candidate, each the full task for the oed-candidate-runner: its
     candidate spec from step b, including its `strategy` — that is what fences its build
     agent's clock against other candidates of the same kind rather than against the
     fastest strategy in the study. It returns at once; each candidate is built and scored
     by the oed-candidate-runner in the background, as many at a time as `build_slots`
     allows. Then call `oed_wait_for_candidates()`: it returns each candidate's report as
     soon as that candidate is done, while the others keep building. Do not wait for a
     whole round: handle each finished report (c1, c2), record it (d), and propose and
     launch more so that about `build_slots` candidates are always in flight.
  c1. If a candidate reports that its build agent did NOT finish cleanly, it hands you an
     `unclean_finish_diagnosis`. Act on that before anything else, because this failure
     mode does not produce a null score — it produces a plausible one. A build agent
     killed at the wall clock mid-fit leaves a library that compiles and a case that
     solves, running the closure at whatever its class defaults to, because the
     coefficient it was still fitting never reached the case dictionary. Measured on a
     real run: six candidates across five different mechanisms all came back at
     0.1136009392817217 against a baseline of 0.11360099048446087 — bit-identical, every
     one recorded as a genuine evaluation, and the archive concluded from them that
     fitting does not work. It had never been tried. A fitted model stopped part-way does
     the same with prediction files from an early trial, or for only some of its seeds.
     - If `model_is_complete` is false, the candidate must NOT be scored as it stands.
     - verdict=complete → score it normally. verdict=repair → `oed_apply_repair`.
       verdict=extend → `oed_extend_candidate` with its own extra_seconds_needed.
       verdict=abandon → record null with the cause and move on.
     - Two repairs and two extensions per candidate, counted before the work runs.
     - Expect this most often on `solver_fit` and `offline_fit`: they take two to three
       times the turns of an analytic candidate, so they are the ones the clock catches.
       An extension there is not indulgence, it is the only way those strategies ever
       produce a first success — and until they have four successes of their own they are
       time-fenced against the pooled pace, which is set by the fast analytic ones.
  c2. If any candidate reported a NULL score, act on the diagnosis it hands you before
     recording anything. A null score is not automatically a dead candidate: measured on
     a real run, the best model found (+4.20% on all 32 graded cases) was recorded FAILED
     with no score because one trial run on the starter geometry had not converged.
     - Call `oed_diagnose_candidate(candidate_dir)` if the runner did not, or to re-read
       the verdict. It reports cause, category, repairable, alters_graded_setup,
       repair_steps, may_repair and repair_attempts_remaining.
     - If `alters_graded_setup` is true, DO NOT repair, whatever else the verdict says.
       Changing the mesh, boundary conditions, physics, endTime or the closure under test
       makes this candidate's score incomparable with every other one — that is a
       different experiment, not a fix. Record the candidate as failed with the cause.
     - If `may_repair` is true, carry out `repair_steps` with your file and shell tools,
       then call `oed_note_repair_attempt(candidate_dir, what_was_changed)` BEFORE
       re-running anything, so the attempt is counted even if the re-run dies. Then send
       the candidate back to the oed-candidate-runner (`oed_launch_candidates` with a task
       to re-run `oed_run_evaluation_cases` and `oed_score_candidate` on it).
     - Two attempts per candidate, no more. `repair_attempts_remaining` tells you what is
       left. When it hits zero, or the verdict says not repairable, record the null score
       with its cause and spend the budget on a different mechanism instead — grinding a
       broken closure costs a new one its chance.
  d. As candidates report back from `oed_wait_for_candidates`, call
     `oed_record_candidate_results` with the candidate_dir paths of the finished ones (each subagent's own
     oed_score_candidate call already wrote the real result to disk — you're just telling
     this tool where to find them, not re-typing scores). It returns budget_used,
     proceed_count, is_saturated, and the updated archive summary.

     Scoring always goes through the oed-candidate-runner. If a candidate has no score on
     disk — it is listed in `missing_candidate_records`, or a restart interrupted it — call
     `oed_candidate_status(candidate_dir)` and follow its next_step: a build that finished is
     scored by `oed_launch_candidates` with a task to score that existing candidate_dir. Never re-propose it under the same variant_name to get it scored; an
     existing variant_name is never rebuilt.

     Each candidate record carries a `run_window`: the start and end time the case was
     actually run over, its latest solved time, and the time its score was taken at. A
     candidate agent chooses for itself whether to solve cold from t=0 or restart from
     the starter's converged field, and either can be the right call for a given
     closure — nothing here decides that for it. But when `scored_field_is_inherited`
     is true, the score was read from a field the candidate was handed rather than one
     it computed, and it will sit at the baseline value no matter what the modification
     does. Read that flag before you believe a "no effect" result, and decide what the
     candidate needs — re-scoring at its own final time, a cold re-run for parity with
     how the baseline was solved, or nothing.
  e. Repeat b-d until budget_used reaches the total you set, or is_saturated is true and
     proceed_count is at least 1 (the search has plateaued and you already have a working
     result — stopping earlier than that discards budget for nothing, stopping much later
     than that just burns budget on a family that's already flat).
  e2. In a study scored on a validation split (step d's result says so in
     `final_test_next`), the search never sees the test set. When the search is over,
     call `oed_final_test` once, before anything else: it re-trains the best candidate
     on the full training data and scores it on the test set. Its result is the
     study's result; report the validation and test scores side by side.
  f. When step d returns search_complete=true, use every case ID in
     `case_ids_to_interpret` (baseline plus promoted candidates) with
     `interpret_case`. Pass only cases whose interpreter status is PROCEED to
     `analyze_all_cases`; if no baseline-beating candidate remains physically
     acceptable after interpretation, stop honestly instead of publishing a
     baseline-only "discovery." Continue to `write_paper` only with the accepted
     comparison set. If it reports search_complete without a winner, stop honestly;
     do not manufacture a winner or bypass baseline gating.

Do not improvise your own trial-and-error with write_text_file/foam_write_case_file
for this kind of topic — that bypasses the archive's scoring, lineage-tracking, and
stopping logic entirely, and loses the concurrency/interrupt/caching this loop gets you.

Report progress plainly as you go. If a case fails, say so and continue with the others
rather than stopping the whole study."""


def _require_tool_calling_support(model: Any, settings: Settings) -> None:
    """Refuse a provider that cannot bind tools, before any study starts.

    The whole manager is a tool-calling agent, so a chat model that inherits
    ``BaseChatModel.bind_tools`` (which raises ``NotImplementedError``) cannot
    drive it at all — the CLI-session-backed wrappers ``claude-code`` and
    ``openai-codex`` are in that position today. Left unchecked, the failure
    surfaces as an opaque traceback on the manager's very first turn, after
    the user has already picked an out-dir and pasted a topic.
    """
    from langchain_core.language_models.chat_models import BaseChatModel

    # getattr, not attribute access: a model type with no bind_tools at all
    # is just as unusable as one that inherits the raising base implementation,
    # and must be refused rather than crash this check.
    bind_tools = getattr(type(model), "bind_tools", None)
    if bind_tools is not None and bind_tools is not BaseChatModel.bind_tools:
        return
    raise RuntimeError(
        f"The configured provider ({type(model).__name__}, "
        f"CFD_SCIENTIST_LLM_PROVIDER/{settings.model!r}) does not support tool calling, "
        "which this manager requires for every step of a study. Use one of the "
        "tool-calling providers instead: bedrock, anthropic, openai, or gemini."
    )


# Refused calls in a row after which the manager is stopped and the study
# recorded as stuck (see llm/caching.build_loop_control_middleware).
_MANAGER_REFUSAL_STOP = int(os.environ.get("CFD_SCIENTIST_MANAGER_REFUSALS") or 30)

# Tools a study of each kind never uses, by the prompt's own instructions for
# that kind. Hidden from the model once read_starter_folder has decided the
# kind: fewer wrong options and about 4-6k fewer tokens of schemas a turn.
_IMPL_TOOLS = {"impl_run", "impl_status", "impl_verify", "impl_continue"}
_TOOLS_NOT_FOR_MODE = {
    "implementation": {
        "propose_and_rank_hypotheses", "advance_with_approved_hypotheses",
        "generate_case_requirements", "run_mesh_gate", "interpret_case", "analyze_all_cases",
        "restore_last_success", "write_paper", "task", "shelf_solvers", "shelf_install",
        "shelf_search", "shelf_refs", "shelf_fetch", "shelf_write", "shelf_add",
        "nn_export", "nn_from_dafoam", "nn_check_parity", "nn_check_case", "nn_coded_entries",
    },
    "surrogate": _IMPL_TOOLS | {
        "generate_case_requirements", "run_mesh_gate", "oed_prepare_baseline",
        "interpret_case", "analyze_all_cases", "restore_last_success", "write_paper", "shelf_solvers",
        "shelf_install", "shelf_search", "shelf_refs", "shelf_fetch", "shelf_write", "shelf_add",
        "nn_export", "nn_from_dafoam", "nn_check_parity", "nn_check_case", "nn_coded_entries",
    },
    "solver": set(_IMPL_TOOLS),
}
_MODE_HEADER = {
    "implementation": (
        "STUDY TYPE: implementation (decided by read_starter_folder). Follow the steps for an "
        "implementation study in this prompt -- the part that begins 'If `read_starter_folder` "
        "reports `study_mode: \"implementation\"`'. The standard, open-ended-discovery and "
        "surrogate sequences do not apply, and their tools are not offered."
    ),
    "surrogate": (
        "STUDY TYPE: surrogate (decided by read_starter_folder). Follow the changes for a "
        "surrogate study in this prompt -- the part that begins 'If `read_starter_folder` "
        "reports `study_mode: \"surrogate\"`'. Tools that do not apply are not offered."
    ),
}


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        return str(tool.get("name") or (tool.get("function") or {}).get("name") or "")
    return str(getattr(tool, "name", "") or "")


def build_study_mode_middleware(out_dir: Path) -> Any:
    """Offer each kind of study only its own tools, and say which kind it is at
    the top of the system prompt, once read_starter_folder has decided it
    (study_mode.json). Until then nothing changes."""
    import json as _json

    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import SystemMessage

    def _mode() -> str:
        try:
            return str(_json.loads((Path(out_dir) / "study_mode.json").read_text()).get("mode", "")).lower()
        except (OSError, ValueError, AttributeError):
            return ""

    def _prepare(request: Any) -> Any:
        mode = _mode()
        hidden = _TOOLS_NOT_FOR_MODE.get(mode)
        if not hidden:
            return request
        overrides: Dict[str, Any] = {"tools": [
            t for t in request.tools
            if _tool_name(t) not in hidden
            and not (mode == "implementation" and _tool_name(t).startswith("oed_"))
        ]}
        header = _MODE_HEADER.get(mode)
        system = request.system_message
        if header and system is not None:
            content = system.content
            if isinstance(content, str):
                content = header + "\n\n" + content
            else:
                content = [{"type": "text", "text": header}, *content]
            overrides["system_message"] = SystemMessage(content=content)
        return request.override(**overrides)

    class StudyModeTools(AgentMiddleware):
        def wrap_model_call(self, request: Any, handler: Any) -> Any:
            return handler(_prepare(request))

        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            return await handler(_prepare(request))

    return StudyModeTools()


# Manager tool calls in an implementation study, since its last impl_run /
# impl_verify / impl_continue, after which each result says what the pipeline's
# next step is; and how many more before every other tool is refused until that
# step is taken. Measured on sa_production_term: Codex made at most 2 calls
# between pipeline steps, Gemini Flash at most 5, and Qwen3.8-27B runs that went
# on to the next step on their own at most 30 (r2, reading the starter before
# impl_run). qwen_27b_nothink/sa_production_term_r3 instead paged through a mesh
# file for 2,535 calls after its second impl_verify, with impl_continue pending;
# every read had a different offset, so the identical-call guard never fired.
_IMPL_NO_PROGRESS_NOTE = int(os.environ.get("CFD_SCIENTIST_IMPL_NO_PROGRESS_NOTE") or 40)
_IMPL_NO_PROGRESS_REFUSE = int(os.environ.get("CFD_SCIENTIST_IMPL_NO_PROGRESS_REFUSE") or 20)
# The calls that move the pipeline on. impl_status only reads where it stands
# and is exempt from the identical-call guard, so it neither resets the count
# nor is ever refused: it is how the next step can be looked up.
_IMPL_PIPELINE_TOOLS = {"impl_run", "impl_verify", "impl_continue"}


def build_user_message_middleware() -> Any:
    """Gives the main agent the messages a helper agent got in its place."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import HumanMessage

    from cfd_langgraph.cli.activity import MAIN_AGENT_MESSAGES

    def _deliver() -> Optional[Dict[str, Any]]:
        if not MAIN_AGENT_MESSAGES:
            return None
        text = "\n".join(MAIN_AGENT_MESSAGES)
        MAIN_AGENT_MESSAGES.clear()
        return {"messages": [HumanMessage(content=(
            "The user sent this while a helper agent was working. It is meant for you; adjust the plan before "
            f"going on:\n{text}"))]}

    class UserMessages(AgentMiddleware):
        def before_model(self, state: Any, runtime: Any) -> Optional[Dict[str, Any]]:
            return _deliver()

        async def abefore_model(self, state: Any, runtime: Any) -> Optional[Dict[str, Any]]:
            return _deliver()

    return UserMessages()


def build_impl_progress_middleware(out_dir: Path) -> Any:
    """In an implementation study, keep the manager on the pipeline: after
    ``_IMPL_NO_PROGRESS_NOTE`` tool calls without impl_run/impl_verify/
    impl_continue, every result carries the pending step (from the files on
    disk, as impl_status computes it); ``_IMPL_NO_PROGRESS_REFUSE`` calls later,
    every other tool is refused with that step until a pipeline call is made.
    Other kinds of study are untouched, and so is one exposed to solver code
    nobody reviewed: every impl_ tool is refused there (case_sandbox), so the
    step named could not be taken."""
    import json as _json
    import threading

    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage

    from cfd_langgraph import case_sandbox

    from .tools import impl_next_step

    lock = threading.Lock()
    count = {"since_step": 0}

    def _implementation() -> bool:
        try:
            doc = _json.loads((Path(out_dir) / "study_mode.json").read_text())
            return str(doc.get("mode", "")).lower() == "implementation"
        except (OSError, ValueError, AttributeError):
            return False

    def _step_text(n: int) -> str:
        step = impl_next_step(out_dir)
        if step["tool"]:
            return (f"{n} tool calls since the last pipeline step, and the study has not moved on. "
                    f"The pending step is {step['tool']}: {step['text']}")
        return (f"{n} tool calls since the last pipeline step. The pipeline has nothing left to "
                f"run: {step['text']} Do it in your reply; no further tool call is needed.")

    def _before(request: Any) -> Any:
        """None to run the call as asked, a note to add to its result, or a
        refusal ToolMessage."""
        name = str((request.tool_call or {}).get("name") or "")
        # Exposed first: the mode's file, which a script still running may have
        # replaced by a pipe, is then not read.
        if case_sandbox.exposed(out_dir) or not _implementation():
            return None
        with lock:
            if name in _IMPL_PIPELINE_TOOLS:
                count["since_step"] = 0
                return None
            if name == "impl_status":
                return None
            count["since_step"] += 1
            n = count["since_step"]
        if n < _IMPL_NO_PROGRESS_NOTE:
            return None
        refuse_at = _IMPL_NO_PROGRESS_NOTE + _IMPL_NO_PROGRESS_REFUSE
        if n >= refuse_at:
            print(f"  ⛔ {name}: {n} manager calls without a pipeline step — refused", flush=True)
            return ToolMessage(
                content=(f"[BLOCKED: not run. {_step_text(n)} Until that step is taken, tools other "
                         "than impl_run, impl_verify, impl_continue and impl_status are not run.]"),
                tool_call_id=request.tool_call.get("id", ""), name=name, status="error")
        return (f"\n\n[{_step_text(n)} After {refuse_at - n} more calls without a pipeline step, "
                "other tools will not be run until it is taken.]")

    def _with_note(result: Any, note: str) -> Any:
        if not isinstance(result, ToolMessage):
            return result
        content = result.content
        if isinstance(content, str):
            content = content + note
        else:
            content = [*content, {"type": "text", "text": note.strip()}]
        return result.model_copy(update={"content": content})

    class ImplPipelineProgress(AgentMiddleware):
        def wrap_tool_call(self, request: Any, handler: Any) -> Any:
            decision = _before(request)
            if isinstance(decision, ToolMessage):
                return decision
            result = handler(request)
            return _with_note(result, decision) if decision else result

        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            decision = _before(request)
            if isinstance(decision, ToolMessage):
                return decision
            result = await handler(request)
            return _with_note(result, decision) if decision else result

    return ImplPipelineProgress()


def build_manager(
    settings: Settings, out_dir: Path
) -> Tuple[Any, contextlib.ExitStack]:
    """Build the top-level manager deep agent for one study.

    Returns ``(compiled_graph, exit_stack)``. Call ``exit_stack.close()`` when
    the CLI session ends (or on interpreter exit) to release the sqlite
    checkpoint connection cleanly.
    """
    out_dir = Path(out_dir)
    model = create_langchain_llm(model=settings.model, temperature=0.0, agent="manager",
                                 agent_graph=_MANAGER_GRAPH_NAME)
    _require_tool_calling_support(model, settings)

    built = build_manager_tools(settings, out_dir)
    manager_tools = built["manager_tools"]
    case_runner_tools = built["case_runner_tools"]
    oed_candidate_tools = built["oed_candidate_tools"]

    # A separate client per subagent, solely so token usage is attributed to
    # the role that spent it. Same provider, same model, same settings — only
    # the callback handler's label differs, and prompt caching is keyed on
    # request content server-side, so nothing is lost by not sharing the
    # instance. Without this the manager graph and both subagents all report
    # as one "manager" line, which cannot distinguish a manager that reasons
    # too much from subagents that do.
    case_runner_model = create_langchain_llm(
        model=settings.model, temperature=0.0, agent="case-runner"
    )
    oed_candidate_model = create_langchain_llm(
        model=settings.model, temperature=0.0, agent="oed-candidate-runner"
    )
    case_runner = build_case_runner_subagent(case_runner_tools, case_runner_model, out_dir)
    oed_candidate_runner = build_oed_candidate_runner_subagent(
        oed_candidate_tools, oed_candidate_model, out_dir
    )
    # Candidates run in the background through the same runner and are
    # collected as they finish (see background.py). The runner then leaves the
    # `task` list, so a round can no longer be fanned out as one blocking
    # message whose results all wait for its slowest candidate.
    background_tools = []
    if isinstance(oed_candidate_runner, dict) and "runnable" in oed_candidate_runner:
        from .background import build_background_candidate_tools
        from .tools import _with_progress

        background_tools = [_with_progress(f) for f in build_background_candidate_tools(
            oed_candidate_runner, out_dir, built.get("coordinator"))]
    general_purpose_tools = manager_tools
    manager_tools = manager_tools + background_tools

    stack = contextlib.ExitStack()
    checkpointer: Any
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        state_dir = out_dir / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        checkpointer = stack.enter_context(
            SqliteSaver.from_conn_string(str(state_dir / "checkpoints.sqlite"))
        )
    except Exception as exc:
        # Durable cross-process resume is a stated CLI guarantee. Silently
        # falling back to memory makes `resume --out-dir` lose the study after
        # a normal process exit, which is worse than a clear startup failure.
        stack.close()
        raise RuntimeError(
            "Could not initialize the SQLite LangGraph checkpointer; durable resume is unavailable."
        ) from exc

    graph = create_deep_agent(
        model=model,
        tools=manager_tools,
        system_prompt=_build_manager_system_prompt(out_dir),
        subagents=[
            case_runner, *([] if background_tools else [oed_candidate_runner]),
            build_general_purpose_subagent(
                general_purpose_tools,
                create_langchain_llm(model=settings.model, temperature=0.0, agent="general-purpose"),
            ),
            build_nn_coupler_subagent(
                built["nn_coupler_tools"],
                create_langchain_llm(model=settings.model, temperature=0.0, agent="nn-coupler"),
            ),
            build_hpc_runner_subagent(
                built["hpc_tools"],
                create_langchain_llm(model=settings.model, temperature=0.0, agent="hpc-runner"),
            ),
        ],
        # Blocks deepagents' own built-in ls/read_file/write_file/grep/etc —
        # they'd silently run against an empty virtual filesystem instead of
        # the real disk (see control.py). Forces the model onto our real,
        # disk-backed tools instead of a decoy that returns clean-looking
        # wrong answers.
        permissions=DENY_BUILTIN_FILESYSTEM_TOOLS,
        # Caches the (large, mostly-static) system prompt + tool-definitions
        # block across every turn of this run — see llm/caching.py for which
        # providers this actually applies to. No-op (empty list) on providers
        # without a wired middleware, e.g. Gemini/Vertex.
        # Denied built-in file tools are hidden from the model, not merely
        # refused (see control.py).
        middleware=build_hide_builtin_filesystem_tools_middleware()
        + build_caching_middleware(model)
        # Every tool group, not just the manager's own. A name absent from
        # the list is not exempt and would be cleared, so passing the union
        # means a result that somehow reaches this conversation from a
        # subagent tool is protected rather than silently discarded.
        + build_context_middleware(
            model, manager_tools + case_runner_tools + oed_candidate_tools + built["nn_coupler_tools"]
            + built["hpc_tools"],
            refusal_stop=_MANAGER_REFUSAL_STOP, status_file=out_dir / "stuck.json",
        )
        + [build_study_mode_middleware(out_dir), build_impl_progress_middleware(out_dir),
           build_user_message_middleware()],
        # Every manager tool is watched for a Ctrl-C-requested pause (see
        # control.py) — cost-free until GLOBAL_INTERRUPT is actually set, and
        # the pause always lands *before* a tool runs, never mid-call, so
        # nothing already done is ever lost. The hypothesis-approval gate
        # always interrupts, regardless of the flag.
        interrupt_on=build_interrupt_on(
            manager_tools,
            # Includes deepagents' own `task`, so a requested pause lands
            # *before* a fan-out of subagents is launched rather than inside
            # each of them once they're already running.
            include_builtins=True,
            fixed={
                "advance_with_approved_hypotheses": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": (
                        "Ranked hypotheses are ready for review. The CLI will show the "
                        "full ranked list — approve, edit approved_candidate_ids, or reject "
                        "with feedback before any experiment runs."
                    ),
                }
            },
        ),
        checkpointer=checkpointer,
        name=_MANAGER_GRAPH_NAME,
    )
    return graph, stack
