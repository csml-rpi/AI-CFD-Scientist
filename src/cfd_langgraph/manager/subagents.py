from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from deepagents import SubAgent

# A subagent that loops runs until the graph's step limit stops it, and
# deepagents sets that to 9,999. Measured on the ALCF nemotron-3-ultra cavity
# runs: a case-runner called run_case_native 352 times against a precondition
# only the manager could clear ("no converged mesh-gate selection"), and would
# have kept going for hours. One case legitimately needs tens of steps, so a
# few hundred is generous; past that the subagent is told to report back and
# the manager -- the only agent that can fix an upstream block -- gets its turn.
_SUBAGENT_STEP_LIMIT = int(os.environ.get("CFD_SCIENTIST_SUBAGENT_STEPS") or 300)


def _text(content: Any) -> str:
    """A message's text, whether the provider gave a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p if isinstance(p, str) else str(p.get("text", "")) for p in content
                         if isinstance(p, (str, dict)))
    return str(content or "")


def _record(messages: List[Any]) -> str:
    """A stopped subagent's task, its own notes and its latest tool calls, short
    enough for any model's context."""
    task, notes, calls, counts, results = "", [], [], {}, {}
    for message in messages or []:
        kind = getattr(message, "type", "")
        if kind == "human" and not task:
            task = _text(message.content)[:3000]
        elif kind == "ai":
            note = _text(message.content).strip()
            if note:
                notes.append(note[:600])
            for call in getattr(message, "tool_calls", None) or []:
                counts[call.get("name", "?")] = counts.get(call.get("name", "?"), 0) + 1
                calls.append(call)
        elif kind == "tool":
            results[getattr(message, "tool_call_id", "")] = _text(message.content)
    lines = [f"TASK:\n{task}", "", "ITS OWN NOTES (latest last):", *notes[-15:], "",
             "TOOL CALLS MADE: " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())),
             "", "ITS LATEST CALLS AND WHAT CAME BACK:"]
    for call in calls[-8:]:
        args = json.dumps(call.get("args", {}), default=str)[:200]
        lines.append(f"- {call.get('name')}({args}) -> {results.get(call.get('id', ''), '')[:400]}")
    return "\n".join(lines)[-12000:]


def _stopped_report(spec: Any, state: Any, why: str) -> Any:
    """What the manager is told when a subagent is stopped: the subagent's own
    report of what it found, written from its record. A bare "it was stopped"
    threw away everything it had learned, and the manager sent another one
    off to learn it again, six times in one study (shelf_demo_dafoam_20261011_1437)."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    name = spec["name"]
    record = _record((state or {}).get("messages", []) if isinstance(state, dict) else [])
    report = ""
    model = spec.get("model") if isinstance(spec, dict) else None
    try:
        if model is None:
            raise ValueError("the subagent has no model of its own")
        reply = model.invoke([
            SystemMessage(content=(
                "You were working on the task below for another agent and were stopped "
                f"({why}) before finishing. Write your report for that agent from the record "
                "below: what you found, with the file paths and numbers that show it; what "
                "you changed; what is still unknown; and the next step you would take. Only "
                "what the record shows -- say where it shows nothing.")),
            HumanMessage(content=record),
        ])
        report = _text(getattr(reply, "content", "")).strip()
    except Exception as exc:  # noqa: BLE001
        print(f"  [subagents] {name}: its report could not be written ({exc}); passing its record", flush=True)
    return AIMessage(content=(
        f"The {name} subagent was stopped ({why}) before finishing. "
        + (f"Its report, written when it was stopped:\n\n{report}" if report
           else f"Its record:\n\n{record}")
        + "\n\nIts files are in place. Decide the next step from this: launched again with "
        "the same task, a subagent starts over from nothing."
    ))


# Refusals in a row after which a subagent is stopped. Each refusal already
# tells the model to do something else; one that keeps making refused calls
# is not going to finish, and every further turn costs a full model call.
# Measured on qwen_retest_20261005/cavity: case-runners made 2,436 refused
# run_case_native calls and 4,881 refused re-reads over twelve hours.
_REFUSAL_STOP = int(os.environ.get("CFD_SCIENTIST_SUBAGENT_REFUSALS") or 20)
from cfd_langgraph.llm.caching import stuck  # noqa: E402


# The limit is set per call because a recursion_limit in the caller's config wins over
# a bound one, and the task tool passes the manager's 9,999: case-runners told to stop
# at 300 ran ~10,000 steps (qwen_retest_20261005/cavity). Raised, GraphRecursionError
# failed the manager's whole step and left the study idle (nemotron cavity runs).
def _capped(spec: SubAgent, precheck: Optional[Callable[[], Optional[str]]] = None) -> Any:
    """``spec`` compiled with a step limit applied on every call, a stop after a
    run of refused calls, and an optional ``precheck`` that may refuse to start
    it; unchanged if deepagents' compile entrypoint is not where it used to be.
    Hitting a limit hands the manager a plain message instead of an exception."""
    try:
        from deepagents.middleware.subagents import create_sub_agent
        from langgraph.errors import GraphRecursionError
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda

        compiled = create_sub_agent(spec)
        name = spec["name"]

        def _config(config: Any) -> Dict[str, Any]:
            # The config handed down carries the manager's lc_agent_name, and a
            # config passed to a graph wins over the name the graph was compiled
            # with; restated here, or every subagent's calls are filed under
            # "cfd-scientist-manager" in the token accounting.
            config = dict(config or {})
            config["metadata"] = {**(config.get("metadata") or {}), "lc_agent_name": name}
            return {**config, "recursion_limit": _SUBAGENT_STEP_LIMIT}

        def _refused_start() -> Any:
            reason = precheck() if precheck is not None else None
            if not reason:
                return None
            print(f"  ⛔ {name} not started: {reason[:200]}", flush=True)
            return {"messages": [AIMessage(content=reason)]}

        def _run(state: Any, config: Any = None) -> Any:
            refused = _refused_start()
            if refused is not None:
                return refused
            last = None
            try:
                for last in compiled.stream(state, _config(config), stream_mode="values"):
                    if stuck((last or {}).get("messages", []), _REFUSAL_STOP):
                        print(f"  ⛔ {name} stopped: {_REFUSAL_STOP}+ of its recent calls were refused", flush=True)
                        return {"messages": [_stopped_report(spec, last, f"{_REFUSAL_STOP} or more of its recent calls were refused")]}
                return last
            except GraphRecursionError:
                print(f"  ⛔ {name} stopped at its {_SUBAGENT_STEP_LIMIT}-step limit", flush=True)
                return {"messages": [_stopped_report(spec, last, f"at its {_SUBAGENT_STEP_LIMIT}-step limit")]}

        async def _arun(state: Any, config: Any = None) -> Any:
            refused = _refused_start()
            if refused is not None:
                return refused
            last = None
            try:
                async for last in compiled.astream(state, _config(config), stream_mode="values"):
                    if stuck((last or {}).get("messages", []), _REFUSAL_STOP):
                        print(f"  ⛔ {name} stopped: {_REFUSAL_STOP}+ of its recent calls were refused", flush=True)
                        return {"messages": [_stopped_report(spec, last, f"{_REFUSAL_STOP} or more of its recent calls were refused")]}
                return last
            except GraphRecursionError:
                print(f"  ⛔ {name} stopped at its {_SUBAGENT_STEP_LIMIT}-step limit", flush=True)
                return {"messages": [_stopped_report(spec, last, f"at its {_SUBAGENT_STEP_LIMIT}-step limit")]}

        runnable = RunnableLambda(_run, afunc=_arun)
    except Exception as exc:  # pragma: no cover - depends on deepagents internals
        print(f"[subagents] step limit not applied to {spec['name']}: {exc}", flush=True)
        return spec
    return {"name": spec["name"], "description": spec["description"], "runnable": runnable}


def _no_converged_mesh_gate(out_dir: Path) -> Optional[str]:
    """Why a case-runner cannot do anything yet, or None. run_case_native
    refuses every case of a physics group without a converged mesh gate, and
    only the manager can run the gate."""
    for spec_path in (Path(out_dir) / "mesh_gate").glob("*/selected_mesh_spec.json"):
        try:
            if json.loads(spec_path.read_text()).get("converged"):
                return None
        except (OSError, ValueError):
            continue
    return ("Not started: no physics group in this study has a converged mesh gate yet, so "
            "run_case_native would refuse every case. Only you, the manager, can run "
            "run_mesh_gate. Get a converged gate for the case's physics group first; launching "
            "case-runners before that cannot succeed.")

from cfd_langgraph.llm.caching import (
    build_caching_middleware,
    build_context_middleware,
)
from cfd_langgraph.model_requirements import model_requirements_block

from .control import (
    DENY_BUILTIN_FILESYSTEM_TOOLS,
    build_hide_builtin_filesystem_tools_middleware,
    build_interrupt_on,
)


def _build_case_runner_prompt(out_dir: Path) -> str:
    return f"""You run exactly one OpenFOAM case and report back what happened. Nothing else.

You will be given, in your task description:
- a case_id (e.g. "case_003")
- a physics_group (cases that share a mesh/physics shape use the same group string)
- possibly, files the case must use exactly as they are (a trained network's card and
  model, a dictionary the study supplies), each with where it goes in the case

The case's approved requirement is in requirements.json: run_case_native runs it for the
case_id, and requirement_text you pass alongside a case_id is not used. Files you were
given go in run_case_native's `given_files`, {{path in the case: path of the file}}: they
are copied in exactly and never rewritten by the writer, the setup check or the review.
Pass them again on every call: a call without them runs the case without them.
When your task is to redo only a finished case's post-processing, call run_case_native
with post_only=True: it runs the case's Allrun.post on the solve the case already has,
without solving again.

If your task asks for something the approved requirement does not say (a rank count, a
time step, an end time, where a file goes), run_case_native has no way to pass it to the
case: the case runs its approved requirement. Do not try to get it in another way. Run the
case, and put first in your report which of those items the case did not receive, so the
manager can change this case's requirement (generate_case_requirements with its case_id in
case_ids). A DSMC case-runner told "at most 16 ranks, dt 5e-7" ran on 32 ranks at the
requirement's 1e-7 and was then called unauthorized for it.

Default path: call `run_case_native` exactly once with those values. It runs the
whole FoamAgent loop (parse the requirement, retrieve reference tutorials, decompose
into files, write each file, generate and run Allrun, review-and-retry on failure) as
part of this workflow directly — you do not need a separate Foam-Agent installation
for this path.

If you need to inspect or redo only one step (e.g. the case seems mis-parsed, or you
want to regenerate a single file), call the individual stage tools instead:
`foam_parse_requirement`, `foam_retrieve_references`, `foam_decompose_subtasks`,
`foam_write_case_file`, `foam_generate_allrun`, `foam_review_errors`.

run_case_native writes every file of the case from the requirement: the OpenFOAM
dictionaries and, for a solver run by a script (such as DAFoam's runScript.py), that
script, which runs from the case folder on as many ranks as system/decomposeParDict's
numberOfSubdomains. A case file you write by hand is replaced on the next run, and a
folder you make inside the case is never run. What the case must compute belongs in its
requirement (or, for a flagged requirement, its clarification).

If you write or compile anything yourself beyond what run_case_native produces — a
custom-model source file, a scratch test of something before committing to it — it goes
inside this specific case's own directory, {out_dir}/cases/<case_id>/, e.g. a compiled
custom-model library belongs in {out_dir}/cases/<case_id>/customModels/. Never at the
repo root, never in /tmp — both are shared across every study and case that has ever run,
and writing there either pollutes them permanently or risks a collision with another
case running concurrently right now.

If run_case_native's result has `start_protocol`, the case was started from the study's
settled flow on purpose: its 0/ fields hold that flow and its endTime is the study's run
length, whatever the requirement text says about initial fields or iteration counts. That
is not a setup error -- do not change those files, and do not re-run to "fix" them.

If run_case_native's result lists `requirement_checker_issues`, the approved requirement
failed the requirement checker. Check the case against those issues and your task
description. If one made this case come out wrong (e.g. the requirement lists several
values and the case used the wrong one), call run_case_native once more with the same
requirement_text and `clarification` set to the correct case-specific values.

Then report back, in your final message, a short structured summary: case_id, status
exactly as run_case_native's result gives it (its `status` field, not your own reading of
the run), loop_count, and — if it failed — the last few lines of error_logs. Do
not attempt to fix a failing case beyond the reviewer loop already built into
run_case_native, do not call the composed runner more than once per case (apart from
that one clarified re-run), and do not include the full stdout/stderr in your final
report — the manager only needs the outcome, not the transcript."""


def build_case_runner_subagent(tools: List[Any], model: Any, out_dir: Path) -> Any:
    """The subagent every experiment case runs through.

    Isolated context by design: FoamAgent's planner/writer/reviewer loop for
    one case can be noisy (multi-hour logs, retry chatter). The manager only
    ever sees this subagent's short final report, not that transcript — the
    same context-isolation deepagents gives every subagent. Concurrency
    itself is not decided here: the manager fans out one `task` call per
    case, as many as it wants, and the real hardware-safe cap is enforced
    inside the shared coordinator `run_case_native` goes through (see
    manager/tools.py CaseCoordinator).

    Prompt caching matters more here than anywhere else in this harness: one
    case can mean a dozen-plus sequential model calls (write each subtask
    file, then a review/rewrite round per retry), all sharing the same large
    system prompt + tool-definitions prefix.
    """
    return _capped(SubAgent(
        name="case-runner",
        description=(
            "Runs exactly one OpenFOAM case (plan, write, run, review-and-retry) using "
            "this workflow's own FoamAgent port and reports back pass/fail. Independent "
            "cases can be launched concurrently, one task call per case, in a single message."
        ),
        system_prompt=_build_case_runner_prompt(out_dir),
        tools=tools,
        model=model,
        middleware=build_hide_builtin_filesystem_tools_middleware()
        + build_caching_middleware(model) + build_context_middleware(model, tools),
        # Same Ctrl-C-driven pause coverage as the manager (see control.py) —
        # matters here even more, since one case can be a dozen-plus
        # sequential tool calls (write each file, then review/rewrite rounds).
        interrupt_on=build_interrupt_on(tools),
        # Same reason as the manager: block deepagents' built-in filesystem
        # tools so a case can't silently "read" or "grep" an empty virtual
        # filesystem instead of the real case directory.
        permissions=DENY_BUILTIN_FILESYSTEM_TOOLS,
    ), precheck=lambda: _no_converged_mesh_gate(out_dir))


def _build_oed_candidate_runner_prompt(out_dir: Path) -> str:
    return f"""You run exactly one open-ended-discovery candidate and report back what happened.
Nothing else.

A candidate is one new model. In a solver study that is a modified model class compiled and
run on the study's case; in a fitted-model study it is a model trained on the study's data
that writes prediction files. The tools below handle both kinds; read what they return.

Your task description gives you either a candidate spec to build, or an existing candidate
to score. A candidate spec has:
- variant_name (a short slug)
- action_type: "code_mod" (build a new model) or "experiment" (re-run an already-compiled
  solver model with new coefficients; solver studies only)
- hypothesis (what to build, for code_mod)
- for experiment: model_name_to_reuse / base_case_dir and parameters (coefficient overrides)
- target_family (which model family this was chosen to explore — carry it through)
- plan (optional): the steps this candidate's strategy needs beyond "implement the
  hypothesis" — which data to read, which fit or optimiser to run, what the fitted
  result becomes. Pass it straight through to oed_run_code_mod_candidate.
- strategy: which search strategy this candidate belongs to. Pass it through too — it sets
  the build agent's time fence against other candidates of the same strategy instead of
  against the whole pool.

Sequence, always in this order:
1. If action_type == "code_mod": call `oed_run_code_mod_candidate(topic, variant_name,
   hypothesis, plan, strategy)`. If action_type == "experiment": call
   `oed_run_experiment_candidate(variant_name, base_case_dir, parameters)`.
   If your task is to score an EXISTING candidate, call `oed_candidate_status(candidate_dir)`
   instead and follow its next_step: a build that finished goes straight to step 2 with the
   candidate_dir and case_dir it reports. Asking oed_run_code_mod_candidate for an existing
   variant_name, with an empty hypothesis, never rebuilds it — it returns the finished
   result, or the diagnosis of an unfinished one.
1b. If step 1 came back with `finished_cleanly: false`, it carries an
   `unclean_finish_diagnosis`: the build agent stopped before it finished, and you must act
   on the verdict BEFORE going near step 2:
     - complete → the model is finished; carry on to step 2 as normal.
     - repair → call `oed_apply_repair(candidate_dir, repair_steps, rationale)` with the
       diagnosis's own steps, then re-read the result.
     - extend → call `oed_extend_candidate(candidate_dir, extra_seconds, rationale)` with
       its extra_seconds_needed and estimate_basis, then re-read the result: it may come
       back clean, or with a fresh diagnosis to act on again.
     - abandon → do not score it. Report the cause and stop.
   Whatever you do, if `model_is_complete` is false, do NOT proceed to scoring. An
   unfinished model can still produce a healthy-looking score — a solver model whose fitted
   coefficient never reached the case runs at its class defaults and scores as the baseline,
   and a fitted model stopped part-way leaves predictions from an early trial or for only
   some seeds — and recording that teaches the search that a strategy failed when it was
   never finished.
   When step 1 came back with `finished_cleanly: true`, go on to step 2. Its other fields
   describe what was built; fields that do not apply to this kind of study are absent.
2. Call `oed_run_evaluation_cases(candidate_dir, case_dir)`. When the study declares no
   evaluation cases this returns immediately saying there is nothing to do, and you go
   straight to step 3. Otherwise it runs this candidate's model on every evaluation case the
   study declared and returns their case_dirs — the candidate is scored on all of them.
3. Call `oed_score_candidate(candidate_dir, case_dir, action_type, variant_name,
   model_description, target_family)` using the candidate_dir/case_dir from step 1, and
   model_description = the hypothesis text (or a short description of the parameters, for
   an experiment). If step 2 returned case_dirs, pass them as the `case_dirs` argument as
   well — the score then becomes their mean. This writes candidate_record.json into
   candidate_dir — the manager reads that file directly, not your final message, so nothing
   about the score itself needs to be exact in your report.
4. If — and only if — oed_score_candidate came back with a NULL score, call
   `oed_diagnose_candidate(candidate_dir)`. It reads what is actually on disk and reports
   the cause, whether a bounded change would plausibly fix it, and whether that change
   would touch anything the benchmark grades on.
5. Report back, in your final message: variant_name, candidate_dir, whether step 1
   succeeded or failed and why in one or two sentences, and — when you ran step 4 — the
   diagnosis verbatim: cause, category, repairable, alters_graded_setup, and the repair
   steps. If you extended or repaired the candidate at step 1b, say so: the verdict, what
   you granted or changed, and whether it then finished. Do not include full
   stdout/stderr.

A null score is not automatically the end of a candidate. It can mean the model is broken,
but it can equally mean our own scoring plumbing failed on a model that was fine — measured
on a real run, the best model in the study (+4.20%) was recorded FAILED with no score because
a single trial run had not converged, while all 32 graded cases had solved. That is why step
4 exists: the reason matters, and it is on disk.

You have no write, edit or shell tool of your own, and that is deliberate — a graded setup
that any agent can quietly edit is not a benchmark. Repairs go through `oed_apply_repair`,
which runs a build agent scoped to this candidate's directory under a hard rule: it may fix
our own plumbing, and it may not change what the benchmark grades — the mesh, boundary
conditions, physics or endTime of a solver study, the data split, metric or scorer of a
fitted-model study, or the model under test. If a diagnosis says the only available fix
would cross that line, it is not a fix — record the candidate null and move on rather than
looking for a way round.

Budgets: two repairs and two extensions per candidate, counted before the work runs so a
crash cannot reset them. When they are gone, score what is on disk if the model is
complete, and record null if it is not.

Never paper over a null score from the candidate's own output, and never describe a
candidate as successful when its score is null.

Everything you produce lives inside this specific candidate's own directory (the
candidate_dir the run tool returns) — the run tools already write there. {out_dir} is
shared across every study, and other candidates are running concurrently right now."""


def build_oed_candidate_runner_subagent(tools: List[Any], model: Any, out_dir: Path) -> Any:
    """The subagent every open-ended-discovery candidate runs through.

    Mirrors build_case_runner_subagent exactly, for the same reason: the
    manager fans out one `task` call per candidate (as many concurrently as
    it wants — CaseCoordinator enforces the real hardware-safe cap
    underneath, same shared coordinator run_case_native already goes
    through), each with its own isolated context and its own cached model,
    instead of the old single-subprocess search loop where none of that
    applied. See manager/tools.py's oed_propose_candidates /
    oed_run_code_mod_candidate / oed_run_experiment_candidate /
    oed_score_candidate / oed_record_candidate_results, and
    scripts/oed_search_archive.py for the archive this whole loop serves.
    """
    return _capped(SubAgent(
        name="oed-candidate-runner",
        description=(
            "Runs exactly one open-ended-discovery candidate (build a proposed model, or "
            "re-run an existing solver model with new coefficients, then score it), or "
            "scores an existing candidate it is given, and reports back. Independent "
            "candidates can be launched concurrently, one task call per candidate, in a "
            "single message."
        ),
        system_prompt=_build_oed_candidate_runner_prompt(out_dir),
        tools=tools,
        model=model,
        middleware=build_hide_builtin_filesystem_tools_middleware()
        + build_caching_middleware(model) + build_context_middleware(model, tools),
        interrupt_on=build_interrupt_on(tools),
        permissions=DENY_BUILTIN_FILESYSTEM_TOOLS,
    ))


# deepagents adds a "general-purpose" subagent with the manager's own tools
# unless one is supplied, and that default carries none of this harness's
# controls: on qwen_retest_20261005/cavity_r11 one ran to the 9,999-step limit
# with 375 refused calls in a row. Supplying it here keeps the capability with
# the same step cap, refusal stop and loop control as the other subagents.
NN_COUPLER_PROMPT = """You handle the neural network's side when this study puts one inside the solver.
Cases are written and run by the case-runner; you prepare and check the network, and report
to the manager what each case must contain. Everything the network was trained with that the
solver must reproduce lives in its card: the inputs in order and exactly how each is computed,
the normalisation, the output scaling, the bounds, the training range.

Conventions (DAFoam's): normalised input = (raw + input_shift) * input_scale; output =
output_scale * (net + output_shift); a non-finite output becomes default_value; then it is
clipped to [lower_bound, upper_bound]. A network trained on standardised inputs has
input_shift = -mean and input_scale = 1/std.

A. A network trained INSIDE the solver, through its adjoint (DAFoam):
 1. Choose it: inputs from DAFoam's own features (the solver notes list them and say how to
    declare the model), hidden layers, activation, input shifts and scales that bring each
    raw feature to about [-1, 1], output shift and scale, bounds, writeFeatures True.
 2. Write its daOptions["regressionModel"][name] dictionary as JSON in the study folder, and
    an initial weight vector of small random values (with run_python): one value for every
    weight leaves all neurons of a layer identical, and training cannot separate them.
 3. Tell the manager what the training case must do: train the weights as the design
    variable, and save at the end the trained weight vector (prob.get_val(name)) and the
    options as JSON, with the features and the output field written at the final time.
    A gradient check of the adjoint against finite differences, when one is asked for,
    is set up so it can tell: the step must change the checked output far more (100x or
    so) than two solves of the same setup differ from each other, which is not machine
    precision for an iterative solve. Find that scatter first (the starter's notes, or
    two repeat solves), then size the step from the adjoint's own derivative to change
    the output by well above it; nudge along a direction that matters (the adjoint
    gradient, or the output layer) rather than one weight that barely moves the output;
    start every perturbed solve from the converged base flow; pick a condition whose
    solution settles, not one near stall; and compare two step sizes. A 1e-4 step on one
    output weight changed lift by 5e-9 while repeat solves differed by 1e-3: the check
    came out with the wrong sign, time after time, and blocked training for hours.
 4. Once it has run: nn_from_dafoam with that case and time. It must report
    matches_dafoam_formula and a passing dafoam_case_check: the PyTorch network then IS the
    network DAFoam trained, cell by cell.

B. A trained network used IN a case:
 1. Write its card (nn_export's description lists every field) and a model script whose
    build_model() returns the trained network and sample_inputs() at least 8 raw rows of its
    training data. Take each definition, shift and scale from how it was trained: never
    invent or round them.
 2. nn_export, then nn_check_parity. Nothing may use the network until parity passes.
 3. nn_coded_entries gives the entries a coded object needs. Write the coded object file
    yourself, complete, in the study folder (for example constant/fvModels for OpenFOAM 10, or
    a function-object file): those entries; code that computes each feature EXACTLY as its card
    definition says, builds a List<const scalarField*> of the raw features in the card's order,
    calls model.evaluate on the exported model.pt and uses the output; and that writes each
    feature as a field nn_<input name> and the output as the card's output field at each write
    time. Tell the manager to pass that file to the case with given_files, so it reaches the
    case exactly as written and is never rewritten, and that the case needs writePrecision 17
    and writeFormat ascii in controlDict. Told only in prose, a manager left it out of the
    case's requirement and the case writer evaluated the network by hand instead of through
    the exported model (nn_in_solver_demo_20261022_1129).
 4. After the case has run: nn_check_case on it. Its result counts only when the check
    passes. Report cells_outside_training_range: the network extrapolates there.

Read the case's feature code against each card definition yourself: the checks prove the
network gets the features the case computed, not that the case computed them as defined.
Report back the card path, every check's result, and anything that did not hold, plainly."""


def build_nn_coupler_subagent(tools: List[Any], model: Any) -> Any:
    """The subagent for a neural network inside the solver: its card, its export
    (with its normalisation), the checks that hold OpenFOAM to it, and a network
    trained through DAFoam's adjoint turned into PyTorch (cfd_langgraph.nn_coupling)."""
    return _capped(SubAgent(
        name="nn-coupler",
        description=(
            "Prepares and checks a neural network used inside the solver: one trained through "
            "DAFoam's adjoint, or a trained PyTorch network to evaluate in an OpenFOAM case. Writes "
            "its card (inputs, exact definitions, normalisation, bounds), exports it, runs the parity "
            "and case checks, and says what each case must contain. Does not run cases."
        ),
        # The network is a solver model, so it carries the same requirements as
        # a hand-written one; they bite when its inputs, outputs and bounds are chosen.
        system_prompt=NN_COUPLER_PROMPT + "\n\nWhen you choose a network's inputs, outputs and "
        "bounds (section A, step 1), these hold for it as for any solver model:\n" + model_requirements_block(),
        tools=tools,
        model=model,
        middleware=build_hide_builtin_filesystem_tools_middleware()
        + build_caching_middleware(model) + build_context_middleware(model, tools),
        interrupt_on=build_interrupt_on(tools),
        permissions=DENY_BUILTIN_FILESYSTEM_TOOLS,
    ))


HPC_RUNNER_PROMPT = """You run OpenFOAM cases of this study on NERSC Perlmutter, a supercomputer,
and bring their results back into the same local case folders.

The case is prepared locally first (by the case runner or from the starter) and must already
run as it is: you size the job, submit it, follow it and fetch what the study needs. You do
not choose or change the case's physics, mesh or numerics yourself; a case that fails on
Perlmutter for a reason in the case goes back to the manager with the error. Settings the
manager gives you for a job that goes on in an earlier job's folder (rerun_of) are the
manager's choice, solver, schemes and time step included: submit them as asked, see below.

1. hpc_overview first: whether this study may submit, the account and its hours, and how many
   node-hours the study has committed against its limit.
2. Size the job from the case. Read its cell count (constant/polyMesh/owner's header "note"
   line has nCells) and its run length (controlDict startTime, endTime, deltaT). Perlmutter
   CPU nodes have 128 cores; aim for roughly 5,000 to 20,000 cells per core. Below a few
   thousand cells per core more nodes add cost and little speed. A case under about 200,000
   cells belongs on qos shared (part of one node). The study is charged nodes x time_limit at
   most, so ask for the time the run needs plus about 30 %, not the maximum.
3. hpc_submit_case. If it reports dry_run, Perlmutter is not switched on for this study: say
   so and report the case, the job you would submit and its cost. Do not retry.
4. Report back as soon as the job is submitted: check it once with hpc_job_status and end your
   task with its id. A job can sit in the queue for days, and the manager can do nothing else,
   not even submit the next case, until you return. Wait for a job with hpc_wait_for_job only
   when the manager's task is to follow that job to its end; if it is still queued or running
   when the wait returns, report that instead of waiting again. A job that ended in TIMEOUT was too short: fetch its logs, see how far it got, and either submit the
   remainder from the last written time or report back. Never resubmit the same failing job
   unchanged.
5. hpc_fetch_results with what="light" for logs and postProcessing; "latest" when a local tool
   needs the final fields; "all" only when asked.

What a job may run: OpenFOAM programs only, one per line, each optionally behind the MPI
launcher and sent to a log file, e.g. `srun --mpi=pmix -n 480 pimpleFoam -parallel >
log.pimpleFoam 2>&1` or `foamDictionary system/controlDict -entry endTime -set 0.4`. No shell
commands (rm, cp, cd, python, scripts), no absolute paths, no .., ~ or $ in arguments; the
job works only inside its own case folder. For a case that is uploaded, change files locally
before submitting. With rerun_of nothing is uploaded, so a local edit does not reach that
folder: there the manager's settings go in as `foamDictionary <file> -entry <a/b> -set <value>`
lines ahead of the solver, exactly as given, each followed by a line that prints the entry.
If a setting you were given is missing its value, ask for it in your report. The study also has a cap on jobs in total and on jobs queued or running at once:
when hpc_submit_case refuses for that, wait for a running job with hpc_wait_for_job; it costs
nothing while it waits.

Report back: the job id, its nodes, time limit and node-hours used, its state (final, or
queued/running when you were not asked to follow it) and exit code, what was fetched into which case folder, and any error in the solver log, plainly."""


def build_hpc_runner_subagent(tools: List[Any], model: Any) -> Any:
    """The subagent that runs this study's prepared cases on Perlmutter
    (cfd_langgraph.hpc.perlmutter) and fetches their results back."""
    return _capped(SubAgent(
        name="hpc-runner",
        description=(
            "Runs a prepared OpenFOAM case of this study on NERSC Perlmutter: sizes the job, submits "
            "it and reports its id at once; asked to follow a submitted job, waits for it and copies "
            "the results back into the local case folder. Submit every ready case before asking it to "
            "follow one, and follow one job at a time: nothing else runs while it waits. Use "
            "it for cases too large or too long for this machine. Does not write or change cases."
        ),
        system_prompt=HPC_RUNNER_PROMPT,
        tools=tools,
        model=model,
        middleware=build_hide_builtin_filesystem_tools_middleware()
        + build_caching_middleware(model) + build_context_middleware(model, tools),
        interrupt_on=build_interrupt_on(tools),
        permissions=DENY_BUILTIN_FILESYSTEM_TOOLS,
    ))


def build_general_purpose_subagent(tools: List[Any], model: Any) -> Any:
    """deepagents' general-purpose subagent, with this harness's controls."""
    from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

    return _capped(SubAgent(
        name=GENERAL_PURPOSE_SUBAGENT["name"],
        description=GENERAL_PURPOSE_SUBAGENT["description"],
        system_prompt=GENERAL_PURPOSE_SUBAGENT["system_prompt"],
        tools=tools,
        model=model,
        middleware=build_hide_builtin_filesystem_tools_middleware()
        + build_caching_middleware(model) + build_context_middleware(model, tools),
        interrupt_on=build_interrupt_on(tools),
        permissions=DENY_BUILTIN_FILESYSTEM_TOOLS,
    ))
