from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langgraph.types import Command
from pydantic import BaseModel, Field

from cfd_langgraph.config import Settings, get_settings
from cfd_langgraph.utils import structured_output
from cfd_langgraph.llm.factory import create_langchain_llm
from cfd_langgraph.llm import token_usage_logger
from cfd_langgraph.manager import build_manager
from cfd_langgraph.cli import ui
from cfd_langgraph.cli.activity import BOARD, MAIN_AGENT_MESSAGES, STEERING_QUEUE
from cfd_langgraph.manager.control import GLOBAL_INTERRUPT

BANNER = "cfd-scientist  (Ctrl-C pauses before the next tool call, no work lost — press it again to force-quit instead of waiting)"

CONSOLE_BANNER = (
    "cfd-scientist — type at the bar below at any time, even mid-run.\n"
    "esc or ctrl-c pauses at the next tool-call boundary (nothing in flight is lost). /help for more."
)

_HYPOTHESIS_GATE_TOOL = "advance_with_approved_hypotheses"

# Whether the hypothesis gate stops for a human. Default off: in practice the
# gate was always answered "approve", so it cost a study an overnight stall for
# a decision nobody was actually making. `--ask-hypotheses` restores it.
AUTO_APPROVE_HYPOTHESES = True


def _install_sigint_handler() -> None:
    """First Ctrl-C: request a pause at the next tool-call boundary (see
    manager/control.py) and keep running — whatever's currently executing
    finishes normally, nothing is lost. Second Ctrl-C (any time after,
    whether the pause has landed yet or not): force-quit immediately."""

    def _handler(signum: int, frame: Any) -> None:
        # Set the flag before printing anything. Signal handlers re-enter on
        # the next SIGINT wherever the interpreter happens to be — including
        # partway through these prints — so a check-then-print-then-set order
        # let a fast double Ctrl-C take the "pause requested" branch twice and
        # never reach the force-quit.
        already_requested = GLOBAL_INTERRUPT.is_set()
        GLOBAL_INTERRUPT.request()
        if already_requested:
            print("\n\n-- force quit (second Ctrl-C) --")
            print("Whatever tool call is currently running is NOT stopped by this — if it")
            print("spawned a real subprocess (e.g. an OpenFOAM Allrun), that process keeps")
            print("running under its own PID; check `ps aux | grep Allrun` if unsure.")
            print("Nothing already completed is lost. Resume from the last completed step:")
            print("  python scripts/cfd_cli.py resume --out-dir <out-dir>")
            sys.exit(130)
        print("\n\n⏸  pause requested — finishing the current step, then stopping for input.")
        print("    (press Ctrl-C again to force-quit immediately instead of waiting)")

    signal.signal(signal.SIGINT, _handler)


# How a paused study collects one line from the user. The live console
# (cli/ui.py) supplies one backed by its own input bar; without a TTY the plain
# input() version below is used, so piped stdin and CI behave exactly as before.
# Returning None means "no more input" (EOF, or the console shutting down) and
# every caller treats it as `quit`: leave the interrupt unresolved so a later
# `resume` asks the same question again.
Asker = Callable[[str], Optional[str]]


def _plain_ask(prompt: str) -> Optional[str]:
    try:
        return input(prompt)
    except EOFError:
        return None


class _PlainTerminal:
    """Typed lines on the plain path when stdin is a terminal but stdout is
    not (a study run as ``cfd_cli ... | tee log`` in tmux): one thread owns
    stdin. A line typed while a pause is asking answers it, as input() did; a
    line typed while the study is busy is queued as a steering message and a
    pause is requested, as the live console does.

    Without it a message typed mid-run sat in stdin until the manager's whole
    turn ended: on the pitching-wing study "submit cases 1 and 2 now" waited
    behind a 47 h Perlmutter job (pitching_wing_rans_vs_iddes_20261214), and
    hpc_wait_for_job, which stops early for a queued message, never saw one.
    Piped stdin keeps input(): its lines are all there at once and are answers
    to prompts in order, not messages typed during a run."""

    def __init__(self) -> None:
        import queue
        import threading

        self._answers: "queue.Queue[Optional[str]]" = queue.Queue()
        self._lock = threading.Lock()
        self._asking = False
        threading.Thread(target=self._read, name="cfd-stdin", daemon=True).start()

    def _read(self) -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except (OSError, ValueError):
                line = ""
            if line == "":
                self._answers.put(None)
                return
            text = line.rstrip("\n")
            with self._lock:
                asking = self._asking
            if asking:
                self._answers.put(text)
            elif text.strip():
                STEERING_QUEUE.append(text)
                GLOBAL_INTERRUPT.request()
                print(f"\n✎ queued: {text}\n  (pausing at the next tool-call boundary to deliver it; "
                      "answer `send` there)", flush=True)

    def ask(self, prompt: str) -> Optional[str]:
        print(prompt, end="", flush=True)
        with self._lock:
            self._asking = True
        try:
            answer = self._answers.get()
            if answer is None:
                self._answers.put(None)  # end of input stays the end
            return answer
        finally:
            with self._lock:
                self._asking = False


def _thread_id_for(out_dir: Path) -> str:
    # One thread per study directory: resuming just means pointing at the
    # same out-dir again, no extra ID to remember or lose.
    return str(out_dir.resolve())


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _print_update_chunk(chunk: Dict[str, Any]) -> None:
    for node_name, update in chunk.items():
        if node_name == "__interrupt__":
            continue
        messages = (update or {}).get("messages") if isinstance(update, dict) else None
        if messages:
            last = messages[-1]
            content = getattr(last, "content", None)
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
            if content:
                print(f"[{node_name}] {str(content)[:400]}", flush=True)
                continue
        print(f"[{node_name}] updated", flush=True)


def _pending_interrupts(graph: Any, config: Dict[str, Any]) -> List[Any]:
    """Every interrupt currently pending on this checkpoint, not just the first.

    A fan-out is the normal case here, not an edge case: the manager is told
    to launch independent cases and OED candidates as several concurrent
    ``task`` calls in one message, and a Ctrl-C during that fan-out makes
    *each* subagent raise its own interrupt. Resuming with a bare
    ``Command(resume=...)`` while more than one is pending raises
    "When there are multiple pending interrupts, you must specify the
    interrupt id when resuming" — which, uncaught, killed the CLI and left
    the study permanently unresumable, since `resume --out-dir` re-entered
    the same checkpoint and hit the identical error.
    """
    snapshot = graph.get_state(config)
    pending: List[Any] = []
    for task in getattr(snapshot, "tasks", []) or []:
        for interrupt_obj in getattr(task, "interrupts", None) or []:
            pending.append(interrupt_obj)
    return pending


def _paused_in_helper(graph: Any, config: Dict[str, Any], actions: List[Dict[str, Any]]) -> bool:
    """Whether the paused calls are a helper agent's rather than the main
    agent's own, which are the ones in its latest message."""
    messages = (getattr(graph.get_state(config), "values", None) or {}).get("messages") or []
    calls = getattr(messages[-1], "tool_calls", None) if messages else None
    own = [(c.get("name"), c.get("args") or {}) for c in calls or []]
    return any((a.get("name"), a.get("args") or {}) not in own for a in actions)


def _describe_hypotheses(out_dir: Path) -> None:
    ranked = _read_json(out_dir / "hypotheses_ranked.json")
    if not ranked:
        print("  (hypotheses_ranked.json not found)")
        return
    print(f"  proposed={ranked.get('num_proposed')}  passed_critique={ranked.get('num_passed_critique')}")
    for c in ranked.get("ranked_hypotheses", []):
        idea = c.get("idea", {}) or {}
        print(f"  [{c.get('rank')}] {c.get('candidate_id')} — {idea.get('objective', '')[:120]}")
        rationale = c.get("rank_rationale")
        if rationale:
            print(f"       rationale: {rationale[:160]}")


def _handle_interrupt(
    graph: Any, config: Dict[str, Any], out_dir: Path, pending: List[Any], ask: Asker
) -> None:
    """Show every pending request and collect one decision covering them all.

    Two kinds of pause land here, told apart by which tool was intercepted:
    the fixed hypothesis-approval gate (always fires), or a Ctrl-C-requested
    pause on whatever tool call was about to run next (see control.py). In
    both cases the tool calls in ``action_requests`` have NOT executed yet —
    that's what makes this safe: there's nothing partial to lose, because
    nothing has started.

    ``pending`` may hold several interrupts at once (one per concurrently
    launched subagent). The same verb applies to all of them: they are the
    one fan-out the user just asked to pause, and answering them
    individually would mean N prompts for a decision the user makes once.
    """
    per_interrupt_actions = [(i, (i.value or {}).get("action_requests", []) or []) for i in pending]
    all_actions = [a for _i, actions in per_interrupt_actions for a in actions]
    is_hypothesis_gate = any(a.get("name") == _HYPOTHESIS_GATE_TOOL for a in all_actions)

    print("\n-- paused --")
    if len(pending) > 1:
        print(f"({len(pending)} concurrent calls are paused — your answer applies to all of them)")
    for i, action in enumerate(all_actions):
        print(f"[{i}] {action['name']}({json.dumps(action.get('args', {}))})")
        if action.get("description"):
            print(f"    {action['description']}")

    # Anything the user typed into the chat bar while this step was running.
    # Delivered here rather than sooner because this is the first moment the
    # graph is stopped with nothing in flight (see manager/control.py).
    queued = list(STEERING_QUEUE)

    if is_hypothesis_gate and AUTO_APPROVE_HYPOTHESES:
        # Approve the proposed shortlist without asking.
        #
        # The gate was built as a human checkpoint, and in practice every
        # invocation of it was answered "approve" -- a prompt that only ever
        # has one answer is not a decision point, it is a place the study
        # stops overnight waiting for someone to type. What the gate actually
        # protects is downstream: run_case refuses to run without a
        # hypotheses_approved.json on disk, and approving here still writes
        # that file, so the enforcement is unchanged. Only the asking is gone.
        #
        # Still printed, because "which hypotheses became experiments" is a
        # fact about the study that has to be visible somewhere.
        print("\n-- hypothesis gate: auto-approving --")
        # The approval tool records who approved: without this it wrote
        # "human_review: approved" for every auto-approval, and a manager's
        # own amendment, noted as "human-requested", stood in the record as a
        # human decision (shelf_demo_dafoam_20261019_1057, 2026-10-20).
        os.environ["CFD_SCIENTIST_HYPOTHESES_AUTO_APPROVED"] = "1"
        _describe_hypotheses(out_dir)
        for action in all_actions:
            if action.get("name") == _HYPOTHESIS_GATE_TOOL:
                ids = (action.get("args") or {}).get("approved_candidate_ids") or []
                print(f"   approved: {', '.join(map(str, ids)) if ids else '(the proposer supplied none)'}")
        print("   (run with --ask-hypotheses to review these by hand instead)")
        # Stream the resume rather than returning it: this function drives the
        # graph itself and returns None. Returning a Command here would have
        # approved the gate and then never resumed the run.
        for chunk in graph.stream(
            Command(resume={
                i.id: {"decisions": [{"type": "approve"} for _ in actions]}
                for i, actions in per_interrupt_actions
            }),
            config=config, stream_mode="updates",
        ):
            _print_update_chunk(chunk)
        return

    if is_hypothesis_gate:
        print("\nranked hypotheses:")
        _describe_hypotheses(out_dir)
        prompt = "\n> inspect / approve / edit <ids,comma,separated> / reject [reason] / quit\n> "
    else:
        print("\n(paused — the call above hasn't run yet, nothing is lost)")
        if queued:
            print("\nyour queued message(s):")
            for message in queued:
                print(f"  ✎ {message}")
            prompt = (
                "\n> send (deliver the message above instead of running this call) / "
                "continue / step / inspect / quit\n> "
            )
        else:
            prompt = "\n> continue (run it, keep going freely) / step (run it, pause again before the next one) / inspect / quit\n> "

    while True:
        answer = ask(prompt)
        if answer is None:
            # EOF on the plain path, or the live console shutting down. Treat
            # it as `quit`: leave the interrupt unresolved in the checkpoint
            # so `resume` asks the same question again, rather than crashing
            # out of a paused study.
            print(f"\nPaused (end of input). Resume later with the same --out-dir {out_dir}")
            sys.exit(0)
        cmd = answer.strip()
        if not cmd:
            continue
        verb, _, rest = cmd.partition(" ")
        verb = verb.lower()

        if verb == "inspect":
            if is_hypothesis_gate:
                _describe_hypotheses(out_dir)
            else:
                print(f"out-dir: {out_dir}")
                for p in sorted(out_dir.rglob("*.json"))[:50]:
                    print(f"  {p.relative_to(out_dir)}")
            continue
        if verb == "quit":
            # Deliberately doesn't resolve the pending interrupts — they're
            # left exactly as-is in the checkpoint. `resume` later finds the
            # same decision point and asks the same question again.
            print(f"Paused. Resume later with the same --out-dir {out_dir}")
            sys.exit(0)

        def decisions_for(actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if verb == "send":
                # A rejection is the only channel LangGraph's HITL resume has
                # for handing text back to the model mid-run, and it is the
                # right one here: the call is cancelled *before* running, the
                # model reads the message as the reason, and re-plans. Framed
                # explicitly as the user speaking so it is not mistaken for a
                # tool error.
                note = "\n".join(queued)
                return [
                    {
                        "type": "reject",
                        "message": (
                            "The user interrupted to say this — read it and adjust the plan "
                            f"before retrying anything:\n{note}"
                        ),
                    }
                    for _ in actions
                ]
            if verb == "edit":
                ids = [x.strip() for x in rest.split(",") if x.strip()]
                out = []
                for action in actions:
                    edited_args = dict(action.get("args", {}))
                    edited_args["approved_candidate_ids"] = ids
                    out.append({"type": "edit", "edited_action": {"name": action["name"], "args": edited_args}})
                return out
            if verb == "reject":
                return [{"type": "reject", "message": rest or "Rejected by reviewer."} for _ in actions]
            return [{"type": "approve"} for _ in actions]

        if verb in ("approve", "edit", "reject") and is_hypothesis_gate:
            # The hypothesis gate always interrupts, flag or no flag. If the
            # flag happens to be set (a Ctrl-C landed while this prompt was
            # up), answering the gate is not a request for single-step mode —
            # clear it, and say so, rather than silently pausing before every
            # subsequent tool call with no explanation.
            if GLOBAL_INTERRUPT.is_set():
                GLOBAL_INTERRUPT.clear()
                print("(a pending Ctrl-C pause request was cleared; press Ctrl-C again to pause)")
            break
        if verb == "send" and queued and not is_hypothesis_gate:
            # A pause inside a helper hands the message to that helper, which
            # finishes its own errand and says nothing of it: "submit nothing
            # more" twice never reached the manager
            # (pitching_wing_rans_vs_iddes_20261214, 2026-12-26).
            if _paused_in_helper(graph, config, all_actions):
                MAIN_AGENT_MESSAGES.extend(queued)
                print("(a helper agent was working; the main agent reads your message as soon as it is back)")
            STEERING_QUEUE.clear()
            GLOBAL_INTERRUPT.clear()
            break
        if verb in ("continue", "step") and not is_hypothesis_gate:
            if queued:
                # Keeping them queued would silently re-prompt at every later
                # pause for a message the user chose not to send. Dropping
                # them here, loudly, is the honest option.
                STEERING_QUEUE.clear()
                print("(your queued message was discarded — retype it to send)")
            if verb == "continue":
                GLOBAL_INTERRUPT.clear()
            # "step" leaves GLOBAL_INTERRUPT set on purpose — the next tool
            # call pauses here again, same as a debugger's step-over.
            break
        print("Unrecognized command for this pause.")

    # One resume value per pending interrupt, keyed by interrupt id. The
    # unkeyed {"decisions": [...]} form is only legal when exactly one
    # interrupt is pending; keying by id is accepted in both cases, so this
    # single path covers a lone hypothesis gate and an N-way fan-out alike.
    resume_cmd = Command(
        resume={
            interrupt_obj.id: {"decisions": decisions_for(actions)}
            for interrupt_obj, actions in per_interrupt_actions
        }
    )
    # Streamed, not invoked: graph.invoke() would drive the run to completion
    # (or the next pause) with its node updates discarded, so everything after
    # the first pause went silent for the rest of the session.
    for chunk in graph.stream(resume_cmd, config=config, stream_mode="updates"):
        _print_update_chunk(chunk)


def _stream_until_interrupt_or_done(
    graph: Any, payload: Any, config: Dict[str, Any], out_dir: Path, ask: Asker
) -> None:
    pending = _pending_interrupts(graph, config)
    if pending and payload is not None:
        # The message would otherwise be thrown away. A paused graph cannot be
        # driven by a fresh input -- it has to be resumed through its pending
        # interrupts -- and this branch used to just skip the stream call,
        # taking the payload with it. Silently: the session printed nothing,
        # the interrupt prompt appeared as if the user had said nothing, and
        # answering "continue" carried on the plan the message existed to
        # redirect. Observed on ph_codex_20260902_1806, where an instruction to
        # stop rebuilding setup_staging vanished and the manager went straight
        # back to rebuilding setup_staging.
        #
        # Write it into the thread's own message channel instead. The pending
        # calls still resolve first -- they are already in flight and their
        # results are owed to the model -- but the instruction is sitting in
        # the history when the model next speaks, which is the whole point of
        # having typed it.
        graph.update_state(config, payload)
        print("  (your message was added to the thread; it takes effect after "
              "the paused call above resolves)", flush=True)
    elif not pending:
        for chunk in graph.stream(payload, config=config, stream_mode="updates"):
            _print_update_chunk(chunk)
        pending = _pending_interrupts(graph, config)

    # _handle_interrupt streams the resumed run itself, so by the time it
    # returns the graph has already run on to completion or to the next set
    # of pauses — just re-read the checkpoint and loop.
    while pending:
        _handle_interrupt(graph, config, out_dir, pending, ask)
        pending = _pending_interrupts(graph, config)

    print("\nDone (or waiting on the next stage). Check the out-dir for artifacts.")


# How many times a failed step is retried on its own before the session goes
# idle and waits for a person. Four in a row, on a minute-scale ladder, covers
# every transient fault measured so far without letting a genuinely broken
# study spin.
_AUTO_RETRY_ATTEMPTS = 4
_AUTO_RETRY_DELAYS = (60, 120, 240, 480)
_AUTO_RETRY_MESSAGE = "retry that step"


# How many times in a row the session will restart a search that says it is
# not finished. Bounded because the point is to survive a manager that stops
# early, not to argue with one that has genuinely run out of things to try:
# five nudges that all end the same way is itself the answer.
_AUTO_CONTINUE_ATTEMPTS = 5
_AUTO_CONTINUE_MESSAGE = (
    "You stopped, but the search is not complete. Do not re-run setup and do not "
    "re-do earlier stages. Call oed_propose_candidates for the next round and "
    "carry on the loop until the stop conditions actually hold."
)


_AUTO_SETUP_MESSAGE = (
    "You stopped before the study was set up, and no tool call was made in that "
    "turn. Do not describe what you would do next — issue the next tool call now. "
    "If a step failed, retry it or diagnose it with a tool; do not narrate the plan "
    "and stop."
)


def _setup_incomplete(out_dir: Path) -> Optional[Dict[str, Any]]:
    """True when a study stopped before it could possibly be finished.

    ``_search_incomplete`` below only speaks once the search has recorded a
    round, because before that there is no search_status.json to read. That
    left the whole of setup -- starter reading, literature, hypotheses,
    comparator authoring, baseline scoring -- with no auto-continue at all, and
    a model that ends a turn with prose and no tool call parks the study there.
    LangGraph reads "no tool calls" as the agent choosing to stop, so nothing
    downstream can tell that apart from a finished study.

    Measured on the four-model comparison: llama-4-maverick and gemma-4 each
    idled inside eleven minutes this way -- gemma immediately after writing a
    valid objective contract, so it was not blocked on anything, it simply
    stopped. gpt-5.6-sol did not do it once in 28 hours on the same code. The
    weaker the model, the more often a turn comes back as narration instead of
    a call, and an unattended overnight study is exactly where that costs most.

    search_config.json is the milestone: setup writes it last, and until it
    exists the study definitionally has not finished. Once it exists this stops
    firing and _search_incomplete takes over, so the two never overlap.
    """
    # An implementation study has no search to set up; whether it is done is
    # its own status file's call (see _implementation_incomplete).
    if _study_mode_of(out_dir) == "implementation":
        return None
    # Nor does a prescribed study: its setup ends when its cases are planned,
    # and search_config.json is never written. Read as a search, every stop
    # it ever made was "setup unfinished": the push sent a DAFoam study that
    # had written its paper and reported its verdict back to work, ten times
    # in four days (shelf_demo_dafoam_20261015_1318).
    if _prescribed(out_dir) and (out_dir / "requirements.json").is_file():
        return None
    disc = out_dir / "open_ended_discovery"
    if (disc / "search_config.json").is_file():
        return None
    state = {}
    try:
        state = json.loads((out_dir / "state.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or state.get("status") != "running":
        return None
    return {"stage": state.get("current_stage") or "setup"}


def _prescribed(out_dir: Path) -> bool:
    """Whether the brief fixes the study's cases (prescribed_study.json), so it has no search."""
    try:
        doc = json.loads((out_dir / "prescribed_study.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("prescribed") is True


def _study_mode_of(out_dir: Path) -> str:
    try:
        doc = json.loads((out_dir / "study_mode.json").read_text())
    except (OSError, ValueError):
        return ""
    return str((doc or {}).get("mode") or "").strip().lower() if isinstance(doc, dict) else ""


_AUTO_IMPLEMENTATION_MESSAGE = (
    "The implementation study is not finished. Call impl_status and carry on with the step "
    "it names -- impl_run, impl_verify or impl_continue -- until impl_verify accepts the work "
    "or the continuations are used up, then report the verdict."
)


def _implementation_incomplete(out_dir: Path) -> Optional[Dict[str, Any]]:
    """For an implementation study, whether it has reached its own end.

    Done means implementation/status.json says complete: accepted by
    impl_verify, or checked with every continuation used. Anything short of
    that while the study is marked running is a pause, not an end -- the same
    distinction _setup_incomplete and _search_incomplete draw for the other
    kinds of study."""
    if _study_mode_of(out_dir) != "implementation":
        return None
    try:
        status = json.loads((out_dir / "implementation" / "status.json").read_text())
    except (OSError, ValueError):
        status = {}
    if isinstance(status, dict) and status.get("complete"):
        return None
    try:
        state = json.loads((out_dir / "state.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or state.get("status") != "running":
        return None
    return {"stage": "implementation"}


def _search_incomplete(out_dir: Path) -> Optional[Dict[str, Any]]:
    """The search's own verdict when it says it is unfinished, else None.

    oed_record_candidate_results decides `search_complete` from budget and
    saturation and writes it to search_status.json. This only reads it back.
    Nothing here judges whether a study should continue -- the study already
    said, and a manager that stops anyway is contradicting its own tool.

    Returns None for every non-open-discovery run, because for those there is
    no computed verdict to honour and "finished" is a judgement rather than a
    fact. An open-ended search that is set up (search_config.json) but has not
    recorded a round yet cannot be complete either: search_status.json is only
    written when a round is recorded. Treating that as "no verdict" parked
    search-ablation study cnocap_s2 for 12 h at 117/150 runs on 2026-11-15,
    after a provider 401 mid-round: the retried step ended with a summary
    turn and nothing had been recorded yet, so nothing carried on.
    """
    oed = out_dir / "open_ended_discovery"
    status = None
    try:
        raw = (oed / "search_status.json").read_text()
        status = json.loads(raw)
    except OSError:
        if (oed / "search_config.json").is_file():
            return {"search_complete": False, "budget_used": "no round recorded yet",
                    "budget_total": "?", "is_saturated": False}
        return None
    except ValueError:
        return None
    if not isinstance(status, dict) or status.get("search_complete") is not False:
        return None
    return status


_STAGE_ORDER = (
    ("routing_done", "routing"),
    ("literature_done", "literature"),
    ("hypothesis_done", "hypotheses"),
    ("requirements_done", "case requirements"),
    ("metric_setup_done", "metric setup"),
)


def _resume_summary(out_dir: Path) -> List[str]:
    """Where this study stands, for someone who has just sat down at it.

    Deliberately read off the artifacts on disk rather than the conversation:
    after a crash or an overnight stall the thread's last words are about
    whatever failed, while the files say what actually finished.
    """
    lines = ["", "  Resuming — nothing runs until you say so.", ""]
    state = {}
    try:
        state = json.loads((out_dir / "state.json").read_text())
    except (OSError, ValueError):
        pass
    if state.get("topic"):
        lines.append(f"  topic         {str(state['topic'])[:96]}")
    if state.get("current_stage"):
        lines.append(f"  last stage    {state['current_stage']}")

    done = [
        label for name, label in _STAGE_ORDER
        if (out_dir / "checkpoints" / f"{name}.json").is_file()
    ]
    lines.append(f"  completed     {', '.join(done) if done else '(nothing checkpointed)'}")

    artifacts = [
        name for name in (
            "lit.json", "starter_understanding.json", "requirements.json",
            "hypotheses_approved.json", "study_metrics.json", "analysis.json",
        )
        if (out_dir / name).is_file()
    ]
    lines.append(f"  on disk       {', '.join(artifacts) if artifacts else '(none)'}")

    discovery = out_dir / "open_ended_discovery"
    if discovery.is_dir():
        history = discovery / "history.json"
        count = 0
        try:
            entries = json.loads(history.read_text())
            count = len(entries) if isinstance(entries, list) else 0
        except (OSError, ValueError):
            pass
        lines.append(f"  search        {count} candidate(s) recorded")

    cases = out_dir / "cases"
    if cases.is_dir():
        lines.append(f"  cases         {len([d for d in cases.iterdir() if d.is_dir()])}")

    lines += [
        "",
        "  Tell it which stage to pick up and what to read. Type 'continue' to",
        "  let it carry on from the checkpoint on its own, or /quit to stop.",
        "",
    ]
    return lines


def _drive_study(
    graph: Any,
    payload: Any,
    config: Dict[str, Any],
    out_dir: Path,
    ask: Asker,
    next_message: Callable[[], Optional[str]],
) -> None:
    """Run the study, then keep the session open for follow-up turns.

    The study reaching the end of its plan is not the end of the
    conversation: the user still wants to ask about a result, correct
    something, or push the search further. Each follow-up is a new turn on the
    same thread ID, so the whole checkpointed history is still there.
    """
    auto_retries_left = _AUTO_RETRY_ATTEMPTS
    auto_continues_left = _AUTO_CONTINUE_ATTEMPTS
    while True:
        if payload is None:
            # A resume reaches here with no payload, and handing LangGraph a
            # None input does not mean "wait for me" -- it means "continue from
            # the checkpoint". So the manager woke up mid-thought and started
            # working immediately, before the person who typed `resume` could
            # say what they wanted done. Measured on run ph_codex_20260902_1806:
            # 47 tool calls of source-code reading in the first 2m23s, while the
            # instruction meant to redirect it sat unsent in the input box, and
            # 24 more after it landed because the model was already committed to
            # a line of enquiry.
            #
            # A resume is a person sitting down at a study, and what they need
            # first is to see where it stands and say where to go next. So show
            # that and block. Continuing from the checkpoint untouched is still
            # one word away -- "continue" -- it is just no longer the default
            # that happens before anyone can object.
            for line in _resume_summary(out_dir):
                print(line, flush=True)
            BOARD.note("idle")
            text = next_message()
            if not text:
                return
            BOARD.note("")
            payload = {"messages": [{"role": "user", "content": text}]}
            continue
        try:
            _stream_until_interrupt_or_done(graph, payload, config, out_dir, ask)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            # A study is hours of work behind a checkpoint. Ending the session
            # on one exception throws away the live graph and makes the user
            # restart the process; measured on a real run, a single dropped
            # HTTPS stream after 587s of a `generate_case_requirements` turn
            # killed everything. The checkpoint survives either way, so stay
            # up.
            print(f"\n✗ that step failed: {type(exc).__name__}: {exc}", flush=True)
            from cfd_langgraph.llm.retry import describe_wait, provider_quota_reset_s

            # A usage limit that resets in hours or days is a wall, not a blip.
            # Retrying the step, or nudging the search to carry on, only spends
            # those hours hitting it again -- on 2026-09-13 both codex studies
            # did exactly that against a limit 5.4 days from resetting.
            quota_wait = provider_quota_reset_s(exc)
            if quota_wait is not None:
                print(
                    "  the model provider's usage limit is used up; it accepts requests "
                    f"again in {describe_wait(quota_wait)}. Not retrying, and nothing "
                    "completed is lost: resume this study after that, or /quit.",
                    flush=True,
                )
                auto_retries_left = 0
                auto_continues_left = 0

            # Staying up is not the same as continuing, and this used to
            # conflate them: it printed "type an instruction to continue" and
            # then blocked on stdin. Overnight there is nobody to type, so a
            # provider blip that clears in a minute cost the entire night
            # instead -- observed repeatedly on one evening of 429s, empty
            # assistant turns, a read timeout and a response.failed, each of
            # which left a study idle for hours with its checkpoint intact and
            # nothing driving it.
            #
            # The per-call ladders in codex_oauth and factory sit INSIDE one
            # model call. This is a level above them: once a call has spent its
            # own retries and the exception propagates, nothing tried again.
            # Retry the step itself, on a slower ladder, then hand back to the
            # human -- so an unattended run rides out a transient fault while a
            # genuinely broken study still stops rather than spinning.
            if auto_retries_left > 0:
                attempt = _AUTO_RETRY_ATTEMPTS - auto_retries_left + 1
                delay = _AUTO_RETRY_DELAYS[
                    min(attempt - 1, len(_AUTO_RETRY_DELAYS) - 1)
                ]
                auto_retries_left -= 1
                print(
                    f"  auto-retrying that step in {delay}s "
                    f"(attempt {attempt}/{_AUTO_RETRY_ATTEMPTS}); "
                    f"nothing completed is lost. Type anything, or /quit, to take over.",
                    flush=True,
                )
                BOARD.note(f"retrying in {delay}s")
                time.sleep(delay)
                BOARD.note("")
                payload = {"messages": [{"role": "user", "content": _AUTO_RETRY_MESSAGE}]}
                continue
            if quota_wait is None:
                print(
                    "  auto-retries exhausted. Type an instruction to continue "
                    "(e.g. 'retry that step'), or /quit to stop.",
                    flush=True,
                )
        else:
            # A turn that got through resets the budget, so a long study is
            # not capped at four recoveries for its whole life -- only at four
            # in a row, which is what distinguishes a blip from a wall.
            auto_retries_left = _AUTO_RETRY_ATTEMPTS
        # A turn that ends cleanly is not the same as a study that is finished,
        # and this used to treat them identically -- park, and wait for a human
        # who is asleep. An open-ended search publishes its own verdict, so
        # when that verdict says unfinished, say so and carry on rather than
        # accepting a stop the search itself contradicts.
        status = _search_incomplete(out_dir)
        if status is not None and auto_continues_left > 0:
            attempt = _AUTO_CONTINUE_ATTEMPTS - auto_continues_left + 1
            auto_continues_left -= 1
            print(
                f"\n  the search reports search_complete=false "
                f"(budget {status.get('budget_used')}/{status.get('budget_total')}, "
                f"saturated={status.get('is_saturated')}) — continuing it "
                f"[{attempt}/{_AUTO_CONTINUE_ATTEMPTS}]. Type anything, or /quit, to take over.",
                flush=True,
            )
            payload = {"messages": [{"role": "user", "content": _AUTO_CONTINUE_MESSAGE}]}
            continue

        # Same reasoning one stage earlier: a study that has not finished setup
        # cannot be finished, whatever the turn looked like.
        pre = _setup_incomplete(out_dir)
        if pre is not None and auto_continues_left > 0:
            attempt = _AUTO_CONTINUE_ATTEMPTS - auto_continues_left + 1
            auto_continues_left -= 1
            print(
                f"\n  the study stopped during {pre.get('stage')} with setup "
                f"unfinished — continuing it [{attempt}/{_AUTO_CONTINUE_ATTEMPTS}]. "
                "Type anything, or /quit, to take over.",
                flush=True,
            )
            payload = {"messages": [{"role": "user", "content": _AUTO_SETUP_MESSAGE}]}
            continue

        impl = _implementation_incomplete(out_dir)
        if impl is not None and auto_continues_left > 0:
            attempt = _AUTO_CONTINUE_ATTEMPTS - auto_continues_left + 1
            auto_continues_left -= 1
            print(
                f"\n  the implementation study is not finished — continuing it "
                f"[{attempt}/{_AUTO_CONTINUE_ATTEMPTS}]. Type anything, or /quit, to take over.",
                flush=True,
            )
            payload = {"messages": [{"role": "user", "content": _AUTO_IMPLEMENTATION_MESSAGE}]}
            continue

        BOARD.note("idle")
        text = next_message()
        if not text:
            return
        BOARD.note("")
        auto_retries_left = _AUTO_RETRY_ATTEMPTS
        # A person taking over resets the nudge budget: the next stop after
        # their instruction is a fresh one, not a continuation of the streak.
        auto_continues_left = _AUTO_CONTINUE_ATTEMPTS
        payload = {"messages": [{"role": "user", "content": text}]}


class _PromptHints(BaseModel):
    output_folder: Optional[str] = Field(
        default=None,
        description="The output/working directory path the user wants this run's artifacts written "
        "to, if they mentioned one anywhere in the text (any phrasing — 'output folder', 'out-dir', "
        "'save results to', 'put it in', etc). Null if nothing like that is mentioned.",
    )
    starter_folder: Optional[str] = Field(
        default=None,
        description="A starter/base-case folder path the user pointed at, if any. Null if none mentioned.",
    )


def _llm_extract_hints(topic: str, settings: Settings) -> _PromptHints:
    """Ask the model to find an output-folder path (and, incidentally, a
    starter-folder path) mentioned anywhere in the pasted prompt — instead of
    pattern-matching one fixed phrasing, which breaks the moment the wording
    or position varies (a plain regex requiring "Output folder:" at the
    start of a line, for instance, silently never matches once the prompt is
    pasted as one continuous paragraph instead of separate lines).

    out_dir has to be resolved before the graph is built (it's closed over by
    every tool's file paths and by the checkpoint path/thread ID) — the
    manager agent itself has no tool that could redirect it at runtime — so
    this one small extra model call happens up front, before anything else.
    starter_folder doesn't strictly need this (the manager finds it fine on
    its own via read_starter_folder), but surfacing it here too lets the CLI
    confirm what it found before the run starts, rather than staying silent.
    """
    try:
        llm = create_langchain_llm(model=settings.model, temperature=0.0)
        return structured_output(llm, _PromptHints).invoke(
            "Find any output/working-directory path and any starter/base-case folder path "
            f"mentioned in this text. Return null for whichever isn't mentioned.\n\nText:\n{topic}"
        )
    except Exception as exc:
        print(f"(could not extract folder hints via the model: {exc})")
        return _PromptHints()


def _stdin_has_buffered_input(timeout: float = 0.25) -> bool:
    """True if unread text is already sitting in stdin.

    This is what tells a PASTE apart from a person pressing Enter. A terminal
    delivers a paste as one burst into the pty, so the instant we finish a
    line the remainder is already readable; someone typing has nothing
    pending. The timeout covers a large paste that the terminal splits across
    writes -- it is a ceiling, not a delay: the common case returns the
    moment bytes are there.
    """
    try:
        import select

        if not sys.stdin.isatty():
            return False
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return bool(ready)
    except Exception:
        return False


def _drain_buffered_stdin_lines() -> List[str]:
    """Consume and return whatever is still buffered in stdin, if anything.

    A safety net, not the main path. Nothing that arrived as part of the
    user's paste may ever be left behind for the NEXT input() prompt to
    swallow: that is exactly how a truncated topic once turned into a stream
    of bogus commands at the hypothesis gate.
    """
    extra: List[str] = []
    while _stdin_has_buffered_input():
        try:
            extra.append(input("> "))
        except EOFError:
            break
    return extra


def _read_topic_with_prompt_toolkit() -> Optional[str]:
    """Read the topic through prompt_toolkit's own bracketed-paste handling.

    Preferred over ``_read_multiline_prompt`` whenever available, because it
    removes the guesswork entirely: the terminal hands a paste to
    prompt_toolkit as one bracketed block, inserted into the buffer verbatim —
    newlines and blank lines included — and never mistaken for the Enter that
    submits. Returns None if prompt_toolkit cannot run here, and the
    select()-based reader below takes over.

    Framed with the same chrome as the running session (``cli/ui.py``) rather
    than a bare caret, so the very first thing on screen is the input box the
    rest of the session uses, not a different-looking prompt.
    """
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style

        kb = KeyBindings()

        @kb.add("enter")
        def _(event) -> None:
            event.current_buffer.validate_and_handle()

        @kb.add("escape", "enter")
        def _(event) -> None:
            event.current_buffer.insert_text("\n")

        session = PromptSession(
            multiline=True,
            key_bindings=kb,
            style=Style.from_dict(ui.BOX_STYLE),
            bottom_toolbar=lambda: ui.box_bottom(
                "paste multi-line freely", "⏎ send · alt+⏎ newline"
            ),
        )
        text = session.prompt(lambda: ui.box_top("<ok>what should this study investigate?</ok>"))
        return (text or "").strip()
    except (EOFError, KeyboardInterrupt):
        return ""
    except Exception as exc:
        # Falling back is fine; falling back *silently* is not — the legacy
        # reader has known paste quirks, so it should be visible when it is
        # the one running.
        print(f"(framed prompt unavailable: {type(exc).__name__}: {exc}; using the basic reader)")
        return None


def _read_multiline_prompt() -> str:
    """Read a topic that may span many lines, blank lines and all.

    Pasting a multi-paragraph prompt works: a blank line ends the prompt only
    when it came from a keypress, i.e. when no more of the paste is waiting.
    The earlier version broke on the first blank line unconditionally, which
    silently truncated pasted topics at the first paragraph.
    """
    print("\nPaste or type your topic/prompt below, one or many lines.")
    print("Paste freely -- blank lines inside a paste are kept.")
    print("Press Enter on an empty line when you're done:\n")
    lines: List[str] = []
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        if line == "":
            if not lines:
                continue
            if _stdin_has_buffered_input():
                # Blank line from within a paste: keep it, the paste goes on.
                lines.append(line)
                continue
            # Looks finished. Anything still trickling in belongs to the
            # paste, so absorb it rather than leaving it for the next prompt.
            trailing = _drain_buffered_stdin_lines()
            if not trailing:
                break
            lines.append(line)
            lines.extend(trailing)
            continue
        lines.append(line)
    lines.extend(_drain_buffered_stdin_lines())
    return "\n".join(lines).strip()


def cmd_run(args: argparse.Namespace) -> None:
    topic = args.topic
    if not topic and getattr(args, "topic_file", None):
        topic = Path(args.topic_file).read_text(encoding="utf-8").strip()
    if not topic:
        while not topic:
            topic = _read_topic_with_prompt_toolkit()
            if topic is None:
                topic = _read_multiline_prompt()
            if not topic:
                print("(empty — try again)")

    settings = get_settings()
    if args.max_parallel_cases is not None:
        settings = settings.model_copy(update={"max_parallel_cases": args.max_parallel_cases})
    if args.num_candidates is not None:
        settings = settings.model_copy(update={"hypothesis_num_candidates": args.num_candidates})

    # Bind accounting BEFORE the first model is built. `_llm_extract_hints`
    # below is an LLM call, and with no --out-dir it runs before any run
    # directory exists, so its tokens fell through to a shared
    # llm_token_usage.json in the working directory. Measured: 49 such calls
    # across four providers landed in the repo root, filed as "unattributed",
    # invisible to every per-study report. When --out-dir is given the
    # destination is known here, so bind it now; otherwise the prelude logs to
    # a scratch folder and its rows are moved into the study's log once the
    # folder is known.
    prelude_log = None
    if args.out_dir:
        _bind_token_log(Path(args.out_dir))
    else:
        # The study folder is not known until the model has read the prompt,
        # so the prelude logs to a scratch folder and its rows are moved into
        # the study's log below.
        import tempfile
        prelude_log = Path(tempfile.mkdtemp(prefix="cfd_prelude_tokens_"))
        os.environ.pop("CFD_TOKEN_LOG_PATH", None)
        os.environ["CFD_TOKEN_LOG_DIR"] = str(prelude_log)
    with token_usage_logger.stage_scope("cli_prelude"):
        hints = _PromptHints() if args.out_dir else _llm_extract_hints(topic, settings)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif hints.output_folder:
        out_dir = Path(hints.output_folder)
        print(f"(model found an output folder in the prompt: {out_dir})")
    else:
        out_dir = Path("runs") / f"study_{datetime.now():%Y%m%d_%H%M%S}"
        print(f"(no --out-dir given and none found in the prompt, using {out_dir})")
    out_dir.mkdir(parents=True, exist_ok=True)
    # The study's real folder, absolute, so a case process in any working
    # folder can record a solver the agent added in its shelf_record.json.
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(out_dir.resolve())
    from cfd_langgraph import case_sandbox

    if case_sandbox.recover_at_start(out_dir):
        raise SystemExit("Stopped: folders an earlier sandboxed run wrote could not be made safe (above). "
                         "Fix their permissions, then resume the study.")
    if prelude_log is not None:
        os.environ.pop("CFD_TOKEN_LOG_DIR", None)
        _bind_token_log(out_dir)
        for row in token_usage_logger.read_rows(prelude_log / "llm_token_usage_calls.jsonl"):
            token_usage_logger.append_row(row)
    # The user's prompt, verbatim and immutable, as the study's authoritative
    # objective. Tools must not depend on the manager passing it through: it
    # summarises. Measured on a real run, an 86-character paraphrase reached
    # oed_setup_search in place of a 775-character prompt, dropping the
    # scoring contract and the "beat it by 10%" target — so comparators were
    # authored blind and the success threshold silently became 0%.
    prompt_path = out_dir / "user_prompt.txt"
    if not prompt_path.is_file():
        prompt_path.write_text(topic, encoding="utf-8")

    if hints.starter_folder:
        print(f"(model also found a starter folder in the prompt: {hints.starter_folder} — it'll read this itself)")

    _start_session(settings, out_dir, {"messages": [{"role": "user", "content": topic}]})


def _bind_token_log(out_dir: Path) -> None:
    """Send every LLM call's accounting to this study's folder.

    The study folder always wins. It used to yield to a CFD_TOKEN_LOG_DIR or
    CFD_TOKEN_LOG_PATH already in the environment, so a value left exported in
    a shell from an earlier study would have filed this study's tokens there.
    """
    target = Path(out_dir).resolve()
    stray = os.environ.pop("CFD_TOKEN_LOG_PATH", None)
    previous = os.environ.get("CFD_TOKEN_LOG_DIR")
    for old in (stray, previous):
        if old and Path(old).expanduser().resolve() not in (target, target / "llm_token_usage.json"):
            print(f"(token accounting: ignoring {old}; this study logs to {target})")
    os.environ["CFD_TOKEN_LOG_DIR"] = str(target)


def _start_session(settings: Settings, out_dir: Path, payload: Any) -> None:
    """Build the graph and run it, under the live console when one is possible.

    The console is a presentation layer only: it supplies an ``ask``/
    ``next_message`` pair and nothing else, so the plain fallback below runs
    the identical study code. That keeps piped stdin, nohup, and CI on exactly
    the behaviour they had before the console existed, instead of on a second
    lightly-tested path.
    """
    # Token accounting lands in THIS study's folder rather than a shared file
    # in the working directory. Set here because `run` and `resume` both come
    # through this function, and set on os.environ rather than passed as an
    # argument so it reaches every subprocess stage via os.environ.copy() --
    # the build agents, the interpreter, the setup script -- without threading
    # a path through each of them. An explicit CFD_TOKEN_LOG_DIR or
    # CFD_TOKEN_LOG_PATH from the launching shell still wins.
    _bind_token_log(out_dir)
    # Default attribution for everything running in THIS process: the manager
    # graph and the in-process tools it calls. Subprocess stages overwrite it
    # with their own script name (see _run_script), and individual in-process
    # stages narrow it with stage_scope, so this is the floor rather than the
    # answer -- but it means no call is filed as "unattributed" by default.
    if not os.environ.get("CFD_SCIENTIST_STAGE"):
        os.environ["CFD_SCIENTIST_STAGE"] = "manager"
        os.environ["CFD_SCIENTIST_STAGE_OWNER"] = token_usage_logger.process_name()
    graph, stack = build_manager(settings, out_dir)
    config = {"configurable": {"thread_id": _thread_id_for(out_dir)}}
    try:
        if ui.available():
            console = ui.Console(out_dir)
            console.run(
                lambda: _drive_study(
                    graph, payload, config, out_dir, console.ask, console.next_message
                ),
                banner=CONSOLE_BANNER,
            )
        else:
            print(BANNER)
            ask = _PlainTerminal().ask if sys.stdin.isatty() else _plain_ask
            _drive_study(
                graph, payload, config, out_dir, ask, lambda: ask("\n› ")
            )
    finally:
        stack.close()


def cmd_resume(args: argparse.Namespace) -> None:
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(Path(args.out_dir).resolve())
    from cfd_langgraph import case_sandbox

    # Before the study's records are read again (case_sandbox.recover_at_start).
    if case_sandbox.recover_at_start(Path(args.out_dir)):
        raise SystemExit("Stopped: folders an earlier sandboxed run wrote could not be made safe (above). "
                         "Fix their permissions, then resume the study.")
    _start_session(get_settings(), Path(args.out_dir), None)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cfd-scientist-cli")
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="start a new study")
    run_p.add_argument("--topic", default=None, help="If omitted, you'll be prompted to paste it in.")
    run_p.add_argument(
        "--topic-file",
        default=None,
        help="Read the topic verbatim from a file. Safest for multi-paragraph "
             "prompts, since nothing is retyped or re-buffered.",
    )
    run_p.add_argument("--out-dir", default=None, help="If omitted, defaults to runs/study_<timestamp>.")
    run_p.add_argument("--num-candidates", type=int, default=None)
    run_p.add_argument("--max-parallel-cases", type=int, default=None)
    run_p.add_argument(
        "--ask-hypotheses", action="store_true",
        help="Stop at the hypothesis gate for manual approval. Off by default: "
             "the gate is auto-approved, since in practice it was always "
             "answered 'approve' and only served to stall the study.",
    )
    run_p.set_defaults(func=cmd_run)

    resume_p = sub.add_parser("resume", help="resume a paused study")
    resume_p.add_argument("--out-dir", required=True)
    resume_p.add_argument(
        "--ask-hypotheses", action="store_true",
        help="Stop at the hypothesis gate for manual approval. Off by default: "
             "the gate is auto-approved, since in practice it was always "
             "answered 'approve' and only served to stall the study.",
    )
    resume_p.set_defaults(func=cmd_resume)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    _install_sigint_handler()
    parser = build_parser()
    args = parser.parse_args(argv)
    # A study never starts another study. Every process a study launches
    # inherits this marker, so a script the manager runs cannot start the CLI:
    # on shelf_demo_olaflow_20261010_1356 the manager, its own plan having gone
    # wrong, scripted `cfd_cli.py run` into a sub-folder through run_python and
    # had a second, nested study spending alongside the first.
    inside = os.environ.get("CFD_SCIENTIST_INSIDE_STUDY", "").strip()
    if inside:
        print(f"refused: this process was started by the study in {inside}; a study may not "
              "start or resume another study.", file=sys.stderr)
        raise SystemExit(2)
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(getattr(args, "out_dir", "") or "a running study")
    # Opt back in to the human checkpoint. Set before the graph runs, since the
    # gate is consulted from inside the interrupt handler.
    global AUTO_APPROVE_HYPOTHESES
    if getattr(args, "ask_hypotheses", False):
        AUTO_APPROVE_HYPOTHESES = False
    args.func(args)


if __name__ == "__main__":
    main()
