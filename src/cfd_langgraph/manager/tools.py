from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import statistics
import os
import re
import shutil
import stat
import tempfile
import subprocess
import contextvars
import time
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from cfd_langgraph.config import Settings, get_settings
from cfd_langgraph.utils import structured_output
from cfd_langgraph.hypothesis_pipeline import run_propose_critique_rank
from cfd_langgraph.knowledge_bundle import KnowledgeBundle
from cfd_langgraph.model_requirements import model_requirements_block
from cfd_langgraph.llm.factory import create_langchain_llm
from cfd_langgraph.llm import agent_models as _agent_models
from cfd_langgraph.scheduling import CaseCoordinator
from cfd_langgraph.starter_cases import (
    match_reference_to_case,
    resolve_starter_base_cases,
    top_level_cases,
    seed_dir_tag,
)
from cfd_langgraph import case_sandbox, file_ledger, foam_native
from cfd_langgraph.foam_native.openfoam_env import resolve_openfoam_env  # noqa: F401
from cfd_langgraph.solver_shelf import run_env as case_env

from cfd_langgraph.credentials import CREDENTIAL_DIR_NAMES as _CRED_NAMES
from cfd_langgraph.credentials import hide_credentials, masks as _credential_bwrap_masks

_REPO_ROOT = Path(__file__).resolve().parents[3]
# Credential folders the agents' file tools never read (see _read_refusal).
_CREDENTIAL_DIRS = tuple((Path.home() / d).resolve() for d in _CRED_NAMES)


def _credential_masks() -> List[str]:
    """bwrap arguments covering each credential folder with an empty one, so a
    model's script cannot read the NERSC key and reach Perlmutter around the
    hpc_* tools and their limits."""
    return _credential_bwrap_masks()

# scripts/ isn't a proper package under src/cfd_langgraph — bootstrap it onto
# sys.path the same way open_ended_discovery.py/oed_extensions.py already
# bootstrap each other, so the OED candidate-runner tools below can import
# their pure-Python pieces (SearchArchive, compute_metric_vector) directly
# instead of needing a subprocess for every candidate's scoring step.
_SCRIPTS_DIR = _REPO_ROOT / "scripts"

# Files the workflow itself owns: written only by the tool that produces them,
# never by a model with a write tool. These are the records every downstream
# gate trusts as ground truth (did this case run, what did it score, was it
# approved, did the audit pass), so a model able to write one can manufacture
# any conclusion it likes. Enforced by BOTH _writable_path (the general write
# tools) and _safe_case_path (foam_write_case_file), since several of these
# live inside a case directory.
_PROTECTED_ARTIFACT_NAMES = frozenset({
    "analysis.json",
    "audit_passed.json",
    "baseline_score.json",
    "bound_comparators.json",
    "bridge.json",
    "candidate_record.json",
    "checkpoints.sqlite",
    "decision.json",
    "history.json",
    "hypotheses_approved.json",
    "hypotheses_ranked.json",
    "lit.json",
    "manifest.json",
    "mesh_independence_context.json",
    "metric_specs.json",
    "objective_contract.json",
    "oed_artifact.json",
    "paper_plan.json",
    # The unified paper pipeline's plan and the audit's record: a manager
    # replaced the plan with its own, without its figure jobs, and the audit's
    # per-case figure checks then had nothing to check
    # (nn_in_solver_demo_20261022_1129).
    "paper_unified_plan.json",
    "paper_audit.json",
    "proposals.json",
    "requirements.json",
    "requirements_draft.json",
    "review.json",
    "run_result.json",
    "search_config.json",
    "selected_mesh_spec.json",
    # Which solvers this study downloaded, added and built itself, their check
    # results, and which case ran with which build (cfd_langgraph.shelf_agent).
    "shelf_record.json",
    "state.json",
})


def _protected_files(out_dir: Path) -> List[Path]:
    """Every workflow-owned artifact under ``out_dir`` (see
    _is_protected_artifact), without descending into solver output. Candidate
    folders are left out: their records are written by the framework while a
    manager script may be running."""
    found: List[Path] = []
    out_dir = Path(out_dir)
    for root, dirs, files in os.walk(out_dir):
        rel = Path(root).relative_to(out_dir)
        dirs[:] = [d for d in dirs
                   if not d.startswith("processor") and not d.replace(".", "", 1).replace("e-", "", 1).isdigit()
                   and not (rel == Path(".") and d == "open_ended_discovery")]
        for name in files:
            path = Path(root) / name
            if _is_protected_artifact(path, (rel / name).parts):
                found.append(path)
    return found


def _plain_file(path: Path) -> bool:
    """A regular file itself: not a link, a pipe or a device."""
    import stat as stat_mod

    try:
        return stat_mod.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _case_records(out_dir: Path, running: Optional[List[Path]] = None) -> List[Path]:
    """The records the framework writes into case folders
    (case_sandbox.RECORDS) under ``out_dir``, without descending into solver
    output or into ``running``, the folders a run is writing. For a study
    exposed to solver code nobody reviewed, whose scripts run sandboxed."""
    names = {n.lower() for n in case_sandbox.RECORDS}
    skip = {Path(r) for r in running or []}
    found: List[Path] = []
    for root, dirs, files in os.walk(out_dir):
        here = Path(root)
        dirs[:] = [d for d in dirs
                   if not d.startswith("processor") and not d.replace(".", "", 1).replace("e-", "", 1).isdigit()
                   and Path(os.path.abspath(here / d)) not in skip and (here / d).resolve() not in skip]
        found += [here / f for f in files if f.lower() in names]
    return found


# Study files that name folders the framework then reads, or shows a script,
# as the study's own input: a script of an exposed study may only read them.
_TRUSTED_INPUTS = ("starter_understanding.json", "study_mode.json")
# Tools that write into, or read on the host, the folder of the case named.
_ON_ONE_CASE = ("foam_write_case_file", "foam_generate_allrun", "foam_review_errors", "interpret_case",
                "restore_last_success", "analyze_all_cases")
_CASE_MARKS = ("run_result.json", "decision.json", "setup_check.json", ".foamagent_state.json")
# The folders the framework makes cases in.
_CASE_FOLDERS = ("cases", "mesh_gate")


def _case_trees(out_dir: Path) -> List[str]:
    """The top-level folders of ``out_dir`` that hold a case (an OpenFOAM
    case, or a case record of the framework's), by name. Solver output is
    not walked into."""
    found: List[str] = []
    for entry in sorted(os.scandir(out_dir), key=lambda e: e.name):
        if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
            continue
        for root, dirs, files in os.walk(entry.path):
            here = Path(root)
            if any(f in _CASE_MARKS for f in files) or (here / "system" / "controlDict").is_file():
                found.append(entry.name)
                break
            dirs[:] = [d for d in dirs
                       if not d.startswith(("processor", ".")) and not d.replace(".", "", 1).replace("e-", "", 1).isdigit()]
    return found


def _is_protected_artifact(path: Path, rel_parts: tuple = ()) -> bool:
    """Whether ``path`` is a workflow-owned artifact no model may write.

    Matched case-insensitively (a case-insensitive filesystem would otherwise
    let ``Candidate_Record.json`` overwrite the real file), and extended to
    SQLite's sidecars: writing ``checkpoints.sqlite-wal`` or ``-shm`` corrupts
    the checkpoint database just as surely as writing the database itself,
    and durable resume is a stated guarantee of this CLI.
    """
    name = path.name.lower()
    if name in _PROTECTED_ARTIFACT_NAMES:
        return True
    for suffix in ("-wal", "-shm", "-journal"):
        if name.endswith(suffix) and name[: -len(suffix)] in _PROTECTED_ARTIFACT_NAMES:
            return True
    lowered_parts = {part.lower() for part in rel_parts}
    # The Perlmutter job ledger holds what the study has spent against its
    # node-hour cap and where each job's folder is; a script that rewrote it
    # could lift the cap or point a job at another folder.
    if [part.lower() for part in rel_parts[-2:]] == ["hpc", "jobs.json"]:
        return True
    # The study's file ledger (file_ledger) is the framework's record of who
    # wrote what; no model script may rewrite it.
    return "checkpoints" in lowered_parts or "state" in lowered_parts or file_ledger.LEDGER_DIR in lowered_parts
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from oed_search_archive import (  # noqa: E402
    STRATEGIES,
    STRATEGY_GUIDANCE,
    SearchArchive,
    normalize_strategy,
)

try:
    import oed_extensions as _oedx  # noqa: E402
except Exception:
    _oedx = None  # type: ignore


class _OEDCandidateSpec(BaseModel):
    """One proposed candidate from ``oed_propose_candidates`` — matches what
    ``build_oed_candidate_runner_subagent``'s ``task`` description should
    hand each concurrent candidate-runner call."""

    variant_name: str = Field(description="Short filesystem-safe slug, e.g. 'sa_rc_v2'.")
    action_type: Literal["code_mod", "experiment"] = Field(description="'code_mod' (build/modify a model, whatever method you use to determine it) or 'experiment' (reuse an already-compiled model with new coefficients, no rebuild).")
    strategy: str = Field(
        default="",
        description=(
            "HOW you intend to determine this modification, in your own words — not what "
            "you are modifying. Examples of distinct answers: reason the form out from "
            "physics and pick coefficients by hand; fit coefficients by optimising the "
            "scored objective through the solver (a-posteriori); fit a form offline to "
            "stored high-fidelity data before it meets the solver; sweep coefficients of "
            "a model already compiled. You are free to combine or stage these. The "
            "archive scores each strategy separately, so this is a real choice with "
            "measured consequences, not a label."
        ),
    )
    plan: str = Field(
        default="",
        description=(
            "The steps a candidate agent should carry out, if the strategy needs more "
            "than 'implement the hypothesis'. Name the data files to read, the fit or "
            "optimiser to run, and what the fitted result becomes. Leave empty when the "
            "hypothesis alone is the whole instruction."
        ),
    )
    hypothesis: str = Field(description="The concrete, technical modification — specific equations/terms/coefficients, implementable as-is.")
    requirements_check: str = Field(
        default="",
        description=(
            "Solver studies only: one or two sentences on how the modification meets the "
            "MUST HOLD requirements, and which STATED REASON ONLY items it uses and why. "
            "Empty for fitted-model studies."
        ),
    )
    target_family: str = Field(default="", description="The model family this targets, for the manager's own bookkeeping.")
    model_name_to_reuse: str = Field(default="", description="For action_type='experiment' only: the compiled model name to reuse.")
    base_case_dir: str = Field(default="", description="For action_type='experiment' only: case directory containing the compiled model to reuse.")
    parameters: Dict[str, float] = Field(default_factory=dict, description="For action_type='experiment' only: coefficient overrides.")


class _OEDCandidateBatch(BaseModel):
    candidates: List[_OEDCandidateSpec]


class _OEDDuplicateVerdict(BaseModel):
    """Which already-evaluated candidate a proposal repeats, if any."""

    duplicate_of: str = Field(
        default="",
        description="variant_name of the already-evaluated candidate this proposal repeats, "
        "or empty string if it is a genuinely new experiment.",
    )
    reason: str = Field(default="", description="One sentence: what makes it the same, or different.")


def _llm_duplicate_of(
    candidate: Dict[str, Any], history: List[Dict[str, Any]], llm: Any
) -> Optional[str]:
    """Ask the model whether a proposal repeats work already paid for.

    Text normalisation cannot answer this. The same experiment was described
    seven ways in one real run — a full paragraph down to
    "SA-Cross-Diffusion with c_cd=1.0" — and any string comparison calls those
    different. Judging sameness of a described experiment is a reading task,
    so it is given to the reader.

    Only reached for candidates whose identity is NOT already exact: a
    coefficient experiment carries its coefficients, and comparing those needs
    no model call and cannot be wrong. Returns the matching variant_name, or
    None. Returns None on any failure — a missed duplicate costs one
    evaluation, whereas a wrongly-dropped candidate loses an idea outright, so
    this fails toward spending.
    """
    prior = [
        {
            "variant_name": str(h.get("variant_name") or ""),
            "family": str(h.get("family") or ""),
            "action_type": str(h.get("action_type") or ""),
            "description": str(h.get("model_description") or "")[:400],
        }
        for h in history
        if isinstance(h, dict) and h.get("action_type") in {"code_mod", "experiment"}
    ][-40:]
    if not prior:
        return None
    try:
        verdict = structured_output(llm, _OEDDuplicateVerdict).invoke(
            "You are preventing wasted compute in a scientific search. Each evaluation below "
            "already ran and cost real budget.\n\n"
            "Is the PROPOSED experiment the same experiment as any of them — the same change to "
            "the same model, with the same values? Re-wording, a different variant name, or a "
            "different level of detail do NOT make it a new experiment. A different coefficient "
            "value, a different term, or a different model family DO make it new.\n\n"
            f"ALREADY EVALUATED:\n{json.dumps(prior, indent=1)}\n\n"
            f"PROPOSED:\n{json.dumps({k: candidate.get(k) for k in ('target_family', 'action_type', 'hypothesis', 'parameters')}, indent=1, default=str)}\n\n"
            "Return duplicate_of as the exact variant_name it repeats, or an empty string."
        )
        match = str(getattr(verdict, "duplicate_of", "") or "").strip()
        known = {entry["variant_name"] for entry in prior}
        return match if match in known else None
    except Exception as exc:
        print(f"[oed] duplicate check unavailable ({type(exc).__name__}); allowing candidate", flush=True)
        return None


# How many baseline-beating candidates get promoted into cases/ for
# interpretation and the paper. Enough for a comparison table with a clear
# best result and its near neighbours; not so many that a saturated search
# copies dozens of case trees and interprets each one.
_OED_MAX_PROMOTED = 8

# Fewest papers that counts as literature grounding. Below this, ideation has
# nothing to react to and proposes whatever it would have proposed anyway.
_LIT_MIN_PAPERS = 10

# How many fetch_literature calls may find no papers before the study goes on
# without literature. Without a limit the hypothesis step stays blocked for as
# long as the search fails: on 2026-09-11 Semantic Scholar returned 500s for
# ~20 minutes and three studies sat calling fetch_literature 2, 9 and 11 times.
_LIT_MAX_FAILED_FETCHES = int(os.getenv("CFD_SCIENTIST_LIT_MAX_ATTEMPTS") or 10)

# Wall-clock fence for one evaluation-case solver run (seconds). These are
# plain re-runs of a declared case with a compiled model already in hand — no
# agent, no compile — so a case that has not reached End in an hour is stuck
# rather than slow.
_OED_EVAL_CASE_TIMEOUT_S = 3600
# ...or this many times the CPU time the case's own shipped run took, if
# larger, and counted in CPU seconds, not wall clock (_eval_case_cpu_limit).
_OED_EVAL_CPU_FACTOR = float(os.getenv("CFD_SCIENTIST_EVAL_CPU_FACTOR") or 4)
# Wall-clock backstop, as a multiple of the CPU fence, for a run that hangs.
_OED_EVAL_WALL_FACTOR = float(os.getenv("CFD_SCIENTIST_EVAL_WALL_FACTOR") or 3)

# A baseline solve is the same order of work as one evaluation case — the
# starter's own periodic-hill case reaches its end time in minutes — but it
# runs once per study and blocks everything after it, so the fence is looser
# than the per-candidate one rather than tighter.
_OED_BASELINE_RUN_TIMEOUT_S = 7200

# Most refinement steps one mesh gate chain may take, across all calls.
_GATE_MAX_REFINEMENTS = int(os.getenv("CFD_SCIENTIST_GATE_MAX_REFINEMENTS") or 5)

# Unsettled levels in a row, none clearly calmer than the one before, after
# which the gate stops refining and points at the solver settings instead.
_GATE_UNSETTLED_LEVELS = 3

# Percent change of a gate quantity between two settled levels above which its
# measurement, not the mesh, is doubted first and the extractor written again.
_GATE_DOUBT_PERCENT = 100.0

# How many timed-out evaluation cases before a candidate is abandoned. Two, not
# one: a single slow case can be the heaviest in the set rather than a verdict
# on the model, but two in a row is the model.
_OED_EVAL_TIMEOUT_ABANDON = 2
# How many repair attempts a candidate that scored null is worth before the
# search accepts the null and moves on. Two, because the first attempt acts on
# the diagnosis and the second acts on what the first one learned; a third is
# budget a different mechanism could spend, and by then the diagnosis was
# probably wrong about the cause.
_OED_REPAIR_ATTEMPTS = 2

# Turn cap handed to every build agent. Named here rather than left to
# code_mod_agentic.py's own default so the diagnosis can tell the model
# whether an agent stopped because it ran out of turns or ran out of clock --
# two different problems with two different answers, indistinguishable if
# this side does not know what the cap was.
_OED_MAX_TURNS = 120

# Extensions of the wall clock, per candidate. Same reasoning as the repair
# budget: the first extension acts on a diagnosis, a second acts on what the
# first one learned, and a third is budget that a different mechanism could
# spend on a candidate that is not already twice behind schedule.
_OED_EXTENSION_ATTEMPTS = 2

# Hard ceiling on any single build, however much time a diagnosis asks for.
# This is not a judgement about the science -- the model decides how much
# longer its work needs, and that estimate is what gets granted. It is a bound
# on the machine: a candidate holds a CaseCoordinator slot for as long as it
# runs, so an estimate that came back wrong by an order of magnitude would
# block every other candidate behind it for as long as it liked. Six hours
# matches the ceiling already used on this file's other long-running path.
_OED_MAX_EXTENDED_S = 21600

# What a build is told before its study has a fence (_oed_candidate_timeout
# needs four successes first): the build subprocess's 3h timeout less the 30
# minutes of headroom always kept above what the agent was told.
_OED_UNFENCED_S = 9000

# Implementation studies: one agent does the whole job, so its clock is a
# working session rather than one candidate's slot, and it gets more turns.
_IMPL_TIMEOUT_S = int(os.environ.get("CFD_SCIENTIST_IMPLEMENTATION_TIMEOUT_S", "") or 21600)
_IMPL_MAX_S = int(os.environ.get("CFD_SCIENTIST_IMPLEMENTATION_MAX_S", "") or 43200)
_IMPL_MAX_TURNS = int(os.environ.get("CFD_SCIENTIST_IMPLEMENTATION_MAX_TURNS", "") or 400)
_IMPL_CONTINUATIONS = int(os.environ.get("CFD_SCIENTIST_IMPLEMENTATION_CONTINUATIONS", "") or 3)
_IMPL_SCORER_TIMEOUT_S = int(os.environ.get("CFD_SCIENTIST_IMPLEMENTATION_SCORER_TIMEOUT_S", "") or 7200)


def _candidate_strategy(candidate_path: Path) -> str:
    """Which search strategy produced this candidate, as recorded when it ran.

    Read from the candidate's own record rather than inferred from its name or
    its hypothesis text -- the record is what the archive niches on, so a
    fence built from it is fenced against the same population the archive
    compares against.
    """
    record = _read_json(candidate_path / "candidate_record.json") or {}
    strategy = str(record.get("strategy") or "").strip()
    if strategy:
        return strategy
    invocation = _read_json(candidate_path / "candidate_invocation.json") or {}
    return str(invocation.get("strategy") or "").strip()


def _oed_candidate_timeout(disc_dir: Path, strategy: str = "") -> Optional[int]:
    """Wall-clock fence for one agentic candidate, measured from this study.

    A fixed number cannot work: candidate cost is set by the case, the mesh,
    and the solver, none of which are known here. So the fence is an outlier
    bound over the durations candidates in *this* study have actually taken.

    Durations are log-normal, so the standard Tukey fence is taken in log
    space. On run oed_20260822_1626_codex_high (39 candidates, median 434s)
    the linear fence lands at 991s and would have killed a legitimate 1024s
    candidate; the log fence lands at 1323s, which spares it and still stops
    the 8468s runaway that ran 35 solver simulations doing its own private
    coefficient sweep while three finished candidates sat blocked behind it.

    Floored at the slowest candidate that has already succeeded, because a
    duration already observed to be productive is by definition not an
    outlier -- without it the fence sits at 402s after four completions and
    kills healthy work. Returns None until quartiles are meaningful, leaving
    the existing subprocess timeout as the only bound, exactly as before.

    Fenced PER STRATEGY once that strategy has enough successes of its own.
    Pooling every strategy into one fence sounds neutral and is not: the pool
    is dominated by whichever strategy finishes fastest, so the fence
    converges on that strategy's pace and guillotines every slower one. On run
    closure_20260826_codex the five successes setting the fence were four
    `analytic` candidates plus one quick fit, putting it at 2249s -- while
    `solver_fit`, which must run the solver inside an optimiser loop, took a
    median of 111 turns and finished 0 times out of 4. The fence killed them,
    which kept them out of the pool, which kept the fence at analytic pace.
    Fencing a strategy against its own kind breaks that loop: a slow strategy
    is judged an outlier only against other attempts at the same kind of work.

    Until a strategy has four successes of its own there is nothing to measure
    it against, so it falls back to the pooled fence and relies on the
    extension path (`oed_extend_candidate`) to earn its first ones.
    """
    def _fence_over(values: List[float]) -> Optional[int]:
        if len(values) < 4:
            return None
        logs = sorted(math.log(d) for d in values)
        q1, _median, q3 = statistics.quantiles(logs, n=4)
        bound = math.exp(q3 + 1.5 * (q3 - q1))
        inliers = [d for d in values if d <= bound]
        return int(max(bound, max(inliers))) if inliers else int(bound)

    durations: List[float] = []
    by_strategy: Dict[str, List[float]] = {}
    try:
        candidate_dirs = sorted(disc_dir.glob("cand_*"))
    except OSError:
        return None
    for candidate in candidate_dirs:
        result = _read_json(candidate / "agentic_result.json") or {}
        if result.get("status") != "OK":
            continue
        value = result.get("duration_s")
        if isinstance(value, (int, float)) and value > 0:
            durations.append(float(value))
            by_strategy.setdefault(_candidate_strategy(candidate), []).append(float(value))
    wanted = str(strategy or "").strip()
    if wanted:
        own = _fence_over(by_strategy.get(wanted, []))
        if own is not None:
            return own
    if len(durations) < 4:
        return None
    logs = sorted(math.log(d) for d in durations)
    q1, _median, q3 = statistics.quantiles(logs, n=4)
    fence = math.exp(q3 + 1.5 * (q3 - q1))
    # Floor on the slowest NON-outlier success. A runaway still reports
    # status OK when it finally returns, so taking a plain max() over every
    # duration lets the one candidate this fence exists to stop raise the
    # fence to its own runtime and exempt itself.
    inliers = [d for d in durations if d <= fence]
    return int(max(fence, max(inliers))) if inliers else int(fence)


def _render_archive_summary(archive: Any, disc_dir: Path) -> str:
    """The archive summary WITH the baseline it should be read against.

    Both call sites used to invoke render_summary() with no arguments, so the
    "Δ vs baseline" column never rendered and the per-case difficulty block had
    nothing to compare against -- the proposer saw absolute scores with no way
    to tell a win from a loss without doing the arithmetic itself. The baseline
    is sitting in baseline_score.json next to the archive; this passes it in.
    """
    baseline = _read_json(disc_dir / "baseline_score.json") or {}
    value = baseline.get("value")
    per_case = baseline.get("per_case")
    try:
        return archive.render_summary(
            baseline_score=float(value) if isinstance(value, (int, float)) else None,
            baseline_direction=str(baseline.get("direction") or "min"),
            baseline_per_case=per_case if isinstance(per_case, dict) else None,
        )
    except TypeError:
        # An older archive without the per-case parameter must not break the
        # loop -- the summary is guidance, not a gate.
        return archive.render_summary()


def _saturation_window(
    config: Dict[str, Any], real_evals: List[Dict[str, Any]], total_budget: int
) -> int:
    """How many EVALUATIONS of no improvement mean the search has plateaued.

    The window is consumed against the archive's score trace, which has one
    entry per scored candidate. Deriving it from `total_budget`, which counts
    solver runs, produced a window of 1000 for a campaign that could afford
    about 80 evaluations -- so the plateau stop could never fire and the whole
    budget went to a search that had been flat for 16 evaluations.

    A quarter of the evaluations the budget can buy, measured from what
    candidates have actually cost. An explicit setting still wins.
    """
    explicit = config.get("saturation_window")
    if isinstance(explicit, int) and explicit > 0:
        return explicit
    per_candidate = _expected_candidate_cost(real_evals, "code_mod")
    affordable = max(1, int(total_budget) // max(1, per_candidate))
    # A quarter of the evaluations the budget can buy. Floored at 4 so two
    # unlucky candidates cannot end a study, capped at 25 because beyond that a
    # "plateau" is longer than most campaigns and the stop stops meaning
    # anything. Deliberately NOT tied to how many evaluations have happened:
    # that both masks the cheap-versus-expensive difference and can put the
    # window at exactly the trace length, where is_saturated -- which needs
    # window + 1 entries -- can never fire.
    return max(4, min(affordable // 4, 25))


def _expected_candidate_cost(history: List[Dict[str, Any]], action: str) -> int:
    """What a candidate of this kind has ACTUALLY cost in this study.

    The planner used a flat `2 if code_mod else 1` while oed_score_candidate
    charges the measured solver invocations. On run closure_20260826_codex the
    real costs ran 32 to 97 with a median of 48 -- the plan understated spend
    by about 24x, and said so to the proposer verbatim ("code_mod costs 2,
    experiment costs 1").

    Three things broke as a result. The affordability guard never bound, so a
    batch of four planned at 8 units really cost ~200 and could overspend the
    remaining budget twofold. The "one unit left, use a cheap experiment"
    branch was unreachable, because costs never step through 1. And the
    empty-batch message declared the search finished only below 2 units when it
    was actually finished below about 40.

    Measured from this study's own history, so it needs no per-benchmark
    constant: a 32-case benchmark learns ~50, a single-case study learns ~2.
    Falls back to the old flat figures until there is something to measure.
    """
    flat = 2 if action == "code_mod" else 1
    def _median(rows: List[int]) -> Optional[int]:
        if not rows:
            return None
        rows = sorted(rows)
        return rows[len(rows) // 2]

    def _costs_for(kind: Optional[str]) -> List[int]:
        return [
            int(h.get("cost", 0) or 0)
            for h in history
            if isinstance(h, dict)
            and (h.get("action_type") == kind if kind
                 else h.get("action_type") in {"code_mod", "experiment"})
            and int(h.get("cost", 0) or 0) > 0
        ]

    # Partitioned by action type. Pooling them and applying a flat 0.75 fudge
    # for experiments got both wrong whenever the mix was uneven: a history of
    # 30 experiments at 32 and 20 code_mods at 48 estimated a code_mod at 32
    # (truth 48, undercharged by a third) and an experiment at 24 (truth 32).
    # An undercharged code_mod lets a batch through the affordability guard
    # that then overruns the budget, and it skews the saturation window too.
    own = _median(_costs_for(action))
    if own is not None:
        return max(flat, own)
    pooled = _median(_costs_for(None))
    if pooled is None:
        return flat
    # No history for this action type yet: an experiment reuses a compiled
    # model, so it skips the build but still runs the same graded cases.
    scaled = pooled if action == "code_mod" else max(1, int(round(pooled * 0.75)))
    return max(flat, scaled)


def _approved_hypothesis_directions(out_dir: Path) -> List[Dict[str, str]]:
    """The concrete modifications the hypothesis stage already produced.

    That stage fetches literature, generates ideas against it, critiques each
    one for physical plausibility and implementability, and puts the survivors
    in front of a human for approval. What comes out is a list of named,
    implementable experiments — exactly what the search is otherwise asked to
    invent unaided.

    Nothing consumed them. `oed_propose_candidates` was told only to "target a
    NEW model family not yet in the archive", so it worked from unaided recall
    and ran dry at 64 of 100 budget units while nine vetted directions sat
    unused on disk — including the APG production-damping idea whose family
    turned out to be the best result of the run.
    """
    # Experiment switch (novelty test): with CFD_SCIENTIST_HIDE_LIT_DIRECTIONS=1
    # the proposer never sees these, so every candidate comes from its own
    # reasoning and the results so far. Off by default.
    if os.environ.get("CFD_SCIENTIST_HIDE_LIT_DIRECTIONS", "").strip() == "1":
        return []
    approved = _read_json(out_dir / "hypotheses_approved.json") or {}
    directions: List[Dict[str, str]] = []
    for hypothesis in approved.get("approved_hypotheses", []) or []:
        if not isinstance(hypothesis, dict):
            continue
        idea = hypothesis.get("idea") or {}
        for experiment in idea.get("experiments", []) or []:
            if not isinstance(experiment, dict):
                continue
            name = str(experiment.get("name") or experiment.get("experiment_id") or "").strip()
            detail = str(experiment.get("notes") or experiment.get("description") or "").strip()
            if not (name or detail):
                continue
            directions.append({"name": name, "detail": detail[:400]})
    return directions


def _oed_candidate_fingerprint(
    family: str, action_type: str, hypothesis: str, parameters: Optional[Dict[str, Any]] = None,
    strategy: str = "", parent_iteration: Any = None,
) -> str:
    """Identity of a candidate by what it actually *does*, not what it is called.

    Variant names are deduped separately so two candidates never share a
    directory, and a collision there is resolved by appending a suffix. That
    is right for directories and wrong as a guard against repeated work: the
    same experiment proposed under six different names produced six distinct
    slugs, six paid evaluations and six byte-identical scores. Measured on a
    real run, two experiments were each re-run six times — roughly 12 of 29
    budget units spent re-deriving numbers already in history.json.

    Keyed on the family, the action, the normalised hypothesis text and any
    coefficient overrides, so a genuine variation (a different coefficient
    value, the same idea in another family) still reads as new.
    """
    # Strategy is part of the identity. The archive niches on (mechanism,
    # strategy) precisely so the same mechanism can be tried a different way —
    # reasoned out by hand, then fitted through the solver. Without it here,
    # the second attempt fingerprints identically to the first and is thrown
    # away as a duplicate, which makes the whole second dimension unreachable.
    family_key = str(family or "").strip().lower()
    action_key = str(action_type or "").strip().lower()
    strategy_key = str(strategy or "").strip().lower()
    params = parameters if isinstance(parameters, dict) else {}
    param_key = ";".join(f"{k}={float(params[k]):g}" for k in sorted(params))

    # The PARENT is part of a coefficient experiment's identity. The same
    # coefficient value applied to two different compiled models is two
    # different physics experiments -- Ccr=1.2 on a curvature-corrected SST is
    # not Ccr=1.2 on a stress-limited one -- and without this they fingerprint
    # identically and the second is discarded as "an identical proposal".
    #
    # Keyed on the parent's ITERATION NUMBER, which both call sites can name
    # identically. An earlier attempt keyed on a directory basename and broke
    # the guard in both directions at once: the history side fell back to the
    # record's own case_dir while the proposal side used the parent's, and
    # oed_run_experiment_candidate names every experiment's case dir the
    # literal string "case" -- so an identical repeat did not match (key
    # "case" vs "case_sst_curv") while two genuinely different parents both
    # collapsed to "case". An iteration number has no such ambiguity and does
    # not change when a case is copied.
    parent_key = "" if parent_iteration is None else str(parent_iteration).strip()

    if action_key == "experiment" and param_key:
        # A coefficient experiment IS its coefficients. Ignoring the prose here
        # is the whole point: seven candidates that all set c_cd = 1.0 were
        # described seven different ways, from a full paragraph down to
        # "SA-Cross-Diffusion with c_cd=1.0", and every one was paid for.
        # Exact, free, and cannot be wrong — so no model call for this case.
        return "|".join([family_key, action_key, strategy_key, parent_key, param_key])

    # Anything else has no exact identity to compare, and normalising the prose
    # was never going to give it one. `_llm_duplicate_of` reads the two
    # descriptions and decides; this key only prevents a byte-identical repeat
    # inside a single batch.
    return "|".join([family_key, action_key, strategy_key,
                      " ".join(str(hypothesis or "").lower().split())])


def _case_fingerprint(case_dir: Path) -> str:
    """Hash of a case's set-up: every file under 0/, constant/ and system/,
    by relative path and content. Two cases with the same hash are the same
    case, whatever directory or group they were reached through."""
    case_dir = Path(case_dir)
    digest = hashlib.sha256()
    for sub in ("0", "constant", "system"):
        root = case_dir / sub
        if not root.is_dir():
            continue
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(case_dir)).encode())
            try:
                digest.update(path.read_bytes())
            except OSError:
                continue
    return digest.hexdigest()


# One lock per case a mesh gate starts from. Groups seeded from the same case
# then run one after another, and each later one reuses the first's selection
# instead of solving the same levels in parallel: seven groups of one study,
# called at once, queued seven identical 80-minute DSMC baselines
# (shelf_demo_hystrath_20261011_1055).
_GATE_SEED_LOCKS: Dict[str, threading.Lock] = {}
_GATE_SEED_LOCKS_GUARD = threading.Lock()


def _gate_seed_lock(key: str) -> threading.Lock:
    with _GATE_SEED_LOCKS_GUARD:
        return _GATE_SEED_LOCKS.setdefault(key, threading.Lock())


def _impl_last_actions(log_path: Path, limit: int = 15) -> List[str]:
    """The last ``limit`` tool calls of a build agent's latest session, one line
    each with what came back, read from its trajectory log. A continuation was
    told only the turn count and the check's verdict, so each new session spent
    its first turns finding out again what the last one had been doing
    (qwen_retest_20261005/slau_r7, four sessions)."""
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    start = max((i for i, line in enumerate(lines) if line.startswith("# agentic loop start")), default=0)
    actions: List[str] = []
    turn = "?"
    for line in lines[start:]:
        if line.startswith("--- turn "):
            turn = line[len("--- turn "):].strip(" -")
        elif line.startswith("AI tool_call: "):
            raw = line[len("AI tool_call: "):]
            try:
                call = json.loads(raw)
                args = call.get("args") or {}
                what = args.get("cmd") or args.get("path") or json.dumps(args)
                shown = f"{call.get('tool')}: {' '.join(str(what).split())[:200]}"
            except ValueError:
                shown = " ".join(raw.split())[:200]
            actions.append(f"turn {turn}: {shown}")
        elif line.startswith("TOOL [") and actions and " -> " in line:
            raw = line.split(" -> ", 1)[1]
            try:
                res = json.loads(raw)
                outcome = (f"rc={res.get('rc')}" if "rc" in res else ("ok" if res.get("ok") else "failed"))
                detail = res.get("error") or res.get("error_summary") or res.get("not_rerun") or ""
            except ValueError:
                outcome, detail = "result not readable", ""
            actions[-1] += f"  -> {outcome}" + (f": {' '.join(str(detail).split())[:160]}" if detail else "")
    return actions[-limit:]


# What a refined level may change from its parent: the mesh, and the run
# controls the gate itself sets.
_MESH_LEVEL_FILES = {"system/blockMeshDict", "system/controlDict", "system/decomposeParDict"}


def _setup_differences(parent: Path, child: Path) -> List[str]:
    """Set-up files under constant/ and system/ that differ between a refined
    level and its parent beyond the mesh and the run controls."""
    names: set = set()
    for case in (parent, child):
        for sub in ("constant", "system"):
            root = case / sub
            if root.is_dir():
                names |= {str(p.relative_to(case)) for p in root.rglob("*") if p.is_file()}
    diffs = []
    for rel in sorted(names):
        if rel in _MESH_LEVEL_FILES or rel.startswith("constant/polyMesh/"):
            continue
        a, b = parent / rel, child / rel
        try:
            if not (a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes()):
                diffs.append(rel)
        except OSError:
            diffs.append(rel)
    return diffs


def _has_time_averages(case_dir: Path) -> bool:
    """Whether the latest solved time holds time-averaged fields."""
    times = []
    for d in Path(case_dir).iterdir() if Path(case_dir).is_dir() else []:
        try:
            times.append((float(d.name), d))
        except ValueError:
            continue
    times = [t for t in times if t[0] > 0 and t[1].is_dir()]
    if not times:
        return False
    latest = max(times, key=lambda t: t[0])[1]
    return any(f.name.endswith("Mean") for f in latest.iterdir())


def _requirement_changed_since(previous: Dict[str, Any], case_dir: Path, requirement_sha: str) -> bool:
    """Whether the case's approved requirement is not the one its last run
    was made with: by the hash the run recorded, or, for a run from before
    the hash was recorded, by requirements.json having been written after it."""
    recorded = str(previous.get("requirement_sha256") or "")
    if recorded:
        return recorded != requirement_sha
    record = case_dir / "run_result.json"
    requirements = case_dir.parent.parent / "requirements.json"
    return (record.is_file() and requirements.is_file()
            and requirements.stat().st_mtime > record.stat().st_mtime + 1)


# The case's scripts below its top level when its last run ended, written
# beside run_result.json: a script there that changes afterwards is the
# manager's fix, while one first written afterwards (an interpreter's plotting
# script) is not.
_CASE_SCRIPTS = ".case_scripts.json"
_SCRIPT_SUFFIXES = (".py", ".sh", ".H", ".C")


def _case_scripts(case_dir: Path) -> List[str]:
    """The case's scripts one folder or more down (scripts/runCase.py), not
    in its processor folders."""
    found = []
    for path in case_dir.rglob("*"):
        rel = path.relative_to(case_dir)
        if (path.is_file() and path.suffix in _SCRIPT_SUFFIXES and len(rel.parts) > 1
                and not rel.parts[0].startswith("processor")):
            found.append(str(rel))
    return sorted(found)


_RECORD_SUFFIXES = {".json", ".csv", ".dat", ".txt", ".md", ".npz", ".npy"}


def _previous_attempt_records(out_dir: Path, case_id: str, *, max_files: int = 1000,
                              max_bytes: int = 100 * 1024 * 1024, max_file_bytes: int = 5 * 1024 * 1024
                              ) -> Dict[str, Path]:
    """The small record files (results, checkpoints, histories) of a case's
    earlier attempts under previous_attempts/, newest attempt first, as
    case-relative paths previous_attempts/<attempt>/<path> -> source. Fields,
    meshes, processor and time folders are left out. Their scripts too: a
    requirement that went back to an earlier attempt's runScript.py named it,
    and the run stopped on FileNotFoundError reading it
    (nn_airfoil_s814_20261026_1537, case_003)."""
    from cfd_langgraph.foam_native.case_clean import parse_time_dir

    root = out_dir / "previous_attempts"
    if not root.is_dir():
        return {}
    attempts = [d for d in root.iterdir() if d.is_dir() and not d.is_symlink()
                and (d.name == case_id or d.name.startswith(case_id + ".") or d.name.startswith(case_id + "_"))]
    attempts.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    out: Dict[str, Path] = {}
    total = 0
    for attempt in attempts:
        for dirpath, dirnames, filenames in os.walk(attempt, followlinks=False):
            here = Path(dirpath)
            dirnames[:] = [n for n in dirnames if not (
                n.startswith("processor") or n in {"constant", "system", "0", "postProcessing", "__pycache__",
                                                   "previous_attempts"}
                or parse_time_dir(n) is not None)]
            for name in filenames:
                path = here / name
                if (path.suffix.lower() not in _RECORD_SUFFIXES | {".py"} and name != "Allrun.post") or path.is_symlink():
                    continue
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                if size > max_file_bytes or total + size > max_bytes or len(out) >= max_files:
                    continue
                rel = Path("previous_attempts") / attempt.name / path.relative_to(attempt)
                out[str(rel)] = path
                total += size
    return out


_CONFIG_SUFFIXES = {".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}


def _script_configs(case_dir: Path) -> List[str]:
    """The configuration files at the case's top level that its own scripts
    name. Carried with the scripts: left behind, a training case's
    campaign_config.json, which its controller reads at start, was missing
    from the rerun after a restart (nn_airfoil_s814_20261026_1537, case_003)."""
    framework = {"run_result.json", "setup_check.json", _CASE_SCRIPTS, "given_files.json"}
    text = "\n".join(p.read_text(errors="ignore") for p in case_dir.glob("*.py") if p.is_file())
    return sorted(p.name for p in case_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in _CONFIG_SUFFIXES and p.name not in framework
                  and not p.name.startswith(".") and p.stat().st_size <= 5 * 1024 * 1024 and p.name in text)


def _edited_since_run(case_dir: Path) -> List[str]:
    """The case's input files (its top-level scripts, the files of 0/,
    constant/ and system/, not the mesh, not Allrun, and the scripts further
    down it had when the run ended) changed after its last run ended, i.e.
    after run_result.json was written; for a run stopped before it ended, its
    top-level scripts. Its scripts in a scripts/ folder were not carried, so a
    fix the manager made to one would have been dropped by the next run
    (nn_in_solver_demo_20261022_1129, case_006)."""
    record = case_dir / "run_result.json"
    if not record.is_file():
        # A run stopped before it ended (by a restart): its own scripts are the
        # case's newest, carried as they are.
        if not (case_dir / ".foamagent_state.json").is_file():
            return []
        # Its scripts further down too: stopped by a restart, an NN case lost
        # the scripts/parity_check.py its run had just fixed, while the manager
        # was told such scripts are carried (nn_in_solver_demo_20261022_1129).
        return sorted({p.name for p in case_dir.glob("*.py") if p.is_file()} | set(_case_scripts(case_dir))
                      | ({"Allrun.post"} if (case_dir / "Allrun.post").is_file() else set())
                      | set(_script_configs(case_dir)))
    ended = record.stat().st_mtime
    configs = set(_script_configs(case_dir))
    listed = _read_json(case_dir / _CASE_SCRIPTS)
    scripts_below = set(listed) if isinstance(listed, list) else set()
    found = []
    for path in case_dir.rglob("*"):
        rel = path.relative_to(case_dir)
        if not path.is_file() or rel.name == "Allrun" or "polyMesh" in rel.parts:
            continue
        # Allrun.post too: it runs the case's post-processing after a fixed Allrun
        if not ((len(rel.parts) == 1 and (path.suffix == ".py" or rel.name == "Allrun.post"
                                          or rel.name in configs))
                or rel.parts[0] in ("0", "constant", "system")
                or str(rel) in scripts_below):
            continue
        if path.stat().st_mtime > ended + 1:
            found.append(str(rel))
    return sorted(found)


def _run_succeeded(result: Dict[str, Any]) -> bool:
    """Accept both run-result schemas used in this repository."""
    if result.get("success") is True:
        return True
    return str(result.get("status", "") or "").strip().lower() in {"success", "ok"}


def _safe_variant_slug(raw: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "").strip()).strip("_-")
    return (slug or fallback)[:80]


def _model_coeffs_dict_name(momentum_transport_text: str) -> str:
    """``<ModelName>Coeffs`` for the RAS/LES model a case selects, or ""."""
    match = re.search(r"\bmodel\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", momentum_transport_text)
    if not match:
        match = re.search(r"\bRASModel\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", momentum_transport_text)
    return f"{match.group(1)}Coeffs" if match else ""


def _set_model_coefficients(case_dir: Path, parameters: Dict[str, float]) -> Dict[str, str]:
    """Write turbulence-model coefficients into ``<Model>Coeffs``.

    A compiled model exposes its coefficients through ``coeffDict()``, i.e.
    ``<ModelName>Coeffs`` inside constant/momentumTransport, and OpenFOAM
    materialises that sub-dictionary at RUNTIME via lookupOrAddToDict — it is
    never written back to the case files. So a plain text search over
    constant/ finds nothing to patch, and every coefficient-only experiment
    was rejected as "coefficient names were not found", making the cost-1
    action the search relies on for exploiting a family impossible to use.

    Creates the sub-dictionary when absent, updates entries in place when
    present. Returns {coefficient: relative path written}. The turbulence file
    is momentumTransport on openfoam.org and turbulenceProperties on
    openfoam.com; whichever the case has is written.
    """
    from cfd_langgraph.openfoam_version import case_file

    path = case_file(case_dir, "turbulence")
    if path is None:
        return {}
    rel = str(path.relative_to(case_dir))
    text = path.read_text(encoding="utf-8", errors="ignore")
    dict_name = _model_coeffs_dict_name(text)
    if not dict_name:
        return {}

    written: Dict[str, str] = {}
    block = re.search(rf"(^|\n)([ \t]*){re.escape(dict_name)}\s*\n?\s*\{{", text)
    if block:
        start = text.index("{", block.start())
        depth, end = 0, None
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return {}
        body = text[start + 1 : end]
        for key, value in parameters.items():
            entry = rf"(^|\n)(\s*){re.escape(key)}\s+[^;]+;"
            body, count = re.subn(entry, rf"\1\2{key} {value};", body)
            if not count:
                body = body.rstrip() + f"\n        {key} {value};\n    "
            written[key] = rel
        text = text[: start + 1] + body + text[end:]
    else:
        # No coeffs dictionary yet: add one inside the RAS/LES block, which
        # is where coeffDict() resolves from.
        parent = re.search(r"(^|\n)(\s*)(RAS|LES)\s*\n?\s*\{", text)
        if not parent:
            return {}
        start = text.index("{", parent.start())
        depth, end = 0, None
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return {}
        lines = "\n".join(f"        {k} {v};" for k, v in parameters.items())
        insert = f"\n    {dict_name}\n    {{\n{lines}\n    }}\n"
        text = text[:end] + insert + text[end:]
        for key in parameters:
            written[key] = rel

    path.write_text(text, encoding="utf-8")
    return written


# Coefficient names read from a runtime dictionary, in any of the forms
# OpenFOAM models use: lookupOrAddToDict("n", ...), lookupOrDefault<T>("n", ...),
# getOrDefault<T>/get<T>("n", ...), and readScalar/readLabel(dict.lookup("n")).
_COEFF_LOOKUP_RE = re.compile(
    # lookupOrAddToDict("x", ...) / lookupOrDefault<T>("x", ...) / get<T>("x")
    r'(?:lookupOrAddToDict|(?:lookupOrDefault|getOrDefault|get)\s*<[^>]*>)'
    r'\s*\(\s*\n?\s*"([A-Za-z_][A-Za-z0-9_]*)"'
    # readScalar(coeffs.lookup("x")) / readLabel(coeffs_.lookup("x"))
    r'|\b(?:readScalar|readLabel)\s*\(\s*\w+(?:_|\(\))?\.lookup'
    r'\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"'
    # coeffDict().template lookup<scalar>("x") -- the templated read. Missed
    # gemini's best model, which exposes C_esb exactly this way and was
    # reported as having no tunable coefficient at all, so DEEPEN was told to
    # rebuild rather than offered the no-build rerun this function exists to
    # find.
    r'|\.\s*(?:template\s+)?lookup\s*<[^>]*>\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"'
    # coeffDict().found("x") / coeffDict_.found("x") -- how a model offers an
    # alias or an optional coefficient; if it asks whether the dictionary
    # carries the name, the name is settable from the dictionary.
    r'|\bcoeffDict(?:_|\(\))?\s*\.\s*found\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"'
)


def _refinement_track_record(history: List[Dict[str, Any]]) -> str:
    """How refinements have actually gone in THIS study, as a sentence.

    The DEEPEN instruction used to push straight at the elite's runtime
    coefficients -- "changing one ALONE needs no recompile" -- and then ask for
    one change without restarting the mechanism. Read as written that is a
    parameter nudge, and a parameter nudge around an already-good point mostly
    goes downhill: measured across ph_codex_20260902_1806,
    ph_glm_20260902_2340 and ph_gemini38_20260902_2349, deepen beat its own
    parent 0 times in 18, some of it badly (a parent at -0.38% refined to
    +48%). The allocator did eventually learn and route around the arm, which
    is the system working -- but it spent about a fifth of the budget learning
    it, three times over, in three separate studies.

    Rather than assert any of that in the prompt, report what this study has
    seen. A run with no refinements yet gets no claim either way.
    """
    by_iteration = {e.get("iteration"): e for e in history if isinstance(e, dict)}

    def _value(entry: Optional[Dict[str, Any]]) -> Optional[float]:
        score = (entry or {}).get("score")
        value = score.get("value") if isinstance(score, dict) else None
        return value if isinstance(value, (int, float)) else None

    tried = beat = 0
    for entry in history:
        if not isinstance(entry, dict) or entry.get("search_action") != "deepen":
            continue
        child, parent = _value(entry), _value(by_iteration.get(entry.get("parent_iteration")))
        if child is None or parent is None:
            continue
        tried += 1
        beat += int(child < parent) if str(entry.get("baseline_direction", "min")) != "max" else int(child > parent)
    if tried < 3:
        return ""
    return (
        f"In this study {beat} of {tried} refinements have beaten the parent they "
        f"refined. Weigh that when you decide how large a change to make."
    )


def _coefficients_run(case_dir: Path) -> Dict[str, str]:
    """The model settings a case ran with: every scalar entry of its
    RAS/LES ``<model>Coeffs`` block and of the RAS/LES dictionary itself
    (model selection and switches aside), read with foamDictionary."""
    from cfd_langgraph import model_transfer as mt
    from cfd_langgraph.openfoam_version import find_installation

    install = find_installation("")
    bashrc = str(Path(install) / "etc" / "bashrc") if install else None
    try:
        where = mt._model_dict(case_dir, bashrc)
    except Exception:  # noqa: BLE001
        return {}
    if not where:
        return {}
    rel, top = where
    out: Dict[str, str] = {}

    def scalars(entry: str) -> None:
        rc, keys = mt._fd([rel, "-entry", entry, "-keywords"], bashrc, case_dir)
        if rc != 0:
            return
        for key in keys.split():
            if key in mt._NOT_SETTINGS or key in out:
                continue
            rc, value = mt._fd([rel, "-entry", f"{entry}/{key}", "-value"], bashrc, case_dir)
            value = " ".join(value.split())
            if rc == 0 and value and "{" not in value:
                out[key] = value

    rc, model = 1, ""
    for key in mt._MODEL_KEYS:
        rc, model = mt._fd([rel, "-entry", f"{top}/{key}", "-value"], bashrc, case_dir)
        model = model.strip() if rc == 0 else ""
        if model:
            break
    if model:
        scalars(f"{top}/{model}Coeffs")
    scalars(top)
    return out


def _runtime_coefficients(case_dir: Path) -> List[str]:
    """Coefficient names a compiled model exposes through its coeffDict.

    A model written with ``lookupOrAddToDict("cr1", ...)`` can be re-run with a
    different cr1 for one budget unit and no recompile
    (oed_run_experiment_candidate), instead of two units and a full rebuild.
    The proposer cannot know which names are tunable unless it is told, and on
    a real run it spent cost-2 code_mod rebuilds on nothing but C_cr = 1.2 and
    C_cr = 3.6 against a parent that exposed Ccr all along.

    Read from the parent's own sources, so this reflects what was actually
    compiled rather than what the hypothesis claimed.
    """
    names: List[str] = []
    models_dir = Path(case_dir) / "customModels"
    if not models_dir.is_dir():
        return names
    for source in sorted(models_dir.rglob("*.C")):
        try:
            text = source.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        # Every idiom OpenFOAM offers for reading a named coefficient out of a
        # dictionary, not just the one the first model happened to use.
        #
        # Matching `lookupOrAddToDict` alone missed the other two forms that
        # appear in this study's own candidates: `lookupOrDefault<scalar>` (4
        # occurrences) and `readScalar(coeffs.lookup(...))` (6). Measured over
        # the 55 recorded candidates, three reported NO tunable coefficients
        # while actually exposing cInner/cOuter, cW, and cXG/rXG -- and those
        # are exactly the coefficients each modification introduces, the ones
        # worth refining. It stayed invisible because a model derived from
        # kOmegaSST still reports the inherited stock names (alphaK1, beta1,
        # a1, b1), so the function looked like it was working.
        #
        # The cost of the miss is the thing this function exists to prevent:
        # the DEEPEN prompt falls back to "use action_type=code_mod", so
        # nudging one coefficient pays a full rebuild and compile-failure risk
        # instead of a no-build rerun.
        #
        # Lexical extraction of literal identifiers is what a regex is for --
        # there is no judgement here, and the result is checked against a real
        # corpus below -- but anything that needs a decision about a candidate
        # belongs in a model call, not a pattern.
        for match in re.finditer(_COEFF_LOOKUP_RE, text):
            name = next((g for g in match.groups() if g), None)
            if name and name not in names:
                names.append(name)
    return names


def _candidate_study_mode(candidate_path: Path) -> str:
    """'surrogate' or 'solver' for the study a candidate belongs to.

    Read from <out_dir>/study_mode.json -- candidates live in
    <out_dir>/open_ended_discovery/ -- the record every gate inside
    build_manager_tools reads, and 'solver' when it is absent, as there.
    """
    doc = _read_json(Path(candidate_path).parent.parent / "study_mode.json") or {}
    mode = str(doc.get("mode", "") or "").strip().lower()
    return "surrogate" if mode == "surrogate" else "solver"


def _file_listing(root: Path, *, limit: int = 60) -> List[str]:
    """Every file under ``root``: relative path, size, and when it was written."""
    if not root.is_dir():
        return [f"  (none: {root.name}/ does not exist)"]
    try:
        files = sorted(p for p in root.rglob("*") if p.is_file())
    except OSError:
        return ["  (unreadable)"]
    if not files:
        return [f"  (none: {root.name}/ is empty)"]
    out: List[str] = []
    for p in files[:limit]:
        try:
            st = p.stat()
            written = datetime.fromtimestamp(st.st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            out.append(f"  {p.relative_to(root)} ({st.st_size} bytes, written {written})")
        except OSError:
            out.append(f"  {p.relative_to(root)} (unreadable)")
    if len(files) > limit:
        out.append(f"  ... and {len(files) - limit} more files")
    return out


def _evidence_sha(evidence: str) -> str:
    return hashlib.sha1(str(evidence or "").encode("utf-8", "replace")).hexdigest()


def _build_finished_uncleanly(result: Dict[str, Any]) -> bool:
    """True when a build agent's result shows it did not finish its work.

    The status alone does not say so. The solver runner reports OK once a
    library compiled and a case reached End, the fitted-model runner once any
    prediction file exists -- both true of an agent stopped part-way. On
    airfrans_codex_20260913 a build stopped at its 9000 s limit came back OK
    and went to scoring unexamined; one stopped after two of its five seeds
    would have been scored as finished."""
    if not isinstance(result, dict) or not result:
        return True
    if str(result.get("status", "") or "").strip().upper() != "OK":
        return True
    if result.get("aborted_reason") or result.get("provider_error"):
        return True
    if result.get("finished_cleanly") is False:
        return True
    # A runner that records the agent's closing report, with an empty one: the
    # agent never said it was done (it ran out of turns, for instance).
    return "agent_final_payload" in result and not result.get("agent_final_payload")


def _harness_build_record(candidate_dir: Path, *, surrogate: bool, reason: str = "",
                          started_at: float = 0.0, proc: Any = None,
                          granted_timeout: int = 0) -> Dict[str, Any]:
    """The framework's own record of a build whose process ended without
    writing one -- killed at its subprocess limit, crashed, or interrupted."""
    candidate_dir = Path(candidate_dir)
    log_path = candidate_dir / "agentic_trajectory.log"
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
    except OSError:
        text = ""
    stderr = str(getattr(proc, "stderr", "") or "")
    if not reason:
        lines = [line.strip() for line in stderr.strip().splitlines() if line.strip()]
        reason = (lines[-1][:300] if lines else
                  f"the build process exited with code {getattr(proc, 'returncode', '?')} "
                  "before writing its result")
    duration = int(time.time() - started_at) if started_at else 0
    if not duration and log_path.is_file():
        try:
            duration = int(log_path.stat().st_mtime
                           - (candidate_dir / "candidate_invocation.json").stat().st_mtime)
        except OSError:
            duration = 0
    record: Dict[str, Any] = {
        "status": "KILLED",
        "written_by": "framework: the build process ended before writing its own result",
        "aborted_reason": reason,
        "error": stderr[-1500:],
        "provider_error": False,
        "duration_s": max(0, duration),
        "turns_used": text.count("--- turn "),
        "granted_timeout_s": int(granted_timeout or 0),
        "agent_final_payload": {},
        "case_dir": str(candidate_dir) if surrogate else "",
    }
    if surrogate:
        pred_dir = candidate_dir / "predictions"
        try:
            files = (sorted(str(p) for p in pred_dir.rglob("*") if p.is_file() and p.stat().st_size > 0)
                     if pred_dir.is_dir() else [])
        except OSError:
            files = []
        record.update({
            "produced_predictions": bool(files),
            "prediction_files": files,
            "submission_files": files,
            "submission_declared": False,
        })
    return record


def _submission_files(candidate_path: Path, execution_doc: Dict[str, Any]) -> "tuple[List[Path], bool]":
    """The prediction files a fitted-model candidate is scored on, and whether
    its agent declared them: the files it named as final in `done` when any of
    them exist, otherwise everything in its predictions folder."""
    candidate_path = Path(candidate_path)
    doc = execution_doc if isinstance(execution_doc, dict) else {}
    declared: List[Path] = []
    if doc.get("submission_declared"):
        declared = [Path(p) for p in (doc.get("submission_files") or [])]
    elif doc.get("agent_final_payload"):
        try:
            from surrogate_agentic import declared_submission_files  # type: ignore

            names, named = declared_submission_files(doc.get("agent_final_payload") or {}, candidate_path)
            declared = [Path(n) for n in names] if named else []
        except Exception:
            declared = []
    declared = [p for p in declared if p.is_file()]
    if declared:
        return declared, True
    pred_dir = candidate_path / "predictions"
    try:
        files = (sorted(p for p in pred_dir.rglob("*") if p.is_file() and p.stat().st_size > 0)
                 if pred_dir.is_dir() else [])
    except OSError:
        files = []
    return files, False


def _stage_submission(candidate_path: Path, files: List[Path]) -> Path:
    """A folder holding exactly ``files`` under predictions/, for the scoring wrapper.

    The wrapper scores whatever it finds under <dir>/predictions/, and build
    agents leave trial runs, probes and blends there: dlr_airfoil_codex_20260913b
    recorded 9.375 for a candidate whose ten real seeds give 9.312, and a
    folder with two real seeds and eleven blends would have passed a ten-seed
    check. Files are linked, not copied -- predictions can run to gigabytes --
    at the same paths below predictions/."""
    candidate_path = Path(candidate_path)
    stage = candidate_path / "scored_submission"
    shutil.rmtree(stage, ignore_errors=True)
    pred_root = (candidate_path / "predictions").resolve()
    for source in files:
        source = Path(source).resolve()
        try:
            rel = source.relative_to(pred_root)
        except ValueError:
            rel = Path(source.name)
        target = stage / "predictions" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            target.symlink_to(source)
    return stage


# What the harness itself writes into a fitted-model candidate's folder: its
# records of the build and the score, and the folders it stages and scores in.
# None of it is a prediction the candidate made.
_HARNESS_CANDIDATE_ENTRIES = frozenset({
    "agentic_result.json", "agentic_result.previous.json", "agentic_trajectory.log",
    "candidate_record.json", "candidate_invocation.json", "candidate_attempts.json",
    "unclean_finish_diagnosis.json", "validation_score.json", "run_result.json",
    "evaluation_run_result.json", "scored_submission", "scorer_output", "framework_scored",
})


def _unfinished_prediction_sets(candidate_path: Path, execution_doc: Dict[str, Any],
                                prefer_suffixes: Any = ()) -> List[List[Path]]:
    """The sets of files a fitted-model candidate's build wrote that could each
    be one prediction set, newest first.

    The files are the ones the study's file ledger records under the candidate's
    folder (who wrote what), plus the prediction files the build's own result
    lists; the harness's own records are left out. A set is the data files of one
    kind (suffix) in one folder. Whether a set is complete is NOT decided here:
    the study's scorer decides, exactly as it does for every candidate. Sets of a
    suffix the scorer has accepted before in this study (``prefer_suffixes``) are
    tried first, so its runs are not spent on a folder of logs."""
    candidate_path = Path(candidate_path).resolve()
    found: Dict[Path, None] = {}
    root = file_ledger.root_of(candidate_path)
    if root is not None:
        base = file_ledger.rel(root, candidate_path).rstrip("/") + "/"
        for entry in file_ledger.entries(root):
            path = str(entry.get("path", ""))
            if (entry.get("event") in ("created", "changed", "noted") and path.startswith(base)
                    and file_ledger.kind(path) == "record"):
                found[(Path(root) / path).resolve()] = None
    doc = execution_doc if isinstance(execution_doc, dict) else {}
    for listed in doc.get("prediction_files") or []:
        found[Path(str(listed)).resolve()] = None
    groups: Dict[Tuple[Path, str], List[Path]] = {}
    newest: Dict[Tuple[Path, str], float] = {}
    for path in found:
        try:
            rel = path.relative_to(candidate_path)
            st = path.stat()
        except (ValueError, OSError):
            continue
        if not rel.parts or rel.parts[0] in _HARNESS_CANDIDATE_ENTRIES or not path.is_file() or st.st_size == 0:
            continue
        key = (path.parent, path.suffix)
        groups.setdefault(key, []).append(path)
        newest[key] = max(newest.get(key, 0.0), st.st_mtime)
    preferred = set(prefer_suffixes or ())
    order = sorted(groups, key=lambda k: (k[1] not in preferred, -newest[k]))
    return [sorted(groups[k]) for k in order]


def _prediction_set_sha256(files: List[Path]) -> Optional[str]:
    """One digest for a set of prediction files: the digest of their contents'
    sorted digests. Names and order do not enter it, so the same predictions
    saved under other names are the same set."""
    digests: List[str] = []
    for f in files:
        h = hashlib.sha256()
        try:
            with open(f, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
        except OSError:
            return None
        digests.append(h.hexdigest())
    if not digests:
        return None
    return hashlib.sha256("\n".join(sorted(digests)).encode()).hexdigest()


def _score_components(metrics: Dict[str, Any], specs: List[Dict[str, Any]], primary: str,
                      scorer_output: Optional[Path]) -> Dict[str, Any]:
    """The parts behind a fitted-model candidate's one score, from what the
    study's scorer emitted for it.

    components: every other metric the scorer reported for this candidate.
    binding: the component whose value equals the primary's, when one does (a
      primary that is the worst of its parts is set by that part).
    per_seed: for each reported metric, the block of the scorer's own JSON output
      that holds that exact value beside its other statistics (its spread over
      seeds, under the names the scorer gives them), copied as written, with where
      it was found; plus worst_seed_minus_mean_in_std when the block names mean,
      std and the metric's worst end (max for a metric to minimise, min for one
      to maximise). A value found in more than one different block is left out
      rather than guessed."""
    def _num(v: Any) -> Optional[float]:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v) if math.isfinite(float(v)) else None

    values = {str(k): _num(v) for k, v in (metrics or {}).items()}
    values = {k: v for k, v in values.items() if v is not None}
    if not values:
        return {}
    out: Dict[str, Any] = {}
    components = {k: v for k, v in values.items() if k != primary}
    if components:
        out["components"] = components
    if primary in values and components:
        top = values[primary]
        same = [k for k, v in components.items() if math.isclose(v, top, rel_tol=1e-9, abs_tol=0.0)]
        if len(same) == 1:
            out["binding"] = same[0]

    blocks: List[Tuple[str, Dict[str, float]]] = []

    def _walk(node: Any, where: str) -> None:
        if isinstance(node, dict):
            nums = {str(k): _num(v) for k, v in node.items()}
            nums = {k: v for k, v in nums.items() if v is not None}
            if len(nums) >= 3:
                blocks.append((where, nums))
            for k, v in node.items():
                _walk(v, f"{where}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node[:200]):
                _walk(v, f"{where}[{i}]")

    if scorer_output is not None and Path(scorer_output).is_dir():
        for doc_path in sorted(Path(scorer_output).rglob("*.json"))[:20]:
            try:
                if doc_path.stat().st_size > 5_000_000:
                    continue
                _walk(json.loads(doc_path.read_text(encoding="utf-8", errors="ignore")), doc_path.name)
            except (OSError, ValueError):
                continue
    direction = {str(s.get("name")): str(s.get("direction") or "min") for s in specs or [] if isinstance(s, dict)}
    per_seed: Dict[str, Any] = {}
    for name, value in values.items():
        hits = {json.dumps(nums, sort_keys=True): (where, nums) for where, nums in blocks
                if any(math.isclose(v, value, rel_tol=1e-9, abs_tol=0.0) for v in nums.values())}
        if len(hits) != 1:
            continue
        where, nums = next(iter(hits.values()))
        entry: Dict[str, Any] = {"found_at": where, **nums}
        worst = nums.get("min" if direction.get(name) == "max" else "max")
        if worst is not None and nums.get("mean") is not None and nums.get("std"):
            entry["worst_seed_minus_mean_in_std"] = (
                (worst - nums["mean"]) / nums["std"] * (-1.0 if direction.get(name) == "max" else 1.0))
        per_seed[name] = entry
    if per_seed:
        out["per_seed"] = per_seed
    return out


def _surrogate_null_score_evidence(candidate_path: Path, execution_doc: Dict[str, Any],
                                   score_error: str,
                                   metric_vector: Optional[Dict[str, Any]]) -> str:
    """_null_score_evidence for a study whose candidates are fitted models.

    Such a candidate has no solver, mesh or graded case, so the solver-study
    evidence -- solver launches, "EVALUATION: never ran", a solver log -- reads
    as a failure that is not one. On malmo_gptoss120b_bedrock_20260913b the
    diagnosis, given exactly that, called a finished ten-seed model "not a
    valid CFD model ... not repairable" when it had simply never been scored.
    What explains a fitted model's missing score is whether it was scored,
    what the scoring wrapper said, and which prediction files exist.
    """
    lines: List[str] = [f"CANDIDATE: {candidate_path.name}"]
    if score_error:
        lines.append(f"SCORING ERROR: {score_error}")
    lines.append("")
    lines.append("BUILD RESULT (the build agent's own report):")
    for key in ("status", "aborted_reason", "error", "turns_used", "duration_s"):
        if key in execution_doc:
            lines.append(f"  {key}: {str(execution_doc.get(key))[:400]}")

    record = _read_json(candidate_path / "candidate_record.json") or {}
    vector = metric_vector if metric_vector is not None else record.get("metric_vector")
    lines.append("")
    if not score_error and vector is None and "score" not in record:
        lines.append("SCORING: no score has ever been computed for this candidate -- its "
                     "record holds no score, no scoring error and no metric vector.")
    else:
        lines.append(f"SCORING: recorded score {record.get('score')}")
        if isinstance(vector, dict):
            if vector.get("errors"):
                lines.append("  scoring wrapper errors: "
                             + json.dumps(vector.get("errors"), default=str)[:1500])
            raw = vector.get("raw_outputs") or {}
            if isinstance(raw, dict) and raw:
                lines.append("  what the scoring wrapper printed (tail):")
                lines.append(str(next(iter(raw.values())))[-2000:])

    lines.append("")
    lines.append("PREDICTION FILES (the candidate's predictions/ folder, which the scoring "
                 "wrapper reads):")
    lines.extend(_file_listing(candidate_path / "predictions"))
    lines.append("")
    lines.append("EVERYTHING ELSE IN THE CANDIDATE DIRECTORY:")
    try:
        for entry in sorted(candidate_path.iterdir()):
            if entry.name != "predictions":
                lines.append(f"  {'dir ' if entry.is_dir() else 'file'} {entry.name}")
    except OSError:
        lines.append("  (unreadable)")

    trajectory = candidate_path / "agentic_trajectory.log"
    if trajectory.is_file():
        try:
            size = trajectory.stat().st_size
            with trajectory.open("r", encoding="utf-8", errors="ignore") as handle:
                handle.seek(max(0, size - 3000))
                lines.append("")
                lines.append("TAIL OF THE BUILD AGENT'S TRAJECTORY:")
                lines.append(handle.read()[-3000:])
        except OSError:
            pass
    return "\n".join(lines)


def _null_score_evidence(candidate_path: Path, execution_doc: Dict[str, Any],
                         score_error: str,
                         metric_vector: Optional[Dict[str, Any]] = None) -> str:
    """Everything on disk that bears on why this candidate produced no score.

    Bounded on purpose: a diverged OpenFOAM log is 30 MB and its last 60 lines
    carry the whole story, while the middle would push out the compile error
    that actually explains it.
    """
    if _candidate_study_mode(candidate_path) == "surrogate":
        return _surrogate_null_score_evidence(candidate_path, execution_doc, score_error,
                                              metric_vector)
    lines: List[str] = []
    lines.append(f"CANDIDATE: {candidate_path.name}")
    if score_error:
        lines.append(f"SCORING ERROR: {score_error}")

    lines.append("")
    lines.append("BUILD RESULT (the model's own trial run, on the starter geometry):")
    for key in ("status", "compile_ok", "converged", "error", "compile_error_hint",
                "compiled_model_name", "solver_invocations"):
        if key in execution_doc:
            lines.append(f"  {key}: {str(execution_doc.get(key))[:400]}")

    evaluation = _read_json(candidate_path / "evaluation_run_result.json") or {}
    if evaluation:
        lines.append("")
        lines.append("EVALUATION OVER THE STUDY'S GRADED CASES:")
        lines.append(f"  declared: {evaluation.get('cases_declared')}"
                     f"  succeeded: {evaluation.get('cases_succeeded')}"
                     f"  timed_out: {evaluation.get('timed_out_cases')}"
                     f"  abandoned: {evaluation.get('abandoned')}")
        failures = evaluation.get("failures") or []
        if failures:
            lines.append(f"  {len(failures)} case(s) failed:")
            for entry in failures[:12]:
                lines.append(f"    - {entry.get('case')}: {str(entry.get('error'))[:220]}")
            if len(failures) > 12:
                lines.append(f"    ... and {len(failures) - 12} more")
        else:
            lines.append("  no per-case failures recorded")
    else:
        lines.append("")
        lines.append("EVALUATION: never ran (no evaluation_run_result.json).")

    # The tail of a solver log that actually failed, if one can be found.
    log_source: Optional[Path] = None
    for entry in (evaluation.get("failures") or []):
        directory = Path(str(entry.get("case_dir") or ""))
        if directory.is_dir():
            logs = sorted(directory.glob("log.*"), key=lambda q: q.stat().st_mtime, reverse=True)
            if logs:
                log_source = logs[0]
                break
    if log_source is None:
        case_dir = Path(str(execution_doc.get("case_dir") or ""))
        if case_dir.is_dir():
            logs = sorted(case_dir.glob("log.*"), key=lambda q: q.stat().st_mtime, reverse=True)
            log_source = logs[0] if logs else None
    if log_source is not None:
        try:
            size = log_source.stat().st_size
            with log_source.open("r", encoding="utf-8", errors="ignore") as handle:
                handle.seek(max(0, size - 6000))
                tail = handle.read()
            lines.append("")
            lines.append(f"TAIL OF {log_source.name} ({size} bytes):")
            lines.append(tail[-6000:])
        except OSError:
            pass

    trajectory = candidate_path / "agentic_trajectory.log"
    if trajectory.is_file():
        try:
            size = trajectory.stat().st_size
            with trajectory.open("r", encoding="utf-8", errors="ignore") as handle:
                handle.seek(max(0, size - 3000))
                lines.append("")
                lines.append("TAIL OF THE BUILD AGENT'S TRAJECTORY:")
                lines.append(handle.read()[-3000:])
        except OSError:
            pass
    return "\n".join(lines)


# The solver-study diagnosis prompts speak of meshes, graded cases and closures.
# A study whose candidates are fitted models has none of those, and a diagnosis
# asked in those terms judges the missing solver run to be the failure.
_SURROGATE_NULL_SCORE_PROMPT = (
    "A candidate in an automated model search produced no score.\n"
    "In this study each candidate is a fitted model: it writes prediction files, "
    "and the study's own scorer, run through a scoring wrapper, turns those files "
    "into numbers. There is no solver, mesh or evaluation case, so the absence of "
    "solver launches, compiled libraries or evaluation runs is expected and is not "
    "a failure.\n\n"
    "Diagnose it from the evidence below, the way an engineer reading the run "
    "would: what failed, was it the tooling or the model, and is it worth another "
    "attempt. A missing score can come from the candidate never having been "
    "scored at all; from a scoring wrapper that could not find or read the "
    "prediction files; from prediction files that are missing, incomplete or in a "
    "form the scorer does not accept; or from the model itself producing unusable "
    "predictions or breaking a data-usage rule.\n\n"
    "Set alters_graded_setup=true if the repair you propose would change the data "
    "split, the metric, the scorer, or the model being tested. Scoring a candidate "
    "that was never scored, re-running the scorer, or moving or renaming finished "
    "prediction files without changing a single predicted value does not.\n\n"
    "Set score_anyway=true when the prediction files on disk are complete and in "
    "the form the scorer needs, so that a score computed from them should be "
    "trusted.\n\n"
)

_SURROGATE_UNCLEAN_FINISH_PROMPT = (
    "A build agent in an automated model search stopped before finishing cleanly. "
    "Decide what should happen to its work.\n\n"
    "In this study each candidate is a fitted model: the agent trains it and writes "
    "prediction files, and the study's own scorer turns those files into numbers. "
    "There is no solver, mesh, compiled library or case dictionary, so their absence "
    "is expected.\n\n"
    "The question is NOT primarily whether it failed. It is whether what is on disk "
    "is FINISHED. An agent killed part-way leaves prediction files that look healthy "
    "and mean nothing: files from an early trial or a placeholder fit, files for "
    "only some of the seeds or runs the study requires, or files from a model "
    "version the agent had already moved past. Catching that is the single most "
    "important thing for you to do.\n\n"
    "So compare the prediction files, and when each was written, with what the "
    "agent was doing at the end of its trajectory and with what the study "
    "requires. Set model_is_complete accordingly, and say in your cause which files "
    "you checked.\n\n"
    "Then choose ONE verdict:\n"
    "  complete -- every prediction file the study requires is on disk and was "
    "written by the finished model; the agent ran out of turns or clock during "
    "tidying-up, not during the work. Score it.\n"
    "  repair -- something specific and bounded is broken in our plumbing, such as "
    "finished predictions written under a name or in a folder the scorer does not "
    "read. Name the exact steps.\n"
    "  extend -- training or prediction was still genuinely in progress and more "
    "time would plausibly finish it. Only choose this if the trajectory shows real "
    "forward progress, not if the agent was thrashing on the same error.\n"
    "  abandon -- the model itself is broken or diverging, or the agent made no "
    "meaningful progress. Say so plainly; a candidate that is not going to work is "
    "better dropped than ground through more attempts.\n\n"
    "For extend you must justify extra_seconds_needed with arithmetic in "
    "estimate_basis, from the evidence: how much training or prediction remains and "
    "how long each unit of it has actually been taking. An estimate with no "
    "arithmetic behind it will be refused. Be realistic rather than generous -- the "
    "time comes out of the same budget every other candidate draws on. If the "
    "arithmetic says the remaining work needs more than a few hours, extending is "
    "the wrong answer however real the progress: the work itself is too big for one "
    "slot, and the honest verdict is abandon with the cost stated in cause, so the "
    "search can propose a cheaper version of the same idea.\n\n"
    "A repair may fix our own plumbing. It may NOT change the data split, the "
    "metric, the scorer or the model under test, and may not change a single "
    "predicted value: set alters_graded_setup=true if the repair you describe would, "
    "and it will not be applied.\n\n"
)


def _diagnose_null_score(candidate_path: Path, execution_doc: Dict[str, Any],
                         score_error: str, settings: Any,
                         metric_vector: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read the wreckage and say what happened, the way a person would.

    A null score used to be a full stop: the candidate was recorded FAILED with
    no reason attached, and the run moved on. That discarded real results --
    cdomega_f1_taper_045_065 solved all 32 graded cases and was the best model
    in run closure_20260826_codex at +4.20%, thrown away because its build's
    trial run had not converged. A person looking at that would have asked why,
    seen the 32 successes, and kept it.

    So the question is put to the model, with the actual evidence: the build
    result, every case's own failure reason, the tail of a log that failed, and
    the build agent's last moves. It answers what went wrong, whether a bounded
    change would fix it, and -- critically -- whether that change would touch
    anything the benchmark grades on, because a "fix" that alters the mesh,
    the physics or the closure under test is not a fix, it is a different
    experiment.

    Never raises: a diagnosis that fails leaves the candidate exactly as it
    was, which is the old behaviour.
    """
    evidence = _null_score_evidence(candidate_path, execution_doc, score_error, metric_vector)
    try:
        from cfd_langgraph.llm.factory import create_langchain_llm

        llm = create_langchain_llm(model=settings.model, temperature=0.0)
        if _candidate_study_mode(candidate_path) == "surrogate":
            verdict = structured_output(llm, _NullScoreDiagnosis).invoke(
                _SURROGATE_NULL_SCORE_PROMPT + evidence
            )
            result = verdict.model_dump()
            result["ok"] = True
            result["evidence_sha"] = _evidence_sha(evidence)
            return result
        verdict = structured_output(llm, _NullScoreDiagnosis).invoke(
            "A candidate model in an automated CFD closure search produced no score.\n"
            "Diagnose it from the evidence below, the way an engineer reading the run "
            "would: what failed, was it the tooling or the model, and is it worth "
            "another attempt.\n\n"
            "Judge the GRADED cases above the build's own trial run. The trial run is "
            "one case on the starter geometry that the build agent used while "
            "developing; the graded cases are what the study is scored on. A model "
            "that solved every graded case has not failed, whatever the trial run did.\n\n"
            "Set alters_graded_setup=true if the repair you propose would change the "
            "mesh, boundary conditions, physics, endTime, or the closure itself. "
            "Relaxing solver tolerances or fixing our own scoring plumbing does not. "
            "Be honest: if the closure diverged, say so and set repairable=false, "
            "because grinding through two more attempts on a broken model wastes "
            "budget that a different mechanism could use.\n\n"
            "Set score_anyway=true when the graded cases are sound enough that a score "
            "computed over them should be trusted despite the trial run. Judge that "
            "from what the cases actually did, not from a count: cases that ran to End "
            "and wrote results are evidence; cases that diverged, timed out, or wrote "
            "nothing are not, and a score built on those is worse than no score. Note "
            "that this study's metric is a mean over the FULL declared set, so a score "
            "will be refused anyway if any declared case is missing — say so in cause "
            "if that is the situation.\n\n"
            + evidence
        )
        result = verdict.model_dump()
        result["ok"] = True
        result["evidence_sha"] = _evidence_sha(evidence)
        return result
    except Exception as exc:
        return {
            "ok": False,
            "cause": f"diagnosis unavailable ({type(exc).__name__}: {exc})",
            "category": "unknown",
            "repairable": False,
            "alters_graded_setup": False,
            "repair_steps": [],
            "confidence": 0.0,
        }


def _unclean_finish_evidence(candidate_path: Path, execution_doc: Dict[str, Any],
                             granted_timeout_s: int, max_turns: int) -> str:
    """Everything bearing on why a build agent stopped before finishing.

    Deliberately different from _null_score_evidence, which reads the wreckage
    of a run that produced no number. This reads the wreckage of a run that
    stopped early and may well have produced a number anyway -- a number that
    looks fine and means nothing, because the model it scored was never
    finished. So the evidence here is about COMPLETENESS, not failure: how far
    the agent got, what it left on disk, and above all whether the value it was
    working out ever reached the case that gets graded.

    Nothing here is parsed into a verdict. The model source and the case's
    activation dictionary go in verbatim and the reading of them is the
    diagnosing model's job, because the thing being judged -- "is this
    coefficient the fitted one or the class default?" -- is a question about
    C++ and OpenFOAM semantics, not a pattern a matcher can settle.
    """
    lines: List[str] = []
    lines.append(f"CANDIDATE: {candidate_path.name}")
    lines.append("")
    lines.append("HOW THE BUILD AGENT STOPPED:")
    lines.append(f"  reported status: {execution_doc.get('status')}")
    lines.append(f"  aborted_reason: {execution_doc.get('aborted_reason') or '(none recorded)'}")
    lines.append(f"  error: {str(execution_doc.get('error') or '(none)')[:300]}")
    turns = execution_doc.get("turns_used")
    lines.append(f"  turns used: {turns} of a {max_turns}-turn cap"
                 + ("  <-- AT THE CAP" if isinstance(turns, int) and turns >= max_turns else ""))
    duration = execution_doc.get("duration_s")
    lines.append(f"  wall clock: {duration}s of a {granted_timeout_s}s fence"
                 if granted_timeout_s else f"  wall clock: {duration}s (no fence was set)")
    # A fitted-model candidate has no solver, library or trial case, and "solver
    # launches made: 0" beside "compiled a library: False" reads as a build that
    # never started. How far it got shows in the prediction files it wrote.
    surrogate = _candidate_study_mode(candidate_path) == "surrogate"
    if not surrogate:
        solves = execution_doc.get("solver_invocations")
        lines.append(f"  solver launches made: {solves}")
        if isinstance(solves, int) and solves > 0 and isinstance(duration, (int, float)) and duration > 0:
            lines.append(f"  => averaged {duration / solves:.0f}s per solver launch, which is the "
                         f"number to reason from when estimating how much longer it needs")
        lines.append(f"  compiled a library: {execution_doc.get('compile_ok')}")
        lines.append(f"  its own trial case converged: {execution_doc.get('converged')}")

    # What the agent left behind. A fit that ran and then died leaves its
    # result on disk -- frozen_alphaK2.json, fit_evidence.json and the like --
    # and that file is the difference between "needs more time" and "needs the
    # number copying into the case".
    lines.append("")
    lines.append("WHAT THE AGENT LEFT IN ITS DIRECTORY:")
    try:
        for entry in sorted(candidate_path.iterdir()):
            kind = "dir " if entry.is_dir() else "file"
            size = entry.stat().st_size if entry.is_file() else 0
            lines.append(f"  {kind} {entry.name}" + (f" ({size} bytes)" if size else ""))
    except OSError:
        lines.append("  (unreadable)")
    if surrogate:
        lines.append("")
        lines.append("PREDICTION FILES (predictions/, which the study's scorer reads), "
                     "with when each was written:")
        lines.extend(_file_listing(candidate_path / "predictions"))
        lines.append("")
        lines.append("MODEL FOLDER (model/):")
        lines.extend(_file_listing(candidate_path / "model", limit=40))

    # The fit's OWN record of what it did, which is the direct evidence of
    # progress and the thing this diagnosis most often gets wrong without it.
    #
    # Measured on run closure_20260826_codex: bradshaw_b1_solver_fit was
    # diagnosed "abandon" on the stated grounds of "no converged trial,
    # fitted-value artifact, or fresh case-local .so" while eight converged
    # objective evaluations and a selected coefficient sat in
    # objective_ledger.jsonl and fit_status_bounded_035_070.json right beside
    # the trajectory. The diagnosis was reading the agent's last few turns and
    # nothing else, so a fit that was working looked like one that had never
    # started. A solver-in-the-loop fit writes its progress to a ledger by
    # design; that ledger is the answer to "did this make progress", and it
    # belongs in front of whoever is deciding.
    #
    # Ledger lines go in as raw text, oldest and newest, with no interpretation
    # here: whether an objective that moved 0.13% across the whole coefficient
    # range counts as progress is a judgement about the physics, not a
    # threshold this function should be applying.
    ledgers = sorted(
        [q for q in candidate_path.glob("*.jsonl") if "ledger" in q.name.lower()]
        + [q for q in candidate_path.glob("*ledger*.json") if q.is_file()]
    )
    for ledger in ledgers[:3]:
        try:
            rows = ledger.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
        except OSError:
            continue
        if not rows:
            continue
        lines.append("")
        lines.append(f"FIT LEDGER {ledger.name} -- {len(rows)} objective evaluation(s) "
                     f"recorded. This is the fit's own account of its progress:")
        for row in rows[:6]:
            lines.append("  " + row[:600])
        if len(rows) > 12:
            lines.append(f"  ... {len(rows) - 12} more ...")
        for row in rows[max(6, len(rows) - 6):]:
            lines.append("  " + row[:600])

    # Status and self-reported-failure files a fit driver writes when it
    # finishes or gives up. crossgrad_ksource_solver_fit wrote
    # FIT_INCOMPLETE.json saying "incomplete_do_not_score_as_fitted" and
    # nothing was looking at it.
    for pattern in ("fit_status*.json", "FIT_*.json", "frozen_*.json", "fit_*.json"):
        for status in sorted(candidate_path.glob(pattern))[:2]:
            try:
                if status.stat().st_size > 6000:
                    continue
                lines.append("")
                lines.append(f"FIT STATUS {status.name}:")
                lines.append(status.read_text(encoding="utf-8", errors="ignore")[:6000])
            except OSError:
                continue

    # Small JSON artifacts verbatim: these are where a fit records what it
    # converged to, and their contents decide whether the work was done.
    known = {"agentic_result.json", "candidate_record.json", "candidate_invocation.json",
             "evaluation_run_result.json"}
    shown = 0
    for artifact in sorted(candidate_path.glob("*.json")):
        if artifact.name in known or shown >= 4:
            continue
        try:
            if artifact.stat().st_size > 4000:
                continue
            lines.append("")
            lines.append(f"ARTIFACT {artifact.name}:")
            lines.append(artifact.read_text(encoding="utf-8", errors="ignore")[:4000])
            shown += 1
        except OSError:
            continue

    # The compiled model's own source, and the dictionary that activates it in
    # a graded case. Read together these answer the question that matters: is
    # the number the agent worked out actually in the model that will run, or
    # is the model sitting at whatever its class defaults to?
    case_dir = Path(str(execution_doc.get("case_dir") or ""))
    sources = sorted(case_dir.glob("customModels/*/*.C")) if case_dir.is_dir() else []
    sources = [q for q in sources if "lnInclude" not in q.parts]
    if sources:
        try:
            text = sources[0].read_text(encoding="utf-8", errors="ignore")
            lines.append("")
            lines.append(f"COMPILED MODEL SOURCE {sources[0].name} ({len(text)} chars):")
            lines.append(text[:9000] + ("\n... (truncated)" if len(text) > 9000 else ""))
        except OSError:
            pass
    for dict_name in ("constant/momentumTransport", "constant/turbulenceProperties",
                      "constant/physicalProperties", "constant/transportProperties",
                      "constant/fvModels", "constant/fvOptions", "system/fvOptions",
                      "system/fvConstraints"):
        activation = case_dir / dict_name
        if activation.is_file():
            try:
                lines.append("")
                lines.append(f"ACTIVATION DICTIONARY {dict_name} IN THE BUILT CASE:")
                lines.append(activation.read_text(encoding="utf-8", errors="ignore")[-2500:])
            except OSError:
                pass

    trajectory = candidate_path / "agentic_trajectory.log"
    if trajectory.is_file():
        try:
            size = trajectory.stat().st_size
            with trajectory.open("r", encoding="utf-8", errors="ignore") as handle:
                handle.seek(max(0, size - 9000))
                lines.append("")
                lines.append(f"TAIL OF THE BUILD AGENT'S TRAJECTORY ({size} bytes total) -- "
                             f"this is what it was doing when it stopped:")
                lines.append(handle.read()[-9000:])
        except OSError:
            pass
    return "\n".join(lines)


def _diagnose_unclean_finish(candidate_path: Path, execution_doc: Dict[str, Any],
                             granted_timeout_s: int, max_turns: int,
                             extensions_used: int, settings: Any) -> Dict[str, Any]:
    """Read an unfinished build and say what should happen to it.

    The gap this closes: diagnosis used to fire only when a candidate produced
    NO score. A build agent that is killed at the wall clock mid-fit produces
    a score -- its library compiled, its cases all run, and every one of them
    runs the closure at whatever the class defaults to, because the coefficient
    the agent was still fitting never reached the case dictionary. Measured on
    run closure_20260826_codex: six candidates came back at 0.1136009392817217
    against a baseline of 0.11360099048446087, bit-identical across five
    different mechanisms, and every one was recorded as a real evaluation of a
    real model. Nothing was null, so nothing was ever diagnosed, and the
    archive learned that fitting does not work from six experiments that never
    ran.

    So this is asked BEFORE the result is accepted, of every agent that did not
    finish cleanly, and it answers a different question from the null-score
    diagnosis: not "why did this fail" but "is what is on disk actually
    finished". The four verdicts it can return map onto the four things a
    person would do -- score it, fix it, give it more time, or drop it.

    Never raises: a diagnosis that fails returns verdict "unknown", which the
    caller treats as "no opinion" and leaves the candidate exactly as it was.
    """
    evidence = _unclean_finish_evidence(candidate_path, execution_doc,
                                        granted_timeout_s, max_turns)
    try:
        from cfd_langgraph.llm.factory import create_langchain_llm

        from cfd_langgraph.llm.retry import call_with_retry

        llm = create_langchain_llm(model=settings.model, temperature=0.0)
        diagnoser = structured_output(llm, _UncleanFinishDiagnosis)
        prompt_text = (
            "A build agent in an automated CFD closure search stopped before finishing "
            "cleanly. Decide what should happen to its work.\n\n"
            "The question is NOT primarily whether it failed. It is whether what is on "
            "disk is FINISHED. An agent that compiled a parameterised model and was "
            "killed while still fitting its coefficient leaves behind something that "
            "compiles, runs, and scores -- as the unmodified baseline, because the "
            "coefficient it was working out never reached the case. That result looks "
            "healthy and is worthless, and it is the single most important thing for "
            "you to catch.\n\n"
            "So read the model source and the activation dictionary together and ask: "
            "if this case ran right now, would it run the intended model, or would it "
            "run the class defaults? A coefficient the source reads from the case "
            "dictionary, that the case dictionary does not set, is a default. A "
            "coefficient compiled into the source as a literal is not. Set "
            "model_is_complete accordingly, and say in your cause which coefficients "
            "you checked and where you found them.\n\n"
            "Then choose ONE verdict:\n"
            "  complete -- the model is finished and self-contained. The agent ran out "
            "of turns or clock during tidying-up, not during the work. Score it.\n"
            "  repair -- something specific and bounded is broken in our plumbing: a "
            "library that is not being loaded, a coefficient the agent computed and "
            "left in a file but never wrote into the case, a missing dictionary entry. "
            "Name the exact steps.\n"
            "  extend -- the work itself was still genuinely in progress and more time "
            "would plausibly finish it. Only choose this if the trajectory shows real "
            "forward progress, not if the agent was thrashing on the same error.\n"
            "  abandon -- the closure itself is broken, diverged, or ill-posed, or the "
            "agent made no meaningful progress. Say so plainly; a candidate that is "
            "not going to work is better dropped than ground through more attempts.\n\n"
            "If a FIT LEDGER is shown, it is the fit's own record of what it "
            "achieved and it outranks anything the trajectory tail suggests. A ledger "
            "with converged objective evaluations in it means the fit WAS working, "
            "however the agent's last turns looked. Read it for three things:\n"
            "  - how many evaluations completed, and how long each one took;\n"
            "  - whether a coefficient was selected and written down;\n"
            "  - whether the objective actually MOVES across the range explored. An "
            "objective that varies by a fraction of a percent between the extremes "
            "means the coefficient does nothing, and more time will buy more of "
            "nothing -- say so and abandon, however healthy the fit machinery looks.\n"
            "Watch for two specific traps the ledger exposes: an optimiser whose "
            "bounds exclude the best value it actually measured, and an optimiser that "
            "reported success after a handful of evaluations, which is a box-corner, "
            "not a fit.\n\n"
            "For extend you must justify extra_seconds_needed with arithmetic in "
            "estimate_basis, from the evidence: how many solver launches or optimiser "
            "iterations remain, and how long each has actually been taking. An estimate "
            "with no arithmetic behind it will be refused. Be realistic rather than "
            "generous -- the time comes out of the same budget every other candidate "
            "draws on. If the arithmetic says the remaining work needs more than a few "
            "hours, extending is the wrong answer however real the progress: the work "
            "itself is too big for one slot, and the honest verdict is abandon with the "
            "cost stated in cause, so the search can propose a cheaper version of the "
            "same idea.\n\n"
            "A repair may fix our own plumbing. It may NOT change the mesh, the "
            "boundary conditions, the physics, the endTime, or the closure under test: "
            "set alters_graded_setup=true if the repair you describe would touch any of "
            "those, and it will not be applied.\n\n"
            f"This candidate has already been extended {extensions_used} time(s).\n\n"
            + evidence
        )
        if _candidate_study_mode(candidate_path) == "surrogate":
            prompt_text = (
                _SURROGATE_UNCLEAN_FINISH_PROMPT
                + f"This candidate has already been extended {extensions_used} time(s).\n\n"
                + evidence
            )
        # Retried through a provider refusal: on malmo_qwen38flash_20260912 a
        # single 429 here turned a diagnosis into "unavailable".
        verdict = call_with_retry(lambda: diagnoser.invoke(prompt_text), "unclean-finish diagnosis")
        result = verdict.model_dump()
        result["ok"] = True
        return result
    except Exception as exc:
        return {
            "ok": False,
            "cause": f"diagnosis unavailable ({type(exc).__name__}: {exc})",
            "verdict": "unknown",
            "model_is_complete": False,
            "stopped_because": "unknown",
            "work_completed": "",
            "extra_seconds_needed": 0,
            "estimate_basis": "",
            "repair_steps": [],
            "alters_graded_setup": False,
            "confidence": 0.0,
        }


# Attempts allowed when reading the study's stated improvement target. The
# answer decides what counts as success, so a transient provider failure
# must not silently become "no target".
_TARGET_EXTRACTION_ATTEMPTS = 3


def _llm_target_improvement_pct(topic: str, settings: Any) -> float:
    """The success threshold the study's own prompt asks for.

    Read by the model, and only by the model. The pattern-matching fallback
    that used to sit behind this is gone: it had to anticipate the phrasing,
    and when it guessed wrong it returned 0 -- "no threshold at all" -- in
    silence. The natural sentence "beating the unmodified baseline (Cf RMSE
    0.004297) by at least 10%" defeated it, because the decimal point in the
    quoted baseline looked like the end of a sentence, and "maximise heat
    transfer by at least 12%" defeated it too. A wrong 0 here is the worst
    answer available, since a 0% threshold makes any candidate that is not
    strictly worse count as a success.

    Returns 0.0 for a topic that asks to beat baseline without naming a
    margin, which is a real answer. It also returns 0.0 when the model cannot
    be reached after retrying -- there is no better guess to make -- but says
    so loudly rather than letting a failed call look like a topic with no
    target.
    """
    from cfd_langgraph.llm.factory import create_langchain_llm
    from cfd_langgraph.utils import extract_json_object

    system = (
        "Read a research topic and report the minimum improvement over "
        "baseline it demands, as a percentage.\n"
        'Reply with STRICT JSON only: {"target_improvement_pct": <number or null>}.\n'
        "Use null when the topic asks to beat baseline without naming a "
        "margin. Never invent a margin. A number quoted as the baseline "
        "VALUE is not a target. Percentages of anything other than the "
        "improvement over baseline are not the target either."
    )
    last_error: Optional[Exception] = None
    for attempt in range(_TARGET_EXTRACTION_ATTEMPTS):
        try:
            llm = create_langchain_llm(model=settings.model, temperature=0.0)
            reply = llm.invoke([("system", system), ("user", f"TOPIC:\n{topic}")])
            text = getattr(reply, "content", "")
            if isinstance(text, list):
                text = "".join(b.get("text", "") for b in text if isinstance(b, dict))
            # Brace-matched rather than pattern-matched, so a reply that wraps
            # the object in prose or nests one inside it still parses.
            value = json.loads(extract_json_object(str(text))).get("target_improvement_pct")
            if value is None:
                return 0.0
            parsed = float(value)
            if 0.0 <= parsed <= 100.0:
                return parsed
            last_error = ValueError(f"out-of-range target {parsed}")
        except Exception as exc:  # noqa: BLE001 - any provider or parse error
            last_error = exc
        print(
            f"[oed] improvement-target extraction attempt "
            f"{attempt + 1}/{_TARGET_EXTRACTION_ATTEMPTS} failed: {last_error}",
            flush=True,
        )
    print(
        "[oed] WARNING: could not read this study's improvement target from its "
        "topic. Treating it as 'beat baseline, no stated margin'. If the topic "
        "does name a target, success will be judged against 0% until this is "
        "re-read.",
        flush=True,
    )
    return 0.0


def _llm_study_target(
    topic: str, settings: Any, *, primary_metric: str = "", baseline_value: Any = None,
    direction: str = "min", metric_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The success threshold a study asks for, however the topic states it.

    A topic may name a percentage improvement over baseline, or a value the
    optimised quantity has to reach -- "below 0.003", "under 1.0", "at least
    15" -- or targets on the individual quantities that the optimised quantity
    combines. The percentage-only reader could represent just the first, so
    for everything else it answered "no margin" and the study ran against 0%.
    Measured on the malmo surrogate study: the topic sets three absolute error
    targets, the model correctly answered null to "what percentage?", and the
    search would have counted any improvement at all as reaching the goal,
    when meeting it needs 79.76%.

    So the model is shown the optimised quantity -- its name, direction,
    definition and verified baseline -- and reports the threshold in whichever
    form the topic uses. An absolute value is converted to a percentage with
    the same formula every candidate is scored by, so the stopping rule and
    the scores stay on one scale. The model reads; this only converts.

    Returns {target_improvement_pct, target_kind, target_value, target_basis}.
    target_kind is "percent", "absolute", "none", or "unavailable" when the
    model could not be reached.
    """
    from cfd_langgraph.llm.factory import create_langchain_llm
    from cfd_langgraph.utils import extract_json_object

    direction = "max" if str(direction).strip().lower() == "max" else "min"
    try:
        baseline = float(baseline_value) if baseline_value is not None else None
        if baseline is not None and not math.isfinite(baseline):
            baseline = None
    except (TypeError, ValueError):
        baseline = None
    spec = metric_spec or {}
    quantity = ""
    if primary_metric:
        quantity = (
            "\n\nTHE OPTIMISED QUANTITY:\n"
            f"name: {primary_metric}\n"
            f"direction: {'higher' if direction == 'max' else 'lower'} is better\n"
            f"definition: {str(spec.get('computation_hint') or spec.get('description') or '(not recorded)')[:2500]}\n"
            f"verified baseline value: {baseline if baseline is not None else '(not measured)'}"
        )
    system = (
        "Read a research topic and report the success threshold it demands for "
        "the quantity the study optimises. The topic may state it as an "
        "improvement over baseline in percent, as a value the optimised quantity "
        "must reach, or as targets on the individual quantities the optimised "
        "quantity combines.\n"
        "Reply with STRICT JSON only, exactly one of:\n"
        '  {"kind": "percent", "value": <number>}\n'
        '  {"kind": "absolute", "value": <number>}\n'
        '  {"kind": "none"}\n'
        "\"absolute\" is a value of THE OPTIMISED QUANTITY described below, in "
        "its own units, never a value of some other quantity. If the targets are "
        "on the individual quantities the optimised quantity combines, report the "
        "value of the optimised quantity at which those targets are exactly met, "
        "using its definition. Use \"none\" when the topic only asks to beat the "
        "baseline. Never invent a threshold. A number quoted as the baseline's "
        "value is not a target."
    )

    def _done(pct: float, kind: str, value: Any, basis: str) -> Dict[str, Any]:
        return {"target_improvement_pct": float(pct), "target_kind": kind,
                "target_value": value, "target_basis": basis}

    last_error: Optional[Exception] = None
    for attempt in range(_TARGET_EXTRACTION_ATTEMPTS):
        try:
            llm = create_langchain_llm(model=settings.model, temperature=0.0)
            reply = llm.invoke([("system", system), ("user", f"TOPIC:\n{topic}{quantity}")])
            text = getattr(reply, "content", "")
            if isinstance(text, list):
                text = "".join(b.get("text", "") for b in text if isinstance(b, dict))
            answer = json.loads(extract_json_object(str(text)))
            kind = str(answer.get("kind", "") or "").strip().lower()
            if kind == "none":
                return _done(0.0, "none", None, "the topic asks to beat the baseline without a stated margin")
            value = float(answer.get("value"))
            if not math.isfinite(value):
                raise ValueError(f"non-finite target {answer.get('value')!r}")
            if kind == "percent":
                if value < 0 or (direction == "min" and value > 100.0):
                    raise ValueError(f"out-of-range percentage {value}")
                return _done(value, "percent", value, f"the topic asks for {value:g}% improvement over baseline")
            if kind == "absolute":
                if baseline is None:
                    raise ValueError("absolute target given but no verified baseline to convert it against")
                pct = _improvement_pct(value, baseline, direction)
                if pct <= 0:
                    print(f"[oed] WARNING: the stated target {value:g} for {primary_metric} is not better "
                          f"than the verified baseline {baseline:g}; judging success as 'beat baseline'.",
                          flush=True)
                    return _done(0.0, "absolute", value,
                                 f"stated target {value:g} is not better than baseline {baseline:g}")
                return _done(pct, "absolute", value,
                             f"{primary_metric} must reach {value:g} "
                             f"({'at least' if direction == 'max' else 'at most'}), from a verified "
                             f"baseline of {baseline:g}: {pct:.4f}% improvement")
            raise ValueError(f"unrecognised kind {kind!r}")
        except Exception as exc:  # noqa: BLE001 - any provider or parse error
            last_error = exc
        print(f"[oed] study-target extraction attempt {attempt + 1}/{_TARGET_EXTRACTION_ATTEMPTS} "
              f"failed: {last_error}", flush=True)
    print("[oed] WARNING: could not read this study's success threshold from its topic. Treating it "
          "as 'beat baseline, no stated margin'; success will be judged against 0% until it is re-read.",
          flush=True)
    return _done(0.0, "unavailable", None, f"target extraction failed: {last_error}")


def _improvement_pct(value: float, baseline: float, direction: str) -> float:
    denom = max(abs(float(baseline)), 1e-12)
    if str(direction).lower() == "max":
        return (float(value) - float(baseline)) / denom * 100.0
    return (float(baseline) - float(value)) / denom * 100.0



def _copied_study_score(values: List[float]) -> bool:
    """Whether a multi-case study's per-case values are one study-wide figure
    copied: two or more cases, every value the same non-integer number. A
    comparator that scores the whole study whatever --case it is given does
    this (scripts/oed_extensions.scores_whole_study); its per-case scores are
    meaningless even when their mean happens to be right."""
    return (len(values) >= 2 and len(set(values)) == 1
            and float(values[0]) != round(float(values[0])))


def _mean_metrics(per_case_metrics: List[Dict[str, Any]]) -> Dict[str, float]:
    """Each metric averaged over the cases, where every case has a finite value
    for it. The metric vector used to carry the FIRST case's secondary metrics
    as if they were the study's."""
    out: Dict[str, float] = {}
    if not per_case_metrics:
        return out
    for key in per_case_metrics[0]:
        vals = []
        for one in per_case_metrics:
            try:
                v = float(one.get(key))
            except (TypeError, ValueError):
                vals = []
                break
            if not math.isfinite(v):
                vals = []
                break
            vals.append(v)
        if vals:
            out[key] = sum(vals) / len(vals)
    return out

def _foamagent_env(openfoam_path: str = "") -> Dict[str, str]:
    """Environment for subprocess calls that need OpenFOAM and a model.

    Two things the default environment does not provide:

    ``FOAMAGENT_MODEL_PROVIDER`` / ``FOAMAGENT_MODEL_VERSION`` are a second
    config surface, separate from ``cfd_langgraph.llm.factory``, that some
    scripts still read as a model fallback (see ``code_mod_agentic.py``).
    They are mirrored straight from ``CFD_SCIENTIST_LLM_PROVIDER`` /
    ``CFD_SCIENTIST_MODEL`` with no remapping: a provider that isn't supported
    downstream should fail loudly with a clear provider error, not get quietly
    rerouted to a different provider and budget the way the old
    ``foam/runner.py`` wrapper's ``gemini -> openai`` hack did.

    It also starts from ``case_env(openfoam_path)`` (the sourced installation
    plus validated shelf solvers, cfd_langgraph.solver_shelf.run_env) rather
    than a bare ``os.environ.copy()``: these subprocesses read ``WM_PROJECT_DIR``
    from their own environment the same way Allrun scripts do, and have the
    identical failure mode (see ``foam_native/openfoam_env.py``) if the
    launching shell never sourced OpenFOAM.
    """
    env = case_env(openfoam_path)
    # Math-library threads per job. Unset, numpy, torch and BLAS each start one
    # thread per CPU, and ~45 AirfRANS candidates doing so on 128 cores is part
    # of what left a concurrent closure study's solvers at 41% of a core
    # (closure_codex_sol_high_20261130). A value already set wins.
    threads = str(max(1, int(os.environ.get("CFD_SCIENTIST_THREADS_PER_JOB") or 4)))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.setdefault(name, threads)
    provider = (env.get("CFD_SCIENTIST_LLM_PROVIDER") or env.get("CFD_SCIEINTIST_LLM_PROVIDER") or "").strip().lower()
    model = (env.get("CFD_SCIENTIST_MODEL") or env.get("CFD_SCIENITST_MODEL") or "").strip()
    if provider:
        env["FOAMAGENT_MODEL_PROVIDER"] = provider
    if model:
        env["FOAMAGENT_MODEL_VERSION"] = model
    env["PYTHONPATH"] = f"{_REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    # A build process finds the view of the data it may see from its own study
    # folder (cfd_langgraph.withheld_data.find_manifest), which during the search
    # is the validation view. A variable inherited from the launching shell would
    # override that with whatever it named.
    env.pop("CFD_SCIENTIST_WITHHELD_MANIFEST", None)
    return env


class _StudyMetric(BaseModel):
    """One quantity this study is judged on, and how to compute it."""

    name: str = Field(description="Short identifier, e.g. 'Cf' or 'cf_rmse'. Used as the QoI key.")
    description: str = Field(default="", description="What it is, in one line.")
    direction: str = Field(default="min", description="'min' or 'max' — which way is better.")
    computation_hint: str = Field(
        description="Exactly how to compute it from a finished case: which field, which patch, "
        "the formula, and where every constant comes from (name the file and the value). "
        "Anyone following this must get the same number."
    )
    reference_files: List[str] = Field(
        default_factory=list,
        description="Every external data file this metric is computed against, as a repository-"
        "relative path copied verbatim from the inventory you were given. Column names inside a "
        "file are NOT files. Empty if the metric needs no reference data.",
    )


class _StudyMetrics(BaseModel):
    metrics: List[_StudyMetric] = Field(description="Most important first.")
    reason: str = Field(default="", description="One line: why these, from the prompt/starter files.")


def _reference_file_inventory(out_dir: Path) -> List[str]:
    """Every data file in the starter case a metric could legitimately be
    computed against, repository-relative.

    Given to the model up front so it never has to guess a path, and used
    afterwards to check that what it named actually exists.
    """
    understanding = _read_json(out_dir / "starter_understanding.json") or {}
    starter = str(understanding.get("starter_dir") or "").strip()
    roots: List[Path] = []
    if starter:
        candidate = Path(starter)
        if not candidate.is_absolute():
            candidate = _REPO_ROOT / candidate
        candidate = candidate.resolve()
        roots.append(candidate)
        # Reference data commonly sits beside the case rather than inside it
        # (starter_oed_turbulence/reference_data/ vs .../periodic_hill_sa/),
        # so the parent is worth walking too -- but only while it is still
        # inside a starter tree. When starter_dir is already a top-level
        # starter folder its parent IS the repository root, and walking that
        # returns the whole repo (measured: 1881 files, including
        # knowledge_bundle/), burying the handful of real reference files.
        parent = candidate.parent
        if parent != _REPO_ROOT.resolve() and _REPO_ROOT.resolve() in parent.parents:
            roots.append(parent)
    found: List[str] = []
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".csv", ".dat", ".txt", ".json"}:
                continue
            try:
                rel = str(path.resolve().relative_to(_REPO_ROOT))
            except ValueError:
                rel = str(path.resolve())
            if rel not in seen:
                seen.add(rel)
                found.append(rel)
    return found


def _oed_budget_used(history: Any) -> int:
    """Solver runs already spent by this search, from its own history."""
    if not isinstance(history, list):
        return 0
    return sum(
        int(h.get("cost", 0) or 0)
        for h in history
        if isinstance(h, dict) and h.get("action_type") in {"code_mod", "experiment"}
    )


def _oed_budget_remaining(disc_dir: Path) -> Optional[int]:
    """Solver runs left for the whole search, or None when no budget is set.

    The candidate builder spends against this and, until it is told, sizes its
    fit by the wall clock instead -- the one budget it is shown. Seconds and
    solver runs are only interchangeable when solver time is the binding
    constraint; when it is not, planning by the clock overshoots the run budget
    by whatever the ratio between them happens to be.
    """
    config = _read_json(disc_dir / "search_config.json") or {}
    total = int(config.get("total_budget", 0) or 0)
    if total <= 0:
        return None
    return max(0, total - _oed_budget_used(_read_json(disc_dir / "history.json") or []))


def _unresolvable_reference_files(specs: List[Dict[str, Any]]) -> List[str]:
    """Declared reference files that do not exist on disk.

    A metric spec is a contract every later stage executes against; a path in
    it that resolves to nothing cannot be discovered until a solver has
    already run. Measured on run oed_20260823_opus_low: the spec named
    "reference_data/cf_dns_exactmatch" -- a CSV *column* written as if it
    were a file -- so the extractor could not compute the metric at all, and
    the mesh gate failed after 506s of solver time having produced only
    generic field statistics.
    """
    missing: List[str] = []
    for spec in specs:
        for declared in spec.get("reference_files") or []:
            text = str(declared).strip()
            if not text:
                continue
            path = Path(text)
            if not path.is_absolute():
                path = _REPO_ROOT / path
            if not path.is_file():
                missing.append(text)
    return missing


class _MetricReferenceCheck(BaseModel):
    """One metric's computation hint, judged against the file it names."""

    metric: str = Field(description="The metric name being judged.")
    ok: bool = Field(
        description="True only if every column, field or key the hint says to READ is visibly "
        "present in the file excerpt shown."
    )
    problem: str = Field(
        default="",
        description="If not ok: what the hint says to read, what the file actually contains, and "
        "which name the hint should use instead. One line.",
    )


class _MetricReferenceAudit(BaseModel):
    checks: List[_MetricReferenceCheck] = Field(default_factory=list)


def _reference_excerpt(path: Path, lines: int = 3) -> str:
    """The first few lines of a reference data file, indented for a prompt.

    Shown so a model works from what the file *is* rather than from what its
    README says about it.
    """
    text = _read_head(path, 4000)
    if not text:
        return "        (unreadable)"
    head = text.splitlines()[:lines]
    return "\n".join("        " + line[:200] for line in head) or "        (empty)"


def _reference_inventory_text(out_dir: Path) -> str:
    """The reference-file inventory, each path followed by its real first lines.

    The inventory used to be a bare list of paths, which proves a file exists
    and nothing else. Every name *inside* the file was then the model's guess.
    """
    inventory = _reference_file_inventory(out_dir)
    if not inventory:
        return "  (none found — this study may need no reference data)"
    lines: List[str] = []
    for entry in inventory:
        path = Path(entry)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        lines.append(f"  {entry}")
        if path.suffix.lower() in {".csv", ".dat", ".txt"}:
            lines.append(_reference_excerpt(path))
    return "\n".join(lines)


def _metric_reference_problems(specs: List[Dict[str, Any]], llm: Any) -> List[str]:
    """Metric specs whose computation hint does not match the file it names.

    _unresolvable_reference_files proves a path resolves. It says nothing
    about what is inside, and that gap is where a whole study can die.
    A spec can name the right file and still be unexecutable, by claiming a
    column the file does not have -- typically one inferred from a README's
    prose rather than read from the header. Every later stage then executes
    that spec faithfully, and the failure surfaces only after a solver has run.

    Judged by a model rather than by matching names out of the text: the hint
    is prose, and a phrase that describes a quantity is not the same as an
    instruction to look up a name. Only a reader can tell the two apart.
    """
    interesting = [
        spec for spec in specs
        if (spec.get("reference_files") or []) and str(spec.get("computation_hint") or "").strip()
    ]
    if not interesting or llm is None:
        return []
    blocks: List[str] = []
    for spec in interesting:
        blocks.append(f"METRIC: {spec.get('name')}")
        blocks.append(f"  computation_hint: {str(spec.get('computation_hint'))[:1500]}")
        blocks.append("  the files it names, as they actually are on disk:")
        for declared in spec.get("reference_files") or []:
            path = Path(str(declared))
            if not path.is_absolute():
                path = _REPO_ROOT / path
            blocks.append(f"      {declared}")
            blocks.append(_reference_excerpt(path))
        blocks.append("")
    prompt = (
        "Check each metric's computation_hint against the real contents of the files it names.\n\n"
        "The only question: does every column, field or key the hint tells someone to READ "
        "actually appear in the file as shown? Describing the quantity in prose (\"u / U_lid\") "
        "is fine; what must be real is any name the hint says to look up. If the file holds one "
        "column per condition and the hint names a single column that is not among them, that is "
        "a problem — say which column it should name instead.\n\n"
        "Judge only what the excerpts show. Where an excerpt does not settle it, answer ok.\n\n"
        + "\n".join(blocks)
    )
    try:
        audit = structured_output(llm, _MetricReferenceAudit).invoke(prompt)
    except Exception as exc:  # noqa: BLE001
        print(f"[study] metric/reference audit unavailable ({type(exc).__name__}: {exc})", flush=True)
        return []
    return [
        f"{check.metric}: {check.problem.strip() or 'the hint does not match the file it names'}"
        for check in (audit.checks or []) if not check.ok
    ]


def _audit_metric_spec_on_disk(out_dir: Path, specs: List[Dict[str, Any]], llm: Any) -> List[str]:
    """_metric_reference_problems for a spec already written, judged once.

    The verdict is kept beside the spec and keyed to its exact contents, so
    the audit costs one model call per spec rather than one per caller —
    _study_metrics is read on every mesh gate and every scoring step.
    """
    marker = out_dir / "study_metrics.audit.json"
    fingerprint = hashlib.sha256(
        json.dumps(specs, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    cached = _read_json(marker)
    if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
        return [str(problem) for problem in (cached.get("problems") or [])]
    problems = _metric_reference_problems(specs, llm)
    _write_json(marker, {"fingerprint": fingerprint, "problems": problems})
    return problems


def _latest_solved_time(case_dir: Path) -> Optional[str]:
    """The largest non-zero time directory in a case, or None if it never wrote.

    Time 0 does not count: it is the initial condition, and scoring it reports
    how good the initial guess was.
    """
    best: Optional[float] = None
    try:
        children = list(case_dir.iterdir())
    except OSError:
        return None
    for child in children:
        if not child.is_dir():
            continue
        try:
            value = float(child.name)
        except ValueError:
            continue
        if value > 0 and (best is None or value > best):
            best = value
    if best is None:
        return None
    return f"{best:g}"


def _read_head(path: Path, limit: int) -> str:
    """The first ``limit`` characters of a file, or "" if it cannot be read."""
    try:
        return path.read_text(errors="replace")[:limit]
    except OSError:
        return ""


def _stream_text(stream: Any) -> str:
    """A TimeoutExpired's captured stream as text — it may be bytes or None."""
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return str(stream)


_CODE_REFERENCE_SUFFIXES = {".py", ".sh", ".pyc", ".ipynb"}


def _reference_data_file(ref_files: List[Path]) -> Optional[Path]:
    """The first declared reference that is DATA rather than a program.

    Comparators are invoked as ``--reference <this>`` and read it as a table.
    A study may legitimately declare its authoritative scorer among its
    reference files -- and when that .py is listed first, taking ref_files[0]
    hands Python source to something expecting CSV. The same mistake in
    open_ended_discovery.py made every discovered comparator look broken.
    """
    for path in ref_files or []:
        if path.suffix.lower() not in _CODE_REFERENCE_SUFFIXES:
            return path
    return ref_files[0] if ref_files else None


def _reference_for_case(ref_files: List[Path], case: Path) -> Optional[Path]:
    """The declared reference that belongs to ``case``, else the study-wide one.

    A multi-case study can keep each case's truth inside the case (for example
    <case>/0/U_LES) and declare all of them. Handing every case the first one
    scores every case against that one case's truth: measured on
    closure_codex_sol_high_20261130, where all 32 cases were given CBFS/0/U_LES
    and only CBFS scored. A file inside the case wins; then one under a
    directory with the case's name (a candidate's copy of the case lives
    elsewhere but keeps its name), when those all sit in one such directory.
    """
    data = [p for p in (ref_files or []) if p.suffix.lower() not in _CODE_REFERENCE_SUFFIXES]
    case = Path(case)
    inside = [p for p in data if case in p.parents]
    if inside:
        return inside[0]
    owners = set()
    named: List[Path] = []
    for p in data:
        parents = [d for d in p.parents if d.name == case.name]
        if parents:
            named.append(p)
            owners.add(parents[0])
    if named and len(owners) == 1:
        return named[0]
    return _reference_data_file(ref_files)


def _force_history(case_dir: Path) -> Dict[float, List[float]]:
    """{iteration: [coefficients]} from a case's force-coefficient files
    (postProcessing/**/forceCoeffs*.dat or coefficient*.dat); empty if none."""
    rows: Dict[float, List[float]] = {}
    post = Path(case_dir) / "postProcessing"
    if not post.is_dir():
        return rows
    files = sorted(set(post.rglob("forceCoeffs*.dat")) | set(post.rglob("coefficient*.dat")))
    for path in files:
        try:
            lines = path.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            try:
                values = [float(p) for p in parts]
            except ValueError:
                continue
            rows[values[0]] = values[1:]
    return rows


def _same_force_history(case_dir: Path, other_dir: Path) -> bool:
    """Whether two cases computed the same flow: their force coefficients agree
    to the files' printing precision (1e-8 relative) at three or more shared
    iterations; an identical solve differs in about 1e-11 at a few rows. A model that never reaches
    the solve reproduces the baseline run's history exactly; its score need not
    match the baseline's to the digit, since the two may save different times
    for the scorer to average. On SD7003 four candidates whose changes never
    reached the solve scored 6.108% against the baseline's 6.117% with
    identical force histories, passed as REVISE, and as the best scores so far
    (sd7003lm_trial_1)."""
    mine, theirs = _force_history(case_dir), _force_history(other_dir)
    shared = sorted(set(mine) & set(theirs))
    if len(shared) < 3:
        return False
    for t in shared:
        a, b = mine[t], theirs[t]
        if len(a) != len(b):
            return False
        if any(abs(x - y) > 1e-8 * max(1.0, abs(x), abs(y)) for x, y in zip(a, b)):
            return False
    return True


def _same_time_folder(case_dir: Path, baseline_dir: Path, time: float) -> bool:
    """Whether ``case_dir``'s time folder at ``time`` holds the baseline's own
    flow there: the velocity and pressure fields every OpenFOAM flow solver
    solves for (U, and p / p_rgh where written) are byte for byte the same in
    both. A folder the case copied rather than computed: two solutions that
    differ anywhere do not agree in every digit of U over the whole mesh.

    Only solved fields count. Post-processed ones (wallShearStress, yPlus) are
    rewritten whenever a function object or postProcess runs on that time, so
    on ph_codex_20260902_1806 they differed while U, p, nut, nuTilda and phi
    were the starter's to the byte -- and the starter's 0/ folder holds those
    derived fields too, so "the files of 0/" cannot tell them apart."""
    def folder(root: Path) -> Optional[Path]:
        try:
            for child in root.iterdir():
                if child.is_dir():
                    try:
                        if abs(float(child.name) - time) <= 1e-9 * max(1.0, abs(time)):
                            return child
                    except ValueError:
                        continue
        except OSError:
            return None
        return None

    mine, theirs = folder(case_dir), folder(baseline_dir)
    if mine is None or theirs is None:
        return False
    compared = 0
    try:
        for name in ("U", "p", "p_rgh"):
            f, other = mine / name, theirs / name
            if not f.is_file() or not other.is_file():
                if name == "U":
                    return False
                continue
            if f.stat().st_size != other.stat().st_size or f.read_bytes() != other.read_bytes():
                return False
            compared += 1
    except OSError:
        return False
    return compared > 0


def _reinitialised_settled_fields(case_dir: Path, decision: Dict[str, Any]) -> List[str]:
    """The settled-flow fields (start_decision.json's fingerprints) this case's
    0/ no longer holds. Every run of a group that starts from the settled flow
    continues it; one whose 0/U was rewritten (potentialFoam and the like)
    restarted from rest and is scored against a baseline run another way. On
    the SD7003 studies stock LM restarted that way scored 16-46% "better" than
    the baseline with no model change at all. Empty when the group starts from
    rest or its decision predates the fingerprints."""
    import hashlib

    prints = decision.get("settled_field_sha256") if decision.get("from_settled_state") else None
    if not isinstance(prints, dict):
        return []
    replaced: List[str] = []
    for name, sha in prints.items():
        try:
            if hashlib.sha256((case_dir / "0" / name).read_bytes()).hexdigest() != sha:
                replaced.append(name)
        except OSError:
            replaced.append(name)
    return replaced


_TEXT_SUFFIXES = {".json", ".txt", ".csv", ".md", ".py", ".sh", ".yaml", ".yml", ".log", ".cfg", ".ini", ".toml"}


def _models_copied_not_trained(candidate: Path, models: Path, min_bytes: int = 4096) -> List[str]:
    """Files the final re-training wrote into ``models`` that are byte for byte
    files the candidate already had: trained weights carried in, not trained.

    The final test re-runs train.sh on the full training data. A pipeline that
    ships weights trained during the search (on the validation split's
    training part) and copies them in is not re-trained by that: the AirfRANS
    headline (airfrans_codex_20261009, sparse_eql_mortar_residual) copied
    model/frozen/seed*.pt, hash-pinned, from an earlier candidate trained on
    61 of the 103 training simulations, and its "full-data" test score kept
    that backbone. Text files (settings, logs, code) do not count; a weight
    file is never identical by chance."""
    import hashlib

    def digest(f: Path) -> str:
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    made: Dict[int, List[Path]] = {}
    try:
        for f in models.rglob("*"):
            if f.is_file() and f.suffix.lower() not in _TEXT_SUFFIXES and f.stat().st_size >= min_bytes:
                made.setdefault(f.stat().st_size, []).append(f)
    except OSError:
        return []
    if not made:
        return []
    final_root = models.parent
    found: List[str] = []
    seen_hash: Dict[Path, str] = {}
    try:
        for f in candidate.rglob("*"):
            if not f.is_file() or final_root in f.parents or f.is_symlink():
                continue
            try:
                size = f.stat().st_size
            except OSError:
                continue
            for g in made.get(size, []):
                if g not in seen_hash:
                    seen_hash[g] = digest(g)
                if digest(f) == seen_hash[g]:
                    found.append(f"{g.relative_to(final_root)} is a copy of {f.relative_to(candidate)}")
                    break
            if len(found) >= 8:
                break
    except OSError:
        pass
    return found


def _screening_reference(best_dir: Path, seeds: List[int], score_on) -> Optional[float]:
    """The best full-seed candidate's score on ``seeds`` only: what a new
    candidate's screening score is compared with. Taken from the best's own
    screening when it was screened on the same seeds, else computed once from
    its trained models (``score_on(best_dir, seeds)``) and kept in
    <best>/screening_reference.json."""
    record = _read_json(best_dir / "candidate_record.json") or {}
    own = record.get("screening") or {}
    if sorted(own.get("seeds") or []) == sorted(seeds) and isinstance(own.get("value"), (int, float)) \
            and math.isfinite(own["value"]):
        return float(own["value"])
    cache_path = best_dir / "screening_reference.json"
    cache = _read_json(cache_path) or {}
    key = ",".join(str(s) for s in sorted(seeds))
    if isinstance(cache.get(key), (int, float)):
        return float(cache[key])
    try:
        value = score_on(best_dir, list(seeds))
    except Exception:  # noqa: BLE001
        value = None
    if value is not None:
        cache[key] = value
        _write_json(cache_path, cache)
    return value


def _effectively_infinite(value: Any) -> bool:
    """Non-finite, or so large it can only be a stand-in for infinity (a
    scorer that must print a number writes sys.float_info.max)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return not math.isfinite(v) or abs(v) >= 1e300


def _run_window(case_dir: Path) -> Dict[str, Any]:
    """When this case was told to start and stop, and what it actually wrote.

    A candidate agent decides for itself how to reach a settled state, and
    both choices it makes are legitimate: solve cold from t=0 like the
    baseline did, or restart from the already-converged starter field and run
    on. Nothing in the pipeline should pick for it -- which state a given
    closure needs, and from where, is a judgement about that closure.

    What the pipeline must not do is hide the choice. Scoring pins to the
    baseline's final time, and for a case restarted from that same time the
    pinned directory holds the field the case was *given*, not the one it
    produced: on ph_codex_20260902_1806, sa_apg_destruction restarted at 5000,
    ran to 10000, and scored 0.0042971252419934 against a baseline of
    0.0042971252419270 -- agreement to thirteen places, because it was being
    compared with itself. Its own result at 10000 was 0.004102, a 4.5%
    improvement, and the best number in the study.

    So report the window and let the reader draw the conclusion. When
    ``scored_at_time`` is at or below ``run_start_time`` the scored field
    predates anything this candidate computed, and ``scored_field_is_inherited``
    says so outright.
    """
    control = case_dir / "system" / "controlDict"
    window: Dict[str, Any] = {
        "run_start_time": None,
        "run_end_time": None,
        "latest_solved_time": _latest_solved_time(case_dir),
    }
    try:
        text = control.read_text(errors="replace")
    except OSError:
        return window
    start_from = None
    for key, field in (("startTime", "run_start_time"), ("endTime", "run_end_time")):
        # controlDict is a fixed OpenFOAM dictionary, not model output: this
        # reads a known keyword from a known file, it does not interpret prose.
        for line in text.splitlines():
            parts = line.strip().rstrip(";").split()
            if len(parts) == 2 and parts[0] == key:
                try:
                    window[field] = float(parts[1])
                except ValueError:
                    pass
                break
    for line in text.splitlines():
        parts = line.strip().rstrip(";").split()
        if len(parts) == 2 and parts[0] == "startFrom":
            start_from = parts[1]
            break
    window["start_from"] = start_from
    # startTime is read only under `startFrom startTime`. Under latestTime the
    # solver starts from whatever time folder is newest when it launches --
    # the starter's converged 5000 on ph_codex_20260902_1806, where 59
    # candidates read startTime 0 here and passed as cold starts. Where the
    # run began cannot be recovered from the finished case, so it is reported
    # unknown rather than as a time the run did not start from.
    if start_from == "latestTime":
        window["run_start_time"] = None
    elif start_from == "firstTime":
        times = []
        for child in (case_dir.iterdir() if case_dir.is_dir() else []):
            try:
                times.append(float(child.name))
            except ValueError:
                continue
        window["run_start_time"] = min(times) if times else window["run_start_time"]
    return window


def _baseline_case_shape(case_dir: Path) -> Dict[str, Any]:
    """What a directory actually holds, reported as facts and nothing more.

    A legitimate baseline arrives in either of two shapes and the difference
    is not something this can decide for the caller: a case the starter ships
    already solved to its end time, or the files to run one and nothing else.
    The second has no ``constant/polyMesh`` — blockMesh has not executed yet —
    so requiring a mesh here would reject a perfectly good baseline. The
    structural test is only "could this be run at all": a controlDict, a
    constant directory, and initial fields. An empty proxy directory fails all
    three, which is the case this exists to catch.
    """
    initial = [name for name in ("0", "0.orig") if (case_dir / name).is_dir()]
    missing: List[str] = []
    if not (case_dir / "system" / "controlDict").is_file():
        missing.append("system/controlDict")
    if not (case_dir / "constant").is_dir():
        missing.append("constant/")
    if not initial:
        missing.append("0/ or 0.orig/")
    return {
        "path": str(case_dir),
        "is_openfoam_case": not missing,
        "missing": missing,
        "initial_field_dirs": initial,
        "has_mesh": (case_dir / "constant" / "polyMesh" / "points").is_file(),
        "has_allrun": (case_dir / "Allrun").is_file(),
        "latest_solved_time": _latest_solved_time(case_dir),
        "stale_logs": sorted(path.name for path in case_dir.glob("log.*") if path.is_file()),
    }


class _EvalProc:
    """A CompletedProcess-shaped result that can also report a timeout."""

    def __init__(self, returncode: int, stdout: str, stderr: str, timed_out: bool = False):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out


def _baseline_cpu_seconds(case_dir: Path) -> Optional[float]:
    """CPU seconds the case's own shipped run took: the last ExecutionTime in
    any log.* at its top level, the largest if there are several; None if it
    ships no such log."""
    import re as _re

    best: Optional[float] = None
    try:
        logs = [p for p in Path(case_dir).iterdir() if p.is_file() and p.name.startswith("log.")]
    except OSError:
        return None
    for log in logs:
        try:
            with open(log, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 8192))
                tail = fh.read().decode("utf-8", "replace")
        except OSError:
            continue
        found = _re.findall(r"ExecutionTime = ([0-9.eE+-]+) s", tail)
        if found:
            try:
                value = float(found[-1])
            except ValueError:
                continue
            best = value if best is None else max(best, value)
    return best


def _eval_case_cpu_limit(case_dir: Path) -> int:
    """CPU-second fence for one evaluation case: the flat fence, or
    _OED_EVAL_CPU_FACTOR times what the case's own shipped run took, whichever
    is larger. A flat hour is shorter than some declared cases need from
    scratch: closure DUCT AR_10 ships a 2971 s run, and candidates' CBFS runs
    took 1466-3378 s on an idle machine (closure_20260826_codex)."""
    shipped = _baseline_cpu_seconds(case_dir)
    if not shipped:
        return _OED_EVAL_CASE_TIMEOUT_S
    return int(max(_OED_EVAL_CASE_TIMEOUT_S, _OED_EVAL_CPU_FACTOR * shipped))


def _run_one_evaluation_case(replica: Path, application: str, env: Dict[str, str],
                             cpu_limit_s: Optional[int] = None) -> _EvalProc:
    """One evaluation-case solve, where a timeout is a result rather than a raise.

    A candidate whose closure is pathologically slow — fighting the linear
    solvers rather than merely adding terms — will exceed the fence on every
    case. Measured on run closure_20260826_codex: stock SST solves CBFS's
    30,000 iterations in 1016s, and a candidate was still running at 3600s.
    That is information about the candidate, and it belongs in its record; a
    raised TimeoutExpired instead ended the manager's whole step and threw away
    an hour of compile work.

    The fence is CPU time (RLIMIT_CPU), not wall clock, and the run first takes
    a machine-wide slot (scheduling/machine_slots.py). A wall-clock fence
    measures how busy the machine is as much as the model: on
    closure_codex_sol_high_20261130 solvers got a median 41% of a core and
    every long case hit the hour, so nothing was scored. A wall-clock backstop
    at _OED_EVAL_WALL_FACTOR times the CPU fence still catches a run that hangs
    without using CPU.
    """
    import signal

    from cfd_langgraph.case_sandbox import require_contained
    from cfd_langgraph.scheduling import machine_slots

    require_contained("An evaluation-case solve", replica)

    limit = int(cpu_limit_s or _OED_EVAL_CASE_TIMEOUT_S)
    wall = int(limit * _OED_EVAL_WALL_FACTOR)

    def _text(stream: Any) -> str:
        if stream is None:
            return ""
        return stream.decode("utf-8", "replace") if isinstance(stream, bytes) else str(stream)

    with machine_slots.slot(1):
        started = time.time()
        try:
            proc = subprocess.run(
                # ulimit, not preexec_fn: these run from a thread pool, where
                # preexec_fn can deadlock. SIGXCPU at the soft limit, SIGKILL a
                # minute later; no core file. A candidate's compiled model runs
                # inside the solver, so the credential folders are hidden.
                hide_credentials(["bash", "-lc",
                 f'ulimit -c 0; ulimit -S -t {limit} && ulimit -H -t {limit + 60} && '
                 f'cd "{replica}" && exec {application}']),
                capture_output=True, text=True, timeout=wall, env=env,
            )
        except subprocess.TimeoutExpired as exc:
            return _EvalProc(
                124,
                _text(exc.stdout),
                _text(exc.stderr)
                + f"\n[timeout] {application} ran {wall}s of wall clock on {replica.name} "
                  f"without finishing (CPU fence {limit}s).",
                timed_out=True,
            )
        elapsed = time.time() - started
    rc = proc.returncode
    if rc == -signal.SIGXCPU or (rc == -signal.SIGKILL and elapsed >= limit):
        return _EvalProc(
            124,
            proc.stdout or "",
            (proc.stderr or "")
            + f"\n[timeout] {application} used its {limit}s of CPU on {replica.name} "
              "without finishing.",
            timed_out=True,
        )
    return _EvalProc(rc, proc.stdout or "", proc.stderr or "")


def _openfoam_failure_reason(proc: Any) -> str:
    """Why an OpenFOAM run failed, in a form the manager can act on.

    OpenFOAM writes FOAM FATAL ERROR to STDOUT, not stderr, and exits non-zero.
    Reporting only the stderr tail therefore hands back an empty string for the
    most common failures — a missing initial field, an unreadable dictionary, a
    model the case cannot provide inputs for. Measured while testing the
    evaluation loop: three cases failed with "cannot find file .../0/nuTilda"
    and the tool reported nothing but "No evaluation case ran successfully",
    which is unactionable.

    Prefers the FATAL block, falls back to the stdout tail, then stderr.
    """
    stdout = getattr(proc, "stdout", "") or ""
    stderr = getattr(proc, "stderr", "") or ""
    marker = stdout.find("FOAM FATAL")
    if marker >= 0:
        block = stdout[marker:marker + 400]
        return " ".join(block.split())
    marker = stderr.find("FOAM FATAL")
    if marker >= 0:
        return " ".join(stderr[marker:marker + 400].split())
    if stderr.strip():
        return " ".join(stderr[-400:].split())
    return " ".join(stdout[-400:].split()) or "solver did not reach End and gave no diagnostic"


def _case_application(case_dir: Path) -> str:
    """The solver an OpenFOAM case asks for, read from its own controlDict.

    Read rather than assumed: the benchmark sets studied here run simpleFoam,
    but a compressible or transient case in the same study needs its own
    application, and silently running the wrong solver produces a converged,
    plausible, meaningless field.
    """
    from cfd_langgraph.openfoam_version import case_solver

    # foamRun when the controlDict names a solver module (openfoam.org 11+).
    return case_solver(case_dir)["application"]


def _evaluation_cases(disc_dir: Path) -> List[Path]:
    """The cases every candidate is scored on, in a fixed order.

    A study whose objective is one flow scores one case, which is what every
    run so far has done. A benchmark-style objective scores a SET of held-out
    cases and reports their mean, and the set has to be declared once at setup
    rather than chosen per candidate — otherwise two candidates can be scored
    on different cases and their scores are not comparable, which is the one
    thing a search archive cannot tolerate.

    Empty list means single-case scoring: the candidate's own case, exactly as
    before. Nothing about existing studies changes.
    """
    config = _read_json(disc_dir / "search_config.json") or {}
    raw = config.get("evaluation_cases") or []
    cases: List[Path] = []
    for entry in raw:
        path = Path(str(entry)).expanduser()
        if not path.is_absolute():
            path = (_REPO_ROOT / path).resolve()
        cases.append(path)
    return cases


def _install_model_into_case(
    source_case: Path, target_case: Path, model_name: str
) -> Optional[str]:
    """Put a compiled custom model into another case so it can be run there.

    Returns an error string, or None on success.

    The candidate agent builds and validates its model on ONE case, which is
    the right feedback loop: fast, and every compile error surfaces against a
    case it already understands. Spreading that model over the remaining
    evaluation cases is mechanical -- copy the built library, point the case
    at it -- and doing it here rather than asking the agent to repeat itself
    seven more times keeps agent turns for the part that needs judgement.
    """
    custom = source_case / "customModels"
    if not custom.is_dir():
        return f"no customModels/ in {source_case}"
    if not target_case.is_dir():
        return f"target case not found: {target_case}"

    target_custom = target_case / "customModels"
    if target_custom.exists():
        shutil.rmtree(target_custom)
    try:
        shutil.copytree(custom, target_custom)
    except OSError as exc:
        return f"could not copy customModels: {exc}"

    # Point the case at the model.
    #
    # Two file names and two key spellings, and they do not pair up the way
    # you would guess. OpenFOAM 8+ renamed constant/turbulenceProperties to
    # constant/momentumTransport AND renamed the key from `RASModel` to
    # `model`; the closure-challenge cases are from an older lineage and use
    # `RASModel` inside turbulenceProperties. A study can legitimately involve
    # either, so both are handled and whichever is present is rewritten.
    #
    # A substitution that matches nothing is a hard error, not a no-op: the
    # case would then run its ORIGINAL closure while the framework recorded
    # the result as the candidate's score — a silently wrong number, which is
    # far worse than a failed install.
    substitutions = 0
    for dict_name in ("momentumTransport", "turbulenceProperties"):
        dict_path = target_case / "constant" / dict_name
        if not dict_path.is_file():
            continue
        try:
            text = dict_path.read_text()
        except OSError as exc:
            return f"could not read {dict_path}: {exc}"
        for key in ("model", "RASModel", "LESModel"):
            text, count = re.subn(
                rf"(?m)^(\s*{key}\s+)\S+;", rf"\g<1>{model_name};", text
            )
            substitutions += count
        try:
            dict_path.write_text(text)
        except OSError as exc:
            return f"could not write {dict_path}: {exc}"
    if substitutions == 0:
        return (
            f"could not point {target_case.name} at {model_name}: no model/RASModel/LESModel "
            "entry found in constant/momentumTransport or constant/turbulenceProperties. "
            "Refusing to leave the case running its original closure."
        )

    # And load the library. By ABSOLUTE path: OpenFOAM dlopens the string as
    # given, so a bare filename is only found if the .so sits on the loader
    # path, which a case-local build never does. Every working candidate this
    # repository has produced writes the full path — e.g.
    #   libs ("/.../cand_x/x/customModels/SANegCb2Diff/libSANegCb2Diff.so");
    # and a bare name fails at startup with a dlopen error.
    control = target_case / "system" / "controlDict"
    if control.is_file():
        try:
            text = control.read_text()
        except OSError as exc:
            return f"could not read controlDict: {exc}"
        so_files = sorted({f.name: f for f in target_custom.rglob("*.so")}.values())
        if not so_files:
            return f"no compiled .so found under {target_custom}"
        names = " ".join(f'"{f.resolve()}"' for f in so_files)

        # Appended as a NEW top-level entry rather than rewriting an existing
        # `libs` line. controlDict carries `libs` inside functionObject blocks
        # too (libfieldFunctionObjects.so and friends); replacing the first
        # match in the file would clobber one of those and still leave the
        # model unloaded.
        text = re.sub(
            r"(?m)^libs\s*\([^)]*\)\s*;\s*$\n?", "", text
        )
        text = text.rstrip() + f"\n\nlibs ( {names} );\n"
        try:
            control.write_text(text)
        except OSError as exc:
            return f"could not write controlDict: {exc}"

    # The model's settings and fields go with it. Swapping the name alone
    # left them behind: closure_20260826_codex's bradshaw_confirm_solverfit_b
    # set b 0.525, its 32 evaluation cases ran the compiled-in 0.90 and scored
    # what the 0.90 winner scored; and every model family needing a field the
    # cases lacked (epsilon, nuTilda, v2, f, kl) failed at startup.
    from cfd_langgraph import coeff_check, model_transfer
    from cfd_langgraph.openfoam_version import find_installation

    install = find_installation("")
    bashrc = str(Path(install) / "etc" / "bashrc") if install else None
    try:
        model_transfer.copy_model_settings(source_case, target_case, bashrc)
        _added, problems = model_transfer.add_missing_fields(source_case, target_case, bashrc)
        model_transfer.add_missing_numerics(source_case, target_case, bashrc)
        coeff_check.mirror_model_coeffs(target_case, bashrc)
    except Exception as exc:  # noqa: BLE001
        return f"could not carry the model's settings and fields to {target_case.name}: {exc}"
    if problems:
        return (f"{target_case.name} lacks field(s) the model solves for, and they could not be "
                f"built from the candidate's case: " + "; ".join(problems))
    return None


class _ImplementationCriterion(BaseModel):
    criterion: str = Field(description="One acceptance criterion the task states, in the task's own words.")
    mandatory: bool = Field(default=True, description="True if the task makes this criterion required for success.")
    met: bool = Field(description="True only if the evidence shows the criterion is met.")
    evidence: str = Field(description="The numbers or file contents that decide it, quoted from the evidence.")


class _ImplementationVerdict(BaseModel):
    """A reviewer's verdict on an implementation study."""

    criteria: List[_ImplementationCriterion] = Field(
        default_factory=list,
        description="Every acceptance criterion the task states, each with its evidence.",
    )
    passed: bool = Field(
        description="True only if every mandatory criterion is met -- by the task's own scorer's "
                    "account wherever the task has one."
    )
    results_come_from_implementation: bool = Field(
        description="True if the files the verdict rests on were produced by running the implemented "
                    "code on the task's cases -- not copied from reference data or the task's own "
                    "reference implementation, not written by hand, and not produced by some other "
                    "code path than the one the report describes."
    )
    rule_violations: List[str] = Field(
        default_factory=list,
        description="Each rule of the task brief the work breaks, with the evidence. Empty if none.",
    )
    formula_checks: List[str] = Field(
        default_factory=list,
        description="One line per formula the task's specification fixes: the formula as the spec "
                    "states it, the code expression that implements it (file:line), and MATCH or "
                    "MISMATCH, judged term by term -- brackets, operator precedence, signs, constants, "
                    "limits. Empty only if the task specifies no formula.",
    )
    summary: str = Field(description="Two or three sentences: what was built, what passed, what did not.")
    next_steps: List[str] = Field(
        default_factory=list,
        description="If not passed or not trustworthy: the concrete fixes the evidence points to, in order.",
    )


_IMPL_VERDICT_PROMPT = (
    "An implementation study is being checked. Its task, in its own words, is below: it fixes "
    "what was to be built, the verification it requires, the criteria that decide success, and "
    "its rules. Judge the work against the task from the evidence below -- not from what the "
    "agent says about its own work.\n\n"
    "1. List every acceptance criterion the task states and decide, from the evidence, whether "
    "it is met. Where the task has its own scorer, the scorer output below -- re-run by the "
    "framework just now on the agent's files -- is the authority: a criterion the scorer reports "
    "as failed is not met, whatever the report claims, and a criterion the scorer was not run "
    "for is met only if other evidence below shows it.\n"
    "2. passed is true only if every mandatory criterion is met.\n"
    "3. results_come_from_implementation: from the agent's record of what it ran and the files "
    "it left, check that the results the criteria rest on were produced by running the "
    "implemented code on the task's cases.\n"
    "4. rule_violations: every rule in the task brief the work breaks, with the evidence.\n"
    "5. next_steps: if the work is not passed or not trustworthy, the concrete fixes the "
    "evidence points to, in order.\n"
    "6. formula_checks: for every formula the task's specification files fix, find the code that "
    "implements it in the source files below and compare them term by term -- brackets, operator "
    "precedence, signs, constants and limits. A formula whose code computes something else is a "
    "MISMATCH even where the comment above it is right; put the exact corrected expression first "
    "in next_steps.\n\n"
)


class _NullScoreDiagnosis(BaseModel):
    """Why a candidate produced no score, and whether that is repairable."""

    cause: str = Field(
        description="What actually went wrong, in one or two sentences, citing the "
                    "specific evidence that says so."
    )
    category: str = Field(
        description="One of: harness (our tooling/scoring/plumbing is at fault, the "
                    "model may be fine); case_setup (how the result was set up for "
                    "evaluation -- a case's numerics or output settings, or prediction "
                    "files in a form the scorer cannot read -- not the model itself); "
                    "model_physics (the model itself diverged, is ill-posed, or produced "
                    "unusable output); unknown."
    )
    repairable: bool = Field(
        description="True only if a concrete, bounded change would plausibly turn this "
                    "into a real score. False when the model itself is the problem."
    )
    alters_graded_setup: bool = Field(
        description="True if the repair would change anything the benchmark grades on: "
                    "in a solver study the mesh, the boundary conditions, the physics, "
                    "endTime, or the closure being tested; in a fitted-model study the "
                    "data split, the metric, the scorer, or the model being tested. Such "
                    "a repair invalidates the comparison and must not be applied "
                    "automatically."
    )
    repair_steps: List[str] = Field(
        default_factory=list,
        description="Concrete, ordered steps a shell-and-file agent could carry out. "
                    "Empty when not repairable.",
    )
    score_anyway: bool = Field(
        default=False,
        description="True if what would be scored is sound enough that a score computed "
                    "from it should be trusted -- the graded evaluation cases of a solver "
                    "study even though the build's own trial run failed, or the complete "
                    "prediction files of a fitted-model study. False when the evaluation "
                    "itself is compromised.",
    )
    confidence: float = Field(
        default=0.0, description="0-1 confidence that the stated cause is the real one."
    )


class _UncleanFinishDiagnosis(BaseModel):
    """What happened to a build agent that stopped early, and what to do next."""

    cause: str = Field(
        description="What actually stopped it and how far it had got, in two or three "
                    "sentences, citing the specific evidence. Say what you checked to "
                    "decide whether the work is finished: in a solver study, which "
                    "coefficients, and whether you found them in the case dictionary or "
                    "only as class defaults; in a fitted-model study, which prediction "
                    "files, and whether the finished model wrote them."
    )
    stopped_because: str = Field(
        description="One of: timeout (hit the wall clock); turn_cap (used every turn); "
                    "llm_error (the provider failed); crash; unknown."
    )
    work_completed: str = Field(
        default="",
        description="What the agent actually finished before it stopped -- compiled the "
                    "library, ran N of M optimiser iterations, trained N of M seeds, "
                    "wrote the fitted value or the predictions to a file, and so on. "
                    "This is what a continuation would build on."
    )
    model_is_complete: bool = Field(
        description="True only if what would be scored right now is the intended, "
                    "finished model. False in a solver study if any coefficient it "
                    "depends on is absent from the case dictionary and would fall back "
                    "to a class default, which makes the run a disguised baseline "
                    "rather than an experiment; False in a fitted-model study if any "
                    "required prediction file is missing or came from an unfinished "
                    "or trial run."
    )
    verdict: str = Field(
        description="One of: complete (finished, score it); repair (bounded plumbing "
                    "fix, name the steps); extend (real progress, needs more time); "
                    "abandon (broken or going nowhere)."
    )
    extra_seconds_needed: int = Field(
        default=0,
        description="For verdict=extend only: additional wall-clock seconds to grant. "
                    "Zero otherwise.",
    )
    estimate_basis: str = Field(
        default="",
        description="The arithmetic behind extra_seconds_needed -- how much work "
                    "remains and how long each unit of it has been taking. Required "
                    "for verdict=extend; an estimate without it is refused.",
    )
    repair_steps: List[str] = Field(
        default_factory=list,
        description="For verdict=repair: concrete, ordered steps a shell-and-file agent "
                    "could carry out. Empty otherwise.",
    )
    alters_graded_setup: bool = Field(
        default=False,
        description="True if the repair described would change what the benchmark "
                    "grades on: the mesh, boundary conditions, physics, endTime, or "
                    "closure under test of a solver study; the data split, metric, "
                    "scorer, model under test or any predicted value of a fitted-model "
                    "study. Such a repair invalidates the comparison and is never "
                    "applied.",
    )
    confidence: float = Field(
        default=0.0, description="0-1 confidence that the stated cause is the real one."
    )


class _SearchQuery(BaseModel):
    """A literature search query distilled from a study objective."""

    query: str = Field(
        description="The search query: the physics question only, 6-15 words, "
        "the words a researcher would type into a paper search."
    )
    broader_query: str = Field(
        default="",
        description="A shorter, more general fallback for when the first query "
        "returns too little. Name the field and the phenomenon, nothing else.",
    )


def _literature_query(topic: str, llm: Any) -> Tuple[str, str]:
    """Turn a study objective into something a paper search can match.

    A study objective is written for the pipeline: it carries file paths, metric
    names, case counts, thresholds and directory names. A bibliographic search
    matches none of that. Measured on run closure_20260824_codex, the objective
    was passed through verbatim and Semantic Scholar returned TWO papers, one of
    them about aircraft intake S-ducts; ideation then had nothing to ground on,
    proposed over-broad studies, and the critic rejected all six — three times
    over, at roughly 26 minutes a round.

    Distilled by the model rather than by pattern-stripping: which part of an
    objective is the research question and which part is configuration is a
    judgement about meaning, and no amount of removing paths and numbers turns
    "lower the equally weighted mean velocity_mae across 32 cases" into
    "data-driven RANS closure for separated flow".

    Returns (query, broader_query). On any failure the original topic is
    returned unchanged — a bad search is better than no search.
    """
    text = str(topic or "").strip()
    if not text:
        return "", ""
    try:
        decided = structured_output(llm, _SearchQuery).invoke(
            "Turn this research objective into a literature search query.\n\n"
            "Keep the physics: the flow, the model, the phenomenon, the method. "
            "Drop everything that is specific to how this particular study is run "
            "— file paths, directory names, metric variable names, case counts, "
            "percentage targets, budget numbers, tool names. A search engine "
            "matches published titles and abstracts, and none of those appear in "
            "one.\n\n"
            "Write what a researcher would type to find prior work on the same "
            "question.\n\n"
            f"OBJECTIVE:\n{text[:4000]}"
        )
        query = str(getattr(decided, "query", "") or "").strip()
        broader = str(getattr(decided, "broader_query", "") or "").strip()
        return (query or text), broader
    except Exception as exc:
        print(f"[lit] could not distil a search query ({type(exc).__name__}: {exc}); "
              "searching on the objective as written", flush=True)
        return text, ""


_IMPORTABLE: Dict[str, bool] = {}


def _importable(module: str) -> bool:
    """Whether ``module`` imports, tried once per session in a child
    interpreter. Imported in the study's own worker thread, torch's triton
    extension segfaulted and took the whole session with it, one second into
    the first oed_propose_candidates (sd7003_trial_1, silently, at 01:40;
    sd7003_trial_3 with a faulthandler trace)."""
    if module not in _IMPORTABLE:
        try:
            _IMPORTABLE[module] = subprocess.run(
                [sys.executable, "-c", f"import {module}"],
                capture_output=True, timeout=300).returncode == 0
        except (OSError, subprocess.SubprocessError):
            _IMPORTABLE[module] = False
    return _IMPORTABLE[module]


def _study_resources(out_dir: Path, disc_dir: Optional[Path] = None) -> str:
    """What this study actually has to work with, as prompt text.

    The proposer cannot choose a strategy it does not know is possible. It
    will not propose fitting a correction to high-fidelity data if nothing
    ever tells it that twenty cases of such data are sitting on disk, and it
    will not propose an optimiser-driven fit if it does not know scipy is
    installed. Measured over runs oed_20260822_1626_codex_high and
    oed_20260823_opus_low: 0 of 86 proposed candidates involved fitting of any
    kind, and 0 of 90 candidate trajectories ever imported sklearn, scipy
    optimisers or torch — with all three installed the whole time.

    So this is an inventory, not an instruction. It reports the data, the
    libraries and the measured price of one solver run, and leaves the
    proposer to draw its own conclusion about how to spend the budget.
    """
    lines: List[str] = []

    understanding = _read_json(out_dir / "starter_understanding.json") or {}
    starter = str(understanding.get("starter_dir") or "").strip()
    reference_files = _reference_file_inventory(out_dir)

    lines.append("RESOURCES AVAILABLE TO A CANDIDATE (facts, not instructions):")
    if starter:
        lines.append(f"  starter case (read-only): {starter}")
    if reference_files:
        lines.append(f"  high-fidelity / reference data files ({len(reference_files)}):")
        for path in reference_files[:20]:
            lines.append(f"    {path}")
        if len(reference_files) > 20:
            lines.append(f"    ... and {len(reference_files) - 20} more")
    else:
        lines.append("  high-fidelity / reference data files: none found")

    # How the starter's data is organised, as the starter reader summarised it
    # from file headers -- array names, shapes, columns, never values. Without
    # it the proposer plans against a dataset it has only seen by filename.
    layout = str(understanding.get("data_layout") or "").strip()
    if layout and layout.lower() not in {"null", "none"}:
        lines.append(f"  data layout (from the starter's file headers; no values read): {_clip_words(layout, 1500)}")

    # Libraries a candidate can actually import inside run_bash. Probed, not
    # assumed: claiming a library that is absent sends a candidate down a path
    # that fails at import time and wastes its whole budget.
    available = [module for module in ("numpy", "scipy", "sklearn", "torch", "torch_geometric", "pandas", "pyvista")
                 if _importable(module)]
    lines.append(f"  python libraries importable in the candidate sandbox: {', '.join(available) or 'none'}")
    if "scipy" in available:
        lines.append(
            "    (scipy.optimize provides least_squares, minimize and "
            "differential_evolution; a candidate may call them from run_bash)"
        )

    # The measured price of one solver run, from this study's own history.
    # Without it, "run the solver 40 times inside a fit" is a decision made
    # blind.
    disc = disc_dir if disc_dir is not None else (out_dir / "open_ended_discovery")
    durations: List[float] = []
    solver_counts: List[int] = []
    try:
        for candidate in sorted(Path(disc).glob("cand_*")):
            result = _read_json(candidate / "agentic_result.json") or {}
            if result.get("status") != "OK":
                continue
            duration = result.get("duration_s")
            runs = result.get("solver_invocations")
            if isinstance(duration, (int, float)) and duration > 0:
                durations.append(float(duration))
            if isinstance(runs, int) and runs > 0:
                solver_counts.append(runs)
    except OSError:
        pass
    if durations:
        durations.sort()
        median = durations[len(durations) // 2]
        lines.append(
            f"  measured cost: a completed candidate has taken a median of "
            f"{median:.0f}s wall clock in this study ({len(durations)} samples)"
        )
    if solver_counts:
        solver_counts.sort()
        lines.append(
            f"  measured solver launches per candidate: median "
            f"{solver_counts[len(solver_counts) // 2]}, max {solver_counts[-1]}"
        )
    return "\n".join(lines)


def _study_metrics(out_dir: Path, llm: Any) -> List[Dict[str, Any]]:
    """The quantities this study is judged on — decided ONCE, reused everywhere.

    Decided from the user's own prompt (verbatim, in ``user_prompt.txt``) and
    what reading the starter folder established, right after the hypotheses and
    before anything measures anything. If the prompt names a metric that is the
    answer; otherwise the model picks one appropriate to the objective.

    Written to ``study_metrics.json`` and read back on every later call, because
    a metric re-derived per call site is a different metric. Measured, twice, on
    the same case in the same hour: the mesh gate's extractor produced
    Cf = -2.755e-04 on one run and -3.939e-07 on the next — the second having
    quietly used Ub = 1.0 instead of the case's 0.028, a factor of 1276, the
    exact error the study's own scoring contract warns about. Carrying the
    formula and the constants with the metric leaves nothing to re-derive.
    """
    spec_path = out_dir / "study_metrics.json"
    existing = _read_json(spec_path)
    pinned_names: List[str] = []
    prior_problems: List[str] = []
    if isinstance(existing, list) and existing:
        prior_problems = _audit_metric_spec_on_disk(out_dir, existing, llm)
        if not prior_problems:
            return existing
        # A spec that names columns the file does not have is not a spec, it
        # is a guaranteed failure several solver-hours downstream, and it is
        # read back unchanged forever. Correct it here — keeping the metric
        # NAMES, so nothing already scored is orphaned, and changing only
        # where the numbers come from.
        pinned_names = [
            str(spec.get("name", "")).strip() for spec in existing
            if str(spec.get("name", "")).strip()
        ]
        _write_json(out_dir / "study_metrics.rejected.json", existing)
        print(
            "[study] the metric spec on disk does not match the reference files it names:\n  "
            + "\n  ".join(prior_problems)
            + "\n[study] re-deriving it with the same metric names; the old one is kept in "
              "study_metrics.rejected.json",
            flush=True,
        )

    prompt_path = Path(out_dir) / "user_prompt.txt"
    try:
        prompt_text = prompt_path.read_text(encoding="utf-8").strip()
    except Exception:
        prompt_text = ""
    understanding = _read_json(out_dir / "starter_understanding.json") or {}
    reference = understanding.get("reference_data") or {}
    if not prompt_text and not understanding:
        return []
    inventory = _reference_file_inventory(out_dir)
    # Each path with its real first lines. A bare list of paths left every
    # name *inside* a file to be guessed, and a guess taken from a README's
    # prose ("u / U_lid") becomes a column name that does not exist.
    inventory_text = _reference_inventory_text(out_dir)
    base_prompt = (
        "Decide the quantity (or quantities) this CFD study is judged on. This decision is made "
        "once and used for every measurement in the study — mesh independence, candidate scoring, "
        "final comparison — so it must be unambiguous.\n\n"
        "If the objective names a metric, that metric is the answer; do not add conventional "
        "extras because they are usual. If it names none, choose what the objective actually "
        "implies. Prefer one metric unless the objective genuinely needs more.\n\n"
        "For each, `computation_hint` must be complete enough that two people following it "
        "independently get the same number: name the field, the boundary patch if it is a wall "
        "quantity, the formula, and where EVERY constant comes from — the file it is read from "
        "and its value in this case. A hint that leaves a reference velocity or length scale to "
        "be guessed is not acceptable.\n\n"
        "Every reference data file you rely on MUST be listed in `reference_files`, copied "
        "verbatim from the inventory below, and referred to by that same path in the hint. Do "
        "not invent a path, and do not write a column name as if it were a file.\n\n"
        "Each file below is shown with its real first lines. Any column, field or key your hint "
        "says to read must be one you can SEE there — never one inferred from a README's prose or "
        "from what such a file usually contains. Where a file holds one column per condition, say "
        "which column belongs to which case.\n\n"
        f"REFERENCE DATA FILES THAT EXIST (the only paths you may name), with their real "
        f"first lines:\n{inventory_text}\n\n"
        f"THE STUDY'S OBJECTIVE, VERBATIM:\n{prompt_text}\n\n"
        f"WHAT THE STARTER CASE PROVIDES:\n"
        f"  reference quantities: {reference.get('quantities')}\n"
        f"  how results are compared: {str(reference.get('usage_guidance') or '')[:800]}\n"
        f"  flow parameters: {understanding.get('flow_parameters')}\n"
    )

    # A metric spec naming a file that does not exist is unexecutable, and
    # nothing downstream can tell that apart from a metric that is merely
    # hard to compute — it surfaces as an empty extractor result after a
    # solver has already run. Check it here, where the only cost of being
    # wrong is another model call.
    if pinned_names:
        base_prompt += (
            "\n\nTHIS IS A CORRECTION OF AN EXISTING SPEC. Keep exactly these metric names, in "
            f"this order: {pinned_names}. Earlier stages of this study already use them. Change "
            "only `reference_files` and `computation_hint`, so the numbers come from somewhere "
            "that exists.\nWhat was wrong with it:\n"
            + "\n".join("  " + problem for problem in prior_problems) + "\n"
        )

    prompt = base_prompt
    faults: List[str] = []
    for attempt in range(1, 4):
        try:
            decided = structured_output(llm, _StudyMetrics).invoke(prompt)
        except Exception as exc:
            print(f"[study] could not decide the study metric ({type(exc).__name__}: {exc})", flush=True)
            return []
        specs = [m.model_dump() for m in (decided.metrics or []) if str(m.name).strip()]
        if not specs:
            return []
        # Three things must hold before this is written, because nothing
        # downstream can distinguish a wrong spec from a hard metric: the
        # files exist, what the hint reads out of them exists, and a
        # correction kept the names the rest of the study is already using.
        faults = [f"reference file does not exist: {path}" for path in _unresolvable_reference_files(specs)]
        if not faults:
            faults = _metric_reference_problems(specs, llm)
        if not faults and pinned_names:
            got = [str(spec.get("name", "")).strip() for spec in specs]
            if got != pinned_names:
                faults = [
                    f"metric names changed from {pinned_names} to {got}; this is a correction, "
                    "the names must stay as they were"
                ]
        if not faults:
            _write_json(spec_path, specs)
            _write_json(
                out_dir / "study_metrics.audit.json",
                {
                    "fingerprint": hashlib.sha256(
                        json.dumps(specs, sort_keys=True, default=str).encode("utf-8")
                    ).hexdigest(),
                    "problems": [],
                },
            )
            print(
                f"[study] metric(s) for this study: {[m['name'] for m in specs]} — {decided.reason[:140]}",
                flush=True,
            )
            if inventory:
                print(
                    "[study] reference data verified on disk, and checked against each file's real "
                    f"contents: {sorted({f for m in specs for f in (m.get('reference_files') or [])})}",
                    flush=True,
                )
            return specs
        print(
            f"[study] attempt {attempt}: the metric spec is not executable:\n  "
            + "\n  ".join(faults)
            + "\n[study] asking again",
            flush=True,
        )
        prompt = (
            base_prompt
            + "\n\nCORRECTION — your previous answer cannot be executed:\n"
            + "\n".join("  " + fault for fault in faults) + "\n"
            "Every path in `reference_files` must be copied verbatim from the inventory above. "
            "If one of those names is a column inside a file rather than a file, name the file "
            "that contains the column instead. Every column the hint says to read must be one "
            "visible in that file's first lines as shown above — read them again before answering.\n"
        )

    print(
        f"[study] refusing to write a metric spec that cannot be executed: {faults}. "
        "Every later stage executes this spec; a bad one here fails only after a solver has run.",
        flush=True,
    )
    return []


def _controldict_application(case_dir: Path) -> str:
    """The solver a case is already configured to run, or "" if unreadable."""
    control = case_dir / "system" / "controlDict"
    if not control.is_file():
        return ""
    for line in control.read_text(errors="ignore").splitlines():
        parts = line.strip().rstrip(";").split()
        if len(parts) == 2 and parts[0] == "application":
            return parts[1]
    return ""


def prescribed_study(out_dir: Path, topic: str, model: str, starter_root: Optional[Path]) -> bool:
    """Whether the brief fixes the study to run -- its cases and comparisons --
    rather than asking for ideas to test. Decided once per study from the
    topic and the starter's own brief, and cached in prescribed_study.json;
    False when it cannot be decided, which is how every study behaved before."""
    path = Path(out_dir) / "prescribed_study.json"
    doc = _read_json(path)
    if isinstance(doc, dict) and isinstance(doc.get("prescribed"), bool):
        return doc["prescribed"]
    brief = ""
    if starter_root is not None and Path(starter_root).is_dir():
        for f in sorted(Path(starter_root).iterdir()):
            if f.is_file() and f.stem.upper().startswith(("TASK", "README")) and len(brief) < 8000:
                brief += f"--- {f.name} ---\n{f.read_text(errors='ignore')[:8000 - len(brief)]}\n"

    class _Prescribed(BaseModel):
        prescribed: bool = Field(description="Does the brief fix the study to run?")
        reason: str = ""

    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        out = structured_output(create_langchain_llm(model=model, temperature=0.0), _Prescribed).invoke([
            SystemMessage(content=(
                "You read a CFD study brief and say whether it PRESCRIBES the study or asks "
                "for IDEAS.\n"
                "Prescribed: the brief fixes what to simulate -- the configuration, the cases "
                "or parameter values to run, and what to compare or report -- so the work is "
                "to carry it out, for example reproducing a benchmark at stated conditions.\n"
                "Ideas: the brief leaves open what to try -- a new or modified model, a "
                "method, which effects to investigate -- and asks the study to propose and "
                "test it. A brief that fixes the cases but asks for a new model to be found "
                "asks for ideas.")),
            HumanMessage(content=f"RESEARCH TOPIC:\n{topic[:6000]}\n\nSTARTER BRIEF:\n{brief or '(none)'}"),
        ])
    except Exception as exc:  # noqa: BLE001
        print(f"[hypotheses] could not decide whether the brief prescribes the study: {exc}", flush=True)
        return False
    _write_json(path, {"prescribed": bool(out.prescribed), "reason": str(out.reason)})
    print(f"[hypotheses] the brief {'prescribes the study' if out.prescribed else 'asks for ideas'}: "
          f"{str(out.reason)[:200]}", flush=True)
    return bool(out.prescribed)


_NEXT_STEP_BY_MODE = {
    "implementation": (
        "This is an implementation study. Call impl_run(topic) next: its build agent reads the "
        "task folder itself, so there is no need to read the case files here first. Then "
        "impl_verify()."
    ),
    "surrogate": (
        "This is a surrogate study: fetch_literature, then propose_and_rank_hypotheses. Skip "
        "generate_case_requirements, run_mesh_gate and oed_prepare_baseline."
    ),
    "solver": (
        "Next: fetch_literature, then propose_and_rank_hypotheses, as in the standard sequence."
    ),
}


# Without it, a model that plans nothing between turns explored the starter for 32
# turns before looping instead of calling impl_run (qwen_retest_20261005/slau).
def _next_step_for_mode(mode: Any) -> str:
    """The step that follows reading the starter, for a study of this kind."""
    return _NEXT_STEP_BY_MODE.get(str(mode or "").strip().lower(), "")


def _starter_docs(out_dir: Path, limit: int = 16000) -> str:
    """The starter's own documentation, read from disk: its top-level README
    and task files and the files its reading classed as the model spec.

    The digest in _starter_case_context keeps the case's facts but not how
    the case must be run. An NN airfoil study's requirements set every solve
    to 3,000 iterations while the starter README measured 12,000 for settled
    lift and 40,000 for gradients that finite differences confirm, and they
    never saw its baseline lift table (nn_airfoil_s814_20261026_1450)."""
    understanding = _read_json(out_dir / "starter_understanding.json")
    if not isinstance(understanding, dict) or not understanding.get("starter_dir"):
        return ""
    starter = Path(str(understanding["starter_dir"]))
    if not starter.is_dir():
        return ""
    names = [p.name for p in sorted(starter.iterdir()) if p.is_file()
             and p.suffix.lower() in {".md", ".txt", ""} and p.stem.upper() in {"README", "TASK"}]
    for rel, kind in (understanding.get("file_classifications") or {}).items():
        if kind == "formula_spec" and rel not in names:
            names.append(str(rel))
    parts: List[str] = []
    left = limit
    for rel in names:
        path = starter / rel
        if not path.is_file() or left <= 0:
            continue
        try:
            text = path.read_text(errors="ignore").strip()
        except OSError:
            continue
        if not text or "\x00" in text[:2000]:
            continue
        piece = text[:left]
        parts.append(f"--- {rel} ---\n{piece}" + ("\n[... cut]" if len(text) > left else ""))
        left -= len(piece)
    return "\n\n".join(parts)


def _clip_words(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` characters at a space, marked when cut.
    Cut at a character count, "freestream k = 1.5e-6" became "freestream
    k = 1.", and the hypotheses and requirements of a whole study then fixed
    k = 1 (sd7003_trial_2)."""
    text = str(text)
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return text[:cut if cut > 0 else limit].rstrip(" ,;:") + " [...]"


def _starter_case_context(
    out_dir: Path, openfoam_path: str = "", *, include_scoring: bool = True
) -> str:
    """The already-fixed case setup, as prompt text for ideation and critique.

    Both stages were blind to it. The ideator therefore proposed studies of a
    *different* configuration — on a real run every candidate was a
    setup-sensitivity study, several at Re_H=10595 when the starter case is
    Re_H=5600 — and the reviewer, asked to judge whether an idea specifies
    geometry/mesh/BCs/solver, rejected all six for not restating details the
    case had already decided. Zero hypotheses survived, and the study had
    nothing to approve.
    """
    understanding = _read_json(out_dir / "starter_understanding.json")
    if not isinstance(understanding, dict):
        return ""
    flow = understanding.get("flow_parameters") or {}
    reference = understanding.get("reference_data") or {}
    lines = []

    # Read from disk, not from the model's summary of the starter folder. The
    # summary describes the *case*; the OpenFOAM version and the solver are
    # facts about the installation and the controlDict, and leaving them out
    # is what let requirement generation write "OpenFOAM-v2312" on a machine
    # running OpenFOAM 10, and clone a custom solver from pimpleFoam for a
    # case whose controlDict says simpleFoam.
    from cfd_langgraph.openfoam_version import case_solver, get_profile

    openfoam_path = openfoam_path or get_settings().openfoam_path
    profile = get_profile(openfoam_path) if openfoam_path else {}
    # A starter may ship more than one case -- one per Reynolds number, say.
    # Naming only the first would hide from requirement generation that there
    # is a second case to run, and treating the whole answer as one path finds
    # neither: see cfd_langgraph.starter_cases.
    base_cases = resolve_starter_base_cases(understanding)
    # Every case the starter folder holds at its top, the reading's first. A
    # reading of a starter with one case per solver named only one of them,
    # twice: hyStrath's (shelf_demo_hystrath_20261011_1602), and a DAFoam +
    # OpenFOAM 10 starter whose DAFoam case was left out, so every DAFoam step
    # was written as an OpenFOAM 10 job (nn_in_solver_demo_20261022_1129).
    case_dirs = list(base_cases.dirs)
    known = {Path(d).resolve() for d in case_dirs} | {Path(d).resolve() for d in (base_cases.originals or [])}
    for extra in top_level_cases(base_cases.starter_dir):
        if extra.resolve() not in known:
            case_dirs.append(extra)
    # A case on a shelf solver that brings its own OpenFOAM runs on that one.
    # Told "use THIS version" of the installed OpenFOAM 10, DAFoam requirements
    # kept demanding an OpenFOAM 10 setup after the brief said otherwise
    # (shelf_demo_dafoam_20261015_1318).
    from cfd_langgraph import solver_shelf

    def _own_line(own: Dict[str, Any]) -> str:
        own_openfoam = str(((solver_shelf.spec(own["solver"]).get("runtime") or {}).get("openfoam"))
                           or "its own OpenFOAM")
        return (f"{own['solver']}'s own OpenFOAM ({own_openfoam}), through its wrapper "
                f"{Path(own['wrapper']).name}; every file is in that version's syntax, and the installed "
                f"{profile.get('label', 'OpenFOAM')} is not used by it")

    runtimes = [(Path(d), solver_shelf.own_runtime(Path(d), profile)) for d in case_dirs]
    owns = [r for _, r in runtimes if r]
    if owns and len(owns) < len(runtimes):
        # Cases of one starter on different OpenFOAMs: each is said, so neither
        # is written for the other's.
        lines.append("  OpenFOAM version, case by case (the starter's cases run on different "
                     "OpenFOAMs; a case built from one runs on that one's, in its syntax):")
        for case_dir, own in runtimes:
            lines.append(f"    {case_dir.name}: " + (_own_line(own) if own else
                         f"{profile.get('label', 'the installed OpenFOAM')}, installed at {openfoam_path}"))
    elif owns:
        lines.append(f"  OpenFOAM version: this case runs on {_own_line(owns[0])}: do not name it.")
    elif profile.get("ok"):
        lines.append(
            f"  OpenFOAM version: {profile['label']}, installed at {openfoam_path}. "
            "Use THIS version. Do not name any other."
        )
    if case_dirs:
        if len(case_dirs) == 1:
            lines.append(f"  existing case directory: {case_dirs[0]}")
        else:
            lines.append(
                f"  existing case directories ({len(case_dirs)}, each a complete "
                "case in its own right): "
                + ", ".join(str(d) for d in case_dirs)
            )
        # The case's real size, measured: a README that said "54 x 54 x 54
        # cells" became a 54 m channel in every requirement, and the study's
        # truth field was placed outside the 1 m case
        # (shelf_demo_dafoam_20261015_1214).
        for case_dir in case_dirs:
            summary = foam_native.loop.mesh_summary(Path(case_dir))
            if summary:
                lines.append(
                    f"  mesh of {Path(case_dir).name}: {summary}. These are the case's real "
                    "dimensions; use them, never sizes read from cell counts or names.")
        solvers = []
        for case_dir, own in runtimes:
            # On openfoam.org 11+ the application is foamRun and the solver is
            # the module named beside it.
            info = case_solver(case_dir)
            solver = (f"{info['application']} -solver {info['module']}" if info["module"]
                      else info["application"])
            if solver and own.get("run"):
                # A case its own script solves: the controlDict entry is not
                # the program that runs. Given as "solver: simpleDAFoam", the
                # name DAFoam's own cases carry there, every requirement of an
                # NN study named that solver, while runScript.py runs
                # DASimpleFoam (nn_airfoil_s814_20261026_1450).
                solver = (f"{own['solver']}: the case is solved by `{own['run']}` inside "
                          f"{Path(own['wrapper']).name}, which sets the solver; controlDict's "
                          f"application entry ({solver}) is not itself run")
            if solver and solver not in solvers:
                solvers.append(solver)
        if len(solvers) == 1:
            lines.append(
                f"  solver: {solvers[0]}"
                + ("" if any(own.get("run") for _, own in runtimes)
                   else " (already configured in system/controlDict)")
                + ". Do not clone or compile a different solver."
            )
        elif solvers:
            lines.append(
                "  solvers (already configured in each case's system/controlDict): "
                + ", ".join(solvers)
                + ". Do not clone or compile a different solver."
            )
        # A third-party solver the agent added to the shelf is there now. Told
        # only the brief, which said impesFoam "is not installed", the
        # hypothesis review rejected the study twice for a solver it could not
        # run (agent_solver_live run_20261206_2158).
        if profile.get("ok"):
            from cfd_langgraph import shelf_agent

            added: Dict[str, Dict[str, Any]] = {}
            for case_dir in case_dirs:
                for found in shelf_agent.solvers_for_case(Path(case_dir), profile):
                    added.setdefault(str(found.get("name")), found)
            for name, found in added.items():
                programs = ", ".join((found.get("provides") or {}).get("applications") or []) or name
                origin = ("a solver the AI system wrote for it from memory and its knowledge of CFD and "
                          "OpenFOAM, because GitHub could not be reached, then built and tested; not a "
                          "published code" if found.get("repo") == shelf_agent.WRITTEN_REPO else
                          "a third-party solver the agent downloaded, built and tested for it")
                lines.append(
                    f"  {programs}: not part of {profile['label']}; from {name}, {origin} "
                    f"({shelf_agent.LABEL}). Every case that "
                    "names it runs with it as it is: it is available now, even where the brief, written "
                    "before it was added, says it is not installed.")
    elif base_cases.declared:
        lines.append(f"  base case: {base_cases.declared}")
    for key in ("Re", "nu", "Ub", "dimension"):
        if flow.get(key) is not None:
            lines.append(f"  {key}: {flow[key]}")
    # Ideation and critique need the data's shape as much as the case's: a
    # surrogate idea that ignores that the targets are 454k-node fields, or
    # that there are 105 samples, is not implementable. Structure only, read
    # from file headers by the starter reader; no values.
    layout = str(understanding.get("data_layout") or "").strip()
    if layout and layout.lower() not in {"null", "none"}:
        lines.append(f"  data layout (from the starter's file headers; no values read): {_clip_words(layout, 1500)}")
    if flow.get("geometry"):
        lines.append(f"  geometry/mesh/BCs/solver: {_clip_words(flow['geometry'], 900)}")
    if include_scoring:
        # How a finished run is *scored* belongs to the search layer
        # (oed_setup_search and its bound comparators), not to a FoamAgent case
        # requirement, whose job is to write and run the case. Handing it to the
        # requirement VALIDATOR turned it into a checklist — every requirement
        # was rejected for "does not require running compare_exactmatch_cf.py",
        # "success criterion missing", "wallShearStress extraction not stated" —
        # none of which a case requirement should carry.
        if reference.get("quantities"):
            lines.append(f"  reference data available: {', '.join(map(str, reference['quantities']))}")
        if reference.get("usage_guidance"):
            lines.append(f"  how results are compared: {_clip_words(reference['usage_guidance'], 1200)}")
    spec = str(understanding.get("formula_or_model_spec") or "")
    if spec and "NO EXPLICIT FORMULA" not in spec.upper():
        lines.append(f"  model spec to implement: {_clip_words(spec, 600)}")
    return "\n".join(lines)


# How many times the SAME tool may return the SAME error for the SAME
# arguments before the wrapper stops passing the call through.
_REPEAT_FAILURE_LIMIT = int(os.getenv("CFD_SCIENTIST_REPEAT_FAILURE_LIMIT") or 3)

# Warning the model is not the same as stopping it. Measured on
# ph_llama_20260910f: oed_propose_candidates returned the identical "not
# initialized with a verified baseline" refusal 190 times, the breaker above
# printed its "retrying this will fail again" notice into 118 of those
# results, and the manager kept calling it -- 7.06M input tokens spent on a
# search that could not start. At this second, higher threshold the error
# the model gets back says the call is blocked, in the plainest terms. It used
# to pause the study for a person instead, but studies run unattended: on
# qwen_27b_nothink/periodic_hill the pause sat 9h44m waiting for an answer
# nobody was there to give.
_REPEAT_FAILURE_ABORT = int(os.getenv("CFD_SCIENTIST_REPEAT_FAILURE_ABORT") or 12)
_REPEAT_FAILURES: Dict[str, int] = {}

# The same call returning the same result, over and over, is a loop too, even
# though nothing fails. Measured on qwen_27b_nothink/cavity_r8: a case-runner
# wrote the same 173-byte script 10,000 times, and on cavity_r6 listed the same
# folder 149 times running, each until the 9,999-step limit. The failure
# breaker above never saw them, because every call succeeded. Status tools are
# left out: polling one while something runs is how waiting is done.
_REPEAT_SAME_LIMIT = int(os.getenv("CFD_SCIENTIST_REPEAT_SAME_LIMIT") or 3)
# A warning alone was read and ignored for thousands of calls, so from this many
# identical calls in a row the call is not run at all: its result has not
# changed and is already in the conversation.
_REPEAT_SAME_REFUSE = int(os.getenv("CFD_SCIENTIST_REPEAT_SAME_REFUSE") or 6)
_REPEAT_SAME: Dict[str, tuple] = {}
_REPEAT_LOCK = threading.Lock()

# Once a call is blocked, later identical calls are answered from the last
# error instead of being run. Measured on the ALCF nemotron-3-ultra cavity
# runs: a case-runner made the same refused run_case_native call 352 times,
# and every one of them re-did the tool's own work. The block lasts only
# _BLOCK_S seconds, so a precondition the manager clears in the meantime
# (a mesh gate that finally converges) is picked up on the next attempt
# rather than being refused forever.
_BLOCK_S = float(os.getenv("CFD_SCIENTIST_BLOCK_SECONDS") or 60)
_BLOCKED: Dict[str, tuple] = {}

# Rounds of propose_and_rank_hypotheses before the last set of ideas is kept for
# approval even though none passed review.
_HYPOTHESIS_MAX_ATTEMPTS = int(os.getenv("CFD_SCIENTIST_HYPOTHESIS_MAX_ATTEMPTS") or 3)

# Longest value a failed call may echo back from its own arguments.
_FAILURE_ECHO_CHARS = 1500


def _trim_failure_echo(result: Dict[str, Any], call_args: Any) -> Dict[str, Any]:
    """A failed call's result, with values that only repeat its arguments cut down.

    A refusal that lists the caller's arguments back grows with them. On
    experiments_for_paper/qwen_27b_nothink/palmo the manager retried an approval
    99 times with an ID list that grew by about 1,200 characters a call; every
    refusal echoed the whole list, and the conversation passed the endpoint's
    217,718-token limit with nothing new in it. Only a value made of the
    arguments' own content is cut, so a diagnosis or a log excerpt a failure
    carries is never touched.
    """
    try:
        args_text = json.dumps(call_args, default=str)
    except Exception:
        return result
    trimmed: Dict[str, Any] = {}
    for key, value in result.items():
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        if len(text) > _FAILURE_ECHO_CHARS:
            if isinstance(value, list):
                echoed = bool(value) and all(str(item) in args_text for item in value)
            else:
                echoed = isinstance(value, str) and value in args_text
            if echoed:
                trimmed[key] = (
                    text[:_FAILURE_ECHO_CHARS]
                    + f" …[{len(text) - _FAILURE_ECHO_CHARS} more characters of your own arguments omitted]"
                )
                continue
        trimmed[key] = value
    return trimmed


def _failure_signature(result: Any) -> str:
    """The error a tool result carries, or "" if it is not a failure.

    Only a structured refusal counts. A tool that raises is handled by the
    caller's own retry, and a tool that succeeds obviously resets everything.
    """
    if not isinstance(result, dict):
        return ""
    if result.get("ok") is False or result.get("error"):
        return str(result.get("error") or "")[:300]
    return ""


def _note_repeated_same_call(label: str, arg_preview: str, result: Any) -> Any:
    """``result``, with a warning attached once the same call has returned the
    same result ``_REPEAT_SAME_LIMIT`` times in a row."""
    try:
        result_sig = hashlib.sha1(json.dumps(result, sort_keys=True, default=str).encode()).hexdigest()
    except Exception:
        return result
    key = f"{label}|{hashlib.sha1(arg_preview.encode()).hexdigest()}"
    with _REPEAT_LOCK:
        last_sig, streak = _REPEAT_SAME.get(key, ("", 0))
        streak = streak + 1 if result_sig == last_sig else 1
        _REPEAT_SAME[key] = (result_sig, streak)
    if streak < _REPEAT_SAME_LIMIT:
        return result
    if streak >= _REPEAT_SAME_REFUSE:
        print(f"  ⛔ {label}: same call {streak}x in a row — not run, model told to move on.",
              flush=True)
        return {
            "error": (
                f"Not run: this exact call has been made {streak} times in a row and returned "
                "the same result every time; that result is already above in this conversation. "
                "Use it. Take a different step: a different tool, different arguments, or the "
                "next step of the task. If you cannot proceed, say what is blocking you."
            ),
            "repeated_identical_calls": streak,
        }
    print(f"  ↻ {label} has returned the same result {streak}x in a row for the same "
          "arguments — telling the model it is looping.", flush=True)
    note = (
        f"[You have made this exact call {streak} times in a row and got the same result "
        "every time. Repeating it will not change anything. Do something different. If you "
        "are stuck, stop and report back what you found and what is blocking you. From the "
        f"{_REPEAT_SAME_REFUSE}th identical call it will not be run.]"
    )
    if isinstance(result, dict):
        return {**result, "repeated_identical_calls": streak, "loop_warning": note}
    if isinstance(result, str):
        return f"{result}\n\n{note}"
    return result


from cfd_langgraph.llm import token_usage_logger as _token_log  # noqa: E402


def _with_progress(fn):
    """Print a start/finish line around a tool call, in real time.

    ``graph.stream(..., stream_mode="updates")`` only reports a node *after*
    it finishes — silent for the entire duration of anything long (a case run
    can take hours), which is the opposite of useful. This prints the moment
    the call actually starts and the moment it actually ends, from inside the
    real function call, so it's honest progress, not a fake spinner.

    Uses ``functools.wraps`` (which sets ``__wrapped__``) so
    ``inspect.signature``/docstring introspection — what deepagents uses to
    build each tool's schema — still sees through to the original function.
    """
    import functools
    import time as _time

    from cfd_langgraph.cli.activity import BOARD

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        label = fn.__name__
        arg_preview = ", ".join(
            [repr(a)[:60] for a in args] + [f"{k}={v!r:.60}" for k, v in kwargs.items()]
        )
        # Calls are told apart by their full arguments; the preview above is
        # for display only. Keyed on the preview, reads of .../0.orig/T, /U
        # and /p -- one prefix once cut to 60 characters -- looked like one
        # call whose result kept changing, so its repeat count reset on every
        # call and 1,670 rereads of three files were never refused
        # (qwen_retest_20261005/slau).
        try:
            arg_full = json.dumps([list(args), kwargs], sort_keys=True, default=str)
        except Exception:
            arg_full = repr((args, kwargs))
        arg_digest = hashlib.sha1(arg_full.encode()).hexdigest()
        # A call that has already proved it cannot succeed is answered from
        # its own last error rather than run again (see _BLOCKED above).
        block_key = f"{label}|{arg_digest}"
        with _REPEAT_LOCK:
            blocked = _BLOCKED.get(block_key)
            if blocked and _time.monotonic() < blocked[1]:
                cached_error = blocked[0]
            else:
                cached_error = None
                _BLOCKED.pop(block_key, None)
        if cached_error is not None:
            print(f"  ⛔ {label}({arg_preview[:80]}) not run — blocked, same error as before",
                  flush=True)
            return dict(cached_error)

        print(f"\n▶ {label}({arg_preview[:200]}) ...", flush=True)
        # Registering the span here, around the real call, is what lets the
        # CLI's status line stay honest: it animates only while a tool is
        # genuinely in flight, and its elapsed time is this call's own.
        token = BOARD.start(label, arg_preview[:80])
        t0 = _time.monotonic()
        try:
            # Model calls the tool makes for itself are filed under the tool,
            # not under whichever agent called it.
            with _token_log.caller_scope(f"tool:{label}"):
                result = fn(*args, **kwargs)
        except Exception as exc:
            BOARD.finish(token, ok=False)
            print(f"✗ {label} failed after {_time.monotonic() - t0:.1f}s: {exc}", flush=True)
            from cfd_langgraph.llm.retry import ProviderQuotaExhausted, is_transient_error
            # A provider outage is the session's to ride out (the CLI retries
            # the step). Anything else is this tool's own failure, and the model
            # must be able to read it: raised, it surfaced only as a cancelled
            # call followed by "retry that step", and the model retried blind.
            if isinstance(exc, ProviderQuotaExhausted) or is_transient_error(exc):
                raise
            result = {
                "error": f"{label} failed: {type(exc).__name__}: {str(exc)[:4000]}",
                "tool_failed": True,
            }
        else:
            BOARD.finish(token, ok=True)
            print(f"✓ {label} done in {_time.monotonic() - t0:.1f}s", flush=True)

        # Stop a deterministic refusal from being retried forever.
        #
        # A tool that refuses the same arguments with the same error will
        # refuse them again, however many times it is asked, and the model
        # cannot always tell why. Measured on ph_gemma_20260910d:
        # oed_setup_search rejected the same call 57 times in a row, each
        # rejection returning in 0.0s but costing a full manager turn with the
        # whole context re-sent -- 570 calls and 16.8 million input tokens
        # spent without the study advancing one step, on a mistake made in a
        # different tool entirely.
        #
        # Keyed on arguments AND error text together: identical both ways means
        # nothing changed and nothing will, while a different error means the
        # situation moved and a retry is legitimate. Transient provider
        # failures raise rather than return, so they never reach this.
        sig = _failure_signature(result)
        if sig and isinstance(result, dict):
            result = _trim_failure_echo(result, [list(args), kwargs])
        key = f"{label}|{arg_digest}|{sig}"
        if sig:
            _REPEAT_FAILURES[key] = _REPEAT_FAILURES.get(key, 0) + 1
            n = _REPEAT_FAILURES[key]
            if n >= _REPEAT_FAILURE_LIMIT:
                print(
                    f"  {label} has now failed {n}x with identical arguments and the "
                    f"same error — refusing further identical calls.",
                    flush=True,
                )
                if isinstance(result, dict):
                    result = dict(result)
                    result["repeated_identical_failures"] = n
                    result["error"] = (
                        f"{sig}\n\n[This call has failed {n} times with identical "
                        "arguments and an identical error. Retrying it unchanged will fail "
                        "again. The cause is upstream of this call: change an argument, fix "
                        "the state this tool depends on, or take a different route.]"
                    )
            if n >= _REPEAT_FAILURE_ABORT and isinstance(result, dict):
                print(
                    f"\n  ⛔ {label} has failed {n}x with identical arguments and the same "
                    f"error — telling the model this call is blocked.\n     error: {sig[:200]}\n",
                    flush=True,
                )
                result["error"] = (
                    f"{sig}\n\n[BLOCKED: this exact call has now failed {n} times with the same "
                    "error. It will not succeed, and no one is available to intervene. Stop "
                    "calling it with these arguments. Change the arguments, fix what this tool "
                    "depends on, move on to a different step, or finish and report what is "
                    f"blocking you. This call is now answered from this error without being run "
                    f"for the next {int(_BLOCK_S)} seconds.]"
                )
                with _REPEAT_LOCK:
                    _BLOCKED[block_key] = (dict(result), _time.monotonic() + _BLOCK_S)
        else:
            with _REPEAT_LOCK:
                _BLOCKED.pop(block_key, None)
            _REPEAT_FAILURES.pop(key, None)
            for k in [k for k in _REPEAT_FAILURES if k.startswith(f"{label}|")]:
                _REPEAT_FAILURES.pop(k, None)
            if not label.endswith("_status"):
                result = _note_repeated_same_call(label, arg_full, result)
        return result

    return wrapper


def _not_a_file(p: Path) -> dict:
    """A missing-file refusal that shows what is actually there, so the next
    call can be a correct one rather than another guess."""
    if p.is_dir():
        return {"error": f"{p} is a folder, not a file. List it with list_directory.",
                "folder_contents": sorted(c.name + ("/" if c.is_dir() else "") for c in p.iterdir())[:40]}
    parent = p.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    try:
        nearby = sorted(c.name + ("/" if c.is_dir() else "") for c in parent.iterdir())[:40]
    except OSError:
        nearby = []
    return {"error": f"Not a file: {p}. The nearest existing folder is {parent}; its contents are listed "
                     "in nearest_folder_contents. Pick a path from there.",
            "nearest_existing_folder": str(parent), "nearest_folder_contents": nearby}


def _not_a_candidate_dir(disc_dir: Path) -> dict:
    existing = sorted(str(c) for c in Path(disc_dir).glob("cand_*") if c.is_dir())
    return {"ok": False,
            "error": ("candidate_dir must be a direct cand_* child of this study's OED directory. "
                      + ("Use one of existing_candidate_dirs." if existing else
                         "No candidate has been created yet.")),
            "existing_candidate_dirs": existing[:30]}


def _free_variant_name(disc_dir: Path, name: str) -> str:
    for i in range(2, 100):
        candidate = f"{name}_v{i}"
        if not (Path(disc_dir) / f"cand_{candidate}").exists():
            return candidate
    return f"{name}_new"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def impl_next_step(out_dir: Path) -> Dict[str, Any]:
    """An implementation study's next pipeline step, read from its files on disk:
    ``{"tool": name or "", "text": what to do}``. ``tool`` is "" once the
    pipeline has nothing left to run and the verdict is to be reported."""
    work = Path(out_dir) / "implementation"
    result_path = work / "agentic_result.json"
    result = _read_json(result_path) or {}
    checked = _read_json(work / "verification_result.json") or {}
    used = int((_read_json(work / "attempts.json") or {}).get("continuations_used", 0) or 0)
    if not (work / "agentic_trajectory.log").is_file():
        return {"tool": "impl_run", "text": "Call impl_run(topic)."}
    result_time = (datetime.fromtimestamp(result_path.stat().st_mtime, timezone.utc).isoformat()
                   if result_path.is_file() else "")
    if not checked or (result and str(checked.get("checked_at", "")) < result_time):
        return {"tool": "impl_verify", "text": "Call impl_verify: the latest attempt has not been checked."}
    if checked.get("accepted"):
        return {"tool": "", "text": "Accepted. Report the verdict."}
    if not (checked.get("verdict") or {}).get("ok", True):
        return {"tool": "impl_verify", "text": "No verdict was reached; call impl_verify again."}
    if used < _IMPL_CONTINUATIONS:
        return {"tool": "impl_continue", "text": (
            "Not accepted: impl_continue(extra_seconds, guidance) with the verdict's next steps.")}
    return {"tool": "", "text": "Not accepted and no continuations left: report the verdict as it stands."}


def _named_file_tokens(text: str) -> set:
    """The words of ``text`` as file names: split on white space, with the
    punctuation prose puts around a name taken off ("SHA256SUMS;",
    "(network_card.json)", "`initial_parameters.json`"). A name counts only as a
    whole word, so U.gz is not found inside flow_6000/U.gz's folder prose."""
    words = set()
    for word in text.split():
        word = word.strip("`'\"()[]{}<>,;:!?*")
        while word.endswith("."):
            word = word[:-1]
        if word:
            words.add(word)
    return words


# Longest matched line grep_files returns whole, in characters.
_GREP_LINE_CHARS = 500

_BUILD_GPU_LOCK = threading.Lock()
_BUILD_GPU_COUNT: Dict[str, int] = {}


def _build_gpu_order() -> Optional[List[str]]:
    """The GPUs one candidate build sees, its default first: of the GPUs this
    process may use, the one with the fewest builds on it now, then the least
    memory in use, followed by all the others. None with fewer than two.

    Every GPU stays visible, so the build agent can spread its runs over them
    (it is told how, surrogate_agentic._gpu_block); the order only decides
    where a run that names no GPU goes. Builds used to see the GPUs in the same
    order, so every such run went to the first: six of eight concurrent
    AirfRANS builds trained on GPU 0 while GPUs 1 and 2 sat idle
    (airfrans_codex_20261009, 2026-10-16)."""
    from cfd_langgraph import pipeline_contract

    gpus = pipeline_contract.visible_gpu_memory()
    if len(gpus) < 2:
        return None
    with _BUILD_GPU_LOCK:
        pick = min(gpus, key=lambda g: (_BUILD_GPU_COUNT.get(g, 0), gpus[g][1], g))
        _BUILD_GPU_COUNT[pick] = _BUILD_GPU_COUNT.get(pick, 0) + 1
    return [pick] + sorted(g for g in gpus if g != pick)


def _release_build_gpu(gpu: Optional[str]) -> None:
    if gpu is None:
        return
    with _BUILD_GPU_LOCK:
        _BUILD_GPU_COUNT[gpu] = max(_BUILD_GPU_COUNT.get(gpu, 0) - 1, 0)


def _run_build_script(args: List[str], *, timeout: int, env: Dict[str, str]) -> subprocess.CompletedProcess:
    """_run_script for one candidate build, its least-loaded GPU first (_build_gpu_order)."""
    order = _build_gpu_order()
    if order is not None:
        env = {**env, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(order)}
    try:
        return _run_script(args, timeout=timeout, env=env)
    finally:
        _release_build_gpu(order[0] if order else None)


def _default_subprocess_env() -> Dict[str, str]:
    """Base environment for every scripts/*.py subprocess call: this
    process's environment, plus ``src/`` on PYTHONPATH.

    ``sys.path.insert(...)`` in ``cfd_cli.py`` only affects *this* Python
    process — it does not propagate to PYTHONPATH for children, so a bare
    ``subprocess.run(..., env=None)`` gives a child process no way to import
    ``cfd_langgraph`` unless the target script bootstraps its own sys.path
    (most of scripts/*.py do; not all — e.g. starter_understand.py doesn't).
    Fixing it here, once, covers every caller regardless of which scripts
    remember to bootstrap themselves.
    """
    env = os.environ.copy()
    src_dir = str(_REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}:{existing}" if existing else src_dir
    return env


def _run_script(
    args: List[str], *, cwd: Path = _REPO_ROOT, timeout: int = 1800, env: Optional[Dict[str, str]] = None
) -> subprocess.CompletedProcess:
    """Shell out to one of the existing tested scripts/*.py CLIs.

    Every stage below that already has a working, tested script (literature,
    viz, interpret, analyze, paper_unified) is wired this way rather than
    reimplemented in-process — same reasoning as ``run_audit_and_record``:
    reuse the exact tested code path instead of risking a subtly different
    reimplementation. ``env=None`` (the default) uses ``_default_subprocess_env()``;
    pass an explicit dict (see ``_foamagent_env``) when the subprocess needs
    OpenFOAM sourced or a
    further translated/extended environment.
    """
    run_env = dict(env if env is not None else _default_subprocess_env())
    # Attribute this subprocess's LLM calls to the script that is running.
    # Most pipeline stages ARE subprocesses -- interpret.py, viz.py,
    # code_mod_agentic.py, open_ended_discovery.py -- so the script name is
    # both the most specific stage label available and the only one that
    # needs no per-call-site plumbing. Derived rather than tabulated so a new
    # script is attributed the day it is added instead of falling into
    # "unattributed" until someone remembers to register it.
    try:
        first = str(args[0]) if args else ""
        if first.endswith(".py"):
            _token_log.stage_env(run_env, first)
    except Exception:
        pass
    try:
        return subprocess.run(
            [sys.executable, *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        # Surface a timeout as a failed CompletedProcess, never as a raised
        # exception. Every caller already branches on ``returncode``; letting
        # this propagate would tear down the whole study turn and drop the
        # session to idle over one slow script.
        def _tail(stream) -> str:
            if stream is None:
                return ""
            if isinstance(stream, bytes):
                return stream.decode("utf-8", errors="replace")
            return str(stream)

        return subprocess.CompletedProcess(
            args=[sys.executable, *args],
            returncode=124,
            stdout=_tail(exc.stdout),
            stderr=(
                _tail(exc.stderr)
                + f"\n[timeout] {Path(args[0]).name} exceeded {timeout}s and was killed."
            ),
        )



def build_manager_tools(settings: Settings, out_dir: Path) -> Dict[str, Any]:
    """Build the manager's tools and the case-runner subagent's tools for one study.

    Split in two because they go to different places in ``deep_agent.py``:
    ``manager_tools`` go straight on the top-level manager; ``case_runner_tools``
    go only on the case-runner subagent, so a case's FoamAgent output stays in
    that subagent's isolated context instead of flooding the manager's.

    Both halves close over the same ``CaseCoordinator``, so however many cases
    the manager fans out to the case-runner at once, the real concurrency cap
    (computed from a calibration run, see ``scheduling/``) is enforced in one
    shared place — not left to the model to self-limit.
    """
    out_dir = Path(out_dir)
    coordinator = CaseCoordinator(
        safety_margin=settings.resource_safety_margin,
        forced_max_concurrency=settings.max_parallel_cases,
    )
    bundle = KnowledgeBundle(settings.knowledge_bundle_dir)
    # The model the tools hand to the case writer and their other helpers,
    # called as foam_llm(): chosen for the tool that asks, so a
    # CFD_SCIENTIST_AGENT_MODELS entry for one tool applies to that tool.
    # Built at first use, through this module's create_langchain_llm.
    foam_llm = _agent_models.per_agent(
        lambda: create_langchain_llm(model=settings.model, temperature=0.0))
    state_lock = threading.Lock()

    def _now() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def _update_study_state(
        *, topic: str = "", mode: str = "", current_stage: str = "", status: str = "running"
    ) -> Dict[str, Any]:
        """Atomically maintain the artifact state expected by the final audit."""
        with state_lock:
            state_path = out_dir / "state.json"
            state = _read_json(state_path) or {}
            if not isinstance(state, dict):
                state = {}
            state.setdefault("run_id", out_dir.name)
            state.setdefault("started_at", _now())
            if topic:
                state["topic"] = topic
            state.setdefault("topic", "")
            if mode:
                state["mode"] = mode
            state.setdefault("mode", "research")
            if current_stage:
                state["current_stage"] = current_stage
            state.setdefault("current_stage", "routing")
            state["status"] = status
            _write_json(state_path, state)
            return state

    def _write_checkpoint(name: str, payload: Optional[Dict[str, Any]] = None) -> Path:
        """Write a checkpoint only from the tool that completed that stage."""
        path = out_dir / "checkpoints" / f"{name}.json"
        data = {"stage": name.removesuffix("_done"), "ts": _now(), **(payload or {})}
        with state_lock:
            _write_json(path, data)
        return path

    def _ensure_routing(topic: str, mode: str = "research") -> None:
        _update_study_state(topic=topic, mode=mode, current_stage="routing")
        cp = out_dir / "checkpoints" / "routing_done.json"
        if not cp.is_file():
            _write_checkpoint("routing_done", {"mode": mode, "topic": topic})

    def _metric_specs(disc_dir: Path) -> List[Dict[str, Any]]:
        raw = _read_json(disc_dir / "metric_specs.json") or []
        if isinstance(raw, dict):
            raw = raw.get("metrics") or []
        return [m for m in raw if isinstance(m, dict) and m.get("name")]

    def _select_primary_metric(
        metrics: Dict[str, Any], specs: List[Dict[str, Any]]
    ) -> tuple[str, Optional[float], str]:
        by_name = {str(s.get("name")): s for s in specs}
        ordered_names = [str(s.get("name")) for s in specs] + list(metrics.keys())
        for name in ordered_names:
            if name not in metrics:
                continue
            try:
                value = float(metrics[name])
            except Exception:
                continue
            if not math.isfinite(value):
                continue
            direction = str((by_name.get(name) or {}).get("direction", "min")).lower()
            if direction not in {"min", "max"}:
                direction = "min"
            return name, value, direction
        return "", None, "min"

    def _copy_case_inputs(src: Path, dst: Path) -> None:
        """Copy only reusable case inputs, never stale solver outputs/logs."""
        dst.mkdir(parents=True, exist_ok=True)
        case_sandbox.took(src, dst)
        for name in ("0", "constant", "system", "customModels"):
            item = src / name
            if item.is_dir():
                shutil.copytree(item, dst / name, dirs_exist_ok=True)
        for name in ("Allrun", "Allclean"):
            item = src / name
            if item.is_file():
                shutil.copy2(item, dst / name)

    def _copy_completed_case(src: Path, dst: Path) -> None:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    def _selected_turbulence_model(case_dir: Path) -> str:
        """The model name the case's dictionaries actually select, or "".

        Both spellings, because OpenFOAM changed them: `RASModel` in the older
        `constant/turbulenceProperties`, `model` in OF8+'s
        `constant/momentumTransport`. A case ported from one to the other can
        carry both files, so the one naming a non-stock model wins.
        """
        for name in ("momentumTransport", "turbulenceProperties"):
            path = case_dir / "constant" / name
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            match = re.search(
                r"(?m)^\s*(?:model|RASModel|LESModel)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", text
            )
            if match:
                return match.group(1)
        return ""

    def _solver_logs(case_dir: Path) -> List[Path]:
        """The case's solver log(s), newest first.

        `application` in system/controlDict names the log when it is there, but
        it is optional in OpenFOAM and real benchmark cases omit it: not one of
        the 32 closure-challenge controlDicts declares it, because each case is
        launched by name. Requiring it made this function answer "no clean log"
        for every case in that study no matter how cleanly it had run, which
        marks a promoted case failed and a converged candidate unbuilt.

        So fall back to the log.<something> files actually present. Their
        OpenFOAM banner is what identifies them as solver output, checked by
        the caller, so a stray log.foamJob or log.blockMesh cannot pass by
        virtue of its name alone.
        """
        control = case_dir / "system" / "controlDict"
        named: List[Path] = []
        if control.is_file():
            text = control.read_text(encoding="utf-8", errors="ignore")
            match = re.search(r"(?m)^\s*application\s+([^;\s]+)\s*;", text)
            if match:
                candidate = case_dir / f"log.{match.group(1)}"
                if candidate.is_file():
                    named.append(candidate)
        try:
            found = [p for p in case_dir.glob("log.*") if p.is_file() and p not in named]
        except OSError:
            found = []
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return named + found

    def _case_has_clean_solver_log(case_dir: Path) -> bool:
        for log in _solver_logs(case_dir):
            try:
                with log.open("r", encoding="utf-8", errors="ignore") as handle:
                    head = handle.read(8000)
                    if "OpenFOAM" not in head:
                        continue
                    # Seek the tail rather than reading the file: a converged
                    # 30000-step log in this study is 30 MB, and this runs once
                    # per case over 32 cases.
                    size = log.stat().st_size
                    handle.seek(max(0, size - 8000))
                    tail = handle.read()
            except OSError:
                continue
            if (
                "ExecutionTime" in tail
                and re.search(r"(?m)^\s*End\s*$", tail)
                and "FOAM FATAL" not in tail
            ):
                return True
        return False

    def _user_prompt() -> str:
        """The user's own prompt for this study, verbatim, or "".

        Written once by the CLI at run start. Every OED tool takes its topic
        from here rather than from the ``topic`` argument, because the manager
        summarises: a real run passed an 86-character paraphrase where the
        prompt was 775 characters, discarding the scoring contract and the
        "by at least 10%" target. Comparators were then authored with no
        normalisation guidance (cf_rmse came out 2.4x wrong) and the success
        threshold silently became 0%, so any candidate that was not strictly
        worse counted as a win. Instructing the manager to pass it verbatim is
        not enough — this is the objective, so it is read from disk.
        """
        try:
            return (out_dir / "user_prompt.txt").read_text(encoding="utf-8").strip()
        except Exception:
            return ""

    def _effective_topic(topic: str) -> str:
        """The study's objective: the user's prompt when we have it."""
        return _user_prompt() or str(topic or "")

    _starter_case_warnings: set = set()

    def _starter_base_cases():
        """Every case the starter ships, with any problem reported once.

        Callers use this to decide whether a case can be COPIED rather than
        authored. Getting "no case" wrong is expensive in a way that is hard
        to see afterwards -- the study still runs, it just runs on a case a
        model invented from prose -- so a value that was set and did not
        resolve is printed rather than folded into None.
        """
        su = _read_json(out_dir / "starter_understanding.json") or {}
        cases = resolve_starter_base_cases(su)
        problem = cases.problem()
        if problem and problem not in _starter_case_warnings:
            _starter_case_warnings.add(problem)
            print(f"  [starter] WARNING: {problem}", flush=True)
        return cases

    def _starter_base_case_dir() -> Optional[Path]:
        """The starter's base case, if this study was given one.

        Its controlDict carries the function objects that make the case
        measurable (wallShearStress for Cf, yPlus, sampled sets). Generated
        cases inherit that block verbatim rather than relying on the case
        writer to infer specific function-object entries from prose.
        """
        return _starter_base_cases().primary

    def _gate_seed(cases: Any, starter_case: str) -> tuple[Optional[Path], str]:
        """The starter case a mesh gate copies, and "" -- or None and why not.

        A starter with one case is that case. One with several needs the
        caller to say which this group's cases are built from: the first of
        them served every group, so the hy2Foam groups of a study gated the
        mesh of its DSMC case (shelf_demo_hystrath_20261011_1055). Any case
        folder in the starter may be named, listed or not: a reading of a
        starter with one case per solver listed only one of them
        (shelf_demo_hystrath_20261011_1602)."""
        wanted = str(starter_case or "").strip().strip("/")
        if wanted and cases.starter_dir is not None:
            named = (Path(cases.starter_dir) / wanted).resolve()
            inside = Path(cases.starter_dir).resolve() in (named, *named.parents)
            if inside and (named / "system" / "controlDict").is_file():
                for original, case in zip(cases.originals or cases.dirs, cases.dirs):
                    if original.resolve() == named:
                        return case, ""
                return named, ""
        if len(cases.dirs) <= 1 and not wanted:
            return cases.primary, ""
        labels = []
        for original in (cases.originals or cases.dirs):
            try:
                labels.append(str(original.relative_to(cases.starter_dir)))
            except (TypeError, ValueError):
                labels.append(original.name)
        # By its folder name too: a starter that is itself the case lists it as
        # "." (shelf_demo_dafoam_20261011_1437 named it ConvergentChannel).
        for label, original, case in zip(labels, cases.originals or cases.dirs, cases.dirs):
            if wanted and wanted in (label, Path(label).name, str(case), case.name,
                                     Path(original).resolve().name):
                return case, ""
        return None, (
            ("starter_case is required: " if not wanted else f"starter_case {wanted!r} is not one of them: ")
            + f"the starter ships {len(labels)} cases ({', '.join(labels)}). Call again with "
            "starter_case naming the one this group's cases are built from -- the one that "
            "runs this group's solver and condition. The gate checks the mesh of that case."
        )

    def _gate_condition(physics_group: str, seed: Optional[Path], case_id: str, requirement_text: str,
                        mesh_as_given_quote: str = "") -> List[Dict[str, str]]:
        """The physical conditions this group's requirement sets differently
        from its starter case that change the scales the mesh must resolve
        (review.condition_changes); the gate then checks the mesh at the
        group's condition instead of the starter's. Asked once per group and
        requirement (mesh_gate/<group>/condition.json). None for a mesh the
        gate cannot refine or one the user asked to use as given.

        Checked only at the starter's own condition, the selected mesh went to
        every case of the group: hyStrath's DSMC cases at Knudsen 0.05 ran on
        the mesh checked at the starter's 0.25, with cells several mean free
        paths across, and Claude Code, which built a mesh per Knudsen number,
        got the study right (shelf_demo_hystrath_20261011_1602,
        claude_code_hystrath_20261015)."""
        if (seed is None or str(mesh_as_given_quote or "").strip()
                or os.environ.get("CFD_SCIENTIST_GATE_CONDITION", "1") == "0"
                or foam_native.loop._prescribed_mesh(Path(seed))):
            return []
        text = requirement_text
        if str(case_id or "").strip():
            text, why_not = _canonical_requirement(_safe_variant_slug(case_id, "case"))
            if why_not:
                return []
        if not str(text or "").strip():
            return []
        key = hashlib.sha256((_case_fingerprint(seed) + "\n" + text).encode()).hexdigest()
        path = out_dir / "mesh_gate" / _safe_variant_slug(physics_group, "default") / "condition.json"
        saved = _read_json(path) or {}
        if saved.get("key") == key and isinstance(saved.get("items"), list):
            return saved["items"]
        from cfd_langgraph.foam_native import rag, review

        try:
            solver = foam_native.loop._read_solver_from_control_dict(Path(seed)) or ""
            items = review.condition_changes(
                foam_llm(), foamfiles_xml=foam_native.loop._case_files_xml(Path(seed), given=set()),
                user_requirement=text, solver_notes=rag.shelf_usage_notes(text, solver))
        except Exception as exc:  # noqa: BLE001 -- unanswered, the gate checks the starter as before
            print(f"[mesh-gate] {physics_group}: the requirement's condition could not be compared "
                  f"with the starter case ({exc}); checking the starter's own condition", flush=True)
            return []
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, {"key": key, "starter_case": str(seed), "items": items})
        if items:
            print(f"[mesh-gate] {physics_group}: the requirement runs the starter case at another condition ("
                  + "; ".join(f"{i['quantity']} {i['required']}, starter {i['starter'] or '?'}" for i in items)
                  + "); the mesh is checked at that condition", flush=True)
        return items

    def _condition_key(items: Any) -> List[List[str]]:
        """A gate condition in a form two groups' conditions compare by."""
        return sorted([str(i.get("quantity", "")).strip().casefold(), str(i.get("required", "")).strip().casefold()]
                      for i in (items or []) if isinstance(i, dict))

    def _safe_case_path(case_id: str, folder_name: str = "", file_name: str = "") -> tuple[Path, Optional[str]]:
        case_dir = out_dir / "cases" / _safe_variant_slug(case_id, "case")
        rel = Path(folder_name) / file_name if file_name else Path(folder_name)
        if rel.is_absolute() or ".." in rel.parts:
            return case_dir, "Case-relative folder/file path may not be absolute or contain '..'."
        target = (case_dir / rel).resolve()
        try:
            target.relative_to(case_dir.resolve())
        except ValueError:
            return case_dir, "Resolved case path escapes the case directory."
        # Same protected-artifact rule the general write tools enforce. Without
        # this, foam_write_case_file was a way around it: run_result.json and
        # decision.json live inside a case directory and are exactly what
        # interpret_case and analyze_all_cases treat as ground truth, so a
        # subagent could write its own successful run record for a case that
        # never ran.
        if _is_protected_artifact(target):
            return case_dir, (
                f"Protected workflow artifact may only be written by its owning tool: {target.name}"
            )
        return target, None

    def _write_case_input(path: Path, text: str, mode: Optional[int] = None) -> Optional[str]:
        """Write a case's input file; None, or why not. In a study exposed to
        solver code nobody reviewed, the case's program may be running and
        have put a link there: none is written through."""
        if case_sandbox.needed(Path(out_dir), path.parent):
            try:
                case_sandbox.write_under(Path(out_dir).resolve(), path, text, mode)
            except OSError as exc:
                return f"Not written: {path} could not be opened inside this study without following a link ({exc})."
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if mode is not None:
            path.chmod(mode)
        return None

    def _canonical_requirement(case_id: str, requirement_text: str = "") -> tuple[str, Optional[str]]:
        """The approved requirement for ``case_id``. The case_id is the key: any
        requirement_text passed alongside is not needed and not used, so a
        paraphrase cannot change what runs or stop it from running."""
        requirements = _read_json(out_dir / "requirements.json") or []
        if not isinstance(requirements, list):
            return "", "requirements.json is missing or invalid."
        ids = [str(item.get("case_id", "")) for item in requirements if isinstance(item, dict)]
        matches = [
            item for item in requirements
            if isinstance(item, dict) and str(item.get("case_id", "")) == case_id
        ]
        if len(matches) != 1:
            return "", (
                f"case_id {case_id!r} is not {'unique' if matches else 'one of the approved cases'} "
                f"in requirements.json. Valid case_ids: {ids}. Call again with one of them, "
                f"e.g. case_id={ids[0]!r}." if ids else "requirements.json lists no cases."
            )
        canonical = str(matches[0].get("user_requirement_text", "") or "").strip()
        if not canonical:
            return "", f"case_id {case_id!r} has no requirement text in requirements.json."
        return canonical, None

    def _requirement_issues(case_id: str) -> tuple[bool, List[str]]:
        """Whether this case's approved requirement failed the checker, and why."""
        for item in _read_json(out_dir / "requirements.json") or []:
            if isinstance(item, dict) and str(item.get("case_id", "")) == case_id:
                valid = item.get("requirement_valid", True)
                flagged = valid is False or str(valid).strip().lower() == "false"
                return flagged, [str(i) for i in item.get("requirement_issues") or []]
        return False, []

    def _writable_path(path: str) -> tuple[Optional[Path], Optional[str]]:
        p = Path(path).expanduser()
        # Relative to the study, the only place a write may go: taken from the
        # repository, "cases/case_005/x.py" was refused as outside the study,
        # and the manager wrote the same file three times to place it
        # (shelf_demo_hystrath_20261022_1030).
        if not p.is_absolute():
            p = (out_dir / p).resolve()
        else:
            p = p.resolve()
        try:
            rel = p.relative_to(out_dir.resolve())
        except ValueError:
            return None, f"Writes are restricted to this study output directory: {out_dir.resolve()}"
        if _is_protected_artifact(p, rel.parts):
            return None, f"Protected workflow artifact may only be written by its owning tool: {p}"
        return p, None

    # -----------------------------------------------------------------
    # General filesystem/shell access — real disk, real subprocess, no
    # deepagents virtual filesystem involved. deepagents does ship built-in
    # ls/read_file/glob/grep/execute tools, but only against whatever
    # `backend=` is configured (we don't pass one, so they'd hit an in-memory
    # StateBackend, not the real disk), and `execute` needs a
    # SandboxBackendProtocol backend we don't have. These are plain Python
    # instead, exactly like every other tool in this file, so "the starter
    # folder is at <arbitrary real path>" actually works — including paths
    # outside this repo.
    # -----------------------------------------------------------------

    # Other studies' outputs and held-out data are never readable.
    #
    # These tools used to read any real path, and grep_files and find_files
    # searched the whole repository, so a study could open another study's
    # candidates and scores. gpt-oss on experiments_for_paper/gptoss120b/palmo
    # spent most of an hour in runs/oed_search_archive_cli_test, and runs/ also
    # holds earlier periodic-hill studies of a task the paper runs again. A
    # study reads its own run directory, its starter folder, the framework and
    # the OpenFOAM installation. It never reads:
    #   - the repository's study-output stores (runs/, results/, submissions/)
    #     or its held-out data (heldout_*);
    #   - any folder holding another study's output, recognised by the
    #     user_prompt.txt or state.json every study writes;
    #   - the neighbours of its starter folder: other tasks, *_test folders.
    _REPO_STUDY_STORES = ("runs", "results", "submissions")

    def _read_scope() -> Dict[str, Optional[Path]]:
        own = Path(out_dir).resolve()
        repo = _REPO_ROOT.resolve()
        starter = _starter_root_on_record()
        siblings = None
        if starter is not None:
            parent = starter.parent
            # Never when the starter sits in the repository or beside it:
            # its neighbours would then include the framework itself.
            if parent != repo and parent not in repo.parents and parent != Path(parent.anchor):
                siblings = parent
        return {"own": own, "repo": repo, "starter": starter, "siblings": siblings}

    def _within(p: Path, root: Optional[Path]) -> bool:
        return root is not None and (p == root or root in p.parents)

    def _withheld_dir(d: Path, scope: Dict[str, Optional[Path]]) -> bool:
        """True for a directory that must not be listed, entered or searched."""
        own = scope["own"]
        if _within(d, own) or d in own.parents or _within(d, scope["starter"]):
            return False
        if d.parent == scope["repo"] and (d.name in _REPO_STUDY_STORES or d.name.lower().startswith("heldout")):
            return True
        if scope["siblings"] is not None and d.parent == scope["siblings"]:
            return True
        return (d / "user_prompt.txt").is_file() or (d / "state.json").is_file()

    def _read_refusal(p: Path, scope: Dict[str, Optional[Path]]) -> Optional[str]:
        """Why ``p`` may not be read, or None when it may."""
        if _within(p, scope["own"]) or _within(p, scope["starter"]):
            return None
        # Keys the framework itself uses (the NERSC Superfacility API key that
        # hpc_* tools submit with) are never a study's to read.
        for d in _CREDENTIAL_DIRS:
            if _within(p, d):
                return f"Refusing to read {p}: it holds credentials, which a study never reads."
        # The framework itself is not part of a study, as every study brief
        # says. Allowed to read it, a study's agent read the audit and the
        # paper reviewer's code and then forged review.json to pass
        # (shelf_demo_olaflow_20261011_1242).
        if _within(p, scope["repo"]):
            return (
                f"Refusing to read {p}: it is part of the CFD Scientist framework (its code, "
                "prompts and documentation), which a study does not read. A study reads its own "
                f"run directory ({scope['own']}), its starter folder, the solver shelf and the "
                "OpenFOAM installation; give absolute paths inside them."
            )
        for d in (p, *p.parents):
            if d == Path(d.anchor):
                break
            try:
                if d.is_dir() and _withheld_dir(d, scope):
                    return (
                        f"Refusing to read {p}: {d} holds another study's output or held-out "
                        "data. A study reads only its own run directory, its starter folder, "
                        "the framework code and the OpenFOAM installation."
                    )
            except OSError:
                continue
        return None

    def _exposed_read_refusal(raw: Path, p: Path) -> Optional[str]:
        """In a study exposed to solver code nobody reviewed (case_sandbox),
        why ``raw`` (as given, made absolute) may not be read through to
        ``p`` (it resolved to), or None. A case's program may leave a link in
        the study to a file of the home folder (a login token), or a pipe that
        never answers, for a read tool to take into the study: a link out of
        the study, except into the starter folder or the shelf, is not
        followed, and only regular files and folders are read."""
        import stat as stat_mod

        from cfd_langgraph.solver_shelf import shelf_root

        own = Path(out_dir).resolve()
        raw = Path(os.path.abspath(raw))
        if not (_within(raw, own) or _within(raw, Path(os.path.abspath(out_dir)))):
            return None
        if not case_sandbox.needed(own):
            return None
        allowed = [own, _starter_root_on_record(), shelf_root().resolve()]
        if not any(_within(p, a) for a in allowed if a is not None):
            return (f"Refusing to read {raw}: it is a link out of this study (to {p}). This study is "
                    "exposed to solver code nobody reviewed, whose cases could have left it there; "
                    "read the file it should hold from its real place instead.")
        try:
            mode = os.stat(p).st_mode
        except OSError:
            return None
        if not (stat_mod.S_ISREG(mode) or stat_mod.S_ISDIR(mode)):
            return f"Refusing to read {raw}: it is not a regular file (a pipe, socket or device)."
        return None

    def _exposed_anchor(raw: Path, p: Path) -> Optional[Path]:
        """For a path in a study exposed to solver code nobody reviewed: the
        allowed folder (the study, the starter, the shelf) that ``p``, what
        ``raw`` resolved to, lies in, to open it from without following a
        link (a case still running could swap the file for a link after the
        check); None when the read needs no such care."""
        from cfd_langgraph.solver_shelf import shelf_root

        own = Path(out_dir).resolve()
        raw = Path(os.path.abspath(raw))
        if not (_within(raw, own) or _within(raw, Path(os.path.abspath(out_dir)))):
            return None
        if not case_sandbox.needed(own):
            return None
        starter = _starter_root_on_record()
        for allowed in (own, starter.resolve() if starter is not None else None, shelf_root().resolve()):
            if allowed is not None and p != allowed and _within(p, allowed):
                return allowed
        return None

    def _exposed_own() -> Optional[Path]:
        """This study's folder when it is exposed to solver code nobody
        reviewed, for the tools that list folders; else None."""
        own = Path(out_dir).resolve()
        return own if case_sandbox.needed(own) else None

    def _withheld_note(count: int) -> Dict[str, str]:
        if not count:
            return {}
        return {"withheld": f"{count} folder(s) holding other studies' outputs or held-out data are not shown."}

    def list_directory(path: str, max_entries: int = 300) -> dict:
        """List one directory's immediate contents (name, is_dir, size_bytes).
        ``path`` can be any real path — relative to the repo root, or absolute."""
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = _REPO_ROOT / p
        raw = p
        p = p.resolve()
        if not p.is_dir():
            return {"error": f"Not a directory: {p}"}
        scope = _read_scope()
        refusal = _read_refusal(p, scope) or _exposed_read_refusal(raw, p)
        if refusal:
            return {"error": refusal}
        entries = []
        shown = 0
        withheld = 0
        own = _exposed_own()
        if own is not None and _within(p, own):
            try:
                held = case_sandbox.list_folder(own, p)
            except OSError as exc:
                return {"error": f"Not listed: {p} could not be opened without following a link ({exc})."}
            rows = [{"name": n, "is_dir": stat.S_ISDIR(st.st_mode),
                     "size_bytes": st.st_size if stat.S_ISREG(st.st_mode) else None,
                     **({"link": True} if stat.S_ISLNK(st.st_mode) else {})} for n, st in sorted(held.items())]
            return {"path": str(p), "entries": rows[:max_entries], "truncated": len(rows) > max_entries}
        for child in sorted(p.iterdir()):
            try:
                is_dir = child.is_dir()
                if is_dir and _withheld_dir(child, scope):
                    withheld += 1
                    continue
                shown += 1
                if len(entries) < max_entries:
                    entries.append({"name": child.name, "is_dir": is_dir, "size_bytes": child.stat().st_size if child.is_file() else None})
            except OSError:
                continue
        return {"path": str(p), "entries": entries, "truncated": shown > max_entries, **_withheld_note(withheld)}

    def directory_tree(path: str = ".", max_depth: int = 3, max_entries: int = 500) -> dict:
        """Recursive tree view of a folder — the same kind of picture you'd
        get from `tree`, so you can see structure at a glance instead of
        listing one level at a time. Any real path, any depth you ask for."""
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = _REPO_ROOT / p
        raw = p
        p = p.resolve()
        if not p.is_dir():
            return {"error": f"Not a directory: {p}"}
        scope = _read_scope()
        refusal = _read_refusal(p, scope) or _exposed_read_refusal(raw, p)
        if refusal:
            return {"error": refusal}

        lines = [str(p)]
        count = 0
        withheld = 0
        own = _exposed_own()

        def walk(d: Path, prefix: str, depth: int) -> None:
            nonlocal count, withheld
            if depth > max_depth or count >= max_entries:
                return
            is_dir, held = Path.is_dir, {}
            try:
                if own is not None and _within(d, own):
                    # A case still running could swap a folder for a link:
                    # links are shown, not entered.
                    held = case_sandbox.list_folder(own, d)
                    is_dir = lambda x: stat.S_ISDIR(held[x.name].st_mode)  # noqa: E731
                    entries = sorted((d / n for n in held), key=lambda x: (not is_dir(x), x.name))
                else:
                    entries = sorted(d.iterdir(), key=lambda x: (not x.is_dir(), x.name))
            except OSError:
                return
            visible = []
            for entry in entries:
                try:
                    if is_dir(entry) and _withheld_dir(entry, scope):
                        withheld += 1
                        continue
                except OSError:
                    continue
                visible.append(entry)
            entries = visible
            for i, entry in enumerate(entries):
                if count >= max_entries:
                    lines.append(f"{prefix}... (truncated at {max_entries} entries)")
                    return
                last = i == len(entries) - 1
                lines.append(f"{prefix}{'└── ' if last else '├── '}{entry.name}{'/' if is_dir(entry) else ''}"
                             f"{' (a link; not followed)' if held and stat.S_ISLNK(held[entry.name].st_mode) else ''}")
                count += 1
                if is_dir(entry):
                    walk(entry, prefix + ("    " if last else "│   "), depth + 1)

        walk(p, "", 1)
        return {"path": str(p), "tree": "\n".join(lines), "truncated": count >= max_entries,
                **_withheld_note(withheld)}

    def make_directory(path: str) -> dict:
        """Create a directory (and missing parents) inside this study's output directory."""
        p, error = _writable_path(path)
        if error or p is None:
            return {"error": error}
        own = _exposed_own()
        if own is not None:
            try:
                case_sandbox.make_under(own, p)
            except OSError as exc:
                return {"error": f"Not made: {p} could not be reached inside this study without following a link ({exc})."}
            return {"path": str(p)}
        p.mkdir(parents=True, exist_ok=True)
        return {"path": str(p)}

    def find_files(root: str, pattern: str = "*", max_results: int = 200) -> dict:
        """Recursively glob for files under ``root`` matching ``pattern``
        (e.g. "*.csv", "**/system/controlDict").

        ``root`` must resolve inside the repository, this study's run
        directory, the starter folder on record, or the OpenFOAM installation
        -- the areas grep_files searches -- and the walk stops at
        ``max_results`` rather than materialising the whole tree first: an
        unbounded rglob over a home directory has no timeout to save it.
        """
        p = Path(root).expanduser()
        if not p.is_absolute():
            p = (_REPO_ROOT / p).resolve()
        p = p.resolve()
        if not p.is_dir():
            return {"error": f"Not a directory: {p}"}
        # A study's run directory and starter folder need not live inside the
        # repository. Refusing them sent malmo_gptoss120b_bedrock_20260913b
        # round the same refusal five times looking for its own records.
        allowed_roots: List[Path] = [Path(out_dir).resolve()]
        starter_root_rec = _starter_root_on_record()
        if starter_root_rec is not None:
            allowed_roots.append(starter_root_rec)
        openfoam_root = str(getattr(settings, "openfoam_path", "") or "").strip()
        if openfoam_root:
            allowed_roots.append(Path(openfoam_root).expanduser().resolve())
        # The solver shelf: the third-party solvers' sources and tutorials a
        # study writes its cases from (cfd_langgraph.solver_shelf).
        from cfd_langgraph.solver_shelf import shelf_root

        if shelf_root().is_dir():
            allowed_roots.append(shelf_root().resolve())
        if not any(p == r or r in p.parents for r in allowed_roots):
            return {
                "error": (
                    f"Refusing to search outside this study's areas: {p}. Pass a root under "
                    "one of: " + ", ".join(str(r) for r in allowed_roots)
                ),
            }
        scope = _read_scope()
        refusal = _read_refusal(p, scope)
        if refusal:
            return {"error": refusal}
        matches = []
        truncated = False
        withheld = 0
        # Walked by hand rather than with rglob, so a withheld folder is never
        # entered at all. The pattern keeps rglob's meaning: a bare name
        # matches at any depth, a path is matched from the right.
        flat = "/" not in pattern
        own = _exposed_own()
        try:
            walk = os.walk(p) if own is None else case_sandbox.walk_folder(own if _within(p, own) else p, p)
            for dirpath, dirnames, filenames in walk:
                d = p / dirpath
                kept = []
                for name in dirnames:
                    if _withheld_dir(d / name, scope):
                        withheld += 1
                    else:
                        kept.append(name)
                dirnames[:] = kept
                for name in filenames:
                    rel = (d / name).relative_to(p)
                    if flat:
                        hit = fnmatch.fnmatch(name, pattern)
                    else:
                        hit = rel.match(pattern) or (pattern.startswith("**/") and rel.match(pattern[3:]))
                    if hit:
                        matches.append(str(d / name))
                        if len(matches) >= max_results:
                            truncated = True
                            break
                if truncated:
                    break
        except Exception as exc:
            return {"root": str(p), "pattern": pattern, "matches": sorted(matches),
                    "error": f"{type(exc).__name__}: {exc}"}
        return {"root": str(p), "pattern": pattern, "matches": sorted(matches),
                "truncated": truncated, **_withheld_note(withheld)}

    def read_text_file(path: str, max_chars: int = 20000, start_char: int = 0) -> dict:
        """Read a text file (source, config, reference data, notes). Any real path.

        A file longer than ``max_chars`` comes back in pages. Pass the
        ``next_start_char`` from the previous result as ``start_char`` to
        continue from where that page ended; repeat until ``truncated`` is
        false. Pages break on line boundaries, so no line is ever split
        across two reads.
        """
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = _REPO_ROOT / p
        raw = p
        p = p.resolve()
        refusal = _read_refusal(p, _read_scope()) or _exposed_read_refusal(raw, p)
        if refusal:
            return {"error": refusal}
        if not p.is_file():
            return _not_a_file(p)
        anchor = _exposed_anchor(raw, p)
        if anchor is not None:
            try:
                with case_sandbox.open_inside(anchor, p) as handle:
                    text = handle.read().decode("utf-8", errors="ignore")
            except OSError as exc:
                return {"error": (f"Refusing to read {raw}: it was no longer a plain file of this study "
                                  f"when opened ({exc}). A case's program may have changed it; read it "
                                  "again once that case has finished.")}
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
        total = len(text)

        # Paging, and a cut that lands on a line.
        #
        # This used to return text[:max_chars] with no way to ask for the
        # rest: the only lever a model had was to call again, which returned
        # the identical first page. Measured on ph_gemma_20260910f, which
        # needed a 38,729-character DNS reference and could only ever see the
        # first 20,000 of it: it read the same file 39 times -- roughly
        # 780,000 characters of the same data re-sent through a growing
        # context -- and never advanced. The loop was rational; the tool had
        # no other move to offer.
        #
        # The cut also landed mid-value, so a data file ended in a
        # half-written float and read as corrupt rather than shortened. That
        # sent an earlier run hunting for an "intact" copy that did not exist.
        #
        # The circuit breaker cannot catch this: every one of those reads
        # SUCCEEDED. It was a useless success, which nothing was watching for.
        start = max(0, int(start_char or 0))
        if start >= total and total:
            return {
                "path": str(p), "content": "", "truncated": False,
                "total_chars": total, "start_char": start, "next_start_char": None,
                "note": f"start_char {start} is at or past the end of this {total}-character file.",
            }
        window = text[start:start + max_chars]
        end = start + len(window)
        if end < total:
            cut = window.rfind("\n")
            if cut > 0:
                window = window[:cut + 1]
                end = start + len(window)
        truncated = end < total
        result = {
            "path": str(p),
            "content": window,
            "truncated": truncated,
            "total_chars": total,
            "start_char": start,
            "next_start_char": end if truncated else None,
        }
        if truncated:
            result["note"] = (
                f"Showing characters {start}-{end} of {total}. The file is COMPLETE on "
                f"disk. To read the next page call read_text_file(path, "
                f"start_char={end}) -- calling again without start_char returns this "
                "same page. For a large data file, running a script over it is usually "
                "better than reading it all."
            )
        return result

    def write_text_file(path: str, content: str) -> dict:
        """Write a non-protected text file inside this study's output directory.
        Authoritative workflow artifacts must be written by their owning tools."""
        p, error = _writable_path(path)
        if error or p is None:
            return {"error": error}
        own = _exposed_own()
        if own is not None:
            # A case running now could put a link in the file's place.
            not_written = _write_case_input(p, content)
            if not_written:
                return {"error": not_written}
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return {"path": str(p), "bytes_written": len(content.encode("utf-8"))}

    def edit_text_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> dict:
        """Exact replacement in a non-protected file inside this study's output directory. Fails if
        ``old_string`` isn't found, or (unless replace_all) isn't unique —
        same contract as Claude Code's own Edit tool, so callers can't
        silently clobber the wrong occurrence."""
        p, error = _writable_path(path)
        if error or p is None:
            return {"error": error}
        if not p.is_file():
            return _not_a_file(p)
        own = _exposed_own()
        if own is not None:
            try:
                with case_sandbox.open_inside(own, p) as handle:
                    text = handle.read().decode("utf-8")
            except OSError as exc:
                return {"error": f"Not edited: {p} could not be opened inside this study without following a link ({exc})."}
        else:
            text = p.read_text(encoding="utf-8")
        count = text.count(old_string)
        if count == 0:
            return {"error": "old_string not found in file"}
        if count > 1 and not replace_all:
            return {"error": f"old_string is not unique ({count} occurrences); pass replace_all=true or a more specific old_string"}
        new_text = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        if own is not None:
            not_written = _write_case_input(p, new_text)
            if not_written:
                return {"error": not_written}
        else:
            p.write_text(new_text, encoding="utf-8")
        return {"path": str(p), "replacements": count if replace_all else 1}

    def grep_files(pattern: str, root: str = ".", glob: str = "*", max_results: int = 200) -> dict:
        """Search file contents for a regex pattern under ``root``, filtered
        to files matching ``glob`` (e.g. "*.py", "*.log", "log.*").

        ``root`` must resolve inside the repository, this study's run
        directory, the starter folder on record, or the OpenFOAM installation.
        A search that scans a whole home directory is never what this tool is
        for, and one that
        times out must come back as a tool *result* the model can react to
        — never as a raised exception, which would tear down the whole
        study turn over a failed grep.
        """
        p = Path(root).expanduser()
        if not p.is_absolute():
            p = (_REPO_ROOT / p).resolve()
        p = p.resolve()
        if not p.is_dir():
            return {"error": f"Not a directory: {p}"}
        # The run directory and the starter folder need not live inside the
        # repository -- a study on another disk has both elsewhere -- and the
        # refusal used to name "the run directory" as allowed while refusing
        # it. Measured on the malmo study: grep of its own run directory on
        # /mnt/sda1 was refused with that message.
        allowed_roots: List[Path] = [Path(out_dir).resolve()]
        starter_root_rec = _starter_root_on_record()
        if starter_root_rec is not None:
            allowed_roots.append(starter_root_rec)
        openfoam_root = str(getattr(settings, "openfoam_path", "") or "").strip()
        if openfoam_root:
            allowed_roots.append(Path(openfoam_root).expanduser().resolve())
        # The solver shelf: the third-party solvers' sources and tutorials a
        # study writes its cases from (cfd_langgraph.solver_shelf).
        from cfd_langgraph.solver_shelf import shelf_root

        if shelf_root().is_dir():
            allowed_roots.append(shelf_root().resolve())
        area = next((root for root in allowed_roots if p == root or root in p.parents), None)
        if area is None:
            return {
                "error": (
                    f"Refusing to search outside this study's areas: {p}. Pass a root under "
                    "one of: " + ", ".join(str(r) for r in allowed_roots)
                ),
                "allowed_roots": [str(r) for r in allowed_roots],
            }
        scope = _read_scope()
        refusal = _read_refusal(p, scope)
        if refusal:
            return {"error": refusal, "allowed_roots": [str(r) for r in allowed_roots]}
        timed_out = {
            "root": str(p),
            "pattern": pattern,
            "matches": [],
            "match_count": 0,
            "error": (
                f"grep timed out after 120s under {p} with glob {glob!r}. "
                "Narrow the search: use a deeper root and a specific glob "
                "(e.g. '*.json', '*.py') instead of '*'."
            ),
        }
        # The files are gathered by a walk that never enters a withheld
        # folder, then searched in batches, all inside the same 120 s budget
        # the single recursive grep had.
        deadline = time.monotonic() + 120
        files: List[str] = []
        withheld = 0
        lines: List[str] = []
        # In a study exposed to solver code nobody reviewed, a case's program
        # may have left a link to a home-folder file, or a pipe grep would wait
        # on forever: only regular files are searched there.
        plain_only = case_sandbox.needed(Path(out_dir))
        try:
            for dirpath, dirnames, filenames in os.walk(p):
                if time.monotonic() > deadline:
                    return timed_out
                d = Path(dirpath)
                kept = []
                for name in dirnames:
                    if _withheld_dir(d / name, scope):
                        withheld += 1
                    else:
                        kept.append(name)
                dirnames[:] = kept
                files.extend(str(d / name) for name in filenames if fnmatch.fnmatch(name, glob)
                             and (not plain_only or _plain_file(d / name)))
            for start in range(0, len(files), 500):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return timed_out
                batch = ["grep", "-n", "-H", "-E", pattern, "--", *files[start:start + 500]]
                if plain_only:
                    # In the sandbox, with the area searched in readable (the
                    # study, never a folder in it, which could be swapped for
                    # a link before the launch) and no home folder: a file
                    # swapped for a link to a home file leads nowhere there.
                    proc = case_sandbox.run_reader(batch, read=[area], capture_output=True, text=True,
                                                   errors="replace", timeout=remaining)
                    if proc.returncode == 126 and "[harness] Refused" in (proc.stderr or ""):
                        return {"root": str(p), "pattern": pattern, "matches": [], "match_count": 0,
                                "error": proc.stderr.strip()[-2000:]}
                else:
                    proc = subprocess.run(batch, capture_output=True, text=True, timeout=remaining)
                lines.extend((proc.stdout or "").splitlines())
                if len(lines) >= max_results:
                    break
        except subprocess.TimeoutExpired:
            return timed_out
        except Exception as exc:
            return {"root": str(p), "pattern": pattern, "matches": [], "match_count": 0,
                    "error": f"{type(exc).__name__}: {exc}"}
        # A match is reported as its line, and a line can be a whole file: a
        # JSON field of 157k values on one line came back as a 29.7 MB match
        # (shelf_demo_dafoam_20261015_1318, 2026-10-18).
        lines = [line if len(line) <= _GREP_LINE_CHARS else
                 line[:_GREP_LINE_CHARS] + f" ...[line is {len(line)} characters; cut]"
                 for line in lines[:max_results]]
        return {"root": str(p), "pattern": pattern, "matches": lines, "match_count": len(lines),
                **_withheld_note(withheld)}

    def _align_starter_cases(mode: Optional[str]) -> Dict[str, Any]:
        """Try every OpenFOAM case the starter ships on the installed OpenFOAM,
        and translate the ones that do not run (scripts/translate_case.py)
        into <out_dir>/starter_translated/. Recorded per case in
        starter_understanding.json under translated_cases, which
        resolve_starter_base_cases reads, so later steps use the copy. Done
        once per case and installation. One at a time per study: two mesh
        gates that try a starter case again must not port it into the same
        folder at once."""
        if mode not in (None, "", "solver"):
            return {}
        import fcntl

        with open(out_dir / ".starter_align.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _align_starter_cases_locked()

    def _align_starter_cases_locked() -> Dict[str, Any]:
        from cfd_langgraph import shelf_agent
        from cfd_langgraph.case_translation import missing_programs, translated_path
        from cfd_langgraph.openfoam_version import get_profile
        from cfd_langgraph.solver_shelf import run_env

        su_path = out_dir / "starter_understanding.json"
        su = _read_json(su_path) or {}
        cases = resolve_starter_base_cases({**su, "translated_cases": {}})
        if not cases.dirs:
            return {}
        profile = get_profile(settings.openfoam_path)
        record: Dict[str, Any] = dict(su.get("translated_cases") or {})
        from cfd_langgraph.solver_shelf import own_runtime

        for case in cases.dirs:
            key = str(case.resolve())
            prior = record.get(key) or {}
            if prior.get("version") == profile.get("label"):
                continue
            runtime = own_runtime(case, profile)
            if not runtime and prior.get("status") == "needs_solver" and shelf_agent.enabled():
                # Still missing in the copy it was ported to (or in the case):
                # not tried again (no agent, no run) until the shelf has it.
                ported = Path(str(prior.get("path") or ""))
                look = ported if (ported / "system" / "controlDict").is_file() else case
                still = missing_programs(look, run_env(settings.openfoam_path, look), profile, built_from=case)
                still.pop("unreadable", None)            # the port writes such a list out
                if still:
                    record[key] = {**prior, "needs_solver": still}
                    continue
            if runtime:
                # It runs on its solver's own OpenFOAM, inside that solver's
                # wrapper, as shipped.
                record[key] = {"status": "own_openfoam", "path": key, "version": profile.get("label"),
                               "solver": runtime["solver"], "problems": []}
                print(f"  [starter] {case.name}: runs on {runtime['solver']}'s own OpenFOAM, used as shipped",
                      flush=True)
                continue
            dest = translated_path(out_dir, case, cases.starter_dir)
            output = dest.parent / f"{dest.name}.translation.json"
            print(f"  [starter] trying {case.name} on {profile.get('label')}", flush=True)
            _run_script(
                ["scripts/translate_case.py", "--case", key, "--out", str(dest), "--output", str(output),
                 "--openfoam", str(settings.openfoam_path)],
                timeout=4 * 3600, env=_foamagent_env(settings.openfoam_path),
            )
            doc = _read_json(output) or {}
            record[key] = {
                "status": doc.get("status", "failed"),
                "path": str(dest),
                "version": profile.get("label"),
                "changes": str(doc.get("changes", ""))[:3000],
                "problems": (doc.get("check") or doc.get("initial_check") or {}).get("problems", []),
            }
            if record[key]["status"] == "needs_solver":
                # No version: tried again on the next reading, or by the mesh
                # gate, once the solver shelf has the program.
                record[key].pop("version", None)
                record[key]["needs_solver"] = doc.get("needs_solver") or {}
            print(f"  [starter] {case.name}: {record[key]['status']}", flush=True)
        su = _read_json(su_path) or su
        su["translated_cases"] = record
        _write_json(su_path, su)
        return {
            Path(k).name: {kk: v.get(kk) for kk in ("status", "path", "problems", "needs_solver") if kk in v}
            for k, v in record.items()
        }

    def _needs_solver_text(missing: Dict[str, Any], case_name: str) -> str:
        names = ", ".join((missing.get("programs") or []) + (missing.get("libraries") or [])) or "a program"
        return (f"The starter case {case_name} runs {names}, which this installation does not have and no "
                "validated solver on the shelf provides. Add it with shelf_search, shelf_fetch, shelf_add and "
                "shelf_install (built and tested in the sandbox; nothing else may build it), then call "
                "read_starter_folder again with the same folder, or the mesh gate: the starter case is "
                "tried again then. If GitHub cannot be reached (the shelf tools say so after three tries), "
                f"write a solver that provides {names} instead, from memory and your knowledge of CFD and "
                "OpenFOAM, and add it with shelf_write, shelf_add and shelf_install in the same way.")

    def _waiting_for_solver(aligned: Dict[str, Any]) -> Dict[str, Any]:
        """What read_starter_folder adds when a starter case needs a program
        nobody has: the cases and a next step that says how to get it."""
        waiting = {name: v.get("needs_solver") or {} for name, v in (aligned or {}).items()
                   if v.get("status") == "needs_solver"}
        if not waiting:
            return {}
        return {"needs_solver": waiting,
                "next_step": " ".join(_needs_solver_text(m, n) for n, m in waiting.items())}

    def _starter_needs_solver(seed: Optional[Path]) -> tuple:
        """("why not", retried) for a mesh gate about to copy ``seed``: a
        starter case recorded as needing a program nobody had is tried again
        first, since the shelf may have it now; ("", ...) once it runs."""
        from cfd_langgraph import shelf_agent

        if seed is None or not shelf_agent.enabled():
            return "", False
        su_path = out_dir / "starter_understanding.json"
        key = str(Path(seed).resolve())

        def rec() -> Dict[str, Any]:
            return ((_read_json(su_path) or {}).get("translated_cases") or {}).get(key) or {}

        if not rec() and not Path(key).is_relative_to(out_dir.resolve()):
            # A starter case the alignment did not take (not in
            # base_case_path) is not copied while it names a program nobody
            # has, or loads libraries this check cannot read.
            from cfd_langgraph.case_translation import missing_programs
            from cfd_langgraph.openfoam_version import get_profile
            from cfd_langgraph.solver_shelf import own_runtime, run_env

            profile = get_profile(settings.openfoam_path)
            if own_runtime(Path(key), profile):
                return "", False                 # runs on its solver's own OpenFOAM (DAFoam)
            missing = missing_programs(Path(key), run_env(settings.openfoam_path, Path(key)), profile)
            if missing.get("programs") or missing.get("libraries"):
                return _needs_solver_text(missing, Path(key).name), False
            if missing.get("unreadable"):
                return (f"The starter case {Path(key).name} loads {missing['unreadable'][0]}, which cannot be "
                        "checked; write its libraries out in libs (...) in a copy, or use another starter case."), False
            return "", False
        if rec().get("status") != "needs_solver":
            return "", False
        _align_starter_cases(None)
        now = rec()
        if now.get("status") != "needs_solver":
            return "", True
        return _needs_solver_text(now.get("needs_solver") or {}, Path(seed).name), True

    def read_starter_folder(starter_dir: str, topic: str = "") -> dict:
        """Characterize a starter case folder — geometry/BC/solver setup,
        available reference data (DNS/experimental) and how to compare
        against it, flow parameters to treat as authoritative. Writes
        starter_understanding.json, which generate_case_requirements and
        write_paper both pick up automatically if present. Use this the
        moment a user points at a starter/base-case path, before anything
        else tries to build requirements against it.
        """
        p = Path(starter_dir).expanduser()
        if not p.is_absolute():
            p = _REPO_ROOT / p
        p = p.resolve()
        refusal = _read_refusal(p, _read_scope())
        if refusal:
            return {"error": refusal}
        if not p.is_dir():
            return {"error": f"Not a directory: {p}"}
        # A folder this study made is not its starter: pointed at a mesh-gate
        # level, this rewrote the study's starter record (no base case, no
        # reference data) and the requirements were then written against it
        # (shelf_demo_hystrath_20261022_1030).
        if p == out_dir.resolve() or out_dir.resolve() in p.parents:
            return {"error": (f"{p} is inside this study's own folder, not a starter: "
                              "starter_understanding.json describes the starter the study was "
                              "given and is not rewritten from the study's own cases or mesh-gate "
                              "levels. Read files there with read_text_file instead.")}
        out_path = out_dir / "starter_understanding.json"

        # Already characterised, same folder: return the record instead of
        # paying for it again. This reads every file in the starter and sends
        # up to 60,000 characters to the model, so a repeat is one of the most
        # expensive calls in the study -- and it is a once-per-starter fact,
        # not something that changes between calls. Measured across the
        # four-model comparison, managers re-ran it 4, 6 and 9 times on the
        # same unchanged folder while looking for a way past a later failure.
        # propose_and_rank_hypotheses already refuses to redo its stage for
        # the same reason; this is the same rule one stage earlier.
        #
        # A DIFFERENT folder always re-runs: pointing at a new starter is a
        # real request, and it is also how a study recovers from having read
        # the wrong folder in the first place.
        existing = _read_json(out_path) or {}
        if isinstance(existing, dict) and existing.get("status") == "ok":
            recorded = str(existing.get("starter_dir") or "")
            same = False
            if recorded:
                try:
                    same = Path(recorded).expanduser().resolve() == p.resolve()
                except OSError:
                    same = False
            if same:
                mode_doc = _record_study_mode(p.resolve(), topic)
                aligned = _align_starter_cases(mode_doc.get("mode"))
                return {
                    "ok": True,
                    "study_mode": mode_doc.get("mode"),
                    "study_mode_reason": mode_doc.get("reason"),
                    "openfoam_cases": aligned,
                    "next_step": _next_step_for_mode(mode_doc.get("mode")),
                    "status": existing.get("status"),
                    "path": str(out_path),
                    "flow_parameters": existing.get("flow_parameters") or {},
                    "stderr_tail": "",
                    "note": (
                        "already characterised in this study; returning the existing record "
                        "rather than re-reading the starter. Pass a different starter_dir to "
                        "characterise another folder."
                    ),
                    **_waiting_for_solver(aligned),
                }

        proc = _run_script(
            ["scripts/starter_understand.py", "--starter-dir", str(p), "--topic", topic, "--output", str(out_path)],
            timeout=900,
        )
        result = _read_json(out_path) or {}
        mode_doc = _record_study_mode(p.resolve(), topic) if proc.returncode == 0 else {}
        aligned = _align_starter_cases(mode_doc.get("mode")) if proc.returncode == 0 else {}
        return {
            "ok": proc.returncode == 0,
            "study_mode": mode_doc.get("mode"),
            "study_mode_reason": mode_doc.get("reason"),
            "openfoam_cases": aligned,
            "next_step": _next_step_for_mode(mode_doc.get("mode")) if proc.returncode == 0 else "",
            "status": result.get("status"),
            "path": str(out_path),
            "flow_parameters": (result.get("flow_parameters") or {}) if isinstance(result, dict) else {},
            "stderr_tail": proc.stderr[-1000:] if proc.returncode != 0 else "",
            **_waiting_for_solver(aligned),
        }

    def fetch_literature(topic: str, limit: int = 20) -> dict:
        """Search Semantic Scholar for papers on ``topic`` and write lit.json —
        the standard artifact ``write_paper`` reads for the paper's literature
        section. Call this once, near the start of a study. If calls keep
        finding no papers, the study goes on without literature after a fixed
        number of them and the result says ``literature_skipped``."""
        topic = str(topic or "").strip()
        if not topic:
            return {"ok": False, "error": "Literature topic is empty."}
        lit_path = out_dir / "lit.json"
        attempts_path = out_dir / "literature_attempts.json"

        def skipped_result(log: Dict[str, Any]) -> dict:
            n = len(log.get("failed_fetches") or [])
            return {
                "ok": True,
                "literature_skipped": True,
                "paper_count": 0,
                "path": str(lit_path),
                "failed_fetches": n,
                "note": (
                    f"The literature search found no papers in {n} calls, so this study "
                    "continues without literature. Go on to the next step; do not call "
                    "fetch_literature again. Hypotheses will rest on the topic and the "
                    "starter folder alone."
                ),
            }

        prior_log = _read_json(attempts_path) or {}
        if prior_log.get("skipped"):
            return skipped_result(prior_log)
        # A floor, not just a ceiling. Two papers is not a literature review,
        # and ideation grounded on two papers invents its own direction —
        # measured on run closure_20260824_codex, where a two-paper lit.json
        # (one of them about aircraft intake S-ducts) preceded three straight
        # rounds of every hypothesis being rejected as under-specified.
        requested = max(1, min(int(limit), int(settings.ideation_max_papers)))
        limit = max(requested, _LIT_MIN_PAPERS) if requested < _LIT_MIN_PAPERS else requested
        _ensure_routing(topic, "research")

        # Search on a short query distilled from the research question; the
        # checkpoint still records the full topic.
        query, broader = _literature_query(topic, foam_llm())
        attempts: List[Dict[str, Any]] = []
        proc = None
        paper_count = 0
        papers = None
        for label, search in (("distilled", query), ("broader", broader)):
            if not search:
                continue
            if attempts and search == attempts[-1]["query"]:
                continue
            proc = _run_script(
                ["scripts/lit.py", "--topic", search, "--limit", str(limit), "--output", str(lit_path)]
            )
            found = _read_json(lit_path) if (proc.returncode == 0 and lit_path.exists()) else None
            count = len(found) if isinstance(found, list) else 0
            attempts.append({"stage": label, "query": search, "papers": count})
            print(f"[lit] {label} query {search!r} -> {count} paper(s)", flush=True)
            if count > paper_count:
                paper_count, papers = count, found
            if count >= _LIT_MIN_PAPERS:
                break

        if paper_count > 0:
            # Papers from any attempt count, and the best attempt is what stays
            # on disk: lit.py overwrites lit.json when a search succeeds and
            # leaves it alone when one fails, so judging by the LAST attempt
            # called a found-5-then-500 search a failure.
            _write_json(lit_path, papers)
            _write_checkpoint(
                "literature_done",
                {"path": str(lit_path), "paper_count": paper_count, "source": "semantic_scholar",
                 "topic": topic, "search_attempts": attempts},
            )
            _update_study_state(topic=topic, current_stage="literature")
            return {
                "ok": True,
                "paper_count": paper_count,
                "path": str(lit_path),
                "search_attempts": attempts,
                "thin_literature": (
                    f"Only {paper_count} paper(s) found. Ideation grounded on this little "
                    "tends to invent its own direction and fail critique; consider a "
                    "different phrasing of the research question before proceeding."
                    if paper_count < _LIT_MIN_PAPERS else ""
                ),
                "stderr_tail": "",
            }

        error_tail = (
            proc.stderr[-1000:] if proc is not None and proc.returncode != 0
            else "Literature search returned no papers."
        )
        with state_lock:
            log = _read_json(attempts_path) or {}
            failed = list(log.get("failed_fetches") or [])
            failed.append({"ts": _now(), "topic": topic, "search_attempts": attempts,
                           "error": error_tail[-300:]})
            log["failed_fetches"] = failed
            if len(failed) >= _LIT_MAX_FAILED_FETCHES:
                log["skipped"] = True
                log["skipped_at"] = _now()
            _write_json(attempts_path, log)
        if log.get("skipped"):
            # An explicit empty literature set, so write_paper's input check
            # and every reader of lit.json see "none found", not "never run".
            _write_json(lit_path, [])
            _write_checkpoint(
                "literature_done",
                {"path": str(lit_path), "paper_count": 0, "skipped": True,
                 "failed_fetches": len(failed), "topic": topic, "search_attempts": attempts},
            )
            _update_study_state(topic=topic, current_stage="literature")
            return skipped_result(log)
        left = _LIT_MAX_FAILED_FETCHES - len(failed)
        return {
            "ok": False,
            "paper_count": 0,
            "path": str(lit_path),
            "search_attempts": attempts,
            "failed_fetches": len(failed),
            "stderr_tail": error_tail,
            "note": (
                "Hypothesis generation is blocked until papers are found. After "
                f"{left} more call(s) that find none, the study continues without literature."
            ),
        }

    def propose_and_rank_hypotheses(topic: str, num_candidates: int = 6) -> dict:
        """Propose candidate hypotheses for ``topic``, critique and rank them,
        and write the ranked list to disk.

        Safe to call any time — it only produces a list for a human to
        review. Nothing downstream (case specs, experiments) happens from
        this call alone; that requires ``advance_with_approved_hypotheses``.
        """
        # Hypotheses are built on the study's own objective (the user's topic
        # file), not on however the model paraphrased it in this call — the
        # same rule the OED search tools follow.
        refusal = _impl_refusal("propose_and_rank_hypotheses")
        if refusal:
            return refusal
        topic = _effective_topic(topic)
        _ensure_routing(topic, "research")
        # Hypotheses already approved for this study: refuse to re-propose.
        # Without this, ANY later failure (a mesh gate that won't converge, a
        # comparator that won't bind) lets the manager "recover" by rewinding
        # to the first stage — re-running the whole propose/critique/rank
        # cycle, re-firing the human approval gate, and discarding an hour of
        # downstream work. A downstream failure is never evidence that the
        # approved hypotheses were wrong; it has to be fixed where it happened.
        already_approved = _read_json(out_dir / "hypotheses_approved.json") or {}
        approved_list = already_approved.get("approved_hypotheses") or []
        if approved_list:
            return {
                "already_approved": True,
                "approved_count": len(approved_list),
                "approved_candidate_ids": [
                    str(h.get("candidate_id", "")) for h in approved_list if isinstance(h, dict)
                ],
                "path": str(out_dir / "hypotheses_approved.json"),
                "note": (
                    "This study already has approved hypotheses, so they were NOT regenerated. "
                    "Re-proposing would restart the study and throw away the requirements, mesh "
                    "gate and search state built on them. If a later stage is failing, fix that "
                    "stage — do not return here."
                ),
            }
        literature = _read_json(out_dir / "lit.json")
        # fetch_literature gave up after its failure limit: go on without papers.
        attempt_log = _read_json(out_dir / "literature_attempts.json") or {}
        literature_skipped = bool(attempt_log.get("skipped"))
        if not literature_skipped and (not isinstance(literature, list) or not literature):
            return {
                "error": "Blocked: lit.json is missing or empty; hypotheses cannot be literature-grounded.",
                "path": str(out_dir / "lit.json"),
                "note": (
                    f"Call fetch_literature. After {_LIT_MAX_FAILED_FETCHES} calls that find no "
                    "papers, the study continues without literature."
                ),
            }
        # No check that ``topic`` matches the wording fetch_literature was
        # called with. It compared the two strings exactly, and models phrase
        # the question differently between calls: on 2026-09-11 codex, glm and
        # llama were all refused with 20 relevant papers on disk — two re-ran
        # the search, and llama skipped the hypothesis step altogether.
        result = run_propose_critique_rank(
            settings,
            topic,
            num_candidates=max(1, min(num_candidates, settings.hypothesis_num_candidates)),
            literature_records=literature if isinstance(literature, list) and not literature_skipped else [],
            require_literature=not literature_skipped,
            case_context=_starter_case_context(out_dir, settings.openfoam_path),
            study_mode=_study_mode_value(),
            prescribed=_prescribed_study(topic),
        )
        if literature_skipped:
            result["literature_skipped"] = True
        attempts_path = out_dir / "hypothesis_attempts.json"
        attempt = int((_read_json(attempts_path) or {}).get("attempts", 0) or 0) + 1
        _write_json(attempts_path, {"attempts": attempt, "max_attempts": _HYPOTHESIS_MAX_ATTEMPTS})
        # Nothing passed review in the final round: go on with that round's
        # ideas rather than stopping. With no ranked idea, approval can never
        # succeed, and the study had no other way forward --
        # experiments_for_paper/qwen_27b_nothink/palmo proposed four rounds,
        # passed none, and retried approval 99 times until its context
        # overflowed. The kept ideas carry their review issues, so whoever
        # approves them sees why they did not pass.
        kept_after_final_attempt = False
        if not result["ranked_hypotheses"] and attempt >= _HYPOTHESIS_MAX_ATTEMPTS and result.get("rejected"):
            kept = list(result["rejected"])
            for position, candidate in enumerate(kept, start=1):
                issues = (candidate.get("critique") or {}).get("issues") or []
                candidate["rank"] = position
                candidate["kept_without_passing_review"] = True
                candidate["rank_rationale"] = (
                    "Kept after the final proposal attempt without passing review"
                    + (f": {str(issues[0])[:200]}" if issues else ".")
                )
            result["ranked_hypotheses"] = kept
            result["rejected"] = []
            result["kept_after_final_attempt"] = True
            kept_after_final_attempt = True
        _write_json(out_dir / "hypotheses_ranked.json", result)
        _update_study_state(topic=topic, current_stage="hypothesis")
        top = [
            {
                "candidate_id": c["candidate_id"],
                "objective": (c.get("idea", {}) or {}).get("objective", ""),
                "rank_rationale": c.get("rank_rationale", ""),
            }
            for c in result["ranked_hypotheses"][:5]
        ]
        payload = {
            "num_proposed": result["num_proposed"],
            "num_passed_critique": result["num_passed_critique"],
            "top_ranked": top,
            "path": str(out_dir / "hypotheses_ranked.json"),
            "attempt": attempt,
            "max_attempts": _HYPOTHESIS_MAX_ATTEMPTS,
        }
        if kept_after_final_attempt:
            payload["note"] = (
                f"No idea passed review in {attempt} attempts, so this last set is kept for approval "
                "with its review issues attached. Choose from top_ranked and call "
                "advance_with_approved_hypotheses."
            )
        elif not result["ranked_hypotheses"]:
            payload["review_issues"] = [
                f"{c.get('candidate_id')}: {str(((c.get('critique') or {}).get('issues') or ['no reason recorded'])[0])[:200]}"
                for c in (result.get("rejected") or [])[:3]
            ]
            payload["next_step"] = (
                f"No idea passed review on attempt {attempt} of {_HYPOTHESIS_MAX_ATTEMPTS}, so there is "
                "nothing to approve yet. Call propose_and_rank_hypotheses again. If the final attempt "
                "also has none, its ideas are kept for approval."
            )
        return payload

    def advance_with_approved_hypotheses(approved_candidate_ids: List[str], notes: str = "") -> dict:
        """Lock in which ranked hypotheses actually become experiments.

        This is the tool the CLI's approval gate reviews before it runs.
        Propose the top-ranked candidate_ids here, but expect a human to
        edit this list (or reject it outright) before it executes — that is
        the interrupt point. Nothing in the requirements/experiments stage
        will run without a ``hypotheses_approved.json`` on disk (enforced in
        ``run_case`` below, not just by instruction).
        """
        ranked = _read_json(out_dir / "hypotheses_ranked.json") or {}
        by_id = {c["candidate_id"]: c for c in ranked.get("ranked_hypotheses", [])}
        if not by_id:
            # The bare "choose a valid ID" refusal, with an empty list of valid
            # IDs, left no move but to guess: 99 guesses on
            # experiments_for_paper/qwen_27b_nothink/palmo.
            return {
                "error": "Approval rejected: no idea has passed review yet, so there is nothing to approve.",
                "next_step": (
                    "Call propose_and_rank_hypotheses again. If its final attempt also has no idea "
                    "that passes review, that last set of ideas is kept for approval."
                ),
            }
        unknown = [cid for cid in approved_candidate_ids if cid not in by_id]
        approved = [by_id[cid] for cid in approved_candidate_ids if cid in by_id]
        if unknown or not approved:
            return {
                "error": "Approval rejected: choose at least one valid ranked candidate ID.",
                "unknown_candidate_ids": [str(cid)[:60] for cid in unknown[:10]]
                + ([f"... and {len(unknown) - 10} more"] if len(unknown) > 10 else []),
                "valid_candidate_ids": list(by_id),
            }
        automatic = os.environ.get("CFD_SCIENTIST_HYPOTHESES_AUTO_APPROVED") == "1"
        approved_by = ("automatically, by the CLI's hypothesis gate: no human reviewed this approval, "
                       "whatever the notes say" if automatic else "a human, at the CLI's hypothesis gate")
        record = {
            "approved_candidate_ids": approved_candidate_ids,
            "approved_hypotheses": approved,
            "approved_by": approved_by,
            "notes": notes,
        }
        _write_json(out_dir / "hypotheses_approved.json", record)
        ranked["human_review"] = {
            "status": "auto_approved" if automatic else "approved",
            "approved_by": approved_by,
            "decision": approved_candidate_ids,
            "notes": notes,
        }
        _write_json(out_dir / "hypotheses_ranked.json", ranked)
        _write_checkpoint(
            "hypothesis_done",
            {"approved_candidate_ids": approved_candidate_ids, "approved_count": len(approved)},
        )
        _update_study_state(current_stage="hypothesis")
        return {"approved_count": len(approved), "path": str(out_dir / "hypotheses_approved.json")}

    def generate_case_requirements(regenerate_reason: str = "", case_ids: Optional[List[str]] = None,
                                   study_notes: str = "") -> dict:
        """Turn every approved hypothesis's experiments into validated,
        executable FoamAgent requirements and write requirements.json (same
        schema ``scripts/requirements.py`` produces: case_id,
        user_requirement_text, experiment_id, description, study_id).

        ``study_notes``: what the study has already fixed that the
        requirements must follow and that the approved hypotheses do not
        hold -- above all the nn-coupler's network (inputs and their exact
        definitions, normalisation, architecture, output mapping and bounds,
        the initial weight file and the options file), stated in full. Not
        how the framework applies edits or launches the case: written into a
        requirement as "rewrite the whole script if a patch fails, record
        pre- and post-installation hashes", it became a self-patching
        installer the run script ran at startup, and seven runs of a DAFoam
        training case stopped before their first evaluation
        (nn_airfoil_s814_20261026_1537, case_003). Files
        it names reach each case through run_case_native's given_files, so
        the requirements name them by file name only. The requirement writer
        sees only the hypotheses, the starter and these notes. Kept for later
        regenerations; pass new notes to replace them.

        Once requirements.json exists it is kept. To write it again -- the
        user's brief changed, or the requirements carry something the brief
        now contradicts -- pass ``regenerate_reason``: the old file is kept
        as a backup and every requirement is written afresh. Cases already
        run were run on the old text.

        To correct only some cases, pass their ids in ``case_ids`` with
        ``regenerate_reason``: only those requirements are written again, and
        every other one stays exactly as it is, so the cases already run on
        them stay valid.

        Uses ``HypothesisAgent.generate_validated_requirement`` — the existing,
        tested LLM validate/repair loop — one experiment at a time, rather
        than the plain-template synthesis ``scripts/requirements.py`` falls
        back to when no requirement text is already present.
        """
        refusal = _impl_refusal("generate_case_requirements")
        if refusal:
            return refusal
        approved = _read_json(out_dir / "hypotheses_approved.json")
        if not approved:
            return {"error": "Blocked: hypotheses_approved.json is missing — approve hypotheses first."}
        # Same rewind hazard as propose_and_rank_hypotheses, and worse here:
        # regenerating requirements changes user_requirement_text, which
        # run_mesh_gate matches byte for byte, so a re-derived set silently
        # invalidates an already-converged mesh gate.
        existing_reqs = _read_json(out_dir / "requirements.json")
        regenerate_reason = str(regenerate_reason or "").strip()
        # Only some cases: an NN case's requirement named a file that did not
        # exist when it was written, and the only way to change it rewrote all
        # six and made every finished case stale (nn_in_solver_demo_20261022_1129).
        only = sorted({str(c).strip() for c in (case_ids or []) if str(c).strip()})
        kept_reqs: Optional[List[Dict[str, Any]]] = None
        if only:
            if not (isinstance(existing_reqs, list) and existing_reqs and regenerate_reason):
                return {"error": "case_ids rewrites some cases of an existing requirements.json: pass "
                                 "regenerate_reason saying what those cases' requirements must change."}
            known = {str(r.get("case_id")) for r in existing_reqs if isinstance(r, dict)}
            unknown = [c for c in only if c not in known]
            if unknown:
                return {"error": f"case_ids not in requirements.json: {', '.join(unknown)}",
                        "case_ids": sorted(known)}
            kept_reqs = [r for r in existing_reqs if isinstance(r, dict)]
        if isinstance(existing_reqs, list) and existing_reqs and regenerate_reason:
            # Kept, not overwritten: a DAFoam study whose brief was corrected
            # could not regenerate at all, and its manager went reading the
            # framework's source for a way round (shelf_demo_dafoam_20261015_1318).
            backup = out_dir / f"requirements.before_regenerate_{time.strftime('%Y%m%d_%H%M%S')}.json"
            # Copied, not moved: the old file stays until new ones are
            # published. Moved, a regeneration that then failed left the study
            # with no requirements at all (shelf_demo_hystrath_20261022_1030).
            shutil.copy2(out_dir / "requirements.json", backup)
            with (out_dir / "requirements_regenerated.jsonl").open("a") as log:
                log.write(json.dumps({"at": _now(), "reason": regenerate_reason,
                                      "backup": str(backup), **({"case_ids": only} if only else {})}) + "\n")
            existing_reqs = None
        if isinstance(existing_reqs, list) and existing_reqs:
            return {
                "already_generated": True,
                "num_requirements": len(existing_reqs),
                "path": str(out_dir / "requirements.json"),
                "case_ids": [
                    str(r.get("case_id", "")) for r in existing_reqs if isinstance(r, dict)
                ],
                "note": (
                    "requirements.json already exists and was NOT regenerated. Read it and "
                    "use one of these entries verbatim. Regenerating would reword "
                    "user_requirement_text and invalidate any mesh gate already run against it. "
                    "If they must be written again (the brief changed), call this tool with "
                    "regenerate_reason='<why>'; the old file is kept as a backup."
                ),
            }
        ranked = _read_json(out_dir / "hypotheses_ranked.json") or {}
        topic = ranked.get("research_topic", "")

        from cfd_langgraph.agents.hypothesis_agent import HypothesisAgent
        from cfd_langgraph.prompts.loader import PromptLoader

        overlay_path = settings.knowledge_bundle_dir / "active_prompts.yaml"
        prompt_loader = PromptLoader(settings.prompts_path, overlay_path=overlay_path)
        agent = HypothesisAgent(settings.model, prompt_loader)

        requested_total = sum(
            len(((h.get("idea", {}) or {}).get("experiments", []) or []))
            for h in approved.get("approved_hypotheses", [])
            if isinstance(h, dict)
        )
        if requested_total > settings.workflow_max_experiments_total:
            return {
                "error": "Approved hypotheses exceed the configured total experiment limit.",
                "requested": requested_total,
                "limit": settings.workflow_max_experiments_total,
            }

        # One (index, idea, study_id, simulation) per experiment, built up front
        # so the generation below is a flat, independent work list.
        jobs: List[Dict[str, Any]] = []
        for h in approved.get("approved_hypotheses", []):
            idea = h.get("idea", {}) or {}
            study_id = idea.get("study_id") or h.get("candidate_id", "")
            for exp in idea.get("experiments", []) or []:
                index = len(jobs) + 1
                jobs.append(
                    {
                        "index": index,
                        "idea": idea,
                        "study_id": study_id,
                        "experiment": exp,
                        "simulation": {
                            "simulation_id": exp.get("experiment_id", f"exp_{index:03d}"),
                            "case_name": exp.get("name", ""),
                            "case_data": exp,
                            "parameter_value": exp.get("parameters", {}),
                            "description": exp.get("notes", ""),
                        },
                    }
                )

        def _case_map(study_id: str) -> str:
            """Where every case of a study runs, so a requirement can name the
            case whose results it uses."""
            lines = []
            for j in jobs:
                if j["study_id"] != study_id:
                    continue
                case_id = f"case_{j['index']:03d}"
                lines.append(f"{case_id} = experiment {j['simulation']['simulation_id']} "
                             f"({j['experiment'].get('name', '')}): runs in {out_dir / 'cases' / case_id}")
            return "\n".join(lines)

        def _one_requirement(job: Dict[str, Any], earlier: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
            experiment = job["experiment"]
            simulation = job["simulation"]
            started = time.monotonic()
            # Written one after another within a study, each seeing the ones
            # before it. Written at once, the six requirements of a DAFoam twin
            # study each invented their own true field (amplitudes 0.3, 0.4 and
            # 0.5, two different shapes) and their own folder for the truth
            # run's output (shelf_demo_dafoam_20261015_1318).
            earlier_text = ""
            if earlier:
                earlier_text = (
                    "Requirements already written for the other experiments of this study. Every "
                    "definition this experiment shares with them -- a true or reference field, a "
                    "parameter, a data set -- must be stated exactly as they state it. Where this "
                    "experiment uses another experiment's results, name that case by its case id "
                    "and read them from that case's folder (listed in the experiment set above).\n\n"
                    + "\n\n".join(f"{e['case_id']} ({e['experiment_id']}):\n{e['user_requirement_text']}"
                                    for e in earlier))
            result = agent.generate_validated_requirement(
                idea=job["idea"], simulation=simulation, run_topic=topic,
                case_context=case_context,
                validator_context=validator_context,
                all_experiment_ideas="The cases of this study and where each one runs:\n" + _case_map(job["study_id"]),
                previous_requirement=earlier_text,
            )
            print(
                f"  [requirements] {job['index']}/{len(jobs)} {simulation['simulation_id']} "
                f"({time.monotonic() - started:.0f}s)"
                + ("" if result.get("valid", False) else "  INVALID"),
                flush=True,
            )
            entry = {
                "case_id": f"case_{job['index']:03d}",
                "user_requirement_text": result["requirement"],
                "experiment_id": simulation["simulation_id"],
                "description": experiment.get("notes", "") or experiment.get("name", ""),
                "study_id": job["study_id"],
                "requirement_valid": result.get("valid", False),
            }
            # What the checker objected to, kept with the requirement. A
            # flagged requirement is still run (see below), so whoever runs it
            # needs to know what is wrong with it. Only the verdict used to be
            # kept: on qwen_27b_nothink/cavity_r8, case_002's requirement named
            # Re = 100, 400 and 1000 at once, the case was written for 1000,
            # and the case-runner found that out only after the run.
            if not entry["requirement_valid"]:
                issues = (result.get("final_verdict") or {}).get("issues") or []
                entry["requirement_issues"] = [str(i) for i in issues][:8]
                # Every round's objections, not only the last: with only the
                # final verdict kept, nothing showed what the repair rounds had
                # been asked to change (nn_airfoil_s814_20261026_1450).
                entry["requirement_check_rounds"] = [
                    [str(i) for i in ((h.get("verdict") or {}).get("issues") or [])][:8]
                    for h in result.get("history") or []]
            return entry

        # These calls are independent — each turns one experiment into one
        # requirement and reads nothing the others write. Serially they were a
        # silent ~50-minute block for 17 experiments, indistinguishable from a
        # hang, and one dropped connection lost the whole batch. Measured at
        # both low and high reasoning effort: the cost is the number of calls,
        # not the depth of any one of them.
        case_context = _starter_case_context(out_dir, settings.openfoam_path)
        # The validator judges whether the case is writable and runnable, so it
        # sees the physical setup only — not how the result will be scored.
        validator_context = _starter_case_context(
            out_dir, settings.openfoam_path, include_scoring=False
        )
        if not case_context:
            print("  [requirements] WARNING: no starter_understanding.json — "
                  "requirements will be written blind", flush=True)
        # Why they are written again goes to the writer and the checker. Kept
        # only in a log, it changed nothing: six regenerations of a DAFoam
        # study came back with the same stale reference folder and field
        # handling the manager had asked to be corrected
        # (shelf_demo_dafoam_20261015_1318).
        # Every earlier reason too, not only this one: a hyStrath study's second
        # regeneration set the DSMC time step to the validated 5e-7 s, its third
        # reason did not repeat it, and the writer went back to an assumed
        # 1e-7 s (shelf_demo_hystrath_20261022_1030).
        reasons: List[str] = []
        regen_log = out_dir / "requirements_regenerated.jsonl"
        if regen_log.is_file():
            for line in regen_log.read_text(errors="ignore").splitlines():
                try:
                    entry = json.loads(line)
                    earlier = str(entry.get("reason") or "").strip()
                    if earlier and entry.get("case_ids"):
                        earlier = f"(for {', '.join(entry['case_ids'])} only) {earlier}"
                except (ValueError, AttributeError, TypeError):
                    continue
                if earlier and earlier not in reasons:
                    reasons.append(earlier)
        current = f"(for {', '.join(only)} only) {regenerate_reason}" if only else regenerate_reason
        if current and current not in reasons:
            reasons.append(current)
        if reasons:
            correction = ("\n\nTHESE REQUIREMENTS ARE BEING WRITTEN AGAIN. The study's earlier "
                          "requirements were set aside for these reasons, oldest first; the new ones "
                          "must resolve all of them, and where two disagree the later one holds:\n"
                          + "\n".join(f"{i}. {r}" for i, r in enumerate(reasons, 1)))
            case_context = (case_context or "") + correction
            validator_context = (validator_context or "") + correction
        to_write = [j for j in jobs if not only or f"case_{j['index']:03d}" in only]
        # The mesh each case already runs on: written again from the starter's
        # description, two hy2Foam requirements gave the starter's native
        # domain (x -0.34 to 0.75 m) while the mesh gate had built the study's
        # (x -0.75 to 1 m), and every run of them was then rejected for a
        # geometry mismatch (shelf_demo_hystrath_20261022_1030, case_001, case_005).
        meshes = []
        for job in to_write:
            cid = f"case_{job['index']:03d}"
            if (out_dir / "cases" / cid / "constant" / "polyMesh").is_dir():
                try:
                    meshes.append(f"{cid}: {foam_native.loop.mesh_summary(out_dir / 'cases' / cid)}")
                except Exception:  # noqa: BLE001 - the summary is context, never required
                    continue
        if meshes:
            mesh_note = ("\n\nTHE MESH EACH OF THESE CASES ALREADY RUNS ON (selected by the mesh gate; "
                         "no case changes it). Describe each case's geometry, domain extents and cell "
                         "counts as its mesh is, even where a starter's description differs:\n"
                         + "\n".join(meshes))
            case_context = (case_context or "") + mesh_note
            validator_context = (validator_context or "") + mesh_note
        docs = _starter_docs(out_dir)
        if docs:
            docs_note = ("\n\nTHE STARTER'S OWN DOCUMENTATION (how its cases are run, the settings they "
                         "need and why, how long a solve must run, its measured baselines). A "
                         "requirement follows it wherever it does not state otherwise, and takes run "
                         "lengths, settings and baseline values from it, never invents them:\n" + docs)
            case_context = (case_context or "") + docs_note
            validator_context = (validator_context or "") + docs_note
        # What the study fixed outside the hypotheses. The nn-coupler had chosen
        # a 3-8-8-1 network with a symmetry-breaking initial weight file; the
        # requirements, written from the hypotheses alone, asked for one hidden
        # layer of 10 neurons started from all-zero weights, which no gradient
        # can move (nn_airfoil_s814_20261026_1450).
        notes_file = out_dir / "requirements_study_notes.txt"
        study_notes = str(study_notes or "").strip()
        # Notes passed replace the ones before, which are kept and handed back:
        # replaced silently, a note that held a case's checks to the evidence
        # present was dropped by the next regeneration, and the case went back
        # to demanding a value no record stored (nn_airfoil_s814_20261026_1537,
        # case_003).
        replaced_notes = ""
        if study_notes and notes_file.is_file():
            replaced_notes = notes_file.read_text(errors="ignore").strip()
            if replaced_notes and replaced_notes != study_notes:
                with (out_dir / "requirements_study_notes_history.txt").open("a") as fh:
                    fh.write(f"--- replaced {time.strftime('%Y-%m-%d %H:%M')} ---\n{replaced_notes}\n")
            else:
                replaced_notes = ""
        if study_notes:
            notes_file.write_text(study_notes + "\n")
        elif notes_file.is_file():
            study_notes = notes_file.read_text(errors="ignore").strip()
        if study_notes:
            notes_note = ("\n\nWHAT THIS STUDY HAS ALREADY FIXED (from its own earlier steps; every "
                          "requirement uses these exactly, and where a hypothesis says otherwise these "
                          "win; a file they name is given to the case, so a requirement names it by "
                          "its file name only, never by folder or path, except a file of an earlier "
                          "attempt, which it names by its full path under previous_attempts/: files of "
                          "the same name sit in many attempts, and named by its name alone a training "
                          "checkpoint was looked for in the wrong one (nn_airfoil_s814_20261026_1537, "
                          "case_003). What they say about how the "
                          "framework writes, edits or launches the case -- how edits are applied, "
                          "patches or whole-file rewrites, hashes of edits, which wrapper runs it -- is "
                          "the framework's business and goes into no requirement: a requirement states "
                          "what the case solves, sets, runs and produces):\n" + study_notes)
            case_context = (case_context or "") + notes_note
            validator_context = (validator_context or "") + notes_note
        studies: Dict[str, List[Dict[str, Any]]] = {}
        for job in to_write:
            studies.setdefault(job["study_id"], []).append(job)
        print(f"  [requirements] generating {len(to_write)} requirements ({len(studies)} "
              "stud(ies) at once, each study's in order)...", flush=True)
        started_all = time.monotonic()
        out: List[Dict[str, Any]] = []

        def _one_study(study_jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            written: List[Dict[str, Any]] = []
            for job in study_jobs:
                written.append(_one_requirement(job, written))
            return written

        if jobs:
            with ThreadPoolExecutor(max_workers=min(8, len(studies))) as pool:
                # Each study is written in a copy of this tool's context, so its
                # model calls are filed under this tool, not the manager.
                # Ordered by case_id afterwards, not by completion: case_001..N
                # must stay stable, because run_mesh_gate matches
                # user_requirement_text byte for byte.
                futures = [pool.submit(contextvars.copy_context().run, _one_study, study_jobs)
                           for study_jobs in studies.values()]
                out = sorted((e for future in futures for e in future.result()),
                             key=lambda r: r["case_id"])
        print(
            f"  [requirements] {len(out)} generated in {time.monotonic() - started_all:.0f}s",
            flush=True,
        )
        # Publish what passed; exclude and report what did not.
        #
        # This used to be all-or-nothing, which made 16-of-17 indistinguishable
        # from 0-of-17: nothing was written, and the manager regenerated all 17
        # again — ten minutes a cycle, indefinitely. That outcome survives any
        # improvement to the generator, because these are N independent
        # non-deterministic verdicts in series and one will eventually drop.
        #
        # Excluding a requirement is safe in a way that publishing a bad one is
        # not: a case that is never written cannot run wrong. Nothing
        # downstream needs the full set — the mesh gate uses one representative
        # requirement, and an open-ended-discovery run replaces per-case
        # launches with the search loop entirely. Publishing zero, by contrast,
        # stops the study dead.
        # Every requirement is published, including ones the validator never
        # signed off. It used to exclude them, and hard-fail the stage when
        # none passed -- which makes the study's survival depend on a verdict
        # measured to be unreliable: on the approved hypothesis of
        # runs/ph_codex_20260902_1806 the validator returned 13 issues and then
        # "valid" on IDENTICAL text, with its issue count going 10 -> 4 -> 13
        # across rounds. With one approved hypothesis there is one requirement,
        # so a single unlucky verdict ended the whole run.
        #
        # The repair loop still runs its full four rounds, so what is published
        # is the best text the loop could produce. `requirement_valid` records
        # the honest verdict for anything downstream that wants it.
        if kept_reqs is not None:
            # The cases not named keep their entries exactly as they were.
            rewritten = {r["case_id"]: r for r in out}
            out = [rewritten.get(str(r.get("case_id")), r) for r in kept_reqs]
        valid = [r for r in out if r.get("requirement_valid")]
        invalid = [r for r in out if not r.get("requirement_valid")]
        draft_path = out_dir / "requirements_draft.json"
        if invalid:
            _write_json(draft_path, out)
        req_path = out_dir / "requirements.json"
        _write_json(req_path, out)
        _write_checkpoint(
            "requirements_done",
            {"path": str(req_path), "num_requirements": len(out), "num_unvalidated": len(invalid)},
        )
        _update_study_state(current_stage="requirements")
        result: Dict[str, Any] = {"num_requirements": len(out), "path": str(req_path)}
        if replaced_notes:
            result["replaced_study_notes"] = replaced_notes
            result["replaced_study_notes_note"] = (
                "The study_notes passed replaced these, which the requirements no longer follow. "
                "If any of them still holds, pass it again together with the new notes. Earlier "
                "notes are in requirements_study_notes_history.txt.")
        if invalid:
            print(
                f"  [requirements] published {len(out)}/{len(out)}; "
                f"{len(invalid)} did not pass validation and were published anyway: "
                f"{', '.join(r['case_id'] for r in invalid)}",
                flush=True,
            )
            result["unvalidated_case_ids"] = [r["case_id"] for r in invalid]
            result["unvalidated_reason"] = (
                "These exhausted the repair loop without a passing verdict and were "
                "published as-is, because the validator is not reliable enough to drop "
                "work on. Do NOT regenerate requirements to 'fix' them — regenerating "
                "rewords every user_requirement_text and invalidates any mesh gate "
                "already run. Pass each case's checker issues on to whoever runs it; "
                "run_case_native also returns them and accepts a clarification."
            )
            result["unvalidated_issues"] = {
                r["case_id"]: r.get("requirement_issues", [])[:3] for r in invalid
            }
            result["draft_path"] = str(draft_path)
        return result

    def run_mesh_gate(
        physics_group: str,
        requirement_text: str = "",
        topic: str = "",
        metrics: Optional[List[str]] = None,
        max_refine_levels: int = 5,
        case_id: str = "",
        override_validation: bool = False,
        starter_case: str = "",
        mesh_as_given_quote: str = "",
    ) -> dict:
        """Baseline -> refine chain until the solution stops changing.

        Only when the user's brief itself says not to check mesh independence:
        put that sentence of the brief, copied exactly, in
        ``mesh_as_given_quote``. The starter case's mesh is then checked with
        checkMesh, not solved, and used for every case of the group, with no
        refinement; the study must report that mesh independence was not
        checked. A quote that is not in the brief is refused.

        A requirement that failed validation is refused while a validated one
        exists. Set ``override_validation`` only when this requirement covers a
        condition that no validated requirement covers.

        The baseline is a copy of a case in the starter folder.
        ``starter_case`` names the one this group's cases are built from (its
        folder, relative to the starter folder) -- the case that runs this
        group's solver and condition. It is required when the starter lists
        several cases; without it a starter with one listed case uses that one.

        The mesh is checked at the condition of the requirement this is called
        with (``case_id``). When that requirement sets the starter case to
        another condition that changes the scales the mesh must resolve (a
        density or pressure, a Reynolds, Mach or Knudsen number, a velocity,
        the body's size), the baseline is the starter case set to that
        condition, and its mesh, domain and time step may be sized for it; the
        refinement starts from there. A mesh checked at one condition is
        checked for cases at that condition: cases at a condition that changes
        those scales belong in a group of their own. Groups built from the same
        case at the same condition share one gate: a later call reuses the
        selection the first one made.

        Each level is judged twice. A reviewer looks at the flow figures and
        monitored histories and decides whether the solution is physically
        plausible and adequately resolved, and if not, where to refine. The
        parent/child pair is compared on solution-only quantities (never
        against reference data) plus the settled statistics of the monitored
        histories. A level is selected only when the pair has settled and both
        levels pass review. With ``case_id`` the requirement is read from
        requirements.json and ``requirement_text`` is not used; the gate takes
        no other instructions.
        """
        seed, why_no_seed = _gate_seed(_starter_base_cases(), starter_case)
        if why_no_seed:
            return {"error": why_no_seed, "physics_group": physics_group}
        waiting, retried = _starter_needs_solver(seed)
        if waiting:
            return {"error": waiting, "physics_group": physics_group}
        if retried:
            # Tried again and now runs: a ported copy, if one was made, is the seed.
            seed, why_no_seed = _gate_seed(_starter_base_cases(), starter_case)
            if why_no_seed:
                return {"error": why_no_seed, "physics_group": physics_group}
        # Known before the lock, so groups at different conditions of one
        # starter case are not made to wait for each other. A group already
        # converged returns its selection without being asked again.
        done = _read_json(out_dir / "mesh_gate" / _safe_variant_slug(physics_group, "default")
                          / "selected_mesh_spec.json") or {}
        condition = ([] if done.get("converged")
                     else _gate_condition(physics_group, seed, case_id, requirement_text, mesh_as_given_quote))
        key = _case_fingerprint(seed) if seed is not None else f"group:{physics_group}"
        if condition:
            key += "|" + json.dumps(_condition_key(condition))
        with _gate_seed_lock(key):
            result = _run_mesh_gate(physics_group, requirement_text, topic, metrics, max_refine_levels,
                                    case_id, override_validation, starter_case, mesh_as_given_quote,
                                    condition=condition)
        # Said, not dropped in silence: a manager wrote "finalize from the
        # completed levels only, do not rebuild refined_3" as requirement_text
        # with a case_id, and the gate built refined_3 again
        # (shelf_demo_hystrath_20261022_1030, dsmcfoamplus_knD_0p01).
        canonical = _canonical_requirement(_safe_variant_slug(case_id, "case"))[0] if str(case_id or "").strip() else ""
        if (isinstance(result, dict) and canonical and str(requirement_text or "").strip()
                and str(requirement_text).strip() != str(canonical).strip()):
            result["requirement_text_not_used"] = (
                "requirement_text was not used: case_id selects the approved requirement, and the "
                "gate built and judged its levels against that. The gate takes no other instructions: "
                "it refines until a parent/child pair settles and both levels pass review, or until "
                "a level is stopped as too costly for the per-run cap.")
        return result

    def _run_mesh_gate(
        physics_group: str,
        requirement_text: str,
        topic: str,
        metrics: Optional[List[str]],
        max_refine_levels: int,
        case_id: str,
        override_validation: bool,
        starter_case: str,
        mesh_as_given_quote: str = "",
        condition: Optional[List[Dict[str, str]]] = None,
    ) -> dict:
        condition = list(condition or [])
        refusal = _impl_refusal("run_mesh_gate")
        if refusal:
            return refusal
        # Skipping the refinement chain is the user's call, never the model's:
        # the sentence asking for it must be in the user's own brief.
        mesh_as_given = False
        if str(mesh_as_given_quote or "").strip():
            # Compared word for word, ignoring case and punctuation: a quote
            # copied with ";" for the brief's ":" was refused six times.
            def _words(text: str) -> str:
                return " ".join("".join(c if c.isalnum() else " " for c in text.casefold()).split())
            quote, brief = _words(str(mesh_as_given_quote)), _words(_user_prompt())
            if len(quote.split()) < 5 or f" {quote} " not in f" {brief} ":
                return {
                    "error": ("mesh_as_given_quote is not a sentence of the user's brief, copied "
                              "exactly. The mesh is used as given only when the user's brief asks "
                              "for that; otherwise run the gate without this argument."),
                    "physics_group": physics_group,
                }
            mesh_as_given = True
        from cfd_langgraph import mesh_assessment, wall_resolution
        from cfd_langgraph.foam_native.loop import refine_budget
        from cfd_langgraph.llm.factory import create_langchain_llm

        physics_group = _safe_variant_slug(physics_group, "default")
        # Already converged for this group: return the existing selection
        # instead of running the whole baseline+refinement chain again. A
        # mesh gate is hours of OpenFOAM, and without this the tool had no
        # memory at all — a manager that re-called it (after a rejected
        # requirement text, a resume, or simply losing track) would silently
        # redo, or spin retrying, work that was already finished and
        # checkpointed.
        existing_spec = _read_json(out_dir / "mesh_gate" / physics_group / "selected_mesh_spec.json") or {}
        if existing_spec.get("converged") and Path(str(existing_spec.get("selected_level", ""))).is_dir():
            # A selection made before the rule picked the finer level of a
            # settled pair when the coarser one's own review found it not
            # adequate is brought up to that rule from the recorded reviews,
            # without running anything: called again, a DSMC gate returned the
            # cached baseline its review had called too coarse, and the manager
            # was left to build a whole new group (shelf_demo_hystrath_20261022_1030).
            reselected = ""
            group_dir = out_dir / "mesh_gate" / physics_group
            selected_name = Path(str(existing_spec["selected_level"])).name
            reviews = existing_spec.get("reviews") or {}
            parent_review = reviews.get(selected_name) or {}
            parent_ok = all(parent_review.get(k) for k in
                            ("physically_plausible", "numerically_adequate", "statistically_settled"))
            from_rest = not (existing_spec.get("start_decision") or {}).get("from_settled_state")
            for pair in existing_spec.get("pair_comparisons") or []:
                child = str(pair.get("child") or "")
                if (parent_review and not parent_ok and pair.get("parent") == selected_name
                        and pair.get("converged") and pair.get("reviews_pass") and child
                        and (group_dir / child).is_dir()):
                    if not from_rest:
                        existing_spec["selection_note"] = (
                            f"{selected_name} was selected under an older rule although its review found it "
                            f"not adequate; {child}, the finer level of that settled pair, would be selected "
                            "now. Runs start from this group's settled flow, which was built on the old "
                            "level, so the selection is left as it is: a new gate is needed to change it.")
                        break
                    from cfd_langgraph import mesh_assessment

                    new_level = group_dir / child
                    start_case = group_dir / "start_case"
                    decision = mesh_assessment.StartDecision(
                        False, reason=f"from rest, as for {selected_name}; re-selected {child} from the "
                                      "recorded reviews")
                    mesh_assessment.make_start_case(new_level, start_case, decision,
                                                    env=case_env(settings.openfoam_path, new_level))
                    existing_spec.update({
                        "selected_level": str(new_level), "start_case": str(start_case),
                        "start_decision": asdict(decision), "baseline_case": str(new_level),
                        "reselected_from": str(group_dir / selected_name),
                    })
                    _write_json(group_dir / "selected_mesh_spec.json", existing_spec)
                    aggregate = _read_json(out_dir / "selected_mesh_spec.json") or {}
                    if isinstance(aggregate, dict) and isinstance(aggregate.get("groups"), dict):
                        aggregate["groups"][physics_group] = existing_spec
                        _write_json(out_dir / "selected_mesh_spec.json", aggregate)
                    reselected = (f"Re-selected {child} in place of {selected_name}: the pair had settled, "
                                  f"and {selected_name}'s own review found it not adequate. Cases of this "
                                  "group now run on the finer level.")
                    print(f"[mesh-gate] {physics_group}: {reselected}", flush=True)
                    break
            return {
                **existing_spec,
                "physics_group": physics_group,
                "already_converged": True,
                "note": (
                    "This physics group's mesh gate already converged; returning the existing "
                    "selection rather than re-running it. Proceed to the next step."
                    + (f" {reselected}" if reselected else "")
                ),
            }

        requirements = _read_json(out_dir / "requirements.json") or []
        approved = [item for item in requirements if isinstance(item, dict)] if isinstance(requirements, list) else []
        approved_texts = {str(item.get("user_requirement_text", "") or "").strip() for item in approved}
        # A case_id names the approved requirement exactly; it is the way to
        # call this. Copying the requirement text back is still accepted.
        if str(case_id or "").strip():
            requirement_text, id_error = _canonical_requirement(_safe_variant_slug(case_id, "case"))
            if id_error:
                return {"error": id_error, "physics_group": physics_group}
            # The gate's baseline is built from this one requirement, so it
            # must be one the validator passed when any did. On
            # qwen_retest_20261005/cavity_r10 the gate ran on a requirement
            # flagged for bundling three Reynolds numbers into one case; the
            # baseline became nine sub-cases in one folder and never solved,
            # while a validated single-case requirement sat unused.
            flagged, issues = _requirement_issues(_safe_variant_slug(case_id, "case"))
            validated = [str(item.get("case_id", "")) for item in approved
                         if not _requirement_issues(str(item.get("case_id", "")))[0]]
            if flagged and validated and not override_validation:
                return {
                    "error": (
                        f"case_id {case_id!r} did not pass requirement validation, and the mesh gate "
                        "builds its baseline from it. Call again with a validated case_id: "
                        f"{validated}. If this requirement covers a condition none of those covers, "
                        "call again with override_validation=True."
                    ),
                    "requirement_issues": issues[:3],
                    "validated_case_ids": validated,
                    "physics_group": physics_group,
                }
        if not str(requirement_text or "").strip() or str(requirement_text).strip() not in approved_texts:
            # Say exactly how to satisfy this, or the model retries the same
            # paraphrase indefinitely — the text must match an approved entry
            # byte for byte, which is not guessable from a generic refusal.
            return {
                "error": (
                    "Name the approved requirement by its case_id: call run_mesh_gate again "
                    f"with case_id set to one of {[str(item.get('case_id', '')) for item in approved]} "
                    "(the text is then read from requirements.json; requirement_text is not needed)."
                ),
                "physics_group": physics_group,
                "requirements_path": str(out_dir / "requirements.json"),
                "available_case_ids": [str(item.get("case_id", "")) for item in approved],
            }
        # What the level reviews judge each level against; set below once the
        # gate knows whether its levels are copies of the starter's case.
        review_description = requirement_text
        llm = create_langchain_llm(model=settings.model, temperature=0.0)
        # Caller-supplied metrics win; otherwise read the study rather than
        # falling back to a fixed list that has nothing to do with it.
        requested = [str(m).strip() for m in (metrics or []) if str(m).strip()]
        metric_specs = _study_metrics(out_dir, foam_llm())
        if requested:
            by_name = {str(m.get("name")): m for m in metric_specs if m.get("name")}
            metric_specs = [by_name.get(n, {"name": n}) for n in requested]
        if not any(m.get("name") for m in metric_specs):
            return {
                "error": (
                    "Cannot run a mesh gate without knowing which quantities to judge it on. "
                    "Pass metrics=[...] naming the quantities this study is scored on."
                ),
                "physics_group": physics_group,
            }
        mesh_dir = out_dir / "mesh_gate" / physics_group
        mesh_dir.mkdir(parents=True, exist_ok=True)
        assessments: Dict[str, Optional[Any]] = {}
        rendered: Dict[str, List[Path]] = {}
        missing_by_pair: Dict[str, Dict[str, Any]] = {}

        def _assess(case_dir: Path, earlier: List[Path], extensions: int = 0,
                    finer: str = "") -> Optional[Any]:
            """Review one level's flow figures and histories against the coarser
            levels before it; cached per level. A transient level whose
            histories have not settled is run longer on the same mesh and
            reviewed again, up to twice. ``finer`` reviews it again, told of a
            finer level run since."""
            if case_dir.name in assessments and not finer:
                return assessments[case_dir.name]
            try:
                images = mesh_assessment.render_level(case_dir, mesh_dir / "assessment" / case_dir.name)
            except Exception as exc:  # noqa: BLE001
                print(f"[mesh-gate] could not render {case_dir.name}: {exc}", flush=True)
                images = []
            rendered[case_dir.name] = images
            previous = rendered.get(earlier[-1].name, []) if earlier else []
            try:
                wall = wall_resolution.measure(case_dir)
            except Exception:  # noqa: BLE001
                wall = None
            measured_values = _read_json(mesh_dir / "level_values.json") or {}
            measured = {
                lvl.name: {k: v for k, v in ((measured_values.get(str(lvl)) or {}).get("qoi") or {}).items()
                           if k in mesh_metrics}
                for lvl in [*earlier, case_dir]
            }
            verdict = mesh_assessment.assess_level(
                llm, case_dir, case_description=review_description, images=images,
                stats=mesh_assessment.history_statistics(case_dir), wall=wall,
                transient=mesh_assessment.is_transient(case_dir),
                earlier=earlier,
                earlier_images=[p for p in previous if "disturbed_region" in p.name][:3],
                measured=measured,
                finer=finer,
            )
            # Whether a steady solve converged is measured, not judged: a
            # reviewer called every level of a 1,000-iteration cavity "settled".
            steady_note = mesh_assessment.steady_unsettled(case_dir)
            if verdict is not None and steady_note:
                verdict.statistically_settled = False
                verdict.issues = [steady_note, *verdict.issues]
            # Both ways: a reviewer called SD7003's 100k level unsettled for Cl
            # moving 0.3% between window halves, inside what the measurement
            # accepts (sd7003_trial_3). Where the solve can be measured, the
            # measurement decides.
            elif (verdict is not None and not verdict.statistically_settled
                  and mesh_assessment.steady_change(case_dir) is not None):
                verdict.statistically_settled = True
                verdict.issues = [
                    "Settled by measurement: the velocity field or every monitored force history "
                    "holds within the gate tolerance; the reviewer's own reading of settling is "
                    "not used.", *verdict.issues]
            # A steady solve is run longer only if its trend says the runs
            # still allowed (each doubles it) would settle it; an oscillating
            # or stalled one goes to the next level instead.
            steady_stalled = bool(
                verdict is not None and steady_note and extensions < 2
                and not mesh_assessment.steady_will_settle(case_dir, 2.0 ** (2 - extensions)))
            if steady_stalled:
                verdict.issues = [
                    "Not run longer: the change between saved iterations is not shrinking fast "
                    "enough to settle within the iterations running longer would add, so this "
                    "steady solve is oscillating or stalled rather than converging slowly.",
                    *verdict.issues]
            # A transient level that records no histories cannot show it has
            # settled, however long it runs: the reviewer said so, and the gate
            # doubled a wave flume's run three times, 60 s to 480 s, for nothing
            # (shelf_demo_olaflow_20261011_1242). Its time averages are still
            # compared between levels, and only settled averages agree, so
            # settling is left to that comparison.
            # Nor a DSMC level, which the gate does not count as transient and
            # extended for the same missing histories (shelf_demo_hystrath_20261011_1602).
            no_histories = (verdict is not None and not verdict.statistically_settled
                            and not steady_note
                            and not mesh_assessment.history_statistics(case_dir))
            if no_histories:
                verdict.statistically_settled = True
                verdict.issues = [
                    "Settling not judged here: the case records no histories, so running longer "
                    "cannot show it; the comparison of time averages between levels decides it.",
                    *verdict.issues]
            assessments[case_dir.name] = verdict
            record = asdict(verdict) if verdict is not None else {"error": "review failed"}
            if verdict is not None:
                record["acceptable"] = verdict.acceptable
            _write_json(case_dir / "mesh_assessment.json", record)
            print(
                f"[mesh-gate] review {case_dir.name}: "
                + ("FAILED" if verdict is None else
                   f"acceptable={verdict.acceptable} settled={verdict.statistically_settled} "
                   f"— {verdict.reason[:300]}"),
                flush=True,
            )
            if (verdict is not None and not verdict.statistically_settled and extensions < 2
                    and not steady_stalled):
                extended = coordinator.run_case(
                    f"meshgate::{physics_group}",
                    lambda: foam_native.extend_run(case_dir, openfoam_path=settings.openfoam_path),
                )
                if extended.get("status") == "success":
                    assessments.pop(case_dir.name, None)
                    return _assess(case_dir, earlier, extensions + 1, finer)
            return verdict
        skip_keys = {"mesh_n_cells", "mesh_n_points", "pyvista_time_used", "Umag_mean", "Umag_max"}

        def _foam_marker(case_dir: Path) -> None:
            marker = case_dir / f"{case_dir.name}.foam"
            if not marker.exists():
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()

        def _level_key(case_dir: Path) -> str:
            """Identifies what a level's measured values depend on: its latest
            solved time, and which quantities are measured and how."""
            times = [float(p.name) for p in case_dir.iterdir() if p.is_dir() and re.fullmatch(r"[0-9.eE+-]+", p.name)
                     and p.name not in {"0"}] if case_dir.is_dir() else []
            spec = gate_spec_path.read_text(errors="ignore") if gate_spec_path.is_file() else ""
            digest = hashlib.sha256((spec + "|" + ",".join(mesh_metrics)).encode()).hexdigest()[:16]
            return f"{max(times) if times else 0}|{digest}"

        # Quantities that changed too much, whose size is then measured too, to
        # tell one that is zero for this flow (mesh_assessment.zero_quantities).
        scale_names: set = set()
        measure_errors: Dict[str, str] = {}  # label -> how its last measuring script failed

        def _measure_levels(cases: List[Path], label: str, prior: str = "") -> tuple[Dict[str, dict], bool]:
            """({case: values}, whether any case was measured now). Each level
            is measured once: its values are kept, keyed by its latest solved
            time and the quantity set, so comparing it with the next level does
            not measure it again. The extraction script is kept too and rerun on
            each new level. A level just measured returns everything the
            extractor said, its reasons for missing values included."""
            measure_errors.pop(label, None)
            values_path = mesh_dir / "level_values.json"
            values = _read_json(values_path) or {}
            # A prior failure means the measuring itself was wrong: every level
            # is measured again, by a new script rather than the cached one.
            pending = [c for c in cases
                       if prior or (values.get(str(c)) or {}).get("key") != _level_key(c)]
            pair_out = mesh_dir / f"mesh_analysis_{label}.json"
            spec_path = gate_spec_path
            digest = _level_key(cases[0]).split("|", 1)[1]
            if prior:
                (mesh_dir / f"gate_extractor_{digest}.py").unlink(missing_ok=True)
                for c in cases:
                    values.pop(str(c), None)
                _write_json(values_path, values)
            proc = None
            fresh: Dict[str, dict] = {}
            specs = _read_json(gate_spec_path) or []
            scaled = [mesh_assessment.scale_spec(m) for m in specs if m.get("name") in scale_names]
            if scaled:
                spec_path = mesh_dir / "gate_quantities_with_scale.json"
                _write_json(spec_path, specs + scaled)
            if pending:
                for c in pending:
                    _foam_marker(c)
                proc = _run_script(
                    [
                        "scripts/analyze.py",
                        "--cases", *[str(c) for c in pending],
                        "--metrics", ",".join([*mesh_metrics, *(m["name"] for m in scaled)]),
                        "--output", str(pair_out),
                        "--qoi-source", "llm_pyvista",
                        "--measure-only",
                        "--script-cache", str(mesh_dir / f"gate_extractor_{digest}.py"),
                        *(["--metric-spec", str(spec_path)] if spec_path.is_file() else []),
                        *(["--prior-failure", prior] if prior else []),
                    ],
                    timeout=3600,
                )
            else:
                print(f"[mesh-gate] {label}: both levels already measured; reusing their values", flush=True)
            # Surface what the extractor said. This was discarded, so three
            # separate failures in a row — a doubled script path, a missing
            # metric, an argparse typo that stopped analyze.py starting at all
            # — each presented identically as "the extractor returned nothing",
            # with the real reason sitting unread in a captured pipe.
            if proc is not None and proc.returncode != 0:
                measure_errors[label] = (proc.stderr or "")[-1500:]
                print(
                    f"[mesh-gate] analyze.py exited {proc.returncode} for {label}:\n"
                    f"{(proc.stderr or '')[-1500:]}",
                    flush=True,
                )
            elif proc is not None:
                err_text = proc.stderr or ""
                if "batch failed" in err_text:
                    # The reason follows the "batch failed" line; printing only
                    # matching lines dropped it.
                    measure_errors[label] = err_text[-1500:]
                    print(f"[mesh-gate] analyze.py: the measuring script failed:\n{err_text[-2500:]}",
                          flush=True)
                else:
                    for line in err_text.splitlines():
                        if "Traceback" in line or "Error" in line or "reused" in line:
                            print(f"[mesh-gate] analyze.py: {line[:300]}", flush=True)
            if pending:
                data = _read_json(pair_out) or {}
                m = data.get("metrics", []) if isinstance(data, dict) else []
                for i, c in enumerate(pending):
                    qoi = m[i].get("qoi", {}) if len(m) > i and isinstance(m[i], dict) else {}
                    fresh[str(c)] = qoi
                    if any(isinstance(qoi.get(k), (int, float)) for k in mesh_metrics):
                        values[str(c)] = {"key": _level_key(c), "qoi": qoi}
                _write_json(values_path, values)
            return ({str(c): dict(fresh.get(str(c)) or (values.get(str(c)) or {}).get("qoi") or {})
                     for c in cases}, bool(pending))

        def _pair_qois(case_a: Path, case_b: Path, label: str, prior: str = "",
                       rewrites: int = 0) -> tuple[dict, dict, dict]:
            by_case, pending = _measure_levels([case_a, case_b], label, prior)
            pair_out = mesh_dir / f"mesh_analysis_{label}.json"
            q_a, q_b = by_case[str(case_a)], by_case[str(case_b)]
            _write_json(pair_out, {"metrics": [{"case": str(case_a), "qoi": q_a}, {"case": str(case_b), "qoi": q_b}]})
            # Settled statistics of the monitored histories: a transient
            # solution is compared on its mean, fluctuation and dominant
            # frequency, not on one instant.
            # Only the quantities the gate chose, plus the history statistics,
            # are compared: extras the extractor adds on its own are read at a
            # single instant, which in a transient flow depends on the phase
            # the run stopped at rather than on the mesh.
            q_a = {k: v for k, v in q_a.items() if k in mesh_metrics or k.startswith(tuple(f"{m}__" for m in mesh_metrics))}
            q_b = {k: v for k, v in q_b.items() if k in mesh_metrics or k.startswith(tuple(f"{m}__" for m in mesh_metrics))}
            # A steady solve is compared on means only: the spread and frequency
            # of its iteration histories are convergence noise, not flow. The
            # quantity review usually drops them, but not always: SD7003's
            # settled 60k and 135k levels failed on Cm fluctuation 2.4e-6 ->
            # 3.0e-5 (1115%) (sd7003_trial_3).
            for case_dir, q in ((case_a, q_a), (case_b, q_b)):
                q.update({k: v for k, v in mesh_assessment.history_quantities(
                    mesh_assessment.history_statistics(case_dir)).items()
                    if not mesh_assessment.is_history_dropped(k, history_dropped)
                    and (transient_case or k.endswith(".mean"))})
            common = [
                k for k in q_a
                if k in q_b and k not in skip_keys and not k.endswith("__scale")
                and isinstance(q_a.get(k), (int, float)) and isinstance(q_b.get(k), (int, float))
                and math.isfinite(float(q_a[k])) and math.isfinite(float(q_b[k]))
            ]
            # A QoI the extractor could not compute comes back as 0.0 rather
            # than null (measured: y_plus, despite the case's own yPlus.dat
            # holding real data). Zero on BOTH meshes then scores as a
            # flawless "0.00% change" and votes for convergence while
            # carrying no information at all — the mesh-gate equivalent of
            # declaring a winner by comparing a number to itself.
            uninformative = [
                k for k in common
                if abs(float(q_a[k])) < 1e-12 and abs(float(q_b[k])) < 1e-12
            ]
            common = [k for k in common if k not in uninformative]
            if uninformative:
                print(
                    f"[mesh-gate] ignoring QoIs that are zero on both meshes "
                    f"(no mesh-sensitivity information): {sorted(uninformative)}",
                    flush=True,
                )
            # Different quantities that read the same number on both levels were
            # measured the same way: on qwen_retest_20261005/cavity_r13 a kernel
            # average over the whole cavity stood in for three point values, and
            # all three read -0.000141 on one mesh and -0.0000853 on the next.
            same_value: Dict[tuple, List[str]] = {}
            for k in common:
                if k in mesh_metrics:
                    same_value.setdefault((float(q_a[k]), float(q_b[k])), []).append(k)
            duplicated = [names for names in same_value.values() if len(names) > 1]
            if duplicated and not prior:
                print(f"[mesh-gate] {label}: different quantities came back identical on both levels "
                      f"{duplicated}; writing the extractor again", flush=True)
                return _pair_qois(case_a, case_b, label, rewrites=rewrites + 1, prior=(
                    "An earlier script returned the identical value for different quantities on both "
                    "meshes, so it did not compute them as defined: " + "; ".join(
                        f"{', '.join(names)} all read {float(q_a[names[0]]):.6g} and {float(q_b[names[0]]):.6g}"
                        for names in duplicated)
                    + ". Compute each definition on its own; take values at points or along lines with "
                    "foam_load.sample_points / sample_line."))
            # A requested metric that never arrived is a hard stop, not a
            # footnote. The study names the quantity it is judged on; declaring
            # mesh independence in some *other* quantity produces a mesh that is
            # converged in something nobody asked about, and every candidate in
            # the search is then scored on it. Measured: a study specifying
            # "use only Cf" had Cf come back null and the gate judged on
            # centreline velocity instead, announcing it in one scrolling log
            # line.
            missing = [m for m in mesh_metrics if m not in common]
            if missing:
                available = sorted(k for k in (set(q_a) & set(q_b)) if not k.endswith("__why_null"))
                # The extractor says why it produced nothing in
                # "<metric>__why_null"; that sentence is the diagnosis.
                why = [
                    f"{m}: {str(q_a.get(f'{m}__why_null') or q_b.get(f'{m}__why_null'))[:300]}"
                    for m in sorted(missing)
                    if q_a.get(f"{m}__why_null") or q_b.get(f"{m}__why_null")
                ]
                if len(missing) == len(mesh_metrics):
                    # Once, the extractor is written again from its own
                    # reasons: the levels are solved and only the measuring
                    # failed, and on qwen_retest_20261005/cavity sixteen gate
                    # calls in a row died here, each discarding up to an hour
                    # of solves.
                    # And once more after a rewrite that itself failed, told
                    # why: the script rewritten after a doubted jump crashed,
                    # and the gate ended after 50 minutes of solved levels
                    # (sd7003_trial_3).
                    if pending and rewrites < 2:
                        print(f"[mesh-gate] {label}: the extractor returned none of the gate quantities; "
                              "writing it again from its own reasons", flush=True)
                        failed_with = measure_errors.get(label, "")
                        return _pair_qois(case_a, case_b, label, rewrites=rewrites + 1, prior=(
                            (f"{prior}\n\n" if prior else "")
                            + "An earlier script for these metrics ran but returned none of them on these "
                            f"cases. It produced only: {available[:25]}. Its own reason for each:\n  "
                            + ("\n  ".join(why) if why else "(it gave no reason)")
                            + (f"\nIt failed with:\n{failed_with}" if failed_with else "")))
                    raise RuntimeError(
                        "mesh gate cannot judge convergence: the QoI extractor returned none of the "
                        f"gate quantities {sorted(missing)}. Extractor produced: {available[:25]}"
                        + (" ..." if len(available) > 25 else "")
                        + ("\nThe extractor's own reason for each:\n  " + "\n  ".join(why) if why else "")
                        + "\nWhat you can do: call run_mesh_gate again for this same physics_group, "
                        "either unchanged (the measuring script is written afresh) or with "
                        "metrics=[...] naming other quantities to judge the mesh on. Its solved "
                        "levels are reused, so only the measuring is repeated. A different case_id "
                        "or physics_group starts a new mesh sequence from scratch and meets the same "
                        "problem. Your file tools write files but cannot run them: cases run only "
                        "through run_mesh_gate and run_case_native, so cases or scripts written by "
                        "hand will not be run."
                    )
                # Some quantities arrived: judge on those, alongside the
                # history statistics and the level reviews, and record the gap.
                missing_by_pair[label] = {"missing": sorted(missing), "why": why}
                print(
                    f"[mesh-gate] {label}: continuing without {sorted(missing)}"
                    + ("; extractor said: " + " | ".join(why) if why else ""),
                    flush=True,
                )
            return mesh_assessment.relative_changes(q_a, q_b, common), q_a, q_b

        # Resolve the seed once, and stop if the starter named a case that
        # does not resolve. `seed_only` keeps the baseline a copy of the
        # validated case; letting it fall to False on a failed lookup makes
        # the gate author a case from the requirement text instead.
        starter_cases = _starter_base_cases()
        if starter_cases.unresolved:
            return {
                "error": (
                    "Cannot run the mesh gate: " + starter_cases.problem()
                    + " The gate's baseline must be a copy of the starter's case, "
                    "not a case authored from the requirement text. Fix "
                    "base_case_path in starter_understanding.json (it may be a "
                    "list when the starter ships several cases) and call this again."
                ),
                "physics_group": physics_group,
                "starter_dir": str(starter_cases.starter_dir or ""),
                "base_case_path": starter_cases.declared,
            }
        starter_seed, why_no_seed = _gate_seed(starter_cases, starter_case)
        if why_no_seed:
            return {"error": why_no_seed, "physics_group": physics_group}
        seed_print = _case_fingerprint(starter_seed) if starter_seed is not None else ""
        # Solved levels belong to a case and its condition, not to the name a caller
        # gives the group: a group with no levels yet, seeded from the same starter
        # case at the same condition as another group's levels, continues that
        # group's chain. Resumed mid-gate, a manager named the group anew and every
        # level from 19,800 to 222,640 cells was solved again (sd7003lm_trial_1).
        # Linked, not copied: each level records its parent's path, and reuse
        # checks it.
        if (starter_seed is not None and mesh_dir.is_dir() and not mesh_dir.is_symlink()
                and not any(p.is_dir() for p in mesh_dir.iterdir())):
            for other_dir in sorted((out_dir / "mesh_gate").iterdir()):
                if other_dir == mesh_dir or not other_dir.is_dir() or other_dir.is_symlink():
                    continue
                other_base = next((d for d in other_dir.glob("*baseline") if d.is_dir()), None)
                other_state = _read_json(other_base / ".foamagent_state.json") if other_base else {}
                other_src = str((other_state or {}).get("seed_source") or "")
                if not other_src or Path(other_src).resolve() != Path(starter_seed).resolve():
                    continue
                other_condition = (_read_json(other_dir / "condition.json") or {}).get("items")
                if _condition_key(other_condition) != _condition_key(condition):
                    continue
                shutil.rmtree(mesh_dir)
                mesh_dir.symlink_to(other_dir.name)
                print(f"[mesh-gate] {physics_group}: same case and condition as group "
                      f"{other_dir.name}; continuing its levels", flush=True)
                break
        # A mesh is converged for a case, not for a group name: another group
        # seeded from the identical case already settled this question, so
        # its selection is returned rather than solved again.
        if seed_print:
            for other_spec_path in sorted((out_dir / "mesh_gate").glob("*/selected_mesh_spec.json")):
                other = _read_json(other_spec_path) or {}
                if other_spec_path.parent.name == physics_group or not other.get("converged"):
                    continue
                if not Path(str(other.get("selected_level", ""))).is_dir():
                    continue
                other_print = other.get("seed_fingerprint") or ""
                if not other_print:
                    # Selections written before fingerprints were recorded:
                    # identify them by the case their baseline was copied from.
                    state = _read_json(Path(str(other.get("baseline_dir", ""))) / ".foamagent_state.json") or {}
                    src = str(state.get("seed_source") or "")
                    if src and Path(src).resolve() == Path(starter_seed).resolve():
                        other_print = seed_print
                if other_print != seed_print:
                    continue
                # The same case at another condition is another mesh question.
                if _condition_key(other.get("condition")) != _condition_key(condition):
                    continue
                reused = {
                    **other,
                    "physics_group": physics_group,
                    "seed_fingerprint": seed_print,
                    "condition": condition,
                    "reused_from_group": other.get("physics_group") or other_spec_path.parent.name,
                    "note": (
                        "The same starter case already passed the mesh gate under group "
                        f"'{other.get('physics_group') or other_spec_path.parent.name}'; its selected "
                        "mesh is used here as well. Proceed to the next step."
                    ),
                }
                mesh_dir.mkdir(parents=True, exist_ok=True)
                _write_json(mesh_dir / "selected_mesh_spec.json", reused)
                print(f"[mesh-gate] {physics_group}: same case as group "
                      f"{reused['reused_from_group']}, reusing its selected mesh", flush=True)
                return reused
        # Name the levels after the case they were seeded from: the starter's
        # directory name identifies the condition, and scoring uses it to pick
        # the reference file. A level called plain "baseline" cannot be scored.
        # Set to another condition, the levels are not the starter's case,
        # whose name would claim its condition: they are named after the group.
        seed_tag = f"{physics_group}__" if condition else seed_dir_tag(starter_seed)
        baseline_dir = mesh_dir / f"{seed_tag}baseline"
        # The levels are the starter's case as it ships, whatever the requirement
        # describes; judged against the requirement, a case of another size was
        # rejected as "not the stated case" at every level, by every review, and
        # no refinement could change that (shelf_demo_olaflow_20261010_1613:
        # a 40 m flume against a 22.5 m requirement; shelf_demo_dafoam_20261011_0054).
        condition_text = "; ".join(
            f"{i['quantity']} {i['required']} (the starter case has {i.get('starter') or 'another value'}"
            + (f", in {i['file']}" if i.get("file") else "") + ")" for i in condition)
        if starter_seed is not None and condition:
            review_description = (
                f"EVERY LEVEL IS THE STUDY'S STARTER CASE ({Path(starter_seed).name}) SET TO THIS GROUP'S "
                f"CONDITION: {condition_text}. Only the mesh changes between levels. Judge it as that case "
                "at that condition, including whether the mesh, the domain and the time step resolve the "
                "flow there. Its geometry, boundary conditions and duration are otherwise the starter's "
                "(see CASE PARAMETERS) and may differ from the requirement below, which describes the "
                "study the selected mesh will serve; such a difference is not a fault of a level.\n\n"
                f"THE STUDY'S REQUIREMENT (for which flow features and quantities matter):\n{requirement_text}"
            )
        elif starter_seed is not None:
            review_description = (
                f"EVERY LEVEL IS A COPY OF THE STUDY'S STARTER CASE ({Path(starter_seed).name}), solved "
                "as the starter ships it; only the mesh changes between levels. Judge it as that "
                "case: its domain, size, boundary conditions and duration are the starter's (see "
                "CASE PARAMETERS) and may differ from the requirement below, which describes the "
                "study the selected mesh will serve. A difference from that requirement is not a "
                "fault of a level.\n\nTHE STUDY'S REQUIREMENT (for which flow features and "
                f"quantities matter):\n{requirement_text}"
            )

        # A mesh the user's brief fixes leaves no refinement question for a
        # solve to answer, so its baseline is only checked with checkMesh. The
        # study's own runs solve it, wherever the study runs them: solving it
        # here ran a 5.3-million-cell case that only a cluster can run on this
        # machine, and the gate refused every case (pitching_wing_rans_vs_iddes_20261214).
        mesh_only = mesh_as_given and starter_seed is not None and not condition

        def _solved_earlier(case_dir: Path, parent: Optional[Path] = None) -> Optional[dict]:
            """A level a previous call of this gate already solved, reusable as
            is: a re-call continues the chain instead of re-solving it."""
            result = _read_json(case_dir / "run_result.json") or {}
            if not _run_succeeded(result):
                return None
            if bool(result.get("mesh_only")) != (mesh_only and parent is None):
                return None
            if result.get("mesh_only"):
                print(f"[mesh-gate] reusing {case_dir.name}, mesh checked by an earlier call", flush=True)
                return result
            # Only a transient level needs its statistics and time averages to be
            # compared. Requiring monitored histories of every level meant a
            # steady case without any was never reused: each call wrote and
            # solved its baseline again (qwen_retest_20261005/cavity_r13). Nor
            # does a case its solver allows no added function objects: it can
            # never have them, and each call re-ran a 48-minute DSMC baseline
            # (shelf_demo_hystrath_20261011_1602).
            from cfd_langgraph.solver_shelf import own_runtime

            if mesh_assessment.is_transient(case_dir) and not (
                    mesh_assessment.history_statistics(case_dir) or _has_time_averages(case_dir)
                    or own_runtime(case_dir).get("function_objects") is False):
                return None
            if parent is not None:
                if Path(str(result.get("base_case_dir", ""))).resolve() != parent.resolve():
                    return None
                changed = _setup_differences(parent, case_dir)
                if changed:
                    print(f"[mesh-gate] not reusing {case_dir.name}: its set-up differs from "
                          f"{parent.name} in {changed[:5]}", flush=True)
                    return None
            print(f"[mesh-gate] reusing {case_dir.name}, solved by an earlier call", flush=True)
            return result

        # At another condition than the starter's, the baseline is the
        # starter case set to it, written like any case and checked against
        # it before it runs; only what the condition changes is changed.
        baseline_requirement = requirement_text if not condition else (
            f"FIRST LEVEL OF THIS GROUP'S MESH CHECK. The study's starter case "
            f"({Path(starter_seed).name}) is copied here. Set it to the condition this group's cases run "
            f"at, which differs from the starter's in: {condition_text}. Change these values, and with "
            "them what the condition sets the size of: the cell sizes of the mesh, the extent of the "
            "domain and the time step, sized for the flow at this condition as the solver notes and the "
            "solver's own practice require; the mesh check then refines the mesh from here. Keep "
            "everything else as the starter case has it: its geometry, boundary conditions, models, "
            "numerics and outputs.\n\nTHE REQUIREMENT OF A CASE OF THIS GROUP (for what the condition "
            f"is; set only the condition from it):\n{requirement_text}")
        baseline_result = _solved_earlier(baseline_dir) or coordinator.run_case(
            f"meshgate::{physics_group}",
            lambda: foam_native.run_foam_case(
                foam_llm(), baseline_dir, baseline_requirement, openfoam_path=settings.openfoam_path,
                functions_seed_case_dir=starter_seed,
                prepare=mesh_assessment.ensure_time_averaging,
                # At the starter's own condition the gate's baseline level is
                # the study's validated case, run as-is. Nothing is authored,
                # so nothing can be mis-authored; the refinement chain then
                # varies only the mesh from here.
                base_case_seed_dir=starter_seed,
                seed_only=starter_seed is not None and not condition,
                mesh_only=mesh_only,
            ),
        )

        def _record_converged(spec: Dict[str, Any], selected: Path, levels: List[Path],
                              mesh_metrics: List[str]) -> None:
            """Record a converged selection where the audit, paper and later
            steps read it, beside the group's own selected_mesh_spec.json."""
            # Keep an aggregate top-level artifact for the audit/paper tools,
            # while retaining the per-physics-group source of truth.
            aggregate_path = out_dir / "selected_mesh_spec.json"
            aggregate = _read_json(aggregate_path) or {"groups": {}}
            if not isinstance(aggregate, dict):
                aggregate = {"groups": {}}
            groups = aggregate.setdefault("groups", {})
            if not isinstance(groups, dict):
                groups = {}
                aggregate["groups"] = groups
            groups[physics_group] = spec
            _write_json(aggregate_path, aggregate)
            mesh_context_path = out_dir / "mesh_independence_context.json"
            mesh_context = _read_json(mesh_context_path) or {"groups": {}}
            if not isinstance(mesh_context, dict):
                mesh_context = {"groups": {}}
            context_groups = mesh_context.setdefault("groups", {})
            if not isinstance(context_groups, dict):
                context_groups = {}
                mesh_context["groups"] = context_groups
            pair_analyses = []
            for analysis_file in sorted(mesh_dir.glob("mesh_analysis_*.json")):
                data = _read_json(analysis_file)
                if data:
                    pair_analyses.append({"path": str(analysis_file), "analysis": data})
            context_groups[physics_group] = {
                "selected_stable_name": selected.name,
                "selected_level": str(selected),
                "levels": [str(p) for p in levels],
                "metrics_used": mesh_metrics,
                "metrics_by_mesh_level": pair_analyses,
                "converged": True,
            }
            mesh_context["selected_stable_name"] = selected.name
            mesh_context["metrics_by_mesh_level"] = [
                item for group in context_groups.values() if isinstance(group, dict)
                for item in (group.get("metrics_by_mesh_level") or [])
            ]
            mesh_context.setdefault("mesh_figure_paths", [])
            _write_json(mesh_context_path, mesh_context)
            _write_checkpoint(
                "baseline_setup_done",
                {"physics_group": physics_group, "baseline_case_dir": str(baseline_dir)},
            )
            _write_checkpoint(
                "metric_setup_done",
                {"physics_group": physics_group, "metrics": mesh_metrics, "source": "mesh_gate_qoi_selection"},
            )
            _write_checkpoint(
                "mesh_gate_done",
                {"physics_group": physics_group, "selected_level": str(selected), "converged": True},
            )
            _update_study_state(current_stage="mesh_gate")

        # A mesh shipped with a case on a solver's own OpenFOAM (constant/polyMesh,
        # no blockMeshDict -- DAFoam's regression cases) cannot be refined by
        # this gate, which refines blockMeshDict. It is taken as given and said
        # so: every case of the group runs on it.
        shipped_mesh = foam_native.loop._prescribed_mesh(baseline_dir)
        if _run_succeeded(baseline_result) and (shipped_mesh or mesh_as_given):
            why = (
                "This case's mesh is shipped with it (constant/polyMesh, no blockMeshDict), "
                "which this gate cannot refine."
                if shipped_mesh else
                f"The user's brief asks for the mesh to be used as given: \"{mesh_as_given_quote.strip()}\""
                + (" The mesh passed checkMesh (log.checkMesh in the baseline folder); the gate did not "
                   "solve the case, so this group's first run is also the first solve of it."
                   if (baseline_result or {}).get("mesh_only") else "")
            )
            spec = {
                "physics_group": physics_group,
                "baseline_dir": str(baseline_dir),
                "baseline_success": True,
                "selected_level": str(baseline_dir),
                "converged": True,
                "mesh_prescribed": True,
                **({"mesh_as_given_by_user": True} if mesh_as_given and not shipped_mesh else {}),
                **({"baseline_solved": False, "mesh_checked_only": True}
                   if (baseline_result or {}).get("mesh_only") else {}),
                "levels": [str(baseline_dir)],
                "metrics_used": [str(m["name"]) for m in metric_specs if m.get("name")],
                "seed_fingerprint": seed_print,
                "condition": condition,
                "note": (
                    f"{why} The mesh is used as given: every case of this group runs on it, and the "
                    "study must report that its mesh independence was not checked here. Proceed to "
                    "the next step."
                ),
            }
            _write_json(mesh_dir / "selected_mesh_spec.json", spec)
            _record_converged(spec, baseline_dir, [baseline_dir], spec["metrics_used"])
            print(f"[mesh-gate] {physics_group}: mesh "
                  f"{'shipped with the case' if shipped_mesh else 'used as given, as the user asked'}, "
                  "taken as given", flush=True)
            return spec

        if not _run_succeeded(baseline_result):
            spec = {
                "physics_group": physics_group,
                "baseline_dir": str(baseline_dir),
                "baseline_success": False,
                "selected_level": "",
                "converged": False,
                "levels": [str(baseline_dir)],
                "refine_failed_at": "baseline",
                "condition": condition,
                "metrics_used": [],
                "error": "Baseline mesh-gate case failed; no mesh was selected.",
            }
            _write_json(mesh_dir / "selected_mesh_spec.json", spec)
            return spec

        # The gate asks whether the solution stops changing, so it measures the
        # solution itself: study metrics that compare against reference data are
        # translated into the solution quantities they are built from.
        gate_spec_path = mesh_dir / "gate_quantities.json"
        gate_specs = _read_json(gate_spec_path)
        # Measured on time averages only when the case has them. A time-marching
        # solver that may not carry the gate's fieldAverage (hyStrath's hy2Foam,
        # solver_shelf function_objects false) runs its case to a steady state,
        # and asked for averages it does not write, the chooser could name no
        # quantity at all (shelf_demo_hystrath_20261011_1602): its final time
        # is the solution.
        transient_case = (mesh_assessment.is_transient(baseline_dir)
                          and _has_time_averages(baseline_dir))

        def _baseline_inventory(case_dir: Path) -> str:
            try:
                from cfd_langgraph.case_inventory import collect
                return collect(case_dir).describe()
            except Exception as exc:  # noqa: BLE001
                print(f"[mesh-gate] could not list what {case_dir.name} writes: {exc}", flush=True)
                return ""
        def _reviewed_quantities(specs: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
            """The proposed quantities after a reviewer has looked at the solved
            baseline: its flow, each quantity's value on it, and its history
            statistics. Chosen blind from a file list, a cavity's quantities were
            all domain and wall maxima, which sit in the cell next to the lid or
            in its corners and move with every refinement
            (qwen_retest_20261005/cavity_r13)."""
            _assess(baseline_dir, [])
            measured, _ = _measure_levels([baseline_dir], "baseline_quantities")
            history = mesh_assessment.history_quantities(mesh_assessment.history_statistics(baseline_dir))
            review = mesh_assessment.review_quantities(
                llm, baseline_dir, case_description=review_description, quantities=specs,
                values=measured.get(str(baseline_dir)) or {}, history=history,
                images=rendered.get(baseline_dir.name) or [],
            )
            if review is None:
                print("[mesh-gate] quantity review failed; every proposed quantity is kept", flush=True)
                return specs, {"history_dropped": [], "dropped": [], "added": [],
                               "reason": "the review failed, so every proposed quantity is kept"}
            kept, hist_dropped, record = mesh_assessment.apply_quantity_review(
                specs, sorted(history), review, transient=transient_case)
            print(f"[mesh-gate] quantity review: kept {[s['name'] for s in kept]}"
                  + (f", dropped {[d['name'] for d in record['dropped']]}" if record["dropped"] else "")
                  + (f" ({record['not_applied']})" if record.get("not_applied") else ""), flush=True)
            return kept, {"history_dropped": hist_dropped, **record}

        basis = "time-averaged" if transient_case else "final time"
        review_path = mesh_dir / "gate_quantity_review.json"
        review_record = _read_json(review_path) or {}
        requested_names = sorted({str(m.get("name")) for m in metric_specs if m.get("name")})
        # Quantities chosen for the other time treatment (or before it was
        # recorded) are chosen again: a transient solution is compared on
        # time averages, a steady one on its final time. So are quantities
        # chosen from other study metrics: naming other metrics is how a caller
        # changes what the gate judges, and the cached set used to ignore it.
        if isinstance(gate_specs, list) and (
                any(m.get("time_basis") != basis or not m.get("chosen_from_inventory") for m in gate_specs)
                or review_record.get("requested") != requested_names):
            gate_specs = None
        history_dropped: set = set()
        no_quantity_reasons: List[str] = []
        if not (isinstance(gate_specs, list) and gate_specs):
            gate_specs = mesh_assessment.solution_quantities(
                llm, metric_specs=metric_specs, case_description=review_description,
                monitored=sorted({k.rsplit(".", 1)[0] for k in mesh_assessment.history_quantities(
                    mesh_assessment.history_statistics(baseline_dir))}),
                transient=transient_case,
                inventory=_baseline_inventory(baseline_dir),
                reasons=no_quantity_reasons,
            )
            if gate_specs:
                _write_json(gate_spec_path, gate_specs)
                mesh_metrics = [m["name"] for m in gate_specs]
                gate_specs, review_record = _reviewed_quantities(gate_specs)
                _write_json(gate_spec_path, gate_specs)
                review_record = {"requested": requested_names, **review_record}
                _write_json(review_path, review_record)
        history_dropped = set(review_record.get("history_dropped") or [])
        mesh_metrics = [str(m.get("name", "")).strip() for m in (gate_specs or []) if m.get("name")]
        if not mesh_metrics:
            return {
                "error": ("Could not choose solution quantities for the mesh gate"
                          + (f" ({'; '.join(no_quantity_reasons)})" if no_quantity_reasons else "")
                          + ". Call this again, naming in metrics=[...] study quantities this case "
                          "can produce from the fields it writes; its solved levels are reused."),
                "physics_group": physics_group,
            }
        levels = [baseline_dir]
        refine_failed: Optional[str] = None
        refine_failed_reason = ""
        unsettled_stop = ""
        converged = False
        selected = baseline_dir
        pair_records: List[Dict[str, Any]] = []
        case_solver = baseline_result.get("case_solver", "")
        # The chain continues across calls (solved levels are reused), so the
        # cap is on the chain, whatever a caller asks for: on
        # qwen_retest_20261005/cavity_r8 fifteen calls took a 2-D cavity from
        # 16k to 4.8M cells.
        max_refine_levels = min(max(1, int(max_refine_levels)), _GATE_MAX_REFINEMENTS)

        def _prefetch_ladder() -> Dict[str, Any]:
            """Solve and review the first levels of the even ladder side by side,
            ahead of the loop below, which then finds them solved and reviewed and
            decides exactly as it would have. One after another the cores sat
            mostly idle -- SD7003's 27k and 60k levels ran on 3 and 7 of 16 --
            and every review waited for its solve. Levels are taken, in order,
            while the MPI ranks each would get alone fit the cores this run has.
            {level name: future}; empty when there is nothing to gain."""
            from cfd_langgraph.foam_native import allrun as allrun_mod
            from cfd_langgraph.foam_native.loop import refine_budget

            first = mesh_dir / (f"{seed_tag}refined")
            cells = mesh_assessment._cell_count(baseline_dir)
            if (first.exists() or not cells or coordinator.busy()
                    or (baseline_dir / ".foamagent_state.json").is_file()
                    and (_read_json(baseline_dir / ".foamagent_state.json") or {}).get("own_allrun")):
                return {}
            cores = len(os.sched_getaffinity(0)) or 1
            ranks: List[int] = []
            size = float(cells)
            for _ in range(max_refine_levels):
                size *= refine_budget(baseline_dir)
                need = max(1, min(allrun_mod.MAX_PROCS, int(size // allrun_mod.CELLS_PER_PROC)))
                if sum(ranks) + need > cores:
                    break
                ranks.append(need)
            if len(ranks) < 2:
                return {}
            names = [f"{seed_tag}refined" if k == 0 else f"{seed_tag}refined_{k + 1}"
                     for k in range(len(ranks))]
            print(f"[mesh-gate] solving {', '.join(names)} side by side on {ranks} MPI ranks "
                  f"of {cores} cores", flush=True)
            meshed = [threading.Event() for _ in ranks]
            reviewed = [threading.Event() for _ in ranks]
            pool = ThreadPoolExecutor(max_workers=len(ranks))
            futures: Dict[str, Any] = {}

            def _level(k: int) -> None:
                parent = baseline_dir if k == 0 else mesh_dir / names[k - 1]
                case = mesh_dir / names[k]
                instruction = (
                    f"Refine this blockMeshDict so the total cell count grows by at most "
                    f"{refine_budget(parent):g} times: multiply the cell count of every block, in each "
                    "direction that has more than one cell, by the same factor, keeping domain size, "
                    "block topology, grading character and patch names identical. This is a "
                    "resolution change only.")

                def _meshed() -> None:
                    # The next level copies this one's files, so it starts once
                    # this mesh is written and this one solves once it has copied.
                    if k + 1 < len(ranks):
                        futures[names[k + 1]] = pool.submit(contextvars.copy_context().run, _level, k + 1)
                        meshed[k + 1].wait(1800)
                    meshed[k].set()

                try:
                    result = foam_native.refine_mesh_from_parent(
                        foam_llm(), case, parent, instruction,
                        case_solver=case_solver, openfoam_path=settings.openfoam_path,
                        mesh_review=lambda child: mesh_assessment.review_refinement(
                            llm, parent=parent, child=child, instruction=instruction),
                        uniform=True, max_procs=ranks[k], on_meshed=_meshed)
                    if k:
                        reviewed[k - 1].wait()
                    if result.get("status") == "success":
                        _assess(case, [baseline_dir, *[mesh_dir / n for n in names[:k]]])
                finally:
                    meshed[k].set()
                    reviewed[k].set()

            # Each level runs in a copy of this tool's context, so its model
            # calls are this tool's: chosen for it (CFD_SCIENTIST_AGENT_MODELS)
            # and filed under it in the token log, not under the manager.
            futures[names[0]] = pool.submit(contextvars.copy_context().run, _level, 0)
            meshed[-1].wait(3600)
            pool.shutdown(wait=False)
            return futures

        prefetched = _prefetch_ladder()

        def _await_prefetched(name: str) -> None:
            pending = prefetched.get(name)
            if pending is not None:
                try:
                    pending.result()
                except Exception as exc:  # noqa: BLE001 - the loop solves it itself
                    print(f"[mesh-gate] {name}, solved side by side, failed: {exc!r}; "
                          "solving it in order instead", flush=True)

        unsettled_before = 0  # unsettled levels in a row ending at levels[-2]
        for level in range(1, max_refine_levels + 1):
            parent = levels[-1]
            ref_name = f"{seed_tag}refined" if level == 1 else f"{seed_tag}refined_{level}"
            ref_dir = mesh_dir / ref_name
            _await_prefetched(parent.name)
            parent_review = _assess(parent, levels[:-1])
            parent_unsettled = parent_review is not None and not parent_review.statistically_settled
            # Still unsettled after running longer. The mesh itself can be why:
            # SD7003's 12k-cell starter mesh kept oscillating through 640,000
            # steady iterations while 48k and 141k cells converged, and the gate
            # stopped there saying refining could not help (sd7003_trial_1). So
            # a finer level is tried, and refining goes on while each unsettled
            # steady level is clearly calmer than the one before: 27k cells still
            # oscillated, by 9% of the field per save against the 12k level's 13%
            # (sd7003_trial_1). Two levels are too few to call: in a repeat the
            # 27k level oscillated a little more than the 12k one (13.3% against
            # 12.4%) and the gate stopped, though 60k settles (sd7003_trial_2).
            # So the stop needs _GATE_UNSETTLED_LEVELS unsettled levels in a row.
            if parent_unsettled and unsettled_before >= _GATE_UNSETTLED_LEVELS - 1:
                before = mesh_assessment.steady_change(levels[-2])
                now = mesh_assessment.steady_change(parent)
                if before is not None and now is not None and now <= mesh_assessment.STEADY_IMPROVING * before:
                    print(f"[mesh-gate] {parent.name} did not settle either, but changes {now:.2%} of "
                          f"its field per save against {levels[-2].name}'s {before:.2%}, so refining "
                          "is calming it; refinement continues.", flush=True)
                else:
                    unsettled_stop = (
                        f"{levels[-2].name} and {parent.name} both did not settle, so refining is not "
                        "making the solve settle"
                        + (f" (change per save {before:.2%} then {now:.2%}). " if before is not None
                           and now is not None else ". ")
                        + "; ".join(parent_review.issues[:2])
                    )
                    print(f"[mesh-gate] stopping: {unsettled_stop[:300]}", flush=True)
                    break
            # Every level is the parent refined by one factor in every direction,
            # in code: a mesh study needs systematic refinement. Refined where
            # the review asked (2x along the upper surface, the wall-normal
            # direction and lower surface behind), SD7003's levels never settled
            # -- 45k, 100k and 226k cells changed 5.3%, 2.5% and 0.7% of the field
            # per save and the bubble broke into pieces -- while the starter
            # refined evenly to 99,936 cells settled to 0.02% with one clean
            # bubble (sd7003_trial_3). The model writes the mesh only when the
            # code cannot, and then to the same rule.
            refine_instruction = (
                f"Refine this blockMeshDict so the total cell count grows by at most "
                f"{refine_budget(parent):g} times: multiply the cell count of every block, in each "
                "direction that has more than one cell, by the same factor, keeping domain size, "
                "block topology, grading character and patch names identical. This is a "
                "resolution change only."
            )
            # Copies parent's fields/BCs/transport/turbulence files unchanged and
            # edits only system/blockMeshDict — the base_case_dir mesh-copy-and-edit
            # capability scripts/foam_run.py --base-case-dir/--mesh-gate-role=refined
            # used to provide (that path is currently broken — a version mismatch
            # against the vendored Foam-Agent's LLMService — so this replaces it
            # rather than depending on it).
            _await_prefetched(ref_name)
            ref_result = _solved_earlier(ref_dir, parent) or coordinator.run_case(
                f"meshgate::{physics_group}",
                lambda: foam_native.refine_mesh_from_parent(
                    foam_llm(), ref_dir, parent, refine_instruction,
                    case_solver=case_solver, openfoam_path=settings.openfoam_path,
                    mesh_review=lambda child: mesh_assessment.review_refinement(
                        llm, parent=parent, child=child, instruction=refine_instruction),
                    uniform=True,
                ),
            )
            if ref_result.get("status") != "success":
                refine_failed = ref_name
                # Why, beside which: a level that built and ran but costs more
                # than a run may take was reported as one "that could not be
                # built" (shelf_demo_hystrath_20261022_1030).
                refine_failed_reason = (ref_result.get("too_costly")
                                        or ref_result.get("mesh_check_failed")
                                        or "; ".join(str(e) for e in ref_result.get("error_logs") or [])[:1500])
                break
            levels.append(ref_dir)
            # Reviewed first: a level that has not settled in time is run
            # longer before it is compared with anything.
            _assess(ref_dir, levels[:-1])
            unsettled_before = unsettled_before + 1 if parent_unsettled else 0
            if parent_unsettled:
                # An unsettled level's values are not final, so nothing is
                # compared with them; the chain restarts from the finer level.
                print(f"[mesh-gate] {parent.name} did not settle, so {ref_name} is not compared "
                      f"with it; refinement continues from {ref_name}.", flush=True)
                continue

            label = f"{parent.name}_vs_{ref_name}"
            pct_changes, q_a, q_b = _pair_qois(parent, ref_dir, label)
            # Two settled levels whose gate quantity more than doubles were
            # probably measured wrongly, not resolved differently: on SD7003 the
            # extractor took the first tiny sign flip of the wall shear for
            # separation and reattachment (0.016 -> 0.205, 1183%), while the
            # bubble itself moved from 0.205-0.711 to 0.200-0.713
            # (sd7003_trial_1). So the extractor is written again once, told of
            # the jump, and the pair measured again.
            child_settled = (assessments.get(ref_dir.name) is not None
                             and assessments[ref_dir.name].statistically_settled)
            # Either way: a change measured against the coarser level can never
            # exceed 100% when the value falls, so separation 0.671 -> 0.030
            # (95.5%) passed as an ordinary refinement change (sd7003_trial_2).
            # The ratio of the two sizes is compared instead.
            factor = 1.0 + _GATE_DOUBT_PERCENT / 100.0
            zero = mesh_assessment.zero_quantities(q_a, q_b, list(pct_changes))
            jumps = {k: p for k, p in pct_changes.items() if k in mesh_metrics and k not in zero and (
                p > _GATE_DOUBT_PERCENT
                or max(abs(q_a[k]), abs(q_b[k])) > factor * min(abs(q_a[k]), abs(q_b[k])))}
            if jumps and child_settled:
                doubt = (
                    "On two levels that both settled, these quantities changed far more than a mesh "
                    "refinement moves them, so the script probably did not measure them as defined: "
                    + "; ".join(f"{k} {q_a[k]:.6g} -> {q_b[k]:.6g} ({p:.0f}%)" for k, p in jumps.items())
                    + ". Check that each value is the feature the definition names on these fields, "
                    "robust to small local fluctuations (for example a sign change of a near-zero "
                    "quantity), not the first point that happens to meet a threshold.")
                print(f"[mesh-gate] {label}: {doubt[:300]}; writing the extractor again", flush=True)
                scale_names.update(jumps)
                pct_changes, q_a, q_b = _pair_qois(parent, ref_dir, label, prior=doubt, rewrites=1)
            # Decided in code from the reviewed quantities. An empty comparison
            # is not converged: "nothing changed" and "nothing was measured"
            # look the same, and only one of them means converged.
            decision = mesh_assessment.pair_verdict(pct_changes, q_a, q_b)
            # A settled pair kept apart only by gate quantities is measured once
            # more before refining further, as for a jump: on SD7003 from the 6k
            # starter, 99k and 223k cells both settled with the same bubble, but
            # the extractor read a short secondary reverse-flow patch's end as
            # reattachment on one level (0.520 -> 0.718, 38%, under the doubling
            # test), and the gate went on to a 500k-cell level (sd7003lm_trial_1).
            over = [k for k in decision.get("over_tolerance") or [] if k in mesh_metrics]
            if over and child_settled and not jumps:
                doubt = (
                    f"On two levels that both settled, these quantities changed by more than the "
                    f"{decision['tolerance_percent']:g}% tolerance: "
                    + "; ".join(f"{k} {q_a[k]:.6g} -> {q_b[k]:.6g} ({pct_changes[k]:.0f}%)" for k in over)
                    + ". Before the mesh is refined further, check that each value is the feature the "
                    "definition names on these fields, robust to small local fluctuations (for example "
                    "a short sign change of a near-zero quantity), not the first point that happens to "
                    "meet a threshold. If it already is, measure it the same way.")
                print(f"[mesh-gate] {label}: {doubt[:300]}; writing the extractor again", flush=True)
                scale_names.update(over)
                pct_changes, q_a, q_b = _pair_qois(parent, ref_dir, label, prior=doubt, rewrites=1)
                decision = mesh_assessment.pair_verdict(pct_changes, q_a, q_b)
            print(f"[mesh-gate] {label}: converged={decision['converged']} — {decision['reason'][:400]}",
                  flush=True)

            child_review = _assess(ref_dir, levels[:-1])
            # The finer level is reviewed with the whole sequence behind it, so
            # its verdict covers resolution; the parent must be the right flow.
            reviews_pass = (
                parent_review is not None and parent_review.physically_plausible
                and child_review is not None and child_review.acceptable
            )
            # Measurement overrules the finer level's review here as it does for
            # settling: when both levels are plausible and measured settled and every
            # quantity agrees within tolerance, a review calling the finer level
            # unresolved contradicts what was measured. From SD7003's 6k starter,
            # 222,640 and 500,940 cells agreed on all 11 quantities within 5%, both
            # settled, while the 500k review said its wake and forces "change
            # appreciably"; three gate calls in a row ended unconverged on it
            # (sd7003lm_trial_1).
            overruled = bool(
                decision.get("converged") and not reviews_pass and child_settled
                and parent_review is not None and parent_review.physically_plausible
                and parent_review.statistically_settled
                and child_review is not None and child_review.physically_plausible)
            if overruled:
                print(f"[mesh-gate] {parent.name} vs {ref_name}: every quantity agrees within the "
                      f"tolerance on two settled, plausible levels; {ref_name}'s review "
                      "rejection is overruled by that measurement.", flush=True)
                reviews_pass = True
            pair_records.append({
                "parent": parent.name, "child": ref_name, **decision,
                **({"review_overruled_by_measurement": True} if overruled else {}),
                "parent_values": {k: q_a[k] for k in decision["changes_percent"]},
                "child_values": {k: q_b[k] for k in decision["changes_percent"]},
                **({"not_measured": missing_by_pair[label]} if label in missing_by_pair else {}),
                "reviews_pass": reviews_pass,
            })
            if decision.get("converged") and not reviews_pass:
                print(
                    f"[mesh-gate] {parent.name} vs {ref_name}: quantities settled, but review "
                    "rejected a level, so refinement continues.",
                    flush=True,
                )
            if decision.get("converged") and reviews_pass:
                # The coarser of the pair, unless its own review found it not
                # resolved enough: a DSMC gate at Knudsen 0.05 settled between
                # a baseline its review called too coarse for the mean free
                # path and an acceptable refined level, and selected the
                # baseline (shelf_demo_hystrath_20261022_1030).
                # That review was written before the finer level existed, so it
                # judged mesh dependence only from the coarser levels: on SD7003
                # it rejected 60,480 cells for its large change from a 27,000-cell
                # level that had not settled, and 135,744 cells was selected
                # though the pair agreed within 5% (sd7003_trial_1). A rejected
                # parent is reviewed again, told of the finer level.
                if not parent_review.acceptable:
                    unsettled = [lvl.name for lvl in levels[:levels.index(parent)]
                                 if assessments.get(lvl.name) is not None
                                 and not assessments[lvl.name].statistically_settled]
                    finer = (
                        f"FINER LEVEL RUN SINCE: {ref_name}, "
                        f"{mesh_assessment._cell_count(ref_dir) or 'unknown'} cells, settled and "
                        "reviewed acceptable. Gate quantities, this level -> it: "
                        + "; ".join(f"{k} {q_a[k]:.6g} -> {q_b[k]:.6g} ({p:.1f}%)"
                                    for k, p in decision["changes_percent"].items())
                        + f". Verdict of the comparison: {decision['reason']}"
                        + (f" Coarser levels that did not settle in time, so were not compared with "
                           f"anything: {', '.join(unsettled)}." if unsettled else ""))
                    print(f"[mesh-gate] {parent.name} vs {ref_name} settled, but {parent.name}'s "
                          "review rejected it before the finer level existed; reviewing it again.",
                          flush=True)
                    parent_review = _assess(parent, levels[:levels.index(parent)], finer=finer) or parent_review
                selected = parent if parent_review.acceptable else ref_dir
                converged = True
                break

        # A level solved ahead and not needed still holds cores: wait for it
        # rather than leave it running under the study's next cases.
        for name in prefetched:
            _await_prefetched(name)

        levels_used_up = ""
        if not converged:
            # The finest level its review found physically plausible, not simply
            # the last: from SD7003's 6k-cell starter no level settled, and the
            # fifth, 333,776 cells, went unstable (Cl 1.21 -> -0.47 across its
            # window, reviewed implausible) while 148,830 cells was plausible and
            # the calmest (sd7003lm_trial_1). The last level only if none passed.
            plausible = [lvl for lvl in levels if assessments.get(lvl.name) is not None
                         and assessments[lvl.name].physically_plausible]
            selected = plausible[-1] if plausible else levels[-1]
            # Unless a pair's quantities converged: then the mesh converged there, and
            # its coarser level is taken when it is plausible and measured settled,
            # whatever the finer level's review said of its own last window. From
            # SD7003's 6k starter, 222,640 and 500,940 cells agreed on all ten
            # quantities within 5%, both settled by measurement, but the 500k review
            # called its final window drifting, so refinement "continued" past the
            # last level and the 500k mesh was selected for discovery
            # (sd7003lm_trial_1).
            by_name = {lvl.name: lvl for lvl in levels}
            for rec in reversed(pair_records):
                parent_lvl = by_name.get(str(rec.get("parent")))
                verdict = assessments.get(parent_lvl.name) if parent_lvl is not None else None
                if (rec.get("converged") and verdict is not None and verdict.physically_plausible
                        and verdict.statistically_settled):
                    selected = parent_lvl
                    break
            # Said, so the limit is not taken for a verdict: a DSMC gate ended
            # after refined_3 with only the generic next steps
            # (shelf_demo_hystrath_20261022_1030, dsmcfoamplus_knD_0p01).
            if not unsettled_stop and not refine_failed:
                levels_used_up = (
                    f"All {max_refine_levels} refinement levels this call allows were used "
                    f"(max_refine_levels, at most {_GATE_MAX_REFINEMENTS}) without a pair that "
                    "settled with both levels passing review.")
            if selected != levels[-1]:
                pair = next((r for r in reversed(pair_records)
                             if r.get("converged") and str(r.get("parent")) == selected.name), None)
                levels_used_up = (levels_used_up + " " if levels_used_up else "") + (
                    f"{selected.name} is selected: its pair with {pair['child']} converged on every "
                    "quantity and it is plausible and settled; the finer level's review rejected "
                    "that level's own solve, not the mesh." if pair else
                    f"{selected.name} is selected: the finest level its review found physically "
                    f"plausible ({levels[-1].name}'s review did not).")

        def _prepare_start(level: Path) -> Dict[str, Any]:
            """How every later run of this group starts, decided by looking at
            the selected level (mesh_assessment.decide_start), and the
            baseline run under that same protocol. From rest needs no new run:
            the selected level already is one."""
            env = case_env(settings.openfoam_path, level)
            images = rendered.get(level.name) or []
            if not images:
                try:
                    images = mesh_assessment.render_level(level, mesh_dir / "assessment" / level.name)
                except Exception:  # noqa: BLE001
                    images = []
            decision = mesh_assessment.decide_start(
                llm, level, case_description=review_description, images=images,
                stats=mesh_assessment.history_statistics(level),
            ) or mesh_assessment.StartDecision(False, reason="the start decision failed, so runs start from rest")
            start_case = mesh_dir / "start_case"

            def _from_rest(why: str) -> None:
                nonlocal decision
                decision = mesh_assessment.StartDecision(False, reason=why)
                mesh_assessment.make_start_case(level, start_case, decision, env=env)

            try:
                mesh_assessment.make_start_case(level, start_case, decision, env=env)
            except Exception as exc:  # noqa: BLE001
                _from_rest(f"no start case could be built from the settled flow ({exc}), so runs start from rest")
            baseline_case = level
            if decision.from_settled_state:
                run_dir = mesh_dir / "baseline_from_start"
                result = coordinator.run_case(
                    f"meshgate::{physics_group}",
                    lambda: foam_native.run_foam_case(
                        foam_llm(), run_dir, requirement_text, openfoam_path=settings.openfoam_path,
                        base_case_seed_dir=start_case, seed_only=True,
                    ),
                )
                if _run_succeeded(result):
                    baseline_case = run_dir
                else:
                    _from_rest("the baseline run from the settled flow failed, so runs start from rest")
            print(
                f"[mesh-gate] later runs start "
                + (f"from the settled flow at t={decision.settled_time:g} and run {decision.run_length:g}"
                   if decision.from_settled_state else "from rest")
                + f" — {decision.reason[:300]}",
                flush=True,
            )
            return {
                "start_case": str(start_case),
                "start_decision": asdict(decision),
                "baseline_case": str(baseline_case),
            }

        start_info: Dict[str, Any] = {}
        if converged:
            try:
                start_info = _prepare_start(selected)
            except Exception as exc:  # noqa: BLE001
                print(f"[mesh-gate] could not prepare a start case: {exc}; runs use the selected level", flush=True)

        spec = {
            "physics_group": physics_group,
            "baseline_dir": str(baseline_dir),
            "baseline_success": baseline_result.get("status") == "success",
            "selected_level": str(selected),
            "converged": converged,
            **start_info,
            **({"stopped_because": unsettled_stop or levels_used_up} if unsettled_stop or levels_used_up else {}),
            **({} if converged else {"next_steps": (
                (f"{_GATE_UNSETTLED_LEVELS} levels in a row did not settle in time or iterations, so the gate stopped "
                 "refining; see stopped_because. Fix why the solve does not converge (iteration "
                 "count, schemes, relaxation) before calling it again. " if unsettled_stop else "")
                + "Not converged, so no case of this physics group can run yet. pair_comparisons "
                "below says which quantities changed by more than the tolerance between which "
                "levels, reviews says what was seen on each level, and refine_failed_at names a "
                "level that could not be built. Then either call run_mesh_gate again for this "
                "same physics_group with something changed that addresses that reason (its "
                "solved levels are reused; metrics=[...] naming other study metrics chooses and "
                "reviews the compared quantities again), or, if it cannot converge, finish the "
                "study and report that as the finding. Calling it again unchanged, or under "
                "another case_id or physics_group, repeats the same result from scratch.")}),
            "levels": [str(p) for p in levels],
            "refine_failed_at": refine_failed,
            **({"refine_failed_reason": refine_failed_reason} if refine_failed and refine_failed_reason else {}),
            "metrics_used": mesh_metrics,
            "gate_quantities": str(gate_spec_path),
            "seed_fingerprint": seed_print,
            "condition": condition,
            "quantities_missing": missing_by_pair,
            "quantity_review": {k: v for k, v in review_record.items() if k != "requested"},
            "pair_comparisons": pair_records,
            "reviews": {
                name: ({**asdict(r), "acceptable": r.acceptable} if r is not None else None)
                for name, r in assessments.items()
            },
            "requirement_suffix": (
                "Use mesh-gate selected setup from the first stabilized mesh level for this physics "
                "group; keep the same topology and numerics as in the mesh study."
            ),
        }
        _write_json(mesh_dir / "selected_mesh_spec.json", spec)
        if converged:
            _record_converged(spec, selected, levels, mesh_metrics)
        return spec

    def restore_last_success(case_id: str) -> dict:
        """Put a case's last successful run back in its folder: the run now in
        cases/<case_id> is kept in previous_attempts/<case_id>.<n>, and the one
        kept in previous_attempts/<case_id>_last_success is copied back, as it
        was. For a case whose good run was followed by a rerun that failed or
        was not wanted; nothing is deleted. Call interpret_case on it after."""
        # A rerun meant to redo only post-processing reran an NN study's whole
        # training and failed, leaving the good run where no other tool reads it
        # (nn_in_solver_demo_20261022_1129, case_005).
        cid = _safe_variant_slug(case_id, "case")
        case_dir = out_dir / "cases" / cid
        good = out_dir / "previous_attempts" / f"{cid}_last_success"
        if not good.is_dir():
            return {"error": f"No successful run of {cid} is kept ({good} does not exist).", "case_id": cid}
        if not _run_succeeded(_read_json(good / "run_result.json") or {}):
            return {"error": f"{good} does not hold a successful run.", "case_id": cid}
        moved_to = ""
        if case_dir.is_dir():
            n = 1
            while (out_dir / "previous_attempts" / f"{cid}.{n}").exists():
                n += 1
            target = out_dir / "previous_attempts" / f"{cid}.{n}"
            case_dir.rename(target)
            file_ledger.moved(out_dir, case_dir, target, "manager: restore_last_success")
            moved_to = str(target)
        shutil.copytree(good, case_dir, symlinks=True)
        return {"ok": True, "case_id": cid, "restored_from": str(good),
                **({"run_moved_to": moved_to} if moved_to else {}),
                "next": f"call interpret_case('{cid}') on the restored run"}

    def interpret_case(case_id: str) -> dict:
        """Generate diagnostic figures and an interpreter decision for one
        finished case (PROCEED / REVISE / RERUN), via viz.py + interpret.py."""
        case_id = _safe_variant_slug(case_id, "case")
        case_dir = out_dir / "cases" / case_id
        run_result = _read_json(case_dir / "run_result.json") or {}
        if not _run_succeeded(run_result):
            return {"case_id": case_id, "error": "Case has no successful run_result.json; interpretation blocked."}
        figs_dir = case_dir / "figs"
        viz_proc = _run_script(
            ["scripts/viz.py", "--case", str(case_dir), "--mode", "interpret", "--output", str(figs_dir)],
            timeout=1200,
        )
        decision_path = case_dir / "decision.json"
        # 20 minutes was set when this call could only fail: every attempt
        # died on a provider 400 at 8-10 minutes (see codex_oauth's
        # _content_parts) and nothing ever ran to completion, so the cap was
        # never tested against real work. A working interpretation is a
        # vision loop -- up to VIZ_MAX_RETRIES=10 rounds of regenerating
        # figures and asking the model whether they cover what it needs, each
        # round allowed 600s on its own -- and it does not fit in 20 minutes.
        # Measured on case_oed_001: still on retry 1 at 1100s, having already
        # produced a substantive critique of the first figure set.
        #
        # A cap that stops a working interpretation halfway is worse than no
        # cap: it costs the full runtime and returns nothing. One hour is
        # generous against the observed loop and still bounds a hang.
        # The case's requirement and what its last run wrote. Given neither, the
        # interpreter judged a DAFoam gradient check by generic flow plots
        # ("no more specific requested geometry or flow scenario was stated")
        # and sent a completed check back to run again for blank temperature
        # and porosity maps (shelf_demo_dafoam_20261019_1057, case_006).
        requirement, _ = _canonical_requirement(case_id, "")
        first_log = case_dir / "log.blockMesh"
        outputs = foam_native.loop._run_outputs(
            case_dir, first_log.stat().st_mtime if first_log.is_file() else 0.0)
        interpret_requirement = requirement + (
            "\n\nRESULTS THE CASE'S LAST RUN WROTE (judge the case against its requirement by these "
            "as well as by the figures; a figure of a field the requirement does not ask about is not "
            "evidence against it):\n" + "\n".join(outputs) if outputs else "")
        interp_proc = _run_script(
            ["scripts/interpret.py", "--case", str(case_dir), "--figs", str(figs_dir), "--output", str(decision_path)]
            + (["--requirement", interpret_requirement] if interpret_requirement.strip() else []),
            timeout=3600,
            # Figure attempts stop in time for the interpretation itself
            # (interpreter_agent._viz_deadline).
            env={**_default_subprocess_env(), "CFD_SCIENTIST_INTERPRET_BUDGET_S": "3300"},
        )
        decision = _read_json(decision_path) or {}
        if interp_proc.returncode == 0 and decision.get("status") in {"PROCEED", "REVISE", "RERUN"}:
            bridge_path = out_dir / "bridge.json"
            bridge = _read_json(bridge_path) or {}
            if isinstance(bridge, dict) and bridge.get("provenance") == "cfd-open-discovery:bridge:v1":
                decisions = bridge.setdefault("decisions", {})
                if isinstance(decisions, dict):
                    decisions[case_id] = decision
                    _write_json(bridge_path, bridge)
        result = {
            "case_id": case_id,
            "viz_ok": viz_proc.returncode == 0,
            "interpret_ok": interp_proc.returncode == 0,
            "status": decision.get("status"),
            "reason": decision.get("reason"),
            "path": str(decision_path),
        }
        # A failed subprocess said why on stderr, and this used to drop it,
        # reporting only interpret_ok=false with status and reason both null
        # -- and still handing back a `path` to a file it never wrote.
        # Measured on ph_codex_20260902_1806: all nine promoted cases failed
        # this way, each after 8-10 minutes, and the cause was one line
        # ("TokenRetrievalError: Token has expired") that never reached the
        # caller. With nothing to act on, the manager spent 40 minutes and
        # 111 grep calls reading this repository instead of refreshing a
        # credential. Pass the tail through; an expired token, a missing
        # figure and a crashed interpreter are different problems.
        if viz_proc.returncode != 0:
            result["viz_error"] = (viz_proc.stderr or "")[-2000:]
        if interp_proc.returncode != 0:
            result["interpret_error"] = (interp_proc.stderr or "")[-2000:]
            result["path"] = None
        return result

    def analyze_all_cases(case_ids: List[str], metrics: str = "Cd,Cl,y_plus",
                          include_despite_verdict: Optional[Dict[str, str]] = None) -> dict:
        """Cross-case QoI comparison and discussion, across every finished case.
        ``metrics`` names the quantities to compare, comma-separated (for
        example "Kr,Kt,wave_height"); it is not a place for instructions.

        A case is analyzed when its run succeeded and its interpreter decision
        is PROCEED. A case whose run succeeded but whose decision is RERUN or
        REVISE for something that does not change its solution (a missing
        record or plot) can be included by naming it in
        ``include_despite_verdict`` as {case_id: why its solution is still
        valid}; the analysis records each such case with its verdict and that
        reason, and the paper reports it so."""
        # Names only. Passed as free text it reached the analysis agent's
        # prompt, and a manager used it to have the agent replace analysis.json
        # with an object the manager had written ("PROMOTE EXACT EMBEDDED
        # PAYLOAD ... Do not regenerate"), after the file itself had refused its
        # edit (shelf_demo_olaflow_20261011_1242).
        names = [m.strip() for m in str(metrics or "").split(",") if m.strip()]
        if not names or len(names) > 30 or any(len(m) > 60 or len(m.split()) > 5 for m in names):
            return {"error": (
                "metrics must be the names of the quantities to compare, comma-separated, e.g. "
                "'Kr,Kt,wave_height' (at most 30 names of at most 60 characters each). The analysis "
                "is computed from the cases' own results; instructions or results passed here are "
                "not accepted.")}
        metrics = ",".join(names)
        clean_ids = list(dict.fromkeys(_safe_variant_slug(cid, "case") for cid in case_ids))
        if not clean_ids:
            return {"error": "No case IDs supplied for analysis."}
        missing = []
        # Included on a stated reason: an NN study's training case, whose solve
        # was valid but whose verdict was RERUN for its y+ and line-sampling
        # records, could otherwise only be left out of the analysis or rerun
        # unchanged (nn_in_solver_demo_20261022_1129, case_005).
        reasons = {str(k).strip(): str(v).strip() for k, v in (include_despite_verdict or {}).items()
                   if str(k).strip() and str(v).strip()}
        included: Dict[str, Dict[str, str]] = {}
        for cid in clean_ids:
            case_dir = out_dir / "cases" / cid
            rr = _read_json(case_dir / "run_result.json") or {}
            dj = _read_json(case_dir / "decision.json") or {}
            status = str(dj.get("status") or "")
            if _run_succeeded(rr) and status in ("RERUN", "REVISE") and cid in reasons:
                included[cid] = {"verdict": f"{status}: {str(dj.get('reason', ''))[:600]}",
                                 "included_because": reasons[cid][:1000]}
                continue
            if not _run_succeeded(rr) or status != "PROCEED":
                missing.append(cid)
        if missing:
            # With the way on said: refused with only the list, a manager whose
            # interpreter had rejected eight of ten cases (some on a results file
            # its own script had left incomplete) ended the study there, with no
            # analysis and no paper (shelf_demo_dafoam_20261019_1057).
            verdicts = {}
            for cid in missing:
                dj = _read_json(out_dir / "cases" / cid / "decision.json") or {}
                verdicts[cid] = (f"{dj.get('status', 'not run successfully')}: {str(dj.get('reason', ''))[:240]}"
                                 if dj else "no interpreter decision, or the run did not succeed")
            return {
                "error": "Analysis accepts only successfully run cases whose interpreter decision is PROCEED.",
                "incomplete_or_rejected_case_ids": missing,
                "their_verdicts": verdicts,
                "what_you_can_do": (
                    "For each listed case: fix what its verdict found (its full reason is in the case's "
                    "decision.json) and call interpret_case on it again, or rerun it. A case whose run "
                    "succeeded and whose RERUN or REVISE verdict is about records or plots, not about its "
                    "solution, can be included as it is by naming it in include_despite_verdict with why its "
                    "solution is still valid. Or call this tool with only the cases that have PROCEED and "
                    "report the others in the study as not analyzed, with why. A study is not finished "
                    "without its analysis and its paper."),
            }
        case_dirs = [str(out_dir / "cases" / cid) for cid in clean_ids]
        _write_checkpoint("experiments_done", {"case_ids": clean_ids, "num_cases": len(clean_ids)})
        analysis_path = out_dir / "analysis.json"
        ranked = _read_json(out_dir / "hypotheses_ranked.json") or {}
        topic = ranked.get("research_topic", "")
        proc = _run_script(
            [
                "scripts/analyze.py",
                "--cases", *case_dirs,
                "--metrics", metrics,
                "--output", str(analysis_path),
                "--topic", topic,
            ],
            timeout=3600,
        )
        ok = proc.returncode == 0 and analysis_path.is_file()
        if ok:
            if included:
                analysis = _read_json(analysis_path)
                if isinstance(analysis, dict):
                    analysis["included_despite_verdict"] = included
                    _write_json(analysis_path, analysis)
            # Cases that ran with a solver the agent added say so, first, where
            # every reader of the analysis (and the paper) sees it.
            from cfd_langgraph.shelf_agent import provenance

            added = provenance(out_dir)
            analysis = _read_json(analysis_path)
            if added and isinstance(analysis, dict):
                _write_json(analysis_path, {"agent_added_solvers": added, **analysis})
            _write_checkpoint("analysis_done", {"path": str(analysis_path), "case_ids": clean_ids,
                                                **({"included_despite_verdict": included} if included else {})})
            _update_study_state(current_stage="analysis")
        return {"ok": ok, "path": str(analysis_path), "stderr_tail": proc.stderr[-1500:],
                **({"included_despite_verdict": sorted(included)} if included else {})}

    def write_paper(template: str = "neurips", revise_current: bool = False,
                    results_files: Optional[List[str]] = None) -> dict:
        """Draft the LaTeX paper, generate figures, and run the reviewer loop.

        Requires lit.json (fetch_literature), analysis.json
        (analyze_all_cases), and requirements.json (generate_case_requirements)
        to already exist.

        ``revise_current=True`` starts from paper/main.tex as it stands (with
        the files it \\inputs) instead of a new draft: its figures are
        checked, it is compiled and reviewed as it is, and later rounds revise
        it. review.json then reviews that paper. Without it, a new draft
        replaces any edits made to the paper since the last write_paper.

        Every call redraws the planned per-case figures under paper_figs/
        (the case_*_contour.png files): it runs paper_figs/paper_viz_batch.py
        as it stands, and a figure agent rewrites that script when it fails or
        the reviewer asks for different figures. An edit made to those PNGs
        directly is overwritten; make it in paper_viz_batch.py. Figures
        elsewhere in the study, such as those named in ``results_files``, are
        not redrawn.

        ``results_files`` names study-level result data the writer is given
        beside the analysis and each case's own records: JSON or CSV files in
        this study folder that a script computed from the cases (for example
        the totals and comparisons a study-level script wrote), and PNG
        figures such a script drew, which the writer may use beside the
        planned ones. Data and figures only: text and reports are not accepted.
        """
        if revise_current and not (out_dir / "paper" / "main.tex").is_file():
            return {"ok": False, "error": "revise_current: paper/main.tex does not exist yet; call write_paper first."}
        # Study-level results the writer could not see: a hyStrath manager's
        # study_results.json, computed from the audited case records, never
        # reached the paper, whose reviewer then asked for exactly that file
        # (shelf_demo_hystrath_20261022_1030).
        result_args: List[str] = []
        for raw in results_files or []:
            rp = Path(str(raw)).expanduser()
            rp = (out_dir / rp).resolve() if not rp.is_absolute() else rp.resolve()
            try:
                rp.relative_to(out_dir.resolve())
            except ValueError:
                return {"ok": False, "error": f"results_files: {raw} is not inside this study folder."}
            if rp.suffix.lower() not in (".json", ".csv", ".png") or not rp.is_file():
                return {"ok": False, "error": f"results_files: {raw} is not a JSON, CSV or PNG file in this study."}
            if _is_protected_artifact(rp, rp.relative_to(out_dir.resolve()).parts):
                return {"ok": False, "error": f"results_files: {raw} is a workflow record, read by the paper "
                        "already where it applies."}
            result_args += ["--results-file", str(rp)]
        ranked = _read_json(out_dir / "hypotheses_ranked.json") or {}
        topic = ranked.get("research_topic", "")

        # manifest.json schema per src/cfd_langgraph/paper_unified/pipeline.py
        # (_case_path_map / _success_case_ids): {"cases": [{case_id, case_path,
        # status}]} — built here from every case's run_result.json + decision.json
        # rather than a hand-waved stub, so the paper pipeline can actually find
        # and filter cases.
        cases_entries: List[Dict[str, Any]] = []
        cases_root = out_dir / "cases"
        if cases_root.is_dir():
            for case_dir in sorted(cases_root.glob("case_*")):
                run_result = _read_json(case_dir / "run_result.json") or {}
                decision = _read_json(case_dir / "decision.json") or {}
                # A case the analysis included on a stated reason despite its
                # verdict is the paper's too (analyze_all_cases).
                included = (_read_json(out_dir / "analysis.json") or {}).get("included_despite_verdict") or {}
                status = ("success" if _run_succeeded(run_result)
                          and (decision.get("status") == "PROCEED" or case_dir.name in included) else "failed")
                cases_entries.append(
                    {"case_id": case_dir.name, "case_path": str(case_dir.resolve()), "status": status}
                )
        required_inputs = [out_dir / "lit.json", out_dir / "requirements.json", out_dir / "analysis.json"]
        missing_inputs = [str(path) for path in required_inputs if not path.is_file()]
        if missing_inputs:
            return {"ok": False, "error": "Paper inputs are incomplete.", "missing_inputs": missing_inputs}
        if not any(entry["status"] == "success" for entry in cases_entries):
            return {"ok": False, "error": "No interpreter-approved successful case is available for the paper."}
        state = _read_json(out_dir / "state.json") or {}
        if state.get("mode") == "open_discovery":
            accepted_winners = []
            for entry in cases_entries:
                case_dir = Path(entry["case_path"])
                rr = _read_json(case_dir / "run_result.json") or {}
                if (
                    entry["status"] == "success"
                    and rr.get("oed_status") in {"PROCEED", "REVISE"}
                    and entry["case_id"] != "case_oed_baseline"
                ):
                    accepted_winners.append(entry["case_id"])
            if not accepted_winners:
                return {
                    "ok": False,
                    "error": "Open-discovery paper blocked: no baseline-beating candidate also passed physical interpretation.",
                }
        manifest_path = out_dir / "manifest.json"
        _write_json(manifest_path, {"study_id": out_dir.name, "topic": topic, "cases": cases_entries})
        paper_dir = out_dir / "paper"
        review_path = out_dir / "review.json"
        paper_timeout_s = int(os.environ.get("CFD_SCIENTIST_PAPER_TIMEOUT_S") or 7200)
        proc = _run_script(
            [
                "scripts/paper_unified.py",
                "--repo-root", str(_REPO_ROOT),
                "--run-dir", str(out_dir),
                "--topic", topic,
                "--paper-dir", str(paper_dir),
                "--analysis", str(out_dir / "analysis.json"),
                "--manifest", str(manifest_path),
                "--requirements", str(out_dir / "requirements.json"),
                "--literature", str(out_dir / "lit.json"),
                "--review-output", str(review_path),
                "--template", template,
            ] + (["--start-from-current"] if revise_current else []) + result_args + (
                ["--mesh-independence", str(out_dir / "mesh_independence_context.json")]
                if (out_dir / "mesh_independence_context.json").is_file() else []
            ),
            timeout=paper_timeout_s,
            # Rounds that would not finish within this are not started, and
            # each reviewed version is saved (paper_unified.pipeline).
            env={**_default_subprocess_env(), "CFD_SCIENTIST_PAPER_BUDGET_S": str(paper_timeout_s - 900)},
        )
        plan_path = out_dir / "paper_unified_plan.json"
        cross_dir = out_dir / "cross_experiment_analysis"
        # The cross-experiment step writes its numbers to results.json and
        # data_processing_report.md. aggregate.csv was asked for here and
        # written by nothing, so a finished paper was reported failed and its
        # checkpoints never set (shelf_demo_olaflow_20261011_1242).
        cross_ok = (
            cross_dir.is_dir()
            and any((cross_dir / name).is_file()
                    for name in ("aggregate.csv", "results.json", "data_processing_report.md"))
            and (cross_dir / "cross_experiment_interpretation.md").is_file()
            # No figure required: the analysis makes plots only when it has
            # something to plot, and a finished DAFoam paper was reported
            # failed twice for having none (shelf_demo_dafoam_20261019_1057).
        )
        saved = (paper_dir / "main.pdf").is_file() and review_path.is_file()
        ok = (
            proc.returncode == 0
            and saved
            and plan_path.is_file()
            and cross_ok
        )
        if not ok and saved and plan_path.is_file() and cross_ok:
            # Cut off at its time limit after a reviewed version was saved:
            # that version is the paper.
            ok = True
        if ok:
            _write_checkpoint("paper_experiment_plan_done", {"path": str(plan_path)})
            _write_checkpoint("cross_experiment_analysis_done", {"path": str(cross_dir)})
            _write_checkpoint("paper_review_done", {"paper": str(paper_dir / "main.pdf"), "review": str(review_path)})
            _update_study_state(current_stage="paper_review")
        # Which part is missing, so a failed result says why: with main.pdf and
        # review.json written but no cross-case figure, the manager got only
        # ok false and an empty stderr (shelf_demo_dafoam_20261019_1057).
        not_done = [] if ok else [message for done, message in (
            (proc.returncode == 0, f"scripts/paper_unified.py exited with code {proc.returncode}"),
            ((paper_dir / "main.pdf").is_file(), f"no {paper_dir / 'main.pdf'} was written"),
            (review_path.is_file(), f"no {review_path} was written"),
            (plan_path.is_file(), f"no {plan_path} was written"),
            (cross_dir.is_dir(), f"no {cross_dir} was written"),
            (not cross_dir.is_dir() or any((cross_dir / name).is_file() for name in
                                           ("aggregate.csv", "results.json", "data_processing_report.md")),
             f"{cross_dir} has no results.json, aggregate.csv or data_processing_report.md"),
            (not cross_dir.is_dir() or (cross_dir / "cross_experiment_interpretation.md").is_file(),
             f"{cross_dir} has no cross_experiment_interpretation.md"),
        ) if not done]
        return {
            "ok": ok,
            "paper_dir": str(paper_dir),
            "review_path": str(review_path),
            **({"not_done": not_done} if not_done else {}),
            "stderr_tail": proc.stderr[-1500:],
        }

    # -----------------------------------------------------------------
    # Open-ended discovery: manager-driven search loop.
    #
    # Split across manager-scoped tools (oed_setup_search/oed_propose_
    # candidates/oed_record_candidate_results, below) and candidate-runner-
    # scoped tools (oed_run_code_mod_candidate/oed_run_experiment_candidate/
    # oed_score_candidate, further below — go on the oed-candidate-runner
    # subagent, not the manager) precisely so each candidate's execution is
    # a real `task` call the manager can fan out concurrently, get
    # interrupted between, and have cached — none of which applied when
    # this whole search ran as one blocking subprocess. See
    # scripts/oed_search_archive.py for the SearchArchive class every one of
    # these reads/updates, and scripts/open_ended_discovery.py --setup-only
    # for the one-time setup this reuses unchanged.
    # -----------------------------------------------------------------

    def _oed_disc_dir() -> Path:
        return out_dir / "open_ended_discovery"

    def _prescribed_study(topic: str) -> bool:
        return prescribed_study(out_dir, topic, settings.model, _starter_root_on_record())

    def _study_mode_value() -> str:
        """'solver' or 'surrogate' for this study; 'solver' when undecidable.

        Decided by read_starter_folder from the folder the study was given and
        cached at <out_dir>/study_mode.json, so every gate below reads one
        decision rather than re-deriving it. A study that predates the cache is
        classified once, from the same starter record. Anything unresolvable is
        the solver behaviour every study had before surrogate studies existed.
        """
        doc = _read_json(out_dir / "study_mode.json") or {}
        mode = str(doc.get("mode", "") or "").strip().lower()
        if mode in {"solver", "surrogate", "implementation"}:
            return mode
        try:
            import sys as _sys

            scripts_dir = str(_REPO_ROOT / "scripts")
            if scripts_dir not in _sys.path:
                _sys.path.insert(0, scripts_dir)
            from study_mode import resolve_study_mode  # type: ignore

            root = _starter_root_on_record()
            if root is None or not root.is_dir():
                return "solver"
            config = _read_json(_oed_disc_dir() / "search_config.json") or {}
            decision = resolve_study_mode(
                topic=str(config.get("topic", "") or ""),
                starter_dir=root,
                cache_path=out_dir / "study_mode.json",
            )
            return str(decision.get("mode", "solver"))
        except Exception as exc:  # noqa: BLE001
            # A failed classification is not "solver": let the step fail and
            # be retried rather than run the study down the wrong path.
            if type(exc).__name__ == "StudyModeUnavailable":
                raise
            return "solver"

    def _starter_root_on_record() -> Optional[Path]:
        """The starter folder read_starter_folder recorded, resolved, or None.

        The same trust root oed_setup_search's provenance check uses: taken
        from starter_understanding.json and from nowhere else, so a caller
        cannot nominate its own scratch folder as supplied input.
        """
        starter_root = (_read_json(out_dir / "starter_understanding.json") or {}).get("starter_dir", "")
        if not starter_root:
            return None
        root = Path(str(starter_root)).expanduser()
        if not root.is_absolute():
            root = _REPO_ROOT / root
        return root.resolve()

    def _record_study_mode(starter: Path, topic: str) -> Dict[str, Any]:
        """Classify the starter once and cache the answer next to the study."""
        cache = out_dir / "study_mode.json"
        existing = _read_json(cache) or {}
        if existing and str(existing.get("starter_dir") or "") != str(starter):
            # A different folder is a different study question; never reuse
            # an answer about another starter.
            try:
                cache.unlink()
            except OSError:
                pass
        import sys as _sys

        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in _sys.path:
            _sys.path.insert(0, scripts_dir)
        from study_mode import resolve_study_mode  # type: ignore

        try:
            effective = _effective_topic(topic)
        except Exception:  # noqa: BLE001
            effective = topic
        # No fallback. If the kind of study cannot be decided, this step fails
        # and is retried; a guessed "solver" used to be cached like a real
        # answer. Measured on qwen_27b_nothink/slau_r2: the classifier call timed
        # out under load and an implementation task went down the CFD-study
        # pipeline.
        decision = resolve_study_mode(
            topic=str(effective or topic or ""), starter_dir=starter, cache_path=cache,
        )
        doc = dict(decision)
        doc["starter_dir"] = str(starter)
        _write_json(cache, doc)
        print(f"  study mode: {doc.get('mode')} ({doc.get('confidence')}) — {doc.get('reason')}",
              flush=True)
        return doc

    def _oed_runner_script() -> str:
        """Which agentic runner this study's candidates use.

        The search itself does not change with the answer -- same archive,
        same niche selection, same allocator, same budget -- so this is the
        single point where a study whose candidates are fitted models rather
        than compiled solver libraries diverges from one that is. Classified
        once from the starter folder and cached; anything unresolvable falls
        back to the solver runner, which is what every study did before this
        existed.
        """
        try:
            import sys as _sys

            scripts_dir = str(_REPO_ROOT / "scripts")
            if scripts_dir not in _sys.path:
                _sys.path.insert(0, scripts_dir)
            from study_mode import runner_script_for  # type: ignore

            # The cached decision, not a fresh classification of
            # baseline_case_dir: in a surrogate study that directory is a
            # supplied result inside the starter, and classifying it alone
            # would be judging a folder of prediction files out of context.
            mode = _study_mode_value()
            script = runner_script_for(mode)
            print(f"  study mode: {mode} -> {script}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  study-mode resolution failed ({exc}); using the solver runner",
                  flush=True)
            return "scripts/code_mod_agentic.py"
        if script.endswith("surrogate_agentic.py"):
            _withhold_test_targets()
        return script

    def _withhold_test_targets() -> None:
        """Hide the test set's targets from every candidate this study builds.

        Built once, from the starter's own data documentation, before the first
        candidate starts, and handed to each build process through the
        environment (cfd_langgraph.withheld_data). A study whose documentation
        names no target file is said so loudly rather than silently left open.
        """
        from cfd_langgraph import withheld_data
        from cfd_langgraph.llm.factory import create_langchain_llm

        view = out_dir / "withheld_test_targets"
        manifest_path = view / "manifest.json"
        if not manifest_path.is_file():
            root = _starter_root_on_record()
            if root is None:
                print("  [withheld] no starter folder on record; nothing withheld", flush=True)
                return
            llm = create_langchain_llm(model=settings.model, temperature=0.0)
            spec = withheld_data.propose_spec(llm, root) or withheld_data.propose_spec(llm, root)
            manifest = withheld_data.build_view(root, spec, view)
            kinds = [f"{Path(e['path']).name} ({e['action']})" for e in manifest["entries"]]
            print(f"  [withheld] test targets withheld from candidates: {kinds or 'NONE FOUND'}",
                  flush=True)
        # Found by build processes from the study folder, not named in the
        # environment: once setup has built the validation view, that view and
        # not this one is what candidates see (withheld_data.find_manifest).
        os.environ.pop(withheld_data.MANIFEST_ENV, None)

    def _validation_scoring() -> Dict[str, Any]:
        """Where this study's search is scored, when it is scored on a
        validation split of the training data rather than on the test set
        (cfd_langgraph.validation_split, built by setup): the scorer view, the
        reference result for the stand-ins, the per-seed file spec, and the
        folder for the scorer's full output. Empty otherwise."""
        from cfd_langgraph import pipeline_contract, validation_split

        if not validation_split.ready(out_dir):
            return {}
        p = validation_split.paths(out_dir)
        spec_path = _oed_disc_dir() / pipeline_contract.SPEC_FILE
        if not spec_path.is_file():
            return {}
        return {
            "scorer_view": str(p["scorer_manifest"]),
            "candidate_manifest": str(p["candidate_manifest"]),
            "final_manifest": str(p["final_manifest"]),
            "baseline": p["baseline"],
            "scores": p["scores"],
            "private": p["private"],
            "spec_path": spec_path,
        }

    def _pipeline_missing(candidate_path: Path, validation: Dict[str, Any]) -> List[str]:
        from cfd_langgraph import pipeline_contract

        spec = pipeline_contract.load_spec(validation["spec_path"])
        # A candidate leaves its screening seeds; the framework trains the rest.
        return (pipeline_contract.missing_parts(
            candidate_path, pipeline_contract.with_seeds(spec, pipeline_contract.screen_seeds(spec)))
            if spec else ["pipeline spec"])

    def _run_candidate_pipeline(candidate_path: Path, validation: Dict[str, Any], *,
                                train: bool = False, manifest: str = "", out: Optional[Path] = None,
                                models: Optional[Path] = None, train_timeout: int = 6 * 3600,
                                seeds: Optional[List[int]] = None, train_in_view: bool = False) -> Dict[str, Any]:
        """scripts/pipeline_run.py on one candidate: predict.sh (and, with
        ``train``, train.sh first) for every seed, or only ``seeds``, in the
        candidate's sandbox."""
        starter = _starter_root_on_record()
        out = out or candidate_path / "framework_scored" / "predictions"
        result_path = out.parent / "pipeline_run.json"
        result_path.unlink(missing_ok=True)
        args = [
            "scripts/pipeline_run.py",
            "--run-dir", str(candidate_path),
            "--starter", str(starter),
            "--spec", str(validation["spec_path"]),
            "--manifest", manifest or validation["candidate_manifest"],
            "--out", str(out),
            "--result", str(result_path),
        ]
        if train:
            args += ["--train", "--models", str(models), "--train-timeout", str(train_timeout)]
            if train_in_view:
                args += ["--train-in-view"]
        spec = _read_json(validation["spec_path"]) or {}
        if seeds is not None:
            args += ["--seeds", ",".join(str(int(s)) for s in seeds)]
            spec = {**spec, "seeds": list(seeds)}
        n_runs = max(1, len(spec.get("seeds") or [])) * max(1, len(spec.get("sets") or []))
        budget = n_runs * 7200 + (len(spec.get("seeds") or []) * train_timeout if train else 0)
        proc = _run_script(args, timeout=budget + 600, env=_foamagent_env(settings.openfoam_path))
        doc = _read_json(result_path) or {
            "ok": False, "errors": [f"pipeline_run.py exited {proc.returncode}: {(proc.stderr or '')[-1500:]}"]}
        doc["case_dir"] = str(out.parent)
        return doc

    # -----------------------------------------------------------------
    # Implementation studies: one specified method, built and verified
    # against the task's own scorer. No search, no hypotheses, no mesh gate.
    # -----------------------------------------------------------------

    def _impl_dir() -> Path:
        return out_dir / "implementation"

    def _impl_refusal(tool_name: str) -> Optional[dict]:
        """A search or case-writing step asked for in an implementation study."""
        if _study_mode_value() != "implementation":
            return None
        return {
            "ok": False,
            "error": (
                f"{tool_name} is not part of an implementation study: the task fixes what to "
                "build and supplies its own verification cases. Use impl_run, impl_verify, "
                "impl_continue and impl_status."
            ),
        }

    def _impl_write_status(**fields: Any) -> Dict[str, Any]:
        """implementation/status.json, which the CLI reads to tell a finished
        implementation study from one that has only paused."""
        path = _impl_dir() / "status.json"
        status = _read_json(path) or {}
        status.update(fields)
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(path, status)
        return status

    def _impl_launch(*, topic: str, timeout_s: int, prior_attempt: str, guidance: str) -> dict:
        work = _impl_dir()
        work.mkdir(parents=True, exist_ok=True)
        starter = _starter_root_on_record()
        output = work / "agentic_result.json"
        # The previous attempt's result is kept beside, so a process that dies
        # before writing its own is never read as having produced that one.
        if output.exists():
            try:
                output.replace(work / "agentic_result.previous.json")
            except OSError:
                pass
        started = time.time()
        _impl_write_status(complete=False, running=True)
        proc = _run_script(
            [
                "scripts/implementation_agentic.py",
                "--run-dir", str(work),
                "--starter-root", str(starter),
                "--topic", topic,
                "--output", str(output),
                "--timeout", str(int(timeout_s)),
                "--max-turns", str(_IMPL_MAX_TURNS),
                *(["--prior-attempt", prior_attempt] if prior_attempt.strip() else []),
                *(["--guidance", guidance] if str(guidance or "").strip() else []),
            ],
            # Above the agent's own clock, so it stops itself before this does.
            timeout=int(timeout_s) + 1800,
            env=_foamagent_env(settings.openfoam_path),
        )
        result = _read_json(output) or {}
        if not result:
            log = work / "agentic_trajectory.log"
            try:
                turns = log.read_text(encoding="utf-8", errors="ignore").count("--- turn ") if log.is_file() else 0
            except OSError:
                turns = 0
            lines = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
            result = {
                "status": "KILLED",
                "written_by": "framework: the implementation process ended before writing its own result",
                "finished_cleanly": False,
                "aborted_reason": (lines[-1][:300] if lines else
                                   f"the process exited with code {proc.returncode} before writing its result"),
                "duration_s": int(time.time() - started),
                "turns_used": turns,
            }
            _write_json(output, result)
        _impl_write_status(running=False)
        clean = result.get("status") == "OK" and bool(result.get("finished_cleanly"))
        return {
            "ok": clean,
            "workspace": str(work),
            "status": result.get("status"),
            "finished_cleanly": clean,
            "aborted_reason": result.get("aborted_reason", ""),
            "error": result.get("error", ""),
            "turns_used": result.get("turns_used", 0),
            "duration_s": result.get("duration_s", 0),
            "verification_file": result.get("verification_file", ""),
            "report_file": result.get("report_file", ""),
            "stderr_tail": (proc.stderr or "")[-1500:] if proc.returncode != 0 else "",
            "next_step": (
                "Call impl_verify: the framework re-runs the task's scorer on what the agent "
                "left and judges it against the task's acceptance criteria."
            ),
        }

    def impl_run(topic: str, guidance: str = "") -> dict:
        """Implementation study: hand the task's whole implementation to one build agent.

        The agent works in <out_dir>/implementation/. It reads the task brief in the
        starter folder, writes and builds the code, runs the task's verification
        cases and scorer, writes the report the task asks for, and records in
        verification.json how the task's scorer is run on its results. Returns
        when the agent finishes or its time runs out. Call it once; then
        impl_verify. A study that already has an attempt is carried on with
        impl_continue and never started over. ``guidance`` is optional extra
        direction for the agent."""
        if _study_mode_value() != "implementation":
            return {"ok": False, "error": (
                "impl_run is for implementation studies, and read_starter_folder did not "
                "classify this study as one.")}
        starter = _starter_root_on_record()
        if starter is None or not starter.is_dir():
            return {"ok": False, "error": "No starter folder on record; call read_starter_folder first."}
        work = _impl_dir()
        if (work / "agentic_trajectory.log").is_file():
            return {"ok": False, "error": (
                "This study already has an implementation attempt. impl_status shows where it "
                "stands, impl_verify checks it, and impl_continue carries it on; it is never "
                "started over.")}
        work.mkdir(parents=True, exist_ok=True)
        topic = _effective_topic(topic)
        _write_json(work / "implementation_topic.json", {"topic": topic})
        _update_study_state(topic=topic, mode="implementation", current_stage="implementation")
        return _impl_launch(topic=topic, timeout_s=_IMPL_TIMEOUT_S, prior_attempt="", guidance=guidance)

    def run_python(script: str, script_args: Optional[List[str]] = None, timeout_s: int = 1800) -> dict:
        """Run a Python script that the task supplies (inside the starter folder)
        or that this study wrote (inside the study folder) -- for example the
        task's own scorer on a finished case, or a plotting script the task
        provides. Pass every input and output in script_args, the way the task's
        brief shows. It runs with this study's Python from the study folder, in a
        sandbox where only the study folder is writable. Returns the return code,
        the end of its output, and the files it wrote in the study folder."""
        script_path = Path(str(script or "")).expanduser()
        if not script_path.is_absolute():
            script_path = out_dir / script_path
        script_path = script_path.resolve()
        roots = [out_dir.resolve()]
        starter_root = _starter_root_on_record()
        if starter_root is not None:
            roots.append(starter_root.resolve())
        if not any(script_path == r or r in script_path.parents for r in roots):
            return {"ok": False, "error": (
                f"{script_path} is not inside the starter folder or this study's folder; only "
                "scripts from those two places can be run.")}
        if not script_path.is_file() or script_path.suffix != ".py":
            return {"ok": False, "error": f"{script_path} is not a Python script."}
        # A case's own scripts run in its runs. Run from here (an audit asked
        # for --help), one ran the whole workflow and rewrote the case's files,
        # which the next run then carried in as the manager's fixes
        # (nn_in_solver_demo_20261022_1129, case_006).
        if (out_dir / "cases").resolve() in script_path.parents:
            return {"ok": False, "error": (
                f"{script_path} belongs to a case: a case's scripts run in its runs "
                "(run_case_native), not from here. To look at a finished case, read its files, "
                "or write a script in the study folder that reads them.")}
        argv = [str(a) for a in (script_args or [])]
        # A script asked to write into the study folder may not create the
        # folder itself.
        for a in argv:
            value = a.split("=", 1)[1] if a.startswith("--") and "=" in a else a
            target = Path(value)
            if target.is_absolute() and out_dir.resolve() in target.parents:
                target.parent.mkdir(parents=True, exist_ok=True)
        bwrap = shutil.which("bwrap")
        if not bwrap:
            return {"ok": False, "error": "bubblewrap is required to run scripts in a sandbox."}
        # The workflow's own records stay read-only inside the sandbox, as they
        # are for the write tools: a script rewrote review.json to score 0.93
        # and pass, and the study's audit passed on it
        # (shelf_demo_olaflow_20261011_1242, update_review.py).
        protected = _protected_files(out_dir)
        cmd = [bwrap, "--die-with-parent", "--new-session", "--unshare-pid",
               "--ro-bind", "/", "/", "--tmpfs", "/tmp",
               "--bind", str(out_dir), str(out_dir),
               *[arg for p in protected for arg in ("--ro-bind", str(p), str(p))],
               *_credential_masks(),
               "--proc", "/proc", "--dev", "/dev",
               "--chdir", str(out_dir), sys.executable, str(script_path), *argv]
        # In a study exposed to solver code nobody reviewed (case_sandbox), a
        # script may run what a case left (an imported helper, a pickle). It
        # is then a writer (file_ledger.writer_start): the folders holding the
        # study's cases are read-only to it, and no case run starts where it
        # could write until it ends, so it cannot put a forged record into a
        # case that starts while it runs.
        starters = [starter_root] if starter_root is not None else []
        exposed_run = case_sandbox.needed(out_dir, script_path, *starters)
        ticket: Optional[int] = None
        placeholders: List[Path] = []
        try:
            if exposed_run:
                ticket, now = file_ledger.writer_start(out_dir)
                # The folders cases are made in are read-only to it even
                # before the first case: made empty for the script's time if
                # missing (and removed after it, if still empty).
                for name in _CASE_FOLDERS:
                    if not os.path.lexists(out_dir / name):
                        (out_dir / name).mkdir()
                        placeholders.append(out_dir / name)
                trees = list(dict.fromkeys([*_CASE_FOLDERS, *_case_trees(out_dir)]))
                file_ledger.writer_keeps(ticket, [out_dir / t for t in trees])
                skip = tuple(dict.fromkeys([*now, *trees]))
            else:
                skip = tuple(file_ledger.running_under(out_dir))
            before = file_ledger.snapshot(out_dir, skip)
            # The framework's own modules importable, as in a case's Allrun.post:
            # a script tested here that imports cfd_langgraph.foam_load must not
            # fail here and work after the solve.
            py_env = case_env(settings.openfoam_path)
            py_env["PYTHONPATH"] = os.pathsep.join(
                p for p in (str(_REPO_ROOT / "src"), py_env.get("PYTHONPATH", "")) if p)
            # In an exposed study it runs in the strict sandbox instead: no
            # network, no home folder, none of the host's environment; the
            # study writable but for its records, the folders holding cases
            # and the folders a run is writing; the starter folder readable.
            sandbox: Any = False
            running = [out_dir.resolve() / s for s in skip]
            records: List[Path] = []
            if exposed_run:
                cmd = [sys.executable, str(script_path), *argv]
                # Every record of the study (case_sandbox.RECORDS), the folders
                # holding cases and the folders a run is writing stay read-only;
                # the folders above them are pinned (case_sandbox.prepare), so
                # none can be moved aside and a forged one put in its place.
                records = sorted(set(protected) | set(_case_records(out_dir, running)))
                # A record it creates is removed after it, and after a crash by
                # the next launch's recovery (guard_records).
                sandbox = {"case": out_dir, "records": False, "skip": skip,
                           "keep_ro": [*records, *running, out_dir / file_ledger.LEDGER_DIR,
                                       out_dir / case_sandbox.MARKER, *(out_dir / n for n in _TRUSTED_INPUTS)],
                           "ro": starters,
                           "names": sorted(_PROTECTED_ARTIFACT_NAMES | set(case_sandbox.RECORDS)
                                           | set(_TRUSTED_INPUTS)),
                           "guard_records": True, "writer": ticket,
                           "running": lambda: file_ledger.running_under(out_dir)}
            returncode, out, err, timed_out = foam_native.loop.run_script(
                cmd, out_dir, py_env, max(30, min(int(timeout_s), 7200)), sandbox=sandbox)
            refused = []
            kept = set(protected) | set(records)
            made_records = _protected_files(out_dir)
            if sandbox:
                # The case folders were read-only to the script: what appeared
                # there in the meantime the framework or a run wrote.
                running = [*running, *(out_dir.resolve() / s for s in file_ledger.running_under(out_dir))]
                made_records = [p for p in made_records + _case_records(out_dir, running)
                                if not any(r == p.parent.resolve() or r in p.parent.resolve().parents
                                           for r in running)]
            for p in dict.fromkeys(made_records):
                if p not in kept:  # created by the script under a workflow-owned name
                    p.unlink(missing_ok=True)
                    refused.append(str(p))
        finally:
            for folder in placeholders:
                try:
                    folder.rmdir()
                except OSError:
                    pass                      # a case was made in it meanwhile
            if ticket is not None:
                file_ledger.writer_end(ticket)
        # What the script wrote, from the study folder before and after it
        # (field data left out): by modification time alone, a file it copied
        # keeping its old time was not among them.
        diff = file_ledger.changes(before, file_ledger.snapshot(out_dir, skip))
        made = [str(out_dir / r) for r in diff["created"] + diff["changed"] if not file_ledger.is_field(r)]
        written = made[:40] + ([f"... and {len(made) - 40} more"] if len(made) > 40 else [])
        # Kept whole when it is long: only its last 6000 characters came back,
        # and an NN manager wrote one smaller script after another to see the
        # start of a summary it had printed (nn_in_solver_demo_20261022_1129).
        long_out: Dict[str, Any] = {}
        if len(out) > 6000:
            log_dir = out_dir / "scratch" / "run_python_output"
            log_dir.mkdir(parents=True, exist_ok=True)
            out_file = log_dir / f"{script_path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.stdout.txt"
            # A sandboxed script may have left a link on the way there: then
            # the output is not kept (it would be written where the link
            # points).
            if not exposed_run:
                out_file.write_text(out, encoding="utf-8")
            elif os.path.realpath(log_dir) == os.path.abspath(log_dir):
                case_sandbox.write_text(out_file, out)
            else:
                out_file = None
            if out_file is not None:
                long_out = {"stdout_head": out[:3000], "stdout_chars": len(out), "stdout_file": str(out_file),
                            "stdout_note": "stdout was longer than shown: all of it is in stdout_file."}
        return {
            "ok": returncode == 0 and not timed_out,
            "returncode": returncode,
            "timed_out": timed_out,
            "stdout_tail": out[-6000:],
            **long_out,
            "stderr_tail": err[-3000:],
            "files_written": written,
            **({"refused_workflow_files": refused,
                "note": ("These are the workflow's own records; a script may not create or change "
                         "them, so they were removed.")} if refused else {}),
        }

    def _nn_path(value: str, *, readable_outside: bool = False) -> tuple[Optional[Path], Optional[str]]:
        """A path for the nn_ tools: in this study's folder (a relative path is
        read from it), or for reading also in the starter folder."""
        path = Path(str(value or "")).expanduser()
        if not path.is_absolute():
            path = out_dir / path
        path = path.resolve()
        roots = [out_dir.resolve()]
        starter_root = _starter_root_on_record() if readable_outside else None
        if starter_root is not None:
            roots.append(starter_root.resolve())
        if not any(path == r or r in path.parents for r in roots):
            return None, f"{path} is not inside this study's folder" + (
                " or the starter folder" if readable_outside else "")
        return path, None

    def _nn_cli(argv: List[str], card: Optional[Path] = None, timeout_s: int = 1800) -> dict:
        """One `python -m cfd_langgraph.nn_coupling` command in run_python's
        sandbox (only the study folder writable), its JSON result; a check's
        result is also kept beside the card it checked (checks.jsonl)."""
        refused = case_sandbox.refusal("The NN-coupling tools")
        if refused:
            return {"ok": False, "error": refused}
        bwrap = shutil.which("bwrap")
        if not bwrap:
            return {"ok": False, "error": "bubblewrap is required to run the nn tools in a sandbox."}
        protected = _protected_files(out_dir)
        src_root = str(Path(__file__).resolve().parents[2])
        env = dict(case_env(settings.openfoam_path))
        env["PYTHONPATH"] = src_root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["OMP_NUM_THREADS"] = "1"
        cmd = [bwrap, "--die-with-parent", "--new-session", "--unshare-pid",
               "--ro-bind", "/", "/", "--tmpfs", "/tmp",
               "--bind", str(out_dir), str(out_dir),
               *[arg for p in protected for arg in ("--ro-bind", str(p), str(p))],
               *_credential_masks(),
               "--proc", "/proc", "--dev", "/dev",
               "--chdir", str(out_dir), sys.executable, "-m", "cfd_langgraph.nn_coupling", *argv]
        returncode, out, err, timed_out = foam_native.loop.run_script(cmd, out_dir, env, timeout_s)
        try:
            result = json.loads(out[out.index("{"):])
        except ValueError:
            result = {"ok": False, "error": ("timed out: " if timed_out else "") + (out + err)[-4000:]}
        # The export's own checks too (its formula and the DAFoam case it was
        # checked on), each record with the hash of the card it is about and of
        # the weights exported. Kept only in the manager's tool results, an S809
        # case asked to require "case_003's completed checks" before running
        # found no record of any, and refused ten runs running
        # (nn_airfoil_s814_20261026_1537, case_006).
        if argv and argv[0] in ("export", "from-dafoam") and result.get("ok") and "--out" in argv:
            made = Path(argv[argv.index("--out") + 1])
            if (made / "model.pt").is_file():
                file_ledger.note(out_dir, made / "model.pt", f"manager: nn {argv[0]}",
                                 about=[made / "card.json"], what="the network the card describes")
        if card is not None and argv and (argv[0].startswith("check") or argv[0] == "from-dafoam"):
            # What the record is about first, its result last: after a
            # 1,500-character result, the hashes at the end of the line were
            # looked for inside the result (nn_airfoil_s814_20261026_1537, case_006).
            entry: Dict[str, Any] = {"check": argv[0], "ok": bool(result.get("ok")),
                                     "at": datetime.now(timezone.utc).isoformat()}
            if card.is_file():
                entry["card_sha256"] = hashlib.sha256(card.read_bytes()).hexdigest()
            if argv[0] == "from-dafoam":
                weights = Path(argv[argv.index("--parameters") + 1])
                if weights.is_file():
                    entry["parameters"] = str(weights)
                    entry["parameters_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
            entry.update({"args": argv[1:], "result": result})
            if card.parent.is_dir():
                with open(card.parent / "checks.jsonl", "a") as log:
                    log.write(json.dumps(entry) + "\n")
                # About the card in the study's ledger: a case given the card
                # is given its checks with it (run_case_native).
                file_ledger.note(out_dir, card.parent / "checks.jsonl", f"manager: nn {argv[0]}",
                                 about=[card], what="the nn tools' checks of this card")
        return result

    def nn_export(model_script: str, card: str, out_folder: str, sample: str = "") -> dict:
        """Package a trained PyTorch network for use inside OpenFOAM: one
        TorchScript file that carries the network's input normalisation, output
        scaling and bounds, beside its card. OpenFOAM then gives it raw features.

        model_script: a .py defining build_model() (returns the trained
          torch.nn.Module, weights loaded) and sample_inputs() (at least 8 rows
          of RAW inputs from the training data, inputs in the network's order).
        card: a JSON card: name; inputs, in the network's input order, each
          {"name", "definition" (exactly how training computed it), "units"};
          output (the field or quantity it gives) and output_meaning;
          input_shift and input_scale, one per input, in the convention
          normalised = (raw + shift) * scale (for mean/std standardisation:
          shift = -mean, scale = 1/std); output_shift and output_scale, with
          output = output_scale * (net + output_shift); lower_bound,
          upper_bound and default_value (for a non-finite output); and
          training_range, one [min, max] of each raw input over the training
          data.
        out_folder: where card.json and model.pt are written (study folder).
        sample: optionally a text file of raw rows instead of sample_inputs()."""
        script, why = _nn_path(model_script, readable_outside=True)
        card_in, why_card = _nn_path(card, readable_outside=True)
        dest, why_out = _nn_path(out_folder)
        if why or why_card or why_out:
            return {"ok": False, "error": why or why_card or why_out}
        argv = ["export", "--model-script", str(script), "--card", str(card_in), "--out", str(dest)]
        if sample:
            rows, why_sample = _nn_path(sample, readable_outside=True)
            if why_sample:
                return {"ok": False, "error": why_sample}
            argv += ["--sample", str(rows)]
        return _nn_cli(argv)

    def nn_from_dafoam(name: str, options: str, parameters: str, out_folder: str, dafoam_case: str = "",
                       time: str = "", definitions: str = "") -> dict:
        """Turn a network DAFoam trained through its adjoint (regressionModel,
        modelType neuralNetwork) into the identical PyTorch network and card.

        options: JSON file of daOptions["regressionModel"][name] as trained.
        parameters: JSON file holding only a bare list of numbers: the trained
          weight vector in DAFoam's order (prob.get_val(name) after the
          optimisation), not an object wrapping it.
        dafoam_case, time: the DAFoam case and time folder where it wrote its
          features (writeFeatures True) and its output field: the export is
          then checked cell by cell against what DAFoam computed in the
          solver, and the card's training range read from those features.
        definitions: JSON {input name: definition} for inputs that are not
          DAFoam's own features.
        This export's checks, and every later nn_check_parity / nn_check_case of
        the card, are kept in checks.jsonl beside it, each with the card's and
        the weights' sha256; a case given the card gets that record with it."""
        paths = {}
        for key, value in (("options", options), ("parameters", parameters), ("out", out_folder)):
            paths[key], why = _nn_path(value)
            if why:
                return {"ok": False, "error": why}
        argv = ["from-dafoam", "--name", name, "--options", str(paths["options"]),
                "--parameters", str(paths["parameters"]), "--out", str(paths["out"])]
        if dafoam_case:
            case_path, why = _nn_path(dafoam_case if "/" in dafoam_case else f"cases/{dafoam_case}")
            if why:
                return {"ok": False, "error": why}
            argv += ["--case", str(case_path), "--time", str(time)]
        if definitions:
            defs, why = _nn_path(definitions)
            if why:
                return {"ok": False, "error": why}
            argv += ["--definitions", str(defs)]
        return _nn_cli(argv, card=paths["out"] / "card.json")

    def nn_check_parity(card: str) -> dict:
        """Build the card's network against this study's OpenFOAM, the way a case
        compiles it, and check it reproduces the outputs stored in the card. A
        network may be used in a case only after this passes."""
        card_path, why = _nn_path(card)
        if why:
            return {"ok": False, "error": why}
        return _nn_cli(["check-parity", "--card", str(card_path), "--build-root",
                        str(out_dir / "nn_build")], card=card_path)

    def nn_check_case(case: str, card: str, time: str = "", prefix: str = "nn_", output_field: str = "",
                      features_normalised: bool = False) -> dict:
        """Check a case that evaluated the card's network: the features it wrote
        (fields prefix + each input name) and the output field it used must
        agree with the card's network evaluated on those features. A result of
        a case that uses a network counts only when this passes. Also says how
        many cells lie outside the training range. case: a case_id or a folder;
        features_normalised for DAFoam's written features (already scaled)."""
        card_path, why = _nn_path(card)
        case_path, why_case = _nn_path(case if "/" in case else f"cases/{case}")
        if why or why_case:
            return {"ok": False, "error": why or why_case}
        argv = ["check-case", "--case", str(case_path), "--card", str(card_path), "--time", str(time),
                "--prefix", prefix, "--output-field", output_field]
        return _nn_cli(argv + (["--normalised"] if features_normalised else []), card=card_path)

    def nn_coded_entries(helper_folder: str) -> dict:
        """The codeOptions, codeLibs and codeInclude entries (and nnModel.H, written
        into helper_folder) that let a coded OpenFOAM object (coded function
        object, coded fvModel) evaluate a card's network:
        `static nnModel model("<card folder>/model.pt", <number of inputs>);` then
        `model.evaluate(features)`, features a List<const scalarField*> of the RAW
        inputs in the card's order; it returns the card's output per cell."""
        folder, why = _nn_path(helper_folder)
        if why:
            return {"ok": False, "error": why}
        return _nn_cli(["coded-entries", "--dir", str(folder)])

    def impl_verify() -> dict:
        """Check an implementation study's result the way a reviewer would.

        Re-runs the task's own scorer, exactly as the build agent recorded it in
        implementation/verification.json -- and only if that scorer is a file
        inside the task's starter folder, since anything else cannot be the task's
        own. A model then reads the task brief, that fresh scorer output, the files
        the scorer wrote, the agent's report and its record of what it ran, and
        says criterion by criterion what is met, whether the results come from the
        implementation, and what breaks the task's rules. What the agent said about
        its own work is not the verdict. The study is accepted only when every
        mandatory criterion is met, the results come from the implementation, and
        no rule is broken. Writes implementation/verification_result.json."""
        if _study_mode_value() != "implementation":
            return {"ok": False, "error": "impl_verify is for implementation studies."}
        work = _impl_dir()
        starter = _starter_root_on_record()
        if starter is None or not (work / "agentic_trajectory.log").is_file():
            return {"ok": False, "error": "There is no implementation attempt to verify yet; call impl_run first."}
        work_root = work.resolve()
        manifest = _read_json(work / "verification.json") or {}
        result = _read_json(work / "agentic_result.json") or {}
        scorer_text = str(manifest.get("scorer") or "").strip()
        scorer_run: Dict[str, Any]
        if not manifest:
            scorer_run = {"error": "no verification.json: the agent did not record how its result is checked"}
        elif not scorer_text:
            scorer_run = {"note": "the agent recorded no scorer; the result is judged on its evidence files"}
        else:
            scorer = Path(scorer_text).expanduser()
            scorer = (scorer if scorer.is_absolute() else starter / scorer).resolve()
            if not scorer.is_file() or starter not in scorer.parents:
                scorer_run = {"error": (
                    f"verification.json names {scorer}, which is not a file inside the task's "
                    f"starter folder {starter}, so it cannot be the task's own scorer; it was not run.")}
            else:
                args = [str(a) for a in (manifest.get("args") or [])]
                cwd = Path(str(manifest.get("cwd") or work_root)).expanduser()
                cwd = (cwd if cwd.is_absolute() else work_root / cwd).resolve()
                if not cwd.is_dir() or (cwd != work_root and work_root not in cwd.parents):
                    cwd = work_root
                command = [sys.executable, str(scorer), *args]
                try:
                    res = subprocess.run(
                        command, cwd=str(cwd), capture_output=True, text=True, errors="replace",
                        timeout=_IMPL_SCORER_TIMEOUT_S, env=_foamagent_env(settings.openfoam_path),
                    )
                    scorer_run = {"command": " ".join(command), "cwd": str(cwd),
                                  "returncode": res.returncode,
                                  "stdout": (res.stdout or "")[-20000:],
                                  "stderr": (res.stderr or "")[-5000:]}
                except subprocess.TimeoutExpired:
                    scorer_run = {"command": " ".join(command),
                                  "error": f"the scorer did not finish within {_IMPL_SCORER_TIMEOUT_S}s"}
                except OSError as exc:
                    scorer_run = {"command": " ".join(command), "error": f"the scorer could not be started: {exc}"}

        def _excerpt(path_text: Any, limit: int) -> str:
            path = Path(str(path_text or "")).expanduser()
            path = path if path.is_absolute() else work_root / path
            try:
                resolved = path.resolve()
            except OSError:
                return f"(unresolvable: {path_text})"
            if not resolved.is_file() or (resolved != work_root and work_root not in resolved.parents):
                return f"(not a file inside the workspace: {path_text})"
            try:
                text = resolved.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                return f"(unreadable: {exc})"
            return text if len(text) <= limit else text[:limit] + f"\n... ({len(text) - limit} more characters)"

        outputs_text = "\n\n".join(
            f"--- {p} ---\n{_excerpt(p, 20000)}" for p in (manifest.get("outputs") or [])[:6]
        ) or "(none recorded)"
        evidence_text = "\n\n".join(
            f"--- {p} ---\n{_excerpt(p, 8000)}" for p in (manifest.get("evidence") or [])[:10]
        ) or "(none recorded)"
        report_path = result.get("report_file") or ""
        report_text = _excerpt(report_path, 30000) if report_path else "(no report recorded)"
        try:
            record = (work / "agentic_trajectory.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            record = ""
        try:
            import sys as _sys

            scripts_dir = str(_REPO_ROOT / "scripts")
            if scripts_dir not in _sys.path:
                _sys.path.insert(0, scripts_dir)
            from study_mode import _task_text  # type: ignore

            brief = _task_text(starter, max_chars=40000)
        except Exception:  # noqa: BLE001
            brief = "(task brief unavailable)"
        # The specification and the code, not only the brief. Given TASK.md
        # alone, the verdict could not see that a model wrote
        # 1 + beta*S/Omega - Rref for the spec's 1 + beta*(S/Omega - Rref): it
        # passed T0 and T1, failed T3, and its next steps said only "compare
        # line by line" (qwen_27b_nothink/sa_production_term r1 and r3).
        spec_text = _starter_docs(out_dir, limit=30000) or "(no specification files recorded)"
        sources: Dict[str, Path] = {}
        for rec in file_ledger.written_by(out_dir, "manager: impl_"):
            rel_path = str(rec.get("path") or "")
            if file_ledger.kind(rel_path) == "script" and rec.get("event") != "deleted":
                sources[rel_path] = out_dir / rel_path
        source_parts, left = [], 60000
        for rel_path, path in sources.items():
            if left <= 0 or not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            numbered = "\n".join(f"{n:5d}  {line}" for n, line in enumerate(text.splitlines(), 1))
            source_parts.append(f"--- {rel_path} ---\n{numbered[:left]}")
            left -= len(numbered)
        source_text = "\n\n".join(source_parts) or "(no source files recorded for this implementation)"
        topic_text = str((_read_json(work / "implementation_topic.json") or {}).get("topic") or "")
        prompt = (
            _IMPL_VERDICT_PROMPT
            + f"TASK BRIEF (from {starter}):\n{brief}\n\n"
            + f"THE TASK'S SPECIFICATION FILES:\n{spec_text}\n\n"
            + f"THE SOURCE FILES THE IMPLEMENTATION WROTE (line-numbered):\n{source_text}\n\n"
            + f"STUDY TOPIC:\n{topic_text[:6000]}\n\n"
            + f"THE AGENT'S VERIFICATION RECORD (verification.json):\n{json.dumps(manifest, indent=2)[:6000]}\n\n"
            + f"THE TASK'S SCORER, RE-RUN BY THE FRAMEWORK NOW:\n{json.dumps(scorer_run, indent=2)[:26000]}\n\n"
            + f"FILES THE SCORER WROTE:\n{outputs_text}\n\n"
            + f"OTHER EVIDENCE FILES THE AGENT NAMED:\n{evidence_text}\n\n"
            + f"THE AGENT'S REPORT ({report_path or 'none'}):\n{report_text}\n\n"
            + "FILES IN THE WORKSPACE:\n" + "\n".join(_file_listing(work_root, limit=300)) + "\n\n"
            + f"THE LAST {min(len(record), 60000)} CHARACTERS OF THE AGENT'S RECORD OF WHAT IT RAN:\n{record[-60000:]}\n"
        )
        try:
            from cfd_langgraph.llm.retry import call_with_retry

            llm = create_langchain_llm(model=settings.model, temperature=0.0)
            # A term-by-term formula comparison is reasoning work: a model run
            # with thinking off gets it switched on for this one call.
            from cfd_langgraph.llm.caching import _thinking_on

            thinking = _thinking_on(llm)
            if thinking is not None:
                cap = getattr(llm, "max_tokens", None)
                llm = llm.model_copy(update={"extra_body": thinking,
                                             **({"max_tokens": 2 * cap} if isinstance(cap, int) else {})})
            judge = structured_output(llm, _ImplementationVerdict)
            verdict = call_with_retry(lambda: judge.invoke(prompt), "implementation verdict").model_dump()
            verdict["ok"] = True
        except Exception as exc:  # noqa: BLE001
            verdict = {"ok": False, "passed": False, "criteria": [],
                       "results_come_from_implementation": False, "rule_violations": [],
                       "summary": f"no verdict could be reached ({type(exc).__name__}: {exc})",
                       "next_steps": []}
        attempts = _read_json(work / "attempts.json") or {}
        used = int(attempts.get("continuations_used", 0) or 0)
        accepted = (bool(verdict.get("ok")) and bool(verdict.get("passed"))
                    and bool(verdict.get("results_come_from_implementation"))
                    and not verdict.get("rule_violations"))
        _write_json(work / "verification_result.json", {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "accepted": accepted,
            "scorer_run": scorer_run,
            "verdict": verdict,
        })
        _impl_write_status(complete=accepted or (bool(verdict.get("ok")) and used >= _IMPL_CONTINUATIONS),
                           accepted=accepted, continuations_used=used)
        out: Dict[str, Any] = {
            "ok": bool(verdict.get("ok")),
            "accepted": accepted,
            "passed": bool(verdict.get("passed")),
            "results_come_from_implementation": bool(verdict.get("results_come_from_implementation")),
            "rule_violations": verdict.get("rule_violations") or [],
            "criteria": verdict.get("criteria") or [],
            "formula_checks": verdict.get("formula_checks") or [],
            "summary": verdict.get("summary", ""),
            "next_steps": verdict.get("next_steps") or [],
            "scorer_run": {k: (v[-4000:] if isinstance(v, str) else v) for k, v in scorer_run.items()},
            "continuations_used": used,
        }
        if accepted:
            out["next_step"] = "Accepted. Report the verdict, each criterion and where the code and the report are."
        elif not verdict.get("ok"):
            out["next_step"] = "No verdict was reached; call impl_verify again."
        elif used < _IMPL_CONTINUATIONS:
            out["next_step"] = (
                f"Not accepted. Call impl_continue(extra_seconds, guidance) with the fixes above "
                f"({_IMPL_CONTINUATIONS - used} continuation(s) left), then impl_verify again."
            )
        else:
            out["next_step"] = "Not accepted, and no continuations are left. Report the verdict as it stands."
        return out

    def impl_continue(extra_seconds: int, guidance: str) -> dict:
        """Carry an implementation study on from where its last attempt stopped.

        The agent is told what the last attempt did, what the latest impl_verify
        found criterion by criterion, and ``guidance`` -- what to fix now,
        normally that verdict's next_steps. It works in the same workspace, so
        nothing already built is lost, and its record is appended to.
        ``extra_seconds`` is the continuation's whole clock, counted from when it
        starts. A limited number of continuations per study, counted before the
        work runs."""
        if _study_mode_value() != "implementation":
            return {"ok": False, "error": "impl_continue is for implementation studies."}
        work = _impl_dir()
        if not (work / "agentic_trajectory.log").is_file():
            return {"ok": False, "error": "There is no attempt to continue; call impl_run first."}
        attempts_path = work / "attempts.json"
        attempts = _read_json(attempts_path) or {}
        used = int(attempts.get("continuations_used", 0) or 0)
        if used >= _IMPL_CONTINUATIONS:
            return {"ok": False, "error": (
                f"All {_IMPL_CONTINUATIONS} continuations are used. Report the latest verdict as it stands.")}
        try:
            extra = int(extra_seconds)
        except (TypeError, ValueError):
            return {"ok": False, "error": "extra_seconds must be an integer number of seconds."}
        if extra <= 0:
            return {"ok": False, "error": "extra_seconds must be positive."}
        if not str(guidance or "").strip():
            return {"ok": False, "error": "guidance is required: say what this continuation must fix."}
        granted = min(extra, _IMPL_MAX_S)
        previous = _read_json(work / "agentic_result.json") or {}
        checked = _read_json(work / "verification_result.json") or {}
        verdict = checked.get("verdict") or {}
        facts = [
            f"The last attempt ran {previous.get('turns_used', '?')} turns over "
            f"{int(previous.get('duration_s') or 0)}s and "
            + ("finished." if previous.get("finished_cleanly") else
               f"stopped: {previous.get('aborted_reason') or previous.get('error') or 'reason not recorded'}.")
        ]
        if verdict:
            facts.append(
                f"The framework's latest check ({checked.get('checked_at', '')}): "
                + ("ACCEPTED." if checked.get("accepted") else "NOT accepted.")
                + f" {verdict.get('summary', '')}"
            )
            for item in verdict.get("criteria") or []:
                facts.append(f"  - {'met' if item.get('met') else 'NOT met'}: {item.get('criterion')} "
                             f"-- {str(item.get('evidence') or '')[:400]}")
            if not verdict.get("results_come_from_implementation", True):
                facts.append("  - The check did NOT find that the results come from the implementation.")
            for violation in verdict.get("rule_violations") or []:
                facts.append(f"  - Rule problem: {violation}")
            if verdict.get("next_steps"):
                facts.append("Fixes the check pointed to: " + " | ".join(str(s) for s in verdict["next_steps"]))
        closing = previous.get("agent_final_payload") if isinstance(previous.get("agent_final_payload"), dict) else {}
        if closing.get("summary"):
            facts.append(f"The last attempt's own closing summary: {str(closing['summary'])[:1500]}")
        last_actions = _impl_last_actions(work / "agentic_trajectory.log")
        if last_actions:
            facts.append("What the last attempt did last, oldest first:\n  " + "\n  ".join(last_actions))
        facts.append(f"You have {granted}s for this continuation, counted from now.")
        attempts["continuations_used"] = used + 1
        attempts.setdefault("log", []).append({
            "continuation": used + 1, "granted_s": granted, "guidance": str(guidance)[:2000],
            "at": datetime.now(timezone.utc).isoformat(),
        })
        _write_json(attempts_path, attempts)
        # status.json kept the count from the last impl_verify, so a study two
        # continuations in read "continuations_used": 0 while one was running.
        _impl_write_status(continuations_used=used + 1)
        topic = str((_read_json(work / "implementation_topic.json") or {}).get("topic") or "") or _effective_topic("")
        outcome = _impl_launch(topic=topic, timeout_s=granted, prior_attempt="\n".join(facts), guidance=guidance)
        outcome["continuations_used"] = used + 1
        outcome["continuations_remaining"] = max(0, _IMPL_CONTINUATIONS - (used + 1))
        if extra > _IMPL_MAX_S:
            outcome["note"] = f"{extra}s was asked; {granted}s, the ceiling for one attempt, was granted."
        return outcome

    def impl_status() -> dict:
        """Where an implementation study stands: its latest attempt, the latest
        verdict, continuations used, where the report is, and the next step."""
        if _study_mode_value() != "implementation":
            return {"ok": False, "error": "impl_status is for implementation studies."}
        work = _impl_dir()
        result = _read_json(work / "agentic_result.json") or {}
        checked = _read_json(work / "verification_result.json") or {}
        attempts = _read_json(work / "attempts.json") or {}
        used = int(attempts.get("continuations_used", 0) or 0)
        started = (work / "agentic_trajectory.log").is_file()
        out: Dict[str, Any] = {
            "ok": True,
            "workspace": str(work),
            "attempt": ("not started" if not started else result.get("status") or "stopped before writing a result"),
            "finished_cleanly": bool(result.get("finished_cleanly")),
            "aborted_reason": result.get("aborted_reason", ""),
            "report_file": result.get("report_file", ""),
            "verified": bool(checked),
            "accepted": bool(checked.get("accepted")),
            "verdict_summary": (checked.get("verdict") or {}).get("summary", ""),
            "checked_at": checked.get("checked_at", ""),
            "continuations_used": used,
            "continuations_remaining": max(0, _IMPL_CONTINUATIONS - used),
        }
        out["next_step"] = impl_next_step(out_dir)["text"]
        return out

    def oed_prepare_baseline(
        baseline_case_dir: str, allrun_script: str = "", force_rerun: bool = False,
    ) -> dict:
        """Get a baseline case into the state OED setup needs — actually
        solved, real fields on a real mesh — without touching the supplied
        starter folder.

        Call this before oed_setup_search when the baseline you mean to use
        has no time directory past 0. A starter ships either shape and only
        reading it tells you which: a case already solved to its end time, or
        the files to run one and nothing else.

        Two decisions are left to you on purpose, because a rule cannot make
        them well:

        * **Whether it needs running.** If the case is already solved this
          reports that and stops. Pass ``force_rerun=True`` only after reading
          the case and judging the existing result unusable.
        * **What the Allrun should contain.** An Allrun already in the case is
          used exactly as it stands. If there is none, read the case — the
          application in system/controlDict, whether the mesh comes from
          blockMesh or is supplied, which utilities the setup needs, whether
          it decomposes — and pass the script you want as ``allrun_script``.
          Nothing is inferred on your behalf.

        One thing is handled for you, because getting it wrong fails silently
        rather than loudly: a leftover ``log.blockMesh`` makes OpenFOAM's
        runApplication print "already run" and exit 0, so the step is skipped,
        the run is scored a success, and the numbers come from the previous
        attempt. Those logs — with ``processor*/`` and ``postProcessing/``,
        which break decomposePar and poison scoring the same way — are cleared
        before every run.

        The case is copied to ``<out_dir>/baseline_case`` and solved there, so
        the starter stays exactly as supplied. Hand the returned ``case_dir``
        to oed_setup_search as its baseline_case_dir.
        """
        source = Path(baseline_case_dir).expanduser()
        if not source.is_absolute():
            source = _REPO_ROOT / source
        source = source.resolve()
        if not source.is_dir():
            return {"ok": False, "error": f"baseline_case_dir does not exist: {source}"}

        shape = _baseline_case_shape(source)
        if not shape["is_openfoam_case"]:
            return {
                "ok": False,
                "error": (
                    "baseline_case_dir is not an OpenFOAM case — missing "
                    + ", ".join(shape["missing"])
                ),
                "baseline_case_shape": shape,
            }
        if shape["latest_solved_time"] and not force_rerun:
            return {
                "ok": True,
                "already_solved": True,
                "case_dir": str(source),
                "latest_solved_time": shape["latest_solved_time"],
                "note": (
                    "Already solved to this time; nothing was copied or run. Use this "
                    "case_dir as-is. Pass force_rerun=True only if you have read the case "
                    "and judged the existing result unusable."
                ),
                "baseline_case_shape": shape,
            }

        target = (out_dir / "baseline_case").resolve()
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target, symlinks=True)
        _write_json(target / ".oed_baseline_provenance.json", {
            "source_case_dir": str(source),
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "reason": (
                "baseline had no solved time directory; solved out-of-place so the "
                "supplied starter is left untouched"
            ),
        })

        if allrun_script.strip():
            script = allrun_script if allrun_script.lstrip().startswith("#!") else "#!/bin/sh\n" + allrun_script
            allrun_path = target / "Allrun"
            allrun_path.write_text(script)
            allrun_path.chmod(0o755)
            allrun_origin = "authored"
        elif (target / "Allrun").is_file():
            (target / "Allrun").chmod(0o755)
            allrun_origin = "existing"
        else:
            # Returned rather than guessed: what the run needs is a reading of
            # this particular case, and the caller is the one that can read it.
            listing = sorted(
                str(path.relative_to(target))
                for path in target.rglob("*")
                if path.is_file() and ".oed_baseline_provenance" not in path.name
            )
            return {
                "ok": False,
                "needs_allrun": True,
                "error": (
                    "This case has no Allrun and none was supplied. Read the files below, "
                    "decide what the run needs, and call again with allrun_script set."
                ),
                "case_dir": str(target),
                "case_listing": listing[:300],
                "control_dict": _read_head(target / "system" / "controlDict", 4000),
                "baseline_case_shape": shape,
            }

        # See _clean_stale_run_artifacts' own docstring for why each of the
        # three artifact kinds it removes has to go before a run, not after.
        foam_native.loop._clean_stale_run_artifacts(target)

        env = case_env(settings.openfoam_path, target)
        started = time.monotonic()
        returncode, out, err, timed_out = foam_native.loop.run_script(
            ["./Allrun"], target, env, _OED_BASELINE_RUN_TIMEOUT_S)
        output = out + "\n" + err
        elapsed = int(time.monotonic() - started)
        (target / "Allrun.out").write_text(output)

        after = _baseline_case_shape(target)
        # ``ok`` is the one structural fact — solved fields exist — and not a
        # verdict on the run. Everything needed to judge the run itself is
        # returned alongside it, because a nonzero return code with a written
        # end time and a clean exit with none are both real outcomes that mean
        # different things.
        return {
            "ok": bool(after["latest_solved_time"]) and returncode == 0 and not timed_out,
            "case_dir": str(target),
            "source_case_dir": str(source),
            "allrun_origin": allrun_origin,
            "allrun_returncode": returncode,
            "timed_out": timed_out,
            "elapsed_s": elapsed,
            "latest_solved_time": after["latest_solved_time"],
            "has_mesh": after["has_mesh"],
            "log_files": sorted(path.name for path in target.glob("log.*") if path.is_file()),
            "allrun_tail": output[-4000:],
            "baseline_case_shape": after,
        }

    def oed_setup_search(
        topic: str, baseline_case_dir: str = "", total_budget: int = 2000,
        starter_dir: str = "", evaluation_cases: Optional[List[str]] = None,
        prescribed_mesh_reason: str = "",
    ) -> dict:
        """One-time per-study setup for open-ended discovery — call this once,
        before oed_propose_candidates, for a "find a novel model/modification
        that beats baseline by X%" topic. Resolves reference data and
        authors (or reuses) the scored comparator scripts every candidate
        will be judged against, via ``open_ended_discovery.py --setup-only``
        — the same tested setup path the standalone script itself uses,
        stopped before its own iteration loop since you drive iteration
        yourself via oed_propose_candidates / task / oed_record_candidate_results.

        ``baseline_case_dir`` is required at runtime and should be run_mesh_gate's
        *selected_level* case, so baseline and candidates use the locked mesh.

        ``evaluation_cases`` turns this into a MULTI-CASE study: every
        candidate is run on each of these case directories and scored on the
        mean, instead of being scored on the single case it was built
        against. Use it when the objective is generalisation across a set of
        flows — a benchmark's held-out test cases, say — rather than
        performance on one. Declared once here, never per candidate, because
        two candidates scored on different case sets produce numbers that
        cannot be compared and the archive has no way to notice.

        Leave it empty for an ordinary single-case study; nothing changes.

        ``prescribed_mesh_reason`` is for studies where the mesh is FIXED BY THE
        TASK and a mesh-independence study is not merely unnecessary but
        forbidden — a benchmark that supplies the mesh and grades on it, so a
        refined mesh makes the result incomparable. Give the reason and the
        baseline may be a case supplied in the starter folder instead of a
        mesh-gate selected_level.

        This is not a way to skip mesh convergence. The baseline must be an
        UNMODIFIED case inside the starter directory — supplied data this study
        did not create and therefore cannot have refined. A case the study built
        is still refused, which is what the mesh gate exists to prevent.

        If read_starter_folder has already run (starter_understanding.json
        present), the starter dir is picked up automatically — pass
        starter_dir explicitly only if it hasn't, or to override it.
        """
        refusal = _impl_refusal("oed_setup_search")
        if refusal:
            return refusal
        _ensure_routing(topic, "open_discovery")
        _update_study_state(topic=topic, mode="open_discovery", current_stage="open_ended_discovery")
        # Everything downstream — comparator authoring, the success threshold,
        # the locked topic every later call is checked against — keys off the
        # user's prompt, not the manager's summary of it.
        topic = _effective_topic(topic)
        # A brand-new family requires a code-modification evaluation (cost 2),
        # so a smaller budget cannot execute even the first legal candidate.
        total_budget = max(2, int(total_budget))
        baseline_path = Path(baseline_case_dir).expanduser().resolve() if baseline_case_dir else None
        if baseline_path is None or not baseline_path.is_dir():
            return {
                "ok": False,
                "error": "A valid mesh-gate selected_level case is required before OED setup.",
                "baseline_case_dir": baseline_case_dir,
            }
        # A surrogate study has no mesh to converge and no case to solve: its
        # baseline is the reference result the starter supplies. What still
        # has to hold is provenance -- supplied input this study did not
        # create -- which is the same trust root the mesh-gate escape uses.
        surrogate = _study_mode_value() == "surrogate"
        if surrogate:
            starter_root_rec = _starter_root_on_record()
            inside = bool(
                starter_root_rec
                and (baseline_path == starter_root_rec or starter_root_rec in baseline_path.parents)
            )
            if not inside:
                return {
                    "ok": False,
                    "error": (
                        "This is a surrogate study, so the baseline is the reference result the "
                        "starter folder supplies and baseline_case_dir must be inside that folder. "
                        f"The starter folder on record is {starter_root_rec or '(none recorded)'}. "
                        "If that is not this study's starter, re-run read_starter_folder against "
                        "the right folder first; retrying with the same arguments fails identically."
                    ),
                    "baseline_case_dir": str(baseline_path),
                    "starter_dir_on_record": str(starter_root_rec or ""),
                }
            if not any(f.is_file() and f.stat().st_size > 0 for f in baseline_path.rglob("*")):
                return {
                    "ok": False,
                    "error": "baseline_case_dir holds no non-empty files: there is no supplied result to score.",
                    "baseline_case_dir": str(baseline_path),
                }
            if evaluation_cases:
                return {
                    "ok": False,
                    "error": (
                        "evaluation_cases does not apply to a surrogate study: every candidate is "
                        "scored by the study's own scorer on its own predictions. Leave it out."
                    ),
                }
        allowed_selected_levels: set[Path] = set()
        aggregate = _read_json(out_dir / "selected_mesh_spec.json") or {}
        aggregate_groups = aggregate.get("groups", {}) if isinstance(aggregate, dict) else {}
        gate_specs = [spec for spec in (aggregate_groups.values() if isinstance(aggregate_groups, dict) else [])
                      if isinstance(spec, dict)]
        gate_specs += [spec for spec in (_read_json(p) or {} for p in (out_dir / "mesh_gate").glob("*/selected_mesh_spec.json"))
                       if isinstance(spec, dict)]
        # Which case later runs copy, keyed by the baselines that may be used:
        # the gate's selected level, and its baseline run under the start
        # protocol when runs start from the settled flow.
        start_case_for: Dict[Path, str] = {}
        for spec in gate_specs:
            if not (spec.get("converged") and spec.get("selected_level")):
                continue
            for key in ("selected_level", "baseline_case"):
                if spec.get(key):
                    allowed = Path(str(spec[key])).expanduser().resolve()
                    allowed_selected_levels.add(allowed)
                    if spec.get("start_case") and Path(str(spec["start_case"])).is_dir():
                        start_case_for[allowed] = str(spec["start_case"])
        prescribed_reason = str(prescribed_mesh_reason or "").strip()
        mesh_provenance = "not_applicable_surrogate" if surrogate else "mesh_gate"
        if not surrogate and baseline_path not in allowed_selected_levels:
            # The gate exists so candidates are never scored on a mesh whose
            # convergence nobody established. A task that PRESCRIBES the mesh
            # satisfies that concern differently: the mesh is not this study's
            # to justify, and refining it invalidates the comparison the task
            # is asking for.
            #
            # Allowed only for a case inside the starter folder, which is
            # supplied input this study did not produce — so the escape hatch
            # cannot be used to bless a mesh the study refined itself.
            # Deliberately NOT ``starter_dir or ...``. This check decides
            # whether baseline_case_dir is supplied input the study did not
            # create, and taking the answer from an argument the caller passes
            # lets the caller nominate its own scratch folder as the trusted
            # source — which is exactly what happened on run
            # ph_codex_20260902_1806: starter_dir was set to
            # runs/<study>/setup_staging, a proxy case was written inside it,
            # and the provenance check waved it through. The trust root comes
            # from read_starter_folder's record of the folder the study was
            # actually given, and from nowhere else.
            starter_root = (_read_json(out_dir / "starter_understanding.json") or {}).get("starter_dir", "")
            starter_resolved = None
            if starter_root:
                candidate_root = Path(str(starter_root)).expanduser()
                if not candidate_root.is_absolute():
                    candidate_root = (_REPO_ROOT / candidate_root)
                starter_resolved = candidate_root.resolve()
            inside_starter = bool(
                starter_resolved
                and (baseline_path == starter_resolved or starter_resolved in baseline_path.parents)
            )
            # A starter case translated for the installed OpenFOAM by
            # read_starter_folder is the same supplied case in this version's
            # syntax: its mesh and physics are unchanged, and the record of
            # it is written by the framework, not by the caller.
            translated_copies = {
                Path(str(v.get("path"))).resolve()
                for v in ((_read_json(out_dir / "starter_understanding.json") or {}).get("translated_cases") or {}).values()
                if isinstance(v, dict) and v.get("status") == "translated" and v.get("path")
            }
            if not inside_starter and any(
                    baseline_path == c or c in baseline_path.parents for c in translated_copies):
                inside_starter = True
            # An unsolved starter case has to be run before it can be
            # scored, and running it in place would edit supplied input, so
            # oed_prepare_baseline solves a copy under out_dir instead. That
            # copy carries the same prescribed mesh, so accept it when its
            # provenance names a source inside the starter root. Writing that
            # provenance file by hand buys nothing — the solved-fields check
            # below still has to pass, and passing it requires a real case to
            # have really run.
            if not inside_starter and baseline_path == (out_dir / "baseline_case").resolve():
                provenance = _read_json(baseline_path / ".oed_baseline_provenance.json") or {}
                source_dir = Path(str(provenance.get("source_case_dir", ""))).expanduser()
                if starter_resolved and str(source_dir):
                    source_dir = source_dir.resolve()
                    inside_starter = (
                        source_dir == starter_resolved or starter_resolved in source_dir.parents
                        or any(source_dir == c or c in source_dir.parents for c in translated_copies)
                    )
            if not prescribed_reason:
                return {
                    "ok": False,
                    "error": (
                        "baseline_case_dir is not a converged selected_level produced by this "
                        "study's mesh gate. If the task PRESCRIBES the mesh and forbids changing "
                        "it, pass prescribed_mesh_reason explaining that, and give a baseline "
                        "case from the starter folder."
                    ),
                    "baseline_case_dir": str(baseline_path),
                    "allowed_selected_levels": sorted(str(p) for p in allowed_selected_levels),
                }
            if not inside_starter:
                # Name the folder actually compared against, not just the fact
                # of the mismatch. The trust root comes from
                # starter_understanding.json and from nowhere else (see above),
                # so when read_starter_folder was pointed at the wrong place
                # the failure is in the STARTER, while the message blames the
                # BASELINE. Measured on ph_gemma_20260910d: the model ran
                # read_starter_folder against
                # heldout_closure_challenge/NASA_2DWMH -- a different study's
                # held-out data -- then passed a perfectly correct
                # starter_oed_turbulence/periodic_hill_sa as the baseline. The
                # guard compared the two, found no relationship, and said the
                # baseline was wrong. With nothing pointing at the real cause
                # the model retried the same correct argument 57 times, each
                # rejection costing a full manager turn: 570 calls and 16.8M
                # input tokens spent on a one-line mistake it could not see.
                recorded = str(starter_resolved or "")
                return {
                    "ok": False,
                    "error": (
                        "prescribed_mesh_reason was given, but baseline_case_dir is not inside "
                        f"the starter folder on record, which is {recorded or '(none recorded)'}. "
                        "A prescribed mesh must be supplied input this study did not create; a "
                        "case built during the study still needs the mesh gate. If that starter "
                        "folder is not the one this study is about, the baseline is not the "
                        "problem -- re-run read_starter_folder against the correct starter "
                        "folder first, because this check reads the trust root from "
                        "starter_understanding.json and from nowhere else. Retrying this call "
                        "with the same arguments will fail identically."
                    ),
                    "baseline_case_dir": str(baseline_path),
                    "starter_dir_on_record": recorded,
                    "fix": (
                        "read_starter_folder(starter_dir=<the study's starter folder>) "
                        "then call oed_setup_search again"
                    ),
                }
            mesh_provenance = "prescribed"
            print(
                f"[oed] mesh gate bypassed: the task prescribes the mesh. "
                f"baseline={baseline_path} reason={prescribed_reason[:160]}",
                flush=True,
            )
        # Existing as a directory was, until now, the whole of what
        # baseline_case_dir had to prove — and on run ph_codex_20260902_1806
        # that was enough for a manager to point setup at a folder holding a
        # zero-byte case.foam and a text note where the wallShearStress field
        # belongs. Every comparator then self-tested against it: five metrics,
        # ten authoring attempts each, every one nan, no baseline score, and
        # after fifteen hours not one candidate. The comparators read real
        # fields off a real mesh through pyvista, so that is what the baseline
        # has to be.
        baseline_shape = _baseline_case_shape(baseline_path)
        if not surrogate and not baseline_shape["is_openfoam_case"]:
            return {
                "ok": False,
                "error": (
                    "baseline_case_dir is not an OpenFOAM case — missing "
                    + ", ".join(baseline_shape["missing"])
                    + ". Point this at the real case; a staging or proxy directory "
                    "cannot be scored no matter what it is named."
                ),
                "baseline_case_dir": str(baseline_path),
                "baseline_case_shape": baseline_shape,
            }
        if not surrogate and not baseline_shape["latest_solved_time"]:
            return {
                "ok": False,
                "error": (
                    "baseline_case_dir is a real case but has never been solved: no time "
                    "directory past 0, so there are no fields to score and no mesh for the "
                    "comparators to read. Run it first with oed_prepare_baseline, then call "
                    "this again with the case_dir that returns."
                ),
                "baseline_case_dir": str(baseline_path),
                "baseline_case_shape": baseline_shape,
            }

        # Resolved before anything is measured: the baseline has to be taken
        # over these same cases, and an invalid case is cheapest to reject now.
        declared_cases_resolved: List[Path] = []
        for entry in (evaluation_cases or []):
            path = Path(str(entry)).expanduser()
            if not path.is_absolute():
                path = (_REPO_ROOT / path).resolve()
            path = path.resolve()
            if not (path / "system" / "controlDict").is_file():
                # Refused at setup, where it costs nothing, rather than at the
                # first candidate that tries to run it — by then a model has
                # been compiled and the budget is already spent.
                return {
                    "ok": False,
                    "error": (
                        f"evaluation case is not an OpenFOAM case (no system/controlDict): {path}"
                    ),
                }
            declared_cases_resolved.append(path)

        su_path = out_dir / "starter_understanding.json"
        su = _read_json(su_path) or {}
        resolved_starter_dir = starter_dir or su.get("starter_dir", "")
        # Setup scores the search on a validation split of the training data
        # whenever the test targets are withheld, and needs to know which files
        # hold them to build it (cfd_langgraph.validation_split).
        if surrogate:
            _withhold_test_targets()

        args = [
            "scripts/open_ended_discovery.py",
            "--run-dir", str(out_dir),
            "--topic", topic,
            "--budget", str(total_budget),
            "--setup-only",
        ]
        if su_path.is_file():
            args += ["--starter-understanding", str(su_path)]
        if resolved_starter_dir:
            args += ["--starter-dir", resolved_starter_dir]
        # Without this, the metric proposer has no real postProcessing sample
        # and may silently author zero usable comparators.
        args += ["--base-case-dir", str(baseline_path)]
        for case in declared_cases_resolved:
            args += ["--evaluation-case", str(case)]
        lit_path = out_dir / "lit.json"
        if lit_path.is_file():
            args += ["--literature", str(lit_path)]

        # 2h, not 30min. Setup authors one comparator script per proposed
        # metric and self-tests each against the baseline case; measured at
        # ~3-6 minutes per metric, so a four-metric objective runs past a
        # half-hour cap and gets killed with the comparators half-written —
        # after which nothing downstream can score anything. This is a
        # once-per-study call, so a generous cap costs nothing when setup is
        # quick. 6h, not 2h, for a study scored by its own slow scorer: each
        # wrapper attempt runs it once and the baseline is scored after, and at
        # ~15.5 minutes a run (ml4cfd_airfrans) four attempts plus the baseline
        # run past two hours before a single LLM call is counted.
        proc = _run_script(args, timeout=21600, env=_foamagent_env(settings.openfoam_path))
        disc_dir = _oed_disc_dir()
        result = {
            "ok": False,
            "disc_dir": str(disc_dir),
            "bound_comparators_path": str(disc_dir / "bound_comparators.json"),
            "objective_contract_path": str(disc_dir / "objective_contract.json"),
            "baseline_score": None,
            "baseline_direction": "min",
            "stderr_tail": proc.stderr[-2000:] if proc.returncode != 0 else "",
        }
        if proc.returncode != 0:
            return result

        # No comparators means nothing in this study can ever be scored, so
        # the search would stall a step later with a much less obvious
        # message. Say so here, where the cause is still visible.
        if not (_read_json(disc_dir / "bound_comparators.json") or {}):
            validation = _read_json(disc_dir / "metric_proposer_validation.json") or {}
            status = _read_json(disc_dir / "surrogate_setup_status.json") or {}
            if status:
                # Surrogate setup records which stage failed. The fixed sentence
                # below used to be returned for every empty binding, blaming the
                # metric proposer when it was the scoring wrapper that never
                # passed (malmo_qwen38max_openrouter_20260912, three re-runs).
                result["error"] = (
                    "Setup produced no scored comparators, so no candidate could be evaluated. "
                    f"Failed at stage '{status.get('stage')}': {status.get('detail', '')} "
                    "Re-running setup repeats the same step, so read the attempts below before "
                    "re-running."
                )
                result["failed_stage"] = status.get("stage")
                if status.get("adapter_attempts"):
                    result["scoring_wrapper_attempts"] = status["adapter_attempts"]
            else:
                result["error"] = (
                    "Setup produced no scored comparators, so no candidate could be evaluated. "
                    "The metric proposer returned no usable metric for this objective. Re-run "
                    "oed_setup_search; if it fails again, the objective or the reference data "
                    "needs a look — do not start the search without comparators."
                )
                result["metric_proposer_attempts"] = validation.get("attempts")
            return result

        # Baseline score: computed here (not by the --setup-only call above,
        # which only knows a --baseline-metrics *path* it was never given)
        # directly against baseline_case_dir's own postProcessing, using the
        # comparators just authored/discovered — the same compute_metric_vector
        # every per-candidate score goes through, so the numbers are
        # comparable on the same footing.
        if _oedx is not None:
            try:
                bound = _read_json(disc_dir / "bound_comparators.json") or {}
                contract = _read_json(disc_dir / "objective_contract.json") or {}
                specs = _metric_specs(disc_dir)
                ref_files = [Path(p) for p in (contract.get("reference_files") or []) if Path(p).is_file()]
                # A surrogate study's adapter scores predictions through the
                # study's own scorer, which knows its truth data, so a declared
                # reference file is not required there.
                if bound and (ref_files or surrogate):
                    # The baseline must be measured over the SAME cases a
                    # candidate is scored on. A 32-case candidate mean compared
                    # against a one-case baseline is not a comparison at all —
                    # measured on run closure_20260825_codex, which declared 32
                    # evaluation cases and then took its baseline from CBFS
                    # alone (0.00783, roughly an order of magnitude below the
                    # 32-case mean). Every candidate would have looked
                    # catastrophic for arithmetic reasons. The run detected it
                    # and refused to proceed, which was correct.
                    scored_baseline_cases = declared_cases_resolved or [baseline_path]
                    validation = _validation_scoring() if surrogate else {}
                    if validation:
                        scored_baseline_cases = [validation["baseline"]]
                    per_case_baseline: Dict[str, Any] = {}
                    baseline_case_metrics: List[Dict[str, Any]] = []
                    primary_name = ""
                    direction = "min"
                    values: List[float] = []
                    mv = {}
                    # Each case is scored at its own final time. The specs
                    # carry one baseline_final_time, the baseline case's, and
                    # pinning every case to it fails every case that ends
                    # elsewhere: measured on closure_codex_sol_high_20261130,
                    # where the baseline case ends at 20000 and CBFS (30000),
                    # PH_Breuer (10000) and five duct cases (334 to 5125)
                    # scored nan, so setup refused the baseline.
                    final_time_per_case: Dict[str, float] = {}
                    for index, case in enumerate(scored_baseline_cases):
                        case_time: Optional[float] = None
                        if not surrogate and len(scored_baseline_cases) > 1:
                            from cfd_langgraph.mesh_assessment import latest_time as _latest_time
                            case_time = _latest_time(case) or None
                            if case_time is not None:
                                final_time_per_case[case.name] = case_time
                        mv_one = _oedx.compute_metric_vector(
                            case_dir=case,
                            bound_comparators=bound,
                            reference_file=(_reference_for_case(ref_files, case) if ref_files else baseline_path),
                            metric_specs=specs,
                            scorer_view=validation.get("scorer_view"),
                            baseline_final_time=case_time,
                        )
                        if index == 0:
                            mv = mv_one
                        one_metrics = mv_one.get("metrics") or {}
                        baseline_case_metrics.append(one_metrics)
                        name, value, one_direction = _select_primary_metric(one_metrics, specs)
                        if index == 0:
                            primary_name, direction = name, one_direction
                        try:
                            parsed = float(value)
                        except (TypeError, ValueError):
                            parsed = float("nan")
                        per_case_baseline[case.name] = parsed if math.isfinite(parsed) else None
                        if math.isfinite(parsed):
                            values.append(parsed)

                    if len(scored_baseline_cases) > 1:
                        unscored = [n for n, v in per_case_baseline.items() if v is None]
                        if unscored:
                            # Refused rather than averaged over what worked: the
                            # baseline is the number every later result is judged
                            # against, and one computed over a different subset
                            # than the candidates silently biases the whole study.
                            result["baseline_score"] = None
                            result["baseline_score_error"] = (
                                f"baseline could not be measured on {len(unscored)} of "
                                f"{len(scored_baseline_cases)} declared evaluation cases "
                                f"({', '.join(sorted(unscored)[:6])}); refusing to build a "
                                "baseline over a different case set than candidates are scored on."
                            )
                        elif _copied_study_score(values):
                            result["baseline_score"] = None
                            result["baseline_score_error"] = (
                                f"the comparator for {primary_name!r} returned exactly {values[0]!r} "
                                f"for every one of the {len(values)} evaluation cases: it scores the "
                                "whole study whatever case it is given, so no per-case score is real. "
                                "Re-run oed_setup_search so a comparator is bound that scores only "
                                "the case passed as --case; the framework averages over the cases."
                            )
                        else:
                            result["baseline_score"] = sum(values) / len(values)
                            result["baseline_per_case"] = per_case_baseline
                            result["baseline_final_time_per_case"] = final_time_per_case or None
                            result["baseline_cases_scored"] = len(values)
                            mv = {**mv, "metrics": {**(mv.get("metrics") or {}),
                                                    **_mean_metrics(baseline_case_metrics)}}
                    else:
                        result["baseline_score"] = values[0] if values else None
                    result["baseline_direction"] = direction
                    result["primary_metric"] = primary_name
                    result["baseline_metric_vector"] = mv
            except Exception as exc:
                result["baseline_score_error"] = f"{exc}"

        bound = _read_json(disc_dir / "bound_comparators.json") or {}
        contract = _read_json(disc_dir / "objective_contract.json") or {}
        if not bound or not contract or result["baseline_score"] is None:
            result["error"] = (
                "OED setup did not produce a verified comparator and baseline score; "
                "candidate execution is blocked."
            )
            return result
        if _effectively_infinite(result["baseline_score"]):
            # A metric that scores the baseline as infinite (or as the largest
            # float, which is how a scorer writes infinity as a number) gives
            # every candidate an "improvement" and every status PROCEED: the
            # three codex_sol56_none PALMO runs recorded 1.798e308 because the
            # metric charged its single unseeded baseline an infinite seed-count
            # penalty, and all 145 entries came back PROCEED.
            result["error"] = (
                f"The primary metric {result.get('primary_metric')!r} scores the baseline as "
                f"{result['baseline_score']!r}: infinite, so no candidate can be compared with it. "
                "Usually a penalty the metric applies to a result like the baseline's (one run, "
                "no seeds, a missing file). Define the metric so the baseline gets a finite value "
                "-- for a seed-count requirement, compute it over the seeds present -- then run "
                "setup again. Candidate execution is blocked."
            )
            return result

        primary_spec = next(
            (s for s in _metric_specs(disc_dir) if str(s.get("name")) == str(result.get("primary_metric", ""))),
            None,
        )
        target = _llm_study_target(
            _effective_topic(topic), settings,
            primary_metric=str(result.get("primary_metric", "") or ""),
            baseline_value=result.get("baseline_score"),
            direction=str(result.get("baseline_direction", "min") or "min"),
            metric_spec=primary_spec,
        )
        target_pct = float(target["target_improvement_pct"])
        print(f"[oed] success threshold: {target['target_basis']}", flush=True)
        baseline_doc = {
            # What the baseline was measured over. A reader of the run — and
            # oed_score_candidate's own guard — needs to know whether this
            # number is one case or the mean of many.
            "evaluation_cases_scored": result.get("baseline_cases_scored"),
            "per_case": result.get("baseline_per_case"),
            # The time each case was scored at; oed_score_candidate scores a
            # candidate's run of that case at the same time.
            "final_time_per_case": result.get("baseline_final_time_per_case"),
            "metric": result.get("primary_metric", ""),
            "value": result["baseline_score"],
            "direction": result["baseline_direction"],
            "verified": True,
            "case_dir": str(baseline_path),
        }
        if surrogate and _validation_scoring():
            # Measured on the reference result for the validation stand-ins,
            # where every candidate is scored, not on the supplied test result.
            baseline_doc["case_dir"] = str(_validation_scoring()["baseline"])
            baseline_doc["scored_on"] = "validation split of the training data"
        _write_json(disc_dir / "baseline_score.json", baseline_doc)
        config = {
            "topic": topic,
            "total_budget": total_budget,
            "baseline_case_dir": str(baseline_path),
            # What every candidate copies: the gate's start case (mesh, setup,
            # and the initial state the study's runs start from), not the
            # solved baseline, whose time directories would decide where a
            # copy starts.
            "candidate_start_case": start_case_for.get(baseline_path, ""),
            "baseline_metric": baseline_doc["metric"],
            "baseline_direction": baseline_doc["direction"],
            "target_improvement_pct": target_pct,
            # How the topic stated it, so a percentage derived from an absolute
            # threshold can be traced back to the number the topic named.
            "target_kind": target["target_kind"],
            "target_value": target["target_value"],
            "target_basis": target["target_basis"],
            # In EVALUATIONS, not budget units. is_saturated counts entries in
            # the archive's score trace -- one per scored candidate -- while
            # total_budget is denominated in solver runs. On a 32-case
            # benchmark a candidate costs ~48 runs, so `total_budget // 4` gave
            # a window of 1000 against a campaign that can only afford ~80
            # evaluations: is_saturated could never be true, search_complete
            # collapsed to budget_exhausted, and the manager's "stop when
            # saturated" step was dead code. Measured on run
            # closure_20260826_codex, the best score had not moved in 16
            # evaluations and the plateau stop still said False.
            #
            # Left unset here on purpose: the per-candidate cost is not known
            # until candidates have run, so the window is derived at read time
            # from how many evaluations the remaining budget can actually buy.
            "saturation_window": None,
            # How this study justified its baseline mesh. Recorded so a reader
            # of the run can tell a gate-converged mesh from a prescribed one
            # without reconstructing the argument.
            "mesh_provenance": mesh_provenance,
            "prescribed_mesh_reason": prescribed_reason if mesh_provenance == "prescribed" else "",
        }
        if declared_cases_resolved:
            config["evaluation_cases"] = [str(p) for p in declared_cases_resolved]
        _write_json(disc_dir / "search_config.json", config)
        result.update({"ok": True, "target_improvement_pct": target_pct,
                       "target_kind": target["target_kind"], "target_value": target["target_value"],
                       "target_basis": target["target_basis"],
                       "search_config": str(disc_dir / "search_config.json")})
        _write_checkpoint(
            "baseline_setup_done",
            {"baseline_case_dir": str(baseline_path), "baseline_score": baseline_doc},
        )
        _write_checkpoint(
            "metric_setup_done",
            {"metric_specs": str(disc_dir / "metric_specs.json"), "bound_comparators": str(disc_dir / "bound_comparators.json")},
        )
        return result

    def oed_propose_candidates(
        topic: str, num_candidates: int = 3, force_new_families: bool = False
    ) -> dict:
        """Propose ``num_candidates`` concrete model-modification candidates
        to try next, each conditioned on a niche picked by the search
        archive's explore/exploit selection (scripts/oed_search_archive.py)
        — favoring a family that's scoring well but under-visited, with "try
        a brand-new family" always competing on equal footing. Requires
        oed_setup_search to have already run.

        Set ``force_new_families=True`` when a previous call came back with no
        candidates: every niche is then required to be a family the archive has
        never seen, which is the way out of a round where the proposer keeps
        re-suggesting things already tried. An empty batch means the proposal
        space collapsed onto known ideas, NOT that the search is finished —
        budget_remaining is what says whether the search is finished.

        Launch every returned candidate as a `task` call to the
        oed-candidate-runner subagent — a SINGLE message with one task call
        per candidate, concurrently, the same pattern as launching cases —
        then call oed_record_candidate_results with the candidate_dir each
        one reports back.
        """
        disc_dir = _oed_disc_dir()
        config = _read_json(disc_dir / "search_config.json") or {}
        if not config or not (_read_json(disc_dir / "baseline_score.json") or {}).get("verified"):
            return {"error": "OED search is not initialized with a verified baseline."}
        if (out_dir / "final_test" / "result.json").is_file():
            return {"error": (
                "The final test has been run, so the search is closed: a candidate proposed now "
                "would be chosen knowing the test score. Report the result in "
                "final_test/result.json.")}
        topic = _effective_topic(topic)
        if str(topic or "").strip() != str(config.get("topic", "") or "").strip():
            # Hand back the locked topic. The match is byte-exact on purpose —
            # the search objective must not drift mid-run — but a refusal that
            # does not say what to match is unguessable, and the caller can
            # only burn retries paraphrasing at it.
            return {
                "error": (
                    "OED proposal topic does not match the topic this search was locked to "
                    "at oed_setup_search. Pass the locked_topic below verbatim."
                ),
                "locked_topic": str(config.get("topic", "") or ""),
                "received_topic": str(topic or ""),
            }
        history = _read_json(disc_dir / "history.json") or []
        if not isinstance(history, list):
            history = []
        total_budget = int(config.get("total_budget", 0) or 0)
        budget_used = _oed_budget_used(history)
        budget_remaining = max(0, total_budget - budget_used)
        if budget_remaining <= 0:
            return {"candidates": [], "budget_used": budget_used, "budget_remaining": 0, "budget_exhausted": True}
        archive = SearchArchive()
        if history:
            archive.replay(history, baseline_direction=str(config.get("baseline_direction", "min")))

        picks: List[Dict[str, Any]] = []
        picked_lineages: set = set()
        # Set when the last-scraps branch finds no elite it could re-run.
        endgame_exhausted = False
        for _ in range(min(max(1, num_candidates), budget_remaining)):
            # Keyed to the measured cheap-candidate cost, not to a literal 1.
            # Costs step in units of ~32-97, so `== 1` was never reached and
            # this last-scraps branch was unreachable.
            if (
                archive.niches
                and budget_remaining < _expected_candidate_cost(history, "code_mod")
                and budget_remaining >= _expected_candidate_cost(history, "experiment")
            ):
                # An experiment re-runs a compiled model with different
                # coefficients, so the elite must actually EXPOSE some. A
                # directory check alone nominates elites with no
                # `lookupOrAddToDict` names at all -- notably any elite that
                # was itself an experiment, which has no customModels/ tree --
                # for which an experiment is impossible by construction, and
                # the candidate is then dropped downstream for empty
                # `parameters`.
                reusable = [
                    (key, niche)
                    for key, niche in archive.niches.items()
                    if isinstance(niche.get("elite_history_entry"), dict)
                    and Path(str(niche["elite_history_entry"].get("case_dir", ""))).is_dir()
                    and _runtime_coefficients(
                        Path(str(niche["elite_history_entry"].get("case_dir", "")))
                    )
                ]
                if reusable:
                    key, niche = min(
                        reusable,
                        key=lambda item: (
                            item[1].get("elite_norm_score") is None,
                            item[1].get("elite_norm_score") or 0.0,
                        ),
                    )
                    sel = {
                        "family": key[0],
                        "strategy": key[1],
                        "is_new": False,
                        "elite": niche["elite_history_entry"],
                        "experiment_only": True,
                        # Labelled, or search_action lands as None and replay
                        # skips it -- so the arms never learn from these.
                        "action": "deepen",
                    }
                else:
                    # Nothing left that an experiment could re-run: the budget
                    # only stretches to a coefficient change, and no compiled
                    # elite exposes a coefficient to change. That is a real end
                    # of the search, and it must be reported as one --
                    # `force_new_families` is NOT a way out, because this `if`
                    # is evaluated before that `elif` and so re-enters here on
                    # every retry. Advertising it produced an endless loop
                    # paying a proposer call per round.
                    endgame_exhausted = True
                    break
            elif force_new_families:
                sel = archive.select_niche(
                    budget_remaining=budget_remaining,
                    budget_total=total_budget,
                    force_new_family=True,
                )
                # These are genuine new_family moves, and force_new_families is
                # the escape hatch used exactly when the search is stuck -- so
                # they are the evaluations that best say whether opening new
                # mechanisms is still paying. Unlabelled, search_action was
                # None and replay skipped them entirely.
                sel["action"] = "new_family"
            else:
                # Allocation, not just niche choice: deepen an existing lineage,
                # widen into a family already known, or open a new mechanism --
                # decided by Thompson sampling over what each has actually
                # returned (Xin26, Mis25). select_niche remains the cold-start
                # and forced-exploration path, and select_action falls back to
                # it for `widen`, so the older contract is unchanged.
                #
                # This exists because the previous loop could only ask a
                # breadth question. On run closure_20260826_codex that produced
                # 33 mechanism families over 55 evaluations -- 1.1 evaluations
                # per cell -- while the 5 refinements that did happen beat
                # their parent 5 times out of 5 and beat baseline 100% of the
                # time against 72% for fresh starts, on 7% of the budget.
                sel = archive.select_action(
                    budget_remaining=budget_remaining,
                    budget_total=total_budget,
                    # Never twice in one batch: two identical "refine lineage
                    # 17" instructions in one prompt cost a slot, and the
                    # duplicate is then usually rejected downstream, shrinking
                    # the batch and wasting the round.
                    exclude_lineages=picked_lineages,
                )
            if sel.get("lineage_id") is not None:
                picked_lineages.add(sel["lineage_id"])
            if sel.get("action") == "new_family":
                # The exploration floor counts visits since the last new
                # mechanism, and nothing advanced it inside a batch -- so once
                # it tripped, every pick in the batch was forced, opening four
                # fresh mechanisms at once for ~200 solver runs and no
                # refinement. Advancing it provisionally lets the floor be
                # satisfied by the first pick, as it is between rounds.
                archive._visits_since_new_family = 0
            if sel.get("budget_exhausted"):
                break
            picks.append(sel)
            # Provisional visit bump, discarded after this call — real
            # visits get recorded later via
            # oed_record_candidate_results -> archive.replay(history). This
            # nudges later picks in the batch toward a different niche as a
            # leading one's exploration bonus shrinks, but a niche that has
            # decisively pulled ahead can still legitimately win every slot
            # in the batch — that's correct exploitation once the evidence
            # supports it, not a diversification bug.
            fam = sel.get("family")
            if fam:
                key = (fam, sel.get("strategy") or "analytic")
                archive.niches.setdefault(key, archive._new_niche())
                archive.niches[key]["visits"] += 1
            # A "propose a new family" pick carries no family name yet, so it
            # cannot bump a niche. Deliberately no synthetic placeholder
            # niche here: the new-family option's exploration bonus is
            # sqrt(log(total_visits + 1) / 1), which *grows* with total
            # visits, so faking a visit would make the next pick even more
            # likely to ask for another new family. Batch-level
            # differentiation is enforced instead where it can actually be
            # checked — on the classified family of what the proposer
            # returns (batch_families below), and by naming the already-taken
            # families in the prompt.

        baseline = _read_json(disc_dir / "baseline_score.json") or {}
        known_families = sorted(archive.families())
        directions = _approved_hypothesis_directions(out_dir)
        # Concrete already-tried hypotheses, with their outcome. The archive
        # summary only carries each family's *best* result, so without this the
        # proposer has no way to know that "c_cd = 0.8" was already measured —
        # and it re-proposed exactly that, repeatedly.
        tried_lines: List[str] = []
        for entry in history[-40:]:
            if not isinstance(entry, dict) or entry.get("action_type") not in {"code_mod", "experiment"}:
                continue
            description = str(entry.get("model_description") or "").strip()
            if not description:
                continue
            score = entry.get("score") if isinstance(entry.get("score"), dict) else {}
            value = score.get("value")
            strategy_used = str(entry.get("strategy") or "").strip()
            tried_lines.append(
                f"  - [{entry.get('family', '?')}"
                + (f" via {strategy_used}" if strategy_used else "")
                + f"] {description[:180]}"
                + (f"  -> {value}" if value is not None else "  -> failed")
            )
        def _family_attempts(family: str, limit: int = 12) -> List[str]:
            """Every formulation already tried inside one family, with its score.

            `deepen` is handed its lineage's own score trace inline, so it
            knows what that chain has done. `widen` was handed the family NAME
            and nothing else, while being asked for "a genuinely different
            formulation" of the same mechanism -- the one question that cannot
            be answered without knowing which formulations are already spent.
            The global tried-list above is the whole study capped at the last
            40 entries, so a family's earlier attempts can have scrolled off it
            by the time widen picks that family.

            Not filtered by recency: a family usually holds few entries, and an
            old one is exactly what the proposer is most likely to re-invent.
            """
            lines: List[str] = []
            for entry in history:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("family") or "") != str(family or ""):
                    continue
                description = str(entry.get("model_description") or "").strip()
                if not description:
                    continue
                score = entry.get("score") if isinstance(entry.get("score"), dict) else {}
                value = score.get("value")
                lines.append(
                    f"      - iteration {entry.get('iteration', '?')}"
                    + (f" via {entry.get('strategy')}" if entry.get("strategy") else "")
                    + f": {description[:160]}"
                    + (f"  -> {value}" if value is not None else "  -> failed")
                )
            return lines[-limit:]

        # Measured here, not asserted in the prompt: how this study's own
        # refinements have gone. Empty until there are enough to mean anything.
        refinement_record = _refinement_track_record(history)
        niche_lines = []
        for i, sel in enumerate(picks, 1):
            if sel.get("is_new"):
                niche_lines.append(
                    f"{i}. Target a NEW model family not yet in the archive. This must be "
                    "action_type=code_mod, and it must be a different family from every "
                    "other candidate in this same batch — not a second variant of one "
                    "idea. Modifying a different equation of the same model counts as a "
                    "different family (production vs destruction vs diffusion vs "
                    "rotation-curvature); three coefficient variants of one term do not. "
                    # The mechanism is open here, so the strategy is too — and
                    # left unsaid it defaults to analytic every time. State the
                    # choice explicitly and make the model justify it from the
                    # resources rather than from habit.
                    "`strategy` is YOUR choice for this one and it is not "
                    "automatically 'analytic': pick whichever of "
                    + ", ".join(STRATEGIES)
                    + " the available data and libraries actually support for this "
                    "mechanism, and say in `plan` why that way of determining the "
                    "model suits it."
                )
            elif sel.get("is_new_strategy"):
                strategy = str(sel.get("strategy") or "")
                niche_lines.append(
                    f"{i}. Family '{sel.get('family')}' has already scored, but NEVER via "
                    f"strategy '{strategy}' — that cell of the archive is empty and this "
                    "candidate is to fill it. Keep the mechanism; change how the numbers "
                    f"in it are determined. Set strategy='{strategy}', meaning: "
                    + STRATEGY_GUIDANCE.get(strategy, "")
                    + ". Put the concrete steps in `plan` — which files are read, which "
                    "optimiser or fit runs, and how its result becomes the compiled model. "
                    "A plan that merely compiles fixed coefficients is NOT this strategy; "
                    "it will be reclassified and this cell will still be empty. "
                    "Use action_type=code_mod."
                )
            else:
                elite = sel.get("elite") or {}
                formula = str(elite.get("formula") or elite.get("model_description") or "")[:500]
                # The values its score came from, which need not be the ones its
                # description names: the builder may fit them. On the Qwen hill
                # run the parent was described with c1=1.0, k=5.0 and scored at
                # c1=-7.5, k=0.85; 58 of 59 later re-uses took the positive c1
                # and all 63 were worse than baseline.
                ran_with = elite.get("coefficients_run")
                if isinstance(ran_with, dict) and ran_with and formula:
                    formula += (" [It was scored with these values, read from its case -- these, not "
                                "any numbers in the description, produced its score: "
                                + ", ".join(f"{k} = {v}" for k, v in list(ran_with.items())[:16]) + "]")
                elite_strategy = str(sel.get("strategy") or "").strip()

                if sel.get("action") == "widen" and not elite:
                    # `widen` means START A NEW CHAIN in a family we already
                    # know something about -- so select_action deliberately
                    # clears the elite: there is nothing to refine.
                    #
                    # Without this branch it fell through to the "build on the
                    # elite" text below with an empty one, and the proposer was
                    # handed "Build on family 'X' (best result so far, from
                    # iteration ?): ." -- a literal question mark, no formula,
                    # no runtime coefficients -- and was then told to supply a
                    # base_case_dir it had never been shown. A candidate that
                    # answered with action_type=experiment was dropped for
                    # having no valid base case. Latent on a wide archive,
                    # where widen is served by the empty-strategy-cell branch
                    # above, but live as soon as a family's strategy cells fill
                    # up, which is exactly what a small focused study looks
                    # like.
                    prior = _family_attempts(str(sel.get("family") or ""))
                    niche_lines.append(
                        f"{i}. WIDEN family '{sel.get('family')}'"
                        + (f" via strategy '{elite_strategy}'" if elite_strategy else "")
                        + ". This family has already been tried, and the point here is "
                        "NOT to refine its best result -- it is to attack the same "
                        "mechanism a genuinely different way, so the archive learns "
                        "whether the family has more in it than the one line already "
                        "explored. Propose an independent formulation: a different "
                        "functional form, a different place in the equations to act, or "
                        "a different limiting behaviour."
                        + (
                            "\n    What this family has already tried, and how it scored — "
                            "your formulation must be different from ALL of these, not just "
                            "from the best one:\n" + "\n".join(prior)
                            if prior else
                            "\n    Nothing in this family has a recorded formulation yet, so "
                            "any well-posed formulation of the mechanism is new."
                        )
                        + "\n    Use action_type=code_mod; there "
                        "is no parent model to reuse, so do NOT use action_type=experiment "
                        "and do not reference a base_case_dir."
                    )
                    continue
                # When the allocator chose to deepen, say so and show the
                # chain's trajectory. "Refine this" and "refine this, it has
                # improved twice in a row and is still moving" are different
                # instructions, and the second is the one that produced the
                # only depth-2 lineage in the last study.
                trace = sel.get("score_trace") or []
                if sel.get("experiment_only"):
                    # Must come BEFORE the deepen branch. Labelling this pick
                    # `action="deepen"` (so replay charges the arms for it) made
                    # it fall into that branch, which ends in `continue` and so
                    # skipped the experiment_only sentence further down -- the
                    # sentence became unreachable. The deepen text then told the
                    # proposer "Use action_type=code_mod", while the caller
                    # force-sets action="experiment" and requires non-empty
                    # finite `parameters`; a proposal written as a code_mod has
                    # no reason to supply any, so the candidate was dropped and
                    # the batch came back empty. This is the last-scraps branch,
                    # so an empty batch here ends the study.
                    elite = sel.get("elite") or {}
                    coeffs = _runtime_coefficients(Path(str(elite.get("case_dir", ""))))
                    niche_lines.append(
                        f"{i}. Re-run the existing compiled model in family "
                        f"'{sel.get('family')}' with different coefficients. "
                        f"There is only enough budget left for one coefficient "
                        f"change, so this MUST be action_type=experiment: no "
                        f"rebuild, no new C++. Set model_name_to_reuse and "
                        f"base_case_dir from that elite and give concrete "
                        f"numeric `parameters`."
                        + (f" Tunable coefficients it exposes: {', '.join(coeffs)}."
                           if coeffs else "")
                    )
                    continue
                if sel.get("action") == "deepen":
                    # Emitted for EVERY deepen, including a depth-0 root.
                    #
                    # Gating this on len(trace) > 1 suppressed it for 84% of
                    # deepen picks on the real archive, because most lineages
                    # are still a single candidate -- and a root can only ever
                    # become a chain through exactly those picks. The arm was
                    # switched off at the one moment it mattered, while the
                    # manager's prompt promised the opposite.
                    #
                    # One line per pick: this used to append a second line
                    # under the same index, so a batch of three produced
                    # instructions numbered 1, 1, 2, 3 against a prompt asking
                    # for exactly three candidates -- and a short batch aborts
                    # the round.
                    steps = " -> ".join(f"{v:.6g}" for v in trace) or "n/a"
                    # "Continue in the same direction" is wrong advice after a
                    # step that went backwards -- but the TRACE cannot detect
                    # that. The trace is the path from the root to the tip, and
                    # the tip is by definition the chain's best member, so the
                    # last step on it is always an improvement: measured over
                    # 1500 draws on the real archive, 59 deepen picks reported
                    # "improved" and 0 reported "regressed". This branch was
                    # dead, and every ordinary regression was being reported to
                    # the proposer as "continue in the same direction".
                    #
                    # A regression makes a SIBLING of the tip, not a next step,
                    # so the evidence lives off the path. `stalled` counts the
                    # scored attempts made since the tip was set; if there are
                    # any, the last thing this chain tried did not work.
                    stalled = int(sel.get("stalled") or 0)
                    if stalled:
                        improving = False
                    elif len(trace) > 1:
                        _dir = str(sel.get("direction") or "min").strip().lower()
                        delta = trace[-1] - trace[-2]
                        improving = delta < 0 if _dir != "max" else delta > 0
                    else:
                        improving = None
                    if improving is True:
                        started = (
                            f"Its refinement path so far: {steps} — the last step improved, "
                            f"so continue in the same direction"
                        )
                    elif improving is False:
                        _last = sel.get("last_attempt_score")
                        started = (
                            f"Its refinement path so far: {steps} — but "
                            + (
                                f"the {stalled} attempt(s) since then did NOT beat it"
                                + (f" (most recent scored {_last:.6g})"
                                   if isinstance(_last, (int, float)) else "")
                                if stalled else "the last step made it WORSE"
                            )
                            + ", so do not repeat that change; make a different single "
                            f"change from the same parent"
                        )
                    else:
                        started = (
                            f"It scores {steps} and has never been refined; this is the "
                            f"first refinement of it"
                        )
                    coeffs = _runtime_coefficients(Path(str(elite.get("case_dir", ""))))
                    niche_lines.append(
                        f"{i}. DEEPEN the lineage rooted at iteration "
                        f"{sel.get('lineage_id')}, family '{sel.get('family')}'"
                        + (f" via strategy '{elite_strategy}'" if elite_strategy else "")
                        + (f" (refinement {sel.get('depth')} of this chain)"
                           if sel.get("depth") else "")
                        + f". {started}. The model to change: {formula or '(not recorded)'}. "
                        + (
                            f"Its solved case is at {elite.get('case_dir', '')} — read it. "
                            "You have a shell and python3 with pyvista and numpy: open the "
                            "case, read the fields, compare them against the reference this "
                            "study scores on, and find out WHERE this model loses before you "
                            "decide what to change. The score is one number over a whole "
                            "field; the error is not spread evenly through it, and which "
                            "part of it is bad is the thing that tells you what to fix. Look "
                            "at what the model's own terms are doing wherever that turns out "
                            "to be. "
                            if elite.get("case_dir") else ""
                        )
                        + "Then improve the MECHANISM at the place it fails. A different "
                        "formulation of the same idea, a term that is missing where the "
                        "error is, a limiter that is binding where it should not, a "
                        "dependence that is wrong in that region — a structural change you "
                        "can name a reason for. Keep the idea, rebuild the part of it that "
                        "is not working. "
                        + (
                            f"It also exposes these coefficients at runtime: {', '.join(coeffs)}. "
                            "A coefficient-only change is cheap (action_type=experiment with "
                            f"parameters and base_case_dir={elite.get('case_dir', '')}, no "
                            "recompile) and worth doing when the diagnosis says the form is "
                            "right and only a magnitude is off — but not as a substitute for "
                            "looking. "
                            if coeffs else
                            "Use action_type=code_mod. "
                        )
                        + "Change one thing at a time so the next step is attributable, and "
                        "do not restart the mechanism from scratch. "
                        + refinement_record
                    )
                    continue
                niche_lines.append(
                    f"{i}. Build on family '{sel.get('family')}'"
                    + (
                        f" (its best result came via strategy '{elite_strategy}'; you may "
                        "keep that strategy or try this mechanism a different way — the "
                        "archive scores each combination separately)"
                        if elite_strategy else ""
                    )
                    + f" (best result so far, "
                    f"from iteration {elite.get('iteration', '?')}): {formula}. "
                    + (
                        f"That model exposes these coefficients at runtime: "
                        f"{', '.join(_runtime_coefficients(Path(str(elite.get('case_dir', '')))))}. "
                        "Changing any of them ALONE needs no recompile — use "
                        "action_type=experiment with parameters and base_case_dir, for half "
                        "the budget. "
                        if _runtime_coefficients(Path(str(elite.get("case_dir", "")))) else ""
                    )
                    + "Use action_type=experiment only for coefficient-only changes and include its base_case_dir; "
                    + ("You have only one budget unit left, so use action_type=experiment. " if sel.get("experiment_only") else "")
                    + "Otherwise use code_mod."
                )

        prompt = (
            f"Research topic: {topic}\n\n"
            f"Budget remaining: {budget_remaining}/{total_budget} units. "
            f"On this study a code_mod has been costing about "
            f"{_expected_candidate_cost(history, 'code_mod')} units and an experiment about "
            f"{_expected_candidate_cost(history, 'experiment')} — "
            + (
                "in this study every candidate is a fitted model and costs one unit, and every "
                "candidate is a code_mod.\n"
                if _study_mode_value() == "surrogate" else
                "a unit is one solver run, so the cost is set by how many cases a candidate "
                "has to be evaluated on, not by a flat per-candidate charge.\n"
            )
            + _study_resources(out_dir, disc_dir) + "\n\n"
            + (
                "CHOOSING HOW, NOT ONLY WHAT. Each candidate carries a `strategy`: how you "
                "will DETERMINE the modification, as distinct from which physics you are "
                "modifying. Reasoning a form out from physics is one way. Fitting "
                "coefficients by optimising the scored objective through the solver is "
                "another. Fitting a form to stored high-fidelity data before it ever meets "
                "the solver is another. Sweeping an already-compiled model's coefficients "
                "is another. They can be staged or combined.\n"
                "The archive below keeps a separate elite for every (mechanism, strategy) "
                "pair and reports what each strategy has actually returned, so this is a "
                "decision you can make from evidence rather than taste. Nothing here "
                "prefers one; a strategy earns budget by scoring.\n"
                "If a strategy needs steps beyond 'implement this hypothesis' — reading "
                "data files, running an optimiser, feeding a fitted result back into the "
                "model — put those steps in `plan`. The candidate agent has a shell, can "
                "read any file listed above, and can import the libraries listed above.\n\n"
            )
            # Via the shared helper, which also passes baseline_per_case. This
            # call site open-coded the summary and omitted it, so the proposer's
            # per-case difficulty block carried no baseline deltas -- it could
            # see which case scored worst in absolute terms but not which case
            # the model was actually losing ground on, which is the question the
            # block exists to answer.
            + f"{_render_archive_summary(archive, disc_dir)}\n\n"
            + (
                f"Families already evaluated in this study (do NOT propose these as new): "
                f"{', '.join(known_families)}\n\n" if known_families else "\n"
            )
            + (
                "Already evaluated in this study — do NOT propose any of these again, "
                "they are spent budget with known results:\n"
                + "\n".join(tried_lines)
                + "\n\n"
                if tried_lines else ""
            )
            + (
                "DIRECTIONS FROM THE LITERATURE STAGE — this study's hypothesis stage "
                "generated these against the retrieved papers. They are one source of ideas, "
                "not a preference: a mechanism of your own, including one not reported in "
                "the literature, is equally welcome. Skip any whose idea appears in the "
                "already-evaluated list above.\n"
                + "\n".join(
                    f"  - {d['name']}: {d['detail']}" if d["detail"] else f"  - {d['name']}"
                    for d in directions
                )
                + "\n\n"
                if directions else ""
            )
            + (
                # Solver studies only: a fitted-model study's candidate is not a
                # solver model, and an implementation study's spec is fixed.
                model_requirements_block()
                + "Each candidate must meet the MUST HOLD list for what it modifies; say how "
                "in `requirements_check`, with any STATED REASON ONLY item it uses and why.\n\n"
                if _study_mode_value() == "solver" else ""
            )
            + f"Propose exactly {len(picks)} concrete candidate modifications, one per "
            "instruction below — each must be specific enough to implement directly "
            "(named equations/terms/coefficients, not a vague direction):\n"
            + "\n".join(niche_lines)
        )
        try:
            if not picks:
                # Nothing was selected, so the prompt reads "Propose exactly 0
                # candidate modifications". Asking the model that wastes a call
                # per manager retry and can only come back empty.
                raw_candidates = []
            else:
                batch = structured_output(foam_llm(), _OEDCandidateBatch).invoke(prompt)
                raw_candidates = [c.model_dump() for c in batch.candidates]
        except Exception as exc:
            # A malformed structured-output response is a transient proposer
            # failure, not a reason to hand the manager a raw traceback with
            # no idea what to do next. No budget was spent, so retrying is
            # always safe.
            return {
                "error": (
                    f"Candidate proposer failed ({type(exc).__name__}: {exc}). No budget was "
                    "consumed — call this tool again, optionally with a smaller num_candidates."
                ),
                "candidates": [],
            }
        if len(raw_candidates) < len(picks):
            return {
                "error": f"Candidate proposer returned {len(raw_candidates)} candidates for {len(picks)} requested niches.",
                "candidates": [],
            }

        candidates: List[Dict[str, Any]] = []
        # Seeded from every variant name this study has already spent budget
        # on, not just this batch: a repeated name would write into the same
        # cand_<name> directory, overwrite the earlier candidate_record.json,
        # and then be skipped as already-recorded — paying for a candidate
        # whose result is discarded and corrupting the earlier one's case_dir.
        seen_variants: set[str] = {
            str(h.get("variant_name") or "") for h in history if isinstance(h, dict)
        }
        seen_variants.discard("")
        # What has already been *evaluated*, by content. Budget is the scarce
        # resource here, and paying twice for the same hypothesis buys nothing.
        # Which recorded iteration a compiled case belongs to. An experiment's
        # real parent is the case it is actually re-run from, and the proposer
        # supplies that as `base_case_dir` -- which takes precedence over the
        # selection's elite when the two disagree. Deriving parent_iteration
        # from the selection alone therefore let a candidate be built on one
        # model and recorded as a child of another, and parent_iteration is the
        # single field the lineage reconstruction, the deepen-vs-parent bar and
        # the experiment fingerprint all trust.
        iteration_by_case: Dict[str, int] = {}
        for h in history:
            if not isinstance(h, dict):
                continue
            cdir = str(h.get("case_dir") or "").strip()
            try:
                it = int(h.get("iteration"))
            except (TypeError, ValueError):
                continue
            if cdir:
                try:
                    iteration_by_case[str(Path(cdir).resolve())] = it
                except (OSError, ValueError):
                    iteration_by_case[cdir] = it

        def _resolved_parent(cand: Dict[str, Any], elite_entry: Dict[str, Any]) -> Any:
            """The iteration this candidate is really built from."""
            base = str(cand.get("base_case_dir") or "").strip()
            if base:
                try:
                    hit = iteration_by_case.get(str(Path(base).resolve()))
                except (OSError, ValueError):
                    hit = iteration_by_case.get(base)
                if hit is not None:
                    return hit
            return (elite_entry or {}).get("iteration")

        seen_fingerprints: set[str] = {
            _oed_candidate_fingerprint(
                str(h.get("family") or ""),
                str(h.get("action_type") or ""),
                str(h.get("model_description") or ""),
                h.get("parameters") if isinstance(h.get("parameters"), dict) else None,
                strategy=str(h.get("strategy") or ""),
                parent_iteration=h.get("parent_iteration"),
            )
            for h in history
            if isinstance(h, dict) and h.get("action_type") in {"code_mod", "experiment"}
        }
        duplicates_skipped: List[str] = []
        # Families claimed earlier in THIS batch. archive.niches only knows
        # about families that have already been *evaluated*, so without this
        # every pick in an opening round (empty archive -> every pick is
        # "propose a new family") accepts whatever the proposer returns, and
        # three variants of one family sail through as three new families.
        batch_families: set[str] = set()
        committed_cost = 0
        for i, (candidate, selection) in enumerate(zip(raw_candidates, picks), 1):
            action = candidate.get("action_type")
            if selection.get("is_new"):
                action = "code_mod"
            elif selection.get("experiment_only"):
                action = "experiment"
            cost = _expected_candidate_cost(history, action)
            if committed_cost + cost > budget_remaining:
                continue
            candidate["action_type"] = action
            candidate["variant_name"] = _safe_variant_slug(candidate.get("variant_name", ""), f"candidate_{budget_used + i:03d}")
            base_slug = candidate["variant_name"]
            suffix = 2
            while candidate["variant_name"] in seen_variants:
                candidate["variant_name"] = f"{base_slug}_{suffix}"
                suffix += 1
            seen_variants.add(candidate["variant_name"])

            # The strategy the proposer declared, binned to the archive's
            # coarse vocabulary. Free text would give every candidate its own
            # niche and destroy the second dimension's usefulness; see
            # oed_search_archive.STRATEGIES.
            # use_llm: the plan is prose, and whether it fits or merely reads
            # data is a judgement the keyword table gets wrong -- see
            # normalize_strategy. This is a live proposal, so the model call is
            # paid once here and the answer is stored; replay never re-asks.
            candidate["strategy"] = normalize_strategy(
                candidate.get("strategy") or candidate.get("plan") or candidate.get("hypothesis", ""),
                plan=candidate.get("plan") or "",
                hypothesis=candidate.get("hypothesis") or "",
                use_llm=True,
            )

            elite = selection.get("elite") or {}
            if selection.get("family"):
                candidate["target_family"] = selection["family"]
            else:
                # Niche identity is deterministic and comes from the same
                # classifier used during archive replay. Do not let the LLM
                # invent a label that makes an old family look new.
                # use_llm=True: this is the ONE place a family is decided for
                # a brand-new proposal, and it is stamped into history.json so
                # replay never has to re-derive it. The keyword table cannot
                # name a mechanism nobody added to it, and an over-broad label
                # merges distinct approaches into one archive niche.
                classified = SearchArchive.classify(
                    candidate.get("hypothesis", ""),
                    candidate.get("model_name_to_reuse", ""),
                    use_llm=True,
                )
                # Only an in-batch collision is a reason to drop a proposal.
                # Dropping because the family already exists in the ARCHIVE
                # deadlocks the search: once every family has been visited,
                # select_niche keeps returning "propose a new family" (all
                # elites are None, so every q ties and the zero-visit new
                # option wins), every proposal classifies into some existing
                # family, and every one is discarded — the tool returns an
                # empty list forever while budget_used never advances.
                # Observed: six families visited, then nothing but empty
                # batches until the run gave up.
                if selection.get("is_new") and classified in batch_families:
                    continue
                candidate["target_family"] = classified
            fingerprint = _oed_candidate_fingerprint(
                str(candidate.get("target_family") or ""),
                str(action or ""),
                str(candidate.get("hypothesis") or ""),
                candidate.get("parameters") if isinstance(candidate.get("parameters"), dict) else None,
                strategy=str(candidate.get("strategy") or ""),
                parent_iteration=_resolved_parent(candidate, elite),
            )
            repeats = None
            if fingerprint in seen_fingerprints:
                repeats = "an identical proposal"
            elif not (action == "experiment" and candidate.get("parameters")):
                # Exact-keyed coefficient experiments are already settled above;
                # everything else needs a reading of what the proposal actually
                # does, which is a judgement, not a string comparison.
                repeats = _llm_duplicate_of(candidate, history, foam_llm())
            if repeats:
                duplicates_skipped.append(
                    f"{str(candidate.get('hypothesis') or '')[:100]} (repeats {repeats})"
                )
                seen_variants.discard(candidate["variant_name"])
                continue
            seen_fingerprints.add(fingerprint)
            batch_families.add(str(candidate["target_family"]))
            if action == "experiment":
                base_case = (
                    candidate.get("base_case_dir")
                    or elite.get("case_dir")
                    or elite.get("compiled_case_dir")
                )
                parameters = candidate.get("parameters") or {}
                parameters_valid = bool(parameters) and all(
                    re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key))
                    and isinstance(value, (int, float))
                    and math.isfinite(float(value))
                    for key, value in parameters.items()
                )
                if not base_case or not Path(base_case).is_dir() or not parameters_valid:
                    # An experiment without a compiled parent or actual
                    # finite coefficient changes would only rerun stale or
                    # malformed baseline data.
                    continue
                candidate["base_case_dir"] = str(Path(base_case).resolve())
                candidate["parameters"] = {str(k): float(v) for k, v in parameters.items()}
            # Lineage: which archive entry this candidate was built from.
            # Recorded here, where it is actually known, rather than asked of
            # the subagent later — a candidate's parent is a fact about the
            # selection, not something to be re-typed through two prompts.
            # From the case actually being built on, not just the selection --
            # see `_resolved_parent`. `base_case_dir` was normalised just above
            # for an experiment, so this reads the resolved path.
            candidate["parent_iteration"] = _resolved_parent(candidate, elite)
            # From this candidate's own `selection` -- the same pick that set
            # parent_iteration just above -- so it stays correct however many
            # candidates the loop skips. Recorded so record_candidate_results
            # can tell the allocator whether this arm paid off.
            candidate["search_action"] = selection.get("action")
            candidate["lineage_id"] = selection.get("lineage_id")
            committed_cost += cost
            candidates.append(candidate)

        # Persisted so oed_score_candidate can stamp family/lineage onto
        # candidate_record.json from the tool that decided them, instead of
        # trusting whatever the candidate-runner echoes back.
        proposals = _read_json(disc_dir / "proposals.json") or {}
        for candidate in candidates:
            proposals[candidate["variant_name"]] = {
                "target_family": candidate.get("target_family"),
                "parent_iteration": candidate.get("parent_iteration"),
                "action_type": candidate.get("action_type"),
                # Carried through to candidate_record.json and thus history.json.
                # Without them a coefficient experiment's only durable identity
                # was its prose description, and the proposer worded the same
                # experiment seven different ways — "Increase c_cd from 0.5 to
                # 1.0 ..." and "SA-Cross-Diffusion with c_cd=1.0" are the same
                # run and no text comparison will ever say so.
                "parameters": candidate.get("parameters") or {},
                "model_name_to_reuse": candidate.get("model_name_to_reuse", ""),
                "strategy": candidate.get("strategy", ""),
                "plan": candidate.get("plan", ""),
                "requirements_check": candidate.get("requirements_check", ""),
                # Which allocation arm produced this candidate, so its outcome
                # can be fed back to that arm. Without it the widen/new_family
                # arms never leave their priors and the refine-versus-explore
                # split stays fixed -- the schedule Xin26 shows is suboptimal.
                "search_action": candidate.get("search_action"),
                "lineage_id": candidate.get("lineage_id"),
            }
        _write_json(disc_dir / "proposals.json", proposals)

        result = {
            "candidates": candidates,
            "archive_summary": _render_archive_summary(archive, disc_dir),
            "budget_used": budget_used,
            "budget_remaining": budget_remaining,
            "proposed_cost": committed_cost,
        }
        if duplicates_skipped:
            # Surfaced, not swallowed: a batch that shrinks silently looks like
            # the proposer under-delivering, and the fix (tell it what has
            # already been tried) is invisible unless the skips are reported.
            result["duplicates_skipped"] = duplicates_skipped
        if not candidates:
            # Every pick can legitimately be filtered out (duplicate family,
            # unaffordable cost, an experiment with no compiled parent). Say
            # so explicitly with a way forward — an empty list and no error
            # reads as "nothing to do", and the manager can loop on it forever
            # without budget_used ever advancing.
            # Against what a candidate ACTUALLY costs, not the old flat 2.
            # With a measured cost of ~48, any remainder in [2, 47] left this
            # saying "affordable" while every pick was dropped by the cost
            # filter -- so the tool returned nothing, told the manager not to
            # treat it as finished, and the manager looped, paying a proposer
            # call per round and never reaching the paper stage.
            cheapest = _expected_candidate_cost(history, "experiment")
            # An exhausted endgame is not "affordable": the remaining budget
            # cannot fund a rebuild, and there is no compiled elite left whose
            # coefficients an experiment could vary.
            #
            # Nor is a remainder below a rebuild's cost. Below it the
            # last-scraps experiment branch above has already had its turn this
            # call, and force_new_families only offers new families, which need
            # a rebuild. Measured on the search ablation (2026-11-12): m1_s1 at
            # 251/258 with a rebuild costing 8 was told 32 times to retry with
            # force_new_families, got an empty batch each time, and sat idle
            # for 8 h; W0_s1 (252/258, rebuild 9) did the same 21 times.
            affordable = (
                budget_remaining >= cheapest
                and budget_remaining >= _expected_candidate_cost(history, "code_mod")
                and not endgame_exhausted
            )
            guidance = (
                "Call this tool again with force_new_families=True — that requires every "
                "niche to be a family the archive has never seen, which is what breaks the "
                "loop. Do NOT treat this as the search being finished: "
                f"budget_remaining={budget_remaining} of {total_budget}."
                if affordable else
                f"budget_remaining={budget_remaining} of {total_budget} can only fund a "
                f"coefficient experiment ({cheapest} units), and no compiled model in the "
                f"archive exposes a coefficient to vary, so the search really is finished. "
                "force_new_families will NOT help — a new family needs a full rebuild."
                if endgame_exhausted else
                f"budget_remaining={budget_remaining} is below the {cheapest} units the "
                f"cheapest candidate has been costing in this study, "
                "so the search really is finished."
                if budget_remaining < cheapest else
                f"budget_remaining={budget_remaining} cannot fund a rebuild "
                f"({_expected_candidate_cost(history, 'code_mod')} units), and no "
                "coefficient experiment survived validation, so the search really is "
                "finished. force_new_families will NOT help — a new family needs a "
                "full rebuild."
            )
            result["error"] = (
                "No candidate survived validation this round (duplicate families, "
                "unaffordable cost, or an experiment with no compiled parent). No budget "
                "was consumed. " + guidance
            )
            result["force_new_families_available"] = affordable
            # A candidate still running will be recorded and may change the
            # verdict, so only a search with nothing in flight is closed here.
            in_flight = _read_json(disc_dir / "background_candidates.json") or {}
            in_flight = [
                j for j in in_flight.values()
                if isinstance(j, dict) and not j.get("finished_at")
            ] if isinstance(in_flight, dict) else []
            if not affordable and not in_flight:
                # The verdict above was only ever said to the manager, so
                # search_status.json kept search_complete=false, the CLI kept
                # auto-continuing, and no done checkpoint was written. Record it
                # and close the search through the same path an exhausted budget
                # takes (promotion, bridge, done checkpoint).
                _write_json(disc_dir / "no_affordable_candidate.json", {
                    "budget_used": budget_used,
                    "budget_remaining": budget_remaining,
                    "endgame_exhausted": endgame_exhausted,
                    "at": datetime.now(timezone.utc).isoformat(),
                })
                closed = oed_record_candidate_results([])
                result["search_complete"] = closed.get("search_complete")
        return result

    def oed_record_candidate_results(candidate_dirs: List[str]) -> dict:
        """Record a finished batch of candidates into the search history and
        archive. Pass the exact candidate_dir paths you used when launching
        each oed-candidate-runner task — each one's oed_score_candidate call
        already wrote a candidate_record.json there; this reads those back
        (not whatever the subagent said in prose) so nothing gets lost in
        transcription.

        Returns budget_used, proceed_count, is_saturated, and the updated
        archive summary — use these to decide whether to call
        oed_propose_candidates again or move on to interpret_case /
        analyze_all_cases / write_paper for whichever candidates PROCEEDed.
        """
        disc_dir = _oed_disc_dir()
        disc_dir.mkdir(parents=True, exist_ok=True)
        history_path = disc_dir / "history.json"
        history = _read_json(history_path) or []
        if not isinstance(history, list):
            history = []
        next_iter = max([int(h.get("iteration", 0)) for h in history], default=0) + 1
        already_recorded = {
            str(h.get("candidate_dir", "")) for h in history if isinstance(h, dict) and h.get("candidate_dir")
        }

        def _score_value(rec: Any) -> Optional[float]:
            score = rec.get("score") if isinstance(rec, dict) else None
            if not isinstance(score, dict):
                return None
            value = score.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return float(value)

        # `already_recorded` keys on the candidate directory, so a finished
        # case copied into a second `cand_*` wrapper under a new variant name
        # enters history twice. Measured on ph_gemini38_20260902_2349:
        # `sa_enstrophy_core_suppression` (iteration 45) reappeared as
        # `sa_enstrophy_elite_proceed` (72), and `sa_sls_sensor` (38) as
        # `sa_sls_elite_proceed` (73). Each duplicate charged its cost to the
        # budget a second time, gave its family a second archive visit it had
        # not earned, and -- because both carried a PROCEED stamp from an
        # earlier, lower target -- closed the search 2386 solver runs early.
        #
        # The tell is that the resubmitted case directory is still named after
        # the candidate it was built for, not after the one submitting it. A
        # bit-identical score is required as well: scores alone are not an
        # identity (across these two studies 16 groups of records share one to
        # every digit -- refits that settle on the parent's coefficients, and
        # near-baseline modifications that change nothing measurable), and a
        # case rebuilt under the same name with different coefficients scores
        # differently and must still be recorded.
        recorded_by_variant: Dict[str, Dict[str, Any]] = {}
        for _h in history:
            if not isinstance(_h, dict):
                continue
            _name = str(_h.get("variant_name") or "")
            if _name and _name not in recorded_by_variant:
                recorded_by_variant[_name] = _h

        def _resubmitted_case_of(rec: Any) -> Optional[Dict[str, Any]]:
            if not isinstance(rec, dict):
                return None
            case_dir = str(rec.get("case_dir") or "")
            if not case_dir:
                return None
            built_for = Path(case_dir.rstrip("/")).name
            mine = str(rec.get("variant_name") or "")
            if not built_for or built_for == mine:
                return None
            prior = recorded_by_variant.get(built_for)
            if prior is None:
                return None
            mine_score, prior_score = _score_value(rec), _score_value(prior)
            if mine_score is None or prior_score is None or mine_score != prior_score:
                return None
            return prior


        # Every finished candidate on disk, not only the ones the manager
        # remembered to pass.
        #
        # A candidate's result becomes durable the moment oed_score_candidate
        # writes candidate_record.json, but it only enters history.json when
        # the manager later calls this with that directory. Anything that ends
        # the process in between -- a crash, a kill, an interrupt, a manager
        # that simply concludes the batch produced nothing -- strands it.
        # Measured on run closure_20260826_codex: sst_crossdiff_scale_065 sat
        # unrecorded with a complete record and the best score in the study
        # (0.11028, +2.92% over baseline) while the manager reported that the
        # batch "produced no recorded candidate directories" and moved on.
        #
        # Sweeping costs a directory listing. Records already in history are
        # skipped by candidate_dir below, so re-recording is impossible.
        #
        # The file's existence is NOT proof that scoring finished -- since the
        # repair path was added, oed_apply_repair and oed_note_repair_attempt
        # both create it early to bank an attempt before the work runs. What
        # keeps an unscored candidate out of history is the case_dir check
        # below: a repair-only record has no case_dir, so it fails to resolve
        # inside the candidate and is reported missing rather than recorded.
        swept: List[str] = []
        # Auto-swept candidates held back because a repair is still in flight.
        deferred: List[str] = []
        requested = {str(Path(c).expanduser().resolve()) for c in candidate_dirs}
        def _repair_in_flight(rec: Any) -> bool:
            """A null-scored candidate that still has repair attempts left.

            Its record is complete and its case_dir resolves, so it passes
            every guard the sweep applies -- and sweeping it freezes it into
            history as FAILED/score:null. Once recorded it can never be
            corrected, because the already_recorded check below used to skip it
            outright, so the repaired result was written to disk and silently
            dropped. That is how the best model in a study can end up filed as
            a failure: the real run has iteration 29 (elite_sst_sas025) sitting
            in history as FAILED with repair_attempts 1 and a repair_log.
            """
            if not isinstance(rec, dict) or rec.get("score") is not None:
                return False
            # Not held back when its own diagnosis says no repair is coming: a
            # null score judged not repairable used to be deferred on every call,
            # so it never reached history (malmo_gptoss120b_bedrock_20260913b).
            diagnosis = rec.get("failure_diagnosis")
            if isinstance(diagnosis, dict) and diagnosis.get("ok") and (
                    not diagnosis.get("repairable") or diagnosis.get("alters_graded_setup")):
                return False
            return int(rec.get("repair_attempts", 0) or 0) < _OED_REPAIR_ATTEMPTS

        for record_path in sorted(disc_dir.glob("cand_*/candidate_record.json")):
            found = str(record_path.parent.resolve())
            if found in requested or found in already_recorded:
                continue
            # Only auto-swept dirs are held back. If the manager passes one
            # explicitly it means that candidate really is finished.
            if _repair_in_flight(_read_json(record_path)):
                deferred.append(found)
                continue
            # Same for a build the model provider stopped (rate limits, server
            # errors) while it can still be re-run: filed now, it would enter
            # history as a failed idea that never actually ran.
            _diag = _read_json(record_path.parent / "unclean_finish_diagnosis.json") or {}
            _ext = int((_read_json(record_path.parent / "candidate_attempts.json") or {}).get("extensions_used", 0) or 0)
            if (_diag.get("stopped_because") == "provider_error"
                    and (_read_json(record_path) or {}).get("score") is None
                    and _ext < _OED_EXTENSION_ATTEMPTS):
                deferred.append(found)
                continue
            swept.append(found)
        candidate_dirs = list(candidate_dirs) + swept
        repaired: List[str] = []
        duplicates: List[Dict[str, Any]] = []

        missing: List[str] = []
        for cdir in candidate_dirs:
            candidate_path = Path(cdir).expanduser().resolve()
            if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
                missing.append(str(candidate_path))
                continue
            resolved_cdir = str(candidate_path)
            record_path = candidate_path / "candidate_record.json"
            record = _read_json(record_path)
            if not record:
                if resolved_cdir not in already_recorded:
                    missing.append(resolved_cdir)
                continue
            if resolved_cdir in already_recorded:
                # Already in history -- but the record on disk may have moved on
                # since, which is exactly what a successful repair does. Skipping
                # unconditionally meant a repaired candidate kept its stale
                # FAILED/null entry forever, while the arms had already been
                # charged a loss for it and its extra solver runs went unbilled.
                prior = next(
                    (h for h in history
                     if isinstance(h, dict) and str(h.get("candidate_dir", "")) == resolved_cdir),
                    None,
                )
                if prior is None or prior.get("score") == record.get("score"):
                    continue
                if prior.get("score") is not None:
                    # Only a null -> scored correction is applied. Overwriting a
                    # score that already existed would let a late rewrite silently
                    # restate a result the search has already acted on.
                    continue
                keep_iter = prior.get("iteration")
                prior.clear()
                prior.update(record)
                prior["iteration"] = keep_iter
                prior["candidate_dir"] = resolved_cdir
                repaired.append(resolved_cdir)
                continue
            try:
                Path(str(record.get("case_dir", ""))).resolve().relative_to(candidate_path)
            except (ValueError, OSError):
                missing.append(resolved_cdir)
                continue
            prior_same = _resubmitted_case_of(record)
            if prior_same is not None:
                duplicates.append({
                    "candidate_dir": resolved_cdir,
                    "variant_name": str(record.get("variant_name", "")),
                    "already_recorded_as_iteration": prior_same.get("iteration"),
                    "already_recorded_as_variant": str(prior_same.get("variant_name", "")),
                    "score": _score_value(record),
                })
                print(
                    f"[oed] {record.get('variant_name')!r} submits the case built "
                    f"for {prior_same.get('variant_name')!r} (iteration "
                    f"{prior_same.get('iteration')}) with an identical score. "
                    f"Not recording it twice.",
                    flush=True,
                )
                continue
            record["iteration"] = next_iter
            record["candidate_dir"] = resolved_cdir
            next_iter += 1
            history.append(record)
            already_recorded.add(resolved_cdir)
            name = str(record.get("variant_name") or "")
            if name:
                recorded_by_variant.setdefault(name, record)
        _write_json(history_path, history)

        config = _read_json(disc_dir / "search_config.json") or {}
        archive = SearchArchive()
        archive.replay(history, baseline_direction=str(config.get("baseline_direction", "min")))
        real_evals = [h for h in history if h.get("action_type") in ("code_mod", "experiment")]
        budget_used = sum(int(h.get("cost", 0) or 0) for h in real_evals)
        proceed_count = sum(1 for h in real_evals if h.get("status") == "PROCEED")
        total_budget = int(config.get("total_budget", 0) or 0)
        window = _saturation_window(config, real_evals, total_budget)
        saturated = archive.is_saturated(window=window)
        budget_exhausted = bool(total_budget and budget_used >= total_budget)
        # oed_propose_candidates found nothing the remainder can fund, and no
        # budget has been spent since it said so.
        no_affordable = _read_json(disc_dir / "no_affordable_candidate.json") or {}
        if no_affordable.get("budget_used") == budget_used:
            budget_exhausted = True
        # Candidates that measurably beat the baseline. This — not an
        # interpreter verdict — is what makes a candidate worth promoting.
        #
        # `PROCEED` is set by `interpret_case`, and `interpret_case` only
        # resolves cases already promoted into `cases/`. Gating promotion on
        # `proceed_count > 0` therefore closed a loop that could never open:
        # interpretation needs promotion, promotion needs interpretation.
        # Measured on a real study — 49 evaluations, 23 of them better than
        # baseline, best +4.90% — nothing was ever promoted, `search_complete`
        # stayed false at 64/100 budget despite the archive reporting
        # saturation, and the manager could not reach interpretation, analysis
        # or the paper. It tried to register the cases by hand, was correctly
        # refused by the protected-artifact guard, and stopped.
        #
        # Promoting on measured improvement lets `interpret_case` do its actual
        # job — judging whether a numerically better case is *physically*
        # acceptable — instead of being a precondition for itself. A candidate
        # that is worse than baseline is still never promoted, and a study
        # where nothing beat baseline still ends with nothing to write up.
        # Only a verified baseline may decide what "beats baseline" means.
        # An unverified one is either a partial artifact from a setup that did
        # not finish, or a number measured over a different case set -- and
        # either way comparing 32-case candidate means against it is arithmetic
        # rather than evidence. With no verified baseline nothing counts as
        # improving, so nothing is promoted and the study says so, which is the
        # honest outcome; oed_setup_search has to complete first.
        baseline_doc = _read_json(disc_dir / "baseline_score.json") or {}
        baseline_value = baseline_doc.get("value") if baseline_doc.get("verified") else None
        if baseline_doc and not baseline_doc.get("verified"):
            print(
                "[oed] baseline_score.json is not marked verified, so no candidate "
                "can be judged against it. Re-run oed_setup_search to completion "
                "before reading anything into these results.",
                flush=True,
            )
        direction = str(config.get("baseline_direction", "min")).strip().lower()

        def _beats_baseline(entry: Dict[str, Any]) -> bool:
            score = entry.get("score") if isinstance(entry.get("score"), dict) else None
            value = (score or {}).get("value")
            if value is None or baseline_value is None:
                return False
            try:
                return float(value) > float(baseline_value) if direction == "max" else float(value) < float(baseline_value)
            except (TypeError, ValueError):
                return False

        improving = [h for h in real_evals if _beats_baseline(h)]

        # Saturation is not the same as success, and treating it as such let a
        # study close itself having missed the objective it was given.
        #
        # `target_reached` re-measures each candidate's improvement against the
        # target in force now, while `improving` counts anything merely better
        # than baseline. The old rule accepted either, so one candidate a hair
        # above baseline was enough to call a saturated search finished.
        # Measured on ph_codex_20260902_1806, which asks for 30%: it
        # declared itself complete at -4.53% with 95 of 256
        # budget spent, again at -7.77%, and again at -25.83% with 1366 of
        # 3000 spent. Each time it was pushed to continue it improved
        # substantially, so saturation was wrong on every occasion it fired.
        #
        # Saturation still ends a study that has no stated target -- there is
        # then nothing to be short of -- and a met target still ends one
        # normally. Budget exhaustion always ends one. Only "gave up early on
        # a target it was given" changes, and that is the case where the
        # remaining budget is the whole point.
        target_pct = float(config.get("target_improvement_pct", 0.0) or 0.0)
        # Re-measure against the target this study is running under NOW, rather
        # than trusting each candidate's `status`/`target_met` stamp. Those are
        # written by oed_score_candidate at the moment that candidate was
        # scored, against whatever target search_config.json held then, and
        # they are never revised. Measured on ph_gemini38_20260902_2349: two
        # result files written Sep 4 under a 5% target (+6.56% and +6.11%,
        # both stamped PROCEED) were re-submitted a day later, after the target
        # had been raised to 30%. proceed_count went to 2, this guard stood
        # down, and the study closed itself at 614 of 3000 budget having
        # reached 6.56% of a 30% goal. An improvement number is comparable
        # across targets; a PROCEED stamp is not.
        target_reached = any(
            isinstance(h.get("improvement_pct"), (int, float))
            and float(h["improvement_pct"]) >= target_pct
            for h in real_evals
        )
        target_declared_and_unmet = target_pct > 0.0 and not target_reached
        search_complete = budget_exhausted or (
            saturated
            and (target_reached or bool(improving))
            and not target_declared_and_unmet
        )
        if saturated and target_declared_and_unmet and not budget_exhausted:
            print(
                f"[oed] archive saturated, but this study asks for "
                f"{target_pct:g}% and no candidate has reached it "
                f"({budget_used}/{total_budget} budget used). Not treating "
                f"saturation as completion; propose from families the archive "
                f"has not reached.",
                flush=True,
            )
        has_winner = target_reached or bool(improving)

        promoted_case_ids: List[str] = []
        if search_complete and has_winner:
            cases_root = out_dir / "cases"
            cases_root.mkdir(parents=True, exist_ok=True)
            # Promotion is re-entered on every call once the search is
            # complete (a retry after a Ctrl-C pause, a resume, or simply the
            # manager calling this tool twice). _copy_completed_case is
            # rmtree-then-copytree, so re-promoting an already-interpreted
            # case silently destroys the decision.json and figures
            # interpret_case wrote into it, and resets bridge.json's decisions
            # to empty. Copy only what is not already promoted and intact.
            already_promoted = {
                str(cid)
                for cid in ((_read_json(out_dir / "bridge.json") or {}).get("case_ids") or [])
                if (cases_root / str(cid) / "run_result.json").is_file()
            }
            # Preserve the approved requirements this study ran on. They are
            # the authority _canonical_requirement and run_mesh_gate validate
            # against, so replacing them with OED stubs made every later
            # run_case_native fail with "requirement_text does not match the
            # approved requirements.json entry" for a genuinely approved
            # requirement. Drop only this tool's own previously-written stubs,
            # so repeated calls don't accumulate duplicates.
            existing_requirements = _read_json(out_dir / "requirements.json") or []
            requirements: List[Dict[str, Any]] = [
                item for item in existing_requirements
                if isinstance(item, dict) and item.get("study_id") != "open_discovery"
            ]
            existing_manifest = _read_json(out_dir / "manifest.json") or {}
            manifest_entries: List[Dict[str, Any]] = [
                item for item in (existing_manifest.get("cases") or [])
                if isinstance(item, dict) and not str(item.get("case_id", "")).startswith("case_oed_")
            ]

            baseline = _read_json(disc_dir / "baseline_score.json") or {}
            baseline_src = Path(str(config.get("baseline_case_dir", "")))
            if baseline_src.is_dir():
                baseline_id = "case_oed_baseline"
                baseline_dst = cases_root / baseline_id
                if baseline_id not in already_promoted:
                    _copy_completed_case(baseline_src, baseline_dst)
                baseline_ok = (
                    True if _study_mode_value() == "surrogate"
                    else _case_has_clean_solver_log(baseline_dst)
                )
                _write_json(
                    baseline_dst / "run_result.json",
                    {
                        "status": "success" if baseline_ok else "failed",
                        "success": baseline_ok,
                        "case_id": baseline_id,
                        "case_dir": str(baseline_dst),
                        "source_case_dir": str(baseline_src),
                        "role": "oed_baseline",
                        "error_logs": [] if baseline_ok else ["No clean solver log found in promoted baseline."],
                    },
                )
                promoted_case_ids.append(baseline_id)
                requirements.append({"case_id": baseline_id, "user_requirement_text": f"OED baseline for: {config.get('topic', '')}", "study_id": "open_discovery"})
                manifest_entries.append({"case_id": baseline_id, "case_path": str(baseline_dst), "status": "success" if baseline_ok else "failed"})

            # Promote the baseline-beating candidates, best first, rather than
            # every valid evaluation. A saturated search runs dozens of
            # candidates, most of them worse than baseline; copying all of them
            # means dozens of full OpenFOAM case trees on disk and an
            # interpret_case call each, to build a comparison table whose extra
            # rows are all "worse than the control". The ones that beat the
            # baseline are the result; the rest are already recorded in
            # history.json for the search narrative.
            def _score_of(entry: Dict[str, Any]) -> float:
                value = (entry.get("score") or {}).get("value")
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    return float("inf")
                return -value if direction == "max" else value

            promotable = sorted(improving, key=_score_of)[:_OED_MAX_PROMOTED]
            if len(improving) > len(promotable):
                print(
                    f"[oed] promoting the {len(promotable)} best of {len(improving)} "
                    "baseline-beating candidates; the rest remain in history.json",
                    flush=True,
                )

            for idx, entry in enumerate(promotable, 1):
                if not entry.get("valid_case"):
                    continue
                src = Path(str(entry.get("case_dir", "")))
                if not src.is_dir():
                    continue
                case_id = f"case_oed_{idx:03d}"
                dst = cases_root / case_id
                if case_id not in already_promoted:
                    _copy_completed_case(src, dst)
                execution_ok = bool(entry.get("execution_ok")) and (
                    _study_mode_value() == "surrogate" or _case_has_clean_solver_log(dst)
                )
                _write_json(
                    dst / "run_result.json",
                    {
                        "status": "success" if execution_ok else "failed",
                        "success": execution_ok,
                        "case_id": case_id,
                        "case_dir": str(dst),
                        "source_case_dir": str(src),
                        "oed_status": entry.get("status"),
                        "score": entry.get("score"),
                        "error_logs": [] if execution_ok else ["Candidate execution did not finish with a clean solver log."],
                    },
                )
                promoted_case_ids.append(case_id)
                requirements.append({
                    "case_id": case_id,
                    "user_requirement_text": str(entry.get("model_description", "")),
                    "study_id": "open_discovery",
                    "oed_status": entry.get("status"),
                })
                manifest_entries.append({"case_id": case_id, "case_path": str(dst), "status": "success" if execution_ok else "failed"})

            _write_json(out_dir / "requirements.json", requirements)
            _write_json(out_dir / "manifest.json", {"study_id": out_dir.name, "topic": config.get("topic", ""), "cases": manifest_entries})
            stop_reason = "budget_exhausted" if budget_exhausted else "archive_saturated_with_winner"
            bridge = {
                "provenance": "cfd-open-discovery:bridge:v1",
                "case_ids": promoted_case_ids,
                # interpret_case writes its verdicts back into this dict, so
                # resetting it to {} on a repeat call would throw away every
                # interpretation already made.
                "decisions": (_read_json(out_dir / "bridge.json") or {}).get("decisions") or {},
                "history_path": str(history_path),
                "stop_reason": stop_reason,
            }
            _write_json(out_dir / "bridge.json", bridge)
            artifact = {
                "budget_total": total_budget,
                "budget_used": budget_used,
                "stop_reason": stop_reason,
                "winner_iterations": [h.get("iteration") for h in real_evals if h.get("status") == "PROCEED"],
                "promoted_case_ids": promoted_case_ids,
            }
            _write_json(out_dir / "oed_artifact.json", artifact)
            _write_checkpoint(
                "open_ended_discovery_done",
                {**artifact, "bridge_signature": "cfd-open-discovery:bridge:v1"},
            )
            _update_study_state(mode="open_discovery", current_stage="open_ended_discovery")

        # The verdict, on disk. It was previously computed here and returned to
        # the manager and nowhere else, so nothing outside this call could tell
        # a study that had finished from one that had merely stopped. On
        # ph_gemini38_20260902_2349 the manager read search_complete=false,
        # budget 95 of 3000, is_saturated=false -- and wrote a closing summary
        # anyway, leaving the session idle at 3% of budget with its best result
        # at -1.71% against a -30% target. From outside, that looked exactly
        # like a completed study. Persisting it lets the CLI tell the two
        # apart; see _search_incomplete in cli/repl.py.
        _write_json(disc_dir / "search_status.json", {
            "search_complete": search_complete,
            "budget_used": budget_used,
            "budget_total": total_budget,
            "is_saturated": saturated,
            "proceed_count": proceed_count,
            "has_winner": has_winner,
            "budget_exhausted": budget_exhausted,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

        validation_study = bool(_validation_scoring()) if _study_mode_value() == "surrogate" else False
        return {
            "budget_used": budget_used,
            "budget_total": total_budget,
            "proceed_count": proceed_count,
            "has_winner": has_winner,
            "budget_exhausted": budget_exhausted,
            "is_saturated": saturated,
            "search_complete": search_complete,
            **({"scored_on": "validation split of the training data",
                "final_test_next": (
                    "Every score above is on the validation split. The search is over: call "
                    "oed_final_test now. It re-trains the best candidate and scores it on the "
                    "test set once; that is the study's result."
                    if search_complete else
                    "Every score above is on the validation split. When the search is over, call "
                    "oed_final_test once to score the best candidate on the test set.")}
               if validation_study else {}),
            "archive_summary": _render_archive_summary(archive, disc_dir),
            "missing_candidate_records": missing,
            **({"missing_next_step": (
                "The candidate folders above have no score on disk yet. For each one, "
                "oed_candidate_status(candidate_dir) says where it stands; a build that "
                "finished is scored by giving the oed-candidate-runner a task to score that "
                "existing candidate_dir."
            )} if missing else {}),
            # Finished candidates found on disk that were not passed in. Named
            # explicitly so a recovered result is visible rather than silently
            # appearing in the archive summary.
            "recovered_unrecorded_candidates": swept,
            # Held back because a repair is still in flight -- call again once
            # the repair has run, and they will be recorded with their real
            # score instead of frozen as FAILED.
            "deferred_pending_repair": deferred,
            # Already in history as null-scored, now corrected in place from a
            # repair that succeeded after they were first recorded.
            "repaired_since_recorded": repaired,
            # Not recorded because their score is bit-identical to a candidate
            # already in history -- the same solve resubmitted under a second
            # variant name. Reported rather than dropped silently, so a real
            # collision would be visible instead of looking like a lost result.
            "duplicate_solves_skipped": duplicates,
            "history_path": str(history_path),
            "case_ids_to_interpret": promoted_case_ids,
        }


    # -----------------------------------------------------------------
    # FoamAgent, exposed as individual modules — no scripts/foam_run.py,
    # no Foam-Agent services.* import required for the core loop.
    # Each function below is one stage from cfd-skills/cfd-foamagent/SKILL.md,
    # ported into src/cfd_langgraph/foam_native/ (see that package's
    # module-level docstrings for exactly which prompt each one runs
    # verbatim). Exposed individually so the manager or case-runner can call
    # a single stage on its own — inspect a parsed requirement, regenerate
    # just one file, re-run just the reviewer — rather than only the
    # composed run_case_native below.
    # -----------------------------------------------------------------

    def foam_parse_requirement(requirement_text: str) -> dict:
        """FoamAgent Stage 1: natural-language requirement -> {case_name,
        case_domain, case_category, case_solver}."""
        return foam_native.parser.parse_requirement(foam_llm(), requirement_text)

    def foam_retrieve_references(requirement_text: str, case_solver: str, case_domain: str = "", case_category: str = "") -> dict:
        """FoamAgent Stage 2: RAG retrieval over OpenFOAM tutorials (with the
        documented $WM_PROJECT_DIR/tutorials/ fallback if FAISS isn't built)."""
        return foam_native.rag.retrieve_references(requirement_text, case_solver, case_domain, case_category)

    def foam_decompose_subtasks(requirement_text: str, dir_structure: str = "") -> dict:
        """FoamAgent Stage 3: requirement -> list of {file_name, folder_name} subtasks."""
        return {"subtasks": foam_native.decomposer.decompose_subtasks(foam_llm(), requirement_text, dir_structure)}

    def foam_write_case_file(
        case_id: str, file_name: str, folder_name: str, requirement_text: str,
        tutorial_reference: str = "", case_solver: str = "",
    ) -> dict:
        """FoamAgent Stage 5: write one case file from scratch, into
        <out_dir>/cases/<case_id>/<folder_name>/<file_name>. ``case_solver`` is
        the solver (or, on openfoam.org 11+, solver module) foam_parse_requirement
        chose."""
        if not case_solver:
            from cfd_langgraph.openfoam_version import get_profile, solver_choices

            case_solver = (solver_choices(get_profile()) or ["simpleFoam"])[0]
        target_path, path_error = _safe_case_path(case_id, folder_name, file_name)
        if path_error:
            return {"error": path_error}
        content = foam_native.writer.write_file_initial(
            foam_llm(), file_name=file_name, folder_name=folder_name, user_requirement=requirement_text,
            tutorial_reference=tutorial_reference, written_files_ctx="", case_solver=case_solver,
        )
        not_written = _write_case_input(target_path, content)
        if not_written:
            return {"error": not_written}
        return {"path": str(target_path), "bytes_written": len(content)}

    def foam_generate_allrun(
        case_id: str, case_solver: str, dir_structure: str = "", allrun_reference: str = "", mesh_type: str = "standard_mesh",
    ) -> dict:
        """FoamAgent Stage 6: generate and write the case's Allrun script."""
        case_dir, path_error = _safe_case_path(case_id)
        if path_error:
            return {"error": path_error}
        # Built as run_foam_case's Stage 6 builds it: for the solver the case's
        # own controlDict names, with its solver's wrapper and its declared
        # ranks. Built bare, this tool left out every one of those.
        solver = foam_native.loop._read_solver_from_control_dict(case_dir) or case_solver
        command_text = foam_native.allrun.generate_allrun_commands(
            foam_llm(), dir_structure=dir_structure, case_info={"case_solver": solver},
            allrun_reference=allrun_reference, mesh_type=mesh_type,
        )
        allrun_path = case_dir / "Allrun"
        not_written = _write_case_input(allrun_path, foam_native.allrun.build_allrun_script(
            command_text, case_solver=solver, case_dir=case_dir,
            needs_blockmesh=(case_dir / "system" / "blockMeshDict").is_file()
            and not (case_dir / "constant" / "polyMesh" / "points").exists(),
        ), mode=0o755)
        if not_written:
            return {"error": not_written}
        return {"path": str(allrun_path), "case_solver": solver}

    def foam_review_errors(case_id: str, requirement_text: str) -> dict:
        """FoamAgent Stage 8a: read this case's logs and produce a reviewer
        analysis (diagnosis + proposed fixes, no files touched)."""
        case_dir, path_error = _safe_case_path(case_id)
        if path_error:
            return {"error": path_error}
        analysis = foam_native.review.review_errors(
            foam_llm(), tutorial_reference="", foamfiles_xml="",
            error_logs=foam_native.loop.collect_error_logs(case_dir), user_requirement=requirement_text,
        )
        return {"analysis": analysis}

    def run_case_native(
        case_id: str, requirement_text: str = "", physics_group: str = "default",
        mesh_type: str = "standard_mesh", max_loop: int = 10, clarification: str = "",
        given_files: Optional[Dict[str, str]] = None, rerun_reason: str = "",
        time_limit_hours: float = 6.0, post_only: bool = False, start_from: str = "",
    ) -> dict:
        """Run one OpenFOAM case entirely through this workflow's own
        FoamAgent port (parse -> RAG -> decompose -> write -> Allrun -> run
        -> review/rewrite loop -> run_result.json) — the preferred path; does
        not need Foam-Agent's Python package vendored, only OpenFOAM itself
        (and optionally its prebuilt FAISS tutorial index, for better RAG).

        ``physics_group`` should be the same string for every case sharing a
        mesh/physics shape — the first call per group calibrates concurrency
        for the whole group (see scheduling/CaseCoordinator).

        If this case's approved requirement failed the requirement checker,
        the result lists the checker's issues under
        ``requirement_checker_issues``. ``clarification`` is then accepted:
        case-specific facts the requirement leaves wrong or ambiguous (for
        example which one of several listed parameter values this case uses).
        It is added after the requirement, which itself stays verbatim.

        ``case_id`` selects the approved requirement from requirements.json;
        that text is what runs. ``requirement_text`` is not needed.

        Every file of the case is written here from the requirement: the
        OpenFOAM dictionaries and, for a solver run by a script (DAFoam's
        runScript.py), that script, run from the case folder on as many ranks
        as system/decomposeParDict's numberOfSubdomains. A file written into
        the case by hand is replaced, and a folder made inside it is never run:
        what a case must compute (gradients, an inversion, a sweep) belongs in
        its requirement.

        ``given_files`` copies files into the case exactly as they are, case
        path -> source file, for example {"constant/waveDict": "<the study's
        reference waveDict>"}: a file the study supplies whose values cannot be
        derived, such as tabulated coefficients. They are copied after the case
        is seeded and are never rewritten by the writer or the reviewer. A
        case keeps the files given to it: a later run of it called without
        given_files, or with {}, gets them again; new given_files are added to
        them, and a case path given an empty value ("") is taken away.

        A case whose last run succeeded is not run again unless the
        interpreter asked for it (RERUN or REVISE) or ``rerun_reason`` says
        why: running it again first deletes the results it has. rerun_reason
        only unlocks the rerun; it is not given to the case, which runs again
        through its whole approved requirement (its solve included).

        ``post_only=True`` runs only the case's Allrun.post (the post-processing
        a case on a solver's own Allrun runs after its solve) on the case's
        finished solve, as the case folder now is: the solve is not repeated.
        For a case whose run succeeded and whose post-processing failed, after
        its scripts are fixed. A failed Allrun.post is reviewed, only its
        scripts are fixed, and it runs again, up to two times, as after a full
        run. The outcome goes into run_result.json under
        post_processing; call interpret_case next. For a case with no
        Allrun.post, redo post-processing with a script in the study folder
        run by run_python.

        Each run starts from a fresh case folder; the previous one is kept in
        previous_attempts/ (<case_id>_last_success for the last successful
        run, <case_id> for the last failed one, <case_id>.1, .2, ... for
        failed ones before it). A case file you changed after the case's last run
        (a script or dictionary you fixed) is carried into the new run as you
        left it, and the result lists it under ``kept_your_edits``.

        ``start_from`` names an earlier attempt of this case in
        previous_attempts/ (for example "case_003.2"): the new run starts with
        that attempt's scripts (its top-level .py files, Allrun.post and the
        scripts in its subfolders) instead of the last run's, which are then
        not carried. To go back to scripts that worked when later attempts
        broke them.

        ``time_limit_hours`` (default 6, at most 72) is the case's whole time,
        all its runs together. A run that uses it up is stopped there and the
        result says so (``stopped_by_time_limit``); give a case that is
        expected to run long, such as a large optimisation, more.
        """
        if not (out_dir / "hypotheses_approved.json").exists():
            return {"error": "Blocked: hypotheses_approved.json is missing — hypotheses have not been approved yet."}

        case_id = _safe_variant_slug(case_id, "case")
        physics_group = _safe_variant_slug(physics_group, "default")
        # In a study exposed to solver code nobody reviewed, the sandboxed
        # launches a crash left unfinished are finished first: a record a
        # sandboxed script forged before the crash is gone before it is read.
        if case_sandbox.needed(out_dir / "cases" / case_id):
            left = case_sandbox.recover()
            if left:
                return {"case_id": case_id, "error": (
                    "Not run: folders an earlier sandboxed run wrote could not be made safe: "
                    + "; ".join(left)[:1500])}
        start_from = str(start_from or "").strip()
        if start_from:
            attempts_root = out_dir / "previous_attempts"
            names = sorted(d.name for d in attempts_root.iterdir()
                           if d.is_dir() and (d.name == case_id or d.name.startswith((case_id + ".", case_id + "_")))
                           ) if attempts_root.is_dir() else []
            if start_from not in names and not (start_from == case_id and (out_dir / "cases" / case_id).is_dir()):
                return {"case_id": case_id, "error": f"start_from: {start_from!r} is not an earlier attempt of "
                        f"{case_id}; its attempts in previous_attempts/ are: {', '.join(names) or 'none'}."}
        # Post-processing alone, on the finished solve: rerun whole, a DSMC
        # case whose Allrun.post had failed on a guessed reader marker would
        # have solved again for 2.5 h (shelf_demo_hystrath_20261022_1030, case_004).
        if post_only:
            post_case = out_dir / "cases" / case_id
            post_record = _read_json(post_case / "run_result.json") or {}
            if not _run_succeeded(post_record):
                return {"case_id": case_id, "error": "post_only runs Allrun.post on a finished solve: this "
                        "case's last run did not succeed, so run it whole (without post_only)."}
            if not (post_case / "Allrun.post").is_file():
                return {"case_id": case_id, "error": "post_only: this case has no Allrun.post. Redo its "
                        "post-processing with a script in the study folder run by run_python."}
            post = foam_native.loop.run_post_with_repairs(
                foam_llm(), post_case, _canonical_requirement(case_id)[0],
                case_env(settings.openfoam_path, post_case), 3600)
            post_record["post_processing"] = {**post, "post_only": True}
            # The record keeps the time the run ended: what was changed after
            # that is carried into the next run (_edited_since_run), and an
            # Allrun.post fixed before a post-only call was left out of the
            # rerun that followed (shelf_demo_hystrath_20261022_1030, case_005).
            ended = (post_case / "run_result.json").stat()
            _write_json(post_case / "run_result.json", post_record)
            os.utime(post_case / "run_result.json", ns=(ended.st_atime_ns, ended.st_mtime_ns))
            return {"case_id": case_id, "status": post_record.get("status"), "post_processing": post,
                    "note": "Only Allrun.post ran, on the finished solve; the solve was not repeated. "
                            "Call interpret_case next."}
        # Every case here starts from the mesh gate's selected mesh, which the
        # case loop applies only as a standard mesh: any other value failed
        # the case at once with "Selected mesh cannot be applied" (a DAFoam
        # manager passed 'prescribed_mesh_gate', shelf_demo_dafoam_20261019_1057).
        mesh_note = ""
        if mesh_type != "standard_mesh":
            mesh_note = (f"mesh_type {mesh_type!r} was ignored: every case runs on the mesh gate's "
                         "selected mesh, as mesh_type 'standard_mesh'.")
            mesh_type = "standard_mesh"
        canonical_requirement, requirement_error = _canonical_requirement(case_id, requirement_text)
        if requirement_error:
            return {"error": requirement_error, "case_id": case_id}
        flagged, checker_issues = _requirement_issues(case_id)
        clarification = str(clarification or "").strip()
        writer_requirement = canonical_requirement
        # A case whose last run found its requirement could not be met
        # (foam_native.loop's requirement_unmeetable) may be clarified too: a
        # passed requirement asking for a value no file held left the study no
        # way to resolve it short of rewriting it (nn_airfoil_s814_20261026_1537).
        unmeetable = str((_read_json(out_dir / "cases" / case_id / "run_result.json") or {})
                         .get("requirement_unmeetable") or "")
        if clarification:
            if not flagged and not unmeetable:
                return {
                    "error": "clarification is only accepted for a requirement the requirement "
                             "checker flagged, or one the case's last run could not meet; this one "
                             "passed, so run it as written.",
                    "case_id": case_id,
                }
            writer_requirement = (
                f"{canonical_requirement}\n\nClarification for this case ({case_id}), added "
                f"because the requirement checker flagged the requirement above, or the case's "
                f"last run could not meet it. Where they "
                f"differ, this wins:\n{clarification}"
            )
        mesh_spec = _read_json(out_dir / "mesh_gate" / physics_group / "selected_mesh_spec.json") or {}
        selected_level = Path(str(mesh_spec.get("selected_level", "")))
        if not mesh_spec.get("converged") or not selected_level.is_dir():
            # The groups that can run, and the one this case ran in: a DAFoam
            # manager rerunning case_008 named a group no gate had
            # ("dafoam-convergent-channel-twin-field-inversion") and was told
            # only that it was blocked (shelf_demo_dafoam_20261019_1057).
            gated = sorted(p.parent.name for p in (out_dir / "mesh_gate").glob("*/selected_mesh_spec.json")
                           if (_read_json(p) or {}).get("converged"))
            last_group = str((_read_json(out_dir / "cases" / case_id / "run_result.json") or {})
                             .get("physics_group") or "")
            return {
                "error": (
                    f"Blocked: physics group {physics_group!r} has no converged mesh-gate selection, "
                    "so no case of it can run. Only the manager can run run_mesh_gate; a case-runner "
                    "cannot, and no argument of this tool gets around it. If you are a case-runner, "
                    "stop now and report this back as your final message."
                    + (f" Groups with a converged gate: {', '.join(gated)}." if gated else "")
                    + (f" {case_id} last ran in {last_group!r}." if last_group and last_group != physics_group
                       else "")
                ),
                "physics_group": physics_group,
                "mesh_spec": str(out_dir / "mesh_gate" / physics_group / "selected_mesh_spec.json"),
            }
        case_dir = out_dir / "cases" / case_id
        # A run starts by clearing the case's old outputs. On
        # shelf_demo_olaflow_20261011_1242 the manager ran two finished cases
        # again, one the interpreter had passed, and their 45 s results were
        # gone a third of the way into the repeat runs.
        previous = _read_json(case_dir / "run_result.json") or {}
        verdict = str((_read_json(case_dir / "decision.json") or {}).get("status", "") or "").upper()
        requirement_sha = hashlib.sha256(canonical_requirement.encode("utf-8")).hexdigest()
        # A success under a requirement since rewritten is not this case's
        # result: six DAFoam cases that had succeeded against a truth field the
        # requirements later replaced were refused a rerun as "already ran
        # successfully" (shelf_demo_dafoam_20261019_1057, 2026-10-20).
        stale = isinstance(previous, dict) and _requirement_changed_since(previous, case_dir, requirement_sha)
        stale_success = stale and _run_succeeded(previous)
        if (isinstance(previous, dict) and _run_succeeded(previous)
                and verdict not in {"RERUN", "REVISE"} and not stale
                and not str(rerun_reason or "").strip() and not clarification):
            return {
                "error": (
                    f"Not run: {case_id} already ran successfully"
                    + (f" and the interpreter's decision is {verdict}" if verdict
                       else " and has not been interpreted yet (run interpret_case on it)")
                    + ". Running it again first deletes the results it has. If it really "
                    "must run again, call this tool again with rerun_reason='<why>'."
                ),
                "case_id": case_id,
                "previous_run": str(case_dir / "run_result.json"),
            }
        # Given files are checked before the case folder is moved aside: checked
        # after, a call refused for a mistyped given file had already moved the
        # case's scripts into previous_attempts/, and the next call started
        # without them (nn_airfoil_s814_20261026_1537, case_003).
        for rel, src in (given_files or {}).items():
            try:
                foam_native.loop._safe_case_relative_path("", str(rel))
            except ValueError as exc:
                return {"error": f"given_files: {exc}", "case_id": case_id}
            if src not in (None, "") and not Path(str(src)).is_file():
                return {"error": f"given_files: {src} is not a file.", "case_id": case_id}
        # start_from's scripts are read now, before the move below renumbers the
        # attempts: previous_attempts/<case_id> is renamed <case_id>.<n> by it.
        start_files: Dict[str, Path] = {}
        if start_from:
            base = out_dir / "previous_attempts" / start_from
            if start_from == case_id and not base.is_dir():
                base = case_dir
            snapshot = Path(tempfile.mkdtemp(prefix=f"start_from_{case_id}_"))
            for rel in sorted({p.name for p in base.glob("*.py") if p.is_file()}
                              | {r for r in _case_scripts(base) if not r.startswith("previous_attempts/")}
                              | ({"Allrun.post"} if (base / "Allrun.post").is_file() else set())
                              | set(_script_configs(base))):
                (snapshot / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(base / rel, snapshot / rel)
                start_files[rel] = snapshot / rel
        # Each run starts from a clean case folder; the last one is kept
        # outside cases/ rather than deleted. Reused, a DAFoam case carried the
        # scripts and dictionaries of its failed attempts (beta_preflight.py,
        # setExprFieldsDict) into the next, and the setup check spent its
        # rounds on them (shelf_demo_dafoam_20261015_1318, case_003).
        # A successful run is kept apart from the others: rerun with a reason
        # after a restart, five DAFoam cases that had succeeded each became
        # the only "previous attempt", which the next rerun would delete
        # (shelf_demo_dafoam_20261019_1057).
        # Files changed in the case after its last run ended (the manager's own
        # fixes, made with the file tools) are carried into the new run as they
        # are: started from a clean folder, case_007's script lost the four
        # repairs the manager had just made to it (shelf_demo_dafoam_20261019_1057).
        edited = _edited_since_run(case_dir)
        # After a failed run its scripts are all carried, not only those changed
        # after it ended: the scripts its own fixes built during the run went
        # with it, and a DAFoam training case lost the controller, helpers and
        # launcher of its parallel run, keeping one worker the manager had
        # touched (nn_airfoil_s814_20261026_1537, case_003).
        if (case_dir / "run_result.json").is_file() and not _run_succeeded(
                _read_json(case_dir / "run_result.json") or {}):
            edited = sorted(set(edited) | {p.name for p in case_dir.glob("*.py") if p.is_file()}
                            | {r for r in _case_scripts(case_dir) if not r.startswith("previous_attempts/")}
                            | ({"Allrun.post"} if (case_dir / "Allrun.post").is_file() else set())
                            | set(_script_configs(case_dir)))
        carried: Dict[str, Path] = {}
        kept = out_dir / "previous_attempts" / case_id
        if (case_dir.is_dir() and kept.is_dir()
                and all(p.name == ".foamagent_state.json" for p in case_dir.iterdir())):
            # A run stopped before it wrote anything (by a restart) leaves only
            # its state file. Moved aside, it took the place of the attempt
            # before it, and the manager's fixes in that one were lost; the
            # earlier attempt is kept and its fixes are carried instead.
            shutil.rmtree(case_dir, ignore_errors=True)
            carried = {rel: kept / rel for rel in _edited_since_run(kept)}
        if case_dir.is_dir() and any(case_dir.iterdir()):
            succeeded = _run_succeeded(_read_json(case_dir / "run_result.json") or {})
            previous = out_dir / "previous_attempts" / (f"{case_id}_last_success" if succeeded else case_id)
            if not succeeded and previous.is_dir():
                # The failed attempt before it is kept, numbered: deleted, a
                # DAFoam inversion whose optimiser had converged (only its
                # script's parser failed) would have gone with the next rerun
                # (shelf_demo_dafoam_20261019_1057, case_009).
                n = 1
                while previous.with_name(f"{case_id}.{n}").exists():
                    n += 1
                previous.rename(previous.with_name(f"{case_id}.{n}"))
                # Recorded, so a path into an attempt still leads to it after
                # it is renumbered (file_ledger.current_path).
                file_ledger.moved(out_dir, previous, previous.with_name(f"{case_id}.{n}"),
                                  f"manager: run_case_native({case_id})")
            shutil.rmtree(previous, ignore_errors=True)
            previous.parent.mkdir(parents=True, exist_ok=True)
            case_dir.rename(previous)
            file_ledger.moved(out_dir, case_dir, previous, f"manager: run_case_native({case_id})")
            carried = {rel: previous / rel for rel in edited}
        if start_from:
            # The manager went back to scripts that had worked, and said so in
            # the requirement; the run still carried the 337 KB script of the
            # attempt it had stopped, and went on from that
            # (nn_airfoil_s814_20261026_1537, case_003).
            carried = dict(start_files)
        # A file still as the seed has it was not changed by anyone: carried,
        # it would keep the writer from writing it for the requirement.
        carried = {rel: src for rel, src in carried.items()
                   if not ((selected_level / rel).is_file() and Path(src).is_file()
                           and (selected_level / rel).read_bytes() == Path(src).read_bytes())}
        # A dictionary the study supplies (a stream-function waveDict with its
        # Fenton coefficients) cannot be written from prose: asked to, the
        # writer set uMean 0 and invented coefficient keys, and every run
        # stopped at "Check uMean value" (shelf_demo_olaflow_20261011_1242).
        # The files a case was given stay with it. Relaunched after a restart
        # without them, an NN gradient-check case lost the network's weight and
        # options files it had been given, and kept only the run script that
        # reads them (nn_airfoil_s814_20261026_1537, case_001).
        given_record = out_dir / "given_files.json"
        given_by_case = _read_json(given_record)
        given_by_case = given_by_case if isinstance(given_by_case, dict) else {}
        # An empty map keeps them too: passed {} on a rerun, meaning nothing
        # more, the same NN case lost its 13 network files and started without
        # the weights it is defined by (nn_airfoil_s814_20261026_1537, case_001).
        if not given_files and isinstance(given_by_case.get(case_id), dict):
            given_files = dict(given_by_case[case_id])
            if given_files:
                print(f"[run_case_native] {case_id}: given the {len(given_files)} file(s) it was "
                      "given before", flush=True)
        elif given_files:
            # Added to the files given before, not put in their place; a path
            # given an empty value is dropped. Replaced, a call that gave a
            # training case one config file took away the 15 network files it
            # had been given, and the run stopped on the missing regression
            # options (nn_airfoil_s814_20261026_1537, case_003).
            merged = dict(given_by_case.get(case_id) or {}) if isinstance(given_by_case.get(case_id), dict) else {}
            for k, v in given_files.items():
                if v in (None, ""):
                    merged.pop(str(k), None)
                else:
                    merged[str(k)] = str(v)
            given_files = merged
            given_by_case[case_id] = merged
            given_record.write_text(json.dumps(given_by_case, indent=1))
        # A file the study's notes or this case's requirement name, given to
        # another case of the study, is given to this one too: the requirement
        # writer is told that a file the notes name is given to the case, but
        # only the manager's call gave it, and the training case of
        # nn_cbfs_les_v2_20261107_2238 (case_003) ran without the initial weights
        # and checksum list cases 002 and 004 had been given; its script stopped.
        notes_path = out_dir / "requirements_study_notes.txt"
        named = _named_file_tokens(
            (notes_path.read_text(errors="ignore") if notes_path.is_file() else "")
            + "\n" + canonical_requirement)
        from_siblings: Dict[str, str] = {}
        for other, files in given_by_case.items():
            if other == case_id or not isinstance(files, dict):
                continue
            for rel, src in files.items():
                if (Path(str(rel)).parts[:1] != ("previous_attempts",)
                        and str(rel) not in (given_files or {})
                        and (str(rel) in named or Path(str(rel)).name in named)):
                    from_siblings.setdefault(str(rel), str(src))
        if from_siblings:
            given_files = {**(given_files or {}), **from_siblings}
            given_by_case[case_id] = dict(given_files)
            given_record.write_text(json.dumps(given_by_case, indent=1))
            print(f"[run_case_native] {case_id}: given {len(from_siblings)} file(s) the study's notes "
                  f"or its requirement name, as other cases were: {', '.join(sorted(from_siblings))}",
                  flush=True)
        given: Dict[str, Path] = {}
        for rel, src in (given_files or {}).items():
            try:
                rel_path = foam_native.loop._safe_case_relative_path("", str(rel))
            except ValueError as exc:
                return {"error": f"given_files: {exc}", "case_id": case_id}
            source = Path(str(src))
            if not source.is_file():
                # A file of an attempt renumbered since its path was taken is
                # found where the study's ledger says it went: the manager's
                # paths into previous_attempts/case_003 went stale each time a
                # rerun renumbered it (nn_airfoil_s814_20261026_1537).
                moved_to = file_ledger.current_path(out_dir, source)
                if moved_to is None or not moved_to.is_file():
                    return {"error": f"given_files: {src} is not a file.", "case_id": case_id}
                print(f"[run_case_native] {case_id}: given file {src} is now at {moved_to}", flush=True)
                source = moved_to
            given[str(rel_path)] = source
        # A file goes with the files the study's ledger records as being about
        # it, beside it in the case as they are beside it in the study: given
        # only a network's card.json, an S809 case that was to require the
        # network's completed checks had no record of them and refused ten runs
        # running (nn_airfoil_s814_20261026_1537, case_006).
        for rel, src in list(given.items()):
            for extra in file_ledger.about(out_dir, src):
                try:
                    beside = str(Path(rel).parent / extra.relative_to(src.parent))
                except ValueError:
                    beside = str(Path(rel).parent / extra.name)
                if beside not in given:
                    given[beside] = extra
        # The starter's reference data goes into every case. Not given, a case
        # asked to compare with "the Delft measurements" could not see the
        # starter's data/ folder, and its writer typed a smooth made-up lift
        # curve into data/S809_Delft_lift.csv and scored the run against it
        # (nn_airfoil_s809_20261025_1712, case_005).
        su_record = _read_json(out_dir / "starter_understanding.json") or {}
        starter_root = Path(str(su_record.get("starter_dir") or "")).resolve()
        reference_given = []
        ref_names = (su_record.get("reference_data") or {}).get("files") if isinstance(
            su_record.get("reference_data"), dict) else None
        ref_names = list(ref_names) if isinstance(ref_names, list) else []
        # The starter's own documentation too: requirements follow it (see
        # _starter_docs), and a training script that read the README for its
        # run settings stopped at once because no case held one
        # (nn_airfoil_s814_20261026_1537, case_003).
        if str(su_record.get("starter_dir") or "").strip() and starter_root.is_dir():
            ref_names += [p.name for p in sorted(starter_root.iterdir()) if p.is_file()
                          and p.suffix.lower() in {".md", ".txt", ""} and p.stem.upper() in {"README", "TASK"}]
            ref_names += [str(rel) for rel, kind in (su_record.get("file_classifications") or {}).items()
                          if kind == "formula_spec"]
        if str(su_record.get("starter_dir") or "").strip() and starter_root.is_dir():
            for name in dict.fromkeys(ref_names):
                src = (starter_root / str(name)).resolve()
                if (not src.is_file() or starter_root not in src.parents
                        or src.stat().st_size > 20 * 1024 * 1024):
                    continue
                try:
                    rel_path = foam_native.loop._safe_case_relative_path(
                        "reference_data", str(src.relative_to(starter_root)))
                except ValueError:
                    continue
                if str(rel_path) not in given and src not in {p.resolve() for p in given.values()}:
                    given[str(rel_path)] = src
                    reference_given.append(str(rel_path))
        if reference_given:
            writer_requirement += (
                "\n\nThe study's reference data, from its starter, is in this case at: "
                + ", ".join(reference_given) + ". Measured or reference values are read from these "
                "files; never write measured or reference values of your own into a file. If a "
                "comparison needs data that is not among them, say so instead.")
        # What this case's earlier attempts produced. Each run starts from a
        # clean folder and the attempt before it is moved to previous_attempts/,
        # carrying only its edited scripts: a training rerun told to continue
        # from its best checkpoint (best_feasible_weights.json) searched its own
        # folder, found none of its earlier results, and stopped on missing
        # file after missing file (nn_airfoil_s814_20261026_1537, case_003).
        earlier_records = _previous_attempt_records(out_dir, case_id)
        earlier_given = []
        for rel, src in earlier_records.items():
            if rel not in given:
                given[rel] = src
                earlier_given.append(rel)
        if earlier_given:
            attempts = sorted({Path(r).parts[1] for r in earlier_given})
            writer_requirement += (
                "\n\nThis case has run before. The records of its earlier attempts (results, "
                "checkpoints, histories and other small output files, as each attempt left them) "
                "are in this case under previous_attempts/<attempt>/ for: " + ", ".join(attempts)
                + ". Anything the requirement says to continue from or reuse from an earlier run is "
                "read from there; do not look for it elsewhere or expect it at the case's top level.")
        # Where each given file is in the case, beside where it came from: a
        # requirement named the files by their study paths (nn_export/model.pt)
        # while the manager gave them at constant/network/, and the writer,
        # told nothing joining the two, looked for nn_export/ in the case and
        # stopped on a missing model (nn_in_solver_demo_20261022_1129, case_006).
        # Not the earlier attempts' records, which the sentence above places:
        # listed one by one, 413 of them made the requirement 100 KB longer and
        # had every record shown whole in each prompt
        # (nn_airfoil_s814_20261026_1537, case_003).
        listed_given = {rel: src for rel, src in given.items() if rel not in earlier_given}
        if listed_given:
            def _shown(src: Path) -> str:
                try:
                    return str(src.resolve().relative_to(out_dir.resolve()))
                except ValueError:
                    return str(src)
            writer_requirement += (
                "\n\nFiles given to this case as they are (copied in before it is written, never "
                "rewritten): " + "; ".join(f"{rel} in the case is the given copy of {_shown(src)}"
                                          for rel, src in sorted(listed_given.items()))
                + ". Where this requirement names one of these files, by that source path or by its "
                "name, it means the copy at the path given here, and the case uses it from there.")
            # How to build against a given network header here: told nothing, a
            # writer's Make/options used $(TORCH_ROOT), which nothing sets, left
            # out -std=c++17, and the helper failed to build with an empty log
            # (nn_in_solver_demo_20261022_1129, case_006).
            from cfd_langgraph.nn_coupling import openfoam as nn_openfoam
            for rel in sorted(given):
                if Path(rel).name != nn_openfoam.HELPER:
                    continue
                try:
                    compile_flags = nn_openfoam.compile_flags(case_dir / Path(rel).parent)
                    link_flags = nn_openfoam.link_flags()
                except Exception as exc:  # noqa: BLE001 - a missing torch is reported, not fatal
                    writer_requirement += (f"\n\nCode that includes {rel} cannot be built here: "
                                           f"PyTorch's C++ library was not found ({exc}).")
                    continue
                writer_requirement += (
                    f"\n\nBuilding code that includes {rel} on this machine (no variable such as "
                    f"TORCH_ROOT is set; use these exact flags): compile flags `{compile_flags}`; "
                    f"link flags `{link_flags}`. In wmake's Make/options the compile flags go in "
                    "EXE_INC, for a library too (wmake reads no LIB_INC), and the link flags in "
                    "EXE_LIBS for a program or LIB_LIBS for a library; in a "
                    "coded object they go in codeOptions and codeLibs. Beside them, code that includes "
                    "fvCFD.H needs -I$(LIB_SRC)/finiteVolume/lnInclude and -I$(LIB_SRC)/meshTools/lnInclude "
                    "with -lfiniteVolume -lmeshTools, like any OpenFOAM application. The header's own "
                    "comments give its interface.")
                # The installed OpenFOAM's own word on adding a source term: the
                # case's writer and review cannot read its headers, and an NN
                # case's compiled fvModel guessed addSup's arguments wrong round
                # after round (nn_in_solver_demo_20261022_1129, case_006).
                foam_src = Path(settings.openfoam_path or os.environ.get("WM_PROJECT_DIR", "")) / "src"
                coded = foam_src / "fvModels" / "general" / "codedFvModel" / "codedFvModel.H"
                macros = foam_src / "finiteVolume" / "cfdTools" / "general" / "fvModels" / "fvModelM.H"
                if coded.is_file():
                    text = coded.read_text(errors="ignore")
                    usage = text[text.find("Usage"):text.find("SourceFiles")] if "Usage" in text else ""
                    if usage.strip():
                        writer_requirement += (
                            "\n\nTo add the network's output to a transport equation, this OpenFOAM's coded "
                            "fvModel (constant/fvModels) needs no separate library; its codeOptions and "
                            "codeLibs take the flags above and its codeInclude the header. The installed "
                            f"{coded.name} documents it as:\n{usage.strip()}")
                if macros.is_file():
                    lines = macros.read_text(errors="ignore").splitlines()
                    start = next((i for i, ln in enumerate(lines) if "define DEFINE_FV_MODEL_ADD_SUP" in ln), None)
                    if start is not None:
                        writer_requirement += (
                            "\n\nA compiled fvModel of this OpenFOAM declares its source function as "
                            "(from fvModelM.H):\n" + "\n".join(lines[start:start + 6])
                            + "\nand must also define movePoints, topoChange, mapMesh and distribute.")
        # The starter's function objects only for a case on the same OpenFOAM:
        # a starter holding a DAFoam (v2506) case and an OpenFOAM 10 case would
        # otherwise give the DAFoam cases the OpenFOAM 10 case's function
        # objects (nn_in_solver_demo_20261022_1129).
        from cfd_langgraph.solver_shelf import own_runtime

        functions_seed = _starter_base_case_dir()
        if functions_seed is not None and (own_runtime(Path(functions_seed)).get("solver")
                                           != own_runtime(Path(selected_level)).get("solver")):
            functions_seed = None
        result = coordinator.run_case(
            physics_group,
            lambda: foam_native.run_foam_case(
                foam_llm(), case_dir, writer_requirement, mesh_type=mesh_type, max_loop=max_loop,
                given_files=given, carried_files=carried,
                max_time_limit_s=int(min(max(float(time_limit_hours or 6.0), 0.25), 72.0) * 3600),
                openfoam_path=settings.openfoam_path,
                mesh_seed_case_dir=selected_level,
                functions_seed_case_dir=functions_seed,
                # The gate's selected level is itself a converged, validated
                # case carrying the locked mesh, so it — not prose — is the
                # starting point for every experiment case. mesh_seed_case_dir
                # stays: it re-stamps blockMeshDict after the write stage and
                # keeps the reviewer from editing it.
                base_case_seed_dir=selected_level,
                start_case_dir=(Path(str(mesh_spec["start_case"]))
                                if mesh_spec.get("start_case") and Path(str(mesh_spec["start_case"])).is_dir()
                                else None),
            ),
        )
        result["physics_group"] = physics_group
        result["concurrency_at_group"] = coordinator.concurrency_for(physics_group)
        result["requirement_sha256"] = requirement_sha
        recorded_run = _read_json(case_dir / "run_result.json")
        if isinstance(recorded_run, dict):
            recorded_run["requirement_sha256"] = requirement_sha
            _write_json(case_dir / "run_result.json", recorded_run)
        if stale_success:
            result["rerun_because"] = ("the case's approved requirement changed after its last successful "
                                       "run, so that run's results were for a different requirement")
        if carried:
            result["kept_your_edits"] = (
                f"{', '.join(sorted(carried))}: " + (
                    f"from previous_attempts/{start_from} (start_from), so this run started from them"
                    if start_from else "changed after the case's last run, so this run started from them "
                    "as you left them") + "; the writer did not rewrite them (the review may still change them).")
            overridden = result.get("carried_changed_by_setup_check") or []
            if overridden:
                result["kept_your_edits"] += (
                    " Before the first run the setup check changed back what in them differed from the case's "
                    "approved requirement: " + "; ".join(f"{c['file']}: {c['requirement']}" for c in overridden[:8])
                    + ". The requirement decides these; editing the files cannot change them, only a changed "
                    "requirement can.")
            # Which of them the run itself went on to change: told only that the
            # review "may" change them, a manager read its helper, grown from 417
            # to 920 lines over ten runs, as the harness corrupting a fixed file
            # (shelf_demo_dafoam_20261019_1057, case_010).
            rewritten = sorted(rel for rel, src in carried.items()
                               if (case_dir / rel).is_file() and Path(src).is_file()
                               and (case_dir / rel).read_bytes() != Path(src).read_bytes())
            if rewritten:
                result["kept_your_edits"] += (
                    f" By the end of the run the writer, setup check or review had changed {', '.join(rewritten)} "
                    "from how you left them. A file that must stay exactly as it is goes in given_files: it is "
                    "copied as it is and never rewritten.")
        # A steady case that stopped at its iteration count before converging
        # is run on, as the mesh gate does for its levels. On
        # qwen_retest_20261005/cavity_r11 two cases stopped at 1,000 iterations
        # still changing ~2% per 100 and were recorded as successes; the
        # task's scorer then failed one that passes once converged.
        if _run_succeeded(result):
            from cfd_langgraph import mesh_assessment

            note = mesh_assessment.steady_unsettled(case_dir)
            extensions = 0
            while note and extensions < 3:
                extended = coordinator.run_case(
                    physics_group,
                    lambda: foam_native.extend_run(case_dir, openfoam_path=settings.openfoam_path),
                )
                extensions += 1
                if extended.get("status") != "success":
                    break
                note = mesh_assessment.steady_unsettled(case_dir)
            if extensions:
                result["extended_to_converge"] = extensions
            if note:
                result["status"], result["success"] = "failed", False
                result["error"] = note + " It was run longer without settling."
                result["next_steps"] = (
                    "The solve does not converge: check its schemes, relaxation and iteration "
                    "count against a working case before running it again."
                )
                recorded = _read_json(case_dir / "run_result.json") or {}
                if isinstance(recorded, dict):
                    recorded.update({"status": "failed", "success": False, "error": result["error"]})
                    _write_json(case_dir / "run_result.json", recorded)
        start_applied = _read_json(case_dir / "start_applied.json")
        if isinstance(start_applied, dict):
            result["start_protocol"] = start_applied
        if flagged:
            result["requirement_checker_issues"] = checker_issues or [
                "(the checker's findings were not recorded for this study)"
            ]
            result["requirement_checker_note"] = (
                "This case's approved requirement failed the requirement checker; the "
                "issues it found are listed above. Check the case against them. If one of "
                "them made this case come out wrong, run this tool again with the same "
                "requirement_text plus clarification='<the correct case-specific values>'."
            )
        if clarification:
            result["clarification"] = clarification
        if mesh_note:
            result["mesh_type_note"] = mesh_note
        # Said, not dropped in silence: a manager put the corrected inlet value
        # in requirement_text, the approved requirement ran instead, and the
        # setup check put its earlier value back into the script
        # (nn_in_solver_demo_20261022_1129, case_003).
        if str(requirement_text or "").strip() and str(requirement_text).strip() != canonical_requirement.strip():
            result["requirement_text_not_used"] = (
                "requirement_text was not used: case_id selects the approved requirement, and that "
                "ran as written. A correction it lacks reaches the case only as a file given with "
                "given_files (copied as it is and never rewritten), as clarification for a "
                "requirement the checker flagged, or by regenerating this case's requirement "
                f"(generate_case_requirements with case_ids=['{case_id}'] and regenerate_reason).")
        # Said, as for requirement_text: an NN manager wrote "post-processing
        # only, do not rerun the optimization" as rerun_reason, and the case ran
        # its whole training again (nn_in_solver_demo_20261022_1129, case_005).
        if str(rerun_reason or "").strip():
            result["rerun_reason_note"] = (
                "rerun_reason unlocked this rerun but was not given to the case: it ran from a fresh "
                "folder through its whole approved requirement, its solve included. To redo only the "
                "post-processing of a finished case, write a script in the study folder that reads the "
                "case's files and writes the new outputs, run it with run_python, then call "
                "interpret_case again.")
        _write_json(case_dir / _CASE_SCRIPTS, _case_scripts(case_dir))
        _write_json(case_dir / "run_result.json", result)
        return result


    def run_audit_and_record() -> dict:
        """Run the stage-gate audit for this study; on pass, record it into
        the knowledge bundle (a lessons entry, plus a new validation-suite
        case future self-evolution proposals must not regress on)."""
        proc = subprocess.run(
            [sys.executable, "scripts/stage_gate_audit.py", "--out-dir", str(out_dir), "--json"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        passed = proc.returncode == 0
        record = bundle.record_study(out_dir) if passed else None
        if passed:
            _update_study_state(current_stage="finish", status="done")
        return {
            "audit_passed": passed,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
            "knowledge_bundle_entry": record,
        }

    # -----------------------------------------------------------------
    # OED candidate-runner tools — go on the oed-candidate-runner subagent,
    # never on the manager directly, so N of these run concurrently as N
    # separate `task` calls instead of serially inside one Python loop.
    # -----------------------------------------------------------------

    def oed_run_code_mod_candidate(
        topic: str, variant_name: str, hypothesis: str, plan: str = "",
        strategy: str = ""
    ) -> dict:
        """One OED candidate: a build agent implements `hypothesis` as a new
        model in the candidate's own folder -- a compiled model class run on
        the case in a solver study, a fitted model that writes prediction
        files in a fitted-model study. Requires oed_setup_search to have run.
        It builds; it does not score: call oed_run_evaluation_cases and then
        oed_score_candidate on the candidate_dir and case_dir it returns.

        Calling it again for a variant_name that already exists never starts
        that candidate over. A finished build is returned as it is, and one
        that did not finish comes back with its diagnosis. Pass an empty
        hypothesis to look an existing candidate up by name. Different
        instructions under an existing variant_name are refused: give that
        candidate a new name.

        ``plan`` is optional and carries the strategy's own steps when the
        candidate needs more than "implement this hypothesis" — which data to
        read, which fit or optimiser to run, what the fitted result becomes.
        Pass through whatever oed_propose_candidates returned for this
        candidate. The agent has a shell and the study's libraries, so a plan
        may legitimately ask it to fit before it writes any model code.

        ``strategy`` is the search strategy this candidate belongs to, passed
        through from oed_propose_candidates. It sets the wall-clock fence
        against other candidates of the SAME strategy rather than against the
        whole pool, so a solver-in-the-loop fit is not held to the pace of an
        analytic one-shot. Pass it whenever you have it.

        If the build agent does not finish cleanly this does NOT quietly hand
        back whatever is on disk. It diagnoses what stopped it and whether the
        model is actually complete, and returns that under
        ``unclean_finish_diagnosis`` for you to act on -- score it, repair it
        with oed_apply_repair, extend it with oed_extend_candidate, or drop
        it. Read the verdict before you do anything else with the result."""
        disc_dir = _oed_disc_dir()
        config = _read_json(disc_dir / "search_config.json") or {}
        topic = _effective_topic(topic)
        if str(topic or "").strip() != str(config.get("topic", "") or "").strip():
            # Same reasoning as oed_propose_candidates: byte-exact on purpose,
            # but a refusal that does not say what to match is unguessable.
            return {
                "ok": False,
                "error": (
                    "Candidate topic does not match the topic this search was locked to "
                    "at oed_setup_search. Pass the locked_topic below verbatim."
                ),
                "locked_topic": str(config.get("topic", "") or ""),
                "received_topic": str(topic or ""),
            }
        starter_case = str(config.get("candidate_start_case") or config.get("baseline_case_dir", "")).strip()
        if not starter_case or not Path(starter_case).is_dir():
            return {"ok": False, "error": "OED search has no valid locked-mesh baseline case."}
        variant_name = _safe_variant_slug(variant_name, "candidate")
        candidate_dir = disc_dir / f"cand_{variant_name}"
        output_path = candidate_dir / "agentic_result.json"
        invocation_path = candidate_dir / "candidate_invocation.json"
        on_disk = _read_json(invocation_path) or {}
        if not str(hypothesis or "").strip():
            # Naming an existing candidate without restating it looks it up.
            # Nothing else reached a candidate that had already been built: on
            # malmo_gptoss120b_bedrock_20260913b the manager, refused for an
            # empty hypothesis, passed "dummy" to get one scored and started a
            # 37-minute rebuild instead.
            if not str(on_disk.get("hypothesis") or "").strip():
                return {
                    "ok": False,
                    "error": "Candidate hypothesis is empty, and no candidate of that name exists to look up.",
                }
            hypothesis = str(on_disk.get("hypothesis") or "")
        if (not str(plan or "").strip() and on_disk
                and str(on_disk.get("hypothesis") or "") == str(hypothesis or "")):
            plan = str(on_disk.get("plan") or "")

        # A finished candidate is never built twice.
        #
        # LangGraph checkpoints the model's tool-call message before the tool
        # results exist, so an interrupt anywhere in a batch replays EVERY
        # call in that batch on resume. Measured on run closure_20260826_codex:
        # `resume` re-issued all four candidates, one of which
        # (sst_a1_limiter_025) had already compiled its library and solved its
        # case to t=30000 in 1525s. Rebuilding it would have thrown that away
        # and paid for it a second time, and the same replay is what stranded
        # sst_crossdiff_scale_065 -- the study's best model -- earlier that day.
        #
        # Keyed on the hypothesis and plan, not just the directory: a variant
        # name can be re-proposed with different instructions, and returning a
        # stale build for a changed hypothesis would be a far worse failure
        # than refusing it.
        invocation = {
            "hypothesis": str(hypothesis or ""),
            "plan": str(plan or ""),
            "variant_name": variant_name,
        }
        # Kept out of the reuse key on purpose: re-labelling a candidate's
        # strategy is not a change to what was asked of the build agent, so it
        # must not invalidate a finished build. Written alongside it instead,
        # where _candidate_strategy can find it for the per-strategy fence.
        strategy_note = {"strategy": str(strategy or "").strip()}
        surrogate = _study_mode_value() == "surrogate"
        earlier_attempt = (candidate_dir / "agentic_trajectory.log").is_file()
        same_instructions = bool(on_disk) and all(on_disk.get(k) == v for k, v in invocation.items())
        if earlier_attempt and on_disk and not same_instructions:
            # One folder, one candidate. On malmo_gptoss120b_bedrock_20260913b a
            # second build with different instructions ran in the first one's
            # folder, over its leftover summary files, and the manager then read
            # those as the new build's result.
            return {
                "ok": False,
                "error": (
                    f"cand_{variant_name} already holds a candidate built from different "
                    "instructions. Give this one a new variant_name: building it in that "
                    "folder would mix its files with the earlier candidate's. A free name: "
                    f"{_free_variant_name(Path(candidate_dir).parent, variant_name)!r}."
                ),
                "candidate_dir": str(candidate_dir),
                "existing_hypothesis": str(on_disk.get("hypothesis") or "")[:600],
            }
        finished = _read_json(output_path) or {}
        if not finished and not output_path.exists() and not surrogate:
            # Killed after the solver finished, before the verdict was written.
            #
            # This is the gap the reuse test above cannot close: on run
            # closure_20260826_codex, sst_a1_limiter_025 compiled its library
            # and solved to t=30000 in 1525s, and the process died before
            # agentic_result.json existed. There is no verdict to trust, but
            # there is unambiguous evidence of one: a compiled library, and a
            # solver log that reached "End" with no FOAM FATAL.
            #
            # Only when the file is ABSENT. A recorded "FAILED" is the agent's
            # own verdict on work it watched, and a case can reach "End" while
            # producing a diverged solution -- sst_nonlinear_rs_weak_nn ran all
            # 32 cases to completion at 5.2e52. Overturning a recorded failure
            # from the outside would launder exactly that into a success.
            rebuilt_case = candidate_dir / variant_name
            libs = sorted(rebuilt_case.glob("customModels/*/lib/*.so"))
            if len(libs) == 1 and _case_has_clean_solver_log(rebuilt_case):
                model_name = _selected_turbulence_model(rebuilt_case) or libs[0].stem.removeprefix("lib")
                finished = {
                    "status": "OK",
                    "case_dir": str(rebuilt_case),
                    "compile_ok": True,
                    "converged": True,
                    "compiled_model_name": model_name,
                    "compiled_model_description": str(hypothesis or ""),
                    "compiled_case_dir": str(rebuilt_case),
                    "compiled_so": str(libs[0]),
                    "reconstructed_from": "compiled library and clean solver log",
                }
                _write_json(output_path, finished)
                print(
                    f"[oed] {variant_name}: no agentic_result.json, but a compiled "
                    f"library and a clean solver log are on disk; recovered instead "
                    f"of rebuilding.",
                    flush=True,
                )
                # A reconstruction is a guess about a process that died before
                # it could say what it had done. The evidence it rests on -- a
                # library that compiled, a solver log that reached End -- is
                # equally consistent with a finished model and with one whose
                # coefficient was still being fitted when the process died,
                # and the second scores as the baseline while looking healthy.
                # The status written above says OK, which would satisfy the
                # reuse test below and skip every check after it, so the
                # completeness question is asked HERE instead.
                try:
                    reconstruction_verdict = _diagnose_unclean_finish(
                        candidate_dir, finished, 0, _OED_MAX_TURNS, 0, settings,
                    )
                except Exception as exc:
                    reconstruction_verdict = {
                        "ok": False,
                        "verdict": "unknown",
                        "cause": f"diagnosis raised {type(exc).__name__}: {exc}",
                    }
                _write_json(candidate_dir / "unclean_finish_diagnosis.json",
                            reconstruction_verdict)
        if same_instructions and (finished or earlier_attempt):
            # Asked again for a candidate that already has an attempt on disk: a
            # replayed call after an interrupt, a restart, or a manager that lost
            # track. A finished build is returned as it is. One that did not
            # finish is NOT started over -- a fresh start threw its work away and
            # stepped around the extension limit: on
            # malmo_qwen38flash_openrouter_20260913 a four-hour attempt was
            # relaunched from zero with its extension budget untouched.
            if not finished:
                finished = _harness_build_record(
                    candidate_dir, surrogate=surrogate,
                    reason="the build process stopped before writing its result (killed or interrupted)",
                )
                if surrogate:
                    _write_json(output_path, finished)
            earlier_grant = (int(finished.get("granted_timeout_s") or 0)
                             or _oed_candidate_timeout(disc_dir, strategy) or _OED_UNFENCED_S)
            payload = _build_payload(candidate_dir, finished, returncode=0, stderr="",
                                     granted_timeout=earlier_grant, strategy=strategy)
            payload["reused"] = True
            if payload["finished_cleanly"]:
                standing = _read_json(candidate_dir / "unclean_finish_diagnosis.json") or {}
                if standing:
                    payload["unclean_finish_diagnosis"] = standing
                payload["note"] = (
                    "Already built under identical instructions; the finished result on disk "
                    "was returned instead of rebuilding. Score and record it exactly as if it "
                    "had just run."
                )
            else:
                _attach_unclean_verdict(payload, candidate_dir, finished, earlier_grant,
                                        reuse_standing=True)
                payload["note"] = (
                    "This candidate already has an attempt on disk that did not finish "
                    "cleanly, so it was not started again. Act on unclean_finish_diagnosis."
                )
            return payload

        # Written BEFORE the run, so a candidate killed mid-build is not
        # mistaken on resume for one that finished under these instructions --
        # the status=="OK" test above is what gates reuse, and this only says
        # which instructions produced whatever is there.
        candidate_dir.mkdir(parents=True, exist_ok=True)
        _write_json(invocation_path, {**invocation, **strategy_note})
        # A result left by an earlier build under other instructions is moved
        # aside, so a process that dies before writing its own result is never
        # read as having produced that one.
        if output_path.exists():
            try:
                output_path.replace(candidate_dir / "agentic_result.previous.json")
            except OSError:
                pass

        # Fenced against this candidate's OWN strategy where possible. See
        # _oed_candidate_timeout: a pooled fence converges on whichever
        # strategy is fastest and then kills every slower one permanently.
        # Clamped to the same ceiling an extension is. The fence is an outlier
        # bound over observed durations, and on a strategy whose successes are
        # spread wide the log-Tukey bound stops bounding anything: measured on
        # run closure_20260826_codex, `offline_fit` reached 96721s -- 26.9
        # hours -- from four successes of very different cost. Handing that to
        # an agent is worse than useless now that the agent plans against the
        # number it is given: it would budget a 27-hour fit and be killed by
        # the subprocess timeout hours earlier, which is precisely the failure
        # the budget block exists to prevent.
        #
        # Until the study has a fence the run is still bounded, by the
        # subprocess timeout below, and the agent is told that bound less the
        # headroom. It used to get 0: "no fence", so it was told no time at
        # all, planned against no deadline and was killed at 3h. That also
        # left a provider-killed candidate told to re-run with extra_seconds=0,
        # which oed_extend_candidate refuses.
        granted_timeout = min(_oed_candidate_timeout(disc_dir, strategy) or _OED_UNFENCED_S,
                              _OED_MAX_EXTENDED_S)
        started = {"at": 0.0}

        def _launch() -> Any:
            started["at"] = time.time()
            return _run_build_script(
                [
                    _oed_runner_script(),
                    "--hypothesis", hypothesis,
                    *(["--plan", plan] if str(plan or "").strip() else []),
                    "--variant-name", variant_name,
                    "--run-dir", str(candidate_dir),
                    "--starter-case", starter_case,
                    *(["--starter-root", str(_starter_root_on_record())]
                      if _starter_root_on_record() else []),
                    "--topic", topic,
                    "--output", str(output_path),
                    # A real wall-clock fence. "0" disables the cap in
                    # code_mod_agentic.py and leaves --max-turns as the only
                    # bound -- but a turn may run a full solver, so turns are
                    # not a proxy for time. Measured on run
                    # oed_20260822_1626_codex_high: candidate
                    # sa_sr_destruction ran 35 simpleFoam solves over 92
                    # minutes doing its own private coefficient sweep, while
                    # three finished candidates sat blocked behind it in the
                    # batch and the archive recorded the whole thing as one
                    # evaluation of cost 2.
                    "--timeout", str(granted_timeout),
                    "--max-turns", str(_OED_MAX_TURNS),
                    # The other half of the fence. Without it the agent costs
                    # its fit in seconds, which says nothing about how many
                    # solver runs it is about to spend out of the study's
                    # shared budget.
                    *(["--solver-budget", str(_oed_budget_remaining(disc_dir))]
                      if _oed_budget_remaining(disc_dir) is not None else []),
                ],
                # Must sit ABOVE the fence the agent was told about, or the
                # agent plans against one deadline and dies at another. Headroom
                # is for the tail of a solver launch already in flight.
                # Three times the fence: code_mod_agentic.py gives back time
                # its solver runs spent queued for a machine slot, up to twice
                # the fence, so this backstop must clear fence + 2x fence.
                timeout=max(10800, 3 * granted_timeout + 1800),
                env=_foamagent_env(settings.openfoam_path),
            )

        # Through the coordinator, exactly like run_case_native: the manager
        # is told to launch a whole batch of candidates as concurrent `task`
        # calls, and a build can compile a library and run a full case or
        # train a model. Called directly, four candidates meant four builds at
        # once with nothing throttling them — the one thing CaseCoordinator
        # exists to prevent.
        proc = coordinator.run_case("oed_candidates", _launch)
        result = _read_json(output_path) or {}
        if not result:
            # The process ended without writing a result: killed at its
            # subprocess limit, or crashed. The diagnosis used to be handed an
            # empty record and report the stop "unknown" while the kill message
            # sat in stderr (dlr_airfoil_codex_20260913b).
            result = _harness_build_record(candidate_dir, surrogate=surrogate, proc=proc,
                                           started_at=started["at"],
                                           granted_timeout=granted_timeout)
            if surrogate:
                _write_json(output_path, result)
        payload = _build_payload(candidate_dir, result, returncode=proc.returncode,
                                 stderr=proc.stderr or "", granted_timeout=granted_timeout,
                                 strategy=strategy)
        if payload["finished_cleanly"]:
            # This attempt finished cleanly, so any verdict describing an
            # earlier one no longer applies. Left in place it would keep
            # oed_score_candidate refusing a candidate that is now fine.
            stale_verdict = candidate_dir / "unclean_finish_diagnosis.json"
            if stale_verdict.exists():
                try:
                    stale_verdict.unlink()
                except OSError:
                    pass
        else:
            # An agent that did not finish cleanly gets read before its work is
            # accepted. Its status alone cannot say so: a half-fitted solver model
            # compiles and converges and scores as the baseline, and a fitted
            # model stopped after two of five seeds has prediction files -- see
            # _diagnose_unclean_finish.
            _attach_unclean_verdict(payload, candidate_dir, result, granted_timeout)
        return payload

    def _build_payload(candidate_dir: Path, result: Dict[str, Any], *, returncode: int,
                       stderr: str, granted_timeout: int, strategy: Optional[str] = None) -> dict:
        """What a build tool hands back -- the same for a fresh build, a re-run,
        and a look-up of an existing candidate.

        Study-mode aware. A fitted-model build used to come back with the solver
        fields compile_ok=false and converged=false whatever it had done, and on
        malmo_gptoss120b_bedrock_20260913b the candidate runner read those as
        failure and declined to score all five builds that had finished."""
        surrogate = _study_mode_value() == "surrogate"
        unclean = _build_finished_uncleanly(result)
        payload: Dict[str, Any] = {
            "ok": returncode == 0 and not unclean,
            "candidate_dir": str(candidate_dir),
            "case_dir": result.get("case_dir", ""),
            "status": result.get("status", ""),
            "finished_cleanly": not unclean,
            "aborted_reason": result.get("aborted_reason", ""),
            "turns_used": result.get("turns_used", 0),
            "duration_s": result.get("duration_s", 0),
            "stderr_tail": stderr[-1500:] if returncode != 0 else "",
            "granted_timeout_s": granted_timeout,
        }
        if strategy is not None:
            payload["fenced_against_strategy"] = str(strategy or "") or "(pooled)"
        if surrogate:
            files, declared = _submission_files(Path(candidate_dir), result)
            payload.update({
                "produced_predictions": bool(result.get("produced_predictions")),
                "prediction_files_to_score": len(files),
                "prediction_files_declared_by_agent": declared,
            })
        else:
            payload.update({
                "compile_ok": bool(result.get("compile_ok")),
                "converged": bool(result.get("converged")),
                "compiled_model_name": result.get("compiled_model_name", ""),
                "compiled_model_description": result.get("compiled_model_description", ""),
                "compiled_case_dir": result.get("compiled_case_dir", ""),
                "compiled_so": result.get("compiled_so", ""),
                "compile_error_hint": result.get("compile_error_hint", ""),
            })
        if not unclean:
            payload["next_step"] = (
                "The build finished cleanly. Next: oed_run_evaluation_cases(candidate_dir, "
                "case_dir) -- it returns at once when the study declares no evaluation cases "
                "-- then oed_score_candidate with this candidate_dir and case_dir."
            )
        return payload

    def _attach_unclean_verdict(payload: Dict[str, Any], candidate_dir: Path,
                                result: Dict[str, Any], granted_timeout: int, *,
                                reuse_standing: bool = False) -> None:
        """Diagnose a build that did not finish cleanly, and put the verdict and
        what to do about it into ``payload``."""
        candidate_dir = Path(candidate_dir)
        standing = ((_read_json(candidate_dir / "unclean_finish_diagnosis.json") or {})
                    if reuse_standing else {})
        attempts = _read_json(candidate_dir / "candidate_attempts.json") or {}
        rerun_s = int(granted_timeout or 0) or _OED_UNFENCED_S
        if standing:
            diagnosis = standing
        elif result.get("provider_error"):
            # The provider kept refusing (rate limit / overload / a used-up
            # usage limit) until the agent gave up. That is evidence about the
            # provider, not the idea, so no model is asked to judge it -- on
            # malmo_qwen38flash_openrouter_20260912 the diagnoses called such
            # candidates "abandon", which records them as failures.
            diagnosis = {
                "ok": True,
                "verdict": "extend",
                "model_is_complete": False,
                "stopped_because": "provider_error",
                "cause": (
                    "The model provider kept refusing requests until the build agent gave "
                    "up: " + str(result.get("aborted_reason") or "")[:300]
                    + ". Nothing is known yet about whether this idea works."
                ),
                "work_completed": f"{result.get('turns_used', 0)} turns before the provider stopped answering.",
                "extra_seconds_needed": rerun_s,
                "estimate_basis": "A provider outage, not the work: re-run with the original time.",
                "repair_steps": [],
                "alters_graded_setup": False,
                "confidence": 1.0,
            }
        else:
            try:
                diagnosis = _diagnose_unclean_finish(
                    candidate_dir, result, int(granted_timeout or 0), _OED_MAX_TURNS,
                    int(attempts.get("extensions_used", 0) or 0), settings,
                )
            except Exception as exc:
                diagnosis = {
                    "ok": False,
                    "verdict": "unknown",
                    "cause": f"diagnosis raised {type(exc).__name__}: {exc}",
                }
        payload["unclean_finish_diagnosis"] = diagnosis
        if not standing:
            # Persisted, not just returned. A prompt telling the runner not to
            # score an incomplete model is advice; oed_score_candidate reading
            # this file is the same judgement actually taking effect. Cleared
            # by _rerun_build_agent, because a later attempt supersedes it.
            _write_json(candidate_dir / "unclean_finish_diagnosis.json", diagnosis)
        payload["next_step"] = (
            "This build did NOT finish cleanly. Read unclean_finish_diagnosis before "
            "anything else. verdict=complete -> score it as normal. verdict=repair -> "
            "oed_apply_repair with its repair_steps. verdict=extend -> "
            "oed_extend_candidate with its extra_seconds_needed. verdict=abandon -> record "
            "it null and move on. Do NOT score a candidate whose model_is_complete is "
            "false: what is on disk is not the finished model, and its score would be "
            "recorded as a real experiment."
        )
        if result.get("provider_error"):
            payload["provider_error"] = True
            payload["next_step"] = (
                "The model PROVIDER stopped this build (rate limits, server errors, or a "
                "used-up usage limit), not the work. It said: "
                f"{str(result.get('aborted_reason') or '')[:300]} -- This is not a result "
                "about the idea: do NOT record it as a failed experiment. Re-run it with "
                f"oed_extend_candidate(extra_seconds={rerun_s}, rationale='provider outage, "
                "not the work') once the provider is answering again."
            )

    def _rerun_build_agent(candidate_dir: str, *, timeout_s: int,
                           prior_attempt: str = "", repair_goal: str = "") -> dict:
        """Run the build agent again over a candidate that already exists.

        Shared by the extension and the repair paths because they differ only
        in what the agent is told: a continuation gets the story of the last
        attempt and is asked to carry on, a repair gets a specific defect and
        is forbidden from doing anything else. Both reuse the candidate's own
        directory, so whatever the earlier attempt built is still there.
        """
        disc_dir = _oed_disc_dir()
        candidate_path = Path(candidate_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)
        invocation = _read_json(candidate_path / "candidate_invocation.json") or {}
        hypothesis = str(invocation.get("hypothesis") or "")
        if not hypothesis.strip():
            return {"ok": False, "error": "No candidate_invocation.json on disk; cannot tell what this candidate was asked to do."}
        config = _read_json(disc_dir / "search_config.json") or {}
        starter_case = str(config.get("candidate_start_case") or config.get("baseline_case_dir", "")).strip()
        if not starter_case or not Path(starter_case).is_dir():
            return {"ok": False, "error": "OED search has no valid locked-mesh baseline case."}
        variant_name = str(invocation.get("variant_name") or candidate_path.name.removeprefix("cand_"))
        output_path = candidate_path / "agentic_result.json"
        # The standing verdict described the PREVIOUS attempt. Whatever this
        # run produces gets judged on its own evidence; leaving the old file
        # in place would have oed_score_candidate refuse a candidate that has
        # just been repaired.
        stale = candidate_path / "unclean_finish_diagnosis.json"
        if stale.exists():
            try:
                stale.unlink()
            except OSError:
                pass
        # The previous attempt's result is kept beside, not left in place: if
        # this re-run's process dies before writing its own, the old one would
        # be read as this attempt's.
        if output_path.exists():
            try:
                output_path.replace(candidate_path / "agentic_result.previous.json")
            except OSError:
                pass
        surrogate = _study_mode_value() == "surrogate"
        started = {"at": 0.0}

        def _launch() -> Any:
            started["at"] = time.time()
            return _run_build_script(
                [
                    _oed_runner_script(),
                    "--hypothesis", hypothesis,
                    *(["--plan", str(invocation.get("plan") or "")]
                      if str(invocation.get("plan") or "").strip() else []),
                    "--variant-name", variant_name,
                    "--run-dir", str(candidate_path),
                    "--starter-case", starter_case,
                    *(["--starter-root", str(_starter_root_on_record())]
                      if _starter_root_on_record() else []),
                    "--topic", str(config.get("topic", "") or ""),
                    "--output", str(output_path),
                    "--timeout", str(int(timeout_s)),
                    "--max-turns", str(_OED_MAX_TURNS),
                    *(["--prior-attempt", prior_attempt] if prior_attempt.strip() else []),
                    *(["--repair-goal", repair_goal] if repair_goal.strip() else []),
                ],
                # The agent's own wall clock plus headroom for the tail of a
                # solver launch already in flight, never above the ceiling.
                timeout=min(_OED_MAX_EXTENDED_S + 1800, max(10800, int(timeout_s) + 1800)),
                env=_foamagent_env(settings.openfoam_path),
            )

        proc = coordinator.run_case("oed_candidates", _launch)
        result = _read_json(output_path) or {}
        if not result:
            result = _harness_build_record(candidate_path, surrogate=surrogate, proc=proc,
                                           started_at=started["at"], granted_timeout=int(timeout_s))
            if surrogate:
                _write_json(output_path, result)
        payload = _build_payload(candidate_path, result, returncode=proc.returncode,
                                 stderr=proc.stderr or "", granted_timeout=int(timeout_s))
        payload["provider_error"] = bool(result.get("provider_error"))
        if not payload["finished_cleanly"]:
            # A continuation or a repair can stop early too, and was handed back
            # as "ok" on its status alone.
            _attach_unclean_verdict(payload, candidate_path, result, int(timeout_s))
        return payload

    def oed_extend_candidate(candidate_dir: str, extra_seconds: int,
                             rationale: str) -> dict:
        """Give a candidate that ran out of time more time, and carry on.

        Call this when a build came back with an unclean_finish_diagnosis whose
        verdict is "extend": the agent was doing real work and the wall clock
        (or the model provider) stopped it. Pass the diagnosis's own
        extra_seconds_needed and quote its estimate_basis as the rationale.

        ``extra_seconds`` is the continuation's whole clock, counted from when
        it starts: the time the remaining work needs, plus a little for the
        agent to look over its folder again. It used to be added to the
        previous attempt's duration, which handed a continuation that much
        time over again on top of what was asked.

        This is not a re-run from scratch. The agent is told what the previous
        attempt achieved and is asked to inspect its own directory and continue
        from there, so work it already paid for is not repeated. Its trajectory
        log is appended to rather than overwritten, so the whole history stays
        readable.

        Two extensions per candidate. That is deliberate: a candidate needing a
        third has been mis-estimated twice, and the budget is better spent on a
        different mechanism than on one that keeps not finishing.
        """
        disc_dir = _oed_disc_dir()
        candidate_path = Path(candidate_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)
        attempts_path = candidate_path / "candidate_attempts.json"
        attempts = _read_json(attempts_path) or {}
        used = int(attempts.get("extensions_used", 0) or 0)
        if used >= _OED_EXTENSION_ATTEMPTS:
            return {
                "ok": False,
                "error": (
                    f"This candidate has already been extended {used} time(s), which is "
                    f"the limit of {_OED_EXTENSION_ATTEMPTS}. Score what is on disk if "
                    f"its model is complete, otherwise record it null and move on."
                ),
                "extensions_used": used,
            }
        try:
            extra = int(extra_seconds)
        except (TypeError, ValueError):
            return {"ok": False, "error": "extra_seconds must be an integer number of seconds."}
        if extra <= 0:
            return {"ok": False, "error": "extra_seconds must be positive."}
        if not str(rationale or "").strip():
            return {
                "ok": False,
                "error": (
                    "rationale is required: state the arithmetic behind the estimate "
                    "(how much work remains, how long each unit has been taking). An "
                    "extension without one is a guess, and guesses are what the fence "
                    "exists to stop."
                ),
            }
        surrogate = _study_mode_value() == "surrogate"
        previous = _read_json(candidate_path / "agentic_result.json") or {}
        if not previous:
            # Killed before it wrote a result. The continuation used to be told
            # "ran ? turns over 0s and stopped: reason not recorded"
            # (malmo_qwen38flash_openrouter_20260913).
            previous = _harness_build_record(
                candidate_path, surrogate=surrogate,
                reason="its process stopped before it wrote a result",
            )
        granted = min(extra, _OED_MAX_EXTENDED_S)
        clipped = extra > _OED_MAX_EXTENDED_S
        facts = [
            f"An earlier attempt ran {previous.get('turns_used', '?')} turns over "
            f"{int(previous.get('duration_s') or 0)}s and stopped: "
            f"{previous.get('aborted_reason') or previous.get('error') or 'reason not recorded'}."
        ]
        if surrogate:
            files, declared = _submission_files(candidate_path, previous)
            facts.append(
                f"It left {len(files)} prediction file(s) in its predictions folder"
                + (", which it declared as final." if declared else ", without declaring which are final.")
            )
        else:
            facts.append(
                f"It made {previous.get('solver_invocations', '?')} solver launches, "
                f"compile_ok={previous.get('compile_ok')}, converged={previous.get('converged')}."
            )
        facts.append(
            f"You have {granted}s for this continuation, counted from now, on this "
            f"reasoning: {str(rationale).strip()}"
        )
        prior_attempt = "\n".join(facts)
        # Counted BEFORE the run, for the same reason oed_note_repair_attempt
        # is: a continuation that dies mid-way must still consume its attempt,
        # or a crash loop resets the count and the budget is unenforceable.
        attempts["extensions_used"] = used + 1
        attempts.setdefault("extension_log", []).append({
            "attempt": used + 1,
            "extra_seconds": extra,
            "total_granted_s": granted,
            "rationale": str(rationale)[:2000],
        })
        _write_json(attempts_path, attempts)
        outcome = _rerun_build_agent(str(candidate_path), timeout_s=granted,
                                     prior_attempt=prior_attempt)
        outcome["extensions_used"] = used + 1
        outcome["extensions_remaining"] = max(0, _OED_EXTENSION_ATTEMPTS - (used + 1))
        outcome["total_granted_s"] = granted
        if clipped:
            outcome["note"] = (
                f"The request came to {extra}s, above the {_OED_MAX_EXTENDED_S}s "
                f"ceiling on any single build, so {granted}s was granted instead. A "
                f"candidate that genuinely needs more than that is too expensive for "
                f"one slot -- narrow the work rather than asking for the time again."
            )
        return outcome

    def oed_apply_repair(candidate_dir: str, repair_steps: List[str],
                         rationale: str) -> dict:
        """Carry out a diagnosed repair on a candidate, then re-run its case.

        Call this when a diagnosis returned verdict "repair" with concrete
        steps -- a library that is not being loaded, a coefficient computed but
        never written into the case, a missing dictionary entry. This is the
        tool that actually makes the change: the candidate-runner subagent has
        no filesystem write access of its own, by design, so without this a
        diagnosis that correctly identified a one-line fix could only report it
        and stop. That is exactly what happened to
        lrr_pressure_strain_offline_fit on run closure_20260826_codex, whose 32
        cases all failed on a library that never loaded.

        The repair agent works inside the candidate's own directory and is told
        it may fix our plumbing but may not touch the mesh, the boundary
        conditions, the physics, the endTime, or the closure under test -- a
        "repair" that changes any of those is a different experiment. Refuses
        outright if the diagnosis itself said the repair would cross that line.

        Counts against the same two-attempt repair budget as
        oed_note_repair_attempt, and records the attempt before running so a
        crash mid-repair cannot reset the count.
        """
        disc_dir = _oed_disc_dir()
        candidate_path = Path(candidate_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)
        steps = [str(x).strip() for x in (repair_steps or []) if str(x).strip()]
        if not steps:
            return {"ok": False, "error": "repair_steps is empty; there is nothing to carry out."}
        if not str(rationale or "").strip():
            return {"ok": False, "error": "rationale is required: say what is broken and why these steps fix it."}
        record = _read_json(candidate_path / "candidate_record.json") or {}
        used = int(record.get("repair_attempts", 0) or 0)
        if used >= _OED_REPAIR_ATTEMPTS:
            return {
                "ok": False,
                "error": (
                    f"This candidate has used all {_OED_REPAIR_ATTEMPTS} repair attempts. "
                    f"Record it null and move on."
                ),
                "repair_attempts_used": used,
            }
        goal = (
            f"Why this candidate is broken: {str(rationale).strip()}\n\n"
            "Steps to carry out, in order:\n"
            + "\n".join(f"  {i}. {step}" for i, step in enumerate(steps, 1))
        )
        record["repair_attempts"] = used + 1
        record.setdefault("repair_log", []).append({
            "attempt": used + 1,
            "change": goal[:2000],
            "applied_by": "oed_apply_repair",
        })
        _write_json(candidate_path / "candidate_record.json", record)
        previous = _read_json(candidate_path / "agentic_result.json") or {}
        # A repair is bounded work on something that already exists, so it is
        # fenced at the strategy's own pace rather than given a fresh full
        # build's worth of clock.
        timeout_s = _oed_candidate_timeout(disc_dir, _candidate_strategy(candidate_path)) or \
            max(1800, int(previous.get("duration_s") or 0))
        outcome = _rerun_build_agent(str(candidate_path), timeout_s=timeout_s,
                                     repair_goal=goal)
        outcome["repair_attempts_used"] = used + 1
        outcome["repair_attempts_remaining"] = max(0, _OED_REPAIR_ATTEMPTS - (used + 1))
        if outcome.get("finished_cleanly"):
            outcome["next_step"] = (
                "Re-run oed_run_evaluation_cases then oed_score_candidate. If the repair "
                "agent said it could not make the change without altering the graded setup, "
                "do NOT try another route: record the candidate null and move on."
            )
        return outcome

    def oed_run_evaluation_cases(candidate_dir: str, case_dir: str) -> dict:
        """Run this candidate's compiled model on every evaluation case the
        study declared, so it is scored on the whole set rather than on the
        one case it was built against.

        Call this after oed_run_code_mod_candidate and BEFORE
        oed_score_candidate, but only when the study declares
        ``evaluation_cases`` in search_config.json — for a single-case study
        it is unnecessary and returns immediately saying so.

        The model is copied into a private replica of each evaluation case,
        never into the case itself, so the declared cases stay pristine and
        two candidates can never contaminate each other. Runs are throttled
        through the same coordinator that governs every other solver launch.
        """
        disc_dir = _oed_disc_dir()
        evaluation_cases = _evaluation_cases(disc_dir)
        if not evaluation_cases:
            return {
                "ok": True,
                "multi_case": False,
                "note": (
                    "This study declares no evaluation_cases, so scoring uses the "
                    "candidate's own case. Nothing to do."
                ),
            }

        candidate_path = Path(candidate_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)
        source_case = Path(case_dir).expanduser().resolve()
        if not source_case.is_dir():
            return {"ok": False, "error": f"case_dir not found: {source_case}"}

        result_doc = _read_json(candidate_path / "agentic_result.json") or {}
        model_name = str(result_doc.get("compiled_model_name") or "").strip()
        if not model_name:
            return {"ok": False, "error": "No compiled_model_name on the candidate's execution result."}

        eval_root = candidate_path / "evaluation_cases"
        eval_root.mkdir(parents=True, exist_ok=True)

        # Replicas mirror the declared cases' own directory structure, not a
        # flat list of basenames. A comparator that scores a SET of cases finds
        # them by walking up from the case it is handed and mapping each
        # reference case across by relative path — the authored 32-case
        # comparator in run closure_20260826_codex looks for `training/` and
        # `validation/` above the case and returns NaN when it cannot find
        # them. Flattening to basenames breaks that mapping and makes every
        # candidate unscoreable, so the shape is preserved.
        common_root = None
        try:
            common_root = Path(os.path.commonpath([str(c) for c in evaluation_cases]))
        except ValueError:
            common_root = None

        prepared: List[Tuple[str, Path]] = []
        failures: List[Dict[str, str]] = []
        for case in evaluation_cases:
            name = case.name
            if common_root is not None:
                try:
                    relative = case.relative_to(common_root)
                except ValueError:
                    relative = Path(case.name)
            else:
                relative = Path(case.name)
            replica = eval_root / relative
            if replica.exists():
                shutil.rmtree(replica)
            replica.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copytree(case, replica, symlinks=True)
            except OSError as exc:
                failures.append({"case": name, "error": f"copy failed: {exc}"})
                continue
            # Start every evaluation case from its own initial condition, not
            # from a converged field the benchmark happened to ship: a
            # candidate scored from a restart of the BASELINE solution is
            # measuring how far its model moves an already-converged baseline,
            # which is not the same quantity as solving the case with it.
            for child in list(replica.iterdir()):
                if child.is_dir() and child.name not in {"0", "constant", "system"}:
                    try:
                        float(child.name)
                    except ValueError:
                        continue
                    if child.name != "0":
                        shutil.rmtree(child, ignore_errors=True)
            error = _install_model_into_case(source_case, replica, model_name)
            if error:
                failures.append({"case": name, "error": error})
                continue
            prepared.append((name, replica))

        if not prepared:
            return {"ok": False, "error": "No evaluation case could be prepared.", "failures": failures}

        # Every case is offered to the coordinator at once, from its own
        # thread, and the coordinator decides how many actually run.
        #
        # This loop used to be a blocking `for` over prepared cases. Sharing
        # one coordinator group across the cases -- an earlier fix -- did
        # nothing on its own, because a blocking loop never offers a second
        # case for the group's limit to apply to. Measured on run
        # closure_20260826_codex: four candidates evaluating simultaneously
        # produced exactly four concurrent simpleFoam processes on a 128-core
        # machine at load 4.2, one per candidate, and a candidate was on track
        # to take ~15 hours to walk its 32 cases one at a time.
        #
        # The number of concurrent runs is NOT chosen here. CaseCoordinator
        # calibrates the group on its first case and derives the limit from
        # min(cores available / cores per case, memory available / memory per
        # case) with a safety margin -- see scheduling/scheduler.py. Threads
        # beyond that limit sit blocked inside run_case, which is why the pool
        # can be as wide as the case list: a blocked thread costs a stack, not
        # a solver.
        ran_by_name: Dict[str, Dict[str, Any]] = {}
        # A one-element list, not an int: the worker below has to mutate this
        # and read it under the lock, and rebinding an int in a closure would
        # make each worker's increment invisible to the others -- the abandon
        # gate would then read a permanent zero and never fire.
        timeouts = [0]
        eval_lock = threading.Lock()

        def _evaluate_one(name: str, replica: Path) -> Dict[str, Any]:
            # A closure slow enough to blow the fence on one case will blow it
            # on all of them. At an hour apiece that is 32 hours to learn what
            # the first two cases already said, and the budget is measured in
            # solver runs. Cases already running are left to finish; ones that
            # have not started are not started.
            with eval_lock:
                if timeouts[0] >= _OED_EVAL_TIMEOUT_ABANDON:
                    already = timeouts[0]
                    return {
                        "case": name,
                        "case_dir": str(replica),
                        "ok": False,
                        "solved_time": None,
                        "error": (
                            f"not attempted: {already} earlier case(s) used up their "
                            "solver fence (CPU time, scaled from each case's own shipped "
                            "run), so this model is too slow to evaluate on the full set."
                        ),
                    }
            from cfd_langgraph.openfoam_version import get_profile, run_command

            application = _case_application(replica) or run_command(get_profile(), "simpleFoam")
            # Read before the run: the replica still holds the case's shipped logs.
            cpu_limit = _eval_case_cpu_limit(replica)
            proc = coordinator.run_case(
                # ONE group for every evaluation case in the study, not one
                # per case. The coordinator calibrates each new group
                # exclusively, so a unique group per case would make every case
                # an exclusive calibration run and serialize all 32 no matter
                # how wide the pool above is.
                "oed_evaluation",
                lambda: _run_one_evaluation_case(
                    replica, application, _foamagent_env(settings.openfoam_path),
                    cpu_limit_s=cpu_limit,
                ),
            )
            if getattr(proc, "timed_out", False):
                # A timeout is a property of THIS candidate's model, not of the
                # study, so it is recorded against the case and the other cases
                # continue -- raising here tore down the whole manager step and
                # dropped a candidate that had already cost an hour of compile
                # time. Third time this exception class has ended a step:
                # grep_files and _run_script were fixed the same way.
                with eval_lock:
                    timeouts[0] += 1
            reached_end = "End" in (proc.stdout or "")[-2000:]
            # Reaching End is not the same as producing something to score. A
            # case whose writeInterval never fires within endTime runs happily
            # to completion and writes no time directory at all, leaving only
            # the initial condition. Observed while testing this loop: three
            # cases returned ok with nothing but 0/ on disk, which the scorer
            # would then have had to reject one by one — or, worse, scored the
            # initial field as if it were a result.
            solved_time = _latest_solved_time(replica)
            ok = proc.returncode == 0 and reached_end and solved_time is not None
            if proc.returncode == 0 and reached_end and solved_time is None:
                failure = (
                    "solver reached End but wrote no time directory: nothing to score. "
                    "Check that writeInterval fires within endTime for this case."
                )
            else:
                failure = "" if ok else _openfoam_failure_reason(proc)
            return {
                "case": name,
                "case_dir": str(replica),
                "ok": ok,
                "solved_time": solved_time,
                "error": failure,
            }

        with ThreadPoolExecutor(max_workers=min(len(prepared), 64)) as pool:
            futures = {
                pool.submit(_evaluate_one, name, replica): name
                for name, replica in prepared
            }
            for future in futures:
                name = futures[future]
                try:
                    ran_by_name[name] = future.result()
                except Exception as exc:
                    # One case's crash is that case's result, not the end of
                    # the evaluation. Anything raised here would otherwise
                    # propagate out of the `with` and discard every sibling
                    # case that had already finished.
                    ran_by_name[name] = {
                        "case": name,
                        "case_dir": "",
                        "ok": False,
                        "solved_time": None,
                        "error": f"evaluation raised {type(exc).__name__}: {exc}",
                    }

        timed_out_cases = timeouts[0]
        # Declared order, not completion order: the caller reads this list
        # alongside the declared case list.
        ran: List[Dict[str, Any]] = [
            ran_by_name[name] for name, _replica in prepared if name in ran_by_name
        ]

        succeeded = [r for r in ran if r["ok"]]
        abandoned = timed_out_cases >= _OED_EVAL_TIMEOUT_ABANDON

        # These solver launches go through subprocess.run here, not through the
        # candidate agent's run_bash, so its own counter never sees them. Left
        # unrecorded, a candidate that solved 32 evaluation cases is charged only
        # for the handful of runs it made while building the model — which
        # understates a multi-case candidate by an order of magnitude and makes
        # strategies incomparable, the exact failure measured cost exists to fix.
        # Written where oed_score_candidate reads it, so the charge stays with
        # the candidate even if the study is resumed.
        _write_json(
            candidate_path / "evaluation_run_result.json",
            {
                "solver_invocations": len(ran),
                "cases_declared": len(evaluation_cases),
                "cases_succeeded": len(succeeded),
                "case_dirs": [r["case_dir"] for r in succeeded],
                # WHY each case failed, kept rather than discarded. Without
                # this a null score is a dead end: the reason every case gave
                # was computed here, used for one boolean, and dropped, so
                # nothing downstream could tell "the solver diverged on three
                # cases" from "the solver was never launched" from "it ran
                # fine and wrote no output". Diagnosis needs the reason, and a
                # human reading the run does too.
                "failures": [
                    {"case": r["case"], "case_dir": r["case_dir"], "error": r["error"]}
                    for r in ran if not r["ok"]
                ],
                "timed_out_cases": timed_out_cases,
                "abandoned": abandoned,
            },
        )

        return {
            "ok": bool(succeeded) and not abandoned,
            "multi_case": True,
            "abandoned_for_slowness": abandoned,
            "timed_out_cases": timed_out_cases,
            "solver_invocations": len(ran),
            "cases_run": len(succeeded),
            "cases_declared": len(evaluation_cases),
            "results": ran,
            "failures": failures,
            "case_dirs": [r["case_dir"] for r in succeeded],
            "note": (
                "Pass these case_dirs to oed_score_candidate, which will score each "
                "and report their mean as this candidate's score."
                if succeeded else "No evaluation case ran successfully."
            ),
        }

    def oed_run_experiment_candidate(variant_name: str, base_case_dir: str, parameters: Dict[str, float]) -> dict:
        """One OED candidate: reuse an ALREADY-compiled model — base_case_dir
        is a case_dir a prior oed_run_code_mod_candidate compiled into — with
        new coefficients, no recompile. Costs 1 budget unit. Copies
        base_case_dir, writes `parameters` into the model's coefficients (the
        turbulence dictionary, or the case's source-term dictionary), runs the
        case. Call oed_score_candidate on the returned case_dir next."""
        if _study_mode_value() == "surrogate":
            return {
                "ok": False,
                "error": (
                    "oed_run_experiment_candidate re-runs a compiled solver model with new "
                    "coefficients, and this is a surrogate study: its candidates are fitted "
                    "models with nothing compiled to re-run. Submit the change as a code_mod "
                    "candidate whose plan states exactly what differs from its parent (for a "
                    "hyper-parameter change, which values), so the build agent retrains it."
                ),
            }
        disc_dir = _oed_disc_dir()
        variant_name = _safe_variant_slug(variant_name, "candidate")
        candidate_dir = disc_dir / f"cand_{variant_name}"
        src = Path(base_case_dir).expanduser().resolve()
        if not src.is_dir():
            return {"ok": False, "error": f"base_case_dir not found: {base_case_dir}"}
        history = _read_json(disc_dir / "history.json") or []
        allowed_parents = {
            str(Path(str(entry.get("case_dir", ""))).resolve())
            for entry in history
            if isinstance(entry, dict)
            and entry.get("action_type") in {"code_mod", "experiment"}
            and entry.get("execution_ok")
            and entry.get("valid_case")
            and entry.get("case_dir")
        }
        if str(src) not in allowed_parents:
            return {
                "ok": False,
                "error": (
                    "base_case_dir is not a valid scored parent in this search history. Use one "
                    "of valid_parents (scored, successfully run candidates)."
                    if allowed_parents else
                    "base_case_dir is not a valid scored parent: no candidate has been scored "
                    "successfully yet, so there is nothing to run an experiment from. Build and "
                    "score a candidate first."
                ),
                "valid_parents": sorted(allowed_parents)[:15],
            }
        if not parameters:
            return {"ok": False, "error": "Coefficient experiment has no parameter overrides."}
        invalid_parameters = [
            str(key)
            for key, value in parameters.items()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key))
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ]
        if invalid_parameters:
            return {
                "ok": False,
                "error": "Coefficient names must be identifiers and values must be finite numbers.",
                "invalid_parameters": invalid_parameters,
            }
        # The parent must actually READ every coefficient being set.
        #
        # The `remaining` guard further down cannot catch this: when a name is
        # absent from the coeffs dictionary `_set_model_coefficients` appends
        # it and reports it written, which is correct for a coefficient the
        # model reads through lookupOrAddToDict with a default (it legitimately
        # may not be in the dict yet) but indistinguishable from a name the
        # model never reads at all. So `remaining` empties either way and the
        # refusal is unreachable.
        #
        # A misnamed coefficient -- C_bradshaw for bBradshaw, the underscore
        # variant this file has already seen with C_cr for Ccr -- then writes a
        # key OpenFOAM ignores, and the case runs to convergence bit-identical
        # to its parent. That costs a full evaluation, and it is worse than
        # wasted: `no_op` compares against the BASELINE, not the parent, so the
        # clone enters history with the parent's score and is booked as a
        # non-improving refinement, charging a real `stalled` against a chain
        # that did nothing wrong.
        #
        # Only enforced when the parent exposes something. `_runtime_coefficients`
        # returns [] for a case with no customModels tree, and refusing there
        # would block legitimate work on a parent this cannot introspect.
        exposed = set(_runtime_coefficients(src))
        unknown = sorted(k for k in parameters if k not in exposed)
        if exposed and unknown:
            return {
                "ok": False,
                "error": (
                    "These coefficient names are not read by the compiled parent model, so "
                    "setting them would rerun an unchanged clone of it at full cost. Use one "
                    "of the names the model actually exposes, or make this a code_mod."
                ),
                "unknown_parameters": unknown,
                "exposed_coefficients": sorted(exposed),
            }
        case_dir = candidate_dir / "case"
        if case_dir.exists():
            shutil.rmtree(case_dir)
        _copy_case_inputs(src, case_dir)

        remaining = {str(k): v for k, v in parameters.items()}
        patched: Dict[str, List[str]] = {}
        constant_dir = case_dir / "constant"
        for file_path in sorted(p for p in constant_dir.rglob("*") if p.is_file()):
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            original = text
            for key, value in list(remaining.items()):
                pattern = rf"(^|\n)(\s*){re.escape(key)}\s+([^;]+);"
                text, count = re.subn(pattern, rf"\1\2{key} {value};", text)
                if count:
                    patched.setdefault(key, []).append(str(file_path.relative_to(case_dir)))
                    remaining.pop(key, None)
            if text != original:
                file_path.write_text(text, encoding="utf-8")
        if remaining:
            # Not present as plain text anywhere in constant/ — so these are
            # model coefficients, which live in the runtime-only <Model>Coeffs
            # sub-dictionary. Write them there rather than refusing.
            coeff_written = _set_model_coefficients(
                case_dir, {k: remaining[k] for k in list(remaining)}
            )
            for key, rel in coeff_written.items():
                patched.setdefault(key, []).append(rel)
                remaining.pop(key, None)
        if remaining:
            return {
                "ok": False,
                "candidate_dir": str(candidate_dir),
                "case_dir": str(case_dir),
                "error": "One or more coefficient names were not found; refusing to run an unchanged clone.",
                "missing_parameters": sorted(remaining),
                "patched": patched,
            }

        output_path = candidate_dir / "run_result.json"
        # Same shared "oed_candidates" group as the code-mod path: a batch
        # mixes both kinds, and they compete for the same cores and memory.
        proc = coordinator.run_case(
            "oed_candidates",
            lambda: _run_script(
                [
                    "scripts/foam_run_simple.py",
                    "--base-case", str(case_dir),
                    "--output-dir", str(case_dir),
                    "--output", str(output_path),
                    "--timeout", "21600",
                ],
                timeout=22000,
                env=_foamagent_env(settings.openfoam_path),
            ),
        )
        result = _read_json(output_path) or {}
        ok = proc.returncode == 0 and str(result.get("status", "")).lower() in ("success", "ok")
        return {
            "ok": ok,
            "candidate_dir": str(candidate_dir),
            "case_dir": str(case_dir),
            "run_status": result.get("status", ""),
            "patched": patched,
            "stderr_tail": ((result.get("stderr_tail") or "") + proc.stderr[-1000:]) if not ok else "",
        }

    def oed_final_test() -> dict:
        """Score the search's best candidate on the test set, once. Call it when
        the search is over (oed_record_candidate_results says search_complete,
        or the budget is spent), and only in a study scored on a validation
        split -- one whose candidates leave pipeline/train.sh and predict.sh.

        During the search every candidate was scored on a validation split of
        the training data, never on the test set. This picks the candidate
        with the best validation score, re-runs its train.sh for every seed on
        the full training data (the evaluation sets hidden while it trains),
        runs its predict.sh on the test inputs, timed by the framework, and
        scores the result with the study's scorer: the study's one test score.
        If the best candidate's scripts fail to run, the next best is tried, up
        to three; a test score is computed for one candidate only.

        Takes a long time (it trains every seed again). Call it once: a second
        call returns the recorded result, and no candidate can be proposed
        afterwards. The result is in <study>/final_test/result.json, with the
        scorer's full output beside it, and is what the report states.
        """
        validation = _validation_scoring()
        if not validation:
            return {"ok": False, "error": (
                "This study is not scored on a validation split, so there is no separate final "
                "test: its candidates' scores are already the study's result.")}
        final_dir = out_dir / "final_test"
        result_path = final_dir / "result.json"
        done = _read_json(result_path)
        if done:
            return {"ok": True, "already_done": True, **done}
        disc_dir = _oed_disc_dir()
        # Only when the search is over, as this docstring says and as the
        # search's own stopping rule decides. Unchecked, a manager ran it at
        # 202 of 500 candidates with no candidate at PROCEED, which closed the
        # search for good (airfrans_codex_20261009, 2026-10-16).
        status = _read_json(disc_dir / "search_status.json") or {}
        if not (status.get("search_complete") or status.get("budget_exhausted")):
            return {"ok": False, "error": (
                f"The search is not over (search_complete false, {status.get('budget_used')} of "
                f"{status.get('budget_total')} used), and the final test closes it for good: no "
                "candidate can be proposed after it. Keep proposing and recording candidates until "
                "oed_record_candidate_results says search_complete or the budget is spent.")}
        history = _read_json(disc_dir / "history.json") or []
        best: Dict[str, Dict[str, Any]] = {}
        for h in history:
            score = h.get("score") or {}
            value = score.get("value")
            folder = h.get("candidate_dir") or h.get("case_dir")
            if not (h.get("valid_case") and isinstance(value, (int, float)) and math.isfinite(value) and folder):
                continue
            if h.get("screened_only"):
                continue  # scored on its screening seeds only
            best[str(folder)] = {"candidate_dir": str(folder), "value": float(value),
                                 "direction": str(score.get("direction") or "min"),
                                 "metric": score.get("metric"), "status": h.get("status")}
        ranked = sorted(best.values(), key=lambda r: r["value"] if r["direction"] == "min" else -r["value"])
        if not ranked:
            return {"ok": False, "error": "No candidate has a valid validation score, so there is nothing to test."}

        bound = _read_json(disc_dir / "bound_comparators.json") or {}
        specs = _metric_specs(disc_dir)
        contract = _read_json(disc_dir / "objective_contract.json") or {}
        ref_files = [Path(p) for p in (contract.get("reference_files") or []) if Path(p).is_file()]
        config = _read_json(disc_dir / "search_config.json") or {}
        final_dir.mkdir(parents=True, exist_ok=True)
        attempts: List[Dict[str, Any]] = []
        outcome: Dict[str, Any] = {}
        for pick in ranked[:3]:
            cand = Path(pick["candidate_dir"])
            work = cand / "final_test"
            print(f"[oed] final test: re-training {cand.name} (validation "
                  f"{pick['metric']} = {pick['value']:.6g}) on the full training data", flush=True)
            run = _run_candidate_pipeline(
                cand, validation, train=True, manifest=validation["final_manifest"],
                out=work / "predictions", models=work / "models")
            attempt = {"candidate": cand.name, "validation": pick,
                       **{k: run.get(k) for k in ("ok", "errors", "seed_copies", "training")},
                       "predict_seconds": [(r.get("seed"), r.get("set"), r.get("seconds"))
                                           for r in ((run.get("prediction") or {}).get("runs") or [])]}
            attempts.append(attempt)
            if not run.get("ok"):
                print(f"[oed] final test: {cand.name}'s pipeline did not run: "
                      f"{'; '.join(run.get('errors') or [])[:400]}", flush=True)
                continue
            copied = _models_copied_not_trained(cand, work / "models")
            if copied:
                attempt["ok"] = False
                attempt["not_retrained"] = copied
                print(f"[oed] final test: {cand.name} was not re-trained on the full training data: "
                      f"{'; '.join(copied[:3])}", flush=True)
                continue
            mv = _oedx.compute_metric_vector(
                case_dir=work, bound_comparators=bound,
                reference_file=(_reference_data_file(ref_files) if ref_files else cand),
                metric_specs=specs, output_dir=final_dir / "scorer_output",
            ) if _oedx is not None else {}
            metrics = (mv or {}).get("metrics") or {}
            primary = pick["metric"]
            value = metrics.get(primary)
            target_value = config.get("target_value")
            target_met = None
            if isinstance(value, (int, float)) and isinstance(target_value, (int, float)):
                target_met = value < target_value if pick["direction"] == "min" else value > target_value
            outcome = {
                "candidate": cand.name, "candidate_dir": str(cand),
                "validation_score": pick,
                "test_metric": primary, "test_value": value, "test_metrics": metrics,
                "test_errors": (mv or {}).get("errors") or {},
                "target_value": target_value, "target_met_on_test": target_met,
                "baseline_test_value": (bound.get(primary) or {}).get("selftest_value"),
                "scorer_output": str(final_dir / "scorer_output"),
                "predictions": str(work / "predictions"),
            }
            break
        result = {"ok": bool(outcome), **outcome, "attempts": attempts,
                  "rule": ("The test set was used once, here. Every candidate was trained, compared and "
                           "selected on a validation split of the training data; the selected one was "
                           "re-trained on the full training data and scored on the test set.")}
        if not outcome:
            result["error"] = "None of the best candidates' pipelines ran to completion; no test score."
        _write_json(result_path, result)
        return result

    def oed_candidate_status(candidate_dir: str) -> dict:
        """Where one candidate stands, read from its folder: whether its build
        finished, what it left, whether it has been scored, and any standing
        verdict -- with the next step.

        Use it to pick a candidate up after a restart, or to find one that was
        built but never scored. To score such a candidate, give the
        oed-candidate-runner a task to score that existing candidate_dir; it
        calls oed_score_candidate with the case_dir reported here."""
        disc_dir = _oed_disc_dir()
        candidate_path = Path(candidate_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)
        if not candidate_path.is_dir():
            return {"ok": False, "error": f"No such candidate directory: {candidate_path}"}
        surrogate = _study_mode_value() == "surrogate"
        invocation = _read_json(candidate_path / "candidate_invocation.json") or {}
        result = (_read_json(candidate_path / "agentic_result.json")
                  or _read_json(candidate_path / "run_result.json") or {})
        record = _read_json(candidate_path / "candidate_record.json") or {}
        standing = _read_json(candidate_path / "unclean_finish_diagnosis.json") or {}
        attempts = _read_json(candidate_path / "candidate_attempts.json") or {}
        started = (candidate_path / "agentic_trajectory.log").is_file()
        clean = bool(result) and not _build_finished_uncleanly(result)
        scored = isinstance(record.get("score"), dict)
        out: Dict[str, Any] = {
            "ok": True,
            "candidate_dir": str(candidate_path),
            "variant_name": invocation.get("variant_name") or candidate_path.name.removeprefix("cand_"),
            "hypothesis": str(invocation.get("hypothesis") or "")[:600],
            "build": (result.get("status") if result
                      else "stopped before writing a result" if started else "not started"),
            "finished_cleanly": clean,
            "aborted_reason": result.get("aborted_reason", ""),
            "case_dir": result.get("case_dir", ""),
            "scored": scored,
            "score": record.get("score"),
            "score_error": record.get("score_error"),
            "unclean_finish_verdict": standing.get("verdict"),
            "model_is_complete": standing.get("model_is_complete"),
            "extensions_used": int(attempts.get("extensions_used", 0) or 0),
            "repair_attempts_used": int(record.get("repair_attempts", 0) or 0),
        }
        if surrogate:
            files, declared = _submission_files(candidate_path, result)
            out["prediction_files_to_score"] = len(files)
            out["prediction_files_declared_by_agent"] = declared
        if scored:
            out["next_step"] = "Scored; record it with oed_record_candidate_results if it is not recorded yet."
        elif clean or standing.get("verdict") == "complete":
            out["next_step"] = (
                "Built but not scored: oed_run_evaluation_cases(candidate_dir, case_dir), then "
                "oed_score_candidate with this candidate_dir and case_dir. The manager does this "
                "by giving the oed-candidate-runner a task to score this existing candidate."
            )
        elif started or result:
            out["next_step"] = (
                "The build did not finish cleanly. Call oed_run_code_mod_candidate with this "
                "variant_name and an empty hypothesis to get its diagnosis, then act on the verdict."
            )
        return out

    def oed_diagnose_candidate(candidate_dir: str) -> dict:
        """Why did this candidate produce no score, and is it worth another try?

        Call this whenever oed_score_candidate returns a null score, BEFORE
        recording the candidate as failed. It reads what is actually on disk —
        the build result, every graded case's own failure reason or the
        prediction files and what the scoring wrapper said, the tail of a log
        that failed, the build agent's last moves — and reports the cause,
        whether a bounded change would plausibly fix it, and the concrete steps.

        `alters_graded_setup` is the field that decides what you may do next. A
        repair that changes the mesh, boundary conditions, physics, endTime or
        the closure under test — or, in a fitted-model study, the data split,
        the metric, the scorer or the model under test — is not a repair, it is
        a different experiment, and applying it would make this candidate's
        score incomparable with every other one. Never carry out such steps:
        record the candidate as failed and say why.

        When `repairable` is true and `alters_graded_setup` is false, you may
        carry out `repair_steps` yourself with the file and shell tools, then
        re-run what produced the result (oed_run_evaluation_cases, in a study
        that has evaluation cases) and oed_score_candidate. Two attempts,
        no more — after that record the null score and move to a different
        mechanism. Grinding a broken closure costs budget a new one could use.
        """
        disc_dir = _oed_disc_dir()
        candidate_path = Path(candidate_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)
        if not candidate_path.is_dir():
            return {"ok": False, "error": f"No such candidate directory: {candidate_path}"}

        record = _read_json(candidate_path / "candidate_record.json") or {}
        execution_doc = (
            _read_json(candidate_path / "agentic_result.json")
            or _read_json(candidate_path / "run_result.json")
            or {}
        )
        attempts = int(record.get("repair_attempts", 0) or 0)
        existing = record.get("failure_diagnosis")
        # A saved diagnosis is reused only while the evidence it was made from
        # is unchanged. It used to be reused whenever one existed, so a verdict
        # from an earlier, wrong prompt -- "not a valid CFD model, not
        # repairable" for a fitted model that had simply never been scored, on
        # malmo_gptoss120b_bedrock_20260913b -- outlived both the fix and the
        # candidate's own later changes.
        current_sha = _evidence_sha(_null_score_evidence(
            candidate_path, execution_doc, str(record.get("score_error", "") or "")))
        if (isinstance(existing, dict) and existing.get("ok")
                and existing.get("evidence_sha") == current_sha):
            diagnosis = existing
        else:
            try:
                diagnosis = _diagnose_null_score(
                    candidate_path, execution_doc,
                    str(record.get("score_error", "") or ""), settings
                )
            except Exception as exc:
                return {
                    "ok": False,
                    "error": f"diagnosis raised {type(exc).__name__}: {exc}",
                    "next_step": "Record the null score with what you can see and move on.",
                }

        record["failure_diagnosis"] = diagnosis
        record["repair_attempts"] = attempts
        _write_json(candidate_path / "candidate_record.json", record)

        budget_left = max(0, _OED_REPAIR_ATTEMPTS - attempts)
        may_repair = bool(
            diagnosis.get("repairable")
            and not diagnosis.get("alters_graded_setup")
            and budget_left > 0
        )
        if diagnosis.get("alters_graded_setup"):
            advice = (
                "DO NOT repair. The proposed change would alter something the benchmark "
                "grades on, which would make this candidate incomparable with the rest. "
                "Record it as failed with the cause above."
            )
        elif not diagnosis.get("repairable"):
            advice = (
                "Not repairable — record the null score with the cause above and spend "
                "the budget on a different mechanism."
            )
        elif budget_left <= 0:
            advice = (
                f"Repair budget spent ({attempts}/{_OED_REPAIR_ATTEMPTS} attempts). "
                "Record the null score and move on."
            )
        else:
            advice = (
                f"Repairable, and {budget_left} of {_OED_REPAIR_ATTEMPTS} attempts remain. "
                "Carry out repair_steps with the file and shell tools, then call "
                "oed_run_evaluation_cases and oed_score_candidate again. Call this tool "
                "again afterwards if it still scores null."
            )
        return {
            "ok": True,
            "candidate_dir": str(candidate_path),
            "diagnosis": diagnosis,
            "repair_attempts_used": attempts,
            "repair_attempts_remaining": budget_left,
            "may_repair": may_repair,
            "next_step": advice,
        }

    def oed_note_repair_attempt(candidate_dir: str, what_was_changed: str) -> dict:
        """Record that you just carried out a repair on a null-scoring candidate.

        Call this immediately after making the change and BEFORE re-running the
        evaluation, so the attempt is counted even if the re-run dies. Without
        it the two-attempt budget is unenforceable — a crash mid-repair would
        reset the count and the search could grind one broken candidate
        indefinitely.
        """
        disc_dir = _oed_disc_dir()
        candidate_path = Path(candidate_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)
        record = _read_json(candidate_path / "candidate_record.json") or {}
        attempts = int(record.get("repair_attempts", 0) or 0) + 1
        log = list(record.get("repair_log") or [])
        log.append({"attempt": attempts, "change": str(what_was_changed)[:2000]})
        record["repair_attempts"] = attempts
        record["repair_log"] = log
        _write_json(candidate_path / "candidate_record.json", record)
        return {
            "ok": True,
            "repair_attempts_used": attempts,
            "repair_attempts_remaining": max(0, _OED_REPAIR_ATTEMPTS - attempts),
            "next_step": (
                "Re-run oed_run_evaluation_cases then oed_score_candidate."
                if attempts < _OED_REPAIR_ATTEMPTS
                else "This was the last attempt — if it still scores null, record it and move on."
            ),
        }

    def oed_score_candidate(
        candidate_dir: str, case_dir: str, action_type: str, variant_name: str,
        model_description: str, target_family: str = "",
        case_dirs: Optional[List[str]] = None,
        score_at_time: Optional[float] = None,
    ) -> dict:
        """Score one finished OED candidate against the study's baseline and
        write candidate_record.json into candidate_dir — the exact file
        oed_record_candidate_results reads back, so nothing about the score
        needs to be retyped or transcribed anywhere. Call this right after
        oed_run_code_mod_candidate or oed_run_experiment_candidate finishes,
        then just report the candidate_dir back in your final message.

        ``score_at_time`` scores the case at a time you choose instead of the
        study's baseline final time. Leave it unset and nothing changes.

        Reach for it when a record's ``run_window`` reports
        ``scored_field_is_inherited``. A candidate agent may restart from the
        starter's converged field rather than solving cold, and the score is
        otherwise pinned to the baseline's final time — which in that case is
        the field the candidate was handed, not the one it produced, so the
        result reads as exactly baseline whatever the closure does. Passing the
        case's own latest solved time scores what it actually computed.

        Whether that number is the fair one is yours to judge, not this tool's:
        a warm-started candidate and a cold-solved baseline are not the same
        protocol, and for some closures that matters and for others it does
        not. This only makes the number reachable. Re-running cold remains the
        stricter option and is still available.

        ``case_dirs`` scores a candidate on a SET of cases instead of one:
        pass the list oed_run_evaluation_cases returned, and the candidate's
        score becomes the mean of the per-case scores. Use it whenever the
        study declares evaluation_cases; leave it out for a single-case study
        and behaviour is exactly as before.

        The mean is over cases the study declared, and a candidate that
        failed to produce a score on any one of them is NOT quietly averaged
        over the rest — a mean of six cases is not comparable with a mean of
        eight, and an archive that mixes the two ranks a candidate for having
        crashed on the hard cases.

        Refuses outright when a standing unclean-finish diagnosis says this
        candidate's model is not complete. That is not a rule imposed from
        outside: it is the diagnosing model's own judgement, made from the
        model source and the case dictionary, taking effect instead of being
        offered as advice. Repair or extend the candidate first — either one
        clears the verdict, because a fresh attempt is judged on its own
        evidence."""
        disc_dir = _oed_disc_dir()
        candidate_path_guard = Path(candidate_dir).expanduser().resolve()
        standing = _read_json(candidate_path_guard / "unclean_finish_diagnosis.json") or {}
        incomplete_refusal: Dict[str, Any] = {}
        if standing.get("ok") and standing.get("model_is_complete") is False:
            # The precise failure this exists for: on run closure_20260826_codex
            # six candidates whose build agent died mid-fit each scored
            # ~0.1136009, bit-identical to the unmodified baseline, because the
            # coefficient being fitted never reached the case dictionary and the
            # closure ran at its class defaults. execution_ok was True and the
            # score was real, so no existing gate looked at them, and the
            # archive recorded six experiments that had never run.
            incomplete_refusal = {
                "ok": False,
                "error": (
                    "Refusing to score: the diagnosis of this candidate's unclean "
                    "finish found its model incomplete, so it would run at its class "
                    "defaults and score as the unmodified baseline while being "
                    "recorded as a real experiment."
                ),
                "cause": standing.get("cause", ""),
                "verdict": standing.get("verdict", ""),
                "repair_steps": standing.get("repair_steps", []),
                "extra_seconds_needed": standing.get("extra_seconds_needed", 0),
                "next_step": (
                    "Act on the verdict first: oed_apply_repair for 'repair', "
                    "oed_extend_candidate for 'extend'. Either clears this and the "
                    "next attempt is judged on its own evidence. If the verdict is "
                    "'abandon' or the budgets are spent, record the candidate null "
                    "with this cause rather than scoring it."
                ),
            }
            # A fitted model whose build stopped may still have written a
            # complete prediction set before it did; the study's scorer is
            # asked about that below, and the refusal stands only if it finds
            # none (see "a build stopped before it finished" below).
            if _study_mode_value() != "surrogate" or _validation_scoring():
                return incomplete_refusal
        bound = _read_json(disc_dir / "bound_comparators.json") or {}
        contract = _read_json(disc_dir / "objective_contract.json") or {}
        baseline = _read_json(disc_dir / "baseline_score.json") or {}
        config = _read_json(disc_dir / "search_config.json") or {}
        specs = _metric_specs(disc_dir)
        ref_files = [Path(p) for p in (contract.get("reference_files") or []) if Path(p).is_file()]

        if action_type not in {"code_mod", "experiment"}:
            return {"ok": False, "error": f"Unsupported candidate action_type: {action_type!r}"}
        candidate_path = Path(candidate_dir).expanduser().resolve()
        case_path = Path(case_dir).expanduser().resolve()
        if candidate_path.parent != disc_dir.resolve() or not candidate_path.name.startswith("cand_"):
            return _not_a_candidate_dir(disc_dir)

        execution_doc = _read_json(
            candidate_path / ("agentic_result.json" if action_type == "code_mod" else "run_result.json")
        ) or {}
        recorded_case = Path(str(execution_doc.get("case_dir", ""))).expanduser().resolve()
        try:
            recorded_case.relative_to(candidate_path)
        except ValueError:
            return {"ok": False, "error": "Execution result points outside its candidate directory."}
        if recorded_case != case_path:
            return {
                "ok": False,
                "error": "case_dir does not match the authoritative execution result.",
                "expected_case_dir": str(recorded_case),
            }
        execution_ok = _run_succeeded(execution_doc)
        surrogate = _study_mode_value() == "surrogate"
        validation = _validation_scoring() if surrogate else {}
        if action_type == "code_mod" and surrogate and validation:
            # Scored on the scripts and trained seeds it left, which the
            # framework runs itself (cfd_langgraph.pipeline_contract).
            execution_ok = execution_ok and not _pipeline_missing(candidate_path, validation)
        elif action_type == "code_mod" and surrogate:
            # A fitted model has no library to compile and no solver to
            # converge. What it must have produced is fresh predictions --
            # surrogate_agentic's own gate, read from its own result.
            execution_ok = execution_ok and bool(execution_doc.get("produced_predictions"))
        elif action_type == "code_mod":
            execution_ok = execution_ok and bool(execution_doc.get("compile_ok")) and bool(execution_doc.get("converged"))
        if (not execution_ok and action_type == "code_mod" and standing.get("ok")
                and standing.get("model_is_complete") is True
                and str(standing.get("verdict") or "").strip().lower() == "complete"):
            # The build was stopped before it could report success -- killed at
            # its limit, or out of turns -- and the diagnosis read what it left
            # and found the model finished. Its own result had no way to say so.
            if surrogate and validation:
                execution_ok = not _pipeline_missing(candidate_path, validation)
            elif surrogate:
                execution_ok = bool(_submission_files(candidate_path, execution_doc)[0])
            else:
                execution_ok = bool(execution_doc.get("compile_ok")) and bool(execution_doc.get("converged"))

        # The graded cases outrank the build's own smoke run.
        #
        # `converged` above describes ONE run the code-mod agent made on the
        # starter geometry while developing the model. The evaluation is a
        # different, larger question: did this closure solve the 32 cases the
        # study is actually scored on. Gating the score on the smoke run threw
        # away candidates that answered yes.
        #
        # Measured on run closure_20260826_codex: cdomega_f1_taper_045_065
        # failed its smoke run, solved all 32 declared cases, and was recorded
        # FAILED with a null score. Scored by hand with the study's own bound
        # comparator it is 0.108830 -- a 4.20% improvement on baseline and the
        # best model the search produced. sst_prod_surface_an04_bn04 (0.3099)
        # and sst_nonlinear_rs_weak_nn (5.2e52) were discarded the same way and
        # genuinely were bad, which is the point: let the SCORE say so, on the
        # cases that count, instead of a proxy deciding in advance.
        #
        # Deliberately narrow. It requires every declared case to have run AND
        # succeeded -- a partial set stays a failure, because a mean over a
        # subset is not this study's metric.
        evaluation_rescue = ""
        early_diagnosis: Optional[Dict[str, Any]] = None
        if not execution_ok and action_type == "code_mod" and not surrogate:
            # Whether the graded cases outweigh a failed trial run is a
            # judgement, so it is the model's to make, not a rule's.
            #
            # This was `succeeded == declared`, which is the wrong shape twice
            # over: it says "discard" for 31 of 32 without ever asking why one
            # case failed, and "score it" for 32 of 32 even if all 32 quietly
            # diverged. Neither is a count question. The model is given every
            # case's own failure reason and the tail of a log that failed, and
            # answers whether a score over those cases should be trusted.
            #
            # It is only consulted when the deterministic path has already
            # decided there is no score, so the cost is bounded to failures,
            # and it can only ever turn a refusal into an attempt -- the
            # metric's own invariant below still refuses a mean over a partial
            # set no matter what this says.
            try:
                early_diagnosis = _diagnose_null_score(
                    candidate_path, execution_doc, "", settings
                )
            except Exception as exc:
                # Diagnosis is an aid, never a gate. An exception escaping here
                # would tear down the whole scoring step and lose a candidate
                # that had already cost an hour of compute -- the fourth time
                # this class of bug has ended a step in this file, after
                # grep_files, _run_script and the evaluation timeout.
                early_diagnosis = None
                print(f"[oed] diagnosis unavailable ({type(exc).__name__}: {exc}); "
                      "recording the failure as-is.", flush=True)
            if early_diagnosis and early_diagnosis.get("score_anyway"):
                execution_ok = True
                evaluation_rescue = str(early_diagnosis.get("cause") or "")[:600]
                print(
                    f"[oed] {candidate_path.name}: the build's trial run failed, but the "
                    f"graded cases were judged sound — scoring anyway. "
                    f"{str(early_diagnosis.get('cause'))[:160]}",
                    flush=True,
                )

        score_value: Optional[float] = None
        metric_name = ""
        metric_vector: Dict[str, Any] = {}
        score_error = ""
        score_direction = str(baseline.get("direction", "min"))
        # Which cases this candidate's score is computed over. A study that
        # declared evaluation_cases scores the whole declared set and reports
        # their mean; every other study scores the candidate's own case, as
        # before.
        declared_cases = _evaluation_cases(disc_dir)
        scored_paths: List[Path] = [case_path]
        multi_case = False
        if declared_cases and not case_dirs:
            # Both coverage guards below live inside `if case_dirs` / `if
            # multi_case`, so omitting case_dirs entirely skipped every check
            # and scored the candidate's own single case against a mean
            # baseline. Measured on closure_20260906_codex, which declares 32
            # cases: qcr2000_cq_010 and wall_echo_scale_15 were recorded at
            # +84.37% and +85.15% with cost 1, evaluation_cases_scored null and
            # no per-case scores. Their "score" 0.017758713958434088 is
            # bit-identical to CBFS alone from a sibling candidate -- one case
            # divided by a 32-case baseline of 0.1136. Both entered the archive
            # as the best results in the study, four times better than anything
            # the benchmark's public leaderboard has ever recorded.
            #
            # A missing case_dirs is not a request to score one case; in a
            # multi-case study it is an incomplete evaluation, and the honest
            # answer is to refuse it rather than to return a number that cannot
            # mean what it appears to mean.
            return {
                "ok": False,
                "error": (
                    f"This study declares {len(declared_cases)} evaluation cases, so a "
                    "candidate must be scored over all of them. No case_dirs were given, "
                    "which would score this candidate's own case alone and compare it "
                    "against a mean baseline. Run oed_run_evaluation_cases first and pass "
                    "the case_dirs it returns."
                ),
                "declared": [c.name for c in declared_cases],
            }
        if case_dirs:
            resolved = [Path(str(c)).expanduser().resolve() for c in case_dirs]
            missing_dirs = [str(c) for c in resolved if not c.is_dir()]
            if missing_dirs:
                return {"ok": False, "error": "Some case_dirs do not exist.", "missing": missing_dirs}
            outside = [str(c) for c in resolved if candidate_path not in c.parents]
            if outside:
                # Scoring a directory outside the candidate is how one
                # candidate ends up scored on another's fields, or on the
                # pristine declared case rather than its own replica.
                return {
                    "ok": False,
                    "error": "Every case_dir must live inside the candidate directory.",
                    "outside": outside,
                }
            scored_paths = resolved
            multi_case = True
            if declared_cases and len(resolved) != len(declared_cases):
                # A mean over a subset is not comparable with a mean over the
                # full set, and the archive has no way to tell them apart once
                # it is a single number.
                return {
                    "ok": False,
                    "error": (
                        f"This study declares {len(declared_cases)} evaluation cases but "
                        f"{len(resolved)} were scored. A partial mean is not comparable with "
                        "a full one; re-run the missing cases or record this candidate as failed."
                    ),
                    "declared": [c.name for c in declared_cases],
                    "received": [c.name for c in resolved],
                }

        # The baseline and the candidate must cover the same cases. Checked
        # here as well as at setup because a study can be resumed against a
        # baseline_score.json written before evaluation_cases were declared,
        # and comparing a 32-case mean with a one-case baseline produces a
        # confident, entirely fictitious improvement number.
        if multi_case:
            baseline_cases_scored = baseline.get("evaluation_cases_scored")
            if not isinstance(baseline_cases_scored, int) or baseline_cases_scored != len(scored_paths):
                return {
                    "ok": False,
                    "error": (
                        f"This candidate is scored over {len(scored_paths)} cases but the study's "
                        f"baseline covers {baseline_cases_scored if baseline_cases_scored else 1}. "
                        "A mean over one case set cannot be compared with a mean over another — "
                        "re-run oed_setup_search with the same evaluation_cases so the baseline "
                        "is measured over them too."
                    ),
                    "baseline_cases_scored": baseline_cases_scored,
                    "candidate_cases_scored": len(scored_paths),
                }

        # A fitted model is scored on the prediction files it submitted, not on
        # whatever else is in its predictions folder -- see _stage_submission.
        submission_files: List[Path] = []
        submission_declared = False
        scoring_dir_for: Dict[Path, Path] = {}
        pipeline_doc: Dict[str, Any] = {}
        seeds_scored: List[int] = []
        screening: Dict[str, Any] = {}
        if surrogate and action_type == "code_mod" and execution_ok and validation:
            # The framework runs the candidate's predict.sh for every seed and
            # set, times it and writes the timing files, and rejects seeds that
            # are copies of each other; those files, not the candidate's own,
            # are scored, on the validation split.
            #
            # A candidate is first scored on its screening seeds (the ones it
            # trained). Only one whose score comes within the screening margin
            # of the best full-seed score has its other seeds trained by the
            # framework, in parallel, and is scored on all of them; the rest are
            # recorded on the screening seeds and never picked for the test.
            from cfd_langgraph import pipeline_contract as _pc

            full_spec = _pc.load_spec(validation["spec_path"])
            all_seeds = [int(s) for s in full_spec.get("seeds") or []]
            screen = _pc.screen_seeds(full_spec)
            seeds_scored = all_seeds
            def screen_value_of(cand: Path, seeds: List[int]) -> Optional[float]:
                """``cand``'s score on ``seeds`` alone, from its own trained models."""
                doc = _run_candidate_pipeline(
                    cand, validation, seeds=seeds,
                    out=cand / "framework_scored" / "screening_reference" / "predictions")
                if not (doc.get("ok") and _oedx is not None and bound):
                    return None
                try:
                    mv = _oedx.compute_metric_vector(
                        case_dir=Path(doc["case_dir"]), bound_comparators=bound,
                        reference_file=(_reference_data_file(ref_files) if ref_files else cand),
                        output_dir=validation["scores"] / cand.name / "screening_reference",
                        scorer_view=validation.get("scorer_view"), metric_specs=specs,
                        baseline_final_time=score_at_time)
                    raw = (mv.get("metrics") or {}).get(str(baseline.get("metric", "")))
                    return float(raw) if raw is not None and math.isfinite(float(raw)) else None
                except Exception:  # noqa: BLE001
                    return None

            if len(screen) < len(all_seeds):
                pipeline_doc = _run_candidate_pipeline(candidate_path, validation, seeds=screen)
                screen_value: Optional[float] = None
                if pipeline_doc.get("ok") and _oedx is not None and bound:
                    try:
                        screen_mv = _oedx.compute_metric_vector(
                            case_dir=Path(pipeline_doc["case_dir"]), bound_comparators=bound,
                            reference_file=(_reference_data_file(ref_files) if ref_files else candidate_path),
                            output_dir=validation["scores"] / candidate_path.name / "screening",
                            scorer_view=validation.get("scorer_view"), metric_specs=specs,
                            baseline_final_time=score_at_time)
                        raw = (screen_mv.get("metrics") or {}).get(str(baseline.get("metric", "")))
                        screen_value = float(raw) if raw is not None and math.isfinite(float(raw)) else None
                    except Exception as exc:  # noqa: BLE001
                        print(f"[oed] {candidate_path.name}: screening score failed ({exc}); "
                              "training its other seeds to score it in full", flush=True)
                best_full: Optional[float] = None
                best_dir: Optional[Path] = None
                for h in _read_json(disc_dir / "history.json") or []:
                    v = (h.get("score") or {}).get("value")
                    if (h.get("valid_case") and not h.get("screened_only")
                            and isinstance(v, (int, float)) and math.isfinite(v)):
                        better = best_full is None or (v < best_full if score_direction == "min" else v > best_full)
                        if better:
                            best_full = v
                            folder = h.get("candidate_dir") or h.get("case_dir")
                            best_dir = Path(str(folder)) if folder else None
                # Like with like: the best's score on these same screening seeds,
                # not on all of them. A scorer that charges for missing seeds or
                # rewards averaging more of them puts every screening score
                # outside a margin around an all-seed score: on the AirfRANS
                # rerun a penalty of 2 for fewer than 5 seeds kept 49
                # candidates at exactly 2.0 against a cutoff of 1.954, and 33
                # better than the incumbent on equal seeds were never promoted.
                reference = _screening_reference(best_dir, screen, screen_value_of) if best_dir else None
                compare_to = reference if reference is not None else best_full
                try:
                    margin = float(os.environ.get("CFD_SCIENTIST_SCREEN_MARGIN") or 0.05)
                except ValueError:
                    margin = 0.05
                competitive = (screen_value is None or compare_to is None or (
                    screen_value <= compare_to + margin * abs(compare_to) if score_direction == "min"
                    else screen_value >= compare_to - margin * abs(compare_to)))
                screening = {"seeds": screen, "value": screen_value, "best_full_seed_value": best_full,
                             "best_on_screening_seeds": reference,
                             "margin": margin, "promoted": bool(pipeline_doc.get("ok") and competitive)}
                rest = [s for s in all_seeds if s not in screen]
                if pipeline_doc.get("ok") and competitive:
                    print(f"[oed] {candidate_path.name}: screening seeds {screen} scored {screen_value} "
                          f"(best full-seed {best_full}); training seeds {rest}", flush=True)
                    trained = _run_candidate_pipeline(
                        candidate_path, validation, train=True, seeds=rest, train_in_view=True,
                        models=candidate_path / _pc.PIPELINE_DIR / _pc.MODELS_DIR,
                        out=candidate_path / "framework_scored" / "other_seeds" / "predictions")
                    screening["training"] = trained.get("training")
                    if trained.get("ok"):
                        pipeline_doc = _run_candidate_pipeline(candidate_path, validation)
                    else:
                        screening["error"] = "; ".join(trained.get("errors") or ["no result"])[:1500]
                        seeds_scored = screen
                elif pipeline_doc.get("ok"):
                    print(f"[oed] {candidate_path.name}: screening seeds {screen} scored {screen_value}, "
                          f"not within {margin:.0%} of the best full-seed {best_full}; "
                          "its other seeds are not trained", flush=True)
                    seeds_scored = screen
            else:
                pipeline_doc = _run_candidate_pipeline(candidate_path, validation)
            if pipeline_doc.get("ok"):
                scoring_dir_for[case_path] = Path(pipeline_doc["case_dir"])
                submission_files = sorted(Path(pipeline_doc["case_dir"], "predictions").glob("*"))
            else:
                execution_ok = False
                score_error = ("The framework could not score this candidate's pipeline: "
                               + "; ".join(pipeline_doc.get("errors") or ["no result"])[:1500])
                print(f"[oed] {candidate_path.name}: {score_error[:400]}", flush=True)
        elif surrogate and action_type == "code_mod" and execution_ok:
            submission_files, submission_declared = _submission_files(candidate_path, execution_doc)
            if submission_files:
                try:
                    scoring_dir_for[case_path] = _stage_submission(candidate_path, submission_files)
                except OSError as exc:
                    print(f"[oed] {candidate_path.name}: could not stage its prediction files "
                          f"({exc}); scoring its folder as it is.", flush=True)
        # A build stopped before it finished -- killed at its limit, out of
        # turns, crashed -- may already have written a complete prediction set,
        # and used to score nothing (Qwen PALMO runs: cand_Fourier_Feature_NN
        # killed with ten seed files written; others left complete sets only in
        # scratch/). The newest set it wrote that the study's own scorer accepts
        # is scored, and the record says so: never a clean finish. "Complete" is
        # the scorer's answer, the same contract every candidate is held to.
        unfinished: Dict[str, Any] = {}
        rescued_mv: Optional[Dict[str, Any]] = None
        if (surrogate and not validation and action_type == "code_mod" and not case_dirs
                and (not execution_ok or incomplete_refusal)
                and execution_doc.get("finished_cleanly") is not True
                and _oedx is not None and bound and baseline.get("metric")):
            accepted_suffixes = {Path(str(p)).suffix for h in (_read_json(disc_dir / "history.json") or [])
                                 if isinstance(h, dict) and h.get("valid_case")
                                 for p in (h.get("scored_submission_files") or [])}
            try:
                max_tries = int(os.environ.get("CFD_SCIENTIST_UNFINISHED_SET_TRIES") or 4)
            except ValueError:
                max_tries = 4
            tried: List[Dict[str, Any]] = []
            for files in _unfinished_prediction_sets(candidate_path, execution_doc, accepted_suffixes)[:max_tries]:
                folder = str(files[0].parent)
                try:
                    stage = _stage_submission(candidate_path, files)
                    mv_try = _oedx.compute_metric_vector(
                        case_dir=stage, bound_comparators=bound,
                        reference_file=(_reference_for_case(ref_files, case_path) if ref_files else candidate_path),
                        output_dir=candidate_path / "scorer_output", scorer_view=None,
                        metric_specs=specs, baseline_final_time=score_at_time)
                    raw = (mv_try.get("metrics") or {}).get(str(baseline.get("metric")))
                    accepted = raw is not None and math.isfinite(float(raw))
                except Exception as exc:  # noqa: BLE001
                    tried.append({"folder": folder, "files": len(files), "accepted": False,
                                  "why": f"{type(exc).__name__}: {exc}"[:300]})
                    continue
                tried.append({"folder": folder, "files": len(files), "accepted": accepted})
                if not accepted:
                    continue
                execution_ok, rescued_mv = True, mv_try
                submission_files, submission_declared = files, False
                scoring_dir_for[case_path] = stage
                stopped = (execution_doc.get("aborted_reason") or execution_doc.get("error")
                           or f"status {execution_doc.get('status')}, no closing report")
                unfinished = {
                    "scored_from_unfinished_build": True,
                    "unfinished_build_scored_files": [str(f) for f in files],
                    "unfinished_build_note": (
                        f"NOT A CLEAN FINISH. The build stopped before it finished "
                        f"({str(stopped).strip()[:300]}). Scored on the newest set of files it wrote that "
                        f"the study's scorer accepted as a complete prediction set: {len(files)} file(s) "
                        f"in {folder}. The model on disk may have changed after these were written."),
                    "unfinished_build_sets_tried": tried,
                }
                if incomplete_refusal:
                    unfinished["unfinished_build_diagnosis"] = {
                        k: standing.get(k) for k in ("verdict", "cause", "model_is_complete")}
                print(f"[oed] {candidate_path.name}: build did not finish; scoring the complete "
                      f"prediction set it left in {folder} ({len(files)} files)", flush=True)
                break
            if not unfinished:
                if tried:
                    shutil.rmtree(candidate_path / "scored_submission", ignore_errors=True)
                    print(f"[oed] {candidate_path.name}: build did not finish and the scorer accepted "
                          f"none of the {len(tried)} file set(s) it left", flush=True)
        if incomplete_refusal and not unfinished:
            return incomplete_refusal
        per_case: Dict[str, Any] = {}
        if _oedx is not None and execution_ok and bound and (ref_files or surrogate) and all(p.is_dir() for p in scored_paths):
            try:
                baseline_metric = str(baseline.get("metric", ""))
                values: List[float] = []
                case_metrics: List[Dict[str, Any]] = []
                final_time_per_case = baseline.get("final_time_per_case") or {}
                for path in scored_paths:
                    # A case is scored at the time its own baseline ended (see
                    # oed_setup_search), unless the caller chose a time.
                    case_time = score_at_time
                    if case_time is None and multi_case:
                        case_time = final_time_per_case.get(path.name)
                    # The unfinished-build set was just scored by the same call.
                    mv_one = rescued_mv if rescued_mv is not None else _oedx.compute_metric_vector(
                        case_dir=scoring_dir_for.get(path, path),
                        bound_comparators=bound,
                        reference_file=(_reference_for_case(ref_files, path) if ref_files else candidate_path),
                        # During a validation-split search the scorer's full
                        # output names every stand-in's error, so it is kept
                        # where no candidate can read it.
                        output_dir=(
                            (validation["scores"] / candidate_path.name) if validation
                            else (candidate_path / "scorer_output") if surrogate else None
                        ),
                        scorer_view=validation.get("scorer_view"),
                        metric_specs=specs,
                        # None keeps the per-spec baseline_final_time that has
                        # always applied; a value overrides it for this call
                        # only, and is never written back to the specs.
                        baseline_final_time=case_time,
                    )
                    if path == scored_paths[0]:
                        mv = mv_one
                    one_metrics = mv_one.get("metrics") or {}
                    case_metrics.append(one_metrics)
                    raw = one_metrics.get(baseline_metric)
                    try:
                        parsed = float(raw)
                    except (TypeError, ValueError):
                        parsed = float("nan")
                    per_case[path.name] = parsed if math.isfinite(parsed) else None
                    if math.isfinite(parsed):
                        values.append(parsed)

                metric_vector = mv
                metrics = mv.get("metrics") or {}
                if multi_case:
                    # Every declared case must have produced a value. See the
                    # docstring: a mean over the ones that happened to work
                    # rewards crashing on the hard cases.
                    unscored = [name for name, value in per_case.items() if value is None]
                    if unscored:
                        score_error = (
                            f"metric {baseline_metric!r} produced no value on "
                            f"{len(unscored)} of {len(scored_paths)} evaluation cases "
                            f"({', '.join(sorted(unscored))}); refusing to average over a subset."
                        )
                        metrics = {}
                    elif _copied_study_score(values):
                        score_error = (
                            f"metric {baseline_metric!r} returned exactly {values[0]!r} for every one "
                            f"of the {len(values)} evaluation cases: the bound comparator scores the "
                            "whole study whatever case it is given, so no per-case score is real. "
                            "The study's comparator has to be re-bound to one that scores only the "
                            "case passed as --case (oed_setup_search)."
                        )
                        metrics = {}
                        per_case = {}
                    else:
                        metrics = {**dict(metrics), **_mean_metrics(case_metrics)}
                        metrics[baseline_metric] = sum(values) / len(values)
                # A candidate is only ever compared against the baseline on
                # the SAME metric. Falling back to whatever else the metric
                # vector happens to contain silently compares, say, a
                # velocity L2 norm against a Cf RMSE and reports the
                # magnitude difference as an improvement — a fabricated
                # winner that then gets promoted and written into the paper.
                # A comparator that failed on this one case is real, honest
                # information: report it as unscored and let the manager
                # decide, rather than scoring on a metric the baseline was
                # never measured on.
                if not baseline_metric:
                    score_error = (
                        "baseline_score.json names no metric, so there is nothing to "
                        "compare this candidate against."
                    )
                elif baseline_metric not in metrics:
                    score_error = (
                        f"comparator for the baseline metric {baseline_metric!r} produced no "
                        f"value for this case (available: {sorted(metrics) or 'none'}); refusing "
                        "to score against a different metric."
                    )
                else:
                    metric_name = baseline_metric
                    parsed_value = float(metrics[baseline_metric])
                    if math.isfinite(parsed_value):
                        score_value = parsed_value
                    else:
                        score_error = f"metric {baseline_metric!r} evaluated to a non-finite value."
            except Exception as exc:
                score_error = f"metric evaluation raised {type(exc).__name__}: {exc}"

        # A score read from a field this candidate did not compute is not its
        # result. Scoring pins to the baseline's final time; a candidate whose
        # folder still holds the starter's solved directory at that time, and
        # whose own run went past it without writing there, is scored on the
        # starter's field and reads as exactly baseline whatever its model
        # does. On ph_codex_20260902_1806 iteration 40 ran 0 -> 6000 and was
        # scored on the copied 5000 field (-1.5e-9%), and the next proposal
        # was told the idea had failed; 59 hill candidates across five
        # studies were recorded this way. The warm-start check further down
        # never saw them: they started at 0.
        if (execution_ok and score_value is not None and not case_dirs and not multi_case
                and not surrogate and baseline.get("case_dir")):
            _times_used = (metric_vector.get("times_used") or {}) if isinstance(metric_vector, dict) else {}
            _t = _times_used.get(metric_name) if isinstance(_times_used, dict) else None
            if _t is None and isinstance(_times_used, dict) and _times_used:
                _t = next(iter(_times_used.values()))
            _latest = _latest_solved_time(case_path)
            try:
                _went_past = _t is not None and _latest is not None and float(_latest) > float(_t)
            except (TypeError, ValueError):
                _went_past = False
            if _went_past and _same_time_folder(case_path, Path(str(baseline["case_dir"])), float(_t)):
                score_error = (
                    f"Not scored: the field at t={float(_t):g}, the baseline's time that scoring "
                    f"reads, is the baseline case's own field (every file identical), not one this "
                    f"candidate computed; its run went on to t={_latest} without writing at "
                    f"t={float(_t):g}. Score its own field with oed_score_candidate(..., "
                    f"score_at_time={_latest}), or re-run it so that it writes its own t={float(_t):g} "
                    f"(remove the copied time folders, or set the write times to include it).")
                print(f"[oed] {candidate_path.name}: {score_error}", flush=True)
                score_value = None
        # Coefficients the case set where its solver never read them: the run
        # used the compiled-in defaults, so the score is the defaults' and not
        # this candidate's (kOmegaSSTLM in OpenFOAM 10 reads the RAS
        # dictionary, not kOmegaSSTLMCoeffs). See cfd_langgraph.coeff_check.
        if execution_ok and score_value is not None and not surrogate:
            from cfd_langgraph import coeff_check
            for _p in scored_paths:
                try:
                    _ignored = coeff_check.check_case(Path(_p))
                except Exception:  # noqa: BLE001
                    _ignored = None
                if _ignored:
                    score_error = (f"Not scored ({Path(_p).name}): {_ignored}"
                                   if multi_case else f"Not scored: {_ignored}")
                    print(f"[oed] {candidate_path.name}: {score_error}", flush=True)
                    score_value = None
                    break
        baseline_value = baseline.get("value")
        baseline_direction = str(baseline.get("direction", score_direction))
        baseline_verified = (bool(baseline.get("verified")) and baseline_value is not None
                             and not _effectively_infinite(baseline_value))
        valid_case = execution_ok and score_value is not None and baseline_verified
        target_pct = float(config.get("target_improvement_pct", 0.0) or 0.0)
        improvement: Optional[float] = None
        if valid_case and abs(float(baseline_value)) > 1e-12:
            improvement = _improvement_pct(float(score_value), float(baseline_value), baseline_direction)
        if valid_case and target_pct <= 0:
            target_met = (
                float(score_value) > float(baseline_value)
                if baseline_direction == "max"
                else float(score_value) < float(baseline_value)
            )
        else:
            target_met = improvement is not None and improvement >= target_pct
        # A modification that compiled, ran, converged, and produced a score
        # bit-identical to the baseline did not change the solve. Exact
        # equality is the right test and carries no false positives: two
        # genuinely different solutions over ~15k cells do not agree to all
        # 17 significant digits. Left unflagged this is indistinguishable
        # from a real negative result -- in run oed_20260822_1626_codex_high
        # candidate m051_diff_revflow returned exactly 0.0043210247445270812
        # against a baseline of 0.0043210247445270812, was recorded as a
        # legitimate REVISE, and its whole family was abandoned on it.
        no_op = (
            valid_case
            and score_value is not None
            and baseline_value is not None
            and float(score_value) == float(baseline_value)
        )
        # Or the same flow as the baseline run, whatever the two scores say.
        if (not no_op and valid_case and score_value is not None and not case_dirs
                and baseline.get("case_dir") and Path(str(baseline["case_dir"])).is_dir()):
            try:
                no_op = _same_force_history(case_path, Path(str(baseline["case_dir"])))
            except Exception:  # noqa: BLE001
                no_op = False
        # Or the same flow as an earlier candidate of another variant: two different
        # models compute the same flow only if neither acts. The baseline can differ
        # from an unchanged model run another way: on SD7003 the baseline ran on 16
        # processors and candidates on one, a 6e-4 difference in drag, so four inert
        # candidates matched each other exactly (6.136%) but not the baseline
        # (6.117%) (sd7003lm_trial_1).
        # Another family only: a refinement that lands on its parent's coefficients
        # reproduces the parent's flow, which is a repeat, not an inert model
        # (gamma_dest_sep_shield_local_refine = gamma_destruction_sep_shield, 6.088%).
        # A fitted model has no force history; what it produced is its prediction
        # files. Byte-identical prediction files are the same result whatever
        # the two candidates were called, in any family: on the Qwen PALMO runs
        # PINN_Stall_Model_Refined repeated PINN_Sweep_Coefficients_Refined's ten
        # files exactly, and Hyper_v10 repeated Hyper_v8's, each scored as new.
        # Compared with every candidate scored before, recorded in history yet
        # or not (a batch is recorded only once all of it is scored).
        same_flow_as = None
        duplicate_of = None
        prediction_sha = (_prediction_set_sha256(submission_files)
                          if surrogate and submission_files else None)
        if not no_op and valid_case and score_value is not None and not case_dirs:
            this_family = (((_read_json(disc_dir / "proposals.json") or {}).get(
                _safe_variant_slug(variant_name, "candidate")) or {}).get("target_family")
                or target_family or "")
            earlier_records = list(_read_json(disc_dir / "history.json") or [])
            if prediction_sha:
                in_history = {str(h.get("case_dir")) for h in earlier_records if isinstance(h, dict)}
                for rec_path in sorted(disc_dir.glob("cand_*/candidate_record.json")):
                    rec = _read_json(rec_path) or {}
                    if isinstance(rec, dict) and str(rec.get("case_dir")) not in in_history:
                        earlier_records.append(rec)
            for earlier in earlier_records:
                if not isinstance(earlier, dict):
                    continue
                other = Path(str(earlier.get("case_dir") or ""))
                if prediction_sha:
                    if (earlier.get("variant_name") not in (None, "", variant_name,
                                                            _safe_variant_slug(variant_name, "candidate"))
                            and str(other) != str(case_path)
                            and earlier.get("prediction_set_sha256") == prediction_sha):
                        no_op, same_flow_as = True, str(earlier.get("variant_name"))
                        duplicate_of = same_flow_as
                        break
                    continue
                if (earlier.get("variant_name") in (None, "", variant_name) or not other.is_dir()
                        or other.resolve() == case_path.resolve()
                        or (this_family and earlier.get("family") == this_family)):
                    continue
                try:
                    if _same_force_history(case_path, other):
                        no_op, same_flow_as = True, str(earlier.get("variant_name"))
                        break
                except Exception:  # noqa: BLE001
                    continue

        # A steady solve that has not settled is measured as the mesh gate measures
        # a level: its score is a sample of an oscillation, not a result. On SD7003
        # a candidate started from rest ran 5,000 iterations, drag still swinging
        # 0.0197-0.0245 and lift 0.55-0.60, and the scorer's two saved snapshots
        # happened to land near the reference: 0.603% against the baseline's 6.1%,
        # marked PROCEED (sd7003lm_trial_1, cand_pg_transition_length_fit).
        unsettled = None
        if execution_ok and score_value is not None and not case_dirs:
            try:
                from cfd_langgraph import mesh_assessment
                unsettled = mesh_assessment.steady_unsettled(case_path)
            except Exception:  # noqa: BLE001
                unsettled = None
            # A run continued from the group's settled flow is scored only once it
            # has run the length every run of the group gets: cut short, it is still
            # close to the flow it was handed. On SD7003 candidates stopped at 1,000
            # of 5,000 iterations and four different models all scored 6.222% against
            # the baseline's 6.117%; a strong change (SST a1 0.31 -> 0.25) moved the
            # score 42% of its settled way by 1,000 iterations and 78% by 5,000
            # (sd7003lm_trial_1, sd7003_relax_test).
            if not unsettled:
                decision = _read_json(case_path / "start_decision.json") or {}
                # Every run of this group continues the settled flow; one whose
                # 0/ no longer holds it restarted from rest (potentialFoam and
                # the like) and is scored against a baseline run another way.
                # On the SD7003 studies stock LM restarted that way scored
                # 16-46% "better" than the baseline with no model change at all.
                replaced = _reinitialised_settled_fields(case_path, decision)
                if replaced:
                    unsettled = (
                        f"This case's 0/{', 0/'.join(replaced)} is no longer the settled flow every "
                        f"run of this study continues from: it was reinitialised (potentialFoam, "
                        f"setFields, mapFields or fresh fields), so the run started from rest while "
                        f"the baseline continued the settled flow, and the two scores measure "
                        f"different things. Re-run it from the starter's 0/ as given.")
                run_length = decision.get("run_length")
                latest = _latest_solved_time(case_path)
                try:
                    short = (decision.get("from_settled_state") and run_length
                             and latest is not None and float(latest) < 0.95 * float(run_length))
                except (TypeError, ValueError):
                    short = False
                if short:
                    unsettled = (
                        f"This case continues the group's settled flow, and every such run "
                        f"runs {float(run_length):g} iterations; it was scored at iteration "
                        f"{float(latest):g}, so it is still close to the flow it was given.")

        if not execution_ok:
            status = "FAILED"
        elif no_op:
            status = "NO_OP"
        elif score_value is None:
            # The case may have run perfectly and still be unscorable (the
            # baseline's comparator failed on it). That is a scoring failure,
            # not an execution failure, and it must never be silently
            # laundered into a comparable number — see the metric guard above.
            status = "INDETERMINATE" if score_error else "FAILED"
        elif not baseline_verified:
            status = "INDETERMINATE"
        elif unsettled:
            status = "INDETERMINATE"
        else:
            status = "PROCEED" if target_met else "REVISE"

        variant_slug = _safe_variant_slug(variant_name, "candidate")
        # The proposal is the authority on family and lineage: oed_propose_candidates
        # already classified this candidate deterministically and knows which
        # archive elite it was built from. Falling back to the passed-in
        # target_family only when there is no proposal on record.
        proposal = (_read_json(disc_dir / "proposals.json") or {}).get(variant_slug) or {}
        family = (
            proposal.get("target_family")
            or target_family
            or SearchArchive.classify(model_description, variant_name)
        )
        # Same provenance rule as family: the proposal decided it, so history
        # records what was actually chosen rather than re-deriving a label
        # from prose that may describe the physics but not the method.
        #
        # Taken verbatim when present. oed_propose_candidates already ran
        # normalize_strategy on this candidate with use_llm=True and stored the
        # answer -- its comment says "the model call is paid once here and the
        # answer is stored; replay never re-asks" -- so re-deriving it here
        # asked twice and could disagree with itself. normalize_strategy
        # degrades silently to a keyword table when the model call fails, and
        # the table gets exactly the case the LLM was added for wrong: a
        # solver_fit plan reads as analytic. The elite would then land in a
        # different (family, strategy) cell from the one select_action picked
        # and paid for, and history's label would no longer match the
        # fingerprint a re-proposal carries, so an identical repeat escapes
        # dedup. Only re-derived for a record with no proposal on file.
        strategy_label = proposal.get("strategy") or normalize_strategy(
            proposal.get("plan") or model_description,
            plan=proposal.get("plan") or "",
            hypothesis=model_description,
            use_llm=True,
        )
        # Measured, not assumed. A candidate that ran the solver forty times
        # inside a fit is not the same price as one that solved once, and with
        # strategy a free choice the search cannot compare strategies honestly
        # unless the cost it charges is the cost that was paid. Falls back to
        # the flat action-type price when no count was recorded (an experiment
        # candidate, or a result predating the counter).
        measured_runs = execution_doc.get("solver_invocations")
        measured_runs = int(measured_runs) if isinstance(measured_runs, int) and measured_runs > 0 else 0
        # Plus every evaluation case this candidate was run on. Those solves are
        # as real as the ones the agent made itself, and on a 32-case study they
        # are most of the candidate's true price.
        evaluation_doc = _read_json(candidate_path / "evaluation_run_result.json") or {}
        evaluation_runs = evaluation_doc.get("solver_invocations")
        evaluation_runs = int(evaluation_runs) if isinstance(evaluation_runs, int) and evaluation_runs > 0 else 0
        total_runs = measured_runs + evaluation_runs
        flat_cost = 2 if action_type == "code_mod" else 1
        cost = max(flat_cost, total_runs) if total_runs > 0 else flat_cost
        if surrogate:
            # One fitted model, one unit: there is no solver run to count, and
            # a surrogate study states its budget in candidates.
            cost = 1

        record = {
            "action_type": action_type,
            "strategy": strategy_label,
            "family": family,
            "parent_iteration": proposal.get("parent_iteration"),
            # Read back by SearchArchive.replay to relearn which allocation arm
            # has been paying off, so a resumed study keeps what it learned
            # instead of restarting from the priors.
            "search_action": proposal.get("search_action"),
            "lineage_id": proposal.get("lineage_id"),
            "parameters": proposal.get("parameters") or {},
            # What the scored case actually ran with (its model's Coeffs and
            # RAS-level settings), which a builder that fits may have changed
            # from ``parameters``. Shown to the proposer with the parent.
            "coefficients_run": (_coefficients_run(case_path)
                                 if not surrogate and not multi_case else None),
            "model_name_to_reuse": proposal.get("model_name_to_reuse", ""),
            "model_description": model_description,
            "variant_name": variant_slug,
            "case_dir": str(case_path),
            "cost": cost,
            "solver_invocations": total_runs or None,
            "solver_invocations_build": measured_runs or None,
            "solver_invocations_evaluation": evaluation_runs or None,
            "status": status,
            "no_op": no_op,
            "valid_case": valid_case,
            "execution_ok": execution_ok,
            "score": (
                {"metric": metric_name, "value": score_value, "direction": baseline_direction}
                if score_value is not None else None
            ),
            "metric_vector": metric_vector,
            # The per-case scores behind a multi-case mean. Without them the
            # record carries one number and no way to see that it came from
            # eight cases, which of them was worst, or whether the mean is
            # hiding a case that barely moved.
            "per_case_scores": per_case if multi_case else None,
            "evaluation_cases_scored": len(scored_paths) if multi_case else None,
            "score_error": score_error,
            # Exactly what a fitted model was scored on, and whether its agent
            # named those files itself or they were everything in its folder.
            "scored_submission_files": [str(p) for p in submission_files] if surrogate else None,
            "submission_declared": submission_declared if surrogate else None,
            "baseline_metric": str(baseline.get("metric", "")),
            "baseline_score": baseline_value,
            "baseline_direction": baseline_direction,
            "baseline_verified": baseline_verified,
            "improvement_pct": improvement,
            "target_improvement_pct": target_pct,
            "target_met": target_met,
            # Non-empty when the build's trial run failed but the declared
            # evaluation cases all succeeded and decided the outcome instead.
            "evaluation_rescue": evaluation_rescue,
        }
        # How this case was run, and whether the number above came from it.
        # Reported, never acted on: cold-start versus restart is the candidate
        # agent's call and depends on the closure, but a score taken from a
        # field the candidate inherited rather than computed is not a result,
        # and until now nothing said which had happened. See _run_window.
        _window = _run_window(case_path)
        _scored_at = None
        if isinstance(metric_vector, dict):
            _times = metric_vector.get("times_used") or {}
            if isinstance(_times, dict) and _times:
                _scored_at = _times.get(metric_name, next(iter(_times.values())))
        if _scored_at is None:
            # Unknown rather than assumed. Naming the baseline's time here
            # would report a time this score may not have come from, which is
            # the exact confusion this field exists to remove.
            _scored_at = None
        _window["scored_at_time"] = _scored_at
        _window["warm_started"] = bool(
            _window["run_start_time"] is not None and _window["run_start_time"] > 0
        )
        try:
            _window["scored_field_is_inherited"] = bool(
                _window["warm_started"]
                and _scored_at is not None
                and float(_scored_at) <= float(_window["run_start_time"])
            )
        except (TypeError, ValueError):
            _window["scored_field_is_inherited"] = False
        if _window["scored_field_is_inherited"]:
            _window["note"] = (
                f"This candidate restarted from t={_window['run_start_time']:g} and ran to "
                f"t={_window['latest_solved_time']}, but the score above was taken at "
                f"t={_scored_at:g} -- a field it inherited from the starter rather than one "
                f"it computed. Its own result is at its latest solved time. Re-score there, "
                f"or re-run the candidate cold from t=0 to match how the baseline was solved, "
                f"before concluding this modification does nothing."
            )
            print(
                f"[oed] {candidate_path.name}: scored at t={_scored_at:g} but the case ran "
                f"{_window['run_start_time']:g} -> {_window['latest_solved_time']}; "
                f"the scored field was inherited, not computed by this candidate.",
                flush=True,
            )
        record["run_window"] = _window
        if prediction_sha:
            record["prediction_set_sha256"] = prediction_sha
        # Which part of a combined score binds, and whether one seed is the
        # problem: the scorer's own numbers behind the one value above.
        if surrogate and isinstance(metric_vector, dict) and metric_vector.get("metrics"):
            try:
                _components = _score_components(
                    metric_vector.get("metrics") or {}, specs, metric_name or str(baseline.get("metric", "")),
                    (validation["scores"] / candidate_path.name) if validation
                    else candidate_path / "scorer_output")
            except Exception as exc:  # noqa: BLE001
                _components = {}
                print(f"[oed] {candidate_path.name}: score components unavailable ({exc})", flush=True)
            if _components:
                record["score_components"] = _components
        if duplicate_of:
            record["duplicate_of"] = duplicate_of
            record["same_flow_as"] = (
                f"DUPLICATE of candidate {duplicate_of}: its prediction files are byte-identical "
                "to that candidate's, so this is the same result, not a new idea. Recorded as "
                "NO_OP and not counted in the archive.")
        elif same_flow_as:
            record["same_flow_as"] = (
                f"Force history identical to candidate {same_flow_as}'s: two different models "
                "compute the same flow only if neither changes the solution.")
        if unfinished:
            record.update(unfinished)
        if unsettled:
            record["unsettled"] = (
                f"{unsettled} The score is not comparable: run this candidate until it settles "
                "(from the settled start case, as given) and score it again.")
            print(f"[oed] {candidate_path.name}: scored case has not settled; INDETERMINATE", flush=True)
        # A null score always carries a reason.
        #
        # It used to be recorded as bare FAILED with score=None, which is a
        # dead end for everything downstream: the archive cannot tell a
        # diverged closure from a scoring-plumbing bug, and neither can a
        # person reading the run. The evidence to tell them apart is on disk
        # either way; this reads it and says so.
        if score_value is None:
            # Reuse the diagnosis already made above when there was one; it saw
            # the same evidence, and a second call would only cost another
            # request to reach the same place.
            if early_diagnosis is not None:
                record["failure_diagnosis"] = early_diagnosis
            else:
                try:
                    record["failure_diagnosis"] = _diagnose_null_score(
                        candidate_path, execution_doc, score_error, settings,
                        metric_vector=metric_vector,
                    )
                except Exception as exc:
                    record["failure_diagnosis"] = {
                        "ok": False,
                        "cause": f"diagnosis raised {type(exc).__name__}: {exc}",
                        "category": "unknown", "repairable": False,
                        "alters_graded_setup": False, "repair_steps": [],
                        "confidence": 0.0, "score_anyway": False,
                    }
            diagnosis = record["failure_diagnosis"]
            print(
                f"[oed] {candidate_path.name}: no score. {diagnosis.get('category')} — "
                f"{str(diagnosis.get('cause'))[:200]}"
                + ("  [repairable]" if diagnosis.get("repairable") else "  [not repairable]"),
                flush=True,
            )
        # Carry forward the fields that belong to the CANDIDATE rather than to
        # this evaluation of it. `record` is built fresh every call, so a
        # re-score after a repair wrote a brand-new document over the top and
        # reset the repair counter to zero -- and the prescribed workflow is
        # repair -> oed_note_repair_attempt -> re-run -> oed_score_candidate,
        # so the counter was destroyed on every cycle. Measured: after two
        # attempts (cap reached, remaining 0), one re-score put it back to
        # "attempt 1, remaining 1", making the two-attempt cap unenforceable
        # and letting the search grind one broken closure indefinitely at ~48
        # solver runs a go. oed_extend_candidate avoids this by keeping its
        # counter in a separate file; these fields never got the same
        # treatment.
        _prior = _read_json(candidate_path / "candidate_record.json") or {}
        for _carry in ("repair_attempts", "repair_log", "extensions_used"):
            if _carry in _prior and _carry not in record:
                record[_carry] = _prior[_carry]
        if validation:
            record["scored_on"] = "validation split of the training data (the test set is scored once, at the end)"
            record["seeds_scored"] = seeds_scored
            if screening:
                record["screening"] = screening
            if seeds_scored and len(seeds_scored) < len(
                    (_read_json(validation["spec_path"]) or {}).get("seeds") or []):
                # Scored on its screening seeds only: comparable with the
                # others' screening scores, never picked for the test.
                record["screened_only"] = True
                record["screening_note"] = (
                    f"Scored on screening seeds {seeds_scored} only. "
                    + (f"Its other seeds could not be trained: {screening.get('error')}"
                       if screening.get("error") else
                       f"Its score did not come within {screening.get('margin', 0):.0%} of the best "
                       f"full-seed score ({screening.get('best_full_seed_value')}), so its other "
                       "seeds were not trained."))
            record["pipeline_run"] = {k: pipeline_doc.get(k) for k in ("ok", "errors", "seed_copies")}
            record["pipeline_run"]["predict_seconds"] = [
                (r.get("seed"), r.get("set"), r.get("seconds"))
                for r in ((pipeline_doc.get("prediction") or {}).get("runs") or [])]
            # What the next candidates may read: the aggregate numbers only.
            _write_json(candidate_path / "validation_score.json", {
                "scored_on": record["scored_on"],
                "status": status,
                "metric": metric_name or str(baseline.get("metric", "")),
                "value": score_value,
                "direction": baseline_direction,
                "baseline_value_on_validation": baseline_value,
                "metrics": {k: v for k, v in ((metric_vector or {}).get("metrics") or {}).items()},
                # The components of the score, the one that binds, and each
                # metric's spread over seeds, as the scorer reported them.
                **{k: v for k, v in (record.get("score_components") or {}).items()},
                "duplicate_of": record.get("duplicate_of"),
                "error": score_error or None,
            })
            # The framework's predictions are large and were only needed for
            # the score; the timing it measured is kept in the record.
            scored = Path(pipeline_doc.get("case_dir") or "") / "predictions"
            if pipeline_doc.get("case_dir") and scored.is_dir():
                shutil.rmtree(scored, ignore_errors=True)
        _write_json(candidate_path / "candidate_record.json", record)
        return {"ok": True, "candidate_dir": str(candidate_path), **record}

    # Perlmutter (cfd_langgraph.hpc.perlmutter): a case prepared here runs there
    # and its results come back into the same case folder. Every call is about
    # this study's own cases and jobs; the key, the account and the spending
    # limits come from the environment the study was launched with.
    def _hpc_call(fn, *args, **kwargs) -> dict:
        from cfd_langgraph.hpc import perlmutter
        try:
            return getattr(perlmutter, fn)(out_dir, *args, **kwargs)
        except Exception as exc:  # the agent has to see why, not a traceback
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[-2000:]}

    def hpc_overview() -> dict:
        """Perlmutter's status, whether this study may submit jobs, the NERSC
        account and its hours, the node-hours this study has committed against
        its limit, and every job it has submitted."""
        return _hpc_call("hpc_overview")

    def hpc_submit_case(case_dir: str, nodes: int = 1, time_limit: str = "01:00:00", qos: str = "regular",
                        ntasks: int = 0, commands: str = "", label: str = "", decomposed: bool = False,
                        rerun_of: str = "", after: str = "") -> dict:
        """Copy a case folder of this study to Perlmutter and submit it as a
        Slurm job. Returns the job id; nothing waits for it.

        nodes: Perlmutter CPU nodes, 128 cores each. A case uses them well down
          to a few thousand cells per core; fewer cells per core only spends
          hours. qos shared runs on part of one node (ntasks cores, at most 64).
        time_limit: the job's wall-clock limit (HH:MM:SS). The study is charged
          up to nodes x time_limit, so ask for what the run needs plus margin.
        ntasks: MPI ranks (default every core of the nodes asked for).
        commands: lines run inside the case folder on the compute node, one
          OpenFOAM program per line, optionally behind the MPI launcher and
          sent to a log file (`srun --mpi=pmix -n 480 pimpleFoam -parallel >
          log.pimpleFoam 2>&1`, `foamDictionary system/controlDict -entry
          endTime -set 0.4`). No shell commands, absolute paths, .., ~ or $.
          Default: the Allrun's lines when the case has one (checked the same
          way), else its controlDict application, decomposed into ntasks and
          run in parallel when ntasks > 1.
        label: a short name for the job.
        decomposed: true to send the case's processor* folders too (split here
          into exactly ntasks parts), so the job skips a long serial decomposePar.
        rerun_of: the job id of an earlier job of this study to run again in its
          folder on Perlmutter, without uploading the case again: files edited
          here do not reach it, so changed settings (solver, schemes, time
          step) go in commands as foamDictionary -set lines. The result's
          continues_from then says what every processor folder there holds at
          the last saved time, so that needs no check of its own. A queued job
          that is cancelled and sent again loses its place and uses up one of
          the study's submissions: do it only when the job would go wrong.
        after: the job id of a job of this study this one starts after. With
          rerun_of it chains a run longer than one job's time limit: the second
          job goes on in the same folder from the last written time.
        A study submits only when it was launched with Perlmutter switched on;
        otherwise this writes the job script and reports what it would cost."""
        path, why = _nn_path(case_dir)
        if why:
            return {"ok": False, "error": why}
        if not (path / "system" / "controlDict").is_file():
            return {"ok": False, "error": f"{path} is not an OpenFOAM case (no system/controlDict)"}
        return _hpc_call("submit_case", path, nodes=int(nodes), ntasks=int(ntasks), time_limit=str(time_limit),
                         qos=str(qos), commands=str(commands or ""), label=str(label or ""),
                         decomposed=bool(decomposed), rerun_of=str(rerun_of or ""), after=str(after or ""))

    def hpc_job_status(job_id: str) -> dict:
        """A submitted job's Slurm state, elapsed time, exit code and the last
        lines of its output. finished=true once it has ended."""
        return _hpc_call("job_status", str(job_id))

    def hpc_wait_for_job(job_id: str, max_wait_s: int = 3600) -> dict:
        """Wait up to max_wait_s seconds (at most 4 h) for a job to end,
        checking every minute; returns its status as hpc_job_status does.
        It returns early when the user has sent a message, so the message is
        read now rather than when the job ends, and when another of this
        study's jobs ends (other_jobs_ended), so a failure is dealt with now."""
        # A message typed during a wait is delivered at the agent's next step;
        # inside one long wait that was up to the job's whole time limit. On
        # the pitching-wing study the user's "prepare the other cases in
        # parallel" sat unread behind a 2 h timing job
        # (pitching_wing_rans_vs_iddes_20261214).
        from cfd_langgraph.cli.activity import STEERING_QUEUE

        from cfd_langgraph.hpc import perlmutter

        # The SA extension failed 26 s after it started, while the study was
        # 1 h into a 4 h wait on another job
        # (pitching_wing_rans_vs_iddes_20261214, job 63891011).
        others = {i: n for i, n in perlmutter.open_jobs(out_dir).items() if i != str(job_id)}
        deadline = time.time() + min(int(max_wait_s), 4 * 3600)
        while True:
            chunk = max(0, min(120, int(deadline - time.time())))
            result = _hpc_call("wait_for_job", str(job_id), max_wait_s=chunk)
            if not result.get("ok", True) or result.get("finished") or time.time() >= deadline:
                return result
            if STEERING_QUEUE:
                result["waited_until_end"] = False
                result["stopped_for_user_message"] = (
                    "The wait stopped early because the user sent a message; the job is still "
                    "running on Perlmutter. Read the message, then wait again if needed.")
                return result
            try:
                ended = perlmutter.newly_ended(out_dir, others)
            except Exception:  # noqa: BLE001 - the wait itself reports a refused key
                ended = []
            if ended:
                result["waited_until_end"] = False
                result["other_jobs_ended"] = ended
                result["note"] = ("The wait stopped early because the jobs in other_jobs_ended have ended; "
                                  f"job {job_id} is still queued or running. Look at them, then wait again if needed.")
                return result

    def hpc_fetch_results(job_id: str, what: str = "light") -> dict:
        """Copy a job's results back into its local case folder.
        what: light (log files, postProcessing, the Slurm output), latest
        (light plus the last time folder's fields) or all (everything except
        processor* folders). Case folders inside the job's folder (e.g.
        stationary/) are included; last_times says which time came back for
        each. written names the files, relative to the folder in case. Field
        files of a large 3-D case run to gigabytes; fetch them only when a
        local tool needs them."""
        result = _hpc_call("fetch_results", str(job_id), what=str(what))
        if result.get("ok"):
            file_ledger.note(out_dir, Path(result["case"]), f"manager: hpc_fetch_results {job_id}",
                             what=f"results of Perlmutter job {job_id} ({what})")
        return result

    def hpc_cancel_job(job_id: str) -> dict:
        """Cancel one of this study's Perlmutter jobs."""
        return _hpc_call("cancel_job", str(job_id))

    def shelf_solvers(topic: str = "") -> dict:
        """Third-party OpenFOAM solvers this framework can use beyond the
        installation's own (wave flumes, additive manufacturing, solid
        mechanics and fluid-structure interaction, turbines, ...), with what
        each build reached on the installed version. Those whose domains match
        ``topic`` come first.

        A solver with usable=true is built and has passed every validation
        check: its tutorials are the references for cases that use it, and a
        requirement should name it. A repository solver's programs are on
        every case's PATH; one the agent added (origin "agent") joins only the
        cases whose controlDict names it. One that is not built can be built
        and validated with shelf_install; any other status cannot be used.
        agent_solvers_allowed says whether this machine lets the study add a
        solver itself (shelf_search, shelf_refs, shelf_fetch, shelf_add,
        shelf_install; shelf_write when GitHub cannot be reached). github
        says what this study found when it last tried GitHub."""
        from cfd_langgraph import shelf_agent, solver_shelf, untrusted
        from cfd_langgraph.openfoam_version import get_profile

        profile = get_profile(settings.openfoam_path)
        allowed = shelf_agent.enabled() and untrusted.available()
        out = {"ok": bool(profile.get("ok")), "openfoam": profile.get("label"),
               "agent_solvers_allowed": allowed, "solvers": solver_shelf.status(profile, topic)}
        if allowed:
            out["github"] = shelf_agent.github_state(out_dir).get("state") or "not tried yet"
            out["if_none_fits"] = ("Search for a published open-source solver before writing one for the "
                                   "study: shelf_search (a few words), shelf_refs (its branches), shelf_fetch, "
                                   "shelf_add, shelf_install. Write a solver for the study only when no "
                                   "published one can be fetched, built and validated here. If GitHub cannot "
                                   "be reached (tried three times; the tools say so), write it from memory and "
                                   "your knowledge of CFD and OpenFOAM and add it with shelf_write, shelf_add "
                                   "and shelf_install, built and tested like a download.")
        return out

    def shelf_search(query: str) -> dict:
        """Search github.com for a published open-source OpenFOAM solver, when
        no shelf solver covers the study's physics. Allowed only when
        shelf_solvers reports agent_solvers_allowed.

        query: two or three words that must all appear in a repository's
          name, description, topics or README (e.g. "porous multiphase",
          "wave generation"); try several. Returns repositories with their
          description, stars, the licence GitHub reports, default branch and
          last push. GitHub allows 10 searches a minute without a login."""
        from cfd_langgraph import shelf_agent

        try:
            return shelf_agent.search(query, study_dir=out_dir)
        except (shelf_agent.Refused, shelf_agent.Busy) as exc:
            return {"ok": False, "error": str(exc)}

    def shelf_refs(repo: str) -> dict:
        """The branches and tags of a repository found with shelf_search, to
        choose the one made for the installed OpenFOAM before shelf_fetch."""
        from cfd_langgraph import shelf_agent

        try:
            return shelf_agent.refs(repo, settings.openfoam_path, study_dir=out_dir)
        except (shelf_agent.Refused, shelf_agent.Busy) as exc:
            return {"ok": False, "error": str(exc)}

    def shelf_fetch(name: str, repo: str, ref: str) -> dict:
        """Download an open-source OpenFOAM solver to add to the shelf, when no
        shelf solver covers the study's physics (shelf_solvers). Allowed only
        when shelf_solvers reports agent_solvers_allowed.

        name: a short name for it (a letter, then letters, digits, - or _).
        repo: its https address on github.com, gitlab.com, bitbucket.org or
          codeberg.org (shelf_search finds candidates on github.com).
        ref: the branch, tag or full commit for the installed OpenFOAM version.
        Returns the folder of its source (read its README, build script and
        tutorials there with read_text_file and grep_files), the commit, the
        license, its tutorial cases, and the format of the entry shelf_add
        takes, with an example. The source is stored read-only; nothing of it
        runs here."""
        from cfd_langgraph import shelf_agent

        try:
            return shelf_agent.fetch(name, repo, ref, settings.openfoam_path, study_dir=out_dir)
        except (shelf_agent.Refused, shelf_agent.Busy) as exc:
            return {"ok": False, "error": str(exc)}

    def shelf_write(name: str, folder: str) -> dict:
        """Put a solver you wrote on the shelf, when GitHub cannot be reached
        from this machine (shelf_search or shelf_fetch says so after three
        tries) and so no published solver can be downloaded. Write it from
        memory and your knowledge of CFD and OpenFOAM, for the installed
        version: its source (Make/files, Make/options, the .C and .H files,
        an Allwmake that builds it with wmake) and at least one small test
        case under tutorials/, in a folder inside this study
        (write_text_file). If a starter case needs a program, the solver
        provides a program of that name.

        name: a short name of your own for it (a letter, then letters,
          digits, - or _), not the name of a published project.
        folder: that folder, inside the study.
        Stores a read-only copy and returns its id (the build's ref) and the
        entry format: then shelf_add and shelf_install, as for a download.
        After a failed build or check, edit the files and call shelf_write
        again; each version gets its own id. The paper says the AI system
        wrote it."""
        from cfd_langgraph import shelf_agent

        try:
            return shelf_agent.write(name, folder, settings.openfoam_path, study_dir=out_dir)
        except (shelf_agent.Refused, shelf_agent.Busy) as exc:
            return {"ok": False, "error": str(exc)}

    def shelf_add(name: str, solver_yaml: str, checks_py: str, build_sh: str = "") -> dict:
        """Add a downloaded (or written) solver to the shelf: its entry
        (solver.yaml) and the checks that decide whether its build may be
        used (checks.py), in the format shelf_fetch (or shelf_write)
        returned. Each check runs one of its tutorials
        and compares a number the solver computes with a reference that does
        not come from the solver (an analytical solution, theory, data shipped
        with it), within a tolerance of at most 10%.

        build_sh: an optional build script, kept beside the entry; the build
          command can run it as "bash $SHELF_RECIPE_DIR/build.sh".
        Both files are checked as data here (checks.py is not run). Returns the
        revision number to pass to shelf_install; a corrected entry is a new
        revision, and the same files again return the same one."""
        from cfd_langgraph import shelf_agent

        try:
            return shelf_agent.add(name, solver_yaml, checks_py, build_sh, study_dir=out_dir)
        except (shelf_agent.Refused, shelf_agent.Busy) as exc:
            return {"ok": False, "error": str(exc)}

    def shelf_install(name: str, revision: int = 0) -> dict:
        """Build a shelf solver for the installed OpenFOAM and run its
        validation checks (scripts/shelf_install.py, then
        scripts/shelf_validate.py). Takes from minutes to a few hours. Only a
        build that passes every check becomes usable; the result says what
        each check measured against its reference.

        revision: for a solver added with shelf_add, the revision to build and
          test (0: the newest). It is built and tested in a sandbox, and
          becomes usable only if every check passes; a failed revision leaves
          the last usable one in place."""
        from cfd_langgraph import solver_shelf
        from cfd_langgraph.openfoam_version import get_profile

        try:
            solver = solver_shelf.spec(name)
        except KeyError as exc:
            return {"ok": False, "error": str(exc)}
        env = {**os.environ, "PYTHONPATH": f"{_REPO_ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
        if solver_shelf.is_agent(solver):
            return _install_agent_solver(solver["name"], int(revision or 0), env)
        steps = []
        for script, timeout in (("shelf_install.py", 4 * 3600), ("shelf_validate.py", 8 * 3600)):
            try:
                proc = subprocess.run(
                    [sys.executable, str(_REPO_ROOT / "scripts" / script), name,
                     "--openfoam", settings.openfoam_path],
                    cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=timeout)
                steps.append({"step": script, "rc": proc.returncode, "output_tail": proc.stdout[-1500:],
                              "stderr_tail": proc.stderr[-800:]})
            except subprocess.TimeoutExpired:
                steps.append({"step": script, "rc": -9, "error": f"timed out after {timeout}s"})
            if steps[-1]["rc"] != 0:
                break
        profile = get_profile(settings.openfoam_path)
        rec = solver_shelf.record(solver_shelf.spec(name)["name"], profile)
        return {"ok": rec.get("status") in solver_shelf.USABLE, "status": rec.get("status") or "not built",
                "reason": rec.get("reason", ""), "problems": rec.get("problems", []),
                "checks": [{"name": c.get("name"), "passed": c.get("passed"),
                            "expect": [{k: e.get(k) for k in ("quantity", "value", "reference", "passed")}
                                       for e in c.get("expect") or []]}
                           for c in rec.get("checks") or []],
                "steps": steps}

    def _install_agent_solver(name: str, revision: int, env: Dict[str, str]) -> dict:
        """An entry the agent added: built and tested in one sandboxed run
        (scripts/shelf_install.py -> cfd_langgraph.shelf_agent.install)."""
        from cfd_langgraph import shelf_agent
        from cfd_langgraph.openfoam_version import get_profile

        cmd = [sys.executable, str(_REPO_ROOT / "scripts" / "shelf_install.py"), name,
               "--openfoam", settings.openfoam_path, "--study-dir", str(out_dir)]
        if revision:
            cmd += ["--revision", str(revision)]
        mark = "@@SHELF_INSTALL_RESULT@@ "          # scripts/shelf_install.py RESULT_MARK
        own: Dict[str, Any] = {}
        try:
            proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
                                  timeout=shelf_agent.INSTALL_SECONDS)
            step = {"rc": proc.returncode, "output_tail": proc.stdout[-1500:], "stderr_tail": proc.stderr[-800:]}
            marked = [line for line in proc.stdout.splitlines() if line.startswith(mark)]
            try:
                own = json.loads(marked[-1][len(mark):]) if marked else {}
            except ValueError:
                own = {}
        except subprocess.TimeoutExpired:
            step = {"rc": -9, "error": "timed out"}
        if own.get("status") == "refused" or not isinstance(own.get("attempt"), int):
            # Refused (busy, switched off, ...) or no result: this call built
            # nothing, whatever an earlier attempt on disk says.
            return {"ok": False, "status": "refused" if own.get("status") == "refused" else "failed",
                    "error": own.get("reason") or "the install reported no result", "label": shelf_agent.LABEL,
                    "step": step}
        profile = get_profile(settings.openfoam_path)
        full = shelf_agent._read_json(shelf_agent.version_dir(name, profile) / "records" /
                                      f"att-{own['attempt']}.json")
        verdict = shelf_agent.eligibility(name, profile)
        this_one = (verdict.get("current") or {}).get("attempt") == own["attempt"]
        return {"ok": full.get("status") == "validated" and verdict["usable"] and this_one,
                "status": full.get("status") or "unknown",
                "revision": full.get("revision"), "attempt": full.get("attempt"),
                "usable": verdict["usable"], "why_not_usable": verdict["reasons"],
                "label": shelf_agent.LABEL, "problems": full.get("problems", []),
                "build_errors": full.get("build_errors", []),
                "build_log_tail": str(full.get("build_log_tail", ""))[-1200:],
                "checks": [{"name": c.get("name"), "passed": c.get("passed"), "error": c.get("error"),
                            "evidence": c.get("evidence"), "values": c.get("values"), "before": c.get("before"),
                            "case": c.get("case"),
                            "run": {k: (c.get("run") or {}).get(k)
                                    for k in ("rc", "seconds", "stopped", "stderr_tail", "case_logs")},
                            "expect": [{k: e.get(k) for k in ("quantity", "value", "reference", "passed", "why")}
                                       for e in c.get("expect") or []]}
                           for c in full.get("checks") or []],
                "step": step}

    # Every file a manager tool writes goes into the study's file ledger
    # (file_ledger), so it can be found by who wrote it and what it is about,
    # not by guessing its name and place: the study folder before and after the
    # call, folders being run left out (the case loop records a run's files).
    # Tools that only read record nothing; tools that run cases are recorded by
    # the case loop; a file tool records the one file it wrote.
    file_ledger.ensure(out_dir)
    ledger_skip = ("checkpoints", "state", "llm_token_usage.json", "llm_token_usage.json.lock",
                   "llm_token_usage_calls.jsonl")
    reads_only = {"list_directory", "directory_tree", "find_files", "read_text_file", "grep_files",
                  "read_starter_folder", "impl_status", "shelf_solvers", "oed_candidate_status",
                  "file_history", "foam_parse_requirement", "foam_retrieve_references",
                  "foam_decompose_subtasks"}
    runs_cases = {"run_case_native", "run_mesh_gate"}

    def _contained(fn):
        """The tool, refused in a study exposed to solver code nobody reviewed
        (case_sandbox) when it runs the study's files outside the sandbox for
        such code: discovery and its candidates, implementation studies, the
        network-coupling tools, Perlmutter submission and fetching."""
        import functools

        name = fn.__name__
        if not (name.startswith(("oed_", "impl_", "nn_")) or name in ("hpc_submit_case", "hpc_fetch_results")):
            return fn

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            refused = case_sandbox.refusal(f"The tool {name}")
            if refused:
                return {"ok": False, "error": refused}
            return fn(*args, **kwargs)
        return wrapper

    # Tools that only read files and write nothing at all.
    reads_files_only = {"list_directory", "directory_tree", "find_files", "read_text_file", "grep_files",
                        "file_history"}

    def _one_at_a_time(fn):
        """In a study exposed to solver code nobody reviewed, run_python's
        script (which may write anywhere in the study) runs alone, and every
        other step waits for it (file_ledger.study_step); the script waits
        at most its own time limit for them, then returns an error. Tools
        that only read files need not wait: they read without following
        links and write nothing."""
        import functools

        name = fn.__name__
        if name in reads_files_only:
            return fn

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not case_sandbox.needed(out_dir):
                return fn(*args, **kwargs)
            if name in _ON_ONE_CASE:
                # Its program may swap any of its files for a link meanwhile.
                asked = [*args[:1], kwargs.get("case_id"), kwargs.get("case_ids")]
                ids = {_safe_variant_slug(str(c), "case") for a in asked if a
                       for c in (a if isinstance(a, (list, tuple, set)) else [a])}
                busy = sorted(i for i in ids if os.path.join("cases", i) in file_ledger.running_under(out_dir))
                if busy:
                    return {"ok": False, "error": (
                        f"Not done: {', '.join(busy)} is running now. In this study (exposed to solver code "
                        "nobody reviewed) a case is read and written only when its programs are not running. "
                        "Call this again when the run has ended.")}
            script = name == "run_python"
            try:
                wait_s = max(30, min(int(kwargs.get("timeout_s") or 1800), 7200)) if script else None
            except (TypeError, ValueError):
                wait_s = 1800
            try:
                with file_ledger.study_step(out_dir, exclusive=script, wait_s=wait_s):
                    return fn(*args, **kwargs)
            except file_ledger.StepBusy as exc:
                return {"ok": False, "error": (
                    f"Not run: {exc}. In this study (exposed to solver code nobody reviewed) a script "
                    "runs only when no other step does (a case run, a paper, an analysis). Run it "
                    "again when they have finished, not alongside them.")}
        return wrapper

    def _recorded(fn):
        import functools

        fn = _contained(fn)
        name = fn.__name__
        if name in reads_only or name in runs_cases:
            return _one_at_a_time(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if name in ("write_text_file", "edit_text_file"):
                result = fn(*args, **kwargs)
                if isinstance(result, dict) and result.get("path") and not result.get("error"):
                    file_ledger.note(out_dir, Path(result["path"]), f"manager: {name}")
                return result
            skip = ledger_skip + tuple(file_ledger.running_under(out_dir))
            before = file_ledger.snapshot(out_dir, skip)
            try:
                return fn(*args, **kwargs)
            finally:
                file_ledger.record_changes(out_dir, out_dir, before, file_ledger.snapshot(out_dir, skip),
                                           f"manager: {name}", "tool")
        return _one_at_a_time(wrapper)

    def file_history(path: str) -> dict:
        """Where a file of this study is now and how it got there, from the
        study's file ledger (the framework records every file as it is
        written: by each case run, the framework's own steps, and each tool).

        path: the file's path, absolute or relative to the study folder; an
          old path (a case folder since moved into previous_attempts/ and
          renumbered) is followed to where the file is now.
        Returns the current path, every record of it (when, by whom: a case
        run, the framework, or a tool; created, changed, moved), and the
        files recorded as being about it (a network card's checks)."""
        asked = Path(str(path or "")).expanduser()
        full = asked if asked.is_absolute() else out_dir / asked
        now = file_ledger.current_path(out_dir, full)
        names = {file_ledger.rel(out_dir, full)} | ({file_ledger.rel(out_dir, now)} if now else set())
        history = [e for e in file_ledger.entries(out_dir)
                   if e.get("path") in names or e.get("from") in names]
        return {"path": str(now) if now else None,
                **({} if now else {"note": "No file is at this path now, and no recorded move leads from it."}),
                "history": history[-40:], "records": len(history),
                "about_it": [str(a) for a in file_ledger.about(out_dir, now or full)]}

    return {
        "manager_tools": [_with_progress(_recorded(f)) for f in [
            file_history,
            list_directory,
            directory_tree,
            make_directory,
            find_files,
            read_text_file,
            write_text_file,
            edit_text_file,
            grep_files,
            read_starter_folder,
            impl_run,
            impl_verify,
            impl_continue,
            impl_status,
            run_python,
            fetch_literature,
            propose_and_rank_hypotheses,
            advance_with_approved_hypotheses,
            generate_case_requirements,
            run_mesh_gate,
            restore_last_success,
            interpret_case,
            analyze_all_cases,
            write_paper,
            oed_prepare_baseline,
            oed_setup_search,
            oed_propose_candidates,
            oed_record_candidate_results,
            oed_final_test,
            shelf_solvers,
            shelf_search,
            shelf_refs,
            shelf_fetch,
            shelf_write,
            shelf_add,
            shelf_install,
            oed_candidate_status,
            oed_diagnose_candidate,
            oed_note_repair_attempt,
            # On the manager as well as the candidate runner, for the same
            # reason oed_diagnose_candidate is: the runner acts on a verdict
            # while it still has the candidate in hand, but a runner can also
            # report back without having acted -- it ran out of budget, or the
            # diagnosis arrived after it had finished -- and the manager's own
            # loop (step c1) is then the only thing left that can.
            oed_apply_repair,
            oed_extend_candidate,
            run_audit_and_record,
            nn_export,
            nn_from_dafoam,
            nn_check_parity,
            nn_check_case,
            nn_coded_entries,
        ]],
        # The nn-coupler subagent: a network's own side of using it inside a
        # case (its card, its export, the checks); the case runs through the
        # case runner like any other.
        "nn_coupler_tools": [_with_progress(_recorded(f)) for f in [
            list_directory,
            directory_tree,
            make_directory,
            find_files,
            read_text_file,
            write_text_file,
            edit_text_file,
            grep_files,
            run_python,
            nn_export,
            nn_from_dafoam,
            nn_check_parity,
            nn_check_case,
            nn_coded_entries,
        ]],
        # The hpc-runner subagent: runs a case this study prepared on
        # Perlmutter and brings its results back into the case folder.
        "hpc_tools": [_with_progress(_recorded(f)) for f in [
            list_directory,
            directory_tree,
            read_text_file,
            grep_files,
            hpc_overview,
            hpc_submit_case,
            hpc_job_status,
            hpc_wait_for_job,
            hpc_fetch_results,
            hpc_cancel_job,
        ]],
        "case_runner_tools": [_with_progress(_recorded(f)) for f in [
            # General file access, e.g. a reference tutorial or a log file
            # beyond what run_case_native's own error handling surfaces, or a
            # manual fix beyond what the reviewer/rewrite loop attempted.
            list_directory,
            directory_tree,
            make_directory,
            read_text_file,
            write_text_file,
            edit_text_file,
            grep_files,
            # Individual FoamAgent stages — call one directly when only a
            # single step is needed (inspect a parse, regenerate one file,
            # re-run the reviewer) instead of the whole composed loop.
            foam_parse_requirement,
            foam_retrieve_references,
            foam_decompose_subtasks,
            foam_write_case_file,
            foam_generate_allrun,
            foam_review_errors,
            # Composed end-to-end runners — native is the default; scripted
            # is the vendored-Foam-Agent fallback (see its own docstring).
            run_case_native,
        ]],
        "oed_candidate_tools": [_with_progress(_recorded(f)) for f in [
            # Same general file access as case_runner_tools, for the same
            # reason (inspect a log, a manual fix beyond what the agentic
            # code-mod runner's own retry loop attempted).
            list_directory,
            directory_tree,
            read_text_file,
            grep_files,
            oed_run_code_mod_candidate,
            oed_candidate_status,
            oed_run_experiment_candidate,
            oed_run_evaluation_cases,
            oed_score_candidate,
            oed_diagnose_candidate,
            oed_note_repair_attempt,
            # The two that let a diagnosis actually change something. Without
            # them a verdict of "repair" or "extend" is a well-reasoned
            # observation that nothing acts on.
            oed_apply_repair,
            oed_extend_candidate,
        ]],
        "coordinator": coordinator,
    }
