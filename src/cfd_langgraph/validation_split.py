"""The validation split a data-fitted study's search is scored on.

The test set is scored once, on the candidate the search finally picks. Until
then candidates are trained on part of the training data and scored on the rest.
Withholding the test targets from the build agents (cfd_langgraph.withheld_data)
was not enough on its own: the framework still scored every candidate on the
test set and wrote the result where the next candidates could read it, so test
scores chose what was tried next and which candidate won.

Once per study an LLM writes a script that, from the starter folder's own
documentation and files, writes a changed copy of each data file whose content
must change: the evaluation sets the scorer reads now hold validation stand-ins
drawn from the training samples, and the training files hold the rest. The
copy is laid over the starter's originals at their own paths, so the study's
scorer, its file formats and the candidates' code all stay as they are. Code
checks the copy and runs the study's scorer on a reference result for the
stand-ins before anything uses it.

Three views come out of it, each a manifest in the withheld_data format:
  scorer    the copy over the originals, targets included: how the framework
            scores a candidate during the search.
  candidate the same, with the stand-ins' targets withheld the way the test
            set's are, and the framework's own files hidden: what a build agent
            sees during the search (validation_view/manifest.json).
  final     the real starter with the test targets withheld and every training
            sample visible: how the picked candidate is re-run at the end.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from cfd_langgraph.utils import shown_script
from cfd_langgraph.withheld_data import (
    VALIDATION_VIEW_DIR,
    data_listing,
    documentation,
    input_only_copy,
    load_manifest,
)

SPLIT_FILE = "validation_split.json"
PRIVATE_DIR = "framework_private"
MAX_ATTEMPTS = 4
_BUILD_TIMEOUT_S = 3600
_SCORER_SOURCE_CHARS = 14000

BUILDER_SYSTEM = (
    "You write careful Python data-preparation scripts. Output ONLY raw Python code. "
    "No markdown, no code fences, no commentary."
)

BUILDER_USER = """Write a Python script that prepares a validation version of a \
machine-learning study's data, so that candidate models can be scored during a search \
without the real test set being used at all.

The starter folder ({starter}) holds the study's training data, its test data (and possibly \
further held-out evaluation sets, an out-of-distribution set say), the study's own scorer and \
its documentation. The scorer reads its data from fixed places inside the starter folder.

CONTRACT
  python <script> --starter <S> --out <V> --baseline-out <B>

1. Choose validation samples from the TRAINING samples only, with a fixed random seed. For
   every held-out evaluation set the scorer reads (the test set, and each further one),
   choose a group of training samples to stand in for it. Where the documentation says how
   an evaluation set differs from the training set (a parameter outside the training range,
   say), choose its stand-ins so that they differ from the remaining training samples in the
   same way (the training samples at the extremes of that parameter, say); otherwise choose
   them at random. Hold out roughly a quarter of the training samples in total, and at least
   {min_per_set} per evaluation set where the training set allows. The groups may overlap
   each other only where the real evaluation sets overlap.
2. Write into V a changed copy of every starter file whose content must change, at the same
   path relative to the starter folder as the original and in exactly the original's format
   (same file type, keys, columns, array layout and dtypes):
   - every file that defines or holds an evaluation set (its list of samples, its inputs,
     its targets) now holds that set's validation stand-ins instead, targets included;
   - every file that defines or holds the training set now holds only the remaining
     training samples;
   - a statistics file the scorer reads may stay as it is.
   A stand-in row keeps its own inputs and targets, but any column, key or flag that records
   which set or subset a sample belongs to (a split label, a flag marking a subset the scorer
   reports separately, say) must read in the copy exactly as it reads for the real samples
   of the set the stand-in replaces: the scorer may select its rows by it. Copied unchanged
   from the training file, such a column would still say "training" and the scorer would
   find no rows to score.
   Write nothing else into V and leave out files that do not change. With these copies in
   place of the originals, the scorer must score predictions for the stand-ins exactly as it
   scores predictions for the test set.
3. No real test sample, and no sample of any other held-out evaluation set, may appear
   anywhere in V.
4. Write V/{split_file}:
   {{"train": [ids of the remaining training samples],
    "validation": {{"<evaluation set name>": [ids of its stand-ins], ...}},
    "hide": [paths, relative to the starter folder, of files or folders that are NOT
             replaced in V but hold data of a stand-in (its own raw-data folder or file,
             say)],
    "notes": "how the stand-ins were chosen, in two or three sentences"}}
   Ids are the names or numbers the starter's own files use for samples, as strings.
5. Write into B a reference result for the stand-ins, with exactly the file names and format
   of the supplied baseline result listed below, that predicts every target quantity of every
   stand-in as its mean over the remaining training samples. If the baseline result holds a
   file reporting measured run times, write it with the seconds your script spent producing
   each set. Do not copy the baseline result's other files (a summary, notes).

Use only the Python standard library, numpy and pandas; read the data files directly. Do not
import anything from the starter folder and never write inside it. Print a short summary at
the end. Exit non-zero on any error.

STARTER DOCUMENTATION:
{docs}

DATA FILES (archive keys and shapes, table columns):
{listing}

JSON FILES (structure):
{json_peek}

WHICH STARTER FILES HOLD TEST TARGETS (already withheld from candidates as follows):
{test_manifest}

THE STUDY'S SCORER ({scorer_path}):
{scorer_source}

THE SUPPLIED BASELINE RESULT ({baseline_dir}):
{baseline_listing}
{feedback}"""


# --------------------------------------------------------------------------- #
# What the builder is shown                                                     #
# --------------------------------------------------------------------------- #

def _json_peek(root: Path, limit_files: int = 20, max_bytes: int = 5_000_000) -> str:
    lines: List[str] = []
    for p in sorted(Path(root).rglob("*.json")):
        if len(lines) >= limit_files:
            break
        try:
            if p.stat().st_size > max_bytes:
                lines.append(f"{p.relative_to(root)}: {p.stat().st_size} bytes (not opened)")
                continue
            doc = json.loads(p.read_text(errors="replace"))
        except (OSError, ValueError):
            continue
        lines.append(f"{p.relative_to(root)}: {_describe(doc)}")
    return "\n".join(lines) or "(none)"


def _describe(doc: Any, depth: int = 0) -> str:
    if isinstance(doc, dict):
        if depth >= 2:
            return f"object with {len(doc)} keys"
        items = list(doc.items())[:12]
        inner = ", ".join(f"{k!r}: {_describe(v, depth + 1)}" for k, v in items)
        return "{" + inner + (", ..." if len(doc) > 12 else "") + "}"
    if isinstance(doc, list):
        first = _describe(doc[0], depth + 1) if doc else ""
        return f"list of {len(doc)}" + (f", first: {first}" if first else "")
    return repr(doc)[:80]


def _manifest_summary(manifest: Dict[str, Any]) -> str:
    root = Path(manifest.get("starter_root", "/"))
    lines = []
    for e in manifest.get("entries") or []:
        try:
            rel = Path(e["path"]).relative_to(root)
        except ValueError:
            rel = Path(e["path"])
        if e.get("action") == "replace":
            lines.append(f"  {rel}: candidates see only {e.get('kept')}; withheld {e.get('withheld')}")
        elif e.get("action") == "hide":
            lines.append(f"  {rel}: hidden from candidates")
    return "\n".join(lines) or "  (none)"


def _baseline_listing(result_dir: Path) -> str:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from surrogate_setup import _result_listing  # type: ignore

        return _result_listing(result_dir)
    except Exception as exc:  # noqa: BLE001
        return f"(could not list {result_dir}: {exc})"


def builder_prompt(*, starter: Path, scorer_path: Path, baseline_dir: Path,
                   test_manifest: Dict[str, Any], feedback: str = "", min_per_set: int = 10) -> str:
    try:
        scorer_source = Path(scorer_path).read_text(errors="replace")[:_SCORER_SOURCE_CHARS]
    except OSError as exc:
        scorer_source = f"(could not read: {exc})"
    return BUILDER_USER.format(
        starter=starter, min_per_set=min_per_set, split_file=SPLIT_FILE,
        docs=documentation(starter, limit=30000, per_doc=16000),
        listing=data_listing(starter), json_peek=_json_peek(starter),
        test_manifest=_manifest_summary(test_manifest),
        scorer_path=scorer_path, scorer_source=scorer_source,
        baseline_dir=baseline_dir, baseline_listing=_baseline_listing(baseline_dir),
        feedback=feedback,
    )


# --------------------------------------------------------------------------- #
# Checking what it wrote                                                        #
# --------------------------------------------------------------------------- #

def _ids(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    return [str(v) for v in values if str(v).strip()]


def read_split(copy_dir: Path) -> Dict[str, Any]:
    try:
        doc = json.loads((Path(copy_dir) / SPLIT_FILE).read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def split_ids(split: Dict[str, Any]) -> Tuple[Set[str], Dict[str, Set[str]]]:
    train = set(_ids(split.get("train")))
    val_raw = split.get("validation")
    val = {str(k): set(_ids(v)) for k, v in val_raw.items()} if isinstance(val_raw, dict) else {}
    return train, val


def copied_files(copy_dir: Path) -> List[Path]:
    """The copy's files, relative to it, except the split record."""
    copy_dir = Path(copy_dir)
    return sorted(p.relative_to(copy_dir) for p in copy_dir.rglob("*")
                  if p.is_file() and p != copy_dir / SPLIT_FILE)


def _under(path: Path, roots: Iterable[Path]) -> bool:
    return any(path == r or r in path.parents for r in roots)


def _npz_keys(path: Path) -> List[str]:
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as z:
            return list(z.files)
    except Exception:  # noqa: BLE001
        return []


def _npz_id_rows(path: Path, all_ids: Set[str], wanted: Set[str]) -> List[str]:
    """Ids from ``wanted`` held as rows of an archive whose arrays are indexed by
    sample: a 1-D array (sample, id, name) whose values cover at least half of
    every declared id names the rows."""
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                arr = z[k]
                if arr.ndim != 1 or arr.size == 0 or arr.size > 1_000_000:
                    continue
                values = set()
                for v in arr.tolist():
                    text = str(v).strip()
                    values.add(str(int(float(text))) if text.replace(".", "", 1).lstrip("-").isdigit() else text)
                norm_all = {str(int(i)) if i.lstrip("-").isdigit() else i for i in all_ids}
                if norm_all and len(values & norm_all) >= 0.5 * len(norm_all):
                    norm_wanted = {str(int(i)) if i.lstrip("-").isdigit() else i for i in wanted}
                    return sorted(values & norm_wanted)
    except Exception:  # noqa: BLE001
        return []
    return []


def _csv_id_rows(path: Path, all_ids: Set[str], wanted: Set[str]) -> List[str]:
    """Ids from ``wanted`` that name a row of the table: the id column is one
    whose values cover at least half of every declared id."""
    try:
        with path.open(newline="") as f:
            rows = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error):
        return []
    if len(rows) < 2:
        return []
    header, body = rows[0], rows[1:]
    for i in range(len(header)):
        column = {r[i].strip() for r in body if i < len(r)}
        if all_ids and len(column & all_ids) >= 0.5 * len(all_ids):
            return sorted(column & wanted)
    return []


def _first_number(name: str) -> str:
    """The first run of digits in a file name, as a number: "SurfSol_Sample007_0.2_..."
    gives "7". Empty when the name has none."""
    digits = ""
    for ch in name:
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    return str(int(digits)) if digits else ""


def _names_sample(name: str, stem: str, ids: Set[str], numeric: bool) -> bool:
    """Whether a file or folder name identifies one of ``ids``: equal to it, or,
    when the ids are sample numbers, carrying it as the first number in the
    name (per-sample raw files such as SurfSol_Sample007_<parameters>.dat)."""
    if name in ids or stem in ids:
        return True
    return numeric and _first_number(name) in ids


def named_paths(root: Path, ids: Set[str], depth: int = 4) -> List[Path]:
    """Files and folders inside ``root`` named by one of ``ids`` (by name or
    stem, or by sample number when the ids are numbers)."""
    numeric = bool(ids) and all(i.lstrip("-").isdigit() for i in ids)
    ids = {str(int(i)) for i in ids} if numeric else ids
    out: List[Path] = []
    stack: List[Tuple[Path, int]] = [(Path(root), 0)]
    while stack:
        folder, level = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for e in entries:
            p = Path(e.path)
            if _names_sample(e.name, p.stem, ids, numeric):
                out.append(p)
                continue
            if e.is_dir(follow_symlinks=False) and level + 1 < depth:
                stack.append((p, level + 1))
    return sorted(out)


def _constant_columns_changed(starter: Path, copy_dir: Path, limit: int = 12) -> List[str]:
    """Columns of a changed table that hold one value in every row of the
    starter's file and something else in the copy. A scorer that selects its
    rows by such a column finds none in the copy and reports nan; on
    qwen_retest_20261215/palmo_r5 the stand-ins of a file whose every row read
    split=test, headline_slice=True were written with split=train,
    headline_slice=False, and the builder was told only that the score was nan.
    Facts only: some constant columns are meant to change (the stand-ins may
    come from another case), so this is shown, never enforced."""
    found: List[str] = []
    for rel in copied_files(copy_dir):
        if Path(rel).suffix.lower() != ".csv" or not (starter / rel).is_file():
            continue
        try:
            with open(starter / rel, newline="") as fh:
                rows = csv.DictReader(fh)
                orig: Dict[str, Set[str]] = {}
                for row in rows:
                    for k, v in row.items():
                        seen = orig.setdefault(k, set())
                        if len(seen) < 2:
                            seen.add(v)
            constant = {k: next(iter(v)) for k, v in orig.items() if len(v) == 1}
            if not constant:
                continue
            with open(copy_dir / rel, newline="") as fh:
                counts: Dict[str, Dict[str, int]] = {k: {} for k in constant}
                for row in csv.DictReader(fh):
                    for k in constant:
                        v = row.get(k)
                        counts[k][str(v)] = counts[k].get(str(v), 0) + 1
        except (OSError, csv.Error, UnicodeDecodeError):
            continue
        cols = []
        for k, want in constant.items():
            other = sorted(((v, n) for v, n in counts[k].items() if v != want), key=lambda x: -x[1])
            if other:
                got = ", ".join(f"{v!r} x{n}" for v, n in other[:2]) + (", ..." if len(other) > 2 else "")
                cols.append(f"{k} (starter: always {want!r}; copy: {got})")
        if cols:
            found.append(f"{rel}: " + "; ".join(cols))
    return found[:limit]


def check_copy(starter: Path, copy_dir: Path, test_manifest: Dict[str, Any]) -> List[str]:
    """Everything wrong with a copy, in words the builder can act on. Empty when
    the copy may be used."""
    import numpy as np

    starter, copy_dir = Path(starter).resolve(), Path(copy_dir)
    problems: List[str] = []
    split = read_split(copy_dir)
    if not split:
        return [f"{SPLIT_FILE} is missing from --out or is not a JSON object."]
    train, val = split_ids(split)
    all_val = set().union(*val.values()) if val else set()
    if not train:
        problems.append(f"{SPLIT_FILE} lists no remaining training samples under 'train'.")
    if not val or not all(val.values()):
        problems.append(f"{SPLIT_FILE} 'validation' must map each evaluation set to a non-empty list of ids.")
    both = sorted(train & all_val)
    if both:
        problems.append(f"{len(both)} ids are both training and validation samples, e.g. {both[:5]}.")

    files = copied_files(copy_dir)
    if not files:
        problems.append("The script wrote no changed starter file into --out.")
    for rel in files:
        if not (starter / rel).is_file():
            problems.append(f"{rel} in --out is not a file of the starter folder; --out may hold only "
                            "changed versions of existing starter files, at their own relative paths.")
    replaced = {starter / rel for rel in files}

    for e in test_manifest.get("entries") or []:
        held = Path(e["path"])
        if e.get("action") != "replace":
            continue
        rel = held.relative_to(starter)
        mine = copy_dir / rel
        if not mine.is_file():
            problems.append(f"{rel} holds the test set's targets, but --out has no changed version of it, "
                            "so the scorer would score the real test set.")
            continue
        if held.suffix != ".npz":
            continue
        ours, theirs = _npz_keys(mine), _npz_keys(held)
        if ours and set(ours) <= (train | all_val):
            # One array per sample: the copy must hold none of the real ones.
            common = sorted(set(ours) & set(theirs))
            if common:
                problems.append(f"{rel} in --out still holds real evaluation samples, e.g. {common[:5]}.")
            continue
        cols = e.get("masked_columns") or []
        names = [k for k in ours if k in theirs] if cols else \
            [k for k in (e.get("withheld") or []) if k in ours and k in theirs]
        with np.load(mine, allow_pickle=False) as a, np.load(held, allow_pickle=False) as b:
            for k in names:
                x, y = a[k], b[k]
                if cols and x.ndim and x.shape == y.shape and x.shape[-1] > max(cols):
                    x, y = x[..., cols], y[..., cols]
                if x.shape == y.shape and np.array_equal(x, y):
                    problems.append(f"{rel} in --out: '{k}' is identical to the real test targets.")
                    break

    hidden_roots = [Path(e["path"]) for e in test_manifest.get("entries") or [] if e.get("action") == "hide"]
    hidden_roots += [(starter / str(h).lstrip("/")).resolve() for h in _ids(split.get("hide"))]
    leaks: List[str] = []
    for p in sorted(starter.rglob("*")):
        if not p.is_file() or p in replaced or _under(p, hidden_roots):
            continue
        if p.suffix == ".npz":
            hit = sorted(set(_npz_keys(p)) & all_val) or _npz_id_rows(p, train | all_val, all_val)
        elif p.suffix == ".csv":
            hit = _csv_id_rows(p, train | all_val, all_val)
        else:
            continue
        if hit:
            leaks.append(f"{p.relative_to(starter)} (e.g. {hit[:3]})")
        if len(leaks) >= 8:
            break
    if leaks:
        problems.append("These starter files still hold validation samples and are neither replaced in "
                        "--out nor listed under 'hide': " + "; ".join(leaks))
    return problems


# --------------------------------------------------------------------------- #
# The three views                                                               #
# --------------------------------------------------------------------------- #

def _reveals(hides: List[Path], allowed: Set[str]) -> List[Dict[str, Any]]:
    """Inside each hidden folder, the children named by an allowed sample id."""
    out = []
    for folder in hides:
        if not folder.is_dir():
            continue
        try:
            children = sorted(Path(c.path) for c in os.scandir(folder))
        except OSError:
            continue
        for c in children:
            if c.name in allowed or c.stem in allowed:
                out.append({"path": str(c), "action": "reveal", "is_dir": c.is_dir(),
                            "reason": "a training sample's own data"})
    return out


def build_views(*, starter: Path, copy_dir: Path, view_dir: Path, private_dir: Path,
                test_manifest: Dict[str, Any], empty_file: str) -> Dict[str, Dict[str, Any]]:
    """Write the scorer, candidate and final manifests into ``view_dir``."""
    starter, copy_dir, view_dir = Path(starter).resolve(), Path(copy_dir), Path(view_dir)
    view_dir.mkdir(parents=True, exist_ok=True)
    split = read_split(copy_dir)
    train, val = split_ids(split)
    all_val = set().union(*val.values()) if val else set()
    test_entries = {Path(e["path"]): e for e in test_manifest.get("entries") or []}
    files = copied_files(copy_dir)

    scorer = {"starter_root": str(starter), "empty_file": empty_file, "entries": [
        {"path": str(starter / rel), "action": "replace", "source": str(copy_dir / rel),
         "reason": "validation copy"} for rel in files]}

    entries: List[Dict[str, Any]] = []
    for rel in files:
        original = starter / rel
        test_entry = test_entries.get(original)
        if test_entry is None:
            entries.append({"path": str(original), "action": "replace", "source": str(copy_dir / rel),
                            "reason": "validation copy: remaining training samples"})
            continue
        if test_entry.get("action") == "replace":
            dest = view_dir / "inputs" / rel
            kept, withheld = input_only_copy(
                copy_dir / rel, dest,
                keep=None if test_entry.get("masked_columns") else test_entry.get("kept"),
                mask=test_entry.get("masked_columns"))
            if kept:
                entries.append({"path": str(original), "action": "replace", "source": str(dest),
                                "kept": kept, "withheld": withheld,
                                "reason": "validation stand-ins, inputs only"})
                continue
        entries.append({"path": str(original), "action": "hide", "is_dir": False,
                        "reason": "validation stand-ins' targets"})
    replaced = {Path(e["path"]) for e in entries}
    entries += [dict(e) for p, e in test_entries.items() if p not in replaced and e.get("action") == "hide"]
    extra = [(starter / str(h).lstrip("/")).resolve() for h in _ids(split.get("hide"))]
    extra += named_paths(starter, all_val)
    covered = [Path(e["path"]) for e in entries if e.get("action") == "hide" and e.get("is_dir")]
    for p in sorted(set(extra)):
        if p.exists() and str(p).startswith(str(starter)) and p not in replaced and not _under(p, covered):
            entries.append({"path": str(p), "action": "hide", "is_dir": p.is_dir(),
                            "reason": "a validation stand-in's own data"})
    unique: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        unique.setdefault(e["path"], e)
    entries = list(unique.values())
    private = {"path": str(Path(private_dir).resolve()), "action": "hide", "is_dir": True,
               "reason": "the framework's validation targets and scores"}
    hidden_dirs = [Path(e["path"]) for e in entries if e.get("action") == "hide" and e.get("is_dir")]
    candidate = {"starter_root": str(starter), "empty_file": empty_file,
                 "entries": entries + [private] + _reveals(hidden_dirs, train)}

    test_hidden_dirs = [Path(e["path"]) for e in test_entries.values()
                        if e.get("action") == "hide" and e.get("is_dir")]
    final = {"starter_root": str(starter), "empty_file": empty_file,
             "entries": [dict(e) for e in test_entries.values()] + [private]
             + _reveals(test_hidden_dirs, train | all_val)}

    for name, doc in (("scorer_manifest.json", scorer), ("manifest.json", candidate),
                      ("final_manifest.json", final)):
        (view_dir / name).write_text(json.dumps(doc, indent=2))
    shutil.copy2(copy_dir / SPLIT_FILE, view_dir / SPLIT_FILE)
    return {"scorer": scorer, "candidate": candidate, "final": final}


# --------------------------------------------------------------------------- #
# Once per study                                                                #
# --------------------------------------------------------------------------- #

def paths(study_dir: Path) -> Dict[str, Path]:
    study_dir = Path(study_dir)
    private = study_dir / PRIVATE_DIR
    view = study_dir / VALIDATION_VIEW_DIR
    return {
        "private": private,
        "copy": private / "validation_copy",
        "baseline": private / "validation_baseline",
        "builder": private / "validation_builder",
        "scores": private / "validation_scores",
        "view": view,
        "scorer_manifest": view / "scorer_manifest.json",
        "candidate_manifest": view / "manifest.json",
        "final_manifest": view / "final_manifest.json",
        "status": view / "status.json",
    }


def ready(study_dir: Path) -> bool:
    status = load_manifest(str(paths(study_dir)["status"]))
    return bool(status.get("ok")) and paths(study_dir)["scorer_manifest"].is_file()


def _repair_feedback(code: Optional[str], problems: List[str], output: str) -> str:
    """What the builder is told after a failed attempt.

    The failed script goes FIRST and the problems LAST, ending on what to do.
    With the problems first and a 28,000-character script after them, Qwen
    returned the script it had just been shown in 10 of 10 repairs
    (qwen_retest_20261215, PALMO). With ``code`` None the script is not shown
    at all and a new one is asked for.
    """
    parts = []
    if code is not None:
        parts.append(f"\n\nYOUR PREVIOUS SCRIPT (it did not pass):\n{shown_script(code)}")
    if output.strip():
        parts.append(f"\n\nWhat it printed (tail):\n{output[-3000:]}")
    parts.append("\n\nWHY IT DID NOT PASS:\n- " + "\n- ".join(problems))
    parts.append("\n\nFix exactly these problems; check each one against the CONTRACT above. "
                 + ("Return the complete corrected script." if code is not None else
                    "Write a new, complete script from the start rather than a copy of an earlier one."))
    return "".join(parts)


def build(
    *,
    study_dir: Path,
    starter: Path,
    scorer_path: Path,
    baseline_dir: Path,
    test_manifest_path: Path,
    llm_invoke: Callable[[List[Tuple[str, str]]], str],
    smoke_test: Callable[[Path, str], Tuple[bool, str]],
    max_attempts: int = MAX_ATTEMPTS,
    strip_fences: Callable[[str], str] = lambda s: s,
) -> Dict[str, Any]:
    """Author, run and check the builder until a copy passes, then write the views.

    ``smoke_test(case_dir, scorer_manifest)`` scores the reference result in
    ``case_dir`` against the copy and says whether the scorer produced a number.
    """
    from cfd_langgraph.case_sandbox import require_contained
    require_contained("Building the validation split", study_dir)
    p = paths(study_dir)
    if ready(study_dir):
        return load_manifest(str(p["status"]))
    test_manifest = load_manifest(str(test_manifest_path))
    p["builder"].mkdir(parents=True, exist_ok=True)
    feedback = ""
    log: List[Dict[str, Any]] = []
    status: Dict[str, Any] = {"ok": False}
    earlier: Dict[str, int] = {}
    earlier_problems: Dict[str, List[str]] = {}
    for attempt in range(1, max_attempts + 1):
        prompt = builder_prompt(starter=starter, scorer_path=scorer_path, baseline_dir=baseline_dir,
                                test_manifest=test_manifest, feedback=feedback)
        try:
            code = strip_fences(llm_invoke([("system", BUILDER_SYSTEM), ("user", prompt)]))
        except Exception as exc:  # noqa: BLE001
            log.append({"attempt": attempt, "error": f"authoring failed: {exc}"})
            continue
        script = p["builder"] / f"build_validation_attempt{attempt}.py"
        script.write_text(code)
        if code in earlier:
            # Running it again would fail the same way; say so instead.
            problems = [f"this script is identical to attempt {earlier[code]}'s, which already failed: "
                        "nothing was changed. Change what caused the failure."]
            log.append({"attempt": attempt, "script": str(script), "rc": None, "problems": problems})
            print(f"[validation] builder attempt {attempt}: " + problems[0], flush=True)
            # Shown its script again, the model copied it again; ask for a new one.
            feedback = _repair_feedback(None, [*earlier_problems.get(code, []), *problems], "")
            continue
        earlier[code] = attempt
        for d in (p["copy"], p["baseline"]):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        try:
            proc = subprocess.run(
                [sys.executable, str(script), "--starter", str(starter), "--out", str(p["copy"]),
                 "--baseline-out", str(p["baseline"])],
                capture_output=True, text=True, timeout=_BUILD_TIMEOUT_S, cwd=str(p["builder"]))
            output = (proc.stdout or "")[-3000:] + "\n" + (proc.stderr or "")[-3000:]
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            output, rc = f"timed out after {_BUILD_TIMEOUT_S}s", -1
        problems = [f"the script exited with code {rc}"] if rc != 0 else \
            check_copy(starter, p["copy"], test_manifest)
        written = [f for f in p["copy"].rglob("*") if f.is_file()] + \
            [f for f in p["baseline"].rglob("*") if f.is_file()]
        if rc == 0 and not output.strip() and not written:
            # r6 of qwen_retest_20261215: the replies ended inside a comment, so
            # main() was never called; the script exited 0 having done nothing,
            # and the builder heard only that the split file was missing.
            tail = "\n".join(code.rstrip().splitlines()[-12:])
            problems.append("the script exited 0 but printed nothing and wrote no file at all, so "
                            "its main work never ran. These are its last lines:\n" + tail)
        if not problems and not any(f.is_file() for f in p["baseline"].rglob("*")):
            problems = ["the script wrote no reference result into --baseline-out."]
        smoke = ""
        if not problems:
            build_views(starter=starter, copy_dir=p["copy"], view_dir=p["view"],
                        private_dir=p["private"], test_manifest=test_manifest,
                        empty_file=str(test_manifest.get("empty_file") or "/dev/null"))
            ok, smoke = smoke_test(p["baseline"], str(p["scorer_manifest"]))
            if not ok:
                problems = ["the study's scorer, run on --baseline-out with --out laid over the "
                            f"starter's files, did not produce a score: {smoke}"]
                changed = _constant_columns_changed(starter, p["copy"])
                if changed:
                    problems.append("Columns that hold one value in every row of a starter file but "
                                    "other values in your copy. A stand-in's own inputs may differ; a "
                                    "column that records which set or subset a row belongs to must "
                                    "not (CONTRACT point 2):\n  " + "\n  ".join(changed))
                for name in ("scorer_manifest", "candidate_manifest", "final_manifest"):
                    p[name].unlink(missing_ok=True)
        earlier_problems[code] = problems
        log.append({"attempt": attempt, "script": str(script), "rc": rc, "problems": problems,
                    "smoke_test": smoke, "output_tail": output[-2000:]})
        print(f"[validation] builder attempt {attempt}: "
              + ("ok" if not problems else "; ".join(problems)[:600]), flush=True)
        if not problems:
            split = read_split(p["copy"])
            train, val = split_ids(split)
            status = {"ok": True, "attempt": attempt, "script": str(script),
                      "train_count": len(train), "validation_counts": {k: len(v) for k, v in val.items()},
                      "notes": str(split.get("notes", ""))[:1000], "smoke_test": smoke,
                      "baseline_dir": str(p["baseline"])}
            break
        feedback = _repair_feedback(code, problems, output)
    status["attempts"] = log
    p["view"].mkdir(parents=True, exist_ok=True)
    p["status"].write_text(json.dumps(status, indent=2, default=str))
    return status
