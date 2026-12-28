"""Run an OpenFOAM case on NERSC Perlmutter through the Superfacility API.

The case is prepared locally as usual, packed, copied to Perlmutter's scratch,
run there by a Slurm job, and its results copied back into the same local
case folder, so every local tool (scorers, analysis, plots) reads them as if
the case had run here.

Settings, all from the environment:
  CFD_HPC_ALLOW_SUBMIT   "1" to submit jobs. Unset, submit_case writes the job
                         script and stops (a dry run). A study submits only when
                         the person who launched it said so.
  CFD_HPC_ACCOUNT        the NERSC project charged (e.g. m4756). Required to submit.
  CFD_HPC_MAX_NODE_HOURS most node-hours one study may request in total (default 20).
  CFD_HPC_MAX_NODES      most nodes one job may ask for (default 4).
  CFD_HPC_MAX_WALLTIME   longest time limit one job may ask for (default 12:00:00).
  CFD_HPC_MAX_JOBS       most jobs one study may submit in total (default 30).
  CFD_HPC_MAX_ACTIVE_JOBS most of its jobs queued or running at once (default 10).
  CFD_HPC_NERSC_KEY      the SF API private key (default: the one .pem file in
                         ~/.superfacility). Read by this module only, never shown.
  CFD_HPC_REMOTE_ROOT    where cases go on Perlmutter (default $SCRATCH/cfd_scientist).
  CFD_HPC_OPENFOAM_SETUP shell line run in the job before the case (default: none;
                         the job is a login shell, so ~/.bashrc's OpenFOAM loads).
  CFD_HPC_MPI_LAUNCH     launcher for parallel runs (default "srun --mpi=pmix": the
                         OpenMPI 5 that OpenFOAM is built with starts through PMIx).

Every job is kept in <study>/hpc/jobs.json: what was asked, what it was
charged and where its files are. No model script may write that file
(manager/tools.py, _is_protected_artifact).

What a study can do on Perlmutter is only what this module does for it: copy
a case into a new folder of its own under <remote root>/<study>/, run
OpenFOAM in it, read a job's state, copy results back, cancel its own jobs.
- A job runs OpenFOAM programs only. Each line of `commands` (or of the case's
  Allrun) is one OpenFOAM application from ALLOWED_APPS, optionally behind the
  MPI launcher and with its output sent to a log file. Its arguments may not
  name an absolute path, a parent folder (..), a home folder (~) or an
  environment variable ($), and every argument is passed quoted, so no shell
  syntax reaches bash. No rm, cp, cd, python or shell script runs.
- The uploaded case may not hold a symbolic link (it would lead out of the
  case folder), a compiled library, or OpenFOAM's ways to run code from a
  dictionary (codeStream, #calc, coded types, systemCall).
- status, fetch, rerun and cancel act only on jobs in this study's ledger,
  and only inside the folder that job was given.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import re
import shlex
import subprocess
import tarfile
import time
import uuid
from contextlib import contextmanager
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from cfd_langgraph import skipped_equations

MACHINE = "perlmutter"
CORES_PER_NODE = 128          # Perlmutter CPU node, physical cores
CHUNK = 16 * 1024 * 1024      # the SF API refuses an upload body over ~16-32 MB (413)
QOS = ("regular", "debug", "shared", "preempt")
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
            "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE")
# What `fetch_results` brings back. Field files of a large 3-D case are
# gigabytes per time; the light set is what scoring and analysis usually read.
FETCH = ("light", "latest", "all")

# The programs a job may run: OpenFOAM-10's applications (the version built on
# Perlmutter), each of which reads and writes inside its case folder.
ALLOWED_APPS = frozenset("""
adiabaticFlameT adjointShapeOptimisationFoam ansysToFoam applyBoundaryLayer attachMesh autoPatch
autoRefineMesh blockMesh boundaryFoam boxTurb buoyantFoam buoyantReactingFoam cavitatingFoam
changeDictionary checkMesh chemFoam chtMultiRegionFoam collapseEdges combinePatchFaces
compressibleInterFoam compressibleMultiphaseInterFoam createBaffles createNonConformalCouples
createPatch decomposePar denseParticleFoam dnsFoam driftFluxFoam dsmcFoam dsmcInitialise
electrostaticFoam extrude2DMesh extrudeMesh extrudeToRegionMesh faceAgglomerate flattenMesh
foamDictionary foamFormatConvert foamListTimes foamToVTK icoFoam insideCells interFoam
interMixingFoam laplacianFoam magneticFoam mapFields mapFieldsPar mergeBaffles mergeMeshes mhdFoam
mirrorMesh moveMesh multiphaseEulerFoam multiphaseInterFoam orientFaceZone particleFoam
patchSummary pimpleFoam pisoFoam polyDualMesh porousSimpleFoam postProcess potentialFoam
potentialFreeSurfaceFoam reactingFoam reconstructPar reconstructParMesh redistributePar
refineHexMesh refinementLevel refineMesh refineWallLayer removeFaces renumberMesh rhoCentralFoam
rhoParticleFoam rhoPimpleFoam rhoPorousSimpleFoam rhoSimpleFoam rotateMesh scalarTransportFoam
selectCells setAtmBoundaryLayer setFields setsToZones setWaves shallowWaterFoam simpleFoam
singleCellMesh snappyHexMesh solidDisplacementFoam solidEquilibriumDisplacementFoam splitBaffles
splitCells splitMesh splitMeshRegions SRFPimpleFoam SRFSimpleFoam stitchMesh subsetMesh
surfaceFeatures temporalInterpolate thermoFoam topoSet transformPoints twoLiquidMixingFoam
viewFactorsGen XiFoam zipUpMesh
""".split()) | frozenset(os.environ.get("CFD_HPC_EXTRA_APPS", "").split())

# OpenFOAM's ways to compile and run code named in a dictionary, or to run a
# shell command from a function object. None is needed to run a case.
FORBIDDEN_WORDS = ("codeStream", "#calc", "coded", "codeInclude", "codeOptions", "codeLibs",
                   "dynamicCode", "systemCall")
BINARY_SUFFIXES = (".so", ".a", ".o", ".dylib")
# This framework's own notes in a case folder: no solver input, not uploaded.
# Their prose tripped the check above on a pitching-wing case.
_OWN_NOTES = frozenset({"run_result.json", "setup_check.json", ".foamagent_state.json", ".case_scripts.json"})
# Lines of a stock OpenFOAM Allrun that only set it up; skipped, not run.
_ALLRUN_PREAMBLE = frozenset({'cd ${0%/*} || exit 1', 'cd "${0%/*}" || exit 1',
                              'cd ${0%/*} || exit 1    # Run from this directory'})


def _forbidden_word(text: str) -> str:
    """The first forbidden word in ``text``, not counting one that only ends a
    longer word ("encoded")."""
    for word in FORBIDDEN_WORDS:
        at = text.find(word)
        while at >= 0:
            if at == 0 or not text[at - 1].isalnum():
                return word
            at = text.find(word, at + 1)
    return ""


def _bad_argument(token: str) -> str:
    """Why an argument of a job command may lead outside its case folder ('' if not)."""
    if token and all(c in ";&|<>()" for c in token):
        return "shell syntax (one OpenFOAM program per line, nothing chained)"
    if token.startswith("/"):
        return "an absolute path"
    if token.startswith("~"):
        return "a home folder"
    if "$" in token:
        return "an environment variable"
    if ".." in token.replace("\\", "/").split("/"):
        return "a parent folder (..)"
    word = _forbidden_word(token)
    if word:
        return f"'{word}'"
    return ""


def _plain_file_name(name: str) -> bool:
    return bool(name) and not name.startswith(".") and all(c.isalnum() or c in "._-" for c in name)


@lru_cache(maxsize=None)
def _app_options(app: str) -> frozenset:
    """The options `app -help` lists in this machine's OpenFOAM 10 (the version
    on Perlmutter); empty when that cannot be read, and nothing is then checked."""
    from cfd_langgraph.foam_native.openfoam_env import resolve_openfoam_env

    try:
        env = resolve_openfoam_env(os.environ.get("WM_PROJECT_DIR", ""))
        if env.get("WM_PROJECT_VERSION") != "10":
            return frozenset()
        res = subprocess.run([app, "-help"], env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError, RuntimeError):
        return frozenset()
    if res.returncode != 0 or "options:" not in res.stdout:
        return frozenset()
    words = (line.split() for line in res.stdout.split("options:", 1)[1].splitlines() if line.startswith("  -"))
    return frozenset(w[0] for w in words)


def _unknown_option(tokens: List[str]) -> str:
    """Why the application would stop at once on one of its options, or ''.
    `foamDictionary -case stationary ...` ended the SST start of
    pitching_wing_rans_vs_iddes_20261214 21 s into a job that had queued 5 h."""
    # A solver's -postProcess mode takes options its -help does not list.
    known = frozenset() if "-postProcess" in tokens else _app_options(tokens[0])
    for before, token in zip(tokens, tokens[1:]):
        # Not a value like -0.5, nor the value of the option before it (-set -x).
        if known and re.fullmatch(r"-[A-Za-z][\w-]*", token) and token not in known and before not in ("-set", "-add", "-merge"):
            return (f"{tokens[0]} has no option {token} in OpenFOAM 10, so the job would fail at that line; "
                    f"it has {' '.join(sorted(known))}")
    return ""


_DICT_BLOCKS = frozenset("""
    functions solvers relaxationFactors PIMPLE SIMPLE PISO ddtSchemes gradSchemes divSchemes
    laplacianSchemes interpolationSchemes snGradSchemes wallDist fluxRequired boundaryField
    RAS LES DebugSwitches InfoSwitches OptimisationSwitches
""".split())


def _dotted_entry(tokens: List[str]) -> str:
    """Why a foamDictionary -entry would miss its target, or ''. OpenFOAM 10 joins
    nested names with '/'; 'ddtSchemes.default' exits 0 and adds a stray entry."""
    if tokens[0] != "foamDictionary":
        return ""
    for before, token in zip(tokens, tokens[1:]):
        block, dot, rest = token.partition(".")
        if before == "-entry" and dot and block in _DICT_BLOCKS:
            return (f"OpenFOAM 10 separates nested entries with '/', so -entry {token!r} would not reach "
                    f"{rest!r} inside {block}; name each level with '/', starting '{block}/'")
    return ""


def check_commands(text: str, mpi_launch: str) -> Tuple[str, str]:
    """The job's command lines, each checked and re-quoted; (script, '') or ('', why).

    A line is: [launcher [-n N] [-N N]] <OpenFOAM application> [arguments]
    [> log.name [2>&1]]. Blank lines and comments are dropped."""
    launch = shlex.split(mpi_launch)
    out: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line in _ALLRUN_PREAMBLE:
            continue
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            return "", f"line {line!r}: {exc}"
        tail: List[str] = []
        if tokens and tokens[-1] == "2>&1":
            tail = ["2>&1"]
            tokens = tokens[:-1]
        if len(tokens) >= 2 and tokens[-2] in (">", ">>"):
            if not _plain_file_name(tokens[-1]):
                return "", f"line {line!r}: output may only go to a file in the case folder, like log.pimpleFoam"
            tail = [tokens[-2], shlex.quote(tokens[-1])] + tail
            tokens = tokens[:-2]
        elif tail:
            return "", f"line {line!r}: 2>&1 needs a log file before it (> log.name 2>&1)"
        head: List[str] = []
        if launch and tokens[:len(launch)] == launch:
            head = list(launch)
            tokens = tokens[len(launch):]
            while tokens and tokens[0] in ("-n", "--ntasks", "-N", "--nodes"):
                if len(tokens) < 2 or not tokens[1].isdigit():
                    return "", f"line {line!r}: {tokens[0]} needs a whole number"
                head += tokens[:2]
                tokens = tokens[2:]
        if not tokens:
            return "", f"line {line!r}: no program to run"
        if tokens[0] not in ALLOWED_APPS:
            return "", (f"line {line!r}: {tokens[0]!r} is not an OpenFOAM application this job may run. A "
                        "Perlmutter job runs OpenFOAM programs only, one per line, e.g. "
                        f"'{mpi_launch} -n 480 pimpleFoam -parallel > log.pimpleFoam 2>&1' or "
                        "'foamDictionary system/controlDict -entry endTime -set 0.4'; edit files here "
                        "before submitting instead")
        if launch and not head and "-parallel" in tokens[1:]:
            return "", (f"line {line!r}: -parallel without a launcher starts one process, which OpenFOAM "
                        "refuses, and the job stops there; write "
                        f"'{mpi_launch} -n <ranks> {tokens[0]} -parallel ...'")
        for token in tokens[1:]:
            why = _bad_argument(token)
            if why:
                return "", f"line {line!r}: argument {token!r} names {why}; a job stays inside its case folder"
        why = _unknown_option(tokens) or _dotted_entry(tokens)
        if why:
            return "", f"line {line!r}: {why}"
        out.append(" ".join([*(shlex.quote(t) for t in head), *(shlex.quote(t) for t in tokens), *tail]))
    if not out:
        return "", "no command to run"
    return "\n".join(out), ""


def needed_files(cmds: str) -> List[str]:
    """The files checked commands cannot start without, relative to the job's
    folder: the controlDict of each -case, and the system/ or constant/ file
    foamDictionary edits, which no program a job may run creates. Also a saved
    processorN/<time>/<field> read before anything in the job could write it:
    pointDisplacement, which solid-body motion never saves, ended the SA steady
    start of pitching_wing_rans_vs_iddes_20261214 23 s in (job 64073669)."""
    out: List[str] = []
    only_read = True
    for line in cmds.splitlines():
        tokens = shlex.split(line)
        only_read = only_read and tokens[:1] in (["foamDictionary"], ["foamListTimes"])
        for before, token in zip(tokens, tokens[1:]):
            if before == "-case":
                out.append(f"{token.rstrip('/')}/system/controlDict")
            if before == "foamDictionary" and ({"system", "constant"} & set(token.split("/")[:-1])
                                               or only_read and re.match(r"processor\d+/", token)):
                out.append(token)
    return list(dict.fromkeys(out))


def solving_cases(cmds: str) -> List[str]:
    """The case folders ("." for the job's own) checked commands solve in."""
    out: List[str] = []
    for line in cmds.splitlines():
        tokens = shlex.split(line)
        if any(t.endswith("Foam") and t in ALLOWED_APPS for t in tokens) and "-postProcess" not in tokens:
            out.append(tokens[tokens.index("-case") + 1].rstrip("/") if "-case" in tokens[:-1] else ".")
    return list(dict.fromkeys(out))


def _job_logs(cmds: str) -> List[str]:
    """The log files a job's checked commands write."""
    out: List[str] = []
    for line in cmds.splitlines():
        tokens = shlex.split(line)
        out += [b for a, b in zip(tokens, tokens[1:]) if a == ">" and b.startswith("log.")]
    return list(dict.fromkeys(out))


def _not_solved(pm: Any, rec: Dict[str, Any], folder: str) -> List[str]:
    """What to say about equations this job is not solving, from its logs."""
    logs = _job_logs(str(rec.get("commands") or ""))
    if not logs:
        return []
    _, out = run_remote(pm, f"cd {shlex.quote(folder)} && " + "; ".join(
        f"echo LOG {shlex.quote(l)}; [ -f {shlex.quote(l)} ] && {skipped_equations.command(shlex.quote(l))}"
        for l in logs) + "; true")
    tables: Dict[str, List[str]] = {}
    current = ""
    for line in out.splitlines():
        if line.startswith("LOG "):
            current = line[len("LOG "):].strip()
        elif current:
            tables.setdefault(current, []).append(line)
    found = {l: skipped_equations.not_solved("\n".join(t)) for l, t in tables.items()}
    return [skipped_equations.advice(f, l) for l, f in found.items() if f]


def _missing_message(missing: List[str], top: List[str], where: str) -> str:
    return (f"the commands use {', '.join(missing)}, which {where} does not have, so the job would fail at once. "
            f"Paths are relative to that folder, which holds: {', '.join(top[:40]) or 'nothing'}")


def check_case_files(case_dir: Path, decomposed: bool) -> str:
    """Why the case may not be uploaded ('' when it may): a symbolic link, a
    compiled library, or a dictionary that runs code."""
    case_dir = Path(case_dir)
    for root, dirs, files in os.walk(case_dir):
        rel_root = Path(root).relative_to(case_dir)
        if rel_root == Path(".") and not decomposed:
            dirs[:] = [d for d in dirs if not d.startswith("processor")]
        for name in list(dirs) + files:
            path = Path(root) / name
            rel = path.relative_to(case_dir)
            if path.is_symlink():
                # A link within the case (a sub-case sharing the mesh) arrives
                # as it is and still points at its file there. Refusing it kept
                # the SST start of pitching_wing_rans_vs_iddes_20261214 unsent.
                inside = path.exists() and path.resolve().is_relative_to(Path(case_dir).resolve())
                if inside and not os.path.isabs(os.readlink(path)):
                    continue
                return f"{rel} is a symbolic link to outside the case; copy the file into the case instead"
            if name in dirs or (Path(root) == Path(case_dir) and name in _OWN_NOTES):
                continue
            if name.lower().endswith(BINARY_SUFFIXES):
                return f"{rel} is a compiled library; a Perlmutter case may not carry one"
            word = _file_has_forbidden_word(path)
            if word:
                return (f"{rel} contains '{word}' (code run from a dictionary or a shell call from a "
                        "function object), which a Perlmutter case may not use; remove it")
    return ""


def _file_has_forbidden_word(path: Path) -> str:
    import gzip
    opener = gzip.open if path.name.endswith(".gz") else open
    longest = max(len(w) for w in FORBIDDEN_WORDS)
    try:
        with opener(path, "rb") as fh:
            carry = b""
            while True:
                block = fh.read(4 * 1024 * 1024)
                if not block:
                    return ""
                text = (carry + block).decode("latin-1")
                word = _forbidden_word(text)
                if word:
                    return word
                carry = (carry + block)[-longest - 1:]
    except (OSError, EOFError):
        return ""


@dataclass
class HpcConfig:
    allow_submit: bool
    account: str
    max_node_hours: float
    max_nodes: int
    max_walltime_s: int
    max_jobs: int
    max_active_jobs: int
    key: Optional[Path]
    remote_root: str
    openfoam_setup: str
    mpi_launch: str

    @classmethod
    def from_env(cls) -> "HpcConfig":
        key = os.environ.get("CFD_HPC_NERSC_KEY", "").strip()
        if key:
            key_path: Optional[Path] = Path(key).expanduser()
        else:
            # Iris hands out PEM or JWK (saved as .json); sfapi_client reads both.
            keydir = Path.home() / ".superfacility"
            keys = sorted(list(keydir.glob("*.pem")) + list(keydir.glob("*.json")))
            key_path = keys[0] if len(keys) == 1 else None
        return cls(
            allow_submit=os.environ.get("CFD_HPC_ALLOW_SUBMIT", "") == "1",
            account=os.environ.get("CFD_HPC_ACCOUNT", "").strip(),
            max_node_hours=float(os.environ.get("CFD_HPC_MAX_NODE_HOURS", "20")),
            max_nodes=int(os.environ.get("CFD_HPC_MAX_NODES", "4")),
            max_walltime_s=parse_walltime(os.environ.get("CFD_HPC_MAX_WALLTIME", "12:00:00")),
            max_jobs=int(os.environ.get("CFD_HPC_MAX_JOBS", "30")),
            max_active_jobs=int(os.environ.get("CFD_HPC_MAX_ACTIVE_JOBS", "10")),
            key=key_path,
            remote_root=os.environ.get("CFD_HPC_REMOTE_ROOT", "").strip(),
            openfoam_setup=os.environ.get("CFD_HPC_OPENFOAM_SETUP", "").strip(),
            mpi_launch=os.environ.get("CFD_HPC_MPI_LAUNCH", "srun --mpi=pmix").strip() or "srun --mpi=pmix",
        )


def parse_walltime(value: Any) -> int:
    """Seconds in a Slurm time limit: minutes, MM:SS, HH:MM:SS or D-HH:MM:SS."""
    text = str(value).strip()
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [int(p) for p in text.split(":")]
    if len(parts) == 1:
        secs = parts[0] * 60
    elif len(parts) == 2:
        secs = parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        secs = parts[0] * 3600 + parts[1] * 60 + parts[2]
    else:
        raise ValueError(f"not a time limit: {value!r}")
    return days * 86400 + secs


def format_walltime(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    return f"{h:02d}:{rem // 60:02d}:{rem % 60:02d}"


def node_hours(nodes: int, ntasks: int, qos: str, walltime_s: int) -> float:
    """What a job can be charged at most: the shared QOS bills the cores it
    holds as a fraction of a node, every other QOS whole nodes."""
    share = min(1.0, ntasks / CORES_PER_NODE) if qos == "shared" else float(nodes)
    return round(share * walltime_s / 3600.0, 3)


# ---------------------------------------------------------------- the ledger

def _ledger_path(out_dir: Path) -> Path:
    return Path(out_dir) / "hpc" / "jobs.json"


def load_jobs(out_dir: Path) -> List[Dict[str, Any]]:
    p = _ledger_path(out_dir)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return []


def _save_jobs(out_dir: Path, jobs: List[Dict[str, Any]]) -> None:
    p = _ledger_path(out_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=2))
    tmp.replace(p)


@contextmanager
def _ledger_lock(out_dir: Path) -> Iterator[None]:
    """Held for each read-change-write of the ledger, never across a remote call."""
    lock = _ledger_path(out_dir).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _update_job(out_dir: Path, job_id: str, **changes: Any) -> None:
    """Write some fields of one job into the ledger as it is now. Writing back
    a list read before a remote call erased every job submitted meanwhile: five
    jobs of pitching_wing_rans_vs_iddes_20261214 were lost, and not charged."""
    with _ledger_lock(out_dir):
        jobs = load_jobs(out_dir)
        for j in jobs:
            if j.get("job_id") is not None and str(j["job_id"]) == str(job_id):
                j.update(changes)
        _save_jobs(out_dir, jobs)


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, TypeError, ValueError):
        return False
    except OSError:
        pass
    return True


def _submitting(j: Dict[str, Any]) -> bool:
    return j.get("job_id") is None and j.get("state") == "SUBMITTING"


def _drop_reservation(out_dir: Path, reservation: str) -> None:
    with _ledger_lock(out_dir):
        _save_jobs(out_dir, [j for j in load_jobs(out_dir) if j.get("reservation") != reservation])


def _job_record(out_dir: Path, job_id: str) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    jobs = load_jobs(out_dir)
    return jobs, next((j for j in jobs if str(j.get("job_id")) == str(job_id)), None)


def charged_node_hours(jobs: List[Dict[str, Any]]) -> float:
    """Node-hours this study has spent or holds: the measured charge of a
    finished job, the requested maximum of one still queued, running or being
    submitted."""
    total = 0.0
    for j in jobs:
        if j.get("job_id") is None and not _submitting(j):
            continue
        total += float(j["used_node_hours"] if j.get("used_node_hours") is not None
                       else j.get("requested_node_hours", 0.0))
    return round(total, 3)


# ------------------------------------------------------------ the connection

@contextmanager
def connect(cfg: HpcConfig) -> Iterator[Any]:
    """The Perlmutter compute resource, authenticated with the SF API key."""
    from sfapi_client import Client
    from sfapi_client.compute import Machine

    if cfg.key is None or not cfg.key.is_file():
        raise RuntimeError(
            "No NERSC Superfacility API key: set CFD_HPC_NERSC_KEY, or keep exactly one .pem or .json "
            "file in ~/.superfacility")
    # A bare Client() does not load the key file; it has to be passed.
    with Client(key=cfg.key) as client:
        pm = client.compute(Machine.perlmutter)
        # submit_job waits for its own task through this method, without end.
        # pm is a pydantic model, which refuses a plain attribute assignment.
        object.__setattr__(pm, "_wait_for_task", lambda task_id: _submit_task_result(pm, task_id))
        yield client, pm


class NerscNoAnswer(TimeoutError):
    """NERSC took a command and never said it had ended."""


# How long a remote command may stay unfinished: a short one, and one that packs,
# unpacks or splits a case.
COMMAND_WAIT_S = 600
FILES_WAIT_S = 3600


def _finish_task(task: Any, limit_s: float) -> Any:
    """Poll a NERSC task until it ends, for at most limit_s. The client's own
    wait has no limit: one status check that NERSC never finished held the
    pitching study from midnight to 09:30, past the end of the job it was
    waiting for (pitching_wing_rans_vs_iddes_20261214)."""
    deadline = time.monotonic() + limit_s
    while True:
        task.update()
        status = str(getattr(task.status, "value", task.status) or "").upper()
        if status in ("COMPLETED", "CANCELLED", "FAILED"):
            return task
        if time.monotonic() >= deadline:
            raise NerscNoAnswer(f"NERSC still reports the command as {status or 'unknown'} after {limit_s:g} s")
        time.sleep(1)


def _submit_task_result(pm: Any, task_id: Any) -> Any:
    """What the client's Compute._wait_for_task returns, with a time limit."""
    from sfapi_client.compute import CommandTask
    from sfapi_client.exceptions import SfApiError

    try:
        task = _finish_task(CommandTask(compute=pm, id=task_id), COMMAND_WAIT_S)
    except NerscNoAnswer as exc:
        raise NerscNoAnswer(f"{exc}. The job may have been submitted all the same: call hpc_overview, which "
                            "lists it if it was, before submitting again") from exc
    if str(getattr(task.status, "value", task.status)).upper() == "FAILED":
        raise SfApiError(str(task.result))
    return task.result


def run_remote(pm: Any, command: str, limit_s: float = COMMAND_WAIT_S) -> Tuple[int, str]:
    """One command on a Perlmutter login node, as a login shell (so ~/.bashrc
    and its modules load). Returns (exit code, output).

    Not Compute.run(): it raises on a non-zero exit, and on stderr noise when
    the API gives no exit code, which Lmod's module messages are."""
    task = pm._run_task(f"bash -lc {shlex.quote(command)}")
    _finish_task(task, limit_s)
    result = task.result
    code = getattr(result, "exit_code", None)
    out = (getattr(result, "output", "") or "") + (getattr(result, "error", "") or "")
    return (0 if code is None else int(code)), out


def _remote_root(pm: Any, cfg: HpcConfig) -> str:
    if cfg.remote_root:
        return cfg.remote_root.rstrip("/")
    code, out = run_remote(pm, 'echo "ROOT=$SCRATCH"')
    root = next((l[5:].strip() for l in out.splitlines() if l.startswith("ROOT=")), "")
    if code != 0 or not root:
        raise RuntimeError(f"could not read $SCRATCH on Perlmutter: {out[-500:]}")
    return root.rstrip("/") + "/cfd_scientist"


# ------------------------------------------------------------- file transfer

def pack_case(case_dir: Path, decomposed: bool = False) -> bytes:
    """The case as a .tar.gz; its processor* folders only when decomposed
    (a large mesh split here saves the job the serial decomposePar)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for child in sorted(Path(case_dir).iterdir()):
            if child.name in _OWN_NOTES or (child.name.startswith("processor") and not decomposed):
                continue
            tf.add(child, arcname=f"{Path(case_dir).name}/{child.name}")
    return buf.getvalue()


def upload_bytes(pm: Any, data: bytes, remote_dir: str, name: str) -> None:
    """Copy data to remote_dir/name in CHUNK pieces, joined and checked there."""
    [d] = pm.ls(remote_dir, directory=True)
    parts = []
    for i in range(0, max(1, len(data)), CHUNK):
        piece = io.BytesIO(data[i:i + CHUNK])
        piece.filename = f"{name}.part{len(parts):04d}"
        d.upload(piece)
        parts.append(piece.filename)
    want = hashlib.sha256(data).hexdigest()
    code, out = run_remote(pm, f"cd {shlex.quote(remote_dir)} && cat {' '.join(parts)} > {shlex.quote(name)}"
                               f" && rm -f {' '.join(parts)} && sha256sum {shlex.quote(name)}",
                           limit_s=FILES_WAIT_S)
    if code != 0 or want not in out:
        raise RuntimeError(f"upload of {name} did not arrive intact: {out[-500:]}")


def download_file(pm: Any, remote_file: str) -> bytes:
    """remote_file's bytes, moved in CHUNK pieces and checked."""
    q = shlex.quote(remote_file)
    code, out = run_remote(pm, f"rm -f {q}.part* && split -b {CHUNK} -d -a 4 {q} {q}.part"
                               f" && sha256sum {q} && ls -1 {q}.part*", limit_s=FILES_WAIT_S)
    if code != 0:
        raise RuntimeError(f"could not prepare {remote_file} for download: {out[-500:]}")
    lines = out.split()
    want = lines[0]
    parts = sorted(l for l in lines if l.startswith(remote_file + ".part"))
    data = b""
    for part in parts:
        [f] = pm.ls(part)
        data += f.download(binary=True).read()
    run_remote(pm, f"rm -f {q}.part*")
    if hashlib.sha256(data).hexdigest() != want:
        raise RuntimeError(f"download of {remote_file} arrived corrupted")
    return data


# ---------------------------------------------------------------- the job

def default_commands(case_dir: Path, ntasks: int, mpi_launch: str) -> str:
    """The Allrun's lines when the case has one (each checked as
    check_commands does; the file itself is never executed); otherwise its
    controlDict application, decomposed and run in parallel when it has more
    than one task."""
    allrun = Path(case_dir) / "Allrun"
    if allrun.is_file():
        script, why = check_commands(allrun.read_text(errors="replace"), mpi_launch)
        if why:
            raise ValueError(f"the case's Allrun cannot run on Perlmutter: {why}. Give the commands "
                             "instead, one OpenFOAM program per line")
        return script
    app = ""
    cd = Path(case_dir) / "system" / "controlDict"
    if cd.is_file():
        m = re.search(r"^\s*application\s+(\w+)\s*;", cd.read_text(errors="ignore"), re.M)
        app = m.group(1) if m else ""
    if not app:
        raise ValueError("the case has neither an Allrun nor an application in system/controlDict; "
                         "give the commands to run")
    if app not in ALLOWED_APPS:
        raise ValueError(f"{app} is not an OpenFOAM application a Perlmutter job may run")
    if ntasks <= 1:
        return f"{app} > log.{app} 2>&1"
    return "\n".join([
        f"if [ ! -d processor{ntasks - 1} ] || [ -d processor{ntasks} ]; then",
        f"  foamDictionary -entry numberOfSubdomains -set {ntasks} system/decomposeParDict",
        "  decomposePar -force > log.decomposePar 2>&1",
        "fi",
        f"{mpi_launch} -n {ntasks} {app} -parallel > log.{app} 2>&1",
        "reconstructPar > log.reconstructPar 2>&1",
    ])


def job_script(*, account: str, qos: str, nodes: int, ntasks: int, walltime_s: int, name: str,
               remote_case: str, commands: str, openfoam_setup: str, after: str = "") -> str:
    """The Slurm script. The run's exit code goes to hpc_exit.txt so a failed
    solver is told apart from a job that was killed. after: a job id this one
    waits for (it starts once that job ends, however it ended)."""
    sizing = ([f"#SBATCH -n {ntasks}", "#SBATCH -c 2"] if qos == "shared"
              else [f"#SBATCH -N {nodes}", f"#SBATCH --ntasks-per-node {max(1, math.ceil(ntasks / nodes))}"])
    return "\n".join([
        "#!/bin/bash -l",
        f"#SBATCH -A {account}",
        "#SBATCH -C cpu",
        f"#SBATCH -q {qos}",
        *sizing,
        f"#SBATCH -t {format_walltime(walltime_s)}",
        f"#SBATCH -J {name}",
        *([f"#SBATCH --dependency=afterany:{int(after)}"] if after else []),
        f"#SBATCH -D {remote_case}",  # sacct's WorkDir then says which folder a job is for
        f"#SBATCH -o {remote_case}/slurm-%j.out",
        f"cd {shlex.quote(remote_case)}",
        # An earlier job's code (left in this folder, or uploaded with the case)
        # would read as this one's while it is still running.
        "rm -f hpc_exit.txt",
        openfoam_setup,
        'echo "host $(hostname) start $(date -Is) OpenFOAM ${WM_PROJECT_VERSION:-not loaded}"',
        "(",
        "set -e",
        commands,
        ")",
        "rc=$?",
        'echo "$rc" > hpc_exit.txt',
        'echo "exit $rc end $(date -Is)"',
        "exit $rc",
        "",
    ])


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:60] or "case"


def _over_limits(jobs: List[Dict[str, Any]], cost: float, cfg: HpcConfig) -> str:
    """Why a job of this cost may not be submitted now, or ''."""
    spent = charged_node_hours(jobs)
    if spent + cost > cfg.max_node_hours:
        return (f"this job could cost {cost} node-hours; the study has {spent} of its "
                f"{cfg.max_node_hours} committed (CFD_HPC_MAX_NODE_HOURS). Ask for fewer nodes or less "
                "time, or finish with the results you have.")
    count = sum(1 for j in jobs if j.get("job_id") is not None or _submitting(j))
    if count >= cfg.max_jobs:
        return (f"this study has submitted {count} jobs, its maximum (CFD_HPC_MAX_JOBS); "
                "finish with the results you have")
    return ""


def _continues_from(pm: Any, remote: str) -> Dict[str, Any]:
    """What an earlier job left in its processor folders at the last saved time,
    {} when it is not decomposed. A helper told to check all 480 folders before it
    continued a run had no tool for it, and cancelled and resubmitted a good job
    four times (pitching_wing_rans_vs_iddes_20261214, 64072765 to 64073413)."""
    # About 40 s for 480 folders; a scan cut short reports nothing, not missing files.
    command = (f"cd {shlex.quote(remote)} && [ -d processor0 ] && set -o pipefail && "
               "t=$(ls processor0 | grep -E '^[0-9.]+(e-?[0-9]+)?$' | sort -g | tail -1) && "
               "echo \"TIME=$t\" && echo \"FOLDERS=$(ls -d processor[0-9]* | wc -l)\" && "
               "{ timeout 120 find processor[0-9]*/ -maxdepth 0 -printf \"%p$t\\n\" | "
               "xargs -P 8 -n 60 sh -c 'for d; do [ -d \"$d\" ] && find \"$d\" -maxdepth 1 -type f -size +0 "
               "-printf \"FILE=%f\\n\"; done; true' sh | sort | uniq -c; } && echo DONE=1")
    try:
        _, out = run_remote(pm, command, limit_s=FILES_WAIT_S)
    except Exception:  # the report is extra: the job goes in without it
        return {}
    if "DONE=1" not in out:
        return {}
    time_name, folders, files = "", 0, {}
    for line in out.splitlines():
        head, eq, value = line.strip().partition("=")
        if not eq:
            continue
        if head == "TIME":
            time_name = value
        elif head == "FOLDERS" and value.strip().isdigit():
            folders = int(value)
        elif head.endswith(" FILE") and head.split()[0].isdigit():
            files[value] = int(head.split()[0])
    if not time_name or not folders:
        return {}
    return {"last_saved_time": time_name, "processor_folders": folders,
            "files_in_every_folder": sorted(f for f, n in files.items() if n == folders),
            "files_missing_or_empty_in_some": {f: folders - n for f, n in sorted(files.items()) if n != folders}}


def submit_case(out_dir: Path, case_dir: Path, *, nodes: int = 1, ntasks: int = 0, time_limit: str = "01:00:00",
                qos: str = "regular", commands: str = "", label: str = "",
                decomposed: bool = False, rerun_of: str = "", after: str = "") -> Dict[str, Any]:
    """Copy the case to Perlmutter and submit it. See the module docstring for
    the settings that gate and bound it. rerun_of: the id of an earlier job of
    this study whose copy on Perlmutter is run again (no new upload); the
    commands then run in that folder, after whatever the earlier job left.
    after: the id of a job this one waits for, to chain long runs past the
    wall-clock limit (use with rerun_of so both run in the same folder)."""
    from cfd_langgraph.case_sandbox import Refused, require_contained
    cfg = HpcConfig.from_env()
    case_dir = Path(case_dir)
    # A solver the agent added is built and tested on this machine only, and
    # runs only in the cases that name it here (cfd_langgraph.shelf_agent).
    from cfd_langgraph.shelf_agent import named_by_case

    added = named_by_case(case_dir, commands)
    if added:
        return {"ok": False, "error": f"this case or its commands use, or may use, {', '.join(added)}: a solver "
                                      "added and tested by the agent on this machine; such a case runs here, "
                                      "not on Perlmutter"}
    # Nor does any case of a study exposed to solver code nobody reviewed: its
    # files would run there outside the sandbox they run in here.
    try:
        require_contained("Perlmutter submission", out_dir, case_dir)
    except Refused as exc:
        return {"ok": False, "error": str(exc)}
    if qos not in QOS:
        return {"ok": False, "error": f"qos must be one of {QOS}"}
    walltime_s = parse_walltime(time_limit)
    if walltime_s > cfg.max_walltime_s:
        return {"ok": False, "error": f"time limit {time_limit} is over this study's maximum "
                                      f"{format_walltime(cfg.max_walltime_s)} (CFD_HPC_MAX_WALLTIME)"}
    if qos == "shared":
        nodes = 1
        ntasks = ntasks or 1
        if ntasks > CORES_PER_NODE // 2:
            return {"ok": False, "error": "the shared QOS holds at most half a node; use regular"}
    else:
        ntasks = ntasks or nodes * CORES_PER_NODE
    if nodes > cfg.max_nodes:
        return {"ok": False, "error": f"{nodes} nodes is over this study's maximum {cfg.max_nodes} "
                                      "(CFD_HPC_MAX_NODES)"}
    cost = node_hours(nodes, ntasks, qos, walltime_s)
    why = _over_limits(load_jobs(out_dir), cost, cfg)
    if why:
        return {"ok": False, "error": why}
    if commands.strip():
        cmds, why = check_commands(commands, cfg.mpi_launch)
        if why:
            return {"ok": False, "error": why}
    else:
        try:
            cmds = default_commands(case_dir, ntasks, cfg.mpi_launch)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = _safe_name(label or case_dir.name)
    record: Dict[str, Any] = {
        "job_id": None, "case": str(case_dir), "label": label, "qos": qos, "nodes": nodes,
        "ntasks": ntasks, "time_limit": format_walltime(walltime_s), "account": cfg.account,
        "requested_node_hours": cost, "used_node_hours": None, "commands": cmds,
        "created": stamp, "state": "DRY_RUN", "fetched": [],
    }
    if not cfg.allow_submit or not cfg.account:
        script = job_script(account=cfg.account or "<CFD_HPC_ACCOUNT>", qos=qos, nodes=nodes, ntasks=ntasks,
                            walltime_s=walltime_s, name=name, remote_case="<remote case folder>",
                            commands=cmds, openfoam_setup=cfg.openfoam_setup)
        dest = Path(out_dir) / "hpc" / f"dry_run_{name}_{stamp}.sh"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(script)
        with _ledger_lock(out_dir):
            _save_jobs(out_dir, load_jobs(out_dir) + [{**record, "script": str(dest)}])
        why = ("CFD_HPC_ALLOW_SUBMIT is not 1" if not cfg.allow_submit else "CFD_HPC_ACCOUNT is not set")
        return {"ok": False, "dry_run": True, "script": str(dest), "requested_node_hours": cost,
                "error": f"not submitted: {why}. Submitting to Perlmutter is switched on by the person "
                         "who launches the study; report that the case is ready and how much it would cost."}
    earlier = None
    found: Dict[str, Any] = {}
    jobs = load_jobs(out_dir)
    if after and not any(str(j.get("job_id")) == str(after) for j in jobs):
        return {"ok": False, "error": f"job {after} is not one this study submitted"}
    if rerun_of:
        earlier = next((j for j in jobs if str(j.get("job_id")) == str(rerun_of) and j.get("remote_dir")), None)
        if earlier is None:
            return {"ok": False, "error": f"job {rerun_of} is not one this study submitted"}
        record["rerun_of"] = str(rerun_of)
    if after:
        record["after"] = str(after)
    if not earlier:
        why = check_case_files(case_dir, decomposed)
        missing = [f for f in needed_files(cmds)
                   if not any((Path(case_dir) / name).is_file() for name in (f, f"{f}.gz"))]
        if not why and missing:
            why = _missing_message(missing, sorted(c.name for c in Path(case_dir).iterdir()
                                                   if not c.name.startswith("processor")), "the case folder")
        for sub in ([] if why else solving_cases(cmds)):
            control = Path(case_dir) / sub / "system" / "controlDict"
            if control.is_file() and skipped_equations.messages_off(control.read_text(errors="replace")):
                why = f"{control.relative_to(case_dir)} {skipped_equations.MESSAGES_OFF}"
        if why:
            return {"ok": False, "error": why}
    data = b"" if earlier else pack_case(case_dir, decomposed=decomposed)
    reservation = uuid.uuid4().hex
    try:
        with connect(cfg) as (client, pm):
            projects = {p.repo_name for p in client.user().projects()}
            if cfg.account not in projects:
                return {"ok": False, "error": f"account {cfg.account} is not one of this user's projects {sorted(projects)}"}
            study_root = f"{_remote_root(pm, cfg)}/{_safe_name(Path(out_dir).name)}"
            _adopt_lost_jobs(pm, out_dir, study_root)
            active = _refresh_states(pm, out_dir)
            if len(active) >= cfg.max_active_jobs:
                return {"ok": False, "error": (
                    f"this study has {len(active)} jobs queued or running ({', '.join(active)}), its maximum "
                    "at once (CFD_HPC_MAX_ACTIVE_JOBS); wait for one to finish (hpc_wait_for_job)")}
            # Hold the hours before the upload, so jobs submitted side by side see
            # each other's cost.
            with _ledger_lock(out_dir):
                jobs = load_jobs(out_dir)
                why = _over_limits(jobs, cost, cfg)
                if why:
                    return {"ok": False, "error": why}
                pending = [j for j in jobs if _submitting(j)]
                if len(active) + len(pending) >= cfg.max_active_jobs:
                    return {"ok": False, "error": (
                        f"this study has {len(active)} jobs queued or running and {len(pending)} being submitted, "
                        "its maximum at once (CFD_HPC_MAX_ACTIVE_JOBS); wait for one to finish (hpc_wait_for_job)")}
                committed = round(charged_node_hours(jobs) + cost, 3)
                _save_jobs(out_dir, jobs + [{**record, "state": "SUBMITTING", "reservation": reservation,
                                             "pid": os.getpid()}])
            if earlier:
                remote = earlier["remote_dir"]
                if not _inside(remote, study_root):
                    return {"ok": False, "error": f"job {rerun_of}'s folder {remote} is not inside this study's {study_root}"}
                code, out = run_remote(pm, f"test -f {shlex.quote(remote)}/system/controlDict")
                if code != 0:
                    return {"ok": False, "error": f"the copy of job {rerun_of} is gone from Perlmutter ({remote})"}
                # An extension of the SA start named stationary/, which that job's
                # folder does not have, and failed after 2 h in the queue
                # (pitching_wing_rans_vs_iddes_20261214, job 63891011).
                found = _continues_from(pm, remote)
                needs = needed_files(cmds)
                if needs:
                    _, out = run_remote(pm, f"cd {shlex.quote(remote)} && for f in {' '.join(map(shlex.quote, needs))}; "
                                            'do [ -f "$f" ] || [ -f "$f.gz" ] || echo "MISSING=$f"; done; '
                                            'for f in *; do case "$f" in processor*) ;; *) echo "HAS=$f";; esac; done')
                    marked = [l.strip().partition("=") for l in out.splitlines()]
                    missing = [v for k, _, v in marked if k == "MISSING"]
                    if missing:
                        return {"ok": False, "error": _missing_message(
                            missing, [v for k, _, v in marked if k == "HAS"], f"job {rerun_of}'s folder")}
                for sub in solving_cases(cmds):
                    _, out = run_remote(pm, f"cat {shlex.quote(f'{remote}/{sub}/system/controlDict')}")
                    if skipped_equations.messages_off(out):
                        return {"ok": False, "error": f"in job {rerun_of}'s folder, {sub}/system/controlDict "
                                                      f"{skipped_equations.MESSAGES_OFF} (foamDictionary "
                                                      "system/controlDict -entry DebugSwitches/SolverPerformance -set 1 "
                                                      "can go into the commands of a job of its own)"}
            else:
                remote = f"{study_root}/{name}_{stamp}"
                code, out = run_remote(pm, f"mkdir -p {shlex.quote(remote)}")
                if code != 0:
                    return {"ok": False, "error": f"could not create {remote}: {out[-500:]}"}
                upload_bytes(pm, data, remote, "case.tgz")
                code, out = run_remote(pm, f"cd {shlex.quote(remote)} && tar xzf case.tgz --strip-components=1 && rm case.tgz",
                                       limit_s=FILES_WAIT_S)
                if code != 0:
                    return {"ok": False, "error": f"could not unpack the case on Perlmutter: {out[-500:]}"}
            script = job_script(account=cfg.account, qos=qos, nodes=nodes, ntasks=ntasks, walltime_s=walltime_s,
                                name=name, remote_case=remote, commands=cmds, openfoam_setup=cfg.openfoam_setup,
                                after=after)
            job = pm.submit_job(script)
            record.update(job_id=str(job.jobid), remote_dir=remote, study_root=study_root, state="PENDING", script=script,
                          uploaded_mb=round(len(data) / 1e6, 1))
            # Recorded the moment the job exists; the finally below then finds
            # no reservation left to drop.
            with _ledger_lock(out_dir):
                _save_jobs(out_dir, [j for j in load_jobs(out_dir) if j.get("reservation") != reservation
                                     and str(j.get("job_id")) != record["job_id"]] + [record])
    finally:
        _drop_reservation(out_dir, reservation)
    return {"ok": True, "job_id": record["job_id"], "remote_dir": remote, "requested_node_hours": cost,
            "study_node_hours_committed": committed, "study_node_hours_max": cfg.max_node_hours,
            **({"continues_from": found} if found else {})}


def _inside(remote: str, root: str) -> bool:
    """Whether ``remote`` is a folder strictly inside ``root`` (no .. step)."""
    if not remote or not root or ".." in remote.split("/"):
        return False
    return remote.startswith(root.rstrip("/") + "/") and len(remote) > len(root.rstrip("/")) + 1


def _job_folder(rec: Dict[str, Any]) -> str:
    """The job's own folder, or '' when the ledger's record of it is not one
    this module would have made."""
    remote = str(rec.get("remote_dir") or "")
    root = str(rec.get("study_root") or "")
    if not root:  # a job from before study_root was recorded: its parent folder
        root = remote.rsplit("/", 1)[0] if "/" in remote else ""
    return remote if _inside(remote, root) else ""


def _measured_node_hours(qos: str, ntasks: Any, nodes: Any, elapsed_s: Any) -> float:
    share = float(ntasks) / CORES_PER_NODE if qos == "shared" else float(nodes or 1)
    return round(share * int(elapsed_s) / 3600.0, 3)


def _refresh_states(pm: Any, out_dir: Path) -> List[str]:
    """Update the ledger's state of every job not yet ended, in one sacct
    call; the ids of those still queued or running."""
    open_jobs = {str(j["job_id"]): j for j in load_jobs(out_dir)
                 if j.get("job_id") is not None and j.get("state") not in TERMINAL}
    if not open_jobs:
        return []
    code, out = run_remote(pm, f"sacct -j {','.join(str(int(i)) for i in open_jobs)} -X -n -P "
                               "--format=JobID,State,ElapsedRaw,NNodes")
    active = set(open_jobs)  # one with no record yet counts as queued
    for line in out.splitlines():
        f = line.split("|")
        if len(f) < 4 or f[0] not in open_jobs or not f[1]:
            continue
        j, state = open_jobs[f[0]], f[1].split()[0]
        changes: Dict[str, Any] = {"state": state}
        if state in TERMINAL:
            active.discard(f[0])
            if f[2].isdigit():
                changes["used_node_hours"] = _measured_node_hours(j.get("qos"), j["ntasks"], f[3] or j.get("nodes"), f[2])
        _update_job(out_dir, f[0], **changes)
    return [i for i in open_jobs if i in active]


def _adopt_lost_jobs(pm: Any, out_dir: Path, study_root: str) -> List[str]:
    """Put this study's Perlmutter jobs that its ledger does not have into it,
    so their hours count and they can be followed; the ids added. A job is this
    study's when its Slurm folder is inside the study's, or (jobs from before
    the script set that folder) when its slurm-<id>.out is there."""
    code, out = run_remote(pm, f"ls -d {shlex.quote(study_root)}/*/slurm-*.out 2>/dev/null; "
                               'echo ==; sacct -u "$USER" -S now-28days -X -n -P --format='
                               "JobID,JobName%200,State,ElapsedRaw,NNodes,NCPUS,QOS,TimelimitRaw,Submit,WorkDir")
    # NERSC refuses a wider range ("Too wide of a date range in query").
    if "sacct: error" in out:
        raise RuntimeError(f"could not list this study's jobs on Perlmutter: {out[-300:]}")
    folders: Dict[str, str] = {}
    listed, _, table = out.partition("\n==\n") if "\n==\n" in out else ("", "", out)
    for line in listed.splitlines():
        folder, _, name = line.strip().rpartition("/")
        jid = name[len("slurm-"):-len(".out")]
        if jid.isdigit() and _inside(folder, study_root):
            folders[jid] = folder
    rows: Dict[str, Tuple[List[str], str]] = {}
    for line in table.splitlines():
        f = line.split("|")
        if len(f) < 10 or not f[0].isdigit() or not f[2]:
            continue
        folder = f[9] if _inside(f[9], study_root) else folders.get(f[0], "")
        if folder:
            rows[f[0]] = (f, folder)
    with _ledger_lock(out_dir):
        everything = load_jobs(out_dir)
        # A submit whose process died holds hours for nothing; if its job did
        # reach Slurm, the job is in rows and is added below.
        jobs = [j for j in everything if not (_submitting(j) and not _pid_alive(j.get("pid")))]
        busy = any(_submitting(j) for j in jobs)
        known = {str(j["job_id"]) for j in jobs if j.get("job_id") is not None}
        added = []
        for jid, (f, folder) in rows.items():
            state = f[2].split()[0]
            if jid in known or (busy and state not in TERMINAL):
                continue  # one being submitted right now is recorded by its own submit
            qos = "shared" if "shared" in f[6] else f[6].split("_")[0]
            nodes = int(f[4]) if f[4].isdigit() else 1
            ntasks = max(1, int(f[5]) // 2) if f[5].isdigit() else nodes * CORES_PER_NODE  # NCPUS counts threads
            limit_s = int(f[7]) * 60 if f[7].isdigit() else 0
            case = next((j["case"] for j in jobs if j.get("remote_dir") == folder and j.get("case")), "")
            jobs.append({
                "job_id": jid, "case": case, "label": f[1], "qos": qos, "nodes": nodes, "ntasks": ntasks,
                "time_limit": format_walltime(limit_s), "requested_node_hours": node_hours(nodes, ntasks, qos, limit_s),
                "used_node_hours": (_measured_node_hours(qos, ntasks, nodes, f[3])
                                    if state in TERMINAL and f[3].isdigit() else None),
                "created": f[8], "state": state, "fetched": [], "remote_dir": folder, "study_root": study_root,
                "adopted": "on Perlmutter but missing from this ledger",
            })
            added.append(jid)
        if added or len(jobs) != len(everything):
            _save_jobs(out_dir, jobs)
    return added


def _sacct(pm: Any, job_id: str) -> Dict[str, str]:
    code, out = run_remote(pm, f"sacct -j {int(job_id)} -X -n -P "
                               "--format=JobID,State,Elapsed,ElapsedRaw,NNodes,ExitCode,Reason")
    for line in out.splitlines():
        f = line.split("|")
        if len(f) >= 7 and f[0] == str(job_id):
            return {"state": f[1].split()[0], "elapsed": f[2], "elapsed_s": f[3], "nodes": f[4],
                    "exit_code": f[5], "reason": f[6]}
    return {}


def job_status(out_dir: Path, job_id: str, tail_lines: int = 30) -> Dict[str, Any]:
    """The job's Slurm state, and the tail of its output once it has started."""
    jobs, rec = _job_record(out_dir, job_id)
    if rec is None:
        return {"ok": False, "error": f"job {job_id} is not one this study submitted"}
    cfg = HpcConfig.from_env()
    folder = _job_folder(rec)
    if not folder:
        return {"ok": False, "error": f"job {job_id}'s recorded folder is not one this study was given"}
    not_solved: List[str] = []
    stopped = False
    with connect(cfg) as (client, pm):
        info = _sacct(pm, job_id)
        tail = ""
        if info.get("state") not in (None, "PENDING"):
            _, tail = run_remote(pm, f"cd {shlex.quote(folder)} && tail -n {int(tail_lines)} "
                                     f"slurm-{int(job_id)}.out; echo; cat hpc_exit.txt 2>/dev/null "
                                     "| sed 's/^/run exit code: /'")
            not_solved = _not_solved(pm, rec, folder)
            if not_solved and info["state"] == "RUNNING":
                # Every further hour would be spent on a run that is not of
                # the model asked for.
                stopped = run_remote(pm, f"scancel {int(job_id)}")[0] == 0
    if not info:
        return {"ok": False, "error": f"sacct has no record of job {job_id} yet; try again shortly"}
    changes: Dict[str, Any] = {"state": info["state"]}
    if info["state"] in TERMINAL and info.get("elapsed_s", "").isdigit():
        changes["used_node_hours"] = _measured_node_hours(
            rec["qos"], rec["ntasks"], info["nodes"] or rec["nodes"], info["elapsed_s"])
    rec.update(changes)
    _update_job(out_dir, job_id, **changes)
    return {"ok": True, "job_id": str(job_id), **info, "finished": info["state"] in TERMINAL,
            "output_tail": tail[-4000:], "used_node_hours": rec.get("used_node_hours"),
            **({"equations_not_solved": not_solved} if not_solved else {}),
            **({"stopped_by_harness": "The job was cancelled because of equations_not_solved."} if stopped else {})}


def _nersc_unavailable(exc: Exception) -> bool:
    """NERSC's side failed for now (a 5xx or 429 answer, a dropped connection, a
    command it never finished), as opposed to a bad key or a mistake in the call."""
    if isinstance(exc, NerscNoAnswer):
        return True
    code = getattr(getattr(exc, "response", None), "status_code", None)
    return (isinstance(code, int) and (code >= 500 or code == 429)) or any(
        c.__name__ == "TransportError" for c in type(exc).__mro__)


def wait_for_job(out_dir: Path, job_id: str, max_wait_s: int = 3600, poll_s: int = 60) -> Dict[str, Any]:
    """job_status every poll_s until the job ends or max_wait_s passes. While
    NERSC does not answer, the job runs on and so does the wait: a passing
    "500 Internal Server Error" used to end it, and after three the repeated
    call was refused (pitching_wing_rans_vs_iddes_20261214)."""
    deadline = time.time() + max(0, int(max_wait_s))
    while True:
        try:
            status = job_status(out_dir, job_id)
        except Exception as exc:
            if not _nersc_unavailable(exc):
                raise
            _, rec = _job_record(out_dir, job_id)
            status = {"ok": True, "job_id": str(job_id), "finished": False, "state": "UNKNOWN",
                      "last_known_state": (rec or {}).get("state"),
                      "note": "NERSC did not answer the last status check, which says nothing about the job: "
                              f"{type(exc).__name__}: {exc}"[:500]}
        if not status.get("ok") and "no record" not in status.get("error", ""):
            return status
        if status.get("finished") or time.time() >= deadline:
            status["waited_until_end"] = bool(status.get("finished"))
            return status
        time.sleep(max(15, int(poll_s)))


def _is_processor_folder(name: str) -> bool:
    return name.startswith("processor") and name[len("processor"):][:1].isdigit()


def _list_cases_command(remote: str) -> str:
    """Prints, for the job folder and every case folder below it, a line
    "CASE <folder>" and then the results that folder holds."""
    return (f"cd {shlex.quote(remote)} && {{ echo .; find . -maxdepth 6 -name 'processor[0-9]*' -prune "
            "-o -path './*/system/controlDict' -print | sort; } | while IFS= read -r f; do "
            "d=\"${f%/system/controlDict}\"; echo \"CASE $d\"; "
            "(cd \"$d\" && ls -d log.* postProcessing slurm-*.out hpc_exit.txt [0-9]* 2>/dev/null); done; true")


def _pick_results(listing: str, what: str) -> Tuple[List[str], Dict[str, str]]:
    """From ``_list_cases_command``'s output: the paths to pack, and for
    "latest" the last saved time after 0 of each case folder that has one."""
    paths: List[str] = []
    times: Dict[str, Tuple[float, str]] = {}
    folder = ""
    for line in listing.splitlines():
        line = line.strip()
        if line.startswith("CASE "):
            folder = line[len("CASE "):]
            continue
        if not line or not folder:
            continue
        if line.startswith("log.") or line == "postProcessing" or (
                folder == "." and (line == "hpc_exit.txt" or line.startswith("slurm-"))):
            paths.append(f"{folder}/{line}")
            continue
        try:
            value = float(line)
        except ValueError:
            continue
        if value > times.get(folder, (0.0, ""))[0]:
            times[folder] = (value, line)
    if what != "latest":
        return paths, {}
    return paths + [f"{f}/{t}" for f, (_, t) in times.items()], {f: t for f, (_, t) in times.items()}


# How many of the copied files a download names, largest first.
FETCH_NAMES = 40


def fetch_results(out_dir: Path, job_id: str, what: str = "light") -> Dict[str, Any]:
    """Copy the job's results back into the local case folder, those of the
    case folders inside it too (a job may solve in <folder>/stationary).
    what: light (logs, postProcessing, Slurm output), latest (light plus each
    case folder's last time) or all (everything except processor* folders)."""
    from cfd_langgraph.case_sandbox import Refused, require_contained
    try:
        require_contained("Bringing Perlmutter results into the study", out_dir)
    except Refused as exc:
        return {"ok": False, "error": str(exc)}
    if what not in FETCH:
        return {"ok": False, "error": f"what must be one of {sorted(FETCH)}"}
    jobs, rec = _job_record(out_dir, job_id)
    if rec is None:
        return {"ok": False, "error": f"job {job_id} is not one this study submitted"}
    if not rec.get("case"):
        return {"ok": False, "error": f"job {job_id} has no local case folder on record to copy results into"}
    cfg = HpcConfig.from_env()
    remote = _job_folder(rec)
    if not remote:
        return {"ok": False, "error": f"job {job_id}'s recorded folder is not one this study was given"}
    name = f"results_{int(job_id)}.tgz"
    last_times: Dict[str, str] = {}
    with connect(cfg) as (client, pm):
        if what == "all":
            sel = "--exclude='processor[0-9]*' --exclude='./results_*.tgz' ."
        else:
            code, listing = run_remote(pm, _list_cases_command(remote))
            paths, last_times = _pick_results(listing, what)
            if code != 0 or not paths:
                return {"ok": False, "error": f"found no results in the job's folder on Perlmutter: {listing[-800:]}"}
            sel = "-- " + " ".join(shlex.quote(p) for p in paths)
        code, out = run_remote(pm, f"cd {shlex.quote(remote)} && rm -f {name} && "
                                   f"tar czf {name} --ignore-failed-read {sel} 2>&1 | tail -5; ls -l {name}", limit_s=FILES_WAIT_S)
        if code != 0 or name not in out:
            return {"ok": False, "error": f"could not pack the results on Perlmutter: {out[-800:]}"}
        data = download_file(pm, f"{remote}/{name}")
        run_remote(pm, f"rm -f {shlex.quote(remote)}/{name}")
    case_dir = Path(rec["case"])
    earlier: List[str] = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        members = [m for m in tf.getmembers() if not any(_is_processor_folder(part) for part in Path(m.name).parts)]
        tf.extractall(case_dir, members=members, filter="data")
    with _ledger_lock(out_dir):
        jobs, rec = _job_record(out_dir, job_id)
        if rec is not None:
            earlier = [f["at"] for f in rec.get("fetched") or [] if f.get("what") == what]
            rec.setdefault("fetched", []).append({"what": what, "at": time.strftime("%Y%m%d_%H%M%S"),
                                                  "mb": round(len(data) / 1e6, 1)})
            _save_jobs(out_dir, jobs)
    written = sorted((m.size, os.path.normpath(m.name)) for m in members if m.isfile())[::-1]
    result: Dict[str, Any] = {"ok": True, "case": str(case_dir), "mb": round(len(data) / 1e6, 1), "files": len(written),
                              "written": [f"{n} ({size} bytes)" for size, n in written[:FETCH_NAMES]]}
    if len(written) > FETCH_NAMES:
        result["written"].append(f"... and {len(written) - FETCH_NAMES} smaller files")
    if earlier and rec is not None and rec.get("state") in TERMINAL:
        # One helper after another copied the same finished job, five times in
        # an hour: only a file count came back (pitching_wing_rans_vs_iddes_20261214).
        result["already_here"] = (f"These results were copied into the case folder before ({', '.join(earlier[-3:])}). The job "
                                  "has ended, so another copy brings nothing new: read the files listed in written.")
    if what == "latest":
        result["last_times"] = last_times
        if not last_times:
            result["note"] = ("No case folder of this job holds an assembled time after 0: the fields may still be "
                              "in processor* folders only. A small job on the same folder (rerun_of) with "
                              "reconstructPar -latestTime (-case <folder> when the case is in a folder below) "
                              "assembles them; the solver need not run again.")
    return result


def newly_ended(out_dir: Path, watched: Dict[str, str]) -> List[Dict[str, str]]:
    """The jobs of ``watched`` (id: label) that have ended since, by one look at Slurm."""
    if not watched:
        return []
    try:
        with connect(HpcConfig.from_env()) as (client, pm):
            _refresh_states(pm, out_dir)
    except Exception as exc:
        if not _nersc_unavailable(exc):
            raise
        return []
    return [{"job_id": str(j["job_id"]), "label": str(j.get("label") or ""), "state": str(j["state"])}
            for j in load_jobs(out_dir) if str(j.get("job_id")) in watched and j.get("state") in TERMINAL]


def open_jobs(out_dir: Path) -> Dict[str, str]:
    """This study's jobs its ledger does not have as ended (id: label)."""
    return {str(j["job_id"]): str(j.get("label") or "") for j in load_jobs(out_dir)
            if j.get("job_id") is not None and j.get("state") not in TERMINAL}


def cancel_job(out_dir: Path, job_id: str) -> Dict[str, Any]:
    jobs, rec = _job_record(out_dir, job_id)
    if rec is None:
        return {"ok": False, "error": f"job {job_id} is not one this study submitted"}
    with connect(HpcConfig.from_env()) as (client, pm):
        code, out = run_remote(pm, f"scancel {int(job_id)}")
    return {"ok": code == 0, "job_id": str(job_id), "output": out[-500:]}


def hpc_overview(out_dir: Path) -> Dict[str, Any]:
    """Whether Perlmutter is reachable and set up, what this study may spend and has spent."""
    cfg = HpcConfig.from_env()
    result: Dict[str, Any] = {
        "submit_allowed": cfg.allow_submit and bool(cfg.account), "account": cfg.account or None,
        "study_node_hours_max": cfg.max_node_hours,
        "max_nodes_per_job": cfg.max_nodes, "max_time_limit": format_walltime(cfg.max_walltime_s),
    }
    try:
        with connect(cfg) as (client, pm):
            result["perlmutter"] = getattr(pm.status, "value", str(pm.status))
            projects = client.user().projects()
            result["projects"] = {p.repo_name: {"cpu_hours_used": p.cpu_hours_used,
                                                "cpu_hours_given": p.cpu_hours_given} for p in projects}
            code, out = run_remote(pm, 'echo "OF=${WM_PROJECT_VERSION:-none}"; command -v simpleFoam || true')
            result["openfoam_version"] = next((l[3:] for l in out.splitlines() if l.startswith("OF=")), "unknown")
            result["remote_root"] = _remote_root(pm, cfg)
            added = _adopt_lost_jobs(pm, out_dir, f"{result['remote_root']}/{_safe_name(Path(out_dir).name)}")
            if added:
                result["jobs_added_to_ledger"] = added
            _refresh_states(pm, out_dir)
    except Exception as exc:  # reported, not raised: the agent must see why
        result["error"] = f"{type(exc).__name__}: {exc}"
    jobs = load_jobs(out_dir)
    result["study_node_hours_committed"] = charged_node_hours(jobs)
    result["jobs"] = [{k: j.get(k) for k in ("job_id", "label", "case", "state", "requested_node_hours",
                                             "used_node_hours", "remote_dir")} for j in jobs]
    return result
