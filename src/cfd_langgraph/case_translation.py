"""Make a starter's OpenFOAM cases run on the installation the study has.

A starter folder ships cases written for whatever OpenFOAM its author used, and
the user may have another: an openfoam.org 10 case does not run on openfoam.com
(no turbulenceProperties, no transportProperties), and one written for v2312
does not run on openfoam.org 13. Whether a case needs changing is not decided
from its banner or its file names. It is decided by trying it on the user's
installation: every dictionary must be read by its foamDictionary, the mesh must
build and pass checkMesh, and the solver must run a few steps.

A case that passes is used as it is. One that fails is copied and handed to an
agent (scripts/translate_case.py) that changes only what the installed version
requires, with the installation's own tutorials for the same solver as the
reference, records every change, and may not finish until the same checks pass.
The starter itself is never modified. scripts/port_closure_cases.py is the
hand-written, single-benchmark predecessor of this.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from cfd_langgraph.openfoam_version import case_solver, get_profile, run_command

# What a case is: its input folders and the scripts beside them. Solved time
# folders, processor folders, logs and post-processing output are not copied.
_INPUT_DIRS = ("0", "0.orig", "0.org", "constant", "system")
_MAX_DICT_BYTES = 2_000_000


def _outside_links(top: Path):
    """A copytree ``ignore`` for a case from a study exposed to solver code
    nobody reviewed: links that lead out of ``top`` or nowhere, and pipes,
    sockets and devices, are not copied (a link to a home-folder file would
    otherwise be read on the host, or copied as the file it names)."""
    top = Path(top).resolve()

    def ignore(folder: str, names: List[str]) -> List[str]:
        skipped = []
        for name in names:
            path = os.path.join(folder, name)
            try:
                mode = os.lstat(path).st_mode
            except OSError:
                skipped.append(name)
                continue
            if stat.S_ISLNK(mode):
                real = Path(os.path.realpath(path))
                if not (real == top or top in real.parents) or not os.path.exists(real):
                    skipped.append(name)
            elif not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                skipped.append(name)
        return skipped

    return ignore


def _copy_over(src: str, dst: str) -> str:
    """shutil.copy2 that replaces a link at ``dst`` instead of writing
    through it, and never follows one at ``src``."""
    if os.path.islink(dst):
        os.unlink(dst)
    return shutil.copy2(src, dst, follow_symlinks=False)


def copy_inputs(case_dir: Path, dest: Path) -> Path:
    """Copy a case's inputs (``0``, ``0.orig``, ``constant``, ``system`` and
    top-level scripts) to ``dest``; an existing mesh comes with ``constant``.
    A case from a study exposed to solver code nobody reviewed
    (cfd_langgraph.case_sandbox), or copied in or into one, is copied
    without links out of it or special files, and its copy is marked as
    exposed too: its programs run sandboxed wherever it lies."""
    from cfd_langgraph import case_sandbox

    case_dir, dest = Path(case_dir), Path(dest)
    try:
        why = case_sandbox.tainted(case_dir, inputs=True)
    except OSError as exc:
        why = f"{case_dir} cannot be read through ({exc})"
    if not why and case_sandbox.needed(case_dir, dest):
        why = ("copied in a study exposed to solver code nobody reviewed ("
               + (case_sandbox.reason() or "its folder is marked") + ")")
    tainted = bool(why)
    if tainted:
        # Written only inside ``dest``: what a crash left there is finished
        # first, and no link on the way to it or in it (out of it, or
        # standing for a file) is written through.
        left = case_sandbox.recover()
        if left:
            raise case_sandbox.Refused("folders an earlier sandboxed run wrote could not be made safe: "
                                       + "; ".join(left)[:1500])
        dest = case_sandbox.unlinked(dest)
        if dest.is_dir():
            try:
                case_sandbox.tidy(dest.resolve())
            except case_sandbox.Untidy as exc:
                raise case_sandbox.Refused(str(exc)) from exc
    dest.mkdir(parents=True, exist_ok=True)
    for name in _INPUT_DIRS:
        src = case_dir / name
        if tainted:
            if os.path.isdir(src) and not os.path.islink(src):
                if os.path.islink(dest / name):
                    os.unlink(dest / name)
                shutil.copytree(src, dest / name, dirs_exist_ok=True, symlinks=True,
                                ignore=_outside_links(case_dir), copy_function=_copy_over)
        elif src.is_dir():
            shutil.copytree(src, dest / name, dirs_exist_ok=True, symlinks=True)
    for p in case_dir.iterdir():
        if not (p.name.startswith("All") or p.suffix in (".sh", ".md", ".txt")):
            continue
        if tainted:
            if stat.S_ISREG(os.lstat(p).st_mode):
                _copy_over(str(p), str(dest / p.name))
        elif p.is_file():
            shutil.copy2(p, dest / p.name)
    if tainted:
        case_sandbox.mark_copy(dest, f"a copy of {case_dir}: {why}")
    return dest


def _run(cmd: str, cwd: Path, env: Dict[str, str], timeout: int, ro: Sequence[Path] = ()) -> Dict[str, Any]:
    """``cmd`` run by bash in the case copy ``cwd``; in a study exposed to
    solver code nobody reviewed (or when ``cwd`` or one of the folders it
    reads, ``ro``, comes from one), in the sandbox of that copy
    (case_sandbox), ``ro`` readable inside."""
    from cfd_langgraph import case_sandbox

    try:
        proc = case_sandbox.run(["bash", "-c", cmd], cwd=cwd, env=env, capture_output=True,
                                text=True, timeout=timeout, ro=list(ro))
        return {"rc": proc.returncode, "out": proc.stdout[-4000:], "err": proc.stderr[-4000:]}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return {"rc": -9, "out": out[-4000:], "err": f"timed out after {timeout}s"}


def _dictionaries(case_dir: Path) -> List[Path]:
    """The case's text dictionaries and field files, skipping mesh data."""
    out: List[Path] = []
    for name in _INPUT_DIRS:
        folder = case_dir / name
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or "polyMesh" in p.parts or "triSurface" in p.parts:
                continue
            try:
                if p.stat().st_size > _MAX_DICT_BYTES:
                    continue
                head = p.read_bytes()[:4000]
            except OSError:
                continue
            if b"FoamFile" in head:
                out.append(p)
    return out


def _first_error(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if "FOAM FATAL" in ln or "Error" in ln or "error" in ln:
            return " | ".join(lines[i:i + 6])[:900]
    return " | ".join(lines[-6:])[:900]


def with_paths(env: Dict[str, str], extra_path: str = "", extra_lib: str = "") -> Dict[str, str]:
    """``env`` with folders put first on PATH and LD_LIBRARY_PATH (a shelf
    solver's bin/ and lib/, say)."""
    env = dict(env)
    if extra_path:
        env["PATH"] = f"{extra_path}:{env.get('PATH', '')}"
    if extra_lib:
        env["LD_LIBRARY_PATH"] = f"{extra_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def _own_targets(case_dir: Path, depth: int = 3) -> tuple:
    """(programs, libraries) the case builds from source it ships: the EXE
    and the LIB targets of each Make/files within ``depth`` levels."""
    names: Dict[str, set] = {"EXE": set(), "LIB": set()}
    level = [Path(case_dir)]
    for _ in range(depth + 1):
        nxt = []
        for d in level:
            try:
                entries = list(d.iterdir())
            except OSError:
                continue
            for p in entries:
                if p.is_dir() and not p.is_symlink():
                    files = p / "files"
                    if p.name == "Make" and files.is_file():
                        text = files.read_text(encoding="utf-8", errors="ignore")
                        for m in re.finditer(r"^\s*(EXE|LIB)\s*=\s*(\S+)", text, re.M):
                            names[m.group(1)].add(m.group(2).rstrip("/").rsplit("/", 1)[-1])
                    nxt.append(p)
        level = nxt[:500]
    return names["EXE"], names["LIB"]


def _at_path(name: str, env: Dict[str, str], case_dir: Path) -> Path:
    """Where a name given with a path ("$FOAM_USER_LIBBIN/libx",
    "./constant/libx", "./runSolver") points: relative ones from the case,
    $FOAM_CASE the case (OpenFOAM sets it when the program starts)."""
    env = {**env, "FOAM_CASE": str(case_dir)}
    name = re.sub(r"\$\{?\(?([A-Za-z_]\w*)\)?\}?", lambda m: env.get(m.group(1), m.group(0)), name)
    return Path(name) if Path(name).is_absolute() else Path(case_dir) / name


def _library_found(name: str, dirs: List[str], env: Dict[str, str], case_dir: Path) -> bool:
    """Whether library ``name`` (as a libs entry reads, without .so) is a
    file in ``dirs`` (as named, "libcustom.so.1", or with lib and .so added);
    one given with a path only at that path."""
    if "/" in name:
        path = _at_path(name, env, case_dir)
        return any(Path(str(path) + s).is_file() for s in ("", ".so"))
    files = {name, f"{name}.so", f"lib{name}.so"}
    return any((Path(d) / f).is_file() for d in dirs for f in files)


def missing_programs(case_dir: Path, env: Dict[str, str], profile: Dict[str, Any],
                     built_from: Optional[Path] = None) -> Dict[str, List[str]]:
    """What ``case_dir``'s controlDict names that ``env`` cannot find, read
    from its files without running anything: its application (or the
    foamRun that replaced it) on PATH, foamRun's solver module and each
    library the controlDict loads on LD_LIBRARY_PATH or OpenFOAM's library
    folders. Libraries other dictionaries load (decomposeParDict's, say) are
    left to the run. A program or library the case builds from its own
    Make/files is not missing. A ported copy is judged by the case it was
    copied from (``built_from``): only what that case builds counts (the
    copy holds only the inputs), and a program or library the copy names by
    a path counts only if that case names it too, so that the agent that
    ported it cannot bring in a program it built or found elsewhere."""
    from cfd_langgraph.shelf_agent import _dict_facts, _read_text

    case_dir = Path(case_dir)
    facts = _dict_facts(_read_text(case_dir / "system" / "controlDict"))
    source = Path(built_from) if built_from is not None else case_dir
    ported = source.resolve() != case_dir.resolve()
    own_programs, own_libraries = _own_targets(source)
    shipped = set()
    if ported:
        theirs = _dict_facts(_read_text(source / "system" / "controlDict"))
        shipped = {theirs.get("application"), theirs.get("solver"), *(theirs.get("libs") or [])} - {None}
    module = facts.get("solver") or ""
    app = facts.get("application") or ("foamRun" if module else "")
    command = run_command(profile, app) if app and app != "foamRun" else app
    program = command.split()[0] if command else ""
    module = module or (command.split()[2] if command.startswith("foamRun -solver ") else "")
    dirs = [d for d in env.get("LD_LIBRARY_PATH", "").split(":") if d]
    dirs += [env[k] for k in ("FOAM_USER_LIBBIN", "FOAM_SITE_LIBBIN", "FOAM_LIBBIN") if env.get(k)]

    def built_here(library: str) -> bool:
        base = library.rsplit("/", 1)[-1]
        base = base[:-3] if base.endswith(".so") else base
        return bool({base, f"lib{base}"} & own_libraries)

    def by_path_allowed(name: str) -> bool:
        return "/" not in name or not ported or name in shipped

    def found(library: str) -> bool:
        return by_path_allowed(library) and (built_here(library) or _library_found(library, dirs, env, case_dir))

    def runnable(name: str) -> bool:
        if "/" in name:              # run by path, from the case folder
            if not by_path_allowed(name):
                return False
            path = _at_path(name, env, case_dir)
            return path.is_file() and os.access(path, os.X_OK)
        return bool(shutil.which(name, path=env.get("PATH", "")))

    out: Dict[str, List[str]] = {}
    libs: List[str] = []
    if program and program not in own_programs and not runnable(program):
        out["programs"] = [program]
    elif program == "foamRun" and module and not found(module):
        libs.append(module)
    libs += [n for n in facts.get("libs") or [] if not found(n)]
    if libs:
        out["libraries"] = libs
    if facts.get("libs_hidden"):
        out["unreadable"] = ["a libs list kept elsewhere ($variable, #include or code)"]
    return out


def check_case(case_dir: Path, *, openfoam_path: str = "", steps: int = 3, timeout: int = 900,
               extra_path: str = "", extra_lib: str = "", built_from: str = "") -> Dict[str, Any]:
    """Whether a case runs on the installation at ``openfoam_path``, tried on a
    scratch copy: dictionaries read, mesh built and checked, ``steps`` solver
    steps run. ``extra_path``/``extra_lib`` put a third-party solver's programs
    and libraries on the search paths. Returns {ok, stage, problems, warnings,
    solver, ...}."""
    from cfd_langgraph.solver_shelf import run_env as case_env

    profile = get_profile(openfoam_path)
    env = with_paths(case_env(profile.get("project_dir", openfoam_path), case_dir), extra_path, extra_lib)
    result: Dict[str, Any] = {"ok": False, "version": profile.get("label"), "problems": [], "warnings": []}
    from cfd_langgraph import shelf_agent

    if shelf_agent.enabled() and profile.get("ok"):
        # Where the agent adds solvers, a program or library the case names
        # and nobody has is not run for, nor built here: the study adds it to
        # the solver shelf (fetched, built and tested in the sandbox). A
        # starter translation once cloned and built porousMultiphaseFoam with
        # no sandbox and no checks (agent_solver_live run_20261206_2002).
        missing = missing_programs(Path(case_dir), env, profile, Path(built_from) if built_from else None)
        if missing.get("unreadable") and not (missing.get("programs") or missing.get("libraries")):
            result.update(stage="solver", problems=[
                "system/controlDict loads " + "; ".join(missing["unreadable"]) + ", which this check cannot "
                "read: write the libraries out in libs (...) so that each can be checked"])
            return result
        missing.pop("unreadable", None)
        if missing:
            names = (missing.get("programs") or []) + (missing.get("libraries") or [])
            result.update(stage="solver", needs_solver=missing, problems=[
                f"{', '.join(names)}: not installed here, and no validated solver on the shelf that the "
                "case names provides it"])
            return result
    with tempfile.TemporaryDirectory(prefix="case_check_") as td:
        work = copy_inputs(case_dir, Path(td) / "case")
        # The copy keeps only the case's inputs: a case from a study exposed
        # to solver code nobody reviewed marks it, so its programs (_run) run
        # sandboxed here too.
        from cfd_langgraph import case_sandbox

        for origin in (Path(case_dir), Path(built_from) if built_from else None):
            if origin is not None:
                case_sandbox.carry_mark(origin, work)
        # What its programs read besides the copy, readable in the sandbox
        # (and making them sandboxed when one comes from an exposed study):
        # the source case (a mesh linked inside its own folder) and the
        # solver folders put first on the search paths.
        inputs = [Path(case_dir)] + [Path(p) for p in f"{extra_path}:{extra_lib}".split(":")
                                     if p and os.path.isdir(p)]
        for initial in ("0.orig", "0.org"):
            if not (work / "0").is_dir() and (work / initial).is_dir():
                shutil.copytree(work / initial, work / "0")

        for p in _dictionaries(work):
            r = _run(f'foamDictionary "{p}" > /dev/null', work, env, 120, inputs)
            if r["rc"] != 0:
                result["problems"].append(f"{p.relative_to(work)}: {_first_error(r['err'] + r['out'])}")
        if result["problems"]:
            result["stage"] = "dictionaries"
            return result

        solver = case_solver(work, profile)
        command = "foamRun" if solver["application"] == "foamRun" else run_command(profile, solver["application"])
        result["solver"] = command
        if not command:
            result.update(stage="solver", problems=["system/controlDict names no application or solver"])
            return result
        _shorten(work, env, steps, inputs)

        mesh = work / "constant" / "polyMesh"
        has_mesh = (mesh / "points").exists() or (mesh / "points.gz").exists()
        simple_mesh = (work / "system" / "blockMeshDict").is_file() and not (work / "system" / "snappyHexMeshDict").is_file()
        if not has_mesh and not simple_mesh:
            # The case builds its mesh with its own script: run that script,
            # which now stops after a few steps, and judge it by its logs.
            if not (work / "Allrun").is_file():
                result.update(stage="mesh", problems=[
                    "the case has no mesh and no Allrun to build one with; it cannot be tried"],
                    unverifiable=True)
                return result
            r = _run("chmod +x Allrun && ./Allrun > log.Allrun 2>&1", work, env, timeout, inputs)
            return _judge_logs(work, r, result, command)
        if not has_mesh:
            r = _run("blockMesh > log.blockMesh 2>&1", work, env, timeout, inputs)
            if r["rc"] != 0:
                log = (work / "log.blockMesh").read_text(errors="replace")
                result.update(stage="mesh", problems=[f"blockMesh: {_first_error(log)}"])
                return result
        r = _run("checkMesh > log.checkMesh 2>&1", work, env, timeout, inputs)
        mesh_log = (work / "log.checkMesh").read_text(errors="replace")
        if r["rc"] != 0:
            result.update(stage="mesh", problems=[f"checkMesh: {_first_error(mesh_log)}"])
            return result
        result["mesh_ok"] = "Mesh OK" in mesh_log

        r = _run(f"{command} > log.solver 2>&1", work, env, timeout, inputs)
        log = (work / "log.solver").read_text(errors="replace")
        result["warnings"] = _warnings(log)
        if r["rc"] == -9 and "Time = " in log and "FOAM FATAL" not in log:
            result.update(ok=True, stage="passed", note=f"stopped after {timeout}s while still stepping")
            return result
        if r["rc"] != 0 or not log.rstrip().endswith(("End", "Finalising parallel run")):
            result.update(stage="solver", problems=[f"{command}: {_first_error(log)}"])
            return result
        result.update(ok=True, stage="passed")
    return result


def _shorten(work: Path, env: Dict[str, str], steps: int, ro: Sequence[Path] = ()) -> None:
    """Stop the case ``steps`` time steps after it starts, and write nothing."""
    start = _run("foamDictionary -entry startTime -value system/controlDict", work, env, 60, ro)["out"].strip()
    delta = _run("foamDictionary -entry deltaT -value system/controlDict", work, env, 60, ro)["out"].strip()
    try:
        end = float(start or 0) + steps * float(delta or 1)
    except ValueError:
        end = float(steps)
    _run(f"foamDictionary -entry endTime -set {end:g} system/controlDict && "
         f"foamDictionary -entry writeControl -set timeStep system/controlDict && "
         f"foamDictionary -entry writeInterval -set {steps * 1000} system/controlDict", work, env, 60, ro)


def _warnings(log: str) -> List[str]:
    return [ln.strip() for ln in log.splitlines()
            if "warning" in ln.lower() or "deprecated" in ln.lower() or "not used" in ln.lower()][:12]


def _judge_logs(work: Path, run: Dict[str, Any], result: Dict[str, Any], command: str) -> Dict[str, Any]:
    """The verdict on a case run through its own Allrun: no fatal error in any
    log, and the solver's log ends normally (or was still stepping at the cut)."""
    logs = {p.name: p.read_text(errors="replace") for p in work.glob("log.*")}
    fatal = [f"{name}: {_first_error(text)}" for name, text in logs.items() if "FOAM FATAL" in text]
    solver_log = logs.get(f"log.{command.split()[0]}", "")
    result["warnings"] = _warnings(solver_log)
    if fatal:
        result.update(stage="allrun", problems=fatal[:4])
    elif not solver_log:
        result.update(stage="allrun", problems=[f"Allrun ran but wrote no log.{command.split()[0]}: "
                                                 + _first_error(logs.get("log.Allrun", ""))])
    elif solver_log.rstrip().endswith(("End", "Finalising parallel run")) or (run["rc"] == -9 and "Time = " in solver_log):
        result.update(ok=True, stage="passed")
    else:
        result.update(stage="solver", problems=[f"{command}: {_first_error(solver_log)}"])
    return result


def translated_path(out_dir: Path, case_dir: Path, starter_dir: Optional[Path]) -> Path:
    """Where a starter case's translated copy lives in the study folder."""
    case_dir = Path(case_dir).resolve()
    try:
        rel = case_dir.relative_to(Path(starter_dir).resolve()) if starter_dir else Path(case_dir.name)
    except ValueError:
        rel = Path(case_dir.name)
    return Path(out_dir) / "starter_translated" / rel
