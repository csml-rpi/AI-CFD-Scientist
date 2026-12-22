"""Every program the framework runs on the files of a study that code nobody
reviewed could reach runs in the bubblewrap sandbox of cfd_langgraph.untrusted.

A validated agent-added solver runs in the cases that name it, and while it
runs it can leave files in its case folder that the framework later runs or
follows: the case's scripts, coded dictionary entries (#codeStream) that any
OpenFOAM utility compiles when it reads them, Python modules beside a figure
script, links the framework would write through, and copies of the folder
(earlier attempts, restored cases, mesh levels, warm starts). Name matching
cannot say which cases ran such code (a script can call a build by its full
path), and following every copy is fragile, so the unit is the study: once a
study is exposed (exposed()), every program the framework starts on its files
runs here, or is refused.

Inside, a program writes only the folders its launcher names (a case: its own
folder), reads the system, OpenFOAM, the shelf, the study's Python, the
repository's src/ and the study; it has no network, no home folder and none of
the host's environment (OpenFOAM's bashrc builds one inside); the framework's
records in the case root stay read-only, and those not yet written cannot be
created. After it, before the framework touches the folders again, links that
lead out of them, lead nowhere or reach a record, special files and stray
ledgers are removed (finish()). What finish() must undo is first written to a
journal outside every folder a program can write, so a crash in between is
undone by the next launch (recover()).

Studies that are not exposed run exactly as before.
"""

from __future__ import annotations

import errno
import json
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cfd_langgraph import untrusted as U

MARKER = "untrusted_cases.json"
INDEX = "exposed_studies.txt"
# Records the framework writes into a case folder and reads back later.
RECORDS = ("decision.json", "run_result.json", "setup_check.json", ".foamagent_state.json",
           ".case_scripts.json", "start_decision.json", "start_applied.json", "mesh_assessment.json",
           ".oed_baseline_provenance.json", "failure.json", "figures.json", "analysis.json",
           "review.json", "state.json", "manifest.json", "history.json", "candidate_record.json",
           "shelf_record.json", MARKER)
LEDGER = ".ledger"
# Named variables of the caller's environment a program gets. Of PATH,
# LD_LIBRARY_PATH and PYTHONPATH, the caller's folders that are bound inside
# (the shelf's builds, the study's Python, the repository's src/) are put in
# front of OpenFOAM's own; the rest of those are dropped.
ENV_KEEP = ("CFD_SCIENTIST_INSIDE_STUDY", "OMP_NUM_THREADS", "MPLBACKEND", "PYVISTA_OFF_SCREEN",
            "LANG", "LC_ALL", "TZ")
PATH_KEYS = ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH")
_SRC = Path(__file__).resolve().parents[1]
_EXPOSED: Dict[str, str] = {}
_LOCK = threading.Lock()
_SEQ = [0]
# Journals whose finish() failed in this process: recover() retries them even
# when marking the journal itself failed too (its process still lives).
_FAILED: set = set()
_RECOVER_LOCK = threading.Lock()


class Refused(RuntimeError):
    """A program of an exposed study that cannot be run safely."""


class Untidy(RuntimeError):
    """A folder a sandboxed program wrote that could not be made safe."""


# --------------------------------------------------------------------------- #
# Which studies                                                                 #
# --------------------------------------------------------------------------- #

def _study(study_dir: Optional[Path]) -> Optional[Path]:
    from cfd_langgraph.shelf_agent import study_dir_from_env

    found = Path(study_dir) if study_dir is not None else study_dir_from_env()
    return found.resolve() if found is not None else None


def _listing(folder: Path) -> Optional[List[os.DirEntry]]:
    """The entries of ``folder``; None when it does not exist. Any other
    error is raised: a folder that cannot be read is not an empty one."""
    try:
        with os.scandir(folder) as it:
            return list(it)
    except FileNotFoundError:
        return None


def agent_content() -> str:
    """What agent-added code the shelf holds ('' if none): a fetched or
    written source, or a registry entry the agent made. A case can run such
    code without naming it, so its presence is what counts, whether adding
    solvers is switched on or not. A shelf that cannot be read counts."""
    from cfd_langgraph.solver_shelf import shelf_root

    root = shelf_root()
    try:
        for folder in _listing(root / "src") or []:
            for entry in _listing(Path(folder.path)) or [] if folder.is_dir(follow_symlinks=False) else []:
                if entry.name.endswith(".fetch.json"):
                    return f"agent-added source {folder.name}"
        for name in _listing(root / "registry") or []:
            for rev in _listing(Path(name.path)) or [] if name.is_dir(follow_symlinks=False) else []:
                entry = Path(rev.path) / "entry.json"
                if not rev.name.startswith("rev-") or not os.path.lexists(entry):
                    continue
                try:
                    origin = json.loads(entry.read_text()).get("origin")
                except (OSError, ValueError, AttributeError):
                    return f"a registry entry that cannot be read ({name.name})"
                if origin == "agent":
                    return f"agent-added solver {name.name}"
    except OSError as exc:
        return f"a shelf that cannot be read ({exc})"
    return ""


def _why(study: Path) -> str:
    from cfd_langgraph.shelf_agent import RECORD_NAME

    try:
        os.lstat(study / MARKER)
        return "marked earlier"
    except FileNotFoundError:
        pass
    except OSError as exc:
        return f"its marker cannot be checked ({exc})"
    record = study / RECORD_NAME
    try:
        st = os.lstat(record)
    except FileNotFoundError:
        st = None
    except OSError as exc:
        return f"its shelf record cannot be checked ({exc})"
    if st is not None:
        try:
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("not a file")
            doc = json.loads(record.read_text())
            if not isinstance(doc, dict):
                raise ValueError("not a record")
        except (OSError, ValueError) as exc:
            return f"its shelf record cannot be read ({exc})"
        for key, what in (("cases", "a case that ran an agent-added solver"),
                          ("downloads", "a downloaded solver"), ("writes", "a solver the agent wrote")):
            if doc.get(key):
                return f"its shelf record lists {what}"
    content = agent_content()
    if content:
        return f"the shelf holds {content}"
    return ""


def exposed(study_dir: Optional[Path] = None) -> bool:
    """Whether the study (default: the one this process runs) is exposed to
    code nobody reviewed. Once it is, it stays so (a marker in the study);
    outside a study, whenever the shelf holds agent-added code."""
    study = _study(study_dir)
    if study is None:
        return bool(agent_content())
    if str(study) in _EXPOSED:
        return True
    why = _why(study)
    if not why:
        return False
    mark(study, why)
    return True


def reason(study_dir: Optional[Path] = None) -> str:
    study = _study(study_dir)
    if study is None:
        return agent_content()
    return _EXPOSED.get(str(study)) or _why(study)


def mark(study_dir: Path, why: str) -> None:
    """Exposed for good: in this process at once, and on disk (persist) as
    far as it can be written now; a launch persists it or is refused."""
    study = Path(study_dir).resolve()
    with _LOCK:
        _EXPOSED.setdefault(str(study), why)
    try:
        persist(study)
    except Refused:
        pass


def persist(study_dir: Path) -> None:
    """The study's marker (never rewritten or removed) and its line in the
    shelf's list of exposed studies, written if missing. Raises Refused when
    either cannot be: nothing of an exposed study runs until it is on disk."""
    from cfd_langgraph.solver_shelf import shelf_root

    study = Path(study_dir).resolve()
    why = _EXPOSED.get(str(study)) or _why(study) or "marked by hand"
    marker = study / MARKER
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w") as handle:
            json.dump({"since": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "why": why}, handle)
    except FileExistsError:
        pass                                  # there already, in whatever form
    except OSError as exc:
        raise Refused(f"the study's marker {marker} cannot be written ({exc})") from exc
    index = shelf_root() / INDEX
    try:
        listed = set(index.read_text().split("\n")) if os.path.lexists(index) else set()
        if str(study) not in listed:
            index.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(index, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)
            with os.fdopen(fd, "a") as handle:
                handle.write(str(study) + "\n")
    except OSError as exc:
        raise Refused(f"the shelf's list of exposed studies {index} cannot be written ({exc})") from exc


def marked(path: Path) -> str:
    """Why ``path`` belongs to a study exposed to agent-added code ('' if
    nothing says so): it lies in a study on the shelf's list, or a marker
    lies in it or in a folder above it (a study's own, or a case's that ran
    sandboxed, which its copies carry). A list that cannot be read counts."""
    from cfd_langgraph.solver_shelf import shelf_root

    src = Path(path).resolve()
    try:
        index = shelf_root() / INDEX
        listed = [Path(p) for p in index.read_text().split("\n") if p.strip()] if os.path.lexists(index) else []
    except OSError as exc:
        return f"the shelf's list of exposed studies cannot be read ({exc})"
    for other in listed:
        if src == other or other in src.parents:
            return f"{src} lies inside {other}, a study exposed to agent-added code"
    for folder in (src, *src.parents):
        if os.path.lexists(folder / MARKER):
            return f"{folder / MARKER} marks it as exposed to agent-added code"
    return ""


def tainted(source: Path, inputs: bool = False) -> str:
    """Why a folder taken into a study (a starter, an imported case) carries
    files of an exposed study ('' if nothing says so): marked(), a marker
    anywhere below it, or a link in it that leads into such a study.
    A folder of this account's that cannot be read through raises
    (_unsealed). ``inputs``: for a copy of a case's inputs; the folders of
    the case's run outputs (foam_native.loop.is_run_output), which such a
    copy leaves behind, are not looked through, an input folder that is
    itself a link is, and a folder that cannot be read, which cannot be
    copied either, is passed over."""
    why = marked(source)
    if why:
        return why
    root = Path(source).resolve()
    led: set = set()                          # the folders links were followed to

    def link(path: str) -> str:
        real = os.path.realpath(path)
        folder = real if os.path.isdir(real) else os.path.dirname(real)
        if folder in led:
            return ""
        led.add(folder)
        why = marked(Path(folder))
        return f"{path} is a link to {real}: {why}" if why else ""

    starts = [str(root)]
    if inputs:
        from cfd_langgraph.foam_native.loop import is_run_output

        starts += [str(root / n) for n in ("0", "0.orig", "0.org", "constant", "system")
                   if os.path.islink(root / n)]
    for start in starts:
        for top, dirs, files in os.walk(start, onerror=None if inputs else _unsealed):
            if inputs and top == str(root):
                dirs[:] = [d for d in dirs if not is_run_output(d)]
            if MARKER in files or MARKER in dirs:
                return f"{Path(top) / MARKER} marks a folder in it as exposed to agent-added code"
            for name in dirs + files:
                path = os.path.join(top, name)
                why = link(path) if os.path.islink(path) else ""
                if why:
                    return why
    return ""


def needed(*paths: Optional[Path]) -> bool:
    """Whether a program on these files must run sandboxed: this study is
    exposed, or one of the paths belongs to an exposed study (marked)."""
    return exposed() or any(p is not None and bool(marked(Path(p))) for p in paths)


def require_contained(what: str, *paths: Optional[Path]) -> None:
    """Refuse (raise Refused) ``what``, a feature that would run a study's
    files outside the sandbox, in an exposed study or on files from one."""
    why = reason() if exposed() else next((w for w in (marked(Path(p)) for p in paths if p is not None) if w), "")
    if why:
        raise Refused(f"{what} is not available here: it would run a study's files outside the sandbox, "
                      f"and these come from a study exposed to solver code nobody reviewed ({why}).")


def require_contained_argv(what: str) -> None:
    """require_contained for a command-line program: the paths it was given."""
    import sys

    paths = []
    for arg in sys.argv[1:]:
        value = arg.split("=", 1)[1] if arg.startswith("--") and "=" in arg else arg
        if value and not value.startswith("-") and os.path.exists(value):
            paths.append(Path(value))
    require_contained(what, *paths)


def repo_ro() -> List[Path]:
    """The repository's own folders, for a program that reads a starter's
    reference data by a path from the repository's root: the visible
    top-level folders, never .git or other hidden entries."""
    root = _SRC.parent
    return [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]


def _unsealed(exc: OSError) -> None:
    """A folder that could not be listed: raised when it is this account's
    own, which a program run by this account could have sealed to hide what
    it holds. One that is gone, or another account's (a container's root
    left its outputs in a starter), is passed over: no program of ours put
    anything there, and nothing in it can be run or copied."""
    if isinstance(exc, FileNotFoundError):
        return
    try:
        if exc.filename is not None and os.stat(exc.filename).st_uid != os.geteuid():
            return
    except OSError:
        pass
    raise exc


def note_source(study_dir: Path, source: Path) -> bool:
    """A study that takes a folder from an exposed study is exposed too. True
    when that made it so; a folder that cannot be read counts."""
    try:
        why = tainted(source)
    except OSError as exc:
        why = f"{source} cannot be read through ({exc})"
    if why:
        mark(study_dir, f"it took {source}: {why}")
        return True
    return False


def carry_mark(source: Path, dest: Path, inputs: bool = False) -> bool:
    """A copy of a folder of an exposed study is marked too, so that its
    programs run sandboxed wherever it lies: a marker written in ``dest``
    when ``source`` is tainted (``inputs``: as tainted's) or cannot be read
    through. For copies that take only some files (a case's inputs). True
    when it marked ``dest``."""
    try:
        why = tainted(source, inputs)
    except OSError as exc:
        why = f"{source} cannot be read through ({exc})"
    if not why:
        return False
    mark_copy(dest, f"a copy of {source}: {why}")
    return True


def took(source: Path, dest: Path) -> bool:
    """A case is being copied from ``source`` into ``dest``: when it carries
    files of an exposed study, the copy and the study that takes it are
    exposed too, before anything of it runs. For copies that take only some
    folders of a case and so leave its marker behind. Its outputs, which
    stay behind too, are not looked through. True when it did."""
    if not carry_mark(source, dest, inputs=True):
        return False
    study = _study(None)
    if study is not None:
        mark(study, f"it took {source}, which carries files of an exposed study")
    return True


def mark_copy(dest: Path, why: str) -> None:
    """A marker written in ``dest`` (a copy of a folder of an exposed study,
    or one made in an exposed study), unless one is there."""
    marker = Path(dest) / MARKER
    if not os.path.lexists(marker) or os.path.islink(marker):
        write_text(marker, json.dumps({"since": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "why": why}))


# --------------------------------------------------------------------------- #
# Making a written folder safe again                                            #
# --------------------------------------------------------------------------- #

def links(root: Path) -> Dict[str, str]:
    """Every link under ``root`` (relative path: its target as written)."""
    root = Path(root)
    found: Dict[str, str] = {}
    for top, dirs, files in os.walk(root):
        for name in dirs + files:
            path = os.path.join(top, name)
            if os.path.islink(path):
                try:
                    found[os.path.relpath(path, root)] = os.readlink(path)
                except OSError:
                    continue
    return found


def _bad_link(path: Path, root: Path, before: Optional[str], names: Iterable[str]) -> str:
    """Why a link may not stay ('' if it may): it reaches a record or a
    ledger, leads nowhere, or leads out of ``root`` (unless it was there
    before the run with the same target)."""
    target = os.readlink(path)
    if path.name in RECORDS or path.name in names:
        return f"a link in place of the record {path.name}"   # a record is never a link
    real = Path(os.path.realpath(path))
    if real.name in RECORDS or real.name in names or LEDGER in real.parts:
        return f"a link to the record {target}"
    if real == root or root in real.parents:
        return "" if os.path.exists(real) else f"a link to {target}, which does not exist"
    if before is not None and before == target:
        return ""                             # the framework's own, untouched
    return f"a link out of the folder, to {target}"


def _own_copy(path: Path) -> None:
    """A regular file with more than one name given a file of its own, so
    that writing through another name (one a sandboxed program made, beside
    a record kept read-only) can no longer change it."""
    side = path.with_name(f".{path.name}.own-{os.getpid()}-{threading.get_ident()}")
    src = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        dst = os.open(side, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(src, "rb", closefd=False) as fin, os.fdopen(dst, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    finally:
        os.close(src)
    os.replace(side, path)


def _records_in(root: Path, names: Iterable[str], skip: Iterable[str] = ()) -> List[str]:
    """The record files under ``root`` (relative paths): regular files (never
    a link) named as one of RECORDS or ``names``, outside the ``skip``
    folders."""
    wanted = set(RECORDS) | set(names)
    skipped = {os.path.normpath(s) for s in skip}
    found: List[str] = []
    for top, dirs, files in os.walk(root):
        rel_top = os.path.relpath(top, root)
        dirs[:] = [d for d in dirs if os.path.normpath(os.path.join(rel_top, d)) not in skipped]
        found += [os.path.normpath(os.path.join(rel_top, f)) for f in files
                  if f in wanted and _regular(os.path.join(top, f))]
    return found


def _regular(path: str) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def tidy(root: Path, before: Optional[Dict[str, str]] = None, *, keep_ledger: bool = False,
         skip: Iterable[str] = (), names: Iterable[str] = (),
         guard: Optional[Iterable[str]] = None) -> List[str]:
    """Make what a program left under ``root`` safe for the framework to read
    and write: remove links that reach a record or stand in its place, lead
    nowhere or lead out of ``root`` (``before``: the links there before the
    run; one unchanged that leads out stays), special files (pipes, sockets,
    devices), and ledgers (only the study's own, at ``root`` and kept with
    ``keep_ledger``, may exist); give a record with a second name a file of
    its own; give the owner back read and write. ``guard``: the record files
    (relative) there before the run; any other record file is removed, as
    the program made it. Every folder is walked; one that cannot be raises
    Untidy. ``skip``: folders (relative) left to the run that is writing
    them. Returns what was removed."""
    given = Path(os.path.abspath(root))
    if not os.path.lexists(given):
        return []                             # gone since: nothing left to make safe
    root = given.resolve()
    if root != given:
        # A folder of a run swapped for a link (or a folder above it): it is
        # never followed (it could lead into another study or a home folder).
        raise Untidy(f"{given} no longer is the folder that ran: it leads to {root}")
    before = before or {}
    names = tuple(names)
    guarded = None if guard is None else {os.path.normpath(g) for g in guard}
    skipped = {os.path.normpath(s) for s in skip}
    removed: List[str] = []
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            st = os.lstat(folder)
            if stat.S_IMODE(st.st_mode) & 0o700 != 0o700:
                os.chmod(folder, stat.S_IMODE(st.st_mode) | 0o700)
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError as exc:
            raise Untidy(f"{folder} cannot be read through ({exc})") from exc
        for entry in entries:
            path = Path(entry.path)
            rel = os.path.relpath(path, root)
            if rel in skipped:
                continue
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise Untidy(f"{path} cannot be checked ({exc})") from exc
            try:
                if stat.S_ISLNK(st.st_mode):
                    why = _bad_link(path, root, before.get(rel), names)
                    if why:
                        path.unlink()
                        removed.append(f"{rel} ({why})")
                elif stat.S_ISDIR(st.st_mode):
                    if entry.name == LEDGER and not (keep_ledger and folder == root):
                        # Opened up from the top: a walk skips a folder it
                        # cannot read, and deleting it would then fail here
                        # and at every later launch.
                        U.unseal(path)
                        shutil.rmtree(path)
                        removed.append(f"{rel} (a ledger only the framework writes)")
                    else:
                        stack.append(path)
                elif stat.S_ISREG(st.st_mode):
                    record = entry.name in RECORDS or entry.name in names
                    if record and guarded is not None and os.path.normpath(rel) not in guarded:
                        path.unlink()
                        removed.append(f"{rel} (a record only the framework writes)")
                        continue
                    if record and st.st_nlink > 1:
                        _own_copy(path)
                        removed.append(f"{rel} (a record with another name; it has a file of its own now)")
                    if stat.S_IMODE(st.st_mode) & 0o600 != 0o600:
                        os.chmod(path, stat.S_IMODE(st.st_mode) | 0o600)
                else:
                    path.unlink()
                    removed.append(f"{rel} (not a file or folder)")
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise Untidy(f"{path} cannot be made safe ({exc})") from exc
    return removed


def open_folder(root: Path, path: Path) -> int:
    """A descriptor for the folder ``path`` (``root`` or one under it),
    opened without following any link on the way, ``root`` itself included."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parts = Path(path).relative_to(root).parts
    fd = os.open(root, flags)
    for part in parts:
        try:
            nxt = os.open(part, flags, dir_fd=fd)
        finally:
            os.close(fd)
        fd = nxt
    return fd


def list_folder(root: Path, path: Path) -> Dict[str, os.stat_result]:
    """What the folder ``path`` (under ``root``) holds, each name with its own
    lstat, read without following a link: for a folder a program is still
    writing."""
    found: Dict[str, os.stat_result] = {}
    fd = open_folder(root, path)
    try:
        for name in os.listdir(fd):
            try:
                found[name] = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except OSError:
                continue
    finally:
        os.close(fd)
    return found


def walk_folder(root: Path, path: Path):
    """os.walk of the folder ``path`` (``root`` or one under it), each name
    relative to it, by open folders and not by names: a program still writing
    it cannot put a link in a folder's place between the look and the step
    into it."""
    fd = open_folder(root, path)
    try:
        for folder, dirs, files, _ in os.fwalk(".", dir_fd=fd):
            yield folder, dirs, files
    finally:
        os.close(fd)


def open_inside(root: Path, path: Path):
    """``path`` (under ``root``) opened for reading without following any
    link on the way, ``root`` itself included, and without waiting on a pipe;
    only a regular file opens. For reading a folder a program is still
    writing."""
    root, path = Path(root), Path(path)
    parts = path.relative_to(root).parts
    if not parts:
        raise IsADirectoryError(errno.EISDIR, "a folder", str(path))
    fd = open_folder(root, path.parent)
    try:
        handle = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    finally:
        os.close(fd)
    if not stat.S_ISREG(os.fstat(handle).st_mode):
        os.close(handle)
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    return os.fdopen(handle, "rb")


def copy_file(src: Path, dest: Path) -> None:
    """``src`` copied to ``dest`` (its contents, mode and times) without
    following a link on the way to it from the study (or the topmost marked
    folder) holding it, nor at ``dest``, and without waiting on a pipe. Only
    a regular file is copied; anything else raises OSError. For the files a
    study gives a case, which a sandboxed script could have swapped."""
    from cfd_langgraph.shelf_agent import study_dir_from_env

    absolute = Path(os.path.abspath(src))
    raw = study_dir_from_env()
    roots = [r for r in (_study(None), Path(os.path.abspath(raw)) if raw is not None else None) if r is not None]
    root = next((r for r in roots if r in absolute.parents), None)
    if root is None:
        root = next((f for f in reversed(absolute.parents)
                     if f != Path(f.anchor) and os.path.lexists(f / MARKER)), absolute.parent)
    dest = Path(dest)
    with open_inside(root, absolute) as fin:
        st = os.fstat(fin.fileno())
        if os.path.islink(dest) or (os.path.lexists(dest) and not os.path.isfile(dest)):
            os.unlink(dest)
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, stat.S_IMODE(st.st_mode))
        with os.fdopen(fd, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns), follow_symlinks=False)


def unlinked(path: Path) -> Path:
    """``path`` by its path as given (absolute), after checking that no
    folder on the way to it from the study (or the topmost marked folder)
    holding it, nor ``path`` itself, is a link: a sandboxed program, or a
    crash in one, could have left one there for the framework to write
    through, into another study or a home folder. Raises Refused."""
    from cfd_langgraph.shelf_agent import study_dir_from_env

    absolute = Path(os.path.abspath(path))
    raw = study_dir_from_env()
    roots = [r for r in (_study(None), Path(os.path.abspath(raw)) if raw is not None else None) if r is not None]
    top = next((r for r in roots if r in absolute.parents), None)
    if top is None:
        top = next((f for f in reversed(absolute.parents)
                    if f != Path(f.anchor) and os.path.lexists(f / MARKER)), None)
    if top is None:
        top = absolute.parent             # no study, no marked folder: its own folder
        if os.path.islink(top):
            raise Refused(f"{top} is a link; nothing is written through one into {absolute}")
    step = top
    for part in absolute.relative_to(top).parts:
        step = step / part
        if os.path.islink(step):
            raise Refused(f"{step} is a link; nothing is written through one into {absolute}")
    return absolute


def write_text(path: Path, text: str) -> None:
    """Write a file of a folder a program wrote, in place of whatever has its
    name: a link there is replaced, never written through."""
    path = Path(path)
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) and not stat.S_ISDIR(st.st_mode):
            path.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w") as handle:
        handle.write(text)


def _under(root: Path, path: Path) -> Tuple[Path, Tuple[str, ...]]:
    """``root`` made absolute, and the steps from it to ``path``; raises
    OSError when ``path`` is not a place inside it."""
    root, path = Path(os.path.abspath(root)), Path(os.path.abspath(path))
    if root not in path.parents:
        raise PermissionError(errno.EPERM, f"not inside {root}", str(path))
    return root, path.relative_to(root).parts


def _made_folder(root: Path, parts: Iterable[str]) -> int:
    """A descriptor for the folder ``parts`` below ``root``, each opened from
    the one above it without following a link, and made when missing."""
    folder = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, folder)
    for part in parts:
        try:
            try:
                os.mkdir(part, 0o755, dir_fd=fd)
            except FileExistsError:
                pass
            nxt = os.open(part, folder, dir_fd=fd)
        finally:
            os.close(fd)
        fd = nxt
    return fd


def make_under(root: Path, path: Path) -> None:
    """Make the folder ``path`` under ``root``, with the missing ones above
    it, while a sandboxed program may still be writing there (write_under)."""
    os.close(_made_folder(*_under(root, path)))


def write_under(root: Path, path: Path, text: str, mode: Optional[int] = None) -> None:
    """Write ``path``, a file under ``root``, while a sandboxed program may
    still be writing its folder: each folder is opened from the one above it
    without following a link (and made when missing), and whatever has the
    file's name but is no plain file is replaced, never written through.
    ``mode``: the file's permissions (None: those it has, or a new file's).
    Raises OSError when a folder on the way is a link, or ``path`` lies
    outside ``root``."""
    root, parts = _under(root, path)
    fd = _made_folder(root, parts[:-1])
    try:
        try:
            if not stat.S_ISREG(os.stat(parts[-1], dir_fd=fd, follow_symlinks=False).st_mode):
                os.unlink(parts[-1], dir_fd=fd)
        except FileNotFoundError:
            pass
        handle = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_NONBLOCK,
                         0o644, dir_fd=fd)
    finally:
        os.close(fd)
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        if not stat.S_ISREG(os.fstat(out.fileno()).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        if mode is not None:
            os.fchmod(out.fileno(), mode)
        out.write(text)


# --------------------------------------------------------------------------- #
# The journal: what a launch must undo, kept where no program can write         #
# --------------------------------------------------------------------------- #

def _journal_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "cfd-scientist" / "case_sandbox"


def _write_journal(path: Path, token: Dict[str, Any]) -> None:
    """Written whole or not at all (a crash mid-write leaves no half journal
    that recover() could not read): to a side file, then renamed."""
    side = path.with_name(path.name + ".part")
    side.write_text(json.dumps(token))
    os.replace(side, path)


def _started(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def _undo(token: Dict[str, Any]) -> List[str]:
    """Remove the record mount points the launch created (still empty), tidy
    every folder it could write, delete its scratch folder."""
    for target in token["created"]:
        target = Path(target)
        try:
            st = os.lstat(target)
            if stat.S_ISREG(st.st_mode) and st.st_size == 0:
                target.unlink()
            elif stat.S_ISDIR(st.st_mode) and not any(target.iterdir()):
                target.rmdir()
        except OSError:
            pass
    removed: List[str] = []
    problems: List[str] = []
    for item in token["roots"]:
        try:
            removed += tidy(Path(item["root"]), item["links"], keep_ledger=item["keep_ledger"],
                            skip=item.get("skip", ()), names=token.get("names", ()), guard=item.get("guard"))
        except Untidy as exc:
            problems.append(str(exc))
    scratch = Path(token["scratch"])
    try:
        U.unseal(scratch)
    except OSError:
        pass
    shutil.rmtree(scratch, ignore_errors=True)
    if problems:
        raise Untidy("; ".join(problems))
    return removed


def recover() -> List[str]:
    """Finish the launches that were left unfinished: those of processes that
    ended without finishing them (a crash, a kill), and those whose finish()
    failed (marked "failed"), which are tried again. Returns what could not
    be made safe; a journal that cannot be read is reported too."""
    with _RECOVER_LOCK:
        left: List[str] = []
        entries = _listing(_journal_dir()) or []
        for entry in entries:
            if not entry.name.endswith(".json"):
                continue
            try:
                token = json.loads(Path(entry.path).read_text())
                pid = int(token["pid"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                left.append(f"the journal {entry.path} cannot be read ({exc})")
                continue
            alive = bool(_started(pid)) and _started(pid) == token.get("started")
            failed = token.get("failed") or str(Path(entry.path)) in _FAILED
            if alive and not failed:
                continue                      # its run is still going
            try:
                _undo(token)
                Path(entry.path).unlink(missing_ok=True)
                _FAILED.discard(str(Path(entry.path)))
            except (Untidy, KeyError, TypeError) as exc:
                left.append(str(exc))
        return left


def recover_at_start(study_dir: Path) -> List[str]:
    """At a study's start or resume, before any of its records is read: the
    sandboxed launches a crash left unfinished are finished (recover), so a
    record a sandboxed program forged before the crash is gone first. Only
    in an exposed study; returns what could not be made safe (every launch
    is refused until it can)."""
    if not needed(Path(study_dir)):
        return []
    left = recover()
    for problem in left:
        print(f"[sandbox] not yet safe: {problem}", flush=True)
    return left


# --------------------------------------------------------------------------- #
# Running a program                                                             #
# --------------------------------------------------------------------------- #

def _anchor(path: Path, study: Optional[Path]) -> Path:
    """The folder to make readable for a program given ``path`` to read: the
    study holding it, or the topmost folder holding it that carries a
    marker, by its path as given (no link in it followed); else ``path``
    itself. A folder inside a study is never bound by itself: a program
    writing there could swap it for a link out of the study (to a home
    folder's secrets) between the caller's check and the launch, and the
    link would be followed then. Inside the sandbox it leads nowhere."""
    from cfd_langgraph.shelf_agent import study_dir_from_env

    absolute = Path(os.path.abspath(path))
    raw = study_dir_from_env()
    for root in (study, Path(os.path.abspath(raw)) if raw is not None else None):
        if root is not None and (absolute == root or root in absolute.parents):
            return study if study is not None else root
    for folder in (*reversed(absolute.parents), absolute):
        if folder != Path(folder.anchor) and os.path.lexists(folder / MARKER):
            return folder
    return absolute


def _read_only(openfoam: str, env: Dict[str, str], study: Optional[Path], extra: Iterable[Path]) -> List[Path]:
    from cfd_langgraph.solver_shelf import shelf_root

    roots: List[Path] = list(U.openfoam_ro(openfoam)) if openfoam else []
    for key, value in env.items():
        if (key.endswith("_ARCH_PATH") or key == "ParaView_DIR") and value and os.path.isabs(value):
            roots.append(Path(value))
    roots += [shelf_root(), *U.python_ro(), _SRC, *[_anchor(Path(p), study) for p in extra]]
    if study is not None:
        roots.append(study)
    from cfd_langgraph.credentials import credential_dirs

    home = Path.home().resolve()
    secret = credential_dirs()
    out: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        root = root.resolve()
        # Never the home folder, nor a folder holding it.
        if root == home or root in home.parents or root in out:
            continue
        # Nor a credential folder, whoever names it.
        if any(root == s or s in root.parents for s in secret):
            continue
        out.append(root)
    return out


def _bound(value: str, roots: Sequence[Path]) -> str:
    """The entries of a search path that lie in a folder bound inside."""
    kept = []
    for part in value.split(os.pathsep):
        if not part or not os.path.isabs(part):
            continue
        real = Path(os.path.realpath(part))
        if any(real == r or r in real.parents for r in roots):
            kept.append(part)
    return os.pathsep.join(kept)


def _home_check(folder: Path) -> None:
    home = Path.home().resolve()
    if folder == home or folder in home.parents or str(folder) == "/":
        raise Refused(f"{folder} holds the home folder; a sandboxed program cannot be given it")


def prepare(cmd: Sequence[str], cwd: Path, env: Optional[Dict[str, str]], *,
            writer: Optional[int] = None, **options: Any) -> Tuple[List[str], Dict[str, str], Dict[str, Any]]:
    """_prepare's launch, its writable folders held (file_ledger.busy) until
    finish(): it waits while a sandboxed study script (file_ledger.writer_start)
    other than ``writer``, its own, could write in them, and a script that
    starts while it runs is given them read-only. So no script can swap a
    folder for a link between this launch's checks and its end."""
    from cfd_langgraph import file_ledger

    case = Path(options.get("case") or cwd).resolve()
    rw = [Path(p).resolve() for p in options.get("rw", ())]
    hold = file_ledger.busy([case, *rw], writer)
    try:
        argv, launch_env, token = _prepare(cmd, cwd, env, **options)
    except BaseException:
        file_ledger.idle(hold)
        raise
    token["busy"] = hold
    return argv, launch_env, token


def _prepare(cmd: Sequence[str], cwd: Path, env: Optional[Dict[str, str]], *,
             case: Optional[Path] = None, rw: Iterable[Path] = (), ro: Iterable[Path] = (),
             keep_ro: Iterable[Path] = (), records: bool = True, skip: Iterable[str] = (),
             names: Iterable[str] = (), openfoam: str = "", guard_records: bool = False,
             extra: Sequence[str] = (), extra_env: Optional[Dict[str, str]] = None,
             ) -> Tuple[List[str], Dict[str, str], Dict[str, Any]]:
    """The bubblewrap command line that runs ``cmd`` in ``cwd``, the
    environment bubblewrap itself starts with, and what finish() needs.

    ``case``: the folder the program owns (default ``cwd``), writable;
    ``rw``: more writable folders; ``ro``: more folders readable inside;
    ``keep_ro``: files or folders inside the writable ones kept read-only;
    ``records``: the framework's records in ``case`` kept read-only (and not
    creatable); ``skip``: folders under ``case`` (relative) another run is
    writing, left to it when tidying; ``names``: more record names no link
    may reach; ``guard_records``: a record file the program creates anywhere
    in the writable folders is removed afterwards (by finish(), or by
    recover() after a crash); ``extra``: more bubblewrap mount arguments
    (untrusted.argv); ``extra_env``: more variables set inside. Every
    writable folder is marked (MARKER, kept read-only): what a sandboxed
    program wrote is run sandboxed again. Raises Refused or
    untrusted.Unavailable when the program cannot be run safely."""
    if not U.available():
        raise U.Unavailable(f"{U.BWRAP} is not installed; this study's programs run only in its sandbox")
    # A folder an earlier run left unsafe is never launched into again: its
    # links would count as the framework's own in this run's snapshot.
    left = recover()
    if left:
        raise Refused("folders an earlier sandboxed run wrote could not be made safe: " + "; ".join(left)[:2000])
    study = _study(None)
    if study is not None:
        mark(study, reason(study) or "marked by hand")
        persist(study)
    case = Path(case if case is not None else cwd).resolve()
    source = dict(env if env is not None else os.environ)
    openfoam = openfoam or source.get("WM_PROJECT_DIR", "")
    writable = [case] + [r for r in (Path(p).resolve() for p in rw) if r != case]
    # The journals lie where no sandboxed program can write: a forged one
    # would name folders for recover() to delete on the host.
    journals = _journal_dir().resolve()
    for folder in writable:
        _home_check(folder)
        if not folder.is_dir():
            raise Refused(f"{folder} is not a folder")
        if folder == journals or folder in journals.parents or journals in folder.parents:
            raise Refused(f"{folder} holds or lies in the sandbox's journals ({journals}); "
                          "set XDG_STATE_HOME outside the study")
    # Every folder it may write is marked, so that a program run there later
    # (a retry on the host, a copy of the folder) is sandboxed too.
    names = list(names)
    for folder in writable:
        marker = folder / MARKER
        try:
            if os.path.islink(marker) or (os.path.lexists(marker) and not os.path.isfile(marker)):
                marker.unlink()
            if not os.path.lexists(marker):
                write_text(marker, json.dumps({"since": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                               "why": "its programs ran in the sandbox for untrusted code"}))
        except OSError as exc:
            raise Refused(f"its marker {marker} cannot be written ({exc})") from exc
    roots = [{"root": str(folder), "links": links(folder),
              "keep_ledger": folder == study or os.path.isdir(folder / LEDGER) and not records,
              "skip": list(skip) if folder == case else []} for folder in writable]
    if guard_records:
        for item in roots:
            item["guard"] = _records_in(Path(item["root"]), names, item["skip"])
    scratch = Path(tempfile.mkdtemp(prefix="case_sandbox_"))
    empty_file, empty_dir = scratch / "empty", scratch / "empty_dir"
    empty_file.touch()
    empty_dir.mkdir()
    os.chmod(empty_file, 0o444)
    os.chmod(empty_dir, 0o555)
    protect: List[Tuple[Path, Path]] = []
    created: List[Path] = []

    def alone(target: Path) -> None:
        # A file kept read-only has no second name a program could write it
        # through (a hard link made beside it while it was writable).
        try:
            if os.path.isfile(target) and not os.path.islink(target) and os.lstat(target).st_nlink > 1:
                _own_copy(target)
        except OSError as exc:
            shutil.rmtree(scratch, ignore_errors=True)
            raise Refused(f"{target} has another name and cannot be given a file of its own ({exc})") from exc

    if records:
        for name in RECORDS + (LEDGER,):
            target = case / name
            if os.path.islink(target):
                target.unlink()               # a record is never a link
            if os.path.lexists(target):
                alone(target)
                protect.append((target, target))
            else:
                protect.append((empty_dir if name == LEDGER else empty_file, target))
                created.append(target)
    pins: List[Path] = []
    for p in keep_ro:
        p = Path(p)
        if os.path.islink(p):
            if not (p.name in RECORDS or p.name in names):
                shutil.rmtree(scratch, ignore_errors=True)
                raise Refused(f"{p} is a link; what is kept read-only for a sandboxed program cannot be one")
            # A record is never a link: removed, and its name held by an
            # empty read-only file for the run. It is no record that was
            # there before (_records_in), so a file found there afterwards
            # is removed (guard_records).
            p.unlink()
            protect.append((empty_file, p))
            created.append(p)
        elif not os.path.lexists(p):
            continue
        else:
            alone(p)
            protect.append((p, p))
        # Every folder between a writable root and ``p`` is bound onto
        # itself (still writable): a mount point cannot be renamed or
        # removed, so no folder above ``p`` can be moved aside and a
        # forged file put at its path.
        real = Path(os.path.realpath(p))
        for root in writable:
            if root in real.parents:
                folder = real.parent
                while folder != root:
                    if folder not in pins:
                        pins.append(folder)
                    folder = folder.parent
    pins.sort(key=lambda f: len(f.parts))
    # The markers stay: a program cannot unmark the folders it wrote.
    for folder in writable:
        if (folder / MARKER, folder / MARKER) not in protect:
            protect.append((folder / MARKER, folder / MARKER))
    token: Dict[str, Any] = {"pid": os.getpid(), "started": _started(os.getpid()), "case": str(case),
                             "roots": roots, "scratch": str(scratch), "created": [str(c) for c in created],
                             "names": list(names)}
    with _LOCK:
        _SEQ[0] += 1
        seq = _SEQ[0]
    journal = _journal_dir() / f"{os.getpid()}-{seq}-{int(time.time())}.json"
    try:
        journal.parent.mkdir(parents=True, exist_ok=True)
        _write_journal(journal, token)
    except OSError as exc:
        shutil.rmtree(scratch, ignore_errors=True)
        raise Refused(f"its journal {journal} cannot be written ({exc})") from exc
    token["journal"] = str(journal)
    ro_roots = [p for p in _read_only(openfoam, source, study, ro) if p not in writable]
    keep = {k: source[k] for k in ENV_KEEP if source.get(k)}
    keep.update(extra_env or {})
    inside = ro_roots + writable
    lines = []
    if openfoam:
        lines.append(f"source {shlex.quote(openfoam)}/etc/bashrc >/dev/null 2>&1 || exit 97")
    for key in PATH_KEYS:
        value = _bound(source.get(key, ""), inside)
        if value:
            lines.append(f'export {key}={shlex.quote(value)}"${{{key}:+:${key}}}"')
    script = "; ".join(lines + ['exec "$@"'])
    box = scratch / "box"
    box.mkdir()
    full = U.argv(["bash", "-c", script, "case-sandbox", *[str(c) for c in cmd]], workdir=Path(cwd).resolve(),
                  rw=writable + pins, ro=ro_roots, env=keep, scratch=box, protect=protect, extra=extra)
    token.update({"box": str(box), "floor": min(U.FREE_FLOOR, U._free(case) // 2)})
    return full, dict(U.LAUNCH_ENV), token


def over_limits(token: Dict[str, Any], pid: Optional[int] = None) -> str:
    """Why a sandboxed run must stop now ('' if it need not): its disk is
    nearly full, or its private /tmp grew too large."""
    if U._free(Path(token["case"])) < token["floor"]:
        return f"the disk holding {token['case']} is nearly full"
    held = U.deleted_bytes(pid) if pid else 0
    if U.du(Path(token["box"])) + held > U.TMP_BYTES:
        return f"its private /tmp and /dev/shm grew past {U.TMP_BYTES} bytes"
    return ""


def finish(token: Dict[str, Any], skip: Iterable[str] = ()) -> List[str]:
    """After the run, before the framework touches its folders again: the
    empty record mount points removed, the folders tidied (tidy), the
    scratch folder and the journal deleted. ``skip``: more folders (relative
    to the run's own folder) another run is writing now, left to it. Returns
    what was removed; raises Untidy (journal kept, so the next launch tries
    again) when a folder could not be made safe."""
    from cfd_langgraph import file_ledger

    more = [s for s in skip if s]
    if more:
        for item in token["roots"]:
            if item["root"] == token["case"]:
                item["skip"] = sorted(set(item.get("skip", [])) | set(more))
    try:
        removed = _undo(token)
    except Untidy:
        file_ledger.idle(token.get("busy"))
        # Kept and marked, so that recover() tries it again even while this
        # process lives, and no launch starts before it succeeds; held in
        # this process too, should the journal itself not take the mark.
        _FAILED.add(str(Path(token["journal"])))
        try:
            saved = {k: v for k, v in token.items() if k != "journal"}
            _write_journal(Path(token["journal"]), {**saved, "failed": True})
        except OSError:
            pass
        raise
    Path(token["journal"]).unlink(missing_ok=True)
    file_ledger.idle(token.get("busy"))
    return removed


def _refused(cmd: Sequence[str], why: str, kwargs: Dict[str, Any]) -> subprocess.CompletedProcess:
    """What subprocess.run would give for a program that could not start."""
    err = f"[harness] Refused: {why}"
    text = bool(kwargs.get("text") or kwargs.get("universal_newlines") or kwargs.get("encoding"))
    out, err_out = ("", err) if text else (b"", err.encode())
    if kwargs.get("check"):
        raise subprocess.CalledProcessError(126, list(cmd), out, err_out)
    return subprocess.CompletedProcess(list(cmd), 126, out, err_out)


def _is_time_name(name: str) -> bool:
    if name == "0.orig":
        return True
    try:
        float(name)
        return True
    except ValueError:
        return False


def case_of(path: Path) -> Path:
    """The case a dictionary file belongs to, from where it lies (not from
    what the folders hold): the folder holding the system/, constant/ or
    time folder it is in (case/system/controlDict, case/0/U and
    case/constant/polyMesh/blockMeshDict all give case)."""
    path = Path(path).absolute()
    for folder in path.parents:
        if folder.name in ("system", "constant") or _is_time_name(folder.name):
            return folder.parent
    return path.parent


def run(cmd: Sequence[str], *, cwd: Optional[Path], env: Optional[Dict[str, str]] = None,
        case: Optional[Path] = None, rw: Iterable[Path] = (), ro: Iterable[Path] = (), see: Iterable[Path] = (),
        keep_ro: Iterable[Path] = (), records: bool = True, **kwargs: Any) -> subprocess.CompletedProcess:
    """subprocess.run for a program on a study's files, run in ``cwd`` (None:
    this process's folder) and owning ``case`` (default ``cwd``). When the
    study is exposed: sandboxed, run in ``cwd`` or else in ``case``; a
    program that cannot be run safely is not started and returns code 126
    with the reason on its error output. Otherwise exactly subprocess.run.
    ``records``, ``keep_ro``: as prepare's (``records`` False for a folder
    that is not a case).
    ``ro``: the program's inputs, readable inside; ``see``: more folders
    readable inside that are not its inputs (the repository's code,
    repo_ro()): a study kept among them does not make the program one to
    sandbox."""
    rw, ro = list(rw), list(ro)
    # Every input counts: a script or a case read from an exposed study makes
    # the program one to sandbox, wherever it runs.
    if not needed(case, cwd, *rw, *ro):
        return subprocess.run(list(cmd), cwd=None if cwd is None else str(cwd), env=env, **kwargs)
    if cwd is None and case is None:
        return _refused(cmd, "a program on a study's files needs the folder it owns", kwargs)
    where = Path(cwd if cwd is not None else case)
    try:
        argv, launch_env, token = prepare(cmd, where, env, case=case, rw=rw, ro=[*ro, *see],
                                          keep_ro=list(keep_ro), records=records)
    except (Refused, U.Unavailable) as exc:
        return _refused(cmd, str(exc), kwargs)
    try:
        return subprocess.run(argv, cwd=str(where), env=launch_env, **kwargs)
    finally:
        finish(token)


def run_reader(cmd: Sequence[str], *, env: Optional[Dict[str, str]] = None, read: Iterable[Path] = (),
               **kwargs: Any) -> subprocess.CompletedProcess:
    """subprocess.run for a program that only reads files (foamDictionary
    -expand of a dictionary given by its path). Sandboxed when the study is
    exposed: run in an empty folder of its own, with ``read`` readable;
    else exactly subprocess.run, in this process's folder."""
    read = list(read)
    if not needed(*read):
        return subprocess.run(list(cmd), env=env, **kwargs)
    work = Path(tempfile.mkdtemp(prefix="case_sandbox_reader_"))
    try:
        try:
            argv, launch_env, token = prepare(cmd, work, env, records=False,
                                              ro=[Path(os.path.abspath(p)) for p in read])
        except (Refused, U.Unavailable) as exc:
            return _refused(cmd, str(exc), kwargs)
        try:
            return subprocess.run(argv, cwd=str(work), env=launch_env, **kwargs)
        finally:
            finish(token)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def refusal(what: str, study_dir: Optional[Path] = None) -> str:
    """The message a feature that cannot run sandboxed yet gives in an exposed
    study ('' when the study is not exposed)."""
    if not exposed(study_dir):
        return ""
    return (f"{what} is not available in this study: it is exposed to solver code nobody reviewed "
            f"({reason(study_dir)}), and {what} would run the study's files outside the sandbox. "
            "Every case program of this study runs sandboxed; this feature does not yet. Whoever launches "
            "studies can start a new one with a solver shelf of its own (CFD_SCIENTIST_SHELF).")
