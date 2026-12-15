"""Solvers the agent adds to the shelf itself: download, describe, build, test.

The six entries under solvers/ were written and reviewed by people. This
module lets a study add another when none of them covers its physics: the
agent finds an open-source OpenFOAM solver, downloads it (fetch), writes its
entry and its checks (add), and the framework builds and tests it (install).
Nothing the agent wrote or downloaded is trusted:

  download  git in a sandbox with only https to four code hosts, isolated
            git configuration, a size and time limit; the source is stored
            read-only by commit, src/<name>/<commit>/;
  entry     a closed format checked by code, never run here; immutable
            revisions, registry/<name>/rev-<n>/;
  build     in a sandbox with no network, from a writable copy of the
            source, into builds/<name>/<version>/att-<n>/ (its final path),
            then hashed and made read-only;
  test      each hook of checks.py in its own sandboxed process (prepare with
            the case writable, measure with it read-only, before and after
            the run); the numbers are judged here, against expectations read
            from checks.py's syntax tree, never from running it.

A build passes only if every check passes; only then does the version's
shelf.json name it "current". A study uses it only when the machine owner
has set CFD_SCIENTIST_AGENT_SOLVERS=1, and only in a case whose controlDict
names one of its programs or libraries (solver_shelf.run_env). Its programs
then run like any installed program; the README's "New physics: solvers the
agent adds" says what that means.
"""

from __future__ import annotations

import ast
import fcntl
import functools
import hashlib
import http.client
import json
import math
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from cfd_langgraph import solver_shelf as shelf
from cfd_langgraph import untrusted as U

SETTING = "CFD_SCIENTIST_AGENT_SOLVERS"
LABEL = "added and tested by the agent; not reviewed by a person"
# What a study's report says, word for word, for each solver the agent added:
# the label in a reader's words. Given as the label beside revision, build and
# manifest numbers, it read as pipeline detail, and a paper review had it
# taken out (agent_solver_live run_20261206_2158).
DISCLOSURE = ("{name} was downloaded, built and tested by the AI system that ran this study; "
              "no person reviewed its source code or its tests.")
# The same for a solver the agent wrote itself because GitHub could not be
# reached (write): a reader must not take it for the published code.
WRITTEN_DISCLOSURE = ("{name} was written by the AI system that ran this study, from memory and its knowledge "
                      "of CFD and OpenFOAM, and built and tested by it; it is not a published code, and no "
                      "person reviewed its source code or its tests.")
HOSTS =("github.com", "gitlab.com", "bitbucket.org", "codeberg.org")
LICENSES = ("GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "MIT", "BSD-2-Clause", "BSD-3-Clause",
            "Apache-2.0")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{1,39}$")
PROGRAM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.+-]{0,63}$")
REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
QUANTITY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

MAX_REVISIONS = 8                    # entry revisions one study may add; each costs a build and test
MAX_DOWNLOADS = 5                    # downloads one study may make
MAX_SEARCHES = 30                    # repository searches one study may make
SEARCH_URL = "https://api.github.com/search/repositories"
# A study tries GitHub this many times, waiting this long between tries,
# before it decides that GitHub cannot be reached from the machine: a short
# network hiccup is not a machine without internet. Only then may the agent
# write a solver itself (write) instead of downloading one.
GITHUB_URL = "https://github.com/"
GITHUB_TRIES = 3
GITHUB_WAITS = (10, 30)              # seconds before the second and the third try
GITHUB_TRY_SECONDS = 20
# A solver the agent wrote has no repository: its solver.yaml says so, and
# its licence is OpenFOAM's, the code it is built against.
WRITTEN_REPO = "none"
WRITTEN_LICENSE = "GPL-3.0"
MAX_WRITES = 12                      # written sources one study may store (each edit is a new one)
MAX_WRITTEN_REVISIONS = 16           # entry revisions in a study that writes a solver: its own code
                                     # needs more rounds of build errors than a published one
WRITE_FILES = 400
WRITE_BYTES = 20 * 1024 ** 2
FETCH_BYTES = 2 * 1024 ** 3
FETCH_SECONDS = 15 * 60
BUILD_BYTES = 20 * 1024 ** 3
VALIDATION_BYTES = 20 * 1024 ** 3
BUILD_SECONDS = 4 * 3600
HOOK_SECONDS = 10 * 60               # import plus prepare, or plus measure
MAX_RUN_SECONDS = 6 * 3600
MAX_CHECKS = 10
VERIFY_SECONDS = 600                 # the whole look at the built files (start, ldd, load)
# The longest one install can take: build, look, then per check prepare,
# measure before, run, measure after; plus copying and bookkeeping.
INSTALL_SECONDS = (BUILD_SECONDS + VERIFY_SECONDS + MAX_CHECKS * (MAX_RUN_SECONDS + 3 * HOOK_SECONDS)
                   + 1800)
TOL_CAP = 0.10
JSON_CAP = 64 * 1024
MARK = "@@SHELF_RESULT@@"

ENTRY_FIELDS = ("name", "summary", "domains", "repo", "license", "builds", "provides", "usage", "tutorials")
BUILD_FIELDS = ("fork", "versions", "ref", "build")
PROVIDES_FIELDS = ("applications", "libraries", "start")
CHECK_FIELDS = ("name", "tutorial", "run", "measure", "prepare", "expect", "source", "timeout")
EXPECT_FIELDS = ("quantity", "reference", "source", "rel_tol", "abs_tol", "scale")

WORKER = Path(__file__).resolve().parents[2] / "scripts" / "shelf_check_worker.py"
_ALLOW_FILE_URLS = False             # tests only: local file:// repositories
q = shlex.quote


class Refused(ValueError):
    """The request breaks a rule; the message says which."""


class Busy(RuntimeError):
    """Another process holds the lock."""


def enabled() -> bool:
    return os.environ.get(SETTING, "").strip().lower() in ("1", "true", "yes", "on")


def _require_on() -> None:
    if not enabled():
        raise Refused(f"solvers the agent adds are switched off on this machine (the owner sets {SETTING}=1 "
                      "to allow them; see the README, 'New physics: solvers the agent adds')")
    if not U.available():
        raise Refused(f"{U.BWRAP} (bubblewrap) is not installed; solvers the agent adds are built and "
                      "tested only inside it")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
# Places                                                                        #
# --------------------------------------------------------------------------- #

def _root() -> Path:
    return shelf.shelf_root()


def registry_dir(name: str) -> Path:
    return _root() / "registry" / name


def snapshot_dir(name: str, commit: str) -> Path:
    return _root() / "src" / name / commit


def version_dir(name: str, profile: Dict[str, Any]) -> Path:
    return _root() / "builds" / name / shelf._version_key(profile)


def _inside(path: Path, root: Path) -> bool:
    try:
        Path(os.path.realpath(path)).relative_to(os.path.realpath(root))
        return True
    except ValueError:
        return False


def _rel_inside(rel: Any, root: Path, what: str) -> Path:
    """``root / rel`` for a relative path that stays inside ``root``."""
    if not isinstance(rel, str) or not rel.strip() or rel.startswith("/") or "\x00" in rel:
        raise Refused(f"{what} must be a relative path inside the source, got {rel!r}")
    path = root / rel
    if not _inside(path, root):
        raise Refused(f"{what} {rel!r} leads outside the source")
    return path


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        if path.is_symlink() or not path.is_file():
            return {}
        doc = json.loads(path.read_text())
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, doc: Any) -> None:
    """Through a temporary file and a rename: never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    with os.fdopen(fd, "w") as handle:
        json.dump(doc, handle, indent=2, default=str)
    os.replace(tmp, path)


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        try:
            U.unseal(path)
        except OSError:
            pass
        shutil.rmtree(path, ignore_errors=True)


def _read_regular(path: Path, root: Path, cap: int) -> str:
    """Text of a regular file inside ``root``, never through a link."""
    try:
        st = os.lstat(path)
    except OSError:
        return ""
    if not stat.S_ISREG(st.st_mode) or not _inside(path, root):
        return ""
    with open(path, "rb") as handle:
        return handle.read(cap).decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# Locks                                                                         #
# --------------------------------------------------------------------------- #

@contextmanager
def _lock(key: str, wait: float = 0.0, busy: str = "") -> Iterator[None]:
    """An exclusive flock on <shelf>/locks/<key>.lock (a folder no sandbox
    sees; its files are never deleted). Freed when this process ends, never
    inherited by a child (close-on-exec)."""
    folder = _root() / "locks"
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(folder / f"{key}.lock"), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Busy(busy or f"busy: {key} is held by another process") from None
                time.sleep(0.2)
        yield
    finally:
        os.close(fd)


def _name_key(name: str) -> str:
    return "name-" + name.lower()


def _progress(name: str, profile: Dict[str, Any]) -> Path:
    return version_dir(name, profile) / "records" / "progress.log"


def _busy_message(name: str, profile: Optional[Dict[str, Any]] = None) -> str:
    tail = ""
    if profile:
        log = _progress(name, profile)
        if log.is_file():
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
    return (f"busy: another process is fetching, building or testing {name}; wait for it to finish"
            + (f". Last lines of its log:\n{tail}" if tail else ""))


# --------------------------------------------------------------------------- #
# The study's record                                                            #
# --------------------------------------------------------------------------- #

RECORD_NAME = "shelf_record.json"


def study_dir_from_env() -> Optional[Path]:
    raw = os.environ.get("CFD_SCIENTIST_INSIDE_STUDY", "")
    return Path(raw) if raw and Path(raw).is_dir() else None


def _study_key(study_dir: Path) -> str:
    return "study-" + _sha(str(Path(study_dir).resolve()).encode())[:16]


def study_update(study_dir: Optional[Path], change: Callable[[Dict[str, Any]], Any]) -> Any:
    """Apply ``change`` to the study's shelf_record.json under its lock;
    returns what ``change`` returns. No study, nothing recorded."""
    if study_dir is None:
        return change({"searches": [], "downloads": [], "writes": [], "revisions": [], "installs": [],
                       "cases": []})
    with _lock(_study_key(study_dir), wait=60):
        path = Path(study_dir) / RECORD_NAME
        doc = _read_json(path)
        for key in ("searches", "downloads", "writes", "revisions", "installs", "cases"):
            if not isinstance(doc.get(key), list):
                doc[key] = []
        out = change(doc)
        _write_json(path, doc)
        return out


def _reserve(study_dir: Optional[Path], kind: str, limit: int, item: Dict[str, Any]) -> None:
    def change(doc: Dict[str, Any]) -> None:
        if len(doc[kind]) >= limit:
            raise Refused(f"this study has used its {limit} {kind}; it cannot make another")
        doc[kind].append({**item, "at": _now()})
    study_update(study_dir, change)


# --------------------------------------------------------------------------- #
# Names                                                                         #
# --------------------------------------------------------------------------- #

def check_name(name: Any) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise Refused(f"the name {name!r} must start with a letter and hold 2-40 letters, digits, - or _")
    return name


def agent_names() -> List[str]:
    root = _root() / "registry"
    return sorted(p.name for p in root.iterdir() if p.is_dir() and NAME_RE.match(p.name)) if root.is_dir() else []


def _fetched_names() -> List[str]:
    root = _root() / "src"
    return sorted(p.name for p in root.iterdir() if p.is_dir() and NAME_RE.match(p.name)) if root.is_dir() else []


def _claim_name(name: str, repo: str) -> None:
    """The name is free, or already this agent solver's, from this repository."""
    lower = name.lower()
    for repo_name in shelf.repository_entries():
        if repo_name.lower() == lower:
            raise Refused(f"{name!r} is the name of a solver in the repository's solvers/; choose another")
    for other in set(agent_names()) | set(_fetched_names()):
        if other.lower() == lower and other != name:
            raise Refused(f"{name!r} differs only in case from the agent solver {other!r}; use that name")
    for rec in _fetch_records(name):
        if rec.get("repo") != repo:
            raise Refused(f"{name!r} already names a solver from {rec.get('repo')}; choose another name")


@functools.lru_cache(maxsize=4)
def _trusted_names(project_dir: str) -> Tuple[frozenset, frozenset]:
    """Programs on the installation's PATH and the system's, and libraries
    on its library path: names an added solver may not take."""
    env: Dict[str, str] = dict(os.environ)
    if project_dir:
        try:
            from cfd_langgraph.foam_native.openfoam_env import resolve_openfoam_env

            env = dict(resolve_openfoam_env(project_dir))
        except Exception:  # noqa: BLE001
            pass
    programs, libraries = set(), set()
    for d in env.get("PATH", "").split(":") + ["/usr/bin", "/bin", "/usr/sbin", "/sbin", "/usr/local/bin"]:
        if d.startswith("/"):
            try:
                programs.update(os.listdir(d))
            except OSError:
                pass
    lib_dirs = env.get("LD_LIBRARY_PATH", "").split(":") + [
        env.get("FOAM_LIBBIN", ""), "/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/lib",
        "/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"]
    for d in lib_dirs:
        if not d.startswith("/") or not os.path.isdir(d):
            continue
        folders = [d] + [os.path.join(d, s) for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))]
        for folder in folders:
            try:
                libraries.update(f.split(".so")[0] for f in os.listdir(folder) if ".so" in f)
            except OSError:
                pass
    return frozenset(programs), frozenset(libraries)


def _declared(solver: Dict[str, Any]) -> Tuple[set, set]:
    provides = solver.get("provides") or {}
    runtime = solver.get("runtime") or {}
    programs = {str(a) for a in provides.get("applications") or []}
    programs |= {str(p) for p in (runtime.get("programs") or {})}
    if runtime.get("wrapper"):
        programs.add(str(runtime["wrapper"]))
    return programs, {str(lib) for lib in provides.get("libraries") or []}


def name_clashes(name: str, programs: List[str], libraries: List[str], project_dir: str) -> List[str]:
    """Programs and libraries ``name`` declares that another holds already:
    the system, the OpenFOAM installation, any repository entry (installed or
    not) and every other agent entry."""
    trusted_programs, trusted_libraries = _trusted_names(project_dir)
    taken_programs: Dict[str, str] = {p: "this machine or OpenFOAM" for p in trusted_programs}
    taken_libraries: Dict[str, str] = {lib: "this machine or OpenFOAM" for lib in trusted_libraries}
    others = list(shelf.repository_entries().items())
    for other in agent_names():
        if other != name:
            others += [(other, spec) for spec in _all_revision_specs(other)]
    for owner, spec in others:
        progs, libs = _declared(spec)
        taken_programs.update({p: owner for p in progs})
        taken_libraries.update({lib: owner for lib in libs})
    out = [f"program {p} is already provided by {taken_programs[p]}" for p in programs if p in taken_programs]
    out += [f"library {lib} is already provided by {taken_libraries[lib]}" for lib in libraries
            if lib in taken_libraries]
    return out


# --------------------------------------------------------------------------- #
# Download                                                                      #
# --------------------------------------------------------------------------- #

def canonical_repo(url: Any) -> str:
    """``url`` as https://<host>/<owner>/<project>, refused unless it is an
    https address on one of the allowed code hosts."""
    if not isinstance(url, str):
        raise Refused("the repository must be an https address")
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme == "file" and _ALLOW_FILE_URLS:
        return url.strip().rstrip("/")
    if parts.scheme != "https":
        raise Refused(f"only https addresses are fetched, not {url!r}")
    if parts.username or parts.password or parts.port or parts.query or parts.fragment:
        raise Refused(f"the address {url!r} may not carry a user, port, query or fragment")
    host = (parts.hostname or "").lower()
    if host not in HOSTS:
        raise Refused(f"{host or url!r} is not one of the code hosts solvers are fetched from: {', '.join(HOSTS)}")
    path = parts.path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4]
    segments = path.split("/")[1:]
    if not 2 <= len(segments) <= 6 or any(s in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]+", s)
                                           for s in segments):
        raise Refused(f"{url!r} is not a repository address (https://{host}/<owner>/<project>)")
    return f"https://{host}{path}"


def _git_url(canonical: str) -> str:
    return canonical if canonical.startswith("file:") else canonical + ".git"


def _git_flags() -> str:
    flags = ["-c protocol.allow=never", "-c protocol.https.allow=always", "-c http.followRedirects=false",
             "-c credential.helper=", "-c core.hooksPath=/dev/null", "-c core.fsmonitor=false",
             "-c submodule.recurse=false", "-c advice.detachedHead=false", "-c init.defaultBranch=main"]
    if _ALLOW_FILE_URLS:
        flags.append("-c protocol.file.allow=always")
    return " ".join(flags)


_GIT_ENV = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1", "GIT_ASKPASS": "/bin/false", "SSH_ASKPASS": "/bin/false"}


def _fetch_records(name: str) -> List[Dict[str, Any]]:
    folder = _root() / "src" / name
    if not folder.is_dir():
        return []
    return [doc for doc in (_read_json(p) for p in sorted(folder.glob("*.fetch.json"))) if doc]


def fetch_record(name: str, commit: str) -> Dict[str, Any]:
    return _read_json(_root() / "src" / name / f"{commit}.fetch.json") if SHA_RE.match(commit or "") else {}


def _first_named(text: str, options: Tuple[Tuple[str, str], ...]) -> str:
    hits = sorted((text.find(word), kind) for word, kind in options if word in text)
    return hits[0][1] if hits else ""


def detect_licenses(src: Path) -> List[str]:
    """Licenses named by the source's own LICENSE*/COPYING* files."""
    found: List[str] = []
    for path in sorted(src.iterdir()):
        if not re.match(r"(?i)^(licen[cs]e|copying)", path.name):
            continue
        text = " ".join(_read_regular(path, src, 300_000).split()).lower()
        # The license whose name comes first is the file's own: the GPL-3.0
        # text itself names the Lesser GPL near its end, and the LGPL text the
        # GPL (porousMultiphaseFoam's COPYING_OPENFOAM read as LGPL-3.0).
        # Its version is the first one named after that (a notice may come
        # before the license's own title).
        lesser = text.find("gnu lesser general public license")
        general = text.find("gnu general public license")
        if lesser >= 0 and (general < 0 or lesser < general):
            kind = _first_named(text[lesser:lesser + 1500], (("version 3", "LGPL-3.0"), ("version 2.1", "LGPL-2.1")))
        elif general >= 0:
            kind = _first_named(text[general:general + 1500], (("version 3", "GPL-3.0"), ("version 2", "GPL-2.0")))
        elif "apache license" in text and "version 2.0" in text:
            kind = "Apache-2.0"
        elif "permission is hereby granted, free of charge" in text:
            kind = "MIT"
        elif "redistribution and use in source and binary forms" in text:
            kind = "BSD-3-Clause" if "neither the name" in text else "BSD-2-Clause"
        else:
            kind = ""
        if kind and kind not in found:
            found.append(kind)
    return found


def _tutorial_cases(src: Path, limit: int = 300) -> List[str]:
    cases = []
    for dirpath, dirs, files in os.walk(src, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d != ".git" and not d.startswith("processor"))
        if Path(dirpath).name == "system" and "controlDict" in files:
            cases.append(str(Path(dirpath).parent.relative_to(src)))
            if len(cases) >= limit:
                break
    return sorted(cases)


def _retry_after(headers: Any) -> int:
    """Seconds GitHub asks to wait: Retry-After, else the rate limit's reset
    when none are left, else a minute."""
    headers = headers or {}
    after = str(headers.get("Retry-After") or "")
    if after.isdigit():
        return max(1, int(after))
    reset = str(headers.get("X-RateLimit-Reset") or "")
    if str(headers.get("X-RateLimit-Remaining")) == "0" and reset.isdigit():
        return max(1, int(reset) - int(time.time()))
    return 60


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is GitHub's answer: it is not followed (a redirect to a
    place that cannot be reached is not "no internet")."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _open_no_redirect(request: urllib.request.Request, timeout: float) -> Any:
    # build_opener keeps the environment's proxy settings, as urlopen does.
    return urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout)


def _github_try() -> str:
    """'' when GitHub answers, whatever it answers below a server error (a
    refusal, a redirect or a rate limit is an answer); else why it did not."""
    request = urllib.request.Request(GITHUB_URL, method="HEAD", headers={"User-Agent": "cfd-scientist-shelf"})
    try:
        with _open_no_redirect(request, GITHUB_TRY_SECONDS):
            return ""
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}" if exc.code >= 500 else ""
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        return f"{type(exc).__name__}: {getattr(exc, 'reason', None) or exc}"


# What each study found when it tried GitHub, kept in this process only. The
# copy in the study's shelf_record.json is for its readers and is never read
# back: a script of the study could write it, and must not open shelf_write
# without the three tries.
_GITHUB: Dict[str, Dict[str, Any]] = {}
_GITHUB_LOCKS: Dict[str, threading.Lock] = {}  # one check at a time, per study
_GITHUB_LOCKS_GUARD = threading.Lock()


def _github_key(study_dir: Optional[Path]) -> str:
    return str(Path(study_dir).resolve()) if study_dir is not None else ""


def _github_lock(key: str) -> threading.Lock:
    with _GITHUB_LOCKS_GUARD:
        return _GITHUB_LOCKS.setdefault(key, threading.Lock())


def github_state(study_dir: Optional[Path]) -> Dict[str, Any]:
    """What this run of the study found when it tried GitHub ({"state":
    "reachable" or "unreachable", "tries": [...]}), or {} before it has."""
    return dict(_GITHUB.get(_github_key(study_dir)) or {})


def reach_github(study_dir: Optional[Path], again: bool = False) -> bool:
    """Whether GitHub can be reached from this machine. The first time a
    study needs it (or ``again``, after a call to it failed), it is tried up
    to GITHUB_TRIES times, GITHUB_WAITS apart, one check at a time. Once it
    could not be reached, that holds for the rest of the run, so the study
    waits only once; a resumed study tries again."""
    key = _github_key(study_dir)
    before = _GITHUB.get(key)
    if before and (before["state"] == "unreachable" or not again):
        return before["state"] == "reachable"    # decided: no wait behind a check
    with _github_lock(key):
        known = _GITHUB.get(key) or {}
        # Decided while this call waited (another call checked): that answer.
        if known.get("state") == "unreachable" or (known and (not again or known is not before)):
            return known["state"] == "reachable"
        tries: List[Dict[str, str]] = []
        for i in range(GITHUB_TRIES):
            if i:
                time.sleep(GITHUB_WAITS[min(i - 1, len(GITHUB_WAITS) - 1)])
            why = _github_try()
            tries.append({"at": _now(), "result": why or "answered"})
            if not why:
                break
        state = {"state": "unreachable" if tries[-1]["result"] != "answered" else "reachable",
                 "tries": tries, "checked_at": _now()}
        _GITHUB[key] = state
    if study_dir is not None:
        try:
            # The latest answer, read under the record's lock: a slower call
            # does not write an older one over it.
            study_update(study_dir, lambda doc: doc.update(github=_GITHUB.get(key) or state))
        except (Busy, OSError, ValueError):
            pass                                 # only the readers' copy is missing
    return state["state"] == "reachable"


def offline_message(study_dir: Optional[Path]) -> str:
    """What the search and download tools answer once GitHub could not be
    reached: how to write the solver instead."""
    tries = github_state(study_dir).get("tries") or []
    last = f"; last: {tries[-1].get('result')}" if tries else ""
    return (f"GitHub could not be reached from this machine ({len(tries) or GITHUB_TRIES} tries{last}), so this "
            "study cannot search for or download a solver. Write it instead, from memory and your knowledge of "
            "CFD and OpenFOAM: its source (Make/files, Make/options, the .C and .H files, an Allwmake) and at "
            "least one small test case under tutorials/, in a folder inside the study (write_text_file), then "
            "call shelf_write(name, folder). It is then added, built and tested like a downloaded solver "
            "(shelf_add, shelf_install), and the paper says the AI system wrote it.")


def _require_github(study_dir: Optional[Path]) -> None:
    if not reach_github(study_dir):
        raise Refused(offline_message(study_dir))


def search(query: str, study_dir: Optional[Path] = None, limit: int = 10) -> Dict[str, Any]:
    """Public github.com repositories whose name, description, topics or
    README hold every word of ``query``, best match first: candidates for
    shelf_fetch. GitHub's public search, read-only and without a login; only
    the query is sent."""
    _require_on()
    words = " ".join(str(query or "").split())
    if not words or len(words) > 120 or not re.fullmatch(r"[A-Za-z0-9 _.+-]+", words):
        raise Refused("give a few words (letters, digits, spaces, _ . + -; at most 120 characters)")
    _require_github(study_dir)
    item = {"query": words, "at_ns": time.time_ns()}
    _reserve(study_dir, "searches", MAX_SEARCHES, item)
    limit = max(1, min(int(limit), 20))
    url = SEARCH_URL + "?" + urllib.parse.urlencode({"q": f"{words} in:name,description,topics,readme",
                                                     "per_page": limit})
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                   "User-Agent": "cfd-scientist-shelf"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            doc = json.loads(response.read(4_000_000))
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        # A search that got no answer does not count against the study.
        study_update(study_dir, lambda d: d["searches"].remove(
            next(x for x in d["searches"] if x.get("at_ns") == item["at_ns"])))
        if isinstance(exc, urllib.error.HTTPError) and exc.code in (403, 429):
            raise Refused(f"GitHub's search is rate limited (10 searches a minute without a login); wait "
                          f"{_retry_after(exc.headers)} s before searching again") from None
        if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
            raise Refused(f"GitHub's search failed (HTTP {exc.code})") from None
        if not reach_github(study_dir, again=True):
            raise Refused(offline_message(study_dir)) from None
        raise Refused(f"GitHub's search could not be reached: {exc}") from None
    results = []
    for item in (doc.get("items") if isinstance(doc, dict) else None) or []:
        if not isinstance(item, dict) or not str(item.get("html_url", "")).startswith("https://github.com/"):
            continue
        licence = item.get("license") if isinstance(item.get("license"), dict) else {}
        results.append({
            "repo": str(item["html_url"]),
            "description": " ".join(str(item.get("description") or "").split())[:300],
            "topics": [str(t) for t in item.get("topics") or []][:10],
            "stars": item.get("stargazers_count"),
            "license_reported": licence.get("spdx_id"),
            "default_branch": item.get("default_branch"),
            "last_push": item.get("pushed_at"),
            "archived": bool(item.get("archived")),
            "fork": bool(item.get("fork")),
        })
    return {"ok": True, "query": words, "total": doc.get("total_count") if isinstance(doc, dict) else None,
            "results": results[:limit],
            "how": ("Every word must appear, so short queries find more (two or three words such as "
                    "'porous multiphase'); try several. Pick an OpenFOAM solver for the installed fork and "
                    "version, list its branches and tags with shelf_refs, then shelf_fetch the matching one. "
                    "license_reported is GitHub's guess; shelf_fetch reads the licence files.")}


def refs(repo: str, openfoam_path: str = "", study_dir: Optional[Path] = None) -> Dict[str, Any]:
    """The branches and tags of ``repo`` (git ls-remote, run in the sandbox
    with network), to choose the one made for the installed OpenFOAM."""
    from cfd_langgraph.openfoam_version import get_profile

    _require_on()
    canonical = canonical_repo(repo)
    online = not canonical.startswith("file:")
    if online:
        _require_github(study_dir)
    profile = get_profile(openfoam_path)
    ro = [Path(urllib.parse.urlsplit(canonical).path)] if canonical.startswith("file:") else []
    _root().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".refs-", dir=str(_root())))
    try:
        out = U.run(U.shell(f"git {_git_flags()} ls-remote --heads --tags \"$URL\""), workdir=tmp, timeout=120,
                    rw=[tmp], ro=ro, network=True, env={**_GIT_ENV, "URL": _git_url(canonical)},
                    storage={tmp: 10_000_000})
    finally:
        _remove(tmp)
    if out["rc"] != 0:
        if online and not reach_github(study_dir, again=True):
            raise Refused(offline_message(study_dir))
        raise Refused(f"the repository could not be listed ({out['stopped'] or 'exit ' + str(out['rc'])}): "
                      f"{out['stderr'][-500:].strip()}")
    branches, tags = [], []
    for line in out["stdout"].splitlines():
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        ref = parts[1].strip()
        if ref.startswith("refs/heads/"):
            branches.append(ref[len("refs/heads/"):])
        elif ref.startswith("refs/tags/") and not ref.endswith("^{}"):
            tags.append(ref[len("refs/tags/"):])
    return {"ok": True, "repo": canonical, "installed_openfoam": profile.get("label"),
            "branches": sorted(branches)[:300], "tags": sorted(tags)[:300],
            "how": "Pick the branch or tag made for the installed OpenFOAM (a name such as openfoam-v10 "
                   "or of-10 for OpenFOAM 10; else read the README), then shelf_fetch(name, repo, ref)."}


class _DownloadFailed(Refused):
    """git could not fetch: the network, or a repository or ref that is not there."""


def fetch(name: str, repo: str, ref: str, openfoam_path: str = "",
          study_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Download ``repo`` at ``ref`` into src/<name>/<commit>/, read-only.
    The only step that touches the network."""
    from cfd_langgraph.openfoam_version import get_profile

    _require_on()
    check_name(name)
    canonical = canonical_repo(repo)
    if not isinstance(ref, str) or not REF_RE.match(ref) or ".." in ref:
        raise Refused(f"the ref {ref!r} must be a branch, a tag or a full 40-character commit")
    profile = get_profile(openfoam_path)
    if not profile.get("ok"):
        raise Refused("the OpenFOAM installation could not be read")
    online = not canonical.startswith("file:")
    if online:
        _require_github(study_dir)
    with _lock(_name_key(name), busy=_busy_message(name, profile)):
        with _lock("registry", wait=60):
            _claim_name(name, canonical)
        item = {"name": name, "repo": canonical, "ref": ref, "at_ns": time.time_ns()}
        _reserve(study_dir, "downloads", MAX_DOWNLOADS, item)
        folder = _root() / "src" / name
        folder.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".fetch-", dir=str(folder)))
        try:
            return _fetch_into(name, canonical, ref, profile, tmp)
        except _DownloadFailed:
            if online and not reach_github(study_dir, again=True):
                # Cut off from GitHub: the download does not count against
                # the study, and the agent is told how to go on without it.
                study_update(study_dir, lambda d: d["downloads"].remove(
                    next(x for x in d["downloads"] if x.get("at_ns") == item["at_ns"])))
                raise Refused(offline_message(study_dir)) from None
            raise
        finally:
            _remove(tmp)


def _fetch_into(name: str, canonical: str, ref: str, profile: Dict[str, Any], tmp: Path) -> Dict[str, Any]:
    started = time.monotonic()
    ro = [Path(urllib.parse.urlsplit(canonical).path)] if canonical.startswith("file:") else []
    flags = _git_flags()
    first = (f"set -e; git init -q --template= src; cd src; "
             f"git {flags} fetch -q --depth 1 --no-tags \"$URL\" \"$REF\"; "
             f"git {flags} checkout -q FETCH_HEAD; echo \"@@COMMIT $(git rev-parse HEAD)\"; "
             "if [ -f .gitmodules ] && [ ! -L .gitmodules ]; then "
             "git config -f .gitmodules --get-regexp '^submodule\\..*\\.(path|url)$' | sed 's/^/@@MODULE /'; fi")
    out = U.run(U.shell(first), workdir=tmp, timeout=FETCH_SECONDS, rw=[tmp], ro=ro, network=True,
                env={**_GIT_ENV, "URL": _git_url(canonical), "REF": ref}, storage={tmp: FETCH_BYTES})
    if out["rc"] != 0:
        raise _DownloadFailed(f"the download failed ({out['stopped'] or 'exit ' + str(out['rc'])}): "
                              f"{out['stderr'][-800:].strip()}")
    commit, modules = "", {}
    for line in out["stdout"].splitlines():
        if line.startswith("@@COMMIT "):
            commit = line.split()[1].strip()
        elif line.startswith("@@MODULE "):
            parts = line.split(" ", 2)
            if len(parts) == 3 and parts[1].startswith("submodule."):
                mod, _, field = parts[1][len("submodule."):].rpartition(".")
                modules.setdefault(mod, {})[field] = parts[2].strip()
    if not SHA_RE.match(commit):
        raise Refused("the download did not report its commit")
    if SHA_RE.match(ref) and commit != ref:
        raise Refused(f"asked for commit {ref} but received {commit}")
    src = tmp / "src"
    submodules = _fetch_submodules(canonical, modules, tmp, started, ro)
    problems = U.scan_tree(src)
    if problems:
        raise Refused("the download holds what a source may not: " + "; ".join(problems[:5]))
    dest = snapshot_dir(name, commit)
    if dest.is_dir() and not fetch_record(name, commit):
        # A publication a crash cut short (the folder is renamed in before
        # its record is written); the name lock is held, so nobody else is
        # writing it: publish it again.
        _remove(dest)
    if dest.is_dir():
        if fetch_record(name, commit).get("repo") != canonical:
            raise Refused(f"{name} at {commit} is already stored from another repository")
    else:
        os.rename(src, dest)
        files = U.manifest(dest)
        U.seal(dest)
        _write_json(dest.parent / f"{commit}.fetch.json", {
            "name": name, "repo": canonical, "ref": ref, "commit": commit, "submodules": submodules,
            "licenses": detect_licenses(dest),
            "openfoam": {k: profile.get(k) for k in ("fork", "version", "label", "project_dir")},
            "files": len(files), "manifest_sha256": U.digest(files), "fetched_at": _now()})
    return describe_fetch(name, commit)


def _fetch_submodules(canonical: str, modules: Dict[str, Dict[str, str]], tmp: Path,
                      started: float, ro: List[Path]) -> List[Dict[str, str]]:
    wanted = []
    for mod in modules.values():
        path, url = mod.get("path", ""), mod.get("url", "")
        if not path or not url:
            continue
        if not re.fullmatch(r"[A-Za-z0-9._/+-]{1,200}", path) or ".." in path.split("/") or path.startswith("/"):
            raise Refused(f"the submodule path {path!r} is not allowed")
        if url.startswith(("./", "../")):
            url = urllib.parse.urljoin(canonical + "/", url)
        wanted.append((path, _git_url(canonical_repo(url))))
    if not wanted:
        return []
    if len(wanted) > 20:
        raise Refused(f"the repository has {len(wanted)} submodules; at most 20 are fetched")
    flags = _git_flags()
    script = ("set -e; cd src; printf '%s\\n' \"$MODULES\" | while IFS=$'\\t' read -r path url; do "
              "[ -n \"$path\" ] || continue; "
              "sha=$(git ls-tree HEAD -- \"$path\" | awk '$2==\"commit\"{print $3}'); "
              "if [ -z \"$sha\" ]; then echo \"@@NOSUB $path\"; continue; fi; "
              "rm -rf -- \"$path\"; git init -q --template= \"$path\"; "
              f"git -C \"$path\" {flags} fetch -q --depth 1 --no-tags \"$url\" \"$sha\"; "
              f"git -C \"$path\" {flags} checkout -q FETCH_HEAD; echo \"@@SUB $path $sha\"; done")
    left = max(30.0, FETCH_SECONDS - (time.monotonic() - started))
    out = U.run(U.shell(script), workdir=tmp, timeout=left, rw=[tmp], ro=ro, network=True,
                env={**_GIT_ENV, "MODULES": "\n".join(f"{p}\t{u}" for p, u in wanted)},
                storage={tmp: FETCH_BYTES})
    if out["rc"] != 0:
        raise _DownloadFailed(f"a submodule download failed ({out['stopped'] or 'exit ' + str(out['rc'])}): "
                              f"{out['stderr'][-600:].strip()}")
    urls = dict(wanted)
    got = []
    for line in out["stdout"].splitlines():
        if line.startswith("@@SUB "):
            _, path, sha = line.split(" ", 2)
            got.append({"path": path, "commit": sha.strip(), "url": urls.get(path, "")})
    return got


def describe_fetch(name: str, commit: str) -> Dict[str, Any]:
    """What the agent needs to write the entry: where the source is, its
    commit, license, tutorials, README, and the entry format with an
    example."""
    rec = fetch_record(name, commit)
    src = snapshot_dir(name, commit)
    readme = ""
    for path in sorted(src.iterdir()):
        if path.name.lower().startswith("readme"):
            readme = _read_regular(path, src, 4000)
            break
    of = rec.get("openfoam") or {}
    licenses = rec.get("licenses") or []
    written = bool(rec.get("written"))
    out = {
        "ok": True, "name": name, "repo": rec.get("repo"), "commit": commit, "source": str(src),
        "submodules": rec.get("submodules") or [], "licenses": licenses,
        "license_ok": any(lic in LICENSES for lic in licenses),
        "openfoam": {"fork": of.get("fork"), "version": of.get("version"), "label": of.get("label")},
        "tutorial_cases": _tutorial_cases(src)[:120], "readme_head": readme,
        "entry_format": entry_template(name, rec.get("repo", ""), commit, of, licenses, written),
        "next": ("Read the source (its README, build script and tutorials) under the source folder, then "
                 f"call shelf_add(name={name!r}, solver_yaml=..., checks_py=...) with an entry in this format."),
    }
    if written:
        out["written"] = True
        out["next"] = (f"Call shelf_add(name={name!r}, solver_yaml=..., checks_py=...) with an entry in this "
                       f"format (repo: {WRITTEN_REPO}, license: {WRITTEN_LICENSE}, ref: {commit}), then "
                       "shelf_install. To fix the source after a failed build or check, edit the files in "
                       f"{rec.get('folder')} and call shelf_write again: each version gets its own ref.")
    return out


def entry_template(name: str, repo: str, commit: str, of: Dict[str, Any], licenses: List[str],
                   written: bool = False) -> str:
    lic = licenses[0] if licenses else "GPL-3.0"
    repo_line = f"repo: {repo}" + ("                                      # written by the agent: no "
                                   "published source" if written else "")
    lic_note = ("the licence of OpenFOAM, which it is built against" if written
                else f"one detected in the source: {', '.join(licenses) or 'none'}")
    return f"""\
solver.yaml (exactly these fields; nothing else is accepted):

name: {name}
summary: >-
  One or two sentences: what the solver computes.
domains: [example physics, example regime]     # words a study topic would use
{repo_line}
license: {lic}                                  # {lic_note}
builds:
  - fork: {of.get('fork')}
    versions: ["{of.get('version')}"]
    ref: {commit}
    build: ./Allwmake -j                         # run in the source copy; FOAM_USER_APPBIN and
                                                 # FOAM_USER_LIBBIN point at the build's bin/ and lib/
provides:
  applications: [exampleFoam]                    # every program the build puts in bin/
  libraries: [libexampleModels]                  # every library in lib/ (file libexampleModels.so)
  start: {{}}                                      # optional: program -> a command showing it starts,
                                                 # for a program without -help
usage: >-
  How a case uses it: e.g. set "application exampleFoam;" in system/controlDict and give
  constant/transportProperties the fields its tutorials show.
tutorials: tutorials                             # its tutorials folder, inside the source

checks.py (read as data by the framework; only prepare and measure are ever run):

from pathlib import Path


def measure(case, ctx):
    # The case is read-only here: read numbers the run wrote. Put any
    # post-processing (postProcess, sample) in "run".
    rows = [line.split() for line in (case / "postProcessing" / "probes" / "0" / "p").read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    return {{"pressure_drop": float(rows[-1][1]) - float(rows[-1][2])}}


CHECKS = [
    {{
        "name": "laminar channel pressure drop",
        "tutorial": "tutorials/exampleFoam/channel",              # a case folder inside the source
        "run": "blockMesh > log.blockMesh 2>&1 && exampleFoam > log.exampleFoam 2>&1",
        "measure": measure,
        "expect": [
            {{"quantity": "pressure_drop", "reference": 0.0384, "rel_tol": 0.05,
             "source": "plane Poiseuille flow, dp = 12 mu U L / h^2, with the tutorial's values"}},
        ],
        "source": "analytical solution for fully developed laminar channel flow",
        "timeout": 3600,
    }},
]

Rules:
- CHECKS is assigned once, to a list of 1-{MAX_CHECKS} dict literals. Values are literals, or names of
  functions or string constants defined at the top of the file. Keys: {', '.join(CHECK_FIELDS)}.
- "prepare" (optional) is prepare(case, ctx): it may edit the fresh copy of the tutorial.
  "measure" is measure(case, ctx) -> {{quantity: number}}: it only reads.
  ctx has "src" (the build's copy of the source), "bdir", "profile", "env", and "run"(cmd, cwd, timeout).
- Each "expect" item: quantity, a finite reference, a source, and one tolerance: rel_tol at most
  {TOL_CAP}, or, only for a reference of 0, abs_tol at most {TOL_CAP} x a positive "scale" you give.
- The reference must not come from the solver: an analytical solution, theory, experimental data or a
  published value, and "source" says which.
- measure is also called BEFORE the run: if the numbers already match then, the check does not test
  the solver and is rejected. Measure something only the run produces.
- timeout at most {MAX_RUN_SECONDS} s. Each check runs in a sandbox: no network, no home folder, only
  the case writable.
"""


# --------------------------------------------------------------------------- #
# A source the agent wrote, when GitHub cannot be reached                       #
# --------------------------------------------------------------------------- #

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _open_path_nofollow(path: Path) -> int:
    """A handle on the folder ``path`` (absolute), opened from / one part at
    a time without following a link: a folder on it swapped for a link is
    refused (OSError), not followed."""
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", os.O_PATH | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
    except OSError:
        os.close(fd)
        raise
    return fd


def _copy_written(study: Path, rel: Path, dest: Path) -> None:
    """The plain files and folders of study/rel into ``dest``. Every folder
    and file is opened from its parent without following a link, so one
    swapped for a link while this runs is refused, not followed (the study
    folder too, from /); at most WRITE_FILES files and folders and
    WRITE_BYTES bytes, counted as they are met and read. A file that starts
    with #! may run."""
    try:
        fd = _open_path_nofollow(study)
    except OSError:
        raise Refused(f"the study folder {study} could not be opened without following a link") from None
    try:
        for part in rel.parts:
            try:
                child = os.open(part, _DIR_FLAGS, dir_fd=fd)
            except OSError:
                raise Refused(f"{rel} is not a folder inside the study (links are not followed)") from None
            os.close(fd)
            fd = child
        _copy_dir(fd, dest, Path(), {"files": 0, "bytes": 0})
    finally:
        os.close(fd)


def _too_big() -> Refused:
    return Refused(f"a written solver holds at most {WRITE_FILES} files and folders and "
                   f"{WRITE_BYTES // 1024 ** 2} MB")


def _copy_dir(fd: int, dest: Path, rel: Path, used: Dict[str, int]) -> None:
    if len(rel.parts) > 20:
        raise Refused("the source's folders go more than 20 levels deep")
    (dest / rel).mkdir(parents=True, exist_ok=True)
    with os.scandir(fd) as entries:          # read as it goes, not listed whole first
        names = []
        for entry in entries:
            used["files"] += 1                   # every file and folder counts
            if used["files"] > WRITE_FILES:
                raise _too_big()
            names.append(entry.name)
    for name in names:
        mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode):
            try:
                child = os.open(name, _DIR_FLAGS, dir_fd=fd)
            except OSError:
                raise Refused(f"{rel / name} is not a plain folder (links are not taken)") from None
            try:
                _copy_dir(child, dest, rel / name, used)
            finally:
                os.close(child)
            continue
        if not stat.S_ISREG(mode):
            raise Refused(f"{rel / name} is not a plain file or folder (links are not taken)")
        try:
            handle = os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb")
        except OSError:
            raise Refused(f"{rel / name} is not a plain file (links are not taken)") from None
        with handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise Refused(f"{rel / name} is not a plain file")
            data = handle.read(max(0, WRITE_BYTES - used["bytes"]) + 1)
        used["bytes"] += len(data)
        if used["bytes"] > WRITE_BYTES:
            raise _too_big()
        target = dest / rel / name
        target.write_bytes(data)
        os.chmod(target, 0o755 if data[:2] == b"#!" else 0o644)


def write(name: str, folder: str, openfoam_path: str = "", study_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Store a solver the agent wrote, from memory and its knowledge of CFD
    and OpenFOAM, as a download is stored: read-only, under an id made from
    its files, src/<name>/<id>/. Allowed only once GitHub could not be
    reached (reach_github: GITHUB_TRIES tries); a published solver comes
    first. The same files again return the same id. It is then added,
    built and tested like a download (add, install)."""
    from cfd_langgraph.openfoam_version import get_profile

    _require_on()
    check_name(name)
    if study_dir is None:
        raise Refused("a written solver belongs to a study, and there is none here")
    if reach_github(study_dir):
        raise Refused("GitHub can be reached from here, so a published solver comes first: find one with "
                      "shelf_search and shelf_refs and download it with shelf_fetch. A solver is written here "
                      "only when GitHub cannot be reached.")
    # Where the folder is, by its name: inside the study, not the study
    # itself. _copy_written then opens it part by part without following a
    # link, so what is copied is what is there now. The study's own path is
    # resolved first: a run folder reached through a link (/work on another
    # disk, say) is common. "Inside the study" keeps the copy tidy; it is no
    # wall against the agent, which can save any file it can read into the
    # study anyway, and the source is built and tested in the sandbox.
    study = Path(study_dir).resolve()
    raw = str(folder or "").strip()
    src = Path(os.path.normpath(Path(raw).expanduser() if Path(raw).expanduser().is_absolute()
                                else study / raw)) if raw else study
    rel_path = None
    for base in (study, Path(os.path.normpath(Path(study_dir).absolute()))):
        try:
            rel_path = src.relative_to(base)
            break
        except ValueError:
            continue
    if not raw or rel_path is None or rel_path == Path("."):
        raise Refused(f"the source must be in a folder inside the study ({study}), not the study itself")
    profile = get_profile(openfoam_path)
    if not profile.get("ok"):
        raise Refused("the OpenFOAM installation could not be read")
    rel = str(rel_path)
    with _lock(_name_key(name), busy=_busy_message(name, profile)):
        with _lock("registry", wait=60):
            _claim_name(name, WRITTEN_REPO)
        base = _root() / "src" / name
        base.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".write-", dir=str(base)))
        try:
            _copy_written(study, rel_path, tmp / "src")
            problems = U.scan_tree(tmp / "src")
            if problems:
                raise Refused("the source holds what a source may not: " + "; ".join(problems[:5]))
            files = U.manifest(tmp / "src")
            if not files:
                raise Refused(f"{folder!r} holds no files")
            commit = U.digest(files)[:40]
            dest = snapshot_dir(name, commit)
            if dest.is_dir() and not fetch_record(name, commit):
                _remove(dest)                    # cut short by a crash; the name lock is held
            if not dest.is_dir():
                _reserve(study_dir, "writes", MAX_WRITES, {"name": name, "id": commit, "folder": rel})
                os.rename(tmp / "src", dest)
                U.seal(dest)
                _write_json(base / f"{commit}.fetch.json", {
                    "name": name, "repo": WRITTEN_REPO, "written": True, "ref": "written", "commit": commit,
                    "folder": rel, "submodules": [], "licenses": [WRITTEN_LICENSE],
                    "openfoam": {k: profile.get(k) for k in ("fork", "version", "label", "project_dir")},
                    "files": len(files), "manifest_sha256": U.digest(files), "fetched_at": _now()})
        finally:
            _remove(tmp)
    return describe_fetch(name, commit)


# --------------------------------------------------------------------------- #
# The entry: solver.yaml and checks.py, checked as data                         #
# --------------------------------------------------------------------------- #

def _strings(value: Any, what: str, pattern: Optional[re.Pattern] = None, allow_empty: bool = True) -> List[str]:
    if value is None:
        value = []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise Refused(f"{what} must be a list of names")
    if not allow_empty and not value:
        raise Refused(f"{what} may not be empty")
    if pattern is not None:
        bad = [v for v in value if not pattern.match(v)]
        if bad:
            raise Refused(f"{what}: {bad} are not plain names")
    if len(set(value)) != len(value):
        raise Refused(f"{what} names something twice")
    return value


def check_entry(doc: Any, name: str, source: Path, fetched: Dict[str, Any]) -> Dict[str, Any]:
    """solver.yaml of an agent entry, refused unless every field is as the
    closed format says."""
    if not isinstance(doc, dict):
        raise Refused("solver.yaml must be a mapping of fields")
    extra = sorted(set(doc) - set(ENTRY_FIELDS))
    if extra:
        raise Refused(f"solver.yaml may not hold {extra}; the fields are {list(ENTRY_FIELDS)}")
    missing = [f for f in ENTRY_FIELDS if f not in doc]
    if missing:
        raise Refused(f"solver.yaml lacks {missing}")
    if doc["name"] != name:
        raise Refused(f"solver.yaml names {doc['name']!r}, not {name!r}")
    for field, cap in (("summary", 800), ("usage", 3000)):
        if not isinstance(doc[field], str) or not doc[field].strip() or len(doc[field]) > cap:
            raise Refused(f"{field} must be text of at most {cap} characters")
    domains = _strings(doc["domains"], "domains", allow_empty=False)
    if len(domains) > 20 or any(len(d) > 80 for d in domains):
        raise Refused("domains: at most 20, each at most 80 characters")
    if fetched.get("written"):
        if doc["repo"] != WRITTEN_REPO:
            raise Refused(f"repo must be {WRITTEN_REPO}: this solver was written here, not downloaded")
    elif canonical_repo(doc["repo"]) != fetched.get("repo"):
        raise Refused(f"repo must be the address that was fetched, {fetched.get('repo')}")
    if doc["license"] not in (fetched.get("licenses") or []):
        raise Refused(f"license must be one detected in the source: {fetched.get('licenses') or 'none'}")
    if doc["license"] not in LICENSES:
        raise Refused(f"the license {doc['license']} is not one of {LICENSES}")
    builds = doc["builds"]
    if not isinstance(builds, list) or len(builds) != 1 or not isinstance(builds[0], dict):
        raise Refused("builds must hold exactly one build, for the installed OpenFOAM")
    build = builds[0]
    if sorted(build) != sorted(BUILD_FIELDS):
        raise Refused(f"the build must have exactly the fields {list(BUILD_FIELDS)}")
    of = fetched.get("openfoam") or {}
    versions = build["versions"] if isinstance(build["versions"], list) else []
    if build["fork"] != of.get("fork") or str(of.get("version")) not in [str(v) for v in versions]:
        raise Refused(f"the build must be for the installed OpenFOAM: fork {of.get('fork')}, "
                      f"versions [\"{of.get('version')}\"]")
    if build["ref"] != fetched.get("commit"):
        raise Refused(f"ref must be the fetched commit, {fetched.get('commit')}")
    if not isinstance(build["build"], str) or not build["build"].strip() or len(build["build"]) > 2000:
        raise Refused("build must be the command that builds the solver")
    provides = doc["provides"]
    if not isinstance(provides, dict) or set(provides) - set(PROVIDES_FIELDS):
        raise Refused(f"provides may hold only {list(PROVIDES_FIELDS)}")
    apps = _strings(provides.get("applications"), "provides.applications", PROGRAM_RE)
    libs = _strings(provides.get("libraries"), "provides.libraries", PROGRAM_RE)
    if not apps and not libs:
        raise Refused("provides must name at least one program or library")
    if any(lib.endswith(".so") for lib in libs):
        raise Refused("name libraries without .so (libexampleModels, for libexampleModels.so)")
    start = provides.get("start") or {}
    if not isinstance(start, dict) or not all(k in apps and isinstance(v, str) and v.strip()
                                              for k, v in start.items()):
        raise Refused("provides.start maps a program in applications to a command")
    tutorials = _rel_inside(doc["tutorials"], source, "tutorials")
    if not tutorials.is_dir():
        raise Refused(f"tutorials: {doc['tutorials']!r} is not a folder of the source")
    return doc


def _literal(node: ast.AST, functions: set, constants: Dict[str, str], where: str) -> Any:
    """A value of CHECKS as data. Function names come back as ("function",
    name); string constants as their text."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool, type(None))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) \
            and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) \
            and not isinstance(node.operand.value, bool):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(n, functions, constants, where) for n in node.elts]
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                raise Refused(f"{where}: keys must be plain strings")
            if k.value in out:
                raise Refused(f"{where}: {k.value!r} is given twice")
            out[k.value] = _literal(v, functions, constants, f"{where}.{k.value}")
        return out
    if isinstance(node, ast.Name):
        if node.id in functions:
            return ("function", node.id)
        if node.id in constants:
            return constants[node.id]
        raise Refused(f"{where}: {node.id} is not a function or string constant defined at the top of the file")
    raise Refused(f"{where}: only literals, top-level functions and string constants are allowed "
                  f"(found {type(node).__name__})")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_checks(text: str, source: Path) -> List[Dict[str, Any]]:
    """checks.py of an agent entry, read from its syntax tree (never run):
    the checks with their expectations, refused unless each is as the format
    says."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise Refused(f"checks.py does not parse: {exc}") from None
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    constants: Dict[str, str] = {}
    assigned: Dict[str, int] = {}
    for n in tree.body:
        targets = (n.targets if isinstance(n, ast.Assign)
                   else [n.target] if isinstance(n, (ast.AnnAssign, ast.AugAssign)) else [])
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Name):
                    assigned[sub.id] = assigned.get(sub.id, 0) + 1
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            constants[n.targets[0].id] = n.value.value
    constants = {k: v for k, v in constants.items() if assigned.get(k) == 1 and k not in functions}
    checks_nodes = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CHECKS"]
    if len(checks_nodes) != 1 or assigned.get("CHECKS") != 1:
        raise Refused("checks.py must assign CHECKS exactly once, at the top of the file")
    the_assignment = checks_nodes[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "CHECKS" and node is not the_assignment.targets[0]:
            raise Refused("checks.py may not use or change CHECKS after assigning it")
        if isinstance(node, (ast.Global, ast.Nonlocal)) and "CHECKS" in node.names:
            raise Refused("checks.py may not change CHECKS")
        if isinstance(node, ast.Constant) and node.value == "CHECKS":
            raise Refused("checks.py may not reach CHECKS by name")
    value = the_assignment.value
    if not isinstance(value, ast.List) or not value.elts or not all(isinstance(e, ast.Dict) for e in value.elts):
        raise Refused("CHECKS must be a list of dict literals")
    if len(value.elts) > MAX_CHECKS:
        raise Refused(f"at most {MAX_CHECKS} checks")
    checks = [_check_one(_literal(node, functions, constants, f"CHECKS[{i}]"), i, source)
              for i, node in enumerate(value.elts)]
    names = [c["name"] for c in checks]
    if len(set(names)) != len(names):
        raise Refused("two checks have the same name")
    return checks


def _check_one(raw: Dict[str, Any], i: int, source: Path) -> Dict[str, Any]:
    where = f"CHECKS[{i}]"
    extra = sorted(set(raw) - set(CHECK_FIELDS))
    if extra:
        raise Refused(f"{where} may not hold {extra} (allowed: {list(CHECK_FIELDS)})")
    for field in ("name", "tutorial", "run", "measure", "expect", "source"):
        if field not in raw:
            raise Refused(f"{where} lacks {field!r}")
    name = raw["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9 _.,()+/-]{1,80}", name):
        raise Refused(f"{where}: the name must be short plain text")
    tutorial = _rel_inside(raw["tutorial"], source, f"{where}.tutorial")
    if not (tutorial / "system" / "controlDict").is_file():
        raise Refused(f"{where}: {raw['tutorial']!r} is not a case folder of the source (no system/controlDict)")
    run = raw["run"]
    if not isinstance(run, str) or not run.strip() or len(run) > 4000:
        raise Refused(f"{where}: run must be the command that runs the case")
    hooks = {}
    for field in ("measure", "prepare"):
        if raw.get(field) is not None:
            if not (isinstance(raw[field], tuple) and raw[field][0] == "function"):
                raise Refused(f"{where}: {field} must name a function defined in checks.py")
            hooks[field] = raw[field][1]
    if "measure" not in hooks:
        raise Refused(f"{where}: measure must name a function")
    src_text = raw["source"]
    if not isinstance(src_text, str) or not src_text.strip():
        raise Refused(f"{where}: source must say where the references come from")
    timeout = raw.get("timeout", 3600)
    if not _number(timeout) or not 0 < timeout <= MAX_RUN_SECONDS:
        raise Refused(f"{where}: timeout must be between 0 and {MAX_RUN_SECONDS} s")
    expect = raw["expect"]
    if not isinstance(expect, list) or not expect:
        raise Refused(f"{where}: expect must list at least one quantity with its reference")
    parsed = [_expect_one(e, f"{where}.expect[{j}]") for j, e in enumerate(expect)]
    quantities = [e["quantity"] for e in parsed]
    if len(set(quantities)) != len(quantities):
        raise Refused(f"{where}: a quantity is expected twice")
    return {"name": name, "tutorial": raw["tutorial"], "run": run, "measure": hooks["measure"],
            "prepare": hooks.get("prepare", ""), "expect": parsed, "source": src_text,
            "timeout": float(timeout)}


def _expect_one(e: Any, where: str) -> Dict[str, Any]:
    if not isinstance(e, dict):
        raise Refused(f"{where} must be a dict")
    extra = sorted(set(e) - set(EXPECT_FIELDS))
    if extra:
        raise Refused(f"{where} may not hold {extra}")
    if not isinstance(e.get("quantity"), str) or not QUANTITY_RE.match(e["quantity"]):
        raise Refused(f"{where}: quantity must be a plain name")
    if not _number(e.get("reference")):
        raise Refused(f"{where}: reference must be a finite number")
    if not isinstance(e.get("source"), str) or not e["source"].strip():
        raise Refused(f"{where}: source must say where the reference comes from")
    tolerances = [k for k in ("rel_tol", "abs_tol") if k in e]
    if len(tolerances) != 1:
        raise Refused(f"{where}: give exactly one of rel_tol and abs_tol")
    out = {"quantity": e["quantity"], "reference": float(e["reference"]), "source": e["source"]}
    if "rel_tol" in e:
        if not _number(e["rel_tol"]) or not 0 < e["rel_tol"] <= TOL_CAP:
            raise Refused(f"{where}: rel_tol must be above 0 and at most {TOL_CAP}")
        if e["reference"] == 0:
            raise Refused(f"{where}: a reference of 0 needs abs_tol with a scale, not rel_tol")
        if "scale" in e:
            raise Refused(f"{where}: scale goes only with abs_tol")
        out["rel_tol"] = float(e["rel_tol"])
    else:
        if e["reference"] != 0:
            raise Refused(f"{where}: abs_tol is only for a reference of 0; use rel_tol")
        if not _number(e.get("scale")) or e["scale"] <= 0:
            raise Refused(f"{where}: abs_tol needs a positive scale (the size the quantity takes elsewhere)")
        if not _number(e["abs_tol"]) or not 0 < e["abs_tol"] <= TOL_CAP * e["scale"]:
            raise Refused(f"{where}: abs_tol must be above 0 and at most {TOL_CAP} x scale")
        out.update(abs_tol=float(e["abs_tol"]), scale=float(e["scale"]))
    return out


def judge(values: Any, expect: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each expectation against the measured values. A value, reference or
    tolerance that is not a finite number never passes."""
    values = values if isinstance(values, dict) else {}
    out = []
    for e in expect:
        v = values.get(e.get("quantity"))
        entry = {**e, "value": v}
        try:
            ref = float(e["reference"])
            tol = float(e["abs_tol"] if "abs_tol" in e else e["rel_tol"])
        except (KeyError, TypeError, ValueError):
            entry.update(passed=False, why="the expectation has no reference or tolerance")
            out.append(entry)
            continue
        if not (math.isfinite(ref) and math.isfinite(tol)) or tol < 0:
            entry.update(passed=False, why="reference or tolerance is not a finite number")
        elif not _number(v):
            entry.update(passed=False, why="not measured")
        elif "abs_tol" in e:
            err = abs(v - ref)
            entry.update(error=err, passed=err <= tol)
        else:
            rel = abs(v - ref) / abs(ref) if ref else float("inf")
            entry.update(error=rel, passed=rel <= tol)
        out.append(entry)
    return out


# --------------------------------------------------------------------------- #
# Revisions                                                                     #
# --------------------------------------------------------------------------- #

def _revisions(name: str) -> List[int]:
    folder = registry_dir(name)
    if not folder.is_dir():
        return []
    return sorted(int(p.name[4:]) for p in folder.iterdir() if re.fullmatch(r"rev-\d+", p.name) and p.is_dir())


def load_revision(name: str, revision: int) -> Dict[str, Any]:
    """The revision's spec, refused if any of its files changed since it was
    added."""
    import yaml

    folder = registry_dir(name) / f"rev-{int(revision)}"
    entry = _read_json(folder / "entry.json")
    if not entry or not isinstance(entry.get("files"), dict):
        raise Refused(f"{name} has no revision {revision}")
    expected = set(entry["files"]) | {"entry.json"}
    try:
        present = set(os.listdir(folder))
    except OSError:
        present = set()
    if (present != expected or "solver.yaml" not in expected
            or not expected <= {"entry.json", "solver.yaml", "checks.py", "build.sh"}):
        raise Refused(f"{name} revision {revision}: its folder no longer holds exactly the files it was "
                      f"added with ({', '.join(sorted(present ^ expected)) or 'unexpected names'})")
    for fname, digest in entry["files"].items():
        path = folder / fname
        if path.is_symlink() or not path.is_file() or _sha(path.read_bytes()) != digest:
            raise Refused(f"{name} revision {revision}: {fname} changed after it was added")
    spec = yaml.safe_load((folder / "solver.yaml").read_text()) or {}
    return {**spec, "_dir": str(folder), "_origin": "agent", "_revision": int(revision), "_entry": entry,
            "_label": LABEL}


def _all_revision_specs(name: str) -> List[Dict[str, Any]]:
    out = []
    for n in _revisions(name):
        try:
            out.append(load_revision(name, n))
        except Exception:  # noqa: BLE001
            continue
    return out


def registry_entries() -> Dict[str, Dict[str, Any]]:
    """Every agent entry, by name, as its newest intact revision describes
    it. Which build a study may use is eligibility()'s answer, not this."""
    out = {}
    for name in agent_names():
        specs = _all_revision_specs(name)
        if specs:
            out[name] = {**specs[-1], "_revisions": [s["_revision"] for s in specs]}
    return out


def add(name: str, solver_yaml: str, checks_py: str, build_sh: str = "",
        study_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Store a checked entry as a new, read-only revision; the same files as
    an existing revision return that revision."""
    import yaml

    _require_on()
    check_name(name)
    if not all(isinstance(t, str) for t in (solver_yaml, checks_py, build_sh)):
        raise Refused("solver_yaml, checks_py and build_sh must be text")
    if max(len(solver_yaml), len(checks_py), len(build_sh)) > 200_000:
        raise Refused("each file must be under 200 kB")
    try:
        doc = yaml.safe_load(solver_yaml)
    except yaml.YAMLError as exc:
        raise Refused(f"solver.yaml does not parse: {exc}") from None
    if not isinstance(doc, dict):
        raise Refused("solver.yaml must be a mapping of fields")
    builds = doc.get("builds")
    commit = str(builds[0].get("ref", "")) if isinstance(builds, list) and builds and isinstance(builds[0], dict) else ""
    with _lock("registry", wait=60):
        repo = WRITTEN_REPO if doc.get("repo") == WRITTEN_REPO else canonical_repo(doc.get("repo"))
        _claim_name(name, repo)
        fetched = fetch_record(name, commit)
        if not fetched:
            raise Refused(f"no download of {name} at {commit or '(no ref)'}: call shelf_fetch (or, when GitHub "
                          "cannot be reached, shelf_write) first and use the commit it returns as the build's ref")
        source = snapshot_dir(name, commit)
        check_entry(doc, name, source, fetched)
        checks = parse_checks(checks_py, source)
        provides = doc["provides"]
        clashes = name_clashes(name, provides.get("applications") or [], provides.get("libraries") or [],
                               (fetched.get("openfoam") or {}).get("project_dir", ""))
        if clashes:
            raise Refused("names already taken: " + "; ".join(clashes[:6]))
        files = {"solver.yaml": solver_yaml, "checks.py": checks_py}
        if build_sh:
            files["build.sh"] = build_sh
        hashes = {k: _sha(v.encode()) for k, v in files.items()}
        summary = {"ok": True, "name": name, "checks": [c["name"] for c in checks]}
        for n in _revisions(name):
            if (_read_json(registry_dir(name) / f"rev-{n}" / "entry.json").get("files") or {}) == hashes:
                return {**summary, "revision": n, "reused": True,
                        "next": f"shelf_install(name={name!r}, revision={n})"}
        n = (max(_revisions(name)) + 1) if _revisions(name) else 1
        _reserve(study_dir, "revisions", MAX_WRITTEN_REVISIONS if fetched.get("written") else MAX_REVISIONS,
                 {"name": name, "revision": n, "files": hashes})
        folder = registry_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".rev-", dir=str(folder)))
        for fname, text in files.items():
            (tmp / fname).write_text(text)
        _write_json(tmp / "entry.json", {
            "origin": "agent", "name": name, "revision": n, "added_at": _now(), "repo": repo,
            "commit": commit, "submodules": fetched.get("submodules") or [], "license": doc["license"],
            "openfoam": fetched.get("openfoam") or {}, "files": hashes,
            "study": str(study_dir) if study_dir else ""})
        os.rename(tmp, folder / f"rev-{n}")
        U.seal(folder / f"rev-{n}")
    return {**summary, "revision": n, "reused": False, "next": f"shelf_install(name={name!r}, revision={n})"}


# --------------------------------------------------------------------------- #
# Build and test                                                                #
# --------------------------------------------------------------------------- #

def _allowed_lib_file(fname: str, libs: List[str]) -> bool:
    return any(fname == f"{lib}.so" or re.fullmatch(re.escape(lib) + r"\.so(\.\d+)+", fname) for lib in libs)


def _declared_outputs(att: Path, apps: List[str], libs: List[str]) -> List[str]:
    """Anything in bin/ or lib/ the entry did not declare."""
    problems = []
    for sub, ok in (("bin", lambda f: f in apps), ("lib", lambda f: _allowed_lib_file(f, libs))):
        folder = att / sub
        for entry in sorted(os.listdir(folder)) if folder.is_dir() else []:
            if (folder / entry).is_dir() and not (folder / entry).is_symlink():
                problems.append(f"{sub}/{entry}: folders are not allowed in {sub}/")
            elif not ok(entry):
                problems.append(f"{sub}/{entry} was built but the entry does not declare it")
    return problems


def _env_line(att: Path) -> str:
    return (f"export PATH={q(str(att / 'bin'))}:\"$PATH\" "
            f"LD_LIBRARY_PATH={q(str(att / 'lib'))}:\"${{LD_LIBRARY_PATH:-}}\"; ")


def _shared_object(path: Path) -> bool:
    """An ELF file of type ET_DYN: a text file named libX.so is not one."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    with os.fdopen(fd, "rb") as handle:
        head = handle.read(18)
    if len(head) < 18 or head[:4] != b"\x7fELF":
        return False
    return int.from_bytes(head[16:18], "little" if head[5] == 1 else "big") == 3


def _verify(spec: Dict[str, Any], att: Path, openfoam: str) -> List[str]:
    """Every declared program and library exists, finds its libraries, every
    program starts and every library loads -- checked in the sandbox, all
    within one VERIFY_SECONDS deadline."""
    deadline = time.monotonic() + VERIFY_SECONDS
    provides = spec.get("provides") or {}
    start = provides.get("start") or {}
    problems = []
    targets = [("program", a, att / "bin" / a, start.get(a) or f"{q(a)} -help")
               for a in provides.get("applications") or []]
    targets += [("library", lib, att / "lib" / f"{lib}.so", "") for lib in provides.get("libraries") or []]
    for kind, label, path, command in targets:
        left = int(deadline - time.monotonic())
        if left < 1:
            problems.append(f"the look at the built files ran out of its {VERIFY_SECONDS} s before {kind} {label}")
            return problems
        if path.is_symlink() or not path.is_file():
            problems.append(f"{kind} {label} was not built")
            continue
        if kind == "library" and not _shared_object(path):
            problems.append(f"library {label} is not a shared library (an ELF shared object)")
            continue
        script = (_env_line(att) + f"ldd {q(str(path))} > /tmp/ldd 2>&1; ldd_rc=$?; "
                  "grep 'not found' /tmp/ldd | sed 's/^/@@MISSING /'; "
                  + (f"cd /tmp && {command} > /dev/null 2>/tmp/err; rc=$?; tail -c 400 /tmp/err; echo \"@@RC $rc\""
                     if command else "tail -c 400 /tmp/ldd; echo \"@@RC $ldd_rc\""))
        out = U.run(U.shell(script, openfoam), workdir=Path("/tmp"), timeout=left,
                    ro=[att, *U.openfoam_ro(openfoam)])
        lines = out["stdout"].splitlines()
        missing = [line[10:].strip() for line in lines if line.startswith("@@MISSING ")]
        rc_line = [line for line in lines if line.startswith("@@RC ")]
        if missing:
            problems.append(f"{kind} {label} cannot load {missing}")
        if not rc_line or rc_line[-1] != "@@RC 0":
            problems.append(f"{kind} {label} did not start ({rc_line[-1] if rc_line else out['stopped'] or 'no result'}): "
                            f"{out['stdout'][-300:].strip()}")
    libraries = [(label, path) for kind, label, path, _ in targets
                 if kind == "library" and not any(p.startswith(f"library {label} ") for p in problems)]
    if libraries:
        left = int(deadline - time.monotonic())
        problems += (_load_libraries(libraries, att, openfoam, left) if left >= 1 else
                     [f"the look at the built files ran out of its {VERIFY_SECONDS} s before loading the libraries"])
    return problems


# Loads each library as OpenFOAM loads a libs entry (lazy, global), after
# OpenFOAM's core libraries, retrying in passes so that one library may need
# another of the entry's. Static constructors run, so a missing symbol they
# use stops the process; either way the library is reported as not loading.
_LOAD_TEST = r'''
import ctypes, os, sys
mode = os.RTLD_LAZY | os.RTLD_GLOBAL
for core in ("libOpenFOAM.so", "libfiniteVolume.so", "libmeshTools.so"):
    path = os.path.join(os.environ.get("FOAM_LIBBIN", ""), core)
    if os.path.isfile(path):
        ctypes.CDLL(path, mode=mode)
left, errors = list(sys.argv[1:]), {}
while left:
    still = []
    for path in left:
        try:
            ctypes.CDLL(path, mode=mode)
            print("@@LOADED " + path, flush=True)
        except OSError as exc:
            errors[path] = " ".join(str(exc).split())[-300:]
            still.append(path)
    if len(still) == len(left):
        break
    left = still
for path in left:
    print("@@NOLOAD " + path + " " + errors[path], flush=True)
'''


def _load_libraries(libraries: List[Tuple[str, Path]], att: Path, openfoam: str, timeout: int) -> List[str]:
    """Each declared library really loads: checked in the sandbox with the
    system's python3 (refused, not skipped, without one)."""
    script = (_env_line(att) + "command -v python3 > /dev/null || { echo @@NOPYTHON; exit 0; }; "
              "cd /tmp && python3 -I -c \"$LOAD_TEST\" " + " ".join(q(str(p)) for _, p in libraries)
              + " 2> /tmp/err; echo \"@@RC $?\"; tail -c 400 /tmp/err")
    out = U.run(U.shell(script, openfoam), workdir=Path("/tmp"), timeout=timeout,
                ro=[att, *U.openfoam_ro(openfoam)], env={"LOAD_TEST": _LOAD_TEST})
    text = out["stdout"]
    if "@@NOPYTHON" in text:
        return ["the libraries could not be test-loaded: the sandbox has no python3"]
    loaded = {line[9:].strip() for line in text.splitlines() if line.startswith("@@LOADED ")}
    why = {}
    for line in text.splitlines():
        if line.startswith("@@NOLOAD "):
            path, _, error = line[9:].partition(" ")
            why[path] = error
    stopped = text.rsplit("@@RC ", 1)[-1].strip() if "@@RC " in text else (out["stopped"] or "no result")
    problems = []
    for label, path in libraries:
        if str(path) not in loaded:
            problems.append(f"library {label} does not load: "
                            + (why.get(str(path)) or f"the loading process stopped ({stopped[:400]})"))
    return problems


def _walk_files(base: Path, limit: int, report: Optional[Dict[str, bool]] = None) -> Iterator[Path]:
    """Every file, link and other non-folder under base (base itself if it
    is not a folder), links not followed. Entries are looked at one at a
    time and at most limit of them, folders included; report["complete"]
    turns False when the limit is hit or a folder cannot be read."""
    if not base.is_dir():
        yield base
        return
    seen, stack = 0, [base]
    while stack:
        folder = stack.pop()
        try:
            listing = os.scandir(folder)
        except OSError:
            if report is not None:
                report["complete"] = False
            continue
        with listing:
            for entry in listing:
                seen += 1
                if seen > limit:
                    if report is not None:
                        report["complete"] = False
                    return
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    is_dir = False
                if is_dir:
                    stack.append(Path(entry.path))
                else:
                    yield Path(entry.path)


def _copy_tutorial(src: Path, rel: str, dest_root: Path) -> Path:
    """The tutorial and whatever it reaches by relative paths inside the
    source (a shared mesh, data or script), copied keeping their layout.
    Paths outside the source are not copied; a run that needs them fails."""
    pattern = re.compile(r"(?<![\w/.])((?:\.\./)+[\w.+-]+(?:/[\w.+-]+)*)")
    real_src = os.path.realpath(src)

    def canonical(path: Path) -> Optional[str]:
        # Copied by where it really is in the source, links followed: a
        # path such as hop/../../x (hop a link) names a place in the source
        # that the same text would not name in the copy.
        real = os.path.realpath(path)
        if real != real_src and not real.startswith(real_src + os.sep):
            return None
        return os.path.relpath(real, real_src)

    first = canonical(src / rel)
    if first is None or first == ".":
        raise OSError(f"the tutorial {rel!r} is not a folder inside the source")
    needed, queue = {first}, [first]
    while queue and len(needed) < 20:
        here = queue.pop()
        base = src / here
        for f in _walk_files(base, 2000):
            text = _read_regular(f, src, 1_000_000)
            for match in pattern.findall(text):
                target = f.parent / match
                if not (target.exists() or target.is_symlink()):
                    continue
                trel = canonical(target)
                if trel is None or trel == "." or any(trel == n or trel.startswith(n + "/") for n in needed):
                    continue
                needed.add(trel)
                queue.append(trel)
    real_dest = os.path.realpath(dest_root)
    for item in sorted(needed, key=len):
        if any(item != n and item.startswith(n + "/") for n in needed):
            continue
        source, dest = src / item, dest_root / item
        dest.parent.mkdir(parents=True, exist_ok=True)
        placed = os.path.realpath(dest.parent)
        if placed != real_dest and not placed.startswith(real_dest + os.sep):
            raise OSError(f"{item} would be copied outside the check's folder")
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(source, dest, symlinks=True)
        else:
            shutil.copy2(source, dest, follow_symlinks=False)
    U.unseal(dest_root)
    return dest_root / first


def _worker(phase: str, func: str, case: Path, case_root: Path, rev: Path, att: Path,
            profile: Dict[str, Any], openfoam: str, writable: bool, log_dir: Path) -> Dict[str, Any]:
    """One hook of checks.py in a fresh sandboxed process. Returns {"ok",
    "values" or "error"}; the result is the last marked line the worker
    prints, at most JSON_CAP bytes, and only finite numbers are kept."""
    ctx = json.dumps({"src": str(att / "src"), "bdir": str(att), "profile": {
        k: v for k, v in profile.items() if isinstance(v, (str, int, float, bool))}})
    script = (_env_line(att) + f"exec {q(sys.executable)} -I {q(str(WORKER))} \"$PHASE\" "
              f"{q(str(rev / 'checks.py'))} \"$FUNC\" {q(str(case))} \"$CTX\"")
    ro = [att, rev, WORKER, *U.python_ro(), *U.openfoam_ro(openfoam)] + ([] if writable else [case_root])
    out = U.run(U.shell(script, openfoam), workdir=case, timeout=HOOK_SECONDS,
                rw=[case_root] if writable else [], ro=ro, env={"PHASE": phase, "FUNC": func, "CTX": ctx},
                log_dir=log_dir, storage={case_root: VALIDATION_BYTES} if writable else None)
    marked = [line for line in out["stdout"].splitlines() if line.startswith(MARK)]
    if out["rc"] != 0 or not marked:
        return {"ok": False, "error": out["stopped"] or f"exit {out['rc']}: {out['stderr'][-600:].strip()}"}
    payload = marked[-1][len(MARK):]
    if len(payload) > JSON_CAP:
        return {"ok": False, "error": "the result was larger than allowed"}
    try:
        doc = json.loads(payload)
    except ValueError:
        return {"ok": False, "error": "the result was not JSON"}
    values = doc.get("values") if isinstance(doc, dict) else None
    clean = ({k: float(v) for k, v in values.items() if isinstance(k, str) and _number(v)}
             if isinstance(values, dict) else {})
    return {"ok": True, "values": dict(list(clean.items())[:100])}


def _run_check(check: Dict[str, Any], rev: Path, att: Path, vroot: Path, logs_root: Path,
               profile: Dict[str, Any], openfoam: str) -> Dict[str, Any]:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", check["name"]).strip("_")[:60] or "check"
    case_root, logs = vroot / slug, logs_root / slug
    _remove(case_root)
    _remove(logs)
    case_root.mkdir(parents=True)
    logs.mkdir(parents=True)
    entry: Dict[str, Any] = {"name": check["name"], "reference_source": check["source"], "passed": False,
                             "tutorial": check["tutorial"]}
    try:
        case = _copy_tutorial(att / "src", check["tutorial"], case_root)
    except (OSError, shutil.Error) as exc:
        return {**entry, "ran": False, "error": f"the tutorial could not be copied: {exc}"}
    entry["case"] = str(case)
    if check.get("prepare"):
        prep = _worker("prepare", check["prepare"], case, case_root, rev, att, profile, openfoam, True,
                       logs / "prepare")
        if not prep["ok"]:
            return {**entry, "ran": False, "error": f"prepare failed: {prep['error']}"}
    before = _worker("measure", check["measure"], case, case_root, rev, att, profile, openfoam, False,
                     logs / "measure_before")
    run = U.run(U.shell(_env_line(att) + "eval \"$RUN\"", openfoam), workdir=case, timeout=check["timeout"],
                rw=[case_root], ro=[att, *U.openfoam_ro(openfoam)], env={"RUN": check["run"]},
                log_dir=logs / "run", storage={case_root: VALIDATION_BYTES})
    entry["run"] = {"rc": run["rc"], "seconds": run["seconds"], "stopped": run["stopped"],
                    "stderr_tail": run["stderr"][-1500:]}
    entry["ran"] = run["rc"] == 0
    if not entry["ran"]:
        entry["run"]["case_logs"] = _case_logs(case, case_root)
    after = (_worker("measure", check["measure"], case, case_root, rev, att, profile, openfoam, False,
                     logs / "measure") if entry["ran"] else {"ok": False, "error": "the run failed"})
    entry["values"] = after.get("values", {})
    if not after["ok"]:
        entry["error"] = f"measure failed: {after['error']}"
    entry["expect"] = judge(entry["values"], check["expect"])
    entry["before"] = before.get("values", {}) if before["ok"] else {"error": before["error"]}
    before_passes = before["ok"] and all(e["passed"] for e in judge(before.get("values", {}), check["expect"]))
    if before_passes:
        entry["evidence"] = ("rejected: the numbers already matched before the solver ran, so the check does "
                             "not test the solver; measure a quantity only the run produces")
    entry["passed"] = bool(entry["ran"] and after["ok"] and entry["expect"]
                           and all(e["passed"] for e in entry["expect"]) and not before_passes)
    return entry


def _case_logs(case: Path, root: Path, files: int = 4, lines: int = 25) -> Dict[str, str]:
    """The last lines of the newest log* files a failed check run left in its
    case: a run sends each program's output to its own log, so its stderr is
    often empty (porousMultiphaseFoam: the tutorial's sampleDict failing on
    OpenFOAM 10 showed only in log.sample). Read after the sandbox has ended;
    only regular, unlinked files directly in a case folder inside ``root``."""
    try:
        st = os.lstat(case)
    except OSError:
        return {}
    if not stat.S_ISDIR(st.st_mode) or not _inside(case, root):
        return {}
    found = []
    for path in case.iterdir():
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if path.name.startswith("log") and stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
            found.append((st.st_mtime_ns, path))
    out: Dict[str, str] = {}
    for _, path in sorted(found, reverse=True)[:files]:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            continue
        with os.fdopen(fd, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            handle.seek(max(0, size - 65536))
            text = handle.read().decode("utf-8", errors="replace")
        out[path.name] = "\n".join(line[:300] for line in text.splitlines()[-lines:])
    return out


_ERROR_LINE = re.compile(r"\berror\b|Error \d+|undefined reference|cannot find -l|No such file or directory|"
                         r"not declared in this scope|has no member named|\bfatal\b", re.IGNORECASE)


def _build_errors(log_dir: Path, limit: int = 40) -> List[str]:
    """The lines of a failed build's full logs that name an error, each after
    the line before it: a build's last lines are often only warnings from the
    jobs still running (porousMultiphaseFoam: the darcyFoam error came 30
    warning lines before the end)."""
    found: List[str] = []
    for stream in ("stderr.txt", "stdout.txt"):
        path = log_dir / stream
        if not path.is_file():
            continue
        before = ""
        with path.open(errors="replace") as handle:
            for line in handle:
                line = line.rstrip()[:300]
                if _ERROR_LINE.search(line):
                    for kept in (before, line):
                        if kept and kept not in found:
                            found.append(kept)
                    if len(found) >= limit:
                        return found
                before = line
    return found


def install(name: str, revision: Optional[int], openfoam_path: str = "", jobs: int = 8,
            timeout: int = BUILD_SECONDS, study_dir: Optional[Path] = None,
            say: Callable[[str], None] = print) -> Dict[str, Any]:
    """Build revision ``revision`` (the newest when None) of an agent entry
    in a fresh attempt folder, seal it, test it, and make it current only if
    every check passes. One process holds the solver's lock throughout."""
    from cfd_langgraph.openfoam_version import get_profile

    _require_on()
    check_name(name)
    profile = get_profile(openfoam_path)
    if not profile.get("ok"):
        raise Refused("the OpenFOAM installation could not be read")
    revs = _revisions(name)
    if not revs:
        raise Refused(f"{name} has no entry; call shelf_add first")
    revision = int(revision) if revision is not None else revs[-1]
    with _lock(_name_key(name), busy=_busy_message(name, profile)):
        return _install_locked(name, revision, profile, jobs, timeout, study_dir, say)


def _install_locked(name: str, revision: int, profile: Dict[str, Any], jobs: int, timeout: int,
                    study_dir: Optional[Path], say: Callable[[str], None]) -> Dict[str, Any]:
    spec = load_revision(name, revision)
    rev = Path(spec["_dir"])
    entry = spec["_entry"]
    commit = entry["commit"]
    source = snapshot_dir(name, commit)
    if not source.is_dir() or not fetch_record(name, commit):
        raise Refused(f"the source of {name} at {commit} is missing; fetch it again")
    of = profile["project_dir"]
    written_for = entry.get("openfoam") or {}
    if written_for.get("fork") != profile.get("fork") or str(written_for.get("version")) != str(profile.get("version")):
        raise Refused(f"revision {revision} was written for {written_for.get('label')}, not {profile.get('label')}")
    vdir = version_dir(name, profile)
    records = vdir / "records"
    records.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        try:
            (vdir / f"att-{n}").mkdir()
            break
        except FileExistsError:
            n += 1
    att = vdir / f"att-{n}"
    progress = _progress(name, profile)

    def log(msg: str) -> None:
        with progress.open("a") as handle:
            handle.write(f"[{_now()}] {name} rev-{revision} att-{n}: {msg}\n")
        say(f"{name} rev-{revision} att-{n}: {msg}")

    result: Dict[str, Any] = {"name": name, "revision": revision, "attempt": n, "commit": commit,
                              "repo": entry.get("repo"), "version": profile.get("label"), "status": "failed",
                              "problems": [], "checks": [], "label": LABEL, "started_at": _now()}

    def finish() -> Dict[str, Any]:
        result["finished_at"] = _now()
        _write_json(records / f"att-{n}.json", result)
        _write_json(records / "last.json", {k: result.get(k) for k in (
            "revision", "attempt", "status", "problems", "finished_at")})
        study_update(study_dir, lambda d: d["installs"].append({k: result.get(k) for k in (
            "name", "revision", "attempt", "commit", "status", "manifest_sha256", "finished_at")}))
        log(f"finished: {result['status']}")
        return result

    try:
        log("copying the source")
        shutil.copytree(source, att / "src", symlinks=True)
        U.unseal(att / "src")
        (att / "bin").mkdir()
        (att / "lib").mkdir()
        build = spec["builds"][0]["build"]
        bin_, lib_ = q(str(att / "bin")), q(str(att / "lib"))
        script = (f"export FOAM_USER_APPBIN={bin_} FOAM_USER_LIBBIN={lib_} FOAM_MODULE_APPBIN={bin_} "
                  f"FOAM_MODULE_LIBBIN={lib_} WM_NCOMPPROCS={int(jobs)} SHELF_RECIPE_DIR={q(str(rev))}; "
                  + _env_line(att) + f"cd {q(str(att / 'src'))} && eval \"$BUILD\"")
        log(f"building: {build}")
        out = U.run(U.shell(script, of), workdir=att / "src", timeout=timeout, rw=[att],
                    ro=[rev, *U.openfoam_ro(of)], env={"BUILD": build}, log_dir=records / f"att-{n}-build",
                    storage={att: BUILD_BYTES})
        result.update(build_rc=out["rc"], build_seconds=out["seconds"], build_stopped=out["stopped"],
                      build_log_tail=(out["stdout"] + out["stderr"])[-2000:])
        if out["rc"] != 0:
            result["build_errors"] = _build_errors(records / f"att-{n}-build")
            result["problems"].append(f"the build command failed ({out['stopped'] or 'exit ' + str(out['rc'])})")
            return finish()
        apps = list((spec.get("provides") or {}).get("applications") or [])
        libs = list((spec.get("provides") or {}).get("libraries") or [])
        # The build could write all of att: src, bin and lib must still be the
        # folders made here, not links (src a link to / would make every
        # later "inside the source" check true).
        problems = [f"{sub}/ was replaced by the build" for sub in ("src", "bin", "lib")
                    if not stat.S_ISDIR(os.lstat(att / sub).st_mode if os.path.lexists(att / sub) else 0)]
        if problems:
            result["problems"] += problems
            return finish()
        problems = U.scan_tree(att) + _declared_outputs(att, apps, libs) + name_clashes(name, apps, libs, of)
        if problems:
            result["problems"] += problems
            return finish()
        log("checking the programs and libraries start")
        problems = _verify(spec, att, of)
        if problems:
            result["problems"] += problems
            return finish()
        files = U.manifest(att)
        U.seal(att)
        result.update(manifest_sha256=U.digest(files), files=len(files), signature=U.signature(att))
        _write_json(records / f"att-{n}.manifest.json", files)
        checks = parse_checks((rev / "checks.py").read_text(), att / "src")
        vroot = vdir / "validation" / f"att-{n}"
        for check in checks:
            log(f"check {check['name']}")
            done = _run_check(check, rev, att, vroot, records / f"att-{n}", profile, of)
            result["checks"].append(done)
            log(f"check {check['name']}: {'PASS' if done['passed'] else 'FAIL'}"
                + (f" ({done.get('error') or done.get('evidence') or ''})" if not done["passed"] else ""))
        if not checks or not all(c["passed"] for c in result["checks"]):
            result["problems"].append("not every check passed")
            return finish()
        load_revision(name, revision)          # unchanged while it was tested
        if U.signature(att) != result["signature"]:
            result["problems"].append("the build changed while it was tested")
            return finish()
        result["status"] = "validated"
        _write_json(vdir / shelf.RECORD, {
            "origin": "agent", "status": "validated", "version": profile.get("label"), "ref": commit,
            "repo": entry.get("repo"), "license": entry.get("license"), "build": build,
            "build_rc": result.get("build_rc"), "checks": result["checks"],
            "checks_sha256": entry["files"].get("checks.py"), "label": LABEL,
            "current": {"revision": revision, "attempt": n, "commit": commit,
                        "manifest_sha256": result["manifest_sha256"], "signature": result["signature"]},
            "updated_at": _now()})
        return finish()
    except Refused as exc:
        result["problems"].append(str(exc))
        return finish()
    except Exception as exc:  # noqa: BLE001
        result["problems"].append(f"{type(exc).__name__}: {exc}")
        return finish()


# --------------------------------------------------------------------------- #
# Who may use what                                                              #
# --------------------------------------------------------------------------- #

_CONTENTS_CHECKED: Dict[Tuple[str, str], bool] = {}


def _contents_unchanged(att: Path, current: Dict[str, Any]) -> bool:
    """Every file's SHA-256 still matches the manifest taken at the test,
    hashed once per process for each fingerprint (the fingerprint is checked
    on every use)."""
    key = (str(att), str(current.get("signature")))
    if key not in _CONTENTS_CHECKED:
        if len(_CONTENTS_CHECKED) > 256:
            _CONTENTS_CHECKED.clear()
        _CONTENTS_CHECKED[key] = U.digest(U.manifest(att)) == current.get("manifest_sha256")
    return _CONTENTS_CHECKED[key]


def eligibility(name: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    """Whether a study may use agent solver ``name`` on this installation:
    the setting is on, the version's current build passed every check, and
    neither its entry revision nor its build changed since."""
    reasons: List[str] = []
    if not enabled():
        reasons.append(f"{SETTING} is not 1 on this machine")
    vdir = version_dir(name, profile)
    rec = _read_json(vdir / shelf.RECORD)
    current = rec.get("current") if isinstance(rec.get("current"), dict) else {}
    solver: Optional[Dict[str, Any]] = None
    if rec.get("status") != "validated" or not current:
        reasons.append("no build of it passed its checks on this OpenFOAM version")
    else:
        try:
            spec = load_revision(name, int(current["revision"]))
            att = vdir / f"att-{int(current['attempt'])}"
            if spec["_entry"].get("commit") != current.get("commit"):
                reasons.append("the current build and its entry disagree about the commit")
            elif not att.is_dir():
                reasons.append("the tested build is missing")
            elif U.signature(att) != current.get("signature") or not _contents_unchanged(att, current):
                reasons.append("the tested build changed after its test")
            else:
                solver = {**spec, "_record": rec, "_build": str(att)}
        except (Refused, KeyError, TypeError, ValueError, OSError) as exc:
            reasons.append(str(exc))
    usable = not reasons and solver is not None
    return {"name": name, "origin": "agent", "usable": usable, "reasons": reasons,
            "solver": solver if usable else None, "current": current, "label": LABEL}


def last_attempt(name: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    return _read_json(version_dir(name, profile) / "records" / "last.json")


def _read_text(path: Path, cap: int = 500_000) -> str:
    """A regular file's text, at most cap bytes ('' if it cannot be read)."""
    try:
        if not path.is_file():
            return ""
        with path.open("rb") as handle:
            return handle.read(cap).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _tokens(text: str) -> List[Tuple[str, str]]:
    """An OpenFOAM dictionary as tokens: ("p", one of ; { } ( )), ("w", a
    word, $variable or #directive), ("s", a string's text, escapes undone)
    and ("c", a #{ ... #} code block). Comments are dropped."""
    out: List[Tuple[str, str]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif text.startswith("#{", i):
            j = text.find("#}", i + 2)
            out.append(("c", text[i + 2:n if j < 0 else j]))
            i = n if j < 0 else j + 2
        elif ch == '"':
            j, buf = i + 1, []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            out.append(("s", "".join(buf)))
            i = j + 1
        elif ch in ";{}()":
            out.append(("p", ch))
            i += 1
        else:
            j = i
            while (j < n and not text[j].isspace() and text[j] not in ';{}()"'
                   and not text.startswith("//", j) and not text.startswith("/*", j)):
                j += 1
            out.append(("w", text[i:j]))
            i = j
    return out


# Directives that bring in entries this reading does not see. #includeFunc
# only adds a function object; a file of the case it reads is scanned anyway.
_HIDDEN = re.compile(r"#(?!includeFunc$|includeFunction$)(?:include\w*|calc|codeStream)$")


def _dict_facts(text: str) -> Dict[str, Any]:
    """What a dictionary says about the solver it runs with: its top-level
    application and solver entries (the last of each, as OpenFOAM reads
    them), the names in every libs (...) entry at any depth, and whether it
    holds code, a $dict merge or a directive that brings in entries not read
    here."""
    toks = _tokens(text)
    facts: Dict[str, Any] = {"application": None, "solver": None, "libs": [], "libs_hidden": False,
                             # code or an include anywhere, even inside a value or a list
                             "hidden": any(k == "c" or (k == "w" and bool(_HIDDEN.match(v))) for k, v in toks)}
    depth = paren = 0
    start = True                     # the next word begins an entry
    i = 0
    while i < len(toks):
        kind, val = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else ("", "")
        if kind == "c":
            pass
        elif kind == "p":
            if val == "(":
                paren += 1
            elif val == ")":
                paren = max(0, paren - 1)
            elif paren == 0:
                depth += 1 if val == "{" else -1 if val == "}" else 0
                depth = max(0, depth)
                start = True
        elif start and paren == 0:
            start = False
            if kind == "w" and val.startswith("$"):
                facts["hidden"] = True       # a $dict entry merges entries not read here
            elif kind == "w" and val.startswith("#"):
                if nxt[0] in ("w", "s"):
                    i += 1               # its argument; the next entry follows
                start = True
            elif val in ("libs", "functionObjectLibs") and nxt == ("p", "("):   # the second: older versions'
                j = i + 2
                while j < len(toks) and toks[j] != ("p", ")"):
                    if toks[j][0] == "c" or (toks[j][0] == "w" and toks[j][1][:1] in ("#", "$")):
                        facts["libs_hidden"] = True      # a list filled from elsewhere
                    elif toks[j][0] in ("w", "s"):
                        lib = toks[j][1]
                        facts["libs"].append(lib[:-3] if lib.endswith(".so") else lib)
                    j += 1
                i = j
            elif val in ("libs", "functionObjectLibs") and nxt[0] == "w" and nxt[1][:1] in ("$", "#"):
                facts["libs_hidden"] = True          # libs $list; a list kept elsewhere
            elif (depth == 0 and val in ("application", "solver") and nxt[0] in ("w", "s")
                  and i + 2 < len(toks) and toks[i + 2] == ("p", ";")):
                facts[val] = nxt[1]
                i += 1
        i += 1
    return facts


def _application(case_dir: Path) -> Optional[str]:
    """The controlDict's top-level application (the last one, as OpenFOAM
    reads it); None when it names none."""
    return _dict_facts(_read_text(Path(case_dir) / "system" / "controlDict"))["application"]


def _case_library_facts(case_dir: Path) -> Tuple[List[str], bool]:
    """Libraries the case's dictionaries load in libs (...) entries (every
    file directly in system/ and constant/), and whether a libs list there
    is filled from elsewhere ($variable, #include, code)."""
    names: List[str] = []
    hidden = False
    for folder in (Path(case_dir) / "system", Path(case_dir) / "constant"):
        if folder.is_dir():
            for path in sorted(folder.iterdir())[:200]:
                if path.is_file() and not path.is_symlink():
                    facts = _dict_facts(_read_text(path))
                    names += facts["libs"]
                    hidden = hidden or facts["libs_hidden"]
    return names, hidden


def _case_libraries(case_dir: Path) -> List[str]:
    return _case_library_facts(case_dir)[0]


CASE_FOLDER_DEPTH = 3                # how far down a case's own case folders are looked for
CASE_FOLDER_SCAN = 2000              # folders one look visits or holds to visit
CASE_FOLDER_ENTRIES = 20_000         # folder entries one look reads


def _case_folders(case_dir: Path) -> List[Path]:
    """The case folder and the case folders inside it (a copy such as a
    DAFoam timing_case/, or the whole case written one folder down), each
    with a system/controlDict: at most CASE_FOLDER_DEPTH levels down;
    result, decomposition, mesh, hidden and linked folders skipped, and an
    inner one whose system/ or controlDict is a link (it may lead out of
    the case). named_by_case reads the same folders as this, so a solver a
    nested case gets on its path is one the Perlmutter guard sees (and its
    scan of every file covers what a look cut short at its limits misses)."""
    out: List[Path] = []
    stack, visited, entries_left = [(Path(case_dir), 0)], 0, CASE_FOLDER_ENTRIES
    while stack and visited < CASE_FOLDER_SCAN:
        folder, depth = stack.pop()
        visited += 1
        control = folder / "system" / "controlDict"
        if control.is_file() and (depth == 0 or not ((folder / "system").is_symlink() or control.is_symlink())):
            out.append(folder)
        if depth >= CASE_FOLDER_DEPTH or entries_left <= 0:
            continue
        subs: List[str] = []
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    entries_left -= 1
                    if entries_left < 0 or len(stack) + len(subs) >= CASE_FOLDER_SCAN - visited:
                        break
                    name = entry.name
                    if (entry.is_dir(follow_symlinks=False) and not name.startswith(".")
                            and name not in ("0", "constant", "system") and not _data_folder(name)):
                        subs.append(name)
        except OSError:
            continue
        stack += [(folder / name, depth + 1) for name in sorted(subs, reverse=True)]
    return out


def solvers_for_case(case_dir: Path, profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Usable agent solvers the case names: a controlDict of the case, or of
    a case folder inside it (_case_folders), runs one of their programs, or
    the case loads one of their libraries. A case written one folder down
    (baseline/equalViscosity/) had none at its top, so its solver was never
    on its path (agent_solver_live run_20261206_1648)."""
    if not enabled():
        return []
    folders = _case_folders(Path(case_dir))
    if not folders:
        return []
    apps = {_application(folder) for folder in folders} - {None}
    libs = {lib for folder in folders for lib in _case_libraries(folder)}
    # foamRun loads its solver module as the library lib<module> (openfoam.org 11+)
    libs |= {f"lib{m}" for m in (_dict_facts(_read_text(folder / "system" / "controlDict"))["solver"]
                                 for folder in folders) if m}
    out = []
    for name in agent_names():
        verdict = eligibility(name, profile)
        if not verdict["usable"]:
            continue
        solver = verdict["solver"]
        provides = solver.get("provides") or {}
        if apps & set(provides.get("applications") or []) or libs & set(provides.get("libraries") or []):
            out.append(solver)
    return out


_RESULT_DIR = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
SCAN_ENTRIES = 200_000               # files and folders one case scan looks at
SCAN_BYTES = 1024 ** 3               # bytes it reads
DATA_FILE_BYTES = 1024 ** 2          # larger files in data folders are checked by name only


def _data_folder(folder: str) -> bool:
    """Folders of results, decompositions and meshes."""
    return (folder.startswith("processor") or folder in ("postProcessing", "polyMesh")
            or (folder != "0" and bool(_RESULT_DIR.match(folder))))


def _name_pattern(names: set) -> Tuple[re.Pattern, Dict[str, str]]:
    """A bytes pattern for the names as whole words; a library libX is
    also found as X (an openfoam.org 11+ module, or -lX)."""
    words: Dict[str, str] = {}
    for n in sorted(names):
        words.setdefault(n, n)
        if n.startswith("lib") and len(n) > 3:
            words.setdefault(n[3:], n)
    body = b"|".join(re.escape(w.encode()) for w in sorted(words, key=len, reverse=True))
    return re.compile(rb"(?:(?<=-l)|(?<![A-Za-z0-9_+]))(" + body + rb")(?![A-Za-z0-9_+])"), words


def _mentions(case_dir: Path, names: set, also: str = "") -> Tuple[set, bool]:
    """The names found in what would be sent with the case: any file's name,
    any file's bytes (comments, scripts, copied programs alike; files over
    DATA_FILE_BYTES in result, decomposition or mesh folders by name only),
    or ``also``. Links are sent as links, so their targets are not read.
    Also whether the scan was complete: False when it hit its limits or
    could not read something, and then the case counts as naming them all."""
    if not names:
        return set(), True
    pattern, words = _name_pattern(names)
    found = {words[m.decode()] for m in pattern.findall(also.encode("utf-8", "surrogateescape"))}
    report = {"complete": True}
    budget, keep = SCAN_BYTES, max(len(w) for w in words) + 2
    case_dir = Path(case_dir)
    for path in _walk_files(case_dir, SCAN_ENTRIES, report):
        found |= {words[m.decode()] for m in pattern.findall(os.fsencode(path.name))}
        try:
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                continue
            if not stat.S_ISREG(st.st_mode):
                report["complete"] = False           # a FIFO, socket or device: not read
                continue
            if st.st_size > DATA_FILE_BYTES and any(_data_folder(p) for p in path.relative_to(case_dir).parts[:-1]):
                continue
            with open(path, "rb") as handle:
                tail = b""
                while True:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        break
                    budget -= len(chunk)
                    if budget < 0:
                        report["complete"] = False
                        break
                    data = tail + chunk
                    found |= {words[m.decode()] for m in pattern.findall(data)}
                    tail = data[-keep:]
        except (OSError, ValueError):
            report["complete"] = False
        if budget < 0:
            break
    return found, report["complete"]


def _guard_names(name: str) -> Tuple[set, bool]:
    """Every program and library any revision of ``name`` declares, read as
    written (a revision refused for a changed file still counts); False
    when one cannot be read, and then the name counts as named."""
    names: set = set()
    folder = registry_dir(name)
    try:
        revisions = [p for p in folder.iterdir() if p.name.startswith("rev-")] if folder.is_dir() else []
    except OSError:
        return names, False
    import yaml

    readable = True
    for rev in revisions:
        try:
            spec = yaml.safe_load((rev / "solver.yaml").read_text())
            programs, libraries = _declared(spec)
            names |= programs | libraries
        except Exception:  # noqa: BLE001 - unreadable, missing or malformed: not known
            readable = False
    return names, readable


def named_by_case(case_dir: Path, commands: str = "") -> List[str]:
    """Agent solvers the case may use, usable or not (any revision): the
    application or libs of its controlDict or of a case folder's inside it
    (_case_folders), or any mention of their programs or
    libraries in the case's files or in ``commands`` (what will run it).
    Such a case runs only here. Erring wide, it counts as naming all of them
    when its application, solver or a libs list cannot be read for sure
    (none, a $variable, code, or entries brought in by #include or #calc) or
    the scan of its files was not complete; and a solver whose entries cannot
    be read counts as named."""
    case_dir = Path(case_dir)
    names = agent_names()
    if not names:
        return []
    declared = {n: _guard_names(n) for n in names}
    every = set().union(*(d[0] for d in declared.values()))
    found, complete = _mentions(case_dir, every, commands)
    unresolved = False
    # the case and every case folder inside it whose controlDict could put
    # a solver on its path (solvers_for_case reads the same ones)
    for folder in dict.fromkeys([case_dir] + _case_folders(case_dir)):
        control = folder / "system" / "controlDict"
        facts = _dict_facts(_read_text(control, 2_000_000))
        app = facts["application"]
        libs, libs_hidden = _case_library_facts(folder)
        unresolved = unresolved or libs_hidden or (control.is_file() and (
            (app is None and facts["solver"] is None) or "$" in (app or "") or "$" in (facts["solver"] or "")
            or facts["hidden"]))
        found |= set(libs) | {app, facts["solver"], f"lib{facts['solver']}"}
    if unresolved or not complete:
        return names
    return [n for n in names if not declared[n][1] or declared[n][0] & found]


def note_case_use(case_dir: Path, solver: Dict[str, Any], study_dir: Optional[Path] = None) -> bool:
    """Which case ran with which agent build, in the study's record. False
    when a study's record cannot be written: the build is then not used, so
    no case runs with it unrecorded. Outside a study there is nothing to
    record."""
    study_dir = study_dir or study_dir_from_env()
    if study_dir is None:
        return not os.environ.get("CFD_SCIENTIST_INSIDE_STUDY")
    record = solver.get("_record") or {}
    current = record.get("current") or {}
    # The tests the build passed travel with the record: the report quotes
    # them, and the shelf may hold another build by then.
    item = {"case": str(case_dir), "solver": solver.get("name"), "repo": solver.get("repo"),
            "revision": current.get("revision"), "attempt": current.get("attempt"),
            "commit": current.get("commit"), "manifest_sha256": current.get("manifest_sha256"),
            "license": record.get("license"), "checks": _check_summary(record.get("checks")),
            "label": LABEL}

    def change(doc: Dict[str, Any]) -> None:
        key = (item["case"], item["solver"], item["attempt"])
        if not any((c.get("case"), c.get("solver"), c.get("attempt")) == key for c in doc["cases"]):
            doc["cases"].append({**item, "at": _now()})
    try:
        study_update(study_dir, change)
        return True
    except Exception:              # Busy, OSError, or a record the study's tools mangled
        return False


def _check_summary(checks: Any, limit: int = 4) -> List[Dict[str, Any]]:
    """A build's tests as a report quotes them: each test's name and
    reference, and per quantity the value against the reference value, the
    tolerance and the verdict."""
    out = []
    for check in (checks if isinstance(checks, list) else [])[:limit]:
        if not isinstance(check, dict):
            continue
        results = [{k: e[k] for k in ("quantity", "value", "reference", "rel_tol", "abs_tol", "passed") if k in e}
                   for e in (check.get("expect") or [])[:limit] if isinstance(e, dict)]
        out.append({"name": check.get("name"), "reference_source": check.get("reference_source"),
                    "passed": check.get("passed") is True, "results": results})
    return out


def disclosure(name: str, written: bool = False) -> str:
    return (WRITTEN_DISCLOSURE if written else DISCLOSURE).format(name=name)


def _used(study_dir: Optional[Path]) -> List[Dict[str, Any]]:
    if study_dir is None:
        return []
    doc = _read_json(Path(study_dir) / RECORD_NAME)
    return [c for c in doc.get("cases") or [] if isinstance(c, dict) and c.get("solver")]


def disclosures(study_dir: Optional[Path]) -> List[Dict[str, str]]:
    """Each agent solver the study's cases ran with, once per commit: name,
    repository, commit and the sentence a report carries for it."""
    seen: Dict[Tuple[str, str], Dict[str, str]] = {}
    for c in _used(study_dir):
        key = (str(c["solver"]), str(c.get("commit") or ""))
        repo = str(c.get("repo") or "")
        seen.setdefault(key, {"name": key[0], "repo": repo, "commit": key[1],
                              "sentence": disclosure(key[0], repo == WRITTEN_REPO)})
    return list(seen.values())


def _num(value: Any) -> str:
    return f"{value:.6g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def provenance(study_dir: Optional[Path]) -> str:
    """Report text, in a reader's words: each agent solver the study's cases
    ran with, its repository, commit and licence, the tests it passed before
    use, the cases that ran with it, and the sentence the report carries.
    Revision, build and manifest numbers stay in the record."""
    cases = _used(study_dir)
    lines = []
    for d in disclosures(study_dir):
        mine = [c for c in cases if (str(c["solver"]), str(c.get("commit") or "")) == (d["name"], d["commit"])]
        latest = mine[-1]
        licence = f", licence {latest['license']}" if latest.get("license") else ""
        used_by = sorted({Path(str(c.get("case") or "")).name for c in mine})
        if d["repo"] == WRITTEN_REPO:
            folder = fetch_record(d["name"], d["commit"]).get("folder")
            where = f"its source is in the study folder {folder}, " if folder else ""
            lines.append(f"- {d['name']}: written for this study by the AI system, from memory and its knowledge "
                         f"of CFD and OpenFOAM, because GitHub could not be reached; not a published code "
                         f"({where}source id {d['commit'][:12]}{licence}); cases run with it: "
                         f"{', '.join(used_by)}.")
        else:
            lines.append(f"- {d['name']}: repository {d['repo']}, commit {d['commit']}{licence}; "
                         f"cases run with it: {', '.join(used_by)}.")
        # Builds of one commit may have passed different tests: each build's
        # tests go with the cases that ran with it.
        builds: Dict[str, Tuple[List[Dict[str, Any]], set]] = {}
        for c in mine:
            checks = c.get("checks") if isinstance(c.get("checks"), list) else []
            builds.setdefault(json.dumps(checks, sort_keys=True, default=str), (checks, set()))[1].add(
                Path(str(c.get("case") or "")).name)
        for checks, names in builds.values():
            scope = f" (cases {', '.join(sorted(names))})" if len(builds) > 1 else ""
            for check in checks:
                if not isinstance(check, dict):
                    continue
                results = []
                for r in check.get("results") or []:
                    allowed = (f" (allowed {r['rel_tol'] * 100:.3g}%)" if isinstance(r.get("rel_tol"), (int, float))
                               else f" (allowed +/- {_num(r['abs_tol'])})" if "abs_tol" in r else "")
                    results.append(f"{r.get('quantity')} {_num(r.get('value'))} against "
                                   f"{_num(r.get('reference'))}{allowed}")
                lines.append(f"  Tested before use{scope}: {check.get('name')}, against "
                             f"{check.get('reference_source')}: {'; '.join(results) or 'no quantities recorded'}; "
                             f"{'passed' if check.get('passed') else 'not passed'}.")
        lines.append(f"  Sentence the report carries word for word: \"{d['sentence']}\"")
    return "\n".join(lines)
