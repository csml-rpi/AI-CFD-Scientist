"""Running code nobody has reviewed: a solver the agent downloaded, its build,
and the checks the agent wrote for it.

Everything here runs in a bubblewrap sandbox built from an empty root: the
system's /usr, the few /etc files programs need, TeX's and fontconfig's
system files and the OpenFOAM installation, read-only; only the folders a
step must write are writable.
There is no network (loopback stays, so MPI works) unless the step is the
download, no home folder, no inherited environment (OpenFOAM's own bashrc
builds it inside the sandbox), its own process namespace (nothing it starts
outlives it), and a deadline, an output cap and a storage cap the caller
owns. bubblewrap itself is started by absolute path with a fixed
environment, so nothing such as LD_PRELOAD acts before the sandbox exists.
A missing bubblewrap is an error, never a fallback to running unsandboxed.

What it cannot stop: an escape through the kernel or bubblewrap itself.
"""

from __future__ import annotations

import errno
import functools
import hashlib
import json
import os
import pwd
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BWRAP = "/usr/bin/bwrap"
# The environment bubblewrap itself starts with.
LAUNCH_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
# /etc files a build, an OpenFOAM run or MPI needs, and fontconfig's
# configuration; nothing else of /etc is visible (it can hold readable
# configuration and credentials, as /etc/environment can).
ETC_FILES = ("passwd", "group", "nsswitch.conf", "ld.so.cache", "ld.so.conf", "ld.so.conf.d",
             "alternatives", "localtime", "hosts", "hostname", "openmpi", "fonts")
# fontconfig's font cache, so a plotting script does not scan every font.
VAR_DATA = ("/var/cache/fontconfig",)
# What the download also needs: name resolution and certificates.
ETC_FETCH = ("resolv.conf", "gai.conf", "host.conf", "ssl", "ca-certificates")
HOME = "/tmp/home"
OUTPUT_CAP = 50 * 1024 * 1024       # bytes of stdout or stderr kept on disk per step
TEXT_CAP = 1024 * 1024              # bytes of output the controller reads back
TMP_BYTES = 4 * 1024 ** 3           # the step's private /tmp and /dev/shm together
FREE_FLOOR = 1024 ** 3              # a step stops before the disk it writes has less free


class Unavailable(RuntimeError):
    """bubblewrap is missing: unreviewed code is not run at all."""


def available() -> bool:
    return os.path.isfile(BWRAP) and os.access(BWRAP, os.X_OK)


def _system_binds() -> List[str]:
    """/usr read-only, and /bin, /lib, ... as the host has them (links into
    /usr on a merged-/usr system, else read-only folders)."""
    args = ["--ro-bind", "/usr", "/usr"]
    for top in ("bin", "sbin", "lib", "lib32", "lib64", "libx32"):
        p = Path("/") / top
        if p.is_symlink():
            args += ["--symlink", os.readlink(p), str(p)]
        elif p.is_dir():
            args += ["--ro-bind", str(p), str(p)]
    return args


@functools.lru_cache(maxsize=1)
def tex_trees() -> Tuple[Path, ...]:
    """The TeX folders outside /usr that pdflatex reads: its formats
    (TEXMFSYSVAR; /var/lib/texmf on Debian and Ubuntu), its configuration
    (TEXMFSYSCONFIG) and TEXMFLOCAL. Without them pdflatex inside stops with
    "I can't find the format file `pdflatex.fmt'!": a manager's own script
    that compiled its paper did, and the manager dropped packages from the
    paper to get round it (run_sandbox_20261208_1317). Never the home folder
    ($HOME or the account's), a folder holding it or a top-level folder such
    as /var. Looked up once per process."""
    homes = set()
    for home in (Path.home, lambda: Path(pwd.getpwuid(os.getuid()).pw_dir)):
        try:
            homes.add(home().resolve())
        except (KeyError, RuntimeError):
            continue                          # an account with no entry (a container's numeric user)
    found: List[Path] = []
    # kpsewhich from the system's own folders (and TeX Live's usual one), with
    # a bare environment: PATH can hold a case's or a solver's folder put
    # first, and a program of that name there would run here, on the host.
    places = [*LAUNCH_ENV["PATH"].split(os.pathsep), "/usr/local/bin",
              *sorted((str(p) for p in Path("/usr/local/texlive").glob("*/bin/*")), reverse=True)]
    kpsewhich = shutil.which("kpsewhich", path=os.pathsep.join(places))
    if not kpsewhich:
        return ()
    for var in ("TEXMFSYSVAR", "TEXMFSYSCONFIG", "TEXMFLOCAL"):
        try:
            value = subprocess.run([kpsewhich, "-var-value", var], capture_output=True, text=True,
                                   timeout=30, env=dict(LAUNCH_ENV)).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        for part in value.split(os.pathsep):
            part = part.strip().lstrip("!")
            if not part:
                continue
            folder = Path(part).resolve()
            if (folder.is_dir() and len(folder.parts) > 2 and Path("/usr") not in folder.parents
                    and all(folder != h and h not in folder.parents and folder not in h.parents for h in homes)
                    and folder not in found):
                found.append(folder)
    return tuple(found)


def argv(cmd: Sequence[str], *, workdir: Path, rw: Iterable[Path] = (), ro: Iterable[Path] = (),
         network: bool = False, env: Optional[Dict[str, str]] = None,
         scratch: Optional[Path] = None,
         protect: Iterable[Tuple[Path, Path]] = (),
         extra: Sequence[str] = ()) -> List[str]:
    """The bubblewrap command line that runs ``cmd`` in ``workdir`` with only
    ``rw`` writable and ``ro`` (plus the system) readable. ``scratch``: a
    folder on disk holding the private /tmp and /dev/shm (counted by run's
    storage watch; this bubblewrap cannot cap the size of a tmpfs), else
    memory-backed ones. ``protect``: (source, destination) pairs bound
    read-only after everything else, so a file or folder inside a writable
    folder stays read-only (a later mount covers an earlier one). ``extra``:
    more bubblewrap mount arguments, after the read-only folders and before
    the writable ones (a folder hidden in a starter, a GPU's device node)."""
    if not available():
        raise Unavailable(f"{BWRAP} is not installed; code that nobody reviewed is not run without it")
    args = [BWRAP, "--unshare-all"] + (["--share-net"] if network else []) + [
        "--die-with-parent", "--new-session", "--clearenv"]
    args += _system_binds()
    for name in ETC_FILES + (ETC_FETCH if network else ()):
        args += ["--ro-bind-try", f"/etc/{name}", f"/etc/{name}"]
    for path in (*VAR_DATA, *tex_trees()):
        args += ["--ro-bind-try", str(path), str(path)]
    args += ["--proc", "/proc", "--dev", "/dev"]
    if scratch is not None:
        (scratch / "tmp").mkdir(parents=True, exist_ok=True)
        (scratch / "shm").mkdir(parents=True, exist_ok=True)
        args += ["--bind", str(scratch / "tmp"), "/tmp", "--bind", str(scratch / "shm"), "/dev/shm"]
    else:
        args += ["--tmpfs", "/tmp", "--tmpfs", "/dev/shm"]
    args += ["--dir", HOME]
    for p in ro:
        args += ["--ro-bind", str(p), str(p)]
    args += [str(a) for a in extra]
    for p in rw:
        args += ["--bind", str(p), str(p)]
    for src, dest in protect:
        args += ["--ro-bind", str(src), str(dest)]
    # The sandbox's own root and /dev are memory-backed and uncounted: read
    # only, once every mount point exists (device nodes and the binds above
    # are mounts of their own and keep their modes).
    args += ["--remount-ro", "/dev", "--remount-ro", "/"]
    base = {"HOME": HOME, "USER": os.environ.get("USER", "user"), "LANG": "C.UTF-8",
            "PATH": "/usr/bin:/bin", "TMPDIR": "/tmp"}
    for key, value in {**base, **(env or {})}.items():
        args += ["--setenv", key, str(value)]
    return args + ["--chdir", str(workdir), *cmd]


def shell(script: str, openfoam: str = "") -> List[str]:
    """``script`` run by bash after OpenFOAM's own bashrc has built the
    environment inside the sandbox."""
    source = f"source {shlex.quote(openfoam)}/etc/bashrc >/dev/null 2>&1 || exit 97; " if openfoam else ""
    return ["bash", "-c", f"set -o pipefail 2>/dev/null; {source}{script}"]


def openfoam_ro(openfoam: str) -> List[Path]:
    """The installation, and its ThirdParty folder when it sits beside it."""
    if not openfoam:
        return []
    root = Path(openfoam).resolve()
    out = [root]
    for third in root.parent.glob("ThirdParty*"):
        if third.is_dir():
            out.append(third.resolve())
    return out


def python_ro() -> List[Path]:
    """The Python environment this process runs in, for a worker inside."""
    roots = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(),
             Path(os.path.realpath(sys.executable)).parent.parent}
    return sorted(r for r in roots if r.is_dir())


def du(path: Path) -> int:
    """Bytes under ``path``, without following links: for each file the
    larger of its length and the disk it holds, so neither a sparse file
    (long, nearly empty, later read in full) nor fallocate --keep-size
    (disk held, length 0) hides; and at least a block per entry, so
    millions of empty files (inodes, no bytes) count too. A folder that
    cannot be listed (chmod 000) makes the size UNREADABLE: unknown counts
    as too much."""
    total = 0
    unreadable = []

    def onerror(err: OSError) -> None:
        if err.errno not in (errno.ENOENT, errno.ENOTDIR):     # not just removed meanwhile
            unreadable.append(err)

    for root, dirs, files in os.walk(path, followlinks=False, onerror=onerror):
        for name in files + dirs:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            total += max(st.st_size, st.st_blocks * 512, 4096)
    return UNREADABLE if unreadable else total


UNREADABLE = 1 << 62


def _storage_problem(storage: Optional[Dict[Path, int]], scratch: Path, hidden: int) -> str:
    """Why the job's storage is over its limits ('' if it is not)."""
    for folder, limit in (storage or {}).items():
        size = du(Path(folder))
        if size >= UNREADABLE:
            return f"stopped: {folder} holds a folder that cannot be read, so its size is unknown"
        if size + hidden > limit:
            return f"stopped: {folder} grew past {limit} bytes"
    size = du(scratch)
    if size >= UNREADABLE:
        return "stopped: its /tmp or /dev/shm holds a folder that cannot be read, so its size is unknown"
    if size + hidden > TMP_BYTES:
        return f"stopped: its /tmp and /dev/shm grew past {TMP_BYTES} bytes"
    return ""


def _kill(proc: subprocess.Popen) -> None:
    """The whole sandbox: bubblewrap's process group; everything inside sits
    in bubblewrap's process namespace and dies with it."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _descendants(pid: int) -> List[int]:
    """``pid`` and every process below it, from /proc."""
    children: Dict[int, List[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as handle:
                fields = handle.read().rsplit(b")", 1)[1].split()
            children.setdefault(int(fields[1]), []).append(int(entry))
        except (OSError, IndexError, ValueError):
            continue
    out, queue = [], [pid]
    while queue:
        here = queue.pop()
        out.append(here)
        queue.extend(children.get(here, []))
    return out


def deleted_bytes(pid: int) -> int:
    """Bytes held by files the processes under ``pid`` keep open after
    deleting them: storage no folder walk sees."""
    seen, total = set(), 0
    for p in _descendants(pid):
        try:
            fds = os.listdir(f"/proc/{p}/fd")
        except OSError:
            continue
        for fd in fds:
            path = f"/proc/{p}/fd/{fd}"
            try:
                if not os.readlink(path).endswith(" (deleted)"):
                    continue
                st = os.stat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_blocks * 512
    return total


def _free(path: Path) -> int:
    try:
        st = os.statvfs(path)
    except OSError:
        return 1 << 62
    return st.f_bavail * st.f_frsize


def _tail(path: Path, cap: int = TEXT_CAP) -> str:
    size = path.stat().st_size if path.is_file() else 0
    with path.open("rb") as handle:
        if size > cap:
            handle.seek(size - cap)
        return handle.read(cap).decode("utf-8", errors="replace")


def run(cmd: Sequence[str], *, workdir: Path, timeout: float, rw: Iterable[Path] = (),
        ro: Iterable[Path] = (), network: bool = False, env: Optional[Dict[str, str]] = None,
        log_dir: Optional[Path] = None, storage: Optional[Dict[Path, int]] = None,
        output_cap: int = OUTPUT_CAP, protect: Iterable[Tuple[Path, Path]] = ()) -> Dict[str, Any]:
    """Run ``cmd`` sandboxed. Stops the whole sandbox when it passes its
    deadline, writes more than ``output_cap`` bytes of output, a folder in
    ``storage`` (with what its processes hold in deleted files) grows past
    its byte limit, its private /tmp and /dev/shm pass TMP_BYTES, or a disk
    it writes runs low. Output goes to files the sandbox cannot see
    (``log_dir``, which must lie outside ``rw``; else a private temporary
    folder); the last TEXT_CAP bytes of each come back."""
    rw, ro = list(rw), list(ro)
    own_logs = log_dir is None
    logs = Path(tempfile.mkdtemp(prefix="untrusted_")) if own_logs else Path(log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="scratch-", dir=str(logs)))
    full = argv(cmd, workdir=workdir, rw=rw, ro=ro, network=network, env=env, scratch=scratch,
                protect=protect)
    out_path, err_path = logs / "stdout.txt", logs / "stderr.txt"
    watched = [Path(p) for p in rw] + [scratch]
    floors = {p: min(FREE_FLOOR, _free(p) // 2) for p in watched}
    started = time.monotonic()
    stopped = ""
    try:
        with out_path.open("wb") as out, err_path.open("wb") as err:
            proc = subprocess.Popen(full, env=dict(LAUNCH_ENV), stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=err, start_new_session=True, close_fds=True)
            last_storage = 0.0
            while proc.poll() is None:
                time.sleep(0.2)
                if time.monotonic() - started > timeout:
                    stopped = f"stopped: over its {timeout:g} s limit"
                elif out_path.stat().st_size > output_cap or err_path.stat().st_size > output_cap:
                    stopped = f"stopped: wrote more than {output_cap} bytes of output"
                elif time.monotonic() - last_storage > 5:
                    last_storage = time.monotonic()
                    stopped = _storage_problem(storage, scratch, deleted_bytes(proc.pid))
                    for path, floor in floors.items():
                        if _free(path) < floor:
                            stopped = f"stopped: the disk holding {path} is nearly full"
                if stopped:
                    _kill(proc)
                    break
        if not stopped:
            # Once more after it ended: a step can write past its limit and
            # exit between two looks, and what it left is read afterwards.
            stopped = _storage_problem(storage, scratch, 0)
        result = {"rc": proc.returncode if not stopped else -9, "stopped": stopped,
                  "seconds": round(time.monotonic() - started, 1),
                  "stdout": _tail(out_path), "stderr": _tail(err_path)}
    finally:
        try:
            unseal(scratch)
        except OSError:
            pass
        shutil.rmtree(scratch, ignore_errors=True)
    if own_logs:
        for p in (out_path, err_path):
            p.unlink(missing_ok=True)
        logs.rmdir()
    return result


# --------------------------------------------------------------------------- #
# What a step left behind                                                       #
# --------------------------------------------------------------------------- #

def _inside(link: Path, root: Path) -> bool:
    """Whether ``link`` resolves inside ``root`` following every link on the
    way: a chain such as y -> ../.. then x -> y/../../d1 stays inside when
    read as text and leaves when followed."""
    resolved = os.path.realpath(link)
    root_s = str(root)
    return resolved == root_s or resolved.startswith(root_s + os.sep)


def scan_tree(root: Path) -> List[str]:
    """Problems with what is under ``root``, read with lstat (nothing is
    opened): anything but files, folders and links that resolve inside
    ``root``."""
    root = Path(root).resolve()
    problems: List[str] = []
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            p = Path(dirpath) / name
            try:
                mode = os.lstat(p).st_mode
            except OSError as exc:
                problems.append(f"{p}: cannot be read ({exc})")
                continue
            if stat.S_ISLNK(mode):
                if not _inside(p, root):
                    problems.append(f"{p.relative_to(root)}: a link pointing outside ({os.readlink(p)})")
            elif not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                problems.append(f"{p.relative_to(root)}: not a file or folder (a pipe, socket or device)")
        if len(problems) > 50:
            break
    return problems


def _files(root: Path) -> List[Path]:
    out = []
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in sorted(files + [d for d in dirs if Path(dirpath, d).is_symlink()]):
            out.append(Path(dirpath) / name)
    return out


def manifest(root: Path) -> Dict[str, str]:
    """SHA-256 of every file under ``root`` (a link: its target), by path.
    Call scan_tree first: only regular files are opened."""
    root = Path(root).resolve()
    out: Dict[str, str] = {}
    for p in _files(root):
        rel = str(p.relative_to(root))
        mode = os.lstat(p).st_mode
        if stat.S_ISLNK(mode):
            out[rel] = "link:" + os.readlink(p)
        elif stat.S_ISREG(mode):
            h = hashlib.sha256()
            with p.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    h.update(chunk)
            out[rel] = h.hexdigest()
    return out


def digest(files: Dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def signature(root: Path) -> str:
    """A quick fingerprint of ``root`` (paths, sizes, modes, inodes, and the
    change times no user can set back, unlike modification times), checked
    every time a sealed build is used."""
    root = Path(root).resolve()
    rows = []
    for p in _files(root):
        st = os.lstat(p)
        rows.append((str(p.relative_to(root)), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino,
                     st.st_mode))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


_WRITE_AND_SETID = 0o222 | stat.S_ISUID | stat.S_ISGID


def seal(root: Path) -> None:
    """Make ``root`` read-only (files and folders, set-id bits cleared),
    without following links."""
    for dirpath, dirs, files in os.walk(root, topdown=False, followlinks=False):
        for name in files + dirs:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                os.chmod(p, os.lstat(p).st_mode & 0o7777 & ~_WRITE_AND_SETID)
    os.chmod(root, os.lstat(root).st_mode & 0o7777 & ~_WRITE_AND_SETID)


def unseal(root: Path) -> None:
    """Writable again (to delete a sealed folder)."""
    os.chmod(root, (os.lstat(root).st_mode & 0o7777) | 0o700)
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                extra = 0o700 if os.path.isdir(p) else 0o600
                os.chmod(p, (os.lstat(p).st_mode & 0o7777) | extra)
