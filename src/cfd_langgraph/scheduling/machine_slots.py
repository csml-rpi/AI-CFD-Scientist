"""Machine-wide solver slots, shared by every study and process on this host.

CaseCoordinator limits the runs one manager process starts. It cannot see
runs started anywhere else: a candidate builder's own coefficient fit
(simpleFoam launched from its sandbox), another study on the same machine,
another user. Measured on closure_codex_sol_high_20261130: ~37 builders ran
their own fits through raw ``simpleFoam`` while an AirfRANS study trained ~45
candidates on the same 128 cores. Solvers got a median 41% of a core (wall /
CPU 2.44, worst 6.2; the August closure run, alone on the machine, 1.00), so
every long case hit its wall-clock fence and not one candidate was scored in
nine hours.

A slot is a file in one shared folder, held with ``flock`` for as long as the
run lives, so a run that dies releases its slot with it, and the lock works
across bubblewrap sandboxes and PID namespaces (same inode, same kernel). How
many slots may be held at once is decided when a run asks, not fixed at start:

    allowed = usable cores * SLOT_FRACTION - load from everything else

where "everything else" is the 1-minute load average less the slots already
held, so another study or user loading the machine shrinks what we start
instead of being fought for. The check and the lock happen under one gate
lock, so two processes cannot both take the last slot.

Standard library only: the solver wrappers run this file by path inside a
sandbox where the package may not be importable.

    python machine_slots.py exec [--count N] -- simpleFoam -case X
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional

SLOT_FRACTION = float(os.environ.get("CFD_SCIENTIST_SLOT_FRACTION") or 0.9)
POLL_S = float(os.environ.get("CFD_SCIENTIST_SLOT_POLL_S") or 10.0)


def enabled() -> bool:
    return (os.environ.get("CFD_SCIENTIST_MACHINE_SLOTS") or "1").strip().lower() not in {"0", "false", "no", "off"}


def slots_dir() -> Path:
    explicit = os.environ.get("CFD_SCIENTIST_SLOTS_DIR", "").strip()
    if explicit:
        return Path(explicit)
    return Path(__file__).resolve().parents[3] / ".cache" / "solver_slots"


def usable_cores() -> int:
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def ensure_slots(folder: Optional[Path] = None) -> Optional[Path]:
    """Create the slot files (one per CPU on the machine) and the gate; the
    folder, or None when it cannot be made. Called by the host before a
    sandbox starts, because inside one the folder is read-only -- which flock
    does not mind."""
    folder = folder or slots_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(os.cpu_count() or 1):
            path = folder / f"slot_{i:04d}"
            if not path.exists():
                path.touch()
        gate = folder / "gate"
        if not gate.exists():
            gate.touch()
        return folder
    except OSError:
        return folder if (folder / "gate").exists() else None


def _slot_files(folder: Path) -> List[Path]:
    return sorted(folder.glob("slot_*"))


def _is_held(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def held_count(folder: Optional[Path] = None) -> int:
    folder = folder or slots_dir()
    return sum(1 for p in _slot_files(folder) if _is_held(p))


def allowed_count(held: int, total: int) -> int:
    cores = usable_cores()
    try:
        load1 = os.getloadavg()[0]
    except OSError:
        load1 = float(held)
    external = max(0.0, load1 - held)
    n = int(cores * SLOT_FRACTION - external)
    return max(1, min(n, total))


def _try_take(folder: Path, count: int) -> Optional[List[int]]:
    """Under the gate: take ``count`` free slots if the machine has room for
    them, else take none."""
    files = _slot_files(folder)
    if not files:
        return None
    held = sum(1 for p in files if _is_held(p))
    if held + count > allowed_count(held, len(files)) and held > 0:
        return None
    taken: List[int] = []
    order = list(files)
    random.shuffle(order)
    for path in order:
        if len(taken) == count:
            break
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        taken.append(fd)
    if len(taken) < count:
        for fd in taken:
            os.close(fd)
        return None
    return taken


def _note_wait(kind: str, token: str, start: float, end: Optional[float] = None) -> None:
    log = os.environ.get("CFD_SOLVER_WAIT_LOG", "").strip()
    if not log:
        return
    try:
        with open(log, "a") as fh:
            fh.write(f"{kind}\t{token}\t{start:.1f}" + (f"\t{end:.1f}" if end is not None else "") + "\n")
    except OSError:
        pass


def acquire(count: int = 1, *, folder: Optional[Path] = None) -> List[int]:
    """Block until ``count`` slots are held; their fds (closing them releases).
    Returns [] when slots are disabled or the folder is unusable, so a missing
    folder never stops a run."""
    if not enabled():
        return []
    folder = folder or slots_dir()
    gate_path = folder / "gate"
    if not gate_path.exists():
        return []
    count = max(1, int(count))
    start = time.time()
    token = f"{os.getpid()}-{random.randrange(1 << 30)}"
    announced = False
    while True:
        try:
            gate = os.open(gate_path, os.O_RDONLY)
        except OSError:
            return []
        try:
            fcntl.flock(gate, fcntl.LOCK_EX)
            taken = _try_take(folder, count)
        finally:
            os.close(gate)
        if taken is not None:
            if announced:
                _note_wait("E", token, start, time.time())
            return taken
        if not announced:
            _note_wait("W", token, start)
            announced = True
        time.sleep(POLL_S * (0.5 + random.random()))


def release(fds: List[int]) -> None:
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass


@contextlib.contextmanager
def slot(count: int = 1) -> Iterator[List[int]]:
    fds = acquire(count)
    try:
        yield fds
    finally:
        release(fds)


def wait_seconds(log_path: Path, now: Optional[float] = None) -> float:
    """Total time, with overlaps merged, that runs logged to ``log_path`` spent
    waiting for a slot. A wait still open counts up to ``now``."""
    now = time.time() if now is None else now
    opened = {}
    spans = []
    try:
        lines = Path(log_path).read_text().splitlines()
    except OSError:
        return 0.0
    for line in lines:
        parts = line.split("\t")
        try:
            if parts[0] == "W" and len(parts) >= 3:
                opened[parts[1]] = float(parts[2])
            elif parts[0] == "E" and len(parts) >= 4:
                opened.pop(parts[1], None)
                spans.append((float(parts[2]), float(parts[3])))
        except ValueError:
            continue
    spans += [(s, now) for s in opened.values()]
    spans.sort()
    total = 0.0
    cur_s = cur_e = None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return max(0.0, total)


def close_open_waits(log_path: Path, end: Optional[float] = None) -> None:
    """End every wait still open in ``log_path`` at ``end``: its run was
    stopped while waiting, so it must stop counting."""
    end = time.time() if end is None else end
    opened = {}
    try:
        lines = Path(log_path).read_text().splitlines()
    except OSError:
        return
    for line in lines:
        parts = line.split("\t")
        if parts[0] == "W" and len(parts) >= 3:
            opened[parts[1]] = parts[2]
        elif parts[0] == "E" and len(parts) >= 2:
            opened.pop(parts[1], None)
    if opened:
        try:
            with open(log_path, "a") as fh:
                for token, start in opened.items():
                    fh.write(f"E\t{token}\t{start}\t{end:.1f}\n")
        except OSError:
            pass


def _main(argv: List[str]) -> int:
    if len(argv) < 2 or argv[0] != "exec" or "--" not in argv:
        print("usage: machine_slots.py exec [--count N] -- command [args...]", file=sys.stderr)
        return 2
    split = argv.index("--")
    opts, command = argv[1:split], argv[split + 1:]
    count = 1
    if "--count" in opts:
        try:
            count = int(opts[opts.index("--count") + 1])
        except (IndexError, ValueError):
            count = 1
    if not command:
        return 2
    fds = acquire(count)
    for fd in fds:
        os.set_inheritable(fd, True)
    os.execvp(command[0], command)
    return 127


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
