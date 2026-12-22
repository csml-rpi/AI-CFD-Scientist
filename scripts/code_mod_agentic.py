#!/usr/bin/env python3
"""
Agentic code-mod runner — provider-agnostic, API-driven.

Runs a tool-using agent loop on top of cfd-scientist's existing langchain
factory (`create_langchain_llm`). Works with ANY provider already wired:
  claude-code, anthropic, openai, openai-codex (OAuth), bedrock, gemini.

The agent gets four tools and a bounded turn budget:

  read_file(path)        — read a file (sandboxed allow-list)
  write_file(path, ...)  — write a file (sandboxed to run_dir + add_dirs)
  run_bash(cmd, cwd)     — execute a shell command (timeout, cwd-restricted)
  done(case_dir, ...)    — signal completion with the artifacts produced

The agent can iterate on its own work: read OpenFOAM source, write a custom
turbulence-model class, run `wmake libso`, read the stderr, edit the source,
retry — all inside one tool-using session, the same shape ARIS uses but
without spawning the codex CLI.

This is generic across modification kinds — turbulence model derivation,
viscosity model, BC class, fvOption class, anything that ends in a
case-local `wmake libso`.

CLI:
  python scripts/code_mod_agentic.py \
      --hypothesis <text>            \
      --variant-name <slug>          \
      --run-dir <dir>                \
      --starter-case <readonly base case> \
      --topic <free text>            \
      --output <result.json>         \
      [--model gpt-5.4]              \
      [--timeout 1800]               \
      [--max-turns 80]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# tool implementations (sandboxed)
# ---------------------------------------------------------------------------


_ERR_PATTERNS = (
    "error:", "Error:", "ERROR:",
    "FOAM FATAL", "FATAL ERROR",
    "fatal error",
    "undefined reference",
    "cannot find", "No such file",
    "Failed wmake", "make: ***",
    "Segmentation fault",
    "Traceback (most recent call last)",
)


def _grep_error_lines(stdout: str, stderr: str, *, max_lines: int = 40) -> str:
    """Return a compact summary of error/failure lines from a build/run output.

    Looks across stdout+stderr for lines matching common error markers and
    returns them with a few lines of context above each match. Empty if no
    matches. This is shown to the agent at the top of the result so a
    truncated stdout never hides the real diagnostic.
    """
    combined: List[Tuple[str, str]] = []
    for label, blob in (("stdout", stdout or ""), ("stderr", stderr or "")):
        for ln in blob.splitlines():
            combined.append((label, ln))
    if not combined:
        return ""
    hits: List[int] = []
    for i, (_lbl, ln) in enumerate(combined):
        if any(p in ln for p in _ERR_PATTERNS):
            hits.append(i)
    if not hits:
        return ""
    # Collect each hit with 2 lines above it, and for a FATAL/Error line the
    # lines below it too: OpenFOAM prints its actual message under "FOAM FATAL
    # ERROR" and before "From function". Context above alone kept only the
    # banner -- on qwen_retest_20261005/slau_r5, 15 of 21 fatal errors reached
    # the agent without their message ("Arguments of max have different
    # dimensions" and the like). Dedupe & cap.
    keep: set = set()
    for i in hits:
        for j in range(max(0, i - 2), i + 1):
            keep.add(j)
        if "FATAL" in combined[i][1] or "Error" in combined[i][1]:
            for j in range(i + 1, min(len(combined), i + 7)):
                keep.add(j)
                if "From function" in combined[j][1]:
                    break
    sel = sorted(keep)[:max_lines]
    out_lines = [f"[{combined[i][0]}] {combined[i][1]}" for i in sel]
    if len(sorted(keep)) > max_lines:
        out_lines.append(f"… (+{len(sorted(keep)) - max_lines} more error/context lines elided)")
    return "\n".join(out_lines)


# Driver nodes every NVIDIA GPU needs, whichever GPUs are exposed.
_NVIDIA_SHARED_NODES = (
    "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset", "/dev/nvidia-caps",
)


def _nvidia_minor_by_bus() -> Dict[str, int]:
    """PCI bus id -> /dev/nvidiaN minor number, from the driver's own records.

    The minor is not the nvidia-smi index. On the three-A6000 host this was
    written on they run in opposite orders: GPU 0 is /dev/nvidia2 and GPU 2 is
    /dev/nvidia0, so binding /dev/nvidia<index> would expose the wrong cards.
    """
    import glob

    minors: Dict[str, int] = {}
    for info in glob.glob("/proc/driver/nvidia/gpus/*/information"):
        bus = Path(info).parent.name.lower()
        for line in Path(info).read_text(errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "Device Minor" and value.strip().isdigit():
                minors[bus] = int(value.strip())
    return minors


def _normalise_bus_id(bus: str) -> str:
    # nvidia-smi prints an 8-digit PCI domain (00000000:21:00.0); the driver's
    # /proc entries use 4 (0000:21:00.0).
    domain, _, rest = bus.strip().lower().partition(":")
    try:
        return f"{int(domain, 16):04x}:{rest}"
    except ValueError:
        return bus.strip().lower()


def _visible_gpu_minors(strict: bool = False) -> Optional[List[int]]:
    """Device minors of the GPUs CUDA_VISIBLE_DEVICES names, in CUDA order.

    None means no restriction could be worked out -- the variable is unset, or
    it names something this cannot map (a MIG slice, no nvidia-smi, no driver
    records) -- and the caller then exposes every GPU, as before. ``strict``:
    for a study exposed to solver code nobody reviewed, nvidia-smi is taken
    from the system's own folders, with a bare environment: PATH can hold a
    solver's folders put first, and a program of that name there would run
    here, on the host, before any sandbox.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not tokens:
        return []
    smi, smi_env = "nvidia-smi", None
    if strict:
        from cfd_langgraph.untrusted import LAUNCH_ENV

        smi = shutil.which("nvidia-smi", path="/usr/bin:/bin:/usr/local/bin:/usr/local/nvidia/bin") or ""
        smi_env = dict(LAUNCH_ENV)
    if not smi:
        return None
    try:
        listing = subprocess.run(
            [smi, "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True, env=smi_env,
        ).stdout
    except Exception:
        return None
    bus_by_id: Dict[str, str] = {}
    for row in listing.splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) == 3:
            bus_by_id[parts[0]] = bus_by_id[parts[1].lower()] = _normalise_bus_id(parts[2])
    minor_by_bus = _nvidia_minor_by_bus()
    minors: List[int] = []
    for token in tokens:
        if token.startswith("mig-"):
            return None
        bus = bus_by_id.get(token)
        if bus is None and token.startswith("gpu-"):
            matches = {b for k, b in bus_by_id.items() if k.startswith(token)}
            bus = matches.pop() if len(matches) == 1 else None
        if bus is None:
            break  # CUDA itself stops at the first id it cannot resolve
        if bus not in minor_by_bus:
            return None
        minors.append(minor_by_bus[bus])
    return minors


# Set to "1" by a process whose agent's shell must not reach the network:
# scripts/translate_case.py where the agent adds solvers, so a starter's
# translation cannot clone and build a missing solver outside the shelf's
# sandbox and checks (agent_solver_live run_20261206_2002 did).
SHELL_OFFLINE = "CFD_SCIENTIST_SHELL_OFFLINE"


def _network_args() -> List[str]:
    """bwrap arguments for the network: none (the host's), or its own empty
    network namespace when SHELL_OFFLINE is "1"."""
    return ["--unshare-net"] if os.environ.get(SHELL_OFFLINE, "").strip() == "1" else []


# The host's variables a strict shell keeps (strict_shell): search paths,
# OpenFOAM's and MPI's own, the locale and a few run settings; never keys,
# tokens or anything else of the host's.
_STRICT_KEEP = ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "LANG", "LANGUAGE", "TERM", "USER", "LOGNAME",
                "SHELL", "TZ", "HOME", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "MPLBACKEND",
                "PYVISTA_OFF_SCREEN", "CFD_SCIENTIST_INSIDE_STUDY", SHELL_OFFLINE)
_STRICT_PREFIXES = ("WM_", "FOAM_", "MPI_", "OPAL_", "OMPI_", "ParaView_", "LC_")


# Of those, the ones set inside as they are (the search paths are cut to the
# folders bound inside, and OpenFOAM's own come from its bashrc).
_STRICT_INSIDE = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MPLBACKEND", "PYVISTA_OFF_SCREEN",
                  "CFD_SCIENTIST_INSIDE_STUDY", SHELL_OFFLINE, "TERM", "TZ", "LANGUAGE")


def strict_shell(paths: Sequence[Optional[Path]]) -> Optional[Dict[str, Any]]:
    """For a shell on files of a study exposed to solver code nobody reviewed
    (cfd_langgraph.case_sandbox), which runs in a case's sandbox: the
    environment it starts from (the host's, cut to _STRICT_KEEP). None when
    ``paths`` need no such shell."""
    from cfd_langgraph import case_sandbox

    if not case_sandbox.needed(*paths):
        return None
    env = {k: v for k, v in os.environ.items() if k in _STRICT_KEEP or k.startswith(_STRICT_PREFIXES)}
    # A solver's folders, first inside the sandbox only (translate_case).
    for key, name in (("PATH", "CFD_SCIENTIST_SHELL_FIRST_PATH"),
                      ("LD_LIBRARY_PATH", "CFD_SCIENTIST_SHELL_FIRST_LIB")):
        if os.environ.get(name):
            env[key] = os.pathsep.join(v for v in (os.environ[name], env.get(key, "")) if v)
    return {"env": env}


def _accelerator_sandbox_args(strict: bool = False) -> List[str]:
    """bwrap arguments that give the sandbox this run's GPUs, and only those
    (``strict``: as _visible_gpu_minors').

    The sandbox mounts a fresh minimal /dev (bwrap --dev), which contains no GPU
    device nodes, so nothing a build agent ran could reach a GPU: measured
    inside the sandbox on a host with three RTX A6000s, torch reported
    cuda_available=False, 0 devices, "Can't initialize NVML" -- while the
    agent's own prompt, probed outside the sandbox, told it CUDA was available.
    Every candidate trained on CPU. Binding device nodes grants device access
    only; the read-only host, the single writable run directory and the PID
    namespace are unchanged.

    Binding EVERY GPU was the next problem. The run's CUDA_VISIBLE_DEVICES is
    only a default the agent can override, and on crm_codex_20260911_r4 a build
    agent launched `CUDA_VISIBLE_DEVICES=0 python model/train.py`: the study
    had GPUs 1 and 2, and seed 0 trained for half an hour on GPU 0, the card
    given to two other studies. So when CUDA_VISIBLE_DEVICES is set, only
    those GPUs' device nodes are bound, and inside the sandbox they are
    renumbered from 0 -- any index an agent picks lands on this run's GPUs or
    fails, never on someone else's.
    """
    import glob

    minors = _visible_gpu_minors(strict)
    args: List[str] = []
    if minors is None:
        nodes = sorted(glob.glob("/dev/nvidia*"))
    elif not minors:
        nodes = []
    else:
        nodes = [n for n in _NVIDIA_SHARED_NODES if os.path.exists(n)]
        nodes += [f"/dev/nvidia{m}" for m in minors if os.path.exists(f"/dev/nvidia{m}")]
        args += ["--setenv", "CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(len(minors)))]
    if os.path.exists("/dev/kfd"):
        nodes.append("/dev/kfd")
    for node in nodes:
        args += ["--dev-bind", node, node]
    return args


_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
# The repository folders that hold studies' outputs, named as manager/tools.py
# names them for its own file tools.
_REPO_STUDY_STORES = ("runs", "results", "submissions")


def _is_study_dir(d: Path) -> bool:
    return (d / "user_prompt.txt").is_file() or (d / "state.json").is_file()


def _withheld_mounts(
    run_dir: Path, starter_root: Optional[Path], keep: Sequence[Optional[Path]]
) -> List[str]:
    """Folders the build shell must not see: other studies' outputs and held-out data.

    The manager's file tools already refuse these (manager/tools.py,
    _withheld_dir). The build shell, though, mounts the whole filesystem
    read-only, so a folder those tools refuse was still one `cat` away. The same
    set is hidden here, each folder covered by an empty tmpfs: the repository's
    study stores and held-out folders, the starter folder's neighbours, and other
    studies beside this one. A folder holding something this study must see (its
    own study directory, its starter, OpenFOAM) is not hidden; its other
    subfolders are.
    """
    own = run_dir
    for d in (run_dir, *run_dir.parents):
        if _is_study_dir(d):
            own = d
            break
    kept = [own.resolve()] + [Path(k).resolve() for k in keep if k]

    def children(d: Path) -> List[Path]:
        try:
            return sorted(c for c in d.iterdir() if c.is_dir())
        except OSError:
            return []

    def within(p: Path, root: Path) -> bool:
        return p == root or root in p.parents

    repo = _REPO_ROOT.resolve()
    candidates = [
        c for c in children(repo)
        if c.name in _REPO_STUDY_STORES or c.name.lower().startswith("heldout")
    ]
    if starter_root is not None:
        parent = Path(starter_root).resolve().parent
        # Never when the starter sits in the repository or beside it: its
        # neighbours would then include the framework itself.
        if parent != repo and parent not in repo.parents and parent != Path(parent.anchor):
            candidates += children(parent)
    if _is_study_dir(own):
        candidates += [c for c in children(own.parent) if _is_study_dir(c)]

    masks: List[str] = []
    seen: set = set()

    def add(d: Path, depth: int = 0) -> None:
        d = d.resolve()
        if d in seen:
            return
        seen.add(d)
        if any(within(d, k) for k in kept):
            return
        if any(within(k, d) for k in kept):
            if depth < 4:
                for c in children(d):
                    add(c, depth + 1)
            return
        masks.append(str(d))

    for c in candidates:
        add(c)
    return masks


class Sandbox:
    """Bounded read / write / shell access tied to the run directory."""

    def __init__(
        self,
        *,
        run_dir: Path,
        starter_case: Path,
        wm_project_dir: Optional[Path],
        starter_root: Optional[Path] = None,
        max_read_bytes: int = 200_000,
        max_write_bytes: int = 200_000,
        bash_timeout: int = 600,
        max_bash_timeout: int = 14_400,
        cost_tokens: Optional[Sequence[str]] = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.starter_case = Path(starter_case).resolve()
        self.wm = Path(wm_project_dir).resolve() if wm_project_dir else None
        # The study's starter folder, readable in full. Without it read_file
        # allowed only the baseline result directory that `starter_case` points
        # at, so TASK.md, data/README.md and the study's own scorer -- the files
        # the task tells the agent to read -- came back "read denied" while
        # `cat` on the same path worked, the host being read-only-mounted
        # anyway. Measured 2026-09-12: 50 such refusals on crm_codex_20260911_r4
        # and 12 on malmo_gemma_20260911, every one worked around with cat.
        self.starter_root = Path(starter_root).resolve() if starter_root else None
        self.max_read_bytes = max_read_bytes
        self.max_write_bytes = max_write_bytes
        self.bash_timeout = bash_timeout
        # A command may ask for longer than the default when it genuinely needs
        # it. Training a model is not a ten-minute job: on
        # malmo_gemma_20260911 a ten-seed training loop was cut at 600s five
        # turns in a row, and because a cut command was never actually stopped,
        # every retry left another training run going. The agent names the time
        # it needs (after timing one epoch or seed); this is the ceiling, and
        # ``deadline`` trims it to the candidate's own wall-clock fence.
        self.max_bash_timeout = max(int(bash_timeout), int(max_bash_timeout))
        self.deadline: Optional[float] = None
        # Real solver launches this candidate has made — the measured cost the
        # search charges it: a line per launch in this log, written by the
        # solver wrappers on the sandbox's PATH (_solver_shim_dir).
        self.launch_log = self.run_dir / "agentic_solver_launches.log"
        # Time this candidate's solver runs spent queued for a machine slot
        # (see _SOLVER_SHIM); it is not the candidate's time and is given back.
        self.wait_log = self.run_dir / "agentic_solver_waits.log"
        self.wait_credit_cap: Optional[float] = None
        # The credit kept, and the log neither read nor written again, once
        # this folder's commands run in the strict shell: they can put a pipe
        # or a link to a host file in the log's place, and their solvers queue
        # for no slot (the slots are not shown to them).
        self._wait_credit_kept: Optional[float] = None
        from cfd_langgraph import case_sandbox as _cs

        # Before anything a sandboxed command left here is read: the launches
        # a crash left unfinished are finished (case_sandbox).
        if _cs.needed(self.run_dir) and _cs.recover():
            self._strict_unsafe = ("refused: folders an earlier sandboxed run wrote could not be "
                                   "made safe; nothing more runs here until they are")
        self._launches_before = self._launch_count()
        # Per-path write counter for the perfectionism-stall circuit-breaker.
        # Generic across topics — any file written more than
        # MAX_WRITES_PER_PATH times in a single session triggers a reject
        # with progress-nudge guidance, forcing the agent to advance.
        self._writes_per_path: Dict[str, int] = {}
        self.MAX_WRITES_PER_PATH = 3
        # The same circuit-breaker for shell commands. The write counter
        # above only sees write_file, so an agent that writes through the
        # shell instead loops unchecked: on malmo_gemma_20260911 one
        # `cat <<EOF > train_v2.py` was sent 15 times, another version 7,
        # another 4, never run and never checked, until the turn cap.
        self._bash_repeats: Dict[str, Dict[str, Any]] = {}
        self._last_bash_key = ""
        self.MAX_IDENTICAL_BASH_RESULTS = 3
        # Each command's last result and the state of the run directory it
        # left. A command asked for again with nothing changed since is
        # answered from here, whatever ran in between: a back-to-back count
        # alone let qwen_retest_20261005/slau_r7 alternate two field dumps for
        # 35 turns. Callers read last_call_repeated / last_call_changed.
        self._bash_seen: Dict[str, Dict[str, Any]] = {}
        self._reads_seen: Dict[str, Tuple[int, int]] = {}
        self.last_call_repeated = False
        self.last_call_changed = False
        # Test-set targets this study withholds from candidates: copies holding only
        # the legal input fields are mounted over the originals, and files that
        # cannot be split are hidden (cfd_langgraph.withheld_data).
        from cfd_langgraph import case_sandbox as _case_sandbox
        from cfd_langgraph.withheld_data import find_manifest, load_manifest

        # In a study exposed to solver code nobody reviewed, the commands here
        # may write anything in the run directory: a manifest there is not
        # the framework's (it could name a home folder to show again), and
        # what any manifest says may only hide, never show more.
        # (The same inputs the shell's choice weighs: strict_shell.)
        exposed = _case_sandbox.needed(self.run_dir, self.starter_root, self.starter_case)
        self._exposed = exposed
        if exposed:
            self._wait_credit_kept = 0.0
        found = find_manifest(self.run_dir, outside=self.run_dir if exposed else None)
        self._withheld = load_manifest(found)
        self._withheld_home: Optional[Path] = Path(found).resolve().parent if exposed and found else None
        if exposed:
            self._withheld = self._only_hiding(self._withheld, found)
        # The executables whose launches are the measured cost in this study.
        # Defaults to the OpenFOAM flow solvers; a study whose candidates are
        # trained rather than solved names its own, so the budget still
        # measures the expensive step rather than counting nothing.
        self._cost_names: Tuple[str, ...] = tuple(cost_tokens) if cost_tokens else _SOLVER_NAMES

    # ---- path checks
    def _is_under(self, p: Path, root: Path) -> bool:
        try:
            p.resolve().relative_to(root)
            return True
        except Exception:
            return False

    def _read_allowed(self, p: Path) -> Tuple[bool, str]:
        rp = p.resolve()
        if self._is_under(rp, self.run_dir):
            return True, "run_dir"
        if self._is_under(rp, self.starter_case):
            return True, "starter_case"
        if self.starter_root and self._is_under(rp, self.starter_root):
            return True, "starter_root"
        if self.wm and self._is_under(rp, self.wm):
            return True, "wm_project"
        # Allow common OpenFOAM-related read locations
        for system_root in ("/usr/include", "/etc"):
            if self._is_under(rp, Path(system_root)):
                return True, system_root
        return False, ""

    def _write_allowed(self, p: Path) -> Tuple[bool, str]:
        rp = p.resolve()
        # Block edits inside starter_case (read-only) and $WM_PROJECT_DIR.
        if self._is_under(rp, self.starter_case):
            return False, "starter_case is read-only"
        if self.wm and self._is_under(rp, self.wm):
            return False, "$WM_PROJECT_DIR is read-only"
        if self._is_under(rp, self.run_dir):
            return True, "run_dir"
        return False, "outside run_dir"

    # ---- tool: read_file
    # One page is what one turn of the transcript can hold. A read larger than
    # that used to reach the agent as its first and last 3000 characters with
    # the middle removed, while the result still said truncated=false.
    # Measured on ph_glm_20260910e: the agent read a 10KB model source, said
    # "the previous read was truncated in the middle", and re-read it to no
    # effect. Long files are served in pages instead, each one stating where it
    # stops and where the next begins.
    READ_PAGE_CHARS = 6000
    MAX_PAGEABLE_FILE_BYTES = 20_000_000

    def read_file(self, path: str, max_bytes: Optional[int] = None,
                  start: Optional[int] = None) -> Dict[str, Any]:
        p = Path(path).expanduser()
        ok, why = self._read_allowed(p)
        if not ok:
            return {"ok": False, "error": f"read denied: {p} (must be inside run_dir / the starter folder / WM_PROJECT_DIR)"}
        entries = self._withheld.get("entries") or []
        rp = p.resolve()
        # The same answer the shell's mounts give (run_bash): replacements and
        # hidden paths apply in order, a later one covering an earlier one --
        # a folder hidden after files inside it were replaced hides them too --
        # and folders shown again (reveal) apply last, as the originals.
        effect: Optional[Dict[str, Any]] = None
        for entry in entries:
            held = Path(entry["path"])
            action = entry.get("action")
            if action == "replace" and rp == held:
                effect = entry
            elif action == "hide" and (rp == held or (entry.get("is_dir") and held in rp.parents)):
                effect = entry
        revealed = any(entry.get("action") == "reveal"
                       and (rp == Path(entry["path"]) or Path(entry["path"]) in rp.parents)
                       and self._reveal_ok(entry["path"])
                       for entry in entries)
        if effect is not None and not revealed:
            if effect.get("action") == "replace" and self._replacement_ok(effect.get("source")):
                p = Path(effect["source"])
            else:
                return {"ok": False, "error": (
                    f"withheld: {effect['path']} holds target values of an evaluation set, which "
                    "candidates never see. The framework scores your predictions after you finish.")}
        if not p.is_file():
            return {"ok": False, "error": f"not a file: {p}"}
        try:
            size = p.stat().st_size
        except OSError as exc:
            return {"ok": False, "error": f"stat failed: {exc}"}
        if size > self.MAX_PAGEABLE_FILE_BYTES:
            return {"ok": False, "error": (
                f"file is {size} bytes, too large to page through; use run_bash "
                "(head, tail, sed -n, grep) to read the part you need")}
        try:
            text = p.read_bytes().decode("utf-8", errors="replace")
        except Exception as exc:
            return {"ok": False, "error": f"read failed: {exc}"}
        total = len(text)
        try:
            begin = max(0, int(start or 0))
        except (TypeError, ValueError):
            begin = 0
        begin = min(begin, total)
        try:
            page = int(max_bytes) if max_bytes else self.READ_PAGE_CHARS
        except (TypeError, ValueError):
            page = self.READ_PAGE_CHARS
        page = max(1, min(page, self.READ_PAGE_CHARS))
        end = min(total, begin + page)
        if end < total:
            # Break after a newline so no line is split across pages.
            cut = text.rfind("\n", begin, end)
            if cut >= begin:
                end = cut + 1
        truncated = end < total
        result: Dict[str, Any] = {
            "ok": True, "path": str(p.resolve()), "content": text[begin:end],
            "size": size, "total_chars": total, "start": begin, "end": end,
            "truncated": truncated, "next_start": end if truncated else None,
        }
        if truncated:
            result["note"] = (f"showing characters {begin}-{end} of {total}; call read_file "
                              f"again with start={end} for the next page")
        self.last_call_changed = False
        read_key = f"{p.resolve()}|{begin}|{page}"
        try:
            signature = (size, p.stat().st_mtime_ns)
        except OSError:
            signature = (size, 0)
        self.last_call_repeated = self._reads_seen.get(read_key) == signature
        self._reads_seen[read_key] = signature
        if self.last_call_repeated:
            result["unchanged"] = ("You have read this exact part of this file before and it has not "
                                   "changed since. Decide from what it says.")
        return result

    # ---- tool: write_file
    def write_file(self, path: str, content: str, *, mode: str = "w") -> Dict[str, Any]:
        p = Path(path).expanduser()
        ok, why = self._write_allowed(p)
        if not ok:
            return {"ok": False, "error": f"write denied: {p} ({why})"}
        # A written file can change what any command returns.
        self._bash_repeats.clear()
        self._last_bash_key = ""
        self.last_call_repeated = False
        self.last_call_changed = True
        if mode not in ("w", "a"):
            return {"ok": False, "error": f"unsupported mode: {mode}"}

        # Perfectionism-stall circuit-breaker. If this exact path has been
        # written `MAX_WRITES_PER_PATH` times already AND the new content
        # is byte-identical to what's on disk, refuse the write and tell
        # the agent to advance. Generic across any code-mod task; the
        # advance guidance is family-agnostic.
        rp = str(p.resolve())
        prior = self._writes_per_path.get(rp, 0)
        existing_content = ""
        if p.is_file():
            try:
                existing_content = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                existing_content = ""
        if mode == "w" and prior >= self.MAX_WRITES_PER_PATH:
            if existing_content == content:
                return {
                    "ok": False,
                    "error": (
                        f"refused: {rp} has already been written {prior} times in this "
                        f"session and the new content is identical to what is on disk. "
                        f"This file is FINAL — do not write to it again. "
                        f"ADVANCE: write the next file your task needs, or run what "
                        f"you already have and let its output decide the next edit. "
                        f"Track which step of the work you are on."
                    ),
                }
            else:
                # Allow the write but warn the agent it's iterating too much.
                pass
        if len(content.encode("utf-8")) > self.max_write_bytes * 4:
            return {"ok": False, "error": f"content too large (>{self.max_write_bytes*4} bytes)"}
        # Missing parent folders are created. The brief names folders the agent
        # is expected to write into, and a write into one that did not exist
        # yet failed and threw the content away -- on
        # malmo_qwen38flash_openrouter_20260913, an 18k-token script.
        p.parent.mkdir(parents=True, exist_ok=True)
        if mode == "w":
            p.write_text(content, encoding="utf-8")
        else:
            with p.open("a", encoding="utf-8") as fh:
                fh.write(content)
        self._writes_per_path[rp] = prior + 1
        warning = ""
        if mode == "w" and self._writes_per_path[rp] >= self.MAX_WRITES_PER_PATH:
            warning = (
                f"WARNING: you have now written {self._writes_per_path[rp]} times to "
                f"this same path. Further byte-identical writes will be REFUSED. "
                f"Move on to the next workflow step instead of re-editing this file."
            )
        out = {"ok": True, "path": rp, "bytes_written": len(content),
               "writes_to_this_path_so_far": self._writes_per_path[rp]}
        if warning:
            out["warning"] = warning
        return out

    def _launch_count(self) -> int:
        # The run directory's commands may have left a pipe by this name: it
        # is never waited on; in an exposed study a link by this name is not
        # followed either (elsewhere a linked log still counts).
        flags = os.O_RDONLY | os.O_NONBLOCK | (os.O_NOFOLLOW if getattr(self, "_exposed", False) else 0)
        try:
            fd = os.open(self.launch_log, flags)
        except OSError:
            return 0
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return 0
            return sum(1 for _ in f)

    def _replacement_ok(self, path: Any) -> bool:
        """Whether a manifest's replacement file may be read or shown now: in
        an exposed study, a regular file (not a link) in the manifest's own
        folder, checked again at each use (it could have been swapped since
        the manifest was read); elsewhere, always."""
        home = self._withheld_home
        if home is None:
            return True
        try:
            if not path or not stat.S_ISREG(os.lstat(str(path)).st_mode):
                return False
            real = Path(os.path.realpath(str(path)))
        except (OSError, ValueError):
            return False
        return real == home or home in real.parents

    def _reveal_ok(self, path: Any) -> bool:
        """Whether a folder the manifest shows again may be shown now: in an
        exposed study only inside the starter folders this sandbox reads
        anyway, checked again at each use; elsewhere, always."""
        if self._withheld_home is None:
            return True
        readable = [r.resolve() for r in (self.starter_case, self.starter_root) if r is not None]
        try:
            real = Path(os.path.realpath(str(path)))
        except (OSError, ValueError):
            return False
        return any(real == r or r in real.parents for r in readable)

    def _empty_file(self) -> str:
        """The manifest's empty stand-in while still a plain file of its
        folder, else /dev/null."""
        empty = self._withheld.get("empty_file")
        return str(empty) if empty and self._replacement_ok(empty) else "/dev/null"

    def _only_hiding(self, manifest: Dict[str, Any], where: Optional[str]) -> Dict[str, Any]:
        """A withholding manifest kept to what can only hide: a folder shown
        again only inside the starter folders this sandbox reads anyway; a
        replacement only from a regular file (not a link) in the manifest's
        own folder, else the original is hidden instead; the empty stand-in
        likewise, else /dev/null."""
        if not manifest or not where:
            return manifest
        plain = self._replacement_ok
        entries: List[Dict[str, Any]] = []
        for entry in manifest.get("entries") or []:
            if not isinstance(entry, dict) or not entry.get("path") or not os.path.isabs(str(entry["path"])):
                continue
            action = entry.get("action")
            if action == "reveal":
                if self._reveal_ok(entry["path"]):
                    entries.append(entry)
            elif action == "replace" and plain(entry.get("source")):
                entries.append(entry)
            else:
                entries.append({**entry, "action": "hide"})
        empty = manifest.get("empty_file")
        return {**manifest, "entries": entries, "empty_file": empty if plain(empty) else "/dev/null"}

    @property
    def solver_invocations(self) -> int:
        """Solver launches made through this sandbox, failed ones too: each
        start of a flow solver (_SOLVER_NAMES) logs a line before it runs,
        whether started by a command, an Allrun or the agent's own script.
        Counted from the command text, every `tail log.pimpleFoam` was a
        launch and a fit script's forty solves were none; a 2-D cylinder
        study stopped at "502 of 500 runs" with at least 116 solver logs on
        disk (cylinder_dev_r3)."""
        return max(0, self._launch_count() - self._launches_before)

    def solver_refusal(self) -> str:
        """Why an outside limit refused or stopped a solver run, or "".

        A host-side run budget can be smaller than the search's own count
        (solver_runs_left). Its refusal went to the solver's stderr, which
        the agent had sent to a log file: it saw rc 97 beside
        solver_runs_left 139, took the launcher for broken and ran the real
        binary directly (search_ablation T0_s1, 2026-11-14). The launcher
        writes the reason to <launch log>.refused instead. In a study
        exposed to solver code nobody reviewed, read without following a
        link and only from a regular file, at most 64 KB: a command in the
        run directory can replace it."""
        import stat as stat_mod

        from cfd_langgraph import case_sandbox

        if not case_sandbox.needed(self.run_dir):
            try:
                return Path(str(self.launch_log) + ".refused").read_text().strip()
            except OSError:
                return ""
        try:
            fd = os.open(str(self.launch_log) + ".refused", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return ""
        try:
            if not stat_mod.S_ISREG(os.fstat(fd).st_mode):
                return ""
            return os.read(fd, 65536).decode("utf-8", errors="replace").strip()
        except OSError:
            return ""
        finally:
            os.close(fd)

    def _strict_finish(self, token: Optional[Dict[str, Any]]) -> str:
        """After a command of the strict shell (strict_shell), the run
        directory made safe for the tools of this agent that read and write
        it on the host (cfd_langgraph.case_sandbox.finish): links that lead
        out of it or nowhere, pipes and other special files removed. Returns
        a note of what was removed ('' if nothing). When it cannot be made
        safe, no further command runs."""
        if token is None:
            return ""
        from cfd_langgraph import case_sandbox

        try:
            removed = case_sandbox.finish(token)
        except case_sandbox.Untidy as exc:
            self._strict_unsafe = (f"refused: the run directory could not be made safe after the last "
                                   f"command ({exc}); no further command runs in it")
            return "[harness] " + self._strict_unsafe
        if not removed:
            return ""
        return ("[harness] Removed after the command, as the sandbox requires: "
                + "; ".join(removed[:20]) + (f"; and {len(removed) - 20} more" if len(removed) > 20 else ""))

    def _plain_shell(self, bwrap: str, hidden: List[str], accelerators: List[str], cwd_p: Path,
                     full: str) -> List[str]:
        """The shell's bubblewrap command line outside a study exposed to
        solver code nobody reviewed: the host read-only, ``hidden`` masked,
        the run directory writable, ``accelerators`` (the run's GPUs)."""
        sandbox_cmd = [
            bwrap,
            "--die-with-parent",
            "--new-session",
            # Own PID namespace, so nothing this command starts can outlive it.
            #
            # Without it --die-with-parent bounds only the bwrap process, and a
            # `nohup ... &` inside the shell escapes onto the host and keeps
            # running. Measured on run closure_20260826_codex:
            # crossgrad_ksource_solver_fit backgrounded its optimiser, the
            # agent was killed at the wall clock 0.9 hours in, and the orphan
            # ran a further 5.7 hours -- finishing 16 of the 32 objective
            # evaluations it needed and writing them to a ledger nobody was
            # left to read. Under a PID namespace, bwrap's init exiting takes
            # every descendant with it, so the work either completes inside the
            # call that started it or does not happen at all. That is a
            # lifecycle guarantee rather than a check on what the command says,
            # so it cannot be worked around by phrasing the command differently.
            "--unshare-pid",
            "--ro-bind", "/", "/",
        ]
        sandbox_cmd += hidden
        try:
            self.run_dir.relative_to(Path("/tmp"))
            run_is_under_tmp = True
        except ValueError:
            run_is_under_tmp = False
        if not run_is_under_tmp:
            sandbox_cmd += ["--tmpfs", "/tmp"]
        # Credentials stay out of the build shell: with the NERSC key a script
        # could reach Perlmutter around the hpc_* tools and their limits.
        for cred in (".superfacility", ".superfacility_old", ".ssh", ".aws"):
            cred_dir = Path.home() / cred
            if cred_dir.is_dir():
                sandbox_cmd += ["--tmpfs", str(cred_dir.resolve())]
        sandbox_cmd += [
            "--bind", str(self.run_dir), str(self.run_dir),
            "--proc", "/proc",
            "--dev", "/dev",
        ]
        sandbox_cmd += accelerators
        sandbox_cmd += _network_args()
        sandbox_cmd += [
            "--chdir", str(cwd_p),
            "bash", "-lc", full,
        ]
        return sandbox_cmd

    def _run_dir_state(self) -> str:
        """Every file under the run directory by path, size and modification
        time, hashed: two equal values mean nothing there changed in between.
        The harness's own log and status files are left out."""
        import hashlib

        digest = hashlib.md5()
        top = str(self.run_dir)
        for root, dirs, files in os.walk(top):
            dirs.sort()
            for name in sorted(files):
                if root == top and name.startswith("agentic_"):
                    continue
                path = os.path.join(root, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                digest.update(f"{path}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8", "replace"))
        return digest.hexdigest()

    def _note_bash_result(self, key: str, result: Dict[str, Any]) -> None:
        """Count how often a command came back with the very same result.

        A command re-run after the script it runs was edited returns something
        different, which resets the count, so only a loop that changes nothing
        is counted.
        """
        import hashlib

        signature = hashlib.md5(
            f"{result.get('rc')}|{result.get('timeout')}|{result.get('stdout', '')}|"
            f"{result.get('stderr', '')}".encode("utf-8", "replace")
        ).hexdigest()
        seen = self._bash_repeats.get(key)
        if seen and seen.get("signature") == signature:
            seen["count"] = int(seen.get("count", 1)) + 1
            seen["rc"] = result.get("rc")
        else:
            self._bash_repeats[key] = {"signature": signature, "count": 1, "rc": result.get("rc")}

    def slot_wait_credit(self) -> float:
        """Seconds this candidate's runs have spent waiting for a machine
        slot, overlaps merged, capped at ``wait_credit_cap``. A wall-clock
        fence that counted the queue would fail a candidate for the machine
        being busy: on closure_codex_sol_high_20261130 that is how nine
        hours passed with nothing scored."""
        if self._wait_credit_kept is not None:
            return self._wait_credit_kept
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("_cfd_machine_slots", _MACHINE_SLOTS_SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            credit = float(module.wait_seconds(self.wait_log))
        except Exception:
            return 0.0
        if self.wait_credit_cap is not None:
            credit = min(credit, float(self.wait_credit_cap))
        return credit

    def _close_open_waits(self) -> None:
        if self._wait_credit_kept is not None:
            return
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("_cfd_machine_slots", _MACHINE_SLOTS_SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            module.close_open_waits(self.wait_log)
        except Exception:
            pass

    def _bash_ceiling(self) -> int:
        """Longest a single command may run, trimmed by the candidate's own
        wall-clock fence when it has one: no command may outlive the candidate."""
        ceiling = int(self.max_bash_timeout)
        if self.deadline is not None:
            ceiling = min(ceiling, max(1, int(self.deadline + self.slot_wait_credit() - time.time())))
        return max(1, ceiling)

    def _bash_allowance(self, requested: Optional[int]) -> int:
        """What this command actually gets: what it asked for, or the default,
        bounded by the ceiling."""
        try:
            asked = int(requested) if requested else 0
        except (TypeError, ValueError):
            asked = 0
        allowance = asked if asked > 0 else int(self.bash_timeout)
        return max(1, min(allowance, self._bash_ceiling()))

    @staticmethod
    def _kill_process_group(proc: Any) -> None:
        """Stop the command and everything it started."""
        import signal

        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                return
            try:
                proc.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                continue

    # ---- tool: run_bash
    def run_bash(self, cmd: str, cwd: Optional[str] = None, timeout: Optional[int] = None) -> Dict[str, Any]:
        # A cwd check alone is not a filesystem sandbox: a shell command can
        # still redirect to the OpenFOAM installation or point wmake's LIB at
        # $FOAM_USER_LIBBIN. Run inside a mount namespace where the host is
        # read-only and only this candidate's run_dir is writable.
        cwd_p = Path(cwd).expanduser().resolve() if cwd else self.run_dir
        if not self._is_under(cwd_p, self.run_dir):
            return {"ok": False, "error": f"cwd must be inside the run directory {self.run_dir}; got {cwd_p}"}
        if not cwd_p.is_dir():
            return {"ok": False, "error": f"cwd does not exist: {cwd_p}"}
        if not isinstance(cmd, str) or not cmd.strip():
            return {"ok": False, "error": "empty command"}
        self.last_call_repeated = False
        self.last_call_changed = False
        seen_key = f"{cmd.strip()}|{cwd_p}|{timeout}"
        state_before = self._run_dir_state()
        seen = self._bash_seen.get(seen_key)
        if seen and seen["state"] == state_before:
            # Nothing it could read has changed since it last ran, so running it
            # again returns the same thing.
            seen["times"] += 1
            self.last_call_repeated = True
            return {
                **seen["result"],
                "not_rerun": (
                    f"Not run again: this exact command has been asked for {seen['times']} times and "
                    "nothing in the run directory has changed since it last ran, so the output above "
                    "is from that run. Running it again cannot show anything new. Change something, "
                    "or decide from what you already have."
                ),
            }
        repeat_key = cmd.strip()
        # Only back-to-back repeats count: another command since (a rebuild,
        # say) may have changed what this one returns. On
        # qwen_retest_20261005/slau_r5, 23 commands were refused although the
        # agent had rebuilt or rewritten what they ran since their last run.
        if repeat_key != self._last_bash_key:
            self._bash_repeats.pop(repeat_key, None)
        self._last_bash_key = repeat_key
        seen = self._bash_repeats.get(repeat_key)
        if seen and int(seen.get("count", 0)) >= self.MAX_IDENTICAL_BASH_RESULTS:
            return {
                "ok": False,
                "error": (
                    f"refused: this exact command has already run {seen['count']} times in "
                    f"this session and returned the same result every time (rc={seen.get('rc')}). "
                    "Running it again changes nothing. Look at what it produced — read the "
                    "file it wrote, run that file, or read the output you already have — and "
                    "then do something different."
                ),
                "repeat_count": seen["count"],
                "last_rc": seen.get("rc"),
            }
        # Ensure OpenFOAM env is sourced (so wmake works) — find a bashrc.
        from cfd_langgraph.openfoam_version import find_installation

        install = find_installation(str(self.wm) if self.wm else "")
        bashrc = str(Path(install) / "etc" / "bashrc") if install else None
        # Coefficients set under <model>Coeffs go also where the model reads
        # them, before anything this command launches can read the file (see
        # cfd_langgraph.coeff_check; the solver wrapper repeats it for serial
        # launches a script makes after editing the file).
        coeff_note = ""
        try:
            from cfd_langgraph import coeff_check

            copied = []
            for case in coeff_check.case_dirs_under(self.run_dir):
                copied += [f"{case.name}: {line}" for line in coeff_check.mirror_model_coeffs(case, bashrc)]
            if copied:
                coeff_note = (
                    "Before this command ran, coefficients set under the model's Coeffs block in "
                    "constant/momentumTransport were copied to the levels this OpenFOAM model reads "
                    "them from (kOmegaSSTLM and models built on it read the RAS dictionary itself, "
                    "so values under <model>Coeffs alone are ignored): " + "; ".join(copied[:12]))
        except Exception:  # noqa: BLE001
            coeff_note = ""
        prefix = f". \"{bashrc}\" >/dev/null 2>&1 && " if bashrc else ""
        # Validated third-party solvers on the shelf (cfd_langgraph.solver_shelf)
        # go on PATH / LD_LIBRARY_PATH after the bashrc, which would reset them.
        if install:
            from cfd_langgraph.openfoam_version import get_profile
            from cfd_langgraph.solver_shelf import shell_exports

            exports = shell_exports(get_profile(str(install)))
            if exports:
                prefix += f"{exports} && "
        # `bash -lc` runs the user's login profile, which put another conda
        # install's python first on PATH: a bare `python` in the sandbox ran
        # Python 3.10 with torch 2.11 while the brief listed 3.12 with torch 2.13
        # (malmo_qwen38flash_openrouter_20260913). A folder holding only
        # python/python3 links to this interpreter goes first instead, so no
        # other tool on PATH is shadowed.
        shim = _interpreter_shim_dir()
        # The solver wrappers first: each launch is logged, then the real
        # solver runs (Sandbox.solver_invocations).
        shim = ":".join(d for d in (_solver_shim_dir(self._cost_names), shim) if d)
        launches = (f"export CFD_SOLVER_LAUNCH_LOG=\"{self.launch_log}\" "
                    f"CFD_SOLVER_WAIT_LOG=\"{self.wait_log}\" && {_thread_cap_exports()} && ")
        full = (f"{prefix}{launches}export PATH=\"{shim}:$PATH\" && {cmd}" if shim
                else f"{prefix}{launches}{cmd}")
        bwrap = shutil.which("bwrap")
        if not bwrap:
            return {
                "ok": False,
                "error": (
                    "bubblewrap is required for code-mod shell isolation; "
                    "refusing to run an unrestricted shell"
                ),
            }
        # On files of a study exposed to solver code nobody reviewed, the
        # shell is strict (strict_shell): it runs in a case's sandbox
        # (cfd_langgraph.case_sandbox), the run directory its case.
        strict = strict_shell((self.run_dir, self.starter_root, self.starter_case))
        # What is hidden from the shell (other studies' outputs, held-out
        # data) and the GPUs it is given, in either shell.
        hidden: List[str] = []
        for masked in _withheld_mounts(
            self.run_dir, self.starter_root, (self.starter_case, self.starter_root, self.wm)
        ):
            hidden += ["--tmpfs", masked]
        entries = self._withheld.get("entries") or []
        for entry in entries:
            if entry.get("action") == "replace":
                # Shown only while still a plain file of the manifest's (else hidden).
                shown = entry["source"] if self._replacement_ok(entry.get("source")) else self._empty_file()
                hidden += ["--ro-bind", shown, entry["path"]]
            elif entry.get("action") == "reveal":
                continue
            elif entry.get("is_dir"):
                hidden += ["--tmpfs", entry["path"]]
            else:
                hidden += ["--ro-bind", self._empty_file(), entry["path"]]
        # Training samples' own folders inside a hidden folder, shown again
        # after it is hidden (a raw dataset holding train and test side by side).
        for entry in entries:
            if entry.get("action") == "reveal" and self._reveal_ok(entry["path"]):
                hidden += ["--ro-bind", entry["path"], entry["path"]]
        accelerators = _accelerator_sandbox_args(strict is not None)
        strict_token: Optional[Dict[str, Any]] = None
        launch_env: Optional[Dict[str, str]] = None
        if strict is not None:
            from cfd_langgraph import case_sandbox, untrusted

            if getattr(self, "_strict_unsafe", ""):
                return {"ok": False, "error": self._strict_unsafe}
            if self._wait_credit_kept is None:   # exposed since this agent started
                self._wait_credit_kept = self.slot_wait_credit()
            # Only the folders it needs are visible (the system, OpenFOAM,
            # the shelf, Python, this repository, the starter), not the
            # host's root: no /run sockets, no /etc/environment. bubblewrap
            # starts by its fixed path with a bare environment; the records
            # of the run directory stay read-only; a crash is made good by
            # the next launch (the sandbox's journal).
            extra = list(hidden)
            inside_env = {k: strict["env"][k] for k in _STRICT_INSIDE if strict["env"].get(k)}
            i = 0
            while i < len(accelerators):
                if accelerators[i] == "--setenv":
                    inside_env[accelerators[i + 1]] = accelerators[i + 2]
                    i += 3
                else:
                    extra.append(accelerators[i])
                    i += 1
            readable = [Path(p) for p in (self.starter_root, self.starter_case, self.wm,
                                          *[d for d in shim.split(":") if d]) if p and Path(p).exists()]
            keep = [p for p in (self.run_dir / "agentic_trajectory.log",) if os.path.lexists(p)]
            try:
                sandbox_cmd, launch_env, strict_token = case_sandbox.prepare(
                    ["bash", "-lc", full], cwd_p, strict["env"], case=self.run_dir,
                    ro=[*readable, *case_sandbox.repo_ro()], keep_ro=keep, openfoam=str(install or ""),
                    extra=extra, extra_env=inside_env)
            except (case_sandbox.Refused, untrusted.Unavailable) as exc:
                return {"ok": False, "error": f"refused: {exc}"}
        else:
            sandbox_cmd = self._plain_shell(bwrap, hidden, accelerators, cwd_p, full)
        t = self._bash_allowance(timeout)
        # Said up front when the allowance is cut, not discovered at the kill:
        # an agent that asked for 6500 s and silently got 4816 s planned the
        # whole run against the wrong number (airfrans_codex_20260913).
        trimmed_note = ""
        try:
            asked = int(timeout) if timeout else 0
        except (TypeError, ValueError):
            asked = 0
        if asked > t:
            trimmed_note = (
                f"You asked for {asked}s; this command was given {t}s, the most any "
                "command may run right now"
                + (" (the time this candidate has left)." if self.deadline is not None else ".")
            )
        # Its own process group, so a timed-out command can actually be
        # stopped. subprocess.run's timeout kills the bwrap process it started
        # and returns, which left the real work running: on
        # malmo_gemma_20260911 five cut-off training loops carried on in the
        # background while the agent retried the same command five times.
        try:
            proc = subprocess.Popen(
                sandbox_cmd,
                env=launch_env,
                text=True,
                # Replaced, not raised: a command whose output was cut mid-character
                # (`head -c`) or held non-UTF-8 bytes used to raise
                # UnicodeDecodeError, and the agent got no output at all.
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except BaseException:
            # Its sandbox made good now, not left for a later launch.
            self._strict_finish(strict_token)
            raise
        credit_at_start = self.slot_wait_credit()
        launched = time.time()
        out = err = None
        timed_out_now = False
        try:
            while True:
                # Time queued for a machine slot during this command is added
                # back, so a solver waiting its turn is not killed for waiting.
                remaining = launched + t + (self.slot_wait_credit() - credit_at_start) - time.time()
                if remaining <= 0:
                    timed_out_now = True
                    break
                try:
                    out, err = proc.communicate(timeout=min(remaining, 60.0))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            # Stopped from outside (an interrupt): its sandbox made good now.
            self._kill_process_group(proc)
            self._strict_finish(strict_token)
            raise
        if timed_out_now:
            self._kill_process_group(proc)
            tout, terr = proc.communicate()
            self._close_open_waits()
            tidied = self._strict_finish(strict_token)
            if tidied:
                terr = (terr or "") + "\n" + tidied
            ceiling = self._bash_ceiling()
            note = (
                f"Stopped after {t}s, the time this command was allowed, and "
                "everything it started was stopped with it. If the work needs "
                f"longer, pass timeout on the next call — up to {ceiling}s — and "
                "time one epoch or one seed in a short call first, so the number "
                "you ask for fits the whole command."
            )
            timed_out = {
                "ok": True,
                "rc": -1,
                "error_summary": _grep_error_lines(tout, terr) or note,
                "note": note,
                "timeout_s": t,
                "max_timeout_s": ceiling,
                "stdout": (tout or "")[-16000:],
                "stderr": (terr or "")[-16000:],
                "timeout": True,
                "cwd": str(cwd_p),
            }
            if trimmed_note:
                timed_out["timeout_note"] = trimmed_note
            self._note_bash_result(repeat_key, timed_out)
            self.last_call_changed = self._run_dir_state() != state_before
            return timed_out
        self._close_open_waits()
        out = out or ""
        err = err or ""
        tidied = self._strict_finish(strict_token)
        if tidied:
            err += "\n" + tidied
        result = {
            "ok": True,
            "rc": int(proc.returncode),
            "error_summary": _grep_error_lines(out, err),
            "stdout": out[-16000:],
            "stderr": err[-16000:],
            "timeout": False,
            "cwd": str(cwd_p),
        }
        if trimmed_note:
            result["timeout_note"] = trimmed_note
        if coeff_note:
            result["coefficients_note"] = coeff_note
        self._note_bash_result(repeat_key, result)
        state_after = self._run_dir_state()
        self.last_call_changed = state_after != state_before
        self._bash_seen[seen_key] = {"state": state_after, "result": dict(result), "times": 1}
        return result


# ---------------------------------------------------------------------------
# prompt + tool-call protocol
# ---------------------------------------------------------------------------

_TOOLS_SPEC = """You have four tools. Each turn, output ONE JSON object naming a tool to call.
Do not output anything outside the JSON object. Do not use markdown fences.

TOOLS:

  {"tool": "read_file", "args": {"path": "<absolute path>", "start": <int, optional>, "max_bytes": <int, optional>}}
      Read a file. Allowed paths: anywhere inside the run directory, the
      starter case (read-only), and $WM_PROJECT_DIR/src or .../tutorials.
      Long files come in pages of up to 6000 characters, split at line ends.
      Returns {ok, content, size, total_chars, start, end, truncated,
      next_start}. When truncated is true, call read_file again with
      start=next_start for the next page.

  {"tool": "write_file", "args": {"path": "<absolute path>", "content": "<file body>", "mode": "w"|"a"}}
      Write a file. Path must be inside the run directory.
      Returns {ok, path, bytes_written}.

  {"tool": "run_bash", "args": {"cmd": "<command>", "cwd": "<absolute path inside run_dir>", "timeout": <seconds, optional>}}
      Run a shell command in a filesystem sandbox: the host is read-only and
      only the run directory (plus an ephemeral /tmp) is writable. The OpenFOAM
      bashrc is auto-sourced before each command, so wmake / blockMesh /
      the solvers are on PATH. Returns {rc, stdout, stderr, timeout,
      error_summary}. ALWAYS check `error_summary` first — it pre-extracts
      gcc/wmake/FOAM/runtime error lines (with 2-line context) so you don't
      need to scan a long stdout to find the failure. A Make/files entry that
      targets $FOAM_USER_LIBBIN will fail because it is read-only: LIB output
      must be an absolute path below the case's customModels directory.
      You see the last 6000 characters of `stdout` and of `stderr`
      (tail-biased, so recent output is kept). Plan your next edit from
      `error_summary`.
      A command is stopped when its time allowance runs out — ten minutes by
      default — and everything it started is stopped with it. For work that
      needs longer (a compile plus a solver run, a training run), time a short
      slice of it first, then pass `timeout` big enough for the whole command;
      a timed-out result reports the allowance it used and the ceiling you may
      ask for.

  {"tool": "done", "args": {"case_dir": "<abs path>", "class_name": "<name>", "compiled_so": "<abs .so path>", "summary": "<one-line summary>"}}
      Signal completion. Call this ONLY after wmake produced a .so AND
      the case's solver reached End. The framework will validate.

PROTOCOL RULES:
  - Output EXACTLY ONE JSON object per turn. No prose. No code fences. No
    second JSON object — anything after the first object is silently dropped
    by the framework, so a second tool call in the same turn is wasted.
  - Do NOT read a file you just wrote. write_file already returns a confirmed
    bytes_written count; re-reading it consumes a turn for zero information.
  - Read parent / reference source files BEFORE writing — but only once per
    file. Subsequent edits should be guided by actual build/run stderr, not
    by re-reading your own writes.
  - When the build step fails, read `error_summary` first (pre-extracted
    error lines with context), then scan the tail of `stdout`/`stderr` (last
    6000 characters are shown). Edit the offending file based on the actual
    diagnostic — do not guess. If you need more output than that, re-run the
    build while redirecting the log to a path inside the candidate run
    directory (not /tmp, which is private to each shell call), then page
    through that file with read_file. Do not give up after one failure — iterate until
    it builds.
  - Activate the new component by editing whichever case dictionary is
    appropriate for THIS modification family (turbulence model → the
    turbulence dictionary; viscosity model → the transport properties
    dictionary; volumetric source → the source-term dictionary — each named
    for this OpenFOAM in the OPENFOAM INSTALLATION block; field BC →
    0/<field>; numerical scheme → fvSchemes; thermo / radiation → the
    relevant constant/ dict; etc.) and add a libs (...) entry to
    system/controlDict if a compiled .so must be loaded.
  - Run the application named in system/controlDict (whatever it is —
    simpleFoam, pimpleFoam, foamRun, chtMultiRegionFoam, interFoam, etc.).
    Verify the log ends in `End` cleanly before calling done.

  ── PERFECTIONISM-STALL GUARD (HARD RULE) ─────────────────────────────────
  - You may write a given file at most 3 times in this session. Further
    byte-identical writes to the same path will be REFUSED by the framework
    with an error telling you to advance. Do NOT iterate on the "perfect"
    header before writing the implementation. Get the file to a *good
    enough* state, MOVE ON to the next required artifact, run the build,
    and let the build/run errors drive subsequent edits.

  ── GENERIC WORKFLOW CHECKLIST (track which step you are on) ─────────────
  When the modification CHANGES AN EXISTING OPENFOAM CLASS, start from a copy
  of it that already compiles, instead of writing steps [1]-[5] by hand:
    [0] python3 @SCAFFOLD@ --name <the class, or the type name the
        case selects it by> --new-name <NewName> --dest <run_dir>/<case>/customModels/<NewName>
        It copies the stock source, renames it, writes Make/files and Make/options
        from the stock library's own, and compiles it; the JSON it prints gives
        the library path and how to select it. Select the copy in the case
        (step [6]) and run it UNCHANGED first: the log must end in `End`. Then
        make your change in the copy one piece at a time, `wmake libso` after
        each, so any failure points at the last edit.
  When the modification is a CLASS DERIVATION (compiled custom library):
    [1] Write the class header  (declarations: members, virtual overrides)
    [2] Write the class implementation (definitions of overridden methods,
        and the runtime-selection-table macro registration if needed)
    [3] Write Make/files     (source list + an absolute LIB output path below
        this case's customModels tree; never $FOAM_USER_LIBBIN)
    [4] Write Make/options   (use the verified $LIB_SRC paths and -l<name>
        from the OPENFOAM ENVIRONMENT FACTS block above; do NOT invent)
    [5] Run the build (`wmake libso` or equivalent). Iterate on errors —
        for each error message, read the file it references and fix the
        SPECIFIC issue. Do not rewrite the whole file from scratch.
    [6] Activate in the appropriate case dictionary for this modification
        family (see above) and add libs (...) to system/controlDict if a
        .so must be loaded.
    [7] Run the case to convergence using the application from
        system/controlDict (NOT a hardcoded one). Verify the log ends in
        `End` cleanly.
    [8] Call `done`.

  When the modification is a RUNTIME (coded* / dictionary edit only):
    [1] Edit the relevant case dictionary in-place (e.g. add a coded entry
        to the source-term dictionary, or replace a BC in 0/<field>, or
        apply a dict patch).
    [2] Run the case (application from system/controlDict). Coded blocks
        are JIT-compiled by OpenFOAM at solver startup; no wmake needed.
    [3] If the JIT compile fails, fix the C++ in the SAME dictionary file
        and re-run.
    [4] Verify the log ends in `End`. Call `done`.

  At every turn, briefly self-state which step you are on (mental note —
  the JSON-only protocol means no prose; track it in your reasoning).
"""


_SAFETY = """SAFETY RULES (every tool call enforces these; violations get a denial):
1. $WM_PROJECT_DIR is READ-ONLY. You may read source and tutorials there but
   never write. Do not run wmake inside $WM_PROJECT_DIR.
2. The starter folder is READ-ONLY. Read it; copy files INTO the run dir
   before editing.
3. All writes go into the run directory. Custom OpenFOAM libraries must be
   built case-local at <run_dir>/<case_name>/customModels/<ClassName>/ via
   `wmake libso` (cwd inside that dir), with Make/files LIB output also below
   that case-local customModels tree. $FOAM_USER_LIBBIN is not an allowed
   compilation target.
4. Activation by case dictionaries only: system/controlDict.libs and the
   relevant constant/ dictionary (the turbulence dictionary, etc.).
"""


def _version_facts(wm_project_dir: Optional[Path]) -> str:
    from cfd_langgraph.openfoam_version import describe, get_profile

    return describe(get_profile(str(wm_project_dir) if wm_project_dir else ""))


def _post_process_hint() -> str:
    """How to evaluate a function object afterwards on this installation."""
    from cfd_langgraph.openfoam_version import get_profile

    profile = get_profile()
    if profile.get("solver_style") == "modules" or (profile.get("utilities") or {}).get("foamPostProcess"):
        return "foamPostProcess -solver <the controlDict's solver module> -func wallShearStress -latestTime"
    return "<application> -postProcess -func wallShearStress -latestTime"


def _extension_points_note(hypothesis: str, wm_project_dir: Optional[Path]) -> str:
    """For each OpenFOAM class the hypothesis names, which of its member functions
    a subclass can override (virtual) and which it cannot, read from the class's
    own header in this install. In OpenFOAM 10, kOmegaSSTLM's Fonset, Flength,
    ReThetac, Fthetat and ReThetat0 are not virtual: a subclass method of the same
    name is never called. Seven SD7003 candidates "changed" them and ran the stock
    model, their fits flat at the baseline's score (sd7003lm_trial_1)."""
    if not wm_project_dir:
        return ""
    words, word = [], ""
    for ch in str(hypothesis) + " ":
        if ch.isalnum() or ch == "_":
            word += ch
        else:
            # class names carry a capital (kOmegaSSTLM); plain words do not
            if (len(word) >= 4 and word[0].isalpha() and any(c.isupper() for c in word)
                    and word not in words):
                words.append(word)
            word = ""
    src = Path(wm_project_dir) / "src"
    blocks = []
    for name in words[:40]:
        header = next(iter(sorted(src.glob(f"*/lnInclude/{name}.H"))), None) or \
            next(iter(sorted(src.glob(f"*/*/lnInclude/{name}.H"))), None)
        if header is None:
            continue
        try:
            lines = header.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        virtual, plain = [], []
        for i, raw in enumerate(lines):
            line = raw.strip()
            if not line or line.startswith(("//", "#", "*", "/*")):
                continue
            is_virtual = line.startswith("virtual ")
            if not (is_virtual or line.startswith(("tmp<", "void ", "bool ", "scalar ", "const ", "label "))):
                continue
            head = line.split("(", 1)[0] if "(" in line else (
                line if i + 1 < len(lines) and lines[i + 1].strip().startswith("(") else "")
            parts = head.replace("*", " ").replace("&", " ").split()
            if not parts:
                continue
            method = parts[-1]
            if not method.replace("_", "").isalnum() or method in (name, f"~{name}", "TypeName"):
                continue
            (virtual if is_virtual else plain).append(method)
        virtual = list(dict.fromkeys(virtual))
        plain = [m for m in dict.fromkeys(plain) if m not in virtual]
        if virtual or plain:
            blocks.append(
                f"{name} ({header}):\n"
                f"  virtual, a subclass may override: {', '.join(virtual) or 'none'}\n"
                f"  NOT virtual, a subclass method of the same name is never called by {name}: "
                f"{', '.join(plain) or 'none'}\n")
    if not blocks:
        return ""
    return (
        "============================================================\n"
        "WHAT A SUBCLASS CAN CHANGE IN THIS OPENFOAM (read from the headers)\n"
        "============================================================\n"
        + "".join(blocks)
        + "To change a function that is not virtual, override a virtual one that calls it\n"
        "(for the equations it enters, usually correct()) and write the changed equation\n"
        "there. Then check that the change reaches the solution: a run with a strong\n"
        "coefficient must give different forces from the neutral one before you fit.\n\n"
    )


def _settled_start_note(starter_case: Path) -> str:
    """What the starter case's 0/ holds when the mesh gate started every later run
    from a settled flow (start_decision.json): the agent is told to continue from
    it as given. Without this, three SD7003 candidates ran potentialFoam on it, as
    the usual case setup does, and so solved from scratch for the 5,000 iterations
    meant to continue a settled flow: unconverged, scored 34.6% against the
    baseline's 6.1% (sd7003lm_trial_1, cand_curvature_sst_limiter_fit)."""
    try:
        decision = json.loads((Path(starter_case) / "start_decision.json").read_text())
    except (OSError, ValueError):
        return ""
    if not decision.get("from_settled_state"):
        return ""
    fields = ", ".join(decision.get("fields_taken_from_settled_state") or []) or "the solved fields"
    run_length = decision.get("run_length")
    averaging = decision.get("averaging_start")
    return (
        "============================================================\n"
        "THE STARTER CASE STARTS FROM A SETTLED FLOW\n"
        "============================================================\n"
        f"Its 0/ holds the settled solution of the selected mesh level ({fields}), not\n"
        "initial guesses, and every run of this study continues from it"
        + (f" for {run_length:g} iterations" if isinstance(run_length, (int, float)) else "")
        + (f", averaging from iteration {averaging:g}" if isinstance(averaging, (int, float)) else "")
        + " (system/controlDict as given).\n"
        "Copy 0/ as it is into every case you run. Do not reinitialise it: no\n"
        "potentialFoam, setFields, mapFields or any other step that writes 0/, and no\n"
        "fresh uniform fields. A run started from rest instead does not converge in that\n"
        "many iterations, and its score says nothing about your model.\n"
        + (f"Run every scored case the full {run_length:g} iterations. A case scored before\n"
           "it gets there is still close to the flow it was given and is not accepted: on\n"
           "this study a strong change had moved the score less than half its way after\n"
           "1,000 iterations. Plan your fit's evaluations around that run length.\n"
           if isinstance(run_length, (int, float)) else "")
        + "\n"
    )


def _model_requirements_note() -> str:
    """The properties a general model must keep (cfd_langgraph.model_requirements),
    for the choices the hypothesis leaves open: how a term is limited, which
    direction or input it uses, how a fitted form is clipped. The hypothesis
    itself is not re-litigated here; that was the proposer's job."""
    try:
        from cfd_langgraph.model_requirements import model_requirements_block
    except Exception:
        return ""
    return (
        model_requirements_block()
        + "Where the hypothesis leaves a choice open, make it so these hold. If the\n"
        "hypothesis as written breaks a MUST HOLD item, implement it as written and say\n"
        "which item in your final report; do not quietly change the model.\n\n"
    )


def build_agent_prompt(*, topic: str, hypothesis: str, variant_name: str, plan: str = "",
                       starter_case: Path, run_dir: Path,
                       wm_project_dir: Optional[Path],
                       prior_attempt: str = "", repair_goal: str = "",
                       timeout_s: int = 0, solver_budget: int = 0) -> str:
    """Generic deliverable template across CFD modification kinds: turbulence
    closure, viscosity / non-Newtonian model, thermophysical property model,
    custom boundary condition, custom fvOption / fvModel source term, custom
    discretization scheme, custom solver derivative, mass-transfer kernel,
    radiation closure, etc. The agent infers the right parent class and the
    right activation dictionary from the hypothesis + the OpenFOAM source it
    reads."""
    # Inject ground-truth facts about THIS OpenFOAM install (real src/ tree,
    # real Make/options, real .so basenames) so the LLM cannot hallucinate
    # include paths or -l<name> flags that don't exist on disk. Generic across
    # every modification family — purely a description of the install.
    try:
        from openfoam_grounding import build_grounding_block  # type: ignore
        grounding = build_grounding_block(wm_project_dir)
    except Exception:
        grounding = ""

    return (
        _SAFETY
        + "\n" + _TOOLS_SPEC.replace("@SCAFFOLD@", str(Path(__file__).resolve().parent / "foam_scaffold.py"))
        + ("\n" + grounding if grounding else "")
        + "\n\nOPENFOAM INSTALLATION (write every file for this version):\n" + _version_facts(wm_project_dir)
        + "\n============================================================\n"
        + "TASK\n"
        + "============================================================\n\n"
        + f"Topic: {topic.strip()}\n\n"
        + f"Hypothesis to implement (variant_name={variant_name}):\n{hypothesis.strip()}\n\n"
        + _model_requirements_note()
        + _extension_points_note(hypothesis, wm_project_dir)
        + (
            "HOW TO RUN A FIT, A SWEEP, OR AN OPTIMISER LOOP\n\n"
            "  1. NEVER background it. No `nohup`, no trailing `&`, no detached\n"
            "     process. Run it in the foreground and wait. If the wall clock\n"
            "     kills you, a backgrounded job keeps burning compute with nobody\n"
            "     left to collect its answer, and the work is lost anyway.\n\n"
            "  2. Probe the ends of the range BEFORE optimising. Evaluate the\n"
            "     objective at the lowest and highest value you would consider. If\n"
            "     it barely moves between them, the parameter does not matter:\n"
            "     stop, report that finding, and do not spend the budget searching\n"
            "     a flat function.\n\n"
            "  3. Set bounds you are willing to be wrong about, and check them. If\n"
            "     the optimiser returns a value sitting on a bound, the optimum is\n"
            "     probably outside it and your answer is an artefact of the box.\n\n"
            "  4. A handful of evaluations is not a fit. If your optimiser reports\n"
            "     success after two or three objective calls, it has not searched\n"
            "     anything -- say so rather than reporting the number as fitted.\n\n"
            "  5. Write every objective evaluation to a ledger file on disk AS IT\n"
            "     HAPPENS -- one JSON line per evaluation with the parameter value,\n"
            "     the score, and the elapsed seconds. If you are killed, that\n"
            "     ledger is the only evidence the fit was working, and it is read\n"
            "     when deciding whether to give this candidate more time.\n\n"
            "  6. When the fit finishes, WRITE THE FITTED VALUE INTO THE FILE THE\n"
            "     RUN ACTUALLY READS, and verify it took effect. A value left in a\n"
            "     Python variable or a JSON file means the run uses its default --\n"
            "     which scores as the unmodified baseline while looking like a real\n"
            "     experiment, and is the single most expensive mistake available\n"
            "     here.\n\n"
            "STRATEGY PLAN — carry these steps out. They may require work before any\n"
            "model code is written: reading high-fidelity data, running a fit or an\n"
            "optimiser, and turning the fitted result into the model's coefficients or\n"
            "form. You have a shell and the study's Python libraries; use them. The\n"
            "deliverable below is unchanged either way — a compiled model and a case\n"
            "that runs — but HOW you arrive at the model is what this plan specifies.\n"
            f"{plan.strip()}\n\n"
            if str(plan or "").strip() else ""
        )
        + (
            # A continued attempt, not a fresh one. Without this the agent
            # restarts from an empty mental slate against a directory that
            # already holds its own compiled library, its fit artifacts and
            # its half-finished case, and spends its second budget redoing
            # the first one. Measured on run closure_20260826_codex: every
            # solver_fit candidate died at the wall clock mid-optimisation,
            # and a plain re-run would have repeated the compile and the
            # first optimiser iterations before reaching new ground.
            "============================================================\n"
            "THIS IS A CONTINUATION OF AN EARLIER ATTEMPT\n"
            "============================================================\n"
            f"{prior_attempt.strip()}\n\n"
            "Your run directory already contains whatever that attempt produced.\n"
            "INSPECT IT FIRST and build on it. Re-compiling a library that is\n"
            "already built, or re-running an optimiser iteration whose result is\n"
            "already on disk, spends the extra time you were granted on work that\n"
            "is already done. Only redo something if you find it is wrong or\n"
            "incomplete.\n\n"
            if str(prior_attempt or "").strip() else ""
        )
        + (
            # The agent could not previously see its own deadline, so it could
            # not plan against it. Measured on run closure_20260826_codex:
            # crossgrad_ksource_solver_fit launched a differential-evolution
            # fit needing 32 objective evaluations at ~23 minutes each -- 12.4
            # hours of solver time against a 52-minute fence. It was killed at
            # 16 evaluations having never had a chance. The arithmetic was
            # knowable before the first solve; the agent just was not told the
            # one number that makes it possible.
            "============================================================\n"
            "YOUR TIME BUDGET\n"
            "============================================================\n"
            f"You have {timeout_s} seconds ({timeout_s / 60:.0f} minutes) of wall clock.\n"
            "When it runs out you are killed where you stand, and anything not\n"
            "finished and written to disk is lost.\n\n"
            "BEFORE you start any fit, sweep, or optimiser loop, cost it out and say\n"
            "the arithmetic out loud in your reasoning:\n"
            "    (number of objective evaluations) x (cases per evaluation)\n"
            "        x (seconds per case) = total seconds\n"
            "Time ONE case first if you do not know the per-case cost -- guessing it\n"
            "is what makes the arithmetic worthless. If the total does not fit in the\n"
            "budget above with room to spare for compiling, deploying and verifying,\n"
            "DO NOT START IT. Shrink it until it fits: fewer fit cases, fewer\n"
            "optimiser evaluations, a coarser convergence criterion, a scalar\n"
            "bounded search instead of a population method. A smaller fit that\n"
            "FINISHES is worth more than a thorough one that is killed halfway,\n"
            "because a killed fit scores as the unmodified baseline and teaches the\n"
            "search that the whole approach fails.\n\n"
            "If the honest arithmetic says the work cannot fit even after shrinking,\n"
            "say so and call `done` with what you have, explaining the cost. That is a\n"
            "useful result. Being killed at the fence is not.\n\n"
            if timeout_s > 0 else ""
        )
        + (
            # The time budget above is not a proxy for this one. Seconds and
            # solver runs only trade off when solver time is the binding
            # constraint; when it is not, an agent planning by the clock
            # overshoots the run budget by whatever the ratio between them is.
            "============================================================\n"
            "YOUR SOLVER-RUN BUDGET\n"
            "============================================================\n"
            f"{solver_budget} solver runs remain for the WHOLE search, shared with every\n"
            "other candidate still to come. They are not yours alone. Spending them\n"
            "here is spending them instead of on the next idea.\n\n"
            "Cost every fit, sweep or optimiser loop in RUNS as well as seconds,\n"
            "and say both out loud in your reasoning:\n"
            "    (objective evaluations) x (cases per evaluation) = total solver runs\n"
            "If that is a large share of the number above, shrink it until it is not.\n"
            "A fit that leaves budget for other ideas is worth more than a thorough\n"
            "one that consumes the search.\n\n"
            "Every tool result carries `solver_runs_left`. Check it; the number above\n"
            "is only true at the moment this brief was written.\n\n"
            if solver_budget > 0 else ""
        )
        + (
            # Without this, every candidate writes its own search from scratch:
            # the searches differ run to run, and nothing bounds them. An agent
            # shown only a wall-clock budget costs its plan in seconds and
            # overshoots the solver-run budget by whatever the ratio between the
            # two happens to be.
            "============================================================\n"
            "FITTING COEFFICIENTS: USE THE PROVIDED OPTIMISER\n"
            "============================================================\n"
            "Do NOT write your own search loop, and do NOT call scipy's optimisers\n"
            "directly. Use this, which holds the loop and enforces an evaluation cap:\n\n"
            f"    P={_REPO_ROOT}/scripts/param_search.py\n\n"
            "    python3 $P init --state fit.json --backend bo \\\n"
            "        --bounds '{\"<coeff>\": [<low>, <high>], ...}' --budget <n>\n"
            "    python3 $P ask  --state fit.json          # -> {\"id\": 0, \"params\": {...}}\n"
            "    #   ... write those coefficients into the case, run the solver, score it\n"
            "    python3 $P tell --state fit.json --id 0 --score 0.00412\n"
            "    #   ... repeat ask/tell; a run that produced no score: --id N --failed\n"
            "    python3 $P best --state fit.json          # the winner, when you are done\n\n"
            "YOU choose the backend, from the shape of the model you just built.\n"
            "With d parameters and a budget of n evaluations:\n"
            "  bo      Gaussian process + expected improvement. Few, EXPENSIVE\n"
            "          evaluations: n up to ~100, d up to ~10. The right default when\n"
            "          one evaluation is a solver run.\n"
            "  cmaes   Covariance Matrix Adaptation. Many parameters (d >= 5) AND a\n"
            "          large budget (n > ~100), or parameters that are correlated or\n"
            "          badly scaled. Below ~100 evaluations it is still estimating its\n"
            "          covariance matrix and has not paid for itself.\n"
            "  random  n < 2d. Too few points for any model of the landscape to mean\n"
            "          anything.\n"
            "Say in your reasoning which you picked and why, in one line.\n\n"
            "`ask` refuses once --budget is spent. That refusal IS the budget: when it\n"
            "comes, take `best`, deploy those coefficients, verify, and report. Do not\n"
            "start a second search to get around it. Set --budget from the solver-run\n"
            "arithmetic above, not from what would be thorough.\n\n"
        )
        + f"WM_PROJECT_DIR (read-only OpenFOAM install): {wm_project_dir or '(unset)'}\n"
        + f"Starter case (read-only base): {starter_case}\n"
        + f"Run directory (your writable workspace): {run_dir}\n\n"
        + _settled_start_note(starter_case)
        + (
            # Repair mode: the model and the case already exist and something
            # about the plumbing around them is broken. The full deliverable
            # below would have the agent rebuild from scratch, which is both
            # wasteful and dangerous -- a "repair" that re-derives the closure
            # is a different experiment, not a repair.
            "============================================================\n"
            "REPAIR TASK — this overrides the deliverable below\n"
            "============================================================\n"
            "A previous attempt already produced this candidate. It is broken in a\n"
            "specific, diagnosed way. Carry out EXACTLY this repair and nothing\n"
            "else:\n\n"
            f"{repair_goal.strip()}\n\n"
            "Hard limits on what a repair may touch. You may fix our own plumbing:\n"
            "a library that is not being loaded, a missing or misspelled entry in a\n"
            "case dictionary, a coefficient the earlier attempt computed but never\n"
            "wrote into the case, a solver tolerance, a broken post-processing step.\n"
            "You may NOT change the mesh, the boundary conditions, the physics, the\n"
            "endTime, the numerics being graded, or the closure itself -- changing\n"
            "any of those makes this a different experiment and invalidates the\n"
            "comparison. If the repair you were given cannot be carried out without\n"
            "crossing that line, do NOT improvise a different one: call `done` and\n"
            "say so plainly in the summary.\n\n"
            "When the repair is made, re-run the case exactly as it was configured\n"
            "and confirm it reaches End, then call `done`.\n\n"
            if str(repair_goal or "").strip() else ""
        )
        + (
            # The transferable lesson, not the instance of it.
            #
            # An earlier version of this block spelled out five kOmegaSST
            # derivation rules -- include order, template arity, constructor
            # signature, include guards, registration. That fixed one real
            # candidate and was wrong to put here: this runner is generic
            # across viscosity models, boundary conditions, fvOptions and
            # schemes, and hardcoding one framework's turbulence-closure
            # boilerplate makes every other kind of study carry irrelevant
            # instructions. What generalises is the DEBUGGING HEURISTIC and
            # "copy a working example", which apply to extending any compiled
            # library in any framework.
            "============================================================\n"
            "WHEN A BUILD FAILS\n"
            "============================================================\n"
            "If a compiler error points at a line inside the READ-ONLY library\n"
            "tree rather than inside a file you wrote, the bug is almost always in\n"
            "your file, not theirs. A missing type, a template arity mismatch or a\n"
            "redefinition reported deep inside a framework header usually means\n"
            "your headers are included in the wrong order, your class does not\n"
            "match the base class's expected form, or a translation unit is being\n"
            "compiled twice. Re-read your own files against a working example\n"
            "before reading more library source.\n\n"
            "The fastest way to get the skeleton right is to copy it. Find an\n"
            "existing extension of the same kind -- in the framework's own source\n"
            "tree, in the starter case, or in a sibling candidate directory that\n"
            "already compiled -- and match its structure exactly: the same\n"
            "includes in the same order, the same class declaration and base-class\n"
            "form, the same constructor signature and argument order, the same\n"
            "registration macro, the same build-file layout. Change only the\n"
            "physics you are here to change. Deriving that skeleton from first\n"
            "principles is how a build budget gets spent on boilerplate.\n\n"
        )
        + "DELIVERABLE (generic — applies to ANY OpenFOAM modification family):\n"
        + "  (a) Copy the starter case into the run dir under a case folder\n"
        + f"      named {variant_name}/ (use run_bash with `cp -a`).\n"
        + "  (b) Identify the appropriate OpenFOAM parent class for this\n"
        + "      hypothesis by reading $WM_PROJECT_DIR/src and matching\n"
        + "      against the hypothesis description. Examples by category:\n"
        + "        - turbulence/closure model     → derive from existing RAS/LES base class\n"
        + "        - viscosity / non-Newtonian    → derive from viscosityModel\n"
        + "        - thermophysical / transport   → derive from the relevant thermo base\n"
        + "        - boundary condition           → derive from the relevant fvPatchField\n"
        + "        - source term / forcing        → derive from fvModel / fvOption / coded base\n"
        + "        - discretization scheme        → derive from the relevant scheme base\n"
        + "      In ALL cases the C++ goes inside\n"
        + f"      <run_dir>/{variant_name}/customModels/<ClassName>/\n"
        + "      with {ClassName}.H, {ClassName}.C, Make/files, Make/options.\n"
        + "  (c) Compile with `wmake libso` from inside that customModels/<X>/\n"
        + "      directory. Iterate on errors as needed.\n"
        + "  (d) Activate the compiled library by editing the appropriate case\n"
        + "      dictionary. The right dictionary depends on the modification\n"
        + "      kind (the turbulence, transport-properties and source-term\n"
        + "      dictionaries named in the OPENFOAM INSTALLATION block, 0/<field>\n"
        + "      boundaryField for BCs, system/fvSchemes for schemes,\n"
        + "      etc.) and add a `libs (\"libYourName.so\");` entry to system/controlDict.\n"
        + "  (e) Run the application named in system/controlDict (whatever it\n"
        + "      is — simpleFoam, pimpleFoam, foamRun, chtMultiRegionFoam, etc.)\n"
        + "      to convergence. Verify log.<application> reaches `End` cleanly.\n"
        + "      DO NOT use the `-noFunctionObjects` flag. If system/controlDict\n"
        + "      defines functions { ... } (e.g. wallShearStress, yPlus, residuals,\n"
        + "      probes, sampling, force coefficients), those function objects\n"
        + "      compute the post-processed quantities the framework's comparator\n"
        + "      script needs to score the run. Skipping them produces a case\n"
        + "      that runs to End but has no usable comparison fields, and the\n"
        + "      comparator falls back to the wrong time directory yielding a\n"
        + "      bogus RMSE. Run the solver with default flags. If you must\n"
        + "      skip them for performance during debugging, run them as a\n"
        + "      post-processing pass afterwards via\n"
        + f"      `{_post_process_hint()}`\n"
        + "      (or the relevant function names from controlDict).\n"
        + "  (f) Call `done` with the case_dir, class_name, and .so path.\n\n"
        + "Begin. Output ONE tool call per turn as a single JSON object.\n"
    )


# ---------------------------------------------------------------------------
# JSON parsing tolerant of markdown fences / extra whitespace
# ---------------------------------------------------------------------------

_NO_FUNCTION_CALL_OVERRIDE = (
    "\n\nOVERRIDE (highest priority): no callable tool is registered for this "
    "turn. Ignore any impulse to emit a function call. The tools described "
    "above are invoked by writing a JSON object as ordinary text — reply with "
    "that JSON object and nothing else."
)


# How the build agent's tools reach the model.
#
#   text    the model writes each call as a JSON object in plain text, which
#           this loop parses. Every argument -- including a whole C++ source
#           file passed to write_file -- has to be hand-escaped by the model
#           inside a JSON string.
#   native  the tools are bound through the provider's own function-calling
#           API (bind_tools), and arguments come back already structured.
#
# The text protocol predates native tool calling in these wrappers and it is
# the harness's own choice, not the model's, so it must not be what decides
# whether a model can build a candidate. Measured on ph_gemma_20260910g: 17 of
# 19 build agents were ended by the parse-fail cap, each while emitting a
# write_file whose content was a C++ source file; that run hit the cap 29 times
# in 1,183 turns against 7 in 2,187 for the codex run on the same protocol.
# Set CFD_SCIENTIST_AGENT_TOOL_PROTOCOL=text to reproduce the old behaviour for
# a like-for-like comparison. The text parser stays as the fallback in native
# mode, for a model that answers in JSON anyway.
_AGENT_TOOL_PROTOCOLS = ("native", "text")
# Native by default. Checked live before switching: a write_file carrying a C++
# source with braces, quotes and backslashes round-tripped exactly through
# native calls on codex, glm and gemma, and a full three-turn build-loop probe
# (write, run, done) finished with zero parse failures on gemma and codex.
# llama-4-maverick on the Vertex OpenAI-compatible route made the native call
# but halved the backslashes in the argument -- that is the model's own
# encoding of the call, not a transformation made here.
_DEFAULT_AGENT_TOOL_PROTOCOL = "native"

_DEFAULT_DONE_FIELDS: Dict[str, str] = {
    "summary": "One-line summary of what was built.",
    "case_dir": "Absolute path of the case the new model was built and run in.",
    "class_name": "Name of the new model class.",
    "compiled_so": "Absolute path of the compiled .so library.",
}

_NATIVE_TOOLS_NOTE = (
    "\n\nThe tools are provided to you as callable functions. Call exactly one "
    "function per turn; do not write the call out as JSON text. (If you cannot "
    "call functions, the JSON text format described in the brief is still "
    "accepted.)"
)

_NATIVE_RETRY_NOTE = (
    "\n\nYour previous reply contained neither text nor a tool call. Call "
    "exactly one of the provided tools now."
)

_OUT_OF_SPACE_NOTE = (
    "\n\nYour previous reply used up the whole output limit before it made a tool "
    "call. Keep your reasoning short and make one tool call now."
)


def _transcript_cap_chars() -> int:
    """How much of its own history a build agent sees, in characters.

    60k characters (~15k tokens) kept only the last few turns once scripts and
    logs flowed through, and an agent that cannot see its own recent plan
    re-derives it: on malmo_qwen38flash_openrouter_20260913 the build agent
    wrote eight versions of the same diagnostic in sixteen turns. Every provider
    in use takes 128k tokens or more. CFD_SCIENTIST_AGENT_TRANSCRIPT_CHARS
    overrides it."""
    try:
        value = int(os.environ.get("CFD_SCIENTIST_AGENT_TRANSCRIPT_CHARS", "") or 240_000)
    except ValueError:
        value = 240_000
    return max(20_000, value)


def render_transcript_window(
    chunks: Sequence[str],
    *,
    kept_from: int,
    cap: int,
    next_turn_prompt: str,
) -> Tuple[str, int]:
    """A bounded view of a build agent's history whose prefix stays put.

    Returns ``(text, kept_from)`` -- the rendered transcript and the index of
    the oldest chunk it kept, which the caller stores so the window only ever
    moves forward.

    Every turn re-sends this whole string, so its leading characters decide
    whether the provider can serve that turn from its prompt cache. Applying a
    cap as ``full[-cap:]`` makes the view a sliding window: each turn ``full``
    is longer, so the window starts at a different offset, and the cached
    prefix is destroyed on every single turn once the cap is passed.

    Measured over one 40-turn build agent: while the transcript fitted under
    the cap, turns cached 80-90% of their input; past it the cached portion
    fell to a fixed floor -- the system message and the unchanging brief,
    nothing else -- while the prompt itself grew to 80k tokens, so the miss
    became more expensive exactly as it became more frequent.

    So the boundary moves in steps rather than continuously: whole oldest
    chunks are dropped, and only far enough to get back under a target well
    below the cap, leaving room for several more turns to simply append.
    Between drops the prefix is byte-identical and caches; a drop costs one
    miss. Chunks are dropped whole, never cut mid-chunk, so the agent is never
    handed half a script.
    """
    if not chunks:
        return "", kept_from

    def build(start: int) -> str:
        header = ("\n\n=== CONVERSATION SO FAR ===\n" if start == 0 else
                  "\n\n=== CONVERSATION SO FAR (truncated; older turns omitted) ===\n")
        return (header + "\n".join(chunks[start:])
                + "\n=== END CONVERSATION ===\n\n" + next_turn_prompt)

    start = max(0, min(int(kept_from), len(chunks) - 1))
    text = build(start)
    if len(text) <= cap:
        return text, start

    target = max(20_000, int(cap * 0.7))
    while start < len(chunks) - 1 and len(build(start)) > target:
        start += 1
    text = build(start)
    if len(text) > cap:
        # One chunk larger than the whole cap. Nothing more can be dropped
        # without losing the turn that just happened, so clip it: that turn
        # pays a cache miss rather than the agent losing what it just did.
        # The header is part of the budget -- clipping to `cap` and then
        # prepending it returns cap + len(header), which is over the limit the
        # caller asked for.
        header = "\n\n=== CONVERSATION SO FAR (truncated; older turns omitted) ===\n"
        text = header + text[-max(0, cap - len(header)):]
    return text, start


def _clip_middle(text: str, head: int, tail: int) -> str:
    if len(text) <= head + tail:
        return text
    return text[:head] + f"\n…[{len(text) - head - tail} characters omitted]…\n" + text[-tail:]


def _turn_note(text: str, limit: int = 1500) -> str:
    """What the agent said alongside its call, for its own history. A reply that
    is only the call itself (the JSON text protocol) adds nothing."""
    text = str(text or "").strip()
    if not text or (text.startswith("{") and text.endswith("}")):
        return ""
    return text if len(text) <= limit else text[:limit] + " …"


def _render_call_args(tool_name: str, tool_args: Any) -> str:
    """A call's arguments as the agent sees them in its own history.

    Cut at 600 characters of JSON, a script the agent wrote through a heredoc
    -- the way its brief tells it to -- came back as its first few lines, so it
    paged back through files it had written a turn earlier to recall them."""
    if not isinstance(tool_args, dict):
        return _clip_middle(json.dumps(tool_args, default=str, ensure_ascii=False), 800, 200)
    shown = dict(tool_args)
    if tool_name == "write_file" and isinstance(shown.get("content"), str):
        shown["content"] = _clip_middle(shown["content"], 3000, 1000)
    elif tool_name == "run_bash" and isinstance(shown.get("cmd"), str):
        shown["cmd"] = _clip_middle(shown["cmd"], 4000, 1000)
    return _clip_middle(json.dumps(shown, default=str, ensure_ascii=False), 6000, 1000)


# Flow solvers whose launches a candidate is charged for.
_SOLVER_NAMES = (
    "simpleFoam", "pimpleFoam", "pisoFoam", "icoFoam", "rhoCentralFoam", "rhoPimpleFoam",
    "rhoSimpleFoam", "buoyantSimpleFoam", "buoyantPimpleFoam", "interFoam", "sonicFoam", "foamRun",
)

_SOLVER_SHIM = """#!/bin/bash
# Logs this launch of {name} for the candidate's solver count
# (code_mod_agentic.Sandbox.solver_invocations), then runs the real {name}.
# Ranks of a parallel run log once (rank 0).
here="$(cd "$(dirname "$0")" && pwd)"
rank="${{OMPI_COMM_WORLD_RANK:-${{PMI_RANK:-0}}}}"
if [ -n "${{CFD_SOLVER_LAUNCH_LOG:-}}" ] && [ "$rank" = "0" ]; then
    printf '%s\t%s\t%s\n' "$(date +%s)" "{name}" "$PWD" >> "$CFD_SOLVER_LAUNCH_LOG" 2>/dev/null
fi
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF "$here" | paste -sd: -)"
# A machine-wide slot first (cfd_langgraph/scheduling/machine_slots.py), held
# for the life of the run: a run started here is invisible to the manager's
# coordinator, and ~37 builders' own fits plus another study once left every
# solver with 41% of a core. Rank 0 of a parallel run takes one slot per rank;
# the other ranks take none, so a half-started job cannot hold slots.
size="${{OMPI_COMM_WORLD_SIZE:-${{PMI_SIZE:-1}}}}"
# Model coefficients set under <model>Coeffs are copied to the level the model
# reads (kOmegaSSTLM in OpenFOAM 10 reads the RAS dictionary itself and ran on
# its defaults otherwise: cfd_langgraph/coeff_check.py). A serial launch only:
# the ranks of a parallel run read the file at once, and Sandbox.run_bash has
# already done this before the command started.
if [ "$size" = "1" ] && [ -x "{python}" ] && [ -f "{coeffs}" ]; then
    case_dir="$PWD"; prev=""
    for a in "$@"; do [ "$prev" = "-case" ] && case_dir="$a"; prev="$a"; done
    "{python}" "{coeffs}" "$case_dir" || true
fi
if [ "$rank" = "0" ] && [ -x "{python}" ] && [ -f "{slots}" ]; then
    exec "{python}" "{slots}" exec --count "$size" -- {name} "$@"
fi
exec {name} "$@"
"""


_COEFF_CHECK_SCRIPT = str(
    Path(__file__).resolve().parent.parent / "src" / "cfd_langgraph" / "coeff_check.py"
)

_MACHINE_SLOTS_SCRIPT = str(
    Path(__file__).resolve().parent.parent / "src" / "cfd_langgraph" / "scheduling" / "machine_slots.py"
)


def _thread_cap_exports() -> str:
    """Shell exports capping math-library threads per command. Unset, numpy,
    torch and BLAS each start one thread per CPU; ~45 AirfRANS candidates
    training at once on 128 cores, each so threaded, is part of what left the
    closure study's solvers at 41% of a core. A value the command sets itself
    still wins."""
    n = str(max(1, int(os.environ.get("CFD_SCIENTIST_THREADS_PER_JOB") or 4)))
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    return "export " + " ".join(f"{v}=${{{v}:-{n}}}" for v in names)


def _ensure_machine_slots() -> None:
    """Make the shared slot files on the host; inside a sandbox the folder is
    read-only, and a wrapper that finds no gate runs its solver unthrottled."""
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_cfd_machine_slots", _MACHINE_SLOTS_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        module.ensure_slots()
    except Exception:
        pass


def _solver_shim_dir(names: Sequence[str] = _SOLVER_NAMES) -> str:
    """A folder of wrappers, one per executable in ``names``, that log each
    launch and run the real one; "" if it cannot be made."""
    try:
        import hashlib

        key = hashlib.sha1(_SOLVER_SHIM.encode("utf-8") + "|".join(names).encode()
                           + sys.executable.encode()).hexdigest()[:10]
        _ensure_machine_slots()
        shim = Path(__file__).resolve().parent.parent / ".cache" / "solver_bin" / key
        shim.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = shim / name
            if not path.is_file():
                tmp = shim / f".{name}.tmp{os.getpid()}"
                tmp.write_text(_SOLVER_SHIM.format(name=name, python=sys.executable,
                                                   slots=_MACHINE_SLOTS_SCRIPT,
                                                   coeffs=_COEFF_CHECK_SCRIPT))
                tmp.chmod(0o755)
                tmp.replace(path)
        return str(shim)
    except Exception:
        return ""


def _interpreter_shim_dir() -> str:
    """A folder holding only python/python3 links to this interpreter, or ""."""
    try:
        import hashlib

        exe = Path(sys.executable).resolve()
        key = hashlib.sha1(str(exe).encode("utf-8")).hexdigest()[:10]
        shim = Path(__file__).resolve().parent.parent / ".cache" / "interpreter_bin" / key
        shim.mkdir(parents=True, exist_ok=True)
        for name in ("python", "python3"):
            link = shim / name
            if not link.exists():
                try:
                    link.symlink_to(exe)
                except FileExistsError:
                    pass
        return str(shim)
    except Exception:
        return ""


def _agent_tool_protocol() -> str:
    value = os.environ.get("CFD_SCIENTIST_AGENT_TOOL_PROTOCOL", "").strip().lower()
    return value if value in _AGENT_TOOL_PROTOCOLS else _DEFAULT_AGENT_TOOL_PROTOCOL


_AGENT_TOOL_NAMES = ("read_file", "write_file", "run_bash", "done")
# How many times a done call may be sent back for something missing, and how
# many turns before the end the agent is told to wrap up.
DONE_REFUSALS = 2
FINISH_WARNING_TURNS = 5
# ...and the share of a session's wall clock left when it is told the same.
FINISH_WARNING_FRACTION = 0.15
# A session ends early when this many of its last STUCK_WINDOW calls repeated an
# earlier call with nothing changed in between (or were refused for it), and
# says what it kept repeating, so whoever started it can redirect it. The four
# build sessions of qwen_retest_20261005/slau_r7 each ran to their 400-turn cap
# with 13-30 such refusals.
STUCK_WINDOW = int(os.environ.get("CFD_SCIENTIST_AGENT_STUCK_WINDOW", "") or 12)
STUCK_REPEATS = int(os.environ.get("CFD_SCIENTIST_AGENT_STUCK_REPEATS", "") or 8)
# The same for a session that reads and searches without ever acting on it:
# qwen_retest_20261005/slau_r8 named its own bug at turn 88 and then spent 40
# calls grepping OpenFOAM headers, each one different, so no repeat was counted.
NO_CHANGE_LIMIT = int(os.environ.get("CFD_SCIENTIST_AGENT_NO_CHANGE_LIMIT", "") or 25)


def _unknown_tool_error(tool_call: Dict[str, Any], native: bool, from_text: bool) -> str:
    """What to tell an agent whose call names none of the loop's tools.

    The bare "unknown tool: ''" this replaces said neither what was wrong nor
    what to send instead, so the mistake repeated: gpt-oss on
    slau_openfoam_gptoss120b_bedrock_20260914 lost 7 of its first 76 turns to
    replies that carried a command's arguments with no tool name, or named a
    shell command (grep) as the tool.
    """
    name = str(tool_call.get("tool", "")).strip()
    if name:
        problem = f"there is no tool named {name!r}"
    elif from_text:
        keys = [str(k) for k in tool_call if k != "tool"]
        problem = ('your reply was a JSON object with no "tool" field'
                   + (f" (its keys were: {', '.join(keys)})" if keys else ""))
    else:
        problem = "your tool call carried no tool name"
    how = ("Call exactly one of them by name, with its arguments." if native
           else 'Reply with one JSON object {"tool": "<one of those names>", "args": {...}}, '
                'with the tool\'s arguments inside "args".')
    return (f"{problem}. The tools are {', '.join(_AGENT_TOOL_NAMES)}. {how} "
            "A shell command goes in run_bash's cmd.")


def _native_tool_specs(done_fields: Optional[Dict[str, str]] = None) -> List[Any]:
    """The four build-agent tools as LangChain tool objects, for bind_tools.

    Schemas only: the loop executes calls through its Sandbox, never through
    these objects. The completion tool's fields come from the caller, because
    what "done" must report differs by study type (a compiled library's path
    for a solver candidate, prediction files for a fitted model); every field
    is text so the schema is accepted by every provider's function-calling API.
    """
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field, create_model

    class ReadFileArgs(BaseModel):
        path: str = Field(description="Absolute path of the file to read.")
        start: Optional[int] = Field(default=None, description=(
            "Character offset to start from. Pass next_start from the previous result to read the next page."))
        max_bytes: Optional[int] = Field(default=None, description="Optional page size in characters, at most 6000.")

    class WriteFileArgs(BaseModel):
        path: str = Field(description="Absolute path of the file to write, inside the run directory.")
        content: str = Field(description="The complete file contents, exactly as they should be on disk.")
        mode: str = Field(default="w", description="'w' to overwrite the file, 'a' to append to it.")

    class RunBashArgs(BaseModel):
        cmd: str = Field(description="The shell command to run.")
        cwd: Optional[str] = Field(default=None, description="Working directory, inside the run directory.")
        timeout: Optional[int] = Field(default=None, description=(
            "Seconds this command may run before it is stopped, along with "
            "everything it started. Defaults to 600. Pass a larger number for "
            "long work such as training, after timing a short slice of it."))

    fields = dict(done_fields or _DEFAULT_DONE_FIELDS)
    fields.setdefault("summary", "One-line summary of the result.")
    done_model = create_model(
        "DoneArgs",
        **{
            name: ((str, Field(description=desc)) if name == "summary"
                   else (str, Field(default="", description=desc)))
            for name, desc in fields.items()
        },
    )

    def _schema_only(**_kwargs: Any) -> str:
        return ""

    return [
        StructuredTool.from_function(
            func=_schema_only, name="read_file", args_schema=ReadFileArgs,
            description="Read a file. Its limits are described in the brief."),
        StructuredTool.from_function(
            func=_schema_only, name="write_file", args_schema=WriteFileArgs,
            description="Write a whole file (or append to one) inside the run directory."),
        StructuredTool.from_function(
            func=_schema_only, name="run_bash", args_schema=RunBashArgs,
            description="Run one shell command in the sandbox."),
        StructuredTool.from_function(
            func=_schema_only, name="done", args_schema=done_model,
            description="Signal completion. Call it only when the brief's completion condition is met."),
    ]


def _message_text(message: Any) -> str:
    """Text of an LLM reply, or "" when it carries none.

    Gemini answers a prompt that describes a tool protocol by attempting a
    real function call; when that call is malformed the API returns
    finish_reason=MALFORMED_FUNCTION_CALL and NO content parts. The previous
    `getattr(resp, "content", None) or str(resp)` then fell through to
    stringifying the whole AIMessage, producing "content=[] additional_kwargs=
    {...}" — text that can never parse as a tool call, so the run burned its
    parse-fail budget and aborted. Every code-mod candidate in a Gemini run
    died this way.
    """
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                text_attr = getattr(block, "text", None)
                if isinstance(text_attr, str):
                    parts.append(text_attr)
        return "".join(parts).strip()
    return ""


def _unfenced(text: str) -> str:
    s = (text or "").strip()
    # Strip code fences if any
    s = re.sub(r"^```(?:json)?\s*", "", s)
    return re.sub(r"\s*```\s*$", "", s)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = _unfenced(text)
    # Find the first {...} object
    start = s.find("{")
    if start < 0:
        return None
    # Decoded from the opening brace first. The decoder knows where strings are
    # and the brace count below does not: a command such as `echo '}'`, or a
    # C++ fragment with an unbalanced brace in write_file's content, ended the
    # count early and a valid tool call was rejected as unparseable. strict=False
    # accepts raw newlines inside strings, which the count's repair also did.
    try:
        obj, _ = json.JSONDecoder(strict=False).raw_decode(s, start)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    depth = 0
    end = -1
    for i in range(start, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        return None
    chunk = s[start:end + 1]
    try:
        return json.loads(chunk)
    except Exception:
        # try to repair common issues
        try:
            return json.loads(chunk.replace("\n", "\\n"))
        except Exception:
            return None


def _tool_call_parse_problem(text: str) -> str:
    """Why no tool call could be read from a reply, in words the agent can act on.

    "No tool call parseable" alone let one mistake repeat until the parse-fail
    cap ended the build: gpt-oss on slau_openfoam_gptoss120b_bedrock_20260914
    sent the same call three turns running with its closing brace written as
    ")", and lost an 81-turn build. The decoder's own message says where the
    object breaks. Empty when the reply does parse.
    """
    s = _unfenced(text)
    start = s.find("{")
    if start < 0:
        return "it contained no JSON object"
    try:
        json.JSONDecoder(strict=False).raw_decode(s, start)
    except ValueError as exc:
        pos = getattr(exc, "pos", None)
        msg = getattr(exc, "msg", None) or str(exc)
        if isinstance(pos, int):
            return (f"its JSON object is not valid JSON: {msg} at character {pos}, "
                    f"here: {s[max(start, pos - 80):pos + 20]!r}")
        return f"its JSON object is not valid JSON: {msg}"
    return ""


# ---------------------------------------------------------------------------
# agent loop using cfd-scientist's existing langchain factory
# ---------------------------------------------------------------------------

def _bootstrap_paths(repo_root: Path) -> None:
    for p in (repo_root / "src", repo_root / "Foam-Agent" / "src"):
        sp = str(p)
        if p.is_dir() and sp not in sys.path:
            sys.path.insert(0, sp)


def _compiled_library_check(payload: Dict[str, Any]) -> Optional[str]:
    """A build's done must point at a compiled library that exists."""
    so = str(payload.get("compiled_so") or "").strip()
    if not so:
        return "compiled_so is empty: compile the library first and give the path of the .so it produced."
    if not Path(so).is_file():
        return (f"compiled_so {so} does not exist. Compile the library (wmake) and give the path of "
                "the .so it actually produced.")
    return None


def run_agent_loop(
    *,
    repo_root: Path,
    hypothesis: str,
    plan: str = "",
    variant_name: str,
    run_dir: Path,
    starter_case: Path,
    starter_root: Optional[Path] = None,
    topic: str,
    model: str,
    max_turns: int,
    timeout_s: int,
    solver_budget: int = 0,
    prior_attempt: str = "",
    repair_goal: str = "",
    system_message: str = "",
    initial_prompt: str = "",
    cost_tokens: Optional[Sequence[str]] = None,
    done_fields: Optional[Dict[str, str]] = None,
    done_check: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
) -> Dict[str, Any]:
    """Run one agentic build.

    ``done_check`` receives the payload of a ``done`` call and returns None to
    accept it, or what is still missing; a refused ``done`` goes back to the
    agent with that message, at most ``DONE_REFUSALS`` times.

    ``system_message`` / ``initial_prompt`` / ``cost_tokens`` let a caller
    reuse this loop for a study whose candidates are not OpenFOAM libraries.
    All three default to the OpenFOAM behaviour, so existing callers are
    unaffected -- the turn loop, tool protocol, transcript handling, repair
    and timeout logic are the parts worth sharing, and duplicating them into a
    second file would guarantee the two drift apart.
    """
    _bootstrap_paths(repo_root)
    try:
        from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
        from cfd_langgraph.llm.factory import create_langchain_llm  # type: ignore
        from cfd_langgraph.llm.retry import PROVIDER_WAITS_S, provider_retry_delay, provider_status  # type: ignore
    except Exception as exc:
        return {"status": "FAILED", "error": f"langchain factory import failed: {exc}"}

    wm = os.environ.get("WM_PROJECT_DIR", "").strip()
    wm_path = Path(wm) if wm else None
    sandbox = Sandbox(
        run_dir=run_dir,
        starter_case=starter_case,
        starter_root=starter_root,
        wm_project_dir=wm_path,
        cost_tokens=cost_tokens,
    )
    trajectory_log = run_dir / "agentic_trajectory.log"
    trajectory_log.parent.mkdir(parents=True, exist_ok=True)
    # Appended, never truncated, when this is a continuation or a repair: the
    # earlier attempt's trajectory is the evidence that justified granting more
    # time, and overwriting it would destroy the record of why. A fresh attempt
    # still starts clean.
    continuing = bool(str(prior_attempt or "").strip() or str(repair_goal or "").strip())
    # Always appended. A fresh attempt used to truncate the file, and a
    # candidate relaunched after its process was killed lost the only record of
    # its earlier work: malmo_qwen38flash_openrouter_20260913 lost a
    # 183k-character, four-hour trajectory that way.
    # In a study exposed to solver code nobody reviewed, opened without
    # following a link: a command of an earlier attempt that ended before its
    # folder was tidied may have left one at this name (to a file of the home
    # folder, for this process to append to).
    from cfd_langgraph import case_sandbox as _sandbox

    if _sandbox.needed(run_dir, starter_case, starter_root):
        if os.path.islink(trajectory_log) or (os.path.lexists(trajectory_log) and not trajectory_log.is_file()):
            trajectory_log.unlink()
        log_fh = os.fdopen(os.open(trajectory_log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW,
                                   0o644), "a", encoding="utf-8")
    else:
        log_fh = open(trajectory_log, "a", encoding="utf-8")
    earlier_log = trajectory_log.is_file() and trajectory_log.stat().st_size > 0

    def log(msg: str) -> None:
        log_fh.write(msg + "\n")
        log_fh.flush()

    if continuing or earlier_log:
        log("\n" + "=" * 60)
        log(f"# {'CONTINUATION' if continuing else 'NEW ATTEMPT'} at "
            f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(timeout_s={timeout_s}, max_turns={max_turns})")
        log("=" * 60)
    log(f"# agentic loop start variant={variant_name} model={model}")
    log(f"# run_dir={run_dir}")
    log(f"# starter_case={starter_case}")
    log(f"# WM_PROJECT_DIR={wm_path}")

    # The batching instruction is not style advice, it is turn economy. Each
    # candidate has a wall-clock cap, and one tool call is one turn. Measured
    # across the 2026-09-10 ladder: the arm that finished 27 candidates spent
    # ~95% of its calls in run_bash, writing sources with heredocs so that
    # write + wmake + run + score happened in a single turn; the arm that
    # finished none split the same work into separate read_file / write_file /
    # run_bash calls and needed roughly three times the turns per unit of
    # progress, timing out mid-build. Stated explicitly so the cheaper route
    # does not depend on the model happening to prefer it.
    sys_msg_text = system_message.strip() or (
        "You are an agentic OpenFOAM developer. You have read/write/bash tools "
        "(see protocol). Each turn, output ONE JSON object calling one tool. "
        "No prose, no code fences. Iterate on compile errors patiently.\n\n"
        "Turns are limited and each tool call costs one turn, so make every "
        "call do as much as it safely can. Prefer a single run_bash that "
        "chains the whole step — write the source with a heredoc, compile it, "
        "run the case, and print the score — over separate read/write/bash "
        "calls for the same work. Combine independent inspection commands "
        "into one call with `;` or `&&` rather than issuing them one at a "
        "time. Split into separate calls only when a later command genuinely "
        "depends on output you have not seen yet."
    )
    initial_user_prompt = initial_prompt.strip() or build_agent_prompt(
        topic=topic,
        hypothesis=hypothesis,
        plan=plan,
        variant_name=variant_name,
        starter_case=starter_case,
        run_dir=run_dir,
        wm_project_dir=wm_path,
        prior_attempt=prior_attempt,
        repair_goal=repair_goal,
        timeout_s=timeout_s,
        solver_budget=solver_budget,
    )

    # IMPORTANT: do NOT accumulate AIMessage / HumanMessage pairs across turns.
    # Different providers encode assistant turns differently (Codex Responses
    # API requires output_text content; the langchain wrapper encodes everything
    # as input_text → HTTP 400 on turn 2). Instead, maintain a single rolling
    # transcript inside ONE HumanMessage. Each turn, we send:
    #   [SystemMessage(sys_msg_text), HumanMessage(initial_prompt + transcript)]
    # The transcript records every prior tool call + result the agent made.
    # Provider-agnostic — the wrapper only ever sees user (input) content.
    transcript_chunks: List[str] = []
    TRANSCRIPT_CAP = _transcript_cap_chars()  # chars; oldest turns dropped above this
    next_turn_prompt = "Now output your next tool-call JSON object."

    # Index of the oldest transcript chunk still shown. Only ever moves
    # forward, and only when the cap is actually exceeded -- see below.
    kept_from = 0

    def render_transcript(cap: Optional[int] = None) -> str:
        """This agent's own history, bounded, with a prefix that stays put.

        An explicit ``cap`` is the shrinking retry ladder: a one-off render for
        a single request, which must NOT move the shared boundary. Moving it
        would let one empty reply permanently discard history every later turn
        still needs.
        """
        nonlocal kept_from
        persistent = cap is None
        text, moved = render_transcript_window(
            transcript_chunks,
            kept_from=kept_from if persistent else 0,
            cap=TRANSCRIPT_CAP if cap is None else cap,
            next_turn_prompt=next_turn_prompt,
        )
        if persistent:
            kept_from = moved
        return text

    llm = create_langchain_llm(model=model, temperature=0.0)
    llm_for_turns = llm
    native_tools_enabled = False
    if _agent_tool_protocol() == "native":
        try:
            llm_for_turns = llm.bind_tools(_native_tool_specs(done_fields))
            native_tools_enabled = True
            sys_msg_text = sys_msg_text + _NATIVE_TOOLS_NOTE
            next_turn_prompt = "Now make your next tool call."
        except Exception as exc:  # noqa: BLE001
            log(f"# native tool calling unavailable ({type(exc).__name__}: {str(exc)[:200]}); "
                "using the JSON text protocol")
    log(f"# tool protocol: {'native' if native_tools_enabled else 'text'}")
    # The turn after a refused command runs with thinking on, when thinking was
    # switched off through the chat template: in replays this broke repeat
    # loops a small model without thinking could not leave (see
    # cfd_langgraph.llm.caching.build_loop_control_middleware).
    from cfd_langgraph.llm.caching import _thinking_on
    thinking_settings = _thinking_on(llm)
    # True while the agent is repeating itself: set by a repeated or refused
    # call, cleared only by a call that changes the run directory, so thinking
    # stays on for the whole loop rather than for one turn after each refusal.
    last_refused = False
    recent_repeats: List[bool] = []
    repeated_calls: List[str] = []
    quiet_calls: List[str] = []
    session_changed = False
    quiet_warned = False
    stuck_reason = ""
    started = time.time()
    final_payload: Dict[str, Any] = {}
    aborted_reason = ""
    aborted_by_provider = False
    turn = 0
    parse_fail_streak = 0
    MAX_PARSE_FAILS = 3

    # Transient-error patterns from the Codex / generic streaming endpoints.
    # These are recoverable — usually a stream drop, brief 5xx, or rate-limit
    # backoff — and a fresh request normally works.
    _TRANSIENT_PATTERNS = (
        "response ended prematurely",
        "connection aborted",
        "connection reset",
        "remote disconnected",
        "incomplete read",
        "read timed out",
        "timed out",
        "503",
        "502",
        "504",
        "429",
        "rate limit",
        "throttl",
        "service unavailable",
        "temporarily unavailable",
        # claude-agent-sdk subprocess transport dying mid-stream. The CLI exits
        # non-zero writing nothing to stderr, so the only signature is this
        # text. Measured on run oed_20260823_opus_low: all seven candidates
        # died here, and because the message matched none of the patterns above
        # the loop treated it as permanent and broke after ONE attempt while
        # reporting four. The provider wrapper now retries first; this stays as
        # the outer net for the case where the wrapper exhausts its own.
        "command failed with exit code",
        "fatal error in message reader",
    )
    MAX_TRANSIENT_RETRIES = 3

    # When timeout_s <= 0, the wall-clock cap is disabled and only the
    # `max_turns` budget bounds the agentic loop. This matters for slower
    # LLMs (e.g. claude-sonnet-4-6) that haven't finished class_derivation
    # within 30 min but are progressing turn-by-turn within budget.
    wall_clock_enabled = timeout_s > 0
    # No single command may outlive the candidate itself, so the sandbox's own
    # ceiling is trimmed to whatever is left of this fence.
    if wall_clock_enabled:
        sandbox.deadline = started + timeout_s
        # Slot waits are given back, up to twice the fence; the manager's own
        # backstop on this process sits above that (manager/tools.py).
        sandbox.wait_credit_cap = 2.0 * timeout_s

    def _over_fence() -> bool:
        return time.time() - started > timeout_s + sandbox.slot_wait_credit()

    done_refusals = 0
    for turn in range(1, max_turns + 1):
        if wall_clock_enabled and _over_fence():
            aborted_reason = f"timeout after {timeout_s}s"
            log(f"\n# {aborted_reason}")
            break
        if stuck_reason:
            aborted_reason = stuck_reason
            log(f"\n# {aborted_reason}")
            break
        log(f"\n--- turn {turn} ---")
        user_msg_text = initial_user_prompt + render_transcript()
        messages = [
            SystemMessage(content=sys_msg_text),
            HumanMessage(content=user_msg_text),
        ]
        ai_resp = None
        last_exc: Optional[Exception] = None
        tries = 0
        short_retries = 0
        provider_retries = 0
        while True:
            if wall_clock_enabled and _over_fence():
                break
            tries += 1
            try:
                if last_refused and thinking_settings is not None:
                    cap = getattr(llm, "max_tokens", None)
                    ai_resp = llm_for_turns.bind(
                        extra_body=thinking_settings,
                        **({"max_tokens": 2 * cap} if isinstance(cap, int) else {}),
                    ).invoke(messages)
                else:
                    ai_resp = llm_for_turns.invoke(messages)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                # A provider refusing or overloaded (429 / 5xx) gets minutes to
                # recover, honouring its Retry-After; the 2/4/8 s ladder below
                # stays for dropped connections and read timeouts. See
                # cfd_langgraph.llm.retry for the malmo_qwen38flash run this
                # comes from.
                if provider_status(exc) is not None:
                    wait = provider_retry_delay(exc, provider_retries)
                    if wait is None:
                        break
                    if wall_clock_enabled:
                        wait = min(wait, max(0.0, timeout_s + sandbox.slot_wait_credit() - (time.time() - started)))
                    provider_retries += 1
                    log(f"# provider refused the call ({type(exc).__name__}: {str(exc)[:160]}); "
                        f"waiting {wait:.0f}s before retry {provider_retries}/{len(PROVIDER_WAITS_S)}.")
                    time.sleep(wait)
                    continue
                msg = str(exc).lower()
                is_transient = any(p in msg for p in _TRANSIENT_PATTERNS)
                if not is_transient or short_retries >= MAX_TRANSIENT_RETRIES:
                    break
                backoff = 2.0 * (2 ** short_retries)  # 2, 4, 8 s
                short_retries += 1
                log(f"# transient llm error (attempt {tries}/{MAX_TRANSIENT_RETRIES + 1}): "
                    f"{type(exc).__name__}: {str(exc)[:200]}; sleeping {backoff:.1f}s and retrying.")
                time.sleep(backoff)
        if ai_resp is None:
            # attempt+1, not MAX+1: a non-transient error breaks out after the
            # first try, and reporting a fixed "4 attempts" there sent the
            # investigation of run oed_20260823_opus_low looking for a retry
            # exhaustion that had never happened.
            # Recorded so the caller can tell "the provider kept refusing" from
            # "the work failed": the first is not evidence about the idea.
            aborted_by_provider = bool(last_exc is not None and provider_status(last_exc) is not None)
            aborted_reason = (f"llm.invoke raised after {tries} attempt(s): "
                              f"{type(last_exc).__name__ if last_exc else 'Unknown'}: "
                              f"{str(last_exc)[:300] if last_exc else ''}")
            log(f"# {aborted_reason}")
            break
        ai_text = _message_text(ai_resp)
        native_calls = list(getattr(ai_resp, "tool_calls", None) or [])
        if not ai_text and not native_calls:
            # Empty reply: retry with the tool-call impulse countermanded in
            # the SYSTEM message, which is where the tool protocol is
            # described. Measured: a user-turn nudge is not enough, the same
            # words in the system message are.
            #
            # Escalate rather than trying once. On a real run this override
            # recovered 6 of 9 empty replies, but the three it missed were
            # consecutive and ended the candidate at the parse-fail cap, so
            # the case ran with stock SpalartAllmaras and produced nothing.
            # Each retry also shrinks the transcript: MALFORMED_FUNCTION_CALL
            # gets likelier as context grows (these turns follow several 10k
            # source-file reads), so re-sending the identical prompt is the
            # one variation least likely to help.
            finish = (getattr(ai_resp, "response_metadata", {}) or {}).get("finish_reason", "")
            # A reply cut off at the output limit is not a malformed call: the
            # model spent its whole output reasoning. Re-sending nearly the same
            # request buys another full-length reply -- three in a row at
            # 131,072 tokens, ~55 minutes, on malmo_glm53flash_openrouter_20260913
            # -- so that case starts from the shorter transcripts and says why.
            out_of_space = str(finish or "").strip().lower() in {"length", "max_tokens", "max_output_tokens"}
            ladder = ((TRANSCRIPT_CAP // 3, TRANSCRIPT_CAP // 10, TRANSCRIPT_CAP // 30) if out_of_space
                      else (TRANSCRIPT_CAP, TRANSCRIPT_CAP // 3, TRANSCRIPT_CAP // 10))
            for override_attempt, cap in enumerate(ladder, start=1):
                log(f"# empty reply (finish_reason={finish!r}); tool-call override "
                    f"attempt {override_attempt}/3 (transcript cap {cap})")
                try:
                    if native_tools_enabled:
                        # The override below says "no callable tool is
                        # registered", which is false in native mode and
                        # would talk the model out of the one thing it
                        # should do.
                        ai_resp = llm_for_turns.invoke([
                            SystemMessage(content=sys_msg_text + _NATIVE_RETRY_NOTE
                                          + (_OUT_OF_SPACE_NOTE if out_of_space else "")),
                            HumanMessage(content=initial_user_prompt + render_transcript(cap)),
                        ])
                    else:
                        ai_resp = llm.invoke([
                            SystemMessage(content=sys_msg_text + _NO_FUNCTION_CALL_OVERRIDE
                                          + (_OUT_OF_SPACE_NOTE if out_of_space else "")),
                            HumanMessage(content=initial_user_prompt + render_transcript(cap)),
                        ])
                    ai_text = _message_text(ai_resp)
                    native_calls = list(getattr(ai_resp, "tool_calls", None) or [])
                except Exception as exc:
                    log(f"# override retry raised: {type(exc).__name__}: {str(exc)[:200]}")
                    ai_text = ""
                    native_calls = []
                if ai_text or native_calls:
                    break
                finish = (getattr(ai_resp, "response_metadata", {}) or {}).get("finish_reason", "")
        log(f"AI: {ai_text[:1200]}{'…' if len(ai_text) > 1200 else ''}")

        if native_calls:
            first = native_calls[0]
            tool_call = {"tool": str(first.get("name") or "").strip(),
                         "args": dict(first.get("args") or {})}
            log(f"AI tool_call: {json.dumps(tool_call, default=str)[:1200]}")
            if len(native_calls) > 1:
                log(f"# {len(native_calls)} tool calls in one reply; only the first is executed")
                transcript_chunks.append(
                    f"[turn {turn}] (you made {len(native_calls)} tool calls in one reply; only the "
                    f"first, {tool_call['tool']}, was executed. Make one call per turn.)"
                )
        else:
            tool_call = _extract_json_object(ai_text)
        if not tool_call:
            parse_fail_streak += 1
            problem = _tool_call_parse_problem(ai_text)
            log(f"# no tool call read from the reply: {problem or 'reason unknown'}")
            if parse_fail_streak >= MAX_PARSE_FAILS:
                aborted_reason = f"parse-fail streak {parse_fail_streak} reached cap"
                log(f"# {aborted_reason}")
                break
            transcript_chunks.append(
                f"[turn {turn}] (your reply contained no tool call"
                + ("" if native_tools_enabled else " parseable as a tool-call JSON object")
                + (f" -- {problem}" if problem else "")
                + f"; reply contained: {ai_text[:300]!r}). NEXT TURN: "
                + ("call exactly one of the provided tools." if native_tools_enabled
                   else "output a single JSON object {\"tool\":..., \"args\":{...}} only — no prose.")
            )
            continue
        parse_fail_streak = 0
        tool_name = str(tool_call.get("tool", "")).strip()
        tool_args = tool_call.get("args") or {}
        if tool_name == "done":
            payload = tool_args if isinstance(tool_args, dict) else {}
            missing = done_check(payload) if done_check else None
            if missing and done_refusals < DONE_REFUSALS:
                done_refusals += 1
                log(f"# done refused ({done_refusals}/{DONE_REFUSALS}): {missing[:300]}")
                transcript_chunks.append(
                    f"[turn {turn}] done was NOT accepted: {missing} Do that, then call done again.")
                continue
            final_payload = payload
            log(f"# DONE: {json.dumps(final_payload)[:600]}")
            break

        # execute tool
        sandbox.last_call_repeated = False
        sandbox.last_call_changed = False
        try:
            if tool_name == "read_file":
                tool_result = sandbox.read_file(**tool_args)
            elif tool_name == "write_file":
                tool_result = sandbox.write_file(**tool_args)
            elif tool_name == "run_bash":
                tool_result = sandbox.run_bash(**tool_args)
            else:
                tool_result = {"ok": False, "error": _unknown_tool_error(
                    tool_call, native_tools_enabled, from_text=not native_calls)}
        except TypeError as exc:
            tool_result = {"ok": False, "error": f"bad args for {tool_name}: {exc}"}
        except Exception as exc:
            tool_result = {"ok": False, "error": f"tool {tool_name} raised: {exc}"}
        # The budget was stated once, in the brief, and never again: an agent
        # thirty turns in had no way to see how much of it was left.
        if wall_clock_enabled and isinstance(tool_result, dict):
            tool_result["time_left_s"] = max(0, int(timeout_s + sandbox.slot_wait_credit() - (time.time() - started)))
        # Same reasoning as time_left_s: a budget stated once, thirty turns
        # ago, is a budget the agent can no longer see. Solver runs are the
        # scarcer of the two, so they are the one it must not lose track of.
        if solver_budget > 0 and isinstance(tool_result, dict):
            tool_result["solver_runs_left"] = max(
                0, solver_budget - getattr(sandbox, "solver_invocations", 0))
        refusal = sandbox.solver_refusal() if hasattr(sandbox, "solver_refusal") else ""
        if refusal and isinstance(tool_result, dict):
            tool_result["solver_runs_left"] = 0
            tool_result["solver_budget"] = refusal
        # Turns run out too, and an agent that never sees them go simply stops
        # mid-task without reporting anything.
        refused = isinstance(tool_result, dict) and str(
            tool_result.get("error", "")).startswith("refused: this exact command")
        repeated = refused or bool(getattr(sandbox, "last_call_repeated", False))
        if repeated:
            last_refused = True
        elif getattr(sandbox, "last_call_changed", False):
            last_refused = False
        if repeated and thinking_settings is not None:
            log("# the last call repeated an earlier one: thinking stays on until a call changes something")
        recent_repeats = (recent_repeats + [repeated])[-STUCK_WINDOW:]
        shown = (tool_args.get("cmd") or tool_args.get("path") or "") if isinstance(tool_args, dict) else ""
        call_line = f"{tool_name}: {' '.join(str(shown).split())[:160]}"
        if repeated:
            repeated_calls = (repeated_calls + [call_line])[-STUCK_REPEATS:]
        if len(recent_repeats) == STUCK_WINDOW and sum(recent_repeats) >= STUCK_REPEATS:
            distinct = list(dict.fromkeys(repeated_calls))
            stuck_reason = (
                f"stuck: {sum(recent_repeats)} of the last {STUCK_WINDOW} calls repeated an earlier "
                "call with nothing changed in between, so the session was ended early. It kept "
                "repeating: " + " | ".join(distinct[:4]))
        # Reading without acting is counted from the session's first change on,
        # so the opening read of the brief is not cut short.
        # The first such streak only turns thinking on and says so; ending the
        # session at once spent a whole continuation of slau_r8 in 2.5 minutes,
        # when 25 quick reads followed a crash.
        if getattr(sandbox, "last_call_changed", False):
            session_changed = True
            quiet_calls = []
            quiet_warned = False
        elif session_changed:
            quiet_calls.append(call_line)
            if len(quiet_calls) >= NO_CHANGE_LIMIT and not stuck_reason:
                if not quiet_warned:
                    quiet_warned = True
                    quiet_calls = []
                    last_refused = True
                    log(f"# {NO_CHANGE_LIMIT} calls without a change: told to act; thinking stays on until one")
                    if isinstance(tool_result, dict):
                        tool_result["act_now"] = (
                            f"You have made {NO_CHANGE_LIMIT} calls in a row without changing anything in "
                            "your run directory. Stop gathering information: make the change you judge most "
                            "likely to fix the problem, then build and run it to find out. If you cannot, call "
                            f"done and say what is blocking you. Another {NO_CHANGE_LIMIT} calls without a "
                            "change end this session.")
                else:
                    aim = _turn_note(ai_text, limit=500)
                    stuck_reason = (
                        f"stuck: {2 * NO_CHANGE_LIMIT} calls read or searched without changing anything in the "
                        "run directory, after being told to act, so the session was ended early."
                        + (f" What it said it was looking for: {aim}" if aim else "")
                        + " Its last calls: " + " | ".join(quiet_calls[-4:]))
        if isinstance(tool_result, dict):
            turns_left = max_turns - turn
            tool_result["turns_left"] = turns_left
            if turns_left <= FINISH_WARNING_TURNS:
                tool_result["finish_now"] = (
                    f"{turns_left} turn(s) left. Start nothing new. Finish what is in hand and "
                    "call done with what you have, saying in its summary what is incomplete.")
            # The clock runs out too, usually first: slau_r8 had 270 turns but 27
            # minutes left, with its results in hand and its record unwritten.
            elif wall_clock_enabled and timeout_s + sandbox.slot_wait_credit() - (time.time() - started) <= FINISH_WARNING_FRACTION * timeout_s:
                minutes = max(0, int((timeout_s + sandbox.slot_wait_credit() - (time.time() - started)) // 60))
                tool_result["finish_now"] = (
                    f"About {minutes} minute(s) of this session's time left. Start nothing new: write "
                    "what the task needs recorded (the verification record and the report) from what "
                    "you have, then call done, saying in its summary what is incomplete.")

        # Truncate large fields before logging / before they enter the transcript.
        # For build/run output, prefer the TAIL (compile errors land at the end)
        # and never truncate `error_summary` — that's the focused diagnostic.
        compact = dict(tool_result)
        # read_file already pages to fit. This is only a safety net, and it
        # stays honest: keep the head and say where it stops -- never head plus
        # tail, which hid the middle of a file behind truncated=false.
        v = compact.get("content")
        if isinstance(v, str) and len(v) > Sandbox.READ_PAGE_CHARS:
            base = int(compact.get("start") or 0)
            compact["content"] = v[:Sandbox.READ_PAGE_CHARS]
            compact["truncated"] = True
            compact["next_start"] = base + Sandbox.READ_PAGE_CHARS
        for k in ("stdout", "stderr"):
            v = compact.get(k)
            if isinstance(v, str) and len(v) > 6000:
                # Keep the last 6000 chars — error/failure lines are at the tail.
                compact[k] = "…[earlier output elided — last 6000 characters shown]…\n" + v[-6000:]
        log(f"TOOL [{tool_name}] -> {json.dumps({k:(v if not isinstance(v,str) or len(v)<200 else v[:200]+'…') for k,v in compact.items()}, default=str)[:1200]}")

        # Append a single chunk for this turn into the rolling transcript.
        # Bumped from 8000 → 18000 so the agent actually sees the gcc errors
        # (a typical wmake stdout JSON-serializes to ~10–12K chars).
        # Cut to fit by shrinking the output tails, not by slicing the JSON: a
        # slice at 18000 characters could end mid-string and silently drop the
        # END of stderr, which is where a build's error is.
        result_json = json.dumps(compact, default=str, ensure_ascii=False)
        if len(result_json) > 18000:
            for k in ("stdout", "stderr"):
                v = tool_result.get(k)
                if isinstance(v, str) and len(v) > 2000:
                    compact[k] = "…[earlier output elided — last 2000 characters shown]…\n" + v[-2000:]
            result_json = json.dumps(compact, default=str, ensure_ascii=False)
        if len(result_json) > 18000:
            result_json = result_json[:18000] + " …[result cut at 18000 characters]"
        # The agent's own words go back into its history too. Only the call and
        # its result used to, so whatever plan it had stated was gone a turn
        # later.
        note = _turn_note(ai_text)
        transcript_chunks.append(
            (f"[turn {turn}] you wrote: {note}\n" if note else "")
            + f"[turn {turn}] you called {tool_name}({_render_call_args(tool_name, tool_args)}).\n"
            f"[turn {turn}] tool result: {result_json}"
        )

    log_fh.flush()
    log_fh.close()
    duration = int(time.time() - started)
    return {
        "status": "OK" if final_payload else "FAILED",
        "aborted_reason": aborted_reason,
        "provider_error": aborted_by_provider,
        "duration_s": duration,
        "turns_used": turn,
        "solver_invocations": getattr(sandbox, "solver_invocations", 0),
        "trajectory_log": str(trajectory_log),
        "final_payload": final_payload,
        "tool_protocol": "native" if native_tools_enabled else "text",
    }


# ---------------------------------------------------------------------------
# post-hoc artifact validation
# ---------------------------------------------------------------------------

def _find_compiled_artifacts(  # noqa: C901

    run_dir: Path,
    variant_name: str = "",
    agent_case_dir: str = "",
    agent_compiled_so: str = "",
    started_at: float = 0.0,
) -> Dict[str, Any]:
    """
    Locate the .so the agent just compiled, the case dir, and check
    convergence. Only artifacts below <case>/customModels/... are eligible.
    $FOAM_USER_LIBBIN and the OpenFOAM installation are excluded: all source
    and compilation outputs must remain local to the candidate case.

    Generic across modification kinds — turbulence, viscosity, BC class, source,
    or any other custom OpenFOAM derivative; only the file pattern matters.
    """
    candidates: List[Path] = []
    # Trust the claimed .so only when it is under run_dir/customModels.
    if agent_compiled_so:
        ap = Path(agent_compiled_so)
        try:
            rel = ap.resolve().relative_to(run_dir.resolve())
            if "customModels" in rel.parts and ap.is_file() and ap.name.startswith("lib") and ap.suffix == ".so":
                candidates.append(ap)
        except Exception:
            pass
    # Scan any case-local .so under customModels/, regardless of whether
    # the agent used the conventional `platforms/<arch>/` layout or pointed
    # `LIB =` at a sibling directory like `../lib/lib<X>`. Both are valid
    # outputs of `wmake libso`.
    for candidate in run_dir.rglob("customModels/**/lib*.so"):
        try:
            rel = candidate.resolve().relative_to(run_dir.resolve())
        except Exception:
            continue
        # Reject symlinks that resolve outside the case-local tree.
        if "customModels" in rel.parts:
            candidates.append(candidate)

    if started_at > 0:
        # Filter to .so files modified DURING this run only — avoid stale.
        fresh = [p for p in candidates if p.is_file() and p.stat().st_mtime >= started_at - 5]
        candidates = fresh
    # A text file named lib*.so is not compilation evidence. Read only the
    # header; real OpenFOAM libraries can be large.
    def _has_elf_header(path: Path) -> bool:
        try:
            with path.open("rb") as fh:
                return fh.read(4) == b"\x7fELF"
        except OSError:
            return False

    candidates = [p for p in candidates if p.is_file() and _has_elf_header(p)]

    # Variant-name preference: a .so whose basename mentions the variant_name
    # is much more likely to be ours than a random match.
    so: Optional[Path] = None
    if variant_name:
        slug = re.sub(r"[^A-Za-z0-9]+", "", variant_name.lower())
        scored = []
        for p in candidates:
            base = re.sub(r"[^A-Za-z0-9]+", "", p.stem.lower())
            score = 0
            if slug and slug in base:
                score = 2
            elif slug and any(slug[i:i+4] in base for i in range(0, max(1, len(slug) - 3))):
                score = 1
            scored.append((score, p.stat().st_mtime, p))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        if scored and scored[0][0] > 0:
            so = scored[0][2]
    if so is None and candidates:
        # Fall back to most-recent .so overall.
        so = max(candidates, key=lambda p: p.stat().st_mtime)

    class_name = ""
    if so:
        m = re.match(r"lib(.+)\.so$", so.name)
        if m:
            class_name = m.group(1)

    # Derive case_dir. Prefer case-local (.so under <case>/customModels/...).
    # Otherwise, trust agent_case_dir if it points at a valid OpenFOAM case
    # under run_dir.
    case_dir: Optional[Path] = None
    if so:
        cm = next((p for p in so.parents if p.name == "customModels"), None)
        if (
            cm
            and (cm.parent / "constant").is_dir()
            and (cm.parent / "system" / "controlDict").is_file()
        ):
            case_dir = cm.parent
    if case_dir is None and agent_case_dir:
        cand = Path(agent_case_dir)
        try:
            if cand.is_dir() and (cand / "constant").is_dir() and (cand / "system").is_dir():
                # only accept if inside the run_dir (sandbox)
                cand.resolve().relative_to(run_dir.resolve())
                case_dir = cand
        except Exception:
            pass
    if case_dir is None:
        # Last resort: scan run_dir for the first OpenFOAM case dir.
        for d in run_dir.rglob("*"):
            if not d.is_dir():
                continue
            if (d / "constant").is_dir() and (d / "system").is_dir() and (d / "system" / "controlDict").is_file():
                case_dir = d
                break

    converged = False
    if case_dir is not None:
        control_text = (case_dir / "system" / "controlDict").read_text(
            encoding="utf-8", errors="replace"
        )
        app_match = re.search(r"(?m)^\s*application\s+([^;\s]+)\s*;", control_text)
        application = app_match.group(1) if app_match else ""
        # The same logs the manager's own check reads (tools._solver_logs):
        # log.<application> first, then every other log.* newest first, the
        # OpenFOAM banner below telling solver output from the rest. Agents
        # name their runs -- log.pimpleFoam.endpoint after a fit -- and on
        # cylinder_dev_r3 a candidate scoring 13.0% against a 33.7% baseline
        # was marked "did not reach End" for that name alone.
        named = [case_dir / f"log.{application}"] if application else []
        others = sorted((q for q in case_dir.glob("log.*") if q.is_file() and q not in named),
                        key=lambda q: q.stat().st_mtime, reverse=True)
        candidate_logs = [q for q in named if q.is_file()] + others
        for log in candidate_logs:
            if not log.is_file():
                continue
            try:
                text = log.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            tail = text[-8000:]
            if (
                "OpenFOAM" in text[:8000]
                and "ExecutionTime" in tail
                and re.search(r"(?m)^\s*End\s*$", tail)
                and "FOAM FATAL" not in tail
            ):
                converged = True
                break
    return {
        "compiled_so": str(so) if so else "",
        "case_dir": str(case_dir) if case_dir else "",
        "class_name": class_name,
        "converged": converged,
    }


# ---------------------------------------------------------------------------
# top-level run
# ---------------------------------------------------------------------------

def run(
    *,
    hypothesis: str,
    plan: str = "",
    variant_name: str,
    run_dir: Path,
    starter_case: Path,
    starter_root: Optional[Path] = None,
    topic: str,
    output_path: Path,
    model: str,
    timeout_s: int,
    max_turns: int,
    solver_budget: int = 0,
    prior_attempt: str = "",
    repair_goal: str = "",
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    if not starter_case.exists():
        out = {"status": "FAILED", "error": f"starter_case not found: {starter_case}"}
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    repo_root = Path(__file__).resolve().parent.parent
    started_at = time.time()
    continuing = bool(str(prior_attempt or "").strip() or str(repair_goal or "").strip())
    loop = run_agent_loop(
        repo_root=repo_root,
        hypothesis=hypothesis,
        plan=plan,
        variant_name=variant_name,
        run_dir=run_dir,
        starter_case=starter_case,
        starter_root=starter_root,
        topic=topic,
        model=model,
        max_turns=max_turns,
        timeout_s=timeout_s,
        solver_budget=solver_budget,
        prior_attempt=prior_attempt,
        repair_goal=repair_goal,
        done_check=_compiled_library_check,
    )
    # Use the claimed case_dir and variant_name to find a fresh case-local
    # .so. Outputs in $FOAM_USER_LIBBIN are never accepted.
    final_payload = loop.get("final_payload") or {}
    agent_case = str(final_payload.get("case_dir", "") or "")
    agent_so = str(final_payload.get("compiled_so", "") or "")
    artifacts = _find_compiled_artifacts(
        run_dir,
        variant_name=variant_name,
        agent_case_dir=agent_case,
        agent_compiled_so=agent_so,
        # The staleness filter exists to reject a library left behind by an
        # earlier, different build. On a continuation or a repair the earlier
        # build is this candidate's own work and is exactly what we want the
        # agent to reuse -- filtering it out would report FAILED for a
        # continuation that finished the fit without needing to recompile,
        # which is the common case. Scoping to this run_dir's customModels,
        # the ELF-header check, and the clean-solver-log requirement for
        # `converged` all still apply.
        started_at=0.0 if continuing else started_at,
    )
    success = bool(artifacts.get("compiled_so")) and artifacts.get("converged")
    result = {
        "status": "OK" if success else "FAILED",
        "duration_s": loop.get("duration_s", 0),
        "turns_used": loop.get("turns_used", 0),
        "solver_invocations": loop.get("solver_invocations", 0),
        "aborted_reason": loop.get("aborted_reason", ""),
        "provider_error": bool(loop.get("provider_error")),
        "case_dir": artifacts.get("case_dir") or "",
        "class_name": artifacts.get("class_name") or variant_name,
        "compile_ok": bool(artifacts.get("compiled_so")),
        "converged": bool(artifacts.get("converged")),
        "compiled_so": artifacts.get("compiled_so") or "",
        "compiled_model_name": artifacts.get("class_name") or variant_name,
        "compiled_model_description": hypothesis[:240],
        "compiled_case_dir": artifacts.get("case_dir") or "",
        "trajectory_log": loop.get("trajectory_log", ""),
        "agent_final_payload": loop.get("final_payload", {}),
    }
    if not success:
        if not artifacts.get("compiled_so"):
            result["error"] = "no fresh case-local .so produced under customModels/"
        elif not artifacts.get("converged"):
            result["error"] = "compiled .so but no solver log in the case reached End"
        else:
            result["error"] = "unknown agentic failure"
        result["compile_error_hint"] = result["error"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Agentic OpenFOAM code-mod runner (provider-agnostic).")
    parser.add_argument("--hypothesis", required=True, type=str)
    parser.add_argument("--variant-name", required=True, type=str)
    parser.add_argument("--run-dir", required=True, type=str)
    parser.add_argument("--starter-case", required=True, type=str)
    parser.add_argument("--starter-root", default="", type=str,
                        help="The study's starter folder, readable in full by the agent.")
    parser.add_argument("--topic", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--model", default="", type=str,
                        help="Model name; defaults to env CFD_SCIENTIST_MODEL or gpt-5.4")
    parser.add_argument("--timeout", default=0, type=int,
                        help="Wall-clock timeout in seconds for the agentic loop. "
                             "0 (default) disables the wall-clock cap and bounds the loop only by --max-turns. "
                             "Set a positive value if you want a hard wall-clock fence.")
    parser.add_argument("--plan", default="", type=str,
                        help="Optional strategy steps: what to read, what to fit or optimise, "
                             "and what the fitted result becomes. When empty, the hypothesis "
                             "is the whole instruction.")
    parser.add_argument("--max-turns", default=120, type=int)
    parser.add_argument("--solver-budget", default=0, type=int,
                        help="Solver runs left for the WHOLE search, shared with every\nother candidate. 0 leaves it unstated.")
    parser.add_argument("--prior-attempt", default="", type=str,
                        help="What an earlier attempt at this same candidate did and why it "
                             "stopped. Turns this into a CONTINUATION: the agent is told to "
                             "inspect and build on the work already in the run dir rather than "
                             "start over, the trajectory log is appended instead of truncated, "
                             "and a library compiled by the earlier attempt is accepted.")
    parser.add_argument("--repair-goal", default="", type=str,
                        help="A specific, diagnosed defect to fix in an existing candidate. "
                             "Replaces the build deliverable with a bounded repair task that "
                             "may touch our own plumbing but never the mesh, physics, endTime "
                             "or the closure under test.")
    args = parser.parse_args()

    model = args.model.strip() or os.environ.get("CFD_SCIENTIST_MODEL", "").strip() \
        or os.environ.get("FOAMAGENT_MODEL_VERSION", "").strip() or "gpt-5.4"

    result = run(
        hypothesis=args.hypothesis,
        plan=args.plan,
        variant_name=args.variant_name,
        run_dir=Path(args.run_dir).expanduser().resolve(),
        starter_case=Path(args.starter_case).expanduser().resolve(),
        starter_root=(Path(args.starter_root).expanduser().resolve()
                      if str(args.starter_root).strip() else None),
        topic=args.topic,
        output_path=Path(args.output).expanduser().resolve(),
        model=model,
        timeout_s=args.timeout,
        max_turns=args.max_turns,
        solver_budget=args.solver_budget,
        prior_attempt=args.prior_attempt,
        repair_goal=args.repair_goal,
    )
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("agent_final_payload",)}, indent=2, default=str))
    return 0 if result.get("status") == "OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
