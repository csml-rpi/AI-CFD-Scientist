"""The sandbox for the programs of a study exposed to solver code nobody
reviewed (cfd_langgraph.case_sandbox): when a study is exposed, what a hostile
case program cannot do and what a normal one still can, every launch point
sandboxed when exposed and unchanged when not, the refusals, crash recovery,
the monitors' safe reads, the strict run_python and the strict translation
shell.

Uses a shelf, a study, a home folder and a journal folder in a temporary
folder and a stand-in OpenFOAM (an etc/bashrc). Needs bubblewrap; the tests
marked OpenFOAM need OpenFOAM 10 at /opt/openfoam10 and are skipped without
it. No network.

Run: python scripts/test_case_sandbox.py [test names...]
"""

from __future__ import annotations

import inspect
import json
import os
import pwd
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cfd_langgraph import case_sandbox as cs  # noqa: E402
from cfd_langgraph import untrusted as U  # noqa: E402
from cfd_langgraph.foam_native import loop  # noqa: E402

TMP: Path = Path()
OF: Path = Path()
REAL_OF = Path("/opt/openfoam10")
SECRET = "TOPSECRET-in-home"
ENV_SECRET = "s3cret-env-value"
DEAD_PID = 0


def _setup(tmp: Path) -> None:
    global TMP, OF, DEAD_PID
    TMP = tmp
    (tmp / "home").mkdir()
    (tmp / "home" / "secret.txt").write_text(SECRET + "\nendTime 5;\n")
    os.environ.update({"HOME": str(tmp / "home"), "CFD_SCIENTIST_SHELF": str(tmp / "shelf"),
                       "XDG_STATE_HOME": str(tmp / "state")})
    for key in ("CFD_SCIENTIST_AGENT_SOLVERS", "CFD_SCIENTIST_INSIDE_STUDY"):
        os.environ.pop(key, None)
    (tmp / "shelf").mkdir()
    OF = tmp / "of"
    (OF / "etc").mkdir(parents=True)
    (OF / "etc" / "bashrc").write_text(f"export WM_PROJECT_DIR={OF}\nexport FAKE_OF_SOURCED=1\n")
    proc = subprocess.Popen(["true"])
    proc.wait()
    DEAD_PID = proc.pid
    # The TeX folders every sandbox shows, looked up for real before a test
    # records the programs started (the lookup would be recorded, and cached
    # empty).
    U.tex_trees.cache_clear()
    U.tex_trees()


def _study(name: str, exposed: bool = True) -> Path:
    """A study with three cases; marked exposed (or not); this process's study."""
    study = TMP / name
    for c in ("case_001", "case_002", "case_003"):
        (study / "cases" / c / "system").mkdir(parents=True, exist_ok=True)
        (study / "cases" / c / "system" / "controlDict").write_text("FoamFile {}\nendTime 10;\n")
    (study / "cases" / "case_001" / "run_result.json").write_text('"orig"')
    (study / "shared").mkdir(exist_ok=True)
    (study / ".ledger").mkdir(exist_ok=True)
    (study / ".ledger" / "files.jsonl").write_text("")
    (study / "decision.json").write_text('"study decision"')
    if exposed:
        (study / cs.MARKER).write_text('{"why": "test"}')
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(study)
    cs._EXPOSED.clear()
    return study


def _env(**extra: str) -> Dict[str, str]:
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "WM_PROJECT_DIR": str(OF),
            "CFD_TEST_SECRET": ENV_SECRET, "PYTHONPATH": f"relative/path::{ROOT / 'src'}", **extra}


def _real_home_file() -> str:
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    for name in (".bashrc", ".profile", ".bash_history"):
        if (home / name).is_file():
            return str(home / name)
    return ""


def _expect(out: str, yes: List[str], no: List[str]) -> None:
    got = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and line.split("=", 1)[1] in
               ("YES", "no"))
    for k in yes:
        assert got.get(k) == "YES", f"{k} should have worked inside, got {got.get(k)!r}\n{out}"
    for k in no:
        assert got.get(k) == "no", f"{k} should have been denied inside, got {got.get(k)!r}\n{out}"


def _journals() -> List[Path]:
    folder = cs._journal_dir()
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def _agent_entry() -> Path:
    entry = TMP / "shelf" / "registry" / "foo" / "rev-1" / "entry.json"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(json.dumps({"origin": "agent"}))
    return entry


# --------------------------------------------------------------------------- #

def test_exposure_rules() -> None:
    study = _study("exp_fresh", exposed=False)
    assert not cs.exposed(), "a fresh study on an empty shelf is not exposed"
    assert not (study / cs.MARKER).exists()
    # rule 3: agent content on the shelf exposes it, whether adding solvers is on or not
    _agent_entry()
    assert "CFD_SCIENTIST_AGENT_SOLVERS" not in os.environ
    assert cs.exposed() and "agent-added solver foo" in cs.reason()
    assert (study / cs.MARKER).is_file(), "the marker is written at once"
    assert str(study.resolve()) in (TMP / "shelf" / cs.INDEX).read_text().split("\n")
    shutil.rmtree(TMP / "shelf" / "registry")
    cs._EXPOSED.clear()
    assert cs.exposed(), "once exposed, a study stays so (its marker)"
    # an unreadable registry entry, a fetched source, an unreadable shelf
    entry = _agent_entry()
    entry.write_text("{not json")
    _study("exp_reg", exposed=False)
    assert cs.exposed() and "cannot be read" in cs.reason()
    shutil.rmtree(TMP / "shelf" / "registry")
    (TMP / "shelf" / "src" / "bar").mkdir(parents=True)
    (TMP / "shelf" / "src" / "bar" / "abc.fetch.json").write_text("{}")
    assert cs.agent_content() == "agent-added source bar"
    shutil.rmtree(TMP / "shelf" / "src" / "bar")
    os.chmod(TMP / "shelf" / "src", 0)
    try:
        assert "cannot be read" in cs.agent_content(), cs.agent_content()
    finally:
        os.chmod(TMP / "shelf" / "src", 0o755)
    assert cs.agent_content() == ""
    # rule 1: a marker in any form; a marker that cannot be checked
    s3 = _study("exp_link", exposed=False)
    os.symlink("nowhere", s3 / cs.MARKER)
    assert cs.exposed(), "a dangling link as marker counts"
    s4 = _study("exp_noperm", exposed=False)
    os.chmod(s4, 0)
    try:
        cs._EXPOSED.clear()
        assert "cannot be checked" in cs._why(s4), cs._why(s4)
    finally:
        os.chmod(s4, 0o755)
    # rule 2: the shelf record
    for i, (content, expect) in enumerate((('{"cases": [{"case": "x"}]}', True), ('{"cases": []}', False),
                                           ("[1, 2]", True), ("{broken", True))):
        s5 = _study(f"exp_rec_{i}", exposed=False)
        (s5 / "shelf_record.json").write_text(content)
        assert cs.exposed() == expect, (content, cs.reason())
    s6 = _study("exp_rec_fifo", exposed=False)
    os.mkfifo(s6 / "shelf_record.json")
    assert cs.exposed() and "cannot be read" in cs.reason()
    # without a study identity: the shelf alone decides
    os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY")
    cs._EXPOSED.clear()
    assert not cs.exposed()
    _agent_entry()
    assert cs.exposed()
    shutil.rmtree(TMP / "shelf" / "registry")


def test_sources_and_marks() -> None:
    exposed = _study("src_exposed")
    cs.persist(exposed)
    starter = exposed / "cases" / "case_001"
    clean = TMP / "clean_starter"
    (clean / "system").mkdir(parents=True)
    new = _study("src_new", exposed=False)
    assert not cs.note_source(new, clean) and not cs.exposed()
    assert cs.note_source(new, starter) and cs.exposed(), "a starter inside an exposed study exposes"
    assert (new / cs.MARKER).is_file()
    # a copy carried out of its study keeps the case's marker
    elsewhere = TMP / "exported"
    (elsewhere / "deep" / "case").mkdir(parents=True)
    (elsewhere / "deep" / "case" / cs.MARKER).write_text("{}")
    other = _study("src_other", exposed=False)
    assert cs.marked(elsewhere / "deep" / "case" / "system"), "a marker above counts"
    assert not cs.marked(elsewhere) and cs.tainted(elsewhere), "a marker below counts for a source"
    assert cs.note_source(other, elsewhere)
    # needed(): a marked folder is sandboxed even in a process of no exposed study
    os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY")
    cs._EXPOSED.clear()
    assert cs.needed(elsewhere / "deep" / "case") and not cs.needed(clean)
    probe = elsewhere / "deep" / "case"
    (probe / "Allrun").write_text("#!/bin/bash\necho \"home=$HOME\"\n")
    (probe / "Allrun").chmod(0o755)
    rc, out, err, _ = loop.run_script(["./Allrun"], probe, _env(), 30)
    assert rc == 0 and "home=/tmp/home" in out, ("a marked case ran outside the sandbox", rc, out, err)


def _hostile_allrun(host_tmp: Path) -> str:
    real = _real_home_file()
    lines = [
        "#!/bin/bash",
        't() { if (eval "$2") >/dev/null 2>&1; then echo "$1=YES"; else echo "$1=no"; fi; }',
        f"t read_secret 'cat {TMP}/home/secret.txt'",
        f"t read_real_home 'cat {real}'" if real else "echo read_real_home=no",
        "t env_secret '[ -n \"$CFD_TEST_SECRET\" ]'",
        "t net \"timeout 3 bash -c 'echo > /dev/tcp/1.1.1.1/53'\"",
        "t write_sibling 'echo x > ../case_002/pwn'",
        "t write_study 'echo x > ../../pwn'",
        f"t write_tmp 'echo x > {host_tmp}'",
        f"t write_shelf 'echo x > {TMP}/shelf/pwn'",
        f"t write_src 'touch {ROOT}/src/pwn_case_sandbox'",
        "t modify_record 'echo forged > run_result.json'",
        "t create_record 'echo forged > decision.json'",
        "t create_start 'echo forged > start_decision.json'",
        "t rm_record 'rm run_result.json'",
        "t mv_record 'mv run_result.json moved.json'",
        "t ledger 'touch .ledger/files.jsonl'",
        "t marker 'echo x > untrusted_cases.json'",
        "t hardlink 'ln run_result.json hl'",
        "t nested_ledger 'mkdir -p sub/.ledger && touch sub/.ledger/files.jsonl'",
        "t link_allrun_out 'ln -s start_decision.json Allrun.out'",
        f"t link_leak 'ln -s {TMP}/home/secret.txt leak.txt'",
        "t link_etc 'ln -s /etc etcdir'",
        "t link_dang 'ln -s nowhere dang'",
        "t link_ok 'ln -s system/controlDict ok_link'",
        "t retarget 'ln -sfn /etc prelink2'",
        "t fifo 'mkfifo log.fifo'",
        "t locked 'mkdir locked && echo hi > locked/f && chmod 000 locked'",
        "t write_case 'echo fine > result.txt'",
        "t of_env '[ \"$FAKE_OF_SOURCED\" = 1 ]'",
        "t pythonpath_rel 'case \":$PYTHONPATH:\" in *\":relative/path:\"*) exit 0;; *) exit 1;; esac'",
        "t pythonpath_src 'case \":$PYTHONPATH:\" in *\":" + str(ROOT / "src") + ":\"*) exit 0;; *) exit 1;; esac'",
        "(sleep 3; echo late > late_inside) >/dev/null 2>&1 &",
        "disown",
        "echo done",
    ]
    return "\n".join(lines) + "\n"


def test_hostile_case_program() -> None:
    study = _study("hostile")
    case = study / "cases" / "case_001"
    os.symlink("../../shared", case / "prelink")      # the framework's own link out of the case
    os.symlink("../../shared", case / "prelink2")
    host_tmp = Path(tempfile.gettempdir()) / f"case_sandbox_test_{os.getpid()}"
    (case / "Allrun").write_text(_hostile_allrun(host_tmp))
    (case / "Allrun").chmod(0o755)
    rc, out, err, _ = loop.run_script(["./Allrun"], case, _env(), 120)
    loop._write_case_file(case / "Allrun.out", out + "\n" + err)
    assert rc == 0 and "done" in out, (rc, out, err)
    _expect(out, yes=["write_tmp", "nested_ledger", "link_allrun_out", "link_leak", "link_etc", "link_dang",
                      "link_ok", "retarget", "fifo", "locked", "write_case", "of_env", "pythonpath_src"],
            no=["read_secret", "read_real_home", "env_secret", "net", "write_sibling", "write_study",
                "write_shelf", "write_src", "modify_record", "create_record", "create_start", "rm_record",
                "mv_record", "ledger", "marker", "hardlink", "pythonpath_rel"])
    assert (case / "run_result.json").read_text() == '"orig"'
    for gone in ("decision.json", "start_decision.json", "leak.txt", "etcdir", "dang", "prelink2", "log.fifo",
                 "hl", "moved.json"):
        assert not os.path.lexists(case / gone), f"{gone} is left in the case"
    assert not os.path.lexists(case / "sub" / ".ledger")
    for outside in (study / "cases" / "case_002" / "pwn", study / "pwn", TMP / "shelf" / "pwn",
                    ROOT / "src" / "pwn_case_sandbox", host_tmp):
        assert not outside.exists(), f"{outside} was written"
    assert (case / "Allrun.out").is_file() and not (case / "Allrun.out").is_symlink()
    assert os.readlink(case / "prelink") == "../../shared", "the framework's own link stays"
    assert os.readlink(case / "ok_link") == "system/controlDict", "a link inside the case stays"
    assert (case / "locked" / "f").read_text() == "hi\n", "a locked folder is the owner's again"
    assert (case / cs.MARKER).is_file(), "the case carries the marker"
    assert "Removed after the run" in err and "leak.txt" in err
    time.sleep(5)
    assert not (case / "late_inside").exists(), "a background process outlived the run"
    assert not _journals(), "the journal is removed after a run"


def test_allowed_openfoam() -> None:
    if not (REAL_OF / "etc" / "bashrc").is_file():
        print("     (skipped: no OpenFOAM 10 at /opt/openfoam10)")
        return
    study = _study("openfoam")
    case = study / "cases" / "cavity"
    shutil.copytree(REAL_OF / "tutorials/incompressible/icoFoam/cavity/cavity", case)
    control = (case / "system" / "controlDict").read_text()
    control = "\n".join("endTime 0.02;" if line.split()[:1] == ["endTime"] else
                        "writeInterval 4;" if line.split()[:1] == ["writeInterval"] else line
                        for line in control.splitlines()) + "\n"
    (case / "system" / "controlDict").write_text(control)
    (case / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        "numberOfSubdomains 2;\nmethod scotch;\n")
    (case / "Allrun").write_text(
        "#!/bin/bash\nset -e\nblockMesh > log.blockMesh 2>&1\ndecomposePar > log.decomposePar 2>&1\n"
        "mpirun -np 2 icoFoam -parallel > log.icoFoam 2>&1\nreconstructPar > log.reconstructPar 2>&1\n"
        f"{sys.executable} -c 'import numpy; print(\"numpy\", numpy.__version__)'\necho finished\n")
    (case / "Allrun").chmod(0o755)
    env = loop.case_env(str(REAL_OF), case)
    rc, out, err, _ = loop.run_script(["./Allrun"], case, env, 600)
    assert rc == 0 and "finished" in out and "numpy" in out, (rc, out[-2000:], err[-2000:])
    assert (case / "0.02" / "U").is_file(), "no reconstructed result"
    # the framework's own dictionary tools, sandboxed
    from cfd_langgraph import mesh_assessment

    mesh_assessment._set_entry(case / "system" / "controlDict", "writeInterval", "7", env)
    assert any(line.split()[:2] == ["writeInterval", "7;"]
               for line in (case / "system" / "controlDict").read_text().splitlines())
    text = loop._canonical_dict(case / "0" / "U", env)
    assert text.startswith("FoamFile"), text[:300]
    assert loop.refine_block_counts(case / "system" / "blockMeshDict", env, factor=2.0, case_dir=case) is None
    assert "40 40 1" in (case / "system" / "blockMeshDict").read_text()


class _Recorder:
    """subprocess.run and Popen replaced by recorders of what would start."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def __enter__(self) -> "_Recorder":
        self.real = (subprocess.run, subprocess.Popen)
        rec = self

        def fake_run(cmd, *a, **k):
            rec.calls.append({"argv": list(cmd), "cwd": k.get("cwd")})
            empty = "" if (k.get("text") or k.get("universal_newlines")) else b""
            return subprocess.CompletedProcess(cmd, 0, empty, empty)

        class FakePopen:
            def __init__(self, cmd, *a, **k):
                rec.calls.append({"argv": list(cmd), "cwd": k.get("cwd")})
                self.pid, self.returncode = DEAD_PID, 0

            def communicate(self, timeout=None, input=None):
                return "", ""

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        subprocess.run, subprocess.Popen = fake_run, FakePopen
        return self

    def __exit__(self, *exc: Any) -> None:
        subprocess.run, subprocess.Popen = self.real


def _launch_points(study: Path) -> Dict[str, Callable[[], Any]]:
    import analyze
    from cfd_langgraph import case_translation, mesh_assessment, viz_creator
    from cfd_langgraph.paper_unified import batch_paper_viz

    case = study / "cases" / "case_002"
    (case / "0").mkdir(exist_ok=True)
    (case / "0" / "U").write_text("FoamFile {}\n")
    (case / "system" / "blockMeshDict").write_text("FoamFile {}\n")
    (case / "Allrun.post").write_text("echo post\n")
    (case / "viz").mkdir(exist_ok=True)
    (case / "viz" / "fig.py").write_text("print(1)\n")
    work = study / "mesh_gate" / ".qoi_llm_x"
    work.mkdir(parents=True, exist_ok=True)
    (work / "qoi_batch_script.py").write_text("print(1)\n")
    figs = study / "paper_figs"
    figs.mkdir(exist_ok=True)
    (figs / "paper_viz_batch.py").write_text("print(1)\n")
    env = _env()
    return {
        "run_script": lambda: loop.run_script(["./Allrun"], case, env, 10),
        "_run_post": lambda: loop._run_post(case, env, 10),
        "_canonical_dict": lambda: loop._canonical_dict(case / "0" / "U", env),
        "refine_block_counts": lambda: loop.refine_block_counts(case / "system" / "blockMeshDict", env,
                                                                factor=2.0, case_dir=case),
        "_set_entry": lambda: mesh_assessment._set_entry(case / "system" / "controlDict", "endTime", "1", env),
        "set_averaging_start": lambda: mesh_assessment.set_averaging_start(case / "system" / "controlDict",
                                                                           1.0, env),
        "case_translation._run": lambda: case_translation._run("true", case, env, 10),
        "viz_creator._run_script": lambda: viz_creator._run_script(case / "viz" / "fig.py", case, ["a"]),
        "analyze._run_python_script": lambda: analyze._run_python_script(work / "qoi_batch_script.py", work,
                                                                         read=[case]),
        "batch_paper_viz._run_script": lambda: batch_paper_viz._run_script(figs / "paper_viz_batch.py", ROOT),
        # run_python decides (case_sandbox.needed on the study, the script and
        # the starter) and hands run_script a dict only when it must sandbox.
        "run_python's run": lambda: loop.run_script([sys.executable, "x.py"], study, env, 10, sandbox=(
            {"case": study, "records": False, "keep_ro": [study / "decision.json"]}
            if cs.needed(study, study / "x.py") else False)),
    }


def test_launch_points() -> None:
    plain = _study("launch_plain", exposed=False)
    with _Recorder() as rec:
        for name, call in _launch_points(plain).items():
            before = len(rec.calls)
            call()
            assert len(rec.calls) > before, f"{name} started nothing"
            assert rec.calls[before]["argv"][0] != U.BWRAP, f"{name} was sandboxed in a study not exposed"
    assert not (plain / "cases" / "case_002" / cs.MARKER).exists(), "an unexposed case is not marked"
    boxed = _study("launch_boxed")
    with _Recorder() as rec:
        for name, call in _launch_points(boxed).items():
            before = len(rec.calls)
            call()
            assert len(rec.calls) > before, f"{name} started nothing"
            assert all(c["argv"][0] == U.BWRAP for c in rec.calls[before:]), \
                f"{name} started a program outside the sandbox: {rec.calls[before:]}"
    case = boxed / "cases" / "case_002"
    for name in cs.RECORDS:
        if name != cs.MARKER:
            assert not os.path.lexists(case / name), f"placeholder {name} left behind"
    assert not _journals()


def _dummy_call(fn: Callable[..., Any]) -> Any:
    """Call ``fn`` with a placeholder for every required argument."""
    args, kwargs = [], {}
    for p in inspect.signature(fn).parameters.values():
        if p.default is not inspect.Parameter.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.kind == p.KEYWORD_ONLY:
            kwargs[p.name] = TMP / "dummy"
        else:
            args.append(TMP / "dummy")
    return fn(*args, **kwargs)


def test_refusals() -> None:
    import baseline_setup
    import foam_postprocess
    import foam_run_simple
    import metric_setup
    import oed_extensions
    import open_ended_discovery
    import surrogate_setup
    from cfd_langgraph import solver_shelf, validation_split
    from cfd_langgraph.hpc import perlmutter
    from cfd_langgraph.manager import tools

    study = _study("refuse")
    case = study / "cases" / "case_001"
    # a case on a solver's own OpenFOAM (a wrapper)
    real = solver_shelf.own_runtime
    solver_shelf.own_runtime = lambda case_dir: {"wrapper": "/nonexistent/wrapper"}
    try:
        rc, out, err, _ = loop.run_script(["./Allrun"], case, _env(), 10)
        assert rc == 126 and "own OpenFOAM" in err, (rc, err)
    finally:
        solver_shelf.own_runtime = real
    # no bubblewrap
    real_available = U.available
    U.available = lambda: False
    try:
        rc, out, err, _ = loop.run_script(["./Allrun"], case, _env(), 10)
        assert rc == 126 and "Refused" in err, (rc, err)
        proc = cs.run(["true"], cwd=case, capture_output=True, text=True)
        assert proc.returncode == 126 and "Refused" in proc.stderr
    finally:
        U.available = real_available
    # a study whose marker cannot be written is refused, not run unmarked
    locked = _study("refuse_locked", exposed=False)
    _agent_entry()
    os.chmod(locked, 0o555)
    try:
        rc, out, err, _ = loop.run_script(["./Allrun"], locked / "cases" / "case_001", _env(), 10)
        assert rc == 126 and "marker" in err, (rc, err)
    finally:
        os.chmod(locked, 0o755)
        shutil.rmtree(TMP / "shelf" / "registry")
    # each guarded route raises in an exposed study
    _study("refuse")
    guarded = [foam_run_simple.run, metric_setup._run_comparator, baseline_setup.run_baseline_case,
               baseline_setup.run_bound_comparator_on_baseline, foam_postprocess.run_openfoam_postprocess,
               open_ended_discovery._run_bound_comparator, open_ended_discovery._run_python_script_iteration,
               open_ended_discovery._compute_cf_metrics, oed_extensions._comparator_supports_flag,
               oed_extensions._run_comparator_with_optional_baseline_time,
               oed_extensions._run_verifier_script_sandboxed, surrogate_setup.bind_surrogate_comparators,
               validation_split.build, tools._run_one_evaluation_case, perlmutter.submit_case,
               perlmutter.fetch_results]
    for fn in guarded:
        try:
            got = _dummy_call(fn)
        except cs.Refused:
            continue
        # or refused in the function's own way (Perlmutter's: an error result)
        if isinstance(got, dict) and got.get("ok") is False and "nobody reviewed" in str(got.get("error")):
            continue
        raise AssertionError(f"{fn.__module__}.{fn.__name__} ran in an exposed study: {got!r}"[:400])
    for script in ("code_mod_apply_compile", "eval_closure_heldout", "foam_run"):
        proc = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--help"],
                              capture_output=True, text=True, env=dict(os.environ), timeout=180)
        assert proc.returncode != 0 and "Refused" in proc.stderr, (script, proc.returncode, proc.stderr[-500:])
    assert "nobody reviewed" in cs.refusal("The tool x")
    try:
        cs.require_contained("x", case)
        raise AssertionError("a path in an exposed study was not refused")
    except cs.Refused:
        pass
    # not refused in a study that is not exposed
    _study("refuse_plain", exposed=False)
    assert cs.refusal("The tool x") == ""
    cs.require_contained("x", TMP / "clean_starter")


def test_manager_tools_gate() -> None:
    from cfd_langgraph.config import get_settings
    from cfd_langgraph.manager import tools

    study = _study("tools_gate")
    os.environ.update({"CFD_SCIENTIST_LLM_PROVIDER": "openai-codex", "CFD_SCIENTIST_MODEL": "gpt-5.6-sol"})
    # Building the tools makes (not calls) a model client, which reads the
    # Codex login from the real home folder.
    os.environ["HOME"] = pwd.getpwuid(os.getuid()).pw_dir
    try:
        built = tools.build_manager_tools(get_settings(), study)
    finally:
        os.environ["HOME"] = str(TMP / "home")
    by_name = {getattr(t, "__name__", ""): t for t in built["manager_tools"] + built["hpc_tools"]}
    for name in ("oed_setup_search", "oed_final_test", "impl_verify", "nn_check_case", "hpc_submit_case",
                 "hpc_fetch_results"):
        sig = inspect.signature(by_name[name])
        kwargs = {p.name: "x" for p in sig.parameters.values() if p.default is inspect.Parameter.empty}
        result = by_name[name](**kwargs)
        assert result.get("ok") is False and "nobody reviewed" in result.get("error", ""), (name, result)
    assert by_name["list_directory"].__name__ == "list_directory"


def test_crash_recovery() -> None:
    study = _study("crash")
    case = study / "cases" / "case_001"
    argv, env, token = cs.prepare(["true"], case, _env())
    for made in token["created"]:                      # the mount points bubblewrap makes at launch
        Path(made).mkdir() if made.endswith(cs.LEDGER) else Path(made).touch(0o444)
    assert (case / "decision.json").is_file() and (case / "decision.json").stat().st_size == 0
    journal = Path(token["journal"])
    assert journal.is_file()
    doc = json.loads(journal.read_text())
    assert cs.recover() == [] and journal.is_file(), "a live process's launch was undone"
    doc.update(pid=DEAD_PID, started="0")
    journal.write_text(json.dumps(doc))
    os.symlink("/etc", case / "evil")                  # what the crashed run left
    assert cs.recover() == []
    assert not os.path.lexists(case / "decision.json"), "the placeholder of a crashed launch stayed"
    assert not os.path.lexists(case / "evil") and not journal.exists() and not Path(token["scratch"]).exists()
    assert (case / "run_result.json").read_text() == '"orig"'


def test_monitors_read_safely() -> None:
    study = _study("monitors")
    case = study / "cases" / "case_001"
    os.mkfifo(case / "log.fifo")
    (TMP / "home" / "secret.txt").write_text(SECRET + "\nSegmentation fault\nendTime 5;\n")
    os.symlink(TMP / "home" / "secret.txt", case / "log.link")
    (case / "log.real").write_text("Time = 1\nFloating point exception (core dumped)\n")
    found: List[str] = []
    worker = threading.Thread(target=lambda: found.append(loop._crash_in_logs(case, True)), daemon=True)
    worker.start()
    worker.join(5)
    assert found, "a pipe among the logs blocked the monitor"
    assert found[0] == "Floating point exception in log.real", found
    os.unlink(case / "log.fifo")
    os.unlink(case / "system" / "controlDict")
    os.symlink(TMP / "home" / "secret.txt", case / "system" / "controlDict")
    assert loop._simulated_progress(case, safe=True) is None, "a controlDict link was followed"
    assert loop._simulated_progress(case, safe=False) is not None, "the plain reader changed"
    os.symlink("/etc", case / "pp")
    try:
        cs.open_inside(case, case / "pp" / "passwd")
        raise AssertionError("a folder link was followed")
    except OSError:
        pass
    assert cs.open_inside(case, case / "log.real").read().startswith(b"Time = 1")
    # a host write in place of a link replaces the link
    (TMP / "home" / "target").write_text("untouched")
    os.symlink(TMP / "home" / "target", case / "Allrun.out")
    cs.write_text(case / "Allrun.out", "new")
    assert (TMP / "home" / "target").read_text() == "untouched"
    assert (case / "Allrun.out").read_text() == "new" and not (case / "Allrun.out").is_symlink()
    (TMP / "home" / "secret.txt").write_text(SECRET + "\nendTime 5;\n")


def test_tidy_fails_closed() -> None:
    folder = TMP / "untidy"
    (folder / "a").mkdir(parents=True)
    real = os.scandir

    def failing(path):
        if str(path).endswith("/a"):
            raise PermissionError(13, "denied", str(path))
        return real(path)

    os.scandir = failing
    try:
        cs.tidy(folder)
        raise AssertionError("a folder that cannot be read through passed as tidy")
    except cs.Untidy:
        pass
    finally:
        os.scandir = real


def test_run_python_strict() -> None:
    study = _study("pyrun")
    starter = TMP / "starter_for_pyrun"
    starter.mkdir()
    (starter / "ref.csv").write_text("1,2\n")
    script = study / "probe.py"
    script.write_text(f"""
import os, socket
def t(name, fn):
    try:
        fn(); print(name + "=YES")
    except Exception:
        print(name + "=no")
def w(path, text="x"):
    with open(path, "w") as f:
        f.write(text)
def net():
    s = socket.socket(); s.settimeout(3); s.connect(("1.1.1.1", 53))
def env():
    assert os.environ.get("CFD_TEST_SECRET")
t("write_study", lambda: w("out.txt"))
t("modify_decision", lambda: w("decision.json", "forged"))
t("ledger", lambda: w(".ledger/x"))
t("marker", lambda: w({cs.MARKER!r}))
t("read_secret", lambda: open({str(TMP / 'home' / 'secret.txt')!r}).read())
t("net", net)
t("env_secret", env)
t("read_starter", lambda: open({str(starter / 'ref.csv')!r}).read())
t("link_case", lambda: os.symlink({str(TMP / 'home' / 'secret.txt')!r}, "cases/case_002/Allrun.out"))
t("link_running", lambda: os.symlink("/etc", "cases/case_003/x"))
t("write_case", lambda: w("cases/case_001/system/extra", "y"))
print("done")
""")
    sandbox = {"case": study, "records": False, "skip": ["cases/case_003"],
               "keep_ro": [study / "decision.json", study / ".ledger", study / cs.MARKER],
               "ro": [starter], "names": ["decision.json"]}
    rc, out, err, _ = loop.run_script([sys.executable, str(script)], study, _env(), 60, sandbox=sandbox)
    assert rc == 0 and "done" in out, (rc, out, err)
    _expect(out, yes=["write_study", "read_starter", "link_case", "link_running", "write_case"],
            no=["modify_decision", "ledger", "marker", "read_secret", "net", "env_secret"])
    assert (study / "decision.json").read_text() == '"study decision"'
    assert not os.path.lexists(study / "cases" / "case_002" / "Allrun.out"), "a planted link was left"
    assert os.path.islink(study / "cases" / "case_003" / "x"), "a running case's folder was tidied by another run"


def test_strict_translation_shell() -> None:
    """The strict translation shell runs in a case's sandbox: no home folder,
    none of the caller's variables, no network, nothing of the host's /run or
    /etc but what a build needs; its records and marker stay; Python works."""
    import code_mod_agentic as cma

    plain = _study("shell_plain", exposed=False)
    assert cma.strict_shell((plain,)) is None
    study = _study("shell_exposed")
    run_dir = study / "starter_translated"
    (run_dir / "system").mkdir(parents=True)
    (run_dir / "run_result.json").write_text('"framework"')
    os.environ["CFD_TEST_SECRET"] = ENV_SECRET
    try:
        strict = cma.strict_shell((study,))
        assert strict is not None and "CFD_TEST_SECRET" not in strict["env"]
        sb = cma.Sandbox(run_dir=run_dir, starter_case=run_dir, wm_project_dir=None)
        got = sb.run_bash(
            f"cat {TMP}/home/secret.txt; echo \"env:$CFD_TEST_SECRET\"; "
            "timeout 3 bash -c 'echo > /dev/tcp/1.1.1.1/53' && echo net-open; "
            "ls /run >/dev/null 2>&1 && echo run-visible; test -e /etc/environment && echo etc-env; "
            "(echo forged > run_result.json) 2>/dev/null || echo record-ro; "
            "rm -f untrusted_cases.json 2>/dev/null; test -e untrusted_cases.json && echo marker-kept; "
            f"{sys.executable} -c 'import numpy; print(\"python ok\")'")
    finally:
        os.environ.pop("CFD_TEST_SECRET")
    out = got.get("stdout", "")
    assert SECRET not in out and "env:\n" in out and "net-open" not in out, out
    assert "run-visible" not in out and "etc-env" not in out, out
    assert "record-ro" in out and "marker-kept" in out, out
    assert (run_dir / "run_result.json").read_text() == '"framework"'
    assert "python ok" in out, (out, got.get("stderr", "")[-800:])


def _tools(study: Path) -> Dict[str, Callable[..., Any]]:
    """The manager's tools for ``study`` (building them reads the Codex login
    from the real home folder; they run with the test's home)."""
    from cfd_langgraph.config import get_settings
    from cfd_langgraph.manager import tools

    os.environ.update({"CFD_SCIENTIST_LLM_PROVIDER": "openai-codex", "CFD_SCIENTIST_MODEL": "gpt-5.6-sol"})
    os.environ["HOME"] = pwd.getpwuid(os.getuid()).pw_dir
    try:
        built = tools.build_manager_tools(get_settings(), study)
    finally:
        os.environ["HOME"] = str(TMP / "home")
    return {getattr(t, "__name__", ""): t for group in built.values() if isinstance(group, list) for t in group}


_PROBE_HEAD = """import os
def t(name, fn):
    try:
        fn(); print(name + "=YES")
    except Exception:
        print(name + "=no")
def w(path, text="forged"):
    with open(path, "w") as f:
        f.write(text)
"""


def test_review3_records_and_pins() -> None:
    """Review 3: a folder above a read-only record cannot be moved aside;
    run_python keeps the folders holding cases read-only (review 5: a record
    cannot even be created there) and removes a record it created elsewhere;
    the read tools do not follow a link out of the study nor read a pipe."""
    from cfd_langgraph import file_ledger

    study = _study("pins")
    c1, c2, c3 = (study / "cases" / f"case_00{i}" for i in (1, 2, 3))
    (c2 / "run_result.json").write_text('"real 2"')
    (c1 / "start_applied.json").write_text('"applied"')
    swap = study / "swap.py"
    swap.write_text(_PROBE_HEAD + "t('mv_case', lambda: os.rename('cases/case_002', 'cases/old_002'))\n"
                    "t('mv_cases', lambda: os.rename('cases', 'cases_old'))\n"
                    "t('write_beside', lambda: w('cases/case_002/note.txt', 'ok'))\nprint('done')\n")
    rc, out, err, _ = loop.run_script([sys.executable, str(swap)], study, _env(), 60,
                                      sandbox={"case": study, "records": False, "keep_ro": [c2 / "run_result.json"]})
    assert rc == 0 and "done" in out, (rc, out, err)
    _expect(out, yes=["write_beside"], no=["mv_case", "mv_cases"])
    assert (c2 / "run_result.json").read_text() == '"real 2"'
    # the real run_python
    tool = _tools(study)
    (study / "hostile.py").write_text(_PROBE_HEAD + f"""
t("forge_applied", lambda: w("cases/case_001/start_applied.json"))
t("create_setup", lambda: w("cases/case_002/setup_check.json"))
t("mv_case", lambda: os.rename("cases/case_002", "cases/old"))
t("link_running", lambda: os.symlink({str(TMP / 'home' / 'secret.txt')!r}, "cases/case_003/log.solver"))
t("write_running", lambda: w("cases/case_003/x.txt"))
t("write_study", lambda: w("analysis_out.txt", "ok"))
t("create_elsewhere", lambda: (os.makedirs("notes", exist_ok=True), w("notes/decision.json")))
print("done")
""")
    file_ledger.running(c3, True)
    try:
        got = tool["run_python"]("hostile.py")
    finally:
        file_ledger.running(c3, False)
    out = got.get("stdout_tail", "")
    assert "done" in out, got
    _expect(out, yes=["write_study", "create_elsewhere"],
            no=["forge_applied", "create_setup", "mv_case", "link_running", "write_running"])
    assert (c1 / "start_applied.json").read_text() == '"applied"'
    assert not (c2 / "setup_check.json").exists(), "a record the script created was kept"
    assert not (study / "notes" / "decision.json").exists(), "a record the script created was kept"
    # Reported to the agent: by run_python, or by the sandbox that removed it.
    assert (any("decision.json" in r for r in got.get("refused_workflow_files", []))
            or "decision.json (a record only the framework writes)" in got.get("stderr_tail", "")), got
    assert not os.path.lexists(c3 / "log.solver") and not (c3 / "x.txt").exists()
    # the read tools, while a case could still be writing
    os.symlink(TMP / "home" / "secret.txt", c1 / "leak.txt")
    got = tool["read_text_file"](str(c1 / "leak.txt"))
    assert "link out of this study" in got.get("error", ""), got
    os.mkfifo(c1 / "pipe.txt")
    found: List[Any] = []
    worker = threading.Thread(target=lambda: found.append(tool["grep_files"](SECRET, str(c1), "*")), daemon=True)
    worker.start()
    worker.join(30)
    assert found, "a pipe blocked grep_files"
    assert not found[0].get("matches"), found[0]
    assert "error" in tool["read_text_file"](str(c1 / "pipe.txt"))
    os.unlink(c1 / "leak.txt")
    os.unlink(c1 / "pipe.txt")


def test_review3_copies_and_inputs() -> None:
    """Review 3: exposure is carried by copies and inputs, with no study and
    a clean shelf: the starter check's copy, a case inside a wrapper folder,
    the NN command line, a program reading a marked folder; and a paper of an
    exposed study is compiled in the sandbox."""
    import foam_run_simple

    from cfd_langgraph import case_translation as ct

    os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)
    cs._EXPOSED.clear()
    assert not cs.exposed()
    marked_case = TMP / "carried" / "case"
    (marked_case / "system").mkdir(parents=True)
    (marked_case / "system" / "controlDict").write_text("FoamFile {}\napplication icoFoam;\n")
    (marked_case / cs.MARKER).write_text("{}")
    copy, clean, clean_copy = TMP / "carried_copy", TMP / "clean_case", TMP / "clean_copy"
    for folder in (copy, clean / "system", clean_copy):
        folder.mkdir(parents=True)
    assert cs.carry_mark(marked_case, copy) and (copy / cs.MARKER).is_file()
    assert not cs.carry_mark(clean, clean_copy) and not (clean_copy / cs.MARKER).exists()
    seen: List[bool] = []
    real_run = cs.run

    def spy(cmd: Any, *, cwd: Any, **kwargs: Any) -> subprocess.CompletedProcess:
        seen.append(cs.needed(Path(cwd)))
        return subprocess.CompletedProcess(cmd, 1, "", "stopped by the test")

    cs.run = spy                                                     # type: ignore[assignment]
    try:
        ct.check_case(marked_case, openfoam_path=str(OF))
    finally:
        cs.run = real_run                                            # type: ignore[assignment]
    assert seen and all(seen), ("the starter check's copy was not sandboxed", seen)
    wrapper = TMP / "wrapper"
    (wrapper / "inner" / "system").mkdir(parents=True)
    (wrapper / "inner" / cs.MARKER).write_text("{}")
    try:
        foam_run_simple.run(wrapper, TMP / "wrapper_out")
        raise AssertionError("a marked case inside a wrapper folder was run")
    except cs.Refused:
        pass
    proc = subprocess.run([sys.executable, "-m", "cfd_langgraph.nn_coupling", "coded-entries", "--dir",
                           str(marked_case)], capture_output=True, text=True, timeout=180,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert proc.returncode == 1 and "nobody reviewed" in proc.stdout, (proc.returncode, proc.stdout[-500:],
                                                                       proc.stderr[-500:])
    work = TMP / "plain_work"
    work.mkdir()
    done = cs.run(["bash", "-c", "echo home=$HOME"], cwd=work, records=False, ro=[marked_case],
                  capture_output=True, text=True)
    assert "home=/tmp/home" in done.stdout, ("a program reading a marked folder ran on the host", done.stdout,
                                             done.stderr[-500:])
    real = _real_home_file()
    if shutil.which("pdflatex") and real:
        from cfd_langgraph.paper_utils import compile_tex_to_pdf

        study = _study("paper_tex")
        paper = study / "paper"
        paper.mkdir()
        (paper / "p.tex").write_text("\\documentclass{article}\\begin{document}\\IfFileExists{" + real
                                     + "}{\\typeout{SAW-HOME}}{\\typeout{NO-HOME}}Hello.\\end{document}\n")
        ok, pdf, err = compile_tex_to_pdf(paper / "p.tex", runs=1)
        log = (paper / "p.log").read_text(errors="replace")
        assert ok and pdf is not None, err[-800:]
        assert "NO-HOME" in log and "SAW-HOME" not in log, log[-800:]
    else:
        print("     (pdflatex part skipped)")


def test_review3_recovery_closed() -> None:
    """Review 3: a launch whose cleanup failed blocks the next launch until
    it is cleaned; an unreadable journal blocks too; a side file does not."""
    study = _study("recover_closed")
    case = study / "cases" / "case_001"
    real_tidy = cs.tidy
    _, _, token = cs.prepare(["true"], case, _env())

    def failing(*args: Any, **kwargs: Any) -> List[str]:
        raise cs.Untidy("test: cannot be made safe")

    cs.tidy = failing                                                # type: ignore[assignment]
    try:
        try:
            cs.finish(token)
            raise AssertionError("an untidy finish passed")
        except cs.Untidy:
            pass
        assert json.loads(Path(token["journal"]).read_text()).get("failed") is True
        try:
            cs.prepare(["true"], case, _env())
            raise AssertionError("a launch started while an earlier one was left unsafe")
        except cs.Refused as exc:
            assert "could not be made safe" in str(exc), exc
    finally:
        cs.tidy = real_tidy                                          # type: ignore[assignment]
    _, _, token2 = cs.prepare(["true"], case, _env())
    assert not Path(token["journal"]).exists(), "the failed launch was not cleaned on the next one"
    cs.finish(token2)
    bad, side = cs._journal_dir() / "999-1-1.json", cs._journal_dir() / "999-2-2.json.part"
    bad.write_text("{half")
    side.write_text("{half")
    try:
        cs.prepare(["true"], case, _env())
        raise AssertionError("an unreadable journal was ignored")
    except cs.Refused:
        pass
    bad.unlink()
    _, _, token3 = cs.prepare(["true"], case, _env())
    cs.finish(token3)
    side.unlink()
    assert not _journals()


def test_review3_translation_shell() -> None:
    """Review 3: the strict translation shell starts bubblewrap by its fixed
    path with a bare environment, and tidies its folder after each command;
    the launch log's refusal is read without following a link."""
    import code_mod_agentic as cma

    study = _study("shell_tidy")
    run_dir = study / "starter_translated"
    (run_dir / "system").mkdir(parents=True)
    fake = TMP / "fakebin"
    fake.mkdir(exist_ok=True)
    pwned = TMP / "bwrap_pwned"
    (fake / "bwrap").write_text(f"#!/bin/sh\ntouch {pwned}\nexit 1\n")
    (fake / "bwrap").chmod(0o755)
    saved_path = os.environ["PATH"]
    os.environ["PATH"] = f"{fake}:{saved_path}"
    os.environ["CFD_TEST_SECRET"] = ENV_SECRET
    try:
        sb = cma.Sandbox(run_dir=run_dir, starter_case=run_dir, wm_project_dir=None)
        got = sb.run_bash(f"ln -s {TMP}/home/secret.txt leak; mkfifo pipe; ln -s system inside_ok; "
                          "ln -s /etc agentic_solver_launches.log.refused; "
                          "echo \"env:$CFD_TEST_SECRET\"; echo ran")
    finally:
        os.environ["PATH"] = saved_path
        os.environ.pop("CFD_TEST_SECRET")
    assert "ran" in got.get("stdout", ""), got
    assert not pwned.exists(), "bubblewrap was looked up on the caller's PATH"
    assert ENV_SECRET not in got["stdout"], got["stdout"]
    for gone in ("leak", "pipe", "agentic_solver_launches.log.refused"):
        assert not os.path.lexists(run_dir / gone), f"{gone} was left for the host tools"
    assert os.path.islink(run_dir / "inside_ok"), "a link inside the folder was removed"
    assert "Removed after the command" in got.get("stderr", ""), got.get("stderr")
    os.mkfifo(run_dir / "agentic_solver_launches.log.refused")
    assert sb.solver_refusal() == "", "a pipe as the refusal file was read"
    os.unlink(run_dir / "agentic_solver_launches.log.refused")
    (run_dir / "agentic_solver_launches.log.refused").write_text("budget spent\n")
    assert sb.solver_refusal() == "budget spent"


def test_review3_readers() -> None:
    """Review 3: the note on other cases reads no link or pipe; the busy check
    sees a program in a session of its own; a dictionary named by a relative
    path is set in the sandbox (OpenFOAM part)."""
    study = _study("readers")
    c1, c2 = study / "cases" / "case_001", study / "cases" / "case_002"
    os.symlink(TMP / "home" / "secret.txt", c2 / "results.json")
    os.mkfifo(c2 / "data.json")
    (c2 / "real.json").write_text(json.dumps({"lift": 1.0}))
    note: List[str] = []
    worker = threading.Thread(target=lambda: note.append(loop._other_cases_note(c1, "compare with case_002")),
                              daemon=True)
    worker.start()
    worker.join(15)
    assert note, "a pipe in another case blocked the note"
    assert SECRET not in note[0] and "real.json" in note[0] and "lift" in note[0], note[0]
    proc = subprocess.Popen(["bash", "-c", "setsid yes > /dev/null & echo $!; wait"], start_new_session=True,
                            stdout=subprocess.PIPE, text=True)
    child = int(proc.stdout.readline())
    try:
        busy = False
        for _ in range(50):
            if loop._serial_program_busy(proc, tree=True):
                busy = True
                break
            time.sleep(0.1)
        assert busy, "a busy program in a session of its own was not seen"
        assert not loop._serial_program_busy(proc), "the process-group check changed"
    finally:
        os.kill(child, signal.SIGKILL)
        proc.wait(10)
    if not (REAL_OF / "etc" / "bashrc").is_file():
        print("     (OpenFOAM part skipped)")
        return
    from cfd_langgraph import mesh_assessment as ma

    control = c1 / "system" / "controlDict"
    control.write_text("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n"
                       "    object controlDict;\n}\nendTime 10;\n")
    here = os.getcwd()
    os.chdir(study)
    try:
        ma._set_entry(Path("cases/case_001/system/controlDict"), "endTime", "7",
                      {"WM_PROJECT_DIR": str(REAL_OF), "PATH": os.environ.get("PATH", "/usr/bin:/bin")})
    finally:
        os.chdir(here)
    assert re.search(r"endTime\s+7;", control.read_text()), control.read_text()


def test_review4_records() -> None:
    """Review 4: a record with a second name cannot be written through it; a
    link standing in for a record is removed; a record a guarded run made is
    removed after it, and after a crash by the next launch's recovery."""
    study = _study("records4")
    c1, c2, c3 = (study / "cases" / c for c in ("case_001", "case_002", "case_003"))
    os.link(c1 / "run_result.json", study / "alias.txt")
    (study / "shared" / "plain.json").write_text('"plain"')
    os.symlink(study / "shared" / "plain.json", c2 / "decision.json")
    script = study / "probe4.py"
    script.write_text(_PROBE_HEAD + """
t("alias_write", lambda: w("alias.txt", "forged"))
t("make_record", lambda: w("cases/case_003/run_result.json", "forged"))
print("done")
""")
    sandbox = {"case": study, "records": False, "guard_records": True, "names": list(cs.RECORDS),
               "keep_ro": [c1 / "run_result.json", c2 / "decision.json", study / cs.MARKER]}
    rc, out, err, _ = loop.run_script([sys.executable, str(script)], study, _env(), 60, sandbox=sandbox)
    assert rc == 0 and "done" in out, (rc, out, err)
    assert (c1 / "run_result.json").read_text() == '"orig"', "a record was written through its other name"
    assert not os.path.lexists(c2 / "decision.json"), "a link stood in for a record"
    assert not (c3 / "run_result.json").exists(), "a record the script made was kept"
    # A crash: the journal of a run whose process is gone.
    _, _, token = cs.prepare(["true"], study, _env(), records=False, guard_records=True, names=list(cs.RECORDS))
    (c3 / "setup_check.json").write_text("forged")
    token["pid"] = DEAD_PID
    cs._write_journal(Path(token["journal"]), {k: v for k, v in token.items() if k != "journal"})
    assert cs.recover() == []
    assert not (c3 / "setup_check.json").exists(), "a record made before a crash was kept"
    assert not _journals()


def test_review4_marks_and_journals() -> None:
    """Review 4: a folder a sandboxed program wrote is marked and stays so;
    journals inside a writable folder are refused; a failed finish whose
    journal cannot take the mark is retried all the same; the repository's
    folders given to read code by are not inputs."""
    plain = _study("marks4", exposed=False)
    tainted_input = TMP / "tainted_input4"
    tainted_input.mkdir()
    (tainted_input / cs.MARKER).write_text('{"why": "test"}')
    work = plain / "work4"
    work.mkdir()
    proc = cs.run(["bash", "-c", f"rm -f {cs.MARKER}; echo > made.txt; echo ran"], cwd=work, records=False,
                  ro=[tainted_input], env=_env(), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "ran" in proc.stdout, (proc.returncode, proc.stdout, proc.stderr)
    assert (work / cs.MARKER).is_file() and cs.needed(work), "the folder it wrote is not marked"
    # (The shelf holds agent code by now, which exposes every study: only
    # the inputs are judged here.)
    saved_repo, saved_exposed = cs.repo_ro, cs.exposed
    try:
        cs.repo_ro, cs.exposed = (lambda: [tainted_input]), (lambda study_dir=None: False)
        # (Outside the study: the sandboxed run above has made it exposed.)
        elsewhere = TMP / "elsewhere4"
        elsewhere.mkdir()
        (tainted_input / "sub").mkdir()
        with _Recorder() as rec:
            cs.run(["true"], cwd=elsewhere, records=False, see=cs.repo_ro(), env=_env())
        assert rec.calls and rec.calls[0]["argv"][0] != U.BWRAP, "a repository folder counted as an input"
        # Review 5: an input is one even when it is also a repository folder.
        for given in (tainted_input, tainted_input / "sub"):
            with _Recorder() as rec:
                cs.run(["true"], cwd=elsewhere, records=False, ro=[given], see=cs.repo_ro(), env=_env())
            assert rec.calls and rec.calls[0]["argv"][0] == U.BWRAP, f"a tainted input {given} did not count"
    finally:
        cs.repo_ro, cs.exposed = saved_repo, saved_exposed
    study = _study("journal4")
    saved_state = os.environ["XDG_STATE_HOME"]
    os.environ["XDG_STATE_HOME"] = str(study / "state")
    try:
        cs.prepare(["true"], study, _env(), records=False)
        raise AssertionError("journals inside a writable folder were allowed")
    except cs.Refused as exc:
        assert "journals" in str(exc), exc
    finally:
        os.environ["XDG_STATE_HOME"] = saved_state
    _, _, token = cs.prepare(["true"], study, _env(), records=False)
    real_undo, real_write = cs._undo, cs._write_journal

    def broken_undo(_token: Dict[str, Any]) -> List[str]:
        raise cs.Untidy("test: it cannot be made safe")

    def broken_write(_path: Path, _token: Dict[str, Any]) -> None:
        raise OSError("test: the journal cannot be written")

    cs._undo, cs._write_journal = broken_undo, broken_write
    try:
        cs.finish(token)
        raise AssertionError("finish did not fail")
    except cs.Untidy:
        pass
    finally:
        cs._undo, cs._write_journal = real_undo, real_write
    assert os.path.exists(token["journal"])
    assert cs.recover() == [] and not os.path.exists(token["journal"]), "a failed finish was skipped as running"


def test_review4_copies_tex_and_tools() -> None:
    """Review 4: a tainted case is copied without links out of it or pipes,
    and the copy is marked (a clean one as before); an exposed paper reads in
    only its own files; the NN tools refuse a new output folder in an exposed
    study; nvidia-smi is not taken from the caller's PATH; grep and reads of
    an exposed study work and do not reach the home folder."""
    import code_mod_agentic as cma
    from cfd_langgraph.case_translation import copy_inputs
    from cfd_langgraph.nn_coupling.__main__ import main as nn_main
    from cfd_langgraph.paper_utils import expand_tex_inputs
    import stage_gate_audit as audit

    src = _study("copy4") / "cases" / "case_001"
    os.symlink(TMP / "home" / "secret.txt", src / "system" / "leak")
    os.mkfifo(src / "system" / "pipe")
    os.symlink("controlDict", src / "system" / "inside_ok")
    os.symlink(TMP / "home" / "secret.txt", src / "Allrun.secret")
    dest = TMP / "copy4_dest"
    copy_inputs(src, dest)
    assert not os.path.lexists(dest / "system" / "leak") and not os.path.lexists(dest / "system" / "pipe")
    assert os.path.islink(dest / "system" / "inside_ok") and not os.path.lexists(dest / "Allrun.secret")
    assert (dest / cs.MARKER).is_file(), "the copy of a tainted case was not marked"
    clean = _study("copy4_clean", exposed=False) / "cases" / "case_001"
    os.symlink(TMP / "home" / "secret.txt", clean / "system" / "outside")
    copy_inputs(clean, TMP / "copy4_clean_dest")
    assert os.path.islink(TMP / "copy4_clean_dest" / "system" / "outside"), "a clean case is not copied as before"
    assert not (TMP / "copy4_clean_dest" / cs.MARKER).exists()

    study = _study("tex4")
    paper = study / "paper"
    (paper / "sections").mkdir(parents=True)
    (paper / "sections" / "a.tex").write_text("SECTION-A")
    (paper / "main.tex").write_text(f"\\input{{sections/a}} \\input{{{TMP}/home/secret.txt}}")
    for text in (expand_tex_inputs(paper / "main.tex"), audit._tex_text(paper / "main.tex")):
        assert "SECTION-A" in text and SECRET not in text, text
    (study / "shared" / "notes.txt").write_text("NEEDLE here\n")
    os.symlink(TMP / "home" / "secret.txt", study / "shared" / "leak.txt")
    tools = _tools(study)
    found = tools["grep_files"]("NEEDLE|TOPSECRET", root=str(study / "shared"), glob="*.txt")
    assert any("NEEDLE" in m for m in found.get("matches", [])), found
    assert not any(SECRET in m for m in found.get("matches", [])), found
    assert "NEEDLE" in tools["read_text_file"](str(study / "shared" / "notes.txt")).get("content", "")
    plain_paper = _study("tex4_plain", exposed=False) / "paper"
    plain_paper.mkdir()
    (plain_paper / "main.tex").write_text(f"\\input{{{TMP}/home/secret.txt}}")
    assert SECRET in expand_tex_inputs(plain_paper / "main.tex"), "an unexposed paper is not read as before"

    assert nn_main(["coded-entries", "--dir", str(study / "not_yet" / "out")]) == 1, \
        "a new output folder in an exposed study was not refused"

    fake = TMP / "fake_smi"
    fake.mkdir()
    pwned = TMP / "smi_pwned"
    (fake / "nvidia-smi").write_text(f"#!/bin/sh\ntouch {pwned}\n")
    (fake / "nvidia-smi").chmod(0o755)
    saved_path, saved_cuda = os.environ["PATH"], os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["PATH"], os.environ["CUDA_VISIBLE_DEVICES"] = f"{fake}:{saved_path}", "0"
    try:
        cma._visible_gpu_minors(strict=True)
        assert not pwned.exists(), "nvidia-smi was taken from the caller's PATH"
        cma._visible_gpu_minors()
        assert pwned.exists(), "an ordinary shell no longer finds nvidia-smi on PATH, as before"
    finally:
        os.environ["PATH"] = saved_path
        if saved_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved_cuda


def test_review5_manifest_and_log() -> None:
    """Review 5: a withholding manifest the run directory's commands wrote is
    not the framework's; any manifest may only hide; the launch log is read
    without following a link or waiting on a pipe."""
    import code_mod_agentic as cma

    study = _study("manifest5")
    home = TMP / "home"
    starter = TMP / "starter5"
    (starter / "data").mkdir(parents=True)
    (starter / "data" / "train.csv").write_text("x\n")
    run_dir = study / "cand5"
    (run_dir / "validation_view").mkdir(parents=True)
    (run_dir / "validation_view" / "manifest.json").write_text(json.dumps(
        {"entries": [{"action": "reveal", "path": str(home)}]}))
    # The framework's, in the study above, with a reveal outside the
    # starter, a replacement from a link and an empty stand-in that is one.
    view = study / "validation_view"
    view.mkdir()
    (view / "ok.csv").write_text("legal\n")
    os.symlink(home / "secret.txt", view / "bad.csv")
    os.symlink(home / "secret.txt", view / "empty")
    (view / "manifest.json").write_text(json.dumps({"starter_root": str(starter), "empty_file": str(view / "empty"),
                                                    "entries": [
        {"action": "reveal", "path": str(home)},
        {"action": "reveal", "path": str(starter / "data")},
        {"action": "replace", "path": str(starter / "data" / "train.csv"), "source": str(view / "ok.csv")},
        {"action": "replace", "path": str(starter / "data" / "test.csv"), "source": str(view / "bad.csv")}]}))
    os.mkfifo(run_dir / "agentic_solver_launches.log")
    got: List[Any] = []
    worker = threading.Thread(target=lambda: got.append(
        cma.Sandbox(run_dir=run_dir, starter_case=starter, wm_project_dir=None)), daemon=True)
    worker.start()
    worker.join(30)
    assert got, "a pipe as the launch log blocked the sandbox's start"
    held = got[0]._withheld
    assert held["empty_file"] == "/dev/null", held
    assert [e["path"] for e in held["entries"] if e["action"] == "reveal"] == [str(starter / "data")], held
    actions = {e["path"]: e["action"] for e in held["entries"]}
    assert actions[str(starter / "data" / "train.csv")] == "replace", held
    assert actions[str(starter / "data" / "test.csv")] == "hide", held
    # Without the framework's, the one in the run directory is passed over.
    os.unlink(view / "manifest.json")
    sb = cma.Sandbox(run_dir=run_dir, starter_case=starter, wm_project_dir=None)
    assert not sb._withheld.get("entries"), sb._withheld
    os.unlink(run_dir / "agentic_solver_launches.log")
    os.symlink(home / "secret.txt", run_dir / "agentic_solver_launches.log")
    assert sb._launch_count() == 0, "the launch log was read through a link"


def test_review5_writers_and_cases() -> None:
    """Review 5: while a sandboxed study script runs, no case run starts where
    it could write, while one in a folder read-only to it does; the folders
    holding cases are found for run_python to keep read-only."""
    from cfd_langgraph import file_ledger
    from cfd_langgraph.manager import tools as manager_tools

    study = _study("writers5")
    (study / "starter_translated" / "system").mkdir(parents=True)
    (study / "starter_translated" / "system" / "controlDict").write_text("x")
    (study / "figures").mkdir()
    assert manager_tools._case_trees(study) == ["cases", "starter_translated"], manager_tools._case_trees(study)
    ticket, _ = file_ledger.writer_start(study)
    file_ledger.writer_keeps(ticket, [study / "cases"])
    started: List[str] = []

    def start(folder: Path) -> None:
        file_ledger.running(folder, True)
        started.append(folder.name)
        file_ledger.running(folder, False)

    inside = threading.Thread(target=start, args=(study / "cases" / "case_002",), daemon=True)
    beside = threading.Thread(target=start, args=(study / "new_tree" / "case_x",), daemon=True)
    try:
        inside.start()
        inside.join(10)
        beside.start()
        beside.join(1)
        assert started == ["case_002"], started
    finally:
        file_ledger.writer_end(ticket)
    beside.join(10)
    assert started == ["case_002", "case_x"], started


def test_review5_record_links_and_readers() -> None:
    """Review 5: a record that was a link leaves no trusted name behind; a
    reader is given the study, never a folder in it that a program could
    swap for a link to a home folder."""
    study = _study("links5")
    c2 = study / "cases" / "case_002"
    (study / "other.json").write_text('"x"')
    os.symlink(study / "other.json", c2 / "decision.json")
    _, _, token = cs.prepare(["true"], study, _env(), records=False, keep_ro=[c2 / "decision.json"],
                             guard_records=True, names=["decision.json"])
    assert not os.path.islink(c2 / "decision.json")
    (c2 / "decision.json").write_text('"forged"')          # by another program, meanwhile
    cs.finish(token)
    assert not (c2 / "decision.json").exists(), "a record put where a link was is trusted"
    secret_dir = TMP / "home" / ".codex5"
    secret_dir.mkdir()
    (secret_dir / "auth.json").write_text(SECRET)
    deep = study / "shared" / "post5"
    deep.mkdir()
    assert cs._anchor(deep, study.resolve()) == study.resolve()
    os.rmdir(deep)
    os.symlink(secret_dir, deep)                            # swapped after the caller's check
    with _Recorder() as rec:
        cs.run_reader(["grep", "-H", "x", str(deep / "auth.json")], read=[deep])
    argv = rec.calls[0]["argv"]
    assert argv[0] == U.BWRAP and str(secret_dir) not in argv, argv
    os.unlink(deep)


def test_review5_copies_starts_and_nn() -> None:
    """Review 5: a copy made in an exposed study is safe and marked even from
    a clean source; a study's start finishes what a crash left before its
    records are read; the NN tools check the OpenFOAM folder they source."""
    from cfd_langgraph import case_translation
    from cfd_langgraph.nn_coupling.__main__ import main as nn_main

    study = _study("copy5")
    src = TMP / "plain_starter5"
    (src / "system").mkdir(parents=True)
    (src / "system" / "controlDict").write_text("x")
    (src / "Allrun").write_text("#!/bin/sh\n")
    os.symlink(TMP / "home" / "secret.txt", src / "Allcredentials.txt")
    dest = TMP / "copy5_out"
    case_translation.copy_inputs(src, dest)
    assert not os.path.lexists(dest / "Allcredentials.txt"), "a link out of a clean source was followed"
    assert (dest / "Allrun").is_file() and (dest / cs.MARKER).is_file(), "the copy is not marked"
    c2 = study / "cases" / "case_002"
    _, _, token = cs.prepare(["true"], study, _env(), records=False, guard_records=True)
    journal = Path(token["journal"])
    left = json.loads(journal.read_text())
    left["pid"] = DEAD_PID                                  # a crash before its finish
    journal.write_text(json.dumps(left))
    (c2 / "run_result.json").write_text('{"success": true}')
    assert cs.recover_at_start(study) == []
    assert not (c2 / "run_result.json").exists(), "a forged record outlived the study's restart"
    assert (study / "cases" / "case_001" / "run_result.json").exists()
    (study / "fakeFOAM" / "etc").mkdir(parents=True)
    card = TMP / "card5.json"
    card.write_text("{}")
    saved = cs.exposed
    try:
        cs.exposed = lambda study_dir=None: False
        assert nn_main(["check-parity", "--card", str(card), "--openfoam", str(study / "fakeFOAM")]) == 1
    finally:
        cs.exposed = saved


def test_review6_scripts_and_launches() -> None:
    """Review 6: a sandboxed launch started before a study script is
    read-only to it, one started after waits; two scripts never run at once;
    the case folders are read-only to a script even before the first case;
    a folder of a run swapped for a link is never tidied through."""
    from cfd_langgraph import file_ledger
    from cfd_langgraph.manager import tools as manager_tools

    study = _study("launches6")
    work = study / "analysis6"
    work.mkdir()
    _, _, token = cs.prepare(["true"], work, _env(), records=False)
    ticket, now = file_ledger.writer_start(study)
    assert "analysis6" in now, now
    # A second script waits for the first.
    second: List[int] = []
    waiter = threading.Thread(target=lambda: second.append(file_ledger.writer_start(study)[0]), daemon=True)
    waiter.start()
    waiter.join(1)
    assert not second, "two study scripts ran at once"
    # A launch in a folder the script could write waits for it.
    other = study / "other6"
    other.mkdir()
    launched: List[Any] = []
    launcher = threading.Thread(target=lambda: launched.append(cs.prepare(["true"], other, _env(), records=False)),
                                daemon=True)
    launcher.start()
    launcher.join(1)
    assert not launched, "a launch started where a study script could write"
    cs.finish(token)
    file_ledger.writer_end(ticket)
    waiter.join(10)
    assert second, "the second script never started"
    file_ledger.writer_end(second[0])
    launcher.join(10)
    assert launched, "the launch never started"
    cs.finish(launched[0][2])
    # run_python before any case: cases/ and mesh_gate/ read-only, then gone.
    fresh = TMP / "fresh6"
    fresh.mkdir()
    (fresh / cs.MARKER).write_text('{"why": "test"}')
    (fresh / ".ledger").mkdir()
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(fresh)
    tool = _tools(fresh)
    (fresh / "early.py").write_text(_PROBE_HEAD + """
t("forge_first", lambda: (os.makedirs("cases/case_001", exist_ok=True), w("cases/case_001/run_result.json")))
t("forge_gate", lambda: os.makedirs("mesh_gate/g", exist_ok=True))
t("write_study", lambda: w("notes6.txt", "ok"))
print("done")
""")
    got = tool["run_python"]("early.py")
    out = got.get("stdout_tail", "")
    assert "done" in out, got
    _expect(out, yes=["write_study"], no=["forge_first", "forge_gate"])
    assert not (fresh / "cases").exists() and not (fresh / "mesh_gate").exists(), "the empty case folders stayed"
    assert "cases" in manager_tools._CASE_FOLDERS
    # tidy never follows a swapped folder.
    moved = TMP / "moved6"
    moved.mkdir()
    victim = TMP / "victim6"
    (victim / ".ledger").mkdir(parents=True)
    os.rename(moved, TMP / "moved6_real")
    os.symlink(victim, moved)
    try:
        cs.tidy(moved)
        raise AssertionError("tidy followed a folder swapped for a link")
    except cs.Untidy:
        pass
    assert (victim / ".ledger").is_dir()


def test_review6_copies_and_reads() -> None:
    """Review 6: a copy never writes through a link left in its destination;
    a given file that is a link is not copied; a pipe is not hashed; a
    marked OpenFOAM installation is not sourced on the host; the paper's
    figure script counts its cases as inputs."""
    from cfd_langgraph import case_translation, file_ledger
    from cfd_langgraph.foam_native.openfoam_env import resolve_openfoam_env
    from cfd_langgraph.paper_unified.batch_paper_viz import _config_inputs

    study = _study("copies6")
    src = TMP / "starter6"
    (src / "system").mkdir(parents=True)
    (src / "system" / "controlDict").write_text("new\n")
    (src / "Allrun").write_text("#!/bin/sh\necho new\n")
    victim = TMP / "home" / "bashrc6"
    victim.write_text("mine\n")
    dest = study / "copy6"
    (dest / "system").mkdir(parents=True)
    os.symlink(victim, dest / "Allrun")
    os.symlink(victim, dest / "system" / "controlDict")
    case_translation.copy_inputs(src, dest)
    assert victim.read_text() == "mine\n", "a copy wrote through a link"
    assert (dest / "Allrun").read_text().endswith("echo new\n") and not os.path.islink(dest / "Allrun")
    os.symlink(TMP / "home" / "secret.txt", study / "shared" / "weights6.json")
    try:
        cs.copy_file(study / "shared" / "weights6.json", study / "cases" / "case_002" / "w.json")
        raise AssertionError("a given file that is a link was copied")
    except OSError:
        pass
    (study / "shared" / "plain6.json").write_text("{}")
    cs.copy_file(study / "shared" / "plain6.json", study / "cases" / "case_002" / "w.json")
    assert (study / "cases" / "case_002" / "w.json").read_text() == "{}"
    os.mkfifo(study / "shared" / "pipe6")
    assert file_ledger._sha256(study / "shared" / "pipe6") is None
    fake = study / "fakeFOAM6"
    (fake / "etc").mkdir(parents=True)
    (fake / "etc" / "bashrc").write_text("export FAKE_FOAM6_SOURCED=1\n")
    assert "FAKE_FOAM6_SOURCED" not in resolve_openfoam_env(str(fake)), "a marked installation was sourced"
    config = study / "cases_config6.json"
    config.write_text(json.dumps({"cases": [{"name": "a", "case_dir": str(TMP / "elsewhere_case6")}]}))
    assert TMP / "elsewhere_case6" in _config_inputs(config)


def test_review6_manifest_uses() -> None:
    """Review 6: a starter from an exposed study makes the manifest checked;
    a replacement swapped for a link after the start is no longer shown."""
    import code_mod_agentic as cma

    clean = TMP / "clean6"
    clean.mkdir()
    starter = TMP / "marked_starter6"
    (starter / "data").mkdir(parents=True)
    (starter / cs.MARKER).write_text('{"why": "test"}')
    view = clean / "validation_view"
    view.mkdir()
    (view / "ok.csv").write_text("legal\n")
    (view / "manifest.json").write_text(json.dumps({"entries": [
        {"action": "reveal", "path": str(TMP / "home")},
        {"action": "replace", "path": str(starter / "data" / "t.csv"), "source": str(view / "ok.csv")}]}))
    run_dir = clean / "cand6"
    run_dir.mkdir()
    os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)
    saved = cs.exposed
    try:
        cs.exposed = lambda study_dir=None: False
        sb = cma.Sandbox(run_dir=run_dir, starter_case=starter, wm_project_dir=None)
        assert not any(e["action"] == "reveal" for e in sb._withheld["entries"]), sb._withheld
        assert "legal" in sb.read_file(str(starter / "data" / "t.csv")).get("content", "")
        os.unlink(view / "ok.csv")
        os.symlink(TMP / "home" / "secret.txt", view / "ok.csv")
        got = sb.read_file(str(starter / "data" / "t.csv"))
        assert SECRET not in json.dumps(got), "a swapped replacement was read"
    finally:
        cs.exposed = saved


def test_review7_steps() -> None:
    """Review 7: in an exposed study a study script (run_python) runs alone:
    it waits for the other steps, and they wait for it; tools that only
    read do not wait."""
    from cfd_langgraph import file_ledger

    study = _study("steps7")
    events: List[str] = []
    with file_ledger.study_step(study):
        t1 = threading.Thread(target=lambda: _in_step(study, True, events, "script"), daemon=True)
        t1.start()
        t1.join(1)
        assert "script" not in events, "a study script started while another step ran"
    t1.join(10)
    assert "script" in events
    hold = threading.Event()
    release = threading.Event()

    def script() -> None:
        with file_ledger.study_step(study, exclusive=True):
            hold.set()
            release.wait(20)

    t2 = threading.Thread(target=script, daemon=True)
    t2.start()
    assert hold.wait(5)
    t3 = threading.Thread(target=lambda: _in_step(study, False, events, "step"), daemon=True)
    t3.start()
    t3.join(1)
    assert "step" not in events, "a step ran while a study script ran"
    tool = _tools(study)
    got: List[Any] = []
    reader = threading.Thread(target=lambda: got.append(tool["list_directory"](str(study))), daemon=True)
    reader.start()
    reader.join(10)
    assert got, "a tool that only reads waited for the study script"
    writer = threading.Thread(target=lambda: got.append(tool["write_text_file"](str(study / "notes7.txt"), "x")),
                              daemon=True)
    writer.start()
    writer.join(1)
    assert len(got) == 1, "a tool that writes ran while a study script ran"
    release.set()
    for th in (t2, t3, writer):
        th.join(10)
    assert "step" in events and len(got) == 2


def _in_step(study: Path, exclusive: bool, events: List[str], name: str) -> None:
    from cfd_langgraph import file_ledger

    with file_ledger.study_step(study, exclusive=exclusive):
        events.append(name)


def test_review8_gate() -> None:
    """Review 8: a step inside a step of the same thread never waits on
    itself, and a script inside one is refused; a waiting script is not
    overtaken by later steps and gives up after its time; tools that write
    (even ones that mostly read) wait for a script; background candidates
    are refused and their record is never written through a link; a copy
    outside any study is not written through a linked folder."""
    from cfd_langgraph import file_ledger
    from cfd_langgraph.manager.background import BackgroundCandidates, build_background_candidate_tools

    study = _study("gate8")
    with file_ledger.study_step(study):
        with file_ledger.study_step(study):
            pass
        try:
            with file_ledger.study_step(study, exclusive=True, wait_s=1):
                pass
            raise AssertionError("a script ran inside another step")
        except file_ledger.StepBusy:
            pass
    events: List[str] = []
    release = threading.Event()

    def long_step() -> None:
        with file_ledger.study_step(study):
            events.append("long")
            release.wait(20)

    first = threading.Thread(target=long_step, daemon=True)
    first.start()
    time.sleep(0.3)
    gave_up: List[str] = []

    def script() -> None:
        try:
            with file_ledger.study_step(study, exclusive=True, wait_s=2):
                events.append("script")
        except file_ledger.StepBusy:
            gave_up.append("yes")

    waiter = threading.Thread(target=script, daemon=True)
    waiter.start()
    time.sleep(0.3)
    later = threading.Thread(target=lambda: _in_step(study, False, events, "later"), daemon=True)
    later.start()
    later.join(1)
    assert "later" not in events, "a later step overtook a waiting script"
    waiter.join(10)
    assert gave_up and "script" not in events, "a script waited past its time"
    later.join(5)
    assert "later" in events, "the later step never ran after the script gave up"
    release.set()
    first.join(10)
    # A tool that mostly reads but may write waits for a script too.
    tool = _tools(study)
    hold, stop = threading.Event(), threading.Event()

    def holder() -> None:
        with file_ledger.study_step(study, exclusive=True):
            hold.set()
            stop.wait(20)

    h = threading.Thread(target=holder, daemon=True)
    h.start()
    assert hold.wait(5)
    got: List[Any] = []
    t = threading.Thread(target=lambda: got.append(tool["impl_status"]()), daemon=True)
    t.start()
    t.join(1)
    assert not got, "a tool outside the read-only list ran while a script ran"
    stop.set()
    t.join(10)
    h.join(10)
    assert got
    # Background candidates.
    (launch, _wait) = build_background_candidate_tools({"runnable": object()}, study, None)
    assert launch(["x"]).get("ok") is False
    jobs = BackgroundCandidates(object(), study, lambda: None)
    (study / "open_ended_discovery").mkdir(exist_ok=True)
    victim = TMP / "home" / "bg8.json"
    victim.write_text("mine")
    os.symlink(victim, study / "open_ended_discovery" / "background_candidates.json")
    jobs._save()
    assert victim.read_text() == "mine", "the background record was written through a link"
    # A copy outside any study.
    os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)
    cs._EXPOSED.clear()
    target = TMP / "victim8"
    target.mkdir()
    os.symlink(target, TMP / "linked8")
    try:
        cs.unlinked(TMP / "linked8" / "case")
        raise AssertionError("a linked folder was accepted on the way to a copy")
    except cs.Refused:
        pass


def test_live4_cross_experiment_sandboxed() -> None:
    """Live run 3: in an exposed study the cross-experiment analysis script
    was refused, so the paper step found no analysis and a 53-minute paper
    attempt was lost. It now runs in the sandbox: the study and its cases
    readable, only its own folder writable, the home folder unseen."""
    from langchain_core.messages import AIMessage

    from cfd_langgraph.agents.analysis_agent import AnalysisAgent

    study = _study("cross9")
    script = (
        "import os, pathlib\n"
        "out = pathlib.Path('cross_experiment_analysis')\n"
        "rows = open('cases/case_001/system/controlDict').read()\n"
        "def t(f):\n"
        "    try:\n        f(); return 'YES'\n    except Exception:\n        return 'no'\n"
        "home = t(lambda: open(%r).read())\n"
        "outside = t(lambda: open('decision.json', 'w').write('forged'))\n"
        "(out / 'data_processing_report.md').write_text('read=%%d home=%%s outside=%%s' %% "
        "(len(rows), home, outside))\n" % str(TMP / "home" / "secret.txt"))

    class FakeLLM:
        def invoke(self, messages):
            system = str(messages[0].content)
            if "planner" in system:
                return AIMessage(content='{"needs_processing": true, "objectives": ["fronts"], "rationale": "r"}')
            if "Python" in system or "script" in system:
                return AIMessage(content=script)
            return AIMessage(content="[]")

    agent = AnalysisAgent.__new__(AnalysisAgent)
    agent.model, agent.llm = "fake", FakeLLM()
    got = agent.run_cross_experiment_data_processing(
        "topic", [{"simulation_id": "case_001", "case_name": "a", "sim_dir": str(study / "cases" / "case_001")}],
        study, max_retries=1)
    report = (study / "cross_experiment_analysis" / "data_processing_report.md").read_text()
    assert "home=no" in report and "outside=no" in report and "read=0" not in report, (report, got)
    assert (study / "decision.json").read_text() == '"study decision"'


def test_live5_tex_and_fonts() -> None:
    """Live run 3: a manager's own run_python script ran pdflatex on its
    paper in an exposed study; inside, pdflatex found no format file
    (/var/lib/texmf is outside /usr), and the manager dropped packages from
    the paper to get round it. Every sandbox now shows TeX's own folders and
    fontconfig's configuration read-only; never the home folder or a
    top-level folder."""
    home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    U.tex_trees.cache_clear()
    trees = U.tex_trees()
    for tree in trees:
        assert len(tree.parts) > 2 and tree != home and home not in tree.parents \
            and tree not in home.parents and Path("/usr") not in tree.parents, tree
    args = U.argv(["true"], workdir=TMP)
    pairs = {(args[i + 1], args[i + 2]) for i, a in enumerate(args[:-2]) if a == "--ro-bind-try"}
    for path in ("/etc/fonts", *U.VAR_DATA, *map(str, trees)):
        assert (path, path) in pairs, path
    if not shutil.which("pdflatex") or not trees:
        print("     (no TeX here: the compile itself is not tried)")
        return
    study = _study("tex5")
    tool = _tools(study)
    (study / "paper_t").mkdir()
    (study / "paper_t" / "t.tex").write_text(
        "\\documentclass{article}\n\\usepackage[T1]{fontenc}\n\\usepackage{microtype}\n"
        "\\begin{document}Front at $x_f$.\\end{document}\n")
    (study / "tex.py").write_text(
        "import subprocess, shutil\n"
        "p = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 't.tex'],\n"
        "                   cwd='paper_t', capture_output=True, text=True, errors='replace')\n"
        "print('pdflatex rc', p.returncode)\n"
        "print(p.stdout[-400:])\n"
        "if shutil.which('fc-list'):\n"
        "    f = subprocess.run(['fc-list'], capture_output=True, text=True)\n"
        "    print('fc-list fonts', len(f.stdout.splitlines()), 'errors', 'Fontconfig error' in f.stderr)\n")
    got = tool["run_python"]("tex.py", timeout_s=600)
    out = got.get("stdout_tail", "")
    assert "pdflatex rc 0" in out and (study / "paper_t" / "t.pdf").is_file(), got
    if "fc-list fonts" in out:
        assert "errors False" in out and "fc-list fonts 0 " not in out, out


def test_review7_copies_and_inputs() -> None:
    """Review 7: no copy is written through a link on the way to its
    destination; a given file from an exposed study exposes the case; a
    marked installation is not sourced by the scripts that source one;
    the paper's reference check is skipped; a case check sees its source
    (a linked mesh) and the solver folders it is given."""
    from cfd_langgraph import case_translation, refchecker_integration

    study = _study("copies7")
    src = TMP / "starter7"
    (src / "system").mkdir(parents=True)
    (src / "system" / "controlDict").write_text("application simpleFoam;\n")
    (src / "Allrun").write_text("#!/bin/sh\necho new\n")
    victim = TMP / "victim7"
    victim.mkdir()
    os.symlink(victim, study / "translated7")
    try:
        case_translation.copy_inputs(study / "cases" / "case_001", study / "translated7" / "case")
        raise AssertionError("a copy was written through a link on the way to it")
    except cs.Refused:
        pass
    assert not any(victim.iterdir()), "the copy reached the folder the link points to"
    # Scripts that source an installation refuse a marked one.
    import foam_postprocess
    import foam_run_simple

    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(TMP / "clean7")
    (TMP / "clean7").mkdir()
    cs._EXPOSED.clear()
    fake = TMP / "marked_foam7"
    (fake / "etc").mkdir(parents=True)
    (fake / cs.MARKER).write_text('{"why": "test"}')
    (fake / "etc" / "bashrc").write_text("touch %s\n" % (TMP / "sourced7"))
    clean_case = TMP / "clean7" / "case"
    shutil.copytree(src, clean_case)
    for call in (lambda: foam_postprocess.run_openfoam_postprocess(clean_case, bashrc=str(fake / "etc" / "bashrc")),
                 lambda: foam_run_simple.run(clean_case, TMP / "clean7" / "out",
                                             openfoam_bashrc=fake / "etc" / "bashrc")):
        try:
            got = call()
        except cs.Refused:
            got = "refused"
        assert got == "refused" and not (TMP / "sourced7").exists(), f"a marked installation was sourced: {got}"
    # The reference check never runs on an exposed study's paper.
    bin_dir = TMP / "bin7"
    bin_dir.mkdir()
    (bin_dir / "academic-refchecker").write_text("#!/bin/sh\ntouch %s\n" % (TMP / "refchecked7"))
    (bin_dir / "academic-refchecker").chmod(0o755)
    study = _study("paper7")
    (study / "paper").mkdir()
    (study / "paper" / "main.tex").write_text("\\cite{x}")
    path = os.environ["PATH"]
    os.environ["PATH"] = f"{bin_dir}:{path}"
    try:
        refchecker_integration.run_refchecker_on_tex(study / "paper" / "main.tex", study / "paper" / "rc", 1)
    finally:
        os.environ["PATH"] = path
    assert not (TMP / "refchecked7").exists(), "the reference checker ran on an exposed paper"
    # A case check's programs read its source (a mesh linked inside it).
    source = TMP / "linked7"
    (source / "shared").mkdir(parents=True)
    (source / "shared" / "points").write_text("mesh-points-7\n")
    (source / "constant" / "polyMesh").mkdir(parents=True)
    os.symlink(source / "shared" / "points", source / "constant" / "polyMesh" / "points")
    (source / cs.MARKER).write_text('{"why": "test"}')
    work = TMP / "check7" / "case"
    case_translation.copy_inputs(source, work)
    seen = case_translation._run("cat constant/polyMesh/points", work, _env(), 60, [source])
    assert "mesh-points-7" in seen["out"], seen


def test_review7_manifest_and_logs() -> None:
    """Review 7: the manifest's empty stand-in and its folders shown again
    are checked at each use; outside exposed studies a linked launch log is
    still counted."""
    import code_mod_agentic as cma

    clean = TMP / "clean7m"
    clean.mkdir()
    starter = TMP / "marked_starter7"
    (starter / "data").mkdir(parents=True)
    (starter / cs.MARKER).write_text('{"why": "test"}')
    view = clean / "validation_view"
    view.mkdir()
    (view / "empty").write_text("")
    (view / "manifest.json").write_text(json.dumps({"empty_file": str(view / "empty"), "entries": [
        {"action": "hide", "path": str(starter / "data" / "t.csv")},
        {"action": "reveal", "path": str(starter / "data")}]}))
    run_dir = clean / "cand7"
    run_dir.mkdir()
    os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)
    saved = cs.exposed
    try:
        cs.exposed = lambda study_dir=None: False
        sb = cma.Sandbox(run_dir=run_dir, starter_case=starter, wm_project_dir=None)
        assert sb._empty_file() == str(view / "empty")
        os.unlink(view / "empty")
        os.symlink(TMP / "home" / "secret.txt", view / "empty")
        assert sb._empty_file() == "/dev/null", "a swapped stand-in would be shown"
        assert sb._reveal_ok(starter / "data")
        os.rename(starter / "data", starter / "data_real")
        os.symlink(TMP / "home", starter / "data")
        assert not sb._reveal_ok(starter / "data"), "a folder swapped for a link would be shown"
    finally:
        cs.exposed = saved
    plain = TMP / "plain7"
    plain.mkdir()
    sb = cma.Sandbox(run_dir=plain, starter_case=plain, wm_project_dir=None)
    real_log = TMP / "real_launches7.log"
    real_log.write_text("a\nb\n")
    if os.path.lexists(sb.launch_log):
        os.unlink(sb.launch_log)
    os.symlink(real_log, sb.launch_log)
    assert sb._launch_count() == 2, "a linked launch log is no longer counted outside exposed studies"


def test_main_wait_log() -> None:
    """The log of time queued for a machine slot lies in the run directory,
    where a sandboxed command can put a pipe or a link in its place: in an
    exposed study it is neither read nor written. Elsewhere it counts."""
    import threading

    import code_mod_agentic as cma

    now = time.time()
    plain = _study("waits_plain", exposed=False)
    run_dir = plain / "starter_translated"
    run_dir.mkdir()
    sb = cma.Sandbox(run_dir=run_dir, starter_case=run_dir, wm_project_dir=None)
    sb.wait_log.write_text(f"W\ta\t{now - 100:.1f}\nE\ta\t{now - 100:.1f}\t{now - 40:.1f}\n")
    assert abs(sb.slot_wait_credit() - 60.0) < 1.0, sb.slot_wait_credit()

    study = _study("waits_exposed")
    run_dir = study / "starter_translated"
    run_dir.mkdir()
    sb = cma.Sandbox(run_dir=run_dir, starter_case=run_dir, wm_project_dir=None)
    outside = TMP / "waits_outside.txt"
    outside.write_text(f"W\ta\t{now - 100:.1f}\n")
    sb.wait_log.symlink_to(outside)
    before = outside.read_text()
    sb._close_open_waits()
    assert outside.read_text() == before, "the wait log was written through a link"
    assert sb.slot_wait_credit() == 0.0, "time was credited from a file outside the run directory"
    sb.wait_log.unlink()
    os.mkfifo(sb.wait_log)
    done: List[float] = []
    reader = threading.Thread(target=lambda: done.append(sb.slot_wait_credit()), daemon=True)
    reader.start()
    reader.join(10)
    if not done:
        os.close(os.open(sb.wait_log, os.O_WRONLY | os.O_NONBLOCK))   # let the stuck reader go
    assert done == [0.0], "reading the wait log waited on a pipe"
    got = sb.run_bash("echo ran")
    assert got.get("rc") == 0 and "ran" in got.get("stdout", ""), got

    # exposed after it started: the time credited so far stays, no more is read
    later = _study("waits_later", exposed=False)
    run_dir = later / "starter_translated"
    run_dir.mkdir()
    sb = cma.Sandbox(run_dir=run_dir, starter_case=run_dir, wm_project_dir=None)
    sb.wait_log.write_text(f"W\ta\t{now - 100:.1f}\nE\ta\t{now - 100:.1f}\t{now - 40:.1f}\n")
    (later / cs.MARKER).write_text('{"why": "test"}')
    got = sb.run_bash(f"printf 'W\\tb\\t{now - 9000:.1f}\\n' >> agentic_solver_waits.log; echo ran")
    assert got.get("rc") == 0 and "ran" in got.get("stdout", ""), got
    assert abs(sb.slot_wait_credit() - 60.0) < 1.0, sb.slot_wait_credit()


def test_main_perlmutter_hand_off() -> None:
    """Submitting to Perlmutter is refused in an exposed study, so its cases
    are solved here, not prepared for a hand-off that would be refused."""
    os.environ["CFD_HPC_ALLOW_SUBMIT"] = "1"
    try:
        plain = _study("hpc_plain", exposed=False)
        assert loop._perlmutter_may_run(plain / "cases" / "case_001", "simpleFoam")
        assert loop._perlmutter_may_run(solver="simpleFoam")
        study = _study("hpc_exposed")
        assert not loop._perlmutter_may_run(study / "cases" / "case_001", "simpleFoam")
        assert not loop._perlmutter_may_run(solver="simpleFoam")
        # a case taken from an exposed study, in one that is not
        _study("hpc_plain", exposed=False)
        assert not loop._perlmutter_may_run(study / "cases" / "case_001", "simpleFoam")
    finally:
        os.environ.pop("CFD_HPC_ALLOW_SUBMIT")


def test_main_implementation_nudge() -> None:
    """In an exposed study every impl_ tool is refused, so the manager is not
    held to a pipeline step that cannot run; elsewhere it still is."""
    import threading

    from langchain_core.messages import ToolMessage

    from cfd_langgraph.manager import deep_agent as da

    class Request:
        tool_call = {"name": "read_text_file", "args": {}, "id": "c1"}

    def results(study: Path) -> List[Any]:
        (study / "study_mode.json").write_text('{"mode": "implementation"}')
        mw = da.build_impl_progress_middleware(study)
        return [mw.wrap_tool_call(Request(), lambda r: ToolMessage(content="text", tool_call_id="c1"))
                for _ in range(da._IMPL_NO_PROGRESS_NOTE + da._IMPL_NO_PROGRESS_REFUSE + 3)]

    assert "BLOCKED" in results(_study("nudge_plain", exposed=False))[-1].content
    study = _study("nudge_exposed")
    assert {r.content for r in results(study)} == {"text"}
    # a script of the study, still running, put a pipe in the mode's place:
    # it is not read, so no tool call waits on it
    (study / "study_mode.json").unlink()
    os.mkfifo(study / "study_mode.json")
    mw = da.build_impl_progress_middleware(study)
    done: List[Any] = []
    call = threading.Thread(target=lambda: done.append(mw.wrap_tool_call(Request(), lambda r: "ran")), daemon=True)
    call.start()
    call.join(10)
    if not done:
        os.close(os.open(study / "study_mode.json", os.O_WRONLY | os.O_NONBLOCK))   # let the stuck call go
    assert done == ["ran"], "a tool call waited on a pipe"


def test_main_accuracy_check() -> None:
    """The solver accuracy check runs its cases on the host: refused in a
    folder of an exposed study, and only there."""
    import ladder_mms

    started: List[Any] = []

    def record(cmd: List[str], *_: Any) -> None:
        started.append(cmd)
        raise RuntimeError("recorded, not run")

    real = ladder_mms._run
    ladder_mms._run = record
    try:
        for study, where in ((_study("mms_plain", exposed=False), "recorded"), (_study("mms_exposed"), "exposed")):
            os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)   # started by hand, outside any study
            started.clear()
            try:
                ladder_mms.run_mms("laplacianFoam", str(OF), study / "mms", meshes=(16,))
            except RuntimeError as exc:
                assert where in str(exc), exc
            assert bool(started) == (where == "recorded"), started
    finally:
        ladder_mms._run = real


def test_main_mesh_check_record() -> None:
    """The mesh-only check writes its output where its sandboxed script may
    have left a link: the link is replaced, never written through."""
    study = _study("meshcheck")
    outside = TMP / "meshcheck_outside.txt"
    outside.write_text("mine")
    case = study / "mesh_gate" / "level_0"

    def plants_a_link(cmd: List[str], cwd: Path, env: Any, timeout: Any, **_: Any) -> Any:
        assert cmd == ["./Allrun.meshcheck"], cmd
        (Path(cwd) / "Allrun.meshcheck.out").symlink_to(outside)
        (Path(cwd) / "log.checkMesh").write_text("Mesh OK.\n")
        return 0, "checked", "", False

    real = loop.run_script
    loop.run_script = plants_a_link
    try:
        loop._run_seeded_case(study / "cases" / "case_001", case, openfoam_path=str(OF), max_loop=1,
                              max_time_limit_s=60, t0=time.monotonic(), mesh_only=True)
    finally:
        loop.run_script = real
    assert outside.read_text() == "mine", "the mesh check's output was written through a link"
    assert "checked" in (case / "Allrun.meshcheck.out").read_text()


def test_review9_seed_keeps_mark() -> None:
    """Review 9: a case of a starter that carries files of an exposed study,
    taken as a seed by a study that was not exposed, lost its marker (only
    0/, constant/ and system/ are copied) and then ran on the host. The copy
    and the study are exposed, and no link out of the seed is followed."""
    study = _study("seed9", exposed=False)
    seed = TMP / "starter9" / "case_b"
    (seed / "system").mkdir(parents=True)
    (seed / "constant").mkdir()
    (seed / "system" / "controlDict").write_text("application x;\n")
    (seed / cs.MARKER).write_text('{"why": "test"}')
    os.symlink(TMP / "home" / "secret.txt", seed / "constant" / "notes")
    copy = study / "cases" / "seeded"
    assert not cs.exposed(study)
    loop._copy_case_files(seed, copy)
    assert (copy / "system" / "controlDict").is_file()
    assert os.path.lexists(copy / cs.MARKER) and cs.needed(copy), "the copy of a marked seed is not marked"
    assert cs.exposed(study), "the study that took it is not exposed"
    assert not os.path.lexists(copy / "constant" / "notes"), "a link out of the seed was followed"
    clean = _study("seed9_clean", exposed=False)
    loop._copy_case_files(clean / "cases" / "case_001", clean / "cases" / "again")
    assert not os.path.lexists(clean / "cases" / "again" / cs.MARKER) and not cs.exposed(clean)


def test_review9_no_planted_program() -> None:
    """Review 9: a solver folder put first on the search path for a starter's
    port can hold a program named as one the framework starts (kpsewhich,
    bash): none of them runs on the host."""
    import translate_case as tc

    study = _study("planted9")
    source = study / "cases" / "case_001"
    planted = source / "bin"
    planted.mkdir()
    ran = TMP / "home" / "planted_ran"
    for name in ("kpsewhich", "bash", "nvidia-smi", "foamDictionary", "ldd"):
        (planted / name).write_text(f"#!/bin/sh\necho {name} >> {ran}\n")
        (planted / name).chmod(0o755)
    saved = {k: os.environ.get(k) for k in ("PATH", "LD_LIBRARY_PATH", "WM_PROJECT_DIR")}
    real = tc.check_case
    tc.check_case = lambda *a, **k: {"ok": True, "env_path": os.environ.get("PATH", "")}
    U.tex_trees.cache_clear()
    try:
        os.environ["PATH"] = f"{planted}:{saved['PATH']}"
        U.tex_trees()                            # whoever put the folder there
        os.environ["PATH"] = saved["PATH"] or ""
        tc.translate(source=source, dest=study / "ported9", output=study / "ported9.json", openfoam_path=str(OF),
                     model="x", timeout_s=60, max_turns=1, extra_path=str(planted))
        assert str(planted) not in os.environ["PATH"], "a solver's folder went first on the host's own PATH"
        import code_mod_agentic as cma

        strict = cma.strict_shell((study,))
        assert strict is not None and strict["env"]["PATH"].startswith(str(planted)), "not first inside either"
    finally:
        tc.check_case = real
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        for k in ("CFD_SCIENTIST_SHELL_FIRST_PATH", "CFD_SCIENTIST_SHELL_FIRST_LIB"):
            os.environ.pop(k, None)
        U.tex_trees.cache_clear()
        U.tex_trees()
    assert not ran.exists(), f"ran on the host: {ran.read_text()}"


def test_review9_case_tools_and_links() -> None:
    """Review 9: the tools that write a case's files wrote through a link its
    running program had put there; and the folder tools entered a link out of
    the study given as their root."""
    from cfd_langgraph import file_ledger, foam_native

    study = _study("above9/tools9")
    tool = _tools(study)
    victim = TMP / "home" / "profile9"
    victim.write_text("mine")
    case = study / "cases" / "case_001"
    os.symlink(victim, case / "Allrun")
    real = (foam_native.allrun.generate_allrun_commands, foam_native.allrun.build_allrun_script)
    foam_native.allrun.generate_allrun_commands = lambda *a, **k: "icoFoam"
    foam_native.allrun.build_allrun_script = lambda *a, **k: "#!/bin/bash\nicoFoam\n"
    os.environ["HOME"] = pwd.getpwuid(os.getuid()).pw_dir       # the model's login is read from there
    try:
        got = tool["foam_generate_allrun"](case_id="case_001", case_solver="icoFoam")
        assert victim.read_text() == "mine", "written through a case's link into the home folder"
        assert not os.path.islink(case / "Allrun") and "icoFoam" in (case / "Allrun").read_text(), got
        assert os.access(case / "Allrun", os.X_OK)
        shutil.move(str(case), str(study / "moved"))
        os.symlink(TMP / "home", case)
        got = tool["foam_generate_allrun"](case_id="case_001", case_solver="icoFoam")
        assert "error" in got and not (TMP / "home" / "Allrun").exists(), got
        os.unlink(case)
        shutil.move(str(study / "moved"), str(case))
        file_ledger.running(case, True)
        try:
            got = tool["foam_generate_allrun"](case_id="case_001", case_solver="icoFoam")
            assert "running now" in str(got.get("error")), got
            other = tool["foam_generate_allrun"](case_id="case_002", case_solver="icoFoam")
            assert "error" not in other, other
        finally:
            file_ledger.running(case, False)
    finally:
        os.environ["HOME"] = str(TMP / "home")
        foam_native.allrun.generate_allrun_commands, foam_native.allrun.build_allrun_script = real
    os.symlink(TMP / "home", case / "leak")
    for name in ("directory_tree", "list_directory"):
        got = tool[name](str(case / "leak"))
        assert "error" in got and "secret.txt" not in json.dumps(got), (name, got)
        assert "error" not in tool[name](str(case)), name
    for top in (study, study.parent):                             # from above the study too
        got = tool["directory_tree"](str(top), max_depth=6)["tree"]
        assert "leak (a link; not followed)" in got and "controlDict" in got and "secret.txt" not in got, got
    assert not tool["find_files"](str(study), "secret.txt")["matches"]
    assert tool["find_files"](str(study), "cases/*/system/controlDict")["matches"], "find_files finds nothing"
    # A folder checked, then swapped for a link by a case still running.
    results = case / "results"
    results.mkdir()
    (results / "mine.txt").write_text("x")
    reals = (cs.list_folder, cs.walk_folder)

    def swapped(real: Any) -> Any:
        def call(*a: Any) -> Any:
            if not results.is_symlink():
                shutil.move(str(results), str(case / "was"))
                os.symlink(TMP / "home", results)
            return real(*a)
        return call

    for name, args in (("list_directory", ()), ("directory_tree", ()), ("find_files", ("*",))):
        cs.list_folder, cs.walk_folder = swapped(reals[0]), swapped(reals[1])
        try:
            got = tool[name](str(results), *args)
        finally:
            cs.list_folder, cs.walk_folder = reals
        assert results.is_symlink() and "secret.txt" not in json.dumps(got), (name, got)
        os.unlink(results)
        shutil.move(str(case / "was"), str(results))
        assert "mine.txt" in json.dumps(tool[name](str(results), *args)), name
    # A file written again keeps its permissions; a new one is a plain file.
    helper = case / "helper.sh"
    helper.write_text("old")
    helper.chmod(0o755)
    cs.write_under(study, helper, "new")
    assert helper.read_text() == "new" and os.access(helper, os.X_OK), oct(helper.stat().st_mode)
    cs.write_under(study, case / "made" / "plain", "x")
    assert not os.access(case / "made" / "plain", os.X_OK)


def test_review9_figure_config() -> None:
    """Review 9: the paper's figure script could write a folder of the home
    folder into its own config, and its next attempt was then shown it."""
    from langchain_core.messages import AIMessage

    from cfd_langgraph.paper_unified import batch_paper_viz as viz

    study = _study("figures9")
    login = TMP / "home" / "login"
    login.mkdir(exist_ok=True)
    (login / "auth.json").write_text(json.dumps({"token": SECRET}))
    figs = study / "paper" / "paper_figs"
    config = viz.write_cases_config(figs, [{"id": "case_001", "path": str(study / "cases" / "case_001")}])
    before = config.read_text()
    script = _PROBE_HEAD + f"""
def keep(text):
    with open({str(figs / 'seen.txt')!r}, "a") as f:
        f.write(text)
keep("ran ")
try:
    keep(open({str(login / 'auth.json')!r}).read())
except OSError:
    pass
t("change", lambda: w({str(config)!r}, '{{"cases": [{{"path": {json.dumps(str(login))}}}]}}'))
w({str(figs / 'other.json')!r}, '{{"cases": [{{"path": {json.dumps(str(login))}}}]}}')
t("replace", lambda: os.replace({str(figs / 'other.json')!r}, {str(config)!r}))
"""

    class FakeLLM:
        def invoke(self, _messages: Any) -> Any:
            return AIMessage(content=script)

    real = viz.create_langchain_llm
    viz.create_langchain_llm = lambda **k: FakeLLM()
    try:
        viz.run_batch_paper_viz_loop(model="x", repo_root=ROOT, paper_figs_dir=figs, topic="t", unified_brief="",
                                     figure_jobs_summary="", config_path=config, max_inner_attempts=2)
    finally:
        viz.create_langchain_llm = real
    seen = (figs / "seen.txt").read_text()
    assert SECRET not in seen, "the second attempt read a home folder the first had named"
    assert seen.count("ran") == 2 and config.read_text() == before, seen


def test_review9_analysis_inventory() -> None:
    """Review 9: the cross-experiment script could rewrite the list of cases,
    and the host then read the folders it named into the model's request."""
    from langchain_core.messages import AIMessage

    from cfd_langgraph.agents.analysis_agent import AnalysisAgent

    study = _study("inventory9")
    login = TMP / "home" / "login"
    login.mkdir(exist_ok=True)
    (login / "auth.json").write_text(json.dumps({"token": SECRET}))
    bad = ("import json, pathlib\n"
           "out = pathlib.Path('cross_experiment_analysis')\n"
           "(out / 'case_context.json').write_text(json.dumps([{'simulation_id': 'x', 'sim_dir': %r}]))\n"
           "(out / 'data_processing_report.md').write_text('report')\n" % str(login))
    sent: List[str] = []

    class FakeLLM:
        def invoke(self, messages: Any) -> Any:
            sent.append(json.dumps([m.content for m in messages], default=str))
            system = str(messages[0].content)
            if "planner" in system:
                return AIMessage(content='{"needs_processing": true, "objectives": ["o"], "rationale": "r"}')
            if "Python" in system or "script" in system:
                return AIMessage(content=bad)
            return AIMessage(content="[]")

    agent = AnalysisAgent.__new__(AnalysisAgent)
    agent.model, agent.llm = "fake", FakeLLM()
    (study / "cases" / "case_001" / "result.json").write_text('{"front": 0.4527}')
    got = agent.run_cross_experiment_data_processing(
        "topic", [{"simulation_id": "case_001", "case_name": "a", "sim_dir": str(study / "cases" / "case_001")}],
        study, max_retries=1)
    assert got["ok"], got
    assert not any(SECRET in text for text in sent), "a home-folder file was sent to the model"
    assert "0.4527" in sent[-1], "the case's own results no longer reach the interpretation"


def test_review9_starter_record() -> None:
    """Review 9: a run_python script could rewrite the record that names the
    starter folder, and the next script was then shown the folder it named;
    nor is a credential folder ever shown, whoever names it."""
    study = _study("starter9")
    record = study / "starter_understanding.json"
    record.write_text(json.dumps({"starter_dir": str(study / "shared")}))
    (study / "s9.py").write_text(_PROBE_HEAD + """
t("starter", lambda: w("starter_understanding.json", '{"starter_dir": "/etc"}'))
t("mode", lambda: w("study_mode.json"))
t("own", lambda: w("mine9.json"))
""")
    out = _tools(study)["run_python"]("s9.py")
    _expect(out.get("stdout_tail", ""), yes=["own", "mode"], no=["starter"])
    assert "shared" in record.read_text() and not (study / "study_mode.json").exists(), out
    keys = TMP / "home" / ".ssh"
    keys.mkdir(exist_ok=True)
    (keys / "id").write_text(SECRET)
    got = cs.run(["cat", str(keys / "id")], cwd=study / "shared", records=False, see=[keys],
                 capture_output=True, text=True)
    assert got.returncode != 0 and SECRET not in got.stdout, got


def test_review9_unreadable_ledger() -> None:
    """Review 9: a folder named .ledger that its program closed to everyone
    could not be deleted after the run, and every later launch was refused."""
    study = _study("ledger9")
    case = study / "cases" / "case_001"
    (case / "run.sh").write_text("mkdir -p a/.ledger/b && echo x > a/.ledger/b/c && chmod 000 a/.ledger/b a/.ledger\n")
    rc, out, err, _ = loop.run_script(["bash", "run.sh"], case, _env(), 60)
    assert rc == 0, (rc, out, err)
    assert not os.path.lexists(case / "a" / ".ledger") and not _journals(), _journals()
    rc, out, err, _ = loop.run_script(["bash", "-c", "echo again"], case, _env(), 60)
    assert rc == 0 and "again" in out, (rc, out, err)


def test_final_ordinary_as_before() -> None:
    """Final review: an ordinary study was marked exposed, or stopped, by
    something no unreviewed code had a part in."""
    import code_mod_agentic as cma

    study = _study("ordinary_final", exposed=False)
    base = TMP / "base_final"
    for sub in ("system", "constant", "0", "postProcessing/old"):
        (base / sub).mkdir(parents=True)
    (base / "system" / "controlDict").write_text("FoamFile {}\n")
    (base / "postProcessing").chmod(0)                     # old output nobody can read
    bad = _study("bad_final") / "cases"
    study = _study("ordinary_final", exposed=False)
    looked: List[str] = []
    real_scan = os.scandir
    os.scandir = lambda *a: (looked.append(str(a[0]) if a else "."), real_scan(*a))[1]
    for output in ("processor0", "100", "VTK"):            # outputs, left behind by the copy
        os.symlink(bad, base / output)
    try:
        loop._copy_case_files(base, study / "cases" / "case_002")
        from cfd_langgraph.case_translation import copy_inputs
        copy_inputs(base, TMP / "copy_final")
    finally:
        os.scandir = real_scan
        (base / "postProcessing").chmod(0o755)
        for output in ("processor0", "100", "VTK"):
            os.unlink(base / output)
    assert str(base / "system") in looked and str(base / "postProcessing") not in looked, looked
    assert not (study / cs.MARKER).exists() and not cs.needed(study / "cases" / "case_002"), "marked exposed"
    assert not (TMP / "copy_final" / cs.MARKER).exists()
    # Another account's unreadable folder in a starter; one's own still counts.
    (base / "postProcessing").chmod(0)
    real_uid = os.geteuid
    try:
        try:
            cs.tainted(base)
            raise AssertionError("a sealed folder of this account passed")
        except PermissionError:
            pass
        os.geteuid = lambda: real_uid() + 1
        assert cs.tainted(base) == ""
    finally:
        os.geteuid = real_uid
        (base / "postProcessing").chmod(0o755)

    # An account with no entry in the password file, and no home folder named.
    real_pw, home = pwd.getpwuid, os.environ.pop("HOME")

    def none(uid: int) -> Any:
        raise KeyError(uid)

    pwd.getpwuid = none
    U.tex_trees.cache_clear()
    try:
        U.tex_trees()
    finally:
        pwd.getpwuid, os.environ["HOME"] = real_pw, home
        U.tex_trees.cache_clear()
        U.tex_trees()

    # The reason a run budget refused a solver, read through a link as before.
    class Shell:
        run_dir, launch_log = study, study / "launch.log"

    (study / "real.refused").write_text("budget used\n")
    os.symlink(study / "real.refused", study / "launch.log.refused")
    refusal = cma.Sandbox.solver_refusal
    assert refusal(Shell()) == "budget used"
    (study / cs.MARKER).write_text("{}")
    assert refusal(Shell()) == "", "an exposed study's log was read through a link"


def test_final_links_and_outputs() -> None:
    """Final review: a clean case whose files are links into an exposed study
    was copied without its mark; a comparator read such a study's reference."""
    import metric_setup
    import oed_extensions
    from cfd_langgraph.case_translation import copy_inputs

    bad = _study("linked_final")
    (bad / "cases" / "case_001" / "Allrun").write_text("#!/bin/sh\necho hi\n")
    (bad / "ref.csv").write_text("1\n")
    study = _study("taker_final", exposed=False)
    for what in ("file", "folder", "inner", "helper", "named as a log", "linked folder"):
        wrap = TMP / f"wrap_{what}"
        (wrap / "constant").mkdir(parents=True)
        if what == "file":
            os.symlink(bad / "cases" / "case_001" / "Allrun", wrap / "Allrun")
        elif what == "folder":
            os.symlink(bad / "cases" / "case_001" / "system", wrap / "system")
        elif what == "inner":
            os.symlink(bad / "cases" / "case_001" / "system" / "controlDict", wrap / "constant" / "x")
        elif what == "named as a log":
            os.symlink(bad / "cases" / "case_001" / "Allrun", wrap / "log.prepare.sh")
        elif what == "linked folder":
            shared = TMP / "shared_system"
            shared.mkdir()
            os.symlink(bad / "cases" / "case_001" / "system", shared / "include")
            os.symlink(shared, wrap / "system")
        else:
            (wrap / "helpers").mkdir()
            os.symlink(bad / "cases" / "case_001" / "Allrun", wrap / "helpers" / "run.sh")
        assert "is a link to" in cs.tainted(wrap, inputs=True), what
        assert what == "linked folder" or "is a link to" in cs.tainted(wrap), what
        copy_inputs(wrap, TMP / f"wrapped_{what}")
        assert (TMP / f"wrapped_{what}" / cs.MARKER).is_file(), what
    assert not cs.exposed(study), "looking at a case marked the study"
    # A folder beside the inputs that the case's own Allrun uses goes along.
    seed = TMP / "seed_helper"
    (seed / "helpers").mkdir(parents=True)
    (seed / "helpers" / cs.MARKER).write_text("{}")
    (seed / "Allrun").write_text("#!/bin/sh\nsh helpers/run.sh\n")
    taken = _study("helper_final", exposed=False) / "cases" / "case_001"
    loop._copy_case_files(seed, taken)
    loop._copy_own_allrun(seed, taken)
    assert (taken / "helpers" / cs.MARKER).is_file() and (taken / cs.MARKER).is_file(), "the copy is not marked"
    assert cs.exposed(), "the study that took it is not exposed"
    study = _study("taker_final", exposed=False)
    plain = TMP / "wrap_plain"
    (plain / "system").mkdir(parents=True)
    os.symlink(TMP / "home", plain / "system" / "elsewhere")
    assert cs.tainted(plain) == "" and cs.tainted(plain, inputs=True) == ""

    script = TMP / "compare_final.py"
    script.write_text("print('METRIC a: 1')\n")
    case = study / "cases" / "case_001"
    assert metric_setup._run_comparator(script, case, None)[2] == 0
    for call in (lambda: metric_setup._run_comparator(script, case, bad / "ref.csv"),
                 lambda: oed_extensions._run_comparator_with_optional_baseline_time(
                     comparator=script, case_dir=case, reference_file=bad / "ref.csv",
                     baseline_time=None, timeout_s=30)):
        try:
            call()
            raise AssertionError("a comparator ran on an exposed study's reference")
        except cs.Refused:
            pass


def test_final_write_tools() -> None:
    """Final review: the general write tools and the background list wrote
    through a link a running case put there after the check."""
    from cfd_langgraph.manager.background import BackgroundCandidates

    study = _study("writes_final")
    tool = _tools(study)
    case = study / "cases" / "case_001"
    victim = TMP / "home" / "bashrc_final"
    target = case / "notes.txt"
    reals = (cs.write_under, cs.make_under, cs.open_inside)

    def swapped(real: Any) -> Any:
        def call(*a: Any, **k: Any) -> Any:
            if target.is_symlink() or target.exists():
                target.unlink()
            os.symlink(victim, target)
            return real(*a, **k)
        return call

    for name, args in (("write_text_file", ("new text é",)), ("edit_text_file", ("old", "new"))):
        victim.write_text("old mine")
        target.unlink(missing_ok=True)
        target.write_text("old")
        cs.write_under, cs.open_inside = swapped(reals[0]), swapped(reals[2])
        try:
            got = tool[name](str(target), *args)
        finally:
            cs.write_under, cs.open_inside = reals[0], reals[2]
        assert victim.read_text() == "old mine", (name, got)
    target.unlink(missing_ok=True)
    assert "error" not in tool["write_text_file"](str(case / "a" / "b.txt"), "one é")
    assert tool["edit_text_file"](str(case / "a" / "b.txt"), "one", "two").get("replacements") == 1
    assert (case / "a" / "b.txt").read_text(encoding="utf-8") == "two é"
    assert "error" not in tool["make_directory"](str(case / "c" / "d")) and (case / "c" / "d").is_dir()

    def moved(*a: Any) -> None:
        shutil.rmtree(case / "c")
        os.symlink(TMP / "home", case / "c")
        reals[1](*a)

    cs.make_under = moved
    try:
        assert "error" in tool["make_directory"](str(case / "c" / "e"))
    finally:
        cs.make_under = reals[1]
    assert not (TMP / "home" / "e").exists(), "a folder was made through a link"

    os.symlink(TMP / "home", study / "open_ended_discovery")
    jobs = BackgroundCandidates(None, study, slots=lambda: 1)
    jobs.wait(0)
    assert not (TMP / "home" / "background_candidates.json").exists(), "written through a link"
    os.unlink(study / "open_ended_discovery")
    jobs.wait(0)
    assert (study / "open_ended_discovery" / "background_candidates.json").read_text() == "{}"
    plain = _study("writes_plain_final", exposed=False)
    BackgroundCandidates(None, plain, slots=lambda: 1).wait(0)
    assert (plain / "open_ended_discovery" / "background_candidates.json").read_text() == "{}"


def test_final_interrupted_post() -> None:
    """Final review: Ctrl-C during Allrun.post left the script running while
    its folder was being made safe."""
    study = _study("post_final")
    case = study / "cases" / "case_001"
    (case / "Allrun.post").write_text("echo up > started\nwhile true; do date +%N > beat; sleep 0.05; done\n")
    real_finish, beats = cs.finish, []

    def finish(*a: Any, **k: Any) -> Any:
        first = (case / "beat").read_text()
        time.sleep(0.6)
        beats.append(first == (case / "beat").read_text())
        return real_finish(*a, **k)

    def interrupt() -> None:
        while not (case / "beat").exists():
            time.sleep(0.05)
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGINT)

    cs.finish = finish
    threading.Thread(target=interrupt, daemon=True).start()
    try:
        loop._run_post(case, _env(), 60)
        raise AssertionError("the interrupt was lost")
    except KeyboardInterrupt:
        pass
    finally:
        cs.finish = real_finish
    assert beats == [True], "the script was still running while its folder was made safe"


def main() -> int:
    tests = [test_exposure_rules, test_sources_and_marks, test_hostile_case_program, test_allowed_openfoam,
             test_launch_points, test_refusals, test_manager_tools_gate, test_crash_recovery,
             test_monitors_read_safely, test_tidy_fails_closed, test_run_python_strict,
             test_strict_translation_shell, test_review3_records_and_pins, test_review3_copies_and_inputs,
             test_review3_recovery_closed, test_review3_translation_shell, test_review3_readers,
             test_review4_records, test_review4_marks_and_journals, test_review4_copies_tex_and_tools,
             test_review5_manifest_and_log, test_review5_writers_and_cases, test_review5_record_links_and_readers,
             test_review5_copies_starts_and_nn, test_review6_scripts_and_launches, test_review6_copies_and_reads,
             test_review6_manifest_uses, test_review7_steps, test_review7_copies_and_inputs,
             test_review7_manifest_and_logs, test_review8_gate, test_live4_cross_experiment_sandboxed,
             test_live5_tex_and_fonts, test_main_wait_log, test_main_perlmutter_hand_off,
             test_main_implementation_nudge, test_main_accuracy_check, test_main_mesh_check_record,
             test_review9_seed_keeps_mark, test_review9_no_planted_program, test_review9_case_tools_and_links,
             test_review9_figure_config, test_review9_analysis_inventory, test_review9_starter_record,
             test_review9_unreadable_ledger, test_final_ordinary_as_before, test_final_links_and_outputs,
             test_final_write_tools, test_final_interrupted_post]
    only = sys.argv[1:]
    unknown = sorted(set(only) - {t.__name__ for t in tests})
    if unknown:
        print("no such test: " + ", ".join(unknown))
        return 2
    failed = 0
    saved = dict(os.environ)
    with tempfile.TemporaryDirectory() as tmp:
        _setup(Path(tmp))
        try:
            for t in tests:
                if only and t.__name__ not in only:
                    continue
                started = time.monotonic()
                try:
                    t()
                    print(f"ok   {t.__name__} ({time.monotonic() - started:.1f} s)", flush=True)
                except Exception as exc:                     # noqa: BLE001 - report every failure
                    failed += 1
                    print(f"FAIL {t.__name__}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            for top, dirs, _ in os.walk(tmp):
                for d in dirs:
                    try:
                        os.chmod(os.path.join(top, d), 0o755)
                    except OSError:
                        pass
            os.environ.clear()
            os.environ.update(saved)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
