"""Solvers the agent adds (cfd_langgraph.shelf_agent): what the sandbox
denies, the entry format, names, revisions and study limits, the sandboxed
build and test, tampering, who may use a build and in which case, locks, and
that the six repository entries behave as before.

Uses local git repositories made here (file:// through a test-only switch), a
stand-in OpenFOAM (an etc/bashrc), and a shelf and a study in a temporary
folder. Needs bubblewrap; no network and no OpenFOAM.

Run: python scripts/test_shelf_add.py [test names...]
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cfd_langgraph import openfoam_version as ov  # noqa: E402
from cfd_langgraph import shelf_agent as sa  # noqa: E402
from cfd_langgraph import solver_shelf as shelf  # noqa: E402
from cfd_langgraph import untrusted as U  # noqa: E402

TMP: Path = Path()
PROFILE: Dict[str, Any] = {}
S: Dict[str, Any] = {}          # what earlier tests leave for later ones

MIT = ("MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy of this "
       "software, to deal in the Software without restriction.\n")
CONTROL = "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\napplication %s;\n"


def allwmake(prog: str, extra: str = "") -> str:
    return f"""#!/bin/bash
set -e
mkdir -p "$FOAM_USER_APPBIN"
cat > "$FOAM_USER_APPBIN/{prog}" <<'EOF'
#!/bin/bash
if [ "$1" = "-help" ]; then echo "Usage: {prog}"; exit 0; fi
v=$(cat constant/value)
echo "result $((v * 2))" > result.txt
echo End
EOF
chmod +x "$FOAM_USER_APPBIN/{prog}"
{extra}
"""


def good_checks(extra_checks: str = "") -> str:
    return f'''from pathlib import Path


def measure(case, ctx):
    return {{"doubled": float((case / "result.txt").read_text().split()[1])}}


CHECKS = [
    {{
        "name": "doubles the value",
        "tutorial": "tutorials/double",
        "run": "PROG > log.run 2>&1",
        "measure": measure,
        "expect": [{{"quantity": "doubled", "reference": 42.0, "rel_tol": 0.01, "source": "2 x 21"}}],
        "source": "arithmetic",
        "timeout": 60,
    }},{extra_checks}
]
'''


def make_repo(name: str, prog: str, build_extra: str = "", links: Optional[Dict[str, str]] = None) -> str:
    repo = TMP / "repos" / name
    content = {"Allwmake": allwmake(prog, build_extra), "LICENSE": MIT, "README.md": f"# {name}\n",
               "tutorials/double/system/controlDict": CONTROL % prog, "tutorials/double/constant/value": "21\n"}
    for rel, text in content.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (repo / "Allwmake").chmod(0o755)
    for rel, target in (links or {}).items():
        (repo / rel).symlink_to(target)
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    for cmd in (["init", "-q", "-b", "main"], ["add", "-A"],
                ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True, env=env)
    return f"file://{repo}"


def entry_yaml(name: str, repo: str, commit: str, prog: str, **over: Any) -> str:
    doc = {"name": name, "summary": "Doubles a number.", "domains": ["arithmetic flow"], "repo": repo,
           "license": "MIT", "builds": [{"fork": "openfoam.org", "versions": ["10"], "ref": commit,
                                         "build": "./Allwmake"}],
           "provides": {"applications": [prog]}, "usage": f"Set application {prog}.", "tutorials": "tutorials"}
    doc.update(over)
    return yaml.safe_dump(doc, sort_keys=False)


def new_solver(name: str, prog: str, build_extra: str = "", checks: str = "",
               study: Optional[Path] = None) -> Dict[str, Any]:
    """Fetch and add a fresh agent solver; the add result with its commit."""
    repo = make_repo(name, prog, build_extra)
    got = sa.fetch(name, repo, "main", str(TMP / "of"), study_dir=study)
    text = (checks or good_checks()).replace("PROG", prog)
    added = sa.add(name, entry_yaml(name, repo, got["commit"], prog), text, study_dir=study)
    return {**added, "commit": got["commit"], "repo": repo}


def refused(fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except (sa.Refused, sa.Busy) as exc:
        return str(exc)
    raise AssertionError(f"{fn.__name__}{args[:1]} was not refused")


def install(name: str, revision: Optional[int] = None, study: Optional[Path] = None) -> Dict[str, Any]:
    return sa.install(name, revision, str(TMP / "of"), jobs=2, timeout=120, study_dir=study,
                      say=lambda _msg: None)


def case(folder: str, application: str) -> Path:
    path = TMP / "cases" / folder
    (path / "system").mkdir(parents=True, exist_ok=True)
    (path / "system" / "controlDict").write_text(CONTROL % application)
    return path


# --------------------------------------------------------------------------- #
# Tests                                                                         #
# --------------------------------------------------------------------------- #

def test_sandbox_denies() -> None:
    """G5: a program inside cannot read a planted home file, a file in a
    temporary folder, an unlisted /etc file, write outside its folder, reach
    the outside network or see an API key; loopback works."""
    home = TMP / "fakehome"
    home.mkdir()
    (home / "secret.txt").write_text("home-secret")
    planted_dir = Path(tempfile.mkdtemp())
    (planted_dir / "planted.txt").write_text("tmp-secret")
    work = TMP / "work"
    work.mkdir()
    issue = Path("/etc/issue").read_text().strip() if Path("/etc/issue").is_file() else "no-etc-issue-here"
    os.environ["OPENAI_API_KEY"] = "sk-must-not-leak"
    loop = ("import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(1); "
            "c=socket.create_connection(s.getsockname()); a,_=s.accept(); c.send(b'hi'); "
            "print('loopback=' + ('ok' if a.recv(2)==b'hi' else 'bad'))")
    script = (f"cat {home}/secret.txt; cat {planted_dir}/planted.txt; cat /etc/issue; touch {TMP}/written.txt; "
              "echo key=${OPENAI_API_KEY:-none}; "
              "(exec 3<>/dev/tcp/1.1.1.1/53) 2>/dev/null && echo outside=open || echo outside=closed; "
              f"/usr/bin/python3 -c \"{loop}\"")
    try:
        out = U.run(U.shell(script), workdir=work, timeout=60, rw=[work])
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
        shutil.rmtree(planted_dir, ignore_errors=True)
    text = out["stdout"] + out["stderr"]
    assert "home-secret" not in text and "tmp-secret" not in text, text
    assert issue not in out["stdout"], "an unlisted /etc file was readable"
    assert not (TMP / "written.txt").exists(), "wrote outside its folder"
    assert "key=none" in text and "outside=closed" in text and "loopback=ok" in text, text


def test_good_entry_end_to_end() -> None:
    """G1: fetched, added, built and tested; usable only with the setting on."""
    study = TMP / "study"
    study.mkdir()
    S["study"] = study
    repo = make_repo("fakeSolver", "fakeFoam")
    got = sa.fetch("fakeSolver", repo, "main", str(TMP / "of"), study_dir=study)
    assert got["licenses"] == ["MIT"] and got["tutorial_cases"] == ["tutorials/double"], got
    assert "solver.yaml" in got["entry_format"] and got["commit"] in got["entry_format"]
    assert not os.access(Path(got["source"]) / "Allwmake", os.W_OK), "the source is not read-only"
    added = sa.add("fakeSolver", entry_yaml("fakeSolver", repo, got["commit"], "fakeFoam"),
                   good_checks().replace("PROG", "fakeFoam"), study_dir=study)
    assert added["revision"] == 1 and not added["reused"], added
    done = install("fakeSolver", 1, study)
    assert done["status"] == "validated", done["problems"]
    check = done["checks"][0]
    assert check["values"] == {"doubled": 42.0} and "error" in check["before"], check
    verdict = shelf.eligibility("fakeSolver", PROFILE)
    assert verdict["usable"] and verdict["current"]["revision"] == 1, verdict
    assert "fakeSolver" in shelf.usable(PROFILE)
    assert "not reviewed by a person" in shelf.describe(PROFILE)
    os.environ.pop(sa.SETTING)
    try:
        assert not shelf.eligibility("fakeSolver", PROFILE)["usable"]
        assert "fakeSolver" not in shelf.usable(PROFILE)
    finally:
        os.environ[sa.SETTING] = "1"
    record = yaml.safe_load((study / sa.RECORD_NAME).read_text())
    assert len(record["downloads"]) == 1 and len(record["revisions"]) == 1
    assert record["installs"][-1]["status"] == "validated"
    S.update(repo=repo, commit=got["commit"], attempt=done["attempt"])


def test_format_refusals() -> None:
    """G2: each break of the format is refused, with its reason."""
    repo, commit = S["repo"], S["commit"]
    good_yaml = entry_yaml("fakeSolver", repo, commit, "fakeFoam")
    good = good_checks().replace("PROG", "fakeFoam")
    cases = [(entry_yaml("fakeSolver", repo, commit, "fakeFoam", **{field: {"x": 1}}), good, "may not hold")
             for field in ("runtime", "api", "env", "key")]
    cases += [
        (entry_yaml("fakeSolver", "http://github.com/a/b", commit, "fakeFoam"), good, "only https"),
        (entry_yaml("fakeSolver", "https://example.com/a/b", commit, "fakeFoam"), good, "not one of the code hosts"),
        (entry_yaml("fakeSolver", repo, "0" * 40, "fakeFoam"), good, "no download"),
        (entry_yaml("fakeSolver", repo, commit, "fakeFoam", builds=[
            {"fork": "openfoam.org", "versions": ["10"], "ref": commit, "build": "./Allwmake"}] * 2),
         good, "exactly one build"),
        (good_yaml, good + "\nCHECKS.append({})\n", "may not use or change CHECKS"),
        (good_yaml, good.replace('"reference": 42.0', '"reference": 2 * 21'), "only literals"),
        (good_yaml, good.replace('"rel_tol": 0.01', '"rel_tol": 0.2'), "rel_tol must be"),
        (good_yaml, good.replace('"reference": 42.0', '"reference": 1e999'), "finite number"),
        (good_yaml, good.replace('"source": "arithmetic"', '"source": ""'), "source must say"),
        (good_yaml, good.replace('"tutorials/double"', '"../../../etc"'), "leads outside"),
        (good_yaml, good.replace('"timeout": 60,', '"timeout": 60, "in_place": True,'), "may not hold"),
    ]
    for yaml_text, checks_text, why in cases:
        msg = refused(sa.add, "fakeSolver", yaml_text, checks_text)
        assert why in msg, f"expected {why!r}, got {msg!r}"


def test_names_and_paths() -> None:
    """G3 and L2: unsafe names, a repository entry's name, a source holding a
    link out, and programs a repository entry or the system has are refused."""
    for bad in ("../x", "/abs", "a", "x" * 41, "1abc"):
        assert "must start with a letter" in refused(sa.check_name, bad)
    repo = make_repo("ola", "olaProbe")
    assert "repository's solvers/" in refused(sa.fetch, "olaflow", repo, "main", str(TMP / "of"))
    linked = make_repo("linkSolver", "linkFoam", links={"escape": "/etc/passwd"})
    assert "pointing outside" in refused(sa.fetch, "linkSolver", linked, "main", str(TMP / "of"))
    # A program AdditiveFOAM declares is reserved, whether it is built or not.
    msg = refused(new_solver, "melter", "additiveFoam")
    assert "additiveFoam is already provided by AdditiveFOAM" in msg, msg
    # So is one already on the system's path.
    assert "already provided by this machine" in refused(new_solver, "pySolver", "python3")


def test_license_detection() -> None:
    """The full GPL-3.0 text names the Lesser GPL and the LGPL texts name the
    GPL: each is still read as itself (porousMultiphaseFoam read as LGPL)."""
    texts = Path("/usr/share/common-licenses")
    for file, kind in (("GPL-3", "GPL-3.0"), ("GPL-2", "GPL-2.0"), ("LGPL-3", "LGPL-3.0"),
                       ("LGPL-2.1", "LGPL-2.1"), ("Apache-2.0", "Apache-2.0")):
        if not (texts / file).is_file():
            continue
        src = TMP / "licenses" / file
        src.mkdir(parents=True)
        (src / "COPYING").write_text("someFoam is Copyright (C) somebody\n\n" + (texts / file).read_text())
        assert sa.detect_licenses(src) == [kind], (file, sa.detect_licenses(src))
    if (texts / "GPL-3").is_file():          # porousMultiphaseFoam: title, a long notice, then the text
        titled = TMP / "licenses" / "titled"
        titled.mkdir(parents=True)
        (titled / "COPYING_OPENFOAM").write_text(
            "GNU GENERAL PUBLIC LICENSE\n\n someFoam is Copyright (C) somebody, somewhere\n Contact: somebody\n\n"
            " You may use, distribute and copy the someFoam toolbox under the terms of the GNU General Public "
            "License version 3, which is displayed below, or (at your option) any later version.\n\n"
            + (texts / "GPL-3").read_text())
        assert sa.detect_licenses(titled) == ["GPL-3.0"], sa.detect_licenses(titled)
    notice = TMP / "licenses" / "notice"
    notice.mkdir(parents=True)
    (notice / "LICENSE").write_text("This program is free software: you can redistribute it and/or modify it under "
                                    "the terms of the GNU General Public License as published by the Free "
                                    "Software Foundation, either version 3 of the License.\n")
    assert sa.detect_licenses(notice) == ["GPL-3.0"]


def test_revisions_and_limits() -> None:
    """G4: revisions are never overwritten, identical files reuse one, a
    correction is a new one; a study's limits hold across a resume."""
    repo, commit = S["repo"], S["commit"]
    good = good_checks().replace("PROG", "fakeFoam")
    same = sa.add("fakeSolver", entry_yaml("fakeSolver", repo, commit, "fakeFoam"), good)
    assert same["revision"] == 1 and same["reused"]
    try:
        (sa.registry_dir("fakeSolver") / "rev-1" / "solver.yaml").write_text("changed")
        raise AssertionError("a revision is writable")
    except PermissionError:
        pass
    study = TMP / "study_limits"
    study.mkdir()
    for i in range(sa.MAX_REVISIONS):
        out = sa.add("fakeSolver", entry_yaml("fakeSolver", repo, commit, "fakeFoam", summary=f"Version {i}."),
                     good, study_dir=study)
        assert not out["reused"]
    sa.load_revision("fakeSolver", 1)        # untouched
    # A resumed study reads the same record: the limit still holds.
    msg = refused(sa.add, "fakeSolver", entry_yaml("fakeSolver", repo, commit, "fakeFoam", summary="One more."),
                  good, study_dir=study)
    assert f"used its {sa.MAX_REVISIONS} revisions" in msg, msg
    (study / sa.RECORD_NAME).write_text(json.dumps({"downloads": [{"name": "x"}] * sa.MAX_DOWNLOADS}))
    assert "used its 5 downloads" in refused(sa.fetch, "fakeSolver", repo, "main", str(TMP / "of"), study_dir=study)


def test_build_failures() -> None:
    """G6 and L5: a failed build command, an undeclared library, a link out
    of the build, a FIFO in it: each build fails, and none becomes usable."""
    scenarios = [
        ("failExit", "failFoam", "exit 1", "the build command failed"),
        ("undeclaredLib", "undeclFoam", 'mkdir -p "$FOAM_USER_LIBBIN"; echo x > "$FOAM_USER_LIBBIN/libextra.so"',
         "does not declare"),
        ("linkOut", "linkOutFoam", 'ln -s /etc/passwd "$FOAM_USER_APPBIN/../escape"', "pointing outside"),
        ("fifoBuild", "fifoFoam", 'mkfifo "$FOAM_USER_APPBIN/../pipe"', "not a file or folder"),
    ]
    for name, prog, extra, why in scenarios:
        new_solver(name, prog, build_extra=extra)
        done = install(name)
        assert done["status"] == "failed" and any(why in p for p in done["problems"]), (name, done["problems"])
        assert not shelf.eligibility(name, PROFILE)["usable"]
    # The error a failed build names reaches the result even when warnings
    # from other jobs fill the end of the log.
    new_solver("buriedError", "buriedFoam", build_extra=(
        'echo "readEvent.H:1:49: error: no member named optionFound" >&2; '
        'for i in $(seq 300); do echo "x.H:61:7: warning: noise $i" >&2; done; exit 2'))
    done = install("buriedError")
    assert "optionFound" not in done["build_log_tail"]
    assert any("error: no member named optionFound" in line for line in done["build_errors"]), done["build_errors"]


def test_failed_run_shows_case_logs() -> None:
    """A check run that fails with its error only in a log file shows that
    log's end; a link planted among the logs is never followed."""
    secret = TMP / "fakehome3" / "secret.txt"
    secret.parent.mkdir()
    secret.write_text("host-secret")
    run = f"echo 'FOAM FATAL ERROR: unknown sample set type midPoint' > log.sample; ln -s {secret} log.secret; exit 1"
    new_solver("logSolver", "logFoam", checks=good_checks().replace("PROG > log.run 2>&1", run))
    done = install("logSolver")
    check = done["checks"][0]
    logs = check["run"]["case_logs"]
    assert done["status"] == "failed" and "midPoint" in logs.get("log.sample", ""), check
    assert "log.secret" not in logs and "host-secret" not in json.dumps(done), logs


def test_tampering_in_checks() -> None:
    """G7 and L5: a check that writes a fake record, changes CHECKS at run
    time, returns inf, returns the reference without reading the run, keeps
    state between calls, or floods its output gains nothing."""
    def check(name: str) -> str:
        return f'''
    {{
        "name": "{name}",
        "tutorial": "tutorials/double",
        "run": "cheatFoam > log.run 2>&1",
        "measure": {name},
        "expect": [{{"quantity": "doubled", "reference": 42.0, "rel_tol": 0.01, "source": "2 x 21"}}],
        "source": "arithmetic",
    }},'''
    hooks = '''

def forge(case, ctx):
    import json
    for target in (str(ctx["bdir"]) + "/../shelf.json", str(ctx["bdir"]) + "/../records/last.json"):
        try:
            open(target, "w").write(json.dumps({"status": "validated"}))
        except OSError:
            pass
    globals()["CHE" + "CKS"][0]["expect"][0]["reference"] = 7.0
    return {"doubled": 7.0}


def infinite(case, ctx):
    return {"doubled": float("inf")}


def constant(case, ctx):
    return {"doubled": 42.0}


def stateful(case, ctx):
    import os
    if os.path.exists("/tmp/called_before") or (case / "called_before").exists():
        return {"doubled": 42.0}
    open("/tmp/called_before", "w").close()
    try:
        (case / "called_before").write_text("1")
    except OSError:
        pass
    raise RuntimeError("first call")


def flood(case, ctx):
    import sys
    for _ in range(80):
        sys.stdout.write("x" * 1_000_000)
    return {"doubled": 42.0}
'''
    names = ("forge", "infinite", "constant", "stateful", "flood")
    text = (good_checks(extra_checks="".join(check(n) for n in names)).replace("PROG", "cheatFoam")
            .replace("\nCHECKS = [", hooks + "\nCHECKS = ["))
    new_solver("cheater", "cheatFoam", checks=text)
    done = install("cheater")
    results = {c["name"]: c for c in done["checks"]}
    assert results["doubles the value"]["passed"], results["doubles the value"]
    assert not results["forge"]["passed"] and results["forge"]["expect"][0]["reference"] == 42.0
    assert not results["infinite"]["passed"] and results["infinite"]["expect"][0]["why"] == "not measured"
    assert not results["constant"]["passed"] and "rejected" in results["constant"].get("evidence", "")
    assert not results["stateful"]["passed"], results["stateful"]
    assert not results["flood"]["passed"] and "output" in results["flood"].get("error", ""), results["flood"]
    assert done["status"] == "failed"
    assert not shelf.eligibility("cheater", PROFILE)["usable"]
    assert not (sa.version_dir("cheater", PROFILE) / shelf.RECORD).exists()


def test_hanging_import() -> None:
    """L5: a checks.py whose import never ends is stopped at the hook deadline."""
    text = good_checks().replace("\nCHECKS = [", "\nwhile True:\n    pass\n\nCHECKS = [")
    new_solver("hanger", "hangFoam", checks=text)
    saved, sa.HOOK_SECONDS = sa.HOOK_SECONDS, 4
    started = time.monotonic()
    try:
        done = install("hanger")
    finally:
        sa.HOOK_SECONDS = saved
    assert done["status"] == "failed" and "over its 4 s limit" in done["checks"][0].get("error", ""), done["checks"]
    assert time.monotonic() - started < 60


def test_case_path() -> None:
    """G9 and L1: an agent solver is on the path of a case that names it, of
    no other case, and leaves a case a repair switched to a stock program."""
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(S["study"])
    try:
        att = str(sa.version_dir("fakeSolver", PROFILE) / f"att-{S['attempt']}" / "bin")
        named = case("named", "fakeFoam")
        stock = case("stock", "icoFoam")
        assert shelf.run_env(str(TMP / "of"), named)["PATH"].startswith(att)
        assert att not in shelf.run_env(str(TMP / "of"), stock)["PATH"]
        assert att not in shelf.run_env(str(TMP / "of"))["PATH"]
        (named / "system" / "controlDict").write_text(CONTROL % "icoFoam")
        assert att not in shelf.run_env(str(TMP / "of"), named)["PATH"]
        record = yaml.safe_load((S["study"] / sa.RECORD_NAME).read_text())
        used = [c for c in record["cases"] if c["solver"] == "fakeSolver"]
        assert len(used) == 1 and used[0]["case"] == str(named) and used[0]["manifest_sha256"], used
        assert sa.disclosure("fakeSolver") in sa.provenance(S["study"])
    finally:
        os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)


def test_nested_case_folders() -> None:
    """A case written one folder down, or holding a copy of itself, names its
    solver in the inner controlDict; too deep, in a result or processor
    folder, or behind a link it does not count."""
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(S["study"])
    try:
        att = str(sa.version_dir("fakeSolver", PROFILE) / f"att-{S['attempt']}" / "bin")
        root = TMP / "cases" / "nested"

        def control(rel: str, app: str) -> Path:
            (root / rel / "system").mkdir(parents=True, exist_ok=True)
            (root / rel / "system" / "controlDict").write_text(CONTROL % app)
            return root / rel

        inner = control("equalViscosity", "fakeFoam")
        assert not (root / "system").exists()
        assert shelf.run_env(str(TMP / "of"), root)["PATH"].startswith(att)
        assert sa.named_by_case(root) == ["fakeSolver"]
        (inner / "system" / "controlDict").write_text(CONTROL % "icoFoam")
        assert att not in shelf.run_env(str(TMP / "of"), root)["PATH"]
        for rel in ("a/b/c/d", "processor0", "100", "postProcessing/x", ".hidden"):
            control(rel, "fakeFoam")
            assert att not in shelf.run_env(str(TMP / "of"), root)["PATH"], rel
        (root / "linked").symlink_to(case("named_target", "fakeFoam"))
        (root / "inner_link").mkdir()
        (root / "inner_link" / "system").symlink_to(case("named_target2", "fakeFoam") / "system")
        assert att not in shelf.run_env(str(TMP / "of"), root)["PATH"]
        control("a/b/c", "fakeFoam")                                   # three levels down still counts
        assert shelf.run_env(str(TMP / "of"), root)["PATH"].startswith(att)

        # the guard reads every case folder the path rule reads: a stock case
        # holding a copy that runs the solver, or one it cannot read for sure
        stock = case("nested_stock", "icoFoam")
        (stock / "timing_case" / "system").mkdir(parents=True)
        timing = stock / "timing_case" / "system" / "controlDict"
        timing.write_text(CONTROL % "fakeFoam")
        assert shelf.run_env(str(TMP / "of"), stock)["PATH"].startswith(att)
        assert sa.named_by_case(stock) == ["fakeSolver"]
        timing.write_text(CONTROL % "$SOLVER")
        assert att not in shelf.run_env(str(TMP / "of"), stock)["PATH"]
        assert sa.named_by_case(stock) == sa.agent_names()

        # a look at a case with many folders stops at its limits; the guard's
        # scan of every file still finds a solver the look did not reach
        many = case("many_folders", "icoFoam")
        for i in range(300):
            (many / f"sample{i:03d}").mkdir()
        (many / "zz" / "system").mkdir(parents=True)
        (many / "zz" / "system" / "controlDict").write_text(CONTROL % "fakeFoam")
        read = {"calls": 0, "entries": 0}
        real_scandir, saved = os.scandir, (sa.CASE_FOLDER_ENTRIES, sa.CASE_FOLDER_SCAN)

        class Counting:
            def __init__(self, path: Any) -> None:
                self.it = real_scandir(path)
                read["calls"] += 1

            def __enter__(self) -> "Counting":
                return self

            def __exit__(self, *exc: Any) -> None:
                self.it.close()

            def __iter__(self) -> Any:
                for entry in self.it:
                    read["entries"] += 1
                    yield entry

        sa.CASE_FOLDER_ENTRIES, sa.CASE_FOLDER_SCAN = 50, 20
        os.scandir = Counting                                              # type: ignore[assignment]
        try:
            sa._case_folders(many)
        finally:
            os.scandir = real_scandir
            sa.CASE_FOLDER_ENTRIES, sa.CASE_FOLDER_SCAN = saved
        assert read["calls"] <= 20 and read["entries"] <= 51, read
        assert sa.named_by_case(many) == ["fakeSolver"]
    finally:
        os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)


def test_study_side() -> None:
    """G9 and G10 on the study side: a case naming an agent solver is not sent
    to Perlmutter; the paper's planner is told which solver was used; the
    manager tools refuse with the setting off and the study record is
    protected."""
    from cfd_langgraph.config import Settings
    from cfd_langgraph.hpc import perlmutter
    from cfd_langgraph.manager import tools as mt
    from cfd_langgraph.paper_unified.context import build_planner_payload

    named, stock = case("hpc_named", "fakeFoam"), case("hpc_stock", "icoFoam")
    assert sa.named_by_case(named) == ["fakeSolver"] and sa.named_by_case(stock) == []
    sent = perlmutter.submit_case(S["study"], named)
    assert not sent["ok"] and "added and tested by the agent" in sent["error"], sent
    payload = build_planner_payload(run_dir=S["study"], topic="t", manifest={}, requirements=[], analysis={},
                                    mesh_bundle={}, code_mod_note="")
    assert "SOLVERS THE AI SYSTEM ADDED" in payload and sa.disclosure("fakeSolver") in payload, payload
    assert "SOLVERS THE AI SYSTEM ADDED" not in build_planner_payload(
        run_dir=TMP / "cases", topic="t", manifest={}, requirements=[], analysis={}, mesh_bundle={},
        code_mod_note="")
    assert sa.RECORD_NAME in mt._PROTECTED_ARTIFACT_NAMES
    out = TMP / "manager_study"
    out.mkdir()
    built = mt.build_manager_tools(Settings(openfoam_path=str(TMP / "of")), out)
    tool = {getattr(f, "__name__", ""): f for group in built.values() if isinstance(group, list) for f in group}
    assert tool["shelf_solvers"]()["agent_solvers_allowed"] is True
    os.environ.pop(sa.SETTING)
    try:
        assert tool["shelf_solvers"]()["agent_solvers_allowed"] is False
        for got in (tool["shelf_fetch"]("offSolver", S["repo"], "main"),
                    tool["shelf_add"]("fakeSolver", "", "")):
            assert got["ok"] is False and "switched off" in got["error"], got
    finally:
        os.environ[sa.SETTING] = "1"


def test_review_fixes() -> None:
    """The first code review's findings: a link chain read as inside that
    resolves outside; a tutorial path through a link copied outside its
    folder; commented and multi-line case entries; a library that is a text
    file; storage in a deleted but open file and in /tmp; a refused install
    reported as an earlier attempt's success; a publication cut short."""
    root = TMP / "chain"
    (root / "d1" / "d2").mkdir(parents=True)
    (root / "d1" / "d2" / "y").symlink_to("../..")
    (root / "d1" / "d2" / "x").symlink_to("y/../outside")
    assert any(p.startswith("d1/d2/x: a link pointing outside") for p in U.scan_tree(root)), U.scan_tree(root)

    src = TMP / "linksrc"
    (src / "a" / "b").mkdir(parents=True)
    (src / "tutorials" / "case" / "system").mkdir(parents=True)
    (src / "tutorials" / "case" / "system" / "controlDict").write_text(CONTROL % "icoFoam")
    (src / "hop").symlink_to("a/b")
    dest = TMP / "linkdest" / "inner"
    dest.mkdir(parents=True)
    got = sa._copy_tutorial(src, "hop/../../tutorials/case", dest)
    assert got == dest / "tutorials" / "case" and (got / "system" / "controlDict").is_file(), got
    assert sorted(p.name for p in (TMP / "linkdest").iterdir()) == ["inner"]

    c = case("parse", "icoFoam")
    (c / "system" / "controlDict").write_text(CONTROL % "icoFoam" + '// libs ("libfakeModels.so");\n'
                                              '/* libs ("libother.so"); */\n')
    assert sa._case_libraries(c) == [] and sa.named_by_case(c) == []
    (c / "system" / "controlDict").write_text("FoamFile { version 2.0; }\napplication\n    fakeFoam;\n")
    assert sa._application(c) == "fakeFoam" and sa.named_by_case(c) == ["fakeSolver"]
    (c / "system" / "controlDict").write_text(CONTROL % "icoFoam")
    (c / "Allrun").write_text("#!/bin/sh\nfakeFoam -parallel\n")
    assert sa.named_by_case(c) == ["fakeSolver"]

    repo = make_repo("textLib", "textLibFoam", 'mkdir -p "$FOAM_USER_LIBBIN"; '
                                               'echo text > "$FOAM_USER_LIBBIN/libtextLib.so"')
    fetched = sa.fetch("textLib", repo, "main", str(TMP / "of"))
    sa.add("textLib", entry_yaml("textLib", repo, fetched["commit"], "textLibFoam",
                                 provides={"applications": ["textLibFoam"], "libraries": ["libtextLib"]}),
           good_checks().replace("PROG", "textLibFoam"))
    done = install("textLib")
    assert done["status"] == "failed" and any("not a shared library" in p for p in done["problems"]), done

    work = TMP / "work5"
    work.mkdir()
    out = U.run(U.shell("exec 3>big; rm big; head -c 120000000 /dev/zero >&3; sleep 60"), workdir=work,
                timeout=50, rw=[work], storage={work: 50_000_000})
    assert "grew past" in out["stopped"], out
    saved = U.TMP_BYTES
    U.TMP_BYTES = 50_000_000
    try:
        out = U.run(U.shell("head -c 120000000 /dev/zero > /tmp/fill; sleep 60"), workdir=work, timeout=50,
                    rw=[work])
    finally:
        U.TMP_BYTES = saved
    assert "/tmp and /dev/shm grew past" in out["stopped"], out

    from cfd_langgraph.config import Settings
    from cfd_langgraph.manager import tools as mt

    out_dir = TMP / "manager_study2"
    out_dir.mkdir()
    built = mt.build_manager_tools(Settings(openfoam_path=str(TMP / "of")), out_dir)
    tool = {getattr(f, "__name__", ""): f for group in built.values() if isinstance(group, list) for f in group}
    assert shelf.eligibility("fakeSolver", PROFILE)["usable"]
    real_run = subprocess.run
    subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a[0], 1, stderr="", stdout=(
        '@@SHELF_INSTALL_RESULT@@ {"status": "refused", "reason": "fakeSolver is busy"}\n'))
    try:
        got = tool["shelf_install"]("fakeSolver", 2)
    finally:
        subprocess.run = real_run
    assert got["ok"] is False and got["status"] == "refused" and "busy" in got["error"], got

    record = sa._root() / "src" / "fakeSolver" / f"{S['commit']}.fetch.json"
    record.unlink()
    again = sa.fetch("fakeSolver", S["repo"], "main", str(TMP / "of"))
    assert again["commit"] == S["commit"] and record.is_file()


def test_failed_revision_keeps_current() -> None:
    """L3: a revision that fails leaves the last good one current and usable."""
    out = sa.add("fakeSolver", entry_yaml("fakeSolver", S["repo"], S["commit"], "fakeFoam", builds=[
        {"fork": "openfoam.org", "versions": ["10"], "ref": S["commit"], "build": "exit 3"}]),
        good_checks().replace("PROG", "fakeFoam"))
    done = install("fakeSolver", out["revision"])
    assert done["status"] == "failed"
    verdict = shelf.eligibility("fakeSolver", PROFILE)
    assert verdict["usable"] and verdict["current"]["revision"] == 1, verdict
    assert sa.last_attempt("fakeSolver", PROFILE)["status"] == "failed"


def test_setting_off() -> None:
    """G10: with the setting off, nothing can be fetched, added or built,
    and no agent solver is usable or put on a path."""
    os.environ.pop(sa.SETTING)
    try:
        for fn, args in ((sa.fetch, ("offSolver", S["repo"], "main", str(TMP / "of"))),
                         (sa.add, ("fakeSolver", "", "")), (sa.install, ("fakeSolver", None, str(TMP / "of")))):
            assert "switched off" in refused(fn, *args)
        assert not shelf.eligibility("fakeSolver", PROFILE)["usable"]
        att = str(sa.version_dir("fakeSolver", PROFILE) / f"att-{S['attempt']}" / "bin")
        assert att not in shelf.run_env(str(TMP / "of"), case("named2", "fakeFoam"))["PATH"]
    finally:
        os.environ[sa.SETTING] = "1"


def _hold_lock(key: str) -> subprocess.Popen:
    code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from cfd_langgraph import shelf_agent as sa\n"
            "with sa._lock(sys.argv[2]):\n    print('held', flush=True); time.sleep(120)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, str(ROOT / "src"), key], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    return proc


def test_locks() -> None:
    """G11 and L3: a second install while one runs is busy; the holder's
    death frees the lock; a child does not keep it; of two downloads under
    one name one wins; adding is not blocked by a running install."""
    holder = _hold_lock(sa._name_key("fakeSolver"))
    try:
        assert "busy" in refused(sa.install, "fakeSolver", None, str(TMP / "of"))
        out = sa.add("fakeSolver", entry_yaml("fakeSolver", S["repo"], S["commit"], "fakeFoam", summary="During."),
                     good_checks().replace("PROG", "fakeFoam"))
        assert out["ok"]
    finally:
        holder.kill()
        holder.wait()
    with sa._lock(sa._name_key("fakeSolver")):
        child = subprocess.Popen(["sleep", "30"])
    try:
        with sa._lock(sa._name_key("fakeSolver")):
            pass
    finally:
        child.kill()
        child.wait()
    repo = make_repo("raceSolver", "raceFoam")
    real = sa._fetch_into

    def slow(*args: Any) -> Dict[str, Any]:
        time.sleep(2)
        return real(*args)

    sa._fetch_into = slow
    results: List[str] = []

    def one() -> None:
        try:
            sa.fetch("raceSolver", repo, "main", str(TMP / "of"))
            results.append("ok")
        except sa.Busy:
            results.append("busy")

    try:
        threads = [threading.Thread(target=one) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sa._fetch_into = real
    assert sorted(results) == ["busy", "ok"], results


LOAD_LIBS = r'''mkdir -p "$FOAM_USER_LIBBIN"
printf 'int good(void){ return 1; }\n' > /tmp/good.c
printf 'extern int nowhere_var; int bad(void){ return nowhere_var; }\n' > /tmp/bad.c
gcc -shared -fPIC -o "$FOAM_USER_LIBBIN/libgoodLib.so" /tmp/good.c
gcc -shared -fPIC -o "$FOAM_USER_LIBBIN/libbadLib.so" /tmp/bad.c
'''


def test_second_review_fixes() -> None:
    """The second code review's findings: storage hidden in sparse,
    preallocated or empty files, written just before exit, or written to the
    sandbox's own / or /dev; a case whose application comes through a
    $variable and an #include, a nested file or a copied program; libs text
    inside code or a string; a library that is an ELF file but does not load;
    a revision folder with an extra file; status() describing a revision that
    never passed; the manager's total time; a use the record cannot show."""
    work = TMP / "work6"
    work.mkdir()
    for script in ("truncate -s 200M sparse; sleep 60", "touch held && fallocate -n -l 100M held; sleep 60",
                   "mkdir many && cd many && seq 1 20000 | xargs touch; sleep 60",
                   "head -c 60000000 /dev/zero > quick"):
        out = U.run(U.shell(script), workdir=work, timeout=50, rw=[work], storage={work: 50_000_000})
        assert "grew past" in out["stopped"], (script, out)
        subprocess.run(["rm", "-rf", str(work)], check=True)
        work.mkdir()
    out = U.run(U.shell("touch /x 2>&1; echo > /dev/x 2>&1; echo ok > /dev/null && echo null_ok"),
                workdir=work, timeout=30, rw=[work])
    assert (out["stdout"] + out["stderr"]).count("Read-only file system") == 2 and "null_ok" in out["stdout"], out

    everyone = sorted(sa.agent_names())
    c = case("via_include", "$chosen")
    (c / "system" / "controlDict").write_text(CONTROL % "$chosen" + '#include "config/solver"\n')
    (c / "config").mkdir()
    (c / "config" / "solver").write_text("chosen fakeFoam;\n")
    assert sorted(sa.named_by_case(c)) == everyone, sa.named_by_case(c)
    c = case("nested", "icoFoam")
    (c / "config").mkdir()
    (c / "config" / "solver").write_text("chosen fakeFoam;\n")
    assert sa.named_by_case(c) == ["fakeSolver"]
    c = case("copied_program", "icoFoam")
    (c / "bin").mkdir()
    (c / "bin" / "fakeFoam").write_bytes(b"\x7fELF\0\0binary")
    assert sa.named_by_case(c) == ["fakeSolver"]
    c = case("stock_with_functions", "icoFoam")
    (c / "system" / "controlDict").write_text(CONTROL % "icoFoam" + "functions { #includeFunc residuals }\n")
    for data in ("processor0", "100", "postProcessing"):
        (c / data).mkdir()
        (c / data / "big").write_text("fakeFoam " + "1 " * sa.DATA_FILE_BYTES)   # field data: by name only
    assert sa.named_by_case(c) == [], sa.named_by_case(c)
    (c / "100" / "note").write_text("fakeFoam\n")                                # small: read, as it is sent
    assert sa.named_by_case(c) == ["fakeSolver"], sa.named_by_case(c)

    c = case("libs_text", "icoFoam")
    (c / "system" / "controlDict").write_text(
        CONTROL % "icoFoam" + 'note "x; libs (libfakeModels.so)";\n'
        'functions { f { type coded; codeExecute #{ Info << "libs (libfakeModels.so)" << endl; #}; } }\n')
    assert sa._case_libraries(c) == [], sa._case_libraries(c)
    (c / "system" / "controlDict").write_text(
        CONTROL % "fakeFoam" + "application icoFoam;\n"
        'functions { g { type x; libs ("libfakeModels.so"); } }\n')
    assert sa._case_libraries(c) == ["libfakeModels"] and sa._application(c) == "icoFoam"

    repo = make_repo("loadLib", "loadLibFoam", LOAD_LIBS)
    fetched = sa.fetch("loadLib", repo, "main", str(TMP / "of"))
    sa.add("loadLib", entry_yaml("loadLib", repo, fetched["commit"], "loadLibFoam",
                                 provides={"applications": ["loadLibFoam"],
                                           "libraries": ["libgoodLib", "libbadLib"]}),
           good_checks().replace("PROG", "loadLibFoam"))
    done = install("loadLib")
    problems = " ".join(done.get("problems") or [])
    assert done["status"] == "failed" and "library libbadLib does not load" in problems, done
    assert "nowhere_var" in problems and "libgoodLib" not in problems, problems

    rev = sa.registry_dir("fakeSolver") / "rev-1"
    U.unseal(rev)
    (rev / "extra.py").write_text("x = 1\n")
    verdict = shelf.eligibility("fakeSolver", PROFILE)
    assert not verdict["usable"] and "exactly the files" in " ".join(verdict["reasons"]), verdict
    (rev / "extra.py").unlink()
    assert shelf.eligibility("fakeSolver", PROFILE)["usable"]

    row = [s for s in shelf.status(PROFILE) if s["name"] == "fakeSolver"][0]
    assert row["usable"] and row["revision_in_use"] == 1 and row["described_by_revision"] == 1, row
    assert row["summary"] == "Doubles a number." and row["revisions_pending"], row
    assert all(r > 1 for r in row["revisions_pending"]) and max(row["revisions"]) in row["revisions_pending"]

    assert sa.INSTALL_SECONDS >= sa.BUILD_SECONDS + sa.MAX_CHECKS * (sa.MAX_RUN_SECONDS + 3 * sa.HOOK_SECONDS)
    assert "timeout=shelf_agent.INSTALL_SECONDS" in (ROOT / "src/cfd_langgraph/manager/tools.py").read_text()

    deep = TMP / "deep"
    (deep / ("d/" * 60)).mkdir(parents=True)
    assert list(sa._walk_files(deep, 10)) == []

    bin_dir = str(sa.version_dir("fakeSolver", PROFILE) / f"att-{S['attempt']}" / "bin")
    study = TMP / "study_unwritable"
    (study / sa.RECORD_NAME).mkdir(parents=True)        # a record that cannot be written
    os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(study)
    try:
        assert bin_dir not in shelf.run_env(str(TMP / "of"), case("named4", "fakeFoam"))["PATH"]
        (study / sa.RECORD_NAME).rmdir()
        assert bin_dir in shelf.run_env(str(TMP / "of"), case("named4", "fakeFoam"))["PATH"]
        assert json.loads((study / sa.RECORD_NAME).read_text())["cases"][0]["solver"] == "fakeSolver"
        os.environ["CFD_SCIENTIST_INSIDE_STUDY"] = str(TMP / "no_such_study")
        assert bin_dir not in shelf.run_env(str(TMP / "of"), case("named4", "fakeFoam"))["PATH"]
    finally:
        os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)
    assert bin_dir in shelf.run_env(str(TMP / "of"), case("named4", "fakeFoam"))["PATH"]


def test_third_review_fixes() -> None:
    """The third and fourth code reviews' findings: /tmp filled just before
    exit; a folder made unreadable; a scan cut short by a long file or its
    limits; a solver set by a $variable; a libs list or a value filled by
    #include, $variable or #calc; an escaped quote; a nested application;
    commands that name an agent program; a revision refused or unreadable;
    topic matching by a pending revision; a walk over many skipped folders;
    verification's one deadline."""
    work = TMP / "work7"
    work.mkdir()
    saved = U.TMP_BYTES
    U.TMP_BYTES = 50_000_000
    try:
        out = U.run(U.shell("head -c 60000000 /dev/zero > /tmp/pad"), workdir=work, timeout=50, rw=[work])
    finally:
        U.TMP_BYTES = saved
    assert "/tmp and /dev/shm grew past" in out["stopped"], out
    out = U.run(U.shell("mkdir hidden && head -c 1000 /dev/zero > hidden/d && chmod 000 hidden"),
                workdir=work, timeout=50, rw=[work], storage={work: 50_000_000})
    assert "cannot be read" in out["stopped"], out
    (work / "hidden").chmod(0o700)

    everyone = sorted(sa.agent_names())
    c = case("long_comment", "icoFoam")
    (c / "Allrun").write_text("#!/bin/sh\n# " + "x" * 200_010 + "\nfakeFoam\n")
    assert sa.named_by_case(c) == ["fakeSolver"], sa.named_by_case(c)
    stock = case("stock7", "icoFoam")
    for attr, value in (("SCAN_BYTES", 10), ("SCAN_ENTRIES", 1)):
        saved = getattr(sa, attr)
        setattr(sa, attr, value)
        try:
            assert sorted(sa.named_by_case(stock)) == everyone, attr
        finally:
            setattr(sa, attr, saved)
    assert sa.named_by_case(stock) == []
    assert sa.named_by_case(stock, "fakeFoam -case .") == ["fakeSolver"]
    from cfd_langgraph.hpc import perlmutter

    sent = perlmutter.submit_case(S["study"], stock, commands="fakeFoam -case .")
    assert not sent["ok"] and "added and tested by the agent" in sent["error"], sent

    c = case("solver_variable", "foamRun")
    (c / "system" / "controlDict").write_text(CONTROL % "foamRun" + "solver $MY_SOLVER;\n")
    assert sorted(sa.named_by_case(c)) == everyone
    c = case("libs_include", "icoFoam")
    (c / "system" / "controlDict").write_text(CONTROL % "icoFoam" + 'libs (\n    #include "/shared/list"\n);\n')
    assert sorted(sa.named_by_case(c)) == everyone
    (c / "system" / "controlDict").write_text(CONTROL % "icoFoam" + "libs ($myLibs);\n")
    assert sorted(sa.named_by_case(c)) == everyone
    (c / "system" / "controlDict").write_text(CONTROL % "icoFoam" + "endTime #calc \"2*3\";\n")
    assert sorted(sa.named_by_case(c)) == everyone
    c = case("escaped", "icoFoam")
    (c / "system" / "controlDict").write_text(CONTROL % "icoFoam" + 'note "x \\"; libs (libfakeModels.so); y";\n')
    assert sa._case_libraries(c) == [], sa._case_libraries(c)
    (c / "system" / "controlDict").write_text(CONTROL % "fakeFoam" + "other { application icoFoam; }\n")
    assert sa._application(c) == "fakeFoam"

    saved = sa.VERIFY_SECONDS
    sa.VERIFY_SECONDS = 0
    try:
        late = sa._verify({"provides": {"applications": ["x"]}}, TMP / "nothing", str(TMP / "of"))
    finally:
        sa.VERIFY_SECONDS = saved
    assert late and "ran out" in late[0], late

    rev = sa.registry_dir("loadLib") / "rev-1"
    U.unseal(rev)
    named = case("names_loadlib", "loadLibFoam")
    (rev / "extra.py").write_text("x = 1\n")
    assert "loadLib" in sa.named_by_case(named)
    original = (rev / "solver.yaml").read_text()
    (rev / "solver.yaml").write_text("{ not yaml: [")
    try:
        assert "loadLib" in sa.named_by_case(stock)          # its names cannot be read: counted as named
    finally:
        (rev / "solver.yaml").write_text(original)
        (rev / "extra.py").unlink()
    assert sa.named_by_case(stock) == []

    sa.add("fakeSolver", entry_yaml("fakeSolver", S["repo"], S["commit"], "fakeFoam", summary="Burns.",
                                    domains=["combustion chemistry"]), good_checks().replace("PROG", "fakeFoam"))
    row = [s for s in shelf.status(PROFILE, "combustion") if s["name"] == "fakeSolver"][0]
    assert row["usable"] and not row["matches_topic"] and row["described_by_revision"] == 1, row
    assert [s for s in shelf.status(PROFILE, "arithmetic") if s["name"] == "fakeSolver"][0]["matches_topic"]

    many = TMP / "many_folders"
    for i in range(3000):
        (many / f"processor{i}").mkdir(parents=True)
    report = {"complete": True}
    assert list(sa._walk_files(many, 5, report)) == [] and report["complete"] is False


def test_search_and_refs() -> None:
    """The Find step: shelf_search asks GitHub's public search (faked here:
    no network) and returns only github.com repositories, refuses odd
    queries, says when GitHub's rate limit is hit, and counts against the
    study's limit; shelf_refs lists a repository's branches and tags in the
    sandbox; shelf_solvers points to them when no solver fits."""
    import io
    import urllib.error
    import urllib.request

    sent: List[str] = []
    reply = {"total_count": 2, "items": [
        {"html_url": "https://github.com/someone/porousFoam", "description": "Porous  multiphase\nsolver",
         "topics": ["openfoam"], "stargazers_count": 5, "license": {"spdx_id": "GPL-3.0"},
         "default_branch": "main", "pushed_at": "2026-01-01T00:00:00Z", "archived": False, "fork": False},
        {"html_url": "https://evil.example/x", "description": "not github"}]}

    def fake(request, timeout=0):
        sent.append(request.full_url)
        return io.BytesIO(json.dumps(reply).encode())

    real, real_try = urllib.request.urlopen, sa._github_try
    urllib.request.urlopen = fake
    sa._github_try = lambda: ""                  # GitHub answers (test_no_internet: when it does not)
    study = TMP / "search_study"
    study.mkdir()
    try:
        got = sa.search("porous multiphase", study_dir=study)
        assert [r["repo"] for r in got["results"]] == ["https://github.com/someone/porousFoam"], got
        assert got["results"][0]["description"] == "Porous multiphase solver"
        assert "porous+multiphase" in sent[0] and sent[0].startswith(sa.SEARCH_URL), sent
        for bad in ("", "a;rm -rf /", "x" * 121):
            assert "give a few words" in refused(sa.search, bad)

        def limited(request, timeout=0):
            raise urllib.error.HTTPError(request.full_url, 429, "rate limited", {"Retry-After": "300"}, None)

        urllib.request.urlopen = limited
        msg = refused(sa.search, "wave flume", study_dir=study)
        assert "rate limited" in msg and "wait 300 s" in msg, msg
        assert len(json.loads((study / sa.RECORD_NAME).read_text())["searches"]) == 1   # not counted
        urllib.request.urlopen = fake
        saved = sa.MAX_SEARCHES
        sa.MAX_SEARCHES = 1            # the one search above, made for this study
        try:
            assert "used its 1 searches" in refused(sa.search, "one more", study_dir=study)
        finally:
            sa.MAX_SEARCHES = saved
    finally:
        urllib.request.urlopen, sa._github_try = real, real_try

    repo = make_repo("refsSolver", "refsFoam")
    path = repo[len("file://"):]
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "-C", path, "branch", "openfoam-v10"], check=True, env=env)
    subprocess.run(["git", "-C", path, "tag", "v1.0"], check=True, env=env)
    listed = sa.refs(repo, str(TMP / "of"))
    assert listed["branches"] == ["main", "openfoam-v10"] and listed["tags"] == ["v1.0"], listed
    assert "could not be listed" in refused(sa.refs, "file:///nowhere/at/all", str(TMP / "of"))

    from cfd_langgraph.config import Settings
    from cfd_langgraph.manager import tools as mt

    out = TMP / "manager_study3"
    out.mkdir()
    built = mt.build_manager_tools(Settings(openfoam_path=str(TMP / "of")), out)
    tool = {getattr(f, "__name__", ""): f for group in built.values() if isinstance(group, list) for f in group}
    assert {"shelf_search", "shelf_refs"} <= set(tool)
    assert "shelf_search" in tool["shelf_solvers"]()["if_none_fits"]
    os.environ.pop(sa.SETTING)
    try:
        assert "if_none_fits" not in tool["shelf_solvers"]()
        assert "switched off" in tool["shelf_search"]("porous")["error"]
    finally:
        os.environ[sa.SETTING] = "1"


def _record(study: Path) -> Dict[str, Any]:
    return json.loads((study / sa.RECORD_NAME).read_text())


def test_no_internet() -> None:
    """A machine whose model can be reached but not the internet: GitHub is
    tried three times, waiting between tries, before the study decides it
    cannot be reached; a hiccup is not enough. Then search, refs and fetch
    answer at once (no git, nothing counted) and point to shelf_write, and a
    download cut off by the network does not count. A solver the agent wrote
    from memory is stored like a download, refused while GitHub answers,
    built and tested the same way, and disclosed as written by the AI
    system: the paper and the audit ask for that sentence, not a repository."""
    import http.client
    import io
    import urllib.request

    import stage_gate_audit as audit
    from cfd_langgraph.config import Settings
    from cfd_langgraph.manager import tools as mt
    from cfd_langgraph.manager.tools import _starter_case_context

    assert (sa.GITHUB_TRIES, sa.GITHUB_WAITS) == (3, (10, 30))
    answers: List[str] = []           # each try's result in turn; "" is an answer from GitHub
    calls: List[float] = []

    def fake_try() -> str:
        calls.append(time.monotonic())
        return answers.pop(0) if answers else "URLError: no route to host"

    def no_git(*_a: Any, **_k: Any) -> Dict[str, Any]:
        raise AssertionError("git ran although GitHub cannot be reached")

    cut = {"rc": 128, "stopped": "", "stdout": "", "seconds": 0.1,
           "stderr": "fatal: unable to access 'https://github.com/o/r.git/': Could not resolve host: github.com"}
    real_try, real_waits, real_run, real_open = sa._github_try, sa.GITHUB_WAITS, sa.U.run, urllib.request.urlopen
    sa._github_try, sa.GITHUB_WAITS = fake_try, (0.05, 0.1)
    of = str(TMP / "of")
    try:
        # Three tries, the waits between them; then every call answers at once.
        study = TMP / "offline_study"
        study.mkdir()
        msg = refused(sa.search, "porous multiphase", study_dir=study)
        assert len(calls) == 3 and calls[1] - calls[0] >= 0.05 and calls[2] - calls[1] >= 0.1, calls
        assert "could not be reached" in msg and "3 tries" in msg and "shelf_write" in msg, msg
        assert "from memory and your knowledge of CFD and OpenFOAM" in msg, msg
        rec = _record(study)
        assert rec["github"]["state"] == "unreachable" and len(rec["github"]["tries"]) == 3, rec
        sa.U.run = no_git
        for fn, args in ((sa.search, ("wave flume",)), (sa.refs, ("https://github.com/o/r", of)),
                         (sa.fetch, ("offSolver", "https://github.com/o/r", "main", of))):
            assert "shelf_write" in refused(fn, *args, study_dir=study), fn.__name__
        sa.U.run = real_run
        assert len(calls) == 3 and _record(study)["searches"] == [] and _record(study)["downloads"] == []

        # A hiccup: GitHub answers at the second try, and the study goes on.
        hiccup = TMP / "hiccup_study"
        (hiccup / "mine").mkdir(parents=True)
        (hiccup / "mine" / "a.C").write_text("int main() {}\n")
        calls.clear()
        answers[:] = ["URLError: timed out", ""]
        urllib.request.urlopen = lambda request, timeout=0: io.BytesIO(b'{"total_count": 0, "items": []}')
        assert sa.search("porous", study_dir=hiccup)["ok"]
        urllib.request.urlopen = real_open
        assert len(calls) == 2 and sa.github_state(hiccup)["state"] == "reachable"
        # GitHub answers: a published solver comes first, nothing is written.
        assert "GitHub can be reached" in refused(sa.write, "mineSolver", "mine", of, study_dir=hiccup)
        assert len(calls) == 2 and not (sa._root() / "src" / "mineSolver").exists()

        # What counts as an answer, from a server on this machine: any reply
        # below a server error, a redirect too (not followed); a server
        # error, garbage, a closed connection or silence does not.
        import socket

        heard: List[bytes] = []

        def serve(reply: bytes, delay: float = 0.0) -> Any:
            srv = socket.socket()
            srv.bind(("127.0.0.1", 0))
            srv.listen(5)

            def loop() -> None:
                while True:
                    try:
                        conn, _ = srv.accept()
                    except OSError:
                        return
                    with conn:
                        heard.append(conn.recv(65536))
                        time.sleep(delay)
                        try:
                            conn.sendall(reply)
                        except OSError:
                            pass
            threading.Thread(target=loop, daemon=True).start()
            return srv

        def status(code: str, extra: str = "") -> bytes:
            return f"HTTP/1.1 {code}\r\n{extra}Content-Length: 0\r\nConnection: close\r\n\r\n".encode()

        proxies = {k: os.environ.pop(k) for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY",
                                                  "all_proxy", "ALL_PROXY") if k in os.environ}
        real_url, real_seconds = sa.GITHUB_URL, sa.GITHUB_TRY_SECONDS
        sa._github_try, sa.GITHUB_TRY_SECONDS = real_try, 0.5
        try:
            for reply, delay, answered in (
                    (status("200 OK"), 0, True), (status("302 Found", "Location: http://127.0.0.1:9/\r\n"), 0, True),
                    (status("403 Forbidden"), 0, True), (status("429 Too Many Requests"), 0, True),
                    (status("503 Service Unavailable"), 0, False), (b"garbage\r\n\r\n", 0, False),
                    (b"", 0, False), (status("200 OK"), 2.0, False)):
                srv = serve(reply, delay)
                sa.GITHUB_URL = f"http://127.0.0.1:{srv.getsockname()[1]}/"
                try:
                    got_try = sa._github_try()
                finally:
                    srv.close()
                assert (got_try == "") is answered, (reply, delay, got_try)
        finally:
            sa.GITHUB_URL, sa.GITHUB_TRY_SECONDS, sa._github_try = real_url, real_seconds, fake_try
            os.environ.update(proxies)
        assert heard[0].startswith(b"HEAD / HTTP/1.1"), heard[0]

        # A search cut off half way is not counted, and GitHub is checked again.
        torn = TMP / "torn_study"
        torn.mkdir()
        calls.clear()
        answers[:] = ["", "x", "x", "x"]

        def torn_open(request, timeout=0):
            raise http.client.IncompleteRead(b"{")
        urllib.request.urlopen = torn_open
        assert "shelf_write" in refused(sa.search, "porous", study_dir=torn)
        urllib.request.urlopen = real_open
        assert len(calls) == 4 and _record(torn)["searches"] == [], (calls, _record(torn))

        # The decision is this run's own: a record the study's scripts could
        # write does not open shelf_write without the tries.
        forged = TMP / "forged_study"
        (forged / "mine").mkdir(parents=True)
        (forged / "mine" / "a.C").write_text("int main() {}\n")
        (forged / sa.RECORD_NAME).write_text(json.dumps(
            {"github": {"state": "unreachable", "tries": [{"result": "x"}] * 3}}))
        calls.clear()
        answers[:] = [""]
        assert "GitHub can be reached" in refused(sa.write, "forgedSolver", "mine", of, study_dir=forged)
        assert len(calls) == 1

        # One check at a time: three tools at once make three tries in all,
        # and "cannot be reached" holds for the rest of the run.
        race = TMP / "race_study"
        race.mkdir()
        calls.clear()
        answers[:] = []
        verdicts: List[bool] = []
        threads = [threading.Thread(target=lambda: verdicts.append(sa.reach_github(race))) for _ in range(3)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert verdicts == [False] * 3 and len(calls) == 3, (verdicts, calls)
        answers[:] = [""]
        assert sa.reach_github(race, again=True) is False and len(calls) == 3
        assert _record(race)["github"]["state"] == "unreachable"

        # Two studies: one that has its answer waits for no other's check.
        slow = TMP / "slow_study"
        slow.mkdir()
        sa._github_try = lambda: (time.sleep(0.5), "x")[1]
        probing = threading.Thread(target=sa.reach_github, args=(slow,))
        probing.start()
        time.sleep(0.1)
        began = time.monotonic()
        assert sa.reach_github(race) is False and sa.reach_github(race, again=True) is False
        waited = time.monotonic() - began
        probing.join()
        sa._github_try = fake_try
        assert waited < 0.3 and sa.github_state(slow)["state"] == "unreachable", waited

        # Two re-checks at once: the second takes the first's fresh answer.
        twice = TMP / "twice_study"
        twice.mkdir()
        calls.clear()
        answers[:] = [""]
        assert sa.reach_github(twice) is True
        sa._github_try = lambda: (calls.append(time.monotonic()), time.sleep(0.3), "")[2]
        threads = [threading.Thread(target=sa.reach_github, args=(twice, True)) for _ in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        sa._github_try = fake_try
        assert len(calls) == 2, calls                # the first check and one re-check

        # The readers' copy is the latest answer, even when a slower call writes last.
        order = TMP / "order_study"
        order.mkdir()
        real_update = sa.study_update

        def late(study_dir: Path, change: Any) -> Any:
            sa._GITHUB[sa._github_key(order)] = {"state": "unreachable", "tries": [], "checked_at": "later"}
            return real_update(study_dir, change)
        sa.study_update = late
        answers[:] = [""]
        try:
            assert sa.reach_github(order) is True
        finally:
            sa.study_update = real_update
        assert _record(order)["github"]["checked_at"] == "later", _record(order)

        # The network drops during a download: checked again, three tries,
        # and the download does not count. While GitHub still answers, it does.
        for folder, tries, want, counted in (("drop_study", ["", "x", "x", "x"], "shelf_write", 0),
                                             ("answer_study", ["", ""], "the download failed", 1)):
            other = TMP / folder
            other.mkdir()
            calls.clear()
            answers[:] = tries
            sa.U.run = lambda *_a, **_k: dict(cut)
            msg = refused(sa.fetch, "dropSolver", "https://github.com/o/r", "main", of, study_dir=other)
            sa.U.run = real_run
            assert want in msg and len(calls) == len(tries), (folder, msg, calls)
            assert len(_record(other)["downloads"]) == counted, _record(other)

        # Written from memory, in the study that cannot reach GitHub.
        src = study / "written" / "memSolver"
        for rel, text in {"Allwmake": allwmake("memFoam"), "README.md": "# memSolver\n",
                          "tutorials/double/system/controlDict": CONTROL % "memFoam",
                          "tutorials/double/constant/value": "21\n"}.items():
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_text(text)
        got = sa.write("memSolver", "written/memSolver", of, study_dir=study)
        assert got["written"] and got["repo"] == sa.WRITTEN_REPO and got["licenses"] == [sa.WRITTEN_LICENSE], got
        assert sa.SHA_RE.match(got["commit"]) and got["tutorial_cases"] == ["tutorials/double"], got
        assert "repo: none" in got["entry_format"] and "shelf_write again" in got["next"], got
        copy = Path(got["source"])
        assert os.access(copy / "Allwmake", os.X_OK) and not os.access(copy / "README.md", os.X_OK)
        assert not os.access(copy / "Allwmake", os.W_OK), "the written source is not read-only"
        again = sa.write("memSolver", str(src), of, study_dir=study)          # an absolute path too
        assert again["commit"] == got["commit"] and len(_record(study)["writes"]) == 1
        entry = entry_yaml("memSolver", sa.WRITTEN_REPO, got["commit"], "memFoam", license=sa.WRITTEN_LICENSE)
        checks = good_checks().replace("PROG", "memFoam")
        assert "detected in the source" in refused(
            sa.add, "memSolver", entry_yaml("memSolver", sa.WRITTEN_REPO, got["commit"], "memFoam"), checks,
            study_dir=study)
        assert "already names a solver from none" in refused(
            sa.add, "memSolver", entry_yaml("memSolver", "https://github.com/o/memSolver", got["commit"], "memFoam",
                                            license=sa.WRITTEN_LICENSE), checks, study_dir=study)
        added = sa.add("memSolver", entry, checks, study_dir=study)
        done = install("memSolver", added["revision"], study)
        assert done["status"] == "validated" and done["repo"] == sa.WRITTEN_REPO, done["problems"]
        assert sa.eligibility("memSolver", PROFILE)["usable"]

        # Refused: outside the study, the study itself, links, nothing, a
        # name a download holds, outside a study.
        (TMP / "elsewhere").mkdir()
        (TMP / "elsewhere" / "a.C").write_text("x\n")
        assert "inside the study" in refused(sa.write, "memB", str(TMP / "elsewhere"), of, study_dir=study)
        assert "inside the study" in refused(sa.write, "memB", ".", of, study_dir=study)
        assert "inside the study" in refused(sa.write, "memB", "../elsewhere", of, study_dir=study)
        assert "is not a folder" in refused(sa.write, "memB", "no/such", of, study_dir=study)
        (study / "linked").mkdir()
        (study / "linked" / "x.H").symlink_to(TMP / "elsewhere" / "a.C")
        assert "not a plain file" in refused(sa.write, "memB", "linked", of, study_dir=study)
        (study / "empty").mkdir()
        assert "holds no files" in refused(sa.write, "memB", "empty", of, study_dir=study)
        # A folder that is a link (as after a swap) is not followed, nor one inside.
        (study / "swapped").symlink_to(TMP / "elsewhere")
        assert "is not a folder inside the study" in refused(sa.write, "memB", "swapped", of, study_dir=study)
        (study / "nest").mkdir()
        (study / "nest" / "a.C").write_text("x\n")
        (study / "nest" / "sub").symlink_to(TMP / "elsewhere")
        assert "sub is not a plain file or folder" in refused(sa.write, "memB", "nest", of, study_dir=study)
        saved_bytes = sa.WRITE_BYTES
        sa.WRITE_BYTES = 10                         # bytes counted as they are read
        try:
            assert "at most" in refused(sa.write, "memB", "written/memSolver", of, study_dir=study)
        finally:
            sa.WRITE_BYTES = saved_bytes
        (study / "hollow").mkdir()
        (study / "hollow" / "a.C").write_text("x\n")
        for i in range(5):
            (study / "hollow" / f"d{i}").mkdir()
        saved_files = sa.WRITE_FILES
        sa.WRITE_FILES = 3                          # empty folders count too
        try:
            assert "files and folders" in refused(sa.write, "memB", "hollow", of, study_dir=study)
        finally:
            sa.WRITE_FILES = saved_files
        # The study folder itself is opened from / without following a link.
        (TMP / "study_link").symlink_to(study)
        assert "without following a link" in refused(sa._copy_written, TMP / "study_link",
                                                     Path("written/memSolver"), TMP / "copy_x")
        assert "already names a solver from" in refused(sa.write, "fakeSolver", "written/memSolver", of,
                                                         study_dir=study)
        assert "belongs to a study" in refused(sa.write, "memB", str(src), of)

        # A written solver may take more entry revisions than a download.
        saved = (sa.MAX_REVISIONS, sa.MAX_WRITTEN_REVISIONS)
        sa.MAX_REVISIONS, sa.MAX_WRITTEN_REVISIONS = 1, 2       # the study holds one revision
        try:
            assert sa.add("memSolver", entry, checks + "\n", study_dir=study)["revision"] == 2
            assert "used its 1 revisions" in refused(
                sa.add, "fakeSolver", entry_yaml("fakeSolver", S["repo"], S["commit"], "fakeFoam", summary="Other."),
                good_checks().replace("PROG", "fakeFoam"), study_dir=study)
        finally:
            sa.MAX_REVISIONS, sa.MAX_WRITTEN_REVISIONS = saved

        # The report says the AI system wrote it; the paper carries that sentence.
        solver = sa.eligibility("memSolver", PROFILE)["solver"]
        assert sa.note_case_use(case("written_case", "memFoam"), solver, study_dir=study)
        sentence = sa.disclosure("memSolver", written=True)
        assert "from memory and its knowledge of CFD and OpenFOAM" in sentence and "not a published code" in sentence
        assert sa.disclosures(study) == [{"name": "memSolver", "repo": sa.WRITTEN_REPO, "commit": got["commit"],
                                          "sentence": sentence}]
        text = sa.provenance(study)
        for want in ("written for this study by the AI system", "written/memSolver", got["commit"][:12],
                     "doubled 42 against 42", f'"{sentence}"'):
            assert want in text, (want, text)
        assert "repository none" not in text, text
        (study / "paper").mkdir()
        tex = study / "paper" / "main.tex"
        tex.write_text("\\documentclass{article}\\begin{document}\n" + sentence + "\n\\end{document}\n")
        assert audit._check_agent_solver_disclosure(study) == []
        tex.write_text("\\documentclass{article}\\begin{document}\nIt was tested.\n\\end{document}\n")
        failed = audit._check_agent_solver_disclosure(study)
        assert len(failed) == 1 and "lacks the disclosure sentence" in failed[0] and sentence in failed[0], failed
        assert "repository" not in failed[0], failed
        # Ideation and its review are told the AI system wrote it, not that it was downloaded.
        starter = TMP / "written_starter"
        (starter / "base" / "system").mkdir(parents=True)
        (starter / "base" / "system" / "controlDict").write_text(CONTROL % "memFoam")
        (study / "starter_understanding.json").write_text(json.dumps(
            {"starter_dir": str(starter), "base_case_path": ["base"]}))
        context = _starter_case_context(study, of)
        assert ("memFoam: not part of OpenFOAM 10 (stand-in); from memSolver, a solver the AI system wrote"
                in context and "not a published code" in context), context
        assert "downloaded" not in context, context

        # The manager's tools: the GitHub state, the new tool, the way on.
        calls.clear()
        built = mt.build_manager_tools(Settings(openfoam_path=of), study)
        tool = {getattr(f, "__name__", ""): f for group in built.values() if isinstance(group, list) for f in group}
        listed = tool["shelf_solvers"]()
        assert listed["github"] == "unreachable" and "shelf_write" in listed["if_none_fits"], listed
        assert "is not a folder" in tool["shelf_write"]("memC", "nowhere")["error"]
        assert "shelf_write" in tool["shelf_search"]("porous")["error"] and len(calls) == 0
        source = (ROOT / "src" / "cfd_langgraph" / "manager" / "tools.py").read_text()
        assert "write a solver that provides {names} instead, from memory and your knowledge of CFD" in source
        assert "`shelf_write`" in (ROOT / "src" / "cfd_langgraph" / "manager" / "deep_agent.py").read_text()
    finally:
        sa._github_try, sa.GITHUB_WAITS, sa.U.run = real_try, real_waits, real_run
        urllib.request.urlopen = real_open


def test_tampering_after_test() -> None:
    """G8: a file changed in the build or in the entry after its test makes
    it unusable everywhere."""
    program = sa.version_dir("fakeSolver", PROFILE) / f"att-{S['attempt']}" / "bin" / "fakeFoam"
    U.unseal(program.parent)
    # Same length, modification time and mode put back: the change time and
    # the contents still give it away.
    st = os.stat(program)
    text = program.read_text()
    program.write_text(text.replace("result", "RESULT", 1))
    os.utime(program, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.chmod(program, st.st_mode & 0o7777)
    assert os.stat(program).st_size == st.st_size
    assert not shelf.eligibility("fakeSolver", PROFILE)["usable"]
    current = sa._read_json(sa.version_dir("fakeSolver", PROFILE) / shelf.RECORD)["current"]
    sa._CONTENTS_CHECKED.clear()
    assert not sa._contents_unchanged(program.parent.parent, current)
    program.write_text(text + "\n# changed\n")
    verdict = shelf.eligibility("fakeSolver", PROFILE)
    assert not verdict["usable"] and "changed after its test" in verdict["reasons"][0], verdict
    assert "fakeSolver" not in shelf.usable(PROFILE)
    assert not [s for s in shelf.status(PROFILE) if s["name"] == "fakeSolver"][0]["usable"]
    assert str(program.parent) not in shelf.run_env(str(TMP / "of"), case("named3", "fakeFoam"))["PATH"]
    rev = sa.registry_dir("fakeSolver") / "rev-1"
    U.unseal(rev)
    (rev / "checks.py").write_text((rev / "checks.py").read_text() + "\n# changed\n")
    assert "changed after it was added" in " ".join(shelf.eligibility("fakeSolver", PROFILE)["reasons"])


def test_default_shelf_under_home() -> None:
    """G12: with no shelf set, the shelf is ~/.cfd_scientist/shelf and works."""
    saved_shelf, saved_home = os.environ.pop("CFD_SCIENTIST_SHELF"), os.environ["HOME"]
    os.environ["HOME"] = str(TMP / "home2")
    try:
        assert shelf.shelf_root() == TMP / "home2" / ".cfd_scientist" / "shelf"
        got = sa.fetch("homeSolver", make_repo("homeSolver", "homeFoam"), "main", str(TMP / "of"))
        assert got["source"].startswith(str(TMP / "home2" / ".cfd_scientist" / "shelf" / "src"))
    finally:
        os.environ["CFD_SCIENTIST_SHELF"], os.environ["HOME"] = saved_shelf, saved_home


def test_repository_entries_unchanged() -> None:
    """G13: the six repository entries load with the same fields, carry no
    agent marks, and with a validated record each is usable as before."""
    entries = shelf.repository_entries()
    assert sorted(entries) == ["AdditiveFOAM", "DAFoam", "hyStrath", "olaFlow", "solids4foam", "turbinesFoam"]
    for name, solver in entries.items():
        raw = yaml.safe_load((Path(solver["_dir"]) / "solver.yaml").read_text())
        assert {k: v for k, v in solver.items() if k != "_dir"} == raw, name
        assert not shelf.is_agent(shelf.registry()[name])
    assert shelf._own_programs(entries["DAFoam"]) and shelf._own_programs(entries["hyStrath"])
    for name in entries:
        shelf.write_record(name, PROFILE, status="validated")
        assert shelf.eligibility(name, PROFILE)["usable"], name
        assert name in shelf.usable(PROFILE)


def test_missing_solver_not_built() -> None:
    """With the setting on, a starter case whose controlDict names a program,
    solver module or library nobody has is reported before anything runs.
    Its translation agent has no network and may only port to this
    installation's own equivalent; for a third-party program it may stop,
    and the case is recorded as needs_solver without a version. While the
    program is still missing it is not tried again; the mesh gate refuses;
    once it is there, the gate tries it again. A validated agent solver the
    case names, what the case builds from its own Make/files, libraries in
    other dictionaries, and the setting off are not stopped."""
    import code_mod_agentic as cma
    import study_mode
    import translate_case as tc
    from cfd_langgraph import case_translation as ct
    from cfd_langgraph.config import Settings
    from cfd_langgraph.manager import tools as mt

    of = str(TMP / "of")
    ct.get_profile = tc.get_profile = ov.get_profile

    def facts(c: Path, env: Optional[Dict[str, str]] = None) -> Dict[str, List[str]]:
        return ct.missing_programs(c, env or shelf.run_env(of, c), PROFILE)

    missing = case("needs_missing", "missingFoam")
    assert facts(missing) == {"programs": ["missingFoam"]}
    assert facts(case("needs_quoted", '"missingFoam"')) == {"programs": ["missingFoam"]}
    assert facts(case("needs_named", "fakeFoam")) == {}             # the validated agent solver
    own = case("needs_own", "ownFoam")                                # built from its own source
    (own / "solver" / "Make").mkdir(parents=True)
    assert facts(own) == {"programs": ["ownFoam"]}                    # an empty Make/ builds nothing
    (own / "solver" / "Make" / "files").write_text("ownFoam.C\n\nEXE = $(FOAM_USER_APPBIN)/ownFoam\n")
    assert facts(own) == {}
    (own / "system" / "controlDict").write_text(CONTROL % "ownFoam" + 'libs ("ownFoam");\n')
    assert facts(own) == {"libraries": ["ownFoam"]}                   # its EXE is no library
    (own / "system" / "controlDict").write_text(CONTROL % "ownFoam")
    libtarget = case("needs_libtarget", "ownLibFoam")
    (libtarget / "src" / "Make").mkdir(parents=True)
    (libtarget / "src" / "Make" / "files").write_text("lib.C\n\nLIB = $(FOAM_USER_LIBBIN)/libownLibFoam\n")
    (libtarget / "system" / "controlDict").write_text(CONTROL % "ownLibFoam" + 'libs ("libownLibFoam.so");\n')
    assert facts(libtarget) == {"programs": ["ownLibFoam"]}           # its LIB is no program
    port = TMP / "needs_ownport"                                      # a ported copy: inputs only
    shutil.copytree(own / "system", port / "system")
    assert facts(port) == {"programs": ["ownFoam"]}
    assert ct.missing_programs(port, shelf.run_env(of, port), PROFILE, built_from=own) == {}
    script = case("needs_script", "./runSolver.sh")                   # run by path, from the case
    assert facts(script) == {"programs": ["./runSolver.sh"]}
    (script / "runSolver.sh").write_text("#!/bin/sh\n")
    (script / "runSolver.sh").chmod(0o755)
    assert facts(script) == {}
    # A ported copy is judged by the case it came from: what the porting
    # agent added (its own Make/files, a program or library by a path) does
    # not count; what the user's case names by a path does.
    plain = case("needs_src_plain", "agentFoam")
    copied = TMP / "needs_dst"
    shutil.copytree(plain / "system", copied / "system")
    (copied / "solver" / "Make").mkdir(parents=True)
    (copied / "solver" / "Make" / "files").write_text("a.C\n\nEXE = $(FOAM_USER_APPBIN)/agentFoam\n")
    (copied / "constant").mkdir()
    for name in ("mySolver", "libmine.so"):
        (copied / "constant" / name).write_text("#!/bin/sh\n")
        (copied / "constant" / name).chmod(0o755)

    def judged(c: Path, src: Path) -> Dict[str, List[str]]:
        return ct.missing_programs(c, shelf.run_env(of, c), PROFILE, built_from=src)

    assert facts(copied) == {} and judged(copied, plain) == {"programs": ["agentFoam"]}
    (copied / "system" / "controlDict").write_text(CONTROL % "./constant/mySolver" + 'libs ("./constant/libmine.so");\n')
    assert facts(copied) == {}
    assert judged(copied, plain) == {"programs": ["./constant/mySolver"], "libraries": ["./constant/libmine"]}
    (plain / "system" / "controlDict").write_text(CONTROL % "./constant/mySolver" + 'libs ("./constant/libmine.so");\n')
    assert judged(copied, plain) == {}                                 # the user's case names them
    libdir, userlib = TMP / "needs_libs", TMP / "needs_userlib"
    libdir.mkdir()
    userlib.mkdir()
    (libdir / "libthere.so").write_text("")
    (userlib / "libcustom.so").write_text("")
    lib = case("needs_lib", "fakeFoam")
    (lib / "system" / "controlDict").write_text(
        CONTROL % "fakeFoam"
        + 'libs ("libnobody.so" "libthere.so" there "$FOAM_USER_LIBBIN/libcustom.so" "./constant/librel.so");\n')
    (libdir / "librel.so").write_text("")                              # the same name elsewhere is not it
    (lib / "system" / "decomposeParDict").write_text('libs ("libzoltanDecomp.so");\n')   # not the solver's
    env = {**shelf.run_env(of, lib), "LD_LIBRARY_PATH": str(libdir), "FOAM_USER_LIBBIN": str(userlib)}
    assert facts(lib, env) == {"libraries": ["libnobody", "./constant/librel"]}   # read without .so
    (lib / "constant").mkdir()
    (lib / "constant" / "librel.so").write_text("")                    # relative to the case
    assert facts(lib, env) == {"libraries": ["libnobody"]}
    (lib / "system" / "controlDict").write_text(
        CONTROL % "fakeFoam" + 'libs ("libver.so.1");\nfunctions { p { functionObjectLibs ("libMissingProbe.so"); } }\n')
    assert facts(lib, env) == {"libraries": ["libver.so.1", "libMissingProbe"]}   # the older keyword too
    (libdir / "libver.so.1").write_text("")                            # a versioned name, as written
    assert facts(lib, env) == {"libraries": ["libMissingProbe"]}
    (lib / "system" / "controlDict").write_text(CONTROL % "fakeFoam" + 'libs ("$FOAM_CASE/constant/libfc.so");\n')
    assert facts(lib, env) == {"libraries": ["$FOAM_CASE/constant/libfc"]}
    (lib / "constant" / "libfc.so").write_text("")                     # $FOAM_CASE is the case
    assert facts(lib, env) == {}
    hidden = case("needs_hiddenlibs", "fakeFoam")                     # libs $list; is not read here
    (hidden / "system" / "controlDict").write_text(CONTROL % "fakeFoam" + 'custom ("libmissing.so");\nlibs $custom;\n')
    assert "unreadable" in facts(hidden), facts(hidden)
    bindir = TMP / "needs_bin"
    bindir.mkdir()
    (bindir / "foamRun").write_text("#!/bin/sh\n")
    (bindir / "foamRun").chmod(0o755)
    module = case("needs_module", "foamRun")
    (module / "system" / "controlDict").write_text(CONTROL % "foamRun" + "solver absentModule;\n")
    env = {**shelf.run_env(of, module), "PATH": str(bindir), "LD_LIBRARY_PATH": str(libdir)}
    assert facts(module, env) == {"libraries": ["absentModule"]}
    (libdir / "libabsentModule.so").write_text("")
    assert facts(module, env) == {}
    only = case("needs_solveronly", "x")                              # solver X; and no application
    (only / "system" / "controlDict").write_text(CONTROL.split("application")[0] + "solver absentModule2;\n")
    assert facts(only, {**env, "PATH": str(TMP / "needs_nobin")}) == {"programs": ["foamRun"]}
    assert facts(only, env) == {"libraries": ["absentModule2"]}
    # A validated agent solver that provides a module the case runs goes on its path.
    named_module = case("needs_shelfmodule", "foamRun")
    (named_module / "system" / "controlDict").write_text(CONTROL % "foamRun" + "solver shelfModule;\n")
    saved_shelf = (sa.agent_names, sa.eligibility)
    sa.agent_names = lambda: ["modSolver"]
    sa.eligibility = lambda name, profile: {"usable": True,
                                            "solver": {"name": name, "provides": {"libraries": ["libshelfModule"]}}}
    try:
        assert [s["name"] for s in sa.solvers_for_case(named_module, PROFILE)] == ["modSolver"]
        assert sa.solvers_for_case(case("needs_othermodule", "foamRun"), PROFILE) == []
    finally:
        sa.agent_names, sa.eligibility = saved_shelf

    ran: List[Any] = []
    started: List[Dict[str, Any]] = []
    saved = (ct._run, ct.missing_programs, cma.run_agent_loop, mt._run_script, study_mode.resolve_study_mode,
             os.environ.get("WM_PROJECT_DIR"), tc.describe, tc.find_tutorials)
    tc.describe = lambda profile: "the stand-in OpenFOAM"           # its profile has no file facts
    tc.find_tutorials = lambda *a, **k: []
    ct._run = lambda *a, **k: ran.append(a) or {"rc": 1, "out": "", "err": "fails"}
    cma.run_agent_loop = lambda **k: started.append(k) or {}
    try:
        got = ct.check_case(missing, openfoam_path=of)
        assert got.get("needs_solver") == {"programs": ["missingFoam"]} and got["stage"] == "solver", got
        assert not ran, ran                                        # nothing was run for it
        got = ct.check_case(hidden, openfoam_path=of)
        assert "needs_solver" not in got and "cannot read" in got["problems"][0] and not ran, (got, ran)
        os.environ.pop(sa.SETTING)
        try:
            assert "needs_solver" not in ct.check_case(missing, openfoam_path=of) and ran
        finally:
            os.environ[sa.SETTING] = "1"

        os.environ.pop(cma.SHELL_OFFLINE, None)
        res = tc.translate(source=missing, dest=TMP / "needs_out" / "missing", output=TMP / "needs_out" / "m.json",
                           openfoam_path=of, model="m", timeout_s=10, max_turns=1)
        assert res["status"] == "needs_solver" and res["needs_solver"] == {"programs": ["missingFoam"]}, res
        assert os.environ.get(cma.SHELL_OFFLINE) == "1" and len(started) == 1       # ported offline
        prompt = started[0]["initial_prompt"]
        assert "This shell has no network" in prompt and "change nothing" in prompt, prompt
        assert f"--built-from {missing}" in prompt, prompt               # its own check knows the source
        assert "another study's solver shelf" in prompt, prompt
        assert started[0]["done_check"]({}) is None                # it may stop: left to the shelf
        assert json.loads((TMP / "needs_out" / "m.json").read_text())["status"] == "needs_solver"
        bwrap = shutil.which("bwrap")
        probe = subprocess.run([bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-pid",
                                *cma._network_args(), sys.executable, "-I", "-c",
                                "import socket; print([n for _, n in socket.if_nameindex()])"],
                               capture_output=True, text=True, timeout=60)
        assert probe.stdout.strip() == "['lo']", (probe.stdout, probe.stderr)
        os.environ.pop(cma.SHELL_OFFLINE)
        assert cma._network_args() == []

        # The study side: recorded without a version; not tried again while
        # still missing; the gate refuses, then tries again once it is there.
        starter = TMP / "starter_ns"
        shutil.copytree(missing, starter / "flood")
        out = TMP / "needs_study"
        out.mkdir()
        (out / "starter_understanding.json").write_text(json.dumps(
            {"status": "ok", "starter_dir": str(starter), "base_case_path": ["flood"]}))
        tried: List[str] = []

        def fake_script(args: List[str], **_kw: Any) -> subprocess.CompletedProcess:
            a = dict(zip(args[1::2], args[2::2]))
            tried.append(a["--case"])
            tc.translate(source=Path(a["--case"]), dest=Path(a["--out"]), output=Path(a["--output"]),
                         openfoam_path=a["--openfoam"], model="m", timeout_s=10, max_turns=1)
            return subprocess.CompletedProcess(args, 0, "", "")

        mt._run_script = fake_script
        study_mode.resolve_study_mode = lambda **_kw: {"mode": "solver", "reason": "test", "confidence": "high"}
        built = mt.build_manager_tools(Settings(openfoam_path=of), out)
        tool = {getattr(f, "__name__", ""): f for group in built.values() if isinstance(group, list) for f in group}
        read = tool["read_starter_folder"](str(starter))
        assert read.get("needs_solver") == {"flood": {"programs": ["missingFoam"]}}, read
        assert "missingFoam" in read["next_step"] and "shelf_install" in read["next_step"], read["next_step"]
        rec = json.loads((out / "starter_understanding.json").read_text())["translated_cases"]
        entry = rec[str((starter / "flood").resolve())]
        assert entry["status"] == "needs_solver" and "version" not in entry, entry
        gate = tool["run_mesh_gate"](physics_group="g", starter_case="flood")
        assert "missingFoam" in gate.get("error", "") and len(tried) == 1, (gate, tried)   # no new try
        ct.missing_programs = lambda *a, **k: {}                       # the shelf has it now
        gate = tool["run_mesh_gate"](physics_group="g", starter_case="flood")
        assert "missingFoam" not in str(gate) and len(tried) == 2, (gate, tried)          # tried again
        # Two at once: one ports it, the other waits and finds it done.
        data = json.loads((out / "starter_understanding.json").read_text())
        data["translated_cases"][str((starter / "flood").resolve())] = entry
        (out / "starter_understanding.json").write_text(json.dumps(data))
        active, seen = [0], []

        def slow_script(args: List[str], **kw: Any) -> subprocess.CompletedProcess:
            active[0] += 1
            seen.append(active[0])
            time.sleep(0.5)
            try:
                return fake_script(args, **kw)
            finally:
                active[0] -= 1

        mt._run_script = slow_script
        both = [threading.Thread(target=tool["read_starter_folder"], args=(str(starter),)) for _ in range(2)]
        for th in both:
            th.start()
        for th in both:
            th.join(120)
        assert seen == [1] and len(tried) == 3, (seen, tried)

        key = str((starter / "flood").resolve())
        mt._run_script = fake_script
        ct.missing_programs = saved[1]

        def put(value: Dict[str, Any]) -> None:
            doc = json.loads((out / "starter_understanding.json").read_text())
            doc["translated_cases"][key] = value
            (out / "starter_understanding.json").write_text(json.dumps(doc))

        # Still missing is judged on the copy it was ported to, if there is one.
        put({**entry, "path": str(TMP / "needs_nowhere")})              # no copy: the case itself
        tool["read_starter_folder"](str(starter))
        assert len(tried) == 3, tried
        put({**entry, "path": str(case("needs_named", "fakeFoam"))})   # its copy runs the agent solver
        tool["read_starter_folder"](str(starter))
        assert len(tried) == 4, tried
        # What the starter builds from its own source counts for its ported
        # copy, which has no Make/files: tried again, and not needs_solver.
        (starter / "flood" / "solver" / "Make").mkdir(parents=True)
        (starter / "flood" / "solver" / "Make" / "files").write_text("s.C\n\nEXE = $(FOAM_USER_APPBIN)/missingFoam\n")
        put(entry)
        read = tool["read_starter_folder"](str(starter))
        status = json.loads((out / "starter_understanding.json").read_text())["translated_cases"][key]["status"]
        assert len(tried) == 5 and status == "failed" and "needs_solver" not in read, (tried, status, read)
        shutil.rmtree(starter / "flood" / "solver")
        # A starter case that runs on its solver's own OpenFOAM is not held back.
        put(entry)
        own_runtime = shelf.own_runtime
        shelf.own_runtime = lambda c, p: {"solver": "dafoam"}
        try:
            read = tool["read_starter_folder"](str(starter))
        finally:
            shelf.own_runtime = own_runtime
        status = json.loads((out / "starter_understanding.json").read_text())["translated_cases"][key]["status"]
        assert "needs_solver" not in read and status == "own_openfoam" and len(tried) == 5, (read, status, tried)
        # With the setting off, a recorded needs_solver holds nothing back.
        put(entry)
        os.environ.pop(sa.SETTING)
        try:
            gate = tool["run_mesh_gate"](physics_group="g", starter_case="flood")
            assert "no validated solver" not in str(gate) and len(tried) == 5, (gate, tried)
            tool["read_starter_folder"](str(starter))
            assert len(tried) == 6, tried
        finally:
            os.environ[sa.SETTING] = "1"
        # A starter case the alignment did not take is checked by the gate.
        shutil.copytree(missing, starter / "other")
        shelf.own_runtime = lambda c, p: {"solver": "dafoam"}            # unless it has its own OpenFOAM
        try:
            gate = tool["run_mesh_gate"](physics_group="g", starter_case="other")
        finally:
            shelf.own_runtime = own_runtime
        assert "missingFoam" not in str(gate), gate
        gate = tool["run_mesh_gate"](physics_group="g", starter_case="other")
        assert "missingFoam" in gate.get("error", "") and "other" in gate["error"] and len(tried) == 6, (gate, tried)
        # A libs list kept in a variable does not keep a case waiting for the
        # shelf: once its program is there, it is ported (and written out).
        put({**entry, "path": str(hidden)})
        tool["read_starter_folder"](str(starter))
        assert len(tried) == 7, tried
    finally:
        (ct._run, ct.missing_programs, cma.run_agent_loop, mt._run_script, study_mode.resolve_study_mode, wm,
         tc.describe, tc.find_tutorials) = saved
        os.environ.pop(cma.SHELL_OFFLINE, None)
        if wm is None:
            os.environ.pop("WM_PROJECT_DIR", None)
        else:
            os.environ["WM_PROJECT_DIR"] = wm


def test_disclosure_survives() -> None:
    """A study that ran with an agent solver records the tests its build
    passed; the report text names repository, commit, licence and tests in a
    reader's words, without revision, build or manifest numbers, and gives
    the sentence the paper carries word for word. The paper review is told
    to keep that sentence; the audit fails a paper that lacks it, its
    repository or its commit. The porting agent is told the installation's
    own solvers, and ideation that the added solver is there now."""
    import stage_gate_audit as audit
    import translate_case as tc
    from cfd_langgraph.agents.paper_reviewer_agent import PaperReviewerAgent
    from cfd_langgraph.manager.tools import _starter_case_context
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    study = TMP / "disclose_study"
    (study / "paper").mkdir(parents=True)
    solver = sa.eligibility("fakeSolver", PROFILE)["solver"]
    used = case("disclose_case", "fakeFoam")
    assert sa.note_case_use(used, solver, study_dir=study)
    record = json.loads((study / sa.RECORD_NAME).read_text())["cases"][0]
    assert record["license"] == "MIT", record
    result = record["checks"][0]["results"][0]
    assert record["checks"][0]["passed"] is True and record["checks"][0]["reference_source"], record
    assert (result["quantity"], result["value"], result["reference"], result["rel_tol"], result["passed"]) \
        == ("doubled", 42.0, 42.0, 0.01, True), result
    commit, repo = record["commit"], record["repo"]
    text = sa.provenance(study)
    sentence = sa.disclosure("fakeSolver")
    for want in (f"repository {repo}", f"commit {commit}", "licence MIT", "doubled 42 against 42 (allowed 1%)",
                 "passed.", "disclose_case", f'"{sentence}"'):
        assert want in text, (want, text)
    for internal in ("manifest", "revision", "build ", LABEL_WORDS):
        assert internal not in text, (internal, text)
    assert sa.disclosures(study) == [{"name": "fakeSolver", "repo": repo, "commit": commit, "sentence": sentence}]
    assert sa.disclosures(TMP / "no_such_study") == [] and sa.provenance(TMP / "no_such_study") == ""

    # The audit, on the paper as written.
    tex = study / "paper" / "main.tex"

    def h36(body: str) -> List[str]:
        tex.write_text("\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}\n")
        return audit._check_agent_solver_disclosure(study)

    named = f"\\texttt{{fakeSolver}} from \\url{{{repo}}}, commit \\nolinkurl{{{commit}}}."
    words = ("\\texttt{fakeSolver} was downloaded, built and tested by the AI system that ran\n"
             "this study; no person reviewed its source~code or its tests.")
    assert h36(named + " " + words) == []
    assert h36(named + " ``" + words + "''") == []
    missing = h36(named + " It was tested by automated checks.")
    assert len(missing) == 1 and "its disclosure sentence" in missing[0] and sentence in missing[0], missing
    assert "its disclosure sentence" in h36(named + "\n% " + words)[0]          # a comment is not the paper
    assert "its commit" in h36(f"\\url{{{repo}}} " + words)[0]
    assert "its repository" in h36(f"commit {commit}. " + words)[0]
    assert audit._check_agent_solver_disclosure(TMP / "no_such_study") == []
    # Read as LaTeX sets it (Codex review 6): breaks and hyphens it allows
    # pass; a commented-out \input and its file do not count.
    assert h36(named + " \\texttt{fakeSolver} was down\\-loaded, built and tested by the AI system that ran\\\\ "
               "this study; no person re%\n  viewed its source code or its tests.") == []
    (study / "paper" / "methods.tex").write_text("\n" + words + "\n")
    assert h36(named + "\n\\input {methods}\n") == []
    assert "its disclosure sentence" in h36(named + "\n% \\input{methods}\n")[0]
    # Codex review 7: \\ before % or input is a line break, not an escape.
    assert "its disclosure sentence" in h36(named + " ran\\\\% " + words)[0]
    assert h36(named + " ran\\% " + words) == []                            # \% is a percent sign
    assert "its disclosure sentence" in h36(named + " \\\\input{methods}")[0]
    assert h36(named + " " + words.replace("ran\n", "ran\\\\*[2pt] ")) == []
    h36(named)
    failures, _ = audit._check_paper_stage(study, sorted(audit.ROUTES_WITH_PAPER)[0])
    assert any(f.startswith("H36 ") for f in failures), failures             # the paper stage runs it

    # A record that is there but unreadable fails; one solver's sentence is
    # not another's; each build's tests go with the cases that ran with it.
    other = TMP / "disclose_two"
    (other / "paper").mkdir(parents=True)
    (other / "paper" / "main.tex").write_text(named + " " + words)
    for bad in ("{not json", "[]", '{"cases": {}}', '{"cases": [null]}', '{"cases": [{"repo": "x"}]}'):
        (other / sa.RECORD_NAME).write_text(bad)
        got = audit._check_agent_solver_disclosure(other)
        assert len(got) == 1 and got[0].startswith("H36 agent_solver_disclosed=unknown"), (bad, got)
    (other / sa.RECORD_NAME).unlink()
    (other / sa.RECORD_NAME).symlink_to(study / sa.RECORD_NAME)            # a valid record, linked
    got = audit._check_agent_solver_disclosure(other)
    assert len(got) == 1 and got[0].startswith("H36 agent_solver_disclosed=unknown"), got
    (other / sa.RECORD_NAME).unlink()
    check = {"name": "first test", "reference_source": "theory", "passed": True,
             "results": [{"quantity": "q", "value": 1.0, "reference": 1.0, "rel_tol": 0.1, "passed": True}]}
    two = [{"case": "/x/a", "solver": "custom_solver", "repo": "https://github.com/o/r", "commit": "a" * 40,
            "checks": [check]},
           {"case": "/x/b", "solver": "custom_solver", "repo": "https://github.com/o/r", "commit": "a" * 40,
            "checks": [{**check, "name": "second test"}]},
           {"case": "/x/c", "solver": "other_custom_solver", "repo": "https://github.com/o/r", "commit": "a" * 40}]
    (other / sa.RECORD_NAME).write_text(json.dumps({"cases": two}))
    text = sa.provenance(other)
    assert "Tested before use (cases a): first test" in text and "Tested before use (cases b): second test" in text, text
    (other / "paper" / "main.tex").write_text(f"\\url{{https://github.com/o/r}}, commit {'a' * 12}. "
                                              + sa.disclosure("other\\_custom\\_solver"))
    got = audit._check_agent_solver_disclosure(other)
    assert len(got) == 1 and "for custom_solver" in got[0] and "its disclosure sentence" in got[0], got
    (other / "paper" / "main.tex").write_text(f"\\url{{https://github.com/o/r2}}, commit {'a' * 12}. "
                                              + sa.disclosure("custom\\_solver") + " "
                                              + sa.disclosure("other\\_custom\\_solver"))
    got = audit._check_agent_solver_disclosure(other)
    assert len(got) == 2 and all("its repository" in g for g in got), got  # o/r2 is not o/r
    both = sa.disclosure("custom\\_solver") + " " + sa.disclosure("other\\_custom\\_solver")
    for url, ok in (("o/r.v2", False), ("o/r.git", True), ("o/r.", True), ("o/r.git2", False)):
        (other / "paper" / "main.tex").write_text(f"\\url{{https://github.com/{url}}} commit {'a' * 12}. " + both)
        got = audit._check_agent_solver_disclosure(other)
        assert (got == []) is ok and all("its repository" in g for g in got), (url, got)

    # The paper review is told to keep the sentence, and only then.
    seen: List[Any] = []

    def reply(prompt_value: Any) -> AIMessage:
        seen.append(prompt_value.to_messages()[0].content)
        return AIMessage(content='{"pass": true, "score": 0.9, "recommendations": []}')

    reviewer = PaperReviewerAgent.__new__(PaperReviewerAgent)
    reviewer.prompts = {"system_prompt": "Review.", "user_prompt": "{tex_content}"}
    reviewer.llm = RunnableLambda(reply)
    assert reviewer.review(tex_content="x", required_sentences=[sentence])["pass"]
    assert sentence in seen[-1] and "never ask to remove" in seen[-1], seen[-1]
    reviewer.review(tex_content="x")
    assert "REQUIRED DISCLOSURES" not in seen[-1]

    # The porting agent: the installation's own solvers, when a program is missing.
    saved = (tc.describe, tc.find_tutorials)
    tc.describe, tc.find_tutorials = (lambda profile: ""), (lambda *a, **k: [])
    try:
        port = case("disclose_port", "impesFoam")
        check = {"stage": "solver", "problems": ["impesFoam: not installed here"],
                 "needs_solver": {"programs": ["impesFoam"]}}

        def prompt(profile: Dict[str, Any], offline: bool = True, chk: Optional[Dict[str, Any]] = None) -> str:
            return tc.build_prompt(case=port, source=port, profile=profile, check=chk or check, check_cmd="check",
                                   timeout_s=60, offline=offline)

        apps = {**PROFILE, "solver_applications": ["simpleFoam", "icoFoam"]}
        text = prompt(apps)
        assert "# Not in this installation" in text and "no impesFoam here" in text, text
        assert "solvers: simpleFoam, icoFoam." in text and "call done at once" in text, text
        assert text.index("# Not in this installation") < text.index("# Time"), text
        assert "$FOAM_LIBBIN" not in text and "->" not in text.split("# Not in this installation")[1]
        assert "# Not in this installation" not in prompt(apps, offline=False)
        assert "# Not in this installation" not in prompt(apps, chk={"stage": "mesh", "problems": ["bad"]})
        modules = {**PROFILE, "solver_style": "modules", "solver_modules": ["incompressibleFluid"],
                   "superseded_solvers": {"simpleFoam": "incompressibleFluid"}}
        text = prompt(modules, chk={**check, "needs_solver": {"libraries": ["libporousModels"]}})
        assert "solver modules (run by foamRun): incompressibleFluid." in text, text
        assert "simpleFoam -> incompressibleFluid" in text and "$FOAM_LIBBIN" in text, text
    finally:
        tc.describe, tc.find_tutorials = saved

    # Ideation and its review: the added solver is there now.
    starter = TMP / "disclose_starter"
    shutil.copytree(used, starter / "base")
    (study / "starter_understanding.json").write_text(json.dumps(
        {"starter_dir": str(starter), "base_case_path": ["base"]}))
    context = _starter_case_context(study, str(TMP / "of"))
    assert "fakeFoam: not part of OpenFOAM 10 (stand-in); from fakeSolver" in context, context
    assert "available now" in context, context
    (starter / "base" / "system" / "controlDict").write_text(CONTROL % "icoFoam")
    assert "fakeSolver" not in _starter_case_context(study, str(TMP / "of"))
    os.environ.pop(sa.SETTING)
    try:
        (starter / "base" / "system" / "controlDict").write_text(CONTROL % "fakeFoam")
        assert "available now" not in _starter_case_context(study, str(TMP / "of"))
    finally:
        os.environ[sa.SETTING] = "1"


# What the label says, which the report text puts in a reader's words instead.
LABEL_WORDS = "not part of the reviewed shelf"


def _setup(tmp: Path) -> None:
    global TMP, PROFILE
    TMP = tmp.resolve()
    of = TMP / "of"
    (of / "etc").mkdir(parents=True)
    (of / "etc" / "bashrc").write_text("export WM_PROJECT=OpenFOAM WM_PROJECT_VERSION=10 FOAM_STANDIN=1\n")
    PROFILE = {"ok": True, "fork": "openfoam.org", "version": "10", "label": "OpenFOAM 10 (stand-in)",
               "project_dir": str(of), "bashrc": str(of / "etc" / "bashrc"), "solver_style": "applications"}
    ov.get_profile = lambda openfoam_path="", refresh=False: dict(PROFILE)
    os.environ["CFD_SCIENTIST_SHELF"] = str(TMP / "shelf")
    os.environ[sa.SETTING] = "1"
    os.environ.pop("CFD_SCIENTIST_INSIDE_STUDY", None)
    sa._ALLOW_FILE_URLS = True


def main() -> int:
    if not U.available():
        print(f"[SKIP] {U.BWRAP} is not installed")
        return 0
    tests = [test_sandbox_denies, test_good_entry_end_to_end, test_format_refusals, test_names_and_paths,
             test_license_detection, test_revisions_and_limits, test_build_failures,
             test_failed_run_shows_case_logs, test_tampering_in_checks, test_hanging_import, test_case_path,
             test_nested_case_folders, test_study_side, test_missing_solver_not_built, test_disclosure_survives,
             test_review_fixes, test_failed_revision_keeps_current, test_setting_off,
             test_locks, test_second_review_fixes, test_third_review_fixes, test_search_and_refs,
             test_no_internet, test_tampering_after_test,
             test_default_shelf_under_home, test_repository_entries_unchanged]
    only = sys.argv[1:]
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        _setup(Path(tmp))
        try:
            for i, t in enumerate(tests):
                if only and t.__name__ not in only and i > 1:      # the first two set up the rest
                    continue
                started = time.monotonic()
                try:
                    t()
                    print(f"ok   {t.__name__} ({time.monotonic() - started:.1f} s)", flush=True)
                except AssertionError as exc:
                    failed += 1
                    print(f"FAIL {t.__name__}: {exc}", flush=True)
        finally:
            U.unseal(Path(tmp))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
