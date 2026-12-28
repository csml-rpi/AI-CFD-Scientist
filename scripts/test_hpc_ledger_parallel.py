#!/usr/bin/env python3
"""The Perlmutter job ledger keeps every job when submits and checks overlap.

Jobs submitted side by side on pitching_wing_rans_vs_iddes_20261214 each wrote
back a job list read before their upload, so five jobs vanished from the
ledger and their hours were not counted against the study's cap.

1. Six submits at once: all six are recorded.
2. Side-by-side submits cannot together pass the node-hour cap.
3. A status check that overlaps a submit does not erase the new job.
4. A failed submit gives its hours back.
5. A job on Perlmutter that the ledger lacks is added, with its hours; one
   whose submitting process died is found the same way.

6. The file check refuses a coded function object but not the word "encoded",
   and the framework's own notes are neither checked nor uploaded.
7. A link to a file of the same case is uploaded; one leading out is refused.
8. A download brings the results of case folders inside the job's folder too
   (stationary/), and never a processor folder.

Nothing here reaches Perlmutter. Run: python scripts/test_hpc_ledger_parallel.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cfd_langgraph.hpc import perlmutter as P  # noqa: E402

os.environ.update(CFD_HPC_ALLOW_SUBMIT="1", CFD_HPC_ACCOUNT="m0", CFD_HPC_REMOTE_ROOT="/r",
                  CFD_HPC_MAX_NODE_HOURS="100", CFD_HPC_MAX_JOBS="30", CFD_HPC_MAX_ACTIVE_JOBS="10")


class Fake:
    def __init__(self):
        self.jobs, self.lock, self.next, self.fail = {}, threading.Lock(), 100, False

    def submit_job(self, script):
        with self.lock:
            if self.fail:
                raise RuntimeError("API down")
            self.next += 1
            folder = next(l.split()[2] for l in script.splitlines() if l.startswith("#SBATCH -D"))
            self.jobs[str(self.next)] = ["PENDING", "0", folder]
            return NS(jobid=self.next)

    def run(self, cmd):
        time.sleep(0.05)
        with self.lock:
            if cmd.startswith("ls -d"):
                return 0, "==\n" + "".join(f"{i}|n|{s}|{e}|4|1024|regular_1|60|t|{f}\n" for i, (s, e, f) in self.jobs.items())
            if "ElapsedRaw,NNodes,ExitCode" in cmd:
                i = cmd.split()[2]
                s, e, _ = self.jobs[i]
                return 0, f"{i}|{s}|x|{e}|4|0:0|\n"
            if cmd.startswith("sacct"):
                return 0, "".join(f"{i}|{s}|{e}|4\n" for i, (s, e, _) in self.jobs.items())
        return 0, ""


def setup(tmp, name):
    fake = Fake()

    @contextmanager
    def connect(cfg):
        yield NS(user=lambda: NS(projects=lambda: [NS(repo_name="m0")])), fake

    P.connect, P.run_remote = connect, lambda pm, cmd, limit_s=0: pm.run(cmd)
    P.upload_bytes = lambda *a: time.sleep(0.2)
    out = Path(tmp) / name
    case = out / "case"
    (case / "system").mkdir(parents=True)
    (case / "system" / "controlDict").write_text("application pimpleFoam;\n")
    return fake, out, case


def submit(out, case, i, limit="01:00:00"):
    return P.submit_case(out, case, nodes=4, time_limit=limit, commands="checkMesh > log.checkMesh", label=f"j{i}")


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        sys.exit(1)


# A command NERSC never finishes ends in an error that a wait goes on through.
class Task:
    def __init__(self, ends_after):
        self.left, self.status = ends_after, "NEW"
        self.result = NS(exit_code=0, output="hi", error="")

    def update(self):
        self.left -= 1
        self.status = "COMPLETED" if self.left <= 0 else "ACTIVE"


check(P.run_remote(NS(_run_task=lambda c: Task(1)), "true") == (0, "hi"), "a finished command returns its output")
try:
    P.run_remote(NS(_run_task=lambda c: Task(10**9)), "true", limit_s=0)
    check(False, "a command that never ends is given up on")
except P.NerscNoAnswer as exc:
    check(P._nersc_unavailable(exc), "a command that never ends is given up on, as an outage")

with tempfile.TemporaryDirectory() as tmp:
    fake, out, case = setup(tmp, "a")
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda i: submit(out, case, i), range(6)))
    check(all(r["ok"] for r in res) and {j["job_id"] for j in P.load_jobs(out)} == set(fake.jobs)
          and len(P.load_jobs(out)) == 6, "six parallel submits are all recorded once")

    fake, out, case = setup(tmp, "b")
    with ThreadPoolExecutor(5) as ex:
        res = list(ex.map(lambda i: submit(out, case, i, "10:00:00"), range(5)))
    check(sum(r["ok"] for r in res) == 2 and P.charged_node_hours(P.load_jobs(out)) == 80,
          "parallel 40 node-hour submits stop at the 100 cap")

    fake, out, case = setup(tmp, "c")
    first = submit(out, case, 0)["job_id"]
    fake.jobs[first][:2] = ["COMPLETED", "1800"]
    with ThreadPoolExecutor(5) as ex:
        s = ex.submit(submit, out, case, 1)
        for _ in range(4):
            list(ex.map(lambda _: P.job_status(out, first), range(4)))
        s = s.result()
    led = {j["job_id"]: j for j in P.load_jobs(out)}
    check(s["ok"] and s["job_id"] in led and led[first]["used_node_hours"] == 2.0,
          "status checks during a submit keep both jobs")

    fake.fail = True
    before = P.charged_node_hours(P.load_jobs(out))
    try:
        submit(out, case, 2)
        raised = False
    except RuntimeError:
        raised = True
    check(raised and P.charged_node_hours(P.load_jobs(out)) == before, "a failed submit gives its hours back")

    fake.jobs["555"] = ["COMPLETED", "3600", "/r/c/lost_1"]
    fake.jobs["556"] = ["COMPLETED", "3600", "/r/other_study/x_1"]
    jobs = P.load_jobs(out) + [{"job_id": None, "state": "SUBMITTING", "reservation": "z", "pid": 2 ** 30,
                                "requested_node_hours": 40}]
    P._save_jobs(out, jobs)
    P._adopt_lost_jobs(fake, out, "/r/c")
    led = {j["job_id"]: j for j in P.load_jobs(out)}
    check("555" in led and led["555"]["used_node_hours"] == 4.0 and "556" not in led and None not in led,
          "a lost job is added, another study's is not, a dead submit is cleared")
    check("no local case" in P.fetch_results(out, "555").get("error", ""), "a lost job without a case is not fetched blindly")
    check(not P.submit_case(out, case, nodes=4, commands="checkMesh > log.x", after="999")["ok"],
          "a job can only wait on this study's own job")

    (case / "run_result.json").write_text('{"note": "a hard-coded angle"}')
    (case / "system" / "notes").write_text("the angle is encoded in the mesh")
    import io
    import tarfile
    names = tarfile.open(fileobj=io.BytesIO(P.pack_case(case))).getnames()
    check(P.check_case_files(case, False) == "" and "case/run_result.json" not in names
          and "case/system/controlDict" in names, "notes and 'encoded' pass, and notes stay here")
    for bad in ("type coded;", "type codedFixedValue;", "x #calc 1;", "{codeStream", " " * (4 * 1024 * 1024 - 3) + "coded"):
        (case / "system" / "notes").write_text(bad)
        check(P.check_case_files(case, False) != "", f"refused: {bad.strip()}")

    (case / "system" / "notes").unlink()
    (case / "constant" / "polyMesh").mkdir(parents=True)
    (case / "constant" / "polyMesh" / "points").write_text("()")
    (case / "sub" / "constant").mkdir(parents=True)
    link = case / "sub" / "constant" / "polyMesh"
    link.symlink_to("../../constant/polyMesh")
    dest = Path(tmp) / "unpacked"
    with tarfile.open(fileobj=io.BytesIO(P.pack_case(case))) as tf:
        tf.extractall(dest, filter="data")
    check(P.check_case_files(case, False) == "" and (dest / "case/sub/constant/polyMesh/points").read_text() == "()",
          "a shared mesh arrives through its link")
    for target in ("../../../other", str(case / "constant" / "polyMesh"), "missing"):
        link.unlink()
        link.symlink_to(target)
        check("outside" in P.check_case_files(case, False), f"refused link to {Path(target).name} ({'absolute' if target[0] == '/' else 'relative'})")

    # An old exit code in the folder is gone while the new job runs; the new one replaces it.
    import subprocess
    run = Path(tmp) / "job folder"
    run.mkdir()
    (run / "hpc_exit.txt").write_text("0\n")
    script = P.job_script(account="m1", qos="regular", nodes=1, ntasks=1, walltime_s=60, name="x", remote_case=str(run),
                          commands="ls hpc_exit.txt > during.txt 2>/dev/null || true\nfalse", openfoam_setup=":")
    subprocess.run(["bash", "-c", script], capture_output=True)
    check((run / "during.txt").read_text() == "" and (run / "hpc_exit.txt").read_text().strip() == "1",
          "an earlier job's exit code is not read as this one's")

    # A parallel program without its launcher aborts at the start of the job.
    check("without a launcher" in P.check_commands("checkMesh -parallel -latestTime > log.c 2>&1", "srun --mpi=pmix")[1],
          "-parallel without a launcher is refused")
    check(P.check_commands("srun --mpi=pmix -n 480 checkMesh -parallel -latestTime > log.c 2>&1", "srun --mpi=pmix")[1] == "",
          "-parallel with its launcher is allowed")

    # Continuing an earlier job says what every processor folder holds at the last saved time.
    left = Path(tmp) / "left"
    for i in range(12):
        for t in ("0", "0.5", "0.75", "constant"):
            (left / f"processor{i}" / t).mkdir(parents=True)
            for f in ("U.gz", "p.gz"):
                (left / f"processor{i}" / t / f).write_text("x")
    (left / "processor7" / "0.75" / "p.gz").write_text("")
    real, P.run_remote = P.run_remote, lambda pm, cmd, limit_s=0: (0, subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout)
    r = P._continues_from(None, str(left))
    check(r == {"last_saved_time": "0.75", "processor_folders": 12, "files_in_every_folder": ["U.gz"],
                "files_missing_or_empty_in_some": {"p.gz": 1}}, f"what every processor folder holds is reported: {r}")
    check(P._continues_from(None, str(Path(tmp))) == {}, "a folder that is not decomposed reports nothing")
    P.run_remote = real

    # OpenFOAM 10 joins nested entry names with '/'; a dotted name adds a stray entry and exits 0.
    for entry in ("divSchemes.div(phi,U)", "ddtSchemes.default", "functions.forces.log"):
        check("with '/'" in P.check_commands(f"foamDictionary system/x -entry '{entry}' -set 1", "srun")[1], f"refused: {entry}")
    for entry in ("divSchemes/div(phi,U)", "solvers/alpha.water", "alpha.water"):
        check(P.check_commands(f"foamDictionary system/x -entry '{entry}' -set 1", "srun")[1] == "", f"allowed: {entry}")

    # A misspelt or missing option is refused before the job queues, when OpenFOAM 10 is here to ask.
    if P._app_options("foamDictionary"):
        L = "srun --mpi=pmix"
        check("no option -case" in P.check_commands("foamDictionary -case a system/controlDict -entry endTime -set 1", L)[1],
              "foamDictionary -case is refused")
        check("no option -dry-run" in P.check_commands(f"{L} -n 480 simpleFoam -parallel -dry-run > log.s 2>&1", L)[1],
              "an option with a hyphen inside is checked too")
        for good in ("foamDictionary a/system/controlDict -entry omega -set -0.5", "decomposePar -case a -force > log.d 2>&1",
                     f"{L} -n 480 pimpleFoam -parallel -case a > log.p 2>&1", "postProcess -func yPlus -latestTime",
                     "pimpleFoam -postProcess -func wallShearStress", "reconstructPar -latestTime", "checkMesh -allGeometry"):
            check(P.check_commands(good, L)[1] == "", f"allowed: {good}")
    else:
        print("skip option checks: OpenFOAM 10 is not loaded")

    # A job whose commands name a file its folder does not have is refused.
    check(P.needed_files("foamDictionary a/system/controlDict -entry endTime -set 1\n"
                         "srun -n 4 pimpleFoam -parallel -case a > log.p 2>&1\nfoamDictionary 0/U -entry x\npimpleFoam")
          == ["a/system/controlDict"], "the files the commands need are found")
    check(P.needed_files("foamDictionary processor0/0.75/U -entry FoamFile\ndecomposePar\nfoamDictionary processor0/0/U -entry FoamFile")
          == ["processor0/0.75/U"], "a saved field read before the job writes any is needed, a later one is not")
    fake, out, case = setup(tmp, "needs")
    cmds = "foamDictionary {}system/controlDict -entry endTime -set 0.3"
    r = P.submit_case(out, case, nodes=4, time_limit="01:00:00", commands=cmds.format("stationary/"))
    check(not r["ok"] and "stationary/system/controlDict" in r["error"] and not fake.jobs, "upload: a missing file is refused")
    first = P.submit_case(out, case, nodes=4, time_limit="01:00:00", commands=cmds.format(""))
    check(first["ok"], "upload: an existing file is accepted")
    plain = fake.run
    fake.run = lambda c: (0, "MISSING=stationary/system/controlDict\nHAS=system\n") if "MISSING=" in c else plain(c)
    r = P.submit_case(out, case, nodes=4, time_limit="01:00:00", commands=cmds.format("stationary/"), rerun_of=first["job_id"])
    check(not r["ok"] and "holds: system" in r["error"] and len(fake.jobs) == 1 and len(P.load_jobs(out)) == 1,
          "rerun: a missing file is refused and its hours are given back")
    fake.run = plain
    second = P.submit_case(out, case, nodes=4, time_limit="01:00:00", commands=cmds.format(""), rerun_of=first["job_id"])
    check(second["ok"], "rerun: an existing file is accepted")
    watched = {i: n for i, n in P.open_jobs(out).items() if i != first["job_id"]}
    check(set(watched) == {second["job_id"]} and P.newly_ended(out, watched) == [], "nothing has ended yet")
    fake.jobs[second["job_id"]][:2] = ["FAILED", "26"]
    check([e["state"] for e in P.newly_ended(out, watched)] == ["FAILED"], "another job's failure is seen")

    # A wait outlasts NERSC's 500 answers, but not a refused key.
    fake, out, case = setup(tmp, "outage")
    jid = submit(out, case, 1)["job_id"]
    real, calls = P.job_status, []

    class Http(Exception):
        def __init__(self, code):
            super().__init__(f"HTTP {code}")
            self.response = NS(status_code=code)

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            raise Http(500)
        fake.jobs[jid][:2] = ["COMPLETED", "60"]
        return real(*a, **k)

    pause, P.time.sleep = P.time.sleep, lambda s: None
    try:
        P.job_status = flaky
        r = P.wait_for_job(out, jid, max_wait_s=100)
        check(r.get("finished") and len(calls) == 3, "a wait goes on through 500 answers and sees the job end")
        P.job_status = lambda *a, **k: (_ for _ in ()).throw(Http(500))
        r = P.wait_for_job(out, jid, max_wait_s=0)
        check(r["ok"] and not r["finished"] and "did not answer" in r["note"], "an outage is not a failed job")
        P.job_status = lambda *a, **k: (_ for _ in ()).throw(Http(401))
        try:
            P.wait_for_job(out, jid, max_wait_s=100)
            check(False, "a refused key ends the wait")
        except Http:
            check(True, "a refused key ends the wait")
    finally:
        P.job_status, P.time.sleep = real, pause

# 8. Results in a case folder below the job's own come back too.
import subprocess  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    remote, study, local = Path(tmp, "remote/job a"), Path(tmp, "study"), Path(tmp, "study/cases/c1")
    local.mkdir(parents=True)
    for f in ("system/controlDict", "slurm-9.out", "hpc_exit.txt", "log.top", "processor0/0.25/U", "results_1.tgz",
              "stationary/system/controlDict", "stationary/0/U", "stationary/0.05/U", "stationary/0.25/U",
              "stationary/0.25/uniform/time", "stationary/postProcessing/forces/0/forceCoeffs.dat",
              "stationary/processor3/0.3/U", "stationary/processor3/system/controlDict", "template/system/controlDict",
              "template/0/U"):
        Path(remote, f).parent.mkdir(parents=True, exist_ok=True)
        Path(remote, f).write_text(f)

    def shell(pm, command, limit_s=0):
        r = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    saved = P.run_remote, P.download_file, P.connect, P._job_folder
    P.run_remote, P.download_file = shell, lambda pm, f: Path(f).read_bytes()
    P.connect, P._job_folder = contextmanager(lambda cfg: iter([(None, None)])), lambda rec: str(remote)
    try:
        P._save_jobs(study, [{"job_id": "9", "case": str(local), "state": "COMPLETED"}])

        def fetched(what):
            r = P.fetch_results(study, "9", what=what)
            return r, {str(f.relative_to(local)) for f in local.rglob("*") if f.is_file()}

        r, got = fetched("light")
        check(r.get("ok") and got == {"slurm-9.out", "hpc_exit.txt", "log.top",
                                       "stationary/postProcessing/forces/0/forceCoeffs.dat"},
              f"light brings the inner case's force history ({r.get('error', '')})")
        check(any(w.startswith("stationary/postProcessing/forces/0/forceCoeffs.dat (") for w in r["written"])
              and len(r["written"]) == r["files"] and "already_here" not in r, "the files that came back are named")
        check("already_here" in fetched("light")[0], "a finished job copied again is said to be here already")
        r, got = fetched("latest")
        check(r.get("last_times") == {"./stationary": "0.25"} and "stationary/0.25/uniform/time" in got
              and "stationary/0.05/U" not in got, "latest brings the inner case's last time and names it")
        r, got = fetched("all")
        check("stationary/0.05/U" in got and "results_1.tgz" not in got and not any("processor" in g for g in got),
              "all leaves out processor folders at every level")
        for t in ("0.05", "0.25"):
            subprocess.run(["rm", "-r", str(remote / "stationary" / t)], check=True)
        r, got = fetched("latest")
        check(r.get("ok") and "reconstructPar" in r.get("note", ""), "no assembled time is said, with the way to get one")
    finally:
        P.run_remote, P.download_file, P.connect, P._job_folder = saved
