#!/usr/bin/env python3
"""A parallel run puts back together only the times the solver saved.

A function object that writes one field every step makes a time folder per
step. Reconstructing all of them took hours after a 13-minute solve
(gemma4_test_20261224). Runs the solver on a small cavity through the generated
Allrun. Needs OpenFOAM 10 at /mnt/sda1/openfoam10.
Run: python scripts/test_reconstruct_saved_times.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cfd_langgraph.foam_native.allrun import SAVED_TIMES  # noqa: E402

OF = Path("/mnt/sda1/openfoam10")


def sh(cmd, cwd):
    return subprocess.run(["bash", "-c", f". {OF}/etc/bashrc; {cmd}"], cwd=cwd, capture_output=True, text=True, timeout=100)


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        sys.exit(1)


with tempfile.TemporaryDirectory() as tmp:
    # No folder written by the solver: every time is taken.
    e = Path(tmp) / "empty"
    (e / "processor0" / "1").mkdir(parents=True)
    out = subprocess.run(["sh", "-c", SAVED_TIMES + '; echo "[$rtimes]"'], cwd=e, capture_output=True, text=True).stdout
    check(out.strip() == "[]", "no saved time marked: no selection")

    c = Path(tmp) / "cavity"
    shutil.copytree(OF / "tutorials/incompressible/icoFoam/cavity/cavity", c)
    cd = c / "system" / "controlDict"
    text = cd.read_text()
    cd.write_text(text + '\nfunctions { co { type CourantNo; libs ("libfieldFunctionObjects.so"); '
                         "writeControl timeStep; writeInterval 1; } }\n")
    (c / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        "numberOfSubdomains 2;\nmethod scotch;\n")
    (c / "Allrun").write_text('#!/bin/sh\ncd "${0%/*}" || exit 1\n. "$WM_PROJECT_DIR/bin/tools/RunFunctions"\n'
                              "runApplication blockMesh\nrunApplication decomposePar -force\nrunParallel icoFoam\n"
                              + SAVED_TIMES + "\nrunApplication reconstructPar $rtimes\n")
    r = sh("sh ./Allrun", c)
    steps = [d.name for d in (c / "processor0").iterdir() if d.name[0].isdigit()]
    back = sorted((d.name for d in c.iterdir() if d.is_dir() and d.name[0].isdigit()), key=float)
    check(r.returncode == 0 and len(steps) > 90, f"the run left {len(steps)} time folders")
    check(back == ["0", "0.1", "0.2", "0.3", "0.4", "0.5"], f"put back together: {', '.join(back)}")
    check((c / "0.5" / "U").is_file(), "the final velocity is there")
