"""Carry a candidate's model settings and fields from the case it was built on
to the other cases it is evaluated on.

Installing a model in an evaluation case used to mean swapping the model name
and loading its library (manager/tools.py, _install_model_into_case). Two
things stayed behind:

* The model's settings. On closure_20260826_codex the candidate
  bradshaw_confirm_solverfit_b set ``b 0.525`` under its Coeffs block; the 32
  evaluation cases had no such block, ran the compiled-in 0.90, and scored
  exactly what the 0.90 winner scored. Six candidates scored the stock value
  this way.
* Fields a new model family solves for (epsilon, nuTilda, v2, f, kl, ...).
  The evaluation cases had none, so every non-SST family failed at startup.

``copy_model_settings`` copies every entry of the source case's RAS/LES
dictionary except the model selection itself. ``add_missing_fields`` builds a
field an evaluation case lacks from the source case's field when that can be
done without guessing: a uniform initial value, and for each patch the
boundary condition of the source patch that plays the same part -- the one
where a field both cases already share has the same boundary type (k's
kqRWallFunction on a wall, fixedValue on an inlet), the same-named patch
first. Anything it cannot place is reported, never invented.

All reading and writing goes through OpenFOAM's own foamDictionary.
"""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_MODEL_KEYS = ("model", "RASModel", "LESModel")
_NOT_SETTINGS = set(_MODEL_KEYS) | {"turbulence", "printCoeffs"}


def _fd(args: List[str], bashrc: Optional[str], cwd: Path) -> Tuple[int, str]:
    cmd = "foamDictionary " + " ".join(shlex.quote(a) for a in args)
    if bashrc:
        cmd = f". {shlex.quote(bashrc)} >/dev/null 2>&1 && {cmd}"
    try:
        p = subprocess.run(["bash", "-c", cmd], cwd=str(cwd), capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return p.returncode, p.stdout


def _model_dict(case: Path, bashrc: Optional[str]) -> Optional[Tuple[str, str]]:
    """(file relative to the case, the RAS/LES entry holding the model)."""
    for name in ("momentumTransport", "turbulenceProperties"):
        rel = f"constant/{name}"
        if not (case / rel).is_file():
            continue
        for top in ("RAS", "LES"):
            rc, keys = _fd([rel, "-entry", top, "-keywords"], bashrc, case)
            if rc == 0 and any(k in keys.split() for k in _MODEL_KEYS):
                return rel, top
    return None


def copy_model_settings(source: Path, target: Path, bashrc: Optional[str] = None) -> List[str]:
    """Set in ``target`` every entry of ``source``'s RAS/LES dictionary other
    than the model selection, turbulence and printCoeffs. Returns one line
    per entry set."""
    src = _model_dict(source, bashrc)
    dst = _model_dict(target, bashrc)
    if not src or not dst:
        return []
    (srel, stop), (trel, ttop) = src, dst
    rc, keys = _fd([srel, "-entry", stop, "-keywords"], bashrc, source)
    if rc != 0:
        return []
    rc, have = _fd([trel, "-entry", ttop, "-keywords"], bashrc, target)
    have_keys = set(have.split()) if rc == 0 else set()
    done: List[str] = []
    for key in keys.split():
        if key in _NOT_SETTINGS:
            continue
        rc, value = _fd([srel, "-entry", f"{stop}/{key}", "-value", "-expand"], bashrc, source)
        value = value.strip()
        if rc != 0 or not value:
            continue
        verb = "-set" if key in have_keys else "-add"
        rc, _ = _fd([trel, "-entry", f"{ttop}/{key}", verb, value], bashrc, target)
        if rc == 0:
            done.append(key)
    return done


# ---------------------------------------------------------------------------
# Fields

def _tokens(text: str) -> List[str]:
    out, word, i, n = [], [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if c in "{}();":
            if word:
                out.append("".join(word))
                word = []
            out.append(c)
        elif c.isspace():
            if word:
                out.append("".join(word))
                word = []
        else:
            word.append(c)
        i += 1
    if word:
        out.append("".join(word))
    return out


def patch_types(case: Path) -> Dict[str, str]:
    """Patch name -> mesh patch type, from constant/polyMesh/boundary."""
    path = case / "constant" / "polyMesh" / "boundary"
    try:
        toks = _tokens(path.read_text(errors="replace"))
    except OSError:
        return {}
    # Skip the FoamFile header block, then read `name { ... type X; ... }` pairs.
    i = 0
    if "FoamFile" in toks:
        i = toks.index("FoamFile") + 1
        depth = 0
        while i < len(toks):
            if toks[i] == "{":
                depth += 1
            elif toks[i] == "}":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
    out: Dict[str, str] = {}
    while i < len(toks):
        if i + 1 < len(toks) and toks[i + 1] == "{" and toks[i] not in "{}();":
            name, j, depth, ptype = toks[i], i + 2, 1, ""
            while j < len(toks) and depth:
                if toks[j] == "{":
                    depth += 1
                elif toks[j] == "}":
                    depth -= 1
                elif depth == 1 and toks[j] == "type" and j + 1 < len(toks):
                    ptype = toks[j + 1]
                j += 1
            out[name] = ptype
            i = j
            continue
        i += 1
    return out


def _bc_type(case: Path, field: str, patch: str, bashrc: Optional[str]) -> str:
    rc, v = _fd([f"0/{field}", "-entry", f"boundaryField/{patch}/type", "-value"], bashrc, case)
    return v.strip() if rc == 0 else ""


def _class_of(case: Path, field: str, bashrc: Optional[str]) -> str:
    rc, v = _fd([f"0/{field}", "-entry", "FoamFile/class", "-value"], bashrc, case)
    return v.strip() if rc == 0 else ""


def add_missing_fields(source: Path, target: Path, bashrc: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """Build in ``target/0`` each field file ``source/0`` has and ``target/0``
    lacks. Returns (fields added, one reason per field that could not be)."""
    s0, t0 = source / "0", target / "0"
    if not s0.is_dir() or not t0.is_dir():
        return [], []
    missing = sorted(f.name for f in s0.iterdir()
                     if f.is_file() and not f.name.startswith(".") and not (t0 / f.name).exists())
    if not missing:
        return [], []
    shared = sorted(f.name for f in s0.iterdir() if f.is_file() and (t0 / f.name).is_file())
    s_types, t_types = patch_types(source), patch_types(target)
    added: List[str] = []
    problems: List[str] = []
    for field in missing:
        rc, internal = _fd([f"0/{field}", "-entry", "internalField", "-value", "-expand"], bashrc, source)
        internal = " ".join(internal.split())
        if rc != 0 or not internal.startswith("uniform"):
            problems.append(f"{field}: its initial value in the built case is not uniform, so it cannot be "
                            f"carried to another mesh")
            continue
        rc, dims = _fd([f"0/{field}", "-entry", "dimensions", "-value"], bashrc, source)
        cls = _class_of(source, field, bashrc) or "volScalarField"
        if rc != 0 or not dims.strip():
            problems.append(f"{field}: no dimensions entry")
            continue
        rc, s_patches = _fd([f"0/{field}", "-entry", "boundaryField", "-keywords"], bashrc, source)
        s_patches_l = s_patches.split() if rc == 0 else []
        # Reference fields: present in both cases, same class as this one first.
        refs = sorted(shared, key=lambda r: _class_of(source, r, bashrc) != cls)[:4]
        entries: List[str] = []
        unplaced: List[str] = []
        for patch, ptype in sorted(t_types.items()):
            chosen = None
            if ptype in ("empty", "cyclic", "cyclicAMI", "symmetry", "symmetryPlane", "wedge", "processor"):
                entries.append(f"    {patch}\n    {{\n        type {ptype};\n    }}")
                continue
            candidates = [q for q in s_patches_l if s_types.get(q) == ptype]
            for ref in refs:
                want = _bc_type(target, ref, patch, bashrc)
                if not want:
                    continue
                matches = [q for q in candidates if _bc_type(source, ref, q, bashrc) == want]
                if patch in matches:
                    chosen = patch
                elif matches:
                    chosen = matches[0]
                if chosen:
                    break
            if chosen is None and patch in candidates:
                chosen = patch
            if chosen is None:
                unplaced.append(patch)
                continue
            rc, bc = _fd([f"0/{field}", "-entry", f"boundaryField/{chosen}", "-value", "-expand"], bashrc, source)
            if rc != 0:
                unplaced.append(patch)
                continue
            if "nonuniform" in bc:
                # A per-face list belongs to the source mesh. Only an initial
                # guess (wall functions and the like carry one) may be replaced
                # by the uniform initial value; a prescribed profile may not.
                rc, bct = _fd([f"0/{field}", "-entry", f"boundaryField/{chosen}/type", "-value"], bashrc, source)
                if rc != 0 or bct.strip() in ("fixedValue", "timeVaryingMappedFixedValue", "uniformFixedValue"):
                    unplaced.append(patch)
                    continue
                kept = []
                for line in bc.strip().strip("{}").splitlines():
                    if "nonuniform" in line or line.strip().startswith(("(", ")")) or line.strip()[:1].isdigit() \
                            or line.strip()[:1] == "-":
                        continue
                    kept.append(line)
                bc = "{\n" + "\n".join(kept) + f"\n        value {internal};\n}}"
            entries.append(f"    {patch}\n    {bc.strip()}")
        if unplaced:
            problems.append(f"{field}: no boundary condition in the built case plays the part of patch(es) "
                            f"{', '.join(unplaced)}")
            continue
        text = (
            "FoamFile\n{\n    format ascii;\n    class " + cls + ";\n    object " + field + ";\n}\n\n"
            f"dimensions {dims.strip()};\n\ninternalField {internal};\n\nboundaryField\n{{\n"
            + "\n".join(entries) + "\n}\n"
        )
        try:
            (t0 / field).write_text(text)
        except OSError as exc:
            problems.append(f"{field}: could not write: {exc}")
            continue
        rc, _ = _fd([f"0/{field}", "-entry", "internalField", "-value"], bashrc, target)
        if rc != 0:
            (t0 / field).unlink(missing_ok=True)
            problems.append(f"{field}: the built file did not parse")
            continue
        added.append(field)
    return added, problems


# ---------------------------------------------------------------------------
# Solver and scheme settings for fields the evaluation case did not solve

_NUMERICS = {
    "system/fvSolution": ("solvers", "relaxationFactors"),
    "system/fvSchemes": ("divSchemes", "laplacianSchemes", "gradSchemes", "interpolationSchemes",
                         "snGradSchemes", "wallDist"),
}


def add_missing_numerics(source: Path, target: Path, bashrc: Optional[str] = None) -> List[str]:
    """Add to ``target``'s fvSolution/fvSchemes each entry ``source`` has under
    the sections that name fields (solvers, relaxationFactors, the *Schemes)
    and ``target`` lacks: a model solving nuTilda failed on all 32 closure
    cases with "keyword nuTilda is undefined" in fvSolution. Entries the
    target already has are never changed, so its own numerics stand.
    Returns "file:section/key" per entry added."""
    added: List[str] = []

    def keys(case: Path, rel: str, entry: str) -> Optional[List[str]]:
        rc, out = _fd([rel, "-entry", entry, "-keywords"], bashrc, case)
        return out.split() if rc == 0 else None

    def walk(rel: str, entry: str, depth: int) -> None:
        src_keys = keys(source, rel, entry)
        dst_keys = keys(target, rel, entry)
        if src_keys is None:
            return
        if dst_keys is None:
            if depth == 0:
                return  # a section the target does not have at all is not ours to add
            dst_keys = []
        for key in src_keys:
            path = f"{entry}/{key}"
            if key in dst_keys:
                # relaxationFactors { equations { ... } fields { ... } }: one level in.
                if depth == 0 and keys(source, rel, path) is not None and keys(target, rel, path) is not None \
                        and entry == "relaxationFactors":
                    walk(rel, path, depth + 1)
                continue
            rc, value = _fd([rel, "-entry", path, "-value", "-expand"], bashrc, source)
            value = value.strip()
            if rc != 0 or not value:
                continue
            rc, _ = _fd([rel, "-entry", path, "-add", value], bashrc, target)
            if rc == 0:
                added.append(f"{rel}:{path}")

    for rel, sections in _NUMERICS.items():
        if not (source / rel).is_file() or not (target / rel).is_file():
            continue
        for section in sections:
            walk(rel, section, 0)
    return added
