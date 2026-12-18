"""Model coefficients a case set that its solver did not use.

OpenFOAM reads a turbulence model's coefficients from one dictionary level and
adds any it does not find there, with their compiled-in defaults, at that same
level; with ``printCoeffs on`` the solver echoes the result to its log. A
coefficient the case put somewhere else is never read, and nothing fails.

kOmegaSSTLM in OpenFOAM 10 is the case that cost a study: it builds its SST
base without passing its own name (kOmegaSSTLM.C, constructor), so the base
looks for ``kOmegaSSTCoeffs``, finds none, and reads the RAS dictionary
itself. Every coefficient written under ``kOmegaSSTLMCoeffs`` -- or under the
Coeffs of a custom model derived from it -- is ignored, while the echoed
dictionary still shows the subdictionary with the case's values in it. On
sd7003lm_trial_1..3 most no-op candidates were this, and fitted "coefficients"
were scored on defaults (one fit gave 5.159 at all seven of its points).

The echo says what happened: the defaults the solver added sit beside the
``<model>Coeffs`` block, not inside it. A key the case set inside the block
and that also appears beside it with a different value was not used; the one
beside it was. This reads that from the log, with OpenFOAM's own dictionary
grammar (``key value;`` and ``name { ... }``), and reports nothing it cannot
show.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

Dict_ = Dict[str, Union[str, "Dict_"]]


def _tokens(text: str) -> List[str]:
    out: List[str] = []
    word: List[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c in "{};":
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


def _parse(tokens: List[str], i: int) -> Tuple[Dict_, int]:
    """One dictionary body from tokens[i] up to its closing brace."""
    d: Dict_ = {}
    while i < len(tokens) and tokens[i] != "}":
        key = tokens[i]
        i += 1
        if i < len(tokens) and tokens[i] == "{":
            sub, i = _parse(tokens, i + 1)
            d[key] = sub
            i += 1  # the closing brace
            continue
        value: List[str] = []
        while i < len(tokens) and tokens[i] not in (";", "{", "}"):
            value.append(tokens[i])
            i += 1
        if i < len(tokens) and tokens[i] == ";":
            i += 1
        d[key] = " ".join(value)
    return d, i


def echoed_model_dicts(log_text: str) -> List[Dict_]:
    """Every top-level ``RAS { ... }`` / ``LES { ... }`` block the solver echoed."""
    lines = log_text.splitlines()
    found: List[Dict_] = []
    for k, line in enumerate(lines):
        if line.strip() not in ("RAS", "LES") or line != line.lstrip():
            continue
        if k + 1 >= len(lines) or lines[k + 1].strip() != "{":
            continue
        depth, body = 0, []
        for later in lines[k + 1:]:
            body.append(later)
            depth += later.count("{") - later.count("}")
            if depth <= 0:
                break
        toks = _tokens("\n".join(body))
        if toks and toks[0] == "{":
            parsed, _ = _parse(toks, 1)
            found.append(parsed)
    return found


def _same(a: str, b: str) -> bool:
    try:
        return float(a) == float(b)
    except ValueError:
        return a.strip() == b.strip()


def ignored_coefficients(log_text: str) -> List[Dict[str, str]]:
    """Coefficients set inside ``<model>Coeffs`` that the solver ran without.

    Each entry names the coefficient, the value the case set, and the value the
    solver used (the one it added beside the block)."""
    out: List[Dict[str, str]] = []
    seen = set()
    for d in echoed_model_dicts(log_text):
        model = d.get("model")
        if not isinstance(model, str):
            continue
        block = d.get(model + "Coeffs")
        if not isinstance(block, dict):
            continue
        for key, set_value in block.items():
            used = d.get(key)
            if isinstance(set_value, str) and isinstance(used, str) and not _same(set_value, used):
                if (model, key) in seen:
                    continue
                seen.add((model, key))
                out.append({"model": model, "coefficient": key, "set": set_value, "used": used})
    return out


def solver_logs(case_dir: Path) -> List[Path]:
    """The case's logs that echo a turbulence model dictionary."""
    logs: List[Path] = []
    try:
        candidates = sorted(p for p in case_dir.iterdir() if p.is_file() and p.name.startswith("log"))
    except OSError:
        return logs
    for p in candidates:
        try:
            with p.open(errors="replace") as fh:
                head = fh.read(200_000)
        except OSError:
            continue
        if "turbulence model" in head and ("\nRAS\n" in head or "\nLES\n" in head):
            logs.append(p)
    return logs


def check_case(case_dir: Path) -> Optional[str]:
    """A sentence naming the ignored coefficients, or None when there are none."""
    hits: List[Dict[str, str]] = []
    where: Optional[Path] = None
    for log in solver_logs(case_dir):
        try:
            with log.open(errors="replace") as fh:
                found = ignored_coefficients(fh.read(200_000))
        except OSError:
            continue
        if found:
            hits, where = found, log
            break
    if not hits:
        return None
    model = hits[0]["model"]
    listed = ", ".join(f"{h['coefficient']} (set {h['set']}, ran with {h['used']})" for h in hits[:8])
    return (
        f"The solver did not use coefficients this case set in {model}Coeffs: {listed} -- "
        f"see the RAS/LES dictionary echoed in {where.name}, where the values it ran with "
        f"sit beside the {model}Coeffs block. {model} reads its coefficients from the "
        f"RAS dictionary itself (or from the Coeffs of the model it is built on), not "
        f"from {model}Coeffs; move them there and run again. Until then this score is "
        f"the defaults', not this candidate's.")


# ---------------------------------------------------------------------------
# The fix: put a case's model coefficients where its model will read them.

_MODEL_DICTS = ("RAS", "LES")


def _foam_dictionary(args: List[str], bashrc: Optional[str], cwd: Path) -> Tuple[int, str]:
    import shlex
    import subprocess

    cmd = "foamDictionary " + " ".join(shlex.quote(a) for a in args)
    if bashrc:
        cmd = f". {shlex.quote(bashrc)} >/dev/null 2>&1 && {cmd}"
    try:
        proc = subprocess.run(["bash", "-c", cmd], cwd=str(cwd), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return proc.returncode, proc.stdout


def mirror_model_coeffs(case_dir: Path, bashrc: Optional[str] = None) -> List[str]:
    """Copy every coefficient a case sets under ``<model>Coeffs`` to the other
    levels its model may read: the RAS/LES dictionary itself and any other
    ``*Coeffs`` block there (``kOmegaSSTCoeffs`` for a model built on SST).

    Only missing entries are added; a value already set at a level is never
    changed. A model that reads ``<model>Coeffs`` still reads the same values
    there, so this changes nothing for it; a model that reads the RAS level
    (kOmegaSSTLM and everything derived from it in OpenFOAM 10) now gets the
    values the case set instead of its compiled-in defaults. Returns one line
    per entry added, empty when nothing was needed or nothing could be read.
    Uses OpenFOAM's own foamDictionary to read and write the file."""
    added: List[str] = []
    for name in ("momentumTransport", "turbulenceProperties"):
        if (case_dir / "constant" / name).is_file():
            added += _mirror_in(case_dir, f"constant/{name}", bashrc)
    return added


def _mirror_in(case_dir: Path, rel: str, bashrc: Optional[str]) -> List[str]:
    added: List[str] = []
    for top in _MODEL_DICTS:
        model = ""
        for key in ("model", "RASModel", "LESModel"):
            rc, model = _foam_dictionary([rel, "-entry", f"{top}/{key}", "-value"], bashrc, case_dir)
            model = model.strip() if rc == 0 else ""
            if model:
                break
        if not model:
            continue
        block = f"{model}Coeffs"
        rc, top_keys = _foam_dictionary([rel, "-entry", top, "-keywords"], bashrc, case_dir)
        if rc != 0 or block not in top_keys.split():
            continue
        rc, keys = _foam_dictionary([rel, "-entry", f"{top}/{block}", "-keywords"], bashrc, case_dir)
        if rc != 0:
            continue
        levels = [top] + [f"{top}/{k}" for k in top_keys.split() if k.endswith("Coeffs") and k != block]
        for key in keys.split():
            rc, value = _foam_dictionary([rel, "-entry", f"{top}/{block}/{key}", "-value"], bashrc, case_dir)
            value = value.strip()
            if rc != 0 or not value or "\n" in value:
                continue  # a sub-dictionary or something foamDictionary cannot hand back as one value
            for level in levels:
                rc, have = _foam_dictionary([rel, "-entry", level, "-keywords"], bashrc, case_dir)
                if rc != 0 or key in have.split():
                    continue
                rc, _ = _foam_dictionary([rel, "-entry", f"{level}/{key}", "-add", value], bashrc, case_dir)
                if rc == 0:
                    added.append(f"{key} {value} -> {level}")
    return added


def case_dirs_under(root: Path, depth: int = 3) -> List[Path]:
    """Case folders (holding a turbulence dictionary) at most ``depth`` levels below root."""
    found: List[Path] = []
    frontier = [root]
    for _ in range(depth + 1):
        nxt: List[Path] = []
        for d in frontier:
            if (d / "constant" / "momentumTransport").is_file() \
                    or (d / "constant" / "turbulenceProperties").is_file():
                found.append(d)
            try:
                for c in d.iterdir():
                    if c.is_dir() and not c.name.startswith(("processor", ".", "postProcessing")) \
                            and not c.name[:1].isdigit():
                        nxt.append(c)
            except OSError:
                continue
        frontier = nxt
    return found


def main(argv: List[str]) -> int:
    """``python coeff_check.py <case_dir>``: mirror the case's coefficients and
    say on stderr what was added. Run by the solver wrapper before each launch
    (scripts/code_mod_agentic.py, _SOLVER_SHIM); never fails the launch."""
    import sys

    try:
        added = mirror_model_coeffs(Path(argv[0]) if argv else Path.cwd())
    except Exception:  # noqa: BLE001
        return 0
    if added:
        print("[cfd-scientist] constant/momentumTransport: copied coefficients set under the "
              "model's Coeffs block to the levels this OpenFOAM model reads them from, so the "
              "solver runs with them rather than its defaults: " + "; ".join(added),
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
