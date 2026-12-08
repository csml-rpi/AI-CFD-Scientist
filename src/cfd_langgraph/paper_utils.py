"""Utilities for LaTeX paper compilation and PDF generation."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional, Tuple


_TEX_BYTES = 16 * 1024 * 1024   # the most of one LaTeX file read in an exposed study


class TexFiles:
    """Which LaTeX files a paper's reader may take in through \\input and
    \\include, and how it reads them. In a study exposed to solver code
    nobody reviewed (cfd_langgraph.case_sandbox), a program there could
    write \\input{<a home-folder file>} into the paper, for the text to be
    read on the host and sent on to a reviewer: there only files in the
    paper's folder (with the study folder above it, when it is one) are
    read, each opened without following a link. Elsewhere, any file, as
    LaTeX would."""

    def __init__(self, tex: Path):
        from cfd_langgraph import case_sandbox

        folder = Path(os.path.abspath(tex)).parent
        self.root: Optional[Path] = None
        if case_sandbox.needed(folder):
            root = folder.resolve()
            if any(os.path.lexists(root.parent / n) for n in (case_sandbox.MARKER, "state.json",
                                                               "user_prompt.txt")):
                root = root.parent
            self.root = root

    def _real(self, path: Path) -> Optional[Path]:
        real = Path(os.path.realpath(path))
        return real if self.root is not None and self.root in real.parents else None

    def allowed(self, path: Path) -> bool:
        if self.root is None:
            return Path(path).is_file()
        real = self._real(path)
        return real is not None and real.is_file()

    def read(self, path: Path) -> str:
        if self.root is None:
            return Path(path).read_text(errors="replace")
        from cfd_langgraph.case_sandbox import open_inside

        real = self._real(path)
        if real is None:
            raise PermissionError(f"{path} lies outside {self.root}, the paper's folder")
        with open_inside(self.root, real) as handle:
            return handle.read(_TEX_BYTES).decode("utf-8", errors="replace")


def expand_tex_inputs(tex: Path, depth: int = 0, files: Optional[TexFiles] = None) -> str:
    """The LaTeX source with every \\input{...} and \\include{...} replaced by
    the file it names (relative to the file it is in; .tex added when the name
    has no suffix), so a paper split over files reads as one. Which files may
    be read in: TexFiles."""
    files = files or TexFiles(tex)
    try:
        text = files.read(tex)
    except OSError:
        if files.root is None:
            raise
        return ""
    if depth >= 5:
        return text
    out = []
    pos = 0
    while True:
        starts = [i for i in (text.find("\\input{", pos), text.find("\\include{", pos)) if i >= 0]
        if not starts:
            out.append(text[pos:])
            return "".join(out)
        start = min(starts)
        brace = text.index("{", start)
        end = text.find("}", brace)
        if end < 0:
            out.append(text[pos:])
            return "".join(out)
        target = Path(tex).parent / text[brace + 1:end].strip()
        if not target.suffix:
            target = target.with_suffix(".tex")
        out.append(text[pos:start])
        out.append(expand_tex_inputs(target, depth + 1, files) if files.allowed(target) else text[start:end + 1])
        pos = end + 1


def extract_pdflatex_errors(log_content: str, max_errors: int = 5) -> str:
    """
    Extract the key error messages from a pdflatex log for the reviewer.
    Returns a concise summary: "! ... Error:" lines and the "l.XXX" line references.
    """
    if not log_content or not log_content.strip():
        return "No log content available."
    lines = log_content.split("\n")
    errors: list[str] = []
    i = 0
    while i < len(lines) and len(errors) < max_errors:
        line = lines[i]
        # Match "! Package X Error: ..." or "! Undefined control sequence" etc.
        if line.strip().startswith("!"):
            err_block = [line.strip()]
            # Often the next line is "l.XXX" or "..." or "See the X package documentation"
            j = i + 1
            while j < len(lines) and j < i + 5:
                next_line = lines[j].strip()
                if next_line.startswith("l."):
                    err_block.append(next_line)
                    break
                if next_line and not next_line.startswith("!"):
                    err_block.append(next_line[:80])
                j += 1
            errors.append("\n  ".join(err_block))
            i = j if j < len(lines) else i + 1
        i += 1
    if not errors:
        # Fallback: return last 800 chars (often contains the fatal error)
        return "Key error not found in standard format. Last part of log:\n" + log_content.strip()[-800:]
    return "PRIMARY ERRORS (fix these first):\n\n" + "\n\n---\n\n".join(errors)


def _tex_search_env(paper_dir: Path) -> dict:
    """pdflatex's environment with the paper's folder and the run folder
    above it on its input search path, so a figure named relative to either
    is found wherever pdflatex runs from. The paper pipeline names its figures
    paper_figs/<name> (relative to the run folder) and compiles from the
    repository; every figure was missing and the reviewer scored the paper 0
    (shelf_demo_olaflow_20261011_1242)."""
    import os

    env = dict(os.environ)
    dirs = [str(Path(paper_dir).resolve()), str(Path(paper_dir).resolve().parent)]
    # Leading "." keeps the working folder first; the trailing ":" keeps TeX's defaults.
    env["TEXINPUTS"] = ".:" + ":".join(dirs) + ":" + env.get("TEXINPUTS", "")
    return env


def _tex_trees() -> list:
    """The TeX folders outside /usr that pdflatex reads (its formats in
    TEXMFSYSVAR, its configuration in TEXMFSYSCONFIG, TEXMFLOCAL), for a
    sandbox that otherwise holds only /usr; never one in the home folder."""
    import os

    home = Path.home().resolve()
    found = []
    for var in ("TEXMFSYSVAR", "TEXMFSYSCONFIG", "TEXMFLOCAL"):
        try:
            value = subprocess.run(["kpsewhich", "-var-value", var], capture_output=True, text=True,
                                   timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        for part in value.split(os.pathsep):
            folder = Path(part.lstrip("!")).resolve() if part.strip("!") else None
            if folder is not None and folder.is_dir() and folder != home and home not in folder.parents \
                    and folder not in home.parents and folder not in found:
                found.append(folder)
    return found


def _graphics_found(tex_path: Path, cwd: Path) -> int:
    """How many of the paper's \\includegraphics files exist from ``cwd``."""
    text = Path(tex_path).read_text(errors="replace")
    found = 0
    pos = text.find("\\includegraphics")
    while pos >= 0:
        start = text.find("{", pos)
        end = text.find("}", start)
        if start < 0 or end < 0:
            break
        name = text[start + 1:end].strip()
        target = Path(name) if Path(name).is_absolute() else Path(cwd) / name
        if any(c.is_file() for c in (target, target.with_name(target.name + ".png"))):
            found += 1
        pos = text.find("\\includegraphics", end)
    return found


def compile_tex_to_pdf(
    tex_path: Path,
    work_dir: Path | None = None,
    runs: int = 2,
) -> Tuple[bool, Path | None, str]:
    """
    Compile a .tex file to PDF using pdflatex.

    Args:
        tex_path: Path to the .tex file.
        work_dir: Working directory for pdflatex (for resolving \\includegraphics paths).
                  If None, uses tex_path.parent.
        runs: Number of pdflatex runs (2 for cross-references).

    Returns:
        (success, pdf_path, stderr_or_error)
        pdf_path is None if compilation failed.
    """
    tex_path = Path(tex_path).resolve()
    if not tex_path.is_file():
        return False, None, f"File not found: {tex_path}"

    out_dir = tex_path.parent
    cwd = Path(work_dir).resolve() if work_dir else out_dir
    # Where its figures are: a paper whose \includegraphics paths are relative
    # to its own folder ("../paper_figs/...") compiled from the repo root found
    # none of them, since LaTeX does not search for a path starting with ../
    # (nn_in_solver_demo_20261022_1129).
    if cwd != out_dir and _graphics_found(tex_path, out_dir) > _graphics_found(tex_path, cwd):
        cwd = out_dir

    # pdflatex -output-directory puts aux/log/pdf in out_dir
    # Run from cwd so \includegraphics paths (e.g. runs/...) are relative to cwd
    try:
        tex_arg = str(tex_path.relative_to(cwd)) if cwd in tex_path.parents or cwd == tex_path.parent else str(tex_path)
    except ValueError:
        tex_arg = str(tex_path)
    if cwd == out_dir:
        tex_arg = tex_path.name

    cmd = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={out_dir}",
        tex_arg,
    ]

    # A paper of a study exposed to solver code nobody reviewed may load what
    # a case's program left (a .sty beside a figure): pdflatex runs in the
    # sandbox of case_sandbox there, from the paper's folder, the only one it
    # may write, with no shell escape.
    from cfd_langgraph import case_sandbox

    boxed = case_sandbox.needed(out_dir, tex_path)
    tex_env = _tex_search_env(out_dir)
    err_parts: list[str] = []
    for _ in range(runs):
        # pdflatex echoes the source's bytes in its own encoding: a curly
        # apostrophe came back as 0xed, and decoding strictly ended a 52-min
        # paper run (shelf_demo_olaflow_20261011_1242).
        if boxed:
            proc = case_sandbox.run(
                ["env", f"TEXINPUTS={tex_env['TEXINPUTS']}", "pdflatex", "-no-shell-escape",
                 *cmd[1:-1], tex_path.name],
                cwd=out_dir, case=out_dir, records=False, ro=_tex_trees(), env=tex_env,
                capture_output=True, text=True, errors="replace", timeout=600,
            )
        else:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=600,
                env=tex_env,
            )
        if proc.returncode != 0:
            # pdflatex usually puts error details in stdout (log); include both for reviewer
            err_parts.append(proc.stdout or "")
            err_parts.append(proc.stderr or "")
            return False, None, "\n".join(err_parts).strip() or f"pdflatex exit {proc.returncode}"
        if proc.stderr:
            err_parts.append(proc.stderr)

    pdf_path = out_dir / tex_path.with_suffix(".pdf").name
    if pdf_path.is_file():
        return True, pdf_path, ""
    return False, None, "\n".join(err_parts).strip() or "PDF not produced"
