#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def bootstrap_paths() -> Path:
    root = Path(__file__).resolve().parent.parent
    foam_src = root / "Foam-Agent" / "src"
    lang_src = root / "src"
    if str(foam_src) not in sys.path:
        sys.path.insert(0, str(foam_src))
    if str(lang_src) not in sys.path:
        sys.path.insert(0, str(lang_src))
    return root


def _shown_script(code: str) -> str:
    bootstrap_paths()
    from cfd_langgraph.utils import shown_script

    return shown_script(code)


def _ensure_foam_marker(case_dir: Path) -> Path:
    marker = case_dir / f"{case_dir.name}.foam"
    if not marker.exists():
        marker.touch()
    return marker


def _openfoam_mesh_as_single_block(mesh: Any) -> Any:
    """Reduce MultiBlock / composite OpenFOAM output to a single DataSet if possible."""
    import pyvista as pv  # type: ignore

    if isinstance(mesh, pv.MultiBlock):
        try:
            combined = mesh.combine()
            if combined.n_cells > 0:
                return combined
        except Exception:
            pass
        for i in range(len(mesh.keys())):
            try:
                b = mesh[i]
                if b is not None and getattr(b, "n_cells", 0) > 0:
                    return b
            except Exception:
                continue
    return mesh


def _set_reader_latest_time(reader: Any) -> None:
    tv = getattr(reader, "time_values", None) or []
    try:
        vals = [float(t) for t in list(tv)]
    except Exception:
        vals = []
    if not vals:
        return
    latest = max(vals)
    try:
        reader.set_active_time_value(latest)
    except Exception:
        reader.set_active_time_value(tv[-1])


def _extract_from_pyvista_robust(case_dir: Path) -> Dict[str, Any]:
    """
    Deterministic QoIs from PyVista: latest timestep, centreline streamwise velocity sample,
    and volume |U| on mesh DoFs (diagnostic only).
    """
    out: Dict[str, Any] = {}
    try:
        import numpy as np  # type: ignore
        import pyvista as pv  # type: ignore
    except Exception:
        return out

    foam = _ensure_foam_marker(case_dir)
    try:
        reader = pv.OpenFOAMReader(str(foam))
        _set_reader_latest_time(reader)
        data = reader.read()
        mesh = _openfoam_mesh_as_single_block(data)
        if mesh is None:
            return out

        out["mesh_n_cells"] = int(getattr(mesh, "n_cells", 0))
        out["mesh_n_points"] = int(getattr(mesh, "n_points", 0))
        out["pyvista_time_used"] = float(getattr(reader, "active_time_value", 0.0) or 0.0)

        U = None
        if "U" in mesh.cell_data:
            U = mesh.cell_data["U"]
        elif "U" in mesh.point_data:
            U = mesh.point_data["U"]
        if U is not None:
            umag = np.linalg.norm(np.asarray(U), axis=1)
            out["Umag_mean"] = float(np.mean(umag))
            out["Umag_max"] = float(np.max(umag))

        # Wall quantities, straight off the boundary patches. These are ordinary
        # fields sitting in the same reader as U — a wall patch commonly carries
        # wallShearStress and yPlus — but this extractor only ever opened U, so
        # a study asking for a wall metric (Cf) got nothing and the mesh gate
        # silently judged convergence on centreline velocity instead.
        try:
            boundary = data["boundary"] if "boundary" in data.keys() else None
        except Exception:
            boundary = None
        if boundary is not None:
            for patch_name in list(boundary.keys()):
                try:
                    patch = boundary[patch_name]
                except Exception:
                    continue
                fields = getattr(patch, "cell_data", {}) or {}
                if "wallShearStress" not in fields:
                    continue
                wss = np.asarray(fields["wallShearStress"])
                if wss.ndim != 2 or wss.shape[1] < 1 or wss.size == 0:
                    continue
                tau_x = wss[:, 0]
                out[f"{patch_name}_wallShearStress_x_mean"] = float(np.mean(tau_x))
                out[f"{patch_name}_wallShearStress_x_min"] = float(np.min(tau_x))
                out[f"{patch_name}_wallShearStress_x_max"] = float(np.max(tau_x))
                # Cf needs the case's reference velocity, which is a property of
                # the study rather than of the mesh; the LLM extractor derives it.
                # What is deterministic here is the shear itself.
                if "yPlus" in fields:
                    yplus = np.asarray(fields["yPlus"]).ravel()
                    if yplus.size:
                        out[f"{patch_name}_yPlus_mean"] = float(np.mean(yplus))
                        out[f"{patch_name}_yPlus_max"] = float(np.max(yplus))

        b = mesh.bounds
        xmin, xmax, ymin, ymax, zmin, zmax = b
        cy = 0.5 * (ymin + ymax)
        cz = 0.5 * (zmin + zmax)
        p0 = [xmin, cy, cz]
        p1 = [xmax, cy, cz]
        try:
            line = mesh.sample_over_line(p0, p1, resolution=400)
            if line.n_points > 0 and "U" in line.point_data:
                Ul = np.asarray(line.point_data["U"])
                ux = Ul[:, 0] if Ul.ndim == 2 and Ul.shape[1] >= 1 else Ul.ravel()
                out["centreline_Ux_mean"] = float(np.mean(ux))
                out["centreline_Ux_max"] = float(np.max(ux))
                out["centreline_Ux_min"] = float(np.min(ux))
                idx = np.where(np.diff(np.sign(ux)) != 0)[0]
                if len(idx) > 0:
                    pts = np.asarray(line.points)
                    x = pts[:, 0]
                    i0 = int(idx[0])
                    x0, x1 = float(x[i0]), float(x[i0 + 1])
                    u0, u1 = float(ux[i0]), float(ux[i0 + 1])
                    if abs(u1 - u0) > 1e-20:
                        out["reattachment_length"] = float(x0 - u0 * (x1 - x0) / (u1 - u0))
        except Exception:
            pass
    except Exception:
        return {}
    return out


def _extract_from_sampleline(case_dir: Path) -> Dict[str, Any]:
    """Legacy: OpenFOAM postProcessing/sampleLine text files (optional)."""
    out: Dict[str, Any] = {}
    sroot = case_dir / "postProcessing" / "sampleLine"
    if not sroot.exists():
        return out
    time_dirs = sorted(
        [p for p in sroot.iterdir() if p.is_dir()],
        key=lambda p: float(p.name) if p.name.replace(".", "", 1).isdigit() else -1.0,
    )
    if not time_dirs:
        return out
    latest = time_dirs[-1]
    xy = latest / "channelCentreLine.xy"
    if not xy.is_file():
        return out
    try:
        import numpy as np  # type: ignore

        data = np.loadtxt(str(xy), comments="#")
        if getattr(data, "ndim", 0) == 1:
            data = data.reshape(1, -1)
        if data.shape[1] >= 2:
            ux = data[:, 1]
            out["centreline_Ux_mean"] = float(np.mean(ux))
            out["centreline_Ux_max"] = float(np.max(ux))
            out["centreline_Ux_min"] = float(np.min(ux))
            idx = np.where(np.diff(np.sign(ux)) != 0)[0]
            if len(idx) > 0 and data.shape[1] >= 1:
                x = data[:, 0]
                i0 = int(idx[0])
                x0, x1 = float(x[i0]), float(x[i0 + 1])
                u0, u1 = float(ux[i0]), float(ux[i0 + 1])
                if abs(u1 - u0) > 1e-15:
                    out["reattachment_length"] = float(x0 - u0 * (x1 - x0) / (u1 - u0))
    except Exception:
        pass
    return out


def _extract_from_wall_shear(case_dir: Path) -> Dict[str, Any]:
    """
    Generic postProcessing QoI extractor.
    Catalogues all postProcessing data files, asks the LLM to identify and compute
    key scalar metrics. Works for any QoI: wall shear, heat flux, drag, viscosity
    profile statistics, outlet flux, pressure drop, etc.
    """
    pp_dir = case_dir / "postProcessing"
    if not pp_dir.exists():
        return {}

    # Collect all data files (small enough to sample)
    file_samples: Dict[str, str] = {}
    for p in sorted(pp_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix in {".png", ".jpg", ".pdf"}:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")[:800]
            file_samples[str(p.relative_to(case_dir))] = txt
        except Exception:
            pass

    if not file_samples:
        return {}

    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from cfd_langgraph.llm.factory import create_langchain_llm
        from cfd_langgraph.config import get_settings
        from cfd_langgraph.utils import strip_json_fences

        sys_msg = (
            "You are a CFD post-processing expert. Given samples of postProcessing output files "
            "from an OpenFOAM case, extract the most physically meaningful scalar QoI statistics.\n"
            "Return a flat JSON object mapping descriptive snake_case keys to float values.\n"
            "Examples of keys: wall_shear_mean, wall_shear_max, heat_flux_mean, drag_coeff, "
            "pressure_drop, outlet_flux_mean, viscosity_rms, reattachment_length, y_plus_max.\n"
            "Only include keys you can actually compute from the data shown.\n"
            "Do NOT assume the QoI is wall shear stress — read the file contents and decide.\n"
            "Return ONLY raw JSON. No markdown. No commentary."
        )
        samples_text = json.dumps(file_samples, ensure_ascii=False)[:8000]
        user_msg = f"postProcessing file samples:\n{samples_text}"

        llm = create_langchain_llm(model=get_settings().model, temperature=0.0)
        raw = llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content=user_msg)])
        from cfd_langgraph.llm.reply import reply_text
        txt = strip_json_fences(reply_text(raw).strip())
        result = json.loads(txt)
        return {k: float(v) for k, v in result.items() if isinstance(v, (int, float))}
    except Exception:
        return {}


# Why the last llm_pyvista batch gave up. Kept so the caller can report it —
# a silent fallback to the deterministic extractor looks identical to success
# until a study-specific metric turns up missing several minutes later.
_LAST_BATCH_ERROR = ""


def _run_python_script_args(script_path: Path, args: List[str], cwd: Path,
                            timeout_s: int = 600, read: List[Path] = ()) -> tuple[int, str, str]:
    """``_run_python_script`` with arguments for the script."""
    from cfd_langgraph import case_sandbox

    try:
        proc = case_sandbox.run([sys.executable, str(Path(script_path).resolve()), *args], cwd=Path(cwd),
                                records=False, ro=list(read), see=case_sandbox.repo_ro(),
                                capture_output=True, text=True, timeout=timeout_s)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        return -1, "", f"timed out after {timeout_s}s: {exc}"


def _run_python_script(script_path: Path, cwd: Path, timeout_s: int = 600,
                       read: List[Path] = ()) -> tuple[int, str, str]:
    """Run a generated script. The path is resolved because ``cwd`` is usually
    the script's own directory: a relative path would be resolved against it a
    second time and doubled, which no file matches. In a study exposed to
    solver code nobody reviewed, it runs in the sandbox (case_sandbox) with
    ``cwd`` writable and ``read`` (the cases) and the repository readable."""
    from cfd_langgraph import case_sandbox

    script_path = Path(script_path).resolve()
    try:
        proc = case_sandbox.run(
            [sys.executable, str(script_path)],
            cwd=Path(cwd), records=False, ro=list(read), see=case_sandbox.repo_ro(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except Exception as e:
        return -1, "", str(e)


def _install_case_loader(work_dir: Path) -> None:
    """Put the case loader beside the generated script so it can import it.

    The extractor is a generated script run as a subprocess, so only its own
    directory is on sys.path. Without this it writes its own OpenFOAM reader
    and gets the API wrong.
    """
    try:
        from cfd_langgraph.foam_load import install_beside

        install_beside(work_dir)
    except Exception as exc:  # noqa: BLE001 -- the script can still try its own way
        print(f"[analyze] could not install the case loader: {type(exc).__name__}: {exc}",
              file=sys.stderr)


def _llm_pyvista_batch_qoi(
    case_paths: List[Path],
    metrics: List[str],
    model: str,
    work_dir: Path,
    max_retries: int = 4,
    metric_hints: Optional[List[Dict[str, Any]]] = None,
    script_cache: Optional[Path] = None,
    prior_failure: str = "",
) -> Dict[str, Dict[str, Any]]:
    """
    Ask an LLM to write one PyVista script that loads all cases, samples fields, and writes QoIs to JSON.
    Returns map case_path_resolved_str -> qoi dict.

    ``script_cache``: a script that already measured these metrics on other
    cases. It is run first on these cases (it reads its case list from the
    input file given as its first argument); only if it does not produce every
    metric is a new script written, and a script that does is saved there.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    from cfd_langgraph.llm.factory import create_langchain_llm
    from cfd_langgraph.utils import strip_json_fences

    # Absolute, because the script is executed with cwd set to this directory.
    # A relative work_dir makes `python <relative script path>` resolve against
    # that same directory and doubles it —
    #   <work_dir>/<work_dir>/qoi_batch_script.py — which no file matches.
    # This is the identical mistake already fixed in
    # `agents/analysis_agent.py`; it existed in two places and only one was
    # repaired. It hid for four mesh-gate runs because every direct test used
    # an absolute --output under /tmp and so never doubled, while the gate
    # passes a repo-relative path and always did.
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_json = work_dir / "qoi_batch_out.json"
    script_path = work_dir / "qoi_batch_script.py"
    case_strs = [str(p.resolve()) for p in case_paths]
    out_json_path_str = str(out_json.resolve())
    # The script is executed with cwd=work_dir (see the doubled-path note
    # above), so a repo-relative path written into a metric definition — which
    # is how every study names its reference data, e.g.
    # "starter_lid_driven_cavity/reference_data/ghia1982_u_vertical_centreline.csv"
    # — cannot be opened as written. Handing the root over explicitly is what
    # lets the script join it. Measured on qwen_27b_nothink cavity r1/r3/r4:
    # all three died with "Reference data not found" while the file was on
    # disk the whole time, one directory join away.
    repo_root_str = str(Path(__file__).resolve().parent.parent)

    foam_markers: Dict[str, str] = {}
    for cp in case_paths:
        marker = _ensure_foam_marker(cp.resolve())
        foam_markers[str(cp.resolve())] = str(marker)

    llm = create_langchain_llm(model=model, temperature=0.0)

    system_prompt = (
        "You write a single self-contained Python script for PyVista-based OpenFOAM QoI extraction.\n"
        "Rules:\n"
        "- Use only: pathlib, json, numpy, pyvista (as pv). No network.\n"
        "- For EACH case directory in CASE_DIRS, the .foam marker file has already been created; "
        "use the marker path from FOAM_MARKERS dict. Load via pv.OpenFOAMReader(marker_path). "
        "Select the **latest** simulation time (max of time_values; set_active_time_value).\n"
        "- **Mesh convergence / cross-case comparison:** Extract every requested QoI from that **final "
        "timestep only** — do not loop over or average intermediate write times. For each case use its own "
        "latest time; record it in `pyvista_time_used` for audit.\n"
        "\n"
        "SIMULATION DATA COMES FROM THE MESH. Read the case with PyVista and take every simulated "
        "quantity from the loaded data — not from OpenFOAM's postProcessing/ text files and not from "
        "log files; you do not need them.\n"
        "You MAY read files the metric definition below explicitly names — a reference/DNS data file, "
        "or a case dictionary holding a constant. Read those with "
        "numpy/pathlib. What you must not do is invent a value for a constant the definition tells "
        "you where to find.\n"
        "RESOLVE EVERY NAMED FILE AGAINST REPO_ROOT. A metric definition names data files the way the "
        "study writes them — repo-relative, e.g. `starter_x/reference_data/ref.csv`. This script does "
        "NOT run from the repository root, so opening that path as written raises FileNotFoundError and "
        "the metric is lost. Build it as `REPO_ROOT / <path as written>` whenever the path is not "
        "already absolute. If it is still missing, try the same relative path under each case directory "
        "and its parents before giving up, and if you do give up put the ABSOLUTE paths you tried into "
        "'<metric>__why_null' — 'reference data not found' without a path is not a usable report.\n"
        "A case dictionary named by the definition may also sit under a different name than the one the "
        "definition uses, because OpenFOAM renamed several of them between versions — transport and "
        "thermophysical properties are the common ones, and a case written for one version names them the "
        "other way. List `constant/` and match by content rather than by the exact filename, and only "
        "conclude a constant is absent after looking at what is actually there.\n"
        "\n"
        "WHAT THE READER GIVES YOU. reader.read() returns a MultiBlock, typically with an 'internalMesh' "
        "block and a 'boundary' block:\n"
        "  data['internalMesh']            -> volume fields, e.g. U, p, nut, nuTilda\n"
        "  data['boundary']                -> a MultiBlock of patches, addressable BY NAME\n"
        "  list(data['boundary'].keys())   -> e.g. ['inlet','outlet','topWall','bottomWall','defaultFaces']\n"
        "  data['boundary']['bottomWall']  -> that patch, carrying its own cell_data\n"
        "Wall quantities are ORDINARY FIELDS on the patch, not something to approximate: a wall patch "
        "commonly exposes wallShearStress, yPlus, U, p, nut alongside each other. Inspect "
        "`sorted(patch.cell_data.keys())` and use what is there. Patch face coordinates come from "
        "`patch.cell_centers().points`.\n"
        "\n"
        "THE REQUESTED METRICS ARE THE JOB. You are given METRICS — the exact quantities this study is "
        "judged on. Produce every one of them. They are not a menu and not examples; a study that asked "
        "for a metric cannot proceed on a different one. Derive them from the fields above, including "
        "standard definitions, for example a skin-friction coefficient from wall shear stress and the "
        "case's reference velocity (Cf = -2 * wallShearStress_x / Ub**2, with Ub read from the case's "
        "own dictionaries or its documented value — never assumed to be 1). Emit a scalar per case, computed "
        "from that field, exactly as the metric definition says. Where a definition leaves open how "
        "many values become one number, choose a way that cannot cancel and cannot come out near zero: "
        "values of opposite sign must not offset each other.\n"
        "HELPER MODULE. foam_load.py is saved next to this script; import it with no path setup. "
        "`from foam_load import load_case, load_patches, wall_shear, molecular_viscosity, sample_points, sample_line, main_reverse_flow_region`. "
        "sample_points(case_dir, points) -> {field name: array with one row per point, 'inside': bool per "
        "point} -- the value AT each (x, y, z) point, always an array even for one point: "
        "s = sample_points(case_dir, [[x, y, z]]); s['U'][0] is (Ux, Uy, Uz) there and float(s['p'][0]) "
        "is p there. sample_line(case_dir, start, end, n=200) -> the same at n points along a line, plus "
        "'position' and 'distance'. Use these for any value at a point, "
        "along a line or on a profile; never mesh.interpolate, which is a kernel average over a radius "
        "and returns nearly the same number everywhere. "
        "load_case(case_dir, time=None) -> the internal mesh at the latest solved time (fields enabled); "
        "load_patches(case_dir) -> {patch name: patch mesh}; molecular_viscosity(case_dir) -> nu from the "
        "case's own dictionary; wall_shear(case_dir, velocity='U') -> {wall patch name: patch mesh with "
        "cell_data 'wallShearStress'} in OpenFOAM's sign convention, taken from the case when it wrote the "
        "field and computed from U, nu and nut when it did not (velocity='UMean' for the time-averaged "
        "stress when UMean exists).\n"
        "SEPARATION, REATTACHMENT AND RECIRCULATION LENGTH COME FROM main_reverse_flow_region. "
        "main_reverse_flow_region(position, shear, min_fraction=0.05) -> {'start', 'end', 'length', 'regions'}: "
        "pass the positions along the wall (x or arc length) and the signed tangential wall shear there, "
        "positive where the near-wall flow moves downstream (you choose the wall, the part of it, and the "
        "direction); it returns the ends of the main reversed region, short secondary patches merged or "
        "dropped. Use it for EVERY separation point, reattachment point or recirculation length; never "
        "take the first sign change of the shear, which jumps between short patches as the mesh is refined.\n"
        "A QUANTITY THE CASE DID NOT WRITE BUT CAN BE DERIVED IS NOT MISSING. Derive it from the fields "
        "that are there: vorticity and any gradient with mesh.compute_derivative; wall shear stress from "
        "the wall-normal gradient of the tangential velocity between the wall face and the adjacent cell "
        "centre, times the effective viscosity (the molecular viscosity from the case's transport dictionary "
        "plus nut where the case has it); a force or force coefficient by integrating pressure and wall "
        "shear over the patch faces (face normals from patch.compute_normals, areas from "
        "patch.compute_cell_sizes). Say in a comment which fields you derived it from.\n"
        "Return null for a requested metric ONLY if the underlying field genuinely does not exist in the "
        "case and cannot be derived from those that do. In that case also add a key '<metric>__why_null' with a one-line reason naming what you "
        "looked for and which patches/fields you found — a bare null with no explanation is a defect.\n"
        "DISTINGUISH THE FAILURE MODES in '<metric>__why_null'. 'Reference data not found' must mean the "
        "FILE is absent, and must list the absolute paths tried. If the file opened but you could not "
        "locate a column or row inside it, say so and LIST THE COLUMN NAMES THE FILE ACTUALLY HAS — "
        "reporting a present file as missing sends the reader hunting for the wrong bug.\n"
        "READ THE REFERENCE TABLE'S HEADER BEFORE ASSUMING ITS SHAPE. A reference table often carries one "
        "column per flow condition, with the condition encoded in the column name, rather than one column "
        "per quantity: the coordinate column plus several value columns that differ only by the condition "
        "they were measured at. Inspect the header, then select the column matching THIS case's own "
        "condition — read that condition from the case itself (its dictionaries and the metric definition), "
        "not from the column order. Never assume a bare quantity name exists as a column, and never take "
        "the first value column because it parsed. If the definition spans several conditions, emit the "
        "metric for the condition this case was run at.\n"
        "\n"
        "- Also report `mesh_n_cells` and `mesh_n_points` for every case.\n"
        "- read() and combine MultiBlock meshes when needed (mesh.combine() or first non-empty block).\n"
        "- At the end, write ONLY valid JSON to OUT_JSON path with schema:\n"
        '  {"results": [{"case": "<exact path string from CASE_DIRS>", "qoi": {str->number}} ... ]}\n'
        "- use float values; every listed case must appear exactly once in results, same string as in CASE_DIRS.\n"
        "- Exit with status 0 on success; on failure write {\"error\": \"...\"} to OUT_JSON and sys.exit(1).\n"
        "Output ONLY raw Python. No markdown fences. First non-empty line must be an import.\n"
    )

    # The study's own definition of each metric, decided once and carried here
    # so the script never re-derives it. Two runs of this extractor on the same
    # case produced Cf = -2.755e-04 and -3.939e-07 — the second having quietly
    # used Ub = 1.0 instead of the case's 0.028, a factor of 1276.
    hint_block = ""
    if metric_hints:
        lines = "".join(
            f"  {h.get('name')}: {h.get('computation_hint') or h.get('description') or ''}\n"
            for h in metric_hints
        )
        hint_block = (
            "\nHOW EACH METRIC IS DEFINED FOR THIS STUDY — follow exactly, do not re-derive, "
            "do not substitute a default for any constant:\n" + lines + "\n"
        )

    global _LAST_BATCH_ERROR
    last_err = ""
    last_script = ""
    best: Dict[str, Dict[str, Any]] = {}
    best_count = -1

    def _parse(payload: Any) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for item in (payload.get("results") if isinstance(payload, dict) else None) or []:
            if not isinstance(item, dict) or not isinstance(item.get("qoi"), dict):
                continue
            q = {}
            for k, v in item["qoi"].items():
                if isinstance(v, (int, float)) and not (isinstance(v, float) and v != v):
                    q[str(k)] = float(v)
                elif str(k).endswith("__why_null") and str(v).strip():
                    q[str(k)] = str(v)[:500]
            out[str(Path(str(item.get("case", ""))).resolve())] = q
        return out

    def _complete(qm: Dict[str, Dict[str, Any]]) -> bool:
        return all(c in qm for c in case_strs) and all(
            isinstance(qm[c].get(m), (int, float)) for m in metrics for c in case_strs)

    # The same metrics on the next mesh level are the same computation: run
    # the script that already measured them before asking for a new one.
    if script_cache is not None and Path(script_cache).is_file():
        cached = Path(script_cache).read_text(encoding="utf-8", errors="ignore")
        inputs = work_dir / "qoi_batch_inputs.json"
        inputs.write_text(json.dumps({"case_dirs": case_strs, "foam_markers": foam_markers,
                                      "out_json": out_json_path_str}))
        _install_case_loader(work_dir)
        script_path.write_text(cached, encoding="utf-8")
        if out_json.exists():
            out_json.unlink()
        # The cache counts as an input: a script cached by a study exposed to
        # solver code nobody reviewed runs sandboxed wherever it is reused.
        rc, out, err = _run_python_script_args(script_path, [str(inputs)], cwd=work_dir, timeout_s=900,
                                               read=[*(Path(c) for c in case_strs), Path(script_cache)])
        try:
            qm = _parse(json.loads(out_json.read_text(encoding="utf-8"))) if out_json.is_file() else {}
        except Exception:
            qm = {}
        if rc == 0 and _complete(qm):
            print(f"[analyze] reused {script_cache} for these cases; no new script written", file=sys.stderr)
            return qm
        last_script = cached
        last_err = (f"The script below measured these metrics on earlier cases but did not produce all "
                    f"of them on these (rc={rc}). STDERR:\n{err[-3000:]}")

    if prior_failure and not last_err:
        last_err = prior_failure
    for attempt in range(1, max_retries + 1):
        user_prompt = (
            "Implement one Python script that extracts QoIs for every OpenFOAM case listed below.\n"
            f"CASE_DIRS = {case_strs!r}\n"
            f"FOAM_MARKERS = {foam_markers!r}\n"
            f"REQUESTED_METRIC_NAMES = {metrics!r}\n"
            f"REPO_ROOT = pathlib.Path({repo_root_str!r})\n"
            f"{hint_block}"
            f"OUT_JSON = pathlib.Path({out_json_path_str!r})\n\n"
            "Start from `import json, pathlib`, `import numpy as np`, `import pyvista as pv`.\n"
            "Iterate over CASE_DIRS; for each, load via pv.OpenFOAMReader(FOAM_MARKERS[case_dir]) or the "
            "foam_load helpers described above.\n"
            "The .foam markers already exist — do NOT touch/create them.\n"
            "The script must be reusable on other cases: right after the constants above, add\n"
            "    import sys\n"
            "    if len(sys.argv) > 1:\n"
            "        _inp = json.loads(pathlib.Path(sys.argv[1]).read_text())\n"
            "        CASE_DIRS = _inp['case_dirs']; FOAM_MARKERS = _inp['foam_markers']\n"
            "        OUT_JSON = pathlib.Path(_inp['out_json'])\n"
            "and use only CASE_DIRS, FOAM_MARKERS and OUT_JSON from then on.\n\n"
            f"Previous error:\n{last_err or '(none)'}\n\n"
            f"Previous script (for repair):\n{_shown_script(last_script) if last_script else '(none)'}\n"
        )
        try:
            resp = llm.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            from cfd_langgraph.llm.reply import reply_text
            script_text = reply_text(resp)
        except Exception as e:
            last_err = f"LLM invoke failed: {e}"
            time.sleep(min(2.0, 0.5 * attempt))
            continue
        # A reply cut off at the output limit is an incomplete script that may
        # still run and exit 0 having written nothing. Say so, or the next
        # attempt repairs the wrong thing: on qwen_retest_20261005/cavity_r9
        # one script degenerated into a repeated comment block until the limit.
        finish = str((getattr(resp, "response_metadata", None) or {}).get("finish_reason") or "").lower()
        if finish in ("length", "max_tokens"):
            last_err = ("Your previous reply was cut off at the output limit before the script "
                        "ended, so it was not run. Write a shorter, complete script: no repeated "
                        "comment blocks, no long explanations.")
            last_script = script_text[:4000]
            continue

        script_text = strip_json_fences(script_text.strip())
        lines = script_text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            script_text = "\n".join(lines[1:])
        lines = script_text.lstrip().splitlines()
        if lines and lines[0].strip().lower() in {"python", "bash", "sh"}:
            script_text = "\n".join(lines[1:])

        _install_case_loader(work_dir)
        from cfd_langgraph import case_sandbox

        if case_sandbox.needed(work_dir, *[Path(c) for c in case_strs]):
            # Never written through a link a sandboxed program left.
            case_sandbox.write_text(case_sandbox.unlinked(script_path), script_text)
        else:
            script_path.write_text(script_text, encoding="utf-8")
        if out_json.exists():
            try:
                out_json.unlink()
            except Exception:
                pass

        rc, out, err = _run_python_script(script_path, cwd=work_dir, timeout_s=900,
                                          read=[Path(c) for c in case_strs])
        if rc != 0 or not out_json.is_file():
            last_err = f"rc={rc}\nSTDOUT:\n{out[-4000:]}\nSTDERR:\n{err[-4000:]}"
            last_script = script_text
            time.sleep(min(2.0, 0.5 * attempt))
            continue

        try:
            payload = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception as e:
            last_err = f"Invalid JSON in OUT_JSON: {e}"
            last_script = script_text
            continue

        if "error" in payload and payload["error"]:
            last_err = str(payload["error"])
            last_script = script_text
            continue

        results = payload.get("results")
        if not isinstance(results, list):
            last_err = "results not a list"
            last_script = script_text
            continue

        qmap: Dict[str, Dict[str, Any]] = {}
        case_errors: Dict[str, str] = {}
        for item in results:
            if not isinstance(item, dict):
                continue
            c = str(item.get("case", "")).strip()
            qoi = item.get("qoi")
            if not c or not isinstance(qoi, dict):
                continue
            # A script that catches its own exception per case reports it here;
            # dropping it left the retries with "it reported []" and no cause.
            if isinstance(qoi.get("error"), str) and qoi["error"].strip():
                case_errors[Path(c).name] = qoi["error"].strip()[:500]
            qclean: Dict[str, Any] = {}
            for k, v in qoi.items():
                if v is None:
                    continue
                if isinstance(v, (int, float)) and not (isinstance(v, float) and (v != v)):
                    qclean[str(k)] = float(v) if isinstance(v, int) else v
                elif str(k).endswith("__why_null") and str(v).strip():
                    # The extractor is told, in the prompt above, to report why
                    # a metric came back empty in "<metric>__why_null". Keeping
                    # only numeric values deleted exactly that sentence, so the
                    # one instruction whose whole purpose is to explain a
                    # failure could never survive to be read: the caller saw
                    # an absent metric and no cause, which looks identical to
                    # every other reason a metric can be missing.
                    qclean[str(k)] = str(v)[:500]
            qmap[str(Path(c).resolve())] = qclean

        if len(qmap) < len(case_strs):
            missing = [c for c in case_strs if c not in qmap]
            last_err = f"Missing cases in LLM output: {missing}"
            last_script = script_text
            continue

        # Every case answered is not the same as the job done. The only test
        # here used to be that no case was missing, so a script that reported
        # only mesh statistics counted as success and returned on the first
        # attempt -- the retries below, which already carry the previous error
        # and the previous script, were never reached even when the first
        # attempt had said plainly why it produced nothing.
        produced = [
            m for m in metrics
            if all(isinstance(qmap[c].get(m), (int, float)) for c in case_strs)
        ]
        if len(produced) > best_count:
            best, best_count = qmap, len(produced)
        missing = [m for m in metrics if m not in produced]
        if not missing and script_cache is not None and "sys.argv" in script_text:
            try:
                Path(script_cache).parent.mkdir(parents=True, exist_ok=True)
                Path(script_cache).write_text(script_text, encoding="utf-8")
            except OSError:
                pass
        if missing and attempt < max_retries:
            reasons = sorted({
                f"{m}: {qmap[c][f'{m}__why_null']}"
                for m in metrics for c in case_strs
                if isinstance(qmap[c].get(f"{m}__why_null"), str)
            })
            reasons = [r for r in reasons if r.split(":", 1)[0] in missing]
            last_err = (
                f"The script ran but did not produce {missing} of REQUESTED_METRIC_NAMES {metrics} on "
                f"every case. It reported {sorted(set().union(*(set(qmap[c]) for c in case_strs)))}."
                + ("\nIts own reason for each:\n  " + "\n  ".join(reasons) if reasons else "")
                + ("\nThe error it caught on each case:\n  "
                   + "\n  ".join(f"{name}: {err}" for name, err in sorted(case_errors.items()))
                   if case_errors else "")
                + "\nFix that cause. If a reference file is not where you looked, or its columns "
                "are not what you assumed, open it and read its header before writing the script "
                "again. Do not substitute a different quantity."
            )
            last_script = script_text
            continue

        return best

    if best:
        return best
    _LAST_BATCH_ERROR = last_err or "(no error recorded)"
    return {}


# The harness's own records of a case, not its results.
_RECORD_SKIP = {"run_result.json", "setup_check.json", "decision.json", "failure.json", "figures.json",
                ".foamagent_state.json", ".case_scripts.json", "mesh_assessment.json"}


# Words a key may carry after a metric's name: its unit (drag_per_span_N_per_m).
_UNIT_WORDS = {"n", "m", "per", "w", "pa", "s", "kg", "k", "j", "mm", "cm", "m2", "m3", "s2", "nd",
               "nondim", "dimensionless", "pct", "percent", "deg", "rad", "kpa", "mpa", "kw", "mw"}


def _metrics_from_records(case_dir: Path, metrics: List[str], max_bytes: int = 2_000_000) -> Dict[str, Any]:
    """The requested metrics as the case's own result files give them: every
    numeric value in its JSON records (up to three folders down, not in
    processor or time folders) whose key is the metric's name, or the name
    followed by a unit (Cd, drag_per_span_N_per_m). Without this the analysis
    read only PyVista's mesh statistics and missed a hyStrath study's drag,
    heat and Cd, which each case had written (shelf_demo_hystrath_20261022_1030)."""
    def norm(text: str) -> str:
        return "".join(ch for ch in str(text).lower() if ch.isalnum())

    wanted = {norm(m): m for m in metrics if norm(m)}
    own = Path(case_dir).name.lower()
    found: Dict[str, List[float]] = {}
    sources: Dict[str, List[str]] = {}

    def walk(node: Any, path: str, source: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{path}.{key}" if path else str(key), source)
        elif isinstance(node, list):
            return
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            segments = [seg.lower() for seg in path.split(".")]
            # Another case's value or a comparison of two, not this case's own.
            if any(word in seg for seg in segments[:-1] + [segments[-1]]
                   for word in ("comparison", "reference", "difference", "delta", "error")):
                return
            if any(seg.startswith("case_") and seg != own for seg in segments):
                return
            last = str(path.rsplit(".", 1)[-1])
            for key, metric in wanted.items():
                rest = last[len(metric):] if last.lower().startswith(metric.lower()) else None
                unit_only = (rest is not None and rest.startswith("_")
                             and all(tok.lower() in _UNIT_WORDS for tok in rest.strip("_").split("_")))
                if norm(last) == key or unit_only:
                    if float(node) not in found.setdefault(metric, []):
                        found[metric].append(float(node))
                        sources.setdefault(metric, []).append(f"{source}:{path}")

    # Newest first: a case can hold an earlier run's or an earlier script's
    # record of the same quantity, and the current one should lead.
    def mtime(f: Path) -> float:
        try:
            return f.stat().st_mtime
        except OSError:
            return 0.0

    for f in sorted(Path(case_dir).rglob("*.json"), key=mtime, reverse=True):
        rel = f.relative_to(case_dir)
        if (len(rel.parts) > 4 or f.name in _RECORD_SKIP or f.name.startswith(".")
                or any(part.startswith("processor") for part in rel.parts)
                or any(part.replace(".", "", 1).replace("e-", "", 1).isdigit() for part in rel.parts[:-1])):
            continue
        try:
            if f.stat().st_size > max_bytes:
                continue
            walk(json.loads(f.read_text(errors="ignore")), "", str(rel))
        except (OSError, ValueError):
            continue
    return {"metrics": found, "metric_sources": sources}


def extract_metrics(
    case_dir: Path,
    metrics: List[str],
    *,
    qoi_source: str = "pyvista",
    precomputed_qoi: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    qoi_source:
      - pyvista: PyVista robust only (no postProcessing parsing).
      - llm_pyvista: use precomputed_qoi from batch LLM run (must be provided for that case).
      - legacy: old path (PyVista weak + postProcessing grep + sampleLine/wallShear).
    """
    data: Dict[str, Any] = {
        "case": str(case_dir),
        "metrics": {},
        "post_files": [],
        "qoi": {},
        "analysis_source": qoi_source,
    }

    if qoi_source == "llm_pyvista" and precomputed_qoi is not None:
        merged = dict(_extract_from_pyvista_robust(case_dir))
        merged.update(precomputed_qoi)
        data["qoi"] = merged
        data["analysis_source"] = "llm_pyvista"
        records = _metrics_from_records(case_dir, metrics)
        if records["metrics"]:
            data["metrics"].update(records["metrics"])
            data["metric_sources"] = records["metric_sources"]
        return data

    if qoi_source == "legacy":
        data["qoi"].update(_extract_from_pyvista_robust(case_dir))
        post_dir = case_dir / "postProcessing"
        if post_dir.exists():
            for f in post_dir.rglob("*"):
                if f.is_file():
                    data["post_files"].append(str(f))
        data["qoi"].update(_extract_from_sampleline(case_dir))
        # LLM-driven: scans all postProcessing output, extracts any scalar QoIs it finds
        pp_qoi = _extract_from_wall_shear(case_dir)
        data["qoi"].update(pp_qoi)
        # Promote any extracted QoIs that match requested metrics
        for m in metrics:
            for key, val in pp_qoi.items():
                if m.lower().replace("_", "") in key.lower().replace("_", ""):
                    data["metrics"].setdefault(m, []).append(float(val))
        data["analysis_source"] = "legacy"
        return data

    data["qoi"].update(_extract_from_pyvista_robust(case_dir))
    data["analysis_source"] = "pyvista"
    records = _metrics_from_records(case_dir, metrics)
    if records["metrics"]:
        data["metrics"].update(records["metrics"])
        data["metric_sources"] = records["metric_sources"]
    return data


def main() -> int:
    bootstrap_paths()
    parser = argparse.ArgumentParser(description="Analyze multiple CFD cases.")
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--metrics", type=str, default="Cd,Cl,y_plus")
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--benchmark-data", type=str, default="")
    parser.add_argument("--reference-manifest", type=str, default="",
                        help="Path to reference_data_manifest.json; CSV/tabular reference files are read and included in benchmark context.")
    parser.add_argument("--topic", type=str, default="")
    parser.add_argument("--measure-only", action="store_true",
                        help="write the measured quantities and stop: no cross-case write-up")
    parser.add_argument("--prior-failure", type=str, default="",
                        help="What an earlier script for these metrics got wrong; the new one starts from it.")
    parser.add_argument("--script-cache", type=str, default="",
                        help="reuse/save the extraction script here (same metrics, other cases)")
    parser.add_argument(
        "--cross-objectives-json",
        type=str,
        default="",
        help="Optional analysis plan JSON containing cross_case_objectives.",
    )
    parser.add_argument(
        "--qoi-source",
        choices=["pyvista", "llm_pyvista", "legacy"],
        default="pyvista",
        help="pyvista=robust OpenFOAM reader only; llm_pyvista=LLM-written PyVista batch script; legacy=old postProcessing path.",
    )
    parser.add_argument(
        "--metric-spec",
        default="",
        help="JSON file of study metric specs (name + computation_hint). Carried verbatim into "
             "the extractor prompt so constants are never re-derived.",
    )
    args = parser.parse_args()

    from cfd_langgraph.agents.analysis_agent import AnalysisAgent
    from cfd_langgraph.config import get_settings

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resolved = [Path(c).resolve() for c in args.cases]
    llm_map: Dict[str, Dict[str, Any]] = {}
    if args.qoi_source == "llm_pyvista":
        work_dir = out_path.parent / f".qoi_llm_{out_path.stem}"
        hints = None
        if args.metric_spec:
            try:
                hints = json.loads(Path(args.metric_spec).read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[analyze] could not read --metric-spec: {exc}", file=sys.stderr)
        llm_map = _llm_pyvista_batch_qoi(
            resolved, metrics, get_settings().model, work_dir, metric_hints=hints,
            script_cache=Path(args.script_cache) if args.script_cache else None,
            prior_failure=args.prior_failure,
        )
        if not llm_map:
            print(
                "[analyze] llm_pyvista batch failed after all attempts; falling back to the "
                "deterministic pyvista extractor, which cannot compute study-specific metrics. "
                f"Last error:\n{_LAST_BATCH_ERROR[:1500]}",
                file=sys.stderr,
            )

    raw: List[Dict[str, Any]] = []
    for p in resolved:
        key = str(p)
        if args.qoi_source == "llm_pyvista" and key in llm_map:
            raw.append(
                extract_metrics(
                    p,
                    metrics,
                    qoi_source="llm_pyvista",
                    precomputed_qoi=llm_map[key],
                )
            )
        elif args.qoi_source == "llm_pyvista":
            raw.append(extract_metrics(p, metrics, qoi_source="pyvista"))
        else:
            raw.append(extract_metrics(p, metrics, qoi_source=args.qoi_source))

    benchmark = {}
    if args.benchmark_data:
        bpath = Path(args.benchmark_data)
        if bpath.exists():
            benchmark = json.loads(bpath.read_text(encoding="utf-8"))

    # Augment benchmark with the LLM interpretation from the reference data manifest.
    # The LLM has already read every reference file (any format) and produced a
    # structured description with quantities, usage guidance, and verbatim data excerpt.
    if args.reference_manifest:
        rmp = Path(args.reference_manifest)
        if rmp.exists():
            try:
                rm = json.loads(rmp.read_text(encoding="utf-8"))
                llm_interp = rm.get("llm_interpretation", {})
                if llm_interp and llm_interp.get("status") not in {"no_readable_files", "llm_failed"}:
                    benchmark["reference_data_interpretation"] = llm_interp
                    print(
                        f"[analyze] reference data loaded — quantities: "
                        f"{llm_interp.get('quantities', [])}"
                    )
                else:
                    print("[analyze] warning: no usable LLM interpretation in reference manifest",
                          file=sys.stderr)
            except Exception as e:
                print(f"[analyze] warning: failed to parse reference manifest: {e}", file=sys.stderr)

    bundle = {"metrics": raw, "benchmark": benchmark}
    agent = AnalysisAgent(model=get_settings().model)
    cross_objectives: List[str] = []
    if args.cross_objectives_json:
        cp = Path(args.cross_objectives_json)
        if cp.exists():
            try:
                payload = json.loads(cp.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    objs = payload.get("cross_case_objectives", [])
                    if isinstance(objs, list):
                        cross_objectives = [str(x).strip() for x in objs if str(x).strip()]
            except Exception:
                pass

    # A caller that only needs the numbers (the mesh gate) stops here: the
    # cross-case write-up below is five model calls whose output it never reads.
    if args.measure_only:
        out_path.write_text(json.dumps({"metrics": raw, "benchmark": benchmark,
                                        "qoi_source": args.qoi_source}, indent=2), encoding="utf-8")
        return 0

    # Each case's own requirement, from the study's requirements.json beside
    # the output, so the cross-case step knows what each case was for. Given
    # none, it read the three gradient checks of shelf_demo_dafoam_20261019_1057
    # as three regularisation weights of an inversion.
    requirement_by_case: Dict[str, Dict[str, Any]] = {}
    requirements_path = out_path.parent / "requirements.json"
    if requirements_path.is_file():
        try:
            entries = json.loads(requirements_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[analyze] warning: could not read {requirements_path}: {e}", file=sys.stderr)
            entries = []
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and entry.get("case_id"):
                requirement_by_case[str(entry["case_id"])] = entry

    # Run cross-experiment processing so analysis stage can generate true across-case figures/tables.
    experiments_for_cross: List[Dict[str, Any]] = []
    for p in resolved:
        requirement = requirement_by_case.get(p.name, {})
        experiments_for_cross.append(
            {
                "simulation_id": p.name,
                "case_name": p.name,
                "description": str(requirement.get("description") or ""),
                "user_requirement": str(requirement.get("user_requirement_text") or ""),
                "sim_dir": str(p),
                "foam_output_dir": str(p),
            }
        )
    cross_topic = args.topic or "CFD cross-experiment analysis"
    if cross_objectives:
        cross_topic = cross_topic + "\n\nCross-case objectives:\n" + "\n".join(f"- {o}" for o in cross_objectives)
    cross_proc = agent.run_cross_experiment_data_processing(
        topic=cross_topic,
        experiments=experiments_for_cross,
        out_dir=out_path.parent,
        verbose=False,
        max_retries=10,
    )

    ref_rule = (
        "MANDATORY VISUALIZATION RULE: Every plot that shows simulation QoI values "
        "(wall quantities, force coefficients, profiles, error metrics, or any scalar "
        "extracted from the simulation) MUST also plot the reference/DNS/experimental "
        "data on the same axes. The reference data is in benchmark['reference_data_interpretation']. "
        "A plot without the ground-truth curve alongside simulation results is incomplete "
        "and unacceptable — it makes model comparison impossible. "
        "Label reference curves clearly (e.g. 'DNS', 'Experiment', 'Reference'). "
        "SIGN/NORMALIZATION CHECK: Before plotting, verify that simulation and reference "
        "QoI share the same sign convention and normalization. If the simulation curve is "
        "globally inverted relative to reference (negative correlation), the sign convention "
        "differs — negate the simulation curve and document the reason. "
        "If magnitudes differ by orders of magnitude, the normalization scale is wrong — "
        "use the authoritative reference velocity/length/density from the case parameters."
    )
    analysis_text = agent.analyze_text_bundle(
        batch_name="cfd_analysis",
        bundle_text=json.dumps(bundle, indent=2),
        extra_context=(
            f"metrics={metrics} qoi_source={args.qoi_source} "
            f"cross_case_objectives={cross_objectives} "
            f"cross_processing={json.dumps(cross_proc, ensure_ascii=False)[:6000]}\n\n"
            f"{ref_rule}"
        ),
    )

    result = {
        "metrics": raw,
        "benchmark": benchmark,
        "analysis": analysis_text,
        "qoi_source": args.qoi_source,
        "cross_case_objectives": cross_objectives,
        "cross_experiment_processing": cross_proc,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(analysis_text[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
