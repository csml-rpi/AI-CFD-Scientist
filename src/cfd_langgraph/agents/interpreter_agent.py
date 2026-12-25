"""
ResultsInterpreterAgent: for each experiment, (1) takes user requirement and case
structure (time folders, variables), (2) writes and runs a PyVista script to create
multiple visualizations (angles, variables at different times, mesh), (3) with
user requirement + images, decides if viz are good enough (retry up to 25 times),
then (4) decides if the simulation satisfied the user requirement, identifies issues,
and sets rerun_required with reasons.

Prompt context (no huge payloads): All LLM calls use only (a) short user_requirement
text, (b) last 20 lines of solver log in text-only fallback, or (c) user_requirement
+ base64 images in vision path. Large objects like idea_json/experiment_spec are not
sent directly; only a short synthesized text snippet is included.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import random
import subprocess
from io import BytesIO
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from cfd_langgraph.llm.factory import create_langchain_llm
from cfd_langgraph.prompts.loader import PromptLoader
from cfd_langgraph.utils import extract_json_object, strip_json_fences
from cfd_langgraph.viz_creator import viz_creator
from cfd_langgraph.llm.reply import reply_text

# Each figure-script rewrite is a 15-25k-token reply of ~5 min; ten of them
# filled the interpreter's hour (shelf_demo_olaflow_20261011_1242). The
# figures only serve the decision, so four tries are enough.
VIZ_MAX_RETRIES = int(__import__("os").environ.get("CFD_SCIENTIST_INTERPRET_VIZ_RETRIES") or 4)


def _viz_deadline() -> Optional[float]:
    """When figure attempts must stop: CFD_SCIENTIST_INTERPRET_BUDGET_S after
    this process started, less ten minutes for the interpretation itself."""
    import os

    try:
        budget = float(os.environ.get("CFD_SCIENTIST_INTERPRET_BUDGET_S") or 0)
    except ValueError:
        budget = 0.0
    return _STARTED + budget - 600 if budget > 600 else None


_STARTED = time.monotonic()


def _interp_rerun_reason_for_log(interp: Dict[str, Any]) -> str:
    """Short text for terminal logging (mirrors workflow graph helper; kept local to avoid import cycles)."""
    if not isinstance(interp, dict):
        return ""
    r = interp.get("rerun_reason")
    if r is not None and str(r).strip():
        return str(r).strip()
    r2 = interp.get("reasons")
    if r2 is not None:
        if isinstance(r2, list):
            return "; ".join(str(x).strip() for x in r2 if str(x).strip())
        s = str(r2).strip()
        if s:
            return s
    summ = interp.get("summary")
    if summ is not None and str(summ).strip():
        return str(summ).strip()
    issues = interp.get("issues")
    if issues is not None:
        if isinstance(issues, list):
            return "; ".join(str(x).strip() for x in issues if str(x).strip())
        s = str(issues).strip()
        if s:
            return s
    return ""


def _case_inventory_text(case_dir: Path) -> str:
    """What the case contains, for a planner that would otherwise guess."""
    try:
        from cfd_langgraph.case_inventory import collect

        return collect(case_dir).describe()
    except Exception as exc:  # noqa: BLE001
        return f"(inventory unavailable: {type(exc).__name__}: {exc})"


def _verdict(parsed: Dict[str, Any]) -> Tuple[bool, bool]:
    """(rerun_required, requirement_met) from what a review answered.

    Both given: both kept, but for a rerun, which never meets the requirement.
    Forced to each other's inverse, "solution sound, records missing" (no rerun,
    requirement not met) could not be said, so every missing record came back
    RERUN and asked for a whole new solve (shelf_demo_hystrath_20261022_1030,
    case_001, case_004, case_005). One given: the other is its inverse. Neither:
    no rerun, requirement met."""
    rr, rm = parsed.get("rerun_required"), parsed.get("requirement_met")
    if rr is not None and rm is not None:
        return bool(rr), bool(rm) and not bool(rr)
    if rr is not None:
        return bool(rr), not bool(rr)
    if rm is not None:
        return not bool(rm), bool(rm)
    return False, True


class ResultsInterpreterAgent:
    """Max distinct visualization types to suggest per experiment (tweak as needed)."""
    MAX_EXP_VIZ = 10
    # Bedrock Converse rejects images when max(width, height) > 8000; stay under with margin.
    # Cap longest image side before base64 encoding. Vision models accept
    # up to 1568-2048 px without quality loss for plot/diagnostic figures
    # (matplotlib output, paraview snapshots, etc.). Anything larger inflates
    # the request payload and increases per-call latency without giving the
    # model more useful information. 1280 is a safe sweet-spot.
    _VISION_IMAGE_MAX_SIDE = 1280
    # Per-attempt invoke timeout (seconds). If the provider stream stalls or
    # the model takes longer than this, we cancel and retry from the top
    # rather than hard-failing. Generic across providers.
    _VISION_INVOKE_TIMEOUT_S = 600

    def __init__(self, model: str, prompt_loader: PromptLoader):
        self.model = model
        self.prompts = prompt_loader.section("ResultsInterpreterAgent")
        self.llm = create_langchain_llm(model=model, temperature=0.0)

    @staticmethod
    def _extract_output_dir(experiment_result: Dict[str, Any]) -> Optional[Path]:
        out = experiment_result.get("output_dir")
        if isinstance(out, str) and out.strip():
            p = Path(out)
            return p if p.exists() else None
        cmd = experiment_result.get("cmd")
        if isinstance(cmd, list):
            for i, tok in enumerate(cmd):
                if tok == "--output" and i + 1 < len(cmd):
                    p = Path(str(cmd[i + 1]))
                    return p if p.exists() else None
        return None

    @staticmethod
    def _locate_foam_dataset(foam_output_dir: Path) -> Optional[Path]:
        if not foam_output_dir.exists():
            return None
        foam_files = sorted(
            foam_output_dir.rglob("*.foam"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if foam_files:
            return foam_files[0]
        marker = foam_output_dir / "case.foam"
        try:
            marker.touch(exist_ok=True)
            return marker
        except Exception:
            return None

    @staticmethod
    def _get_case_structure(output_dir: Path, foam_path: Path) -> Dict[str, Any]:
        """Discover time folders and variables from the OpenFOAM case."""
        times: List[str] = []
        variables: List[str] = []
        try:
            for d in output_dir.iterdir():
                if not d.is_dir():
                    continue
                name = d.name
                if name == "constant" or name == "system":
                    continue
                try:
                    float(name)
                    times.append(name)
                except ValueError:
                    continue
            times = sorted(times, key=lambda x: float(x))
        except Exception:
            pass
        # Variables: from first time folder (e.g. 0) or constant
        for tdir in [output_dir / "0", output_dir / times[0] if times else None]:
            if tdir is None or not tdir.exists():
                continue
            for f in tdir.iterdir():
                if f.is_file() and not f.name.startswith("."):
                    variables.append(f.name)
            if variables:
                break
        # Fallback: try PyVista for arrays
        if not variables:
            try:
                import pyvista as pv
                mesh = pv.read(str(foam_path))
                variables = list(getattr(mesh, "array_names", []))
            except Exception:
                pass
        return {"times": times, "variables": variables}

    def _generate_pyvista_script(
        self,
        case_path: Path,
        case_structure: Dict[str, Any],
        out_dir: Path,
    ) -> str:
        """Generate a PyVista script: multiple angles, variables, and mesh outline."""
        times = case_structure.get("times", [])[:10] or ["0"]
        variables = list(case_structure.get("variables", [])[:8])
        if not variables:
            variables = ["U", "p"]
        case_str = str(case_path.resolve()).replace("\\", "\\\\")
        out_str = str(out_dir.resolve()).replace("\\", "\\\\")
        vars_repr = repr(variables)
        lines = [
            "import sys",
            "from pathlib import Path",
            "try:",
            "    import pyvista as pv",
            "except ImportError:",
            "    sys.exit(1)",
            f"out_dir = Path(r'{out_str}')",
            "out_dir.mkdir(parents=True, exist_ok=True)",
            "idx = 0",
            "def save(view_name, plotter):",
            "    global idx",
            "    p = out_dir / f'{idx:02d}_{view_name}.png'",
            "    plotter.screenshot(str(p))",
            "    plotter.close()",
            "    idx += 1",
            "try:",
            f"    mesh = pv.read(r'{case_str}')",
            "except Exception:",
            "    sys.exit(2)",
            "arrays = getattr(mesh, 'array_names', []) or []",
            f"for arr in {vars_repr}:",
            "    if arr not in arrays:",
            "        continue",
            "    try:",
            "        pl = pv.Plotter(off_screen=True)",
            "        pl.add_mesh(mesh, scalars=arr, cmap='viridis')",
            "        pl.add_axes()",
            "        save(f'scalar_{arr}', pl)",
            "    except Exception:",
            "        pass",
            "for angle, name in [((0,0,1), 'top'), ((1,0,0), 'side'), ((0,1,0), 'front')]:",
            "    try:",
            "        pl = pv.Plotter(off_screen=True)",
            "        pl.add_mesh(mesh.outline(), color='white')",
            "        pl.view_vector(angle)",
            "        pl.add_axes()",
            "        save(f'mesh_{name}', pl)",
            "    except Exception:",
            "        pass",
            "sys.exit(0)",
        ]
        return "\n".join(lines)

    def _run_viz_script(self, script_path: Path, cwd: Path) -> Tuple[bool, List[Path]]:
        """Execute the PyVista script; return (success, list of created image paths)."""
        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                return False, []
            out_dir = script_path.parent
            images = sorted(out_dir.glob("*.png"))
            return True, images
        except Exception:
            return False, []

    @staticmethod
    def _image_path_to_data_url(image_path: Path) -> Optional[str]:
        """Encode one image file as a data URL (base64), with MIME type from extension.

        Oversized PNG/JPEG/GIF/WebP are downscaled so vision providers (e.g. Bedrock)
        do not fail with per-dimension limits.
        """
        if not image_path.exists() or not image_path.is_file():
            return None
        ext = image_path.suffix.lower()
        max_side = ResultsInterpreterAgent._VISION_IMAGE_MAX_SIDE

        def _raw_bytes_data_url() -> Optional[str]:
            try:
                b = image_path.read_bytes()
                b64 = base64.b64encode(b).decode("utf-8")
                if ext in (".jpg", ".jpeg"):
                    return f"data:image/jpeg;base64,{b64}"
                if ext == ".png":
                    return f"data:image/png;base64,{b64}"
                if ext == ".gif":
                    return f"data:image/gif;base64,{b64}"
                return f"data:image/png;base64,{b64}"
            except Exception:
                return None

        if ext not in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
            return _raw_bytes_data_url()

        try:
            from PIL import Image
        except ImportError:
            return _raw_bytes_data_url()

        try:
            with Image.open(image_path) as im:
                im.load()
                w, h = im.size
                if max(w, h) > max_side:
                    scale = max_side / float(max(w, h))
                    w2 = max(1, int(round(w * scale)))
                    h2 = max(1, int(round(h * scale)))
                    im = im.resize((w2, h2), Image.Resampling.LANCZOS)
                buf = BytesIO()
                if ext in (".jpg", ".jpeg"):
                    im.convert("RGB").save(buf, format="JPEG", quality=88)
                    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                    return f"data:image/jpeg;base64,{b64}"
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                im.save(buf, format="PNG", optimize=True)
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                return f"data:image/png;base64,{b64}"
        except Exception:
            return _raw_bytes_data_url()

    @staticmethod
    def _image_paths_to_content(image_paths: List[Path], max_images: int = 20) -> List[Dict[str, Any]]:
        """Build message content list: image_url blocks (base64) for vision LLM. MIME from extension."""
        content: List[Dict[str, Any]] = []
        for p in image_paths[:max_images]:
            url = ResultsInterpreterAgent._image_path_to_data_url(p)
            if url:
                content.append({"type": "image_url", "image_url": {"url": url}})
        return content

    def _invoke_vision_llm(
        self,
        user_requirement: str,
        image_paths: List[Path],
        system_prompt: str,
        user_prompt_template: str,
        max_retries: int = 10,
    ) -> str:
        """Invoke LLM with text + images (vision). Retries on throttling/transient errors."""
        text = user_prompt_template.format(user_requirement=user_requirement)
        image_blocks = self._image_paths_to_content(image_paths)
        if not image_blocks:
            text += "\n(No images provided.)"
        content: List[Any] = [{"type": "text", "text": text}]
        content.extend(image_blocks)

        messages = [SystemMessage(content=system_prompt), HumanMessage(content=content)]
        last_error: Optional[Exception] = None
        timeout_s = float(self._VISION_INVOKE_TIMEOUT_S)
        for attempt in range(max_retries + 1):
            try:
                # Run the invoke in a worker thread so we can abort it if the
                # provider stream stalls. We do NOT hard-fail on timeout —
                # the call is retried from the top up to `max_retries` times.
                # The orphaned worker thread is left to die naturally; on
                # provider stall it's blocked on a network read that will
                # eventually error or be GC'd when the process exits.
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(self.llm.invoke, messages)
                    try:
                        out = fut.result(timeout=timeout_s)
                    except concurrent.futures.TimeoutError as te:
                        # Don't wait for the worker on shutdown — let the
                        # context manager release without blocking.
                        ex.shutdown(wait=False, cancel_futures=True)
                        last_error = te
                        if attempt >= max_retries:
                            raise TimeoutError(
                                f"vision LLM invoke exceeded {timeout_s:.0f}s on every attempt "
                                f"({max_retries + 1} tries). Last error: stream stall."
                            ) from te
                        delay = min(30.0, 2.0 * (attempt + 1)) + random.uniform(0, 0.5)
                        time.sleep(delay)
                        continue
                return reply_text(out)
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                is_retryable = (
                    "throttl" in err_str
                    or "too many requests" in err_str
                    or "rate" in err_str
                    or "validation error" in err_str
                )
                if attempt >= max_retries or not is_retryable:
                    raise
                delay = min(60.0, 1.0 * (2 ** attempt)) + random.uniform(0, 0.1)
                time.sleep(delay)
        if last_error is not None:
            raise last_error
            return ""

    @staticmethod
    def _user_requirement_text(idea_json: Dict[str, Any], experiment_spec: Dict[str, Any]) -> str:
        parts: List[str] = []
        if isinstance(idea_json, dict) and idea_json.get("description"):
            parts.append(str(idea_json["description"]).strip())

        if isinstance(experiment_spec, dict):
            case_data = experiment_spec.get("case_data", None)
            if isinstance(case_data, dict):
                exp_name = case_data.get("name") or case_data.get("experiment_id")
                if exp_name:
                    parts.append(f"Experiment: {exp_name}".strip())

                notes = case_data.get("notes") or case_data.get("description")
                if isinstance(notes, str) and notes.strip():
                    parts.append(notes.strip())

                params = case_data.get("parameters", None)
                if isinstance(params, dict) and params:
                    scalar_items: List[Tuple[str, Any]] = []
                    for k, v in params.items():
                        if isinstance(v, (str, int, float, bool)):
                            scalar_items.append((str(k), v))
                    scalar_items.sort(key=lambda x: x[0])
                    scalar_items = scalar_items[:6]
                    if scalar_items:
                        params_subset = {k: v for k, v in scalar_items}
                        parts.append("Key parameters: " + json.dumps(params_subset, ensure_ascii=False, sort_keys=True))

            # Fallbacks for older/alternate schemas.
            if experiment_spec.get("description"):
                if not any("Experiment:" in p for p in parts):
                    parts.append(str(experiment_spec["description"]).strip())
            if experiment_spec.get("case_name") and not parts:
                parts.append(str(experiment_spec["case_name"]).strip())
        return "\n".join(p for p in parts if p) or "No user requirement provided."

    def _plan_what_to_visualize(self, user_req: str, case_structure: Dict[str, Any],
                                inventory: str = "") -> str:
        """
        Decide, per experiment, what to visualize based on:
        - user requirement text
        - available time folders and variables in the case.

        Uses an LLM-based planner to produce a natural-language description
        for viz_creator. No heuristic fallback.
        """
        times = [str(t) for t in (case_structure.get("times", []) or [])]
        vars_ = [str(v) for v in (case_structure.get("variables", []) or [])]
    
        try:
            max_viz = getattr(self, "MAX_EXP_VIZ", 10)
            system = (
                "You are a CFD visualization planner for general CFD simulations. "
                "Given the user requirement, the available solution times, and field variables, "
                "you must describe in plain language what visualizations to generate. "
                "Scope is strictly the current experiment/case only. Do not request cross-experiment "
                "comparisons, multi-case correlations, or data from sibling case directories. "
                "Focus on scientifically useful plots that help assess whether the simulation "
                "meets the requirement (e.g., mesh outline, key scalar/vector fields at important times, "
                "pressure or velocity contours, centerline/line profiles, etc.). "
                "Figures should be publication-ready: mention that outputs must keep colorbars/legends off the data "
                "(horizontal colorbar or extra margin if needed) and use large, readable labels for paper embedding. "
                f"CRITICAL: suggest at most {max_viz} distinct visualization types per experiment; "
                "this is a hard upper limit and you must NOT exceed it. "
                "Do NOT write code. Return only a short paragraph or a few sentences describing "
                "what to visualize; this text will be given to a separate viz generator."
            )
            user_t = (
                "User requirement for this experiment:\n"
                "{user_requirement}\n\n"
                "Available time folders in the OpenFOAM case:\n"
                "{times}\n\n"
                "Available field variables (cell/point data):\n"
                "{variables}\n\n"
                "WHAT THIS CASE CONTAINS:\n"
                "{inventory}\n\n"
                f"Describe at most {max_viz} distinct visualization types to create "
                "to best evaluate whether the simulation satisfies the requirement. "
                "Mention which fields (e.g., U, p), which times (early/mid/late or specific values), "
                "and what types of plots (contours, slices, centerline profiles, etc.). "
                "Request only what this single case can produce. Anything derivable from the fields listed is available: compute it rather than calling it missing. PyVista derives vorticity, Q-criterion and gradients from a velocity field, streamlines and magnitudes from it too, and samples any line, plane or point out of the volume at any written time. A wall quantity comes from its boundary patch. Only a quantity the simulation genuinely never produced -- a field it did not solve for, or a time it did not write -- is actually unavailable, and that is the only case to treat as out of reach. "
                "Asking for something it never produced -- a probe history when no probe ran -- "
                "cannot be satisfied by any redraw, and the figures are then judged incomplete "
                "for a reason nothing can fix. "
                "Plain text only, no bullet lists, no JSON, no code."
            )
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system),
                    ("human", user_t),
                ]
            )
            chain = prompt | self.llm
            content = reply_text(chain.invoke(
                {
                    "user_requirement": user_req,
                    "times": ", ".join(times) if times else "(no time folders discovered)",
                    "variables": ", ".join(vars_) if vars_ else "(no variables discovered)",
                    "inventory": inventory or "(inventory unavailable)",
                }
            ))
            text = str(content or "").strip()
            if text:
                return text
            raise ValueError("LLM returned empty visualization plan")
        except Exception as e:
            import traceback
            print("[interpreter] _plan_what_to_visualize LLM failed:", e, flush=True)
            traceback.print_exc()
            raise

    def _text_only_interpret(
        self,
        user_req: str,
        solver_log_tail: str,
        experiment_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Fallback when no foam case or PyVista fails: interpret from user req + solver log only."""
        system = self.prompts.get("system_prompt", "You are a CFD results interpreter.")
        user_t = self.prompts.get(
            "user_prompt",
            "USER REQUIREMENT:\n{user_requirement}\n\nSOLVER LOG (last 20 lines):\n{solver_log}\n\nReturn JSON with rerun_required, summary, reasons.",
        )
        prompt = ChatPromptTemplate.from_messages([("system", system), ("human", user_t)])
        chain = prompt | self.llm
        content = reply_text(chain.invoke({"user_requirement": user_req, "solver_log": solver_log_tail}))
        try:
            parsed = json.loads(extract_json_object(content))
        except Exception:
            parsed = {"raw": content, "parse_error": True}
        rc = experiment_results.get("returncode")
        parsed.setdefault("rerun_required", rc != 0)
        parsed.setdefault("simulation_success", rc == 0)
        # An unanswered requirement_met is not a "no": read as one, two cases
        # reviewed "Converged", no rerun, came back REVISE with nothing to change
        # and could not be analysed (gemma4_test_20261224/cavity_r1). A reply
        # that could not be read still meets nothing.
        parsed["rerun_required"], parsed["requirement_met"] = _verdict(parsed)
        if parsed.get("parse_error") or parsed["simulation_success"] is False:
            parsed["requirement_met"] = False
        parsed.setdefault("viz_ok", False)
        parsed.setdefault("viz_attempts", [])
        return parsed

    def interpret(
        self,
        idea_json: Dict[str, Any],
        experiment_spec: Dict[str, Any],
        experiment_results: Dict[str, Any],
        verbose: bool = False,
    ) -> Dict[str, Any]:
        # Context audit: we never send idea_json, experiment_spec, or experiment_results
        # to the LLM. We only use: (1) short user_req, (2) last 20 lines of solver log,
        # (3) images from our own PyVista script. No huge stdout/stderr or full run dumps.
        sim_id = experiment_spec.get("simulation_id", "?") if isinstance(experiment_spec, dict) else "?"
        if verbose:
            print("[Interpreter] Interpreting %s..." % sim_id, flush=True)
        user_req = self._user_requirement_text(idea_json, experiment_spec)
        output_dir = self._extract_output_dir(experiment_results)
        solver_log_payload = self._collect_solver_log_tails(experiment_results, n_lines=20)
        solver_log_tail = solver_log_payload.get("tail_text", "") or "(no solver log found)"
        # What the case's files say about the run, on every path: given only a
        # 20-line log tail, the interpreter read a hyStrath "Iteration no 40000
        # (0.02 s)" (wall time per step) as the run reaching 0.02 s of a 0.004 s
        # run, and it never saw the solver's notes (sign conventions, log format)
        # that the case's writer had (shelf_demo_hystrath_20261022_1030, case_005).
        if output_dir is not None:
            user_req = user_req + self._run_facts(output_dir, user_req)

        if output_dir is None:
            return self._text_only_interpret(user_req, solver_log_tail, experiment_results)

        foam_path = self._locate_foam_dataset(output_dir)
        if foam_path is None:
            return self._text_only_interpret(user_req, solver_log_tail, experiment_results)

        case_structure = self._get_case_structure(output_dir, foam_path)
        times = [str(t) for t in (case_structure.get("times", []) or [])]
        # If there are no time folders beyond 0, treat this as "case did not run"
        nonzero_times: List[str] = []
        for t in times:
            try:
                if float(t) != 0.0:
                    nonzero_times.append(t)
            except Exception:
                # If folder name is non-numeric (e.g. processor dirs), ignore for this check
                continue
        if not nonzero_times:
            # Augment solver log with discovered time folders and force an immediate rerun decision.
            times_str = ", ".join(times) if times else "(no time folders discovered)"
            augmented_tail = (
                f"Detected time folders in foam_output_dir: {times_str}. "
                "Only '0' (or none) usually means the solver did not advance beyond the initial state.\n\n"
                f"{solver_log_tail}"
            )
            base = self._text_only_interpret(user_req, augmented_tail, experiment_results)
            base["rerun_required"] = True
            base["simulation_success"] = False
            base["requirement_met"] = False
            base["viz_ok"] = False
            base.setdefault("viz_attempts", [])
            base["viz_attempts"].append(
                {
                    "attempt": 0,
                    "viz_ok": False,
                    "reason": "Case did not advance beyond time 0; skipping visualization and requesting rerun.",
                }
            )
            return base

        viz_base = output_dir / "interpreter_viz"
        viz_base.mkdir(parents=True, exist_ok=True)

        # Use central viz_creator to generate and refine visualizations (no reference yet).
        if verbose:
            print("[Interpreter] Running viz_creator (PyVista)...", flush=True)
        viz_result = viz_creator(
            model=self.model,
            foam_output_dir=output_dir,
            viz_dir=viz_base,
            what_to_visualize=self._plan_what_to_visualize(
                user_req, case_structure, inventory=_case_inventory_text(output_dir)),
            user_requirement=user_req,
            reference_viz_script=None,
            max_retries=VIZ_MAX_RETRIES,
            strict_quality=False,
            deadline=_viz_deadline(),
        )

        image_paths: List[Path] = [Path(p) for p in viz_result.get("images", [])]
        viz_attempts: List[Dict[str, Any]] = []

        if not viz_result.get("ok") or not image_paths:
            # Fall back to text-only interpretation but record viz attempts.
            base = self._text_only_interpret(user_req, solver_log_tail, experiment_results)
            reason = viz_result.get("last_error", "viz_creator failed or produced no images")
            base.setdefault("viz_attempts", [])
            base["viz_attempts"].append(
                {
                    "attempt": viz_result.get("attempts", 0),
                    "viz_ok": False,
                    "reason": reason,
                }
            )
            base["viz_ok"] = False
            return base

        viz_attempts.append(
            {
                "attempt": viz_result.get("attempts", 1),
                "viz_ok": True,
                "reason": "viz_creator accepted visualizations",
            }
        )

        if viz_result.get("incomplete"):
            user_req += ("\n\nABOUT THE FIGURES: the script that draws figures for this review stopped "
                         "before finishing, so some planned views are absent. That is no fault of the "
                         "case: judge the run on the figures below and the solver log.")

        system_interp = self.prompts.get(
            "interpretation_system_prompt",
            "You are a CFD results interpreter. Given the user requirement and visualization images "
            "from a simulation, decide: "
            "(1) Did the simulation run successfully? "
            "(2) Does the simulation MATCH the experiment specification? If the requirement specifies "
            "particular model settings, coefficients, boundary conditions, or physics parameters "
            "(often listed as 'Target parameters'), verify the results are consistent with those "
            "specifications. Results that look generic or default when specific non-default behavior "
            "was requested indicate a configuration mismatch. "
            "(3) Are the flow results physically plausible and consistent with the specified parameters? "
            "(4) What issues exist, if any? "
            "(5) Should the run be redone (rerun_required)? Set rerun_required=true if EITHER the physics "
            "are wrong OR the case configuration does not match the experiment specification. When the "
            "solution is sound but records the requirement asks for are missing, set rerun_required=false "
            "and requirement_met=false and name the missing records: they are made without solving again. "
            "Scope is strictly this single experiment. "
            "Return ONLY valid JSON with keys: simulation_success (bool), requirement_met (bool), "
            "issues (string or list), rerun_required (bool), summary (string), reasons (string).",
        )
        user_interp = self.prompts.get(
            "interpretation_user_prompt",
            "User requirement:\n{user_requirement}\n\n"
            "Below are visualizations from the run. Evaluate only this current experiment from the provided images. "
            "Did the simulation satisfy the requirement? Any issues? "
            "Check if flow field develops accurately and expected flow features are visible. "
            "CRITICAL: Also verify that the experiment setup matches the requirement. If the requirement "
            "specifies particular model parameters or settings, but the results look inconsistent with those "
            "(e.g., default/generic behavior when non-default was requested), flag as rerun_required=true. "
            "Set rerun_required true if results are not acceptable OR the configuration appears wrong. "
            "Return JSON only.",
        )
        if verbose:
            print("[Interpreter] Invoking vision LLM for interpretation...", flush=True)
        content = self._invoke_vision_llm(
            user_req + "\n\nTHE SOLVER LOG'S LAST LINES:\n" + solver_log_tail,
            image_paths, system_interp, user_interp)
        try:
            parsed = json.loads(extract_json_object(content))
        except Exception:
            parsed = {"raw": content, "parse_error": True}

        rerun_required, requirement_met = _verdict(parsed)
        parsed["rerun_required"] = rerun_required
        parsed["requirement_met"] = requirement_met
        parsed.setdefault("simulation_success", True)
        parsed.setdefault("viz_ok", bool(viz_attempts and viz_attempts[-1].get("viz_ok")))
        parsed.setdefault("viz_attempts", viz_attempts)
        parsed.setdefault("case_structure", case_structure)
        if verbose:
            rr = bool(parsed.get("rerun_required"))
            rm = parsed.get("requirement_met")
            line = "[Interpreter] Done: rerun_required=%s requirement_met=%s" % (rr, rm)
            if rr:
                reason = _interp_rerun_reason_for_log(parsed)
                if reason:
                    line += " — %s" % (reason[:800] + ("..." if len(reason) > 800 else ""),)
            print(line, flush=True)
        return parsed

    @staticmethod
    def _run_facts(output_dir: Path, user_req: str) -> str:
        """The run as the case's files record it: endTime, the time folders
        written, the last simulated time in the newest log, and the notes of a
        shelf solver the case runs on."""
        def entry(path: Path, key: str) -> str:
            try:
                for line in path.read_text(errors="ignore").splitlines():
                    words = line.replace(";", " ").split()
                    if len(words) >= 2 and words[0] == key:
                        return words[1]
            except OSError:
                pass
            return ""

        control = Path(output_dir) / "system" / "controlDict"
        lines = [f"endTime in system/controlDict: {entry(control, 'endTime') or 'not found'}"]
        times = []
        for d in Path(output_dir).iterdir():
            try:
                if d.is_dir():
                    times.append((float(d.name), d.name))
            except ValueError:
                continue
        if times:
            names = [name for _, name in sorted(times)]
            lines.append("time folders written: " + ", ".join(names[:3] + (["..."] if len(names) > 6 else [])
                                                           + names[max(3, len(names) - 3):]))
        # The mesh the case ran on, from its own checkMesh: the case also holds
        # its starter's README, and a DSMC case on a refined 17,472-cell mesh
        # was judged as the README's native 8,800-cell one
        # (shelf_demo_hystrath_20261022_1030, case_004).
        check_mesh = Path(output_dir) / "log.checkMesh"
        cells = entry(check_mesh, "cells:") if check_mesh.is_file() else ""
        if cells:
            lines.append(f"cells in the mesh this case ran on (its log.checkMesh): {cells}; a count "
                         "another file in the case gives (a starter's README) may describe another mesh")
        logs = [q for q in Path(output_dir).glob("log.*") if q.is_file()]
        if logs:
            newest = max(logs, key=lambda q: q.stat().st_mtime)
            try:
                with newest.open("rb") as fh:
                    fh.seek(max(0, newest.stat().st_size - 2_000_000))
                    tail = fh.read().decode(errors="ignore")
                last = next((ln.strip() for ln in reversed(tail.splitlines())
                             if ln.split()[:2] == ["Time", "="]), "")
                if last:
                    lines.append(f"last simulated time in {newest.name}: {last}")
            except OSError:
                pass
        notes = ""
        try:
            from cfd_langgraph.foam_native import rag
            notes = rag.shelf_usage_notes(user_req, entry(control, "application"))
        except Exception:  # noqa: BLE001 - notes are extra context, never required
            notes = ""
        return ("\n\nRUN FACTS (read from the case's files; a time in a progress line such as "
                "'Iteration no N (t s)' is wall time per step, not simulated time):\n- " + "\n- ".join(lines)
                + (f"\n\nNOTES ON THE SOLVER THIS CASE RUNS ON:\n{notes}" if notes.strip() else ""))

    def _collect_solver_log_tails(
        self, experiment_result: Dict[str, Any], n_lines: int = 20
    ) -> Dict[str, Any]:
        output_dir = self._extract_output_dir(experiment_result)
        if output_dir is None:
            return {"output_dir": None, "files": [], "tail_text": ""}
        # The case's own application first: an olaFlow case logs to
        # log.olaFlow, which neither the list below nor the "foam"-in-the-name
        # fallback finds, so every finished case read as "no solver log" and
        # was sent back to run again (shelf_demo_olaflow_20261011_1242).
        application = ""
        try:
            for line in (output_dir / "system" / "controlDict").read_text(errors="ignore").splitlines():
                words = line.replace(";", " ").split()
                if len(words) >= 2 and words[0] == "application":
                    application = words[1]
                    break
        except OSError:
            pass
        preferred = [
            *([f"log.{application}"] if application else []),
            "log.foamRun", "log.icoFoam", "log.pisoFoam", "log.pimpleFoam",
            "log.simpleFoam", "log.rhoPimpleFoam", "log.rhoSimpleFoam",
        ]
        files: List[Path] = []
        for name in preferred:
            p = output_dir / name
            if p.exists() and p.is_file():
                files.append(p)
        if not files:
            files = sorted(
                [p for p in output_dir.glob("log.*") if p.is_file() and "foam" in p.name.lower()]
            )
        chunks: List[str] = []
        for p in files:
            try:
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = "\n".join(lines[-n_lines:])
                if tail.strip():
                    chunks.append(f"--- {p.name} (last {n_lines} lines) ---\n{tail}")
            except Exception:
                pass
        return {
            "output_dir": str(output_dir),
            "files": [str(p) for p in files],
            "tail_text": "\n\n".join(chunks),
        }
