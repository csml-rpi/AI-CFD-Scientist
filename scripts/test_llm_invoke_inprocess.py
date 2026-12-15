#!/usr/bin/env python3
"""oed_extensions._llm_invoke: one in-process call, bounded by its timeout_s, every cut logged.

On the Qwen PALMO runs (qwen_27b_nothink/palmo_r2) one oed_propose_candidates
step took 9,797 s. Each model call was forked into a child process, allowed
600 s to its first output and 3600 s in all, and killed without a word, so no
log said which call had spent the time. Checked here with stand-in models, no
credentials and no network:

  - the call runs in this process, and the caller's context (token-accounting
    stage and tool) reaches it;
  - timeout_s bounds the whole call, for a model that never answers and for a
    stream that never stops; a stream that goes silent is cut sooner;
  - every cut and every failure is printed with the call's name and elapsed time;
  - a cut is a TimeoutError and a model error a RuntimeError, which the callers
    already handle (surrogate_setup, study_mode).

Run: python scripts/test_llm_invoke_inprocess.py
"""
from __future__ import annotations

import contextlib
import contextvars
import io
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402

import cfd_langgraph.llm.factory as factory  # noqa: E402
import oed_extensions as ox  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: object, detail: object = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + ("" if cond else f" -- {detail}"))
    if not cond:
        FAILURES.append(name)


CALLER = contextvars.ContextVar("caller", default="")
SEEN: dict = {}


class Fake:
    """mode: 'ok' streams three pieces; 'hang' never answers; 'endless' streams
    forever; 'silent' sends one piece and goes quiet; 'boom' raises."""

    def __init__(self, mode: str):
        self.mode = mode
        self.pieces = 0

    def stream(self, msgs):
        SEEN["pid"] = os.getpid()
        SEEN["caller"] = CALLER.get()
        if self.mode == "boom":
            raise ValueError("provider said no")
        if self.mode == "hang":
            time.sleep(30)
        if self.mode == "endless":
            while True:
                self.pieces += 1
                SEEN["pieces"] = self.pieces
                yield AIMessageChunk(content="x")
                time.sleep(0.02)
        if self.mode == "silent":
            yield AIMessageChunk(content="first")
            time.sleep(30)
        for part in ("hel", "lo ", "there"):
            yield AIMessageChunk(content=part)

    def invoke(self, msgs):
        return AIMessage(content="hello there")


MODE = {"m": "ok"}
factory.create_langchain_llm = lambda model="", temperature=0.0, **k: Fake(MODE["m"])
ox._LLM_HEARTBEAT_EVERY_S = 0.0


def call(mode: str, timeout_s: int = 2, label: str = ""):
    MODE["m"] = mode
    buf = io.StringIO()
    t0 = time.time()
    err = None
    out = None
    with contextlib.redirect_stdout(buf):
        try:
            out = ox._llm_invoke([("system", "s"), ("user", "u")], timeout_s=timeout_s, label=label)
        except Exception as exc:  # noqa: BLE001
            err = exc
    return out, err, time.time() - t0, buf.getvalue()


print("== a normal call")
CALLER.set("tool:oed_propose_candidates")
out, err, dt, log = call("ok")
check("returns the text", out == "hello there", (out, err))
check("runs in this process (no child)", SEEN.get("pid") == os.getpid())
check("the caller's context reaches the call", SEEN.get("caller") == "tool:oed_propose_candidates",
      SEEN.get("caller"))
check("a clean call logs nothing", log == "", log)
time.sleep(0.2)
check("a finished call leaves no worker thread",
      not [t for t in threading.enumerate() if t.name.startswith("llm-call")])

print("== a model that never answers")
out, err, dt, log = call("hang", timeout_s=1, label="propose:test")
check("cut at its timeout_s", isinstance(err, TimeoutError) and dt < 4, (err, dt))
check("the cut is logged with the call and the elapsed time",
      "propose:test" in log and "cut off after 1s" in log, log)

print("== a stream that never stops")
saved_total = ox._LLM_TOTAL_S
ox._LLM_TOTAL_S = 3
out, err, dt, log = call("endless", timeout_s=1)
ox._LLM_TOTAL_S = saved_total
check("an answer that started is not cut at timeout_s (first output only)",
      isinstance(err, TimeoutError) and dt > 2, (err, dt))
check("but is cut at the whole-answer cap",
      isinstance(err, TimeoutError) and dt < 6, (err, dt))
pieces = SEEN.get("pieces", 0)
time.sleep(0.5)
check("the cut stream stops downloading", SEEN.get("pieces", 0) - pieces <= 1,
      (pieces, SEEN.get("pieces")))
check("the default label names the calling function", "test_llm_invoke_inprocess.call" in log, log)

print("== a stream that starts and goes silent")
saved = ox._LLM_SILENCE_S
ox._LLM_SILENCE_S = 1
out, err, dt, log = call("silent", timeout_s=20)
ox._LLM_SILENCE_S = saved
check("cut on silence, well before timeout_s", isinstance(err, TimeoutError) and dt < 5, (err, dt))
check("the silence cut says why", "silent for 1s" in log, log)

print("== a model that raises")
out, err, dt, log = call("boom")
check("a model error is a RuntimeError", isinstance(err, RuntimeError), err)
check("and is logged with the call name", "failed after" in log and "provider said no" in log, log)

print("== callers handle a cut as they handled the old one")
import surrogate_setup  # noqa: E402
import study_mode  # noqa: E402

MODE["m"] = "hang"
saved_call = ox._llm_invoke
ox._llm_invoke = lambda msgs, temperature=0.0, timeout_s=600, label="": saved_call(msgs, temperature, 1, label)
with contextlib.redirect_stdout(io.StringIO()):
    specs = surrogate_setup.propose_surrogate_metrics(
        topic="t", starter_dir=Path("/nonexistent"), scorer_path=Path("/nonexistent/s.py"),
        baseline_dir=Path("/nonexistent"), timeout_s=1)
check("surrogate_setup.propose_surrogate_metrics returns no metrics, no crash", specs == [], specs)
study_mode._attempts = lambda: 1
try:
    with contextlib.redirect_stdout(io.StringIO()):
        study_mode.classify_study_mode(topic="t", starter_dir=Path("/nonexistent"), timeout_s=1)
    raised = None
except Exception as exc:  # noqa: BLE001
    raised = exc
check("study_mode turns a cut into StudyModeUnavailable",
      type(raised).__name__ == "StudyModeUnavailable", raised)
ox._llm_invoke = saved_call


print()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "ALL PASSED")
sys.exit(1 if FAILURES else 0)
