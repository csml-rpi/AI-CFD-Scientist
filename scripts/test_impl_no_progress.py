"""The implementation-study no-progress rule for the manager (deep_agent.py).

qwen_27b_nothink/sa_production_term_r3: after its second impl_verify, with
impl_continue pending, the manager paged through a mesh file for 2,535 calls,
each read at a different offset, so the identical-call guard never fired.

  1. calls without impl_run/impl_verify/impl_continue are counted
  2. from the Nth, each result names the pending step, read from the files on disk
  3. from N+M, other tools are refused with that step; pipeline tools still run
  4. any pipeline call resets the count; impl_status is never refused
  5. outside implementation studies nothing changes
  6. end to end: a looping manager is refused and then stopped as stuck
"""
import json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.update(CFD_SCIENTIST_LLM_PROVIDER="openai", CFD_SCIENTIST_MODEL="fake/model",
                  OPENAI_API_KEY="fake", OPENAI_BASE_URL="http://127.0.0.1:9/v1")

fails = []
def check(label, got, want):
    if got == want:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}\n        got={got}\n        want={want}")
        fails.append(label)

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from cfd_langgraph.manager import deep_agent as da  # noqa: E402
from cfd_langgraph.manager import tools as mt  # noqa: E402

N, M = da._IMPL_NO_PROGRESS_NOTE, da._IMPL_NO_PROGRESS_REFUSE


class _Req:
    def __init__(self, name, i):
        self.tool_call = {"name": name, "args": {}, "id": f"c{i}"}

ran = []
def _handler(req):
    ran.append(req.tool_call["name"])
    return ToolMessage(content='{"ok": true}', tool_call_id=req.tool_call["id"], name=req.tool_call["name"])

def call(mw, name, i=0):
    return mw.wrap_tool_call(_Req(name, i), _handler)

def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    write(out / "study_mode.json", {"mode": "implementation"})
    work = out / "implementation"

    print("== next step from disk")
    check("no attempt yet -> impl_run", mt.impl_next_step(out)["tool"], "impl_run")
    work.mkdir()
    (work / "agentic_trajectory.log").write_text("--- turn 1\n")
    write(work / "agentic_result.json", {"status": "OK", "finished_cleanly": True})
    check("built, not checked -> impl_verify", mt.impl_next_step(out)["tool"], "impl_verify")
    write(work / "verification_result.json", {"checked_at": "9999", "accepted": False,
                                              "verdict": {"ok": True, "passed": False}})
    check("verdict says not accepted -> impl_continue", mt.impl_next_step(out)["tool"], "impl_continue")
    write(work / "verification_result.json", {"checked_at": "9999", "accepted": False,
                                              "verdict": {"ok": False}})
    check("no verdict reached -> impl_verify again", mt.impl_next_step(out)["tool"], "impl_verify")
    write(work / "verification_result.json", {"checked_at": "9999", "accepted": False,
                                              "verdict": {"ok": True, "passed": False}})
    write(work / "attempts.json", {"continuations_used": mt._IMPL_CONTINUATIONS})
    check("no continuations left -> nothing to run", mt.impl_next_step(out)["tool"], "")
    write(work / "attempts.json", {"continuations_used": 1})
    write(work / "verification_result.json", {"checked_at": "0000", "accepted": False,
                                              "verdict": {"ok": True, "passed": False}})
    check("a newer attempt than the verdict -> impl_verify", mt.impl_next_step(out)["tool"], "impl_verify")
    write(work / "verification_result.json", {"checked_at": "9999", "accepted": True,
                                              "verdict": {"ok": True, "passed": True}})
    check("accepted -> nothing to run", mt.impl_next_step(out)["tool"], "")
    # The r3 state: one continuation used, not accepted, verdict newer than the attempt.
    write(work / "verification_result.json", {"checked_at": "9999", "accepted": False,
                                              "verdict": {"ok": True, "passed": False}})

    print("== counter, note, refusal")
    mw = da.build_impl_progress_middleware(out)
    results = [call(mw, "read_text_file", i) for i in range(1, N)]
    check(f"no note on the first {N - 1} calls", any("pending step" in r.content for r in results), False)
    r = call(mw, "read_text_file", N)
    check(f"note on call {N}", "pending step is impl_continue" in r.content, True)
    check("the result itself is kept", r.content.startswith('{"ok": true}'), True)
    check("the note says when refusal starts", f"After {M} more calls" in r.content, True)
    for i in range(N + 1, N + M):
        r = call(mw, "list_directory", i)
    check(f"call {N + M - 1} still runs, with the note", ("pending step" in r.content, r.status), ("pending step" in r.content, "success"))
    ran.clear()
    r = call(mw, "read_text_file", N + M)
    check(f"call {N + M} is refused", (ran, r.status), ([], "error"))
    check("refusal names the pending step", "pending step is impl_continue" in r.content, True)
    check("refusal carries the marker the loop stop counts", r.content.startswith("[BLOCKED:"), True)
    check("tool_call_id kept", r.tool_call_id, f"c{N + M}")
    ran.clear()
    r = call(mw, "impl_status")
    check("impl_status is never refused", (ran, "BLOCKED" in r.content), (["impl_status"], False))
    r = call(mw, "read_text_file")
    check("and does not reset the count", r.content.startswith("[BLOCKED:"), True)

    print("== reset on a pipeline call")
    ran.clear()
    r = call(mw, "impl_continue")
    check("the pipeline tool runs while others are refused", (ran, r.content), (["impl_continue"], '{"ok": true}'))
    r = call(mw, "read_text_file")
    check("after it, reads run again with no note", r.content, '{"ok": true}')

    print("== a finished pipeline is reported, not run")
    write(work / "verification_result.json", {"checked_at": "9999", "accepted": True,
                                              "verdict": {"ok": True, "passed": True}})
    mw = da.build_impl_progress_middleware(out)
    for i in range(N):
        r = call(mw, "read_text_file", i)
    check("the note says there is nothing left to run", "nothing left to run" in r.content, True)

    print("== outside implementation studies")
    for mode in ("surrogate", "solver", ""):
        write(out / "study_mode.json", {"mode": mode})
        mw = da.build_impl_progress_middleware(out)
        rs = [call(mw, "read_text_file", i) for i in range(N + M + 5)]
        check(f"mode {mode or 'unset'}: no note, no refusal", all(x.content == '{"ok": true}' for x in rs), True)
    (out / "study_mode.json").unlink()
    mw = da.build_impl_progress_middleware(out)
    rs = [call(mw, "read_text_file", i) for i in range(N + M + 5)]
    check("no study_mode.json: untouched", all(x.content == '{"ok": true}' for x in rs), True)

    print("== end to end: a manager paging a file forever")
    from langchain.agents import create_agent
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult
    from cfd_langgraph.llm import caching as cm

    write(out / "study_mode.json", {"mode": "implementation"})
    write(work / "verification_result.json", {"checked_at": "9999", "accepted": False,
                                              "verdict": {"ok": True, "passed": False}})
    turns = []
    class _Pager(BaseChatModel):
        @property
        def _llm_type(self): return "pager"
        def bind_tools(self, tools, **kw): return self
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            turns.append(1)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[
                {"name": "read_text_file", "args": {"offset": len(turns)}, "id": f"p{len(turns)}"}]))])

    reads = []
    def read_text_file(offset: int) -> dict:
        """Read part of a file."""
        reads.append(offset)
        return {"content": f"line {offset}"}
    agent = create_agent(_Pager(), tools=[mt._with_progress(read_text_file)],
                         middleware=[cm.build_loop_control_middleware(refusal_stop=30),
                                     da.build_impl_progress_middleware(out)])
    final = agent.invoke({"messages": [HumanMessage(content="go")]}, {"recursion_limit": 1000})
    check(f"reads stop at {N + M - 1}", len(reads), N + M - 1)
    check("then the run is stopped as stuck", final["messages"][-1].content.startswith("Stopped:"), True)
    check("well before the recursion limit", len(turns) < N + M + 40, True)

print()
if fails:
    print(f"FAILED: {len(fails)}")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("all passed")
