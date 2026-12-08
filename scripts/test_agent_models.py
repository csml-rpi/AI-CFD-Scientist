"""Per-agent models (CFD_SCIENTIST_AGENT_MODELS), one property at a time.

  1. the setting is read as written, and a malformed entry is refused
  2. its providers are exactly the ones create_langchain_llm has a branch for
  3. an agent is found by the name the token log uses: the name a model is
     built for, else the manager tool it runs in, else its stage; a script a
     stage starts takes its own entry, else the stage's
  4. create_langchain_llm builds the chosen provider and model, with the
     right effort, and builds the study's own model for everyone else
  5. the model the manager's tools share is chosen for the tool that asks
  6. without the setting nothing changes
  7. the token log records the provider and model actually used

No network and no provider login: the two subscription clients are replaced
by stubs that record what they were asked to build.
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

for key in ("CFD_SCIENTIST_STAGE", "CFD_SCIENTIST_STAGE_OWNER", "CFD_SCIENTIST_AGENT_MODELS"):
    os.environ.pop(key, None)
os.environ.update(CFD_SCIENTIST_LLM_PROVIDER="openai-codex", CFD_SCIENTIST_MODEL="gpt-study",
                  CFD_SCIENTIST_EFFORT="xhigh")

from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, LLMResult  # noqa: E402

from cfd_langgraph.llm import agent_models as am  # noqa: E402
from cfd_langgraph.llm import factory  # noqa: E402
from cfd_langgraph.llm import token_usage_logger as tul  # noqa: E402

SETTING = am.SETTING
fails = []


def check(label, got, want):
    if got == want:
        print(f"  ok    {label}")
    else:
        print(f"  FAIL  {label}\n        got={got!r}\n        want={want!r}")
        fails.append(label)


def raises(label, fn, words):
    try:
        fn()
    except ValueError as exc:
        check(label, words in str(exc), True)
        return
    check(label, "no error", f"ValueError mentioning {words!r}")


@contextlib.contextmanager
def env(**values):
    old = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def stage(name):
    return env(CFD_SCIENTIST_STAGE=name, CFD_SCIENTIST_STAGE_OWNER=name)


# ------------------------------------------------------------------ 1. parsing
print("1. the setting")
t = am.parse("paper_unified=claude-code:claude-y@high; tool:run_case_native = gemini:gemini-x,\n"
             "code_mod_agentic=bedrock:arn:aws:bedrock:us-east-1:1:inference-profile/m:0\n"
             "viz=anthropic:claude-v@20250101")
check("four entries", sorted(t), ["code_mod_agentic", "paper_unified", "tool:run_case_native", "viz"])
check("provider, model and effort", (t["paper_unified"].provider, t["paper_unified"].model, t["paper_unified"].effort),
      ("claude-code", "claude-y", "high"))
check("no effort given", t["tool:run_case_native"].effort, None)
check("a model id with ':' is kept whole", t["code_mod_agentic"].model, "arn:aws:bedrock:us-east-1:1:inference-profile/m:0")
check("'@' that is not an effort stays in the model", (t["viz"].model, t["viz"].effort), ("claude-v@20250101", None))
check("empty setting", am.parse("  ;, \n"), {})
raises("no '='", lambda: am.parse("paper_unified"), "is not <agent>=<provider>:<model>")
raises("no provider", lambda: am.parse("viz=claude-y"), "is not <agent>=<provider>:<model>")
raises("unknown provider", lambda: am.parse("viz=claude:claude-y"), "is not one of")
raises("no model before the effort", lambda: am.parse("viz=claude-code:@high"), "names no model")
raises("an agent named twice", lambda: am.parse("viz=openai:a; viz=openai:b"), "named twice")
raises("an effort for a provider that takes none", lambda: am.parse("viz=openai:gpt-x@high"), "takes no effort")

# ----------------------------------------------------- 2. providers in the factory
print("2. providers")
src = (ROOT / "src/cfd_langgraph/llm/factory.py").read_text()
body = src[src.index("def create_langchain_llm("):]
names = set(re.findall(r'provider == "([a-z-]+)"', body))
for group in re.findall(r"provider in \{([^}]*)\}", body):
    names |= set(re.findall(r'"([a-z-]+)"', group))
check("the setting's providers are the factory's branches", sorted(am.PROVIDERS), sorted(names))
heads = list(re.finditer(r'\n        if provider (?:== "([a-z-]+)"|in \{([^}]*)\}):', body))
ignore = set()
for i, h in enumerate(heads):
    branch = body[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(body)]
    if "effort" not in branch:
        ignore |= {h.group(1)} if h.group(1) else set(re.findall(r'"([a-z-]+)"', h.group(2)))
check("the providers refused an effort are those whose branch takes none", sorted(am.NO_EFFORT), sorted(ignore))

# ------------------------------------------------------------- 3. agent names
print("3. which entry applies")
TABLE = "manager=claude-code:m1; tool:run_case_native=claude-code:m2; paper_unified=claude-code:m3; " \
        "code_mod_agentic=claude-code:m4; open_ended_discovery=claude-code:m5"
with env(**{SETTING: TABLE}):
    def picked(agent=""):
        found = am.choice_for(agent)
        return found and found[1].model
    with stage("unattributed"):
        check("a model built for an agent", picked("manager"), "m1")
        check("an agent the setting does not name", picked("case-runner"), None)
        with tul.caller_scope("tool:run_case_native"):
            check("a manager tool's own model", picked(), "m2")
            check("a named agent inside a tool keeps its name", picked("manager"), "m1")
    with stage("paper_unified"):
        check("a stage", picked(), "m3")
    with stage("open_ended_discovery/code_mod_agentic"):
        check("a script started by a stage takes its own entry", picked(), "m4")
    with stage("open_ended_discovery/viz"):
        check("else the stage's that started it", picked(), "m5")
    with stage("interpret"):
        check("a stage the setting does not name", picked(), None)
check("names tried, most specific first", am.candidates("a/b/c"), ["a/b/c", "c", "a/b", "a"])
with env(**{SETTING: None}):
    check("no setting", am.choice_for("manager"), None)

# --------------------------------------------------------------- 4. the factory
print("4. create_langchain_llm")
built = []


def stub(provider):
    def make(model_name, temperature, effort=None, handler=None):
        built.append({"provider": provider, "model": model_name, "effort": effort, "handler": handler})
        return built[-1]
    return make


factory._create_codex_oauth_chat_model = stub("openai-codex")
factory._create_claude_code_chat_model = stub("claude-code")
TABLE = ("paper_unified=claude-code:claude-y; interpret=claude-code:claude-z@max; "
         "analyze=openai-codex:gpt-other; viz=claude-code:claude-w@xhigh")
with env(**{SETTING: TABLE}):
    with stage("manager-stage"):
        got = factory.create_langchain_llm("gpt-study", agent="manager")
        check("an agent not named: the study's model and effort",
              (got["provider"], got["model"], got["effort"]), ("openai-codex", "gpt-study", "xhigh"))
    with stage("paper_unified"), contextlib.redirect_stderr(io.StringIO()) as err:
        got = factory.create_langchain_llm("gpt-study")
        factory.create_langchain_llm("gpt-study")
        paper_handler = got["handler"]
        check("another provider: its model, at its own default effort",
              (got["provider"], got["model"], got["effort"]), ("claude-code", "claude-y", None))
        check("the console says so once", err.getvalue().count("[llm] paper_unified runs on claude-code:claude-y"), 1)
    with stage("interpret"):
        got = factory.create_langchain_llm("gpt-study")
        check("an effort of its own", (got["provider"], got["model"], got["effort"]), ("claude-code", "claude-z", "max"))
    with stage("analyze"):
        got = factory.create_langchain_llm("gpt-study")
        check("the study's provider keeps the study's effort", (got["model"], got["effort"]), ("gpt-other", "xhigh"))
        got = factory.create_langchain_llm("gpt-study", effort="low")
        check("... or the effort the code asked for", got["effort"], "low")
    with stage("viz"):
        raises("an effort the provider refuses, named by its entry", lambda: factory.create_langchain_llm("gpt-study"),
               "CFD_SCIENTIST_AGENT_MODELS entry 'viz': effort='xhigh' is not supported by provider 'claude-code'")

# ------------------------------------------------- 5. the tools' shared model
print("5. the model the manager's tools share")
TABLE = ("manager=claude-code:claude-m; tool:run_case_native=claude-code:claude-t; "
         "tool:foam_parse_requirement=claude-code:claude-p; tool:foam_review_errors=claude-code:claude-p")
with env(**{SETTING: TABLE}), stage("manager"), contextlib.redirect_stderr(io.StringIO()) as err:
    shared = am.per_agent(lambda: factory.create_langchain_llm("gpt-study", temperature=0.0))
    with tul.caller_scope("tool:run_case_native"):
        a = shared()
        check("a tool with an entry: its own model", (a["provider"], a["model"]), ("claude-code", "claude-t"))
        check("... built once", shared() is a, True)
    with tul.caller_scope("tool:fetch_literature"):
        b = shared()
        check("a tool without one: the study's model, not the manager's",
              (b["provider"], b["model"]), ("openai-codex", "gpt-study"))
    with tul.caller_scope("tool:run_mesh_gate"):
        check("tools without entries share one model", shared() is b, True)
    with tul.caller_scope("tool:foam_parse_requirement"):
        p1 = shared()
    with tul.caller_scope("tool:foam_review_errors"):
        check("two tools with the same entry share its model", shared() is p1, True)
    check("... and each says it runs on it",
          [err.getvalue().count(f"[llm] tool:{n} runs on claude-code:claude-p")
           for n in ("foam_parse_requirement", "foam_review_errors")], [1, 1])
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    with tul.caller_scope("tool:run_case_native"), ThreadPoolExecutor(1) as pool:
        got = pool.submit(contextvars.copy_context().run, shared).result()
        check("a worker started in the tool's context keeps the tool's model", got is a, True)
with env(**{SETTING: None}), stage("manager"):
    shared = am.per_agent(lambda: factory.create_langchain_llm("gpt-study", temperature=0.0))
    with tul.caller_scope("tool:run_case_native"):
        a = shared()
    with tul.caller_scope("tool:fetch_literature"):
        check("without the setting every tool shares one, as before", shared() is a, True)
tools_src = (ROOT / "src/cfd_langgraph/manager/tools.py").read_text()
check("the tools' model is built per agent", "foam_llm = _agent_models.per_agent(" in tools_src, True)
check("... and every use asks for it at call time", re.findall(r"\bfoam_llm\b(?!\(|\s*=)", tools_src), [])
check("the requirement writer starts its workers in its own context",
      (re.findall(r"pool\.map\(_one_study", tools_src),
       len(re.findall(r"pool\.submit\(contextvars\.copy_context\(\)\.run, _one_study", tools_src))),
      ([], 1))
check("the mesh gate starts its side-by-side levels in its own context",
      (re.findall(r"pool\.submit\(_level", tools_src), len(re.findall(r"pool\.submit\(contextvars\.copy_context\(\)\.run, _level", tools_src))),
      ([], 2))

# ------------------------------------------------------------ 6. no setting
print("6. without the setting")
with env(**{SETTING: None}), stage("paper_unified"):
    got = factory.create_langchain_llm("gpt-study")
    check("the study's model", (got["provider"], got["model"], got["effort"]), ("openai-codex", "gpt-study", "xhigh"))
    check("the shared token handler, as before", got["handler"] is factory._SHARED_TOKEN_HANDLER, True)
    got = factory.create_langchain_llm("gpt-study", agent="manager")
    check("a labelled agent's handler names no provider of its own",
          (got["handler"].agent, got["handler"].provider, got["handler"].model), ("manager", "", ""))

# --------------------------------------------------------------- 7. the log
print("7. the token log")
log = Path(tempfile.mkdtemp()) / "llm_token_usage.json"


def one_call(handler):
    msg = AIMessage(content="ok", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
    handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]], llm_output={}))
    rows = [json.loads(line) for line in log.with_name("llm_token_usage_calls.jsonl").read_text().splitlines()]
    return rows[-1]


with env(CFD_TOKEN_LOG_PATH=str(log)), stage("paper_unified"):
    row = one_call(paper_handler)
    check("a call of an agent with a model of its own",
          (row["agent"], row["provider"], row["model"]), ("paper_unified", "claude-code", "claude-y"))
    row = one_call(factory._SHARED_TOKEN_HANDLER)
    check("a call on the study's model", (row["provider"], row["model"]), ("openai-codex", "gpt-study"))

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("all passed")
