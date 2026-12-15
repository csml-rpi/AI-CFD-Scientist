"""A different language model for each agent: CFD_SCIENTIST_AGENT_MODELS.

One study can run its agents on different models, for example the manager on
Codex and the paper writer on Claude. The setting maps agent names to a
provider and a model, with an optional reasoning effort after "@":

    CFD_SCIENTIST_AGENT_MODELS="paper_unified=claude-code:claude-sonnet-4-6@high; interpret=gemini:gemini-3.8-flash"

Entries are separated by ";", "," or new lines. The provider is everything
before the first ":" (one of PROVIDERS), so a model id may itself contain ":"
(a Bedrock ARN). A trailing "@<effort>" is read as the effort only when it is
one of EFFORTS.

An agent's name is the one the token log files its calls under, the "agent"
column of the study's llm_token_usage_calls.jsonl: the name a model was built
for ("manager", "case-runner"), else the manager tool it runs in
("tool:run_case_native"), else the script's stage ("paper_unified",
"interpret"). A script started by another stage
("open_ended_discovery/code_mod_agentic") takes its own entry
("code_mod_agentic") if there is one, else that stage's.

Agents the setting does not name run as before, on CFD_SCIENTIST_LLM_PROVIDER,
CFD_SCIENTIST_MODEL and CFD_SCIENTIST_EFFORT. The setting reaches the scripts a
study starts because they inherit its environment.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

SETTING = "CFD_SCIENTIST_AGENT_MODELS"

# The providers create_langchain_llm has a branch for. An unknown name there
# would fall through to guessing the provider from the model string, so it is
# refused here instead.
PROVIDERS = ("bedrock", "openai", "openai-codex", "claude-code", "anthropic", "gemini", "google",
             "alcf", "vertex-endpoint", "vertex-openai", "glm")
# The providers whose client in create_langchain_llm takes no effort at all:
# an "@<effort>" for one of them would be dropped without a word, so it is
# refused instead.
NO_EFFORT = ("bedrock", "openai", "anthropic", "gemini", "google")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Choice:
    provider: str
    model: str
    effort: Optional[str] = None

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}" + (f"@{self.effort}" if self.effort else "")


def parse(text: str) -> Dict[str, Choice]:
    """The setting's entries by agent name. Raises ValueError on a malformed
    entry: a typo that quietly ran an agent on the default model would show
    only on the bill."""
    out: Dict[str, Choice] = {}
    for raw in re.split(r"[;,\n]", text or ""):
        entry = raw.strip()
        if not entry:
            continue
        name, eq, value = (part.strip() for part in entry.partition("="))
        provider, colon, model = (part.strip() for part in value.partition(":"))
        provider = provider.lower()
        if not (eq and name and colon and provider and model):
            raise ValueError(f"{SETTING}: {entry!r} is not <agent>=<provider>:<model>[@<effort>]")
        if provider not in PROVIDERS:
            raise ValueError(f"{SETTING}: provider {provider!r} in {entry!r} is not one of {', '.join(PROVIDERS)}")
        effort = None
        head, at, tail = model.rpartition("@")
        if at and tail.strip().lower() in EFFORTS:
            model, effort = head.strip(), tail.strip().lower()
            if not model:
                raise ValueError(f"{SETTING}: {entry!r} names no model")
            if provider in NO_EFFORT:
                raise ValueError(f"{SETTING}: {entry!r}: provider {provider!r} takes no effort, "
                                 f"so '@{effort}' would be ignored; drop it")
        if name in out:
            raise ValueError(f"{SETTING}: agent {name!r} is named twice")
        out[name] = Choice(provider, model, effort)
    return out


def configured() -> Dict[str, Choice]:
    return parse(os.environ.get(SETTING, ""))


def agent_name(agent: str = "") -> str:
    """The name the token log will file this agent's calls under."""
    from .token_usage_logger import current_caller, current_stage

    return (agent or "").strip() or current_caller() or current_stage()


def choice_for(agent: str = "") -> Optional[Tuple[str, Choice]]:
    """(the entry's name, its choice) for the agent building a model now, or
    None when the setting does not name it."""
    table = configured()
    if not table:
        return None
    for key in candidates(agent_name(agent)):
        if key in table:
            return key, table[key]
    return None


_ANNOUNCED: set = set()


def announce(agent: str, entry: str, choice: Choice) -> None:
    """Say once per process which agent runs on a model of its own, so the
    console shows the study's mix of models as it starts each agent."""
    key = (agent, str(choice))
    if key not in _ANNOUNCED:
        _ANNOUNCED.add(key)
        how = f"{SETTING} entry {entry!r}" if entry != agent else SETTING
        print(f"[llm] {agent} runs on {choice} ({how})", file=sys.stderr, flush=True)


def per_agent(build: Callable[[], Any]) -> Callable[[], Any]:
    """A model shared by several agents, chosen for whichever agent asks.

    The manager's tools share one model for the case writer and their other
    helpers. Built once when the tools are set up, it was chosen for the
    manager's stage: an entry for one tool never reached that tool, and an
    entry for the manager reached them all. The function returned here calls
    ``build`` (which must build through create_langchain_llm) when an agent
    first asks, so the choice is that agent's, and keeps one model per choice:
    without the setting every caller shares one, as before.
    """
    models: Dict[str, Any] = {}
    lock = threading.Lock()

    def get() -> Any:
        chosen = choice_for()
        key = str(chosen[1]) if chosen else ""
        if chosen:
            # A model already built for another agent says so for this one too.
            announce(agent_name(), *chosen)
        with lock:
            if key not in models:
                models[key] = build()
            return models[key]

    return get


def candidates(name: str) -> List[str]:
    """The entry names that apply to agent ``name``, most specific first: the
    name itself, then a script's own name ("code_mod_agentic" in
    "open_ended_discovery/code_mod_agentic"), then the stages that started it,
    nearest first. So an entry for a stage covers the scripts it starts,
    unless one of them has an entry of its own."""
    parts = [p for p in (name or "").split("/") if p]
    names = [name, parts[-1] if parts else ""] + ["/".join(parts[:i]) for i in range(len(parts) - 1, 0, -1)]
    out: List[str] = []
    for n in names:
        if n and n not in out:
            out.append(n)
    return out
