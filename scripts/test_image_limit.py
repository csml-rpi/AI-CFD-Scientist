#!/usr/bin/env python3
"""A request with more images than the model's server takes still gets through.

Vertex refuses a fifth image for Gemma 4 with a 400; about half the mesh
reviews of gemma4_test_20261224 failed on it. No network needed; with --live
one real request with 6 images goes to Gemma on Vertex.
Run: python scripts/test_image_limit.py [--live]
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult  # noqa: E402
from PIL import Image  # noqa: E402

from cfd_langgraph.llm import image_limit as L  # noqa: E402


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        sys.exit(1)


def message(colours):
    content = []
    for c in colours:
        buf = io.BytesIO()
        Image.new("RGB", (300, 200), c).save(buf, format="PNG")
        content += [{"type": "text", "text": f"Figure: {c}"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}]
    return HumanMessage(content=content)


def count(messages):
    return sum(1 for m in messages for b in m.content if b["type"] == "image_url")


SEEN = []


class Server(BaseChatModel):
    model: str = "m"

    @property
    def _llm_type(self):
        return "fake"

    def _take(self, messages):
        SEEN.append(count(messages))
        if SEEN[-1] > 4:
            raise ValueError(f"400 INVALID_ARGUMENT 'Expected a maximum of 4 images (inclusive); found {SEEN[-1]} images'")

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self._take(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="seen"))])

    def _stream(self, messages, stop=None, run_manager=None, **kw):
        self._take(messages)
        yield ChatGenerationChunk(message=AIMessageChunk(content="seen"))


six = ["red", "green", "blue", "yellow", "purple", "orange"]
llm = L.with_image_limit(Server)()
original = message(six)
check("".join(c.content for c in llm.stream([original])) == "seen" and SEEN == [6, 4], "a refused stream is sent again within the limit")
check(llm.invoke([message(six)]).content == "seen" and SEEN[-1] == 4 and len(SEEN) == 3, "the limit is remembered")
check(count([original]) == 6, "the caller's message is unchanged")
llm.invoke([message(six[:4])])
check(SEEN[-1] == 4, "four images go as they are")
check(L.limit_in_error(ValueError("maximum of 4096 tokens")) is None, "a token limit is not an image limit")

if "--live" in sys.argv:
    import os

    os.environ.update(CFD_SCIENTIST_LLM_PROVIDER="vertex-openai", CFD_SCIENTIST_MODEL="google/gemma-4-26b-a4b-it-maas")
    os.environ.pop("CFD_SCIENTIST_EFFORT", None)
    from cfd_langgraph.llm.factory import create_langchain_llm

    ask = message(six)
    ask.content = [{"type": "text", "text": "Name the colour of every picture below, in order."}] + [
        {**b, "text": "next picture"} if b["type"] == "text" else b for b in ask.content]
    model = create_langchain_llm(os.environ["CFD_SCIENTIST_MODEL"])
    got = str(model.invoke([ask]).content).lower()
    print("live:", got[:200].replace("\n", " "))
    at = [got.find(c) for c in six]
    check(-1 not in at and at == sorted(at), "Gemma saw all six pictures")
