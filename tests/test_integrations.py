"""Framework adapters: each builds native tools that run the same calls (skipped when the framework is absent)."""
from __future__ import annotations

import json
import os

import pytest

from tensorust import tools
from tensorust.prices import Prices


class Recorder:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append(url)
        return 200, json.dumps(self.payload).encode()


def _tb():
    rec = Recorder({"provider": "openai", "model": "gpt-4o", "input": 2.5, "output": 10})
    return rec, tools.Toolbox(prices=Prices("k", transport=rec))


def test_langchain_tools():
    pytest.importorskip("langchain_core")
    from tensorust.integrations.langchain import get_tools

    rec, tb = _tb()
    ts = get_tools(products=["prices"], toolbox=tb)
    t = next(x for x in ts if x.name == "tensorust_llm_price")
    assert set(t.args) == {"provider", "model"}
    out = json.loads(t.invoke({"provider": "openai", "model": "gpt-4o"}))
    assert out["input"] == 2.5 and rec.calls[0].endswith("/v1/prices/openai/gpt-4o")


def test_llamaindex_tools():
    pytest.importorskip("llama_index.core")
    from tensorust.integrations.llamaindex import get_tools

    rec, tb = _tb()
    t = next(x for x in get_tools(products=["prices"], toolbox=tb) if x.metadata.name == "tensorust_llm_price")
    assert "provider" in t.metadata.get_parameters_dict()["properties"]
    out = t.call(provider="openai", model="gpt-4o")
    assert json.loads(out.content)["output"] == 10


def test_crewai_tools():
    pytest.importorskip("crewai")
    from tensorust.integrations.crewai import get_tools

    rec, tb = _tb()
    t = next(x for x in get_tools(products=["prices"], toolbox=tb) if x.name == "tensorust_llm_price")
    out = t.run(provider="openai", model="gpt-4o")
    assert json.loads(out)["input"] == 2.5


@pytest.mark.skipif(os.environ.get("TENSORUST_LIVE") != "1" or not os.environ.get("TENSORUST_PRICES_API_KEY"),
                    reason="live")
def test_langchain_live():
    pytest.importorskip("langchain_core")
    from tensorust.integrations.langchain import get_tools

    t = next(x for x in get_tools(names=["tensorust_llm_price"]))
    assert "error" not in json.loads(t.invoke({"provider": "openai", "model": "gpt-4o"}))
