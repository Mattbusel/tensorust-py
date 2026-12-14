"""LlamaIndex tools for Tensorust APIs (``pip install "tensorust[llamaindex]"``).

    from tensorust.integrations.llamaindex import get_tools
    agent = FunctionAgent(tools=get_tools(products=["feed"]), llm=llm)
"""
from __future__ import annotations

from typing import Any, Iterable, List, Optional

from ..tools import Toolbox, call_tool, result_text, select
from ._schema import model_for


def get_tools(names: Optional[Iterable[str]] = None, products: Optional[Iterable[str]] = None,
              toolbox: Optional[Toolbox] = None) -> List[Any]:
    from llama_index.core.tools import FunctionTool

    out = []
    for t in select(names, products):
        def run(_name: str = t.name, **kwargs: Any) -> str:
            args = {k: v for k, v in kwargs.items() if v is not None}
            return result_text(call_tool(_name, args, toolbox))

        out.append(FunctionTool.from_defaults(fn=run, name=t.name, description=t.description,
                                              fn_schema=model_for(t.name, t.parameters)))
    return out
