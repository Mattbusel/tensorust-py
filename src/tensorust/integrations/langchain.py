"""LangChain tools for Tensorust APIs (``pip install "tensorust[langchain]"``).

    from tensorust.integrations.langchain import get_tools
    agent = create_agent("anthropic:claude-sonnet-4-6", tools=get_tools(products=["feed", "prices"]))
"""
from __future__ import annotations

from typing import Any, Iterable, List, Optional

from ..tools import Toolbox, call_tool, result_text, select
from ._schema import model_for


def get_tools(names: Optional[Iterable[str]] = None, products: Optional[Iterable[str]] = None,
              toolbox: Optional[Toolbox] = None) -> List[Any]:
    from langchain_core.tools import StructuredTool

    out = []
    for t in select(names, products):
        def run(_name: str = t.name, **kwargs: Any) -> str:
            args = {k: v for k, v in kwargs.items() if v is not None}
            return result_text(call_tool(_name, args, toolbox))

        out.append(StructuredTool.from_function(func=run, name=t.name, description=t.description,
                                                args_schema=model_for(t.name, t.parameters)))
    return out
