"""CrewAI tools for Tensorust APIs (``pip install "tensorust[crewai]"``).

    from tensorust.integrations.crewai import get_tools
    analyst = Agent(role="Compliance analyst", tools=get_tools(products=["feed"]), ...)
"""
from __future__ import annotations

from typing import Any, Iterable, List, Optional

from ..tools import Toolbox, call_tool, result_text, select
from ._schema import model_for


def get_tools(names: Optional[Iterable[str]] = None, products: Optional[Iterable[str]] = None,
              toolbox: Optional[Toolbox] = None) -> List[Any]:
    from crewai.tools import BaseTool

    class TensorustTool(BaseTool):  # type: ignore[misc]
        tool_name: str = ""

        def _run(self, **kwargs: Any) -> str:
            return result_text(call_tool(self.tool_name, {k: v for k, v in kwargs.items() if v is not None}, toolbox))

    return [TensorustTool(name=t.name, tool_name=t.name, description=t.description,
                          args_schema=model_for(t.name, t.parameters)) for t in select(names, products)]
