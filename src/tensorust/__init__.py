"""Python clients for Tensorust APIs.

Paid APIs (typed clients generated from each service's OpenAPI spec):

- :mod:`tensorust.feed` (:class:`~tensorust.feed.Feed`): US restricted-parties screening, https://feed.tensorust.com
- :mod:`tensorust.prices` (:class:`~tensorust.prices.Prices`): llm-prices Pro, https://prices.tensorust.com
- :mod:`tensorust.uas` (:class:`~tensorust.uas.UAS`): drone Remote ID and MISB, https://uas.tensorust.com
- :mod:`tensorust.sbom`, :mod:`tensorust.budget`, :mod:`tensorust.fin`, :mod:`tensorust.scout`: Tensorust Pro

Agent tools: :mod:`tensorust.tools` (OpenAI and Anthropic function calling) and
:mod:`tensorust.integrations` (LangChain, LlamaIndex, CrewAI).

AI Spend: :class:`tensorust.Spend` (free :meth:`~tensorust.Spend.audit` of usage exports; spend by team,
savings plan, anomalies and budgets with a plan key) and the ``tensorust spend-audit`` command.

Also :class:`tensorust.Router` (LLM spend router and grounding check) and :class:`tensorust.KYB`.
Standard library only.
"""
from __future__ import annotations

from ._http import VERSION as __version__
from ._http import TensorustError
from .kyb import KYB, screen
from .router import Router, check_grounding
from .spend import Spend

__all__ = ["KYB", "Router", "Spend", "TensorustError", "__version__", "check_grounding", "screen"]
