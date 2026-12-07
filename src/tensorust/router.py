"""Spend router and grounding check (https://router.tensorust.com).

The router picks, per request, the model predicted to hold answer quality at the lowest cost; your
provider keys never leave your process (only message text and candidate model ids are sent). The
grounding check scores whether an answer states numbers or names its source does not contain.

Fee: 20% of measured savings (baseline list price minus routed list price on the tokens used, reported
with :meth:`Router.report_usage`); no savings, no fee. Grounding: $0.50 per 1,000 checks. Without a
key both run as a rate-limited demo.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Union

from ._http import Json, Transport, _Api

DEFAULT_BASE_URL = "https://router.tensorust.com"
Message = Dict[str, Any]


class Router:
    def __init__(self, api_key: Optional[str] = None, base_url: str = DEFAULT_BASE_URL, timeout: float = 10.0,
                 transport: Optional[Transport] = None) -> None:
        key = api_key if api_key is not None else os.environ.get("TENSORUST_ROUTER_API_KEY")
        headers = {"authorization": f"Bearer {key}"} if key else {}
        self.has_key = bool(key)
        self._api = _Api(base_url, headers, timeout, transport)

    def route(self, messages: Union[str, Sequence[Message]], models: Optional[Sequence[str]] = None, *,
              baseline: str = "openai/gpt-4o", lambda_: Optional[float] = None,
              input_tokens: Optional[int] = None, request_hash: Optional[str] = None) -> Json:
        """Choose a model for this request.

        ``messages``: a prompt string or chat messages (``role``/``content``). ``models``: candidate ids
        or gateway aliases from :meth:`models`; without it, every catalog model estimated to cost no
        more than ``baseline`` is a candidate. Returns ``decision_id``, ``model`` (plus ``aliases`` for
        OpenRouter, Vercel, LiteLLM, Bedrock and Cloudflare ids), ``est_savings_usd`` and the candidates
        with their predicted quality and cost. Each candidate's ``quality_source`` is ``"sprout"``
        (measured on the SPROUT benchmark) or ``"arena"`` (estimated from the model's Arena rating;
        see :meth:`models` and :meth:`benchmark`).
        """
        body: Json = {"baseline": baseline, "models": list(models) if models else None, "lambda": lambda_,
                      "input_tokens": input_tokens, "request_hash": request_hash}
        if isinstance(messages, str):
            body["prompt"] = messages
        else:
            body["messages"] = [dict(m) for m in messages]
        return self._api.call("POST", "/v1/route", body)

    def report_usage(self, decision_id: str, input_tokens: int, output_tokens: int) -> Json:
        """Record the tokens the routed call used; returns measured savings, fee and what you keep. Needs a key."""
        return self._api.call("POST", "/v1/usage", {"decision_id": decision_id, "input_tokens": int(input_tokens),
                                                     "output_tokens": int(output_tokens)})

    def usage(self) -> Json:
        """Month-to-date decisions, measured savings and fee for this key."""
        return self._api.call("GET", "/v1/usage")

    def decide(self, request: Json) -> Json:
        """OpenAI Decisions API shape (``model: tensorust/route-1``), as Vercel AI Gateway sends it."""
        return self._api.call("POST", "/v1/decisions", {"model": "tensorust/route-1", **request})

    def models(self) -> Json:
        """Routable model ids with list prices (llm-prices), gateway aliases and the source of each
        model's quality estimate (``quality.source``: ``sprout`` measured, ``arena`` estimated)."""
        return self._api.call("GET", "/v1/models")

    def benchmark(self) -> Json:
        """Held-out benchmark results (SPROUT) behind the router's numbers, plus ``arena_estimates``:
        how well Arena-rated quality estimates held up on SPROUT models left out of the fit."""
        return self._api.call("GET", "/v1/benchmark")

    def check_grounding(self, source: str, answer: str, question: Optional[str] = None, *,
                        verify: bool = False) -> Json:
        """Score ``answer`` against ``source`` (RAG context, documents, tool output).

        Returns ``hallucination_probability``, ``flagged`` (at or above ``threshold``) and the
        ``unsupported`` numbers and names. Names and numbers in ``question`` count as supported.
        A short answer (10 words or fewer) that states an unsupported number or name is flagged;
        ``short_answer_rule`` says when that rule set the score. ``verify=True`` (key required)
        adds a model check on top of the free lexical one.
        """
        if not source or not answer:
            raise ValueError("source and answer are required")
        return self._api.call("POST", "/v1/grounding", {"source": source, "answer": answer, "question": question,
                                                        "verify": verify or None})


def check_grounding(source: str, answer: str, question: Optional[str] = None, *, api_key: Optional[str] = None,
                    verify: bool = False) -> Json:
    """Module-level shortcut for :meth:`Router.check_grounding`."""
    return Router(api_key=api_key).check_grounding(source, answer, question, verify=verify)
