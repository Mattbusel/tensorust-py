"""Tensorust APIs as tools for AI agents.

One list of tool definitions (name, description, JSON Schema parameters) with ready-made shapes for each
function-calling API and agent framework:

- :func:`openai_tools` / :func:`anthropic_tools`: tool lists for the OpenAI (Chat Completions and Responses)
  and Anthropic Messages APIs, and :func:`call_tool` to run the call the model asked for.
- ``tensorust.integrations.langchain``, ``.llamaindex`` and ``.crewai``: native tools for those frameworks
  (``pip install "tensorust[langchain]"`` and so on).

Keys come from the environment (``TENSORUST_FEED_API_KEY``, ``TENSORUST_PRICES_API_KEY``,
``TENSORUST_UAS_API_KEY``, ``TENSORUST_SBOM_API_KEY``, ``TENSORUST_BUDGET_API_KEY``,
``TENSORUST_SCOUT_API_KEY``, ``TENSORUST_SPEND_API_KEY``,
or ``TENSORUST_API_KEY``) or from a :class:`Toolbox` you build yourself. A tool
whose API has no key answers with the error and the link to get one, so the model can tell the user.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Union

from ._http import Json, TensorustError

MAX_RESULT_CHARS = 24_000


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    parameters: Dict[str, Any]
    product: str
    run: Callable[[Toolbox, Dict[str, Any]], Any]


class Toolbox:
    """Holds one client per product, created on first use. Pass clients to use your own keys or transport."""

    def __init__(self, **clients: Any) -> None:
        self._clients: Dict[str, Any] = dict(clients)

    def client(self, product: str) -> Any:
        if product not in self._clients:
            from . import budget, feed, prices, router, sbom, scout, spend, uas

            classes: Dict[str, Callable[[], Any]] = {
                "feed": feed.Feed, "prices": prices.Prices, "uas": uas.UAS, "sbom": sbom.SBOM,
                "budget": budget.Budget, "scout": scout.Scout, "router": router.Router,
                "spend": spend.Spend}
            cls = classes[product]
            self._clients[product] = cls()
        return self._clients[product]


def _obj(props: Dict[str, Any], required: Iterable[str] = ()) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": False}


_S = {"type": "string"}
_POINT = {
    "type": "object",
    "properties": {"lat": {"type": "number"}, "lon": {"type": "number"},
                   "alt_m": {"type": "number", "description": "Altitude above MSL, metres"},
                   "height_m": {"type": "number", "description": "Height above ground, metres"}},
    "required": ["lat", "lon"],
}

TOOLS: List[ToolDef] = [
    ToolDef(
        "tensorust_screen_restricted_party",
        "Screen a business against US restricted-party lists (DoD 1260H, Section 889, FCC Covered List, UFLPA, "
        "BIOSECURE, OFAC SDN and Consolidated) and companies those parties own or control. Returns a decision "
        "(hit, review or clear) with reasons and the lists checked. Evidence for a compliance review, not a "
        "determination.",
        _obj({"name": {**_S, "description": "Legal or trading name of the business"},
              "country": {**_S, "description": "ISO 3166-1 alpha-2 country code, optional"},
              "as_of": {**_S, "description": "YYYY-MM-DD: answer as the lists stood on that date, optional"}},
             ["name"]),
        "feed",
        lambda tb, a: tb.client("feed").screen(a["name"], country=a.get("country"), as_of=a.get("as_of")),
    ),
    ToolDef(
        "tensorust_screen_restricted_parties_batch",
        "Screen up to 25 businesses at once against the same US restricted-party lists; results in input order.",
        _obj({"names": {"type": "array", "items": _S, "minItems": 1, "maxItems": 25}}, ["names"]),
        "feed",
        lambda tb, a: tb.client("feed").screen_post({"entities": [{"name": n} for n in a["names"][:25]]}),
    ),
    ToolDef(
        "tensorust_restricted_party_exposure",
        "Ownership exposure of a business: whether listed parties own or control it (OFAC 50 Percent Rule, BIS "
        "Affiliates Rule) and the ownership path.",
        _obj({"name": {**_S, "description": "Business name"}}, ["name"]),
        "feed",
        lambda tb, a: tb.client("feed").exposure(name=a["name"]),
    ),
    ToolDef(
        "tensorust_restricted_party_as_of",
        "Point-in-time evidence: was this business on a US restricted list on a given date? Returns a signed "
        "evidence record an auditor can verify later.",
        _obj({"name": _S, "date": {**_S, "description": "YYYY-MM-DD"}}, ["name", "date"]),
        "feed",
        lambda tb, a: tb.client("feed").as_of(name=a["name"], date=a["date"]),
    ),
    ToolDef(
        "tensorust_kyb_check",
        "KYB check in one call: a company, its owners and its officers against the OFAC SDN and non-SDN, UN "
        "Security Council, EU, UK, Canada and Australia sanctions lists and the US restricted lists, with known and "
        "declared ownership tested under the OFAC 50 Percent Rule and the EU and UK ownership-and-control rules. "
        "Decision hit/review/clear with reasons. Needs a global plan key (TENSORUST_FEED_API_KEY).",
        _obj({"company": {**_S, "description": "Company legal name"},
              "country": {**_S, "description": "Company ISO 3166-1 alpha-2 country, optional"},
              "owners": {"type": "array", "maxItems": 50, "description": "Owners with their share",
                         "items": {"type": "object", "required": ["name"],
                                   "properties": {"name": _S, "type": {"type": "string", "enum": ["person", "company"]},
                                                  "pct": {"type": "number"}, "country": _S, "dob": _S}}},
              "officers": {"type": "array", "maxItems": 50, "description": "Directors and officers",
                           "items": {"type": "object", "required": ["name"],
                                     "properties": {"name": _S, "role": _S, "country": _S, "dob": _S}}}},
             ["company"]),
        "feed",
        lambda tb, a: tb.client("feed").kyb_check({
            "company": {"name": a["company"], **({"country": a["country"]} if a.get("country") else {})},
            "owners": a.get("owners") or [], "officers": a.get("officers") or []}),
    ),
    ToolDef(
        "tensorust_llm_price",
        "Current API price of one LLM (per 1M input, output, cached and batch tokens) and its capabilities, "
        "from the hourly-refreshed llm-prices table.",
        _obj({"provider": {**_S, "description": "Provider id, e.g. openai, anthropic, google"},
              "model": {**_S, "description": "Model id, e.g. gpt-4o"}}, ["provider", "model"]),
        "prices",
        lambda tb, a: tb.client("prices").get_price(a["provider"], a["model"]),
    ),
    ToolDef(
        "tensorust_llm_price_search",
        "Search the LLM API price table by provider and/or text; returns matching models with prices.",
        _obj({"provider": _S, "q": {**_S, "description": "Text to match in model ids and names"}}),
        "prices",
        lambda tb, a: tb.client("prices").list_prices(provider=a.get("provider"), q=a.get("q")),
    ),
    ToolDef(
        "tensorust_llm_price_changes",
        "Recent LLM API price changes (new models, price cuts and rises, retirements), newest data with a cursor.",
        _obj({"provider": _S, "model": _S, "limit": {"type": "integer", "minimum": 1, "maximum": 200}}),
        "prices",
        lambda tb, a: tb.client("prices").list_changes(provider=a.get("provider"), model=a.get("model"),
                                                       limit=a.get("limit")),
    ),
    ToolDef(
        "tensorust_uas_airspace_check",
        "Check drone positions against live FAA airspace (controlled airspace, TFRs, restricted and prohibited "
        "areas, stadiums and other no-drone zones). Returns the hits per point.",
        _obj({"points": {"type": "array", "items": _POINT, "minItems": 1, "maxItems": 500}}, ["points"]),
        "uas",
        lambda tb, a: tb.client("uas").airspace_check({"points": a["points"]}),
    ),
    ToolDef(
        "tensorust_uas_remote_id_analyze",
        "Analyze decoded drone Remote ID records from one or more receivers: fuses tracks, scores spoofing and "
        "cloning, checks FAA airspace and grades Part 89 compliance.",
        _obj({"records": {"type": "array", "items": {"type": "object"},
                          "description": "Remote ID records; t_ms required, other ASTM F3411 fields optional"},
              "receivers": {"type": "array", "items": {"type": "object"},
                            "description": "Receivers: id, lat, lon"}}, ["records"]),
        "uas",
        lambda tb, a: tb.client("uas").rid_analyze(body={"records": a["records"], "receivers": a.get("receivers")}),
    ),
    ToolDef(
        "tensorust_sbom_verify_receipt",
        "Verify a Tensorust SBOM release receipt (hash and Ed25519 signature). No key needed.",
        _obj({"receipt": {"type": "object", "description": "The receipt object: body, hash, signature, public_key"}},
             ["receipt"]),
        "sbom",
        lambda tb, a: tb.client("sbom").sbom_verify({"receipt": a["receipt"]}),
    ),
    ToolDef(
        "tensorust_budget_check",
        "Check how much LLM budget is left for a scope (team, project or agent) before spending more.",
        _obj({"scope": {**_S, "description": "Budget scope name, optional"}}),
        "budget",
        lambda tb, a: tb.client("budget").budget_check(scope=a.get("scope")),
    ),
    ToolDef(
        "tensorust_scout_before",
        "Before running a shell command, ask Scout what happened when agents on this team ran it before: "
        "known failures, fixes and shared procedures.",
        _obj({"command": {**_S, "description": "The command you are about to run"},
              "repo": {**_S, "description": "Repository name, optional"}}, ["command"]),
        "scout",
        lambda tb, a: tb.client("scout").scout_before(a["command"], repo=a.get("repo")),
    ),
    ToolDef(
        "tensorust_route_model",
        "Pick the cheapest LLM predicted to answer this prompt as well as the baseline model. Returns the chosen "
        "model id, its ids on OpenRouter, Vercel AI Gateway, LiteLLM, Bedrock and Cloudflare, the estimated "
        "saving and every candidate's predicted quality and cost. Works without a key as a rate-limited demo.",
        _obj({"prompt": {**_S, "description": "The prompt to route"},
              "models": {"type": "array", "items": _S,
                         "description": "Candidate model ids, e.g. openai/gpt-4o-mini; optional"},
              "baseline": {**_S, "description": "The model you would otherwise call, default openai/gpt-4o"}},
             ["prompt"]),
        "router",
        lambda tb, a: tb.client("router").route(a["prompt"], a.get("models"),
                                                baseline=a.get("baseline") or "openai/gpt-4o"),
    ),
    ToolDef(
        "tensorust_check_grounding",
        "Check whether an answer states numbers or names that its source text does not contain. Returns a "
        "hallucination probability, a flag and the unsupported numbers and names. Works without a key as a "
        "rate-limited demo.",
        _obj({"source": {**_S, "description": "The documents, RAG context or tool output the answer should rest on"},
              "answer": {**_S, "description": "The answer to check"},
              "question": {**_S, "description": "The question asked, optional"}}, ["source", "answer"]),
        "router",
        lambda tb, a: tb.client("router").check_grounding(a["source"], a["answer"], a.get("question")),
    ),
    ToolDef(
        "tensorust_audit_ai_spend",
        "Free AI spend audit. Give it the contents of an OpenAI or Anthropic usage export, AWS Cost and Usage "
        "Report (Bedrock), Google Cloud billing export (Vertex AI), Azure cost export (Azure OpenAI), OpenRouter "
        "activity, or a CSV with date, model, input_tokens, output_tokens. Returns the monthly AI spend and how "
        "much can be saved per month and per year. No key needed.",
        _obj({"export": {**_S, "description": "The export file's contents (CSV or JSON text)"}}, ["export"]),
        "spend",
        lambda tb, a: tb.client("spend").audit(a["export"], channel="agent-tools"),
    ),
    ToolDef(
        "tensorust_ai_spend_savings",
        "AI Spend plan: each AI workload's recommended model and levers (routing, prompt caching, batch) with "
        "current, recommended and saved monthly dollars, from the connected OpenAI, Anthropic, Bedrock, Vertex AI, "
        "Azure OpenAI and OpenRouter accounts. Needs TENSORUST_SPEND_API_KEY.",
        _obj({}),
        "spend",
        lambda tb, a: tb.client("spend").savings(),
    ),
    ToolDef(
        "tensorust_ai_spend_overview",
        "AI Spend plan: month-to-date AI spend, forecast, and spend by team, project, API key, model and provider. "
        "Needs TENSORUST_SPEND_API_KEY.",
        _obj({}),
        "spend",
        lambda tb, a: tb.client("spend").overview(),
    ),
]

_BY_NAME = {t.name: t for t in TOOLS}

_GET_KEY = {
    "feed": "https://tensorust.com/restricted-parties?channel=agents",
    "prices": "https://prices.tensorust.com/checkout?plan=pro&interval=month&channel=agents",
    "uas": "https://uas.tensorust.com/api/checkout?plan=pro&channel=agents",
    "sbom": "https://sbom.tensorust.com/api/checkout?product=sbom&plan=pro&channel=agents",
    "budget": "https://budget.tensorust.com/api/checkout?product=budget&plan=pro&channel=agents",
    "scout": "https://scout.tensorust.com/api/checkout?product=scout&plan=pro&channel=agents",
    "router": "https://router.tensorust.com/api/checkout?plan=pro&channel=agents",
    "spend": "https://spend.tensorust.com/checkout?plan=team&channel=agents",
}


def select(names: Optional[Iterable[str]] = None, products: Optional[Iterable[str]] = None) -> List[ToolDef]:
    """Tool definitions, optionally only these names or products (feed, prices, uas, sbom, budget, scout)."""
    ns = set(names) if names is not None else None
    ps = set(products) if products is not None else None
    unknown = (ns or set()) - set(_BY_NAME)
    if unknown:
        raise KeyError(f"unknown tools: {sorted(unknown)}")
    return [t for t in TOOLS if (ns is None or t.name in ns) and (ps is None or t.product in ps)]


def openai_tools(names: Optional[Iterable[str]] = None, products: Optional[Iterable[str]] = None, *,
                 responses_api: bool = False) -> List[Dict[str, Any]]:
    """Tools for OpenAI Chat Completions (default) or the Responses API (``responses_api=True``)."""
    out = []
    for t in select(names, products):
        if responses_api:
            out.append({"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters})
        else:
            out.append({"type": "function",
                        "function": {"name": t.name, "description": t.description, "parameters": t.parameters}})
    return out


def anthropic_tools(names: Optional[Iterable[str]] = None,
                    products: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Tools for the Anthropic Messages API (``tools=`` parameter)."""
    return [{"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in select(names, products)]


def call_tool(name: str, arguments: Union[str, Mapping[str, Any], None], toolbox: Optional[Toolbox] = None) -> Json:
    """Run one tool call. ``arguments`` is the JSON string (OpenAI) or dict (Anthropic) the model produced.

    API errors come back as ``{"error": ..., "status": ...}`` (with ``get_key`` when a key is missing or
    not entitled) instead of raising, so the result can go straight back to the model.
    """
    t = _BY_NAME.get(name)
    if t is None:
        return {"error": f"unknown tool {name!r}"}
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except ValueError as e:
        return {"error": f"arguments are not valid JSON: {e}"}
    try:
        result = t.run(toolbox or _default(), args)
    except TensorustError as e:
        out: Json = {"error": str(e), "status": e.status}
        if e.status in (401, 402, 403):
            out["get_key"] = _GET_KEY[t.product]
        return out
    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"bad arguments for {name}: {e}"}
    return result if isinstance(result, dict) else {"result": result}


def result_text(result: Json, limit: int = MAX_RESULT_CHARS) -> str:
    """Serialize a tool result for a model, cut to ``limit`` characters."""
    s = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
    return s if len(s) <= limit else s[:limit] + '..."[truncated]"'


_toolbox: Optional[Toolbox] = None


def _default() -> Toolbox:
    global _toolbox
    if _toolbox is None:
        _toolbox = Toolbox()
    return _toolbox
