"""AI Spend (https://spend.tensorust.com): AI/LLM spend management.

:meth:`Spend.audit` is free and needs no key: it audits an OpenAI or Anthropic usage export, AWS Cost and
Usage Report (Bedrock), Google Cloud billing export (Vertex AI), Azure cost export (Azure OpenAI), OpenRouter
activity, or a CSV with ``date, model, input_tokens, output_tokens``, and returns the monthly spend and how
much of it can be saved.

Everything else needs an account key (``asp_live_...``) from a Team or Business plan
(https://spend.tensorust.com/#pricing), passed as ``api_key`` or ``TENSORUST_SPEND_API_KEY``: spend by team,
project and key, the line-item savings plan, anomalies, budgets enforced against provider billing, and routing.

From the shell: ``tensorust spend-audit usage.csv`` (installed with ``pipx install tensorust``).
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional, Sequence, Union

from ._http import Json, Transport, _Api

DEFAULT_BASE_URL = "https://spend.tensorust.com"
Export = Union[str, bytes, Mapping[str, Any], Sequence[Any]]


def _payload(export: Export) -> tuple[bytes, str]:
    if isinstance(export, bytes):
        text = export.decode("utf-8-sig", "replace")
    elif isinstance(export, str):
        text = export
    else:
        return json.dumps(export).encode(), "application/json"
    stripped = text.lstrip()
    return text.encode(), "application/json" if stripped[:1] in ("{", "[") else "text/csv"


class Spend:
    def __init__(self, api_key: Optional[str] = None, base_url: str = DEFAULT_BASE_URL, timeout: float = 60.0,
                 transport: Optional[Transport] = None) -> None:
        key = api_key if api_key is not None else os.environ.get("TENSORUST_SPEND_API_KEY")
        headers = {"authorization": f"Bearer {key}"} if key else {}
        self.has_key = bool(key)
        self._api = _Api(base_url, headers, timeout, transport)

    # ---- free ----------------------------------------------------------------------------------

    def audit(self, export: Export, *, channel: str = "sdk-python") -> Json:
        """Free audit of a usage or billing export (file contents as str/bytes, or parsed JSON; up to 4 MB).

        Returns ``total_usd``, ``monthly_usd``, ``models``, ``savings_found_monthly_usd``,
        ``savings_found_yearly_usd``, ``savings_pct``, ``recommendations`` (how many) and ``unlock``
        (the plan that lists each recommendation with its dollars).
        """
        body, ctype = _payload(export)
        return self._api.call("POST", "/audit", query={"channel": channel}, raw_body=body, content_type=ctype)

    def audit_file(self, path: str, *, channel: str = "sdk-python") -> Json:
        """:meth:`audit` on a file on disk."""
        with open(path, "rb") as f:
            return self.audit(f.read(), channel=channel)

    # ---- plan (key) ----------------------------------------------------------------------------

    def me(self) -> Json:
        return self._api.call("GET", "/v1/me")

    def connections(self) -> Json:
        return self._api.call("GET", "/v1/connections")

    def connect(self, provider: str, **credentials: Any) -> Json:
        """Connect a provider account: ``openai``/``anthropic``/``openrouter`` (``admin_key``), ``bedrock``
        (``access_key_id``, ``secret_access_key``), ``vertex`` (``service_account``, ``billing_table``),
        ``azure`` (``tenant_id``, ``client_id``, ``client_secret``, ``subscription_id``). Optional ``label``."""
        return self._api.call("POST", "/v1/connections", {"provider": provider, **credentials})

    def remove_connection(self, connection_id: str) -> Json:
        return self._api.call("DELETE", f"/v1/connections/{connection_id}")

    def upload(self, export: Export, *, label: str = "upload") -> Json:
        body, ctype = _payload(export)
        return self._api.call("POST", "/v1/uploads", query={"label": label}, raw_body=body, content_type=ctype)

    def sync(self) -> Json:
        return self._api.call("POST", "/v1/sync")

    def settings(self) -> Json:
        return self._api.call("GET", "/v1/settings")

    def put_settings(self, settings: Mapping[str, Any]) -> Json:
        return self._api.call("PUT", "/v1/settings", settings)

    def overview(self) -> Json:
        """Month to date, forecast, daily series, and spend by team, project, key, model and provider."""
        return self._api.call("GET", "/v1/overview")

    def anomalies(self) -> Json:
        return self._api.call("GET", "/v1/anomalies")

    def savings(self) -> Json:
        """Each workload's recommended model and levers with current, recommended and saved monthly dollars."""
        return self._api.call("GET", "/v1/savings")

    def budgets(self, month: Optional[str] = None) -> Json:
        return self._api.call("GET", "/v1/budgets", query={"month": month})

    def set_budgets(self, caps: Mapping[str, Any], webhooks: Optional[Sequence[str]] = None) -> Json:
        body = {"caps": dict(caps), "webhooks": list(webhooks) if webhooks else None}
        return self._api.call("PUT", "/v1/budgets", body)

    def budget_check(self, scope: str = "*") -> Json:
        return self._api.call("GET", "/v1/budget/check", query={"scope": scope})

    def lease(self, scope: str, usd: float, ttl_seconds: int = 900) -> Json:
        """Reserve spend before a call. Raises :class:`~tensorust.TensorustError` (402) when a cap would be passed."""
        return self._api.call("POST", "/v1/budget/lease", {"scope": scope, "usd": usd, "ttl_seconds": ttl_seconds})

    def settle(self, lease: str, spent_usd: float, model: Optional[str] = None) -> Json:
        return self._api.call("POST", "/v1/budget/settle", {"lease": lease, "spent_usd": spent_usd, "model": model})

    def record(self, scope: str, usd: float) -> Json:
        return self._api.call("POST", "/v1/budget/record", {"scope": scope, "usd": usd})

    def route(self, messages: Union[str, Sequence[Mapping[str, Any]]], models: Optional[Sequence[str]] = None, *,
              baseline: str = "openai/gpt-4o") -> Json:
        body: Json = {"baseline": baseline, "models": list(models) if models else None}
        if isinstance(messages, str):
            body["prompt"] = messages
        else:
            body["messages"] = [dict(m) for m in messages]
        return self._api.call("POST", "/v1/route", body)

    def reports(self) -> Json:
        return self._api.call("GET", "/v1/reports")

    def report(self, month: str) -> Json:
        return self._api.call("GET", f"/v1/reports/{month}")

    def billing_portal(self) -> Json:
        return self._api.call("POST", "/v1/billing")
