"""Dagster resource for Tensorust (``pip install "tensorust[dagster]"``).

    import dagster as dg
    from tensorust.dagster import TensorustResource

    @dg.asset
    def screened_vendors(tensorust: TensorustResource, vendors) -> list:
        return tensorust.screen_names([v["name"] for v in vendors])

    defs = dg.Definitions(
        assets=[screened_vendors],
        resources={"tensorust": TensorustResource(feed_api_key=dg.EnvVar("TENSORUST_FEED_API_KEY"))},
    )

Restricted-party screening (https://feed.tensorust.com), LLM API prices (https://prices.tensorust.com) and
LLM model routing (https://router.tensorust.com). Keys left empty are read from ``TENSORUST_<PRODUCT>_API_KEY``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

from dagster import ConfigurableResource
from pydantic import Field

BATCH = 25


class TensorustResource(ConfigurableResource):  # type: ignore[misc]
    """Tensorust API clients for Dagster assets and ops."""

    feed_api_key: Optional[str] = Field(default=None, description="Restricted Parties API key (urp_...).")
    prices_api_key: Optional[str] = Field(default=None, description="llm-prices Pro API key.")
    router_api_key: Optional[str] = Field(default=None, description="Spend Router API key (trk_...); optional.")

    def feed(self) -> Any:
        from .feed import Feed

        return Feed(self.feed_api_key)

    def prices(self) -> Any:
        from .prices import Prices

        return Prices(self.prices_api_key)

    def router(self) -> Any:
        from .router import Router

        return Router(self.router_api_key)

    def screen_names(self, names: Sequence[Union[str, Dict[str, Any]]], country: Optional[str] = None
                     ) -> List[Dict[str, Any]]:
        """Screen business names (or dicts with name/country/reference), 25 per call; one result per name with
        ``decision`` (hit, review or clear) and ``reasons``."""
        entities = []
        for n in names:
            e = dict(n) if isinstance(n, dict) else {"name": str(n)}
            if country and "country" not in e:
                e["country"] = country
            entities.append(e)
        client = self.feed()
        out: List[Dict[str, Any]] = []
        for i in range(0, len(entities), BATCH):
            out.extend(client.screen_post({"entities": entities[i:i + BATCH]}).get("results", []))
        return out

    def llm_price(self, provider: str, model: str) -> Dict[str, Any]:
        """Current API price of one LLM (USD per 1M tokens) and its capabilities."""
        return dict(self.prices().get_price(provider, model))

    def llm_prices(self, provider: Optional[str] = None, q: Optional[str] = None) -> Dict[str, Any]:
        """The live LLM API price table, optionally filtered by provider or text."""
        return dict(self.prices().list_prices(provider=provider, q=q))

    def route(self, prompt: str, models: Optional[Sequence[str]] = None, baseline: str = "openai/gpt-4o"
              ) -> Dict[str, Any]:
        """Cheapest model predicted to answer ``prompt`` as well as ``baseline``."""
        return dict(self.router().route(prompt, models, baseline=baseline))
