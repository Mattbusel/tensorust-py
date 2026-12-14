"""Airflow hook that hands out Tensorust API clients."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

try:  # Airflow 3
    from airflow.sdk import BaseHook
except ImportError:  # Airflow 2
    from airflow.hooks.base import BaseHook  # type: ignore[no-redef]

PRODUCTS = ("feed", "prices", "router")


class TensorustHook(BaseHook):
    """Tensorust API clients from an Airflow connection.

    Connection type ``tensorust``: password = API key, host = optional base URL override, extra
    ``{"product": "feed" | "prices" | "router"}``. If the connection does not exist, the client reads its key
    from the environment (``TENSORUST_FEED_API_KEY``, ``TENSORUST_PRICES_API_KEY``, ``TENSORUST_ROUTER_API_KEY``).
    """

    conn_name_attr = "tensorust_conn_id"
    default_conn_name = "tensorust_default"
    conn_type = "tensorust"
    hook_name = "Tensorust"

    def __init__(self, tensorust_conn_id: str = default_conn_name, product: Optional[str] = None,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tensorust_conn_id = tensorust_conn_id
        self.product = product

    @classmethod
    def get_ui_field_behaviour(cls) -> Dict[str, Any]:
        return {
            "hidden_fields": ["schema", "login", "port"],
            "relabeling": {"password": "API key", "host": "Base URL (optional)"},
            "placeholders": {"extra": json.dumps({"product": "feed"}), "host": "https://feed.tensorust.com"},
        }

    def _settings(self) -> Dict[str, Any]:
        try:
            conn = self.get_connection(self.tensorust_conn_id)
        except Exception:  # no such connection: fall back to environment keys
            return {"api_key": None, "base_url": None, "product": self.product}
        extra = conn.extra_dejson or {}
        host = (conn.host or "").strip()
        if host and not host.startswith("http"):
            host = "https://" + host
        return {"api_key": conn.password or None, "base_url": host or None,
                "product": self.product or extra.get("product")}

    def get_conn(self) -> Any:
        """The client for this hook's product (``feed`` by default)."""
        s = self._settings()
        product = s["product"] or "feed"
        if product not in PRODUCTS:
            raise ValueError(f"product must be one of {', '.join(PRODUCTS)}, got {product!r}")
        kwargs: Dict[str, Any] = {}
        if s["base_url"]:
            kwargs["base_url"] = s["base_url"]
        if product == "feed":
            from ..feed import Feed

            return Feed(s["api_key"], **kwargs)
        if product == "prices":
            from ..prices import Prices

            return Prices(s["api_key"], **kwargs)
        from ..router import Router

        return Router(s["api_key"], **kwargs)

    def test_connection(self) -> tuple[bool, str]:
        try:
            client = self.get_conn()
            product = self._settings()["product"] or "feed"
            if product == "feed":
                client.watchlist_list()
            elif product == "prices":
                client.get_account()
            else:
                client.usage()
            return True, "Connection works"
        except Exception as e:
            return False, str(e)
