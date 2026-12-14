"""The llm-prices Pro live table as a price source."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import llm_prices

from . import _rules as r
from ._sources import LLMPricesSource, PriceSource, Request, Result, _cost_llm_prices

_log = logging.getLogger("tensorust.otel")

DEFAULT_PRO_URL = "https://prices.tensorust.com/v1/prices"
PRO_PRICING_URL = "https://prices.tensorust.com/?channel=otel-python#pricing"
KEY_ENVS = ("TENSORUST_PRICES_API_KEY", "LLM_PRICES_KEY", "TENSORUST_API_KEY")

# Providers that resell other makers' models: their rows are only matched by their exact id
# unless the span names them as the provider.
_RESELLERS = frozenset({"bedrock", "openrouter", "openrouter-hosts", "deepinfra"})


def _num(v: Any) -> Optional[float]:
    return None if v is None else float(v)


def _numbers(t: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "input": _num(t.get("input")),
        "output": _num(t.get("output")),
        "cache_read": _num(t.get("cache_read")),
        "cache_write": {str(k): float(v) for k, v in (t.get("cache_write") or {}).items() if v is not None},
        "batch_input": _num(t.get("batch_input")),
        "batch_output": _num(t.get("batch_output")),
    }


def _long_context(t: Optional[Mapping[str, Any]]) -> Optional[llm_prices.LongContext]:
    if not t or t.get("threshold_tokens") is None:
        return None
    return llm_prices.LongContext(threshold_tokens=int(t["threshold_tokens"]), **_numbers(t))


def price_from_row(row: Mapping[str, Any]) -> llm_prices.Price:
    """A :class:`llm_prices.Price` from one row of the Pro table (the prices.json row shape)."""
    common: Dict[str, Any] = {
        "provider": str(row["provider"]),
        "model": str(row["model"]),
        "aliases": tuple(str(a) for a in row.get("aliases") or ()),
        "status": str(row.get("status") or "listed"),
        "checked": str(row.get("checked") or ""),
        "name": row.get("name"),
        "inference_geo": {str(k): float(v) for k, v in (row.get("inference_geo") or {}).items() if v is not None},
    }
    tiers = {
        str(name): llm_prices.Price(note=f"{name} tier", long_context=_long_context(t.get("long_context")), **common, **_numbers(t))
        for name, t in (row.get("other_tiers") or {}).items()
        if isinstance(t, Mapping)
    }
    return llm_prices.Price(note=row.get("note"), long_context=_long_context(row.get("long_context")), tiers=tiers, **common, **_numbers(row))


class _Table:
    """Pro rows indexed by (provider, lower-case id) and by lower-case id alone."""

    def __init__(self, rows: List[llm_prices.Price], version: str, as_of: str) -> None:
        self.version = version
        self.as_of = as_of
        self.by_provider: Dict[Tuple[str, str], llm_prices.Price] = {}
        self.by_id: Dict[str, llm_prices.Price] = {}
        self.by_id_resellers: Dict[str, llm_prices.Price] = {}
        for p in rows:
            for i in (p.model, *p.aliases):
                k = i.lower()
                self.by_provider.setdefault((p.provider, k), p)
                (self.by_id_resellers if p.provider in _RESELLERS else self.by_id).setdefault(k, p)

    def __len__(self) -> int:
        return len({(p.provider, p.model) for p in self.by_provider.values()})

    def find(self, provider: Optional[str], model: str) -> Optional[llm_prices.Price]:
        # The bundled resolver knows the id forms (prefixes, dated snapshots, Bedrock and
        # Vertex ids); the Pro row for the row it resolves to carries the live price.
        base = llm_prices.lookup(model) if provider is None else llm_prices.lookup_provider(provider, model)
        if base is not None:
            return self.by_provider.get((base.provider, base.model.lower()), base)
        k = model.strip().lower()
        if provider is not None:
            found = self.by_provider.get((provider, k))
            if found is None and "/" in k and k.split("/", 1)[0] == provider:
                found = self.by_provider.get((provider, k.split("/", 1)[1]))
            return found
        return self.by_id.get(k) or self.by_id_resellers.get(k)


def _key_from_env() -> Optional[str]:
    for name in KEY_ENVS:
        v = os.environ.get(name, "").strip()
        if v:
            return v
    return None


class ProPriceSource(PriceSource):
    """Prices from the `llm-prices Pro <https://prices.tensorust.com/?channel=otel-python>`_ live
    table, refreshed hourly: new models and price changes reach your spans the hour they are
    listed, and hosts of open-weight models are priced at their own rates.

    ``key`` defaults to ``TENSORUST_PRICES_API_KEY``, ``LLM_PRICES_KEY`` or ``TENSORUST_API_KEY``.
    The table is loaded once when the source is created and again every ``refresh_seconds``
    on a daemon thread (``0`` turns refreshing off). Until a load succeeds, and whenever one
    fails, the table already in use keeps pricing spans: the llm-prices table bundled with the
    installed ``llm-prices`` package at first. The key is sent only to ``url`` over HTTPS.
    """

    pricing_id = "llm-prices"

    def __init__(
        self,
        key: Optional[str] = None,
        *,
        url: str = DEFAULT_PRO_URL,
        refresh_seconds: float = 3600.0,
        timeout: float = 30.0,
        fetch: Optional[Callable[[str, str, float], bytes]] = None,
    ) -> None:
        key = key or _key_from_env()
        if not key:
            raise ValueError(f"ProPriceSource needs an llm-prices Pro key (TENSORUST_PRICES_API_KEY); get one at {PRO_PRICING_URL}")
        if not url.startswith("https://") and not url.startswith("http://127.0.0.1") and not url.startswith("http://localhost"):
            raise ValueError("url: the key is only sent over https")
        self._key = key
        self._url = url
        self._timeout = timeout
        self._fetch = fetch or _http_get
        self._fallback = LLMPricesSource()
        self._table: Optional[_Table] = None
        self.pricing_version = self._fallback.pricing_version
        self.last_error: Optional[str] = None
        self._stop = threading.Event()
        self.refresh()
        self._thread: Optional[threading.Thread] = None
        if refresh_seconds > 0:
            self._thread = threading.Thread(target=self._loop, args=(refresh_seconds,), name="tensorust-otel-pro-refresh", daemon=True)
            self._thread.start()

    @property
    def rows(self) -> int:
        """Rows in the live table in use, 0 while the bundled table is in use."""
        t = self._table
        return 0 if t is None else len(t)

    @property
    def as_of(self) -> Optional[str]:
        """When the live table in use was read from the providers, ``None`` before a load."""
        t = self._table
        return None if t is None else t.as_of

    def refresh(self) -> bool:
        """Loads the live table now. ``False`` (and :attr:`last_error` set) when it fails."""
        try:
            body = self._fetch(self._url, self._key, self._timeout)
            doc = json.loads(body)
            models = doc.get("models") if isinstance(doc, dict) else None
            if not isinstance(models, list) or not models:
                raise ValueError("llm-prices Pro response has no models")
            rows = [price_from_row(m) for m in models]
            version = "sha256:" + hashlib.sha256(json.dumps(models, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            self._table = _Table(rows, version, str(doc.get("prices_as_of") or ""))
            self.pricing_version = version
            self.last_error = None
            return True
        except Exception as e:  # noqa: BLE001 - any failure keeps the table in use
            self.last_error = str(e)
            _log.warning("tensorust.otel: could not load the llm-prices Pro table; keeping the table in use: %s", e)
            return False

    def _loop(self, every: float) -> None:
        while not self._stop.wait(every):
            self.refresh()

    def close(self) -> None:
        """Stops the background refresh."""
        self._stop.set()

    def price(self, request: Request) -> Result:
        t = self._table
        if t is None:
            return self._fallback.price(request)
        row = None
        for m in request.models:
            row = t.find(request.provider, m)
            if row is not None:
                break
        if row is None:
            return r.UNKNOWN_MODEL
        p = row.tier(request.tier)
        if p is None:
            return r.UNPRICED_TIER
        c = _cost_llm_prices(p, request.tokens, request.batch)
        if not isinstance(c, str) and request.provider is not None and p.provider != request.provider:
            c = dataclasses.replace(c, fallback=True)
        return c


def _http_get(url: str, key: str, timeout: float) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json", "User-Agent": "tensorust-otel (+https://github.com/Mattbusel/tensorust-py)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https only (checked)
            return bytes(resp.read())
    except urllib.error.HTTPError as e:
        if e.code in (401, 402, 403):
            raise RuntimeError(f"HTTP {e.code}: the llm-prices Pro key was not accepted (keys: {PRO_PRICING_URL})") from None
        raise


__all__ = ["DEFAULT_PRO_URL", "PRO_PRICING_URL", "ProPriceSource", "price_from_row"]
