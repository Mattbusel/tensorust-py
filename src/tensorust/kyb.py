"""Business screen (https://shop.tensorust.com/providers): US restricted lists outside the trade.gov
CSL (DoD 1260H with subsidiaries, Section 889, FCC Covered List, UFLPA, BIOSECURE), OFAC SDN and
Consolidated names, companies those parties own (OFAC 50 Percent Rule, BIS Affiliates Rule, with the
GLEIF ownership path) and the US public-records control record.

Each result has a ``decision`` your workflow can branch on (``hit``, ``review`` or ``clear``), plain
reasons, the rule that applies to each hit and every list checked with its fetch time. The key
``preview`` is a working sandbox (same fields, ownership proofs summarized). Nothing sent is stored.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

from ._http import Json, Transport, _Api

DEFAULT_BASE_URL = "https://shop.tensorust.com"
BATCH = 25  # most businesses one POST may carry; the API refuses a longer list with 400 (code too_many_entities)


class KYB:
    def __init__(self, api_key: Optional[str] = None, base_url: str = DEFAULT_BASE_URL, timeout: float = 30.0,
                 transport: Optional[Transport] = None) -> None:
        key = api_key or os.environ.get("TENSORUST_KYB_API_KEY") or os.environ.get("TENSORUST_API_KEY") or "preview"
        self.key_is_preview = key == "preview"
        self._api = _Api(base_url, {"x-api-key": key}, timeout, transport)

    def screen(self, name: str, *, country: Optional[str] = None, as_of: Optional[str] = None,
               reference: Optional[str] = None) -> Json:
        """Screen one business. ``as_of`` (YYYY-MM-DD) answers as the lists stood on that date."""
        if not name or not name.strip():
            raise ValueError("name is required")
        return self._api.call("GET", "/api/v1/kyb/screen",
                              query={"name": name.strip(), "country": country, "as_of": as_of, "reference": reference})

    def screen_many(self, entities: Iterable[Union[str, Mapping[str, Any]]]) -> List[Json]:
        """Screen many businesses (names or dicts with ``name``, ``country``, ``as_of``, ``reference``).

        Any number of businesses: they are sent ``BATCH`` (25) per request, the most one request may
        carry, and results come back in input order. The API answers a longer single request with
        HTTP 400 (``code`` ``too_many_entities``, ``limit``, ``received``) and screens nothing; it never
        returns a partial batch. A request that fails raises :class:`TensorustError`, and a batch
        that comes back with a different count raises ``RuntimeError``.
        """
        rows: List[Dict[str, Any]] = []
        for e in entities:
            row = {"name": e} if isinstance(e, str) else dict(e)
            if not str(row.get("name") or "").strip():
                raise ValueError(f"entity without a name: {e!r}")
            rows.append(row)
        out: List[Json] = []
        for i in range(0, len(rows), BATCH):
            chunk = rows[i:i + BATCH]
            res = self._api.call("POST", "/api/v1/kyb/screen", {"entities": chunk}).get("results") or []
            if len(res) != len(chunk):
                raise RuntimeError(f"expected {len(chunk)} results, got {len(res)}")
            out.extend(res)
        return out

    def organization(self, name: str) -> Json:
        """Control record: parents, subsidiaries, FCC licenses, federal awards, rules that apply."""
        return self._api.call("GET", "/api/v1/organization", query={"name": name})


def screen(name: str, *, api_key: Optional[str] = None, **kwargs: Any) -> Json:
    """Module-level shortcut for :meth:`KYB.screen`."""
    return KYB(api_key=api_key).screen(name, **kwargs)
