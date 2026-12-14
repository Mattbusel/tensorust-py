"""Airflow operators for Tensorust: restricted-party screening and LLM prices."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

try:  # Airflow 3
    from airflow.sdk import BaseOperator
except ImportError:  # Airflow 2
    from airflow.models import BaseOperator  # type: ignore[no-redef]

from .hooks import TensorustHook

BATCH = 25


class TensorustRestrictedPartyHit(Exception):
    """Raised by TensorustScreenOperator(fail_on_hit=True) when a screened business is a hit."""


class TensorustScreenOperator(BaseOperator):
    """Screen businesses against US restricted-party lists (DoD 1260H, Section 889, FCC Covered List, UFLPA,
    BIOSECURE, OFAC SDN and Consolidated) and the companies those parties own or control.

    ``names``: business names, or dicts with ``name`` and optional ``country`` / ``reference``. Templated, so
    ``"{{ ti.xcom_pull(task_ids='new_vendors') }}"`` works. Returns (and pushes to XCom) one result per name with
    its ``decision`` (hit, review or clear) and ``reasons``. ``fail_on_hit=True`` fails the task on any hit;
    ``fail_on_review=True`` also on review.
    """

    template_fields: Sequence[str] = ("names", "country")

    def __init__(self, *, names: Union[str, List[Any]], country: Optional[str] = None, fail_on_hit: bool = False,
                 fail_on_review: bool = False, tensorust_conn_id: str = TensorustHook.default_conn_name,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.names = names
        self.country = country
        self.fail_on_hit = fail_on_hit
        self.fail_on_review = fail_on_review
        self.tensorust_conn_id = tensorust_conn_id

    def _entities(self) -> List[Dict[str, Any]]:
        names = self.names
        if isinstance(names, str):
            import json

            try:
                names = json.loads(names)
            except ValueError:
                names = [n.strip() for n in names.splitlines() if n.strip()]
        out = []
        for n in names if isinstance(names, list) else [names]:
            e = dict(n) if isinstance(n, dict) else {"name": str(n)}
            if self.country and "country" not in e:
                e["country"] = self.country
            out.append(e)
        return out

    def execute(self, context: Any) -> List[Dict[str, Any]]:
        client = TensorustHook(self.tensorust_conn_id, product="feed").get_conn()
        entities = self._entities()
        results: List[Dict[str, Any]] = []
        for i in range(0, len(entities), BATCH):
            r = client.screen_post({"entities": entities[i:i + BATCH]})
            results.extend(r.get("results", []))
        counts = {d: sum(1 for r in results if r.get("decision") == d) for d in ("hit", "review", "clear")}
        self.log.info("Screened %d businesses: %s", len(results), counts)
        bad = [r for r in results if r.get("decision") == "hit" and self.fail_on_hit
               or r.get("decision") == "review" and self.fail_on_review]
        if bad:
            names = ", ".join(str((r.get("query") or {}).get("name")) for r in bad[:10])
            raise TensorustRestrictedPartyHit(f"{len(bad)} restricted-party result(s) need review: {names}")
        return results


class TensorustLLMPriceOperator(BaseOperator):
    """Current API price of one LLM (USD per 1M input, output, cached and batch tokens) from llm-prices Pro.

    Returns the price record (pushed to XCom), e.g. to cost yesterday's token usage in the next task.
    """

    template_fields: Sequence[str] = ("provider", "model")

    def __init__(self, *, provider: str, model: str, tensorust_conn_id: str = TensorustHook.default_conn_name,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.provider = provider
        self.model = model
        self.tensorust_conn_id = tensorust_conn_id

    def execute(self, context: Any) -> Dict[str, Any]:
        client = TensorustHook(self.tensorust_conn_id, product="prices").get_conn()
        return dict(client.get_price(self.provider, self.model))
