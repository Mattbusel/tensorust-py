"""OpenTelemetry cost attributes for GenAI spans (``pip install "tensorust[otel]"``).

Wrap the span processor you export with, and every GenAI inference span from OpenLLMetry,
OpenInference, Logfire or any instrumentation that follows the GenAI semantic conventions
leaves the process with ``gen_ai.usage.cost.amount``, ``.currency`` and ``.source`` and
``gen_ai.usage.cost.pricing.id`` / ``.pricing.version``, priced from token counts::

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from tensorust.otel import CostSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(CostSpanProcessor(BatchSpanProcessor(exporter)))

By default spans are priced with the free llm-prices table bundled with the ``llm-prices``
package. With an `llm-prices Pro <https://prices.tensorust.com/?channel=otel-python>`_ key,
:class:`ProPriceSource` prices them from the live table, refreshed hourly (new models and
price changes the hour they are listed, open-weight hosts at their own rates)::

    from tensorust.otel import CostSpanProcessor, ProPriceSource

    provider.add_span_processor(CostSpanProcessor(BatchSpanProcessor(exporter), source=ProPriceSource()))

A span that cannot be priced (unknown model, missing rate) never gets a zero: it gets
``llm_prices.unpriced`` with the reason. The rules are those of the genaicost OpenTelemetry
Collector processor (``github.com/Mattbusel/llm-prices/otel/genaicostprocessor``).

>>> from tensorust.otel import CostPricer
>>> added, reason = CostPricer().attributes({
...     "gen_ai.provider.name": "openai",
...     "gen_ai.request.model": "gpt-4o",
...     "gen_ai.usage.input_tokens": 1_000_000,
...     "gen_ai.usage.output_tokens": 0,
... })
>>> added["gen_ai.usage.cost.amount"], added["gen_ai.usage.cost.source"]
(2.5, 'local')
"""

try:
    from ._pro import DEFAULT_PRO_URL, PRO_PRICING_URL, ProPriceSource, price_from_row
    from ._processor import COST_BUCKETS, CostPricer, CostSpanExporter, CostSpanProcessor
    from ._rules import Tokens
    from ._sources import LiteLLMSource, LLMPricesSource, Priced, PriceSource, Request
except ImportError as e:  # pragma: no cover - depends on the extra
    raise ImportError('tensorust.otel needs the otel extra: pip install "tensorust[otel]"') from e

__all__ = [
    "COST_BUCKETS",
    "DEFAULT_PRO_URL",
    "PRO_PRICING_URL",
    "CostPricer",
    "CostSpanExporter",
    "CostSpanProcessor",
    "LLMPricesSource",
    "LiteLLMSource",
    "PriceSource",
    "Priced",
    "ProPriceSource",
    "Request",
    "Tokens",
    "price_from_row",
]
