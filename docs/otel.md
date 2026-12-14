# GenAI span costs in OpenTelemetry (`tensorust.otel`)

```
pip install "tensorust[otel]"
```

`CostSpanProcessor` prices every GenAI inference span when it ends, from its token counts, and
passes a copy with the cost attributes to the processors it wraps:

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from tensorust.otel import CostSpanProcessor

provider = TracerProvider()
provider.add_span_processor(CostSpanProcessor(BatchSpanProcessor(OTLPSpanExporter())))
```

It reads the attributes written by OpenLLMetry, OpenInference, Logfire and any instrumentation
that follows the GenAI semantic conventions (`gen_ai.provider.name`, `gen_ai.request.model` /
`gen_ai.response.model`, `gen_ai.usage.input_tokens`, `.output_tokens`, cache read and write
tokens, reasoning tokens, the OpenAI service tier) and writes:

| attribute | value |
|---|---|
| `gen_ai.usage.cost.amount` | cost in USD |
| `gen_ai.usage.cost.currency` | `USD` |
| `gen_ai.usage.cost.source` | `local` (computed here) or `provider` (passed through from `reported_cost_attributes`) |
| `gen_ai.usage.cost.pricing.id` | `llm-prices` |
| `gen_ai.usage.cost.pricing.version` | `sha256:...` of the price table in use |

The cost is also recorded on the `gen_ai.client.operation.cost` histogram (turn off with
`record_metric=False`). A span that cannot be priced is never given a zero cost: it gets
`llm_prices.unpriced` with the reason (`unknown_model`, `missing_rate`, `unpriced_tier`, ...).

If spans are processed elsewhere, wrap the exporter instead:
`CostSpanExporter(OTLPSpanExporter())`. `CostPricer().attributes(span_attributes)` returns the
attributes to add, for use anywhere else (a LangChain callback, a log processor).

## Price tables

- Default: the free llm-prices table bundled with the installed `llm-prices` package (about
  650 rows from the official provider pricing pages; `pip install -U llm-prices` for a newer
  table).
- `ProPriceSource`: the [llm-prices Pro](https://prices.tensorust.com/?channel=otel-python)
  live table, refreshed hourly (about 1,600 rows, including the hosts of open-weight models at
  their own rates). New models and price changes reach your spans the hour they are listed.

```python
from tensorust.otel import CostSpanProcessor, ProPriceSource

source = ProPriceSource()  # key from TENSORUST_PRICES_API_KEY, LLM_PRICES_KEY or TENSORUST_API_KEY
provider.add_span_processor(CostSpanProcessor(BatchSpanProcessor(OTLPSpanExporter()), source=source))
```

`ProPriceSource` loads the table when it is created and again every `refresh_seconds` (3600)
on a daemon thread; `source.close()` stops it. A rejected key or a failed fetch keeps the table in
use (the bundled one until a load succeeds) and sets `source.last_error`. The key is sent only to
the Pro URL, over HTTPS. Keys: https://prices.tensorust.com/?channel=otel-python#pricing

- `LiteLLMSource(data)`: LiteLLM's `model_prices_and_context_window.json`, if that is the table
  your team already uses.

## Settings

Keyword arguments of `CostSpanProcessor`, `CostSpanExporter` and `CostPricer`:

| argument | default | meaning |
|---|---|---|
| `source` | `LLMPricesSource()` | the price table |
| `on_unpriced` | `"flag"` | `"error_attribute"` also sets `error.type` to `llm_prices.unpriced` |
| `input_tokens_include_cache` | `"auto"` | whether the input count already includes cache reads and writes |
| `output_tokens_include_reasoning` | `"auto"` | whether the output count already includes reasoning tokens |
| `batch_attribute` | `"llm_prices.batch"` | boolean attribute marking a Batch API request (batch rates) |
| `reported_cost_attributes` | `()` | attributes holding a USD cost the response already carried |
| `breakdown` | `False` | also write `llm_prices.cost.{input,output,cache_read,cache_write}` and the matched row |
| `openinference` | `False` | also write OpenInference's `llm.cost.*` attributes |
| `record_metric` / `meter_provider` | `True` / global | the cost histogram |

## OpenTelemetry Collector

The same rules run in the Collector as the `genaicost` processor
(`github.com/Mattbusel/llm-prices/otel/genaicostprocessor`, built with the OpenTelemetry
Collector Builder), with `pro_key` for the live table.
