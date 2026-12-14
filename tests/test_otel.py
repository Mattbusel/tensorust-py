import json
import os

import pytest

pytest.importorskip("opentelemetry.sdk")
pytest.importorskip("llm_prices")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from tensorust.otel import CostPricer, CostSpanProcessor, ProPriceSource, price_from_row  # noqa: E402

PRO = {
    "prices_as_of": "2026-12-14T17:00:00.000Z",
    "models": [
        {"provider": "openai", "model": "gpt-4o", "aliases": [], "status": "listed", "input": 7, "output": 9,
         "cache_write": {}, "cache_read": None, "batch_input": None, "batch_output": None, "long_context": None,
         "other_tiers": {"priority": {"input": 14, "output": 18}}, "inference_geo": {}, "checked": "2026-12-14", "note": None},
        {"provider": "openrouter-hosts", "model": "pro-only/model@host", "aliases": ["pro-only-model"], "status": "listed",
         "input": 1, "output": 2, "cache_write": {}, "long_context": None, "other_tiers": {}, "inference_geo": {}},
    ],
}


def fetch_ok(url, key, timeout):
    assert key == "lpp_live_test"
    return json.dumps(PRO).encode()


def fetch_fail(url, key, timeout):
    raise RuntimeError("HTTP 401: the llm-prices Pro key was not accepted")


def attrs(model, provider="openai", inp=1_000_000, out=1_000_000, **extra):
    a = {"gen_ai.operation.name": "chat", "gen_ai.request.model": model,
         "gen_ai.usage.input_tokens": inp, "gen_ai.usage.output_tokens": out}
    if provider is not None:
        a["gen_ai.provider.name"] = provider
    a.update(extra)
    return a


def test_free_table_prices_a_span_end_to_end():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(CostSpanProcessor(SimpleSpanProcessor(exporter), record_metric=False))
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span("chat gpt-4o") as span:
        for k, v in attrs("gpt-4o", out=0).items():
            span.set_attribute(k, v)
    with tracer.start_as_current_span("not genai"):
        pass
    provider.shutdown()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    a = spans["chat gpt-4o"].attributes
    assert a["gen_ai.usage.cost.amount"] == pytest.approx(2.5)
    assert a["gen_ai.usage.cost.source"] == "local"
    assert a["gen_ai.usage.cost.pricing.id"] == "llm-prices"
    assert "gen_ai.usage.cost.amount" not in spans["not genai"].attributes


def test_unknown_model_is_flagged_not_zero():
    added, reason = CostPricer().attributes(attrs("no-such-model-xyz"))
    assert "gen_ai.usage.cost.amount" not in added
    assert added["llm_prices.unpriced"] == reason


def test_pro_source_uses_live_prices_and_pro_only_rows():
    src = ProPriceSource("lpp_live_test", fetch=fetch_ok, refresh_seconds=0)
    assert src.rows == 2 and src.as_of.startswith("2026-12-14")
    pricer = CostPricer(source=src)
    added, _ = pricer.attributes(attrs("gpt-4o"))
    assert added["gen_ai.usage.cost.amount"] == pytest.approx(16.0)
    assert added["gen_ai.usage.cost.pricing.version"] == src.pricing_version
    added, _ = pricer.attributes(attrs("gpt-4o", **{"openai.request.service_tier": "priority"}))
    assert added["gen_ai.usage.cost.amount"] == pytest.approx(32.0)
    added, _ = pricer.attributes(attrs("pro-only-model", provider=None))
    assert added["gen_ai.usage.cost.amount"] == pytest.approx(3.0)
    # a model the Pro table lacks still resolves through the bundled table
    added, _ = pricer.attributes(attrs("claude-sonnet-4-6", provider="anthropic"))
    assert added["gen_ai.usage.cost.amount"] > 0


def test_pro_source_falls_back_to_bundled_table_when_the_key_is_rejected():
    src = ProPriceSource("lpp_live_bad", fetch=fetch_fail, refresh_seconds=0)
    assert src.rows == 0 and "not accepted" in src.last_error
    added, _ = CostPricer(source=src).attributes(attrs("gpt-4o", out=0))
    assert added["gen_ai.usage.cost.amount"] == pytest.approx(2.5)


def test_pro_source_key_from_env_and_https_only(monkeypatch):
    for k in ("TENSORUST_PRICES_API_KEY", "LLM_PRICES_KEY", "TENSORUST_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ValueError, match="prices.tensorust.com"):
        ProPriceSource(refresh_seconds=0, fetch=fetch_ok)
    monkeypatch.setenv("LLM_PRICES_KEY", "lpp_live_test")
    assert ProPriceSource(refresh_seconds=0, fetch=fetch_ok).rows == 2
    with pytest.raises(ValueError, match="https"):
        ProPriceSource(url="http://example.com/v1/prices", refresh_seconds=0, fetch=fetch_ok)


def test_price_from_row_keeps_tiers_and_long_context():
    p = price_from_row({"provider": "google", "model": "m", "input": 1, "output": 2,
                        "long_context": {"threshold_tokens": 200000, "input": 2, "output": 4},
                        "other_tiers": {"flex": {"input": 0.5, "output": 1}}})
    assert p.long_context.threshold_tokens == 200000 and p.tier("flex").input == 0.5


@pytest.mark.skipif(not (os.environ.get("TENSORUST_LIVE") and os.environ.get("LLM_PRICES_KEY")), reason="live Pro key not set")
def test_live_pro_feed():
    src = ProPriceSource(refresh_seconds=0)
    assert src.last_error is None and src.rows > 1000
    added, _ = CostPricer(source=src).attributes(attrs("gpt-4o", out=0))
    assert added["gen_ai.usage.cost.amount"] > 0
