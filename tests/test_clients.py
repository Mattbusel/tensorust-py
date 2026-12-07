from __future__ import annotations

import json
import os

import pytest

from tensorust import KYB, Router, TensorustError


class Recorder:
    def __init__(self, responses=None):
        self.responses = list(responses or [(200, {})])
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": dict(headers),
                           "body": json.loads(body) if body else None})
        status, payload = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return status, json.dumps(payload).encode()


@pytest.fixture(autouse=True)
def no_env_keys(monkeypatch):
    for k in ("TENSORUST_ROUTER_API_KEY", "TENSORUST_KYB_API_KEY", "TENSORUST_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_route_prompt_without_key_is_demo():
    t = Recorder([(200, {"decision_id": "dec_1", "model": "openai/gpt-4o-mini", "demo": True})])
    r = Router(transport=t)
    out = r.route("What is 2+2?", ["openai/gpt-4o", "openai/gpt-4o-mini"])
    assert out["model"] == "openai/gpt-4o-mini" and not r.has_key
    c = t.calls[0]
    assert c["url"] == "https://router.tensorust.com/v1/route"
    assert "authorization" not in c["headers"]
    assert c["body"] == {"prompt": "What is 2+2?", "baseline": "openai/gpt-4o",
                         "models": ["openai/gpt-4o", "openai/gpt-4o-mini"]}


def test_route_messages_with_env_key(monkeypatch):
    monkeypatch.setenv("TENSORUST_ROUTER_API_KEY", "trk_test")
    t = Recorder()
    Router(transport=t).route([{"role": "user", "content": "hi"}], lambda_=0.05, request_hash="h1")
    c = t.calls[0]
    assert c["headers"]["authorization"] == "Bearer trk_test"
    assert c["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert c["body"]["lambda"] == 0.05 and c["body"]["request_hash"] == "h1" and "models" not in c["body"]


def test_report_usage_and_errors():
    t = Recorder([(401, {"error": {"message": "API key required"}})])
    with pytest.raises(TensorustError) as e:
        Router(transport=t).report_usage("dec_1", 120, 40)
    assert e.value.status == 401 and "API key required" in str(e.value)
    assert t.calls[0]["body"] == {"decision_id": "dec_1", "input_tokens": 120, "output_tokens": 40}


def test_decide_sets_model():
    t = Recorder()
    Router(api_key="trk_x", transport=t).decide({"input": "hi", "choices": ["a", "b"]})
    assert t.calls[0]["url"].endswith("/v1/decisions") and t.calls[0]["body"]["model"] == "tensorust/route-1"


def test_grounding():
    t = Recorder([(200, {"hallucination_probability": 0.71, "flagged": True, "unsupported": {"numbers": ["15"]}})])
    out = Router(transport=t).check_grounding("Revenue was $12.4M.", "Revenue was $15M.", "Revenue?")
    assert out["flagged"] is True
    assert t.calls[0]["body"] == {"source": "Revenue was $12.4M.", "answer": "Revenue was $15M.",
                                  "question": "Revenue?"}
    with pytest.raises(ValueError):
        Router(transport=t).check_grounding("", "x")


def test_network_error():
    def boom(*a):
        raise OSError("dns")
    with pytest.raises(TensorustError) as e:
        Router(transport=boom).models()
    assert e.value.status is None


def test_kyb_screen_default_preview_key():
    t = Recorder([(200, {"decision": "review"})])
    k = KYB(transport=t)
    assert k.screen(" Hikvision ", as_of="2026-06-30", reference="case-1")["decision"] == "review"
    c = t.calls[0]
    assert k.key_is_preview and c["headers"]["x-api-key"] == "preview"
    assert c["url"] == ("https://shop.tensorust.com/api/v1/kyb/screen"
                        "?name=Hikvision&as_of=2026-06-30&reference=case-1")


def test_kyb_env_key(monkeypatch):
    monkeypatch.setenv("TENSORUST_API_KEY", "tdk_abc")
    t = Recorder()
    KYB(transport=t).screen("Acme")
    assert t.calls[0]["headers"]["x-api-key"] == "tdk_abc"


def test_kyb_screen_many_batches_of_25_in_order():
    names = [f"co{i}" for i in range(30)]

    def answer(method, url, headers, body, timeout):
        rows = json.loads(body)["entities"]
        return 200, json.dumps({"count": len(rows), "results": [{"query": {"name": r["name"]}} for r in rows]}).encode()

    out = KYB(transport=answer).screen_many(names[:3] + [{"name": n, "as_of": "2026-01-01"} for n in names[3:]])
    assert [r["query"]["name"] for r in out] == names


def test_kyb_screen_many_rejects_short_answer_and_blank_names():
    t = Recorder([(200, {"count": 1, "results": [{}]})])
    with pytest.raises(RuntimeError):
        KYB(transport=t).screen_many(["a", "b"])
    with pytest.raises(ValueError):
        KYB(transport=t).screen_many(["a", {"country": "US"}])
    with pytest.raises(ValueError):
        KYB(transport=t).screen("  ")


def test_kyb_screen_many_never_sends_more_than_25():
    sizes = []

    def answer(method, url, headers, body, timeout):
        rows = json.loads(body)["entities"]
        sizes.append(len(rows))
        return 200, json.dumps({"count": len(rows), "results": [{"query": {"name": r["name"]}} for r in rows]}).encode()

    out = KYB(transport=answer).screen_many([f"co{i}" for i in range(51)])
    assert sizes == [25, 25, 1] and len(out) == 51


def test_kyb_too_many_entities_error_carries_the_limit():
    body = {"error": "Too many entities: 26 sent, the limit is 25 per call.", "code": "too_many_entities",
            "limit": 25, "received": 26}
    t = Recorder([(400, body)])
    with pytest.raises(TensorustError) as e:
        KYB(transport=t)._api.call("POST", "/api/v1/kyb/screen", {"entities": [{"name": f"co{i}"} for i in range(26)]})
    assert e.value.status == 400 and e.value.body["code"] == "too_many_entities" and e.value.body["limit"] == 25
    assert "limit is 25" in str(e.value)


@pytest.mark.skipif(os.environ.get("TENSORUST_LIVE") != "1", reason="set TENSORUST_LIVE=1")
def test_live_endpoints():
    r = Router().route("What is the capital of France?", ["openai/gpt-4o", "openai/gpt-4o-mini"])
    assert r["model"] in ("openai/gpt-4o", "openai/gpt-4o-mini") and r["decision_id"]
    g = Router().check_grounding("Revenue was $12.4 million in Q3 2026.", "Revenue was $15 million in Q3.")
    assert "15" in g["unsupported"]["numbers"] and g["flagged"] is True and g["short_answer_rule"] is True
    ok = Router().check_grounding("Revenue was $12.4 million in Q3 2026.", "Revenue was $12.4 million in Q3.")
    assert ok["flagged"] is False
    cur = Router().route("Explain recursion in one paragraph.", ["openai/gpt-5.5", "anthropic/claude-sonnet-4.6"],
                         baseline="openai/gpt-5.5")
    assert cur["model"] in ("openai/gpt-5.5", "anthropic/claude-sonnet-4.6")
    assert {c["quality_source"] for c in cur["candidates"]} == {"arena"}
    sources = {m["id"]: m["quality"]["source"] for m in Router().models()["models"]}
    assert sources["openai/gpt-4o"] == "sprout" and sources["anthropic/claude-opus-4.6"] == "arena"
    k = KYB().screen("Hikvision")
    assert k["decision"] in ("hit", "review")
    many = KYB().screen_many(["Hikvision", "Acme Supply LLC"])
    assert [m["query"]["name"] for m in many] == ["Hikvision", "Acme Supply LLC"]
    with pytest.raises(TensorustError) as e:  # one request over the limit is refused, never truncated
        rows = [{"name": f"Acme Supply {i} LLC"} for i in range(26)]
        KYB()._api.call("POST", "/api/v1/kyb/screen", {"entities": rows})
    assert e.value.status == 400 and e.value.body["code"] == "too_many_entities" and e.value.body["received"] == 26
