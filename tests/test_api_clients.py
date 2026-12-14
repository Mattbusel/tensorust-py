"""Generated API clients (feed, prices, uas, sbom, budget, fin, scout) and agent tools."""
from __future__ import annotations

import json
import os

import pytest

from tensorust import TensorustError, tools
from tensorust.budget import Budget
from tensorust.feed import Feed
from tensorust.prices import Prices
from tensorust.sbom import SBOM
from tensorust.scout import Scout
from tensorust.uas import UAS

LIVE = os.environ.get("TENSORUST_LIVE") == "1"
ENVS = ["TENSORUST_API_KEY", "TENSORUST_PRO_API_KEY", "TENSORUST_FEED_API_KEY", "TENSORUST_PRICES_API_KEY",
        "TENSORUST_UAS_API_KEY", "TENSORUST_SBOM_API_KEY", "TENSORUST_BUDGET_API_KEY", "TENSORUST_SCOUT_API_KEY"]


class Recorder:
    def __init__(self, status=200, payload=None, raw=None):
        self.status, self.payload, self.raw = status, payload if payload is not None else {}, raw
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": dict(headers), "body": body})
        return self.status, self.raw if self.raw is not None else json.dumps(self.payload).encode()


@pytest.fixture
def clean_env(monkeypatch):
    for k in ENVS:
        monkeypatch.delenv(k, raising=False)


def test_feed_screen_builds_url_and_auth(clean_env):
    t = Recorder(payload={"count": 1, "results": [{"decision": "clear"}], "access": "feed"})
    out = Feed("urp_test", transport=t).screen("Acme Robotics", country="US")
    assert out["results"][0]["decision"] == "clear"
    c = t.calls[0]
    assert c["method"] == "GET"
    assert c["url"] == "https://feed.tensorust.com/v1/screen?name=Acme+Robotics&country=US"
    assert c["headers"]["authorization"] == "Bearer urp_test"


def test_key_from_env_and_fallback(clean_env, monkeypatch):
    monkeypatch.setenv("TENSORUST_API_KEY", "general")
    monkeypatch.setenv("TENSORUST_PRICES_API_KEY", "lpp_x")
    assert Prices(transport=Recorder())._api.headers["authorization"] == "Bearer lpp_x"
    assert UAS(transport=Recorder())._api.headers["authorization"] == "Bearer general"
    monkeypatch.setenv("TENSORUST_PRO_API_KEY", "pro")
    assert Budget(transport=Recorder())._api.headers["authorization"] == "Bearer pro"


def test_no_key_sends_no_auth_header(clean_env):
    t = Recorder(payload={"alg": "Ed25519"})
    c = SBOM(transport=t)
    assert not c.has_key
    c.sbom_get_verify_key()
    assert "authorization" not in t.calls[0]["headers"]


def test_path_params_are_quoted(clean_env):
    t = Recorder(payload={"provider": "openai"})
    Prices("k", transport=t).get_price("openai", "gpt 4o")
    assert t.calls[0]["url"] == "https://prices.tensorust.com/v1/prices/openai/gpt%204o"


def test_json_body_and_csv_alternative(clean_env):
    t = Recorder(payload={"count": 0, "results": []})
    f = Feed("k", transport=t)
    f.screen_batch(body={"entities": [{"name": "A"}]})
    assert json.loads(t.calls[0]["body"]) == {"entities": [{"name": "A"}]}
    assert t.calls[0]["headers"]["content-type"] == "application/json"
    f.screen_batch(csv="name\nA\n")
    assert t.calls[1]["body"] == b"name\nA\n" and t.calls[1]["headers"]["content-type"] == "text/csv"


def test_binary_upload_and_text_answer(clean_env):
    t = Recorder(raw=b"<html>report</html>")
    out = UAS("k", transport=t).misb_analyze(b"\x06\x0e\x2b\x34", format_="html")
    assert out == "<html>report</html>"
    assert t.calls[0]["body"] == b"\x06\x0e\x2b\x34"
    assert t.calls[0]["headers"]["content-type"] == "application/octet-stream"
    assert t.calls[0]["url"].endswith("/api/v1/misb/analyze?format=html")


def test_header_params(clean_env):
    t = Recorder(payload={"ok": True})
    Scout("k", transport=t).scout_hook({"event": "x"}, x_machine="m1")
    assert t.calls[0]["headers"]["X-Machine"] == "m1"


def test_errors_raise_with_body(clean_env):
    t = Recorder(status=401, payload={"error": "missing API key"})
    with pytest.raises(TensorustError) as e:
        Prices(transport=t).get_account()
    assert e.value.status == 401 and e.value.body["error"] == "missing API key"


def test_tool_schemas_are_consistent():
    oa = tools.openai_tools()
    an = tools.anthropic_tools()
    assert len(oa) == len(an) == len(tools.TOOLS) >= 10
    for t in tools.TOOLS:
        assert t.name.startswith("tensorust_") and len(t.name) <= 64
        assert t.parameters["type"] == "object"
        assert set(t.parameters["required"]) <= set(t.parameters["properties"])
    assert tools.openai_tools(products=["prices"], responses_api=True)[0]["name"].startswith("tensorust_llm")
    with pytest.raises(KeyError):
        tools.select(["nope"])


def test_call_tool_runs_and_maps_errors(clean_env):
    ok = Recorder(payload={"provider": "openai", "model": "gpt-4o", "input": 2.5})
    tb = tools.Toolbox(prices=Prices("k", transport=ok), feed=Feed(transport=Recorder(401, {"error": "no key"})))
    r = tools.call_tool("tensorust_llm_price", '{"provider": "openai", "model": "gpt-4o"}', tb)
    assert r["input"] == 2.5
    r = tools.call_tool("tensorust_screen_restricted_party", {"name": "Acme"}, tb)
    assert r["status"] == 401 and r["get_key"].startswith("https://tensorust.com/restricted-parties")
    assert "error" in tools.call_tool("tensorust_llm_price", "{bad json", tb)
    assert "error" in tools.call_tool("nope", {}, tb)
    assert tools.result_text({"a": "x" * 100}, limit=20).endswith('"[truncated]"')


# ---------------------------------------------------------------- live (TENSORUST_LIVE=1, keys in env)
live = pytest.mark.skipif(not LIVE, reason="set TENSORUST_LIVE=1 and API keys")


@live
def test_live_feed():
    f = Feed()
    if not f.has_key:
        pytest.skip("no feed key")
    r = f.screen("Huawei Technologies")
    assert r["results"][0]["decision"] in ("hit", "review")
    assert f.evidence_key()["algorithm"] == "Ed25519"
    b = f.badge_issue("Microsoft Corporation", country="US")
    v = f.badge_verify(b["token"], format_="json")
    assert v["valid"] is True and v["name"] == "Microsoft Corporation"


@live
def test_live_prices():
    p = Prices()
    if not p.has_key:
        pytest.skip("no prices key")
    r = p.get_price("openai", "gpt-4o")
    assert isinstance(r, dict) and r
    assert "events" in p.list_changes(limit=2)


@live
def test_live_uas():
    u = UAS()
    if not u.has_key:
        pytest.skip("no uas key")
    assert u.get_account()
    r = u.airspace_check({"points": [{"lat": 38.8977, "lon": -77.0365, "alt_m": 60}]})
    assert isinstance(r, dict)


@live
def test_live_sbom_public_and_401(clean_env):
    s = SBOM()
    assert s.sbom_get_verify_key()["alg"] == "Ed25519"
    with pytest.raises(TensorustError) as e:
        s.account_get_me()
    assert e.value.status == 401


@live
def test_live_tools_end_to_end():
    if not os.environ.get("TENSORUST_PRICES_API_KEY"):
        pytest.skip("no prices key")
    r = tools.call_tool("tensorust_llm_price", {"provider": "openai", "model": "gpt-4o"})
    assert "error" not in r


def test_feed_kyb_and_global_routes(clean_env):
    t = Recorder(payload={"decision": "review", "declared_ownership": {"ofac-50": {"verdict": "none"}}})
    f = Feed("urp_test", transport=t)
    out = f.kyb_check({"company": {"name": "Acme Trading Ltd", "country": "GB"},
                       "owners": [{"name": "Jane Doe", "type": "person", "pct": 60}]})
    assert out["decision"] == "review"
    c = t.calls[-1]
    assert c["method"] == "POST" and c["url"] == "https://feed.tensorust.com/v1/kyb"
    assert json.loads(c["body"])["owners"][0]["pct"] == 60
    f.global_changes(since="2026-12-14", list_="eu_fsf")
    url = t.calls[-1]["url"]
    assert url.startswith("https://feed.tensorust.com/v1/global/changes?") and "list=eu_fsf" in url
    f.global_as_of("2026-12-20", name="Sovcomflot")
    assert "/v1/global/as-of?" in t.calls[-1]["url"] and "date=2026-12-20" in t.calls[-1]["url"]
    f.global_lists()
    assert t.calls[-1]["url"] == "https://feed.tensorust.com/v1/global/lists"
