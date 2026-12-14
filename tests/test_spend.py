from __future__ import annotations

import json

from tensorust import Spend, TensorustError
from tensorust.cli import main
from tensorust.tools import call_tool, select


class Recorder:
    def __init__(self, status=200, body=None):
        self.calls = []
        self.status = status
        self.body = body if body is not None else {"monthly_usd": 634.11, "savings_found_monthly_usd": 456.82,
                                                     "savings_found_yearly_usd": 5481.85, "savings_pct": 72.04,
                                                     "total_usd": 62.5, "models": 2, "recommendations": 2,
                                                     "sources": ["openai"], "unlock": "https://spend.tensorust.com/checkout"}

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, dict(headers), body))
        return self.status, json.dumps(self.body).encode()


CSV = "date,model,input_tokens,output_tokens\n2026-11-01,gpt-4o,4000000,900000\n"


def test_audit_sends_csv_without_key(monkeypatch):
    monkeypatch.delenv("TENSORUST_SPEND_API_KEY", raising=False)
    t = Recorder()
    r = Spend(transport=t).audit(CSV)
    method, url, headers, body = t.calls[0]
    assert (method, url) == ("POST", "https://spend.tensorust.com/audit?channel=sdk-python")
    assert headers["content-type"] == "text/csv" and "authorization" not in headers
    assert body == CSV.encode()
    assert r["savings_found_monthly_usd"] == 456.82


def test_audit_json_and_paid_routes_use_key():
    t = Recorder()
    s = Spend(api_key="asp_live_x", transport=t)
    s.audit({"data": []})
    assert t.calls[0][2]["content-type"] == "application/json"
    s.budget_check("teams/Search")
    s.lease("teams/Search", 0.4)
    assert t.calls[1][1] == "https://spend.tensorust.com/v1/budget/check?scope=teams%2FSearch"
    assert t.calls[1][2]["authorization"] == "Bearer asp_live_x"
    assert json.loads(t.calls[2][3]) == {"scope": "teams/Search", "usd": 0.4, "ttl_seconds": 900}


def test_errors_raise():
    t = Recorder(401, {"error": "missing key", "upgrade": "https://spend.tensorust.com/#pricing"})
    try:
        Spend(api_key="", transport=t).savings()
    except TensorustError as e:
        assert e.status == 401
    else:
        raise AssertionError("expected TensorustError")


def test_agent_tools():
    names = {t.name for t in select(products=["spend"])}
    assert names == {"tensorust_audit_ai_spend", "tensorust_ai_spend_savings", "tensorust_ai_spend_overview"}
    from tensorust.tools import Toolbox

    t = Recorder(401, {"error": "missing key"})
    out = call_tool("tensorust_ai_spend_savings", "{}", Toolbox(spend=Spend(api_key="", transport=t)))
    assert out["get_key"].startswith("https://spend.tensorust.com/checkout")


def test_cli(tmp_path, monkeypatch, capsys):
    f = tmp_path / "usage.csv"
    f.write_text(CSV)
    t = Recorder()
    import tensorust.spend as sp

    orig = sp.Spend.__init__

    def init(self, *a, **k):
        k["transport"] = t
        orig(self, *a, **k)

    monkeypatch.setattr(sp.Spend, "__init__", init)
    assert main(["spend-audit", str(f)]) == 0
    out = capsys.readouterr().out
    assert "$634.11 a month" in out and "$456.82 a month" in out and "https://spend.tensorust.com/checkout" in out
    assert "channel=cli-python" in t.calls[0][1]
