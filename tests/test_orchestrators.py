"""Airflow provider and Dagster resource (skipped unless apache-airflow / dagster are installed)."""
import pytest


class FakeFeed:
    def __init__(self):
        self.calls = []

    def screen_post(self, body):
        self.calls.append(body)
        return {"results": [{"query": {"name": e["name"]}, "decision": "hit" if "Huawei" in e["name"] else "clear"}
                            for e in body["entities"]]}


def test_airflow_provider_info_and_operator(monkeypatch):
    pytest.importorskip("airflow")
    from tensorust.airflow import get_provider_info, operators

    assert get_provider_info()["connection-types"][0]["connection-type"] == "tensorust"
    fake = FakeFeed()
    monkeypatch.setattr(operators.TensorustHook, "get_conn", lambda self: fake)
    names = [f"Vendor {i}" for i in range(30)] + ["Huawei Technologies"]
    out = operators.TensorustScreenOperator(task_id="t", names=names, country="US").execute({})
    assert len(out) == 31 and [len(c["entities"]) for c in fake.calls] == [25, 6]
    assert fake.calls[0]["entities"][0]["country"] == "US"
    with pytest.raises(operators.TensorustRestrictedPartyHit):
        operators.TensorustScreenOperator(task_id="t2", names=names, fail_on_hit=True).execute({})


def test_dagster_resource(monkeypatch):
    pytest.importorskip("dagster")
    from tensorust.dagster import TensorustResource

    fake = FakeFeed()
    monkeypatch.setattr(TensorustResource, "feed", lambda self: fake)
    out = TensorustResource().screen_names(["Huawei Technologies", "Acme"])
    assert [r["decision"] for r in out] == ["hit", "clear"]
