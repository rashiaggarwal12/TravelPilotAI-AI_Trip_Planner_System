"""/query passes the trip start date to the agent (so it picks the right
season) and saves a monitored trip only when monitoring is requested."""

from datetime import date

import httpx
import pytest
from httpx import ASGITransport

import main
from monitoring import store


@pytest.fixture(autouse=True)
def ops_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "ops_test.sqlite")
    monkeypatch.delenv("OPS_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(main, "fx_provider", lambda: None)


def test_agent_question_adds_start_date():
    q = main.QueryRequest(question="Plan a 6 day trip to Delhi", start_date=date(2026, 12, 13))
    assert main.agent_question(q).endswith("The trip starts on Sunday, 13 December 2026.")
    assert main.agent_question(main.QueryRequest(question="Plan a trip")) == "Plan a trip"


async def _post(app, body, sample_travel_response, monkeypatch):
    seen = {}

    async def fake_ainvoke(payload, config=None):
        seen["messages"] = payload["messages"]
        return {"structured_response": sample_travel_response}

    monkeypatch.setattr(app.state.travel_agent, "ainvoke", fake_ainvoke)
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/query", json=body)
    assert response.status_code == 200
    return response.json(), seen


async def test_start_date_without_monitoring_plans_for_the_date_but_saves_nothing(
    monkeypatch, sample_travel_response, app_with_lifespan
):
    body = {"question": "Plan a trip to Goa", "start_date": "2026-12-13", "monitor": False}
    data, seen = await _post(app_with_lifespan, body, sample_travel_response, monkeypatch)
    assert "13 December 2026" in seen["messages"][0]
    assert data["trip_id"] is None
    assert store.list_trips() == []


async def test_start_date_monitors_by_default(monkeypatch, sample_travel_response, app_with_lifespan):
    body = {"question": "Plan a trip to Goa", "start_date": "2026-12-13"}
    data, _ = await _post(app_with_lifespan, body, sample_travel_response, monkeypatch)
    assert data["trip_id"] is not None
