from datetime import timedelta

import httpx
import pytest
from httpx import ASGITransport

import main
from monitoring import store
from monitoring.signals import RecordedFxProvider, RecordedWeatherProvider
from routers import trip_routes
from tests.ops_helpers import START, forecast, rainy, three_day_plan


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "ops_api.sqlite")
    monkeypatch.delenv("OPS_WEBHOOK_URL", raising=False)
    main.app.dependency_overrides.update({
        trip_routes.get_weather_provider: lambda: RecordedWeatherProvider({"Goa, India": forecast(overrides={1: rainy(START)})}),
        trip_routes.get_fx_provider: lambda: RecordedFxProvider({"INR": 83}),
        trip_routes.get_today: lambda: START - timedelta(days=2),
    })
    async with httpx.AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as c:
        yield c
    main.app.dependency_overrides.clear()


async def test_trip_lifecycle_over_http(client):
    body = {"start_date": START.isoformat(), "plan": three_day_plan().model_dump(mode="json")}
    created = await client.post("/trips", json=body)
    assert created.status_code == 201
    trip_id = created.json()["id"]

    listed = (await client.get("/trips")).json()
    assert listed[0]["id"] == trip_id and listed[0]["open_alerts"] == 0

    run = (await client.post("/monitor/run")).json()
    assert len(run["alerts_created"]) == 1

    alerts = (await client.get(f"/trips/{trip_id}/alerts", params={"status": "open"})).json()
    assert alerts[0]["affected_days"] == [1]

    [proposal] = (await client.get(f"/trips/{trip_id}/proposals", params={"status": "pending"})).json()
    approved = await client.post(f"/proposals/{proposal['id']}/approve", json={"note": "fine by me"})
    assert approved.status_code == 200 and approved.json()["plan_version"] == 2

    again = await client.post(f"/proposals/{proposal['id']}/approve")
    assert again.status_code == 409

    notes = (await client.get("/notifications", params={"trip_id": trip_id})).json()
    assert notes[0]["event"] == "proposal.approved"


async def test_unknown_ids_are_404(client):
    assert (await client.get("/trips/nope")).status_code == 404
    assert (await client.post("/proposals/nope/approve")).status_code == 404
    assert (await client.post("/alerts/nope/dismiss")).status_code == 404
