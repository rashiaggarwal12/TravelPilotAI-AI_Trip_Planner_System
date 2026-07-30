"""Phase 0 acceptance: /query returns valid TravelResponse JSON validated
against the Pydantic schema, and fails loudly (structured error) instead of
silently degrading when the agent doesn't produce a structured result
(bug #5's backend counterpart).
"""

import httpx
from httpx import ASGITransport

import main
from models.travel_response import TravelResponse


async def test_query_returns_schema_valid_travel_response(monkeypatch, sample_travel_response):
    async def fake_ainvoke(payload):
        return {"structured_response": sample_travel_response}

    monkeypatch.setattr(main.travel_agent, "ainvoke", fake_ainvoke)

    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"question": "Plan a trip to Goa"})

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True

    validated = TravelResponse.model_validate(body["data"])
    assert validated.trip_summary.destination == sample_travel_response.trip_summary.destination


async def test_query_fails_loudly_when_agent_has_no_structured_response(monkeypatch):
    async def fake_ainvoke(payload):
        return {"messages": []}  # no structured_response

    monkeypatch.setattr(main.travel_agent, "ainvoke", fake_ainvoke)

    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"question": "Plan a trip to Goa"})

    assert response.status_code == 502
    body = response.json()
    assert body["success"] is False
    assert body["error"]["type"] == "AgentExecutionError"
