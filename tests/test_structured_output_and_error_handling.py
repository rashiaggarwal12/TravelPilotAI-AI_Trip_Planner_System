"""Phase 0 acceptance: /query returns valid TravelResponse JSON validated
against the Pydantic schema, and fails loudly (structured error) instead of
silently degrading when the agent doesn't produce a structured result
(bug #5's backend counterpart).
"""

import httpx
from httpx import ASGITransport

from models.travel_response import TravelResponse


async def test_query_returns_schema_valid_travel_response(
    monkeypatch, sample_travel_response, app_with_lifespan
):
    async def fake_ainvoke(payload, config=None):
        return {"structured_response": sample_travel_response}

    monkeypatch.setattr(app_with_lifespan.state.travel_agent, "ainvoke", fake_ainvoke)

    transport = ASGITransport(app=app_with_lifespan)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"question": "Plan a trip to Goa"})

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True

    validated = TravelResponse.model_validate(body["data"])
    assert validated.trip_summary.destination == sample_travel_response.trip_summary.destination


async def test_query_fails_loudly_when_agent_has_no_structured_response(
    monkeypatch, app_with_lifespan
):
    async def fake_ainvoke(payload, config=None):
        return {"messages": []}  # no structured_response

    monkeypatch.setattr(app_with_lifespan.state.travel_agent, "ainvoke", fake_ainvoke)

    transport = ASGITransport(app=app_with_lifespan)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"question": "Plan a trip to Goa"})

    assert response.status_code == 502
    body = response.json()
    assert body["success"] is False
    assert body["error"]["type"] == "AgentExecutionError"


async def test_query_returns_verification_summary(
    monkeypatch, sample_travel_response, app_with_lifespan
):
    from models.verification import VerificationReport, VerificationRound, Violation

    final_report = VerificationReport(violations=[
        Violation(check="schedule.meal_coverage", severity="warning", owner="experience",
                  message="Day 2 has no meal stops."),
    ])

    async def fake_ainvoke(payload, config=None):
        return {
            "structured_response": sample_travel_response,
            "verification": final_report,
            "repair_attempts": 1,
            "verification_history": [
                VerificationRound(round=0, stage="initial", error_count=3, warning_count=1,
                                  error_checks=["budget.line_items_sum"]),
                VerificationRound(round=1, stage="deterministic_fix", error_count=0, warning_count=1,
                                  error_checks=[]),
            ],
        }

    monkeypatch.setattr(app_with_lifespan.state.travel_agent, "ainvoke", fake_ainvoke)

    transport = ASGITransport(app=app_with_lifespan)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/query", json={"question": "Plan a trip to Goa"})

    assert response.status_code == 200
    verification = response.json()["verification"]
    assert verification["passed"] is True
    assert verification["initial_error_count"] == 3
    assert verification["final_error_count"] == 0
    assert verification["repair_attempts"] == 1
    assert verification["violations"][0]["severity"] == "warning"
