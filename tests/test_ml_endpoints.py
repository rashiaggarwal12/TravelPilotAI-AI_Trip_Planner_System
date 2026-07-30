"""Phase 1 acceptance: both models are callable via FastAPI endpoints."""

import httpx
from httpx import ASGITransport

import main


async def test_predict_cost_endpoint_returns_valid_schema():
    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/predict/cost", json={
            "destination": "Goa, India",
            "season": "Peak",
            "travel_style": "Mid-range",
            "duration_days": 5,
            "party_size": 2,
        })

    assert response.status_code == 200
    body = response.json()
    assert body["predicted_total_cost_usd"] > 0
    assert body["destination_recognized"] is True
    assert body["model_mae_usd"] > 0
    assert body["model_rmse_usd"] > 0


async def test_predict_cost_rejects_invalid_season():
    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/predict/cost", json={
            "destination": "Goa, India",
            "season": "Monsoon",
            "travel_style": "Mid-range",
            "duration_days": 5,
            "party_size": 2,
        })

    assert response.status_code == 422


async def test_recommend_endpoint_returns_valid_schema():
    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/recommend", json={
            "interests": ["beach", "relaxation"],
            "top_k": 3,
        })

    assert response.status_code == 200
    body = response.json()
    assert len(body["recommendations"]) == 3
    assert 0.0 <= body["model_precision_at_k"] <= 1.0


async def test_recommend_rejects_unknown_interest():
    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/recommend", json={"interests": ["skydiving"]})

    assert response.status_code == 422
