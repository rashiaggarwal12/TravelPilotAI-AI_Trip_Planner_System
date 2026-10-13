"""Bug #3: /query was declared `async def` but called the synchronous
`travel_agent.invoke(...)`, blocking the event loop so two concurrent
requests would serialize instead of running concurrently.
"""

import asyncio
import time

import httpx
from httpx import ASGITransport


async def test_query_endpoint_handles_concurrent_requests_without_serializing(
    monkeypatch, sample_travel_response, app_with_lifespan
):
    async def fake_ainvoke(payload, config=None):
        await asyncio.sleep(0.3)
        return {"structured_response": sample_travel_response}

    monkeypatch.setattr(app_with_lifespan.state.travel_agent, "ainvoke", fake_ainvoke)

    transport = ASGITransport(app=app_with_lifespan)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start = time.perf_counter()
        responses = await asyncio.gather(
            client.post("/query", json={"question": "Plan a trip to Goa"}),
            client.post("/query", json={"question": "Plan a trip to Kerala"}),
        )
        elapsed = time.perf_counter() - start

    for response in responses:
        assert response.status_code == 200

    # If the endpoint still called the synchronous .invoke() from inside
    # `async def`, these two 0.3s calls would block the event loop and
    # serialize to ~0.6s+. With .ainvoke() they run concurrently.
    assert elapsed < 0.55, f"requests appear to have serialized (took {elapsed:.2f}s)"
