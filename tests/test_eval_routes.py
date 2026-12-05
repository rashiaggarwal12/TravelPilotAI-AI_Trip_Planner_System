"""Phase 2 acceptance: eval results are stored and queryable via API."""

import httpx
from httpx import ASGITransport

import eval.storage as storage
import main


async def test_eval_endpoint_returns_none_summary_when_no_run_yet(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/eval/retrieval")

    assert response.status_code == 200
    body = response.json()
    assert body["eval_type"] == "retrieval"
    assert body["summary"] is None


async def test_eval_endpoint_returns_persisted_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    storage.save_eval_run("retrieval", {"mean_precision_at_k": 0.733, "n_queries": 12})

    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/eval/retrieval")

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["mean_precision_at_k"] == 0.733


async def test_list_all_evals_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    storage.save_eval_run("groundedness", {"hallucination_reduction_pct": 40.0})

    transport = ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/eval")

    assert response.status_code == 200
    body = response.json()
    assert set(body["evals"].keys()) == {"retrieval", "groundedness", "architecture", "verification", "monitoring"}
    assert body["evals"]["groundedness"]["summary"]["hallucination_reduction_pct"] == 40.0
