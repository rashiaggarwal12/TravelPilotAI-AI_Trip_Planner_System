import httpx
import pytest
from httpx import ASGITransport
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from observability import tracing
from observability.tracing import TraceRecorder


@pytest.fixture(autouse=True)
def traces_db(tmp_path, monkeypatch):
    monkeypatch.setattr(tracing, "DB_PATH", tmp_path / "traces.sqlite")


def _graph():
    llm = GenericFakeChatModel(messages=iter([
        AIMessage(content="draft", usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}),
        AIMessage(content="final", usage_metadata={"input_tokens": 200, "output_tokens": 50, "total_tokens": 250}),
    ]))
    builder = StateGraph(MessagesState)
    builder.add_node("planner", lambda s: {"messages": [llm.invoke(s["messages"])]})
    builder.add_node("reviewer", lambda s: {"messages": [llm.invoke(s["messages"])]})
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "reviewer")
    builder.add_edge("reviewer", END)
    return builder.compile()


async def test_recorder_captures_nodes_llm_calls_and_tokens():
    recorder = TraceRecorder(thread_id="t1")
    await _graph().ainvoke({"messages": [("user", "plan a trip")]}, config={"callbacks": [recorder]})
    trace = recorder.finish()

    nodes = [s["name"] for s in trace["spans"] if s["kind"] == "node"]
    assert nodes == ["planner", "reviewer"]
    s = trace["summary"]
    assert s["llm_calls"] == 2 and s["input_tokens"] == 320 and s["output_tokens"] == 80
    assert set(s["node_ms"]) == {"planner", "reviewer"}
    assert all(sp["node"] in ("planner", "reviewer") for sp in trace["spans"] if sp["kind"] == "llm")


async def test_failed_run_is_traced_with_its_error():
    def boom(state):
        raise RuntimeError("tool exploded")

    builder = StateGraph(MessagesState)
    builder.add_node("planner", boom)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", END)
    recorder = TraceRecorder()
    with pytest.raises(RuntimeError):
        await builder.compile().ainvoke({"messages": [("user", "x")]}, config={"callbacks": [recorder]})
    trace = recorder.finish(RuntimeError("tool exploded"))
    assert trace["status"] == "error"
    assert trace["spans"][0]["error"].startswith("RuntimeError")


async def test_traces_are_stored_and_served(app_with_lifespan, sample_travel_response, monkeypatch):
    async def fake_ainvoke(payload, config=None):
        assert any(isinstance(cb, TraceRecorder) for cb in config["callbacks"])
        return {"structured_response": sample_travel_response}

    monkeypatch.setattr(app_with_lifespan.state.travel_agent, "ainvoke", fake_ainvoke)
    async with httpx.AsyncClient(transport=ASGITransport(app=app_with_lifespan), base_url="http://test") as client:
        body = (await client.post("/query", json={"question": "Goa trip", "thread_id": "abc"})).json()
        assert body["trace_id"] is not None

        listed = (await client.get("/traces", params={"thread_id": "abc"})).json()
        assert listed[0]["id"] == body["trace_id"] and "spans" not in listed[0]
        one = (await client.get(f"/traces/{body['trace_id']}")).json()
        assert one["status"] == "ok" and "spans" in one
        assert (await client.get("/traces/999999")).status_code == 404
