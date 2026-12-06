"""Per-request traces of the agent graph: nodes, LLM calls, tool calls.

A LangChain callback handler collects spans while the graph runs (pass it
in the run config); `finish()` turns them into a stored trace with a
summary: total latency, time per node, LLM calls and tokens per model,
tool calls, and errors. Free and self-hosted, so it answers "where did
this plan's 90 seconds and 20k tokens go?" without a tracing service.
Setting LANGSMITH_TRACING=true additionally sends LangChain's own traces
to LangSmith, with no code change.
"""

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from logger.logging import get_logger
from monitoring.store import now_iso
from utils import db

logger = get_logger(__name__)

DB_PATH = Path(__file__).resolve().parent / "traces.sqlite"


class TraceRecorder(BaseCallbackHandler):
    """Collects spans for one graph run. Thread-safe: LangChain may call
    sync handlers from worker threads during an async run."""

    def __init__(self, thread_id: Optional[str] = None):
        self.thread_id = thread_id
        self.started = time.perf_counter()
        self._open: Dict[UUID, Dict] = {}
        self.spans: List[Dict] = []
        self._lock = threading.Lock()

    # -------------------- span bookkeeping --------------------

    def _start(self, run_id: UUID, kind: str, name: str, **extra) -> None:
        with self._lock:
            self._open[run_id] = {
                "kind": kind, "name": name, "start_ms": round((time.perf_counter() - self.started) * 1000),
                "_t0": time.perf_counter(), **extra,
            }

    def _end(self, run_id: UUID, error: Optional[BaseException] = None, **extra) -> None:
        with self._lock:
            span = self._open.pop(run_id, None)
            if span is None:
                return
            span["duration_ms"] = round((time.perf_counter() - span.pop("_t0")) * 1000)
            if error is not None:
                span["error"] = f"{type(error).__name__}: {str(error)[:200]}"
            span.update({k: v for k, v in extra.items() if v is not None})
            self.spans.append(span)

    # -------------------- graph nodes --------------------

    def on_chain_start(self, serialized, inputs, *, run_id, metadata=None, name=None, **kwargs):
        node = (metadata or {}).get("langgraph_node")
        # Only the node's own chain, not the runnables nested inside it.
        if node and (name or "") == node:
            self._start(run_id, "node", node)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._end(run_id)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    # -------------------- LLM calls --------------------

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        meta = metadata or {}
        model = meta.get("ls_model_name") or (serialized or {}).get("kwargs", {}).get("model_name") or "unknown"
        self._start(run_id, "llm", model, node=meta.get("langgraph_node"))

    def on_llm_start(self, serialized, prompts, *, run_id, metadata=None, **kwargs):
        meta = metadata or {}
        self._start(run_id, "llm", meta.get("ls_model_name") or "unknown", node=meta.get("langgraph_node"))

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = _usage(response)
        self._end(run_id, input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    # -------------------- tools --------------------

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, name=None, **kwargs):
        tool = name or (serialized or {}).get("name") or "tool"
        self._start(run_id, "tool", tool, node=(metadata or {}).get("langgraph_node"))

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._end(run_id)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    # -------------------- result --------------------

    def finish(self, error: Optional[BaseException] = None) -> Dict[str, Any]:
        with self._lock:
            spans = sorted(self.spans, key=lambda s: s["start_ms"])
        llm = [s for s in spans if s["kind"] == "llm"]
        by_model: Dict[str, Dict] = {}
        for s in llm:
            m = by_model.setdefault(s["name"], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "ms": 0})
            m["calls"] += 1
            m["input_tokens"] += s.get("input_tokens") or 0
            m["output_tokens"] += s.get("output_tokens") or 0
            m["ms"] += s["duration_ms"]
        node_ms: Dict[str, int] = {}
        for s in spans:
            if s["kind"] == "node":
                node_ms[s["name"]] = node_ms.get(s["name"], 0) + s["duration_ms"]
        return {
            "thread_id": self.thread_id,
            "total_ms": round((time.perf_counter() - self.started) * 1000),
            "status": "error" if error is not None else "ok",
            "error": f"{type(error).__name__}: {str(error)[:300]}" if error is not None else None,
            "summary": {
                "llm_calls": len(llm),
                "input_tokens": sum(m["input_tokens"] for m in by_model.values()),
                "output_tokens": sum(m["output_tokens"] for m in by_model.values()),
                "tool_calls": sum(1 for s in spans if s["kind"] == "tool"),
                "errors": sum(1 for s in spans if "error" in s),
                "by_model": by_model,
                "node_ms": node_ms,
            },
            "spans": spans,
        }


def _usage(response) -> Dict[str, int]:
    """Token usage from an LLMResult: message usage_metadata (LangChain's
    standard field) first, then provider llm_output."""
    for generations in getattr(response, "generations", None) or []:
        for g in generations:
            usage = getattr(getattr(g, "message", None), "usage_metadata", None)
            if usage:
                return {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}
    token_usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    return {"input_tokens": token_usage.get("prompt_tokens"), "output_tokens": token_usage.get("completion_tokens")}


# -------------------- storage --------------------

_initialized = set()


def _init():
    key = db.database_url() or str(DB_PATH)
    if key in _initialized:
        return
    with db.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS traces (
                id {serial_pk},
                thread_id TEXT,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                total_ms INTEGER NOT NULL,
                data_json TEXT NOT NULL
            )
        """)
    _initialized.add(key)


def save_trace(trace: Dict) -> int:
    _init()
    with db.connect(DB_PATH) as conn:
        return conn.execute(
            "INSERT INTO traces (thread_id, created_at, status, total_ms, data_json) VALUES (?, ?, ?, ?, ?) RETURNING id",
            (trace.get("thread_id"), now_iso(), trace["status"], trace["total_ms"], json.dumps(trace)),
        ).fetchone()["id"]


def _row(r) -> Dict:
    return {"id": r["id"], "created_at": r["created_at"], **json.loads(r["data_json"])}


def get_trace(trace_id: int) -> Optional[Dict]:
    _init()
    with db.connect(DB_PATH) as conn:
        r = conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
    return _row(r) if r else None


def list_traces(thread_id: Optional[str] = None, limit: int = 20) -> List[Dict]:
    """Newest first, without spans (fetch one trace for those)."""
    _init()
    sql, params = "SELECT * FROM traces", []
    if thread_id:
        sql += " WHERE thread_id = ?"
        params.append(thread_id)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with db.connect(DB_PATH) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [{k: v for k, v in _row(r).items() if k != "spans"} for r in rows]
