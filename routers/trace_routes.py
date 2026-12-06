from typing import Optional

from fastapi import APIRouter

from exception.exceptionhandling import NotFoundError
from observability.tracing import get_trace, list_traces

router = APIRouter(prefix="/traces", tags=["observability"])


@router.get("")
def traces(thread_id: Optional[str] = None, limit: int = 20):
    """Recent /query traces (summaries), newest first."""
    return list_traces(thread_id=thread_id, limit=limit)


@router.get("/{trace_id}")
def trace(trace_id: int):
    """One trace with every node, LLM and tool span."""
    found = get_trace(trace_id)
    if found is None:
        raise NotFoundError(f"Trace {trace_id} not found", details={"trace_id": trace_id})
    return found
