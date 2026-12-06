import asyncio
import os
import sys
import uuid
from datetime import date
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from agent.multi_agent_workflow import MultiAgentGraphBuilder
from agent.verification_loop import summarize_verification
from exception.exceptionhandling import AgentExecutionError, register_exception_handlers
from logger.logging import get_logger
from models.travel_response import TravelResponse
from models.verification import VerificationSummary
from routers.eval_routes import router as eval_router
from routers.ml_routes import router as ml_router
from routers.trip_routes import router as trip_router
from routers.trace_routes import router as trace_router
from observability.tracing import TraceRecorder, save_trace
from models.trip_ops import CreateTripRequest
from monitoring import service as ops_service
from monitoring.scheduler import monitor_loop
from monitoring.signals import LiveFxProvider
from utils import db
from utils.currency_backfill import backfill_currency

load_dotenv()

logger = get_logger(__name__)

# Conversation memory (LangGraph checkpointer): Postgres when DATABASE_URL
# is set, else a local SQLite file.
CHECKPOINT_DB_PATH = "checkpoints.sqlite"


@asynccontextmanager
async def open_checkpointer():
    url = db.database_url()
    # psycopg's async driver needs a selector event loop, which Windows'
    # default (Proactor) loop isn't; the Docker/Linux deployment is
    # unaffected. Locally on Windows, fall back to SQLite.
    if url and sys.platform != "win32":
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(url) as saver:
            await saver.setup()
            logger.info("Checkpointer: Postgres")
            yield saver
        return
    if url:
        logger.warning("DATABASE_URL is set, but the async Postgres checkpointer is unsupported on Windows; "
                       "using SQLite at %s for conversation memory.", CHECKPOINT_DB_PATH)
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB_PATH) as saver:
        logger.info("Checkpointer: SQLite at %s", CHECKPOINT_DB_PATH)
        yield saver


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_checkpointer() as checkpointer:
        graph_builder = MultiAgentGraphBuilder(model_provider="groq")
        app.state.travel_agent = graph_builder(checkpointer=checkpointer)

        monitor_task = None
        ops_cfg = ops_service.monitoring_config()
        if ops_cfg.get("enabled"):
            interval = ops_cfg.get("interval_minutes", 180)
            monitor_task = asyncio.create_task(monitor_loop(interval))
            logger.info("Trip monitor running every %s minute(s)", interval)
        try:
            yield
        finally:
            if monitor_task is not None:
                monitor_task.cancel()


# ---------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------

app = FastAPI(
    title="TravelPilot AI API",
    description="Agentic AI Travel Planning Platform",
    version="1.0.0",
    lifespan=lifespan,
)

register_exception_handlers(app)

# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ml_router)
app.include_router(eval_router)
app.include_router(trip_router)
app.include_router(trace_router)

# ---------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------


def fx_provider():
    """Exchange-rate source for /query (patched in tests)."""
    return LiveFxProvider()


class QueryRequest(BaseModel):
    question: str
    thread_id: Optional[str] = None
    # When given, the agent plans for this date (season, weather), and the
    # plan is saved as a monitored trip starting on it (see /trips) unless
    # `monitor` is false.
    start_date: Optional[date] = None
    monitor: bool = True


def agent_question(query: QueryRequest) -> str:
    """The user's question, plus the start date when known, so the agent
    picks the right season instead of guessing one."""
    if query.start_date is None:
        return query.question
    d = query.start_date
    return f"{query.question}\n\nThe trip starts on {d.strftime('%A')}, {d.day} {d.strftime('%B %Y')}."


class QueryResponse(BaseModel):
    success: bool
    thread_id: str
    data: TravelResponse
    verification: Optional[VerificationSummary] = None
    trip_id: Optional[str] = None
    trace_id: Optional[int] = None


# ---------------------------------------------------------
# Health Check
# ---------------------------------------------------------

@app.get("/")
async def root():
    return {
        "status": "running",
        "application": "TravelPilot AI",
        "version": "1.0.0",
    }


# ---------------------------------------------------------
# Generate Travel Plan
# ---------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
async def query_travel_agent(query: QueryRequest, request: Request):

    thread_id = query.thread_id or str(uuid.uuid4())

    logger.info("Received /query request (thread_id=%s): %s", thread_id, query.question)

    messages = {
        "messages": [
            agent_question(query)
        ]
    }

    recorder = TraceRecorder(thread_id=thread_id)
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [recorder]}

    try:
        result = await request.app.state.travel_agent.ainvoke(messages, config=config)
    except Exception as e:
        await _store_trace(recorder, error=e)
        raise
    trace_id = await _store_trace(recorder)

    structured_response = (
        result.get("structured_response") if isinstance(result, dict) else None
    )

    if structured_response is None:
        raise AgentExecutionError(
            "The travel agent did not produce a structured itinerary."
        )

    verification = summarize_verification(result)

    # The LLM often omits the currency block; derive it from the
    # destination so the UI and the trip monitor always have one.
    structured_response = await asyncio.to_thread(backfill_currency, structured_response, fx_provider())

    if verification is not None:
        logger.info(
            "Generated itinerary (thread_id=%s): verification passed=%s, errors %d -> %d after %d repair(s)",
            thread_id, verification.passed, verification.initial_error_count,
            verification.final_error_count, verification.repair_attempts,
        )

    trip_id = None
    if query.start_date is not None and query.monitor:
        trip = await asyncio.to_thread(
            ops_service.create_trip,
            CreateTripRequest(start_date=query.start_date, plan=structured_response, verification=verification),
        )
        trip_id = trip.id

    return QueryResponse(
        success=True,
        thread_id=thread_id,
        data=structured_response,
        verification=verification,
        trip_id=trip_id,
        trace_id=trace_id,
    )


async def _store_trace(recorder: "TraceRecorder", error: Optional[BaseException] = None) -> Optional[int]:
    """Persist the run's trace; observability must never fail the request."""
    try:
        trace = recorder.finish(error)
        trace_id = await asyncio.to_thread(save_trace, trace)
        s = trace["summary"]
        logger.info("Trace %s: %.1fs, %d LLM call(s), %d in / %d out tokens, %d tool call(s)",
                    trace_id, trace["total_ms"] / 1000, s["llm_calls"], s["input_tokens"],
                    s["output_tokens"], s["tool_calls"])
        return trace_id
    except Exception:
        logger.exception("Could not store trace")
        return None


# ---------------------------------------------------------
# Generate LangGraph Diagram
# ---------------------------------------------------------

@app.get("/graph")
async def graph_image(request: Request):

    png_graph = request.app.state.travel_agent.get_graph().draw_mermaid_png()

    with open("my_graph.png", "wb") as f:
        f.write(png_graph)

    return {
        "success": True,
        "message": "Graph generated successfully.",
        "location": os.path.abspath("my_graph.png"),
    }
