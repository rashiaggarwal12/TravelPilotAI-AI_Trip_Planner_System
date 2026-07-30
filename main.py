import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.agentic_workflow import GraphBuilder
from exception.exceptionhandling import AgentExecutionError, register_exception_handlers
from logger.logging import get_logger
from models.travel_response import TravelResponse
from routers.ml_routes import router as ml_router

load_dotenv()

logger = get_logger(__name__)

# ---------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------

app = FastAPI(
    title="TravelPilot AI API",
    description="Agentic AI Travel Planning Platform",
    version="1.0.0",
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

# ---------------------------------------------------------
# Graph Initialization
# ---------------------------------------------------------

graph_builder = GraphBuilder(model_provider="groq")
travel_agent = graph_builder()

# ---------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    success: bool
    data: TravelResponse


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
async def query_travel_agent(query: QueryRequest):

    logger.info("Received /query request: %s", query.question)

    messages = {
        "messages": [
            query.question
        ]
    }

    result = await travel_agent.ainvoke(messages)

    structured_response = (
        result.get("structured_response") if isinstance(result, dict) else None
    )

    if structured_response is None:
        raise AgentExecutionError(
            "The travel agent did not produce a structured itinerary."
        )

    logger.info("Successfully generated itinerary for: %s", query.question)

    return QueryResponse(success=True, data=structured_response)


# ---------------------------------------------------------
# Generate LangGraph Diagram
# ---------------------------------------------------------

@app.get("/graph")
async def graph_image():

    png_graph = travel_agent.get_graph().draw_mermaid_png()

    with open("my_graph.png", "wb") as f:
        f.write(png_graph)

    return {
        "success": True,
        "message": "Graph generated successfully.",
        "location": os.path.abspath("my_graph.png"),
    }
