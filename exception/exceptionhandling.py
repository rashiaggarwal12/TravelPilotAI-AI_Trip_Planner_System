from fastapi import Request
from fastapi.responses import JSONResponse

from logger.logging import get_logger

logger = get_logger(__name__)


class TravelPlannerError(Exception):
    """Base exception for all TravelPilot AI domain errors."""

    status_code = 500

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(TravelPlannerError):
    """Raised when required configuration (API keys, config file) is missing or invalid."""

    status_code = 500


class ModelNotTrainedError(ConfigurationError):
    """Raised when a trained ML artifact (joblib/pkl) is missing from disk."""

    status_code = 500


class ExternalAPIError(TravelPlannerError):
    """Raised when an external API call fails after retries are exhausted."""

    status_code = 502


class WeatherServiceError(ExternalAPIError):
    pass


class CurrencyServiceError(ExternalAPIError):
    pass


class PlaceSearchServiceError(ExternalAPIError):
    pass


class AgentExecutionError(TravelPlannerError):
    """Raised when the LangGraph agent fails to produce a result."""

    status_code = 502


class StructuredOutputError(TravelPlannerError):
    """Raised when the LLM's final answer cannot be validated against TravelResponse."""

    status_code = 502


class NotFoundError(TravelPlannerError):
    """Raised when a trip, alert or proposal id does not exist."""

    status_code = 404


class ConflictError(TravelPlannerError):
    """Raised when an action no longer applies, e.g. approving a proposal
    whose trip has changed since it was drafted."""

    status_code = 409


def _error_payload(error_type: str, message: str, details: dict | None = None) -> dict:
    return {
        "success": False,
        "error": {
            "type": error_type,
            "message": message,
            "details": details or {},
        },
    }


async def travel_planner_error_handler(request: Request, exc: TravelPlannerError) -> JSONResponse:
    logger.error("%s: %s | details=%s", type(exc).__name__, exc.message, exc.details)
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_payload(type(exc).__name__, exc.message, exc.details),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content=_error_payload("InternalServerError", "An unexpected error occurred."),
    )


def register_exception_handlers(app) -> None:
    app.add_exception_handler(TravelPlannerError, travel_planner_error_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
