"""Travel-ops API: saved trips, alerts, proposals, approvals.

Handlers are plain ``def`` so FastAPI runs them in its threadpool: a
monitor pass or an LLM re-plan does blocking I/O and must not stall the
event loop.
"""

from datetime import date
from typing import List, Optional

from fastapi import APIRouter, Depends

from models.trip_ops import (
    Alert,
    CreateTripRequest,
    DecisionRequest,
    MonitorRunResult,
    Notification,
    Proposal,
    Trip,
    TripSummaryView,
)
from monitoring import service, store
from monitoring.signals import FxProvider, LiveFxProvider, OpenMeteoWeatherProvider, WeatherProvider

router = APIRouter(tags=["travel-ops"])


# Overridden in tests via app.dependency_overrides.
def get_weather_provider() -> WeatherProvider:
    return OpenMeteoWeatherProvider()


def get_fx_provider() -> FxProvider:
    return LiveFxProvider()


def get_today() -> date:
    return date.today()


def _summary_view(trip: Trip) -> TripSummaryView:
    return TripSummaryView(
        id=trip.id,
        destination=trip.plan.trip_summary.destination,
        start_date=trip.start_date,
        end_date=trip.end_date,
        status=trip.status,
        plan_version=trip.plan_version,
        open_alerts=len(store.list_alerts(trip_id=trip.id, status="open")),
    )


# -----------------------------
# Trips
# -----------------------------

@router.post("/trips", response_model=Trip, status_code=201)
def create_trip(request: CreateTripRequest, fx: FxProvider = Depends(get_fx_provider)):
    return service.create_trip(request, fx=fx)


@router.get("/trips", response_model=List[TripSummaryView])
def list_trips(status: Optional[str] = None):
    return [_summary_view(t) for t in store.list_trips(status=status)]


@router.get("/trips/{trip_id}", response_model=Trip)
def get_trip(trip_id: str):
    return service.require_trip(trip_id)


@router.get("/trips/{trip_id}/alerts", response_model=List[Alert])
def list_trip_alerts(trip_id: str, status: Optional[str] = None):
    service.require_trip(trip_id)
    return store.list_alerts(trip_id=trip_id, status=status)


@router.get("/trips/{trip_id}/proposals", response_model=List[Proposal])
def list_trip_proposals(trip_id: str, status: Optional[str] = None):
    service.require_trip(trip_id)
    return store.list_proposals(trip_id=trip_id, status=status)


# -----------------------------
# Monitor
# -----------------------------

@router.post("/monitor/run", response_model=MonitorRunResult)
def run_monitor(
    weather: WeatherProvider = Depends(get_weather_provider),
    fx: FxProvider = Depends(get_fx_provider),
    today: date = Depends(get_today),
):
    return service.run_monitor(weather, fx, today=today)


# -----------------------------
# Alerts
# -----------------------------

@router.get("/alerts/{alert_id}", response_model=Alert)
def get_alert(alert_id: str):
    return service.require_alert(alert_id)


@router.post("/alerts/{alert_id}/propose", response_model=Proposal, status_code=201)
def propose(
    alert_id: str,
    allow_llm: bool = True,
    weather: WeatherProvider = Depends(get_weather_provider),
    fx: FxProvider = Depends(get_fx_provider),
    today: date = Depends(get_today),
):
    return service.propose_for_alert(alert_id, weather, fx, today=today, allow_llm=allow_llm)


@router.post("/alerts/{alert_id}/dismiss", response_model=Alert)
def dismiss(alert_id: str, decision: Optional[DecisionRequest] = None):
    return service.dismiss_alert(alert_id, note=decision.note if decision else None)


# -----------------------------
# Proposals (human in the loop)
# -----------------------------

@router.get("/proposals/{proposal_id}", response_model=Proposal)
def get_proposal(proposal_id: str):
    return service.require_proposal(proposal_id)


@router.post("/proposals/{proposal_id}/approve", response_model=Trip)
def approve(proposal_id: str, decision: Optional[DecisionRequest] = None):
    return service.approve_proposal(proposal_id, note=decision.note if decision else None)


@router.post("/proposals/{proposal_id}/reject", response_model=Proposal)
def reject(proposal_id: str, decision: Optional[DecisionRequest] = None):
    return service.reject_proposal(proposal_id, note=decision.note if decision else None)


# -----------------------------
# Notifications
# -----------------------------

@router.get("/notifications", response_model=List[Notification])
def list_notifications(trip_id: Optional[str] = None, limit: int = 50):
    return store.list_notifications(trip_id=trip_id, limit=limit)
