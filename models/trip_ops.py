"""Typed contract for travel-ops: saved trips, the alerts the monitor
raises against them, re-plan proposals, and notifications.

A trip is a verified plan pinned to calendar dates. Plans themselves only
know day numbers, so ``start_date`` is what lets the monitor line a
forecast up with "day 3".
"""

from datetime import date, timedelta
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from models.travel_response import TravelResponse
from models.verification import VerificationSummary

AlertKind = Literal["weather", "currency"]
AlertSeverity = Literal["info", "warning", "critical"]
# open: needs attention. resolved: an approved proposal fixed it.
# cleared: a later monitor run found the condition gone (forecast changed).
# dismissed: a person decided not to act on it.
AlertStatus = Literal["open", "resolved", "cleared", "dismissed"]
ProposalStatus = Literal["pending", "approved", "rejected", "superseded"]
TripStatus = Literal["active", "completed", "cancelled"]


# -----------------------------
# Signals (what the monitor observes)
# -----------------------------

class DailyWeather(BaseModel):
    date: date
    precipitation_probability_pct: Optional[float] = None
    precipitation_mm: Optional[float] = None
    temp_max_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    wind_max_kmh: Optional[float] = None
    weather_code: Optional[int] = Field(None, description="WMO weather interpretation code")


class FxQuote(BaseModel):
    currency_code: str
    usd_to_local_rate: float = Field(..., gt=0)


# -----------------------------
# Trips
# -----------------------------

class Trip(BaseModel):
    id: str
    start_date: date
    status: TripStatus = "active"
    plan: TravelResponse
    plan_version: int = 1
    verification: Optional[VerificationSummary] = None
    created_at: str
    updated_at: str

    @property
    def end_date(self) -> date:
        return self.start_date + timedelta(days=max(len(self.plan.itinerary), 1) - 1)

    def date_of_day(self, day_number: int) -> date:
        return self.start_date + timedelta(days=day_number - 1)


class CreateTripRequest(BaseModel):
    start_date: date
    plan: TravelResponse
    verification: Optional[VerificationSummary] = None


class TripSummaryView(BaseModel):
    id: str
    destination: str
    start_date: date
    end_date: date
    status: TripStatus
    plan_version: int
    open_alerts: int


# -----------------------------
# Alerts
# -----------------------------

class AffectedStop(BaseModel):
    day: int
    stop_index: int
    title: str
    location: str


class Alert(BaseModel):
    id: str
    trip_id: str
    kind: AlertKind
    severity: AlertSeverity
    status: AlertStatus = "open"
    title: str
    message: str
    # Stable identity of the underlying condition, so repeated monitor
    # runs update one alert instead of raising duplicates.
    fingerprint: str
    affected_days: List[int] = []
    affected_stops: List[AffectedStop] = []
    evidence: Dict = Field(default_factory=dict)
    plan_version: int
    created_at: str
    updated_at: str


# -----------------------------
# Proposals
# -----------------------------

class ProposalCheck(BaseModel):
    """How the proposed plan fares against the same gates as a new plan."""

    verification_errors_before: int
    verification_errors_after: int
    new_error_checks: List[str] = []
    resolves_alert: bool
    passed: bool = Field(..., description="No new verification errors and the alert's condition is gone")


class Proposal(BaseModel):
    id: str
    trip_id: str
    alert_id: str
    status: ProposalStatus = "pending"
    # deterministic: code-only re-plan (day swap, re-pricing), no LLM call.
    # llm: section-level patch from the repair model.
    strategy: Literal["deterministic", "llm"]
    summary: str
    changes: List[str] = []
    base_plan_version: int
    proposed_plan: TravelResponse
    check: ProposalCheck
    created_at: str
    decided_at: Optional[str] = None
    decision_note: Optional[str] = None


class DecisionRequest(BaseModel):
    note: Optional[str] = None


# -----------------------------
# Notifications / monitor runs
# -----------------------------

class Notification(BaseModel):
    id: int
    trip_id: Optional[str] = None
    event: str
    message: str
    payload: Dict = Field(default_factory=dict)
    created_at: str


class MonitorRunResult(BaseModel):
    run_at: str
    trips_checked: int = 0
    alerts_created: List[str] = []
    alerts_updated: List[str] = []
    alerts_cleared: List[str] = []
    proposals_created: List[str] = []
    errors: List[str] = []
