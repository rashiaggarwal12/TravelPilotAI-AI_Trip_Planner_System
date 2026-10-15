"""Typed contract for a generated trip plan.

All money is numeric USD (``*_usd``) so plans can be verified by code —
budget sums, regressor agreement, per-day cost coverage — instead of
string-parsing "₹5,000"-style values. Each day is a list of timed stops so
schedules can be checked for overlaps, day length and meal coverage.
"""

import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

TravelStyle = Literal["Budget", "Mid-range", "Luxury"]
Season = Literal["Peak", "Shoulder", "Off-Season"]

STOP_CATEGORIES = ("sightseeing", "meal", "activity", "transit", "shopping", "nightlife", "rest", "other")

_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)?\s*$", re.IGNORECASE)


def normalize_time(value: str) -> str:
    """Normalizes "9 AM", "9:30pm", "09:00" to "HH:MM". Unparseable values
    are returned unchanged so the verifier can flag them, rather than
    failing schema validation and throwing away the whole plan.
    """
    match = _TIME_RE.match(str(value))
    if not match:
        return value

    hour, minute, meridiem = int(match.group(1)), int(match.group(2) or 0), match.group(3)
    if meridiem:
        is_pm = meridiem.lower().startswith("p")
        if hour == 12:
            hour = 0
        if is_pm:
            hour += 12

    if hour > 23 or minute > 59:
        return value

    return f"{hour:02d}:{minute:02d}"


def _coerce_money(value):
    """Accepts 1200, "1200", "$1,200", "USD 1200.50" -> float. Anything
    else is passed through so pydantic raises a normal validation error.
    """
    if isinstance(value, str):
        cleaned = re.sub(r"[^\d.\-]", "", value)
        if cleaned not in ("", ".", "-"):
            return float(cleaned)
    return value


# -----------------------------
# Trip Summary
# -----------------------------

class TripSummary(BaseModel):
    destination: str = Field(..., description='Destination as "City, Country"')
    duration_days: int = Field(..., ge=1, le=30)
    party_size: int = Field(1, ge=1, le=20)
    travel_style: TravelStyle
    season: Season = Field(..., description="Season of travel at the destination")
    total_budget_usd: float = Field(..., ge=0, description="Estimated total trip budget in USD, from predict_trip_cost")
    best_time_to_visit: str

    _money = field_validator("total_budget_usd", mode="before")(_coerce_money)


# -----------------------------
# Weather
# -----------------------------

class WeatherInfo(BaseModel):
    temperature: str
    condition: str
    clothing_recommendation: str
    outdoor_activity_recommendation: str


# -----------------------------
# Day Itinerary
# -----------------------------

class Stop(BaseModel):
    start_time: str = Field(..., description="24h start time, HH:MM")
    duration_minutes: int = Field(..., ge=0, le=720)
    title: str = Field(..., description="What happens at this stop")
    location: str = Field(..., description="Specific place name, e.g. 'Fort Aguada'")
    category: str = Field("other", description=f"One of {list(STOP_CATEGORIES)}")
    cost_usd: float = Field(0.0, ge=0, description="Cost for the whole party in USD")

    _money = field_validator("cost_usd", mode="before")(_coerce_money)

    @field_validator("start_time", mode="before")
    @classmethod
    def _normalize_start_time(cls, v):
        return normalize_time(v)

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, v):
        v = str(v or "other").strip().lower()
        return v if v in STOP_CATEGORIES else "other"


class DayPlan(BaseModel):
    day: int = Field(..., ge=1)
    theme: str = ""
    stops: List[Stop]
    estimated_cost_usd: float = Field(..., ge=0, description="Total on-the-ground spend for the day in USD")

    _money = field_validator("estimated_cost_usd", mode="before")(_coerce_money)


# -----------------------------
# Hotel / Restaurant / Attraction / Activity
# -----------------------------

class Hotel(BaseModel):
    name: str
    price_per_night_usd: float = Field(..., ge=0)
    reason: str

    _money = field_validator("price_per_night_usd", mode="before")(_coerce_money)


class Restaurant(BaseModel):
    name: str
    cuisine: str
    approx_cost_per_person_usd: float = Field(..., ge=0)

    _money = field_validator("approx_cost_per_person_usd", mode="before")(_coerce_money)


class Attraction(BaseModel):
    name: str
    description: Optional[str] = "Not available"
    entry_fee_usd: Optional[float] = Field(None, ge=0, description="null if unknown, 0 if free")
    recommended_time: Optional[str] = "Not available"

    _money = field_validator("entry_fee_usd", mode="before")(_coerce_money)


class Activity(BaseModel):
    name: str
    duration_hours: float = Field(..., ge=0)
    cost_usd: float = Field(..., ge=0)
    difficulty: Optional[str] = "Not available"

    _money = field_validator("cost_usd", mode="before")(_coerce_money)


# -----------------------------
# Transportation
# -----------------------------

class Transportation(BaseModel):
    airport_transfer: Optional[str] = "Not available"
    public_transport: Optional[str] = "Not available"
    taxi: Optional[str] = "Not available"
    metro_bus_train: Optional[str] = "Not available"
    rental_vehicle: Optional[str] = "Not available"


# -----------------------------
# Budget Breakdown
# -----------------------------

BUDGET_CATEGORIES = ("accommodation", "food", "transportation", "attractions", "shopping", "miscellaneous")


class BudgetBreakdown(BaseModel):
    accommodation: float = Field(0.0, ge=0)
    food: float = Field(0.0, ge=0)
    transportation: float = Field(0.0, ge=0)
    attractions: float = Field(0.0, ge=0)
    shopping: float = Field(0.0, ge=0)
    miscellaneous: float = Field(0.0, ge=0)
    total_usd: float = Field(..., ge=0)

    _money = field_validator(*BUDGET_CATEGORIES, "total_usd", mode="before")(_coerce_money)

    def line_items_sum(self) -> float:
        return sum(getattr(self, c) for c in BUDGET_CATEGORIES)


# -----------------------------
# Currency
# -----------------------------

class CurrencyInfo(BaseModel):
    currency_name: str
    currency_code: str = Field(..., description="ISO 4217 code, e.g. INR")
    usd_to_local_rate: Optional[float] = Field(None, gt=0, description="1 USD = this many local units")
    conversion_example: str


# -----------------------------
# Complete Response
# -----------------------------

class TravelResponse(BaseModel):

    trip_summary: TripSummary

    weather: WeatherInfo

    itinerary: List[DayPlan]

    # Lists default to empty rather than being required: Groq validates the
    # tool call server-side, so one omitted list used to reject an entire
    # otherwise-complete plan. Missing hotels/restaurants/attractions are
    # caught by the verifier's structure.required_sections check instead.
    hotels: List[Hotel] = Field(default_factory=list)

    restaurants: List[Restaurant] = Field(default_factory=list)

    attractions: List[Attraction] = Field(default_factory=list)

    activities: List[Activity] = Field(default_factory=list)

    transportation: Transportation = Field(default_factory=Transportation)

    budget: BudgetBreakdown

    currency: Optional[CurrencyInfo] = None

    travel_tips: List[str] = Field(default_factory=list)

    trip_summary_points: List[str] = Field(default_factory=list)
