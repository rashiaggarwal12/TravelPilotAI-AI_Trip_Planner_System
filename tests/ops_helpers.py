"""Shared builders for travel-ops tests."""

from datetime import date, timedelta
from typing import Dict, List

from models.travel_response import DayPlan, Stop
from models.trip_ops import DailyWeather, Trip
from tests.conftest import make_travel_response

START = date(2027, 3, 10)


def three_day_plan():
    """Goa plan: day 1 outdoor (fort, beach, cruise), day 2 mixed (church
    + parasailing), day 3 indoor only (museum, spa, meals)."""
    plan = make_travel_response()
    plan.trip_summary.duration_days = 3
    plan.itinerary.append(DayPlan(
        day=3,
        theme="Museums and spa",
        stops=[
            Stop(start_time="10:00", duration_minutes=120, title="Goa State Museum",
                 location="Goa State Museum, Panaji", category="sightseeing", cost_usd=2),
            Stop(start_time="12:30", duration_minutes=60, title="Lunch", location="Ritz Classic",
                 category="meal", cost_usd=15),
            Stop(start_time="14:00", duration_minutes=120, title="Ayurvedic spa afternoon",
                 location="Hotel spa", category="activity", cost_usd=40),
        ],
        estimated_cost_usd=120,
    ))
    return plan


def make_trip(plan=None, start: date = START, trip_id: str = "trip1", version: int = 1) -> Trip:
    return Trip(id=trip_id, start_date=start, plan=plan or three_day_plan(), plan_version=version,
                created_at="2027-01-01T00:00:00+00:00", updated_at="2027-01-01T00:00:00+00:00")


def fine(d: date) -> DailyWeather:
    return DailyWeather(date=d, precipitation_probability_pct=10, precipitation_mm=0, temp_max_c=30,
                        temp_min_c=22, wind_max_kmh=12, weather_code=1)


def rainy(d: date, mm: float = 12, prob: float = 85, code: int = 63) -> DailyWeather:
    return DailyWeather(date=d, precipitation_probability_pct=prob, precipitation_mm=mm, temp_max_c=27,
                        temp_min_c=22, wind_max_kmh=20, weather_code=code)


def forecast(start: date = START, days: int = 3, overrides: Dict[int, DailyWeather] = None) -> List[DailyWeather]:
    """Fine weather for trip days 1..days, with per-day-number overrides."""
    overrides = overrides or {}
    return [overrides.get(n, fine(start + timedelta(days=n - 1))) for n in range(1, days + 1)]
