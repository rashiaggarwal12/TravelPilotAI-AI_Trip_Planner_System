"""Schema v2: money is numeric USD and stop times normalize to HH:MM, so
plans can be checked by code. Messy-but-unambiguous LLM output is
coerced; ambiguous values are left for the verifier to flag rather than
failing validation and discarding the whole plan.
"""

import pytest
from pydantic import ValidationError

from models.travel_response import BudgetBreakdown, Hotel, Stop, normalize_time


@pytest.mark.parametrize("raw,expected", [
    ("09:00", "09:00"),
    ("9:00", "09:00"),
    ("9 AM", "09:00"),
    ("9:30pm", "21:30"),
    ("12 pm", "12:00"),
    ("12:15 a.m.", "00:15"),
    ("morning", "morning"),  # left for schedule.time_format to flag
    ("25:00", "25:00"),
])
def test_normalize_time(raw, expected):
    assert normalize_time(raw) == expected


@pytest.mark.parametrize("raw,expected", [(120, 120.0), ("$1,200", 1200.0), ("USD 85.50", 85.5)])
def test_money_fields_coerce_unambiguous_strings(raw, expected):
    assert Hotel(name="H", price_per_night_usd=raw, reason="r").price_per_night_usd == expected


def test_money_fields_reject_non_numeric_text():
    with pytest.raises(ValidationError):
        Hotel(name="H", price_per_night_usd="ask at desk", reason="r")


def test_negative_money_rejected():
    with pytest.raises(ValidationError):
        BudgetBreakdown(total_usd=-5)


def test_unknown_stop_category_maps_to_other():
    stop = Stop(start_time="10am", duration_minutes=30, title="t", location="l", category="Sightseeing Tour")
    assert stop.category == "other"
    assert stop.start_time == "10:00"


def test_budget_line_items_sum():
    b = BudgetBreakdown(accommodation=100, food="$50", total_usd=150)
    assert b.line_items_sum() == 150
