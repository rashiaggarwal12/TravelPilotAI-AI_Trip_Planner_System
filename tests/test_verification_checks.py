"""Each verification check fires on exactly the defect it targets, and the
reference plan passes cleanly.
"""

import pytest
from conftest import make_travel_response

from models.travel_response import Stop
from verification.checks import VerificationContext
from verification.verifier import resolve_catalog_destination, verify

CTX = VerificationContext(predicted_total_usd=600)


def _checks(report, severity=None):
    return {v.check for v in report.violations if severity is None or v.severity == severity}


def test_reference_plan_passes_every_check():
    report = verify(make_travel_response(), CTX)
    assert report.passed
    assert report.violations == []
    assert len(report.checks_run) == 17


def test_itinerary_length_mismatch_is_an_error():
    plan = make_travel_response()
    plan.trip_summary.duration_days = 3
    assert "structure.itinerary_length" in _checks(verify(plan, CTX), "error")


def test_day_numbering_gap_is_an_error():
    plan = make_travel_response()
    plan.itinerary[1].day = 3
    assert "structure.day_numbering" in _checks(verify(plan, CTX), "error")


def test_missing_hotels_is_an_error():
    plan = make_travel_response()
    plan.hotels = []
    report = verify(plan, CTX)
    assert any(v.check == "structure.required_sections" and v.path == "hotels" for v in report.errors)


def test_summary_total_must_match_breakdown_total():
    plan = make_travel_response()
    plan.trip_summary.total_budget_usd = 750
    assert "budget.summary_matches_breakdown" in _checks(verify(plan, CTX), "error")


def test_line_items_must_sum_to_total():
    plan = make_travel_response()
    plan.budget.accommodation = 900
    assert "budget.line_items_sum" in _checks(verify(plan, CTX), "error")


def test_empty_line_items_is_an_error():
    plan = make_travel_response()
    for c in ("accommodation", "food", "transportation", "attractions", "shopping", "miscellaneous"):
        setattr(plan.budget, c, 0)
    assert "budget.line_items_sum" in _checks(verify(plan, CTX), "error")


def test_total_must_agree_with_cost_regressor():
    report = verify(make_travel_response(), VerificationContext(predicted_total_usd=1000))
    errors = [v for v in report.errors if v.check == "budget.regressor_agreement"]
    assert errors and errors[0].owner == "budget"


def test_regressor_check_skipped_without_prediction():
    report = verify(make_travel_response(), VerificationContext(predicted_total_usd=None))
    assert "budget.regressor_agreement" not in _checks(report)


def test_daily_costs_cannot_exceed_total():
    plan = make_travel_response()
    plan.itinerary[0].estimated_cost_usd = 500
    assert "budget.daily_costs_within_total" in _checks(verify(plan, CTX), "error")


def test_day_cost_below_its_stops_is_a_warning():
    plan = make_travel_response()
    plan.itinerary[1].estimated_cost_usd = 10
    report = verify(plan, CTX)
    assert "budget.day_covers_stops" in _checks(report, "warning")
    assert report.passed  # warnings never block


def test_unaffordable_hotels_are_an_error_owned_by_experience():
    plan = make_travel_response()
    plan.hotels[0].price_per_night_usd = 400
    errors = [v for v in verify(plan, CTX).errors if v.check == "budget.accommodation_covers_hotels"]
    assert errors and errors[0].owner == "experience"


def test_no_travel_buffer_needed_after_a_transit_stop():
    plan = make_travel_response()
    plan.itinerary[1].stops = [
        Stop(start_time="09:00", duration_minutes=30, title="Taxi to the basilica",
             location="Hotel to Basilica", category="transit"),
        Stop(start_time="09:30", duration_minutes=60, title="Basilica", location="Basilica of Bom Jesus",
             category="sightseeing"),
        Stop(start_time="12:30", duration_minutes=60, title="Lunch", location="Panjim Market", category="meal"),
    ]
    assert "schedule.travel_buffer" not in _checks(verify(plan, CTX))


def test_unparseable_time_is_an_error():
    plan = make_travel_response()
    plan.itinerary[0].stops[0].start_time = "morning"
    assert "schedule.time_format" in _checks(verify(plan, CTX), "error")


def test_out_of_order_stops_is_an_error():
    plan = make_travel_response()
    plan.itinerary[0].stops.reverse()
    assert "schedule.chronological" in _checks(verify(plan, CTX), "error")


def test_overlapping_stops_is_an_error():
    plan = make_travel_response()
    plan.itinerary[0].stops[0].duration_minutes = 200  # 09:00 + 200min runs into 11:30 lunch
    report = verify(plan, CTX)
    overlap = [v for v in report.errors if v.check == "schedule.no_overlap"]
    assert overlap and overlap[0].path == "itinerary[0].stops[1]"


def test_stop_before_5am_is_an_error():
    plan = make_travel_response()
    plan.itinerary[1].stops[0].start_time = "04:00"
    assert "schedule.day_bounds" in _checks(verify(plan, CTX), "error")


def test_overloaded_day_is_an_error():
    plan = make_travel_response()
    plan.itinerary[1].stops = [
        Stop(start_time="06:00", duration_minutes=480, title="Hike", location="Dudhsagar", category="activity"),
        Stop(start_time="14:10", duration_minutes=420, title="Tour", location="Panjim", category="sightseeing"),
        Stop(start_time="21:10", duration_minutes=60, title="Dinner", location="Panjim", category="meal"),
    ]
    assert "schedule.day_load" in _checks(verify(plan, CTX), "error")


def test_back_to_back_stops_at_different_places_warn_without_routing():
    plan = make_travel_response()
    plan.itinerary[0].stops[1].start_time = "11:00"  # fort ends 11:00, lunch elsewhere at 11:00
    report = verify(plan, CTX)
    assert "schedule.travel_buffer" in _checks(report, "warning")
    assert report.passed


def test_routing_hook_turns_infeasible_transfer_into_error():
    ctx = VerificationContext(predicted_total_usd=600, travel_minutes=lambda a, b: 45)
    report = verify(make_travel_response(), ctx)  # fort -> lunch has a 30 min gap
    errors = [v for v in report.errors if v.check == "schedule.travel_time"]
    assert errors and errors[0].owner == "logistics"


def test_day_without_meals_is_a_warning():
    plan = make_travel_response()
    plan.itinerary[1].stops = [s for s in plan.itinerary[1].stops if s.category != "meal"]
    assert "schedule.meal_coverage" in _checks(verify(plan, CTX), "warning")


def test_placeholder_weather_is_a_warning():
    plan = make_travel_response()
    plan.weather.condition = "Not available"
    assert "content.placeholders" in _checks(verify(plan, CTX), "warning")


def test_revisiting_a_sight_on_another_day_is_a_warning():
    plan = make_travel_response()
    plan.itinerary[1].stops[0].location = "Fort Aguada"
    assert "content.duplicate_locations" in _checks(verify(plan, CTX), "warning")


def test_crashing_check_is_skipped_not_fatal(monkeypatch):
    import verification.checks as checks

    def boom(plan, ctx):
        raise RuntimeError("bug in a check")

    monkeypatch.setattr(checks, "ALL_CHECKS", [boom, *checks.ALL_CHECKS])
    import verification.verifier as verifier
    monkeypatch.setattr(verifier, "ALL_CHECKS", checks.ALL_CHECKS)

    report = verify(make_travel_response(), CTX)
    assert report.passed
    assert "boom" not in report.checks_run


@pytest.mark.parametrize("given,expected", [
    ("Goa, India", "Goa, India"),
    ("goa", "Goa, India"),
    ("Goa, IN", "Goa, India"),
    ("Atlantis", None),
])
def test_resolve_catalog_destination(given, expected):
    known = ["Goa, India", "Paris, France", "Kyoto, Japan"]
    assert resolve_catalog_destination(given, known) == expected
