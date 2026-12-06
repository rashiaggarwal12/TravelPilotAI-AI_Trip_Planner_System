from datetime import timedelta

import pytest

from models.trip_ops import Alert, FxQuote
from monitoring.replanner import check_proposal, currency_reprice, draft_proposal, weather_swap
from monitoring.triggers import detect_currency, detect_weather
from tests.ops_helpers import START, forecast, make_trip, rainy
from verification.patch import PlanPatch

TODAY = START - timedelta(days=2)


def to_alert(trip, detection) -> Alert:
    return Alert(id="a1", trip_id=trip.id, kind=detection.kind, severity=detection.severity,
                 title=detection.title, message=detection.message, fingerprint=detection.fingerprint,
                 affected_days=detection.affected_days, affected_stops=detection.affected_stops,
                 evidence=detection.evidence, plan_version=trip.plan_version, created_at="t", updated_at="t")


def test_weather_swap_moves_outdoor_day_onto_dry_indoor_day():
    trip = make_trip()
    fc = forecast(overrides={1: rainy(START)})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])

    draft = weather_swap(trip, alert, fc, TODAY)

    assert draft is not None and draft.strategy == "deterministic"
    day1, day3 = draft.plan.itinerary[0], draft.plan.itinerary[2]
    assert day1.day == 1 and day1.theme == "Museums and spa"
    assert day3.day == 3 and day3.theme == "Forts and beaches"
    # Original plan untouched.
    assert trip.plan.itinerary[0].theme == "Forts and beaches"

    check = check_proposal(trip, alert, draft.plan, TODAY, forecast=fc)
    assert check.resolves_alert
    assert check.new_error_checks == []
    assert check.passed


def test_no_swap_when_the_only_indoor_day_is_also_rainy():
    trip = make_trip()
    fc = forecast(overrides={1: rainy(START), 3: rainy(START + timedelta(days=2))})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])
    assert weather_swap(trip, alert, fc, TODAY) is None
    assert draft_proposal(trip, alert, TODAY, fc, allow_llm=False) is None


def test_llm_fallback_patches_only_the_scoped_days():
    trip = make_trip()
    fc = forecast(overrides={1: rainy(START), 3: rainy(START + timedelta(days=2))})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])

    indoor_day1 = trip.plan.itinerary[2].model_copy(deep=True)
    indoor_day1.day = 1
    seen = {}

    class FakeLLM:
        def invoke(self, prompt):
            seen["prompt"] = prompt
            return PlanPatch(days=[indoor_day1])

    draft = draft_proposal(trip, alert, TODAY, fc, llm_factory=FakeLLM, allow_llm=True)

    assert draft.strategy == "llm"
    assert draft.plan.itinerary[0].theme == "Museums and spa"
    assert draft.plan.itinerary[1] == trip.plan.itinerary[1]  # day 2 untouched
    assert "Fort Aguada" in seen["prompt"]
    assert check_proposal(trip, alert, draft.plan, TODAY, forecast=fc).resolves_alert


def test_currency_reprice_scales_every_usd_figure_and_clears_alert():
    trip = make_trip()
    quote = FxQuote(currency_code="INR", usd_to_local_rate=74)
    alert = to_alert(trip, detect_currency(trip, quote)[0])

    draft = currency_reprice(trip, alert)
    factor = 83 / 74

    assert draft.plan.budget.total_usd == pytest.approx(600 * factor, abs=0.05)
    assert draft.plan.trip_summary.total_budget_usd == draft.plan.budget.total_usd
    assert draft.plan.hotels[0].price_per_night_usd == pytest.approx(90 * factor, abs=0.01)
    assert draft.plan.itinerary[0].estimated_cost_usd == pytest.approx(200 * factor, abs=0.01)
    assert draft.plan.currency.usd_to_local_rate == 74

    check = check_proposal(trip, alert, draft.plan, TODAY, quote=quote)
    assert check.resolves_alert and check.passed


def test_currency_reprice_matches_alert_when_line_items_do_not_sum_to_total():
    trip = make_trip()
    trip.plan.budget.miscellaneous += 100  # items now sum to 700, total stays 600
    quote = FxQuote(currency_code="INR", usd_to_local_rate=74)
    alert = to_alert(trip, detect_currency(trip, quote)[0])

    draft = currency_reprice(trip, alert)
    assert draft.plan.budget.total_usd == pytest.approx(alert.evidence["repriced_total_usd"], abs=0.01)


def _mixed_days_plan():
    """Every day has outdoor stops (no whole-day swap possible); day 2
    also has indoor stops in compatible slots."""
    from models.travel_response import DayPlan, Stop
    from tests.conftest import make_travel_response

    def st(t, d, title, loc, cat, cost=10):
        return Stop(start_time=t, duration_minutes=d, title=title, location=loc, category=cat, cost_usd=cost)

    plan = make_travel_response()
    plan.trip_summary.duration_days = 2
    plan.itinerary = [
        DayPlan(day=1, theme="Coast", estimated_cost_usd=100, stops=[
            st("09:00", 120, "Fort walk", "Fort Aguada", "sightseeing", 5),
            st("12:00", 60, "Lunch", "Cafe", "meal", 15),
            st("14:00", 120, "Kayaking", "Palolem Beach", "activity", 30),
            st("19:00", 90, "Dinner", "Shack", "meal", 20),
        ]),
        DayPlan(day=2, theme="Panaji", estimated_cost_usd=100, stops=[
            st("09:30", 120, "Goa State Museum", "Goa State Museum", "sightseeing", 2),
            st("12:00", 60, "Lunch", "Ritz Classic", "meal", 15),
            st("14:00", 150, "Spice market and spa", "Indoor spa", "activity", 40),
            st("17:30", 90, "Sunset walk", "Miramar Beach", "sightseeing", 0),
            st("19:30", 90, "Dinner", "Fishermans Wharf", "meal", 25),
        ]),
    ]
    return plan


def test_stop_exchange_moves_each_outdoor_stop_to_a_dry_day():
    from monitoring.replanner import weather_stop_exchange

    trip = make_trip(plan=_mixed_days_plan())
    fc = forecast(days=2, overrides={1: rainy(START)})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])
    assert draft_proposal(trip, alert, TODAY, fc, allow_llm=False).summary.startswith("Move")

    draft = weather_stop_exchange(trip, alert, fc, TODAY)
    day1, day2 = draft.plan.itinerary
    assert {s.title for s in day1.stops} == {"Goa State Museum", "Lunch", "Spice market and spa", "Dinner"}
    assert {"Fort walk", "Kayaking", "Sunset walk"} <= {s.title for s in day2.stops}
    # Moved stops take the slot they replace; everything else keeps its time.
    assert next(s for s in day2.stops if s.title == "Fort walk").start_time == "09:30"
    assert next(s for s in day1.stops if s.title == "Goa State Museum").start_time == "09:00"
    # Day costs follow the stops; the trip total is unchanged.
    assert day1.estimated_cost_usd + day2.estimated_cost_usd == 200
    assert day1.estimated_cost_usd == 100 - (5 + 30) + (2 + 40)

    check = check_proposal(trip, alert, draft.plan, TODAY, forecast=fc)
    assert check.resolves_alert and check.new_error_checks == []


def test_stop_exchange_refuses_slots_that_would_overlap():
    from monitoring.replanner import weather_stop_exchange

    plan = _mixed_days_plan()
    plan.itinerary[0].stops[2].duration_minutes = 300  # 5h kayak can't fit the 2.5h spa slot before 17:30
    trip = make_trip(plan=plan)
    fc = forecast(days=2, overrides={1: rainy(START)})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])
    assert weather_stop_exchange(trip, alert, fc, TODAY) is None


def test_evening_outdoor_stops_only_move_to_evening_slots():
    from models.travel_response import Stop
    from monitoring.replanner import weather_stop_exchange

    plan = _mixed_days_plan()
    plan.itinerary[0].stops.append(Stop(start_time="21:00", duration_minutes=60, title="Night beach walk",
                                        location="Baga Beach", category="sightseeing"))
    trip = make_trip(plan=plan)
    fc = forecast(days=2, overrides={1: rainy(START)})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])
    # Day 2's only indoor slots start at 09:30 and 14:00, so there is no evening slot for it.
    assert weather_stop_exchange(trip, alert, fc, TODAY) is None


def test_stop_exchange_keeps_trip_wide_day_cost_sum_when_a_day_lists_zero():
    from monitoring.replanner import weather_stop_exchange

    plan = _mixed_days_plan()
    plan.itinerary[0].estimated_cost_usd = 0.0  # inconsistent plan: paid stops on a $0 day
    trip = make_trip(plan=plan)
    fc = forecast(days=2, overrides={1: rainy(START)})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])

    draft = weather_stop_exchange(trip, alert, fc, TODAY)
    assert sum(d.estimated_cost_usd for d in draft.plan.itinerary) == 100
    assert all(d.estimated_cost_usd >= 0 for d in draft.plan.itinerary)


def test_llm_replan_retries_with_feedback_and_keeps_the_better_attempt():
    trip = make_trip()
    fc = forecast(overrides={1: rainy(START), 3: rainy(START + timedelta(days=2))})
    alert = to_alert(trip, detect_weather(trip, fc, TODAY)[0])

    still_outdoor = trip.plan.itinerary[0].model_copy(deep=True)       # unchanged day 1: beach, fort...
    indoor = trip.plan.itinerary[2].model_copy(deep=True)
    indoor.day = 1
    prompts = []

    class FakeLLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            return PlanPatch(days=[still_outdoor if len(prompts) == 1 else indoor])

    draft = draft_proposal(trip, alert, TODAY, fc, llm_factory=FakeLLM, allow_llm=True)

    assert len(prompts) == 2
    assert "still has an outdoor stop" in prompts[1] and "Fort Aguada" in prompts[1]
    assert draft.plan.itinerary[0].theme == "Museums and spa"
    assert any("attempt 2" in c for c in draft.changes)
    assert check_proposal(trip, alert, draft.plan, TODAY, forecast=fc).passed
