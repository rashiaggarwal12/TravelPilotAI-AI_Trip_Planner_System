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
