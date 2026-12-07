from exception.exceptionhandling import CurrencyServiceError
from monitoring.signals import RecordedFxProvider
from tests.conftest import make_travel_response
from utils.currency_backfill import backfill_currency, currency_for_destination


def plan_without_currency(destination="Paris, France"):
    plan = make_travel_response()
    plan.trip_summary.destination = destination
    plan.currency = None
    return plan


def test_country_lookup_handles_aliases_and_city_states():
    assert currency_for_destination("Goa, India") == ("INR", "Indian Rupee")
    assert currency_for_destination("New York City, USA")[0] == "USD"
    assert currency_for_destination("Istanbul, Türkiye")[0] == "TRY"
    assert currency_for_destination("Singapore")[0] == "SGD"
    assert currency_for_destination("Atlantis, Nowhere") is None


def test_backfills_missing_currency_with_live_rate():
    plan = backfill_currency(plan_without_currency(), RecordedFxProvider({"EUR": 0.92}))
    assert plan.currency.currency_code == "EUR"
    assert plan.currency.usd_to_local_rate == 0.92
    assert "0.92 EUR" in plan.currency.conversion_example


def test_fills_only_the_missing_rate_when_code_is_known():
    plan = make_travel_response()
    plan.currency.usd_to_local_rate = None
    filled = backfill_currency(plan, RecordedFxProvider({"INR": 90}))
    assert filled.currency.currency_name == "Indian Rupee" and filled.currency.usd_to_local_rate == 90


def test_llm_rate_is_replaced_by_the_live_rate():
    plan = make_travel_response()
    plan.currency.usd_to_local_rate = 82.5   # the LLM's stale guess
    fixed = backfill_currency(plan, RecordedFxProvider({"INR": 88.4}))
    assert fixed.currency.usd_to_local_rate == 88.4
    assert fixed.currency.currency_name == "Indian Rupee"
    assert "88.40 INR" in fixed.currency.conversion_example
    assert plan.currency.usd_to_local_rate == 82.5  # input untouched


def test_matching_rate_returns_the_plan_as_is():
    plan = make_travel_response()
    rate = plan.currency.usd_to_local_rate
    assert backfill_currency(plan, RecordedFxProvider({"INR": rate})) is plan


def test_rate_service_failure_keeps_the_llm_rate():
    class Down:
        def quote(self, code):
            raise CurrencyServiceError("down")

    plan = make_travel_response()
    assert backfill_currency(plan, Down()) is plan


def test_usd_destination_needs_no_rate_lookup():
    plan = backfill_currency(plan_without_currency("Chicago, USA"), None)
    assert plan.currency.currency_code == "USD" and plan.currency.usd_to_local_rate == 1.0


def test_rate_service_failure_leaves_plan_unchanged():
    class Down:
        def quote(self, code):
            raise CurrencyServiceError("down")

    plan = plan_without_currency()
    assert backfill_currency(plan, Down()).currency is None
    assert backfill_currency(plan_without_currency("Atlantis, Nowhere"), Down()).currency is None
