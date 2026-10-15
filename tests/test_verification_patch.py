"""Section-level repair: scope only what failed, merge patches back
without touching anything else.
"""

from conftest import make_travel_response

from models.travel_response import Hotel
from verification.checks import VerificationContext
from verification.patch import PlanPatch, apply_patch, plan_excerpt, repair_scope
from verification.verifier import verify

CTX = VerificationContext(predicted_total_usd=600)


def test_scope_for_single_day_error_is_that_day():
    plan = make_travel_response()
    plan.itinerary[1].stops[0].start_time = "04:00"
    scope = repair_scope(plan, verify(plan, CTX))
    assert scope.sections == {"days"}
    assert scope.day_numbers == {2}


def test_scope_for_missing_day_is_whole_itinerary():
    plan = make_travel_response()
    plan.trip_summary.duration_days = 3
    scope = repair_scope(plan, verify(plan, CTX))
    assert scope.day_numbers == {1, 2}


def test_hotel_error_scopes_hotels_and_budget():
    plan = make_travel_response()
    plan.hotels[0].price_per_night_usd = 400
    scope = repair_scope(plan, verify(plan, CTX))
    assert {"hotels", "budget"} <= scope.sections
    assert not scope.day_numbers


def test_excerpt_is_far_smaller_than_full_plan():
    plan = make_travel_response()
    plan.itinerary[1].stops[0].start_time = "04:00"
    excerpt = plan_excerpt(plan, repair_scope(plan, verify(plan, CTX)))

    assert len(excerpt) < len(plan.model_dump_json()) * 0.6
    assert "Churches of Old Goa" in excerpt          # day 2 included
    assert "Explore the fort" not in excerpt          # day 1 excluded
    assert '"other_days_cost_usd":{"1":200.0}' in excerpt


def test_apply_patch_replaces_only_given_sections():
    plan = make_travel_response()
    new_day = plan.itinerary[1].model_copy(deep=True)
    new_day.theme = "Rescheduled"

    patched = apply_patch(plan, PlanPatch(days=[new_day], hotels=[Hotel(name="Hostel", price_per_night_usd=10, reason="cheap")]))

    assert patched.itinerary[1].theme == "Rescheduled"
    assert patched.itinerary[0] == plan.itinerary[0]
    assert patched.hotels[0].name == "Hostel"
    assert patched.restaurants == plan.restaurants
    assert plan.hotels[0].name == "Sea View Resort"   # original untouched


def test_apply_patch_can_add_a_missing_day_in_order():
    plan = make_travel_response()
    plan.itinerary = [plan.itinerary[1]]               # only day 2 present
    day1 = make_travel_response().itinerary[0]

    patched = apply_patch(plan, PlanPatch(days=[day1]))
    assert [d.day for d in patched.itinerary] == [1, 2]
