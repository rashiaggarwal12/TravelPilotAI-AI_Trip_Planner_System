"""Pure-logic tests for the architecture eval's planning-error rubric (no
LLM calls). Operates on plain dicts (as stored in response_json) rather
than TravelResponse objects, since the rubric is recomputed from the
persisted JSON at summarize()-time — see eval/architecture_eval.py.
"""

from eval.architecture_eval import compute_is_planning_error, structural_facts


def test_hard_failure_is_a_planning_error():
    assert compute_is_planning_error(hard_failure=True, response_json=None) is True


def test_missing_response_json_is_a_planning_error():
    assert compute_is_planning_error(hard_failure=False, response_json=None) is True


def test_complete_response_is_not_a_planning_error(sample_travel_response):
    data = sample_travel_response.model_dump()

    assert compute_is_planning_error(hard_failure=False, response_json=data) is False


def test_response_with_high_placeholder_rate_is_a_planning_error(sample_travel_response):
    sample_travel_response.weather.condition = "Not available"
    sample_travel_response.transportation.metro_bus_train = "N/A"
    sample_travel_response.transportation.rental_vehicle = "not available"
    sample_travel_response.trip_summary.best_time_to_visit = "unknown"

    data = sample_travel_response.model_dump()
    facts = structural_facts(data)

    assert facts["placeholder_rate"] > 0.4
    assert compute_is_planning_error(hard_failure=False, response_json=data) is True


def test_response_with_few_placeholders_relative_to_many_items_is_not_an_error(sample_travel_response):
    """A plan listing many attractions/activities will have a higher raw
    placeholder count than a sparse one even when equally complete — this
    is exactly the miscalibration an earlier count-based version of this
    rubric had. Rate, not count, must drive the verdict.
    """
    sample_travel_response.attractions = sample_travel_response.attractions * 10
    sample_travel_response.activities = sample_travel_response.activities * 10
    # One single placeholder among 20+ items should not tip the balance.
    sample_travel_response.transportation.rental_vehicle = "Not available"

    data = sample_travel_response.model_dump()
    facts = structural_facts(data)

    assert facts["placeholder_count"] >= 1
    assert facts["placeholder_rate"] < 0.4
    assert compute_is_planning_error(hard_failure=False, response_json=data) is False


def test_response_with_multiple_empty_required_lists_is_a_planning_error(sample_travel_response):
    sample_travel_response.hotels = []
    sample_travel_response.restaurants = []
    sample_travel_response.activities = []

    data = sample_travel_response.model_dump()
    facts = structural_facts(data)

    assert facts["empty_list_count"] >= 2
    assert compute_is_planning_error(hard_failure=False, response_json=data) is True


def test_single_empty_list_alone_is_not_a_planning_error(sample_travel_response):
    sample_travel_response.hotels = []

    data = sample_travel_response.model_dump()

    assert compute_is_planning_error(hard_failure=False, response_json=data) is False


def test_accepts_json_string_as_well_as_dict(sample_travel_response):
    data = sample_travel_response.model_dump_json()

    assert compute_is_planning_error(hard_failure=False, response_json=data) is False
