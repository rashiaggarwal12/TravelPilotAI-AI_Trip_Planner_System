"""Back-to-back stops at different places get travel time added in code:
shorten the earlier stop a little, or push the rest of the day later."""

import pytest
from conftest import make_travel_response
from langgraph.graph import START, StateGraph

import agent.verification_loop as vl
from agent.verification_loop import VerificationLoop, VerifiedPlanState, reset_verification_state, summarize_verification
from verification.checks import VerificationContext
from verification.fixes import add_travel_buffers
from verification.verifier import verify

CTX = VerificationContext(predicted_total_usd=600)


def _warnings(plan):
    return [v.check for v in verify(plan, CTX).warnings]


def test_long_stop_is_shortened_to_make_room():
    plan = make_travel_response()
    plan.itinerary[0].stops[1].start_time = "11:00"  # fort (120 min) ends 11:00
    fixed, notes = add_travel_buffers(plan)
    assert fixed.itinerary[0].stops[0].duration_minutes == 110
    assert fixed.itinerary[0].stops[1].start_time == "11:00"
    assert "schedule.travel_buffer" not in _warnings(fixed)
    assert verify(fixed, CTX).passed and len(notes) == 1
    assert plan.itinerary[0].stops[0].duration_minutes == 120  # original untouched


def test_short_stop_pushes_the_rest_of_the_day_later():
    plan = make_travel_response()
    stops = plan.itinerary[0].stops
    stops[0].duration_minutes = 30           # 09:00-09:30, too short to trim
    stops[1].start_time = "09:30"
    fixed, _ = add_travel_buffers(plan)
    new = fixed.itinerary[0].stops
    assert new[0].duration_minutes == 30
    assert [s.start_time for s in new] == ["09:00", "09:40", "13:10", "17:40", "19:40"]
    assert "schedule.travel_buffer" not in _warnings(fixed)


def test_partial_gap_only_adds_what_is_missing():
    plan = make_travel_response()
    plan.itinerary[0].stops[1].start_time = "11:04"
    fixed, _ = add_travel_buffers(plan)
    assert fixed.itinerary[0].stops[0].duration_minutes == 114


def test_nothing_moves_past_the_end_of_the_day():
    plan = make_travel_response()
    stops = plan.itinerary[0].stops
    stops[3].start_time, stops[3].duration_minutes = "23:20", 30   # ends 23:50
    stops[4].start_time, stops[4].duration_minutes = "23:50", 5
    stops[3].category = stops[4].category = "activity"
    fixed, notes = add_travel_buffers(plan)
    assert [s.start_time for s in fixed.itinerary[0].stops][3:] == ["23:20", "23:50"]
    assert notes == []


def test_overlaps_and_unsorted_days_are_left_for_repair():
    plan = make_travel_response()
    plan.itinerary[0].stops[1].start_time = "10:30"  # overlaps the fort
    fixed, notes = add_travel_buffers(plan)
    assert notes == [] and fixed.itinerary[0].stops[1].start_time == "10:30"


def test_verification_loop_closes_gaps_on_a_plan_that_already_passes(monkeypatch):
    monkeypatch.setattr(vl, "predict_total_for_plan", lambda plan: 600.0)
    plan = make_travel_response()
    plan.itinerary[0].stops[1].start_time = "11:00"

    loop = VerificationLoop(None, max_repair_attempts=2)
    builder = StateGraph(VerifiedPlanState)
    builder.add_node("formatter", lambda s: {"structured_response": plan, **reset_verification_state()})
    builder.add_edge(START, "formatter")
    loop.add_to_graph(builder, source="formatter")
    state = builder.compile().invoke({"messages": ["plan a trip"]})

    summary = summarize_verification(state)
    assert summary.passed and summary.repair_attempts == 0
    assert not any(v.check == "schedule.travel_buffer" for v in summary.violations)
    assert state["structured_response"].itinerary[0].stops[0].duration_minutes == 110


def test_routing_service_disables_the_code_fix(monkeypatch):
    monkeypatch.setattr(vl, "predict_total_for_plan", lambda plan: 600.0)
    plan = make_travel_response()
    plan.itinerary[0].stops[1].start_time = "11:00"
    loop = VerificationLoop(None, travel_minutes=lambda a, b: None)
    update = loop.verify_node({"structured_response": plan})
    assert "structured_response" not in update
