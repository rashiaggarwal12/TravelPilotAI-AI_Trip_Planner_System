"""The verify -> repair loop: deterministic fixes are tried before the LLM,
the LLM is only called for judgment-requiring errors, attempts are
bounded, and the best plan seen is returned even if a repair regresses.
"""

import pytest
from conftest import make_travel_response
from langgraph.graph import START, StateGraph

import agent.verification_loop as vl
from verification.patch import PlanPatch
from agent.verification_loop import (
    VerificationLoop,
    VerifiedPlanState,
    reset_verification_state,
    summarize_verification,
)


class FakeStructuredLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


@pytest.fixture(autouse=True)
def fixed_prediction(monkeypatch):
    monkeypatch.setattr(vl, "predict_total_for_plan", lambda plan: 600.0)


def _run(initial_plan, llm, max_attempts=2):
    loop = VerificationLoop(llm, max_repair_attempts=max_attempts)
    builder = StateGraph(VerifiedPlanState)
    builder.add_node("formatter", lambda s: {"structured_response": initial_plan, **reset_verification_state()})
    builder.add_edge(START, "formatter")
    loop.add_to_graph(builder, source="formatter")
    return builder.compile().invoke({"messages": ["plan a trip"]})


def test_valid_plan_passes_without_any_repair():
    llm = FakeStructuredLLM([])
    state = _run(make_travel_response(), llm)
    summary = summarize_verification(state)

    assert summary.passed
    assert summary.repair_attempts == 0
    assert [r.stage for r in summary.history] == ["initial"]
    assert llm.prompts == []


def test_budget_errors_fixed_deterministically_without_calling_llm():
    plan = make_travel_response()
    plan.budget.total_usd = 900            # disagrees with regressor
    plan.trip_summary.total_budget_usd = 900
    plan.itinerary[0].stops.reverse()      # out of order

    llm = FakeStructuredLLM([])
    state = _run(plan, llm)
    summary = summarize_verification(state)

    assert llm.prompts == []
    assert summary.passed
    assert summary.initial_error_count >= 3
    assert summary.final_error_count == 0
    assert [r.stage for r in summary.history] == ["initial", "deterministic_fix"]
    assert state["structured_response"].budget.total_usd == 600
    assert abs(state["structured_response"].budget.line_items_sum() - 600) < 0.01


def test_judgment_errors_go_to_llm_with_violations_and_regressor_fact():
    broken = make_travel_response()
    broken.itinerary[0].stops[0].duration_minutes = 200  # overlap: needs rescheduling

    llm = FakeStructuredLLM([PlanPatch(days=[make_travel_response().itinerary[0]])])
    state = _run(broken, llm)
    summary = summarize_verification(state)

    assert len(llm.prompts) == 1
    assert "[experience]" in llm.prompts[0]
    assert "Explore the fort" in llm.prompts[0]
    assert "$600.00" in llm.prompts[0]
    assert summary.passed
    assert [r.stage for r in summary.history] == ["initial", "llm_repair"]


def test_mixed_errors_record_deterministic_round_then_llm_round():
    broken = make_travel_response()
    broken.budget.total_usd = 900                          # code-fixable
    broken.trip_summary.total_budget_usd = 900
    broken.itinerary[0].stops[0].duration_minutes = 200    # needs LLM

    llm = FakeStructuredLLM([PlanPatch(days=[make_travel_response().itinerary[0]])])
    state = _run(broken, llm)
    stages = [r.stage for r in summarize_verification(state).history]

    assert stages == ["initial", "deterministic_fix", "llm_repair"]
    # The LLM only sees what code couldn't fix.
    assert "[budget]" not in llm.prompts[0]


def test_attempts_are_bounded_and_best_plan_is_returned():
    broken = make_travel_response()
    broken.itinerary[0].stops[0].duration_minutes = 200   # 1 error

    worse = PlanPatch(hotels=[], restaurants=[])          # leaves the overlap: 3 errors

    llm = FakeStructuredLLM([worse, worse, worse])
    state = _run(broken, llm, max_attempts=2)
    summary = summarize_verification(state)

    assert len(llm.prompts) == 2
    assert summary.repair_attempts == 2
    assert not summary.passed
    assert summary.final_error_count == 1          # best (original) plan, not the regression
    assert state["structured_response"].hotels      # original hotels kept


def test_llm_repair_failure_stops_loop_gracefully():
    broken = make_travel_response()
    broken.itinerary[0].stops[0].duration_minutes = 200

    llm = FakeStructuredLLM([RuntimeError("429 rate limit")] * 5)
    state = _run(broken, llm, max_attempts=3)
    summary = summarize_verification(state)

    assert not summary.passed
    assert summary.final_error_count == 1
    assert state["structured_response"] is not None


def test_repair_prompt_contains_only_the_failing_day():
    broken = make_travel_response()
    broken.itinerary[0].stops[0].duration_minutes = 200   # day 1 only

    llm = FakeStructuredLLM([PlanPatch(days=[make_travel_response().itinerary[0]])])
    _run(broken, llm)

    assert "Explore the fort" in llm.prompts[0]           # day 1 stop
    assert "Churches of Old Goa" not in llm.prompts[0]    # day 2 stop left out
    assert "Fisherman's Wharf\",\"cuisine" not in llm.prompts[0]  # restaurants left out


def test_repair_error_is_reported_in_summary():
    broken = make_travel_response()
    broken.itinerary[0].stops[0].duration_minutes = 200

    llm = FakeStructuredLLM([RuntimeError("Error code: 429 - tokens per day (TPD)")] * 2)
    summary = summarize_verification(_run(broken, llm))

    assert "429" in summary.repair_error


def test_successful_run_has_no_repair_error():
    summary = summarize_verification(_run(make_travel_response(), FakeStructuredLLM([])))
    assert summary.repair_error is None
