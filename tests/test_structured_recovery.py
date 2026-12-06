"""Recovering valid plans from Groq tool-use rejections, and only valid ones."""

import json

import pytest
from conftest import make_travel_response

from models.travel_response import TravelResponse
from utils.structured_recovery import invoke_structured, recover_structured_output


class ToolUseFailed(Exception):
    def __init__(self, generation, code="tool_use_failed"):
        super().__init__("400 tool_use_failed")
        self.body = {"error": {"code": code, "failed_generation": generation}}


def test_recovers_plan_written_as_text_instead_of_tool_call():
    plan_json = make_travel_response().model_dump_json()
    recovered = recover_structured_output(ToolUseFailed(plan_json), TravelResponse)
    assert recovered == make_travel_response()


def test_recovers_from_tool_call_envelope_with_string_arguments():
    envelope = json.dumps({"name": "TravelResponse", "arguments": make_travel_response().model_dump_json()})
    assert recover_structured_output(ToolUseFailed(envelope), TravelResponse) is not None


def test_truncated_generation_is_not_recovered():
    truncated = make_travel_response().model_dump_json()[:-40]
    assert recover_structured_output(ToolUseFailed(truncated), TravelResponse) is None


def test_schema_invalid_generation_is_not_recovered():
    assert recover_structured_output(ToolUseFailed('{"trip_summary": {}}'), TravelResponse) is None


def test_other_errors_are_not_recovered():
    assert recover_structured_output(ToolUseFailed("{}", code="rate_limit_exceeded"), TravelResponse) is None
    assert recover_structured_output(RuntimeError("boom"), TravelResponse) is None


def test_invoke_structured_reraises_when_unrecoverable():
    class Failing:
        def invoke(self, prompt):
            raise ToolUseFailed("not json")

    with pytest.raises(ToolUseFailed):
        invoke_structured(Failing(), "p", TravelResponse)


FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


def test_recovers_real_repair_patch_with_missing_day_brace_and_stray_suffix():
    """Recorded Groq repair-model output (Cusco eval): day 2 starts without
    "{" and the envelope ends with a stray quote."""
    from verification.patch import PlanPatch

    generation = (FIXTURES / "repair_missing_day_brace.json").read_text(encoding="utf-8")
    patch = recover_structured_output(ToolUseFailed(generation), PlanPatch)
    assert [d.day for d in patch.days] == [1, 2, 3, 4]
    assert [len(d.stops) for d in patch.days] == [9, 9, 9, 6]
    assert patch.budget.total_usd == 205.09


def test_truncated_patch_is_not_recovered_even_after_brace_repair():
    from verification.patch import PlanPatch

    generation = (FIXTURES / "repair_missing_day_brace.json").read_text(encoding="utf-8")
    cut = generation[: len(generation) // 2]  # mid-day: closing it would silently drop stops
    assert recover_structured_output(ToolUseFailed(cut), PlanPatch) is None
