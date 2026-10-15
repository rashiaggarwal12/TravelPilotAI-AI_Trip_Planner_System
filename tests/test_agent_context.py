"""Context isolation keeps each prompt inside Groq's free-tier ceiling:
a specialist sees the user's requests and its own tool loop, never the
other specialists' tool calls or raw search dumps.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.context import (
    MAX_TOOL_RESULT_CHARS,
    PLAN_MESSAGE_NAME,
    compact_tool_results,
    latest_user_request,
    specialist_view,
)


def _call(agent, call_id, tool="search"):
    return AIMessage(content="", name=agent, tool_calls=[{"id": call_id, "name": tool, "args": {}}])


def _history():
    return [
        HumanMessage(content="Plan 3 days in Goa"),
        _call("budget", "b1", "predict_trip_cost"),
        ToolMessage(content="$600", tool_call_id="b1"),
        AIMessage(content="Budget notes", name="budget"),
        _call("experience", "e1", "search_attractions"),
        ToolMessage(content="x" * 10_000, tool_call_id="e1"),
    ]


def test_specialist_sees_only_its_own_tool_loop():
    view = specialist_view(_history(), "experience")

    assert [type(m).__name__ for m in view] == ["HumanMessage", "AIMessage", "ToolMessage"]
    assert all(getattr(m, "name", None) != "budget" for m in view)
    assert all(getattr(m, "tool_call_id", None) != "b1" for m in view)


def test_other_specialist_view_excludes_experience_dump():
    view = specialist_view(_history(), "budget")
    contents = [m.content for m in view]

    assert "$600" in contents
    assert "Budget notes" in contents
    assert not any(len(c) > 5000 for c in contents)


def test_long_tool_results_are_truncated_without_mutating_history():
    history = _history()
    view = specialist_view(history, "experience")

    assert len(view[-1].content) < MAX_TOOL_RESULT_CHARS + 100
    assert "truncated" in view[-1].content
    assert len(history[-1].content) == 10_000  # shared state untouched


def test_follow_up_sees_all_requests_and_only_latest_plan():
    history = [
        HumanMessage(content="Plan 3 days in Goa"),
        AIMessage(content="OLD PLAN", name=PLAN_MESSAGE_NAME),
        HumanMessage(content="Make it cheaper"),
        AIMessage(content="NEWER PLAN" + "y" * 5000, name=PLAN_MESSAGE_NAME),
        HumanMessage(content="Now add a spa day"),
    ]

    view = specialist_view(history, "experience")
    text = " ".join(m.content for m in view)

    assert "Plan 3 days in Goa" in text and "Make it cheaper" in text and "Now add a spa day" in text
    assert "OLD PLAN" not in text
    assert "NEWER PLAN" in text
    assert len(text) < 4000


def test_compact_tool_results_leaves_short_messages_alone():
    msgs = [ToolMessage(content="short", tool_call_id="t")]
    assert compact_tool_results(msgs)[0] is msgs[0]


def test_latest_user_request():
    assert latest_user_request(_history()) == "Plan 3 days in Goa"
    assert latest_user_request([]) == ""
