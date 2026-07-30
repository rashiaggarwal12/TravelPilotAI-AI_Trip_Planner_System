"""Phase 1 acceptance: the agent's budget step uses the regressor's
prediction, not LLM arithmetic.
"""

from agent.agentic_workflow import GraphBuilder
from prompt_library.prompt import SYSTEM_PROMPT


def test_predict_trip_cost_tool_is_registered_on_the_agent():
    graph_builder = GraphBuilder(model_provider="groq")
    tool_names = [t.name for t in graph_builder.tools]

    assert "predict_trip_cost" in tool_names


def test_system_prompt_mandates_regressor_for_total_budget():
    content = SYSTEM_PROMPT.content

    assert "predict_trip_cost" in content
    assert "do not" in content.lower() or "never" in content.lower()
