"""Phase 2 acceptance: the multi-agent refactor has three specialists with
correctly scoped tools, and survives a specialist hallucinating a tool call
outside its bound tool list (a real failure caught during live testing:
Groq hard-rejects calls to tools not in the request, which used to crash
the whole pipeline).
"""

import pytest

from agent.multi_agent_workflow import MultiAgentGraphBuilder


def test_specialist_tool_lists_are_correctly_scoped():
    builder = MultiAgentGraphBuilder(model_provider="groq")

    budget_names = {t.name for t in builder.budget_tools}
    logistics_names = {t.name for t in builder.logistics_tools}
    experience_names = {t.name for t in builder.experience_tools}

    assert "predict_trip_cost" in budget_names
    assert "convert_currency" in budget_names

    assert "get_current_weather" in logistics_names
    assert "search_transportation" in logistics_names

    assert "search_attractions" in experience_names
    assert "search_restaurants" in experience_names
    assert "search_activities" in experience_names

    # No overlap between specialists' tool sets.
    assert not (budget_names & logistics_names)
    assert not (budget_names & experience_names)
    assert not (logistics_names & experience_names)


def test_specialist_degrades_gracefully_on_repeated_tool_call_errors(monkeypatch):
    builder = MultiAgentGraphBuilder(model_provider="groq")

    def always_fails(*args, **kwargs):
        raise RuntimeError("tool call validation failed: unknown tool 'search_hotels'")

    # Patch on the class, not the instance — bind_tools() returns a pydantic
    # RunnableBinding that rejects arbitrary instance attribute assignment.
    monkeypatch.setattr(type(builder.experience_llm), "invoke", always_fails)

    state = {"messages": ["Plan a trip to Goa"]}

    # Must not raise — should degrade to a fallback message instead of
    # crashing the graph.
    result = builder.experience_agent(state)

    assert "messages" in result
    assert "experience_output" in result
    assert "error" in result["experience_output"].lower() or "could not" in result["experience_output"].lower()


def test_synthesizer_raises_clean_error_instead_of_crashing_on_llm_failure(monkeypatch):
    """Regression test: a raw groq.RateLimitError from the final synthesis
    call used to propagate as an unhandled 500 instead of our structured
    error format.
    """
    from exception.exceptionhandling import StructuredOutputError

    builder = MultiAgentGraphBuilder(model_provider="groq")

    def always_fails(*args, **kwargs):
        raise RuntimeError("Error code: 429 - rate_limit_exceeded")

    monkeypatch.setattr(type(builder.synthesizer_llm), "invoke", always_fails)

    state = {
        "messages": [],
        "budget_output": "Total: $500",
        "logistics_output": "Sunny, 25C",
        "experience_output": "Visit the beach",
    }

    with pytest.raises(StructuredOutputError):
        builder.synthesizer_agent(state)


def test_specialist_fails_fast_on_provider_config_errors(monkeypatch):
    """Regression: a retired model (HTTP 404) was swallowed by the
    graceful-degradation path in all three specialists, surfacing only as
    a vague coordinator failure.
    """
    from exception.exceptionhandling import ConfigurationError

    builder = MultiAgentGraphBuilder(model_provider="groq")

    class ModelNotFound(Exception):
        status_code = 404

    def always_404(*args, **kwargs):
        raise ModelNotFound("The model does not exist or you do not have access to it.")

    monkeypatch.setattr(type(builder.budget_llm), "invoke", always_404)

    with pytest.raises(ConfigurationError):
        builder.budget_agent({"messages": ["Plan a trip to Goa"]})


def test_specialist_stops_on_exhausted_rate_limit_instead_of_degrading(monkeypatch):
    """A daily-quota 429 used to degrade into a plan built without that
    specialist's research, which the eval then scored as a real result.
    """
    from exception.exceptionhandling import AgentExecutionError

    builder = MultiAgentGraphBuilder(model_provider="groq")

    class RateLimited(Exception):
        status_code = 429

    def always_429(*args, **kwargs):
        raise RateLimited("Rate limit reached ... tokens per day (TPD)")

    monkeypatch.setattr(type(builder.experience_llm), "invoke", always_429)

    with pytest.raises(AgentExecutionError):
        builder.experience_agent({"messages": ["Plan a trip to Goa"]})
