from typing import Optional

from langchain_core.messages import AIMessage
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.context import PLAN_MESSAGE_NAME, latest_user_request, specialist_view
from agent.synthesis_budget import (
    DEFAULT_PROMPT_TOKEN_BUDGET,
    count_tokens,
    fit_notes,
    llm_compressor,
    schema_tokens,
)
from agent.verification_loop import VerificationLoop, VerifiedPlanState, reset_verification_state
from exception.exceptionhandling import AgentExecutionError, ConfigurationError, StructuredOutputError
from logger.logging import get_logger
from models.travel_response import TravelResponse
from prompt_library.formatter_prompts import SYNTHESIZER_PROMPT
from prompt_library.multi_agent_prompts import (
    BUDGET_AGENT_PROMPT,
    EXPERIENCE_AGENT_PROMPT,
    LOGISTICS_AGENT_PROMPT,
)
from tools.cost_prediction_tool import CostPredictionTool
from tools.currency_conversion_tool import CurrencyConverterTool
from tools.expense_calculator_tool import CalculatorTool
from tools.place_search_tool import PlaceSearchTool
from tools.weather_info_tool import WeatherInfoTool
from utils.api_retry import retry_api_call
from utils.model_loader import ModelLoader
from utils.structured_recovery import invoke_structured
from verification.patch import PlanPatch

logger = get_logger(__name__)


class MultiAgentState(VerifiedPlanState):
    budget_output: Optional[str]
    logistics_output: Optional[str]
    experience_output: Optional[str]


# 401 unauthorized, 403 forbidden, 404 model not found: retrying or
# degrading can't help, so these abort the run immediately.
FATAL_PROVIDER_STATUS_CODES = {401, 403, 404}


def _select_tools_by_name(tool_list, names):
    return [t for t in tool_list if t.name in names]


class MultiAgentGraphBuilder:
    """Three specialist agents (budget, logistics, experience) each run
    their own tool loop, then a synthesizer merges their notes straight
    into the structured TravelResponse, which goes through the verify ->
    repair loop.

    Each specialist and the synthesizer can use a different model (config
    llm.groq.roles), and each specialist sees only the user's requests
    plus its own tool loop (agent/context.py). Both keep every prompt
    inside Groq's free-tier limits.
    """

    def __init__(self, model_provider: str = "groq"):

        self.model_loader = ModelLoader(model_provider=model_provider)

        weather_tools = WeatherInfoTool().weather_tool_list
        place_tools = PlaceSearchTool().place_search_tool_list
        calculator_tools = CalculatorTool().calculator_tool_list
        currency_tools = CurrencyConverterTool().currency_converter_tool_list
        cost_prediction_tools = CostPredictionTool().cost_prediction_tool_list

        self.budget_tools = [
            *calculator_tools,
            *currency_tools,
            *cost_prediction_tools,
        ]
        self.logistics_tools = [
            *weather_tools,
            *_select_tools_by_name(place_tools, {"search_transportation"}),
        ]
        self.experience_tools = _select_tools_by_name(
            place_tools, {"search_attractions", "search_restaurants", "search_activities"}
        )

        load = self.model_loader.load_llm
        self.budget_llm = load("budget_specialist").bind_tools(self.budget_tools)
        self.logistics_llm = load("logistics_specialist").bind_tools(self.logistics_tools)
        self.experience_llm = load("experience_specialist").bind_tools(self.experience_tools)

        self.synthesizer_llm = load("synthesizer").with_structured_output(TravelResponse)
        # Plain (tool-less) specialist models, used only to shorten their
        # own notes when the synthesis request would be too large.
        self.note_compressors = {
            "budget": llm_compressor(load("budget_specialist")),
            "logistics": llm_compressor(load("logistics_specialist")),
            "experience": llm_compressor(load("experience_specialist")),
        }
        synth_cfg = ((self.model_loader.config.get("llm", {}).get(model_provider, {}) or {})
                     .get("roles", {}) or {}).get("synthesizer", {}) or {}
        self.synthesis_token_budget = synth_cfg.get("prompt_token_budget", DEFAULT_PROMPT_TOKEN_BUDGET)
        self.verification_loop = VerificationLoop(load("repair").with_structured_output(PlanPatch))

        self.graph = None

    # --------------------------------------------------
    # Specialist agents
    # --------------------------------------------------

    def _run_specialist(self, state: MultiAgentState, llm_with_tools, system_prompt, output_key: str):
        agent_name = output_key.removesuffix("_output")
        messages = specialist_view(state["messages"], agent_name)

        @retry_api_call(attempts=2, min_wait=0.5, max_wait=2.0, exceptions=(Exception,))
        def _invoke():
            return llm_with_tools.invoke([system_prompt] + messages)

        try:
            response = _invoke()
        except Exception as e:
            # Auth / unknown-model errors will fail every later call too;
            # degrading here would just hide a misconfiguration (this hid a
            # retired Groq model until the coordinator crashed).
            if getattr(e, "status_code", None) in FATAL_PROVIDER_STATUS_CODES:
                raise ConfigurationError(
                    f"LLM provider rejected the request: {e}",
                    details={"specialist": output_key},
                ) from e
            # A 429 that outlived the SDK's own retry-after waits means the
            # quota (often the daily one) is spent. Continuing would yield a
            # plan built without this specialist's research.
            if getattr(e, "status_code", None) == 429:
                raise AgentExecutionError(
                    f"LLM rate limit exhausted during the {agent_name} specialist: {e}",
                    details={"specialist": output_key},
                ) from e
            # E.g. the model hallucinates a tool name outside its bound tool
            # list (Groq rejects this with a hard 400). Degrade gracefully
            # rather than crashing the whole multi-agent pipeline.
            logger.warning(
                "Specialist turn failed for %s after retries: %s", output_key, e
            )
            response = AIMessage(
                content=(
                    f"({agent_name.title()} specialist "
                    "could not complete this turn due to a tool error; "
                    "proceeding with the information gathered so far.)"
                )
            )

        # Tag the turn so specialist_view can give this agent back exactly
        # its own history on the next loop iteration.
        response.name = agent_name

        update = {"messages": [response]}

        if not getattr(response, "tool_calls", None):
            update[output_key] = response.content

        return update

    def budget_agent(self, state: MultiAgentState):
        return self._run_specialist(state, self.budget_llm, BUDGET_AGENT_PROMPT, "budget_output")

    def logistics_agent(self, state: MultiAgentState):
        return self._run_specialist(state, self.logistics_llm, LOGISTICS_AGENT_PROMPT, "logistics_output")

    def experience_agent(self, state: MultiAgentState):
        return self._run_specialist(state, self.experience_llm, EXPERIENCE_AGENT_PROMPT, "experience_output")

    # --------------------------------------------------
    # Synthesizer — specialist notes -> structured TravelResponse
    # --------------------------------------------------

    def synthesizer_agent(self, state: MultiAgentState):
        # One structured call instead of a free-text coordinator followed by
        # a formatter: the coordinator's merged prose alone was ~9.6k
        # tokens, over the free tier's per-request ceiling.
        request = latest_user_request(state["messages"])
        notes = {
            "budget": state.get("budget_output") or "(no budget information gathered)",
            "logistics": state.get("logistics_output") or "(no logistics information gathered)",
            "experience": state.get("experience_output") or "(no experience information gathered)",
        }
        fixed = count_tokens(SYNTHESIZER_PROMPT.format(
            request=request, budget_output="", logistics_output="", experience_output="",
        )) + schema_tokens(TravelResponse)
        notes, _ = fit_notes(notes, fixed, self.synthesis_token_budget, self.note_compressors)

        prompt = SYNTHESIZER_PROMPT.format(
            request=request,
            budget_output=notes["budget"],
            logistics_output=notes["logistics"],
            experience_output=notes["experience"],
        )

        # Two attempts, not three: each retry re-generates the whole ~5k
        # token plan against the free tier's per-minute budget.
        @retry_api_call(attempts=2, min_wait=1.0, max_wait=4.0, exceptions=(Exception,))
        def _generate_structured_output():
            return invoke_structured(self.synthesizer_llm, prompt, TravelResponse)

        try:
            structured = _generate_structured_output()
        except Exception as e:
            logger.error("Structured synthesis failed after retries: %s", e)
            raise StructuredOutputError(
                "The travel agent could not synthesize the specialists' findings into a structured plan.",
            ) from e

        return {
            "messages": [AIMessage(content=structured.model_dump_json(), name=PLAN_MESSAGE_NAME)],
            "structured_response": structured,
            **reset_verification_state(),
        }

    # --------------------------------------------------
    # Build Graph
    # --------------------------------------------------

    def build_graph(self, checkpointer=None):
        builder = StateGraph(MultiAgentState)

        builder.add_node("budget", self.budget_agent)
        builder.add_node("budget_tools", ToolNode(self.budget_tools))
        builder.add_node("logistics", self.logistics_agent)
        builder.add_node("logistics_tools", ToolNode(self.logistics_tools))
        builder.add_node("experience", self.experience_agent)
        builder.add_node("experience_tools", ToolNode(self.experience_tools))
        builder.add_node("synthesizer", self.synthesizer_agent)

        builder.add_edge(START, "budget")

        builder.add_conditional_edges(
            "budget",
            tools_condition,
            {"tools": "budget_tools", "__end__": "logistics"},
        )
        builder.add_edge("budget_tools", "budget")

        builder.add_conditional_edges(
            "logistics",
            tools_condition,
            {"tools": "logistics_tools", "__end__": "experience"},
        )
        builder.add_edge("logistics_tools", "logistics")

        builder.add_conditional_edges(
            "experience",
            tools_condition,
            {"tools": "experience_tools", "__end__": "synthesizer"},
        )
        builder.add_edge("experience_tools", "experience")

        self.verification_loop.add_to_graph(builder, source="synthesizer")

        self.graph = builder.compile(checkpointer=checkpointer)

        return self.graph

    def __call__(self, checkpointer=None):
        return self.build_graph(checkpointer=checkpointer)
