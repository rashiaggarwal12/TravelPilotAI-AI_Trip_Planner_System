from typing import Optional

from langchain_core.messages import AIMessage
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from exception.exceptionhandling import AgentExecutionError, ConfigurationError, StructuredOutputError
from agent.verification_loop import VerificationLoop, VerifiedPlanState, reset_verification_state
from logger.logging import get_logger
from models.travel_response import TravelResponse
from prompt_library.formatter_prompts import FORMATTER_INSTRUCTIONS
from prompt_library.multi_agent_prompts import (
    BUDGET_AGENT_PROMPT,
    COORDINATOR_PROMPT_TEMPLATE,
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
    """Refactor of the single planner+reviewer pipeline into three
    specialist agents (budget, logistics, experience/personalization)
    coordinated toward one final plan, per trip_planner.md Phase 2.
    """

    def __init__(self, model_provider: str = "groq"):

        self.model_loader = ModelLoader(model_provider=model_provider)
        self.llm = self.model_loader.load_llm()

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

        self.budget_llm = self.llm.bind_tools(self.budget_tools)
        self.logistics_llm = self.llm.bind_tools(self.logistics_tools)
        self.experience_llm = self.llm.bind_tools(self.experience_tools)

        self.structured_llm = self.llm.with_structured_output(TravelResponse)
        self.verification_loop = VerificationLoop(self.structured_llm)

        self.graph = None

    # --------------------------------------------------
    # Specialist agents
    # --------------------------------------------------

    def _run_specialist(self, state: MultiAgentState, llm_with_tools, system_prompt, output_key: str):
        messages = state["messages"]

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
            # E.g. the model hallucinates a tool name outside its bound tool
            # list (Groq rejects this with a hard 400). Degrade gracefully
            # rather than crashing the whole multi-agent pipeline.
            logger.warning(
                "Specialist turn failed for %s after retries: %s", output_key, e
            )
            response = AIMessage(
                content=(
                    f"({output_key.replace('_output', '').title()} specialist "
                    "could not complete this turn due to a tool error; "
                    "proceeding with the information gathered so far.)"
                )
            )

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
    # Coordinator — synthesizes the three specialists into one plan
    # --------------------------------------------------

    def coordinator_agent(self, state: MultiAgentState):
        prompt = COORDINATOR_PROMPT_TEMPLATE.format(
            budget_output=state.get("budget_output") or "(no budget information gathered)",
            logistics_output=state.get("logistics_output") or "(no logistics information gathered)",
            experience_output=state.get("experience_output") or "(no experience information gathered)",
        )

        @retry_api_call(attempts=2, min_wait=1.0, max_wait=3.0, exceptions=(Exception,))
        def _invoke():
            return self.llm.invoke(prompt)

        try:
            response = _invoke()
        except Exception as e:
            logger.error("Coordinator synthesis failed after retries: %s", e)
            raise AgentExecutionError(
                "The travel agent could not synthesize the specialists' findings into a final plan."
            ) from e

        return {"messages": [AIMessage(content=response.content)]}

    # --------------------------------------------------
    # Formatter Agent — emits structured TravelResponse JSON
    # --------------------------------------------------

    def formatter_agent(self, state: MultiAgentState):
        final_answer = state["messages"][-1].content

        @retry_api_call(attempts=3, min_wait=1.0, max_wait=4.0, exceptions=(Exception,))
        def _generate_structured_output():
            return self.structured_llm.invoke(
                FORMATTER_INSTRUCTIONS.format(final_answer=final_answer)
            )

        try:
            structured = _generate_structured_output()
        except Exception as e:
            logger.error("Structured output generation failed after retries: %s", e)
            raise StructuredOutputError(
                "The agent could not convert its itinerary into the required structured format.",
            ) from e

        return {
            "messages": [AIMessage(content=structured.model_dump_json(indent=2))],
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
        builder.add_node("coordinator", self.coordinator_agent)
        builder.add_node("formatter", self.formatter_agent)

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
            {"tools": "experience_tools", "__end__": "coordinator"},
        )
        builder.add_edge("experience_tools", "experience")

        builder.add_edge("coordinator", "formatter")
        self.verification_loop.add_to_graph(builder, source="formatter")

        self.graph = builder.compile(checkpointer=checkpointer)

        return self.graph

    def __call__(self, checkpointer=None):
        return self.build_graph(checkpointer=checkpointer)
