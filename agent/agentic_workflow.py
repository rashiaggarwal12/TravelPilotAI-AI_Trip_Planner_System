from typing import Optional

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from exception.exceptionhandling import StructuredOutputError
from logger.logging import get_logger
from models.travel_response import TravelResponse
from prompt_library.prompt import SYSTEM_PROMPT
from tools.cost_prediction_tool import CostPredictionTool
from tools.currency_conversion_tool import CurrencyConverterTool
from tools.expense_calculator_tool import CalculatorTool
from tools.place_search_tool import PlaceSearchTool
from tools.weather_info_tool import WeatherInfoTool
from utils.api_retry import retry_api_call
from utils.model_loader import ModelLoader

logger = get_logger(__name__)


class TravelPlannerState(MessagesState):
    structured_response: Optional[TravelResponse]


FORMATTER_INSTRUCTIONS = """You are a Senior Travel Consultant finalizing a travel itinerary.

Convert the travel plan below into the required structured format. Preserve
every factual detail already gathered (weather, prices, hotels, restaurants,
attractions, activities, transportation, budget, currency). Do not invent
information that was not grounded in the conversation; if a field is
genuinely missing, use a short honest placeholder such as "Not available"
rather than fabricating a number.

Travel Plan:
{final_answer}
"""


class GraphBuilder:

    def __init__(self, model_provider: str = "groq"):

        self.model_loader = ModelLoader(
            model_provider=model_provider
        )

        self.llm = self.model_loader.load_llm()

        self.weather_tools = WeatherInfoTool()
        self.place_tools = PlaceSearchTool()
        self.calculator_tools = CalculatorTool()
        self.currency_tools = CurrencyConverterTool()
        self.cost_prediction_tools = CostPredictionTool()

        self.tools = [

            *self.weather_tools.weather_tool_list,

            *self.place_tools.place_search_tool_list,

            *self.calculator_tools.calculator_tool_list,

            *self.currency_tools.currency_converter_tool_list,

            *self.cost_prediction_tools.cost_prediction_tool_list,

        ]

        self.llm_with_tools = self.llm.bind_tools(
            self.tools
        )

        self.structured_llm = self.llm.with_structured_output(TravelResponse)

        self.system_prompt = SYSTEM_PROMPT

        self.graph = None

    # --------------------------------------------------
    # Planner Agent
    # --------------------------------------------------

    def planner_agent(
        self,
        state: TravelPlannerState,
    ):

        messages = state["messages"]

        response = self.llm_with_tools.invoke(

            [self.system_prompt] + messages

        )

        return {

            "messages": [

                response

            ]

        }

    # --------------------------------------------------
    # Formatter Agent — emits structured TravelResponse JSON
    # --------------------------------------------------

    def formatter_agent(
        self,
        state: TravelPlannerState,
    ):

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

            "messages": [

                AIMessage(
                    content=structured.model_dump_json(indent=2)
                )

            ],

            "structured_response": structured,

        }

    # --------------------------------------------------
    # Build Graph
    # --------------------------------------------------

    def build_graph(self, checkpointer=None):

        builder = StateGraph(

            TravelPlannerState

        )

        builder.add_node(

            "planner",

            self.planner_agent

        )

        builder.add_node(

            "tools",

            ToolNode(

                self.tools

            )

        )

        builder.add_node(

            "formatter",

            self.formatter_agent

        )

        builder.add_edge(

            START,

            "planner"

        )

        builder.add_conditional_edges(

            "planner",

            tools_condition,

            {
                "tools": "tools",
                "__end__": "formatter",
            },

        )

        builder.add_edge(

            "tools",

            "planner"

        )

        builder.add_edge(

            "formatter",

            END

        )

        self.graph = builder.compile(checkpointer=checkpointer)

        return self.graph

    def __call__(self, checkpointer=None):

        return self.build_graph(checkpointer=checkpointer)
