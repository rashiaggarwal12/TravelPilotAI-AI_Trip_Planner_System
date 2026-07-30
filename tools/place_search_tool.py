from typing import List

from dotenv import load_dotenv
from langchain.tools import tool

from exception.exceptionhandling import PlaceSearchServiceError
from logger.logging import get_logger
from utils.place_info_search import TavilyPlaceSearchTool

logger = get_logger(__name__)


class PlaceSearchTool:
    def __init__(self):
        load_dotenv()

        self.tavily_search = TavilyPlaceSearchTool()

        self.place_search_tool_list = self._setup_tools()

    def _setup_tools(self) -> List:

        @tool
        def search_attractions(place: str) -> str:
            """Search tourist attractions of a place."""
            try:
                return self.tavily_search.search_attractions(place)
            except PlaceSearchServiceError as e:
                logger.warning("search_attractions fallback for %s: %s", place, e.message)
                return f"Attraction search temporarily unavailable for {place}."

        @tool
        def search_restaurants(place: str) -> str:
            """Search restaurants of a place."""
            try:
                return self.tavily_search.search_restaurants(place)
            except PlaceSearchServiceError as e:
                logger.warning("search_restaurants fallback for %s: %s", place, e.message)
                return f"Restaurant search temporarily unavailable for {place}."

        @tool
        def search_activities(place: str) -> str:
            """Search activities of a place."""
            try:
                return self.tavily_search.search_activity(place)
            except PlaceSearchServiceError as e:
                logger.warning("search_activities fallback for %s: %s", place, e.message)
                return f"Activity search temporarily unavailable for {place}."

        @tool
        def search_transportation(place: str) -> str:
            """Search transportation of a place."""
            try:
                return self.tavily_search.search_transportation(place)
            except PlaceSearchServiceError as e:
                logger.warning("search_transportation fallback for %s: %s", place, e.message)
                return f"Transportation search temporarily unavailable for {place}."

        return [
            search_attractions,
            search_restaurants,
            search_activities,
            search_transportation,
        ]
