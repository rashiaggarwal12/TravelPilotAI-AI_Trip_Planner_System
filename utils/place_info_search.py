from langchain_tavily import TavilySearch

from exception.exceptionhandling import PlaceSearchServiceError
from logger.logging import get_logger
from utils.api_retry import retry_api_call

logger = get_logger(__name__)


class TavilyPlaceSearchTool:
    def __init__(self):
        self.tavily_tool = TavilySearch(
            topic="general",
            include_answer="advanced",
        )

    @retry_api_call(attempts=2)
    def _invoke(self, query: str):
        return self.tavily_tool.invoke({"query": query})

    def _search(self, query: str):
        try:
            result = self._invoke(query)
        except Exception as e:
            logger.warning("Tavily search failed for query '%s': %s", query, e)
            raise PlaceSearchServiceError(
                "Place search is temporarily unavailable.",
                details={"query": query},
            ) from e

        if isinstance(result, dict):
            return result.get("answer", str(result))

        return str(result)

    def search_attractions(self, place: str):
        return self._search(
            f"Top tourist attractions and sightseeing places in {place}"
        )

    def search_restaurants(self, place: str):
        return self._search(
            f"Best restaurants, cafes and local eateries in {place}"
        )

    def search_activity(self, place: str):
        return self._search(
            f"Best things to do and activities in {place}"
        )

    def search_transportation(self, place: str):
        return self._search(
            f"Transportation options available in {place}. Include metro, bus, taxi, airport, train and local transport."
        )
