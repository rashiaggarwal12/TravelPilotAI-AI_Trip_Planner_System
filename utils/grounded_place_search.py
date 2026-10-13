"""Retrieval-grounded place search: prefers the local Wikivoyage RAG index
over live Tavily search, replacing "search -> trust output" with
"retrieve -> ground the answer in retrieved text". Falls back to Tavily
only when the destination isn't in our indexed corpus, and clearly labels
which provenance the answer came from.
"""

from logger.logging import get_logger
from rag.retriever import is_destination_indexed, retrieve
from utils.place_info_search import TavilyPlaceSearchTool

logger = get_logger(__name__)

RETRIEVAL_K = 4


class GroundedPlaceSearchTool:
    def __init__(self):
        self.tavily = TavilyPlaceSearchTool()

    def _grounded_or_fallback(self, place: str, query: str, fallback_fn) -> str:
        if is_destination_indexed(place):
            hits = retrieve(query, k=RETRIEVAL_K, destination=place)
            if hits:
                joined = "\n\n".join(hit["text"] for hit in hits)
                return f"[Grounded in Wikivoyage — retrieved, not generated]\n{joined}"

        logger.info(
            "No indexed corpus coverage for '%s'; falling back to live web search.", place
        )
        return f"[Ungrounded web search — verify independently]\n{fallback_fn(place)}"

    def search_attractions(self, place: str) -> str:
        return self._grounded_or_fallback(
            place,
            f"top tourist attractions and sightseeing in {place}",
            self.tavily.search_attractions,
        )

    def search_restaurants(self, place: str) -> str:
        return self._grounded_or_fallback(
            place,
            f"best restaurants and local food in {place}",
            self.tavily.search_restaurants,
        )

    def search_activity(self, place: str) -> str:
        return self._grounded_or_fallback(
            place,
            f"things to do and activities in {place}",
            self.tavily.search_activity,
        )

    def search_transportation(self, place: str) -> str:
        return self._grounded_or_fallback(
            place,
            f"transportation, getting around, and airport transfer options in {place}",
            self.tavily.search_transportation,
        )
