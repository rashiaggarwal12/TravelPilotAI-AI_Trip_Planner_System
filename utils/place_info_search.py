from langchain_tavily import TavilySearch


class TavilyPlaceSearchTool:
    def __init__(self):
        self.tavily_tool = TavilySearch(
            topic="general",
            include_answer="advanced"
        )

    def _search(self, query: str):
        result = self.tavily_tool.invoke({"query": query})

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