import requests

from exception.exceptionhandling import WeatherServiceError
from logger.logging import get_logger
from utils.api_retry import DEFAULT_TIMEOUT, retry_api_call

logger = get_logger(__name__)


class WeatherForecastTool:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5"

    @retry_api_call(exceptions=(requests.exceptions.RequestException,))
    def _get(self, url: str, params: dict) -> dict:
        response = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT)
        response.raise_for_status()
        return response.json()

    def get_current_weather(self, place: str) -> dict:
        """Get current weather of a place, in metric units."""
        params = {
            "q": place,
            "appid": self.api_key,
            "units": "metric",
        }
        try:
            return self._get(f"{self.base_url}/weather", params)
        except requests.exceptions.RequestException as e:
            logger.warning("Current weather lookup failed for %s: %s", place, e)
            raise WeatherServiceError(
                f"Could not fetch current weather for {place}",
                details={"place": place},
            ) from e

    def get_forecast_weather(self, place: str) -> dict:
        """Get weather forecast of a place, in metric units."""
        params = {
            "q": place,
            "appid": self.api_key,
            "cnt": 10,
            "units": "metric",
        }
        try:
            return self._get(f"{self.base_url}/forecast", params)
        except requests.exceptions.RequestException as e:
            logger.warning("Forecast lookup failed for %s: %s", place, e)
            raise WeatherServiceError(
                f"Could not fetch weather forecast for {place}",
                details={"place": place},
            ) from e
