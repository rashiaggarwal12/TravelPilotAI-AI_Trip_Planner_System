"""Bug #1: get_current_weather() didn't pass units=metric, returning Kelvin
while the forecast call returned Celsius. Both calls must now agree on units.
"""

from unittest.mock import MagicMock, patch

from utils.weather_info import WeatherForecastTool


def _mock_response(payload):
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    return response


def test_current_weather_requests_metric_units():
    tool = WeatherForecastTool(api_key="dummy")

    with patch("utils.weather_info.requests.get") as mock_get:
        mock_get.return_value = _mock_response({"main": {"temp": 25}, "weather": [{}]})

        tool.get_current_weather("Paris")

        _, kwargs = mock_get.call_args
        assert kwargs["params"]["units"] == "metric"


def test_forecast_weather_requests_metric_units():
    tool = WeatherForecastTool(api_key="dummy")

    with patch("utils.weather_info.requests.get") as mock_get:
        mock_get.return_value = _mock_response({"list": []})

        tool.get_forecast_weather("Paris")

        _, kwargs = mock_get.call_args
        assert kwargs["params"]["units"] == "metric"


def test_current_and_forecast_units_now_match():
    """The original bug: current weather in Kelvin, forecast in Celsius."""
    tool = WeatherForecastTool(api_key="dummy")

    with patch("utils.weather_info.requests.get") as mock_get:
        mock_get.return_value = _mock_response({})

        tool.get_current_weather("Paris")
        current_units = mock_get.call_args.kwargs["params"]["units"]

        tool.get_forecast_weather("Paris")
        forecast_units = mock_get.call_args.kwargs["params"]["units"]

    assert current_units == forecast_units == "metric"
