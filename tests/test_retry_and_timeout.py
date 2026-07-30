"""Bug #4: no timeouts/retries on external API calls."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from utils.api_retry import DEFAULT_TIMEOUT, retry_api_call
from utils.weather_info import WeatherForecastTool


def test_retry_api_call_retries_transient_failures_then_succeeds():
    attempts = {"count": 0}

    @retry_api_call(attempts=3, min_wait=0.01, max_wait=0.02, exceptions=(requests.exceptions.RequestException,))
    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise requests.exceptions.ConnectionError("transient failure")
        return "ok"

    assert flaky() == "ok"
    assert attempts["count"] == 3


def test_retry_api_call_gives_up_after_max_attempts():
    attempts = {"count": 0}

    @retry_api_call(attempts=2, min_wait=0.01, max_wait=0.02, exceptions=(requests.exceptions.RequestException,))
    def always_fails():
        attempts["count"] += 1
        raise requests.exceptions.ConnectionError("permanent failure")

    with pytest.raises(requests.exceptions.ConnectionError):
        always_fails()

    assert attempts["count"] == 2


def test_weather_requests_pass_an_explicit_timeout():
    tool = WeatherForecastTool(api_key="dummy")

    with patch("utils.weather_info.requests.get") as mock_get:
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {}
        mock_get.return_value = response

        tool.get_current_weather("Paris")

        _, kwargs = mock_get.call_args
        assert kwargs["timeout"] == DEFAULT_TIMEOUT
