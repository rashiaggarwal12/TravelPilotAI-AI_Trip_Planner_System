"""Bug #2: CurrencyConverter.convert() produced a malformed
`.../latest//INR` URL because base_url already ended in `/latest/`.
"""

from unittest.mock import MagicMock, patch

from utils.currency_converter import CurrencyConverter


def test_convert_builds_url_without_double_slash():
    converter = CurrencyConverter(api_key="dummy-key")

    with patch("utils.currency_converter.requests.get") as mock_get:
        response = MagicMock()
        response.status_code = 200
        response.raise_for_status.return_value = None
        response.json.return_value = {"conversion_rates": {"INR": 83.0}}
        mock_get.return_value = response

        result = converter.convert(10, "USD", "INR")

        called_url = mock_get.call_args[0][0]

    assert called_url == "https://v6.exchangerate-api.com/v6/dummy-key/latest/USD"
    assert "//" not in called_url.split("://", 1)[1]
    assert result == 830.0
