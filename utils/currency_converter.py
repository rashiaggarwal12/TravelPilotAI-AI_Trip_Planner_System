import requests

from exception.exceptionhandling import CurrencyServiceError
from logger.logging import get_logger
from utils.api_retry import DEFAULT_TIMEOUT, retry_api_call

logger = get_logger(__name__)


class CurrencyConverter:
    def __init__(self, api_key: str):
        # No trailing slash: convert() appends "/{from_currency}" itself.
        self.base_url = f"https://v6.exchangerate-api.com/v6/{api_key}/latest"

    @retry_api_call(exceptions=(requests.exceptions.RequestException,))
    def _get(self, url: str) -> dict:
        response = requests.get(url, timeout=DEFAULT_TIMEOUT)
        response.raise_for_status()
        return response.json()

    def convert(self, amount: float, from_currency: str, to_currency: str) -> float:
        """Convert the amount from one currency to another"""
        url = f"{self.base_url}/{from_currency}"

        try:
            data = self._get(url)
        except requests.exceptions.RequestException as e:
            logger.warning("Currency lookup failed for %s->%s: %s", from_currency, to_currency, e)
            raise CurrencyServiceError(
                f"Could not fetch exchange rates for {from_currency}",
                details={"from_currency": from_currency, "to_currency": to_currency},
            ) from e

        rates = data.get("conversion_rates", {})
        if to_currency not in rates:
            raise CurrencyServiceError(
                f"{to_currency} not found in exchange rates for {from_currency}",
                details={"from_currency": from_currency, "to_currency": to_currency},
            )

        return amount * rates[to_currency]
