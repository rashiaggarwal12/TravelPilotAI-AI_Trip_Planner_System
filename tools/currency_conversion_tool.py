import os
from typing import List

from dotenv import load_dotenv
from langchain.tools import tool

from exception.exceptionhandling import CurrencyServiceError
from logger.logging import get_logger
from utils.currency_converter import CurrencyConverter

logger = get_logger(__name__)


class CurrencyConverterTool:
    def __init__(self):
        load_dotenv()
        self.api_key = os.environ.get("EXCHANGE_RATE_API_KEY")
        self.currency_service = CurrencyConverter(self.api_key)
        self.currency_converter_tool_list = self._setup_tools()

    def _setup_tools(self) -> List:
        """Setup all tools for the currency converter tool"""

        @tool
        def convert_currency(amount: float, from_currency: str, to_currency: str):
            """Convert amount from one currency to another"""
            try:
                return self.currency_service.convert(amount, from_currency, to_currency)
            except CurrencyServiceError as e:
                logger.warning("convert_currency fallback %s->%s: %s", from_currency, to_currency, e.message)
                return f"Currency conversion temporarily unavailable ({from_currency} to {to_currency})."

        return [convert_currency]
