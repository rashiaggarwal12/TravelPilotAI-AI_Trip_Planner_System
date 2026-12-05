"""Where the monitor's observations come from.

Live providers use keyless public APIs so monitoring costs nothing to run:
Open-Meteo (16-day daily forecast plus geocoding) for weather, and
open.er-api.com for exchange rates (ExchangeRate-API instead when
EXCHANGE_RATE_API_KEY is set). The recorded providers serve fixed data,
which is what tests and the replay eval use.
"""

import os
from datetime import date
from typing import Dict, List, Optional, Protocol, Tuple

import requests

from exception.exceptionhandling import CurrencyServiceError, WeatherServiceError
from logger.logging import get_logger
from models.trip_ops import DailyWeather, FxQuote
from utils.api_retry import DEFAULT_TIMEOUT, retry_api_call

logger = get_logger(__name__)


class WeatherProvider(Protocol):
    def daily_forecast(self, destination: str) -> List[DailyWeather]: ...


class FxProvider(Protocol):
    def quote(self, currency_code: str) -> Optional[FxQuote]: ...


@retry_api_call(exceptions=(requests.exceptions.RequestException,))
def _get_json(url: str, params: Optional[dict] = None) -> dict:
    response = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT)
    response.raise_for_status()
    return response.json()


# -----------------------------
# Weather
# -----------------------------

# Pinned coordinates for the destination catalog. Name search is unreliable
# for regions and islands ("Goa" has no city of that name; the nearest
# match is Genoa), so the geocoder is only a fallback for other places.
CATALOG_COORDINATES = {
    "goa": ("India", (15.49, 73.83)),            # Panaji
    "bangkok": ("Thailand", (13.75, 100.50)),
    "bali": ("Indonesia", (-8.65, 115.22)),          # Denpasar
    "kuala lumpur": ("Malaysia", (3.14, 101.69)),
    "hanoi": ("Vietnam", (21.03, 105.85)),
    "marrakech": ("Morocco", (31.63, -7.99)),
    "cairo": ("Egypt", (30.04, 31.24)),
    "istanbul": ("Turkey", (41.01, 28.98)),
    "cusco": ("Peru", (-13.53, -71.97)),
    "rio de janeiro": ("Brazil", (-22.91, -43.17)),
    "cape town": ("South Africa", (-33.92, 18.42)),
    "lisbon": ("Portugal", (38.72, -9.14)),
    "prague": ("Czech Republic", (50.08, 14.44)),
    "kyoto": ("Japan", (35.01, 135.77)),
    "seoul": ("South Korea", (37.57, 126.98)),
    "barcelona": ("Spain", (41.39, 2.17)),
    "rome": ("Italy", (41.90, 12.50)),
    "vienna": ("Austria", (48.21, 16.37)),
    "amsterdam": ("Netherlands", (52.37, 4.90)),
    "santorini": ("Greece", (36.42, 25.43)),      # Fira
    "paris": ("France", (48.86, 2.35)),
    "london": ("United Kingdom", (51.51, -0.13)),
    "new york city": ("USA", (40.71, -74.01)),
    "dubai": ("UAE", (25.20, 55.27)),
    "sydney": ("Australia", (-33.87, 151.21)),
    "zurich": ("Switzerland", (47.37, 8.54)),
    "reykjavik": ("Iceland", (64.15, -21.94)),
    "queenstown": ("New Zealand", (-45.03, 168.66)),
    "singapore": ("Singapore", (1.35, 103.82)),
}

_COUNTRY_SYNONYMS = {
    "usa": "united states", "us": "united states", "uk": "united kingdom", "uae": "united arab emirates",
    "czech republic": "czechia", "turkey": "türkiye",
}


def _same_country(wanted: str, found: str) -> bool:
    wanted, found = (_COUNTRY_SYNONYMS.get(x.strip().lower(), x.strip().lower()) for x in (wanted, found))
    return wanted == found or wanted in found or found in wanted

class OpenMeteoWeatherProvider:
    GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    DAILY_FIELDS = (
        "precipitation_probability_max,precipitation_sum,temperature_2m_max,"
        "temperature_2m_min,wind_speed_10m_max,weather_code"
    )

    def __init__(self, forecast_days: int = 16):
        self.forecast_days = forecast_days
        self._coords: Dict[str, Tuple[float, float]] = {}

    def _geocode(self, destination: str) -> Tuple[float, float]:
        if destination in self._coords:
            return self._coords[destination]

        city, _, country = (part.strip() for part in destination.partition(","))
        pinned = CATALOG_COORDINATES.get(city.lower())
        if pinned and (not country or _same_country(country, pinned[0])):
            self._coords[destination] = pinned[1]
            return self._coords[destination]

        data = _get_json(self.GEOCODE_URL, {"name": city, "count": 10, "language": "en", "format": "json"})
        results = data.get("results") or []

        # Only accept a match in the named country: "Goa" alone geocodes
        # to Genoa, and a forecast for the wrong city is worse than none.
        if country:
            results = [r for r in results if _same_country(country, r.get("country") or "")]
        if not results:
            raise WeatherServiceError(f"Could not geocode {destination}", details={"destination": destination})
        best = max(results, key=lambda r: r.get("population") or 0)

        self._coords[destination] = (best["latitude"], best["longitude"])
        return self._coords[destination]

    def daily_forecast(self, destination: str) -> List[DailyWeather]:
        try:
            lat, lon = self._geocode(destination)
            data = _get_json(self.FORECAST_URL, {
                "latitude": lat,
                "longitude": lon,
                "daily": self.DAILY_FIELDS,
                "timezone": "auto",
                "forecast_days": self.forecast_days,
            })
        except requests.exceptions.RequestException as e:
            raise WeatherServiceError(f"Forecast lookup failed for {destination}", details={"destination": destination}) from e

        daily = data.get("daily") or {}

        def col(name, i):
            values = daily.get(name) or []
            return values[i] if i < len(values) else None

        return [
            DailyWeather(
                date=date.fromisoformat(day),
                precipitation_probability_pct=col("precipitation_probability_max", i),
                precipitation_mm=col("precipitation_sum", i),
                temp_max_c=col("temperature_2m_max", i),
                temp_min_c=col("temperature_2m_min", i),
                wind_max_kmh=col("wind_speed_10m_max", i),
                weather_code=col("weather_code", i),
            )
            for i, day in enumerate(daily.get("time") or [])
        ]


class RecordedWeatherProvider:
    """Serves fixed forecasts keyed by destination (tests, replay eval)."""

    def __init__(self, forecasts: Dict[str, List[DailyWeather]]):
        self.forecasts = forecasts

    def daily_forecast(self, destination: str) -> List[DailyWeather]:
        return list(self.forecasts.get(destination, []))


# -----------------------------
# Exchange rates
# -----------------------------

class LiveFxProvider:
    """USD-based rates, fetched once per instance (one monitor run)."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key if api_key is not None else os.getenv("EXCHANGE_RATE_API_KEY")
        self._rates: Optional[Dict[str, float]] = None

    def _load(self) -> Dict[str, float]:
        if self._rates is None:
            if self.api_key:
                url = f"https://v6.exchangerate-api.com/v6/{self.api_key}/latest/USD"
            else:
                url = "https://open.er-api.com/v6/latest/USD"
            try:
                data = _get_json(url)
            except requests.exceptions.RequestException as e:
                raise CurrencyServiceError("Could not fetch USD exchange rates") from e
            self._rates = data.get("conversion_rates") or data.get("rates") or {}
        return self._rates

    def quote(self, currency_code: str) -> Optional[FxQuote]:
        rate = self._load().get(currency_code.upper())
        return FxQuote(currency_code=currency_code.upper(), usd_to_local_rate=rate) if rate else None


class RecordedFxProvider:
    def __init__(self, rates: Dict[str, float]):
        self.rates = {k.upper(): v for k, v in rates.items()}

    def quote(self, currency_code: str) -> Optional[FxQuote]:
        rate = self.rates.get(currency_code.upper())
        return FxQuote(currency_code=currency_code.upper(), usd_to_local_rate=rate) if rate else None
