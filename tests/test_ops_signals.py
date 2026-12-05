import pytest

import monitoring.signals as signals
from exception.exceptionhandling import WeatherServiceError
from monitoring.signals import OpenMeteoWeatherProvider


def test_catalog_destinations_use_pinned_coordinates(monkeypatch):
    monkeypatch.setattr(signals, "_get_json", lambda *a, **k: pytest.fail("should not geocode"))
    p = OpenMeteoWeatherProvider()
    assert p._geocode("Goa, India") == (15.49, 73.83)
    assert p._geocode("Istanbul, Turkey") == (41.01, 28.98)   # synonym: Türkiye
    assert p._geocode("New York City, USA") == (40.71, -74.01)


def test_geocoder_never_accepts_a_match_in_another_country(monkeypatch):
    genoa = {"results": [{"name": "Genoa", "country": "Italy", "population": 580097, "latitude": 44.4, "longitude": 8.9}]}
    monkeypatch.setattr(signals, "_get_json", lambda *a, **k: genoa)
    with pytest.raises(WeatherServiceError):
        OpenMeteoWeatherProvider()._geocode("Goa, Spain")


def test_forecast_parsing(monkeypatch):
    payload = {"daily": {
        "time": ["2027-03-10", "2027-03-11"],
        "precipitation_probability_max": [80, 5],
        "precipitation_sum": [14.2, 0.0],
        "temperature_2m_max": [28.1, 30.0],
        "temperature_2m_min": [22.0, 23.0],
        "wind_speed_10m_max": [18.0, 9.0],
        "weather_code": [63, 1],
    }}
    monkeypatch.setattr(signals, "_get_json", lambda *a, **k: payload)
    days = OpenMeteoWeatherProvider().daily_forecast("Goa, India")
    assert [d.precipitation_mm for d in days] == [14.2, 0.0]
    assert days[0].weather_code == 63 and str(days[1].date) == "2027-03-11"
