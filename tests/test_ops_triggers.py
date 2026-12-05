from datetime import timedelta

import pytest

from models.travel_response import Stop
from models.trip_ops import FxQuote
from monitoring.triggers import detect_currency, detect_weather, fx_cost_increase_pct, is_outdoor
from tests.ops_helpers import START, forecast, make_trip, rainy


def stop(title, location="", category="sightseeing"):
    return Stop(start_time="09:00", duration_minutes=60, title=title, location=location, category=category)


@pytest.mark.parametrize("title,location,category,expected", [
    ("Explore the fort", "Fort Aguada", "sightseeing", True),
    ("Relax on the beach", "Baga Beach", "rest", True),
    ("Sunset cruise", "Mandovi River", "activity", True),
    ("Louvre", "Louvre Museum", "sightseeing", False),
    ("Spanish Steps", "Rome", "sightseeing", False),          # "spa" must not match "Spanish"
    ("Spa afternoon", "Hotel", "activity", False),            # indoor keyword beats activity default
    ("Seafood dinner", "Beach shack", "meal", False),         # meals never count
    ("Bungee jump", "Kawarau Bridge", "activity", True),
    ("Basilica visit", "Basilica of Bom Jesus", "sightseeing", False),
    ("Unnamed activity", "Somewhere", "activity", True),      # activity default
    ("Old town", "Somewhere", "sightseeing", False),          # sightseeing default
])
def test_is_outdoor(title, location, category, expected):
    assert is_outdoor(stop(title, location, category)) is expected


def test_rain_on_outdoor_day_raises_one_alert_for_that_day():
    trip = make_trip()
    fc = forecast(overrides={1: rainy(START)})
    detections = detect_weather(trip, fc, today=START - timedelta(days=3))

    assert len(detections) == 1
    d = detections[0]
    assert d.kind == "weather" and d.severity == "warning"
    assert d.affected_days == [1]
    assert d.fingerprint == f"weather:{START.isoformat()}"
    assert {s.location for s in d.affected_stops} == {"Fort Aguada", "Baga Beach", "Mandovi River"}


def test_rain_on_indoor_only_day_is_not_a_disruption():
    trip = make_trip()
    fc = forecast(overrides={3: rainy(START + timedelta(days=2))})
    assert detect_weather(trip, fc, today=START) == []


def test_light_or_unlikely_rain_is_ignored():
    trip = make_trip()
    fc = forecast(overrides={1: rainy(START, mm=2, prob=90), 2: rainy(START + timedelta(days=1), mm=8, prob=40)})
    assert detect_weather(trip, fc, today=START) == []


def test_thunderstorm_is_critical():
    trip = make_trip()
    fc = forecast(overrides={2: rainy(START + timedelta(days=1), mm=3, prob=60, code=95)})
    [d] = detect_weather(trip, fc, today=START)
    assert d.severity == "critical" and d.affected_days == [2]


def test_past_days_are_not_monitored():
    trip = make_trip()
    fc = forecast(overrides={1: rainy(START)})
    assert detect_weather(trip, fc, today=START + timedelta(days=1)) == []


def test_fx_increase_math():
    # 1 USD bought 83 INR when planned, now 75: same rupee prices cost 10.7% more in USD.
    assert fx_cost_increase_pct(83, 75) == pytest.approx(10.67, abs=0.01)
    assert fx_cost_increase_pct(83, 90) < 0


def test_currency_alert_thresholds():
    trip = make_trip()  # planned at 83 INR/USD, total $600
    assert detect_currency(trip, FxQuote(currency_code="INR", usd_to_local_rate=81)) == []  # +2.5%
    [warn] = detect_currency(trip, FxQuote(currency_code="INR", usd_to_local_rate=78))      # +6.4%
    assert warn.severity == "warning"
    [crit] = detect_currency(trip, FxQuote(currency_code="INR", usd_to_local_rate=74))      # +12.2%
    assert crit.severity == "critical"
    assert crit.evidence["repriced_total_usd"] == pytest.approx(600 * 83 / 74, abs=0.01)


def test_weaker_local_currency_never_alerts():
    assert detect_currency(make_trip(), FxQuote(currency_code="INR", usd_to_local_rate=95)) == []
