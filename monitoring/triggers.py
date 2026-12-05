"""Deterministic disruption detectors: plan + observation -> detections.

No LLM is involved in deciding whether something is wrong. A weather
alert needs both a hazard on a trip date and outdoor stops planned that
day, because rain on a museum day is not a disruption. A currency alert
fires when the local currency strengthens enough against USD that the
plan's local spending costs noticeably more in USD.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

from models.travel_response import Stop
from models.trip_ops import AffectedStop, AlertSeverity, DailyWeather, FxQuote, Trip

# WMO weather codes (https://open-meteo.com/en/docs): 95-99 thunderstorm,
# 65/82 heavy rain or showers, 75/86 heavy snow.
THUNDERSTORM_CODES = {95, 96, 99}
HEAVY_PRECIP_CODES = {65, 82, 75, 86}

DEFAULT_THRESHOLDS = {
    "rain_probability_pct": 70,
    "rain_mm": 5.0,
    "heavy_rain_mm": 20.0,
    "heat_c": 38.0,
    "wind_kmh": 50.0,
    "fx_warning_pct": 5.0,
    "fx_critical_pct": 10.0,
}

# Keyword lists are matched against a stop's title + location. Indoor
# words win over outdoor ones ("museum in the park" is indoor).
OUTDOOR_KEYWORDS = (
    "beach", "park", "garden", "hike", "hiking", "trek", "trail", "cruise", "boat", "kayak", "canoe",
    "raft", "snorkel", "dive", "diving", "surf", "parasail", "bungee", "jet boat", "skydiv*", "paraglid*",
    "waterfall", "falls", "viewpoint", "lookout", "walk", "walking", "stroll", "bike", "cycling", "cycle",
    "safari", "desert", "dune", "island", "lake", "river", "mountain", "peak", "summit", "glacier", "zoo",
    "fort", "ruins", "square", "bridge", "gondola", "cable car", "rooftop", "terrace", "picnic", "outdoor",
    "open-air", "open air", "sunset", "sunrise", "harbour", "harbor", "pier", "promenade", "street food",
    "night market", "bazaar", "vineyard", "farm", "camp", "ski", "golf", "balloon", "bamboo grove",
)
INDOOR_KEYWORDS = (
    "museum", "gallery", "mall", "aquarium", "spa", "cinema", "theatre", "theater", "cooking class",
    "workshop", "indoor", "library", "cathedral", "church", "basilica", "mosque", "synagogue", "opera",
    "concert hall", "exhibition", "planetarium", "theatre show", "hammam", "bathhouse", "onsen", "tea ceremony",
    "shopping centre", "shopping center", "arcade", "observatory deck", "palace interior",
)


def _keyword_pattern(keywords) -> re.Pattern:
    # Whole words with an optional plural/-ing ending ("spa" must not
    # match "Spanish Steps"); a trailing * marks a stem ("skydiv*").
    parts = [
        re.escape(k[:-1]) + r"\w*" if k.endswith("*") else re.escape(k) + r"(?:s|es|ing)?\b"
        for k in keywords
    ]
    return re.compile(r"\b(?:" + "|".join(parts) + ")", re.IGNORECASE)


_OUTDOOR_RE = _keyword_pattern(OUTDOOR_KEYWORDS)
_INDOOR_RE = _keyword_pattern(INDOOR_KEYWORDS)

# Categories that are never treated as outdoor exposure on their own.
NON_OUTDOOR_CATEGORIES = {"meal", "transit", "shopping", "nightlife"}


def is_outdoor(stop: Stop) -> bool:
    if stop.category in NON_OUTDOOR_CATEGORIES:
        return False
    text = f"{stop.title} {stop.location}"
    if _INDOOR_RE.search(text):
        return False
    if _OUTDOOR_RE.search(text):
        return True
    # No keyword either way: activities are usually physical/outdoor,
    # sightseeing is too often a building to assume exposure.
    return stop.category == "activity"


@dataclass
class Detection:
    kind: str
    severity: AlertSeverity
    title: str
    message: str
    fingerprint: str
    affected_days: List[int] = field(default_factory=list)
    affected_stops: List[AffectedStop] = field(default_factory=list)
    evidence: Dict = field(default_factory=dict)


def outdoor_stops(trip: Trip, day_number: int) -> List[AffectedStop]:
    day = next((d for d in trip.plan.itinerary if d.day == day_number), None)
    if day is None:
        return []
    return [
        AffectedStop(day=day_number, stop_index=i, title=s.title, location=s.location)
        for i, s in enumerate(day.stops)
        if is_outdoor(s)
    ]


def weather_hazards(w: DailyWeather, t: Dict) -> Dict[str, AlertSeverity]:
    """hazard name -> severity for one day's forecast (empty if benign)."""
    hazards: Dict[str, AlertSeverity] = {}
    prob = w.precipitation_probability_pct
    mm = w.precipitation_mm or 0.0

    if w.weather_code in THUNDERSTORM_CODES:
        hazards["thunderstorm"] = "critical"
    if mm >= t["heavy_rain_mm"] or (w.weather_code in HEAVY_PRECIP_CODES and (prob or 0) >= t["rain_probability_pct"]):
        hazards["heavy_rain"] = "critical"
    elif mm >= t["rain_mm"] and (prob is None or prob >= t["rain_probability_pct"]):
        hazards["rain"] = "warning"
    if w.temp_max_c is not None and w.temp_max_c >= t["heat_c"]:
        hazards["extreme_heat"] = "warning"
    if w.wind_max_kmh is not None and w.wind_max_kmh >= t["wind_kmh"]:
        hazards["high_wind"] = "warning"
    return hazards


def _describe(w: DailyWeather, hazards: Dict[str, AlertSeverity]) -> str:
    parts = []
    if "thunderstorm" in hazards:
        parts.append("thunderstorms")
    if "heavy_rain" in hazards or "rain" in hazards:
        prob = f"{w.precipitation_probability_pct:.0f}% chance, " if w.precipitation_probability_pct is not None else ""
        parts.append(f"rain ({prob}{w.precipitation_mm or 0:.0f} mm)")
    if "extreme_heat" in hazards:
        parts.append(f"extreme heat ({w.temp_max_c:.0f}°C)")
    if "high_wind" in hazards:
        parts.append(f"high wind ({w.wind_max_kmh:.0f} km/h)")
    return ", ".join(parts)


def detect_weather(
    trip: Trip, forecast: List[DailyWeather], today: date, thresholds: Optional[Dict] = None
) -> List[Detection]:
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    by_date = {w.date: w for w in forecast}
    detections = []

    for day in trip.plan.itinerary:
        day_date = trip.date_of_day(day.day)
        w = by_date.get(day_date)
        if w is None or day_date < today:
            continue
        hazards = weather_hazards(w, t)
        if not hazards:
            continue
        exposed = outdoor_stops(trip, day.day)
        if not exposed:
            continue

        severity: AlertSeverity = "critical" if "critical" in hazards.values() else "warning"
        names = ", ".join(s.title for s in exposed[:3]) + ("…" if len(exposed) > 3 else "")
        detections.append(Detection(
            kind="weather",
            severity=severity,
            title=f"Day {day.day} ({day_date:%a %d %b}): {_describe(w, hazards)}",
            message=(
                f"Forecast for day {day.day} of the {trip.plan.trip_summary.destination} trip shows "
                f"{_describe(w, hazards)}. {len(exposed)} outdoor stop(s) are planned: {names}."
            ),
            # One alert per trip date: hazards changing (rain -> storm)
            # update that alert instead of opening another.
            fingerprint=f"weather:{day_date.isoformat()}",
            affected_days=[day.day],
            affected_stops=exposed,
            evidence={"date": day_date.isoformat(), "hazards": hazards, "forecast": w.model_dump(mode="json")},
        ))
    return detections


def fx_cost_increase_pct(planned_rate: float, current_rate: float) -> float:
    """Plan costs are local-currency prices quoted in USD at planned_rate.
    At current_rate the same local prices cost planned/current times as
    many dollars: a falling USD->local rate means a pricier trip.
    """
    return (planned_rate / current_rate - 1.0) * 100.0


def detect_currency(trip: Trip, quote: Optional[FxQuote], thresholds: Optional[Dict] = None) -> List[Detection]:
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    currency = trip.plan.currency
    if quote is None or currency is None or not currency.usd_to_local_rate or currency.currency_code.upper() == "USD":
        return []

    increase = fx_cost_increase_pct(currency.usd_to_local_rate, quote.usd_to_local_rate)
    if increase < t["fx_warning_pct"]:
        return []

    total = trip.plan.budget.total_usd
    new_total = total * (1 + increase / 100.0)
    severity: AlertSeverity = "critical" if increase >= t["fx_critical_pct"] else "warning"
    code = currency.currency_code.upper()
    return [Detection(
        kind="currency",
        severity=severity,
        title=f"{code} up {increase:.1f}% against USD: trip ~${new_total - total:,.0f} over budget",
        message=(
            f"The plan priced local spending at 1 USD = {currency.usd_to_local_rate:g} {code}; it is now "
            f"{quote.usd_to_local_rate:g} {code}. The same plan now costs about ${new_total:,.0f} "
            f"instead of ${total:,.0f}."
        ),
        fingerprint=f"currency:{code}",
        evidence={
            "currency_code": code,
            "planned_rate": currency.usd_to_local_rate,
            "current_rate": quote.usd_to_local_rate,
            "cost_increase_pct": round(increase, 2),
            "planned_total_usd": round(total, 2),
            "repriced_total_usd": round(new_total, 2),
        },
    )]
