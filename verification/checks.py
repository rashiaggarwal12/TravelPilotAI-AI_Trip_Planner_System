"""Deterministic plan checks.

Each check is a pure function ``(plan, ctx) -> list[Violation]``. Errors
block the plan (they trigger the repair loop); warnings are reported but
never block. Every check is tagged with the specialist that owns the fix.
"""

import math
from dataclasses import dataclass
from typing import Callable, List, Optional

from models.travel_response import TravelResponse
from models.verification import Violation

# Tolerances. Kept as module constants so the eval can report them and
# they can be recalibrated without touching check logic.
BUDGET_SUM_TOLERANCE = 0.10          # line items vs total
SUMMARY_TOTAL_TOLERANCE = 0.01       # trip_summary total vs budget total
REGRESSOR_TOLERANCE = 0.10           # plan total vs cost-regressor prediction
DAILY_TOTAL_SLACK = 1.05             # sum of day costs may exceed total by 5%
EARLIEST_START_MIN = 5 * 60          # 05:00
LATEST_END_MIN = 26 * 60             # 02:00 next day (nightlife)
MAX_ACTIVE_MINUTES_PER_DAY = 14 * 60
DEFAULT_TRAVEL_BUFFER_MIN = 10       # used when no routing service is plugged in
PLACEHOLDERS = {"not available", "n/a", "na", "unknown", "tbd", ""}


@dataclass
class VerificationContext:
    # Cost-regressor prediction for the plan's own trip parameters. None
    # when the model is unavailable or the destination is outside its
    # training catalog (its estimate would be unreliable there).
    predicted_total_usd: Optional[float] = None
    # Optional routing hook: (from_location, to_location) -> travel minutes.
    # When absent, the travel-buffer check uses a fixed heuristic and only
    # warns; when present, an infeasible transfer is a hard error.
    travel_minutes: Optional[Callable[[str, str], Optional[float]]] = None


def to_minutes(hhmm: str) -> Optional[int]:
    parts = hhmm.split(":") if isinstance(hhmm, str) else []
    if len(parts) != 2 or not all(p.isdigit() and len(p) == 2 for p in parts):
        return None
    h, m = int(parts[0]), int(parts[1])
    if h > 23 or m > 59:
        return None
    return h * 60 + m


def _v(check, severity, owner, message, path=None) -> Violation:
    return Violation(check=check, severity=severity, owner=owner, message=message, path=path)


def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom


# -------------------------------------------------------------------
# Structure
# -------------------------------------------------------------------

def check_itinerary_length(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    expected = plan.trip_summary.duration_days
    if len(plan.itinerary) != expected:
        out.append(_v("structure.itinerary_length", "error", "experience",
                      f"Trip is {expected} days but the itinerary has {len(plan.itinerary)} day(s).",
                      "itinerary"))
    days = [d.day for d in plan.itinerary]
    if days != list(range(1, len(days) + 1)):
        out.append(_v("structure.day_numbering", "error", "structure",
                      f"Days must be numbered 1..{len(days)} in order, got {days}.", "itinerary"))
    return out


def check_required_sections(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for section in ("hotels", "restaurants", "attractions"):
        if not getattr(plan, section):
            out.append(_v("structure.required_sections", "error", "experience",
                          f"No {section} were recommended.", section))
    for i, day in enumerate(plan.itinerary):
        if not day.stops:
            out.append(_v("structure.empty_day", "error", "experience",
                          f"Day {day.day} has no scheduled stops.", f"itinerary[{i}]"))
    return out


# -------------------------------------------------------------------
# Budget
# -------------------------------------------------------------------

def check_summary_matches_breakdown(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    a, b = plan.trip_summary.total_budget_usd, plan.budget.total_usd
    if _rel_diff(a, b) > SUMMARY_TOTAL_TOLERANCE:
        return [_v("budget.summary_matches_breakdown", "error", "budget",
                   f"Trip summary total (${a:,.0f}) differs from budget breakdown total (${b:,.0f}).",
                   "trip_summary.total_budget_usd")]
    return []


def check_line_items_sum(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    total, items = plan.budget.total_usd, plan.budget.line_items_sum()
    if items == 0:
        return [_v("budget.line_items_sum", "error", "budget",
                   "Budget breakdown has no per-category line items.", "budget")]
    if _rel_diff(items, total) > BUDGET_SUM_TOLERANCE:
        return [_v("budget.line_items_sum", "error", "budget",
                   f"Budget line items sum to ${items:,.0f} but the total is ${total:,.0f} "
                   f"(>{BUDGET_SUM_TOLERANCE:.0%} apart).", "budget")]
    return []


def check_regressor_agreement(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    if ctx.predicted_total_usd is None:
        return []
    total, pred = plan.budget.total_usd, ctx.predicted_total_usd
    if _rel_diff(total, pred) > REGRESSOR_TOLERANCE:
        return [_v("budget.regressor_agreement", "error", "budget",
                   f"Total budget ${total:,.0f} disagrees with the cost model's prediction "
                   f"${pred:,.0f} for these trip parameters.", "budget.total_usd")]
    return []


def check_daily_costs_within_total(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    daily = sum(d.estimated_cost_usd for d in plan.itinerary)
    total = plan.budget.total_usd
    if total > 0 and daily > total * DAILY_TOTAL_SLACK:
        return [_v("budget.daily_costs_within_total", "error", "budget",
                   f"Day-by-day costs add up to ${daily:,.0f}, more than the ${total:,.0f} total budget.",
                   "itinerary")]
    return []


def check_day_covers_stops(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        stops_cost = sum(s.cost_usd for s in day.stops)
        if day.estimated_cost_usd + 1 < stops_cost * 0.95:
            out.append(_v("budget.day_covers_stops", "warning", "experience",
                          f"Day {day.day} is costed at ${day.estimated_cost_usd:,.0f} but its stops "
                          f"cost ${stops_cost:,.0f}.", f"itinerary[{i}].estimated_cost_usd"))
    return out


def check_accommodation_covers_hotels(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    if not plan.hotels or plan.budget.accommodation <= 0:
        return []
    nights = max(plan.trip_summary.duration_days - 1, 1)
    rooms = math.ceil(plan.trip_summary.party_size / 2)
    cheapest = min(h.price_per_night_usd for h in plan.hotels)
    needed = cheapest * nights * rooms
    if plan.budget.accommodation < needed * 0.8:
        # An error, not a warning: a plan whose every recommended hotel is
        # unaffordable isn't usable. The total is fixed by the cost model,
        # so the fix is cheaper lodging (experience), not a bigger budget.
        return [_v("budget.accommodation_covers_hotels", "error", "experience",
                   f"Accommodation budget ${plan.budget.accommodation:,.0f} can't cover even the cheapest "
                   f"recommended hotel (${cheapest:,.0f}/night x {nights} night(s) x {rooms} room(s) "
                   f"= ${needed:,.0f}). Recommend lodging that fits the budget.", "hotels")]
    return []


# -------------------------------------------------------------------
# Schedule
# -------------------------------------------------------------------

def _parsed_stops(day):
    """[(index, start_min, end_min, stop)] for stops with valid times."""
    out = []
    for j, s in enumerate(day.stops):
        start = to_minutes(s.start_time)
        if start is not None:
            out.append((j, start, start + s.duration_minutes, s))
    return out


def check_time_format(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        for j, s in enumerate(day.stops):
            if to_minutes(s.start_time) is None:
                out.append(_v("schedule.time_format", "error", "experience",
                              f"Day {day.day}: start time {s.start_time!r} for '{s.title}' is not HH:MM.",
                              f"itinerary[{i}].stops[{j}]"))
    return out


def check_chronological(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        starts = [p[1] for p in _parsed_stops(day)]
        if starts != sorted(starts):
            out.append(_v("schedule.chronological", "error", "structure",
                          f"Day {day.day}: stops are not listed in chronological order.",
                          f"itinerary[{i}].stops"))
    return out


def check_no_overlap(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        stops = sorted(_parsed_stops(day), key=lambda p: p[1])
        for (ja, _, end_a, a), (jb, start_b, _, b) in zip(stops, stops[1:]):
            if end_a > start_b:
                out.append(_v("schedule.no_overlap", "error", "experience",
                              f"Day {day.day}: '{a.title}' runs until {end_a // 60 % 24:02d}:{end_a % 60:02d} "
                              f"but '{b.title}' starts at {b.start_time}.",
                              f"itinerary[{i}].stops[{jb}]"))
    return out


def check_day_bounds(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        for j, start, end, s in _parsed_stops(day):
            if start < EARLIEST_START_MIN:
                out.append(_v("schedule.day_bounds", "error", "experience",
                              f"Day {day.day}: '{s.title}' starts at {s.start_time}, before 05:00.",
                              f"itinerary[{i}].stops[{j}]"))
            if end > LATEST_END_MIN:
                out.append(_v("schedule.day_bounds", "error", "experience",
                              f"Day {day.day}: '{s.title}' runs past 02:00 the next morning.",
                              f"itinerary[{i}].stops[{j}]"))
    return out


def check_day_load(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        active = sum(s.duration_minutes for s in day.stops if s.category != "rest")
        if active > MAX_ACTIVE_MINUTES_PER_DAY:
            out.append(_v("schedule.day_load", "error", "experience",
                          f"Day {day.day} schedules {active / 60:.1f}h of activity "
                          f"(max {MAX_ACTIVE_MINUTES_PER_DAY // 60}h).", f"itinerary[{i}]"))
    return out


def check_travel_buffer(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        stops = sorted(_parsed_stops(day), key=lambda p: p[1])
        for (_, _, end_a, a), (jb, start_b, _, b) in zip(stops, stops[1:]):
            # A transit stop *is* the travel time: nothing extra is needed
            # before it, or after it at the place it travelled to.
            if "transit" in (a.category, b.category) or a.location.strip().lower() == b.location.strip().lower():
                continue
            gap = start_b - end_a
            if gap < 0:
                continue  # reported by schedule.no_overlap
            needed = ctx.travel_minutes(a.location, b.location) if ctx.travel_minutes else None
            if needed is not None:
                if gap < needed:
                    out.append(_v("schedule.travel_time", "error", "logistics",
                                  f"Day {day.day}: {gap} min between '{a.location}' and '{b.location}', "
                                  f"but the transfer takes ~{needed:.0f} min.", f"itinerary[{i}].stops[{jb}]"))
            elif gap < DEFAULT_TRAVEL_BUFFER_MIN:
                out.append(_v("schedule.travel_buffer", "warning", "logistics",
                              f"Day {day.day}: no travel time between '{a.location}' and '{b.location}'.",
                              f"itinerary[{i}].stops[{jb}]"))
    return out


def check_meal_coverage(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    out = []
    for i, day in enumerate(plan.itinerary):
        if day.stops and not any(s.category == "meal" for s in day.stops):
            out.append(_v("schedule.meal_coverage", "warning", "experience",
                          f"Day {day.day} has no meal stops.", f"itinerary[{i}]"))
    return out


# -------------------------------------------------------------------
# Content
# -------------------------------------------------------------------

def check_placeholders(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    fields = {
        "trip_summary.best_time_to_visit": plan.trip_summary.best_time_to_visit,
        "weather.temperature": plan.weather.temperature,
        "weather.condition": plan.weather.condition,
    }
    return [
        _v("content.placeholders", "warning", "logistics" if path.startswith("weather") else "experience",
           f"{path} is a placeholder ({value!r}).", path)
        for path, value in fields.items()
        if str(value).strip().lower() in PLACEHOLDERS
    ]


def check_duplicate_locations(plan: TravelResponse, ctx: VerificationContext) -> List[Violation]:
    seen = {}
    out = []
    for day in plan.itinerary:
        for s in day.stops:
            if s.category in ("meal", "transit", "rest"):
                continue
            key = s.location.strip().lower()
            if key in seen and seen[key] != day.day:
                out.append(_v("content.duplicate_locations", "warning", "experience",
                              f"'{s.location}' is visited on both day {seen[key]} and day {day.day}."))
            seen.setdefault(key, day.day)
    return out


ALL_CHECKS = [
    check_itinerary_length,
    check_required_sections,
    check_summary_matches_breakdown,
    check_line_items_sum,
    check_regressor_agreement,
    check_daily_costs_within_total,
    check_day_covers_stops,
    check_accommodation_covers_hotels,
    check_time_format,
    check_chronological,
    check_no_overlap,
    check_day_bounds,
    check_day_load,
    check_travel_buffer,
    check_meal_coverage,
    check_placeholders,
    check_duplicate_locations,
]
