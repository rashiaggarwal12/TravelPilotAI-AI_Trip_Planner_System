"""Deterministic repairs for violations that have exactly one correct fix.

Running these before asking the LLM to repair saves tokens and is more
reliable: no model is needed to sort a list or rescale numbers to a known
total. Anything requiring judgment (rescheduling overlapping stops, adding
a missing day) is left for the LLM repair step.
"""

from typing import List, Optional, Tuple

from models.travel_response import BUDGET_CATEGORIES, TravelResponse
from verification.checks import (
    BUDGET_SUM_TOLERANCE,
    DEFAULT_TRAVEL_BUFFER_MIN,
    LATEST_END_MIN,
    _rel_diff,
    to_minutes,
)

# A stop may give up at most this share of its time to travel, and never
# drop below MIN_STOP_MINUTES; otherwise the rest of the day moves later.
MAX_TRIM_SHARE = 0.25
MIN_STOP_MINUTES = 30
LAST_START_MIN = 23 * 60 + 59       # start times are same-day HH:MM


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def add_travel_buffers(
    plan: TravelResponse, buffer_minutes: int = DEFAULT_TRAVEL_BUFFER_MIN
) -> Tuple[TravelResponse, List[str]]:
    """Leave `buffer_minutes` between consecutive stops at different places.

    For each gap that is too short (but not an overlap, which needs
    judgment), first shorten the earlier stop a little; if it can't spare
    the time, push the rest of the day later, as long as nothing then runs
    past the day's end. Days whose times don't parse or aren't in order are
    left alone. Returns (fixed copy of plan, human-readable fixes)."""
    plan = plan.model_copy(deep=True)
    fixes: List[str] = []

    for day in plan.itinerary:
        stops = day.stops
        starts = [to_minutes(s.start_time) for s in stops]
        if None in starts or starts != sorted(starts):
            continue
        for k in range(1, len(stops)):
            a, b = stops[k - 1], stops[k]
            if "transit" in (a.category, b.category) or a.location.strip().lower() == b.location.strip().lower():
                continue
            gap = to_minutes(b.start_time) - (to_minutes(a.start_time) + a.duration_minutes)
            if gap < 0 or gap >= buffer_minutes:
                continue
            short = buffer_minutes - gap

            if a.duration_minutes - short >= MIN_STOP_MINUTES and short <= a.duration_minutes * MAX_TRIM_SHARE:
                a.duration_minutes -= short
                fixes.append(f"Day {day.day}: shortened '{a.title}' by {short} min to leave travel time "
                             f"before '{b.title}'.")
                continue

            later = stops[k:]
            fits = all(
                to_minutes(s.start_time) + short <= LAST_START_MIN
                and to_minutes(s.start_time) + short + s.duration_minutes <= LATEST_END_MIN
                for s in later
            )
            if fits:
                for s in later:
                    s.start_time = _hhmm(to_minutes(s.start_time) + short)
                fixes.append(f"Day {day.day}: moved '{b.title}' and later stops {short} min later "
                             f"to leave travel time after '{a.title}'.")

    return plan, fixes


def apply_deterministic_fixes(
    plan: TravelResponse, predicted_total_usd: Optional[float] = None
) -> Tuple[TravelResponse, List[str]]:
    """Returns (fixed copy of plan, human-readable list of fixes applied)."""
    plan = plan.model_copy(deep=True)
    fixes: List[str] = []

    # 1. The cost regressor is the source of truth for the total budget.
    if predicted_total_usd is not None:
        target_total = round(predicted_total_usd, 2)
        if _rel_diff(plan.budget.total_usd, target_total) > 0.001:
            fixes.append(f"Set total budget to the cost model's prediction (${target_total:,.0f}).")
            plan.budget.total_usd = target_total
    if _rel_diff(plan.trip_summary.total_budget_usd, plan.budget.total_usd) > 0.001:
        fixes.append("Synced trip summary total with budget breakdown total.")
        plan.trip_summary.total_budget_usd = plan.budget.total_usd

    # 2. Rescale per-category line items so they sum to the total. The
    #    line items are LLM estimates; the total is the model's number, so
    #    proportional scaling keeps the LLM's relative split.
    items_sum = plan.budget.line_items_sum()
    total = plan.budget.total_usd
    if items_sum > 0 and total > 0 and _rel_diff(items_sum, total) > BUDGET_SUM_TOLERANCE:
        factor = total / items_sum
        for c in BUDGET_CATEGORIES:
            setattr(plan.budget, c, round(getattr(plan.budget, c) * factor, 2))
        # Push rounding residue into miscellaneous so the sum is exact.
        residue = round(total - plan.budget.line_items_sum(), 2)
        plan.budget.miscellaneous = max(round(plan.budget.miscellaneous + residue, 2), 0.0)
        fixes.append(f"Rescaled budget line items by x{factor:.2f} to match the total.")

    # 3. Renumber days 1..N.
    days = [d.day for d in plan.itinerary]
    if days != list(range(1, len(days) + 1)):
        for i, day in enumerate(plan.itinerary, start=1):
            day.day = i
        fixes.append("Renumbered itinerary days sequentially.")

    # 4. Sort stops chronologically (only when every time is parseable —
    #    otherwise there's no defined order to sort into).
    for day in plan.itinerary:
        starts = [to_minutes(s.start_time) for s in day.stops]
        if None not in starts and starts != sorted(starts):
            day.stops.sort(key=lambda s: to_minutes(s.start_time))
            fixes.append(f"Sorted day {day.day} stops chronologically.")

    return plan, fixes
