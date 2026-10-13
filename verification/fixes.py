"""Deterministic repairs for violations that have exactly one correct fix.

Running these before asking the LLM to repair saves tokens and is more
reliable: no model is needed to sort a list or rescale numbers to a known
total. Anything requiring judgment (rescheduling overlapping stops, adding
a missing day) is left for the LLM repair step.
"""

from typing import List, Optional, Tuple

from models.travel_response import BUDGET_CATEGORIES, TravelResponse
from verification.checks import BUDGET_SUM_TOLERANCE, _rel_diff, to_minutes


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
