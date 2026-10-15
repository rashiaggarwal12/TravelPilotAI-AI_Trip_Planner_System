"""Section-level repair: send the LLM only the parts of the plan that
failed verification and merge back the replacements it returns.

Sending the whole plan made the repair prompt grow with trip length (a
5-day plan was ~10k tokens, over Groq's free-tier per-request ceiling),
cost output tokens to re-emit unchanged sections, and let the model
"fix" parts that were already correct.
"""

import json
from typing import List, Optional, Set

from pydantic import BaseModel, Field

from models.travel_response import (
    Attraction,
    BudgetBreakdown,
    DayPlan,
    Hotel,
    Restaurant,
    TravelResponse,
    TripSummary,
)
from models.verification import VerificationReport

# Checks whose fix can touch every day, so the whole itinerary is sent.
_WHOLE_ITINERARY_CHECKS = {
    "structure.itinerary_length",
    "structure.day_numbering",
    "budget.daily_costs_within_total",
}


class PlanPatch(BaseModel):
    """Replacement sections for a trip plan. Leave a field null when that
    section needs no change.
    """

    trip_summary: Optional[TripSummary] = None
    budget: Optional[BudgetBreakdown] = None
    hotels: Optional[List[Hotel]] = None
    restaurants: Optional[List[Restaurant]] = None
    attractions: Optional[List[Attraction]] = None
    days: Optional[List[DayPlan]] = Field(
        None, description="Complete replacement days (all stops), matched by day number. May add missing days."
    )


class RepairScope(BaseModel):
    sections: Set[str] = set()
    day_numbers: Set[int] = set()


def repair_scope(plan: TravelResponse, report: VerificationReport) -> RepairScope:
    scope = RepairScope()
    all_days = {d.day for d in plan.itinerary}

    for v in report.errors:
        path = v.path or ""
        if v.check in _WHOLE_ITINERARY_CHECKS or path == "itinerary":
            scope.day_numbers |= all_days
            scope.sections.add("days")
        elif path.startswith("itinerary["):
            index = int(path[len("itinerary["):path.index("]")])
            if index < len(plan.itinerary):
                scope.day_numbers.add(plan.itinerary[index].day)
            scope.sections.add("days")
        elif path.split(".")[0] in ("budget", "trip_summary", "hotels", "restaurants", "attractions"):
            scope.sections.add(path.split(".")[0])
        else:
            # Unknown location: give the model the itinerary, the usual culprit.
            scope.day_numbers |= all_days
            scope.sections.add("days")

    if "hotels" in scope.sections:
        scope.sections.add("budget")  # hotel affordability is judged against it
    return scope


def plan_excerpt(plan: TravelResponse, scope: RepairScope) -> str:
    """Compact JSON of the sections in scope, plus the trip summary and
    budget as read-only context.
    """
    data = {"trip_summary": plan.trip_summary.model_dump(), "budget": plan.budget.model_dump()}
    for section in ("hotels", "restaurants", "attractions"):
        if section in scope.sections:
            data[section] = [item.model_dump() for item in getattr(plan, section)]
    if "days" in scope.sections:
        data["days"] = [d.model_dump() for d in plan.itinerary if d.day in scope.day_numbers]
        if len(scope.day_numbers) < len(plan.itinerary):
            data["other_days_cost_usd"] = {
                d.day: d.estimated_cost_usd for d in plan.itinerary if d.day not in scope.day_numbers
            }
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def apply_patch(plan: TravelResponse, patch: PlanPatch) -> TravelResponse:
    plan = plan.model_copy(deep=True)

    for section in ("trip_summary", "budget", "hotels", "restaurants", "attractions"):
        value = getattr(patch, section)
        if value is not None:
            setattr(plan, section, value)

    if patch.days:
        by_number = {d.day: d for d in plan.itinerary}
        for day in patch.days:
            by_number[day.day] = day
        plan.itinerary = [by_number[n] for n in sorted(by_number)]

    return plan
