"""Turn an alert into a proposed plan change, checked before anyone sees it.

Code first, LLM second, same as the verify-repair loop:
  * weather: swap the disrupted day with a dry day that has no outdoor
    stops (a pure reorder, so nothing new can be wrong with it); only if
    no such day exists, ask the repair model for a patch to just the
    affected day plus the dry days it may move things to.
  * currency: re-price the plan's local spending at the current rate.
    One correct answer, so no LLM.

Every proposal is then put through the plan verifier and the detector
that raised the alert, so a proposal is marked passed only if it adds no
verification errors and the disruption is actually gone.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, List, Optional

from logger.logging import get_logger
from models.travel_response import TravelResponse
from models.trip_ops import Alert, DailyWeather, FxQuote, ProposalCheck, Trip
from prompt_library.ops_prompts import WEATHER_REPLAN_PROMPT
from utils.structured_recovery import invoke_structured
from verification.checks import VerificationContext
from verification.patch import PlanPatch, RepairScope, apply_patch, plan_excerpt
from verification.verifier import predict_total_for_plan, verify
from monitoring.triggers import (
    detect_currency,
    detect_weather,
    is_outdoor,
    weather_hazards,
    DEFAULT_THRESHOLDS,
)

logger = get_logger(__name__)


@dataclass
class Draft:
    strategy: str  # "deterministic" | "llm"
    summary: str
    plan: TravelResponse
    changes: List[str] = field(default_factory=list)


# -----------------------------
# Weather
# -----------------------------

def _safe_days(trip: Trip, forecast: List[DailyWeather], today: date, thresholds: Dict, exclude: int) -> List[int]:
    """Trip days still ahead whose forecast is known and benign."""
    by_date = {w.date: w for w in forecast}
    safe = []
    for day in trip.plan.itinerary:
        d = trip.date_of_day(day.day)
        w = by_date.get(d)
        if day.day != exclude and d >= today and w is not None and not weather_hazards(w, thresholds):
            safe.append(day.day)
    return safe


def weather_swap(trip: Trip, alert: Alert, forecast: List[DailyWeather], today: date,
                 thresholds: Optional[Dict] = None) -> Optional[Draft]:
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    target = alert.affected_days[0]
    days = {d.day: d for d in trip.plan.itinerary}
    bad = days.get(target)
    if bad is None:
        return None

    def movable(day_plan) -> bool:
        # Arrival/departure days are anchored by their transfers.
        return not any(s.category == "transit" for s in day_plan.stops)

    if not movable(bad):
        return None

    candidates = [
        n for n in _safe_days(trip, forecast, today, t, exclude=target)
        if movable(days[n]) and not any(is_outdoor(s) for s in days[n].stops)
    ]
    if not candidates:
        return None
    swap_with = min(candidates, key=lambda n: abs(n - target))  # least disruptive

    plan = trip.plan.model_copy(deep=True)
    a = next(d for d in plan.itinerary if d.day == target)
    b = next(d for d in plan.itinerary if d.day == swap_with)
    for attr in ("theme", "stops", "estimated_cost_usd"):
        va, vb = getattr(a, attr), getattr(b, attr)
        setattr(a, attr, vb)
        setattr(b, attr, va)

    date_a, date_b = trip.date_of_day(target), trip.date_of_day(swap_with)
    return Draft(
        strategy="deterministic",
        summary=f"Swap day {target} and day {swap_with} so the outdoor plans land on a dry day.",
        plan=plan,
        changes=[
            f"Day {target} ({date_a:%a %d %b}) now: {b.theme or 'indoor plans'} (was day {swap_with}).",
            f"Day {swap_with} ({date_b:%a %d %b}) now: {a.theme or 'outdoor plans'} (was day {target}).",
        ],
    )


def _forecast_lines(trip: Trip, forecast: List[DailyWeather], thresholds: Dict) -> str:
    by_date = {w.date: w for w in forecast}
    lines = []
    for day in trip.plan.itinerary:
        d = trip.date_of_day(day.day)
        w = by_date.get(d)
        if w is None:
            lines.append(f"- Day {day.day} ({d}): no forecast yet")
            continue
        hazards = weather_hazards(w, thresholds)
        status = ("HAZARD: " + ", ".join(hazards)) if hazards else "fine"
        lines.append(
            f"- Day {day.day} ({d}): {status}; rain {w.precipitation_probability_pct or 0:.0f}% / "
            f"{w.precipitation_mm or 0:.0f} mm, max {w.temp_max_c if w.temp_max_c is not None else '?'}°C"
        )
    return "\n".join(lines)


def weather_llm_patch(trip: Trip, alert: Alert, forecast: List[DailyWeather], today: date,
                      llm, thresholds: Optional[Dict] = None) -> Draft:
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    target = alert.affected_days[0]
    safe = _safe_days(trip, forecast, today, t, exclude=target)
    scope = RepairScope(sections={"days"}, day_numbers={target, *safe})

    at_risk = "\n".join(f"- stop {s.stop_index}: {s.title} at {s.location}" for s in alert.affected_stops)
    prompt = WEATHER_REPLAN_PROMPT.format(
        destination=trip.plan.trip_summary.destination,
        day=target,
        hazard=alert.title,
        at_risk=at_risk,
        safe_days=", ".join(f"day {n}" for n in safe) or "none",
        forecast=_forecast_lines(trip, forecast, t),
        plan_json=plan_excerpt(trip.plan, scope),
    )
    patch = invoke_structured(llm, prompt, PlanPatch)
    changed = sorted(d.day for d in (patch.days or []))
    return Draft(
        strategy="llm",
        summary=f"Re-plan day {target} around the forecast" + (
            f" (changes days {', '.join(map(str, changed))})." if changed else "."),
        plan=apply_patch(trip.plan, patch),
        changes=[f"Day {n} re-planned." for n in changed],
    )


# -----------------------------
# Currency
# -----------------------------

def currency_reprice(trip: Trip, alert: Alert) -> Draft:
    planned = alert.evidence["planned_rate"]
    current = alert.evidence["current_rate"]
    factor = planned / current

    plan = trip.plan.model_copy(deep=True)

    def r(x):
        return round(x * factor, 2)

    for day in plan.itinerary:
        day.estimated_cost_usd = r(day.estimated_cost_usd)
        for s in day.stops:
            s.cost_usd = r(s.cost_usd)
    for h in plan.hotels:
        h.price_per_night_usd = r(h.price_per_night_usd)
    for rest in plan.restaurants:
        rest.approx_cost_per_person_usd = r(rest.approx_cost_per_person_usd)
    for a in plan.attractions:
        if a.entry_fee_usd is not None:
            a.entry_fee_usd = r(a.entry_fee_usd)
    for act in plan.activities:
        act.cost_usd = r(act.cost_usd)

    b = plan.budget
    old_total = b.total_usd
    for c in ("accommodation", "food", "transportation", "attractions", "shopping", "miscellaneous"):
        setattr(b, c, r(getattr(b, c)))
    # Scale the stated total, not the line-item sum: a plan whose items
    # don't add up must keep the same gap, so the change shown here matches
    # the alert's repriced total.
    b.total_usd = r(old_total)
    plan.trip_summary.total_budget_usd = b.total_usd
    plan.currency.usd_to_local_rate = current

    code = alert.evidence["currency_code"]
    return Draft(
        strategy="deterministic",
        summary=f"Re-price the plan at today's rate (1 USD = {current:g} {code}).",
        plan=plan,
        changes=[
            f"Total budget ${old_total:,.0f} -> ${b.total_usd:,.0f} (+{(factor - 1) * 100:.1f}%).",
            "All USD costs (stops, days, hotels, restaurants, activities) scaled by the same factor; "
            "local-currency prices are unchanged.",
        ],
    )


# -----------------------------
# Gate
# -----------------------------

def check_proposal(trip: Trip, alert: Alert, proposed: TravelResponse, today: date,
                   forecast: Optional[List[DailyWeather]] = None, quote: Optional[FxQuote] = None,
                   thresholds: Optional[Dict] = None) -> ProposalCheck:
    if alert.kind == "currency":
        # The regressor predicts in the USD of its training data, so a
        # re-priced total is expected to drift from it; skip that check.
        ctx_before = ctx_after = VerificationContext()
    else:
        ctx_before = VerificationContext(predicted_total_usd=predict_total_for_plan(trip.plan))
        ctx_after = VerificationContext(predicted_total_usd=predict_total_for_plan(proposed))

    before = verify(trip.plan, ctx_before)
    after = verify(proposed, ctx_after)
    before_checks = {v.check for v in before.errors}
    new_checks = sorted({v.check for v in after.errors} - before_checks)

    candidate = trip.model_copy(update={"plan": proposed})
    if alert.kind == "weather":
        still = detect_weather(candidate, forecast or [], today, thresholds)
    else:
        if quote is None:
            quote = FxQuote(currency_code=alert.evidence["currency_code"],
                            usd_to_local_rate=alert.evidence["current_rate"])
        still = detect_currency(candidate, quote, thresholds)
    resolves = not any(d.fingerprint == alert.fingerprint for d in still)

    return ProposalCheck(
        verification_errors_before=len(before.errors),
        verification_errors_after=len(after.errors),
        new_error_checks=new_checks,
        resolves_alert=resolves,
        passed=resolves and not new_checks and len(after.errors) <= len(before.errors),
    )


def draft_proposal(trip: Trip, alert: Alert, today: date, forecast: Optional[List[DailyWeather]] = None,
                   llm_factory: Optional[Callable[[], object]] = None, allow_llm: bool = True,
                   thresholds: Optional[Dict] = None) -> Optional[Draft]:
    """Best available draft for the alert, or None when no strategy applies
    (e.g. no dry day to swap with and LLM re-planning disabled)."""
    if alert.kind == "currency":
        return currency_reprice(trip, alert)

    draft = weather_swap(trip, alert, forecast or [], today, thresholds)
    if draft is not None:
        return draft
    if not allow_llm or llm_factory is None:
        return None
    return weather_llm_patch(trip, alert, forecast or [], today, llm_factory(), thresholds)
