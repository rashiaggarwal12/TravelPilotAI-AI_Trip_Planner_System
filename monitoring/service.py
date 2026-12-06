"""Travel-ops workflow: save trips, run monitor passes, draft proposals,
and apply a person's decision.

    monitor pass ──detect──> alert (open) ──draft──> proposal (pending)
                     │                                 │
                     │ condition gone                  ├─ approve -> plan v+1, alert resolved
                     └──────> alert cleared            └─ reject  -> alert stays open

Nothing changes a saved plan except an approved proposal, and approval
refuses a proposal drafted against an older plan version.
"""

import os
from datetime import date
from typing import Callable, Dict, List, Optional

from exception.exceptionhandling import ConflictError, NotFoundError, TravelPlannerError
from logger.logging import get_logger
from models.trip_ops import (
    Alert,
    CreateTripRequest,
    DailyWeather,
    FxQuote,
    MonitorRunResult,
    Proposal,
    Trip,
)
from monitoring import store
from monitoring.notifier import Notifier
from monitoring.replanner import check_proposal, draft_proposal
from monitoring.signals import FxProvider, WeatherProvider
from monitoring.triggers import Detection, detect_currency, detect_weather
from utils.currency_backfill import backfill_currency
from utils.config_loader import load_config

logger = get_logger(__name__)

_SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}


def monitoring_config() -> Dict:
    """config.yaml's monitoring section; MONITORING_ENABLED (true/false)
    overrides `enabled`, so a deployment can switch the background
    monitor on without editing the file (docker-compose does)."""
    cfg = dict(load_config().get("monitoring", {}) or {})
    flag = os.getenv("MONITORING_ENABLED", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        cfg["enabled"] = True
    elif flag in ("0", "false", "no", "off"):
        cfg["enabled"] = False
    return cfg


def default_llm_factory():
    # Imported lazily: building a ChatGroq client needs GROQ_API_KEY,
    # which code-only paths (and tests) never touch.
    from utils.model_loader import ModelLoader
    from verification.patch import PlanPatch

    return ModelLoader("groq").load_llm("repair").with_structured_output(PlanPatch)


# -----------------------------
# Trips
# -----------------------------

def create_trip(request: CreateTripRequest, notifier: Optional[Notifier] = None,
                fx: Optional[FxProvider] = None) -> Trip:
    """Saves a trip. With an fx provider, a plan missing its currency block
    gets one (today's rate becomes the baseline currency alerts compare to)."""
    ts = store.now_iso()
    plan = backfill_currency(request.plan, fx) if fx is not None else request.plan
    trip = Trip(
        id=store.new_id(),
        start_date=request.start_date,
        plan=plan,
        verification=request.verification,
        created_at=ts,
        updated_at=ts,
    )
    store.save_trip(trip)
    (notifier or Notifier()).notify(
        "trip.created",
        f"Monitoring {trip.plan.trip_summary.destination} trip, {trip.start_date} to {trip.end_date}.",
        trip_id=trip.id,
    )
    return trip


def require_trip(trip_id: str) -> Trip:
    trip = store.get_trip(trip_id)
    if trip is None:
        raise NotFoundError(f"Trip {trip_id} not found", details={"trip_id": trip_id})
    return trip


def require_alert(alert_id: str) -> Alert:
    alert = store.get_alert(alert_id)
    if alert is None:
        raise NotFoundError(f"Alert {alert_id} not found", details={"alert_id": alert_id})
    return alert


def require_proposal(proposal_id: str) -> Proposal:
    proposal = store.get_proposal(proposal_id)
    if proposal is None:
        raise NotFoundError(f"Proposal {proposal_id} not found", details={"proposal_id": proposal_id})
    return proposal


# -----------------------------
# Proposals
# -----------------------------

def _supersede_pending(alert_id: Optional[str] = None, trip_id: Optional[str] = None, note: str = "") -> None:
    for p in store.list_proposals(trip_id=trip_id, alert_id=alert_id, status="pending"):
        p.status = "superseded"
        p.decided_at = store.now_iso()
        p.decision_note = note
        store.save_proposal(p)


def build_proposal(
    trip: Trip,
    alert: Alert,
    today: date,
    forecast: Optional[List[DailyWeather]] = None,
    quote: Optional[FxQuote] = None,
    allow_llm: bool = False,
    llm_factory: Optional[Callable] = None,
    thresholds: Optional[Dict] = None,
) -> Optional[Proposal]:
    draft = draft_proposal(trip, alert, today, forecast, llm_factory=llm_factory,
                           allow_llm=allow_llm, thresholds=thresholds)
    if draft is None:
        return None

    check = check_proposal(trip, alert, draft.plan, today, forecast=forecast, quote=quote, thresholds=thresholds)
    _supersede_pending(alert_id=alert.id, note="Replaced by a newer proposal.")
    proposal = Proposal(
        id=store.new_id(),
        trip_id=trip.id,
        alert_id=alert.id,
        strategy=draft.strategy,
        summary=draft.summary,
        changes=draft.changes,
        base_plan_version=trip.plan_version,
        proposed_plan=draft.plan,
        check=check,
        created_at=store.now_iso(),
    )
    store.save_proposal(proposal)
    return proposal


def propose_for_alert(
    alert_id: str,
    weather: WeatherProvider,
    fx: Optional[FxProvider] = None,
    today: Optional[date] = None,
    allow_llm: bool = True,
    llm_factory: Optional[Callable] = None,
    notifier: Optional[Notifier] = None,
) -> Proposal:
    """On-demand drafting (API button), LLM allowed. Uses fresh signals."""
    alert = require_alert(alert_id)
    if alert.status != "open":
        raise ConflictError(f"Alert {alert_id} is {alert.status}; only open alerts get proposals.")
    trip = require_trip(alert.trip_id)
    today = today or date.today()
    thresholds = monitoring_config().get("thresholds")

    forecast = weather.daily_forecast(trip.plan.trip_summary.destination) if alert.kind == "weather" else None
    quote = fx.quote(alert.evidence["currency_code"]) if (alert.kind == "currency" and fx) else None

    proposal = build_proposal(trip, alert, today, forecast, quote, allow_llm=allow_llm,
                              llm_factory=llm_factory or default_llm_factory, thresholds=thresholds)
    if proposal is None:
        raise ConflictError("No re-plan strategy applies to this alert.", details={"alert_id": alert_id})
    _notify_proposal(notifier or Notifier(), trip, alert, proposal)
    return proposal


def _notify_proposal(notifier: Notifier, trip: Trip, alert: Alert, proposal: Proposal) -> None:
    verdict = "passes all checks" if proposal.check.passed else "needs a careful look (did not pass every check)"
    notifier.notify(
        "proposal.ready",
        f"Proposed fix for '{alert.title}': {proposal.summary} It {verdict}. Approve or reject it.",
        trip_id=trip.id,
        payload={"alert_id": alert.id, "proposal_id": proposal.id, "passed": proposal.check.passed},
    )


def approve_proposal(proposal_id: str, note: Optional[str] = None, notifier: Optional[Notifier] = None) -> Trip:
    proposal = require_proposal(proposal_id)
    if proposal.status != "pending":
        raise ConflictError(f"Proposal {proposal_id} is {proposal.status}.")
    trip = require_trip(proposal.trip_id)
    if trip.plan_version != proposal.base_plan_version:
        proposal.status = "superseded"
        proposal.decided_at = store.now_iso()
        proposal.decision_note = "Trip plan changed since this proposal was drafted."
        store.save_proposal(proposal)
        raise ConflictError(
            "The trip changed after this proposal was drafted; request a new one.",
            details={"trip_version": trip.plan_version, "proposal_base_version": proposal.base_plan_version},
        )

    ts = store.now_iso()
    trip.plan = proposal.proposed_plan
    trip.plan_version += 1
    trip.updated_at = ts
    store.save_trip(trip)

    proposal.status = "approved"
    proposal.decided_at = ts
    proposal.decision_note = note
    store.save_proposal(proposal)

    alert = store.get_alert(proposal.alert_id)
    if alert is not None:
        alert.status = "resolved"
        alert.updated_at = ts
        store.save_alert(alert)

    # Other drafts were made against the old plan.
    _supersede_pending(trip_id=trip.id, note="Trip plan changed (another proposal was approved).")

    (notifier or Notifier()).notify(
        "proposal.approved",
        f"Applied: {proposal.summary} Trip plan is now version {trip.plan_version}.",
        trip_id=trip.id,
        payload={"proposal_id": proposal.id, "alert_id": proposal.alert_id},
    )
    return trip


def reject_proposal(proposal_id: str, note: Optional[str] = None, notifier: Optional[Notifier] = None) -> Proposal:
    proposal = require_proposal(proposal_id)
    if proposal.status != "pending":
        raise ConflictError(f"Proposal {proposal_id} is {proposal.status}.")
    proposal.status = "rejected"
    proposal.decided_at = store.now_iso()
    proposal.decision_note = note
    store.save_proposal(proposal)
    (notifier or Notifier()).notify(
        "proposal.rejected", f"Rejected: {proposal.summary}", trip_id=proposal.trip_id,
        payload={"proposal_id": proposal.id, "alert_id": proposal.alert_id},
    )
    return proposal


def dismiss_alert(alert_id: str, note: Optional[str] = None, notifier: Optional[Notifier] = None) -> Alert:
    alert = require_alert(alert_id)
    if alert.status != "open":
        raise ConflictError(f"Alert {alert_id} is {alert.status}.")
    alert.status = "dismissed"
    alert.updated_at = store.now_iso()
    if note:
        alert.evidence = {**alert.evidence, "dismiss_note": note}
    store.save_alert(alert)
    _supersede_pending(alert_id=alert.id, note="Alert dismissed.")
    (notifier or Notifier()).notify("alert.dismissed", f"Dismissed: {alert.title}", trip_id=alert.trip_id,
                                    payload={"alert_id": alert.id})
    return alert


# -----------------------------
# Monitor pass
# -----------------------------

def _new_alert(trip: Trip, d: Detection) -> Alert:
    ts = store.now_iso()
    return Alert(
        id=store.new_id(), trip_id=trip.id, kind=d.kind, severity=d.severity, title=d.title,
        message=d.message, fingerprint=d.fingerprint, affected_days=d.affected_days,
        affected_stops=d.affected_stops, evidence=d.evidence, plan_version=trip.plan_version,
        created_at=ts, updated_at=ts,
    )


def check_trip(
    trip: Trip,
    today: date,
    forecast: Optional[List[DailyWeather]],
    quote: Optional[FxQuote],
    result: MonitorRunResult,
    notifier: Notifier,
    auto_propose: bool = True,
    thresholds: Optional[Dict] = None,
) -> None:
    """One trip, one set of observations. forecast/quote of None means the
    signal could not be fetched: its alerts are left as they are, neither
    raised nor cleared, rather than guessed at."""
    detections: List[Detection] = []
    if forecast is not None:
        detections += detect_weather(trip, forecast, today, thresholds)
    if quote is not None:
        detections += detect_currency(trip, quote, thresholds)
    found = {d.fingerprint: d for d in detections}

    alerts = store.list_alerts(trip_id=trip.id)
    open_by_fp = {a.fingerprint: a for a in alerts if a.status == "open"}
    # A person dismissed this condition for the current plan: respect that
    # unless it gets worse.
    dismissed = {a.fingerprint: a for a in alerts if a.status == "dismissed" and a.plan_version == trip.plan_version}

    for fp, d in found.items():
        existing = open_by_fp.get(fp)
        if existing is not None:
            escalated = _SEVERITY_RANK[d.severity] > _SEVERITY_RANK[existing.severity]
            changed = (escalated or d.severity != existing.severity or d.affected_stops != existing.affected_stops
                       or d.title != existing.title or existing.plan_version != trip.plan_version)
            if changed:
                existing.severity, existing.title, existing.message = d.severity, d.title, d.message
                existing.affected_days, existing.affected_stops = d.affected_days, d.affected_stops
                existing.evidence, existing.plan_version = d.evidence, trip.plan_version
                existing.updated_at = store.now_iso()
                store.save_alert(existing)
                result.alerts_updated.append(existing.id)
                if escalated:
                    notifier.notify("alert.escalated", f"Worse: {d.title}", trip_id=trip.id,
                                    payload={"alert_id": existing.id, "severity": d.severity})
            continue

        prior = dismissed.get(fp)
        if prior is not None and _SEVERITY_RANK[d.severity] <= _SEVERITY_RANK[prior.severity]:
            continue

        alert = store.save_alert(_new_alert(trip, d))
        result.alerts_created.append(alert.id)
        notifier.notify(
            f"alert.{d.severity}", d.message, trip_id=trip.id,
            payload={"alert_id": alert.id, "kind": d.kind, "title": d.title},
        )
        if auto_propose:
            proposal = build_proposal(trip, alert, today, forecast, quote, allow_llm=False, thresholds=thresholds)
            if proposal is not None:
                result.proposals_created.append(proposal.id)
                _notify_proposal(notifier, trip, alert, proposal)

    for fp, alert in open_by_fp.items():
        if fp in found:
            continue
        observed = (alert.kind == "weather" and forecast is not None) or (alert.kind == "currency" and quote is not None)
        if not observed:
            continue
        alert.status = "cleared"
        alert.updated_at = store.now_iso()
        store.save_alert(alert)
        _supersede_pending(alert_id=alert.id, note="Alert cleared: the condition is gone.")
        result.alerts_cleared.append(alert.id)
        notifier.notify("alert.cleared", f"No longer an issue: {alert.title}", trip_id=trip.id,
                        payload={"alert_id": alert.id})


def run_monitor(
    weather: WeatherProvider,
    fx: Optional[FxProvider],
    today: Optional[date] = None,
    notifier: Optional[Notifier] = None,
    auto_propose: Optional[bool] = None,
) -> MonitorRunResult:
    cfg = monitoring_config()
    today = today or date.today()
    notifier = notifier or Notifier()
    auto_propose = cfg.get("auto_propose", True) if auto_propose is None else auto_propose
    thresholds = cfg.get("thresholds")
    result = MonitorRunResult(run_at=store.now_iso())

    forecasts: Dict[str, Optional[List[DailyWeather]]] = {}
    for trip in store.list_trips(status="active"):
        if trip.end_date < today:
            trip.status = "completed"
            trip.updated_at = store.now_iso()
            store.save_trip(trip)
            _supersede_pending(trip_id=trip.id, note="Trip completed.")
            continue

        destination = trip.plan.trip_summary.destination
        if destination not in forecasts:
            try:
                forecasts[destination] = weather.daily_forecast(destination)
            except TravelPlannerError as e:
                forecasts[destination] = None
                result.errors.append(f"weather {destination}: {e.message}")

        quote = None
        currency = trip.plan.currency
        if fx is not None and currency is not None and currency.currency_code.upper() != "USD":
            try:
                quote = fx.quote(currency.currency_code)
            except TravelPlannerError as e:
                result.errors.append(f"fx {currency.currency_code}: {e.message}")

        try:
            check_trip(trip, today, forecasts[destination], quote, result, notifier,
                       auto_propose=auto_propose, thresholds=thresholds)
        except Exception as e:  # one bad trip must not stop the pass
            logger.exception("Monitor failed for trip %s", trip.id)
            result.errors.append(f"trip {trip.id}: {e}")
        result.trips_checked += 1

    logger.info(
        "Monitor pass: %d trip(s), %d new alert(s), %d updated, %d cleared, %d proposal(s), %d error(s)",
        result.trips_checked, len(result.alerts_created), len(result.alerts_updated),
        len(result.alerts_cleared), len(result.proposals_created), len(result.errors),
    )
    return result
