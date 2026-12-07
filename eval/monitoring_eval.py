"""Replay eval for travel-ops monitoring. Offline: no network, no LLM.

Runs the real monitor (monitoring.service.check_trip) over the 18 plans
the multi-agent pipeline generated in the verification eval, feeding it
recorded forecast and exchange-rate scenarios, and scores it against hand
labels (eval/data/outdoor_stop_labels.json) rather than against its own
rules:

1. Exposure classifier: precision/recall of "is this stop weather-exposed"
   vs. the labels, next to a category-only baseline.
2. Weather detection: rain is replayed on each plan day in turn; a day
   should alert iff it has a labeled-exposed stop. Day-level precision/recall.
3. Alert lifecycle per incident, over four ticks (rain, same rain, storm,
   clear): alerts per incident (target 1.0), escalations caught, clears.
4. Re-planning: share of alerts that got a code-only proposal (no LLM call
   needed), share of those passing the gate (no new verification errors
   and the disruption gone), and whether approving actually removes the
   alert on the next run.
5. Currency: alert decisions at -3% / +3% / +6% / +12% cost changes and
   the re-pricing proposal pass rate.

    python -m eval.monitoring_eval

With --llm it also sends every incident that got no code-only proposal
through the real LLM re-planner (Groq) and scores those proposals with
the same gate. Results are stored per incident, so the run resumes where
it stopped; a rate-limit failure is deferred, never scored.

    python -m eval.monitoring_eval --llm
"""

import argparse
import csv
import json
import os
import sqlite3
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

from eval.storage import DB_PATH as EVAL_DB_PATH
from eval.storage import get_connection, save_eval_run
from models.travel_response import TravelResponse
from models.trip_ops import DailyWeather, FxQuote, MonitorRunResult, Trip
from monitoring import service, store
from monitoring.notifier import Notifier
from monitoring.signals import RecordedFxProvider
from monitoring.triggers import NON_OUTDOOR_CATEGORIES, is_outdoor
from utils.currency_backfill import COUNTRY_CURRENCIES, backfill_currency

LABELS_PATH = Path(__file__).resolve().parent / "data" / "outdoor_stop_labels.json"
HELDOUT_PATH = Path(__file__).resolve().parent / "data" / "heldout_labels.csv"
TODAY = date(2027, 1, 1)
START = TODAY + timedelta(days=3)


def load_plans() -> Dict[int, TravelResponse]:
    conn = sqlite3.connect(EVAL_DB_PATH)
    rows = conn.execute(
        "SELECT id, response_json FROM verification_eval_items WHERE response_json IS NOT NULL ORDER BY id"
    ).fetchall()
    conn.close()
    return {pid: TravelResponse.model_validate_json(r) for pid, r in rows}


def _prf(tp: int, fp: int, fn: int) -> Dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else None
    rnd = lambda x: round(x, 3) if x is not None else None  # noqa: E731
    return {"precision": rnd(p), "recall": rnd(r), "f1": rnd(f1), "tp": tp, "fp": fp, "fn": fn}


def _weather(d: date, kind: str) -> DailyWeather:
    if kind == "rain":
        return DailyWeather(date=d, precipitation_probability_pct=85, precipitation_mm=12, temp_max_c=24,
                            temp_min_c=18, wind_max_kmh=20, weather_code=63)
    if kind == "storm":
        return DailyWeather(date=d, precipitation_probability_pct=95, precipitation_mm=35, temp_max_c=24,
                            temp_min_c=18, wind_max_kmh=45, weather_code=95)
    return DailyWeather(date=d, precipitation_probability_pct=5, precipitation_mm=0, temp_max_c=24,
                        temp_min_c=16, wind_max_kmh=10, weather_code=1)


def _forecast(n_days: int, bad_day: int = None, kind: str = "rain") -> List[DailyWeather]:
    return [_weather(START + timedelta(days=i), kind if i + 1 == bad_day else "fine") for i in range(n_days)]


def _tick(trip: Trip, forecast=None, quote=None) -> MonitorRunResult:
    result = MonitorRunResult(run_at=store.now_iso())
    service.check_trip(store.get_trip(trip.id), TODAY, forecast, quote, result, Notifier(""),
                       auto_propose=True, thresholds=None)
    return result


def _fresh_trip(plan: TravelResponse) -> Trip:
    ts = store.now_iso()
    return store.save_trip(Trip(id=store.new_id(), start_date=START, plan=plan, created_at=ts, updated_at=ts))


# -----------------------------
# 1. Classifier
# -----------------------------

def eval_classifier(plans: Dict[int, TravelResponse], labels: Dict[str, bool]) -> Dict:
    ours = {"tp": 0, "fp": 0, "fn": 0}
    base = {"tp": 0, "fp": 0, "fn": 0}
    misses = []
    for key, truth in labels.items():
        pid, day, idx = (int(x) for x in key.split("."))
        stop = next(d for d in plans[pid].itinerary if d.day == day).stops[idx]
        for counts, pred in ((ours, is_outdoor(stop)), (base, stop.category in ("sightseeing", "activity"))):
            if pred and truth:
                counts["tp"] += 1
            elif pred and not truth:
                counts["fp"] += 1
            elif truth and not pred:
                counts["fn"] += 1
        if is_outdoor(stop) != truth:
            misses.append(f"{'FN' if truth else 'FP'}: {stop.title} @ {stop.location}")
    return {
        "n_labeled_stops": len(labels),
        "n_exposed": sum(labels.values()),
        "keyword_classifier": _prf(**ours),
        "category_only_baseline": _prf(**base),
        "errors": misses,
    }


def _stop(plans, key):
    pid, day, idx = (int(x) for x in key.split("."))
    return next(d for d in plans[pid].itinerary if d.day == day).stops[idx]


def eval_heldout(plans: Dict[int, TravelResponse], labels: Dict[str, bool]) -> Dict:
    """Blind labels from a second person (eval/data/heldout_labels.csv,
    made by eval.make_heldout_sheet). Reports agreement with the original
    labels and the classifier scored on the held-out labels only; the rest
    of the original labels form the tuning set."""
    if not HELDOUT_PATH.exists():
        return {"status": "no sheet; run python -m eval.make_heldout_sheet"}
    with HELDOUT_PATH.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["outdoor"].strip().lower()[:1] in ("y", "n")]
    if not rows:
        return {"status": "sheet not labeled yet"}

    theirs = {r["id"]: r["outdoor"].strip().lower().startswith("y") for r in rows}
    both = [k for k in theirs if k in labels]
    agree = sum(theirs[k] == labels[k] for k in both)
    n = len(both)
    p_o = agree / n
    p_yes = (sum(theirs[k] for k in both) / n) * (sum(labels[k] for k in both) / n)
    p_no = (1 - sum(theirs[k] for k in both) / n) * (1 - sum(labels[k] for k in both) / n)
    kappa = (p_o - (p_yes + p_no)) / (1 - (p_yes + p_no)) if p_yes + p_no < 1 else None

    def score(keys, truth):
        c = {"tp": 0, "fp": 0, "fn": 0}
        for k in keys:
            pred = is_outdoor(_stop(plans, k))
            if pred and truth[k]:
                c["tp"] += 1
            elif pred:
                c["fp"] += 1
            elif truth[k]:
                c["fn"] += 1
        return _prf(**c)

    tuning = [k for k in labels if k not in theirs]
    return {
        "n_heldout_labeled": len(theirs),
        "agreement_with_original_labels_pct": round(100 * p_o, 1),
        "cohens_kappa": round(kappa, 3) if kappa is not None else None,
        "disagreements": [f"{k}: {_stop(plans, k).title} @ {_stop(plans, k).location} "
                          f"(original={labels[k]}, heldout={theirs[k]})" for k in both if theirs[k] != labels[k]],
        "classifier_on_heldout": score(list(theirs), theirs),
        "classifier_on_tuning_set": score(tuning, labels),
        "n_tuning": len(tuning),
    }


# -----------------------------
# 2-4. Weather replay
# -----------------------------

def _day_exposed(pid: int, day_plan, labels: Dict[str, bool]) -> bool:
    for i, s in enumerate(day_plan.stops):
        if s.category in NON_OUTDOOR_CATEGORIES:
            continue
        if labels.get(f"{pid}.{day_plan.day}.{i}"):
            return True
    return False


def eval_weather(plans: Dict[int, TravelResponse], labels: Dict[str, bool]) -> Dict:
    det = {"tp": 0, "fp": 0, "fn": 0}
    incidents = alerts_raised = duplicate_alerts = escalations = cleared = 0
    proposals = passed = approved_resolved = approvals = 0
    tn = 0
    by_strategy = {"day_swap": 0, "stop_exchange": 0}
    failed_checks = []

    for pid, plan in plans.items():
        n = len(plan.itinerary)
        for day_plan in plan.itinerary:
            truth = _day_exposed(pid, day_plan, labels)

            # Lifecycle branch: rain -> same rain -> storm -> clear.
            trip = _fresh_trip(plan)
            t1 = _tick(trip, _forecast(n, day_plan.day, "rain"))
            raised = bool(t1.alerts_created)
            if raised and truth:
                det["tp"] += 1
            elif raised:
                det["fp"] += 1
            elif truth:
                det["fn"] += 1
            else:
                tn += 1
            if not raised:
                continue

            incidents += 1
            t2 = _tick(trip, _forecast(n, day_plan.day, "rain"))
            t3 = _tick(trip, _forecast(n, day_plan.day, "storm"))
            t4 = _tick(trip, _forecast(n))
            alerts_raised += len(t1.alerts_created) + len(t2.alerts_created) + len(t3.alerts_created)
            duplicate_alerts += len(t2.alerts_created) + len(t3.alerts_created)
            escalations += int(bool(t3.alerts_updated))
            cleared += int(bool(t4.alerts_cleared))

            if t1.proposals_created:
                proposals += 1
                proposal = store.get_proposal(t1.proposals_created[0])
                passed += int(proposal.check.passed)
                by_strategy["day_swap" if proposal.summary.startswith("Swap") else "stop_exchange"] += 1
                if not proposal.check.passed:
                    failed_checks.append({"plan": pid, "day": day_plan.day, "summary": proposal.summary,
                                          "resolves": proposal.check.resolves_alert,
                                          "new_errors": proposal.check.new_error_checks})

                # Approval branch: approve on a fresh copy, then replay
                # the same rain. A real fix means no alert for that date.
                trip_b = _fresh_trip(plan)
                b1 = _tick(trip_b, _forecast(n, day_plan.day, "rain"))
                if b1.proposals_created:
                    approvals += 1
                    service.approve_proposal(b1.proposals_created[0], notifier=Notifier(""))
                    b2 = _tick(trip_b, _forecast(n, day_plan.day, "rain"))
                    day_date = (START + timedelta(days=day_plan.day - 1)).isoformat()
                    still = [a for a in store.list_alerts(trip_id=trip_b.id, status="open")
                             if a.fingerprint == f"weather:{day_date}"]
                    approved_resolved += int(not still and not b2.alerts_created)

    pct = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    return {
        "n_plan_days": sum(len(p.itinerary) for p in plans.values()),
        "day_level_detection": {**_prf(**det), "tn": tn},
        "incidents": incidents,
        "alerts_per_incident": round(alerts_raised / incidents, 3) if incidents else None,
        "duplicate_alerts": duplicate_alerts,
        "escalation_caught_pct": pct(escalations, incidents),
        "cleared_when_forecast_improved_pct": pct(cleared, incidents),
        "code_only_proposal_coverage_pct": pct(proposals, incidents),
        "code_only_proposal_pass_rate_pct": pct(passed, proposals),
        "code_only_proposals_by_strategy": by_strategy,
        "failed_code_only_proposals": failed_checks,
        "llm_replans_needed": incidents - proposals,
        "approved_proposals_resolving_alert_pct": pct(approved_resolved, approvals),
    }


# -----------------------------
# 5. Currency replay
# -----------------------------

CURRENCY_CASES = {-3.0: False, 3.0: False, 6.0: True, 12.0: True}  # cost change % -> should alert


# Plans are priced the way trip saving does it (utils.currency_backfill):
# a missing currency block is filled in and the rate set to "today's". The
# baseline rate is arbitrary offline; only the replayed percentage moves
# matter.
_BASELINE_FX = RecordedFxProvider({code: 100.0 for code, _ in COUNTRY_CURRENCIES.values()})


def eval_currency(plans: Dict[int, TravelResponse]) -> Dict:
    correct = total = proposals = passed = 0
    with_currency_before = sum(1 for p in plans.values() if p.currency and p.currency.usd_to_local_rate)
    for plan in plans.values():
        plan = backfill_currency(plan, _BASELINE_FX)
        cur = plan.currency
        if cur is None or not cur.usd_to_local_rate or cur.currency_code.upper() == "USD":
            continue
        for change_pct, should_alert in CURRENCY_CASES.items():
            trip = _fresh_trip(plan)
            quote = FxQuote(currency_code=cur.currency_code,
                            usd_to_local_rate=cur.usd_to_local_rate / (1 + change_pct / 100))
            result = _tick(trip, forecast=None, quote=quote)
            total += 1
            correct += int(bool(result.alerts_created) == should_alert)
            for pid in result.proposals_created:
                proposals += 1
                passed += int(store.get_proposal(pid).check.passed)
    return {
        "plans_with_currency_as_generated": with_currency_before,
        "plans_with_currency_after_backfill": total // len(CURRENCY_CASES),
        "n_cases": total,
        "decision_accuracy_pct": round(100 * correct / total, 1) if total else None,
        "reprice_proposals": proposals,
        "reprice_pass_rate_pct": round(100 * passed / proposals, 1) if proposals else None,
    }


# -----------------------------
# 6. Live LLM re-plans (--llm)
# -----------------------------

def _is_rate_limit(exc: BaseException) -> bool:
    while exc is not None:
        text = str(exc).lower()
        if "429" in text or "rate limit" in text or "rate_limit" in text:
            return True
        exc = exc.__cause__
    return False


def _init_llm_table():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_llm_items (
                plan_id INTEGER NOT NULL,
                day INTEGER NOT NULL,
                hard_failure INTEGER NOT NULL,
                result_json TEXT NOT NULL,
                completed_at TEXT NOT NULL,
                PRIMARY KEY (plan_id, day)
            )
        """)


def llm_incidents(plans: Dict[int, TravelResponse]) -> List:
    """(plan id, day) for rain incidents the code-only strategies can't fix."""
    out = []
    for pid, plan in plans.items():
        for day_plan in plan.itinerary:
            trip = _fresh_trip(plan)
            t1 = _tick(trip, _forecast(len(plan.itinerary), day_plan.day, "rain"))
            if t1.alerts_created and not t1.proposals_created:
                out.append((pid, day_plan.day))
    return out


class _RecordingLLM:
    """Wraps the structured repair model to capture what was sent."""

    def __init__(self, inner):
        self.inner, self.prompts = inner, []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.inner.invoke(prompt)


def eval_llm(plans: Dict[int, TravelResponse], max_items=None) -> Dict:
    from agent.synthesis_budget import count_tokens, schema_tokens
    from verification.patch import PlanPatch

    _init_llm_table()
    incidents = llm_incidents(plans)
    with get_connection() as conn:
        done = {(r["plan_id"], r["day"]) for r in conn.execute("SELECT plan_id, day FROM monitoring_llm_items")}
    pending = [i for i in incidents if i not in done][:max_items]

    llm = None
    deferred = 0
    for pid, day in pending:
        plan = plans[pid]
        trip = _fresh_trip(plan)
        fc = _forecast(len(plan.itinerary), day, "rain")
        t1 = _tick(trip, fc)
        alert = store.get_alert(t1.alerts_created[0])

        if llm is None:
            llm = _RecordingLLM(service.default_llm_factory())
        llm.prompts.clear()
        started = time.time()
        try:
            proposal = service.build_proposal(store.get_trip(trip.id), alert, TODAY, fc, allow_llm=True,
                                              llm_factory=lambda: llm)
            result = {
                "passed": proposal.check.passed,
                "resolves_alert": proposal.check.resolves_alert,
                "new_error_checks": proposal.check.new_error_checks,
                "errors_before": proposal.check.verification_errors_before,
                "errors_after": proposal.check.verification_errors_after,
                "changes": proposal.changes,
            }
            hard = False
        except Exception as e:
            if _is_rate_limit(e):
                print(f"Deferring plan {pid} day {day}: rate limited ({str(e)[:120]})")
                deferred += 1
                break  # quota spent: stop, resume another day
            result, hard = {"error": str(e)[:300]}, True

        result["latency_s"] = round(time.time() - started, 1)
        if llm.prompts:
            result["prompt_tokens"] = count_tokens(llm.prompts[-1]) + schema_tokens(PlanPatch)
        with get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO monitoring_llm_items VALUES (?, ?, ?, ?, ?)",
                (pid, day, int(hard), json.dumps(result), store.now_iso()),
            )
        print(f"plan {pid} day {day}: " + ("HARD FAILURE " + result["error"][:100] if hard else
              f"passed={result['passed']} resolves={result['resolves_alert']} new={result['new_error_checks']}"))

    with get_connection() as conn:
        rows = [(r["hard_failure"], json.loads(r["result_json"]))
                for r in conn.execute("SELECT hard_failure, result_json FROM monitoring_llm_items")]
    scored = [r for hard, r in rows if not hard]
    pct = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    new_errors: Dict[str, int] = {}
    for r in scored:
        for c in r["new_error_checks"]:
            new_errors[c] = new_errors.get(c, 0) + 1
    tokens = [r["prompt_tokens"] for _, r in rows if "prompt_tokens" in r]
    return {
        "n_incidents": len(incidents),
        "n_completed": len(rows),
        "n_pending": len(incidents) - len(rows),
        "deferred_this_run": deferred,
        "hard_failures": sum(hard for hard, _ in rows),
        "pass_rate_pct": pct(sum(r["passed"] for r in scored), len(rows)),
        "resolves_alert_pct": pct(sum(r["resolves_alert"] for r in scored), len(rows)),
        "new_error_frequency": new_errors,
        "corrected_after_feedback": sum(any("Corrected after automated review" in c for c in r["changes"])
                                        for r in scored),
        "mean_prompt_tokens": round(sum(tokens) / len(tokens)) if tokens else None,
        "max_prompt_tokens": max(tokens) if tokens else None,
        "mean_latency_s": round(sum(r["latency_s"] for _, r in rows) / len(rows), 1) if rows else None,
    }


def compute_summary(llm: bool = False, max_items=None) -> Dict:
    plans = load_plans()
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))["labels"]

    # Replay trips go to a throwaway SQLite file, never to the app's
    # database, even when DATABASE_URL points at Postgres.
    database_url = os.environ.pop("DATABASE_URL", None)
    with tempfile.TemporaryDirectory() as tmp:
        original = store.DB_PATH
        store.DB_PATH = Path(tmp) / "ops_replay.sqlite"
        try:
            summary = {
                "n_plans": len(plans),
                "classifier": eval_classifier(plans, labels),
                "heldout": eval_heldout(plans, labels),
                "weather": eval_weather(plans, labels),
                "currency": eval_currency(plans),
            }
            if llm:
                summary["llm_replans"] = eval_llm(plans, max_items)
        finally:
            store.DB_PATH = original
            if database_url is not None:
                os.environ["DATABASE_URL"] = database_url
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also score live LLM re-plans (uses Groq quota)")
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()

    summary = compute_summary(llm=args.llm, max_items=args.max_items)
    save_eval_run("monitoring", summary)
    printable = {**summary, "classifier": {k: v for k, v in summary["classifier"].items() if k != "errors"}}
    print(json.dumps(printable, indent=2))
    print("\nClassifier errors:")
    for line in summary["classifier"]["errors"]:
        print("  " + line)


if __name__ == "__main__":
    main()
