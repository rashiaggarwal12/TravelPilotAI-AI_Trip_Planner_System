"""End-to-end travel-ops flow on recorded signals: detect -> propose ->
approve, plus dedupe, escalation, clearing, dismissal and stale-proposal
protection."""

from datetime import timedelta

import pytest

from exception.exceptionhandling import ConflictError
from models.trip_ops import CreateTripRequest
from monitoring import service, store
from monitoring.notifier import Notifier
from monitoring.signals import RecordedFxProvider, RecordedWeatherProvider
from tests.ops_helpers import START, forecast, rainy, three_day_plan

TODAY = START - timedelta(days=2)
DEST = "Goa, India"


@pytest.fixture(autouse=True)
def ops_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "ops_test.sqlite")
    monkeypatch.delenv("OPS_WEBHOOK_URL", raising=False)


def weather(overrides=None):
    return RecordedWeatherProvider({DEST: forecast(overrides=overrides)})


def new_trip():
    return service.create_trip(CreateTripRequest(start_date=START, plan=three_day_plan()), notifier=Notifier(""))


def run(weather_provider, rate=83):
    return service.run_monitor(weather_provider, RecordedFxProvider({"INR": rate}), today=TODAY, notifier=Notifier(""))


def test_quiet_run_raises_nothing():
    new_trip()
    result = run(weather())
    assert result.trips_checked == 1 and result.alerts_created == [] and result.errors == []


def test_rain_alert_gets_code_only_proposal_and_approval_applies_it():
    trip = new_trip()
    result = run(weather({1: rainy(START)}))

    assert len(result.alerts_created) == 1 and len(result.proposals_created) == 1
    [proposal] = store.list_proposals(trip_id=trip.id, status="pending")
    assert proposal.strategy == "deterministic" and proposal.check.passed

    updated = service.approve_proposal(proposal.id, notifier=Notifier(""))
    assert updated.plan_version == 2
    assert updated.plan.itinerary[0].theme == "Museums and spa"
    assert store.get_alert(proposal.alert_id).status == "resolved"

    # Same forecast next run: the plan no longer has outdoor stops on day 1.
    again = run(weather({1: rainy(START)}))
    assert again.alerts_created == []

    events = [n.event for n in store.list_notifications(trip_id=trip.id)]
    assert {"trip.created", "alert.warning", "proposal.ready", "proposal.approved"} <= set(events)


def test_repeated_runs_dedupe_and_escalate():
    trip = new_trip()
    run(weather({1: rainy(START)}))
    second = run(weather({1: rainy(START)}))
    assert second.alerts_created == [] and second.alerts_updated == []

    third = run(weather({1: rainy(START, mm=30, code=65)}))
    assert third.alerts_created == [] and len(third.alerts_updated) == 1
    [alert] = store.list_alerts(trip_id=trip.id, status="open")
    assert alert.severity == "critical"


def test_alert_clears_when_forecast_improves_and_supersedes_proposal():
    trip = new_trip()
    run(weather({1: rainy(START)}))
    result = run(weather())
    assert len(result.alerts_cleared) == 1
    assert store.list_alerts(trip_id=trip.id, status="open") == []
    assert store.list_proposals(trip_id=trip.id, status="pending") == []


def test_failed_signal_fetch_neither_raises_nor_clears():
    trip = new_trip()
    run(weather({1: rainy(START)}))

    class Down:
        def daily_forecast(self, destination):
            from exception.exceptionhandling import WeatherServiceError
            raise WeatherServiceError("down")

    result = run(Down())
    assert result.alerts_cleared == [] and result.errors
    assert len(store.list_alerts(trip_id=trip.id, status="open")) == 1


def test_dismissed_alert_stays_dismissed_unless_it_worsens():
    trip = new_trip()
    run(weather({1: rainy(START)}))
    [alert] = store.list_alerts(trip_id=trip.id, status="open")
    service.dismiss_alert(alert.id, notifier=Notifier(""))

    assert run(weather({1: rainy(START)})).alerts_created == []
    assert len(run(weather({1: rainy(START, mm=30, code=95)})).alerts_created) == 1


def test_stale_proposal_cannot_be_approved():
    trip = new_trip()
    run(weather({1: rainy(START)}, ), rate=74)  # rain alert + currency alert, two proposals
    pending = store.list_proposals(trip_id=trip.id, status="pending")
    assert len(pending) == 2

    service.approve_proposal(pending[0].id, notifier=Notifier(""))
    # Approving one supersedes the other: it was drafted against plan v1.
    assert store.get_proposal(pending[1].id).status == "superseded"
    with pytest.raises(ConflictError):
        service.approve_proposal(pending[1].id, notifier=Notifier(""))


def test_on_demand_llm_proposal_when_no_swap_exists():
    trip = new_trip()
    rain_both = weather({1: rainy(START), 3: rainy(START + timedelta(days=2))})
    result = run(rain_both)
    assert len(result.alerts_created) == 1 and result.proposals_created == []  # no dry indoor day

    plan = trip.plan
    indoor = plan.itinerary[2].model_copy(deep=True)
    indoor.day = 1

    class FakeLLM:
        def invoke(self, prompt):
            from verification.patch import PlanPatch
            return PlanPatch(days=[indoor])

    [alert] = store.list_alerts(trip_id=trip.id, status="open")
    proposal = service.propose_for_alert(alert.id, rain_both, today=TODAY, llm_factory=FakeLLM, notifier=Notifier(""))
    assert proposal.strategy == "llm" and proposal.check.resolves_alert


def test_finished_trips_are_completed_not_checked():
    trip = new_trip()
    result = service.run_monitor(weather(), None, today=START + timedelta(days=5), notifier=Notifier(""))
    assert result.trips_checked == 0
    assert store.get_trip(trip.id).status == "completed"


def test_saving_a_trip_backfills_currency_so_fx_monitoring_works():
    plan = three_day_plan()
    plan.currency = None
    trip = service.create_trip(CreateTripRequest(start_date=START, plan=plan), notifier=Notifier(""),
                               fx=RecordedFxProvider({"INR": 83}))
    assert trip.plan.currency.usd_to_local_rate == 83

    result = run(weather(), rate=74)  # rupee strengthens 12%
    assert any(store.get_alert(a).kind == "currency" for a in result.alerts_created)


def test_monitoring_enabled_env_overrides_config(monkeypatch):
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    assert service.monitoring_config()["enabled"] is True
    monkeypatch.setenv("MONITORING_ENABLED", "off")
    assert service.monitoring_config()["enabled"] is False
    monkeypatch.delenv("MONITORING_ENABLED")
    assert service.monitoring_config()["enabled"] is False  # config.yaml default
