"""Trip monitor panel: saved trips, open alerts, proposals to approve or
reject, and the notification inbox. Talks to the /trips, /alerts,
/proposals and /notifications API routes."""

import requests
import streamlit as st

SEVERITY_ICON = {"critical": "🔴", "warning": "🟠", "info": "🔵"}


def _call(method: str, url: str, **kwargs):
    try:
        response = requests.request(method, url, timeout=kwargs.pop("timeout", 60), **kwargs)
    except requests.exceptions.RequestException as e:
        st.error(f"Backend unreachable: {e}")
        return None
    body = response.json() if response.content else {}
    if response.status_code >= 400:
        error = body.get("error", {}) if isinstance(body, dict) else {}
        st.error(f"{response.status_code}: {error.get('message', response.text)}")
        return None
    return body


def _render_proposal(base_url: str, proposal: dict):
    check = proposal["check"]
    badge = "✅ passes all checks" if check["passed"] else "⚠️ did not pass every check"
    source = "code-only" if proposal["strategy"] == "deterministic" else "AI re-plan"
    st.markdown(f"**Proposal** ({source}, {badge}): {proposal['summary']}")
    for change in proposal["changes"]:
        st.markdown(f"- {change}")
    st.caption(
        f"Verification errors {check['verification_errors_before']} → {check['verification_errors_after']}"
        f" · disruption resolved: {'yes' if check['resolves_alert'] else 'no'}"
        + (f" · new errors: {', '.join(check['new_error_checks'])}" if check["new_error_checks"] else "")
    )
    approve, reject = st.columns(2)
    if approve.button("Approve", key=f"approve-{proposal['id']}", type="primary"):
        if _call("POST", f"{base_url}/proposals/{proposal['id']}/approve", json={}):
            st.success("Applied to the trip.")
            st.rerun()
    if reject.button("Reject", key=f"reject-{proposal['id']}"):
        if _call("POST", f"{base_url}/proposals/{proposal['id']}/reject", json={}):
            st.rerun()


def _render_alert(base_url: str, alert: dict, proposals: list):
    icon = SEVERITY_ICON.get(alert["severity"], "")
    with st.container(border=True):
        st.markdown(f"#### {icon} {alert['title']}")
        st.write(alert["message"])

        pending = [p for p in proposals if p["alert_id"] == alert["id"] and p["status"] == "pending"]
        if pending:
            _render_proposal(base_url, pending[-1])
        else:
            st.caption("No proposal yet.")

        draft, dismiss = st.columns(2)
        if draft.button("Draft AI re-plan", key=f"draft-{alert['id']}"):
            with st.spinner("Re-planning…"):
                if _call("POST", f"{base_url}/alerts/{alert['id']}/propose", timeout=300):
                    st.rerun()
        if dismiss.button("Dismiss alert", key=f"dismiss-{alert['id']}"):
            if _call("POST", f"{base_url}/alerts/{alert['id']}/dismiss", json={}):
                st.rerun()


def render_ops_panel(base_url: str):
    st.markdown("## 🛰️ Trip Monitor")
    st.caption(
        "Saved trips are checked against live forecasts and exchange rates. "
        "Disruptions become alerts with a proposed fix; nothing changes until you approve it."
    )

    trips = _call("GET", f"{base_url}/trips")
    if trips is None:
        return
    if not trips:
        st.info("No monitored trips yet. Tick “Monitor this trip” when generating a plan.")
        return

    if st.button("🔄 Run monitor now"):
        with st.spinner("Checking forecasts and exchange rates…"):
            result = _call("POST", f"{base_url}/monitor/run", timeout=120)
        if result:
            st.success(
                f"Checked {result['trips_checked']} trip(s): {len(result['alerts_created'])} new alert(s), "
                f"{len(result['alerts_cleared'])} cleared."
            )
            for err in result["errors"]:
                st.warning(err)

    labels = {
        f"{t['destination']} · {t['start_date']} → {t['end_date']} · v{t['plan_version']}"
        + (f" · {t['open_alerts']} open alert(s)" if t["open_alerts"] else "")
        + ("" if t["status"] == "active" else f" · {t['status']}"): t["id"]
        for t in trips
    }
    choice = st.selectbox("Trip", list(labels))
    trip_id = labels[choice]

    alerts = _call("GET", f"{base_url}/trips/{trip_id}/alerts", params={"status": "open"}) or []
    proposals = _call("GET", f"{base_url}/trips/{trip_id}/proposals") or []

    if not alerts:
        st.success("No open alerts for this trip.")
    for alert in alerts:
        _render_alert(base_url, alert, proposals)

    with st.expander("Notifications"):
        for n in _call("GET", f"{base_url}/notifications", params={"trip_id": trip_id, "limit": 30}) or []:
            st.markdown(f"`{n['created_at'][:16].replace('T', ' ')}` **{n['event']}** · {n['message']}")
