import streamlit as st

from components.formatting import fmt_money


def render_summary_cards(trip_summary: dict, currency: dict | None = None):

    st.markdown("## 📊 Trip Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(label="📍 Destination", value=trip_summary.get("destination", "N/A"))

    with col2:
        days = trip_summary.get("duration_days")
        party = trip_summary.get("party_size", 1)
        st.metric(
            label="📅 Duration",
            value=f"{days} days" if days else "N/A",
            delta=f"{party} traveler{'s' if party != 1 else ''}",
            delta_color="off",
        )

    with col3:
        st.metric(
            label="💰 Budget",
            value=fmt_money(trip_summary.get("total_budget_usd")),
            delta=f"{trip_summary.get('travel_style', '')} · {trip_summary.get('season', '')}",
            delta_color="off",
        )

    with col4:
        st.metric(label="🗓 Best Time", value=trip_summary.get("best_time_to_visit", "N/A"))

    if currency and currency.get("usd_to_local_rate"):
        st.caption(f"Local total: {fmt_money(trip_summary.get('total_budget_usd'), currency)}")

    st.divider()
