import streamlit as st


def render_summary_cards(trip_summary: dict):

    st.markdown("## 📊 Trip Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(label="📍 Destination", value=trip_summary.get("destination", "N/A"))

    with col2:
        st.metric(label="📅 Duration", value=trip_summary.get("duration", "N/A"))

    with col3:
        st.metric(label="💰 Budget", value=trip_summary.get("total_budget", "N/A"))

    with col4:
        st.metric(label="🗓 Best Time", value=trip_summary.get("best_time_to_visit", "N/A"))

    st.divider()
