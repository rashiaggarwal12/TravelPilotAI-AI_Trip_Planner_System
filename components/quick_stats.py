import streamlit as st


def render_quick_stats(data: dict):

    total_days = len(data.get("itinerary", []))
    hotels = len(data.get("hotels", []))
    restaurants = len(data.get("restaurants", []))
    attractions = len(data.get("attractions", []))
    activities = len(data.get("activities", []))

    st.markdown("## 🚀 Trip Insights")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("📅 Days", total_days)
    c2.metric("🏨 Hotels", hotels)
    c3.metric("🍽 Restaurants", restaurants)
    c4.metric("📍 Attractions", attractions)
    c5.metric("🎯 Activities", activities)

    st.divider()
