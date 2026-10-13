import pandas as pd
import streamlit as st

from components.formatting import fmt_money


def render_hotels(hotels: list):
    st.markdown("## 🏨 Recommended Hotels")

    if not hotels:
        st.info("No hotel recommendations available.")
        return

    df = pd.DataFrame([
        {"Hotel": h["name"], "Price/Night": fmt_money(h.get("price_per_night_usd")), "Why Recommended": h["reason"]}
        for h in hotels
    ])
    st.table(df)
    st.divider()


def render_restaurants(restaurants: list):
    st.markdown("## 🍽 Recommended Restaurants")

    if not restaurants:
        st.info("No restaurant recommendations available.")
        return

    df = pd.DataFrame([
        {"Restaurant": r["name"], "Cuisine": r["cuisine"],
         "Approx Cost/Person": fmt_money(r.get("approx_cost_per_person_usd"))}
        for r in restaurants
    ])
    st.table(df)
    st.divider()


def render_attractions(attractions: list):
    st.markdown("## 📍 Tourist Attractions")

    if not attractions:
        st.info("No attractions found.")
        return

    for attraction in attractions:
        with st.expander(attraction.get("name", "Attraction")):
            st.markdown(f"**Description:** {attraction.get('description', 'N/A')}")
            fee = attraction.get("entry_fee_usd")
            st.markdown(f"**Entry Fee:** {'Free' if fee == 0 else fmt_money(fee)}")
            st.markdown(f"**Recommended Time:** {attraction.get('recommended_time', 'N/A')}")

    st.divider()


def render_activities(activities: list):
    st.markdown("## 🎯 Activities")

    if not activities:
        st.info("No activities found.")
        return

    df = pd.DataFrame([
        {"Activity": a["name"], "Duration": f"{a.get('duration_hours', 0):g} h",
         "Cost": fmt_money(a.get("cost_usd")), "Difficulty": a.get("difficulty", "N/A")}
        for a in activities
    ])
    st.table(df)
    st.divider()


def render_transportation(transportation: dict):
    st.markdown("## 🚖 Transportation")

    st.markdown(f"- **Airport Transfer:** {transportation.get('airport_transfer', 'N/A')}")
    st.markdown(f"- **Public Transport:** {transportation.get('public_transport', 'N/A')}")
    st.markdown(f"- **Taxi:** {transportation.get('taxi', 'N/A')}")
    st.markdown(f"- **Metro/Bus/Train:** {transportation.get('metro_bus_train', 'N/A')}")
    st.markdown(f"- **Rental Vehicle:** {transportation.get('rental_vehicle', 'N/A')}")

    st.divider()


def render_currency(currency: dict | None):
    st.markdown("## 💱 Currency Information")

    if not currency:
        st.info("No currency information available for this trip.")
        return

    st.markdown(f"- **Currency:** {currency.get('currency_name', 'N/A')} ({currency.get('currency_code', '')})")
    rate = currency.get("usd_to_local_rate")
    st.markdown(f"- **Exchange Rate:** {f'1 USD = {rate:g} ' + currency.get('currency_code', '') if rate else 'N/A'}")
    st.markdown(f"- **Example Conversion:** {currency.get('conversion_example', 'N/A')}")

    st.divider()


def render_travel_tips(tips: list):
    st.markdown("## 💡 Local Travel Tips")

    if not tips:
        st.info("No travel tips available.")
        return

    for tip in tips:
        st.markdown(f"- {tip}")

    st.divider()


def render_trip_summary_points(points: list):
    st.markdown("## ⭐ Trip Summary")

    if not points:
        st.info("No trip summary points available.")
        return

    for point in points:
        st.markdown(f"- {point}")

    st.divider()
