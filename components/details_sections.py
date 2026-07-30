import pandas as pd
import streamlit as st


def render_hotels(hotels: list):
    st.markdown("## 🏨 Recommended Hotels")

    if not hotels:
        st.info("No hotel recommendations available.")
        return

    df = pd.DataFrame(hotels).rename(columns={
        "name": "Hotel",
        "price_per_night": "Price/Night",
        "reason": "Why Recommended",
    })
    st.table(df)
    st.divider()


def render_restaurants(restaurants: list):
    st.markdown("## 🍽 Recommended Restaurants")

    if not restaurants:
        st.info("No restaurant recommendations available.")
        return

    df = pd.DataFrame(restaurants).rename(columns={
        "name": "Restaurant",
        "cuisine": "Cuisine",
        "approx_cost": "Approx Cost",
    })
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
            st.markdown(f"**Entry Fee:** {attraction.get('entry_fee', 'Not Available')}")
            st.markdown(f"**Recommended Time:** {attraction.get('recommended_time', 'N/A')}")

    st.divider()


def render_activities(activities: list):
    st.markdown("## 🎯 Activities")

    if not activities:
        st.info("No activities found.")
        return

    df = pd.DataFrame(activities).rename(columns={
        "name": "Activity",
        "duration": "Duration",
        "cost": "Cost",
        "difficulty": "Difficulty",
    })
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

    st.markdown(f"- **Currency:** {currency.get('currency_name', 'N/A')}")
    st.markdown(f"- **Exchange Rate:** {currency.get('exchange_rate', 'N/A')}")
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
