import streamlit as st


def render_weather_card(weather: dict):

    st.markdown("## 🌦 Weather Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("🌡 Temperature", weather.get("temperature", "N/A"))

    with col2:
        st.metric("☁ Condition", weather.get("condition", "N/A"))

    with col3:
        st.metric("👕 Clothing", weather.get("clothing_recommendation", "N/A"))

    with col4:
        st.metric("🌳 Outdoor", weather.get("outdoor_activity_recommendation", "N/A"))

    st.divider()
