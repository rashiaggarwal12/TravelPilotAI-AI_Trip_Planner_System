import datetime
import json
import os

import requests
import streamlit as st

from components.budget_chart import render_budget_chart
from components.details_sections import (
    render_activities,
    render_attractions,
    render_currency,
    render_hotels,
    render_restaurants,
    render_transportation,
    render_travel_tips,
    render_trip_summary_points,
)
from components.ops_panel import render_ops_panel
from components.quick_stats import render_quick_stats
from components.summary_cards import render_summary_cards
from components.timeline import render_timeline
from components.verification_panel import render_verification_panel
from components.weather_card import render_weather_card

BASE_URL = os.environ.get("BACKEND_BASE_URL", "http://localhost:8000")

# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="TravelPilot AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- CUSTOM CSS --------------------

st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
    background-color:#0E1117;
}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
    max-width:1200px;
}

h1,h2,h3,h4{
    color:white;
}

p{
    color:#d6d6d6;
}

.stButton>button{
    width:100%;
    height:50px;
    border-radius:12px;
    border:none;
    background:#4F8BF9;
    color:white;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#2563EB;
    color:white;
}

.stTextInput input{
    border-radius:12px;
    height:50px;
}

[data-testid="stSidebar"]{
    background-color:#161B22;
}

</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------

with st.sidebar:

    st.title("🌍 TravelPilot AI")

    st.markdown("---")

    st.success("AI Powered Travel Planner")

    st.markdown("### 🚀 Features")

    st.markdown("""
✅ Multi-agent trip planning

✅ Self-verifying plans (code checks + AI repair)

✅ ML cost prediction

✅ Trip monitoring: live weather & exchange rates

✅ Re-plan proposals you approve or reject

✅ Day-wise itinerary with timings

✅ Live currency conversion

✅ JSON export
""")

    st.markdown("---")

    st.markdown("### 🛠 Tech Stack")

    st.info("""
• LangGraph multi-agent workflow

• Groq (open-weight LLMs)

• Tavily + Chroma RAG

• scikit-learn cost model

• OpenWeather, Open-Meteo & exchange-rate APIs

• FastAPI · Postgres / SQLite

• Docker · GitHub Actions

• Streamlit
""")

    st.markdown("---")

    st.caption("Made with ❤️ by Rashi")

# -------------------- HERO SECTION --------------------

st.title("🌍 TravelPilot AI")

st.caption("Your Intelligent Agentic Travel Planning Assistant")

st.markdown("""
Describe your trip and AI agents plan it, check the plan against hard rules
(budget, timings, travel time), and fix what fails before you see it.
A full plan takes about 1–2 minutes.

Tick **Monitor this trip** and the plan is watched until you travel: if rain
or an exchange-rate swing threatens it, you get an alert with a proposed fix
to approve or reject.

Each plan includes:

- 📅 Day-wise itinerary with timings
- 🌦 Weather and what to wear
- 💰 Budget, checked against an ML cost model
- 🍽 Restaurants, 📍 attractions and 🚕 transport
- 💱 Currency at today's rate
""")

st.divider()

# -------------------- INPUT SECTION --------------------

with st.container(border=True):

    st.subheader("✈️ Plan Your Next Journey")

    user_input = st.text_input(
        label="Travel query",
        label_visibility="collapsed",
        placeholder="Example: Plan a 5-day family trip to Goa under ₹40,000"
    )

    monitor_col, date_col = st.columns([1, 1])
    monitor_trip = monitor_col.checkbox("🛰️ Monitor this trip", help="Save the plan and watch weather and exchange rates for it")
    start_date = date_col.date_input(
        "Trip start date",
        value=datetime.date.today() + datetime.timedelta(days=7),
        min_value=datetime.date.today(),
        help="Used for the season and weather. Monitoring forecasts reach about 2 weeks ahead.",
    )

    generate = st.button("✨ Generate Travel Plan")

# -------------------- GENERATE TRIP --------------------

if generate:

    if user_input.strip() == "":
        st.warning("⚠️ Please enter your travel query.")
        st.stop()

    try:

        progress = st.progress(0)

        with st.spinner("🤖 AI is planning your perfect trip..."):

            progress.progress(20)

            payload = {
                "question": user_input,
                "start_date": start_date.isoformat(),
                "monitor": monitor_trip,
            }

            progress.progress(50)

            response = requests.post(
                f"{BASE_URL}/query",
                json=payload,
                timeout=300,
            )

            progress.progress(100)

        try:
            response_json = response.json()
        except ValueError:
            response_json = {}

        if response.status_code != 200 or not response_json.get("success"):

            error = response_json.get("error", {})

            st.error(
                f"❌ Backend Error ({response.status_code}): "
                f"**{error.get('type', 'UnknownError')}** — "
                f"{error.get('message', response.text)}"
            )
            st.stop()

        # Keep the result across reruns: every button click (e.g. in the
        # Trip Monitor) reruns this script with `generate` False.
        st.session_state["last_result"] = {
            "response": response_json,
            "generated_at": datetime.datetime.now().strftime("%d %B %Y • %I:%M %p"),
        }

    except requests.exceptions.ConnectionError:

        st.error(
            "❌ Cannot connect to FastAPI backend.\n\n"
            "Please make sure your backend server is running."
        )

    except requests.exceptions.Timeout:

        st.error(
            "⏳ Request timed out.\n\n"
            "Please try again."
        )

    except Exception as e:

        st.exception(e)

# -------------------- RESULT --------------------

last_result = st.session_state.get("last_result")

if last_result:

    response_json = last_result["response"]
    data = response_json["data"]
    currency = data.get("currency")

    try:
        st.success("✅ Your travel itinerary has been generated!")
        if response_json.get("trip_id"):
            st.info("🛰️ Saved as a monitored trip. Alerts and proposed fixes appear in the Trip Monitor below.")

        render_summary_cards(data["trip_summary"], currency)
        render_verification_panel(response_json.get("verification"))
        render_quick_stats(data)
        render_weather_card(data["weather"])
        render_budget_chart(data["budget"], currency)
        render_timeline(data["itinerary"], currency)
        render_hotels(data["hotels"])
        render_restaurants(data["restaurants"])
        render_attractions(data["attractions"])
        render_activities(data["activities"])
        render_transportation(data["transportation"])
        render_currency(currency)
        render_travel_tips(data["travel_tips"])
        render_trip_summary_points(data["trip_summary_points"])

        st.markdown(f"📅 **Generated:** {last_result['generated_at']}")

        st.divider()

        st.download_button(
            label="📄 Download Itinerary (JSON)",
            data=json.dumps(data, indent=2),
            file_name="travel_itinerary.json",
            mime="application/json",
            width="stretch",
        )
    except Exception as e:
        st.exception(e)

# -------------------- TRIP MONITOR --------------------

st.divider()
render_ops_panel(BASE_URL)

# -------------------- FOOTER --------------------

st.divider()

st.caption(
"""
© 2026 TravelPilot AI

Built using ❤️ LangGraph • LangChain • Groq • Tavily • FastAPI • Streamlit
"""
)
