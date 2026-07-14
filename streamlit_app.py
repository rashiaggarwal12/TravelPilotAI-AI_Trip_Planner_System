import streamlit as st
import requests
import datetime

BASE_URL = "http://localhost:8000"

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
✅ AI Trip Planning

✅ Day-wise Itinerary

✅ Live Weather

✅ Expense Estimation

✅ Currency Conversion

✅ Restaurants

✅ Attractions

✅ Transportation

✅ Markdown Export
""")

    st.markdown("---")

    st.markdown("### 🛠 Tech Stack")

    st.info("""
• LangGraph

• LangChain

• Groq

• Tavily

• OpenWeather

• FastAPI

• Streamlit
""")

    st.markdown("---")

    st.caption("Made with ❤️ by Rashi")

# -------------------- HERO SECTION --------------------

st.title("🌍 TravelPilot AI")

st.caption("Your Intelligent Agentic Travel Planning Assistant")

st.markdown("""
Plan complete trips using AI in just a few seconds.

This application automatically generates:

- 📅 Day-wise Travel Itinerary
- 🌦 Live Weather Forecast
- 💰 Budget Estimation
- 🍽 Best Restaurants
- 📍 Tourist Attractions
- 🚕 Transportation Details
- 💱 Currency Conversion
""")

st.divider()

# -------------------- INPUT SECTION --------------------

with st.container(border=True):

    st.subheader("✈️ Plan Your Next Journey")

    user_input = st.text_input(
        label="",
        placeholder="Example: Plan a 5-day family trip to Goa under ₹40,000"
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

            payload = {"question": user_input}

            progress.progress(50)

            response = requests.post(
                f"{BASE_URL}/query",
                json=payload,
                timeout=300
            )

            progress.progress(100)

        if response.status_code == 200:

            answer = response.json().get(
                "answer",
                "No itinerary generated."
            )

            st.success("✅ Your travel itinerary has been generated!")

            st.divider()

            st.subheader("📄 AI Generated Travel Plan")

            with st.container(border=True):

                st.markdown(
f"""
## 🌍 Travel Itinerary

📅 **Generated:** {datetime.datetime.now().strftime("%d %B %Y • %I:%M %p")}

---

{answer}

---

### ⚠️ Disclaimer

This itinerary was generated using AI.

Please verify hotel prices, weather forecasts,
transport availability, opening hours and ticket
prices before travelling.
"""
                )

            st.divider()

            col1, col2 = st.columns(2)

            with col1:

                st.download_button(
                    label="📄 Download Markdown",
                    data=answer,
                    file_name="travel_itinerary.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            with col2:

                st.download_button(
                    label="📋 Copy Itinerary",
                    data=answer,
                    file_name="travel_plan.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

        else:

            st.error(
                f"Backend Error ({response.status_code})\n\n{response.text}"
            )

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

# -------------------- FOOTER --------------------

st.divider()

st.caption(
"""
© 2026 TravelPilot AI

Built using ❤️ LangGraph • LangChain • Groq • Tavily • FastAPI • Streamlit
"""
)