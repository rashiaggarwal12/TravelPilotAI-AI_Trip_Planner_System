import pandas as pd
import streamlit as st

from components.formatting import fmt_money

CATEGORY_ICONS = {
    "sightseeing": "🏛",
    "meal": "🍽",
    "activity": "🎯",
    "transit": "🚖",
    "shopping": "🛍",
    "nightlife": "🌃",
    "rest": "🌴",
    "other": "📌",
}


def render_timeline(itinerary: list, currency: dict | None = None):

    st.markdown("## 🗓 Day-wise Timeline")

    if not itinerary:
        st.info("No itinerary days available.")
        return

    for index, day_plan in enumerate(itinerary, start=1):

        title = f"📅 Day {day_plan.get('day', index)}"
        if day_plan.get("theme"):
            title += f" — {day_plan['theme']}"

        with st.expander(title, expanded=(index == 1)):
            stops = day_plan.get("stops", [])

            if stops:
                df = pd.DataFrame([
                    {
                        "Time": s["start_time"],
                        "Duration": f"{s['duration_minutes']} min",
                        "": CATEGORY_ICONS.get(s.get("category"), "📌"),
                        "What": s["title"],
                        "Where": s["location"],
                        "Cost": fmt_money(s.get("cost_usd", 0)),
                    }
                    for s in stops
                ])
                st.dataframe(df, hide_index=True, width="stretch")
            else:
                st.info("No stops scheduled for this day.")

            st.markdown(f"**💰 Estimated Cost:** {fmt_money(day_plan.get('estimated_cost_usd'), currency)}")

    st.divider()
