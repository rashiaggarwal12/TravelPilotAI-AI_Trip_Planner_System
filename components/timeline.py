import streamlit as st


def render_timeline(itinerary: list):

    st.markdown("## 🗓 Day-wise Timeline")

    if not itinerary:
        st.info("No itinerary days available.")
        return

    for index, day_plan in enumerate(itinerary, start=1):

        day_num = day_plan.get("day", index)

        with st.expander(f"📅 Day {day_num}", expanded=(index == 1)):
            st.markdown(f"**🌅 Morning:** {day_plan.get('morning', 'N/A')}")
            st.markdown(f"**🍽 Lunch:** {day_plan.get('lunch', 'N/A')}")
            st.markdown(f"**🌇 Afternoon:** {day_plan.get('afternoon', 'N/A')}")
            st.markdown(f"**🌃 Evening:** {day_plan.get('evening', 'N/A')}")
            st.markdown(f"**💰 Estimated Cost:** {day_plan.get('estimated_cost', 'N/A')}")

    st.divider()
