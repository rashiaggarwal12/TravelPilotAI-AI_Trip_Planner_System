import pandas as pd
import plotly.express as px
import streamlit as st


def _parse_amount(value: str) -> float:
    """Extract the numeric portion from a currency string like '₹5,000' or '$1200'."""

    digits = "".join(ch for ch in str(value) if ch.isdigit() or ch == ".")

    try:
        return float(digits) if digits else 0.0
    except ValueError:
        return 0.0


def render_budget_chart(budget: dict):

    categories = {
        "Accommodation": _parse_amount(budget.get("accommodation", "0")),
        "Food": _parse_amount(budget.get("food", "0")),
        "Transportation": _parse_amount(budget.get("transportation", "0")),
        "Attractions": _parse_amount(budget.get("attractions", "0")),
        "Shopping": _parse_amount(budget.get("shopping", "0")),
        "Miscellaneous": _parse_amount(budget.get("miscellaneous", "0")),
    }

    st.markdown("## 💰 Budget Dashboard")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.metric("Estimated Budget", budget.get("total", "N/A"))

    with col2:

        df = pd.DataFrame({
            "Category": categories.keys(),
            "Cost": categories.values(),
        })

        fig = px.pie(
            df,
            names="Category",
            values="Cost",
            hole=0.55,
            title="Budget Distribution",
        )

        fig.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=50, b=10),
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()
