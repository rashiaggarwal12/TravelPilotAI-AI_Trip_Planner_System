import pandas as pd
import plotly.express as px
import streamlit as st

from components.formatting import fmt_money

CATEGORIES = ("accommodation", "food", "transportation", "attractions", "shopping", "miscellaneous")


def render_budget_chart(budget: dict, currency: dict | None = None):

    st.markdown("## 💰 Budget Dashboard")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.metric("Estimated Budget", fmt_money(budget.get("total_usd")))
        if currency and currency.get("usd_to_local_rate"):
            st.caption(fmt_money(budget.get("total_usd"), currency))
        st.caption("Total predicted by the trained cost model.")

    with col2:

        df = pd.DataFrame({
            "Category": [c.title() for c in CATEGORIES],
            "Cost (USD)": [budget.get(c, 0) or 0 for c in CATEGORIES],
        })

        if df["Cost (USD)"].sum() == 0:
            st.warning("No per-category budget breakdown was produced.")
        else:
            fig = px.pie(
                df,
                names="Category",
                values="Cost (USD)",
                hole=0.55,
                title="Budget Distribution",
            )

            fig.update_layout(
                height=420,
                margin=dict(l=10, r=10, t=50, b=10),
            )

            st.plotly_chart(fig, width="stretch")

    st.divider()
