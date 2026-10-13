import streamlit as st

STAGE_LABELS = {
    "initial": "First draft",
    "deterministic_fix": "Code fixes",
    "llm_repair": "LLM repair",
}


def render_verification_panel(verification: dict | None):

    st.markdown("## ✅ Plan Verification")

    if not verification:
        st.info("This plan was not verified.")
        return

    errors = [v for v in verification["violations"] if v["severity"] == "error"]
    warnings = [v for v in verification["violations"] if v["severity"] == "warning"]

    if verification["passed"]:
        st.success(
            f"Passed all hard checks after {verification['repair_attempts']} repair round(s) "
            f"({verification['initial_error_count']} → {verification['final_error_count']} errors)."
        )
    else:
        st.error(
            f"{len(errors)} unresolved error(s) after {verification['repair_attempts']} repair round(s). "
            "Review the items below before relying on this plan."
        )

    history = verification.get("history", [])
    if history:
        cols = st.columns(len(history))
        for col, rnd in zip(cols, history):
            col.metric(
                STAGE_LABELS.get(rnd["stage"], rnd["stage"]),
                f"{rnd['error_count']} errors",
                f"{rnd['warning_count']} warnings",
                delta_color="off",
            )

    for v in errors:
        st.markdown(f"- ❌ **{v['check']}** ({v['owner']}): {v['message']}")
    for v in warnings:
        st.markdown(f"- ⚠️ **{v['check']}** ({v['owner']}): {v['message']}")

    st.divider()
