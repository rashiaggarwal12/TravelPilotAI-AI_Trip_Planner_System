import streamlit as st

STAGE_LABELS = {
    "initial": "First draft",
    "deterministic_fix": "Code fixes",
    "llm_repair": "LLM repair",
}


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def render_verification_panel(verification: dict | None):

    st.markdown("## ✅ Plan Verification")

    if not verification:
        st.info("This plan was not verified.")
        return

    errors = [v for v in verification["violations"] if v["severity"] == "error"]
    warnings = [v for v in verification["violations"] if v["severity"] == "warning"]

    if verification["passed"]:
        st.success(
            "Passed all hard checks."
            + (
                f" The first draft had {_count(verification['initial_error_count'], 'error')}; "
                f"{_count(verification['repair_attempts'], 'repair round')} fixed "
                + ("it." if verification["initial_error_count"] == 1 else "them.")
                if verification["repair_attempts"] else ""
            )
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
            col.metric(STAGE_LABELS.get(rnd["stage"], rnd["stage"]), _count(rnd["error_count"], "error"))
            col.caption(_count(rnd["warning_count"], "warning"))

    if errors:
        st.markdown("**Errors** (the plan breaks a hard rule):")
        for v in errors:
            st.markdown(f"- ❌ {v['message']} `{v['check']}`")
    if warnings:
        st.markdown("**Suggestions** (worth a look, but the plan is still valid):")
        for v in warnings:
            st.markdown(f"- 💡 {v['message']} `{v['check']}`")

    st.divider()
