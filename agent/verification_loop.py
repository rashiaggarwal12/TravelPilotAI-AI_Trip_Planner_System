"""Verify -> repair self-correction loop, shared by the single- and
multi-agent graphs.

    formatter -> verifier --(passed or out of attempts)--> finalize -> END
                    ^   \\--(errors)--> repair --/
                    \\_____________________/

The verifier runs deterministic code checks (verification/checks.py),
including agreement with the trained cost regressor. Repair first applies
deterministic fixes (verification/fixes.py) and only calls the LLM for
errors that need judgment, sending just the failing sections and merging
back the patch it returns (verification/patch.py). finalize returns the best plan seen, so a
repair attempt that makes things worse can never replace a better plan.
"""

from typing import List, Optional

from langgraph.graph import END, MessagesState

from logger.logging import get_logger
from models.travel_response import TravelResponse
from models.verification import VerificationReport, VerificationRound, VerificationSummary
from prompt_library.formatter_prompts import REPAIR_PROMPT
from utils.api_retry import retry_api_call
from utils.config_loader import load_config
from verification.checks import VerificationContext
from verification.fixes import add_travel_buffers, apply_deterministic_fixes
from utils.structured_recovery import invoke_structured
from verification.patch import PlanPatch, apply_patch, plan_excerpt, repair_scope
from verification.verifier import predict_total_for_plan, verify

logger = get_logger(__name__)

DEFAULT_MAX_REPAIR_ATTEMPTS = 2


class VerifiedPlanState(MessagesState):
    structured_response: Optional[TravelResponse]
    verification: Optional[VerificationReport]
    verification_history: List[VerificationRound]
    repair_attempts: int
    repair_stage: str
    repair_error: Optional[str]
    best_response: Optional[TravelResponse]
    best_verification: Optional[VerificationReport]


def reset_verification_state() -> dict:
    """Merged into the formatter's output. The checkpointer persists state
    across turns of a thread, so a follow-up request must not inherit the
    previous turn's attempt counter or history.
    """
    return {
        "verification": None,
        "verification_history": [],
        "repair_attempts": 0,
        "repair_stage": "initial",
        "repair_error": None,
        "best_response": None,
        "best_verification": None,
    }


def _round(n: int, stage: str, report: VerificationReport) -> VerificationRound:
    return VerificationRound(
        round=n,
        stage=stage,
        error_count=len(report.errors),
        warning_count=len(report.warnings),
        error_checks=sorted({v.check for v in report.errors}),
    )


def _format_violations(report: VerificationReport) -> str:
    lines = []
    for owner in ("budget", "logistics", "experience", "structure"):
        owned = [v for v in report.errors if v.owner == owner]
        if owned:
            lines.append(f"[{owner}]")
            lines.extend(f"- {v.message}" + (f" (at {v.path})" if v.path else "") for v in owned)
    return "\n".join(lines)


class VerificationLoop:

    def __init__(self, repair_llm, max_repair_attempts: Optional[int] = None, travel_minutes=None):
        # A chat model already bound with .with_structured_output(PlanPatch).
        self.repair_llm = repair_llm
        self.travel_minutes = travel_minutes
        if max_repair_attempts is None:
            cfg = load_config().get("verification", {}) or {}
            max_repair_attempts = cfg.get("max_repair_attempts", DEFAULT_MAX_REPAIR_ATTEMPTS)
        self.max_repair_attempts = max_repair_attempts

    def _context(self, plan: TravelResponse) -> VerificationContext:
        return VerificationContext(
            predicted_total_usd=predict_total_for_plan(plan),
            travel_minutes=self.travel_minutes,
        )

    # --------------------------------------------------
    # Nodes
    # --------------------------------------------------

    def verify_node(self, state: VerifiedPlanState):
        plan = state["structured_response"]
        ctx = self._context(plan)
        report = verify(plan, ctx)
        update = {}

        # Missing travel time is a warning, so it never triggers a repair
        # round; close those gaps in code here, keeping the result only if
        # it adds no errors. With a routing service plugged in, infeasible
        # transfers are errors and go through repair instead.
        if ctx.travel_minutes is None and any(v.check == "schedule.travel_buffer" for v in report.warnings):
            buffered, notes = add_travel_buffers(plan)
            if notes:
                buffered_report = verify(buffered, ctx)
                if len(buffered_report.errors) <= len(report.errors):
                    logger.info("Added travel buffers: %s", "; ".join(notes))
                    plan, report = buffered, buffered_report
                    update["structured_response"] = plan

        history = list(state.get("verification_history") or [])
        history.append(_round(len(history), state.get("repair_stage") or "initial", report))

        update.update({"verification": report, "verification_history": history})

        best = state.get("best_verification")
        if best is None or len(report.errors) < len(best.errors):
            update["best_response"] = plan
            update["best_verification"] = report

        logger.info(
            "Verification round %d (%s): %d error(s), %d warning(s)",
            len(history) - 1, history[-1].stage, len(report.errors), len(report.warnings),
        )
        return update

    def route_after_verify(self, state: VerifiedPlanState) -> str:
        report = state["verification"]
        if report.passed or (state.get("repair_attempts") or 0) >= self.max_repair_attempts:
            return "finalize"
        return "repair"

    def repair_node(self, state: VerifiedPlanState):
        plan = state["structured_response"]
        attempts = (state.get("repair_attempts") or 0) + 1
        history = list(state.get("verification_history") or [])

        ctx = self._context(plan)
        fixed, fixes = apply_deterministic_fixes(plan, ctx.predicted_total_usd)

        if fixes:
            logger.info("Applied deterministic fixes: %s", "; ".join(fixes))
            report = verify(fixed, ctx)
            if report.passed:
                return {
                    "structured_response": fixed,
                    "repair_attempts": attempts,
                    "repair_stage": "deterministic_fix",
                }
            # Record the intermediate state so the eval can attribute how
            # many errors code fixed vs. how many needed the LLM.
            history.append(_round(len(history), "deterministic_fix", report))
        else:
            report = state["verification"]

        facts = ""
        if ctx.predicted_total_usd is not None:
            facts = (
                f"\nGround truth: the trained cost model predicts a total of "
                f"${ctx.predicted_total_usd:,.2f} USD for this trip. The total budget "
                f"must stay at this value; adjust line items and day costs instead.\n"
            )

        prompt = REPAIR_PROMPT.format(
            facts=facts,
            violations=_format_violations(report),
            plan_json=plan_excerpt(fixed, repair_scope(fixed, report)),
        )

        @retry_api_call(attempts=2, min_wait=1.0, max_wait=4.0, exceptions=(Exception,))
        def _invoke():
            return invoke_structured(self.repair_llm, prompt, PlanPatch)

        try:
            repaired = apply_patch(fixed, _invoke())
        except Exception as e:
            # Out of budget for this request: stop repairing and let
            # finalize return the best plan seen so far.
            logger.warning("LLM repair failed: %s — returning best plan so far.", e)
            return {
                "structured_response": fixed,
                "repair_attempts": self.max_repair_attempts,
                "repair_stage": "deterministic_fix" if fixes else "llm_repair",
                "verification_history": history,
                # Surfaced so callers (and the eval) can tell "repair
                # couldn't fix it" apart from "repair never ran".
                "repair_error": str(e)[:300],
            }

        return {
            "structured_response": repaired,
            "repair_attempts": attempts,
            "repair_stage": "llm_repair",
            "verification_history": history,
        }

    def finalize_node(self, state: VerifiedPlanState):
        best = state.get("best_response") or state["structured_response"]
        best_report = state.get("best_verification") or state["verification"]
        return {"structured_response": best, "verification": best_report}

    # --------------------------------------------------
    # Wiring
    # --------------------------------------------------

    def add_to_graph(self, builder, source: str = "formatter"):
        builder.add_node("verifier", self.verify_node)
        builder.add_node("repair", self.repair_node)
        builder.add_node("finalize", self.finalize_node)

        builder.add_edge(source, "verifier")
        builder.add_conditional_edges(
            "verifier", self.route_after_verify, {"repair": "repair", "finalize": "finalize"}
        )
        builder.add_edge("repair", "verifier")
        builder.add_edge("finalize", END)


def summarize_verification(state: dict) -> Optional[VerificationSummary]:
    report = state.get("verification")
    history = state.get("verification_history") or []
    if report is None or not history:
        return None
    return VerificationSummary(
        passed=report.passed,
        repair_attempts=state.get("repair_attempts") or 0,
        initial_error_count=history[0].error_count,
        final_error_count=len(report.errors),
        violations=report.violations,
        history=history,
        repair_error=state.get("repair_error"),
    )
