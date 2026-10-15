from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Severity = Literal["error", "warning"]
# Which specialist is responsible for fixing a violation. Lets the repair
# step (and the eval) attribute failures to the agent that produced them.
Owner = Literal["budget", "logistics", "experience", "structure"]


class Violation(BaseModel):
    check: str = Field(..., description="Dotted check id, e.g. 'budget.line_items_sum'")
    severity: Severity
    owner: Owner
    message: str
    path: Optional[str] = Field(None, description="Location in the plan, e.g. 'itinerary[1].stops[2]'")


class VerificationReport(BaseModel):
    violations: List[Violation] = []
    checks_run: List[str] = []
    predicted_total_usd: Optional[float] = None

    @property
    def errors(self) -> List[Violation]:
        return [v for v in self.violations if v.severity == "error"]

    @property
    def warnings(self) -> List[Violation]:
        return [v for v in self.violations if v.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors


class VerificationRound(BaseModel):
    """One verify pass. ``stage`` is what produced the plan being checked:
    the initial generation, a deterministic code fix, or an LLM repair.
    """

    round: int
    stage: Literal["initial", "deterministic_fix", "llm_repair"]
    error_count: int
    warning_count: int
    error_checks: List[str]


class VerificationSummary(BaseModel):
    """What /query returns alongside the plan."""

    passed: bool
    repair_attempts: int
    initial_error_count: int
    final_error_count: int
    violations: List[Violation]
    history: List[VerificationRound]
    repair_error: Optional[str] = Field(None, description="Why an LLM repair attempt failed, if it did")
