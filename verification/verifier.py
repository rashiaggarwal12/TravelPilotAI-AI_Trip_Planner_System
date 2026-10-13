from typing import Optional

from exception.exceptionhandling import ModelNotTrainedError
from logger.logging import get_logger
from ml.predict import get_cost_predictor
from models.travel_response import TravelResponse
from models.verification import VerificationReport
from verification.checks import ALL_CHECKS, VerificationContext

logger = get_logger(__name__)


def resolve_catalog_destination(destination: str, known: list) -> Optional[str]:
    """Maps "Goa" / "goa, india" / "Goa, IN" onto the catalog's "Goa, India"
    by exact match first, then city-part match. None if not in the catalog.
    """
    norm = destination.strip().lower()
    by_lower = {k.lower(): k for k in known}
    if norm in by_lower:
        return by_lower[norm]
    city = norm.split(",")[0].strip()
    matches = [k for k in known if k.lower().split(",")[0].strip() == city]
    return matches[0] if len(matches) == 1 else None


def predict_total_for_plan(plan: TravelResponse) -> Optional[float]:
    """Cost-regressor prediction for the plan's own trip parameters, or
    None when the model is unavailable / destination is out of catalog.
    """
    try:
        predictor = get_cost_predictor()
    except ModelNotTrainedError:
        logger.warning("Cost regressor unavailable; skipping regressor-agreement check.")
        return None

    ts = plan.trip_summary
    destination = resolve_catalog_destination(ts.destination, predictor.metrics["known_destinations"])
    if destination is None:
        return None

    result = predictor.predict(
        destination=destination,
        season=ts.season,
        travel_style=ts.travel_style,
        duration_days=ts.duration_days,
        party_size=ts.party_size,
    )
    return result["predicted_total_cost_usd"]


def verify(plan: TravelResponse, ctx: Optional[VerificationContext] = None) -> VerificationReport:
    ctx = ctx or VerificationContext()
    violations, checks_run = [], []

    for check in ALL_CHECKS:
        name = check.__name__.removeprefix("check_")
        try:
            violations.extend(check(plan, ctx))
            checks_run.append(name)
        except Exception:
            # A buggy check must never take down plan generation.
            logger.exception("Verification check %s crashed; skipping it.", name)

    return VerificationReport(
        violations=violations,
        checks_run=checks_run,
        predicted_total_usd=ctx.predicted_total_usd,
    )
