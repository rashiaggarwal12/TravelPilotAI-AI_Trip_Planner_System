from fastapi import APIRouter

from eval.storage import get_latest_eval_run
from models.eval_schemas import EvalRunResponse

router = APIRouter(prefix="/eval", tags=["eval"])

EVAL_TYPES = ("retrieval", "groundedness", "architecture", "verification", "monitoring")


def _eval_response(eval_type: str) -> EvalRunResponse:
    latest = get_latest_eval_run(eval_type)
    if latest is None:
        return EvalRunResponse(eval_type=eval_type)
    return EvalRunResponse(eval_type=eval_type, run_at=latest["run_at"], summary=latest["summary"])


@router.get("/retrieval", response_model=EvalRunResponse)
async def get_retrieval_eval():
    return _eval_response("retrieval")


@router.get("/groundedness", response_model=EvalRunResponse)
async def get_groundedness_eval():
    return _eval_response("groundedness")


@router.get("/architecture", response_model=EvalRunResponse)
async def get_architecture_eval():
    return _eval_response("architecture")


@router.get("/verification", response_model=EvalRunResponse)
async def get_verification_eval():
    return _eval_response("verification")


@router.get("/monitoring", response_model=EvalRunResponse)
async def get_monitoring_eval():
    return _eval_response("monitoring")


@router.get("")
async def list_all_evals():
    return {
        "success": True,
        "evals": {eval_type: _eval_response(eval_type) for eval_type in EVAL_TYPES},
    }
