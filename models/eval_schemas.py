from typing import Optional

from pydantic import BaseModel


class EvalRunResponse(BaseModel):
    success: bool = True
    eval_type: str
    run_at: Optional[str] = None
    summary: Optional[dict] = None
