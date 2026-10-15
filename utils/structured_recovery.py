"""Salvage structured output from Groq tool-use rejections.

Groq validates tool calls server-side. When the model writes a complete,
valid answer but as plain text instead of a tool call ("Tool choice is
required, but model did not call a tool"), or wraps it slightly wrong,
the API returns 400 with the generation attached as `failed_generation`.
Throwing that away cost whole plans in the eval; validating it against
the expected schema recovers them. Truncated or invalid generations still
fail validation and are re-raised as before.
"""

import json
from typing import Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from logger.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


def _failed_generation(exc: BaseException) -> Optional[str]:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict) and error.get("code") == "tool_use_failed":
            return error.get("failed_generation")
    return None


def recover_structured_output(exc: BaseException, model_cls: Type[T]) -> Optional[T]:
    text = _failed_generation(exc)
    if not text:
        return None

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    # Either the bare object or a {"name": ..., "arguments": ...} tool-call envelope.
    if isinstance(data, dict) and "arguments" in data:
        data = data["arguments"]
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                return None

    try:
        recovered = model_cls.model_validate(data)
    except ValidationError:
        return None

    logger.warning("Recovered %s from a rejected tool call (%s).", model_cls.__name__,
                   str(getattr(exc, "message", exc))[:120])
    return recovered


def invoke_structured(structured_llm, prompt, model_cls: Type[T]) -> T:
    """structured_llm.invoke(prompt), falling back to recovering the
    rejected generation before giving up.
    """
    try:
        return structured_llm.invoke(prompt)
    except Exception as e:
        recovered = recover_structured_output(e, model_cls)
        if recovered is None:
            raise
        return recovered
