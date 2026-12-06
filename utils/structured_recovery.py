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
import re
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


# Observed from the repair model: in a list of days it closes one day and
# starts the next without "{" -> `...]},"day":2,...`. A day object always
# begins with its "day" key right after the previous day's stops list.
_MISSING_DAY_BRACE_RE = re.compile(r'\]\}\s*,\s*"day"\s*:')
_ARGUMENTS_RE = re.compile(r'"arguments"\s*:\s*\{')


def _lenient_load(text: str):
    """Parses the generation, tolerating two observed slips: a missing "{"
    before a day object, and junk after the payload (e.g. a stray `"}`
    instead of the envelope's closing brace). Only a complete JSON object
    is ever accepted: truncated output still fails, because "repairing" it
    would silently drop the stops that were cut off."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    text = _MISSING_DAY_BRACE_RE.sub(']},{"day":', text)
    decoder = json.JSONDecoder()
    match = _ARGUMENTS_RE.search(text)
    start = match.end() - 1 if match else text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = decoder.raw_decode(text, start)
    except json.JSONDecodeError:
        return None
    return {"arguments": obj} if match else obj


def recover_structured_output(exc: BaseException, model_cls: Type[T]) -> Optional[T]:
    text = _failed_generation(exc)
    if not text:
        return None

    data = _lenient_load(text)
    if data is None:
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
