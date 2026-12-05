"""Keep the synthesizer's request under Groq's free-tier size limit.

The synthesizer gets the request, three specialists' notes and the
TravelResponse tool schema in one call. A request whose prompt alone is
over a model's 8k tokens/minute can never succeed (the Cusco eval query
asked for 8,947), and long trips produce long notes. Lowering every
specialist's output cap would thin out every plan to fix the few long
ones, so this trims only when needed, cheapest step first:

  1. count tokens locally (gpt-oss uses an o200k tokenizer)
  2. strip markdown decoration from the notes (free, lossless for facts)
  3. ask the longest note's own specialist model to rewrite it as terse
     bullets (its own per-minute bucket, not the synthesizer's)
  4. truncate the longest note, as a last resort
"""

import json
import re
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

import tiktoken

from logger.logging import get_logger

logger = get_logger(__name__)

# Safety margin below the 8k/minute limit: Groq's count includes chat
# template tokens and may differ slightly from tiktoken's.
DEFAULT_PROMPT_TOKEN_BUDGET = 6500
MIN_NOTE_TOKENS = 250

Compressor = Callable[[str, int], str]


@lru_cache(maxsize=1)
def _encoding():
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


def schema_tokens(model_cls) -> int:
    """Tokens the structured-output tool definition adds to the request."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    return count_tokens(json.dumps(convert_to_openai_tool(model_cls)))


_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿️]")
_TABLE_RULE_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def compact_markdown(text: str) -> str:
    """Drops formatting the synthesizer doesn't need, keeps every fact."""
    lines = []
    for line in text.splitlines():
        if _TABLE_RULE_RE.match(line):
            continue
        line = _EMOJI_RE.sub("", line)
        line = re.sub(r"^\s*#{1,6}\s*", "", line)          # headings
        line = line.replace("**", "").replace("__", "")    # bold
        if line.strip().startswith("|"):                   # table row -> "a; b; c"
            line = "; ".join(cell.strip() for cell in line.strip().strip("|").split("|"))
        line = re.sub(r"[ \t]{2,}", " ", line).rstrip()
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


TRUNCATION_MARKER = "\n[…notes truncated to fit the request size limit]"


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """At most max_tokens, marker included (the marker must not push the
    note back over, or the caller's loop would never shrink anything)."""
    tokens = _encoding().encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    keep = max(max_tokens - count_tokens(TRUNCATION_MARKER) - 1, 0)
    return _encoding().decode(tokens[:keep]).rstrip() + TRUNCATION_MARKER


def fit_notes(
    notes: Dict[str, str],
    fixed_tokens: int,
    budget: int = DEFAULT_PROMPT_TOKEN_BUDGET,
    compressors: Optional[Dict[str, Compressor]] = None,
) -> Tuple[Dict[str, str], List[str]]:
    """Returns (notes that fit, actions taken). fixed_tokens is everything
    in the request except the notes: template, user request, schema."""
    compressors = compressors or {}
    notes = dict(notes)
    actions: List[str] = []

    def total() -> int:
        return fixed_tokens + sum(count_tokens(n) for n in notes.values())

    start = total()
    if start <= budget:
        return notes, actions

    notes = {k: compact_markdown(v) for k, v in notes.items()}
    actions.append(f"compacted markdown ({start} -> {total()} tokens)")

    tried = set()
    while total() > budget:
        candidates = [k for k in notes if k in compressors and k not in tried]
        if not candidates:
            break
        name = max(candidates, key=lambda k: count_tokens(notes[k]))
        tried.add(name)
        current = count_tokens(notes[name])
        target = max(current - (total() - budget) - 200, MIN_NOTE_TOKENS)
        try:
            shorter = compressors[name](notes[name], target)
        except Exception as e:  # compression is an optimisation, never fatal
            logger.warning("Compressing %s notes failed: %s", name, e)
            continue
        if shorter and count_tokens(shorter) < current:
            notes[name] = shorter
            actions.append(f"compressed {name} notes ({current} -> {count_tokens(shorter)} tokens)")

    # Each pass shrinks a note strictly or stops, so this always ends.
    while total() > budget:
        shrinkable = [k for k in notes if count_tokens(notes[k]) > MIN_NOTE_TOKENS]
        if not shrinkable:
            break  # everything is at the floor; send it and let the API decide
        name = max(shrinkable, key=lambda k: count_tokens(notes[k]))
        current = count_tokens(notes[name])
        allowed = max(current - (total() - budget), MIN_NOTE_TOKENS)
        shorter = truncate_to_tokens(notes[name], allowed)
        if count_tokens(shorter) >= current:
            break
        notes[name] = shorter
        actions.append(f"truncated {name} notes ({current} -> {count_tokens(shorter)} tokens)")

    logger.info("Synthesis prompt fitted to budget %d: %s (now %d tokens)", budget, "; ".join(actions), total())
    return notes, actions


COMPRESS_PROMPT = """Rewrite these travel-research notes as terse bullet points in at most
{target} tokens. Keep every number, price, time, place name, hotel and
restaurant name, and the day-by-day schedule. Drop prose, repetition and
formatting. Output only the bullets.

Notes:
{notes}
"""


def llm_compressor(llm) -> Compressor:
    def compress(text: str, target_tokens: int) -> str:
        response = llm.invoke(COMPRESS_PROMPT.format(target=target_tokens, notes=text))
        return getattr(response, "content", str(response)).strip()

    return compress
