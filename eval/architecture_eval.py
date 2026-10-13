"""Architecture eval: multi-agent vs single-agent planning-error rate on a
fixed test set (Phase 2).

METHODOLOGY: "planning error" is scored structurally, not via an LLM
judge (kept out to control Groq token cost) — an item counts as a
planning error if the graph fails to produce a valid structured
itinerary at all, if it's missing 2+ entire required sections (e.g. no
hotels AND no restaurants), or if more than PLACEHOLDER_RATE_THRESHOLD of
its checked scalar/per-item fields are placeholders ("Not available"
fallbacks the schema uses when the LLM skips a field — see
models/travel_response.py). Placeholder RATE, not raw count, because a
plan listing 10 attractions will naturally have a higher raw placeholder
count than one listing 3, even if both are equally complete relatively
speaking — an early version of this eval used a raw count threshold and
it was miscalibrated (flagged nearly everything as an error).

The full TravelResponse is persisted as response_json alongside each
item, so is_planning_error is computed fresh at summarize()-time from
that stored JSON rather than baked in when the item was scored. That
means recalibrating PLACEHOLDER_RATE_THRESHOLD or EMPTY_LIST_THRESHOLD
later never requires re-running the (expensive, rate-limited) LLM calls.

RESUMABLE BY DESIGN: each (query, architecture) pair is a separate item
persisted to SQLite as soon as it completes. Full multi-agent runs are
expensive (3 specialists + coordinator + formatter vs. single-agent's one
planner + formatter), so a Groq free-tier daily cap can be hit mid-run.
Re-running this script simply continues with whatever items are still
pending — nothing is lost, and no query is ever re-billed once scored.

Run: uv run python -m eval.architecture_eval
"""

import asyncio
import json
from pathlib import Path

from agent.agentic_workflow import GraphBuilder
from agent.multi_agent_workflow import MultiAgentGraphBuilder
from eval.storage import (
    ensure_architecture_items,
    get_all_architecture_items,
    get_pending_architecture_items,
    save_architecture_item_result,
    save_eval_run,
)
from logger.logging import get_logger

logger = get_logger(__name__)

DATA_PATH = Path(__file__).resolve().parent / "data" / "architecture_eval_set.json"

PLACEHOLDER_STRINGS = {"not available", "n/a", "na", "unknown", ""}
PLACEHOLDER_RATE_THRESHOLD = 0.4
EMPTY_LIST_THRESHOLD = 2


def _is_placeholder(value) -> bool:
    return isinstance(value, str) and value.strip().lower() in PLACEHOLDER_STRINGS


def structural_facts(data: dict) -> dict:
    """Raw structural facts extracted from a TravelResponse dict. Kept
    separate from the pass/fail rubric (compute_is_planning_error) so the
    threshold can be recalibrated without touching this extraction logic.
    """
    placeholder_count = 0

    scalar_fields = [
        data.get("trip_summary", {}).get("best_time_to_visit"),
        data.get("weather", {}).get("condition"),
        data.get("transportation", {}).get("metro_bus_train"),
        data.get("transportation", {}).get("rental_vehicle"),
    ]
    placeholder_count += sum(1 for v in scalar_fields if _is_placeholder(v))

    attractions = data.get("attractions", [])
    for attraction in attractions:
        if _is_placeholder(attraction.get("description")) or _is_placeholder(attraction.get("recommended_time")):
            placeholder_count += 1

    activities = data.get("activities", [])
    for activity in activities:
        if _is_placeholder(activity.get("difficulty")):
            placeholder_count += 1

    required_lists = [
        data.get("itinerary", []), data.get("hotels", []), data.get("restaurants", []),
        attractions, activities, data.get("travel_tips", []), data.get("trip_summary_points", []),
    ]
    empty_list_count = sum(1 for lst in required_lists if len(lst) == 0)

    total_checked = len(scalar_fields) + len(attractions) + len(activities)
    placeholder_rate = (placeholder_count / total_checked) if total_checked else 1.0

    return {
        "placeholder_count": placeholder_count,
        "empty_list_count": empty_list_count,
        "total_checked_fields": total_checked,
        "placeholder_rate": round(placeholder_rate, 3),
    }


def compute_is_planning_error(hard_failure: bool, response_json) -> bool:
    if hard_failure or not response_json:
        return True

    data = json.loads(response_json) if isinstance(response_json, str) else response_json
    facts = structural_facts(data)

    return (
        facts["empty_list_count"] >= EMPTY_LIST_THRESHOLD
        or facts["placeholder_rate"] > PLACEHOLDER_RATE_THRESHOLD
    )


async def _run_graph(architecture: str, query: str):
    if architecture == "single":
        graph = GraphBuilder(model_provider="groq")()
    else:
        graph = MultiAgentGraphBuilder(model_provider="groq")()

    result = await graph.ainvoke({"messages": [query]})
    return result.get("structured_response")


async def run_pending(max_items=None) -> dict:
    with open(DATA_PATH, encoding="utf-8") as f:
        eval_set = json.load(f)

    ensure_architecture_items(eval_set["queries"])

    pending = get_pending_architecture_items()
    if max_items:
        pending = pending[:max_items]

    completed, errors = 0, 0

    for item in pending:
        try:
            response = await _run_graph(item["architecture"], item["query"])
        except Exception as e:
            logger.warning(
                "Architecture eval item failed (query=%r, arch=%s): %s — will retry on next run.",
                item["query"], item["architecture"], e,
            )
            errors += 1
            continue

        save_architecture_item_result(item["query"], item["architecture"], {
            "hard_failure": response is None,
            "response_json": response.model_dump_json() if response is not None else None,
        })
        completed += 1

    return {"attempted": len(pending), "completed": completed, "errors": errors}


def summarize() -> dict:
    items = get_all_architecture_items()

    scored_items = []
    for item in items:
        is_error = compute_is_planning_error(bool(item["hard_failure"]), item.get("response_json"))
        scored_items.append({
            "query": item["query"],
            "architecture": item["architecture"],
            "hard_failure": bool(item["hard_failure"]) if item["completed_at"] else None,
            "is_planning_error": is_error if item["completed_at"] else None,
            "completed_at": item["completed_at"],
        })

    def _rate(architecture):
        done = [i for i in scored_items if i["architecture"] == architecture and i["completed_at"] is not None]
        if not done:
            return None
        return round(sum(i["is_planning_error"] for i in done) / len(done), 3)

    summary = {
        "n_total_items": len(items),
        "n_completed_items": sum(1 for i in items if i["completed_at"] is not None),
        "single_agent_planning_error_rate": _rate("single"),
        "multi_agent_planning_error_rate": _rate("multi"),
        "rubric": {
            "empty_list_threshold": EMPTY_LIST_THRESHOLD,
            "placeholder_rate_threshold": PLACEHOLDER_RATE_THRESHOLD,
        },
        "items": scored_items,
    }

    save_eval_run("architecture", summary)

    return summary


async def main():
    run_result = await run_pending()
    print("Run result:", run_result)

    summary = summarize()
    print(f"Completed {summary['n_completed_items']}/{summary['n_total_items']} items")
    print("single_agent_planning_error_rate:", summary["single_agent_planning_error_rate"])
    print("multi_agent_planning_error_rate:", summary["multi_agent_planning_error_rate"])


if __name__ == "__main__":
    asyncio.run(main())
