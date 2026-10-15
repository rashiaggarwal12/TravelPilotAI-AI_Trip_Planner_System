"""Self-correction eval: how many hard plan errors does the verify -> repair
loop remove?

METHODOLOGY: every graph run records a verification history. Round 0 is
the unverified first draft (exactly what the system returned before the
loop existed); the final report is what the user receives. So one run per
query yields both the baseline and the treatment, with no extra LLM calls
and no confounding between two separately sampled generations.

"Error" means a deterministic check failure (verification/checks.py):
budget lines not summing, disagreement with the cost regressor, schedule
overlaps, wrong number of days, etc. These are code-checked facts about
the plan, not LLM-judge opinions. Warnings are reported separately and
never counted as errors.

Errors resolved are attributed to the stage that removed them
(deterministic code fixes vs. LLM repair), which shows how much of the
improvement needs no model at all.

RESUMABLE BY DESIGN: each (query, architecture) item is persisted as soon
as it finishes; rate-limit failures are left pending and retried on the
next run. Genuine pipeline failures are stored as hard failures.

Run: uv run python -m eval.verification_eval [--max-items N] [--architecture multi|single|both]
"""

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from agent.verification_loop import summarize_verification
from eval.storage import (
    ensure_verification_items,
    get_all_verification_items,
    get_pending_verification_items,
    save_eval_run,
    save_verification_item_result,
)
from exception.exceptionhandling import TravelPlannerError
from logger.logging import get_logger
from verification import checks

logger = get_logger(__name__)

DATA_PATH = Path(__file__).resolve().parent / "data" / "verification_eval_set.json"


def _is_rate_limit(exc: BaseException) -> bool:
    while exc is not None:
        text = str(exc).lower()
        if "429" in text or "rate limit" in text or "rate_limit" in text:
            return True
        exc = exc.__cause__
    return False


def _build_graph(architecture: str):
    if architecture == "single":
        from agent.agentic_workflow import GraphBuilder
        return GraphBuilder(model_provider="groq")()
    from agent.multi_agent_workflow import MultiAgentGraphBuilder
    return MultiAgentGraphBuilder(model_provider="groq")()


async def run_pending(max_items=None, architectures=("multi",)) -> dict:
    with open(DATA_PATH, encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    ensure_verification_items(queries, architectures)

    pending = [i for i in get_pending_verification_items() if i["architecture"] in architectures]
    if max_items:
        pending = pending[:max_items]

    graphs = {arch: _build_graph(arch) for arch in architectures}
    completed, hard_failures, deferred = 0, 0, 0

    for item in pending:
        start = time.perf_counter()
        try:
            state = await graphs[item["architecture"]].ainvoke({"messages": [item["query"]]})
        except Exception as e:
            if _is_rate_limit(e) or not isinstance(e, TravelPlannerError):
                logger.warning("Deferring %r (%s): %s", item["query"], item["architecture"], e)
                deferred += 1
                continue
            logger.warning("Hard failure on %r (%s): %s", item["query"], item["architecture"], e)
            save_verification_item_result(item["query"], item["architecture"], {
                "hard_failure": True, "latency_s": time.perf_counter() - start,
            })
            hard_failures += 1
            continue

        summary = summarize_verification(state)
        plan = state.get("structured_response")

        # A repair that died on quota says nothing about repair quality;
        # scoring it would understate self-correction. Retry later instead.
        if summary and summary.repair_error and _is_rate_limit(RuntimeError(summary.repair_error)):
            logger.warning("Deferring %r (%s): repair hit a rate limit.", item["query"], item["architecture"])
            deferred += 1
            continue
        save_verification_item_result(item["query"], item["architecture"], {
            "hard_failure": summary is None or plan is None,
            "verification_json": summary.model_dump_json() if summary else None,
            "response_json": plan.model_dump_json() if plan else None,
            "latency_s": round(time.perf_counter() - start, 2),
        })
        completed += 1
        logger.info(
            "Scored %r (%s): errors %s -> %s",
            item["query"], item["architecture"],
            summary.initial_error_count if summary else "?", summary.final_error_count if summary else "?",
        )

    return {"attempted": len(pending), "completed": completed,
            "hard_failures": hard_failures, "deferred": deferred}


def _pct(n, d):
    return round(100 * n / d, 1) if d else None


def summarize_items(items: list) -> dict:
    """Pure aggregation over stored items (kept separate from storage so
    it is unit-testable and re-runnable after rubric changes).
    """
    done = [i for i in items if i.get("completed_at")]
    ok = [i for i in done if not i["hard_failure"] and i.get("verification_json")]
    reports = [json.loads(i["verification_json"]) for i in ok]

    initial_errors = sum(r["initial_error_count"] for r in reports)
    final_errors = sum(r["final_error_count"] for r in reports)

    resolved = Counter()
    first_draft_checks, final_checks = Counter(), Counter()
    for r in reports:
        history = r["history"]
        for prev, cur in zip(history, history[1:]):
            resolved[cur["stage"]] += max(prev["error_count"] - cur["error_count"], 0)
        first_draft_checks.update(set(history[0]["error_checks"]))
        final_checks.update({v["check"] for v in r["violations"] if v["severity"] == "error"})

    n = len(reports)
    total_resolved = sum(resolved.values())
    latencies = [i["latency_s"] for i in ok if i.get("latency_s") is not None]

    return {
        "n_total_items": len(items),
        "n_completed_items": len(done),
        "n_scored_items": n,
        "hard_failure_rate": _pct(len(done) - n, len(done)),
        "first_draft_pass_rate_pct": _pct(sum(1 for r in reports if r["initial_error_count"] == 0), n),
        "final_pass_rate_pct": _pct(sum(1 for r in reports if r["passed"]), n),
        "mean_errors_first_draft": round(initial_errors / n, 2) if n else None,
        "mean_errors_final": round(final_errors / n, 2) if n else None,
        "error_reduction_pct": _pct(initial_errors - final_errors, initial_errors),
        "errors_resolved_by_code_pct": _pct(resolved["deterministic_fix"], total_resolved),
        "errors_resolved_by_llm_pct": _pct(resolved["llm_repair"], total_resolved),
        "mean_repair_attempts": round(sum(r["repair_attempts"] for r in reports) / n, 2) if n else None,
        "mean_latency_s": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "first_draft_error_frequency_pct": {c: _pct(k, n) for c, k in first_draft_checks.most_common()},
        "final_error_frequency_pct": {c: _pct(k, n) for c, k in final_checks.most_common()},
        "rubric": {
            "budget_sum_tolerance": checks.BUDGET_SUM_TOLERANCE,
            "regressor_tolerance": checks.REGRESSOR_TOLERANCE,
            "max_active_minutes_per_day": checks.MAX_ACTIVE_MINUTES_PER_DAY,
        },
    }


def summarize(architecture: str = "multi") -> dict:
    items = [i for i in get_all_verification_items() if i["architecture"] == architecture]
    summary = {"architecture": architecture, **summarize_items(items)}
    save_eval_run("verification", summary)
    return summary


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--architecture", choices=["multi", "single", "both"], default="multi")
    args = parser.parse_args()

    architectures = ("single", "multi") if args.architecture == "both" else (args.architecture,)

    print("Run result:", await run_pending(args.max_items, architectures))

    for arch in architectures:
        s = summarize(arch)
        print(f"\n[{arch}] scored {s['n_scored_items']}/{s['n_total_items']}")
        print(f"  first-draft pass rate: {s['first_draft_pass_rate_pct']}%  ->  final: {s['final_pass_rate_pct']}%")
        print(f"  mean errors/plan: {s['mean_errors_first_draft']} -> {s['mean_errors_final']} "
              f"({s['error_reduction_pct']}% reduction)")
        print(f"  resolved by code: {s['errors_resolved_by_code_pct']}%  by LLM: {s['errors_resolved_by_llm_pct']}%")


if __name__ == "__main__":
    asyncio.run(main())
