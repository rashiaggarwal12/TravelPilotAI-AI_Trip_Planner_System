"""Self-correction eval: aggregation over stored items, resumability, and
rate-limit deferral (so a free-tier cap never records a false failure).
"""

import json

import eval.storage as storage
from eval.verification_eval import _is_rate_limit, summarize_items


def _item(history, violations=(), passed=None, hard_failure=False, latency=30.0):
    if hard_failure:
        return {"hard_failure": 1, "verification_json": None, "latency_s": latency,
                "completed_at": "2026-10-13T00:00:00"}
    final = history[-1]["error_count"]
    summary = {
        "passed": final == 0 if passed is None else passed,
        "repair_attempts": len(history) - 1,
        "initial_error_count": history[0]["error_count"],
        "final_error_count": final,
        "violations": list(violations),
        "history": history,
    }
    return {
        "hard_failure": int(hard_failure),
        "verification_json": None if hard_failure else json.dumps(summary),
        "latency_s": latency,
        "completed_at": "2026-10-13T00:00:00",
    }


def _round(n, stage, errors, checks=()):
    return {"round": n, "stage": stage, "error_count": errors, "warning_count": 0, "error_checks": list(checks)}


def test_summarize_items_computes_reduction_and_attribution():
    items = [
        # 4 errors: code fixes 3, LLM fixes 1
        _item([_round(0, "initial", 4, ["budget.line_items_sum", "schedule.no_overlap"]),
               _round(1, "deterministic_fix", 1),
               _round(2, "llm_repair", 0)]),
        # 2 errors: LLM fixes 1, one remains
        _item([_round(0, "initial", 2, ["schedule.no_overlap"]),
               _round(1, "llm_repair", 1)],
              violations=[{"check": "schedule.no_overlap", "severity": "error"}]),
        # clean first draft
        _item([_round(0, "initial", 0)]),
        # hard failure
        _item([], hard_failure=True),
        # still pending
        {"hard_failure": None, "verification_json": None, "latency_s": None, "completed_at": None},
    ]

    s = summarize_items(items)

    assert s["n_total_items"] == 5
    assert s["n_completed_items"] == 4
    assert s["n_scored_items"] == 3
    assert s["hard_failure_rate"] == 25.0
    assert s["first_draft_pass_rate_pct"] == 33.3
    assert s["final_pass_rate_pct"] == 66.7
    assert s["mean_errors_first_draft"] == 2.0
    assert s["mean_errors_final"] == 0.33
    assert s["error_reduction_pct"] == 83.3
    assert s["errors_resolved_by_code_pct"] == 60.0
    assert s["errors_resolved_by_llm_pct"] == 40.0
    assert s["first_draft_error_frequency_pct"]["schedule.no_overlap"] == 66.7
    assert s["final_error_frequency_pct"] == {"schedule.no_overlap": 33.3}


def test_summarize_items_handles_no_completed_items():
    s = summarize_items([])
    assert s["n_scored_items"] == 0
    assert s["error_reduction_pct"] is None


def test_verification_items_are_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    storage.ensure_verification_items(["q1", "q2"])
    storage.save_verification_item_result("q1", "multi", {"hard_failure": False, "verification_json": "{}"})
    storage.ensure_verification_items(["q1", "q2"])  # re-running must not reset finished items

    pending = storage.get_pending_verification_items()
    assert [p["query"] for p in pending] == ["q2"]


def test_rate_limit_detection_follows_exception_chain():
    try:
        try:
            raise RuntimeError("Error code: 429 - rate_limit_exceeded")
        except RuntimeError as inner:
            raise ValueError("coordinator failed") from inner
    except ValueError as outer:
        assert _is_rate_limit(outer)

    assert not _is_rate_limit(ValueError("schema validation failed"))
