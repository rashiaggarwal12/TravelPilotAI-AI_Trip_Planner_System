"""Phase 2: SQLite eval-result persistence, including the resumability
mechanism the architecture eval depends on to survive Groq rate limits.
"""

import eval.storage as storage


def test_save_and_get_latest_eval_run(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    storage.save_eval_run("retrieval", {"mean_precision_at_k": 0.7})
    storage.save_eval_run("retrieval", {"mean_precision_at_k": 0.8})

    latest = storage.get_latest_eval_run("retrieval")

    assert latest["eval_type"] == "retrieval"
    assert latest["summary"]["mean_precision_at_k"] == 0.8


def test_get_latest_eval_run_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    assert storage.get_latest_eval_run("nonexistent_type") is None


def test_architecture_items_are_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    storage.ensure_architecture_items(["query A", "query B"])

    pending = storage.get_pending_architecture_items()
    assert len(pending) == 4  # 2 queries x 2 architectures

    storage.save_architecture_item_result(
        "query A", "single",
        {"hard_failure": False, "response_json": '{"trip_summary": {}}'},
    )

    pending_after = storage.get_pending_architecture_items()
    assert len(pending_after) == 3

    # Re-ensuring the same queries must not create duplicates or reset progress.
    storage.ensure_architecture_items(["query A", "query B"])
    all_items = storage.get_all_architecture_items()
    assert len(all_items) == 4

    completed = [i for i in all_items if i["completed_at"] is not None]
    assert len(completed) == 1


def test_architecture_response_json_survives_round_trip(tmp_path, monkeypatch, sample_travel_response):
    """The whole point of persisting response_json: the planning-error
    rubric can be recalibrated later by re-reading it, without ever
    re-running the LLM calls that produced it.
    """
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "eval_test.sqlite")

    storage.ensure_architecture_items(["query A"])
    storage.save_architecture_item_result(
        "query A", "single",
        {"hard_failure": False, "response_json": sample_travel_response.model_dump_json()},
    )

    items = storage.get_all_architecture_items()
    stored = next(i for i in items if i["query"] == "query A" and i["architecture"] == "single")

    from eval.architecture_eval import compute_is_planning_error

    assert compute_is_planning_error(bool(stored["hard_failure"]), stored["response_json"]) is False
