from agent.synthesis_budget import compact_markdown, count_tokens, fit_notes, schema_tokens
from models.travel_response import TravelResponse

NOTE = "Day 1: visit Sacsayhuamán at 09:00, entry $20. " * 40   # ~600 tokens


def test_small_prompts_are_left_alone():
    notes = {"budget": "short", "logistics": "short", "experience": "short"}
    out, actions = fit_notes(notes, fixed_tokens=2000, budget=6500)
    assert out == notes and actions == []


def test_markdown_compaction_keeps_facts():
    md = "### 💰 Budget\n| Item | Cost |\n|---|---|\n| Hotel | **$40/night** |\n\n\n\nTotal:   $500"
    out = compact_markdown(md)
    assert "Hotel; $40/night" in out and "$500" in out
    assert "|---" not in out and "**" not in out and "💰" not in out and "###" not in out


def test_compresses_longest_note_first_with_its_own_model():
    calls = []

    def compressor(name):
        def run(text, target):
            calls.append((name, target))
            return "- terse bullets"
        return run

    notes = {"budget": NOTE, "logistics": "brief logistics", "experience": NOTE * 3}
    fixed = 1500
    budget = fixed + count_tokens(NOTE) + 300
    out, actions = fit_notes(notes, fixed, budget, {k: compressor(k) for k in notes})

    assert calls[0][0] == "experience"
    assert out["experience"] == "- terse bullets"
    assert fixed + sum(count_tokens(v) for v in out.values()) <= budget
    assert any("compressed experience" in a for a in actions)


def test_failing_compressor_falls_back_to_truncation():
    def broken(text, target):
        raise RuntimeError("429")

    notes = {"budget": NOTE, "logistics": NOTE, "experience": NOTE * 3}
    out, actions = fit_notes(notes, 1500, 3000, {k: broken for k in notes})
    assert 1500 + sum(count_tokens(v) for v in out.values()) <= 3000
    assert any(a.startswith("truncated") for a in actions)
    assert "Sacsayhuamán" in out["experience"]  # head of the note survives


def test_schema_is_counted():
    assert 1000 < schema_tokens(TravelResponse) < 2500


def test_truncation_terminates_even_when_notes_cannot_reach_the_budget():
    notes = {"budget": NOTE, "logistics": NOTE, "experience": NOTE}
    out, actions = fit_notes(notes, fixed_tokens=5000, budget=5100)  # impossible: floor is 3 x 250
    assert all(count_tokens(v) <= 260 for v in out.values())


def test_truncate_to_tokens_respects_limit_including_marker():
    from agent.synthesis_budget import truncate_to_tokens
    for limit in (20, 100, 333):
        assert count_tokens(truncate_to_tokens(NOTE, limit)) <= limit
