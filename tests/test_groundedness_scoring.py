"""Pure-logic tests for the groundedness n-gram overlap scorer (no LLM
calls — this is the deterministic scoring function itself)."""

from eval.groundedness_eval import groundedness_score


def test_identical_text_is_fully_grounded():
    source = ["Goa is famous for its beaches, ancient temples and churches."]
    answer = "Goa is famous for its beaches, ancient temples and churches."

    assert groundedness_score(answer, source) == 1.0


def test_unrelated_text_has_zero_groundedness():
    source = ["Goa is famous for its beaches, ancient temples and churches."]
    answer = "The quantum mechanics of subatomic particle physics is fascinating."

    assert groundedness_score(answer, source) == 0.0


def test_partial_overlap_scores_between_zero_and_one():
    source = ["Goa is famous for its beaches, ancient temples and churches."]
    answer = "Goa is famous for its beaches, but I also invented a fact about unicorns."

    score = groundedness_score(answer, source)

    assert 0.0 < score < 1.0


def test_empty_answer_scores_zero():
    assert groundedness_score("", ["some source text"]) == 0.0
