"""Phase 1 acceptance: destination recommender trained, serialized,
callable, with reported precision@k.
"""

from ml.predict import get_destination_recommender


def test_recommend_returns_top_k_sorted_by_score_desc():
    recommender = get_destination_recommender()

    recs = recommender.recommend(["beach", "relaxation"], top_k=5)

    assert len(recs) == 5
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_recommend_respects_top_k():
    recommender = get_destination_recommender()

    recs = recommender.recommend(["adventure"], top_k=3)
    assert len(recs) == 3


def test_reported_precision_at_k_is_in_valid_range():
    recommender = get_destination_recommender()

    precision = recommender.metrics["mean_precision_at_k"]
    assert 0.0 <= precision <= 1.0
    assert recommender.metrics["n_profiles"] >= 5


def test_beach_lover_recommendations_include_known_beach_destinations():
    recommender = get_destination_recommender()

    recs = recommender.recommend(["beach", "relaxation"], top_k=5)
    recommended_names = {r["destination"] for r in recs}

    known_beach_destinations = {
        "Bali, Indonesia", "Santorini, Greece", "Goa, India", "Rio de Janeiro, Brazil",
    }
    assert recommended_names & known_beach_destinations
