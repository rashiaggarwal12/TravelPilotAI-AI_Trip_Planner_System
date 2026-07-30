"""Phase 1 acceptance: cost regressor trained, serialized, callable, with
reported MAE/RMSE.
"""

from ml.data.destination_catalog import DESTINATIONS
from ml.predict import get_cost_predictor


def test_cost_predictor_returns_reasonable_prediction_for_known_destination():
    predictor = get_cost_predictor()

    result = predictor.predict(
        destination="Goa, India",
        season="Peak",
        travel_style="Mid-range",
        duration_days=5,
        party_size=2,
    )

    assert result["destination_recognized"] is True
    assert result["predicted_total_cost_usd"] > 0


def test_cost_predictor_flags_unrecognized_destination_but_still_predicts():
    predictor = get_cost_predictor()

    result = predictor.predict(
        destination="Atlantis",
        season="Shoulder",
        travel_style="Budget",
        duration_days=3,
        party_size=1,
    )

    assert result["destination_recognized"] is False
    assert result["predicted_total_cost_usd"] > 0


def test_reported_metrics_are_present_and_sane():
    predictor = get_cost_predictor()

    assert predictor.metrics["mae_usd"] > 0
    # RMSE >= MAE always holds (L2 norm dominates L1 norm on the same errors).
    assert predictor.metrics["rmse_usd"] >= predictor.metrics["mae_usd"]
    assert predictor.metrics["n_test"] > 0
    assert set(DESTINATIONS.keys()) == set(predictor.metrics["known_destinations"])


def test_luxury_travel_style_predicts_higher_cost_than_budget():
    predictor = get_cost_predictor()

    budget = predictor.predict("Paris, France", "Shoulder", "Budget", 5, 2)
    luxury = predictor.predict("Paris, France", "Shoulder", "Luxury", 5, 2)

    assert luxury["predicted_total_cost_usd"] > budget["predicted_total_cost_usd"]
