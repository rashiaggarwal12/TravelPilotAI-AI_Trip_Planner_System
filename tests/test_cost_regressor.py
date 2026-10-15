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


def test_cheap_trips_are_predicted_within_25pct_of_generating_formula():
    """Regression: fit on raw dollars, the model predicted <= $0 for cheap
    trips (clamped to the $1 floor), so a 3-day budget Goa trip cost "$1".
    Now trained in log space; check against the formula that generated
    the data (noise-free).
    """
    from ml.data.destination_catalog import (
        PARTY_SIZE_SHARED_COST_FACTOR,
        SEASON_MULTIPLIERS,
        TRAVEL_STYLE_MULTIPLIERS,
    )

    predictor = get_cost_predictor()

    for destination, season, style, days, party in [
        ("Goa, India", "Peak", "Budget", 3, 1),
        ("Hanoi, Vietnam", "Off-Season", "Budget", 2, 1),
        ("Bangkok, Thailand", "Shoulder", "Budget", 3, 2),
        ("Zurich, Switzerland", "Peak", "Luxury", 10, 4),
    ]:
        expected = (
            DESTINATIONS[destination]["base_daily_cost_usd"] * days
            * SEASON_MULTIPLIERS[season] * TRAVEL_STYLE_MULTIPLIERS[style]
            * (1 + (party - 1) * PARTY_SIZE_SHARED_COST_FACTOR)
        )
        predicted = predictor.predict(destination, season, style, days, party)["predicted_total_cost_usd"]
        assert abs(predicted - expected) / expected < 0.25, (destination, predicted, expected)


def test_regressor_beats_lookup_baseline():
    m = get_cost_predictor().metrics
    assert m["mape_pct"] < m["baseline_mape_pct"] / 2
