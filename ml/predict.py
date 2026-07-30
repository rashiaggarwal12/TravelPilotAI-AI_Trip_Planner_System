"""Runtime loaders for the trained Phase 1 ML artifacts.

Both models load from the joblib artifacts produced by
`ml/cost_regressor.py` and `ml/destination_recommender.py` — they are
never re-trained live in the request path.
"""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from exception.exceptionhandling import ModelNotTrainedError
from logger.logging import get_logger
from ml.destination_recommender import recommend as _recommend

logger = get_logger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


class CostPredictor:
    def __init__(self):
        model_path = ARTIFACTS_DIR / "cost_regressor.joblib"
        metrics_path = ARTIFACTS_DIR / "cost_regressor_metrics.json"

        if not model_path.exists() or not metrics_path.exists():
            raise ModelNotTrainedError(
                "Cost regressor artifact not found. Train it first with "
                "`uv run python -m ml.cost_regressor`.",
                details={"expected_path": str(model_path)},
            )

        self.pipeline = joblib.load(model_path)

        with open(metrics_path, encoding="utf-8") as f:
            self.metrics = json.load(f)

    def predict(
        self,
        destination: str,
        season: str,
        travel_style: str,
        duration_days: int,
        party_size: int,
    ) -> dict:
        destination_recognized = destination in self.metrics["known_destinations"]

        if not destination_recognized:
            logger.warning(
                "Cost prediction requested for unrecognized destination '%s'; "
                "falling back to season/style/duration/party-size effects only.",
                destination,
            )

        row = pd.DataFrame([{
            "destination": destination,
            "season": season,
            "travel_style": travel_style,
            "duration_days": duration_days,
            "party_size": party_size,
        }])

        predicted = float(self.pipeline.predict(row)[0])

        # GradientBoostingRegressor can extrapolate below zero for
        # out-of-distribution inputs (e.g. an unrecognized destination
        # combined with a short, solo trip). Cost can't be negative.
        predicted = max(predicted, 1.0)

        return {
            "predicted_total_cost_usd": round(predicted, 2),
            "destination_recognized": destination_recognized,
        }


class DestinationRecommender:
    def __init__(self):
        artifact_path = ARTIFACTS_DIR / "destination_recommender.joblib"
        metrics_path = ARTIFACTS_DIR / "recommender_metrics.json"

        if not artifact_path.exists() or not metrics_path.exists():
            raise ModelNotTrainedError(
                "Destination recommender artifact not found. Train it first with "
                "`uv run python -m ml.destination_recommender`.",
                details={"expected_path": str(artifact_path)},
            )

        bundle = joblib.load(artifact_path)
        self.destinations = bundle["destinations"]
        self.feature_matrix = bundle["feature_matrix"]
        self.interest_categories = bundle["interest_categories"]

        with open(metrics_path, encoding="utf-8") as f:
            self.metrics = json.load(f)

    def recommend(self, interests: list, top_k: int = 5) -> list:
        return _recommend(interests, self.destinations, self.feature_matrix, top_k=top_k)


@lru_cache(maxsize=1)
def get_cost_predictor() -> CostPredictor:
    return CostPredictor()


@lru_cache(maxsize=1)
def get_destination_recommender() -> DestinationRecommender:
    return DestinationRecommender()
