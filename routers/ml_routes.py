from fastapi import APIRouter

from ml.predict import get_cost_predictor, get_destination_recommender
from models.ml_schemas import (
    CostPredictionRequest,
    CostPredictionResponse,
    DestinationRecommendation,
    RecommendationRequest,
    RecommendationResponse,
)

router = APIRouter()


@router.post("/predict/cost", response_model=CostPredictionResponse)
async def predict_cost(payload: CostPredictionRequest):
    predictor = get_cost_predictor()

    result = predictor.predict(
        destination=payload.destination,
        season=payload.season,
        travel_style=payload.travel_style,
        duration_days=payload.duration_days,
        party_size=payload.party_size,
    )

    return CostPredictionResponse(
        predicted_total_cost_usd=result["predicted_total_cost_usd"],
        destination_recognized=result["destination_recognized"],
        model_mae_usd=predictor.metrics["mae_usd"],
        model_rmse_usd=predictor.metrics["rmse_usd"],
    )


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_destinations(payload: RecommendationRequest):
    recommender = get_destination_recommender()

    recommendations = recommender.recommend(payload.interests, top_k=payload.top_k)

    return RecommendationResponse(
        recommendations=[DestinationRecommendation(**rec) for rec in recommendations],
        model_precision_at_k=recommender.metrics["mean_precision_at_k"],
    )
