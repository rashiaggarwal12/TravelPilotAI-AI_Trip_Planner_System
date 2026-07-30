from typing import List

from pydantic import BaseModel, Field, field_validator

from ml.data.destination_catalog import INTEREST_CATEGORIES, SEASONS, TRAVEL_STYLES


class CostPredictionRequest(BaseModel):
    destination: str = Field(..., description="Destination name, e.g. 'Goa, India'")
    season: str = Field(..., description=f"One of {SEASONS}")
    travel_style: str = Field(..., description=f"One of {TRAVEL_STYLES}")
    duration_days: int = Field(..., gt=0, le=60)
    party_size: int = Field(..., gt=0, le=20)

    @field_validator("season")
    @classmethod
    def validate_season(cls, v: str) -> str:
        if v not in SEASONS:
            raise ValueError(f"season must be one of {SEASONS}")
        return v

    @field_validator("travel_style")
    @classmethod
    def validate_travel_style(cls, v: str) -> str:
        if v not in TRAVEL_STYLES:
            raise ValueError(f"travel_style must be one of {TRAVEL_STYLES}")
        return v


class CostPredictionResponse(BaseModel):
    predicted_total_cost_usd: float
    currency: str = "USD"
    destination_recognized: bool = Field(
        ..., description="False if the destination wasn't in the model's training catalog."
    )
    model_mae_usd: float
    model_rmse_usd: float


class RecommendationRequest(BaseModel):
    interests: List[str] = Field(..., min_length=1)
    top_k: int = Field(default=5, gt=0, le=20)

    @field_validator("interests")
    @classmethod
    def validate_interests(cls, v: List[str]) -> List[str]:
        invalid = [i for i in v if i not in INTEREST_CATEGORIES]
        if invalid:
            raise ValueError(f"Unknown interests {invalid}. Must be a subset of {INTEREST_CATEGORIES}")
        return v


class DestinationRecommendation(BaseModel):
    destination: str
    score: float


class RecommendationResponse(BaseModel):
    recommendations: List[DestinationRecommendation]
    model_precision_at_k: float = Field(
        ..., description="Reported precision@k of the underlying model on its labeled eval set."
    )
