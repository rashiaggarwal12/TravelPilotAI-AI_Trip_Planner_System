from typing import List, Optional
from pydantic import BaseModel, Field


# -----------------------------
# Trip Summary
# -----------------------------

class TripSummary(BaseModel):
    destination: str = Field(..., description="Travel destination")
    duration: str = Field(..., description="Trip duration")
    travel_style: str = Field(..., description="Budget, Mid-range or Luxury")
    total_budget: str = Field(..., description="Estimated total trip budget")
    best_time_to_visit: str


# -----------------------------
# Weather
# -----------------------------

class WeatherInfo(BaseModel):
    temperature: str
    condition: str
    clothing_recommendation: str
    outdoor_activity_recommendation: str


# -----------------------------
# Day Itinerary
# -----------------------------

class DayPlan(BaseModel):
    day: int
    morning: str
    lunch: str
    afternoon: str
    evening: str
    estimated_cost: str


# -----------------------------
# Hotel
# -----------------------------

class Hotel(BaseModel):
    name: str
    price_per_night: str
    reason: str


# -----------------------------
# Restaurant
# -----------------------------

class Restaurant(BaseModel):
    name: str
    cuisine: str
    approx_cost: str


# -----------------------------
# Tourist Attraction
# -----------------------------

class Attraction(BaseModel):
    name: str
    description: Optional[str] = "Not available"
    entry_fee: Optional[str] = "Not Available"
    recommended_time: Optional[str] = "Not available"


# -----------------------------
# Activity
# -----------------------------

class Activity(BaseModel):
    name: str
    duration: str
    cost: str
    difficulty: Optional[str] = "Not available"


# -----------------------------
# Transportation
# -----------------------------

class Transportation(BaseModel):
    airport_transfer: Optional[str] = "Not available"
    public_transport: Optional[str] = "Not available"
    taxi: Optional[str] = "Not available"
    metro_bus_train: Optional[str] = "Not available"
    rental_vehicle: Optional[str] = "Not available"


# -----------------------------
# Budget Breakdown
# -----------------------------

class BudgetBreakdown(BaseModel):
    accommodation: Optional[str] = "Not available"
    food: Optional[str] = "Not available"
    transportation: Optional[str] = "Not available"
    attractions: Optional[str] = "Not available"
    shopping: Optional[str] = "Not available"
    miscellaneous: Optional[str] = "Not available"
    total: str


# -----------------------------
# Currency
# -----------------------------

class CurrencyInfo(BaseModel):
    currency_name: str
    exchange_rate: str
    conversion_example: str


# -----------------------------
# Complete Response
# -----------------------------

class TravelResponse(BaseModel):

    trip_summary: TripSummary

    weather: WeatherInfo

    itinerary: List[DayPlan]

    hotels: List[Hotel]

    restaurants: List[Restaurant]

    attractions: List[Attraction]

    activities: List[Activity]

    transportation: Transportation

    budget: BudgetBreakdown

    currency: Optional[CurrencyInfo] = None

    travel_tips: List[str]

    trip_summary_points: List[str]