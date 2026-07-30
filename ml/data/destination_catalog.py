"""Curated reference data behind TravelPilot AI's ML models.

DATA HONESTY NOTE: `base_daily_cost_usd` and the interest-category scores
below are manually estimated from general public knowledge of relative
travel costs and destination character (e.g. "Paris is expensive and
culture-heavy", "Hanoi is cheap and food-heavy"). They are NOT scraped
from a live pricing API or a licensed dataset. This is a small, honestly
labeled reference table used to synthetically generate training data for
Phase 1 — see ml/data/generate_dataset.py for how it's turned into the
regressor's training set, and ml/data/recommender_eval_set.json for the
manually labeled precision@k test set built on top of it.
"""

INTEREST_CATEGORIES = [
    "beach",
    "adventure",
    "culture_history",
    "food",
    "nightlife",
    "nature_wildlife",
    "shopping",
    "relaxation",
    "family_friendly",
    "budget_friendly",
]

# base_daily_cost_usd: approximate solo, mid-range daily cost in USD
# (accommodation + food + local transport + one paid activity).
# Remaining fields are 0.0-1.0 fit scores per interest category.
DESTINATIONS = {
    "Goa, India": {
        "base_daily_cost_usd": 35, "beach": 0.95, "adventure": 0.5, "culture_history": 0.3,
        "food": 0.6, "nightlife": 0.8, "nature_wildlife": 0.3, "shopping": 0.4,
        "relaxation": 0.8, "family_friendly": 0.5, "budget_friendly": 0.9,
    },
    "Bangkok, Thailand": {
        "base_daily_cost_usd": 40, "beach": 0.2, "adventure": 0.4, "culture_history": 0.7,
        "food": 0.9, "nightlife": 0.9, "nature_wildlife": 0.2, "shopping": 0.8,
        "relaxation": 0.3, "family_friendly": 0.5, "budget_friendly": 0.85,
    },
    "Bali, Indonesia": {
        "base_daily_cost_usd": 45, "beach": 0.9, "adventure": 0.6, "culture_history": 0.5,
        "food": 0.6, "nightlife": 0.6, "nature_wildlife": 0.6, "shopping": 0.4,
        "relaxation": 0.9, "family_friendly": 0.6, "budget_friendly": 0.8,
    },
    "Kuala Lumpur, Malaysia": {
        "base_daily_cost_usd": 42, "beach": 0.2, "adventure": 0.3, "culture_history": 0.6,
        "food": 0.8, "nightlife": 0.6, "nature_wildlife": 0.3, "shopping": 0.7,
        "relaxation": 0.3, "family_friendly": 0.6, "budget_friendly": 0.8,
    },
    "Hanoi, Vietnam": {
        "base_daily_cost_usd": 30, "beach": 0.1, "adventure": 0.4, "culture_history": 0.8,
        "food": 0.9, "nightlife": 0.4, "nature_wildlife": 0.4, "shopping": 0.5,
        "relaxation": 0.2, "family_friendly": 0.5, "budget_friendly": 0.95,
    },
    "Marrakech, Morocco": {
        "base_daily_cost_usd": 38, "beach": 0.1, "adventure": 0.5, "culture_history": 0.9,
        "food": 0.7, "nightlife": 0.4, "nature_wildlife": 0.3, "shopping": 0.9,
        "relaxation": 0.5, "family_friendly": 0.4, "budget_friendly": 0.8,
    },
    "Cairo, Egypt": {
        "base_daily_cost_usd": 36, "beach": 0.1, "adventure": 0.4, "culture_history": 0.95,
        "food": 0.6, "nightlife": 0.2, "nature_wildlife": 0.3, "shopping": 0.5,
        "relaxation": 0.2, "family_friendly": 0.4, "budget_friendly": 0.85,
    },
    "Istanbul, Turkey": {
        "base_daily_cost_usd": 48, "beach": 0.2, "adventure": 0.3, "culture_history": 0.9,
        "food": 0.8, "nightlife": 0.6, "nature_wildlife": 0.2, "shopping": 0.7,
        "relaxation": 0.3, "family_friendly": 0.5, "budget_friendly": 0.75,
    },
    "Cusco, Peru": {
        "base_daily_cost_usd": 40, "beach": 0.05, "adventure": 0.9, "culture_history": 0.8,
        "food": 0.5, "nightlife": 0.3, "nature_wildlife": 0.7, "shopping": 0.4,
        "relaxation": 0.2, "family_friendly": 0.4, "budget_friendly": 0.8,
    },
    "Rio de Janeiro, Brazil": {
        "base_daily_cost_usd": 55, "beach": 0.9, "adventure": 0.6, "culture_history": 0.5,
        "food": 0.6, "nightlife": 0.9, "nature_wildlife": 0.5, "shopping": 0.4,
        "relaxation": 0.5, "family_friendly": 0.4, "budget_friendly": 0.6,
    },
    "Cape Town, South Africa": {
        "base_daily_cost_usd": 50, "beach": 0.6, "adventure": 0.8, "culture_history": 0.5,
        "food": 0.6, "nightlife": 0.5, "nature_wildlife": 0.8, "shopping": 0.4,
        "relaxation": 0.5, "family_friendly": 0.5, "budget_friendly": 0.65,
    },
    "Lisbon, Portugal": {
        "base_daily_cost_usd": 65, "beach": 0.5, "adventure": 0.3, "culture_history": 0.7,
        "food": 0.7, "nightlife": 0.6, "nature_wildlife": 0.3, "shopping": 0.5,
        "relaxation": 0.5, "family_friendly": 0.6, "budget_friendly": 0.6,
    },
    "Prague, Czech Republic": {
        "base_daily_cost_usd": 60, "beach": 0.05, "adventure": 0.3, "culture_history": 0.85,
        "food": 0.6, "nightlife": 0.7, "nature_wildlife": 0.2, "shopping": 0.5,
        "relaxation": 0.4, "family_friendly": 0.5, "budget_friendly": 0.65,
    },
    "Kyoto, Japan": {
        "base_daily_cost_usd": 90, "beach": 0.1, "adventure": 0.3, "culture_history": 0.95,
        "food": 0.8, "nightlife": 0.3, "nature_wildlife": 0.5, "shopping": 0.5,
        "relaxation": 0.6, "family_friendly": 0.6, "budget_friendly": 0.35,
    },
    "Seoul, South Korea": {
        "base_daily_cost_usd": 85, "beach": 0.1, "adventure": 0.4, "culture_history": 0.7,
        "food": 0.85, "nightlife": 0.8, "nature_wildlife": 0.2, "shopping": 0.9,
        "relaxation": 0.3, "family_friendly": 0.6, "budget_friendly": 0.4,
    },
    "Barcelona, Spain": {
        "base_daily_cost_usd": 95, "beach": 0.6, "adventure": 0.4, "culture_history": 0.8,
        "food": 0.8, "nightlife": 0.8, "nature_wildlife": 0.2, "shopping": 0.6,
        "relaxation": 0.5, "family_friendly": 0.6, "budget_friendly": 0.35,
    },
    "Rome, Italy": {
        "base_daily_cost_usd": 100, "beach": 0.2, "adventure": 0.2, "culture_history": 0.95,
        "food": 0.85, "nightlife": 0.5, "nature_wildlife": 0.1, "shopping": 0.6,
        "relaxation": 0.4, "family_friendly": 0.6, "budget_friendly": 0.3,
    },
    "Vienna, Austria": {
        "base_daily_cost_usd": 105, "beach": 0.05, "adventure": 0.2, "culture_history": 0.85,
        "food": 0.7, "nightlife": 0.4, "nature_wildlife": 0.2, "shopping": 0.5,
        "relaxation": 0.5, "family_friendly": 0.6, "budget_friendly": 0.25,
    },
    "Amsterdam, Netherlands": {
        "base_daily_cost_usd": 110, "beach": 0.1, "adventure": 0.3, "culture_history": 0.7,
        "food": 0.7, "nightlife": 0.8, "nature_wildlife": 0.2, "shopping": 0.6,
        "relaxation": 0.4, "family_friendly": 0.5, "budget_friendly": 0.25,
    },
    "Santorini, Greece": {
        "base_daily_cost_usd": 130, "beach": 0.9, "adventure": 0.2, "culture_history": 0.5,
        "food": 0.7, "nightlife": 0.5, "nature_wildlife": 0.3, "shopping": 0.4,
        "relaxation": 0.9, "family_friendly": 0.4, "budget_friendly": 0.15,
    },
    "Paris, France": {
        "base_daily_cost_usd": 140, "beach": 0.05, "adventure": 0.2, "culture_history": 0.9,
        "food": 0.9, "nightlife": 0.6, "nature_wildlife": 0.1, "shopping": 0.9,
        "relaxation": 0.3, "family_friendly": 0.5, "budget_friendly": 0.1,
    },
    "London, United Kingdom": {
        "base_daily_cost_usd": 150, "beach": 0.05, "adventure": 0.2, "culture_history": 0.85,
        "food": 0.7, "nightlife": 0.6, "nature_wildlife": 0.15, "shopping": 0.8,
        "relaxation": 0.3, "family_friendly": 0.6, "budget_friendly": 0.1,
    },
    "New York City, USA": {
        "base_daily_cost_usd": 160, "beach": 0.1, "adventure": 0.3, "culture_history": 0.7,
        "food": 0.9, "nightlife": 0.9, "nature_wildlife": 0.1, "shopping": 0.9,
        "relaxation": 0.2, "family_friendly": 0.6, "budget_friendly": 0.1,
    },
    "Dubai, UAE": {
        "base_daily_cost_usd": 155, "beach": 0.6, "adventure": 0.5, "culture_history": 0.3,
        "food": 0.6, "nightlife": 0.6, "nature_wildlife": 0.2, "shopping": 0.95,
        "relaxation": 0.6, "family_friendly": 0.7, "budget_friendly": 0.1,
    },
    "Sydney, Australia": {
        "base_daily_cost_usd": 145, "beach": 0.8, "adventure": 0.6, "culture_history": 0.4,
        "food": 0.7, "nightlife": 0.6, "nature_wildlife": 0.6, "shopping": 0.5,
        "relaxation": 0.5, "family_friendly": 0.6, "budget_friendly": 0.15,
    },
    "Zurich, Switzerland": {
        "base_daily_cost_usd": 180, "beach": 0.1, "adventure": 0.5, "culture_history": 0.5,
        "food": 0.6, "nightlife": 0.3, "nature_wildlife": 0.7, "shopping": 0.5,
        "relaxation": 0.6, "family_friendly": 0.5, "budget_friendly": 0.05,
    },
    "Reykjavik, Iceland": {
        "base_daily_cost_usd": 175, "beach": 0.1, "adventure": 0.9, "culture_history": 0.3,
        "food": 0.5, "nightlife": 0.4, "nature_wildlife": 0.95, "shopping": 0.3,
        "relaxation": 0.5, "family_friendly": 0.4, "budget_friendly": 0.05,
    },
    "Queenstown, New Zealand": {
        "base_daily_cost_usd": 170, "beach": 0.2, "adventure": 0.95, "culture_history": 0.2,
        "food": 0.5, "nightlife": 0.4, "nature_wildlife": 0.9, "shopping": 0.3,
        "relaxation": 0.5, "family_friendly": 0.4, "budget_friendly": 0.08,
    },
    "Singapore": {
        "base_daily_cost_usd": 120, "beach": 0.3, "adventure": 0.3, "culture_history": 0.5,
        "food": 0.85, "nightlife": 0.6, "nature_wildlife": 0.3, "shopping": 0.9,
        "relaxation": 0.4, "family_friendly": 0.7, "budget_friendly": 0.2,
    },
}

SEASONS = ["Peak", "Shoulder", "Off-Season"]
SEASON_MULTIPLIERS = {"Peak": 1.25, "Shoulder": 1.0, "Off-Season": 0.8}

TRAVEL_STYLES = ["Budget", "Mid-range", "Luxury"]
TRAVEL_STYLE_MULTIPLIERS = {"Budget": 0.55, "Mid-range": 1.0, "Luxury": 2.3}

DURATIONS_DAYS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]
PARTY_SIZES = [1, 2, 3, 4, 5, 6]

# Each additional traveler adds this fraction of a full per-person cost,
# reflecting shared accommodation/transport rather than linear scaling.
PARTY_SIZE_SHARED_COST_FACTOR = 0.72
