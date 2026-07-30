"""Builds the synthetic training data for Phase 1's ML models.

HONESTY NOTE (per trip_planner.md Phase 1): no licensed or scraped
trip-cost dataset exists for this project. `trip_costs.csv` is generated
from a documented formula over the manually curated destination catalog
in destination_catalog.py:

    total_cost = base_daily_cost[destination]
                 * duration_days
                 * season_multiplier
                 * travel_style_multiplier
                 * party_size_multiplier
                 * (1 + noise)

where party_size_multiplier = 1 + (party_size - 1) * PARTY_SIZE_SHARED_COST_FACTOR
(extra travelers share accommodation/transport rather than scaling linearly)
and noise ~ Normal(0, 0.12), clipped to [-0.3, 0.3], to simulate the kind
of real-world variability (deals, seasonal price swings, exchange rate
drift) that a clean formula wouldn't otherwise have. This is documented as
synthetic-augmented data, not a claim of real observed trip costs.

Run directly to regenerate ml/data/trip_costs.csv and
ml/data/destination_profiles.csv:

    uv run python -m ml.data.generate_dataset
"""

import random
from pathlib import Path

import pandas as pd

from ml.data.destination_catalog import (
    DESTINATIONS,
    DURATIONS_DAYS,
    INTEREST_CATEGORIES,
    PARTY_SIZE_SHARED_COST_FACTOR,
    PARTY_SIZES,
    SEASON_MULTIPLIERS,
    SEASONS,
    TRAVEL_STYLE_MULTIPLIERS,
    TRAVEL_STYLES,
)

DATA_DIR = Path(__file__).resolve().parent

RANDOM_SEED = 42
N_SAMPLES = 6000
NOISE_STD = 0.12
NOISE_CLIP = 0.30


def _party_size_multiplier(party_size: int) -> float:
    return 1 + (party_size - 1) * PARTY_SIZE_SHARED_COST_FACTOR


def generate_trip_costs(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    destinations = list(DESTINATIONS.keys())

    rows = []
    for _ in range(n_samples):
        destination = rng.choice(destinations)
        season = rng.choice(SEASONS)
        travel_style = rng.choice(TRAVEL_STYLES)
        duration_days = rng.choice(DURATIONS_DAYS)
        party_size = rng.choice(PARTY_SIZES)

        base_cost = DESTINATIONS[destination]["base_daily_cost_usd"]
        noise = max(-NOISE_CLIP, min(NOISE_CLIP, rng.gauss(0, NOISE_STD)))

        total_cost = (
            base_cost
            * duration_days
            * SEASON_MULTIPLIERS[season]
            * TRAVEL_STYLE_MULTIPLIERS[travel_style]
            * _party_size_multiplier(party_size)
            * (1 + noise)
        )

        rows.append({
            "destination": destination,
            "season": season,
            "duration_days": duration_days,
            "travel_style": travel_style,
            "party_size": party_size,
            "total_cost_usd": round(total_cost, 2),
        })

    return pd.DataFrame(rows)


def generate_destination_profiles() -> pd.DataFrame:
    rows = []
    for destination, attrs in DESTINATIONS.items():
        row = {"destination": destination, "base_daily_cost_usd": attrs["base_daily_cost_usd"]}
        row.update({category: attrs[category] for category in INTEREST_CATEGORIES})
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    trip_costs = generate_trip_costs()
    trip_costs.to_csv(DATA_DIR / "trip_costs.csv", index=False)
    print(f"Wrote {len(trip_costs)} rows to {DATA_DIR / 'trip_costs.csv'}")

    destination_profiles = generate_destination_profiles()
    destination_profiles.to_csv(DATA_DIR / "destination_profiles.csv", index=False)
    print(f"Wrote {len(destination_profiles)} rows to {DATA_DIR / 'destination_profiles.csv'}")


if __name__ == "__main__":
    main()
