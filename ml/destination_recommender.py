"""Trains and serializes the content-based destination recommender (Phase 1).

Cosine similarity over manually curated interest-category feature vectors
(ml/data/destination_catalog.py). Run:

    uv run python -m ml.destination_recommender
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from umap import UMAP

from ml.data.destination_catalog import INTEREST_CATEGORIES

DATA_DIR = Path(__file__).resolve().parent / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

RANDOM_STATE = 42


def load_profiles() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "destination_profiles.csv")


def build_feature_matrix(profiles: pd.DataFrame) -> np.ndarray:
    return profiles[INTEREST_CATEGORIES].to_numpy(dtype=float)


def recommend(
    interests: list,
    destinations: list,
    feature_matrix: np.ndarray,
    top_k: int = 5,
) -> list:
    query = np.zeros(len(INTEREST_CATEGORIES))
    for interest in interests:
        if interest in INTEREST_CATEGORIES:
            query[INTEREST_CATEGORIES.index(interest)] = 1.0

    similarities = cosine_similarity(query.reshape(1, -1), feature_matrix)[0]
    ranked = np.argsort(-similarities)[:top_k]

    return [
        {"destination": destinations[i], "score": round(float(similarities[i]), 4)}
        for i in ranked
    ]


def evaluate_precision_at_k(destinations, feature_matrix) -> dict:
    with open(DATA_DIR / "recommender_eval_set.json") as f:
        eval_set = json.load(f)

    k = eval_set["k"]
    precisions = []
    per_profile = []

    for profile in eval_set["profiles"]:
        recs = recommend(profile["interests"], destinations, feature_matrix, top_k=k)
        recommended_names = {r["destination"] for r in recs}
        relevant_names = set(profile["relevant_destinations"])

        hits = len(recommended_names & relevant_names)
        precision = hits / k
        precisions.append(precision)

        per_profile.append({
            "profile_name": profile["profile_name"],
            "precision_at_k": round(precision, 3),
            "recommended": [r["destination"] for r in recs],
            "relevant": profile["relevant_destinations"],
        })

    return {
        "k": k,
        "mean_precision_at_k": round(float(np.mean(precisions)), 3),
        "n_profiles": len(eval_set["profiles"]),
        "per_profile": per_profile,
    }


def train():
    profiles = load_profiles()
    destinations = profiles["destination"].tolist()
    feature_matrix = build_feature_matrix(profiles)

    metrics = evaluate_precision_at_k(destinations, feature_matrix)
    print(f"Mean precision@{metrics['k']}: {metrics['mean_precision_at_k']}")

    ARTIFACTS_DIR.mkdir(exist_ok=True)

    joblib.dump(
        {
            "destinations": destinations,
            "feature_matrix": feature_matrix,
            "interest_categories": INTEREST_CATEGORIES,
        },
        ARTIFACTS_DIR / "destination_recommender.joblib",
    )

    with open(ARTIFACTS_DIR / "recommender_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # --- Diagnostics for Phase 5 viz ---

    similarity_matrix = cosine_similarity(feature_matrix)
    similarity_df = pd.DataFrame(similarity_matrix, index=destinations, columns=destinations)
    similarity_df.to_csv(ARTIFACTS_DIR / "destination_similarity_matrix.csv")

    reducer = UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=10, min_dist=0.3)
    embedding = reducer.fit_transform(feature_matrix)

    embedding_df = pd.DataFrame({
        "destination": destinations,
        "x": embedding[:, 0],
        "y": embedding[:, 1],
    })
    embedding_df.to_csv(ARTIFACTS_DIR / "destination_embedding_2d.csv", index=False)

    print(f"Saved recommender + diagnostics to {ARTIFACTS_DIR}")

    return metrics


if __name__ == "__main__":
    train()
