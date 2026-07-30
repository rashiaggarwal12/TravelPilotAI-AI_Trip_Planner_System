"""Trains and serializes the trip-cost regressor (Phase 1).

Features: {destination, season, travel_style, duration_days, party_size}
Target:   total_cost_usd

Run: uv run python -m ml.cost_regressor
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path(__file__).resolve().parent / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

CATEGORICAL_FEATURES = ["destination", "season", "travel_style"]
NUMERIC_FEATURES = ["duration_days", "party_size"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "total_cost_usd"

RANDOM_STATE = 42


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "trip_costs.csv")


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="passthrough",
    )

    model = GradientBoostingRegressor(random_state=RANDOM_STATE)

    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def train():
    df = load_dataset()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    print(f"Held-out MAE:  {mae:.2f} USD")
    print(f"Held-out RMSE: {rmse:.2f} USD")

    ARTIFACTS_DIR.mkdir(exist_ok=True)

    joblib.dump(pipeline, ARTIFACTS_DIR / "cost_regressor.joblib")

    metrics = {
        "mae_usd": round(float(mae), 2),
        "rmse_usd": round(rmse, 2),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "target_mean_usd": round(float(y_test.mean()), 2),
        "features": FEATURE_COLUMNS,
        "known_destinations": sorted(df["destination"].unique().tolist()),
        "known_seasons": sorted(df["season"].unique().tolist()),
        "known_travel_styles": sorted(df["travel_style"].unique().tolist()),
    }
    with open(ARTIFACTS_DIR / "cost_regressor_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # --- Diagnostics for Phase 5 viz ---

    predicted_vs_actual = pd.DataFrame({
        "actual": y_test.values,
        "predicted": y_pred,
        "residual": y_test.values - y_pred,
    })
    predicted_vs_actual.to_csv(
        ARTIFACTS_DIR / "cost_regressor_predicted_vs_actual.csv", index=False
    )

    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    sample = X_test.sample(n=min(200, len(X_test)), random_state=RANDOM_STATE)
    sample_transformed = preprocess.transform(sample)
    feature_names = preprocess.get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample_transformed)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    shap_importance.to_csv(ARTIFACTS_DIR / "cost_regressor_shap_importance.csv", index=False)

    print(f"Saved model + diagnostics to {ARTIFACTS_DIR}")

    return metrics


if __name__ == "__main__":
    train()
