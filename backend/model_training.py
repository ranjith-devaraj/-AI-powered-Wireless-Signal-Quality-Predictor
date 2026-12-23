"""
model_training.py
-----------------
Trains a scikit-learn RandomForestRegressor on the simulated wireless channel
dataset, evaluates regression performance (R² and MAE), and saves the trained
pipeline to `model.joblib` for use by the FastAPI backend.
"""

import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_generation import OUTPUT_CSV, generate_dataset

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"


def train_and_save_model(csv_path: Path = OUTPUT_CSV) -> dict:
    """Load dataset, train RandomForest pipeline, evaluate, and persist artifacts."""
    if not csv_path.exists():
        print(f"Dataset not found at {csv_path}. Generating synthetic dataset first...")
        df = generate_dataset(num_samples=3000, seed=42)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    feature_cols = ["distance_from_tower", "interference_level", "frequency_band"]
    target_col = "signal_quality"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Encode categorical `frequency_band` while passing numeric features through
    preprocessor = ColumnTransformer(
        transformers=[
            ("band_encoder", OneHotEncoder(handle_unknown="ignore"), ["frequency_band"]),
        ],
        remainder="passthrough",
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=150,
                    max_depth=14,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model_pipeline.fit(X_train, y_train)

    # Evaluate on held-out test split
    predictions = model_pipeline.predict(X_test)
    r2 = float(r2_score(y_test, predictions))
    mae = float(mean_absolute_error(y_test, predictions))

    metrics = {
        "r2_score": round(r2, 4),
        "mae": round(mae, 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "model_type": "RandomForestRegressor",
    }

    joblib.dump(model_pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Model training complete!")
    print(f"  R² Score : {metrics['r2_score']}")
    print(f"  MAE      : {metrics['mae']} (on 0-100 scale)")
    print(f"  Saved to : {MODEL_PATH}")

    return metrics


if __name__ == "__main__":
    train_and_save_model()
