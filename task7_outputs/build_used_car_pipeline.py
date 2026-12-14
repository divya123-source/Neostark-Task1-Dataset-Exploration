"""Build and verify the Task 7 pipeline from the existing Task 4/5 artifacts."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parents[1]
TASK4_DIR = PROJECT_DIR / "task4_outputs"
TASK5_DIR = PROJECT_DIR / "task5_outputs"
OUTPUT_PATH = Path(__file__).resolve().parent / "used_car_price_pipeline.pkl"
DATA_PATH = PROJECT_DIR / "cleaned_used_car_dataset.csv"

RAW_FEATURES = [
    "manufacturing_year",
    "kilometers_driven",
    "mileage_kmpl",
    "engine_cc",
    "max_power_bhp",
    "seats",
    "brand",
    "model",
    "fuel_type",
    "transmission",
    "owner_type",
    "seller_type",
    "city",
]


def main() -> None:
    preprocessor = joblib.load(TASK4_DIR / "preprocessing_pipeline.pkl")
    regressor = joblib.load(TASK5_DIR / "random_forest_regressor.pkl")
    expected_names = pd.read_csv(TASK4_DIR / "feature_names.csv")[
        "feature_name"
    ].tolist()
    transformed_names = preprocessor.get_feature_names_out().tolist()

    if preprocessor.feature_names_in_.tolist() != RAW_FEATURES:
        raise ValueError("Task 4 preprocessing input columns differ from the expected schema.")
    if transformed_names != expected_names:
        raise ValueError("Preprocessor output order differs from Task 4 feature_names.csv.")
    if len(transformed_names) != int(regressor.n_features_in_):
        raise ValueError(
            "Preprocessor output feature count does not match the Task 5 Random Forest."
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("regressor", regressor),
        ]
    )

    dataset = pd.read_csv(DATA_PATH, usecols=RAW_FEATURES)
    sample = dataset.loc[:, RAW_FEATURES].iloc[[17]].copy()
    manual = np.asarray(regressor.predict(preprocessor.transform(sample))).reshape(-1)
    combined = np.asarray(pipeline.predict(sample)).reshape(-1)
    if manual.shape != (1,) or combined.shape != (1,):
        raise ValueError("Expected one prediction for the one-row smoke-test input.")
    if not np.isfinite(combined).all() or combined[0] < 0:
        raise ValueError("The pipeline returned a non-finite or negative prediction.")
    if not np.allclose(manual, combined, rtol=1e-12, atol=1e-8):
        raise ValueError("Combined pipeline prediction differs from manual preprocessing.")

    joblib.dump(pipeline, OUTPUT_PATH, compress=("lzma", 3))
    reloaded = joblib.load(OUTPUT_PATH)
    reloaded_prediction = np.asarray(reloaded.predict(sample)).reshape(-1)
    if not np.allclose(combined, reloaded_prediction, rtol=1e-12, atol=1e-8):
        raise ValueError("Reloaded deployable pipeline prediction does not match.")

    unseen_sample = sample.copy()
    unseen_sample.loc[:, "city"] = "__task7_unseen_category_test__"
    unseen_prediction = np.asarray(reloaded.predict(unseen_sample)).reshape(-1)
    if unseen_prediction.shape != (1,) or not np.isfinite(unseen_prediction).all():
        raise ValueError("Pipeline failed the unseen-category smoke test.")

    size_bytes = OUTPUT_PATH.stat().st_size
    print("Raw input columns:", RAW_FEATURES)
    print("Transformed feature count:", len(transformed_names))
    print("Task 5 Random Forest input feature count:", regressor.n_features_in_)
    print("Manual prediction INR:", float(manual[0]))
    print("Combined pipeline prediction INR:", float(combined[0]))
    print("Reloaded pipeline prediction INR:", float(reloaded_prediction[0]))
    print("Unseen-category prediction INR:", float(unseen_prediction[0]))
    print("Saved pipeline:", OUTPUT_PATH)
    print("Saved artifact size (bytes):", size_bytes)
    print("GitHub regular-file limit satisfied:", size_bytes < 100 * 1024 * 1024)
    if size_bytes >= 100 * 1024 * 1024:
        print(
            "WARNING: artifact is at least 100 MiB; do not commit it as a regular Git file."
        )


if __name__ == "__main__":
    main()
