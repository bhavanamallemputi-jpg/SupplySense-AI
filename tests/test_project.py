from pathlib import Path

import joblib
import pandas as pd
import pytest


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_processed_dataset_exists():
    """Check whether the processed dataset exists."""

    file_path = PROJECT_ROOT / "data" / "processed" / "processed_sales.csv"

    assert file_path.exists(), "Processed sales dataset is missing."


def test_processed_dataset_columns():
    """Check whether the processed dataset has required columns."""

    file_path = PROJECT_ROOT / "data" / "processed" / "processed_sales.csv"

    data = pd.read_csv(file_path, nrows=10)

    required_columns = [
        "date",
        "store",
        "item",
        "sales",
        "year",
        "month",
        "day",
        "day_of_week",
        "week_of_year",
        "quarter",
        "is_weekend"
    ]

    for column in required_columns:
        assert column in data.columns, f"Missing column: {column}"


def test_processed_dataset_has_valid_sales():
    """Check that sales values are non-negative."""

    file_path = PROJECT_ROOT / "data" / "processed" / "processed_sales.csv"

    data = pd.read_csv(file_path, usecols=["sales"])

    assert data["sales"].notna().all()
    assert (data["sales"] >= 0).all()


def test_advanced_model_exists():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "advanced_random_forest.pkl"

    assert model_path.exists(), "Advanced forecasting model is missing."


def test_advanced_model_exists():
    """Check whether the advanced model exists."""

    model_path = PROJECT_ROOT / "models" / "advanced_random_forest.pkl"

    assert model_path.exists(), "Advanced model is missing."


def test_advanced_model_can_load():
    """Check whether the advanced model can be loaded."""

    model_path = PROJECT_ROOT / "models" / "advanced_random_forest.pkl"

    model = joblib.load(model_path)

    assert model is not None


def test_advanced_model_prediction():
    """Check whether the advanced model produces valid predictions."""

    model_path = PROJECT_ROOT / "models" / "advanced_random_forest.pkl"

    model = joblib.load(model_path)

    features = [
        "store",
        "item",
        "year",
        "month",
        "day",
        "day_of_week",
        "week_of_year",
        "quarter",
        "is_weekend",
        "lag_1",
        "lag_7",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28"
    ]

    sample = pd.DataFrame([{
        "store": 1,
        "item": 1,
        "year": 2017,
        "month": 1,
        "day": 1,
        "day_of_week": 6,
        "week_of_year": 52,
        "quarter": 1,
        "is_weekend": 1,
        "lag_1": 20,
        "lag_7": 18,
        "lag_28": 22,
        "rolling_mean_7": 19.5,
        "rolling_mean_28": 20.2
    }])

    prediction = model.predict(sample[features])

    assert len(prediction) == 1
    assert pd.notna(prediction[0])
    assert prediction[0] >= 0