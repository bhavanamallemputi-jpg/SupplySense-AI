import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_monitoring import (
    load_sales_data,
    calculate_model_metrics
)


def test_monitoring_data_loads():
    data = load_sales_data()

    assert not data.empty
    assert "date" in data.columns
    assert "sales" in data.columns


def test_monitoring_data_has_valid_dates():
    data = load_sales_data()

    assert data["date"].notna().all()


def test_monitoring_data_has_non_negative_sales():
    data = load_sales_data()

    assert (data["sales"] >= 0).all()


def test_model_metrics_calculation():

    actual = [100, 120, 130, 140, 150]

    predicted = [105, 115, 135, 138, 148]

    metrics = calculate_model_metrics(
        actual,
        predicted
    )

    assert "mae" in metrics
    assert "rmse" in metrics
    assert "r2" in metrics

    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0


def test_model_metrics_reject_different_lengths():

    actual = [100, 120, 130]

    predicted = [105, 115]

    with pytest.raises(ValueError):

        calculate_model_metrics(
            actual,
            predicted
        )


def test_model_metrics_reject_empty_values():

    with pytest.raises(ValueError):

        calculate_model_metrics(
            [],
            []
        )