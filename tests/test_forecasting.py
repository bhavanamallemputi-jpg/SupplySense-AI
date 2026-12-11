import sys
from pathlib import Path

import pandas as pd
import pytest


# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.advanced_forecasting import (
    load_forecasting_resources,
    generate_forecast
)


@pytest.fixture(scope="module")
def forecasting_resources():
    """
    Load the processed dataset and trained model once
    for all forecasting tests.
    """

    data, model = load_forecasting_resources()

    return data, model


@pytest.mark.parametrize("forecast_days", [7, 30, 90])
def test_forecast_generation(forecasting_resources, forecast_days):
    """
    Test whether the model generates forecasts
    for 7, 30 and 90 days.
    """

    data, model = forecasting_resources

    forecast = generate_forecast(
        data,
        model,
        forecast_days=forecast_days
    )

    assert isinstance(forecast, pd.DataFrame)

    assert not forecast.empty

    assert len(forecast["date"].unique()) == forecast_days


def test_forecast_required_columns(forecasting_resources):
    """
    Check whether the forecast contains
    all required output columns.
    """

    data, model = forecasting_resources

    forecast = generate_forecast(
        data,
        model,
        forecast_days=7
    )

    required_columns = [
        "date",
        "store",
        "item",
        "predicted_sales"
    ]

    for column in required_columns:
        assert column in forecast.columns


def test_forecast_sales_are_non_negative(forecasting_resources):
    """
    Verify that predicted sales are never negative.
    """

    data, model = forecasting_resources

    forecast = generate_forecast(
        data,
        model,
        forecast_days=7
    )

    assert forecast["predicted_sales"].notna().all()

    assert (forecast["predicted_sales"] >= 0).all()


def test_forecast_dates_are_valid(forecasting_resources):
    """
    Check whether forecast dates are valid
    and occur after the historical data.
    """

    data, model = forecasting_resources

    forecast = generate_forecast(
        data,
        model,
        forecast_days=7
    )

    forecast["date"] = pd.to_datetime(forecast["date"])

    last_historical_date = pd.to_datetime(
        data["date"]
    ).max()

    assert forecast["date"].min() > last_historical_date

    assert forecast["date"].notna().all()


def test_invalid_forecast_horizon():
    """
    Verify that unsupported forecast horizons
    raise a ValueError.
    """

    with pytest.raises(ValueError):
        generate_forecast(
            None,
            None,
            forecast_days=14
        )