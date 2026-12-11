import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_validation import (
    load_and_validate_data,
    validate_sales_data
)


@pytest.fixture(scope="module")
def validated_data():
    return load_and_validate_data()


def test_processed_data_validation(validated_data):
    assert isinstance(validated_data, pd.DataFrame)
    assert not validated_data.empty


def test_validated_data_has_required_columns(validated_data):
    required_columns = [
        "date", "store", "item", "sales",
        "year", "month", "day", "day_of_week",
        "week_of_year", "quarter", "is_weekend"
    ]

    for column in required_columns:
        assert column in validated_data.columns


def test_validated_data_has_no_missing_values(validated_data):
    assert not validated_data.isnull().any().any()


def test_validated_sales_are_non_negative(validated_data):
    assert (validated_data["sales"] >= 0).all()


def test_invalid_negative_sales_are_rejected(validated_data):
    invalid_data = validated_data.head(5).copy()
    invalid_data.loc[invalid_data.index[0], "sales"] = -10

    with pytest.raises(Exception):
        validate_sales_data(invalid_data)


def test_missing_required_column_is_rejected(validated_data):
    invalid_data = validated_data.head(5).copy()
    invalid_data = invalid_data.drop(columns=["sales"])

    with pytest.raises(Exception):
        validate_sales_data(invalid_data)