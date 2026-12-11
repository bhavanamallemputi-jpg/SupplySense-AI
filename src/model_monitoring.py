import json
from pathlib import Path

import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_sales.csv"

PREDICTIONS_PATH = (
    PROJECT_ROOT / "reports" / "advanced_model_predictions.csv"
)

DRIFT_REPORT_PATH = (
    PROJECT_ROOT / "reports" / "data_drift_report.html"
)

MODEL_METRICS_PATH = (
    PROJECT_ROOT / "reports" / "monitoring_metrics.json"
)


def load_sales_data():
    """
    Load processed sales data.
    """

    data = pd.read_csv(DATA_PATH)

    data["date"] = pd.to_datetime(data["date"])

    return data


def generate_data_drift_report(
    reference_data=None,
    current_data=None
):
    """
    Compare historical and recent data and generate an HTML drift report.
    """

    if reference_data is None or current_data is None:

        data = load_sales_data()

        split_date = pd.Timestamp("2017-01-01")

        reference_data = data[
            data["date"] < split_date
        ].copy()

        current_data = data[
            data["date"] >= split_date
        ].copy()

    if reference_data.empty or current_data.empty:
        raise ValueError(
            "Reference and current datasets must not be empty."
        )

    # Use common columns for a fair comparison.
    common_columns = [
        column
        for column in reference_data.columns
        if column in current_data.columns
    ]

    reference_data = reference_data[common_columns]
    current_data = current_data[common_columns]

    # Generate the Evidently data drift report.
    report = Report(
        metrics=[
            DataDriftPreset()
        ]
    )

    result = report.run(
        reference_data=reference_data,
        current_data=current_data
    )

    DRIFT_REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.save_html(str(DRIFT_REPORT_PATH))

    print("DATA DRIFT REPORT GENERATED")
    print("--------------------------------")
    print(f"Report location: {DRIFT_REPORT_PATH}")

    return result


def calculate_model_metrics(
    actual,
    predicted
):
    """
    Calculate model performance metrics.
    """

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    if len(actual) == 0:
        raise ValueError(
            "Actual and predicted values cannot be empty."
        )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = mean_squared_error(
        actual,
        predicted
    ) ** 0.5

    r2 = r2_score(
        actual,
        predicted
    )

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2)
    }

    MODEL_METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        MODEL_METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics


if __name__ == "__main__":

    print("SUPPLYSENSE AI - MODEL MONITORING")
    print("================================")

    # Generate data drift report.
    generate_data_drift_report()

    print("\nData drift monitoring completed.")

    print(
        "\nModel performance metrics can be calculated "
        "when matching actual and predicted values are available."
    )