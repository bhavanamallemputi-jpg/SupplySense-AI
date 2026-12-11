import pandas as pd
import numpy as np
import joblib


MODEL_PATH = "models/advanced_random_forest.pkl"
DATA_PATH = "data/processed/processed_sales.csv"


FEATURES = [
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


def load_forecasting_resources():
    """
    Load processed sales data and the trained advanced forecasting model.
    """

    data = pd.read_csv(DATA_PATH)

    data["date"] = pd.to_datetime(data["date"])

    model = joblib.load(MODEL_PATH)

    return data, model


def generate_forecast(data, model, forecast_days=30):
    """
    Generate recursive demand forecasts for each store-product combination.

    Supported forecast horizons: 7, 30 and 90 days.
    """

    if forecast_days not in [7, 30, 90]:
        raise ValueError("Forecast days must be 7, 30 or 90.")

    if data is None or data.empty:
        raise ValueError("Input dataset is empty.")

    required_columns = ["date", "store", "item", "sales"]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    data = data.copy()

    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values(
        ["store", "item", "date"]
    )

    # Store historical sales for each store-product combination.
    history = {}

    for (store, item), group in data.groupby(["store", "item"]):

        history[(store, item)] = (
            group["sales"]
            .astype(float)
            .tolist()
        )

    last_date = data["date"].max()

    store_items = list(history.keys())

    results = []

    # Generate forecasts one day at a time.
    for day in range(1, forecast_days + 1):

        # Explicit day unit avoids the NumPy timedelta deprecation warning.
        forecast_date = (
            last_date + pd.Timedelta(days=int(day), unit="D")
        )

        inputs = []

        for store, item in store_items:

            sales_history = history[(store, item)]

            if len(sales_history) < 28:
                continue

            inputs.append({

                "store": store,
                "item": item,

                "year": forecast_date.year,
                "month": forecast_date.month,
                "day": forecast_date.day,

                "day_of_week": forecast_date.dayofweek,

                "week_of_year": int(
                    forecast_date.isocalendar().week
                ),

                "quarter": forecast_date.quarter,

                "is_weekend": int(
                    forecast_date.dayofweek >= 5
                ),

                "lag_1": sales_history[-1],

                "lag_7": sales_history[-7],

                "lag_28": sales_history[-28],

                "rolling_mean_7": np.mean(
                    sales_history[-7:]
                ),

                "rolling_mean_28": np.mean(
                    sales_history[-28:]
                )

            })

        if not inputs:
            raise ValueError(
                "No store-product combinations have enough history."
            )

        input_df = pd.DataFrame(inputs)

        # Generate predictions.
        predictions = model.predict(
            input_df[FEATURES]
        )

        # Demand cannot be negative.
        predictions = np.maximum(predictions, 0)

        # Update historical sales with each predicted value.
        for index, row in enumerate(
            input_df.itertuples(index=False)
        ):

            store = row.store
            item = row.item

            prediction = float(predictions[index])

            history[(store, item)].append(prediction)

            results.append({

                "date": forecast_date,

                "store": store,

                "item": item,

                "predicted_sales": prediction

            })

    forecast_df = pd.DataFrame(results)

    return forecast_df