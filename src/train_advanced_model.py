import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/processed_sales.csv"
MODEL_PATH = "models/advanced_random_forest.pkl"
METRICS_PATH = "reports/advanced_model_metrics.json"
PREDICTIONS_PATH = "reports/advanced_model_predictions.csv"

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading sales dataset...")

data = pd.read_csv(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])

data = data.sort_values(
    ["store", "item", "date"]
).reset_index(drop=True)

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

print("Creating historical sales features...")

grouped = data.groupby(["store", "item"])["sales"]

data["lag_1"] = grouped.shift(1)
data["lag_7"] = grouped.shift(7)
data["lag_28"] = grouped.shift(28)

data["rolling_mean_7"] = (
    data.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

data["rolling_mean_28"] = (
    data.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(28).mean())
)

data["year"] = data["date"].dt.year
data["month"] = data["date"].dt.month
data["day"] = data["date"].dt.day
data["day_of_week"] = data["date"].dt.dayofweek

data["week_of_year"] = (
    data["date"].dt.isocalendar().week.astype(int)
)

data["quarter"] = data["date"].dt.quarter

data["is_weekend"] = (
    data["date"].dt.dayofweek >= 5
).astype(int)

data = data.dropna().reset_index(drop=True)

# --------------------------------------------------
# FEATURES AND TARGET
# --------------------------------------------------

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

X = data[features]
y = data["sales"]

# --------------------------------------------------
# CHRONOLOGICAL TRAIN TEST SPLIT
# --------------------------------------------------

print("Splitting training and testing data...")

split_date = pd.Timestamp("2016-12-31")

train_mask = data["date"] <= split_date
test_mask = data["date"] > split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

print("\nTraining optimized Advanced Random Forest model...")

model = RandomForestRegressor(
    n_estimators=50,
    max_depth=12,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")

# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

print("\nEvaluating model...")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nADVANCED MODEL RESULTS")
print("----------------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

joblib.dump(model, MODEL_PATH)

print("\nModel saved:", MODEL_PATH)

# --------------------------------------------------
# SAVE EVALUATION PREDICTIONS
# --------------------------------------------------

evaluation = data.loc[
    test_mask,
    ["date", "store", "item"]
].copy()

evaluation["actual_sales"] = y_test.to_numpy()
evaluation["predicted_sales"] = predictions

evaluation.to_csv(
    PREDICTIONS_PATH,
    index=False
)

print("Predictions saved:", PREDICTIONS_PATH)

# --------------------------------------------------
# SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "Optimized Advanced Random Forest",
    "mae": float(mae),
    "rmse": float(rmse),
    "r2": float(r2),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "split_date": str(split_date.date()),
    "features": features
}

with open(METRICS_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved:", METRICS_PATH)

# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nADVANCED MODEL TRAINING COMPLETED SUCCESSFULLY!")