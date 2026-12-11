import pandas as pd
import os

# Load original dataset
data = pd.read_csv("data/raw/train.csv")

print("Original dataset shape:", data.shape)

# Convert date column
data["date"] = pd.to_datetime(data["date"])

# Extract date features
data["year"] = data["date"].dt.year
data["month"] = data["date"].dt.month
data["day"] = data["date"].dt.day
data["day_of_week"] = data["date"].dt.day_of_week
data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)
data["quarter"] = data["date"].dt.quarter

# Weekend feature
data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

# Sort records
data = data.sort_values(
    by=["store", "item", "date"]
).reset_index(drop=True)

# Create processed folder
os.makedirs("data/processed", exist_ok=True)

# Save processed dataset
data.to_csv(
    "data/processed/processed_sales.csv",
    index=False
)

print("\nPreprocessing completed successfully!")
print("Processed dataset shape:", data.shape)
print("\nFirst five processed rows:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())