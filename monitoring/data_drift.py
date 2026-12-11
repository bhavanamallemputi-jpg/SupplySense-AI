import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from pathlib import Path

# Load processed sales dataset
data = pd.read_csv("data/processed/processed_sales.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Split data into reference and current datasets
reference_data = data[data["date"] < "2017-01-01"].copy()
current_data = data[data["date"] >= "2017-01-01"].copy()

# Remove columns that are not needed for data drift analysis
columns_to_check = [
    "store",
    "item",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "quarter",
    "is_weekend",
    "sales"
]

reference_data = reference_data[columns_to_check]
current_data = current_data[columns_to_check]

# Create Evidently data drift report
report = Report([
    DataDriftPreset()
])

# Run report
result = report.run(
    reference_data=reference_data,
    current_data=current_data
)

# Create reports folder
Path("reports").mkdir(exist_ok=True)

# Save HTML report
result.save_html("reports/data_drift_report.html")

print("Data drift analysis completed successfully!")
print("Report saved at: reports/data_drift_report.html")