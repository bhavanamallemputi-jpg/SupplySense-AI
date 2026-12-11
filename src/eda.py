import pandas as pd
import matplotlib.pyplot as plt
import os

# Load processed dataset
data = pd.read_csv("data/processed/processed_sales.csv")
data["date"] = pd.to_datetime(data["date"])

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

# 1. Monthly sales analysis
monthly_sales = data.groupby("month")["sales"].sum()

plt.figure(figsize=(10, 5))
monthly_sales.plot(kind="bar")
plt.title("Monthly Sales Analysis")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("reports/figures/monthly_sales.png")
plt.close()

# 2. Store-wise sales analysis
store_sales = data.groupby("store")["sales"].sum()

plt.figure(figsize=(10, 5))
store_sales.plot(kind="bar")
plt.title("Store-wise Sales Analysis")
plt.xlabel("Store")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("reports/figures/store_sales.png")
plt.close()

# 3. Product-wise sales analysis
product_sales = data.groupby("item")["sales"].sum()

plt.figure(figsize=(12, 5))
product_sales.plot(kind="bar")
plt.title("Product-wise Sales Analysis")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("reports/figures/product_sales.png")
plt.close()

# 4. Daily sales trend
daily_sales = data.groupby("date")["sales"].sum()

plt.figure(figsize=(14, 5))
daily_sales.plot()
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("reports/figures/daily_sales.png")
plt.close()

print("EDA completed successfully!")
print("All four graphs saved in reports/figures/")