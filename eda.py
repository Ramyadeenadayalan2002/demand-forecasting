"""
eda.py
------
Exploratory Data Analysis for the Walmart Store Sales dataset.
Generates summary statistics and saves charts to visualizations/.

Usage:
    python src/eda.py --data data/raw/
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
os.makedirs("visualizations", exist_ok=True)
sns.set_theme(style="darkgrid", palette="muted")


def load_raw_data(data_dir: str):
    """Load all raw CSVs from the Walmart competition."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"), parse_dates=["Date"])
    stores = pd.read_csv(os.path.join(data_dir, "stores.csv"))
    features = pd.read_csv(os.path.join(data_dir, "features.csv"), parse_dates=["Date"])
    return train, stores, features


def basic_stats(train: pd.DataFrame):
    """Print basic dataset statistics."""
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape          : {train.shape}")
    print(f"Date Range     : {train['Date'].min()} → {train['Date'].max()}")
    print(f"Stores         : {train['Store'].nunique()}")
    print(f"Departments    : {train['Dept'].nunique()}")
    print(f"Missing Values : {train.isnull().sum().sum()}")
    print(f"\nSales Summary:\n{train['Weekly_Sales'].describe().round(2)}")


def plot_sales_trend(train: pd.DataFrame):
    """Weekly total sales trend over time."""
    weekly = train.groupby("Date")["Weekly_Sales"].sum().reset_index()
    fig = px.line(weekly, x="Date", y="Weekly_Sales",
                  title="Total Weekly Sales Over Time",
                  labels={"Weekly_Sales": "Total Weekly Sales ($)"})
    fig.update_layout(template="plotly_dark")
    fig.write_html("visualizations/sales_trend.html")
    logger.info("Saved sales_trend.html")


def plot_store_distribution(train: pd.DataFrame):
    """Sales distribution by store."""
    store_sales = train.groupby("Store")["Weekly_Sales"].mean().reset_index()
    fig = px.bar(store_sales.sort_values("Weekly_Sales", ascending=False),
                 x="Store", y="Weekly_Sales",
                 title="Average Weekly Sales by Store",
                 labels={"Weekly_Sales": "Avg Weekly Sales ($)"},
                 color="Weekly_Sales", color_continuous_scale="viridis")
    fig.update_layout(template="plotly_dark")
    fig.write_html("visualizations/store_distribution.html")
    logger.info("Saved store_distribution.html")


def plot_dept_heatmap(train: pd.DataFrame):
    """Heatmap of avg sales by store and department (top 20 depts)."""
    top_depts = train.groupby("Dept")["Weekly_Sales"].mean().nlargest(20).index
    pivot = train[train["Dept"].isin(top_depts)].pivot_table(
        values="Weekly_Sales", index="Store", columns="Dept", aggfunc="mean"
    )
    fig = px.imshow(pivot, title="Avg Sales Heatmap: Store vs Department (Top 20 Depts)",
                    color_continuous_scale="RdYlGn", aspect="auto")
    fig.update_layout(template="plotly_dark")
    fig.write_html("visualizations/dept_heatmap.html")
    logger.info("Saved dept_heatmap.html")


def plot_seasonal_patterns(train: pd.DataFrame):
    """Monthly and weekly seasonal decomposition."""
    train = train.copy()
    train["Month"] = train["Date"].dt.month
    train["Year"] = train["Date"].dt.year
    train["WeekOfYear"] = train["Date"].dt.isocalendar().week.astype(int)

    monthly = train.groupby("Month")["Weekly_Sales"].mean().reset_index()
    fig = px.bar(monthly, x="Month", y="Weekly_Sales",
                 title="Average Sales by Month (Seasonal Pattern)",
                 labels={"Weekly_Sales": "Avg Weekly Sales ($)", "Month": "Month"})
    fig.update_layout(template="plotly_dark")
    fig.write_html("visualizations/seasonal_pattern.html")
    logger.info("Saved seasonal_pattern.html")


def plot_holiday_impact(train: pd.DataFrame):
    """Compare sales on holiday vs. non-holiday weeks."""
    holiday_avg = train.groupby("IsHoliday")["Weekly_Sales"].mean().reset_index()
    holiday_avg["IsHoliday"] = holiday_avg["IsHoliday"].map({True: "Holiday", False: "Non-Holiday"})
    fig = px.bar(holiday_avg, x="IsHoliday", y="Weekly_Sales",
                 title="Average Sales: Holiday vs Non-Holiday Weeks",
                 color="IsHoliday", color_discrete_sequence=["#ff4b6e", "#00d4aa"])
    fig.update_layout(template="plotly_dark")
    fig.write_html("visualizations/holiday_impact.html")
    logger.info("Saved holiday_impact.html")


def run_eda(data_dir: str):
    train, stores, features = load_raw_data(data_dir)
    train = train.merge(stores, on="Store", how="left")
    train = train.merge(features, on=["Store", "Date"], how="left", suffixes=("", "_feat"))

    basic_stats(train)
    plot_sales_trend(train)
    plot_store_distribution(train)
    plot_dept_heatmap(train)
    plot_seasonal_patterns(train)
    plot_holiday_impact(train)

    logger.info("\n✅ EDA complete. Charts saved to visualizations/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA on Walmart Sales data")
    parser.add_argument("--data", type=str, required=True, help="Path to raw data directory")
    args = parser.parse_args()
    run_eda(args.data)
