"""
features.py
-----------
Feature engineering pipeline for the Walmart demand forecasting dataset.
Creates lag features, rolling statistics, holiday indicators,
and encodes categorical variables.

Usage:
    python src/features.py --data data/raw/ --output data/processed/
"""

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Known Walmart holidays (Super Bowl, Labor Day, Thanksgiving, Christmas)
HOLIDAY_DATES = [
    "2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08",  # Super Bowl
    "2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06",  # Labor Day
    "2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29",  # Thanksgiving
    "2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27",  # Christmas
]


def load_and_merge(data_dir: str) -> pd.DataFrame:
    """Load and merge train, stores, and features CSVs."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"), parse_dates=["Date"])
    stores = pd.read_csv(os.path.join(data_dir, "stores.csv"))
    features = pd.read_csv(os.path.join(data_dir, "features.csv"), parse_dates=["Date"])

    df = train.merge(stores, on="Store", how="left")
    df = df.merge(features, on=["Store", "Date"], how="left", suffixes=("", "_feat"))

    logger.info(f"Merged dataset shape: {df.shape}")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar features from the Date column."""
    df = df.copy()
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"] = df["Date"].dt.quarter
    df["DayOfYear"] = df["Date"].dt.dayofyear

    # Sine/cosine encoding for cyclic features (week of year)
    df["WeekSin"] = np.sin(2 * np.pi * df["WeekOfYear"] / 52)
    df["WeekCos"] = np.cos(2 * np.pi * df["WeekOfYear"] / 52)
    df["MonthSin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["MonthCos"] = np.cos(2 * np.pi * df["Month"] / 12)

    return df


def add_holiday_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary flags for each specific holiday."""
    df = df.copy()
    holiday_dt = pd.to_datetime(HOLIDAY_DATES)

    df["IsHoliday"] = df["IsHoliday"].astype(int)
    df["IsSuperBowl"] = df["Date"].isin(holiday_dt[:4]).astype(int)
    df["IsLaborDay"] = df["Date"].isin(holiday_dt[4:8]).astype(int)
    df["IsThanksgiving"] = df["Date"].isin(holiday_dt[8:12]).astype(int)
    df["IsChristmas"] = df["Date"].isin(holiday_dt[12:]).astype(int)

    return df


def add_lag_features(df: pd.DataFrame, lag_weeks: list = [1, 2, 4, 8, 12]) -> pd.DataFrame:
    """Add lag sales features grouped by Store and Department."""
    df = df.sort_values(["Store", "Dept", "Date"]).copy()

    for lag in lag_weeks:
        col_name = f"Sales_Lag_{lag}w"
        df[col_name] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(lag)
        logger.info(f"Added lag feature: {col_name}")

    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling mean and std features."""
    df = df.sort_values(["Store", "Dept", "Date"]).copy()

    for window in [4, 12]:
        df[f"Rolling_Mean_{window}w"] = (
            df.groupby(["Store", "Dept"])["Weekly_Sales"]
            .shift(1)
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        df[f"Rolling_Std_{window}w"] = (
            df.groupby(["Store", "Dept"])["Weekly_Sales"]
            .shift(1)
            .transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0))
        )
        logger.info(f"Added rolling features for {window}-week window")

    return df


def add_target_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Target encode Store and Dept (mean sales per category)."""
    df = df.copy()
    store_mean = df.groupby("Store")["Weekly_Sales"].transform("mean")
    dept_mean = df.groupby("Dept")["Weekly_Sales"].transform("mean")
    store_dept_mean = df.groupby(["Store", "Dept"])["Weekly_Sales"].transform("mean")

    df["Store_SalesMean"] = store_mean
    df["Dept_SalesMean"] = dept_mean
    df["StoreDept_SalesMean"] = store_dept_mean

    # Encode store type
    le = LabelEncoder()
    df["Type_Encoded"] = le.fit_transform(df["Type"])

    return df


def build_features(data_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    df = load_and_merge(data_dir)
    df = add_time_features(df)
    df = add_holiday_flags(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_target_encoding(df)

    # Fill remaining NaN from lags
    lag_cols = [c for c in df.columns if "Lag" in c or "Rolling" in c]
    df[lag_cols] = df[lag_cols].fillna(0)

    logger.info(f"Final feature set shape: {df.shape}")
    logger.info(f"Features: {list(df.columns)}")

    # Train/test split: last 3 months as test
    cutoff = df["Date"].max() - pd.DateOffset(months=3)
    train_df = df[df["Date"] <= cutoff].copy()
    test_df = df[df["Date"] > cutoff].copy()

    train_df.to_csv(os.path.join(output_dir, "train_features.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_features.csv"), index=False)

    logger.info(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")
    logger.info(f"✅ Features saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feature engineering for demand forecasting")
    parser.add_argument("--data", type=str, required=True, help="Raw data directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory for features")
    args = parser.parse_args()
    build_features(args.data, args.output)
