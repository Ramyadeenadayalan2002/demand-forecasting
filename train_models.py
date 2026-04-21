"""
train_models.py
---------------
Trains XGBoost, LightGBM, and Facebook Prophet models
on the feature-engineered Walmart sales data.

Usage:
    python src/train_models.py --data data/processed/ --output models/
"""

import argparse
import os
import pandas as pd
import numpy as np
import joblib
import logging
from sklearn.metrics import mean_squared_error, mean_absolute_error

import xgboost as xgb
import lightgbm as lgb
from prophet import Prophet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "Store", "Dept", "Type_Encoded", "Size",
    "Year", "Month", "WeekOfYear", "Quarter",
    "WeekSin", "WeekCos", "MonthSin", "MonthCos",
    "IsHoliday", "IsSuperBowl", "IsLaborDay", "IsThanksgiving", "IsChristmas",
    "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "Sales_Lag_1w", "Sales_Lag_2w", "Sales_Lag_4w", "Sales_Lag_8w", "Sales_Lag_12w",
    "Rolling_Mean_4w", "Rolling_Std_4w", "Rolling_Mean_12w", "Rolling_Std_12w",
    "Store_SalesMean", "Dept_SalesMean", "StoreDept_SalesMean",
]
TARGET = "Weekly_Sales"


def load_data(data_dir: str):
    train_df = pd.read_csv(os.path.join(data_dir, "train_features.csv"), parse_dates=["Date"])
    test_df = pd.read_csv(os.path.join(data_dir, "test_features.csv"), parse_dates=["Date"])
    return train_df, test_df


def get_features(df: pd.DataFrame) -> tuple:
    """Extract valid feature columns (drop any missing ones gracefully)."""
    available = [c for c in FEATURE_COLS if c in df.columns]
    return df[available], df[TARGET]


def mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error."""
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def train_xgboost(X_train, y_train, X_test, y_test) -> dict:
    logger.info("Training XGBoost...")
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=100
    )
    preds = model.predict(X_test)
    metrics = {
        "rmse": np.sqrt(mean_squared_error(y_test, preds)),
        "mae": mean_absolute_error(y_test, preds),
        "mape": mape(y_test.values, preds)
    }
    logger.info(f"XGBoost → RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | MAPE: {metrics['mape']:.2f}%")
    return model, preds, metrics


def train_lightgbm(X_train, y_train, X_test, y_test) -> dict:
    logger.info("Training LightGBM...")
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)]
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=callbacks
    )
    preds = model.predict(X_test)
    metrics = {
        "rmse": np.sqrt(mean_squared_error(y_test, preds)),
        "mae": mean_absolute_error(y_test, preds),
        "mape": mape(y_test.values, preds)
    }
    logger.info(f"LightGBM → RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | MAPE: {metrics['mape']:.2f}%")
    return model, preds, metrics


def train_prophet(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Train Prophet on aggregated total weekly sales (store-level aggregation)."""
    logger.info("Training Prophet on aggregated weekly sales...")

    # Aggregate to total sales per week
    train_agg = train_df.groupby("Date")["Weekly_Sales"].sum().reset_index()
    test_agg = test_df.groupby("Date")["Weekly_Sales"].sum().reset_index()

    train_agg.columns = ["ds", "y"]
    test_agg.columns = ["ds", "y"]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05
    )

    # Add holiday regressors
    holidays = pd.DataFrame({
        "holiday": "key_dates",
        "ds": pd.to_datetime([
            "2010-11-26", "2011-11-25", "2012-11-23",
            "2010-12-31", "2011-12-30", "2012-12-28"
        ]),
        "lower_window": -1,
        "upper_window": 1
    })
    model = Prophet(holidays=holidays, seasonality_mode="multiplicative")
    model.fit(train_agg)

    future = model.make_future_dataframe(periods=len(test_agg), freq="W")
    forecast = model.predict(future)
    preds = forecast.tail(len(test_agg))["yhat"].values
    actuals = test_agg["y"].values

    metrics = {
        "rmse": np.sqrt(mean_squared_error(actuals, preds)),
        "mae": mean_absolute_error(actuals, preds),
        "mape": mape(actuals, preds)
    }
    logger.info(f"Prophet → RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | MAPE: {metrics['mape']:.2f}%")
    return model, forecast, metrics


def train_all(data_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    train_df, test_df = load_data(data_dir)
    X_train, y_train = get_features(train_df)
    X_test, y_test = get_features(test_df)

    logger.info(f"Train: {X_train.shape} | Test: {X_test.shape}")

    # XGBoost
    xgb_model, xgb_preds, xgb_metrics = train_xgboost(X_train, y_train, X_test, y_test)
    joblib.dump(xgb_model, os.path.join(output_dir, "xgboost_model.pkl"))

    # LightGBM
    lgb_model, lgb_preds, lgb_metrics = train_lightgbm(X_train, y_train, X_test, y_test)
    joblib.dump(lgb_model, os.path.join(output_dir, "lightgbm_model.pkl"))

    # Prophet
    prophet_model, prophet_forecast, prophet_metrics = train_prophet(train_df, test_df)
    joblib.dump(prophet_model, os.path.join(output_dir, "prophet_model.pkl"))

    # Save comparison table
    results = pd.DataFrame({
        "Model": ["XGBoost", "LightGBM", "Prophet"],
        "RMSE": [xgb_metrics["rmse"], lgb_metrics["rmse"], prophet_metrics["rmse"]],
        "MAE":  [xgb_metrics["mae"],  lgb_metrics["mae"],  prophet_metrics["mae"]],
        "MAPE": [xgb_metrics["mape"], lgb_metrics["mape"], prophet_metrics["mape"]],
    })
    results.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    print(results.to_string(index=False))
    print("=" * 60)
    logger.info(f"✅ All models saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train demand forecasting models")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    train_all(args.data, args.output)
