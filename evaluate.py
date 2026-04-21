"""
evaluate.py
-----------
Loads trained models, generates predictions, computes metrics,
and produces a shareable interactive HTML report.

Usage:
    python src/evaluate.py --data data/processed/ --models models/ --output visualizations/
"""

import argparse
import os
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging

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


def load_artifacts(data_dir, models_dir):
    test_df = pd.read_csv(os.path.join(data_dir, "test_features.csv"), parse_dates=["Date"])
    comparison = pd.read_csv(os.path.join(models_dir, "model_comparison.csv"))
    xgb_model = joblib.load(os.path.join(models_dir, "xgboost_model.pkl"))
    lgb_model = joblib.load(os.path.join(models_dir, "lightgbm_model.pkl"))
    return test_df, comparison, xgb_model, lgb_model


def get_predictions(test_df, xgb_model, lgb_model):
    available = [c for c in FEATURE_COLS if c in test_df.columns]
    X_test = test_df[available]
    test_df = test_df.copy()
    test_df["xgb_pred"] = xgb_model.predict(X_test)
    test_df["lgb_pred"] = lgb_model.predict(X_test)
    test_df["ensemble_pred"] = (test_df["xgb_pred"] + test_df["lgb_pred"]) / 2
    return test_df


def build_report(test_df, comparison, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    figs = []

    # ─── 1. Model Comparison Bar Chart ─────────────────────────────────────────
    fig1 = make_subplots(rows=1, cols=3, subplot_titles=["RMSE", "MAE", "MAPE (%)"])
    colors = ["#636EFA", "#EF553B", "#00CC96"]
    for i, metric in enumerate(["RMSE", "MAE", "MAPE"], start=1):
        fig1.add_trace(
            go.Bar(x=comparison["Model"], y=comparison[metric],
                   marker_color=colors, showlegend=False),
            row=1, col=i
        )
    fig1.update_layout(
        title="Model Performance Comparison",
        template="plotly_dark", height=400
    )
    figs.append(("Model Comparison", fig1))

    # ─── 2. Actual vs Predicted (weekly aggregate) ─────────────────────────────
    weekly = test_df.groupby("Date").agg(
        actual=("Weekly_Sales", "sum"),
        xgb=("xgb_pred", "sum"),
        lgb=("lgb_pred", "sum"),
        ensemble=("ensemble_pred", "sum")
    ).reset_index()

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=weekly["Date"], y=weekly["actual"], name="Actual", line=dict(color="#FFFFFF", width=2)))
    fig2.add_trace(go.Scatter(x=weekly["Date"], y=weekly["xgb"], name="XGBoost", line=dict(color="#636EFA", dash="dash")))
    fig2.add_trace(go.Scatter(x=weekly["Date"], y=weekly["lgb"], name="LightGBM", line=dict(color="#EF553B", dash="dot")))
    fig2.add_trace(go.Scatter(x=weekly["Date"], y=weekly["ensemble"], name="Ensemble", line=dict(color="#00CC96", width=2, dash="longdash")))
    fig2.update_layout(title="Actual vs Predicted Weekly Sales", template="plotly_dark", height=450)
    figs.append(("Actual vs Predicted", fig2))

    # ─── 3. Residuals Distribution ──────────────────────────────────────────────
    test_df["lgb_residuals"] = test_df["Weekly_Sales"] - test_df["lgb_pred"]
    fig3 = px.histogram(test_df, x="lgb_residuals", nbins=60,
                        title="LightGBM Residuals Distribution",
                        color_discrete_sequence=["#EF553B"], template="plotly_dark")
    fig3.add_vline(x=0, line_dash="dash", line_color="white")
    figs.append(("Residuals", fig3))

    # ─── 4. Feature Importance (LightGBM) ──────────────────────────────────────
    available = [c for c in FEATURE_COLS if c in test_df.columns]
    try:
        lgb_model = joblib.load("models/lightgbm_model.pkl")
        importances = pd.DataFrame({
            "Feature": available,
            "Importance": lgb_model.feature_importances_
        }).sort_values("Importance", ascending=True).tail(20)

        fig4 = px.bar(importances, x="Importance", y="Feature", orientation="h",
                      title="Top 20 Feature Importances (LightGBM)",
                      color="Importance", color_continuous_scale="viridis",
                      template="plotly_dark")
        figs.append(("Feature Importance", fig4))
    except Exception:
        pass

    # ─── 5. Sales by Store Type ─────────────────────────────────────────────────
    if "Type" in test_df.columns:
        type_sales = test_df.groupby("Type")["Weekly_Sales"].mean().reset_index()
        fig5 = px.bar(type_sales, x="Type", y="Weekly_Sales",
                      title="Average Weekly Sales by Store Type",
                      color="Type", template="plotly_dark")
        figs.append(("Store Type", fig5))

    # ─── Build HTML Report ──────────────────────────────────────────────────────
    html_parts = ["""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Demand Forecasting Report</title>
        <style>
            body { background: #0f1117; color: #e0e0e0; font-family: 'Segoe UI', sans-serif; margin: 0; padding: 20px; }
            h1 { color: #00CC96; border-bottom: 2px solid #00CC96; padding-bottom: 10px; }
            h2 { color: #aaa; margin-top: 40px; }
            .chart { margin: 30px 0; border-radius: 8px; overflow: hidden; }
            .summary { background: #1e2130; border-radius: 8px; padding: 20px; margin: 20px 0; }
            table { width: 100%; border-collapse: collapse; }
            th { background: #252a3a; color: #00CC96; padding: 12px; text-align: left; }
            td { padding: 10px; border-bottom: 1px solid #2d3245; }
            tr:hover { background: #1e2130; }
        </style>
    </head>
    <body>
        <h1>📈 Retail Demand Forecasting Report</h1>
        <div class="summary">
            <h2>Model Performance Summary</h2>
    """]

    html_parts.append(comparison.to_html(index=False, border=0, classes=""))
    html_parts.append("</div>")

    for title, fig in figs:
        html_parts.append(f'<h2>{title}</h2>')
        html_parts.append(f'<div class="chart">{fig.to_html(full_html=False, include_plotlyjs="cdn")}</div>')

    html_parts.append("</body></html>")

    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w") as f:
        f.write("\n".join(html_parts))

    logger.info(f"✅ Interactive report saved to {report_path}")


def run(data_dir, models_dir, output_dir):
    test_df, comparison, xgb_model, lgb_model = load_artifacts(data_dir, models_dir)
    test_df = get_predictions(test_df, xgb_model, lgb_model)
    build_report(test_df, comparison, output_dir)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models and generate HTML report")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--models", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    run(args.data, args.models, args.output)
