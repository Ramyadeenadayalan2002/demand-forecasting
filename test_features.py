"""
test_features.py
----------------
Unit tests for the demand forecasting feature engineering pipeline.
Run with: pytest tests/
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.features import add_time_features, add_holiday_flags, add_lag_features, add_rolling_features


@pytest.fixture
def sample_df():
    """Create a minimal sample DataFrame mimicking the Walmart dataset."""
    np.random.seed(42)
    dates = pd.date_range("2010-01-01", periods=52, freq="W")
    records = []
    for store in [1, 2]:
        for dept in [1, 2]:
            for date in dates:
                records.append({
                    "Store": store, "Dept": dept, "Date": date,
                    "Weekly_Sales": np.random.uniform(5000, 50000),
                    "IsHoliday": False
                })
    return pd.DataFrame(records)


# ─── Time Feature Tests ─────────────────────────────────────────────────────────
class TestTimeFeatures:
    def test_year_extracted(self, sample_df):
        result = add_time_features(sample_df)
        assert "Year" in result.columns
        assert result["Year"].isin([2010, 2011]).all()

    def test_month_range(self, sample_df):
        result = add_time_features(sample_df)
        assert result["Month"].between(1, 12).all()

    def test_week_of_year_range(self, sample_df):
        result = add_time_features(sample_df)
        assert result["WeekOfYear"].between(1, 53).all()

    def test_cyclic_encoding_bounds(self, sample_df):
        result = add_time_features(sample_df)
        assert result["WeekSin"].between(-1, 1).all()
        assert result["WeekCos"].between(-1, 1).all()

    def test_no_nulls_introduced(self, sample_df):
        result = add_time_features(sample_df)
        new_cols = ["Year", "Month", "WeekOfYear", "Quarter", "WeekSin", "WeekCos"]
        assert result[new_cols].isnull().sum().sum() == 0


# ─── Holiday Flag Tests ─────────────────────────────────────────────────────────
class TestHolidayFlags:
    def test_holiday_columns_created(self, sample_df):
        result = add_holiday_flags(sample_df)
        for col in ["IsHoliday", "IsSuperBowl", "IsLaborDay", "IsThanksgiving", "IsChristmas"]:
            assert col in result.columns

    def test_holiday_flags_binary(self, sample_df):
        result = add_holiday_flags(sample_df)
        for col in ["IsSuperBowl", "IsLaborDay", "IsThanksgiving", "IsChristmas"]:
            assert result[col].isin([0, 1]).all()


# ─── Lag Feature Tests ──────────────────────────────────────────────────────────
class TestLagFeatures:
    def test_lag_columns_created(self, sample_df):
        result = add_lag_features(sample_df, lag_weeks=[1, 4])
        assert "Sales_Lag_1w" in result.columns
        assert "Sales_Lag_4w" in result.columns

    def test_lag_values_are_shifted(self, sample_df):
        result = add_lag_features(sample_df, lag_weeks=[1])
        group = result[(result["Store"] == 1) & (result["Dept"] == 1)].sort_values("Date")
        # Row 1's lag_1w should equal row 0's sales
        assert abs(group.iloc[1]["Sales_Lag_1w"] - group.iloc[0]["Weekly_Sales"]) < 1e-6

    def test_first_rows_are_nan(self, sample_df):
        result = add_lag_features(sample_df, lag_weeks=[1])
        group = result[(result["Store"] == 1) & (result["Dept"] == 1)].sort_values("Date")
        assert pd.isna(group.iloc[0]["Sales_Lag_1w"])


# ─── Rolling Feature Tests ──────────────────────────────────────────────────────
class TestRollingFeatures:
    def test_rolling_columns_created(self, sample_df):
        result = add_rolling_features(sample_df)
        assert "Rolling_Mean_4w" in result.columns
        assert "Rolling_Std_4w" in result.columns
        assert "Rolling_Mean_12w" in result.columns
        assert "Rolling_Std_12w" in result.columns

    def test_rolling_std_non_negative(self, sample_df):
        result = add_rolling_features(sample_df)
        assert (result["Rolling_Std_4w"] >= 0).all()
        assert (result["Rolling_Std_12w"] >= 0).all()


# ─── MAPE Metric Test ───────────────────────────────────────────────────────────
class TestMAPE:
    def test_perfect_forecast(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([100.0, 200.0, 300.0])
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        assert mape == 0.0

    def test_mape_calculation(self):
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([110.0, 180.0])
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        expected = np.mean([10.0, 10.0])
        assert abs(mape - expected) < 1e-6
